"""Captions bought in Anthropic's Message Batches: half the price, and the
replies come when a whole batch has ended, mostly within an hour and after 24
at the latest.

What is on its way is kept in captions.db, so a run that stops, however it
stops, finds its batches again and nothing is bought twice.
"""

import sqlite3
import time
from collections import Counter
from itertools import groupby

from .captions import (CANCELED, CAPTIONS_DB, CONSOLE_BATCHES, GIVE_UP_AFTER, MAX_STILL_SIDE,
                       BatchNotFound, CaptionCache, ClaudeCaptionBackend, MayBePaidTwice,
                       MissingCaptionCredentials, caption_values, fills_axes, refuses, reply_text,
                       still_times)
from .frames import extract_stills
from .hostpaths import on_host
from .timefmt import fmt_ts

# The API takes 256 MB; a batch is in memory twice while it is sent.
MAX_BATCH_BYTES = 64_000_000
POLL_S = 30.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS batched (
    batch TEXT NOT NULL,
    request TEXT NOT NULL,
    caption_set TEXT NOT NULL,
    id TEXT NOT NULL,
    t0 REAL NOT NULL,
    t1 REAL NOT NULL,
    stills INTEGER NOT NULL,
    model TEXT NOT NULL,
    axes TEXT NOT NULL,
    most_usd REAL NOT NULL,
    PRIMARY KEY (batch, request)
);
"""


def _axes(row) -> tuple[str, ...]:
    return tuple(row["axes"].split(","))


class Batches:
    """The batches of one caption set."""

    def __init__(self, cache: CaptionCache):
        self.cache = cache
        self.conn = cache.conn
        # What `buy` did, for its caller also when it raised.
        self.bought: set[str] = set()
        self.failed: set[str] = set()
        self.no_frames: set[str] = set()
        self.once_more: dict[str, dict] = {}
        self.again: list[dict] = []
        self.last_round = False
        self.second_ask: set[str] = set()
        # First replies that miss a part, by id, until the second one is here.
        self.incomplete: dict[str, tuple] = {}
        self.lost: dict[str, str] = {}
        self.sent_now: set[str] = set()
        self.replaced: list[dict] = []
        self._next, self._size, self._most = [], 0, 0.0
        self._looked_at = -POLL_S
        self._added_up_at = None

    def open(self, backend: ClaudeCaptionBackend, log=print, answered=None) -> None:
        """Before `add`; `buy` does it itself."""
        self.backend, self.log, self.answered = backend, log, answered
        self.conn.executescript(_SCHEMA)

    def on_the_way(self, without: tuple[str, ...] = ()) -> dict[str, float]:
        """The segments whose captions are bought but not here yet: `t1` by id,
        those of the batches `without` left out."""
        return {r["id"]: r["t1"] for r in self.rows() if r["batch"] not in without}

    def rows(self, batch: str | None = None) -> list:
        # Made by the first purchase: a pass that buys nothing may have a
        # captions.db it cannot write.
        if not self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE name = 'batched'").fetchone():
            return []
        query, args = "SELECT * FROM batched WHERE caption_set = ?", [self.cache.caption_set]
        if batch:
            query, args = query + " AND batch = ?", args + [batch]
        return self.conn.execute(query + " ORDER BY rowid", args).fetchall()

    def buy(self, backend: ClaudeCaptionBackend, segments: list[dict], stills_per_second: float,
            replaced: list[dict] = (), log=print, answered=None,
            rotation=lambda path: None) -> None:
        """Fetch what is on its way, buy captions for `segments`, and wait for
        them all, those that `add` sent too.

        Of `segments`, a caption that failed or misses an axis is asked for once
        more, and what misses an axis then is stored; so is the first reply when
        no second one comes, because it is paid for. One that an earlier run
        sent is left to the next run, which says first what it will buy. The
        captions of `replaced` go once the first batch is accepted. No more is
        sent at a time than the rest of the budget pays for if every reply were
        as long as it may be, so a run cannot pass its budget."""
        self.rate, self.replaced, self.rotation = stills_per_second, replaced, rotation
        # What `add` sent and has to be asked for again is in `segments`, for the
        # second and last time.
        self.second_ask = {r["id"] for r in self.again}
        for i in self.second_ask:
            self.once_more.pop(i, None)
        self.again, self.lost, self.last_round = [], {}, False
        self.failed -= {r["id"] for r in segments}
        waiting = sum(r["batch"] not in self.sent_now for r in self.rows())
        if waiting:
            log(f"{waiting} captions sent by an earlier run are on the way")
        try:
            self.open(backend, log, answered)
            try:
                self._send(segments)
                self._wait()
                self.once_more, self.last_round = {}, True
                self._send(self.again)
                self._wait()
            finally:
                self.keep_incomplete()
        except sqlite3.Error as e:
            raise RuntimeError(f"cannot write {CAPTIONS_DB}: {e}") from e
        finally:
            batches = [r["batch"] for r in self.rows() if r["batch"] not in self.lost]
            if batches:
                log(f"{len(batches)} captions are on the way in {len(set(batches))} batch(es) and "
                    "will be paid for: --batch without --force fetches them")
        if self.lost:
            raise RuntimeError("; ".join(f"{b} cannot be read: {why}" for b, why in self.lost.items())
                               + ". Use the API key it was sent with, or give it up with "
                               "--drop-batch ID, which buys its captions again.")

    def _send(self, segments: list[dict]) -> None:
        by_video = groupby(sorted(segments, key=lambda r: (r["path"], r["t0"])),
                           key=lambda r: r["path"])
        for path, rows in by_video:
            # shortcut: captioned segments between two failures are not known here, so
            # such failures count as in a row; a run without --batch buys what that leaves out.
            failed_in_a_row = 0
            for r in rows:
                try:
                    stills = extract_stills(
                        path, still_times(r["t0"], r["t1"], self.rate), MAX_STILL_SIDE,
                        self.rotation(path))
                except Exception as e:
                    self.failed.add(r["id"])
                    self.log(f"{on_host(path)}: {fmt_ts(r['t0'])}: ERROR: {e}")
                    failed_in_a_row += 1
                    if failed_in_a_row >= GIVE_UP_AFTER:
                        self.log(f"{on_host(path)}: {failed_in_a_row} failed in a row: the rest of "
                                 "this video is left out")
                        break
                    continue
                failed_in_a_row = 0
                self.add(r, stills)
        self.flush()

    def add(self, r: dict, stills, wait: bool = True) -> None:
        """Put the caption of the segment `r` into the next batch, which goes
        when it is full or holds what the rest of the budget pays for. When all
        of the budget is on its way, this waits for a batch; without `wait` it
        leaves the caption to a later `buy`."""
        if len(stills) == 0:
            self.log(f"{on_host(r['path'])}: {r['id']}: no frames decoded, skipped")
            self.no_frames.add(r["id"])
            return
        request, usd = self.backend.batch_request(stills, r["t1"] - r["t0"])
        length = sum(len(part["source"]["data"])
                     for part in request["params"]["messages"][0]["content"]
                     if part["type"] == "image")
        if self._size + length > MAX_BATCH_BYTES or self._most + usd > self._left():
            self.flush()
        while usd > self._left():
            if not self._waiting():
                if not (self.backend.spent_usd or self.sent_now):
                    raise MissingCaptionCredentials(
                        f"--paid-budget-usd {self._left():g} cannot pay for one caption, "
                        f"which may cost up to ${usd:.4f}. Nothing was bought.")
                raise MissingCaptionCredentials(
                    f"--paid-budget-usd is used up: this run spent "
                    f"${self.backend.spent_usd:.4f}, and the rest might not pay for one "
                    "more caption. Run the command again to buy what is missing.")
            if wait:
                self._fetch_next()
            elif time.monotonic() - self._looked_at < POLL_S:
                return
            elif not self._fetch_ended():
                self._looked_at = time.monotonic()
                return
        if not self.last_round and r["id"] not in self.second_ask:
            self.once_more[r["id"]] = r
        self._next.append((r, len(stills), request, usd))
        self._size, self._most = self._size + length, self._most + usd

    def flush(self) -> None:
        """Send the batch that `add` has put together."""
        chunk = self._next
        self._next, self._size, self._most = [], 0, 0.0
        if chunk:
            self._send_batch(chunk)

    def _left(self) -> float:
        """What the budget still holds once everything on its way is paid for,
        and what this run sent and can no longer read."""
        # Asked with every caption while tens of thousands can be on their way,
        # so they are added up only after this run or another one wrote.
        written = (self.conn.execute("PRAGMA data_version").fetchone()[0], self.conn.total_changes)
        if written != self._added_up_at:
            self._added_up_at = written
            self._most_usd = dict(self.conn.execute(
                "SELECT batch, SUM(most_usd) FROM batched WHERE caption_set = ? GROUP BY batch",
                (self.cache.caption_set,)).fetchall())
        return self.backend.left_usd() - sum(
            usd for batch, usd in self._most_usd.items()
            if batch not in self.lost or batch in self.sent_now)

    def _send_batch(self, chunk: list[tuple]) -> None:
        batch = self.backend.send_batch(
            [{"custom_id": str(i), **request} for i, (_, _, request, _) in enumerate(chunk)])
        self.log(f"sent {len(chunk)} captions as {batch}")
        self.sent_now.add(batch)
        try:
            with self.conn:
                self.conn.executemany(
                    "INSERT INTO batched VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [(batch, str(i), self.cache.caption_set, r["id"], r["t0"], r["t1"], stills,
                      self.backend.name, ",".join(self.backend.axes), usd)
                     for i, (r, stills, _, usd) in enumerate(chunk)])
                # Committed with the batch, and all at once: a run that stops
                # then goes on without --force.
                self.cache.forget(self.replaced)
                self.replaced = []
        except sqlite3.Error as e:
            raise MayBePaidTwice(
                f"{batch} is sent, but {CAPTIONS_DB} cannot take it in ({e}): cancel it at "
                f"{CONSOLE_BATCHES}, or its captions are paid for twice.") from e

    def _waiting(self) -> list[str]:
        return [b for b in dict.fromkeys(r["batch"] for r in self.rows()) if b not in self.lost]

    def _wait(self) -> None:
        while self._waiting():
            self._fetch_next()

    def _fetch_next(self) -> None:
        """Wait until one batch has ended, and store its captions. Another run
        may fetch them all in the meantime."""
        while self._waiting() and not self._fetch_ended():
            time.sleep(POLL_S)

    def _fetch_ended(self) -> bool:
        """Store the captions of one batch that has ended; False without one."""
        for batch in self._waiting():
            try:
                ended = self.backend.batch_ended(batch)
            except BatchNotFound as e:
                # The others are fetched first; `buy` ends with an error.
                # Another run may have fetched and deleted it by now.
                if self.rows(batch):
                    self.lost[batch] = str(e)
                    self.log(f"{batch} cannot be read: {e}")
                return True
            if ended:
                self._fetch(batch)
                return True
        return False

    def _fetch(self, batch: str) -> None:
        rows = {r["request"]: r for r in self.rows(batch)}
        if not rows:
            return  # Another run has fetched it.
        model = next(iter(rows.values()))["model"]
        failed = Counter()
        stored = 0
        for request, message, why in self.backend.batch_replies(batch, model):
            r = rows[request]
            axes = _axes(r)
            if message and self.answered:
                self.answered(r["stills"])
            text = None if why else reply_text(message)
            if text and refuses(text, axes, self.cache.axes):
                text, why = None, "the model refused"
            filled = text is not None and fills_axes(text, axes, self.cache.axes)
            if not filled and why != CANCELED and r["id"] in self.once_more:
                self.again.append(self.once_more[r["id"]])
                if text:
                    self.incomplete[r["id"]] = r, text
                continue
            first = self.incomplete.pop(r["id"], None)
            if text is None and first:
                r, text = first
            if text is not None and (filled or self.last_round or r["id"] in self.second_ask):
                self._store(r, text)
                stored += 1
            else:
                older = ", and the older one stays" if self.cache.get(r) else ""
                failed[(why or "a part of it is missing") + older] += 1
                self.failed.add(r["id"])
        self.forget(batch)
        for why, n in failed.items():
            self.log(f"ERROR: {n} caption(s) not made: {why}")
        self.log(f"{batch}: {stored} captions stored, ${self.backend.spent_usd:.4f} spent so far")
        try:
            self.backend.delete_batch(batch)
        except Exception as e:
            self.log(f"{batch} could not be deleted at Anthropic, which keeps it for 29 days: {e}")

    def _store(self, r, text: str) -> None:
        axes = _axes(r)
        self.backend.unfilled += not fills_axes(text, axes, self.cache.axes)
        self.cache.put(r["id"], r["t0"], r["t1"], caption_values(text, axes, self.cache.axes),
                       r["model"])
        self.bought.add(r["id"])

    def keep_incomplete(self) -> None:
        """Store the first replies that miss a part and were not followed by a
        second one. An older caption stays, which may miss nothing."""
        held, self.incomplete = list(self.incomplete.values()), {}
        try:
            lacking = [(r, text) for r, text in held if self.cache.get(r) is None]
            for r, text in lacking:
                self._store(r, text)
                self.failed.discard(r["id"])
        except sqlite3.Error as e:
            # Logged, because it would hide the error that ended the run.
            self.log(f"ERROR: captions with a part missing cannot be stored: {e}")
        else:
            if lacking:
                self.log(f"{len(lacking)} captions with a part missing are stored as they are, "
                         "because no second answer came")

    def forget(self, batch: str) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM batched WHERE batch = ?", (batch,))
