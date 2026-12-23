"""Captions bought in Anthropic's Message Batches: half the price, and the
replies come when a whole batch has ended, mostly within an hour and after 24
at the latest.

What is on its way is kept in captions.db, so a run that stops, however it
stops, finds its batches again and nothing is bought twice.
"""

import time
from collections import Counter
from itertools import groupby

from .captions import (BatchNotFound, CaptionCache, ClaudeCaptionBackend,
                       MissingCaptionCredentials, caption_values, fills_axes, still_times,
                       MAX_STILL_SIDE)
from .frames import extract_stills
from .hostpaths import on_host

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


class Batches:
    """The batches of one caption set."""

    def __init__(self, cache: CaptionCache):
        self.cache = cache
        self.conn = cache.conn
        self.conn.executescript(_SCHEMA)

    def on_the_way(self) -> dict[str, float]:
        """The segments whose captions are bought but not here yet: `t1` by id."""
        return {r["id"]: r["t1"] for r in self._rows()}

    def _rows(self, batch: str | None = None) -> list:
        query, args = "SELECT * FROM batched WHERE caption_set = ?", [self.cache.caption_set]
        if batch:
            query, args = query + " AND batch = ?", args + [batch]
        return self.conn.execute(query + " ORDER BY rowid", args).fetchall()

    def buy(self, backend: ClaudeCaptionBackend, segments: list[dict], known: dict[str, dict],
            stills_per_second: float, force: bool = False, log=print, sending=None
            ) -> tuple[set[str], int]:
        """Fetch what is on its way, buy captions for `segments`, and wait for
        them. Returns the ids of the segments captioned and how many failed.

        A caption that failed or misses an axis is asked for once more, when
        its segment is in `known`, by id. No more is sent at a time than the
        rest of the budget pays for if every reply were as long as it may be,
        so a run cannot pass its budget."""
        self.backend, self.log, self.sending = backend, log, sending
        self.known, self.force, self.rate = known, force, stills_per_second
        self.bought: set[str] = set()
        self.again: list[dict] = []
        self.errors = 0
        self.last = False
        waiting = len(self._rows())
        if waiting:
            log(f"{waiting} captions sent by an earlier run are on the way")
        try:
            self._send(segments)
            self._wait()
            self.last = True
            again, self.again = self.again, []
            self._send(again)
            self._wait()
        finally:
            rows = self._rows()
            if rows:
                log(f"{len(rows)} captions are on the way in {len({r['batch'] for r in rows})} "
                    "batch(es) and will be paid for: the same command fetches them")
        return self.bought, self.errors

    def _send(self, segments: list[dict]) -> None:
        chunk, size, most = [], 0, 0.0

        def flush():
            nonlocal chunk, size, most
            if chunk:
                self._send_batch(chunk)
            chunk, size, most = [], 0, 0.0

        by_video = groupby(sorted(segments, key=lambda r: (r["path"], r["t0"])),
                           key=lambda r: r["path"])
        for path, rows in by_video:
            for r in rows:
                try:
                    stills = extract_stills(
                        path, still_times(r["t0"], r["t1"], self.rate), MAX_STILL_SIDE)
                    if len(stills) == 0:
                        raise RuntimeError(f"{r['id']}: no frames decoded")
                except Exception as e:
                    self.errors += 1
                    self.log(f"{on_host(path)}: ERROR: {e}")
                    break
                request, usd = self.backend.batch_request(stills, r["t1"] - r["t0"])
                length = sum(len(part["source"]["data"])
                             for part in request["params"]["messages"][0]["content"]
                             if part["type"] == "image")
                if size + length > MAX_BATCH_BYTES or most + usd > self._left():
                    flush()
                while usd > self._left():
                    if not self._rows():
                        raise MissingCaptionCredentials(
                            f"--paid-budget-usd is used up: this run spent "
                            f"${self.backend.spent_usd:.4f}, and the rest might not pay for one "
                            "more caption. Run the command again to buy what is missing.")
                    self._fetch_next()
                chunk.append((r, len(stills), request, usd))
                size, most = size + length, most + usd
        flush()

    def _left(self) -> float:
        """What the budget still holds once everything on its way is paid for."""
        return self.backend.left_usd() - sum(r["most_usd"] for r in self._rows())

    def _send_batch(self, chunk: list[tuple]) -> None:
        batch = self.backend.send_batch(
            [{"custom_id": str(i), **request} for i, (_, _, request, _) in enumerate(chunk)])
        with self.conn:
            self.conn.executemany(
                "INSERT INTO batched VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(batch, str(i), self.cache.caption_set, r["id"], r["t0"], r["t1"], stills,
                  self.backend.name, ",".join(self.backend.axes), usd)
                 for i, (r, stills, _, usd) in enumerate(chunk)])
        self.log(f"sent {len(chunk)} captions as {batch}")

    def _wait(self) -> None:
        while self._rows():
            self._fetch_next()

    def _fetch_next(self) -> None:
        """Wait until one batch has ended, and store its captions."""
        while True:
            for batch in dict.fromkeys(r["batch"] for r in self._rows()):
                try:
                    if self.backend.batch_ended(batch):
                        self._fetch(batch)
                        return
                except BatchNotFound as e:
                    if not self.force:
                        raise RuntimeError(
                            f"{batch} cannot be read ({e}). Use the API key it was sent with. If "
                            "it is gone, --force gives it up and buys captions again.") from e
                    self._forget(batch)
                    self.log(f"{batch} cannot be read ({e}): given up")
                    return
            time.sleep(POLL_S)

    def _fetch(self, batch: str) -> None:
        rows = {r["request"]: r for r in self._rows(batch)}
        failed = Counter()
        stored = 0
        for request, text, why in self.backend.batch_replies(
                batch, next(iter(rows.values()))["model"]):
            r = rows[request]
            axes = tuple(r["axes"].split(","))
            if text is not None and self.sending:
                self.sending(r["stills"])
            filled = text is not None and fills_axes(text, axes)
            if not filled and not self.last and r["id"] in self.known:
                self.again.append(self.known[r["id"]])
            elif text is None:
                failed[why] += 1
            else:
                self.backend.unfilled += not filled
                self.cache.put(r["id"], r["t0"], r["t1"], caption_values(text, axes), r["model"])
                self.bought.add(r["id"])
                stored += 1
        self._forget(batch)
        for why, n in failed.items():
            self.errors += n
            self.log(f"ERROR: {n} caption(s) not made: {why}")
        self.log(f"{batch}: {stored} captions stored, ${self.backend.spent_usd:.4f} spent so far")
        try:
            self.backend.delete_batch(batch)
        except Exception as e:
            self.log(f"{batch} could not be deleted at Anthropic, which keeps it for 29 days: {e}")

    def _forget(self, batch: str) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM batched WHERE batch = ?", (batch,))
