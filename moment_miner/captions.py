"""Caption backends: one sentence of searchable text per segment.

Captions are appended to the `text` column that the transcript already fills
(store.py:7), which carries the FTS index (store.py:52) that search.py fuses
with vision ranking. Most of this footage is silent, so without captions the
text half of the fusion contributes nothing.

Captions are indexed content, never ground truth: a caption written by a model
and scored against a label written by the same model measures agreement, not
accuracy. See docs/captions.md.
"""

import base64
import csv
import io
import json
import os
import re
import sqlite3
import time
from abc import ABC, abstractmethod
from collections import Counter
from datetime import date
from importlib.resources import files as pkg_files
from pathlib import Path

import numpy as np

from .guard import writable
from .hostpaths import in_container

# Stills sit at the centres of equal slices of a segment, in time order, so the
# model can say what changes rather than describe one instant. A slice's centre
# stands for the whole slice, and the last one still falls in the final second,
# where in this footage the trick lands and recording stops. A rate rather than
# a count, so a shorter last window gets fewer stills instead of the same ones
# crowded together. One a second by default: on the 12 eval labels, 2 / 4 / 8
# stills per 8 s window gave MRR 0.51 / 0.56 / 0.62 (#64).
DEFAULT_STILLS_PER_SECOND = 1.0
# The longer side of a still as sent; a larger frame is shrunk to it.
MAX_STILL_SIDE = 640

# Every axis a prompt may ask, in storage order: the captions table, the axis
# table and `mm probe --axis` have a column for each. Every prompt asks the same
# core (action, who, scene, light) so those mean the same on all footage; a
# profile's prompt adds its own axes, and an axis a prompt does not ask is
# stored empty. A prompt names what it asks in its `- axis:` lines, and the last
# one takes the rest of a comma-separated reply, so a list axis such as
# `things` goes last.
# shortcut: one column per known axis; a profile axis not listed here is
# refused until the row-per-axis storage (caption-axes plan 4a) is built.
AXES = ("action", "who", "scene", "light", "things", "move")
UNKNOWN = "unclear"
# What a profile's prompt has the model answer when its axis does not apply to
# the segment (no named move in it). Search stores that as an empty value: the
# word would be shown in every such hit and matched by a query that holds it.
ABSENT = "none"
# Closed set: light is a filter, and a filter with synonyms in it misses rows.
LIGHTS = ("sunny", "overcast", "golden hour", "dusk/dawn", "night", "floodlit",
          "indoors")

DEFAULT_PROMPT = "general"

# Seconds one caption request may take before it fails, the same limit as the
# ranker's call (rankers.py). A caption takes ~3 s; the SDK's own default is
# 600 s, retried twice, so a hung request stalled a pass for 30 minutes. A
# failed request fails its video, and the next pass buys only what is missing.
REQUEST_TIMEOUT_S = 60.0
# `make caption` copies a refreshed subscription token into the container's
# credential file every 5 s, so a refused request waits this long for it.
TOKEN_REFRESH_WAIT_S = 15.0
# Claude 5 models think before they answer unless told not to, and the output
# limit covers that thinking as well as the reply. Thinking stays at the
# model's own default: on the same 30 segments Haiku 5.5 lost `light` in 13
# captions at effort low and in 6 with thinking off, and in none at the
# default, which spent ~430 output tokens a caption (docs/captions.md). The
# limit only caps what one reply may cost, so it is set well above that.
# revisit: a caption request still cut off at this limit
THINKING_ROOM = 8192


def prompt_axes(prompt: str) -> tuple[str, ...]:
    """The axes a prompt asks, in its order, from its `- axis:` lines."""
    asked = tuple(re.findall(r"^- ([^\s:]+):", prompt, re.M))
    wrong = [a for a in asked if a not in AXES] + [
        f"{a} twice" for a in dict.fromkeys(asked) if asked.count(a) > 1]
    if wrong or not asked:
        raise ValueError(f"the caption prompt asks {', '.join(wrong) or 'no axis'}; "
                         f"each `- axis:` line must name one of {', '.join(AXES)}, once")
    return asked


def _fields(reply: str, asked: tuple[str, ...]) -> dict:
    """A model's reply -> the values it holds, by axis; a short reply holds fewer."""
    text = reply.strip()
    # The shipped prompts ask for the comma form, not JSON, because the format
    # changes what the model writes: with identical rules, a JSON value came
    # back as a descriptive phrase ("person vaulting over a rail") on 9 of 131
    # segments, and a comma-separated label on 0 of 131. JSON is still accepted
    # because a model that volunteers it should not be a parse failure, and
    # because models fence it in ```json blocks unprompted — so take the
    # outermost braces rather than trusting the reply to start with one.
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            got = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            got = {}
    else:
        parts = [p.strip() for p in text.split(",")]
        if len(parts) > len(asked):
            parts = parts[:len(asked) - 1] + [", ".join(parts[len(asked) - 1:])]
        got = dict(zip(asked, parts))
    return got


def fills_axes(reply: str, asked: tuple[str, ...]) -> bool:
    """Whether a reply holds a value for every asked axis -- its format, not its
    content: an "unclear" the model wrote counts as filled."""
    got = _fields(reply, asked)
    return all(str(got.get(a) or "").strip() for a in asked)


def parse_axes(reply: str, asked: tuple[str, ...]) -> dict[str, str]:
    """A model's reply -> a value for every axis: never empty for an asked
    axis, empty for one the prompt did not ask.

    The shipped prompts ask for one comma-separated line, read positionally:
    a comma inside a value shifts everything after it, except in the last
    asked axis, which takes the rest of the line. JSON is read by key.
    """
    got = _fields(reply, asked)
    # A volunteered JSON reply gives a list axis as an array.
    got = {a: ", ".join(map(str, v)) if isinstance(v, list) else v for a, v in got.items()}
    axes = {a: "" for a in AXES}
    axes.update({a: str(got.get(a) or UNKNOWN).strip() or UNKNOWN for a in asked})
    if "light" in asked:
        axes["light"] = _light(axes["light"])
    return axes


def _light(value: str) -> str:
    """Hold `light` to its enum. Models drop half of `dusk/dawn` and invent
    neighbours like `daylight`; a filter cannot afford either."""
    v = value.strip().lower()
    if v in LIGHTS:
        return v
    return next((L for L in LIGHTS if v and (v in L or L.startswith(v))), UNKNOWN)


# Axes that are a property of the clip, not of the window: a take does not
# change its lighting, and it rarely changes location. Asking per window means
# re-guessing a constant, and the guesses disagreed on 3 of 15 clips.
CLIP_AXES = ("scene", "light")


def vote_clip_axes(rows: list[dict]) -> dict[str, str]:
    """The value each clip-level axis should carry, by plurality of its windows.

    `unclear` never wins: it is an abstention, so it is only the answer when a
    clip has nothing else to offer.
    """
    out = {}
    for axis in CLIP_AXES:
        counts = Counter(r[axis] for r in rows if r.get(axis) and r[axis] != UNKNOWN)
        asked = any(r.get(axis) for r in rows)
        out[axis] = counts.most_common(1)[0][0] if counts else (UNKNOWN if asked else "")
    return out


def joined(axes: dict[str, str]) -> str:
    """The one-line form a person reads."""
    return ", ".join(axes[a] for a in AXES if axes.get(a))


def profile_axes(prompt: str | None = None) -> tuple[str, ...]:
    """The axes a prompt asks beyond the default prompt's; with no prompt,
    every axis the default prompt does not ask.

    The default prompt's axes are what every video has, whatever it was
    captioned with, so a search over them alone returns the same results
    with or without a profile. An axis only a profile's prompt asks is
    searched when that profile is named.
    """
    core = prompt_axes(load_prompt(DEFAULT_PROMPT))
    asked = AXES if prompt is None else prompt_axes(load_prompt(prompt))
    return tuple(a for a in asked if a not in core)


def search_fields(axes: dict[str, str]) -> tuple[str, dict[str, str]]:
    """A caption as search stores it: the default prompt's axes joined into
    one text, and each profile axis under its own name."""
    own = profile_axes()
    return (", ".join(axes[a] for a in AXES if a not in own and axes.get(a)),
            {a: "" if axes.get(a, "").strip().lower() == ABSENT else axes.get(a, "") for a in own})


def prompt_names() -> list[str]:
    tdir = pkg_files("moment_miner") / "templates"
    return sorted(f.name[len("caption_"):-len(".txt")]
                  for f in tdir.iterdir() if f.name.startswith("caption_"))


def _strip_comments(text: str) -> str:
    """`#` lines carry why a prompt is worded as it is; the model never sees them."""
    return "".join(l for l in text.splitlines(True) if not l.startswith("#")).lstrip()


def load_prompt(name_or_path: str = DEFAULT_PROMPT) -> str:
    """A shipped prompt by name, or any file by path.

    The prompt is a template, not a constant: what a caption names decides
    what can be searched, and that differs per corpus. `general` is the one
    to copy when writing your own.
    """
    # A shipped name wins over a file of that name in the working folder, so
    # the default prompt, which fixes the index's columns, cannot change with
    # where the command runs; `./general` names such a file.
    if name_or_path in prompt_names():
        path = pkg_files("moment_miner") / "templates" / f"caption_{name_or_path}.txt"
    else:
        path = Path(in_container(name_or_path))
        if not path.is_file():
            raise ValueError(f"unknown caption prompt: {name_or_path!r} "
                             f"(shipped: {', '.join(prompt_names())}, or give a file path)")
    text = _strip_comments(path.read_text(encoding="utf-8"))
    # Filled in once here, so a brace the prompt did not mean as a placeholder
    # is refused before any still is made or any caption paid for.
    try:
        text.format(n=0, span=0.0)
    except KeyError as e:
        bad = f"the placeholder {{{' '.join(str(e.args[0]).split())}}}"
    except (IndexError, AttributeError, TypeError, ValueError) as e:
        bad = f"braces that are not a placeholder ({' '.join(str(e).split())})"
    else:
        return text
    raise ValueError(f"caption prompt {name_or_path!r} holds {bad}; only {{n}} and {{span}} "
                     "are filled in, so write a literal brace as {{ or }}")



class MissingCaptionCredentials(RuntimeError):
    """No usable credentials: neither route is available, or the API refused them."""


class CaptionBackend(ABC):
    """Turns one segment's frames into one line of searchable text."""

    name: str
    # Replies that still missed an axis after a retry, over the backend's life.
    unfilled: int = 0

    @abstractmethod
    def caption(self, frames: np.ndarray, span: float) -> dict[str, str]:
        """(k, h, w, 3) uint8 stills of one segment -> one value per axis."""

    def ask(self, images: list[np.ndarray], text: str, max_tokens: int) -> str:
        """Any images and a question -> the reply's text, for a pass that is
        not one caption per segment (`mm mark`)."""
        raise NotImplementedError(f"{self.name} cannot answer a question about images")

    def preflight(self) -> None:
        """Resolve credentials before indexing starts.

        Without this a missing key surfaces on the first segment, inside the
        per-video error handler, which marks every video `error` in the
        manifest for what is a config mistake.
        """


class MockCaptionBackend(CaptionBackend):
    """Deterministic, no network. The backend tests and `make test` use this."""

    name = "mock"

    def caption(self, frames: np.ndarray, span: float) -> dict[str, str]:
        return {"action": f"mock caption of {len(frames)} frames",
                "who": "one person", "scene": f"over {span:.1f}s", "light": "daylight",
                "things": "mock things"}

    def ask(self, images: list[np.ndarray], text: str, max_tokens: int) -> str:
        # Keeps every odd-numbered still the question counts, so tests can
        # tell which segments a reply marks.
        n = int(re.search(r"(\d+) stills", text).group(1))
        return ", ".join(str(k) for k in range(1, n + 1, 2))


def still_times(t0: float, t1: float,
                rate: float = DEFAULT_STILLS_PER_SECOND) -> list[float]:
    """When to take a segment's stills: `rate` a second and at least one, each
    at the centre of an equal slice of [t0, t1]."""
    n = max(1, int((t1 - t0) * rate + 0.5))  # half up: round() halves to even
    return [t0 + (i + 0.5) * (t1 - t0) / n for i in range(n)]


def _encode(frame: np.ndarray) -> str:
    from PIL import Image

    img = Image.fromarray(frame)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.standard_b64encode(buf.getvalue()).decode()


def _find_token(obj) -> str | None:
    """The Claude subscription token from the Claude Code credential file, or None.

    Reads `claudeAiOauth.accessToken` and nothing else: the file also holds
    other services' tokens under the same key name. If Claude Code ever moves
    the entry, captioning should fail for want of credentials, not guess.
    """
    entry = obj.get("claudeAiOauth") if isinstance(obj, dict) else None
    token = entry.get("accessToken") if isinstance(entry, dict) else None
    return token if isinstance(token, str) and token else None


def resolve_credentials(env=None, config_dir=None, *, allow_paid: bool = False,
                       paid_budget_usd: float | None = None) -> dict:
    """The free route, or the paid one only when it was asked for and capped.

    Returns kwargs for anthropic.Anthropic(). The subscription token spends
    session quota; ANTHROPIC_API_KEY spends money. So the token wins whenever it
    exists, and the key is used only when the caller both allows it and states a
    positive budget -- Valya's rule, 2026-09-18: the paid route stays available
    but is never reached by default. Until that day the order was reversed, and
    a key exported for any other reason was enough to turn a caption pass paid;
    the Makefile passes `-e ANTHROPIC_API_KEY` straight into the container.

    The budget is a gate, not a meter: nothing here counts dollars as the pass
    runs. Metering is a separate piece of work, recorded as a next step.
    """
    env = os.environ if env is None else env
    base = Path(config_dir or env.get("CLAUDE_CONFIG_DIR") or (Path.home() / ".claude"))
    cred = base / ".credentials.json"
    if cred.exists():
        try:
            token = _find_token(json.loads(cred.read_text()))
        except (OSError, ValueError) as e:
            what = "cannot be read" if isinstance(e, OSError) else "is not valid JSON"
            raise MissingCaptionCredentials(
                f"{cred} {what} ({e}). Run the command again in case "
                "Claude Code was rewriting the file; if it stays so, sign in to "
                "Claude Code again to have it written anew") from e
        if token:
            return {"auth_token": token}
    key = env.get("ANTHROPIC_API_KEY")
    if key:
        if allow_paid and paid_budget_usd is not None and paid_budget_usd > 0:
            return {"api_key": key}
        raise MissingCaptionCredentials(
            "ANTHROPIC_API_KEY is set but the paid route is refused: it needs "
            "--allow-paid AND --paid-budget-usd above 0 (got "
            f"allow_paid={allow_paid!r}, paid_budget_usd={paid_budget_usd!r}). "
            f"The free route is Claude Code credentials at {cred} -- sign in, or "
            "mount that file into the container."
        )
    raise MissingCaptionCredentials(
        f"no captioning credentials: sign in to Claude Code so that {cred} "
        "exists (mount it into the container). ANTHROPIC_API_KEY is the paid "
        "alternative and needs --allow-paid with a budget. Only `mm caption` "
        "and `mm mark` need either; indexing needs neither."
    )


class ClaudeCaptionBackend(CaptionBackend):
    """Hosted Claude. One request per segment, with the stills it is given,
    sent once more when the reply misses an asked axis."""

    def __init__(self, model: str, max_tokens: int = 200 + THINKING_ROOM, client=None, env=None,
                 allow_paid: bool = False, paid_budget_usd: float | None = None,
                 prompt: str = DEFAULT_PROMPT):
        self.name = model
        self.model = model
        self.prompt = load_prompt(prompt)
        self.axes = prompt_axes(self.prompt)
        self.max_tokens = max_tokens
        self._client = client
        self._env = env
        self._allow_paid = allow_paid
        self._paid_budget_usd = paid_budget_usd
        self._built_with: dict = {}

    @property
    def client(self):
        if self._client is None:
            import anthropic

            creds = self._credentials()
            # The token spends session quota and the key spends money, so a run
            # stays on the route it started on.
            if self._built_with and creds.keys() != self._built_with.keys():
                raise MissingCaptionCredentials(
                    "the captioning credentials changed route during the run; a run "
                    "never switches between the subscription token and "
                    "ANTHROPIC_API_KEY. Rerun `mm caption`; the captions bought so "
                    "far are kept.")
            self._built_with = creds
            kwargs = dict(self._built_with)
            if "auth_token" in kwargs:
                kwargs["default_headers"] = {"anthropic-beta": "oauth-2025-04-20"}
            self._client = anthropic.Anthropic(timeout=REQUEST_TIMEOUT_S, **kwargs)
        return self._client

    def _credentials(self) -> dict:
        return resolve_credentials(env=self._env, allow_paid=self._allow_paid,
                                   paid_budget_usd=self._paid_budget_usd)

    def _wait_for_a_new_token(self) -> None:
        if "auth_token" not in self._built_with:
            return
        deadline = time.monotonic() + TOKEN_REFRESH_WAIT_S
        while True:
            try:
                if self._credentials() != self._built_with:
                    return
            except (ValueError, MissingCaptionCredentials):
                pass  # a half-written file, or a copy with no token yet
            if time.monotonic() >= deadline:
                return
            time.sleep(min(1.0, TOKEN_REFRESH_WAIT_S))

    def preflight(self) -> None:
        self.client

    def _create(self, messages: list, max_tokens: int):
        import anthropic

        for attempt in (1, 2):
            try:
                return self.client.messages.create(
                    model=self.model, max_tokens=max_tokens, messages=messages)
            except anthropic.AuthenticationError as e:
                if attempt == 2:
                    raise MissingCaptionCredentials(
                        f"the API refused the captioning credentials twice, read "
                        f"again in between ({e}). Sign in to Claude Code again (or "
                        "fix ANTHROPIC_API_KEY on the paid route) and rerun `mm "
                        "caption`; the captions bought so far are kept."
                    ) from e
                # Claude Code refreshes its subscription token during a long run
                # and revokes the old one, so the credentials are read again.
                self._wait_for_a_new_token()
                self._client = None

    def caption(self, frames: np.ndarray, span: float) -> dict[str, str]:
        content = [
            {"type": "image",
             "source": {"type": "base64", "media_type": "image/jpeg", "data": _encode(f)}}
            for f in frames
        ]
        content.append({"type": "text",
                        "text": self.prompt.format(n=len(frames), span=span)})
        text = self._ask(content)
        # A reply missing a field is a format slip, and would be stored with
        # every later axis "unclear". Replies vary between identical requests,
        # so one more ask is worth its call; a second miss is counted, so a
        # model or prompt that changes the format shows in the run's totals.
        if not fills_axes(text, self.axes):
            text = self._ask(content)
            if not fills_axes(text, self.axes):
                self.unfilled += 1
        axes = parse_axes(text, self.axes)
        # A label is not a sentence, so each value's first character is
        # lowercased here rather than asked for in the prompt: normalising in
        # code is the same for every backend and cannot drift between runs.
        return {a: v[:1].lower() + v[1:] for a, v in axes.items()}

    def ask(self, images: list[np.ndarray], text: str, max_tokens: int) -> str:
        content = [
            {"type": "image",
             "source": {"type": "base64", "media_type": "image/jpeg", "data": _encode(im)}}
            for im in images
        ]
        content.append({"type": "text", "text": text})
        return self._ask(content, max_tokens)

    def _ask(self, content: list[dict], max_tokens: int | None = None) -> str:
        limit = max_tokens or self.max_tokens
        response = self._create([{"role": "user", "content": content}], limit)
        if getattr(response, "stop_reason", None) == "max_tokens":
            raise RuntimeError(f"the reply was cut off at {limit} tokens")
        return " ".join(
            b.text.strip() for b in response.content if b.type == "text"
        ).strip()


def get_caption_backend(name: str, **kwargs) -> CaptionBackend:
    if name == "mock":
        # The mock captions without a prompt; checking it still refuses one
        # that a real model would refuse, so a mistake fails in tests too.
        prompt_axes(load_prompt(kwargs.get("prompt", DEFAULT_PROMPT)))
        return MockCaptionBackend()
    if name.startswith("claude-"):
        return ClaudeCaptionBackend(name, **kwargs)
    raise ValueError(
        f"unknown caption backend: {name!r} (use a Claude model id such as "
        "claude-haiku-4-5, or 'mock')"
    )


CAPTIONS_DB = "captions.db"
DEFAULT_SET = "default"
EXPORT_COLUMNS = ["id", "video_id", "t0", "t1", *AXES, "caption", "model", "written"]

_AXIS_LIST = ", ".join(AXES)
_AXIS_COLUMNS = "".join(f"    {a} TEXT NOT NULL,\n" for a in AXES)
_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS captions (
    caption_set TEXT NOT NULL,
    id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    t0 REAL NOT NULL,
    t1 REAL NOT NULL,
{_AXIS_COLUMNS}    caption TEXT NOT NULL,
    model TEXT NOT NULL,
    written TEXT NOT NULL,
    PRIMARY KEY (caption_set, id)
);
CREATE INDEX IF NOT EXISTS idx_captions_video ON captions(caption_set, video_id);
"""


class CaptionCache:
    """Every caption bought, in `<data-dir>/captions.db`, read back so a
    segment is never bought twice.

    A caption spends session quota (money, on the API-key route), so the cache
    is kept apart from the index: re-indexing, a model change, prune or a
    deleted index never touches it. Each caption is committed the moment it is
    bought, so a pass that stops midway, however it stops, keeps all it paid
    for. Rows are keyed by segment id, whose video part is a content
    fingerprint, so the same file reached through another mount or after a
    rename finds its captions. A caption set is a name: `default`, or another
    one holding a prompt or model to compare against it.
    """

    def __init__(self, data_dir: str | Path, caption_set: str = DEFAULT_SET):
        self.path = Path(data_dir) / CAPTIONS_DB
        self.caption_set = caption_set
        try:
            writable(self.path).parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(self.path))
            self.conn.executescript(_SCHEMA)
        except (OSError, sqlite3.Error) as e:
            raise RuntimeError(f"cannot write captions to {self.path}: {e}") from e
        self.conn.row_factory = sqlite3.Row

    def check_writable(self) -> None:
        """Raises when a caption could not be stored. Creating a table that
        exists writes nothing, so a read-only file opens without complaint;
        a pass that buys captions asks here first, and one that only reads
        them does not. The check writes the file's header back unchanged: it
        has to touch a page, because SQLite makes its journal only then, and
        that is what a read-only folder refuses."""
        try:
            version = self.conn.execute("PRAGMA user_version").fetchone()[0]
            with self.conn:
                self.conn.execute(f"PRAGMA user_version = {version}")
        except sqlite3.Error as e:
            raise RuntimeError(f"cannot write captions to {self.path}: {e}") from e

    def get(self, seg_id: str) -> dict[str, str] | None:
        row = self.conn.execute(
            f"SELECT {_AXIS_LIST} FROM captions WHERE caption_set = ? AND id = ?",
            (self.caption_set, seg_id)).fetchone()
        return dict(row) if row else None

    def put(self, seg_id: str, t0: float, t1: float, axes: dict[str, str],
            model: str) -> None:
        with self.conn:
            self.conn.execute(
                f"INSERT OR REPLACE INTO captions (caption_set, id, video_id, t0, t1, "
                f"{_AXIS_LIST}, caption, model, written) "
                f"VALUES ({', '.join('?' * (len(AXES) + 8))})",
                (self.caption_set, seg_id, seg_id.split(":")[0], t0, t1,
                 *(axes.get(a, "") for a in AXES), joined(axes), model, date.today().isoformat()))

    def rows(self, video_ids: list[str] | None = None) -> list[dict]:
        """This set's captions, every one or those of these videos, in time order."""
        query = "SELECT * FROM captions WHERE caption_set = ?"
        args: list = [self.caption_set]
        if video_ids is not None:
            query += f" AND video_id IN ({', '.join('?' * len(video_ids))})"
            args += video_ids
        rows = self.conn.execute(query + " ORDER BY video_id, t0", args).fetchall()
        return [{k: r[k] for k in EXPORT_COLUMNS} for r in rows]

    def vote(self, video_id: str) -> None:
        """Collapse the clip-level axes of one video's captions in this set."""
        rows = self.rows([video_id])
        won = vote_clip_axes(rows)
        with self.conn:
            for row in rows:
                if any(row[a] != won[a] for a in CLIP_AXES):
                    row.update(won)
                    self.conn.execute(
                        "UPDATE captions SET scene = ?, light = ?, caption = ? "
                        "WHERE caption_set = ? AND id = ?",
                        (row["scene"], row["light"], joined(row), self.caption_set, row["id"]))

    def sets(self) -> list[tuple[str, int]]:
        """Every caption set in the cache, with its number of captions."""
        return [(r[0], r[1]) for r in self.conn.execute(
            "SELECT caption_set, count(*) FROM captions GROUP BY caption_set ORDER BY caption_set")]

    def export(self, path: str | Path) -> int:
        """This set as CSV, for use outside the tool. Returns the row count."""
        rows = self.rows()
        with Path(path).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=EXPORT_COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        return len(rows)
