"""Keep marks: one look at a whole video that marks the segments worth
captioning, so `mm caption --only-marked` can leave the rest out.

A mark is judged against the rest of the video, not segment by segment: a
take that is all moves keeps all of them, and a long take with one flip keeps
the flip. That is why the model sees the whole video at once, as numbered
grids of one still a second.
"""
import math
import re
import sqlite3
from datetime import date
from pathlib import Path

import numpy as np

from .captions import CAPTIONS_DB, CaptionBackend
from .frames import extract_stills
from .guard import check_database, writable
from .hostpaths import on_host

# One still a second, 81 tiles of 286x160 on a 2576-px page: the setting that
# caught 71-100% of the hand-cut moves on its tuning videos (check 1c).
STEP_S = 1.0
COLS = 9
TILE_W, TILE_H = 286, 160
# A grid of real 4K stills is ~1.6 MB in base64, and a request may hold
# 128 MB, so 60 grids (4,860 s) leave room for busier footage.
MAX_GRIDS = 60
# Claude 5 models think before they answer unless told not to, and the output
# limit covers that thinking as well as the reply. Haiku 5.5 spent over 1,200
# tokens of it on a 249-still video; the limit only caps what a reply may
# cost, so it is set well above that.
# revisit: a video whose mark request is still cut off at this limit
THINKING_ROOM = 8192
# The last frame starts one frame before the video ends, so the centre of a
# shorter part second can lie past it and find no still. Every segment is
# longer than this, so the second before it covers the same segment.
TAIL_MIN_S = 0.25

_STILLS = (
    "{intro} from one {dur:.0f}-second {footage}video, one still every second, numbered "
    "across all images; still k shows the moment k - 0.5 seconds into the video. "
)
PROMPT = _STILLS + (
    "An editor wants to cut this video down to the sections worth keeping: {keep}"
    "anything a viewer would want to see. Sections where nothing happens are not "
    "important, though a striking shot can still be worth keeping. List the numbers "
    "of the stills worth keeping. Answer with the numbers only, comma-separated, or \"none\"."
)
# Asked when PROMPT found nothing. A video without a mark may be thrown away,
# and two identical requests can disagree, so this one does not compare the
# parts with each other, and a doubt keeps the video.
NOTHING_PROMPT = _STILLS + (
    "Its owner wants to know whether the whole video can be thrown away. Judge each "
    "still on its own, not against the rest of the video. List the numbers of the stills "
    "that show {keep}something happening, or a beautiful shot in which nothing happens; "
    "when in doubt, list the still. Answer with the numbers only, comma-separated, or "
    "\"none\"."
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS video_marks (
    video_id TEXT PRIMARY KEY,
    judged REAL NOT NULL,
    kept TEXT NOT NULL,
    model TEXT NOT NULL,
    written TEXT NOT NULL
);
"""


class MarkStore:
    """What each video has worth keeping, beside the captions in
    `<data-dir>/captions.db`: it is paid for like a caption, so it outlives a
    re-index the same way, keyed by the video's content fingerprint.

    Kept as the seconds the model named ("0-3, 8-9"), not as a mark per
    segment, so that segments of any length are marked from one answer, and
    with `judged`, the second up to which it saw the video. Empty for a video
    with nothing worth keeping."""

    def __init__(self, data_dir: str | Path):
        path = Path(data_dir) / CAPTIONS_DB
        try:
            writable(path).parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(path))
            self.conn.executescript(_SCHEMA)
        except (OSError, sqlite3.Error) as e:
            raise RuntimeError(f"cannot open the marks in {path}: {e}") from e
        self.path = path

    def check_writable(self) -> None:
        """Fail now if a mark could not be stored, before a request is paid
        for. `mm caption --only-marked` only reads marks and does not ask."""
        try:
            check_database(self.conn)
        except sqlite3.Error as e:
            raise RuntimeError(f"cannot write marks to {self.path}: {e}") from e

    def kept(self, video_id: str) -> list[tuple[int, int]] | None:
        """The sections worth keeping as (from, to) in seconds, none for a
        video with nothing worth keeping; None for one never marked."""
        row = self.conn.execute(
            "SELECT kept FROM video_marks WHERE video_id = ?", (video_id,)).fetchone()
        if row is None:
            return None
        return [tuple(int(t) for t in s.split("-")) for s in row[0].split(", ") if s]

    def get(self, segment: dict) -> bool | None:
        """Whether anything worth keeping falls in a segment; None when its
        video was never marked, or was judged only up to a second before the
        segment's end: another window can reach further into a video that
        breaks off."""
        row = self.conn.execute("SELECT judged FROM video_marks WHERE video_id = ?",
                                (segment["video_id"],)).fetchone()
        if row is None or segment["t1"] > row[0] + TAIL_MIN_S:
            return None
        return important(segment["t0"], segment["t1"], self.kept(segment["video_id"]))

    def put(self, video_id: str, judged: float, kept: list[tuple[int, int]], model: str) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO video_marks VALUES (?, ?, ?, ?, ?)",
                (video_id, judged, ", ".join(f"{a}-{b}" for a, b in kept), model, date.today().isoformat()))


def important(t0: float, t1: float, kept: list[tuple[int, int]]) -> bool:
    return any(a < t1 and b > t0 for a, b in kept)


def sections(stills: set[int]) -> list[tuple[int, int]]:
    """Still numbers -> the seconds they stand for, still k for second k-1 to
    k, neighbours joined."""
    out: list[tuple[int, int]] = []
    for k in sorted(stills):
        if out and out[-1][1] == k - 1:
            out[-1] = (out[-1][0], k)
        else:
            out.append((k - 1, k))
    return out


def still_times(dur: float) -> list[float]:
    """One still a second: the centre of each second, and of the part second
    at the end, so a segment in the video's tail can be marked too. A part
    second under TAIL_MIN_S gets none."""
    n = max(1, math.ceil((dur - TAIL_MIN_S) / STEP_S))
    return [(k + min(k + STEP_S, dur)) / 2 for k in (i * STEP_S for i in range(n))]


def kept_numbers(reply: str, n: int) -> set[int]:
    """The still numbers a reply lists, ranges such as 4-7 included, or no
    number for the one word "none". Anything else (prose, a refusal, a count
    echoed back, a timestamp) is refused rather than mined for digits, which
    would mark the wrong seconds, or taken for "none"."""
    if reply.strip(" \n\"'.").lower() == "none":
        return set()
    items = [x for x in re.split(r"[\s,]+", reply.strip()) if x]
    if not items or not all(re.fullmatch(r"\d+(?:[-\u2013]\d+)?", x) for x in items):
        raise ValueError(f"the reply is not a list of still numbers: {reply[:120]!r}")
    kept = set()
    for x in items:
        a, _, b = x.replace("\u2013", "-").partition("-")
        kept.update(range(int(a), int(b or a) + 1))
    kept = {k for k in kept if 1 <= k <= n}
    if not kept:
        raise ValueError(f"the reply names no still from 1 to {n}: {reply[:120]!r}")
    return kept


def grids(stills: np.ndarray) -> list[np.ndarray]:
    """(n, h, w, 3) stills -> pages of COLS x COLS numbered tiles, numbers
    running on from one page to the next. A still keeps its shape inside its
    tile, on white."""
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    per = COLS * COLS
    font = ImageFont.load_default(size=TILE_H // 7)
    pages = []
    for start in range(0, len(stills), per):
        page = stills[start:start + per]
        rows = -(-len(page) // COLS)
        g = Image.new("RGB", (COLS * TILE_W, rows * TILE_H), "white")
        d = ImageDraw.Draw(g)
        for i, still in enumerate(page):
            x, y = (i % COLS) * TILE_W, (i // COLS) * TILE_H
            g.paste(ImageOps.pad(Image.fromarray(still), (TILE_W, TILE_H), color="white"), (x, y))
            label = str(start + i + 1)
            box = d.textbbox((x + 2, y + 1), label, font=font)
            d.rectangle([box[0] - 2, box[1] - 1, box[2] + 2, box[3] + 1], fill="black")
            d.text((x + 2, y + 1), label, fill="yellow", font=font)
        pages.append(np.asarray(g))
    return pages


def ask(backend: CaptionBackend, stills: np.ndarray, dur: float,
        footage: str = "", keep: str = "", prompt: str = PROMPT) -> str:
    """`footage` names the kind of video ("parkour"), `keep` what to look for
    in it ("moves, tricks"); without them the question fits any video."""
    pages = grids(stills)
    n = len(stills)
    intro = (f"These {len(pages)} images are grids of {n} stills, numbered in reading order "
             "(left to right, top to bottom) and continuing from one image to the next,"
             if len(pages) > 1 else
             f"This image is a grid of {n} stills, numbered in reading order "
             "(left to right, top to bottom),")
    # Room for every number and its comma, for a reply that keeps every
    # still, plus THINKING_ROOM; a reply cut off at the limit is refused by
    # the backend.
    text = prompt.format(intro=intro, dur=dur, footage=f"{footage} " if footage else "",
                         keep=f"{keep}, " if keep else "")
    return backend.ask(pages, text, max_tokens=256 + 4 * n + THINKING_ROOM)
