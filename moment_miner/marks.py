"""Marks: the parts of a video in which nothing is going on, which `mm shorten`
leaves out and `mm caption --only-marked` does not caption, and its best part.

A part is judged against the rest of the video, not segment by segment, which
is why the model sees the whole video at once, as numbered grids of one still a
second. It is asked what can go and not how good each part is, because its
answers to that agree with each other and leave the moves alone.
"""
import math
import re
import sqlite3
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .captions import CAPTIONS_DB, CaptionBackend
from .export import merge_spans
from .frames import extract_stills
from .guard import check_database, writable
from .hostpaths import on_host
from .manifest import spans_from, spans_text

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
# A shorter part stays in, unless it is the whole video: PROMPT asks for this
# length, and some answers name shorter parts too.
DULL_S = 10
# Room before and after each part that is kept, as `mm search --pad` gives a hit.
# revisit: a test against cuts made by hand
PAD_S = 1.0

_STILLS = (
    "{intro} from one {dur:.0f}-second {footage}video, one still every second, numbered "
    "across all images; still k shows the moment k - 0.5 seconds into the video. "
)
PROMPT = _STILLS + (
    "Raw footage often holds long parts that nobody would miss: the camera runs while people "
    "wait, stand around or walk to a place, or it films the ground or the dark. An editor wants "
    "to cut those out and keep {keep}anything a viewer would want to see, a beautiful shot in "
    "which nothing happens included. List the parts of at least 10 stills in which obviously "
    "nothing is going on, one per line, as cut first-last, for example cut 12-40. A video of "
    "fewer stills can be one such part as a whole. Leave a part out when in doubt; many videos "
    "have none. Then give the best part of the video on a last line, as best first-last. "
    "Answer with these lines only."
)
# Asked when the first answer cuts the whole video. Such a video may be thrown
# away, so this question asks about each still, and a doubt keeps the video.
NOTHING_PROMPT = _STILLS + (
    "Its owner wants to know whether the whole video can be thrown away. Judge each "
    "still on its own, not against the rest of the video. List the numbers of the stills "
    "that show {keep}something happening, or a beautiful shot in which nothing happens; "
    "when in doubt, list the still. Answer with the numbers only, comma-separated, or "
    "\"none\"."
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS video_parts (
    video_id TEXT PRIMARY KEY,
    judged REAL NOT NULL,
    dull TEXT NOT NULL,
    best TEXT NOT NULL,
    model TEXT NOT NULL,
    written TEXT NOT NULL
);
"""

Span = tuple[float, float]


class Mark(NamedTuple):
    """`dull` holds the parts in which nothing is going on, one part from 0 to
    `judged` for a video with nothing worth keeping. `judged` is the second up
    to which the model saw the video."""
    judged: float
    dull: list[Span]
    best: Span


class MarkStore:
    """The mark of each video, beside the captions in `<data-dir>/captions.db`:
    it is paid for like a caption, so it outlives a re-index the same way,
    keyed by the video's content fingerprint. Kept as times, so that it holds
    for segments of any length."""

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

    def of(self, video_id: str) -> Mark | None:
        """The mark of a video, None for one never marked."""
        row = self.conn.execute("SELECT judged, dull, best FROM video_parts WHERE video_id = ?",
                                (video_id,)).fetchone()
        return row and Mark(row[0], spans_from(row[1]), *spans_from(row[2]))

    def get(self, segment: dict) -> bool | None:
        """Whether something is going on in a segment: False when one dull part
        holds all of it. None when its video was never marked, or was judged only
        up to a second before the segment's end: another window can reach further
        into a video that breaks off."""
        mark = self.of(segment["video_id"])
        if mark is None or segment["t1"] > mark.judged + TAIL_MIN_S:
            return None
        return not any(a <= segment["t0"] and min(segment["t1"], mark.judged) <= b
                       for a, b in mark.dull)

    def put(self, video_id: str, mark: Mark, model: str) -> None:
        # Rounded as the parts are, so that a part that ends with the video still does.
        judged = round(mark.judged, 3)
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO video_parts VALUES (?, ?, ?, ?, ?, ?)",
                (video_id, judged, spans_text(mark.dull), spans_text([mark.best]), model,
                 date.today().isoformat()))


def worth_keeping(mark: Mark, duration: float) -> list[Span]:
    """What is left of a video without its dull parts, with PAD_S of room at
    each cut; nothing when it is all dull."""
    parts, start = [], 0.0
    for a, b in mark.dull:
        if a > 0:
            parts.append((start, a + PAD_S))
        if b >= mark.judged:
            return parts
        start = b - PAD_S
    return [*parts, (start, duration)]


def best_part(mark: Mark, duration: float) -> Span:
    return max(0.0, mark.best[0] - PAD_S), min(duration, mark.best[1] + PAD_S)


def spans_of(stills: Iterable[int], n: int, dur: float) -> list[Span]:
    """The seconds that these of the n stills of a video stand for."""
    return [(float(a), dur if b == n else float(b))
            for a, b in merge_spans((k - 1, k) for k in stills)]


def still_times(dur: float) -> list[float]:
    """One still a second: the centre of each second, and of the part second
    at the end, so a segment in the video's tail can be marked too. A part
    second under TAIL_MIN_S gets none."""
    n = max(1, math.ceil((dur - TAIL_MIN_S) / STEP_S))
    return [(k + min(k + STEP_S, dur)) / 2 for k in (i * STEP_S for i in range(n))]


def read_parts(reply: str, n: int) -> tuple[set[int], set[int]]:
    """The stills a reply to PROMPT cuts and those of its best part, of which
    none is cut unless all are. Any other reply is refused. So is one with a
    line that lacks its first word, which happens: it can mean either."""
    dull, best = set(), []
    for line in filter(str.strip, reply.splitlines()):
        m = re.fullmatch(r"\s*(cut|best)\s+(\d+)(?:\s*[-\u2013]\s*(\d+))?\s*", line, re.IGNORECASE)
        stills = set(range(int(m[2]), min(n, int(m[3] or m[2])) + 1)) if m else set()
        if not stills or 0 in stills:
            raise ValueError(f"the reply is not a list of parts: {reply[:120]!r}")
        if m[1].lower() == "cut":
            dull |= stills
        else:
            best.append(stills)
    if len(best) != 1:
        raise ValueError(f"the reply does not name one best part: {reply[:120]!r}")
    return (dull if len(dull) == n else dull - best[0]), best[0]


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


def grids(stills: list[np.ndarray]) -> list[np.ndarray]:
    """(h, w, 3) stills -> pages of COLS x COLS numbered tiles, numbers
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


def ask(backend: CaptionBackend, stills: list[np.ndarray], dur: float,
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
