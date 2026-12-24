"""Marks: a score from 0 to 9 for each second of a video, from which `mm shorten`
keeps the best part, and `mm caption --only-marked` captions the same part.

A score is judged against the rest of the video, not segment by segment, which
is why the model sees the whole video at once, as numbered grids of one still a
second. It scores and does not choose, because how much it would keep changes
from answer to answer, and which seconds are better than others changes less.
"""
import math
import re
import sqlite3
from bisect import bisect_right
from collections.abc import Iterable
from datetime import date
from pathlib import Path

import numpy as np

from .captions import CAPTIONS_DB, CaptionBackend
from .export import merge_spans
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
# How much of a video is kept unless the user says otherwise. On four videos
# with 48 cuts made by hand, the best half touched 90 to 100% of them, the best
# 30% only 62% in one video.
SHARE = 0.5
# No video is shortened below this: the scores are for stretches of up to 10 s
# and say nothing about where to cut inside one.
SHORTEST_S = 10.0
# Room before and after each part, as `mm search --pad` gives a hit. Two parts
# at most twice this apart grow together.
# revisit: a test against cuts made by hand
PAD_S = 1.0

_STILLS = (
    "{intro} from one {dur:.0f}-second {footage}video, one still every second, numbered "
    "across all images; still k shows the moment k - 0.5 seconds into the video. "
)
PROMPT = _STILLS + (
    "An editor wants to cut this video down to the sections worth keeping: {keep}"
    "anything a viewer would want to see. Divide the whole video into stretches in which "
    "about the same thing happens, none longer than 10 stills, and give each a score: "
    "0 nothing happens, 3 ordinary, 6 worth keeping, 9 the best moments of this video. Use "
    "the whole scale, and judge each stretch against the rest of the video; a striking shot "
    "in which nothing happens can score high too. Answer with the stretches only, from the "
    "first still to the last without a gap, one per line, as first-last:score, for example 1-8:2"
)
# Asked when no stretch reaches this score. Such a video may be thrown away, and
# a real clip can score as low as a blank wall, so this question does not compare
# the parts with each other, and a doubt keeps the video.
# revisit: a video of nothing that scores 6
WORTH_KEEPING = 6
NOTHING_PROMPT = _STILLS + (
    "Its owner wants to know whether the whole video can be thrown away. Judge each "
    "still on its own, not against the rest of the video. List the numbers of the stills "
    "that show {keep}something happening, or a beautiful shot in which nothing happens; "
    "when in doubt, list the still. Answer with the numbers only, comma-separated, or "
    "\"none\"."
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS video_scores (
    video_id TEXT PRIMARY KEY,
    judged REAL NOT NULL,
    scores TEXT NOT NULL,
    model TEXT NOT NULL,
    written TEXT NOT NULL
);
"""


class MarkStore:
    """The scores of each video, beside the captions in `<data-dir>/captions.db`:
    they are paid for like a caption, so they outlive a re-index the same way,
    keyed by the video's content fingerprint.

    Kept as one digit for each second, so that segments of any length and parts
    of any share come from one answer, and with `judged`, the second up to which
    the model saw the video. All 0 for a video with nothing worth keeping."""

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

    def best(self, video_id: str, share: float = SHARE) -> list[int] | None:
        """`best_seconds` of a video, none for one with nothing worth keeping;
        None for one never marked."""
        row = self.conn.execute(
            "SELECT judged, scores FROM video_scores WHERE video_id = ?", (video_id,)).fetchone()
        return row and best_seconds([int(s) for s in row[1]], row[0], share)

    def get(self, segment: dict) -> bool | None:
        """Whether some of the best half of its video falls in a segment; None
        when its video was never marked, or was judged only up to a second before
        the segment's end: another window can reach further into a video that
        breaks off."""
        row = self.conn.execute("SELECT judged FROM video_scores WHERE video_id = ?",
                                (segment["video_id"],)).fetchone()
        if row is None or segment["t1"] > row[0] + TAIL_MIN_S:
            return None
        return any(s < segment["t1"] and s + 1 > segment["t0"]
                   for s in self.best(segment["video_id"]))

    def put(self, video_id: str, judged: float, scores: list[int], model: str) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO video_scores VALUES (?, ?, ?, ?, ?)",
                (video_id, judged, "".join(map(str, scores)), model, date.today().isoformat()))


def with_room(seconds: Iterable[int], duration: float) -> list[tuple[float, float]]:
    """The parts of a video that hold these seconds, with PAD_S around each."""
    return merge_spans((max(0.0, s - PAD_S), min(duration, s + 1 + PAD_S)) for s in seconds)


def best_seconds(scores: list[int], duration: float, share: float) -> list[int]:
    """The seconds with the highest scores that, with their room, fill at most
    `share` of a video, or SHORTEST_S when that is more. Among equal scores
    those with better neighbours go first, which makes longer parts. A second in
    which nothing happens is not kept to fill up the share."""
    around = [sum(scores[max(0, i - 2):i + 3]) for i in range(len(scores))]
    order = sorted((i for i, s in enumerate(scores) if s),
                   key=lambda i: (scores[i], around[i]), reverse=True)
    most = max(share * duration, SHORTEST_S)
    return order[:bisect_right(range(1, len(order) + 1), most, key=lambda n: sum(
        b - a for a, b in with_room(order[:n], duration)))]


def still_times(dur: float) -> list[float]:
    """One still a second: the centre of each second, and of the part second
    at the end, so a segment in the video's tail can be marked too. A part
    second under TAIL_MIN_S gets none."""
    n = max(1, math.ceil((dur - TAIL_MIN_S) / STEP_S))
    return [(k + min(k + STEP_S, dur)) / 2 for k in (i * STEP_S for i in range(n))]


def read_scores(reply: str, n: int) -> list[int]:
    """The score of each of n stills from a reply to PROMPT, stretches such as
    4-7:3. Anything else, and a reply that leaves out a still, is refused: a gap
    would be cut from the video although nobody judged it."""
    scores: list[int | None] = [None] * n
    for x in re.split(r"[\s,]+", re.sub(r"\s*([:\u2013-])\s*", r"\1", reply.strip())):
        m = re.fullmatch(r"(\d+)(?:[-\u2013](\d+))?:(\d)", x)
        if not m:
            raise ValueError(f"the reply is not a list of scores: {reply[:120]!r}")
        first, last = int(m[1]), min(n, int(m[2] or m[1]))
        scores[max(first, 1) - 1:last] = [int(m[3])] * (last - max(first, 1) + 1)
    if None in scores:
        raise ValueError(f"the reply has no score for still {scores.index(None) + 1} of {n}")
    return scores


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
