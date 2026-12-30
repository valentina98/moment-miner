"""One page of what unwatched footage holds: a few pictures for each day, each of
another scene. Made from the stored picture vectors, so no model runs."""

import html
from collections import defaultdict
from contextlib import suppress
from datetime import date, datetime
from importlib.resources import files as pkg_files
from pathlib import Path

import numpy as np

from .probe import probe
from .timefmt import fmt_ts

SCENES_A_DAY = 8
# A single short video gets fewer: more pictures would show the same scene again.
SECONDS_A_SCENE = 30
PICTURE_SIDE = 480
TEXT_CHARS = 90


def scenes(vectors: np.ndarray, k: int) -> list[tuple[int, np.ndarray]]:
    """Puts alike pictures into at most `k` groups. Of each group the row of its
    most typical picture, and all of its rows."""
    # Each group begins at the picture least like those before it, so that a scene
    # filmed for a few seconds gets a group beside one filmed for an hour.
    middles = vectors[:1]
    while len(middles) < min(k, len(vectors)):
        middles = np.vstack([middles, vectors[(vectors @ middles.T).max(axis=1).argmin()]])
    for _ in range(25):
        group = (vectors @ middles.T).argmax(axis=1)
        sums = np.zeros_like(middles)
        np.add.at(sums, group, vectors)
        # A group that ran empty keeps its middle.
        middles = np.where(np.isin(np.arange(len(middles)), group)[:, None], sums, middles)
        middles = middles / np.linalg.norm(middles, axis=1, keepdims=True)
    group = (vectors @ middles.T).argmax(axis=1)
    held = [(m, np.flatnonzero(group == j)) for j, m in enumerate(middles)]
    return [(int(rows[(vectors[rows] @ m).argmax()]), rows) for m, rows in held if len(rows)]


def days(segments: list[dict], vectors: np.ndarray, videos: dict) -> list[dict]:
    """The scenes of each day, in the order they were filmed. `videos` holds for each
    video id its `duration` and `shot`, when it was filmed as "2026-05-09T11:08:33"."""
    by_day = defaultdict(list)
    for i, s in enumerate(segments):
        by_day[date.fromisoformat(videos[s["video_id"]]["shot"][:10])].append(i)
    page = []
    for day, rows in sorted(by_day.items()):
        seconds = sum(videos[v]["duration"] or 0 for v in {segments[i]["video_id"] for i in rows})
        filmed = len({segments[i]["video_id"] for i in rows})
        # Short videos of one day can each show something else.
        k = min(SCENES_A_DAY, max(filmed, 1 + int(seconds // SECONDS_A_SCENE)))
        shown = [(segments[rows[i]], len({segments[rows[j]]["video_id"] for j in alike}))
                 for i, alike in scenes(vectors[rows], k)]
        shown.sort(key=lambda s: (videos[s[0]["video_id"]]["shot"], s[0]["video_id"], s[0]["t0"]))
        page.append({"day": day, "seconds": seconds, "videos": filmed, "scenes": shown})
    return page


def count(n: int, what: str) -> str:
    return f"{n} {what}" + "s" * (n != 1)


def shot(video) -> str:
    """When a video of the manifest was filmed, by the clock of its camera."""
    # The date of the file is that of its last copy with some ways of copying.
    with suppress(ValueError):  # no time, or one that is none
        return datetime.fromisoformat((probe(video["path"])["shot_at"] or "")[:19]).isoformat()
    return datetime.fromtimestamp(video["mtime"]).isoformat(timespec="seconds")


def middle(segment: dict) -> float:
    return (segment["t0"] + segment["t1"]) / 2


def build(title: str, page: list[dict], picture) -> str:
    """The page as HTML. `picture(segment)` gives the JPEG at its middle as base64,
    None when there is none."""
    parts = []
    for day in page:
        parts.append(f'<h2>{day["day"]:%A, %d %B %Y}</h2>\n<p class="meta">{count(day["videos"], "video")}, '
                     f'{count(max(1, round(day["seconds"] / 60)), "minute")}</p>\n<div class="scenes">')
        for segment, alike in day["scenes"]:
            jpeg = picture(segment)
            said = segment.get("action") or segment["text"]
            said = said if len(said) <= TEXT_CHARS else said[:TEXT_CHARS].rstrip() + " …"
            where = f"{Path(segment['path']).name}, {fmt_ts(middle(segment))}"
            shown = f'<img src="data:image/jpeg;base64,{jpeg}" alt="">' if jpeg else '<div class="none">no picture</div>'
            parts.append(f'<figure>{shown}<figcaption>{html.escape(said)}<div class="meta">{html.escape(where)}'
                         + (f"<br>stands for {alike} videos" if alike > 1 else "")
                         + "</div></figcaption></figure>")
        parts.append("</div>")
    template = (pkg_files("moment_miner") / "templates" / "overview.html").read_text(encoding="utf-8")
    return template.replace("__TITLE__", html.escape(title)).replace("__DAYS__", "\n".join(parts))
