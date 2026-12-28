"""Find the videos that lie on their side: filmed with the camera held upright,
in a file that does not say so."""
import csv
from pathlib import Path

import numpy as np

from .embeddings.base import EmbeddingBackend
from .evaluate import delimiter
from .frames import FRAME_W, extract_stills
from .hostpaths import in_container
from .probe import probe

TURNS = (0, 90, 180, 270)
COLUMNS = ["picture", "video", "rotate", "file_says"]
# The best of six pairs of texts on 106 clips of one camera (#222): it named 6 of
# the 7 clips on their side, and 3 of the 99 others.
UPRIGHT, ON_ITS_SIDE = "a photo", "a photo lying on its side"
# Where in a video its stills are taken. With one or two of them it named two more
# upright clips, or missed one more on its side.
AT = (0.25, 0.5, 0.75)


def turned(stills: np.ndarray, by: int) -> np.ndarray:
    """(k, h, w, 3) stills turned clockwise by `by` degrees."""
    return np.ascontiguousarray(np.rot90(stills, -(by // 90), axes=(1, 2)))


def suggest(path: str, backend: EmbeddingBackend) -> tuple[int, np.ndarray]:
    """How far to turn a video clockwise to have it upright, 0, 90 or 270, and
    the stills it was judged by. One that stands on its head is not found: looking
    for those too takes a third longer, and in the test there was none."""
    duration = probe(path)["duration"]
    stills = extract_stills(path, [duration * at for at in AT], FRAME_W)
    if not stills:
        raise RuntimeError("no still could be read")
    if len({still.shape for still in stills}) > 1:
        raise RuntimeError("its picture changes its shape, so no one turn fits all of it")
    stills = np.stack(stills)
    upright, on_its_side = backend.embed_text([UPRIGHT, ON_ITS_SIDE])

    def uprightness(by: int) -> float:
        mean = backend.embed_frames(turned(stills, by)).mean(axis=0)
        return float(mean @ (upright - on_its_side) / np.linalg.norm(mean))

    return max((0, 90, 270), key=uprightness), stills


def save_picture(stills: np.ndarray, by: int, out: Path) -> None:
    """The stills as the file shows them, and below them turned by `by`."""
    from PIL import Image

    rows = [np.concatenate(s, axis=1) for s in (stills, turned(stills, by))]
    page = np.full((sum(len(r) for r in rows), max(r.shape[1] for r in rows), 3), 255, np.uint8)
    top = 0
    for row in rows:
        page[top:top + len(row), :row.shape[1]] = row
        top += len(row)
    Image.fromarray(page).save(out, quality=85)


def read_list(path: str | Path) -> list[tuple[str, int, int | None]]:
    """(video, degrees clockwise, how far its file itself turned it when the list was
    made, if the list says so) for each line of a list of `mm rotate-suggest`."""
    # utf-8-sig: Excel's "CSV UTF-8" starts with a byte-order mark.
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = csv.DictReader(f, restval="", strict=True, delimiter=delimiter(f))
        try:
            if not {"video", "rotate"} <= set(rows.fieldnames or ()):
                raise ValueError("the list needs the columns video,rotate")
            found = []
            for r in rows:
                if not (video := r["video"].strip()):
                    continue
                if r["rotate"].strip() not in map(str, TURNS):
                    raise ValueError(f"line {rows.line_num}: rotate is one of "
                                     f"{', '.join(map(str, TURNS))}, not {r['rotate']!r}")
                said = (r.get("file_says") or "").strip()
                found.append((in_container(video), int(r["rotate"]), int(said) if said else None))
        except csv.Error as e:
            raise ValueError(f"after line {rows.line_num}: {e}; check the quotes there") from None
    return found
