"""Whether a segment's shot is static or moving.

Nobody searches for "the camera moves", so this is not caption text — it is a
filter you apply to a result set: show me the locked-off shots, or only the
moving ones. The caption prompt is told not to describe the shot at all.

What it measures is **how much of the frame changed**, which is a proxy, not a
camera-motion estimator. A pan changes nearly every pixel; a locked-off camera
watching a small subject changes few. It therefore reads a whip-pan and a
close-up filling the frame the same way, and that is the known limit.

Computed from the frames the embedding pass already decoded, so it costs one
array subtraction per segment and no extra ffmpeg work. That is the only reason
it is measured inside `index_pending` at all: extraction is ~20% of index time,
and a separate pass would pay it twice. The *value* is stored on the segment's
row in `segments_<backend>`, so `--static`/`--moving` filters inside the search
query itself. It does not depend on the embedding, so the price is one copy per
backend, and adding or dropping the tag is a schema change on the vectors. A
backend's own picture size moves it little: by 0.011 at most on 13 clips read at
456x256 and at 683x384.

**The threshold below lies between two groups.** Of 29 full-length segments, the
17 from a camera that stood still score 0.011 to 0.183 and the 12 from a moving
one 0.480 to 0.903. All of them come from one person's cameras, and other footage
can need another threshold. So it is applied at search time (`--static-max`) and
not stored: changing it takes no new index. To measure it again, leave out what is
shorter than a segment, because a few tenths of a second hold little movement.
"""

import math

import numpy as np

# 0-255. Below this a pixel counts as unchanged: sensor noise and compression
# move quiet pixels by a few levels between frames a second apart.
PIXEL_DELTA = 12

# Up to here a shot counts as static.
STATIC_MAX = 0.35


def moving_fraction(frames: np.ndarray) -> float:
    """Mean fraction of pixels that change between consecutive frames; not a
    number for one frame, which says nothing about movement."""
    if frames is None or len(frames) < 2:
        return math.nan
    a = frames.astype(np.int16)
    changed = np.abs(a[1:] - a[:-1]).max(axis=-1) > PIXEL_DELTA
    return float(changed.mean())
