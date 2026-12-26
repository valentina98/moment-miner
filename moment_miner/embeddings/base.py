from abc import ABC, abstractmethod

import numpy as np

from ..frames import FRAME_H, FRAME_W


class EmbeddingBackend(ABC):
    """Maps text and video segments into one shared vector space.

    Implementations must L2-normalize outputs so L2 ANN ranking equals
    cosine ranking.
    """

    name: str
    dim: int
    frame_size: tuple[int, int] = FRAME_W, FRAME_H
    _last: dict[bytes, np.ndarray] = {}

    @abstractmethod
    def embed_text(self, texts: list[str]) -> np.ndarray:
        """(len(texts), dim) float32."""

    @abstractmethod
    def embed_frames(self, frames: np.ndarray) -> np.ndarray:
        """(k, h, w, 3) uint8 frames → (k, dim) float32, one L2-normalized row each."""

    def embed_segment(self, frames: np.ndarray) -> np.ndarray:
        """(k, h, w, 3) uint8 frames of one segment → (dim,) float32.

        Pooling lives here rather than in each backend so the per-frame vectors stay
        reachable: `locate` scores them individually to find where in a segment the
        action is, which the mean discards.

        Overlapping segments share frames, and a screen recording repeats them.
        Each one is embedded once, because that is most of the time of a run.
        """
        keys = [f.tobytes() for f in frames]
        known = self._last
        if new := {k: i for i, k in enumerate(keys) if k not in known}:
            known = known | dict(zip(new, self.embed_frames(frames[list(new.values())])))
        self._last = {k: known[k] for k in keys}
        pooled = np.stack([known[k] for k in keys]).mean(axis=0)
        return pooled / np.linalg.norm(pooled)
