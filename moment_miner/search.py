from collections.abc import Callable

from .embeddings.base import EmbeddingBackend
from .motion import STATIC_MAX
from .store import SegmentStore


def _shows(hit: dict, segment: dict) -> bool:
    """At least half of `segment` is in `hit`."""
    shared = min(hit["t1"], segment["t1"]) - max(hit["t0"], segment["t0"])
    # Exactly half is the normal case, and 9.9 - 3.3 is a little over 6.6.
    return (hit["video_id"] == segment["video_id"]
            and shared >= (segment["t1"] - segment["t0"]) / 2 - 1e-6)


def merge_overlapping(hits: list[dict]) -> list[dict]:
    """NMS over time: absorb lower-ranked hits overlapping a kept hit.

    Two kept hits can grow into each other. The lower one then loses the
    seconds they share: joined, the hits of one long scene would become a
    single one of minutes.

    A hit lists the caption of every segment it shows at least half of, best
    text match first: the moment a merged span covers can sit in a segment the
    fused ranking put below the one it kept. It ranks as the best of them."""
    grown: list[dict] = []
    for h in hits:
        for k_ in grown:
            if k_["video_id"] == h["video_id"] and not (
                h["t1"] <= k_["t0"] or h["t0"] >= k_["t1"]
            ):
                k_["t0"] = min(k_["t0"], h["t0"])
                k_["t1"] = max(k_["t1"], h["t1"])
                break
        else:
            grown.append(dict(h))
    kept: list[dict] = []
    for k_ in grown:
        same_video = [b for b in kept if b["video_id"] == k_["video_id"]]
        for better in same_video:
            # Never inside this one: it began outside and grew in from one side.
            if better["t0"] <= k_["t0"]:
                k_["t0"] = max(k_["t0"], better["t1"])
            else:
                k_["t1"] = min(k_["t1"], better["t0"])
        if any(_shows(k_, h) for h in hits):
            kept.append(k_)
            continue
        # Too little is left for a hit: the best one beside it takes that too.
        beside = next(b for b in same_video if k_["t0"] == b["t1"] or k_["t1"] == b["t0"])
        beside["t0"] = min(beside["t0"], k_["t0"])
        beside["t1"] = max(beside["t1"], k_["t1"])
    merged = []
    for k_ in kept:
        shown = [i for i, h in enumerate(hits) if _shows(k_, h)]
        captions, seen = [], set()
        for h in sorted((hits[i] for i in shown), key=lambda h: -h.get("text_score", 0.0)):
            # Neighbouring segments often share a caption word for word.
            if h.get("text") and h["text"] not in seen:
                seen.add(h["text"])
                captions.append({"t0": h["t0"], "t1": h["t1"], "text": h["text"]})
        merged.append((shown[0], dict(hits[shown[0]], t0=k_["t0"], t1=k_["t1"],
                                      captions=captions)))
    return [hit for _, hit in sorted(merged, key=lambda m: m[0])]


def search(
    query: str,
    backend: EmbeddingBackend,
    store: SegmentStore,
    k: int = 10,
    static: bool | None = None,
    static_max: float = STATIC_MAX,
    axes: tuple[str, ...] = (),
    rerank: Callable[[str, list[dict]], list[dict]] | None = None,
) -> list[dict]:
    where = None
    if static is not None:
        # Filtered before ranking, not after, so k results still come back.
        # The threshold is applied here rather than at index time so it can be
        # retuned without a re-index. A segment with no motion value matches
        # neither side rather than being guessed at.
        where = f"motion {'<' if static else '>='} {float(static_max)}"
    vec = backend.embed_text([query])[0]
    # More than k, because overlapping ones become one hit. Not fewer than 50:
    # the two rankings are fused over these, so their number changes the order.
    hits = store.search(vec, query, k=max(50, 5 * k), where=where, axes=axes)
    # Before merging: a merged hit can span a whole video, with too many words
    # to tell which part of it fits.
    if rerank and hits:
        hits = rerank(query, hits)
    return merge_overlapping(hits)[:k]
