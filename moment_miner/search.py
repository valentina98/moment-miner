from collections.abc import Callable

from .embeddings.base import EmbeddingBackend
from .motion import STATIC_MAX
from .store import SegmentStore


def merge_overlapping(hits: list[dict]) -> list[dict]:
    """NMS over time: absorb lower-ranked hits overlapping a kept hit.

    A kept hit lists the caption of every segment it absorbed, best text match
    first: the moment a merged span covers can sit in a segment the fused
    ranking put below the one it kept.

    Two kept hits can grow into each other. The lower one then loses the
    seconds they share: joined, the hits of one long scene would become a
    single one of minutes."""
    kept: list[dict] = []
    for h in hits:
        for k_ in kept:
            if k_["video_id"] == h["video_id"] and not (
                h["t1"] <= k_["t0"] or h["t0"] >= k_["t1"]
            ):
                k_["t0"] = min(k_["t0"], h["t0"])
                k_["t1"] = max(k_["t1"], h["t1"])
                k_["merged"].append(h)
                break
        else:
            kept.append(dict(h, merged=[h]))
    rank = {id(h): i for i, h in enumerate(hits)}
    kept = sorted(_without_shared_seconds(kept), key=lambda k_: rank[id(k_["merged"][0])])
    for k_ in kept:
        best_first = sorted(k_.pop("merged"), key=lambda h: -h.get("text_score", 0.0))
        k_["captions"], seen = [], set()
        for h in best_first:
            # Neighbouring segments often share a caption word for word.
            if h.get("text") and h["text"] not in seen:
                seen.add(h["text"])
                k_["captions"].append({"t0": h["t0"], "t1": h["t1"], "text": h["text"]})
    return kept


def _without_shared_seconds(ranked: list[dict]) -> list[dict]:
    """A hit that loses its best segment this way becomes a hit of the best one
    it still holds, with that one's score."""
    kept = []
    for h in ranked:
        for better in kept:
            if better["video_id"] != h["video_id"]:
                continue
            # Never inside this one: it began outside and grew in from one side.
            if better["t0"] <= h["t0"]:
                h["t0"] = max(h["t0"], better["t1"])
            else:
                h["t1"] = min(h["t1"], better["t0"])
            held, moved = [], []
            for m in h["merged"]:
                shares = min(m["t1"], h["t1"]) > max(m["t0"], h["t0"])
                (held if shares else moved).append(m)
            better["merged"] += moved
            h["merged"] = held
            if not held:
                break
        else:
            kept.append(dict(h["merged"][0], t0=h["t0"], t1=h["t1"], merged=h["merged"]))
    return kept


def search(
    query: str,
    backend: EmbeddingBackend,
    store: SegmentStore,
    k: int = 10,
    candidates: int = 50,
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
    hits = store.search(vec, query, k=candidates, where=where, axes=axes)
    # Before merging: a merged hit can span a whole video, with too many words
    # to tell which part of it fits.
    if rerank and hits:
        hits = rerank(query, hits)
    return merge_overlapping(hits)[:k]
