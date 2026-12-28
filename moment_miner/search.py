from collections import defaultdict
from collections.abc import Callable

from .embeddings.base import EmbeddingBackend
from .motion import STATIC_MAX
from .store import SegmentStore


def _shows(hit: dict, segment: dict) -> bool:
    """At least half of `segment`, of the same video, is in `hit`."""
    shared = min(hit["t1"], segment["t1"]) - max(hit["t0"], segment["t0"])
    # Exactly half is the normal case, and 9.9 - 3.3 is a little over 6.6.
    return shared >= (segment["t1"] - segment["t0"]) / 2 - 1e-6


def _overlap(a: dict, b: dict) -> bool:
    return a["t0"] < b["t1"] and b["t0"] < a["t1"]


def merge_overlapping(hits: list[dict]) -> list[dict]:
    """NMS over time: absorb lower-ranked hits overlapping a kept hit.

    Two kept hits can grow into each other. The lower one then loses the
    seconds they share: joined, the hits of one long scene would become a
    single one of minutes.

    A hit lists the caption of every segment it shows at least half of, best
    text match first: the moment a merged span covers can sit in a segment the
    fused ranking put below the one it kept. It ranks as the best of them."""
    by_video = defaultdict(list)
    for rank, h in enumerate(hits):
        by_video[h["video_id"]].append((rank, h))
    merged = [m for ranked in by_video.values() for m in _merge_one_video(ranked)]
    return [hit for _, hit in sorted(merged, key=lambda m: m[0])]


def _merge_one_video(ranked: list[tuple[int, dict]]) -> list[tuple[int, dict]]:
    grown: list[dict] = []
    for _, h in ranked:
        for k_ in grown:
            if _overlap(h, k_):
                k_["t0"] = min(k_["t0"], h["t0"])
                k_["t1"] = max(k_["t1"], h["t1"])
                break
        else:
            grown.append(dict(h))
    kept: list[dict] = []
    for k_ in grown:
        for better in kept:
            # Never inside this one: it began outside and grew in from one side.
            if better["t0"] <= k_["t0"]:
                k_["t0"] = max(k_["t0"], better["t1"])
            else:
                k_["t1"] = min(k_["t1"], better["t0"])
        if any(_shows(k_, h) for _, h in ranked):
            kept.append(k_)
            continue
        # Too little is left for a hit: the best one beside it takes that too.
        beside = next(b for b in kept if k_["t0"] == b["t1"] or k_["t1"] == b["t0"])
        beside["t0"] = min(beside["t0"], k_["t0"])
        beside["t1"] = max(beside["t1"], k_["t1"])
    merged = []
    for k_ in kept:
        shown = [(rank, h) for rank, h in ranked if _shows(k_, h)]
        captions, seen = [], set()
        for h in sorted((h for _, h in shown), key=lambda h: -h.get("text_score", 0.0)):
            # Neighbouring segments often share a caption word for word.
            if h.get("text") and h["text"] not in seen:
                seen.add(h["text"])
                captions.append({"t0": h["t0"], "t1": h["t1"], "text": h["text"]})
        rank, best = shown[0]
        merged.append((rank, dict(best, t0=k_["t0"], t1=k_["t1"], captions=captions)))
    return merged


def search(
    query: str,
    backend: EmbeddingBackend,
    store: SegmentStore,
    k: int = 10,
    static: bool | None = None,
    static_max: float = STATIC_MAX,
    axes: tuple[str, ...] = (),
    parts: dict[str, str] | None = None,
    rerank: Callable[[str, list[dict]], list[dict]] | None = None,
    examples: list[tuple[str, float, float]] | None = None,
) -> list[dict]:
    """The `k` best moments for the words of `query`, or, given `examples`
    (`SegmentStore.like`), those most like them; `query` is then not used."""
    # Filtered before ranking, not after, so k results still come back.
    conditions = store.where_parts(parts) if parts else []
    if static is not None:
        # The threshold is applied here rather than at index time so it can be
        # retuned without a re-index. A segment with no motion value matches
        # neither side rather than being guessed at: SQL holds `nan` for larger
        # than every number, hence the 1.
        conditions.append(f"motion < {float(static_max)}" if static else
                          f"motion BETWEEN {float(static_max)} AND 1")
    where = " AND ".join(conditions) or None
    if examples:
        ranked = store.like(examples, where)
    else:
        vec = backend.embed_text([query])[0]
    found: list[dict] = []
    candidates = 50
    while True:
        segments = (ranked.slice(0, candidates).to_pylist() if examples
                    else store.search(vec, query, k=candidates, where=where, axes=axes))
        # The first 50 decide the first hits, their order and their length. When
        # they make fewer than k, more segments only add hits below: merged with
        # the first ones, they would stretch each hit and reorder them all.
        shown = defaultdict(list)
        for h in found:
            shown[h["video_id"]].append(h)
        new = [s for s in segments if not any(_overlap(s, h) for h in shown[s["video_id"]])]
        # Before merging: a merged hit can span a whole video, with too many
        # words to tell which part of it fits. Once, because it is paid for.
        if rerank and new and not found:
            new = rerank(query, new)
        found += merge_overlapping(new)
        if len(found) >= k or len(segments) < candidates:
            return found[:k]
        candidates *= 2
