import csv
from collections import defaultdict
from pathlib import Path

from .embeddings.base import EmbeddingBackend
from .search import search
from .store import SegmentStore
from .timefmt import parse_ts


def load_labels(path: str, timed: bool = True) -> list[dict]:
    """The rows of a labels CSV as query, video, t0 and t1, in seconds.

    `timed=False` needs no start and end: a row without them has None for both.
    """
    needed = ("query", "video", "start", "end") if timed else ("query", "video")
    labels = []
    # utf-8-sig: Excel's "CSV UTF-8" starts with a byte-order mark, which would
    # otherwise be part of the first column's name.
    with open(path, newline="", encoding="utf-8-sig") as f:
        # strict: a quote that is never closed is an error, not one long field
        # that holds every row after it.
        rows = csv.DictReader(f, restval="", strict=True)
        try:
            if not set(needed) <= set(rows.fieldnames or ()):
                raise ValueError(f"labels CSV needs columns: {','.join(needed)}")
            for r in rows:
                query, video = r["query"].strip(), r["video"].strip()
                start, end = r.get("start", "").strip(), r.get("end", "").strip()
                has_time = bool(start and end)
                # Unfilled template rows (video/time left blank) are skipped, so
                # the shipped templates can be copied and filled incrementally.
                if not video or (timed and not has_time):
                    continue
                try:
                    t0, t1 = (parse_ts(start), parse_ts(end)) if has_time else (None, None)
                except ValueError as e:
                    raise ValueError(f"line {rows.line_num}: {e}") from None
                if has_time and not t0 < t1:
                    raise ValueError(f"line {rows.line_num}: the end is not after the start")
                labels.append({"query": query, "video": video, "t0": t0, "t1": t1})
        except csv.Error as e:
            raise ValueError(f"after line {rows.line_num}: {e}; check the quotes there") from None
    return labels


def _matches(hit: dict, label: dict) -> bool:
    return (
        Path(hit["path"]).name == label["video"]
        and hit["t1"] > label["t0"]
        and hit["t0"] < label["t1"]
    )


def evaluate(
    labels: list[dict],
    backend: EmbeddingBackend,
    store: SegmentStore,
    k: int = 10,
    axes: tuple[str, ...] = (),
) -> dict:
    """Recall@k and MRR: a label is found if any top-k hit overlaps it."""
    by_query: dict[str, list[dict]] = defaultdict(list)
    for lb in labels:
        by_query[lb["query"]].append(lb)

    per_query = []
    found_total = 0
    reciprocal_ranks = []
    for query, query_labels in by_query.items():
        hits = search(query, backend, store, k=k, axes=axes)
        found = 0
        for lb in query_labels:
            rank = next(
                (i + 1 for i, h in enumerate(hits) if _matches(h, lb)), None
            )
            if rank is not None:
                found += 1
                reciprocal_ranks.append(1.0 / rank)
        found_total += found
        per_query.append({"query": query, "found": found, "total": len(query_labels)})

    return {
        "per_query": per_query,
        "recall": found_total / len(labels) if labels else 0.0,
        "mrr": sum(reciprocal_ranks) / len(labels) if labels else 0.0,
        "k": k,
        "n_labels": len(labels),
    }
