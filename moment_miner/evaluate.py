import csv
from collections import defaultdict
from pathlib import Path, PureWindowsPath

from .embeddings.base import EmbeddingBackend
from .hostpaths import in_container, on_host
from .search import search
from .store import SegmentStore
from .timefmt import parse_ts


def delimiter(f) -> str:
    """What separates the columns of an open CSV file: Excel saves one with
    semicolons where a comma is the decimal sign, as in German."""
    header = f.readline()
    f.seek(0)
    return ";" if header.count(";") > header.count(",") else ","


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
        rows = csv.DictReader(f, restval="", strict=True, delimiter=delimiter(f))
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


def file_names(video: str) -> set[str]:
    """The names that a label's `video` can mean: `2026\\C1.MP4` is a file in a folder
    as Windows writes it, and elsewhere it can be a file of that name."""
    return {Path(video).name, PureWindowsPath(video).name}


def names(video: str, path: str | Path) -> bool:
    """Whether a label's `video` is the one at `path`: a file name, or the end of
    a path such as `2026/C0001.MP4`, because cameras use their names again. Or a
    whole path as the host has it."""
    parts = Path(path).parts
    ends = Path(video).parts, Path(in_container(video.replace("\\", "/"))).parts
    return any(parts[-len(end):] == end for end in ends if end)


def shortest_name(path: str | Path, others) -> str:
    """As much of the end of `path` as it takes to tell it from all `others`."""
    parts = Path(path).parts
    ends = ("/".join(parts[-n:]) for n in range(1, len(parts)))
    same = {str(o) for o in others if Path(o).name == parts[-1]} - {str(path)}
    return next((e for e in ends if not any(names(e, o) for o in same)), on_host(path))


def evaluate(
    labels: list[dict],
    backend: EmbeddingBackend,
    store: SegmentStore,
    k: int = 10,
    axes: tuple[str, ...] = (),
    copies: dict[str, set[str]] | None = None,
) -> dict:
    """Recall@k and MRR: a label is found if any top-k hit overlaps it. The index
    holds one path of a video; `copies` are all it has, by video id."""
    paths, ids = defaultdict(set), defaultdict(set)
    for s in store.segments():
        paths[s["video_id"]].add(s["path"])
    for vid in paths:
        paths[vid] |= (copies or {}).get(vid, set())
        for p in paths[vid]:
            ids[Path(p).name].add(vid)
    meant = {}
    for video in sorted({lb["video"] for lb in labels}):
        fits = {vid: p for name in file_names(video) for vid in ids[name]
                for p in sorted(paths[vid]) if names(video, p)}
        meant[video] = fits.keys()
        if len(fits := sorted(fits.values())) > 1:
            raise ValueError(f"{video} is the name of {len(fits)} indexed videos: "
                             f"{', '.join(map(on_host, fits))}. Name the folder too in the labels, "
                             f"such as {shortest_name(fits[0], fits)}")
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
                (i + 1 for i, h in enumerate(hits) if h["video_id"] in meant[lb["video"]]
                 and h["t1"] > lb["t0"] and h["t0"] < lb["t1"]), None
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
