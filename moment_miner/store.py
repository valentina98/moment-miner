import sys
from datetime import datetime, timedelta
from pathlib import Path

import click
import lancedb
import numpy as np
import pyarrow as pa
from lancedb.index import FTS
from lancedb.query import MatchQuery, MultiMatchQuery
from lancedb.rerankers import RRFReranker
from lancedb.table import CompactionOptions

from .axes import Axes
from .guard import writable

COLUMNS = ["id", "video_id", "path", "t0", "t1", "text"]
# Every write leaves a small file, every later write reads all of them, and
# every version of the table lists them: without merging in between, the time
# and the space of a long pass grow with the square of its videos.
MERGE_EVERY = 50
# A file of this many rows is not merged again, so a merge copies the last
# videos and not the whole table.
MERGED_ROWS = 10_000
# How long a version stays once a newer one has replaced it. Longer than any one
# read takes: a search that runs beside a pass reads the version it opened.
KEEP_VERSIONS = timedelta(minutes=10)


def _drop_after(table) -> timedelta:
    """The age past which every version was replaced over KEEP_VERSIONS ago.

    LanceDB counts a version's age from its writing, and the last one of an
    index left alone for a day is in use until this pass writes: so the newest
    version older than KEEP_VERSIONS stays. KEEP_VERSIONS on top of its age,
    because the merge comes first and the age is counted after it."""
    ages = [datetime.now() - v["timestamp"] for v in table.list_versions()]
    return KEEP_VERSIONS + min((a for a in ages if a > KEEP_VERSIONS), default=KEEP_VERSIONS)


def _compact(store):
    """Compaction is upkeep, not part of what a pass writes: when LanceDB
    refuses it, as it does while another `mm` writes the same table, or cannot
    open the table, the pass still finishes and the next pass that writes
    compacts."""
    try:
        table = store.table
        table.optimize(
            cleanup_older_than=_drop_after(table),
            compaction_options=CompactionOptions(target_rows_per_fragment=MERGED_ROWS))
    except Exception as e:
        print(f"warning: index not compacted ({e}); the next pass that writes "
              "compacts it", file=sys.stderr)


class _InSegmentOrder(RRFReranker):
    """Reciprocal-rank fusion of the `k` best of each ranking, in which rows
    with equal scores rank by video, then by start time.

    Segments of one scene often share a caption word for word, so their BM25
    scores are equal, and the order lance returns equal scores in follows how
    the rows are stored: the ranking would change with a re-index of unchanged
    footage. Lance cuts each ranking to the query's limit before it reaches a
    reranker, so the query asks for more than `k` and the cut to `k` is made
    here, after the ordering, where it cannot split a tied group by storage.
    """

    # shortcut: a group of tied rows that reaches past OVERFETCH * k is still
    # cut by storage order; raise it if such a group shows up (dozens of
    # segments sharing one caption were the most seen, at k = 50).
    OVERFETCH = 4
    TIES = [("video_id", "ascending"), ("t0", "ascending")]

    def __init__(self, k: int, **kwargs):
        super().__init__(**kwargs)
        self.k = k

    def rerank_hybrid(self, query, vector_results, fts_results):
        fused = super().rerank_hybrid(
            query,
            vector_results.sort_by([("_distance", "ascending"), *self.TIES]).slice(0, self.k),
            fts_results.sort_by([("_score", "descending"), *self.TIES]).slice(0, self.k))
        return fused.sort_by([("_relevance_score", "descending"), *self.TIES]).slice(0, self.k)


class SegmentStore:
    """One LanceDB table per embedding backend (dimensions differ)."""

    def __init__(self, data_dir: str | Path, backend_name: str):
        self.db = lancedb.connect(str(writable(Path(data_dir) / "lance")))
        self.table_name = f"segments_{backend_name}"
        self.axes = Axes(data_dir)
        self._videos = 0

    def _names(self) -> list[str]:
        return list(self.db.list_tables().tables)

    @staticmethod
    def backends(data_dir: str | Path) -> list[str]:
        """Every backend with a table here, so a removal reaches each model's rows."""
        db = lancedb.connect(str(writable(Path(data_dir) / "lance")))
        return [n[len("segments_"):] for n in db.list_tables().tables
                if n.startswith("segments_")]

    @property
    def table(self):
        if self.table_name not in self._names():
            raise click.ClickException(
                f"no index for backend {self.table_name!r};"
                f" available: {self._names()} — run `mm index` first"
            )
        return self.db.open_table(self.table_name)

    def add(self, rows: list[dict]):
        if not rows:
            return
        for r in rows:
            r["vector"] = np.asarray(r["vector"], dtype=np.float32)
            # Every row has every axis, empty until a caption fills it.
            for axis in self.axes.defined:
                r.setdefault(axis, "")
        if self.table_name in self._names():
            self._add_axis_columns()
            # The same file reached under two mount roots fingerprints alike, so
            # its rows share an id and search would return the moment twice.
            (
                self.db.open_table(self.table_name)
                .merge_insert("id")
                .when_matched_update_all()
                .when_not_matched_insert_all()
                .execute(rows)
            )
        else:
            self.db.create_table(self.table_name, rows)

    def merge_small_files(self):
        """Counts the videos written; called once a stop here loses nothing of
        this one. The first call merges: a pass that was stopped left its files."""
        if self._videos % MERGE_EVERY == 0:
            _compact(self)
        self._videos += 1

    def _axis_columns(self) -> list[str]:
        """The axes this table has a column for: one defined after the last
        write has none yet."""
        held = self.table.schema.names
        return [a for a in self.axes.defined if a in held]

    def _add_axis_columns(self):
        """Before a write, because LanceDB refuses a row with a field that the
        table has no column for."""
        held = self._axis_columns()
        missing = [a for a in self.axes.defined if a not in held]
        if missing:
            self.table.add_columns([pa.field(a, pa.string()) for a in missing])

    def delete_path(self, path: str):
        if self.table_name in self._names():
            self.table.delete("path = '{}'".format(path.replace("'", "''")))

    def delete_copies(self, video_id: str, path: str):
        """Drop the rows of this content under any other path. Rows with the id
        of a new one were replaced by it; those cut at another stride were not."""
        self.table.delete("video_id = '{}' AND path != '{}'".format(
            video_id, path.replace("'", "''")))

    def segments(self) -> list[dict]:
        """Every row without its vector, for passes that only need the spans."""
        return (
            self.table.search().select([*COLUMNS, *self._axis_columns()])
            .limit(max(self.count(), 1)).to_list()
        )

    def set_texts(self, rows: list[dict]):
        """The searched text and the axes of `rows`, in one write: a
        write takes about as long for a whole video as for one segment."""
        if rows:
            self._add_axis_columns()
            self.table.merge_insert("id").when_matched_update_all().execute(
                [{"id": r["id"], "text": r["text"],
                  **{a: r.get(a) or "" for a in self.axes.defined}} for r in rows])
            self.merge_small_files()

    def rebuild_fts(self):
        """Ends a pass that wrote rows: merges what is left of its small files,
        then rebuilds the full-text indexes over them."""
        _compact(self)
        # The other axes are in `text`, and a filter reads their columns as they are.
        own = self.axes.profile_axes()
        for column in ("text", *(a for a in self._axis_columns() if a in own)):
            self.table.create_index(column, config=FTS(), replace=True)

    def where_parts(self, parts: dict[str, str]) -> list[str]:
        """The conditions that a segment's caption holds each of `parts`, words
        by axis."""
        held = self._axis_columns()
        for axis in parts:
            if axis not in held:
                raise ValueError(f"the index holds no {axis!r} yet: `mm index` on the footage adds "
                                 "it from the stored captions; without captions, run `mm caption`")
        return [self.axes.holds(axis, words) for axis, words in parts.items()]

    def lacking(self, axis: str) -> int:
        """How many segments were written before `axis` had a column."""
        return self.table.count_rows(f"`{axis}` IS NULL")

    def search(self, vec: np.ndarray, query: str, k: int = 50,
               where: str | None = None, axes: tuple[str, ...] = ()) -> list[dict]:
        """The `k` best of the vector and full-text rankings fused by
        reciprocal rank (K=60), as `score`, with each row's own BM25 score as
        `text_score` (0 when only the vector ranking found it). `where`
        filters both rankings before they are cut to `k`.

        The words are matched in `text`, and in each of the profile `axes`
        named; a hit's `text` then carries those axes' values too, so what
        matched is what is shown."""
        axes = [a for a in self._axis_columns() if a in axes]
        words = (MultiMatchQuery(query, ["text", *axes]) if axes
                 else MatchQuery(query, "text"))
        q = (
            self.table.search(query_type="hybrid")
            .vector(np.asarray(vec, dtype=np.float32))
            # Matches the words. A plain string would be parsed, so a quoted
            # phrase fails for want of token positions, and it needs a
            # full-text index; this scans rows no index covers yet.
            .text(words)
            .rerank(_InSegmentOrder(k, return_score="all"))
            .limit(k * _InSegmentOrder.OVERFETCH)
        )
        if where:
            q = q.where(where)
        # No select(): naming the columns makes lance warn that the rankings'
        # own score columns were left out, and `text_score` reads one of them.
        # return_score="all" keeps `_score` on a row both rankings found only
        # from lancedb 0.41 (lancedb#4677), hence the pin in pyproject.toml.
        rows = q.to_list()
        # The text ranking scores only its own top `k`, so a row the vector
        # ranking alone brought in is scored here, by the same full-text query.
        unscored = [r["id"] for r in rows if r["_score"] is None]
        own = {}
        if unscored:
            quoted = ", ".join("'{}'".format(i.replace("'", "''")) for i in unscored)
            own = {r["id"]: r["_score"] for r in
                   self.table.search(words, query_type="fts")
                   .where(f"id IN ({quoted})", prefilter=True)
                   .limit(len(unscored)).to_list()}
        return [dict({c: r[c] for c in COLUMNS}, score=r["_relevance_score"],
                     text_score=r["_score"] or own.get(r["id"], 0.0),
                     text=", ".join(v for v in (r["text"], *(r[a] for a in axes)) if v))
                for r in rows]

    def count(self) -> int:
        if self.table_name not in self._names():
            return 0
        return self.table.count_rows()
