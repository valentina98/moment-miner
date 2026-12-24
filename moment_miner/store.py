import sys
from pathlib import Path

import click
import lancedb
import numpy as np
from lancedb.index import FTS
from lancedb.query import MatchQuery, MultiMatchQuery
from lancedb.rerankers import RRFReranker

from .captions import profile_axes
from .guard import writable

COLUMNS = ["id", "video_id", "path", "t0", "t1", "text"]



def _compact(table):
    """Compaction is upkeep, not part of what a pass writes: when LanceDB
    refuses it, as it does while another `mm` writes the same table, the pass
    still finishes and the next pass that writes compacts."""
    try:
        table.optimize()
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
            # Every row has every profile axis, empty until a caption fills
            # it, so a search can name an axis on any index.
            for axis in profile_axes():
                r.setdefault(axis, "")
        if self.table_name in self._names():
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

    def delete_path(self, path: str):
        if self.table_name in self._names():
            table = self.table
            # The rows written back after a delete carry every profile axis.
            # A table without those columns refuses them, so the delete would
            # be all that happened: stop before it.
            missing = [a for a in profile_axes() if a not in table.schema.names]
            if missing:
                raise RuntimeError(
                    f"the index has no column for {', '.join(missing)}: it was made before a "
                    "profile's caption parts had columns of their own and has to be "
                    "converted once before it can change")
            table.delete("path = '{}'".format(path.replace("'", "''")))

    def delete_copies(self, video_id: str, path: str):
        """Drop the rows of this content under any other path. Rows with the id
        of a new one were replaced by it; those cut at another stride were not."""
        self.table.delete("video_id = '{}' AND path != '{}'".format(
            video_id, path.replace("'", "''")))

    def segments(self) -> list[dict]:
        """Every row without its vector, for passes that only need the spans."""
        return (
            self.table.search().select([*COLUMNS, *profile_axes()])
            .limit(max(self.count(), 1)).to_list()
        )

    def set_texts(self, rows: list[dict]):
        """The searched text and the profile axes of `rows`, in one write: a
        write takes about as long for a whole video as for one segment."""
        if rows:
            self.table.merge_insert("id").when_matched_update_all().execute(
                [{c: r[c] for c in ("id", "text", *profile_axes())} for r in rows])

    def rebuild_fts(self):
        """Ends a pass that wrote rows: merges what it wrote into few files,
        then rebuilds the full-text indexes over them.

        Every `add`, `set_texts` and `delete_path` leaves its own small file
        and table version. LanceDB asks for `optimize` after more than 20
        writes; it also removes versions older than its default of 7 days,
        which keeps a search that is running while this pass ends readable."""
        _compact(self.table)
        for column in ("text", *profile_axes()):
            self.table.create_index(column, config=FTS(), replace=True)

    def search(self, vec: np.ndarray, query: str, k: int = 50,
               where: str | None = None, axes: tuple[str, ...] = ()) -> list[dict]:
        """The `k` best of the vector and full-text rankings fused by
        reciprocal rank (K=60), as `score`, with each row's own BM25 score as
        `text_score` (0 when only the vector ranking found it). `where`
        filters both rankings before they are cut to `k`.

        The words are matched in `text`, and in each of the profile `axes`
        named; a hit's `text` then carries those axes' values too, so what
        matched is what is shown."""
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


class AxisStore:
    """The caption's axes, one row per segment.

    Its own table: the axes are a property of the captions, not of the
    embedding, so keeping them in `segments_<backend>` would store them once
    per backend and make adding an axis rewrite the table holding the
    vectors. Here an axis can be added,
    recomputed or dropped on its own, and no re-index is needed to gain one.

    The joined caption still goes into the segment row's `text`, because that
    is what the full-text index reads. This table is what a per-axis query
    needs: a search constrains the axes it names, and `who = nobody` is a
    filter, not a phrase to match.
    """

    TABLE = "axes"

    def __init__(self, data_dir: str | Path):
        self.db = lancedb.connect(str(writable(Path(data_dir) / "lance")))

    def _exists(self) -> bool:
        return self.TABLE in list(self.db.list_tables().tables)

    def add(self, rows: list[dict]):
        if not rows:
            return
        if self._exists():
            (
                self.db.open_table(self.TABLE)
                .merge_insert("id")
                .when_matched_update_all()
                .when_not_matched_insert_all()
                .execute(rows)
            )
        else:
            self.db.create_table(self.TABLE, rows)

    def compact(self):
        """As `SegmentStore.rebuild_fts` does for its table, without an index."""
        if self._exists():
            _compact(self.db.open_table(self.TABLE))

    def delete_path(self, path: str, keep_video: str | None = None):
        """`keep_video`: leave the rows made from this content of the file."""
        if self._exists():
            where = "path = '{}'".format(path.replace("'", "''"))
            if keep_video:
                where += f" AND id NOT LIKE '{keep_video}:%'"
            self.db.open_table(self.TABLE).delete(where)

    def all(self) -> list[dict]:
        if not self._exists():
            return []
        return self.db.open_table(self.TABLE).search().limit(0).to_list()

