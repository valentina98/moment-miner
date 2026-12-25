import time
from datetime import timedelta

import pytest


def test_tied_scores_rank_in_segment_order_whatever_the_row_order(tmp_path):
    import numpy as np

    from moment_miner.store import SegmentStore

    query = np.eye(8, dtype=np.float32)[0]
    tied = (query + np.eye(8, dtype=np.float32)[1]) / np.sqrt(2)

    def rows(path, starts, text="kong vault over a rail", vec=tied):
        return [{"id": f"{path}:{t0}", "video_id": path, "path": f"/{path}.mp4",
                 "t0": t0, "t1": t0 + 8.0, "text": text, "vector": vec,
                 "motion": 1.0} for t0 in starts]

    def ranked(store):
        return [h["id"] for h in store.search(query, "kong vault", k=20)]

    store = SegmentStore(tmp_path, "mock")
    store.add(rows("a", [8.0, 100.0, 12.0]) + rows("b", [0.0, 4.0])
              + rows("z", [0.0], text="kong vault kong vault", vec=query))
    store.rebuild_fts()
    # The better match leads; the tied rows follow by video, then by time.
    expected = ["z:0.0", "a:8.0", "a:12.0", "a:100.0", "b:0.0", "b:4.0"]
    assert ranked(store) == expected

    # What a re-index does to one video: its rows leave and come back.
    store.delete_path("/a.mp4")
    store.add(rows("a", [100.0, 12.0, 8.0]))
    store.rebuild_fts()
    assert ranked(store) == expected


def test_a_tied_group_larger_than_k_is_cut_in_segment_order(tmp_path):
    import numpy as np

    from moment_miner.store import SegmentStore

    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(6, 8)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    def rows(order):
        return [{"id": f"a:{float(i)}", "video_id": "a", "path": "/a.mp4",
                 "t0": float(i), "t1": i + 8.0, "text": "kong vault over a rail",
                 "vector": vecs[i], "motion": 1.0} for i in order]

    def ranked(store):
        return [h["id"] for h in store.search(vecs[5], "kong vault", k=3)]

    store = SegmentStore(tmp_path, "mock")
    store.add(rows(range(6)))
    store.rebuild_fts()
    first = ranked(store)
    assert len(first) == 3

    store.delete_path("/a.mp4")
    store.add(rows([5, 3, 1, 4, 2, 0]))
    store.rebuild_fts()
    assert ranked(store) == first


def test_texts_are_set_in_one_write_and_change_nothing_else(tmp_path):
    import numpy as np

    from moment_miner.store import SegmentStore

    store = SegmentStore(tmp_path, "mock")
    vecs = np.eye(4, dtype=np.float32)
    rows = [{"id": f"v:{i}.0", "video_id": "v", "path": "/v.mp4", "t0": float(i), "t1": i + 8.0,
             "text": "said", "vector": vecs[i], "motion": 1.0} for i in range(4)]
    store.add([dict(r) for r in rows])
    store.merge_small_files()  # The first call of a pass merges, the next ones do not.
    before = store.table.version
    captioned = [{**r, "text": f"said jump {r['id']}", "move": "kong"} for r in store.segments()[:3]]
    store.set_texts([*captioned, {**captioned[0], "id": "gone:0.0"}])
    assert store.table.version == before + 1

    now = {r["id"]: r for r in store.table.search().limit(10).to_list()}
    assert len(now) == 4
    changed = {r["id"] for r in captioned}
    for i, r in enumerate(rows):
        got = now[r["id"]]
        assert got["text"] == (f"said jump {r['id']}" if r["id"] in changed else "said")
        assert got["move"] == ("kong" if r["id"] in changed else "")
        assert np.array_equal(got["vector"], vecs[i]) and got["t1"] == r["t1"] and got["motion"] == 1.0


def test_a_finished_pass_leaves_the_table_in_one_piece(tmp_path):
    """Each write is its own small file until the pass ends."""
    import numpy as np

    from moment_miner.store import SegmentStore

    vec = np.ones(4, dtype=np.float32) / 2
    store = SegmentStore(tmp_path, "mock")
    for i in range(30):
        row = {"id": f"v{i}:0.0", "video_id": f"v{i}", "path": f"/v{i}.mp4", "t0": 0.0,
               "t1": 8.0, "text": "", "vector": vec, "motion": 1.0}
        store.add([row])
        store.set_texts([{**row, "text": "kong vault over a rail"}])
    assert store.table.stats()["fragment_stats"]["num_fragments"] > 1
    store.rebuild_fts()
    assert store.table.stats()["fragment_stats"]["num_fragments"] == 1
    assert len(store.search(vec, "kong", k=50)) == 30


def test_a_compaction_that_fails_leaves_the_pass_to_finish(tmp_path, capsys, monkeypatch):
    """Another `mm` writing the same table makes LanceDB refuse the compaction."""
    import numpy as np

    from moment_miner.store import SegmentStore

    vec = np.ones(4, dtype=np.float32) / 2
    store = SegmentStore(tmp_path, "mock")
    store.add([{"id": "v:0.0", "video_id": "v", "path": "/v.mp4", "t0": 0.0,
                "t1": 8.0, "text": "kong vault", "vector": vec, "motion": 1.0}])

    def conflict(*a, **kw):
        raise RuntimeError("lance error: Retryable commit conflict for version 9")

    # Each access opens the table afresh, so the class is patched.
    monkeypatch.setattr(type(store.table), "optimize", conflict)
    store.rebuild_fts()
    assert "not compacted" in capsys.readouterr().err
    assert len(store.search(vec, "kong", k=5)) == 1

    # Nor may it turn the video before it, which is done, into a failed one.
    def unreadable():
        raise OSError(24, "Too many open files")

    monkeypatch.setattr(store, "_names", unreadable)
    store.merge_small_files()
    assert "Too many open files" in capsys.readouterr().err


def _video(i):
    import numpy as np

    return [{"id": f"v{i}:0.0", "video_id": f"v{i}", "path": f"/v{i}.mp4", "t0": 0.0, "t1": 8.0,
             "text": "kong vault", "vector": np.eye(4, dtype=np.float32)[i % 4], "motion": 1.0}]


def test_a_long_pass_merges_its_files_and_drops_old_versions_on_the_way(tmp_path, monkeypatch):
    from moment_miner.store import SegmentStore

    monkeypatch.setattr("moment_miner.store.MERGE_EVERY", 5, raising=False)
    monkeypatch.setattr("moment_miner.store.KEEP_VERSIONS", timedelta(0), raising=False)

    def pieces(store):
        return store.table.stats()["fragment_stats"]["num_fragments"], len(store.table.list_versions())

    store = SegmentStore(tmp_path, "mock")
    for i in range(16):
        store.add(_video(i))
        store.merge_small_files()
    assert max(pieces(store)) <= 9
    for r in store.segments():
        store.set_texts([dict(r, text="kong vault over a rail")])
    assert max(pieces(store)) <= 9
    assert {r["id"] for r in store.segments()} == {f"v{i}:0.0" for i in range(16)}
    assert {r["text"] for r in store.segments()} == {"kong vault over a rail"}


def test_runs_that_were_stopped_leave_no_pile_of_files(tmp_path):
    from moment_miner.store import SegmentStore

    for i in range(6):
        store = SegmentStore(tmp_path, "mock")
        for n in (2 * i, 2 * i + 1):
            store.add(_video(n))
            store.merge_small_files()
    assert store.table.stats()["fragment_stats"]["num_fragments"] <= 3
    assert store.count() == 12


@pytest.mark.parametrize("write", [
    lambda store: store.set_texts([dict(_video(1)[0], text="rail")]),
    lambda store: store.delete_path("/v1.mp4"),
], ids=["set_texts", "delete_path"])
def test_a_reader_keeps_the_version_that_was_current_until_a_pass_wrote(tmp_path, monkeypatch, write):
    """Also when that version is older than KEEP_VERSIONS, as in an index last
    written yesterday."""
    from moment_miner.store import SegmentStore

    monkeypatch.setattr("moment_miner.store.KEEP_VERSIONS", timedelta(seconds=1))
    stopped = SegmentStore(tmp_path, "mock")
    for i in range(3):  # Each video in a file of its own.
        stopped.add(_video(i))
    time.sleep(1.5)
    store = SegmentStore(tmp_path, "mock")
    reader = store.table
    write(store)
    store.rebuild_fts()
    assert len(reader.search().limit(99).to_list()) == 3
    # Once it was replaced over KEEP_VERSIONS ago it goes.
    replaced = reader.version
    time.sleep(1.5)
    write(store)
    store.rebuild_fts()
    time.sleep(1.5)
    write(store)
    store.rebuild_fts()
    assert replaced not in [v["version"] for v in store.table.list_versions()]
