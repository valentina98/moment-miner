import numpy as np
import pytest

from moment_miner.embeddings.mock import MockBackend
from moment_miner.search import merge_overlapping, search
from moment_miner.store import SegmentStore


def _rows(backend, docs, motion=()):
    rows = [
        {"id": f"v1:{i}", "video_id": "v1", "path": "/x/v1.mp4",
         "t0": float(i * 4), "t1": float(i * 4 + 8), "text": text,
         "vector": backend.embed_text([text])[0]}
        for i, text in enumerate(docs)
    ]
    for row, value in zip(rows, motion):
        row["motion"] = value
    return rows


def test_vector_and_fts_search(tmp_path):
    be = MockBackend()
    store = SegmentStore(tmp_path, be.name)
    store.add(_rows(be, ["athlete performs kong vault", "crowd waiting", "backflip off wall"]))
    store.rebuild_fts()

    hits = search("athlete performs kong vault", be, store, k=2)
    assert hits[0]["id"].startswith("v1:")
    assert hits[0]["text"] == "athlete performs kong vault"
    # The mock's vectors are random, so only the full-text ranking agrees with
    # the query here, and agreement is what reciprocal-rank fusion rewards.
    assert search("backflip", be, store, k=1)[0]["text"] == "backflip off wall"


def _many(be, videos, segments):
    return [dict(row, id=f"{video}:{row['t0']}", video_id=video, path=f"/x/{video}.mp4")
            for video in (f"v{n}" for n in range(videos))
            for row in _rows(be, [f"{video} jump {i}" for i in range(segments)])]


def test_as_many_hits_as_asked_for_come_back_when_that_many_exist(tmp_path):
    """Neighbouring segments share half their time and become one hit, so 80
    hits need more than 80 segments looked at."""
    be = MockBackend()
    store = SegmentStore(tmp_path, be.name)
    store.add(_many(be, videos=80, segments=2))
    assert len(search("jump", be, store, k=80)) == 80


def test_a_longer_list_adds_hits_below_and_leaves_the_first_ones_as_they_are(tmp_path):
    be = MockBackend()
    store = SegmentStore(tmp_path, be.name)
    store.add(_many(be, videos=6, segments=60))
    few, many = search("jump", be, store, k=10), search("jump", be, store, k=60)
    assert many[:10] == few and len(many) == 60
    for i, a in enumerate(many):
        assert not any(a["video_id"] == b["video_id"] and a["t0"] < b["t1"] and b["t0"] < a["t1"]
                       for b in many[:i])


def test_a_hit_in_a_small_archive_is_not_the_whole_video(tmp_path):
    be = MockBackend()
    store = SegmentStore(tmp_path, be.name)
    store.add(_rows(be, [f"crowd waiting {i}" for i in range(4)] + ["double cork"]
                    + [f"crowd leaving {i}" for i in range(5)]))
    hits = search("double cork", be, store)
    assert (hits[0]["t0"], hits[0]["t1"]) != (0, 44) and hits[0]["t1"] - hits[0]["t0"] <= 12
    assert hits[0]["t0"] <= 16 and hits[0]["t1"] >= 24


def test_every_second_of_a_small_archive_is_in_a_hit(tmp_path):
    be = MockBackend()
    store = SegmentStore(tmp_path, be.name)
    store.add(_rows(be, [f"jump {i}" for i in range(40)]))
    hits = sorted((h["t0"], h["t1"]) for h in search("jump 7", be, store, k=100))
    assert len(hits) > 5
    assert hits[0][0] == 0 and hits[-1][1] == 164
    assert all(a[1] == b[0] for a, b in zip(hits, hits[1:]))


def test_a_hit_in_a_small_archive_lists_the_caption_of_every_segment_it_shows(tmp_path):
    be = MockBackend()
    store = SegmentStore(tmp_path, be.name)
    store.add(_rows(be, [f"jump {i}" for i in range(10)]))
    for hit in search("jump 7", be, store, k=100):
        assert {c["text"] for c in hit["captions"]} == {
            f"jump {i}" for i in range(10)
            if min(hit["t1"], i * 4 + 8) - max(hit["t0"], i * 4) >= 4}


def test_a_search_ends_when_the_table_appears_while_it_counts(tmp_path, monkeypatch):
    be = MockBackend()
    store = SegmentStore(tmp_path, be.name)
    store.add(_rows(be, ["jump", "crowd"]))
    monkeypatch.setattr(store, "count", lambda where=None: 0)
    assert search("jump", be, store)


def test_a_new_table_is_searchable_before_its_index_is_rebuilt(tmp_path):
    """An index pass stopped before rebuild_fts leaves rows no full-text index
    covers; their words must still match."""
    be = MockBackend()
    store = SegmentStore(tmp_path, be.name)
    store.add(_rows(be, ["athlete performs kong vault", "crowd waiting"]))
    store.add([dict(_rows(be, ["backflip off wall"])[0], id="v1:9")])
    assert search("backflip", be, store, k=1)[0]["id"] == "v1:9"


def test_a_quoted_query_still_matches_its_words(tmp_path):
    be = MockBackend()
    store = SegmentStore(tmp_path, be.name)
    store.add(_rows(be, ["crowd waiting", "double cork off a wall"]))
    assert search('"double cork"', be, store, k=1)[0]["text"] == "double cork off a wall"


def test_second_mount_root_upserts_rather_than_duplicating(tmp_path):
    be = MockBackend()
    store = SegmentStore(tmp_path, be.name)
    docs = ["athlete performs kong vault", "crowd waiting"]
    store.add(_rows(be, docs))
    again = _rows(be, docs)
    for r in again:
        r["path"] = "/other/root/v1.mp4"
    store.add(again)

    assert store.count() == len(docs)
    assert {r["path"] for r in store.search(be.embed_text(docs)[0], docs[0])} == {
        "/other/root/v1.mp4"
    }


def test_merge_overlapping():
    hits = [
        {"id": "1", "video_id": "v", "t0": 4.0, "t1": 12.0, "score": 0.9},
        {"id": "2", "video_id": "v", "t0": 8.0, "t1": 16.0, "score": 0.5},
        {"id": "3", "video_id": "v", "t0": 40.0, "t1": 48.0, "score": 0.4},
        {"id": "4", "video_id": "w", "t0": 8.0, "t1": 16.0, "score": 0.3},
    ]
    merged = merge_overlapping(hits)
    assert len(merged) == 3
    assert merged[0]["t0"] == 4.0 and merged[0]["t1"] == 16.0
    assert merged[0]["captions"] == []


def _merged(*segments):
    """Hits for segments given as (start, end), best first."""
    hits = merge_overlapping([{"video_id": "a", "t0": t0, "t1": t1, "text": f"{t0}-{t1}"}
                              for t0, t1 in segments])
    return [(h["t0"], h["t1"], [c["text"] for c in h["captions"]]) for h in hits]


def test_a_lower_hit_loses_the_seconds_that_a_better_one_shows():
    assert _merged((0, 8), (8, 16), (4, 12)) == [
        (0, 12, ["0-8", "8-16", "4-12"]), (12, 16, ["8-16"])]
    assert _merged((8, 16), (0, 8), (4, 12)) == [
        (4, 16, ["8-16", "0-8", "4-12"]), (0, 4, ["0-8"])]
    # Segments of 6.6 s, whose halves are not exact numbers.
    assert _merged((0, 6.6), (6.6, 13.2), (3.3, 9.9)) == [
        (0, 9.9, ["0-6.6", "6.6-13.2", "3.3-9.9"]), (9.9, 13.2, ["6.6-13.2"])]


def test_hits_apart_keep_their_seconds():
    assert _merged((0, 8), (16, 24)) == [(0, 8, ["0-8"]), (16, 24, ["16-24"])]
    assert _merged((16, 24), (0, 8)) == [(16, 24, ["16-24"]), (0, 8, ["0-8"])]


def test_a_hit_that_two_better_ones_cover_together_is_gone():
    assert _merged((16, 24), (0, 8), (8, 16), (12, 20), (4, 12)) == [
        (12, 24, ["16-24", "8-16", "12-20"]), (0, 12, ["0-8", "8-16", "4-12"])]


def test_a_leftover_under_half_a_segment_goes_to_the_hit_beside_it():
    # A 30 s video: its last segment, 22-30, starts between two of the others.
    assert _merged((12, 20), (22, 30), (16, 24), (20, 28)) == [
        (12, 30, ["12-20", "22-30", "16-24", "20-28"])]
    assert _merged((10, 18), (0, 8), (6, 14), (2, 10)) == [
        (0, 18, ["10-18", "0-8", "6-14", "2-10"])]
    assert _merged((60, 68), (12, 20), (22, 30), (16, 24), (20, 28)) == [
        (60, 68, ["60-68"]), (12, 30, ["12-20", "22-30", "16-24", "20-28"])]


def test_a_hit_lists_no_caption_of_another_video():
    hits = merge_overlapping([{"video_id": v, "t0": 0, "t1": 8, "text": v} for v in "ab"])
    assert [[c["text"] for c in h["captions"]] for h in hits] == [["a"], ["b"]]


def test_a_hit_ranks_as_the_best_segment_it_shows_half_of():
    segments = [(0, 8, 0.9), (8, 16, 0.8), (40, 48, 0.7), (14, 22, 0.6), (4, 12, 0.5), (10, 18, 0.4)]
    hits = merge_overlapping([{"video_id": "a", "t0": t0, "t1": t1, "score": s}
                              for t0, t1, s in segments])
    assert [(h["t0"], h["t1"], h["score"]) for h in hits] == [
        (0, 18, 0.9), (40, 48, 0.7), (18, 22, 0.6)]


def test_each_row_keeps_its_own_text_score(tmp_path):
    be = MockBackend()
    store = SegmentStore(tmp_path, be.name)
    store.add(_rows(be, ["cliff diving preparation", "cliff jumping", "walking on a beach"]))
    store.rebuild_fts()
    rows = store.search(be.embed_text(["cliff jump"])[0], "cliff jump")
    scores = {r["text"]: r["text_score"] for r in rows}
    assert scores["cliff jumping"] > scores["cliff diving preparation"] > 0
    assert scores["walking on a beach"] == 0.0


def test_a_row_past_the_text_rankings_cut_still_gets_its_text_score(tmp_path):
    from lancedb.query import MatchQuery

    be = MockBackend()
    store = SegmentStore(tmp_path, be.name)
    long = "a slow long jump over a low brick wall in the park"
    store.add(_rows(be, ["jump", "jump jump", "a jump", "jump down", "big jump",
                         "jump up", "jump off", "high jump", long]))
    store.rebuild_fts()
    rows = {r["text"]: r for r in store.search(be.embed_text([long])[0], "jump", k=3)}
    assert long in rows, "the vector ranking should bring it in"
    own = {r["text"]: r["_score"] for r in
           store.table.search(MatchQuery("jump", "text"), query_type="fts").limit(20).to_list()}
    assert rows[long]["text_score"] == own[long] > 0


def test_a_merged_hit_lists_every_caption_best_text_match_first():
    hits = [
        {"id": "1", "video_id": "v", "t0": 0.0, "t1": 8.0, "score": 0.9,
         "text": "cliff diving preparation", "text_score": 0.44},
        {"id": "2", "video_id": "v", "t0": 4.0, "t1": 12.0, "score": 0.5,
         "text": "standing on a rock", "text_score": 0.0},
        {"id": "3", "video_id": "v", "t0": 8.0, "t1": 16.0, "score": 0.4,
         "text": "cliff jumping", "text_score": 1.45},
    ]
    (hit,) = merge_overlapping(hits)
    assert (hit["t0"], hit["t1"]) == (0.0, 16.0)
    assert [c["text"] for c in hit["captions"]] == [
        "cliff jumping", "cliff diving preparation", "standing on a rock"]
    assert hit["captions"][0] == {"t0": 8.0, "t1": 16.0, "text": "cliff jumping"}


def test_mock_backend_deterministic():
    be = MockBackend()
    v1 = be.embed_text(["hello"])[0]
    v2 = be.embed_text(["hello"])[0]
    assert np.allclose(v1, v2)
    assert abs(np.linalg.norm(v1) - 1.0) < 1e-5


def test_static_filter_uses_the_motion_value(tmp_path):
    be = MockBackend()
    store = SegmentStore(tmp_path, be.name)
    store.add(_rows(be, ["athlete performs kong vault", "crowd waiting"], motion=[0.05, 0.90]))

    q = "athlete performs kong vault"
    assert [h["id"] for h in search(q, be, store, k=5, static=True)] == ["v1:0"]
    assert [h["id"] for h in search(q, be, store, k=5, static=False)] == ["v1:1"]


def test_the_threshold_is_applied_at_search_time_not_stored(tmp_path):
    """The whole point of keeping the float: retuning must not need a re-index."""
    be = MockBackend()
    store = SegmentStore(tmp_path, be.name)
    store.add(_rows(be, ["athlete performs kong vault"], motion=[0.40]))

    q = "athlete performs kong vault"
    # 0.40 is moving under the 0.35 default and static once the cut moves up.
    assert search(q, be, store, k=5, static=True) == []
    assert [h["id"] for h in search(q, be, store, k=5, static=True,
                                    static_max=0.5)] == ["v1:0"]


@pytest.mark.parametrize("none", [None, float("nan")])
def test_segments_with_no_motion_value_drop_out_of_a_filtered_search(tmp_path, none):
    """Guessing a value would silently put moving shots into a --static result."""
    be = MockBackend()
    store = SegmentStore(tmp_path, be.name)
    store.add(_rows(be, ["athlete performs kong vault", "crowd waiting"], motion=[none, 0.90]))

    q = "athlete performs kong vault"
    assert search(q, be, store, k=5, static=True) == []
    assert [h["id"] for h in search(q, be, store, k=5, static=False)] == ["v1:1"]
    assert search(q, be, store, k=5)[0]["id"] == "v1:0"


def test_a_caption_two_merged_segments_share_is_listed_once():
    hits = [
        {"id": str(i), "video_id": "v", "t0": t0, "t1": t0 + 8, "score": 1 - i / 10,
         "text": text, "text_score": 1.0}
        for i, (t0, text) in enumerate([(0.0, "kong vault"), (4.0, "kong vault"),
                                        (8.0, "landing")])
    ]
    (hit,) = merge_overlapping(hits)
    assert [c["text"] for c in hit["captions"]] == ["kong vault", "landing"]
