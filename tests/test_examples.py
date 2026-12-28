import json
import os

import numpy as np
import pytest
from click.testing import CliRunner

from moment_miner.cli import main
from moment_miner.manifest import fingerprint
from moment_miner.search import search
from moment_miner.store import SegmentStore

from .conftest import requires_ffmpeg

DIM = 16


def _look(n):
    v = np.zeros(DIM)
    v[n] = 1.0
    return v


JUMP, WALL, PARK = _look(0), _look(1), _look(2)


def _video(name, place, jumps, n=60, start=0):
    """A video of one place in `n` segments, a small part of the picture in
    each different, with a jump in some of them."""
    noise = np.random.default_rng(start).normal(0, 0.02, (n, DIM))
    rows = []
    for i in range(n):
        v = place + noise[i] + (0.3 * JUMP if i in jumps else 0)
        rows.append({"id": f"{name}:{i}", "video_id": name, "path": f"/x/{name}.mp4",
                     "t0": i * 8.0, "t1": i * 8.0 + 8, "text": "jump" if i in jumps else "",
                     "motion": 0.9 if i % 2 else 0.1, "vector": v / np.linalg.norm(v)})
    return rows


JUMP_AT_THE_WALL = ("wall", 16.0, 18.0)


@pytest.fixture
def store(tmp_path):
    store = SegmentStore(tmp_path, "mock")
    store.add(_video("wall", WALL, jumps=(2, 5), start=1)
              + _video("again", WALL, jumps=(7, 11), start=5)
              + _video("park", PARK, jumps=(4, 9, 15), start=2))
    return store


def test_what_happens_counts_and_not_where(store):
    """The example's jump is found in the other place before the segments of its
    own place that show no jump, though those look more like it."""
    best = store.like([JUMP_AT_THE_WALL]).to_pylist()
    assert {r["id"] for r in best[:5]} == {"again:7", "again:11", "park:4", "park:9", "park:15"}
    assert best[4]["score"] > best[5]["score"] + 0.3


def test_the_videos_of_the_examples_are_not_searched(store):
    jump_in_the_park = ("park", 33.0, 35.0)
    found = store.like([JUMP_AT_THE_WALL, jump_in_the_park]).to_pylist()
    assert {r["video_id"] for r in found} == {"again"} and len(found) == 60
    with pytest.raises(ValueError, match="holds no video besides those of the examples"):
        store.like([JUMP_AT_THE_WALL, jump_in_the_park, ("again", 57.0, 59.0)])


def test_a_filter_is_applied_before_the_ranking(store):
    """The jumps are the segments 7 and 11, and 4, 9 and 15; the odd ones move."""
    still = search("", None, store, k=99, static=True, examples=[JUMP_AT_THE_WALL])
    assert still[0]["id"] == "park:4" and len(still) == 60
    moving = search("", None, store, k=4, static=False, examples=[JUMP_AT_THE_WALL])
    assert {h["id"] for h in moving} == {"again:7", "again:11", "park:9", "park:15"}


def test_a_video_of_one_segment_can_be_found(store):
    """Its own average is the segment itself; taken off whole, nothing is left
    to tell a jump by."""
    store.add(_video("jump", PARK, jumps=(0,), n=1, start=3) + _video("none", PARK, (), n=1, start=4))
    score = {r["id"]: r["score"] for r in store.like([JUMP_AT_THE_WALL]).to_pylist()}
    assert score["jump:0"] > score["none:0"] + 0.1


def test_hits_of_an_example_are_merged_like_any_other(tmp_path):
    store = SegmentStore(tmp_path, "mock")
    rows = _video("park", PARK, jumps=(4, 5), start=2)
    for r in rows:
        r["t0"], r["t1"] = r["t0"] / 2, r["t0"] / 2 + 8
    store.add(_video("wall", WALL, jumps=(2,), start=1) + rows)
    hit = search("", None, store, k=1, examples=[JUMP_AT_THE_WALL])[0]
    assert hit["t0"] <= 16.0 and hit["t1"] >= 28.0
    assert [c["text"] for c in hit["captions"]] == ["jump"]


def test_the_long_video_of_an_example_does_not_stretch_the_hits_of_a_short_one(tmp_path):
    store = SegmentStore(tmp_path, "mock")
    rows = _video("park", PARK, jumps=(20,), start=2, n=40)
    for r in rows:
        r["t0"], r["t1"] = r["t0"] / 2, r["t0"] / 2 + 8
    store.add(_video("wall", WALL, jumps=(2,), start=1, n=200) + rows)
    hit = search("", None, store, k=1, examples=[JUMP_AT_THE_WALL])[0]
    assert hit["id"] == "park:20" and hit["t1"] - hit["t0"] < 80


def test_several_examples_count_alike(store):
    """Of two movements, each example alone brings one, and both together both."""
    rows = _video("both", _look(3), jumps=(4,), start=6) + _video("turn", PARK, (), start=7)
    for i, place in ((20, _look(3)), (100, PARK)):
        v = place + 0.3 * _look(5)
        rows[i]["vector"] = v / np.linalg.norm(v)
    store.add(rows)
    jump, turn = ("both", 33.0, 35.0), ("both", 161.0, 163.0)

    def first(*examples):
        return {r["id"] for r in store.like(list(examples)).to_pylist()[:8]}

    jumps = {"wall:2", "wall:5", "again:7", "again:11", "park:4", "park:9", "park:15"}
    assert jumps <= first(jump) and "turn:40" not in first(jump)
    assert "turn:40" in first(turn) and not jumps <= first(turn)
    assert first(jump, turn) == first(turn, jump) == jumps | {"turn:40"}


def test_an_example_stands_for_the_segments_inside_it_or_those_that_hold_its_middle(store):
    """Segments of 8 s every 4 s, as `mm index` cuts them: each of the first
    six shows something else, and so does one segment of another video."""
    rows, far = _video("steps", _look(3), (), start=7), _video("far", _look(4), (), start=8)
    for i in range(6):
        for row, place in ((rows[i], _look(3)), (far[10 * i], _look(4))):
            v = place + 0.3 * _look(8 + i)
            row["vector"] = v / np.linalg.norm(v)
    for i, r in enumerate(rows):
        r["t0"], r["t1"] = i * 4.0, i * 4.0 + 8
    store.add(rows + far)

    def first(n, *examples):
        found = [r["id"] for r in store.like(list(examples)).to_pylist() if r["video_id"] == "far"]
        return {int(i.split(":")[1]) // 10 for i in found[:n]}

    # The middle, 10.5 s, is in the segments of 4 to 12 s and 8 to 16 s.
    assert first(2, ("steps", 10.0, 11.0)) == {1, 2}
    # A hit of a search, 8 to 16 s, with a second added on both sides.
    assert first(1, ("steps", 7.0, 17.0)) == {2}
    assert first(2, ("steps", 7.0, 21.0)) == {2, 3}
    # It touches the segment of 0 to 8 s too, but its middle, 8.75 s, is not in it.
    assert first(2, ("steps", 7.0, 10.5)) == {1, 2}
    # Four segments are inside the long example, and it counts no more than the short one.
    assert first(1, ("steps", 0.0, 20.0), ("steps", 25.0, 27.0)) == {5}


def test_an_example_the_index_has_no_picture_of_is_an_error(store):
    with pytest.raises(ValueError, match="wall.mp4: the index holds no picture at 482.0 s"):
        store.like([JUMP_AT_THE_WALL, ("wall", 481.0, 483.0)])


def _run(data, *args):
    return CliRunner().invoke(main, ["--data-dir", str(data), *args], catch_exceptions=False)


@requires_ffmpeg
def test_a_corrected_project_is_the_next_search(tmp_path, synthetic_video, silent_video):
    data, out = tmp_path / "data", tmp_path / "out"
    silent_video.rename(synthetic_video.with_name("silent.mp4"))
    assert _run(data, "index", str(synthetic_video.parent), "--backend", "mock", "--no-asr",
                "--no-estimate", "--window", "2", "--stride", "1").exit_code == 0
    project = tmp_path / "vaults.llc"
    project.write_text(json.dumps({
        "version": 2, "mediaFileName": "archive/test_video.mp4",
        "cutSegments": [{"start": 2.0, "end": 3.5, "name": "kong"},
                        {"start": 6.0, "end": 7.0, "name": "wrong", "selected": False},
                        {"start": 5.0, "name": "a marker"}]}))
    r = _run(data, "search", "--example", str(project), "--backend", "mock", "-k", "20",
             "--pad", "0", "--json", "-o", str(out))
    assert r.exit_code == 0, r.output
    hits = json.loads(r.stdout)
    assert {h["path"] for h in hits} == {str(synthetic_video.with_name("silent.mp4"))}
    written = json.loads((out / "silent-like-vaults.llc").read_text())
    assert written["cutSegments"][0]["name"].startswith("like vaults? #")


def _index(data, folder):
    assert _run(data, "index", str(folder), "--backend", "mock", "--no-asr",
                "--no-estimate").exit_code == 0


def _project(path, video, *segments):
    path.write_text(json.dumps({"version": 2, "mediaFileName": video, "cutSegments": [
        {"start": a, "end": b, "name": ""} if b else {"start": a, "name": "a marker"}
        for a, b in segments]}))
    return str(path)


@requires_ffmpeg
def test_the_segments_of_every_project_are_examples(tmp_path, synthetic_video, silent_video,
                                                    monkeypatch):
    """Of a project that LosslessCut exported too, which has only the name of
    its video, and without a model."""
    data = tmp_path / "data"
    silent_video.rename(synthetic_video.with_name("silent.mp4"))
    _index(data, synthetic_video.parent)
    # A marker, and a segment past the end of the video, are no examples.
    one = _project(tmp_path / "one.llc", "test_video.mp4", (2.0, 3.5), (5, None), (6.0, 6.4), (11, 12))
    two = _project(tmp_path / "two.llc", "archive/test_video.mp4", (8.0, 9.0))
    seen, like = [], SegmentStore.like
    monkeypatch.setattr(SegmentStore, "like",
                        lambda self, examples, where: seen.extend(examples) or like(self, examples, where))
    monkeypatch.setattr("moment_miner.embeddings.get_backend", None)
    r = _run(data, "search", "--example", one, "--example", two, "--backend", "mock")
    assert r.exit_code == 0, r.output
    assert f"2 example(s) from {synthetic_video}, which is not searched" in r.output
    vid = fingerprint(str(synthetic_video))
    assert seen == [(vid, 2.0, 3.5), (vid, 6.0, 6.4), (vid, 8.0, 9.0)]


@requires_ffmpeg
def test_an_example_that_cannot_be_used_says_why(tmp_path, synthetic_video, silent_video):
    data = tmp_path / "data"

    def search_like(video, *segments):
        project = _project(tmp_path / "p.llc", video, *segments)
        r = _run(data, "search", "--example", project, "--backend", "mock")
        assert r.exit_code == 1
        return r.output

    _index(data, synthetic_video.parent)
    assert "no video besides those of the examples" in search_like("archive/test_video.mp4", (1, 2))
    # Another video of the same name, which cameras use again in each folder.
    (tmp_path / "trip").mkdir()
    silent_video.rename(tmp_path / "trip" / "test_video.mp4")
    assert f"trip{os.sep}test_video.mp4 is not indexed with the model 'mock'" in search_like(
        "trip/test_video.mp4", (1, 2))
    assert "gone.mp4 is not there" in search_like("gone.mp4", (1, 2))
    assert "has no segment" in search_like("archive/test_video.mp4", (1, None))
    assert "lie after the end of its video" in search_like("archive/test_video.mp4", (11, 12))


def test_a_search_takes_words_or_examples(tmp_path):
    project = tmp_path / "p.llc"
    project.write_text("{}")
    for args in ([], ["kong vault", "--example", str(project)]):
        r = _run(tmp_path, "search", *args)
        assert r.exit_code == 2 and "either words or --example PROJECT.llc" in r.output
    r = _run(tmp_path, "search", "--example", str(project), "--rerank")
    assert r.exit_code == 2 and "--rerank compares captions with the words" in r.output
    profile = tmp_path / "profiles" / "mine.yaml"
    profile.parent.mkdir()
    profile.write_text(f"search:\n  example: {project}\n")
    r = _run(tmp_path, "search", "--profile", "mine", "kong vault")
    assert r.exit_code == 2 and "has no option example" in r.output
