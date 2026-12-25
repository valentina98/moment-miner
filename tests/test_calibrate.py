import json

import pytest

from moment_miner.calibrate import add_indexed, calibrate, estimate, load_rate, load_speed, machine_key
from moment_miner.embeddings.mock import MockBackend
from moment_miner.guard import WriteRefused

from .conftest import requires_ffmpeg


@requires_ffmpeg
def test_calibration_is_stored_per_machine_and_backend(tmp_path, synthetic_video):
    """The sample is the first 8 s of a 10 s video: one segment."""
    data = tmp_path / "data"
    assert load_rate(data, "mock") is None
    entry = calibrate(data, MockBackend(), synthetic_video, log=lambda *_: None, seconds=8)
    assert entry["segments"] == 1 and entry["s_per_segment"] > 0
    assert load_rate(data, "mock") == entry
    assert load_rate(data, "siglip") is None


def test_estimate_counts_segments_the_indexer_would_cut(monkeypatch):
    import moment_miner.calibrate as cal
    monkeypatch.setattr(cal, "probe", lambda path: {"duration": {"a": 24.0, "b": 4.0}[path]})
    assert estimate([{"path": "a", "duration": None}, {"path": "b", "duration": None}],
                    {"s_per_segment": 10.0}, win=8.0, stride=4.0) == (5 + 1, 28.0, 60.0, {}, [])


def test_estimate_leaves_out_videos_over_the_limit(monkeypatch):
    import moment_miner.calibrate as cal
    monkeypatch.setattr(cal, "probe", lambda path: {"duration": {"a": 24.0, "b": 4.0}[path]})
    assert estimate([{"path": "a", "duration": None}, {"path": "b", "duration": None}],
                    {"s_per_segment": 10.0}, win=8.0, stride=4.0, max_duration=10.0) == (1, 4.0, 10.0, {}, ["a"])


def test_a_length_is_read_from_the_file_once(tmp_path, monkeypatch):
    import moment_miner.calibrate as cal
    from moment_miner.manifest import Manifest

    read = []
    monkeypatch.setattr(cal, "probe", lambda path: read.append(path) or {"duration": 24.0})
    archive = tmp_path / "archive"
    archive.mkdir()
    video = archive / "a.mp4"
    video.write_bytes(b"a" * 1000)

    def run():
        """A run stopped after the estimate, before it indexed anything."""
        manifest = Manifest(tmp_path / "data" / "manifest.db")
        manifest.scan(archive)
        return estimate(manifest.pending(), {"s_per_segment": 1.0}, 8.0, 4.0,
                        note=manifest.note_length)

    assert run() == run() == (5, 24.0, 5.0, {}, [])
    assert len(read) == 1
    video.write_bytes(b"b" * 2000)
    run()
    assert len(read) == 2


def test_every_indexed_video_corrects_a_measured_speed(tmp_path, monkeypatch):
    import moment_miner.calibrate as cal

    add_indexed(tmp_path, "mock", segments=36, seconds=72.0)
    assert load_rate(tmp_path, "mock") is None
    cal._store(tmp_path, "mock", cal._speed(4, 40.0))
    add_indexed(tmp_path, "mock", segments=36, seconds=72.0)
    entry = load_rate(tmp_path, "mock")
    assert (entry["s_per_segment"], entry["segments"]) == (2.8, 40)
    # Each of these moves the average by less than a hundredth.
    for _ in range(400):
        add_indexed(tmp_path, "mock", segments=1, seconds=0.0)
    assert load_rate(tmp_path, "mock")["s_per_segment"] == 0.255

    def refused(*_):
        raise WriteRefused("no")

    monkeypatch.setattr(cal, "write_text", refused)
    add_indexed(tmp_path, "mock", segments=1, seconds=1.0)


@pytest.mark.parametrize("entry", [
    "[]", "{KEY: null}", "{KEY: []}", "{KEY: {\"s_per_segment\": 9.6, \"segments\": 4}}",
    "{KEY: {\"s_per_segment\": 9.6, \"segments\": \"4\", \"seconds\": 38.4}}"])
def test_a_stored_speed_that_cannot_be_used_is_measured_again_and_stops_no_video(tmp_path, entry):
    (tmp_path / "calibration.json").write_text(
        entry.replace("KEY", json.dumps(f"{machine_key()} / mock")))
    add_indexed(tmp_path, "mock", segments=3, seconds=6.0)
    assert load_speed(tmp_path, "mock") is None
