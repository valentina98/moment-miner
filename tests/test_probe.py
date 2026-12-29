import json
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from moment_miner import probe as probe_mod
from moment_miner.probe import probe

from .conftest import requires_ffmpeg


@requires_ffmpeg
def test_probe_reports_shot_at_when_the_container_has_it(synthetic_video):
    # Absent in a synthesised file; the key is always present so callers need
    # no special case for an older probe result.
    assert "shot_at" in probe(str(synthetic_video))


@requires_ffmpeg
def test_a_still_keeps_its_shape_and_only_a_large_one_shrinks(synthetic_video, portrait_video):
    from moment_miner.frames import extract_stills

    # The fixture is 320x240; the portrait one plays back 240x320.
    for video, side, shape in ((synthetic_video, 640, (240, 320, 3)),
                               (synthetic_video, 160, (120, 160, 3)),
                               (portrait_video, 160, (160, 120, 3))):
        assert [still.shape for still in extract_stills(str(video), [0.5], side)] == [shape]


@requires_ffmpeg
@pytest.mark.parametrize("name, codec", [
    ("a.mp4", "libx264"), ("a.mkv", "libx264"), ("a.avi", "mpeg4"), ("a.webm", "libvpx"),
    ("a.ts", "libx264")])
def test_past_the_last_frame_the_still_is_that_frame(tmp_path, name, codec):
    from moment_miner.frames import extract_stills

    path = str(tmp_path / name)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=320x240:rate=5:duration=4", "-c:v", codec, "-g", "50", path],
                   check=True, capture_output=True)
    [last] = extract_stills(path, [3.75], 160)
    [still] = extract_stills(path, [5.5, 6.5], 160)
    assert np.array_equal(still, last)
    assert np.array_equal(extract_stills(path, [3.5, 5.5], 160)[1:], [last])
    assert np.array_equal(extract_stills(path, [3.75, 5.5, 6.5], 160, for_each=True), [last] * 3)
    assert np.array_equal(*(extract_stills(path, [t], 160, rotation=90) for t in (3.75, 5.5)))


@requires_ffmpeg
def test_a_still_of_two_overlapping_segments_is_decoded_once(synthetic_video, monkeypatch):
    from moment_miner import ffbin, frames

    first, second = [0.5, 1.5, 2.5, 3.5], [2.5, 3.5, 4.5, 5.5]
    alone = frames.extract_stills(str(synthetic_video), second, 160)
    frames._still.cache_clear()
    seeks, run = [], ffbin.run
    monkeypatch.setattr(ffbin, "run", lambda cmd, **kwargs: (
        seeks.append(cmd[cmd.index("-ss") + 1]) if "-ss" in cmd else None, run(cmd, **kwargs))[1])
    frames.extract_stills(str(synthetic_video), first, 160)
    assert np.array_equal(frames.extract_stills(str(synthetic_video), second, 160), alone)
    assert seeks == ["0.500", "1.500", "2.500", "3.500", "4.500", "5.500"]


@requires_ffmpeg
def test_a_still_that_a_drive_did_not_give_is_asked_for_again(synthetic_video, monkeypatch):
    from moment_miner import ffbin
    from moment_miner.frames import _start, extract_stills

    _start(str(synthetic_video))
    with monkeypatch.context() as gone:
        gone.setattr(ffbin, "run", lambda *args, **kwargs: SimpleNamespace(stdout=b""))
        assert len(extract_stills(str(synthetic_video), [0.5], 160)) == 0
    assert len(extract_stills(str(synthetic_video), [0.5], 160)) == 1


@requires_ffmpeg
def test_a_drive_that_gives_nothing_once_does_not_move_a_still(synthetic_video, monkeypatch):
    from moment_miner import ffbin
    from moment_miner.frames import extract_stills

    path, run = str(synthetic_video), ffbin.run
    first = [lambda *args, **kwargs: SimpleNamespace(stdout=b"")]
    monkeypatch.setattr(ffbin, "run", lambda cmd, **kwargs: (
        first.pop() if "-frames:v" in cmd and first else run)(cmd, **kwargs))
    [still] = extract_stills(path, [2.5], 160)
    [before], [there] = (extract_stills(path, [t], 160) for t in (2.45, 2.5))
    assert not first and any(np.array_equal(still, near) for near in (before, there))


@requires_ffmpeg
def test_a_still_of_a_replaced_file_is_read_again(synthetic_video, portrait_video):
    from moment_miner.frames import extract_stills

    assert extract_stills(str(synthetic_video), [0.5], 160)[0].shape == (120, 160, 3)
    portrait_video.replace(synthetic_video)
    assert extract_stills(str(synthetic_video), [0.5], 160)[0].shape == (160, 120, 3)


@requires_ffmpeg
def test_a_still_from_10_bit_video_matches_its_8_bit_decode(tmp_path):
    import subprocess

    import numpy as np

    from moment_miner.frames import extract_stills

    clip = tmp_path / "ten.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc=size=320x240:rate=25:duration=1", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p10le", str(clip)], check=True)
    ref = subprocess.run(["ffmpeg", "-v", "error", "-ss", "0.5", "-i", str(clip),
                          "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    ref = np.frombuffer(ref, np.uint8).reshape(240, 320, 3).astype(int)
    still = extract_stills(str(clip), [0.5], 640)[0].astype(int)
    assert np.abs(still - ref).mean() < 2


@pytest.mark.parametrize("tags, seconds", [
    ({"DURATION": "00:00:10.040000000"}, 10.04),
    ({"BPS-eng": "1200", "DURATION-eng": "00:01:10.000000000"}, 70.0),
    ({"DURATION": "unknown"}, None),
    ({}, None),
])
def test_a_matroska_stream_length_is_read_from_its_tag(tags, seconds):
    assert probe_mod._duration_tag({"tags": tags}) == seconds


def test_the_tag_counts_where_ffprobe_gives_a_stream_the_length_of_its_file(monkeypatch):
    info = {"format": {"duration": "52.023", "format_name": "matroska,webm"}, "streams": [
        {"codec_type": "video", "duration": "52.023", "tags": {"DURATION": "00:00:50.040000000"}}]}
    monkeypatch.setattr(probe_mod.ffbin, "run",
                        lambda cmd, **_: SimpleNamespace(stdout=json.dumps(info)))
    assert probe("slides.mkv")["video_duration"] == 50.04


def test_a_tiny_start_time_is_not_written_as_an_exponent(monkeypatch):
    asked = []
    monkeypatch.setattr(probe_mod, "known", lambda path: {"container": "mov,mp4"})
    monkeypatch.setattr(probe_mod.ffbin, "run",
                        lambda cmd, **_: asked.extend(cmd)
                        or SimpleNamespace(args=cmd, returncode=0,
                                           stdout="{}" if "json" in cmd else ""))
    probe_mod.last_frame_end("a.mp4", 0.0, 10.0, 0.000011)
    assert "%10.000011" in asked
    probe_mod.keyframe_before("a.mp4", 2.0, 0.000011)
    assert "%2.500011" in asked


def test_a_file_that_broke_off_long_before_is_not_read_from_its_start(monkeypatch):
    decoded = []
    monkeypatch.setattr(probe_mod, "_last_frame_end", lambda path, start, *_: decoded.append(start))
    monkeypatch.setattr(probe_mod, "_packet_pts", lambda *_: [])
    assert probe_mod.last_frame_end("a.mp4", 639.5, 641.5) is None and decoded == [639.5]
