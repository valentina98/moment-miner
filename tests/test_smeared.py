"""Clips in which a damaged picture is there, but smeared: they are written, and `mm cut` says so."""
import json
import random
import subprocess
import threading

import pytest
from click.testing import CliRunner

from moment_miner import export
from moment_miner.cli import main
from moment_miner.export import write_project
from moment_miner.probe import smeared_at

from .conftest import requires_ffmpeg

pytestmark = requires_ffmpeg


def _pictures(video):
    """Time from the start, size, place in the file and type of each picture, 25 a second."""
    said = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                           "frame=pkt_size,pkt_pos,pict_type", "-of", "json",
                           str(video)], capture_output=True, text=True, check=True).stdout
    return [(i / 25, int(f["pkt_size"]), int(f["pkt_pos"]), f["pict_type"])
            for i, f in enumerate(json.loads(said)["frames"])]


@pytest.fixture(scope="module")
def videos(tmp_path_factory):
    """`whole.mp4`, 10 s with a keyframe every 2 s, and `damaged.mp4`, in which the second
    half of the pictures at 4.6 and 8.2 s is zeros."""
    folder = tmp_path_factory.mktemp("videos")
    whole = folder / "whole.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=duration=10:size=640x480:rate=25",
                    "-c:v", "libx264", "-g", "50", "-bf", "0", "-pix_fmt", "yuv420p", str(whole)], check=True)
    data = bytearray(whole.read_bytes())
    for t, size, pos, _ in _pictures(whole):
        if t in (4.6, 8.2):
            data[pos + size // 2:pos + size] = bytes(size - size // 2)
    (folder / "damaged.mp4").write_bytes(data)
    return folder


def _cut(tmp_path, video, *spans, options=()):
    pytest.importorskip("av")
    project, out = tmp_path / "moments.llc", tmp_path / "clips"
    write_project(project, str(video), [{"start": a, "end": b, "name": ""} for a, b in spans])
    done = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "cut", str(project),
                                     "-o", str(out), *options])
    assert done.exit_code == 0, done.output
    return done.stderr, len(list(out.glob("*.mp4")))


@pytest.mark.parametrize("options", [(), ("--re-encode",), ("--join",)])
@pytest.mark.parametrize("span", [(3.0, 5.5), (5.0, 5.8)])
def test_a_clip_with_a_smeared_picture_is_written_and_named(videos, tmp_path, options, span):
    """Also one that begins behind the damaged picture, which is smeared until the next keyframe."""
    said, clips = _cut(tmp_path, videos / "damaged.mp4", span, options=options)
    assert clips == 1
    assert "damaged.mp4 is damaged at 4.600 s, and the picture can be smeared from there on" in said


def test_a_clip_behind_the_next_keyframe_is_not_named(videos, tmp_path):
    """Nor one from between the last picture ahead of that keyframe and the keyframe: it does not show that picture."""
    said, clips = _cut(tmp_path, videos / "damaged.mp4", (5.97, 7.5))
    assert clips == 1 and "smeared" not in said


@pytest.mark.parametrize("options, spans", [((), [(3.0, 9.0)]), (("--join",), [(4.2, 5.2), (8.0, 9.0)])])
def test_every_damaged_place_of_a_clip_is_named(videos, tmp_path, options, spans):
    said, clips = _cut(tmp_path, videos / "damaged.mp4", *spans, options=options)
    assert clips == 1 and "damaged at 4.600, 8.200 s" in said


def test_only_the_clip_with_the_smeared_picture_is_named(videos, tmp_path):
    said, clips = _cut(tmp_path, videos / "damaged.mp4", (1.0, 3.5), (4.2, 5.2), (6.5, 8.0))
    assert clips == 3
    assert said.count("look at ") == 1 and "00.00.04.200" in said


def test_nothing_is_said_of_a_whole_or_a_trimmed_video(videos, tmp_path):
    trimmed = tmp_path / "trimmed.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-ss", "3.1", "-i", str(videos / "whole.mp4"), "-c", "copy",
                    str(trimmed)], check=True)
    for i, video in enumerate((videos / "whole.mp4", trimmed)):
        (tmp_path / str(i)).mkdir()
        said, clips = _cut(tmp_path / str(i), video, (0.0, 1.5), (3.0, 5.5))
        assert clips == 2 and "smeared" not in said


def test_a_look_that_fails_or_would_take_long_leaves_the_clip_alone(videos, tmp_path, monkeypatch):
    looked = []

    def fails(*args):
        looked.append(args)
        raise RuntimeError("ffmpeg gave no result")

    monkeypatch.setattr(export, "smeared_at", fails)
    assert _cut(tmp_path, videos / "damaged.mp4", (3.0, 5.5)) == ("", 1)
    monkeypatch.setattr(export, "LOOK_S", 2.0)
    (tmp_path / "long").mkdir()
    assert _cut(tmp_path / "long", videos / "damaged.mp4", (3.0, 5.5)) == ("", 1)
    assert len(looked) == 1


def test_a_long_re_encoded_clip_is_looked_through_too(videos, tmp_path, monkeypatch):
    """ffmpeg has just complained of it, so the look is not for nothing."""
    monkeypatch.setattr(export, "LOOK_S", 2.0)
    said, clips = _cut(tmp_path, videos / "damaged.mp4", (3.0, 5.5), options=("--re-encode",))
    assert clips == 1 and "damaged at 4.600 s" in said


def test_a_cut_that_fails_does_not_wait_for_the_looks_that_are_left(videos, tmp_path, monkeypatch):
    looked, go_on = [], threading.Event()

    def look(*args):
        looked.append(args)
        go_on.wait(5)
        return []

    def fails(*args):
        threading.Timer(.2, go_on.set).start()
        raise RuntimeError("cannot cut this")

    monkeypatch.setattr(export, "smeared_at", look)
    with pytest.raises(RuntimeError, match="cannot cut this"):
        with export._looked_through(str(videos / "whole.mp4"), [(0, 1), (2, 3), (4, 5)], "", print, 30.0):
            fails()
    assert len(looked) == 1


@pytest.mark.parametrize("suffix, codec", [(".mkv", "libx264"), (".ts", "libx264"), (".mpg", "mpeg2video"),
                                           (".avi", "mpeg4")])
def test_the_time_is_that_of_the_damaged_picture_in_other_files(tmp_path, suffix, codec):
    video = tmp_path / f"video{suffix}"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=duration=8:size=640x480:rate=25",
                    "-c:v", codec, "-g", "25", "-bf", "2", "-b:v", "3M", "-pix_fmt", "yuv420p", str(video)], check=True)
    assert smeared_at(str(video), 0, 8) == []
    # One that others are made from.
    t, _, pos, _ = next(p for p in _pictures(video) if p[0] > 4.3 and p[3] == "P")
    data, noise = bytearray(video.read_bytes()), random.Random(1).randbytes(60)
    data[pos + 600:pos + 660] = noise
    video.write_bytes(data)
    assert smeared_at(str(video), 3, 6) == [pytest.approx(t, abs=.13)]
    assert smeared_at(str(video), 6.2, 7.5) == []
