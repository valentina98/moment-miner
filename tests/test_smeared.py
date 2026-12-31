"""Clips in which a damaged picture is there, but smeared: they are written, and `mm cut` says so."""
import json
import random
import shutil
import subprocess
import sys
import threading
import time

import pytest
from click.testing import CliRunner

from moment_miner import export, ffbin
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
    assert "damaged.mp4 is damaged at 4.600 s, and the picture can be smeared from just before that on" in said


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
    looked = []

    def look(*args):
        looked.append(args)
        assert args[-1].wait(20)
        return []

    def fails(*args):
        time.sleep(.2)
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


def test_the_time_is_exact_in_a_recording_that_starts_hours_late(videos, tmp_path):
    """ffmpeg rounds the times it prints to six digits, and a keyframe could then lie ahead of itself."""
    late = tmp_path / "late.ts"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(videos / "damaged.mp4"), "-c", "copy",
                    "-output_ts_offset", "12345.678", str(late)], check=True)
    assert smeared_at(str(late), 3, 9) == pytest.approx([4.6, 8.2], abs=.002)


def test_a_place_behind_which_two_parts_lie_is_named_once(videos, tmp_path):
    said, clips = _cut(tmp_path, videos / "damaged.mp4", (4.8, 5.0), (5.4, 5.8), options=("--join",))
    assert clips == 1 and "damaged at 4.600 s" in said


def test_a_look_that_fails_does_not_hide_what_the_next_one_finds(videos, tmp_path, monkeypatch):
    def look(path, start, end, stopped):
        if start < 2:
            raise RuntimeError("cannot look at this")
        return smeared_at(path, start, end, stopped)

    monkeypatch.setattr(export, "smeared_at", look)
    said, clips = _cut(tmp_path, videos / "damaged.mp4", (1.0, 1.5), (4.4, 5.0), options=("--join",))
    assert clips == 1 and "damaged at 4.600 s" in said


@pytest.mark.parametrize("options", [(), ("--re-encode",)])
def test_a_lost_packet_of_a_ts_file_is_named(videos, tmp_path, options):
    """ffmpeg only warns of it, and not of the re-encoded clip."""
    ts = tmp_path / "lost.ts"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(videos / "whole.mp4"), "-c", "copy", str(ts)], check=True)
    data = ts.read_bytes()
    _, size, pos, _ = next(p for p in _pictures(ts) if p[0] == 4.6)
    at = (pos + size // 4) // 188 * 188  # one of which ffmpeg says nothing at the level of errors
    ts.write_bytes(data[:at] + data[at + 188:])
    said, clips = _cut(tmp_path, ts, (4.0, 5.5), options=options)
    assert "the picture can be smeared" in said


def test_a_clip_is_not_named_for_the_damage_of_another_project(videos, tmp_path, monkeypatch):
    pytest.importorskip("av")
    check, projects = export._check_undamaged, []

    def refuses_the_first(path, *args):
        if "one" in path:
            raise RuntimeError("cannot keep this")
        check(path, *args)

    monkeypatch.setattr(export, "_check_undamaged", refuses_the_first)
    for folder, video in (("one", "damaged"), ("two", "whole")):
        (tmp_path / folder).mkdir()
        shutil.copy(videos / f"{video}.mp4", tmp_path / folder / "C0001.mp4")
        projects.append(tmp_path / f"{folder}.llc")
        write_project(projects[-1], str(tmp_path / folder / "C0001.mp4"), [{"start": 4.4, "end": 5.0, "name": ""}])
    done = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "cut", *map(str, projects),
                                     "-o", str(tmp_path / "clips")])
    assert "cannot keep this" in done.output and len(list((tmp_path / "clips").glob("*.mp4"))) == 1
    assert "smeared" not in done.output


def test_a_look_ends_with_its_ffmpeg_as_soon_as_it_is_stopped():
    stopped, since = threading.Event(), time.monotonic()
    threading.Timer(.3, stopped.set).start()
    with pytest.raises(ffbin.FFmpegTimeout):
        ffbin.run_unless(stopped, [sys.executable, "-c", "import time; time.sleep(60)"], 1)
    assert time.monotonic() - since < 10
