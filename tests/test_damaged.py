"""Clips across a place in the middle of a video that cannot be decoded."""
import re
import subprocess

import pytest

from moment_miner import probe
from moment_miner.export import Encode, export_clip, join_project, write_project

from .conftest import requires_ffmpeg

pytestmark = requires_ffmpeg
WAYS = {"default": {}, "no-smart": {"smart": False}, "re-encode": {"encode": Encode()}}


@pytest.fixture(scope="module")
def videos(tmp_path_factory):
    """`plain`, 10 s, and `held`, in which one picture is held for 2 s; beside each
    a `_damaged` one, with zeros from 40 % of the file on."""
    folder = tmp_path_factory.mktemp("videos")

    def ffmpeg(*args):
        subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True, cwd=folder)

    ffmpeg("-f", "lavfi", "-i", "testsrc2=duration=10:size=320x240:rate=25,noise=alls=20",
           "-c:v", "libx264", "-preset", "ultrafast", "-g", "25", "-b:v", "2M", "plain.mp4")
    ffmpeg("-i", "plain.mp4", "-vf", "select='not(between(t,4,6))'", "-fps_mode", "vfr",
           "-c:v", "libx264", "-preset", "ultrafast", "-g", "25", "-b:v", "2M", "held.mp4")
    # Damaged only ahead of the picture that is held, in the GOP before 4 s.
    data = bytearray((folder / "held.mp4").read_bytes())
    at = int(len(data) * .36)
    data[at:at + 20_000] = bytes(20_000)
    (folder / "damaged_before.mp4").write_bytes(data)
    for name in ("plain", "held"):
        for suffix in (".mkv", ".ts"):
            ffmpeg("-i", f"{name}.mp4", "-c", "copy", name + suffix)
        for suffix in (".mp4", ".mkv", ".ts"):
            data = bytearray((folder / (name + suffix)).read_bytes())
            at, long = int(len(data) * .4), int(len(data) * .15)
            data[at:at + long] = bytes(long)
            (folder / f"{name}_damaged{suffix}").write_bytes(data)
    return folder


@pytest.mark.parametrize("suffix", [".mp4", ".mkv", ".ts"])
@pytest.mark.parametrize("way", WAYS)
def test_a_clip_across_a_damaged_place_is_refused(videos, tmp_path, way, suffix):
    if way == "default":
        pytest.importorskip("av")
    video = str(videos / f"plain_damaged{suffix}")
    with pytest.raises(RuntimeError):
        export_clip(video, 3.0, 7.0, str(tmp_path / f"across{suffix}"), **WAYS[way])
    assert not list(tmp_path.iterdir())
    # Nor may it end or begin in the damaged place.
    for start, end in ((3.0, 5.0), (4.8, 7.0)):
        with pytest.raises(RuntimeError):
            export_clip(video, start, end, str(tmp_path / f"{start}{suffix}"), **WAYS[way])
    assert not list(tmp_path.iterdir())
    if (way, suffix) == ("default", ".ts"):
        return  # It cannot open such a file at all, and says so.
    # The parts beside it are there.
    for start, end in ((0.5, 2.5), (8.0, 9.5)):
        export_clip(video, start, end, str(tmp_path / f"{start}{suffix}"), **WAYS[way])


@pytest.mark.parametrize("suffix", [".mp4", ".mkv"])
@pytest.mark.parametrize("way", WAYS)
def test_a_picture_that_is_held_is_no_damage(videos, tmp_path, way, suffix):
    if way == "default":
        pytest.importorskip("av")
    export_clip(str(videos / f"held{suffix}"), 3.0, 7.0, str(tmp_path / f"clip{suffix}"),
                **WAYS[way])


@pytest.mark.parametrize("codec", [["mjpeg", "-pix_fmt", "yuvj420p"],
                                   ["libsvtav1", "-preset", "12", "-g", "25"]])
def test_zeros_that_the_file_lists_as_frames_are_damage(tmp_path, codec):
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=duration=8:size=320x240:rate=25", "-c:v", *codec, "whole.mp4"],
                   check=True, cwd=tmp_path)
    data = bytearray((tmp_path / "whole.mp4").read_bytes())
    at, long = int(len(data) * .4), int(len(data) * .2)
    data[at:at + long] = bytes(long)
    (tmp_path / "zeros.mp4").write_bytes(data)
    export_clip(str(tmp_path / "whole.mp4"), 1.0, 7.0, str(tmp_path / "a.mp4"), smart=False)
    with pytest.raises(RuntimeError, match="the video is damaged between"):
        export_clip(str(tmp_path / "zeros.mp4"), 1.0, 7.0, str(tmp_path / "b.mp4"), smart=False)


@pytest.mark.parametrize("suffix", [".mp4", ".mkv"])
def test_a_trimmed_video_that_begins_with_a_held_picture_is_whole(tmp_path, suffix):
    """Trimmed without encoding, it lacks a frame that others refer to, so the
    decoder has something to complain of."""
    for args in (["-f", "lavfi", "-i", "testsrc2=duration=8:size=320x240:rate=25", "-vf",
                  "select='not(between(t,2,5))'", "-fps_mode", "vfr", "-c:v", "libx264",
                  "-preset", "veryfast", "-x264-params", "open-gop=1:keyint=25:scenecut=0:"
                  "bframes=3:b-pyramid=normal", "whole" + suffix],
                 ["-ss", "3.3", "-i", "whole" + suffix, "-c", "copy", "trimmed" + suffix]):
        subprocess.run(["ffmpeg", "-v", "error", *args], check=True, cwd=tmp_path)
    video = str(tmp_path / f"trimmed{suffix}")
    assert any(isinstance(s, str) for s in probe._decode(video, 0.0, 3.5))
    assert probe.damaged(video, 0.0, 3.5) is None


@pytest.mark.parametrize("way", WAYS)
def test_a_seek_behind_the_keyframe_is_no_damage(videos, tmp_path, way):
    if way == "default":
        pytest.importorskip("av")
    export_clip(str(videos / "plain.ts"), 2.5, 4.0, str(tmp_path / "clip.ts"), **WAYS[way])


def test_damage_ahead_of_the_part_and_a_held_picture_in_it_are_no_damage(videos, tmp_path):
    video = str(videos / "damaged_before.mp4")
    said = probe._decode(video, 2.0, 7.0)
    assert any(isinstance(s, str) for s in said)
    assert not any(4.1 < s < 5.9 for s in said if not isinstance(s, str))
    export_clip(video, 3.96, 7.0, str(tmp_path / "clip.mp4"), encode=Encode())


def test_only_what_ffmpeg_complains_of_counts(videos, tmp_path, monkeypatch):
    titled = tmp_path / "corrupt.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(videos / "held.mkv"), "-c", "copy",
                    "-metadata", "title=Fighting corruption", str(titled)], check=True)
    assert all(not isinstance(said, str) for said in probe._decode(str(titled), 0.0, 7.0))
    monkeypatch.setattr(probe.ffbin, "run", lambda *_, **__: subprocess.CompletedProcess(
        ["ffmpeg"], 69, "", "[vist#0:0/h264] [error] Could not allocate memory"))
    with pytest.raises(RuntimeError, match="did not get the memory"):
        probe._decode(str(titled), 0.0, 7.0)


def test_the_message_names_the_place_and_the_way_out(videos, tmp_path):
    with pytest.raises(RuntimeError, match=r"damaged between [34]\.\d+ and [56]\.\d+ s.*before "
                                           "and after it"):
        # A constant frame rate fills the gap with copies of the last picture.
        export_clip(str(videos / "plain_damaged.mp4"), 3.0, 7.0, str(tmp_path / "clip.mp4"),
                    encode=Encode(fps=30))


def test_a_joined_video_is_refused_as_well(videos, tmp_path):
    pytest.importorskip("av")
    project = videos / "joined.llc"
    write_project(project, str(videos / "plain_damaged.mkv"),
                  [{"start": 0.5, "end": 1.5, "name": ""}, {"start": 3.0, "end": 7.0, "name": ""}])
    with pytest.raises(Exception, match="damaged between"):
        join_project(project, tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.fixture(scope="module")
def short(tmp_path_factory):
    """12 s with a keyframe a second as H.264 and as MPEG-2, in three kinds of file; beside each
    the same with zeros where the pictures from 6.2 to 6.5 s were."""
    folder = tmp_path_factory.mktemp("short")
    for codec, options in (("h264", ["libx264", "-preset", "veryfast"]), ("mpeg2", ["mpeg2video", "-b:v", "3M", "-bf", "2"])):
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=duration=12:size=320x240:rate=25", "-c:v",
                        *options, "-pix_fmt", "yuv420p", "-g", "25", f"{codec}.mp4"], check=True, cwd=folder)
        for suffix in (".mp4", ".mkv", ".ts"):
            whole = folder / (codec + suffix)
            if suffix != ".mp4":
                subprocess.run(["ffmpeg", "-v", "error", "-i", f"{codec}.mp4", "-c", "copy", whole.name], check=True, cwd=folder)
            listed = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time,pos",
                                     "-of", "csv=p=0", str(whole)], check=True, capture_output=True, text=True).stdout.split()
            began, data = probe.probe(str(whole))["start_time"], bytearray(whole.read_bytes())
            packets = [(float(line.split(",")[0]) - began, int(line.split(",")[1])) for line in listed]
            at, to = (min(pos for t, pos in packets if t >= second) for second in (6.2, 6.5))
            data[at:to] = bytes(to - at)
            (folder / f"{codec}_damaged{suffix}").write_bytes(data)
    return folder


@pytest.mark.parametrize("codec, suffix, way", [
    *(("h264", suffix, way) for suffix in (".mp4", ".mkv", ".ts") for way in WAYS),
    ("mpeg2", ".mp4", "re-encode"), ("mpeg2", ".mp4", "no-smart"), ("mpeg2", ".ts", "re-encode")])
def test_a_third_of_a_second_that_is_lost_is_damage(short, tmp_path, codec, way, suffix):
    if way == "default":
        pytest.importorskip("av")
    video, how = str(short / f"{codec}_damaged{suffix}"), {"encode": Encode(codec="h264")} if way == "re-encode" else WAYS[way]
    # It ends in the damage, lies across it, or begins behind it and before the next keyframe.
    for start, end in ((5.4, 6.4), (5.4, 7.6), (6.6, 7.6)):
        with pytest.raises(RuntimeError) as said:
            export_clip(video, start, end, str(tmp_path / f"{start}-{end}.mp4"), **how)
    assert not list(tmp_path.iterdir())
    if way == "default" and suffix == ".mp4":
        return  # It names no place, and says to use --re-encode, which does.
    before, after = map(float, re.search(r"damaged between ([\d.]+) and ([\d.]+) s", str(said.value)).groups())
    assert 6.0 < before < 6.2 and 6.8 < after < 7.1
    for start, end in ((4.4, before), (after, 8.0)):
        export_clip(video, start, end, str(tmp_path / f"{start}.mp4"), **how)


@pytest.mark.parametrize("way", WAYS)
def test_a_part_that_begins_right_before_a_keyframe_needs_nothing_from_before_it(short, tmp_path, way):
    """The part begins between the last picture that is smeared and the keyframe."""
    if way == "default":
        pytest.importorskip("av")
    video = str(short / "h264_damaged.ts")
    keyframe = probe.keyframe_before(video, 7.5, probe.probe(video)["start_time"])
    if way == "no-smart":  # which begins at the keyframe before
        with pytest.raises(RuntimeError, match="is damaged between"):
            export_clip(video, keyframe - 0.02, 8.0, str(tmp_path / "clip.ts"), **WAYS[way])
    else:
        export_clip(video, keyframe - 0.02, 8.0, str(tmp_path / "clip.ts"), **WAYS[way])
