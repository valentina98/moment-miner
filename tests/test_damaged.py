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


def _packets(video):
    """When each picture of a video is shown, and where in the file it is."""
    listed = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time,pos",
                             "-of", "csv=p=0", str(video)], check=True, capture_output=True, text=True).stdout.split()
    began = probe.probe(str(video))["start_time"]
    return [(float(line.split(",")[0]) - began, int(line.split(",")[1])) for line in listed]


def _lose(video, since, until):
    """Zeros where the pictures between two times were."""
    data, packets = bytearray(video.read_bytes()), _packets(video)
    at, to = (min(pos for t, pos in packets if t >= second) for second in (since, until))
    data[at:to] = bytes(to - at)
    video.write_bytes(data)


def _video(path, *options, seconds=12):
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=duration={seconds}:size=320x240:rate=25",
                    "-pix_fmt", "yuv420p", *options, str(path)], check=True)
    return path


H264 = ["-c:v", "libx264", "-preset", "veryfast", "-g", "25"]
MPEG2 = ["-c:v", "mpeg2video", "-b:v", "3M", "-bf", "2", "-g", "25"]


@pytest.fixture(scope="module")
def short(tmp_path_factory):
    """12 s with a keyframe a second as H.264 and as MPEG-2, in three kinds of file, without the
    pictures from 6.2 to 6.5 s."""
    folder = tmp_path_factory.mktemp("short")
    for codec, options in (("h264", H264), ("mpeg2", MPEG2)):
        for suffix in (".mp4", ".mkv", ".ts"):
            _lose(_video(folder / f"{codec}_damaged{suffix}", *options), 6.2, 6.5)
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


@pytest.mark.parametrize("start, end", [(5.4, 7.6), (5.4, 6.4)])
def test_another_frame_rate_does_not_hide_what_is_lost(short, tmp_path, start, end):
    """It shows the last picture again and again over the gap."""
    with pytest.raises(RuntimeError, match="is damaged between"):
        export_clip(str(short / "mpeg2_damaged.ts"), start, end, str(tmp_path / "clip.mp4"), encode=Encode(codec="h264", fps=30))


def test_without_a_keyframe_after_the_damage_only_the_part_before_it_is_named(tmp_path):
    video = _video(tmp_path / "a.mp4", "-c:v", "libx264", "-preset", "veryfast", "-g", "9999")
    _lose(video, 6.2, 6.5)
    for start, end in ((5, 8), (9, 10)):
        with pytest.raises(RuntimeError, match=r"damaged from [\d.]+ s on, and no picture after that is whole") as said:
            export_clip(str(video), start, end, str(tmp_path / "clip.mp4"), encode=Encode())
    before = float(re.search(r"from ([\d.]+) s", str(said.value))[1])
    export_clip(str(video), 5, before, str(tmp_path / "clip.mp4"), encode=Encode())


@pytest.mark.parametrize("suffix", [".mp4", ".ts"])
def test_with_uneven_frame_times_a_part_from_the_named_time_on_is_cut(tmp_path, suffix):
    video = _video(tmp_path / f"a{suffix}", *H264, "-vf", "settb=1/90000,setpts=PTS+2300*random(1)", "-fps_mode", "passthrough",
                   "-enc_time_base", "1:90000")
    assert probe.probe(str(video))["fps"] > 500
    _lose(video, 6.2, 6.5)
    with pytest.raises(RuntimeError, match="is damaged between") as said:
        export_clip(str(video), 5.4, 7.6, str(tmp_path / f"clip{suffix}"), encode=Encode())
    start = float(re.search(r"and ([\d.]+) s,", str(said.value))[1])
    export_clip(str(video), start, start + 1.5, str(tmp_path / f"clip{suffix}"), encode=Encode())


@pytest.mark.parametrize("name, options, lost, end", [
    ("live.webm", ["-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8", "-g", "25", "-live", "1"], (6.2, 6.6), 6.5),
    ("a.mkv", H264, (11.5, 11.9), 11.8)])
def test_a_part_that_ends_in_a_damaged_place_is_refused(tmp_path, name, options, lost, end):
    """Also in a file that does not say how long it is, and shortly before the end of one."""
    video = _video(tmp_path / name, *options)
    _lose(video, *lost)
    for how in ({"encode": Encode(codec="h264")}, {"smart": False}):
        with pytest.raises(RuntimeError, match="is damaged"):
            export_clip(str(video), end - 1.2, end, str(tmp_path / "clip.mkv"), **how)


@pytest.mark.parametrize("lost", [(0.07, 0.3), (0.18, 1.5)])
@pytest.mark.parametrize("name, options", [("a.mkv", H264), ("a.ts", H264), ("slow.mkv", [*H264, "-bf", "0", "-r", "5"])])
def test_damage_in_the_first_second_is_noticed(tmp_path, name, options, lost):
    """ffmpeg complains of it before it gives out the first picture."""
    video = _video(tmp_path / name, *options, seconds=5)
    export_clip(str(video), 0.1, 2.2, str(tmp_path / f"whole-{name}"), smart=False)
    _lose(video, lost[0], max(lost[1], lost[0] + 0.5 * name.startswith("slow")))
    for how in ({"encode": Encode(codec="h264")}, {"smart": False}):
        with pytest.raises(RuntimeError, match="is damaged between"):
            export_clip(str(video), 0.1, 2.2, str(tmp_path / f"clip-{name}"), **how)


def test_packets_that_are_lost_by_sixteens_are_noticed(tmp_path):
    """Those of an MPEG-TS are counted to 16 and from 0 again, so that the count goes on as if none was lost."""
    video = _video(tmp_path / "a.ts", *H264, "-bf", "0", seconds=5)
    data, at = bytearray(video.read_bytes()), [pos for _, pos in _packets(video)]

    def of_picture(begin, end):
        return sum((data[p + 1] & 31) << 8 | data[p + 2] == 256 for p in range(begin, end, 188))

    begin, end = next((at[i], at[j]) for i in range(30, 90) for j in range(i + 6, i + 15) if of_picture(at[i], at[j]) % 16 == 0)
    data[begin:end] = bytes(end - begin)
    video.write_bytes(data)
    with pytest.raises(RuntimeError, match="is damaged between"):
        export_clip(str(video), 0.6, 4.6, str(tmp_path / "clip.ts"), smart=False)


def test_an_mpg_that_cannot_be_sought_in_is_refused_with_the_damaged_place(tmp_path):
    video = _video(tmp_path / "a.mpg", *MPEG2, seconds=7)
    _lose(video, 0.2, 1.5)
    with pytest.raises(RuntimeError, match="is damaged between"):
        export_clip(str(video), 0, 2.2, str(tmp_path / "clip.mp4"), encode=Encode(codec="h264"))


def test_a_part_of_an_mpg_behind_a_damaged_place_is_cut(tmp_path):
    """ffprobe cannot seek into that place, to look at what the part is made from."""
    video = _video(tmp_path / "a.mpg", *MPEG2)
    _lose(video, 6.2, 7.5)
    for start in (7.9, 8.5):
        clip, *_ = export_clip(str(video), start, 10, str(tmp_path / f"{start}.mpg"), smart=False)
        assert len(probe.packet_times(clip, 2)) >= (10 - start) * 25


def test_the_named_end_of_the_damage_lies_behind_a_part_that_ends_in_it(tmp_path):
    """An MP4 lists the pictures there as if they were whole, and each of MJPEG is a keyframe."""
    video = _video(tmp_path / "a.mp4", "-c:v", "mjpeg", "-pix_fmt", "yuvj420p")
    _lose(video, 6.2, 9.4)
    with pytest.raises(RuntimeError, match="is damaged between") as said:
        export_clip(str(video), 5, 7, str(tmp_path / "clip.mp4"), smart=False)
    whole = float(re.search(r"and ([\d.]+) s,", str(said.value))[1])
    assert 9.3 < whole < 9.5
    export_clip(str(video), whole, 11, str(tmp_path / "clip.mp4"), smart=False)


def test_damage_is_looked_for_in_the_part_alone_when_the_times_begin_late(tmp_path):
    video = _video(tmp_path / "a.mkv", *H264, "-output_ts_offset", "100")
    said = probe._decode(str(video), 6.0, 108.0)
    assert min(t for t in said if not isinstance(t, str)) > 104
