"""What the model is shown of a video is what `mm cut` cuts from it."""
import json
import struct
import subprocess

import numpy as np
import pytest
from click.testing import CliRunner

from moment_miner import captions, export, frames
from moment_miner import probe as probing
from moment_miner.cli import main
from moment_miner.probe import keyframe_before, probe
from moment_miner.smartcut.media_container import MediaContainer

from .conftest import requires_ffmpeg
from .test_smartcut import _starts_with_the_hidden_frame

pytestmark = requires_ffmpeg


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


@pytest.mark.parametrize("name", ["both.mp4", "both.mkv", "both.ts"])
def test_every_reader_takes_the_first_picture_track_as_the_cut_does(tmp_path, name):
    path = str(tmp_path / name)
    _ffmpeg("-f", "lavfi", "-i", "color=red:s=160x120:r=10:d=9", "-f", "lavfi", "-i",
            "color=blue:s=640x480:r=10:d=9", "-map", "0", "-map", "1", "-disposition:v", "default",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", path)
    spans = [(0.0, 8.0)]
    [(_, _, passed, stills)] = frames.windows_and_stills(path, spans, captions.still_times, 640)
    [(_, _, plain)] = frames.extract_windows(path, spans)
    for pictures in (passed, stills, plain, frames.extract_frames(path, 0, 8),
                     frames.extract_stills(path, [1.5, 6.5], 640)):
        red, _, blue = np.mean([p.mean(axis=(0, 1)) for p in pictures], axis=0)
        assert red > 200 and blue < 50


def _zeroed(path, start=0.4, end=0.7):
    data = bytearray(path.read_bytes())
    a, b = int(len(data) * start), int(len(data) * end)
    data[a:b] = bytes(b - a)
    path.write_bytes(data)


def test_a_video_damaged_in_the_middle_is_not_judged_until_it_is_whole(tmp_path):
    video = tmp_path / "footage" / "wedding.mp4"
    video.parent.mkdir()
    # More than 2 MB, because the content is known by the first and the last MB.
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=640x480:rate=10:duration=30", "-c:v", "libx264",
            "-qp", "10", "-pix_fmt", "yuv420p", "-g", "20", video)
    whole = video.read_bytes()
    _zeroed(video)

    def mm(command, *options):
        done = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), command,
                                         str(video.parent), "--backend", "mock", *options])
        return done.output

    mm("index", "--no-asr", "--yes")
    said = mm("mark", "--model", "mock")
    assert "cannot be decoded, so the file is damaged there" in said and "'errors': 1" in said
    video.write_bytes(whole)
    # Its segments in the damaged place were left out, so it is read again.
    assert "'changed': 1" in mm("index", "--no-asr", "--yes")
    assert "'videos': 1" in mm("mark", "--model", "mock")


def test_a_held_picture_is_no_damage(tmp_path):
    path = str(tmp_path / "slides.mp4")
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10:duration=12", "-vf",
            "select='not(between(t,2,9))'", "-fps_mode", "passthrough", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", path)
    assert len(frames.extract_stills(path, [t + 0.5 for t in range(12)], 160, for_each=True)) == 12


def _cover_first(path):
    """Put the cover ahead of the tracks, as some programs write it."""
    data = path.read_bytes()

    def boxes(at, end):
        while at < end:
            size, name = struct.unpack(">I4s", data[at:at + 8])
            yield name, at, at + size
            at += size
    [(a, b)] = [(a, b) for name, a, b in boxes(0, len(data)) if name == b"moov"]
    parts = sorted(boxes(a + 8, b), key=lambda box: {b"mvhd": 0, b"udta": 1}.get(box[0], 2))
    path.write_bytes(data[:a + 8] + b"".join(data[x:y] for _, x, y in parts) + data[b:])


def test_a_cover_ahead_of_the_picture_is_neither_judged_nor_cut(tmp_path):
    video, cover = tmp_path / "talk.mp4", tmp_path / "cover.jpg"
    _ffmpeg("-f", "lavfi", "-i", "color=red:s=320x320", "-frames:v", "1", cover)
    _ffmpeg("-f", "lavfi", "-i", "color=blue:s=160x120:r=10:d=9", "-i", cover, "-map", "0", "-map", "1",
            "-c:v:0", "libx264", "-pix_fmt:v:0", "yuv420p", "-c:v:1", "copy",
            "-disposition:v:1", "attached_pic", video)
    _cover_first(video)
    source = probe(str(video))
    assert (source["codec"], source["width"]) == ("h264", 160)
    for picture in frames.extract_stills(str(video), [1.5, 6.5], 640, for_each=True):
        red, _, blue = picture.mean(axis=(0, 1))
        assert blue > 200 and red < 50
    (tmp_path / "talk.llc").write_text(json.dumps({
        "version": 2, "mediaFileName": video.name, "cutSegments": [{"start": 2.3, "end": 5.1, "name": ""}]}))
    done = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "cut", str(tmp_path / "talk.llc"),
                                     "-o", str(tmp_path / "out")])
    [clip] = (tmp_path / "out").glob("*.mp4")
    assert done.exit_code == 0 and probe(str(clip))["codec"] == "h264"
    assert abs(probe(str(clip))["video_duration"] - 2.8) < 0.06


def test_a_trimmed_video_with_its_cover_ahead_is_cut_as_one_without(tmp_path):
    camera, cover = tmp_path / "camera.mp4", tmp_path / "cover.jpg"
    _ffmpeg("-f", "lavfi", "-i", "color=red:s=320x320", "-frames:v", "1", cover)
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=6", "-c:v", "libx264", "-g", "30",
            "-bf", "3", "-x264-params", "open-gop=1:b-adapt=0", "-pix_fmt", "yuv420p", camera)
    unseen = []
    for name, options in (("plain.mp4", []), ("talk.mp4", ["-i", cover, "-map", "0", "-map", "1",
                                                           "-disposition:v:1", "attached_pic"])):
        video = tmp_path / name
        # The second GOP starts with frame 29, which needs the one before.
        _ffmpeg("-ss", 29 / 25, "-i", camera, *options, "-c", "copy", video)
        _starts_with_the_hidden_frame(video)
        if options:
            _cover_first(video)
        unseen.append(export._unseen(str(video), MediaContainer(str(video))))
    assert unseen == [1, 1]


def test_a_recording_that_begins_between_two_keyframes_is_no_damage(tmp_path):
    path = tmp_path / "tv.ts"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x240:rate=10:duration=12", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-g", "40", "-sc_threshold", "0", path)
    packets, at = path.read_bytes(), int(path.stat().st_size / 12) // 188 * 188
    path.write_bytes(packets[at:])
    assert keyframe_before(str(path), 0.5, probe(str(path))["start_time"], missing=None) is None
    stills = frames.extract_stills(str(path), [0.5, 1.5, 6.5], 320, for_each=True)
    assert len(stills) == 3


@pytest.mark.parametrize("name", ["screen.mp4", "screen.ts"])
def test_a_video_that_refreshes_its_picture_bit_by_bit_is_no_damage(tmp_path, name):
    path = str(tmp_path / name)
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x240:rate=10:duration=12", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-x264-params", "intra-refresh=1:keyint=30", path)
    assert len(frames.extract_stills(path, [i + 0.5 for i in range(12)], 320, for_each=True)) == 12


def test_a_picture_that_changes_right_before_a_still_and_then_stands_is_no_damage(tmp_path):
    path = str(tmp_path / "screen.mp4")
    # The last picture before the pause comes at 2.4995 s, the next one at 6 s.
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x240:rate=10:duration=9", "-vf",
            "select='lt(n,25)+gte(n,60)',settb=1/90000,setpts='if(eq(N,24),2.4995/TB,PTS)'", "-fps_mode", "passthrough",
            "-enc_time_base", "1:90000", "-c:v", "libx264", "-bf", "0", "-pix_fmt", "yuv420p", "-video_track_timescale", "90000", path)
    assert len(frames.extract_stills(path, [i + 0.5 for i in range(8)], 320, for_each=True)) == 8


@pytest.mark.parametrize("rate", [10, 25])
@pytest.mark.parametrize("name", ["hole.mp4", "hole.mkv", "hole.ts", "hole.mpg", "hole.webm"])
def test_damage_in_the_middle_is_seen_in_every_kind_of_file(tmp_path, name, rate):
    if (name, rate) == ("hole.mpg", 10):
        pytest.skip("MPEG has no such frame rate")
    video = tmp_path / name
    codec = {"hole.mpg": ["mpeg2video", "-q:v", "2"], "hole.webm": ["libvpx", "-b:v", "2M", "-deadline", "realtime"]
             }.get(name, ["libx264", "-qp", "20", "-pix_fmt", "yuv420p"])
    _ffmpeg("-f", "lavfi", "-i", f"testsrc2=size=320x240:rate={rate}:duration=20", "-f", "lavfi", "-i",
            "sine=duration=20", "-c:v", *codec, "-g", "25", video)
    times = [i + 0.5 for i in range(19)]
    assert len(frames.extract_stills(str(video), times, 320, for_each=True)) == 19
    _zeroed(video)
    with pytest.raises(RuntimeError, match="so the file is damaged there"):
        frames.extract_stills(str(video), times, 320, for_each=True)


@pytest.mark.parametrize("name", ["cut.ts", "cut.mkv", "cut.mpg"])
def test_a_recording_that_breaks_off_is_no_damage_in_the_middle(tmp_path, name):
    video = tmp_path / name
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=12", "-f", "lavfi", "-i", "sine=duration=12",
            "-c:v", "mpeg2video", "-q:v", "4", "-g", "25", video)
    data = video.read_bytes()
    video.write_bytes(data[:int(len(data) * 0.7)])
    ends = frames.last_frame_end(str(video), 0, 12, probe(str(video))["start_time"])
    times = [i + 0.5 for i in range(int(ends))]
    assert len(times) >= 6 and len(frames.extract_stills(str(video), times, 320, for_each=True)) == len(times)


@pytest.mark.parametrize("rate, complaint, seen", [(10, 0.5, True), (10, 1.0, False), (25, 0.2, True), (25, 0.5, False)])
def test_a_complaint_counts_that_comes_a_few_pictures_ahead_of_the_gap(tmp_path, monkeypatch, rate, complaint, seen):
    """ffmpeg reads some pictures ahead of the one it gives out."""
    path = str(tmp_path / "hole.ts")
    _ffmpeg("-f", "lavfi", "-i", f"testsrc2=size=160x120:rate={rate}:duration=9", "-c:v", "libx264", path)
    begins, gap = probe(path)["start_time"], (3.0, 6.0)
    shown = [i / rate for i in range(9 * rate) if not gap[0] < i / rate < gap[1]]
    said = [begins + t for t in shown]
    said.insert(shown.index(min(shown, key=lambda t: abs(t - gap[0] + complaint))) + 1, "[mpegts] [error] could not find sync byte")
    monkeypatch.setattr(probing, "_decode", lambda *args: said)
    assert bool(probing.damaged(path, 2, 8)) == seen


def _zeroed_between(path, a, b):
    """Zeros in place of what the file holds of its picture from `a` to `b` seconds."""
    said = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "V:0", "-show_entries", "packet=pts_time,pos",
                           "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout
    begins = probe(str(path))["start_time"]
    at = [(float(t) - begins, int(pos)) for t, pos in (line.split(",")[:2] for line in said.split())]
    first, last = (next(pos for t, pos in at if t >= when - 0.001) for when in (a, b))
    data = bytearray(path.read_bytes())
    data[first:last] = bytes(last - first)
    path.write_bytes(data)


def test_damage_that_one_still_falls_into_is_seen(tmp_path):
    video = tmp_path / "short.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=9", "-c:v", "libx264", "-bf", "0",
            "-pix_fmt", "yuv420p", "-force_key_frames", "0,3.4", video)
    _zeroed_between(video, 2.4, 3.4)
    with pytest.raises(RuntimeError, match="so the file is damaged there"):
        frames.extract_stills(str(video), [i + 0.5 for i in range(8)], 320, for_each=True)


def test_damage_right_after_the_first_keyframe_of_a_tv_recording_is_seen(tmp_path):
    video = tmp_path / "tv.ts"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=16", "-c:v", "libx264", "-bf", "0",
            "-pix_fmt", "yuv420p", "-g", "100", "-sc_threshold", "0", video)
    data = video.read_bytes()
    video.write_bytes(data[int(len(data) / 16) // 188 * 188:])
    stills = [i + 0.5 for i in range(12)]
    assert len(frames.extract_stills(str(video), stills, 320, for_each=True)) == 12
    _zeroed_between(video, 3.45, 7.5)
    with pytest.raises(RuntimeError, match="so the file is damaged there"):
        frames.extract_stills(str(video), stills, 320, for_each=True)


def test_a_complaint_seconds_ahead_of_a_slow_video_s_part_does_not_count(tmp_path, monkeypatch):
    path = str(tmp_path / "timelapse.mkv")
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x120:rate=1:duration=40", "-c:v", "libx264", path)
    said = [float(t) for t in range(10, 31)]
    said.insert(8, "[matroska,webm] [error] 0x00 at pos 7 invalid as first byte of an EBML number")
    monkeypatch.setattr(probing, "_decode", lambda *args: said)
    assert probing.damaged(path, 20, 30) is None
