"""One reading of a video gives the frames of its index and the pictures of its captions."""
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from moment_miner import ffbin, frames, indexer
from moment_miner.captions import still_times
from moment_miner.probe import probe

from .conftest import requires_ffmpeg, requires_unix
from .test_e2e import _video_with_b_frames

pytestmark = requires_ffmpeg


def _made(path, seconds, rate, size="800x450", *options):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"testsrc2=duration={seconds}:size={size}:rate={rate}", "-c:v", "libx264",
                    "-preset", "ultrafast", "-g", "30", *options, str(path)],
                   check=True, capture_output=True)
    return str(path)


@pytest.mark.parametrize("name, seconds, rate, size, rotation", [
    ("a.mp4", 21, 50, "800x450", None), ("a.mkv", 14, 60, "450x800", None),
    ("a.mov", 14, 24, "320x240", 90), ("a.mp4", 3, 25, "800x450", None)])
@pytest.mark.parametrize("stills_per_second", [1.0, 0.5, 0.3, 3.0])
def test_one_reading_gives_the_frames_of_the_index_and_the_pictures_of_the_captions(
        tmp_path, name, seconds, rate, size, rotation, stills_per_second):
    path = _made(tmp_path / name, seconds, rate, size)
    spans = list(indexer.windows(seconds))
    alone = {(t0, t1): f for t0, t1, f in frames.extract_windows(path, spans, rotation=rotation)}
    times = lambda t0, t1: still_times(t0, t1, stills_per_second)
    both = list(frames.windows_and_stills(path, spans, times, 640, rotation=rotation))
    assert sorted((t0, t1) for t0, t1, *_ in both) == spans
    for t0, t1, got, stills in both:
        assert np.array_equal(got, alone[t0, t1]) and len(got) == 8
        want = frames.extract_stills(path, times(t0, t1), 640, rotation)
        assert np.array_equal(stills, want) and len(want) == len(times(t0, t1))


@pytest.mark.parametrize("shown, stands_in", [
    ("lt(t,5)+gt(t,20)", {0, 4, 8, 12, 16}), ("not(mod(n,45))", set(range(0, 40, 4)))])
def test_a_video_that_stands_still_is_read_like_any_other(tmp_path, monkeypatch, shown, stands_in):
    """ffmpeg repeats the last frame over a gap, more often than its pipe holds,
    before it comes to the next picture. The stills in the gap are left to a seek."""
    pytest.importorskip("posix", reason="on Windows each picture is sought on its own")
    path = _made(tmp_path / "a.mp4", 44, 15, "800x450", "-vf", f"select='{shown}'",
                 "-fps_mode", "vfr")
    monkeypatch.setattr(ffbin, "TIMEOUT_S", 10)
    spans = list(indexer.windows(probe(path)["duration"]))
    alone = {(t0, t1): f for t0, t1, f in frames.extract_windows(path, spans)}
    seen = 0
    for t0, t1, got, stills in frames.windows_and_stills(path, spans, still_times, 640):
        assert np.array_equal(got, alone.pop((t0, t1)))
        if (t0, t1) != spans[-1]:
            assert stills is None if t0 in stands_in else np.array_equal(
                stills, frames.extract_stills(path, still_times(t0, t1), 640))
            seen += 1
    assert not alone and seen == len(spans) - 1


def _slides(path, late=0):
    """Five plain pictures, each brighter than the one before it and shown for ten
    seconds, the first `late` seconds after the sound."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "color=black:size=160x90:rate=1/10:duration=50,geq=lum='30+N*40':cb=128:cr=128",
                    "-f", "lavfi", "-i", "sine=duration=52", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-vf", f"settb=1/1000,setpts=PTS+{late}/TB", "-fps_mode", "passthrough",
                    "-enc_time_base:v", "1:1000", "-c:a", "aac", str(path)], check=True)
    return str(path)


def _numbers(stills):
    return [round((float(still.mean()) * 219 / 255 + 16 - 30) / 40) + 1 for still in stills]


@requires_ffmpeg
@pytest.mark.parametrize("name", ["a.mp4", "a.mkv"])
def test_a_still_is_the_picture_shown_at_its_time(tmp_path, name):
    path = _slides(tmp_path / name)
    shown = lambda *times, **options: _numbers(frames.extract_stills(path, times, 640, **options))
    assert shown(0.5, 9.7, 10.0, 12.0) == [1, 2]
    assert shown(18.5, 19.5, 20.5, 21.5) == [2, 3]
    assert shown(19.5, 20.5, 21.5, for_each=True) == [2, 3, 3]
    assert shown(49.5, 51.5) == [5]
    pytest.importorskip("posix", reason="on Windows each picture is sought on its own")
    # The pass over the whole video leaves them to be read on their own.
    found = frames.windows_and_stills(path, [(0.0, 8.0), (12.0, 20.0)], still_times, 640)
    assert [stills for *_, stills in found] == [None, None]


@requires_ffmpeg
def test_a_slide_that_stands_through_the_last_segment_is_in_it(tmp_path):
    path = str(tmp_path / "a.mkv")
    # A copy has the pictures and the sound in the order of time.
    subprocess.run(["ffmpeg", "-v", "error", "-i", _slides(tmp_path / "a.mp4"), "-c", "copy",
                    "-max_interleave_delta", "0", path], check=True)
    found = dict(((t0, t1), got) for t0, t1, got in frames.extract_windows(
        path, [(40.0, 48.0), (44.02, 52.02)]))
    assert _numbers(found[44.02, 52.02]) == _numbers(found[40.0, 48.0]) == [5] * 8
    broken = tmp_path / "broken.mkv"
    whole = Path(path).read_bytes()
    broken.write_bytes(whole[:len(whole) * 3 // 10])
    found = {t0: got for t0, _, got in frames.extract_windows(
        str(broken), [(0.0, 8.0), (44.02, 52.02)])}
    assert _numbers(found[0.0]) == [1] * 8
    assert found[44.02] is None or not len(found[44.02]), "it breaks off before the fifth slide"


@requires_ffmpeg
def test_a_picture_that_starts_after_the_sound_has_the_times_of_the_file(tmp_path):
    path = _slides(tmp_path / "a.mp4", late=3)
    shown = lambda *times: _numbers(frames.extract_stills(path, times, 640))
    assert shown(1.0) == [1] and shown(12.0) == [1] and shown(14.0) == [2]


@requires_ffmpeg
def test_a_picture_that_starts_long_after_the_sound_is_found(tmp_path):
    path = _slides(tmp_path / "a.mkv", late=7)
    shown = lambda *times: _numbers(frames.extract_stills(path, times, 640, for_each=True))
    assert shown(0.5, 6.5, 7.5, 16.0, 18.0) == [1, 1, 1, 1, 2]


@requires_ffmpeg
def test_a_file_that_broke_off_before_its_late_picture_has_no_still(tmp_path):
    path = _slides(tmp_path / "a.mkv", late=7)
    first = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-read_intervals", "%+#1",
         "-show_entries", "packet=pos", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True).stdout
    sound = tmp_path / "sound.mkv"
    sound.write_bytes(Path(path).read_bytes()[:int(first.strip().strip(","))])
    assert frames.extract_stills(str(sound), [0.5], 640) == []


def _changes_after_14_s(tmp_path, second):
    """As a screen recording can, or files joined without encoding them again."""
    for name, options in (("a.ts", ["-pix_fmt", "yuv420p"]), ("b.ts", second)):
        _made(tmp_path / name, 14, 25, "640x360", *options)
    path = str(tmp_path / "both.mkv")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i",
                    f"concat:{tmp_path / 'a.ts'}|{tmp_path / 'b.ts'}", "-c", "copy", path],
                   check=True, capture_output=True)
    return path


@pytest.mark.parametrize("second", [["-s", "360x640"], ["-s", "640x480"]])
def test_no_picture_is_stretched_to_the_shape_from_before(tmp_path, second):
    pytest.importorskip("posix", reason="on Windows each picture is sought on its own")
    path = _changes_after_14_s(tmp_path, second)
    spans = [(t0, t0 + 8.0) for t0 in (0.0, 4.0, 8.0, 12.0, 16.0, 20.0)]
    found = {t0: s for t0, _, _, s in frames.windows_and_stills(path, spans, still_times, 640)}
    assert [t0 for t0 in found if found[t0] is not None] == [0.0, 4.0]
    assert np.array_equal(found[4.0], frames.extract_stills(path, still_times(4.0, 12.0), 640))


@pytest.mark.parametrize("second", [["-s", "854x480"], ["-pix_fmt", "yuv444p"]])
def test_the_pictures_after_a_change_of_size_or_colors_are_of_their_time(tmp_path, second):
    path = _changes_after_14_s(tmp_path, second)
    spans = list(indexer.windows(probe(path)["duration"]))
    for t0, t1, _, stills in frames.windows_and_stills(path, spans, still_times, 640):
        want = np.stack(frames.extract_stills(path, still_times(t0, t1), 640)).astype(int)
        # Not to the byte: ffmpeg gets to RGB in two steps after such a change.
        assert [int(np.abs(want - still).mean((1, 2, 3)).argmin()) for still in stills] == list(
            range(len(want))), t0


def test_the_last_segment_may_show_a_neighbouring_frame(tmp_path):
    """It starts between two frames, and a seek rounds that start its own way."""
    path = _made(tmp_path / "a.mp4", 23.5, "30000/1001")
    every = [f for f in frames._stream_frames(path, 30000 / 1001, 320, 180)]
    spans = list(indexer.windows(probe(path)["duration"]))
    for t0, t1, _, stills in frames.windows_and_stills(path, spans, still_times, 320):
        for t, still in zip(still_times(t0, t1), stills, strict=True):
            [at] = [i for i, f in enumerate(every) if np.array_equal(f, still)]
            assert abs(at * 1001 / 30000 - t) < 0.05


def test_the_pictures_leave_out_the_frames_no_other_needs_only_as_a_seek_does(tmp_path, monkeypatch):
    video = _video_with_b_frames(tmp_path / "v.mp4", 2)
    monkeypatch.setattr(frames, "MANY_PIXELS", 0)
    frames._longest_hole.cache_clear()

    def both(rate):
        [(_, _, got, stills)] = frames.windows_and_stills(
            video, [(0.0, 3.0)], lambda t0, t1: still_times(t0, t1, rate), 640, n=3, win=3.0)
        return stills, frames.extract_stills(video, still_times(0.0, 3.0, rate), 640)

    assert np.array_equal(*both(1.0))
    assert np.array_equal(*both(10.0)), "too close together for a reading that leaves frames out"


@pytest.mark.parametrize("keyframes", [12, 40, 200])
@pytest.mark.parametrize("name, codec", [("a.ts", "libx264"), ("a.mpg", "mpeg2video")])
def test_a_video_without_an_index_gives_the_pictures_it_gives_as_an_mp4(
        tmp_path, name, codec, keyframes):
    """MPEG files, in which a seek lands on a later keyframe than in others."""
    mp4, path = str(tmp_path / "a.mp4"), str(tmp_path / name)
    for command in (["-f", "lavfi", "-i", "testsrc2=size=160x90:rate=10:duration=12.4",
                     "-f", "lavfi", "-i", "sine=duration=12.4", "-c:v", codec, "-g", str(keyframes),
                     "-bf", "2", "-pix_fmt", "yuv420p", "-c:a", "mp2", mp4],
                    ["-i", mp4, "-c", "copy", path]):
        subprocess.run(["ffmpeg", "-v", "error", "-y", *command], check=True, capture_output=True)
    for times in ([0.5, 6.55, 9.2, 12.3], [40.0]):
        assert np.array_equal(frames.extract_stills(path, times, 640),
                              frames.extract_stills(mp4, times, 640)), times
    pytest.importorskip("posix", reason="on Windows each picture is sought on its own")
    both = [{(t0, t1): (f, s) for t0, t1, f, s in frames.windows_and_stills(
        video, [(4.0, 12.0), (4.4, 12.4)], still_times, 640)} for video in (path, mp4)]
    for span, (want_frames, want_stills) in both[1].items():
        got_frames, got_stills = both[0][span]
        assert len(got_frames) == 8 and np.array_equal(got_frames, want_frames), span
        assert np.array_equal(got_stills, want_stills), span
        assert np.array_equal(frames.extract_stills(path, still_times(*span), 640), want_stills)


def _numbered(path, seconds, *command, rate=2, late=0):
    """A plain picture every 1 / `rate` seconds, each two steps of gray brighter than the
    one before it, the first `late` seconds after the sound, or as `command` makes it."""
    mp4 = str(path.with_suffix(".mp4"))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"color=black:size=160x90:rate={rate}:duration={seconds},"
                    "geq=lum='20+N*2':cb=128:cr=128",
                    "-f", "lavfi", "-i", f"sine=duration={seconds + late}",
                    "-vf", f"settb=1/1000,setpts=PTS+{late}/TB", "-fps_mode", "passthrough",
                    "-enc_time_base:v", "1:1000",
                    "-c:v", "libx264", "-g", "10", "-pix_fmt", "yuv420p", "-c:a", "mp2", mp4],
                   check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", mp4, "-c", "copy", *command, str(path)],
                   check=True)
    return str(path)


def _gray(stills):
    return [round((float(still.mean()) * 219 / 255 + 16 - 20) / 2) for still in stills]


def test_the_picture_of_a_stream_whose_sound_starts_first_is_the_same_in_a_pass_and_a_seek(tmp_path):
    path = _numbered(tmp_path / "a.ts", 14, rate=10, late=1.5)
    for t0, t1, got, stills in frames.windows_and_stills(
            path, [(0.0, 8.0), (4.0, 12.0)], still_times, 640):
        assert len(got) == 8 and np.array_equal(got, frames.extract_frames(path, t0, t1))
    want = frames.extract_stills(path, still_times(4.0, 12.0), 640)
    assert _gray(stills) == _gray(want) == [30 + 10 * i for i in range(8)]


def test_a_pass_goes_on_after_a_jump_in_the_times_of_joined_recordings(tmp_path):
    first = _numbered(tmp_path / "a.ts", 12, rate=5)
    second = _numbered(tmp_path / "b.ts", 12, "-output_ts_offset", "100", rate=5)
    joined = tmp_path / "both.ts"
    joined.write_bytes(open(first, "rb").read() + open(second, "rb").read())
    [(_, _, got)] = frames.extract_windows(str(joined), [(12.0, 20.0)], n=8, win=8.0)
    assert _gray(got) == [2 + 5 * i for i in range(8)]


@pytest.mark.parametrize("name, first", [("a.flv", 0), ("a.avi", 2)])
def test_a_slow_video_whose_seek_lands_after_the_time_gives_the_picture_shown(tmp_path, name, first):
    """AVI counts from the first picture decoded, which is shown `first` seconds later."""
    path = _numbered(tmp_path / name, 24, "-an", rate=1)
    stills = frames.extract_stills(path, [4.5 + i for i in range(8)], 640)
    assert _gray(stills) == [4 - first + i for i in range(8)]


def test_a_still_of_a_standing_picture_reads_no_further_than_the_next_one(tmp_path, monkeypatch):
    path, said, run = _numbered(tmp_path / "a.mkv", 40), [], ffbin.run

    def loud(cmd, **options):
        done = run([*cmd[:-1], "-v", "verbose", cmd[-1]] if "-update" in cmd else cmd, **options)
        said.append(done.stderr if "-update" in cmd else b"")
        return done
    monkeypatch.setattr(ffbin, "run", loud)
    assert [_gray(frames.extract_stills(path, [3.2], 640)) for _ in range(2)] == [[6], [6]]
    [decoded] = re.findall(rb"(\d+) frames decoded", b"".join(said))  # Once for the two.
    assert int(decoded) < 40, "of 80"


def test_a_damaged_place_costs_no_still_after_it(tmp_path):
    path = _numbered(tmp_path / "a.ts", 40, rate=5)
    data = bytearray((tmp_path / "a.ts").read_bytes())
    data[len(data) // 2:len(data) * 5 // 8] = bytes(len(data) // 8)
    (tmp_path / "a.ts").write_bytes(data)
    for t in (22.3, 24.5, 27.3, 30.3):
        assert len(frames.extract_stills(path, [t], 640)) == 1, t
    assert len(frames.extract_frames(path, 30.0, 38.0)) == 8


def test_a_replaced_stream_with_other_times_gives_its_own_stills(tmp_path):
    path = _numbered(tmp_path / "a.ts", 10)
    before = _gray(frames.extract_stills(path, [2.6], 640))
    _numbered(tmp_path / "a.ts", 10, "-output_ts_offset", "100")
    assert probe(path)["start_time"] > 100
    assert _gray(frames.extract_stills(path, [2.6], 640)) == before == [5]


def test_the_whole_video_is_read_by_one_ffmpeg_and_its_last_segment_by_a_second(
        tmp_path, monkeypatch):
    pytest.importorskip("posix", reason="on Windows each picture is sought on its own")
    path = _made(tmp_path / "a.mp4", 23.4, 15)
    started = []
    real = subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, *a, **k: (
        started.append(cmd), real(cmd, *a, **k))[1])
    spans = list(indexer.windows(23.4))
    list(frames.windows_and_stills(path, spans, still_times, 640))
    assert len([c for c in started if "ffmpeg" in c[0]]) == 2 and len(spans) == 5


@requires_unix
def test_a_slow_model_lets_few_pictures_wait(tmp_path, monkeypatch):
    path = _made(tmp_path / "long.mp4", 300, 5, "640x360")
    made = []

    class Kept(frames._Stills):
        def __init__(self, *args):
            super().__init__(*args)
            made.append(self)

    monkeypatch.setattr(frames, "_Stills", Kept)
    reading = frames.windows_and_stills(path, indexer.windows(300.0), still_times, 640)
    for _ in range(3):
        next(reading)
        time.sleep(2)
        assert made[0]._arrived[1].qsize() + len(made[0]._held) < 60, "of 300 in all"
    reading.close()


def test_a_reading_that_hangs_while_a_picture_is_awaited_is_given_up(monkeypatch):
    monkeypatch.setattr(ffbin, "TIMEOUT_S", 0.2)
    stills = frames._Stills(1.0, 640)
    with pytest.raises(ffbin.FFmpegTimeout, match="no picture"):
        stills.take(0, 1)
    stills.close()
