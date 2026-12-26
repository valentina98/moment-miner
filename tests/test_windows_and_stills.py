"""One reading of a video gives the frames of its index and the pictures of its captions."""
import subprocess
import time

import numpy as np
import pytest

from moment_miner import ffbin, frames, indexer
from moment_miner.captions import still_times
from moment_miner.probe import probe

from .conftest import requires_ffmpeg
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


@pytest.mark.parametrize("shown", ["lt(t,5)+gt(t,20)", "not(mod(n,45))"])
def test_a_video_that_stands_still_is_read_like_any_other(tmp_path, monkeypatch, shown):
    """ffmpeg repeats the last frame over a gap, more often than its pipe holds,
    before it comes to the next picture."""
    path = _made(tmp_path / "a.mp4", 44, 15, "800x450", "-vf", f"select='{shown}'",
                 "-fps_mode", "vfr")
    monkeypatch.setattr(ffbin, "TIMEOUT_S", 10)
    spans = list(indexer.windows(probe(path)["duration"]))
    alone = {(t0, t1): f for t0, t1, f in frames.extract_windows(path, spans)}
    seen = 0
    for t0, t1, got, stills in frames.windows_and_stills(path, spans, still_times, 640):
        assert np.array_equal(got, alone.pop((t0, t1)))
        if (t0, t1) != spans[-1]:
            assert np.array_equal(stills, frames.extract_stills(path, still_times(t0, t1), 640))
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
    # The pass over the whole video leaves them to be read on their own.
    found = frames.windows_and_stills(path, [(0.0, 8.0), (12.0, 20.0)], still_times, 640)
    assert [stills for *_, stills in found] == [None, None]


@requires_ffmpeg
def test_a_picture_that_starts_after_the_sound_has_the_times_of_the_file(tmp_path):
    path = _slides(tmp_path / "a.mp4", late=3)
    shown = lambda *times: _numbers(frames.extract_stills(path, times, 640))
    assert shown(1.0) == [1] and shown(12.0) == [1] and shown(14.0) == [2]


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
    both = [{(t0, t1): (f, s) for t0, t1, f, s in frames.windows_and_stills(
        video, [(4.0, 12.0), (4.4, 12.4)], still_times, 640)} for video in (path, mp4)]
    for span, (want_frames, want_stills) in both[1].items():
        got_frames, got_stills = both[0][span]
        assert len(got_frames) == 8 and np.array_equal(got_frames, want_frames), span
        assert np.array_equal(got_stills, want_stills), span
        assert np.array_equal(frames.extract_stills(path, still_times(*span), 640), want_stills)


def test_the_whole_video_is_read_by_one_ffmpeg_and_its_last_segment_by_a_second(
        tmp_path, monkeypatch):
    path = _made(tmp_path / "a.mp4", 23.4, 15)
    started = []
    real = subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, *a, **k: (
        started.append(cmd), real(cmd, *a, **k))[1])
    spans = list(indexer.windows(23.4))
    list(frames.windows_and_stills(path, spans, still_times, 640))
    assert len([c for c in started if "ffmpeg" in c[0]]) == 2 and len(spans) == 5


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
