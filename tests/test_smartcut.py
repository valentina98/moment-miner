import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from click import ClickException
from click.testing import CliRunner

from moment_miner.cli import main
from moment_miner.export import Encode, export_clip, join_project, smart_cut
from moment_miner.ffbin import ffmpeg_exe, ffprobe_exe
from moment_miner.manifest import Manifest
from moment_miner.probe import keyframe_after, keyframe_before, probe

from .conftest import requires_ffmpeg

# fast_video is 10 s @ 50 fps with -g 25: keyframes on every 0.5 s, one
# frame is 0.02 s. The 15 fps fixture is too coarse to catch small errors —
# a four-frame mistake there is 0.27 s and hides inside any loose tolerance.
FRAME = 0.02


def _decoded(path: str, start: float, dur: float) -> bytes:
    """Raw decoded pixels — identity here is independent of container framing."""
    return subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-ss", f"{start}", "-i", path, "-t", f"{dur}",
         "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
        capture_output=True,
    ).stdout


def _digest(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def _stream_kinds(path: str) -> list[str]:
    out = subprocess.run(
        [ffprobe_exe(), "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_type", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True,
    ).stdout
    return out.split()


@requires_ffmpeg
def test_keyframe_helpers(fast_video):
    path = str(fast_video)
    assert abs(keyframe_before(path, 2.2) - 2.0) < 0.05
    assert abs(keyframe_after(path, 2.2) - 2.5) < 0.05
    assert keyframe_after(path, 9.99) is None


@requires_ffmpeg
def test_smart_cut_is_frame_accurate_at_both_ends(tmp_path, fast_video):
    out = tmp_path / "smart.mp4"
    _, a0, a1 = export_clip(str(fast_video), 2.2, 4.0, str(out))

    assert abs(a0 - 2.2) < 1e-6 and abs(a1 - 4.0) < 1e-6
    # Both boundaries are cut, so the duration lands within a frame either way.
    assert abs(probe(str(out))["duration"] - 1.8) < 2 * FRAME


@requires_ffmpeg
@pytest.mark.parametrize("end, frames", [(4.98, 139), (5.04, 142)])
def test_smart_cut_keeps_the_last_frame_when_the_end_is_between_keyframes(
        tmp_path, fast_video, end, frames):
    """4.0 above is a keyframe, where the end is a copied packet with its own
    duration; between keyframes it is re-encoded, and was dropped (#42)."""
    out = tmp_path / "smart.mp4"
    smart_cut(str(fast_video), [(2.2, end)], str(out))
    decoded = subprocess.run(
        [ffprobe_exe(), "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(out)],
        capture_output=True, text=True, check=True,
    ).stdout
    assert int(decoded) == frames


@requires_ffmpeg
def test_smart_cut_interior_is_the_untouched_source(tmp_path, fast_video):
    """The copied interior must decode identically AND sit at the right offset.

    Checking pixels alone passes even when the clip starts on the wrong
    frame; checking the offset is what catches a cut that is a few frames
    out. A hand-rolled ffmpeg version passed every other test here while
    starting four frames early.
    """
    out = tmp_path / "smart.mp4"
    export_clip(str(fast_video), 2.2, 4.0, str(out))

    # 2.7 s is past the first keyframe after 2.2 s, so it is copied, not recoded.
    source = _decoded(str(fast_video), 2.7, 0.2)
    assert source, "fixture produced no frames"
    assert _digest(_decoded(str(out), 2.7 - 2.2, 0.2)) == _digest(source)


@requires_ffmpeg
def test_no_smart_snaps_back_to_a_keyframe(tmp_path, fast_video):
    out = tmp_path / "snapped.mp4"
    _, a0, _ = export_clip(str(fast_video), 2.2, 4.0, str(out), smart=False)
    assert abs(a0 - 2.0) < 0.05
    assert len(_frames(out)) == 100   # 2.0 to 4.0 s; without B-frames the end is exact too


@requires_ffmpeg
def test_smart_cut_video_only_source(tmp_path, silent_video):
    """Canon clips are not all the same shape: 2M4A2377.MP4 has no audio."""
    out = tmp_path / "silent_cut.mp4"   # not the fixture's own path
    _, a0, a1 = export_clip(str(silent_video), 1.0, 2.0, str(out))
    assert abs(a0 - 1.0) < 1e-6 and abs(a1 - 2.0) < 1e-6
    assert _stream_kinds(str(out)) == ["video"]
    assert not probe(str(out))["has_audio"]


@requires_ffmpeg
def test_smart_cut_reports_failure(tmp_path):
    with pytest.raises(Exception):
        export_clip(str(tmp_path / "nope.mp4"), 1.0, 2.0, str(tmp_path / "o.mp4"))


@requires_ffmpeg
@pytest.mark.parametrize("smart", [True, False])
def test_a_clip_appears_under_its_name_only_once_complete(tmp_path, fast_video, monkeypatch,
                                                          smart):
    from moment_miner import export

    out = tmp_path / "clips" / "clip.mp4"
    out.parent.mkdir()
    real = export.smart_cut if smart else export._stream_copy

    def watched(*args):
        real(*args)
        part = args[-1]
        assert not out.exists() and part != str(out)

    monkeypatch.setattr(export, "smart_cut" if smart else "_stream_copy", watched)
    export_clip(str(fast_video), 2.2, 4.0, str(out), smart=smart)
    assert [p.name for p in out.parent.iterdir()] == ["clip.mp4"]


@pytest.mark.parametrize("stop", [RuntimeError("smart cut failed"), KeyboardInterrupt()])
def test_a_cut_that_stops_midway_leaves_no_file(tmp_path, monkeypatch, stop):
    from moment_miner import export

    def half_written(path, spans, part):
        with open(part, "wb") as f:
            f.write(b"truncated")
        raise stop

    monkeypatch.setattr(export, "smart_cut", half_written)
    with pytest.raises(type(stop)):
        export_clip(str(tmp_path / "src.mp4"), 1.0, 2.0, str(tmp_path / "clip.mp4"))
    assert list(tmp_path.iterdir()) == []


def test_an_index_never_picks_up_a_clip_a_crash_left_half_written(tmp_path):
    from moment_miner.manifest import PARTIAL, Manifest

    (tmp_path / "footage").mkdir()
    (tmp_path / "footage" / "a.mp4").write_bytes(b"x" * 64)
    (tmp_path / "footage" / f"{PARTIAL}01_a-00.00.01.000-00.00.02.000.mp4").write_bytes(b"x")
    manifest = Manifest(tmp_path / "data" / "manifest.db")
    assert manifest.scan(tmp_path / "footage")["new"] == 1


def _frames(path) -> np.ndarray:
    raw = subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0",
         "-fps_mode", "passthrough", "-vf", "scale=40:30", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 30 * 40).astype(np.float64)


def _closest(frames, source) -> list[int]:
    """For each frame the source frame it differs least from, squared: |s|^2 - 2 s.f."""
    return ((source ** 2).sum(1) - 2 * frames @ source.T).argmin(1).tolist()


def _beeps(path) -> list[float]:
    """When each beep starts, in seconds."""
    raw = subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", "8000",
         "-f", "s16le", "-"], capture_output=True, check=True).stdout
    loud = np.abs(np.frombuffer(raw, np.int16).astype(int)) > 3000
    return [i / 8000 for i in np.flatnonzero(loud) if not loud[max(0, i - 800):i].any()]


@pytest.fixture
def dated_video(tmp_path):
    """20 s at 50 fps with B-frames, a beep at every full second and a recording date."""
    out = tmp_path / "MVI_1.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=duration=20:size=320x240:rate=50",
         "-f", "lavfi", "-i",
         "aevalsrc='if(lt(mod(t,1),0.05),sin(2*PI*1000*t),0)':d=20:s=48000",
         "-c:v", "libx264", "-preset", "ultrafast", "-bf", "2", "-g", "25", "-c:a", "aac",
         "-metadata", "creation_time=2026-05-01T10:00:00Z", str(out)],
        check=True, capture_output=True)
    return out


def _project(video, *segments, version=2):
    out = video.with_name(f"{video.stem}-short.llc")
    out.write_text(json.dumps({"version": version, "mediaFileName": video.name, "cutSegments": [
        {"start": a, "end": b} if b else {"start": a} for a, b in segments]}))
    return out


@requires_ffmpeg
def test_join_writes_the_parts_as_one_video_frame_by_frame(tmp_path, dated_video):
    # Out of order, two that overlap, one inside a single keyframe interval, one open end.
    project = _project(dated_video, (15.5, None), (6.0, 7.0), (1.3, 3.72), (6.5, 7.5), (9.14, 9.38),
                       version=1)
    out, video, parts = join_project(project, tmp_path / "out")
    assert parts == [(1.3, 3.72), (6.0, 7.5), (9.14, 9.38), (15.5, 20.0)]
    assert (out, video) == (str(tmp_path / "out" / "MVI_1-short.mp4"), str(dated_video))

    want = [f for a, b in parts for f in range(round(a * 50), round(b * 50))]
    assert _closest(_frames(out), _frames(dated_video)) == want
    starts, at = [], 0.0
    for a, b in parts:
        starts += [at + s - a for s in range(20) if a <= s < b]
        at += b - a
    assert _beeps(out) == pytest.approx(starts, abs=FRAME + 0.005)


@pytest.fixture
def exact_video(tmp_path, request):
    """130 frames at a rate no decimal time can hold, a keyframe every 25."""
    out = tmp_path / f"exact.{request.param}"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30000/1001",
         "-f", "lavfi", "-i", "sine=sample_rate=48000", "-frames:v", "130", "-shortest",
         "-c:v", "libx264", "-preset", "ultrafast", "-bf", "2", "-g", "25", "-c:a", "aac", str(out)],
        check=True, capture_output=True)
    return out


def _frame_times(path) -> list[float]:
    """When each frame is shown, from the start of the file."""
    found = json.loads(subprocess.run(
        [ffprobe_exe(), "-v", "error", "-select_streams", "v:0", "-show_entries",
         "packet=pts_time:format=start_time", "-of", "json", str(path)],
        capture_output=True, check=True).stdout)
    return sorted(float(p["pts_time"]) - float(found["format"]["start_time"])
                  for p in found["packets"])


@requires_ffmpeg
@pytest.mark.parametrize("exact_video", ["mp4", "ts"], indirect=True)
@pytest.mark.parametrize("digits", [6, 3])
def test_a_time_that_names_a_frame_cuts_at_that_frame(tmp_path, exact_video, digits):
    """LosslessCut writes the times of the frames its user stepped to. Frame 15
    of the MP4 is at 0.5005 s, the most that 3 digits can be off."""
    times, source = _frame_times(exact_video), _frames(exact_video)
    for way in (None, Encode()):
        out, _, _ = export_clip(
            str(exact_video), round(times[15], digits), round(times[49], digits),
            str(tmp_path / f"{bool(way)}{exact_video.suffix}"), encode=way)
        assert _closest(_frames(out), source) == list(range(15, 49)), way


@requires_ffmpeg
@pytest.mark.parametrize("exact_video", ["mp4"], indirect=True)
def test_a_cut_on_keyframes_encodes_nothing_again(tmp_path, exact_video, monkeypatch):
    from smartcut.cut_video import VideoCutter

    def no_recode(*_):
        raise AssertionError("a frame was encoded again")

    monkeypatch.setattr(VideoCutter, "recode_segment", no_recode)
    times = _frame_times(exact_video)
    out, _, _ = export_clip(str(exact_video), round(times[25], 6), round(times[75], 6),
                            str(tmp_path / "clip.mp4"))
    assert _closest(_frames(out), _frames(exact_video)) == list(range(25, 75))


@requires_ffmpeg
@pytest.mark.parametrize("exact_video", ["ts", "mp4", "mkv"], indirect=True)
def test_no_smart_starts_at_the_keyframe_it_names(tmp_path, exact_video):
    times = _frame_times(exact_video)
    out, start, _ = export_clip(str(exact_video), times[70], times[100],
                                str(tmp_path / f"clip{exact_video.suffix}"), smart=False)
    assert start == pytest.approx(times[50], abs=1e-5)
    assert _closest(_frames(out), _frames(exact_video))[:50] == list(range(50, 100))


@requires_ffmpeg
@pytest.mark.parametrize("ext", ["mp4", "mov"])
def test_no_smart_finds_its_keyframe_among_uneven_frame_times(tmp_path, ext):
    """As from a phone. The first frame is shown for three, so later keyframes
    are decoded closer to the time they are shown than the first one is."""
    video = tmp_path / f"uneven.{ext}"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25",
         "-vf", "setpts='if(N,N+2,0)/25/TB'", "-fps_mode", "passthrough", "-frames:v", "100",
         "-c:v", "libx264", "-preset", "ultrafast", "-bf", "2", "-g", "25", str(video)],
        check=True, capture_output=True)
    times = _frame_times(video)
    out, start, _ = export_clip(str(video), times[60], times[80],
                                str(tmp_path / f"clip.{ext}"), smart=False)
    assert start == pytest.approx(times[50], abs=1e-5)
    assert _closest(_frames(out), _frames(video))[:30] == list(range(50, 80))


def test_a_stream_copy_without_a_picture_is_refused(tmp_path, monkeypatch):
    from moment_miner import export

    def only_sound(cmd, out, **_):
        Path(out).write_bytes(b"x" * 2000)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(export.ffbin, "run_while_growing", only_sound)
    monkeypatch.setattr(export, "probe", lambda _: {
        "start_time": 0.0, "b_frames": False, "container": "mpegts"})
    monkeypatch.setattr(export, "keyframe_before", lambda *_: 0.0)
    with pytest.raises(RuntimeError, match=r"no picture between 0\.000 and 2\.000 s"):
        export_clip(str(tmp_path / "a.ts"), 1.0, 2.0, str(tmp_path / "clip.ts"), smart=False)
    assert list(tmp_path.iterdir()) == []


@requires_ffmpeg
def test_a_part_between_two_frames_is_refused(tmp_path, dated_video):
    """The frames are at 9.14 and 9.16, so it would leave only a gap."""
    with pytest.raises(ClickException, match=r"no picture between 9\.141 and 9\.155 s"):
        join_project(_project(dated_video, (1.0, 2.0), (9.141, 9.155)), tmp_path / "out")
    assert list((tmp_path / "out").iterdir()) == []
    with pytest.raises(RuntimeError, match="no picture"):
        export_clip(str(dated_video), 9.141, 9.155, str(tmp_path / "clip.mp4"))
    export_clip(str(dated_video), 9.141, 9.161, str(tmp_path / "clip.mp4"))


@requires_ffmpeg
def test_a_smart_cut_keeps_the_recording_date(tmp_path, dated_video):
    assert probe(str(dated_video))["shot_at"].startswith("2026-05-01T10:00:00")
    clip, *_ = export_clip(str(dated_video), 1.0, 2.0, str(tmp_path / "clip.mp4"))
    joined, *_ = join_project(_project(dated_video, (1.0, 2.0), (4.0, 5.0)), tmp_path / "out")
    for f in (clip, joined):
        assert probe(f)["shot_at"].startswith("2026-05-01T10:00:00")


@requires_ffmpeg
def test_mm_cut_join_writes_one_video_that_an_index_leaves_out(tmp_path, dated_video):
    def cut(*args):
        return CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "cut", *map(str, args)])

    project = _project(dated_video, (1.0, 2.0), (4.0, 5.5))
    result = cut(project, "--join", "-o", tmp_path / "out")
    assert result.exit_code == 0, result.output
    assert "2 part(s), 00:00:02" in result.output
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["MVI_1-short.mp4"]
    counts = Manifest(tmp_path / "data" / "manifest.db").scan(tmp_path / "out")
    assert counts["new"] == 0

    again = cut(project, "--join", "-o", tmp_path / "out")
    assert again.exit_code == 1 and "the name was taken" in again.output


@pytest.mark.parametrize("option", ["--no-smart", "--re-encode"])
def test_join_goes_with_no_other_way_to_cut(tmp_path, option):
    (tmp_path / "a.llc").write_text("{}")
    result = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "cut",
                                       str(tmp_path / "a.llc"), "--join", option])
    assert result.exit_code == 2 and "--join cuts" in result.output


@pytest.mark.parametrize("segments, message", [
    ([], "no segment to cut"), ([(4.0, None)], "no segment to cut"),
    ([(1.0, 2.0), (4.0, 3.0)], "nothing to cut from 4.000 to 3.000 s"),
    ([(1.0, 2.0), (25.0, 30.0)], "nothing to cut from 25.000 to 10.000 s")])
def test_a_project_that_cannot_be_joined_whole_is_not_joined(tmp_path, monkeypatch, segments, message):
    monkeypatch.setattr("moment_miner.export.probe", lambda _: {"duration": 10.0})
    (tmp_path / "a.mp4").write_bytes(b"x")
    with pytest.raises(ClickException, match=message):
        join_project(_project(tmp_path / "a.mp4", *segments), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_failed_join_is_reported_and_leaves_no_file(tmp_path, monkeypatch):
    def half_written(path, spans, part):
        Path(part).write_bytes(b"truncated")
        raise RuntimeError("no space left on device")

    monkeypatch.setattr("moment_miner.export.probe", lambda _: {"duration": 10.0})
    monkeypatch.setattr("moment_miner.export.smart_cut", half_written)
    (tmp_path / "a.mp4").write_bytes(b"x")
    result = CliRunner().invoke(main, [
        "--data-dir", str(tmp_path / "data"), "cut", str(_project(tmp_path / "a.mp4", (1.0, 2.0))),
        "--join", "-o", str(tmp_path / "out")])
    assert result.exit_code == 1 and "no space left on device" in result.output
    assert list((tmp_path / "out").iterdir()) == []


def _made(tmp_path, name, *options) -> Path:
    """12 s in 320x240, where no two frames look the same."""
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=duration=12:size=320x240:rate=25",
         *options, str(tmp_path / name)], check=True, capture_output=True)
    return tmp_path / name


@requires_ffmpeg
@pytest.mark.parametrize("name, options", [
    ("open.mp4", ["-c:v", "libx264", "-preset", "ultrafast", "-g", "30", "-bf", "3", "-x264-params", "open-gop=1"]),
    ("open.mkv", ["-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "keyint=30:log-level=error"]),
])
def test_a_cut_through_open_gops_keeps_every_frame(tmp_path, name, options):
    """Their first frames need the GOP before, which the cut leaves out."""
    video = _made(tmp_path, name, *options)
    times, source = _frame_times(video), _frames(video)
    out = tmp_path / f"out{video.suffix}"
    smart_cut(str(video), [(times[20], times[100]), (times[165], times[250])], str(out))
    assert _closest(_frames(out), source) == [*range(20, 100), *range(165, 250)]


@requires_ffmpeg
@pytest.mark.parametrize("first, last, encoded", [(0, 80, [3]), (35, 100, [1, 2, 3])])
def test_an_open_gop_is_copied_only_behind_the_one_before(
        tmp_path, monkeypatch, first, last, encoded):
    """The keyframes are 0, 30, 40 and 70. The one at 40, a change of scene, has
    no frames that need the GOP before, but behind encoded frames a decoder can
    still show the ones after it in the wrong order."""
    from smartcut.cut_video import VideoCutter

    again, recode = [], VideoCutter.recode_segment
    monkeypatch.setattr(VideoCutter, "recode_segment",
                        lambda self, s: again.append(s.gop_index) or recode(self, s))
    video = _made(tmp_path, "open.mp4", "-vf", "negate=enable='gte(n,40)'", "-frames:v", "100",
                  "-c:v", "libx264", "-preset", "veryfast", "-g", "30", "-bf", "3",
                  "-x264-params", "open-gop=1")
    times = _frame_times(video)
    out, _, _ = export_clip(str(video), times[first], [*times, 9.0][last], str(tmp_path / "clip.mp4"))
    assert _closest(_frames(out), _frames(video)) == list(range(first, last))
    assert again == encoded


@requires_ffmpeg
@pytest.mark.parametrize("ticks", ["12800", "25"])
def test_a_prores_cut_between_two_frames_starts_and_ends_at_the_next(tmp_path, ticks):
    """Also where the file's clock ticks once a frame."""
    video = _made(tmp_path, "pro.mov", "-c:v", "prores_ks", "-video_track_timescale", ticks)
    out, _, _ = export_clip(str(video), 6.13, 7.21, str(tmp_path / "clip.mov"))
    assert _closest(_frames(out), _frames(video)) == list(range(154, 181))


@requires_ffmpeg
@pytest.mark.parametrize("start, end", [(2, 6), (6, 12)])
def test_a_cut_beside_a_frame_held_for_seconds_is_as_long_as_asked(tmp_path, start, end):
    """The frame at 4 s stays until 10 s."""
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=duration=14:size=192x128:rate=25",
         "-f", "lavfi", "-i", "sine=duration=14", "-vf", "select='not(between(t,4.01,9.99))'",
         "-fps_mode", "vfr", "-c:v", "libx264", "-g", "1", "-c:a", "aac", str(tmp_path / "held.mp4")],
        check=True, capture_output=True)
    out, _, _ = export_clip(str(tmp_path / "held.mp4"), start, end, str(tmp_path / "clip.mp4"))
    sound = float(subprocess.run(
        [ffprobe_exe(), "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=duration",
         "-of", "csv=p=0", out], capture_output=True, text=True, check=True).stdout)
    assert abs(sound - (end - start)) < 0.05


@requires_ffmpeg
def test_prores_is_cut_where_its_picture_ends_before_its_sound_but_not_beside_a_held_frame(tmp_path):
    """The picture ends at 2 s, the sound at 2.1; the frame at 3 s stays until 6 s."""
    for name, picture, sound, frames in (("tail.mov", 2, 2.1, "1"),
                                         ("held.mov", 7, 7, "not(between(t,3.01,5.99))")):
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi",
             "-i", f"testsrc2=duration={picture}:size=192x128:rate=25",
             "-f", "lavfi", "-i", f"sine=duration={sound}", "-vf", f"select='{frames}'",
             "-fps_mode", "vfr", "-c:v", "prores_ks", "-c:a", "pcm_s16le", str(tmp_path / name)],
            check=True, capture_output=True)
    out, _, _ = export_clip(str(tmp_path / "tail.mov"), 1, 2, str(tmp_path / "clip.mov"))
    assert len(_frame_times(out)) == 25
    with pytest.raises(RuntimeError, match="smart cut failed: .*; try single clips with --re-encode$"):
        export_clip(str(tmp_path / "held.mov"), 4, 7, str(tmp_path / "no.mov"))


@requires_ffmpeg
def test_a_title_in_another_encoding_does_not_stop_a_cut(tmp_path):
    video = _made(tmp_path, "cafe.mp4", "-c:v", "libx264", "-g", "25", "-metadata", b"title=Caf\xe9")
    out, _, _ = export_clip(str(video), 1.2, 3.32, str(tmp_path / "clip.mp4"))
    assert _closest(_frames(out), _frames(video)) == list(range(30, 83))


@requires_ffmpeg
def test_a_full_disk_is_not_answered_with_another_way_to_cut(tmp_path, fast_video, monkeypatch):
    def full(*_, **__):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("smartcut.cut_video.smart_cut", full)
    with pytest.raises(RuntimeError, match=r"smart cut failed: .*No space left on device$"):
        export_clip(str(fast_video), 1.0, 2.0, str(tmp_path / "clip.mp4"))


@requires_ffmpeg
def test_a_cut_that_smartcut_cannot_do_names_the_way_out(tmp_path):
    video = _made(tmp_path, "dnx.mov", "-frames:v", "50", "-c:v", "dnxhd",
                  "-profile:v", "dnxhr_sq", "-pix_fmt", "yuv422p")
    with pytest.raises(RuntimeError, match="; try single clips with --re-encode --codec prores$"):
        export_clip(str(video), 0.5, 1.0, str(tmp_path / "clip.mov"))
    assert list(tmp_path.iterdir()) == [video]
    out, _, _ = export_clip(str(video), 0.52, 1.0, str(tmp_path / "clip.mov"), encode=Encode(codec="prores"))
    assert _closest(_frames(out), _frames(video)) == list(range(13, 25))


@requires_ffmpeg
@pytest.mark.parametrize("name, start, options", [
    ("dvd.ts", 2.48, ["-c:v", "mpeg2video", "-q:v", "2", "-g", "15", "-bf", "2"]),
    ("refresh.mp4", 2.48, ["-c:v", "libx264", "-g", "30", "-bf", "0",
                           "-x264-params", "intra-refresh=1"]),
    ("short.mkv", 0, ["-c:v", "libx265", "-x265-params",
                      "keyint=4:min-keyint=4:bframes=3:log-level=error"]),
])
def test_a_cut_with_missing_or_extra_frames_is_refused(tmp_path, name, start, options):
    video = _made(tmp_path, name, *options)
    with pytest.raises(RuntimeError, match="of 30 frames came out; try single clips with --re-encode"):
        export_clip(str(video), start, start + 1.2, str(tmp_path / f"clip{video.suffix}"))
    assert list(tmp_path.iterdir()) == [video]


@requires_ffmpeg
def test_a_cut_to_the_end_keeps_a_frame_shown_at_the_very_end(tmp_path):
    """In AVI with B-frames the times of all frames are one frame late."""
    video = _made(tmp_path, "old.avi", "-c:v", "mpeg4", "-bf", "2")
    out, _, _ = export_clip(str(video), 0, 12, str(tmp_path / "clip.avi"))
    assert len(_frames(out)) == 300


@requires_ffmpeg
def test_a_clip_of_a_file_that_starts_clean_is_not_decoded_again(tmp_path, monkeypatch):
    def decoded(_):
        raise AssertionError

    monkeypatch.setattr("moment_miner.export._frames", decoded)
    video = _made(tmp_path, "camera.mp4", "-c:v", "libx264", "-preset", "ultrafast", "-g", "30", "-bf", "3")
    out, _, _ = export_clip(str(video), 0, 4.48, str(tmp_path / "clip.mp4"))
    assert len(_frames(out)) == 112
