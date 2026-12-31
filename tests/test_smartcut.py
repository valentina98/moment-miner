import errno
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from click import ClickException
from click.testing import CliRunner

from moment_miner.cli import main
from moment_miner.export import (Encode, cut_here, cut_project, export_clip, join_project,
                                 open_project, smart_cut)
from moment_miner.ffbin import ffmpeg_exe, ffprobe_exe
from moment_miner.manifest import Manifest
from moment_miner.probe import keyframe_before, may_lack_its_end, probe, unreadable_sound
from moment_miner.shorten import fault_of, length

from .conftest import requires_ffmpeg, requires_unix, with_unreadable_sound

# fast_video is 10 s @ 50 fps with -g 25: keyframes on every 0.5 s, one
# frame is 0.02 s. The 15 fps fixture is too coarse to catch small errors —
# a four-frame mistake there is 0.27 s and hides inside any loose tolerance.
FRAME = 0.02


def _decoded(path: str, start: float, dur: float, pix_fmt: str = "yuv420p") -> bytes:
    """Raw decoded pixels — identity here is independent of container framing."""
    return subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-ss", f"{start}", "-i", path, "-t", f"{dur}",
         "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", pix_fmt, "-"],
        capture_output=True,
    ).stdout


def _digest(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def _stream_kinds(path: str) -> list[str]:
    out = subprocess.run(
        [ffprobe_exe(), "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True,
    ).stdout
    return out.split()


@requires_ffmpeg
def test_keyframe_before(fast_video):
    assert abs(keyframe_before(str(fast_video), 2.2) - 2.0) < 0.05


@pytest.fixture
def in_this_process(monkeypatch):
    """The default cut in this process, where a test can replace a part of it."""
    from moment_miner import export

    monkeypatch.setattr(export, "smart_cut", lambda path, spans, out, _: cut_here(path, spans, out))


@requires_ffmpeg
def test_smart_cut_is_frame_accurate_at_both_ends(tmp_path, fast_video):
    out = tmp_path / "smart.mp4"
    _, a0, a1 = export_clip(str(fast_video), 2.2, 4.0, str(out))

    assert abs(a0 - 2.2) < 1e-6 and abs(a1 - 4.0) < 1e-6
    # Both boundaries are cut, so the duration lands within a frame either way.
    assert abs(probe(str(out))["duration"] - 1.8) < 2 * FRAME


@requires_ffmpeg
def test_a_video_in_rgb_is_refused_with_the_way_that_keeps_its_color(tmp_path):
    source, out = tmp_path / "a.mp4", tmp_path / "clip.mp4"
    subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc2=duration=3:size=160x120:rate=25",
         "-c:v", "libx264rgb", "-g", "25", str(source)], check=True)
    with pytest.raises(RuntimeError, match="RGB color; try single clips with --no-smart"):
        smart_cut(str(source), [(0.52, 2.6)], str(out))
    export_clip(str(source), 0.52, 2.6, str(out), smart=False)
    assert probe(str(out))["pix_fmt"] == "gbrp"


@requires_ffmpeg
@pytest.mark.parametrize("held_s, begins, options", [
    (3, 5, []), (3, 1, []), (130, 132, []), (130, 132, ["-bf", "0"])])
def test_a_clip_that_ends_soon_after_a_long_held_frame_has_its_own_length(
        tmp_path, held_s, begins, options):
    source, out, start = tmp_path / "a.mp4", tmp_path / "clip.mp4", 2 + held_s
    subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-f", "lavfi",
         "-i", f"testsrc2=duration={start + 3}:size=160x120:rate=25",
         "-vf", f"select='lt(t,2)+gte(t,{start})'", "-fps_mode", "vfr",
         "-c:v", "libx264", "-g", "25", "-pix_fmt", "yuv420p", *options, str(source)], check=True)
    smart_cut(str(source), [(begins, start + 1)], str(out))
    lasts = pytest.approx(start + 1 - begins, abs=0.001)
    assert probe(str(out))["duration"] == lasts
    assert _decoded(str(out), 0, 999) == _decoded(str(source), begins, start + 1 - begins)
    # Some players take the length from here, ffprobe does not.
    header = out.read_bytes().partition(b"mvhd")[2]
    scale, length = struct.unpack(">II", header[12:20])
    assert length / scale == lasts


@requires_ffmpeg
@pytest.mark.parametrize("name, pix_fmt", [
    ("a.mp4", "yuv420p"), ("a.mkv", "yuv444p"), ("a.mov", "yuv420p10le")])
def test_a_clip_of_a_lossless_video_is_lossless(tmp_path, name, pix_fmt):
    source, out = tmp_path / name, tmp_path / f"clip-{name}"
    subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc2=duration=6:size=320x240:rate=25",
         "-c:v", "libx264", "-qp", "0", "-pix_fmt", pix_fmt, "-g", "25", str(source)], check=True)
    smart_cut(str(source), [(0.52, 2.6), (3.2, 5.4)], str(out))
    parts = [_decoded(str(source), a, b - a, pix_fmt) for a, b in ((0.52, 2.6), (3.2, 5.4))]
    assert all(parts) and _decoded(str(out), 0, 9, pix_fmt) == b"".join(parts)


@requires_unix
@requires_ffmpeg
def test_a_killed_look_for_loss_ends_the_cut(tmp_path, monkeypatch):
    source, killed = _made(tmp_path, "a.mp4", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p"), tmp_path / "ffmpeg"
    killed.write_text("#!/bin/sh\nkill -9 $$\n")
    killed.chmod(0o755)
    monkeypatch.setattr("moment_miner.ffbin.ffmpeg_exe", lambda: str(killed))
    with pytest.raises(RuntimeError, match="memory runs out$"):
        cut_here(str(source), [(0.52, 2.6)], str(tmp_path / "b.mp4"))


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
def test_an_m4v_is_cut_like_the_same_video_as_mp4(tmp_path, fast_video):
    """For this ending ffmpeg has a format of its own, which holds less than an MP4."""
    video = tmp_path / "film.m4v"
    shutil.copy(fast_video, video)
    clip = export_clip(str(video), 2.2, 4.1, str(tmp_path / "clips.m4v"))[0]
    same = export_clip(str(fast_video), 2.2, 4.1, str(tmp_path / "clips.mp4"))[0]
    assert _digest(_decoded(clip, 0, 5)) == _digest(_decoded(same, 0, 5))
    assert probe(clip)["video_duration"] == pytest.approx(1.9, abs=0.001)


@requires_ffmpeg
def test_smart_cut_video_only_source(tmp_path, silent_video):
    """Canon clips are not all the same shape: 2M4A2377.MP4 has no audio."""
    out = tmp_path / "silent_cut.mp4"   # not the fixture's own path
    _, a0, a1 = export_clip(str(silent_video), 1.0, 2.0, str(out))
    assert abs(a0 - 1.0) < 1e-6 and abs(a1 - 2.0) < 1e-6
    assert _stream_kinds(str(out)) == ["video"]
    assert not probe(str(out))["has_audio"]


@requires_ffmpeg
@pytest.mark.parametrize("track, codec, way, frames", [
    (0, b"apac", None, [60, 45]), (1, b"apac", None, [60, 45]), (1, b"ac-4", None, [60, 45]),
    (1, b"apac", "--join", [105]), (1, b"apac", "--re-encode", [60, 45]),
    (1, b"apac", "--no-smart", [65, 50])])
def test_a_clip_leaves_out_only_the_sound_that_cannot_be_read(
        tmp_path, fast_video, track, codec, way, frames):
    """ffprobe has a name for AC-4, and still nothing decodes it."""
    video = with_unreadable_sound(fast_video, track, codec)
    assert unreadable_sound(str(video)) == [track]
    project = _project(video, (1.1, 2.3), (4.1, 5.0))
    result = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "cut", str(project),
                                       "-o", str(tmp_path / "out"), *[way] * bool(way)])
    assert result.exit_code == 0, result.output
    assert result.output.count("left out of the clips: 1 sound track(s)") == 1
    clips = sorted((tmp_path / "out").iterdir())
    assert [len(_frames(str(c))) for c in clips] == frames
    for clip in clips:
        assert _stream_kinds(str(clip)) == ["video", "audio"]
        assert probe(str(clip))["audio_codec"] == "aac"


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


@pytest.mark.parametrize("name", ["clip.mp4", "clip.m4v"])
def test_two_cuts_of_one_clip_name_at_once_do_not_share_a_file(tmp_path, name):
    from moment_miner.export import NameTaken, _new_clip

    out = tmp_path / name
    with pytest.raises(NameTaken), _new_clip(str(out)) as second:
        with _new_clip(str(out)) as first:
            for part, recording in ((first, "one"), (second, "another")):
                with open(part, "w") as f:
                    f.write(recording)
    assert [(p.name, p.read_text()) for p in tmp_path.iterdir()] == [(name, "one")]


@requires_unix
@pytest.mark.parametrize("links", [True, False])
def test_a_clip_that_gets_its_name_in_the_same_moment_is_not_replaced(tmp_path, monkeypatch, links):
    from moment_miner import export

    out, link = tmp_path / "clip.mp4", os.link

    def after_the_other_run(part, name):
        out.write_text("the other one")
        if not links:
            raise PermissionError(errno.EPERM, "Operation not permitted")
        link(part, name)

    monkeypatch.setattr(export.os, "link", after_the_other_run)
    with pytest.raises(export.NameTaken), export._new_clip(str(out)) as part:
        Path(part).write_text("mine")
    assert [p.read_text() for p in tmp_path.iterdir()] == ["the other one"]


@requires_unix
def test_a_clip_gets_its_name_on_a_drive_without_hard_links(tmp_path, monkeypatch):
    from moment_miner import export

    def refused(*_):
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(export.os, "link", refused)
    with export._new_clip(str(tmp_path / "clip.mp4")) as part:
        Path(part).write_text("mine")
    assert [(p.name, p.read_text()) for p in tmp_path.iterdir()] == [("clip.mp4", "mine")]


@requires_ffmpeg
def test_the_cut_that_comes_second_leaves_the_first_ones_clip_known(tmp_path, fast_video, monkeypatch):
    videos, others = tmp_path / "videos", []
    videos.mkdir()
    project = _project(Path(shutil.copy(fast_video, videos)), (1.0, 2.0))

    def mm(*args):
        return CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), *map(str, args)])

    def noted(self, clip, real=Manifest.add_export):
        new = real(self, clip)
        if not others:
            others.append(None)
            others.append(mm("cut", project, "-o", videos))
        return new

    monkeypatch.setattr(Manifest, "add_export", noted)
    assert "the name was taken" in mm("cut", project, "-o", videos).output
    assert others[1].exit_code == 0, others[1].output
    mm("index", videos, "--backend", "mock", "--no-asr", "--no-estimate")
    assert [Path(p).name for p in Manifest(tmp_path / "data" / "manifest.db").paths()] == [fast_video.name]


@pytest.mark.parametrize("stop", [RuntimeError("smart cut failed"), KeyboardInterrupt("stopped")])
def test_a_cut_that_stops_midway_leaves_no_file(tmp_path, monkeypatch, stop):
    from moment_miner import export

    def half_written(path, spans, part, *_):
        with open(part, "wb") as f:
            f.write(b"truncated")
        raise stop

    monkeypatch.setattr(export, "smart_cut", half_written)
    monkeypatch.setattr(export, "may_lack_its_end", lambda _: False)
    monkeypatch.setattr(export, "_check_size", lambda *_: None)
    with pytest.raises(type(stop), match=str(stop)):
        export_clip(str(tmp_path / "src.mp4"), 1.0, 2.0, str(tmp_path / "clip.mp4"))
    assert list(tmp_path.iterdir()) == []


@requires_unix
@requires_ffmpeg
def test_a_cut_killed_for_memory_is_named_and_the_next_clip_is_cut(tmp_path, fast_video, monkeypatch):
    clips, python = tmp_path / "clips", tmp_path / "python"
    clips.mkdir()
    python.write_text(f"""#!/bin/sh
if [ ! -e {tmp_path}/killed ]; then
    sed 's/.*"\\(.*\\)"]$/\\1/' > {tmp_path}/killed
    touch "$(cat {tmp_path}/killed)"
    kill -9 $$
fi
exec {sys.executable} "$@"
""")
    python.chmod(0o755)
    monkeypatch.setattr("moment_miner.export.sys.executable", str(python))
    written, _, failed = cut_project(_project(fast_video, (1.0, 2.0), (3.2, 4.0)), clips)
    assert [f.split(": ", 1)[1] for f in failed] == ["the cut was killed, as happens when memory runs out"]
    assert Path((tmp_path / "killed").read_text()).parent == clips
    assert [Path(w[0]) for w in written] == list(clips.iterdir())


@requires_ffmpeg
def test_a_python_file_in_the_working_folder_is_not_run_by_a_cut(tmp_path, fast_video, monkeypatch):
    (tmp_path / "numpy.py").write_text("raise SystemExit('this file was run')")
    monkeypatch.chdir(tmp_path)
    export_clip(str(fast_video), 1.0, 2.0, str(tmp_path / "clip.mp4"))


def test_a_cut_runs_the_same_copy_of_the_package_as_mm(tmp_path, monkeypatch):
    copy = tmp_path / "moment_miner"
    copy.mkdir()
    (copy / "__init__.py").touch()
    (copy / "export.py").write_text("def cut_here(*_): raise RuntimeError('this copy')")
    monkeypatch.syspath_prepend(tmp_path)
    with pytest.raises(RuntimeError, match="^this copy$"):
        smart_cut("video.mp4", [(1.0, 2.0)], str(tmp_path / "clip.mp4"))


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


@requires_ffmpeg
@pytest.mark.parametrize("rate", [25, 50])
def test_joined_parts_that_start_or_end_between_two_pictures_keep_the_frame_rate(
        tmp_path, dated_video, rate):
    video = tmp_path / "MVI_2.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(dated_video), "-r", str(rate), "-c:v", "libx264",
         "-preset", "ultrafast", "-bf", "2", "-g", "25", "-c:a", "copy", str(video)],
        check=True, capture_output=True)
    project = _project(video, (1.31, 3.73), (5.99, 7.25), (9.15, 9.39))
    out, _, parts = join_project(project, tmp_path / "out")

    want = [f for a, b in parts for f in range(math.ceil(a * rate), math.ceil(b * rate))]
    assert _closest(_frames(out), _frames(video)) == want
    assert _frame_times(out) == pytest.approx([i / rate for i in range(len(want))], abs=0.0005)
    assert probe(out)["fps"] == rate
    assert _beeps(out) == pytest.approx([want.index(s * rate) / rate for s in (2, 3, 6, 7)],
                                        abs=FRAME + 0.005)


@requires_ffmpeg
def test_a_joined_video_is_as_long_as_its_parts_where_the_frame_rate_drops(tmp_path):
    """As a phone's does in the dark. `mm shorten` keeps the original of a longer one."""
    video = tmp_path / "phone.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=duration=9:size=320x240:rate=30",
         "-vf", "settb=1/90000,setpts='(2*floor(N/42)+if(lt(mod(N,42),30),mod(N,42)/30,"
         "1+(mod(N,42)-30)/12))/TB'", "-fps_mode", "passthrough", "-enc_time_base", "1/90000",
         "-frames:v", "252", "-c:v", "libx264", "-preset", "ultrafast", "-g", "30", str(video)],
        check=True, capture_output=True)
    # From a picture to just after one, with the next 0.083 s later.
    project = _project(video, *[(t, t + 1.17) for t in (2, 4, 6, 8)])
    out, _, parts = join_project(project, tmp_path / "out")
    assert fault_of(out, length(parts), len(parts)) is None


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
    return sorted(float(p["pts_time"]) - float(found["format"].get("start_time", 0))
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
@pytest.mark.usefixtures("in_this_process")
@pytest.mark.parametrize("exact_video", ["mp4"], indirect=True)
def test_a_cut_on_keyframes_encodes_nothing_again(tmp_path, exact_video, monkeypatch):
    from moment_miner.smartcut.cut_video import VideoCutter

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


def test_the_default_cut_refuses_a_version_of_pyav_that_it_is_not_tested_with(tmp_path, monkeypatch):
    av = pytest.importorskip("av")
    monkeypatch.setattr(av, "__version__", "99.0")
    with pytest.raises(RuntimeError, match=r"needs PyAV .*, and 99\.0 is installed: pip install"):
        cut_here("a.mp4", [(0.0, 1.0)], str(tmp_path / "b.mp4"))


def test_a_stream_copy_without_a_picture_is_refused(tmp_path, monkeypatch):
    from moment_miner import export

    def only_sound(cmd, out, **_):
        Path(out).write_bytes(b"x" * 2000)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(export.ffbin, "run_while_growing", only_sound)
    monkeypatch.setattr(export, "probe", lambda _: {
        "start_time": 0.0, "b_frames": False, "container": "mpegts", "timecode_tracks": []})
    monkeypatch.setattr(export, "keyframe_before", lambda *_: 0.0)
    monkeypatch.setattr(export, "past_damage", lambda _: [])
    monkeypatch.setattr(export, "unreadable_sound", lambda _: [])
    monkeypatch.setattr(export, "may_lack_its_end", lambda _: False)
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


def test_a_joined_video_never_has_the_name_of_its_source(tmp_path, dated_video):
    """Beside a project with that bare name it would be cut as the source."""
    project = _project(dated_video, (1.0, 2.0)).rename(dated_video.with_suffix(".llc"))
    out, video, _ = join_project(project, tmp_path / "out")
    assert video == str(dated_video) and Path(out).name == f"{dated_video.stem}-joined{dated_video.suffix}"


@pytest.mark.parametrize("option", ["--no-smart", "--re-encode"])
def test_join_goes_with_no_other_way_to_cut(tmp_path, option):
    (tmp_path / "a.llc").write_text("{}")
    result = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "cut",
                                       str(tmp_path / "a.llc"), "--join", option])
    assert result.exit_code == 2 and "--join cuts" in result.output


@pytest.mark.parametrize("segments, message", [
    ([], "no segment that LosslessCut would export"),
    ([(4.0, None)], "no segment that LosslessCut would export"),
    ([(1.0, 2.0), (4.0, 3.0)], "nothing to cut from 4.000 s on: the part, or the video, ends at 3.000 s"),
    ([(1.0, 2.0), (25.0, 30.0)], "nothing to cut from 25.000 s on: the part, or the video, ends at 10.000 s")])
def test_a_project_that_cannot_be_joined_whole_is_not_joined(tmp_path, monkeypatch, segments, message):
    monkeypatch.setattr("moment_miner.export.probe", lambda _: {"duration": 10.0})
    (tmp_path / "a.mp4").write_bytes(b"x")
    with pytest.raises(ClickException, match=message):
        join_project(_project(tmp_path / "a.mp4", *segments), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_part_that_begins_before_the_video_begins_with_it(tmp_path, monkeypatch):
    monkeypatch.setattr("moment_miner.export.probe", lambda _: {"duration": 10.0})
    (tmp_path / "a.mp4").write_bytes(b"x")
    assert open_project(_project(tmp_path / "a.mp4", (-2.0, 30.0)))[1] == [(0.0, 10.0, "")]


def test_a_failed_join_is_reported_and_leaves_no_file(tmp_path, monkeypatch):
    def half_written(path, spans, part, *_):
        Path(part).write_bytes(b"truncated")
        raise RuntimeError("no space left on device")

    monkeypatch.setattr("moment_miner.export.probe", lambda _: {"duration": 10.0, "fps": 25.0})
    monkeypatch.setattr("moment_miner.export.smart_cut", half_written)
    monkeypatch.setattr("moment_miner.export._check_size", lambda *_: None)
    (tmp_path / "a.mp4").write_bytes(b"x")
    result = CliRunner().invoke(main, [
        "--data-dir", str(tmp_path / "data"), "cut", str(_project(tmp_path / "a.mp4", (1.0, 2.0))),
        "--join", "-o", str(tmp_path / "out")])
    assert result.exit_code == 1 and "no space left on device" in result.output
    assert list((tmp_path / "out").iterdir()) == []


@requires_ffmpeg
def test_all_frames_of_an_av1_clip_have_the_colors_of_the_source(tmp_path):
    video = _made(tmp_path, "a.mp4", "-c:v", "libsvtav1", "-preset", "10", "-g", "50", "-vf",
                  "format=yuv420p10le,setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc")
    out, _, _ = export_clip(str(video), 1.6, 4.4, str(tmp_path / "clip.mp4"))
    frames = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-of", "csv=p=0", "-show_entries",
         "frame=pix_fmt,color_space,color_primaries,color_transfer", out],
        check=True, capture_output=True, text=True).stdout.split()
    assert frames == ["yuv420p10le,bt2020nc,bt2020,smpte2084"] * 70


def _made(tmp_path, name, *options) -> Path:
    """12 s in 320x240, where no two frames look the same."""
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=duration=12:size=320x240:rate=25",
         *options, str(tmp_path / name)], check=True, capture_output=True)
    return tmp_path / name


@requires_ffmpeg
@pytest.mark.parametrize("options", [
    ["-c:v", "libsvtav1", "-preset", "10"],
    ["-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8"],
    ["-c:v", "libx265", "-preset", "ultrafast", "-maxrate", "300k", "-bufsize", "300k",
     "-x265-params", "strict-cbr=1"]])
def test_the_ends_of_a_clip_are_as_good_as_its_middle_whatever_the_bit_rate(tmp_path, options):
    video = _made(tmp_path, "a.mp4", "-vf", "noise=alls=8:allf=t", *options, "-b:v", "300k", "-g", "50")
    out, _, _ = export_clip(str(video), 1.6, 4.4, str(tmp_path / "clip.mp4"))
    clip, source = (np.frombuffer(_decoded(str(p), start, 2.8, "gray"), np.uint8).reshape(-1, 240 * 320)
                    for p, start in ((out, 0), (video, 1.6)))
    assert len(clip) == len(source) == 70
    assert np.abs(clip.astype(int) - source).mean(1).max() < 1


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
def test_a_clip_shows_the_frames_stored_behind_its_first_keyframe(tmp_path):
    """As a Canon camera stores them: frame 30 is the keyframe, 27 to 29 are stored behind
    it and do not need the frames before, so all are copied."""
    video = _made(tmp_path, "a.mp4", "-c:v", "libx265", "-preset", "ultrafast", "-x265-params",
                  "keyint=30:min-keyint=30:scenecut=0:b-adapt=0:b-pyramid=0:open-gop=0:radl=3:"
                  "log-level=error")
    start = _frame_times(video)[27] - 0.02  # between two frames, so nothing is shown at once
    out, _, _ = export_clip(str(video), start, start + 2, str(tmp_path / "clip.mp4"))
    assert _closest(_frames(out), _frames(video)) == list(range(27, 77))
    assert probe(out)["start_time"] == pytest.approx(0.02, abs=0.002)
    assert probe(out)["video_duration"] == pytest.approx(50 / probe(video)["fps"], abs=0.002)


@requires_ffmpeg
@pytest.mark.usefixtures("in_this_process")
@pytest.mark.parametrize("first, last, encoded", [(0, 80, [3]), (35, 100, [1, 2, 3])])
def test_an_open_gop_is_copied_only_behind_the_one_before(
        tmp_path, monkeypatch, first, last, encoded):
    """The keyframes are 0, 30, 40 and 70. The one at 40, a change of scene, has
    no frames that need the GOP before, but behind encoded frames a decoder can
    still show the ones after it in the wrong order."""
    from moment_miner.smartcut.cut_video import VideoCutter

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


def _held(tmp_path, keyframe_every="25", encoder="libx264", options=()):
    """The frame at 4 s, the 101st, stays until 10 s."""
    return _made(tmp_path, "held.mp4", "-vf", "select='not(between(t,4.01,9.99))'",
                 "-fps_mode", "vfr", "-c:v", encoder, "-g", keyframe_every, *options)


@requires_ffmpeg
@pytest.mark.parametrize("encoder", ["libx264", "libx265"])
@pytest.mark.parametrize("encode", [None, Encode()])
@pytest.mark.parametrize("start, end, times, frames", [
    (2, 6, [i / 25 for i in range(51)] + [3.96], [*range(50, 101), 100]),
    (6, 8, [0, 1.96], [100, 100]),
    (6, 10.08, [0, 4, 4.04], [100, 101, 102]),
    (3.96, 6, [0, 0.04, 2], [99, 100, 100]),
])
def test_a_held_frame_is_shown_from_the_clips_start_and_up_to_its_end(tmp_path, encoder, encode,
                                                                      start, end, times, frames):
    video = _held(tmp_path, encoder=encoder)
    out, _, _ = export_clip(str(video), start, end, str(tmp_path / "clip.mp4"), encode=encode)
    assert _frame_times(out) == pytest.approx(times, abs=0.002)
    assert _closest(_frames(out), _frames(video)) == frames
    assert probe(out)["duration"] == pytest.approx(end - start, abs=0.01)


@requires_ffmpeg
@pytest.mark.parametrize("encode", [None, Encode()])
@pytest.mark.parametrize("start, end, times", [
    (3.96, 8, [0, 0.04, 4]), (6, 8, [0, 1.96]), (6, 10, [0, 3.96])])
def test_the_last_frame_is_held_until_the_sound_ends(tmp_path, encode, start, end, times):
    video = _made(tmp_path, "tail.mp4", "-f", "lavfi", "-i", "sine=duration=10",
                  "-vf", "trim=end_frame=101", "-c:v", "libx264", "-g", "25")
    out, _, _ = export_clip(str(video), start, end, str(tmp_path / "clip.mp4"), encode=encode)
    assert _frame_times(out) == pytest.approx(times, abs=0.002)
    assert probe(out)["video_duration"] == pytest.approx(end - start, abs=0.01)


@requires_ffmpeg
@pytest.mark.parametrize("encode", [None, Encode()])
def test_a_clip_can_end_together_with_a_held_frame(tmp_path, encode):
    """Another keyframe follows it, so nothing else has to be encoded."""
    video = _held(tmp_path, options=("-force_key_frames", "10"))
    out, _, _ = export_clip(str(video), 2, 10, str(tmp_path / "clip.mp4"), encode=encode)
    assert _closest(_frames(out), _frames(video)) == [*range(50, 101), 100]
    assert probe(out)["duration"] == pytest.approx(8, abs=0.01)


@requires_ffmpeg
def test_a_re_encoded_clip_starts_with_the_held_frame_at_a_time_between_two_ticks(tmp_path):
    """MKV counts in milliseconds."""
    video = tmp_path / "held.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(_held(tmp_path)), "-c", "copy", str(video)],
                   check=True, capture_output=True)
    out, _, _ = export_clip(str(video), 6.0002, 8.0004, str(tmp_path / "clip.mkv"), encode=Encode())
    assert _frame_times(out) == pytest.approx([0, 1.96], abs=0.002)


@requires_ffmpeg
@pytest.mark.usefixtures("in_this_process")
@pytest.mark.parametrize("span", [(0.0, 0.98, 1.0), (0.5, 1.98, 2.0), (0.0, 7.96, 8.0)])
def test_a_clip_that_lacks_a_part_of_its_picture_is_refused(tmp_path, fast_video, monkeypatch, span):
    from moment_miner import export

    monkeypatch.setattr(export, "picture_span", lambda *_: span)
    for encode in (None, Encode()):
        with pytest.raises(RuntimeError, match=r"instead of from 0\.00 to 2\.00 s"):
            export_clip(str(fast_video), 1.0, 3.0, str(tmp_path / "clip.mp4"), encode=encode)
    assert not list(tmp_path.glob("*clip*"))


@requires_ffmpeg
def test_a_new_frame_rate_keeps_what_follows_a_held_frame(tmp_path):
    video = _held(tmp_path, "1")
    out, _, _ = export_clip(str(video), 6, 10.4, str(tmp_path / "clip.mp4"), encode=Encode(fps=25.0))
    assert _closest(_frames(out), _frames(video)) == [100] * 100 + list(range(101, 111))


@requires_ffmpeg
def test_a_re_encoded_clip_that_ends_while_a_frame_is_held_is_as_long_as_asked(tmp_path):
    video = _held(tmp_path, "1")
    out, _, _ = export_clip(str(video), 3.96, 4.5, str(tmp_path / "clip.mp4"), encode=Encode())
    assert probe(out)["duration"] == pytest.approx(0.54, abs=0.01)


@requires_ffmpeg
def test_two_joined_parts_can_start_in_one_held_frame(tmp_path):
    video = _held(tmp_path)
    smart_cut(str(video), [(5, 6), (7, 10.04)], str(tmp_path / "joined.mp4"))
    assert _frame_times(tmp_path / "joined.mp4") == pytest.approx([0, 0.96, 1, 4], abs=0.002)
    assert _closest(_frames(tmp_path / "joined.mp4"), _frames(video)) == [100, 100, 100, 101]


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
    for start in (4, 5.1):
        with pytest.raises(RuntimeError, match="smart cut failed: .*; try single clips with --re-encode$"):
            export_clip(str(tmp_path / "held.mov"), start, 7, str(tmp_path / "no.mov"))


@requires_unix
@requires_ffmpeg
def test_a_title_in_another_encoding_does_not_stop_a_cut(tmp_path):
    video = _made(tmp_path, "cafe.mp4", "-c:v", "libx264", "-g", "25", "-metadata", b"title=Caf\xe9")
    out, _, _ = export_clip(str(video), 1.2, 3.32, str(tmp_path / "clip.mp4"))
    assert _closest(_frames(out), _frames(video)) == list(range(30, 83))


@requires_ffmpeg
@pytest.mark.usefixtures("in_this_process")
def test_a_full_disk_is_not_answered_with_another_way_to_cut(tmp_path, fast_video, monkeypatch):
    def full(*_, **__):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("moment_miner.smartcut.cut_video.smart_cut", full)
    with pytest.raises(RuntimeError, match=r"smart cut failed: .*No space left on device$"):
        export_clip(str(fast_video), 1.0, 2.0, str(tmp_path / "clip.mp4"))


@requires_ffmpeg
def test_a_cut_that_smartcut_cannot_do_names_the_way_out(tmp_path):
    video = _made(tmp_path, "dnx.mov", "-frames:v", "50", "-c:v", "dnxhd",
                  "-profile:v", "dnxhr_sq", "-pix_fmt", "yuv422p")
    with pytest.raises(RuntimeError, match="; try single clips with --re-encode --codec h264, or prores"):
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
@pytest.mark.parametrize("options, end", [
    ([], 12),
    (["-f", "lavfi", "-i", "sine=duration=12.1"], 12),  # the sound ends later
    (["-r", "24000/1001", "-frames:v", "287"], 11.97)])  # 11.970292, rounded
def test_a_cut_to_the_end_keeps_a_frame_shown_at_the_very_end(tmp_path, options, end):
    """In AVI with B-frames the times of all frames are one frame late."""
    video = _made(tmp_path, "old.avi", *options, "-c:v", "mpeg4", "-bf", "2")
    source = _frames(video)
    for start in (0, 10.52):
        out, _, _ = export_clip(str(video), start, end, str(tmp_path / f"{start}.avi"),
                                encode=Encode(codec="h264"))
        shown = _closest(_frames(out), source)
        assert shown == list(range(shown[0], len(source)))
    out, _, _ = export_clip(str(video), 0, end, str(tmp_path / "clip.mp4"), encode=Encode(codec="h264"))
    assert probe(out)["video_duration"] == pytest.approx(len(source) / probe(str(video))["fps"], abs=0.002)
    out, _, _ = export_clip(str(video), end - 2, end, str(tmp_path / "faster.avi"),
                            encode=Encode(codec="h264", fps=50))
    assert len(_frames(out)) == 100


@requires_ffmpeg
@pytest.mark.parametrize("encode", [None, Encode()])
@pytest.mark.parametrize("start, end", [(1, 3), (1.05, 3.15)])
def test_a_clip_of_a_video_with_few_frames_a_second_is_as_long_as_asked(tmp_path, encode, start, end):
    video = _made(tmp_path, "slow.mp4", "-r", "5", "-c:v", "libx264", "-g", "25")
    out, _, _ = export_clip(str(video), start, end, str(tmp_path / "clip.mp4"), encode=encode)
    shown = _closest(_frames(out), _frames(video))
    assert shown == sorted(shown) and set(shown) == set(range(5, 5 + round((end - 1) * 5)))
    assert probe(out)["duration"] == pytest.approx(end - start, abs=0.02)


@requires_ffmpeg
@pytest.mark.parametrize("options", [
    ["-c:v", "libx264"], ["-c:v", "libx265"], ["-c:v", "libx264", "-x264-params", "open-gop=1"]])
def test_a_cut_from_the_start_of_a_trimmed_video_leaves_the_hidden_frames_out(tmp_path, options):
    camera = _made(tmp_path, "camera.mp4", "-f", "lavfi", "-i", "sine=duration=12",
                   *options, "-g", "25")
    video = tmp_path / "trimmed.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-ss", "1.72", "-i", str(camera), "-c", "copy",
                    str(video)], check=True, capture_output=True)
    out, _, _ = export_clip(str(video), 0, 2, str(tmp_path / "clip.mp4"))
    assert _closest(_frames(out), _frames(camera)) == list(range(43, 93))
    assert probe(out)["duration"] == pytest.approx(2, abs=0.05)


@requires_ffmpeg
def test_a_video_of_a_few_hundred_bits_a_second_is_cut(tmp_path):
    video = tmp_path / "slide.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=gray:size=320x240:rate=1:duration=60",
                    "-vf", "geq=lum='60+2*N':cb=128:cr=128", "-c:v", "libx264", "-g", "30", "-pix_fmt", "yuv420p",
                    str(video)], check=True)
    assert probe(str(video))["bit_rate"] < 1000
    out, _, _ = export_clip(str(video), 3, 40, str(tmp_path / "clip.mp4"))
    shown = _closest(_frames(out), _frames(video))
    # The last picture stands for a second and is stored twice for it.
    assert shown == [*range(3, 40), 39]
    encoded, _, _ = export_clip(str(video), 3, 40, str(tmp_path / "encoded.mp4"), encode=Encode())
    assert probe(out)["duration"] == pytest.approx(37, abs=0.01) == probe(encoded)["duration"]


@requires_ffmpeg
@pytest.mark.parametrize("start", [28, 29, 30, 31])
def test_a_video_trimmed_near_an_open_gop_is_cut_as_it_plays(tmp_path, start):
    """The second GOP starts with frame 29, which needs the one before."""
    camera = _made(tmp_path, "camera.mp4", "-c:v", "libx264", "-g", "30", "-bf", "3",
                   "-x264-params", "open-gop=1:b-adapt=0")
    video = tmp_path / "trimmed.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start / 25), "-i", str(camera), "-c", "copy",
                    str(video)], check=True, capture_output=True)
    out, _, _ = export_clip(str(video), 0, 2, str(tmp_path / "clip.mp4"))
    hidden = start == 29 and _edits(video.read_bytes())[1] == 1  # FFmpeg 9 writes it as below.
    assert _closest(_frames(out), _frames(video)) == list(range(49 if hidden else 50))
    if start == 29:
        _starts_with_the_hidden_frame(video)
        out, _, _ = export_clip(str(video), 0, 2, str(tmp_path / "other.mp4"))
        assert _closest(_frames(out), _frames(video)) == list(range(49))


@requires_ffmpeg
@requires_unix  # Windows takes no such bytes in a command.
def test_a_trimmed_video_with_an_odd_title_and_a_damaged_start_is_cut_behind_it(tmp_path):
    camera = _made(tmp_path, "camera.mp4", "-c:v", "libx264", "-g", "30", "-bf", "3",
                   "-x264-params", "open-gop=1:b-adapt=0")
    video = tmp_path / "trimmed.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-ss", "1.16", "-i", str(camera), "-c", "copy",
                    "-metadata", b"title=Caf\xe9", str(video)], check=True, capture_output=True)
    source = _frames(video)
    packet = json.loads(subprocess.run(
        [ffprobe_exe(), "-v", "error", "-select_streams", "v:0", "-show_entries",
         "packet=pos,size", "-read_intervals", "%+#3", "-of", "json", str(video)],
        capture_output=True, check=True).stdout)["packets"][2]
    data = bytearray(video.read_bytes())
    at, size = int(packet["pos"]), int(packet["size"])
    data[at:at + size] = b"\xff" * size
    video.write_bytes(data)
    out, _, _ = export_clip(str(video), 4, 6, str(tmp_path / "clip.mp4"))
    assert _closest(_frames(out), source) == list(range(100, 150))


def _edits(data):
    """Where the first list of what an MP4 shows of a track begins, and how many parts it has."""
    at = data.index(b"elst") + 8
    return at, struct.unpack_from(">I", data, at)[0]


def _starts_with_the_hidden_frame(video):
    """As FFmpeg 9 writes it: without a mark that the second packet is not shown."""
    data = bytearray(video.read_bytes())
    at, parts = _edits(data)
    if parts == 1:
        return
    _, wait, _, _, length, media = struct.unpack_from(">IIiIIi", data, at)
    struct.pack_into(">IIi", data, at, 1, wait + length, media - 512)
    video.write_bytes(data)


@requires_ffmpeg
@pytest.mark.parametrize("name, encoder, encode, lasts", [
    ("late.ts", "libx264", None, 2), ("late.ts", "mpeg2video", None, 1.5),
    ("late.mov", "prores_ks", None, 1.5),
    ("late.mp4", "libx264", Encode(), 2), ("late.mp4", "libx264", Encode(audio=False), 2)])
def test_a_picture_that_starts_after_the_sound_is_no_fault(tmp_path, name, encoder, encode, lasts):
    """smartcut cannot start with sound alone, so without H.264 or HEVC that is left out."""
    video = _made(tmp_path, name, "-f", "lavfi", "-i", "sine=duration=12", "-vf",
                  "setpts=PTS+0.5/TB", "-fps_mode", "vfr", "-c:v", encoder, "-g", "25")
    out, _, _ = export_clip(str(video), 0, 2, str(tmp_path / f"clip{video.suffix}"), encode=encode)
    assert _closest(_frames(out), _frames(video)) == list(range(len(_frames(out))))
    assert 36 <= len(_frames(out)) <= 38
    if encode is None:
        assert probe(out)["duration"] == pytest.approx(lasts, abs=0.06)


@requires_ffmpeg
def test_a_clip_in_which_few_frames_have_a_time_is_kept(tmp_path):
    video = _made(tmp_path, "dvd.mpg", "-c:v", "mpeg2video", "-g", "15", "-bf", "2", "-flags", "+cgop",
                  "-sc_threshold", "1000000000")
    out, _, _ = export_clip(str(video), 5, 7.88, str(tmp_path / "clip.mpg"))
    assert probe(out)["duration"] > 2.7


@requires_ffmpeg
@pytest.mark.parametrize("encode", [None, Encode(codec="h264")])
def test_a_file_that_does_not_say_how_long_it_is_ends_with_its_last_packet(tmp_path, encode):
    """Browsers record such WebM files."""
    video = _made(tmp_path, "tab.webm", "-frames:v", "100", "-c:v", "libvpx-vp9", "-b:v", "300k",
                  "-g", "25", "-live", "1")
    assert not probe(str(video))["duration"]
    out, _, _ = export_clip(str(video), 2, 20, str(tmp_path), encode=encode)
    assert _closest(_frames(out), _frames(video))[:50] == list(range(50, 100))
    assert len(_frames(out)) <= 51
    [(clip, *_)], _, failed = cut_project(_project(video, (2.0, 20.0)), tmp_path / "out", encode=encode)
    assert not failed and len(_frames(clip)) == len(_frames(out))
    with pytest.raises(RuntimeError, match="no picture between"):
        export_clip(str(video), 900, 901, str(tmp_path), encode=encode)


@requires_ffmpeg
def test_a_stream_without_any_times_is_refused_with_the_reason(tmp_path):
    video = _made(tmp_path, "raw.h264", "-c:v", "libx264")
    with pytest.raises(ClickException, match="cannot be read .it does not say when"):
        cut_project(_project(video, (0.0, 2.0)), tmp_path / "out")


@requires_ffmpeg
@pytest.mark.usefixtures("in_this_process")
def test_a_video_trimmed_in_a_held_frame_is_copied_from_the_keyframe_after_it(tmp_path, monkeypatch):
    from moment_miner.smartcut.cut_video import VideoCutter

    held, video = _held(tmp_path, options=("-force_key_frames", "10")), tmp_path / "trimmed.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-ss", "6", "-i", str(held), "-c", "copy", str(video)],
                   check=True, capture_output=True)
    monkeypatch.setattr(VideoCutter, "recode_segment", None)
    out, _, _ = export_clip(str(video), 0, 1, str(tmp_path / "clip.mp4"))
    assert _closest(_frames(out), _frames(held)) == list(range(101, 126))


@requires_ffmpeg
def test_a_damaged_file_that_the_default_cut_cannot_read_is_named(tmp_path):
    video = _made(tmp_path, "a.ts", "-c:v", "mpeg2video", "-q:v", "4")
    data = bytearray(video.read_bytes())
    at, long = int(len(data) * .4), int(len(data) * .16)
    data[at:at + long] = bytes(long)
    video.write_bytes(data)
    with pytest.raises(RuntimeError, match="a place in it is damaged; try single clips with"):
        export_clip(str(video), 1.0, 3.0, str(tmp_path / "clip.ts"))
    export_clip(str(video), 1.0, 3.0, str(tmp_path / "clip.ts"), encode=Encode(codec="h264"))


@requires_ffmpeg
def test_a_file_that_is_gone_is_not_called_damaged(tmp_path):
    with pytest.raises(RuntimeError, match="No such file or directory") as gone:
        smart_cut(str(tmp_path / "gone.ts"), [(1.0, 3.0)], str(tmp_path / "clip.ts"))
    assert "damaged" not in str(gone.value)


@requires_ffmpeg
@pytest.mark.parametrize("codec", [
    ["libx264", "-preset", "veryfast", "-g", "25"],
    ["libx265", "-preset", "ultrafast", "-x265-params", "log-level=error:keyint=25:min-keyint=25"]])
@pytest.mark.parametrize("clock", ["0", "95438"])
def test_no_smart_copies_a_ts_from_the_keyframe_before_the_start(tmp_path, codec, clock):
    """Also when its clock starts again from 0 during the video, as after 26.5 hours."""
    video = _made(tmp_path, "a.ts", "-c:v", *codec, "-bf", "4", "-output_ts_offset", clock)
    for start, keyframe in ((1.5, 1), (3.7, 3)):
        clip, _, _ = export_clip(str(video), start, 5.0, str(tmp_path / f"{start}.ts"), smart=False)
        frames = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time",
             "-of", "csv=p=0", clip], check=True, capture_output=True, text=True).stdout.split()
        # Up to four more, which are stored ahead of the last one that is asked for.
        assert 0 <= len(frames) - (5 - keyframe) * 25 <= 4


@requires_ffmpeg
@pytest.mark.parametrize("name, options", [
    ("xvid.avi", ["-c:v", "mpeg4", "-bf", "2"]), ("h264.avi", ["-c:v", "libx264", "-bf", "2"]),
    ("old.wmv", ["-c:v", "wmv2"]), ("h264.wmv", ["-c:v", "libx264", "-bf", "2"]),
    ("late.wmv", ["-c:v", "wmv2", "-output_ts_offset", "1.954"])])
def test_no_smart_copies_from_the_keyframe_before_the_start_in_old_files(tmp_path, name, options):
    """An AVI does not say when a frame is shown, and the index of a WMV leads too far back."""
    video = _made(tmp_path, name, *options, "-q:v", "3", "-g", "50")
    for start, keyframes in ((0, [0]), (1.2, [0]), (4.5, [99, 100])):  # Xvid has one a frame earlier
        clip, _, _ = export_clip(str(video), start, 7, str(tmp_path / f"{start}{video.suffix}"), smart=False)
        shown = _closest(_frames(clip), _frames(video))
        assert shown[0] in keyframes and 170 <= shown[-1] <= 180


@requires_ffmpeg
@pytest.mark.parametrize("name", ["camera.mov", "camera.mp4", "camera.mkv"])
def test_no_smart_moves_the_timecode_on_and_keeps_the_date(tmp_path, name):
    """Else a MOV counts the clip's times from the packet that holds the video's own timecode."""
    video = _made(tmp_path, name, "-c:v", "libx264", "-bf", "0", "-g", "50", "-timecode", "10:20:30:00",
                  "-metadata", "creation_time=2019-08-03T15:00:00Z")
    clip = probe(export_clip(str(video), 8.3, 9.8, str(tmp_path / f"clip{video.suffix}"), smart=False)[0])
    assert clip["timecode"] == "10:20:38:00" and clip["shot_at"].startswith("2019-08-03T15:00")
    assert clip["video_start"] < 0.1 and clip["duration"] == pytest.approx(1.8, abs=0.05)


@requires_ffmpeg
def test_a_recording_that_starts_between_keyframes_can_be_cut(tmp_path):
    video = _made(tmp_path, "whole.ts", "-f", "lavfi", "-i", "sine=duration=12", "-c:v", "libx264", "-g", "25")
    whole = video.read_bytes()
    # The tables of the stream, then its packets of 188 bytes from 0.7 s on.
    rest = whole[len(whole) * 7 // 120 // 188 * 188:]
    recording = tmp_path / "recording.ts"
    recording.write_bytes(whole[:3 * 188] + rest)
    out, _, _ = export_clip(str(recording), 3, 5, str(tmp_path / "clip.ts"))
    shown = _closest(_frames(out), _frames(video))
    assert len(shown) == 50 and shown == list(range(shown[0], shown[0] + 50))
    # From its start, where there is only sound until the first keyframe.
    for encode in (None, Encode()):
        out, _, _ = export_clip(str(recording), 0, 2, str(tmp_path / f"{bool(encode)}.ts"), encode=encode)
        assert probe(out)["duration"] == pytest.approx(2, abs=0.05)
        assert 0.1 < _frame_times(out)[0] < 1
    export_clip(str(recording), 0, 2, str(tmp_path / "silent.ts"), encode=Encode(audio=False))


@requires_ffmpeg
def test_h264_in_avi_is_refused_with_the_way_that_works(tmp_path):
    video = _made(tmp_path, "old.avi", "-c:v", "libx264", "-bf", "3")
    with pytest.raises(RuntimeError, match="AVI does not say .* try single clips with --re-encode"):
        export_clip(str(video), 2, 4, str(tmp_path / "clip.avi"))
    out, _, _ = export_clip(str(video), 2, 4, str(tmp_path / "clip.avi"), encode=Encode())
    shown = _closest(_frames(out), _frames(video))
    assert shown == list(range(shown[0], shown[0] + 50))
    assert not probe(out)["b_frames"]  # which would be shown late
    sound = _made(tmp_path, "sound.avi", "-f", "lavfi", "-i", "sine=duration=13", "-c:v", "libx264")
    out, _, _ = export_clip(str(sound), 10, 13, str(tmp_path / "end.avi"), encode=Encode())
    assert len(_frames(out)) >= 50


@requires_ffmpeg
@pytest.mark.parametrize("name, options, start", [
    ("xvid.avi", ["-c:v", "libxvid", "-bf", "2"], 1.0),  # came out in another order
    ("divx.mp4", ["-c:v", "mpeg4", "-bf", "2"], 0.5)])
def test_mpeg4_with_b_frames_is_refused_with_the_way_that_works(tmp_path, name, options, start):
    video = _made(tmp_path, name, *options, "-g", "25")
    clip = str(tmp_path / f"clip{video.suffix}")
    with pytest.raises(RuntimeError, match="DivX and Xvid .* --re-encode --codec h264"):
        export_clip(str(video), start, start + 1.5, clip)
    out, _, _ = export_clip(str(video), start, start + 1.5, clip, encode=Encode(codec="h264"))
    shown = _closest(_frames(out), _frames(video))
    assert shown == list(range(shown[0], shown[0] + len(shown)))


@requires_ffmpeg
@pytest.mark.usefixtures("in_this_process")
def test_a_clip_of_a_file_that_starts_clean_is_not_decoded_again(tmp_path, monkeypatch):
    def decoded(_):
        raise AssertionError

    monkeypatch.setattr("moment_miner.export._frames", decoded)
    video = _made(tmp_path, "camera.mp4", "-c:v", "libx264", "-preset", "ultrafast", "-g", "30", "-bf", "3")
    out, _, _ = export_clip(str(video), 0, 4.48, str(tmp_path / "clip.mp4"))
    assert len(_frames(out)) == 112


@requires_ffmpeg
@pytest.mark.parametrize("name, options, filled", [
    ("a.mp4", ["-movflags", "+faststart"], False), ("a.mp4", ["-movflags", "+faststart"], True),
    ("a.mkv", [], False)])
def test_a_part_that_an_interrupted_copy_lacks_is_refused(tmp_path, name, options, filled):
    video = _made(tmp_path, name, "-c:v", "libx264", "-preset", "ultrafast", "-bf", "3", "-g", "25", *options)
    whole = video.read_bytes()
    assert not may_lack_its_end(str(video))
    there = len(whole) * 55 // 100
    video.write_bytes(whole[:there] + bytes(len(whole) - there if filled else 0))
    for i, how in enumerate(({}, {"encode": Encode()}, {"smart": False})):
        export_clip(str(video), 1.4, 2.6, str(tmp_path / f"{i}{name}"), **how)
        for start, end in ((4.4, 8.0), (6.8, 7.0), (10.4, 11.6)):
            with pytest.raises(RuntimeError, match="the end of the video's file is missing"):
                export_clip(str(video), start, end, str(tmp_path / f"lacks{name}"), **how)
    with pytest.raises(ClickException, match="the end of the video's file is missing"):
        join_project(_project(video, (1.4, 2.6), (10.4, 11.6)), tmp_path / "out")
    assert not (tmp_path / f"lacks{name}").exists() and list((tmp_path / "out").iterdir()) == []


@requires_ffmpeg
@pytest.mark.parametrize("name, options, says_its_length", [
    ("a.mkv", ["-c:v", "libx264", "-preset", "ultrafast"], True),
    ("a.webm", ["-c:v", "libvpx", "-deadline", "realtime", "-cpu-used", "8", "-live", "1"], False)])
def test_a_part_that_an_interrupted_copy_has_is_cut(tmp_path, name, options, says_its_length):
    """Also while a picture is held, here from 3 to 6 s."""
    video = _made(tmp_path, name, *options, "-g", "25",
                  "-vf", "select='not(between(t,3.02,6))'", "-fps_mode", "vfr")
    assert bool(probe(str(video))["video_duration"]) is says_its_length
    video.write_bytes(video.read_bytes()[:-9000] + bytes(9000))
    assert may_lack_its_end(str(video))
    for start, end in ((1.4, 2.6), (2.4, 4.6), (6.4, 7.6)):
        export_clip(str(video), start, end, str(tmp_path / f"{start}{name}"), smart=False)


def test_a_long_header_does_not_make_a_whole_mkv_look_incomplete(tmp_path):
    header = b"\x1aE\xdf\xa3" + bytes([0x40, 80]) + b"h" * 80
    for body, lacks in ((b"b" * 200, False), (b"b" * 199, True)):
        (tmp_path / "a.mkv").write_bytes(header + b"\x18S\x80g" + bytes([0x40, 200]) + body)
        assert may_lack_its_end(str(tmp_path / "a.mkv")) is lacks
