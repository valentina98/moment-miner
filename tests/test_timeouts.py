import os
import shutil
import subprocess
import sys
import time
import types

import pytest

from moment_miner import ffbin, frames, probe

from .conftest import requires_ffmpeg, requires_unix


def _fake(tmp_path, name, real):
    """A stand-in binary that never returns for a file named hang.mp4."""
    exe = tmp_path / name
    exe.write_text(
        "#!/bin/sh\n"
        'case "$*" in */hang.mp4*) exec sleep 60;; esac\n'
        f'exec {real} "$@"\n')
    exe.chmod(0o755)
    return str(exe)


@requires_unix
def test_run_kills_a_call_that_never_returns(monkeypatch):
    monkeypatch.setattr(ffbin, "TIMEOUT_S", 0.5)
    t = time.monotonic()
    with pytest.raises(ffbin.FFmpegTimeout, match="sleep gave no result"):
        ffbin.run(["sleep", "60"])
    assert time.monotonic() - t < 5


def test_a_call_that_decodes_a_long_part_gets_longer(monkeypatch):
    monkeypatch.setattr(ffbin, "TIMEOUT_S", 0.5)
    limits = []
    monkeypatch.setattr(ffbin.subprocess, "run", lambda cmd, timeout, **_: limits.append(timeout) or
                        types.SimpleNamespace(stdout="0\n"))
    monkeypatch.setattr(probe, "ffprobe_exe", lambda: "ffprobe")
    monkeypatch.setattr(probe, "known", lambda path: {"container": "mov,mp4"})
    assert not probe.interlaced("long.mov", 10, 100) and not probe.interlaced("day.mov", 0, 90000)
    assert limits == [0.5 + 90 * ffbin.DECODE_RATE, ffbin.DECODE_LIMIT_S]


@requires_unix
def test_a_stalled_stream_raises_instead_of_ending_quietly(tmp_path, monkeypatch):
    monkeypatch.setattr(ffbin, "TIMEOUT_S", 0.5)
    fake = _fake(tmp_path, "ffmpeg", "false")
    monkeypatch.setattr(frames, "ffmpeg_exe", lambda: fake)
    with pytest.raises(ffbin.FFmpegTimeout, match="no frame"):
        list(frames._stream_frames(str(tmp_path / "hang.mp4"), 1.0, 16, 16))


@requires_ffmpeg
def test_a_slow_consumer_is_not_a_stall(synthetic_video, monkeypatch):
    # ffmpeg can take most of a second to its first frame on a busy machine.
    monkeypatch.setattr(ffbin, "TIMEOUT_S", 2.0)
    got = 0
    for _ in frames._stream_frames(str(synthetic_video), 1.0, 32, 32):
        got += 1
        if got <= 2:
            time.sleep(2.5)
    assert got >= 9


@requires_unix
@requires_ffmpeg
def test_a_hanging_file_is_marked_failed_and_the_run_completes(
        tmp_path, synthetic_video, monkeypatch):
    from moment_miner.embeddings.mock import MockBackend
    from moment_miner.indexer import index_pending
    from moment_miner.manifest import Manifest
    from moment_miner.store import SegmentStore

    shutil.copy(synthetic_video, synthetic_video.parent / "hang.mp4")
    # The healthy file has to finish within it too, on a busy machine as well.
    monkeypatch.setattr(ffbin, "TIMEOUT_S", 5.0)
    fake_probe = _fake(tmp_path, "ffprobe", shutil.which("ffprobe"))
    fake_mpeg = _fake(tmp_path, "ffmpeg", shutil.which("ffmpeg"))
    monkeypatch.setattr(probe, "ffprobe_exe", lambda: fake_probe)
    monkeypatch.setattr(frames, "ffmpeg_exe", lambda: fake_mpeg)
    manifest = Manifest(tmp_path / "data" / "manifest.db")
    manifest.scan(synthetic_video.parent)

    t = time.monotonic()
    counts = index_pending(manifest, SegmentStore(tmp_path / "data", "mock"),
                           MockBackend(), use_asr=False, log=lambda *a: None)

    # The fake sleeps 60 s; without the timeout the run waits it out.
    assert time.monotonic() - t < 30

    assert counts["indexed"] == 1 and counts["errors"] == 1
    [failed] = manifest.errors()
    assert failed["path"].endswith("hang.mp4")
    assert "FFmpegTimeout" in failed["error"]


def _hangs(*a, **k):
    raise ffbin.FFmpegTimeout("ffmpeg gave no result in 300 s")


def test_a_timeout_on_an_off_grid_span_fails_the_file(monkeypatch):
    monkeypatch.setattr(frames, "extract_frames", _hangs)
    # Shorter than the window, so the span is decoded on its own, not streamed.
    with pytest.raises(ffbin.FFmpegTimeout):
        list(frames.extract_windows("tail.mp4", [(0.0, 3.0)], n=4, win=8.0))


def test_a_calibration_timeout_drops_the_estimate_not_the_run(monkeypatch, capsys):
    from moment_miner import calibrate, cli

    monkeypatch.setattr(calibrate, "load_speed", lambda *a: None)
    monkeypatch.setattr(calibrate, "calibrate", _hangs)
    backend = type("Backend", (), {"name": "mock"})()
    assert cli._estimate(None, "data", backend, [{"path": "hang.mp4"}], 4.0, 2.0,
                         False) == (None, None, {})
    assert "estimate: unavailable" in capsys.readouterr().out


@requires_unix
def test_a_call_still_writing_is_not_killed(tmp_path, monkeypatch):
    monkeypatch.setattr(ffbin, "TIMEOUT_S", 0.5)
    out = tmp_path / "out.bin"
    result = ffbin.run_while_growing(
        ["sh", "-c", f"for i in 1 2 3 4 5 6 7 8 9 10; do echo x >> {out}; sleep 0.2; done"],
        out, text=True)
    assert result.returncode == 0
    assert out.read_text().count("x") == 10


@requires_unix
def test_a_call_that_stops_writing_is_killed(tmp_path, monkeypatch):
    monkeypatch.setattr(ffbin, "TIMEOUT_S", 0.5)
    out = tmp_path / "out.bin"
    t = time.monotonic()
    with pytest.raises(ffbin.FFmpegTimeout, match="wrote nothing"):
        ffbin.run_while_growing(["sh", "-c", f"echo x > {out}; exec sleep 60"], out)
    assert time.monotonic() - t < 5


@requires_unix
def test_a_stopped_mm_leaves_no_ffmpeg_working(tmp_path):
    pid, out = tmp_path / "pid", tmp_path / "out.bin"
    script = tmp_path / "ffmpeg"
    # The wait: a stop while Python is still starting the process never reaches `run_while_growing`.
    script.write_text(f"#!/bin/sh\nsleep 1; echo $$ > {pid}.part; mv {pid}.part {pid}\nexec sleep 60\n")
    script.chmod(0o755)
    mm = subprocess.Popen([sys.executable, "-c", (
        "import signal\nfrom moment_miner import ffbin\n"
        "signal.signal(signal.SIGTERM, signal.default_int_handler)\n"
        f"ffbin.run_while_growing([{str(script)!r}], {str(out)!r})")], stderr=subprocess.DEVNULL)
    try:
        end = time.monotonic() + 30
        while not pid.exists() and time.monotonic() < end:
            time.sleep(0.05)
        mm.terminate()
        mm.wait(timeout=30)
        # On a busy computer a killed process takes a moment to be gone.
        end = time.monotonic() + 30
        with pytest.raises(ProcessLookupError):
            while time.monotonic() < end:
                os.kill(int(pid.read_text()), 0)
                time.sleep(0.05)
    finally:
        mm.kill()


@requires_ffmpeg
@pytest.mark.parametrize("encode", [False, True])
@requires_unix
def test_a_clip_that_runs_out_of_memory_says_so_and_leaves_nothing(
        tmp_path, synthetic_video, monkeypatch, encode):
    from moment_miner import export

    fake = tmp_path / "ffmpeg"
    fake.write_text('#!/bin/sh\nfor a; do last=$a; done\nprintf partial > "$last"\nkill -9 $$\n')
    fake.chmod(0o755)
    monkeypatch.setattr(export, "ffmpeg_exe", lambda: str(fake))
    clips = tmp_path / "clips"
    clips.mkdir()
    with pytest.raises(ffbin.FFmpegKilled, match="memory runs out"):
        export.export_clip(str(synthetic_video), 1.0, 3.0, str(clips / "clip.mp4"), smart=False,
                           encode=export.Encode() if encode else None)
    assert not list(clips.iterdir())


@requires_unix
def test_a_killed_look_for_a_picture_does_not_say_that_there_is_none(tmp_path, monkeypatch):
    from moment_miner import probe

    fake = tmp_path / "ffprobe"
    fake.write_text("#!/bin/sh\nkill -9 $$\n")
    fake.chmod(0o755)
    monkeypatch.setattr(probe, "ffprobe_exe", lambda: str(fake))
    with pytest.raises(ffbin.FFmpegKilled, match="ffprobe was killed"):
        probe.has_picture("clip.mp4")


@requires_unix
@requires_ffmpeg
def test_a_killed_stream_copy_leaves_no_partial_clip(tmp_path, synthetic_video, monkeypatch):
    from moment_miner import export

    fake = tmp_path / "ffmpeg"
    fake.write_text('#!/bin/sh\nfor a; do last=$a; done\nprintf partial > "$last"\nexec sleep 60\n')
    fake.chmod(0o755)
    monkeypatch.setattr(ffbin, "TIMEOUT_S", 0.5)
    monkeypatch.setattr(export, "ffmpeg_exe", lambda: str(fake))
    out = tmp_path / "clip.mp4"
    with pytest.raises(ffbin.FFmpegTimeout):
        export.export_clip(str(synthetic_video), 1.0, 3.0, str(out), smart=False)
    assert not out.exists()


def test_the_estimate_hands_a_file_it_cannot_probe_to_the_index_pass(
        tmp_path, monkeypatch, capsys):
    from moment_miner import calibrate, cli
    from moment_miner.manifest import Manifest

    archive = tmp_path / "archive"
    archive.mkdir()
    for name in ("ok.mp4", "hang.mp4"):
        (archive / name).write_bytes(name.encode() * 1000)
    manifest = Manifest(tmp_path / "data" / "manifest.db")
    manifest.scan(archive)

    def probe(path):
        if path.endswith("hang.mp4"):
            raise ffbin.FFmpegTimeout("ffprobe gave no result in 300 s")
        return {"duration": 8.0}

    monkeypatch.setattr(calibrate, "load_speed", lambda *a: {"s_per_segment": 1.0})
    monkeypatch.setattr(calibrate, "probe", probe)
    backend = type("Backend", (), {"name": "mock"})()
    eta, _, failed = cli._estimate(manifest, "data", backend, manifest.pending(), 4.0, 2.0, False)
    assert eta is not None
    assert list(failed) == [str(archive / "hang.mp4")]
    assert "FFmpegTimeout" in failed[str(archive / "hang.mp4")]
    assert "could not be probed, skipped this run" in capsys.readouterr().out


@requires_ffmpeg
def test_a_file_the_estimate_failed_is_not_probed_again_and_the_next_run_retries_it(
        tmp_path, synthetic_video, monkeypatch):
    from moment_miner import indexer
    from moment_miner.embeddings.mock import MockBackend
    from moment_miner.manifest import Manifest
    from moment_miner.store import SegmentStore

    shutil.copy(synthetic_video, synthetic_video.parent / "hang.mp4")
    manifest = Manifest(tmp_path / "data" / "manifest.db")
    manifest.scan(synthetic_video.parent)
    [hang] = [r["path"] for r in manifest.pending() if r["path"].endswith("hang.mp4")]
    store = SegmentStore(tmp_path / "data", "mock")
    probed = []
    real_probe = indexer.probe
    monkeypatch.setattr(indexer, "probe", lambda p: probed.append(p) or real_probe(p))

    counts = indexer.index_pending(
        manifest, store, MockBackend(), use_asr=False,
        failed={hang: "FFmpegTimeout: ffprobe gave no result in 300 s"}, log=lambda *a: None)
    assert counts["indexed"] == 1 and counts["errors"] == 1
    assert hang not in probed
    assert [r["path"] for r in manifest.errors()] == [hang]

    again = indexer.index_pending(manifest, store, MockBackend(), use_asr=False,
                                  log=lambda *a: None)
    assert again["indexed"] == 1 and manifest.errors() == []
