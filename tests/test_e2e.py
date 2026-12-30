import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from moment_miner import ffbin, frames, indexer
from moment_miner.embeddings.mock import MockBackend
from moment_miner.frames import extract_frames, extract_windows
from moment_miner.export import export_clip
from moment_miner.ffbin import FFmpegTimeout
from moment_miner.indexer import index_pending, index_settings, windows
from moment_miner.manifest import Manifest
from moment_miner.probe import last_frame_end, probe
from moment_miner.search import search
from moment_miner.store import SegmentStore

from .conftest import requires_ffmpeg, requires_unix, with_unreadable_sound


def test_windows_step_forward_and_the_last_one_ends_at_the_video_end():
    """Starts are multiples of the stride; whatever is left over is covered by
    a final full-length segment ending exactly at the video's end."""
    assert list(windows(10.0, win=8.0, stride=4.0)) == [(0.0, 8.0), (2.0, 10.0)]
    assert list(windows(19.64, win=8.0, stride=4.0))[-1] == (11.64, 19.64)


def test_no_segment_is_a_fragment():
    """An unguarded forward walk emitted a segment wherever any video remained,
    so a 4.04 s clip produced a 40 ms second segment -- a full index row, a
    duplicate of the tail before it, and something a caption pass pays for."""
    for duration in (4.04, 8.5, 9.92, 11.92, 19.64, 47.0):
        spans = [t1 - t0 for t0, t1 in windows(duration, win=8.0, stride=4.0)]
        assert min(spans) >= min(8.0, duration) - 1e-9, duration


def test_a_clip_shorter_than_one_window_is_a_single_segment():
    assert list(windows(4.04, win=8.0, stride=4.0)) == [(0.0, 4.04)]


def test_a_small_tail_stretches_the_last_segment_instead_of_adding_one():
    """Adding a segment for a sub-stride tail duplicates the one before it;
    that made 4.9% of all segments redundant across footage/."""
    assert list(windows(8.5, win=8.0, stride=4.0)) == [(0.0, 8.5)]
    assert list(windows(9.92, win=8.0, stride=4.0)) == [(0.0, 9.92)]
    # A tail worth its own segment still gets one.
    assert list(windows(10.0, win=8.0, stride=4.0)) == [(0.0, 8.0), (2.0, 10.0)]


def test_the_stretched_segment_keeps_the_video_end():
    """The stretched segment keeps the video's end rather than start + win, so
    the final fraction of a second stays inside a segment."""
    assert list(windows(8.072, win=8.0, stride=4.0))[-1][1] == pytest.approx(8.072)


def test_every_second_of_video_is_covered():
    for duration in (4.04, 8.5, 10.0, 19.64, 47.0):
        w = list(windows(duration, win=8.0, stride=4.0))
        assert w[0][0] == 0.0 and w[-1][1] == pytest.approx(duration)
        for (_, prev_end), (next_start, _) in zip(w, w[1:]):
            assert next_start <= prev_end, duration


@requires_ffmpeg
def test_progress_counts_every_window_the_estimate_counted(tmp_path, synthetic_video):
    from moment_miner.calibrate import estimate

    be = MockBackend()
    manifest = Manifest(tmp_path / "mm.db")
    manifest.scan(synthetic_video.parent)
    planned = estimate(manifest.pending(), {"s_per_segment": 1.0}, 8.0, 4.0)[0]
    done = []
    result = index_pending(manifest, SegmentStore(tmp_path / "data", be.name), be,
                           use_asr=False, log=lambda *_: None, progress=done.append)
    assert sum(done) == planned == result["segments"]


@requires_ffmpeg
def test_index_and_export(tmp_path, synthetic_video):
    be = MockBackend()
    manifest = Manifest(tmp_path / "mm.db")
    store = SegmentStore(tmp_path / "data", be.name)
    manifest.scan(synthetic_video.parent)

    result = index_pending(manifest, store, be, use_asr=False, log=lambda *_: None)
    assert result == {"indexed": 1, "errors": 0, "segments": result["segments"],
                      "too_long": 0, "partly_unreadable": 0, "not_found": 0, "speech_failed": 0}
    assert result["segments"] >= 2
    assert store.count() == result["segments"]

    info = probe(str(synthetic_video))
    assert 9.5 < info["duration"] < 10.5

    hits = store.search(be.embed_text(["anything"])[0], "anything", k=3)
    assert all(0 <= h["t0"] < h["t1"] <= 10.5 for h in hits)

    out = tmp_path / "clip.mp4"
    _, a0, a1 = export_clip(str(synthetic_video), 2.5, 6.5, str(out), smart=False)
    assert out.stat().st_size > 1024
    # GOP is 30 frames @ 15fps → keyframes at 0/2/4s; start 2.5s must snap to 2.0
    assert abs(a0 - 2.0) < 0.1 and a1 == 6.5
    assert abs(probe(str(out))["duration"] - (a1 - a0)) < 1.0

    # Re-scan: nothing new, nothing pending.
    assert manifest.scan(synthetic_video.parent)["unchanged"] == 1
    assert manifest.pending() == []


def _video(path, seconds, *args, sound=None):
    """A test video, its index at the front so that a cut-off copy still opens."""
    audio = ["-f", "lavfi", "-i", f"sine=duration={sound}", "-c:a", "aac"] if sound else []
    path.parent.mkdir(exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "lavfi", "-i", f"testsrc=duration={seconds}:size=320x240:rate=15", *audio,
         "-c:v", "libx264", "-preset", "ultrafast", "-g", "30",
         "-movflags", "+faststart", *args, str(path)],
        check=True, capture_output=True,
    )
    return path


def _last_packet(path):
    """The last video packet the file really holds."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
         "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout
    return max(float(line.strip(",")) for line in out.split())


def _index(tmp_path, folder):
    be = MockBackend()
    manifest = Manifest(tmp_path / "mm.db")
    manifest.scan(folder)
    store = SegmentStore(tmp_path / "data", be.name)
    return manifest, store, index_pending(manifest, store, be, use_asr=False, log=lambda *_: None)


@requires_ffmpeg
@pytest.mark.parametrize("name, seconds, kept, segments", [
    ("long.mp4", 20, 0.7, 2),
    ("long.mkv", 20, 0.7, 2),
    # The break is inside the last window, or the only one: every window still
    # gives some frames.
    ("last.mp4", 13, 0.9, 2),
    ("short.mp4", 6, 0.5, 1),
])
def test_a_file_cut_off_part_way_is_indexed_up_to_the_break(tmp_path, name, seconds, kept, segments):
    video = _video(tmp_path / "archive" / name, seconds)
    data = video.read_bytes()
    video.write_bytes(data[:int(len(data) * kept)])

    manifest, store, result = _index(tmp_path, video.parent)
    assert result == {"indexed": 1, "errors": 0, "segments": segments, "too_long": 0,
                      "partly_unreadable": 1, "not_found": 0, "speech_failed": 0}
    assert store.count() == segments
    [row] = manifest.partly_unreadable()
    assert row["path"] == str(video) and row["duration"] == pytest.approx(seconds, abs=0.1)
    assert row["unreadable_from"] == pytest.approx(_last_packet(video), abs=0.2)

    assert manifest.scan(video.parent)["unchanged"] == 1
    assert manifest.pending(index_settings("mock")) == []


def _three_videos_and(tmp_path, monkeypatch, happens, during="b.mp4"):
    """Index three videos; `happens(folder)` is called while `during` is read."""
    for name in ("a.mp4", "b.mp4", "c.mp4"):
        _video(tmp_path / "archive" / name, 20, "-metadata", f"title={name}")
    real = indexer.extract_windows

    def windows_of(path, *args, **kwargs):
        for i, window in enumerate(real(path, *args, **kwargs)):
            if path.endswith(during) and i == 1:
                happens(tmp_path / "archive")
            yield window

    monkeypatch.setattr(indexer, "extract_windows", windows_of)
    return _index(tmp_path, tmp_path / "archive")


@requires_ffmpeg
def test_a_model_gets_the_picture_size_it_asks_for(tmp_path, synthetic_video):
    class Larger(MockBackend):
        name, frame_size = "larger", (640, 360)

        def embed_segment(self, frames):
            shapes.append(frames.shape)
            return super().embed_segment(frames)

    shapes, manifest = [], Manifest(tmp_path / "mm.db")
    manifest.scan(synthetic_video.parent)
    index_pending(manifest, SegmentStore(tmp_path / "data", "larger"), Larger(), use_asr=False,
                  log=lambda *_: None)
    assert shapes == [(8, 360, 640, 3)] * 2
    assert manifest.pending(index_settings("larger", frame_size=(640, 360))) == []
    # Another size is another index.
    assert len(manifest.pending(index_settings("larger"))) == 1


@requires_unix
@requires_ffmpeg
def test_a_drive_that_drops_out_stops_the_run_and_leaves_the_rest_to_do(tmp_path, monkeypatch):
    manifest, store, result = _three_videos_and(
        tmp_path, monkeypatch, lambda folder: folder.rename(tmp_path / "unplugged"))
    assert (result["indexed"], result["errors"], result["not_found"]) == (1, 0, 2)
    assert manifest.errors() == [] and manifest.partly_unreadable() == []

    monkeypatch.undo()
    (tmp_path / "unplugged").rename(tmp_path / "archive")
    result = index_pending(manifest, store, MockBackend(), use_asr=False, log=lambda *_: None)
    assert (result["indexed"], result["not_found"]) == (2, 0)


@requires_ffmpeg
@pytest.mark.parametrize("name", ["b.mp4", "c.mp4"])  # c is the last one
def test_a_video_deleted_while_it_is_read_does_not_stop_the_run(tmp_path, monkeypatch, name):
    manifest, _, result = _three_videos_and(
        tmp_path, monkeypatch, lambda folder: (folder / name).unlink(), during=name)
    assert (result["indexed"], result["errors"], result["not_found"]) == (2, 1, 0)


@requires_ffmpeg
def test_a_video_written_while_it_is_read_is_not_done(tmp_path, monkeypatch):
    manifest, _, result = _three_videos_and(
        tmp_path, monkeypatch, lambda folder: (folder / "b.mp4").open("ab").write(b"more"))
    assert (result["indexed"], result["errors"]) == (2, 1)
    assert "changed while it was read" in manifest.errors()[0]["error"]


@requires_ffmpeg
def test_a_video_that_does_not_say_how_long_it_is_is_not_done(tmp_path):
    video = _video(tmp_path / "whole.mp4", 20)
    (tmp_path / "archive").mkdir()
    # A pipe cannot be gone back in, so the length is never written.
    (tmp_path / "archive" / "a.mkv").write_bytes(subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-c", "copy", "-f", "matroska", "-"],
        check=True, capture_output=True).stdout)
    manifest, _, result = _index(tmp_path, tmp_path / "archive")
    assert (result["indexed"], result["errors"]) == (0, 1)
    assert "does not say how long it is" in manifest.errors()[0]["error"]


@requires_ffmpeg
def test_a_video_whose_speech_cannot_be_read_is_indexed_by_its_picture(tmp_path, monkeypatch):
    import moment_miner.asr

    def transcribe(*_, **__):
        raise RuntimeError("unknown sound format")

    monkeypatch.setattr(moment_miner.asr, "transcribe", transcribe)
    _video(tmp_path / "archive" / "a.mp4", 20, sound=20)
    manifest, store = Manifest(tmp_path / "mm.db"), SegmentStore(tmp_path / "data", "mock")
    manifest.scan(tmp_path / "archive")
    result = index_pending(manifest, store, MockBackend(), log=lambda *_: None)
    assert (result["indexed"], result["errors"], result["speech_failed"]) == (1, 0, 1)
    [video] = manifest.not_transcribed()
    assert "unknown sound format" in video["error"]

    # Speech stored by an earlier run does not hide that this one failed.
    manifest.add_transcript(video["id"], [(0.0, 5.0, "watch this")])
    manifest.reset(tmp_path / "archive", "mock")
    index_pending(manifest, store, MockBackend(), log=lambda *_: None)
    assert len(manifest.not_transcribed()) == 1


@requires_ffmpeg
def test_a_first_sound_track_without_a_decoder_never_reaches_whisper(tmp_path, monkeypatch, fast_video):
    """faster-whisper would end the whole process there."""
    import moment_miner.asr

    heard = []
    monkeypatch.setattr(moment_miner.asr, "transcribe", lambda path, **_: heard.append(path) or [])
    (tmp_path / "archive").mkdir()
    for track in (0, 1):
        with_unreadable_sound(fast_video, track).rename(tmp_path / "archive" / f"{track}.mp4")
    manifest, store = Manifest(tmp_path / "mm.db"), SegmentStore(tmp_path / "data", "mock")
    manifest.scan(tmp_path / "archive")
    result = index_pending(manifest, store, MockBackend(), log=lambda *_: None)
    assert (result["indexed"], result["speech_failed"]) == (2, 1)
    assert heard == [str(tmp_path / "archive" / "1.mp4")]
    assert "cannot read" in manifest.not_transcribed()[0]["error"]


@requires_ffmpeg
def test_the_time_of_a_video_is_counted_without_its_speech(tmp_path, monkeypatch):
    import moment_miner.asr

    clock = [0.0]

    def transcribe(*args, **kwargs):
        clock[0] += 100
        return []

    def embed(frames):
        clock[0] += 5
        return MockBackend().embed_segment(frames)

    monkeypatch.setattr(moment_miner.asr, "transcribe", transcribe)
    monkeypatch.setattr(indexer, "time", SimpleNamespace(time=lambda: clock[0], monotonic=lambda: clock[0]))
    backend = MockBackend()
    monkeypatch.setattr(backend, "embed_segment", embed)
    _video(tmp_path / "archive" / "a.mp4", 10, sound=10)
    manifest, store = Manifest(tmp_path / "mm.db"), SegmentStore(tmp_path / "data", "mock")
    manifest.scan(tmp_path / "archive")
    timed = []
    index_pending(manifest, store, backend, timed=lambda *video: timed.append(video),
                  log=lambda *_: None)
    assert timed == [(2, 10.0)]


def test_a_drive_gone_during_the_estimate_leaves_every_video_to_do(tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    for name in ("a.mp4", "b.mp4"):
        (archive / name).write_bytes(name.encode() * 100)
    manifest = Manifest(tmp_path / "mm.db")
    manifest.scan(archive)
    archive.rename(tmp_path / "unplugged")
    result = index_pending(manifest, SegmentStore(tmp_path / "data", "mock"), MockBackend(),
                           failed=dict.fromkeys(manifest.paths(), "no such file"),
                           log=lambda *_: None)
    assert (result["errors"], result["not_found"]) == (0, 2) and manifest.errors() == []


@requires_ffmpeg
def test_a_video_that_is_not_done_leaves_its_captions_alone(tmp_path, monkeypatch):
    filled = []
    monkeypatch.setattr(indexer, "_fill_captions", lambda *args: filled.append(Path(args[2][0]["path"]).name))
    real = indexer.index_pending
    monkeypatch.setitem(globals(), "index_pending",
                        lambda *args, **kwargs: real(*args, captions=object(), **kwargs))
    _three_videos_and(tmp_path, monkeypatch,
                      lambda folder: (folder / "b.mp4").open("ab").write(b"more"))
    assert filled == ["a.mp4", "c.mp4"]


@requires_unix
@requires_ffmpeg
@pytest.mark.parametrize("seconds", [20, 6])  # one pass over the file, one seek
def test_a_killed_ffmpeg_does_not_pass_for_the_end_of_the_file(tmp_path, monkeypatch, seconds):
    killed = tmp_path / "ffmpeg"
    killed.write_text("#!/bin/sh\nkill -9 $$\n")
    killed.chmod(0o755)
    _video(tmp_path / "archive" / "a.mp4", seconds)
    monkeypatch.setattr(frames, "ffmpeg_exe", lambda: str(killed))
    manifest, _, result = _index(tmp_path, tmp_path / "archive")
    assert (result["indexed"], result["errors"]) == (0, 1)
    assert "memory runs out" in manifest.errors()[0]["error"]


def test_a_killed_ffprobe_does_not_pass_for_a_break(monkeypatch):
    monkeypatch.setattr(ffbin, "run", lambda cmd, **_: subprocess.CompletedProcess(cmd, -9, "", ""))
    monkeypatch.setattr("moment_miner.probe.past_damage", lambda _: [])
    with pytest.raises(ffbin.FFmpegKilled):
        last_frame_end("a.mp4", 0.0, 6.0)


@requires_ffmpeg
def test_a_file_whose_end_is_zeros_is_partly_unreadable(tmp_path):
    """An interrupted copy can have its full size, and the MP4 index then names
    packets that hold nothing."""
    video = _video(tmp_path / "archive" / "a.mp4", 14)
    data = video.read_bytes()
    kept = int(len(data) * 0.7)
    video.write_bytes(data[:kept] + bytes(len(data) - kept))
    manifest, _, result = _index(tmp_path, video.parent)
    assert result["indexed"] == 1 and result["partly_unreadable"] == 1
    assert 8.5 < manifest.partly_unreadable()[0]["unreadable_from"] < 11.5


@requires_ffmpeg
@pytest.mark.parametrize("name", ["a.mp4", "a.mkv", "a.flv"])
def test_sound_that_outlasts_the_picture_is_no_break(tmp_path, name):
    video = _video(tmp_path / "archive" / name, 10, sound=14)
    manifest, _, result = _index(tmp_path, video.parent)
    assert result["indexed"] == 1 and result["partly_unreadable"] == 0
    assert manifest.partly_unreadable() == []


@requires_ffmpeg
@pytest.mark.parametrize("name, seconds, sound, spans", [
    ("a.mp4", 9, 12, [(0, 8), (4, 12)]),
    ("a.mkv", 9, 12, [(0, 8), (4, 12)]),
    ("a.ts", 9, 12, [(0, 8), (4, 12)]),
    ("a.mp4", 10, 40, [(0, 8), (4, 12), (8, 16)]),
    ("a.mp4", 8.3, 16, [(0, 8), (4, 12)]),
    ("a.mp4", 9, 24, [(0, 8), (4, 12), (8, 16)]),
    # As from a camera: the last window ends with the file.
    ("a.mp4", 13, 13.3, [(0, 8), (4, 13.3)]),
])
def test_the_picture_is_indexed_to_its_end_when_sound_goes_on(tmp_path, name, seconds, sound, spans):
    video = _video(tmp_path / "archive" / name, seconds, sound=sound)
    said = []
    be, manifest = MockBackend(), Manifest(tmp_path / "mm.db")
    manifest.scan(video.parent)
    store = SegmentStore(tmp_path / "data", be.name)
    index_pending(manifest, store, be, use_asr=False, log=said.append)
    got = sorted((s["t0"], s["t1"]) for s in store.segments())
    assert got == [pytest.approx(span, abs=0.15) for span in spans]
    assert "unreadable" not in "".join(said)


@requires_ffmpeg
@pytest.mark.parametrize("name", ["a.mp4", "a.mkv", "a.ts"])
def test_a_picture_that_starts_after_the_sound_is_indexed_to_its_end(tmp_path, name):
    # With a single keyframe, which a seek in a TS file can miss.
    whole = _video(tmp_path / "whole.mp4", 9, "-g", "250", sound=22)
    late = tmp_path / "archive" / name
    late.parent.mkdir()
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(whole), "-itsoffset", "3", "-i", str(whole),
         "-map", "1:v", "-map", "0:a", "-c", "copy", str(late)], check=True, capture_output=True)
    _, store, result = _index(tmp_path, late.parent)
    assert result["partly_unreadable"] == 0
    assert sorted(s["t0"] for s in store.segments()) == [0, 4, 8]


@requires_ffmpeg
def test_a_ts_file_with_one_keyframe_is_whole(tmp_path):
    """From behind the last keyframe nothing decodes, which looks like a break."""
    video = _video(tmp_path / "archive" / "a.ts", 14, "-g", "600", sound=30)
    _, store, result = _index(tmp_path, video.parent)
    assert result["partly_unreadable"] == 0
    assert sorted(s["t0"] for s in store.segments()) == [0, 4, 8, 12]


@requires_ffmpeg
def test_a_ts_file_whose_only_keyframe_is_decoded_before_its_start_is_whole(tmp_path):
    """The start is when the first frame is shown. With B-frames it is decoded earlier, and
    a seek in a TS file goes by that time."""
    video = _video(tmp_path / "archive" / "a.ts", 9, "-g", "600", "-bf", "2", sound=24)
    _, store, result = _index(tmp_path, video.parent)
    assert result["partly_unreadable"] == 0
    assert sorted(s["t0"] for s in store.segments()) == [0, 4, 8]


@requires_ffmpeg
def test_a_break_shortly_before_the_end_of_the_picture_is_no_end(tmp_path):
    video = _video(tmp_path / "archive" / "a.mp4", 10, sound=40)
    packets = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time,pos",
         "-of", "csv=p=0", str(video)], capture_output=True, text=True, check=True).stdout
    at = min(int(pos) for t, pos in (line.split(",")[:2] for line in packets.split()) if float(t) > 8.6)
    video.write_bytes(video.read_bytes()[:at])
    _, store, result = _index(tmp_path, video.parent)
    assert result["partly_unreadable"] == 1
    assert [(s["t0"], s["t1"]) for s in store.segments()] == [(0, 8)]


@requires_ffmpeg
def test_a_video_whose_sound_goes_on_is_judged_to_its_end(tmp_path):
    from moment_miner.captions import MockCaptionBackend
    from moment_miner.marks import MarkStore
    from moment_miner.shorten import shorten

    video = _video(tmp_path / "archive" / "a.mp4", 9, sound=12)
    manifest, store, _ = _index(tmp_path, video.parent)
    marked = indexer.mark_indexed(manifest, store, MockCaptionBackend(), video.parent,
                                  data_dir=tmp_path / "data", log=lambda *_: None)
    assert marked["errors"] == 0
    result = shorten(manifest, MarkStore(tmp_path / "data"), video.parent, tmp_path,
                     log=lambda *_: None)
    assert result["not_judged"] == 0 and result["whole"] == 1


@requires_ffmpeg
def test_a_window_in_which_the_picture_ends_has_the_frames_a_seek_gives(tmp_path):
    video = str(_video(tmp_path / "a.mp4", 9, sound=20))
    got = {span: f for *span, f in extract_windows(video, [(0.0, 8.0), (4.0, 12.0), (12.0, 20.0)])
           for span in [tuple(span)]}
    assert len(got[4.0, 12.0]) == 5 and got[12.0, 20.0] is None
    assert np.array_equal(got[4.0, 12.0], extract_frames(video, 4.0, 12.0))


@requires_ffmpeg
@pytest.mark.parametrize("fault", [FFmpegTimeout("no result"), ValueError("half an answer"), None])
def test_a_break_that_cannot_be_located_keeps_the_segments(tmp_path, monkeypatch, fault):
    import moment_miner.indexer as idx

    def no_answer(*_):
        if fault:
            raise fault

    monkeypatch.setattr(idx, "last_frame_end", no_answer)
    video = _video(tmp_path / "archive" / "a.mp4", 20)
    data = video.read_bytes()
    video.write_bytes(data[:int(len(data) * 0.7)])
    manifest, store, result = _index(tmp_path, video.parent)
    assert result["errors"] == 0 and store.count() == 2
    assert manifest.partly_unreadable()[0]["unreadable_from"] == 12.0


def test_a_window_that_lost_a_frame_does_not_hide_a_later_break(monkeypatch):
    import moment_miner.indexer as idx

    monkeypatch.setattr(idx, "last_frame_end", lambda path, start, end, offset: min(end, 60.0))
    info = {"video_duration": 100.0, "start_time": 0.0, "video_start": 0.0, "container": "mp4"}
    full = [(0.0, 8.0), (5.0, 13.0), (50.0, 58.0)]
    assert idx._unreadable_from("a.mp4", info, full, [(2.5, 10.5)]) is None
    assert idx._unreadable_from("a.mp4", info, full, [(55.0, 63.0), (2.5, 10.5)]) == 60.0
    # A picture of 55 s that starts at second 10.
    late = {**info, "video_duration": 55.0, "video_start": 10.0}
    assert idx._unreadable_from("a.mp4", late, full, [(58.0, 66.0)]) == 60.0


@requires_ffmpeg
def test_a_file_with_missing_segments_but_no_known_break_is_not_a_whole_one(tmp_path):
    """FLV does not say how long the picture is, so no break can be told."""
    video = _video(tmp_path / "archive" / "a.flv", 20)
    data = video.read_bytes()
    kept = int(len(data) * 0.6)
    video.write_bytes(data[:kept] + bytes(len(data) - kept))
    manifest, _, result = _index(tmp_path, video.parent)
    assert result["indexed"] == 1 and manifest.partly_unreadable() == []
    os.utime(video, (1, 1))
    assert manifest.scan(video.parent)["changed"] == 1


@requires_ffmpeg
def test_a_replaced_file_loses_its_break(tmp_path):
    video = _video(tmp_path / "archive" / "a.mp4", 12)
    whole = video.read_bytes()
    video.write_bytes(whole[:int(len(whole) * 0.8)])
    manifest, _, result = _index(tmp_path, video.parent)
    assert result["partly_unreadable"] == 1
    video.write_bytes(whole)
    manifest, _, result = _index(tmp_path, video.parent)
    assert result["indexed"] == 1 and result["partly_unreadable"] == 0
    assert manifest.partly_unreadable() == []


@requires_ffmpeg
def test_each_segment_row_carries_its_motion_value(tmp_path, synthetic_video):
    """`--static` and `--moving` filter on this column inside the search query."""
    be = MockBackend()
    manifest = Manifest(tmp_path / "mm.db")
    store = SegmentStore(tmp_path / "data", be.name)
    manifest.scan(synthetic_video.parent)
    index_pending(manifest, store, be, use_asr=False, log=lambda *_: None)
    rows = store.table.search().limit(100).to_list()
    assert rows and all(0.0 <= r["motion"] <= 1.0 for r in rows)


@requires_ffmpeg
def test_wholly_unreadable_video_is_an_error(tmp_path, synthetic_video, monkeypatch):
    """Skipping bad windows must not turn an unreadable file into a silent
    success with zero segments."""
    import moment_miner.indexer as idx

    def always_fails(path, spans, n, win):
        return ((t0, t1, None) for t0, t1 in spans)

    monkeypatch.setattr(idx, "extract_windows", always_fails)

    be = MockBackend()
    manifest = Manifest(tmp_path / "mm.db")
    store = SegmentStore(tmp_path / "data", be.name)
    manifest.scan(synthetic_video.parent)

    result = index_pending(manifest, store, be, use_asr=False, log=lambda *_: None)
    assert result["indexed"] == 0 and result["errors"] == 1 and result["segments"] == 0


@requires_ffmpeg
def test_one_decode_pass_returns_the_same_pixels_as_per_span_seeks(tmp_path):
    """The whole point of decoding once is that nothing else changes.

    A span served from the sequential pass and the same span seeked to
    directly must agree byte for byte, or the speedup is a silent re-index
    and a silent eval movement. 11.5 s is chosen to exercise both routes:
    (0, 8) sits on the pass's own frame grid, (3.5, 11.5) does not and keeps
    its seek. Measured 2026-09-09 on real footage, an off-grid span differed
    in all 8 frames at a mean absolute difference of 23.9 per channel, so
    this is a real failure mode and not a theoretical one.
    """
    out = tmp_path / "v.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
         "-i", "testsrc=duration=11.5:size=320x240:rate=15",
         "-c:v", "libx264", "-preset", "ultrafast", "-g", "30", str(out)],
        check=True, capture_output=True,
    )
    spans = list(windows(11.5, win=8.0, stride=4.0))
    assert spans == [(0.0, 8.0), (3.5, 11.5)], "fixture no longer covers both routes"

    got = {(t0, t1): f for t0, t1, f in extract_windows(str(out), spans, n=8, win=8.0)}
    assert set(got) == set(spans)
    for t0, t1 in spans:
        want = extract_frames(str(out), t0, t1, n=8)
        assert got[(t0, t1)] is not None
        assert np.array_equal(got[(t0, t1)], want), f"span {t0}-{t1} changed"


def _video_with_b_frames(path, b_frames, rate=50):
    """Three seconds; between two frames that others need lie `b_frames` that none needs."""
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=duration=3:size=320x180:rate={rate}",
         "-c:v", "libx264", "-preset", "ultrafast", "-bf", str(b_frames),
         "-x264-params", "b-adapt=0:b-pyramid=none:scenecut=0", str(path)],
        check=True, capture_output=True)
    return str(path)


@requires_ffmpeg
def test_a_large_video_is_read_without_the_frames_no_other_needs(tmp_path, monkeypatch):
    """The pictures are at most a fifth of a second from where they were."""
    video = _video_with_b_frames(tmp_path / "v.mp4", 2)
    assert frames._needed_only(video, 1.0) == [], "a small one is decoded quickly"
    frames._longest_hole.cache_clear()
    monkeypatch.setattr(frames, "MANY_PIXELS", 0)
    assert frames._needed_only(video, 1.0) == ["-skip_frame", "noref"]
    assert frames._needed_only(video, 0.1) == []

    def read():
        [(_, _, windowed)] = extract_windows(video, [(0.0, 3.0)], n=3, win=3.0)
        return [windowed, extract_frames(video, 0.5, 2.5, n=2),
                np.stack(frames.extract_stills(video, [0.5, 1.5, 2.5], 456))]

    quick = read()
    monkeypatch.setattr(frames, "_needed_only", lambda path, every: [])
    for got, want in zip(quick, read()):
        assert got.shape == want.shape and len(got) >= 2
        assert np.abs(got.astype(int) - want).mean() < 3


@requires_ffmpeg
@pytest.mark.parametrize("b_frames, rate", [
    (0, 50),   # Every frame is needed.
    (11, 50),  # Without them the picture would stand still for 0.24 s.
    (2, 2),    # A slide show: each frame is on screen for long.
])
def test_every_frame_is_read_where_leaving_some_out_saves_nothing_or_costs_too_much(
        tmp_path, monkeypatch, b_frames, rate):
    monkeypatch.setattr(frames, "MANY_PIXELS", 0)
    assert frames._needed_only(_video_with_b_frames(tmp_path / "v.mp4", b_frames, rate), 1.0) == []


def test_a_failed_look_at_the_first_frames_leaves_the_video_readable(monkeypatch):
    for error in (FFmpegTimeout("hung"), RuntimeError("ffprobe not found")):
        frames._longest_hole.cache_clear()

        def fails(*args, **kwargs):
            raise error

        monkeypatch.setattr(ffbin, "run", fails)
        assert frames._needed_only("v.mp4", 1.0) == []


@pytest.mark.parametrize("b_frames, needed, skips", [
    (1, 20, True),
    (1, 21, False),  # Under a third of the 30 frames falls away.
    (0, 20, False),  # An unneeded frame that is no B-frame can be the last one.
])
def test_frames_are_left_out_where_enough_b_frames_are_unneeded(monkeypatch, b_frames, needed, skips):
    stream = {"width": 3840, "height": 2160, "avg_frame_rate": "50/1", "has_b_frames": b_frames}
    seen = [{"best_effort_timestamp_time": f"{i * 0.03:.2f}"} for i in range(needed)]
    monkeypatch.setattr(ffbin, "run", lambda cmd, **_: subprocess.CompletedProcess(
        cmd, 0, json.dumps({"streams": [stream], "frames": seen})))
    frames._longest_hole.cache_clear()
    assert bool(frames._needed_only("v.mp4", 1.0)) == skips


@requires_ffmpeg
def test_one_decode_pass_spawns_one_ffmpeg_for_the_aligned_spans(tmp_path, monkeypatch):
    """The saving is process count: 420 seeks become one pass plus the tail.
    Counting them is the only way this stays true under later edits."""
    import moment_miner.frames as fr

    out = tmp_path / "v.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
         "-i", "testsrc=duration=23.5:size=320x240:rate=15",
         "-c:v", "libx264", "-preset", "ultrafast", "-g", "30", str(out)],
        check=True, capture_output=True,
    )
    spans = list(windows(23.5, win=8.0, stride=4.0))
    assert len(spans) == 5

    seeks = 0
    real = fr.extract_frames

    def counted(*a, **k):
        nonlocal seeks
        seeks += 1
        return real(*a, **k)

    monkeypatch.setattr(fr, "extract_frames", counted)
    list(fr.extract_windows(str(out), spans, n=8, win=8.0))
    assert seeks == 1, f"{len(spans)} spans should cost 1 seek, not {seeks}"


@pytest.fixture
def indexable(tmp_path, monkeypatch):
    """One video the indexer can process without ffmpeg.

    Only `probe` and frame extraction are faked; the manifest, the store and
    the settings bookkeeping under test are the real ones.
    """
    import moment_miner.indexer as idx

    monkeypatch.setattr(idx, "probe", lambda p: {
        "duration": 10.0, "video_duration": 0.0, "has_audio": True, "container": "mov,mp4"})
    monkeypatch.setattr(
        idx, "extract_windows",
        lambda path, spans, n, win, **_: (
            # Each frame another one, because a picture that stands is looked up in the file.
            (t0, t1, np.stack([np.full((8, 8, 3), int(t0) + i, dtype=np.uint8) for i in range(n)]))
            for t0, t1 in spans
        ),
    )
    archive = tmp_path / "archive"
    archive.mkdir()
    video = archive / "a.mp4"
    video.write_bytes(b"x" * 4096)
    manifest = Manifest(tmp_path / "mm.db")
    manifest.scan(archive)
    be = MockBackend()
    return manifest, SegmentStore(tmp_path / "data", be.name), be, str(video)


def test_a_geometry_change_reindexes_without_the_reindex_flag(indexable):
    """The failure this exists to stop: `windows()` changes, every segment id
    shifts, and the volume keeps answering from rows no current run would
    produce. It happened twice in three days and a person caught it both times.
    """
    manifest, store, be, _ = indexable

    first = index_pending(manifest, store, be, use_asr=False, log=lambda *_: None)
    assert first["indexed"] == 1 and first["segments"] == 2

    again = index_pending(manifest, store, be, use_asr=False, log=lambda *_: None)
    assert again["indexed"] == 0 and store.count() == 2

    changed = index_pending(manifest, store, be, use_asr=False,
                            win=4.0, stride=3.0, log=lambda *_: None)
    assert changed["indexed"] == 1 and changed["segments"] == 3
    # 3, not 4: the old geometry's segment at 2.0 s is one the new one never
    # produces, so it survives the upsert and only delete_path clears it.
    assert store.count() == 3


def test_the_settings_recorded_are_the_ones_the_run_was_asked_for(indexable):
    manifest, store, be, video = indexable
    index_pending(manifest, store, be, use_asr=False, win=4.0, stride=2.0,
                  log=lambda *_: None)
    row = manifest.recorded_settings(video, be.name)
    assert row["win"] == 4.0 and row["stride"] == 2.0
    assert row["backend"] == be.name and row["frames_per_window"] == 8
    assert (row["frame_w"], row["frame_h"]) == (456, 256)


def test_an_index_with_no_recorded_settings_still_searches(indexable):
    """It keeps answering queries; the next `mm index` rebuilds it."""
    manifest, store, be, video = indexable
    index_pending(manifest, store, be, use_asr=False, log=lambda *_: None)
    with manifest.conn:
        manifest.conn.execute("DELETE FROM model_settings")

    assert [h["path"] for h in search("anything", be, store, k=3)] == [video]
    assert [r["path"] for r in manifest.pending(index_settings(be.name))] == [video]


def test_a_video_whose_segments_could_not_be_stored_is_indexed_again(indexable, monkeypatch):
    """Also when another model indexes it in between."""
    manifest, store, be, video = indexable
    index_pending(manifest, store, be, use_asr=False, log=lambda *_: None)
    manifest.reset(Path(video).parent, be.name)

    def full(rows):
        raise OSError("No space left on device")

    monkeypatch.setattr(store, "add", full)
    assert index_pending(manifest, store, be, use_asr=False, log=lambda *_: None)["errors"] == 1
    assert store.count() == 0
    manifest.mark_done(video, 10.0, index_settings("other"))
    assert [r["path"] for r in manifest.pending(index_settings(be.name))] == [video]


def test_a_skipped_video_takes_the_speech_and_the_captions_another_run_stored(indexable, tmp_path):
    from moment_miner.captions import CaptionCache
    from moment_miner.indexer import refresh_segments

    manifest, store, be, video = indexable
    index_pending(manifest, store, be, use_asr=False, log=lambda *_: None)
    manifest.add_transcript(manifest.video(video)["id"], [(0.0, 9.0, "watch this")])

    def refresh(cache):
        return refresh_segments(manifest, store, cache, Path(video).parent)

    assert refresh(None) == 2 and refresh(None) == 0
    assert [s["text"] for s in store.segments()] == ["watch this"] * 2

    captions = CaptionCache(tmp_path / "data")
    for s in store.segments():
        captions.put(s["id"], s["t0"], s["t1"], {"action": "kong vault"}, "mock")
    assert refresh(captions) == 2
    assert [s["text"] for s in store.segments()] == ["watch this kong vault"] * 2
    assert refresh(captions) == 0
    # Speech transcribed again, as with a larger --asr-model.
    manifest.add_transcript(manifest.video(video)["id"], [(0.0, 1.5, "watch that")])
    assert refresh(captions) == 2
    assert [s["text"] for s in sorted(store.segments(), key=lambda s: s["t0"])] == [
        "watch that kong vault", "kong vault"]
    # A deleted captions.db takes nothing out of the index.
    assert refresh(None) == 0
    # The file changes and another model indexes it: these segments show the old one.
    with manifest.conn:
        manifest.conn.execute("UPDATE videos SET id = 'new'")
    manifest.add_transcript("new", [(0.0, 9.0, "new words")])
    assert refresh(captions) == 0


def test_speech_transcribed_again_replaces_the_old_in_a_segment_without_caption(indexable, tmp_path):
    from moment_miner.indexer import refresh_segments

    manifest, store, be, video = indexable
    vid = manifest.pending()[0]["id"]
    manifest.add_transcript(vid, [(0.0, 9.0, "wash this")])
    index_pending(manifest, store, be, use_asr=False, log=lambda *_: None)
    manifest.add_transcript(vid, [(0.0, 9.0, "watch this")])
    assert refresh_segments(manifest, store, None, Path(video).parent) == 2
    assert [s["text"] for s in store.segments()] == ["watch this"] * 2


def test_a_reindex_without_captioning_keeps_the_stored_captions(indexable, tmp_path):
    """Re-embedding a captioned video without a caption pass wrote transcript-only
    text over every caption, emptying the full-text half of search."""
    from moment_miner.captions import CaptionCache

    manifest, store, be, _ = indexable
    captions = CaptionCache(tmp_path / "data")
    index_pending(manifest, store, be, use_asr=False, captions=captions,
                  log=lambda *_: None)
    axes = {"action": "kong vault", "who": "one person", "scene": "park", "light": "sunny",
            "things": "rail", "move": ""}
    for s in store.segments():
        captions.put(s["id"], s["t0"], s["t1"], axes, "mock")
    manifest.reset(tmp_path / "archive", "mock")
    index_pending(manifest, store, be, use_asr=False, captions=captions,
                  log=lambda *_: None)
    assert {s["text"] for s in store.segments()} == {"kong vault, one person, park, sunny, rail"}


@requires_ffmpeg
def test_a_stop_during_a_merge_leaves_the_video_done(tmp_path, synthetic_video, monkeypatch):
    def stopped(table):
        raise KeyboardInterrupt

    be = MockBackend()
    manifest = Manifest(tmp_path / "mm.db")
    manifest.scan(synthetic_video.parent)
    store = SegmentStore(tmp_path / "data", be.name)
    monkeypatch.setattr("moment_miner.store._compact", stopped)
    with pytest.raises(KeyboardInterrupt):
        index_pending(manifest, store, be, use_asr=False, log=lambda *_: None)
    assert store.count() == 2
    assert not manifest.pending(index_settings(be.name))
