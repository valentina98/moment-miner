import errno
import os
import shutil
from pathlib import Path

import pytest

from moment_miner import manifest
from moment_miner.manifest import Manifest, fingerprint

from .conftest import requires_unix


def _fake_video(path, content=b"x" * 4096):
    path.write_bytes(content)
    return path


SETTINGS = {"win": 8.0, "stride": 4.0, "frames_per_window": 8,
            "frame_w": 456, "frame_h": 256, "backend": "mock"}


def _indexed(tmp_path, settings=SETTINGS):
    """One video, scanned and marked done under `settings`."""
    archive = tmp_path / "archive"
    archive.mkdir(parents=True)
    _fake_video(archive / "a.mp4")
    m = Manifest(tmp_path / "mm.db")
    m.scan(archive)
    path = m.pending()[0]["path"]
    m.mark_done(path, 10.0, settings)
    return m, path


def test_scan_new_unchanged_changed(tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    _fake_video(archive / "a.mp4")
    (archive / "sub").mkdir()
    _fake_video(archive / "sub" / "b.mov")
    (archive / "notes.txt").write_text("not a video")

    m = Manifest(tmp_path / "mm.db")
    nothing = {"changed": 0, "missing": [], "skipped": [], "excluded": [], "hidden": [], "unreadable": {}}
    assert m.scan(archive) == {**nothing, "new": 2, "unchanged": 0, "added": m.paths()}
    assert m.scan(archive) == {**nothing, "new": 0, "unchanged": 2, "added": []}

    _fake_video(archive / "a.mp4", b"y" * 8192)
    os.utime(archive / "a.mp4", (1, 1))
    counts = m.scan(archive)
    assert counts["changed"] == 1 and counts["unchanged"] == 1
    assert len(m.pending()) == 2


def test_fingerprint_stable_and_content_sensitive(tmp_path):
    f = tmp_path / "v.mp4"
    _fake_video(f, b"a" * (3 << 20))
    fp1 = fingerprint(str(f))
    assert fingerprint(str(f)) == fp1
    _fake_video(f, b"a" * ((3 << 20) - 1) + b"b")
    assert fingerprint(str(f)) != fp1
    _fake_video(f, b"a" * (3 << 19))
    fp2 = fingerprint(str(f))
    _fake_video(f, b"a" * ((3 << 19) - 1) + b"b")
    assert fingerprint(str(f)) != fp2


def _cannot_be_read(path):
    raise OSError(errno.EIO, "Input/output error")


def test_a_video_is_known_by_all_its_earlier_files_in_whatever_order_they_were_seen(tmp_path):
    copy, video = tmp_path / "a.mp4", tmp_path / "z.mp4"
    manifest = Manifest(tmp_path / "manifest.db")
    video.write_bytes(b"first")
    manifest.scan(tmp_path)
    manifest.add_cut(str(video))
    copy.write_bytes(b"with a title")
    manifest.scan(tmp_path)
    copy.write_bytes(b"with another title")
    video.write_bytes(b"with a title")
    manifest.scan(tmp_path)
    assert all(manifest.was_worked_on(fingerprint(str(f))) for f in (copy, video))


def test_a_copied_folder_that_is_new_with_its_original_keeps_its_clips_out(tmp_path):
    lone, original = tmp_path / "a", tmp_path / "b"
    lone.mkdir()
    original.mkdir()
    (original / "video.mp4").write_bytes(b"a video")
    manifest = Manifest(tmp_path / "manifest.db")
    for name in ("one.mp4", "two.mp4"):
        (original / name).write_bytes(name.encode())
        manifest.add_own(original / name)
        manifest.add_export(original / name)
    shutil.copytree(original, tmp_path / "c")
    shutil.copy(original / "one.mp4", lone)
    manifest.scan(tmp_path)
    assert [Path(p).relative_to(tmp_path).as_posix() for p in manifest.paths()] == [
        "a/one.mp4", "b/video.mp4", "c/video.mp4"]


def test_scan_skips_clips_the_tool_exported(tmp_path, monkeypatch):
    archive = tmp_path / "archive"
    archive.mkdir()
    _fake_video(archive / "real.mp4")
    _fake_video(archive / "01_real-00.00.01.000-00.00.03.000.mp4")
    m = Manifest(tmp_path / "mm.db")
    clip = archive / "01_real-00.00.01.000-00.00.03.000.mp4"
    m.add_own(clip)
    m.add_export(clip)
    counts = m.scan(archive)
    assert counts["new"] == 1 and counts["added"] == m.paths() == [str((archive / "real.mp4").resolve())]
    # The clip is deleted, and a recording gets its name.
    _fake_video(clip, b"another")
    assert m.scan(archive)["added"] == [str(clip.resolve())]
    # It cannot be read for once, which is no reason to forget it.
    os.utime(clip, (1, 1))
    monkeypatch.setattr("moment_miner.manifest.fingerprint", _cannot_be_read)
    counts = m.scan(archive)
    assert counts["missing"] == [] and str(clip.resolve()) in counts["unreadable"]


# The patterns the README gives for LosslessCut's exports.
LLC_PATTERNS = ["*-??.??.??.*-??.??.??.*", "*-merged-[0-9]*"]


def test_scan_leaves_out_hidden_and_deleted_videos(tmp_path):
    """Windows spells its folder differently from drive to drive."""
    for folder in ("$RECYCLE.BIN/S-1-5-21", "$Recycle.Bin", "System Volume Information", "Holiday",
                   ".Trashes/501"):
        (tmp_path / "drive" / folder).mkdir(parents=True, exist_ok=True)
        _fake_video(tmp_path / "drive" / folder / "$RAB12.mp4")
        _fake_video(tmp_path / "drive" / folder / "._$RAB12.mp4")
    m = Manifest(tmp_path / "mm.db")
    assert m.scan(tmp_path / "drive")["new"] == 1
    assert m.paths() == [str(tmp_path / "drive" / "Holiday" / "$RAB12.mp4")]


def test_scan_skips_matching_videos_and_lists_them(tmp_path):
    archive = tmp_path / "archive"
    (archive / "edited").mkdir(parents=True)
    (archive / "day2" / "edited").mkdir(parents=True)
    for name in ("a.mp4", "b.mp4", "edited/a.mp4", "day2/c.mp4", "day2/edited/c.mp4"):
        _fake_video(archive / name)
    counts = Manifest(tmp_path / "mm.db").scan(archive, ["edited/", "b.mp4"])
    assert counts["new"] == 2
    assert [Path(p).relative_to(archive.resolve()).as_posix() for p in counts["skipped"]] == [
        "b.mp4", "day2/edited/c.mp4", "edited/a.mp4"]


def test_the_readme_patterns_skip_losslesscut_exports_and_nothing_else(tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    exports = ["2M4A8050-00.00.23.993-00.00.28.358-seg01.MP4",
               "2M4A8050-00.01.08.609-00.01.10.946.MP4",
               "2M4A8050-00.00.10.61-00.00.18.92-kong vault.MP4",
               "2M4A8050-merged-1760000000000.MP4",
               "2M4A8050-cut-merged-1760000000000.MP4"]
    others = ["2M4A8050.MP4", "GX010123-2.MP4", "GX010123-final.MP4", "trip-2024-05-01.mp4"]
    for name in exports + others:
        _fake_video(archive / name)
    counts = Manifest(tmp_path / "mm.db").scan(archive, LLC_PATTERNS)
    assert counts["new"] == len(others)
    assert sorted(Path(p).name for p in counts["skipped"]) == sorted(exports)


def test_an_indexed_video_that_matches_later_is_excluded_not_missing(tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    _fake_video(archive / "a.mp4")
    _fake_video(archive / "b.mp4", b"y" * 4096)
    m = Manifest(tmp_path / "mm.db")
    assert m.scan(archive)["new"] == 2
    counts = m.scan(archive, ["b.mp4"])
    assert counts["missing"] == []
    assert counts["excluded"] == [str((archive / "b.mp4").resolve())]


@requires_unix
def test_scan_knows_an_export_written_through_another_mount(tmp_path, monkeypatch):
    videos, out = tmp_path / "videos", tmp_path / "out"
    (videos / "day1").mkdir(parents=True)
    _fake_video(videos / "day1" / "real.mp4")
    _fake_video(videos / "day1" / "clip.mp4")
    monkeypatch.setenv("MM_HOST_PATHS", f"{videos}=/host/f;{out}=/host/f/day1")
    m = Manifest(tmp_path / "mm.db")
    m.add_own(videos / "day1" / "clip.mp4")
    m.add_export(out / "clip.mp4")
    assert m.scan(videos)["added"] == [str(videos / "day1" / "real.mp4")]


def test_reset_marks_pending(tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    _fake_video(archive / "a.mp4")
    m = Manifest(tmp_path / "mm.db")
    m.scan(archive)
    row = m.pending()[0]
    m.mark_done(row["path"], 10.0, SETTINGS)
    assert m.pending() == []
    m.reset(archive, "mock")
    assert len(m.pending()) == 1


def test_transcript_window(tmp_path):
    m = Manifest(tmp_path / "mm.db")
    m.add_transcript("vid1", [(0.0, 2.0, "hello"), (5.0, 7.0, "kong vault"), (9.0, 11.0, "bye")])
    assert m.transcript_between("vid1", 4.0, 8.0) == "kong vault"
    assert m.transcript_between("vid1", 0.0, 12.0) == "hello kong vault bye"
    assert m.transcript_between("vid1", 2.5, 4.5) == ""


def test_mark_done_records_the_settings_it_indexed_under(tmp_path):
    m, path = _indexed(tmp_path)
    row = m.recorded_settings(path, "mock")
    assert {k: row[k] for k in SETTINGS} == SETTINGS
    assert row["indexed_at"] > 0


def test_unchanged_settings_skip_a_reindex(tmp_path):
    m, _ = _indexed(tmp_path)
    assert m.pending(SETTINGS) == []


def test_any_changed_setting_forces_a_reindex(tmp_path):
    """Segment ids are `{video_id}:{t0}`, so each of these shifts every id the
    video would produce while the old rows keep answering queries."""
    changes = {"win": 12.0, "stride": 2.0, "frames_per_window": 16,
               "frame_w": 224, "frame_h": 224, "backend": "siglip"}
    assert set(changes) == set(SETTINGS), "a setting is recorded but not compared"
    for key, value in changes.items():
        m, path = _indexed(tmp_path / key)
        assert [r["path"] for r in m.pending({**SETTINGS, key: value})] == [path], key


def test_an_index_with_no_recorded_settings_needs_indexing(tmp_path):
    m, path = _indexed(tmp_path)
    with m.conn:
        m.conn.execute("DELETE FROM model_settings")
    assert m.recorded_settings(path, "mock") is None
    assert [r["path"] for r in m.pending(SETTINGS)] == [path]


def test_each_model_remembers_what_it_indexed(tmp_path):
    m, path = _indexed(tmp_path)
    other = {**SETTINGS, "backend": "siglip"}
    [row] = m.pending(other)
    assert m.why_pending(row, other) == "not indexed with siglip yet"
    m.mark_done(path, 10.0, other)
    assert m.pending(SETTINGS) == m.pending(other) == []
    # Another window counts for the model it was asked for only.
    assert [r["path"] for r in m.pending({**SETTINGS, "win": 4.0})] == [path]
    m.mark_done(path, 10.0, {**SETTINGS, "win": 4.0})
    assert m.pending(other) == [] and m.pending(SETTINGS) != []


def test_a_reindex_stays_due_when_another_model_runs_first(tmp_path):
    m, path = _indexed(tmp_path)
    m.reset(tmp_path / "archive", "mock")
    m.mark_done(path, 10.0, {**SETTINGS, "backend": "siglip"})
    assert [r["path"] for r in m.pending(SETTINGS)] == [path]


def test_a_changed_file_leaves_the_speech_of_its_copy(tmp_path):
    m, path = _indexed(tmp_path)
    _fake_video(tmp_path / "archive" / "b.mp4")
    m.scan(tmp_path / "archive")
    vid = m.video(path)["id"]
    m.add_transcript(vid, [(0.0, 2.0, "hello")])
    _fake_video(Path(path), b"y" * 5000)
    m.scan(tmp_path / "archive")
    assert m.transcript_between(vid, 0.0, 8.0) == "hello"


def test_a_video_is_transcribed_once_until_no_file_holds_its_content(tmp_path):
    m, a = _indexed(tmp_path)
    assert [r["path"] for r in m.not_transcribed()] == [a]
    # Nobody speaks in it.
    m.add_transcript(m.video(a)["id"], [])
    assert m.not_transcribed(tmp_path / "archive") == []
    (tmp_path / "other").mkdir()
    b = tmp_path / "other" / "b.mp4"
    shutil.move(a, b)
    m.scan(b.parent)
    m.forget(a)
    m.mark_done(str(b), 10.0, SETTINGS)
    assert m.not_transcribed() == []
    # Gone and back, it has no transcript any more.
    m.forget(str(b))
    m.scan(b.parent)
    m.mark_done(str(b), 10.0, SETTINGS)
    assert [r["path"] for r in m.not_transcribed()] == [str(b)]
    assert m.not_transcribed(tmp_path / "archive") == []


def test_a_changed_file_is_indexed_again_by_every_model(tmp_path):
    m, path = _indexed(tmp_path)
    other = {**SETTINGS, "backend": "siglip"}
    m.mark_done(path, 10.0, other)
    _fake_video(Path(path), b"y" * 5000)
    m.scan(tmp_path / "archive")
    m.mark_done(path, 10.0, SETTINGS)
    assert m.pending(SETTINGS) == []
    assert [r["path"] for r in m.pending(other)] == [path]


def test_a_failed_video_is_retried_by_the_next_run(tmp_path):
    """Without --reindex, which would redo every video in the folder."""
    m, path = _indexed(tmp_path)
    m.mark_error(path, "RuntimeError: no readable windows", "mock")
    assert [r["path"] for r in m.pending(SETTINGS)] == [path]
    assert [r["path"] for r in m.pending()] == [path]
    assert (m.why_pending(m.pending(SETTINGS)[0], SETTINGS)
            == "failed last time (RuntimeError: no readable windows)")


def test_pending_in_a_folder_leaves_other_folders_alone(tmp_path):
    """Adding footage in a new folder must not re-index the ones already done,
    even when those are stale."""
    m, old = _indexed(tmp_path)
    new = tmp_path / "new"
    new.mkdir()
    _fake_video(new / "b.mp4")
    m.scan(new)
    stale = {**SETTINGS, "stride": 2.0}
    assert [r["path"] for r in m.pending(stale, new)] == [str((new / "b.mp4").resolve())]
    assert old in [r["path"] for r in m.pending(stale)]


def test_why_pending_names_the_reason(tmp_path):
    m, path = _indexed(tmp_path)
    row = m.pending({**SETTINGS, "stride": 2.0})[0]
    assert m.why_pending(row, {**SETTINGS, "stride": 2.0}) == "settings differ: stride 4.0 -> 2.0"
    with m.conn:
        m.conn.execute("DELETE FROM model_settings")
    assert m.why_pending(m.pending(SETTINGS)[0], SETTINGS) == "not indexed with mock yet"
    m.reset(tmp_path / "archive", "mock")
    assert m.why_pending(m.pending(SETTINGS)[0], SETTINGS).startswith("new, changed or turned file")


def _two_copies(tmp_path):
    """b.mp4, the copy indexed last, holds the segments of both."""
    m, a = _indexed(tmp_path)
    b = Path(a).with_name("b.mp4")
    shutil.copy(a, b)
    os.utime(b, (2, 2))  # Files written within the same few ms can have one time.
    m.scan(b.parent)
    m.mark_done(str(b), 10.0, SETTINGS)
    assert not m.pending(SETTINGS)
    return m, a, str(b)


def test_a_new_file_time_alone_changes_nothing(tmp_path):
    """As every file of a restored backup can have."""
    m, a, b = _two_copies(tmp_path)
    for path in (a, b):
        os.utime(path, (1, 1))
    for _ in range(2):
        counts = m.scan(tmp_path / "archive")
        assert counts["unchanged"] == 2 and counts["changed"] == 0
        assert not m.pending(SETTINGS)
    assert m.video(a)["mtime"] == 1


@pytest.mark.parametrize("damage", [{"unreadable_from": 4.0}, {"whole": False}])
def test_a_video_read_in_part_is_indexed_again_when_its_file_is_written_again(tmp_path, damage):
    """The damage can lie between the two ends that tell files apart."""
    m, a = _indexed(tmp_path)
    m.mark_done(a, 10.0, SETTINGS, **damage)
    os.utime(a, (1, 1))
    m.scan(tmp_path / "archive")
    assert [r["path"] for r in m.pending(SETTINGS)] == [a]
    m.mark_done(a, 10.0, SETTINGS)
    os.utime(a, (2, 2))
    m.scan(tmp_path / "archive")
    assert not m.pending(SETTINGS)


@pytest.mark.parametrize("damage", [{"unreadable_from": 4.0}, {"whole": False}])
def test_a_video_read_in_part_counts_as_moved_only_with_its_time(tmp_path, damage):
    """With another time it can be the whole file, copied from the card again."""
    m, a = _indexed(tmp_path)
    m.mark_done(a, 10.0, SETTINGS, **damage)
    b = Path(a).rename(Path(a).with_name("b.mp4"))
    m.scan(b.parent)
    assert m.identical(b.parent) == {str(b): [a]}
    os.utime(b, (1, 1))
    m.scan(b.parent)
    assert m.identical(b.parent) == {}
    m.conn.execute("UPDATE videos SET mtime = 1")
    m.take_over(str(b), [a], ["mock"])
    m.forget(a)
    assert not m.pending(SETTINGS)
    # Still known as read in part.
    os.utime(b, (2, 2))
    m.scan(b.parent)
    assert [r["path"] for r in m.pending(SETTINGS)] == [str(b)]


@pytest.mark.parametrize("whole", [True, False])
def test_a_video_moves_over_the_name_of_one_read_in_part(tmp_path, whole):
    m, a = _indexed(tmp_path)
    b = _fake_video(Path(a).with_name("b.mp4"), b"y" * 4097)
    m.scan(b.parent)
    m.mark_done(a, 10.0, SETTINGS, whole=whole)
    m.mark_done(str(b), 10.0, SETTINGS, whole=False)
    Path(a).replace(b)
    m.scan(b.parent)
    m.take_over(str(b), [a], ["mock"])
    partly = [r["path"] for r in m.conn.execute("SELECT path FROM partly_read WHERE path = ?", (str(b),))]
    assert partly == ([] if whole else [str(b)])


def test_a_video_that_failed_with_one_model_moves_with_the_segments_of_another(tmp_path):
    m, a = _indexed(tmp_path)
    m.mark_error(a, "out of memory", "other")
    b = Path(a).rename(Path(a).with_name("b.mp4"))
    m.scan(b.parent)
    m.take_over(str(b), m.identical(b.parent)[str(b)], ["mock"])
    assert m.recorded_settings(str(b), "mock") and m.pending(SETTINGS) == []
    assert (str(b), "out of memory", "other") in [tuple(r) for r in m.errors()]


def test_a_video_that_one_model_has_to_index_again_moves_without_costing_the_other_its_index(tmp_path):
    m, a = _indexed(tmp_path)
    other = {**SETTINGS, "backend": "other"}
    m.mark_done(a, 10.0, other)
    m.reset(Path(a).parent, "other")
    b = Path(a).rename(Path(a).with_name("b.mp4"))
    m.scan(b.parent)
    m.take_over(str(b), m.identical(b.parent)[str(b)], ["mock"])
    m.forget(a)
    assert m.pending(SETTINGS) == [] and [r["path"] for r in m.pending(other)] == [str(b)]
    assert m.unfinished(str(b), "other")


def test_a_model_whose_segments_left_with_a_copy_indexes_the_other_one_unasked(tmp_path):
    m, a, b = _two_copies(tmp_path)
    other = {**SETTINGS, "backend": "other"}
    for path in (b, a):  # this model's segments are held under a
        m.mark_done(path, 10.0, other)
    m.forget(b)
    assert [r["path"] for r in m.pending(SETTINGS)] == [a] and m.pending(other) == []
    assert m.unfinished(a, "mock") and not m.unfinished(a, "other")


def test_a_failure_under_other_settings_is_forgotten_when_the_earlier_index_is_used(tmp_path):
    m, path = _indexed(tmp_path)
    m.mark_done(path, 10.0, {**SETTINGS, "backend": "other"})
    m.mark_error(path, "out of memory", "mock")
    m.forget_failures({**SETTINGS, "win": 4.0})
    assert [r["backend"] for r in m.errors()] == ["mock"]
    m.forget_failures(SETTINGS)
    assert m.errors() == [] and m.pending(SETTINGS) == []


@requires_unix
def test_reindex_leaves_a_folder_alone_whose_name_differs_in_capitals(tmp_path):
    m, path = _indexed(tmp_path)
    m.reset(Path(path).parent.with_name("ARCHIVE"), "mock")
    assert m.pending(SETTINGS) == []


def test_a_moved_copy_counts_as_indexed_by_each_model_that_read_any_of_them(tmp_path):
    m, a = _indexed(tmp_path)
    other = {**SETTINGS, "backend": "other"}
    m.mark_done(a, 10.0, other)
    b = _fake_video(Path(a).with_name("b.mp4"))
    m.scan(b.parent)
    m.mark_done(str(b), 10.0, SETTINGS)
    c = b.rename(b.with_name("c.mp4"))
    m.scan(c.parent)
    m.take_over(str(c), m.identical(c.parent)[str(c)], ["mock", "other"])
    assert str(c) not in [r["path"] for r in m.pending(SETTINGS) + m.pending(other)]


def test_a_whole_file_never_takes_the_segments_of_a_damaged_copy(tmp_path):
    """Copies share the segments of the one indexed last, here the damaged b.mp4."""
    m, a, b = _two_copies(tmp_path)
    m.mark_done(b, 10.0, SETTINGS, whole=False)
    c = Path(a).rename(Path(a).with_name("c.mp4"))
    os.utime(c, (1, 1))
    m.scan(c.parent)
    assert [r["path"] for r in m.pending(SETTINGS)] == [str(c)] and m.identical(c.parent) == {}


def test_a_copy_is_indexed_again_when_the_other_leaves_after_a_stopped_reindex(tmp_path):
    m, a, b = _two_copies(tmp_path)
    m.forget_settings(b, "mock")
    m.forget(b)
    assert [r["path"] for r in m.pending(SETTINGS)] == [a]


def test_a_copy_never_indexed_leaves_without_a_trace(tmp_path):
    m, a = _indexed(tmp_path)
    b = Path(a).with_name("b.mp4")
    shutil.copy(a, b)
    m.scan(b.parent)
    m.mark_error(str(b), "cannot be read", "mock")
    m.forget(str(b))
    assert not m.pending(SETTINGS)


def test_scan_lists_a_deleted_video_and_forget_drops_it(tmp_path):
    m, path = _indexed(tmp_path)
    _fake_video(tmp_path / "archive" / "b.mp4")
    os.remove(path)
    assert m.scan(tmp_path / "archive")["missing"] == [path]
    m.forget(path)
    assert m.conn.execute("SELECT 1 FROM videos WHERE path = ?", (path,)).fetchone() is None
    assert m.recorded_settings(path, "mock") is None
    assert m.scan(tmp_path / "archive")["missing"] == []


def _failing(real, broken, error):
    """`real`, except that it raises `error` for the one path `broken`."""
    def call(path, *args, **kwargs):
        if str(path) == str(broken):
            raise OSError(error, os.strerror(error), str(path))
        return real(path, *args, **kwargs)
    return call


def test_a_folder_that_cannot_be_listed_keeps_its_videos(tmp_path, monkeypatch):
    archive = tmp_path / "archive"
    for name in ("may", "june"):
        (archive / name).mkdir(parents=True)
        _fake_video(archive / name / "a.mp4", name.encode() * 100)
    m = Manifest(tmp_path / "mm.db")
    m.scan(archive)
    (archive / "june" / "a.mp4").unlink()
    monkeypatch.setattr(os, "scandir", _failing(os.scandir, archive / "may", errno.EIO))
    counts = m.scan(archive)
    assert counts["unreadable"] == {str(archive / "may"): os.strerror(errno.EIO)}
    assert counts["missing"] == [str(archive / "june" / "a.mp4")]


def test_a_folder_nobody_wants_read_is_not_reported(tmp_path, monkeypatch):
    archive = tmp_path / "archive"
    for name in ("lost+found", "System Volume Information"):
        (archive / name).mkdir(parents=True)
        monkeypatch.setattr(os, "scandir", _failing(os.scandir, archive / name, errno.EACCES))
    m = Manifest(tmp_path / "mm.db")
    assert list(m.scan(archive)["unreadable"]) == [str(archive / "lost+found")]
    assert m.scan(archive, ["lost+found/"])["unreadable"] == {}


def test_a_video_that_cannot_be_opened_does_not_stop_the_scan(tmp_path, monkeypatch):
    m, path = _indexed(tmp_path)
    archive = Path(path).parent
    for name in ("b.mp4", "c.mp4"):
        _fake_video(archive / name, name.encode() * 100)
    _fake_video(Path(path), b"y" * 100)
    for name in ("a.mp4", "b.mp4"):
        monkeypatch.setattr(manifest, "fingerprint",
                            _failing(manifest.fingerprint, archive / name, errno.EACCES))
    counts = m.scan(archive)
    assert counts["new"] == 1 and counts["missing"] == []
    assert list(counts["unreadable"]) == [path, str(archive / "b.mp4")]


@requires_unix
def test_a_video_gone_between_the_listing_and_the_reading_is_not_missing_yet(tmp_path, monkeypatch):
    m, path = _indexed(tmp_path)
    link = Path(path).with_name("link.mp4")
    link.symlink_to(tmp_path / "elsewhere.mp4")
    for error in (errno.ENOENT, errno.EIO):
        with monkeypatch.context() as patch:
            patch.setattr(manifest.os, "stat", _failing(os.stat, path, error))
            counts = m.scan(Path(path).parent)
        assert counts["missing"] == [] and list(counts["unreadable"]) == [path]


def _found(manifest, project, named):
    """The video of a project, or why there is none."""
    try:
        return manifest.find_video(project, str(named))
    except FileNotFoundError as e:
        return str(e)


def _two_trips(tmp_path):
    """Two folders with another C0001.MP4 each, both indexed."""
    m, videos = Manifest(tmp_path / "mm.db"), []
    for trip, content in (("trip1", b"1"), ("trip2", b"2")):
        (tmp_path / trip).mkdir()
        videos.append(_fake_video(tmp_path / trip / "C0001.MP4", content * 4096))
        os.utime(videos[-1], (len(videos), len(videos)))  # no two recordings end at one time
        m.scan(tmp_path / trip)
    return m, *videos


def test_a_name_two_videos_share_stands_for_neither_while_one_is_unplugged(tmp_path):
    """A project that LosslessCut exported holds only the name, and cameras use
    the same names again on each card."""
    m = Manifest(tmp_path / "mm.db")
    for trip, content in (("trip1", b"1"), ("trip2", b"2"), ("copy of trip1", b"1")):
        (tmp_path / trip).mkdir()
        _fake_video(tmp_path / trip / "C0001.MP4", content * 4096)
    m.scan(tmp_path / "trip1")
    m.scan(tmp_path / "copy of trip1")
    (tmp_path / "copy of trip1").rename(tmp_path / "unplugged copy")
    project, exported = tmp_path / "p.llc", tmp_path / "C0001.MP4"
    assert _found(m, project, exported) == str(tmp_path / "trip1" / "C0001.MP4")
    m.scan(tmp_path / "trip2")
    assert "holds only the video's name" in _found(m, project, exported)
    (tmp_path / "trip1").rename(tmp_path / "unplugged")
    assert "holds only the video's name" in _found(m, project, exported)


def test_a_project_mm_wrote_stays_about_its_video(tmp_path):
    """By its content, wherever that lies now."""
    m, _, video = _two_trips(tmp_path)
    project, exported = tmp_path / "p.llc", tmp_path / "C0001.MP4"
    m.add_project(project, m.video(str(video))["id"], video)
    assert _found(m, project, exported) == _found(m, project, video) == str(video)
    # Its folder was renamed, and another recording took its place.
    (tmp_path / "trip2").rename(tmp_path / "trip3")
    (tmp_path / "trip2").mkdir()
    _fake_video(video, b"4" * 4096)
    assert f"{video} is not the one it was written for, or was changed" in _found(m, project, video)
    assert _found(m, project, exported).endswith("export the project into its folder")
    m.scan(tmp_path / "trip3")
    moved = tmp_path / "trip3" / "C0001.MP4"
    assert _found(m, project, video) == _found(m, project, exported) == str(moved)
    (tmp_path / "trip2").rename(tmp_path / "trip4")
    (tmp_path / "trip3").rename(tmp_path / "unplugged")
    assert f"its video {moved} is not there; plug in its drive" in _found(m, project, exported)


def test_a_project_mm_wrote_finds_its_video_where_it_was_without_the_index(tmp_path):
    """One left out with --skip, or that another mount of the folder names otherwise."""
    m, video, _ = _two_trips(tmp_path)
    project, exported = tmp_path / "p.llc", tmp_path / "C0001.MP4"
    m.add_project(project, m.video(str(video))["id"], video)
    m.forget(str(video))
    assert _found(m, project, exported) == str(video)


@requires_unix
def test_a_project_of_a_linked_video_goes_by_the_name_of_the_link(tmp_path):
    m, first, second = _two_trips(tmp_path)
    links = [video.with_name("best.mp4") for video in (first, second)]
    for link in links:
        link.symlink_to(link.with_name("C0001.MP4"))
    project = tmp_path / "trip2" / "p.llc"
    m.add_project(project, m.video(str(first))["id"], links[0])
    assert _found(m, project, links[0]) == _found(m, project, links[1]) == str(links[0])


def test_a_project_that_took_the_place_of_another_is_about_the_video_it_names(tmp_path):
    m, first, second = _two_trips(tmp_path)
    project = tmp_path / "p.llc"
    m.add_project(project, m.video(str(second))["id"], second)
    assert _found(m, project, first) == str(first)
    other = _fake_video(tmp_path / "trip1" / "B0007.MP4", b"3" * 4096)
    m.scan(tmp_path / "trip1")
    assert _found(m, project, tmp_path / "B0007.MP4") == str(other)


def test_a_file_beside_a_project_is_not_taken_for_the_one_it_was_written_for(tmp_path):
    m, first, second = _two_trips(tmp_path)
    project = tmp_path / "trip2" / "p.llc"
    m.add_project(project, m.video(str(first))["id"], first)
    assert _found(m, project, second) == str(first)
    (tmp_path / "trip1").rename(tmp_path / "unplugged")
    assert _found(m, project, second) == (
        f"its video {second} is not the one it was written for ({first}), or was changed since. "
        "If it is the right one, rename the project")
    assert _found(m, project.with_name("renamed.llc"), second) == str(second)


def test_a_project_that_moved_with_its_video_to_the_place_of_another_is_not_cut_from_that(tmp_path):
    m, first, second = _two_trips(tmp_path)
    for video in (first, second):
        m.add_project(video.with_name("p.llc"), m.video(str(video))["id"], video)
    (tmp_path / "trip1").rename(tmp_path / "old")
    (tmp_path / "trip2").rename(tmp_path / "trip1")
    m.scan(tmp_path / "old")
    m.scan(tmp_path / "trip1")
    assert _found(m, first.with_name("p.llc"), first).endswith("rename the project")
    assert _found(m, first.with_name("renamed.llc"), first) == str(first)


def test_a_file_that_took_the_place_of_the_indexed_video_is_not_it(tmp_path):
    m = Manifest(tmp_path / "mm.db")
    (tmp_path / "card").mkdir()
    video = tmp_path / "card" / "C0001.MP4"
    _fake_video(video, b"1" * 4096)
    m.scan(tmp_path / "card")
    project, exported = tmp_path / "p.llc", tmp_path / "C0001.MP4"
    assert _found(m, project, exported) == str(video)
    _fake_video(video, b"2" * 5000)
    assert "was changed since" in _found(m, project, exported)
