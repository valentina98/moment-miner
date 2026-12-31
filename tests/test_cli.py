import csv
import gc
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from moment_miner.cli import _confirm, main
from moment_miner.evaluate import load_labels
from moment_miner.manifest import Manifest

from .conftest import record_again, requires_ffmpeg, requires_permissions, requires_unix


def test_annotate_from_template_and_append(tmp_path):
    folder = tmp_path / "footage"
    folder.mkdir()
    (folder / "run1.mp4").write_bytes(b"x")
    (folder / "run2.mp4").write_bytes(b"x")

    data = tmp_path / "data"
    result = CliRunner().invoke(main, [
        "--data-dir", str(data), "annotate", str(folder), "--template", "parkour",
    ], input="kong vault over an obstacle\n2\n0:04\n0:09\n\n")
    assert result.exit_code == 0, result.output
    assert "created" in result.output and "1 label(s) appended" in result.output
    assert sorted(p.name for p in folder.iterdir()) == ["run1.mp4", "run2.mp4"]

    rows = list(csv.DictReader((data / "labels.csv").open()))
    filled = [r for r in rows if r["video"]]
    # category comes back empty rather than holding the video name: a positional append
    # against this 5-column header would shift every field one place.
    assert filled == [{"query": "kong vault over an obstacle", "category": "",
                       "video": "run2.mp4", "start": "4.0", "end": "9.0"}]
    # template queries are present as unfilled rows, carrying their category
    assert any(r["query"] == "backflip" and r["category"] == "flips" for r in rows)


def test_annotate_lists_what_index_reads_and_names_the_folder_where_it_has_to(tmp_path):
    for name in ("2025/C1.MP4", "2026/C1.MP4", "2026/C2.MP4", "2026/._C2.MP4", ".Trashes/old.MP4"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(b"x")
    result = CliRunner().invoke(main, [
        "--data-dir", str(tmp_path / "data"), "annotate", str(tmp_path),
    ], input="backflip\n2\n0:02\n0:05\n\n")
    assert "  [1] 2025/C1.MP4\n  [2] 2026/C1.MP4\n  [3] C2.MP4\nquery" in result.output, result.output
    assert "backflip,2026/C1.MP4,2.0,5.0" in (tmp_path / "data" / "labels.csv").read_text()


def test_annotate_tells_a_video_from_the_indexed_ones_and_from_one_in_the_folder_itself(
        tmp_path, monkeypatch):
    for name in ("2025/C1.MP4", "2026/C1.MP4", "2026/new/C1.MP4"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(name.encode())
    Manifest(tmp_path / "data" / "manifest.db").scan(tmp_path / "2025")
    monkeypatch.chdir(tmp_path)
    for folder, listed in (("2026", ["2026/C1.MP4", "new/C1.MP4"]), ("2025", ["C1.MP4"])):
        result = CliRunner().invoke(main, ["--data-dir", "data", "annotate", folder], input="\n")
        lines = "".join(f"  [{i}] {name}\n" for i, name in enumerate(listed, 1))
        assert f"videos:\n{lines}query" in result.output, result.output


def test_annotate_appends_to_a_labels_file_without_a_category_column(tmp_path):
    """footage/labels.csv predates the column, so the four-field header must still work."""
    folder = tmp_path / "footage"
    folder.mkdir()
    (folder / "run1.mp4").write_bytes(b"x")
    labels = tmp_path / "labels.csv"
    labels.write_text("query,video,start,end\n")

    result = CliRunner().invoke(main, [
        "annotate", str(folder), "--labels", str(labels),
    ], input="backflip\n1\n0:02\n0:05\n\n")
    assert result.exit_code == 0, result.output

    rows = list(csv.DictReader(labels.open()))
    assert rows == [{"query": "backflip", "video": "run1.mp4",
                     "start": "2.0", "end": "5.0"}]


def test_annotate_gives_an_empty_labels_file_its_header(tmp_path):
    folder = tmp_path / "footage"
    folder.mkdir()
    (folder / "run1.mp4").write_bytes(b"x")
    labels = tmp_path / "labels.csv"
    labels.touch()

    result = CliRunner().invoke(main, ["annotate", str(folder), "--labels", str(labels)],
                                input="roll\n1\n0:06\n0:07\n\n")
    assert result.exit_code == 0, result.output
    assert labels.read_text().split() == ["query,video,start,end", "roll,run1.mp4,6.0,7.0"]


def test_annotate_starts_a_line_of_its_own_after_a_file_without_a_last_line_break(tmp_path):
    folder = tmp_path / "footage"
    folder.mkdir()
    (folder / "run1.mp4").write_bytes(b"x")
    labels = tmp_path / "labels.csv"
    labels.write_text("query,video,start,end\njump,run1.mp4,1,2")

    result = CliRunner().invoke(main, [
        "annotate", str(folder), "--labels", str(labels),
    ], input="backflip\n1\n0:02\n0:05\nroll\n1\n0:06\n0:07\n\n")
    assert result.exit_code == 0, result.output
    assert [(r["query"], r["end"]) for r in csv.DictReader(labels.open())] == [
        ("jump", "2"), ("backflip", "5.0"), ("roll", "7.0")]


def test_annotate_goes_on_with_the_semicolons_of_a_german_excel(tmp_path):
    folder = tmp_path / "footage"
    folder.mkdir()
    (folder / "run1.mp4").write_bytes(b"x")
    labels = tmp_path / "labels.csv"
    labels.write_bytes(b"\xef\xbb\xbfquery;video;start;end\r\njump, high;run1.mp4;1,5;2\r\n")

    result = CliRunner().invoke(main, ["annotate", str(folder), "--labels", str(labels)],
                                input="roll\n1\n0:06\n0:07\n\n")
    assert result.exit_code == 0, result.output
    assert [(r["query"], r["video"], r["t1"]) for r in load_labels(labels)] == [
        ("jump, high", "run1.mp4", 2.0), ("roll", "run1.mp4", 7.0)]


def test_status_of_an_empty_data_folder_says_what_to_do(tmp_path):
    result = _mm(tmp_path / "mm_data", "status")
    assert result.exit_code == 0 and "no video is indexed yet: `mm index`" in result.output


@requires_ffmpeg
def test_locate_finds_a_labelled_video_with_brackets_in_its_name(tmp_path, synthetic_video):
    """Download tools put the video's id in brackets after its title."""
    folder = tmp_path / "footage"
    folder.mkdir()
    shutil.copy(synthetic_video, folder / "Trip [abc123].mp4")
    labels = tmp_path / "labels.csv"
    labels.write_text("query,video,start,end\njump,Trip [abc123].mp4,1,2\n"
                      "roll,/elsewhere/run1.mp4,1,2\n")
    result = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "locate", "--labels",
                                       str(labels), "--videos", str(folder), "--backend", "mock"])
    assert result.exit_code == 0, result.output
    assert "jump  [Trip [abc123].mp4]" in result.output
    assert "skipped /elsewhere/run1.mp4: not found" in result.output


def test_help_command():
    runner = CliRunner()
    top = runner.invoke(main, ["help"])
    assert top.exit_code == 0 and "cut" in top.output and "annotate" in top.output
    assert {"mine", "export"}.isdisjoint(main.list_commands(None))

    sub = runner.invoke(main, ["help", "search"])
    assert sub.exit_code == 0 and "mm search" in sub.output and "-k" in sub.output

    bad = runner.invoke(main, ["help", "nope"])
    assert bad.exit_code != 0 and "unknown command" in bad.output

    ver = runner.invoke(main, ["--version"])
    assert ver.exit_code == 0 and "mm" in ver.output


def test_annotate_help_lists_templates():
    result = CliRunner().invoke(main, ["annotate", "--help"])
    assert result.exit_code == 0
    assert "parkour" in result.output and "wedding" in result.output


def test_annotate_unknown_template(tmp_path):
    (tmp_path / "footage").mkdir()
    result = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "annotate",
                                       str(tmp_path / "footage"), "--template", "nope"])
    assert result.exit_code != 0
    assert "unknown template" in result.output


def _mm(data_dir, *args):
    return CliRunner().invoke(main, ["--data-dir", str(data_dir), *args])


def test_a_name_in_any_letters_can_be_written_into_a_file_or_a_pipe(tmp_path):
    folder = tmp_path / "видео 🎬"
    folder.mkdir()
    done = subprocess.run(
        [sys.executable, "-m", "moment_miner.cli", "--data-dir", str(tmp_path / "data"), "index",
         str(folder), "--backend", "mock", "--no-asr"],
        capture_output=True, env={**os.environ, "PYTHONIOENCODING": "cp1252"})
    assert folder.name in done.stderr.decode("utf-8")


def test_index_of_a_folder_with_no_videos_fails_naming_it(tmp_path):
    empty = tmp_path / "unmounted"
    empty.mkdir()
    result = _mm(tmp_path / "mm_data", "index", str(empty), "--backend", "mock", "--no-asr")
    assert result.exit_code == 1
    assert f"no videos found under {empty}" in result.output


def test_index_of_a_folder_whose_videos_all_match_skip_does_not_fail(tmp_path):
    folder = tmp_path / "exports"
    folder.mkdir()
    (folder / "a-merged-1760000000000.mp4").write_bytes(b"x" * 64)
    result = _mm(tmp_path / "mm_data", "index", str(folder), "--backend", "mock", "--no-asr",
                 "--skip", "*-merged-*")
    assert result.exit_code == 0, result.output
    assert "skipped: 1 video(s) matching --skip" in result.output


@requires_ffmpeg
def test_an_index_run_that_left_videos_out_ends_with_an_error(tmp_path, synthetic_video):
    (synthetic_video.parent / "broken.mp4").write_bytes(b"x" * 64)
    result = _mm(tmp_path / "mm_data", "index", str(synthetic_video.parent), "--backend", "mock",
                 "--no-asr", "--no-estimate")
    assert "'indexed': 1" in result.output
    assert result.exit_code == 1 and "1 video(s) could not be read" in result.output
    assert "[1/2] " in result.output and f"{os.sep}broken.mp4\n" in result.output
    assert "ERROR: not a video that can be read: Invalid data found" in result.output


@requires_ffmpeg
def test_a_drive_that_drops_out_ends_the_command_in_one_error(tmp_path, synthetic_video, monkeypatch):
    from moment_miner import indexer

    data_dir, drive = _indexed(tmp_path, synthetic_video), tmp_path / "drive"
    drive.mkdir()
    # Another video, so that it is no copy of the one indexed.
    (drive / "b.mp4").write_bytes(synthetic_video.read_bytes() + b"more")

    def unplugged(*_, **__):
        drive.rename(tmp_path / "unplugged")
        return iter(())

    monkeypatch.setattr(indexer, "extract_windows", unplugged)
    result = _mm(data_dir, "index", str(drive), "--backend", "mock", "--no-asr", "--no-estimate")
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit), result.exception
    assert "is the drive still connected?" in result.output


@requires_ffmpeg
@pytest.mark.parametrize("others", [True, False])
def test_an_indexed_video_that_is_hidden_now_leaves_the_index(tmp_path, synthetic_video, others):
    data_dir, trash = _indexed(tmp_path, synthetic_video), synthetic_video.parent / ".Trashes"
    trash.mkdir()
    old = trash / "old.mp4"
    old.write_bytes(synthetic_video.read_bytes() + b"more")
    assert _mm(data_dir, "index", str(trash), "--backend", "mock", "--no-asr").exit_code == 0
    if not others:
        assert _mm(data_dir, "prune", "--yes").exit_code == 0
        Manifest(data_dir / "manifest.db").forget(str(synthetic_video))
        synthetic_video.unlink()
    result = _mm(data_dir, "index", str(synthetic_video.parent), "--backend", "mock", "--no-asr")
    assert result.exit_code == 0, result.output
    assert f"removed: {old} (hidden, or deleted on its drive)" in result.output
    assert Manifest(data_dir / "manifest.db").paths() == [str(synthetic_video)] * others


@requires_ffmpeg
def test_deleted_videos_of_which_one_had_failed_are_no_lost_drive(tmp_path, synthetic_video):
    (synthetic_video.parent / "broken.mp4").write_bytes(b"x" * 64)
    index = ("index", str(synthetic_video.parent), "--backend", "mock", "--no-asr")
    assert _mm(tmp_path / "mm_data", *index).exit_code == 1
    for video in synthetic_video.parent.iterdir():
        video.unlink()
    result = _mm(tmp_path / "mm_data", *index)
    assert result.exit_code == 0 and "kept: all 2 indexed video(s)" in result.output


@requires_unix
@requires_ffmpeg
def test_a_name_that_is_not_utf8_costs_only_its_own_video(tmp_path, synthetic_video):
    with open(os.fsencode(synthetic_video.parent) + b"/bad\xff.mp4", "wb") as f:
        f.write(b"x" * 64)
    result = _mm(tmp_path / "mm_data", "index", str(synthetic_video.parent), "--backend", "mock",
                 "--no-asr")
    assert "bad\\xff.mp4 (its name is not valid UTF-8: rename it)" in result.output
    assert result.exit_code == 1 and "'indexed': 1, 'errors': 0" in result.output


def test_a_deleted_video_leaves_the_index_beside_a_folder_that_cannot_be_opened(tmp_path):
    from moment_miner.cli import _forget_missing
    m, folder = _two_indexed(tmp_path)
    (folder / "b.mp4").unlink()
    counts = m.scan(folder)
    counts.update(unchanged=0, unreadable={str(folder / "a.mp4"): "Permission denied"})
    _forget_missing(m, counts, tmp_path / "data", folder)
    assert [Path(p).name for p in m.paths()] == ["a.mp4"]


@requires_ffmpeg
def test_locate_names_a_video_whose_reading_was_killed(tmp_path, synthetic_video, monkeypatch):
    from moment_miner import cli, ffbin

    def killed(*_):
        ffbin.check_not_killed("ffmpeg", -9)

    monkeypatch.setattr(cli, "_score_video", killed)
    result = _mm(tmp_path / "mm_data", "locate", "-q", "x", "-v", str(synthetic_video),
                 "--backend", "mock")
    assert result.exit_code == 1 and f"Error: {synthetic_video}: ffmpeg was killed" in result.output


def _indexed(tmp_path, synthetic_video):
    data_dir = tmp_path / "mm_data"
    result = _mm(data_dir, "index", str(synthetic_video.parent), "--backend", "mock",
                 "--no-asr", "--no-estimate")
    assert result.exit_code == 0, result.output
    return data_dir


@requires_ffmpeg
def test_search_writes_a_project_per_video_and_cut_cuts_them(tmp_path, synthetic_video):
    import subprocess

    import json5

    # Two videos: search merges overlapping hits, so one 10 s video gives one.
    # Not a copy: a video's id comes from its bytes.
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=duration=10:size=320x240:rate=15", "-c:v", "libx264",
                    "-preset", "ultrafast", str(synthetic_video.with_name("other.mp4"))],
                   check=True)
    data_dir = _indexed(tmp_path, synthetic_video)
    found = _mm(data_dir, "search", "test pattern", "-k", "2", "--backend", "mock",
                "-o", str(tmp_path / "projects"))
    assert found.exit_code == 0, found.output
    projects = sorted((tmp_path / "projects").iterdir())
    assert [p.name for p in projects] == ["other-test-pattern.llc",
                                          "test_video-test-pattern.llc"]
    assert all(f"project: {p}" in found.output for p in projects)
    names = [s["name"] for p in projects for s in json5.loads(p.read_text())["cutSegments"]]
    assert sorted(names) == ["test pattern? #1", "test pattern? #2"]

    cut = _mm(data_dir, "cut", *map(str, projects), "-o", str(tmp_path / "clips"))
    assert cut.exit_code == 0, cut.output
    clips = sorted(p.name for p in (tmp_path / "clips").iterdir())
    assert [c[:3] for c in clips] == ["01_", "02_"]
    assert all(c.endswith(".mp4") for c in clips)
    assert f"<- {synthetic_video}" in cut.output


def _project_of_three(video):
    from moment_miner.export import write_project

    project = video.with_name("three.llc")
    write_project(project, str(video), [{"start": t, "end": t + 1, "name": ""} for t in (1, 3, 5)])
    return project


@requires_ffmpeg
def test_the_clips_of_a_stopped_cut_are_no_footage(tmp_path, synthetic_video, monkeypatch):
    from moment_miner import export
    from moment_miner.manifest import Manifest, fingerprint

    data_dir, folder, smart_cut = _indexed(tmp_path, synthetic_video), synthetic_video.parent, export.smart_cut

    def stopped_at_the_last(path, spans, out, *turned):
        if spans[0][0] == 5:
            raise KeyboardInterrupt
        smart_cut(path, spans, out, *turned)

    monkeypatch.setattr(export, "smart_cut", stopped_at_the_last)
    cut = _mm(data_dir, "cut", str(_project_of_three(synthetic_video)), "-o", str(folder))
    assert cut.exit_code == 1 and len(list(folder.glob("test_video-*.mp4"))) == 2
    index = _mm(data_dir, "index", str(folder), "--backend", "mock", "--no-asr", "--no-estimate")
    assert "'new': 0" in index.output and "'indexed': 0" in index.output
    manifest = Manifest(data_dir / "manifest.db")
    assert all(manifest.is_own(fingerprint(str(clip))) for clip in folder.glob("test_video-*.mp4"))


@requires_ffmpeg
def test_a_cut_stopped_when_a_clip_just_got_its_name_keeps_it_noted(tmp_path, synthetic_video,
                                                                    monkeypatch):
    from moment_miner import export

    data_dir, folder = _indexed(tmp_path, synthetic_video), synthetic_video.parent
    how = "rename" if os.name == "nt" else "link"
    give = getattr(os, how)

    def stopped_right_after(part, out):
        give(part, out)
        raise KeyboardInterrupt

    project = _project_of_three(synthetic_video)
    with monkeypatch.context() as m:
        m.setattr(export.os, how, stopped_right_after)
        cut = _mm(data_dir, "cut", str(project), "-o", str(folder), "--no-smart")
    clips = list(folder.glob("test_video-*.mp4"))
    assert cut.exit_code == 1 and len(clips) == 1
    assert str(clips[0]) in Manifest(data_dir / "manifest.db").exported()


@requires_ffmpeg
def test_a_search_that_cannot_note_its_project_writes_it_and_says_so(tmp_path, synthetic_video,
                                                                      monkeypatch):
    import sqlite3

    def full(*_):
        raise sqlite3.OperationalError("database or disk is full")

    data_dir, out = _indexed(tmp_path, synthetic_video), tmp_path / "projects"
    monkeypatch.setattr(Manifest, "add_project", full)
    r = _mm(data_dir, "search", "pattern", "--backend", "mock", "-o", str(out))
    assert r.exit_code == 0 and "cannot be noted in the data folder (database or disk is full)" in r.output
    assert len(list(out.glob("*.llc"))) == 1


@requires_ffmpeg
@pytest.mark.parametrize("join, written", [((), 1), (("--join",), 0)])
def test_a_clip_that_cannot_be_noted_is_not_written(tmp_path, synthetic_video, monkeypatch,
                                                    join, written):
    import sqlite3

    from moment_miner.manifest import Manifest

    data_dir, add_export, noted = _indexed(tmp_path, synthetic_video), Manifest.add_export, []

    def full(self, clip):
        if len(noted) == written:
            raise sqlite3.OperationalError("database or disk is full")
        noted.append(clip)
        return add_export(self, clip)

    monkeypatch.setattr(Manifest, "add_export", full)
    out = tmp_path / "clips"
    cut = _mm(data_dir, "cut", str(_project_of_three(synthetic_video)), "-o", str(out), *join)
    assert cut.exit_code == 1 and "Error: stopped: " in cut.output
    assert "database or disk is full" in cut.output
    assert [str(p) for p in out.iterdir()] == noted


@requires_ffmpeg
def test_a_file_that_takes_the_name_while_a_clip_is_noted_stays_and_is_footage(
        tmp_path, synthetic_video, monkeypatch):
    from moment_miner.manifest import Manifest

    data_dir, out, add_export = _indexed(tmp_path, synthetic_video), tmp_path / "clips", Manifest.add_export

    def taken_meanwhile(self, clip):
        Path(clip).write_text("the user's own")
        return add_export(self, clip)

    monkeypatch.setattr(Manifest, "add_export", taken_meanwhile)
    cut = _mm(data_dir, "cut", str(_project_of_three(synthetic_video)), "-o", str(out))
    assert cut.exit_code == 1
    assert [p.read_text() for p in out.iterdir()] == ["the user's own"] * 3
    assert Manifest(data_dir / "manifest.db").exported() == []


@requires_ffmpeg
def test_search_widens_each_hit_by_pad_inside_the_video(tmp_path, synthetic_video):
    data_dir = _indexed(tmp_path, synthetic_video)

    def hits(*options):
        result = _mm(data_dir, "search", "test pattern", "-k", "5", "--backend", "mock",
                     "--json", *options, "-o", str(tmp_path / f"pad{''.join(options)}"))
        assert result.exit_code == 0, result.output
        return sorted((h["t0"], h["t1"]) for h in json.loads(result.stdout))

    from moment_miner.probe import probe

    duration = probe(str(synthetic_video))["duration"]
    exact = hits("--pad", "0")
    assert any(t0 < 1 or t1 + 1 > duration for t0, t1 in exact), "no end to clamp"

    def widened(before, after):
        return [(max(0.0, t0 - before), min(duration, t1 + after)) for t0, t1 in exact]

    assert hits("--pad", "1") == hits() == widened(1, 1)
    assert hits("--after", "3") == widened(1, 3)
    assert hits("--before", "0", "--after", "0.5", "--pad", "2") == widened(0, 0.5)
    (data_dir / "config.yaml").write_text("search:\n  after: 3\n")
    assert hits("--json") == widened(1, 3)
    assert hits("--pad", "0", "--json") == exact
    assert hits("--pad", "0.5", "--after", "2") == widened(0.5, 2)


@requires_ffmpeg
def test_a_hit_keeps_its_end_when_the_video_is_shorter_now(tmp_path, synthetic_video):
    from moment_miner.manifest import Manifest

    data_dir = _indexed(tmp_path, synthetic_video)

    def hits():
        return json.loads(_mm(data_dir, "search", "test pattern", "--backend", "mock", "--json",
                              "--pad", "0", "-o", str(tmp_path / "p")).stdout)

    before = hits()
    Manifest(data_dir / "manifest.db").note_length(str(synthetic_video), 1.0)
    assert before[0]["t1"] > 1.0
    assert hits() == before


@requires_ffmpeg
def test_cut_without_output_writes_a_run_folder_named_after_the_project(tmp_path,
                                                                       synthetic_video):
    data_dir = _indexed(tmp_path, synthetic_video)
    assert _mm(data_dir, "search", "test pattern", "-k", "1", "--backend", "mock",
               "-o", str(tmp_path / "p")).exit_code == 0
    result = _mm(data_dir, "cut", str(tmp_path / "p" / "test_video-test-pattern.llc"))
    assert result.exit_code == 0, result.output
    [run] = (data_dir / "cuts").iterdir()
    assert run.name.startswith("test_video-test-pattern_")
    assert [p.name[:3] for p in run.iterdir()] == ["01_"]


@requires_ffmpeg
def test_search_without_output_writes_a_run_folder_named_after_the_query(tmp_path,
                                                                        synthetic_video):
    data_dir = _indexed(tmp_path, synthetic_video)
    result = _mm(data_dir, "search", "Test pattern?", "-k", "1", "--backend", "mock")
    assert result.exit_code == 0, result.output
    [run] = (data_dir / "cuts").iterdir()
    assert run.name.startswith("test-pattern_")
    assert [p.name for p in run.iterdir()] == ["test_video-test-pattern.llc"]


def _one_error_line(result):
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit), result.exception
    return result.output.splitlines()[-1]


def test_a_search_before_the_first_index_says_what_to_do(tmp_path):
    labels = tmp_path / "labels.csv"
    labels.write_text("query,video,start,end\nkong vault,a.mp4,1,2\n")
    for args in (["search", "kong vault"], ["eval", "--labels", str(labels)]):
        line = _one_error_line(_mm(tmp_path / "mm_data", *args, "--backend", "mock"))
        assert line.startswith("Error: no index for backend") and "run `mm index` first" in line


@requires_ffmpeg
def test_a_search_with_a_backend_never_indexed_names_the_one_that_was(tmp_path, synthetic_video,
                                                                      monkeypatch):
    from moment_miner.embeddings.mock import MockBackend

    data_dir = _indexed(tmp_path, synthetic_video)
    monkeypatch.setattr(MockBackend, "name", "other")
    line = _one_error_line(_mm(data_dir, "search", "kong vault", "--backend", "mock"))
    assert "backend 'other'" in line and "available: ['mock']" in line


@pytest.mark.parametrize("args", [
    ("index", ".", "--stride", "0"), ("index", ".", "--stride", "nan"),
    ("index", ".", "--window", "0"), ("index", ".", "--window", "inf"),
    ("search", "vault", "-k", "0"), ("search", "vault", "--pad", "-20"), ("search", "vault", "--pad", "nan"),
    ("search", "vault", "--after", "-1"),
    ("eval", "-k", "-1"), ("probe", "-k", "0"), ("cut", "--fps", "inf"),
    ("locate", "-q", "vault", "--fps", "0"), ("locate", "-q", "vault", "--duration", "0"),
    ("locate", "-q", "vault", "-k", "0")])
def test_a_number_that_makes_no_sense_is_refused(tmp_path, args):
    """`--stride 0` would cut the first segment for ever."""
    result = _mm(tmp_path / "mm_data", *args)
    assert result.exit_code == 2 and f"Invalid value for '{args[-2]}'" in result.output


def test_a_backend_that_does_not_exist_is_refused_by_name(tmp_path):
    result = _mm(tmp_path / "mm_data", "search", "kong vault", "--backend", "siglipp")
    assert result.exit_code == 2 and isinstance(result.exception, SystemExit)
    assert "unknown embedding backend: 'siglipp'" in result.output


@requires_ffmpeg
def test_cut_goes_on_past_projects_it_cannot_read(tmp_path, synthetic_video):
    """A project cut off while it was copied, one whose video is gone and one
    whose video is not a video, then a good one."""
    (tmp_path / "text.mp4").write_text("not a video")
    projects = {"broken": "{version: 2, mediaFileN",
                "gone": "{mediaFileName: 'gone.mp4', cutSegments: [{start: 1, end: 2}]}",
                "unreadable": "{mediaFileName: 'text.mp4', cutSegments: [{start: 1, end: 2}]}",
                "good": "{mediaFileName: 'archive/test_video.mp4', cutSegments: [{start: 1, end: 2}]}"}
    for name, text in projects.items():
        (tmp_path / f"{name}.llc").write_text(text)
    result = _mm(tmp_path / "mm_data", "cut", *(str(tmp_path / f"{n}.llc") for n in projects),
                 "-o", str(tmp_path / "clips"))
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit), result.exception
    assert len(list((tmp_path / "clips").iterdir())) == 1
    assert "Error: 3 file(s) not written:" in result.output
    for name in ("broken", "gone", "unreadable"):
        assert f"failed: {tmp_path / name}.llc: " in result.output


def _captioned(tmp_path, synthetic_video):
    data_dir = _indexed(tmp_path, synthetic_video)
    result = _mm(data_dir, "caption", str(synthetic_video.parent), "--model", "mock",
                 "--backend", "mock")
    assert result.exit_code == 0, result.output
    return data_dir


def _search_state(data_dir):
    """What the caption half of a search reads: each segment's text."""
    from moment_miner.store import SegmentStore

    return {(s["path"], s["t0"]): s["text"] for s in SegmentStore(data_dir, "mock").segments()}


@requires_ffmpeg
def test_a_reindex_keeps_the_stored_captions(tmp_path, synthetic_video):
    data_dir = _captioned(tmp_path, synthetic_video)
    before = _search_state(data_dir)
    assert all("mock caption" in text for text in before.values())

    result = _mm(data_dir, "index", str(synthetic_video.parent), "--backend", "mock",
                 "--no-asr", "--no-estimate", "--reindex")
    assert result.exit_code == 0, result.output
    assert _search_state(data_dir) == before


def test_nothing_is_said_about_a_video_that_this_container_did_not_get(monkeypatch):
    """Docker makes /videos/home for a mount at /videos/home/me, on its own disk."""
    from moment_miner.cli import _is_mounted

    assert _is_mounted("/videos/home/a.mp4")
    monkeypatch.setenv("MM_HOST_PATHS", "/videos=/")
    assert not _is_mounted("/videos/home/a.mp4")


@requires_ffmpeg
def test_a_search_says_which_files_are_not_those_it_knows(tmp_path, synthetic_video):
    def search(query):
        result = CliRunner().invoke(main, [
            "--data-dir", str(tmp_path / "data"), "search", query, "--backend", "mock"])
        assert result.exit_code == 0, result.output
        return result.stderr

    def index(*args):
        assert CliRunner().invoke(main, [
            "--data-dir", str(tmp_path / "data"), "index", str(synthetic_video.parent),
            "--backend", "mock", "--no-asr", "--no-estimate", *args]).exit_code == 0

    index()
    assert "mm index" not in search("one")
    away = synthetic_video.parent.rename(tmp_path / "unplugged")
    assert f"not there: {synthetic_video}: plug in the drive, or `mm index`" in search("two")
    away.rename(synthetic_video.parent)
    record_again(synthetic_video)
    replaced = f"replaced by another file since the index was made: {synthetic_video}: "
    assert replaced in search("three")
    index("--max-duration", "5")
    assert replaced in search("four")


@requires_ffmpeg
def test_a_renamed_video_keeps_its_captions_in_search(tmp_path, synthetic_video):
    import subprocess

    # A second video, because a folder whose every video is gone counts as
    # another mount and nothing of it is removed.
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=duration=4:size=320x240:rate=15", "-c:v", "libx264",
                    str(synthetic_video.with_name("other.mp4"))], check=True)
    data_dir = _captioned(tmp_path, synthetic_video)
    before = _search_state(data_dir)
    renamed = synthetic_video.with_name("renamed.mp4")
    synthetic_video.rename(renamed)

    result = _mm(data_dir, "index", str(renamed.parent), "--backend", "mock",
                 "--no-asr", "--no-estimate")
    assert result.exit_code == 0, result.output
    assert f"found again: {renamed} (was {synthetic_video})" in result.output
    path = {str(synthetic_video): str(renamed)}
    assert _search_state(data_dir) == {(path.get(p, p), t0): text for (p, t0), text in before.items()}


@requires_ffmpeg
@pytest.mark.parametrize("killed_in", [None, "moment_miner.store.SegmentStore.move",
                                       "moment_miner.manifest.Manifest.take_over"])
def test_a_video_that_is_moved_back_gets_its_segments_back(
        tmp_path, synthetic_video, monkeypatch, killed_in):
    data_dir, there, away = tmp_path / "data", tmp_path / "v", tmp_path / "n"
    there.mkdir(), away.mkdir()
    index = lambda folder: _mm(data_dir, "index", str(folder), "--backend", "mock", "--no-asr",
                               "--no-estimate").output
    # A second video, because a folder whose every video is gone may be a drive that is away.
    (there / "b.mp4").write_bytes(synthetic_video.read_bytes() + b"b")
    first = synthetic_video.rename(there / "a.mp4")
    assert "'indexed': 2" in index(there)
    second = first.rename(away / "a.mp4")
    assert f"found again: {second} (was {first})" in index(away)
    second.rename(first)
    if killed_in:
        def killed(*args):
            raise KeyboardInterrupt
        with monkeypatch.context() as m:
            m.setattr(killed_in, killed)
            assert "found again" not in index(there)
    back = index(there)
    assert f"found again: {first} (was {second})" in back and "'indexed': 0" in back
    assert set(_paths_in(data_dir, "mock")) == {str(first), str(there / "b.mp4")}
    # What prune then removes takes nothing from it.
    assert "removed: 1 video(s)" in _mm(data_dir, "prune", "--yes").output
    assert "'indexed': 0" in index(there)
    assert set(_paths_in(data_dir, "mock")) == {str(first), str(there / "b.mp4")}


@requires_ffmpeg
def test_a_video_whose_removal_was_killed_is_indexed_when_it_is_back(
        tmp_path, synthetic_video, monkeypatch):
    data_dir, folder = tmp_path / "data", synthetic_video.parent
    synthetic_video.with_name("b.mp4").write_bytes(synthetic_video.read_bytes() + b"b")
    index = lambda: _mm(data_dir, "index", str(folder), "--backend", "mock", "--no-asr",
                        "--no-estimate")
    assert "'indexed': 2" in index().output
    before = _paths_in(data_dir, "mock")
    synthetic_video.rename(tmp_path / "away.mp4")
    with monkeypatch.context() as m:
        def killed(*args):
            raise KeyboardInterrupt
        m.setattr("moment_miner.manifest.Manifest.forget", killed)
        assert index().exit_code == 1
    assert len(set(_paths_in(data_dir, "mock"))) == 1
    (tmp_path / "away.mp4").rename(synthetic_video)
    assert "'indexed': 1" in index().output
    assert _paths_in(data_dir, "mock") == before


@requires_ffmpeg
def test_another_drive_with_a_copy_of_one_video_does_not_empty_the_index(tmp_path, synthetic_video):
    other = synthetic_video.with_name("other.mp4")
    other.write_bytes(synthetic_video.read_bytes() + b"more")
    index = ("index", str(synthetic_video.parent), "--backend", "mock", "--no-asr", "--no-estimate")
    assert _mm(tmp_path / "data", *index).exit_code == 0
    other.unlink()
    copy = synthetic_video.rename(synthetic_video.with_name("copy.mp4"))
    output = _mm(tmp_path / "data", *index).output
    assert f"found again: {copy}" in output and "kept: all 1 indexed video(s)" in output
    assert f"kept: 1 video(s) in {synthetic_video.parent}" in _mm(tmp_path / "data", *index).output
    assert Manifest(tmp_path / "data" / "manifest.db").paths() == [str(copy), str(other)]
    other.write_bytes(copy.read_bytes() + b"more")
    assert "kept" not in _mm(tmp_path / "data", *index).output


@requires_ffmpeg
def test_after_a_no_there_is_nothing_to_estimate(tmp_path, synthetic_video):
    data_dir = _indexed(tmp_path, synthetic_video)
    no = CliRunner().invoke(main, ["--data-dir", str(data_dir), "index", str(synthetic_video.parent),
                                   "--backend", "mock", "--no-asr", "--window", "4"], input="n\n")
    assert "left as is: 1 video(s)" in no.output and "unavailable" not in no.output, no.output


@requires_ffmpeg
def test_a_model_is_loaded_only_when_there_is_something_to_index(
        tmp_path, synthetic_video, monkeypatch):
    from moment_miner import embeddings

    def index(*options):
        return _mm(data_dir, "index", str(synthetic_video.parent), "--backend", "mock", "--no-asr",
                   *options)

    def offline(name):
        raise OSError("couldn't connect to huggingface.co")

    data_dir, loaded = _indexed(tmp_path, synthetic_video), embeddings.get_backend
    monkeypatch.setattr("moment_miner.embeddings.get_backend", offline)
    renamed = synthetic_video.rename(synthetic_video.with_name("renamed.mp4"))
    again = index()
    assert again.exit_code == 0 and f"found again: {renamed}" in again.output, again.output
    new = renamed.parent / "new.mp4"
    new.write_bytes(renamed.read_bytes() + b"n")
    assert isinstance(index().exception, OSError)
    # Once its length is known, one that --max-duration leaves out needs no model either.
    with monkeypatch.context() as m:
        m.setattr("moment_miner.embeddings.get_backend", loaded)
        assert "'too_long': 1" in index("--max-duration", "5", "--no-estimate").output
    left_out = index("--max-duration", "5")
    assert left_out.exit_code == 0 and "'too_long': 1" in left_out.output, left_out.output


@requires_ffmpeg
def test_a_moved_video_is_not_embedded_again_by_any_model(tmp_path, synthetic_video, monkeypatch):
    from moment_miner.embeddings.mock import MockBackend
    from moment_miner.store import SegmentStore

    def index(folder, *options):
        result = _mm(data_dir, "index", str(folder), "--backend", "mock", "--no-asr", *options)
        assert result.exit_code == 0, result.output
        return result.output

    def rows(model="mock"):
        table = SegmentStore(data_dir, model).table.search().limit(100).to_list()
        return {(r["path"], r["t0"]): (r["id"], r["text"], tuple(r["vector"])) for r in table}

    def at(place, before):
        return {(str(place), t0): row for (_, t0), row in before.items()}

    data_dir = _captioned(tmp_path, synthetic_video)
    monkeypatch.setattr(MockBackend, "name", "other")
    index(synthetic_video.parent, "--yes")
    before, others = rows(), rows("other")
    monkeypatch.undo()
    embed = MockBackend.embed_frames
    monkeypatch.setattr(MockBackend, "embed_frames", None)

    # Every video of the folder has moved, which is no other mount.
    sub = synthetic_video.parent / "it's june"
    sub.mkdir()
    moved = synthetic_video.rename(sub / "a.mp4")
    output = index(synthetic_video.parent)
    assert f"found again: {moved} (was {synthetic_video})" in output and "kept: all" not in output
    assert rows() == at(moved, before) and rows("other") == at(moved, others)
    assert Manifest(data_dir / "manifest.db").paths() == [str(moved)]
    assert "found again" not in index(synthetic_video.parent)

    # Stopped once the segments had their new path.
    again = moved.rename(sub / "b.mp4")
    with monkeypatch.context() as m:
        m.setattr(Manifest, "take_over", lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
        _mm(data_dir, "index", str(sub), "--backend", "mock", "--no-asr")
    assert f"found again: {again} (was {moved})" in index(sub)
    assert rows() == at(again, before)

    # Stopped again, and then the old name is back.
    back = again.rename(sub / "c.mp4")
    with monkeypatch.context() as m:
        m.setattr(Manifest, "take_over", lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
        _mm(data_dir, "index", str(sub), "--backend", "mock", "--no-asr")
    back.rename(again)
    with monkeypatch.context() as m:
        m.setattr(MockBackend, "embed_frames", embed)
        assert f"removed: {back}" in index(sub)
    assert rows() == at(again, before)

    # To a folder of its own: what is indexed elsewhere can be on a drive that is away.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    there = again.rename(elsewhere / "b.mp4")
    index(elsewhere)
    assert rows() == at(there, before)
    there.rename(again)
    assert "'unchanged': 1" in index(sub)

    monkeypatch.undo()
    again.rename(moved)
    assert "'indexed': 1" in index(sub, "--reindex") and rows() == at(moved, before)


@requires_ffmpeg
def test_a_video_moved_to_the_name_of_another_replaces_its_segments(tmp_path, synthetic_video):
    import subprocess

    other = synthetic_video.with_name("other.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=duration=20:size=320x240:rate=15", "-c:v", "libx264", str(other)], check=True)
    data_dir = _captioned(tmp_path, synthetic_video)
    before = _search_state(data_dir)
    synthetic_video.replace(other)
    assert "'indexed': 0" in _mm(data_dir, "index", str(other.parent), "--backend", "mock", "--no-asr").output
    assert _search_state(data_dir) == {(str(other), t0): text for (p, t0), text in before.items()
                                       if p == str(synthetic_video)}


@requires_ffmpeg
@pytest.mark.parametrize("gone", [True, False])
def test_a_copy_that_leaves_unindexed_takes_nothing_from_a_drive_that_is_away(
        tmp_path, synthetic_video, gone):
    data_dir = _captioned(tmp_path, synthetic_video)
    before = _search_state(data_dir)
    laptop = tmp_path / "laptop"
    laptop.mkdir()
    copy = Path(shutil.copy2(synthetic_video, laptop))
    index = ("index", str(laptop), "--backend", "mock", "--no-asr")
    assert "'too_long': 1" in _mm(data_dir, *index, "--max-duration", "1").output
    synthetic_video.parent.rename(tmp_path / "away")
    if gone:
        copy.unlink()
    result = _mm(data_dir, *index, *(() if gone else ("--skip", copy.name)))
    assert result.exit_code == 0 and "found again" not in result.output, result.output
    assert _search_state(data_dir) == before


@requires_unix
@requires_ffmpeg
def test_copies_that_move_together_keep_their_segments(tmp_path, synthetic_video):
    from moment_miner.store import SegmentStore

    def index():
        result = _mm(data_dir, "index", str(folder), "--backend", "mock", "--no-asr")
        assert result.exit_code == 0, result.output
        return result.output

    data_dir, folder = _captioned(tmp_path, synthetic_video), synthetic_video.parent
    texts = sorted(_search_state(data_dir).values())
    shutil.copy2(synthetic_video, folder / "b.mp4")
    index()
    sub = folder / "sub"
    sub.mkdir()
    for video in list(folder.glob("*.mp4")):
        video.rename(sub / video.name)
    output = index()
    assert "'indexed': 0" in output and "kept: all" not in output

    # The old name still opens the files.
    moved = sub.rename(folder / "moved")
    sub.symlink_to(moved)
    assert "'indexed': 0" in index()
    assert Manifest(data_dir / "manifest.db").paths() == sorted(map(str, moved.iterdir()))
    assert sorted(_search_state(data_dir).values()) == texts

    # Stopped while it forgot them: indexed still, but without segments.
    for video in moved.iterdir():
        SegmentStore(data_dir, "mock").delete_path(str(video))
        video.rename(folder / video.name)
    assert "found again" not in index()
    assert sorted(_search_state(data_dir).values()) == texts


@requires_ffmpeg
def test_an_index_made_again_takes_the_captions_already_bought(tmp_path, synthetic_video):
    import shutil

    data_dir = _captioned(tmp_path, synthetic_video)
    before = _search_state(data_dir)
    # Closes the databases of the runs above: Windows deletes no open file.
    gc.collect()
    shutil.rmtree(data_dir / "lance")
    (data_dir / "manifest.db").unlink()

    result = _mm(data_dir, "index", str(synthetic_video.parent), "--backend", "mock",
                 "--no-asr", "--no-estimate")
    assert result.exit_code == 0, result.output
    assert _search_state(data_dir) == before


@requires_ffmpeg
def test_going_back_to_a_model_embeds_nothing_and_takes_the_new_captions(tmp_path, synthetic_video,
                                                                          monkeypatch):
    from moment_miner.embeddings.mock import MockBackend
    from moment_miner.store import SegmentStore

    index = ("index", str(synthetic_video.parent), "--backend", "mock", "--no-asr", "--no-estimate")
    data_dir = _indexed(tmp_path, synthetic_video)
    with monkeypatch.context() as other:
        other.setattr(MockBackend, "name", "other")
        assert "'indexed': 1" in _mm(data_dir, *index, "--yes").output
    result = _mm(data_dir, "caption", str(synthetic_video.parent), "--model", "mock",
                 "--backend", "other")
    assert result.exit_code == 0, result.output

    result = _mm(data_dir, *index)
    assert result.exit_code == 0, result.output
    assert "'indexed': 0" in result.output
    assert "refreshed: 2 segment(s) indexed earlier" in result.output
    assert all("mock caption" in s["text"] for s in SegmentStore(data_dir, "mock").segments())
    assert "refreshed:" not in _mm(data_dir, *index).output


@requires_ffmpeg
def test_index_asks_before_it_indexes_videos_again_for_another_model(tmp_path, synthetic_video,
                                                                      monkeypatch):
    from moment_miner.embeddings.mock import MockBackend
    from moment_miner.store import SegmentStore

    def index(answer, *options):
        return CliRunner().invoke(main, ["--data-dir", str(data_dir), "index", str(folder), "--backend",
                                         "mock", "--no-asr", *options], input=answer)

    data_dir = _indexed(tmp_path, synthetic_video)
    folder = synthetic_video.parent
    first = SegmentStore(data_dir, "mock").segments()
    monkeypatch.setattr(MockBackend, "name", "other")

    unanswered = index("")
    assert unanswered.exit_code == 1
    assert "1 video(s) need indexing again (not indexed with other yet)\n" in unanswered.output
    assert "\nError: no answer, so nothing was indexed; --yes" in unanswered.output
    assert re.search(r"Index these 1 video\(s\) again, ~\d+\.\d min\?", unanswered.output)
    assert SegmentStore(data_dir, "other").count() == 0

    # A new video needs no question.
    shutil.copy(synthetic_video, folder / "new.mp4")
    with open(folder / "new.mp4", "ab") as f:
        f.write(b"other content")
    no = index("n\n")
    assert no.exit_code == 0, no.output
    assert "'indexed': 1" in no.output
    assert {s["path"] for s in SegmentStore(data_dir, "other").segments()} == {str(folder / "new.mp4")}

    # Left out of the run by --max-duration, so there is nothing to ask.
    assert "Index these" not in index("", "--max-duration", "1").output

    yes = index("y\n", "--no-estimate")
    assert "Index these 1 video(s) again? No" in yes.output
    assert "'indexed': 1" in yes.output
    assert len(SegmentStore(data_dir, "other").segments()) == 2 * len(first)
    assert SegmentStore(data_dir, "mock").segments() == first
    assert "Index these" not in index("").output
    assert ("(settings differ: win 8.0 -> 4.0), which replaces the segments they have"
            in index("", "--window", "4").output)

    # The first model's segments are of the file as it was before this change.
    record_again(synthetic_video)
    assert "'indexed': 1" in index("").output
    monkeypatch.setattr(MockBackend, "name", "mock")
    shutil.move(folder / "new.mp4", tmp_path / "new.mp4")
    changed = index("")
    assert "'indexed': 1" in changed.output and "Index these" not in changed.output


@requires_ffmpeg
def test_a_no_leaves_the_segments_as_they_are_beside_a_new_copy_or_another_models_failure(
        tmp_path, synthetic_video):
    from moment_miner.manifest import Manifest
    from moment_miner.store import SegmentStore

    def index(answer, *options):
        return CliRunner().invoke(main, ["--data-dir", str(data_dir), "index", str(folder), "--backend",
                                         "mock", "--no-asr", "--no-estimate", *options], input=answer)

    data_dir = _indexed(tmp_path, synthetic_video)
    folder = synthetic_video.parent
    first = SegmentStore(data_dir, "mock").segments()

    # Identical files share their segments, so indexing the copy would replace them.
    shutil.copy(synthetic_video, folder / "copy.mp4")
    no = index("n\n", "--window", "4")
    assert "left as is: 2 video(s)" in no.output and "'indexed': 0" in no.output
    assert SegmentStore(data_dir, "mock").segments() == first
    (folder / "copy.mp4").unlink()

    # Nor does a run that failed.
    manifest = Manifest(data_dir / "manifest.db")
    manifest.mark_error(str(synthetic_video), "cannot be read", "mock")
    no = index("n\n", "--window", "4")
    assert "(settings differ: win 8.0 -> 4.0), which replaces the segments they have" in no.output
    assert SegmentStore(data_dir, "mock").segments() == first


@requires_ffmpeg
@pytest.mark.parametrize("fails_at", ["reading", "writing"])
def test_a_model_that_fails_is_tried_again_unasked_and_costs_no_other_its_index(
        tmp_path, synthetic_video, monkeypatch, fails_at):
    from moment_miner.embeddings.mock import MockBackend
    from moment_miner.store import SegmentStore

    class Second(MockBackend):
        name = "second"

    def fail(*_):
        raise MemoryError("the graphics card is full")

    def index(*options):
        return CliRunner().invoke(main, ["--data-dir", str(data_dir), "index", str(synthetic_video.parent),
                                         "--no-asr", "--no-estimate", *options], input="")

    def errors():
        result = CliRunner().invoke(main, ["--data-dir", str(data_dir), "status", "--errors"])
        assert "done: 1 videos" in result.output
        return "failed with second: MemoryError: the graphics card is full" in result.output

    data_dir = _indexed(tmp_path, synthetic_video)
    monkeypatch.setattr("moment_miner.embeddings.backend_class",
                        lambda name: Second if name == "second" else MockBackend)
    broken = (Second, "embed_segment") if fails_at == "reading" else (SegmentStore, "add")
    for options in (), ("--reindex",):
        with monkeypatch.context() as m:
            m.setattr(*broken, fail)
            failed = index("--backend", "second", "--yes", *options)
        assert failed.exit_code == 1 and "1 video(s) could not be read" in failed.output
        assert errors()
        assert "'indexed': 0" in (first := index("--backend", "mock")).output and first.exit_code == 0
        if options and fails_at == "reading":  # It still holds the segments to be replaced.
            bought = _mm(data_dir, "caption", str(synthetic_video.parent), "--backend", "second",
                         "--model", "mock")
            assert "waits for `mm index`" in bought.output and "'captioned': 0" in bought.output
        again = index("--backend", "second")
        assert again.exit_code == 0 and "'indexed': 1" in again.output, again.output
        assert "failed last time (MemoryError" in again.output and not errors()


@requires_ffmpeg
def test_a_video_whose_segments_were_being_replaced_is_indexed_again_without_a_question(
        tmp_path, synthetic_video, monkeypatch):
    from moment_miner.store import SegmentStore

    def index(*options):
        return CliRunner().invoke(main, ["--data-dir", str(data_dir), "index", str(synthetic_video.parent),
                                         "--backend", "mock", "--no-asr", "--no-estimate", *options], input="")

    def stop(*_):
        raise KeyboardInterrupt

    data_dir = _indexed(tmp_path, synthetic_video)
    with monkeypatch.context() as m:
        m.setattr(SegmentStore, "add", stop)
        assert index("--window", "4", "--yes").exit_code == 1
    assert SegmentStore(data_dir, "mock").count() == 0
    resumed = index("--window", "4")
    assert resumed.exit_code == 0 and "'indexed': 1" in resumed.output, resumed.output


@pytest.fixture
def speech(tmp_path, synthetic_video, silent_video, monkeypatch):
    """`mm` over videos indexed and captioned without speech: `quiet.mp4`, in
    which nobody speaks, `silent.mp4`, which has no sound track, `words.mp4`
    and its copy `words2.mp4`. `says` holds what is heard in each, or raised,
    and `heard` what the last run transcribed. A new vector fails the run."""
    import subprocess

    import moment_miner.asr
    from moment_miner.embeddings.mock import MockBackend
    from moment_miner.store import SegmentStore

    data_dir, folder = tmp_path / "mm_data", synthetic_video.parent
    synthetic_video.rename(folder / "words.mp4")
    shutil.copy(folder / "words.mp4", folder / "words2.mp4")
    silent_video.rename(folder / "silent.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(folder / "words.mp4"), "-t", "5",
                    str(folder / "quiet.mp4")], check=True, capture_output=True)

    class Speech:
        says = {"quiet.mp4": [], "words2.mp4": [(1.0, 9.0, "watch this")]}
        heard = []

        def mm(self, *args, answer=None):
            self.heard = []
            return CliRunner().invoke(main, ["--data-dir", str(data_dir), *args], input=answer)

        def index(self, *options, answer=None):
            return self.mm("index", str(folder), "--backend", "mock", "--no-estimate", *options,
                           answer=answer)

        def segments(self):
            rows = SegmentStore(data_dir, "mock").table.to_arrow().to_pylist()
            return sorted(rows, key=lambda s: s["id"])

        def vectors(self):
            return [(s["id"], s["vector"]) for s in self.segments()]

    run = Speech()

    def transcribe(path, model_size, language):
        run.heard.append(Path(path).name)
        run.language = language
        said = run.says[Path(path).name]
        if isinstance(said, BaseException):
            raise said
        return said

    def embed(*_):
        raise AssertionError("a vector was computed again")

    monkeypatch.setattr(moment_miner.asr, "transcribe", transcribe)
    assert run.index("--no-asr").exit_code == 0
    assert run.mm("caption", str(folder), "--model", "mock", "--backend", "mock").exit_code == 0
    monkeypatch.setattr(MockBackend, "embed_segment", embed)
    return run


@requires_ffmpeg
def test_speech_is_added_to_indexed_videos_without_a_new_vector(speech):
    before, vectors = speech.segments(), speech.vectors()
    assert "indexed without speech: 3 of the done videos" in speech.mm("status").output

    added = speech.index(answer="y\n")
    assert added.exit_code == 0, added.output
    # Identical files share their speech, and a file without sound has none.
    assert "indexed without speech: 2 video(s), 0.2 min of video" in added.output
    # Half a minute for each, however short it is.
    assert "Add their speech? It takes about 1 min on a laptop's CPU" in added.output
    assert sorted(speech.heard) == ["quiet.mp4", "words2.mp4"]
    assert ("speech: added to 1 video(s) indexed earlier, 1 without a spoken word, 0 failed"
            in added.output)
    assert "'indexed': 0, 'errors': 0" in added.output

    assert speech.vectors() == vectors
    for old, new in zip(before, speech.segments()):
        assert "mock caption" in old["text"]
        words = "watch this " if Path(new["path"]).name == "words2.mp4" else ""
        assert new["text"] == words + old["text"]
    assert "words2.mp4" in speech.mm("search", "watch", "--backend", "mock", "-k", "1").output

    again = speech.index()
    assert again.exit_code == 0 and "speech: " not in again.output
    assert "without speech" not in again.output
    assert speech.heard == []
    assert "without speech" not in speech.mm("status").output


@requires_ffmpeg
def test_the_speech_language_counts_for_new_and_for_indexed_videos(speech, tmp_path):
    pytest.importorskip("faster_whisper")
    wrong = speech.index("--speech-language", "bulgarian")
    assert wrong.exit_code == 2 and "'bulgarian' is no language code" in wrong.output
    assert speech.index("--yes", "--speech-language", "bg").exit_code == 0
    assert speech.heard and speech.language == "bg"
    # Its vectors fail here, but the speech is read before them.
    speech.index("--reindex", "--speech-language", "en")
    assert speech.heard and speech.language == "en"
    assert speech.index("--reindex").exit_code == 1 and speech.language is None
    profile = tmp_path / "norway.yaml"
    profile.write_text("index:\n  speech-language: no\n")
    speech.index("--reindex", "--profile", str(profile))
    assert speech.language == "no"


@requires_ffmpeg
def test_a_speech_language_does_not_need_the_speech_library_without_speech(speech, monkeypatch):
    def missing():
        raise ModuleNotFoundError("No module named 'faster_whisper'")

    monkeypatch.setattr("moment_miner.asr.languages", missing)
    done = speech.index("--no-asr", "--speech-language", "bg")
    assert done.exit_code == 0, done.output


@requires_ffmpeg
def test_index_asks_before_it_adds_speech(speech):
    no = speech.index(answer="n\n")
    assert no.exit_code == 0 and "left without speech: 2 video(s)" in no.output
    # Nobody can answer a run without a terminal; its new videos are still indexed.
    unanswered = speech.index(answer="")
    assert unanswered.exit_code == 0, unanswered.output
    assert "no answer counts as no; --yes adds the speech without asking" in unanswered.output
    assert "left without speech: 2 video(s)" in unanswered.output and "done:" in unanswered.output
    for options in (("--no-asr",), ("--max-duration", "1")):
        assert "without speech" not in speech.index(*options).output
    assert speech.heard == []
    assert "speech: added to 1 video(s)" in speech.index("--yes").output


def test_ctrl_c_at_a_question_ends_the_run_also_where_no_answer_counts_as_no(monkeypatch):
    def interrupted(_):
        raise KeyboardInterrupt

    monkeypatch.setattr("click.termui.visible_prompt_func", interrupted)
    with pytest.raises(click.ClickException):
        _confirm("Go on?", "", unanswered_is_no=True)


@requires_ffmpeg
def test_a_speech_pass_that_is_stopped_or_fails_goes_on_in_the_next_run(speech):
    vectors, words = speech.vectors(), speech.says["words2.mp4"]
    speech.says["quiet.mp4"] = [(0.0, 5.0, "psst")]
    speech.says["words2.mp4"] = KeyboardInterrupt()
    assert speech.index("--yes").exit_code == 1
    speech.says["words2.mp4"] = RuntimeError("no memory")
    failed = speech.index("--yes")
    assert failed.exit_code == 1 and "ERROR: no memory" in failed.output
    assert "the speech of 1 video(s) could not be read" in failed.output
    assert "added to 0 video(s) indexed earlier, 0 without a spoken word, 1 failed" in failed.output
    speech.says["words2.mp4"] = words
    # Unasked: the run that failed was to add it.
    assert speech.index().exit_code == 0
    assert speech.heard == ["words2.mp4"]
    said = {Path(s["path"]).name: s["text"].partition("mock caption")[0] for s in speech.segments()}
    assert said == {"quiet.mp4": "psst ", "silent.mp4": "", "words2.mp4": "watch this "}
    assert speech.vectors() == vectors


@requires_ffmpeg
def test_a_drive_that_drops_out_stops_the_speech_pass(speech, tmp_path, monkeypatch):
    import moment_miner.asr

    folder = Path(speech.segments()[0]["path"]).parent

    def unplugged(*_, **__):
        folder.rename(tmp_path / "unplugged")
        raise FileNotFoundError("No such file or directory")

    monkeypatch.setattr(moment_miner.asr, "transcribe", unplugged)
    result = speech.index("--yes")
    assert result.exit_code == 1 and "is the drive still connected?" in result.output
    assert "1 failed" not in result.output and "speech of" not in result.output


@requires_ffmpeg
def test_failed_speech_is_tried_again_unasked_also_with_a_copy(speech, tmp_path):
    from moment_miner.indexer import index_settings

    speech.says["words2.mp4"] = RuntimeError("no memory")
    assert speech.index("--yes").exit_code == 1
    video = next(Path(s["path"]) for s in speech.segments() if s["path"].endswith("words2.mp4"))
    assert "words2.mp4: indexed without speech: RuntimeError: no memory" in speech.mm(
        "status", "--errors").output
    # A copy holds the same content, so its segments need no new vector here.
    copy = video.with_name("z_copy.mp4")
    shutil.copy(video, copy)
    manifest = Manifest(tmp_path / "mm_data" / "manifest.db")
    manifest.scan(video.parent)
    manifest.mark_done(str(copy), 10.0, index_settings("mock", 8.0, 4.0))
    speech.says["words2.mp4"] = [(1.0, 9.0, "watch this")]
    again = speech.index(answer="")
    assert again.exit_code == 0 and speech.heard == ["words2.mp4"], again.output


@requires_unix
@requires_ffmpeg
def test_speech_leaves_a_caption_in_search_whose_captions_db_is_gone(speech, tmp_path):
    before = {s["id"]: s["text"] for s in speech.segments() if s["path"].endswith("words2.mp4")}
    (tmp_path / "mm_data" / "captions.db").unlink()
    assert "added to 1 video(s)" in speech.index("--yes").output
    after = {s["id"]: s["text"] for s in speech.segments() if s["id"] in before}
    assert after == {i: f"watch this {text}" for i, text in before.items()}


@requires_ffmpeg
def test_speech_reaches_the_segments_that_a_copy_in_another_folder_holds(tmp_path, synthetic_video,
                                                                         monkeypatch):
    import moment_miner.asr
    from moment_miner.store import SegmentStore

    copy = tmp_path / "other" / "copy.mp4"
    copy.parent.mkdir()
    shutil.copy(synthetic_video, copy)
    data_dir = _indexed(tmp_path, synthetic_video)
    index = ("--backend", "mock", "--no-estimate")
    assert "'indexed': 1" in _mm(data_dir, "index", str(copy.parent), *index, "--no-asr").output

    monkeypatch.setattr(moment_miner.asr, "transcribe", lambda *_, **__: [(0.0, 10.0, "watch this")])
    assert "added to 1 video(s)" in _mm(data_dir, "index", str(synthetic_video.parent), *index, "--yes").output
    segments = SegmentStore(data_dir, "mock").segments()
    assert {(s["path"], s["text"]) for s in segments} == {(str(copy), "watch this")}


@requires_ffmpeg
def test_captions_and_marks_reach_a_video_whose_segments_a_copy_elsewhere_holds(tmp_path,
                                                                                synthetic_video):
    from moment_miner.store import SegmentStore

    copy = tmp_path / "other" / "copy.mp4"
    copy.parent.mkdir()
    shutil.copy(synthetic_video, copy)
    data_dir = _indexed(tmp_path, synthetic_video)
    assert _mm(data_dir, "index", str(copy.parent), "--backend", "mock", "--no-asr",
               "--no-estimate").exit_code == 0
    # As on a computer that shows the tool one folder at a time.
    copy.rename(tmp_path / "not_mounted.mp4")
    folder, model = str(synthetic_video.parent), ("--model", "mock", "--backend", "mock")
    captioned = _mm(data_dir, "caption", folder, *model).output
    assert str(synthetic_video) in captioned and "'captioned': 2" in captioned
    assert "'videos': 1" in _mm(data_dir, "mark", str(synthetic_video), *model).output
    assert {s["path"] for s in SegmentStore(data_dir, "mock").segments()} == {str(copy)}


@requires_ffmpeg
def test_captions_and_marks_for_a_folder_without_an_indexed_video_are_refused(tmp_path,
                                                                              synthetic_video):
    data_dir = _indexed(tmp_path, synthetic_video)
    empty = tmp_path / "empty"
    empty.mkdir()
    for command in ("caption", "mark"):
        r = _mm(data_dir, command, str(empty), "--model", "mock", "--backend", "mock")
        assert r.exit_code == 1 and f"Error: no indexed video at {empty}: `mm index`" in r.output


@requires_ffmpeg
def test_an_answer_from_a_pipe_reaches_the_question_past_ffmpeg(tmp_path, synthetic_video):
    import subprocess
    import sys

    data_dir = _indexed(tmp_path, synthetic_video)
    # Not measured on this machine yet, so ffmpeg runs before the question.
    assert not (data_dir / "calibration.json").exists()
    run = subprocess.run(
        [sys.executable, "-m", "moment_miner.cli", "--data-dir", str(data_dir), "index",
         str(synthetic_video.parent), "--backend", "mock", "--no-asr", "--window", "4"],
        input="y\n", capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "'indexed': 1" in run.stdout


@requires_ffmpeg
def test_another_window_neither_shows_nor_replaces_the_captions_of_the_first(tmp_path, synthetic_video):
    from moment_miner.store import SegmentStore

    folder = str(synthetic_video.parent)
    index = ("index", folder, "--backend", "mock", "--no-asr", "--no-estimate")
    caption = ("caption", folder, "--model", "mock", "--backend", "mock")
    data_dir = _indexed(tmp_path, synthetic_video)

    def texts():
        return {s["id"]: s["text"] for s in SegmentStore(data_dir, "mock").segments()}

    assert "'captioned': 2" in _mm(data_dir, *caption).output
    first = texts()
    assert _mm(data_dir, *index, "--window", "4", "--stride", "2", "--yes").exit_code == 0
    assert set(texts()) & set(first) and set(texts().values()) == {""}
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("mock caption\n")
    probed = _mm(data_dir, "probe", str(prompts), "--backend", "mock")
    assert probed.exit_code == 1 and "no captions for the segments in the index" in probed.output

    refused = _mm(data_dir, *caption)
    assert refused.exit_code == 1
    assert "Error: set 'default' holds captions of another --window" in refused.output
    trial = _mm(data_dir, *caption, "--caption-set", "short")
    assert f"'captioned': {len(texts())}, 'reused': 0" in trial.output
    assert "no segment is captioned in every set" in _mm(
        data_dir, "caption-compare", "default", "short", "-o", str(tmp_path / "page")).output

    assert _mm(data_dir, *index, "--yes").exit_code == 0
    assert texts() == first


@requires_ffmpeg
def test_an_index_run_makes_no_caption_file(tmp_path, synthetic_video):
    assert not (_indexed(tmp_path, synthetic_video) / "captions.db").exists()


# cli spec rule 2: one name per option. These are the names it replaced.
RETIRED = {"--out", "--llc-dir", "--llc", "--top", "--caption"}
WRITES_RESULTS = {"search", "cut", "caption-compare", "caption-export", "locate", "shorten", "best",
                  "rotate-suggest", "overview"}


def test_every_option_has_one_name_for_one_thing():
    import click

    ctx = click.Context(main)
    for name in main.list_commands(ctx):
        cmd = main.get_command(ctx, name)
        opts = {p.name: p.opts for p in cmd.params if isinstance(p, click.Option)}
        used = {o for names in opts.values() for o in names}
        assert not used & RETIRED, (name, used & RETIRED)
        for param, names in opts.items():
            if param == "output":
                assert names == ["-o", "--output"], (name, names)
            if param in ("k", "top_k"):
                assert names == ["-k"], (name, names)
            if "labels" in param:
                assert names == ["--labels"], (name, names)
        if name in WRITES_RESULTS:
            assert opts.get("output") == ["-o", "--output"], name
        else:
            assert "output" not in opts, name


def _two_indexed(tmp_path):
    from moment_miner.manifest import Manifest
    folder = tmp_path / "footage"
    folder.mkdir()
    for name in ("a.mp4", "b.mp4"):
        (folder / name).write_bytes(b"x" * 64)
    m = Manifest(tmp_path / "data" / "manifest.db")
    m.scan(folder)
    _mark_all_done(m)
    return m, folder


def _mark_all_done(m):
    for row in m.pending():
        m.mark_done(row["path"], 10.0, {"win": 8.0, "stride": 4.0, "frames_per_window": 8,
                                        "frame_w": 456, "frame_h": 256, "backend": "mock"})


def _index_run(m, folder, data):
    """The names of the videos in the index and of those kept though they are missing."""
    from moment_miner.cli import _forget_missing
    kept = _forget_missing(m, m.scan(folder), data, folder)
    _mark_all_done(m)
    return {Path(p).name for p in m.paths()}, {Path(p).name for p in kept}


def test_a_deleted_video_is_forgotten_and_the_rest_stay(tmp_path):
    from moment_miner.cli import _forget_missing
    m, folder = _two_indexed(tmp_path)
    (folder / "a.mp4").unlink()
    counts = m.scan(folder)
    _forget_missing(m, counts, tmp_path / "data", folder)
    assert counts["removed"] == 1
    assert [r["path"] for r in m.conn.execute("SELECT path FROM videos")] == [
        str((folder / "b.mp4").resolve())]


@pytest.mark.parametrize("left", [[], ["deeper"]])
def test_the_videos_of_a_drive_in_the_folder_stay_while_it_is_away(tmp_path, capsys, left):
    from moment_miner.cli import _forget_missing
    m, folder = _two_indexed(tmp_path)
    drive = folder / "drive"
    for name in ("c.mp4", "deeper/d.mp4"):
        (drive / name).parent.mkdir(parents=True, exist_ok=True)
        (drive / name).write_bytes(name.encode() * 1000)
    m.scan(folder)
    _mark_all_done(m)
    (folder / "a.mp4").unlink()
    (drive / "c.mp4").unlink()
    if not left:
        shutil.rmtree(drive)
        drive.mkdir()
    counts = m.scan(folder)
    kept = _forget_missing(m, counts, tmp_path / "data", folder)
    names = {Path(p).name for p in m.paths()}
    if left:  # one video of it is there, so the other was deleted
        assert names == {"b.mp4", "d.mp4"} and counts["removed"] == 2 and not kept
    else:
        assert names == {"b.mp4", "c.mp4", "d.mp4"} and counts["removed"] == 1 and len(kept) == 2
        assert f"kept: 2 video(s) in {drive} are missing" in capsys.readouterr().out


@pytest.mark.parametrize("place", ["", "drive"])
def test_two_drives_take_turns_in_one_place(tmp_path, place):
    folder, m = tmp_path / "footage", Manifest(tmp_path / "data" / "manifest.db")
    here, everything = folder / place, {"a1.mp4", "a2.mp4", "b1.mp4", "b2.mp4"}
    here.mkdir(parents=True)
    for name in everything:
        (tmp_path / name[0]).mkdir(exist_ok=True)
        (tmp_path / name[0] / name).write_bytes(name.encode() * 1000)

    def run(drive):
        for f in list(here.iterdir()):
            f.rename(tmp_path / f.name[0] / f.name)
        for f in list((tmp_path / drive).iterdir()) if drive else ():
            f.rename(here / f.name)
        return _index_run(m, folder, tmp_path / "data")

    assert run("a") == ({"a1.mp4", "a2.mp4"}, set())
    for drive in ("b", "b", None, "b", "a", "a", "b"):
        others = {n for n in everything if n[0] != drive}
        assert run(drive) == (everything, others), drive
    (tmp_path / "a" / "a2.mp4").unlink()  # deleted while the drive was away
    (here / "b2.mp4").unlink()  # and one of the drive that is there
    assert run("b") == (everything - {"b2.mp4"}, {"a1.mp4", "a2.mp4"})
    assert run("a") == ({"a1.mp4", "b1.mp4"}, {"b1.mp4"})


def test_a_run_on_one_folder_of_a_drive_forgets_nothing_of_the_drive_before(tmp_path):
    m, folder = _two_indexed(tmp_path)
    drive, data = folder / "drive", tmp_path / "data"
    (drive / "day1").mkdir(parents=True)
    (drive / "c.mp4").write_bytes(b"c" * 1000)
    _index_run(m, folder, data)
    (drive / "c.mp4").rename(tmp_path / "c.mp4")
    (drive / "day1" / "new.mp4").write_bytes(b"new" * 1000)
    names = {"a.mp4", "b.mp4", "c.mp4", "new.mp4"}
    assert _index_run(m, folder, data) == (names, {"c.mp4"})
    assert _index_run(m, drive / "day1", data) == (names, set())
    assert _index_run(m, folder, data) == (names, {"c.mp4"})


@requires_permissions
def test_a_drive_that_cannot_be_read_for_one_run_is_still_away(tmp_path):
    m, folder = _two_indexed(tmp_path)
    drive = folder / "drive"
    drive.mkdir()
    for name in ("c.mp4", "d.mp4"):
        (drive / name).write_bytes(name.encode() * 1000)
    _index_run(m, folder, tmp_path / "data")
    for name in ("c.mp4", "d.mp4"):
        (drive / name).rename(tmp_path / name)
    (drive / "new.mp4").write_bytes(b"new" * 1000)
    for mode in (0o755, 0o000, 0o755):
        drive.chmod(mode)
        try:
            names, _ = _index_run(m, folder, tmp_path / "data")
        finally:
            drive.chmod(0o755)
        assert names == {"a.mp4", "b.mp4", "c.mp4", "d.mp4", "new.mp4"}


def test_another_card_with_a_file_of_the_same_name_is_not_the_card_before(tmp_path):
    m, folder = _two_indexed(tmp_path)
    card = folder / "card"
    card.mkdir()
    for name in ("1.mp4", "2.mp4"):
        (card / name).write_bytes(name.encode() * 1000)
    _index_run(m, folder, tmp_path / "data")
    (card / "2.mp4").unlink()
    (card / "1.mp4").write_bytes(b"another" * 1000)
    for _ in range(2):
        assert _index_run(m, folder, tmp_path / "data")[1] == {"2.mp4"}


def test_a_file_that_cannot_be_read_is_no_sign_of_the_drive_before(tmp_path):
    from moment_miner.cli import _forget_missing
    m, folder = _two_indexed(tmp_path)
    card = folder / "card"
    card.mkdir()
    for name in ("1.mp4", "2.mp4"):
        (card / name).write_bytes(name.encode() * 1000)
    _index_run(m, folder, tmp_path / "data")
    for name in ("1.mp4", "2.mp4"):
        (card / name).unlink()
    for damaged in (False, True):  # with nothing there, then with another file that cannot be opened
        counts = m.scan(folder)
        if damaged:
            (card / "1.mp4").write_bytes(b"other")
            counts["missing"].remove(str(card / "1.mp4"))
        _forget_missing(m, counts, tmp_path / "data", folder, {str(card / "1.mp4"): "no"} if damaged else {})
        assert len(m.paths()) == 4 and len(m.kept_missing()) == 2


@requires_unix
def test_a_drive_that_was_kept_and_is_now_a_link_is_not_kept_on(tmp_path):
    m, folder = _two_indexed(tmp_path)
    (folder / "day1").mkdir()
    (folder / "day1" / "c.mp4").write_bytes(b"c" * 1000)
    _index_run(m, folder, tmp_path / "data")
    (folder / "day1").rename(tmp_path / "day1")
    assert _index_run(m, folder, tmp_path / "data")[1] == {"c.mp4"}
    (folder / "day1").symlink_to(tmp_path / "day1")
    assert _index_run(m, folder, tmp_path / "data") == ({"a.mp4", "b.mp4"}, set())


@requires_ffmpeg
def test_a_renamed_folder_leaves_nothing_behind_after_a_run_that_was_stopped(
        tmp_path, synthetic_video, monkeypatch):
    data_dir, folder = tmp_path / "data", synthetic_video.parent
    index = ("index", str(folder), "--backend", "mock", "--no-asr", "--no-estimate")
    (folder / "day1").mkdir()
    synthetic_video.rename(folder / "day1" / "a.mp4")
    (folder / "b.mp4").write_bytes((folder / "day1" / "a.mp4").read_bytes() + b"more")
    assert _mm(data_dir, *index).exit_code == 0
    (folder / "day1").rename(folder / "day2")
    with monkeypatch.context() as patch:
        patch.setattr("moment_miner.store.SegmentStore.move", None)  # stopped in the middle of the move
        assert _mm(data_dir, *index).exit_code == 1
    output = _mm(data_dir, *index).output
    assert "found again" in output and "kept" not in output and "'indexed': 0" in output, output
    assert Manifest(data_dir / "manifest.db").paths() == [str(folder / "b.mp4"), str(folder / "day2" / "a.mp4")]


def test_what_was_never_indexed_is_not_kept_for_a_folder_that_got_another_name(tmp_path):
    from moment_miner.cli import _forget_missing
    m, folder = _two_indexed(tmp_path)
    (folder / "day1").mkdir()
    (folder / "day1" / "broken.mp4").write_bytes(b"c" * 1000)
    m.scan(folder)
    (folder / "day1").rename(folder / "day2")
    counts = m.scan(folder)
    assert not _forget_missing(m, counts, tmp_path / "data", folder)
    assert m.paths(folder / "day1") == [] and len(m.paths()) == 3


@requires_ffmpeg
def test_a_drive_whose_files_another_one_holds_too_stays_while_it_is_away(tmp_path, synthetic_video):
    data_dir, folder = tmp_path / "data", synthetic_video.parent
    index = ("index", str(folder), "--backend", "mock", "--no-asr", "--no-estimate")
    for drive in ("backup", "main"):
        (folder / drive).mkdir()
        shutil.copy2(synthetic_video, folder / drive / "a.mp4")
        assert _mm(data_dir, *index).exit_code == 0
    synthetic_video.unlink()
    assert _mm(data_dir, *index).exit_code == 0
    for away in ("main", "backup", "main"):
        (folder / away).rename(tmp_path / away)
        output = _mm(data_dir, *index).output
        assert f"kept: 1 video(s) in {folder / away}" in output and "'indexed': 0" in output, output
        assert set(_paths_in(data_dir, "mock")) == set(map(str, folder.glob("*/a.mp4")))
        (tmp_path / away).rename(folder / away)
        output = _mm(data_dir, *index).output
        assert "kept" not in output and "'indexed': 0" in output, output


@requires_unix
def test_a_folder_that_became_a_link_is_no_drive_that_is_away(tmp_path):
    from moment_miner.cli import _forget_missing
    m, folder = _two_indexed(tmp_path)
    (folder / "day1").mkdir()
    (folder / "day1" / "c.mp4").write_bytes(b"c" * 1000)
    m.scan(folder)
    (folder / "day1").rename(tmp_path / "elsewhere")
    (folder / "day1").symlink_to(tmp_path / "elsewhere")
    assert _forget_missing(m, m.scan(folder), tmp_path / "data", folder) == set()
    assert [Path(p).name for p in m.paths()] == ["a.mp4", "b.mp4"]


def test_every_video_missing_looks_like_a_new_mount_and_removes_nothing(tmp_path):
    from moment_miner.cli import _forget_missing
    m, folder = _two_indexed(tmp_path)
    for p in folder.iterdir():
        p.unlink()
    counts = m.scan(folder)
    _forget_missing(m, counts, tmp_path / "data", folder)
    assert counts["removed"] == 0
    assert m.conn.execute("SELECT count(*) FROM videos").fetchone()[0] == 2


@pytest.fixture
def mounted(tmp_path, synthetic_video, monkeypatch):
    """`mm` that sees only one of the footage folders 2025 and 2026, as in a
    container of `make`. Both have a cam.mp4, each another video."""
    videos, data_dir = tmp_path / "videos", tmp_path / "mm_data"
    content = synthetic_video.read_bytes()
    for year, names in (("2025", ("a.mp4", "cam.mp4")), ("2026", ("b.mp4", "cam.mp4"))):
        (tmp_path / year).mkdir()
        for name in names:
            (tmp_path / year / name).write_bytes(content + name.encode() * int(year[-1]))
    monkeypatch.setenv("MM_HOST_PATHS", f"{videos}=/;{tmp_path}={tmp_path}")

    class Mounted:
        root = tmp_path

        def mm(self, folder, command, *args, answer=None):
            place = videos / "footage" / folder
            place.parent.mkdir(parents=True, exist_ok=True)
            there = (tmp_path / folder).exists()
            if there:
                (tmp_path / folder).rename(place)
            try:
                return CliRunner().invoke(main, ["--data-dir", str(data_dir), command, *args],
                                          input=answer)
            finally:
                if there:
                    place.rename(tmp_path / folder)

        def index(self, folder):
            return self.mm(folder, "index", f"/footage/{folder}", "--backend", "mock", "--no-asr",
                           "--no-estimate")

        def paths(self):
            from moment_miner.hostpaths import on_host
            from moment_miner.store import SegmentStore
            return sorted({on_host(s["path"]) for s in SegmentStore(data_dir, "mock").segments()})

    return Mounted()


BOTH = ["/footage/2025/a.mp4", "/footage/2025/cam.mp4", "/footage/2026/b.mp4", "/footage/2026/cam.mp4"]


@requires_unix
@requires_ffmpeg
def test_one_index_holds_folders_that_are_never_seen_together(mounted):
    for year in ("2025", "2026"):
        assert "'indexed': 2" in mounted.index(year).output
    assert mounted.paths() == BOTH
    again = mounted.index("2025")
    assert again.exit_code == 0 and "'indexed': 0" in again.output and "'removed': 0" in again.output
    assert mounted.paths() == BOTH
    found = mounted.mm("2026", "search", "pattern", "--backend", "mock", "-k", "20")
    assert found.exit_code == 0 and all(path in found.output for path in BOTH), found.output


@requires_unix
@requires_ffmpeg
def test_a_corrected_project_is_not_cut_from_the_same_name_in_another_folder(mounted):
    """LosslessCut exports a project with the bare name of its video."""
    import json5
    out = mounted.root / "clips"
    mounted.index("2025")
    assert mounted.mm("2025", "search", "pattern", "--backend", "mock", "-o", str(out)).exit_code == 0
    mounted.index("2026")
    project = out / "cam-pattern.llc"
    project.write_text(json.dumps({**json5.loads(project.read_text()), "mediaFileName": "cam.mp4"}))
    refused = mounted.mm("2026", "cut", str(project), "-o", str(out), "--no-smart")
    assert refused.exit_code == 1 and "name its footage folder with VIDEOS" in refused.output
    cut = mounted.mm("2025", "cut", str(project), "-o", str(out), "--no-smart")
    assert cut.exit_code == 0 and "<- /footage/2025/cam.mp4" in cut.output, cut.output


@requires_ffmpeg
def test_a_search_never_takes_the_project_of_another_video_for_its_own(tmp_path, synthetic_video):
    """Cameras use the same names again in each folder: the second search gives
    its project a number, and each one is cut from its own video."""
    import json5
    data_dir, out = tmp_path / "mm_data", tmp_path / "clips"
    content = synthetic_video.read_bytes()
    for trip in ("trip1", "trip2"):
        (tmp_path / trip).mkdir()
        (tmp_path / trip / "cam.mp4").write_bytes(content + trip.encode())
        assert _mm(data_dir, "index", str(tmp_path / trip), "--backend", "mock", "--no-asr",
                   "--no-estimate").exit_code == 0
        _mm(data_dir, "search", "pattern", "--backend", "mock", "-o", str(out))
    projects = [out / "cam-pattern.llc", out / "cam-pattern_2.llc"]
    assert sorted(out.iterdir()) == projects
    for project, trip in zip(projects, ("trip1", "trip2")):
        saved = json5.loads(project.read_text())
        assert saved["mediaFileName"] == os.path.join("..", trip, "cam.mp4")
        project.write_text(json.dumps({**saved, "mediaFileName": "cam.mp4"}))
        cut = _mm(data_dir, "cut", str(project), "-o", str(out / trip), "--no-smart")
        assert cut.exit_code == 0 and f"<- {tmp_path / trip / 'cam.mp4'}" in cut.output


@requires_unix
@requires_ffmpeg
def test_a_moved_folder_keeps_its_index(mounted):
    mounted.index("2025")
    # Copied without the times of the files.
    shutil.copytree(mounted.root / "2025", mounted.root / "moved", copy_function=shutil.copyfile)
    shutil.rmtree(mounted.root / "2025")
    moved = mounted.index("moved")
    assert moved.exit_code == 0 and "'indexed': 0" in moved.output, moved.output
    assert mounted.paths() == ["/footage/moved/a.mp4", "/footage/moved/cam.mp4"]
    pruned = mounted.mm("2025", "prune", "/footage/2025", answer="y\n")
    assert "removed: 2 video(s)" in pruned.output, pruned.output
    (mounted.root / "moved" / "a.mp4").unlink()
    assert "removed: /footage/moved/a.mp4" in mounted.index("moved").output
    assert mounted.paths() == ["/footage/moved/cam.mp4"]


@requires_unix
@requires_ffmpeg
def test_prune_of_one_folder_leaves_the_others_alone(mounted):
    for year in ("2025", "2026"):
        mounted.index(year)
    (mounted.root / "2025" / "a.mp4").unlink()
    assert "nothing to prune: all 2" in mounted.mm("2026", "prune", "/footage/2026").output
    pruned = mounted.mm("2025", "prune", "/footage/2025", answer="y\n")
    assert "missing: /footage/2025/a.mp4\n" in pruned.output and "2026" not in pruned.output
    assert mounted.paths() == BOTH[1:]


@requires_ffmpeg
@requires_permissions
def test_prune_does_not_offer_a_video_that_cannot_be_read(mounted):
    mounted.index("2025")
    (mounted.root / "2025" / "a.mp4").unlink()
    (mounted.root / "2025" / "cam.mp4").chmod(0)
    pruned = mounted.mm("2025", "prune", "/footage/2025", answer="y\n")
    assert "missing: /footage/2025/a.mp4\n" in pruned.output and "cam.mp4" not in pruned.output
    assert mounted.paths() == ["/footage/2025/cam.mp4"]


@requires_ffmpeg
def test_index_skip_removes_an_indexed_video_and_says_so(tmp_path, synthetic_video):
    from moment_miner.store import SegmentStore
    data_dir = tmp_path / "mm_data"

    def index(*args):
        return CliRunner().invoke(main, ["--data-dir", str(data_dir), "index",
                                         str(synthetic_video.parent), "--backend", "mock",
                                         "--no-asr", "--no-estimate", *args])

    assert index().exit_code == 0
    assert SegmentStore(data_dir, "mock").count() > 0
    r = index("--skip", synthetic_video.name)
    assert r.exit_code == 0, r.output
    assert "test_video.mp4 (matches --skip)" in r.output
    assert "skipped: 1 video(s) matching --skip" in r.output
    assert SegmentStore(data_dir, "mock").count() == 0


@requires_ffmpeg
def test_index_and_status_report_a_video_that_breaks_off(tmp_path, synthetic_video):
    import re
    import subprocess

    def mm(*args):
        r = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "mm_data"), *args])
        assert r.exit_code == 0, r.output
        return r.output

    folder = synthetic_video.parent
    index = ("index", str(folder), "--backend", "mock", "--no-asr", "--no-estimate")
    assert "'partly_unreadable': 0" in mm(*index)
    assert "unreadable" not in mm("status", "--errors")

    # The MP4 index has to sit in front of the break for the file to open.
    cut = folder / "cut.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(synthetic_video), "-c", "copy",
                    "-movflags", "+faststart", str(cut)], check=True, capture_output=True)
    data = cut.read_bytes()
    cut.write_bytes(data[:int(len(data) * 0.9)])

    done = mm(*index).rpartition("done: ")[2]
    assert "'indexed': 1" in done and "'partly_unreadable': 1" in done
    assert "partly unreadable: 1 of the done videos" in mm("status")
    assert "cannot be read" not in mm("status")
    [line] = [li for li in mm("status", "--errors").splitlines() if "cannot be read" in li]
    assert re.fullmatch(r"  \S+[/\\]cut\.mp4: cannot be read from [89]\.\d s "
                        r"\(00:00:0[89]\) on, of 10\.\d s", line), line
    assert "'indexed': 0" in mm(*index)


@requires_ffmpeg
def test_index_max_duration_leaves_a_longer_video_for_a_later_run(tmp_path, synthetic_video):
    """The video is 10 s."""
    from moment_miner.calibrate import load_rate
    from moment_miner.store import SegmentStore
    data_dir = tmp_path / "mm_data"

    def index(*args):
        return CliRunner().invoke(main, ["--data-dir", str(data_dir), "index",
                                         str(synthetic_video.parent), "--backend", "mock",
                                         "--no-asr", *args])

    r = index("--max-duration", "5")
    assert r.exit_code == 0, r.output
    assert "test_video.mp4 (10.0s): longer than --max-duration 5s, left out" in r.output
    assert "0 segments, 1 longer than --max-duration left out" in r.output
    assert "estimate: 0 video(s)" in r.output and "'too_long': 1" in r.output
    assert SegmentStore(data_dir, "mock").count() == 0
    measured = load_rate(data_dir, "mock")["segments"]
    r = index("--max-duration", "10")
    assert r.exit_code == 0, r.output
    indexed = SegmentStore(data_dir, "mock").count()
    assert indexed > 0
    assert load_rate(data_dir, "mock")["segments"] == measured + indexed
    r = index("--max-duration", "5", "--no-estimate")
    assert r.exit_code == 0, r.output
    assert SegmentStore(data_dir, "mock").count() == indexed
    for bad in ("0", "nan", "inf"):
        assert index("--max-duration", bad).exit_code == 2


def test_a_changed_video_left_out_by_max_duration_is_searched_but_not_captioned(
        tmp_path, synthetic_video):
    data_dir = tmp_path / "mm_data"

    def mm(*args):
        return CliRunner().invoke(main, ["--data-dir", str(data_dir), *args])

    folder = str(synthetic_video.parent)
    assert mm("index", folder, "--backend", "mock", "--no-asr").exit_code == 0
    record_again(synthetic_video)
    r = mm("index", folder, "--backend", "mock", "--no-asr", "--max-duration", "5")
    assert r.exit_code == 0 and "'too_long': 1" in r.output, r.output
    r = mm("search", "anything", "--backend", "mock", "--json")
    assert r.exit_code == 0, r.output
    r = mm("caption", folder, "--model", "mock", "--backend", "mock")
    assert r.exit_code == 0, r.output
    assert "'captioned': 0" in r.output and "waits for `mm index`" in r.output


def _segments_for_two_models(data_dir, m):
    """A row per indexed video in two models' tables, as two backends leave them."""
    from moment_miner.store import SegmentStore
    for backend, dim in (("mock", 4), ("other", 8)):
        SegmentStore(data_dir, backend).add([
            {"id": f"{row['id']}:0.0", "video_id": row["id"], "path": row["path"],
             "t0": 0.0, "t1": 8.0, "text": "", "vector": [1.0] + [0.0] * (dim - 1),
             "motion": 0.0}
            for row in m.conn.execute("SELECT id, path FROM videos")])


def _paths_in(data_dir, backend):
    from moment_miner.store import SegmentStore
    return sorted(r["path"] for r in SegmentStore(data_dir, backend).segments())


def test_a_deleted_video_leaves_every_models_table(tmp_path):
    from moment_miner.cli import _forget_missing
    m, folder = _two_indexed(tmp_path)
    _segments_for_two_models(tmp_path / "data", m)
    (folder / "a.mp4").unlink()
    _forget_missing(m, m.scan(folder), tmp_path / "data", folder)
    kept = [str((folder / "b.mp4").resolve())]
    assert _paths_in(tmp_path / "data", "mock") == kept
    assert _paths_in(tmp_path / "data", "other") == kept


def test_a_skipped_video_leaves_every_models_table(tmp_path):
    from moment_miner.cli import _forget
    m, folder = _two_indexed(tmp_path)
    _segments_for_two_models(tmp_path / "data", m)
    _forget(m, [str((folder / "a.mp4").resolve())], tmp_path / "data", "matches --skip")
    kept = [str((folder / "b.mp4").resolve())]
    assert _paths_in(tmp_path / "data", "mock") == kept
    assert _paths_in(tmp_path / "data", "other") == kept


def test_prune_asks_and_removes_what_index_keeps(tmp_path):
    m, folder = _two_indexed(tmp_path)
    data_dir = tmp_path / "data"
    _segments_for_two_models(data_dir, m)
    for p in folder.iterdir():
        p.unlink()
    no = CliRunner().invoke(main, ["--data-dir", str(data_dir), "prune"], input="n\n")
    assert no.exit_code == 1 and "every indexed video is missing" in no.output
    assert len(_paths_in(data_dir, "other")) == 2
    yes = CliRunner().invoke(main, ["--data-dir", str(data_dir), "prune"], input="y\n")
    assert yes.exit_code == 0, yes.output
    assert "removed: 2 video(s)" in yes.output
    assert _paths_in(data_dir, "mock") == _paths_in(data_dir, "other") == []
    assert m.conn.execute("SELECT count(*) FROM videos").fetchone()[0] == 0


def test_prune_keeps_a_video_that_cannot_be_reached(tmp_path, monkeypatch):
    m, folder = _two_indexed(tmp_path)
    stat = os.stat

    def no_permission(path, *args, **kwargs):
        if str(path).endswith("a.mp4"):
            raise PermissionError(13, "Permission denied")
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", no_permission)
    result = _mm(tmp_path / "data", "prune", str(folder), "--yes")
    assert result.exit_code == 0 and "nothing to prune" in result.output


def test_prune_keeps_what_is_on_disk_and_stays_inside_its_folder(tmp_path):
    m, folder = _two_indexed(tmp_path)
    data_dir = tmp_path / "data"
    other = tmp_path / "elsewhere"
    other.mkdir()
    (other / "c.mp4").write_bytes(b"z" * 64)
    m.scan(other)
    _segments_for_two_models(data_dir, m)
    (folder / "a.mp4").unlink()
    (other / "c.mp4").unlink()
    result = CliRunner().invoke(main, ["--data-dir", str(data_dir), "prune", str(folder), "--yes"])
    assert result.exit_code == 0, result.output
    assert _paths_in(data_dir, "other") == sorted(
        [str((folder / "b.mp4").resolve()), str((other / "c.mp4").resolve())])
    again = CliRunner().invoke(main, ["--data-dir", str(data_dir), "prune", str(folder)])
    assert "nothing to prune" in again.output


@requires_ffmpeg
def test_a_copy_that_leaves_takes_no_segments_from_the_other(tmp_path, synthetic_video):
    from moment_miner.store import SegmentStore
    data_dir, folder = tmp_path / "data", synthetic_video.parent
    copies = [folder / name for name in ("a.mp4", "b.mp4", "c.mp4")]

    def run(*args, exit_code=0):
        result = CliRunner().invoke(main, ["--data-dir", str(data_dir), *args])
        assert result.exit_code == exit_code, result.output
        return result.output

    def index(exit_code=0):
        run("index", str(folder), "--backend", "mock", "--no-asr", exit_code=exit_code)
        return [r["path"] for r in SegmentStore(data_dir, "mock").segments()]

    for copy in copies:
        shutil.copy(synthetic_video, copy)
    synthetic_video.unlink()
    index()
    # Indexed in the order of their names, so the segments are c.mp4's.
    copies[2].unlink()
    run("prune", str(folder), "--yes")
    segments = index()
    assert segments and set(segments) == {str(copies[1].resolve())}
    # A copy that did not hold them costs the other nothing.
    copies[0].unlink()
    run("prune", str(folder), "--yes")
    assert "done: 1 videos" in run("status")
    assert len(SegmentStore(data_dir, "mock").segments()) == len(segments)
    # The same when the file is not gone but changed.
    shutil.copy(copies[1], copies[2])
    index()
    copies[2].write_bytes(b"no video")
    assert index(exit_code=1) == segments


@requires_ffmpeg
def test_a_copy_does_not_change_the_length_of_the_segments_unasked(tmp_path, synthetic_video,
                                                                   monkeypatch):
    from moment_miner.store import SegmentStore

    def index(folder, *options, answer=""):
        return CliRunner().invoke(main, ["--data-dir", str(data_dir), "index", str(folder), "--backend",
                                         "mock", "--no-asr", *options], input=answer).output

    def segments():
        return sorted((s["path"], s["t0"], s["t1"]) for s in SegmentStore(data_dir, "mock").segments())

    data_dir = _indexed(tmp_path, synthetic_video)
    first, folder, short = segments(), synthetic_video.parent, ("--window", "4", "--stride", "3")
    copy = tmp_path / "other" / "copy.mp4"
    copy.parent.mkdir()
    shutil.copy(synthetic_video, copy)
    no = index(copy.parent, *short, "--max-duration", "60", answer="n\n")
    assert ("indexed earlier as an identical file elsewhere: "
            "1 video(s) need indexing again (settings differ: win 8.0 -> 4.0, stride 4.0 -> 3.0), "
            "which replaces the segments they have") in no
    assert re.search(r"Index these 1 video\(s\) again, ~\d+\.\d min\?", no)
    assert "left as is: 1 video(s) outside" in no and segments() == first

    yes = index(copy.parent, *short, answer="y\n")
    assert "'indexed': 1" in yes and "outside" not in yes
    replaced = segments()
    assert {(path, round(t1 - t0)) for path, t0, t1 in replaced} == {(str(copy), 4)}

    assert ("indexed earlier: 1 video(s) need indexing again "
            "(settings differ: win 4.0 -> 8.0, stride 3.0 -> 4.0)") in index(folder, answer="n\n")
    assert segments() == replaced
    assert "'indexed': 1" in index(folder, answer="y\n") and segments() == first
    # The segments it shares have the length asked for.
    assert "'indexed': 0" in index(copy.parent)

    # Stopped before the other length is complete, neither folder counts as indexed.
    with monkeypatch.context() as m:
        m.setattr(SegmentStore, "delete_copies", lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
        index(copy.parent, "--window", "4", "--stride", "2", "--yes")
    assert {path for path, *_ in segments()} == {str(copy)}
    assert "'indexed': 1" in index(folder) and segments() == first


@requires_ffmpeg
def test_eval_scores_the_labels_in_the_data_folder_and_names_the_file(tmp_path, synthetic_video):
    data_dir = tmp_path / "mm_data"

    def run(*args):
        return CliRunner().invoke(main, ["--data-dir", str(data_dir), *args])

    assert run("eval", "--backend", "mock").exit_code != 0
    assert run("index", str(synthetic_video.parent), "--backend", "mock", "--no-asr",
               "--no-estimate").exit_code == 0
    (data_dir / "labels.csv").write_text(
        f"query,video,start,end\ntest pattern,{synthetic_video.name},0,4\n")
    result = run("eval", "--backend", "mock")
    assert result.exit_code == 0, result.output
    assert f"labels: {data_dir / 'labels.csv'}" in result.output
    assert "(1 labels)" in result.output


def test_term_and_hup_unwind_like_ctrl_c(tmp_path):
    import signal

    CliRunner().invoke(main, ["--data-dir", str(tmp_path), "status"])
    assert signal.getsignal(signal.SIGTERM) is signal.default_int_handler
    if hasattr(signal, "SIGHUP"):  # not on Windows
        assert signal.getsignal(signal.SIGHUP) is signal.default_int_handler


def test_a_caption_prompt_or_model_the_backend_refuses_is_one_error_line(tmp_path):
    cases = ((["--model", "claude-haiku-4-5", "--caption-prompt", "nope"],
              "unknown caption prompt: 'nope'"),
             (["--model", "mock", "--caption-prompt", "nope"], "unknown caption prompt: 'nope'"),
             (["--model", "claude-haiku-4-5", "--caption-prompt", str(tmp_path)], "unknown caption prompt"),
             (["--model", "claude-haiku-4-5", "--caption-prompt", str(tmp_path / "brace.txt")],
              "holds the placeholder {the scene}"),
             (["--model", "mock", "--caption-prompt", str(tmp_path / "brace.txt")],
              "holds the placeholder {the scene}"),
             (["--model", "nope"], "unknown caption backend: 'nope'"))
    (tmp_path / "x.d").mkdir()
    (tmp_path / "brace.txt").write_text("Describe {the scene} in these {n} stills.\n- action: what happens\n")
    for args, said in cases:
        args = [str(tmp_path / "x.d") if a == str(tmp_path) else a for a in args]
        result = CliRunner().invoke(main, [
            "--data-dir", str(tmp_path / "data"), "caption", str(tmp_path), *args])
        assert result.exit_code == 2 and isinstance(result.exception, SystemExit), args
        assert "Error: Invalid value for --model / --caption-prompt: " in result.output
        assert said in result.output and "Traceback" not in result.output, args
    assert not (tmp_path / "data").exists()
