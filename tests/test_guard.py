import errno
import hashlib
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from moment_miner import cli, export, guard
from moment_miner.cli import main
from moment_miner.export import clip_name
from moment_miner.manifest import Manifest

from .conftest import requires_ffmpeg, requires_permissions, requires_unix


@pytest.fixture
def armed(tmp_path):
    guard.arm(tmp_path / "data")
    yield
    guard.disarm()


def _tree(folder):
    return {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in [folder, *folder.rglob("*")]}


def _mm(tmp_path, *args, **kwargs):
    return CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), *args], **kwargs)


def test_an_unarmed_guard_lets_library_callers_write_anywhere(tmp_path):
    assert guard.writable(tmp_path / "x") == tmp_path / "x"


def test_writes_go_to_the_data_folder_or_a_named_output(tmp_path, armed):
    guard.output(tmp_path / "clips")
    guard.writable(tmp_path / "data" / "cuts" / "a.mp4")
    guard.writable(tmp_path / "clips" / "a.mp4")
    with pytest.raises(guard.WriteRefused, match="outside the data folder"):
        guard.writable(tmp_path / "elsewhere" / "a.mp4")


@requires_unix
def test_a_link_does_not_lead_a_result_out_of_the_named_folder(tmp_path):
    from moment_miner.captions import CaptionCache

    CaptionCache(tmp_path / "data").put("v:0.0", 0.0, 8.0, {"action": "jumps"}, "mock")
    out = tmp_path / "out"
    out.mkdir()
    (out / "default.csv").symlink_to(tmp_path / "elsewhere.csv")
    result = _mm(tmp_path, "caption-export", "default", "-o", str(out))
    assert result.exit_code == 1 and "outside the data folder" in result.output
    assert not (tmp_path / "elsewhere.csv").exists()


@pytest.fixture
def small_files():
    """A file here stops growing at 100 bytes, as on a disk that is full."""
    resource = pytest.importorskip("resource")
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (100, hard))
    yield
    resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))


def test_a_text_file_that_cannot_be_finished_leaves_the_old_one(tmp_path, small_files):
    path = tmp_path / "calibration.json"
    guard.write_text(path, "old")
    with pytest.raises(guard.WriteRefused, match="cannot write .*calibration.json"):
        guard.write_text(path, "x" * 1000)
    assert path.read_text() == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["calibration.json"]


@requires_unix
def test_a_text_file_may_have_the_longest_name_a_folder_takes(tmp_path):
    name = "a" * 251 + ".llc"
    guard.write_text(tmp_path / name, "{}")
    assert [p.name for p in tmp_path.iterdir()] == [name]
    assert (tmp_path / name).stat().st_mode & 0o777 == 0o666 & ~_umask()


def test_a_folder_that_refuses_every_change_ends_in_one_line(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError(errno.EROFS, os.strerror(errno.EROFS))

    monkeypatch.setattr(guard.Path, "open", refuse)
    monkeypatch.setattr(guard.Path, "unlink", refuse)
    with pytest.raises(guard.WriteRefused, match="Read-only file system"):
        guard.write_text(tmp_path / "labels.csv", "query,video,start,end\n")


def _umask():
    mask = os.umask(0)
    os.umask(mask)
    return mask


def test_an_export_that_cannot_be_finished_leaves_no_file(tmp_path, request):
    from moment_miner.captions import CaptionCache

    CaptionCache(tmp_path / "data").put("v:0.0", 0.0, 8.0, {"action": "jumps " * 50}, "mock")
    request.getfixturevalue("small_files")
    result = _mm(tmp_path, "caption-export", "default", "-o", str(tmp_path / "out"))
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit), result.exception
    assert "Error: cannot write" in result.output
    assert list((tmp_path / "out").iterdir()) == []


@requires_ffmpeg
def test_no_command_writes_inside_the_source_folder(tmp_path, synthetic_video):
    src = synthetic_video.parent
    cuts = tmp_path / "data" / "cuts"
    commands = [
        lambda: ["calibrate", str(synthetic_video), "--backend", "mock"],
        lambda: ["index", str(src), "--backend", "mock", "--no-asr", "--no-estimate"],
        lambda: ["caption", str(src), "--model", "mock", "--backend", "mock", "--force"],
        lambda: ["search", "test pattern", "--backend", "mock", "-k", "1"],
        lambda: ["cut", *map(str, cuts.glob("test-pattern_*/*.llc"))],
        lambda: ["locate", "-q", "test pattern", "-v", str(synthetic_video),
                 "--backend", "mock", "-o", str(tmp_path / "locate")],
        lambda: ["annotate", str(src)],
        lambda: ["caption-compare", "default"],
        lambda: ["caption-export", "default"],
        lambda: ["overview", str(src), "--backend", "mock"],
    ]
    before = _tree(src)
    for args in commands:
        args = args()
        result = _mm(tmp_path, *args, input="\n")
        assert result.exit_code == 0, (args, result.output)
        assert _tree(src) == before, args

    assert len(list(cuts.glob("test-pattern_*/*.llc"))) == 1
    assert len(list(cuts.glob("test_video-test-pattern_*/01_*.mp4"))) == 1
    assert len(list(cuts.glob("caption-compare_*/caption-comparison.html"))) == 1
    assert len(list(cuts.glob("caption-export_*/default.csv"))) == 1
    assert (tmp_path / "locate" / "locate.html").is_file()


@requires_ffmpeg
def test_a_second_run_into_the_same_folder_replaces_nothing(tmp_path, synthetic_video, monkeypatch):
    """cli spec rule 5, for every command that writes results."""
    src, out = synthetic_video.parent, tmp_path / "out"
    for args in (["index", str(src), "--backend", "mock", "--no-asr", "--no-estimate"],
                 ["caption", str(src), "--model", "mock", "--backend", "mock"]):
        assert _mm(tmp_path, *args).exit_code == 0
    project = out / "search" / "test_video-test-pattern.llc"
    commands = {
        "search": ["search", "test pattern", "--backend", "mock", "-k", "1",
                   "-o", str(out / "search")],
        "cut": ["cut", str(project), "-o", str(out / "cut")],
        "locate": ["locate", "-q", "test pattern", "-v", str(synthetic_video),
                   "--backend", "mock", "-o", str(out / "locate")],
        "caption-compare": ["caption-compare", "default", "-o", str(out / "caption-compare")],
        "caption-export": ["caption-export", "default", "-o", str(out / "caption-export")],
        "overview": ["overview", str(src), "--backend", "mock", "-o", str(out / "overview")],
    }
    for name, args in commands.items():
        first = _mm(tmp_path, *args)
        assert first.exit_code == 0, (name, first.output)
        written = _tree(out / name)
        again = _mm(tmp_path, *args)
        assert again.exit_code == 1, (name, again.output)
        assert "the name was taken" in again.output, (name, again.output)
        assert _tree(out / name) == written, name

    # Nor when another run writes the project or the page after this one has looked for it.
    write, manifest = export.write_text, Manifest(tmp_path / "data" / "manifest.db")

    def after_the_other_run(path, *args, **kwargs):
        path.write_text("of the other run")
        write(path, *args, **kwargs)

    manifest.add_project(out / "search-late" / project.name, "another video", "/elsewhere/a.mp4")
    with monkeypatch.context() as patch:
        patch.setattr(export, "write_text", after_the_other_run)
        late = _mm(tmp_path, *commands["search"][:-1], str(out / "search-late"))
    assert late.exit_code == 1 and "the name was taken" in late.output, late.output
    [late] = (out / "search-late").iterdir()
    assert late.read_text() == "of the other run" and manifest.written_for(late) == "another video"

    look = cli._new_file

    def then_it_comes(folder, name):
        path = look(folder, name)
        path.write_text("of the other run")
        return path

    monkeypatch.setattr(cli, "_new_file", then_it_comes)
    for name in ("locate", "caption-compare", "caption-export", "overview"):
        late = _mm(tmp_path, *commands[name][:-1], str(out / f"{name}-late"))
        assert late.exit_code == 1 and "the name was taken" in late.output, (name, late.output)
        assert {p.read_text() for p in (out / f"{name}-late").iterdir()} == {"of the other run"}, name


@pytest.mark.parametrize("links", [True, False])
def test_a_new_file_never_replaces_another(tmp_path, monkeypatch, links):
    """Also on a drive that knows no hard links, such as one with exFAT."""
    def refuses(*_):
        raise OSError(errno.EPERM, "Operation not permitted")

    if not links:
        monkeypatch.setattr(os, "link", refuses, raising=False)
    guard.write_text(tmp_path / "a.txt", "one", new=True)
    with pytest.raises(guard.WriteRefused, match="the name was taken"):
        guard.write_text(tmp_path / "a.txt", "two", new=True)
    assert [p.name for p in tmp_path.iterdir()] == ["a.txt"] and (tmp_path / "a.txt").read_text() == "one"
    guard.write_text(tmp_path / "a.txt", "three")
    assert (tmp_path / "a.txt").read_text() == "three"


@requires_ffmpeg
def test_search_and_cut_end_in_one_error_line_when_the_default_folder_cannot_be_made(
        tmp_path, synthetic_video):
    """A file named `cuts` refuses the folder to root too."""
    for args in (["index", str(synthetic_video.parent), "--backend", "mock", "--no-asr",
                  "--no-estimate"],
                 ["search", "test pattern", "--backend", "mock", "-k", "1",
                  "-o", str(tmp_path / "out")]):
        assert _mm(tmp_path, *args).exit_code == 0
    cuts = tmp_path / "data" / "cuts"
    cuts.write_text("")
    for args in (["search", "test pattern", "--backend", "mock", "-k", "1"],
                 ["cut", str(tmp_path / "out" / "test_video-test-pattern.llc")]):
        result = _mm(tmp_path, *args)
        assert isinstance(result.exception, SystemExit) and result.exit_code == 1, result.exception
        [line] = [l for l in result.output.splitlines() if "error" in l.lower()]
        assert line.startswith(f"Error: cannot write to {cuts}{os.sep}") and "-o" in line


def test_an_existing_video_is_never_replaced(tmp_path, armed):
    (tmp_path / "data" / "cuts").mkdir(parents=True)
    (tmp_path / "data" / "cuts" / "a.MP4").write_bytes(b"x")
    with pytest.raises(guard.WriteRefused, match="never replaced"):
        guard.writable(tmp_path / "data" / "cuts" / "a.MP4")
    guard.writable(tmp_path / "data" / "cuts" / "b.MP4")
    (tmp_path / "data" / "cuts" / "c.MP4").mkdir()
    guard.output_folder(tmp_path / "data" / "cuts" / "c.MP4")


def test_clips_are_named_the_losslesscut_way_with_exact_times():
    assert (clip_name("/f/2M4A8050.MP4", 72.3449, 80.678, "01_")
            == "01_2M4A8050-00.01.12.345-00.01.20.678.MP4")
    assert clip_name("a.mp4", 3725.0, 3726.5) == "a-01.02.05.000-01.02.06.500.mp4"


def _sha1(path):
    return hashlib.sha1(path.read_bytes()).hexdigest()


@requires_ffmpeg
def test_clips_go_into_the_footage_folder_and_a_taken_name_is_skipped(tmp_path, synthetic_video):
    src = synthetic_video.parent
    original = (_sha1(synthetic_video), synthetic_video.stat().st_mtime_ns)
    for args in (["index", str(src), "--backend", "mock", "--no-asr", "--no-estimate"],
                 ["search", "test pattern", "--backend", "mock", "-k", "1", "-o", str(src)]):
        assert _mm(tmp_path, *args).exit_code == 0
    cut = ["cut", str(src / "test_video-test-pattern.llc"), "-o", str(src)]
    first = _mm(tmp_path, *cut)
    assert first.exit_code == 0, first.output
    [clip] = src.glob("01_*")
    assert re.fullmatch(r"01_test_video-\d\d\.\d\d\.\d\d\.\d{3}-\d\d\.\d\d\.\d\d\.\d{3}\.mp4",
                        clip.name), clip.name
    clip_before = (_sha1(clip), clip.stat().st_mtime_ns)

    again = _mm(tmp_path, *cut)
    assert again.exit_code == 1
    assert f"not written, the name was taken: {clip}" in again.output
    assert (_sha1(clip), clip.stat().st_mtime_ns) == clip_before
    assert (_sha1(synthetic_video), synthetic_video.stat().st_mtime_ns) == original


@requires_ffmpeg
@pytest.mark.parametrize("clips", ["", "clips"])
@pytest.mark.parametrize("take", [os.rename, shutil.copytree])
def test_clips_stay_out_when_their_whole_folder_is_renamed_or_copied(tmp_path, synthetic_video, clips, take):
    src, new = synthetic_video.parent, tmp_path / "2026"
    index = ["--backend", "mock", "--no-asr", "--no-estimate"]
    for args in (["index", str(src), *index],
                 ["search", "test pattern", "--backend", "mock", "-k", "1", "-o", str(src / clips)],
                 ["cut", str(src / clips / "test_video-test-pattern.llc"), "-o", str(src / clips)]):
        assert _mm(tmp_path, *args).exit_code == 0
    [clip] = src.glob("**/01_*")
    take(src, new)
    known = Manifest(tmp_path / "data" / "manifest.db")
    for _ in range(2):
        assert _mm(tmp_path, "index", str(new), *index).exit_code == 0
        assert [Path(p).name for p in known.paths(new)] == [synthetic_video.name]

    # One that is put into the footage by itself is to be found.
    (new / "best").mkdir()
    shutil.move(new / clips / clip.name, new / "best")
    assert _mm(tmp_path, "index", str(new), *index).exit_code == 0
    assert [Path(p).name for p in known.paths(new / "best")] == [clip.name]


@requires_ffmpeg
def test_a_clip_stays_out_when_its_videos_were_found_again_first(tmp_path, synthetic_video):
    src, new = synthetic_video.parent, tmp_path / "2026"
    index = ["--backend", "mock", "--no-asr", "--no-estimate"]
    for args in (["index", str(src), *index],
                 ["search", "test pattern", "--backend", "mock", "-k", "1", "-o", str(src / "clips")],
                 ["cut", str(src / "clips" / "test_video-test-pattern.llc"), "-o", str(src / "clips")]):
        assert _mm(tmp_path, *args).exit_code == 0
    src.rename(new)
    known = Manifest(tmp_path / "data" / "manifest.db")
    for skip in (["--skip", "clips/"], []):
        assert _mm(tmp_path, "index", str(tmp_path), *index, *skip).exit_code == 0
        assert [Path(p) for p in known.paths()] == [new / synthetic_video.name]


@requires_ffmpeg
def test_a_clip_moved_beside_another_video_of_the_same_name_and_size_is_indexed(tmp_path, synthetic_video):
    day1, day2 = synthetic_video.parent, tmp_path / "day2"
    index = ["--backend", "mock", "--no-asr", "--no-estimate"]
    for args in (["index", str(day1), *index],
                 ["search", "test pattern", "--backend", "mock", "-k", "1", "-o", str(day1)],
                 ["cut", str(day1 / "test_video-test-pattern.llc"), "-o", str(day1)]):
        assert _mm(tmp_path, *args).exit_code == 0
    [clip] = day1.glob("01_*")
    day2.mkdir()
    other = bytearray(synthetic_video.read_bytes())
    other[-1] ^= 1
    (day2 / synthetic_video.name).write_bytes(other)
    shutil.move(clip, day2)
    assert _mm(tmp_path, "index", str(day2), *index).exit_code == 0
    known = Manifest(tmp_path / "data" / "manifest.db")
    assert [Path(p).name for p in known.paths(day2)] == sorted([clip.name, synthetic_video.name])


@requires_ffmpeg
def test_an_index_never_picks_up_the_tools_own_clips(tmp_path, synthetic_video):
    src = synthetic_video.parent
    data = src / "mm_data"
    index = ["index", str(src), "--backend", "mock", "--no-asr", "--no-estimate"]
    for args in (index,
                 ["search", "test pattern", "--backend", "mock", "-k", "1", "-o", str(src)],
                 ["cut", str(src / "test_video-test-pattern.llc"), "-o", str(src)],
                 index):
        result = CliRunner().invoke(main, ["--data-dir", str(data), *args])
        assert result.exit_code == 0, (args, result.output)
    assert len(list(src.rglob("*.mp4"))) == 2
    conn = sqlite3.connect(data / "manifest.db")
    assert [r[0] for r in conn.execute("SELECT path FROM videos")] == [str(synthetic_video)]


@requires_ffmpeg
@requires_permissions
@pytest.mark.parametrize("has_manifest, reason", [
    (True, "attempt to write a readonly database"),
    (False, "unable to open database file"),
])
def test_nothing_is_cut_when_the_clips_cannot_be_noted(
        tmp_path, synthetic_video, has_manifest, reason):
    src, out, locked = synthetic_video.parent, tmp_path / "clips", tmp_path / "locked"
    for args in (["index", str(src), "--backend", "mock", "--no-asr", "--no-estimate"],
                 ["search", "test pattern", "--backend", "mock", "-k", "1",
                  "-o", str(tmp_path / "projects")]):
        assert _mm(tmp_path, *args).exit_code == 0
    cut = ["cut", *map(str, (tmp_path / "projects").glob("*.llc")), "-o", str(out)]
    locked.mkdir()
    if has_manifest:
        Manifest(locked / "manifest.db").conn.close()
    locked.chmod(0o555)
    try:
        result = CliRunner().invoke(main, ["--data-dir", str(locked), *cut])
    finally:
        locked.chmod(0o755)
    assert result.exit_code == 1
    assert result.output.startswith("Error: nothing was cut: ")
    assert f"{locked / 'manifest.db'} ({reason})" in result.output and not out.exists()

    assert _mm(tmp_path, *cut).exit_code == 0
    assert list(out.glob("01_*.mp4"))


@requires_unix
def test_a_text_file_is_written_through_a_link(tmp_path):
    (tmp_path / "labels.csv").symlink_to(tmp_path / "real.csv")
    guard.write_text(tmp_path / "labels.csv", "query,video\n")
    assert (tmp_path / "labels.csv").is_symlink()
    assert (tmp_path / "real.csv").read_text() == "query,video\n"


BUSY = "Error: another mm command is working on "


@pytest.mark.parametrize("work, command", [
    ("index", ["index", "{videos}", "--backend", "mock", "--no-asr"]),
    ("index", ["calibrate", "{videos}/a.mp4", "--backend", "mock"]),
    ("index", ["prune", "--yes"]),
    ("index", ["caption", "{videos}", "--backend", "mock", "--model", "mock"]),
    ("paid", ["caption", "{videos}", "--backend", "mock", "--model", "mock"]),
    ("paid", ["mark", "{videos}", "--backend", "mock", "--model", "mock"]),
    ("shorten", ["shorten", "{videos}"]),
])
def test_a_second_command_on_a_data_folder_ends_at_once(tmp_path, work, command):
    videos = tmp_path / "videos"
    videos.mkdir()
    (videos / "a.mp4").write_bytes(b"not a video")
    command = [a.format(videos=videos) for a in command]
    first = guard.Lock(tmp_path / "data", work)
    assert first.take()
    result = _mm(tmp_path, *command)
    assert result.exit_code == 1 and result.output.count("\n") == 1
    assert result.output.startswith(BUSY + str(tmp_path / "data"))
    assert not (tmp_path / "data" / "manifest.db").exists()
    first.release()
    for _ in range(2):  # Each one gives the lock back when it ends.
        assert BUSY not in _mm(tmp_path, *command).output


@requires_ffmpeg
def test_reading_and_cutting_go_on_beside_an_index_and_a_paid_run(tmp_path, synthetic_video):
    index = ["index", str(synthetic_video.parent), "--backend", "mock", "--no-asr", "--no-estimate"]
    for args in (index, ["caption", str(synthetic_video.parent), "--backend", "mock",
                         "--model", "mock"]):
        assert _mm(tmp_path, *args).exit_code == 0
    (tmp_path / "data" / "labels.csv").write_text(
        f"query,video,start,end\ntest,{synthetic_video.name},1,2\n")
    (tmp_path / "prompts").write_text("vault\n")
    held = [guard.Lock(tmp_path / "data", work) for work in ("index", "paid")]
    assert all(lock.take() for lock in held)
    projects = tmp_path / "projects"
    for args in (["status"], ["search", "test", "--backend", "mock", "-o", str(projects)],
                 ["eval", "--backend", "mock"], ["caption-export"],
                 ["probe", str(tmp_path / "prompts"), "--backend", "mock"],
                 ["shorten", str(synthetic_video.parent)]):
        result = _mm(tmp_path, *args)
        assert result.exit_code == 0, (args, result.output)
    result = _mm(tmp_path, "cut", *map(str, projects.glob("*.llc")))
    assert result.exit_code == 0, result.output
    for lock in held:
        lock.release()


def test_a_killed_command_leaves_no_lock_behind(tmp_path):
    first = subprocess.Popen(
        [sys.executable, "-c", "import sys, time; from moment_miner.guard import Lock; "
         "lock = Lock(sys.argv[1], 'index'); print(lock.take(), flush=True); time.sleep(60)",
         str(tmp_path)], stdout=subprocess.PIPE, text=True)
    assert first.stdout.readline() == "True\n"
    lock = guard.Lock(tmp_path, "index")
    assert not lock.take()
    first.kill()
    first.communicate()
    assert lock.take()
    lock.release()
    assert [p.name for p in tmp_path.iterdir()] == ["index.lock"]


@requires_permissions
def test_a_read_only_data_folder_needs_no_lock(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    Manifest(data / "manifest.db").conn.close()
    data.chmod(0o555)
    try:
        result = _mm(tmp_path, "prune")
    finally:
        data.chmod(0o755)
    assert result.exit_code == 0 and result.output.startswith("nothing to prune")
