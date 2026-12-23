import json
import shutil
import subprocess
import types
from pathlib import Path

import pytest
from click.testing import CliRunner

from moment_miner import shorten as module
from moment_miner.cli import main
from moment_miner.manifest import Manifest
from moment_miner.marks import MarkStore
from moment_miner.shorten import fault_of, parts_to_keep

from .conftest import requires_ffmpeg

SETTINGS = {"win": 8.0, "stride": 4.0, "frames_per_window": 8, "frame_w": 456, "frame_h": 256,
            "backend": "mock"}


@pytest.fixture
def world(tmp_path, synthetic_video):
    """The 10 s video, indexed; `mark` says which seconds of it are worth keeping."""
    data, out = tmp_path / "data", tmp_path / "out"
    manifest = Manifest(data / "manifest.db")

    def index(**kw):
        manifest.scan(synthetic_video.parent)
        for p in manifest.paths():
            manifest.mark_done(p, 10.0, SETTINGS, **kw)

    def mark(*kept, judged=10.0, video=synthetic_video):
        MarkStore(data).put(manifest.video(str(video))["id"], judged, list(kept), "mock")

    def mm(*args, code=0):
        result = CliRunner().invoke(main, ["--data-dir", str(data), *map(str, args)])
        assert result.exit_code == code, result.output
        return result.output

    def shorten(*args, code=0):
        return mm("shorten", synthetic_video.parent, "-o", out, *args, code=code)

    def listed():
        texts = [p.read_text() for p in sorted(out.glob("free-space_*.txt"))]
        return texts[-1] if texts else ""

    index()
    return types.SimpleNamespace(video=synthetic_video, data=data, out=out, manifest=manifest,
                                 index=index, mark=mark, mm=mm, shorten=shorten, listed=listed)


def test_a_part_gets_a_second_of_room_and_near_parts_become_one():
    assert parts_to_keep([(5, 6)], 20.0) == [(4.0, 7.0)]
    assert parts_to_keep([(0, 1), (19, 20)], 19.6) == [(0.0, 2.0), (18.0, 19.6)]
    assert parts_to_keep([(5, 6), (7, 8)], 20.0) == [(4.0, 9.0)]
    assert parts_to_keep([(5, 6), (8, 9)], 20.0) == [(4.0, 10.0)]  # no gap left to cut out
    assert parts_to_keep([(5, 6), (9, 10)], 20.0) == [(4.0, 7.0), (8.0, 11.0)]
    assert parts_to_keep([], 20.0) == []


@requires_ffmpeg
def test_a_long_take_gets_a_project_of_the_parts_worth_keeping(world):
    world.mark((2, 3), (7, 8))
    before = world.video.read_bytes(), world.video.stat().st_mtime_ns
    output = world.shorten()
    project = world.out / "test_video-short.llc"
    segments = json.loads(project.read_text())["cutSegments"]
    assert [(s["start"], s["end"]) for s in segments] == [(1.0, 4.0), (6.0, 9.0)]
    assert "1 shortened, 0 with a project from an earlier run, 0 listed" in output
    assert "00:00:10 -> 00:00:06" in output and world.listed() == ""
    assert (world.video.read_bytes(), world.video.stat().st_mtime_ns) == before

    # The project may hold the user's corrections by now, so it is not written again.
    again = world.shorten()
    assert "waits for `mm cut --join`" in again and "0 shortened, 1 with a project" in again
    assert list(world.out.glob("*.llc")) == [project]


@requires_ffmpeg
def test_nothing_worth_keeping_puts_a_video_on_the_list_and_leaves_it_there(world):
    world.mark()
    assert "0 shortened, 0 with a project from an earlier run, 1 listed" in world.shorten("--protect", "other/")
    text = world.listed()
    assert text.startswith("Nothing was deleted")
    assert "1. NOTHING WORTH KEEPING FOUND: 1 video(s)" in text and str(world.video) in text
    assert "00:00:10" in text and "KB" not in text and "2. ORIGINALS" not in text
    [strip] = world.out.glob("free-space_*/001.jpg")
    from PIL import Image
    assert Image.open(strip).size == (3 * 320, 240)
    assert world.video.is_file() and not list(world.out.glob("*.llc"))


@requires_ffmpeg
def test_a_whole_shorter_version_lists_its_original_and_is_checked_once(world, monkeypatch):
    world.mark((2, 3), (7, 8))
    world.shorten()
    world.mm("cut", "--join", world.out / "test_video-short.llc", "-o", world.out)
    output = world.shorten()
    assert "checking " in output and "0 shortened, 0 with a project from an earlier run, 1 listed" in output
    text = world.listed()
    assert "2. ORIGINALS WITH A SHORTER VERSION: 1 video(s)" in text and "1. NOTHING" not in text
    assert "001  00:00:10" in text and "00:00:06" in text
    assert str(world.video) in text and str(world.out / "test_video-short.mp4") in text

    monkeypatch.setattr(module, "fault_of", lambda *a: pytest.fail("decoded again"))
    assert "1 listed" in world.shorten()


@requires_ffmpeg
@pytest.mark.parametrize("damage, reason", [
    (lambda f: f.unlink(), "is not found"),
    (lambda f: f.write_bytes(f.read_bytes()[:20_000]), "cannot be opened"),
    (lambda f: shutil.copy(f.parent.parent / "archive" / "test_video.mp4", f), "10.0 s long"),
])
def test_a_broken_shorter_version_keeps_its_original_off_the_list(world, damage, reason):
    world.mark((2, 3), (7, 8))
    world.shorten()
    world.mm("cut", "--join", world.out / "test_video-short.llc", "-o", world.out)
    damage(world.out / "test_video-short.mp4")
    output = world.shorten()
    assert f"not listed: {world.video}: its shorter version" in output and reason in output
    assert "0 listed" in output and world.listed() == ""


@requires_ffmpeg
def test_a_video_that_names_all_its_frames_but_holds_half_of_them_is_no_shorter_version(
        tmp_path, synthetic_video):
    """With its index in front, a file cut off by a full disk still opens and
    still says it is 10 s long."""
    whole = tmp_path / "whole.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(synthetic_video), "-c", "copy",
                    "-movflags", "+faststart", str(whole)], check=True)
    assert fault_of(str(whole), 10.0, 1) is None
    data = whole.read_bytes()
    cut_off, zeroed = tmp_path / "cut_off.mp4", tmp_path / "zeroed.mp4"
    cut_off.write_bytes(data[:len(data) // 2])
    zeroed.write_bytes(data[:len(data) // 2] + bytes(len(data) - len(data) // 2))
    for f in (cut_off, zeroed):
        assert "play" in fault_of(str(f), 10.0, 1)


@requires_ffmpeg
def test_a_joined_search_result_is_no_shorter_version(world):
    project = world.out / "test_video-short.llc"
    world.out.mkdir()
    project.write_text(json.dumps({"version": 2, "mediaFileName": str(world.video),
                                   "cutSegments": [{"start": 1.0, "end": 3.0}]}))
    world.mm("cut", "--join", project, "-o", world.out)
    world.mark((0, 10))
    assert "0 listed, 1 kept whole" in world.shorten()


@requires_ffmpeg
@pytest.mark.parametrize("worked_on", ["label", "project", "other project", "cut", "earlier project"])
def test_a_video_the_user_worked_on_is_never_called_useless(world, worked_on):
    beside = world.video.parent
    if worked_on == "label":
        (world.data / "labels.csv").write_text("query,video,start,end\nflip,test_video.mp4,,\n")
    elif worked_on == "project":
        (beside / "test_video-proj.llc").write_text("{broken")
    elif worked_on == "other project":
        (beside / "best of.llc").write_text("{mediaFileName: 'test_video.mp4', cutSegments: []}")
    elif worked_on == "cut":
        (beside / "test_video-00.00.01.000-00.00.02.000.mp4").write_bytes(b"x")
    else:
        world.mark((2, 3))
        world.shorten()
        (world.out / "test_video-short.llc").unlink()
    world.mark()
    output = world.shorten()
    assert "labelled, cut or shortened before" in output and "0 listed" in output


@requires_ffmpeg
@pytest.mark.parametrize("pattern, listed", [
    ("archive/", 0), ("*.mp4", 0), ("{video}", 0), ("family/", 1), ("rchive/", 1)])
def test_a_protected_folder_is_never_listed(world, pattern, listed):
    world.mark()
    output = world.shorten("--protect", pattern.format(video=world.video))
    assert f"{listed} listed" in output


@requires_ffmpeg
def test_a_profile_can_protect_folders(world):
    world.mark()
    (world.data / "profiles").mkdir()
    (world.data / "profiles" / "mine.yaml").write_text("shorten:\n  protect: ['archive/']\n")
    assert "0 listed" in world.shorten("--profile", "mine")


@requires_ffmpeg
@pytest.mark.parametrize("state, reason", [
    ("never marked", "`mm mark` it first"),
    ("judged in part", "cannot be read to its end"),
    ("breaks off", "cannot be read to its end"),
    ("changed", "changed since it was indexed"),
    ("failed", "could not be indexed (boom)"),
    ("gone", "its file is gone"),
])
def test_a_video_not_judged_whole_is_named_and_not_listed(world, state, reason):
    if state != "never marked":
        world.mark(judged=6.0 if state == "judged in part" else 10.0)
    if state == "breaks off":
        world.index(unreadable_from=8.0)
    elif state == "changed":
        world.video.touch()
    elif state == "failed":
        world.manifest.mark_error(str(world.video), "boom")
    elif state == "gone":
        world.video.unlink()
    output = world.shorten()
    assert f"not judged: {world.video}: " in output and reason in output
    assert "0 listed, 0 kept whole, 1 not judged" in output and world.listed() == ""


@requires_ffmpeg
def test_a_video_worth_keeping_almost_whole_is_left_as_it_is(world):
    world.mark((0, 8))  # with its room 9 of 10 s, which is not more than 90%
    assert "1 shortened" in world.shorten()
    shutil.rmtree(world.out)
    world.mark((0, 9))
    assert "0 shortened" in (output := world.shorten()) and "1 kept whole" in output


@requires_ffmpeg
def test_one_video_can_be_shortened_and_a_taken_name_is_not_replaced(world):
    other = world.video.with_name("other.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(world.video), "-c", "copy", "-t", "9.9",
                    str(other)], check=True)
    world.index()
    world.mark((2, 3))
    world.mark((2, 3), video=other)
    assert "1 shortened" in world.mm("shorten", other, "-o", world.out)
    assert [p.name for p in world.out.iterdir()] == ["other-short.llc"]
    taken = world.out / "test_video-short.llc"
    taken.write_text("mine")
    output = world.shorten(code=1)
    assert "the name was taken" in output and taken.read_text() == "mine"


def test_a_folder_without_an_indexed_video_ends_in_one_line(tmp_path):
    (tmp_path / "empty").mkdir()
    result = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "shorten",
                                       str(tmp_path / "empty")])
    assert result.exit_code == 1 and "no indexed video" in result.output


@requires_ffmpeg
def test_labels_that_cannot_be_read_stop_the_run(world):
    """They say which videos the user has worked on."""
    world.mark()
    (world.data / "labels.csv").write_text("video\n")
    assert "labels CSV needs columns" in world.shorten(code=1)
    assert world.listed() == ""


@requires_ffmpeg
def test_projects_in_a_container_are_noted_by_their_host_path(world, monkeypatch):
    monkeypatch.setenv("MM_HOST_PATHS", f"{world.video.parent}=/host/films;{world.out}=/host/out")
    world.mark((2, 3), (7, 8))
    world.shorten()
    world.mm("cut", "--join", "/host/out/test_video-short.llc", "-o", "/host/out")
    [row] = world.manifest.shorter_versions(world.manifest.video(str(world.video))["id"])
    assert (row["project"], row["file"]) == ("/host/out/test_video-short.llc",
                                             "/host/out/test_video-short.mp4")
    assert "1 listed" in world.shorten("--protect", "archive/")
    assert "/host/films/test_video.mp4" in world.listed()
