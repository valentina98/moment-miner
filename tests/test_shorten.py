import json
import os
import shutil
import subprocess
import types
from pathlib import Path

import pytest
from click.testing import CliRunner

from moment_miner import export, guard
from moment_miner import shorten as module
from moment_miner.cli import main
from moment_miner.export import export_clip
from moment_miner.manifest import Manifest
from moment_miner.marks import Mark, MarkStore
from moment_miner.hostpaths import gitignore
from moment_miner.probe import picture_end, probe
from moment_miner.shorten import Protected, fault_of, lacks

from .conftest import requires_ffmpeg, requires_permissions, requires_unix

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
        edges = [0, *(t for part in kept for t in part), judged]
        dull = [(float(a), float(b)) for a, b in zip(edges[::2], edges[1::2]) if b > a]
        MarkStore(data).put(manifest.video(str(video))["id"],
                            Mark(judged, dull, kept[0] if kept else (0.0, judged)), "mock")

    def mm(*args, code=0):
        result = CliRunner().invoke(main, ["--data-dir", str(data), *map(str, args)])
        assert result.exit_code == code, result.output
        return result.output

    def shorten(*args, code=0):
        return mm("shorten", synthetic_video.parent, "-o", out, *args, code=code)

    def listed():
        texts = [p.read_text() for p in sorted(out.glob("free-space_*.txt"))]
        return texts[-1] if texts else ""

    def joined():
        """What `cut` cuts as one shorter video."""
        cut("--join")

    def cut(*args):
        """The seconds around 2-3 and 7-8 as a clip each."""
        mark((2, 3), (7, 8))
        shorten()
        return mm("cut", *args, out / "test_video-short.llc", "-o", out)

    index()
    return types.SimpleNamespace(video=synthetic_video, data=data, out=out, manifest=manifest,
                                 index=index, mark=mark, mm=mm, shorten=shorten, listed=listed,
                                 joined=joined, cut=cut)


def _llc(path, video, *segments):
    # Only in version 1 does a segment without an end run to the video's end.
    version = 2 if all(b for _, b in segments) else 1
    path.write_text(json.dumps({"version": version, "mediaFileName": str(video), "cutSegments": [
        {"start": a, "end": b} if b else {"start": a} for a, b in segments]}))


@requires_ffmpeg
@pytest.mark.parametrize("marker, listed", [(2.0, 1), (5.0, 0)])
def test_a_marker_the_shorter_version_lacks_keeps_the_original(world, marker, listed):
    world.joined()  # holds 1-4 and 6-9 s
    world.video.with_name("test_video-proj.llc").write_text(json.dumps({
        "version": 2, "mediaFileName": world.video.name,
        "cutSegments": [{"start": marker, "name": "look here again"}]}))
    assert f"{listed} listed" in world.shorten()


@requires_ffmpeg
def test_a_long_take_gets_a_project_of_the_parts_worth_keeping(world):
    world.mark((2, 3), (7, 8))
    before = world.video.read_bytes(), world.video.stat().st_mtime_ns
    output = world.shorten()
    project = world.out / "test_video-short.llc"
    segments = json.loads(project.read_text())["cutSegments"]
    # LosslessCut opens no project with a segment that has no name.
    assert segments == [{"start": 1.0, "end": 4.0, "name": ""}, {"start": 6.0, "end": 9.0, "name": ""}]
    assert "1 shortened, 0 with a project from an earlier run, 0 listed" in output
    assert "00:00:10 -> 00:00:06" in output and world.listed() == ""
    assert (world.video.read_bytes(), world.video.stat().st_mtime_ns) == before

    # The project may hold the user's corrections by now, so it is not written again.
    again = world.shorten()
    assert "waits for `mm cut`: " in again and "0 shortened, 1 with a project" in again
    assert list(world.out.glob("*.llc")) == [project]


@requires_ffmpeg
def test_nothing_worth_keeping_puts_a_video_on_the_list_and_leaves_it_there(world):
    world.mark()
    assert "0 shortened, 0 with a project from an earlier run, 1 listed" in world.shorten("--protect", "other/")
    text = world.listed()
    assert text.startswith("FOR THE OWNER") and "do not delete or move any" in text
    assert "1. NOTHING WORTH KEEPING FOUND: 1 video(s)" in text and str(world.video) in text
    assert "00:00:10" in text and "KB" not in text and "2. ORIGINALS" not in text
    [strip] = world.out.glob("free-space_*/001.jpg")
    from PIL import Image
    assert Image.open(strip).size == (3 * 320, 240)
    assert world.video.is_file() and not list(world.out.glob("*.llc"))


@requires_ffmpeg
def test_the_stills_of_a_video_that_is_turned_midway_stand_side_by_side(world, monkeypatch):
    import numpy as np
    from PIL import Image

    monkeypatch.setattr("moment_miner.shorten.extract_stills", lambda *args: [
        np.zeros((h, w, 3), np.uint8) for h, w in ((240, 320), (240, 320), (320, 180))])
    world.mark()
    world.shorten()
    [strip] = world.out.glob("free-space_*/001.jpg")
    assert Image.open(strip).size == (320 + 320 + 180, 320)


@requires_ffmpeg
def test_a_whole_shorter_version_lists_its_original_and_is_checked_once(world, monkeypatch):
    world.joined()
    output = world.shorten()
    assert "checking " in output and "0 shortened, 0 with a project from an earlier run, 1 listed" in output
    text = world.listed()
    assert "2. ORIGINALS WITH A SHORTER VERSION: 1 video(s)" in text and "1. NOTHING" not in text
    assert "001  00:00:10" in text and "00:00:06" in text
    assert str(world.video) in text and str(world.out / "test_video-short.mp4") in text

    monkeypatch.setattr(module, "fault_of", lambda *a: pytest.fail("decoded again"))
    assert "1 listed" in world.shorten()


@requires_ffmpeg
def test_a_cut_that_cannot_be_noted_says_so_and_goes_on(world, monkeypatch):
    def unreadable(*args):
        raise OSError("ffprobe gave no result in 300 s")

    world.mark((2, 3), (7, 8))
    world.shorten()
    first, second = world.out / "test_video-short.llc", world.out / "other.llc"
    _llc(second, world.video, (4.5, 5.5))
    monkeypatch.setattr(Manifest, "add_shorter_files", unreadable)
    output = world.mm("cut", first, second, "-o", world.out / "clips", code=1)
    assert output.count("  <- ") == 3 and output.count("cut it again into another folder") == 2


@requires_ffmpeg
@pytest.mark.parametrize("damage, reason", [
    (lambda f: f.unlink(), "is not found"),
    (lambda f: f.write_bytes(f.read_bytes()[:20_000]), "is not the file that `mm cut` wrote"),
    (lambda f: shutil.copy(f.parent.parent / "archive" / "test_video.mp4", f), "is not the file"),
    (lambda f: f.write_bytes(f.read_bytes()[:-1] + b"x"), "or was damaged since"),
])
def test_a_broken_shorter_version_keeps_its_original_off_the_list(world, damage, reason):
    world.joined()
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

    # A picture that ends early under whole sound, and one that goes on.
    early = tmp_path / "early.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-t", "9.5", "-i", str(synthetic_video), "-i", str(synthetic_video),
                    "-map", "0:v", "-map", "1:a", "-c", "copy", str(early)], check=True)
    assert "does not end after the 10.0 s" in fault_of(str(early), 10.0, 1)
    assert "does not end after the 8.0 s" in fault_of(str(whole), 8.0, 1)

    # ffmpeg reports this one's lost frames and still ends as if all was well.
    hole = tmp_path / "hole.mp4"
    hole.write_bytes(data[:len(data) // 2] + bytes(64) + data[len(data) // 2 + 64:])
    assert "does not play without errors" in fault_of(str(hole), 10.0, 1)


@requires_ffmpeg
@pytest.mark.parametrize("rate, gop, name", [("24000/1001", 30, "film.mp4"), ("25", 50, "camera.ts")])
def test_a_clip_up_to_the_end_of_a_video_is_whole(tmp_path, rate, gop, name):
    from moment_miner.probe import probe

    video, clip = tmp_path / name, tmp_path / f"clip-{name}"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    f"testsrc=duration=30:size=160x120:rate={rate}", "-f", "lavfi", "-i",
                    "sine=duration=30", "-c:v", "libx264", "-preset", "veryfast", "-g", str(gop),
                    "-pix_fmt", "yuv420p", "-c:a", "aac", str(video)], check=True)
    end = probe(str(video))["video_duration"]
    export_clip(str(video), 19, end, str(clip))
    assert fault_of(str(clip), end - 19, 1) is None
    assert fault_of(str(clip), end - 19 + 0.5, 1)


@requires_ffmpeg
def test_another_video_of_that_name_is_not_joined_in_its_place(world):
    """Cameras repeat names, so another card's video can lie at the same path."""
    world.mark((2, 3), (7, 8))
    world.shorten()
    first, st = world.video.read_bytes(), world.video.stat()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=duration=10",
                    "-pix_fmt", "yuv420p", str(world.video)], check=True)
    project = world.out / "test_video-short.llc"
    refused = world.mm("cut", "--join", project, "-o", world.out, code=1)
    assert "is not the one it was written for" in refused
    assert not (world.out / "test_video-short.mp4").exists()
    world.video.write_bytes(first)
    os.utime(world.video, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert "0 listed" in world.shorten() and world.listed() == ""


@requires_ffmpeg
def test_a_shorter_version_moved_into_the_footage_is_never_listed(world):
    """Once its original is deleted, it is the only copy."""
    world.joined()
    best = world.video.with_name("best.mp4")
    (world.out / "test_video-short.mp4").rename(best)
    world.index()
    world.mark(video=best)
    output = world.shorten()
    assert f"not judged: {best}: was cut by `mm cut` itself" in output and "0 listed" in output

    # Also when the same project was joined again since.
    world.mm("cut", "--join", world.out / "test_video-short.llc", "-o", world.out)
    output = world.shorten()
    assert f"not judged: {best}: was cut by `mm cut` itself" in output and "1 listed" in output


@requires_ffmpeg
def test_a_healthy_video_with_uneven_frame_times_plays_without_errors(tmp_path):
    """As phones record them."""
    phone = tmp_path / "phone.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=duration=6:size=320x240:rate=30",
                    "-vf", "setpts='(N/30+0.012*mod(N,3)*gt(mod(N,7),2)-0.02*eq(mod(N,11),5))/TB'",
                    "-fps_mode", "vfr", "-enc_time_base", "1:90000", "-video_track_timescale", "90000",
                    "-c:v", "libx264", "-preset", "ultrafast", str(phone)], check=True)
    assert fault_of(str(phone), 6.0, 1) is None


@requires_ffmpeg
def test_a_shorter_version_that_cannot_be_opened_does_not_end_the_run(world, monkeypatch):
    def unreadable(path):
        raise OSError("Input/output error")

    world.joined()
    monkeypatch.setattr(module, "checksum", unreadable)
    assert "cannot be read (Input/output error)" in world.shorten()


@requires_ffmpeg
def test_a_list_never_replaces_one_of_the_same_second(world, monkeypatch):
    now = module.datetime.now()
    monkeypatch.setattr(module, "datetime", types.SimpleNamespace(now=lambda: now))
    world.mark()
    world.shorten()
    world.shorten()
    assert len(list(world.out.glob("free-space_*.txt"))) == 2
    assert len(list(world.out.glob("free-space_*/001.jpg"))) == 2


@requires_ffmpeg
def test_a_project_of_a_name_with_a_space_can_be_given_to_make(world):
    spaced = world.video.with_name("my clip.mp4")
    world.video.rename(spaced)
    world.index()
    world.mark((2, 3), video=spaced)
    world.shorten()
    project = world.out / "my_clip-short.llc"
    assert f"<- {spaced} 1 part(s)" in world.mm("cut", "--join", project, "-o", world.out)


@requires_ffmpeg
def test_a_joined_search_result_is_no_shorter_version(world):
    project = world.out / "test_video-short.llc"
    world.out.mkdir()
    _llc(project, world.video, (1.0, 3.0))
    world.mm("cut", "--join", project, "-o", world.out)
    world.mark((0, 10))
    assert "0 listed, 1 kept whole" in world.shorten()


@requires_ffmpeg
@pytest.mark.parametrize("worked_on", ["label", "other label file", "project", "other project",
                                       pytest.param("project that is gone", marks=requires_unix),
                                       "project in the output folder",
                                       "cut", "cut elsewhere", "joined elsewhere", "earlier project"])
def test_a_video_the_user_worked_on_is_never_called_useless(world, worked_on):
    beside, options = world.video.parent, []
    if worked_on == "other label file":
        labels = world.data / "mine.csv"
        labels.write_text("query,video,start,end\nflip,test_video.mp4,1,2\n")
        options = ["--labels", labels]
    elif worked_on == "cut elsewhere":
        world.manifest.add_export(world.data / "cuts" / "x" / "02_test_video-00.00.01.000-00.00.02.000.mp4")
    elif worked_on == "joined elsewhere":
        (world.data / "work").mkdir()
        _llc(world.data / "work" / "best of.llc", world.video, (1.0, 2.0))
        world.mm("cut", "--join", world.data / "work" / "best of.llc", "-o", world.data / "work")
    elif worked_on == "label":
        (world.data / "labels.csv").write_text("query,video,start,end\nflip,test_video.mp4,,\n")
    elif worked_on == "project":
        (beside / "test_video-proj.llc").write_text("{broken")
    elif worked_on == "project that is gone":
        (beside / "test_video-proj.llc").symlink_to(beside / "nowhere")
    elif worked_on == "project in the output folder":
        world.out.mkdir()
        _llc(world.out / "test_video-proj.llc", world.video, (1.0, 2.0))
    elif worked_on == "other project":
        (beside / "best of.llc").write_text("{mediaFileName: 'test_video.mp4', cutSegments: []}")
    elif worked_on == "cut":
        (beside / "test_video-00.00.01.000-00.00.02.000.mp4").write_bytes(b"x")
    else:
        world.mark((2, 3))
        world.shorten()
        (world.out / "test_video-short.llc").unlink()
    world.mark()
    output = world.shorten(*options)
    assert "labelled, cut, shortened, named to `mm best` or in a LosslessCut project" in output and "0 listed" in output


@requires_ffmpeg
@pytest.mark.parametrize("copy", [False, True])
def test_a_name_that_looks_like_a_cut_of_the_old_one_makes_no_cut(world, copy):
    other = world.video.with_name("test_video-beach.mp4")
    if copy:
        shutil.copy(world.video, other)
    else:
        world.video.rename(other)
    world.mm("index", other.parent, "--backend", "mock", "--no-asr", "--no-estimate")
    world.mark(video=other)
    output = world.shorten()
    assert "not listed" not in output and str(other) in world.listed()
    if copy:  # Now a real cut has the name, and no `mm index` ran since.
        other.write_bytes(b"a cut")
        assert f"not listed: {world.video}: " in world.shorten()


@requires_ffmpeg
@pytest.mark.parametrize("to", ["renamed.mp4", "2024/test_video.mp4", "2024/renamed.mp4",
                                "../moved/renamed.mp4"])
@pytest.mark.parametrize("known_by", ["label", "project"])
@pytest.mark.parametrize("shorter", [False, True])
def test_a_renamed_or_moved_video_keeps_what_the_user_made_for_it(world, to, known_by, shorter):
    if shorter:
        world.joined()
    else:
        world.mark()
    if known_by == "label":
        (world.data / "labels.csv").write_text("query,video,start,end\nflip,test_video.mp4,4.5,5.5\n")
    else:
        _llc(world.video.with_name("test_video-proj.llc"), "test_video.mp4", (4.0, 6.0))
    if "moved" in to:  # its folder too, with the project in it
        world.manifest.forget(str(world.video))
        world.video.parent.rename(world.video.parents[1] / "moved")
        world.video = world.video.parents[1] / "moved" / "test_video.mp4"
    now = world.video.with_name(Path(to).name) if "moved" in to else world.video.parent / to
    now.parent.mkdir(exist_ok=True)
    world.video.rename(now)
    world.manifest.scan(now.parent)
    world.manifest.forget(str(world.video))
    world.manifest.mark_done(str(now), 10.0, SETTINGS)
    output = world.mm("shorten", now.parent, "-o", world.out)
    assert f"not listed: {now}: " in output and "0 listed" in output
    assert ("what names test_video.mp4 counts too" in output) == (now.name != "test_video.mp4")
    assert (f"what lies in {world.video.parent} counts too" in output) == ("2024" in to)


@requires_ffmpeg
@pytest.mark.parametrize("before", [
    pytest.param("unreadable", marks=requires_permissions), "a file", "gone"])
def test_a_video_that_was_in_a_folder_which_cannot_be_read_is_not_listed(world, before):
    world.mark()
    old, now = world.video.parent, world.video.parents[1] / "new" / "renamed.mp4"
    now.parent.mkdir()
    world.video.rename(now)
    world.manifest.scan(now.parent)
    world.manifest.forget(str(world.video))
    world.manifest.mark_done(str(now), 10.0, SETTINGS)
    if before == "unreadable":
        old.chmod(0)
    else:
        old.rename(old.with_name("elsewhere"))
    if before == "a file":
        old.touch()
    output = world.mm("shorten", now.parent, "-o", world.out)
    if before == "unreadable":
        old.chmod(0o755)
        assert f"not listed: {now}: {old} cannot be read" in output
    assert f"{int(before != 'unreadable')} listed" in output


@requires_ffmpeg
def test_a_project_under_the_old_name_counts_after_its_folder_moved_too(world):
    world.mark()
    _llc(world.video.with_name("test_video-proj.llc"), "test_video.mp4", (4.0, 6.0))
    renamed = world.video.rename(world.video.with_name("renamed.mp4"))
    world.index()
    world.manifest.forget(str(world.video))
    folder = renamed.parent.rename(renamed.parent.with_name("elsewhere"))
    world.manifest.scan(folder)
    world.manifest.mark_done(str(folder / "renamed.mp4"), 10.0, SETTINGS)
    world.manifest.forget(str(renamed))
    output = world.mm("shorten", folder, "-o", world.out)
    assert "not listed" in output and "0 listed" in output


@requires_ffmpeg
@pytest.mark.parametrize("pattern, listed", [
    ("archive/", 0), ("*.mp4", 0), ("{video}", 0), ("./test_video.mp4", 0), ("family/", 1),
    ("rchive/", 1)])
def test_a_protected_folder_is_never_listed(world, pattern, listed):
    world.mark()
    pattern = pattern.format(video=world.video)
    output = world.shorten("--protect", pattern)
    assert f"{listed} listed" in output
    assert f"{1 - listed} video(s)" in next(l for l in output.splitlines() if "protected: " in l)
    assert not listed or f"{pattern} (0 video(s))" in world.listed()


def test_a_protected_path_counts_from_the_folder_and_from_the_root(tmp_path):
    videos = tmp_path / "Videos"
    video = str(videos / "trips" / "family" / "a.mp4")
    for pattern in ("trips/family/", "./trips/family", str(videos / "trips"), "family/"):
        assert video in Protected([pattern], videos), pattern
    assert video in Protected(["family/"], videos / "trips" / "family")
    for pattern in ("trips/fam", "/family/", "other/"):
        assert video not in Protected([pattern], videos), pattern
    assert video not in Protected(["family/", "!a.mp4"], videos)

    with pytest.raises(ValueError, match="write the whole path"):
        Protected(["~/Videos/family/"], videos)


@requires_unix
def test_a_protected_path_may_go_through_a_link(tmp_path):
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "Videos")
    assert str(tmp_path / "Videos/trips/family/a.mp4") in Protected([str(link / "trips/family/")], link)


def test_a_protected_path_may_be_written_as_windows_does():
    assert gitignore([r"D:\Films\trips"]).match_file("D:/Films/trips/a.mp4")


@requires_ffmpeg
@pytest.mark.parametrize("value", ["['archive/']", "archive/"])
def test_a_profile_can_protect_folders(world, value):
    world.mark()
    (world.data / "profiles").mkdir()
    (world.data / "profiles" / "mine.yaml").write_text(f"shorten:\n  protect: {value}\n")
    assert "0 listed" in world.shorten("--profile", "mine")
    assert "0 listed" in world.shorten("--profile", "mine", "--protect", "travel/")


def test_a_folder_in_a_profile_that_yaml_reads_as_a_number_is_refused(world):
    """`2024_05` would silently protect a folder 202405."""
    (world.data / "profiles").mkdir()
    (world.data / "profiles" / "mine.yaml").write_text("shorten:\n  protect: [archive/, 2024_05]\n")
    output = world.shorten("--profile", "mine", code=2)
    assert "protect holds 202405" in output and "in quotes" in output


@requires_ffmpeg
def test_a_repeatable_key_left_empty_in_a_profile_sets_nothing(world):
    world.mark()
    (world.data / "profiles").mkdir()
    (world.data / "profiles" / "mine.yaml").write_text("shorten:\n  protect:\n  #  - archive/\n")
    assert "1 listed" in world.shorten("--profile", "mine")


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
        world.manifest.mark_error(str(world.video), "boom", "mock")
    elif state == "gone":
        world.video.unlink()
    output = world.shorten()
    assert f"not judged: {world.video}: " in output and reason in output
    assert "0 listed, 0 kept whole, 1 not judged" in output and world.listed() == ""


@requires_ffmpeg
@pytest.mark.parametrize("judged, reached", [(16.0, True), (6.0, False)])
def test_a_video_is_judged_by_its_picture_when_the_sound_goes_on(world, judged, reached):
    longer = world.video.with_name("longer.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(world.video), "-f", "lavfi", "-i", "sine=d=24",
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", str(longer)], check=True)
    longer.replace(world.video)
    world.manifest.scan(world.video.parent)
    world.manifest.mark_done(str(world.video), 24.0, SETTINGS)
    # `mm mark` looks at the segments, of which the last one here begins at 8 s.
    world.mark((2, 3), judged=judged)
    output = world.shorten()
    assert ("1 shortened" in output) is reached, output
    assert ("cannot be read to its end" in output) is not reached
    if reached:
        [part] = json.loads((world.out / "test_video-short.llc").read_text())["cutSegments"]
        assert (part["start"], part["end"]) == (1.0, 4.0)


@requires_ffmpeg
def test_a_picture_after_the_end_that_the_file_names_was_not_judged(world):
    """With B-frames, an MP4 names an end that is too early by as long as the last picture waits."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=320x240:rate=1:duration=6,settb=1/1000,"
                    "setpts='if(eq(N,5),70,N*10)/TB'", "-f", "lavfi", "-i", "sine=d=72",
                    "-c:v", "libx264", "-bf", "2", "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
                    "-enc_time_base:v", "1:1000", str(world.video)], check=True)
    assert picture_end(probe(str(world.video))) < 68
    world.manifest.scan(world.video.parent)
    world.manifest.mark_done(str(world.video), 72.0, SETTINGS)
    world.mark((2, 3), judged=68.0)
    assert "cannot be read to its end" in world.shorten()


@requires_ffmpeg
def test_a_video_without_a_part_to_leave_out_is_left_as_it_is(world):
    world.mark((0, 10))
    output = world.shorten()
    assert "0 shortened" in output and "1 kept whole" in output
    assert not list(world.out.glob("*.llc"))


@requires_ffmpeg
def test_a_clip_of_every_part_is_a_shorter_version_too(world):
    assert world.cut().count("test_video-00") == 2
    assert "0 shortened, 0 with a project from an earlier run, 1 listed" in world.shorten()
    text = world.listed()
    assert "00:00:10" in text and text.count("00:00:03  ") == 2
    assert text.count(f"{world.out}{os.sep}test_video-00") == 2

    # The user split one of the parts.
    project = world.out / "test_video-short.llc"
    _llc(project, world.video, (1.0, 2.0), (2.0, 4.0), (6.0, 9.0))
    world.mm("cut", project, "-o", world.out / "split")
    assert "1 listed" in world.shorten()

    first = min(world.out.glob("split/test_video-00*.mp4"))
    clip = world.video.with_name("clip.mp4")
    shutil.copy(first, clip)
    first.unlink()
    output = world.shorten()
    assert f"has {first}, which is not found" in output and "0 listed" in output
    # The clip may be the only copy left, so it is not judged.
    world.index()
    world.mark(video=clip)
    assert f"not judged: {clip}: was cut by `mm cut` itself" in world.shorten()


@requires_ffmpeg
@pytest.mark.parametrize("options", [["--no-smart"], ["--re-encode", "--crf", "40"], None])
def test_clips_that_are_not_every_part_in_full_quality_list_nothing(world, options):
    if options is None:  # the name of one part is taken
        world.out.mkdir()
        (world.out / "test_video-00.00.01.000-00.00.04.000.mp4").write_bytes(b"mine")
        world.mark((2, 3), (7, 8))
        world.shorten()
        world.mm("cut", world.out / "test_video-short.llc", "-o", world.out, code=1)
    else:
        world.cut(*options)
    output = world.shorten()
    assert "waits for `mm cut`: " in output and "0 listed" in output


@requires_ffmpeg
def test_a_cut_that_misses_a_part_says_how_to_get_a_shorter_version(world, tmp_path):
    advice, project = "cut it into another folder", world.out / "test_video-short.llc"
    world.out.mkdir()
    (world.out / "test_video-00.00.01.000-00.00.04.000.mp4").write_bytes(b"mine")
    world.mark((2, 3), (7, 8))
    world.shorten()
    assert advice in world.mm("cut", project, "-o", world.out, code=1)
    assert advice not in world.mm("cut", project, "--no-smart", "-o", world.out, code=1)
    (world.out / "test_video-short.mp4").write_bytes(b"mine")
    assert advice in world.mm("cut", project, "--join", "-o", world.out, code=1)
    assert advice not in world.mm("cut", project, "-o", tmp_path / "whole")
    assert " 1 listed" in world.shorten()
    assert advice not in world.mm("cut", project, "-o", tmp_path / "whole", code=1)


@requires_ffmpeg
@pytest.mark.parametrize("command, project", [("best", "test_video-best.llc"), ("shorten", "test_video-short.llc")])
def test_a_project_that_another_run_writes_just_now_is_kept(world, monkeypatch, command, project):
    """And what is noted of that name stays as it was: with the parts of this run, the video
    could be listed for a project that does not hold them."""
    world.mark((2, 3), (7, 8))
    this, write = world.manifest.id_of(world.video), export.write_text
    world.manifest.add_shorter(world.out / project, this, [(0.0, 1.0)])
    before = world.manifest.project_notes(world.out / project)

    def after_the_other_run(path, *args, **kwargs):
        path.write_text("of the other run")
        write(path, *args, **kwargs)

    monkeypatch.setattr(export, "write_text", after_the_other_run)
    said = world.mm(command, world.video, "-o", world.out, code=1)
    assert project in said and "the name was taken" in said
    assert "project: " not in said
    assert [p.read_text() for p in world.out.glob("*.llc")] == ["of the other run"]
    assert world.manifest.project_notes(world.out / project) == before


@requires_ffmpeg
def test_all_that_was_noted_of_a_project_is_put_back(world):
    project, this = world.out / "a.llc", world.manifest.id_of(world.video)
    world.manifest.add_shorter(project, this, [(0.0, 1.0)])
    world.manifest.add_shorter_files(project, str(world.video), [(str(world.video), [(0.0, 1.0)])])
    world.manifest.add_best(project, this)
    before = world.manifest.project_notes(project)
    assert [len(rows) for rows in before.values()] == [1, 1, 1, 0]
    world.manifest.add_shorter(project, "another video", [(2.0, 3.0)])
    world.manifest.add_best(project, "another video")
    world.manifest.add_project(project, "another video", "/elsewhere/a.mp4")
    world.manifest.put_back(project, before)
    assert world.manifest.project_notes(project) == before


@requires_ffmpeg
def test_a_project_of_a_run_stopped_right_after_it_is_known(world, monkeypatch):
    """Else its video could be listed, although a project holds a part of it."""
    world.mark((2, 3))
    write = export.write_text

    def stopped(*args, **kwargs):
        write(*args, **kwargs)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(export, "write_text", stopped)
        world.mm("best", world.video, "-o", world.out / "best", code=1)
        world.shorten(code=1)
    this = world.manifest.id_of(world.video)
    [short] = world.manifest.shorter_versions(this)
    assert short["project"].endswith("test_video-short.llc") and world.manifest.best_projects(this)
    world.mark()
    assert "or in a LosslessCut project" in world.shorten() and "NOTHING" not in world.listed()


@requires_ffmpeg
def test_runs_of_one_data_folder_write_their_projects_one_after_the_other(world, monkeypatch):
    world.mark((2, 3))
    other, waited = guard.Lock(world.data, "projects"), guard.Lock.take
    assert other.take()
    monkeypatch.setattr(guard.Lock, "take", lambda self, wait=0: waited(self, min(wait, .2)))
    assert "another mm command" in world.mm("best", world.video, "-o", world.out, code=1)
    assert not list(world.out.glob("*.llc"))
    assert not world.manifest.best_projects(world.manifest.id_of(world.video))
    other.release()
    world.mm("best", world.video, "-o", world.out)


@requires_ffmpeg
def test_best_keeps_one_part_of_one_video_and_never_lists_its_original(world):
    assert "not marked, `mm mark` it first" in world.mm("best", world.video, "-o", world.out, code=1)
    world.mark((2, 3), (7, 8))
    assert "is a directory" in world.mm("best", world.video.parent, "-o", world.out, code=2)
    world.mm("best", world.video, "-o", world.out)
    project = world.out / "test_video-best.llc"
    [segment] = json.loads(project.read_text())["cutSegments"]
    assert segment == {"start": 1.0, "end": 4.0, "name": ""}

    # The project may hold the user's corrections by now, so it is not written again.
    before = project.read_text()
    assert "the name was taken" in world.mm("best", world.video, "-o", world.out, code=1)
    assert project.read_text() == before

    world.mm("cut", project, "-o", world.out)
    assert "00:00:10 -> 00:00:06" in world.shorten()
    assert "0 listed" in world.shorten() and world.listed() == ""


@requires_ffmpeg
def test_a_video_named_to_best_is_not_listed_as_useless(world):
    world.mark()
    world.mm("best", world.video, "-o", world.out)
    output = world.shorten()
    assert "0 listed" in output and "nothing worth keeping found, but it is" in output


@requires_ffmpeg
def test_best_projects_of_two_videos_of_one_name_are_cut_from_their_own(world):
    other = world.video.parent / "cardB" / world.video.name
    other.parent.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(world.video), "-c", "copy",
                    "-metadata", "title=another", str(other)], check=True)
    world.index()
    for video in (world.video, other):
        world.mark((2, 3), video=video)
        world.mm("best", video, "-o", world.out)
    for name, video in (("test_video-best", world.video), ("test_video-best_2", other)):
        # What LosslessCut exports holds the bare name of the video.
        project = world.out / f"{name}.llc"
        project.write_text(json.dumps({"version": 2, "mediaFileName": video.name,
                                       "cutSegments": [{"start": 1.0, "end": 4.0, "name": ""}]}))
        assert f"<- {video} " in world.mm("cut", project, "-o", world.out / name)


@requires_ffmpeg
def test_the_list_says_when_the_user_kept_less_and_is_no_permission_to_delete(world):
    world.mark((2, 3), (7, 8))
    world.shorten()
    project = world.out / "test_video-short.llc"
    _llc(project, world.video, (1.0, 4.0))
    world.mm("cut", project, "-o", world.out)
    assert "1 listed" in world.shorten()
    assert "LESS THAN `mm mark` WOULD KEEP" in world.listed()
    assert "NOT PERMISSION TO DELETE" in world.listed().splitlines()[0]


@requires_ffmpeg
def test_files_cut_from_an_earlier_project_do_not_count_for_a_new_one(world, monkeypatch):
    world.joined()  # holds 1-4 and 6-9 s
    world.mark((2, 8))
    project = world.out / "test_video-short.llc"
    project.unlink()
    with monkeypatch.context() as m:
        m.setattr(export, "write_project", lambda *a: (_ for _ in ()).throw(OSError("disk is full")))
        world.shorten(code=1)
    assert not project.exists()
    assert "0 listed" in world.shorten()


@requires_ffmpeg
def test_a_new_project_leaves_what_was_cut_from_a_lost_one_known(world):
    world.joined()
    (world.out / "test_video-short.llc").unlink()
    away = world.out.rename(world.out.with_name("away"))
    assert "1 shortened" in world.shorten()
    assert [p.name for p in world.out.glob("*.llc")] == ["test_video-short_2.llc"]
    (away / "test_video-short.mp4").rename(world.out / "test_video-short.mp4")
    output = world.shorten()
    assert "1 listed" in output and "not listed" not in output


@requires_ffmpeg
def test_a_shorter_version_that_holds_more_than_a_new_mark_is_listed_and_named(world):
    world.joined()  # holds 1-4 and 6-9 s
    assert "holds more than" not in world.shorten()
    world.mark((2.5, 3), (7, 8))
    output = world.shorten()
    assert "1 listed" in output and "holds more than the last `mm mark` would keep" in output


@requires_ffmpeg
@pytest.mark.parametrize("parts, kept", [
    pytest.param([(1.5, 4), (6, 9)], [(2.5, 3), (7, 8)], id="trimmed-to-what-the-mark-keeps"),
    pytest.param([(0.5, 4), (6, 9)], [(2, 3), (7, 8)], id="made-longer-by-hand"),
    pytest.param([(1, 4), (6, 9)], [], id="nothing-kept"),
])
def test_no_shorter_version_is_promised_that_would_not_be_written(world, parts, kept):
    world.mark((2, 3), (7, 8))
    world.shorten()
    project = world.out / "test_video-short.llc"
    _llc(project, world.video, *parts)
    world.mm("cut", "--join", project, "-o", world.out)
    world.mark(*kept)
    output = world.shorten()
    assert "1 listed" in output and "holds more than" not in output


@requires_ffmpeg
def test_a_project_is_cut_from_its_own_video_and_not_from_one_of_that_name_beside_it(
        world, monkeypatch):
    other = world.video.parent / "cardB" / world.video.name
    other.parent.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(world.video), "-c", "copy",
                    "-metadata", "title=another", str(other)], check=True)
    world.index()
    world.mark((2, 3))
    world.mm("best", world.video, "-o", other.parent)
    project = other.parent / "test_video-best.llc"
    _llc(project, world.video.name, (1.0, 4.0))
    assert f"<- {world.video} " in world.mm("cut", project, "-o", world.out)
    world.video.rename(world.data / "unplugged.mp4")
    assert "is not the one it was written for" in world.mm(
        "cut", project, "-o", world.data / "clips", code=1)

    def damaged(path):
        raise OSError("input/output error")

    other.touch()  # so its content has to be read to know which video it is
    with monkeypatch.context() as m:
        m.setattr("moment_miner.manifest.fingerprint", damaged)
        assert "cannot be read (input/output error)" in world.mm(
            "cut", project, "-o", world.data / "clips", code=1)

    # A project that mm did not write means the video beside it, indexed or not.
    project = project.rename(project.with_name("mine.llc"))
    assert f"<- {other} " in world.mm("cut", project, "-o", world.data / "clips")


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


def test_a_cut_is_known_by_its_videos_name():
    phone = Path("20260101_120000.mp4")
    for cut in ("20260101_120000-00.00.01.000-00.00.02.000.mp4", "02_20260101_120000-x.mp4",
                "20260101_120000-proj.llc"):
        assert module._named_after(phone, cut), cut
    assert module._named_after(Path("my clip.mp4"), "my_clip-kong-vault.llc")
    assert not module._named_after(phone, "120000-00.00.01.000.mp4")
    assert not module._named_after(phone, "20260101_120000.mp4")


@requires_ffmpeg
def test_a_project_exported_from_losslesscut_still_finds_its_video(world):
    """LosslessCut writes the video's bare name, wherever the project is."""
    twin = world.video.parent / "day2" / world.video.name
    twin.parent.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(world.video), "-c", "copy", "-t", "9.9",
                    str(twin)], check=True)
    world.index()
    world.mark((2, 3))
    world.shorten()
    project = world.out / "test_video-short.llc"
    _llc(project, world.video.name, (1.0, 5.0))
    output = world.mm("cut", "--join", project, "-o", world.out)
    assert f"<- {world.video} 1 part(s), 00:00:04" in output
    assert "1 listed" in world.shorten()

    # Which of the two another project means is not known.
    other = world.out / "test_video-flip.llc"
    _llc(other, world.video.name, (1.0, 2.0))
    assert "is not there" in world.mm("cut", other, "-o", world.out, code=1)
    # Nor while the index holds one that is out of reach.
    twin.unlink()
    assert "export the project into the folder of its video" in world.mm(
        "cut", other, "-o", world.out, code=1)
    world.mm("prune", "--yes")
    assert f"<- {world.video} 00:00:01" in world.mm("cut", other, "-o", world.out)

    # A project that names a folder means the video in that folder.
    _llc(other, f"../gone/{world.video.name}", (3.0, 4.0))
    assert "is not there" in world.mm("cut", other, "-o", world.out, code=1)


@requires_ffmpeg
def test_a_run_stopped_while_it_writes_a_project_can_be_repeated(world, monkeypatch):
    def full(*args):
        raise OSError("no space left on device")

    world.mark((2, 3))
    with monkeypatch.context() as m:
        m.setattr(export, "write_project", full)
        assert "no space left" in world.shorten(code=1)
    assert "1 shortened" in world.shorten()
    world.mm("cut", "--join", world.out / "test_video-short.llc", "-o", world.out)
    assert "1 listed" in world.shorten()


def test_what_is_worth_keeping_is_compared_to_a_twentieth_of_a_second():
    parts = [(1.0, 4.0), (6.0, 9.0)]
    assert not lacks(parts, [])
    assert not lacks(parts, [(1.0, 2.0), (2.0, 4.04), (7.0, 8.0)])
    assert lacks(parts, [(3.0, 4.2)]) and lacks(parts, [(4.0, 6.0)]) and lacks(parts, [(1.0, 9.0)])


@requires_ffmpeg
@pytest.mark.parametrize("change, reason", [
    ("LosslessCut saved more beside the video", "lacks parts that"),
    ("LosslessCut saved more in its working folder", "lacks parts that"),
    ("a labelled moment", "lacks a moment that you labelled"),
    ("the original can no longer be read", "its original, which cannot be read"),
    ("the project holds more now", "lacks parts that"),
    ("a project that cannot be read", "cannot be compared with"),
    ("the best part, corrected by hand", "lacks parts that"),
    ("marked again", "lacks some of what this run keeps"),
])
def test_a_shorter_version_that_lacks_something_worth_keeping_lists_nothing(world, change, reason):
    world.joined()
    if "beside" in change:
        _llc(world.video.with_name("test_video-proj.llc"), world.video, (1.0, 5.0), (6.0, 9.0))
    elif "working folder" in change:
        _llc(world.out / "test_video-proj.llc", "test_video.mp4", (1.0, 5.0), (6.0, 9.0))
    elif "labelled" in change:
        (world.data / "labels.csv").write_text("query,video,start,end\nflip,test_video.mp4,4.5,5.5\n")
    elif "original" in change:
        st = world.video.stat()
        world.video.write_bytes(bytes(st.st_size))
        os.utime(world.video, ns=(st.st_atime_ns, st.st_mtime_ns))
    elif "holds" in change:
        _llc(world.out / "test_video-short.llc", world.video, (1.0, 4.0), (6.0, None))
    elif change.startswith("a project"):
        world.video.with_name("test_video-proj.llc").write_text("{broken")
    elif "best" in change:
        world.mm("best", world.video, "-o", world.data / "elsewhere")
        assert "1 listed" in world.shorten()
        for f in world.out.glob("free-space_*"):
            f.unlink()
        _llc(world.data / "elsewhere" / "test_video-best.llc", world.video, (1.0, 5.0))
    else:
        world.mark((2, 3), (4, 5))
    output = world.shorten()
    assert f"not listed: {world.video}: its shorter version" in output and reason in output
    assert "0 listed" in output and world.listed() == ""


@requires_ffmpeg
def test_parts_the_user_removed_before_the_join_do_not_keep_the_original(world):
    """The user has the last word on what is worth keeping."""
    world.mark((2, 3), (7, 8))
    world.shorten()
    for f in (world.out / "test_video-short.llc", world.video.with_name("test_video-proj.llc")):
        _llc(f, world.video, (1.0, 4.0))
    world.mm("cut", "--join", world.out / "test_video-short.llc", "-o", world.out)
    assert "1 listed" in world.shorten()


@requires_ffmpeg
def test_two_videos_of_one_name_get_their_own_projects_in_every_run(world):
    twin = world.video.parent / "day2" / world.video.name
    twin.parent.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(world.video), "-c", "copy", "-t", "9.9",
                    str(twin)], check=True)
    world.joined()
    world.index()
    world.mark((2, 3), video=twin)
    output = world.shorten()
    assert "1 shortened, 0 with a project from an earlier run, 1 listed" in output
    assert sorted(p.name for p in world.out.glob("*.llc")) == ["test_video-short.llc",
                                                               "test_video-short_2.llc"]
    # The first one's project is gone, its shorter video is not.
    (world.out / "test_video-short.llc").unlink()
    (world.out / "test_video-short_2.llc").unlink()
    assert "1 shortened, 0 with a project from an earlier run, 1 listed" in world.shorten()
    assert [p.name for p in world.out.glob("*.llc")] == ["test_video-short_2.llc"]


@requires_ffmpeg
@pytest.mark.parametrize("fault", ["FFmpegTimeout", "FFmpegKilled"])
def test_a_shorter_version_ffmpeg_does_not_finish_does_not_end_the_run(world, monkeypatch, fault):
    def stops(*args, **kwargs):
        raise getattr(module.ffbin, fault)("ffmpeg stopped")

    world.joined()
    monkeypatch.setattr(module.ffbin, "run_while_growing", stops)
    output = world.shorten()
    assert "does not play to its end (ffmpeg stopped)" in output and "0 listed" in output


@requires_ffmpeg
def test_sound_after_the_last_picture_does_not_make_a_shorter_version_too_short(world):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=duration=10:size=320x240:rate=25", "-f", "lavfi", "-i",
                    "sine=duration=10.6", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
                    str(world.video)], check=True)
    world.manifest.scan(world.video.parent)
    world.manifest.mark_done(str(world.video), 10.6, SETTINGS)
    world.mark((8, 11), judged=10.6)
    world.shorten()
    world.mm("cut", "--join", world.out / "test_video-short.llc", "-o", world.out)
    assert "1 listed" in world.shorten()


@requires_ffmpeg
def test_a_last_picture_that_stays_while_the_sound_goes_on_is_no_fault(tmp_path):
    video, clip = tmp_path / "tail.mp4", tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=duration=4:size=192x128:rate=25", "-f", "lavfi", "-i",
                    "sine=duration=10", "-c:v", "libx264", str(video)], check=True)
    export_clip(str(video), 3, 8, str(clip))
    assert fault_of(str(clip), 1.0, 1, held=4.0) is None
    assert "does not end after" in fault_of(str(clip), 1.0, 1, held=3.0)


def test_a_folder_without_an_indexed_video_ends_in_one_line(tmp_path):
    (tmp_path / "empty").mkdir()
    result = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "shorten",
                                       str(tmp_path / "empty")])
    assert result.exit_code == 1 and "no indexed video" in result.output


@requires_unix  # Windows allows no backslash in a name.
@requires_ffmpeg
@pytest.mark.parametrize("name, label", [
    ("AC\\DC.mp4", "AC\\DC.mp4"), ("C1.MP4", "2026\\C1.MP4"), ("C1.MP4", "D:\\2026\\C1.MP4")])
def test_a_label_with_a_backslash_protects_its_video(world, name, label):
    video = world.video.rename(world.video.with_name(name))
    world.index()
    world.mark(video=video)
    (world.data / "labels.csv").write_text(f"query,video,start,end\nkong,{label},2,3\n")
    assert "0 listed" in world.shorten() and world.listed() == ""


@requires_ffmpeg
def test_labels_that_cannot_be_read_stop_the_run(world):
    """They say which videos the user has worked on."""
    world.mark()
    (world.data / "labels.csv").write_text("video\n")
    assert "labels CSV needs columns" in world.shorten(code=1)
    assert world.listed() == ""


@requires_unix
@requires_ffmpeg
def test_projects_in_a_container_are_noted_by_their_host_path(world, monkeypatch):
    monkeypatch.setenv("MM_HOST_PATHS", f"{world.video.parent}=/host/films;{world.out}=/host/out")
    world.mark((2, 3), (7, 8))
    world.shorten()
    world.mm("cut", "--join", "/host/out/test_video-short.llc", "-o", "/host/out")
    [row] = world.manifest.shorter_versions(world.manifest.video(str(world.video))["id"])
    [file] = row["files"]
    assert (row["project"], file["file"]) == ("/host/out/test_video-short.llc",
                                              "/host/out/test_video-short.mp4")
    assert "1 listed" in world.shorten("--protect", "archive/")
    assert "/host/films/test_video.mp4" in world.listed()
    assert "for /host/films\n" in world.listed()


@requires_unix
@requires_ffmpeg
def test_a_join_counts_when_the_output_folder_is_also_the_footage_folder(world, monkeypatch, tmp_path):
    """The container then sees the video under two mounts."""
    second = tmp_path / "second_mount"
    second.symlink_to(world.video.parent)
    monkeypatch.setenv("MM_HOST_PATHS", f"{world.video.parent}=/host/films")
    world.mark((2, 3), (7, 8))
    world.manifest.add_shorter(world.video.with_name("p.llc"), "x", [])
    from moment_miner.hostpaths import on_host
    assert on_host(world.video) == "/host/films/test_video.mp4"
    row_id = world.manifest.video(str(world.video))["id"]
    project = world.video.with_name("test_video-short.llc")
    world.manifest.add_shorter(project, row_id, [(1.0, 4.0)])
    monkeypatch.setenv("MM_HOST_PATHS", f"{world.video.parent}=/host/films;{second}=/host/films")
    (second / "j.mp4").write_bytes(b"joined")
    world.manifest.add_shorter_files(project, str(second / world.video.name),
                                     [(second / "j.mp4", [(1.0, 4.0)])])
    [row] = world.manifest.shorter_versions(row_id)
    [file] = row["files"]
    assert file["parts"] == [(1.0, 4.0)] and file["file"] == "/host/films/j.mp4"


@requires_ffmpeg
@pytest.mark.parametrize("name", ["test_video.mp4.llc", "test_video.llc", "the jump.LLC"])
@pytest.mark.parametrize("shorter", [False, True])
def test_any_project_of_a_video_in_the_output_folder_counts(world, name, shorter):
    world.joined() if shorter else world.mark()  # The shorter version holds 1-4 and 6-9 s.
    world.out.mkdir(exist_ok=True)
    _llc(world.out / name, "test_video.mp4", (4.5, 5.5))
    said = world.shorten()
    assert " 0 listed" in said and "not listed: " in said
    (world.out / name).unlink()
    assert " 1 listed" in world.shorten()


@requires_ffmpeg
def test_the_projects_of_two_videos_of_one_name_do_not_keep_each_other_off_the_list(world):
    other = world.video.parent / "2025" / world.video.name
    other.parent.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-i", world.video, "-c", "copy", "-metadata", "title=other", other],
                   check=True)
    world.index()
    world.mark((2, 3), (7, 8))
    world.mark((5, 6), video=other)
    world.shorten()
    world.mm("cut", *sorted(world.out.glob("*.llc")), "-o", world.out)
    assert " 2 listed" in world.shorten()


@requires_ffmpeg
def test_a_best_project_out_of_reach_keeps_the_original_off_the_list(world, tmp_path):
    world.joined()
    best = tmp_path / "best"
    world.mm("best", world.video, "-o", best)
    _llc(best / "test_video-best.llc", world.video, (4.5, 5.5))
    best.rename(tmp_path / "unplugged")
    said = world.shorten()
    assert " 0 listed" in said and f"cannot be compared with {best / 'test_video-best.llc'}" in said
    # A project that the user deleted is no longer wanted.
    best.mkdir()
    assert " 1 listed" in world.shorten()


@requires_ffmpeg
@pytest.mark.parametrize("shorter", [False, True])
def test_the_list_names_a_folder_that_a_video_was_in_and_that_is_not_found(world, shorter):
    world.joined() if shorter else world.mark()
    old = world.video.parent
    new = old.with_name("new")
    old.rename(new)
    world.manifest.scan(new)
    for p in world.manifest.paths(new):
        world.manifest.mark_done(p, 10.0, SETTINGS)
    assert " 1 listed" in world.mm("shorten", new, "-o", world.out)
    assert f"was in {old}, which is not found" in world.listed()


@requires_ffmpeg
@pytest.mark.parametrize("shorter", [False, True])
def test_a_video_with_two_picture_tracks_is_not_listed(world, shorter):
    two = world.video.with_name("two.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-i", world.video, "-map", "0:v", "-map", "0:v", "-map", "0:a",
                    "-c", "copy", two], check=True)
    world.video.unlink()
    world.index()
    world.mark(*([(2, 3), (7, 8)] if shorter else []), video=two)
    if shorter:
        world.shorten()
        world.mm("cut", world.out / "two-short.llc", "-o", world.out)
    said = world.shorten()
    assert " 0 listed" in said and "it has 2 picture tracks" in said


@requires_ffmpeg
def test_labels_that_name_no_indexed_video_are_said(world):
    world.mark()
    (world.data / "labels.csv").write_text(
        "query,video,start,end\njump,TEST_VIDEO.MP4,1,2\njump,test_video.mp4,1,2\n")
    assert "a label protects nothing, because no indexed video has that name: TEST_VIDEO.MP4\n" in world.shorten()


@requires_ffmpeg
def test_a_shorter_version_without_the_sound_lists_nothing(world, monkeypatch):
    world.joined()
    monkeypatch.setattr(module, "probe", lambda path: {
        **probe(path), "has_audio": str(path) == str(world.video)})
    said = world.shorten()
    assert " 0 listed" in said and "has no sound, and its original has" in said


@requires_ffmpeg
@pytest.mark.parametrize("shorter", [False, True])
def test_a_video_replaced_during_the_run_is_not_listed(world, monkeypatch, shorter):
    world.joined() if shorter else world.mark()
    judged = module._why_not_judged

    def then_replaced(video, marks):
        why = judged(video, marks)
        world.video.write_bytes(world.video.read_bytes() + b"another recording")
        return why
    monkeypatch.setattr(module, "_why_not_judged", then_replaced)
    said = world.shorten()
    assert " 0 listed" in said and "changed during this run" in said


@requires_ffmpeg
def test_an_older_list_is_called_out_of_date_when_nothing_may_go(world):
    world.mark()
    world.shorten()
    [old] = world.out.glob("free-space_*.txt")
    assert "watch it to its end, with its sound" in old.read_text()
    (world.data / "labels.csv").write_text("query,video,start,end\njump,test_video.mp4,1,2\n")
    assert f"out of date: {old}\n" in world.shorten()
    other = world.video.parent / "other"
    other.mkdir()
    shutil.copy(world.video, other)
    world.index()
    assert "out of date" not in world.mm("shorten", other, "-o", world.out)


@requires_ffmpeg
@requires_permissions
def test_projects_in_a_folder_that_cannot_be_read_keep_a_video_off_the_list(world, tmp_path):
    world.joined()
    _llc(world.out / "the jump.llc", "test_video.mp4", (4.5, 5.5))
    world.out.chmod(0o300)
    try:
        said = world.mm("shorten", world.video.parent, "-o", tmp_path / "new")
    finally:
        world.out.chmod(0o755)
    assert " 0 listed" in said and f"{world.out} cannot be read" in said


@requires_ffmpeg
def test_a_project_folder_of_another_video_that_cannot_be_read_stops_nothing(world, tmp_path):
    world.mark()
    away = tmp_path / "away"
    away.mkdir()
    world.manifest.add_shorter(away / "other-short.llc", "another video", [(0, 1)])
    away.chmod(0)
    try:
        assert " 1 listed" in world.shorten()
    finally:
        away.chmod(0o755)


@requires_ffmpeg
@pytest.mark.parametrize("copied", [False, True])
def test_a_project_counts_also_after_its_video_got_a_title(world, tmp_path, copied):
    if copied:
        (world.video.parent / "backup").mkdir()
        shutil.copy2(world.video, world.video.parent / "backup")
        world.index()
    world.mark()
    best = world.out / "test_video-best.llc"
    world.mark((2, 3))
    world.mm("best", world.video, "-o", world.out)
    _llc(best, world.video, (4.5, 5.5))
    titled = tmp_path / "titled.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", world.video, "-map", "0", "-c", "copy",
                    "-metadata", "title=holiday", titled], check=True)
    titled.replace(world.video)
    world.index()
    world.mark()
    assert f"not listed: {world.video}: " in world.shorten()


@requires_ffmpeg
def test_what_was_done_with_a_video_counts_also_when_a_copy_of_the_changed_file_comes_first(world, tmp_path):
    world.mark((2, 3))
    world.mm("best", world.video, "-o", tmp_path / "elsewhere")
    copy = world.video.parent / "a" / "copy.mp4"
    copy.parent.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-i", world.video, "-map", "0", "-c", "copy",
                    "-metadata", "title=holiday", copy], check=True)
    shutil.copy2(copy, world.video)
    world.index()
    world.mark()
    assert " 0 listed, 2 kept whole" in world.shorten()


@requires_ffmpeg
@pytest.mark.parametrize("replaced", [False, True])
def test_what_was_done_with_a_video_counts_also_when_it_was_changed_in_place_and_renamed_later(
        world, tmp_path, replaced):
    world.mark((2, 3))
    world.mm("best", world.video, "-o", tmp_path / "elsewhere")
    before, data = world.video.stat(), bytearray(world.video.read_bytes())
    data[-1] ^= 1
    world.video.write_bytes(data)
    os.utime(world.video, ns=(before.st_atime_ns, before.st_mtime_ns))
    index = ("index", world.video.parent, "--backend", "mock", "--no-asr", "--no-estimate")
    renamed = world.video.with_name("jump.mp4")
    if replaced:
        subprocess.run(["ffmpeg", "-v", "error", "-i", world.video, "-t", "5", "-c", "copy", renamed], check=True)
    assert "'unchanged': 1" in world.mm(*index)
    world.video.replace(renamed)
    world.mm(*index)
    world.mark(video=renamed)
    assert " 0 listed, 1 kept whole" in world.shorten()


@requires_ffmpeg
@pytest.mark.parametrize("did", ["best", "cut", "label"])
def test_what_was_done_with_a_video_counts_also_after_a_new_name_and_two_new_titles(world, tmp_path, did):
    world.mark((2, 3))
    if did == "best":
        world.mm("best", world.video, "-o", tmp_path / "elsewhere")
    elif did == "cut":
        _llc(tmp_path / "mine.llc", world.video, (2, 3))
        world.mm("cut", tmp_path / "mine.llc", "-o", tmp_path / "elsewhere")
    else:
        (world.data / "labels.csv").write_text("query,video,start,end\njump,test_video.mp4,2,3\n")
    renamed = world.video.rename(world.video.with_name("jump.mp4"))
    world.mm("index", renamed.parent, "--backend", "mock", "--no-asr", "--no-estimate")
    for title in ("holiday", "holiday 2026"):
        titled = tmp_path / "titled.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-i", renamed, "-map", "0", "-c", "copy",
                        "-metadata", f"title={title}", titled], check=True)
        titled.replace(renamed)
        world.index()
    world.mark(video=renamed)
    assert f"not listed: {renamed}: nothing worth keeping found, but it is labelled, cut" in world.shorten()
    assert world.listed() == ""


@requires_ffmpeg
@pytest.mark.parametrize("named", ["C:\\\\Videos\\\\test_video.mp4", "..\\\\archive\\\\test_video.mp4"])
def test_a_project_that_names_its_video_as_windows_does_counts(world, named):
    world.mark()
    world.out.mkdir()
    (world.out / "the jump.llc").write_text(
        "{version: 2, mediaFileName: '%s', cutSegments: [{start: 4.5, end: 5.5, name: ''}]}" % named)
    assert " 0 listed" in world.shorten()


@requires_ffmpeg
@requires_unix
def test_a_link_that_leads_to_itself_stops_nothing(world):
    world.mark()
    world.out.mkdir()
    (world.out / "loop.llc").symlink_to(world.out / "loop.llc")
    assert " 1 listed" in world.shorten()


@requires_ffmpeg
def test_a_video_replaced_while_the_stills_are_taken_is_not_on_the_list(world, monkeypatch):
    world.mark()
    take = module.extract_stills

    def then_replaced(path, *args, **kwargs):
        stills = take(path, *args, **kwargs)
        world.video.write_bytes(world.video.read_bytes() + b"another recording")
        return stills
    monkeypatch.setattr(module, "extract_stills", then_replaced)
    said = world.shorten()
    assert " 0 listed" in said and "changed during this run" in said
    assert not list(world.out.glob("free-space_*.txt"))


@requires_ffmpeg
@pytest.mark.parametrize("join", [(), ("--join",)])
def test_clips_from_before_the_video_was_turned_do_not_replace_it(world, join):
    world.cut(*join)
    assert " 1 listed" in world.shorten()
    world.mm("rotate", world.video, "--by", "90")
    world.index()
    said = world.shorten()
    assert " 0 listed" in said and "was cut before the video was turned" in said
    for clip in [f for f in world.out.iterdir() if f.suffix == ".mp4"]:
        clip.rename(world.data / clip.name)
    world.mm("cut", *join, world.out / "test_video-short.llc", "-o", world.out)
    assert " 1 listed" in world.shorten()


@requires_ffmpeg
def test_clips_from_before_the_file_itself_was_turned_do_not_replace_it(world, monkeypatch):
    world.cut()
    assert " 1 listed" in world.shorten()
    # As a program does that writes the rotation into the file and keeps its size and date.
    monkeypatch.setattr(module, "probe", lambda path: {
        **probe(path), **({"rotation": 90} if str(path) == str(world.video) else {})})
    said = world.shorten()
    assert " 0 listed" in said and "was cut before the video was turned" in said


@requires_ffmpeg
def test_an_original_that_cannot_be_read_when_its_clips_are_checked_is_said(world, monkeypatch):
    world.cut()

    def gone(self, path):
        raise OSError(5, "Input/output error", path)
    monkeypatch.setattr(Manifest, "rotation", gone)
    said = world.shorten()
    assert " 0 listed" in said and "cannot be compared with its original, which cannot be read" in said
