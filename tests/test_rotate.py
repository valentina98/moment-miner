import csv
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from moment_miner.cli import main
from moment_miner.export import Encode, export_clip, join_project, write_project
from moment_miner.frames import extract_frames, extract_stills, extract_windows, frame_batches
from moment_miner.manifest import Manifest, fingerprint
from moment_miner.probe import interlaced, probe
from moment_miner.rotate import read_list, suggest, turned

from .conftest import requires_ffmpeg
from .test_windows_and_stills import _changes_after_14_s

pytestmark = requires_ffmpeg
RED, BLUE = [255, 0, 0], [0, 0, 255]
SHOT_AT = "2026-05-09T11:48:11.000000Z"


def lying(path, *options, stored="transpose=cclock", seconds=4):
    """A video of a red sky over blue water, filmed with the camera held upright:
    stored as 320x240, it has to be turned clockwise by 90 degrees."""
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "lavfi", "-i", f"color=red:s=240x160:r=25:d={seconds}",
         "-f", "lavfi", "-i", f"color=blue:s=240x160:r=25:d={seconds}",
         "-f", "lavfi", "-i", f"sine=d={seconds}",
         "-filter_complex", f"[0][1]vstack,{stored}[v]", "-map", "[v]", "-map", "2:a",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "25", "-c:a", "aac", *options, str(path)],
        check=True, capture_output=True)
    return path


@pytest.fixture
def video(tmp_path):
    (tmp_path / "in").mkdir()
    return lying(tmp_path / "in" / "tower.mp4")


@pytest.fixture
def manifest(tmp_path):
    return Manifest(tmp_path / "data" / "manifest.db")


def is_upright(frame):
    h, w, _ = frame.shape
    sky, water = (part[:, w // 4:-w // 4].mean(axis=(0, 1)) for part in (frame[:h // 4], frame[-h // 4:]))
    return np.abs(sky - RED).max() < 50 and np.abs(water - BLUE).max() < 50


def first_frame(clip):
    return extract_stills(str(clip), [0.0], 640)[0]


def put_right(path, rotation=90):
    """What a program does that corrects the file itself: only the bytes change that
    say how to turn the picture, not the size, and here not the time either."""
    s, data = os.stat(path), bytearray(path.read_bytes())
    at = data.index(b"tkhd") + 4 + 40
    matrix = {0: (1, 0, 0, 1), 90: (0, 1, -1, 0), 270: (0, -1, 1, 0)}[rotation]
    for i, value in zip((0, 4, 12, 16), matrix):
        data[at + i:at + i + 4] = (value * 65536).to_bytes(4, "big", signed=True)
    path.write_bytes(data)
    os.utime(path, ns=(s.st_atime_ns, s.st_mtime_ns))
    assert (path.stat().st_size, probe(str(path))["rotation"]) == (s.st_size, rotation)


def mm(tmp_path, *args):
    return CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), *map(str, args)])


def test_every_way_to_read_a_turned_video_gives_it_upright(video, manifest):
    path = str(video)
    assert manifest.rotation(path) is None
    assert not is_upright(first_frame(video))
    manifest.set_rotation(path, 90)
    by = manifest.rotation(path)
    assert by == 90
    still = extract_stills(path, [1.0], 640, by)[0]
    assert still.shape == (320, 240, 3) and is_upright(still)
    assert is_upright(extract_frames(path, 0, 2, rotation=by)[0])
    # One span of the pass over the whole file and one that is sought.
    windows = list(extract_windows(path, [(0.0, 2.0), (1.1, 3.0)], n=4, win=2.0, rotation=by))
    assert len(windows) == 2 and all(is_upright(frames[0]) for *_, frames in windows)
    assert is_upright(next(frame_batches(path, 1.0, rotation=by))[0][0])


@pytest.mark.parametrize("name", ["a.mp4", "a.mov", "a.mkv"])
@pytest.mark.parametrize("way", [{}, {"smart": False}, {"encode": Encode(crf=18)}])
def test_every_cut_of_a_turned_video_plays_upright(tmp_path, name, way):
    video = lying(tmp_path / name, "-metadata", f"creation_time={SHOT_AT}")
    before = video.read_bytes()
    plain, *_ = export_clip(str(video), 1.0, 2.5, str(tmp_path / f"plain-{name}"), **way)
    clip, *_ = export_clip(str(video), 1.0, 2.5, str(tmp_path / f"clip-{name}"), rotation=90, **way)
    assert not is_upright(first_frame(plain)) and is_upright(first_frame(clip))
    # Nothing else is different: the same frames at the same times.
    a, b = ([(t.tolist(), len(f)) for f, t in frame_batches(c, 25.0)] for c in (plain, clip))
    assert a == b
    assert probe(clip)["has_audio"]
    assert probe(clip)["shot_at"] == probe(plain)["shot_at"] == SHOT_AT
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([name, f"plain-{name}", f"clip-{name}"])
    assert video.read_bytes() == before


def test_a_turned_clip_is_not_encoded_again(tmp_path, video):
    def packets(clip, stream, shown):
        return subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", stream, "-show_entries",
             f"packet=data_hash{shown}", "-show_data_hash", "md5", "-of", "csv", str(clip)],
            check=True, capture_output=True).stdout

    plain, clip = (export_clip(str(video), 0.52, 3.2, str(tmp_path / f"{r}.mp4"), rotation=r)[0]
                   for r in (None, 90))
    assert packets(plain, "v", ",pts_time,dts_time") == packets(clip, "v", ",pts_time,dts_time")
    # An MP4 rounds the start of its sound to a millisecond, each time it is written.
    assert packets(plain, "a", "") == packets(clip, "a", "")


def test_a_joined_video_of_a_turned_one_plays_upright(tmp_path):
    (tmp_path / "in").mkdir()
    video = lying(tmp_path / "in" / "tower.mp4", "-metadata", f"creation_time={SHOT_AT}")
    project = tmp_path / "in" / "tower.llc"
    write_project(project, str(video), [{"start": 0.5, "end": 1.0, "name": ""},
                                        {"start": 2.0, "end": 3.0, "name": ""}])
    out, *_ = join_project(project, tmp_path / "out", rotation=lambda path: 90)
    assert is_upright(first_frame(out)) and probe(out)["shot_at"] == SHOT_AT


@pytest.mark.parametrize("smart", [True, False])
def test_a_file_that_cannot_say_how_it_is_turned_has_to_be_encoded(tmp_path, smart):
    video = lying(tmp_path / "a.avi", "-c:v", "mpeg4", "-bf", "0", "-c:a", "mp3")
    out = tmp_path / "clip.avi"
    with pytest.raises(RuntimeError, match="--re-encode"):
        export_clip(str(video), 1.0, 2.0, str(out), smart=smart, rotation=90)
    assert [p.name for p in tmp_path.iterdir()] == ["a.avi"]
    export_clip(str(video), 1.0, 2.0, str(out), encode=Encode(codec="h264"), rotation=90)
    assert is_upright(first_frame(out))


def test_the_two_half_pictures_of_a_turned_frame_are_merged_first(tmp_path):
    video = lying(tmp_path / "a.mp4", "-flags", "+ildct+ilme", "-x264opts", "tff=1",
                  stored="transpose=cclock,setfield=tff")
    assert interlaced(str(video), 0, 2)
    clip, *_ = export_clip(str(video), 1.0, 2.0, str(tmp_path / "clip.mp4"), encode=Encode(crf=18), rotation=90)
    assert not interlaced(clip, 0, 1) and is_upright(first_frame(clip))


@pytest.mark.parametrize("says_so", [True, False])
def test_turning_a_picture_keeps_how_its_colours_are_stored(tmp_path, says_so):
    video = lying(tmp_path / "a.mp4", "-pix_fmt", "yuv422p10le")
    if says_so:
        put_right(video)
    clip, *_ = export_clip(str(video), 1.0, 2.0, str(tmp_path / "clip.mp4"), encode=Encode(crf=18),
                           rotation=None if says_so else 90)
    assert probe(clip)["pix_fmt"] == "yuv422p10le" and is_upright(first_frame(clip))


def test_a_mirrored_video_is_not_turned(tmp_path, video, manifest):
    mirrored = tmp_path / "in" / "selfie.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-display_hflip", "-i", str(video), "-c", "copy", str(mirrored)],
                   check=True)
    with pytest.raises(ValueError, match="mirrored"):
        manifest.set_rotation(str(mirrored), 90)
    assert manifest.rotation(str(mirrored)) is None and not probe(str(video))["mirrored"]


@pytest.mark.parametrize("own, by, shown", [(90, 270, 0), (90, 90, 180), (0, 180, 180)])
def test_a_turn_counts_from_what_the_file_says(tmp_path, video, manifest, own, by, shown):
    put_right(video, own)
    manifest.set_rotation(str(video), by)
    assert manifest.rotation(str(video)) == shown
    stored = extract_stills(str(video), [0.0], 640, 0)
    assert np.array_equal(extract_stills(str(video), [0.0], 640, shown), turned(stored, shown))
    for encode in (None, Encode(crf=0)):
        clip, *_ = export_clip(str(video), 0.0, 1.0, str(tmp_path / f"{bool(encode)}.mp4"),
                               encode=encode, rotation=shown)
        assert np.abs(first_frame(clip).astype(int) - turned(stored, shown)[0]).mean() < 3


@pytest.fixture
def long_video(tmp_path):
    """One whose size, first and last megabyte stay as they are when it is put right."""
    (tmp_path / "in").mkdir()
    video = lying(tmp_path / "in" / "long.mp4", "-qp", "0", seconds=2,
                  stored="transpose=cclock,noise=alls=60:allf=t")
    with open(video, "ab") as f:
        f.write((2 << 20).to_bytes(4, "big") + b"free" + bytes((2 << 20) - 8))
    data = video.read_bytes()
    assert 1 << 20 < data.index(b"tkhd") < len(data) - (1 << 20)
    return video


def test_what_was_set_ends_when_the_file_is_put_right_itself(long_video, manifest):
    path, vid = str(long_video), fingerprint(str(long_video))
    manifest.set_rotation(path, 90)
    put_right(long_video)
    assert fingerprint(path) == vid
    # The file is right by now, so turning it once more would be wrong.
    assert manifest.rotation(path) is None
    assert is_upright(extract_stills(path, [0.0], 640, manifest.rotation(path))[0])


@pytest.mark.parametrize("fixed, indexed_again", [(90, 0), (270, 1)])
@pytest.mark.parametrize("new_id", [True, False])
def test_an_index_reads_a_video_again_only_when_it_is_shown_otherwise(
        tmp_path, request, new_id, fixed, indexed_again):
    video = request.getfixturevalue("video" if new_id else "long_video")

    def index():
        result = mm(tmp_path, "index", video.parent, "--backend", "mock", "--no-asr", "--no-estimate")
        assert result.exit_code == 0, result.output
        return result.output

    index()
    assert mm(tmp_path, "rotate", video, "--by", 90).exit_code == 0
    assert "'indexed': 1" in index()
    assert "'indexed': 0" in index()
    before = fingerprint(str(video))
    put_right(video, fixed)
    assert (fingerprint(str(video)) != before) == new_id
    out = index()
    assert "is forgotten" in out and f"'indexed': {indexed_again}" in out
    assert "is forgotten" not in index()


def test_what_was_set_stays_for_a_copy_that_was_not_put_right(tmp_path, long_video, manifest):
    copy = long_video.with_name("copy.mp4")
    shutil.copy2(long_video, copy)
    manifest.scan(long_video.parent)
    manifest.set_rotation(str(copy), 90)
    put_right(long_video)
    assert manifest.drop_outdated_rotations() == []
    assert (manifest.rotation(str(long_video)), manifest.rotation(str(copy))) == (None, 90)
    put_right(copy)
    assert manifest.drop_outdated_rotations() == [str(copy), str(long_video)]


def test_another_video_under_the_same_name(tmp_path, video, manifest):
    manifest.scan(video.parent)
    manifest.set_rotation(str(video), 90)
    kept = tmp_path / "kept.mp4"
    video.rename(kept)
    lying(video, stored="null")
    put_right(video, 270)
    # Its folder is not scanned yet, so the index still takes it for the old one.
    assert manifest.drop_outdated_rotations() == []
    assert (manifest.rotation(str(video)), manifest.rotation(str(kept))) == (None, 90)
    manifest.scan(video.parent)
    assert manifest.rotation(str(video)) is None
    assert manifest.drop_outdated_rotations() == [str(video)]
    assert manifest.drop_outdated_rotations() == [] and manifest.rotation(str(kept)) == 90


def test_two_videos_that_swap_their_names_keep_what_was_set(tmp_path, video, manifest):
    upright = lying(video.with_name("a.mp4"), stored="null", seconds=3)
    manifest.scan(video.parent)
    manifest.set_rotation(str(video), 90)
    aside = video.rename(tmp_path / "aside.mp4")
    upright.rename(video)
    aside.rename(upright)
    manifest.scan(video.parent)
    assert manifest.drop_outdated_rotations() == []
    assert (manifest.rotation(str(upright)), manifest.rotation(str(video))) == (90, None)


def test_a_file_that_comes_back_from_a_backup_says_that_its_turn_is_gone(tmp_path, video, manifest):
    backup = shutil.copy2(video, tmp_path / "backup.mp4")
    manifest.scan(video.parent)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(backup), "-c", "copy",
                    "-metadata", "title=tower", str(video)], check=True)
    manifest.scan(video.parent)
    manifest.set_rotation(str(video), 90)
    shutil.copy2(backup, video)
    manifest.scan(video.parent)
    assert manifest.drop_outdated_rotations() == [str(video)]


@pytest.mark.parametrize("copied", [True, False])
def test_the_turn_of_a_changed_file_is_never_lost_without_a_word(tmp_path, video, manifest, copied):
    manifest.scan(video.parent)
    manifest.set_rotation(str(video), 90)
    if copied:  # and met before the video itself
        new = video.with_name("a.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-c", "copy",
                        "-metadata", "title=tower", str(new)], check=True)
        shutil.copy2(new, video)
    else:
        put_right(video, 270)
        manifest.scan(video.parent)
        new = video.rename(video.with_name("renamed.mp4"))
    manifest.scan(video.parent)
    assert str(new) in manifest.drop_outdated_rotations()


def test_a_turn_outlives_a_change_that_no_scan_sees(tmp_path, video, manifest):
    before, data = video.stat(), bytearray(video.read_bytes())
    manifest.scan(video.parent)
    manifest.set_rotation(str(video), 90)
    data[-1] ^= 1
    video.write_bytes(data)
    os.utime(video, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert manifest.scan(video.parent)["unchanged"] == 1
    assert manifest.rotation(str(video)) == 90
    manifest.set_rotation(str(video), 0)
    assert not manifest.rotation(str(video))
    manifest.set_rotation(str(video), 180)
    assert manifest.rotation(str(video)) == 180


def test_a_turn_of_a_file_changed_in_place_is_its_own(tmp_path, video, manifest):
    copy = Path(shutil.copy2(video, video.with_name("copy.mp4")))
    manifest.scan(video.parent)
    manifest.set_rotation(str(copy), 90)
    put_right(video, 270)
    manifest.set_rotation(str(video), 0)
    assert manifest.rotation(str(copy)) == 90
    manifest.set_rotation(str(video), 180)
    renamed = video.rename(video.with_name("renamed.mp4"))
    manifest.scan(video.parent)
    assert manifest.rotation(str(renamed)) == 90


def test_a_project_is_cut_after_the_file_was_put_right_itself(tmp_path, video):
    def run(*args):
        result = mm(tmp_path, *args)
        assert result.exit_code == 0, result.output
        return result.output

    index = ("index", video.parent, "--backend", "mock", "--no-asr", "--no-estimate")
    run(*index)
    run("rotate", video, "--by", 90)
    put_right(video)
    assert "is forgotten" in run(*index)
    run("search", "tower", "--backend", "mock", "-k", 1, "-o", tmp_path / "out")
    [project] = (tmp_path / "out").glob("*.llc")
    run("cut", project, "-o", tmp_path / "out")
    [clip] = (tmp_path / "out").glob("*.mp4")
    assert is_upright(first_frame(clip))
    assert "reads 1 video(s) again" in run("rotate", video, "--by", 90)


def test_a_known_video_copied_over_a_turned_one_is_not_reported(tmp_path, video, manifest):
    other = lying(video.with_name("upright.mp4"), stored="null")
    manifest.scan(video.parent)
    manifest.set_rotation(str(video), 90)
    shutil.copy2(other, video)
    manifest.scan(video.parent)
    assert manifest.drop_outdated_rotations() == []
    assert (manifest.rotation(str(video)), manifest.rotation(str(other))) == (None, None)


class Sees:
    """A model for which a photo is upright when its sky is above."""
    name, dim = "sees", 2

    def embed_text(self, texts):
        return np.array([[1.0, 0.0] if "side" not in t else [0.0, 1.0] for t in texts], np.float32)

    def embed_frames(self, frames):
        return np.array([[1.0, 0.0] if is_upright(f) else [0.0, 1.0] for f in frames], np.float32)


@pytest.mark.parametrize("stored, by", [
    ("transpose=cclock", 90), ("transpose=clock", 270), ("null", 0)])
def test_the_suggested_turn_is_the_one_that_puts_a_video_upright(tmp_path, stored, by):
    video = lying(tmp_path / "a.mp4", stored=stored)
    got, stills = suggest(str(video), Sees())
    assert got == by and all(is_upright(f) for f in turned(stills, got))


def test_a_video_that_is_turned_midway_gets_no_suggestion(tmp_path):
    with pytest.raises(RuntimeError, match="changes its shape"):
        suggest(_changes_after_14_s(tmp_path, ["-s", "360x640"]), Sees())


def test_the_list_that_is_suggested_is_the_one_that_turns_the_videos(tmp_path, video, monkeypatch):
    lying(video.with_name("upright.mp4"), stored="null")
    folder, out = video.parent, tmp_path / "list"
    assert "`mm index` it first" in mm(tmp_path, "rotate-suggest", folder, "--backend", "mock").output
    assert mm(tmp_path, "index", folder, "--backend", "mock", "--no-asr", "--no-estimate").exit_code == 0
    monkeypatch.setattr("moment_miner.embeddings.get_backend", lambda name: Sees())
    result = mm(tmp_path, "rotate-suggest", folder, "-o", out)
    assert result.exit_code == 0 and "1 of 2 video(s)" in result.output
    assert sorted(p.name for p in out.iterdir()) == ["001.jpg", "rotate.csv"]
    assert list(csv.DictReader(open(out / "rotate.csv"))) == [
        {"picture": "001.jpg", "video": str(video), "rotate": "90", "file_says": "0"}]
    result = mm(tmp_path, "rotate", out / "rotate.csv")
    assert result.exit_code == 0 and "reads 1 video(s) again" in result.output
    # Never over a list that may be corrected by now, and not suggested once more.
    assert "the name was taken" in mm(tmp_path, "rotate-suggest", folder, "-o", out).output
    assert "none of 2" in mm(tmp_path, "rotate-suggest", folder, "-o", tmp_path / "b").output
    assert not (tmp_path / "b").exists()
    result = mm(tmp_path, "rotate", video, "--by", 0)
    assert "shown as its file says" in result.output
    assert Manifest(tmp_path / "data" / "manifest.db").rotation(str(video)) is None
    # Given again after the file was put right, it would turn the video twice.
    put_right(video)
    result = mm(tmp_path, "rotate", out / "rotate.csv")
    assert result.exit_code == 1 and "could turn it twice" in result.output
    assert Manifest(tmp_path / "data" / "manifest.db").rotation(str(video)) is None


def test_two_runs_of_the_suggestion_into_one_folder_do_not_mix(tmp_path, video, monkeypatch):
    folder, out = video.parent, tmp_path / "list"
    assert mm(tmp_path, "index", folder, "--backend", "mock", "--no-asr", "--no-estimate").exit_code == 0
    monkeypatch.setattr("moment_miner.embeddings.get_backend", lambda name: Sees())

    def meanwhile(*args):
        out.mkdir()
        (out / "rotate.csv").write_text("of the other run")
        return suggest(*args)

    monkeypatch.setattr("moment_miner.rotate.suggest", meanwhile)
    result = mm(tmp_path, "rotate-suggest", folder, "-o", out)
    assert result.exit_code == 1 and "the name was taken" in result.output
    assert [p.read_text() for p in out.iterdir()] == ["of the other run"]


def test_a_picture_that_cannot_be_written_does_not_cost_the_list(tmp_path, video, monkeypatch):
    lying(video.with_name("b.mp4"), seconds=3)
    assert mm(tmp_path, "index", video.parent, "--backend", "mock", "--no-asr", "--no-estimate").exit_code == 0
    monkeypatch.setattr("moment_miner.embeddings.get_backend", lambda name: Sees())

    def save(stills, by, out):
        out.write_bytes(b"half")
        if out.name == "001.jpg":
            raise OSError("no space left")

    monkeypatch.setattr("moment_miner.rotate.save_picture", save)
    (tmp_path / "list").mkdir()
    (tmp_path / "list" / "002.jpg").write_bytes(b"of the user")
    result = mm(tmp_path, "rotate-suggest", video.parent, "-o", tmp_path / "list")
    assert result.exit_code == 1 and "b.mp4: no space left" in result.output
    assert [r["picture"] for r in csv.DictReader(open(tmp_path / "list" / "rotate.csv"))] == ["003.jpg"]
    assert (tmp_path / "list" / "002.jpg").read_bytes() == b"of the user"


@pytest.mark.parametrize("why", [OSError("no space left"), KeyboardInterrupt()])
def test_without_a_picture_no_empty_list_stands_in_the_way_of_the_next_try(tmp_path, video, monkeypatch, why):
    assert mm(tmp_path, "index", video.parent, "--backend", "mock", "--no-asr", "--no-estimate").exit_code == 0
    monkeypatch.setattr("moment_miner.embeddings.get_backend", lambda name: Sees())

    def fails(*_):
        raise why

    with monkeypatch.context() as patch:
        patch.setattr("moment_miner.rotate.save_picture", fails)
        assert mm(tmp_path, "rotate-suggest", video.parent, "-o", tmp_path / "list").exit_code == 1
    assert not list((tmp_path / "list").iterdir())
    assert mm(tmp_path, "rotate-suggest", video.parent, "-o", tmp_path / "list").exit_code == 0
    assert sorted(p.name for p in (tmp_path / "list").iterdir()) == ["001.jpg", "rotate.csv"]


def test_mm_cut_turns_the_clips_of_a_turned_video(tmp_path, video):
    write_project(tmp_path / "in" / "p.llc", str(video), [{"start": 1.0, "end": 2.0, "name": ""}])
    assert mm(tmp_path, "rotate", video, "--by", 90).exit_code == 0
    result = mm(tmp_path, "cut", tmp_path / "in" / "p.llc", "-o", tmp_path / "out")
    assert result.exit_code == 0, result.output
    [clip] = (tmp_path / "out").iterdir()
    assert is_upright(first_frame(clip))


def test_a_list_that_a_german_excel_saved_is_read(tmp_path):
    path = tmp_path / "rotate.csv"
    path.write_bytes("\ufeffvideo;rotate\r\nAnna, Bob.mp4;90\r\n".encode())
    assert read_list(path) == [("Anna, Bob.mp4", 90, None)]


def test_a_list_is_checked_whole_before_a_video_is_turned(tmp_path, video):
    path = tmp_path / "rotate.csv"
    path.write_text(f"\ufeffvideo,rotate\n{video},90\n{video},45\n", encoding="utf-8")
    result = mm(tmp_path, "rotate", path)
    assert result.exit_code == 1 and "line 3" in result.output
    assert Manifest(tmp_path / "data" / "manifest.db").rotation(str(video)) is None
    path.write_text(f"video,rotate\n{tmp_path}/gone.mp4,90\n{video},90\n")
    assert read_list(path) == [(str(tmp_path / "gone.mp4"), 90, None), (str(video), 90, None)]
    result = mm(tmp_path, "rotate", path)
    assert result.exit_code == 1 and "1 video(s) not turned" in result.output
    assert Manifest(tmp_path / "data" / "manifest.db").rotation(str(video)) == 90
    for args in ((video,), (path, "--by", 90)):
        assert mm(tmp_path, "rotate", *args).exit_code == 2
