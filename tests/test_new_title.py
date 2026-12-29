"""A program that writes a title or a date into a video changes the file, not the video."""
import os
import shutil
import subprocess

import pytest
from click.testing import CliRunner

from moment_miner.cli import main
from moment_miner.manifest import Manifest, fingerprint
from moment_miner.probe import picture_id, probe

from .conftest import record_again, requires_ffmpeg

pytestmark = requires_ffmpeg


@pytest.fixture
def world(tmp_path, synthetic_video):
    class World:
        video, folder, data = synthetic_video, synthetic_video.parent, tmp_path / "data"

        def index(self):
            result = CliRunner().invoke(main, ["--data-dir", str(self.data), "index", str(self.folder),
                                               "--backend", "mock", "--no-asr"], catch_exceptions=False)
            assert result.exit_code == 0, result.output
            return result.output

        def manifest(self):
            return Manifest(self.data / "manifest.db")

        def rewrite(self, *args, source=None):
            """As a program does it: a new file under the old name."""
            new = tmp_path / "new.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(source or self.video), *args,
                            str(new)], check=True)
            shutil.move(new, self.video)

    world = World()
    world.index()
    return world


def test_a_new_title_leaves_the_video_what_it_was(world):
    manifest, vid = world.manifest(), fingerprint(str(world.video))
    manifest.set_rotation(str(world.video), 90)
    world.index()
    for title in ("one", "another"):
        world.rewrite("-c", "copy", "-metadata", f"title={title}")
        assert fingerprint(str(world.video)) != vid
        output = world.index()
        assert "'unchanged': 1" in output and "'indexed': 0" in output
        assert manifest.id_of(world.video) == vid and manifest.rotation(str(world.video)) == 90
    world.video = world.video.rename(world.folder / "renamed.mp4")
    output = world.index()
    assert "found again" in output and "'indexed': 0" in output
    assert manifest.id_of(world.video) == vid


def test_a_titled_copy_that_takes_the_place_of_the_video_is_the_video(world):
    vid, copy = fingerprint(str(world.video)), world.folder / "copy.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(world.video), "-c", "copy",
                    "-metadata", "title=copy", str(copy)], check=True)
    assert "'indexed': 1" in world.index()
    shutil.copy2(copy, world.folder.parent / "aside.mp4")
    copy.unlink()
    world.index()
    shutil.move(world.folder.parent / "aside.mp4", world.video)
    assert "'indexed': 0" in world.index()
    assert world.manifest().id_of(world.video) == vid


def test_a_video_keeps_its_id_where_its_file_was_known_as_another(world):
    copy, aside = world.folder / "copy.mp4", world.folder.parent / "aside.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(world.video), "-c", "copy",
                    "-metadata", "title=copy", str(copy)], check=True)
    world.index()
    vid = world.manifest().id_of(copy)
    world.rewrite("-c", "copy", "-metadata", "title=one")
    world.index()
    shutil.move(world.video, aside)
    world.index()
    shutil.move(aside, copy)
    world.index()
    copy = copy.rename(world.folder / "renamed.mp4")
    assert "'indexed': 0" in world.index()
    assert world.manifest().id_of(copy) == vid


def test_a_copy_of_a_titled_video_is_that_video_whichever_is_met_first(world):
    vid, copy = fingerprint(str(world.video)), world.folder / "a copy.mp4"
    world.rewrite("-c", "copy", "-metadata", "title=one")
    shutil.copy(world.video, copy)
    world.index()
    manifest = world.manifest()
    assert manifest.id_of(copy) == manifest.id_of(world.video) == vid


def test_the_number_of_a_video_is_renewed_for_all_its_files(world):
    manifest, vid = world.manifest(), fingerprint(str(world.video))
    world.rewrite("-c", "copy", "-metadata", "title=one")
    world.index()
    with manifest.conn:  # as another version of ffprobe gives it
        manifest.conn.execute("UPDATE pictures SET picture = 'other'")
    manifest.add_picture(str(world.video), vid, 10.0)
    world.rewrite("-c", "copy", "-metadata", "title=another")
    assert manifest.id_of(world.video) == vid


def test_a_titled_video_is_no_other_file(world):
    manifest = world.manifest()
    world.rewrite("-c", "copy", "-metadata", "title=one")
    video = manifest.video(str(world.video))
    assert not manifest.is_another_file(video) and manifest._is_still(video)
    world.index()
    os.utime(world.video, (1, 1))
    video = manifest.video(str(world.video))
    assert not manifest.is_another_file(video) and manifest._is_still(video)
    record_again(world.video)
    assert manifest.is_another_file(video) and not manifest._is_still(video)


def test_a_title_written_into_a_video_that_waits_for_its_index_is_no_other_video(world):
    manifest, vid = world.manifest(), fingerprint(str(world.video))
    manifest.forget(str(world.video))
    manifest.scan(world.folder)
    assert manifest.video(str(world.video))["duration"] is None
    world.rewrite("-c", "copy", "-metadata", "title=one")
    manifest.scan(world.folder)
    assert manifest.id_of(world.video) == vid
    assert "'indexed': 1" in world.index()


def test_what_is_noted_between_the_title_and_the_next_index_is_kept(world):
    vid = fingerprint(str(world.video))
    world.rewrite("-c", "copy", "-metadata", "title=one")
    manifest = world.manifest()
    manifest.set_rotation(str(world.video), 90)
    assert manifest.id_of(world.video) == vid
    world.index()
    assert manifest.rotation(str(world.video)) == 90


@pytest.mark.parametrize("ended", ["hung", "killed"])
def test_a_video_is_left_as_it_is_when_its_picture_could_not_be_read(world, monkeypatch, ended):
    from moment_miner import probe as module

    vid, run = fingerprint(str(world.video)), module.ffbin.run
    world.rewrite("-c", "copy", "-metadata", "title=one")

    def stopped(cmd, *args, **kwargs):
        if "-show_data_hash" not in cmd:
            return run(cmd, *args, **kwargs)
        if ended == "hung":
            raise module.ffbin.FFmpegTimeout("ffprobe gave no result in 300 s")
        return subprocess.CompletedProcess(cmd, -9, "", "")

    monkeypatch.setattr(module.ffbin, "run", stopped)
    manifest = world.manifest()
    counts = manifest.scan(world.folder)
    assert "ffprobe" in counts["unreadable"][str(world.video)]
    with pytest.raises(OSError, match="ffprobe"):  # as where any file cannot be read
        manifest.id_of(world.video)
    monkeypatch.undo()
    assert manifest.video(str(world.video))["id"] == vid
    assert "'indexed': 0" in world.index() and manifest.id_of(world.video) == vid


def test_a_cover_picture_is_no_change_of_the_video(world):
    vid, cover = fingerprint(str(world.video)), world.folder.parent / "cover.png"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:size=64x64",
                    "-frames:v", "1", str(cover)], check=True)
    world.rewrite("-i", str(cover), "-map", "0", "-map", "1", "-c", "copy", "-disposition:v:1", "attached_pic")
    assert "'indexed': 0" in world.index()
    assert world.manifest().id_of(world.video) == vid


@pytest.mark.parametrize("change", [
    ["-c", "copy", "-t", "9"],
    ["-c:v", "copy", "-af", "volume=0.5"],
    ["-c:a", "copy", "-vf", "drawbox=100:100:50:50:red:fill:enable='between(t,4,6)'"],
    ["-c:v", "copy", "-an"],
    ["-c", "copy", "-bsf:v", "h264_metadata=video_full_range_flag=1"],  # only the codec's header
])
def test_a_video_with_another_picture_or_sound_is_another(world, change):
    vid = fingerprint(str(world.video))
    world.rewrite(*change)
    output = world.index()
    assert "'changed': 1" in output and "'indexed': 1" in output
    assert world.manifest().id_of(world.video) != vid


def test_a_change_in_the_middle_alone_is_seen(tmp_path):
    def joined(name, *middle):
        parts = []
        for n, options in enumerate(([], middle, [])):
            parts.append(tmp_path / f"{name}{n}.mp4")
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=4:rate=15",
                            *options, str(parts[-1])], check=True)
        (tmp_path / "list").write_text("".join(f"file '{p.as_posix()}'\n" for p in parts))
        out = tmp_path / f"{name}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(tmp_path / "list"),
                        "-c", "copy", str(out)], check=True)
        length = probe(str(out))["duration"]
        return length, picture_id(str(out), length)

    whole, same, other = joined("whole"), joined("same"), joined("other", "-vf", "negate")
    assert whole == same and whole[1]
    assert whole[0] == other[0] and whole[1] != other[1]


def test_a_video_that_would_hide_a_change_in_the_middle_has_no_picture_id(tmp_path, synthetic_video):
    """PCM sound, and a picture or a sound whose packets all have one size, keep the number of bytes."""
    even = tmp_path / "even.mov"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:size=64x64:duration=3", "-c:v",
                    "mjpeg", str(even)], check=True)
    assert picture_id(str(synthetic_video), 10) and picture_id(str(even), 3) is None
    for name, *sound in (("pcm.mov", "pcm_s16le"), ("opus.mp4", "libopus", "-vbr", "off")):
        out = str(tmp_path / name)
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(synthetic_video), "-c:v", "copy", "-c:a", *sound, out],
                       check=True)
        assert picture_id(out, 10) is None


def test_a_container_that_does_not_say_enough_has_no_picture_id(tmp_path, synthetic_video):
    """Nor one whose times start late: then its first second is not read."""
    text = tmp_path / "text.mp4"
    text.write_text("no video")
    assert picture_id(str(text), 10) is None
    for name, *options in (("a.mkv",), ("late.mp4", "-output_ts_offset", "5")):
        out = str(tmp_path / name)
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(synthetic_video), "-c", "copy", *options, out], check=True)
        assert picture_id(out, 10) is None
