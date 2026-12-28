"""A program that writes a title or a date into a video changes the file, not the video."""
import shutil
import subprocess

import pytest
from click.testing import CliRunner

from moment_miner.cli import main
from moment_miner.manifest import Manifest, fingerprint
from moment_miner.probe import picture_id, probe

from .conftest import requires_ffmpeg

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


@pytest.mark.parametrize("change", [
    ["-c", "copy", "-t", "9"],
    ["-c:v", "copy", "-af", "volume=0.5"],
    ["-c:a", "copy", "-vf", "drawbox=100:100:50:50:red:fill:enable='between(t,4,6)'"],
    ["-c:v", "copy", "-an"],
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


def test_a_container_that_does_not_say_enough_has_no_picture_id(tmp_path, synthetic_video):
    mkv, text = tmp_path / "a.mkv", tmp_path / "text.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(synthetic_video), "-c", "copy", str(mkv)], check=True)
    text.write_text("no video")
    assert picture_id(str(mkv), 10) is None and picture_id(str(text), 10) is None
