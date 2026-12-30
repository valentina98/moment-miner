import json
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from moment_miner.cli import main
from moment_miner.export import preview_clip
from moment_miner.manifest import Manifest
from moment_miner.probe import probe

from .conftest import requires_ffmpeg

pytestmark = requires_ffmpeg


def _mm(tmp_path, *args):
    return CliRunner().invoke(main, ["--data-dir", str(tmp_path / "mm_data"), *map(str, args)])


@pytest.fixture
def archive(tmp_path, synthetic_video):
    """Two videos, indexed: the second is the first one turned upside down, so not a copy."""
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(synthetic_video), "-vf", "vflip",
                    str(synthetic_video.with_name("other.mp4"))], check=True)
    _index(tmp_path)
    return synthetic_video.parent


def _index(tmp_path):
    done = _mm(tmp_path, "index", tmp_path / "archive", "--backend", "mock", "--no-asr", "--no-estimate")
    assert done.exit_code == 0, done.output
    return done.output


def _search(tmp_path, *more):
    return _mm(tmp_path, "search", "pattern", "--backend", "mock", "-k", "2", *more)


def test_a_search_writes_no_clip_unasked(tmp_path, archive):
    assert _search(tmp_path, "-o", tmp_path / "found").exit_code == 0
    assert {p.suffix for p in (tmp_path / "found").iterdir()} == {".llc"}


def test_each_hit_gets_a_clip_that_sorts_and_lasts_as_the_hit_does(tmp_path, archive):
    done = _search(tmp_path, "--clips", "--json", "-o", tmp_path / "found")
    assert done.exit_code == 0, done.output
    hits, clips = json.loads(done.stdout), sorted((tmp_path / "found").glob("*.mp4"))
    assert [c.name[:3] for c in clips] == ["01_", "02_"][:len(hits)] and hits
    for hit, clip in zip(hits, clips):
        assert Path(hit["path"]).stem in clip.name
        assert probe(str(clip))["duration"] == pytest.approx(hit["t1"] - hit["t0"], abs=.15)
        assert str(clip) in done.stderr


def test_a_second_run_makes_only_the_clips_that_are_missing(tmp_path, archive):
    out = tmp_path / "found"
    _search(tmp_path, "--clips", "-o", out)
    first, second = sorted(out.glob("*.mp4"))
    second.unlink()
    first.write_bytes(b"mine")
    done = _search(tmp_path, "--clips", "-o", out)
    assert done.exit_code == 1 and f"the name was taken: {first}" in done.output
    assert first.read_bytes() == b"mine" and probe(str(second))["duration"] > 0


def test_a_clip_that_fails_does_not_stop_the_others(tmp_path, archive):
    hits = json.loads(_search(tmp_path, "--json").stdout)
    Path(hits[0]["path"]).unlink()
    done = _search(tmp_path, "--clips", "-o", tmp_path / "found")
    assert done.exit_code == 1 and "its video is not there" in done.output
    assert [c.name[:3] for c in (tmp_path / "found").glob("*.mp4")] == ["02_"]


def test_previews_are_no_footage_and_do_not_count_as_a_cut(tmp_path, archive):
    assert _search(tmp_path, "--clips", "-o", archive / "found").exit_code == 0
    _index(tmp_path)
    manifest = Manifest(tmp_path / "mm_data" / "manifest.db")
    assert not [p for p in manifest.paths(archive) if "found" in p]
    assert not manifest.conn.execute("SELECT 1 FROM cut_videos").fetchone()


@pytest.mark.parametrize("rotation, size", [(None, (640, 480)), (90, (480, 640))])
def test_a_preview_is_small_and_plays_everywhere(tmp_path, rotation, size):
    """The source has the colors of a camera's 10-bit video, which many players do not show in H.264."""
    video, out = tmp_path / "large.mkv", tmp_path / "small.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=2:size=1440x1080:rate=10",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv422p10le", str(video)], check=True)
    preview_clip(str(video), .5, 1.5, str(out), rotation)
    made = probe(str(out))
    assert (made["width"], made["height"], made["codec"], made["pix_fmt"]) == (*size, "h264", "yuv420p")


def test_a_stopped_or_failed_preview_leaves_nothing_behind(tmp_path, synthetic_video):
    with pytest.raises(RuntimeError, match="no picture"):
        preview_clip(str(synthetic_video), 60, 61, str(tmp_path / "late.mp4"))
    assert not list(tmp_path.glob("*late*")) and not [p for p in tmp_path.iterdir() if p.is_file()]
