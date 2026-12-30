import json
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from moment_miner import export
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


def test_a_video_that_cannot_be_read_does_not_stop_the_others(tmp_path, archive, monkeypatch):
    made, real = [], export.preview_clip

    def first_fails(*args):
        made.append(args)
        if len(made) == 1:
            raise ValueError("no video stream")
        real(*args)

    monkeypatch.setattr(export, "preview_clip", first_fails)
    done = _search(tmp_path, "--clips", "-o", tmp_path / "found")
    assert done.exit_code == 1 and "no video stream" in done.output
    assert [c.name[:3] for c in (tmp_path / "found").glob("*.mp4")] == ["02_"]


def test_a_video_that_was_replaced_gives_no_clip_of_other_footage(tmp_path, archive):
    hits = json.loads(_search(tmp_path, "--json").stdout)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=red:duration=10:size=320x240:rate=15",
                    hits[0]["path"]], check=True)
    done = _search(tmp_path, "--clips", "-o", tmp_path / "found")
    assert done.exit_code == 1 and "its video was replaced by another file" in done.output
    assert [c.name[:3] for c in (tmp_path / "found").glob("*.mp4")] == ["02_"]


def test_the_projects_can_still_be_cut_into_the_same_folder(tmp_path, archive):
    out = tmp_path / "found"
    _search(tmp_path, "--clips", "-o", out)
    done = _mm(tmp_path, "cut", *out.glob("*.llc"), "--re-encode", "-o", out)
    assert done.exit_code == 0, done.output
    assert len(list(out.glob("*.mp4"))) == 4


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


def test_a_recorder_with_many_channels_and_a_timecode(tmp_path):
    """AAC takes no 10 channels, and the timecode is that of the start of the video, not of the hit."""
    video, out = tmp_path / "recorder.mov", tmp_path / "small.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=2:size=320x240:rate=25",
                    "-f", "lavfi", "-i", "sine=duration=2", "-ac", "10", "-c:a", "pcm_s16le",
                    "-timecode", "10:00:00:00", str(video)], check=True)
    preview_clip(str(video), .5, 1.5, str(out))
    said = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,channels:stream_tags=timecode",
                           "-of", "csv=p=0", str(out)], capture_output=True, text=True, check=True).stdout
    assert said.split() == ["h264", "aac,2"]


@pytest.mark.parametrize("start, end", [(6, 10), (6, 17), (1, 3)])
def test_a_picture_that_stands_still_is_there_from_the_start(tmp_path, start, end):
    """Gray until 4 s, then white until 16 s in a single frame, as in a screen recording."""
    video, out = tmp_path / "held.mp4", tmp_path / "small.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=gray:duration=20:size=320x240:rate=10",
                    "-vf", "drawbox=color=white:t=fill:enable='between(t,3.99,16)',select='not(between(t,4.05,15.95))'",
                    "-fps_mode", "vfr", str(video)], check=True)
    preview_clip(str(video), start, end, str(out))
    shown = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-vf", "scale=1:1", "-pix_fmt", "gray",
                            "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    assert len(shown) == pytest.approx((end - start) * 10, abs=1)
    assert (shown[0] > 200) == (start > 4)


def test_a_failed_preview_leaves_nothing_behind(tmp_path, synthetic_video):
    with pytest.raises(RuntimeError, match="no picture"):
        preview_clip(str(synthetic_video), 60, 61, str(tmp_path / "late.mp4"))
    assert not list(tmp_path.glob("*late*")) and not [p for p in tmp_path.iterdir() if p.is_file()]
