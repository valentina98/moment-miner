import functools
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None

requires_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")
requires_permissions = pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="chmod holds back neither root nor anyone on Windows")
requires_unix = pytest.mark.skipif(
    os.name == "nt", reason="needs shell scripts, links, or paths and names that Windows does not take")


@functools.cache
def _made(*args) -> bytes:
    """The MP4 that ffmpeg makes with `args`, made once in a run for all tests that write it."""
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "made.mp4"
        subprocess.run(["ffmpeg", "-v", "error", *args, str(out)], check=True, capture_output=True)
        return out.read_bytes()


def _write_made(out, *args):
    out.write_bytes(_made(*args))
    # The time of a file moves in steps of some milliseconds: with a time of now,
    # a test that changes the file at once can leave it the same time.
    os.utime(out, (time.time() - 60,) * 2)
    return out


@pytest.fixture
def synthetic_video(tmp_path):
    (tmp_path / "archive").mkdir()
    return _write_made(
        tmp_path / "archive" / "test_video.mp4",
        "-f", "lavfi", "-i", "testsrc=duration=10:size=320x240:rate=15",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=10",
        "-c:v", "libx264", "-preset", "ultrafast", "-g", "30", "-c:a", "aac", "-shortest")


@pytest.fixture
def fast_video(tmp_path):
    """50 fps, keyframe every 0.5 s — fine-grained enough to expose a cut
    that is only a few frames out. The 15 fps fixture is not: four frames
    there is 0.27 s, which hides inside any loose tolerance."""
    return _write_made(
        tmp_path / "fast.mp4",
        "-f", "lavfi", "-i", "testsrc=duration=10:size=320x240:rate=50",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=10",
        "-c:v", "libx264", "-preset", "ultrafast", "-g", "25", "-c:a", "aac", "-shortest")


def record_again(video):
    """Put another video in its place, which is as long, with other sound and other colors:
    `mm` takes a file with the same picture and sound for the video it was."""
    made, was = video.with_suffix(".new.mp4"), video.read_bytes()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-c:v", "copy", "-af", "volume=0.5",
                    "-bsf:v", "h264_metadata=video_full_range_flag=1", str(made)], check=True)
    video.write_bytes(made.read_bytes())
    made.unlink()
    assert video.read_bytes() != was


def with_unreadable_sound(video, track, codec=b"apac"):
    """`video` with a second sound track, and `track` (0 or 1) in the format of
    an iPhone's spatial sound or in another that has no decoder."""
    out = video.with_name(f"iphone-{track}.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:v", "-map", "0:a",
                    "-map", "0:a", "-c", "copy", str(out)], check=True, capture_output=True)
    data = bytearray(out.read_bytes())
    name = [m.end() - 4 for m in re.finditer(rb"stsd.{12}mp4a", data, re.S)][track]
    settings = data.index(b"esds", name)
    data[name:name + 4], data[settings:settings + 4] = codec, b"free"
    out.write_bytes(data)
    return out


@pytest.fixture
def silent_video(tmp_path):
    """No audio stream at all, like the Canon 2M4A2377.MP4 clip."""
    out = tmp_path / "silent.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "lavfi", "-i", "testsrc=duration=5:size=320x240:rate=25",
         "-c:v", "libx264", "-preset", "ultrafast", "-g", "25", str(out)],
        check=True, capture_output=True,
    )
    return out


@pytest.fixture
def portrait_video(tmp_path, synthetic_video):
    """The 320x240 fixture marked as filmed with the camera turned, as a
    phone or a Canon held upright stores it: played back it is 240x320."""
    (tmp_path / "portrait").mkdir()
    out = tmp_path / "portrait" / "portrait.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-display_rotation", "90", "-i", str(synthetic_video),
         "-c", "copy", str(out)],
        check=True, capture_output=True,
    )
    return out
