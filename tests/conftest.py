import os
import re
import shutil
import subprocess

import pytest

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None

requires_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")
requires_permissions = pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="chmod holds back neither root nor anyone on Windows")
requires_unix = pytest.mark.skipif(
    os.name == "nt", reason="needs shell scripts, links, or paths and names that Windows does not take")


@pytest.fixture
def synthetic_video(tmp_path):
    (tmp_path / "archive").mkdir()
    out = tmp_path / "archive" / "test_video.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "lavfi", "-i", "testsrc=duration=10:size=320x240:rate=15",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=10",
         "-c:v", "libx264", "-preset", "ultrafast", "-g", "30",
         "-c:a", "aac", "-shortest", str(out)],
        check=True, capture_output=True,
    )
    return out


@pytest.fixture
def fast_video(tmp_path):
    """50 fps, keyframe every 0.5 s — fine-grained enough to expose a cut
    that is only a few frames out. The 15 fps fixture is not: four frames
    there is 0.27 s, which hides inside any loose tolerance."""
    out = tmp_path / "fast.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "lavfi", "-i", "testsrc=duration=10:size=320x240:rate=50",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=10",
         "-c:v", "libx264", "-preset", "ultrafast", "-g", "25",
         "-c:a", "aac", "-shortest", str(out)],
        check=True, capture_output=True,
    )
    return out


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
