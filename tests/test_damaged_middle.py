"""What the index and the captions make of a video with a damaged place in its middle."""
import re
import subprocess

import pytest
from click.testing import CliRunner

from moment_miner import frames
from moment_miner.cli import main

from .conftest import requires_ffmpeg
from .test_alongside import _both, _captions, _rows

pytestmark = requires_ffmpeg
SECONDS = 40


@pytest.fixture(params=[".mp4", ".mkv"])
def video(request, tmp_path):
    out = tmp_path / "archive" / f"a{request.param}"
    out.parent.mkdir()
    return out


def _make(video, shown="1"):
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=duration={SECONDS}:size=320x240:rate=15",
                    "-vf", f"select='{shown}'", "-fps_mode", "vfr", "-c:v", "libx264", "-preset", "ultrafast",
                    "-g", "30", str(video)], check=True)


def _damage(video, start=0.3, end=0.75):
    data = bytearray(video.read_bytes())
    a, b = int(len(data) * start), int(len(data) * end)
    data[a:b] = bytes(b - a)
    video.write_bytes(data)


def _starts(rows):
    return sorted(r["t0"] for r in rows)


@pytest.mark.parametrize("stills", ["1", "2"])
def test_segments_in_a_damaged_place_are_neither_indexed_nor_captioned(video, tmp_path, monkeypatch, stills):
    _make(video)
    _damage(video)
    # As for 4K, where two stills a second are sought and not taken from the pass.
    monkeypatch.setattr(frames, "_needed_only", lambda _, every: ["-skip_frame", "noref"] if every >= 1 else [])
    done = _both(monkeypatch, tmp_path, video.parent, "--model", "mock", "--stills-per-second", stills)
    assert done.exit_code == 0, done.output
    # The place reaches from about 12 to 30 s: what lies half in it stays.
    assert _starts(_rows(tmp_path / "data").values()) == [0, 4, 8, 24, 28, 32]
    assert len(_captions(tmp_path)) == 6
    assert "damaged from 12." in done.output and "'partly_unreadable': 1" in done.output
    status = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "status", "--errors"]).output
    assert "partly unreadable: 1 of the done videos" in status
    [place] = [li for li in status.splitlines() if f"{video.name}: " in li]
    assert re.search(r": damaged from 12\.\d s \(00:00:12\) to 30\.\d s, so search finds nothing there$", place), place


def test_a_picture_that_is_held_is_indexed_and_captioned(video, tmp_path, monkeypatch):
    _make(video, shown="not(between(t,12,30))")
    done = _both(monkeypatch, tmp_path, video.parent, "--model", "mock")
    assert done.exit_code == 0, done.output
    assert len(_rows(tmp_path / "data")) == len(_captions(tmp_path)) == 9
    assert "'partly_unreadable': 0" in done.output and "damaged" not in done.output


def test_a_held_picture_with_damage_under_a_part_of_it_loses_only_that_part(video, tmp_path, monkeypatch):
    _make(video)
    found = []
    monkeypatch.setattr(frames, "damaged", lambda path, start, end: found.append((start, end)) or (15.0, 25.0))
    _make(slide := video.with_stem("slide"), shown="not(between(t,3,33))")
    video.unlink()
    done = _both(monkeypatch, tmp_path, slide.parent, "--model", "mock")
    assert done.exit_code == 0, done.output
    assert found == [(3.0, 41.0)]  # The segments that show it are looked at once, and one more.
    assert _starts(_rows(tmp_path / "data").values()) == [0, 4, 8, 12, 20, 24, 28, 32]
