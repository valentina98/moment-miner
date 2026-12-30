"""What the index and the captions make of a video with a damaged place in its middle."""
import re
import subprocess

import numpy as np
import pytest
from click.testing import CliRunner

from moment_miner import frames, manifest, probe
from moment_miner.cli import main

from .conftest import requires_ffmpeg
from .test_alongside import _both, _captions, _rows

pytestmark = requires_ffmpeg
SECONDS = 40


@pytest.fixture(params=[".mp4", ".mkv", ".ts", ".mpg"])
def video(request, tmp_path):
    out = tmp_path / "archive" / f"a{request.param}"
    out.parent.mkdir()
    return out


def _make(video, shown="1"):
    # With sound, whose times jump with those of the picture where the file is damaged.
    codec = ["mpeg2video", "-q:v", "4"] if video.suffix == ".mpg" else ["libx264", "-preset", "ultrafast"]
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=duration={SECONDS}:size=320x240:rate=25",
                    "-f", "lavfi", "-i", f"sine=duration={SECONDS}", "-vf", f"select='{shown}'", "-fps_mode", "vfr",
                    "-c:v", *codec, "-c:a", "mp2", "-g", "50", str(video)], check=True)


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
    [(start, end)] = [map(float, place) for place in re.findall(r"damaged from (\S+) s to (\S+) s", done.output)]
    assert 11 < start < 14 and 28 < end < 35
    # What lies partly in it stays. Of eight seconds the first frame is at 0 s and the last at 7 s.
    left = [t0 for t0 in range(0, 33, 4) if t0 + 1 < start or end < t0 + 7]
    assert _starts(_rows(tmp_path / "data").values()) == left and len(left) < 7
    assert len(_captions(tmp_path)) == len(left)
    assert "'partly_unreadable': 1" in done.output
    status = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "status", "--errors"]).output
    assert "partly unreadable: 1 of the done videos" in status
    [place] = [li for li in status.splitlines() if f"{video.name}: " in li]
    assert re.search(rf": damaged from {start} s \(00:00:1\d\) to {end} s, so search finds nothing there$", place), place


def test_what_comes_after_the_damaged_place_is_read_at_its_own_time(video):
    def windows():
        return {t0: got for t0, _, got in frames.extract_windows(str(video), [(4.0, 12.0), (32.0, 40.0)])}

    _make(video)
    whole = windows()
    _damage(video)
    damaged = windows()
    assert np.array_equal(whole[4.0], damaged[4.0])
    # The picture is back at the first keyframe after the place, which can be the one at 32 s.
    assert np.array_equal(whole[32.0][3:], damaged[32.0][3:])


def test_a_place_that_begins_inside_a_keyframe_is_found(video):
    _make(video)
    listed = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                             "packet=pts_time,size,pos,flags", "-of", "csv=p=0:nk=1", str(video)],
                            check=True, capture_output=True, text=True).stdout
    keyframes = [li.split(",") for li in listed.splitlines() if ",K" in li and "N/A" not in li]
    # One every two seconds, so the seventh is at 12 s and the sixteenth at 30 s.
    (_, size, pos, *_), (_, _, end, *_) = keyframes[6], keyframes[15]
    data = bytearray(video.read_bytes())
    begin = int(pos) + int(size) // 2
    data[begin:int(end)] = bytes(int(end) - begin)
    video.write_bytes(data)
    [place] = frames.damage_under(str(video), 14, 30)
    assert place[0] == pytest.approx(12, abs=0.1) and place[1] >= 29.9


def test_the_end_of_the_picture_is_found_behind_a_damaged_place(tmp_path):
    video = tmp_path / "a.ts"
    _make(video)
    _damage(video, 0.5, 0.93)
    assert probe.last_frame_end(str(video), 32, 41, probe.probe(str(video))["start_time"]) == pytest.approx(40, abs=0.1)


def test_a_picture_that_is_held_is_indexed_and_captioned(video, tmp_path, monkeypatch):
    _make(video, shown="not(between(t,12,30))")
    done = _both(monkeypatch, tmp_path, video.parent, "--model", "mock")
    assert done.exit_code == 0, done.output
    assert len(_rows(tmp_path / "data")) == len(_captions(tmp_path)) == 9
    assert "'partly_unreadable': 0" in done.output and "damaged" not in done.output


def test_a_held_picture_with_damage_under_a_part_of_it_loses_only_that_part(video, tmp_path, monkeypatch):
    _make(video)
    found = []
    monkeypatch.setattr(frames, "damaged", lambda path, start, end: found.append((start, end)) or (
        (15.0, 25.0) if start < 15 else None))
    _make(slide := video.with_stem("slide"), shown="not(between(t,3,33))")
    video.unlink()
    done = _both(monkeypatch, tmp_path, slide.parent, "--model", "mock")
    assert done.exit_code == 0, done.output
    # The segments that show it are looked at once and one more, and what is left behind the place.
    assert found == [(3.0, 40.0), (25.0, 40.0)]
    assert _starts(_rows(tmp_path / "data").values()) == [0, 4, 8, 12, 20, 24, 28, 32]


def test_two_damaged_places_close_to_each_other_are_both_left_out(video, tmp_path, monkeypatch):
    _make(video)
    places = [(9.0, 21.0), (22.0, 36.0)]
    monkeypatch.setattr(frames, "damaged", lambda path, start, end: next(
        (p for p in places if p[1] > start + 0.5 and p[0] < end), None))
    _make(slide := video.with_stem("slide"), shown="not(between(t,9,36))")
    video.unlink()
    done = _both(monkeypatch, tmp_path, slide.parent, "--model", "mock")
    assert done.exit_code == 0, done.output
    assert _starts(_rows(tmp_path / "data").values()) == [0, 4, 8, 16, 20, 32]
    assert "damaged from 9.0 s" in done.output and "from 22.0 s" in done.output, done.output


def test_a_damaged_copy_takes_nothing_from_a_whole_one(tmp_path, monkeypatch):
    whole, copy = tmp_path / "archive" / "a.mkv", tmp_path / "archive" / "b.mkv"
    whole.parent.mkdir()
    _make(whole)
    monkeypatch.setattr(manifest, "fingerprint", lambda path: "same ends")
    assert _both(monkeypatch, tmp_path, whole.parent, "--model", "mock").exit_code == 0
    copy.write_bytes(whole.read_bytes())
    _damage(copy)
    done = _both(monkeypatch, tmp_path, whole.parent, "--model", "mock")
    assert done.exit_code == 0 and "'partly_unreadable': 1" in done.output, done.output
    rows = _rows(tmp_path / "data").values()
    assert _starts(rows) == [0, 4, 8, 12, 16, 20, 24, 28, 32]
    assert {r["path"] for r in rows if r["t0"] in (12, 16, 20)} == {str(whole)}
