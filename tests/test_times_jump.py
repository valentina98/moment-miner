"""MPEG files whose times jump, as those of recordings joined byte by byte do."""
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from moment_miner import ffbin
from moment_miner import probe as probing
from moment_miner.cli import main
from moment_miner.frames import extract_frames, extract_windows
from moment_miner.probe import probe, time_jumps

from .conftest import requires_ffmpeg

pytestmark = requires_ffmpeg


def recording(out, seconds=6, starts=0, shown="1", sound=("-c:a", "mp2")):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size=160x120:rate=25:duration={seconds}",
         "-f", "lavfi", "-i", f"sine=duration={seconds}", "-map", "0", *(("-map", "1") if sound else ()),
         "-vf", f"select='{shown}'", "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "ultrafast",
         "-g", "25", "-pix_fmt", "yuv420p", *sound, "-output_ts_offset", str(starts), str(out)], check=True)
    return out.read_bytes()


@pytest.fixture
def joined(tmp_path):
    """Two recordings of 6 s in one file, the second one with times from `starts` on."""
    def join(starts, name="both.ts", sounds=(("-c:a", "mp2"),) * 2, first=0):
        folder = tmp_path / "footage"
        folder.mkdir(exist_ok=True)
        parts = [recording(tmp_path / f"part{Path(name).suffix}", starts=s, sound=sound)
                 for s, sound in zip((first, starts), sounds)]
        (folder / name).write_bytes(b"".join(parts))
        return folder / name
    return join


def index(tmp_path, folder):
    return CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "index", str(folder),
                                     "--backend", "mock", "--no-asr", "--yes"])


MP2, SILENT = ("-c:a", "mp2"), ()


@pytest.mark.parametrize("first, second, name, sounds", [
    (0, 0, "both.ts", (MP2, MP2)), (0, 100, "both.ts", (MP2, MP2)), (0, 0, "both.mpg", (MP2, MP2)),
    (0, 0, "both.ts", (SILENT, SILENT)), (0, 100, "both.ts", (MP2, SILENT)),
    # ffprobe shows this jump back as one ahead by more than a day.
    (100, 0, "both.ts", (SILENT, SILENT))])
def test_joined_recordings_are_refused_with_a_way_on(tmp_path, joined, first, second, name, sounds):
    done = index(tmp_path, joined(second, name, sounds, first).parent)
    assert done.exit_code
    # In an MPG only some pictures have a time.
    assert re.search(r"another recording begins at (5\.8|6\.0) s", done.output)
    assert "one by one, or join them with LosslessCut" in done.output


@pytest.mark.parametrize("sound", [MP2, SILENT], ids=["sound", "silent"])
def test_what_comes_after_a_held_picture_is_indexed_at_its_own_time(tmp_path, sound):
    (tmp_path / "footage").mkdir()
    video = tmp_path / "footage" / "slides.ts"
    recording(video, seconds=24, shown="not(between(t,4,18))", sound=sound)
    done = index(tmp_path, video.parent)
    assert done.exit_code == 0 and "unreadable" not in done.output.split("done:")[0], done.output
    [last] = [frames for t0, _, frames in extract_windows(str(video), [(0, 8), (8, 16), (16, 24)])
              if t0 == 16]
    sought = extract_frames(str(video), 16, 24)
    assert len(last) == len(sought) == 8
    # The first two seconds still show the held picture; a seek into it finds the next one.
    assert np.abs(last[3:].astype(int) - sought[3:]).mean() < 2


def test_what_comes_after_one_wrong_time_is_indexed_at_its_own_time(tmp_path):
    whole = bytearray(recording(tmp_path / "whole.ts", seconds=16))
    # The time of the 100th picture, 46 s too late: where a picture's data starts, at 9.
    at = -1
    for _ in range(100):
        at = whole.index(b"\0\0\1\xe0", at + 1)
    whole[at + 10] ^= 1
    (tmp_path / "damaged.ts").write_bytes(whole)
    want, got = ([frames for *_, frames in extract_windows(str(tmp_path / name), [(0, 8), (8, 16)])]
                 for name in ("whole.ts", "damaged.ts"))
    assert np.array_equal(want[1], got[1])


@pytest.mark.parametrize("first, second", [(0, 0), (0, 100), (100, 0)])
def test_the_repair_the_docs_name_gives_a_file_with_times_that_go_on(tmp_path, joined, first, second):
    video = joined(second, sounds=(("-c:a", "ac3"),) * 2, first=first)
    [command] = re.findall(r"^ffmpeg -i joined.ts .*$",
                           (Path(__file__).parent.parent / "docs/how-it-works.md").read_text("utf-8"), re.M)
    video.rename(tmp_path / "joined.ts")
    subprocess.run([*command.split(), "-v", "error"], cwd=tmp_path, check=True)
    repaired = str(tmp_path / "repaired.mp4")
    assert probe(repaired)["duration"] == pytest.approx(12, abs=0.1)
    [middle] = [frames for *_, frames in extract_windows(repaired, [(6, 12)], n=6, win=6)]
    start = extract_frames(str(tmp_path / "part.ts"), 0, 6, n=6)
    assert np.abs(middle.astype(int) - start).mean() < 3


def test_a_gap_that_ffmpeg_keeps_is_no_other_recording(joined):
    video = str(joined(11))  # 5 s without a picture
    assert time_jumps(video, probe(video)) == (None, False, False)


@pytest.mark.parametrize("times, second, held", [
    ([0, 1, 50, 2, 3], None, False), ([20, 21, 3, 22, 23], None, False), ([0, 1, 2, 50], None, False),
    ([50, 0, 1, 2], None, False), ([0, 1, 50, 51], None, True), ([20, 21, 3, 4], 1, False),
    ([0, 1, 50, 51, 0, 1], 51, True), ([0, 1, 9000, 9001], 1, False), ([0, 1, 20, 40, 41], None, True)])
def test_only_times_that_stay_elsewhere_are_a_jump(monkeypatch, times, second, held):
    listed = "".join(f"video,1,{t},9,N/A\n" for t in range(5)) + "".join(f"video,0,{t},9,N/A\n" for t in times)
    monkeypatch.setattr(ffbin, "run", lambda cmd, **_: subprocess.CompletedProcess(cmd, 0, listed, ""))
    monkeypatch.setattr(probing, "past_damage", lambda _: [])
    assert time_jumps("a.ts", {"duration": 5}) == (second, held, False)


WHOLE, WRONG = [*range(60)], [0, 1, 500, *range(2, 60)]


@pytest.mark.parametrize("picture, sound, held, silent", [
    (WHOLE, [0, 1, 50, 51], False, True), (WRONG, [0, 1, 50, 51], False, True),
    (WHOLE, [0, 1, 50, 2, 3], False, False), (WHOLE, [0, 1, 9000, 9001], False, False),
    (WHOLE, [0, 5, 14], False, False), ([0, 1, 50, 51], [0, 1, 25, 500, 50, 51], True, False)])
def test_a_pause_in_the_sound_is_told_apart_from_a_wrong_time_in_it(monkeypatch, picture, sound, held, silent):
    listed = "".join(f"video,0,{t},9,N/A\n" for t in picture) + "".join(f"audio,1,{t},9,N/A\n" for t in sound)
    monkeypatch.setattr(ffbin, "run", lambda cmd, **_: subprocess.CompletedProcess(cmd, 0, listed, ""))
    monkeypatch.setattr(probing, "past_damage", lambda _: [])
    assert time_jumps("a.ts", {"duration": 60}) == (None, held, silent)


@pytest.mark.parametrize("times, second", [
    ([0, 1, 500, 2, 50, 51], 1), ([0, 1, 50, 51, 7, 52, 53], 51), ([500, 0, 1, 50, 51], 0)])
def test_a_wrong_time_beside_a_picture_that_stands_is_refused(monkeypatch, times, second):
    listed = "".join(f"video,0,{t},9,N/A\n" for t in times)
    monkeypatch.setattr(ffbin, "run", lambda cmd, **_: subprocess.CompletedProcess(cmd, 0, listed, ""))
    monkeypatch.setattr(probing, "past_damage", lambda _: [])
    with pytest.raises(RuntimeError, match=rf"one of its times is wrong at about {second}\.0 s"):
        time_jumps("a.ts", {"duration": 60})


@pytest.mark.parametrize("unread, second, held", [(1_000_000, None, True), (100_000, 3, False)])
def test_a_jump_over_bytes_that_hold_no_packet_is_damage_and_no_recording(monkeypatch, unread, second, held):
    listed = ("video,0,0,500,0\naudio,1,0,100,N/A\nvideo,0,1,500,700\naudio,1,1,100,N/A\nvideo,0,2,300000,1400\n"
              f"video,0,3,500,N/A\nvideo,0,50,500,{301_900 + unread}\naudio,1,50,100,N/A\n"
              f"video,0,51,500,{302_600 + unread}\n")
    monkeypatch.setattr(ffbin, "run", lambda cmd, **_: subprocess.CompletedProcess(cmd, 0, listed, ""))
    monkeypatch.setattr(probing, "past_damage", lambda _: [])
    assert time_jumps("a.ts", {"duration": 60}) == (second, held, True)
