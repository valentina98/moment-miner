import base64
import io
import os
import re
import shutil
import subprocess

import numpy as np
import pytest
from click.testing import CliRunner
from PIL import Image

from moment_miner.cli import main
from moment_miner.overview import days, scenes, shot

from .conftest import requires_ffmpeg


def looks(*angles):
    """Vectors of length 1, alike when their angles are close."""
    return np.array([[np.cos(a), np.sin(a)] for a in angles], np.float32)


def test_a_short_scene_gets_a_picture_beside_a_long_one():
    vectors = looks(0, *np.linspace(.01, .09, 40), 1.5)
    long, short = sorted(scenes(vectors, 2), key=lambda s: -len(s[1]))
    assert long[1].tolist() == [*range(41)] and 10 < long[0] < 35  # one from the middle of them
    assert short[0] == 41 and short[1].tolist() == [41]


def test_pictures_that_are_all_the_same_make_one_scene():
    [(_, rows)] = scenes(looks(1, 1, 1), 3)
    assert len(rows) == 3
    assert len(scenes(looks(1), 8)) == 1


def test_a_day_gets_a_picture_for_each_half_minute_and_at_most_eight():
    def shown(seconds):
        n = seconds // 4
        [day] = days([{"video_id": "v", "t0": i * 4.0} for i in range(n)], looks(*np.linspace(0, 3, n)),
                     {"v": {"duration": seconds, "shot": "2026-05-09T11:08:33"}})
        return len(day["scenes"])

    assert [shown(s) for s in (8, 40, 100, 4000)] == [1, 2, 4, 8]


@pytest.mark.parametrize("said, day", [
    ("2026-05-09T11:08:33.000000Z", "2026-05-09"), (None, "2001-09-09"), ("", "2001-09-09"),
    ("0000-00-00T00:00:00Z", "2001-09-09"), ("Fri May 9 11:08:33 2026", "2001-09-09")])
def test_a_time_of_the_camera_that_is_none_leaves_that_of_the_file(monkeypatch, said, day):
    monkeypatch.setattr("moment_miner.overview.probe", lambda path: {"shot_at": said})
    assert shot({"path": "a.avi", "mtime": 1_000_000_000}).startswith(day)


def film(path, colour, filmed=None):
    """10 s of one colour. The file is of 2001; `filmed` is the camera's own time."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color={colour}:s=320x180:r=10:d=10",
                    *(["-metadata", f"creation_time={filmed}"] if filmed else []),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True, capture_output=True)
    os.utime(path, (1_000_000_000,) * 2)


def mm(tmp_path, *args):
    return CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), *map(str, args)])


@pytest.fixture
def folder(tmp_path):
    folder = tmp_path / "sun & sea"
    folder.mkdir()
    film(folder / "red & hot.mp4", "red", "2026-05-09T23:30:00Z")
    film(folder / "blue.mp4", "blue", "2026-05-10T00:30:00Z")
    film(folder / "green.mp4", "green")
    assert mm(tmp_path, "index", folder, "--backend", "mock", "--no-asr", "--no-estimate").exit_code == 0
    return folder


@requires_ffmpeg
def test_the_page_shows_each_day_by_the_time_the_camera_wrote(tmp_path, folder):
    assert mm(tmp_path, "caption", folder, "--model", "mock", "--backend", "mock").exit_code == 0
    result = mm(tmp_path, "overview", folder, "--backend", "mock", "-o", tmp_path / "out")
    assert result.exit_code == 0 and "3 video(s) of 3 day(s)" in result.output, result.output
    page = (tmp_path / "out" / "overview.html").read_text(encoding="utf-8")
    assert re.findall(r"<h2>(.*?)</h2>", page) == [
        "Sunday, 09 September 2001", "Saturday, 09 May 2026", "Sunday, 10 May 2026"]
    assert re.findall(r'"meta">([^<]+), 00:00:0\d', page) == ["green.mp4", "red &amp; hot.mp4", "blue.mp4"]
    assert "<h1>sun &amp; sea</h1>" in page
    seen = [np.asarray(Image.open(io.BytesIO(base64.b64decode(j)))).mean(axis=(0, 1)).argmax()
            for j in re.findall(r"base64,([^\"]+)", page)]
    assert seen == [1, 0, 2]  # green, red, blue
    assert all(re.findall(r"<figcaption>(.*?)<div", page))


@requires_ffmpeg
def test_a_video_that_is_gone_is_named_and_the_others_are_shown(tmp_path, folder):
    (folder / "blue.mp4").unlink()
    result = mm(tmp_path, "overview", folder, "--backend", "mock", "-o", tmp_path / "out")
    assert result.exit_code == 1 and "1 video(s) could not be read" in result.output, result.output
    assert "blue.mp4: " in result.output
    assert (tmp_path / "out" / "overview.html").read_text(encoding="utf-8").count("<figure>") == 2


@requires_ffmpeg
def test_only_what_is_indexed_under_the_folder_is_shown(tmp_path, folder):
    (folder / "day 2").mkdir()
    assert "`mm index` it first" in mm(tmp_path, "overview", folder / "day 2", "--backend", "mock").output
    assert not (tmp_path / "data" / "cuts").exists()
    shutil.copy2(folder / "red & hot.mp4", folder / "day 2" / "copy.mp4")
    assert mm(tmp_path, "index", folder, "--backend", "mock", "--no-asr", "--no-estimate").exit_code == 0
    result = mm(tmp_path, "overview", folder / "day 2", "--backend", "mock", "-o", tmp_path / "out")
    page = (tmp_path / "out" / "overview.html").read_text(encoding="utf-8")
    assert result.exit_code == 0 and re.findall(r'"meta">([^<]+), 00:00:0\d', page) == ["copy.mp4"], result.output
