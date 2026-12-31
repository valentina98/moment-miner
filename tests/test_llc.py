import json
import os

import click
import pytest

from moment_miner import export
from moment_miner.export import NameTaken, cut_project, read_project, write_llc_projects
from moment_miner.hostpaths import UserPath, in_container, on_host

from .conftest import requires_unix


def test_write_llc_one_project_per_video_hits_in_time_order(tmp_path):
    video = tmp_path / "clips" / "a.mp4"
    video.parent.mkdir()
    video.write_bytes(b"x")
    hits = [
        {"path": str(video), "t0": 12.0, "t1": 20.0},
        {"path": str(video), "t0": 4.0, "t1": 8.0},
    ]
    written, _ = write_llc_projects(hits, tmp_path / "cuts", "kong vault")
    assert written == [str(tmp_path / "cuts" / "a-kong-vault.llc")]

    a = json.loads((tmp_path / "cuts" / "a-kong-vault.llc").read_text())
    assert a["version"] == 2
    assert [s["start"] for s in a["cutSegments"]] == [4.0, 12.0]
    assert [s["name"] for s in a["cutSegments"]] == ["kong vault? #2", "kong vault? #1"]


def test_write_llc_custom_dir_relative_media(tmp_path):
    video = tmp_path / "archive" / "sub" / "b.mov"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"x")
    out_dir = tmp_path / "results"
    written, _ = write_llc_projects([{"path": str(video), "t0": 1.0, "t1": 3.0}], out_dir, "q")
    b = json.loads((out_dir / "b-q.llc").read_text())
    assert b["mediaFileName"] == os.path.join("..", "archive", "sub", "b.mov")
    assert (out_dir / b["mediaFileName"]).resolve() == video.resolve()
    assert written == [str(out_dir / "b-q.llc")]


def test_write_llc_dir_stem_collision(tmp_path):
    hits = [
        {"path": "/x/a.mp4", "t0": 1.0, "t1": 2.0},
        {"path": "/y/a.mp4", "t0": 3.0, "t1": 4.0},
    ]
    written, _ = write_llc_projects(hits, tmp_path, "q")
    assert written == [str(tmp_path / "a-q.llc"), str(tmp_path / "a-q_2.llc")]


def test_a_project_of_a_name_with_a_space_can_be_given_to_make(tmp_path):
    written, _ = write_llc_projects([{"path": "/x/my clip.mp4", "t0": 1.0, "t1": 2.0}],
                                    tmp_path, "q")
    assert written == [str(tmp_path / "my_clip-q.llc")]


def test_different_queries_never_share_a_project(tmp_path):
    hits = [{"path": "/x/a.mp4", "t0": 1.0, "t1": 2.0}]
    first, _ = write_llc_projects(hits, tmp_path, "kong vault")
    second, taken = write_llc_projects(hits, tmp_path, "Back flip?")
    assert (first, second, taken) == ([str(tmp_path / "a-kong-vault.llc")],
                                      [str(tmp_path / "a-back-flip.llc")], [])


@requires_unix
def test_write_llc_in_a_container_names_the_video_by_host_paths(tmp_path, monkeypatch):
    videos, data = tmp_path / "videos", tmp_path / "data"
    video = videos / "src" / "a.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"x")
    monkeypatch.setenv("MM_HOST_PATHS", f"{videos}=/proj/footage;{data}=/home/me/.mm_data")
    out_dir = data / "cuts" / "run"
    write_llc_projects([{"path": str(video), "t0": 1.0, "t1": 3.0}], out_dir, "q")
    a = json.loads((out_dir / "a-q.llc").read_text())
    on_host = os.path.normpath(os.path.join("/home/me/.mm_data/cuts/run", a["mediaFileName"]))
    assert on_host == "/proj/footage/src/a.mp4"


def test_write_llc_never_replaces_an_existing_project(tmp_path):
    hits = [{"path": "/x/a.mp4", "t0": 1.0, "t1": 2.0}]
    (tmp_path / "a-q.llc").write_text("mine")
    written, taken = write_llc_projects(hits, tmp_path, "q")
    assert (written, taken) == ([], [str(tmp_path / "a-q.llc")])
    assert (tmp_path / "a-q.llc").read_text() == "mine"


# The way LosslessCut saves a project: JSON5 with single quotes and trailing
# commas. The last segment is a marker, which has no end.
LOSSLESSCUT_PROJECT = """{
  version: 2,
  mediaFileName: 'a.mp4',
  cutSegments: [
    {
      start: 1.5,
      end: 2.5,
      name: 'kong vault? #2',
    },
    {
      start: 3,
      end: 4,
      name: 'not exported',
      selected: false,
    },
    {
      start: 7.25,
      end: 9,
      name: '',
    },
    {
      start: 8,
      name: 'look here again',
    },
  ],
}
"""


def test_a_losslesscut_project_reads_as_its_video_and_selected_segments(tmp_path):
    (tmp_path / "a.mp4").write_bytes(b"x")
    project = tmp_path / "a-proj.llc"
    project.write_text(LOSSLESSCUT_PROJECT)
    video, segments = read_project(project)
    assert video == str(tmp_path / "a.mp4")
    assert segments == [(1.5, 2.5, "kong vault? #2"), (7.25, 9.0, ""), (8.0, 8.0, "look here again")]


def test_a_video_with_an_emoji_in_its_name_is_found_again(tmp_path):
    video = str(tmp_path / "salto 🎬.mp4")
    (project,), _ = write_llc_projects([{"path": video, "t0": 1.0, "t1": 2.0}], tmp_path, "flip 🤸")
    assert read_project(project) == (video, [(1.0, 2.0, "flip 🤸? #1")])


def test_a_project_naming_no_video_is_refused(tmp_path):
    project = tmp_path / "x.llc"
    project.write_text("{version: 2, cutSegments: []}")
    with pytest.raises(Exception, match="names no video"):
        read_project(project)


@pytest.mark.parametrize("text", [
    "", "{version: 2, mediaFileName: 'a.mp4', cutSegm", "[1, 2]", "{mediaFileName: 3}",
    "{mediaFileName: 'a.mp4', cutSegments: 5}",
    "{mediaFileName: 'a.mp4', cutSegments: [{start: 'soon', end: 2}]}",
    "{mediaFileName: 'a.mp4', cutSegments: [{start: 1, end: 'late'}]}",
    "[" * 100_000,
])
def test_a_file_that_is_no_project_is_refused_by_name(tmp_path, text):
    project = tmp_path / "broken.llc"
    project.write_text(text)
    with pytest.raises(click.ClickException, match="broken.llc: not a LosslessCut project"):
        read_project(project)


@pytest.mark.parametrize("name, read", [("null", ""), ("5", "5")])
def test_a_segment_name_that_is_no_text_is_read_as_text(tmp_path, name, read):
    project = tmp_path / "a.llc"
    project.write_text("{mediaFileName: 'a.mp4', cutSegments: [{start: 1, end: 2, name: %s}]}" % name)
    assert read_project(project)[1] == [(1.0, 2.0, read)]


def _fake_cuts(monkeypatch, fail_at=()):
    """export_clip that records its calls and raises for starts in `fail_at`,
    so the loop around it is tested without ffmpeg."""
    calls = []

    def fake(path, start, end, out, smart=True, prefix="", encode=None, note=None, rotation=None,
             smeared=None):
        calls.append((start, end, prefix))
        if start in fail_at:
            raise RuntimeError("ffmpeg export failed: boom")
        return os.path.join(out, f"{prefix}clip-{start}"), start, end

    monkeypatch.setattr(export, "probe", lambda p: {"duration": 10.0})
    monkeypatch.setattr(export, "export_clip", fake)
    return calls


@pytest.mark.parametrize("version, last", [
    (2, []),
    (1, [(8.0, 10.0, "")]),  # older than markers: no end means the video's end
])
def test_cut_puts_the_rank_in_front_and_leaves_out_markers(tmp_path, monkeypatch, version, last):
    calls = _fake_cuts(monkeypatch)
    (tmp_path / "a.mp4").write_bytes(b"x")
    project = tmp_path / "a-proj.llc"
    project.write_text(LOSSLESSCUT_PROJECT.replace("version: 2", f"version: {version}"))
    written, taken, failed = cut_project(project, tmp_path / "out")
    assert calls == [(1.5, 2.5, "02_"), (7.25, 9.0, ""), *last]
    assert (len(written), taken, failed) == (len(calls), [], [])


def test_cut_continues_past_a_failed_segment(tmp_path, monkeypatch):
    """#38: one failed export used to end the run, losing every clip after it."""
    calls = _fake_cuts(monkeypatch, fail_at={1.5})
    (tmp_path / "a.mp4").write_bytes(b"x")
    project = tmp_path / "a-proj.llc"
    project.write_text(LOSSLESSCUT_PROJECT)
    written, taken, failed = cut_project(project, tmp_path / "out")
    assert [c[0] for c in calls] == [1.5, 7.25]
    assert [w[2] for w in written] == [7.25]
    assert len(failed) == 1 and "1.500-2.500" in failed[0] and "boom" in failed[0]


def test_cut_records_a_taken_name_and_goes_on(tmp_path, monkeypatch):
    _fake_cuts(monkeypatch)

    def taken_first(path, start, end, out, smart=True, prefix="", encode=None, note=None, rotation=None,
                    smeared=None):
        if start == 1.5:
            raise NameTaken(os.path.join(out, "02_taken.mp4"))
        return os.path.join(out, "x"), start, end

    monkeypatch.setattr(export, "export_clip", taken_first)
    (tmp_path / "a.mp4").write_bytes(b"x")
    project = tmp_path / "a-proj.llc"
    project.write_text(LOSSLESSCUT_PROJECT)
    written, taken, failed = cut_project(project, tmp_path / "out")
    assert (len(written), taken, failed) == (1, [str(tmp_path / "out" / "02_taken.mp4")], [])


def test_cut_says_when_a_project_holds_only_markers(tmp_path, monkeypatch):
    calls = _fake_cuts(monkeypatch)
    (tmp_path / "a.mp4").write_bytes(b"x")
    project = tmp_path / "a-proj.llc"
    project.write_text("{version: 2, mediaFileName: 'a.mp4', cutSegments: [{start: 3, name: ''}]}")
    with pytest.raises(click.ClickException, match="has no segment that LosslessCut would export"):
        cut_project(project, tmp_path / "out")
    assert calls == []


def test_cut_refuses_a_project_whose_video_is_gone(tmp_path):
    project = tmp_path / "a-proj.llc"
    project.write_text(LOSSLESSCUT_PROJECT)
    with pytest.raises(Exception, match="is not there"):
        cut_project(project, tmp_path / "out")


@requires_unix
def test_a_host_path_maps_into_the_deepest_mount(monkeypatch):
    """An output folder inside the footage is its own writable mount: mapping
    it into the read-only footage mount would refuse every write."""
    monkeypatch.setenv("MM_HOST_PATHS", "/videos=/mnt/f/Parkour;/out=/mnt/f/Parkour/day1")
    assert in_container("/mnt/f/Parkour/day1/a.llc") == "/out/a.llc"
    assert in_container("/mnt/f/Parkour/b.mp4") == "/videos/b.mp4"
    assert in_container("/mnt/f/Parkour2/b.mp4") == "/mnt/f/Parkour2/b.mp4"
    assert in_container("/videos/b.mp4") == "/videos/b.mp4"


@requires_unix
def test_a_windows_path_is_taken_with_either_slash(monkeypatch):
    """The tool prints a Windows path with `/`, Explorer copies it with a backslash."""
    monkeypatch.setenv("MM_HOST_PATHS", "/videos=C:/Users/Jörg/My Videos;/data/cuts=C:/Users/Jörg/Moments")
    for typed in ("C:/Users/Jörg/Moments/run/a.llc", "C:\\Users\\Jörg\\Moments\\run\\a.llc"):
        assert in_container(typed) == "/data/cuts/run/a.llc"
    assert in_container("back\\slash.llc") == "back\\slash.llc"


@requires_unix
def test_a_path_of_an_index_made_on_windows_is_shown_as_it_is():
    for path in ("C:\\Films\\a.mp4", "\\\\nas\\films\\a.mp4"):
        assert on_host(path) == path


@requires_unix
def test_a_mounted_folder_may_have_a_semicolon_or_an_equals_sign(monkeypatch):
    monkeypatch.setenv("MM_HOST_PATHS", "/videos=D:/Rome; a=b;/data/cuts=D:/Moments")
    assert in_container("D:/Rome; a=b/x.mp4") == "/videos/x.mp4"
    assert on_host("/data/cuts/x.llc") == "D:/Moments/x.llc"


@requires_unix
def test_with_every_host_path_under_videos_the_containers_own_are_still_found(tmp_path, monkeypatch):
    """`make` mounts /home/me/2025 at /videos/home/me/2025."""
    monkeypatch.setenv("MM_HOST_PATHS", f"{tmp_path}/videos=/;/data=/home/me/.mm_data")
    video = f"{tmp_path}/videos/home/me/2025/a.mp4"
    assert on_host(video) == "/home/me/2025/a.mp4"
    assert in_container("/home/me/2025/a.mp4") == video
    assert in_container(video) == video
    assert in_container("/home/me/.mm_data/labels.csv") == "/data/labels.csv"
    assert in_container("/data/labels.csv") == "/data/labels.csv"
    own = tmp_path / "rotate.csv"
    own.write_text("")
    assert in_container(str(own)) == str(own)
    # Footage under /data on the host does not hide the data folder.
    (tmp_path / "videos" / "data" / "footage").mkdir(parents=True)
    assert in_container("/data") == "/data"
    assert in_container("/data/footage") == f"{tmp_path}/videos/data/footage"


@requires_unix
def test_a_host_folder_can_itself_be_named_videos(tmp_path, monkeypatch):
    """`make best VIDEOS=/videos SUB=a.mp4` passes /videos/videos/a.mp4."""
    host = f"{tmp_path}/videos"
    inside = f"{host}{host}"
    monkeypatch.setenv("MM_HOST_PATHS", f"{host}=/;{inside}={host}")
    (tmp_path / "videos" / host.lstrip("/")).mkdir(parents=True)
    for name in ("a.mp4", "b.mp4"):
        (tmp_path / "videos" / host.lstrip("/") / name).write_bytes(b"x")
    assert in_container(f"{inside}/a.mp4") == f"{inside}/a.mp4"
    assert in_container(f"{host}/b.mp4") == f"{inside}/b.mp4"


@requires_unix
def test_a_new_file_goes_into_a_data_folder_that_is_under_data_on_the_host(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("MM_HOST_PATHS", f"{tmp_path}/videos=/;{data}={data}/mm")
    assert in_container(f"{data}/mm/labels.csv") == f"{data}/labels.csv"


@requires_unix
def test_a_typed_path_means_the_footage_when_the_data_folder_holds_it_too(monkeypatch):
    monkeypatch.setenv("MM_HOST_PATHS", "/videos=/;/videos/drive/f=/drive/f;/data=/drive/f")
    assert in_container("/drive/f/a.mp4") == "/videos/drive/f/a.mp4"
    assert on_host("/data/cuts") == "/drive/f/cuts"


@requires_unix
def test_an_error_shows_a_path_as_it_was_typed(tmp_path, monkeypatch):
    monkeypatch.setenv("MM_HOST_PATHS", f"{tmp_path}=/")
    with pytest.raises(click.BadParameter, match="Path '/home/me/x.llc' does not exist"):
        UserPath(exists=True).convert("/home/me/x.llc", None, None)


@requires_unix
def test_a_project_on_another_drive_of_windows_says_that_losslesscut_cannot_open_it(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MM_HOST_PATHS", f"/videos=D:/Films;{tmp_path}=C:/Users/me/Moments")
    export._say_other_drive.cache_clear()
    for name in ("a", "b"):
        export.write_project(tmp_path / f"{name}.llc", f"/videos/{name}.mp4", [])
    assert capsys.readouterr().err.count("projects on C: whose videos are on D:") == 1
    assert read_project(tmp_path / "a.llc")[0] == "/videos/a.mp4"
