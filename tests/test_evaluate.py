import shutil

import pytest
from click.testing import CliRunner

from moment_miner.cli import main
from moment_miner.embeddings.mock import MockBackend
from moment_miner.evaluate import evaluate, load_labels, names, shortest_name
from moment_miner.store import SegmentStore

from .conftest import requires_ffmpeg, requires_unix


def _store_with(tmp_path, be, docs):
    store = SegmentStore(tmp_path, be.name)
    store.add([
        {"id": f"v{i}:0", "video_id": f"v{i}", "path": f"/x/clip{i}.mp4",
         "t0": 10.0, "t1": 18.0, "text": text,
         "vector": be.embed_text([text])[0]}
        for i, text in enumerate(docs)
    ])
    store.rebuild_fts()
    return store


def test_evaluate_recall_and_mrr(tmp_path):
    be = MockBackend()
    store = _store_with(tmp_path, be, ["kong vault", "backflip", "crowd"])
    labels_csv = tmp_path / "labels.csv"
    labels_csv.write_text(
        "query,video,start,end\n"
        "kong vault,clip0.mp4,0:12,0:16\n"      # overlaps stored 10-18 → found
        "kong vault,clip4.mp4,1:00,1:05\n"      # no such video → miss
        "backflip,clip1.mp4,0:20,0:25\n"        # right video, no overlap → miss
        "unfilled template row,,,\n"            # skipped, not a miss
    )
    labels = load_labels(str(labels_csv))
    assert len(labels) == 3
    assert labels[0]["t0"] == 12.0

    report = evaluate(labels, be, store, k=5)
    assert report["n_labels"] == 3
    assert abs(report["recall"] - 1 / 3) < 1e-6
    assert report["mrr"] > 0.3
    by_q = {q["query"]: q for q in report["per_query"]}
    assert by_q["kong vault"]["found"] == 1
    assert by_q["backflip"]["found"] == 0


def test_load_labels_ignores_extra_columns_and_blank_lines(tmp_path):
    """The parkour template carries a `category` column and blank lines between groups.
    Neither is a label field, and neither may reach the returned rows."""
    labels_csv = tmp_path / "labels.csv"
    labels_csv.write_text(
        "query,category,video,start,end\n"
        "kong vault,PK,clip0.mp4,0:12,0:16\n"
        "backflip,flips,,,\n"                    # unfilled idea, skipped
        "\n"                                     # group separator, skipped
        "cliff jump into water,cliff jumping,clip1.mp4,0:01,0:03\n"
    )
    labels = load_labels(str(labels_csv))
    assert len(labels) == 2
    assert set(labels[0]) == {"query", "video", "t0", "t1"}
    assert labels[0]["query"] == "kong vault" and labels[0]["t0"] == 12.0
    assert labels[1]["video"] == "clip1.mp4"


def test_eval_scores_nothing_when_no_row_is_filled(tmp_path):
    labels = tmp_path / "labels.csv"
    labels.write_text("query,video,start,end\nkong,,,\n")
    result = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "eval",
                                       "--labels", str(labels), "--backend", "mock"])
    assert result.exit_code == 1 and "Error: no labels to score" in result.output


@pytest.mark.parametrize("command", ["eval", "locate"])
@pytest.mark.parametrize("rows, message", [
    ("video,vault,start,end\nclip0.mp4,lazy,1,2\n",
     "labels CSV needs columns: query,video"),
    ("query,video,start,end\nlazy,clip0.mp4,soon,2\n",
     "line 2: could not convert string to float: 'soon'"),
    ("query,video,start,end\nlazy,clip0.mp4,1,2\nkong,clip0.mp4,4,3\n",
     "line 3: the end is not after the start"),
    ('query,video,start,end\nkong,clip0.mp4,1,2\n"lazy,clip0.mp4,3,4\ndash,clip0.mp4,5,6\n',
     "after line 2: unexpected end of data; check the quotes there"),
])
def test_a_labels_file_that_cannot_be_read_ends_in_one_error_line(
        tmp_path, command, rows, message):
    labels = tmp_path / "labels.csv"
    labels.write_text(rows)
    args = [command, "--labels", str(labels), "--backend", "mock"]
    if command == "locate":
        args += ["--videos", str(tmp_path)]
    result = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), *args])
    assert result.exit_code == 1
    assert f"Error: {message}" in result.output


def test_a_labels_file_saved_by_excel_or_without_rows_is_read(tmp_path):
    labels = tmp_path / "labels.csv"
    labels.write_bytes(b"\xef\xbb\xbfquery,video,start,end\r\nkong,clip0.mp4,0:01,0:03\r\n")
    assert load_labels(str(labels)) == [
        {"query": "kong", "video": "clip0.mp4", "t0": 1.0, "t1": 3.0}]
    labels.write_text("query,video,start,end\n")
    assert load_labels(str(labels)) == []


def test_a_label_names_the_folder_when_two_videos_have_one_name(tmp_path):
    be, store = MockBackend(), SegmentStore(tmp_path, "mock")
    store.add([{"id": f"{year}:0", "video_id": year, "path": f"/x/{year}/DCIM/C1.MP4", "t0": 0.0,
                "t1": 8.0, "text": "", "vector": be.embed_text(["kong" if year == "2025" else "crowd"])[0]}
               for year in ("2025", "2026")])
    store.rebuild_fts()

    def label(video):
        return [{"query": "kong", "video": video, "t0": 2.0, "t1": 4.0}]

    for video in ("C1.MP4", "DCIM/C1.MP4"):
        with pytest.raises(ValueError, match="is the name of 2 indexed videos: .*such as 2025/DCIM/C1.MP4$"):
            evaluate(label(video), be, store)
    assert evaluate(label("2025/DCIM/C1.MP4"), be, store, k=1)["recall"] == 1
    assert evaluate(label("2026/DCIM/C1.MP4"), be, store, k=1)["recall"] == 0
    assert evaluate(label("5/DCIM/C1.MP4"), be, store)["recall"] == 0


def test_a_label_may_name_any_copy_of_its_video(tmp_path):
    """Of identical files the index holds one, here the backup."""
    be = MockBackend()
    store = _store_with(tmp_path, be, ["kong", "crowd"])
    copies = {"v0": {"/2026/C1.MP4", "/backup/C1.MP4"}, "never indexed": {"/2025/C1.MP4"}}
    for video in ("2026/C1.MP4", "backup/C1.MP4", "C1.MP4", "clip0.mp4"):
        label = [{"query": "kong", "video": video, "t0": 11.0, "t1": 12.0}]
        assert evaluate(label, be, store, k=1, copies=copies)["recall"] == 1, video


@requires_unix
def test_a_whole_path_names_its_video_where_no_shorter_one_does():
    paths = "/footage/C1.MP4", "/old/footage/C1.MP4"
    assert [shortest_name(p, paths) for p in paths] == ["/footage/C1.MP4", "old/footage/C1.MP4"]
    assert [names("/footage/C1.MP4", p) for p in paths] == [True, False]


@pytest.mark.parametrize("typed", [r"2026\C1.MP4", "2026/C1.MP4", r"D:\2026\C1.MP4", "D:/2026/C1.MP4"])
def test_a_label_may_name_its_video_as_windows_does(tmp_path, monkeypatch, typed):
    monkeypatch.setenv("MM_HOST_PATHS", "/videos/D=D:/")
    (tmp_path / "labels.csv").write_text(f"query,video,start,end\nkong,{typed},1,2\n")
    [label] = load_labels(str(tmp_path / "labels.csv"))
    assert names(label["video"], "/videos/D/2026/C1.MP4")
    assert not names(label["video"], "/videos/D/2025/C1.MP4")


@requires_ffmpeg
def test_locate_skips_a_label_that_fits_two_videos(tmp_path, synthetic_video, monkeypatch):
    for name in ("2025/a.mp4", "2026/a.mp4", "2026/b.mxf", ".Trashes/b.mxf"):
        (tmp_path / "in" / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(synthetic_video, tmp_path / "in" / name)
    labels = tmp_path / "labels.csv"
    labels.write_text("query,video\ntest pattern,a.mp4\ntest pattern,2026/a.mp4\nany file,b.mxf\n")
    result = CliRunner().invoke(main, [
        "--data-dir", str(tmp_path / "data"), "locate", "--labels", str(labels),
        "--videos", str(tmp_path / "in"), "--backend", "mock"])
    assert "skipped a.mp4: the name of 2 videos there, name the folder too" in result.output
    assert result.output.count("test pattern  [a.mp4]") == 1, result.output
    assert "any file  [b.mxf]" in result.output, result.output
    monkeypatch.chdir(tmp_path / "in" / "2026")
    result = CliRunner().invoke(main, [
        "--data-dir", str(tmp_path / "data"), "locate", "--labels", str(labels), "--videos", ".",
        "--backend", "mock"])
    assert result.output.count("test pattern  [a.mp4]") == 2, result.output


@requires_ffmpeg
def test_locate_reads_the_times_that_eval_reads(tmp_path, synthetic_video):
    labels = tmp_path / "labels.csv"
    labels.write_text("query,video,start,end\n"
                      "test pattern,test_video.mp4,0:01.5,0:03\n"
                      "no times yet,test_video.mp4\n")
    result = CliRunner().invoke(main, [
        "--data-dir", str(tmp_path / "data"), "locate", "--labels", str(labels),
        "--videos", str(synthetic_video.parent), "--backend", "mock", "-o", str(tmp_path / "out")])
    assert result.exit_code == 0, result.output
    page = (tmp_path / "out" / "locate.html").read_text()
    assert '"label": [1.5, 3.0]' in page and '"label": null' in page
