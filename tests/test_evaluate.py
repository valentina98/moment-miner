import pytest
from click.testing import CliRunner

from moment_miner.cli import main
from moment_miner.embeddings.mock import MockBackend
from moment_miner.evaluate import evaluate, load_labels
from moment_miner.store import SegmentStore

from .conftest import requires_ffmpeg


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
