import os
import types

import numpy as np
import pytest

from .conftest import requires_ffmpeg
from moment_miner.captions import CaptionCache, ClaudeCaptionBackend, MockCaptionBackend
from moment_miner.marks import (COLS, THINKING_ROOM, TILE_H, TILE_W, MarkStore, grids, important,
                                kept_numbers, sections)


class Replies(MockCaptionBackend):
    """Answers the mark requests with these replies in turn, the last one for
    every later request, and records them."""
    name = "replies"

    def __init__(self, *replies):
        self.replies, self.asked = replies, []

    def ask(self, images, text, max_tokens):
        self.asked.append((len(images), images[0].shape, text, max_tokens))
        return self.replies[min(len(self.asked), len(self.replies)) - 1]


def _indexed(tmp_path, synthetic_video):
    from moment_miner.embeddings.mock import MockBackend
    from moment_miner.indexer import index_pending
    from moment_miner.manifest import Manifest
    from moment_miner.store import SegmentStore

    manifest = Manifest(tmp_path / "data" / "manifest.db")
    manifest.scan(synthetic_video.parent)
    store = SegmentStore(tmp_path / "data", "mock")
    index_pending(manifest, store, MockBackend(), use_asr=False, log=lambda *a: None)
    return manifest, store


def test_a_still_marks_the_segments_its_second_overlaps():
    # Still 9 stands for second 8-9.
    assert not important(0.0, 8.0, sections({9}))
    assert important(4.0, 10.0, sections({9}))
    assert important(0.0, 8.0, sections({8}))
    assert not important(3.0, 7.0, sections({1, 2, 3, 8}))


def test_a_segment_past_what_the_model_saw_has_no_mark(tmp_path):
    marks = MarkStore(tmp_path)
    marks.put("v", 20.0, [(0, 3)], "mock")
    assert marks.get({"video_id": "v", "t0": 18.0, "t1": 20.0}) is False
    assert marks.get({"video_id": "v", "t0": 20.0, "t1": 22.0}) is None


def test_neighbouring_stills_make_one_section():
    assert sections({9, 2, 1, 3, 11}) == [(0, 3), (8, 9), (10, 11)]


def test_a_reply_is_read_as_still_numbers_and_ranges_or_refused():
    assert kept_numbers("3, 10, 3", 10) == {3, 10}
    assert kept_numbers(" 2-4,7 ", 10) == {2, 3, 4, 7}
    assert kept_numbers("9, 12", 10) == {9}  # past the last still
    for reply in ("none", " None.\n", '"none"'):
        assert kept_numbers(reply, 81) == set()
    # Prose, echoed counts and timestamps are no list of stills: reading the
    # digits in them would mark the wrong seconds. A still that does not exist
    # is a mistake, not a video with nothing in it.
    for reply in ("None of the 81 stills are worth keeping.", "All 81 stills.",
                  "Keep 21 (20.5 s)", "", "none, 4", "82", "I cannot tell: none."):
        with pytest.raises(ValueError):
            kept_numbers(reply, 81)


def test_grids_hold_81_numbered_tiles_a_page_and_keep_a_still_upright():
    pages = grids(np.zeros((90, 160, 90, 3), np.uint8))  # portrait stills
    assert [p.shape for p in pages] == [(COLS * TILE_H, COLS * TILE_W, 3), (TILE_H, COLS * TILE_W, 3)]
    # A portrait still is padded with white beside it, not stretched over the tile.
    assert (pages[0][TILE_H // 2, TILE_W - 5] == 255).all()
    assert (pages[0][TILE_H // 2, TILE_W // 2] == 0).all()


@requires_ffmpeg
def test_marks_decide_which_segments_caption_only_marked_buys(tmp_path, synthetic_video):
    from moment_miner.indexer import caption_indexed, mark_indexed

    manifest, store = _indexed(tmp_path, synthetic_video)
    spans = sorted((r["t0"], r["t1"]) for r in store.segments())
    assert spans == [(0.0, 8.0), (2.0, 10.0)]

    # Stills 9 and 10 cover seconds 8-10: only the later segment.
    backend = Replies("9, 10")
    counts = mark_indexed(manifest, store, backend, synthetic_video.parent,
                          data_dir=tmp_path / "data", log=lambda *a: None)
    assert counts == {"videos": 1, "reused": 0, "segments": 2, "important": 1, "nothing": 0,
                      "errors": 0}
    [(images, shape, text, max_tokens)] = backend.asked
    assert images == 1 and shape == (2 * TILE_H, COLS * TILE_W, 3)  # 10 tiles: two rows
    assert "10 stills" in text and max_tokens == 256 + 4 * 10 + THINKING_ROOM
    marks = MarkStore(tmp_path / "data")
    assert {(r["t0"], marks.get(r)) for r in store.segments()} == {(0.0, False), (2.0, True)}

    assert marks.kept(store.segments()[0]["video_id"]) == [(8, 10)]

    # A video marked before is not asked again unless forced.
    lines = []
    assert mark_indexed(manifest, store, backend, synthetic_video.parent,
                        data_dir=tmp_path / "data", log=lines.append)["reused"] == 1
    assert lines[0].endswith("already marked, --force asks again")
    mark_indexed(manifest, store, backend, synthetic_video.parent,
                 data_dir=tmp_path / "data", force=True, log=lambda *a: None)
    assert len(backend.asked) == 2

    counts = caption_indexed(manifest, store, MockCaptionBackend(), synthetic_video.parent,
                             data_dir=tmp_path / "data", only_marked=True, log=lambda *a: None)
    assert (counts["captioned"], counts["not_important"]) == (1, 1)
    captioned = {r["t0"] for r in store.segments() if r["text"]}
    assert captioned == {2.0}

    # Without the flag the segment left out is bought as usual.
    counts = caption_indexed(manifest, store, MockCaptionBackend(), synthetic_video.parent,
                             data_dir=tmp_path / "data", log=lambda *a: None)
    assert (counts["captioned"], counts["reused"]) == (1, 1)


@requires_ffmpeg
def test_marks_hold_for_another_window_without_another_request(tmp_path, synthetic_video):
    from moment_miner.embeddings.mock import MockBackend
    from moment_miner.indexer import caption_indexed, index_pending, mark_indexed

    manifest, store = _indexed(tmp_path, synthetic_video)
    backend = Replies("9, 10")
    mark_indexed(manifest, store, backend, synthetic_video.parent,
                 data_dir=tmp_path / "data", log=lambda *a: None)
    index_pending(manifest, store, MockBackend(), use_asr=False, win=2.0, stride=2.0,
                  log=lambda *a: None)

    # A caption of the first window in a place this pass leaves alone is no reason to stop.
    vid = store.segments()[0]["video_id"]
    CaptionCache(tmp_path / "data").put(f"{vid}:0.0", 0.0, 8.0, {"action": "old"}, "mock")
    counts = caption_indexed(manifest, store, MockCaptionBackend(), synthetic_video.parent,
                             data_dir=tmp_path / "data", only_marked=True, log=lambda *a: None)
    assert (counts["captioned"], counts["not_important"]) == (1, 4)
    assert [r["t0"] for r in store.segments() if r["text"]] == [8.0]
    assert mark_indexed(manifest, store, backend, synthetic_video.parent,
                        data_dir=tmp_path / "data", log=lambda *a: None)["reused"] == 1
    assert len(backend.asked) == 1


@requires_ffmpeg
def test_only_marked_captions_a_video_that_was_never_marked(tmp_path, synthetic_video):
    from moment_miner.indexer import caption_indexed

    manifest, store = _indexed(tmp_path, synthetic_video)
    counts = caption_indexed(manifest, store, MockCaptionBackend(), synthetic_video.parent,
                             data_dir=tmp_path / "data", only_marked=True, log=lambda *a: None)
    assert (counts["captioned"], counts["not_important"]) == (2, 0)


@requires_ffmpeg
def test_mm_mark_with_the_mock_model(tmp_path, synthetic_video):
    from click.testing import CliRunner

    from moment_miner.cli import main

    _indexed(tmp_path, synthetic_video)
    result = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "mark",
                                       str(synthetic_video.parent), "--model", "mock",
                                       "--backend", "mock"])
    assert result.exit_code == 0, result.output
    assert "2 of 2 segments important" in result.output
    assert "'videos': 1" in result.output


def _question(tmp_path, synthetic_video, monkeypatch, *options):
    from click.testing import CliRunner

    from moment_miner.cli import main

    asked = []
    monkeypatch.setattr(MockCaptionBackend, "ask",
                        lambda self, images, text, max_tokens: asked.append(text) or "1")
    _indexed(tmp_path, synthetic_video)
    result = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "mark",
                                       str(synthetic_video.parent), "--model", "mock",
                                       "--backend", "mock", *options])
    assert result.exit_code == 0, result.output
    [text] = asked
    return text


@requires_ffmpeg
def test_the_parkour_profile_asks_in_the_words_that_were_measured(tmp_path, synthetic_video,
                                                                  monkeypatch):
    assert _question(tmp_path, synthetic_video, monkeypatch, "--profile", "parkour") == (
        "This image is a grid of 10 stills, numbered in reading order (left to right, top to "
        "bottom), from one 10-second parkour video, one still every second, numbered across all "
        "images; still k shows the moment k - 0.5 seconds into the video. An editor wants to cut "
        "this video down to the sections worth keeping: moves, tricks, anything a viewer would "
        "want to see. Sections where nothing happens are not important, though a striking shot "
        "can still be worth keeping. List the numbers of the stills worth keeping. Answer with "
        "the numbers only, comma-separated, or \"none\".")


@requires_ffmpeg
def test_without_a_profile_the_mark_question_fits_any_footage(tmp_path, synthetic_video,
                                                              monkeypatch):
    text = _question(tmp_path, synthetic_video, monkeypatch)
    assert "from one 10-second video, one still" in text
    assert "worth keeping: anything a viewer would want to see." in text
    assert "parkour" not in text and "tricks" not in text


@requires_ffmpeg
def test_the_mark_question_names_the_footage_and_what_to_keep(tmp_path, synthetic_video,
                                                              monkeypatch):
    text = _question(tmp_path, synthetic_video, monkeypatch, "--footage", "wedding",
                     "--keep", "the couple, {speeches}")
    assert "10-second wedding video" in text
    assert "worth keeping: the couple, {speeches}, anything a viewer" in text


def test_claude_backend_asks_with_the_images_the_text_and_the_token_limit():
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text="1, 2")],
                                     usage=types.SimpleNamespace(input_tokens=1, output_tokens=1))

    backend = ClaudeCaptionBackend("claude-haiku-4-5",
                                   client=types.SimpleNamespace(messages=types.SimpleNamespace(create=create)))
    assert backend.ask([np.zeros((16, 16, 3), np.uint8)] * 2, "which?", max_tokens=300) == "1, 2"
    [call] = calls
    content = call["messages"][0]["content"]
    assert [c["type"] for c in content] == ["image", "image", "text"]
    assert call["max_tokens"] == 300


@requires_ffmpeg
def test_a_reply_without_a_still_number_leaves_the_video_unmarked(tmp_path, synthetic_video):
    """A refusal or a cut-off reply is not a judgment that nothing is worth
    keeping, so it must not mark every segment not important."""
    from moment_miner.indexer import mark_indexed

    manifest, store = _indexed(tmp_path, synthetic_video)
    lines = []
    counts = mark_indexed(manifest, store, Replies("I cannot tell from these stills."),
                          synthetic_video.parent, data_dir=tmp_path / "data", log=lines.append)
    assert counts["errors"] == 1 and counts["videos"] == 0
    assert any("not a list of still numbers" in line for line in lines)
    marks = MarkStore(tmp_path / "data")
    assert {marks.get(r) for r in store.segments()} == {None}


@requires_ffmpeg
def test_two_answers_of_none_mark_a_video_as_holding_nothing(tmp_path, synthetic_video):
    from moment_miner.indexer import caption_indexed, mark_indexed

    manifest, store = _indexed(tmp_path, synthetic_video)
    backend, lines, answered = Replies("none"), [], []
    counts = mark_indexed(manifest, store, backend, synthetic_video.parent, footage="parkour",
                          keep="moves", data_dir=tmp_path / "data", log=lines.append,
                          answered=answered.append)
    assert counts == {"videos": 1, "reused": 0, "segments": 2, "important": 0, "nothing": 1,
                      "errors": 0}
    assert "nothing worth keeping, asked twice" in lines[-1]
    assert answered == [10, 10]
    first, second = (text for _, _, text, _ in backend.asked)
    assert "not against the rest of the video" in second
    assert "parkour video" in second and "that show moves, something happening" in second
    assert "not against" not in first

    marks = MarkStore(tmp_path / "data")
    assert marks.kept(store.segments()[0]["video_id"]) == []
    assert {marks.get(r) for r in store.segments()} == {False}
    assert mark_indexed(manifest, store, backend, synthetic_video.parent,
                        data_dir=tmp_path / "data", log=lambda *a: None)["reused"] == 1
    counts = caption_indexed(manifest, store, MockCaptionBackend(), synthetic_video.parent,
                             data_dir=tmp_path / "data", only_marked=True, log=lambda *a: None)
    assert (counts["captioned"], counts["not_important"]) == (0, 2)


@requires_ffmpeg
@pytest.mark.parametrize("second, kept, errors", [
    ("9, 10", [(8, 10)], 0),  # one answer that finds something is enough
    ("I cannot tell.", None, 1),  # no answer: the video is not judged
])
def test_one_answer_of_none_is_not_enough(tmp_path, synthetic_video, second, kept, errors):
    from moment_miner.indexer import mark_indexed

    manifest, store = _indexed(tmp_path, synthetic_video)
    counts = mark_indexed(manifest, store, Replies("none", second), synthetic_video.parent,
                          data_dir=tmp_path / "data", log=lambda *a: None)
    assert (counts["nothing"], counts["errors"]) == (0, errors)
    assert MarkStore(tmp_path / "data").kept(store.segments()[0]["video_id"]) == kept


@requires_ffmpeg
def test_a_budget_spent_by_the_first_question_still_pays_for_the_second(tmp_path, synthetic_video):
    """Its answer alone is not stored, so every further run would buy it again."""
    from moment_miner.captions import MissingCaptionCredentials
    from moment_miner.indexer import mark_indexed

    asked = []

    def create(**kwargs):
        asked.append(kwargs)
        return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text="none")],
                                     usage=types.SimpleNamespace(input_tokens=1000, output_tokens=1))

    manifest, store = _indexed(tmp_path, synthetic_video)
    backend = ClaudeCaptionBackend(
        "claude-haiku-4-5", paid_budget_usd=0.0001,
        client=types.SimpleNamespace(messages=types.SimpleNamespace(create=create)))
    mark_indexed(manifest, store, backend, synthetic_video.parent,
                 data_dir=tmp_path / "data", log=lambda *a: None)
    assert len(asked) == 2
    with pytest.raises(MissingCaptionCredentials, match="is reached"):
        backend.preflight()
    assert MarkStore(tmp_path / "data").kept(store.segments()[0]["video_id"]) == []


@requires_ffmpeg
def test_a_still_that_does_not_decode_leaves_the_video_unmarked(tmp_path, synthetic_video, monkeypatch):
    """Tiles are numbered in order, so one missing still would move every
    later number to the wrong second."""
    import moment_miner.indexer as indexer

    real = indexer.extract_stills
    monkeypatch.setattr(indexer, "extract_stills", lambda path, times, side: real(path, times, side)[1:])
    manifest, store = _indexed(tmp_path, synthetic_video)
    backend = Replies("1, 2")
    counts = indexer.mark_indexed(manifest, store, backend, synthetic_video.parent,
                                  data_dir=tmp_path / "data", log=lambda *a: None)
    assert counts["errors"] == 1 and backend.asked == []
    assert {MarkStore(tmp_path / "data").get(r) for r in store.segments()} == {None}


def test_a_reply_cut_off_at_the_token_limit_is_refused():
    def create(**kwargs):
        return types.SimpleNamespace(stop_reason="max_tokens",
                                     usage=types.SimpleNamespace(input_tokens=1, output_tokens=1),
                                     content=[types.SimpleNamespace(type="text", text="1, 2, 3, 1")])

    backend = ClaudeCaptionBackend("claude-haiku-4-5",
                                   client=types.SimpleNamespace(messages=types.SimpleNamespace(create=create)))
    with pytest.raises(RuntimeError, match="cut off"):
        backend.ask([np.zeros((16, 16, 3), np.uint8)], "which?", max_tokens=300)


@requires_ffmpeg
def test_the_tail_after_the_last_whole_second_gets_a_still(tmp_path, synthetic_video):
    """A 10.5 s video has 11 stills; the last one, inside 10-10.5 s, can
    mark the last segment."""
    import subprocess

    from moment_miner.indexer import mark_indexed

    clip = tmp_path / "tail" / "tail.mp4"
    clip.parent.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc=duration=10.5:size=160x120:rate=10", "-c:v", "libx264",
                    "-preset", "ultrafast", str(clip)], check=True, capture_output=True)
    manifest, store = _indexed(tmp_path, clip)
    backend = Replies("11")
    counts = mark_indexed(manifest, store, backend, clip.parent,
                          data_dir=tmp_path / "data", log=lambda *a: None)
    assert counts["errors"] == 0 and "11 stills" in backend.asked[0][2]
    marks = MarkStore(tmp_path / "data")
    last = max(store.segments(), key=lambda r: r["t1"])
    assert marks.get(last) is True


@requires_ffmpeg
def test_a_video_one_frame_over_a_whole_second_is_marked(tmp_path, synthetic_video):
    """251 frames at 25 fps last 10.04 s, and the last one starts at 10.00 s:
    a still at the centre of the last 0.04 s would find no frame."""
    import subprocess

    from moment_miner.indexer import mark_indexed

    clip = tmp_path / "over" / "over.mp4"
    clip.parent.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc=duration=10.04:size=160x120:rate=25", "-c:v", "libx264",
                    "-preset", "ultrafast", str(clip)], check=True, capture_output=True)
    manifest, store = _indexed(tmp_path, clip)
    backend = Replies("10")
    counts = mark_indexed(manifest, store, backend, clip.parent,
                          data_dir=tmp_path / "data", log=lambda *a: None)
    assert counts["errors"] == 0 and "10 stills" in backend.asked[0][2]


def _read_only(monkeypatch):
    """Every SQLite file opens read-only, which holds for root too."""
    import sqlite3

    connect = sqlite3.connect
    monkeypatch.setattr("moment_miner.marks.sqlite3.connect",
                        lambda path: connect(f"file:{path}?mode=ro", uri=True))


@requires_ffmpeg
def test_a_store_that_cannot_be_written_stops_before_any_request(tmp_path, synthetic_video,
                                                                  monkeypatch):
    from moment_miner.indexer import mark_indexed

    manifest, store = _indexed(tmp_path, synthetic_video)
    MarkStore(tmp_path / "data")
    _read_only(monkeypatch)
    backend = Replies("1")
    with pytest.raises(RuntimeError, match="cannot write marks"):
        mark_indexed(manifest, store, backend, synthetic_video.parent,
                     data_dir=tmp_path / "data", log=lambda *a: None)
    assert backend.asked == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into a read-only folder")
def test_a_store_in_a_folder_that_cannot_be_written_fails_the_write_check(tmp_path):
    MarkStore(tmp_path)
    tmp_path.chmod(0o555)
    try:
        with pytest.raises(RuntimeError, match="cannot write marks"):
            MarkStore(tmp_path).check_writable()
    finally:
        tmp_path.chmod(0o755)


@requires_ffmpeg
def test_only_marked_reads_marks_from_a_store_that_cannot_be_written(tmp_path, synthetic_video,
                                                                     monkeypatch):
    from moment_miner.indexer import caption_indexed

    manifest, store = _indexed(tmp_path, synthetic_video)
    again = lambda: caption_indexed(manifest, store, MockCaptionBackend(), synthetic_video.parent,
                                    data_dir=tmp_path / "data", only_marked=True,
                                    log=lambda *a: None)
    assert again()["captioned"] == 2
    _read_only(monkeypatch)
    assert (again()["reused"], again()["errors"]) == (2, 0)


@requires_ffmpeg
def test_a_video_too_long_for_one_request_is_not_asked_about(tmp_path, synthetic_video, monkeypatch):
    from moment_miner import indexer

    manifest, store = _indexed(tmp_path, synthetic_video)
    monkeypatch.setattr(indexer, "MAX_GRIDS", 0)
    asked = []
    counts = indexer.mark_indexed(manifest, store, Replies("1"), synthetic_video.parent,
                                  data_dir=tmp_path / "data", log=lambda *a: None,
                                  confirm=asked.append)
    assert asked == [] and counts["errors"] == 1


@requires_ffmpeg
def test_a_mark_that_cannot_be_stored_ends_the_run(tmp_path, synthetic_video, monkeypatch):
    import shutil
    import sqlite3

    from moment_miner.indexer import mark_indexed

    # Another length, so that it is no copy.
    other = synthetic_video.with_name("other.mp4")
    shutil.copy(synthetic_video, other)
    with other.open("ab") as f:
        f.write(b"more")
    manifest, store = _indexed(tmp_path, synthetic_video)

    def full(*_):
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(MarkStore, "put", full)
    backend = Replies("1", "1")
    with pytest.raises(RuntimeError, match="cannot write marks to .*: database or disk is full"):
        mark_indexed(manifest, store, backend, synthetic_video.parent, data_dir=tmp_path / "data",
                     log=lambda *a: None)
    assert len(backend.asked) == 1
