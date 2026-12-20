import types

import numpy as np

from .conftest import requires_ffmpeg
from moment_miner.captions import ClaudeCaptionBackend, MockCaptionBackend
from moment_miner.marks import COLS, TILE_H, TILE_W, MarkStore, grids, important, kept_numbers


class Replies(MockCaptionBackend):
    """Answers every mark request with one fixed reply, and records it."""
    name = "replies"

    def __init__(self, reply):
        self.reply, self.asked = reply, []

    def ask(self, images, text, max_tokens):
        self.asked.append((len(images), images[0].shape, text, max_tokens))
        return self.reply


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
    assert not important(0.0, 8.0, {9})
    assert important(4.0, 10.0, {9})
    assert important(0.0, 8.0, {8})
    assert not important(0.0, 8.0, set())


def test_only_still_numbers_the_video_has_are_kept():
    assert kept_numbers("0, 3, 12, 3 and 10", 10) == {3, 10}
    assert kept_numbers("none", 10) == set()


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
    assert counts == {"videos": 1, "reused": 0, "segments": 2, "important": 1, "errors": 0}
    [(images, shape, text, max_tokens)] = backend.asked
    assert images == 1 and shape == (2 * TILE_H, COLS * TILE_W, 3)  # 10 tiles: two rows
    assert "10 stills" in text and max_tokens >= 256 + 3 * 10
    marks = MarkStore(tmp_path / "data")
    assert {(r["t0"], marks.get(r["id"])) for r in store.segments()} == {(0.0, False), (2.0, True)}

    # A video whose segments are all marked is not asked again unless forced.
    assert mark_indexed(manifest, store, backend, synthetic_video.parent,
                        data_dir=tmp_path / "data", log=lambda *a: None)["reused"] == 1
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


def test_claude_backend_asks_with_the_images_the_text_and_the_token_limit():
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text="1, 2")])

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
    assert any("no still number" in line for line in lines)
    marks = MarkStore(tmp_path / "data")
    assert {marks.get(r["id"]) for r in store.segments()} == {None}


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
    assert {MarkStore(tmp_path / "data").get(r["id"]) for r in store.segments()} == {None}

