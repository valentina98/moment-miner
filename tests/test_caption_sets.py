import contextlib
import shutil
import sqlite3
import time
import types

import pytest
from click.testing import CliRunner

from moment_miner import batches, indexer
from moment_miner.captions import CaptionCache
from moment_miner.cli import main
from moment_miner.guard import Lock
from moment_miner.manifest import Manifest
from moment_miner.store import SegmentStore

from .conftest import requires_ffmpeg, requires_unix
from .test_batches import _stopped, api  # noqa: F401
from .test_captions import _fts, _indexed, _read_only
from .test_captions import _mm as _paid
from .test_cli import _captioned, _mm, _search_state


def _add_set(data_dir, name, action, model, only=None):
    """A caption set with this action in the segments that start at `only`."""
    cache = CaptionCache(data_dir, name)
    for s in SegmentStore(data_dir, "mock").segments():
        if only is None or s["t0"] in only:
            cache.put(s["id"], s["t0"], s["t1"], {"action": action}, model)


@requires_unix
@requires_ffmpeg
def test_search_reads_the_set_that_was_named_until_another_one_is(tmp_path, synthetic_video):
    data_dir = _captioned(tmp_path, synthetic_video)
    vid = Manifest(data_dir / "manifest.db").video(str(synthetic_video))["id"]
    Manifest(data_dir / "manifest.db").add_transcript(vid, [(0.5, 1.0, "hello there")])
    index = ("index", str(synthetic_video.parent), "--backend", "mock", "--no-asr", "--no-estimate")
    assert _mm(data_dir, *index).exit_code == 0
    first = _search_state(data_dir)
    _add_set(data_dir, "sonnet", "kong vault", "claude-sonnet-5-6", only=(0.0,))

    result = _mm(data_dir, "caption-use", "sonnet")
    assert result.exit_code == 0, result.output
    assert "index 'mock': 1 of 2 segments have a caption in set 'sonnet'" in result.output
    path = str(synthetic_video)
    texts = {t0: text for (_, t0), text in _search_state(data_dir).items()}
    assert texts.pop(0.0) == "hello there kong vault" and set(texts.values()) == {""}
    store = SegmentStore(data_dir, "mock")
    assert len(_fts(store, "vault")) == 1 and not _fts(store, "mock")
    assert not [s for s in store.segments() if s["t0"] and s["action"]]
    status = _mm(data_dir, "status").output
    assert "captions: 2 in set 'default' by mock\n" in status
    assert "captions: 1 in set 'sonnet' by claude-sonnet-5-6, read by search\n" in status

    # A new index of the same footage has no other source than the captions.
    sonnet = _search_state(data_dir)
    shutil.rmtree(data_dir / "lance")
    (data_dir / "manifest.db").unlink()
    manifest = Manifest(data_dir / "manifest.db")
    manifest.add_transcript(vid, [(0.5, 1.0, "hello there")])
    assert _mm(data_dir, *index).exit_code == 0
    assert _search_state(data_dir) == sonnet and (path, 0.0) in sonnet

    assert _mm(data_dir, "caption-use", "default").exit_code == 0
    assert _search_state(data_dir) == first


@requires_ffmpeg
def test_new_captions_go_into_search_only_from_the_set_it_reads(tmp_path, synthetic_video):
    data_dir = _captioned(tmp_path, synthetic_video)
    _add_set(data_dir, "trial", "kong vault", "m", only=(0.0,))
    assert _mm(data_dir, "caption-use", "trial").exit_code == 0
    caption = ("caption", str(synthetic_video.parent), "--model", "mock", "--backend", "mock")

    result = _mm(data_dir, *caption, "--force")
    assert "set 'default' is kept in the cache only; search reads 'trial'" in result.output
    assert not _fts(SegmentStore(data_dir, "mock"), "mock")
    result = _mm(data_dir, *caption, "--caption-set", "trial")
    assert "kept in the cache only" not in result.output
    assert len(_fts(SegmentStore(data_dir, "mock"), "mock")) == 1


@requires_ffmpeg
def test_force_says_whose_captions_it_replaces(tmp_path, synthetic_video):
    data_dir = _captioned(tmp_path, synthetic_video)
    _add_set(data_dir, "default", "kong vault", "claude-haiku-5-5", only=(0.0,))
    caption = ("caption", str(synthetic_video.parent), "--model", "mock", "--backend", "mock")
    says = "this replaces captions in set 'default': 1 by claude-haiku-5-5, 1 by mock"
    assert "replaces" not in _mm(data_dir, *caption).output
    assert "replaces" not in _mm(data_dir, *caption, "--force", "--caption-set", "new").output
    assert says in _mm(data_dir, *caption, "--force").output


@requires_ffmpeg
def test_force_says_so_too_when_the_captions_are_of_another_window(tmp_path, synthetic_video):
    data_dir = _captioned(tmp_path, synthetic_video)
    folder = str(synthetic_video.parent)
    assert _mm(data_dir, "index", folder, "--backend", "mock", "--no-asr", "--no-estimate",
               "--window", "4", "--yes").exit_code == 0
    result = _mm(data_dir, "caption", folder, "--model", "mock", "--backend", "mock", "--force")
    # Of the captions at 0 and 2 s, only the first starts where a new segment does.
    assert "this replaces captions in set 'default': 1 by mock;" in result.output


@requires_ffmpeg
def test_a_change_that_was_stopped_is_reported_until_it_is_finished(
        tmp_path, synthetic_video, monkeypatch):
    data_dir = _captioned(tmp_path, synthetic_video)
    before = _search_state(data_dir)
    _add_set(data_dir, "sonnet", "kong vault", "m")
    CaptionCache(data_dir).forget([{"id": s["id"]} for s in SegmentStore(data_dir, "mock").segments()
                                   if s["t0"]])

    def stopped(self):
        raise RuntimeError("the disk is full")

    with monkeypatch.context() as full:
        full.setattr(CaptionCache, "let_search_read", stopped)
        result = _mm(data_dir, "caption-use", "sonnet")
    assert "Error: the disk is full; run the same command again" in result.output
    assert set(_search_state(data_dir).values()) == {"kong vault"}
    drop = ("caption-drop", "--caption-set", "sonnet", "--yes")
    assert "`mm caption-use sonnet` was stopped before its end" in _mm(data_dir, *drop).output
    assert "`mm caption-use sonnet` has not finished" in _mm(data_dir, "status").output

    assert _mm(data_dir, "caption-use", "default").exit_code == 0
    assert "has not finished" not in _mm(data_dir, "status").output
    texts = {t0: text for (_, t0), text in _search_state(data_dir).items()}
    assert texts.pop(0.0) == before[str(synthetic_video), 0.0] and set(texts.values()) == {""}
    assert _mm(data_dir, *drop).exit_code == 0


@requires_ffmpeg
def test_the_same_command_again_renews_the_word_index_too(tmp_path, synthetic_video, monkeypatch):
    data_dir = _captioned(tmp_path, synthetic_video)
    _add_set(data_dir, "sonnet", "kong vault", "m")
    renewed, rebuild_fts = [], SegmentStore.rebuild_fts

    def stopped(self):
        raise RuntimeError("stopped")

    monkeypatch.setattr(SegmentStore, "rebuild_fts", stopped)
    assert _mm(data_dir, "caption-use", "sonnet").exit_code == 1
    monkeypatch.setattr(SegmentStore, "rebuild_fts",
                        lambda self: (renewed.append(1), rebuild_fts(self)))
    assert _mm(data_dir, "caption-use", "sonnet").exit_code == 0 and renewed


@requires_ffmpeg
def test_a_caption_replaced_without_force_is_announced_too(tmp_path, synthetic_video):
    data_dir = _captioned(tmp_path, synthetic_video)
    with contextlib.closing(sqlite3.connect(data_dir / "captions.db")) as db, db:
        # As if --stride had given the last segment another end.
        db.execute("UPDATE captions SET t1 = t1 - 1, model = 'claude-haiku-4-5' WHERE t0 > 0")
    result = _mm(data_dir, "caption", str(synthetic_video.parent), "--model", "mock",
                 "--backend", "mock")
    assert "this replaces captions in set 'default': 1 by claude-haiku-4-5;" in result.output


@requires_ffmpeg
def test_a_changed_video_keeps_its_speech_until_it_is_indexed_again(tmp_path, synthetic_video):
    data_dir = _captioned(tmp_path, synthetic_video)
    manifest = Manifest(data_dir / "manifest.db")
    manifest.add_transcript(manifest.video(str(synthetic_video))["id"], [(0.5, 1.0, "hello there")])
    assert _mm(data_dir, "index", str(synthetic_video.parent), "--backend", "mock", "--no-asr",
               "--no-estimate").exit_code == 0
    before = _search_state(data_dir)
    _add_set(data_dir, "sonnet", "kong vault", "m")
    synthetic_video.write_bytes(synthetic_video.read_bytes() + b"changed")
    manifest.scan(synthetic_video.parent)
    assert "2 of changed videos keep their old text" in _mm(data_dir, "caption-use", "sonnet").output
    assert _search_state(data_dir) == before


@requires_ffmpeg
def test_search_can_go_back_to_an_empty_default_set(tmp_path, synthetic_video):
    _indexed(tmp_path, synthetic_video)
    data_dir = tmp_path / "data"
    _add_set(data_dir, "sonnet", "kong vault", "m")
    for name, texts in (("sonnet", {"kong vault"}), ("default", {""})):
        assert _mm(data_dir, "caption-use", name).exit_code == 0
        assert set(_search_state(data_dir).values()) == texts
    assert "captions: none in set 'default', read by search" in _mm(data_dir, "status").output
    assert _mm(data_dir, "caption-drop", "--caption-set", "sonnet", "--yes").exit_code == 0


def test_captions_that_cannot_be_written_are_one_error_line(tmp_path, monkeypatch):
    for name in ("default", "sonnet"):
        CaptionCache(tmp_path, name).put("a:0.0", 0.0, 8.0, {"action": "x"}, "m")
    _read_only(monkeypatch)
    for command in (("caption-use", "sonnet"), ("caption-drop", "--caption-set", "sonnet", "--yes")):
        result = _mm(tmp_path, *command)
        assert isinstance(result.exception, SystemExit) and "cannot write captions" in result.output


@requires_unix
@requires_ffmpeg
def test_a_caption_that_only_the_index_holds_is_never_taken_out(tmp_path, synthetic_video):
    data_dir = _captioned(tmp_path, synthetic_video)
    before = _search_state(data_dir)
    (data_dir / "captions.db").unlink()
    _add_set(data_dir, "sonnet", "kong vault", "m", only=(0.0,))
    index = ("index", str(synthetic_video.parent), "--backend", "mock", "--no-asr", "--no-estimate")
    assert _mm(data_dir, *index).exit_code == 0
    assert "already" in _mm(data_dir, "caption-use", "default").output
    assert _search_state(data_dir) == before
    assert _mm(data_dir, "caption-use", "sonnet").exit_code == 0
    path = str(synthetic_video)
    assert _search_state(data_dir) == {**before, (path, 0.0): "kong vault"}


@requires_ffmpeg
def test_the_question_before_buying_names_a_set_that_search_does_not_read(
        tmp_path, synthetic_video, monkeypatch, api):  # noqa: F811
    _indexed(tmp_path, synthetic_video)
    for options, says in ((), False), (("--caption-set", "sonnet"), True):
        result = _paid(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch",
                       *options, answer="n\n")
        assert ("for set 'sonnet', which search does not read" in result.output) == says
    assert not api.sent


def test_only_a_set_that_search_does_not_read_can_be_deleted(tmp_path):
    for name in ("default", "sonnet"):
        cache = CaptionCache(tmp_path, name)
        for t0 in (0.0, 4.0):
            cache.put(f"a:{t0}", t0, t0 + 8, {"action": "x", "things": "wall, mat"}, f"by-{name}")

    def drop(*args, answer=None):
        return CliRunner().invoke(main, ["--data-dir", str(tmp_path), "caption-drop", *args],
                                  input=answer)

    assert drop().exit_code == drop("mood", "--caption-set", "sonnet").exit_code == 2
    assert drop("mood", "--caption-set", "", "--yes").exit_code == 2
    assert "there are: default, sonnet" in drop("--caption-set", "sonet", "--yes").output
    assert "search reads set 'default'" in drop("--caption-set", "default", "--yes").output
    asked = drop("--caption-set", "sonnet", answer="n\n")
    assert "Delete set 'sonnet': 2 caption(s) by by-sonnet?" in asked.output
    assert dict(cache.sets()) == {"default": 2, "sonnet": 2}
    index = Lock(tmp_path, "index")
    assert index.take()
    assert "another mm command" in drop("--caption-set", "sonnet", "--yes").output
    index.release()
    assert drop("--caption-set", "sonnet", answer="y\n").exit_code == 0
    assert dict(cache.sets()) == {"default": 2}


def test_an_unknown_set_changes_nothing(tmp_path):
    CaptionCache(tmp_path).put("a:0.0", 0.0, 8.0, {"action": "x"}, "m")
    result = _mm(tmp_path, "caption-use", "sonnet")
    assert result.exit_code == 1 and "there are: default" in result.output
    assert CaptionCache(tmp_path).search_set == "default"


@requires_ffmpeg
@pytest.mark.parametrize("bought, read", [("sonnet", "sonnet"), ("default", "sonnet")])
def test_the_set_can_be_changed_while_a_batch_is_on_the_way(
        tmp_path, synthetic_video, monkeypatch, api, bought, read):  # noqa: F811
    _, store = _indexed(tmp_path, synthetic_video)
    _add_set(tmp_path / "data", "sonnet", "cat leap", "m", only=(0.0,))
    api.ended = False

    def meanwhile(_):
        if not api.ended:
            result = _mm(tmp_path / "data", "caption-use", read)
            assert result.exit_code == 0, result.output
        api.ended = True

    monkeypatch.setattr(batches, "time", types.SimpleNamespace(sleep=meanwhile))
    result = _paid(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch",
                   "--caption-set", bought)
    assert api.ended and "'errors': 0" in result.output, result.output
    assert dict(CaptionCache(tmp_path / "data").sets())[bought] == 2
    assert bool(_fts(store, "vault")) == (bought == read)


@requires_ffmpeg
def test_a_batch_that_waits_for_the_index_asks_again_which_set_search_reads(
        tmp_path, synthetic_video, monkeypatch, api):  # noqa: F811
    _, store = _indexed(tmp_path, synthetic_video)
    other, buy = Lock(tmp_path / "data", "index"), batches.Batches.buy

    def then_locked(*args, **kwargs):
        buy(*args, **kwargs)
        assert other.take()

    def changes(_):
        CaptionCache(tmp_path / "data", "sonnet").let_search_read()
        other.release()

    monkeypatch.setattr(batches.Batches, "buy", then_locked)
    monkeypatch.setattr(indexer, "time", types.SimpleNamespace(
        time=time.time, monotonic=time.monotonic, sleep=changes))
    result = _paid(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert "they go into search once the other mm command" in result.output
    assert "search reads 'sonnet'" in result.output and not _fts(store, "vault")


@requires_ffmpeg
def test_a_batch_that_ends_while_search_changes_to_its_set_goes_into_search(
        tmp_path, synthetic_video, monkeypatch, api):  # noqa: F811
    _, store = _indexed(tmp_path, synthetic_video)
    other, buy = Lock(tmp_path / "data", "index"), batches.Batches.buy

    def while_it_changes(*args, **kwargs):
        assert other.take()
        CaptionCache(tmp_path / "data", "sonnet").announce()
        buy(*args, **kwargs)

    def finished(_):
        CaptionCache(tmp_path / "data", "sonnet").let_search_read()
        other.release()

    monkeypatch.setattr(batches.Batches, "buy", while_it_changes)
    monkeypatch.setattr(indexer, "time", types.SimpleNamespace(
        time=time.time, monotonic=time.monotonic, sleep=finished))
    result = _paid(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch",
                   "--caption-set", "sonnet")
    assert result.exit_code == 0, result.output
    assert _fts(store, "vault")


@requires_ffmpeg
def test_a_set_with_captions_on_the_way_is_not_deleted(tmp_path, synthetic_video, monkeypatch,
                                                       api):  # noqa: F811
    _indexed(tmp_path, synthetic_video)
    _add_set(tmp_path / "data", "sonnet", "cat leap", "m", only=(0.0,))
    _stopped(monkeypatch)
    api.ended = False
    _paid(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch",
          "--caption-set", "sonnet")
    result = _mm(tmp_path / "data", "caption-drop", "--caption-set", "sonnet", "--yes")
    assert result.exit_code == 1 and "1 captions of set 'sonnet' are on the way" in result.output
    assert dict(CaptionCache(tmp_path / "data").sets()) == {"sonnet": 1}
