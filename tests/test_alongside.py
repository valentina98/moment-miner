"""`mm process`: both commands' work from one reading of each video."""
import contextlib
import subprocess
import time
import types
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from moment_miner import alongside, batches, calibrate, frames, indexer
from moment_miner.captions import CaptionCache, MockCaptionBackend, still_times
from moment_miner.cli import main
from moment_miner.embeddings.mock import MockBackend
from moment_miner.manifest import Manifest
from moment_miner.store import SegmentStore

from .conftest import requires_ffmpeg
from .test_batches import _left_on_the_way, _succeeded, api  # noqa: F401
from .test_captions import (BAD_IMAGE, CAPTION, REFUSAL, SPEND_LIMIT, FailsAt, Recording, Refuses,
                            _api, _bought, _error, _fts, _mm)
from .test_windows_and_stills import _changes_after_14_s

pytestmark = requires_ffmpeg
BOTH = "process"


@pytest.fixture
def archive(tmp_path):
    """Two videos in subfolders: five segments and two, the last of each off
    the grid that one pass over the video takes the others from."""
    for name, seconds in (("a/b/long.mp4", 23.4), ("c/short.mp4", 10.4)):
        path = tmp_path / "archive" / name
        path.parent.mkdir(parents=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                        f"testsrc2=duration={seconds}:size=800x450:rate=15",
                        "-c:v", "libx264", "-preset", "ultrafast", "-g", "30", str(path)],
                       check=True, capture_output=True)
    return tmp_path / "archive"


def _both(monkeypatch, tmp_path, folder, *args, **kwargs):
    # Measured already, so that no run indexes a sample first.
    if not (tmp_path / "data" / "calibration.json").exists():
        calibrate._store(tmp_path / "data", "mock", calibrate._speed(100, 100.0))
    return _mm(monkeypatch, tmp_path, BOTH, folder, "--no-asr", *args, **kwargs)


def _rows(data_dir):
    return {r["id"]: r for r in SegmentStore(data_dir, "mock").table.to_arrow().to_pylist()}


def _captions(tmp_path):
    return CaptionCache(tmp_path / "data").rows()


def _with(monkeypatch, backend):
    monkeypatch.setattr("moment_miner.captions.get_caption_backend", lambda *a, **k: backend)
    return backend


# --- the command ----------------------------------------------------------

def test_the_index_and_the_captions_are_those_of_the_two_commands(archive, tmp_path, monkeypatch):
    calibrate._store(tmp_path / "two" / "data", "mock", calibrate._speed(100, 100.0))
    for command, *args in (("index", "--no-asr"), ("caption", "--model", "mock")):
        result = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "two" / "data"), command,
                                           str(archive), "--backend", "mock", *args])
        assert result.exit_code == 0, result.output
    # Each caption comes from the pass itself, and none by a seek afterwards.
    monkeypatch.setattr(indexer, "extract_stills", lambda *a: pytest.fail("read a second time"))
    result = _both(monkeypatch, tmp_path, archive, "--model", "mock")
    assert result.exit_code == 0, result.output
    two, one = _rows(tmp_path / "two" / "data"), _rows(tmp_path / "data")
    assert len(two) == 7 and one == two
    assert _captions(tmp_path) == CaptionCache(tmp_path / "two" / "data").rows()
    assert len(_fts(SegmentStore(tmp_path / "data", "mock"), "mock")) == 7
    assert "captions: 7 bought while the videos were indexed" in result.output
    # No picture is left behind.
    assert (sorted(p.name for p in (tmp_path / "data").iterdir())
            == sorted(p.name for p in (tmp_path / "two" / "data").iterdir()))


def test_a_model_gets_the_picture_size_it_asks_for_and_the_captions_theirs(
        archive, tmp_path, monkeypatch):
    class Larger(MockBackend):
        frame_size = 640, 360

        def embed_segment(self, frames):
            shapes.append(frames.shape)
            return super().embed_segment(frames)

    class Sees(MockCaptionBackend):
        def caption(self, stills, span):
            asked.append(np.shape(stills))
            return super().caption(stills, span)

    shapes, asked = [], []
    monkeypatch.setattr("moment_miner.embeddings.backend_class", lambda name: Larger)
    _with(monkeypatch, Sees())
    assert _both(monkeypatch, tmp_path, archive).exit_code == 0
    assert shapes == [(8, 360, 640, 3)] * 7 and asked == [(8, 360, 640, 3)] * 7
    # The next run knows the size, so nothing is read again.
    assert _both(monkeypatch, tmp_path, archive).exit_code == 0
    assert len(shapes) == 7


def test_the_pictures_a_caption_is_asked_with_are_those_of_a_seek(archive, tmp_path, monkeypatch):
    asked = []

    class Sees(MockCaptionBackend):
        def caption(self, stills, span):
            asked.append((stills, span))
            return super().caption(stills, span)

    _with(monkeypatch, Sees())
    turned = archive / "c" / "short.mp4"
    Manifest(tmp_path / "data" / "manifest.db").scan(archive)
    Manifest(tmp_path / "data" / "manifest.db").set_rotation(str(turned), 90)
    assert _both(monkeypatch, tmp_path, archive).exit_code == 0
    want = [frames.extract_stills(str(path), still_times(*span), 640, by)
            for path, by, seconds in ((archive / "a/b/long.mp4", None, 23.4), (turned, 90, 10.4))
            for span in indexer.windows(seconds)]
    assert [np.shape(s) for s, _ in asked] == [(8, 360, 640, 3)] * 5 + [(8, 640, 360, 3)] * 2
    assert all(np.array_equal(got, w) for (got, _), w in zip(asked, want, strict=True))


def test_one_question_names_the_time_and_the_cost_of_all_there_is_to_do(
        archive, tmp_path, monkeypatch):
    index = ["--data-dir", str(tmp_path / "data"), "index", str(archive / "c"), "--backend", "mock"]
    calibrate._store(tmp_path / "data", "mock", calibrate._speed(100, 100.0))
    assert CliRunner().invoke(main, [*index, "--no-asr"]).exit_code == 0
    with _api(monkeypatch, _bought(CAPTION)) as seen:
        no = _both(monkeypatch, tmp_path, archive, answer="n\n")
        assert no.exit_code == 1 and seen == [] and len(_rows(tmp_path / "data")) == 2
        yes = _both(monkeypatch, tmp_path, archive, answer="y\n")
    assert yes.exit_code == 0, yes.output
    for out in (no.output, yes.output):
        assert out.count("[y/N]") == 1 and "Go on, and spend up to $1? [y/N]" in out
        assert "estimate: 1 video(s), 0.4 min of video, 5 segments, ~0.1 min" in out
        assert "estimate: 7 captions by claude-haiku-5-5 from 56 stills" in out
    # The two of the video indexed earlier come at the end of the same run.
    assert len(seen) == 7 and len(_captions(tmp_path)) == 7
    assert "captions: 5 bought while the videos were indexed" in yes.output
    assert "'captioned': 2" in yes.output

    priced = _both(monkeypatch, tmp_path, archive, "--caption-set", "other", "--reindex",
                   answer="n\n")
    assert "7 captions by claude-haiku-5-5 from 56 stills for set 'other'" in priced.output
    assert "under $0.01, bought while the videos are read, by what earlier runs" in priced.output


def test_what_else_there_is_to_do_is_part_of_the_one_question(archive, tmp_path, monkeypatch):
    calibrate._store(tmp_path / "data", "mock", calibrate._speed(100, 100.0))
    base = ["--data-dir", str(tmp_path / "data"), BOTH, str(archive), "--backend", "mock",
            "--model", "mock"]
    assert CliRunner().invoke(main, [*base, "--no-asr"]).exit_code == 0
    before = _rows(tmp_path / "data")
    again = [*base, "--no-asr", "--stride", "2", "--caption-set", "other"]
    result = CliRunner().invoke(main, again, input="n\n")
    assert result.exit_code == 1 and result.output.count("[y/N]") == 1
    assert "2 video(s) need indexing again" in result.output and "Go on? [y/N]" in result.output
    assert _rows(tmp_path / "data") == before
    unattended = CliRunner().invoke(main, again)
    assert "no answer, so nothing was indexed; --yes" in unattended.output
    assert CliRunner().invoke(main, again, input="y\n").exit_code == 0
    assert len(_rows(tmp_path / "data")) > len(before)


def test_captions_of_another_window_are_not_replaced(archive, tmp_path, monkeypatch):
    assert _both(monkeypatch, tmp_path, archive, "--model", "mock").exit_code == 0
    before = _rows(tmp_path / "data")
    result = _both(monkeypatch, tmp_path, archive, "--model", "mock", "--window", "16")
    assert result.exit_code == 1 and "holds captions of another --window" in result.output
    assert _rows(tmp_path / "data") == before


def test_a_no_leaves_the_index_as_it_is_also_with_reindex(archive, tmp_path):
    calibrate._store(tmp_path / "data", "mock", calibrate._speed(100, 100.0))
    args = ["--data-dir", str(tmp_path / "data"), BOTH, str(archive), "--backend", "mock",
            "--no-asr", "--model", "mock"]
    assert CliRunner().invoke(main, args).exit_code == 0
    settings = {"win": 8.0, "stride": 4.0, "frames_per_window": 8, "frame_w": 456, "frame_h": 256,
                "backend": "mock"}
    again = ["--reindex", "--caption-set", "other", "--paid-budget-usd", "1"]
    result = CliRunner().invoke(main, [*args[:-2], *again], input="n\n",
                                env={"ANTHROPIC_API_KEY": "sk-test"})
    assert result.exit_code == 1 and "Go on, and spend up to $1? [y/N]" in result.output
    assert Manifest(tmp_path / "data" / "manifest.db").pending(settings) == []


def test_after_a_yes_to_no_captions_none_are_bought(archive, tmp_path, monkeypatch):
    writable, asked = CaptionCache.check_writable, []

    def locked_at_first(self):
        asked.append(1)
        if len(asked) == 1:
            raise RuntimeError("cannot write captions to captions.db: database is locked")
        writable(self)

    monkeypatch.setattr(CaptionCache, "check_writable", locked_at_first)
    with _api(monkeypatch, _bought(CAPTION)) as seen:
        result = _both(monkeypatch, tmp_path, archive)
    assert result.exit_code == 1 and not seen, result.output
    assert "no captions were bought: cannot write captions to captions.db" in result.output
    assert "7 segment(s) have no caption" in result.output and len(_rows(tmp_path / "data")) == 7


def test_segments_after_the_last_picture_are_captioned_from_it(tmp_path, monkeypatch):
    """One frame every ten seconds: the last segments have frames, repeated from
    before, but no picture of their own time."""
    folder = tmp_path / "slides"
    folder.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=duration=41:size=320x180:rate=1/10", "-c:v", "libx264",
                    str(folder / "a.mp4")], check=True, capture_output=True)
    with _api(monkeypatch, _bought(CAPTION)) as seen:
        result = _both(monkeypatch, tmp_path, folder)
        rows = _rows(tmp_path / "data")
        assert result.exit_code == 0, result.output
        assert len(seen) == len(_captions(tmp_path)) == len(rows)
        for command in (BOTH, "caption"):
            again = _mm(monkeypatch, tmp_path, command, folder, answer="n\n")
            assert again.exit_code == 0 and "Spend up to" not in again.output, again.output
        assert len(seen) == len(rows)


@pytest.mark.parametrize("batch", [(), ("--batch",)])
def test_a_video_that_is_turned_midway_gets_a_caption_for_every_segment(
        tmp_path, monkeypatch, api, batch):  # noqa: F811
    from moment_miner.captions import ClaudeCaptionBackend

    folder = tmp_path / "phone"
    folder.mkdir()
    Path(_changes_after_14_s(tmp_path, ["-s", "360x640"])).replace(folder / "a.mkv")
    asked = {}
    for asks in ("caption", "batch_request"):
        def seen(self, stills, span, real=getattr(ClaudeCaptionBackend, asks)):
            asked[len(asked)] = [still.shape[:2] for still in stills]
            return real(self, stills, span)
        monkeypatch.setattr(ClaudeCaptionBackend, asks, seen)
    with contextlib.nullcontext() if batch else _api(monkeypatch, _bought(CAPTION)):
        result = _both(monkeypatch, tmp_path, folder, *batch)
    assert result.exit_code == 0, result.output
    assert len(_captions(tmp_path)) == len(_rows(tmp_path / "data")) == len(asked)
    lies, stands = (360, 640), (640, 360)
    assert [lies] * 6 + [stands] * 2 in asked.values() and [stands] * 8 in asked.values()


def test_without_a_budget_the_captions_are_skipped_and_the_videos_indexed(
        archive, tmp_path, monkeypatch):
    from .test_profiles import _own

    calibrate._store(tmp_path / "data", "mock", calibrate._speed(100, 100.0))
    _own(tmp_path / "data", "free", "index:\n  asr: false\ncaption:\n  caption-prompt: parkour\n")
    _own(tmp_path / "data", "paid", "index:\n  asr: false\ncaption:\n  paid-budget-usd: 1\n")
    args = ["--data-dir", str(tmp_path / "data"), BOTH, str(archive), "--backend", "mock"]
    with _api(monkeypatch, _bought(CAPTION)) as seen:
        result = CliRunner().invoke(main, [*args, "--profile", "free"])
        assert result.exit_code == 0 and "captions: skipped, no budget set" in result.output
        assert len(_rows(tmp_path / "data")) == 7 and not seen and "[y/N]" not in result.output
        # `mm index` asks before it indexes again, and so does this.
        again = CliRunner().invoke(main, [*args, "--profile", "free", "--stride", "2"], input="n\n")
        assert "[y/N]" in again.output and len(_rows(tmp_path / "data")) == 7
        paid = CliRunner().invoke(main, [*args, "--profile", "paid"], input="y\n",
                                  env={"ANTHROPIC_API_KEY": "sk-test"})
        assert paid.exit_code == 0 and "Spend up to $1? [y/N]" in paid.output, paid.output
        assert len(seen) == len(_captions(tmp_path)) == 7


def test_a_video_longer_than_the_limit_gets_no_captions_in_this_run(
        archive, tmp_path, monkeypatch):
    calibrate._store(tmp_path / "data", "mock", calibrate._speed(100, 100.0))
    index = ["--data-dir", str(tmp_path / "data"), "index", str(archive / "a"), "--backend", "mock"]
    assert CliRunner().invoke(main, [*index, "--no-asr"]).exit_code == 0
    with _api(monkeypatch, _bought(CAPTION)) as seen:
        short = _both(monkeypatch, tmp_path, archive, "--max-duration", "20", answer="y\n")
        assert short.exit_code == 0, short.output
        assert "estimate: 2 captions by claude-haiku-5-5" in short.output and len(seen) == 2
        # One that lacks a caption does not bring in those of the long video.
        CaptionCache(tmp_path / "data").forget(_captions(tmp_path)[:1])
        again = _both(monkeypatch, tmp_path, archive, "--max-duration", "20", answer="y\n")
        assert again.exit_code == 0 and len(seen) == 3, again.output
        rest = _both(monkeypatch, tmp_path, archive, answer="y\n")
    assert rest.exit_code == 0 and len(seen) == len(_captions(tmp_path)) + 1 == 8


def test_no_caption_is_bought_for_a_file_that_changed_since_the_scan(
        archive, tmp_path, monkeypatch):
    seen, changes = _with(monkeypatch, Recording()), archive / "c" / "short.mp4"
    start = alongside.CaptionsAlongside.start

    def copied_again(self, *args):
        changes.write_bytes((archive / "a/b/long.mp4").read_bytes() + b"more")
        start(self, *args)

    monkeypatch.setattr(alongside.CaptionsAlongside, "start", copied_again)
    result = _both(monkeypatch, tmp_path, archive)
    assert result.exit_code == 1 and "the file changed while it was read" in result.output
    assert len(seen.shapes) == len(_captions(tmp_path)) == 5


# --- captions fail on their own -------------------------------------------

def test_without_a_key_the_videos_are_indexed_and_the_captions_bought_later(
        archive, tmp_path, monkeypatch):
    calibrate._store(tmp_path / "data", "mock", calibrate._speed(100, 100.0))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    args = ["--data-dir", str(tmp_path / "data"), BOTH, str(archive), "--backend", "mock",
            "--no-asr", "--paid-budget-usd", "1"]
    result = CliRunner().invoke(main, args, input="n\n")
    assert "Index the videos without captions? [y/N]" in result.output
    assert result.exit_code == 1 and not SegmentStore(tmp_path / "data", "mock").count()
    result = CliRunner().invoke(main, [*args, "--yes"])
    assert result.exit_code == 1 and "no ANTHROPIC_API_KEY" in result.output
    assert "7 segment(s) have no caption" in result.output and len(_rows(tmp_path / "data")) == 7
    with _api(monkeypatch, _bought(CAPTION)) as seen:
        assert _mm(monkeypatch, tmp_path, "caption", archive).exit_code == 0
    assert len(seen) == 7


@pytest.mark.parametrize("trouble, says", [
    (_error(401, "authentication_error", "invalid x-api-key"), "refused ANTHROPIC_API_KEY"),
    (SPEND_LIMIT, "a spend limit ran out")])
def test_a_refusal_in_the_middle_costs_only_the_captions_after_it(
        archive, tmp_path, monkeypatch, trouble, says):
    with _api(monkeypatch, _bought(CAPTION), _bought(CAPTION), trouble) as seen:
        result = _both(monkeypatch, tmp_path, archive)
    # The one refused, and one more at the end of the run.
    assert len(seen) == 4, result.output
    assert result.exit_code == 1 and says in result.output
    assert "'indexed': 2, 'errors': 0" in result.output
    assert "5 segment(s) have no caption" in result.output
    # What was bought is in the index already.
    assert len(_fts(SegmentStore(tmp_path / "data", "mock"), "vault")) == 2
    with _api(monkeypatch, _bought(CAPTION)) as seen:
        assert _both(monkeypatch, tmp_path, archive).exit_code == 0
    assert len(seen) == 5 and len(_captions(tmp_path)) == 7


@pytest.mark.parametrize("failure, exit_code, requests, lights", [
    (BAD_IMAGE, 0, 9, {"sunny"}),  # The end of the run asks once more.
    (_bought(REFUSAL), 0, 8, {"unclear", "sunny"}),
    (SPEND_LIMIT, 1, 3, {"unclear"}),  # So does it here, in vain.
])
def test_a_first_answer_is_kept_when_the_second_request_fails(
        archive, tmp_path, monkeypatch, failure, exit_code, requests, lights):
    with _api(monkeypatch, _bought("wall flip"), failure,
              *[_bought(CAPTION)] * (not exit_code)) as seen:
        result = _both(monkeypatch, tmp_path, archive)
    assert result.exit_code == exit_code and len(seen) == requests, result.output
    assert "stored with a part missing" in result.output and len(_rows(tmp_path / "data")) == 7
    assert {r["light"] for r in _captions(tmp_path)} == lights


def test_the_budget_ends_the_captions_and_not_the_indexing(archive, tmp_path, monkeypatch):
    # $0.50 each, and the budget is $1.
    with _api(monkeypatch, _bought(CAPTION, 1_000_000)) as seen:
        result = _both(monkeypatch, tmp_path, archive)
    assert len(seen) == 2 and "spent: $1.0000" in result.output
    assert result.exit_code == 1 and "--paid-budget-usd 1 is reached" in result.output
    assert len(_rows(tmp_path / "data")) == 7 and len(_captions(tmp_path)) == 2


def test_without_a_connection_the_indexing_goes_on(archive, tmp_path, monkeypatch):
    monkeypatch.setattr(alongside, "STOP_AFTER", 3)
    down = _with(monkeypatch, FailsAt(*range(1, 100)))
    result = _both(monkeypatch, tmp_path, archive)
    assert result.exit_code == 1 and "3 requests failed in a row" in result.output
    assert len(_rows(tmp_path / "data")) == 7 and _captions(tmp_path) == []
    assert "7 segment(s) have no caption" in result.output
    assert down.spent_usd == 0


def test_a_connection_that_comes_back_leaves_nothing_to_do(archive, tmp_path, monkeypatch):
    monkeypatch.setattr(alongside, "STOP_AFTER", 3)
    _with(monkeypatch, FailsAt(2, 3, 4))
    result = _both(monkeypatch, tmp_path, archive)
    assert result.exit_code == 0, result.output
    assert "captions: 1 bought while" in result.output and "'captioned': 6" in result.output
    assert len(_captions(tmp_path)) == 7


@pytest.mark.parametrize("writes", [["scan"], ["mark_done", "mark_error"]])
def test_a_full_disk_ends_the_run_with_what_to_do(archive, tmp_path, monkeypatch, writes):
    import sqlite3

    def full(*a, **kw):
        raise sqlite3.OperationalError("database or disk is full")

    _with(monkeypatch, Recording())
    with monkeypatch.context() as m:
        for write in writes:
            m.setattr(Manifest, write, full)
        result = _both(monkeypatch, tmp_path, archive)
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit)
    assert "the index cannot be written: database or disk is full" in result.output
    assert _both(monkeypatch, tmp_path, archive).exit_code == 0


@pytest.mark.parametrize("command, error, said", [
    ("index", "OperationalError", "the index cannot be written: no luck. What it holds is kept"),
    ("index", "DatabaseError", "manifest.db or captions.db in the data folder cannot be read: no luck"),
    ("calibrate", "OperationalError", "the speed could not be measured: no luck")])
def test_an_index_that_fails_ends_in_one_error(archive, tmp_path, monkeypatch, command, error, said):
    import sqlite3

    def fails(*a, **kw):
        raise getattr(sqlite3, error)("no luck")

    for write in ("mark_done", "mark_error"):
        monkeypatch.setattr(Manifest, write, fails)
    place = archive if command == "index" else next(archive.rglob("*.mp4"))
    result = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), command, str(place),
                                       "--backend", "mock", *["--no-asr"][:command == "index"]])
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit)
    assert "Error: " in result.output and said in result.output, result.output


def test_a_disk_that_is_full_for_the_segments_ends_in_the_same_message(archive, tmp_path, monkeypatch):
    def full(*a, **kw):
        raise RuntimeError("lance error: LanceError(IO): No space left on device (os error 28), a.rs:1")

    index = ["--data-dir", str(tmp_path / "data"), "index", str(archive), "--backend", "mock", "--no-asr"]
    with monkeypatch.context() as m:
        m.setattr(SegmentStore, "rebuild_fts", full)
        result = CliRunner().invoke(main, [*index, "--reindex"])
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit), result.output
    assert "the index cannot be written: the disk is full. What it holds is kept" in result.output
    assert "the same command without --reindex goes on from there" in result.output
    assert CliRunner().invoke(main, index).exit_code == 0
    assert SegmentStore(tmp_path / "data", "mock").table.list_indices()


def test_captions_that_cannot_be_stored_are_not_bought_again(archive, tmp_path, monkeypatch):
    import sqlite3

    seen = _with(monkeypatch, Recording())

    def full(*a, **k):
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(CaptionCache, "put", full)
    result = _both(monkeypatch, tmp_path, archive)
    assert result.exit_code == 1 and "disk is full" in result.output
    assert len(seen.shapes) == 1 and len(_rows(tmp_path / "data")) == 7


def test_a_run_that_is_stopped_keeps_what_it_asked_for_and_goes_on_there(
        archive, tmp_path, monkeypatch):
    slow = _with(monkeypatch, Recording())
    ask = slow.caption

    def answers_late(stills, span):
        time.sleep(0.5)
        return ask(stills, span)

    slow.caption = answers_late
    from moment_miner.embeddings.mock import MockBackend

    embed, calls = MockBackend.embed_segment, []

    def interrupted(self, pictures):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return embed(self, pictures)

    monkeypatch.setattr(MockBackend, "embed_segment", interrupted)
    result = _both(monkeypatch, tmp_path, archive)
    assert result.exit_code == 1 and "done:" not in result.output
    # The third was on its way when the run was stopped.
    assert len(slow.shapes) == 3 and len(_captions(tmp_path)) == 3
    result = _both(monkeypatch, tmp_path, archive)
    assert result.exit_code == 0, result.output
    assert len(slow.shapes) == 7 and len(_captions(tmp_path)) == 7
    # And a run with nothing left to do buys nothing.
    _with(monkeypatch, Refuses())
    result = _both(monkeypatch, tmp_path, archive)
    assert result.exit_code == 0 and "estimate" not in result.output


def test_no_captions_are_bought_for_a_drive_that_is_away(archive, tmp_path, monkeypatch):
    result = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "index", str(archive),
                                       "--backend", "mock", "--no-asr", "--no-estimate"])
    assert result.exit_code == 0, result.output
    (archive / "c").rename(tmp_path / "away")
    seen = _with(monkeypatch, Recording())
    result = _both(monkeypatch, tmp_path, archive)
    assert result.exit_code == 0 and f"kept: 1 video(s) in {archive / 'c'}" in result.output, result.output
    assert len(seen.shapes) == 5
    result = _mm(monkeypatch, tmp_path, "caption", archive)
    assert result.exit_code == 0 and "1 video(s) are not there, so no captions" in result.output
    (tmp_path / "away").rename(archive / "c")
    assert _both(monkeypatch, tmp_path, archive).exit_code == 0 and len(seen.shapes) == 7


def test_a_drive_that_goes_away_during_the_run_is_said_to_lack_captions(
        archive, tmp_path, monkeypatch):
    earlier = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "index",
                                        str(archive / "c"), "--backend", "mock", "--no-asr",
                                        "--no-estimate"])
    assert earlier.exit_code == 0, earlier.output

    class Unplugs(Recording):
        def caption(self, stills, span):
            if (archive / "c").exists():
                (archive / "c").rename(tmp_path / "away")
            return super().caption(stills, span)

    seen = _with(monkeypatch, Unplugs())
    result = _both(monkeypatch, tmp_path, archive)
    assert result.exit_code == 1 and "2 segment(s) have no caption" in result.output, result.output
    assert len(seen.shapes) == 5


def test_identical_videos_are_captioned_once(archive, tmp_path, monkeypatch):
    (archive / "copy.mp4").write_bytes((archive / "c" / "short.mp4").read_bytes())
    seen = _with(monkeypatch, Recording())
    assert _both(monkeypatch, tmp_path, archive).exit_code == 0
    assert len(seen.shapes) == 7


def test_waiting_for_captions_does_not_make_the_index_look_slow(archive, tmp_path, monkeypatch):
    slow = _with(monkeypatch, Recording())
    ask = slow.caption
    slow.caption = lambda stills, span: (time.sleep(1.5), ask(stills, span))[1]
    calibrate._store(tmp_path / "data", "mock", calibrate._speed(1, 0.1))
    started = time.monotonic()
    assert _both(monkeypatch, tmp_path, archive).exit_code == 0
    took = time.monotonic() - started
    measured = calibrate.load_speed(tmp_path / "data", "mock")
    assert measured["segments"] == 8 and measured["seconds"] < took - 6


def test_the_time_of_the_indexing_is_not_taken_for_that_of_the_captions(
        archive, tmp_path, monkeypatch):
    from moment_miner import cli

    index = ["--data-dir", str(tmp_path / "data"), "index", str(archive), "--backend", "mock"]
    calibrate._store(tmp_path / "data", "mock", calibrate._speed(100, 100.0))
    assert CliRunner().invoke(main, [*index, "--no-asr"]).exit_code == 0
    # As when speech is added to videos indexed earlier, for a thousand seconds.
    later = [0]
    monkeypatch.setattr(time, "time", lambda real=time.time: real() + sum(later))
    monkeypatch.setattr(cli, "_index", lambda *a, real=cli._index, **k: (
        real(*a, **k), later.append(1000))[0])
    added = []
    monkeypatch.setattr(calibrate, "add_paid", lambda *a, **run: added.append(run))
    with _api(monkeypatch, _bought(CAPTION)):
        assert _both(monkeypatch, tmp_path, archive).exit_code == 0
    [run] = added
    assert run["timed_stills"] == 56 and run["seconds"] < 500


# --- in batches -----------------------------------------------------------

def test_batches_are_sent_during_the_run_and_fetched_at_its_end(
        archive, tmp_path, monkeypatch, api):  # noqa: F811
    monkeypatch.setattr(batches, "MAX_BATCH_BYTES", 0)  # each caption in a batch of its own
    indexed = []
    forget = Manifest.mark_done
    monkeypatch.setattr(Manifest, "mark_done", lambda self, path, *a, **k: (
        indexed.append((path, len(api.sent))), forget(self, path, *a, **k))[1])
    result = _both(monkeypatch, tmp_path, archive, "--batch")
    assert result.exit_code == 0, result.output
    # When a video is done, all but its last caption have been sent.
    assert [n for _, n in indexed] == [4, 6] and len(api.sent) == 7
    assert "'captioned': 7" in result.output and len(_captions(tmp_path)) == 7
    assert "sent by an earlier run" not in result.output
    assert len(_fts(SegmentStore(tmp_path / "data", "mock"), "vault")) == 7
    assert result.output.count("[y/N]") == 0


def test_the_next_run_fetches_the_batches_of_one_that_was_stopped(
        archive, tmp_path, monkeypatch, api):  # noqa: F811
    monkeypatch.setattr(batches, "time", types.SimpleNamespace(
        sleep=lambda _: (_ for _ in ()).throw(KeyboardInterrupt)))
    api.ended = False
    assert _both(monkeypatch, tmp_path, archive, "--batch").exit_code == 1
    assert len(api.sent) == 7 and _captions(tmp_path) == []
    assert len(_rows(tmp_path / "data")) == 7
    api.ended = True
    result = _both(monkeypatch, tmp_path, archive, "--batch")
    assert result.exit_code == 0, result.output
    assert "7 captions sent by an earlier run are on the way" in result.output
    assert len(api.sent) == 7 and len(_captions(tmp_path)) == 7


def test_batches_on_their_way_do_not_stop_the_indexing(
        archive, tmp_path, monkeypatch, api):  # noqa: F811
    monkeypatch.setattr(batches, "time", types.SimpleNamespace(
        sleep=lambda _: (_ for _ in ()).throw(KeyboardInterrupt)))
    api.ended = False
    assert _both(monkeypatch, tmp_path, archive / "a", "--batch").exit_code == 1
    result = _both(monkeypatch, tmp_path, archive)
    assert result.exit_code == 1 and len(_rows(tmp_path / "data")) == 7
    assert "5 captions of set 'default' are on the way" in result.output
    assert "2 segment(s) have no caption: the same command with --batch buys" in result.output
    assert len(api.sent) == 5


def test_a_caption_refused_while_the_videos_are_read_is_asked_for_once_more(
        archive, tmp_path, monkeypatch, api):  # noqa: F811
    from moment_miner.captions import ClaudeCaptionBackend

    monkeypatch.setattr(ClaudeCaptionBackend, "batch_request", (
        lambda self, stills, span, real=ClaudeCaptionBackend.batch_request: (
            real(self, stills, span)[0], 0.4)))
    monkeypatch.setattr(batches, "POLL_S", 0)
    api.answer = lambda n: _succeeded("only one part")
    result = _both(monkeypatch, tmp_path, archive, "--batch")
    assert result.exit_code == 0, result.output
    assert len(api.sent) == 14 and len(_captions(tmp_path)) == 7


def test_a_refused_batch_leaves_the_others_to_be_fetched_and_is_sent_again(
        archive, tmp_path, monkeypatch, api):  # noqa: F811
    monkeypatch.setattr(batches, "MAX_BATCH_BYTES", 0)
    api.create_status = [200, 413]
    result = _both(monkeypatch, tmp_path, archive, "--batch")
    assert "no captions from here on: the API refused a batch" in result.output
    assert result.exit_code == 0, result.output
    assert len(api.sent) == 7 and len(_captions(tmp_path)) == 7


def test_with_every_caption_there_a_batch_run_does_not_write_to_the_captions(
        archive, tmp_path, monkeypatch, api):  # noqa: F811
    assert _both(monkeypatch, tmp_path, archive, "--model", "mock").exit_code == 0
    monkeypatch.setattr(batches.Batches, "open", None)
    result = _both(monkeypatch, tmp_path, archive, "--batch", "--reindex")
    assert result.exit_code == 0, result.output


def test_what_a_batch_lacks_is_asked_for_once_more(archive, tmp_path, monkeypatch, api):  # noqa: F811
    api.answer = lambda n: _succeeded("only one part" if n == 2 else CAPTION)
    result = _both(monkeypatch, tmp_path, archive, "--batch")
    assert result.exit_code == 0, result.output
    assert len(api.sent) == 8 and len(_captions(tmp_path)) == 7


def test_the_next_run_asks_once_more_for_what_the_budget_left_incomplete(
        archive, tmp_path, monkeypatch, api):  # noqa: F811
    api.answer = lambda n: _succeeded("wall flip" if n < 2 else CAPTION, 8000)
    _both(monkeypatch, tmp_path, archive / "c", "--batch", "--paid-budget-usd", "0.0045")
    assert len(api.sent) == 2 and len(_captions(tmp_path)) == 2
    result = _both(monkeypatch, tmp_path, archive / "c", "--batch")
    assert result.exit_code == 0, result.output
    assert len(api.sent) == 4 and {c["action"] for c in _captions(tmp_path)} == {"kong vault"}


def test_a_budget_that_is_all_on_its_way_does_not_hold_up_the_indexing(
        archive, tmp_path, monkeypatch, api):  # noqa: F811
    from moment_miner.captions import ClaudeCaptionBackend

    monkeypatch.setattr(ClaudeCaptionBackend, "batch_request", (
        lambda self, stills, span, real=ClaudeCaptionBackend.batch_request: (
            real(self, stills, span)[0], 0.4)))
    monkeypatch.setattr(ClaudeCaptionBackend, "batch_ended", lambda self, batch: (
        SegmentStore(tmp_path / "data", "mock").count() == 7))
    result = _both(monkeypatch, tmp_path, archive, "--batch")
    assert result.exit_code == 0, result.output
    # Two at a time may cost $0.80 of $1.
    assert [len(b) for b in api.batches.values()] == [2, 2, 2, 1]
    assert len(_captions(tmp_path)) == 7


def test_the_indexing_does_not_ask_about_the_batches_at_every_segment(
        archive, tmp_path, monkeypatch, api):  # noqa: F811
    from moment_miner.captions import ClaudeCaptionBackend

    monkeypatch.setattr(batches, "POLL_S", 1000)
    monkeypatch.setattr(batches, "time", types.SimpleNamespace(
        sleep=lambda _: None, monotonic=time.monotonic))
    monkeypatch.setattr(ClaudeCaptionBackend, "batch_request", (
        lambda self, stills, span, real=ClaudeCaptionBackend.batch_request: (
            real(self, stills, span)[0], 0.9)))
    asked = []

    def ended(self, batch):
        indexed = SegmentStore(tmp_path / "data", "mock").count() == 7
        asked.append(indexed)
        return indexed

    monkeypatch.setattr(ClaudeCaptionBackend, "batch_ended", ended)
    result = _both(monkeypatch, tmp_path, archive, "--batch")
    assert result.exit_code == 0, result.output
    assert asked.count(False) == 1 and len(_captions(tmp_path)) == 7


def test_after_a_batch_that_may_have_been_sent_no_more_are_bought(
        archive, tmp_path, monkeypatch, api):  # noqa: F811
    monkeypatch.setattr(batches, "MAX_BATCH_BYTES", 0)
    api.create_status = [200, None]
    result = _both(monkeypatch, tmp_path, archive, "--batch")
    assert result.exit_code == 1 and "It may have been made all the same" in result.output
    assert len(api.sent) == 1 and len(_rows(tmp_path / "data")) == 7
    assert "1 caption(s) are on the way: the same command with --batch" in result.output
    assert "5 segment(s) have no caption" in result.output


def test_second_answers_on_the_way_are_named_fetched_and_asked_for_no_third_time(
        archive, tmp_path, monkeypatch, api):  # noqa: F811
    from moment_miner.captions import ClaudeCaptionBackend

    # Two captions fit into the budget at a time, so a third one makes the run fetch.
    monkeypatch.setattr(ClaudeCaptionBackend, "batch_request", (
        lambda self, stills, span, real=ClaudeCaptionBackend.batch_request: (
            real(self, stills, span)[0], 0.4)))

    def answer(n):
        api.ended = n < 2
        return _succeeded("only one part" if n < 4 else CAPTION)

    api.answer = answer
    short = archive / "c"
    assert CliRunner().invoke(main, [
        "--data-dir", str(tmp_path / "data"), "index", str(short), "--backend", "mock", "--no-asr",
        "--no-estimate"]).exit_code == 0
    _left_on_the_way(monkeypatch, tmp_path, short)
    assert len(api.sent) == 4 and len(_captions(tmp_path)) == 2
    plain = _both(monkeypatch, tmp_path, short)
    assert plain.exit_code == 1, plain.output
    assert "2 caption(s) are on the way: the same command with --batch" in plain.output
    assert "have no caption" not in plain.output
    api.ended, api.answer = True, lambda n: _succeeded(CAPTION)
    result = _both(monkeypatch, tmp_path, archive, "--batch")
    assert result.exit_code == 0, result.output
    assert len(api.sent) == 4 + 5 and len(_captions(tmp_path)) == 7


def test_incomplete_captions_are_kept_when_no_more_are_bought(
        archive, tmp_path, monkeypatch, api):  # noqa: F811
    from moment_miner.captions import ClaudeCaptionBackend

    # Two at a time may cost $0.80 of $1, so the first two come while the videos are read.
    monkeypatch.setattr(ClaudeCaptionBackend, "batch_request", (
        lambda self, stills, span, real=ClaudeCaptionBackend.batch_request: (
            real(self, stills, span)[0], 0.4)))
    monkeypatch.setattr(batches, "POLL_S", 0)
    api.answer = lambda n: _succeeded("only one part")
    api.create_status = [200, None]
    result = _both(monkeypatch, tmp_path, archive, "--batch")
    assert result.exit_code == 1 and "It may have been made all the same" in result.output
    assert len(api.sent) == 2 and len(_captions(tmp_path)) == 2
    assert "3 segment(s) have no caption" in result.output


def test_an_incomplete_caption_of_a_video_that_was_not_indexed_is_kept(
        archive, tmp_path, monkeypatch, api):  # noqa: F811
    from moment_miner.captions import ClaudeCaptionBackend

    monkeypatch.setattr(ClaudeCaptionBackend, "batch_request", (
        lambda self, stills, span, real=ClaudeCaptionBackend.batch_request: (
            real(self, stills, span)[0], 0.4)))
    monkeypatch.setattr(batches, "POLL_S", 0)
    api.answer = lambda n: _succeeded("only one part")
    real = Manifest.mark_done

    def fails(self, path, *args, **kwargs):
        if path.endswith("long.mp4"):
            raise RuntimeError("the index is gone")
        return real(self, path, *args, **kwargs)

    monkeypatch.setattr(Manifest, "mark_done", fails)
    _both(monkeypatch, tmp_path, archive, "--batch")
    assert len(_captions(tmp_path)) == 7


# --- profiles -------------------------------------------------------------

def test_a_profile_for_the_two_commands_holds_for_both_at_once(archive, tmp_path, monkeypatch):
    from .test_profiles import _own

    _own(tmp_path / "data", "mine", "index:\n  asr: false\n  skip: [c/]\n  yes: true\n"
                                    "caption:\n  model: mock\n  stills-per-second: 0.5\n")
    seen = _with(monkeypatch, Recording())
    calibrate._store(tmp_path / "data", "mock", calibrate._speed(100, 100.0))
    result = CliRunner().invoke(main, [
        "--data-dir", str(tmp_path / "data"), BOTH, str(archive), "--backend", "mock",
        "--profile", "mine"])
    assert result.exit_code == 0, result.output
    assert [s[0] for s in seen.shapes] == [4] * 5
    _own(tmp_path / "data", "marked", "caption:\n  only-marked: true\n")
    result = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), BOTH, str(archive),
                                       "--profile", "marked"])
    assert result.exit_code == 2 and "captions every segment" in result.output
    # A yes to indexing again is none to the spending.
    monkeypatch.undo()
    with _api(monkeypatch, _bought(CAPTION)) as asked:
        result = CliRunner().invoke(main, [
            "--data-dir", str(tmp_path / "data"), BOTH, str(archive), "--backend", "mock",
            "--profile", "mine", "--model", "claude-haiku-5-5", "--paid-budget-usd", "1", "--caption-set", "other"],
            env={"ANTHROPIC_API_KEY": "sk-test"})
    assert "Spend up to $1? [y/N]" in result.output and asked == []
