import contextlib
import http.server
import json
import os
import re
import sqlite3
import threading
import time
import types

import click
import pytest
from click.testing import CliRunner

from moment_miner import batches, indexer
from moment_miner.captions import CaptionCache
from moment_miner.cli import main
from moment_miner.guard import Lock
from moment_miner.store import SegmentStore

from .conftest import requires_ffmpeg
from .test_captions import (CAPTION, _add_first_video, _api, _bought, _error, _five_segments,
                            _fts, _indexed, _mm)

class Api:
    """A local stand-in for the batch endpoints. `answer(n)` gives the result of
    the n-th request sent, `ended` says whether batches have ended."""

    def __init__(self):
        self.batches, self.sent, self.deleted = {}, [], []
        self.answer = lambda n: _succeeded(CAPTION)
        self.ended = True
        self.create_status = []
        self.poll_status = 200

    def handle(self, method, path, body):
        name = path.removeprefix("/v1/messages/batches").strip("/")
        if method == "POST":
            status = self.create_status.pop(0) if self.create_status else 200
            if status is None:
                return None
            if status != 200:
                return status, {"type": "error", "error": {"type": "overloaded_error",
                                                           "message": "Overloaded"}}
            batch = f"msgbatch_{len(self.batches) + 1}"
            lines = []
            for request in body["requests"]:
                lines.append({"custom_id": request["custom_id"], "result": self.answer(len(self.sent))})
                self.sent.append(request["params"])
            self.batches[batch] = lines
            return 200, self.state(batch, "in_progress")
        batch = name.removesuffix("/results")
        if batch not in self.batches:
            return 404, {"type": "error", "error": {"type": "not_found_error", "message": "gone"}}
        if method == "DELETE":
            self.deleted.append(batch)
            return 200, {"id": batch, "type": "message_batch_deleted"}
        if name.endswith("/results"):
            return 200, list(reversed(self.batches[batch]))
        return self.poll_status, self.state(batch, "ended" if self.ended else "in_progress")

    def state(self, batch, status):
        return {"id": batch, "type": "message_batch", "processing_status": status,
                "created_at": "2026-12-23T00:00:00Z", "expires_at": "2026-12-24T00:00:00Z",
                "request_counts": {"processing": 0, "succeeded": 0, "errored": 0, "canceled": 0,
                                   "expired": 0},
                "results_url": f"{self.url}/v1/messages/batches/{batch}/results"
                if status == "ended" else None}


def _succeeded(text, output_tokens=1):
    return {"type": "succeeded", "message": _bought(text, output_tokens)[1]}


@pytest.fixture
def api(monkeypatch):
    api = Api()

    class Handler(http.server.BaseHTTPRequestHandler):
        def reply(self):
            length = int(self.headers.get("Content-Length") or 0)
            got = api.handle(self.command, self.path.split("?")[0],
                             json.loads(self.rfile.read(length)) if length else None)
            if got is None:
                self.close_connection = True
                return
            status, body = got
            data = ("\n".join(map(json.dumps, body)) if isinstance(body, list)
                    else json.dumps(body)).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_POST = do_GET = do_DELETE = reply

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    api.url = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setenv("ANTHROPIC_BASE_URL", api.url)
    monkeypatch.setattr(batches, "POLL_S", 0.01)
    yield api
    server.shutdown()


def _stopped(monkeypatch):
    """The next wait for a batch is where the run is interrupted."""
    def interrupt(_):
        raise KeyboardInterrupt
    monkeypatch.setattr(batches, "time", types.SimpleNamespace(sleep=interrupt))


@requires_ffmpeg
def test_captions_bought_in_a_batch_reach_the_cache_and_search_at_half_the_price(
        tmp_path, synthetic_video, monkeypatch, api):
    _, store = _indexed(tmp_path, synthetic_video)
    api.answer = lambda n: _succeeded(CAPTION, 1_000_000 // 10)
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert result.exit_code == 0, result.output
    assert "sent 2 captions as msgbatch_1" in result.output
    # 200,000 output tokens at half of $0.50 a million.
    assert "spent: $0.0500" in result.output
    assert "'captioned': 2, 'reused': 0, 'errors': 0, 'unfilled': 0" in result.output
    assert [len(p["messages"][0]["content"]) for p in api.sent] == [9, 9]
    assert len(_fts(store, "vault")) == 2
    assert api.deleted == ["msgbatch_1"]
    # Nothing is left to buy.
    again = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert "'captioned': 0, 'reused': 2" in again.output and len(api.sent) == 2


@requires_ffmpeg
def test_a_stopped_run_finds_its_batch_again_and_buys_nothing_twice(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    api.ended = False
    stopped = _left_on_the_way(monkeypatch, tmp_path, synthetic_video.parent)
    assert stopped.exit_code == 1
    assert ("2 captions are on the way in 1 batch(es) and will be paid for: --batch without "
            "--force fetches them") in stopped.output
    with contextlib.closing(sqlite3.connect(tmp_path / "data" / "captions.db")) as db, db:
        db.execute("UPDATE batched SET t1 = t1 - 4")
        db.commit()
        other = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
        db.execute("UPDATE batched SET t1 = t1 + 4")
    assert "for segments of another length are on the way" in other.output
    plain = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent)
    assert plain.exit_code == 1
    assert plain.output.endswith("Error: 2 captions of set 'default' are on the way and will be "
                                 "paid for: --batch without --force fetches them.\n")
    api.ended = True
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert result.exit_code == 0, result.output
    assert "2 captions sent by an earlier run are on the way" in result.output
    assert "estimate:" not in result.output
    assert "'captioned': 2" in result.output and len(api.sent) == 2


@requires_ffmpeg
def test_a_batch_is_never_larger_than_the_budget_can_pay_for(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    # One reply of full length costs about $0.0021, so $0.003 holds one caption.
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch",
                 "--paid-budget-usd", "0.003")
    assert result.exit_code == 0, result.output
    assert {b: len(lines) for b, lines in api.batches.items()} == {"msgbatch_1": 1, "msgbatch_2": 1}


@requires_ffmpeg
def test_a_spent_budget_stops_the_batches_and_keeps_what_was_bought(
        tmp_path, synthetic_video, monkeypatch, api):
    _, store = _indexed(tmp_path, synthetic_video)
    api.answer = lambda n: _succeeded(CAPTION, 8000)
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch",
                 "--paid-budget-usd", "0.003")
    assert result.exit_code == 1
    assert "Error: --paid-budget-usd is used up: this run spent $0.0020" in result.output
    assert len(api.sent) == 1 and len(_fts(store, "vault")) == 1


@requires_ffmpeg
def test_a_corrected_answer_of_a_batch_is_read_with_the_folders_own_parts(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    (tmp_path / "data" / "axes.yaml").write_text(
        "axes:\n  moment:\n    values: [vows, first dance]\nprompts:\n  wedding: [action, moment]\n")
    api.answer = lambda n: _succeeded(
        "action: dancing, moment: party\n\nWait, that is not on the list:\n\ndancing, first dance")
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch",
                 "--caption-prompt", "wedding")
    assert result.exit_code == 0, result.output
    assert len(api.sent) == 2 and "'unfilled': 0" in result.output
    with contextlib.closing(sqlite3.connect(tmp_path / "data" / "captions.db")) as db:
        assert set(db.execute("SELECT axis, value FROM captions")) == {
            ("action", "dancing"), ("moment", "first dance")}


@requires_ffmpeg
def test_a_failed_or_incomplete_caption_is_asked_for_once_more(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    api.answer = lambda n: [{"type": "expired"}, _succeeded("only the action"),
                            _succeeded(CAPTION), _succeeded("only the action")][n]
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert result.exit_code == 0, result.output
    assert len(api.sent) == 4 and len(api.batches) == 2
    assert "'captioned': 2, 'reused': 0, 'errors': 0, 'unfilled': 1" in result.output


@requires_ffmpeg
@pytest.mark.parametrize("second, action, unfilled, final", [
    (_succeeded(CAPTION), "kong vault", 0, True), (_succeeded("wall spin"), "wall flip", 2, True),
    (_succeeded("kong vault, one person, plaza, unclear, rail"), "kong vault", 0, True),
    (_succeeded(""), "wall flip", 2, True), ({"type": "expired"}, "wall flip", 2, False)])
def test_captions_that_the_budget_left_incomplete_are_asked_for_once_more_by_the_next_run(
        tmp_path, synthetic_video, monkeypatch, api, second, action, unfilled, final):
    _, store = _indexed(tmp_path, synthetic_video)
    # Two captions cost up to $0.0042 and then $0.0040, which leaves too little for a third.
    api.answer = lambda n: _succeeded("wall flip", 8000)
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch",
                 "--paid-budget-usd", "0.0045")
    assert result.exit_code == 1 and "--paid-budget-usd is used up" in result.output
    assert ": 2 captions stored, " in result.output
    assert "2 captions are stored with a part missing: the next run asks" in result.output
    assert len(api.sent) == 2 and len(_fts(store, "flip")) == 2
    api.answer = lambda n: second
    again = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert "estimate: 2 captions" in again.output and "asked for once more" in again.output
    assert "this replaces" not in again.output and len(api.sent) == 4
    assert again.exit_code == 0 and f"'unfilled': {unfilled}" in again.output, again.output
    assert {r["action"] for r in _values(tmp_path)} == {action}
    third = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert third.exit_code == 0 and len(api.sent) == (4 if final else 6)


@requires_ffmpeg
def test_a_run_without_batch_asks_once_more_too(tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    api.answer = lambda n: _succeeded("wall flip", 8000)
    _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch",
        "--paid-budget-usd", "0.0045")
    with _api(monkeypatch, _bought(CAPTION)) as seen:
        for _ in range(2):
            result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent)
            assert result.exit_code == 0, result.output
            assert len(seen) == 2 and {r["action"] for r in _values(tmp_path)} == {"kong vault"}


@requires_ffmpeg
@pytest.mark.parametrize("batch", [[], ["--batch"]])
@pytest.mark.parametrize("second, stored, unfilled", [
    ("wall spin, unclear, plaza", ("kong vault", "one person", "plaza", "unclear"), 2),
    ("wall spin, , plaza, sunny, rail", ("kong vault", "one person", "plaza", "sunny"), 0),
    # One with every part goes ahead of the first, but its "unclear" takes nothing away.
    ("wall spin, unclear, plaza, sunny, rail", ("wall spin", "one person", "plaza", "sunny"), 0)])
def test_a_second_answer_takes_nothing_away(
        tmp_path, synthetic_video, monkeypatch, api, second, stored, unfilled, batch):
    _indexed(tmp_path, synthetic_video)
    api.answer = lambda n: _succeeded("kong vault, one person", 8000)
    _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch",
        "--paid-budget-usd", "0.0045")
    api.answer = lambda n: _succeeded(second)
    with _api(monkeypatch, _bought(second)) if not batch else contextlib.nullcontext(api.sent) as sent:
        before = len(sent)
        result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, *batch)
        assert result.exit_code == 0 and f"'unfilled': {unfilled}" in result.output, result.output
        assert _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, *batch).exit_code == 0
        assert len(sent) == before + 2
    assert [tuple(r[a] for a in ("action", "who", "scene", "light"))
            for r in _values(tmp_path)] == [stored] * 2


@requires_ffmpeg
def test_a_forced_caption_of_a_stopped_run_that_lacks_a_part_leaves_the_older_one(
        tmp_path, synthetic_video, monkeypatch, api):
    _incomplete(tmp_path, synthetic_video, monkeypatch, api, "kong vault, one person")
    api.answer, api.ended = lambda n: _succeeded("wall spin, , plaza"), False
    _left_on_the_way(monkeypatch, tmp_path, synthetic_video.parent, "--force")
    api.ended = True
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert result.exit_code == 0 and len(api.sent) == 4, result.output
    assert {(r["action"], r["who"], r["scene"]) for r in _values(tmp_path)} == {
        ("kong vault", "one person", "unclear")}
    api.answer = lambda n: _succeeded("wall flip, one person, plaza, sunny, rail")
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert result.exit_code == 0 and len(api.sent) == 6, result.output
    assert {r["action"] for r in _values(tmp_path)} == {"wall flip"}


@requires_ffmpeg
def test_a_forced_answer_to_another_prompt_that_lacks_a_part_is_reported(
        tmp_path, synthetic_video, monkeypatch, api):
    _incomplete(tmp_path, synthetic_video, monkeypatch, api, "kong vault, one person")
    api.answer, api.ended = lambda n: _succeeded("wall spin, , plaza"), False
    _left_on_the_way(monkeypatch, tmp_path, synthetic_video.parent, "--force",
                     "--caption-prompt", "parkour")
    api.ended = True
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch",
                 "--caption-prompt", "parkour")
    assert "a part of it is missing, and the older one stays" in result.output, result.output
    assert {r["action"] for r in _values(tmp_path)} == {"kong vault"}


@requires_ffmpeg
@pytest.mark.parametrize("args", [[], ["--batch"]])
def test_nobody_has_to_say_yes_to_a_second_request(
        tmp_path, synthetic_video, monkeypatch, api, args):
    store = _incomplete(tmp_path, synthetic_video, monkeypatch, api)
    store.set_texts([{"id": r["id"], "text": ""} for r in store.segments()])
    store.rebuild_fts()
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, *args, answer="n\n")
    assert result.exit_code == 0 and len(api.sent) == 2, result.output
    assert "captions that lack a part are left as they are" in result.output
    assert len(_fts(store, "flip")) == 2


@requires_ffmpeg
@pytest.mark.parametrize("command, args", [
    ("caption", ["--drop-batch", "m"]), ("process", ["--no-asr"])])
def test_a_no_to_a_second_request_holds_while_other_captions_are_on_their_way(
        tmp_path, synthetic_video, monkeypatch, api, command, args):
    _incomplete(tmp_path, synthetic_video, monkeypatch, api)
    cache = CaptionCache(tmp_path / "data")
    row = min(cache.rows(), key=lambda r: r["t0"])
    with cache.conn:
        cache.conn.execute("INSERT INTO batched VALUES ('m', '0', 'default', ?, ?, ?, 8, "
                           "'claude-haiku-4-5', 'action', 0.1, 1)", (row["id"], row["t0"], row["t1"]))
    result = _mm(monkeypatch, tmp_path, command, synthetic_video.parent, "--batch", *args, answer="n\n")
    assert "captions that lack a part are left as they are" in result.output, result.output
    assert len(api.sent) == 2
    assert cache.conn.execute("SELECT count(*) FROM batched").fetchone()[0] == 1


def _only_once(send):
    """The run ends before its second requests."""
    calls = []

    def once(self, segments):
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("stopped")
        send(self, segments)
    return once


def _incomplete(tmp_path, synthetic_video, monkeypatch, api, first="wall flip"):
    """Two captions of which the budget paid for the first answers only."""
    _, store = _indexed(tmp_path, synthetic_video)
    api.answer = lambda n: _succeeded(first, 8000)
    _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch",
        "--paid-budget-usd", "0.0045")
    assert {r["action"] for r in _values(tmp_path)} == {first.split(",")[0]} and len(api.sent) == 2
    return store


@requires_ffmpeg
def test_force_asks_for_an_incomplete_caption_as_for_any_other(
        tmp_path, synthetic_video, monkeypatch, api):
    _incomplete(tmp_path, synthetic_video, monkeypatch, api)
    api.answer = lambda n: {"type": "expired"}
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch", "--force")
    assert len(api.sent) == 6 and result.exit_code == 1, result.output
    assert "2 caption(s) not made: expired, and the older one stays" in result.output


@requires_ffmpeg
@pytest.mark.parametrize("reason", ["refusal", "max_tokens"])
def test_a_second_answer_without_a_caption_is_paid_for_only_once(
        tmp_path, synthetic_video, monkeypatch, api, reason):
    _incomplete(tmp_path, synthetic_video, monkeypatch, api)
    status, message = _bought("wall")
    with _api(monkeypatch, (status, {**message, "stop_reason": reason})) as seen:
        for _ in range(2):
            result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent)
            assert result.exit_code == 0 and len(seen) == 2, result.output
    assert {r["action"] for r in _values(tmp_path)} == {"wall flip"}


@requires_ffmpeg
def test_an_incomplete_caption_that_cannot_be_asked_for_again_still_goes_into_search(
        tmp_path, synthetic_video, monkeypatch, api):
    store = _incomplete(tmp_path, synthetic_video, monkeypatch, api)
    store.set_texts([{"id": r["id"], "text": ""} for r in store.segments()])
    store.rebuild_fts()
    assert len(_fts(store, "flip")) == 0
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    result = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "caption",
                                       str(synthetic_video.parent), "--backend", "mock"])
    assert result.exit_code == 0, result.output
    assert "captions that lack a part are left as they are: " in result.output
    assert len(_fts(store, "flip")) == 2


@requires_ffmpeg
@pytest.mark.parametrize("args", [[], ["--batch", "--paid-budget-usd", "0.0001"]])
def test_a_second_request_that_is_refused_keeps_no_video_out_of_search(
        tmp_path, synthetic_video, monkeypatch, api, args):
    _add_first_video(synthetic_video)
    _, store = _indexed(tmp_path, synthetic_video)
    api.answer = lambda n: _succeeded("wall flip")
    api.ended = True
    monkeypatch.setattr(batches.Batches, "_send", _only_once(batches.Batches._send))
    _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert {r["action"] for r in _values(tmp_path)} == {"wall flip"} and len(api.sent) == 3
    monkeypatch.undo()
    store.set_texts([{"id": r["id"], "text": ""} for r in store.segments()])
    store.rebuild_fts()
    with _api(monkeypatch, _error(401, "authentication_error", "expired")) as seen:
        result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, *args)
    assert result.exit_code == 0 and len(seen) == (not args), result.output
    assert "captions that lack a part are left as they are: " in result.output
    assert len(_fts(store, "flip")) == 3


@requires_ffmpeg
def test_an_incomplete_caption_does_not_stop_a_run_while_others_are_on_the_way(
        tmp_path, synthetic_video, monkeypatch, api):
    _incomplete(tmp_path, synthetic_video, monkeypatch, api)
    cache = CaptionCache(tmp_path / "data")
    with cache.conn:
        cache.conn.execute("INSERT INTO batched VALUES ('m', '0', 'default', 'v:0.0', 0, 8, 8, "
                           "'x', 'y', 0.1, 0)")
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent)
    assert result.exit_code == 0 and "'reused': 2" in result.output, result.output


@requires_ffmpeg
def test_only_the_same_model_and_axes_ask_again(tmp_path, synthetic_video, monkeypatch, api):
    _incomplete(tmp_path, synthetic_video, monkeypatch, api)
    prompt = tmp_path / "short.txt"
    prompt.write_text("- action: what happens")
    for other in (["--model", "mock"], ["--caption-prompt", str(prompt)]):
        result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, *other)
        assert result.exit_code == 0 and "'reused': 2" in result.output, result.output
    assert {r["action"] for r in _values(tmp_path)} == {"wall flip"} and len(api.sent) == 2


@requires_ffmpeg
def test_an_incomplete_caption_of_another_end_does_not_hide_a_missing_one(
        tmp_path, synthetic_video, monkeypatch, api):
    _incomplete(tmp_path, synthetic_video, monkeypatch, api)
    cache = CaptionCache(tmp_path / "data")
    with cache.conn:
        cache.conn.execute("UPDATE captions SET t1 = t1 + 1 WHERE t0 > 0")
    api.answer = lambda n: {"type": "expired"}
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert result.exit_code == 1 and "1 segment(s) got no caption" in result.output, result.output


@requires_ffmpeg
@pytest.mark.parametrize("second", [{"type": "expired"}, _succeeded("")])
def test_an_incomplete_caption_is_kept_when_the_second_ask_brings_none(
        tmp_path, synthetic_video, monkeypatch, api, second):
    _, store = _indexed(tmp_path, synthetic_video)
    api.answer = lambda n: [_succeeded("wall flip"), _succeeded(CAPTION), second][n]
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert result.exit_code == 0, result.output
    assert "'captioned': 2, 'reused': 0, 'errors': 0, 'unfilled': 1" in result.output
    assert len(api.sent) == 3 and len(_fts(store, "flip")) == 1


@requires_ffmpeg
def test_an_incomplete_caption_is_kept_when_its_stills_cannot_be_read_again(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    api.answer = lambda n: _succeeded("wall flip")
    real = batches.extract_stills

    def gone(*args):
        if len(api.sent) == 2:
            raise OSError("the drive is gone")
        return real(*args)

    monkeypatch.setattr(batches, "extract_stills", gone)
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert result.exit_code == 0 and "the drive is gone" in result.output
    assert "'captioned': 2, 'reused': 0, 'errors': 0, 'unfilled': 2" in result.output


@requires_ffmpeg
@pytest.mark.parametrize("second, action, unfilled", [
    (_succeeded(CAPTION), "kong vault", 0), (_succeeded("wall spin"), "wall flip", 2),
    ({"type": "expired"}, "wall flip", 2)])
def test_a_run_stopped_during_the_second_ask_keeps_the_first_answer_until_it_comes(
        tmp_path, synthetic_video, monkeypatch, api, second, action, unfilled):
    _indexed(tmp_path, synthetic_video)

    def answer(n):
        api.ended = n < 2  # The second ask is still on its way when the run waits for it.
        if n == 2:  # Stored already, because a run that is killed stores nothing more.
            assert {r["action"] for r in _values(tmp_path)} == {"wall flip"}
        return _succeeded("wall flip") if n < 2 else second

    api.answer = answer
    _left_on_the_way(monkeypatch, tmp_path, synthetic_video.parent)
    assert len(api.sent) == 4
    assert {r["action"] for r in _values(tmp_path)} == {"wall flip"}
    api.ended = True
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert result.exit_code == 0 and f"'unfilled': {unfilled}" in result.output, result.output
    assert {r["action"] for r in _values(tmp_path)} == {action}
    assert len(api.sent) == 4


@requires_ffmpeg
def test_a_run_stopped_after_it_stored_first_answers_goes_on_with_the_second_ask(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    api.answer = lambda n: _succeeded("wall flip")

    def killed(*args):
        raise KeyboardInterrupt
    with monkeypatch.context() as m:
        m.setattr(batches.Batches, "forget", killed)
        _mm(m, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert {r["action"] for r in _values(tmp_path)} == {"wall flip"} and len(api.sent) == 2
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert result.exit_code == 0 and "'unfilled': 2" in result.output, result.output
    assert "2 captions lack a part and are asked for once more" in result.output
    assert len(api.sent) == 4


@requires_ffmpeg
def test_a_batch_that_the_table_cannot_hold_is_not_sent(tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    with sqlite3.connect(tmp_path / "data" / "captions.db") as conn:
        conn.executescript("\n".join(line for line in batches._SCHEMA.splitlines()
                                     if "first_kept" not in line))
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert result.exit_code == 1 and "no column `first_kept`" in result.output
    assert not api.sent


@requires_ffmpeg
def test_a_run_without_batch_leaves_the_second_answers_on_the_way_alone(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)

    def answer(n):
        api.ended = n < 2
        return _succeeded("wall flip")

    api.answer = answer
    _left_on_the_way(monkeypatch, tmp_path, synthetic_video.parent)
    with _api(monkeypatch, _bought(CAPTION)) as seen:
        result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent)
    assert result.exit_code == 0 and "2 captions of set 'default' are on the way" in result.output
    assert seen == [] and {r["action"] for r in _values(tmp_path)} == {"wall flip"}


@requires_ffmpeg
def test_a_second_ask_that_is_given_up_is_sent_again(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)

    def answer(n):
        api.ended = n not in (2, 3)
        return _succeeded("wall flip" if n < 4 else CAPTION)

    api.answer = answer
    _left_on_the_way(monkeypatch, tmp_path, synthetic_video.parent)
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch",
                 "--drop-batch", "msgbatch_2")
    assert result.exit_code == 0, result.output
    assert "'captioned': 2, 'reused': 0" in result.output and len(api.sent) == 6
    assert {r["action"] for r in _values(tmp_path)} == {"kong vault"}


@requires_ffmpeg
@pytest.mark.parametrize("budget, second", [("0.0045", None), ("1", {"type": "expired"})])
def test_one_incomplete_answer_does_not_replace_an_older_caption(
        tmp_path, synthetic_video, monkeypatch, api, budget, second):
    _, store = _indexed(tmp_path, synthetic_video)
    assert _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch").exit_code == 0
    api.answer = lambda n: _succeeded("wall flip", 8000) if n < 4 else second
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch", "--force",
                 "--paid-budget-usd", budget)
    assert result.exit_code == 1 and len(api.sent) == (6 if second else 4)
    assert ("2 new captions lack a part and are not kept" in result.output) is (second is None)
    assert ("with --force it starts again at the first video" in result.output) is (second is None)
    assert len(_fts(store, "vault")) == 2 and len(_fts(store, "flip")) == 0


@requires_ffmpeg
def test_a_refusal_in_a_batch_is_asked_for_once_more_and_not_stored(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    stopped = _succeeded("kong vault, one")
    stopped["message"]["stop_reason"] = "refusal"
    api.answer = lambda n: [_succeeded("Sorry, I can't help with that."), _succeeded(CAPTION),
                            stopped][n]
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert result.exit_code == 1 and len(api.sent) == 3
    assert "1 caption(s) not made: the model refused" in result.output
    assert "'captioned': 1, 'reused': 0, 'errors': 1, 'unfilled': 0" in result.output


@requires_ffmpeg
def test_a_caption_that_fails_twice_is_an_error_and_the_next_run_buys_it(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    broken = {"type": "errored", "error": {"type": "error", "error": {
        "type": "invalid_request_error", "message": "Could not process image"}}}
    api.answer = lambda n: _succeeded(CAPTION) if n in (1, 3) else broken
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert "ERROR: 1 caption(s) not made: Could not process image" in result.output
    assert result.exit_code == 1 and "1 segment(s) got no caption: the same command tries" in result.output
    assert "'videos': 0, 'captioned': 1, 'reused': 0, 'errors': 1" in result.output
    again = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert "'videos': 1, 'captioned': 1, 'reused': 1, 'errors': 0" in again.output


@requires_ffmpeg
@pytest.mark.parametrize("lost_answer", [None, 504])
def test_a_busy_api_is_asked_again_and_a_lost_answer_is_not(
        tmp_path, synthetic_video, monkeypatch, api, lost_answer):
    from moment_miner import captions

    _indexed(tmp_path, synthetic_video)
    monkeypatch.setattr(captions, "SEND_AGAIN_S", 0.01)
    api.create_status = [lost_answer]
    lost = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert lost.exit_code == 1 and not api.sent and not api.create_status
    assert "Error: no answer after sending a batch of 2 captions" in lost.output
    assert "the same command" not in lost.output
    name = _unconfirmed(lost)
    api.create_status = [529, 429]
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch",
                 "--drop-batch", name)
    assert result.exit_code == 0, result.output
    assert len(api.sent) == 2


@requires_ffmpeg
def test_a_batch_that_was_never_sent_leaves_nothing_to_look_for(
        tmp_path, synthetic_video, monkeypatch, api):
    from moment_miner import captions

    _indexed(tmp_path, synthetic_video)
    folder = synthetic_video.parent
    with monkeypatch.context() as offline:
        offline.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9")
        result = _mm(offline, tmp_path, "caption", folder, "--batch")
    assert result.exit_code == 1 and "no batch of captions was sent" in result.output

    def interrupt(_):
        raise KeyboardInterrupt

    with monkeypatch.context() as busy:
        busy.setattr(captions, "time", types.SimpleNamespace(sleep=interrupt))
        api.create_status = [529]
        assert _mm(busy, tmp_path, "caption", folder, "--batch").exit_code == 1
    result = _mm(monkeypatch, tmp_path, "caption", folder, "--batch")
    assert result.exit_code == 0 and len(api.sent) == 2, result.output


@requires_ffmpeg
def test_a_batch_that_may_have_been_sent_stops_neither_another_window_nor_a_deletion(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    folder = synthetic_video.parent
    ids = ("--batch", "--caption-set", "b")
    assert _mm(monkeypatch, tmp_path, "caption", folder, *ids).exit_code == 0
    with contextlib.closing(sqlite3.connect(tmp_path / "data" / "captions.db")) as db, db:
        db.execute("DELETE FROM captions WHERE id LIKE '%:0.0'")
    api.create_status = [None]
    name = _unconfirmed(_mm(monkeypatch, tmp_path, "caption", folder, *ids))
    with contextlib.closing(sqlite3.connect(tmp_path / "data" / "captions.db")) as db, db:
        db.execute("UPDATE batched SET t1 = t1 - 4")  # as if of another --window
    other = _mm(monkeypatch, tmp_path, "caption", folder, *ids)
    assert other.exit_code == 1 and _unconfirmed(other) == name
    for held in (1, 0):
        if not held:
            api.create_status = [None]
            _unconfirmed(_mm(monkeypatch, tmp_path, "caption", folder, *ids))
        drop = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "caption-drop",
                                         "--caption-set", "b", "--yes"])
        assert drop.exit_code == 0 and f"set 'b': {held} caption(s)" in drop.output, drop.output
        assert f"{2 - held} more caption(s) of this set may be on the way" in drop.output
    result = _mm(monkeypatch, tmp_path, "caption", folder, *ids)
    assert result.exit_code == 0 and "'captioned': 2" in result.output, result.output


def _unconfirmed(result):
    """The name to drop a batch by that may have been sent."""
    [name] = re.findall(r"--drop-batch (unconfirmed-[-\d]+) --model claude-haiku-5-5 --paid-budget-usd "
                        "USD`", result.output)
    return name


@requires_ffmpeg
@pytest.mark.parametrize("option, stop", [
    ((), SystemExit(137)), (("--caption-set", "b"), KeyboardInterrupt())])
def test_a_run_killed_while_it_sends_a_batch_is_not_paid_for_twice(
        tmp_path, synthetic_video, monkeypatch, api, option, stop):
    from moment_miner.captions import ClaudeCaptionBackend

    _indexed(tmp_path, synthetic_video)
    folder = synthetic_video.parent
    with monkeypatch.context() as m:
        def killed(self, requests, real=ClaudeCaptionBackend.send_batch):
            real(self, requests)
            raise stop

        m.setattr(ClaudeCaptionBackend, "send_batch", killed)
        assert _mm(m, tmp_path, "caption", folder, "--batch", *option).exit_code in (137, 1)
    assert len(api.sent) == 2
    again = _mm(monkeypatch, tmp_path, "caption", folder, "--batch", *option)
    assert again.exit_code == 1 and len(api.sent) == 2
    assert "Error: an earlier run ended while it sent 2 captions" in again.output
    assert "on the way in" not in again.output and "the same command" not in again.output
    assert "".join(f"{o} " for o in option) + "--drop-batch" in again.output
    plain = _mm(monkeypatch, tmp_path, "caption", folder, *option)
    assert "what to do about 2 that may not have been sent." in plain.output
    result = _mm(monkeypatch, tmp_path, "caption", folder, "--batch", *option,
                 "--drop-batch", _unconfirmed(again))
    assert result.exit_code == 0, result.output
    assert "'captioned': 2" in result.output and len(api.sent) == 4


@requires_ffmpeg
def test_a_dropped_batch_is_kept_until_a_new_one_is_accepted(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    folder = synthetic_video.parent
    api.ended = False
    _left_on_the_way(monkeypatch, tmp_path, folder)
    api.ended = True
    small = _mm(monkeypatch, tmp_path, "caption", folder, "--batch", "--drop-batch", "msgbatch_1",
                "--paid-budget-usd", "0.001")
    assert small.exit_code == 1 and "Nothing was bought" in small.output
    api.create_status = [401]
    refused = _mm(monkeypatch, tmp_path, "caption", folder, "--batch", "--drop-batch", "msgbatch_1")
    assert refused.exit_code == 1 and "the API refused ANTHROPIC_API_KEY" in refused.output
    result = _mm(monkeypatch, tmp_path, "caption", folder, "--batch")
    assert result.exit_code == 0, result.output
    assert "'captioned': 2" in result.output and len(api.sent) == 2


@requires_ffmpeg
def test_a_batch_that_may_have_been_sent_is_kept_until_a_new_one_is_accepted(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    folder = synthetic_video.parent
    api.create_status = [None]
    name = _unconfirmed(_mm(monkeypatch, tmp_path, "caption", folder, "--batch"))
    drop = ("--batch", "--drop-batch", name)
    small = _mm(monkeypatch, tmp_path, "caption", folder, *drop, "--paid-budget-usd", "0.001")
    assert small.exit_code == 1 and "Nothing was bought" in small.output
    wrong = _mm(monkeypatch, tmp_path, "caption", folder, *drop, "--drop-batch", "msgbatch_9")
    assert "no batch msgbatch_9 is on the way" in wrong.output
    assert _mm(monkeypatch, tmp_path, "caption", folder, *drop, answer="n\n").exit_code == 1
    assert _unconfirmed(_mm(monkeypatch, tmp_path, "caption", folder, "--batch")) == name
    assert not api.sent
    result = _mm(monkeypatch, tmp_path, "caption", folder, *drop, "--drop-batch", name)
    assert result.exit_code == 0 and len(api.sent) == 2, result.output
    assert "nothing to do" not in result.output
    assert _mm(monkeypatch, tmp_path, "caption", folder, "--batch").exit_code == 0
    assert len(api.sent) == 2


@requires_ffmpeg
def test_dropping_a_batch_buys_its_captions_again_where_older_ones_are(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    folder = synthetic_video.parent
    assert _mm(monkeypatch, tmp_path, "caption", folder, "--batch").exit_code == 0
    api.create_status = [None]
    lost = _mm(monkeypatch, tmp_path, "caption", folder, "--batch", "--force")
    api.answer = lambda n: _succeeded("wall flip, one person, gym, indoor, mat")
    result = _mm(monkeypatch, tmp_path, "caption", folder, "--batch",
                 "--drop-batch", _unconfirmed(lost))
    assert result.exit_code == 0 and "'captioned': 2" in result.output, result.output
    assert len(api.sent) == 4
    assert {v["action"] for v in _values(tmp_path)} == {"wall flip"}


@requires_ffmpeg
def test_dropping_a_batch_over_another_folder_says_what_is_not_bought(
        tmp_path, synthetic_video, monkeypatch, api):
    _add_first_video(synthetic_video)
    _, store = _indexed(tmp_path, synthetic_video)
    api.create_status = [None]
    name = _unconfirmed(_mm(monkeypatch, tmp_path, "caption", synthetic_video, "--batch"))
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.with_name("first.mp4"),
                 "--batch", "--drop-batch", name)
    assert "2 captions of what is dropped are not bought by this run" in result.output
    assert result.exit_code == 0 and len(api.sent) == 1
    with contextlib.closing(sqlite3.connect(tmp_path / "data" / "captions.db")) as db, db:
        db.execute("UPDATE batched SET id = 'gone:0.0' WHERE request = '0'")
    other = SegmentStore(tmp_path / "data", "other")
    other.add([{**store.table.to_arrow().to_pylist()[0], "id": "gone:0.0"}])
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.with_name("first.mp4"),
                 "--batch", "--drop-batch", name)
    assert "2 captions of what is dropped are not bought by this run and stay" in result.output
    other.db.drop_table("segments_other")
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.with_name("first.mp4"),
                 "--batch", "--drop-batch", name)
    assert "1 captions of what is dropped are forgotten and not bought" in result.output
    assert "1 captions of what is dropped are not bought by this run and stay" in result.output
    assert len(api.sent) == 1
    rest = _mm(monkeypatch, tmp_path, "caption", synthetic_video, "--batch")
    assert "while it sent 1 captions" in rest.output and _unconfirmed(rest) == name


@requires_ffmpeg
def test_a_dropped_batch_loses_only_what_a_new_one_has_taken_over(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    folder = synthetic_video.parent
    assert _mm(monkeypatch, tmp_path, "caption", folder, "--batch").exit_code == 0
    with contextlib.closing(sqlite3.connect(tmp_path / "data" / "captions.db")) as db, db:
        db.execute("UPDATE captions SET t1 = t1 - 4")  # as if of another --window
    api.create_status = [None]
    name = _unconfirmed(_mm(monkeypatch, tmp_path, "caption", folder, "--batch", "--force"))
    assert _unconfirmed(_mm(monkeypatch, tmp_path, "caption", folder, "--batch")) == name
    monkeypatch.setattr(batches, "MAX_BATCH_BYTES", 1)
    api.create_status = [200, 401]
    half = _mm(monkeypatch, tmp_path, "caption", folder, "--batch", "--drop-batch", name)
    assert half.exit_code == 1 and len(api.sent) == 3, half.output
    rest = _mm(monkeypatch, tmp_path, "caption", folder, "--batch", "--drop-batch", name)
    assert rest.exit_code == 0 and len(api.sent) == 4, rest.output
    assert _mm(monkeypatch, tmp_path, "caption", folder, "--batch").exit_code == 0
    assert len(api.sent) == 4


@requires_ffmpeg
def test_the_rest_of_a_batch_that_was_dropped_in_part_can_still_be_fetched(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    api.ended = False
    _left_on_the_way(monkeypatch, tmp_path, synthetic_video.parent)
    api.ended = True
    monkeypatch.setattr(batches, "MAX_BATCH_BYTES", 1)
    api.create_status = [200, 401]
    assert _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch",
               "--drop-batch", "msgbatch_1").exit_code == 1
    rest = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert rest.exit_code == 0 and len(_values(tmp_path)) == 2, rest.output
    assert len(api.sent) == 3


@requires_ffmpeg
@pytest.mark.parametrize("newer_first", [True, False])
def test_batches_with_the_same_captions_can_be_dropped_one_after_the_other(
        tmp_path, synthetic_video, monkeypatch, api, newer_first):
    _indexed(tmp_path, synthetic_video)
    drop = ("caption", synthetic_video.parent, "--batch", "--drop-batch")
    api.ended = False
    _left_on_the_way(monkeypatch, tmp_path, synthetic_video.parent)
    api.batches = {"msgbatch_0": []}
    api.ended, api.create_status = True, [None]
    names = ["msgbatch_1", _unconfirmed(_mm(monkeypatch, tmp_path, *drop, "msgbatch_1"))]
    first, second = reversed(names) if newer_first else names
    result = _mm(monkeypatch, tmp_path, *drop, first)
    assert result.exit_code == 1 and f"--drop-batch {second} " in result.output, result.output
    assert len(api.sent) == 2
    result = _mm(monkeypatch, tmp_path, *drop, second)
    assert result.exit_code == 0 and len(api.sent) == 4, result.output
    assert _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch").exit_code == 0


@requires_ffmpeg
def test_a_batch_of_another_window_is_named_before_one_that_may_have_been_sent(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    buy = ("caption", synthetic_video.parent, "--batch")
    api.ended = False
    _left_on_the_way(monkeypatch, tmp_path, synthetic_video.parent)
    with contextlib.closing(sqlite3.connect(tmp_path / "data" / "captions.db")) as db, db:
        db.execute("UPDATE batched SET t1 = t1 - 4")
    api.ended, api.create_status = True, [None]
    drop = (*buy, "--drop-batch", _unconfirmed(
        _mm(monkeypatch, tmp_path, *buy, "--drop-batch", "msgbatch_1")))
    for command in (buy, drop):
        result = _mm(monkeypatch, tmp_path, *command)
        assert "for segments of another length are on the way" in result.output, result.output
    assert not _values(tmp_path) and len(api.sent) == 2
    result = _mm(monkeypatch, tmp_path, *drop, "--drop-batch", "msgbatch_1")
    assert result.exit_code == 0 and len(api.sent) == 4 and len(_values(tmp_path)) == 2


@requires_ffmpeg
def test_captions_that_arrive_leave_no_other_batch_to_drop(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    buy = ("caption", synthetic_video.parent, "--batch")
    api.ended = False
    _left_on_the_way(monkeypatch, tmp_path, synthetic_video.parent)
    api.ended, api.create_status = True, [None]
    _unconfirmed(_mm(monkeypatch, tmp_path, *buy, "--drop-batch", "msgbatch_1"))
    result = _mm(monkeypatch, tmp_path, *buy)
    assert result.exit_code == 0 and len(_values(tmp_path)) == 2, result.output
    assert _mm(monkeypatch, tmp_path, *buy).exit_code == 0 and len(api.sent) == 2


@requires_ffmpeg
def test_the_rest_after_a_forced_batch_was_dropped_needs_force_again(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    buy = ("caption", synthetic_video.parent, "--batch")
    assert _mm(monkeypatch, tmp_path, *buy).exit_code == 0
    with contextlib.closing(sqlite3.connect(tmp_path / "data" / "captions.db")) as db, db:
        db.execute("UPDATE captions SET t1 = t1 - 4")  # as if of another --window
    monkeypatch.setattr(batches, "MAX_BATCH_BYTES", 1)
    api.create_status = [None]
    drop = (*buy, "--drop-batch", _unconfirmed(_mm(monkeypatch, tmp_path, *buy, "--force")))
    result = _mm(monkeypatch, tmp_path, *drop)
    assert "`mm caption --force` replaces them" in result.output and len(api.sent) == 2
    result = _mm(monkeypatch, tmp_path, *drop, "--force")
    assert result.exit_code == 0 and len(api.sent) == 4, result.output


@requires_ffmpeg
def test_a_set_that_cannot_be_deleted_keeps_the_note_of_its_batch(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    ids = ("caption", synthetic_video.parent, "--batch", "--caption-set", "b")
    api.create_status = [None]
    name = _unconfirmed(_mm(monkeypatch, tmp_path, *ids))

    def locked(self):
        raise RuntimeError("database is locked")
    with monkeypatch.context() as m:
        m.setattr(CaptionCache, "check_writable", locked)
        drop = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "caption-drop",
                                         "--caption-set", "b", "--yes"])
    assert "Error: nothing was deleted: database is locked" in drop.output
    assert _unconfirmed(_mm(monkeypatch, tmp_path, *ids)) == name


@requires_ffmpeg
def test_dropping_a_batch_does_not_buy_what_a_stopped_run_has_stored(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    store = batches.Batches._store
    calls = []

    def stopped(self, *args, **kwargs):
        calls.append(args)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return store(self, *args, **kwargs)
    with monkeypatch.context() as m:
        m.setattr(batches.Batches, "_store", stopped)
        _mm(m, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert len(_values(tmp_path)) == 1
    api.batches = {"msgbatch_0": []}
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch",
                 "--drop-batch", "msgbatch_1")
    assert result.exit_code == 0 and len(_values(tmp_path)) == 2, result.output
    assert len(api.sent) == 3


@requires_ffmpeg
def test_a_caption_in_an_accepted_and_an_unconfirmed_batch_is_on_the_way(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    folder = synthetic_video.parent
    ids = ("--batch", "--caption-set", "b")
    api.ended = False
    _left_on_the_way(monkeypatch, tmp_path, folder, "--caption-set", "b")
    api.create_status = [None]
    _unconfirmed(_mm(monkeypatch, tmp_path, "caption", folder, *ids, "--drop-batch", "msgbatch_1"))
    drop = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "caption-drop",
                                     "--caption-set", "b", "--yes"])
    assert drop.exit_code == 1 and "2 captions of set 'b' are on the way" in drop.output


@requires_ffmpeg
def test_process_names_the_way_to_buy_the_rest_beside_a_batch_that_may_have_been_sent(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    monkeypatch.setattr(batches, "MAX_BATCH_BYTES", 1)
    api.create_status = [None]
    assert _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch").exit_code == 1
    result = _mm(monkeypatch, tmp_path, "process", synthetic_video.parent, "--no-asr")
    assert "1 caption(s) may be on the way: the same command with --batch says" in result.output
    assert "1 segment(s) have no caption: the same command with --batch buys them" in result.output


@requires_ffmpeg
def test_a_new_batch_takes_the_place_of_the_dropped_one(tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    folder = synthetic_video.parent
    api.ended = False
    _left_on_the_way(monkeypatch, tmp_path, folder)
    _left_on_the_way(monkeypatch, tmp_path, folder, "--drop-batch", "msgbatch_1")
    api.ended = True
    result = _mm(monkeypatch, tmp_path, "caption", folder, "--batch")
    assert result.exit_code == 0 and "2 captions sent by an earlier run" in result.output
    assert len(api.sent) == 4 and api.deleted == ["msgbatch_2"]


def _values(tmp_path):
    cache = CaptionCache(tmp_path / "data")
    return [cache.get(r) for r in cache.rows()]


def _left_on_the_way(monkeypatch, tmp_path, folder, *args):
    with monkeypatch.context() as m:
        _stopped(m)
        return _mm(m, tmp_path, "caption", folder, "--batch", *args)


@requires_ffmpeg
def test_a_batch_that_cannot_be_read_holds_up_no_other_and_can_be_dropped(
        tmp_path, synthetic_video, monkeypatch, api):
    _, store = _indexed(tmp_path, synthetic_video)
    api.ended = False
    monkeypatch.setattr(batches, "MAX_BATCH_BYTES", 1)
    _left_on_the_way(monkeypatch, tmp_path, synthetic_video.parent)
    assert list(api.batches) == ["msgbatch_1", "msgbatch_2"]
    del api.batches["msgbatch_1"]
    api.ended = True
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert result.exit_code == 1
    assert "Error: msgbatch_1 cannot be read: this API key cannot see it. Use" in result.output
    assert len(_fts(store, "vault")) == 1 and len(api.sent) == 2
    wrong = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch",
                "--drop-batch", "msgbatch_9")
    assert "Error: no batch msgbatch_9 is on the way for set 'default'" in wrong.output
    declined = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch",
                   "--drop-batch", "msgbatch_1", answer="n\n")
    assert declined.exit_code == 1 and "estimate: 1 captions" in declined.output
    dropped = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch",
                  "--drop-batch", "msgbatch_1")
    assert dropped.exit_code == 0, dropped.output
    assert len(_fts(store, "vault")) == 2 and len(api.sent) == 3


@requires_ffmpeg
def test_new_captions_on_the_way_are_fetched_before_force_buys_others(
        tmp_path, synthetic_video, monkeypatch, api):
    _, store = _indexed(tmp_path, synthetic_video)
    assert _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch").exit_code == 0
    api.ended = False
    api.answer = lambda n: _succeeded("wall flip, one person, gym, indoor, mat" if n == 2
                                      else "wall flip")
    _left_on_the_way(monkeypatch, tmp_path, synthetic_video.parent, "--force")
    api.ended = True
    forced = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch", "--force")
    assert forced.exit_code == 1 and "--batch without --force fetches them" in forced.output
    plain = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent)
    assert plain.exit_code == 0 and "2 captions of set 'default' are on the way" in plain.output
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert result.exit_code == 1 and "1 segment(s) keep an older caption: only --force" in result.output
    assert "1 caption(s) not made: a part of it is missing, and the older one stays" in result.output
    assert "'captioned': 1, 'reused': 1, 'errors': 1, 'unfilled': 0" in result.output
    assert len(_fts(store, "flip")) == 1 and len(_fts(store, "vault")) == 1
    assert len(api.sent) == 4


@requires_ffmpeg
def test_captions_of_another_window_go_once_a_batch_is_accepted(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    folder = synthetic_video.parent
    assert _mm(monkeypatch, tmp_path, "caption", folder, "--batch").exit_code == 0
    with contextlib.closing(sqlite3.connect(tmp_path / "data" / "captions.db")) as db, db:
        db.execute("UPDATE captions SET t1 = t1 - 4")  # as if of another --window
    api.create_status = [401]
    refused = _mm(monkeypatch, tmp_path, "caption", folder, "--batch", "--force")
    assert refused.exit_code == 1 and len(CaptionCache(tmp_path / "data").rows()) == 2
    small = _mm(monkeypatch, tmp_path, "caption", folder, "--batch", "--force",
                "--paid-budget-usd", "0.001")
    assert "Error: --paid-budget-usd 0.001 cannot pay for one caption" in small.output
    assert len(CaptionCache(tmp_path / "data").rows()) == 2
    api.ended = False
    monkeypatch.setattr(batches, "MAX_BATCH_BYTES", 1)
    api.create_status = [200, 401]
    assert _mm(monkeypatch, tmp_path, "caption", folder, "--batch", "--force").exit_code == 1
    assert len(api.sent) == 3
    api.ended, api.poll_status = True, 409
    odd = _mm(monkeypatch, tmp_path, "caption", folder, "--batch")
    assert "Error: cannot ask for the state of msgbatch_2" in odd.output
    api.poll_status = 200
    rest = _mm(monkeypatch, tmp_path, "caption", folder, "--batch")
    assert rest.exit_code == 0, rest.output
    assert "'captioned': 2, 'reused': 0" in rest.output and len(api.sent) == 4


@requires_ffmpeg
def test_a_batch_canceled_in_the_console_is_not_sent_again(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    api.answer = lambda n: {"type": "canceled"}
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert "ERROR: 2 caption(s) not made: canceled" in result.output
    assert len(api.sent) == 2


@requires_ffmpeg
def test_replies_cut_off_at_the_limit_are_paid_for_and_leave_the_estimate_usable(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    cut = _succeeded("one", 8000)
    cut["message"]["stop_reason"] = "max_tokens"
    api.answer = lambda n: cut
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert "2 caption(s) not made: the reply was cut off" in result.output
    # Two captions, each asked for twice.
    assert "spent: $0.0080" in result.output
    again = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert "about $0.00" not in again.output and "under $0.01, mostly within an hour" in again.output


@requires_ffmpeg
def test_a_batch_that_cannot_be_noted_is_not_sent(tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    monkeypatch.setattr(batches, "_SCHEMA", batches._SCHEMA.replace(
        "most_usd REAL NOT NULL", "most_usd REAL NOT NULL CHECK (most_usd < 0)"))
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert result.exit_code == 1 and not api.sent
    assert "Error: cannot write captions.db: CHECK" in result.output
    assert "2 captions were not sent" in result.output


@requires_ffmpeg
def test_a_batch_is_noted_although_nobody_reads_the_output_any_more(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    echo = click.echo

    def closed(message=None, **kwargs):
        if str(message).startswith("sent "):
            raise BrokenPipeError
        echo(message, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(click, "echo", closed)
        assert _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch").exit_code
    again = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert again.exit_code == 0, again.output
    assert "2 captions sent by an earlier run are on the way" in again.output
    assert len(api.sent) == 2


@requires_ffmpeg
def test_a_batch_is_named_when_the_data_folder_went_away_while_it_was_sent(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    answer = api.answer

    def gone(*_):
        raise sqlite3.OperationalError("disk I/O error")

    def unplugged(n):
        if n == 0:
            (tmp_path / "data").rename(tmp_path / "away")
            monkeypatch.setattr(batches.Batches, "rows", gone)
        return answer(n)

    api.answer = unplugged
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert result.exit_code == 1
    assert "Error: msgbatch_1 is sent, but captions.db cannot take it in" in result.output


@requires_ffmpeg
def test_a_stopped_run_names_the_set_whose_captions_are_on_the_way(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    api.ended = False
    with monkeypatch.context() as m:
        _stopped(m)
        result = _mm(m, tmp_path, "caption", synthetic_video.parent, "--batch", "--caption-set", "b")
    assert "--batch --caption-set b without --force fetches them" in result.output


@requires_ffmpeg
def test_status_names_the_captions_on_the_way_in_each_set(tmp_path, synthetic_video, monkeypatch, api):
    def status():
        result = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "status"])
        assert result.exit_code == 0, result.output
        return result.output

    _indexed(tmp_path, synthetic_video)
    folder = synthetic_video.parent
    assert "on the way" not in status()
    api.ended = False
    _left_on_the_way(monkeypatch, tmp_path, folder, "--caption-set", "b")
    api.create_status = [None]
    assert _mm(monkeypatch, tmp_path, "caption", folder, "--batch").exit_code == 1
    assert ("captions: 2 on the way for set 'b': `mm caption FOLDER --batch --caption-set b "
            "--paid-budget-usd USD` fetches them\n") in status()
    assert ("captions: 2 may be on the way for set 'default': `mm caption FOLDER --batch "
            "--paid-budget-usd USD` says "
            "what to do\n") in status()
    api.ended = True
    assert _mm(monkeypatch, tmp_path, "caption", folder, "--batch", "--caption-set", "b").exit_code == 0
    assert "set 'b': `mm" not in status()


@requires_ffmpeg
def test_a_full_disk_after_a_batch_is_sent_does_not_hide_its_number(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    assert _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch").exit_code == 0
    with contextlib.closing(sqlite3.connect(tmp_path / "data" / "captions.db")) as db, db:
        db.execute("DELETE FROM captions WHERE id LIKE '%:0.0'")
        db.execute("CREATE TRIGGER full BEFORE UPDATE ON batched BEGIN"
                   " SELECT RAISE(FAIL, 'database or disk is full'); END")

    def full(*_):
        raise OSError("No space left on device")

    monkeypatch.setattr(SegmentStore, "rebuild_fts", full)
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert result.exit_code == 1
    assert "Error: msgbatch_2 is sent, but captions.db cannot take it in" in result.output


@requires_ffmpeg
def test_three_unreadable_segments_leave_out_the_rest_of_their_video_only(
        tmp_path, synthetic_video, monkeypatch, api):
    _, _, folder = _five_segments(tmp_path, synthetic_video, "a.mp4", "b.mp4")
    read = batches.extract_stills

    def damaged(path, times, *args):
        if path.endswith("a.mp4") or times[0] < 1:
            raise RuntimeError("damaged")
        return read(path, times, *args)

    monkeypatch.setattr(batches, "extract_stills", damaged)
    result = _mm(monkeypatch, tmp_path, "caption", folder, "--batch")
    assert "'captioned': 4, 'reused': 0, 'errors': 4" in result.output
    assert "6 segment(s) got no caption" in result.output


@requires_ffmpeg
def test_a_video_that_cannot_be_read_leaves_the_others_their_captions(
        tmp_path, synthetic_video, monkeypatch, api):
    _add_first_video(synthetic_video)
    _indexed(tmp_path, synthetic_video)
    # Damaged on the disk, which changes neither its size nor its time.
    st = synthetic_video.stat()
    synthetic_video.write_bytes(bytes(st.st_size))
    os.utime(synthetic_video, ns=(st.st_atime_ns, st.st_mtime_ns))
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert "test_video.mp4: 00:00:00: ERROR:" in result.output
    assert "'captioned': 1" in result.output and "'errors': 2" in result.output


@requires_ffmpeg
def test_stills_that_cannot_be_read_cost_only_their_own_caption(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    read = batches.extract_stills

    def first_fails(path, times, *args):
        if times[0] < 1:
            raise RuntimeError("damaged")
        return read(path, times, *args)

    monkeypatch.setattr(batches, "extract_stills", first_fails)
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert "'captioned': 1" in result.output and "'errors': 1" in result.output


@requires_ffmpeg
def test_a_run_that_only_fetches_buys_nothing_and_names_what_it_leaves(
        tmp_path, synthetic_video, monkeypatch, api):
    _add_first_video(synthetic_video)
    _, store = _indexed(tmp_path, synthetic_video)
    api.ended = False
    api.answer = lambda n: _succeeded(CAPTION if n else "only the action")
    _left_on_the_way(monkeypatch, tmp_path, synthetic_video.parent)
    api.ended = True
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video, "--batch")
    assert "1 captions are stored with a part missing: the next run asks" in result.output
    assert result.exit_code == 0 and len(api.sent) == 3 and len(_fts(store, "vault")) == 2
    api.answer = lambda n: _succeeded(CAPTION)
    rest = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert "estimate: 1 captions" in rest.output and len(_fts(store, "vault")) == 3


@requires_ffmpeg
def test_captions_of_another_folder_are_fetched_and_said_to_wait(
        tmp_path, synthetic_video, monkeypatch, api):
    _add_first_video(synthetic_video)
    _indexed(tmp_path, synthetic_video)
    api.ended = False
    _left_on_the_way(monkeypatch, tmp_path, synthetic_video)
    api.ended = True
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.with_name("first.mp4"),
                 "--batch")
    assert result.exit_code == 0, result.output
    assert "2 of the captions belong to videos outside" in result.output


@requires_ffmpeg
def test_captions_of_a_video_that_was_replaced_meanwhile_send_nobody_elsewhere_only(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    api.ended = False
    _left_on_the_way(monkeypatch, tmp_path, synthetic_video)
    api.ended = True
    synthetic_video.write_bytes(synthetic_video.read_bytes() + b"more")
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert "or to a video that another file has replaced" in result.output, result.output


@requires_ffmpeg
def test_failed_captions_of_another_folder_are_not_said_to_have_an_older_one(
        tmp_path, synthetic_video, monkeypatch, api):
    _add_first_video(synthetic_video)
    _indexed(tmp_path, synthetic_video)
    api.ended, api.answer = False, lambda n: {"type": "canceled"}
    _left_on_the_way(monkeypatch, tmp_path, synthetic_video)
    api.ended, api.answer = True, lambda n: _succeeded(CAPTION)
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.with_name("first.mp4"),
                 "--batch")
    assert "2 of the failed captions belong to videos outside" in result.output
    assert result.exit_code == 1 and "captions that an earlier run sent failed" in result.output


@pytest.mark.parametrize("model", ["mock", "gpt-6-luna"])
def test_batches_need_a_claude_model(tmp_path, monkeypatch, model):
    result = _mm(monkeypatch, tmp_path, "caption", tmp_path, "--batch", "--model", model)
    assert result.exit_code == 2 and "--batch needs a Claude model" in result.output


def test_what_is_on_the_way_is_kept_by_caption_set(tmp_path, monkeypatch):
    monkeypatch.setattr(batches, "POLL_S", 0)
    cache = CaptionCache(tmp_path, "a")
    b = batches.Batches(cache)
    assert b.on_the_way() == {}
    cache.conn.executescript(batches._SCHEMA)
    with contextlib.closing(cache.conn), cache.conn:
        cache.conn.execute("INSERT INTO batched VALUES ('m', '0', 'a', 'v:0.0', 0, 8, 8, 'x', 'y', 0.1, 0)")
        assert b.on_the_way() == {"v:0.0": 8}
        assert batches.Batches(CaptionCache(tmp_path, "b")).on_the_way() == {}
        # A batch lost now is still charged to the run that sent it.
        b.backend, b.lost = types.SimpleNamespace(left_usd=lambda: 1.0), {"m": "gone"}
        b.sent_now = set()
        assert b._left() == 1.0
        b.sent_now = {"m"}
        assert b._left() == 0.9
        # What another run sends counts at once.
        cache.conn.commit()
        with contextlib.closing(sqlite3.connect(cache.path)) as other, other:
            other.execute("INSERT INTO batched VALUES ('n', '0', 'a', 'v:8.0', 8, 16, 8, 'x', 'y', 0.2, 0)")
        assert b._left() == pytest.approx(0.7)
        b.forget("n")
        assert b._left() == 0.9
        # Another run on the same data folder may fetch the batch first, before
        # this one learns that it has ended or after.
        for ended in (True, False):
            cache.conn.execute(
                "INSERT OR REPLACE INTO batched VALUES ('m', '0', 'a', 'v:0.0', 0, 8, 8, 'x', 'y', 0.1, 0)")
            b.buy(types.SimpleNamespace(
                name="m", unfilled=0, batch_ended=lambda batch: b.forget(batch) or ended), [], 1.0)
            assert b.on_the_way() == {} and not b.bought


@requires_ffmpeg
def test_an_index_can_run_while_a_batch_is_on_the_way_and_a_second_caption_cannot(
        tmp_path, synthetic_video, monkeypatch, api):
    _, store = _indexed(tmp_path, synthetic_video)
    api.ended = False
    data, seen = tmp_path / "data", {}

    def meanwhile(_):
        # Another window gives the first segment, whose caption is on the way, another end.
        seen["index"] = CliRunner().invoke(main, [
            "--data-dir", str(data), "index", str(synthetic_video.parent), "--backend", "mock",
            "--window", "4", "--stride", "4", "--no-asr", "--no-estimate", "--yes"])
        for args in ([], ["--batch"]):
            seen["caption", *args] = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, *args)
        api.ended = True
        seen["lock"] = Lock(data, "index")
        assert seen["lock"].take()

    monkeypatch.setattr(batches, "time", types.SimpleNamespace(sleep=meanwhile))
    # The index is taken when the captions are here: the run waits for it.
    monkeypatch.setattr(indexer, "time", types.SimpleNamespace(
        time=time.time, monotonic=time.monotonic, sleep=lambda _: seen["lock"].release()))
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert seen["index"].exit_code == 0, seen["index"].output
    for name in (("caption",), ("caption", "--batch")):
        assert seen[name].output.startswith("Error: another mm command is working on ")
    assert len(api.sent) == 2
    assert "they go into search once the other mm command" in result.output
    # The captions are of other time spans than the segments there are now.
    assert result.exit_code == 1 and "'captioned': 0" in result.output
    assert store.count() == 3 and not _fts(store, "vault")
    with contextlib.closing(sqlite3.connect(data / "captions.db")) as db:
        assert db.execute("SELECT count(DISTINCT id) FROM captions").fetchone()[0] == 2


def test_a_batch_that_brings_nothing_does_not_wait_for_a_running_index(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    other = Lock(tmp_path / "data", "index")

    def fails(*_, **__):
        assert other.take()
        raise RuntimeError("the batch is gone")

    def waits(_):
        raise AssertionError("waited")

    monkeypatch.setattr(batches.Batches, "buy", fails)
    monkeypatch.setattr(indexer, "time", types.SimpleNamespace(
        time=time.time, monotonic=time.monotonic, sleep=waits))
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    other.release()
    assert result.exit_code == 1 and "Error: the batch is gone" in result.output
