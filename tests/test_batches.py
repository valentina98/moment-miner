import contextlib
import http.server
import json
import sqlite3
import threading
import types

import pytest

from moment_miner import batches
from moment_miner.captions import CaptionCache

from .conftest import requires_ffmpeg
from .test_captions import CAPTION, _add_first_video, _bought, _fts, _indexed, _mm

class Api:
    """A local stand-in for the batch endpoints. `answer(n)` gives the result of
    the n-th request sent, `ended` says whether batches have ended."""

    def __init__(self):
        self.batches, self.sent, self.deleted = {}, [], []
        self.answer = lambda n: _succeeded(CAPTION)
        self.ended = True
        self.create_status = []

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
        return 200, self.state(batch, "ended" if self.ended else "in_progress")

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
    with monkeypatch.context() as m:
        _stopped(m)
        stopped = _mm(m, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert stopped.exit_code == 1
    assert ("2 captions are on the way in 1 batch(es) and will be paid for: the same command "
            "fetches them") in stopped.output
    with contextlib.closing(sqlite3.connect(tmp_path / "data" / "captions.db")) as db, db:
        db.execute("UPDATE batched SET t1 = t1 - 4")
        db.commit()
        other = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
        db.execute("UPDATE batched SET t1 = t1 + 4")
    assert "for segments of another length are on the way" in other.output
    plain = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent)
    assert plain.exit_code == 1
    assert plain.output.endswith("Error: 2 captions of set 'default' are on the way and will be "
                                 "paid for: --batch fetches them.\n")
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
def test_a_caption_that_fails_twice_is_an_error_and_the_next_run_buys_it(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    broken = {"type": "errored", "error": {"type": "error", "error": {
        "type": "invalid_request_error", "message": "Could not process image"}}}
    api.answer = lambda n: _succeeded(CAPTION) if n in (1, 3) else broken
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert "ERROR: 1 caption(s) not made: Could not process image" in result.output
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
    api.create_status = [529, 429]
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert result.exit_code == 0, result.output
    assert len(api.sent) == 2


@requires_ffmpeg
def test_a_batch_the_key_cannot_see_is_given_up_only_with_force(
        tmp_path, synthetic_video, monkeypatch, api):
    _indexed(tmp_path, synthetic_video)
    api.ended = False
    with monkeypatch.context() as m:
        _stopped(m)
        _mm(m, tmp_path, "caption", synthetic_video.parent, "--batch")
    api.batches.clear()
    api.ended = True
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert result.exit_code == 1
    assert "Error: msgbatch_1 cannot be read (this API key cannot see it)" in result.output
    forced = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch", "--force")
    assert "msgbatch_1 cannot be read (this API key cannot see it): given up" in forced.output
    assert forced.exit_code == 0, forced.output


@requires_ffmpeg
def test_a_video_that_cannot_be_read_leaves_the_others_their_captions(
        tmp_path, synthetic_video, monkeypatch, api):
    _add_first_video(synthetic_video)
    _indexed(tmp_path, synthetic_video)
    synthetic_video.write_bytes(b"not a video")
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert "test_video.mp4: ERROR:" in result.output
    assert "'captioned': 1" in result.output and "'errors': 1" in result.output


def test_batches_need_a_claude_model(tmp_path, monkeypatch):
    result = _mm(monkeypatch, tmp_path, "caption", tmp_path, "--batch", "--model", "mock")
    assert result.exit_code == 2 and "--batch needs a Claude model" in result.output


def test_what_is_on_the_way_is_kept_by_caption_set(tmp_path):
    cache = CaptionCache(tmp_path, "a")
    b = batches.Batches(cache)
    with contextlib.closing(cache.conn), cache.conn:
        cache.conn.execute("INSERT INTO batched VALUES ('m', '0', 'a', 'v:0.0', 0, 8, 8, 'x', 'y', 0.1)")
        assert b.on_the_way() == {"v:0.0": 8}
        assert batches.Batches(CaptionCache(tmp_path, "b")).on_the_way() == {}
