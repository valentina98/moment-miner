"""GPT models behind `mm caption`, `mm mark` and `mm search --rerank`. The real
OpenAI package talks to a local server."""

import types

import pytest

from moment_miner.captions import (
    GptCaptionBackend,
    MissingCaptionCredentials,
    ModelRefused,
    get_caption_backend,
    model_price,
)

from .conftest import requires_ffmpeg
from .test_captions import CAPTION, PAID, _api, _indexed, _mm, frames

KEY = {"OPENAI_API_KEY": "sk-test"}


def _answer(text, status="completed", why=None, output_tokens=100):
    return 200, {
        "id": "resp_1", "object": "response", "created_at": 0, "model": "gpt-6-luna",
        "status": status, "incomplete_details": {"reason": why} if why else None,
        "error": None, "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "output": [
            {"id": "rs_1", "type": "reasoning", "summary": []},
            {"id": "msg_1", "type": "message", "role": "assistant", "status": status,
             "content": [{"type": "output_text", "text": text, "annotations": []}]}],
        "usage": {"input_tokens": 3000, "output_tokens": output_tokens,
                  "total_tokens": 3000 + output_tokens,
                  "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                  "output_tokens_details": {"reasoning_tokens": 50}}}


def _refusal():
    status, body = _answer("")
    body["output"][1]["content"] = [{"type": "refusal", "refusal": "I can't help with that."}]
    return status, body


def _error(status, code, kind="invalid_request_error"):
    return status, {"error": {"message": "refused", "type": kind, "param": None, "code": code}}


def test_a_caption_is_asked_for_with_every_still_and_not_kept_by_openai():
    asked = []

    def create(**request):
        asked.append(request)
        return types.SimpleNamespace(
            status="completed", incomplete_details=None, output_text=f" {CAPTION}\n",
            usage=types.SimpleNamespace(input_tokens=3000, output_tokens=100))

    be = GptCaptionBackend("gpt-6-luna", client=types.SimpleNamespace(
        responses=types.SimpleNamespace(create=create)))
    assert be.caption(frames(2), span=8.0)["action"] == "kong vault"
    [request] = asked
    assert request["model"] == "gpt-6-luna" and request["store"] is False
    assert request["prompt_cache_options"] == {"mode": "explicit"}  # a write to the cache costs more
    assert request["service_tier"] == "default"  # the project's own can cost twice as much
    [message] = request["input"]
    *stills, text = message["content"]
    assert [s["type"] for s in stills] == ["input_image"] * 2
    assert all(s["image_url"].startswith("data:image/jpeg;base64,/9j/") for s in stills)
    assert text["type"] == "input_text" and "2" in text["text"]


def test_a_caption_costs_its_tokens(monkeypatch):
    be = get_caption_backend("gpt-6-luna", env=KEY, **PAID)
    with _api(monkeypatch, _answer(CAPTION)) as seen:
        assert be.caption(frames(1), 1.0)["who"] == "one person"
    assert seen == ["sk-test"]
    assert be.spent_usd == pytest.approx((3000 * 0.10 + 100 * 0.50) / 1e6)
    assert (be.input_tokens, be.output_tokens) == (3000, 100)


FILTERED, REFUSED = _answer("", "incomplete", "content_filter"), _refusal()


@pytest.mark.parametrize("reply, stops, message", [
    (_error(401, "invalid_api_key"), True, "refused OPENAI_API_KEY"),
    (_error(403, "unsupported_country_region_territory"), True, "refused OPENAI_API_KEY"),
    (_error(429, "credit_balance_exhausted"), True, "ran out"),
    (_error(429, "project_spend_limit_exceeded"), True, "ran out"),
    (_error(429, "a_new_code", "insufficient_quota"), True, "ran out"),
    (_error(429, "slow_down", "rate_limit_error"), False, "refused"),
    (_error(400, "invalid_image"), False, "refused"),
    (_answer("", "incomplete", "max_output_tokens"), False, "cut off at 8392 tokens"),
    (FILTERED, False, "no answer .content_filter."),
    (REFUSED, False, "no answer .a refusal"),
    ((200, dict(_answer("", "failed")[1], error={"code": "server_error", "message": "overloaded"})),
     False, "no answer .overloaded."),
    ((200, dict(_answer("", "failed")[1], output=[], usage=None)), False, "no answer .failed."),
])
def test_only_an_error_every_request_would_get_stops_a_run(monkeypatch, reply, stops, message):
    be = GptCaptionBackend("gpt-6-luna", env=KEY, **PAID)
    with _api(monkeypatch, reply), pytest.raises(Exception, match=message) as e:
        be.caption(frames(1), 1.0)
    assert isinstance(e.value, MissingCaptionCredentials) == stops
    assert isinstance(e.value, ModelRefused) == (reply in (FILTERED, REFUSED))


def test_a_missing_key_names_the_key_of_the_model():
    with pytest.raises(MissingCaptionCredentials, match="^no OPENAI_API_KEY"):
        GptCaptionBackend("gpt-6-luna", env={"ANTHROPIC_API_KEY": "sk"}, **PAID).preflight()
    with pytest.raises(MissingCaptionCredentials, match="^no ANTHROPIC_API_KEY.*gpt-6-luna"):
        get_caption_backend("claude-haiku-5-5", env=KEY, **PAID).preflight()


@pytest.mark.parametrize("key", ["sk-se\ncret", "sk-se cret", "\u201csk-secret\u201d", '"sk-secret"'])
def test_a_key_with_a_stray_character_is_named_and_not_shown(key):
    with pytest.raises(MissingCaptionCredentials, match="^OPENAI_API_KEY holds") as e:
        GptCaptionBackend("gpt-6-luna", env={"OPENAI_API_KEY": key}, **PAID).preflight()
    assert "cret" not in str(e.value)


def test_a_long_prompt_and_a_dated_model_have_their_price():
    assert model_price("gpt-6-luna", 272_000) == (0.10, 0.50)
    assert model_price("gpt-6-luna-2026-09-22", 272_001) == (0.20, 0.75)
    with pytest.raises(MissingCaptionCredentials, match="price of 'gpt-9' is not known"):
        GptCaptionBackend("gpt-9", env=KEY, **PAID).preflight()


@requires_ffmpeg
def test_captions_marks_and_reranking_run_with_only_an_openai_key(
        tmp_path, synthetic_video, monkeypatch):
    from click.testing import CliRunner

    from moment_miner.cli import main

    _indexed(tmp_path, synthetic_video)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    folder, gpt = synthetic_video.parent, ("--model", "gpt-6-luna")
    with _api(monkeypatch, _answer(CAPTION)) as seen:
        captions = _mm(monkeypatch, tmp_path, "caption", folder, *gpt)
    assert captions.exit_code == 0 and len(seen) == 2, captions.output
    with _api(monkeypatch, _answer("best 1-2")):
        marks = _mm(monkeypatch, tmp_path, "mark", folder, *gpt)
    assert marks.exit_code == 0 and "'errors': 0" in marks.output, marks.output

    monkeypatch.delenv("ANTHROPIC_API_KEY")

    def search(*args):
        return CliRunner().invoke(main, [
            "--data-dir", str(tmp_path / "data"), "search", "vault", "--backend", "mock",
            "-o", str(tmp_path / "out"), "--rerank", "--allow-paid", "--paid-budget-usd", "1",
            *args])

    with _api(monkeypatch, _answer("1")) as seen:
        found = search("--rerank-model", "gpt-6-luna")
    assert found.exit_code == 0 and seen == ["sk-test"], found.output
    assert "reranked by gpt-6-luna for $0.00" in found.stderr
    assert "not reranked: no ANTHROPIC_API_KEY" in search().stderr
    assert search("--rerank-model", "nope").exit_code == 2
