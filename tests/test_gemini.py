"""Gemini models behind `mm caption`, `mm mark` and `mm search --rerank`. The real
OpenAI package talks to a local server in place of Google's address."""

import types

import pytest

from moment_miner.captions import (
    GeminiCaptionBackend,
    MissingCaptionCredentials,
    ModelRefused,
    get_caption_backend,
)

from .test_captions import CAPTION, PAID, _api, frames

KEY = {"GEMINI_API_KEY": "test-key"}
MODEL = "gemini-3.5-flash-lite"


@pytest.fixture(autouse=True)
def _local_address(monkeypatch):
    monkeypatch.setattr(GeminiCaptionBackend, "base_url", None)  # the one `_api` sets


def _answer(text, finish="stop", **usage):
    return 200, {
        "id": "1", "object": "chat.completion", "created": 0, "model": MODEL,
        "choices": [{"index": 0, "finish_reason": finish,
                     "message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 9000, "completion_tokens": 30, "total_tokens": 9430, **usage}}


def _error(status, message):
    # Google sends a list, where OpenAI sends the object alone.
    return status, [{"error": {"code": status, "message": message, "status": "INVALID_ARGUMENT"}}]


def test_a_caption_is_asked_for_with_every_still():
    asked = []

    def create(**request):
        asked.append(request)
        return types.SimpleNamespace(usage=None, choices=[types.SimpleNamespace(
            finish_reason="stop", message=types.SimpleNamespace(content=f" {CAPTION}\n"))])

    be = GeminiCaptionBackend(MODEL, client=types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create))))
    assert be.caption(frames(2), span=8.0)["action"] == "kong vault"
    [request] = asked
    # Google refuses a field it does not know, such as OpenAI's `store`.
    assert set(request) == {"model", "max_completion_tokens", "messages"}
    [message] = request["messages"]
    *stills, text = message["content"]
    assert [s["type"] for s in stills] == ["image_url"] * 2
    assert all(s["image_url"]["url"].startswith("data:image/jpeg;base64,/9j/") for s in stills)
    assert text["type"] == "text" and "2" in text["text"]


def test_thinking_is_paid_for_as_output(monkeypatch):
    be = get_caption_backend(MODEL, env=KEY, **PAID)
    with _api(monkeypatch, _answer(CAPTION)) as seen:
        assert be.caption(frames(1), 1.0)["who"] == "one person"
    assert seen == ["test-key"]
    assert (be.input_tokens, be.output_tokens) == (9000, 430)
    assert be.spent_usd == pytest.approx((9000 * 0.30 + 430 * 2.50) / 1e6)


STOPS, REFUSED, PASSES = MissingCaptionCredentials, ModelRefused, Exception


@pytest.mark.parametrize("reply, kind, message", [
    (_error(400, "Please pass a valid API key."), STOPS, "refused GEMINI_API_KEY .*valid API key"),
    (_error(400, "API key expired. Please renew the API key."), STOPS, "refused GEMINI_API_KEY"),
    (_error(403, "Your project has been denied access."), STOPS, "refused GEMINI_API_KEY"),
    (_error(402, "Your prepayment credits are depleted."), STOPS, "ran out"),
    (_error(429, "You exceeded your current quota.\n* Limit: 20"), PASSES, "429 - You .* quota. . Limit"),
    (_error(400, "Unable to process input image."), PASSES, "400 - Unable to process"),
    ((503, "no list"), PASSES, "503"),
    (_answer("", "length"), PASSES, "cut off at 8392 tokens"),
    (_answer("", "content_filter"), REFUSED, "no answer .content_filter."),
    (_answer(""), REFUSED, "no answer .stop."),
    ((200, dict(_answer("")[1], choices=[])), REFUSED, "no answer .refused."),
])
def test_only_an_error_every_request_would_get_stops_a_run(monkeypatch, reply, kind, message):
    be = GeminiCaptionBackend(MODEL, env=KEY, **PAID)
    with _api(monkeypatch, reply), pytest.raises(Exception, match=message) as e:
        be.caption(frames(1), 1.0)
    assert next(k for k in (STOPS, REFUSED, PASSES) if isinstance(e.value, k)) is kind


@pytest.mark.parametrize("usage, sent", [
    (None, 3360), ({}, 3360), ({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, 3360),
    ({"prompt_tokens": 9000, "completion_tokens": 30, "total_tokens": 0}, 9000)])
def test_a_reply_without_token_counts_is_paid_for_in_full(monkeypatch, usage, sent):
    be = get_caption_backend(MODEL, env=KEY, **PAID)
    status, body = _answer(CAPTION)
    with _api(monkeypatch, (status, {**body, "usage": usage})):
        assert be.caption(frames(2), 1.0)["who"] == "one person"
    assert be.spent_usd == pytest.approx((sent * 0.30 + be.max_tokens * 2.50) / 1e6)


def test_nothing_meant_for_openai_is_sent_to_google(monkeypatch):
    monkeypatch.setenv("OPENAI_ORG_ID", "org-1")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-1")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Gateway: secret")
    be = GeminiCaptionBackend(MODEL, env=KEY, **PAID)
    be.preflight()
    assert not {"secret", "org-1", "proj-1"} & set(be.client.default_headers.values())


def test_a_missing_key_names_the_key_of_the_model():
    with pytest.raises(MissingCaptionCredentials, match="^no GEMINI_API_KEY"):
        GeminiCaptionBackend(MODEL, env={"OPENAI_API_KEY": "sk"}, **PAID).preflight()
