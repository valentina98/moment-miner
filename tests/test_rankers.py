import io
import json
import urllib.error
import urllib.request

import pytest

from moment_miner.rankers import get_ranker, ranker_names


def test_the_shipped_rankers_are_listed():
    assert {"mock", "laya", "jev"} <= set(ranker_names())


def test_mock_scores_by_word_overlap():
    r = get_ranker("mock")
    assert r.score("pull ups", ["pull ups on bar", "vault over rail"]) == [1.0, 0.0]
    # Punctuation is not part of a word; a hyphenated word counts as its parts.
    assert r.score("concrete wall", ["wooden plank, concrete wall, trees"]) == [1.0]
    assert r.score("Pull-ups", ["pull-up on bar", "pull ups."]) == [0.5, 1.0]
    assert r.score("?!", ["pull-up on bar"]) == [0.0]


def test_top_reads_the_axis_it_is_given():
    r = get_ranker("mock")
    rows = [{"action": "vault over rail", "scene": "a park"},
            {"action": "pull up", "scene": "vault street"}]
    assert r.top("vault", rows, k=1, axis="action")[0]["action"] == "vault over rail"
    assert r.top("vault", rows, k=1, axis="scene")[0]["scene"] == "vault street"


def _probe(tmp_path, *options):
    from click.testing import CliRunner

    from moment_miner.captions import CaptionCache
    from moment_miner.cli import main

    cache = CaptionCache(tmp_path / "data")
    for t0 in (0.0, 4.0):
        cache.put(f"v:{t0}", t0, t0 + 8.0, {"action": "vault over wall"}, "mock")
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("a vault\na flip\n")
    result = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "probe", str(prompts),
                                       "--captions", "default", *options])
    assert result.exception is None or isinstance(result.exception, SystemExit), result.exception
    return result


@pytest.fixture
def jev(monkeypatch):
    """The hosted model: records each request and bills a million tokens for it."""
    sent = []

    def fake_urlopen(req, timeout):
        sent.append(json.loads(req.data))
        return io.BytesIO(b'{"answers": {"q0": {"noul": 0.8}}, "usage": {"input_tokens": 1000000}}')

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("TYPESAFE_API_KEY", "test")
    return sent


def test_jev_names_the_model_it_asks_and_counts_the_cost(jev):
    r = get_ranker("jev", allow_paid=True, paid_budget_usd=1)
    assert r.score("a vault", ["vault over wall"]) == [0.8]
    assert [s["model"] for s in jev] == ["jev-latest"]
    assert r.spent_usd == 0.042


def test_jev_sends_nothing_without_a_key(tmp_path, jev, monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY")
    result = _probe(tmp_path, "--ranker", "jev", "--allow-paid", "--paid-budget-usd", "1")
    assert result.exit_code == 1 and "Error: TYPESAFE_API_KEY is not set" in result.output
    assert jev == []


def test_jev_does_not_show_a_key_with_a_stray_character(tmp_path, jev, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "sk-se\ncret")
    result = _probe(tmp_path, "--ranker", "jev", "--allow-paid", "--paid-budget-usd", "1")
    assert result.exit_code == 1 and "Error: TYPESAFE_API_KEY holds a space" in result.output
    assert "cret" not in result.output and jev == []


@pytest.mark.parametrize("options", [[], ["--allow-paid"], ["--paid-budget-usd", "1"],
                                     ["--allow-paid", "--paid-budget-usd", "0"]])
def test_jev_sends_nothing_without_leave_and_a_budget(tmp_path, jev, options):
    result = _probe(tmp_path, "--ranker", "jev", *options)
    assert result.exit_code == 1
    assert "needs --allow-paid AND a --paid-budget-usd above 0" in result.output
    assert jev == []


def test_jev_stops_at_the_budget(tmp_path, jev):
    """Two prompts over two segments are four requests; the third reaches it."""
    result = _probe(tmp_path, "--ranker", "jev", "--allow-paid", "--paid-budget-usd", "0.126", "--yes")
    assert result.exit_code == 1 and len(jev) == 3
    assert "Error: --paid-budget-usd 0.126 is reached: this run spent $0.126000" in result.output


def test_a_probe_within_the_budget_says_what_it_spent(tmp_path, jev):
    result = _probe(tmp_path, "--ranker", "jev", "--allow-paid", "--paid-budget-usd", "1", "--yes")
    assert result.exit_code == 0 and len(jev) == 4
    assert "estimate: 4 requests to Jev: cost not known" in result.output
    assert result.output.endswith("spent: $0.168000\n")
    # Not answered: nothing more is sent.
    asked = _probe(tmp_path, "--ranker", "jev", "--allow-paid", "--paid-budget-usd", "1")
    assert "estimate: 4 requests to Jev: about $0.17" in asked.output
    assert asked.exit_code == 1 and len(jev) == 4


def test_a_local_ranker_asks_for_no_budget_and_reports_no_cost(tmp_path, jev):
    result = _probe(tmp_path, "--ranker", "mock")
    assert result.exit_code == 0 and jev == []
    assert "a vault" in result.output and "spent" not in result.output


def test_a_request_that_fails_ends_in_one_line_with_the_amount_spent(tmp_path, jev, monkeypatch):
    answer = urllib.request.urlopen

    def refuse_the_third(req, timeout):
        if len(jev) == 2:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, None)
        return answer(req, timeout)

    monkeypatch.setattr(urllib.request, "urlopen", refuse_the_third)
    result = _probe(tmp_path, "--ranker", "jev", "--allow-paid", "--paid-budget-usd", "1", "--yes")
    assert result.exit_code == 1
    assert result.output.endswith("spent: $0.084000\nError: HTTP Error 429: Too Many Requests\n")
    # The next estimate counts the two that were answered, not the whole prompt.
    again = _probe(tmp_path, "--ranker", "jev", "--allow-paid", "--paid-budget-usd", "1")
    assert "estimate: 4 requests to Jev: about $0.17" in again.output


@pytest.mark.parametrize("usage", ["", ', "usage": null', ', "usage": {"input_tokens": null}'])
def test_a_reply_without_a_token_count_still_counts(jev, monkeypatch, usage):
    sent = []

    def answer(req, timeout):
        sent.append(len(req.data))
        return io.BytesIO(('{"answers": {"q0": {"noul": 0.8}}' + usage + "}").encode())

    monkeypatch.setattr(urllib.request, "urlopen", answer)
    r = get_ranker("jev", allow_paid=True, paid_budget_usd=1)
    assert r.score("a vault", ["vault over wall"]) == [0.8]
    assert r.spent_usd == round(sent[0] * 0.042 / 1e6, 10) > 0


@pytest.mark.parametrize("body", [b"<html>busy</html>", b'{"answers": {"q0"'])
def test_a_reply_that_cannot_be_read_ends_in_one_line_and_still_counts(tmp_path, jev, monkeypatch, body):
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout: io.BytesIO(body))
    result = _probe(tmp_path, "--ranker", "jev", "--allow-paid", "--paid-budget-usd", "1", "--yes")
    assert result.exit_code == 1
    assert "spent: $0.0000" in result.output and "spent: $0.000000" not in result.output
    assert result.output.splitlines()[-1].startswith("Error: Jev's reply cannot be read (")


def test_a_row_without_the_axis_is_neither_ranked_nor_paid_for(jev):
    r = get_ranker("jev", allow_paid=True, paid_budget_usd=1)
    rows = [{"id": "a", "move": ""}, {"id": "b", "move": "kong vault"}, {"id": "c"}]
    assert [h["id"] for h in r.top("a vault", rows, axis="move")] == ["b"]
    assert len(jev) == 1


@pytest.mark.parametrize("answers", [b"null", b"{}", b'{"q0": null}', b'{"q0": {"noul": null}}'])
def test_a_reply_without_a_score_is_an_error_not_a_miss(jev, monkeypatch, answers):
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout: io.BytesIO(
        b'{"answers": ' + answers + b', "usage": {"input_tokens": 3}}'))
    r = get_ranker("jev", allow_paid=True, paid_budget_usd=1)
    with pytest.raises(RuntimeError, match="Jev's reply has no score for 'a vault'"):
        r.score("a vault", ["vault over wall"])


def test_a_probe_without_an_index_names_the_indexes_there_are(tmp_path):
    from click.testing import CliRunner

    from moment_miner.captions import CaptionCache
    from moment_miner.cli import main

    prompts = tmp_path / "prompts.txt"
    prompts.write_text("a vault\n")
    CaptionCache(tmp_path).put("a:0.0", 0.0, 8.0, {"action": "a vault"}, "m")
    probe = ["--data-dir", str(tmp_path), "probe", str(prompts)]
    result = CliRunner().invoke(main, probe)
    assert result.exit_code == 1 and "no index for backend 'segments_siglip'" in result.output
    # A named set is read whole, and only its video names come from the index.
    assert "a vault" in CliRunner().invoke(main, [*probe, "--captions", "default"]).output


def test_a_probe_reads_the_whole_captions_of_the_segments_in_the_index(tmp_path):
    from click.testing import CliRunner

    from moment_miner.captions import CaptionCache
    from moment_miner.cli import main
    from moment_miner.store import SegmentStore

    SegmentStore(tmp_path, "siglip").add([{
        "id": "v:0.0", "video_id": "v", "path": "/v/a.mp4", "t0": 0.0, "t1": 8.0, "text": "",
        "vector": [1.0], "motion": 1.0}])
    # The video `gone` was captioned and has left the index since.
    for video in ("v", "gone"):
        CaptionCache(tmp_path).put(f"{video}:0.0", 0.0, 8.0, {
            "action": "kong vault", "who": "one person", "scene": "park", "light": "sunny",
            "things": "rail"}, "mock")
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("vault park\n")
    result = CliRunner().invoke(main, ["--data-dir", str(tmp_path), "probe", str(prompts)])
    assert "1.000  a.mp4" in result.output, result.output
    assert result.output.count("kong vault, one person, park, sunny, rail") == 1


def test_a_line_end_after_the_key_is_not_sent(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "secret\n")
    assert get_ranker("jev")._key == "secret"
