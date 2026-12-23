import json
import re
import tempfile

import pytest
from click.testing import CliRunner

from moment_miner import captions
from moment_miner.cli import main
from moment_miner.rerank import rerank

from .conftest import requires_ffmpeg


class Model:
    """Answers with `answer`, in which `{word}` stands for the number of the
    clip whose text holds that word."""

    spent_usd = 0.0005

    def __init__(self, answer):
        self.answer, self.prompts = answer, []

    def preflight(self):
        pass

    def ask(self, images, text, max_tokens):
        self.prompts.append(text)
        clips = re.findall(r"^Clip (\d+): (.*)$", text, re.M)
        return re.sub(r"\{(\w+)\}", lambda m: next(n for n, t in clips if m[1] in t), self.answer)


def _hits(*texts):
    return [{"id": str(i), "text": t, "score": 1 / (60 + i)} for i, t in enumerate(texts)]


def _order(answer, *texts):
    return [h["text"] for h in rerank("flour", _hits(*texts), Model(answer))]


def test_the_clips_the_model_names_move_up_best_first():
    assert _order("{flour}, {bowl}", "oven", "bowl", "sugar", "flour") == [
        "bowl", "flour", "oven", "sugar"]
    assert _order("{flour}", "oven", "bowl", "sugar", "flour") == ["flour", "oven", "bowl", "sugar"]


@pytest.mark.parametrize("answer", [
    "none", "none\n\nClip {flour} is close, but no.", "None of the {flour} clips.", "0, 99", ""])
def test_an_answer_that_names_no_clip_keeps_the_order(answer):
    assert _order(answer, "oven", "bowl", "flour") == ["oven", "bowl", "flour"]


def test_only_the_first_twenty_hits_are_shown_and_none_is_lost():
    hits, model = _hits(*(f"clip{i:02}" for i in range(30))), Model("{clip19}")
    result = rerank("flour", hits, model)
    assert "clip19" in model.prompts[0] and "clip20" not in model.prompts[0]
    assert result[0]["text"] == "clip19"
    assert sorted(h["id"] for h in result) == sorted(h["id"] for h in hits)
    assert [h["score"] for h in result] == sorted((h["score"] for h in result), reverse=True)


def _search(world, *args):
    result = CliRunner().invoke(main, ["--data-dir", str(world), "search", "test pattern",
                                       "--backend", "mock", "--json",
                                       "-o", tempfile.mkdtemp(dir=world.parent), *args])
    assert result.exit_code == 0, result.output
    return [h["path"] for h in json.loads(result.stdout)], result.stderr


@pytest.fixture
def world(tmp_path, synthetic_video):
    data = tmp_path / "data"
    result = CliRunner().invoke(main, ["--data-dir", str(data), "index",
                                       str(synthetic_video.parent), "--backend", "mock",
                                       "--no-asr"])
    assert result.exit_code == 0, result.output
    return data, synthetic_video.parent


@requires_ffmpeg
def test_a_search_that_cannot_rerank_says_why_and_keeps_its_order(world, monkeypatch):
    data, videos = world
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    plain, _ = _search(data)
    hits, notice = _search(data, "--rerank")
    assert hits == plain and "not reranked: no captions or speech are stored" in notice

    CliRunner().invoke(main, ["--data-dir", str(data), "caption", str(videos), "--model", "mock",
                              "--backend", "mock"])
    hits, notice = _search(data, "--rerank")
    assert hits == plain and "not reranked: " in notice and "ANTHROPIC_API_KEY" in notice


@requires_ffmpeg
def test_a_search_reranks_the_stored_captions(world, monkeypatch):
    data, videos = world
    CliRunner().invoke(main, ["--data-dir", str(data), "caption", str(videos), "--model", "mock",
                              "--backend", "mock"])
    model = Model("1")
    monkeypatch.setattr(captions, "get_caption_backend", lambda name, **kwargs: model)
    _, notice = _search(data, "--rerank")
    assert "reranked by claude-haiku-5-5 for $0.0005" in notice
    assert "mock caption" in model.prompts[0] and '"test pattern"' in model.prompts[0]
    _search(data)
    assert len(model.prompts) == 1

    def cut_off(*_):
        raise RuntimeError("the reply was cut off")

    model.ask = cut_off
    _, notice = _search(data, "--rerank")
    assert "not reranked: the reply was cut off (cost up to $0.0005)" in notice
