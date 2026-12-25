import json
import re
import subprocess
import tempfile
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from moment_miner.cli import main
from moment_miner.embeddings.mock import MockBackend
from moment_miner.rerank import rerank
from moment_miner.search import search
from moment_miner.store import SegmentStore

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


def test_a_clip_named_twice_counts_where_it_is_named_first():
    assert _order("{flour}, {oven}, {flour}", "bowl", "oven", "flour") == ["flour", "oven", "bowl"]


def test_an_explanation_below_the_answer_is_not_read():
    assert _order("{flour}, {flour}\n\nNot clip {bowl}.", "oven", "bowl", "flour") == [
        "flour", "oven", "bowl"]


@pytest.mark.parametrize("answer", ["none", "None of the {flour} clips.", "0, 99", ""])
def test_an_answer_that_names_no_clip_is_an_error(answer):
    with pytest.raises(RuntimeError, match="named none of the first 3 segments"):
        _order(answer, "oven", "bowl", "flour")


def test_the_clips_are_not_shown_in_the_order_of_the_search():
    model = Model("1")
    rerank("flour", _hits(*(f"clip{i:02}" for i in range(20))), model)
    shown = re.findall(r"clip\d\d", model.prompts[0])
    assert shown != sorted(shown) and len(shown) == 20


def test_only_the_first_twenty_hits_are_shown_and_none_is_lost():
    hits, model = _hits(*(f"clip{i:02}" for i in range(30))), Model("{clip19}")
    result = rerank("flour", hits, model)
    assert "clip19" in model.prompts[0] and "clip20" not in model.prompts[0]
    assert result[0]["text"] == "clip19"
    assert sorted(h["id"] for h in result) == sorted(h["id"] for h in hits)
    assert [h["score"] for h in result] == sorted((h["score"] for h in result), reverse=True)


def test_segments_are_reranked_before_overlapping_ones_are_merged():
    rows = [{"id": f"{v}{t}", "video_id": v, "path": v, "t0": t, "t1": t + 8, "text": text,
             "score": 0.0} for v, t, text in
            [("a", 0, "oven"), ("a", 4, "bowl"), ("b", 0, "sugar"), ("b", 4, "flour")]]
    seen = []

    def last_first(query, hits):
        seen.extend(h["text"] for h in hits)
        return hits[::-1]

    class Store:
        def search(self, *args, **kwargs):
            return rows

    hits = search("flour", MockBackend(), Store(), rerank=last_first)
    assert seen == ["oven", "bowl", "sugar", "flour"]
    assert [h["path"] for h in hits] == ["b", "a"]


class Api:
    """Stands in for the class anthropic.Anthropic and for its client."""

    def __init__(self, answer):
        self.model, self.options, self.messages = Model(answer), [], self

    def __call__(self, **options):
        self.options.append(options)
        return self

    def create(self, messages, max_tokens, **_):
        [part] = messages[0]["content"]
        return SimpleNamespace(
            stop_reason="end_turn", usage=SimpleNamespace(input_tokens=2000, output_tokens=400),
            content=[SimpleNamespace(type="text", text=self.model.ask([], part["text"], 0))])


@pytest.fixture
def world(tmp_path, synthetic_video, monkeypatch):
    """Two indexed videos. The one that a search puts second holds the word
    "flour", and nothing else holds a word."""
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=duration=10:size=320x240:rate=15", "-c:v", "libx264",
                    "-preset", "ultrafast", str(synthetic_video.with_name("other.mp4"))],
                   check=True)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    api = Api("{flour}")
    monkeypatch.setattr("anthropic.Anthropic", api)

    def mm(*args):
        result = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), *args,
                                           "--backend", "mock"])
        assert result.exit_code == 0, result.output
        return result

    def run(*args):
        result = mm("search", "test pattern", "--json", "-o", tempfile.mkdtemp(dir=tmp_path),
                    *args)
        return [h["path"] for h in json.loads(result.stdout)], result.stderr

    mm("index", str(synthetic_video.parent), "--no-asr")
    plain, _ = run()
    assert len(plain) == 2

    def speak():
        store = SegmentStore(tmp_path / "data", "mock")
        rows = [dict(r, text="flour") for r in store.segments() if r["path"] == plain[1]]
        store.set_texts(rows[:1])
        store.rebuild_fts()

    return SimpleNamespace(search=run, plain=plain, api=api, speak=speak)


PAID = ["--rerank", "--allow-paid", "--paid-budget-usd", "0.01"]


@requires_ffmpeg
def test_a_search_shows_the_hit_that_the_model_names_first(world):
    world.speak()
    assert world.search()[0] == world.plain and not world.api.options
    hits, notice = world.search(*PAID)
    assert hits == world.plain[::-1]
    assert "reranked by claude-haiku-5-5 for $0.00" in notice
    # One try of 15 s: the search's own hits wait behind it.
    [options] = world.api.options
    assert (options["timeout"], options["max_retries"]) == (15, 0)


@requires_ffmpeg
def test_a_search_that_cannot_rerank_says_why_and_keeps_its_order(world, monkeypatch):
    def refused(reason, *args):
        hits, notice = world.search(*args)
        assert hits == world.plain
        assert "not reranked: " in notice and reason in notice and "reranked by" not in notice
        return notice

    refused("no captions or speech are stored", *PAID)
    world.speak()
    refused("--allow-paid", "--rerank", "--paid-budget-usd", "0.01")
    refused("--paid-budget-usd", "--rerank", "--allow-paid")
    refused("--allow-paid", "--rerank", "--paid-budget-usd", "0.001")
    opus = ["--rerank", "--allow-paid", "--rerank-model", "claude-opus-5-6", "--paid-budget-usd"]
    refused("claude-opus-5-6 can cost $0.1639, over --paid-budget-usd 0.1638", *opus, "0.1638")
    assert not world.api.model.prompts

    world.api.model.answer = "none"
    assert "(cost up to $0.00" in refused("it answered 'none'", *PAID)
    refused("it answered 'none'", *opus, "0.1639")
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    refused("no ANTHROPIC_API_KEY", *PAID)
