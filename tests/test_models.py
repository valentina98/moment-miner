import click
import pytest
from click.testing import CliRunner

from moment_miner import models
from moment_miner.cli import main


def _models(monkeypatch, gb):
    monkeypatch.setattr(models, "memory_gb", lambda: gb)
    result = CliRunner().invoke(main, ["models"])
    assert result.exit_code == 0, result.output
    return dict(part.split(": ", 1) for part in result.output.split("\n\n"))


def test_too_little_memory_is_said_but_does_not_rule_a_model_out(monkeypatch):
    monkeypatch.setattr(models, "find_spec", lambda name: name)
    small = _models(monkeypatch, 2.0)
    for m in models.MODELS:
        if m.ram_gb:
            assert f"{m.ram_gb} GB of memory recommended" in small[m.step]
            assert "runs here: yes, with less memory than recommended" in small[m.step]
    large = _models(monkeypatch, 16.0)
    assert all(large[m.step].rstrip().endswith("runs here: yes")
               for m in models.MODELS if m.ram_gb)


def test_a_containers_memory_limit_counts_not_the_machines(monkeypatch, tmp_path):
    v2, v1 = tmp_path / "v2", tmp_path / "v1"
    monkeypatch.setattr(models, "CGROUP_LIMITS", (v2, v1))
    machine = models.memory_gb()
    v2.write_text("max\n")
    assert models.memory_gb() == machine
    v1.write_text(f"{2**29}\n")
    assert models.memory_gb() == 0.5


def test_a_missing_key_or_module_is_named(monkeypatch):
    monkeypatch.setattr(models, "find_spec", lambda name: None)
    monkeypatch.setenv("ANTHROPIC_API_KEY", " ")
    steps = _models(monkeypatch, 16.0)
    assert ("runs here: no, ANTHROPIC_API_KEY is not set (OPENAI_API_KEY does with "
            "--model gpt-6-luna, GEMINI_API_KEY with --model gemini-3.5-flash-lite); "
            "the Python module anthropic is not installed"
            in steps["captions"])
    assert "runs here: no, the Python module faster_whisper is not installed" in steps["speech"]

    monkeypatch.setattr(models, "find_spec", lambda name: name)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret-value")
    output = _models(monkeypatch, 16.0)["captions"]
    assert "runs here: yes" in output and "secret-value" not in output


@pytest.mark.parametrize("model", models.MODELS, ids=lambda m: m.step)
def test_the_model_listed_for_a_step_is_its_commands_default(model):
    _, command, option, name = model.option.split()
    params = {opt: p for p in main.commands[command].params
              if isinstance(p, click.Option) for opt in p.opts}
    assert params[option].default == name


def test_the_download_listed_is_the_one_the_step_loads():
    from moment_miner.embeddings.siglip import DEFAULT_MODEL

    embeddings, speech = (next(m for m in models.MODELS if m.step == s)
                          for s in ("embeddings", "speech"))
    assert embeddings.download[0] == DEFAULT_MODEL
    faster_whisper = pytest.importorskip("faster_whisper.utils")
    assert speech.download[0] == faster_whisper._MODELS["small"]
