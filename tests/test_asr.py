from types import SimpleNamespace

import pytest

from moment_miner import asr


def _segment(text, no_speech=0.1, logprob=-0.5):
    return SimpleNamespace(start=0.0, end=2.0, text=text, no_speech_prob=no_speech,
                           avg_logprob=logprob, compression_ratio=24.9)


@pytest.mark.parametrize("language", [None, "bg"])
def test_uncertain_and_endlessly_repeated_lines_are_dropped(monkeypatch, language):
    pytest.importorskip("faster_whisper")

    class Whisper:
        def transcribe(self, path, **options):
            self.options = options
            return iter([_segment("Come on! " * 15), _segment("music", no_speech=0.7),
                         _segment("mumble", logprob=-1.2), _segment("boj " * 100)]), None

    model = Whisper()
    monkeypatch.setattr(asr, "_model", lambda *_: model)
    assert asr.transcribe("a.mp4", language=language) == [(0.0, 2.0, "Come on! " * 15)]
    assert model.options["language"] == language
