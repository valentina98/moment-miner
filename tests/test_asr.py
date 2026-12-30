import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from moment_miner import asr

from .conftest import requires_ffmpeg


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
    monkeypatch.setattr(asr, "_sound", lambda path: np.zeros(16000, np.float32))
    assert asr.transcribe("a.mp4", language=language) == [(0.0, 2.0, "Come on! " * 15)]
    assert model.options["language"] == language


def test_sound_that_a_failing_drive_cuts_short_is_not_taken_for_all_of_it(monkeypatch):
    monkeypatch.setattr(asr, "probe", lambda path: {"container": "mov,mp4", "duration": 60.0})
    monkeypatch.setattr(asr, "past_damage", lambda path: [])
    # What ffmpeg says, and that it calls this a success, was seen with a connection that broke.
    monkeypatch.setattr(asr.ffbin, "run", lambda cmd, **_: subprocess.CompletedProcess(
        cmd, 0, bytes(32000), b"[in#0/mov,mp4] Error during demuxing: Input/output error\n"))
    with pytest.raises(RuntimeError, match="not to the end"):
        asr._sound("a.mp4")


@requires_ffmpeg
@pytest.mark.parametrize("damaged", [False, True])
@pytest.mark.parametrize("suffix", [".mp4", ".mkv", ".ts", ".mpg"])
def test_what_is_said_behind_a_damaged_place_keeps_its_time(tmp_path, suffix, damaged):
    video = tmp_path / f"a{suffix}"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=duration=40:size=320x240:rate=25",
                    "-f", "lavfi", "-i", "aevalsrc=sin(5000*t)*between(t\\,35\\,36):duration=40",
                    "-c:v", "mpeg2video", "-q:v", "4", "-c:a", "mp2", "-g", "50", str(video)], check=True)
    if damaged:
        data = bytearray(video.read_bytes())
        a, b = int(len(data) * 0.3), int(len(data) * 0.7)
        data[a:b] = bytes(b - a)
        video.write_bytes(data)
    sound = asr._sound(str(video))
    loud = np.flatnonzero(np.abs(sound) > 0.3) / 16000
    assert len(sound) / 16000 == pytest.approx(40, abs=0.2)
    assert (loud[0], loud[-1]) == pytest.approx((35, 36), abs=0.1)


@requires_ffmpeg
@pytest.mark.parametrize("late, heard", [(5, "1"), (0, "not(between(t,8,28))")], ids=["starts late", "pauses"])
@pytest.mark.parametrize("suffix", [".mp4", ".mkv", ".ts", ".mpg"])
def test_what_is_said_after_silence_that_the_file_leaves_out_keeps_its_time(tmp_path, suffix, late, heard):
    video = tmp_path / f"a{suffix}"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=duration=40:size=160x120:rate=25",
                    "-itsoffset", str(late), "-f", "lavfi", "-i",
                    f"aevalsrc=sin(5000*t)*between(t\\,{35 - late}\\,{36 - late}):duration={40 - late}",
                    "-af", f"aselect='{heard}'", "-c:v", "mpeg2video", "-q:v", "4", "-c:a", "mp2", str(video)],
                   check=True)
    sound = asr._sound(str(video))
    loud = np.flatnonzero(np.abs(sound) > 0.3) / 16000
    assert len(sound) / 16000 == pytest.approx(40, abs=0.2)
    assert (loud[0], loud[-1]) == pytest.approx((35, 36), abs=0.1)
