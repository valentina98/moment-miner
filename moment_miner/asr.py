import functools

import numpy as np

from . import ffbin
from .probe import KEEP_JUMPS, past_damage, probe, time_jumps


@functools.lru_cache(maxsize=1)
def _model(model_size: str, device: str):
    from faster_whisper import WhisperModel

    return WhisperModel(model_size, device=device, compute_type="auto")


def languages() -> tuple[str, ...]:
    """The codes Whisper takes."""
    from faster_whisper.tokenizer import _LANGUAGE_CODES

    return _LANGUAGE_CODES


def _sound(path: str) -> np.ndarray:
    """The first sound track as Whisper takes it, with silence where the file has no sound, so
    that all of it lies at its own time. Whisper's own reader joins what it can read: what is
    said after a damaged place would come too early, or not at all."""
    source = probe(path)
    keep, late = [], 0.0
    if source["container"] in ("mpegts", "mpeg"):
        keep = KEEP_JUMPS if time_jumps(path, source)[2] else []
        # When only the sound is read, ffmpeg counts such a file from where the sound starts.
        late = source["audio_start"] - source["start_time"]
    read = ffbin.run(
        [ffbin.ffmpeg_exe(), "-v", "error", *keep, *past_damage(path), "-i", path, "-map", "0:a:0",
         "-af", f"asetpts=PTS+{late:.6f}/TB,aresample=async=1:first_pts=0",
         # shortcut: what is said after a wrong time in an MP4 or MKV is lost, until one turns up.
         "-t", str(source["duration"]), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
        decodes_s=source["duration"], capture_output=True)
    ffbin.check_not_killed(read.args[0], read.returncode)
    # ffmpeg calls it a success when a drive fails in the middle of the file.
    if not read.stdout or b"Error during demuxing" in read.stderr:
        raise RuntimeError("its sound cannot be read, or not to the end")
    return np.frombuffer(read.stdout, np.int16).astype(np.float32) / 32768


def transcribe(
    path: str, model_size: str = "small", device: str = "auto", language: str | None = None
) -> list[tuple[float, float, str]]:
    """Without `language`, Whisper guesses one for the whole file."""
    from faster_whisper.transcribe import get_compression_ratio

    # temperature: a second try at 0.2 can find words where the first only repeats
    # itself. Whisper's own four further tries take minutes on noise and found none.
    segments, _info = _model(model_size, device).transcribe(
        _sound(path), vad_filter=True, condition_on_previous_text=False, language=language,
        temperature=[0.0, 0.2],
    )
    # Whisper hallucinates captions on music/ambient sound; keep them out
    # of the searchable transcript. In noise, or in the wrong language, it also
    # repeats one word to the end of its 30 s: such lines compress 12 times and
    # more, 15 real shouts of "come on" in a row 7 times. `s.compression_ratio`
    # is that of all lines in these 30 s, and real ones can stand beside a loop.
    return [
        (s.start, s.end, s.text)
        for s in segments
        if s.no_speech_prob < 0.66 and s.avg_logprob > -1.0
        and get_compression_ratio(s.text) < 10
    ]
