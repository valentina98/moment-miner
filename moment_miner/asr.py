import functools


@functools.lru_cache(maxsize=1)
def _model(model_size: str, device: str):
    from faster_whisper import WhisperModel

    return WhisperModel(model_size, device=device, compute_type="auto")


def languages() -> tuple[str, ...]:
    """The codes Whisper takes."""
    from faster_whisper.tokenizer import _LANGUAGE_CODES

    return _LANGUAGE_CODES


def transcribe(
    path: str, model_size: str = "small", device: str = "auto", language: str | None = None
) -> list[tuple[float, float, str]]:
    """Without `language`, Whisper guesses one for the whole file."""
    from faster_whisper.transcribe import get_compression_ratio

    # temperature: a second try at 0.2 can find words where the first only repeats
    # itself. Whisper's own four further tries take minutes on noise and found none.
    segments, _info = _model(model_size, device).transcribe(
        path, vad_filter=True, condition_on_previous_text=False, language=language,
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
