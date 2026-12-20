from moment_miner.probe import probe

from .conftest import requires_ffmpeg


@requires_ffmpeg
def test_probe_reports_shot_at_when_the_container_has_it(synthetic_video):
    # Absent in a synthesised file; the key is always present so callers need
    # no special case for an older probe result.
    assert "shot_at" in probe(str(synthetic_video))


@requires_ffmpeg
def test_a_still_keeps_its_shape_and_only_a_large_one_shrinks(synthetic_video, portrait_video):
    from moment_miner.frames import extract_stills

    # The fixture is 320x240; the portrait one plays back 240x320.
    assert extract_stills(str(synthetic_video), [0.5], 640).shape == (1, 240, 320, 3)
    assert extract_stills(str(synthetic_video), [0.5], 160).shape == (1, 120, 160, 3)
    assert extract_stills(str(portrait_video), [0.5], 160).shape == (1, 160, 120, 3)
    assert extract_stills(str(synthetic_video), [999.0], 640).shape[0] == 0
