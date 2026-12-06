from moment_miner.probe import probe

from .conftest import requires_ffmpeg


@requires_ffmpeg
def test_probe_reports_shot_at_when_the_container_has_it(synthetic_video):
    # Absent in a synthesised file; the key is always present so callers need
    # no special case for an older probe result.
    assert "shot_at" in probe(str(synthetic_video))


@requires_ffmpeg
def test_probe_reports_a_turned_camera(synthetic_video, portrait_video):
    assert probe(str(synthetic_video))["rotation"] == 0
    assert abs(probe(str(portrait_video))["rotation"]) == 90


def test_stills_keep_the_shape_of_the_video_as_played():
    from moment_miner.frames import still_size

    def size(width, height, rotation=0):
        return still_size({"width": width, "height": height, "rotation": rotation}, 640, 360)

    assert size(3840, 2160) == (640, 360)
    assert size(3840, 2160, 90) == size(3840, 2160, -90) == size(2160, 3840) == (360, 640)
    assert size(1440, 1080) == (480, 360)
    assert size(1080, 1080) == (360, 360)
