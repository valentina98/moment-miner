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
    assert probe(str(synthetic_video))["pixel_aspect"] == 1.0
    assert abs(probe(str(portrait_video))["rotation"]) == 90


def test_stills_keep_the_shape_of_the_video_as_played():
    from moment_miner.frames import still_size

    def size(width, height, rotation=0, pixel_aspect=1.0):
        return still_size({"width": width, "height": height, "rotation": rotation,
                           "pixel_aspect": pixel_aspect}, 640, 360)

    assert size(3840, 2160) == size(3840, 2160, 180) == (640, 360)
    assert size(3840, 2160, 90) == size(3840, 2160, -90) == size(2160, 3840) == (360, 640)
    assert size(1440, 1080) == (480, 360)
    assert size(1080, 1080) == (360, 360)
    # HDV stores 16:9 in 1440 columns of wide pixels.
    assert size(1440, 1080, pixel_aspect=4 / 3) == (640, 360)
    # Only a quarter turn changes the shape; ffmpeg turns nothing else upright.
    assert size(3840, 2160, 1) == (640, 360)


def test_a_still_is_sent_at_most_640_px_on_its_long_side():
    import base64
    import io

    import numpy as np
    from PIL import Image

    from moment_miner.captions import _encode

    def sent(w, h):
        return Image.open(io.BytesIO(base64.standard_b64decode(
            _encode(np.zeros((h, w, 3), np.uint8))))).size

    assert sent(1280, 720) == (640, 360)
    assert sent(720, 1280) == (360, 640)
    assert sent(360, 640) == (360, 640)
