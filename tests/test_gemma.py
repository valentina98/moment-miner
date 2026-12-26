import numpy as np
import pytest

from moment_miner.embeddings.gemma import QUERY, GemmaBackend

torch = pytest.importorskip("torch")
Batch = pytest.importorskip("transformers").BatchEncoding


def _backend(tokens, real, asked):
    """A backend whose model answers `tokens`, of which only `real` count."""
    def processor(**inputs):
        asked.append(inputs)
        return Batch({"attention_mask": torch.tensor(real), "video_metadata": ["not for the model"]})

    def model(attention_mask):
        return type("Answer", (), {"last_hidden_state": torch.tensor(tokens, dtype=torch.bfloat16)})

    be = GemmaBackend.__new__(GemmaBackend)
    be._torch, be.device, be.processor, be.model = torch, "cpu", processor, model
    return be


def test_a_short_text_is_not_mixed_with_the_filling_beside_a_longer_one():
    asked = []
    be = _backend([[[3.0, 0.0], [3.0, 8.0]], [[0.0, 5.0], [99.0, 99.0]]], [[1, 1], [1, 0]], asked)
    vectors = be.embed_text(["a man jumps over a wall", "dog"])
    assert np.allclose(vectors, [[0.6, 0.8], [0.0, 1.0]]) and vectors.dtype == np.float32
    assert asked[0]["text"] == [QUERY + "a man jumps over a wall", QUERY + "dog"]


def test_the_frames_of_a_segment_are_read_as_one_video():
    asked, frames = [], np.zeros((8, 384, 683, 3), np.uint8)
    be = _backend([[[0.0, 2.0]]], [[1]], asked)
    assert be.embed_segment(frames).tolist() == [0.0, 1.0]
    [video] = asked[0]["videos"]
    assert [f.size for f in video] == [be.frame_size] * 8
    # Left on, the library would choose among the frames.
    assert asked[0]["do_sample_frames"] is False
