import numpy as np

from .base import EmbeddingBackend, from_cache_or_hub

DEFAULT_MODEL = "google/embeddinggemma-2"
# How the model was trained to be asked for something, see its model card.
QUERY = "task: search result | query: "


class GemmaBackend(EmbeddingBackend):
    """EmbeddingGemma 2, which reads the frames of a segment together, as one
    video. Averaged frame by frame, it finds no more than SigLIP2.

    Meant for a graphics card: on a CPU a segment takes minutes.
    """

    name = "gemma"
    dim = 768
    frame_size = 683, 384

    def __init__(self, model_id: str = DEFAULT_MODEL, device: str | None = None):
        import torch
        from transformers import AutoConfig, AutoModel, AutoProcessor

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        def load(local):
            processor = AutoProcessor.from_pretrained(model_id, local_files_only=local)
            config = AutoConfig.from_pretrained(model_id, local_files_only=local)
            config.audio_config = None  # Nothing here is embedded by its sound.
            return processor, AutoModel.from_pretrained(
                model_id, config=config, local_files_only=local,
                dtype=torch.bfloat16 if self.device == "cuda" else torch.float32)

        self.processor, model = from_cache_or_hub(load)
        self.model = model.eval().to(self.device)

    def embed_text(self, texts: list[str]) -> np.ndarray:
        return self._embed(text=[QUERY + t for t in texts])

    def embed_frames(self, frames: np.ndarray) -> np.ndarray:
        from PIL import Image

        # One at a time: a frame is up to 280 tokens, and `mm locate` sends 64.
        return np.concatenate([self._embed(images=[[Image.fromarray(f)]]) for f in frames])

    def embed_segment(self, frames: np.ndarray) -> np.ndarray:
        from PIL import Image

        return self._embed(videos=[[Image.fromarray(f) for f in frames]],
                           do_sample_frames=False)[0]

    def _embed(self, **inputs) -> np.ndarray:
        inputs = self.processor(**inputs, padding=True, return_tensors="pt")
        inputs.pop("video_metadata", None)
        inputs = inputs.to(self.device)
        with self._torch.inference_mode():
            tokens = self.model(**inputs).last_hidden_state.float()
        real = inputs["attention_mask"][..., None]
        mean = ((tokens * real).sum(1) / real.sum(1)).cpu().numpy()
        return mean / np.linalg.norm(mean, axis=-1, keepdims=True)
