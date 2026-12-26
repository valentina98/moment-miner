import click

from .base import EmbeddingBackend


def get_backend(name: str, **kwargs) -> EmbeddingBackend:
    if name == "mock":
        from .mock import MockBackend
        return MockBackend()
    if name == "siglip":
        from .siglip import SiglipBackend
        return SiglipBackend(**kwargs)
    if name == "gemma":
        from .gemma import GemmaBackend
        return GemmaBackend(**kwargs)
    raise click.BadParameter(f"unknown embedding backend: {name!r} (available: gemma, mock, siglip)",
                             param_hint="--backend")
