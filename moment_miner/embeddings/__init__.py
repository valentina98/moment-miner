import click

from .base import EmbeddingBackend


def backend_class(name: str) -> type[EmbeddingBackend]:
    """The class alone, for its name and picture size: its weights take seconds to load."""
    if name == "mock":
        from .mock import MockBackend
        return MockBackend
    if name == "siglip":
        from .siglip import SiglipBackend
        return SiglipBackend
    if name == "gemma":
        from .gemma import GemmaBackend
        return GemmaBackend
    raise click.BadParameter(f"unknown embedding backend: {name!r} (available: gemma, mock, siglip)",
                             param_hint="--backend")


def get_backend(name: str, **kwargs) -> EmbeddingBackend:
    return backend_class(name)(**kwargs)
