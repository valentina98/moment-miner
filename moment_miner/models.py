"""The default model of each step, and whether this machine can run it."""

import ctypes
import os
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

GIB = 2**30
# Where a container's memory limit is: cgroup v2, then v1.
CGROUP_LIMITS = ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes")


@dataclass(frozen=True)
class Model:
    step: str
    option: str  # what picks it
    purpose: str
    modules: tuple[str, ...]  # what it imports
    # Local ones: the memory `mm index` with it used on a folder of mostly 4K
    # videos, rounded up, and its download, as (Hugging Face repo, its weights,
    # GB). Less is no obstacle: a short video was indexed with 1 GB.
    ram_gb: int = 0
    download: tuple[str, str, float] | None = None
    # Hosted ones: the environment variable that holds the key.
    key: str = ""


# Only what has been run and measured with this tool is listed.
MODELS = (
    Model("embeddings", "mm index --backend siglip", "finds moments by what the picture shows",
          ("torch", "transformers", "PIL"), ram_gb=3,
          download=("google/siglip2-base-patch16-256", "model.safetensors", 1.5)),
    Model("speech", "mm index --asr-model small", "finds moments by what is said",
          ("faster_whisper",), ram_gb=4,
          download=("Systran/faster-whisper-small", "model.bin", 0.5)),
    Model("captions", "mm caption --model claude-haiku-5-5",
          "finds moments by a description of the picture", ("anthropic", "PIL"),
          key="ANTHROPIC_API_KEY"),
)


def memory_gb() -> float:
    """The memory this process may use: the machine's, or its container's limit."""
    if os.name == "nt":  # has no sysconf
        kib = ctypes.c_ulonglong()
        ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kib))
        return kib.value * 1024 / GIB
    total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    for limit in CGROUP_LIMITS:
        try:
            total = min(total, int(Path(limit).read_text()))
        except (OSError, ValueError):  # no such file, or it says "max"
            pass
    return total / GIB


def downloaded(model: Model) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    repo, weights, _ = model.download
    return isinstance(try_to_load_from_cache(repo, weights), str)


def missing(model: Model) -> list[str]:
    """What keeps `model` from running here; empty when it can."""
    lacks = []
    if model.key and not os.environ.get(model.key, "").strip():
        lacks.append(f"{model.key} is not set (OPENAI_API_KEY does with --model gpt-6-luna)")
    lacks += [f"the Python module {m} is not installed" for m in model.modules
              if find_spec(m) is None]
    return lacks
