import os
from importlib.util import find_spec

# On the Mars image the extension links libtorch. Loading the extension before
# torch initializes its Python bindings can cause a double free at shutdown.
# Do not require torch on native-only installations.
if (os.getenv("HPCC_PATH") or os.getenv("GEMMA_MARS_TORCH")) and find_spec("torch"):
    import torch as _torch  # noqa: F401

from . import _core as _core
from . import base_config, cache, distributed, llm
from .llm import (
    LLM,
    AsyncLLMEngine,
    RequestOutput,
    SamplingParams,
    TokenOutput,
)

__all__ = [
    "distributed",
    "cache",
    "llm",
    "base_config",
    # LLM classes
    "LLM",
    "AsyncLLMEngine",
    "SamplingParams",
    "RequestOutput",
    "TokenOutput",
]
