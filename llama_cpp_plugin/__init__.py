"""
llama.cpp Adaptive Inference Plugin.

Components:
- `ShmReader`    -- runtime-agnostic reader for the daemon's 1-byte state atom
- `ShmWriter`    -- simulate daemon state (benchmarks/tests; the C daemon is
                    the real writer in production)
- `profiles.py`  -- HardwareState -> llama-server argument profiles
- `client.py`    -- minimal stdlib HTTP client for llama-server
- `controller.py`-- watches SHM and applies profiles by restarting the server
"""

from .client import LlamaCppClient, LlamaServerError, timings_to_tokens_per_sec
from .controller import LlamaCppController
from .profiles import (
    LlamaCppProfile,
    default_profiles,
    load_profiles_from_toml,
    profile_for_state,
)
from .shm_reader import DEFAULT_SHM_PATH, HardwareState, ShmReader
from .shm_writer import ShmWriter

__all__ = [
    "DEFAULT_SHM_PATH",
    "HardwareState",
    "LlamaCppClient",
    "LlamaCppController",
    "LlamaCppProfile",
    "LlamaServerError",
    "ShmReader",
    "ShmWriter",
    "default_profiles",
    "load_profiles_from_toml",
    "profile_for_state",
    "timings_to_tokens_per_sec",
]
