"""
llama.cpp adaptation profiles.

llama.cpp's engine knobs -- flash attention, CPU thread count, GPU offload
depth, batch sizes, KV-cache quantization, mmap/mlock, process priority --
are all **startup-only** parameters: they are fixed when `llama-server`
loads the model and cannot be changed per request or per layer. Unlike the
old vLLM design (hot-swap a Triton kernel in nanoseconds at every Transformer
layer boundary), adaptation in a llama.cpp world therefore happens at the
*engine configuration* level: each `HardwareState` maps to a full
`LlamaCppProfile`, and a state transition is applied by restarting the server
with the new profile's arguments.

The profiles below are heuristic, hardware-aware defaults for constrained
systems (small GPU / low RAM / CPU-only). They have NOT been validated on a
broad set of GPUs -- treat them as a starting point and tune per machine
(see docs/llama_cpp_plugin.md).
"""

import dataclasses
import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

from .shm_reader import HardwareState

logger = logging.getLogger(__name__)

# 999 is the conventional "offload as much as possible" value for -ngl.
OFFLOAD_ALL = 999


@dataclass(frozen=True)
class LlamaCppProfile:
    """A complete set of llama-server startup arguments for one hardware state.

    `0` / `None` means "let llama.cpp use its own default for this knob",
    so a profile only overrides what it needs to.
    """

    name: str
    # `-fa/--flash-attn` -- "on" | "off" | "auto"
    flash_attn: str = "auto"
    # `-ngl/--n-gpu-layers` -- 0 = CPU only, 999 = offload everything
    n_gpu_layers: int = 0
    # `-t/--threads` -- 0 = llama.cpp default (all physical cores)
    threads: int = 0
    # `-tb/--threads-batch` -- 0 = follow threads
    threads_batch: int = 0
    # `-b/--batch-size` and `-ub/--ubatch-size` -- 0 = llama.cpp default
    batch_size: int = 0
    ubatch_size: int = 0
    # `-c/--ctx-size` -- 0 = model default
    ctx_size: int = 0
    # `--mmap` / `--no-mmap` -- None = default (mmap on)
    mmap: Optional[bool] = None
    # `--mlock` -- pin weights in RAM
    mlock: bool = False
    # `--cache-type-k` / `--cache-type-v` -- "f16" | "q8_0" | ...
    # (the legacy `--kv-cache-type` flag was removed from llama-server)
    kv_cache_type: Optional[str] = None
    # `--prio` -- 0 (normal) .. 3 (realtime)
    priority: Optional[int] = None
    # `-np/--parallel` -- 0 = default (1)
    parallel: int = 0
    # `--n-cpu-moe` -- 0 = default; CPU threads used for MoE experts
    n_cpu_moe: int = 0
    # Human-readable rationale (used in --help output / logs)
    rationale: str = ""

    def to_args(
        self,
        model_path: str,
        host: str = "127.0.0.1",
        port: int = 8080,
    ) -> List[str]:
        """Render this profile as `llama-server` CLI arguments.

        `host`/`port` are the server's HTTP bind address, which the controller
        must keep stable across restarts so clients never re-target.
        """
        args: List[str] = [
            "--model", model_path,
            "--host", host,
            "--port", str(port),
        ]

        if self.flash_attn and self.flash_attn != "auto":
            args += ["--flash-attn", self.flash_attn]
        if self.n_gpu_layers:
            args += ["--n-gpu-layers", str(self.n_gpu_layers)]
        if self.threads:
            args += ["--threads", str(self.threads)]
        if self.threads_batch:
            args += ["--threads-batch", str(self.threads_batch)]
        if self.batch_size:
            args += ["--batch-size", str(self.batch_size)]
        if self.ubatch_size:
            args += ["--ubatch-size", str(self.ubatch_size)]
        if self.ctx_size:
            args += ["--ctx-size", str(self.ctx_size)]
        if self.mmap is not None:
            args.append("--mmap" if self.mmap else "--no-mmap")
        if self.mlock:
            args.append("--mlock")
        if self.kv_cache_type:
            args += ["--cache-type-k", self.kv_cache_type]
            args += ["--cache-type-v", self.kv_cache_type]
        if self.priority is not None:
            args += ["--prio", str(self.priority)]
        if self.parallel:
            args += ["--parallel", str(self.parallel)]
        if self.n_cpu_moe:
            args += ["--n-cpu-moe", str(self.n_cpu_moe)]

        return args


def _physical_cores() -> int:
    try:
        return os.cpu_count() or 1
    except Exception:
        return 1


def default_profiles(cpu_cores: Optional[int] = None) -> Dict[HardwareState, LlamaCppProfile]:
    """Return the default state -> profile mapping.

    `cpu_cores` is the number of physical cores to base thread counts on
    (defaults to `os.cpu_count()`). Thread counts below are fractions of it,
    intended to keep llama.cpp's CPU activity from making the very conditions
    it is reacting to worse (e.g. fewer threads -> less LLC thrash when the
    daemon already reports CPU_CACHE_STARVED).
    """
    cores = cpu_cores or _physical_cores()
    half = max(1, cores // 2)
    quarter = max(1, cores // 4)

    return {
        HardwareState.OPTIMISTIC: LlamaCppProfile(
            name="optimistic",
            flash_attn="on",
            n_gpu_layers=OFFLOAD_ALL,
            threads=cores,
            rationale="Healthy hardware: full GPU offload, flash attention, "
                      "all cores. Maximum throughput.",
        ),
        HardwareState.CPU_CACHE_STARVED: LlamaCppProfile(
            name="cpu_starved",
            flash_attn="on",
            n_gpu_layers=OFFLOAD_ALL,
            threads=half,
            threads_batch=half,
            rationale="LLC miss pressure: cut CPU threads in half to reduce "
                      "memory-hierarchy contention; keep everything offloaded "
                      "to the GPU so CPU load stays low.",
        ),
        HardwareState.GPU_L2_THRASHED: LlamaCppProfile(
            name="l2_thrashed",
            flash_attn="on",
            n_gpu_layers=OFFLOAD_ALL,
            threads=half,
            kv_cache_type="q8_0",
            rationale="Inert (daemon CUPTI is a stub). Would shrink the KV "
                      "cache working set and keep flash attention on to "
                      "minimize L2 traffic.",
        ),
        HardwareState.VRAM_SATURATED: LlamaCppProfile(
            name="vram_saturated",
            flash_attn="on",
            n_gpu_layers=OFFLOAD_ALL,
            threads=cores,
            ctx_size=4096,
            ubatch_size=256,
            kv_cache_type="q8_0",
            rationale="VRAM pressure: keep full offload and CPU threads (decode "
                      "is GPU-bound) but shrink the KV cache -- the only part of "
                      "a fully-offloaded server that is actually negotiable -- "
                      "via a small ctx and q8 KV cache, so the server leaves "
                      "memory for other tenants without losing throughput.",
        ),
        HardwareState.GPU_THERMAL_THROTTLED: LlamaCppProfile(
            name="thermal",
            flash_attn="on",
            n_gpu_layers=max(1, OFFLOAD_ALL // 4),
            threads=quarter,
            threads_batch=quarter,
            priority=1,
            rationale="GPU power/thermally capped: offload most compute to the "
                      "CPU, drop to a quarter of the cores, keep flash "
                      "attention on (lower HBM traffic = lower power draw), "
                      "and deprioritize the process.",
        ),
    }


def profile_for_state(
    state: HardwareState,
    profiles: Optional[Dict[HardwareState, LlamaCppProfile]] = None,
) -> LlamaCppProfile:
    profiles = profiles or default_profiles()
    return profiles.get(state, profiles[HardwareState.OPTIMISTIC])


def load_profiles_from_toml(path: str, cpu_cores: Optional[int] = None) -> Dict[HardwareState, LlamaCppProfile]:
    """Override the default profiles from a TOML file.

    Sections are keyed by either the **state name** (`cpu_cache_starved`,
    `gpu_thermal_throttled`, ...) or the **profile name** (`cpu_starved`,
    `thermal`, ...). Only keys present in the file override the defaults::

        [cpu_starved]
        threads = 2
        n_gpu_layers = 999
        flash_attn = "on"

    Requires Python >= 3.11 (`tomllib`); on older interpreters this raises
    ImportError.
    """
    import tomllib

    base = default_profiles(cpu_cores=cpu_cores)
    profile_by_name = {p.name: state for state, p in base.items()}

    with open(path, "rb") as f:
        data = tomllib.load(f)

    allowed = set(LlamaCppProfile.__dataclass_fields__) - {"name", "rationale"}
    out: Dict[HardwareState, LlamaCppProfile] = dict(base)

    for key, section in data.items():
        state = profile_by_name.get(key)
        if state is None:
            state = next(
                (s for s in HardwareState if s.name.lower() == key.lower()), None
            )
        if state is None:
            raise ValueError(
                f"unknown profile/state key {key!r} in {path}; expected one of "
                f"{sorted(s.name.lower() for s in HardwareState)} or {sorted(profile_by_name)}"
            )
        prof = out[state]
        unknown = set(section) - allowed
        if unknown:
            logger.warning("ignoring unknown keys in [%s]: %s", key, sorted(unknown))
        kwargs = {k: v for k, v in section.items() if k in allowed}
        out[state] = dataclasses.replace(prof, **kwargs)

    return out


STATE_NAMES: Dict[HardwareState, str] = {
    state: state.name for state in HardwareState
}


def state_from_name(name: str) -> Optional[HardwareState]:
    for state in HardwareState:
        if state.name == name or state.name.lower() == name.lower():
            return state
    return None
