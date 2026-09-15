# llama.cpp Plugin

## Overview

The llama.cpp plugin replaces the vLLM dispatcher as the consumer of the
telemetry daemon's shared-memory state byte. It adapts a `llama-server`
process to the current hardware condition by switching to the pool member
whose argument profile matches the active `HardwareState`. A **budgeted warm
pool** keeps one `llama-server` per state alive (each on its own port), so a
transition to an already-warm state is a client re-point (~0ms), not a
restart; cold members spawn lazily on first visit and likely-next states are
pre-warmed in the background.

Why a whole server, and not a kernel swap like vLLM, is the subject of
`docs/vllm_vs_llamacpp.md`. In short: llama.cpp's kernels are compiled into
the binary and its performance knobs are startup-only, so the adaptive unit
is the whole server process.

## Components (`llama_cpp_plugin/`)

### Shared Memory Reader (`shm_reader.py`)

Runtime-agnostic. Maps the 1-byte state file read-only and exposes
`read_state() -> HardwareState`. Falls back to `OPTIMISTIC` if the file is
missing. This is the same reader that used to live in `vllm_plugin/`.

```python
reader = ShmReader("/dev/shm/ebpf-telem-state")
reader.open()
state = reader.read_state()  # HardwareState (0-4)
reader.close()
```

### Shared Memory Writer (`shm_writer.py`)

Writes the state byte. In production the C daemon is the writer; this Python
writer exists so benchmarks and tests can simulate daemon state transitions
without running the daemon.

### Profiles (`profiles.py`)

The heart of the adaptation logic. Maps each `HardwareState` to a
`LlamaCppProfile` -- a set of `llama-server` startup arguments:

| Field | Flag | Meaning |
|---|---|---|
| `flash_attn` | `-fa/--flash-attn on|off|auto` | Flash attention on/off |
| `n_gpu_layers` | `-ngl/--n-gpu-layers` | Layers offloaded to GPU (0 = CPU only, 999 = all) |
| `threads` | `-t/--threads` | CPU threads (0 = llama.cpp default) |
| `threads_batch` | `-tb/--threads-batch` | CPU threads for prompt processing |
| `batch_size` | `-b/--batch-size` | Logical max batch |
| `ubatch_size` | `-ub/--ubatch-size` | Physical max batch |
| `ctx_size` | `-c/--ctx-size` | Context length |
| `mmap` | `--mmap/--no-mmap` | Stream weights via page cache |
| `mlock` | `--mlock` | Pin weights in RAM |
| `kv_cache_type` | `--kv-cache-type` | e.g. `f16`, `q8_0` |
| `priority` | `--prio` | Thread priority 0-3 |
| `parallel` | `-np/--parallel` | Concurrent request slots |
| `n_cpu_moe` | `--n-cpu-moe` | CPU threads for MoE experts |

Default profiles are heuristic. They were benchmarked against an "always
optimistic" baseline on the GTX 1650 and found **not beneficial** (all 5
profiles within 2.4% of each other; adaptive switching adds a cold-switch dead
window) — see `docs/why_adaptive_switch_does_not_help.md`. They remain tunable
per machine via a TOML file:

```toml
# llama_cpp_profiles.toml -- keys are profile names or state names
[cpu_starved]
threads = 2

[gpu_thermal_throttled]
n_gpu_layers = 8
```

Load with `load_profiles_from_toml(path)` (requires Python >= 3.11).

### Client (`client.py`)

Minimal stdlib (`urllib`) HTTP client for `llama-server`:
`/health`, `/completion`, `/props`. Benchmarks use the `timings` object in
completion responses to compute generation tokens/sec without wall-clock
measurement of a streaming socket.

### Controller (`controller.py`)

`LlamaCppController` is the replacement for the old `AdaptiveDispatcher`:

```python
from llama_cpp_plugin import LlamaCppController, HardwareState

controller = LlamaCppController(
    server_binary="/path/to/llama-server",
    model_path="/path/to/model.gguf",
    shm_path="/dev/shm/ebpf-telem-state",
)
controller.start()          # apply profile for the current SHM state
controller.run()            # block: poll SHM, switch pool member on state change
```

The controller keeps a budgeted warm pool (one `llama-server` per state, each
on its own `port + int(state)`). Flow on a state transition:

```
SHM byte changed -> controller reads new state
                 -> pool[state] alive? yes -> re-bind client to it (~0ms)
                 -> no -> spawn llama-server with profile.to_args(model, host, port)
                 -> wait for /health (startup_timeout), evict LRU if over budget
                 -> pre-warm likely-next states in the background
```

The controller tracks `transition_count`, `restart_count` (cold spawns),
`repoint_count` (warm re-binds), and `pool_status()`; `wait_state(state)` lets
tests/benchmarks synchronize on simulated writes. `run()` takes a
`threading.Event` so it can be stopped cleanly; the benchmark suite drives it
in a daemon thread.

## Standalone usage (without the daemon)

The controller also works when the daemon is absent -- `ShmReader` reports
`OPTIMISTIC` and the controller applies the optimistic profile. To exercise
other states, write the byte yourself:

```python
import threading
from llama_cpp_plugin import ShmWriter, LlamaCppController, HardwareState

controller = LlamaCppController(server_binary=..., model_path=...)
stop = threading.Event()
threading.Thread(target=controller.run, args=(stop,), daemon=True).start()

writer = ShmWriter(controller.shm_path)
writer.write_state(HardwareState.GPU_THERMAL_THROTTLED)   # controller switches
controller.wait_state(HardwareState.GPU_THERMAL_THROTTLED)
# ... serve requests ...
writer.write_state(HardwareState.OPTIMISTIC)

stop.set()
controller.shutdown()
```

## Error handling

- SHM file missing -> `OPTIMISTIC` state, no error.
- Out-of-range state byte -> `OPTIMISTIC`.
- `llama-server` fails to start / exits during startup -> `LlamaServerError`,
  logged by the controller. The benchmark suite records it per-run instead of
  crashing.
- Server logs are redirected to `llama-server.log` next to the benchmark
  output when driven by `benchmarks/llama_cpp_runner.py`.

## Dependencies

- `llama_cpp_plugin/` -- Python standard library only (`mmap`, `os`,
  `urllib`, `subprocess`, `threading`, `dataclasses`). `tomllib` (stdlib
  >= 3.11) for TOML profile overrides.
- The `llama-server` binary -- build with `scripts/setup_llama_cpp.sh`.
- A GGUF model.
