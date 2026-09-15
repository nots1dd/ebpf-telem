# llama.cpp setup (the adaptive inference runtime)

Short practical guide to getting the llama.cpp side of this repo up: build the
server, grab a model, run the adaptive controller, and run the benchmark.

## What this part of the repo does

A daemon (C) watches CPU/GPU pressure and publishes a single state byte over
shared memory. The llama.cpp controller (Python, stdlib only) reads that byte
and picks a matching `llama-server` config profile (offload depth, CPU threads,
flash-attn, ...). To avoid the ~1-3s model reload on every switch, it keeps a
**warm pool** of `llama-server` processes (one per state, each on its own port,
ports 8080/8081/8082/8083/8084) and switches by re-pointing its HTTP client —
re-visiting a state costs ~0ms.

## 1. Prereqs

- Linux, a C toolchain, and `cmake`, `git`, `curl`
- NVIDIA driver (if you want GPU offload) — CPU-only builds work too
- Python >= 3.11 (stdlib only; no torch/venv needed for the llama side)

## 2. Build llama.cpp and get a model

```sh
# Builds llama.cpp (CUDA if nvcc is present, else CPU-only) and prints the path.
# Optionally pass --model-url to also download a GGUF model.
bash scripts/setup_llama_cpp.sh --model-url https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf
```

Without `--model-url`, drop any small GGUF (TinyLlama, Qwen2-0.5B, Phi-3-mini)
into the repo root yourself. The server lands at:

```
llama.cpp/build/bin/llama-server
```

Quick sanity check (should print something and stay running):

```sh
llama.cpp/build/bin/llama-server -m qwen2.5-0.5b-instruct-q8_0.gguf \
    --host 127.0.0.1 --port 8080
curl -s http://127.0.0.1:8080/health   # expect {"status":"ok"}
```

## 3. Build the daemon

```sh
make                # builds ebpf/ + daemon/
sudo setcap cap_perfmon,cap_bpf=ep ./daemon/ebpf-telem-daemon
# setcap is optional but recommended; without it the daemon falls back to a
# perf-counter backend and emits the state byte anyway.
```

## 4. Run the adaptive controller

Start the daemon, then run the controller in a thread of your app:

```python
import threading
from llama_cpp_plugin import LlamaCppController

controller = LlamaCppController(
    server_binary="llama.cpp/build/bin/llama-server",
    model_path="qwen2.5-0.5b-instruct-q8_0.gguf",
    port=8080,
)
stop = threading.Event()
threading.Thread(target=controller.run, args=(stop,), daemon=True).start()

# Clients just talk to http://127.0.0.1:8080 (OpenAI-compatible API).
# The controller restarts/re-points llama-server when the state byte changes.

stop.set()
controller.shutdown()
```

The daemon writes the state byte on its own; the controller reacts. If the
LLC-miss / thermal states never fire on your machine the controller just stays
on `OPTIMISTIC`, which is fine.

## 5. Run the benchmark

```sh
bash scripts/run_llama_cpp_benchmark.sh \
    llama.cpp/build/bin/llama-server qwen2.5-0.5b-instruct-q8_0.gguf
```

Writes a JSON result to `results/llamacpp_benchmark_<timestamp>.json` and
prints a table like:

```
scenario        mode      profile            p50     tps   apply_ms
baseline        adaptive optimistic        820.1  158.07       0.1
vram_saturation adaptive vram_saturated    845.6  153.36     500.8
thermal_stress  adaptive thermal          3178.5   40.60     500.6
```

- `sweep` rows: run every profile under this scenario (the "all configs" test)
- `static  optimistic`: the fixed, no-switching baseline
- `adaptive`: forced state = scenario; `apply_ms` is how long switching cost
  (warm re-points are ~0-500ms, cold spawns ~3-4s)

The benchmark **simulates** the state byte itself, so it must run with the
daemon stopped (the script refuses to start if a daemon is already writing to
`/dev/shm/ebpf-telem-state`).

## Tuning

- **`warm_budget`** — how many standby `llama-server`s to keep warm (total
  pool = budget + 1). More warm members = faster switches, more VRAM/RAM.
  The controller **clamps this automatically to what your GPU fits**; asking
  for more just logs a warning and uses the largest value that won't OOM.
- **Profiles** — `llama_cpp_plugin/profiles.py` maps each state to server args
  (heuristic). Tune them via a TOML file if a specific knob matters to you.
- **State volatility** — raise the daemon's `enter_dwell`/`exit_dwell` config
  cycles if the controller churns. Each cold switch costs a model reload.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `llama-server exited during startup (rc=1)` in a benchmark | GPU OOM from too many warm members; raise-free. The controller should have clamped the budget. Reduce `--warm-budget`. |
| Adaptive row errors `controller did not reach <state>` | The daemon must not run during the benchmark (it races the simulated byte). The script now refuses to start while a daemon is running. |
| Slow `apply_ms` (seconds) | The state's member wasn't resident (cold spawn), or VRAM clamp shrank the pool. |
| Everything stays `OPTIMISTIC` | GPU L2/VRAM states currently only fire if the daemon's CUPTI backend reports (stub on this box); CPU-cache and thermal states work. |
| Port already in use on startup | A stray `llama-server`; kill it (`pkill llama-server`) and retry. |

## Where it lives

```
llama_cpp_plugin/     controller, SHM reader/writer, profiles, HTTP client
benchmarks/llama_cpp_runner.py
scripts/run_llama_cpp_benchmark.sh
scripts/setup_llama_cpp.sh
docs/llama_cpp_plugin.md        deep dive on the controller/warm pool
docs/llama_cpp_integration.md   daemon -> controller protocol details
```