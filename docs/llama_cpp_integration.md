# Integrating with llama.cpp

This guide explains how to run the adaptive dispatch plugin with llama.cpp --
the lightweight, constrained-system-friendly runtime that replaces vLLM. If
you are migrating from the old vLLM design, read
`docs/vllm_vs_llamacpp.md` first for the structural differences.

> **Status:** the code this guide describes (`llama_cpp_plugin/`) exists and
> is exercised by `benchmarks/llama_cpp_runner.py`. What is NOT yet proven is
> whether the default state->profile mapping beats "always optimistic" under
> real noise -- see the README status caveat.

## How It Works

```
Telemetry daemon (C)                 llama.cpp (llama-server)
  eBPF + NVML sensing        +-->     spawn/restart with profile args
  state machine              |
  writes 1-byte SHM atom ----+-->  LlamaCppController (Python)
                                        ^
        SHM byte 0-4 --restart server with profiles[state] args
```

`llama-server` is the inference engine. The controller reads the SHM byte and
restarts `llama-server` with the argument profile for the active state.
Between transitions the server is a plain, unmodified `llama-server` speaking
the OpenAI-compatible API on a fixed host/port.

## Prerequisites

1. **llama.cpp built** (CPU-only is fine -- that is the point):

   ```bash
   bash scripts/setup_llama_cpp.sh --model-url <gguf-url>
   ```

   This produces `llama.cpp/build/bin/llama-server`. Or build your own with
   `cmake -DLLAMA_CUDA=ON` (or Metal/ROCm) for GPU acceleration.

2. **A GGUF model** (e.g. TinyLlama, Phi-3-mini, Qwen2-0.5B, Llama-3.2-1B).
   Download a small one from Hugging Face; for a constrained machine choose a
   Q4_K_M quantization.

3. **The ebpf-telem daemon** (optional but recommended for live state):

   ```bash
   cd daemon && make
   sudo setcap cap_perfmon,cap_bpf=ep daemon/ebpf-telem-daemon
   ```

4. **Python >= 3.11** for the controller (stdlib only; no torch required).

## Step 1: Build the plugin's pieces

```bash
cd /path/to/ebpf-telem
export PYTHONPATH=$PWD          # or: pip install -e .
python -m py_compile llama_cpp_plugin/*.py   # sanity check
```

## Step 2: (Optional) Customize profiles

The default profile table in `llama_cpp_plugin/profiles.py` is heuristic.
Override it with a TOML file:

```toml
# profiles.toml
[optimistic]
n_gpu_layers = 999
threads = 8

[cpu_starved]
threads = 2
```

## Step 3: Start the daemon (Terminal 1)

```bash
./daemon/ebpf-telem-daemon --shm-path /dev/shm/ebpf-telem-state -v
```

Without the daemon the controller stays in `OPTIMISTIC` (no adaptation).

## Step 4: Run the controller

Run it as a foreground process, or import it into your own service:

```python
import threading
from llama_cpp_plugin import LlamaCppController

controller = LlamaCppController(
    server_binary="/path/to/llama-server",
    model_path="/path/to/model.gguf",
    shm_path="/dev/shm/ebpf-telem-state",
    port=8080,
)
stop = threading.Event()
threading.Thread(target=controller.run, args=(stop,), daemon=True).start()

# ... your inference loop can now call the OpenAI-compatible API at
#     http://127.0.0.1:8080 ... the controller restarts the server
#     with the matching profile whenever the daemon's state changes.

# on shutdown:
stop.set()
controller.shutdown()
```

The host/port is fixed across restarts, so clients never re-target.

## Step 5: Verify it works

```bash
# Health (returns 200 "ok" when the model is loaded)
curl http://127.0.0.1:8080/health

# A completion
curl http://127.0.0.1:8080/completion \
  -H "Content-Type: application/json" \
  -d '{"prompt": "The future of computing is ", "n_predict": 64}'
```

Watch the controller log for transitions:

```
INFO: Applying profile cpu_starved for state CPU_CACHE_STARVED (transition 1)
INFO: llama-server restarted with profile cpu_starved; state=CPU_CACHE_STARVED
```

## Which models work

Any model llama.cpp supports: all GGUF-converted Llama/Mistral/Qwen/Phi/
Gemma/Falcon/etc. The plugin is model-agnostic -- it only manages the
`llama-server` process. Small quantized models are the sweet spot for
constrained systems; the same mechanism works for large ones on big boxes.

## Running the benchmark

```bash
bash scripts/run_llama_cpp_benchmark.sh /path/to/llama-server /path/to/model.gguf
```

This starts the daemon, drives `benchmarks/llama_cpp_runner.py` (which
simulates state transitions via SHM), and writes results to
`results/llamacpp_benchmark_<ts>.json`.

## Tuning

- **Transition churn** (constant restarts): raise `enter_dwell_cycles` /
  `exit_dwell_cycles` in `config.toml` so the daemon reports states more
  slowly. Each transition costs a model reload.
- **Startup timeout**: `LlamaCppController(startup_timeout=...)`; slow disks
  need more.
- **Port/host**: keep the controller's `host`/`port` and your clients'
  target identical.
- **CPU-only machines**: profiles with `n_gpu_layers = 0` are the baseline;
  the current defaults assume a GPU is present. Override via TOML.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `llama-server did not become healthy within ...` | Model too big for RAM/VRAM, wrong path, or slow disk. Raise `startup_timeout`, check `llama-server.log`. |
| `llama-server exited during startup` | Check `llama-server.log`; usually a missing/bad GGUF or bad flag for your build (e.g. `--flash-attn` unsupported on CPU-only builds). |
| Constant restarts under noise | Daemon state is chattering. Raise dwell cycles in `config.toml`. |
| No adaptation happening | Daemon not running -> controller sees `OPTIMISTIC`. Check `/dev/shm/ebpf-telem-state` exists. |
| Benchmark skips vram/thermal scenarios | `torch` not installed; those two noise generators need it. CPU-only noise (cache_thrash) still runs. |
