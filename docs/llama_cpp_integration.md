# Integrating with llama.cpp

This guide explains how to run the adaptive dispatch plugin with llama.cpp --
the lightweight, constrained-system-friendly runtime that replaces vLLM. If
you are migrating from the old vLLM design, read
`docs/vllm_vs_llamacpp.md` first for the structural differences.

> **Status:** the code this guide describes (`llama_cpp_plugin/`) exists and
> is exercised by `benchmarks/llama_cpp_runner.py`. The default state->profile
> mapping has been benchmarked against "always optimistic" on a GTX 1650
> (6 full runs, incl. a co-tenant run) and **does not beat it** — see
> `docs/why_adaptive_switch_does_not_help.md`.

## How It Works

```
Telemetry daemon (C)                 llama.cpp pool (one llama-server per state)
  eBPF + NVML sensing        +-->     activate pool member (profile args at spawn)
  state machine              |
  writes 1-byte SHM atom ----+-->  LlamaCppController (Python)
                                         ^
       SHM byte 0-4 --activate member for state; warm members re-point in ~0ms
```

`llama-server` is the inference engine. The controller keeps a **budgeted warm
pool** -- one `llama-server` per `HardwareState`, each on its own port -- and
reads the SHM byte to switch to the member whose profile matches the active
state. A transition to an already-warm member re-binds the controller's client
in ~0ms; a cold member is spawned on first visit (~1-3s model load) and
likely-next states are pre-warmed in the background.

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

# ... your inference loop can now call the OpenAI-compatible API through
#     controller.client -- it always points at the active pool member, so
#     clients never re-target. (A fixed public endpoint can be added as a
#     tiny proxy in front of the pool.)

# on shutdown:
stop.set()
controller.shutdown()
```

The active pool member answers on its own port; the controller's `client`
always targets the active member, so clients never re-target.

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
INFO: activated profile cpu_starved for state CPU_CACHE_STARVED (transition 3, warm repoint)
INFO: pre-warmed GPU_L2_THRASHED profile l2_thrashed on port 8082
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

### Co-tenant mode (production-faithful contention)

The default benchmark uses synthetic torch noise (VRAM fill / thermal loops)
for the `vram_saturation` and `thermal_stress` scenarios. For a realistic
shared-GPU scenario, launch a real second `llama-server` as a co-tenant that
holds full GPU offload and runs sustained completions while the benchmark runs:

```bash
python -m benchmarks.llama_cpp_runner \
  --server /path/to/llama-server \
  --model /path/to/model.gguf \
  --co-tenant-server /path/to/llama-server \
  --co-tenant-model /path/to/model.gguf \
  --output results/llamacpp_cotenant.json \
  --num-iterations 10 --num-warmup 2 --warm-budget 2
```

The co-tenant replaces torch noise in the noise scenarios; results include its
completion/error counts. This is the mode used for the final verdict in
`docs/why_adaptive_switch_does_not_help.md`.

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
