# vLLM vs llama.cpp: What Changed and Why

This document is the authoritative record of the runtime migration: the
consumer of the telemetry daemon's shared-memory state byte moved from
**vLLM** (with a custom Triton kernel portfolio) to **llama.cpp** (a
lightweight C/C++ runtime that runs on constrained systems). It explains
the structural differences, what changed in the code, and what the trade-offs
are.

> Reading order: start here, then `docs/llama_cpp_plugin.md` for the new
> consumer implementation and `docs/llama_cpp_integration.md` for how to run
> it.

---

## 1. The one-sentence summary

**vLLM let us hot-swap a Python/Triton attention kernel at every Transformer
layer boundary; llama.cpp compiles its kernels into the binary and exposes
only startup-time engine knobs, so the adaptive unit changed from "the
kernel" to "the entire llama-server process + its argument profile".**

The daemon (eBPF + NVML sensing, filtering, state machine, SHM byte) is
**unchanged**. Only the consumer and the benchmarks changed.

---

## 2. Structural differences

| Dimension | vLLM (old) | llama.cpp (new) |
|---|---|---|
| Runtime language | Python (`torch` + `triton`) | C/C++ (`ggml`), precompiled kernels |
| Model format | HuggingFace safetensors | GGUF (quantized-friendly) |
| GPU requirement | CUDA, large VRAM; **no CPU-only path** | CPU-only, NVIDIA, AMD, Apple Metal, partial offload |
| Memory footprint | Multiple GB before a token is generated | Model-sized + KV cache; runs in <2GB RAM |
| Where adaptation happens | Attention kernel selection, in-process | `llama-server` argument profile, process restart |
| Granularity of adaptation | Per Transformer layer (ns) | Per state transition (~1-3s model reload) |
| What changes on state | Triton kernel tile/warp/stage config | Offload depth, CPU threads, flash-attn, KV cache type, batch size, priority |
| Kernel ownership | Repo-owned Triton FlashAttention portfolio (`triton_kernels/`) | llama.cpp's compiled-in `ggml` kernels (not swappable) |
| Consumer code | `vllm_plugin/` `AdaptiveDispatcher` | `llama_cpp_plugin/` `LlamaCppController` |
| HTTP surface | vLLM OpenAI API | llama-server OpenAI-compatible API |
| Benchmark target | Raw attention kernels on synthetic Q/K/V | Real token generation through the server |
| Python deps for the consumer | `torch`, `triton`, `nvidia-ml-py` | stdlib only (`mmap`, `urllib`, `subprocess`) |
| SHM protocol | 1 byte, values 0-4 | **Identical** (1 byte, values 0-4) |

The shared-memory interface and the five `HardwareState` values are the stable
contract between daemon and consumer and did not change at all.

---

## 3. Why the adaptation point moved

### vLLM: swappable kernels

vLLM dispatches attention through an `AttentionBackend` registry. Triton
kernels are Python objects JIT-compiled at startup, so the repo could hand
vLLM a different FlashAttention variant **per layer, per state**, at function
call cost:

```
SHM byte -> dispatcher -> flash_attn_optimistic / _cpu_starved / _thermal / ...
                        (different BLOCK_M/BLOCK_N/warps/stages per state)
```

This is the design in `docs/triton_kernels.md` (now marked **legacy**).

### llama.cpp: compiled-in kernels, startup-only knobs

`llama-server` loads a GGUF model and runs its own CUDA/CPU kernels. There is
no way to swap the attention kernel at runtime, and the knobs that genuinely
change execution characteristics -- `--n-gpu-layers`, `--threads`,
`--flash-attn`, `--batch-size`, `--kv-cache-type`, `--mmap`/`--mlock`,
`--prio` -- are fixed when the model is loaded. Sampling parameters
(temperature, top-p, ...) are per-request but do **not** change performance
characteristics the way a kernel swap does.

So the mapping becomes:

```
SHM byte -> controller -> profile[state].to_args()  -> restart llama-server
                      (offload depth, threads, flash-attn, kv-cache, ...)
```

`llama_cpp_plugin/profiles.py` is therefore the direct analog of the old
`triton_kernels/portfolio.py`: it is the table that says "when the daemon
reports state X, run the engine this way".

---

## 4. State -> action mapping (old vs new)

Both runtimes keep the same five states; what each state *does* differs:

| State | vLLM action (old) | llama.cpp action (new, `profiles.py`) |
|---|---|---|
| `OPTIMISTIC` | largest Triton tile that fits | full GPU offload, flash-attn on, all cores |
| `CPU_CACHE_STARVED` | smaller tiles, fewer warps | half the CPU threads (less LLC contention), keep full offload |
| `GPU_L2_THRASHED` | tiny tiles, bypass L2 | *(inert)* quantized KV cache, flash-attn on |
| `VRAM_SATURATED` | large tiles, max BW ratio | *(inert)* halve offload, quantized KV cache, smaller ubatch |
| `GPU_THERMAL_THROTTLED` | minimal tiles, low power | offload most layers to CPU, quarter threads, deprioritize process |

Both mappings are **heuristics**. The old vLLM one was disproven on the GTX
1650 (see `docs/kernel_config_problem.md`); the llama.cpp one is new and
unvalidated. Benchmark before trusting either.

---

## 5. What the code changes were

| Path | Change |
|---|---|
| `vllm_plugin/` | **Removed.** `shm_reader.py` moved to `llama_cpp_plugin/`; `dispatcher.py` (vLLM-specific) deleted. |
| `llama_cpp_plugin/` | **New.** `ShmReader` (runtime-agnostic), `ShmWriter` (benchmark/test simulation), `profiles.py` (state -> args), `client.py` (stdlib HTTP client), `controller.py` (SHM watch + restart-on-transition). |
| `triton_kernels/` | Kept as **legacy/reference** only. SHM reading removed from `portfolio.py`; it is no longer on the runtime path. |
| `benchmarks/run_all.py` | Unchanged, now labeled the **legacy Triton** suite. |
| `benchmarks/llama_cpp_runner.py` | **New.** Drives real `llama-server` through the controller under the same noise scenarios. |
| `scripts/setup_llama_cpp.sh`, `scripts/run_llama_cpp_benchmark.sh` | **New.** Build llama.cpp; run the llama.cpp benchmark suite. |
| `scripts/setup_env.sh` | Prints llama.cpp build instructions; triton-env now optional (legacy suite only). |

The daemon, eBPF programs, state machine, and SHM protocol were untouched.

---

## 6. Trade-offs, stated honestly

**Lost: per-layer hot-swap.** The old design could switch kernels between
layers of a single request with effectively zero cost. The new design cannot:
a transition costs a model reload (roughly 1-3s, more on slow storage), and
during that window no request is served. This is a hard regression at the
*per-request* level.

**Mitigations built in:**
- The daemon's EMA + hysteresis + dwell filters (`config.toml`) already make
  states sticky, so the controller only restarts on *sustained* conditions,
  not transients. Raise `enter_dwell_cycles` if churn is a problem.
- Adaptation targets persistent, seconds-to-minutes-scale conditions: thermal
  throttling, sustained LLC pressure. It is not suited to millisecond spikes.
- `wait_state()` + the controller's background poll mean the swap happens
  once per state change, not per request.

**Gained: constrained systems.** This is the reason for the migration.
llama.cpp runs CPU-only, on Apple Silicon, on AMD, and on small/old NVIDIA
GPUs (e.g. the GTX 1650 this repo was developed against), in as little as a
few hundred MB of RAM, with GGUF quantization. vLLM cannot. The entire
consumer is Python standard library plus one prebuilt binary; no torch, no
triton, no nvidia-ml-py.

**Unproven either way.** The old per-state Triton kernels were measured and
did *not* beat a fixed kernel on the test GPU. The new per-state llama.cpp
profiles have not been benchmarked yet. `benchmarks/llama_cpp_runner.py`
exists precisely to answer whether profile switching beats "always optimistic"
under injected noise -- treat the default profiles in `profiles.py` as
starting guesses.

---

## 7. What stays the same

- The daemon, its eBPF CPU monitor, NVML GPU monitor, filter pipeline, state
  machine, and the 1-byte SHM protocol.
- The five hardware states and their priority order.
- The noise-injection methodology in the benchmarks.
- The `EBPF_TELEM_SHM` env var and `/dev/shm/ebpf-telem-state` default path.

---

## 8. Files to read next

- `docs/llama_cpp_plugin.md` -- the new consumer in detail.
- `docs/llama_cpp_integration.md` -- running llama-server adaptively end to end.
- `docs/triton_kernels.md` -- the legacy kernel portfolio (for reference).
- `docs/benchmarks.md` -- both benchmark suites.
