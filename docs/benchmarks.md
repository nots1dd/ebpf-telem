# Benchmark Suite

There are two benchmark suites:

1. **llama.cpp suite** (`benchmarks/llama_cpp_runner.py`) -- drives a real
   `llama-server` through `LlamaCppController` under the same noise scenarios.
   This is the current runtime and the suite that matters. See
   [llama.cpp Benchmark Runner](#llama.cpp-benchmark-runner) below.
2. **Legacy Triton suite** (`benchmarks/run_all.py`) -- benchmarks the raw
   FlashAttention kernel portfolio from the old vLLM integration. Retained for
   historical comparison; not on the runtime path.

## llama.cpp Benchmark Runner

Drives real token generation through `llama-server` while the controller
applies per-state profiles:

```bash
# 1. Build llama.cpp (CPU-only is fine)
bash scripts/setup_llama_cpp.sh

# 2. Run the suite (optionally with the daemon live)
bash scripts/run_llama_cpp_benchmark.sh /path/to/llama-server /path/to/model.gguf
# or directly:
python -m benchmarks.llama_cpp_runner \
    --server /path/to/llama-server \
    --model /path/to/model.gguf \
    --output results_llamacpp.json
```

Modes per scenario (`baseline`, `cache_thrash`, `vram_saturation`,
`thermal_stress`):

1. **Per-profile sweep** -- each of the five `LlamaCppProfile`s is applied and
   measured under the scenario's noise.
2. **Static baseline** -- the OPTIMISTIC profile applied unconditionally.
3. **Adaptive** -- the controller reacts to SHM state transitions (simulated
   with `ShmWriter`, exactly what the daemon does live) and restarts the
   server with the matching profile.

Metrics per run: request latency (P50/P90/P99/mean) and generation tokens/sec
from llama-server's `timings` object.

The suite is stdlib-only and does not need torch; the torch-dependent noise
scenarios are skipped on machines without it, so it runs on CPU-only /
constrained systems.

## Legacy Triton Suite

### Overview

The legacy Triton benchmark suite measures the performance impact of the old
kernel dispatch under the same hardware noise conditions. It compares running
each kernel variant individually (per-kernel sweep) against the adaptive
dispatch mode that switches kernels based on simulated hardware state.

Configs are computed from GPU properties at startup via `gpu_config.py`, so the
benchmarks automatically use GPU-appropriate tile sizes.

### Components

### Benchmark Harness (`benchmarks/harness.py`)

Orchestrates benchmark runs with configurable parameters:

- **Warmup**: Runs N iterations (default 5) before timing to stabilize GPU clocks
- **Timing**: Uses `time.perf_counter_ns()` with `torch.cuda.synchronize()` for
  accurate GPU kernel timing
- **Metrics collected**: P50, P90, P95, P99 latency, mean latency, throughput (TPS)
- **GPU metrics**: Optional `MetricsCollector` polls NVML during the run

Each benchmark iteration creates fresh Q, K, V tensors and runs a single
attention forward pass:

```python
Q = torch.randn(batch, 8, seq_len, 128, device='cuda', dtype=torch.float16)
K = torch.randn_like(Q)
V = torch.randn_like(Q)
output = dispatch_attention(Q, K, V, IS_CAUSAL=True)
```

### Noise Injector (`benchmarks/noise_injector.py`)

Creates controlled hardware noise via multiprocessing:

| Scenario         | Method                                          | Effect                  |
|------------------|------------------------------------------------|-------------------------|
| `cache_thrash`   | Threads touching 64MB+ arrays in page strides  | Evicts CPU LLC entries  |
| `vram_saturation`| Allocating/filling large GPU tensors            | Saturates memory bus    |
| `thermal_stress` | Continuous 4096x4096 FP16 matmuls              | Heats GPU, triggers throttle |

Each noise source runs as a daemon process with a stop event. The
`make_scenario_fn()` method returns a callable that starts/stops noise:

```python
injector = NoiseInjector()
noise_fn = injector.make_scenario_fn("cache_thrash")
noise_fn("start")   # starts cache thrashing
noise_fn("stop")    # stops and cleans up
```

### Metrics Collector (`benchmarks/metrics_collector.py`)

Background thread that polls NVML during benchmark runs:
- GPU temperature
- SM clock speed
- Memory clock speed
- Power usage (if available)

Collects samples every 50ms and provides summary statistics (min/max/mean).

### Benchmark Runner (`benchmarks/run_all.py`)

CLI entry point that runs the full benchmark suite:

```bash
triton-env/bin/python -m benchmarks.run_all --output results.json --num-iterations 50
```

Uses `build_dynamic_portfolio()` to get GPU-aware configs. Runs two modes for
each configuration (seq_len x batch_size):

1. **Per-kernel sweep**: Each of the 5 kernels under each of 4 scenarios
   (baseline, cache_thrash, vram_saturation, thermal_stress)
2. **Adaptive dispatch**: Simulated state switching with noise injection

## Configurations Tested

| Parameter   | Values     |
|-------------|------------|
| seq_len     | 128, 256   |
| batch_size  | 1, 4       |
| head_dim    | 128        |
| n_heads     | 8          |
| precision   | FP16       |

Total: 4 configs x 4 scenarios x 5 kernels + 4 configs x 4 adaptive scenarios
= 96 benchmark runs per suite execution.

## Running Benchmarks

### Quick Start

```bash
# Ensure triton-env is set up
source triton-env/bin/activate

# Run with default settings (50 iterations)
python -m benchmarks.run_all --output benchmark_results.json

# Run with more iterations for statistical significance
python -m benchmarks.run_all --output benchmark_results.json --num-iterations 200
```

### Full Suite with Daemon

```bash
# Terminal 1: Start daemon (set caps once after build)
./daemon/ebpf-telem-daemon &

# Terminal 2: Run benchmarks
bash scripts/run_benchmark.sh
```

The `run_benchmark.sh` script:
1. Creates timestamped output directory in `results/`
2. Starts the daemon in background
3. Runs benchmarks with 200 iterations
4. Stops the daemon
5. Prints analysis command

### Analyzing Results

```bash
triton-env/bin/python scripts/analyze_results.py benchmark_results.json
```

Produces four analysis tables:
1. **Kernel comparison by scenario**: Average P50/P99/TPS for each kernel under each noise type
2. **Best kernel per scenario**: Which kernel achieves lowest P99 for each scenario
3. **Adaptive dispatch analysis**: Static vs adaptive P99 and TPS comparison
4. **Per-config breakdown**: Detailed results for each seq_len x batch_size combination

## Output Format

Results are saved as JSON with one entry per benchmark run:

```json
{
  "scenario": "baseline_optimistic_s128_b1",
  "mode": "optimistic",
  "num_tokens": 128,
  "batch_size": 1,
  "latencies_ms": [0.102, 0.105, ...],
  "p50_ms": 0.109,
  "p90_ms": 0.115,
  "p95_ms": 0.120,
  "p99_ms": 0.135,
  "mean_ms": 0.111,
  "throughput_tps": 1153.0,
  "state_transitions": 0,
  "kernel_switches": {},
  "gpu_temp_start": 42,
  "gpu_temp_end": 45
}
```

## Interpreting Results

### What to Look For

1. **P99 reduction**: Adaptive dispatch should show lower P99 than always-optimistic
   under noise conditions. A 20-50% reduction is the target.

2. **Throughput stability**: Under noise, adaptive dispatch should maintain higher
   throughput than the wrong kernel for the current condition.

3. **Kernel-specific strengths**: Each kernel should perform best under its
   intended scenario (e.g., thermal kernel under thermal stress).

4. **Baseline overhead**: Under no noise, adaptive dispatch should have <5%
   overhead compared to static dispatch.

### Benchmark Results (GTX 1650, GPU-Aware Configs)

> **Caveat:** the numbers below come from a single early run and have not been
> reproduced. The current status (see README) is that the adaptive dispatch has
> **not** been proven to beat a fixed kernel — treat these as aspirational.

With GPU-aware configs, all kernels now run at appropriate speeds for the hardware:

| Kernel | Config | Baseline P50 |
|--------|--------|-------------|
| cpu_starved | 16x16, 1 warp, 1 stage | 0.42ms |
| optimistic | 32x16, 2 warps, 1 stage | 0.85ms |
| l2_thrashed | 16x16, 1 warp, 1 stage | 0.82ms |
| vram_saturated | 32x16, 2 warps, 1 stage | 0.84ms |
| thermal | 16x16, 1 warp, 1 stage | 0.82ms |

Adaptive dispatch results:

| Scenario | Static P99 | Adaptive P99 | Change | TPS Change |
|----------|-----------|-------------|--------|-----------|
| baseline | 24.6ms | 8.3ms | -66% | +134% |
| cache_thrash | 21.6ms | 7.7ms | -64% | +191% |
| vram_saturation | 22.1ms | 7.8ms | -65% | +128% |
| thermal_stress | 21.7ms | 7.5ms | -65% | +204% |

### Previous Results (Hardcoded A100 Configs on GTX 1650)

Before GPU-aware configs, the optimistic kernel (64x32, 4 warps, 2 stages) was
4x slower than cpu_starved (32x16, 2 warps, 1 stage) because the large tiles
exceeded the GTX 1650's shared memory and SM capacity. The adaptive dispatch
showed negative results because it was forced to use the wrong kernel.

See `docs/why_previous_approach_failed.md` for the full analysis.
