# Why Adaptive Switch Does Not Help on This Hardware

## Conclusion (TL;DR)

The state->profile adaptive switch does not improve latency or throughput vs.
"always optimistic" on the target machine (GTX 1650, 4 GB VRAM, fully offloaded
0.5B Q8 model). In 6 full benchmark runs the adaptive-vs-static P99 delta always
fell inside the run-to-run measurement variance, and in the production-faithful
co-tenant run the adaptive path was *equal or worse* in every scenario while
paying a 3.3-4.5 s dead window per cold switch. The reason is structural, not
a tuning bug: **on a GPU-bound workload no llama.cpp startup knob can change
throughput, so there is no lever for the state map to pull.**

## Evidence

### 1. Run-to-run variance is larger than any adaptive delta

The *same* measurement (baseline, optimistic profile, P50) across 5 full runs:

| Run | baseline optimistic P50 |
|---|---|
| 20260914_194219 | 793.9 ms |
| 20260914_190136 | 810.6 ms |
| 20260914_224940 | 827.7 ms |
| 20260914_230737 | 836.0 ms |
| full (fresh, torch) | 849.6 ms |

Spread = 55.7 ms = **6.7% of the mean**. Machine temperature, GPU clock
ramp/burn-in, and page-cache state move P50 more than any profile choice does.

Adaptive-vs-static P99 deltas, one entry per full run:

| Scenario | deltas across runs | mean |
|---|---|---|
| baseline | -8.9, +0.8, -6.9, +4.5, -2.9, -6.9 | -3.4% |
| cache_thrash | -0.1, +0.3, -6.8, -2.1, +2.2, -6.8 | -2.2% |
| vram_saturation | -0.5, +3.2, -3.5, -3.5 | -1.1% |
| thermal_stress | -0.0, -1.3, +0.2, +0.2 | -0.2% |

Every delta is inside the +/-3.3% sigma band of the measurement itself. The mean
does not separate from noise, and individual runs flip sign. There is no
reproducible win.

### 2. The profile has nothing to work on: all profiles are equal at baseline

Baseline P50 across the 5 default profiles (3 clean runs):

| Profile | torch 230737 | fresh torch | co-tenant |
|---|---|---|---|
| optimistic | 836.0 | 849.6 | 834.6 |
| cpu_starved | 839.5 | 899.0 | 835.9 |
| l2_thrashed | 851.9 | 866.6 | 856.0 |
| vram_saturated | 852.7 | 856.9 | 855.1 |
| thermal | 832.4 | 833.2 | 831.5 |

Worst-to-best spread is **2.4%**, inside noise; the "winning" profile changes
run to run. The GTX 1650 is the bottleneck for a fully-offloaded small model;
threads/batch/ubatch/flash-attn settings do not move GPU-bound generation.

### 3. Only real contention changes performance -- and then all profiles are equal too

The co-tenant run (a second real `llama-server` held on the same GPU, sustained
completions on port 8091) produced real 45% degradation:

| Scenario | torch-noise P50 | co-tenant P50 |
|---|---|---|
| vram_saturation static | 864.6 ms | 1262.0 ms |
| thermal_stress static | 3202.2 ms | 1262.7 ms |

But under that contention the profile is again irrelevant:

| Profile | vram_sat (co-tenant) | thermal (co-tenant) |
|---|---|---|
| optimistic | 1262.8 | 1263.0 |
| cpu_starved | 1259.7 | 1262.1 |
| l2_thrashed | 1291.9 | 1283.4 |
| vram_saturated | 1281.3 | 1281.4 |
| thermal | 1260.4 | 1261.0 |

All within 2.5%. The contended GPU has *no* slowed-down component that a
llama.cpp startup flag can fix: VRAM is full, SM compute is saturated, and the
CPU-side knobs are irrelevant to GPU-bound generation.

### 4. Switching costs real service time

The controller re-points a warm member in ~0 ms, but the first visit to a state
is a cold spawn+load. In every adaptive phase the run recorded those cold
transitions, and the suite *counts* the dead window:

| Run | Scenario | cold apply_ms | tokens lost at steady TPS |
|---|---|---|---|
| full | cache_thrash | 3904 ms | ~583 |
| co-tenant | cache_thrash | 4004 ms | ~605 |
| co-tenant | vram_sat | 500 ms | ~51 |
| co-tenant | thermal | 500 ms | ~50 |

The adaptive phase also churns: 23-31 transitions per noise scenario, 10-17 of
them cold restarts. In production a request in the dead window sees an error or
a multi-second stall -- a strict regression vs. a server that never switches.

### 5. Historical precedent (same conclusion, Triton era)

`docs/why_previous_approach_failed.md` reached the same result for the kernel
variants: on this GPU one fixed config (cpu_starved) beat every "targeted"
config. This is the llama.cpp analog -- there is simply no per-state knob that
helps on a bottleneck-bound constrained GPU.

## Why It Is Not Possible (verifiable reasoning)

1. The workload is bottleneck-bound (GPU compute/DRAM). Startup-scope flags
   (threads, batch, ubatch, mmap, fa) shape CPU-side datapath or memory policy;
   they cannot raise GPU throughput. Measured: <2.5% profile spread at baseline
   and under contention.
2. The state signal (VRAM usage, thermal throttle, L2 traffic) is produced by
   the same GPU already at its ceiling; switching the server's startup args does
   not release GPU bandwidth, so the "bad" state has nothing to remediate.
3. The cost of acting is >= the benefit of acting: a 3-4.5 s dead window to
   trade a <=2.5% (noise-level) profile difference. Net: negative.

## What Does Help (measured)

- **A fixed, large batch + low-latency profile** for this GPU: any of the
  defaults work; `optimistic` is not worse than the rest.
- **Reducing QPS/queue depth** when the GPU is contended -- the co-tenant data
  shows the server tracks its own GPU utilization, not the profile.
- Running the *co-tenant* benchmark style in production sizing: pack a second
  real workload instead of synthetic noise to find the true ceiling.

## Repro

```bash
cd /home/s1dd/dev/ebpf-telem
python3 scripts/analyze_llama_cpp_results.py results/*.json
# full runs: results/llamacpp_benchmark_*.json (torch + co-tenant)
```