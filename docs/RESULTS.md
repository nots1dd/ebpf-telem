# Results: GTX 1650 (4 GB), Qwen2.5-0.5B Q8_0, llama.cpp CUDA

Final full run: `results/final_all.log`, JSON per scenario in
`results/<scenario>_<ts>.json`. Protocol: paired interleaved arms (static vs
adaptive alternate within each rep), 6 reps per scenario, bootstrap 95% CI
(10k resamples) + Wilcoxon signed-rank. Machine otherwise idle; daemon ran
degraded (no CAP_BPF/CAP_PERFMON: runqueue + busy + NVML only, no LLC
counters - see "Reproduce" below).

## Headline numbers

| Scenario | Static | Adaptive | Paired delta (95% CI) | p | Verdict |
|---|---|---|---|---|---|
| baseline_overhead (tok/s) | 160.1 | 160.0 | -0.12 [-1.18, +0.79] | 0.83 | overhead < 1% (target < 5%) |
| cpu_contention (tok/s) | 71.9 | 71.7 | -0.13 [-1.93, +1.68] | 1.00 | parity |
| vram_pressure (availability) | 0.00 | 1.00 | +1.00 [1.00, 1.00] | 0.020 | **win: service survives** |
| vram_pressure (tok/s) | - (down) | 41.8 | - | - | serves via reduced member |
| gpu_contention (tok/s) | 34.9 | 50.2 | +15.3 [+14.9, +15.7] | 0.036 | **win: +44% throughput** |
| thermal (tok/s) | 40.9 | 40.9 | +0.06 [+0.04, +0.07] | 0.036 | parity (see note) |
| mixed (tok/s) | 36.2 | 36.5 | +0.29 [-0.56, +1.36] | 1.00 | parity |

Stability: 0 ms dead window in every adaptive arm of every scenario; zero
spurious transitions at idle; <= 2 transitions per rep under noise (no
oscillation).

## Interpretation

- **vram_pressure** is the structural win: when a co-tenant holds 3200 MB of
  the 4 GB card, a static full-offload `llama-server` fails to allocate and
  never serves a single token (availability 0.0 in 6/6 reps). The daemon sees
  free VRAM collapse (NVML), the controller's warm pool already holds a
  reduced-offload member (spawned sequentially so the critical member wins
  the allocation race), and the proxy re-points in ~0 ms: 100% availability
  at ~42 tok/s. This is an availability/class-of-outcome improvement, not a
  noise-level latency delta - the failure mode v1's postmortem pointed at.
- **gpu_contention**: with a foreign matmul burner saturating the SMs,
  admission control (1 in-flight request) raises useful throughput +44%.
  Honest tradeoff: P99 rises (10.7 s vs 2.1 s) because queued requests wait;
  under a contended GPU, serialized execution wastes less work per token.
  Reported, not hidden.
- **cpu_contention** is parity, consistent with the v1 postmortem: with the
  model fully GPU-offloaded, generation is GPU-bound, so CPU affinity +
  containment of the hog (the zero-cost OS levers) cannot recover throughput.
  The mechanism works (state fires, pin + contain apply, restore on exit) -
  there is simply nothing to win on this workload shape.
- **thermal**: the desktop GTX 1650 peaks at 60-61 C under sustained burn,
  far below its slowdown threshold, so the thermal path never activates on
  this machine. It is verified deterministically instead: daemon
  `--simulate` drives 0 -> 4 -> 0 (see tests/test_integration.py and the
  daemon unit tests), and the lowpower member is exercised in pool tests.
- **baseline_overhead**: telemetry + controller + proxy cost < 1% throughput
  (CI straddles 0) and produce zero false state transitions at idle - the
  EMA/hysteresis/dwell pipeline does its job.

## Reproduce

```bash
bash scripts/setup.sh                 # build daemon, eBPF probe, noise tools
sudo setcap cap_bpf,cap_perfmon+ep daemon/ebpf-telem-daemon   # optional: eBPF + LLC counters
bash scripts/run_benchmarks.sh --all --full     # ~75 min; results/ JSON + log
bash scripts/run_benchmarks.sh --all --quick    # ~12 min smoke version
bash scripts/demo.sh                            # ~2 min guided live demo
```
