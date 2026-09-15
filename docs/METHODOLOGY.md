# Benchmark Methodology

Whole-run A/B comparison on a shared machine has several percent of run-to-run
drift (thermals, page cache, clock ramp) - often larger than the effect being
measured. The protocol below is designed so drift cannot masquerade as effect.

## Paired interleaved protocol

For every scenario and every repetition `i`:

1. Start the noise source (if any).
2. Run the STATIC arm for `--duration` seconds, collecting per-request latency
   and tok/s samples.
3. Run the ADAPTIVE arm for `--duration` seconds under the same noise.
4. Rep order alternates (rep 0: static-then-adaptive, rep 1:
   adaptive-then-static, ...) to cancel slow drift (thermals, page cache,
   clock ramp).
5. Stop noise, allow cooldown between reps.

STATIC arm: one `llama-server` with the full/optimistic profile, no daemon, no
controller (except `baseline_overhead`, where the arms are daemon+controller
ON vs OFF on an idle machine).

ADAPTIVE arm: daemon + controller + proxy running; clients always talk to the
same proxy endpoint (port 8100), so the arm difference is *only* whether
telemetry-driven actions occur. For STATIC the client talks to the pool's full
member port directly with no controller.

## Statistics (`benchmarks/stats.py`)

- Per arm: n, mean, P50/P95/P99 latency, mean tok/s, availability
  (fraction of requests completed without error).
- Paired: per-rep delta (adaptive - static) of the primary metric; bootstrap
  95% CI (percentile method, 10 000 resamples, seed fixed for
  reproducibility); Wilcoxon signed-rank p-value (normal approximation with
  continuity correction). A claim "adaptive helps" requires CI excluding 0 in
  the helpful direction.
- Also recorded: state transition count, dead-window ms (time with no healthy
  server), daemon telemetry path for alignment.

## Scenarios

| Scenario | Noise | Primary metric | Hypothesis |
|---|---|---|---|
| baseline_overhead | none | tok/s, daemon ON vs OFF | overhead < 5% |
| cpu_contention | cpu_hog 8 threads, cache mode | tok/s + P99 | adaptive (affinity) recovers throughput |
| vram_pressure | gpu_burn holding 3500 MB (free < full profile's ~635 MB) | availability + tok/s | static full-offload cannot serve; adaptive serves via reduced member |
| gpu_contention | gpu_burn matmul 90% duty | mean tok/s at concurrency 4 (P99 reported secondarily) | serializing in-flight work on a contended SM array raises useful throughput; queue-wait tail cost is reported honestly |
| thermal | gpu_burn sustained heat | peak temp, throttle time, sustained tok/s | low-power profile reduces thermal load |
| mixed | cpu_hog + gpu_burn | tok/s, P99, transitions | priority arbitration picks the right action; no oscillation |

## Real-world notes

- The co-tenant tool (`benchmarks/noise/cotenant.py`) uses a second real
  llama-server as the GPU competitor (production-faithful noise, not synthetic).
- Thermal throttling on a desktop GTX 1650 may not trigger below its 83 C
  slowdown threshold; the scenario reports actual temperatures and falls back
  to reporting the thermal-margin improvement. The daemon--controller pipeline
  for state 4 is additionally verified deterministically via `--simulate` and
  (if root) `nvidia-smi -lgc`.
