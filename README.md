# ebpf-telem: Telemetry-Guided Adaptive LLM Serving

Adaptive LLM inference on constrained GPUs (target: GTX 1650, 4 GB VRAM),
driven by eBPF/proc + NVML telemetry. A C daemon classifies the machine into
one of five hardware states; a Python controller adapts the serving stack -
admission control, CPU affinity, or an instant switch between pre-warmed
llama-server profiles - with no server restart on the hot path.

> Design docs: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (what and why),
> [docs/INTERFACES.md](docs/INTERFACES.md) (contracts),
> [docs/METHODOLOGY.md](docs/METHODOLOGY.md) (how claims are measured),
> [docs/POSTMORTEM_V1.md](docs/POSTMORTEM_V1.md) (why the previous
> restart-based design was replaced). DESIGN.md is the original v1 design,
> kept for reference.

## Quickstart

```bash
# 1. Build everything (checks deps, builds eBPF probe, daemon, noise tools)
bash scripts/setup.sh

# 2. (Recommended) let the daemon load eBPF + read LLC counters:
sudo setcap cap_bpf,cap_perfmon+ep daemon/ebpf-telem-daemon
#    Without this the daemon still works, degraded to /proc + NVML metrics.

# 3. Run the live demo (~3 min, guided, self-cleaning)
bash scripts/demo.sh

# 4. Or run the components by hand:
bash scripts/run_daemon.sh &        # telemetry daemon
bash scripts/run_controller.sh &    # controller + warm pool + proxy :8100
curl -s http://127.0.0.1:8100/completion -H 'Content-Type: application/json' \
     -d '{"prompt":"Hello","n_predict":32}'

# 5. Benchmarks (paired static-vs-adaptive, interleaved):
bash scripts/run_benchmarks.sh --all --quick    # smoke pass
bash scripts/run_benchmarks.sh --all --full     # publication-quality
bash scripts/run_benchmarks.sh vram_pressure    # one scenario
```

Every script has a detailed `-h`.

## Tests

```bash
make -C daemon test                          # 27 C unit tests (filters, state machine, pidfile)
python3 -m unittest discover -s tests -v     # 56 Python tests (no GPU needed)
```

## What is measured

Six scenarios, each comparing a STATIC full-offload llama-server against the
ADAPTIVE stack under identical, interleaved noise (see docs/METHODOLOGY.md):
telemetry overhead, CPU contention, VRAM pressure (availability win),
GPU compute contention (tail-latency win), thermal load, and mixed.
Results land in `results/` as JSON + human summaries.
