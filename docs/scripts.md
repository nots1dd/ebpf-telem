# Utility Scripts

## Overview

The `scripts/` directory contains setup, benchmarking, and analysis utilities.

## Scripts

### `setup_env.sh`

Sets up the complete development environment:

```bash
bash scripts/setup_env.sh
```

Performs:
1. Checks for required tools: `clang`, `bpftool`, `make`, `cc`
2. Installs `libbpf-dev`, `libelf-dev`, `zlib1g-dev` if missing
3. Checks for CUDA toolkit (`nvcc`)
4. Creates Python virtual environment in `triton-env/`
5. Installs Python dependencies: `torch`, `triton`, `nvidia-ml-py`
6. Builds eBPF programs: `cd ebpf && make`
7. Builds the daemon: `cd daemon && make`
8. Prints the `setcap` command needed to grant the daemon capabilities

### `run_benchmark.sh`

Runs the full benchmark suite with the daemon:

```bash
bash scripts/run_benchmark.sh
```

Performs:
1. Creates timestamped output directory in `results/`
2. Starts the daemon in background (no sudo; the binary carries file caps)
3. Waits 2 seconds for daemon initialization
4. Runs `benchmarks/run_all.py` with 200 iterations
5. Stops the daemon
6. Prints the path to results and analysis command

Output structure:
```
results/
  benchmark_YYYYMMDD_HHMMSS.json   # Benchmark results
  metrics_YYYYMMDD_HHMMSS/          # Per-run GPU metrics (if enabled)
```

### `analyze_results.py`

Analyzes benchmark results and generates comparison reports:

```bash
triton-env/bin/python scripts/analyze_results.py benchmark_results.json
```

Can process multiple files:
```bash
triton-env/bin/python scripts/analyze_results.py results/benchmark_*.json
```

Produces four analysis tables:

1. **Kernel Performance by Noise Scenario**: Average P50/P99/TPS for each kernel
   across all seq_len/batch_size configurations, grouped by noise scenario.

2. **Best Kernel per Scenario**: Identifies which kernel achieves the lowest P99
   for each noise scenario, comparing against the static optimistic baseline.

3. **Adaptive Dispatch Analysis**: Compares static (always-optimistic) vs adaptive
   (state-matched) dispatch across all scenarios, showing P99 change and TPS change.

4. **Per-Config Breakdown**: Detailed results for each seq_len x batch_size
   combination, showing all kernel/scenario combinations.

Requires the `tabulate` package:
```bash
triton-env/bin/python -m pip install tabulate
```

## Running the Full Workflow

```bash
# 1. Setup environment (one-time)
bash scripts/setup_env.sh

# 2. Run benchmarks
bash scripts/run_benchmark.sh

# 3. Analyze results
triton-env/bin/python scripts/analyze_results.py results/benchmark_*.json
```

## Manual Benchmark Execution

For more control over benchmark parameters:

```bash
source triton-env/bin/activate

# Start daemon separately (set caps once after build: sudo setcap cap_perfmon,cap_bpf=ep ./daemon/ebpf-telem-daemon)
./daemon/ebpf-telem-daemon &

# Run benchmarks with custom parameters
python -m benchmarks.run_all \
    --output my_results.json \
    --num-iterations 100 \
    --num-warmup 10

# Analyze
python scripts/analyze_results.py my_results.json
```
