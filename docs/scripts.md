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

### `setup_llama_cpp.sh`

Builds llama.cpp (`llama-server`) for the adaptive inference runtime -- the
replacement for vLLM:

```bash
bash scripts/setup_llama_cpp.sh [--model-url <gguf-url>]
```

Performs:
1. Clones `ggml-org/llama.cpp` (or reuses `$LLAMA_CPP_DIR` if set)
2. Builds with CMake; enables CUDA if `nvcc` is present, otherwise builds
   CPU-only (which is the point -- llama.cpp runs on constrained systems)
3. Optionally downloads a GGUF model with `--model-url`
4. Prints the path to `llama-server` and a smoke-test command

### `run_llama_cpp_benchmark.sh`

Runs the llama.cpp adaptive benchmark suite with the daemon:

```bash
bash scripts/run_llama_cpp_benchmark.sh /path/to/llama-server /path/to/model.gguf
```

Performs:
1. Starts the daemon (writes the live SHM state byte)
2. Runs `benchmarks/llama_cpp_runner.py` against the given server/model
3. Stops the daemon
4. Prints the path to results

### `run_benchmark.sh` (legacy Triton suite)

Runs the old Triton kernel benchmark suite with the daemon:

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

### llama.cpp (current runtime)

```bash
# 1. Build llama.cpp (one-time)
bash scripts/setup_llama_cpp.sh --model-url <gguf-url>

# 2. Build the daemon
cd daemon && make && cd ..
sudo setcap cap_perfmon,cap_bpf=ep daemon/ebpf-telem-daemon

# 3. Run the llama.cpp benchmark suite
bash scripts/run_llama_cpp_benchmark.sh llama.cpp/build/bin/llama-server /path/to/model.gguf
```

### Legacy Triton suite (reference)

```bash
# 1. Setup environment (one-time)
bash scripts/setup_env.sh

# 2. Run benchmarks
bash scripts/run_benchmark.sh

# 3. Analyze results
triton-env/bin/python scripts/analyze_results.py results/benchmark_*.json
```

## Manual Benchmark Execution (legacy Triton suite)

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
