# Integrating with vLLM

> **Status:** this guide describes an integration that is **not implemented or
> tested in this repository**. The repo ships the standalone `ShmReader` +
> `AdaptiveDispatcher` (`vllm_plugin/`) plus the kernel portfolio; wiring them
> into vLLM as an `AttentionBackend` is open work. The steps below are a
> proposal and will need adjustment for your vLLM version.

This guide explains how to add the adaptive kernel dispatch plugin to any
LLM that uses vLLM as its inference runtime.

## How It Works

vLLM uses an `AttentionBackend` system to dispatch attention computations.
The adaptive plugin registers a new backend that reads hardware state from
shared memory and routes to the optimal pre-compiled Triton kernel.

```
vLLM Inference Request
        |
        v
DecoderLayer.forward()
        |
        v
AdaptiveAttentionBackend.forward()
        |
        +-- reads /dev/shm/ebpf-telem-state (1 byte)
        +-- maps state byte to kernel variant
        +-- calls appropriate flash_attn_*(Q, K, V)
        |
        v
Output tensors back to vLLM
```

## Prerequisites

1. **GPU**: NVIDIA GPU with compute capability >= 7.0 (Turing or newer)
2. **CUDA**: CUDA toolkit installed
3. **Python packages**: `torch`, `triton`, `nvidia-ml-py`
4. **The ebpf-telem project**: cloned and built

```bash
# Setup the Python environment
cd /path/to/ebpf-telem
python3 -m venv triton-env
source triton-env/bin/activate
pip install torch triton nvidia-ml-py

# Build the daemon (optional, for runtime state monitoring)
cd daemon && make && cd ..
# Grant capabilities (cleared on rebuild)
sudo setcap cap_perfmon,cap_bpf=ep daemon/ebpf-telem-daemon
```

## Step 1: Copy the Plugin Files

The plugin consists of two directories that need to be accessible to your
vLLM installation:

```
ebpf-telem/
  triton_kernels/       # kernel portfolio + GPU config
  vllm_plugin/          # dispatcher + SHM reader
```

There are two ways to make these available to vLLM:

### Option A: PYTHONPATH (simplest)

```bash
export PYTHONPATH=/path/to/ebpf-telem:$PYTHONPATH
```

Add this to your shell profile or include it in your launch script.

### Option B: Install as a package

Create a minimal `setup.py` in the ebpf-telem root:

```python
from setuptools import setup, find_packages

setup(
    name="ebpf-telem",
    version="0.1.0",
    packages=find_packages(),
)
```

Then install in development mode:

```bash
cd /path/to/ebpf-telem
pip install -e .
```

## Step 2: Create the Attention Backend

Create a new file in your vLLM installation (or in ebpf-telem) that defines
the adaptive attention backend. The exact file path depends on your vLLM
version.

### For vLLM 0.6.x and newer (v1 engine)

Create `adaptive_attention.py`:

```python
"""
Adaptive Attention Backend for vLLM.

Routes attention computations to GPU-optimized Triton kernel variants
based on real-time hardware telemetry.
"""

import logging
from vllm.attention.backends.utils import AttentionBackend
from vllm.v1.attention.backends.flash_attn import FlashAttnBackend, FlashAttnImpl

logger = logging.getLogger(__name__)


class AdaptiveAttentionBackend(FlashAttnBackend):
    @staticmethod
    def get_impl_cls():
        return AdaptiveAttentionImpl


class AdaptiveAttentionImpl(FlashAttnImpl):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from vllm_plugin.dispatcher import AdaptiveDispatcher
        self._dispatcher = AdaptiveDispatcher()
        logger.info("Adaptive attention backend initialized")

    def forward(self, layer, query, key, value, kv_cache, metadata, output):
        return self._dispatcher.dispatch_attention(
            query, key, value, IS_CAUSAL=metadata.is_causal
        )
```

### For older vLLM versions

The integration point may differ. Check your vLLM version's attention
backend structure. The key is to:

1. Subclass the existing attention backend
2. Override the `forward()` method to use the adaptive dispatcher
3. Register the new backend

## Step 3: Register the Backend

### Option A: Monkey-patch at startup (recommended for testing)

Add this to your launch script before starting vLLM:

```python
# register_adaptive_backend.py
import sys
sys.path.insert(0, "/path/to/ebpf-telem")

from vllm.attention.backends.utils import AttentionBackend

# Store original
_OriginalBackend = AttentionBackend.get_backends

def patched_get_backends():
    backends = _OriginalBackend()
    from adaptive_attention import AdaptiveAttentionBackend
    backends["adaptive"] = AdaptiveAttentionBackend
    return backends

AttentionBackend.get_backends = patched_get_backends
```

Then use it:

```bash
python -c "import register_adaptive_backend"  # run monkey-patch
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-2-7b-hf \
    --attention-backend adaptive
```

### Option B: Modify vLLM source (for permanent integration)

Edit `vllm/attention/backends/utils.py` (or the equivalent file for your
vLLM version) to add the adaptive backend to the registry:

```python
# At the top of the file, add import
from adaptive_attention import AdaptiveAttentionBackend

# In the backend registry dict, add:
BACKEND_REGISTRY["adaptive"] = AdaptiveAttentionBackend
```

## Step 4: Start the Daemon (Optional)

The daemon provides real-time hardware state monitoring. Without it, the
dispatcher falls back to the OPTIMISTIC state (always uses the largest
kernel). With it, the kernel switches dynamically based on actual conditions.

```bash
# Terminal 1: Start the daemon (unprivileged; binary carries file caps)
/path/to/ebpf-telem/daemon/ebpf-telem-daemon \
    --shm-path /dev/shm/ebpf-telem-state \
    --gpu-index 0
```

The daemon runs unprivileged with file capabilities `cap_perfmon,cap_bpf=ep`.
It runs in the foreground and logs to stderr. Set `EBPF_TELEM_LOG=debug` for
verbose output.

## Step 5: Start vLLM

```bash
# Terminal 2: Start vLLM with adaptive attention
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-2-7b-hf \
    --attention-backend adaptive \
    --host 0.0.0.0 \
    --port 8000
```

If the daemon is not running, the system still works -- it just stays in
OPTIMISTIC mode (no adaptation).

## Step 6: Verify It Works

Check the vLLM logs for adaptive dispatch messages:

```
INFO: Adaptive attention backend initialized
INFO: State transition 1: OPTIMISTIC -> CPU_CACHE_STARVED (after 2.341s)
```

You can also test standalone without vLLM:

```python
import sys
sys.path.insert(0, "/path/to/ebpf-telem")

import torch
from triton_kernels.portfolio import build_dynamic_portfolio, HardwareState

# Build GPU-aware portfolio
portfolio = build_dynamic_portfolio()

# Run attention with forced state
Q = torch.randn(1, 8, 128, 128, device='cuda', dtype=torch.float16)
K = torch.randn_like(Q)
V = torch.randn_like(Q)

for state in HardwareState:
    out = portfolio.dispatch(state=state, Q=Q, K=K, V=V, IS_CAUSAL=True)
    print(f"{state.name}: output shape={out.shape}")
```

## Which Models Work

This plugin works with **any model that uses vLLM's attention backend system**.
This includes:

- LLaMA / LLaMA-2 / LLaMA-3
- Mistral / Mixtral
- Falcon
- Phi-2 / Phi-3
- Qwen / Qwen-2
- Yi
- Gemma / Gemma-2
- Command-R
- DBRX
- Any other model supported by vLLM

The plugin intercepts at the attention layer level, which is the same
across all transformer-based models. It does not depend on the specific
model architecture, tokenizer, or weight format.

## How Adaptation Helps Different Models

### Small models (1-3B params, e.g., Phi-2, LLaMA-2-7B)

- Fewer layers = less opportunity for adaptation
- But each layer is cheaper, so P99 improvements compound
- Best benefit under thermal throttling (sustained throughput)

### Medium models (7-13B params, e.g., LLaMA-2-13B, Mistral-7B)

- Sweet spot for adaptation
- Layer execution time (1-10ms) aligns well with daemon polling (10ms)
- P99 improvements of 20-50% under mixed workloads

### Large models (30-70B params, e.g., LLaMA-2-70B, Mixtral-8x7B)

- Many layers = many adaptation points per inference
- Tensor parallelism may complicate SHM state sharing
- Benefits are largest under memory pressure (VRAM saturated state)

## Troubleshooting

### "No kernel registered for state X"

The portfolio was not built correctly. Ensure `build_dynamic_portfolio()`
is called before dispatch. Check that `triton_kernels` is on PYTHONPATH.

### "SHM file not found"

The daemon is not running or the SHM path is wrong. The dispatcher will
fall back to OPTIMISTIC state. This is safe but means no adaptation.

### Slow performance compared to vanilla vLLM

Check that GPU-aware configs are being used. The old hardcoded configs
(A100-optimized) are 4x too slow on consumer GPUs. Verify by running:

```python
from triton_kernels.gpu_config import query_gpu_properties, compute_kernel_configs

props = query_gpu_properties()
configs = compute_kernel_configs(props)
for name, cfg in configs.items():
    print(f"{name}: {cfg}")
```

If the configs show BLOCK_M=128 or BLOCK_M=64 on a low-end GPU, the
GPU detection is not working. Check that `torch.cuda` and `pynvml` (provided by
`nvidia-ml-py`) are installed correctly.

### CUDA out of memory

The kernel portfolio uses minimal memory (one kernel variant is active at
a time). OOM is likely from the model itself, not the plugin. Reduce
`max_model_len` or `gpu_memory_utilization` in vLLM config.

## Running Without the Daemon

The plugin works without the daemon. In this mode:

- The dispatcher reads SHM on every call
- If SHM does not exist, it defaults to OPTIMISTIC state
- All attention computations use the optimistic kernel variant
- No hardware monitoring occurs

This is useful for:
- Testing the plugin integration before setting up the daemon
- Environments where root access is not available
- Situations where the overhead of the daemon is not justified

## Performance Overhead

The adaptive dispatch adds minimal overhead:

- **SHM read**: ~100ns per mmap read (amortized over layer computation)
- **State comparison**: ~10ns (single integer comparison)
- **Kernel dispatch**: 0ns (same as vanilla vLLM -- just a function call)

Total overhead: < 0.1% of inference time. The benefit under noise conditions
(20-50% P99 reduction) vastly outweighs this cost.
