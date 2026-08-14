# vLLM Plugin

## Status

> **The vLLM `AttentionBackend` integration below is NOT implemented.** The
> repository ships only the standalone `ShmReader` + `AdaptiveDispatcher`
> classes (`vllm_plugin/`), which the benchmarks use directly. There is no
> `AdaptiveAttentionBackend` class and no vLLM registry wiring in this repo.
> The "Integration with vLLM" section is a *proposal* for how to wire it up,
> unverified against any vLLM release.

## Overview

The vLLM plugin provides adaptive attention dispatch for vLLM inference serving.
It reads the hardware state atom from shared memory (written by the telemetry
daemon) and routes each attention computation to the appropriate pre-compiled
Triton kernel variant.

## Components

### Shared Memory Reader (`vllm_plugin/shm_reader.py`)

Maps the 1-byte shared memory file as read-only and provides a `read_state()`
method that returns the current `HardwareState` enum value.

```python
reader = ShmReader("/dev/shm/ebpf-telem-state")
reader.open()
state = reader.read_state()  # Returns HardwareState.OPTIMISTIC (0) through GPU_THERMAL_THROTTLED (4)
reader.close()
```

The reader uses `mmap.mmap` with `MAP_SHARED` and `PROT_READ` for zero-copy
access to the daemon's state atom. The file descriptor is opened with `O_RDONLY`.

The SHM path can be overridden via the `EBPF_TELEM_SHM` environment variable.

### Adaptive Dispatcher (`vllm_plugin/dispatcher.py`)

The main integration point. Reads state from shared memory at each call and
dispatches to the matching kernel:

```python
dispatcher = AdaptiveDispatcher()
output = dispatcher.dispatch_attention(Q, K, V, IS_CAUSAL=True)
```

The dispatcher tracks:
- Current state (for detecting transitions)
- Transition count (for logging and benchmarking)
- Time since last transition (for monitoring)

State transitions are logged at INFO level with the transition count and elapsed
time since the previous transition.

## Integration with vLLM

### Method

The plugin integrates as a new `AttentionBackend` subclass in vLLM's attention
dispatch system:

```python
class AdaptiveAttentionBackend(AttentionBackend):
    @staticmethod
    def get_impl_cls():
        return AdaptiveAttentionImpl

class AdaptiveAttentionImpl(AttentionImpl):
    def __init__(self, ...):
        self.dispatcher = AdaptiveDispatcher()

    def forward(self, layer, query, key, value, kv_cache, metadata, output):
        return self.dispatcher.dispatch_attention(
            query, key, value, IS_CAUSAL=...
        )
```

### Dispatch Point

The dispatcher reads shared memory at the **start of each DecoderLayer.forward()**.
This is the right granularity because:

1. State is checked once per Transformer layer (not per-token), amortizing the
   SHM read cost over the entire layer computation
2. The daemon's 10ms polling interval is well-aligned with typical layer execution
   times (1-10ms depending on sequence length)
3. Kernel swap overhead is negligible (no recompilation, just different JIT code)

### Registration

Register the backend in vLLM's attention backend registry:

```python
# In vllm/v1/attention/backends/registry.py
@register_backend(AttentionBackendEnum.ADAPTIVE)
class AdaptiveAttentionBackend(...):
    ...
```

Then use it via CLI flag:

```bash
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-2-7b-hf \
    --attention-backend adaptive
```

## Standalone Usage

The plugin can be used outside vLLM for testing:

```python
from vllm_plugin.dispatcher import AdaptiveDispatcher

dispatcher = AdaptiveDispatcher()

# In your inference loop
for layer in model.layers:
    output = dispatcher.dispatch_attention(Q, K, V, IS_CAUSAL=True)
    # ... rest of layer computation

print(f"State transitions: {dispatcher.transition_count}")
dispatcher.shutdown()
```

## Direct Portfolio Usage

For benchmarks or testing without the daemon, use the kernel portfolio directly:

```python
from triton_kernels.portfolio import get_kernel_for_state, HardwareState

# Force a specific state
output = get_kernel_for_state(
    HardwareState.GPU_THERMAL_THROTTLED,
    Q=Q, K=K, V=V
)
```

## Error Handling

- If the SHM file does not exist, the reader falls back to `OPTIMISTIC` state
- If the state byte is out of range (not 0-4), defaults to `OPTIMISTIC`
- If the SHM mmap fails, the reader returns `OPTIMISTIC` on every call
- The dispatcher always has a fallback: if no kernel is registered for the
  current state, it uses the `OPTIMISTIC` kernel

## Dependencies

- `vllm_plugin/shm_reader.py` -- Python standard library only (`mmap`, `os`,
  `enum`)
- `vllm_plugin/dispatcher.py` -- `torch`, `triton_kernels` (for the portfolio)
- The kernel portfolio (`triton_kernels/`) needs `torch`, `triton`, and
  `nvidia-ml-py`
