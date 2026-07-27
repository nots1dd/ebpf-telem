from .attention_optimistic import _launch


def flash_attn_cpu_starved(Q, K, V, IS_CAUSAL=False, BLOCK_M=32, BLOCK_N=16, num_warps=2, num_stages=1):
    return _launch(Q, K, V, IS_CAUSAL, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=num_warps, num_stages=num_stages)
