from .attention_optimistic import _launch


def flash_attn_vram_saturated(Q, K, V, IS_CAUSAL=False, BLOCK_M=64, BLOCK_N=32, num_warps=4, num_stages=1):
    return _launch(Q, K, V, IS_CAUSAL, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=num_warps, num_stages=num_stages)
