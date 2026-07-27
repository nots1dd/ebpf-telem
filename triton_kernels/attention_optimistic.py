import torch
import triton
import triton.language as tl


@triton.jit
def _flash_attn_kernel(
    Q, K, V, Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_oz, stride_oh, stride_om, stride_on,
    n_heads,
    scale,
    IS_CAUSAL: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SEQ_LEN: tl.constexpr,
    BLOCK_M: tl.constexpr = 64,
    BLOCK_N: tl.constexpr = 32,
):
    program_id = tl.program_id(0)
    bh = program_id // tl.cdiv(SEQ_LEN, BLOCK_M)
    b = bh // n_heads
    h = bh % n_heads

    start_m = (program_id % tl.cdiv(SEQ_LEN, BLOCK_M)) * BLOCK_M

    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = Q + b * stride_qz + h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    q = tl.load(q_ptrs, mask=offs_m[:, None] < SEQ_LEN, other=0.0)

    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    m_i = tl.full([BLOCK_M], value=float('-inf'), dtype=tl.float32)

    for start_n in range(0, SEQ_LEN, BLOCK_N):
        offs_n_cur = start_n + offs_n
        k_ptrs = K + b * stride_kz + h * stride_kh + offs_n_cur[None, :] * stride_kn + offs_d[:, None] * stride_kk
        v_ptrs = V + b * stride_vz + h * stride_vh + offs_n_cur[:, None] * stride_vn + offs_d[None, :] * stride_vk

        k = tl.load(k_ptrs, mask=offs_n_cur[None, :] < SEQ_LEN, other=0.0)
        v = tl.load(v_ptrs, mask=offs_n_cur[:, None] < SEQ_LEN, other=0.0)

        qk = tl.dot(q, k) * scale

        if IS_CAUSAL:
            mask = offs_m[:, None] >= offs_n_cur[None, :]
            qk = tl.where(mask, qk, float('-inf'))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])

        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16))
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

    out = acc / l_i[:, None]
    out_ptrs = Out + b * stride_oz + h * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_on
    tl.store(out_ptrs, out.to(tl.float16), mask=offs_m[:, None] < SEQ_LEN)


def _launch(Q, K, V, IS_CAUSAL, BLOCK_M, BLOCK_N, num_warps, num_stages):
    batch, n_heads, seq_len, head_dim = Q.shape
    Out = torch.empty_like(Q)
    grid = (batch * n_heads * triton.cdiv(seq_len, BLOCK_M),)
    _flash_attn_kernel[grid](
        Q, K, V, Out,
        Q.stride(0), Q.stride(1), Q.stride(2), Q.stride(3),
        K.stride(0), K.stride(1), K.stride(2), K.stride(3),
        V.stride(0), V.stride(1), V.stride(2), V.stride(3),
        Out.stride(0), Out.stride(1), Out.stride(2), Out.stride(3),
        n_heads,
        scale=head_dim ** -0.5,
        IS_CAUSAL=IS_CAUSAL,
        HEAD_DIM=head_dim,
        SEQ_LEN=seq_len,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return Out


def flash_attn_optimistic(Q, K, V, IS_CAUSAL=False, BLOCK_M=64, BLOCK_N=32, num_warps=4, num_stages=2):
    return _launch(Q, K, V, IS_CAUSAL, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=num_warps, num_stages=num_stages)
