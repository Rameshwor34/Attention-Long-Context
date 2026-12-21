"""Optional causal FP16 forward kernel. Dense, grouped or local self-attention."""
import torch
import triton
import triton.language as tl


@triton.jit
def _forward(Q, K, V, Out, N, GROUP: tl.constexpr, DIM: tl.constexpr,
             WINDOW: tl.constexpr, BLOCK: tl.constexpr, SCALE: tl.constexpr):
    block = tl.program_id(0)
    head = tl.program_id(1)
    rows = block * BLOCK + tl.arange(0, BLOCK)
    dims = tl.arange(0, DIM)
    qpos = head * N * DIM + rows[:, None] * DIM + dims[None, :]
    q = tl.load(Q + qpos, mask=rows[:, None] < N, other=0.)
    running_max = tl.full((BLOCK,), -float("inf"), tl.float32)
    denom = tl.zeros((BLOCK,), tl.float32)
    accum = tl.zeros((BLOCK, DIM), tl.float32)
    kv_base = (head // GROUP) * N * DIM
    first = 0
    if WINDOW > 0:
        first = tl.maximum(0, block * BLOCK - WINDOW + 1) // BLOCK * BLOCK
    for start in range(first, (block + 1) * BLOCK, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        pos = kv_base + cols[:, None] * DIM + dims[None, :]
        key = tl.load(K + pos, mask=cols[:, None] < N, other=0.)
        val = tl.load(V + pos, mask=cols[:, None] < N, other=0.)
        score = tl.dot(q, tl.trans(key)) * SCALE
        visible = (cols[None, :] <= rows[:, None]) & (cols[None, :] < N)
        if WINDOW > 0:
            visible = visible & (cols[None, :] > rows[:, None] - WINDOW)
        score = tl.where(visible, score, -float("inf"))
        peak = tl.maximum(running_max, tl.max(score, 1))
        # Narrow windows may mask the entire first tile for some query rows.
        safe_peak = tl.where(peak == -float("inf"), 0., peak)
        rescale = tl.exp(running_max - safe_peak)
        weights = tl.exp(score - safe_peak[:, None])
        denom = denom * rescale + tl.sum(weights, 1)
        accum = accum * rescale[:, None] + tl.dot(weights.to(tl.float16), val)
        running_max = peak
    tl.store(Out + qpos, accum / denom[:, None], mask=rows[:, None] < N)


def fused_attention(q, k, v, *, window=None):
    if window is not None and (type(window) is not int or window < 1):
        raise ValueError("window must be a positive integer")
    for t in (q, k, v):
        if t.ndim != 4 or not t.is_contiguous() or t.dtype != torch.float16 or not t.is_cuda:
            raise ValueError("contiguous CUDA FP16 [batch, heads, tokens, dim] required")
        if t.device != q.device or t.requires_grad:
            raise ValueError("inference only on one device")
    batch, heads, n, dim = q.shape
    if (not all(q.shape) or k.shape != v.shape or k.shape[0] != batch or k.shape[2:] != q.shape[2:]
            or not k.shape[1] or heads % k.shape[1] or dim not in (32, 64, 128)):
        raise ValueError("incompatible head counts, dimensions or lengths")
    if max(q.numel(), k.numel()) >= 2**31:
        raise ValueError("tensor exceeds kernel indexing range")
    out = torch.empty_like(q)
    with torch.cuda.device(q.device):
        _forward[(triton.cdiv(n, 64), batch * heads)](
            q, k, v, out, n, heads // k.shape[1], dim, min(window or 0, n), 64, dim ** -.5)
    return out
