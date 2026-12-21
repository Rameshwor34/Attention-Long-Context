"""Tiled online-softmax attention, educational PyTorch reference; not a fused kernel."""
import math
import torch


def tiled_attention(q, k, v, *, block_q=128, block_k=128, causal=False, window=None):
    """Self-attention on [batch, heads, sequence, dim]. Window includes current token."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k and v must be [B,H,N,D] tensors")
    if k.shape != v.shape or q.shape[0] != k.shape[0] or q.shape[2:] != k.shape[2:]:
        raise ValueError("q, k and v must share batch, sequence and dimension")
    if k.shape[1] == 0 or q.shape[1] == 0 or q.shape[1] % k.shape[1] != 0:
        raise ValueError("q heads must be a positive multiple of k/v heads")
    if q.device != k.device or q.device != v.device or q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("q, k and v must share device and dtype")
    if not q.is_floating_point() or q.shape[-2] == 0 or q.shape[-1] == 0:
        raise ValueError("expected nonempty floating point inputs")
    if block_q < 1 or block_k < 1:
        raise ValueError("tile sizes must be positive")
    if window is not None and (not causal or window < 1):
        raise ValueError("window must be positive and requires causal=True")
    n, d = q.shape[-2:]
    group_size = q.shape[1] // k.shape[1]
    outputs = []
    for qs in range(0, n, block_q):
        qe = min(qs + block_q, n)
        qb = q[..., qs:qe, :].float()
        shape = qb.shape[:-1] + (1,)
        m = torch.full(shape, -torch.inf, device=q.device, dtype=torch.float32)
        normalizer = torch.zeros_like(m)
        accumulator = torch.zeros_like(qb)
        qi = torch.arange(qs, qe, device=q.device)[:, None]
        # Round down so the first partially visible key tile is retained.
        first_key = max(0, qs - window + 1) if window is not None else 0
        first_tile = first_key // block_k * block_k
        for ks in range(first_tile, qe if causal else n, block_k):
            ke = min(ks + block_k, n)
            kb = k[..., ks:ke, :].float()
            vb = v[..., ks:ke, :].float()
            if group_size > 1:
                kb = kb.repeat_interleave(group_size, dim=1)
                vb = vb.repeat_interleave(group_size, dim=1)
            scores = (qb @ kb.transpose(-2, -1)) / math.sqrt(d)
            if causal:
                ki = torch.arange(ks, ke, device=q.device)[None, :]
                allowed = ki <= qi
                if window is not None:
                    allowed = allowed & (ki > qi - window)
                scores = scores.masked_fill(~allowed, -torch.inf)
            next_m = torch.maximum(m, scores.amax(dim=-1, keepdim=True))
            safe_m = torch.where(torch.isfinite(next_m), next_m, torch.zeros_like(next_m))
            old_scale = torch.where(torch.isfinite(m), torch.exp(m - safe_m), torch.zeros_like(m))
            weights = torch.exp(scores - safe_m)
            normalizer = normalizer * old_scale + weights.sum(dim=-1, keepdim=True)
            accumulator = accumulator * old_scale + weights @ vb
            m = next_m
        outputs.append((accumulator / normalizer).to(q.dtype))
    return torch.cat(outputs, dim=-2)


def apply_rope(x, *, base=10000.0, offset=0):
    """Rotate adjacent even/odd dimensions; positions are absolute offset..offset+N-1."""
    if x.ndim != 4 or x.shape[-1] % 2 or x.shape[-1] == 0 or offset < 0 or base <= 0:
        raise ValueError("expected [B,H,N,even D], positive base and nonnegative offset")
    d = x.shape[-1]
    inv = base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    angles = torch.arange(offset, offset + x.shape[-2], device=x.device, dtype=torch.float32)[:, None] * inv
    c, s = angles.cos(), angles.sin()
    even, odd = x[..., 0::2].float(), x[..., 1::2].float()
    return torch.stack((even*c - odd*s, even*s + odd*c), dim=-1).flatten(-2).to(x.dtype)
