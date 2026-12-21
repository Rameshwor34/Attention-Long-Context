"""Independent FP32 reference for selected rows of the CUDA timing inputs."""
import argparse
import csv
import sys
import torch
from .core import tiled_attention


@torch.inference_mode()
def verify(n, kv_heads, window, fused=False):
    torch.manual_seed(17)
    q = torch.randn(1, 4, n, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(1, kv_heads, n, 64, device=q.device, dtype=q.dtype)
    v = torch.randn_like(k)
    if fused:
        from .fused import fused_attention
        out = fused_attention(q, k, v, window=window)
    else:
        out = tiled_attention(q, k, v, block_q=256, block_k=256, causal=True, window=window)
    rows = sorted({i for i in (0, 255, 256, 511, 512, 513, n//2, n-1) if i < n})
    error = 0
    for i in rows:
        start = max(0, i-(window or n)+1)
        keys, values = [x[:, :, start:i+1].float().repeat_interleave(4//kv_heads, 1) for x in (k, v)]
        ref = ((q[:, :, i:i+1].float() @ keys.transpose(-2, -1)) / 8).softmax(-1) @ values
        actual = out[:, :, i:i+1].float()
        torch.testing.assert_close(actual, ref, atol=.002, rtol=.002)
        error = max(error, (actual-ref).abs().max().item())
    return len(rows), error


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--triton", action="store_true")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["length", "kv_heads", "window", "rows_checked", "max_abs_error"])
    for heads, window in [(4, None), (2, None), (2, 512)]:
        for n in (512, 1024, 2048, 4096, 8192, 16384):
            writer.writerow([n, heads, window, *verify(n, heads, window, args.triton)])
