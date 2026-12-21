"""Inference-only wall-time and CUDA allocator benchmark against PyTorch SDPA."""
import argparse
import csv
import platform
import statistics
import time
import torch
import torch.nn.functional as F
from attention_lab.core import tiled_attention


def sync(device):
    if device.type == "cuda": torch.cuda.synchronize(device)


def sample(n, method, args, device):
    torch.manual_seed(args.seed)
    dtype = getattr(torch, args.dtype)
    q = torch.randn(1, args.heads, n, args.dim, device=device, dtype=dtype)
    k = torch.randn(1, args.kv_heads, n, args.dim, device=device, dtype=dtype); v = torch.randn_like(k)
    mask = None
    if method == "sdpa" and args.window:
        i = torch.arange(n, device=device)[:, None]
        j = torch.arange(n, device=device)[None, :]
        mask = (j <= i) & (j > i - args.window)
    def invoke():
        if method == "triton":
            from .fused import fused_attention
            return fused_attention(q, k, v, window=args.window)
        if method == "tiled":
            return tiled_attention(q, k, v, block_q=args.tile, block_k=args.tile, causal=True, window=args.window)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None, dropout_p=0.0, **({"enable_gqa": True} if args.kv_heads != args.heads else {}))
    with torch.inference_mode():
        for _ in range(args.warmup): invoke()
        sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            baseline = torch.cuda.memory_allocated(device)
        else: baseline = None
        samples = []
        for _ in range(args.repeats):
            sync(device); start = time.perf_counter(); out = invoke(); sync(device)
            samples.append((time.perf_counter() - start) * 1000)
            del out
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    return statistics.median(samples), baseline, peak


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lengths", type=int, nargs="+", default=[512, 1024, 2048, 4096, 8192, 16384])
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float16")
    p.add_argument("--heads", type=int, default=4); p.add_argument("--kv-heads", type=int, default=None); p.add_argument("--dim", type=int, default=64)
    p.add_argument("--tile", type=int, default=128); p.add_argument("--window", type=int)
    p.add_argument("--warmup", type=int, default=2); p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=17); p.add_argument("--out", default="benchmark.csv")
    p.add_argument("--triton", action="store_true", help="include optional CUDA FP16 forward kernel")
    a = p.parse_args(); a.kv_heads = a.heads if a.kv_heads is None else a.kv_heads
    if min(a.lengths + [a.heads, a.kv_heads, a.dim, a.tile, a.repeats]) < 1 or a.warmup < 0 or (a.window is not None and a.window < 1) or a.heads % a.kv_heads != 0: p.error("sizes must be positive and heads divisible by kv-heads")
    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available(): p.error("CUDA unavailable")
    if a.triton and (a.dtype != "float16" or device.type != "cuda" or a.dim not in (32, 64, 128) or a.warmup < 1):
        p.error("Triton requires CUDA FP16, dimension 32/64/128 and at least one warmup")
    methods = ("sdpa", "tiled", "triton") if a.triton else ("sdpa", "tiled")
    fields = ["method", "length", "heads", "kv_heads", "dim", "dtype", "device", "device_name", "window", "tile", "warmup", "repeats", "seed", "median_ms", "baseline_bytes", "peak_allocated_bytes", "torch_version", "platform", "tf32_matmul", "status"]
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for n in a.lengths:
            for method in methods:
                row = dict(method=method, length=n, heads=a.heads, kv_heads=a.kv_heads, dim=a.dim, dtype=a.dtype, device=a.device, device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(), window=a.window or "", tile=64 if method == "triton" else a.tile, warmup=a.warmup, repeats=a.repeats, seed=a.seed, torch_version=torch.__version__, platform=platform.platform(), tf32_matmul=torch.backends.cuda.matmul.allow_tf32, status="ok")
                try:
                    ms, base, peak = sample(n, method, a, device)
                    row.update(median_ms=ms, baseline_bytes=base, peak_allocated_bytes=peak)
                except torch.OutOfMemoryError:
                    row["status"] = "oom"
                    if device.type == "cuda": torch.cuda.empty_cache()
                except Exception:
                    row["status"] = "error"
                    writer.writerow(row); f.flush()
                    raise
                writer.writerow(row); f.flush(); print(row, flush=True)


if __name__ == "__main__": main()
