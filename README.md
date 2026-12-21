# Attention & long context

An inspectable PyTorch study of exact tiled attention, causal sliding windows and rotary position embeddings. The goal is to make the memory/computation trade-off visible, then compare **measured** inference behavior with PyTorch scaled dot-product attention (SDPA). This is a research prototype, not a production FlashAttention implementation.

![Online softmax across tiles](docs/online-softmax.svg)

## What is implemented

- Online row-wise max, normalizer and value accumulator over key tiles. Inputs are `[B,H,N,D]`; self-attention only; final output is cast back to input dtype. Accumulation is float32, including for float64 inputs.
- Full or causal attention, optional causal window including the current token; adjacent-pair RoPE with position offset.
- Forward and gradient comparisons to SDPA, boundary tiles, mask and RoPE invariants in `tests/test_core.py`.
- An inference-only benchmark over 512 to 16,384 tokens by default; synchronized median wall time and CUDA peak allocated bytes, environment and OOM status in CSV. A plotting utility consumes real CSV only.

## Run

Install an appropriate official PyTorch build for your device first; then install this package and optional plotting extra in a virtual environment. Do not run the full sweep until a small correctness test has passed.

```bash
python -m pip install -e ".[plot]"
python -m unittest discover -s tests -v
python -m attention_lab.benchmark --device cpu --dtype float32 --lengths 64 128 --warmup 1 --repeats 2 --out smoke.csv
python -m attention_lab.benchmark --device cuda --dtype float16 --lengths 512 1024 2048 4096 8192 16384 --out benchmark.csv
python -m attention_lab.plot benchmark.csv --out figures
```

Add `--window 256` to compare a causal local window. SDPA receives an explicitly materialized boolean mask for that case, created before timing and included in baseline allocation; causal full SDPA uses `is_causal=True`. Backend dispatch is automatic, not forced; record the selected environment and profile separately before attributing behavior to a kernel. Peak allocated is a PyTorch allocator statistic, not total board memory. Baseline includes input tensors and any full mask; setup is excluded from latency. Repeat independently under controlled GPU load, record driver and clocks, and report OOM or failed rows rather than omitting them. The plotter rejects mixed conditions and duplicate method/length pairs.

## Interpretation & limitations

This implementation uses ordinary PyTorch operations and Python loops, not a fused Triton kernel or FlashAttention. It can be much slower than optimized SDPA, and autograd may retain intermediates, so inference memory observations do not establish training memory complexity. It supports no padding, dropout, cross-attention, grouped query attention or KV cache. FP32 accumulation and reduction order can differ from SDPA. Long sweeps can be slow or exhaust memory. No performance numbers are claimed until actually measured. RoPE is an independent primitive and is not applied by the benchmark.

Long-context alternatives change different parts of the problem: Longformer uses local and global sparse attention; BigBird combines local, random and global connections; Linformer projects the sequence dimension to a lower rank. Their accuracy and connectivity trade-offs are model- and task-dependent, unlike the exact tiled computation here. This project does not implement those baselines.

## References

- Dao et al., [FlashAttention](https://arxiv.org/abs/2205.14135): IO-aware exact attention and online softmax.
- [GPU MODE](https://www.youtube.com/@GPUMODE): GPU programming and kernel education.
- [Longformer](https://arxiv.org/abs/2004.05150), [BigBird](https://arxiv.org/abs/2007.14062), [Linformer](https://arxiv.org/abs/2006.04768) and [RoFormer / RoPE](https://arxiv.org/abs/2104.09864).
- [PyTorch SDPA](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).

## Status

Source and tests are a work in progress. No measured speedup, benchmark result or GPU validation is asserted in this repository until runs are recorded and reviewed.

The static index.html can be served from the repository root, including via GitHub Pages. CPU unit tests passed locally; GPU performance and long-context measurements remain to be run independently.
