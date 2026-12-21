# Attention & long context

[**Open website**](https://rameshwor34.github.io/Attention-Long-Context/) Â· [Research & protocol](https://rameshwor34.github.io/Attention-Long-Context/research.html)

Study tiled online softmax, causal sliding windows, grouped-query attention and rotary embeddings with an inspectable PyTorch implementation.

## Optional fused GPU path

[Kernel](attention_lab/fused.py) · [Three-way measurements](docs/fused/) · [Independent sampled output checks](docs/fused/checks.csv)

The default entry points keep working without Triton. The optional kernel accepts contiguous CUDA FP16 tensors with head dimension 32, 64 or 128. It supports causal full, grouped and sliding-window forward passes with 64 by 64 tiles, FP32 running state and FP16 dot-product inputs. It rejects tensors requiring gradients. Training still uses the PyTorch implementation.

On this Windows machine the isolated package was triton-windows 3.6.0.post26. The compiler was the wheel's runtime/tcc/tcc.exe selected with CC. The package warned that it could not locate a system CUDA toolkit. Bundled tools successfully compiled and executed the kernel. Run the unit tests and the sampled FP32 checks before timing.

~~~sh
python -m unittest discover -s tests -v
python -m attention_lab.check_rows --triton > fused-checks.csv
python -m attention_lab.benchmark --triton --tile 256 --warmup 1 --repeats 3 --out fused-causal.csv
python -m attention_lab.benchmark --triton --tile 256 --warmup 1 --repeats 3 --kv-heads 2 --out fused-grouped.csv
python -m attention_lab.benchmark --triton --tile 256 --warmup 1 --repeats 3 --kv-heads 2 --window 512 --out fused-window.csv
~~~

The three-way sweep logged 54 successful rows. Its maximum sampled absolute error was below 0.000234. Compilation is excluded by warm-up. CPU background work, GPU clocks and memory pressure were uncontrolled. Explicit masking and backend dispatch affect the grouped baseline. Treat these timings as observations from one laptop session.

## Measured FP16 sweep

Run each command on CUDA. The three CSV files under [docs/roadmap](docs/roadmap/) record six lengths from 512 to 16,384 with matched inputs for each method. Every timing uses one warm-up and three repeats on an RTX 5060 Laptop GPU.

~~~sh
python -m attention_lab.benchmark --tile 256 --warmup 1 --repeats 3 --out causal.csv
python -m attention_lab.benchmark --tile 256 --warmup 1 --repeats 3 --kv-heads 2 --out grouped.csv
python -m attention_lab.benchmark --tile 256 --warmup 1 --repeats 3 --kv-heads 2 --window 512 --out window.csv
python -m attention_lab.check_rows > checks.csv
~~~

The independent FP32 row check covered the first, boundary, midpoint and last positions in every condition. Maximum absolute difference was 0.000234 or less. This is sampled verification. Unit tests also compare complete small tensors and gradients. All 36 timing rows succeeded. Grouped SDPA peaked above 10 GB allocated, beyond dedicated VRAM. Backend selection, possible paging and the explicit window mask limit generalization. The tiled path uses PyTorch operators. The separate fused sweep below uses the same length grid.

![Online softmax across tiles](docs/online-softmax.svg)

## What is implemented

- Online row-wise max, normalizer and value accumulator over key tiles. Q uses `[B,Hq,N,D]`, K/V use `[B,Hkv,N,D]`, and Hq must be a positive multiple of Hkv; self-attention only; final output is cast back to input dtype. Accumulation is float32, including for float64 inputs.
- Full or causal attention, optional causal window including the current token; adjacent-pair RoPE with position offset.
- Forward and gradient comparisons to SDPA, boundary tiles, mask and RoPE invariants in `tests/test_core.py`; grouped-head comparisons in `tests/test_gqa.py`.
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

For grouped-query attention, add `--heads 4 --kv-heads 2` to a benchmark command. Omitting `--kv-heads` retains equal heads. The SDPA comparison requires a PyTorch build and backend that support `enable_gqa` for unequal heads. The tiled reference repeats K/V within each tile; it is not an optimized fused GQA kernel. CSV rows record both head counts, and the plotter rejects mixed head configurations. Older CSVs without `kv_heads` are treated as equal-head runs. OOMs are recorded and the sweep attempts the next method; other exceptions write an `error` row and abort with a traceback. Keep the terminal log for the error details.

## Interpretation & limitations

The reference path uses ordinary PyTorch operations and Python loops, not a fused Triton kernel or FlashAttention. It can be much slower than optimized SDPA, and autograd may retain intermediates, so inference memory observations do not establish training memory complexity. It supports no padding, dropout, cross-attention or KV cache. FP32 accumulation and reduction order can differ from SDPA. Long sweeps can be slow or exhaust memory. RoPE is an independent primitive and is not applied by the benchmark.

Long-context alternatives change different parts of the problem: Longformer uses local and global sparse attention; BigBird combines local, random and global connections; Linformer projects the sequence dimension to a lower rank. Their accuracy and connectivity trade-offs are model- and task-dependent, unlike the exact tiled computation here. This project does not implement those baselines.

## References

- Dao et al., [FlashAttention](https://arxiv.org/abs/2205.14135): IO-aware exact attention and online softmax.
- [GPU MODE](https://www.youtube.com/@GPUMODE): GPU programming and kernel education.
- [Longformer](https://arxiv.org/abs/2004.05150), [BigBird](https://arxiv.org/abs/2007.14062), [Linformer](https://arxiv.org/abs/2006.04768) and [RoFormer / RoPE](https://arxiv.org/abs/2104.09864).
- [PyTorch SDPA](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).

## Exploratory GPU smoke (2026-12-21)

One local run on NVIDIA GeForce RTX 5060 Laptop GPU, PyTorch 2.11.0+cu128, Windows 11. Batch 1, 4 heads, dimension 64, FP16, causal, no window, 256x256 tiles, seed 17; one warmup and three timed repeats per method and length. CUDA was synchronized. SDPA backend was selected by PyTorch, not recorded explicitly. This is an integration/performance sanity check, not a controlled multi-run comparison. Laptop clocks and background load were not controlled.

Before the sweep a single CUDA FP16 causal case (1x2x127x64, Q=K=V) matched SDPA within atol=rtol=0.01. That does not establish correctness for every shape, mask or gradient. CPU forward/gradient unit tests cover additional cases.

These absolute process allocator peaks include live input/output tensors and the benchmark allocation pattern; they are not device-wide VRAM or net incremental memory. In this run the unfused Python-loop implementation was substantially slower than automatically selected SDPA. Do not extrapolate to fused FlashAttention, training, other hardware or backend configurations.

[Raw CSV](docs/gpu-smoke/measurements.csv) | [Latency SVG](docs/gpu-smoke/median_ms.svg) | [Peak allocation SVG](docs/gpu-smoke/peak_allocated_bytes.svg)

![Exploratory synchronized median latency by sequence length](docs/gpu-smoke/median_ms.svg)

![Exploratory CUDA process peak allocation by sequence length](docs/gpu-smoke/peak_allocated_bytes.svg)

Reproduce with `python -m attention_lab.benchmark --lengths 512 1024 2048 4096 8192 16384 --device cuda --dtype float16 --heads 4 --dim 64 --tile 256 --warmup 1 --repeats 3 --out measurements.csv`, then `python -m attention_lab.plot measurements.csv --out figures`. Repeat on an isolated machine and record clocks, backend and variability before drawing conclusions.

The static `index.html` is deployable from the repository root. The page separates the reference and optional fused measurements.

## Sliding-window GPU run (2026-12-21)

With a **256-token causal window** at 16,384 tokens, SDPA finished sooner and tiled attention used less peak allocation.

| Method | Median latency | Peak CUDA allocation |
| --- | ---: | ---: |
| SDPA with dense mask | 22.43 ms | 808.4 MiB |
| Tiled | 74.61 ms | 50.7 MiB |

The SDPA call uses a dense boolean mask that alone occupies 256 MiB at this length. Mask construction happens before timing and peak reset. The live mask counts toward the peak. Tiled attention starts at the first key tile that intersects the window and masks individual positions within each tile. These results apply to this specific mask strategy. A backend with native local attention may behave differently.

[All 12 measurements](docs/gpu-window/measurements.csv) Â· [Latency](docs/gpu-window/median_ms.svg) Â· [Peak allocation](docs/gpu-window/peak_allocated_bytes.svg)

The run used the same laptop GPU, dimensions, precision, seed and repeat counts as the full causal sweep. Driver 610.74 reported SM/memory clocks of 1815/11001 MHz before and 2715/12001 MHz after the run. Clocks and background load varied. PyTorch selected the backend automatically. The CUDA parity test compares independent Q, K and V against SDPA at 769 tokens with windows of 1, 255, 256, 257 and 1024 (absolute and relative tolerances 0.01).

```bash
python -m unittest discover -s tests -v
python -m attention_lab.benchmark --device cuda --dtype float16 --tile 256 --window 256 --warmup 1 --repeats 3 --out window.csv
python -m attention_lab.plot window.csv --out window-figures
```
