"""Plot a single, homogeneous benchmark CSV; never invent missing measurements."""
import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv"); p.add_argument("--out", default="figures")
    a = p.parse_args()
    with open(a.csv, newline="", encoding="utf-8") as f: rows = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    if not rows: raise ValueError("no successful rows")
    if "kv_heads" not in rows[0]:
        for r in rows: r["kv_heads"] = r["heads"]
    if any(not r.get("kv_heads") for r in rows): raise ValueError("missing kv_heads")
    keys = ("heads", "kv_heads", "dim", "dtype", "device", "device_name", "window", "tile", "torch_version")
    def condition(r):
        # The fused kernel always uses 64x64, independent of the reference tile.
        return tuple(r[k] for k in keys if k != "tile")
    if len({condition(r) for r in rows}) != 1 or len({r["tile"] for r in rows if r["method"] != "triton"}) > 1:
        raise ValueError("mixed conditions; plot separate runs")
    if any(r["method"] == "triton" and r["tile"] != "64" for r in rows):
        raise ValueError("unexpected Triton tile")
    pairs = [(r["method"], r["length"]) for r in rows]
    if len(set(pairs)) != len(pairs): raise ValueError("duplicate method/length rows")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for field, ylabel, scale in (("median_ms", "Median inference time (ms)", 1), ("peak_allocated_bytes", "Peak allocated (MiB)", 1048576)):
        fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        drawn = False
        for method in sorted({r["method"] for r in rows}):
            points = sorted((int(r["length"]), float(r[field])/scale) for r in rows if r["method"] == method and r[field])
            if points:
                x, y = zip(*points); ax.plot(x, y, marker="o", label=method); drawn = True
        if not drawn:
            plt.close(fig); continue
        ax.set_xscale("log", base=2); ax.set_xlabel("Sequence length"); ax.set_ylabel(ylabel)
        if field == "median_ms": ax.set_yscale("log")
        ax.grid(alpha=.2); ax.legend()
        window = rows[0]["window"]
        ax.set_title(f"Causal attention with a {window}-token window" if window else "Measured attention benchmark")
        fig.savefig(Path(a.out) / (field + ".svg")); plt.close(fig)


if __name__ == "__main__": main()
