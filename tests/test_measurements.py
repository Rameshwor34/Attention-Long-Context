import csv
import math
from pathlib import Path
import unittest


class Measurements(unittest.TestCase):
    def test_grids_and_checks(self):
        lengths = [512, 1024, 2048, 4096, 8192, 16384]
        cases = {"causal": ("4", ""), "grouped": ("2", ""), "window": ("2", "512")}
        for folder in ("roadmap", "fused"):
            root = Path(__file__).resolve().parents[1] / "docs" / folder
            methods = ["sdpa", "tiled"] + (["triton"] if folder == "fused" else [])
            for case, config in cases.items():
                with (root / (case + ".csv")).open(newline="") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual([(int(r["length"]), r["method"]) for r in rows],
                                 [(n,m) for n in lengths for m in methods])
                for r in rows:
                    self.assertEqual((r["kv_heads"], r["window"]), config)
                    self.assertEqual((r["heads"], r["dtype"], r["status"]), ("4", "float16", "ok"))
                    self.assertTrue(0 < float(r["median_ms"]) < math.inf)
                    self.assertGreaterEqual(int(r["peak_allocated_bytes"]), int(r["baseline_bytes"]))
            with (root/"checks.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([(int(r["length"]), r["kv_heads"], r["window"]) for r in rows],
                             [(n,kv,w) for kv,w in cases.values() for n in lengths])
            for row in rows:
                self.assertGreaterEqual(int(row["rows_checked"]), 4)
                self.assertLess(float(row["max_abs_error"]), .000234)
