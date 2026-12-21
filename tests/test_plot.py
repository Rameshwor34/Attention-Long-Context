import csv
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "plot extra not installed")
class PlotTests(unittest.TestCase):
    def run_plot(self, rows):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "run.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            out = Path(tmp) / "figs"
            result = subprocess.run([sys.executable, "-m", "attention_lab.plot", str(csv_path), "--out", str(out)], capture_output=True, text=True)
            return result.returncode, result.stderr, (out / "median_ms.svg").exists()

    def test_head_conditions(self):
        base = dict(status="ok", heads="4", dim="8", dtype="float32", device="cpu", device_name="cpu", window="0", tile="8", torch_version="test", method="tiled", length="16", median_ms="1", peak_allocated_bytes="")
        code, err, exists = self.run_plot([base])
        self.assertEqual(code, 0, err)
        self.assertTrue(exists)
        a = dict(base, kv_heads="2")
        b = dict(base, kv_heads="4", method="sdpa")
        code, err, _ = self.run_plot([a, b])
        self.assertNotEqual(code, 0)
        self.assertIn("mixed conditions", err)
        code, err, _ = self.run_plot([dict(base, kv_heads="")])
        self.assertNotEqual(code, 0)
        self.assertIn("missing kv_heads", err)

        code, err, exists = self.run_plot([base, dict(base, method="triton", tile="64")])
        self.assertEqual(code, 0, err)
        self.assertTrue(exists)
        code, err, _ = self.run_plot([base, dict(base, method="triton", tile="128")])
        self.assertNotEqual(code, 0)
        self.assertIn("unexpected Triton tile", err)
