import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from attention_lab import benchmark

class BenchmarkFailureTests(unittest.TestCase):
    def test_fatal_failure_recorded_then_raised(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "state.csv"
            args = ["benchmark", "--device", "cpu", "--lengths", "16", "--heads", "4", "--kv-heads", "2", "--out", str(out)]
            with patch.object(sys, "argv", args), patch.object(benchmark, "sample", side_effect=RuntimeError("device not ready")):
                with self.assertRaisesRegex(RuntimeError, "device not ready"):
                    benchmark.main()
            with out.open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["status"], "error")
            self.assertEqual(rows[0]["method"], "sdpa")
            self.assertEqual(rows[0]["kv_heads"], "2")

    def test_oom_is_recorded_and_next_method_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "state.csv"
            args = ["benchmark", "--device", "cpu", "--lengths", "16", "--out", str(out)]
            with patch.object(sys, "argv", args), patch.object(benchmark, "sample", side_effect=[torch.OutOfMemoryError("oom"), (1.0, None, None)]):
                benchmark.main()
            with out.open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["status"] for r in rows], ["oom", "ok"])
            self.assertEqual([r["method"] for r in rows], ["sdpa", "tiled"])
