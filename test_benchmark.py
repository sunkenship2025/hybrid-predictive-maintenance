import tempfile
import unittest
from pathlib import Path

import numpy as np

from maintenance.benchmark import COLUMNS, load_cycles, load_reference, score


class BenchmarkTests(unittest.TestCase):
    def test_reference_requires_one_row_per_engine(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "rul.txt")
            for content in ("1 2\n", "1\n-1\n", "1\ninf\n"):
                path.write_text(content)
                with self.assertRaises(ValueError):
                    load_reference(path, 2)

    def test_missing_engine_breaks_reference_alignment(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "cycles.txt")
            data = np.ones((2, len(COLUMNS)))
            data[1, 0] = 3
            np.savetxt(path, data)
            with self.assertRaisesRegex(ValueError, "engine IDs"):
                load_cycles(path)

    def test_only_strictly_optimistic_errors_count(self):
        report = score(np.array([20, 20, 20, 20]), np.array([5, 20, 30, 31]))
        self.assertEqual(report["overestimate_gt10_pct"], 25)
