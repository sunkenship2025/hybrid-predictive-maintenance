import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from maintenance.benchmark import smooth_life, validation_indices, wear_features
from maintenance.benchmark import COLUMNS, adjusted_features, load_cycles, load_reference, score


class BenchmarkTests(unittest.TestCase):
    def test_adjusted_windows_do_not_use_future_or_other_engine_history(self):
        frame = pd.DataFrame(np.ones((40, len(COLUMNS))), columns=COLUMNS)
        frame["engine"] = np.repeat([1, 2], 20)
        frame["sensor_2"] = np.arange(40, dtype=float)
        fit = frame.iloc[:20].copy()
        before = adjusted_features(frame, fit)
        frame.loc[19, "sensor_2"] += 500
        after = adjusted_features(frame, fit)
        pd.testing.assert_frame_equal(before.drop(19), after.drop(19))

    def test_wear_baseline_never_reads_future_cycles_or_another_engine(self):
        frame = pd.DataFrame(np.ones((60, len(COLUMNS))), columns=COLUMNS)
        frame["engine"] = np.repeat([1, 2], 30)
        frame["cycle"] = np.tile(np.arange(1, 31), 2)
        frame["sensor_2"] = np.arange(60.)
        fit = frame.copy()
        before = wear_features(frame, fit)
        frame.loc[12, "sensor_2"] += 1000
        after = wear_features(frame, fit)
        pd.testing.assert_frame_equal(before.iloc[:12], after.iloc[:12])
        pd.testing.assert_frame_equal(before.iloc[30:], after.iloc[30:])
        self.assertEqual(before.loc[30, "sensor_2_wear"], 0)
        self.assertFalse(before.isna().any().any())

    def test_prefixes_and_failure_cycle_filter(self):
        observed = pd.DataFrame({"engine": np.repeat([2, 4], 20), "cycle": list(range(1, 21)) * 2})
        prefixes = validation_indices(observed)
        self.assertEqual([list(indices) for indices in prefixes.values()],
                         [[4, 24], [9, 29], [14, 34], [17, 37]])
        path = smooth_life(observed, np.repeat([20., 5.], 20))
        self.assertEqual(path.iloc[:2].tolist(), [20., 19.5])
        self.assertEqual(path.iloc[20], 5.)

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
