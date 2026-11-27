import math
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.psi_analysis import (
    PSI_AVERAGE_METRICS,
    PSI_INTERVAL_METRICS,
    PSI_TOTAL_METRICS,
    load_psi_csv,
    summarize_psi_data,
)


class TestPSIAnalysis(unittest.TestCase):

    def create_valid_dataframe(self):
        """Create a small, valid PSI dataset for testing."""
        data = {
            "timestamp_utc": [
                "2026-10-14T10:00:00+00:00",
                "2026-10-14T10:00:01+00:00",
                "2026-10-14T10:00:02+00:00",
            ]
        }

        for metric in PSI_AVERAGE_METRICS:
            data[metric] = [0.0, 0.1, 0.2]

        return pd.DataFrame(data)

    def create_modern_dataframe_without_cpu_full(self):
        data = {
            "timestamp_utc": [
                "2026-10-14T10:00:00.000+00:00",
                "2026-10-14T10:00:01.000+00:00",
                "2026-10-14T10:00:02.000+00:00",
            ],
            "monotonic_ns": [1_000_000_000, 2_000_000_000, 3_000_000_000],
            "elapsed_s": [0.0, 1.0, 2.0],
        }
        for metric in PSI_AVERAGE_METRICS:
            if metric.startswith("cpu_full_"):
                data[metric] = [float("nan"), float("nan"), float("nan")]
            else:
                data[metric] = [0.0, 5.0, 10.0]
        for total_col in PSI_TOTAL_METRICS:
            if total_col.startswith("cpu_full_"):
                data[total_col] = [float("nan"), float("nan"), float("nan")]
            else:
                data[total_col] = [1000, 51000, 151000]
        for int_col in PSI_INTERVAL_METRICS:
            if int_col.startswith("cpu_full_"):
                data[int_col] = [float("nan"), float("nan"), float("nan")]
            else:
                data[int_col] = [float("nan"), 5.0, 10.0]
        return pd.DataFrame(data)

    def test_load_valid_csv(self):
        """A valid CSV should load with three samples."""
        df = self.create_valid_dataframe()

        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "valid.csv"
            df.to_csv(file_path, index=False)
            result = load_psi_csv(file_path)

        self.assertEqual(len(result), 3)
        self.assertTrue(result["timestamp_utc"].is_monotonic_increasing)

    def test_load_modern_csv_with_empty_cpu_full(self):
        """A modern PSI CSV with empty cpu_full_* columns should load and summarize."""
        df = self.create_modern_dataframe_without_cpu_full()

        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "modern.csv"
            df.to_csv(file_path, index=False)
            loaded = load_psi_csv(file_path)

        summary = summarize_psi_data(loaded)
        self.assertTrue(bool(summary.loc["cpu_full_avg10", "not_exposed"]))
        self.assertTrue(math.isnan(summary.loc["cpu_full_avg10", "mean"]))
        self.assertFalse(bool(summary.loc["cpu_some_interval_pct", "not_exposed"]))
        self.assertAlmostEqual(summary.loc["cpu_some_interval_pct", "mean"], 7.5)
        self.assertEqual(summary.loc["cpu_some_interval_pct", "nonzero_pct"], 100.0)

    def test_summary_statistics(self):
        """Summary statistics should match known values."""
        df = self.create_valid_dataframe()
        summary = summarize_psi_data(df)

        self.assertAlmostEqual(summary.loc["cpu_some_avg10", "mean"], 0.1)
        self.assertAlmostEqual(summary.loc["cpu_some_avg10", "max"], 0.2)
        self.assertEqual(summary.loc["cpu_some_avg10", "nonzero_samples"], 2)

    def test_missing_required_column(self):
        """A CSV missing a required metric should be rejected."""
        df = self.create_valid_dataframe()
        df = df.drop(columns=["cpu_some_avg10"])

        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "invalid.csv"
            df.to_csv(file_path, index=False)

            with self.assertRaises(ValueError):
                load_psi_csv(file_path)

    def test_unsorted_timestamps(self):
        """Out-of-order timestamps should be rejected."""
        df = self.create_valid_dataframe()
        df = df.iloc[::-1].reset_index(drop=True)

        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "unsorted.csv"
            df.to_csv(file_path, index=False)

            with self.assertRaises(ValueError):
                load_psi_csv(file_path)

    def test_reject_out_of_bounds_avg(self):
        df = self.create_valid_dataframe()
        df.loc[1, "cpu_some_avg10"] = 105.0

        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "oob.csv"
            df.to_csv(file_path, index=False)

            with self.assertRaises(ValueError):
                load_psi_csv(file_path)


if __name__ == "__main__":
    unittest.main()
