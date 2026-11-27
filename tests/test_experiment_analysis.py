import json
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.experiment_analysis import (
    align_psi_and_latency,
    analyze_experiment_suite,
    classify_observation,
    safe_correlation,
)
from src.psi_collector import PSI_CSV_COLUMNS


def write_synthetic_run(
    run_dir: Path,
    condition: str,
    repetition: int,
    psi_interval_vals: list[float],
    psi_avg10_vals: list[float],
    latency_vals: list[float],
    phased: bool = True,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    n_psi = len(psi_interval_vals)
    base_ns = 10_000_000_000

    psi_rows = []
    primary_res = "cpu" if condition == "baseline" else condition
    for i in range(n_psi):
        row = {col: "" for col in PSI_CSV_COLUMNS}
        row["timestamp_utc"] = f"2026-10-14T10:00:{i:02d}.000+00:00"
        row["monotonic_ns"] = base_ns + i * 1_000_000_000
        row["elapsed_s"] = float(i)
        for res in ("cpu", "memory", "io"):
            row[f"{res}_some_avg10"] = psi_avg10_vals[i] if res == primary_res else 0.0
            row[f"{res}_some_avg60"] = 0.0
            row[f"{res}_some_avg300"] = 0.0
            row[f"{res}_some_total"] = i * 1000
            row[f"{res}_some_interval_pct"] = (
                ""
                if i == 0
                else (psi_interval_vals[i] if res == primary_res else 0.0)
            )
            if res != "cpu":
                row[f"{res}_full_avg10"] = 0.0
                row[f"{res}_full_avg60"] = 0.0
                row[f"{res}_full_avg300"] = 0.0
                row[f"{res}_full_total"] = 0
                row[f"{res}_full_interval_pct"] = "" if i == 0 else 0.0
        psi_rows.append(row)
    pd.DataFrame(psi_rows, columns=PSI_CSV_COLUMNS).to_csv(
        run_dir / "psi.csv", index=False
    )

    lat_rows = []
    for j, lat in enumerate(latency_vals):
        # Distribute latency samples evenly across PSI timestamps
        psi_idx = min(n_psi - 1, j * n_psi // len(latency_vals))
        op_ns = base_ns + psi_idx * 1_000_000_000
        lat_rows.append(
            {
                "iteration": j + 1,
                "timestamp_utc": f"2026-10-14T10:00:{psi_idx:02d}.000+00:00",
                "start_monotonic_ns": op_ns - 1_000_000,
                "end_monotonic_ns": op_ns,
                "elapsed_s": (op_ns - base_ns) / 1e9,
                "latency_ms": lat,
                "workload_type": "cpu" if condition == "baseline" else condition,
            }
        )
    pd.DataFrame(lat_rows).to_csv(run_dir / "latency.csv", index=False)

    active_start_ns = base_ns + 2_000_000_000
    post_start_ns = base_ns + (n_psi - 2) * 1_000_000_000
    metadata = {
        "suite_id": run_dir.parent.name,
        "run_id": run_dir.name,
        "condition": condition,
        "repetition": repetition,
        "config": {"phased": phased},
        "phase_windows": {
            "pre_start_ns": base_ns,
            "active_start_ns": active_start_ns,
            "post_start_ns": post_start_ns,
            "end_ns": base_ns + n_psi * 1_000_000_000,
        },
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")


class TestExperimentAnalysis(unittest.TestCase):

    def test_four_reliability_classifications(self):
        self.assertEqual(
            classify_observation(40.0, 50.0, 12.0, 5.0),
            "consistent_degradation",
        )
        self.assertEqual(
            classify_observation(2.0, 5.0, 10.0, 3.0),
            "pressure_without_impact",
        )
        self.assertEqual(
            classify_observation(35.0, 40.0, 0.0, 0.0),
            "unexplained_degradation",
        )
        self.assertEqual(
            classify_observation(1.0, 2.0, 0.05, 0.01),
            "no_degradation",
        )

    def test_safe_correlation_handles_constant_and_correlated_series(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            const_res = safe_correlation(
                np.array([0.0, 0.0, 0.0, 0.0]),
                np.array([1.0, 2.0, 3.0, 4.0]),
            )
        self.assertEqual(len(caught), 0)
        self.assertEqual(const_res["status"], "constant_series")
        self.assertIsNone(const_res["pearson_r"])
        self.assertIsNone(const_res["spearman_rho"])

        small_res = safe_correlation(np.array([1.0, 2.0]), np.array([2.0, 4.0]))
        self.assertEqual(small_res["status"], "insufficient_samples")

        ok_res = safe_correlation(
            np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
            np.array([10.0, 20.0, 30.0, 40.0, 50.0]),
        )
        self.assertEqual(ok_res["status"], "ok")
        self.assertAlmostEqual(ok_res["pearson_r"], 1.0, places=5)
        self.assertAlmostEqual(ok_res["spearman_rho"], 1.0, places=5)

    def test_time_alignment_and_full_suite_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            suite_dir = tmp_path / "suite"
            out_dir = tmp_path / "outputs"

            # Baseline: 0% PSI, 10 ms latency
            write_synthetic_run(
                suite_dir / "baseline_run1",
                condition="baseline",
                repetition=1,
                psi_interval_vals=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                psi_avg10_vals=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                latency_vals=[10.0] * 12,
                phased=False,
            )
            # CPU: consistent_degradation (PSI rises in active window [2..3], latency rises to 25 ms)
            write_synthetic_run(
                suite_dir / "cpu_run1",
                condition="cpu",
                repetition=1,
                psi_interval_vals=[0.0, 0.0, 25.0, 30.0, 0.0, 0.0],
                psi_avg10_vals=[0.0, 0.0, 10.0, 15.0, 5.0, 1.0],
                latency_vals=[10.0, 10.0, 10.0, 10.0, 20.0, 25.0, 25.0, 30.0, 10.0, 10.0, 10.0, 10.0],
                phased=True,
            )
            # Memory: pressure_without_impact (PSI rises, latency remains ~10 ms)
            write_synthetic_run(
                suite_dir / "memory_run1",
                condition="memory",
                repetition=1,
                psi_interval_vals=[0.0, 0.0, 12.0, 14.0, 0.0, 0.0],
                psi_avg10_vals=[0.0, 0.0, 4.0, 6.0, 2.0, 0.0],
                latency_vals=[10.0] * 12,
                phased=True,
            )
            # I/O: unexplained_degradation (PSI 0, latency 30 ms)
            write_synthetic_run(
                suite_dir / "io_run1",
                condition="io",
                repetition=1,
                psi_interval_vals=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                psi_avg10_vals=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                latency_vals=[10.0, 10.0, 10.0, 10.0, 30.0, 30.0, 30.0, 30.0, 10.0, 10.0, 10.0, 10.0],
                phased=True,
            )

            report = analyze_experiment_suite(suite_dir, out_dir)
            self.assertEqual(report["total_runs"], 4)
            self.assertEqual(report["classification_counts"]["consistent_degradation"], 1)
            self.assertEqual(report["classification_counts"]["pressure_without_impact"], 1)
            self.assertEqual(report["classification_counts"]["unexplained_degradation"], 1)

            self.assertTrue((out_dir / "comparison_summary.csv").is_file())
            self.assertTrue((out_dir / "per_run_metrics.csv").is_file())
            self.assertTrue((out_dir / "reliability_report.json").is_file())
            self.assertTrue((out_dir / "analysis_report.md").is_file())
            self.assertTrue((suite_dir / "cpu_run1" / "aligned_timeseries.csv").is_file())

            comp_df = pd.read_csv(out_dir / "comparison_summary.csv")
            cpu_row = comp_df[comp_df["condition"] == "cpu"].iloc[0]
            self.assertGreater(cpu_row["latency_median_pct_vs_baseline"], 100.0)
            self.assertGreater(cpu_row["pearson_r_interval_vs_p95"], 0.5)

            # Verify alignment preserves phases
            aligned = pd.read_csv(suite_dir / "cpu_run1" / "aligned_timeseries.csv")
            self.assertEqual(set(aligned["phase"]), {"pre", "active", "post"})

    def test_align_fallback_without_monotonic_ns(self):
        psi_df = pd.DataFrame(
            {
                "timestamp_utc": pd.to_datetime(
                    ["2026-10-14T10:00:00Z", "2026-10-14T10:00:01Z"], utc=True
                ),
                "cpu_some_avg10": [0.0, 1.0],
            }
        )
        lat_df = pd.DataFrame(
            {
                "timestamp_utc": pd.to_datetime(
                    ["2026-10-14T10:00:00Z", "2026-10-14T10:00:01Z"], utc=True
                ),
                "latency_ms": [5.0, 15.0],
            }
        )
        aligned = align_psi_and_latency(psi_df, lat_df, metadata={"condition": "baseline"})
        self.assertEqual(aligned["op_count"].sum(), 2)
        self.assertEqual(list(aligned["phase"]), ["baseline", "baseline"])


if __name__ == "__main__":
    unittest.main()

