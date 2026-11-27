import tempfile
import unittest
from pathlib import Path

from src.visualization import generate_all_charts
from tests.test_experiment_analysis import write_synthetic_run


class TestVisualization(unittest.TestCase):

    def test_generate_all_six_chart_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            suite_dir = tmp_path / "suite"
            out_dir = tmp_path / "charts"

            write_synthetic_run(
                suite_dir / "baseline_run1",
                condition="baseline",
                repetition=1,
                psi_interval_vals=[0.0, 0.1, 0.1, 0.0, 0.0, 0.0],
                psi_avg10_vals=[0.0, 0.05, 0.05, 0.02, 0.0, 0.0],
                latency_vals=[8.0, 8.2, 7.9, 8.1, 8.0, 8.3, 8.1, 7.8, 8.2, 8.0, 7.9, 8.1],
                phased=False,
            )
            write_synthetic_run(
                suite_dir / "cpu_run1",
                condition="cpu",
                repetition=1,
                psi_interval_vals=[0.0, 0.2, 22.0, 28.0, 1.0, 0.1],
                psi_avg10_vals=[0.0, 0.1, 10.0, 16.0, 6.0, 2.0],
                latency_vals=[8.0, 8.1, 8.2, 8.0, 20.0, 24.0, 25.0, 28.0, 9.0, 8.5, 8.1, 8.0],
                phased=True,
            )
            write_synthetic_run(
                suite_dir / "memory_run1",
                condition="memory",
                repetition=1,
                psi_interval_vals=[0.0, 0.0, 8.0, 10.0, 0.5, 0.0],
                psi_avg10_vals=[0.0, 0.0, 3.0, 5.0, 2.0, 0.5],
                latency_vals=[8.1, 8.2, 8.0, 8.3, 12.0, 13.0, 12.5, 13.5, 8.4, 8.2, 8.1, 8.0],
                phased=True,
            )
            write_synthetic_run(
                suite_dir / "io_run1",
                condition="io",
                repetition=1,
                psi_interval_vals=[0.0, 0.1, 18.0, 20.0, 1.0, 0.2],
                psi_avg10_vals=[0.0, 0.05, 7.0, 11.0, 4.0, 1.0],
                latency_vals=[8.0, 8.1, 8.2, 8.0, 30.0, 35.0, 32.0, 38.0, 9.0, 8.5, 8.2, 8.1],
                phased=True,
            )

            generated = generate_all_charts(suite_dir, out_dir)
            names = {p.name for p in generated}

            expected_names = {
                "timeseries_psi_vs_latency_baseline_run1.png",
                "all_resources_psi_baseline_run1.png",
                "timeseries_psi_vs_latency_cpu_run1.png",
                "all_resources_psi_cpu_run1.png",
                "timeseries_psi_vs_latency_memory_run1.png",
                "all_resources_psi_memory_run1.png",
                "timeseries_psi_vs_latency_io_run1.png",
                "all_resources_psi_io_run1.png",
                "latency_distribution_comparison.png",
                "psi_vs_latency_scatter.png",
                "repeatability_across_runs.png",
                "condition_overview_dashboard.png",
            }
            self.assertEqual(names, expected_names)

            for chart_path in generated:
                self.assertTrue(chart_path.is_file())
                raw = chart_path.read_bytes()
                self.assertGreater(len(raw), 1000)
                self.assertTrue(raw.startswith(b"\x89PNG"))


if __name__ == "__main__":
    unittest.main()

