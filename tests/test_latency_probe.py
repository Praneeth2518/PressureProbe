import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.latency_probe import (
    LATENCY_CSV_COLUMNS,
    compute_latency_stats,
    measure_operation_latency,
    run_latency_probe,
    save_latency_csv,
    summarize_latency,
)


class TestLatencyProbe(unittest.TestCase):

    def test_measure_operation_latency(self):
        measurements = measure_operation_latency(
            lambda: sum(range(10)),
            repetitions=5,
        )

        self.assertEqual(len(measurements), 5)

        for index, measurement in enumerate(measurements, start=1):
            self.assertEqual(measurement["sample_number"], index)
            self.assertIn("timestamp_utc", measurement)
            self.assertIn("start_monotonic_ns", measurement)
            self.assertIn("end_monotonic_ns", measurement)
            self.assertGreaterEqual(measurement["latency_ms"], 0)

    def test_reject_non_positive_repetitions(self):
        with self.assertRaises(ValueError):
            measure_operation_latency(lambda: None, repetitions=0)

    def test_latency_summary(self):
        measurements = [
            {"latency_ms": 1.0},
            {"latency_ms": 2.0},
            {"latency_ms": 3.0},
            {"latency_ms": 4.0},
            {"latency_ms": 5.0},
        ]

        summary = summarize_latency(measurements)
        stats = compute_latency_stats(measurements)

        self.assertEqual(summary["samples"], 5)
        self.assertEqual(stats["count"], 5)
        self.assertEqual(summary["mean_ms"], 3.0)
        self.assertEqual(summary["median_ms"], 3.0)
        self.assertEqual(summary["p95_ms"], 5.0)
        self.assertEqual(summary["p99_ms"], 5.0)
        self.assertEqual(summary["min_ms"], 1.0)
        self.assertEqual(summary["max_ms"], 5.0)
        self.assertGreater(summary["std_ms"], 0.0)

    def test_reject_empty_measurements(self):
        with self.assertRaises(ValueError):
            summarize_latency([])

    def test_reject_negative_latency(self):
        measurements = [{"latency_ms": -1.0}]

        with self.assertRaises(ValueError):
            summarize_latency(measurements)

    def test_save_latency_csv(self):
        measurements = [
            {
                "timestamp_utc": "2026-10-31T10:00:00+00:00",
                "sample_number": 1,
                "latency_ms": 1.25,
            },
            {
                "timestamp_utc": "2026-10-31T10:00:01+00:00",
                "sample_number": 2,
                "latency_ms": 2.50,
            },
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "latency.csv"
            save_latency_csv(measurements, output_path)

            with output_path.open(
                newline="",
                encoding="utf-8",
            ) as file:
                rows = list(csv.DictReader(file))

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["sample_number"], "1")
        self.assertEqual(rows[1]["latency_ms"], "2.5")

    def test_all_workload_modes_and_warmup_exclusion(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            io_temp = temp_path / "io_scratch"

            configs = [
                ("synthetic", {"work_units": 50}),
                ("cpu", {"work_units": 50}),
                ("memory", {"work_units": 1, "memory_mb": 1}),
                ("io", {"work_units": 2, "io_kb": 4, "temp_dir": io_temp}),
            ]

            for mode, extra in configs:
                with self.subTest(workload_type=mode):
                    csv_path = temp_path / f"{mode}_latency.csv"
                    summary_path = temp_path / f"{mode}_summary.json"
                    measurements, summary = run_latency_probe(
                        output_path=csv_path,
                        workload_type=mode,
                        iterations=4,
                        warmup=3,
                        sleep_ms=0.0,
                        summary_output_path=summary_path,
                        **extra,
                    )
                    self.assertEqual(len(measurements), 4)
                    self.assertEqual(summary["count"], 4)
                    self.assertEqual(measurements[0]["iteration"], 1)
                    self.assertEqual(measurements[-1]["iteration"], 4)

                    with csv_path.open("r", newline="", encoding="utf-8") as fh:
                        reader = csv.DictReader(fh)
                        self.assertEqual(reader.fieldnames, LATENCY_CSV_COLUMNS)
                        rows = list(reader)
                    self.assertEqual(len(rows), 4)
                    self.assertEqual(rows[0]["workload_type"], mode)

                    loaded_summary = json.loads(summary_path.read_text(encoding="utf-8"))
                    self.assertEqual(loaded_summary["count"], 4)

            # IO probe temp subdir must be cleaned up automatically
            self.assertEqual(list(io_temp.glob("pressureprobe_io_probe_*")), [])


if __name__ == "__main__":
    unittest.main()
