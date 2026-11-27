import json
import sys
import tempfile
import unittest
from pathlib import Path

from src.experiment_controller import run_single_experiment, run_suite


def _create_mock_pressure_dir(base_dir: Path) -> Path:
    pdir = base_dir / "pressure"
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "cpu").write_text(
        "some avg10=0.50 avg60=0.20 avg300=0.10 total=10000\n",
        encoding="utf-8",
    )
    (pdir / "memory").write_text(
        "some avg10=0.00 avg60=0.00 avg300=0.00 total=100\n"
        "full avg10=0.00 avg60=0.00 avg300=0.00 total=10\n",
        encoding="utf-8",
    )
    (pdir / "io").write_text(
        "some avg10=0.10 avg60=0.05 avg300=0.01 total=200\n"
        "full avg10=0.05 avg60=0.02 avg300=0.00 total=50\n",
        encoding="utf-8",
    )
    return pdir


class TestExperimentController(unittest.TestCase):

    def test_end_to_end_suite_with_mock_pressure_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pdir = _create_mock_pressure_dir(tmp_path)
            exp_base = tmp_path / "experiments"

            config = {
                "suite_id": "unit_smoke",
                "output_base_dir": str(exp_base),
                "psi_interval_s": 0.1,
                "cooldown_s": 0.0,
                "repetitions": 1,
                "conditions": [
                    {
                        "name": "baseline",
                        "condition": "baseline",
                        "pre_seconds": 0.0,
                        "active_seconds": 0.3,
                        "post_seconds": 0.0,
                        "probe": {
                            "workload_type": "synthetic",
                            "work_units": 50,
                            "sleep_ms": 20,
                            "warmup": 1,
                        },
                    },
                    {
                        "name": "cpu",
                        "condition": "cpu",
                        "pre_seconds": 0.15,
                        "active_seconds": 0.25,
                        "post_seconds": 0.15,
                        "probe": {
                            "workload_type": "synthetic",
                            "work_units": 50,
                            "sleep_ms": 20,
                            "warmup": 1,
                        },
                        "worker": {
                            "workers": 1,
                        },
                    },
                ],
            }

            run_dirs = run_suite(config, pressure_dir=pdir)
            self.assertEqual(len(run_dirs), 2)

            for run_dir in run_dirs:
                self.assertTrue((run_dir / "psi.csv").is_file())
                self.assertTrue((run_dir / "latency.csv").is_file())
                self.assertTrue((run_dir / "metadata.json").is_file())
                self.assertTrue((run_dir / "run_summary.json").is_file())

            cpu_meta = json.loads((run_dirs[1] / "metadata.json").read_text(encoding="utf-8"))
            ts = cpu_meta["timestamps"]
            self.assertIsNotNone(ts["interference_start_monotonic_ns"])
            self.assertIsNotNone(ts["interference_end_monotonic_ns"])
            self.assertLess(ts["start_monotonic_ns"], ts["interference_start_monotonic_ns"])
            self.assertLess(ts["interference_start_monotonic_ns"], ts["interference_end_monotonic_ns"])
            self.assertLessEqual(ts["interference_end_monotonic_ns"], ts["end_monotonic_ns"])
            self.assertEqual(cpu_meta["return_codes"]["psi_collector"], 0)
            self.assertEqual(cpu_meta["return_codes"]["latency_probe"], 0)
            self.assertEqual(cpu_meta["return_codes"]["worker"], 0)

    def test_cleanup_on_child_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pdir = _create_mock_pressure_dir(tmp_path)
            exp_base = tmp_path / "experiments"

            # Worker fails immediately with exit code 3; collector & probe must be terminated cleanly.
            def failing_worker(_cond, _dur, _cfg):
                return [sys.executable, "-c", "import time, sys; time.sleep(0.05); sys.exit(3)"]

            with self.assertRaises(RuntimeError):
                run_single_experiment(
                    suite_id="fail_suite",
                    condition="cpu",
                    repetition=1,
                    output_base_dir=exp_base,
                    pre_seconds=0.0,
                    active_seconds=1.0,
                    post_seconds=0.0,
                    psi_interval_s=0.1,
                    probe_cfg={"workload_type": "synthetic", "sleep_ms": 20, "warmup": 1},
                    pressure_dir=pdir,
                    worker_cmd_factory=failing_worker,
                )

            meta_path = exp_base / "fail_suite" / "cpu_run1" / "metadata.json"
            self.assertTrue(meta_path.is_file())
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertIsNotNone(meta["error"])
            self.assertEqual(meta["return_codes"]["worker"], 3)
            self.assertIsNotNone(meta["return_codes"]["psi_collector"])
            self.assertIsNotNone(meta["return_codes"]["latency_probe"])

    def test_suite_config_files_valid(self):
        configs_dir = Path("configs")
        expected = [
            "smoke_test.json",
            "cpu_experiment.json",
            "memory_experiment.json",
            "io_experiment.json",
            "full_suite.json",
        ]
        for filename in expected:
            cfg_path = configs_dir / filename
            self.assertTrue(cfg_path.is_file(), f"Missing config: {cfg_path}")
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertIn("suite_id", cfg)
            self.assertIn("conditions", cfg)
            self.assertGreaterEqual(len(cfg["conditions"]), 1)
            for item in cfg["conditions"]:
                self.assertIn(item["condition"], ("baseline", "cpu", "memory", "io"))
                if item["condition"] == "memory":
                    self.assertLessEqual(item["worker"]["max_ram_fraction"], 0.75)


if __name__ == "__main__":
    unittest.main()

