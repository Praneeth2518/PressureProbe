import tempfile
import unittest
from pathlib import Path

from experiments.cpu_worker import _parse_pin_cores, run_cpu_worker
from experiments.io_worker import run_io_worker, validate_io_disk_space
from experiments.memory_worker import run_memory_worker, validate_memory_target


class TestWorkers(unittest.TestCase):

    def test_cpu_worker_validation_and_short_run(self):
        with self.assertRaises(ValueError):
            run_cpu_worker(duration_seconds=0)
        with self.assertRaises(ValueError):
            run_cpu_worker(duration_seconds=0.2, workers=0)
        with self.assertRaises(ValueError):
            _parse_pin_cores("-1,0")

        self.assertEqual(_parse_pin_cores("0, 1"), [0, 1])
        rc = run_cpu_worker(duration_seconds=0.25, workers=2)
        self.assertEqual(rc, 0)

    def test_memory_worker_safety_cap_and_short_run(self):
        # Exceeds 75% of a simulated 1000 MB machine
        with self.assertRaises(ValueError):
            validate_memory_target(
                target_mb=800,
                max_ram_fraction=0.75,
                allow_unsafe=False,
                total_ram_bytes=1000 * 1024 * 1024,
            )

        # Allowed when allow_unsafe=True
        validate_memory_target(
            target_mb=800,
            max_ram_fraction=0.75,
            allow_unsafe=True,
            total_ram_bytes=1000 * 1024 * 1024,
        )

        with self.assertRaises(ValueError):
            run_memory_worker(target_mb=0, duration_seconds=0.1)

        rc = run_memory_worker(
            target_mb=4,
            chunk_mb=2,
            duration_seconds=0.2,
            touch_interval_ms=20.0,
        )
        self.assertEqual(rc, 0)

    def test_io_worker_disk_guard_and_temp_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with self.assertRaises(ValueError):
                validate_io_disk_space(
                    tmp_path,
                    workers=2,
                    file_size_mb=100,
                    available_bytes=500 * 1024 * 1024,  # < 3 * 2 * 100 MB
                )

            with self.assertRaises(ValueError):
                run_io_worker(duration_seconds=0.1, mode="invalid_mode")

            rc = run_io_worker(
                duration_seconds=0.25,
                workers=1,
                file_size_mb=1,
                block_size_kb=16,
                mode="read_write",
                temp_dir=tmp_path,
            )
            self.assertEqual(rc, 0)
            # Isolated temp folder must be completely deleted on exit.
            self.assertEqual(list(tmp_path.glob("pressureprobe_io_*")), [])


if __name__ == "__main__":
    unittest.main()

