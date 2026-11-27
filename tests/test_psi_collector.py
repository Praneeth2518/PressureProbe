import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.check_linux_env import run_preflight_check
from src.psi_collector import (
    PSI_CSV_COLUMNS,
    collect_sample,
    collect_to_csv,
    compute_interval_pct,
    parse_psi_line,
    read_psi_file,
)
from src.system_info import collect_system_info


def _write_mock_pressure_dir(
    base_dir: Path,
    cpu_total: int = 1000,
    mem_some_total: int = 200,
    mem_full_total: int = 50,
    io_some_total: int = 500,
    io_full_total: int = 300,
    include_cpu_full: bool = False,
) -> None:
    cpu_lines = f"some avg10=0.50 avg60=0.25 avg300=0.10 total={cpu_total}\n"
    if include_cpu_full:
        cpu_lines += "full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n"
    (base_dir / "cpu").write_text(cpu_lines, encoding="utf-8")
    (base_dir / "memory").write_text(
        f"some avg10=0.10 avg60=0.05 avg300=0.01 total={mem_some_total}\n"
        f"full avg10=0.02 avg60=0.01 avg300=0.00 total={mem_full_total}\n",
        encoding="utf-8",
    )
    (base_dir / "io").write_text(
        f"some avg10=1.20 avg60=0.60 avg300=0.30 total={io_some_total}\n"
        f"full avg10=0.80 avg60=0.40 avg300=0.20 total={io_full_total}\n",
        encoding="utf-8",
    )


class TestPSICollector(unittest.TestCase):

    def test_parse_some_pressure(self):
        line = "some avg10=0.25 avg60=0.10 avg300=0.05 total=123456"
        result = parse_psi_line(line)

        self.assertEqual(result["type"], "some")
        self.assertAlmostEqual(result["avg10"], 0.25)
        self.assertAlmostEqual(result["avg60"], 0.10)
        self.assertAlmostEqual(result["avg300"], 0.05)
        self.assertEqual(result["total"], 123456)

    def test_parse_full_pressure(self):
        line = "full avg10=0.00 avg60=0.01 avg300=0.02 total=987"
        result = parse_psi_line(line)

        self.assertEqual(result["type"], "full")
        self.assertEqual(result["avg10"], 0.0)
        self.assertEqual(result["total"], 987)

    def test_reject_malformed_lines(self):
        bad_lines = [
            "",
            "other avg10=0.0 avg60=0.0 avg300=0.0 total=0",
            "some avg10=0.0 avg60=0.0 total=0",
            "some avg10=nan avg60=0.0 avg300=0.0 total=0",
            "some avg10=-1.0 avg60=0.0 avg300=0.0 total=0",
            "some avg10=0.0 avg60=0.0 avg300=0.0 total=-5",
            "some badtoken total=0",
        ]
        for line in bad_lines:
            with self.subTest(line=line):
                with self.assertRaises(ValueError):
                    parse_psi_line(line)

    def test_read_psi_file(self):
        content = (
            "some avg10=0.25 avg60=0.10 avg300=0.05 total=123456\n"
            "full avg10=0.00 avg60=0.01 avg300=0.02 total=987\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pressure"
            path.write_text(content, encoding="utf-8")
            result = read_psi_file(path)

        self.assertIn("some", result)
        self.assertIn("full", result)
        self.assertEqual(result["some"]["total"], 123456)
        self.assertEqual(result["full"]["total"], 987)

    def test_non_linux_platform_guard(self):
        with self.assertRaises(RuntimeError):
            collect_sample(pressure_dir=None, system_name="Windows")
        with self.assertRaises(RuntimeError):
            collect_to_csv(
                "unused.csv",
                interval_seconds=0.1,
                duration_seconds=0.2,
                pressure_dir=None,
                system_name="Windows",
            )

    def test_interval_pct_and_counter_reset(self):
        # 500,000 us stall over 1.0 s == 50.0%
        pct = compute_interval_pct(
            current_total=1_500_000,
            prev_total=1_000_000,
            delta_time_s=1.0,
        )
        self.assertAlmostEqual(pct, 50.0, places=4)

        with self.assertLogs("src.psi_collector", level="WARNING"):
            reset_pct = compute_interval_pct(
                current_total=100,
                prev_total=500,
                delta_time_s=1.0,
            )
        self.assertEqual(reset_pct, "")

    def test_collect_without_cpu_full_and_csv_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pdir = tmp_path / "pressure"
            pdir.mkdir()
            _write_mock_pressure_dir(pdir, cpu_total=1000, include_cpu_full=False)

            first = collect_sample(pressure_dir=pdir, start_monotonic_ns=0)
            self.assertEqual(first["cpu_some_total"], 1000)
            self.assertEqual(first["cpu_full_avg10"], "")
            self.assertEqual(first["cpu_full_total"], "")
            self.assertEqual(first["cpu_some_interval_pct"], "")

            # Simulate 500ms passing and 250,000 us CPU stall increase
            _write_mock_pressure_dir(pdir, cpu_total=251000, include_cpu_full=False)
            with patch("src.psi_collector.time.monotonic_ns", return_value=first["monotonic_ns"] + 500_000_000):
                second = collect_sample(
                    pressure_dir=pdir,
                    start_monotonic_ns=first["monotonic_ns"],
                    prev_sample=first,
                )
            self.assertAlmostEqual(second["cpu_some_interval_pct"], 50.0, places=4)
            self.assertEqual(second["cpu_full_interval_pct"], "")

            csv_path = tmp_path / "psi.csv"
            collect_to_csv(
                csv_path,
                interval_seconds=0.05,
                duration_seconds=0.18,
                pressure_dir=pdir,
            )
            with csv_path.open("r", newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                self.assertEqual(reader.fieldnames, PSI_CSV_COLUMNS)
                rows = list(reader)
            self.assertGreaterEqual(len(rows), 2)
            self.assertEqual(rows[0]["cpu_full_avg10"], "")
            self.assertEqual(rows[0]["cpu_some_interval_pct"], "")
            self.assertNotEqual(rows[1]["cpu_some_interval_pct"], "")

    def test_system_info_and_preflight_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pdir = tmp_path / "pressure"
            pdir.mkdir()
            _write_mock_pressure_dir(pdir, include_cpu_full=False)

            os_rel = tmp_path / "os-release"
            os_rel.write_text('PRETTY_NAME="Ubuntu 24.04 LTS"\n', encoding="utf-8")
            gov = tmp_path / "governor"
            gov.write_text("performance\n", encoding="utf-8")

            info = collect_system_info(
                pressure_dir=pdir,
                os_release_path=os_rel,
                governor_path=gov,
                system_name="Linux",
            )
            self.assertTrue(info["psi_available"])
            self.assertEqual(info["linux_distro"], "Ubuntu 24.04 LTS")
            self.assertEqual(info["cpu_governor"], "performance")
            self.assertEqual(info["psi_schema"]["cpu"]["categories"], ["some"])
            self.assertEqual(info["psi_schema"]["memory"]["categories"], ["some", "full"])

            self.assertEqual(run_preflight_check(pressure_dir=pdir, system_name="Linux"), 0)
            self.assertEqual(run_preflight_check(pressure_dir=pdir, system_name="Windows"), 1)
            self.assertEqual(
                run_preflight_check(pressure_dir=tmp_path / "missing", system_name="Linux"),
                1,
            )


if __name__ == "__main__":
    unittest.main()
