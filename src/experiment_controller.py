"""Central experiment controller for synchronized PressureProbe runs."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.latency_probe import compute_latency_stats
from src.psi_analysis import analyze_psi_file
from src.system_info import collect_system_info

logger = logging.getLogger(__name__)

VALID_CONDITIONS = ("baseline", "cpu", "memory", "io")


def _utc_iso_ms() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _terminate_process(proc: subprocess.Popen[Any] | None, name: str) -> int | None:
    """Send SIGTERM, wait up to 5s, and force-kill if still running."""
    if proc is None:
        return None
    if proc.poll() is not None:
        return proc.returncode

    logger.info("Terminating %s (pid=%s)...", name, proc.pid)
    try:
        proc.terminate()
    except OSError:
        return proc.poll()

    try:
        return proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        logger.warning("%s (pid=%s) did not exit in 5s; killing.", name, proc.pid)
        try:
            proc.kill()
        except OSError:
            pass
        try:
            return proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            return proc.poll()


def _wait_window(
    seconds: float,
    stop_event: threading.Event,
    procs_to_watch: list[tuple[str, subprocess.Popen[Any]]] | None = None,
) -> None:
    """Wait for `seconds` while remaining responsive to stop_event and crashes."""
    if seconds <= 0:
        return
    deadline = time.monotonic() + seconds
    while not stop_event.is_set():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if procs_to_watch:
            for name, proc in procs_to_watch:
                rc = proc.poll()
                if rc is not None and rc != 0:
                    raise RuntimeError(
                        f"Managed process {name} exited prematurely with code {rc}."
                    )
        stop_event.wait(timeout=min(0.2, remaining))


def _load_latency_csv_rows(latency_csv: Path) -> list[dict[str, Any]]:
    with latency_csv.open("r", newline="", encoding="utf-8") as fh:
        rows = []
        for row in csv.DictReader(fh):
            rows.append({"latency_ms": float(row["latency_ms"])})
        return rows


def _build_run_summary(run_dir: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    latency_csv = run_dir / "latency.csv"
    psi_csv = run_dir / "psi.csv"

    if latency_csv.is_file():
        try:
            rows = _load_latency_csv_rows(latency_csv)
            if rows:
                summary["latency"] = compute_latency_stats(rows)
        except Exception as exc:
            summary["latency_error"] = str(exc)

    if psi_csv.is_file():
        try:
            df, psi_summary = analyze_psi_file(psi_csv)
            summary["psi_samples"] = len(df)
            summary["psi"] = psi_summary.to_dict(orient="index")
        except Exception as exc:
            summary["psi_error"] = str(exc)

    return summary


def _default_collector_cmd(
    run_dir: Path,
    total_duration: float,
    psi_interval_s: float,
    pressure_dir: Path | str | None,
) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "src.psi_collector",
        "--duration",
        str(total_duration),
        "--interval",
        str(psi_interval_s),
        "--output",
        str(run_dir / "psi.csv"),
    ]
    if pressure_dir is not None:
        cmd.extend(["--pressure-dir", str(pressure_dir)])
    return cmd


def _default_probe_cmd(
    run_dir: Path,
    total_duration: float,
    probe_cfg: dict[str, Any],
) -> list[str]:
    workload_type = probe_cfg.get("workload_type", "cpu")
    cmd = [
        sys.executable,
        "-m",
        "src.latency_probe",
        "--workload-type",
        str(workload_type),
        "--duration",
        str(total_duration),
        "--sleep-ms",
        str(probe_cfg.get("sleep_ms", 50.0)),
        "--warmup",
        str(probe_cfg.get("warmup", 5)),
        "--output",
        str(run_dir / "latency.csv"),
        "--summary-output",
        str(run_dir / "latency_summary.json"),
    ]
    if probe_cfg.get("work_units") is not None:
        cmd.extend(["--work-units", str(probe_cfg["work_units"])])
    if probe_cfg.get("memory_mb") is not None:
        cmd.extend(["--memory-mb", str(probe_cfg["memory_mb"])])
    if probe_cfg.get("io_kb") is not None:
        cmd.extend(["--io-kb", str(probe_cfg["io_kb"])])
    return cmd


def _default_worker_cmd(
    condition: str,
    active_seconds: float,
    worker_cfg: dict[str, Any],
) -> list[str]:
    if condition == "cpu":
        cmd = [
            sys.executable,
            "-m",
            "experiments.cpu_worker",
            "--duration",
            str(active_seconds),
        ]
        workers = worker_cfg.get("workers")
        if workers is not None and int(workers) > 0:
            cmd.extend(["--workers", str(int(workers))])
        pin_cores = worker_cfg.get("pin_cores")
        if pin_cores:
            cmd.extend(["--pin-cores", str(pin_cores)])
        return cmd

    if condition == "memory":
        cmd = [
            sys.executable,
            "-m",
            "experiments.memory_worker",
            "--duration",
            str(active_seconds),
            "--target-mb",
            str(worker_cfg.get("target_mb", 256)),
            "--chunk-mb",
            str(worker_cfg.get("chunk_mb", 16)),
            "--max-ram-fraction",
            str(worker_cfg.get("max_ram_fraction", 0.70)),
            "--touch-interval-ms",
            str(worker_cfg.get("touch_interval_ms", 100.0)),
        ]
        if worker_cfg.get("allow_unsafe"):
            cmd.append("--allow-unsafe")
        return cmd

    if condition == "io":
        cmd = [
            sys.executable,
            "-m",
            "experiments.io_worker",
            "--duration",
            str(active_seconds),
            "--workers",
            str(worker_cfg.get("workers", 2)),
            "--file-size-mb",
            str(worker_cfg.get("file_size_mb", 64)),
            "--block-size-kb",
            str(worker_cfg.get("block_size_kb", 64)),
            "--mode",
            str(worker_cfg.get("mode", "write_sync")),
        ]
        if worker_cfg.get("temp_dir") is not None:
            cmd.extend(["--temp-dir", str(worker_cfg["temp_dir"])])
        return cmd

    raise ValueError(f"Unsupported worker condition: {condition!r}")


def run_single_experiment(
    suite_id: str,
    condition: str,
    repetition: int,
    output_base_dir: Path | str = Path("data") / "experiments",
    pre_seconds: float = 0.0,
    active_seconds: float = 10.0,
    post_seconds: float = 0.0,
    psi_interval_s: float = 1.0,
    probe_cfg: dict[str, Any] | None = None,
    worker_cfg: dict[str, Any] | None = None,
    pressure_dir: Path | str | None = None,
    run_id: str | None = None,
    collector_cmd_factory: Callable[..., list[str]] | None = None,
    probe_cmd_factory: Callable[..., list[str]] | None = None,
    worker_cmd_factory: Callable[..., list[str]] | None = None,
    stop_event: threading.Event | None = None,
) -> Path:
    """Execute one synchronized Baseline or Contention experiment run."""
    if condition not in VALID_CONDITIONS:
        raise ValueError(
            f"Unsupported condition {condition!r}; expected {VALID_CONDITIONS}."
        )
    if pre_seconds < 0 or active_seconds <= 0 or post_seconds < 0:
        raise ValueError(
            "Phase durations must satisfy pre >= 0, active > 0, post >= 0."
        )
    if psi_interval_s <= 0:
        raise ValueError("psi_interval_s must be positive.")

    total_duration = float(pre_seconds + active_seconds + post_seconds)
    resolved_run_id = run_id or f"{condition}_run{repetition}"
    run_dir = Path(output_base_dir) / suite_id / resolved_run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    probe_config = dict(probe_cfg or {})
    worker_config = dict(worker_cfg or {})
    event = stop_event or threading.Event()

    collector_cmd = (
        collector_cmd_factory(run_dir, total_duration, psi_interval_s, pressure_dir)
        if collector_cmd_factory is not None
        else _default_collector_cmd(run_dir, total_duration, psi_interval_s, pressure_dir)
    )
    probe_cmd = (
        probe_cmd_factory(run_dir, total_duration, probe_config)
        if probe_cmd_factory is not None
        else _default_probe_cmd(run_dir, total_duration, probe_config)
    )
    worker_cmd = None
    if condition != "baseline":
        worker_cmd = (
            worker_cmd_factory(condition, active_seconds, worker_config)
            if worker_cmd_factory is not None
            else _default_worker_cmd(condition, active_seconds, worker_config)
        )

    collector_proc: subprocess.Popen[Any] | None = None
    probe_proc: subprocess.Popen[Any] | None = None
    worker_proc: subprocess.Popen[Any] | None = None

    start_utc = _utc_iso_ms()
    start_monotonic_ns = time.monotonic_ns()
    interference_start_ns: int | None = None
    interference_end_ns: int | None = None
    end_monotonic_ns: int | None = None
    end_utc: str | None = None
    error_message: str | None = None

    previous_handlers: dict[int, Any] = {}
    in_main_thread = threading.current_thread() is threading.main_thread()

    def _handle_signal(signum: int, _frame: Any) -> None:
        logger.warning("Controller received signal %s; aborting run cleanly.", signum)
        event.set()

    if in_main_thread:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                previous_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _handle_signal)
            except (ValueError, OSError):
                pass

    try:
        collector_proc = subprocess.Popen(collector_cmd)
        probe_proc = subprocess.Popen(probe_cmd)
        managed_base = [("psi_collector", collector_proc), ("latency_probe", probe_proc)]

        _wait_window(pre_seconds, event, managed_base)

        if not event.is_set():
            if worker_cmd is not None:
                interference_start_ns = time.monotonic_ns()
                worker_proc = subprocess.Popen(worker_cmd)
                _wait_window(
                    active_seconds,
                    event,
                    managed_base + [(f"{condition}_worker", worker_proc)],
                )
                # Allow worker brief grace to finish cleanly on its own timer.
                if worker_proc.poll() is None:
                    try:
                        worker_proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        _terminate_process(worker_proc, f"{condition}_worker")
                interference_end_ns = time.monotonic_ns()
            else:
                _wait_window(active_seconds, event, managed_base)

        if not event.is_set():
            _wait_window(post_seconds, event, managed_base)

        # Wait for collector & probe to finish naturally after total_duration.
        grace_s = max(5.0, psi_interval_s * 2.0 + 3.0)
        for name, proc in managed_base:
            if proc.poll() is None:
                try:
                    proc.wait(timeout=grace_s)
                except subprocess.TimeoutExpired:
                    _terminate_process(proc, name)

        for name, proc in managed_base:
            if proc.returncode not in (0, None) and not event.is_set():
                raise RuntimeError(f"{name} exited with code {proc.returncode}.")
        if (
            worker_proc is not None
            and worker_proc.returncode not in (0, None)
            and not event.is_set()
        ):
            raise RuntimeError(
                f"{condition}_worker exited with code {worker_proc.returncode}."
            )
    except Exception as exc:
        error_message = str(exc)
        raise
    finally:
        worker_rc = _terminate_process(worker_proc, f"{condition}_worker")
        probe_rc = _terminate_process(probe_proc, "latency_probe")
        collector_rc = _terminate_process(collector_proc, "psi_collector")

        end_monotonic_ns = time.monotonic_ns()
        end_utc = _utc_iso_ms()

        if in_main_thread:
            for sig, handler in previous_handlers.items():
                try:
                    signal.signal(sig, handler)
                except (ValueError, OSError):
                    pass

        is_phased = pre_seconds > 0 or post_seconds > 0
        metadata = {
            "suite_id": suite_id,
            "run_id": resolved_run_id,
            "condition": condition,
            "repetition": repetition,
            "interrupted": event.is_set(),
            "error": error_message,
            "config": {
                "pre_seconds": pre_seconds,
                "active_seconds": active_seconds,
                "post_seconds": post_seconds,
                "total_duration_seconds": total_duration,
                "psi_interval_s": psi_interval_s,
                "probe": probe_config,
                "worker": worker_config,
                "phased": is_phased,
            },
            "timestamps": {
                "start_utc": start_utc,
                "end_utc": end_utc,
                "start_monotonic_ns": start_monotonic_ns,
                "interference_start_monotonic_ns": interference_start_ns,
                "interference_end_monotonic_ns": interference_end_ns,
                "end_monotonic_ns": end_monotonic_ns,
            },
            "phase_windows": {
                "pre_start_ns": start_monotonic_ns,
                "active_start_ns": (
                    interference_start_ns
                    if interference_start_ns is not None
                    else start_monotonic_ns + int(pre_seconds * 1e9)
                ),
                "post_start_ns": (
                    interference_end_ns
                    if interference_end_ns is not None
                    else start_monotonic_ns
                    + int((pre_seconds + active_seconds) * 1e9)
                ),
                "end_ns": end_monotonic_ns,
            },
            "return_codes": {
                "psi_collector": collector_rc,
                "latency_probe": probe_rc,
                "worker": worker_rc,
            },
            "system_info": collect_system_info(pressure_dir=pressure_dir),
        }
        (run_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

        run_summary = _build_run_summary(run_dir)
        (run_dir / "run_summary.json").write_text(
            json.dumps(run_summary, indent=2),
            encoding="utf-8",
        )

    return run_dir


def run_suite(
    config: dict[str, Any],
    pressure_dir: Path | str | None = None,
    collector_cmd_factory: Callable[..., list[str]] | None = None,
    probe_cmd_factory: Callable[..., list[str]] | None = None,
    worker_cmd_factory: Callable[..., list[str]] | None = None,
) -> list[Path]:
    """Execute all configured conditions and repetitions sequentially."""
    suite_id = str(config.get("suite_id") or config.get("experiment_id") or "suite")
    output_base_dir = Path(config.get("output_base_dir", "data/experiments"))
    default_reps = int(config.get("repetitions", 1))
    default_interval = float(config.get("psi_interval_s", 1.0))
    cooldown_s = float(config.get("cooldown_s", 0.0))

    conditions = config.get("conditions")
    if not conditions:
        conditions = [
            {
                "condition": config.get("condition", "baseline"),
                "pre_seconds": config.get("pre_seconds", 0.0),
                "active_seconds": config.get(
                    "active_seconds", config.get("duration", 10.0)
                ),
                "post_seconds": config.get("post_seconds", 0.0),
                "probe": config.get("probe", {}),
                "worker": config.get("worker", {}),
            }
        ]

    run_plan: list[tuple[dict[str, Any], int]] = []
    for item in conditions:
        reps = int(item.get("repetitions", default_reps))
        for rep in range(1, reps + 1):
            run_plan.append((item, rep))

    completed_dirs: list[Path] = []
    for idx, (item, rep) in enumerate(run_plan):
        condition = item["condition"]
        pre_s = float(item.get("pre_seconds", config.get("pre_seconds", 0.0)))
        active_s = float(
            item.get(
                "active_seconds",
                item.get("duration", config.get("active_seconds", config.get("duration", 10.0))),
            )
        )
        post_s = float(item.get("post_seconds", config.get("post_seconds", 0.0)))
        psi_interval_s = float(item.get("psi_interval_s", default_interval))
        name_prefix = item.get("name") or condition
        run_id = f"{name_prefix}_run{rep}"

        run_dir = run_single_experiment(
            suite_id=suite_id,
            condition=condition,
            repetition=rep,
            output_base_dir=output_base_dir,
            pre_seconds=pre_s,
            active_seconds=active_s,
            post_seconds=post_s,
            psi_interval_s=psi_interval_s,
            probe_cfg=item.get("probe", config.get("probe", {})),
            worker_cfg=item.get("worker", config.get("worker", {})),
            pressure_dir=pressure_dir,
            run_id=run_id,
            collector_cmd_factory=collector_cmd_factory,
            probe_cmd_factory=probe_cmd_factory,
            worker_cmd_factory=worker_cmd_factory,
        )
        completed_dirs.append(run_dir)

        if cooldown_s > 0 and idx < len(run_plan) - 1:
            logger.info("Cooldown %.1fs before next run...", cooldown_s)
            time.sleep(cooldown_s)

    return completed_dirs


def _load_config_with_overrides(args: argparse.Namespace) -> dict[str, Any]:
    config: dict[str, Any] = {}
    if args.config:
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))

    if args.experiment_id:
        config["suite_id"] = args.experiment_id
    if args.output_base_dir:
        config["output_base_dir"] = args.output_base_dir
    if args.repetitions is not None:
        config["repetitions"] = args.repetitions
    if args.psi_interval is not None:
        config["psi_interval_s"] = args.psi_interval
    if args.cooldown is not None:
        config["cooldown_s"] = args.cooldown

    if args.condition:
        config["conditions"] = [
            {
                "condition": args.condition,
                "pre_seconds": args.pre_seconds if args.pre_seconds is not None else 0.0,
                "active_seconds": (
                    args.active_seconds
                    if args.active_seconds is not None
                    else (args.duration if args.duration is not None else 10.0)
                ),
                "post_seconds": args.post_seconds if args.post_seconds is not None else 0.0,
                "probe": {
                    "workload_type": args.probe_workload or "cpu",
                },
            }
        ]
    elif "conditions" in config:
        for item in config["conditions"]:
            if args.pre_seconds is not None:
                item["pre_seconds"] = args.pre_seconds
            if args.active_seconds is not None:
                item["active_seconds"] = args.active_seconds
            elif args.duration is not None:
                item["pre_seconds"] = 0.0
                item["active_seconds"] = args.duration
                item["post_seconds"] = 0.0
            if args.post_seconds is not None:
                item["post_seconds"] = args.post_seconds
            if args.probe_workload:
                item.setdefault("probe", {})["workload_type"] = args.probe_workload

    return config


def main() -> int:
    parser = argparse.ArgumentParser(
        description="PressureProbe synchronized experiment controller."
    )
    parser.add_argument("--config", default=None, help="Path to JSON suite config.")
    parser.add_argument("--experiment-id", default=None, help="Suite / experiment ID.")
    parser.add_argument(
        "--condition",
        choices=VALID_CONDITIONS,
        default=None,
        help="Single condition to run (overrides config conditions).",
    )
    parser.add_argument("--repetitions", type=int, default=None, help="Repetitions per condition.")
    parser.add_argument("--duration", type=float, default=None, help="Steady run duration (s).")
    parser.add_argument("--pre-seconds", type=float, default=None, help="Quiet pre-phase (s).")
    parser.add_argument("--active-seconds", type=float, default=None, help="Active contention (s).")
    parser.add_argument("--post-seconds", type=float, default=None, help="Quiet post-phase (s).")
    parser.add_argument("--psi-interval", type=float, default=None, help="PSI sampling interval (s).")
    parser.add_argument(
        "--probe-workload",
        choices=("cpu", "memory", "io", "synthetic"),
        default=None,
        help="Latency probe workload override.",
    )
    parser.add_argument("--cooldown", type=float, default=None, help="Cooldown between runs (s).")
    parser.add_argument(
        "--output-base-dir",
        default=None,
        help="Base directory for experiment outputs (default: data/experiments).",
    )
    parser.add_argument(
        "--pressure-dir",
        default=None,
        help="Optional PSI directory override (for testing).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    config = _load_config_with_overrides(args)
    run_dirs = run_suite(config, pressure_dir=args.pressure_dir)
    print(f"Completed {len(run_dirs)} experiment run(s):")
    for rdir in run_dirs:
        print(f"  - {rdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

