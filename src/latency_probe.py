"""Calibrated application latency probe for PressureProbe."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import signal
import statistics
import tempfile
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

WORKLOAD_TYPES = ("cpu", "memory", "io", "synthetic")

DEFAULT_WORK_UNITS: dict[str, int] = {
    "cpu": 15000,
    "memory": 1,
    "io": 4,
    "synthetic": 1000,
}

LATENCY_CSV_COLUMNS = [
    "iteration",
    "timestamp_utc",
    "start_monotonic_ns",
    "end_monotonic_ns",
    "elapsed_s",
    "latency_ms",
    "workload_type",
]

LEGACY_LATENCY_CSV_COLUMNS = [
    "timestamp_utc",
    "sample_number",
    "latency_ms",
]

PAGE_SIZE_BYTES = 4096


def _utc_iso_ms() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def create_workload(
    workload_type: str = "cpu",
    work_units: int | None = None,
    memory_mb: int = 32,
    io_kb: int = 64,
    temp_dir: Path | str | None = None,
) -> tuple[Callable[[], Any], Callable[[], None]]:
    """Build a calibrated resource-matched workload callable and cleanup hook."""
    if workload_type not in WORKLOAD_TYPES:
        raise ValueError(
            f"Unsupported workload_type {workload_type!r}. "
            f"Expected one of {WORKLOAD_TYPES}."
        )

    units = (
        DEFAULT_WORK_UNITS[workload_type]
        if work_units is None
        else int(work_units)
    )
    if units <= 0:
        raise ValueError("work_units must be positive.")

    if workload_type == "synthetic":
        def _synthetic_op() -> int:
            return sum(range(units))

        return _synthetic_op, lambda: None

    if workload_type == "cpu":
        state = {"counter": 0}

        def _cpu_op() -> bytes:
            state["counter"] += 1
            digest = f"pressureprobe-{state['counter']}".encode("utf-8")
            for _ in range(units):
                digest = hashlib.sha256(digest).digest()
            return digest

        return _cpu_op, lambda: None

    if workload_type == "memory":
        if memory_mb <= 0:
            raise ValueError("memory_mb must be positive.")
        total_bytes = memory_mb * 1024 * 1024
        buffer = bytearray(total_bytes)
        # Touch each page initially so virtual memory is backed before warmup.
        for offset in range(0, total_bytes, PAGE_SIZE_BYTES):
            buffer[offset] = 1

        def _memory_op() -> int:
            checksum = 0
            for _ in range(units):
                for offset in range(0, total_bytes, PAGE_SIZE_BYTES):
                    val = (buffer[offset] + 1) & 0xFF
                    buffer[offset] = val
                    checksum += val
            return checksum

        def _memory_cleanup() -> None:
            buffer.clear()

        return _memory_op, _memory_cleanup

    # workload_type == "io"
    if io_kb <= 0:
        raise ValueError("io_kb must be positive.")

    parent_dir = Path(temp_dir) if temp_dir is not None else None
    if parent_dir is not None:
        parent_dir.mkdir(parents=True, exist_ok=True)
    probe_dir = Path(
        tempfile.mkdtemp(
            prefix="pressureprobe_io_probe_",
            dir=str(parent_dir) if parent_dir is not None else None,
        )
    )
    probe_file = probe_dir / "probe_io.bin"
    total_bytes = io_kb * 1024
    chunk_size = max(512, total_bytes // units)
    payload = b"\x5a" * chunk_size
    file_handle = probe_file.open("w+b")

    def _io_op() -> int:
        read_total = 0
        for step in range(units):
            offset = step * chunk_size
            file_handle.seek(offset)
            file_handle.write(payload)
            file_handle.flush()
            os.fsync(file_handle.fileno())
            file_handle.seek(offset)
            data = file_handle.read(chunk_size)
            read_total += len(data)
        return read_total

    def _io_cleanup() -> None:
        try:
            file_handle.close()
        finally:
            shutil.rmtree(probe_dir, ignore_errors=True)

    return _io_op, _io_cleanup


def measure_operation_latency(
    operation: Callable[[], Any],
    repetitions: int = 100,
    sleep_ms: float = 0.0,
    warmup: int = 0,
    workload_type: str = "synthetic",
) -> list[dict[str, Any]]:
    """Measure each operation's execution time with dual-clock timestamps."""
    if repetitions <= 0:
        raise ValueError("repetitions must be positive.")
    if warmup < 0:
        raise ValueError("warmup must be non-negative.")
    if sleep_ms < 0:
        raise ValueError("sleep_ms must be non-negative.")

    for _ in range(warmup):
        operation()

    measurements: list[dict[str, Any]] = []
    run_start_ns = time.monotonic_ns()

    for index in range(1, repetitions + 1):
        timestamp_utc = _utc_iso_ms()
        start_mono_ns = time.monotonic_ns()
        start_perf = time.perf_counter()
        operation()
        end_perf = time.perf_counter()
        end_mono_ns = time.monotonic_ns()

        latency_ms = (end_perf - start_perf) * 1000.0
        elapsed_s = (end_mono_ns - run_start_ns) / 1e9

        measurements.append(
            {
                "iteration": index,
                "sample_number": index,
                "timestamp_utc": timestamp_utc,
                "start_monotonic_ns": start_mono_ns,
                "end_monotonic_ns": end_mono_ns,
                "elapsed_s": round(elapsed_s, 6),
                "latency_ms": latency_ms,
                "workload_type": workload_type,
            }
        )

        if sleep_ms > 0 and index < repetitions:
            time.sleep(sleep_ms / 1000.0)

    return measurements


def _nearest_rank_percentile(ordered: list[float], percentile: float) -> float:
    index = math.ceil((percentile / 100.0) * len(ordered)) - 1
    index = max(0, min(index, len(ordered) - 1))
    return ordered[index]


def compute_latency_stats(
    measurements: list[dict[str, Any]],
) -> dict[str, float | int]:
    """Calculate descriptive latency statistics including P95, P99, and std."""
    if not measurements:
        raise ValueError("measurements must not be empty.")

    latency_values = [float(item["latency_ms"]) for item in measurements]

    if any(not math.isfinite(val) or val < 0 for val in latency_values):
        raise ValueError("Latency values must be finite and non-negative.")

    ordered = sorted(latency_values)
    std_ms = statistics.stdev(ordered) if len(ordered) > 1 else 0.0

    return {
        "count": len(ordered),
        "mean_ms": statistics.mean(ordered),
        "median_ms": statistics.median(ordered),
        "p95_ms": _nearest_rank_percentile(ordered, 95.0),
        "p99_ms": _nearest_rank_percentile(ordered, 99.0),
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
        "std_ms": std_ms,
    }


def summarize_latency(
    measurements: list[dict[str, Any]],
) -> dict[str, float | int]:
    """Backward-compatible wrapper returning stats plus legacy 'samples' key."""
    stats = compute_latency_stats(measurements)
    return {
        "samples": stats["count"],
        **stats,
    }


def save_latency_csv(
    measurements: list[dict[str, Any]],
    output_path: Path | str,
) -> Path:
    """Save timestamped latency measurements to CSV."""
    if not measurements:
        raise ValueError("measurements must not be empty.")

    resolved_path = Path(output_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    first_row = measurements[0]
    if "iteration" in first_row:
        fieldnames = LATENCY_CSV_COLUMNS
    else:
        fieldnames = LEGACY_LATENCY_CSV_COLUMNS

    with resolved_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(measurements)

    return resolved_path


def run_latency_probe(
    output_path: Path | str = Path("results") / "latency_baseline.csv",
    workload_type: str = "cpu",
    duration_seconds: float | None = None,
    iterations: int | None = None,
    warmup: int = 5,
    sleep_ms: float = 50.0,
    work_units: int | None = None,
    memory_mb: int = 32,
    io_kb: int = 64,
    temp_dir: Path | str | None = None,
    summary_output_path: Path | str | None = None,
    stop_event: threading.Event | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float | int]]:
    """Run calibrated workload latency measurements with graceful signal handling."""
    if duration_seconds is not None and duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive.")
    if iterations is not None and iterations <= 0:
        raise ValueError("iterations must be positive.")
    if duration_seconds is None and iterations is None:
        iterations = 100
    if warmup < 0:
        raise ValueError("warmup must be non-negative.")
    if sleep_ms < 0:
        raise ValueError("sleep_ms must be non-negative.")

    event = stop_event or threading.Event()
    previous_handlers: dict[int, Any] = {}
    in_main_thread = threading.current_thread() is threading.main_thread()

    def _handle_signal(_signum: int, _frame: Any) -> None:
        event.set()

    if in_main_thread:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                previous_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _handle_signal)
            except (ValueError, OSError):
                pass

    operation, cleanup = create_workload(
        workload_type=workload_type,
        work_units=work_units,
        memory_mb=memory_mb,
        io_kb=io_kb,
        temp_dir=temp_dir,
    )

    measurements: list[dict[str, Any]] = []
    try:
        for _ in range(warmup):
            if event.is_set():
                break
            operation()

        run_start_ns = time.monotonic_ns()
        deadline_ns = (
            run_start_ns + int(duration_seconds * 1e9)
            if duration_seconds is not None
            else None
        )

        index = 0
        while not event.is_set():
            if iterations is not None and index >= iterations:
                break
            if deadline_ns is not None and time.monotonic_ns() >= deadline_ns:
                break

            index += 1
            timestamp_utc = _utc_iso_ms()
            start_mono_ns = time.monotonic_ns()
            start_perf = time.perf_counter()
            operation()
            end_perf = time.perf_counter()
            end_mono_ns = time.monotonic_ns()

            measurements.append(
                {
                    "iteration": index,
                    "timestamp_utc": timestamp_utc,
                    "start_monotonic_ns": start_mono_ns,
                    "end_monotonic_ns": end_mono_ns,
                    "elapsed_s": round((end_mono_ns - run_start_ns) / 1e9, 6),
                    "latency_ms": (end_perf - start_perf) * 1000.0,
                    "workload_type": workload_type,
                }
            )

            if sleep_ms > 0 and not event.is_set():
                wait_s = sleep_ms / 1000.0
                if deadline_ns is not None:
                    remaining_s = (deadline_ns - time.monotonic_ns()) / 1e9
                    if remaining_s <= 0:
                        break
                    wait_s = min(wait_s, remaining_s)
                event.wait(timeout=wait_s)
    finally:
        if in_main_thread:
            for sig, handler in previous_handlers.items():
                try:
                    signal.signal(sig, handler)
                except (ValueError, OSError):
                    pass
        cleanup()
        if measurements:
            save_latency_csv(measurements, output_path)

    if not measurements:
        raise RuntimeError("No latency measurements were recorded.")

    summary = compute_latency_stats(measurements)
    if summary_output_path is not None:
        summary_path = Path(summary_output_path)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )

    return measurements, summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="PressureProbe calibrated application latency probe."
    )
    parser.add_argument(
        "--workload-type",
        choices=WORKLOAD_TYPES,
        default="cpu",
        help="Resource-matched workload type (default: cpu).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Run duration in seconds.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=None,
        help="Fixed operation count (default: 100 if --duration not set).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Warmup iterations excluded from metrics (default: 5).",
    )
    parser.add_argument(
        "--sleep-ms",
        type=float,
        default=50.0,
        help="Pause between operations in ms (default: 50.0).",
    )
    parser.add_argument(
        "--work-units",
        type=int,
        default=None,
        help="Workload-specific unit count.",
    )
    parser.add_argument(
        "--memory-mb",
        type=int,
        default=32,
        help="Buffer size in MB for memory workload (default: 32).",
    )
    parser.add_argument(
        "--io-kb",
        type=int,
        default=64,
        help="I/O bytes per operation in KB for io workload (default: 64).",
    )
    parser.add_argument(
        "--temp-dir",
        default=None,
        help="Temporary directory for I/O probe file.",
    )
    parser.add_argument(
        "--output",
        default=str(Path("results") / "latency_baseline.csv"),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--summary-output",
        default=None,
        help="Optional JSON summary output path.",
    )
    args = parser.parse_args()

    measurements, summary = run_latency_probe(
        output_path=args.output,
        workload_type=args.workload_type,
        duration_seconds=args.duration,
        iterations=args.iterations,
        warmup=args.warmup,
        sleep_ms=args.sleep_ms,
        work_units=args.work_units,
        memory_mb=args.memory_mb,
        io_kb=args.io_kb,
        temp_dir=args.temp_dir,
        summary_output_path=args.summary_output,
    )

    print("PressureProbe Latency Probe")
    print(f"Workload: {args.workload_type}")
    print(f"Samples: {summary['count']}")
    print(f"Mean latency: {summary['mean_ms']:.6f} ms")
    print(f"Median latency: {summary['median_ms']:.6f} ms")
    print(f"P95 latency: {summary['p95_ms']:.6f} ms")
    print(f"P99 latency: {summary['p99_ms']:.6f} ms")
    print(f"Min/Max latency: {summary['min_ms']:.6f} / {summary['max_ms']:.6f} ms")
    print(f"Stddev latency: {summary['std_ms']:.6f} ms")
    print(f"Measurements saved to: {Path(args.output).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
