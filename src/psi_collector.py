"""Linux Pressure Stall Information (PSI) collector with monotonic alignment."""

from __future__ import annotations

import argparse
import csv
import logging
import math
import platform
import signal
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PSI_RESOURCES = ("cpu", "memory", "io")
PSI_CATEGORIES = ("some", "full")
PSI_FIELDS = ("avg10", "avg60", "avg300", "total", "interval_pct")

PSI_FILES: dict[str, Path] = {
    resource: Path(f"/proc/pressure/{resource}")
    for resource in PSI_RESOURCES
}

PSI_CSV_COLUMNS: list[str] = [
    "timestamp_utc",
    "monotonic_ns",
    "elapsed_s",
    *[
        f"{resource}_{category}_{field}"
        for resource in PSI_RESOURCES
        for category in PSI_CATEGORIES
        for field in PSI_FIELDS
    ],
]

_REQUIRED_PSI_KEYS = ("avg10", "avg60", "avg300", "total")


def parse_psi_line(line: str) -> dict[str, Any]:
    """Parse one PSI line into validated metric measurements."""
    stripped = line.strip()
    if not stripped:
        raise ValueError("PSI line is empty.")

    parts = stripped.split()
    category = parts[0]
    if category not in PSI_CATEGORIES:
        raise ValueError(
            f"Unsupported PSI category {category!r}; expected 'some' or 'full'."
        )

    metrics: dict[str, Any] = {"type": category}
    for item in parts[1:]:
        if "=" not in item:
            raise ValueError(f"Malformed PSI token {item!r} in line {line!r}.")
        key, raw_value = item.split("=", 1)

        if key == "total":
            try:
                value_int = int(raw_value)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid integer for 'total': {raw_value!r}"
                ) from exc
            if value_int < 0:
                raise ValueError(f"Negative 'total' counter: {value_int}")
            metrics[key] = value_int
        elif key in ("avg10", "avg60", "avg300"):
            try:
                value_float = float(raw_value)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid float for {key!r}: {raw_value!r}"
                ) from exc
            if not math.isfinite(value_float) or value_float < 0.0:
                raise ValueError(
                    f"Invalid non-finite or negative value for {key!r}: {value_float}"
                )
            metrics[key] = value_float
        else:
            raise ValueError(f"Unknown PSI field {key!r} in line {line!r}.")

    missing = [key for key in _REQUIRED_PSI_KEYS if key not in metrics]
    if missing:
        raise ValueError(f"Missing PSI keys {missing} in line {line!r}.")

    return metrics


def read_psi_file(path: Path | str) -> dict[str, dict[str, Any]]:
    """Read a PSI virtual file and return measurements keyed by category."""
    file_path = Path(path)
    result: dict[str, dict[str, Any]] = {}

    with file_path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            metrics = parse_psi_line(line)
            result[metrics["type"]] = metrics

    if not result:
        raise ValueError(f"PSI file {file_path} contained no valid lines.")

    return result


def compute_interval_pct(
    current_total: int,
    prev_total: int,
    delta_time_s: float,
) -> float | str:
    """Compute exact interval stall percentage from cumulative microsecond deltas."""
    if delta_time_s <= 0:
        logger.warning(
            "Non-positive sample interval (%.9f s); emitting empty interval_pct.",
            delta_time_s,
        )
        return ""

    delta_t_us = current_total - prev_total
    if delta_t_us < 0:
        logger.warning(
            "PSI total counter decreased (%d -> %d); emitting empty interval_pct.",
            prev_total,
            current_total,
        )
        return ""

    return round((delta_t_us / (delta_time_s * 1_000_000.0)) * 100.0, 6)


def _utc_iso_ms() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _build_empty_row(
    timestamp_utc: str,
    monotonic_ns: int,
    elapsed_s: float,
) -> dict[str, Any]:
    row: dict[str, Any] = {col: "" for col in PSI_CSV_COLUMNS}
    row["timestamp_utc"] = timestamp_utc
    row["monotonic_ns"] = monotonic_ns
    row["elapsed_s"] = round(elapsed_s, 6)
    return row


def collect_sample(
    pressure_dir: Path | str | None = None,
    start_monotonic_ns: int | None = None,
    prev_sample: dict[str, Any] | None = None,
    system_name: str | None = None,
) -> dict[str, Any]:
    """Collect one dual-clock timestamped PSI sample.

    Live collection from /proc/pressure requires Linux; pass `pressure_dir`
    only for deterministic tests against fixture files.
    """
    detected_system = system_name or platform.system()
    if pressure_dir is None and detected_system != "Linux":
        raise RuntimeError(
            "Real PSI collection requires Linux (/proc/pressure/*). "
            f"Detected OS: {detected_system}. Pass a custom pressure_dir for tests."
        )

    mono_ns = time.monotonic_ns()
    timestamp_utc = _utc_iso_ms()
    elapsed_s = (
        0.0
        if start_monotonic_ns is None
        else (mono_ns - start_monotonic_ns) / 1e9
    )

    sample = _build_empty_row(timestamp_utc, mono_ns, elapsed_s)

    delta_time_s: float | None = None
    if prev_sample is not None and "monotonic_ns" in prev_sample:
        delta_time_s = (mono_ns - int(prev_sample["monotonic_ns"])) / 1e9

    base_dir = Path(pressure_dir) if pressure_dir is not None else None
    for resource in PSI_RESOURCES:
        path = (base_dir / resource) if base_dir is not None else PSI_FILES[resource]
        try:
            measurements = read_psi_file(path)
        except (OSError, ValueError) as exc:
            logger.warning("Could not read %s: %s", path, exc)
            continue

        for category in PSI_CATEGORIES:
            if category not in measurements:
                continue
            metrics = measurements[category]
            prefix = f"{resource}_{category}"
            sample[f"{prefix}_avg10"] = metrics["avg10"]
            sample[f"{prefix}_avg60"] = metrics["avg60"]
            sample[f"{prefix}_avg300"] = metrics["avg300"]
            sample[f"{prefix}_total"] = metrics["total"]

            if prev_sample is not None and delta_time_s is not None:
                prev_total = prev_sample.get(f"{prefix}_total", "")
                if prev_total != "" and prev_total is not None:
                    sample[f"{prefix}_interval_pct"] = compute_interval_pct(
                        int(metrics["total"]),
                        int(prev_total),
                        delta_time_s,
                    )

    return sample


def _write_psi_csv(output_path: Path, samples: list[dict[str, Any]]) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=PSI_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(samples)
    return output_path


def collect_to_csv(
    output_path: Path | str,
    interval_seconds: float = 1.0,
    duration_seconds: float = 10.0,
    pressure_dir: Path | str | None = None,
    stop_event: threading.Event | None = None,
    system_name: str | None = None,
) -> Path:
    """Collect PSI samples periodically and save them to a standardized CSV."""
    if interval_seconds <= 0 or duration_seconds <= 0:
        raise ValueError("Interval and duration must be positive.")

    detected_system = system_name or platform.system()
    if pressure_dir is None and detected_system != "Linux":
        raise RuntimeError(
            "Real PSI collection requires Linux (/proc/pressure/*). "
            f"Detected OS: {detected_system}."
        )

    resolved_output = Path(output_path)
    event = stop_event or threading.Event()
    samples: list[dict[str, Any]] = []

    previous_handlers: dict[int, Any] = {}
    in_main_thread = threading.current_thread() is threading.main_thread()

    def _handle_signal(signum: int, _frame: Any) -> None:
        logger.info("Received signal %s; stopping PSI collector cleanly.", signum)
        event.set()

    if in_main_thread:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                previous_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _handle_signal)
            except (ValueError, OSError):
                pass

    start_ns = time.monotonic_ns()
    deadline_ns = start_ns + int(duration_seconds * 1e9)
    prev_sample: dict[str, Any] | None = None

    try:
        while not event.is_set() and time.monotonic_ns() < deadline_ns:
            sample = collect_sample(
                pressure_dir=pressure_dir,
                start_monotonic_ns=start_ns,
                prev_sample=prev_sample,
                system_name=detected_system,
            )
            samples.append(sample)
            prev_sample = sample

            remaining_s = (deadline_ns - time.monotonic_ns()) / 1e9
            if remaining_s <= 0 or event.is_set():
                break
            event.wait(timeout=min(interval_seconds, remaining_s))
    finally:
        if in_main_thread:
            for sig, handler in previous_handlers.items():
                try:
                    signal.signal(sig, handler)
                except (ValueError, OSError):
                    pass
        if samples:
            _write_psi_csv(resolved_output, samples)

    if not samples:
        raise RuntimeError("No PSI samples were collected.")

    print(f"Collected {len(samples)} samples.")
    print(f"Saved measurements to: {resolved_output.resolve()}")
    return resolved_output


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Collect Linux PSI metrics to a standardized CSV."
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Collection duration in seconds (default: 10.0).",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Sampling interval in seconds (default: 1.0).",
    )
    parser.add_argument(
        "--output",
        default="data/raw/psi_baseline.csv",
        help="Output CSV path (default: data/raw/psi_baseline.csv).",
    )
    parser.add_argument(
        "--pressure-dir",
        default=None,
        help="Optional custom PSI directory (for testing).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    try:
        collect_to_csv(
            output_path=args.output,
            interval_seconds=args.interval,
            duration_seconds=args.duration,
            pressure_dir=args.pressure_dir,
        )
        return 0
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
