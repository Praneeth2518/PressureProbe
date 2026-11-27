"""Multi-process CPU contention worker for PressureProbe."""

from __future__ import annotations

import argparse
import hashlib
import logging
import multiprocessing
import os
import signal
import sys
import time
from typing import Any

logger = logging.getLogger(__name__)


def _parse_pin_cores(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    cores: list[int] = []
    for part in raw.split(","):
        stripped = part.strip()
        if not stripped:
            continue
        core_id = int(stripped)
        if core_id < 0:
            raise ValueError(f"Core ID must be non-negative: {core_id}")
        cores.append(core_id)
    return cores or None


def _cpu_burn_loop(
    duration_seconds: float,
    stop_event: Any,
    core_id: int | None = None,
) -> None:
    """Execute tight CPU-bound hash/arithmetic loop inside a child process."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda _s, _f: stop_event.set())

    if core_id is not None:
        if hasattr(os, "sched_setaffinity"):
            try:
                os.sched_setaffinity(0, {core_id})
            except OSError as exc:
                logger.warning("Failed to pin worker to core %d: %s", core_id, exc)
        else:
            logger.warning(
                "CPU core pinning requested (--pin-cores), but os.sched_setaffinity "
                "is unavailable on this platform."
            )

    deadline = time.monotonic() + duration_seconds
    acc = 0
    payload = b"pressureprobe-cpu-burn"
    while not stop_event.is_set() and time.monotonic() < deadline:
        payload = hashlib.sha256(payload).digest()
        acc = (acc + payload[0]) & 0xFFFFFFFF


def run_cpu_worker(
    duration_seconds: float = 20.0,
    workers: int | None = None,
    pin_cores: list[int] | None = None,
) -> int:
    """Spawn N independent CPU-bound processes and clean up deterministically."""
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive.")

    worker_count = workers if workers is not None else (os.cpu_count() or 2)
    if worker_count <= 0:
        raise ValueError("workers must be positive.")

    if pin_cores is not None and not hasattr(os, "sched_setaffinity"):
        logger.warning(
            "os.sched_setaffinity is unsupported on this OS; ignoring --pin-cores."
        )

    stop_event = multiprocessing.Event()
    processes: list[multiprocessing.Process] = []
    previous_handlers: dict[int, Any] = {}

    def _handle_signal(signum: int, _frame: Any) -> None:
        logger.info("CPU worker received signal %s; terminating children.", signum)
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            previous_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_signal)
        except (ValueError, OSError):
            pass

    print(
        f"CPU worker started: {worker_count} process(es) for {duration_seconds:.2f}s."
    )
    try:
        for idx in range(worker_count):
            core_id = pin_cores[idx % len(pin_cores)] if pin_cores else None
            proc = multiprocessing.Process(
                target=_cpu_burn_loop,
                args=(duration_seconds, stop_event, core_id),
                daemon=False,
            )
            proc.start()
            processes.append(proc)

        deadline = time.monotonic() + duration_seconds + 2.0
        for proc in processes:
            remaining = max(0.1, deadline - time.monotonic())
            proc.join(timeout=remaining)
            if proc.is_alive():
                stop_event.set()
                proc.terminate()
                proc.join(timeout=2.0)
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=1.0)
    finally:
        stop_event.set()
        for proc in processes:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=1.0)
        for sig, handler in previous_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass

    print("CPU worker finished cleanly.")
    return 0


def main() -> int:
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(
        description="PressureProbe multi-process CPU contention worker."
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=20.0,
        help="Duration in seconds (default: 20.0).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of worker processes (default: logical CPU count).",
    )
    parser.add_argument(
        "--pin-cores",
        default=None,
        help="Comma-separated core IDs for Linux affinity (e.g. 0,1).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    try:
        pin_cores = _parse_pin_cores(args.pin_cores)
        return run_cpu_worker(
            duration_seconds=args.duration,
            workers=args.workers,
            pin_cores=pin_cores,
        )
    except ValueError as exc:
        logger.error("%s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
