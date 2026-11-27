"""Safe, calibrated memory contention worker for PressureProbe."""

from __future__ import annotations

import argparse
import gc
import logging
import signal
import threading
import time
from typing import Any

import psutil

logger = logging.getLogger(__name__)

PAGE_SIZE_BYTES = 4096


def validate_memory_target(
    target_mb: int,
    max_ram_fraction: float = 0.75,
    allow_unsafe: bool = False,
    total_ram_bytes: int | None = None,
) -> int:
    """Validate requested allocation size against system RAM safety guardrails."""
    if target_mb <= 0:
        raise ValueError("target_mb must be positive.")
    if not (0.0 < max_ram_fraction <= 1.0):
        raise ValueError("max_ram_fraction must be in (0, 1.0].")

    total_bytes = (
        total_ram_bytes
        if total_ram_bytes is not None
        else psutil.virtual_memory().total
    )
    total_mb = total_bytes / (1024 * 1024)
    safe_limit_mb = int(total_mb * max_ram_fraction)

    if not allow_unsafe and target_mb > safe_limit_mb:
        raise ValueError(
            f"Requested target_mb={target_mb} MB exceeds safety limit "
            f"{safe_limit_mb} MB ({max_ram_fraction:.0%} of {total_mb:.0f} MB total RAM). "
            "Reduce --target-mb or pass --allow-unsafe to override."
        )
    return safe_limit_mb


def run_memory_worker(
    target_mb: int = 256,
    chunk_mb: int = 16,
    duration_seconds: float = 20.0,
    max_ram_fraction: float = 0.75,
    touch_interval_ms: float = 100.0,
    allow_unsafe: bool = False,
    stop_event: threading.Event | None = None,
) -> int:
    """Allocate target memory in chunks and stride pages to induce memory pressure."""
    if chunk_mb <= 0:
        raise ValueError("chunk_mb must be positive.")
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive.")
    if touch_interval_ms < 0:
        raise ValueError("touch_interval_ms must be non-negative.")

    validate_memory_target(
        target_mb=target_mb,
        max_ram_fraction=max_ram_fraction,
        allow_unsafe=allow_unsafe,
    )

    event = stop_event or threading.Event()
    previous_handlers: dict[int, Any] = {}
    in_main_thread = threading.current_thread() is threading.main_thread()

    def _handle_signal(signum: int, _frame: Any) -> None:
        logger.info("Memory worker received signal %s; releasing memory.", signum)
        event.set()

    if in_main_thread:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                previous_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _handle_signal)
            except (ValueError, OSError):
                pass

    chunks: list[bytearray] = []
    allocated_mb = 0
    deadline = time.monotonic() + duration_seconds

    print(
        f"Memory worker started: target={target_mb} MB, chunk={chunk_mb} MB, "
        f"duration={duration_seconds:.2f}s."
    )
    try:
        while allocated_mb < target_mb and not event.is_set():
            if time.monotonic() >= deadline:
                break
            next_mb = min(chunk_mb, target_mb - allocated_mb)
            buf = bytearray(next_mb * 1024 * 1024)
            # Touch every 4KB page with non-zero byte to force physical backing.
            for offset in range(0, len(buf), PAGE_SIZE_BYTES):
                buf[offset] = 0xA5
            chunks.append(buf)
            allocated_mb += next_mb

        step = 1
        while not event.is_set() and time.monotonic() < deadline:
            byte_val = (step % 254) + 1
            for buf in chunks:
                if event.is_set() or time.monotonic() >= deadline:
                    break
                for offset in range(0, len(buf), PAGE_SIZE_BYTES):
                    buf[offset] = byte_val
            step += 1

            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0 or event.is_set():
                break
            if touch_interval_ms > 0:
                event.wait(timeout=min(touch_interval_ms / 1000.0, remaining_s))
    except MemoryError:
        logger.warning(
            "MemoryError encountered at %d MB allocated; releasing buffers.",
            allocated_mb,
        )
    finally:
        chunks.clear()
        gc.collect()
        if in_main_thread:
            for sig, handler in previous_handlers.items():
                try:
                    signal.signal(sig, handler)
                except (ValueError, OSError):
                    pass

    print(f"Memory worker finished cleanly (peak allocated {allocated_mb} MB).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="PressureProbe safe memory contention worker."
    )
    parser.add_argument(
        "--target-mb",
        type=int,
        default=256,
        help="Target memory allocation in MB (default: 256).",
    )
    parser.add_argument(
        "--chunk-mb",
        type=int,
        default=16,
        help="Allocation chunk size in MB (default: 16).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=20.0,
        help="Duration in seconds (default: 20.0).",
    )
    parser.add_argument(
        "--max-ram-fraction",
        type=float,
        default=0.75,
        help="Safety cap as fraction of total RAM (default: 0.75).",
    )
    parser.add_argument(
        "--touch-interval-ms",
        type=float,
        default=100.0,
        help="Pause between page-touch sweeps in ms (default: 100.0).",
    )
    parser.add_argument(
        "--allow-unsafe",
        action="store_true",
        help="Bypass max_ram_fraction guardrail.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    try:
        return run_memory_worker(
            target_mb=args.target_mb,
            chunk_mb=args.chunk_mb,
            duration_seconds=args.duration,
            max_ram_fraction=args.max_ram_fraction,
            touch_interval_ms=args.touch_interval_ms,
            allow_unsafe=args.allow_unsafe,
        )
    except ValueError as exc:
        logger.error("%s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

