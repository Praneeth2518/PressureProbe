"""Safe, calibrated storage I/O contention worker for PressureProbe."""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import os
import shutil
import signal
import tempfile
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

IO_MODES = ("write_sync", "read_write", "fsync_burst")


def validate_io_disk_space(
    target_dir: Path,
    workers: int,
    file_size_mb: int,
    available_bytes: int | None = None,
) -> None:
    """Abort if free disk space is less than 3x total planned worker file size."""
    if workers <= 0:
        raise ValueError("workers must be positive.")
    if file_size_mb <= 0:
        raise ValueError("file_size_mb must be positive.")

    required_bytes = 3 * workers * file_size_mb * 1024 * 1024
    free_bytes = (
        available_bytes
        if available_bytes is not None
        else shutil.disk_usage(target_dir).free
    )
    if free_bytes < required_bytes:
        raise ValueError(
            f"Insufficient free disk space in {target_dir}: "
            f"{free_bytes / (1024 * 1024):.1f} MB free, requires at least "
            f"{required_bytes / (1024 * 1024):.1f} MB (3x planned footprint)."
        )


def _io_worker_loop(
    worker_id: int,
    work_dir_str: str,
    duration_seconds: float,
    file_size_mb: int,
    block_size_kb: int,
    mode: str,
    stop_event: Any,
) -> None:
    """Perform synchronized block I/O inside the isolated temporary directory."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda _s, _f: stop_event.set())

    work_dir = Path(work_dir_str)
    file_path = work_dir / f"io_worker_{worker_id}.bin"
    block_bytes = block_size_kb * 1024
    total_bytes = file_size_mb * 1024 * 1024
    num_blocks = max(1, total_bytes // block_bytes)
    payload = b"\x3c" * block_bytes

    flags = os.O_RDWR | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    if mode in ("write_sync", "fsync_burst") and hasattr(os, "O_SYNC"):
        flags |= os.O_SYNC

    fd = os.open(str(file_path), flags, 0o600)
    deadline = time.monotonic() + duration_seconds
    block_idx = 0

    try:
        while not stop_event.is_set() and time.monotonic() < deadline:
            offset = (block_idx % num_blocks) * block_bytes
            os.lseek(fd, offset, os.SEEK_SET)
            os.write(fd, payload)
            if mode in ("write_sync", "fsync_burst") or (
                mode == "read_write" and block_idx % 4 == 0
            ):
                os.fsync(fd)

            if mode == "read_write":
                os.lseek(fd, offset, os.SEEK_SET)
                os.read(fd, block_bytes)
            elif mode == "fsync_burst":
                os.fsync(fd)

            block_idx += 1
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def run_io_worker(
    duration_seconds: float = 20.0,
    workers: int = 2,
    file_size_mb: int = 64,
    block_size_kb: int = 64,
    mode: str = "write_sync",
    temp_dir: Path | str | None = None,
) -> int:
    """Run synchronized storage I/O contention inside a self-cleaning temp dir."""
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive.")
    if block_size_kb <= 0:
        raise ValueError("block_size_kb must be positive.")
    if mode not in IO_MODES:
        raise ValueError(f"Unsupported mode {mode!r}. Expected one of {IO_MODES}.")

    base_dir = Path(temp_dir) if temp_dir is not None else Path(tempfile.gettempdir())
    base_dir.mkdir(parents=True, exist_ok=True)
    validate_io_disk_space(base_dir, workers=workers, file_size_mb=file_size_mb)

    isolated_dir = Path(
        tempfile.mkdtemp(prefix="pressureprobe_io_", dir=str(base_dir))
    )
    stop_event = multiprocessing.Event()
    processes: list[multiprocessing.Process] = []
    previous_handlers: dict[int, Any] = {}

    def _handle_signal(signum: int, _frame: Any) -> None:
        logger.info("I/O worker received signal %s; stopping workers.", signum)
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            previous_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_signal)
        except (ValueError, OSError):
            pass

    print(
        f"I/O worker started: {workers} worker(s), mode={mode}, "
        f"file_size={file_size_mb} MB, block={block_size_kb} KB, "
        f"dir={isolated_dir}"
    )
    try:
        for idx in range(workers):
            proc = multiprocessing.Process(
                target=_io_worker_loop,
                args=(
                    idx,
                    str(isolated_dir),
                    duration_seconds,
                    file_size_mb,
                    block_size_kb,
                    mode,
                    stop_event,
                ),
                daemon=False,
            )
            proc.start()
            processes.append(proc)

        deadline = time.monotonic() + duration_seconds + 3.0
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
        shutil.rmtree(isolated_dir, ignore_errors=True)
        for sig, handler in previous_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass

    print("I/O worker finished and cleaned up temporary directory.")
    return 0


def main() -> int:
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(
        description="PressureProbe safe storage I/O contention worker."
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
        default=2,
        help="Number of concurrent I/O workers (default: 2).",
    )
    parser.add_argument(
        "--file-size-mb",
        type=int,
        default=64,
        help="Per-worker scratch file size in MB (default: 64).",
    )
    parser.add_argument(
        "--block-size-kb",
        type=int,
        default=64,
        help="Block size in KB per write/read (default: 64).",
    )
    parser.add_argument(
        "--mode",
        choices=IO_MODES,
        default="write_sync",
        help="I/O pattern mode (default: write_sync).",
    )
    parser.add_argument(
        "--temp-dir",
        default=None,
        help="Base temporary directory for isolated scratch folder.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    try:
        return run_io_worker(
            duration_seconds=args.duration,
            workers=args.workers,
            file_size_mb=args.file_size_mb,
            block_size_kb=args.block_size_kb,
            mode=args.mode,
            temp_dir=args.temp_dir,
        )
    except ValueError as exc:
        logger.error("%s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

