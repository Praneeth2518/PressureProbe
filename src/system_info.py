"""Collect reproducible Linux/cross-platform system metadata for PressureProbe."""

from __future__ import annotations

import json
import os
import platform
from pathlib import Path
from typing import Any

import psutil

from src.psi_collector import PSI_RESOURCES, parse_psi_line

DEFAULT_PRESSURE_DIR = Path("/proc/pressure")
DEFAULT_OS_RELEASE_PATH = Path("/etc/os-release")
DEFAULT_GOVERNOR_PATH = Path(
    "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
)


def _read_linux_distro(os_release_path: Path) -> str | None:
    """Parse human-readable Linux distribution name from /etc/os-release."""
    if not os_release_path.is_file():
        return None

    values: dict[str, str] = {}
    try:
        for raw_line in os_release_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            values[key.strip()] = val.strip().strip('"').strip("'")
    except OSError:
        return None

    if "PRETTY_NAME" in values:
        return values["PRETTY_NAME"]
    name = values.get("NAME")
    version_id = values.get("VERSION_ID")
    if name and version_id:
        return f"{name} {version_id}"
    return name


def _read_cpu_governor(governor_path: Path) -> str | None:
    """Read the CPU frequency scaling governor if exposed."""
    if not governor_path.is_file():
        return None
    try:
        content = governor_path.read_text(encoding="utf-8").strip()
        return content or None
    except OSError:
        return None


def _inspect_psi_schema(
    pressure_dir: Path,
    allow_read: bool,
) -> tuple[bool, dict[str, dict[str, Any]]]:
    """Inspect available PSI files, categories present, and raw sample lines."""
    schema: dict[str, dict[str, Any]] = {}
    all_available = allow_read

    for resource in PSI_RESOURCES:
        resource_path = pressure_dir / resource
        entry: dict[str, Any] = {
            "path": str(resource_path),
            "available": False,
            "categories": [],
            "raw_lines": [],
        }

        if not allow_read or not resource_path.is_file():
            all_available = False
            schema[resource] = entry
            continue

        try:
            raw_text = resource_path.read_text(encoding="utf-8")
            lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
            categories: list[str] = []
            for line in lines:
                parsed = parse_psi_line(line)
                categories.append(parsed["type"])

            entry["available"] = bool(categories)
            entry["categories"] = categories
            entry["raw_lines"] = lines
            if not entry["available"]:
                all_available = False
        except (OSError, ValueError) as exc:
            entry["error"] = str(exc)
            all_available = False

        schema[resource] = entry

    return all_available, schema


def collect_system_info(
    pressure_dir: Path | str | None = None,
    os_release_path: Path | str = DEFAULT_OS_RELEASE_PATH,
    governor_path: Path | str = DEFAULT_GOVERNOR_PATH,
    system_name: str | None = None,
) -> dict[str, Any]:
    """Collect reproducible system hardware, OS, and PSI schema metadata."""
    detected_system = system_name or platform.system()
    is_linux = detected_system == "Linux"

    try:
        vm = psutil.virtual_memory()
        total_ram_mb: float | None = round(vm.total / (1024 * 1024), 2)
        available_ram_mb: float | None = round(vm.available / (1024 * 1024), 2)
    except (RuntimeError, OSError):
        total_ram_mb = None
        available_ram_mb = None

    try:
        swap = psutil.swap_memory()
        swap_total_mb: float | None = round(swap.total / (1024 * 1024), 2)
        swap_used_mb: float | None = round(swap.used / (1024 * 1024), 2)
    except (RuntimeError, OSError):
        swap_total_mb = None
        swap_used_mb = None

    try:
        physical_cores = psutil.cpu_count(logical=False)
    except (RuntimeError, OSError):
        physical_cores = None

    resolved_pressure_dir = (
        Path(pressure_dir) if pressure_dir is not None else DEFAULT_PRESSURE_DIR
    )
    allow_psi_read = is_linux or (pressure_dir is not None)
    psi_available, psi_schema = _inspect_psi_schema(
        resolved_pressure_dir, allow_read=allow_psi_read
    )

    return {
        "platform": {
            "system": detected_system,
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
        },
        "python_version": platform.python_version(),
        "linux_distro": (
            _read_linux_distro(Path(os_release_path)) if is_linux else None
        ),
        "cpu_logical_cores": os.cpu_count(),
        "cpu_physical_cores": physical_cores,
        "cpu_governor": (
            _read_cpu_governor(Path(governor_path)) if is_linux else None
        ),
        "total_ram_mb": total_ram_mb,
        "available_ram_mb": available_ram_mb,
        "swap_total_mb": swap_total_mb,
        "swap_used_mb": swap_used_mb,
        "psi_available": psi_available,
        "psi_schema": psi_schema,
    }


def main() -> None:
    """Print collected system metadata as formatted JSON."""
    print(json.dumps(collect_system_info(), indent=2))


if __name__ == "__main__":
    main()
