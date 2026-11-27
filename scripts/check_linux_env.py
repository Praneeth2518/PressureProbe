"""Pre-flight diagnostic check for running live PressureProbe experiments on Linux."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure repository root is importable when invoked as `python scripts/check_linux_env.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.system_info import collect_system_info


def run_preflight_check(
    pressure_dir: Path | str | None = None,
    system_name: str | None = None,
) -> int:
    """Print environment readiness report and return 0 if ready, 1 otherwise."""
    info = collect_system_info(
        pressure_dir=pressure_dir,
        system_name=system_name,
    )
    plat = info["platform"]
    is_linux = plat["system"] == "Linux"

    print("=== PressureProbe Linux Environment Pre-Flight Check ===")
    print(
        f"OS / Kernel   : {plat['system']} {plat['release']} "
        f"({plat['machine']})"
    )
    print(f"Kernel Version: {plat['version']}")
    print(f"Distro        : {info['linux_distro'] or 'N/A'}")
    print(f"Python        : {info['python_version']}")
    print(
        f"CPU Cores     : {info['cpu_logical_cores']} logical / "
        f"{info['cpu_physical_cores']} physical"
    )
    print(f"CPU Governor  : {info['cpu_governor'] or 'Unavailable'}")
    avail_ram = (
        f"{info['available_ram_mb']:.2f} MB"
        if info["available_ram_mb"] is not None
        else "Unavailable"
    )
    total_ram = (
        f"{info['total_ram_mb']:.2f} MB"
        if info["total_ram_mb"] is not None
        else "Unavailable"
    )
    used_swap = (
        f"{info['swap_used_mb']:.2f} MB"
        if info["swap_used_mb"] is not None
        else "Unavailable"
    )
    total_swap = (
        f"{info['swap_total_mb']:.2f} MB"
        if info["swap_total_mb"] is not None
        else "Unavailable"
    )
    print(f"RAM           : {avail_ram} available / {total_ram} total")
    print(f"Swap          : {used_swap} used / {total_swap} total")

    if info["swap_total_mb"] == 0:
        print(
            "[WARNING] Swap is 0 MB. Under heavy memory contention, Linux may "
            "trigger the OOM killer instead of sustaining memory reclaim PSI."
        )

    print("\n--- PSI Interfaces (/proc/pressure/*) ---")
    for resource, entry in info["psi_schema"].items():
        status = "READY" if entry["available"] else "UNAVAILABLE"
        categories = ", ".join(entry["categories"]) if entry["categories"] else "none"
        print(f"[{status}] {entry['path']} (categories: {categories})")
        if entry.get("error"):
            print(f"  Error: {entry['error']}")
        for line in entry["raw_lines"]:
            print(f"  > {line}")

    cpu_cats = info["psi_schema"]["cpu"]["categories"]
    if info["psi_schema"]["cpu"]["available"]:
        if "full" in cpu_cats:
            print("\nNote: cpu 'full' line IS exposed by this kernel.")
        else:
            print(
                "\nNote: cpu 'full' line is ABSENT (standard behavior on most "
                "Linux kernels; cpu_full_* cells will remain empty)."
            )

    ready = is_linux and info["psi_available"]
    print("\n--- Readiness Verdict ---")
    if ready:
        print("READY: Native Linux with readable /proc/pressure/{cpu,memory,io}.")
        return 0

    if not is_linux:
        print(
            f"NOT READY: Current OS is '{plat['system']}'. "
            "Live PSI collection requires native Linux."
        )
    else:
        print(
            "NOT READY: One or more /proc/pressure/{cpu,memory,io} files are "
            "missing or unreadable. Check kernel PSI support (CONFIG_PSI=y) "
            "and boot parameters (psi=1 if disabled by default)."
        )
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify Linux PSI readiness for PressureProbe experiments."
    )
    parser.add_argument(
        "--pressure-dir",
        default=None,
        help="Optional override directory for testing instead of /proc/pressure.",
    )
    args = parser.parse_args()
    return run_preflight_check(pressure_dir=args.pressure_dir)


if __name__ == "__main__":
    sys.exit(main())
