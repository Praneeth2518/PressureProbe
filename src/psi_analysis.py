"""Schema-tolerant validation and descriptive statistics for Linux PSI CSV data."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PSI_RESOURCES = ("cpu", "memory", "io")
PSI_CATEGORIES = ("some", "full")

PSI_AVERAGE_METRICS = [
    f"{res}_{cat}_{win}"
    for res in PSI_RESOURCES
    for cat in PSI_CATEGORIES
    for win in ("avg10", "avg60", "avg300")
]

PSI_TOTAL_METRICS = [
    f"{res}_{cat}_total"
    for res in PSI_RESOURCES
    for cat in PSI_CATEGORIES
]

PSI_INTERVAL_METRICS = [
    f"{res}_{cat}_interval_pct"
    for res in PSI_RESOURCES
    for cat in PSI_CATEGORIES
]

# cpu_full_* may legitimately be unexposed on Linux kernels and left empty.
OPTIONAL_CPU_FULL_PREFIX = "cpu_full_"

REQUIRED_CORE_AVERAGE_METRICS = [
    col for col in PSI_AVERAGE_METRICS if not col.startswith(OPTIONAL_CPU_FULL_PREFIX)
]


def load_psi_csv(file_path: Path | str) -> pd.DataFrame:
    """Load and validate a PSI CSV file, tolerating absent cpu_full_* fields."""
    resolved = Path(file_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"PSI data file not found: {resolved}")

    df = pd.read_csv(resolved)
    if df.empty:
        raise ValueError("PSI data file contains no samples.")

    required_columns = ["timestamp_utc", *REQUIRED_CORE_AVERAGE_METRICS]
    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    df["timestamp_utc"] = pd.to_datetime(
        df["timestamp_utc"],
        utc=True,
        errors="raise",
    )
    if df["timestamp_utc"].isna().any():
        raise ValueError("Timestamps contain missing values.")
    if not df["timestamp_utc"].is_monotonic_increasing:
        raise ValueError("Timestamps must be in chronological order.")

    if "monotonic_ns" in df.columns:
        df["monotonic_ns"] = pd.to_numeric(df["monotonic_ns"], errors="raise")
        if df["monotonic_ns"].isna().any() or not np.isfinite(df["monotonic_ns"]).all():
            raise ValueError("Column 'monotonic_ns' contains invalid values.")
        if (df["monotonic_ns"] < 0).any():
            raise ValueError("Column 'monotonic_ns' contains negative values.")
        if not df["monotonic_ns"].is_monotonic_increasing:
            raise ValueError("Column 'monotonic_ns' must be monotonically increasing.")

    for column in PSI_AVERAGE_METRICS:
        if column not in df.columns:
            if column.startswith(OPTIONAL_CPU_FULL_PREFIX):
                df[column] = np.nan
                continue
            raise ValueError(f"Missing required column: {column}")

        df[column] = pd.to_numeric(df[column], errors="raise")
        is_optional_unexposed = (
            column.startswith(OPTIONAL_CPU_FULL_PREFIX) and df[column].isna().all()
        )
        if is_optional_unexposed:
            continue

        if df[column].isna().any():
            raise ValueError(f"Metric '{column}' contains missing values.")
        if not np.isfinite(df[column]).all():
            raise ValueError(f"Metric '{column}' contains non-finite values.")
        if (df[column] < 0).any() or (df[column] > 100).any():
            raise ValueError(
                f"Metric '{column}' must stay within [0, 100] percent."
            )

    for column in PSI_TOTAL_METRICS:
        if column not in df.columns:
            continue
        df[column] = pd.to_numeric(df[column], errors="raise")
        if column.startswith(OPTIONAL_CPU_FULL_PREFIX) and df[column].isna().all():
            continue
        if df[column].isna().any() or not np.isfinite(df[column]).all():
            raise ValueError(f"Counter '{column}' contains invalid values.")
        if (df[column] < 0).any():
            raise ValueError(f"Counter '{column}' contains negative values.")

    for column in PSI_INTERVAL_METRICS:
        if column not in df.columns:
            continue
        df[column] = pd.to_numeric(df[column], errors="raise")
        non_null = df[column].dropna()
        if non_null.empty:
            continue
        if not np.isfinite(non_null).all():
            raise ValueError(f"Interval metric '{column}' contains non-finite values.")
        if (non_null < 0).any():
            raise ValueError(f"Interval metric '{column}' contains negative values.")

    return df


def summarize_psi_data(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate descriptive statistics for rolling averages and interval_pct."""
    candidate_metrics = [
        col
        for col in [*PSI_AVERAGE_METRICS, *PSI_INTERVAL_METRICS]
        if col in df.columns
    ]
    total_samples = len(df)
    rows: list[dict[str, Any]] = []

    for metric in candidate_metrics:
        series = pd.to_numeric(df[metric], errors="coerce")
        valid = series.dropna()
        if valid.empty:
            rows.append(
                {
                    "metric": metric,
                    "count": 0,
                    "min": np.nan,
                    "mean": np.nan,
                    "median": np.nan,
                    "p95": np.nan,
                    "max": np.nan,
                    "nonzero_samples": 0,
                    "nonzero_count": 0,
                    "total_samples": total_samples,
                    "nonzero_percentage": 0.0,
                    "nonzero_pct": 0.0,
                    "not_exposed": True,
                }
            )
            continue

        nonzero_count = int((valid != 0).sum())
        nonzero_pct = (nonzero_count / len(valid)) * 100.0
        rows.append(
            {
                "metric": metric,
                "count": int(len(valid)),
                "min": float(valid.min()),
                "mean": float(valid.mean()),
                "median": float(valid.median()),
                "p95": float(np.percentile(valid, 95)),
                "max": float(valid.max()),
                "nonzero_samples": nonzero_count,
                "nonzero_count": nonzero_count,
                "total_samples": total_samples,
                "nonzero_percentage": float(nonzero_pct),
                "nonzero_pct": float(nonzero_pct),
                "not_exposed": False,
            }
        )

    summary = pd.DataFrame(rows).set_index("metric")
    numeric_cols = ["min", "mean", "median", "p95", "max", "nonzero_percentage", "nonzero_pct"]
    summary[numeric_cols] = summary[numeric_cols].round(6)
    return summary


def analyze_psi_file(file_path: Path | str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load a PSI dataset and return its validated DataFrame and summary."""
    df = load_psi_csv(file_path)
    summary = summarize_psi_data(df)
    return df, summary


if __name__ == "__main__":
    datasets = {
        "BASELINE": "data/raw/psi_baseline.csv",
        "CPU CONTENTION": "data/raw/psi_cpu_contention.csv",
    }

    for name, file_path in datasets.items():
        df, summary = analyze_psi_file(file_path)
        duration = (
            df["timestamp_utc"].iloc[-1] - df["timestamp_utc"].iloc[0]
        ).total_seconds()

        print(f"\n{'=' * 75}")
        print(name)
        print(f"Samples: {len(df)}")
        print(f"Duration: {duration:.2f} seconds")
        print("\nPSI summary:")
        print(summary.to_string())
