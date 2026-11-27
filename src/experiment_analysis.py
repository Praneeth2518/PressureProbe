"""Multi-run experimental evaluation, time alignment, and PSI reliability analysis."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.psi_analysis import load_psi_csv

PRIMARY_RESOURCE_MAP = {
    "cpu": "cpu",
    "memory": "memory",
    "io": "io",
    "baseline": "cpu",
}

RELIABILITY_CATEGORIES = (
    "consistent_degradation",
    "pressure_without_impact",
    "unexplained_degradation",
    "no_degradation",
)

AUTOCORRELATION_CAVEAT = (
    "Rolling PSI metrics (avg10/avg60/avg300) are exponentially weighted moving "
    "averages with inherent temporal autocorrelation; observed correlation with "
    "application latency indicates statistical association under the controlled "
    "experiment rather than proof of direct causation."
)


def load_latency_csv(file_path: Path | str) -> pd.DataFrame:
    """Load and validate a latency probe CSV file."""
    resolved = Path(file_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Latency data file not found: {resolved}")

    df = pd.read_csv(resolved)
    if df.empty:
        raise ValueError("Latency data file contains no samples.")

    if "latency_ms" not in df.columns or "timestamp_utc" not in df.columns:
        raise ValueError("Latency CSV missing required timestamp_utc or latency_ms column.")

    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True, errors="raise")
    df["latency_ms"] = pd.to_numeric(df["latency_ms"], errors="raise")
    if (df["latency_ms"] < 0).any() or not np.isfinite(df["latency_ms"]).all():
        raise ValueError("Latency values must be finite and non-negative.")

    for col in ("start_monotonic_ns", "end_monotonic_ns"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="raise")

    return df


def _resolve_phase(
    timestamp_ns: float | None,
    condition: str,
    metadata: dict[str, Any] | None,
) -> str:
    if condition == "baseline":
        return "baseline"
    if not metadata:
        return "active"

    config = metadata.get("config", {})
    if not config.get("phased", False):
        return "active"

    windows = metadata.get("phase_windows", {})
    active_start = windows.get("active_start_ns")
    post_start = windows.get("post_start_ns")
    if timestamp_ns is None or active_start is None or post_start is None:
        return "active"

    if timestamp_ns < active_start:
        return "pre"
    if timestamp_ns < post_start:
        return "active"
    return "post"


def align_psi_and_latency(
    psi_df: pd.DataFrame,
    latency_df: pd.DataFrame,
    metadata: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Align latency operations into PSI sampling intervals using monotonic_ns."""
    aligned = psi_df.copy().reset_index(drop=True)
    condition = str((metadata or {}).get("condition", "baseline"))

    use_monotonic = (
        "monotonic_ns" in aligned.columns
        and ("end_monotonic_ns" in latency_df.columns or "start_monotonic_ns" in latency_df.columns)
    )

    if use_monotonic:
        psi_times = aligned["monotonic_ns"].to_numpy(dtype=np.int64)
        op_col = (
            "end_monotonic_ns"
            if "end_monotonic_ns" in latency_df.columns
            else "start_monotonic_ns"
        )
        op_times = latency_df[op_col].to_numpy(dtype=np.int64)
    else:
        psi_times = aligned["timestamp_utc"].astype("int64").to_numpy()
        op_times = latency_df["timestamp_utc"].astype("int64").to_numpy()

    latencies = latency_df["latency_ms"].to_numpy(dtype=float)
    indices = np.searchsorted(psi_times, op_times, side="left")

    # Clamp tail operations occurring slightly after final PSI sample into last bucket
    # if within 1.5x median sample step.
    if len(psi_times) > 1:
        step = float(np.median(np.diff(psi_times)))
        tail_limit = psi_times[-1] + 1.5 * step
    else:
        tail_limit = float("inf")

    buckets: list[list[float]] = [[] for _ in range(len(aligned))]
    for idx, op_t, lat in zip(indices, op_times, latencies):
        if idx < len(aligned):
            buckets[int(idx)].append(float(lat))
        elif op_t <= tail_limit:
            buckets[-1].append(float(lat))

    op_counts: list[int] = []
    mean_vals: list[float] = []
    median_vals: list[float] = []
    p95_vals: list[float] = []
    max_vals: list[float] = []
    phases: list[str] = []

    for row_idx, bucket in enumerate(buckets):
        op_counts.append(len(bucket))
        if bucket:
            arr = np.asarray(bucket, dtype=float)
            mean_vals.append(float(np.mean(arr)))
            median_vals.append(float(np.median(arr)))
            p95_idx = math.ceil(0.95 * len(arr)) - 1
            p95_vals.append(float(np.sort(arr)[max(0, p95_idx)]))
            max_vals.append(float(np.max(arr)))
        else:
            mean_vals.append(np.nan)
            median_vals.append(np.nan)
            p95_vals.append(np.nan)
            max_vals.append(np.nan)

        ts_ns = float(aligned["monotonic_ns"].iloc[row_idx]) if "monotonic_ns" in aligned.columns else None
        phases.append(_resolve_phase(ts_ns, condition, metadata))

    aligned["op_count"] = op_counts
    aligned["latency_mean_ms"] = mean_vals
    aligned["latency_median_ms"] = median_vals
    aligned["latency_p95_ms"] = p95_vals
    aligned["latency_max_ms"] = max_vals
    aligned["phase"] = phases
    return aligned


def safe_correlation(
    x_values: pd.Series | np.ndarray,
    y_values: pd.Series | np.ndarray,
) -> dict[str, Any]:
    """Compute Pearson r and Spearman rho safely without constant-input warnings."""
    x_arr = np.asarray(x_values, dtype=float)
    y_arr = np.asarray(y_values, dtype=float)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_clean = x_arr[mask]
    y_clean = y_arr[mask]

    n = int(len(x_clean))
    if n < 3:
        return {
            "n": n,
            "pearson_r": None,
            "pearson_p": None,
            "spearman_rho": None,
            "spearman_p": None,
            "status": "insufficient_samples",
        }

    if np.std(x_clean) == 0.0 or np.std(y_clean) == 0.0:
        return {
            "n": n,
            "pearson_r": None,
            "pearson_p": None,
            "spearman_rho": None,
            "spearman_p": None,
            "status": "constant_series",
        }

    pearson_res = stats.pearsonr(x_clean, y_clean)
    spearman_res = stats.spearmanr(x_clean, y_clean)
    return {
        "n": n,
        "pearson_r": round(float(pearson_res.statistic), 6),
        "pearson_p": round(float(pearson_res.pvalue), 6),
        "spearman_rho": round(float(spearman_res.statistic), 6),
        "spearman_p": round(float(spearman_res.pvalue), 6),
        "status": "ok",
    }


def classify_observation(
    latency_median_pct_increase: float | None,
    latency_p95_pct_increase: float | None,
    delta_interval_psi: float | None,
    delta_avg10_psi: float | None,
    latency_pct_threshold: float = 15.0,
    interval_psi_delta_threshold: float = 0.5,
    avg10_psi_delta_threshold: float = 0.1,
) -> str:
    """Classify contention run into one of four PSI reliability categories."""
    med_hit = (
        latency_median_pct_increase is not None
        and latency_median_pct_increase >= latency_pct_threshold
    )
    p95_hit = (
        latency_p95_pct_increase is not None
        and latency_p95_pct_increase >= latency_pct_threshold
    )
    latency_degraded = med_hit or p95_hit

    interval_hit = (
        delta_interval_psi is not None
        and delta_interval_psi >= interval_psi_delta_threshold
    )
    avg10_hit = (
        delta_avg10_psi is not None
        and delta_avg10_psi >= avg10_psi_delta_threshold
    )
    psi_increased = interval_hit or avg10_hit

    if psi_increased and latency_degraded:
        return "consistent_degradation"
    if psi_increased and not latency_degraded:
        return "pressure_without_impact"
    if not psi_increased and latency_degraded:
        return "unexplained_degradation"
    return "no_degradation"


def _discover_run_dirs(input_dir: Path) -> list[Path]:
    run_dirs: list[Path] = []
    for candidate in sorted(input_dir.iterdir()):
        if not candidate.is_dir():
            continue
        if (candidate / "psi.csv").is_file() and (candidate / "latency.csv").is_file():
            run_dirs.append(candidate)
    return run_dirs


def _latency_summary_from_series(values: pd.Series) -> dict[str, float]:
    clean = values.dropna().to_numpy(dtype=float)
    if len(clean) == 0:
        return {
            "mean_ms": np.nan,
            "median_ms": np.nan,
            "p95_ms": np.nan,
            "p99_ms": np.nan,
        }
    ordered = np.sort(clean)
    p95_idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    p99_idx = max(0, math.ceil(0.99 * len(ordered)) - 1)
    return {
        "mean_ms": float(np.mean(ordered)),
        "median_ms": float(np.median(ordered)),
        "p95_ms": float(ordered[p95_idx]),
        "p99_ms": float(ordered[p99_idx]),
    }


def _psi_col_stats(series: pd.Series) -> dict[str, float]:
    valid = pd.to_numeric(series, errors="coerce").dropna()
    if valid.empty:
        return {
            "mean": np.nan,
            "max": np.nan,
            "p95": np.nan,
            "nonzero_pct": np.nan,
        }
    return {
        "mean": float(valid.mean()),
        "max": float(valid.max()),
        "p95": float(np.percentile(valid, 95)),
        "nonzero_pct": float((valid != 0).sum() / len(valid) * 100.0),
    }


def _pct_increase(cont_val: float, base_val: float) -> float | None:
    if not (math.isfinite(cont_val) and math.isfinite(base_val)) or base_val <= 0:
        return None
    return ((cont_val - base_val) / base_val) * 100.0


def _consistency_stats(values: list[float]) -> dict[str, float | int | None]:
    clean = [v for v in values if v is not None and math.isfinite(v)]
    if not clean:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None, "cv": None}
    arr = np.asarray(clean, dtype=float)
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    cv = (std_v / mean_v) if mean_v > 0 else None
    return {
        "n": len(clean),
        "mean": round(mean_v, 6),
        "std": round(std_v, 6),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
        "cv": round(float(cv), 6) if cv is not None else None,
    }


def analyze_experiment_suite(
    input_dir: Path | str,
    output_dir: Path | str,
    latency_pct_threshold: float = 15.0,
    interval_psi_delta_threshold: float = 0.5,
    avg10_psi_delta_threshold: float = 0.1,
) -> dict[str, Any]:
    """Run full alignment, comparison, correlation, and reliability evaluation."""
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    run_dirs = _discover_run_dirs(in_path)
    if not run_dirs:
        raise FileNotFoundError(
            f"No valid experiment runs (psi.csv + latency.csv) found under {in_path}"
        )

    per_run_records: list[dict[str, Any]] = []
    aligned_by_run: dict[str, pd.DataFrame] = {}

    for run_dir in run_dirs:
        meta_path = run_dir / "metadata.json"
        metadata: dict[str, Any] = (
            json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path.is_file()
            else {"condition": run_dir.name.split("_")[0], "repetition": 1}
        )
        condition = str(metadata.get("condition", "baseline"))
        repetition = int(metadata.get("repetition", 1))
        run_id = str(metadata.get("run_id", run_dir.name))

        psi_df = load_psi_csv(run_dir / "psi.csv")
        latency_df = load_latency_csv(run_dir / "latency.csv")
        aligned = align_psi_and_latency(psi_df, latency_df, metadata=metadata)
        aligned.to_csv(run_dir / "aligned_timeseries.csv", index=False)
        aligned_by_run[run_id] = aligned

        # Evaluate contention runs on their active window when phased; else all rows.
        active_aligned = aligned[aligned["phase"] == "active"]
        eval_aligned = (
            active_aligned
            if condition != "baseline" and not active_aligned.empty
            else aligned
        )

        # Match raw latency operations to the active window when phased.
        if (
            condition != "baseline"
            and metadata.get("config", {}).get("phased", False)
            and "start_monotonic_ns" in latency_df.columns
        ):
            windows = metadata.get("phase_windows", {})
            a_start = windows.get("active_start_ns")
            p_start = windows.get("post_start_ns")
            if a_start is not None and p_start is not None:
                op_col = (
                    "end_monotonic_ns"
                    if "end_monotonic_ns" in latency_df.columns
                    else "start_monotonic_ns"
                )
                active_lat = latency_df[
                    (latency_df[op_col] >= a_start) & (latency_df[op_col] < p_start)
                ]["latency_ms"]
                lat_stats = (
                    _latency_summary_from_series(active_lat)
                    if not active_lat.empty
                    else _latency_summary_from_series(latency_df["latency_ms"])
                )
            else:
                lat_stats = _latency_summary_from_series(latency_df["latency_ms"])
        else:
            lat_stats = _latency_summary_from_series(latency_df["latency_ms"])

        primary_res = PRIMARY_RESOURCE_MAP.get(condition, "cpu")
        record: dict[str, Any] = {
            "run_id": run_id,
            "condition": condition,
            "repetition": repetition,
            "primary_resource": primary_res,
            "psi_samples_total": len(aligned),
            "psi_samples_eval": len(eval_aligned),
            "latency_ops_total": len(latency_df),
            "latency_mean_ms": lat_stats["mean_ms"],
            "latency_median_ms": lat_stats["median_ms"],
            "latency_p95_ms": lat_stats["p95_ms"],
            "latency_p99_ms": lat_stats["p99_ms"],
        }

        for res in ("cpu", "memory", "io"):
            for metric_suffix in ("some_interval_pct", "some_avg10"):
                col = f"{res}_{metric_suffix}"
                col_stats = (
                    _psi_col_stats(eval_aligned[col])
                    if col in eval_aligned.columns
                    else {"mean": np.nan, "max": np.nan, "p95": np.nan, "nonzero_pct": np.nan}
                )
                record[f"{col}_mean"] = col_stats["mean"]
                record[f"{col}_max"] = col_stats["max"]
                record[f"{col}_p95"] = col_stats["p95"]
                record[f"{col}_nonzero_pct"] = col_stats["nonzero_pct"]

        # Convenience aliases for primary resource
        record["primary_interval_pct_mean"] = record[f"{primary_res}_some_interval_pct_mean"]
        record["primary_interval_pct_max"] = record[f"{primary_res}_some_interval_pct_max"]
        record["primary_interval_pct_p95"] = record[f"{primary_res}_some_interval_pct_p95"]
        record["primary_interval_pct_nonzero_pct"] = record[
            f"{primary_res}_some_interval_pct_nonzero_pct"
        ]
        record["primary_avg10_mean"] = record[f"{primary_res}_some_avg10_mean"]
        record["primary_avg10_max"] = record[f"{primary_res}_some_avg10_max"]
        record["primary_avg10_p95"] = record[f"{primary_res}_some_avg10_p95"]
        record["primary_avg10_nonzero_pct"] = record[f"{primary_res}_some_avg10_nonzero_pct"]

        per_run_records.append(record)

    per_run_df = pd.DataFrame(per_run_records)
    baseline_df = per_run_df[per_run_df["condition"] == "baseline"]

    base_lat_median = (
        float(baseline_df["latency_median_ms"].mean())
        if not baseline_df.empty
        else np.nan
    )
    base_lat_p95 = (
        float(baseline_df["latency_p95_ms"].mean())
        if not baseline_df.empty
        else np.nan
    )
    base_lat_mean = (
        float(baseline_df["latency_mean_ms"].mean())
        if not baseline_df.empty
        else np.nan
    )

    classifications: list[str] = []
    med_increases: list[float | None] = []
    p95_increases: list[float | None] = []
    delta_intervals: list[float | None] = []
    delta_avg10s: list[float | None] = []

    for _, row in per_run_df.iterrows():
        cond = row["condition"]
        res = row["primary_resource"]
        if cond == "baseline" or baseline_df.empty:
            classifications.append("baseline")
            med_increases.append(0.0 if cond == "baseline" else None)
            p95_increases.append(0.0 if cond == "baseline" else None)
            delta_intervals.append(0.0 if cond == "baseline" else None)
            delta_avg10s.append(0.0 if cond == "baseline" else None)
            continue

        med_inc = _pct_increase(float(row["latency_median_ms"]), base_lat_median)
        p95_inc = _pct_increase(float(row["latency_p95_ms"]), base_lat_p95)

        base_int_val = float(baseline_df[f"{res}_some_interval_pct_mean"].mean())
        base_avg_val = float(baseline_df[f"{res}_some_avg10_mean"].mean())

        d_int = (
            float(row["primary_interval_pct_mean"]) - base_int_val
            if math.isfinite(row["primary_interval_pct_mean"]) and math.isfinite(base_int_val)
            else None
        )
        d_avg = (
            float(row["primary_avg10_mean"]) - base_avg_val
            if math.isfinite(row["primary_avg10_mean"]) and math.isfinite(base_avg_val)
            else None
        )

        label = classify_observation(
            latency_median_pct_increase=med_inc,
            latency_p95_pct_increase=p95_inc,
            delta_interval_psi=d_int,
            delta_avg10_psi=d_avg,
            latency_pct_threshold=latency_pct_threshold,
            interval_psi_delta_threshold=interval_psi_delta_threshold,
            avg10_psi_delta_threshold=avg10_psi_delta_threshold,
        )
        classifications.append(label)
        med_increases.append(round(med_inc, 4) if med_inc is not None else None)
        p95_increases.append(round(p95_inc, 4) if p95_inc is not None else None)
        delta_intervals.append(round(d_int, 6) if d_int is not None else None)
        delta_avg10s.append(round(d_avg, 6) if d_avg is not None else None)

    per_run_df["latency_median_pct_increase"] = med_increases
    per_run_df["latency_p95_pct_increase"] = p95_increases
    per_run_df["delta_primary_interval_pct"] = delta_intervals
    per_run_df["delta_primary_avg10"] = delta_avg10s
    per_run_df["classification"] = classifications

    per_run_df.to_csv(out_path / "per_run_metrics.csv", index=False)

    # Condition-level summary, repeatability, spillover, and pooled correlations
    comparison_rows: list[dict[str, Any]] = []
    repeatability: dict[str, Any] = {}
    correlations: dict[str, Any] = {}
    spillover: dict[str, Any] = {}

    for condition, group in per_run_df.groupby("condition", sort=False):
        primary_res = PRIMARY_RESOURCE_MAP.get(condition, "cpu")
        lat_med_mean = float(group["latency_median_ms"].mean())
        lat_p95_mean = float(group["latency_p95_ms"].mean())
        lat_mean_mean = float(group["latency_mean_ms"].mean())
        lat_p99_mean = float(group["latency_p99_ms"].mean())

        int_mean = float(group["primary_interval_pct_mean"].mean())
        avg10_mean = float(group["primary_avg10_mean"].mean())

        base_int = (
            float(baseline_df[f"{primary_res}_some_interval_pct_mean"].mean())
            if not baseline_df.empty
            else np.nan
        )
        base_avg10 = (
            float(baseline_df[f"{primary_res}_some_avg10_mean"].mean())
            if not baseline_df.empty
            else np.nan
        )

        # Pool aligned intervals across repetitions for correlation
        pooled_frames = [
            aligned_by_run[rid]
            for rid in group["run_id"].tolist()
            if rid in aligned_by_run
        ]
        pooled_df = pd.concat(pooled_frames, ignore_index=True)

        int_col = f"{primary_res}_some_interval_pct"
        avg_col = f"{primary_res}_some_avg10"
        cond_corr = {
            "interval_pct_vs_latency_median": (
                safe_correlation(pooled_df[int_col], pooled_df["latency_median_ms"])
                if int_col in pooled_df.columns
                else {"status": "missing_column"}
            ),
            "interval_pct_vs_latency_p95": (
                safe_correlation(pooled_df[int_col], pooled_df["latency_p95_ms"])
                if int_col in pooled_df.columns
                else {"status": "missing_column"}
            ),
            "avg10_vs_latency_median": (
                safe_correlation(pooled_df[avg_col], pooled_df["latency_median_ms"])
                if avg_col in pooled_df.columns
                else {"status": "missing_column"}
            ),
            "avg10_vs_latency_p95": (
                safe_correlation(pooled_df[avg_col], pooled_df["latency_p95_ms"])
                if avg_col in pooled_df.columns
                else {"status": "missing_column"}
            ),
        }
        correlations[condition] = cond_corr

        repeatability[condition] = {
            "latency_median_ms": _consistency_stats(group["latency_median_ms"].tolist()),
            "latency_p95_ms": _consistency_stats(group["latency_p95_ms"].tolist()),
            "primary_interval_pct_mean": _consistency_stats(
                group["primary_interval_pct_mean"].tolist()
            ),
            "primary_avg10_mean": _consistency_stats(group["primary_avg10_mean"].tolist()),
        }

        spillover[condition] = {
            res: {
                "some_interval_pct_mean": round(
                    float(group[f"{res}_some_interval_pct_mean"].mean()), 6
                ),
                "some_interval_pct_max": round(
                    float(group[f"{res}_some_interval_pct_max"].max()), 6
                ),
                "some_avg10_mean": round(float(group[f"{res}_some_avg10_mean"].mean()), 6),
                "some_avg10_max": round(float(group[f"{res}_some_avg10_max"].max()), 6),
            }
            for res in ("cpu", "memory", "io")
        }

        comparison_rows.append(
            {
                "condition": condition,
                "runs": len(group),
                "primary_resource": primary_res,
                "latency_mean_ms": round(lat_mean_mean, 4),
                "latency_median_ms": round(lat_med_mean, 4),
                "latency_p95_ms": round(lat_p95_mean, 4),
                "latency_p99_ms": round(lat_p99_mean, 4),
                "latency_median_pct_vs_baseline": (
                    0.0
                    if condition == "baseline"
                    else (
                        round(_pct_increase(lat_med_mean, base_lat_median), 2)
                        if _pct_increase(lat_med_mean, base_lat_median) is not None
                        else None
                    )
                ),
                "latency_p95_pct_vs_baseline": (
                    0.0
                    if condition == "baseline"
                    else (
                        round(_pct_increase(lat_p95_mean, base_lat_p95), 2)
                        if _pct_increase(lat_p95_mean, base_lat_p95) is not None
                        else None
                    )
                ),
                "primary_interval_pct_mean": round(int_mean, 4) if math.isfinite(int_mean) else None,
                "primary_interval_pct_max": round(float(group["primary_interval_pct_max"].max()), 4),
                "primary_interval_pct_p95": round(float(group["primary_interval_pct_p95"].mean()), 4),
                "primary_interval_pct_nonzero_pct": round(
                    float(group["primary_interval_pct_nonzero_pct"].mean()), 2
                ),
                "delta_interval_pct_vs_baseline": (
                    0.0
                    if condition == "baseline"
                    else (
                        round(int_mean - base_int, 4)
                        if math.isfinite(int_mean) and math.isfinite(base_int)
                        else None
                    )
                ),
                "primary_avg10_mean": round(avg10_mean, 4) if math.isfinite(avg10_mean) else None,
                "primary_avg10_max": round(float(group["primary_avg10_max"].max()), 4),
                "delta_avg10_vs_baseline": (
                    0.0
                    if condition == "baseline"
                    else (
                        round(avg10_mean - base_avg10, 4)
                        if math.isfinite(avg10_mean) and math.isfinite(base_avg10)
                        else None
                    )
                ),
                "pearson_r_interval_vs_p95": cond_corr["interval_pct_vs_latency_p95"].get("pearson_r"),
                "spearman_rho_interval_vs_p95": cond_corr["interval_pct_vs_latency_p95"].get("spearman_rho"),
            }
        )

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(out_path / "comparison_summary.csv", index=False)

    contention_runs = per_run_df[per_run_df["condition"] != "baseline"]
    classification_counts = {
        cat: int((contention_runs["classification"] == cat).sum())
        for cat in RELIABILITY_CATEGORIES
    }

    report = {
        "input_dir": str(in_path),
        "output_dir": str(out_path),
        "total_runs": len(per_run_df),
        "thresholds": {
            "latency_pct_threshold": latency_pct_threshold,
            "interval_psi_delta_threshold": interval_psi_delta_threshold,
            "avg10_psi_delta_threshold": avg10_psi_delta_threshold,
        },
        "classification_counts": classification_counts,
        "comparison_summary": comparison_rows,
        "repeatability": repeatability,
        "spillover": spillover,
        "correlations": correlations,
        "analytical_caveats": [
            AUTOCORRELATION_CAVEAT,
            "On most Linux kernels /proc/pressure/cpu exposes only 'some' (not 'full'); absent cpu_full_* fields are preserved as empty rather than zero-filled.",
        ],
    }
    (out_path / "reliability_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    md_lines = _render_markdown_report(report, per_run_df, comparison_df)
    (out_path / "analysis_report.md").write_text(md_lines, encoding="utf-8")
    return report


def _df_to_markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-flavored Markdown table without tabulate."""
    headers = [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = [
            "" if pd.isna(val) else str(val)
            for val in row.tolist()
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _render_markdown_report(
    report: dict[str, Any],
    per_run_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
) -> str:
    lines = [
        "# PressureProbe Experimental Analysis Report",
        "",
        f"- **Input suite:** `{report['input_dir']}`",
        f"- **Total runs analyzed:** {report['total_runs']}",
        "",
        "## 1. Condition Comparison Summary",
        "",
        _df_to_markdown_table(comparison_df),
        "",
        "## 2. Per-Run Classification & Metrics",
        "",
        _df_to_markdown_table(
            per_run_df[
                [
                    "run_id",
                    "condition",
                    "repetition",
                    "latency_median_ms",
                    "latency_p95_ms",
                    "latency_median_pct_increase",
                    "latency_p95_pct_increase",
                    "primary_interval_pct_mean",
                    "delta_primary_interval_pct",
                    "primary_avg10_mean",
                    "delta_primary_avg10",
                    "classification",
                ]
            ]
        ),
        "",
        "## 3. Reliability Classification Breakdown",
        "",
    ]
    for cat, count in report["classification_counts"].items():
        lines.append(f"- `{cat}`: {count}")

    lines.extend(["", "## 4. Repeated-Run Consistency (CV across repetitions)", ""])
    for cond, metrics in report["repeatability"].items():
        med = metrics["latency_median_ms"]
        p95 = metrics["latency_p95_ms"]
        psi = metrics["primary_interval_pct_mean"]
        lines.append(
            f"- **{cond}** (n={med['n']}): "
            f"median latency mean={med['mean']} ms (std={med['std']}, cv={med['cv']}), "
            f"P95 mean={p95['mean']} ms (std={p95['std']}, cv={p95['cv']}), "
            f"PSI interval% mean={psi['mean']} (std={psi['std']}, cv={psi['cv']})"
        )

    lines.extend(["", "## 5. Analytical Caveats & Limitations", ""])
    for caveat in report["analytical_caveats"]:
        lines.append(f"- {caveat}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyze PressureProbe experimental runs and PSI reliability."
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Suite directory containing run subfolders (e.g. data/experiments/cpu_experiment).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for reports and CSV summaries (e.g. outputs/cpu_experiment).",
    )
    parser.add_argument(
        "--latency-pct-threshold",
        type=float,
        default=15.0,
        help="Latency % increase threshold for degradation classification (default: 15.0).",
    )
    parser.add_argument(
        "--interval-psi-threshold",
        type=float,
        default=0.5,
        help="Delta interval_pct threshold for PSI increase (default: 0.5).",
    )
    parser.add_argument(
        "--avg10-psi-threshold",
        type=float,
        default=0.1,
        help="Delta avg10 threshold for PSI increase (default: 0.1).",
    )
    args = parser.parse_args()

    analyze_experiment_suite(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        latency_pct_threshold=args.latency_pct_threshold,
        interval_psi_delta_threshold=args.interval_psi_threshold,
        avg10_psi_delta_threshold=args.avg10_psi_threshold,
    )
    print(f"Analysis artifacts written to: {Path(args.output_dir).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
