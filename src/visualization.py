"""Publication-quality Matplotlib charts for PressureProbe evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.experiment_analysis import (
    PRIMARY_RESOURCE_MAP,
    align_psi_and_latency,
    analyze_experiment_suite,
    load_latency_csv,
    safe_correlation,
)
from src.psi_analysis import load_psi_csv

# Colorblind-safe Okabe-Ito palette
CONDITION_COLORS = {
    "baseline": "#0072B2",
    "cpu": "#D55E00",
    "memory": "#009E73",
    "io": "#CC79A7",
}

DPI = 300


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
        }
    )


def _load_runs(input_dir: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for candidate in sorted(input_dir.iterdir()):
        if not candidate.is_dir():
            continue
        psi_path = candidate / "psi.csv"
        lat_path = candidate / "latency.csv"
        if not (psi_path.is_file() and lat_path.is_file()):
            continue

        meta_path = candidate / "metadata.json"
        metadata = (
            json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path.is_file()
            else {"condition": candidate.name.split("_")[0], "repetition": 1}
        )
        aligned_path = candidate / "aligned_timeseries.csv"
        if aligned_path.is_file():
            aligned_df = pd.read_csv(aligned_path)
        else:
            psi_df = load_psi_csv(psi_path)
            lat_df = load_latency_csv(lat_path)
            aligned_df = align_psi_and_latency(psi_df, lat_df, metadata=metadata)

        runs.append(
            {
                "run_id": metadata.get("run_id", candidate.name),
                "condition": metadata.get("condition", "baseline"),
                "repetition": metadata.get("repetition", 1),
                "metadata": metadata,
                "aligned": aligned_df,
                "latency": load_latency_csv(lat_path),
            }
        )
    return runs


def _shade_active_window(ax: Any, aligned: pd.DataFrame) -> None:
    if "phase" not in aligned.columns or "elapsed_s" not in aligned.columns:
        return
    active = aligned[aligned["phase"] == "active"]
    if active.empty:
        return
    start_s = float(active["elapsed_s"].min())
    end_s = float(active["elapsed_s"].max())
    if end_s > start_s:
        ax.axvspan(
            start_s,
            end_s,
            color="#E69F00",
            alpha=0.14,
            label="Active contention window",
        )


def plot_timeseries_psi_vs_latency(run: dict[str, Any], out_path: Path) -> Path:
    """Plot dual-axis primary PSI (interval_pct + avg10) vs aligned latency."""
    _configure_style()
    aligned = run["aligned"]
    cond = run["condition"]
    res = PRIMARY_RESOURCE_MAP.get(cond, "cpu")
    x = aligned["elapsed_s"] if "elapsed_s" in aligned.columns else np.arange(len(aligned))

    fig, ax1 = plt.subplots(figsize=(10, 5.2))
    _shade_active_window(ax1, aligned)

    int_col = f"{res}_some_interval_pct"
    avg_col = f"{res}_some_avg10"
    if int_col in aligned.columns:
        ax1.plot(
            x,
            pd.to_numeric(aligned[int_col], errors="coerce"),
            color="#D55E00",
            linewidth=2.0,
            label=f"{res.upper()} some interval_pct (%)",
        )
    if avg_col in aligned.columns:
        ax1.plot(
            x,
            pd.to_numeric(aligned[avg_col], errors="coerce"),
            color="#E69F00",
            linestyle="--",
            linewidth=1.7,
            label=f"{res.upper()} some avg10 (%)",
        )
    ax1.set_xlabel("Elapsed Time (s)")
    ax1.set_ylabel("PSI Stall (%)", color="#D55E00")
    ax1.tick_params(axis="y", labelcolor="#D55E00")

    ax2 = ax1.twinx()
    ax2.grid(False)
    ax2.plot(
        x,
        aligned["latency_median_ms"],
        color="#0072B2",
        linewidth=1.8,
        marker="o",
        markersize=3,
        label="Latency Median (ms)",
    )
    ax2.plot(
        x,
        aligned["latency_p95_ms"],
        color="#009E73",
        linestyle=":",
        linewidth=1.8,
        label="Latency P95 (ms)",
    )
    ax2.set_ylabel("Application Latency (ms)", color="#0072B2")
    ax2.tick_params(axis="y", labelcolor="#0072B2")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True)
    ax1.set_title(f"Time-Aligned PSI vs Latency — {run['run_id']} ({cond})")

    fig.tight_layout()
    target = out_path / f"timeseries_psi_vs_latency_{run['run_id']}.png"
    fig.savefig(target, dpi=DPI)
    plt.close(fig)
    return target


def plot_all_resources_psi(run: dict[str, Any], out_path: Path) -> Path:
    """Plot 3-row stacked CPU, Memory, and I/O PSI time series."""
    _configure_style()
    aligned = run["aligned"]
    x = aligned["elapsed_s"] if "elapsed_s" in aligned.columns else np.arange(len(aligned))

    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
    resources = [("cpu", "CPU PSI (%)"), ("memory", "Memory PSI (%)"), ("io", "I/O PSI (%)")]

    for ax, (res, ylabel) in zip(axes, resources):
        _shade_active_window(ax, aligned)
        for cat, ls in (("some", "-"), ("full", "--")):
            int_col = f"{res}_{cat}_interval_pct"
            avg_col = f"{res}_{cat}_avg10"
            if int_col in aligned.columns:
                vals = pd.to_numeric(aligned[int_col], errors="coerce")
                if not vals.dropna().empty:
                    ax.plot(x, vals, linestyle=ls, linewidth=1.8, label=f"{cat} interval_pct")
            if avg_col in aligned.columns:
                vals = pd.to_numeric(aligned[avg_col], errors="coerce")
                if not vals.dropna().empty:
                    ax.plot(x, vals, linestyle=":", linewidth=1.4, label=f"{cat} avg10")
        ax.set_ylabel(ylabel)
        ax.legend(loc="upper right", ncol=2, frameon=True)

    axes[0].set_title(f"All-Resource PSI Spillover View — {run['run_id']} ({run['condition']})")
    axes[-1].set_xlabel("Elapsed Time (s)")
    fig.tight_layout()
    target = out_path / f"all_resources_psi_{run['run_id']}.png"
    fig.savefig(target, dpi=DPI)
    plt.close(fig)
    return target


def plot_latency_distribution_comparison(
    runs: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    """Side-by-side boxplot with annotated median and P95 latency per condition."""
    _configure_style()
    grouped: dict[str, list[np.ndarray]] = {}
    for run in runs:
        cond = run["condition"]
        grouped.setdefault(cond, []).append(run["latency"]["latency_ms"].to_numpy(dtype=float))

    conditions = list(grouped.keys())
    series_list = [np.concatenate(grouped[c]) for c in conditions]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bp = ax.boxplot(
        series_list,
        tick_labels=[c.upper() for c in conditions],
        patch_artist=True,
        showfliers=False,
    )

    for patch, cond in zip(bp["boxes"], conditions):
        patch.set_facecolor(CONDITION_COLORS.get(cond, "#56B4E9"))
        patch.set_alpha(0.6)

    for idx, (cond, vals) in enumerate(zip(conditions, series_list), start=1):
        med = float(np.median(vals))
        p95 = float(np.percentile(vals, 95))
        ax.scatter([idx], [p95], color="#000000", marker="^", zorder=5, label="P95" if idx == 1 else None)
        ax.annotate(
            f"Med: {med:.2f}\nP95: {p95:.2f}",
            xy=(idx, p95),
            xytext=(idx + 0.14, p95),
            fontsize=8,
            va="center",
        )

    ax.set_ylabel("Operation Latency (ms)")
    ax.set_title("Application Latency Distribution Across Experimental Conditions")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    target = out_path / "latency_distribution_comparison.png"
    fig.savefig(target, dpi=DPI)
    plt.close(fig)
    return target


def plot_psi_vs_latency_scatter(
    runs: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    """Scatter plot of aligned interval PSI vs interval P95 latency per condition."""
    _configure_style()
    fig, ax = plt.subplots(figsize=(9, 5.5))

    grouped: dict[str, list[pd.DataFrame]] = {}
    for run in runs:
        grouped.setdefault(run["condition"], []).append(run["aligned"])

    annotation_lines: list[str] = []
    for cond, frames in grouped.items():
        pooled = pd.concat(frames, ignore_index=True)
        res = PRIMARY_RESOURCE_MAP.get(cond, "cpu")
        col = f"{res}_some_interval_pct"
        if col not in pooled.columns:
            continue
        x = pd.to_numeric(pooled[col], errors="coerce")
        y = pd.to_numeric(pooled["latency_p95_ms"], errors="coerce")
        mask = x.notna() & y.notna()
        if not mask.any():
            continue

        ax.scatter(
            x[mask],
            y[mask],
            color=CONDITION_COLORS.get(cond, "#56B4E9"),
            alpha=0.7,
            edgecolors="white",
            linewidth=0.4,
            label=f"{cond.upper()} ({res}_some_interval_pct)",
        )
        corr = safe_correlation(x[mask], y[mask])
        if corr["status"] == "ok":
            annotation_lines.append(
                f"{cond.upper()}: r={corr['pearson_r']:.2f}, rho={corr['spearman_rho']:.2f}"
            )
        else:
            annotation_lines.append(f"{cond.upper()}: {corr['status']}")

    if annotation_lines:
        ax.text(
            0.02,
            0.97,
            "\n".join(annotation_lines),
            transform=ax.transAxes,
            va="top",
            fontsize=8.5,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
        )

    ax.set_xlabel("Aligned Primary Resource PSI Interval Stall (%)")
    ax.set_ylabel("Interval P95 Latency (ms)")
    ax.set_title("Aligned Interval PSI vs. P95 Latency Relationship")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    target = out_path / "psi_vs_latency_scatter.png"
    fig.savefig(target, dpi=DPI)
    plt.close(fig)
    return target


def plot_repeatability_across_runs(
    per_run_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Grouped bar chart comparing median/P95 latency and mean PSI across repetitions."""
    _configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.0))

    x = np.arange(len(per_run_df))
    width = 0.36
    labels = per_run_df["run_id"].tolist()

    ax1.bar(
        x - width / 2,
        per_run_df["latency_median_ms"],
        width,
        color="#0072B2",
        label="Median Latency (ms)",
    )
    ax1.bar(
        x + width / 2,
        per_run_df["latency_p95_ms"],
        width,
        color="#D55E00",
        label="P95 Latency (ms)",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=30, ha="right")
    ax1.set_ylabel("Latency (ms)")
    ax1.set_title("Latency Repeatability Across Runs")
    ax1.legend(frameon=True)

    colors = [CONDITION_COLORS.get(c, "#56B4E9") for c in per_run_df["condition"]]
    ax2.bar(
        x,
        per_run_df["primary_interval_pct_mean"].fillna(0.0),
        color=colors,
        alpha=0.85,
        label="Primary PSI interval_pct mean",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=30, ha="right")
    ax2.set_ylabel("Mean Primary PSI Interval (%)")
    ax2.set_title("PSI Repeatability Across Runs")

    fig.tight_layout()
    target = out_path / "repeatability_across_runs.png"
    fig.savefig(target, dpi=DPI)
    plt.close(fig)
    return target


def plot_condition_overview_dashboard(
    comparison_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Summary comparative dashboard across Baseline, CPU, Memory, and I/O."""
    _configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
    conditions = comparison_df["condition"].tolist()
    colors = [CONDITION_COLORS.get(c, "#56B4E9") for c in conditions]
    x = np.arange(len(conditions))

    axes[0].bar(x, comparison_df["latency_median_ms"], color=colors, alpha=0.85)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([c.upper() for c in conditions])
    axes[0].set_ylabel("Median Latency (ms)")
    axes[0].set_title("Median Latency by Condition")

    axes[1].bar(x, comparison_df["latency_p95_ms"], color=colors, alpha=0.85)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([c.upper() for c in conditions])
    axes[1].set_ylabel("P95 Latency (ms)")
    axes[1].set_title("P95 Tail Latency by Condition")

    psi_vals = comparison_df["primary_interval_pct_mean"].fillna(0.0)
    axes[2].bar(x, psi_vals, color=colors, alpha=0.85)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([c.upper() for c in conditions])
    axes[2].set_ylabel("Primary PSI Mean Interval (%)")
    axes[2].set_title("Primary Resource PSI by Condition")

    fig.suptitle("PressureProbe Condition Overview Dashboard", fontweight="bold")
    fig.tight_layout()
    target = out_path / "condition_overview_dashboard.png"
    fig.savefig(target, dpi=DPI)
    plt.close(fig)
    return target


def generate_all_charts(
    input_dir: Path | str,
    output_dir: Path | str,
) -> list[Path]:
    """Generate the complete set of PressureProbe diagnostic PNG charts."""
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    per_run_csv = out_path / "per_run_metrics.csv"
    comp_csv = out_path / "comparison_summary.csv"
    if not per_run_csv.is_file() or not comp_csv.is_file():
        analyze_experiment_suite(in_path, out_path)

    per_run_df = pd.read_csv(per_run_csv)
    comparison_df = pd.read_csv(comp_csv)
    runs = _load_runs(in_path)

    generated: list[Path] = []
    for run in runs:
        generated.append(plot_timeseries_psi_vs_latency(run, out_path))
        generated.append(plot_all_resources_psi(run, out_path))

    generated.append(plot_latency_distribution_comparison(runs, out_path))
    generated.append(plot_psi_vs_latency_scatter(runs, out_path))
    generated.append(plot_repeatability_across_runs(per_run_df, out_path))
    generated.append(plot_condition_overview_dashboard(comparison_df, out_path))
    return generated


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate PressureProbe diagnostic Matplotlib charts."
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Suite directory containing run subfolders.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for generated PNG charts.",
    )
    args = parser.parse_args()

    paths = generate_all_charts(args.input_dir, args.output_dir)
    print(f"Generated {len(paths)} chart(s) in {Path(args.output_dir).resolve()}:")
    for p in paths:
        print(f"  - {p.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

