# PressureProbe

**PressureProbe** is a controlled Linux performance-monitoring and experimental evaluation framework that measures how reliably **Linux Pressure Stall Information (PSI)** (`/proc/pressure/cpu`, `/proc/pressure/memory`, `/proc/pressure/io`) explains application latency degradation under **CPU**, **Memory**, and **I/O** contention.

---

## Architecture

```text
+-------------------------------------------------------------------+
|                   src/experiment_controller.py                    |
|   Reads configs/*.json, manages phases (pre -> active -> post),   |
|   captures system_info + monotonic timestamps, guarantees cleanup |
+---------+----------------------+-----------------------+----------+
          |                      |                       |
          v                      v                       v
+-------------------+  +--------------------+  +--------------------+
| src/psi_collector |  | src/latency_probe  |  | experiments/       |
| Reads /proc/      |  | Resource-matched   |  |  cpu_worker.py     |
| pressure/*        |  | cpu / memory / io  |  |  memory_worker.py  |
| avg* + total      |  | probe workloads    |  |  io_worker.py      |
| interval_pct      |  |                    |  |                    |
+---------+---------+  +---------+----------+  +--------------------+
          |                      |
          +----------+-----------+
                     v
       data/experiments/<suite_id>/<run_id>/
       (psi.csv, latency.csv, metadata.json, run_summary.json)
                     |
                     v
+-------------------------------------------------------------------+
|      src/experiment_analysis.py   &   src/visualization.py        |
|  Monotonic alignment, Baseline vs Contention comparison,          |
|  Pearson/Spearman correlations, 4-class reliability classifier,   |
|  300 DPI diagnostic PNGs & Markdown/JSON reports -> outputs/      |
+-------------------------------------------------------------------+
```

---

## Installation

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

---

## Windows Development vs. Linux Execution

- **Cross-platform unit tests:** All automated unit tests (`python -m unittest discover -s tests -v`) run cleanly on both **Windows** and **Linux** using mocked `/proc/pressure/*` fixtures, temporary directories, and Matplotlib's non-interactive `Agg` backend.
- **Live PSI experiments require native Linux:** Live collection from `/proc/pressure/{cpu,memory,io}` enforces a Linux platform guard and will exit with an explicit error on Windows. Run live experiment suites on a native Linux host or Ubuntu Linux VM.

---

## Linux Pre-Flight & Experiment Execution Guide

### 1. Verify Linux PSI Readiness
```bash
python scripts/check_linux_env.py
```
Confirms kernel PSI interfaces (`/proc/pressure/cpu`, `memory`, `io`), read permissions, `cpu full` presence/absence, CPU governor, RAM, and Swap status (warning if Swap is `0 MB`).

### 2. Run the Rapid Smoke Test (~30s)
```bash
python -m src.experiment_controller --config configs/smoke_test.json
```

### 3. Run Individual or Full Contention Suites
```bash
# CPU contention (3x baseline + 3x CPU)
python -m src.experiment_controller --config configs/cpu_experiment.json

# Memory contention (3x baseline + 3x Memory)
python -m src.experiment_controller --config configs/memory_experiment.json

# I/O contention (3x baseline + 3x I/O)
python -m src.experiment_controller --config configs/io_experiment.json

# Combined suite (Baseline + CPU + Memory + I/O)
python -m src.experiment_controller --config configs/full_suite.json
```

### 4. Run Statistical Analysis & Generate Diagnostic Charts
```bash
python -m src.experiment_analysis --input-dir data/experiments/cpu_experiment --output-dir outputs/cpu_experiment
python -m src.visualization --input-dir data/experiments/cpu_experiment --output-dir outputs/cpu_experiment
```
(Replace `cpu_experiment` with `smoke_test`, `memory_experiment`, `io_experiment`, or `full_suite` as needed.)

---

## Safety Guardrails

- **Memory worker (`experiments/memory_worker.py`):** Checks total system RAM via `psutil` and aborts if `--target-mb` exceeds `--max-ram-fraction` (default `0.75`, configs use `0.70`) unless `--allow-unsafe` is explicitly passed. Tune `worker.target_mb` in `configs/memory_experiment.json` to match ~60–65% of your Linux VM's RAM, and ensure swap is configured if studying sustained reclaim without OOM kills.
- **I/O worker (`experiments/io_worker.py`):** Restricts all writes to an isolated `pressureprobe_io_*` directory inside `--temp-dir` (or system temp), verifies at least `3x` planned disk footprint is free before starting, uses `os.fsync()` / `O_SYNC`, and deletes all scratch files in `finally` on completion or signal interruption.
- **Process cleanup:** `src/experiment_controller.py` catches `SIGINT`/`SIGTERM` and terminates/kills any lingering child processes in `finally` so no orphan workers remain after errors or Ctrl+C.

---

## Automated Tests

```bash
python -m unittest discover -s tests -v
```
