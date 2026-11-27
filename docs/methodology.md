# PressureProbe Methodology & Experimental Design

## 1. Scientific Objective

PressureProbe evaluates how reliably Linux **Pressure Stall Information (PSI)** (`/proc/pressure/cpu`, `/proc/pressure/memory`, `/proc/pressure/io`) diagnoses application-level latency degradation under controlled **CPU**, **Memory**, and **I/O** resource contention. Rather than assuming PSI is always accurate, the framework systematically measures both true detections and failure modes (false positives, missed stalls, and cross-resource spillover).

## 2. PSI Measurement Semantics

### 2.1 Rolling Averages vs. Cumulative `total` Deltas
Linux exposes two representations inside `/proc/pressure/{cpu,memory,io}`:
- **Rolling averages (`avg10`, `avg60`, `avg300`)**: Kernel-computed exponentially weighted moving percentages updated approximately every 2 seconds. Because of smoothing lag, short bursts can be attenuated or shifted in time.
- **Cumulative `total` (microseconds)**: Monotonically increasing stall counter. Sampling `total` with `time.monotonic_ns()` yields exact per-interval stall percentages:
  $$\text{interval\_pct} = \frac{\text{total}_k - \text{total}_{k-1}}{(t_k - t_{k-1})_{\text{s}} \times 10^6} \times 100$$

PressureProbe records **both** representations so analysis compares immediate `interval_pct` responsiveness against smoothed `avg10`.

### 2.2 `some` vs. `full` and Kernel Schema Differences
- `some`: Percentage of wall time in which **at least one** runnable task was stalled waiting on the resource.
- `full`: Percentage of wall time in which **all** non-idle tasks were simultaneously stalled.
- On standard Linux kernels, `/proc/pressure/cpu` exposes **only** `some` (no `full` line). PressureProbe preserves absent `cpu_full_*` fields as empty (`""` / `NaN`) rather than fabricating `0.0`, avoiding conflation between "not exposed by kernel" and "measured zero."

## 3. Dual-Clock Synchronization & Phased Protocol

Wall-clock UTC strings (`timestamp_utc`) can drift due to NTP adjustments. Every PSI sample and latency probe operation records `time.monotonic_ns()` alongside `timestamp_utc`, enabling drift-free alignment of operations into PSI intervals `[t_{k-1}, t_k]`.

Contention runs follow a **3-phase protocol**:
1. **`pre` (quiet lead-in)**: Confirms clean baseline behavior immediately prior to injection.
2. **`active` (interference active)**: Runs the target worker (`cpu_worker`, `memory_worker`, or `io_worker`) for a bounded window.
3. **`post` (recovery)**: Observes tail latency recovery and `avg10` exponential decay after contention stops.

## 4. Calibrated Resource-Matched Workloads

To ensure latency changes reflect real resource contention rather than artificial no-ops:
- **CPU (`cpu`)**: Chained `hashlib.sha256` hashing (~8–15 ms per op at default `work_units=15000`), sensitive to CPU run-queue preemption.
- **Memory (`memory`)**: Strided 4096-byte page read/write traversal across an allocated working set (`--memory-mb 32`), sensitive to page reclaim, thrashing, and swap-in latency.
- **I/O (`io`)**: Small synchronous write + `os.fsync()` + seek + read cycles against an isolated temporary file, sensitive to block-layer queue saturation.
- **Pacing & Warmup**: Each probe executes `--warmup 5` unrecorded iterations before timing and pauses `--sleep-ms 50` between operations so the probe itself does not saturate the host.

## 5. Reliability Classification & Statistical Caveats

Each contention run is evaluated relative to the suite's baseline runs and classified into four mutually exclusive outcomes:
1. **`consistent_degradation`**: Both primary PSI and latency increased beyond thresholds (`>= 15%` median/P95 latency increase AND `>= 0.5%` `interval_pct` or `>= 0.1%` `avg10` delta).
2. **`pressure_without_impact`**: Primary PSI increased without material application latency degradation (e.g., background stalls absorbed by spare capacity or non-critical paths).
3. **`unexplained_degradation`**: Application latency degraded without a commensurate primary PSI signal (e.g., lock contention, thermal throttling, noisy hypervisor, or missed sub-window bursts).
4. **`no_degradation`**: Neither PSI nor latency shifted noticeably (e.g., contention workload too weak for host capacity).

### Analytical Caveats
- **Autocorrelation**: Rolling PSI averages (`avg10`/`avg60`/`avg300`) are temporally autocorrelated; Pearson `r` and Spearman `rho` quantify co-movement during controlled runs and do not by themselves prove causation.
- **Swap & OOM Behavior**: On systems with `0 MB` swap, aggressive memory pressure can trigger the Linux OOM killer before sustained reclaim PSI develops.
- **Page Cache Buffering**: Buffered writes without `os.fsync()` / `O_SYNC` primarily consume RAM page cache rather than block I/O; `io_worker` explicitly flushes to the storage layer.

