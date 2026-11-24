"""Alibaba GPU trace v2025 (clusterdata/cluster-trace-gpu-v2025) -> inference jobs.

    python -m cloudsim_gym.traces.alibaba2025 prepare <disaggregated_DLRM_trace.csv> data/alibaba2025_inference.csv

The trace (Yang et al., "GPU-Disaggregated Serving for Deep Learning
Recommendation Models at Scale", NSDI'25) covers 31 days of online DLRM
inference: 156 services, 7,386 GPU instances ("HN" role) and 16,485 CPU-only
ones ("CN"). Every GPU instance asks for exactly one whole GPU and is
latency-sensitive (LS). Times are seconds from the trace start.

Each GPU instance created inside the trace becomes one inference job:
    arrival   creation_time
    duration  deletion_time - scheduled_time; an instance still alive at the end of
              the trace is censored at the trace end (its true run time is longer)
    cpu, ram  cpu_request cores and memory_request GiB of the instance's container (median
              8 cores and 40 GiB; the CPU-heavy embedding part runs on separate CPU nodes,
              the "CN" role, which needs no GPU and is not simulated)
The trace records no GPU memory, so an instance takes a whole A16 pGPU, like a
Philly GPU. Inference jobs get the high priority (2): LS services must not wait.
A CSV prepared before the cpu/ram columns existed still loads; its jobs then get
the default VM size (4 cores and 16 GB per GPU).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..env import DEFAULT_CORES_PER_GPU, DEFAULT_RAM_MB_PER_GPU
from .philly import A16_MEM_MB, A16_SMS

INFERENCE_PRIORITY = 2.0


def prepare(raw_csv: str | Path) -> pd.DataFrame:
    """GPU instances created inside the trace: arrival_s, duration_s, censored, app."""
    df = pd.read_csv(raw_csv)
    gpu = df[(df["role"] == "HN") & (df["gpu_request"] >= 1) & df["creation_time"].notna()]
    end = float(df[["creation_time", "scheduled_time", "deletion_time"]].max().max())
    start = gpu["scheduled_time"].fillna(gpu["creation_time"])
    censored = gpu["deletion_time"].isna()
    stop = gpu["deletion_time"].where(~censored, end)
    out = pd.DataFrame({
        "arrival_s": gpu["creation_time"].to_numpy(dtype=float),
        "duration_s": np.maximum((stop - start).to_numpy(dtype=float), 1.0),
        "num_gpus": gpu["gpu_request"].to_numpy(dtype=int),
        "censored": censored.to_numpy(),
        "app": gpu["app_name"].to_numpy(),
        "cpu": gpu["cpu_request"].to_numpy(dtype=float),
        "ram_gb": gpu["memory_request"].to_numpy(dtype=float),
    })
    return out.sort_values("arrival_s", kind="stable").reset_index(drop=True)


def load(csv_path: str | Path) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def to_env_table(jobs: pd.DataFrame, start_s: float, window_s: float, max_duration: float | None = None,
                 time_scale: float = 1.0) -> np.ndarray:
    """Inference jobs arriving in [start_s, start_s + window_s) as an (N, 8) env table (CPU cores and
    RAM from the trace), arrivals shifted to 0 and multiplied by time_scale."""
    sel = jobs[(jobs["arrival_s"] >= start_s) & (jobs["arrival_s"] < start_s + window_s)]
    arrival = (sel["arrival_s"].to_numpy() - start_s) * time_scale
    duration = sel["duration_s"].to_numpy(dtype=float)
    if max_duration is not None:
        duration = np.minimum(duration, max_duration)
    n = len(sel)
    gpus = sel["num_gpus"].to_numpy(dtype=float)
    if "cpu" in sel:
        cpu, ram = sel["cpu"].to_numpy(dtype=float), sel["ram_gb"].to_numpy(dtype=float) * 1024
    else:
        cpu, ram = DEFAULT_CORES_PER_GPU * gpus, DEFAULT_RAM_MB_PER_GPU * gpus
    return np.column_stack([arrival, gpus, np.full(n, A16_SMS), np.full(n, A16_MEM_MB), duration,
                            np.full(n, INFERENCE_PRIORITY), cpu, ram])


def summarize(df: pd.DataFrame) -> str:
    q = (df["duration_s"] / 3600).quantile([.25, .5, .75, .9])
    span_days = (df["arrival_s"].max() - df["arrival_s"].min()) / 86400
    return "\n".join([
        f"GPU instances created in the trace: {len(df)} over {span_days:.1f} days "
        f"({len(df) / span_days:.0f} per day), {df['app'].nunique()} services",
        f"GPUs per instance: {df['num_gpus'].value_counts().to_dict()}",
        f"censored (alive at the trace end): {df['censored'].mean():.1%}",
        "run time (h) quantiles: " + ", ".join(f"p{int(k * 100)}={v:.2f}" for k, v in q.items()),
        f"CPU cores per instance: median {df['cpu'].median():g}, max {df['cpu'].max():g}; "
        f"RAM (GiB): median {df['ram_gb'].median():g}, max {df['ram_gb'].max():g}",
    ])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    prep = sub.add_parser("prepare", help="extract the GPU inference instances into a CSV")
    prep.add_argument("raw", type=Path)
    prep.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    df = prepare(args.raw)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {args.out}\n{summarize(df)}", file=sys.stderr)


if __name__ == "__main__":
    main()
