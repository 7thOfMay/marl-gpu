"""Microsoft Philly trace (msr-fiddle/philly-traces) -> CloudSimGpuEnv job tables.

Step 1, once: extract cluster_job_log from trace-data.tar.gz and flatten it to CSV
    python -m cloudsim_gym.traces.philly prepare data/raw/trace-data.tar.gz data/philly_jobs.csv

Step 2, per experiment: select a slice and turn it into an env job table
    jobs = load("data/philly_jobs.csv")
    table, info = to_env_table(jobs, start="2017-10-02", days=7)
    env = CloudSimGpuEnv(jobs=table, config={...})

The trace records whole GPUs (P100/P40). Each Philly GPU becomes a whole A16
pGPU (10 SMs, 16 GB), and a job's GPUs are placed on one host at once (gang).
Jobs needing more GPUs than a host has (e.g. 16+ on 8-GPU hosts) span several
servers, which the simulator does not model yet; they are left out and
to_env_table reports how much of the workload that is.

Philly records no job priority, so each job gets one of three levels, drawn
from a hash of its job id (the same job always gets the same level):
low 0.5 (30% of jobs), normal 1 (50%), high 2 (20%). The level weighs the
job's waiting time in the reward and in the score.
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

A16_SMS = 10
A16_MEM_MB = 16 * 1024
JOB_LOG = "cluster_job_log"
PRIORITY_LEVELS = (0.5, 1.0, 2.0)
PRIORITY_SHARES = (0.3, 0.5, 0.2)


def _read_job_log(tar_path: Path) -> list:
    """Reads cluster_job_log out of the archive without extracting the other 6 GB."""
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar:
            if member.isfile() and Path(member.name).name == JOB_LOG:
                return json.load(tar.extractfile(member))
    raise FileNotFoundError(f"{JOB_LOG} not found in {tar_path}")


def flatten(raw_jobs: list) -> pd.DataFrame:
    """One row per job.

    num_gpus     largest GPU count over the job's attempts
    run_time_s   sum of the attempts' durations (time the job held its GPUs)
    queue_delay_s  first attempt start - submission (waiting time in the real Philly)
    """
    rows, attempt_rows = [], []
    for i, job in enumerate(raw_jobs):
        attempts = job.get("attempts") or []
        gpus = max((sum(len(d.get("gpus") or []) for d in a.get("detail") or []) for a in attempts), default=0)
        for a in attempts:
            attempt_rows.append((i, a.get("start_time"), a.get("end_time")))
        rows.append({
            "jobid": job.get("jobid"),
            "vc": job.get("vc"),
            "user": job.get("user"),
            "status": job.get("status"),
            "submitted_time": job.get("submitted_time"),
            "num_gpus": gpus,
            "num_attempts": len(attempts),
        })
    df = pd.DataFrame(rows)
    df["submitted_time"] = pd.to_datetime(df["submitted_time"], errors="coerce")

    att = pd.DataFrame(attempt_rows, columns=["job", "start", "end"])
    att["start"] = pd.to_datetime(att["start"], errors="coerce")
    att["end"] = pd.to_datetime(att["end"], errors="coerce")
    att["run"] = (att["end"] - att["start"]).dt.total_seconds().clip(lower=0)
    df["first_start"] = att.groupby("job")["start"].min().reindex(df.index)
    df["run_time_s"] = att.groupby("job")["run"].sum().reindex(df.index).fillna(0.0)
    df["queue_delay_s"] = (df["first_start"] - df["submitted_time"]).dt.total_seconds()
    return df.sort_values("submitted_time", ignore_index=True)


def load(csv_path: str | Path) -> pd.DataFrame:
    return pd.read_csv(csv_path, parse_dates=["submitted_time", "first_start"])


def to_env_table(
    jobs: pd.DataFrame,
    gpus_per_host: int = 8,
    start: str | None = None,
    days: float | None = None,
    max_jobs: int | None = None,
    vc: str | None = None,
    statuses: tuple[str, ...] = ("Pass", "Killed", "Failed"),
    min_duration: float = 1.0,
    max_duration: float | None = None,
    time_scale: float = 1.0,
) -> tuple[np.ndarray, dict]:
    """Selects a slice and returns the (N, 6) table [arrival_s, num_gpus, sms, mem_mb, duration_s, priority].

    gpus_per_host        jobs with more GPUs are dropped (multi-server jobs)
    start/days/max_jobs  time window and size of the slice (by submission time)
    vc                   keep one virtual cluster only
    max_duration         clip long jobs (s); also pass it as the env's maxDuration
    time_scale           multiplies inter-arrival times (<1 compresses = more load)
    """
    df = jobs[(jobs["num_gpus"] >= 1) & jobs["status"].isin(statuses)
              & (jobs["run_time_s"] >= min_duration) & jobs["submitted_time"].notna()]
    if vc is not None:
        df = df[df["vc"] == vc]
    if start is not None:
        df = df[df["submitted_time"] >= pd.Timestamp(start)]
    if days is not None:
        t0 = pd.Timestamp(start) if start is not None else df["submitted_time"].min()
        df = df[df["submitted_time"] < t0 + pd.Timedelta(days=days)]
    if max_jobs is not None:
        df = df.head(max_jobs)
    too_big = df["num_gpus"] > gpus_per_host
    gpu_hours = df["num_gpus"] * df["run_time_s"]
    total = gpu_hours.sum()
    dropped = {"jobs": int(too_big.sum()), "gpu_hours_share": float(gpu_hours[too_big].sum() / total) if total else 0.0}
    df = df[~too_big]
    if df.empty:
        raise ValueError("no job fits a host in the selected slice")

    arrival = (df["submitted_time"] - df["submitted_time"].min()).dt.total_seconds().to_numpy() * time_scale
    duration = df["run_time_s"].to_numpy(dtype=float)
    if max_duration is not None:
        duration = np.minimum(duration, max_duration)
    gpus = df["num_gpus"].to_numpy(dtype=float)
    table = np.column_stack([arrival, gpus, np.full(len(df), A16_SMS), np.full(len(df), A16_MEM_MB), duration,
                             priorities(df["jobid"])])

    span = max(arrival[-1], 1.0)
    info = {
        "jobs": len(df),
        "gpus_per_job": {int(g): int(n) for g, n in df["num_gpus"].value_counts().sort_index().items()},
        "dropped_multi_server": dropped,
        "first_submit": str(df["submitted_time"].iloc[0]),
        "span_hours": span / 3600,
        "median_duration_s": float(np.median(duration)),
        "mean_duration_s": float(duration.mean()),
        # Average number of busy pGPUs if nothing waited; divide by pGPUs of the cluster for the load
        "offered_pgpus": float((gpus * duration).sum() / span),
        "philly_median_queue_delay_s": float(df["queue_delay_s"].median()),
    }
    return table, info


def priorities(job_ids: pd.Series) -> np.ndarray:
    """Priority level of each job, from a hash of its id (see the module doc)."""
    u = np.array([zlib.crc32(str(j).encode()) / 2**32 for j in job_ids])
    return np.asarray(PRIORITY_LEVELS)[np.searchsorted(np.cumsum(PRIORITY_SHARES)[:-1], u, side="right")]


def summarize(df: pd.DataFrame) -> str:
    gpus = df["num_gpus"].value_counts().sort_index()
    lines = [
        f"jobs: {len(df)}   submitted {df['submitted_time'].min()} .. {df['submitted_time'].max()}",
        f"status: {df['status'].value_counts().to_dict()}",
        "num_gpus (top 10): " + ", ".join(f"{g}: {n}" for g, n in gpus.sort_values(ascending=False).head(10).items()),
        f"single-GPU jobs: {(df['num_gpus'] == 1).mean():.1%}",
        "run_time_s quantiles (all jobs): "
        + ", ".join(f"p{int(q * 100)}={v:.0f}" for q, v in df["run_time_s"].quantile([.5, .9, .99]).items()),
        f"virtual clusters: {df['vc'].nunique()}",
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    prep = sub.add_parser("prepare", help="flatten cluster_job_log from trace-data.tar.gz into a CSV")
    prep.add_argument("tar", type=Path)
    prep.add_argument("out", type=Path)
    args = parser.parse_args(argv)

    print(f"reading {JOB_LOG} from {args.tar} ...", file=sys.stderr)
    df = flatten(_read_job_log(args.tar))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {args.out}\n{summarize(df)}")


if __name__ == "__main__":
    main()
