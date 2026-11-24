"""Alibaba GPU-sharing trace v2023 ("openb") -> jobs that ask for a share of a GPU.

The trace (Weng et al., "Beware of Fragmentation: Scheduling GPU-Sharing
Workloads with Fragmentation Gradient Descent", USENIX ATC'23;
clusterdata/cluster-trace-gpu-v2023, file csv/openb_pod_list_default.csv) lists
8,152 tasks of a production GPU cluster. A task asks for num_gpu GPUs; a
1-GPU task may ask for a share of it, gpu_milli in thousandths: 44% of the
1-GPU tasks ask for less than a whole GPU (most often 0.81, 0.47, 0.32).
This is the data the Philly and Alibaba 2025 traces lack: the leftover
capacity of each GPU that sharing can use.

    copy csv/openb_pod_list_default.csv of the trace to data/openb_pod_list_default.csv

Use in the simulator:
    resources  gpu_milli -> SMs of a 10-SM A16 pGPU, rounded up: ceil(gpu_milli / 100);
               memory in proportion, SMs x 1.6 GB (a MIG-like slice, see models.py)
    run time   deletion_time - scheduled_time, kept between 10 s and 12 h; tasks never
               scheduled or with no deletion time are left out (6,203 GPU tasks remain)
    priority   LS (latency-sensitive) 2, Burstable/Guaranteed 1, BE (best effort) 0.5
    CPU, RAM   the task's cpu_milli (rounded up to whole cores) and memory_mib: median 10 cores and
               30 GiB per GPU, so a host's 80 cores hold only ~8 typical 1-GPU tasks whatever
               their GPU share. The trace's nodes have 96-128 cores; 23 8-GPU tasks ask more than
               our host's 80 cores and 5 more than its 512 GiB: they are cut to the host's size.
    tokens     an LS 1-GPU task is taken to host an LLM for inference: a model from
               models.MODELS that fits its slice is drawn at random, and the task serves
               70% of that model's decode throughput on the slice for its whole run
               time (the slice is sized to the service's demand, so the run time does not
               depend on where it runs). Other tasks serve no tokens.
The trace's timestamps are a snapshot of a cluster (pods alive at some point
over 149 days), not an arrival stream, so arrivals are made up: jobs drawn at
random from the 6,203, arriving as a Poisson process over the slice, until
their offered load reaches the target.

Two modes of the same slice (same jobs, same arrivals):
    share      every job gets its slice
    no-share   every job rounds up to whole pGPUs (10 SMs, 16 GB per GPU it asks for)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..env import HOST_CORES, HOST_RAM_MB
from .models import A16_SMS, MODELS, OVERHEAD, CONTEXT, A16_MEM

DEFAULT_CSV = Path(__file__).resolve().parents[2] / "data" / "openb_pod_list_default.csv"
MB_PER_SM = 16384 // A16_SMS
PRIORITY = {"LS": 2.0, "Burstable": 1.0, "Guaranteed": 1.0, "BE": 0.5}
MIN_DURATION, MAX_DURATION = 10.0, 12 * 3600.0
SERVING_UTILIZATION = 0.7


def load(csv=DEFAULT_CSV) -> pd.DataFrame:
    """GPU tasks with a run time: num_gpu, sms (per GPU, share mode), duration_s, priority, ls, cpu, ram_mb."""
    d = pd.read_csv(csv)
    g = d[(d["num_gpu"] > 0) & d["scheduled_time"].notna() & (d["deletion_time"] > d["scheduled_time"])]
    milli = np.where(g["num_gpu"] == 1, g["gpu_milli"], 1000)
    return pd.DataFrame({
        "num_gpu": g["num_gpu"].to_numpy(int),
        "sms": np.ceil(milli / (1000 / A16_SMS)).astype(int).clip(1, A16_SMS),
        "duration_s": (g["deletion_time"] - g["scheduled_time"]).clip(MIN_DURATION, MAX_DURATION).to_numpy(float),
        "priority": g["qos"].map(PRIORITY).fillna(1.0).to_numpy(float),
        "ls": (g["qos"] == "LS").to_numpy(),
        "cpu": np.minimum(np.ceil(g["cpu_milli"] / 1000), HOST_CORES).clip(1).to_numpy(float),
        "ram_mb": np.minimum(g["memory_mib"], HOST_RAM_MB).clip(1).to_numpy(float),
    }).reset_index(drop=True)


def slice_capacity(sms: int):
    """Models that fit a slice of `sms` SMs, with their decode tokens/s there (largest batch that fits)."""
    out = []
    share = sms / A16_SMS
    for m in MODELS:
        prec = m.precision()
        if prec is None:
            continue
        _, b = prec
        free = A16_MEM * share - m.weights(b) - OVERHEAD
        batch = int(free // (CONTEXT * m.kv_per_token))
        if batch >= 1:
            out.append((m.name, m.decode_tokens_per_s(b, share, min(batch, 8))))
    return out


class SharingSlices:
    """Slices of openb jobs at a target offered load, in share and no-share form."""

    def __init__(self, num_pgpus: int, hours: float = 4, csv=DEFAULT_CSV, gpus_per_host: int = 8):
        pool = load(csv)
        self.pool = pool[pool["num_gpu"] <= gpus_per_host].reset_index(drop=True)
        self.num_pgpus = num_pgpus
        self.span = hours * 3600
        self.capacity = {s: slice_capacity(s) for s in range(1, A16_SMS + 1)}

    def offered_load(self, table: np.ndarray) -> float:
        """GPU work (in pGPU shares) inside the arrival span / capacity over the span (share mode)."""
        return float((table[:, 1] * table[:, 2] / A16_SMS * np.minimum(table[:, 4], self.span)).sum()
                     / (self.span * self.num_pgpus))

    def sample(self, rng: np.random.Generator, load: float):
        """(share table, no-share table, tokens per second of each job, info)."""
        rows, work, target = [], 0.0, load * self.span * self.num_pgpus
        while work < target:
            r = self.pool.iloc[int(rng.integers(len(self.pool)))]
            rows.append(r)
            work += r["num_gpu"] * r["sms"] / A16_SMS * min(r["duration_s"], self.span)
        jobs = pd.DataFrame(rows).reset_index(drop=True)
        n = len(jobs)
        arrival = np.sort(rng.uniform(0, self.span, n))
        tokens = np.zeros(n)
        models = np.full(n, "", dtype=object)
        for i in np.flatnonzero(jobs["ls"].to_numpy() & (jobs["num_gpu"].to_numpy() == 1)):
            fits = self.capacity[int(jobs.at[i, "sms"])]
            if fits:
                name, rate = fits[int(rng.integers(len(fits)))]
                tokens[i], models[i] = SERVING_UTILIZATION * rate, name
        gpus, sms, dur, prio = (jobs["num_gpu"].to_numpy(float), jobs["sms"].to_numpy(float),
                                jobs["duration_s"].to_numpy(float), jobs["priority"].to_numpy(float))
        cpu, ram = jobs["cpu"].to_numpy(float), jobs["ram_mb"].to_numpy(float)
        share = np.column_stack([arrival, gpus, sms, sms * MB_PER_SM, dur, prio, cpu, ram])
        whole = np.column_stack([arrival, gpus, np.full(n, A16_SMS), np.full(n, 16384), dur, prio, cpu, ram])
        info = {"jobs": n, "load": self.offered_load(share), "fractional": float(np.mean(sms < A16_SMS)),
                "inference_jobs": int((tokens > 0).sum()),
                "no_share_load": float((gpus * np.minimum(dur, self.span)).sum() / (self.span * self.num_pgpus))}
        return share, whole, tokens, info

    def fixed(self, n: int, load: float, seed: int = 12345):
        rng = np.random.default_rng(seed)
        return [self.sample(rng, load) for _ in range(n)]
