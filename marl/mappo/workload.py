"""Philly slices for training and evaluation.

Training slices come from 1 Oct - 20 Nov 2017, validation slices (to pick a
checkpoint) from 20 Nov - 1 Dec, and test slices from Dec 2017, so the final
evaluation uses job arrivals the policy never saw. Philly ran on a much larger
cluster than the simulated one, so each slice's arrival times are rescaled
until its load on the simulated cluster equals the target; the job mix and the
shape of the bursts are kept.

The load is the effective load: the GPU work that falls inside the arrival
window, sum(gpus * min(duration, window)) / (window * pGPUs). Counting a job's
whole duration instead (the "nominal" load) is misleading on Philly, where
most of the GPU work is in a few jobs that run for hours after the last
arrival: the same nominal load gave effective loads from 0.14 to 1.6 between
slices, and much lighter test (Dec) than training (Oct-Nov) slices.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cloudsim_gym.env import with_resources
from cloudsim_gym.traces import philly

DEFAULT_CSV = Path(__file__).resolve().parents[1] / "data" / "philly_jobs.csv"
TRAIN = ("2017-10-01", "2017-11-20")
VAL = ("2017-11-20", "2017-12-01")
TEST = ("2017-12-01", "2017-12-21")
TRAIN_LOAD = (0.8, 1.3)
EVAL_LOAD = 1.0


def effective_load(table: np.ndarray, num_pgpus: int) -> float:
    """GPU work inside the arrival window / capacity over the window (table: env job table)."""
    span = max(table[:, 0].max() - table[:, 0].min(), 1.0)
    return float((table[:, 1] * np.minimum(table[:, 4], span)).sum() / (span * num_pgpus))


class PhillySlices:
    def __init__(self, num_pgpus: int, gpus_per_host: int, hours: float = 4, max_duration: float = 12 * 3600,
                 csv: str | Path = DEFAULT_CSV, min_jobs: int = 30):
        self.jobs = philly.load(csv)
        self.num_pgpus = num_pgpus
        self.gpus_per_host = gpus_per_host
        self.hours = hours
        self.max_duration = max_duration
        self.min_jobs = min_jobs

    def sample(self, rng: np.random.Generator, period=TRAIN, load: float | tuple[float, float] = TRAIN_LOAD):
        """A random slice of `hours` hours from `period`, rescaled to `load` (or a load drawn from the range)."""
        lo, hi = pd.Timestamp(period[0]), pd.Timestamp(period[1]) - pd.Timedelta(hours=self.hours)
        target = rng.uniform(*load) if isinstance(load, tuple) else load
        for _ in range(100):
            start = lo + (hi - lo) * rng.random()
            try:
                table, info = philly.to_env_table(self.jobs, gpus_per_host=self.gpus_per_host, start=str(start),
                                                  days=self.hours / 24, max_duration=self.max_duration)
            except ValueError:
                continue
            if len(table) >= self.min_jobs:
                return self._stretch(table, info, target)
        raise RuntimeError("no slice with enough jobs")

    def fixed(self, n: int, period=TEST, load: float = EVAL_LOAD, seed: int = 12345):
        """n reproducible slices, e.g. a test set."""
        rng = np.random.default_rng(seed)
        return [self.sample(rng, period, load) for _ in range(n)]

    def _stretch(self, table, info, target):
        """Multiplies arrival times by the factor that gives the target effective load.

        The effective load decreases monotonically with the factor (each job's share
        min(duration / window, 1) does), so a bisection on its logarithm finds it.
        A load above the slice's maximum (all jobs at once) is capped there.
        """
        lo, hi = -7.0, 7.0
        for _ in range(60):
            mid = (lo + hi) / 2
            scaled = table.copy()
            scaled[:, 0] *= np.exp(mid)
            if effective_load(scaled, self.num_pgpus) > target:
                lo = mid
            else:
                hi = mid
        factor = float(np.exp((lo + hi) / 2))
        table = table.copy()
        table[:, 0] *= factor
        info = dict(info, load=effective_load(table, self.num_pgpus), stretch=factor)
        return table, info


# ---------------------------------------------------------------- inference

INFERENCE_CSV = Path(__file__).resolve().parents[1] / "data" / "alibaba2025_inference.csv"
DAY = 86400.0
# The 31 days of the Alibaba 2025 trace, split by time like Philly: train, validation, test
INFERENCE_PERIODS = {TRAIN: (0.0, 21 * DAY), VAL: (21 * DAY, 24 * DAY), TEST: (24 * DAY, 31 * DAY)}
WORKLOADS = ("training", "inference", "mixed")


class InferenceSlices:
    """Slices of inference jobs (Alibaba 2025 DLRM services, 1 GPU each, priority 2).

    table() returns the instances created in a window of W seconds of the trace,
    with arrivals compressed into a given span (default: the slice length); W is
    found by bisection so that their effective load over the span (see
    effective_load) equals the target. Run times are kept, capped at max_duration.
    sample()/fixed() give whole slices for the inference workload; MixedSlices
    uses table() for the inference part of its slices.
    """

    def __init__(self, num_pgpus: int, gpus_per_host: int, hours: float = 4, max_duration: float = 12 * 3600,
                 csv: str | Path = INFERENCE_CSV, min_jobs: int = 5):
        from cloudsim_gym.traces import alibaba2025
        self.trace = alibaba2025
        self.jobs = alibaba2025.load(csv)
        self.num_pgpus = num_pgpus
        self.gpus_per_host = gpus_per_host
        self.hours = hours
        self.max_duration = max_duration
        self.min_jobs = min_jobs

    def table(self, rng: np.random.Generator, period, load: float, span: float | None = None):
        """Inference jobs over `span` seconds (default: the slice length) at effective load `load`."""
        span = span or self.hours * 3600
        lo, hi = INFERENCE_PERIODS[period]
        start = lo + (hi - lo) * rng.random()

        def make(window):
            """Jobs of a trace window of `window` s (shifted back to fit the period), compressed into the span."""
            w = min(window, hi - lo)
            s0 = start if start + w <= hi else hi - w
            return self.trace.to_env_table(self.jobs, s0, w, self.max_duration, time_scale=span / w)

        def load_of(t):
            """Effective load over the slice span (same definition as effective_load)."""
            if len(t) == 0:
                return 0.0
            return float((t[:, 1] * np.minimum(t[:, 4], span)).sum() / (span * self.num_pgpus))

        a, b = np.log(span * 0.01), np.log(hi - lo)
        for _ in range(40):
            mid = (a + b) / 2
            if load_of(make(np.exp(mid))) < load:
                a = mid
            else:
                b = mid
        table = make(np.exp((a + b) / 2))
        return table, {"inference_jobs": len(table), "inference_load": load_of(table)}

    def sample(self, rng: np.random.Generator, period=TRAIN, load: float | tuple[float, float] = TRAIN_LOAD):
        target = rng.uniform(*load) if isinstance(load, tuple) else load
        for _ in range(100):
            table, info = self.table(rng, period, target)
            if len(table) >= self.min_jobs:
                return table, dict(info, jobs=len(table), load=effective_load(table, self.num_pgpus))
        raise RuntimeError("no inference slice with enough jobs")

    def fixed(self, n: int, period=TEST, load: float = EVAL_LOAD, seed: int = 12345):
        rng = np.random.default_rng(seed)
        return [self.sample(rng, period, load) for _ in range(n)]


class MixedSlices:
    """Training jobs (Philly) and inference jobs (Alibaba 2025) on the same cluster.

    A share `inference_share` of the target effective load comes from inference
    jobs, the rest from a Philly slice; the inference jobs are spread over the
    training slice's arrival span (at least one hour). Some Philly slices are too
    light to reach their share even with all jobs arriving at once; the inference
    jobs then make up the difference, so the total load stays on target.
    """

    def __init__(self, num_pgpus: int, gpus_per_host: int, hours: float = 4, max_duration: float = 12 * 3600,
                 inference_share: float = 0.3):
        self.training = PhillySlices(num_pgpus, gpus_per_host, hours, max_duration)
        self.inference = InferenceSlices(num_pgpus, gpus_per_host, hours, max_duration)
        self.num_pgpus = num_pgpus
        self.share = inference_share

    def sample(self, rng: np.random.Generator, period=TRAIN, load: float | tuple[float, float] = TRAIN_LOAD):
        target = rng.uniform(*load) if isinstance(load, tuple) else load
        train, info = self.training.sample(rng, period, target * (1 - self.share))
        span = max(float(train[:, 0].max()), 3600.0)
        train_load = float((train[:, 1] * np.minimum(train[:, 4], span)).sum() / (span * self.num_pgpus))
        infer, iinfo = self.inference.table(rng, period, max(target - train_load, target * self.share), span=span)
        # Philly gives no CPU or RAM (default VM size); the inference jobs bring theirs
        table = np.concatenate([with_resources(train), with_resources(infer)])
        table = table[np.argsort(table[:, 0], kind="stable")]
        return table, dict(info, **iinfo, training_jobs=len(train), jobs=len(table),
                           load=effective_load(table, self.num_pgpus))

    def fixed(self, n: int, period=TEST, load: float = EVAL_LOAD, seed: int = 12345):
        rng = np.random.default_rng(seed)
        return [self.sample(rng, period, load) for _ in range(n)]


def make_slices(workload: str, num_pgpus: int, gpus_per_host: int, hours: float = 4,
                inference_share: float = 0.3):
    """Slice provider of a workload scenario: training (Philly), inference (Alibaba 2025) or mixed."""
    if workload == "training":
        return PhillySlices(num_pgpus, gpus_per_host, hours)
    if workload == "inference":
        return InferenceSlices(num_pgpus, gpus_per_host, hours)
    if workload == "mixed":
        return MixedSlices(num_pgpus, gpus_per_host, hours, inference_share=inference_share)
    raise ValueError(f"unknown workload {workload!r}; expected one of {WORKLOADS}")
