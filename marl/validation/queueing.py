"""The simulator against queueing theory: M/M/1 and M/M/c.

Jobs of 1 GPU arrive as a Poisson process of rate lambda and run for an
exponential time of mean S on c = hosts x GPUs identical GPUs, served first
come first served (FCFS). This is the M/M/c queue, whose mean wait has a
closed form (Erlang C), so the simulator's queue dynamics are checked against
theory at thousands of jobs, far beyond what tiers 0-2 cover.

The simulator decides only at windows, which changes the queue slightly:
  - a job waits delta_j from its arrival to its first window (and 0.01 s after
    the window); this part is known exactly per job and is subtracted, so the
    measured quantity is d_j = (start window - first window) x W;
  - a job holds its GPU for q_j whole windows, q_j = ceil((p_j + 0.16) / W)
    (validation/optimum.py), not p_j. The theory therefore uses the service
    time T = q W, whose first two moments follow exactly from the exponential:
    P(q > k) = exp(-(kW - 0.16) / S) for k >= 1 (0.02 s CPU phase,
    0.14 s start delay and data copies, validation/optimum.py).
With T no longer exponential, the theory is M/G/c: Pollaczek-Khinchine for
c = 1 (exact), Erlang C with the Allen-Cunneen factor (1 + Cs^2) / 2 for c > 1
(exact for exponential service, and Cs^2 is within a few percent of 1 here).
What remains is the effect of the window on busy periods (a job that finds a
GPU free still starts at the next window, which can delay the jobs behind it),
at most about one window; it is allowed as a slack of W.

Statements, one [PASS]/[FAIL] line each per configuration:
  1. Exact: every job starts at the window that strict FCFS on c GPUs gives
     it on the grid, from the simulated starts of the jobs before it:
     max(its first window, the start of the job before it, the window at which
     fewer than c earlier jobs still hold a GPU), and its measured wait is the
     model's wait for that window; at every job of every replication. Up to
     one known delay: GpuDatacenter.updateGpuTaskProcessing skips an update
     less than 0.01 s after the previous one and never schedules the next one
     sooner than 0.02 s ahead, so when other events fall just before a GPU
     task's end, its end is noticed up to 0.03 s late, and a release that
     close to a window can slip past it. A job may therefore start later than
     the strict window, but never later than the window computed with every
     release 0.03 s late; the number of such jobs is printed.
  2. Statistical: the mean of d_j over R independent replications (first 10% of
     each dropped as warm-up) is within its 95% confidence interval plus W of
     the theoretical mean wait.

    python -m validation.queueing
"""

from __future__ import annotations

import argparse
import heapq
import math
import sys

import numpy as np

from cloudsim_gym import CloudSimGpuEnv
from cloudsim_gym.baselines import FCFS
from cloudsim_gym.instances import cluster_config
from validation.optimum import MIN_CPU, MIN_GPU, RELEASE_DELAY, GridInstance, simulated_schedule
from validation.tier0 import TOL
from validation.tier1 import run_policy

WINDOW = 10.0
ROUNDING = 0.03      # bound on how late GpuDatacenter notices a GPU task's end (s), see statement 1
SERVICE = 200.0      # mean run time S (s): 20 windows
# name, hosts, GPUs per host, loads rho = lambda S / c
CONFIGS = (("M/M/1", 1, 1, (0.5, 0.7)),
           ("M/M/8", 1, 8, (0.5, 0.8, 0.9)),
           ("M/M/16 on 4 hosts", 4, 4, (0.8,)))
# Student t quantile 0.975 for 1..30 degrees of freedom
T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)


def erlang_c(c: int, a: float) -> float:
    """Probability of waiting in M/M/c with offered load a = lambda E[T] < c."""
    term, total = 1.0, 1.0
    for k in range(1, c):
        term *= a / k
        total += term
    last = term * a / c * c / (c - a)
    return last / (total + last)


def service_moments(mean: float, window: float, offset: float) -> tuple[float, float]:
    """E[T], E[T^2] of T = W ceil((p + offset) / W), p ~ Exp(mean)."""
    k = np.arange(1, 100000)
    tail = np.exp(-(k * window - offset) / mean)       # P(q > k), k >= 1
    eq = 1 + tail.sum()
    eq2 = 1 + ((2 * k + 1) * tail).sum()
    return eq * window, eq2 * window ** 2


def theory_wait(c: int, lam: float, et: float, et2: float) -> float:
    """Mean wait in M/G/c: Pollaczek-Khinchine (c = 1), Erlang C x Allen-Cunneen (c > 1)."""
    a = lam * et
    if c == 1:
        return lam * et2 / (2 * (1 - a))
    cs2 = et2 / et ** 2 - 1
    return erlang_c(c, a) * et / (c - a) * (1 + cs2) / 2


def occupancy(inst: GridInstance, late: float = 0.0) -> np.ndarray:
    """q_j with every release `late` seconds later."""
    run = np.maximum(inst.duration, MIN_GPU) + max(inst.cpu, MIN_CPU) + RELEASE_DELAY + late
    return np.ceil(run / inst.window).astype(int)


def fcfs_windows(inst: GridInstance, c: int, start: np.ndarray, q: np.ndarray) -> np.ndarray:
    """The window strict FCFS on c GPUs gives each 1-GPU job, given the actual starts of the jobs before it."""
    order = np.argsort(inst.arrival, kind="stable")
    ends = []           # min-heap of the c latest releases among the earlier jobs
    out = np.zeros(inst.n, dtype=int)
    prev = 0
    for j in order:
        free = ends[0] if len(ends) == c else 0
        out[j] = max(int(inst.earliest[j]), prev, free)
        prev = int(start[j])
        heapq.heappush(ends, int(start[j] + q[j]))
        if len(ends) > c:
            heapq.heappop(ends)
    return out


def make_table(rng, n, lam, mean):
    arrival = np.cumsum(rng.exponential(1 / lam, n))
    duration = rng.exponential(mean, n)
    return np.column_stack([arrival, np.ones(n), np.full(n, 10), np.full(n, 16384), duration, np.ones(n)])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobs", type=int, default=2000, help="jobs per replication")
    p.add_argument("--replications", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--configs", nargs="*", type=int, default=list(range(len(CONFIGS))),
                   help="indices into CONFIGS (0: M/M/1, 1: M/M/8, 2: M/M/16 on 4 hosts), to split a run")
    p.add_argument("--loads", nargs="*", type=float, help="only these loads of the chosen configurations")
    args = p.parse_args(argv)

    failures = checks = 0

    def report(ok, text):
        nonlocal failures, checks
        checks += 1
        failures += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {text}", flush=True)

    et, et2 = service_moments(SERVICE, WINDOW, MIN_CPU + RELEASE_DELAY)
    print(f"Service: p ~ Exp({SERVICE:.0f} s), held for T = W ceil((p + {MIN_CPU + RELEASE_DELAY:.2f}) / W): E[T] = {et:.2f} s, "
          f"Cs^2 = {et2 / et ** 2 - 1:.4f}")
    rows = []
    for name, hosts, gpus, loads in (CONFIGS[i] for i in args.configs):
        c = hosts * gpus
        config = {**cluster_config(hosts, gpus), "queueSize": c + 4, "placementWindow": WINDOW,
                  "schedulingInterval": WINDOW, "cpuSeconds": 0, "maxWait": 1e9, "maxDuration": 1e5, "quiet": 1}
        env = CloudSimGpuEnv(config=config)
        try:
            for rho in (r for r in loads if args.loads is None or r in args.loads):
                lam = rho * c / et              # the load on the GPUs as they are actually held
                expect = theory_wait(c, lam, et, et2)
                means, mismatched, rounded = [], 0, 0
                for r in range(args.replications):
                    rng = np.random.default_rng([args.seed, c, int(rho * 100), r])
                    table = make_table(rng, args.jobs, lam, SERVICE)
                    inst = GridInstance.from_table(table, hosts, gpus, config)
                    waits, placements = run_policy(env, FCFS, table)
                    k, _ = simulated_schedule(placements, inst.n, inst.window, inst.tau0)
                    strict = fcfs_windows(inst, c, k, occupancy(inst))
                    late = fcfs_windows(inst, c, k, occupancy(inst, ROUNDING))
                    timed = np.abs(waits - inst.waits(k)) <= TOL
                    mismatched += int((~timed | (k < strict) | (k > late)).sum())
                    rounded += int((timed & (k > strict) & (k <= late)).sum())
                    d = waits - inst.waits(inst.earliest)
                    means.append(d[args.jobs // 10:].mean())
                tag = f"{name}, rho {rho}"
                report(mismatched == 0, f"{tag} | {args.replications * args.jobs} jobs start at their FCFS window "
                                        f"({mismatched} do not; {rounded} one window late behind a release "
                                        f"noticed late)")
                m = float(np.mean(means))
                half = T975[min(len(means) - 1, 30) - 1] * float(np.std(means, ddof=1)) / math.sqrt(len(means))
                report(abs(m - expect) <= half + WINDOW,
                       f"{tag} | mean wait {m:.1f} s +- {half:.1f} (95%) vs theory {expect:.1f} s "
                       f"(difference {m - expect:+.1f} s, allowed {half + WINDOW:.1f})")
                rows.append((tag, expect, m, half))
        finally:
            env.close()

    print()
    print(f"  {'queue':24s} {'theory_s':>9s} {'simulated_s':>12s} {'95% CI':>8s}")
    for tag, expect, m, half in rows:
        print(f"  {tag:24s} {expect:9.1f} {m:12.1f} {half:8.1f}")
    print(f"{checks - failures}/{checks} checks passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
