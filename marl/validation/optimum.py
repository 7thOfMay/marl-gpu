"""Offline optimum of the weighted waiting time: the simulator's schedule space as a model.

The simulator starts a job only at a placement window t_k = tau0 + kW (k >= 0),
0.01 s after it (ACK_DELAY). On the window grid every instance becomes a
discrete problem:

  e_j  first window a job can use: the first t_k at or after its arrival r_j,
       except that a job arriving exactly at t_0 misses it. CloudSim runs
       events of equal time in the order they were scheduled: the first window
       is scheduled at start-up, before the arrivals, every later one at the
       window before it, after them. Found by replaying the optimum (check 5
       of tier 1), which a policy's schedule alone could not reveal
  q_j  windows it occupies: a job started at t_k frees its GPUs at
       t_k + c + p_j + 0.140 s, c its CPU phase (cpuSeconds, at least 0.02 s);
       the 0.140 s are the start delay and the copy of the GPU task's data to
       and from the GPU (RELEASE_DELAY). The next job can take the GPUs at the
       first window after that
  objective  sum_j w_j (t_{k_j} + ACK_DELAY - r_j) / sum_j w_j, the report's score

A schedule picks a window k_j >= e_j and a host h_j per job; it is feasible when
on every host and every window the running jobs ask at most P GPUs (the jobs
here take whole pGPUs; with half-open occupancy intervals, assigning free pGPUs
greedily in start order then always succeeds, so counting GPUs is enough). Rejections never happen: max_wait is set above any
wait an instance can reach.

Two independent ways to the optimum, so each checks the other:
  solve_cpsat  CP-SAT (OR-Tools): one interval per job, an optional copy per
               host, a cumulative of capacity P per host
  brute_force  depth-first over serial schedule generation: pick the next job
               and its host, start it at the earliest window that fits.
               Every active schedule comes out of some order [Kolisch 1996],
               and some active schedule is optimal for a regular objective, so
               the search is exact; it is only practical for a handful of jobs

solve_cpsat(..., grid=False) drops the window grid: start at any integer second
>= r_j, run c + p_j seconds. The gap between the two optima is the cost of deciding
at windows, which no policy can recover.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

ACK_DELAY = 0.01
# Shortest CPU phase and GPU run CloudSim runs (s); ClusterFactory raises shorter ones to these
MIN_CPU = 0.02
MIN_GPU = 0.02
# From the window to the release of the GPUs, on top of the CPU phase and the run time: the start delay,
# then GpuDatacenter.processGpuMemoryTransfer copies the GPU task's 1024 MB input before it runs and its
# 1024 MB output after it, each at PCI_E_3_X16_BW = 15750 MB/s. Measured (validation.queueing found it):
# the next job keeps its window while the slack to it is 0.142 s or more, and loses it at 0.140 s
PCIE_MB_PER_S = 15750
TASK_DATA_MB = 1024
RELEASE_DELAY = ACK_DELAY + 2 * TASK_DATA_MB / PCIE_MB_PER_S


@dataclass
class GridInstance:
    """A job table on the window grid of one cluster."""

    arrival: np.ndarray      # r_j (s)
    gpus: np.ndarray         # g_j
    duration: np.ndarray     # p_j (s)
    weight: np.ndarray       # w_j
    hosts: int
    gpus_per_host: int
    tau0: float = 10.0       # schedulingInterval: first window
    window: float = 10.0     # placementWindow
    cpu: float = 0.0         # cpuSeconds

    @classmethod
    def from_table(cls, table: np.ndarray, hosts: int, gpus_per_host: int, config: dict) -> "GridInstance":
        """From a CloudSimGpuEnv job table (arrival, gpus, sms, mem, duration, priority)."""
        if np.any(table[:, 2] != 10):
            raise ValueError("the model assumes every vGPU takes a whole pGPU (10 SMs)")
        return cls(arrival=table[:, 0].astype(float), gpus=table[:, 1].astype(int), duration=table[:, 4].astype(float),
                   weight=table[:, 5].astype(float), hosts=hosts, gpus_per_host=gpus_per_host,
                   tau0=float(config["schedulingInterval"]), window=float(config["placementWindow"]),
                   cpu=float(config.get("cpuSeconds", 1)))

    @property
    def n(self) -> int:
        return len(self.arrival)

    @property
    def earliest(self) -> np.ndarray:
        """e_j: first window index with t_k >= r_j, or 1 for an arrival exactly at t_0."""
        e = np.maximum(0, np.ceil((self.arrival - self.tau0) / self.window)).astype(int)
        return np.where(self.arrival == self.tau0, 1, e)

    @property
    def occupancy(self) -> np.ndarray:
        """q_j: windows from the start window to the first window that sees the GPUs free."""
        run = np.maximum(self.duration, MIN_GPU)
        return np.ceil((run + max(self.cpu, MIN_CPU) + RELEASE_DELAY) / self.window).astype(int)

    def time_of(self, k) -> np.ndarray:
        return self.tau0 + np.asarray(k) * self.window

    def waits(self, k) -> np.ndarray:
        """Per-job waits when job j starts at window k_j, as the simulator measures them."""
        return self.time_of(k) + ACK_DELAY - self.arrival

    def score(self, k) -> float:
        return float((self.weight * self.waits(k)).sum() / self.weight.sum())

    def check(self, k, host) -> list[str]:
        """Why a schedule (window and host per job) is infeasible on the grid; empty if it is feasible."""
        k, host = np.asarray(k), np.asarray(host)
        errors = [f"job {j} starts at window {k[j]} before its first window {self.earliest[j]}"
                  for j in range(self.n) if k[j] < self.earliest[j]]
        q = self.occupancy
        for h in range(self.hosts):
            on = np.flatnonzero(host == h)
            if on.size == 0:
                continue
            load = np.zeros(int((k[on] + q[on]).max()) + 1, dtype=int)
            for j in on:
                load[k[j]:k[j] + q[j]] += self.gpus[j]
            for t in np.flatnonzero(load > self.gpus_per_host):
                errors.append(f"host {h} window {t}: {load[t]} GPUs > {self.gpus_per_host}")
        return errors


def simulated_schedule(placements_json: str, n: int, window: float, tau0: float):
    """(window index, host) per job from CloudSimGymEnv.placements(); -1 for a job never placed."""
    k = np.full(n, -1)
    host = np.full(n, -1)
    for p in json.loads(placements_json):
        k[p["job"]] = round((p["time"] - tau0) / window)
        host[p["job"]] = p["host"]
    return k, host


@dataclass
class Solution:
    score: float             # weighted mean wait (s) of the best schedule found
    bound: float             # proven lower bound on the score
    optimal: bool
    start: np.ndarray        # window index (grid) or second (no grid) per job
    host: np.ndarray
    seconds: float           # solver wall time


def solve_cpsat(inst: GridInstance, *, grid: bool = True, time_limit: float = 60.0, workers: int = 8,
                hint=None, redundant: bool = True) -> Solution:
    """Minimum weighted wait with CP-SAT, on the window grid or in integer seconds.

    hint: (window, host) per job of a known grid schedule, e.g. a policy's, to start the search from.
    """
    from ortools.sat.python import cp_model

    n, hosts, cap = inst.n, inst.hosts, inst.gpus_per_host
    if grid:
        lo = inst.earliest
        size = inst.occupancy
    else:
        lo = np.ceil(inst.arrival - 1e-9).astype(int)
        size = np.ceil(inst.duration + inst.cpu - 1e-9).astype(int)
    # Running the jobs one after another, each on a whole host, is always feasible
    horizon = int(lo.max() + size.sum() + 1)
    # Integer objective: weights are multiples of 0.5 in the traces; scale so they become integers
    scale = 1
    while not np.allclose(inst.weight * scale, np.round(inst.weight * scale)) and scale < 1000:
        scale *= 2
    w = np.round(inst.weight * scale).astype(int)

    m = cp_model.CpModel()
    start = [m.NewIntVar(int(lo[j]), horizon, f"s{j}") for j in range(n)]
    on = [[m.NewBoolVar(f"x{j}_{h}") for h in range(hosts)] for j in range(n)]
    per_host = [[] for _ in range(hosts)]
    for j in range(n):
        m.AddExactlyOne(on[j])
        for h in range(hosts):
            # Identical hosts: job j may only open host h <= j (symmetry breaking)
            if h > j:
                m.Add(on[j][h] == 0)
                continue
            per_host[h].append((m.NewOptionalFixedSizeIntervalVar(start[j], int(size[j]), on[j][h], f"i{j}_{h}"),
                                int(inst.gpus[j])))
    for h in range(hosts):
        if per_host[h]:
            m.AddCumulative([iv for iv, _ in per_host[h]], [d for _, d in per_host[h]], cap)
    if redundant:
        # Implied by the per-host constraints; only tightens the lower bound
        whole = [m.NewFixedSizeIntervalVar(start[j], int(size[j]), f"i{j}") for j in range(n)]
        m.AddCumulative(whole, [int(g) for g in inst.gpus], hosts * cap)
    m.Minimize(sum(int(w[j]) * start[j] for j in range(n)))
    if hint is not None and grid:
        k0, h0 = hint
        # Relabel the hint's hosts in order of first use, so it obeys the symmetry breaking
        label = {}
        for j in range(n):
            label.setdefault(int(h0[j]), len(label))
            m.AddHint(start[j], int(k0[j]))
            for h in range(hosts):
                m.AddHint(on[j][h], int(label[int(h0[j])] == h))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = workers
    status = solver.Solve(m)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"CP-SAT found no schedule ({solver.StatusName(status)})")
    s = np.array([solver.Value(v) for v in start])
    hst = np.array([next(h for h in range(hosts) if solver.Value(on[j][h])) for j in range(n)])

    def to_score(sum_ws: float) -> float:
        # sum_j w_j s_j -> weighted mean wait in seconds
        if grid:
            t = inst.tau0 * w.sum() + inst.window * sum_ws + ACK_DELAY * w.sum()
        else:
            t = sum_ws
        return float((t - (w * inst.arrival).sum()) / w.sum())

    return Solution(score=to_score(solver.ObjectiveValue()), bound=to_score(solver.BestObjectiveBound()),
                    optimal=status == cp_model.OPTIMAL, start=s, host=hst, seconds=solver.WallTime())


def brute_force(inst: GridInstance, upper: float = math.inf) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact minimum weighted wait on the grid by enumerating serial schedule generation (small n only).

    upper: the score of any known schedule (a policy's, say); it only prunes, and
    a schedule exactly at it is still found.
    """
    n, cap = inst.n, inst.gpus_per_host
    e, q, g, w = inst.earliest, inst.occupancy, inst.gpus, inst.weight
    horizon = int(e.max() + q.sum() + 1)
    load = np.zeros((inst.hosts, horizon + int(q.max()) + 1), dtype=int)
    # Objective in the DFS: sum_j w_j k_j; convert at the end
    best = [math.inf, None, None]
    k = np.full(n, -1)
    host = np.full(n, -1)

    def earliest_fit(h, j):
        t = e[j]
        while True:
            window = load[h, t:t + q[j]]
            over = np.flatnonzero(window + g[j] > cap)
            if over.size == 0:
                return t
            t += over[-1] + 1

    def dfs(left, cost):
        if not left:
            if cost < best[0] - 1e-9:
                best[:] = [cost, k.copy(), host.copy()]
            return
        # Placing more jobs only adds load, so a job left starts no earlier than where it fits now
        fit = {j: [earliest_fit(h, j) for h in range(inst.hosts)] for j in left}
        if cost + sum(w[j] * min(fit[j]) for j in left) >= best[0] - 1e-9:
            return
        for j in sorted(left, key=lambda j: (min(fit[j]) + q[j] / w[j], j)):
            used_empty = False
            for h in range(inst.hosts):
                empty = not load[h].any()
                if empty and used_empty:
                    continue   # identical empty hosts: trying one is enough
                t = fit[j][h]
                load[h, t:t + q[j]] += g[j]
                k[j], host[j] = t, h
                left.remove(j)
                dfs(left, cost + w[j] * t)
                left.add(j)
                load[h, t:t + q[j]] -= g[j]
                used_empty |= empty

    # The search works in sum w_j k_j, which the score is affine in
    offset = (w * (inst.tau0 + ACK_DELAY - inst.arrival)).sum()
    if math.isfinite(upper):
        best[0] = (upper * w.sum() - offset) / inst.window + 1e-6
    dfs(set(range(n)), 0.0)
    if best[1] is None:
        raise RuntimeError("brute force found nothing below the given upper bound")
    return float(inst.score(best[1])), best[1], best[2]
