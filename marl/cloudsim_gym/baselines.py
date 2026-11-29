"""Baseline schedulers for CloudSimGpuEnv.

Each policy maps an observation to one action per queue slot. Capacity used
within the window is tracked by capacity.Capacity; a placement can still fail
on pGPU fragmentation, in which case the job simply stays queued.
"""

from __future__ import annotations

import numpy as np

from .capacity import DURATION, GPUS, PRIORITY, SM, VALID, Capacity


class Policy:
    name = "policy"

    def __init__(self, env):
        self.env = env

    def __call__(self, obs) -> np.ndarray:
        raise NotImplementedError


class _Greedy(Policy):
    """Walks the queue in order() and asks choose_host for each job that fits somewhere."""

    blocking = False

    def __call__(self, obs):
        env = self.env
        actions = np.full(env.queue_size, env.defer_action, dtype=np.int64)
        cap = Capacity(obs, env.pgpus_per_host)
        for k in self.order(obs):
            candidates = np.flatnonzero(cap.fits(k))
            if candidates.size == 0:
                if self.blocking:
                    break
                continue
            host = self.choose(cap, k, candidates)
            actions[k] = host
            cap.take(k, host)
        return actions

    def order(self, obs):
        """Queue slots to consider, in arrival order by default."""
        return np.flatnonzero(obs["queue"][:, VALID] > 0)

    def choose(self, cap, k, candidates):
        n, sm, _, _ = cap.demand(k)
        return self.choose_host(candidates, cap.free_sm, n * sm)

    def choose_host(self, candidates, free_sm, demand):
        raise NotImplementedError


class FCFS(_Greedy):
    """Strict first-come first-served: the head job blocks the ones behind it."""

    name = "FCFS"
    blocking = True

    def choose_host(self, candidates, free_sm, demand):
        return int(candidates[0])


class FirstFit(_Greedy):
    """Skips jobs that do not fit (backfilling) and takes the first host that fits."""

    name = "FirstFit"

    def choose_host(self, candidates, free_sm, demand):
        return int(candidates[0])


class BestFit(_Greedy):
    """Packs: the host left with the fewest free SMs after placement."""

    name = "BestFit"

    def choose_host(self, candidates, free_sm, demand):
        return int(candidates[np.argmin(free_sm[candidates] - demand)])


class SJFBestFit(BestFit):
    """Shortest job first among the visible queue, then BestFit. Uses the job
    durations, which the RL agents also observe; the fair heuristic to beat."""

    name = "SJF-BestFit"

    def order(self, obs):
        valid = super().order(obs)
        return valid[np.argsort(obs["queue"][valid, DURATION], kind="stable")]


class PriorityBestFit(BestFit):
    """Highest priority first (arrival order within a level), then BestFit."""

    name = "Priority-BestFit"

    def order(self, obs):
        valid = super().order(obs)
        return valid[np.argsort(-obs["queue"][valid, PRIORITY], kind="stable")]


class WSJFBestFit(BestFit):
    """Weighted shortest job first (Smith's rule: smallest duration / priority),
    then BestFit. Optimal for the priority-weighted waiting time on one machine;
    the fair heuristic to beat once jobs have priorities."""

    name = "WSJF-BestFit"

    def order(self, obs):
        valid = super().order(obs)
        q = obs["queue"][valid]
        return valid[np.argsort(q[:, DURATION] / np.maximum(q[:, PRIORITY], 1e-9), kind="stable")]


class WorstFit(_Greedy):
    """Spreads: the host left with the most free SMs (like K8s LeastAllocated)."""

    name = "WorstFit"

    def choose_host(self, candidates, free_sm, demand):
        return int(candidates[np.argmax(free_sm[candidates] - demand)])


class RandomValid(_Greedy):
    """A random host among those that fit."""

    name = "RandomValid"

    def __init__(self, env, seed=0):
        super().__init__(env)
        self.rng = np.random.default_rng(seed)

    def choose_host(self, candidates, free_sm, demand):
        return int(self.rng.choice(candidates))


class PABFD(BestFit):
    """Power-aware best fit decreasing (Beloglazov & Buyya 2012; the EPOBF family adapts it to
    GPUs): the largest jobs first, each on the host where the cluster's power grows least, ties
    broken by BestFit.

    With the simulator's power model (ClusterFactory) the dynamic power of a job (515 W x its
    share of a host's cores, 50 W x its SMs) is the same on every host, so the power added by a
    placement differs only by what it wakes up when idle hardware is off (power-saving mode):
        118 W     if the host has no job
        12.5 W    per pGPU taken from idle: a whole-GPU job takes n idle pGPUs anywhere; a shared
                  job takes none if the partly used pGPUs of the host have room (from the
                  aggregate free SMs, so fragmentation inside pGPUs is ignored), else n
    In always-on mode nothing is woken and it is BestFit on the decreasing order."""

    name = "PABFD"
    HOST_IDLE_W, PGPU_IDLE_W = 118.0, 12.5

    def order(self, obs):
        valid = np.flatnonzero(obs["queue"][:, VALID] > 0)
        q = obs["queue"][valid]
        return valid[np.argsort(-(q[:, GPUS] * q[:, SM]), kind="stable")]

    def added_power(self, cap, k, hosts):
        n, sm, _, whole = cap.demand(k)
        empty = (cap.idle[hosts] >= cap.p - 1e-6) & (cap.free_cpu[hosts] >= 1 - 1e-6)
        if whole:
            woken = np.full(len(hosts), n, float)
        else:
            partial_room = cap.free_sm[hosts] - cap.idle[hosts]
            woken = np.where(partial_room >= n * sm - 1e-6, 0.0, n)
        return self.HOST_IDLE_W * empty + self.PGPU_IDLE_W * woken

    def choose(self, cap, k, candidates):
        n, sm, _, _ = cap.demand(k)
        power = self.added_power(cap, k, candidates)
        left = cap.free_sm[candidates] - n * sm
        return int(candidates[np.lexsort((left, power))[0]])


class WSJFStrandFit(WSJFBestFit):
    """WSJF order, then the host that strands the fewest GPU resources (after Prism, NSDI'25, and
    FGD, ATC'23): a placement that leaves a host with free SMs but less free CPU (or RAM) than the
    smallest visible job needs makes those SMs unusable. Among the hosts that strand least, BestFit.

    stranded(host) = free SMs left on the host after the placement, counted only when the CPU or
    RAM left is below the smallest CPU / RAM demand in the visible queue (0 otherwise)."""

    name = "WSJF-StrandFit"

    def __call__(self, obs):
        valid = obs["queue"][:, VALID] > 0
        res = obs["demand"] if "demand" in obs else np.zeros((len(valid), 2), np.float32)
        self._min_cpu = float(res[valid, 0].min()) if valid.any() else 0.0
        self._min_ram = float(res[valid, 1].min()) if valid.any() else 0.0
        return super().__call__(obs)

    def choose(self, cap, k, candidates):
        n, sm, _, _ = cap.demand(k)
        left_sm = cap.free_sm[candidates] - n * sm
        left_cpu = cap.free_cpu[candidates] - float(cap.res[k, 0])
        left_ram = cap.free_ram[candidates] - float(cap.res[k, 1])
        starved = (left_cpu < self._min_cpu - 1e-6) | (left_ram < self._min_ram - 1e-6)
        stranded = np.where(starved, np.maximum(left_sm, 0.0), 0.0)
        return int(candidates[np.lexsort((left_sm, np.round(stranded, 6)))[0]])


ALL = (FCFS, FirstFit, BestFit, SJFBestFit, PriorityBestFit, WSJFBestFit, WorstFit, RandomValid, PABFD, WSJFStrandFit)
