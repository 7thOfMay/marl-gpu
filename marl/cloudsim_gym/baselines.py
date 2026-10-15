"""Baseline schedulers for CloudSimGpuEnv.

Each policy maps an observation to one action per queue slot. Capacity used
within the window is tracked by capacity.Capacity; a placement can still fail
on pGPU fragmentation, in which case the job simply stays queued.
"""

from __future__ import annotations

import numpy as np

from .capacity import DURATION, PRIORITY, VALID, Capacity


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
            n, sm, _, _ = cap.demand(k)
            host = self.choose_host(candidates, cap.free_sm, n * sm)
            actions[k] = host
            cap.take(k, host)
        return actions

    def order(self, obs):
        """Queue slots to consider, in arrival order by default."""
        return np.flatnonzero(obs["queue"][:, VALID] > 0)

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


ALL = (FCFS, FirstFit, BestFit, SJFBestFit, PriorityBestFit, WSJFBestFit, WorstFit, RandomValid)
