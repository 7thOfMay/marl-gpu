"""Multi-agent view of CloudSimGpuEnv: one agent per group of hosts.

Every placement window, each agent sees its own hosts, the shared queue (top K
jobs) and a summary of the other groups. Two coordination schemes:

coord="claim"    each agent answers, per queue slot, one of its hosts or
                 "abstain"; actions (G, K). The coordinator walks the queue in
                 arrival order and gives a job to one of its claimants (random
                 order) whose host still has room; unclaimed jobs wait.
coord="auction"  each agent scores its own hosts for each job (its bids); the
                 bids of all agents and a "wait" score form one distribution per
                 job over every host + wait, and one choice is drawn from it;
                 actions (K,), a global host index or H for wait. Only the bids
                 leave an agent, and a job never gets several or no claimants
                 by accident: agents cannot tell, from their local view, which
                 of them should take a job that fits in several groups, so with
                 "claim" they end up claiming at random.

All agents share one reward: minus the waiting time accrued in the window,
each waiting job weighted by its priority.

PettingZoo ParallelEnv API (reset/step with dicts keyed by agent), plus
reset_arrays/step_arrays that return stacked numpy arrays for the trainer:

    job    (K, 8)        queue features (priority included) + slot position k/K
    hosts  (G, Hg, 5)    each agent's hosts
    mask   (G, K, Hg)    1 if slot k fits on the agent's host now
    ctx    (G, C)        own-group mean, other-groups mean, global scalars
    state_hosts (H, 5)   every host (centralized critic)
    state_glob  (S,)     global scalars + histogram of idle pGPUs per host
    teacher     (G, K) or (K,)  only with teacher=<baseline name>: that heuristic's
                         decision as an action of the coord scheme (for imitation)
"""

from __future__ import annotations

import functools

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from .capacity import VALID, Capacity
from .env import HOST_FEATURES, JOB_FEATURES, CloudSimGpuEnv

JOB_DIM = JOB_FEATURES + 1


class GpuClusterMAEnv(ParallelEnv):
    metadata = {"name": "gpu_cluster_v0", "render_modes": []}

    def __init__(self, hosts_per_agent: int = 4, seed: int | None = None, teacher: str | None = None,
                 coord: str = "claim", **env_kwargs):
        if coord not in ("claim", "auction"):
            raise ValueError(f"unknown coord {coord!r}")
        self.coord = coord
        self.base = CloudSimGpuEnv(**env_kwargs)
        h, self.k = self.base.num_hosts, self.base.queue_size
        if h % hosts_per_agent:
            raise ValueError(f"{h} hosts cannot be split into groups of {hosts_per_agent}")
        self.hg = hosts_per_agent
        self.g = h // hosts_per_agent
        self.p = self.base.pgpus_per_host
        self.possible_agents = [f"group_{i}" for i in range(self.g)]
        self.agents = []
        self.rng = np.random.default_rng(seed)
        self.ctx_dim = 2 * HOST_FEATURES + 3
        self.state_dim = 3 + self.p + 1
        self.abstain = self.hg
        self._obs = None
        self.teacher = None
        if teacher is not None:
            from .baselines import ALL
            self.teacher = next(c for c in ALL if c.name == teacher)(self.base)

    # ---------------------------------------------------------- PettingZoo

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        return spaces.Dict({
            "job": spaces.Box(0.0, np.inf, (self.k, JOB_DIM), np.float32),
            "hosts": spaces.Box(0.0, np.inf, (self.hg, HOST_FEATURES), np.float32),
            "mask": spaces.MultiBinary((self.k, self.hg)),
            "ctx": spaces.Box(0.0, np.inf, (self.ctx_dim,), np.float32),
        })

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return spaces.MultiDiscrete([self.hg + 1] * self.k)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        arrays, info = self.reset_arrays((options or {}).get("jobs"))
        return self._per_agent(arrays), {a: info for a in self.agents}

    def step(self, actions):
        stacked = np.stack([np.asarray(actions[a]) for a in self.possible_agents])
        arrays, reward, done, info = self.step_arrays(stacked)
        obs = self._per_agent(arrays)
        rewards = {a: reward for a in self.agents}
        terms = {a: done for a in self.agents}
        truncs = {a: False for a in self.agents}
        infos = {a: info for a in self.agents}
        if done:
            self.agents = []
        return obs, rewards, terms, truncs, infos

    def state(self):
        return np.concatenate([self._obs["hosts"].ravel(), self._arrays()["state_glob"]])

    def close(self):
        self.base.close()

    # -------------------------------------------------------------- arrays

    def reset_arrays(self, jobs: np.ndarray | None = None):
        if jobs is not None:
            self.base.load_jobs(jobs)
        self._obs, info = self.base.reset()
        self.agents = list(self.possible_agents)
        return self._arrays(), info

    def step_arrays(self, actions: np.ndarray):
        """claim: (G, K) local host index or self.abstain; auction: (K,) global host or H (wait)."""
        java = self.coordinate(actions) if self.coord == "claim" else self.coordinate_auction(actions)
        self._obs, reward, done, _, info = self.base.step(java)
        return self._arrays(), reward, done, info

    def coordinate(self, actions: np.ndarray) -> np.ndarray:
        """Turns the agents' claims into one host (or defer) per queue slot."""
        java = np.full(self.k, self.base.defer_action, dtype=np.int64)
        cap = Capacity(self._obs, self.p)
        for k in np.flatnonzero(self._obs["queue"][:, VALID] > 0):
            claimants = np.flatnonzero(actions[:, k] < self.hg)
            if claimants.size == 0:
                continue
            fits = cap.fits(k)
            for g in self.rng.permutation(claimants):
                host = g * self.hg + int(actions[g, k])
                if fits[host]:
                    java[k] = host
                    cap.take(k, host)
                    break
        return java

    def coordinate_auction(self, actions: np.ndarray) -> np.ndarray:
        """One global host or wait (H) per queue slot; placed in queue order if it still fits."""
        java = np.full(self.k, self.base.defer_action, dtype=np.int64)
        cap = Capacity(self._obs, self.p)
        h = self.base.num_hosts
        for k in np.flatnonzero(self._obs["queue"][:, VALID] > 0):
            host = int(actions[k])
            if host < h and cap.fits(k)[host]:
                java[k] = host
                cap.take(k, host)
        return java

    def _arrays(self) -> dict:
        obs, g, hg, k = self._obs, self.g, self.hg, self.k
        hosts = obs["hosts"].reshape(g, hg, HOST_FEATURES)
        mask = obs["mask"].reshape(k, g, hg).transpose(1, 0, 2).astype(np.float32)
        job = np.concatenate([obs["queue"], (np.arange(k, dtype=np.float32) / k)[:, None]], axis=1)

        stats = obs["stats"]
        queue_len = stats[4]
        glob = np.array([min(queue_len / k, 4.0) / 4.0, stats[10], obs["queue"][:, VALID].mean()], np.float32)

        group_mean = hosts.mean(axis=1)
        others = ((group_mean.sum(axis=0, keepdims=True) - group_mean) / max(g - 1, 1)) if g > 1 \
            else np.zeros_like(group_mean)
        ctx = np.concatenate([group_mean, others, np.repeat(glob[None], g, axis=0)], axis=1)

        idle = np.rint(obs["hosts"][:, 2] * self.p).astype(int)
        hist = np.bincount(np.clip(idle, 0, self.p), minlength=self.p + 1) / len(idle)
        state_glob = np.concatenate([glob, hist]).astype(np.float32)
        return {
            "job": job.astype(np.float32),
            "hosts": hosts.astype(np.float32),
            "mask": mask,
            "ctx": ctx.astype(np.float32),
            "state_hosts": obs["hosts"].astype(np.float32),
            "state_glob": state_glob,
            **({"teacher": self.teacher_actions(self.teacher(obs))} if self.teacher else {}),
        }

    def teacher_actions(self, java_actions) -> np.ndarray:
        """(K,) host or defer from a CloudSimGpuEnv policy -> an action of the coord scheme.
        claim: (G, K), the agent owning the host claims the job on it, the others abstain.
        auction: (K,), the host or H. Either way the coordinator reproduces the placements."""
        h = self.base.num_hosts
        if self.coord == "auction":
            return np.where((java_actions >= 0) & (java_actions < h), java_actions, h).astype(np.int64)
        agents = np.full((self.g, self.k), self.abstain, dtype=np.int64)
        for k, host in enumerate(java_actions):
            if 0 <= host < h:
                agents[host // self.hg, k] = host % self.hg
        return agents

    def _per_agent(self, arrays: dict) -> dict:
        return {
            a: {"job": arrays["job"], "hosts": arrays["hosts"][i], "mask": arrays["mask"][i].astype(np.int8),
                "ctx": arrays["ctx"][i]}
            for i, a in enumerate(self.possible_agents)
        }
