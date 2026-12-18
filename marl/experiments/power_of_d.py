"""Decentralized power-of-d coordination on CloudSim, one agent per server, N = 4 ... 256 agents.

Every window, the visible queued jobs are taken in WSJF order (it settles conflicts). Each job asks d
servers drawn at random; each server asked scores the job from its own state and a mean-field context
(the average of the other servers and three global values, as in GpuClusterMAEnv with one host per
agent); the job goes to the best-scoring server that still fits. A server takes at most one new job
per round; a job that loses asks d other servers, for up to `rounds` rounds, then waits for the next
window. No agent sees the whole cluster.

Scorers:
    random-1     one random server (d = 1)
    spread-4     the least loaded of 4 (most free SMs)
    pack-4       the fullest of 4 that fits (fewest free SMs)
    IPPO-4       the per-server actor trained in CloudSim (runs/server_ippo/best.pt)
    MAPPO-4      the report's actor (runs/ftbc_mixed/best.pt)
and, as a centralized reference that sees every server, WSJF-BestFit.

Jobs: the Alibaba 2023 GPU-sharing tasks in share mode (cloudsim_gym.traces.openb), Poisson arrivals
over 4 h at the same offered load per server for every cluster size; idle hosts off and idle pGPUs
gated, as in experiments.sharing.

    python -m experiments.power_of_d --agents 4 8 16 32 64 128 256 --slices 3
    python -m experiments.power_of_d --summary
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from cloudsim_gym.capacity import DURATION, PRIORITY, VALID, Capacity
from experiments.common import CARDS, POWER_MODES, env_config, load_actor, load_results, metrics, paired, \
    save_results, table_of

ACTORS = {"IPPO-4": "runs/server_ippo/best.pt", "MAPPO-4": "runs/ftbc_mixed/best.pt"}
QUEUE = 64
COLUMNS = ("score", "avg_gpu_util", "energy_kwh", "makespan_h", "s_per_decision")


class PowerOfD:
    """A CloudSimGpuEnv policy: decentralized power-of-d placement (see the module docstring)."""

    def __init__(self, env, scorer, d=4, rounds=4, seed=0):
        self.env, self.scorer, self.d, self.rounds = env, scorer, d, rounds
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs):
        env = self.env
        h, k = env.num_hosts, env.queue_size
        actions = np.full(k, env.defer_action, dtype=np.int64)
        q = obs["queue"]
        valid = np.flatnonzero(q[:, VALID] > 0)
        pending = list(valid[np.argsort(q[valid, DURATION] / np.maximum(q[valid, PRIORITY], 1e-9), kind="stable")])
        cap = Capacity(obs, env.pgpus_per_host)
        for _ in range(self.rounds):
            if not pending:
                break
            cand = self.rng.integers(0, h, (len(pending), self.d))
            scores = self.scorer(obs, np.array(pending), cand, self.rng)
            taken, lost = set(), []
            for i, slot in enumerate(pending):
                fits = cap.fits(slot)[cand[i]]
                if not fits.any():
                    lost.append(slot)
                    continue
                host = int(cand[i][np.argmax(np.where(fits, scores[i], -np.inf))])
                if host in taken:           # a higher-priority job took this server in this round
                    lost.append(slot)
                    continue
                taken.add(host)
                actions[slot] = host
                cap.take(slot, host)
            pending = lost
        return actions


def heuristic_scorer(kind):
    def score(obs, slots, cand, rng):
        free_sm = obs["hosts"][:, 0][cand]
        if kind == "pack":
            return -free_sm
        if kind == "spread":
            return free_sm
        return rng.random(cand.shape)
    return score


class ActorScorer:
    """Scores (job, server) pairs with a shared actor, each server seeing its own features and the
    context GpuClusterMAEnv gives a one-host agent: [own features, mean of the other servers, glob]."""

    def __init__(self, actor):
        import torch

        self.actor, self.torch = actor, torch

    def __call__(self, obs, slots, cand, rng):
        torch = self.torch
        hosts, q, stats = obs["hosts"], obs["queue"], obs["stats"]
        h, k = len(hosts), len(q)
        job = np.concatenate([q, (np.arange(k, dtype=np.float32) / k)[:, None]], axis=1)[slots]
        glob = np.array([min(stats[4] / k, 4.0) / 4.0, stats[10], q[:, VALID].mean()], np.float32)
        own = hosts[cand]                                             # (B, d, 5)
        others = (hosts.sum(axis=0) - own) / max(h - 1, 1)
        ctx = np.concatenate([own, others, np.broadcast_to(glob, own.shape[:2] + (3,))], axis=-1)
        a = self.actor
        with torch.no_grad():
            ej = a.job(torch.as_tensor(job, dtype=torch.float32))[:, None].expand(-1, cand.shape[1], -1)
            eh = a.host(torch.as_tensor(own, dtype=torch.float32))
            ec = a.ctx(torch.as_tensor(ctx, dtype=torch.float32))
            return a.pair(torch.cat([ej, eh, ec], dim=-1)).squeeze(-1).numpy()


def policies(ds=None):
    """The report's scorers (d = 4), or with ds the d-sensitivity set: spread-d, pack-d, IPPO-d for each d."""
    if ds:
        out = {}
        ippo = load_actor(ACTORS["IPPO-4"])
        for d in ds:
            out[f"spread-{d}"] = (heuristic_scorer("spread"), d)
            out[f"pack-{d}"] = (heuristic_scorer("pack"), d)
            if ippo is not None:
                out[f"IPPO-{d}"] = (ActorScorer(ippo), d)
        return out
    out = {"random-1": (heuristic_scorer("random"), 1), "spread-4": (heuristic_scorer("spread"), 4),
           "pack-4": (heuristic_scorer("pack"), 4)}
    for name, path in ACTORS.items():
        actor = load_actor(path)
        if actor is not None:
            out[name] = (ActorScorer(actor), 4)
    return out


def run_episode(env, policy, table):
    env.load_jobs(table)
    obs, _ = env.reset()
    done, steps, t0 = False, 0, time.perf_counter()
    while not done:
        obs, _, done, _, info = env.step(policy(obs))
        steps += 1
    stats = info["episode_stats"]
    out = metrics(stats, table)
    out["s_per_decision"] = (time.perf_counter() - t0) / max(steps, 1)
    return out


def run_size(n_agents, slices, load, seed, done=None, save=None, ds=None):
    from cloudsim_gym import CloudSimGpuEnv
    from cloudsim_gym.baselines import WSJFBestFit
    from cloudsim_gym.traces.openb import SharingSlices

    config = env_config(n_agents, CARDS, queueSize=QUEUE, **POWER_MODES["power-saving"])
    env = CloudSimGpuEnv(config=config, java_opts=("-Xmx768m", "-XX:+UseSerialGC"))
    tables = SharingSlices(n_agents * CARDS * 4, gpus_per_host=CARDS * 4).fixed(slices, load, seed)
    scorers = policies(ds)
    names = ["WSJF-BestFit (central)"] + list(scorers)
    out = done or {name: [] for name in names}
    try:
        for i, (share, _, _, info) in enumerate(tables):
            for name in names:
                if len(out.setdefault(name, [])) > i:
                    continue
                if name.startswith("WSJF"):
                    pol = WSJFBestFit(env)
                else:
                    scorer, d = scorers[name]
                    pol = PowerOfD(env, scorer, d=d, seed=seed + i)
                out[name].append(run_episode(env, pol, share))
            if save:
                save(out)
            print(f"  N={n_agents}: slice {i + 1}/{slices} ({info['jobs']} jobs)", flush=True)
    finally:
        env.close()
    return out


def summary(results):
    rng = np.random.default_rng(0)
    for key in sorted(results, key=int):
        cell = results[key]
        print(f"\nN = {key} agents: {len(next(iter(cell.values())))} slices")
        table_of(cell, COLUMNS, rng)
        ref = cell.get("pack-4")
        for name in ("IPPO-4", "MAPPO-4", "spread-4", "random-1"):
            if name in cell and ref:
                n = min(len(cell[name]), len(ref))
                d = paired([r["score"] for r in cell[name][:n]], [r["score"] for r in ref[:n]], rng)
                print(f"    {name:9s} - pack-4: {d['diff']:+8.1f} s, p={d['p']:.3g}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agents", nargs="*", type=int, default=[4, 8, 16, 32, 64, 128, 256])
    p.add_argument("--slices", type=int, default=3)
    p.add_argument("--load", type=float, default=1.1)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--out", default="runs/power_of_d.json")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--d", nargs="*", type=int, default=None,
                   help="d-sensitivity: run spread-d, pack-d and IPPO-d for these d (use another --out)")
    args = p.parse_args(argv)
    results = load_results(args.out)
    if not args.summary:
        for n in args.agents:
            key = str(n)
            def save(cell, key=key):
                results[key] = cell
                save_results(args.out, results)

            results[key] = run_size(n, args.slices, args.load, args.seed, results.get(key), save, args.d)
            save_results(args.out, results)
    summary(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
