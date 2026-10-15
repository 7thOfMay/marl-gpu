"""Evaluates a trained MAPPO actor against the baselines on held-out slices.

    python -m mappo.evaluate runs/mappo/best.pt --slices 20

Every policy runs on the same test slices (Dec 2017, never seen in training).
The MAPPO actor samples its actions with a fixed seed per slice (--decode
sample, the default) or decodes greedily (--decode greedy): an agent claims a
job if its total probability of claiming it beats abstaining, then takes its
most likely host. (A plain argmax over "abstain, host 1, ..., host n" fails:
when several hosts are equally good the claim probability is split among
them, and abstain wins although claiming is more likely overall.)
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from cloudsim_gym.baselines import ALL
from cloudsim_gym.marl_env import GpuClusterMAEnv

from .model import Actor, MultiAgentPolicy
from .workload import EVAL_LOAD, VAL, WORKLOADS, make_slices

MAX_WAIT = 24 * 3600
METRICS = ("score", "score_unweighted", "wait_low", "wait_normal", "wait_high", "avg_wait", "rejected",
           "avg_gpu_weighted_wait", "avg_jct", "avg_gpu_util", "makespan")
PRIORITY_NAMES = {"0.5": "wait_low", "1.0": "wait_normal", "2.0": "wait_high"}


def to_tensors(arrays_list):
    """Stacks a list of per-env array dicts into actor inputs, flattening (env, agent)."""
    job = torch.as_tensor(np.stack([a["job"] for a in arrays_list]))
    hosts = torch.as_tensor(np.stack([a["hosts"] for a in arrays_list]))
    mask = torch.as_tensor(np.stack([a["mask"] for a in arrays_list]))
    ctx = torch.as_tensor(np.stack([a["ctx"] for a in arrays_list]))
    w, g = hosts.shape[:2]
    job_rep = job[:, None].expand(w, g, *job.shape[1:]).reshape(w * g, *job.shape[1:])
    return job_rep, hosts.reshape(w * g, *hosts.shape[2:]), mask.reshape(w * g, *mask.shape[2:]), \
        ctx.reshape(w * g, -1), job


@torch.no_grad()
def run_actor(env: GpuClusterMAEnv, actor: Actor, table, seed=0, greedy=False):
    env.rng = np.random.default_rng(seed)
    arrays, _ = env.reset_arrays(table)
    done = False
    policy = MultiAgentPolicy(actor, env.coord, env.g)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        while not done:
            job, hosts, mask, ctx, _ = to_tensors([arrays])
            dist = policy.dist(job, hosts, mask, ctx)
            a = greedy_actions(dist.probs) if greedy else dist.sample()
            arrays, _, done, info = env.step_arrays(a.view(policy.action_shape(1, env.k)[1:]).numpy())
    return with_score(info["episode_stats"])


def greedy_actions(probs: torch.Tensor) -> torch.Tensor:
    """probs (B, K, Hg+1), abstain last -> claim the best host iff P(claim) > P(abstain)."""
    abstain = probs.shape[-1] - 1
    host = probs[..., :abstain].argmax(-1)
    claim = probs[..., :abstain].sum(-1) > probs[..., abstain]
    return torch.where(claim, host, torch.full_like(host, abstain))


def run_baseline(env: GpuClusterMAEnv, policy_cls, table):
    base = env.base
    base.load_jobs(table)
    policy = policy_cls(base)
    obs, _ = base.reset()
    done = False
    while not done:
        obs, _, done, _, info = base.step(policy(obs))
    return with_score(info["episode_stats"])


def with_score(stats: dict) -> dict:
    """score: priority-weighted mean wait over all jobs, a rejected job (waited > MAX_WAIT) counting
    as MAX_WAIT (computed by the simulator). score_unweighted: the same with every priority 1.
    wait_low/normal/high: mean wait of each priority level (rejected jobs at MAX_WAIT)."""
    total = stats["avg_wait"] * stats["completed"] + stats["rejected"] * MAX_WAIT
    levels = {PRIORITY_NAMES[p]: w for p, w in stats.get("wait_by_priority", {}).items() if p in PRIORITY_NAMES}
    return dict(stats, score=stats["weighted_score"], score_unweighted=total / stats["jobs"],
                **{name: levels.get(name, float("nan")) for name in PRIORITY_NAMES.values()})


def summarize(results: dict) -> dict:
    """results: name -> list of episode stats -> name -> {metric: mean}."""
    return {name: {m: float(np.nanmean([r[m] for r in runs])) for m in METRICS} for name, runs in results.items()}


def baseline_results(env, slices, names=None):
    out = {}
    for cls in ALL:
        if names is None or cls.name in names:
            out[cls.name] = [run_baseline(env, cls, table) for table, _ in slices]
    return out


def print_table(summary: dict, reference: str = "BestFit"):
    ref = summary.get(reference)
    print(f"{'policy':<17}{'score_s':>9}{'unweighted':>11}{'high_s':>8}{'normal_s':>9}{'low_s':>8}{'rejected':>9}"
          f"{'makespan_h':>11}{'util':>7}{'vs ' + reference:>12}")
    for name, s in sorted(summary.items(), key=lambda kv: kv[1]["score"]):
        rel = f"{(s['score'] / ref['score'] - 1) * 100:+.1f}%" if ref else ""
        print(f"{name:<17}{s['score']:>9.0f}{s['score_unweighted']:>11.0f}{s['wait_high']:>8.0f}{s['wait_normal']:>9.0f}"
              f"{s['wait_low']:>8.0f}{s['rejected']:>9.1f}{s['makespan'] / 3600:>11.2f}{s['avg_gpu_util']:>7.3f}{rel:>12}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--slices", type=int, default=20)
    parser.add_argument("--load", type=float, default=EVAL_LOAD, help="effective load of the test slices")
    parser.add_argument("--hosts", type=int, help="override the cluster size (the actor is size-independent)")
    parser.add_argument("--hosts-per-agent", type=int)
    parser.add_argument("--decode", choices=("sample", "greedy"), default="sample")
    parser.add_argument("--period", choices=("val", "test"), default="test")
    parser.add_argument("--workload", choices=WORKLOADS, help="default: the one the checkpoint was trained on")
    parser.add_argument("--inference-share", type=float)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, weights_only=False)
    cfg = ckpt["args"]
    hosts = args.hosts or cfg["hosts"]
    hpa = args.hosts_per_agent or cfg["hosts_per_agent"]
    env = GpuClusterMAEnv(hosts_per_agent=hpa, seed=0, config=env_config(hosts, cfg["cards"]),
                          coord=cfg.get("coord", "claim"))
    actor = Actor(*ckpt["dims"]["actor"])
    actor.load_state_dict(ckpt["actor"])
    actor.eval()

    workload = args.workload or cfg.get("workload", "training")
    share = args.inference_share if args.inference_share is not None else cfg.get("inference_share", 0.3)
    sl = make_slices(workload, hosts * env.p, env.p, cfg["hours"], share)
    slices = sl.fixed(args.slices, load=args.load) if args.period == "test" else         sl.fixed(args.slices, period=VAL, load=args.load, seed=999)
    results = baseline_results(env, slices)
    greedy = args.decode == "greedy"
    results["MAPPO"] = [run_actor(env, actor, table, seed=i, greedy=greedy) for i, (table, _) in enumerate(slices)]
    summary = summarize(results)
    period = f"{workload} test slices" if args.period == "test" else f"{workload} validation slices"
    print(f"{args.slices} {period}, {hosts} hosts x {env.p} pGPUs, {env.g} agents, coord {env.coord}, "
          f"load {args.load}, decode {args.decode}")
    print_table(summary)
    wins = np.mean([m["score"] < b["score"] for m, b in zip(results["MAPPO"], results["BestFit"])])
    wins_sjf = np.mean([m["score"] < b["score"] for m, b in zip(results["MAPPO"], results["SJF-BestFit"])])
    print(f"MAPPO has a lower score than BestFit on {wins:.0%} and than SJF-BestFit on {wins_sjf:.0%} of the slices")
    print(json.dumps(summary, indent=1))
    env.close()


def env_config(hosts: int, cards: int) -> dict:
    return {"numHosts": hosts, "cardsPerHost": cards, "queueSize": 16, "placementWindow": 60,
            "schedulingInterval": 60, "maxDuration": 12 * 3600, "maxWait": MAX_WAIT}


if __name__ == "__main__":
    main()
