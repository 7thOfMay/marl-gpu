"""Records one test episode step by step, for the run-detail dashboard (D3).

    python -m dashboard.trace_run runs/ftbc_auction/best.pt --load 1.3

Runs the MAPPO actor and BestFit on the same Dec 2017 test slice (by default
the one of the 20 test slices where BestFit waits longest, i.e. the most
congested one) and writes, per decision window: the clock, every host's SM
use, the queue length, GPU utilization and every decision (job size, time
waited so far, whether it fitted some host, chosen host or wait). Output: runs/trace.json.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from cloudsim_gym.baselines import BestFit
from cloudsim_gym.capacity import DURATION, GPUS, VALID, WAIT
from cloudsim_gym.marl_env import GpuClusterMAEnv
from mappo.evaluate import env_config, run_baseline, to_tensors
from mappo.model import Actor, MultiAgentPolicy
from mappo.train import RUNS
from mappo.workload import make_slices


def record(env: GpuClusterMAEnv, table, decide) -> dict:
    """decide(obs) -> CloudSimGpuEnv actions; returns the episode's time series."""
    base = env.base
    base.load_jobs(table)
    obs, info = base.reset()
    env._obs = obs
    steps, done = [], False
    while not done:
        actions = decide(obs)
        q = obs["queue"]
        decisions = [{"gpus": int(round(q[k, GPUS] * base.pgpus_per_host)),
                      "duration_s": float(q[k, DURATION] * base.config["maxDuration"]),
                      "waited_s": float(q[k, WAIT] * base.config["maxWait"]),
                      "fits": bool(obs["mask"][k].any()),
                      "host": int(actions[k]) if actions[k] < base.num_hosts else None}
                     for k in np.flatnonzero(q[:, VALID] > 0)]
        steps.append({"t": info["clock"], "queue": int(info["queue_len"]), "util": round(info["gpu_util"], 4),
                      "host_use": np.round(1 - obs["hosts"][:, 0], 3).tolist(), "decisions": decisions})
        obs, _, done, _, info = base.step(actions)
        env._obs = obs
    return {"steps": steps, "stats": info["episode_stats"]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--load", type=float, default=1.3)
    p.add_argument("--slices", type=int, default=20)
    p.add_argument("--slice", type=int, help="test slice index; default: the most congested for BestFit")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="trace.json", help="file name in runs/")
    args = p.parse_args()

    ck = torch.load(args.checkpoint, weights_only=False)
    a = ck["args"]
    actor = Actor(*ck["dims"]["actor"])
    actor.load_state_dict(ck["actor"])
    actor.eval()
    cfg = env_config(a["hosts"], a["cards"])
    env = GpuClusterMAEnv(hosts_per_agent=a["hosts_per_agent"], seed=args.seed, config=cfg,
                          coord=a.get("coord", "claim"), java_opts=("-Xmx256m", "-XX:+UseSerialGC"))
    slices = make_slices(a.get("workload", "training"), a["hosts"] * env.p, env.p, a["hours"],
                         a.get("inference_share", 0.3)).fixed(
        args.slices, load=args.load)
    if args.slice is None:
        waits = [run_baseline(env, BestFit, table)["score"] for table, _ in slices]
        args.slice = int(np.argmax(waits))
    table, info = slices[args.slice]

    policy = MultiAgentPolicy(actor, env.coord, env.g)

    @torch.no_grad()
    def mappo(obs):
        job, hosts, mask, ctx, _ = to_tensors([env._arrays()])
        act = policy.dist(job, hosts, mask, ctx).sample().view(policy.action_shape(1, env.k)[1:]).numpy()
        return env.coordinate(act) if env.coord == "claim" else env.coordinate_auction(act)

    torch.manual_seed(args.seed)
    env.rng = np.random.default_rng(args.seed)
    out = {"load": args.load, "slice": args.slice, "first_submit": info["first_submit"], "jobs": int(len(table)),
           "gpus_per_job": {str(int(g)): int(n) for g, n in zip(*np.unique(table[:, 1], return_counts=True))},
           "inference_jobs": int(info.get("inference_jobs", 0)), "workload": a.get("workload", "training"), "hosts": a["hosts"], "pgpus_per_host": env.p,
           "groups": env.g, "hosts_per_agent": env.hg, "window_s": cfg["placementWindow"],
           "runs": {"MAPPO": record(env, table, mappo), "BestFit": record(env, table, BestFit(env.base))}}
    (RUNS / args.out).write_text(json.dumps(out))
    for name, r in out["runs"].items():
        s = r["stats"]
        print(f"{name}: {len(r['steps'])} steps, avg_wait {s['avg_wait']:.0f}s, util {s['avg_gpu_util']:.3f}")
    env.close()


if __name__ == "__main__":
    main()
