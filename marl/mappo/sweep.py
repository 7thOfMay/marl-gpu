"""Test-set evaluation over a range of loads, for several checkpoints at once.

    python -m mappo.sweep runs/ftbc_auction/best.pt runs/bc_auction/best.pt --loads 0.8 1.0 1.3 1.6

For each effective load, the same Dec 2017 test slices are used by every
policy; baselines run once per load. Results go to runs/sweep.json, or
runs/<--out> (per load:
the summary, and every policy's per-slice metrics, the MAPPO ones averaged over
the sampling seeds) and a table is printed. The loads are fixed in advance and nothing is tuned on the test set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cloudsim_gym.marl_env import GpuClusterMAEnv

from .evaluate import baseline_results, env_config, run_actor, summarize
from .model import Actor
from .train import RUNS
from .workload import WORKLOADS, make_slices

BASELINES = ("FCFS", "BestFit", "SJF-BestFit", "Priority-BestFit", "WSJF-BestFit", "WorstFit", "RandomValid")
# Reference heuristics for the per-slice win rates: name -> summary key suffix
REFS = {"BestFit": "bestfit", "SJF-BestFit": "sjf", "WSJF-BestFit": "wsjf"}
PER_SLICE = ("score", "score_unweighted", "wait_low", "wait_normal", "wait_high", "avg_jct", "avg_gpu_util",
             "makespan", "rejected")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--loads", type=float, nargs="+", default=[0.8, 1.0, 1.3, 1.6])
    p.add_argument("--slices", type=int, default=20)
    p.add_argument("--seeds", type=int, default=2, help="sampling seeds per slice for the MAPPO actors")
    p.add_argument("--out", default="sweep.json", help="file name in runs/")
    p.add_argument("--workload", choices=WORKLOADS, help="default: the first checkpoint's")
    p.add_argument("--inference-share", type=float)
    args = p.parse_args()

    ckpts = {}
    for path in args.checkpoints:
        ck = torch.load(path, weights_only=False)
        actor = Actor(*ck["dims"]["actor"])
        actor.load_state_dict(ck["actor"])
        actor.eval()
        ckpts[Path(path).parent.name] = (actor, ck["args"])
    first = next(iter(ckpts.values()))[1]
    hosts, cards, hpa = first["hosts"], first["cards"], first["hosts_per_agent"]
    envs = {coord: GpuClusterMAEnv(hosts_per_agent=hpa, seed=0, config=env_config(hosts, cards), coord=coord,
                                   java_opts=("-Xmx256m", "-XX:+UseSerialGC"))
            for coord in {a.get("coord", "claim") for _, a in ckpts.values()}}
    any_env = next(iter(envs.values()))
    workload = args.workload or first.get("workload", "training")
    share = args.inference_share if args.inference_share is not None else first.get("inference_share", 0.3)
    sl = make_slices(workload, hosts * any_env.p, any_env.p, first["hours"], share)

    out = {}
    for load in args.loads:
        slices = sl.fixed(args.slices, load=load)
        results = baseline_results(any_env, slices, names=BASELINES)
        for name, (actor, a) in ckpts.items():
            env = envs[a.get("coord", "claim")]
            results[name] = [run_actor(env, actor, table, seed=1000 * s + i)
                             for i, (table, _) in enumerate(slices) for s in range(args.seeds)]
        summary = summarize(results)
        ref = {b: np.array([r["score"] for r in results[b]]) for b in REFS}
        for name in ckpts:
            scores = np.array([r["score"] for r in results[name]]).reshape(args.slices, args.seeds).mean(axis=1)
            for b, key in REFS.items():
                summary[name][f"wins_vs_{key}"] = float(np.mean(scores < ref[b]))
        per_slice = {}
        for name, runs in results.items():
            k = args.seeds if name in ckpts else 1
            per_slice[name] = {m: np.array([r[m] for r in runs], dtype=float).reshape(args.slices, k).mean(axis=1).tolist()
                               for m in PER_SLICE}
        out[load] = {"summary": summary, "per_slice": per_slice}
        print(f"\neffective load {load}  ({args.slices} {workload} test slices)")
        print(f"{'policy':<17}{'score_s':>9}{'vs BestFit':>12}{'vs WSJF-BF':>12}{'wins/BF':>9}{'wins/WSJF':>11}"
              f"{'unweighted':>11}{'high_s':>8}{'makespan_h':>11}{'util':>7}")
        for name, s in sorted(summary.items(), key=lambda kv: kv[1]["score"]):
            vb = s["score"] / summary["BestFit"]["score"] - 1
            vw = s["score"] / summary["WSJF-BestFit"]["score"] - 1
            wins = f"{s['wins_vs_bestfit']:>9.0%}{s['wins_vs_wsjf']:>11.0%}" if "wins_vs_wsjf" in s else " " * 20
            print(f"{name:<17}{s['score']:>9.0f}{vb:>+12.1%}{vw:>+12.1%}{wins}{s['score_unweighted']:>11.0f}"
                  f"{s['wait_high']:>8.0f}{s['makespan'] / 3600:>11.2f}{s['avg_gpu_util']:>7.3f}", flush=True)
    (RUNS / args.out).write_text(json.dumps(out, indent=1))
    for env in envs.values():
        env.close()


if __name__ == "__main__":
    main()
