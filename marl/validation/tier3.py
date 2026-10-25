"""Tier 3 of the validation ladder: the report's experiments, with statistics.

Tiers 0-2 check the simulator and measure the distance to the optimum on small
clusters. This tier reruns the report's own setting (16 hosts x 8 pGPUs, 4
agents of 4 hosts, auction, 4-hour test slices from Dec 2017 / the last week of
the Alibaba 2025 trace, queue of 16, 60 s windows) on many more slices than
the report's 20, and says how sure each conclusion is:

  - every policy's mean score (priority-weighted mean wait, s) with a 95%
    bootstrap confidence interval over slices;
  - MAPPO against WSJF-BestFit, SJF-BestFit and BestFit on the same slices:
    the mean paired difference with its 95% bootstrap interval, the share of
    slices MAPPO wins, and the Wilcoxon signed-rank test (two-sided);
  - the report's conclusions restated as hypotheses and marked CONFIRMED or
    NOT CONFIRMED at the 5% level.

Each (workload, load) cell is stored in --out as soon as it is done, and cells
already there are skipped, so a long run can be split:

    python -m validation.tier3 --workloads training --loads 1.0 1.3 1.6 --slices 60
    python -m validation.tier3 --workloads mixed inference --loads 1.0 1.3 1.6 --slices 60
    python -m validation.tier3 --summary          # tables and hypotheses from --out only
    python -m validation.tier3 --budget 30        # at most 30 slices per call; call again to resume

The slices are drawn at random start times from a 20-day (Philly) or 7-day
(Alibaba) test period, so some overlap in time; the intervals treat them as
independent, which makes them somewhat optimistic.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HOSTS, CARDS, HOSTS_PER_AGENT = 16, 2, 4
LEARNED = {"training": ("MAPPO=runs/ftbc_prio/best.pt", "BC=runs/bc_prio/best.pt"),
           "mixed": ("MAPPO=runs/ftbc_mixed/best.pt", "BC=runs/bc_mixed/best.pt"),
           "inference": ("MAPPO=runs/ftbc_mixed/best.pt", "BC=runs/bc_mixed/best.pt")}
COMPARE = ("WSJF-BestFit", "SJF-BestFit", "BestFit")
METRICS = ("score", "avg_gpu_util", "makespan", "rejected")


def run_cell(workload, load, n, seed, done=None, budget=None):
    """Every policy on test slices len(done)..n-1 of one (workload, load), at most `budget` of them,
    appended to done: name -> list of per-slice metrics."""
    import torch

    from cloudsim_gym.baselines import ALL
    from cloudsim_gym.marl_env import GpuClusterMAEnv
    from mappo.evaluate import env_config, run_actor, run_baseline
    from mappo.model import Actor
    from mappo.workload import make_slices

    env = GpuClusterMAEnv(hosts_per_agent=HOSTS_PER_AGENT, seed=0, config=env_config(HOSTS, CARDS), coord="auction",
                          java_opts=("-Xmx384m", "-XX:+UseSerialGC"))
    actors = {}
    for spec in LEARNED[workload]:
        name, _, path = spec.partition("=")
        if Path(path).exists():
            ckpt = torch.load(path, weights_only=False)
            actor = Actor(*ckpt["dims"]["actor"])
            actor.load_state_dict(ckpt["actor"])
            actor.eval()
            actors[name] = actor
        else:
            print(f"(skipping {spec}: no such checkpoint)")
    slices = make_slices(workload, HOSTS * CARDS * 4, CARDS * 4).fixed(n, load=load, seed=seed)
    out = done or ({cls.name: [] for cls in ALL} | {name: [] for name in actors})
    first = len(next(iter(out.values())))
    last = n if budget is None else min(n, first + budget)
    try:
        for i in range(first, last):
            table, _ = slices[i]
            for cls in ALL:
                out[cls.name].append(pick(run_baseline(env, cls, table)))
            for name, actor in actors.items():
                out[name].append(pick(run_actor(env, actor, table, seed=i)))
            if (i + 1) % 10 == 0:
                print(f"  {workload} load {load}: {i + 1}/{n} slices", flush=True)
    finally:
        env.close()
    return out


def pick(stats):
    return {m: float(stats[m]) for m in METRICS}


# ------------------------------------------------------------- statistics

def bootstrap_ci(x, rng, reps=10000):
    x = np.asarray(x, float)
    means = x[rng.integers(0, len(x), (reps, len(x)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilcoxon_p(a, b):
    from scipy.stats import wilcoxon

    d = np.asarray(a) - np.asarray(b)
    if np.allclose(d, 0):
        return 1.0
    return float(wilcoxon(a, b, zero_method="zsplit").pvalue)


def paired(a, b, rng):
    d = np.asarray(a) - np.asarray(b)
    lo, hi = bootstrap_ci(d, rng)
    return {"diff": float(d.mean()), "lo": lo, "hi": hi, "wins": float(np.mean(d < 0)), "p": wilcoxon_p(a, b)}


def cell_tables(key, cell, rng):
    scores = {name: [r["score"] for r in rows] for name, rows in cell.items()}
    n = len(next(iter(scores.values())))
    print(f"\n{key}: {n} slices")
    print(f"  {'policy':17s} {'score_s':>9s} {'95% CI':>17s} {'util':>6s} {'makespan_h':>11s} {'rejected':>9s}")
    for name in sorted(scores, key=lambda k: np.mean(scores[k])):
        lo, hi = bootstrap_ci(scores[name], rng)
        util = np.mean([r["avg_gpu_util"] for r in cell[name]])
        mk = np.mean([r["makespan"] for r in cell[name]]) / 3600
        rej = np.mean([r["rejected"] for r in cell[name]])
        print(f"  {name:17s} {np.mean(scores[name]):9.0f} [{lo:7.0f}, {hi:7.0f}] {util:6.3f} {mk:11.2f} {rej:9.2f}")
    if "MAPPO" in scores:
        print(f"  MAPPO - other (s), paired:  {'mean':>7s} {'95% CI':>17s} {'MAPPO wins':>11s} {'Wilcoxon p':>11s}")
        for other in COMPARE + ("BC",):
            if other in scores:
                r = paired(scores["MAPPO"], scores[other], rng)
                print(f"    vs {other:22s} {r['diff']:+7.0f} [{r['lo']:+7.0f}, {r['hi']:+7.0f}] {r['wins']:11.0%} "
                      f"{r['p']:11.2g}")


def hypotheses(results, rng):
    """The report's conclusions as tests on the stored cells."""
    lines = []

    def scores(cell, name):
        return [r["score"] for r in cell[name]]

    def verdict(ok, text):
        lines.append(f"[{'CONFIRMED' if ok else 'NOT CONFIRMED'}] {text}")

    for key, cell in sorted(results.items()):
        workload, load = key.split("@")
        if "MAPPO" not in cell:
            continue
        m = scores(cell, "MAPPO")
        if workload == "training":
            r = paired(m, scores(cell, "WSJF-BestFit"), rng)
            verdict(r["lo"] > 0 and r["p"] < 0.05,
                    f"{key} | MAPPO is worse than WSJF-BestFit: {r['diff']:+.0f} s [{r['lo']:+.0f}, {r['hi']:+.0f}], "
                    f"p = {r['p']:.2g}")
        if workload == "inference":
            same = ["FCFS", "BestFit", "WorstFit", "Priority-BestFit"]
            identical = all(np.allclose(scores(cell, a), scores(cell, "FCFS")) for a in same)
            verdict(identical, f"{key} | FCFS, BestFit, WorstFit and Priority-BestFit give identical scores on every "
                               f"slice (1-GPU jobs, one priority: only the queue order matters)")
            verdict(np.allclose(scores(cell, "SJF-BestFit"), scores(cell, "WSJF-BestFit")),
                    f"{key} | SJF-BestFit = WSJF-BestFit on every slice (one priority level)")
            lo_side = paired(m, scores(cell, "SJF-BestFit"), rng)
            hi_side = paired(m, scores(cell, "BestFit"), rng)
            verdict(lo_side["lo"] > 0 and hi_side["hi"] < 0,
                    f"{key} | MAPPO lies between SJF-BestFit and BestFit: {lo_side['diff']:+.0f} s vs SJF "
                    f"[{lo_side['lo']:+.0f}, {lo_side['hi']:+.0f}], {hi_side['diff']:+.0f} s vs BestFit "
                    f"[{hi_side['lo']:+.0f}, {hi_side['hi']:+.0f}]")
        if workload == "mixed":
            r = paired(m, scores(cell, "BestFit"), rng)
            verdict(r["hi"] < 0 and r["p"] < 0.05,
                    f"{key} | MAPPO is better than BestFit: {r['diff']:+.0f} s [{r['lo']:+.0f}, {r['hi']:+.0f}], "
                    f"p = {r['p']:.2g}, wins {r['wins']:.0%}")
            r = paired(m, scores(cell, "WSJF-BestFit"), rng)
            verdict(r["hi"] < 0 and r["p"] < 0.05,
                    f"{key} | MAPPO is better than WSJF-BestFit: {r['diff']:+.0f} s [{r['lo']:+.0f}, {r['hi']:+.0f}], "
                    f"p = {r['p']:.2g}, wins {r['wins']:.0%}")
            util = paired([x["avg_gpu_util"] for x in cell["MAPPO"]], [x["avg_gpu_util"] for x in cell["BestFit"]],
                          rng)
            verdict(util["hi"] < 0, f"{key} | MAPPO has a lower GPU utilization than BestFit: "
                                    f"{util['diff']:+.3f} [{util['lo']:+.3f}, {util['hi']:+.3f}]")
    return lines


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workloads", nargs="*", default=["training", "mixed", "inference"],
                   choices=["training", "mixed", "inference"])
    p.add_argument("--loads", nargs="*", type=float, default=[1.0, 1.3, 1.6])
    p.add_argument("--slices", type=int, default=60)
    p.add_argument("--seed", type=int, default=12345, help="seed of the test slices (12345: the report's)")
    p.add_argument("--out", default="runs/tier3.json")
    p.add_argument("--summary", action="store_true", help="only print the tables and hypotheses of --out")
    p.add_argument("--budget", type=int, help="run at most this many slices in this call, then stop (resume later)")
    args = p.parse_args(argv)

    out = Path(args.out)
    results = json.loads(out.read_text()) if out.exists() else {}
    if not args.summary:
        budget = args.budget
        for workload in args.workloads:
            for load in args.loads:
                key = f"{workload}@{load}"
                have = len(next(iter(results[key].values()))) if key in results else 0
                if have >= args.slices or budget == 0:
                    continue
                results[key] = run_cell(workload, load, args.slices, args.seed, results.get(key), budget)
                if budget is not None:
                    budget -= len(next(iter(results[key].values()))) - have
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(results))

    rng = np.random.default_rng(0)
    for key in sorted(results):
        cell_tables(key, results[key], rng)
    print()
    for line in hypotheses(results, rng):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
