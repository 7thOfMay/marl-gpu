"""Multi-objective reward: waiting time, utilization/makespan and energy in the reward, not only measured.

The environment's reward per window is

    r = -w_wait * wait + w_util * busy pGPUs - w_energy * power (kW per host)

(cloudsim_gym/env.py). Three MAPPO actors are trained with the same recipe (BC from WSJF-BestFit, then
PPO, 16 hosts, mixed workload, power-saving mode so that placement changes the energy) and differ only
in the weights:

    MAPPO-wait       (1, 0, 0)   the report's reward
    MAPPO-balanced   (1, 1, 1)
    MAPPO-energy     (1, 0, 3)

    python -m mappo.train ... --power-mode power-saving --wait-weight 1 --util-weight 1 --energy-weight 1

They run with the baselines on the mixed test slices (load 1.3, power-saving), and every criterion is
compared against MAPPO-wait on the same slices (paired difference, 95% bootstrap interval, Wilcoxon p).

    python -m experiments.multi_objective --slices 15
    python -m experiments.multi_objective --summary
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from experiments.common import (HOSTS, CARDS, POWER_MODES, load_actor, load_results, make_env, paired, run_one,
                                save_results, table_of)

ACTORS = {"MAPPO-wait": "runs/mo_wait/best.pt", "MAPPO-balanced": "runs/mo_balanced/best.pt",
          "MAPPO-energy": "runs/mo_energy/best.pt"}
BASELINES = ("WSJF-BestFit", "BestFit", "PABFD")
COLUMNS = ("score", "avg_gpu_util", "makespan_h", "energy_kwh", "sla_violation")
LOWER_BETTER = {"score": True, "avg_gpu_util": False, "makespan_h": True, "energy_kwh": True, "sla_violation": True}


def run(n, load, seed, done=None, save=None):
    from mappo.workload import make_slices

    env = make_env()
    actors = {name: load_actor(path) for name, path in ACTORS.items()}
    policies = list(BASELINES) + [name for name, a in actors.items() if a is not None]
    out = done or {}
    for p in policies:
        out.setdefault(p, [])
    slices = make_slices("mixed", HOSTS * CARDS * 4, CARDS * 4).fixed(n, load=load, seed=seed)
    try:
        for i in range(min(len(out[p]) for p in policies), n):
            table, _ = slices[i]
            for p in (p for p in policies if len(out[p]) == i):
                out[p].append(run_one(env, actors.get(p) or p, table, POWER_MODES["power-saving"], seed=i))
            if save:
                save(out)
            print(f"  slice {i + 1}/{n}", flush=True)
    finally:
        env.close()
    return out


def summary(cell):
    rng = np.random.default_rng(0)
    print(f"mixed, load 1.3, power-saving: {len(next(iter(cell.values())))} slices")
    table_of(cell, COLUMNS, rng)
    ref = "MAPPO-wait"
    for other in ("MAPPO-balanced", "MAPPO-energy", "WSJF-BestFit"):
        if other not in cell or ref not in cell:
            continue
        for metric in COLUMNS:
            r = paired([x[metric] for x in cell[other]], [x[metric] for x in cell[ref]], rng)
            better = r["wins"] if LOWER_BETTER[metric] else 1 - r["wins"]
            print(f"    {other:14s} - {ref} {metric:13s}: {r['diff']:+9.3f} [{r['lo']:+9.3f}, {r['hi']:+9.3f}] "
                  f"better on {better:.0%}, p = {r['p']:.2g}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--slices", type=int, default=15)
    p.add_argument("--load", type=float, default=1.3)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--out", default="runs/multi_objective.json")
    p.add_argument("--summary", action="store_true")
    args = p.parse_args(argv)
    results = load_results(args.out)
    if not args.summary:
        def save(cell):
            results["cell"] = cell
            save_results(args.out, results)
        results["cell"] = run(args.slices, args.load, args.seed, results.get("cell"), save)
        save_results(args.out, results)
    summary(results["cell"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
