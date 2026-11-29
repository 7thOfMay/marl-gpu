"""Step 1 of the advisor's feedback: energy as a criterion beside performance.

Every policy (the baselines and the MAPPO checkpoint of the workload) runs on
the report's test slices (16 hosts x 8 pGPUs, Dec 2017 Philly / mixed with
Alibaba 2025 inference, 4 h, 60 s windows) under two power modes:

    always-on      every host and pGPU powered all the time (the report's setting)
    power-saving   a host with no job is off and an idle pGPU is power-gated

and reports, per (workload, load, mode): the score (priority-weighted mean
wait, s), the energy (kWh, split CPU/GPU), the energy per GPU-hour of work
done, the utilization and the makespan; then MAPPO and BestFit/WorstFit against
WSJF-BestFit on the same slices (paired difference, 95% bootstrap interval,
Wilcoxon p). The energy model is checked by validation.energy.

    python -m experiments.energy --slices 15
    python -m experiments.energy --summary
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from experiments.common import (BASELINES, CARDS, CHECKPOINTS, HOSTS, POWER_MODES, load_actor, load_results,
                                make_env, paired, run_one, save_results, table_of)

COLUMNS = ("score", "energy_kwh", "sla_violation", "esv", "energy_gpu_kwh", "kwh_per_gpu_h", "avg_gpu_util", "makespan_h")


def run_cell(workload, load, mode, n, seed, done=None):
    from mappo.workload import make_slices

    env = make_env()
    actor = load_actor(CHECKPOINTS[workload])
    policies = list(BASELINES) + (["MAPPO"] if actor is not None else [])
    out = done or {}
    for p in policies:  # resumes per policy: a retrained checkpoint reruns only its own rows
        out.setdefault(p, [])
    slices = make_slices(workload, HOSTS * CARDS * 4, CARDS * 4).fixed(n, load=load, seed=seed)
    try:
        for i in range(min(len(out[p]) for p in policies), n):
            table, _ = slices[i]
            for p in (p for p in policies if len(out[p]) == i):
                out[p].append(run_one(env, actor if p == "MAPPO" else p, table, POWER_MODES[mode], seed=i))
            print(f"  {workload}@{load} {mode}: {i + 1}/{n}", flush=True)
    finally:
        env.close()
    return out


def summary(results):
    rng = np.random.default_rng(0)
    for key in sorted(results):
        cell = results[key]
        print(f"\n{key}: {len(next(iter(cell.values())))} slices")
        table_of(cell, COLUMNS, rng)
        ref = "WSJF-BestFit"
        for other in ("MAPPO", "PABFD", "BestFit", "WorstFit"):
            if other not in cell:
                continue
            for metric in ("score", "energy_kwh", "sla_violation", "esv"):
                r = paired([x[metric] for x in cell[other]], [x[metric] for x in cell[ref]], rng)
                print(f"    {other:8s} - {ref} {metric:11s}: {r['diff']:+9.3f} [{r['lo']:+9.3f}, {r['hi']:+9.3f}] "
                      f"lower on {r['wins']:.0%}, p = {r['p']:.2g}")
    # how much power saving saves, per policy
    print("\nEnergy saved by the power-saving mode (same slices, same policy):")
    for key in sorted(results):
        if not key.endswith("always-on"):
            continue
        other = key.replace("always-on", "power-saving")
        if other not in results:
            continue
        for p in results[key]:
            if p not in results[other]:
                continue
            a = np.array([x["energy_kwh"] for x in results[key][p]])
            b = np.array([x["energy_kwh"] for x in results[other][p]])
            m = min(len(a), len(b))
            print(f"  {key.rsplit('|', 1)[0]:16s} {p:14s} {a[:m].mean():8.1f} -> {b[:m].mean():8.1f} kWh "
                  f"({(b[:m] / a[:m] - 1).mean() * 100:+.1f}%)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workloads", nargs="*", default=["training", "mixed"])
    p.add_argument("--loads", nargs="*", type=float, default=[1.3])
    p.add_argument("--modes", nargs="*", default=list(POWER_MODES))
    p.add_argument("--slices", type=int, default=15)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--out", default="runs/energy.json")
    p.add_argument("--summary", action="store_true")
    args = p.parse_args(argv)
    results = load_results(args.out)
    if not args.summary:
        for w in args.workloads:
            for load in args.loads:
                for mode in args.modes:
                    key = f"{w}@{load}|{mode}"
                    have = min(len(results[key].get(p, [])) for p in [*BASELINES, "MAPPO"]) if key in results else 0
                    if have >= args.slices:
                        continue
                    results[key] = run_cell(w, load, mode, args.slices, args.seed, results.get(key))
                    save_results(args.out, results)
    summary(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
