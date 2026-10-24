"""Tier 2 of the validation ladder: Philly slices of 50-200 jobs against CP-SAT.

8 hosts x 8 pGPUs (2 A16 cards per host), the report's environment settings
(60 s windows, a queue of 16, 1 s CPU phase, durations capped at 12 h), jobs
from the December test period: the first N jobs of a slice, their arrivals
rescaled to an effective load of 1.0 (see mappo/workload.py). CP-SAT starts
from the best policy's schedule and runs under a time limit, so it returns a
schedule and a proven lower bound; on these sizes it does not always close the
gap, and the ratios are reported against both.

The policies run twice. With the whole queue visible they search the same
schedule space as the optimum, so the ratio measures the policy (and the cost
of not knowing the future). With the report's queue of 16 slots, jobs beyond
the 16th wait even when GPUs are free; the difference is the cost of that limit.

Checks, one [PASS]/[FAIL] line each:
  1. Every policy's simulated schedule (both queue sizes) is feasible in the grid model, and its
     measured waits equal the model's (the timing model at Philly scale, with
     the CPU phase and 60 s windows).
  2. No policy is below the lower bound.
  3. CP-SAT is no worse than the schedule it was given.
  4. CP-SAT's schedule, replayed in the simulator (whole queue visible), gives
     the waits the model promised.
  5. With the whole queue visible, a greedy policy that skips jobs which do
     not fit (all but FCFS) never leaves a job waiting at a window where some
     host still had room for it after that window's placements. Whatever gap
     remains to the optimum is then the price of not knowing the future (the
     optimum holds GPUs back for jobs that have not arrived yet), not a missed
     placement.

Learned policies (--checkpoints, default the report's MAPPO and BC actors when
present) run with 2 agents of 4 hosts, as in training, once per sampling seed,
and go through checks 1 and 2. Check 5 does not apply to them (a learned policy
may defer on purpose); the number of such jobs is printed instead.

    python -m validation.tier2 --sizes 50 100 200 --time-limit 120
    python -m validation.tier2 --sizes 200 --slices 3 4      # some slices only; merged into --out
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from cloudsim_gym import CloudSimGpuEnv
from cloudsim_gym.baselines import ALL
from cloudsim_gym.instances import cluster_config
from mappo.workload import EVAL_LOAD, TEST, PhillySlices
from validation.learned import DEFAULT_CHECKPOINTS, TRAINING_SCALE, load_all
from validation.optimum import GridInstance, simulated_schedule, solve_cpsat
from validation.tier0 import TOL
from validation.tier1 import replay, run_policy

HOSTS = 8
GPUS = 8
MAX_DURATION = 12 * 3600
# The report's settings (mappo/evaluate.py); a rejection (wait > 24 h) would fail check 1
CONFIG = {**cluster_config(HOSTS, GPUS), "queueSize": 16, "placementWindow": 60, "schedulingInterval": 60,
          "cpuSeconds": 1, **TRAINING_SCALE, "quiet": 1}
HOSTS_PER_AGENT = 4


def make_tables(sizes, slices, seed, load=EVAL_LOAD):
    """Tables of each size: the first N jobs of a 12 h test slice, rescaled to the given load.

    Each (size, slice) has its own random stream, so a slice is the same whichever others are run.
    """
    source = PhillySlices(HOSTS * GPUS, GPUS, hours=12, max_duration=MAX_DURATION, min_jobs=max(sizes))
    out = []
    for n in sizes:
        for s in slices:
            rng = np.random.default_rng([seed, n, s])
            table, info = source.sample(rng, TEST, load)
            table, info = source._stretch(table[:n], info, load)
            table[:, 0] -= table[0, 0]
            out.append((n, s, table, info))
    return out


def missed_placements(inst, k, host):
    """Jobs that waited at a window where some host had room for them, given the final schedule."""
    q, g = inst.occupancy, inst.gpus
    load = np.zeros((inst.hosts, int((k + q).max()) + 1), dtype=int)
    for j in range(inst.n):
        load[host[j], k[j]:k[j] + q[j]] += g[j]
    return [j for j in range(inst.n)
            if any((load[:, t] + g[j] <= inst.gpus_per_host).any() for t in range(inst.earliest[j], k[j]))]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 200])
    p.add_argument("--slices", type=int, nargs="+", default=list(range(5)), help="slice numbers to run")
    p.add_argument("--time-limit", type=float, default=120, help="CP-SAT seconds per instance")
    p.add_argument("--workers", type=int, default=4, help="CP-SAT threads")
    p.add_argument("--load", type=float, default=EVAL_LOAD, help="effective load of each slice")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/tier2.json", help="rows are merged into this file by (jobs, slice)")
    p.add_argument("--checkpoints", nargs="*", default=list(DEFAULT_CHECKPOINTS), help="NAME=path of learned actors")
    p.add_argument("--policy-seeds", type=int, default=2, help="sampling seeds per learned policy")
    args = p.parse_args(argv)

    configs = {"full": {**CONFIG, "queueSize": max(args.sizes)}, "q16": CONFIG}
    envs = {q: CloudSimGpuEnv(config=c) for q, c in configs.items()}
    learned = {q: load_all(args.checkpoints, c, HOSTS_PER_AGENT) for q, c in configs.items()}
    # queue size -> name -> (function(table, seed) -> (waits, placements), seeds)
    runners = {q: {**{policy.name: ((lambda t, s, env=env, cls=policy: run_policy(env, cls, t)), [0])
                      for policy in ALL},
                   **{lp.name: (lp.run, list(range(args.policy_seeds))) for lp in learned[q]}}
               for q, env in envs.items()}
    baseline_names = {policy.name for policy in ALL}
    failures = checks = 0
    out = Path(args.out)
    rows = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []

    def report(ok, text):
        nonlocal failures, checks
        checks += 1
        failures += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {text}", flush=True)

    try:
        for n, s, table, info in make_tables(args.sizes, args.slices, args.seed, args.load):
            inst = GridInstance.from_table(table, HOSTS, GPUS, CONFIG)
            tag = f"{n} jobs, slice {s}"
            scores = {q: {} for q in envs}
            schedules, scores_by_label = {}, {}
            for q in envs:
                for name, (run, seeds) in runners[q].items():
                    got = []
                    for seed in seeds:
                        label = name if len(seeds) == 1 else f"{name} seed {seed}"
                        waits, placements = run(table, seed)
                        k, host = simulated_schedule(placements, n, inst.window, inst.tau0)
                        errors = ["never placed"] if (k < 0).any() else inst.check(k, host)
                        same = not errors and np.allclose(waits, inst.waits(k), atol=TOL)
                        report(same, f"{tag} | {q} | {label} | schedule feasible in the model, waits = model waits"
                                     + ("" if same else f" | {errors[:3]} max diff "
                                                        f"{np.abs(waits - inst.waits(k)).max():.2f}"))
                        got.append(float((inst.weight * waits).sum() / inst.weight.sum()))
                        schedules[q, label] = (k, host)
                        scores_by_label[q, label] = got[-1]
                        if q == "full" and name != "FCFS" and not errors:
                            missed = missed_placements(inst, k, host)
                            if name in baseline_names:
                                report(not missed, f"{tag} | {q} | {label} | no job waits while a host has room"
                                                   + ("" if not missed else f" | jobs {missed[:5]}"))
                            else:
                                print(f"       {tag} | {q} | {label} | {len(missed)}/{n} jobs waited while a host "
                                      f"had room", flush=True)
                    scores[q][name] = float(np.mean(got))

            best = min(schedules, key=scores_by_label.get)
            best_score = scores_by_label[best]
            cp = solve_cpsat(inst, time_limit=args.time_limit, workers=args.workers, hint=schedules[best])
            report(cp.score <= best_score + TOL, f"{tag} | CP-SAT {cp.score:.1f} <= best policy "
                                                 f"({best[1]}, {best[0]}) {best_score:.1f}")
            waits, invalid = replay(envs["full"], inst, table, cp.start, cp.host)
            same = invalid == 0 and np.allclose(waits, inst.waits(cp.start), atol=TOL)
            report(same, f"{tag} | CP-SAT schedule replayed in the simulator: score "
                         f"{(inst.weight * waits).sum() / inst.weight.sum():.1f}, {invalid} invalid actions")
            for (q, label), got in scores_by_label.items():
                report(got >= cp.bound - TOL, f"{tag} | {q} | {label} | score {got:.1f} >= lower bound "
                                              f"{cp.bound:.1f}")
            gap = (cp.score - cp.bound) / cp.score if cp.score > 0 else 0.0
            print(f"       {tag} | load {info['load']:.2f} | CP-SAT {cp.score:.1f} s, bound {cp.bound:.1f} s, "
                  f"{'optimal' if cp.optimal else f'gap {gap:.1%}'} in {cp.seconds:.0f} s", flush=True)
            rows = [r for r in rows if (r["jobs"], r["slice"]) != (n, s)]
            rows.append({"jobs": n, "slice": s, "load": info["load"], "cpsat": cp.score, "bound": cp.bound,
                         "optimal": cp.optimal, "solver_s": cp.seconds, "scores": scores})
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(sorted(rows, key=lambda r: (r["jobs"], r["slice"])), indent=1),
                           encoding="utf-8")
    finally:
        for env in envs.values():
            env.close()
        for lps in learned.values():
            for lp in lps:
                lp.close()

    summarize(rows)
    print(f"{checks - failures}/{checks} checks passed. Rows in {args.out}.")
    return 1 if failures else 0


def summarize(rows):
    """Ratio tables over every row of the results file."""
    sizes = sorted({r["jobs"] for r in rows})
    for q, title in (("full", "whole queue visible"), ("q16", "queue of 16, the report's setting")):
        print()
        print(f"Score / CP-SAT best schedule, {title}; mean over slices (in brackets: score / lower bound, "
              f"an upper bound on the ratio to the optimum):")
        names = sorted(rows[0]["scores"][q], key=lambda nm: np.mean([r["scores"][q][nm] / r["cpsat"] for r in rows]))
        print(f"  {'policy':16s} " + " ".join(f"{f'{n} jobs':>17s}" for n in sizes))
        for name in names:
            cells = []
            for n in sizes:
                rs = [r for r in rows if r["jobs"] == n]
                ratio = np.mean([r["scores"][q][name] / r["cpsat"] for r in rs])
                upper = np.mean([r["scores"][q][name] / r["bound"] for r in rs])
                cells.append(f"{ratio:6.3f} [{upper:6.3f}]")
            print(f"  {name:16s} " + " ".join(f"{c:>17s}" for c in cells))
    print()
    for n in sizes:
        rs = [r for r in rows if r["jobs"] == n]
        print(f"  {n} jobs: CP-SAT optimal on {sum(r['optimal'] for r in rs)}/{len(rs)} slices, "
              f"median gap {np.median([(r['cpsat'] - r['bound']) / r['cpsat'] for r in rs]):.1%}")


if __name__ == "__main__":
    sys.exit(main())
