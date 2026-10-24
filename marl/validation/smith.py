"""Degenerate case with a known optimum: Smith's rule on one host.

Theory (Smith, 1956). One machine, every job takes the whole machine, every job
is released at t = 0, durations known: the problem is 1 || sum w_j C_j, and
ordering the jobs by p_j / w_j ascending (WSJF) is optimal. With all r_j = 0,
sum w_j C_j = sum w_j wait_j + sum w_j p_j and the second term is constant, so
the same order minimizes the weighted waiting time the report measures.

In the simulator a job decides only at windows: a job of duration kW - 5
occupies exactly k windows (see tier0/README.md). The hand model therefore uses
the occupancy q_j = kW, and the optimum is Smith's order on q_j. WSJF ranks on
the duration p_j = q_j - 5, which can order two near-tied jobs differently; that
gap is the cost of deciding at windows, not a bug, and is reported apart.

For random instances this checks four falsifiable statements:
  1. Brute force over all n! orders finds no order better than Smith's: the
     theorem holds on the instance (and the brute force agrees with the formula).
  2. Every policy's measured waits equal the waits the occupancy model predicts
     for the order in which it started the jobs: the simulator's timing model.
  3. WSJF's measured objective equals Smith's optimum whenever ranking on p_j and
     on q_j give the same objective; otherwise the gap is reported.
  4. No policy beats the optimum. A policy below it, MAPPO included, means a bug.
  5. With one host, the policies that differ only in the host they choose (and
     all keep arrival order) give identical waits.

    python -m validation.smith --instances 20 --jobs 6
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys

import numpy as np

from cloudsim_gym import CloudSimGpuEnv
from cloudsim_gym.baselines import ALL
from cloudsim_gym.instances import DEFAULT_CONFIG, cluster_config
from validation.tier0 import ACK_DELAY, TOL

WINDOW = 10
GPUS = 4
SLACK = 5            # duration = occupancy - SLACK, see tier0/README.md
WEIGHTS = (0.5, 1, 2, 5)
# Keep arrival order and differ only in the host they choose
PLACEMENT_ONLY = ("FCFS", "FirstFit", "BestFit", "WorstFit", "RandomValid")


def make_instance(rng, n):
    """n whole-host jobs released at 0: occupancy q (multiples of the window), duration p, weight w."""
    q = rng.integers(1, 11, n) * WINDOW
    w = rng.choice(WEIGHTS, n)
    return q.astype(float), q - SLACK, w.astype(float)


def waits_of(order, q):
    """Waits of each job when the jobs run back to back in this order."""
    waits = np.zeros(len(q))
    t = 0.0
    for j in order:
        waits[j] = t
        t += q[j]
    return waits


def objective(waits, w):
    """Priority-weighted mean wait, the report's score."""
    return float((w * waits).sum() / w.sum())


def smith_order(length, w):
    return sorted(range(len(w)), key=lambda j: (length[j] / w[j], j))


def run_policy(env, policy_cls, table):
    env.load_jobs(table)
    act = policy_cls(env)
    obs, info = env.reset(seed=0)
    done = False
    while not done:
        obs, _, done, _, info = env.step(act(obs))
    stats = info["episode_stats"]
    starts = {p["job"]: p["time"] for p in json.loads(env.sim.placements())}
    return np.array(stats["waits"]) - (DEFAULT_CONFIG["schedulingInterval"] + ACK_DELAY), starts, stats


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--instances", type=int, default=20)
    p.add_argument("--jobs", type=int, default=6, help="jobs per instance; the brute force tries n! orders")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    config = {**DEFAULT_CONFIG, **cluster_config(1, GPUS), "queueSize": args.jobs}
    env = CloudSimGpuEnv(config=config)
    failures = 0
    checks = 0
    gaps = []
    ratios = {policy.name: [] for policy in ALL}

    def report(ok, text):
        nonlocal failures, checks
        checks += 1
        failures += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {text}", flush=True)

    try:
        for i in range(args.instances):
            q, dur, w = make_instance(rng, args.jobs)
            table = np.column_stack([np.zeros(args.jobs), np.full(args.jobs, GPUS), np.full(args.jobs, 10),
                                     np.full(args.jobs, 16384), dur, w])
            tag = f"instance {i}"

            # 1. Theorem on this instance: brute force vs Smith's order on the occupancy
            opt = objective(waits_of(smith_order(q, w), q), w)
            brute = min(objective(waits_of(order, q), w) for order in itertools.permutations(range(args.jobs)))
            report(abs(brute - opt) < 1e-9, f"{tag} | brute force {brute:.3f} = Smith {opt:.3f}")

            # What WSJF should do: rank on the durations it observes, run on the occupancy
            wsjf_pred = objective(waits_of(smith_order(dur, w), q), w)
            placement_only = {}
            for policy in ALL:
                waits, starts, stats = run_policy(env, policy, table)
                if policy.name in PLACEMENT_ONLY:
                    placement_only[policy.name] = waits
                got = objective(waits, w)
                # 2. Timing model: measured waits = waits predicted from the observed start order
                order = sorted(starts, key=lambda j: (starts[j], j))
                pred = waits_of(order, q)
                ok = len(order) == args.jobs and np.allclose(waits, pred, atol=TOL)
                report(ok, f"{tag} | {policy.name} | waits {np.round(waits, 2).tolist()} "
                           f"{'=' if ok else '!='} model {pred.tolist()}")
                # 4. Nobody beats the optimum
                report(got >= opt - TOL, f"{tag} | {policy.name} | objective {got:.3f} >= optimum {opt:.3f}")
                ratios[policy.name].append(got / opt if opt > 0 else 1.0)
                if policy.name == "WSJF-BestFit":
                    # 3. WSJF reaches the optimum unless ranking on p instead of q costs something
                    report(abs(got - wsjf_pred) < TOL, f"{tag} | WSJF objective {got:.3f} = predicted {wsjf_pred:.3f}")
                    gaps.append(wsjf_pred - opt)
            # 5. Host choice is meaningless on one host
            ref = placement_only[PLACEMENT_ONLY[0]]
            report(all(np.allclose(v, ref, atol=TOL) for v in placement_only.values()),
                   f"{tag} | {', '.join(PLACEMENT_ONLY)} give identical waits on one host")
    finally:
        env.close()

    gaps = np.array(gaps)
    print()
    print("Objective / optimum over the instances (1 = optimal):")
    for name, r in sorted(ratios.items(), key=lambda kv: np.mean(kv[1])):
        print(f"  {name:16s} mean {np.mean(r):.3f}   worst {np.max(r):.3f}")
    print(f"WSJF reached the optimum on {(gaps < TOL).sum()}/{len(gaps)} instances; "
          f"elsewhere the window rounding cost {gaps[gaps >= TOL].round(3).tolist()} s of weighted wait.")
    print(f"{checks - failures}/{checks} checks passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
