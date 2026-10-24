"""Invariant sweep: many episodes, every policy, invariants checked after every event.

The tier-0 cases check the invariants on a few hand-made jobs; this runs them on
larger workloads. The synthetic workload is the harder test: its vGPUs take 2, 5
or 10 SMs, so several jobs share a pGPU, which no trace job does. Prints the
falsifiable statement of the report: N runs, M checks, 0 violations.

    python -m validation.invariants --seeds 5 --hosts 8 --jobs 300
"""

from __future__ import annotations

import argparse
import sys
import time

from cloudsim_gym import CloudSimGpuEnv
from cloudsim_gym.baselines import ALL
from validation.tier0 import ForcedHost0


def episode(env, policy_cls, seed):
    act = policy_cls(env)
    obs, info = env.reset(seed=seed)
    done = False
    steps = 0
    while not done:
        obs, _, done, _, info = env.step(act(obs))
        steps += 1
    return info["episode_stats"], steps


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--hosts", type=int, default=8)
    p.add_argument("--jobs", type=int, default=300)
    p.add_argument("--interarrival", type=float, default=5.0, help="mean inter-arrival time (s); small = congested")
    args = p.parse_args(argv)

    policies = (*ALL, ForcedHost0)
    config = {"numHosts": args.hosts, "numJobs": args.jobs, "meanInterarrival": args.interarrival}
    runs = checks = violations = 0
    env = CloudSimGpuEnv(config=config)
    try:
        for policy in policies:
            for seed in range(args.seeds):
                stats, _ = episode(env, policy, seed)
                inv = stats["invariants"]
                runs += 1
                checks += inv["checks"]
                violations += inv["violations"]
                status = "PASS" if inv["violations"] == 0 else "FAIL"
                print(f"[{status}] {policy.name:16s} seed {seed}: {inv['checks']} checks, {inv['violations']} violations, "
                      f"{stats['completed']}/{stats['jobs']} completed", flush=True)
                for msg in inv["messages"]:
                    print(f"       {msg}")

        # Cost of the checks: the same episode with and without them
        timing = {}
        for on in (1, 0):
            env.sim.set("checkInvariants", float(on))
            start = time.perf_counter()
            _, steps = episode(env, ALL[2], 0)
            timing[on] = (time.perf_counter() - start, steps)
    finally:
        env.close()

    print()
    print(f"Invariants: {runs} runs ({len(policies)} policies x {args.seeds} seeds, {args.hosts} hosts, "
          f"{args.jobs} jobs), {checks} checks, {violations} violations.")
    (t_on, steps), (t_off, _) = timing[1], timing[0]
    print(f"Cost: {steps / t_on:.0f} decisions/s with checks, {steps / t_off:.0f} without.")
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
