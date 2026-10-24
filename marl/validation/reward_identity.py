"""Reward identity: the undiscounted return is minus the score, up to a constant.

The step reward (CloudSimGpuEnv._reward, default weights) is

    r_t = -(I(t) - I(t-1)) / (W K) - 10 * (jobs rejected in the step),

where I(t) integrates the priority weights of the queued jobs, as left after each
placement window. A job enters that integral at the first window after it
arrives, delta_j = ceil(a_j / W) W - a_j later, and its measured wait also counts
CloudSim's 0.01 s start delay. So, with no rejection,

    -W K sum_t r_t = sum_j w_j (wait_j - delta_j - 0.01),

and the right side differs from sum_j w_j wait_j by a constant fixed by the
arrival times: maximizing the return is minimizing the score, whatever the policy.
This checks the identity to the cent on random weighted workloads, for several
policies. (Training discounts with gamma = 0.995 per decision, which breaks the
equality; the identity is about the undiscounted objective.)

    python -m validation.reward_identity
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from cloudsim_gym import CloudSimGpuEnv
from validation.tier0 import ACK_DELAY, POLICIES

POLICY_NAMES = ("FCFS", "BestFit", "WorstFit", "WSJF-BestFit", "RandomValid")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--instances", type=int, default=3)
    p.add_argument("--jobs", type=int, default=120)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    window, k = 10.0, 16
    config = {"numHosts": 2, "cardsPerHost": 1, "queueSize": k, "placementWindow": window,
              "schedulingInterval": window, "maxWait": 1e7}
    rng = np.random.default_rng(args.seed)
    env = CloudSimGpuEnv(config=config)
    failures = 0
    try:
        for i in range(args.instances):
            n = args.jobs
            # Arrivals off the window grid, so delta_j is unambiguous
            arrival = np.cumsum(rng.exponential(20, n)) + 0.37
            table = np.column_stack([arrival, rng.choice([1, 2, 4], n), np.full(n, 10), np.full(n, 16384),
                                     rng.integers(30, 900, n), rng.choice([0.5, 1, 2], n)])
            env.load_jobs(table)
            w = table[:, 5]
            delta = np.ceil(arrival / window) * window - arrival
            for name in POLICY_NAMES:
                act = POLICIES[name](env)
                obs, _ = env.reset(seed=0)
                done, ret = False, 0.0
                while not done:
                    obs, r, done, _, info = env.step(act(obs))
                    ret += r
                stats = info["episode_stats"]
                waits = np.array(stats["waits"])
                lhs = -ret * window * k
                rhs = float((w * (waits - delta - ACK_DELAY)).sum())
                # waits are printed with 3 decimals, so allow a rounding error per job
                ok = stats["rejected"] == 0 and abs(lhs - rhs) <= 1e-3 * w.sum() + 1e-6
                failures += not ok
                print(f"[{'PASS' if ok else 'FAIL'}] instance {i} | {name:12s} | -W K sum(r) = {lhs:.2f}, "
                      f"sum w (wait - delta - 0.01) = {rhs:.2f}, score {stats['weighted_score']:.1f} s", flush=True)
    finally:
        env.close()
    total = args.instances * len(POLICY_NAMES)
    print()
    print(f"{total - failures}/{total} episodes satisfy the identity.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
