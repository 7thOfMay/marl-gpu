"""Second degenerate case: many hosts, every job one whole GPU, equal weights.

With identical hosts and 1-GPU jobs there is no gang constraint and no
fragmentation: at each window, the number of jobs a greedy policy can start
equals the number of free GPUs in the cluster, whichever hosts it picks. So the
policies that keep arrival order and differ only in host choice must give the
same waits; only the policies that reorder the queue (SJF, WSJF) may differ.
This is the argument behind the inference column of the report, where every
job takes 1 GPU and has the same priority. The problem is still NP-hard
(P || sum w_j C_j); only the host dimension disappears.

    python -m validation.one_gpu --instances 10
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from cloudsim_gym import CloudSimGpuEnv
from cloudsim_gym.instances import DEFAULT_CONFIG, cluster_config
from validation.smith import run_policy
from validation.tier0 import ACK_DELAY, POLICIES, TOL

# Keep arrival order (Priority-BestFit does too, since every job has the same priority)
ARRIVAL_ORDER = ("FCFS", "FirstFit", "BestFit", "WorstFit", "RandomValid", "Priority-BestFit")
REORDERING = ("SJF-BestFit", "WSJF-BestFit")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--instances", type=int, default=10)
    p.add_argument("--hosts", type=int, default=4)
    p.add_argument("--gpus", type=int, default=4, help="GPUs per host")
    p.add_argument("--jobs", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    config = {**DEFAULT_CONFIG, **cluster_config(args.hosts, args.gpus), "queueSize": 16}
    env = CloudSimGpuEnv(config=config)
    failures = 0
    try:
        for i in range(args.instances):
            # Congested on purpose: about 1.3 jobs per GPU per mean duration
            arrival = np.cumsum(rng.exponential(5.0, args.jobs))
            duration = rng.integers(1, 21, args.jobs) * 10 - 5
            table = np.column_stack([arrival, np.ones(args.jobs), np.full(args.jobs, 10), np.full(args.jobs, 16384),
                                     duration, np.ones(args.jobs)])
            waits = {name: run_policy(env, POLICIES[name], table)[0] for name in ARRIVAL_ORDER + REORDERING}
            ref = waits[ARRIVAL_ORDER[0]]
            same = all(np.allclose(waits[n], ref, atol=TOL) for n in ARRIVAL_ORDER)
            failures += not same
            # run_policy counts waits from the first window; arrivals here are spread, so add the offset back
            offset = DEFAULT_CONFIG["schedulingInterval"] + ACK_DELAY
            means = ", ".join(f"{n} {waits[n].mean() + offset:.1f}" for n in (ARRIVAL_ORDER[0],) + REORDERING)
            print(f"[{'PASS' if same else 'FAIL'}] instance {i} | {len(ARRIVAL_ORDER)} arrival-order policies "
                  f"give identical waits | mean wait {means}", flush=True)
    finally:
        env.close()
    print()
    print(f"{args.instances - failures}/{args.instances} instances passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
