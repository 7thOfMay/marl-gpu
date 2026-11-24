"""Checks the vectorized simulator against CloudSim, job by job.

The same baselines (FCFS, BestFit, WorstFit, SJF-BestFit, WSJF-BestFit) run on
the same job tables in CloudSim (cloudsim_gym) and in fastsim.sim.run_centralized;
for every job the two waits are compared. Two workloads:

    philly   Dec 2017 test slices, 16 hosts x 8 pGPUs, load 1.0, whole-GPU jobs
    sharing  Alibaba 2023 GPU-sharing slices (cloudsim_gym.traces.openb), share mode,
             load 1.0: jobs on part of a pGPU

A job "matches" when its waits differ by less than 0.05 s. fastsim runs each
baseline twice:
    aggregate   deciding like the baselines in CloudSim, from each host's total free SMs and
                idle pGPUs (cloudsim_gym.capacity); a choice that fails on pGPU fragmentation
                leaves the job queued, as CloudSim does. Every job must match.
    exact       checking each choice on the pGPUs (what the decentralized runs use). It must
                match on whole-GPU jobs; with shared pGPUs it differs where the aggregate
                tracker picked a fragmented host, shown as INFO.

    python -m fastsim.validate --slices 5
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from fastsim.sim import Cluster, run_centralized

POLICIES = {"FCFS": ("fifo", "first", True), "BestFit": ("fifo", "bestfit", False),
            "WorstFit": ("fifo", "worstfit", False), "SJF-BestFit": ("sjf", "bestfit", False),
            "WSJF-BestFit": ("wsjf", "bestfit", False)}
TOL = 0.05


def main(argv=None) -> int:
    from cloudsim_gym.baselines import ALL
    from cloudsim_gym.traces.openb import SharingSlices
    from experiments.common import make_env, set_config
    from mappo.evaluate import run_baseline
    from mappo.workload import make_slices

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--slices", type=int, default=5)
    p.add_argument("--hosts", type=int, default=16)
    args = p.parse_args(argv)

    env = make_env(hosts=args.hosts)
    workloads = {
        "philly": [t for t, _ in make_slices("training", args.hosts * 8, 8).fixed(args.slices, load=1.0)],
        "sharing": [s[0] for s in SharingSlices(args.hosts * 8).fixed(args.slices, 1.0)],
    }
    failures = 0
    try:
        for wl, tables in workloads.items():
            for (name, (order, choose, blocking)), tracker in [(kv, t) for kv in POLICIES.items()
                                                               for t in ("aggregate", "exact")]:
                same = total = 0
                diffs = []
                for table in tables:
                    set_config(env, {"powerSaving": 0, "gpuPowerGate": 0})
                    cs = np.array(run_baseline(env, next(c for c in ALL if c.name == name), table)["waits"])
                    fs, _ = run_centralized(Cluster(args.hosts, 8, window=60, queue_size=16), table, order, choose,
                                            blocking, tracker=tracker)
                    fs = np.where(np.isnan(fs), 24 * 3600, fs)
                    same += int((np.abs(cs - fs) < TOL).sum())
                    total += len(table)
                    diffs.append(abs(cs.mean() - fs.mean()))
                share = same / total
                # Same decisions as CloudSim's baselines: every job must match. With exact pGPU checks
                # (the decentralized runs), whole-GPU jobs must still match; shared ones may differ
                must = tracker == "aggregate" or wl == "philly"
                ok = share == 1.0 if must else True
                failures += not ok
                print(f"[{('PASS' if ok else 'FAIL') if must else 'INFO'}] {wl:8s} {name:13s} {tracker:9s} | {same}/{total} jobs with the same wait "
                      f"({share:.2%}); |mean wait CloudSim - fastsim| <= {max(diffs):.2f} s", flush=True)
    finally:
        env.close()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
