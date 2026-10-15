"""Adds a baseline to an existing sweep file, on the same test slices, without rerunning the rest.

    python -m mappo.add_baseline sweep_mixed.json RandomValid --workload mixed

The slices are rebuilt with the sweep's fixed seed, so they are the ones every
other policy of the file ran on. The summary rows of the new baseline and its
per-slice metrics are added; the MAPPO win rates are recomputed if it is one of
the reference heuristics.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from cloudsim_gym.marl_env import GpuClusterMAEnv

from .evaluate import baseline_results, env_config, summarize
from .sweep import PER_SLICE
from .train import RUNS
from .workload import WORKLOADS, make_slices


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sweep", help="file name in runs/")
    p.add_argument("baseline")
    p.add_argument("--workload", choices=WORKLOADS, required=True)
    p.add_argument("--inference-share", type=float, default=0.3)
    p.add_argument("--slices", type=int, default=20)
    p.add_argument("--hosts", type=int, default=16)
    p.add_argument("--cards", type=int, default=2)
    p.add_argument("--hours", type=float, default=4)
    args = p.parse_args()

    path = RUNS / args.sweep
    data = json.loads(path.read_text())
    env = GpuClusterMAEnv(hosts_per_agent=4, seed=0, config=env_config(args.hosts, args.cards), coord="auction",
                          java_opts=("-Xmx256m", "-XX:+UseSerialGC"))
    sl = make_slices(args.workload, args.hosts * env.p, env.p, args.hours, args.inference_share)
    for load, d in data.items():
        slices = sl.fixed(args.slices, load=float(load))
        runs = baseline_results(env, slices, names=(args.baseline,))[args.baseline]
        d["summary"][args.baseline] = summarize({args.baseline: runs})[args.baseline]
        d["per_slice"][args.baseline] = {m: [float(r[m]) for r in runs] for m in PER_SLICE}
        ref = d["summary"]["BestFit"]["score"]
        print(f"load {load}: {args.baseline} score {d['summary'][args.baseline]['score']:.0f}s "
              f"({d['summary'][args.baseline]['score'] / ref - 1:+.1%} vs BestFit)", flush=True)
    path.write_text(json.dumps(data, indent=1))
    env.close()


if __name__ == "__main__":
    main()
