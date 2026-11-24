"""Step 5 of the advisor's feedback: many agents, up to a million, each working independently.

One agent per server (8 A16 pGPUs each). Every 60 s window, each waiting job
asks d servers drawn at random; each asked server scores the job from its own
state and a mean-field summary (the average server, the queue length, the
utilization), with no other information; the job goes to the best-scoring
server that fits; conflicts are settled in WSJF order and losers retry with
new servers for up to 4 rounds (fastsim.sim.run_stream). Jobs are the Alibaba
2023 GPU-sharing tasks in share mode, arriving as a Poisson process at the
same load per server whatever the cluster size; the cluster starts in a
stationary state (fastsim.sim.warm_start). fastsim reproduces CloudSim's
waits job by job (python -m fastsim.validate).

Agents' scores:
    random-1     one random server (no choice)
    spread-4     the least loaded of 4 (power of d choices, "join the shortest queue")
    pack-4       the fullest of 4 that fits (best fit among the asked)
    IPPO-4       the per-server actor trained in CloudSim (runs/server_ippo/best.pt), its context
                 being the server's own features and the mean field
    MAPPO-4      the report's actor (runs/ftbc_mixed/best.pt), used the same way

    python -m fastsim.scale --servers 100 1000 10000 100000 1000000 --windows 20
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from fastsim.sim import ActorScorer, Cluster, JobPool, heuristic_scorer, run_stream

ACTORS = {"IPPO-4": "runs/server_ippo/best.pt", "MAPPO-4": "runs/ftbc_mixed/best.pt"}


def scorers():
    from experiments.common import load_actor

    out = {"random-1": (heuristic_scorer("random"), 1), "spread-4": (heuristic_scorer("spread"), 4),
           "pack-4": (heuristic_scorer("pack"), 4)}
    for name, path in ACTORS.items():
        actor = load_actor(path)
        if actor is not None:
            out[name] = (ActorScorer(actor), 4)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--servers", nargs="*", type=int, default=[100, 1000, 10000, 100000, 1000000])
    p.add_argument("--windows", type=int, default=20)
    p.add_argument("--load", type=float, default=1.1)
    p.add_argument("--warm", type=float, default=0.95)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--policies", nargs="*")
    p.add_argument("--out", default="runs/scale.json")
    args = p.parse_args(argv)
    import torch

    torch.set_num_threads(8)
    pool = JobPool.openb()
    out_path = Path(args.out)
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    all_scorers = scorers()
    names = args.policies or list(all_scorers)
    print(f"{'servers':>9s} {'policy':10s} {'jobs/win':>9s} {'wait_s':>7s} {'p95_s':>7s} {'w.wait':>7s} "
          f"{'util':>6s} {'waiting':>8s} {'s/window':>9s} {'decide':>7s}")
    for n in args.servers:
        for name in names:
            scorer, d = all_scorers[name]
            for seed in range(args.seeds):
                key = f"{n}|{name}|{seed}"
                if key not in results:
                    t0 = time.time()
                    r = run_stream(Cluster(n, 8, seed=seed), pool, args.load, args.windows, scorer, d=d,
                                   warm=args.warm, seed=seed)
                    r["wall_s"] = time.time() - t0
                    results[key] = r
                    out_path.write_text(json.dumps(results))
                r = results[key]
                print(f"{n:9d} {name:10s} {r['jobs_per_window']:9.0f} {r['mean_wait']:7.1f} {r['p95_wait']:7.0f} "
                      f"{r['weighted_wait']:7.1f} {r['utilization']:6.3f} {r['still_waiting']:8d} "
                      f"{r['s_per_window']:9.3f} {r['decide_s_per_window']:7.3f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
