"""Step 4 of the advisor's feedback: one agent per server, each working from its own view.

Agents, all with the same shared, size-independent actor (mappo.model.Actor):
    MAPPO-group    the report's checkpoint: one agent per 4 hosts, trained with the centralized critic
    MAPPO-server   one agent per host, fine-tuned from it with the centralized critic
    IPPO-server    one agent per host, fine-tuned from it with a decentralized critic: each agent's value
                   comes from its own host, the queue and its context only (the mean of the other hosts:
                   a mean-field summary), so neither training nor execution needs the global state
    IPPO-multi     IPPO-server trained on 16, 32 and 64 hosts in turn (mappo.train --train-hosts),
                   the checkpoint chosen on all three validation sizes
    IPPO-greedy    IPPO-server taking the most likely decision instead of sampling the auction: tests
                   whether the sampling noise, which grows with the number of bidders, explains the gap
    MAPPO-N1       MAPPO-group's actor run as a single agent for the whole cluster (N = 1)
At execution every agent sees only its host(s), the shared queue and that
context, scores its own hosts for each queued job, and the auction coordinator
draws one decision per job from the agents' bids (cloudsim_gym.marl_env).

Each policy runs on the mixed test slices (Dec 2017 Philly + Alibaba 2025
inference, load 1.3) on clusters of 16, 32 and 64 hosts x 8 pGPUs (the
actors except IPPO-multi were trained on 16 hosts only), with the heuristics as reference.

    python -m experiments.per_server --hosts 16 32 64 --slices 10
    python -m experiments.per_server --summary
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from experiments.common import CARDS, load_actor, load_results, make_env, paired, run_one, save_results, table_of

AGENTS = {"MAPPO-group": ("runs/ftbc_mixed/best.pt", 4), "MAPPO-server": ("runs/server_mappo/best.pt", 1),
          "IPPO-server": ("runs/server_ippo/best.pt", 1), "IPPO-multi": ("runs/server_ippo_multi/best.pt", 1),
          "IPPO-multi-s1": ("runs/server_ippo_multi_s1/best.pt", 1),
          "IPPO-multi-s2": ("runs/server_ippo_multi_s2/best.pt", 1),
          "IPPO-greedy": ("runs/server_ippo/best.pt", 1, True),
          "MAPPO-N1": ("runs/ftbc_mixed/best.pt", 0)}  # hosts_per_agent 0: one agent for the whole cluster
HEURISTICS = ("WSJF-BestFit", "SJF-BestFit", "BestFit", "WorstFit")
COLUMNS = ("score", "wait_high_proxy", "energy_kwh", "avg_gpu_util", "makespan_h")


def run_cell(hosts, load, n, seed, done=None, save=None):
    from mappo.workload import make_slices

    envs = {hpa: make_env(hosts=hosts, hosts_per_agent=hpa or hosts)
            for hpa in sorted({4} | {spec[1] for spec in AGENTS.values()})}
    actors = {name: (load_actor(spec[0]), *spec[1:]) for name, spec in AGENTS.items()}
    actors = {k: v for k, v in actors.items() if v[0] is not None}
    names = list(HEURISTICS) + list(actors)
    out = done or {}
    for p in names:  # resumes per policy: a retrained checkpoint reruns only its own rows
        out.setdefault(p, [])
    slices = make_slices("mixed", hosts * CARDS * 4, CARDS * 4).fixed(n, load=load, seed=seed)
    try:
        for i in range(min(len(out[p]) for p in names), n):
            table, _ = slices[i]
            for p in (p for p in HEURISTICS if len(out[p]) == i):
                out[p].append(run_one(envs[4], p, table))
            for name, (actor, hpa, *greedy) in ((k, v) for k, v in actors.items() if len(out[k]) == i):
                out[name].append(run_one(envs[hpa], actor, table, seed=i, greedy=bool(greedy and greedy[0])))
            for p in names:
                out[p][i]["wait_high_proxy"] = out[p][-1]["avg_wait"]
            if save:
                save(out)
            print(f"  {hosts} hosts: {i + 1}/{n} ({len(table)} jobs)", flush=True)
    finally:
        for e in envs.values():
            e.close()
    return out


def summary(results):
    rng = np.random.default_rng(0)
    for key in sorted(results, key=lambda k: int(k.split("@")[0])):
        cell = results[key]
        print(f"\n{key.replace('@', ' hosts, load ')}: {len(next(iter(cell.values())))} slices")
        table_of(cell, ("score", "energy_kwh", "avg_gpu_util", "makespan_h"), rng)
        for name in AGENTS:
            if name not in cell:
                continue
            for ref in ("WSJF-BestFit", "BestFit", "MAPPO-group", *(["IPPO-server"] if name.startswith("IPPO-multi") or name == "IPPO-greedy" else [])):
                if ref == name or ref not in cell:
                    continue
                r = paired([x["score"] for x in cell[name]], [x["score"] for x in cell[ref]], rng)
                print(f"    {name:12s} - {ref:12s}: {r['diff']:+7.0f} s [{r['lo']:+6.0f}, {r['hi']:+6.0f}], "
                      f"better on {r['wins']:.0%}, p = {r['p']:.2g}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hosts", nargs="*", type=int, default=[16, 32, 64])
    p.add_argument("--load", type=float, default=1.3)
    p.add_argument("--slices", type=int, default=10)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--out", default="runs/per_server.json")
    p.add_argument("--summary", action="store_true")
    args = p.parse_args(argv)
    results = load_results(args.out)
    if not args.summary:
        for hosts in args.hosts:
            key = f"{hosts}@{args.load}"
            have = min(len(results[key].get(p, [])) for p in [*HEURISTICS, *AGENTS]) if key in results else 0
            if have < args.slices:
                def save(cell, key=key):
                    results[key] = cell
                    save_results(args.out, results)

                results[key] = run_cell(hosts, args.load, args.slices, args.seed, results.get(key), save)
                save_results(args.out, results)
    summary(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
