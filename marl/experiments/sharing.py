"""Step 3 of the advisor's feedback: no-share vs share, on the same jobs and arrivals.

Jobs come from the Alibaba GPU-sharing trace v2023 (cloudsim_gym.traces.openb):
real (GPUs, GPU share, run time, QoS) tuples, LLM inference services on the
latency-sensitive 1-GPU tasks (model and token rate from the survey in
cloudsim_gym.traces.models), Poisson arrivals over 4 h at a target offered load
(counted with each job's share of a GPU). Cluster: the report's 16 hosts x 8
A16 pGPUs, 60 s windows, queue of 16, with idle hosts off and idle pGPUs gated
(the power-saving mode of experiments.energy).

Modes of one slice:
    no-share     every GPU a job asks for is a whole pGPU (today's setting)
    share        a job gets ceil(gpu_milli / 100) of a pGPU's 10 SMs, memory in proportion
    share+20%    share, but a job on part of a pGPU runs 20% longer (interference
                 between neighbours, which the simulator does not model; a sensitivity check).
                 --modes share+10% share+40% runs other slowdowns (into another --out file).

Metrics per policy: score (priority-weighted mean wait, s), wait of the
inference services, makespan, energy (kWh), J per token, tokens per minute
served within the 4 h of arrivals, utilization (allocated SMs). Then share vs
no-share per policy, paired on the slices.

    python -m experiments.sharing --loads 0.8 1.0 1.2 --slices 10
    python -m experiments.sharing --summary
    python -m experiments.sharing --loads 1.0 1.2 1.4 --modes share+10% share+40% \
        --policies WSJF-BestFit BestFit --no-mappo --out runs/sharing_slowdown.json
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from experiments.common import (BASELINES, CARDS, CHECKPOINTS, HOSTS, POWER_MODES, load_actor, load_results,
                                make_env, paired, run_one, save_results, table_of)

MODES = ("no-share", "share", "share+20%")
COLUMNS = ("score", "wait_inference", "tokens_per_min", "j_per_token", "energy_kwh", "sla_violation", "esv", "makespan_h",
           "avg_gpu_util")


def slowdown_of(mode):
    """'share+20%' -> 0.2."""
    return float(mode.removeprefix("share+").removesuffix("%")) / 100


def tables_of(share, whole, tokens, modes=MODES):
    out = {}
    for mode in modes:
        if mode == "no-share":
            out[mode] = (whole, tokens)
        elif mode == "share":
            out[mode] = (share, tokens)
        else:  # a job on part of a pGPU runs longer and serves fewer tokens per second
            s = slowdown_of(mode)
            slow = share.copy()
            part = slow[:, 2] < 10
            slow[part, 4] *= 1 + s
            out[mode] = (slow, np.where(part, tokens / (1 + s), tokens))
    return out


def run_cell(load, n, seed, done=None, with_mappo=True, modes=MODES, baselines=BASELINES):
    from cloudsim_gym.traces.openb import SharingSlices

    env = make_env()
    actor = load_actor(CHECKPOINTS["mixed"]) if with_mappo else None
    policies = list(baselines) + (["MAPPO"] if actor is not None else [])
    sl = SharingSlices(HOSTS * CARDS * 4, gpus_per_host=CARDS * 4)
    slices = sl.fixed(n, load, seed)
    out = done or {}
    for m in modes:  # resumes per policy: a retrained checkpoint reruns only its own rows
        for p in policies:
            out.setdefault(m, {}).setdefault(p, [])
    first = min(len(out[m][p]) for m in modes for p in policies)
    try:
        for i in range(first, n):
            share, whole, tokens, info = slices[i]
            for mode, (table, rate) in tables_of(share, whole, tokens, modes).items():
                for p in (p for p in policies if len(out[mode][p]) == i):
                    r = run_one(env, actor if p == "MAPPO" else p, table, POWER_MODES["power-saving"],
                                tokens_per_s=rate, horizon=sl.span, seed=i, waits=True)
                    r["wait_inference"] = float(np.mean(np.array(r.pop("_waits"))[rate > 0]))
                    out[mode][p].append(r)
            print(f"  load {load}: {i + 1}/{n} ({info['jobs']} jobs, {info['fractional']:.0%} fractional, "
                  f"no-share load {info['no_share_load']:.2f})", flush=True)
    finally:
        env.close()
    return out


def summary(results):
    rng = np.random.default_rng(0)
    for key in sorted(results):
        for mode in results[key]:
            cell = results[key][mode]
            print(f"\nload {key} | {mode}: {len(next(iter(cell.values())))} slices")
            table_of(cell, COLUMNS, rng)
        if not {"share", "no-share"} <= set(results[key]):
            continue
        print(f"\n  load {key}: share - no-share, same policy, paired over slices")
        for p in results[key]["share"]:
            parts = []
            for metric in ("score", "wait_inference", "tokens_per_min", "energy_kwh", "sla_violation", "esv"):
                a = [x[metric] for x in results[key]["share"][p]]
                b = [x[metric] for x in results[key]["no-share"][p]]
                r = paired(a, b, rng)
                rel = r["diff"] / max(abs(np.mean(b)), 1e-9) * 100
                parts.append(f"{metric} {rel:+6.1f}% (p={r['p']:.1g})")
            print(f"    {p:14s} " + ", ".join(parts))
        if "MAPPO" in results[key]["share"]:
            for mode in ("no-share", "share"):
                cell = results[key][mode]
                r = paired([x["score"] for x in cell["MAPPO"]], [x["score"] for x in cell["WSJF-BestFit"]], rng)
                print(f"  {mode:8s} MAPPO - WSJF-BestFit score: {r['diff']:+.0f} s [{r['lo']:+.0f}, {r['hi']:+.0f}], "
                      f"p = {r['p']:.2g}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--loads", nargs="*", type=float, default=[0.8, 1.0, 1.2])
    p.add_argument("--slices", type=int, default=10)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--out", default="runs/sharing.json")
    p.add_argument("--no-mappo", action="store_true")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--modes", nargs="*", default=list(MODES), help="no-share, share, share+N%%")
    p.add_argument("--policies", nargs="*", default=list(BASELINES), help="heuristics to run")
    args = p.parse_args(argv)
    results = load_results(args.out)
    if not args.summary:
        for load in args.loads:
            key = str(load)
            need = [*args.policies, *([] if args.no_mappo else ["MAPPO"])]
            have = min(len(results.get(key, {}).get(m, {}).get(p, [])) for m in args.modes for p in need)
            if have < args.slices:
                results[key] = run_cell(load, args.slices, args.seed, results.get(key), not args.no_mappo,
                                        args.modes, args.policies)
                save_results(args.out, results)
    summary(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
