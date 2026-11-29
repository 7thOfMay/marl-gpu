"""Robustness to arrival bursts (after Fang and Gao, arXiv:2507.00550, who test their agents under burst traffic).

The mixed test slices (Dec 2017 Philly + Alibaba 2025 inference) at load 1.0 are
turned into bursts: the jobs arriving in the second hour of a slice are squeezed
into its first 60/f minutes, so the arrival rate peaks at f times its usual level
while the jobs, and so the total work, stay the same. f = 1 is the slice itself.

Policies: WSJF-BestFit, BestFit and the report's MAPPO (runs/ftbc_mixed/best.pt),
which never saw such bursts in training. Metrics as in experiments.common
(score = priority-weighted mean wait), plus the 95th percentile of the waits;
each burst level is compared with f = 1 for the same policy, paired on the slices.

    python -m experiments.burst --factors 1 2 4 --slices 10
    python -m experiments.burst --summary
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from experiments.common import CARDS, CHECKPOINTS, HOSTS, load_actor, load_results, make_env, paired, run_one, \
    save_results, table_of

POLICIES = ("WSJF-BestFit", "BestFit")
COLUMNS = ("score", "p95_wait", "sla_violation", "avg_gpu_util", "makespan_h")
BURST_START, BURST_HOUR = 3600.0, 3600.0


def burst(table: np.ndarray, factor: float) -> np.ndarray:
    """The jobs arriving in [1 h, 2 h) arrive in [1 h, 1 h + 1 h / factor) instead, in the same order."""
    out = table.copy()
    inside = (out[:, 0] >= BURST_START) & (out[:, 0] < BURST_START + BURST_HOUR)
    out[inside, 0] = BURST_START + (out[inside, 0] - BURST_START) / factor
    return out[np.argsort(out[:, 0], kind="stable")]


def run_cell(factor, slices, done=None):
    from mappo.workload import TEST, MixedSlices

    tables = MixedSlices(HOSTS * CARDS * 4, CARDS * 4).fixed(slices, period=TEST, load=1.0)
    actor = load_actor(CHECKPOINTS["mixed"])
    names = list(POLICIES) + (["MAPPO"] if actor is not None else [])
    out = done or {name: [] for name in names}
    env = make_env()
    try:
        for i, (table, _) in enumerate(tables):
            t = burst(table, factor)
            for name in names:
                if len(out[name]) > i:
                    continue
                r = run_one(env, actor if name == "MAPPO" else name, t, waits=True)
                w = np.asarray(r.pop("_waits"), float)
                r["p95_wait"] = float(np.percentile(w, 95))
                out[name].append(r)
            print(f"  burst x{factor:g}: {i + 1}/{slices}", flush=True)
    finally:
        env.close()
    return out


def summary(results):
    rng = np.random.default_rng(0)
    for key in sorted(results, key=float):
        print(f"\nburst x{float(key):g}: {len(next(iter(results[key].values())))} slices")
        table_of(results[key], COLUMNS, rng)
    if "1" in results or "1.0" in results:
        base = results.get("1", results.get("1.0"))
        for key in sorted(results, key=float):
            if float(key) == 1:
                continue
            print(f"\n  burst x{float(key):g} - no burst, same policy, paired over slices")
            for name, rows in results[key].items():
                n = min(len(rows), len(base[name]))
                for col in ("score", "p95_wait"):
                    d = paired([r[col] for r in rows[:n]], [r[col] for r in base[name][:n]], rng)
                    ref = np.mean([r[col] for r in base[name][:n]])
                    print(f"    {name:14s} {col:9s} {d['diff']:+8.0f} s ({d['diff'] / ref:+6.1%}), p={d['p']:.3g}")
        for key in sorted(results, key=float):
            cell = results[key]
            if "MAPPO" in cell:
                n = min(len(cell["MAPPO"]), len(cell["WSJF-BestFit"]))
                d = paired([r["score"] for r in cell["MAPPO"][:n]], [r["score"] for r in cell["WSJF-BestFit"][:n]], rng)
                print(f"  burst x{float(key):g}: MAPPO - WSJF-BestFit score {d['diff']:+.0f} s, p={d['p']:.3g}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--factors", nargs="*", type=float, default=[1, 2, 4])
    p.add_argument("--slices", type=int, default=10)
    p.add_argument("--out", default="runs/burst.json")
    p.add_argument("--summary", action="store_true")
    args = p.parse_args(argv)
    results = load_results(args.out)
    if not args.summary:
        for f in args.factors:
            key = f"{f:g}"
            results[key] = run_cell(f, args.slices, results.get(key))
            save_results(args.out, results)
    summary(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
