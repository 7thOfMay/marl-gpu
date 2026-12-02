"""Temporal extent of the scheduling: window length W and slice length (horizon).

Two questions, on the mixed test slices (Dec 2017 Philly + Alibaba 2025 inference) at load 1.3 (as experiments.multi_objective):

  window   W = 10, 30, 60, 120 s on 4 h slices. The placement decisions are taken once per
           window, so a shorter W reacts sooner but sees fewer jobs at once. The simulator's
           scheduling interval follows W.
  horizon  4 h and 24 h slices at W = 60 s. A 24 h slice spans a full day of arrivals
           (day-night pattern of the traces) and lets long jobs and backlogs carry over.

Policies: WSJF-BestFit, BestFit and the report's MAPPO (runs/ftbc_mixed/best.pt), which was
trained with W = 60 s on 4 h slices only, so every other cell is zero-shot. Metrics as in
experiments.common (score = priority-weighted mean wait), plus the 95th percentile of the waits
and the number of placement windows.

    python -m experiments.temporal --windows 10 30 60 120 --slices 15
    python -m experiments.temporal --hours 4 24 --slices 15
    python -m experiments.temporal --summary
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from experiments.common import CARDS, CHECKPOINTS, HOSTS, load_actor, load_results, make_env, paired, run_one, \
    save_results, table_of

POLICIES = ("WSJF-BestFit", "BestFit")
COLUMNS = ("score", "p95_wait", "sla_violation", "avg_gpu_util", "makespan_h", "energy_kwh")
REF_WINDOW, REF_HOURS = 60.0, 4.0


def key_of(window, hours):
    return f"W{window:g}_H{hours:g}"


def run_cell(window, hours, slices, load, done=None):
    from mappo.workload import TEST, MixedSlices

    tables = MixedSlices(HOSTS * CARDS * 4, CARDS * 4, hours=hours).fixed(slices, period=TEST, load=load)
    actor = load_actor(CHECKPOINTS["mixed"])
    names = list(POLICIES) + (["MAPPO"] if actor is not None else [])
    out = done or {name: [] for name in names}
    env = make_env(placementWindow=window, schedulingInterval=window)
    try:
        for i, (table, _) in enumerate(tables):
            for name in names:
                if len(out[name]) > i:
                    continue
                r = run_one(env, actor if name == "MAPPO" else name, table, waits=True)
                w = np.asarray(r.pop("_waits"), float)
                r["p95_wait"] = float(np.percentile(w, 95))
                r["jobs"] = int(len(table))
                out[name].append(r)
            print(f"  {key_of(window, hours)}: {i + 1}/{slices}", flush=True)
    finally:
        env.close()
    return out


def summary(results):
    rng = np.random.default_rng(0)
    for key in results:
        cell = results[key]
        n = len(next(iter(cell.values())))
        jobs = np.mean([r.get("jobs", 0) for r in next(iter(cell.values()))])
        print(f"\n{key}: {n} slices, {jobs:.0f} jobs per slice")
        table_of(cell, COLUMNS, rng)
        if "MAPPO" in cell:
            m = min(len(cell["MAPPO"]), len(cell["WSJF-BestFit"]))
            d = paired([r["score"] for r in cell["MAPPO"][:m]], [r["score"] for r in cell["WSJF-BestFit"][:m]], rng)
            print(f"  MAPPO - WSJF-BestFit score {d['diff']:+.0f} s [{d['lo']:+.0f}, {d['hi']:+.0f}], "
                  f"wins {d['wins']:.0%}, p={d['p']:.3g}")
    ref = results.get(key_of(REF_WINDOW, REF_HOURS))
    if ref:
        for key, cell in results.items():
            if key == key_of(REF_WINDOW, REF_HOURS) or not key.endswith(f"_H{REF_HOURS:g}"):
                continue
            print(f"\n  {key} - {key_of(REF_WINDOW, REF_HOURS)}, same policy, paired over slices")
            for name, rows in cell.items():
                m = min(len(rows), len(ref[name]))
                d = paired([r["score"] for r in rows[:m]], [r["score"] for r in ref[name][:m]], rng)
                base = np.mean([r["score"] for r in ref[name][:m]])
                print(f"    {name:14s} score {d['diff']:+8.0f} s ({d['diff'] / base:+6.1%}), p={d['p']:.3g}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--windows", nargs="*", type=float, default=[])
    p.add_argument("--hours", nargs="*", type=float, default=[])
    p.add_argument("--slices", type=int, default=15)
    p.add_argument("--load", type=float, default=1.3)
    p.add_argument("--out", default="runs/temporal.json")
    p.add_argument("--summary", action="store_true")
    args = p.parse_args(argv)
    results = load_results(args.out)
    if not args.summary:
        cells = [(w, REF_HOURS) for w in args.windows] + [(REF_WINDOW, h) for h in args.hours]
        for w, h in dict.fromkeys(cells):
            key = key_of(w, h)
            results[key] = run_cell(w, h, args.slices, args.load, results.get(key))
            save_results(args.out, results)
    summary(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
