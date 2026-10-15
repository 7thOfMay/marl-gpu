"""Builds the dashboard (dashboard/dashboard.html) from the experiment results in runs/.

    python -m dashboard.build

Reads runs/<run>/log.csv (training), the test sweeps of each workload scenario
(runs/sweep_*.json, per-slice results) and runs/trace.json (one recorded test episode), computes the derived
numbers (rolling means, paired Wilcoxon tests, decision statistics) and embeds
everything as JSON into dashboard/template.html. The result is one
self-contained HTML file: open it in a browser, no server needed.
"""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
HERE = Path(__file__).resolve().parent

# Training runs, in the order they were made, with what each one tests
RUN_INFO = {
    "ftbc_prio": ("MAPPO · training", "Workload training (Philly); BC từ WSJF-BestFit, PPO + BC-regularization, cơ chế auction"),
    "ftbc_mixed": ("MAPPO · hỗn hợp", "Workload hỗn hợp training + inference (Philly + Alibaba 2025); BC từ WSJF-BestFit, PPO + BC-regularization"),
}
# Policies of the test sweep: label, short description
POLICIES = {
    "ftbc_prio": "MAPPO",
    "bc_prio": "BC",
    "ftbc_mixed": "MAPPO",
    "bc_mixed": "BC",
    "WSJF-BestFit": "WSJF-BestFit",
    "SJF-BestFit": "SJF-BestFit",
    "Priority-BestFit": "Priority-BestFit",
    "BestFit": "BestFit",
    "FCFS": "FCFS",
    "WorstFit": "WorstFit",
    "RandomValid": "RandomValid",
}
# Workload scenarios: label, test sweep file, MAPPO run evaluated in it, training run behind it,
# trace of one recorded test episode (or None)
SCENARIOS = {
    "training": {"label": "Training", "sweep": "sweep_priority.json", "main": "ftbc_prio", "trace": "trace.json"},
    "mixed": {"label": "Hỗn hợp", "sweep": "sweep_mixed.json", "main": "ftbc_mixed", "trace": "trace_mixed.json"},
}
MAPPO = ("ftbc_prio", "bc_prio", "ftbc_mixed", "bc_mixed")
# Heuristic the MAPPO results are compared with besides BestFit: the best one for the weighted score
REF2 = "WSJF-BestFit"


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def training():
    out = {}
    for run, (label, desc) in RUN_INFO.items():
        path = RUNS / run / "log.csv"
        if not path.exists():
            continue
        rows = list(csv.DictReader(open(path, encoding="utf-8")))
        train = [num(r["train_score"]) for r in rows]
        smooth, window = [], []
        for v in train:
            if v is not None:
                window = (window + [v])[-10:]
            smooth.append(round(float(np.mean(window)), 1) if window else None)
        out[run] = {
            "label": label, "desc": desc,
            "init": _init_score(run), "refs": val_refs(run),
            "rows": [{"it": int(r["iter"]), "steps": int(r["env_steps"]), "eps": int(r["episodes"]),
                      "train": smooth[i], "val": num(r["val_score"]), "pl": num(r["policy_loss"]),
                      "vl": num(r["value_loss"]), "ent": num(r["entropy"]), "sec": int(float(r["seconds"]))}
                     for i, r in enumerate(rows)],
        }
    return out


def _init_score(run):
    """Validation score of the checkpoint a run started from (BC), if any."""
    stdout = RUNS / run / "stdout.txt"
    if stdout.exists():
        for line in open(stdout, encoding="utf-8"):
            if "validation score" in line and "initialized" in line:
                return float(line.split("validation score")[1].split("s)")[0])
    return None


def test_sweep(sweep):
    data = json.load(open(RUNS / sweep, encoding="utf-8"))
    out = {}
    for load, d in data.items():
        per = d["per_slice"]
        stats = {}
        for name in (n for n in per if n in POLICIES):
            s = np.array(per[name]["score"])
            row = {"mean": float(s.mean()), "std": float(s.std(ddof=1)), "slices": s.round(1).tolist(),
                   "util": float(np.mean(per[name]["avg_gpu_util"])), "jct": float(np.mean(per[name]["avg_jct"])),
                   "makespan": float(np.mean(per[name]["makespan"])), "wait_high": float(np.mean(per[name]["wait_high"])),
                   "unweighted": float(np.mean(per[name]["score_unweighted"]))}
            for ref in ("BestFit", REF2):
                r = np.array(per[ref]["score"])
                key = "bf" if ref == "BestFit" else "ref2"
                row[f"wins_{key}"] = int((s < r - 1e-9).sum())
                row[f"losses_{key}"] = int((s > r + 1e-9).sum())
                diff = s - r
                row[f"p_{key}"] = (None if name == ref or not np.any(np.abs(diff) > 1e-9)
                                   else float(wilcoxon(s, r, zero_method="wilcox").pvalue))
            stats[name] = row
        out[load] = stats
    return out


def val_refs(run):
    """Validation scores of the baselines, as printed at the start of the run's training."""
    for line in open(RUNS / run / "stdout.txt", encoding="utf-8"):
        if "validation baselines:" in line:
            parts = line.split("validation baselines:")[1].split(",")
            return {p.split(" score=")[0].strip(): float(p.split(" score=")[1].rstrip().rstrip("s")) for p in parts}
    raise ValueError(f"no validation baselines in runs/{run}/stdout.txt")


def trace(name):
    d = json.load(open(RUNS / name, encoding="utf-8"))
    t_max = max(r["steps"][-1]["t"] for r in d["runs"].values())
    bins = 80
    edges = np.linspace(0, t_max, bins + 1)
    out = {k: d[k] for k in ("load", "slice", "first_submit", "jobs", "gpus_per_job", "hosts", "pgpus_per_host",
                            "groups", "hosts_per_agent", "window_s")}
    out["t_max_h"] = t_max / 3600
    out["bin_h"] = (edges[1] - edges[0]) / 3600
    out["runs"] = {}
    for name, r in d["runs"].items():
        steps = r["steps"]
        t = np.array([s["t"] for s in steps])
        use = np.array([s["host_use"] for s in steps])
        heat = []
        for b in range(bins):
            sel = (t >= edges[b]) & (t < edges[b + 1])
            heat.append(np.round(use[sel].mean(axis=0), 3).tolist() if sel.any() else None)
        series = [[round(s["t"] / 3600, 3), s["queue"], round(s["util"], 3)] for s in steps]
        by_size = {}
        for s in steps:
            for x in s["decisions"]:
                if x["fits"]:
                    g = by_size.setdefault(str(x["gpus"]), [0, 0])
                    g[0] += 1
                    g[1] += x["host"] is None
        fit = sum(v[0] for v in by_size.values())
        held = sum(v[1] for v in by_size.values())
        # The window with the most jobs left waiting although they fitted some host
        peak = max(range(len(steps)), key=lambda i: (sum(x["fits"] and x["host"] is None for x in steps[i]["decisions"]),
                                                      steps[i]["queue"]))
        out["runs"][name] = {
            "stats": r["stats"], "heat": heat, "series": series,
            "fit_decisions": fit, "fit_held": held, "by_size": by_size,
            "peak": {"t_h": steps[peak]["t"] / 3600, "queue": steps[peak]["queue"],
                     "held": sum(x["fits"] and x["host"] is None for x in steps[peak]["decisions"]),
                     "decisions": steps[peak]["decisions"]},
        }
    return out


def main():
    data = {
        "generated": datetime.now().strftime("%d/%m/%Y %H:%M"),
        "setup": {"hosts": 16, "pgpus_per_host": 8, "groups": 4, "hours": 4,
                  "ref2": REF2,
                  "scenarios": {k: {"label": v["label"], "main": v["main"], "trace": v["trace"] is not None}
                                for k, v in SCENARIOS.items()},
                  "test_slices": 20, "seeds": 2},
        "policies": POLICIES, "mappo": MAPPO,
        "training": training(),
        "test": {k: test_sweep(v["sweep"]) for k, v in SCENARIOS.items() if (RUNS / v["sweep"]).exists()},
        "traces": {k: trace(v["trace"]) for k, v in SCENARIOS.items() if v["trace"] and (RUNS / v["trace"]).exists()},
    }
    template = (HERE / "template.html").read_text(encoding="utf-8")
    html = template.replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    # The template is a page body; the standalone file gets the document skeleton around it
    page = ('<!doctype html>\n<html lang="vi">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
            '</head>\n<body>\n' + html + '\n</body>\n</html>\n')
    (HERE / "dashboard.html").write_text(page, encoding="utf-8")
    print(f"wrote {HERE / 'dashboard.html'} ({len(page) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
