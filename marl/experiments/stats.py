"""Every paired comparison the report cites, with the Holm correction for multiple comparisons.

Each comparison is a Wilcoxon signed-rank test over the slices (or seeds) the two policies share,
as in experiments.common.paired. Holm's step-down method keeps the family-wise error rate at 5%:
sort the m p-values, multiply the i-th smallest by (m - i + 1), and make the results non-decreasing.
It is applied twice:

    primary    a few comparisons per experiment, fixed before looking at the corrected results:
               the ones each conclusion of the report rests on
    all        every comparison below, one family

With 10 slices the smallest two-sided Wilcoxon p is 2/1024 = 0.002, so a family of more than 25
tests on 10 slices cannot have any significant result after Holm: the "all" family shows which
conclusions survive anyway.

    python -m experiments.stats            # reads runs/*.json, writes runs/stats.txt
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

RUNS = Path(__file__).resolve().parents[1] / "runs"


def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def test(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    p = 1.0 if np.allclose(d, 0) else float(wilcoxon(a, b, zero_method="zsplit").pvalue)
    return float(d.mean()), float(d.mean() / max(abs(b.mean()), 1e-9)), p, len(a)


def load(name):
    path = RUNS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def comparisons():
    """(experiment, label, primary, a, b) for every comparison the report cites."""
    out = []
    energy = load("energy")
    for cell, by in energy.items():
        for other in ("MAPPO", "PABFD", "BestFit", "WorstFit"):
            if other not in by:
                continue
            for metric in ("score", "energy_kwh", "sla_violation", "esv"):
                primary = cell.endswith("power-saving") and other in ("MAPPO", "PABFD") and \
                    metric in ("score", "energy_kwh")
                out.append(("energy", f"{cell} {other} - WSJF-BestFit {metric}", primary,
                            [x[metric] for x in by[other]], [x[metric] for x in by["WSJF-BestFit"]]))
    sharing = load("sharing")
    for key, modes in sharing.items():
        for p in modes["share"]:
            for metric in ("score", "energy_kwh", "tokens_per_min", "sla_violation", "esv"):
                primary = False  # the primary sharing comparisons use 20 slices (sharing_n20 below)
                out.append(("sharing", f"load {key} {p} share - no-share {metric}", primary,
                            [x[metric] for x in modes["share"][p]], [x[metric] for x in modes["no-share"][p]]))
        if "MAPPO" in modes["share"]:
            for mode in ("no-share", "share"):
                out.append(("sharing", f"load {key} {mode} MAPPO - WSJF-BestFit score", False,
                            [x["score"] for x in modes[mode]["MAPPO"]],
                            [x["score"] for x in modes[mode]["WSJF-BestFit"]]))
    n20 = load("sharing_n20")  # WSJF-BestFit and BestFit on 20 slices: enough for the Holm correction
    for key, modes in n20.items():
        for p in modes["share"]:
            for metric in ("score", "energy_kwh"):
                out.append(("sharing", f"load {key} {p} share - no-share {metric} (20 slices)", True,
                            [x[metric] for x in modes["share"][p]], [x[metric] for x in modes["no-share"][p]]))
    slow = load("sharing_slowdown")
    for key, modes in slow.items():
        for mode in modes:
            for p in modes[mode]:
                for metric in ("score", "energy_kwh"):
                    out.append(("slowdown", f"load {key} {p} {mode} - no-share {metric}", False,
                                [x[metric] for x in modes[mode][p]],
                                [x[metric] for x in sharing[key]["no-share"][p]]))
    per_server = load("per_server")
    pairs = [("MAPPO-group", "WSJF-BestFit"), ("MAPPO-server", "WSJF-BestFit"), ("IPPO-server", "WSJF-BestFit"),
             ("IPPO-multi", "WSJF-BestFit"), ("MAPPO-group", "BestFit"), ("MAPPO-server", "BestFit"),
             ("IPPO-server", "BestFit"), ("IPPO-multi", "BestFit"), ("MAPPO-server", "MAPPO-group"),
             ("IPPO-server", "MAPPO-group"), ("IPPO-server", "MAPPO-server"), ("IPPO-multi", "IPPO-server")]
    for cell, by in per_server.items():
        for a, b in pairs:
            if a in by and b in by:
                primary = (a, b) in (("IPPO-server", "WSJF-BestFit"), ("IPPO-server", "MAPPO-server"),
                                     ("IPPO-multi", "IPPO-server"))
                out.append(("per_server", f"{cell} {a} - {b} score", primary,
                            [x["score"] for x in by[a]], [x["score"] for x in by[b]]))
    scale = load("scale")
    by = {}
    for key, r in scale.items():
        n, name, seed = key.split("|")
        by.setdefault(int(n), {}).setdefault(name, {})[int(seed)] = r["weighted_wait"]
    for n, pol in sorted(by.items()):
        for a, b in (("IPPO-4", "pack-4"), ("MAPPO-4", "pack-4"), ("spread-4", "pack-4"), ("pack-4", "random-1")):
            if a in pol and b in pol:
                seeds = sorted(set(pol[a]) & set(pol[b]))
                out.append(("scale", f"{n} servers {a} - {b} weighted wait", a == "IPPO-4",
                            [pol[a][s] for s in seeds], [pol[b][s] for s in seeds]))
    return out


def main():
    rows = []
    for exp, label, primary, a, b in comparisons():
        diff, rel, p, n = test(a, b)
        rows.append({"experiment": exp, "label": label, "primary": primary, "diff": diff, "rel": rel, "p": p, "n": n})
    p_all = holm([r["p"] for r in rows])
    for r, q in zip(rows, p_all):
        r["p_holm_all"] = float(q)
    prim = [r for r in rows if r["primary"]]
    for exp in sorted({r["experiment"] for r in prim}):
        fam = [r for r in prim if r["experiment"] == exp]
        for r, q in zip(fam, holm([r["p"] for r in fam])):
            r["p_holm_primary"] = float(q)
    lines = [f"{len(rows)} comparisons; primary families: "
             + ", ".join(f"{e} {sum(r['primary'] and r['experiment'] == e for r in rows)}"
                         for e in sorted({r['experiment'] for r in prim}))]
    for exp in dict.fromkeys(r["experiment"] for r in rows):
        fam = [r for r in rows if r["experiment"] == exp]
        lines.append(f"\n{exp}: {len(fam)} comparisons, p < 0.05 raw {sum(r['p'] < 0.05 for r in fam)}, "
                     f"after Holm over all {sum(r['p_holm_all'] < 0.05 for r in fam)}")
        lines.append(f"  {'comparison':62s} {'n':>3s} {'diff':>9s} {'rel':>7s} {'p':>8s} {'Holm prim':>10s} "
                     f"{'Holm all':>9s}")
        for r in fam:
            hp = f"{r['p_holm_primary']:10.2g}" if "p_holm_primary" in r else f"{'':10s}"
            lines.append(f"  {r['label'][:62]:62s} {r['n']:3d} {r['diff']:+9.3g} {r['rel']:+7.1%} {r['p']:8.2g} {hp} "
                         f"{r['p_holm_all']:9.2g}")
    text = "\n".join(lines)
    print(text)
    (RUNS / "stats.txt").write_text(text + "\n", encoding="utf-8")
    (RUNS / "stats.json").write_text(json.dumps(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
