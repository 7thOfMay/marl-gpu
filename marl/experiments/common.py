"""Shared pieces of the experiments after the advisor's feedback (energy, GPU sharing, per-server agents).

run_one() plays one policy (a baseline name or a trained actor) on one job table
under a given simulator configuration and returns the metrics the feedback asks
for: performance (priority-weighted wait, makespan, utilization), energy, and,
when the jobs serve tokens, tokens served and tokens per minute.

Every metric comes from the simulator's episode statistics (per-job start and
finish times, energy integrated by GPUCloudSim, see validation.energy); this
module only adds them up.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HOSTS, CARDS, HOSTS_PER_AGENT = 16, 2, 4
MAX_WAIT = 24 * 3600
BASELINES = ("FCFS", "BestFit", "WorstFit", "SJF-BestFit", "WSJF-BestFit", "RandomValid", "PABFD")
# SLA: a job meets it when it starts within max(SLA_FLOOR_S, its own run time): it waits no longer than
# it runs, and two 60 s windows are always allowed (a job can wait up to a window before any decision)
SLA_FLOOR_S = 120.0
CHECKPOINTS = {"training": "runs/ftbc_prio/best.pt", "mixed": "runs/ftbc_mixed/best.pt"}
# Power modes of the data center (GymConfig keys)
POWER_MODES = {"always-on": {"powerSaving": 0, "gpuPowerGate": 0},
               "power-saving": {"powerSaving": 1, "gpuPowerGate": 1}}


def env_config(hosts=HOSTS, cards=CARDS, **extra):
    return {"numHosts": hosts, "cardsPerHost": cards, "queueSize": 16, "placementWindow": 60,
            "schedulingInterval": 60, "maxDuration": 12 * 3600, "maxWait": MAX_WAIT, **extra}


def make_env(hosts=HOSTS, cards=CARDS, hosts_per_agent=HOSTS_PER_AGENT, **extra):
    from cloudsim_gym.marl_env import GpuClusterMAEnv

    return GpuClusterMAEnv(hosts_per_agent=hosts_per_agent, seed=0, config=env_config(hosts, cards, **extra),
                           coord="auction", java_opts=("-Xmx384m", "-XX:+UseSerialGC"))


def load_actor(path):
    import torch

    from mappo.model import Actor

    if not Path(path).exists():
        return None
    ckpt = torch.load(path, weights_only=False)
    actor = Actor(*ckpt["dims"]["actor"])
    actor.load_state_dict(ckpt["actor"])
    actor.eval()
    return actor


def set_config(env, config: dict):
    """GymConfig keys take effect at the next reset."""
    for key, value in config.items():
        env.base.sim.set(key, float(value))


def run_one(env, policy, table, config=None, tokens_per_s=None, horizon=None, seed=0, waits=False, greedy=False):
    """policy: a baseline name or an Actor. tokens_per_s: per job, the tokens it serves per second
    while running (0 for jobs that serve none). horizon: the end of the period over which tokens per
    minute are counted (default: the last arrival). waits: also return the per-job waits as "_waits".
    greedy: an Actor takes each agent's most likely bid instead of sampling the auction."""
    from cloudsim_gym.baselines import ALL
    from mappo.evaluate import run_actor, run_baseline

    set_config(env, config or {})
    if isinstance(policy, str):
        stats = run_baseline(env, next(c for c in ALL if c.name == policy), table)
    else:
        stats = run_actor(env, policy, table, seed=seed, greedy=greedy)
    out = metrics(stats, table, tokens_per_s, horizon)
    if waits:
        out["_waits"] = stats["waits"]
    return out


def metrics(stats, table, tokens_per_s=None, horizon=None):
    start, finish = np.array(stats["starts"]), np.array(stats["finishes"])
    done = finish >= 0
    gpus, sms, duration = table[:, 1], table[:, 2], table[:, 4]
    # GPU-hours of work actually done, counting a shared job by its share of a pGPU
    work_gpu_h = float((gpus * sms / 10 * duration)[done].sum() / 3600)
    out = {
        "score": stats["weighted_score"],
        "avg_wait": stats["avg_wait"],
        "makespan_h": stats["makespan"] / 3600,
        "avg_gpu_util": stats["avg_gpu_util"],
        "rejected": stats["rejected"],
        "energy_kwh": stats["energy_j"] / 3.6e6,
        "energy_cpu_kwh": stats["energy_cpu_j"] / 3.6e6,
        "energy_gpu_kwh": stats["energy_gpu_j"] / 3.6e6,
        "work_gpu_h": work_gpu_h,
        "kwh_per_gpu_h": stats["energy_j"] / 3.6e6 / max(work_gpu_h, 1e-9),
    }
    # SLA violations (a rejected job violates it) and ESV = energy x violation rate (Beloglazov & Buyya 2012)
    waits = np.asarray(stats["waits"], float)
    violated = ~done | (waits > np.maximum(SLA_FLOOR_S, duration))
    out["sla_violation"] = float(violated.mean())
    out["esv"] = out["energy_kwh"] * out["sla_violation"]
    if tokens_per_s is not None:
        rate = np.asarray(tokens_per_s, float)
        end = float(horizon if horizon is not None else table[:, 0].max())
        # tokens served before the horizon: a job serves at its rate from its start to its finish
        served_by_end = rate * np.clip(np.minimum(finish, end) - start, 0, None) * done
        total = float((rate * duration * done).sum())
        out.update(tokens_m=total / 1e6, tokens_per_min=float(served_by_end.sum()) / (end / 60),
                   j_per_token=stats["energy_j"] / max(total, 1e-9))
    return out


# ------------------------------------------------------------- statistics

def bootstrap_ci(x, rng, reps=10000):
    x = np.asarray(x, float)
    means = x[rng.integers(0, len(x), (reps, len(x)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired(a, b, rng):
    """Mean of a - b over slices, its 95% bootstrap interval, the share of slices with a < b, Wilcoxon p."""
    from scipy.stats import wilcoxon

    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    lo, hi = bootstrap_ci(d, rng)
    p = 1.0 if np.allclose(d, 0) else float(wilcoxon(a, b, zero_method="zsplit").pvalue)
    return {"diff": float(d.mean()), "lo": lo, "hi": hi, "wins": float(np.mean(d < 0)), "p": p}


def load_results(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


def save_results(path, results):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results))


def table_of(cell, columns, rng, sort="score"):
    """Prints mean (and 95% CI of the first column) of every policy in a cell: name -> list of metric dicts."""
    head = f"  {'policy':14s}" + "".join(f"{c:>15s}" for c in columns) + f"{'95% CI ' + columns[0]:>22s}"
    print(head)
    for name in sorted(cell, key=lambda k: np.mean([r[sort] for r in cell[k]])):
        rows = cell[name]
        vals = [np.mean([r[c] for r in rows]) for c in columns]
        lo, hi = bootstrap_ci([r[columns[0]] for r in rows], rng)
        print(f"  {name:14s}" + "".join(f"{v:15.3f}" if abs(v) < 100 else f"{v:15.0f}" for v in vals)
              + f"   [{lo:8.3g}, {hi:8.3g}]")
