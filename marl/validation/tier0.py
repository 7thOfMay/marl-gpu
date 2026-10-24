"""Tier 0 of the validation ladder: runs the hand-checked cases in validation/tier0/.

Each case file gives an instance and, per policy, the outcome computed by hand
(see tier0/README.md for the timing model). Every run prints one line per check,

    [PASS] T0-1 queue order | FCFS | waits = [0, 100, 110]

and the run fails if any check fails or if the allocation invariants were ever
violated. Exits with code 1 on any failure, so it can gate everything else:

    python -m validation.tier0                 # all cases
    python -m validation.tier0 case3 case6     # files whose name contains these
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cloudsim_gym import CloudSimGpuEnv
from cloudsim_gym.baselines import ALL, Policy
from cloudsim_gym.instances import Instance, load

CASES_DIR = Path(__file__).with_name("tier0")
# CloudSim's delay between a placement and the job's start (s)
ACK_DELAY = 0.01
# Tolerance on times (s): the CPU phase and event delays add a few hundredths
TOL = 0.05


class ForcedHost0(Policy):
    """Places every queued job on host 0, whether it fits or not: probes the allocator."""

    name = "Forced-Host0"

    def __call__(self, obs):
        valid = obs["queue"][:, 0] > 0
        return np.where(valid, 0, self.env.defer_action)


POLICIES = {p.name: p for p in (*ALL, ForcedHost0)}


@dataclass
class Result:
    case: str
    policy: str
    checks: list[tuple[bool, str]] = field(default_factory=list)
    invariant_checks: int = 0
    invariant_violations: int = 0
    invariant_messages: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(ok for ok, _ in self.checks)


def simulate(inst: Instance, policy: str, overrides: dict | None = None, seed: int = 0):
    """Runs one episode; returns (episode stats, last header, placements)."""
    env = CloudSimGpuEnv(config={**inst.config, **(overrides or {})}, jobs=inst.jobs)
    try:
        act = POLICIES[policy](env)
        obs, info = env.reset(seed=seed)
        done = False
        while not done:
            obs, _, done, _, info = env.step(act(obs))
        return info["episode_stats"], info, json.loads(env.sim.placements())
    finally:
        env.close()


def _close(a, b) -> bool:
    return abs(a - b) <= TOL


def check(inst: Instance, exp: dict) -> Result:
    exp = dict(exp)
    policy = exp.pop("policy")
    overrides = exp.pop("config", None)
    label = policy + (f" {overrides}" if overrides else "")
    res = Result(inst.name, label)
    stats, header, placements = simulate(inst, policy, overrides)
    cfg = {**inst.config, **(overrides or {})}
    offset = cfg["schedulingInterval"] + ACK_DELAY
    window = cfg["placementWindow"]

    waits = np.array(stats["waits"]) - offset
    weights = inst.jobs[:, 5]
    by_job = {p["job"]: p for p in placements}

    def add(ok, text):
        res.checks.append((bool(ok), text))

    for key, want in exp.items():
        if key == "waits":
            add(len(waits) == len(want) and all(_close(a, b) for a, b in zip(waits, want)),
                f"waits = {np.round(waits, 2).tolist()}, expected {want}")
        elif key == "avg_wait":
            got = waits.mean()
            add(_close(got, want) or abs(got - want) < 1e-3 + TOL, f"avg_wait = {got:.3f}, expected {want}")
        elif key == "weighted_wait":
            got = float((weights * waits).sum() / weights.sum())
            add(abs(got - want) < 1e-3 + TOL, f"weighted_wait = {got:.3f}, expected {want}")
        elif key == "makespan":
            got = stats["makespan"] - offset + ACK_DELAY
            add(want - window < got <= want + TOL, f"makespan = {got:.2f} from the first window, expected in ({want - window}, {want}]")
        elif key == "hosts":
            got = [by_job.get(j, {}).get("host") for j in range(len(inst.jobs))]
            add(got == want, f"hosts = {got}, expected {want}")
        elif key == "pgpus":
            got = [by_job.get(j, {}).get("pgpus") for j in range(len(inst.jobs))]
            add(got == want, f"pgpus = {got}, expected {want}")
        elif key in ("completed", "rejected", "invalid_actions"):
            add(stats[key] == want, f"{key} = {stats[key]}, expected {want}")
        elif key == "placed":
            add(int(header["placed"]) == want, f"placed = {int(header['placed'])}, expected {want}")
        elif key == "min_invalid_actions":
            add(stats["invalid_actions"] >= want, f"invalid_actions = {stats['invalid_actions']}, expected >= {want}")
        else:
            raise KeyError(f"{inst.path}: unknown expectation {key!r}")

    inv = stats["invariants"]
    res.invariant_checks, res.invariant_violations = inv["checks"], inv["violations"]
    res.invariant_messages = inv["messages"]
    add(inv["checks"] > 0 and inv["violations"] == 0,
        f"invariants: {inv['checks']} checks, {inv['violations']} violations")
    return res


def case_files(filters=()) -> list[Path]:
    return [p for p in sorted(CASES_DIR.glob("*.yaml")) if not filters or any(f in p.stem for f in filters)]


def run(filters=()) -> list[Result]:
    results = []
    for path in case_files(filters):
        inst = load(path)
        for exp in inst.expect:
            res = check(inst, exp)
            for ok, text in res.checks:
                print(f"[{'PASS' if ok else 'FAIL'}] {res.case} | {res.policy} | {text}", flush=True)
            for msg in res.invariant_messages:
                print(f"       {msg}")
            results.append(res)
    return results


def main(argv=None) -> int:
    results = run(sys.argv[1:] if argv is None else argv)
    failed = [r for r in results if not r.ok]
    checks = sum(r.invariant_checks for r in results)
    violations = sum(r.invariant_violations for r in results)
    print()
    print(f"{len(results) - len(failed)}/{len(results)} runs passed.")
    # The falsifiable statement the report quotes
    print(f"Invariants: {len(results)} runs, {checks} checks after placements and releases, {violations} violations.")
    return 1 if failed or not results else 0


if __name__ == "__main__":
    sys.exit(main())
