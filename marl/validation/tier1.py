"""Tier 1 of the validation ladder: 2 hosts x 4 GPUs, 5-8 jobs, the true optimum.

Random instances small enough for two independent exact methods (see
validation/optimum.py). Arrivals are spread over a few windows and the load is
high, so queue order, host choice and fragmentation all matter. Falsifiable
statements, one [PASS]/[FAIL] line each:

  1. Brute force and CP-SAT give the same optimum on the window grid.
  2. Every policy's simulated schedule is feasible in the grid model, and its
     measured waits equal the waits the model computes from that schedule.
     This checks the model itself: e_j, q_j and the start offset.
  3. No policy beats the optimum. A policy below it, MAPPO included, means a bug.
  4. The optimum without the window grid is not above the one with it.
  5. CP-SAT's optimal schedule, replayed in the simulator, gives exactly the
     waits the model promised: the optimum is attainable there, not only on paper.

Then a table of score / optimum per policy (1 = optimal). Learned policies
(--checkpoints, default the report's MAPPO and BC actors when present) go
through checks 2 and 3 like the baselines, once per sampling seed; two agents,
one per host.

    python -m validation.tier1 --instances 20
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from cloudsim_gym import CloudSimGpuEnv
from cloudsim_gym.baselines import ALL, Policy
from cloudsim_gym.instances import DEFAULT_CONFIG, cluster_config
from validation.learned import DEFAULT_CHECKPOINTS, TRAINING_SCALE, load_all
from validation.optimum import GridInstance, brute_force, simulated_schedule, solve_cpsat
from validation.tier0 import TOL

HOSTS = 2
GPUS = 4
WEIGHTS = (0.5, 1, 2)


def make_table(rng, n, window):
    """n jobs: arrivals in the first 6 windows, 1-4 GPUs, durations 1-8 windows (some exactly on the grid)."""
    arrival = np.sort(rng.integers(0, 6 * int(window), n)).astype(float)
    gpus = rng.choice([1, 2, 3, 4], n, p=[0.3, 0.3, 0.15, 0.25])
    duration = rng.integers(1, 9, n) * window - rng.choice([5, 1, 0], n, p=[0.6, 0.2, 0.2])
    weight = rng.choice(WEIGHTS, n, p=[0.3, 0.5, 0.2])
    return np.column_stack([arrival, gpus, np.full(n, 10), np.full(n, 16384), duration, weight])


class Replay(Policy):
    """Places each job on a given host at a given window: replays a model schedule in the simulator.

    The observation has no job ids, but the queue holds the arrived, unplaced jobs
    in arrival order, so the slots are matched to jobs from the arrival times.
    A mismatch (a job the model counts as arrived but the simulator does not show)
    raises, since it would mean e_j is wrong.
    """

    name = "Replay"

    def __init__(self, env, inst, k, host):
        super().__init__(env)
        self.inst, self.k, self.host = inst, np.asarray(k), np.asarray(host)
        self.order = sorted(range(inst.n), key=lambda j: (inst.arrival[j], j))
        self.placed = set()

    def __call__(self, obs):
        inst = self.inst
        clock = float(obs["stats"][0])
        window = round((clock - inst.tau0) / inst.window)
        queue = [j for j in self.order if inst.earliest[j] <= window and j not in self.placed]
        visible = queue[:self.env.queue_size]
        shown = int((obs["queue"][:, 0] > 0).sum())
        if shown != len(visible):
            raise AssertionError(f"window {window}: the simulator shows {shown} queued jobs, the model {len(visible)}")
        actions = np.full(self.env.queue_size, self.env.defer_action, dtype=np.int64)
        for slot, j in enumerate(visible):
            if self.k[j] == window:
                actions[slot] = self.host[j]
                self.placed.add(j)
        return actions


def replay(env, inst, table, k, host):
    """Measured waits and invalid actions when the simulator follows the schedule (k, host)."""
    env.load_jobs(table)
    act = Replay(env, inst, k, host)
    obs, info = env.reset(seed=0)
    done = False
    while not done:
        obs, _, done, _, info = env.step(act(obs))
    stats = info["episode_stats"]
    return np.array(stats["waits"]), int(info["invalid_actions"])


def run_policy(env, policy_cls, table):
    """Simulates one policy; returns the measured per-job waits and the placements JSON."""
    env.load_jobs(table)
    act = policy_cls(env)
    obs, info = env.reset(seed=0)
    done = False
    while not done:
        obs, _, done, _, info = env.step(act(obs))
    return np.array(info["episode_stats"]["waits"]), env.sim.placements()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--instances", type=int, default=20)
    p.add_argument("--min-jobs", type=int, default=5)
    p.add_argument("--max-jobs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoints", nargs="*", default=list(DEFAULT_CHECKPOINTS), help="NAME=path of learned actors")
    p.add_argument("--policy-seeds", type=int, default=2, help="sampling seeds per learned policy")
    args = p.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    config = {**DEFAULT_CONFIG, **cluster_config(HOSTS, GPUS), "queueSize": args.max_jobs, **TRAINING_SCALE}
    env = CloudSimGpuEnv(config=config)
    learned = load_all(args.checkpoints, config, hosts_per_agent=1)
    # name -> function(table, seed) -> (waits, placements); baselines are deterministic
    runners = {policy.name: ((lambda t, s, cls=policy: run_policy(env, cls, t)), [0]) for policy in ALL}
    runners.update({lp.name: (lp.run, list(range(args.policy_seeds))) for lp in learned})
    failures = checks = 0
    ratios = {name: [] for name in runners}
    grid_cost = []

    def report(ok, text):
        nonlocal failures, checks
        checks += 1
        failures += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {text}", flush=True)

    try:
        for i in range(args.instances):
            n = int(rng.integers(args.min_jobs, args.max_jobs + 1))
            table = make_table(rng, n, config["placementWindow"])
            inst = GridInstance.from_table(table, HOSTS, GPUS, config)
            tag = f"instance {i} ({n} jobs)"

            cp = solve_cpsat(inst)
            opt = cp.score
            scores = {}
            for name, (run, seeds) in runners.items():
                got = []
                for seed in seeds:
                    label = name if len(seeds) == 1 else f"{name} seed {seed}"
                    waits, placements = run(table, seed)
                    k, host = simulated_schedule(placements, n, inst.window, inst.tau0)
                    # 2. The simulated schedule lives in the model's schedule space, with the same waits
                    errors = ["never placed"] if (k < 0).any() else inst.check(k, host)
                    model_waits = inst.waits(k)
                    same = not errors and np.allclose(waits, model_waits, atol=TOL)
                    report(same, f"{tag} | {label} | schedule feasible in the model, waits = model waits"
                                 + ("" if same else f" | {errors or ''} {waits.round(2).tolist()} vs "
                                                    f"{model_waits.round(2).tolist()}"))
                    # 3. Nobody beats the optimum
                    got.append(float((inst.weight * waits).sum() / inst.weight.sum()))
                    report(got[-1] >= opt - TOL, f"{tag} | {label} | score {got[-1]:.3f} >= optimum {opt:.3f}")
                scores[name] = float(np.mean(got))
                ratios[name].append(scores[name] / opt)

            # 1. Two exact methods agree. The brute force starts from the best policy's score, not CP-SAT's
            bf, _, _ = brute_force(inst, upper=min(scores[policy.name] for policy in ALL))
            report(cp.optimal and abs(cp.score - bf) < 1e-6,
                   f"{tag} | brute force {bf:.3f} = CP-SAT {cp.score:.3f} ({'optimal' if cp.optimal else 'NOT optimal'})")

            # 4. Dropping the grid can only help
            free = solve_cpsat(inst, grid=False)
            report(free.optimal and free.score <= opt + 1e-6,
                   f"{tag} | optimum without the window grid {free.score:.3f} <= with it {opt:.3f}")
            grid_cost.append(opt - free.score)

            # 5. The optimum is a real simulator schedule
            waits, invalid = replay(env, inst, table, cp.start, cp.host)
            same = invalid == 0 and np.allclose(waits, inst.waits(cp.start), atol=TOL)
            report(same, f"{tag} | CP-SAT schedule replayed in the simulator: score "
                         f"{(inst.weight * waits).sum() / inst.weight.sum():.3f}, {invalid} invalid actions")
    finally:
        env.close()
        for lp in learned:
            lp.close()

    print()
    print(f"Score / optimum over {args.instances} instances (1 = optimal):")
    print(f"  {'policy':16s} {'mean':>6s} {'worst':>6s}  optimal on")
    for name, r in sorted(ratios.items(), key=lambda kv: np.mean(kv[1])):
        r = np.array(r)
        print(f"  {name:16s} {r.mean():6.3f} {r.max():6.3f}  {(r < 1 + 1e-6).sum()}/{len(r)}")
    print(f"Cost of deciding at windows (grid optimum - free optimum): mean {np.mean(grid_cost):.2f} s, "
          f"max {np.max(grid_cost):.2f} s of weighted wait.")
    print(f"{checks - failures}/{checks} checks passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
