"""Does the MAPPO trainer learn? PPO on small instances with a known optimum.

validation.algorithms checks the trainer's parts one by one; this checks them
put together. Each instance is small enough for its optimum to be known
exactly (CP-SAT on the window grid, validation/optimum.py, checked against
brute force in tier 1). A fresh actor and critic are trained on one instance
with the trainer's own update (mappo.train: compute_gae, ppo_update), the
auction scheme and one agent per host. Learning one fixed instance is
memorization, not generalization; the question is whether gradient, masks,
reward and coordination together move the policy the right way.

Two families:
  smith   1 host x 4 GPUs, 5 jobs taking the whole host, all queued at the
          first window. The optimum is Smith's order, which WSJF-BestFit
          follows (up to window rounding, see validation.smith).
  tier1   2 hosts x 4 GPUs, 6 jobs of 1-4 GPUs arriving over 6 windows
          (validation.tier1): host choice and fragmentation matter.

Statements, one [PASS]/[FAIL] line each:
  1. From scratch, training improves the policy: the trained greedy score is
     below the untrained policy's mean sampled score (every instance).
  2. Behaviour cloning reproduces its teacher: on smith instances, an actor
     trained with the trainer's BC loss towards WSJF-BestFit decodes to
     WSJF-BestFit's score. This checks the BC targets and loss end to end.
  3. No trained policy is below the optimum (as in the tiers, that would be a bug).

Measured, not checked:
  - From scratch, score / optimum. PPO is a local method: on a smith instance
    the queue order is a local optimum whenever skipping the head job alone
    puts a worse job first; Smith's order then needs several jobs held back
    in the same window, which independent per-job sampling rarely tries.
    This is why the report's actors start from behaviour cloning.
  - Whether the optimum is kept: the clone (optimal where WSJF is) trained by
    PPO alone, without the BC loss, from --seeds random seeds, with the
    report's fine-tuning settings (lr 1e-4, clip 0.1, entropy 0.001) and with
    the from-scratch ones (lr 1e-3, clip 0.2, entropy 0.01). The outcome
    differs between seeds: the policy sometimes drifts away from the optimum
    and does not come back. With the larger steps an update can push every
    placement probability to 0; then no job is placed, every job is rejected
    at maxWait (score = maxWait), and no gradient is left to undo it. PPO's
    clip alone does not prevent this; the report's runs kept a decaying BC
    loss and small steps, which is also why their MAPPO stays close to BC.

    python -m validation.learnability --instances 3
    python -m validation.learnability --families smith --first 1 --instances 1 --mode clone  # one part (~5 min)
"""

from __future__ import annotations

import argparse
import sys
from types import SimpleNamespace

import numpy as np

from cloudsim_gym.instances import cluster_config
from validation.optimum import GridInstance, solve_cpsat
from validation.tier0 import TOL

WINDOW = 10
FAMILIES = {"smith": (1, 4, 5), "tier1": (2, 4, 6)}  # hosts, GPUs per host, jobs
TEACHER = "WSJF-BestFit"


def make_table(family, rng):
    hosts, gpus, n = FAMILIES[family]
    if family == "smith":
        q = rng.integers(1, 9, n) * WINDOW
        w = rng.choice([0.5, 1, 2], n)
        return np.column_stack([np.zeros(n), np.full(n, gpus), np.full(n, 10), np.full(n, 16384), q - 5, w])
    from validation.tier1 import make_table as tier1_table
    return tier1_table(rng, n, WINDOW)


def config_for(family):
    hosts, gpus, n = FAMILIES[family]
    # Durations here are at most 80 s: scale the duration feature to them instead of to 12 h
    return {**cluster_config(hosts, gpus), "queueSize": n, "placementWindow": WINDOW, "schedulingInterval": WINDOW,
            "cpuSeconds": 0, "maxDuration": 100, "maxWait": 2000, "quiet": 1}


class Trainer:
    """The report's actor, critic and update on one GpuClusterMAEnv (env built with teacher=TEACHER)."""

    def __init__(self, env, seed, hp):
        import torch

        from cloudsim_gym.env import HOST_FEATURES
        from cloudsim_gym.marl_env import JOB_DIM
        from mappo.model import Actor, Critic, MultiAgentPolicy, ValueNorm

        torch.manual_seed(seed)
        self.env, self.hp = env, hp
        self.actor = Actor(JOB_DIM, HOST_FEATURES, env.ctx_dim, hp.hidden)
        self.critic = Critic(JOB_DIM, HOST_FEATURES, env.state_dim)
        self.vnorm = ValueNorm()
        self.policy = MultiAgentPolicy(self.actor, "auction", env.g)
        self.params = list(self.actor.parameters()) + list(self.critic.parameters())
        self.opt = torch.optim.Adam(self.params, lr=hp.lr, eps=1e-5)

    def load(self, other: "Trainer"):
        """Starts from another trainer's actor, critic and value statistics (with a fresh optimizer)."""
        self.actor.load_state_dict(other.actor.state_dict())
        self.critic.load_state_dict(other.critic.state_dict())
        self.vnorm.load_state_dict(other.vnorm.state_dict())

    def train(self, table, iters, steps, bc=0.0):
        """iters PPO iterations of `steps` decisions on one job table; bc > 0 adds the trainer's BC loss."""
        import torch

        from mappo.evaluate import to_tensors
        from mappo.train import compute_gae, make_value_fn, ppo_update

        env, k = self.env, self.env.k
        keys = ("job", "hosts", "mask", "ctx", "sh", "sg", "act", "logp", "val", "rew", "done", "teacher")
        arrays, _ = env.reset_arrays(table)
        for _ in range(iters):
            buf = {key: [] for key in keys}
            for _ in range(steps):
                job_rep, hosts, mask, ctx, job = to_tensors([arrays])
                sh = torch.as_tensor(arrays["state_hosts"])[None]
                sg = torch.as_tensor(arrays["state_glob"])[None]
                with torch.no_grad():
                    dist = self.policy.dist(job_rep, hosts, mask, ctx)
                    act = dist.sample()
                    logp = dist.log_prob(act).sum(-1)
                    value = self.vnorm.denormalize(self.critic(job, sh, sg))
                teacher = torch.as_tensor(arrays["teacher"]).view(1, 1, k)
                arrays, reward, done, _ = env.step_arrays(act.view(k).numpy())
                for key, x in (("job", job), ("hosts", hosts.view(1, env.g, *hosts.shape[1:])),
                               ("mask", mask.view(1, env.g, *mask.shape[1:])), ("ctx", ctx.view(1, env.g, -1)),
                               ("sh", sh), ("sg", sg), ("act", act.view(1, 1, k)), ("logp", logp.view(1, 1)),
                               ("val", value), ("teacher", teacher)):
                    buf[key].append(x)
                buf["rew"].append(torch.tensor([reward], dtype=torch.float32))
                buf["done"].append(torch.tensor([float(done)]))
                if done:
                    arrays, _ = env.reset_arrays(table)
            b = {key: torch.stack(v) for key, v in buf.items()}
            with torch.no_grad():
                _, _, _, _, job = to_tensors([arrays])
                last = self.vnorm.denormalize(self.critic(job, torch.as_tensor(arrays["state_hosts"])[None],
                                                          torch.as_tensor(arrays["state_glob"])[None]))
            adv = compute_gae(b["rew"], b["val"], b["done"], last, self.hp.gamma, self.hp.lam)
            returns = adv + b["val"]
            self.vnorm.update(returns.flatten())
            flat = {key: v.reshape(steps, *v.shape[2:]) for key, v in b.items()}
            ppo_update(self.policy, make_value_fn(self.critic, "central", env.g), self.vnorm, self.opt, self.params, flat, adv.reshape(steps),
                       returns.reshape(steps), k, self.hp, bc_weight=bc)

    def score(self, table, inst, greedy, seed=0):
        """Priority-weighted mean wait of one episode (the tiers' score)."""
        import torch

        from mappo.evaluate import greedy_actions, to_tensors

        env = self.env
        arrays, _ = env.reset_arrays(table)
        done = False
        with torch.no_grad(), torch.random.fork_rng():
            torch.manual_seed(seed)
            while not done:
                job_rep, hosts, mask, ctx, _ = to_tensors([arrays])
                dist = self.policy.dist(job_rep, hosts, mask, ctx)
                a = greedy_actions(dist.probs) if greedy else dist.sample()
                arrays, _, done, info = env.step_arrays(a.view(env.k).numpy())
        waits = np.array(info["episode_stats"]["waits"])
        return float((inst.weight * waits).sum() / inst.weight.sum())

    def sampled(self, table, inst, seeds=20):
        return float(np.mean([self.score(table, inst, greedy=False, seed=s) for s in range(seeds)]))


def baseline_score(env, table, inst, name):
    from cloudsim_gym.baselines import ALL
    from validation.tier1 import run_policy

    waits, _ = run_policy(env.base, next(c for c in ALL if c.name == name), table)
    return float((inst.weight * waits).sum() / inst.weight.sum())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--families", nargs="*", default=list(FAMILIES), choices=list(FAMILIES))
    p.add_argument("--instances", type=int, default=3, help="instances per family")
    p.add_argument("--first", type=int, default=0, help="index of the first instance (to split a run)")
    p.add_argument("--mode", choices=("all", "scratch", "clone"), default="all",
                   help="scratch: statement 1 only; clone: statement 2 and the drift measurement only")
    p.add_argument("--seeds", type=int, default=3, help="PPO seeds per setting from the clone")
    p.add_argument("--iters", type=int, default=200, help="PPO iterations from scratch")
    p.add_argument("--bc-iters", type=int, default=60, help="behaviour-cloning iterations (statement 2)")
    p.add_argument("--ppo-iters", type=int, default=100, help="PPO iterations after cloning")
    p.add_argument("--steps", type=int, default=64, help="decisions per iteration")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--ent", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    import torch

    from cloudsim_gym.marl_env import GpuClusterMAEnv

    torch.set_num_threads(2)
    hp = SimpleNamespace(lr=args.lr, gamma=1.0, lam=0.95, clip=0.2, ent=args.ent, vf=0.5, epochs=4, minibatches=4,
                         max_grad=1.0, hidden=64)
    # The report's fine-tuning settings (runs/ftbc_*/best.pt: lr 1e-4, clip 0.1, entropy 0.001)
    finetune = SimpleNamespace(**{**vars(hp), "lr": 1e-4, "clip": 0.1, "ent": 0.001})
    failures = checks = 0

    def report(ok, text):
        nonlocal failures, checks
        checks += 1
        failures += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {text}", flush=True)

    rows = []
    for family in args.families:
        hosts, gpus, n = FAMILIES[family]
        config = config_for(family)
        env = GpuClusterMAEnv(hosts_per_agent=1, seed=0, config=config, coord="auction", teacher=TEACHER,
                              java_opts=("-Xmx256m", "-XX:+UseSerialGC"))
        rng = np.random.default_rng([args.seed, len(family)])
        try:
            for i in range(args.first + args.instances):
                table = make_table(family, rng)
                if i < args.first:
                    continue
                inst = GridInstance.from_table(table, hosts, gpus, config)
                opt = solve_cpsat(inst).score
                fcfs, wsjf = (baseline_score(env, table, inst, name) for name in ("FCFS", TEACHER))
                tag = f"{family} {i} ({n} jobs, optimum {opt:.2f} s)"

                before = after = None
                if args.mode != "clone":
                    scratch = Trainer(env, seed=args.seed + i, hp=hp)
                    before = scratch.sampled(table, inst)
                    scratch.train(table, args.iters, args.steps)
                    after = scratch.score(table, inst, greedy=True)
                    report(after < before,
                           f"{tag} | from scratch: trained greedy {after:.2f} s < untrained {before:.2f} s")
                    report(after >= opt - TOL, f"{tag} | from scratch: trained greedy {after:.2f} s >= optimum")
                cloned, kept = None, {}
                if args.mode != "scratch" and family == "smith":
                    clone = Trainer(env, seed=args.seed + i, hp=hp)
                    clone.train(table, args.bc_iters, args.steps, bc=1.0)
                    cloned = clone.score(table, inst, greedy=True)
                    report(abs(cloned - wsjf) <= TOL, f"{tag} | cloned from WSJF-BestFit: {cloned:.2f} s = "
                                                      f"WSJF-BestFit {wsjf:.2f} s")
                    report(cloned >= opt - TOL, f"{tag} | cloned {cloned:.2f} s >= optimum")
                    if wsjf <= opt + TOL:
                        for label, settings in (("report", finetune), ("lr 1e-3", hp)):
                            kept[label] = []
                            for r in range(args.seeds):
                                tuned = Trainer(env, seed=args.seed + i + 100 * (r + 1), hp=settings)
                                tuned.load(clone)
                                tuned.train(table, args.ppo_iters, args.steps)
                                kept[label].append(tuned.score(table, inst, greedy=True))
                                report(kept[label][-1] >= opt - TOL,
                                       f"{tag} | PPO from the clone ({label} settings, seed {r}) "
                                       f"{kept[label][-1]:.2f} s >= optimum")
                rows.append((f"{family} {i}", opt, fcfs, wsjf, before, after, cloned, kept))
        finally:
            env.close()

    print()
    fmt = (lambda x: f"{x:8.2f}" if x is not None else f"{'-':>8s}")
    print(f"  {'instance':9s} {'optimum':>8s} {'FCFS':>8s} {'WSJF':>8s} {'untrained':>9s} {'scratch':>8s} "
          f"{'cloned':>8s}  PPO from the clone, per seed")
    for name, opt, fcfs, wsjf, before, after, cloned, kept in rows:
        runs = "; ".join(f"{label}: " + ", ".join(f"{x:.2f}" for x in xs) for label, xs in kept.items())
        print(f"  {name:9s} {opt:8.2f} {fcfs:8.2f} {wsjf:8.2f} {fmt(before):>9s} {fmt(after)} {fmt(cloned)}  {runs}")
    print(f"{checks - failures}/{checks} checks passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
