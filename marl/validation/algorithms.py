"""The algorithms against their definitions: the baselines and the parts of MAPPO.

The tiers check what the simulator does with a policy's decisions; this module
checks the decisions themselves. Each statement below can fail, and prints one
[PASS]/[FAIL] line:

Baselines (cloudsim_gym/baselines.py), on random observations and on
observations recorded from Philly runs, against a reference written from the
textbook definitions on whole-GPU counts (no Capacity tracker):
  1. Every baseline takes exactly the decisions of its reference: queue order
     (arrival, shortest duration, highest priority, smallest duration/priority,
     ties by arrival), host choice (lowest index, fewest or most GPUs left),
     and FCFS stops at the first job that does not fit.
  2. RandomValid only picks hosts where the job fits.
  3. No baseline over-commits a host within a window, and every baseline but
     FCFS leaves no deferred job that would still fit somewhere.

MAPPO (mappo/model.py, mappo/train.py, cloudsim_gym/marl_env.py):
  4. Masked (job, host) pairs have probability exactly 0 and are never
     sampled; an empty queue slot always abstains.
  5. The auction combines the agents correctly: global host g*Hg+h carries
     agent g's score for its host h, and "wait" is the mean of their abstain scores.
  6. The auction coordinator places a job iff its chosen host still has room
     after the earlier placements of the window, and never over-commits.
  7. The behaviour-cloning targets are faithful: turning a baseline's
     decisions into auction actions and back through the coordinator gives
     the baseline's placements.
  8. compute_gae equals the definition A_t = sum_l (gamma lambda)^l delta_{t+l}
     cut at episode ends, and with lambda = 1, V = 0 it is the discounted return.
  9. The clipped surrogate has PPO's value and gradient: -A inside the clip
     range, 0 once the ratio is clipped in the direction the advantage pushes.
 10. The update recomputes exactly the log-probabilities stored at collection
     (ratio = 1 before the first step), through the (env, agent, slot) reshapes.
 11. Value normalization is invertible and tracks the target statistics.

    python -m validation.algorithms
"""

from __future__ import annotations

import argparse
import sys
from types import SimpleNamespace

import numpy as np

from cloudsim_gym.baselines import ALL, FCFS, RandomValid
from cloudsim_gym.capacity import DURATION, GPUS, MEM, PRIORITY, SM, VALID

HOSTS = 8
GPUS_PER_HOST = 8
QUEUE = 16


# ------------------------------------------------------------ observations

def random_obs(rng, hosts=HOSTS, p=GPUS_PER_HOST, k=QUEUE):
    """A window's observation with whole-GPU jobs: idle pGPUs per host, a queue prefix of valid jobs."""
    idle = rng.integers(0, p + 1, hosts)
    n = int(rng.integers(0, k + 1))
    queue = np.zeros((k, 7), np.float32)
    gpus = rng.choice([1, 2, 4, 8], n, p=[0.5, 0.2, 0.15, 0.15])
    queue[:n, VALID] = 1
    queue[:n, GPUS] = gpus / p
    queue[:n, SM] = 1
    queue[:n, MEM] = 1
    # Few distinct values, so that ties in every ordering key occur
    queue[:n, DURATION] = rng.integers(1, 6, n) / 10
    queue[:n, PRIORITY] = rng.choice([0.5, 1, 2], n)
    return make_obs(idle, queue, p)


def make_obs(idle, queue, p):
    free = (idle / p).astype(np.float32)
    hosts = np.column_stack([free, free, free, np.ones_like(free), np.zeros_like(free)]).astype(np.float32)
    need = np.rint(queue[:, GPUS] * p)
    mask = ((queue[:, VALID, None] > 0) & (idle[None, :] >= need[:, None])).astype(np.int8)
    return {"hosts": hosts, "queue": queue, "mask": mask, "stats": np.zeros(16)}


def recorded_obs(slices=3, seed=0):
    """Observations met by BestFit and WSJF-BestFit on Philly test slices (8 hosts x 8 pGPUs, queue 16)."""
    from cloudsim_gym import CloudSimGpuEnv
    from cloudsim_gym.baselines import BestFit, WSJFBestFit
    from cloudsim_gym.instances import cluster_config
    from mappo.workload import TEST, PhillySlices

    config = {**cluster_config(HOSTS, GPUS_PER_HOST), "queueSize": QUEUE, "placementWindow": 60,
              "schedulingInterval": 60, "maxDuration": 12 * 3600, "maxWait": 24 * 3600, "quiet": 1}
    env = CloudSimGpuEnv(config=config)
    tables = PhillySlices(HOSTS * GPUS_PER_HOST, GPUS_PER_HOST).fixed(slices, period=TEST, load=1.3, seed=seed)
    out = []
    try:
        for table, _ in tables:
            for cls in (BestFit, WSJFBestFit):
                env.load_jobs(table)
                act = cls(env)
                obs, _ = env.reset(seed=0)
                done = False
                while not done:
                    out.append({key: np.array(v) for key, v in obs.items()})
                    obs, _, done, _, _ = env.step(act(obs))
    finally:
        env.close()
    return out


class Stub:
    """What a baseline reads from its environment."""

    def __init__(self, hosts=HOSTS, p=GPUS_PER_HOST, k=QUEUE):
        self.queue_size, self.defer_action, self.pgpus_per_host, self.num_hosts = k, hosts, p, hosts


# ---------------------------------------------------------- the reference

ORDER_KEYS = {
    "FCFS": None, "FirstFit": None, "BestFit": None, "WorstFit": None, "RandomValid": None,
    "SJF-BestFit": lambda d, w: d,
    "Priority-BestFit": lambda d, w: -w,
    "WSJF-BestFit": lambda d, w: d / w,
    "PABFD": None,  # largest job first: sorted below
    # With every host's CPU and RAM free (as in these observations) nothing is stranded: WSJF-BestFit
    "WSJF-StrandFit": lambda d, w: d / w,
}
HOST_RULE = {"FCFS": "first", "FirstFit": "first", "BestFit": "fewest", "SJF-BestFit": "fewest",
             "Priority-BestFit": "fewest", "WSJF-BestFit": "fewest", "WorstFit": "most", "RandomValid": "any",
             "PABFD": "least power", "WSJF-StrandFit": "fewest"}


def reference(name, obs, p, chosen=None):
    """The policy's decisions from its definition, on integer free-GPU counts. RandomValid follows the
    hosts it chose (chosen) where they fit, and gets -1 (a mismatch) where they do not."""
    free = [int(round(x * p)) for x in obs["hosts"][:, 2]]
    queue = obs["queue"]
    jobs = [k for k in range(len(queue)) if queue[k, VALID] > 0]
    key = ORDER_KEYS[name]
    if key is not None:
        # Python's sort is stable: equal keys keep arrival order
        jobs = sorted(jobs, key=lambda k: key(float(queue[k, DURATION]), float(queue[k, PRIORITY])))
    if name == "PABFD":
        jobs = sorted(jobs, key=lambda k: -float(queue[k, GPUS]))
    # PABFD: a host is off when all its GPUs are free and no core is held; waking it costs 118 W, each GPU 12.5 W
    off = [free[h] == p and obs["hosts"][h, 3] >= 1 - 1e-6 for h in range(len(free))]
    actions = [len(free)] * len(queue)
    for k in jobs:
        need = int(round(queue[k, GPUS] * p))
        fit = [h for h in range(len(free)) if obs["mask"][k, h] and free[h] >= need]
        if not fit:
            if name == "FCFS":
                break
            continue
        rule = HOST_RULE[name]
        if rule == "any":
            h = int(chosen[k]) if chosen[k] in fit else -1
        elif rule == "first":
            h = fit[0]
        elif rule == "fewest":
            h = min(fit, key=lambda h: (free[h] - need, h))
        elif rule == "least power":
            h = min(fit, key=lambda h: (118.0 * (off[h] and free[h] == p) + 12.5 * need, free[h] - need, h))
        else:
            h = min(fit, key=lambda h: (-(free[h] - need), h))
        actions[k] = h
        if h >= 0:
            free[h] -= need
    return actions


def committed(obs, actions, p):
    """GPUs placed per host by actions, and the free GPUs left."""
    free = np.rint(obs["hosts"][:, 2] * p).astype(int)
    hosts = len(free)
    for k, h in enumerate(actions):
        if 0 <= h < hosts:
            free[h] -= int(round(obs["queue"][k, GPUS] * p))
    return free


# ---------------------------------------------------------------- checks

class Report:
    def __init__(self):
        self.checks = self.failures = 0

    def __call__(self, ok, text):
        self.checks += 1
        self.failures += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {text}", flush=True)


def check_baselines(report, observations, label, p=GPUS_PER_HOST):
    stub = Stub(hosts=observations[0]["hosts"].shape[0], p=p, k=observations[0]["queue"].shape[0])
    for cls in ALL:
        policy = cls(stub) if cls is not RandomValid else cls(stub, seed=0)
        mismatches, overcommit, idle_left = 0, 0, 0
        first_bad = None
        for i, obs in enumerate(observations):
            got = policy(obs)
            bad = list(got) != reference(cls.name, obs, p, chosen=got)
            mismatches += bad
            if bad and first_bad is None:
                first_bad = i
            free = committed(obs, got, p)
            overcommit += bool((free < 0).any())
            if cls is not FCFS:
                need = np.rint(obs["queue"][:, GPUS] * p)
                deferred = (obs["queue"][:, VALID] > 0) & (got == stub.defer_action)
                idle_left += bool((deferred[:, None] & (obs["mask"] > 0) & (free[None, :] >= need[:, None])).any())
        n = len(observations)
        what = "places a job iff it fits, on a fitting host" if cls is RandomValid else "= its reference"
        report(mismatches == 0, f"{label} | {cls.name} | {what} on {n - mismatches}/{n} observations"
                                + ("" if first_bad is None else f" (first mismatch: observation {first_bad})"))
        report(overcommit == 0 and idle_left == 0,
               f"{label} | {cls.name} | over-committed windows {overcommit}"
               + ("" if cls is FCFS else f", windows leaving a fitting job deferred {idle_left}"))


def check_strandfit(report, p=GPUS_PER_HOST):
    """A hand case where packing by SMs alone strands GPUs behind exhausted CPUs.

    Host 0 has 4 idle pGPUs and 12% of its cores free; host 1 has 6 idle pGPUs and 90% free.
    The job takes 1 whole pGPU and 10% of a host's cores, and another queued job needs 10% too.
    BestFit picks host 0 (3 pGPUs left), which leaves 2% of the cores: its 3 pGPUs are stranded.
    WSJF-StrandFit picks host 1 (nothing stranded)."""
    from cloudsim_gym.baselines import WSJFBestFit, WSJFStrandFit

    idle = np.array([4.0, 6.0])
    queue = np.zeros((2, 7), np.float32)
    queue[:, VALID], queue[:, GPUS], queue[:, SM], queue[:, MEM] = 1, 1 / p, 1, 1
    queue[:, DURATION], queue[:, PRIORITY] = [0.1, 0.5], 1
    hosts = np.column_stack([idle / p, idle / p, idle / p, [0.12, 0.90], [0, 0]]).astype(np.float32)
    obs = {"hosts": hosts, "queue": queue, "mask": np.ones((2, 2), np.int8), "stats": np.zeros(16),
           "host_ram": np.ones(2, np.float32), "demand": np.array([[0.10, 0.01], [0.10, 0.01]], np.float32)}
    stub = Stub(hosts=2, p=p, k=2)
    best, strand = WSJFBestFit(stub)(obs), WSJFStrandFit(stub)(obs)
    report(best[0] == 0 and strand[0] == 1,
           f"hand case | first job: WSJF-BestFit host {best[0]} (strands 3 pGPUs), WSJF-StrandFit host {strand[0]} (strands none)")


def actor_inputs(rng, b, g, hg, k, ctx_dim=13):
    import torch

    job = torch.as_tensor(rng.random((b, k, 8)), dtype=torch.float32)
    valid = rng.random((b, k)) < 0.7
    job[..., 0] = torch.as_tensor(valid, dtype=torch.float32)
    hosts = torch.as_tensor(rng.random((b * g, hg, 5)), dtype=torch.float32)
    mask = torch.as_tensor(rng.random((b * g, k, hg)) < 0.5, dtype=torch.float32)
    ctx = torch.as_tensor(rng.random((b * g, ctx_dim)), dtype=torch.float32)
    job_rep = job[:, None].expand(b, g, k, 8).reshape(b * g, k, 8)
    return job, job_rep, hosts, mask, ctx


def check_mappo(report, seed=0):
    import torch

    from cloudsim_gym.marl_env import GpuClusterMAEnv
    from mappo.model import Actor, MultiAgentPolicy, ValueNorm
    from mappo.train import clipped_surrogate, compute_gae, evaluate_actions

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    b, g, hg, k = 32, 2, 4, QUEUE
    actor = Actor(8, 5, 13)

    # 4. Masking
    job, job_rep, hosts, mask, ctx = actor_inputs(rng, b, g, hg, k)
    with torch.no_grad():
        probs = actor.dist(job_rep, hosts, mask, ctx).probs
        blocked = (mask < 0.5) | (job_rep[..., :1] < 0.5)
        draws = actor.dist(job_rep, hosts, mask, ctx).sample((2000,))
    on_host = draws < hg
    picked_blocked = blocked.expand(2000, *blocked.shape).gather(-1, draws.clamp(max=hg - 1)[..., None])[..., 0] & on_host
    empty = job_rep[..., 0] < 0.5
    worst = float(probs[..., :hg][blocked].max())
    report(worst == 0.0 and not bool(picked_blocked.any()),
           f"actor | {int(blocked.sum())} masked pairs: max probability {worst:.1e}, "
           f"sampled {int(picked_blocked.sum())} times in 2000 draws")
    report(bool(torch.allclose(probs[empty][:, hg], torch.ones(int(empty.sum())))),
           f"actor | {int(empty.sum())} empty slots abstain with probability 1")

    # 5. Auction layout
    policy = MultiAgentPolicy(actor, "auction", g)
    with torch.no_grad():
        per = actor.logits(job_rep, hosts, mask, ctx).view(b, g, k, hg + 1)
        comb = policy.logits(job_rep, hosts, mask, ctx)
    expect = torch.cat([per[..., :hg].permute(0, 2, 1, 3).reshape(b, k, g * hg), per[..., hg].mean(1)[..., None]], -1)
    by_hand = all(torch.equal(comb[i, s, gg * hg + h], per[i, gg, s, h])
                  for i in range(2) for s in range(k) for gg in range(g) for h in range(hg))
    report(by_hand and bool(torch.allclose(comb, expect)),
           f"auction | global host g*Hg+h = agent g's host h, wait = mean abstain ({b} x {k} x {g * hg + 1} logits)")

    # 6, 7. Coordinator and behaviour-cloning targets, on random whole-GPU observations
    env = GpuClusterMAEnv.__new__(GpuClusterMAEnv)
    env.k, env.p, env.coord, env.base = QUEUE, GPUS_PER_HOST, "auction", Stub()
    bad_place = overcommit = 0
    trials = 3000
    for _ in range(trials):
        obs = random_obs(rng)
        env._obs = obs
        actions = rng.integers(0, HOSTS + 1, QUEUE)
        java = env.coordinate_auction(actions)
        free = np.rint(obs["hosts"][:, 2] * GPUS_PER_HOST).astype(int)
        for s in range(QUEUE):
            need = int(round(obs["queue"][s, GPUS] * GPUS_PER_HOST))
            h = int(actions[s])
            fits = obs["queue"][s, VALID] > 0 and h < HOSTS and obs["mask"][s, h] and free[h] >= need
            bad_place += bool(fits) != (java[s] == h and h < HOSTS)
            if java[s] < HOSTS:
                free[java[s]] -= need
        overcommit += bool((free < 0).any())
    report(bad_place == 0 and overcommit == 0,
           f"coordinator | placed iff the chosen host still fits: {bad_place} wrong decisions, "
           f"{overcommit} over-committed windows in {trials} random windows")
    stub = Stub()
    wrong = 0
    teachers = [cls for cls in ALL if cls is not RandomValid]
    for cls in teachers:
        policy_b = cls(stub)
        for _ in range(500):
            obs = random_obs(rng)
            env._obs = obs
            java = policy_b(obs)
            wrong += not np.array_equal(env.coordinate_auction(env.teacher_actions(java)), java)
    report(wrong == 0, f"BC targets | coordinator(teacher actions) = the baseline's placements, "
                       f"{len(teachers) * 500 - wrong}/{len(teachers) * 500} windows")

    # 8. GAE
    t_len, w = 40, 3
    rew = torch.as_tensor(rng.normal(size=(t_len, w)), dtype=torch.float32)
    val = torch.as_tensor(rng.normal(size=(t_len, w)), dtype=torch.float32)
    done = torch.as_tensor(rng.random((t_len, w)) < 0.1, dtype=torch.float32)
    last = torch.as_tensor(rng.normal(size=w), dtype=torch.float32)
    gamma, lam = 0.97, 0.9
    adv = compute_gae(rew, val, done, last, gamma, lam)
    ref = torch.zeros_like(adv)
    for e in range(w):
        for t in range(t_len):
            total, factor = 0.0, 1.0
            for u in range(t, t_len):
                nxt = (last[e] if u == t_len - 1 else val[u + 1, e]) * (1 - done[u, e])
                total += factor * (rew[u, e] + gamma * nxt - val[u, e])
                if done[u, e]:
                    break
                factor *= gamma * lam
            ref[t, e] = total
    mc = compute_gae(rew, torch.zeros_like(val), done, torch.zeros(w), gamma, 1.0)
    ret = torch.zeros_like(rew)
    running = torch.zeros(w)
    for t in reversed(range(t_len)):
        running = rew[t] + gamma * running * (1 - done[t])
        ret[t] = running
    report(bool(torch.allclose(adv, ref, atol=1e-5)) and bool(torch.allclose(mc, ret, atol=1e-5)),
           f"GAE | = definition (max diff {float((adv - ref).abs().max()):.1e}); lambda=1, V=0 gives the "
           f"discounted return (max diff {float((mc - ret).abs().max()):.1e})")

    # 9. Clipped surrogate
    clip = 0.2
    ratio = torch.tensor([0.5, 0.9, 1.0, 1.1, 1.5, 0.5, 0.9, 1.1, 1.5], requires_grad=True)
    a = torch.tensor([1.0, 1, 1, 1, 1, -1, -1, -1, -1])
    loss = clipped_surrogate(ratio, a, clip)
    loss.backward()
    n = len(a)
    # Clipped (zero gradient): A > 0 and ratio > 1 + clip; A < 0 and ratio < 1 - clip
    expect_grad = torch.tensor([-1, -1, -1, -1, 0, 0, 1, 1, 1]) / n
    expect_val = -torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a).mean()
    report(bool(torch.allclose(ratio.grad, expect_grad.float())) and float(loss) == float(expect_val),
           f"PPO clip | gradient {[round(float(x) * n) for x in ratio.grad]} x 1/{n} = "
           f"{[int(x * n) for x in expect_grad]} x 1/{n}")

    # 10. Stored and recomputed log-probabilities, with the trainer's reshapes (T steps x W envs)
    from mappo.evaluate import to_tensors
    t_len, w = 5, 3
    buf = {key: [] for key in ("job", "hosts", "mask", "ctx", "act", "logp")}
    for _ in range(t_len):
        arrays = []
        for _ in range(w):
            j, _, hs, ms, cx = actor_inputs(rng, 1, g, hg, k)
            arrays.append({"job": j[0].numpy(), "hosts": hs.view(g, hg, 5).numpy(),
                           "mask": ms.view(g, k, hg).numpy(), "ctx": cx.view(g, -1).numpy()})
        job_rep, hosts, mask, ctx, job = to_tensors(arrays)
        with torch.no_grad():
            dist = policy.dist(job_rep, hosts, mask, ctx)
            act = dist.sample()
            logp = dist.log_prob(act).sum(-1)
        s = policy.samples_per_env
        for key, x in (("job", job), ("hosts", hosts.view(w, g, *hosts.shape[1:])),
                       ("mask", mask.view(w, g, *mask.shape[1:])), ("ctx", ctx.view(w, g, -1)),
                       ("act", act.view(w, s, k)), ("logp", logp.view(w, s))):
            buf[key].append(x)
    nn_ = t_len * w
    flat = {key: torch.stack(v).reshape(nn_, *torch.stack(v).shape[2:]) for key, v in buf.items()}
    idx = torch.randperm(nn_)
    with torch.no_grad():
        _, new_logp = evaluate_actions(policy, flat, idx, k)
    diff = float((new_logp - flat["logp"][idx].reshape(-1)).abs().max())
    report(diff < 1e-5, f"PPO ratio | recomputed log-probabilities = stored ones, max diff {diff:.1e} "
                        f"({nn_} steps, shuffled)")

    # 11. Value normalization
    vn = ValueNorm()
    x = torch.as_tensor(rng.normal(50, 7, 4096), dtype=torch.float32)
    for chunk in x.chunk(64):
        vn.update(chunk)
    mean, std = vn._stats()
    back = float((vn.denormalize(vn.normalize(x)) - x).abs().max())
    report(back < 1e-3 and abs(float(mean) - 50) < 1.5 and abs(float(std) - 7) < 1.5,
           f"ValueNorm | denormalize(normalize(x)) = x (max diff {back:.1e}); tracked mean {float(mean):.1f} "
           f"(true 50), std {float(std):.1f} (true 7)")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--random", type=int, default=5000, help="random observations for the baselines")
    p.add_argument("--slices", type=int, default=3, help="Philly slices to record observations from (0: none)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    report = Report()
    rng = np.random.default_rng(args.seed)
    check_baselines(report, [random_obs(rng) for _ in range(args.random)], "random")
    check_strandfit(report)
    if args.slices:
        recorded = recorded_obs(args.slices, args.seed)
        check_baselines(report, recorded, "Philly")
    try:
        import torch  # noqa: F401
    except ImportError:
        print("(skipping the MAPPO checks: no torch)")
    else:
        check_mappo(report, args.seed)
    print(f"{report.checks - report.failures}/{report.checks} checks passed.")
    return 1 if report.failures else 0


if __name__ == "__main__":
    sys.exit(main())
