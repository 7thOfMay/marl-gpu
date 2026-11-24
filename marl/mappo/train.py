"""MAPPO training on GPUCloudSim with Philly workloads.

    python -m mappo.train --iters 400 --workers 4 --name run1

Each worker process runs one GpuClusterMAEnv (its own JVM). Every iteration
collects --steps decisions per worker with the shared stochastic actor, then
runs PPO epochs on the batch: clipped policy loss per agent, a centralized
critic on the global state, GAE advantages shared by the agents (they share
the reward), value normalization and an entropy bonus. Every --eval-every
iterations the actor is evaluated (sampling, fixed seeds) on fixed validation slices and the
best checkpoint is kept in runs/<name>/best.pt.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cloudsim_gym.env import HOST_FEATURES
from cloudsim_gym.marl_env import JOB_DIM, GpuClusterMAEnv

from .evaluate import baseline_results, env_config, run_actor, summarize, to_tensors, with_score
from .model import Actor, Critic, LocalCritic, MultiAgentPolicy, ValueNorm
from .vec_env import VecEnv
from .workload import EVAL_LOAD, VAL, WORKLOADS, make_slices

RUNS = Path(__file__).resolve().parents[1] / "runs"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="mappo")
    p.add_argument("--iters", type=int, default=400)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--steps", type=int, default=128, help="decisions per worker per iteration")
    p.add_argument("--hosts", type=int, default=16)
    p.add_argument("--cards", type=int, default=2, help="A16 cards per host (4 pGPUs each)")
    p.add_argument("--hosts-per-agent", type=int, default=4)
    p.add_argument("--coord", choices=("claim", "auction"), default="auction",
                   help="how the agents' decisions are combined (see cloudsim_gym/marl_env.py)")
    p.add_argument("--hours", type=float, default=4, help="length of a Philly slice")
    p.add_argument("--workload", choices=WORKLOADS, default="training",
                   help="training (Philly), inference (Alibaba 2025) or mixed")
    p.add_argument("--inference-share", type=float, default=0.3, help="share of the load from inference jobs (mixed)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--ent", type=float, default=0.01)
    p.add_argument("--vf", type=float, default=0.5)
    p.add_argument("--max-grad", type=float, default=1.0)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-slices", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--init", help="start the actor from this checkpoint, e.g. runs/bc_wsjf/best.pt")
    p.add_argument("--bc", type=float, default=0.0,
                   help="weight of a cross-entropy loss towards --teacher's actions on the visited states")
    p.add_argument("--bc-decay", type=float, default=1.0, help="multiply --bc by this every iteration")
    p.add_argument("--teacher", default="WSJF-BestFit")
    p.add_argument("--critic", choices=("central", "local"), default="central",
                   help="central: MAPPO's critic on the global state; local: one value per agent from its own "
                        "view only (IPPO / decentralized training), the agents' values averaged into the baseline")
    p.add_argument("--critic-warmup", type=int, default=0,
                   help="iterations at the start that update only the critic (useful with --init)")
    return p.parse_args()


def stack(arrays_list, key):
    return np.stack([a[key] for a in arrays_list])


def compute_gae(rew, val, done, last, gamma, lam):
    """GAE advantages; rew, val, done (T, W), last (W,) the value after the last step.
    done[t] = 1 means the episode ended at step t (no bootstrap through it)."""
    steps = rew.shape[0]
    adv = torch.zeros_like(rew)
    gae = torch.zeros_like(last)
    for t in reversed(range(steps)):
        nxt = last if t == steps - 1 else val[t + 1]
        nonterminal = 1.0 - done[t]
        delta = rew[t] + gamma * nxt * nonterminal - val[t]
        gae = delta + gamma * lam * nonterminal * gae
        adv[t] = gae
    return adv


def clipped_surrogate(ratio, adv, clip):
    """PPO's clipped policy loss (to minimize)."""
    return -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()


def evaluate_actions(policy, flat, idx, k):
    """The current policy on buffer rows idx: (distribution, log-probability of the stored actions)."""
    g, s = policy.g, policy.samples_per_env
    m = len(idx)
    jb = flat["job"][idx]
    job_rep = jb[:, None].expand(m, g, *jb.shape[1:]).reshape(m * g, *jb.shape[1:])
    dist = policy.dist(job_rep, flat["hosts"][idx].reshape(m * g, *flat["hosts"].shape[2:]),
                       flat["mask"][idx].reshape(m * g, *flat["mask"].shape[2:]),
                       flat["ctx"][idx].reshape(m * g, -1))
    return dist, dist.log_prob(flat["act"][idx].reshape(m * s, k)).sum(-1)


def make_value_fn(critic, kind, groups):
    """One value per env step from either critic: value(job, hosts, ctx, state_hosts, state_glob), where
    hosts and ctx are flattened over (env, agent). The local critic's per-agent values are averaged:
    the agents share one reward, so each agent's value estimates the same return from its own view."""
    if kind == "central":
        return lambda job, hosts, ctx, sh, sg: critic(job, sh, sg)

    def local(job, hosts, ctx, sh, sg):
        b = job.shape[0]
        job_rep = job[:, None].expand(b, groups, *job.shape[1:]).reshape(b * groups, *job.shape[1:])
        return critic(job_rep, hosts, ctx).view(b, groups).mean(dim=1)
    return local


def ppo_update(policy, critic, vnorm, opt, params, flat, adv_flat, ret_flat, k, hp, bc_weight=0.0,
               critic_only=False):
    """PPO epochs on one batch of n steps (flat: buffer keys, leading dim n). critic: a value function
    from make_value_fn. hp: clip, ent, vf, epochs, minibatches, max_grad. Returns (policy loss, value
    loss, entropy) per minibatch."""
    s = policy.samples_per_env
    n = len(adv_flat)
    stats = []
    for _ in range(hp.epochs):
        for idx in torch.randperm(n).chunk(hp.minibatches):
            m = len(idx)
            jb = flat["job"][idx]
            dist, new_logp = evaluate_actions(policy, flat, idx, k)
            ratio = torch.exp(new_logp - flat["logp"][idx].reshape(m * s))
            a = adv_flat[idx]
            a = ((a - a.mean()) / (a.std() + 1e-8)).repeat_interleave(s)
            policy_loss = clipped_surrogate(ratio, a, hp.clip)
            entropy = dist.entropy().mean()
            g = policy.g
            v_pred = critic(jb, flat["hosts"][idx].reshape(m * g, *flat["hosts"].shape[2:]),
                            flat["ctx"][idx].reshape(m * g, -1), flat["sh"][idx], flat["sg"][idx])
            value_loss = nn.functional.huber_loss(v_pred, vnorm.normalize(ret_flat[idx]))
            if bc_weight > 0:
                valid = jb[..., 0].repeat_interleave(s, dim=0) > 0.5
                bc_loss = nn.functional.cross_entropy(dist.logits[valid], flat["teacher"][idx].reshape(m * s, k)[valid])
                policy_loss = policy_loss + bc_weight * bc_loss
            if critic_only:
                loss = hp.vf * value_loss
            else:
                loss = policy_loss - hp.ent * entropy + hp.vf * value_loss
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, hp.max_grad)
            opt.step()
            stats.append((policy_loss.item(), value_loss.item(), entropy.item()))
    return stats


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))

    cfg = env_config(args.hosts, args.cards)
    pgpus = args.cards * 4
    slices = make_slices(args.workload, args.hosts * pgpus, pgpus, args.hours, args.inference_share)
    env_kwargs = {"config": cfg, "java_opts": ("-Xmx256m", "-XX:+UseSerialGC"), "coord": args.coord}
    if args.bc > 0:
        env_kwargs["teacher"] = args.teacher
    vec = VecEnv(args.workers, args.hosts_per_agent, env_kwargs, seed=args.seed)
    spec = vec.spec
    g, k, w = spec["groups"], spec["queue"], args.workers
    dims = {"actor": (JOB_DIM, HOST_FEATURES, spec["ctx_dim"], args.hidden),
            "critic": (JOB_DIM, HOST_FEATURES, spec["state_dim"])}
    if args.critic == "local":
        dims["critic"] = (JOB_DIM, HOST_FEATURES, spec["ctx_dim"])
    actor, vnorm = Actor(*dims["actor"]), ValueNorm()
    critic = LocalCritic(*dims["critic"]) if args.critic == "local" else Critic(*dims["critic"])
    value_fn = make_value_fn(critic, args.critic, g)
    if args.init:
        init = torch.load(args.init, weights_only=False)
        if tuple(init["dims"]["actor"]) != dims["actor"]:
            raise ValueError(f"--init actor dims {init['dims']['actor']} != {dims['actor']}")
        actor.load_state_dict(init["actor"])
        print(f"actor initialized from {args.init} (validation score {init['val_avg_wait']:.0f}s)", flush=True)
    policy = MultiAgentPolicy(actor, args.coord, g)
    s = policy.samples_per_env
    greedy_eval = False  # sampling evaluates better than greedy decoding for both schemes
    params = list(actor.parameters()) + list(critic.parameters())
    opt = torch.optim.Adam(params, lr=args.lr, eps=1e-5)

    # Validation: fixed slices, the baselines are computed once
    eval_env = GpuClusterMAEnv(hosts_per_agent=args.hosts_per_agent, seed=0, config=cfg, coord=args.coord,
                               java_opts=("-Xmx256m", "-XX:+UseSerialGC"))
    val = slices.fixed(args.eval_slices, period=VAL, load=EVAL_LOAD, seed=999)
    val_base = summarize(baseline_results(eval_env, val, names=("BestFit", "SJF-BestFit", "WSJF-BestFit")))
    print(f"{g} agents x {args.hosts_per_agent} hosts x {pgpus} pGPUs; validation baselines: "
          + ", ".join(f"{n} score={s['score']:.0f}s" for n, s in val_base.items()), flush=True)

    arrays = [r[0] for r in vec.reset(range(w), [slices.sample(rng)[0] for _ in range(w)])]
    episodes, best = [], float("inf")
    log = open(out / "log.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["iter", "env_steps", "episodes", "train_score", "val_score", "val_vs_bestfit",
                     "policy_loss", "value_loss", "entropy", "seconds"])
    env_steps, start = 0, time.time()

    for it in range(1, args.iters + 1):
        buf = {key: [] for key in ("job", "hosts", "mask", "ctx", "sh", "sg", "act", "logp", "val", "rew", "done")}
        if args.bc > 0:
            buf["teacher"] = []
        for _ in range(args.steps):
            job_rep, hosts, mask, ctx, job = to_tensors(arrays)
            sh, sg = torch.as_tensor(stack(arrays, "state_hosts")), torch.as_tensor(stack(arrays, "state_glob"))
            with torch.no_grad():
                dist = policy.dist(job_rep, hosts, mask, ctx)
                act = dist.sample()
                logp = dist.log_prob(act).sum(-1)
                value = vnorm.denormalize(value_fn(job, hosts, ctx, sh, sg))
            results = vec.step(act.view(policy.action_shape(w, k)).numpy())
            for key, x in (("job", job), ("hosts", hosts.view(w, g, *hosts.shape[1:])),
                           ("mask", mask.view(w, g, *mask.shape[1:])), ("ctx", ctx.view(w, g, -1)), ("sh", sh),
                           ("sg", sg), ("act", act.view(w, s, k)), ("logp", logp.view(w, s)), ("val", value)):
                buf[key].append(x)
            if args.bc > 0:
                buf["teacher"].append(torch.as_tensor(stack(arrays, "teacher")).reshape(w, s, k))
            buf["rew"].append(torch.tensor([r[1] for r in results], dtype=torch.float32))
            dones = [r[2] for r in results]
            buf["done"].append(torch.tensor(dones, dtype=torch.float32))
            arrays = [r[0] for r in results]
            finished = [i for i, d in enumerate(dones) if d]
            for i in finished:
                episodes.append(results[i][3]["episode_stats"])
            if finished:
                fresh = vec.reset(finished, [slices.sample(rng)[0] for _ in finished])
                for i, (arr, _) in zip(finished, fresh):
                    arrays[i] = arr
            env_steps += w

        b = {key: torch.stack(v) for key, v in buf.items()}  # leading dims (T, W)
        with torch.no_grad():
            _, hosts_l, _, ctx_l, job = to_tensors(arrays)
            last = vnorm.denormalize(value_fn(job, hosts_l, ctx_l, torch.as_tensor(stack(arrays, "state_hosts")),
                                              torch.as_tensor(stack(arrays, "state_glob"))))
        adv = compute_gae(b["rew"], b["val"], b["done"], last, args.gamma, args.lam)
        returns = adv + b["val"]
        vnorm.update(returns.flatten())

        n = args.steps * w
        flat = {key: v.reshape(n, *v.shape[2:]) for key, v in b.items()}
        adv_flat, ret_flat = adv.reshape(n), returns.reshape(n)
        bc_weight = args.bc * args.bc_decay ** (it - 1)
        stats = ppo_update(policy, value_fn, vnorm, opt, params, flat, adv_flat, ret_flat, k, args, bc_weight,
                           critic_only=it <= args.critic_warmup)

        pl, vl, ent = np.mean(stats, axis=0)
        recent = episodes[-20:]
        train_wait = np.mean([with_score(e)["score"] for e in recent]) if recent else float("nan")
        val_wait = rel = float("nan")
        if it % args.eval_every == 0 or it == args.iters:
            actor.eval()
            val_wait = float(np.mean([run_actor(eval_env, actor, table, seed=i, greedy=greedy_eval)["score"]
                                      for i, (table, _) in enumerate(val)]))
            actor.train()
            rel = val_wait / val_base["BestFit"]["score"] - 1
            ckpt = {"actor": actor.state_dict(), "critic": critic.state_dict(), "dims": dims, "args": vars(args),
                    "iter": it, "val_avg_wait": val_wait}
            torch.save(ckpt, out / "last.pt")
            if val_wait < best:
                best = val_wait
                torch.save(ckpt, out / "best.pt")
        elapsed = time.time() - start
        writer.writerow([it, env_steps, len(episodes), train_wait, val_wait, rel, pl, vl, ent, round(elapsed)])
        log.flush()
        msg = (f"it {it:4d}  steps {env_steps:7d}  eps {len(episodes):4d}  train_score {train_wait:7.0f}s  "
               f"pl {pl:+.3f}  vl {vl:.3f}  ent {ent:.3f}  {elapsed / 60:5.1f} min")
        if not np.isnan(val_wait):
            msg += (f"  | VAL score {val_wait:.0f}s ({rel:+.1%} vs BestFit; "
                    f"SJF-BestFit {val_base['SJF-BestFit']['score']:.0f}s, "
                    f"WSJF-BestFit {val_base['WSJF-BestFit']['score']:.0f}s)")
        print(msg, flush=True)

    log.close()
    vec.close()
    eval_env.close()


if __name__ == "__main__":
    main()
