"""Behavior cloning of a heuristic into the multi-agent actor (MAPPO warm start).

    python -m mappo.bc --teacher WSJF-BestFit --episodes 60 --name bc_wsjf

The teacher runs on training slices. Its decisions are turned into actions of
the coordination scheme (GpuClusterMAEnv.teacher_actions): with "claim", the
agent owning the chosen host claims the job and the others abstain; with
"auction", the target is the chosen host (or wait). The coordinator then
reproduces the teacher's decisions exactly, so the dataset lies on the
teacher's own state distribution. The actor is then fit by cross-entropy and
saved in the train.py checkpoint format, ready for `train.py --init`.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from torch import nn

from cloudsim_gym.baselines import ALL
from cloudsim_gym.env import HOST_FEATURES
from cloudsim_gym.marl_env import JOB_DIM, GpuClusterMAEnv

from .evaluate import baseline_results, env_config, run_actor, summarize, to_tensors
from .model import Actor, MultiAgentPolicy
from .train import RUNS
from .workload import EVAL_LOAD, VAL, WORKLOADS, make_slices


def collect(env: GpuClusterMAEnv, teacher_cls, slices, episodes: int, rng):
    teacher = teacher_cls(env.base)
    data = {key: [] for key in ("job", "hosts", "mask", "ctx", "act")}
    for _ in range(episodes):
        arrays, _ = env.reset_arrays(slices.sample(rng)[0])
        done = False
        while not done:
            act = env.teacher_actions(teacher(env._obs))
            for key in ("job", "hosts", "mask", "ctx"):
                data[key].append(arrays[key])
            data["act"].append(act)
            arrays, _, done, _ = env.step_arrays(act)
    return {key: np.stack(v) for key, v in data.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="bc_wsjf")
    p.add_argument("--teacher", default="WSJF-BestFit", choices=[c.name for c in ALL])
    p.add_argument("--episodes", type=int, default=60)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--hosts", type=int, default=16)
    p.add_argument("--cards", type=int, default=2)
    p.add_argument("--hosts-per-agent", type=int, default=4)
    p.add_argument("--coord", choices=("claim", "auction"), default="auction")
    p.add_argument("--hours", type=float, default=4)
    p.add_argument("--workload", choices=WORKLOADS, default="training",
                   help="training (Philly), inference (Alibaba 2025) or mixed")
    p.add_argument("--inference-share", type=float, default=0.3, help="share of the load from inference jobs (mixed)")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-slices", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)

    cfg = env_config(args.hosts, args.cards)
    env = GpuClusterMAEnv(hosts_per_agent=args.hosts_per_agent, seed=args.seed, config=cfg, coord=args.coord,
                          java_opts=("-Xmx256m", "-XX:+UseSerialGC"))
    slices = make_slices(args.workload, args.hosts * env.p, env.p, args.hours, args.inference_share)
    teacher_cls = next(c for c in ALL if c.name == args.teacher)

    start = time.time()
    data = collect(env, teacher_cls, slices, args.episodes, np.random.default_rng(args.seed))
    n = len(data["act"])
    print(f"collected {n} decisions from {args.episodes} {args.teacher} episodes in {time.time() - start:.0f}s",
          flush=True)

    dims = {"actor": (JOB_DIM, HOST_FEATURES, env.ctx_dim, args.hidden)}
    actor = Actor(*dims["actor"])
    policy = MultiAgentPolicy(actor, args.coord, env.g)
    s = policy.samples_per_env
    opt = torch.optim.Adam(actor.parameters(), lr=args.lr)
    t = {key: torch.as_tensor(v) for key, v in data.items()}
    g, k = env.g, env.k
    for epoch in range(1, args.epochs + 1):
        losses, correct, total = [], 0, 0
        for idx in torch.randperm(n).split(256):
            m = len(idx)
            job = t["job"][idx]
            job_rep = job[:, None].expand(m, g, *job.shape[1:]).reshape(m * g, *job.shape[1:])
            logits = policy.logits(job_rep, t["hosts"][idx].reshape(m * g, *t["hosts"].shape[2:]),
                                   t["mask"][idx].reshape(m * g, *t["mask"].shape[2:]), t["ctx"][idx].reshape(m * g, -1))
            target = t["act"][idx].reshape(m * s, k)
            valid = job[..., 0].repeat_interleave(s, dim=0) > 0.5  # empty slots can only abstain / wait
            loss = nn.functional.cross_entropy(logits[valid], target[valid])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
            correct += (logits[valid].argmax(-1) == target[valid]).sum().item()
            total += valid.sum().item()
        print(f"epoch {epoch:3d}  loss {np.mean(losses):.4f}  slot accuracy {correct / total:.4f}", flush=True)

    actor.eval()
    val = slices.fixed(args.eval_slices, period=VAL, load=EVAL_LOAD, seed=999)
    summary = summarize(baseline_results(env, val, names=("BestFit", args.teacher)))
    for decode in ("sample", "greedy"):
        runs = [run_actor(env, actor, table, seed=i, greedy=decode == "greedy") for i, (table, _) in enumerate(val)]
        summary[f"BC-{decode}"] = summarize({"x": runs})["x"]
    print("validation score: " + ", ".join(f"{name} {s['score']:.0f}s" for name, s in summary.items()))

    best_decode = min(("sample", "greedy"), key=lambda d: summary[f"BC-{d}"]["score"])
    ckpt = {"actor": actor.state_dict(), "dims": dims, "iter": 0,
            "val_avg_wait": summary[f"BC-{best_decode}"]["score"],
            "args": {"hosts": args.hosts, "cards": args.cards, "hosts_per_agent": args.hosts_per_agent,
                     "hours": args.hours, "hidden": args.hidden, "teacher": args.teacher, "coord": args.coord,
                     "workload": args.workload, "inference_share": args.inference_share}}
    torch.save(ckpt, out / "best.pt")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    env.close()


if __name__ == "__main__":
    main()
