"""Learned policies (MAPPO, BC checkpoints) in the validation tiers.

A checkpoint drives GpuClusterMAEnv: the cluster is split into groups of
hosts_per_agent hosts, one agent per group, and the actor's decisions are
combined by the checkpoint's coordination scheme. The episode runs on the same
job table and simulator settings as the baselines, and the result is read the
same way (per-job waits and placements), so every check of a tier applies to
it unchanged.

The actor normalizes durations by maxDuration and waits by maxWait, so the
tiers set these to the training values (TRAINING_SCALE). Both only scale the
observation (and reject a job after maxWait), so the baselines are unaffected.

Actions are sampled with a fixed seed per run, as in mappo.evaluate; a tier
runs several seeds and averages the score.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Observation scales of the training runs (mappo/evaluate.py env_config)
TRAINING_SCALE = {"maxDuration": 12 * 3600, "maxWait": 24 * 3600}


class Learned:
    """A checkpoint on one simulator configuration; run(table, seed) -> (waits, placements JSON)."""

    def __init__(self, checkpoint: str | Path, config: dict, hosts_per_agent: int, name: str | None = None):
        import torch

        from cloudsim_gym.marl_env import GpuClusterMAEnv
        from mappo.model import Actor

        ckpt = torch.load(checkpoint, weights_only=False)
        self.name = name or Path(checkpoint).parent.name
        self.coord = ckpt["args"].get("coord", "claim")
        self.env = GpuClusterMAEnv(hosts_per_agent=hosts_per_agent, seed=0, config=config, coord=self.coord,
                                   java_opts=("-Xmx256m", "-XX:+UseSerialGC"))
        self.actor = Actor(*ckpt["dims"]["actor"])
        self.actor.load_state_dict(ckpt["actor"])
        self.actor.eval()

    def run(self, table: np.ndarray, seed: int = 0):
        import torch

        from mappo.evaluate import to_tensors
        from mappo.model import MultiAgentPolicy

        env = self.env
        env.rng = np.random.default_rng(seed)
        arrays, _ = env.reset_arrays(table)
        policy = MultiAgentPolicy(self.actor, env.coord, env.g)
        done = False
        with torch.no_grad(), torch.random.fork_rng():
            torch.manual_seed(seed)
            while not done:
                job, hosts, mask, ctx, _ = to_tensors([arrays])
                a = policy.dist(job, hosts, mask, ctx).sample()
                arrays, _, done, info = env.step_arrays(a.view(policy.action_shape(1, env.k)[1:]).numpy())
        return np.array(info["episode_stats"]["waits"]), env.base.sim.placements()

    def close(self):
        self.env.close()


DEFAULT_CHECKPOINTS = ("MAPPO=runs/ftbc_prio/best.pt", "BC=runs/bc_prio/best.pt")


def load_all(specs, config: dict, hosts_per_agent: int) -> list[Learned]:
    """NAME=path specs -> Learned policies; a missing file or a missing torch is reported and skipped."""
    out = []
    for spec in specs:
        name, _, path = spec.rpartition("=")
        if not Path(path).exists():
            print(f"(skipping {spec}: no such checkpoint)")
            continue
        try:
            out.append(Learned(path, config, hosts_per_agent, name or None))
        except ImportError as e:
            print(f"(skipping {spec}: {e})")
    return out
