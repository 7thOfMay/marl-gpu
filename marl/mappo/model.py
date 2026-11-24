"""MAPPO networks: a shared, size-independent actor and a centralized critic.

Actor (one set of weights for every agent): it scores every (job, local host)
pair with the same MLP, plus an "abstain" score per job, so it works for any
number of hosts per group and any number of groups. Infeasible hosts are
masked out, and empty queue slots can only abstain.

Critic: sees every host and the whole queue (centralized training), pooled with
mean and max so it is also size-independent, and returns one value per
environment step (the agents share their reward).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Categorical

NEG = -1e9


def mlp(inp, hidden, out, layers=2):
    mods, d = [], inp
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.ReLU()]
        d = hidden
    mods.append(nn.Linear(d, out))
    return nn.Sequential(*mods)


class Actor(nn.Module):
    def __init__(self, job_dim, host_dim, ctx_dim, hidden=64):
        super().__init__()
        self.job = mlp(job_dim, hidden, hidden, 1)
        self.host = mlp(host_dim, hidden, hidden, 1)
        self.ctx = mlp(ctx_dim, hidden, hidden, 1)
        self.pair = mlp(3 * hidden, hidden, 1)
        self.abstain = mlp(3 * hidden, hidden, 1)

    def logits(self, job, hosts, mask, ctx):
        """job (B,K,J), hosts (B,Hg,F), mask (B,K,Hg), ctx (B,C) -> logits (B,K,Hg+1)."""
        b, k, _ = job.shape
        hg = hosts.shape[1]
        ej, eh, ec = self.job(job), self.host(hosts), self.ctx(ctx)
        pair = torch.cat([ej[:, :, None].expand(b, k, hg, -1), eh[:, None].expand(b, k, hg, -1),
                          ec[:, None, None].expand(b, k, hg, -1)], dim=-1)
        # Infeasible hosts are masked; an empty slot (valid flag 0) can only abstain
        blocked = (mask < 0.5) | (job[..., :1] < 0.5)
        pair = self.pair(pair).squeeze(-1).masked_fill(blocked, NEG)
        pooled = eh.mean(dim=1)
        abstain = self.abstain(torch.cat([ej, pooled[:, None].expand(b, k, -1), ec[:, None].expand(b, k, -1)],
                                         dim=-1))
        return torch.cat([pair, abstain], dim=-1)

    def dist(self, job, hosts, mask, ctx):
        return Categorical(logits=self.logits(job, hosts, mask, ctx))


class MultiAgentPolicy:
    """The shared actor under a coordination scheme (see GpuClusterMAEnv).

    claim:   one categorical per (agent, slot) over its hosts + abstain; batch (B*G, K).
    auction: the agents' host scores become bids; one categorical per (env, slot)
             over all G*Hg hosts + wait, where wait scores the mean of the agents'
             abstain scores; batch (B, K).
    """

    def __init__(self, actor: Actor, coord: str, groups: int):
        self.actor, self.coord, self.g = actor, coord, groups

    def logits(self, job_rep, hosts, mask, ctx):
        logits = self.actor.logits(job_rep, hosts, mask, ctx)
        if self.coord == "claim":
            return logits
        bg, k, hg1 = logits.shape
        b, hg = bg // self.g, hg1 - 1
        per = logits.view(b, self.g, k, hg1)
        bids = per[..., :hg].permute(0, 2, 1, 3).reshape(b, k, self.g * hg)
        wait = per[..., hg].mean(dim=1, keepdim=True).transpose(1, 2)
        return torch.cat([bids, wait], dim=-1)

    def dist(self, job_rep, hosts, mask, ctx):
        return Categorical(logits=self.logits(job_rep, hosts, mask, ctx))

    def action_shape(self, envs: int, k: int):
        return (envs, self.g, k) if self.coord == "claim" else (envs, k)

    @property
    def samples_per_env(self):
        """Policy samples (rows of the categorical batch) per environment step."""
        return self.g if self.coord == "claim" else 1


class Critic(nn.Module):
    def __init__(self, job_dim, host_dim, glob_dim, hidden=128):
        super().__init__()
        self.job = mlp(job_dim, hidden, hidden, 1)
        self.host = mlp(host_dim, hidden, hidden, 1)
        self.head = mlp(4 * hidden + glob_dim, hidden, 1)

    def forward(self, job, hosts, glob):
        """job (B,K,J), hosts (B,H,F), glob (B,S) -> value (B,)."""
        valid = job[..., :1]
        ej = self.job(job) * valid
        eh = self.host(hosts)
        n = valid.sum(dim=1).clamp(min=1)
        pooled = [ej.sum(dim=1) / n, (ej + (valid - 1) * 1e4).max(dim=1).values.clamp(min=-1e3),
                  eh.mean(dim=1), eh.max(dim=1).values]
        return self.head(torch.cat(pooled + [glob], dim=-1)).squeeze(-1)


class ValueNorm(nn.Module):
    """Running mean/std of the value targets (as in MAPPO)."""

    def __init__(self, beta=0.999, eps=1e-5):
        super().__init__()
        self.beta, self.eps = beta, eps
        self.register_buffer("mean", torch.zeros(()))
        self.register_buffer("sq", torch.zeros(()))
        self.register_buffer("debias", torch.zeros(()))

    def update(self, x):
        self.mean.mul_(self.beta).add_(x.mean() * (1 - self.beta))
        self.sq.mul_(self.beta).add_((x ** 2).mean() * (1 - self.beta))
        self.debias.mul_(self.beta).add_(1 - self.beta)

    def _stats(self):
        mean = self.mean / self.debias.clamp(min=self.eps)
        var = (self.sq / self.debias.clamp(min=self.eps) - mean ** 2).clamp(min=1e-2)
        return mean, var.sqrt()

    def normalize(self, x):
        mean, std = self._stats()
        return (x - mean) / std

    def denormalize(self, x):
        mean, std = self._stats()
        return x * std + mean


class LocalCritic(nn.Module):
    """Decentralized critic (IPPO / DTDE-style): each agent's value from its own view only,
    the queue, its hosts and its context (own-group mean, mean of the other groups, global
    scalars), with no access to the other agents' hosts. One value per (env, agent)."""

    def __init__(self, job_dim, host_dim, ctx_dim, hidden=128):
        super().__init__()
        self.job = mlp(job_dim, hidden, hidden, 1)
        self.host = mlp(host_dim, hidden, hidden, 1)
        self.head = mlp(3 * hidden + ctx_dim, hidden, 1)

    def forward(self, job, hosts, ctx):
        """job (B,K,J), hosts (B,Hg,F), ctx (B,C) -> value (B,), B = envs x agents."""
        valid = job[..., :1]
        ej = self.job(job) * valid
        n = valid.sum(dim=1).clamp(min=1)
        eh = self.host(hosts)
        return self.head(torch.cat([ej.sum(dim=1) / n, eh.mean(dim=1), eh.max(dim=1).values, ctx],
                                   dim=-1)).squeeze(-1)
