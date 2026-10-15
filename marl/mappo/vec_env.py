"""Runs several GpuClusterMAEnv in subprocesses, each with its own JVM.

CloudSim keeps its state in static fields, so parallel environments need
separate JVMs; a subprocess per environment gives each one its own.
"""

from __future__ import annotations

import multiprocessing as mp

import numpy as np


def _worker(conn, hosts_per_agent, seed, env_kwargs):
    from cloudsim_gym.marl_env import GpuClusterMAEnv

    env = GpuClusterMAEnv(hosts_per_agent=hosts_per_agent, seed=seed, **env_kwargs)
    conn.send({"groups": env.g, "hosts_per_agent": env.hg, "queue": env.k, "pgpus_per_host": env.p,
               "ctx_dim": env.ctx_dim, "state_dim": env.state_dim})
    try:
        while True:
            cmd, data = conn.recv()
            if cmd == "reset":
                conn.send(env.reset_arrays(data))
            elif cmd == "step":
                conn.send(env.step_arrays(data))
            elif cmd == "close":
                break
    finally:
        env.close()
        conn.close()


class VecEnv:
    def __init__(self, n: int, hosts_per_agent: int, env_kwargs: dict, seed: int = 0):
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for i in range(n):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_worker, args=(child, hosts_per_agent, seed + i, env_kwargs), daemon=True)
            proc.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(proc)
        self.spec = [c.recv() for c in self.conns][0]
        self.n = n

    def reset(self, indices, tables):
        for i, table in zip(indices, tables):
            self.conns[i].send(("reset", table))
        return [self.conns[i].recv() for i in indices]

    def step(self, actions: np.ndarray):
        """actions (n, G, K) -> list of (arrays, reward, done, info)."""
        for conn, a in zip(self.conns, actions):
            conn.send(("step", a))
        return [conn.recv() for conn in self.conns]

    def close(self):
        for conn in self.conns:
            try:
                conn.send(("close", None))
            except (BrokenPipeError, EOFError):
                pass
        for proc in self.procs:
            proc.join(timeout=30)
