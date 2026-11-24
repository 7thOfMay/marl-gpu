"""Capacity bookkeeping within one placement window.

The simulator's mask is computed before any placement of the window. When a
scheduler places several jobs in one window it must also account for the
capacity those placements use; this tracker does so per host, in pGPU units:
free SMs, free memory and idle (completely free) pGPUs, and the host's free CPU
cores and RAM. A job of n vGPUs needs n x its SM and memory fractions, n idle
pGPUs if its vGPUs are whole GPUs, and its VM's cores and RAM.
It can still be optimistic about fragmentation inside pGPUs; the simulator
then refuses the placement and the job stays queued.
"""

from __future__ import annotations

import numpy as np

# Columns of obs["queue"]
VALID, GPUS, SM, MEM, DURATION, WAIT, PRIORITY = range(7)


class Capacity:
    def __init__(self, obs: dict, pgpus_per_host: int):
        p = pgpus_per_host
        self.p = p
        self.queue = obs["queue"]
        self.mask = obs["mask"]
        self.free_sm = obs["hosts"][:, 0].astype(np.float64) * p
        self.free_mem = obs["hosts"][:, 1].astype(np.float64) * p
        self.idle = np.rint(obs["hosts"][:, 2] * p)
        self.free_cpu = obs["hosts"][:, 3].astype(np.float64)
        self.free_ram = obs["host_ram"].astype(np.float64) if "host_ram" in obs else np.ones(len(self.free_sm))
        self.res = obs["demand"] if "demand" in obs else np.zeros((len(self.queue), 2), np.float32)

    def demand(self, k: int):
        """(gpus, sm per gpu, mem per gpu, whole) of queue slot k, in pGPU units."""
        q = self.queue[k]
        sm = float(q[SM])
        return round(float(q[GPUS]) * self.p), sm, float(q[MEM]), sm >= 1 - 1e-6

    def fits(self, k: int) -> np.ndarray:
        """Boolean per host: queue slot k fits there given what this window already placed."""
        n, sm, mem, whole = self.demand(k)
        cpu, ram = float(self.res[k, 0]), float(self.res[k, 1])
        ok = ((self.mask[k] == 1) & (self.free_sm >= n * sm - 1e-6) & (self.free_mem >= n * mem - 1e-6)
              & (self.free_cpu >= cpu - 1e-6) & (self.free_ram >= ram - 1e-6))
        if whole:
            ok &= self.idle >= n
        return ok

    def take(self, k: int, host: int) -> None:
        n, sm, mem, whole = self.demand(k)
        self.free_sm[host] -= n * sm
        self.free_mem[host] -= n * mem
        self.free_cpu[host] -= float(self.res[k, 0])
        self.free_ram[host] -= float(self.res[k, 1])
        if whole:
            self.idle[host] -= n
