"""Energy check: the simulator's energy against a formula recomputed from the schedule.

GPUCloudSim integrates power with a rectangle rule: every scheduling interval D
(at t = D, 2D, ...) it adds P(t) * D for every host, where

    P_host(t) = 118 W + 515 W * (CPU cores held by the host's job VMs / 80)       Xeon 8380 pair, linear
    P_pgpu(t) = 12.5 W + 50 W * (SMs running a GPU task / 10)                     A16: 250 W / 4 pGPUs, idle 20%

A job VM holds 4 cores per GPU from its placement to its end; a GPU task keeps
its SMs busy for its duration, between the PCIe copies of its input and output
(0.07 s each), which follow the job's cpuSeconds of CPU work. With
gpuPowerGate an idle pGPU draws nothing; with powerSaving a host with no job
draws nothing at all (as if switched off; switching costs no time or energy).

This recomputes the CPU and GPU energy of whole episodes from the placements
(host and pGPU of every vGPU), the start and finish of every job and the
formulas above, and compares them with energy_cpu_j / energy_gpu_j. Placements
happen on the window grid, which the power grid meets, so a sample taken at the
very instant of a placement or release could go either way: the check
accepts the simulator's value if it lies between the two readings
(the band is printed; it is 0 J on most episodes).

    python -m validation.energy
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from cloudsim_gym import CloudSimGpuEnv
from validation.tier0 import POLICIES

HOST_STATIC, HOST_DYNAMIC, HOST_CORES, CORES_PER_GPU = 118.0, 633.0 - 118.0, 80, 4
PGPU_IDLE, PGPU_DYNAMIC, PGPU_SMS = 12.5, 50.0, 10
TIE = 1e-6


def model_energy(table, stats, placements, num_hosts, pgpus_per_host, interval, cpu_seconds, power_saving, gate):
    """(cpu_lo, cpu_hi, gpu_lo, gpu_hi) in J: the formula's energy, with samples tied to an event counted both ways."""
    n_samples = int(np.floor(stats["makespan"] / interval + TIE))
    t = interval * np.arange(1, n_samples + 1)
    starts, finishes = np.array(stats["starts"]), np.array(stats["finishes"])
    lo_cores = np.zeros((num_hosts, n_samples))
    hi_cores = np.zeros_like(lo_cores)
    lo_sm = np.zeros((num_hosts, pgpus_per_host, n_samples))
    hi_sm = np.zeros_like(lo_sm)

    def alive(a, b):
        """Samples in (a, b] for sure, and those within TIE of either end (either way)."""
        sure = (t > a + TIE) & (t <= b - TIE)
        maybe = sure | (np.abs(t - a) <= TIE) | (np.abs(t - b) <= TIE)
        return sure, maybe & (t > a - TIE) & (t <= b + TIE)

    for p in placements:
        j, host = p["job"], p["host"]
        if finishes[j] < 0:
            continue
        gpus, sms, duration = int(table[j, 1]), int(table[j, 2]), float(table[j, 4])
        sure, maybe = alive(p["time"], finishes[j])
        lo_cores[host] += CORES_PER_GPU * gpus * sure
        hi_cores[host] += CORES_PER_GPU * gpus * maybe
        g0 = starts[j] + max(cpu_seconds, 0.02)
        # The GPU phase is copy-in, compute, copy-out over PCIe (0.07 s each way for the task's
        # 1,024 MB, see validation.queueing); the SMs compute only in the middle part
        copy = (finishes[j] - g0 - max(duration, 0.02)) / 2
        sure, maybe = alive(g0 + copy, g0 + copy + max(duration, 0.02))
        for pg in p["pgpus"]:
            lo_sm[host, pg] += sms * sure
            hi_sm[host, pg] += sms * maybe

    def energy(cores, sm, host_on):
        cpu = (HOST_STATIC + HOST_DYNAMIC * cores / HOST_CORES) * host_on
        pg = PGPU_IDLE + PGPU_DYNAMIC * sm / PGPU_SMS
        if gate:
            pg = np.where(sm > 0, pg, 0.0)
        gpu = pg * host_on[:, None, :]
        return float(cpu.sum() * interval), float(gpu.sum() * interval)

    if power_saving:
        # A host is on while it holds a job VM
        lo_on, hi_on = (lo_cores > 0).astype(float), (hi_cores > 0).astype(float)
    else:
        lo_on = hi_on = np.ones((num_hosts, n_samples))
    a = energy(lo_cores, lo_sm, lo_on)
    b = energy(hi_cores, hi_sm, hi_on)
    return min(a[0], b[0]), max(a[0], b[0]), min(a[1], b[1]), max(a[1], b[1])


def random_table(rng, n, pgpus_per_host):
    arrival = np.cumsum(rng.exponential(25, n)) + 0.37
    gpus = rng.choice([1, 1, 1, 2, 4], n)
    gpus = np.minimum(gpus, pgpus_per_host)
    sms = rng.choice([2, 3, 5, 10], n)
    mem = sms * 1600
    duration = rng.integers(20, 400, n) + rng.random(n)
    prio = rng.choice([0.5, 1, 2], n)
    return np.column_stack([arrival, gpus, sms, mem, duration, prio])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--instances", type=int, default=3)
    p.add_argument("--jobs", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    modes = [{"powerSaving": 0, "gpuPowerGate": 0}, {"powerSaving": 1, "gpuPowerGate": 0},
             {"powerSaving": 0, "gpuPowerGate": 1}, {"powerSaving": 1, "gpuPowerGate": 1}]
    failures = total = 0
    for interval in (1.0, 7.0):
        for mode in modes:
            config = {"numHosts": 3, "cardsPerHost": 1, "queueSize": 16, "placementWindow": 10,
                      "schedulingInterval": interval, "maxWait": 1e7, "maxDuration": 1000, "cpuSeconds": 1, **mode}
            env = CloudSimGpuEnv(config=config)
            try:
                for i in range(args.instances):
                    table = random_table(rng, args.jobs, env.pgpus_per_host)
                    env.load_jobs(table)
                    for name in ("BestFit", "WorstFit"):
                        act = POLICIES[name](env)
                        obs, _ = env.reset(seed=0)
                        done = False
                        while not done:
                            obs, _, done, _, info = env.step(act(obs))
                        stats = info["episode_stats"]
                        placements = json.loads(env.sim.placements())
                        cl, ch, gl, gh = model_energy(table, stats, placements, env.num_hosts, env.pgpus_per_host,
                                                      interval, 1.0, mode["powerSaving"], mode["gpuPowerGate"])
                        cpu, gpu = stats["energy_cpu_j"], stats["energy_gpu_j"]
                        # energies are printed with 1 decimal
                        ok = (cl - 0.2 <= cpu <= ch + 0.2 and gl - 0.2 <= gpu <= gh + 0.2
                              and abs(stats["energy_j"] - cpu - gpu) <= 0.3 and stats["rejected"] == 0)
                        failures += not ok
                        total += 1
                        print(f"[{'PASS' if ok else 'FAIL'}] D={interval:g}s {mode} inst {i} {name:8s} | "
                              f"CPU {cpu / 1e3:9.2f} kJ, formula [{cl / 1e3:.2f}, {ch / 1e3:.2f}] | "
                              f"GPU {gpu / 1e3:8.2f} kJ, formula [{gl / 1e3:.2f}, {gh / 1e3:.2f}]", flush=True)
            finally:
                env.close()
    print()
    print(f"{total - failures}/{total} episodes: simulator energy = formula.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
