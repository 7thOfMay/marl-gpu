"""A vectorized window simulator of the GPU cluster, for up to millions of servers.

CloudSim runs one episode per JVM and walks every event, which is fine for 16-64
hosts and far too slow for a million. This simulator keeps only what the
scheduling decisions depend on, as numpy arrays:

    free[N, P]   free SMs of every pGPU (10 each; memory follows the SMs, as in the
                 sharing workloads, where a job gets SMs x 1.6 GB, and a whole GPU 16 GB)
    cores[N]     CPU cores held by job VMs (each job's own, or 4 per vGPU; 80 per host)
    ram[N]       RAM held by job VMs (each job's own, or 16 GB per vGPU; 512 GB per host)
    running      one row per (job, pGPU it uses): host, pGPU, SMs taken there, end time

and it reproduces CloudSim's timing model (validated in validation.tier0 and
validation.queueing, compared job by job in fastsim.validate):

    decisions happen on the window grid t = W, 2W, ... while jobs wait; a job arriving
    at a is first seen at the first window t > a (a job arriving exactly on a window waits
    for the next one), and only the first K queued jobs are seen (CloudSim's queueSize);
    a job placed at t starts at t + 0.01 (CloudSim's acknowledgement) and holds its
    vGPUs until t + 0.01 + cpuSeconds + 0.065 + duration + 0.065 (CPU phase, PCIe copies:
    the measured occupancy is duration + 1.13 s);
    a vGPU goes to the first pGPU of the host (in index order) with enough free SMs
    (GPUCloudSim's PgpuSelectionPolicySimple); a job's vGPUs are all on one host or the
    job waits (gang).

Two ways to decide, both on the same state:

    centralized(order, choose)   CloudSim's baselines: walk the first K queued jobs in
                                 the policy's order, place each on the host `choose` picks
                                 among those that fit (FCFS blocks at the first job that
                                 does not fit). Used to check this simulator against CloudSim.
    decentralized(...)           one agent per server and no central view: every queued job
                                 asks d servers drawn at random (power of d choices); each
                                 asked server scores the job from its own state and a
                                 mean-field summary of the cluster (the average server); the
                                 job goes to the best-scoring server that fits, conflicts on a
                                 server are settled in priority order, losers retry with new
                                 servers for a few rounds, then wait for the next window.
                                 The work per window is O(jobs x d) plus O(N) for the summary,
                                 so the number of agents can grow to millions.
"""

from __future__ import annotations

import time

import numpy as np

SMS = 10
CORES, CORES_PER_GPU = 80, 4
RAM_MB, RAM_MB_PER_GPU = 512 * 1024, 16 * 1024
ACK, COPY = 0.01, 0.065


class Cluster:
    def __init__(self, num_hosts: int, pgpus: int = 8, window: float = 60.0, cpu_seconds: float = 1.0,
                 queue_size: int | None = 16, seed: int = 0):
        self.n, self.p, self.window = num_hosts, pgpus, window
        self.cpu = max(cpu_seconds, 0.02)
        self.k = queue_size
        self.rng = np.random.default_rng(seed)
        self.free = np.full((num_hosts, pgpus), SMS, dtype=np.int16)
        self.cores = np.zeros(num_hosts, dtype=np.int32)
        self.ram = np.zeros(num_hosts, dtype=np.int64)
        self.vms = np.zeros(num_hosts, dtype=np.int32)
        # running jobs, one row per (job, pGPU it uses): host, pGPU, SMs taken there, end time, and the
        # job's CPU cores, RAM and VM count, carried by its first row only
        self.r_host = np.zeros(0, np.int32)
        self.r_pgpu = np.zeros(0, np.int8)
        self.r_sms = np.zeros(0, np.int16)
        self.r_end = np.zeros(0, np.float64)
        self.r_cores = np.zeros(0, np.int16)
        self.r_ram = np.zeros(0, np.int32)
        self.r_vm = np.zeros(0, np.int8)

    # -------------------------------------------------------------- state

    def release(self, t: float):
        """Frees every job that ended by time t."""
        if self.r_end.size == 0:
            return
        done = self.r_end <= t
        if done.any():
            h = self.r_host[done]
            np.add.at(self.free, (h, self.r_pgpu[done]), self.r_sms[done])
            np.add.at(self.cores, h, -self.r_cores[done].astype(np.int32))
            np.add.at(self.ram, h, -self.r_ram[done].astype(np.int64))
            np.add.at(self.vms, h, -self.r_vm[done].astype(np.int32))
            keep = ~done
            self.r_host, self.r_pgpu, self.r_sms = self.r_host[keep], self.r_pgpu[keep], self.r_sms[keep]
            self.r_end, self.r_cores = self.r_end[keep], self.r_cores[keep]
            self.r_ram, self.r_vm = self.r_ram[keep], self.r_vm[keep]

    def copies(self, hosts, sms):
        """How many vGPUs of `sms` SMs each host in `hosts` can take now (vectorized)."""
        return (self.free[hosts] // np.asarray(sms)[..., None]).sum(axis=-1)

    @staticmethod
    def resources(gpus, cores=None, ram=None):
        """A job's VM: its own cores and RAM, or the default 4 cores and 16 GB per GPU."""
        gpus = np.asarray(gpus, np.int64)
        cores = CORES_PER_GPU * gpus if cores is None else np.asarray(cores, np.int64)
        ram = RAM_MB_PER_GPU * gpus if ram is None else np.asarray(ram, np.int64)
        return cores, ram

    def fits(self, hosts, gpus, sms, cores=None, ram=None):
        hosts = np.asarray(hosts)
        cores, ram = self.resources(gpus, cores, ram)
        return ((self.copies(hosts, sms) >= gpus) & (self.cores[hosts] + cores <= CORES)
                & (self.ram[hosts] + ram <= RAM_MB))

    def place_many(self, hosts, gpus, sms, t, durations, cores=None, ram=None):
        """Places jobs on distinct hosts at once, each job's vGPUs first-fit on its host's pGPUs.
        Returns a boolean per job; a job that does not fit changes nothing."""
        hosts, gpus, sms = np.asarray(hosts, np.int64), np.asarray(gpus, np.int64), np.asarray(sms, np.int64)
        cores, ram = self.resources(gpus, cores, ram)
        free = self.free[hosts].astype(np.int64)                      # (m, P)
        copies = free // sms[:, None]
        before = np.cumsum(copies, axis=1) - copies                   # copies on earlier pGPUs
        take = np.clip(gpus[:, None] - before, 0, copies)             # vGPUs put on each pGPU
        ok = ((take.sum(axis=1) == gpus) & (self.cores[hosts] + cores <= CORES)
              & (self.ram[hosts] + ram <= RAM_MB))
        if not ok.any():
            return ok
        h, take, sm, c, r = hosts[ok], take[ok], sms[ok], cores[ok], ram[ok]
        self.free[h] = (free[ok] - take * sm[:, None]).astype(np.int16)
        self.cores[h] += c
        self.ram[h] += r
        self.vms[h] += 1
        end = t + ACK + self.cpu + COPY + np.asarray(durations, np.float64)[ok] + COPY
        rows, pg = np.nonzero(take)
        first = np.r_[True, rows[1:] != rows[:-1]]                    # the job's first pGPU carries its VM
        self.r_host = np.concatenate([self.r_host, h[rows].astype(np.int32)])
        self.r_pgpu = np.concatenate([self.r_pgpu, pg.astype(np.int8)])
        self.r_sms = np.concatenate([self.r_sms, (take[rows, pg] * sm[rows]).astype(np.int16)])
        self.r_end = np.concatenate([self.r_end, end[rows]])
        self.r_cores = np.concatenate([self.r_cores, np.where(first, c[rows], 0).astype(np.int16)])
        self.r_ram = np.concatenate([self.r_ram, np.where(first, r[rows], 0).astype(np.int32)])
        self.r_vm = np.concatenate([self.r_vm, first.astype(np.int8)])
        return ok

    def place(self, host: int, gpus: int, sms: int, t: float, duration: float, cores=None, ram=None) -> bool:
        return bool(self.place_many([host], [gpus], [sms], t, [duration],
                                    None if cores is None else [cores], None if ram is None else [ram])[0])

    def host_features(self, hosts=None):
        """The CloudSim observation of hosts (env.HOST_FEATURES): free SM, free GPU memory, idle pGPUs,
        free CPU, VMs / 16."""
        free = self.free if hosts is None else self.free[hosts]
        cores = self.cores if hosts is None else self.cores[hosts]
        vms = self.vms if hosts is None else self.vms[hosts]
        sm = free.sum(-1) / (self.p * SMS)
        idle = (free == SMS).mean(-1)
        cpu = 1 - cores / CORES
        return np.stack([sm, sm, idle, cpu, vms / 16], axis=-1).astype(np.float32)

    def utilization(self):
        return 1 - self.free.sum() / (self.n * self.p * SMS)


def run_centralized(cluster: Cluster, jobs: np.ndarray, order: str = "fifo", choose: str = "bestfit",
                    blocking: bool = False, max_windows: int = 10 ** 7, tracker: str = "exact",
                    max_duration: float = 12 * 3600):
    """jobs: (N, 6) or (N, 8) env table [arrival, gpus, sms, mem, duration, priority(, cpu cores, ram MB)].
    Returns per-job waits
    (np.nan if never placed) and per-job hosts. The order and host choice follow cloudsim_gym.baselines.

    tracker="exact" checks every placement on the pGPUs; tracker="aggregate" decides like the
    baselines do in CloudSim (cloudsim_gym.capacity): from the fit mask at the start of the window and
    each host's total free SMs and idle pGPUs, updated by the window's own choices, so a choice can
    fail on pGPU fragmentation, in which case the job stays queued."""
    from cloudsim_gym.env import with_resources

    jobs = with_resources(jobs)
    n = len(jobs)
    arrival, gpus, sms, dur, prio = (jobs[:, 0], jobs[:, 1].astype(int), jobs[:, 2].astype(int), jobs[:, 4],
                                     jobs[:, 5])
    cores, ram = jobs[:, 6].astype(np.int64), jobs[:, 7].astype(np.int64)
    wait = np.full(n, np.nan)
    host_of = np.full(n, -1)
    queue: list[int] = []
    nxt, w = 0, 0
    by_arrival = np.argsort(arrival, kind="stable")
    while (nxt < n or queue) and w < max_windows:
        t = w * cluster.window
        while nxt < n and arrival[by_arrival[nxt]] < t:
            queue.append(int(by_arrival[nxt]))
            nxt += 1
        if not queue:
            # jump to the window of the next arrival
            w = int(np.floor(arrival[by_arrival[nxt]] / cluster.window)) + 1
            continue
        cluster.release(t)
        visible = queue[:cluster.k] if cluster.k else list(queue)
        # the baselines sort on the float32 observation (duration / 12 h, priority / 2); ties keep queue order
        d32 = lambda j: np.float32(dur[j] / max_duration)  # noqa: E731
        if order == "sjf":
            visible = sorted(visible, key=d32)
        elif order == "wsjf":
            visible = sorted(visible, key=lambda j: d32(j) / max(np.float32(prio[j] / 2), np.float32(1e-9)))
        placed, decided = [], {}
        if tracker == "aggregate":
            hosts_all = np.arange(cluster.n)
            mask = {j: cluster.fits(hosts_all, gpus[j], sms[j], cores[j], ram[j]) for j in visible}
            # the same arithmetic as the baselines: float32 fractions from the observation, x pGPUs
            p_ = cluster.p
            agg_sm = (cluster.free.sum(-1) / (p_ * SMS)).astype(np.float32).astype(np.float64) * p_
            agg_mem = agg_sm.copy()
            agg_idle = np.rint(((cluster.free == SMS).sum(-1) / p_).astype(np.float32) * p_)
            frac = {j: float(np.float32(sms[j] / SMS)) for j in visible}
            agg_cpu = ((CORES - cluster.cores) / CORES).astype(np.float32).astype(np.float64)
            agg_ram = ((RAM_MB - cluster.ram) / RAM_MB).astype(np.float32).astype(np.float64)
            dcpu = {j: float(np.float32(cores[j] / CORES)) for j in visible}
            dram = {j: float(np.float32(ram[j] / RAM_MB)) for j in visible}
        for j in visible:
            if tracker == "aggregate":
                n_, f_ = round(float(np.float32(gpus[j] / p_)) * p_), frac[j]
                ok = (mask[j] & (agg_sm >= n_ * f_ - 1e-6) & (agg_mem >= n_ * f_ - 1e-6)
                      & (agg_cpu >= dcpu[j] - 1e-6) & (agg_ram >= dram[j] - 1e-6))
                if f_ >= 1 - 1e-6:
                    ok &= agg_idle >= n_
                cand = np.flatnonzero(ok)
            else:
                cand = np.flatnonzero(cluster.fits(np.arange(cluster.n), gpus[j], sms[j], cores[j], ram[j]))
            if cand.size == 0:
                if blocking:
                    break
                continue
            if tracker == "aggregate":
                free_after = agg_sm[cand] - n_ * f_
            else:
                free_after = cluster.free[cand].sum(-1) - gpus[j] * sms[j]
            h = int(cand[np.argmin(free_after)] if choose == "bestfit" else
                    cand[np.argmax(free_after)] if choose == "worstfit" else cand[0])
            if tracker == "aggregate":
                agg_sm[h] -= n_ * f_
                agg_mem[h] -= n_ * f_
                agg_cpu[h] -= dcpu[j]
                agg_ram[h] -= dram[j]
                if f_ >= 1 - 1e-6:
                    agg_idle[h] -= n_
                decided[j] = h
            elif cluster.place(h, gpus[j], sms[j], t, dur[j], cores[j], ram[j]):
                wait[j] = t + ACK - arrival[j]
                host_of[j] = h
                placed.append(j)
        if tracker == "aggregate":
            # CloudSim applies the window's decisions in queue order, whatever order they were made in
            for j in queue[:cluster.k] if cluster.k else list(queue):
                if j in decided and cluster.place(decided[j], gpus[j], sms[j], t, dur[j], cores[j], ram[j]):
                    wait[j] = t + ACK - arrival[j]
                    host_of[j] = decided[j]
                    placed.append(j)
        for j in placed:
            queue.remove(j)
        w += 1
    return wait, host_of


# ------------------------------------------------------------- decentralized

def mean_field(cluster: Cluster, queue_len: int, k: int = 16):
    """The context every agent gets: the average server and global scalars (ctx of marl_env with one
    host per agent: own features are added per agent)."""
    avg = cluster.host_features().mean(axis=0)
    glob = np.array([min(queue_len / k, 4.0) / 4.0, cluster.utilization(), 1.0], np.float32)
    return avg, glob


class ActorScorer:
    """Scores (job, server) pairs with a trained shared actor (mappo.model.Actor): the job embedding,
    the server's own features and its context [own features, mean-field average, global scalars]."""

    def __init__(self, actor):
        import torch

        self.actor, self.torch = actor, torch

    def __call__(self, cluster, job_feats, hosts, avg, glob):
        torch = self.torch
        b, d = hosts.shape
        hf = cluster.host_features(hosts.reshape(-1)).reshape(b, d, -1)
        ctx = np.concatenate([hf, np.broadcast_to(avg, hf.shape), np.broadcast_to(glob, (b, d, 3))], axis=-1)
        a = self.actor
        with torch.no_grad():
            ej = a.job(torch.as_tensor(job_feats))[:, None].expand(b, d, -1)
            eh = a.host(torch.as_tensor(hf))
            ec = a.ctx(torch.as_tensor(ctx, dtype=torch.float32))
            return a.pair(torch.cat([ej, eh, ec], dim=-1)).squeeze(-1).numpy()


def heuristic_scorer(kind):
    """Score of a server for a job from the server's own state only: packing (fewest free SMs left),
    spreading (most free SMs, i.e. join the least loaded of d), or random."""
    def score(cluster, job_feats, hosts, avg, glob):
        free = cluster.free[hosts].sum(-1).astype(np.float64)
        if kind == "pack":
            return -free
        if kind == "spread":
            return free
        return cluster.rng.random(hosts.shape)
    return score


def run_decentralized(cluster: Cluster, jobs: np.ndarray, scorer, d: int = 4, rounds: int = 4,
                      windows: int | None = None, order: str = "wsjf", max_duration=12 * 3600, max_wait=24 * 3600,
                      log=None):
    """Every window, every queued job asks d random servers; returns per-job waits (nan if never placed
    within the simulated windows) and timing (seconds per window, split decide / release)."""
    from cloudsim_gym.env import with_resources

    jobs = with_resources(jobs)
    n = len(jobs)
    arrival, gpus, sms, dur, prio = (jobs[:, 0], jobs[:, 1].astype(np.int64), jobs[:, 2].astype(np.int64),
                                     jobs[:, 4], jobs[:, 5])
    cores, ram = jobs[:, 6].astype(np.int64), jobs[:, 7].astype(np.int64)
    wait = np.full(n, np.nan)
    waiting = np.zeros(0, np.int64)
    by_arrival = np.argsort(arrival, kind="stable")
    nxt = 0
    last_window = windows if windows is not None else int(np.ceil(arrival.max() / cluster.window)) + 10 ** 6
    timing = []
    for w in range(last_window):
        t = w * cluster.window
        hi = np.searchsorted(arrival[by_arrival], t, side="left")
        waiting = np.concatenate([waiting, by_arrival[nxt:hi]])
        nxt = hi
        if waiting.size == 0:
            if nxt >= n:
                break
            continue
        t0 = time.perf_counter()
        cluster.release(t)
        t1 = time.perf_counter()
        key = dur[waiting] / prio[waiting] if order == "wsjf" else arrival[waiting]
        waiting = waiting[np.argsort(key, kind="stable")]
        avg, glob = mean_field(cluster, waiting.size)
        pending = waiting
        placed_any = np.zeros(0, np.int64)
        for _ in range(rounds):
            if pending.size == 0:
                break
            cand = cluster.rng.integers(0, cluster.n, (pending.size, d))
            ok = cluster.fits(cand, gpus[pending][:, None], sms[pending][:, None], cores[pending][:, None],
                              ram[pending][:, None])
            feats = np.stack([np.ones(pending.size), gpus[pending] / cluster.p, sms[pending] / SMS,
                              sms[pending] / SMS, dur[pending] / max_duration,
                              (t - arrival[pending]) / max_wait, prio[pending] / 2,
                              np.zeros(pending.size)], axis=1).astype(np.float32)
            score = np.where(ok, scorer(cluster, feats, cand, avg, glob), -np.inf)
            best = score.argmax(axis=1)
            has = np.isfinite(score[np.arange(pending.size), best])
            choice = cand[np.arange(pending.size), best]
            # one job per server per round, the first in priority order wins (pending is sorted)
            idx = np.flatnonzero(has)
            _, first = np.unique(choice[idx], return_index=True)
            winners = idx[np.sort(first)]
            won = np.zeros(pending.size, bool)
            if winners.size:
                jw = pending[winners]
                ok = cluster.place_many(choice[winners], gpus[jw], sms[jw], t, dur[jw], cores[jw], ram[jw])
                won[winners[ok]] = True
                wait[jw[ok]] = t + ACK - arrival[jw[ok]]
            placed_any = np.concatenate([placed_any, pending[won]])
            pending = pending[~won]
        waiting = np.setdiff1d(waiting, placed_any, assume_unique=True) if placed_any.size else waiting
        t2 = time.perf_counter()
        timing.append((t2 - t1, t1 - t0, len(placed_any), waiting.size))
        if log:
            log(w, t2 - t0, len(placed_any), waiting.size, cluster.utilization())
    return wait, np.array(timing)


# ---------------------------------------------------------------- streaming

class JobPool:
    """Job profiles to draw from: (gpus, sms, duration, priority, cpu cores, ram MB) arrays, e.g. the
    Alibaba 2023 tasks. Without cores and RAM a profile gets 4 cores and 16 GB per GPU."""

    def __init__(self, gpus, sms, duration, priority, cores=None, ram=None):
        self.gpus = np.asarray(gpus, np.int64)
        self.sms = np.asarray(sms, np.int64)
        self.dur = np.asarray(duration, np.float64)
        self.prio = np.asarray(priority, np.float64)
        self.cores, self.ram = Cluster.resources(self.gpus, cores, ram)
        self.work = self.gpus * self.sms / SMS * self.dur          # pGPU-seconds of each profile

    @classmethod
    def openb(cls, gpus_per_host=8):
        from cloudsim_gym.traces.openb import load

        d = load()
        d = d[d["num_gpu"] <= gpus_per_host]
        return cls(d["num_gpu"], d["sms"], d["duration_s"], d["priority"], d["cpu"], d["ram_mb"])

    def rate(self, load, num_pgpus):
        """Arrivals per second that offer `load` x the cluster's capacity in the long run."""
        return load * num_pgpus / self.work.mean()


def warm_start(cluster: Cluster, pool: JobPool, utilization: float, rng):
    """Fills the cluster as a stationary system would be: running jobs drawn in proportion to their
    pGPU-seconds (length-biased), each with a uniform residual run time, placed on random servers
    that fit, until `utilization` of the SMs is taken."""
    target = utilization * cluster.n * cluster.p * SMS
    taken = 0.0
    p = pool.work / pool.work.sum()
    while taken < target * 0.98:
        m = int(max(1000, (target - taken) / (pool.gpus * pool.sms).mean()))
        idx = rng.choice(len(p), m, p=p)
        resid = rng.random(m) * pool.dur[idx]
        host = rng.integers(0, cluster.n, m)
        _, first = np.unique(host, return_index=True)
        f = idx[first]
        ok = cluster.place_many(host[first], pool.gpus[f], pool.sms[f], -(ACK + cluster.cpu + COPY), resid[first],
                                pool.cores[f], pool.ram[f])
        taken = cluster.n * cluster.p * SMS * cluster.utilization()
        if not ok.any():
            break


def run_stream(cluster: Cluster, pool: JobPool, load: float, windows: int, scorer, d: int = 4, rounds: int = 4,
               warm: float | None = None, seed: int = 0, log=None):
    """Decentralized scheduling with arrivals generated window by window (no job table is kept).
    Returns aggregate statistics: mean and p95 wait of placed jobs (s), the priority-weighted mean wait
    counting jobs still waiting at the end at their wait so far, utilization, and the time per window."""
    rng = np.random.default_rng(seed)
    cluster.rng = rng
    if warm:
        warm_start(cluster, pool, warm, rng)
    lam = pool.rate(load, cluster.n * cluster.p) * cluster.window
    q_arr = np.zeros(0)
    q_idx = np.zeros(0, np.int64)
    waits, wprio = [], []
    t_decide = t_release = 0.0
    placed_total = arrived = 0
    utils = []
    for w in range(1, windows + 1):
        t = w * cluster.window
        m = rng.poisson(lam)
        arrived += m
        q_arr = np.concatenate([q_arr, t - cluster.window + rng.random(m) * cluster.window])
        q_idx = np.concatenate([q_idx, rng.integers(0, len(pool.dur), m)])
        t0 = time.perf_counter()
        cluster.release(t)
        t1 = time.perf_counter()
        order = np.argsort(pool.dur[q_idx] / pool.prio[q_idx], kind="stable")   # WSJF priority on conflicts
        q_arr, q_idx = q_arr[order], q_idx[order]
        avg, glob = mean_field(cluster, q_idx.size)
        pending = np.arange(q_idx.size)
        won_all = np.zeros(q_idx.size, bool)
        for _ in range(rounds):
            if pending.size == 0:
                break
            j = q_idx[pending]
            g, s = pool.gpus[j], pool.sms[j]
            cand = rng.integers(0, cluster.n, (pending.size, d))
            ok = cluster.fits(cand, g[:, None], s[:, None], pool.cores[j][:, None], pool.ram[j][:, None])
            feats = np.stack([np.ones(pending.size), g / cluster.p, s / SMS, s / SMS, pool.dur[j] / (12 * 3600),
                              (t - q_arr[pending]) / (24 * 3600), pool.prio[j] / 2, np.zeros(pending.size)],
                             axis=1).astype(np.float32)
            rows = np.flatnonzero(ok.any(axis=1))
            if rows.size == 0:
                break
            score = np.full(ok.shape, -np.inf)
            score[rows] = np.where(ok[rows], scorer(cluster, feats[rows], cand[rows], avg, glob), -np.inf)
            best = score.argmax(axis=1)
            choice = cand[np.arange(pending.size), best]
            idx = rows
            _, first = np.unique(choice[idx], return_index=True)
            winners = idx[np.sort(first)]
            jw = q_idx[pending[winners]]
            okp = cluster.place_many(choice[winners], pool.gpus[jw], pool.sms[jw], t, pool.dur[jw], pool.cores[jw],
                                     pool.ram[jw])
            won_all[pending[winners[okp]]] = True
            pending = pending[~np.isin(np.arange(pending.size), winners[okp])]
        t2 = time.perf_counter()
        wt = t + ACK - q_arr[won_all]
        waits.append(wt)
        wprio.append(pool.prio[q_idx[won_all]])
        placed_total += int(won_all.sum())
        q_arr, q_idx = q_arr[~won_all], q_idx[~won_all]
        t_decide += t2 - t1
        t_release += t1 - t0
        utils.append(cluster.utilization())
        if log:
            log(w, t2 - t0, int(won_all.sum()), q_idx.size, utils[-1])
    waits = np.concatenate(waits) if waits else np.zeros(0)
    wprio = np.concatenate(wprio) if wprio else np.zeros(0)
    still = (windows * cluster.window + ACK) - q_arr
    all_w = np.concatenate([waits, still])
    all_p = np.concatenate([wprio, pool.prio[q_idx]])
    return {"servers": cluster.n, "agents": cluster.n, "arrived": arrived, "placed": placed_total,
            "still_waiting": int(q_idx.size), "mean_wait": float(waits.mean()) if waits.size else float("nan"),
            "p95_wait": float(np.percentile(waits, 95)) if waits.size else float("nan"),
            "weighted_wait": float((all_w * all_p).sum() / all_p.sum()) if all_p.size else float("nan"),
            "utilization": float(np.mean(utils)), "s_per_window": (t_decide + t_release) / windows,
            "decide_s_per_window": t_decide / windows, "release_s_per_window": t_release / windows,
            "jobs_per_window": arrived / windows}
