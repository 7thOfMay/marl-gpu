"""Tests of the pieces added after the advisor's feedback that need no JVM: fastsim's placement,
the model survey, the GPU-sharing workload and the metrics."""

from pathlib import Path

import numpy as np
import pytest

from cloudsim_gym.traces import models
from fastsim.sim import ACK, COPY, Cluster, JobPool, heuristic_scorer, run_centralized, run_stream


def test_first_fit_on_pgpus_and_release():
    c = Cluster(2, pgpus=4, cpu_seconds=1)
    assert c.place(0, gpus=2, sms=3, t=0.0, duration=100)       # 3+3 SMs on pGPU 0
    assert c.free[0].tolist() == [4, 10, 10, 10]
    assert c.place(0, gpus=1, sms=5, t=0.0, duration=10)        # pGPU 0 has 4 left: goes to pGPU 1
    assert c.free[0].tolist() == [4, 5, 10, 10]
    assert not c.place(0, gpus=4, sms=10, t=0.0, duration=10)   # only 2 idle pGPUs: refused, unchanged
    assert c.free[0].tolist() == [4, 5, 10, 10]
    assert c.cores[0] == 12
    c.release(0.0 + ACK + 1 + COPY + 10 + COPY)                 # the 10 s job ends
    assert c.free[0].tolist() == [4, 10, 10, 10] and c.cores[0] == 8


def test_place_many_matches_place_one_by_one():
    rng = np.random.default_rng(0)
    a, b = Cluster(50, 8), Cluster(50, 8)
    for _ in range(20):
        hosts = rng.choice(50, 20, replace=False)
        gpus, sms = rng.choice([1, 2, 4], 20), rng.choice([1, 3, 5, 10], 20)
        ok = a.place_many(hosts, gpus, sms, 0.0, np.full(20, 50.0))
        ok1 = [b.place(int(h), int(g), int(s), 0.0, 50.0) for h, g, s in zip(hosts, gpus, sms)]
        assert ok.tolist() == ok1
    assert np.array_equal(a.free, b.free) and np.array_equal(a.cores, b.cores)


def test_core_limit_20_vgpus_per_host():
    c = Cluster(1, pgpus=8)
    assert all(c.place(0, 1, 1, 0.0, 10) for _ in range(20))
    assert not c.place(0, 1, 1, 0.0, 10)                        # 80 cores / 4 per vGPU


def test_centralized_waits_follow_the_window_grid():
    jobs = np.array([[0.0, 4, 10, 16384, 100, 1], [5.0, 4, 10, 16384, 100, 1], [6.0, 4, 10, 16384, 100, 1]])
    wait, host = run_centralized(Cluster(1, pgpus=8, window=60), jobs)
    # first window after t=0 is 60; two jobs fit at once, the third waits for a release at 60+101.14
    assert wait[:2].tolist() == pytest.approx([60.01, 55.01])
    assert wait[2] == pytest.approx(180 + ACK - 6.0)


def test_stream_conserves_jobs_and_capacity():
    rng = np.random.default_rng(1)
    pool = JobPool(rng.choice([1, 1, 2, 8], 200), rng.choice([2, 5, 10], 200), rng.uniform(30, 3000, 200),
                   rng.choice([0.5, 1, 2], 200))
    for kind, d in (("random", 1), ("spread", 4), ("pack", 4)):
        c = Cluster(200, 8, seed=0)
        r = run_stream(c, pool, 1.1, 30, heuristic_scorer(kind), d=d, warm=0.9, seed=2)
        assert r["arrived"] == r["placed"] + r["still_waiting"]
        assert (c.free >= 0).all() and (c.free <= 10).all() and (c.cores <= 80).all()
        # the free SMs are exactly what the running jobs leave
        used = np.zeros_like(c.free, dtype=np.int64)
        np.add.at(used, (c.r_host, c.r_pgpu), c.r_sms)
        assert np.array_equal(used + c.free, np.full_like(used, 10))


def test_survey_precision_and_serving_profile():
    by = {m.name: m for m in models.MODELS}
    assert by["Qwen2.5-0.5B"].precision()[0] == "FP16"
    assert by["Llama-3.1-8B"].precision()[0] == "INT8"           # 16 GB in FP16 does not fit
    assert by["Qwen2.5-14B"].precision()[0] == "INT4"
    m = by["Llama-3.2-1B"]
    # memory-bound decode at batch 1: weights / bandwidth per token
    assert m.decode_tokens_per_s(2.0, batch=1) == pytest.approx(1 / (m.weights(2) / 200e9 + 1024 * m.kv_per_token
                                                                       / 200e9), rel=1e-6)
    sms = [models.serving_profile(m, d).sms for d in (5, 50, 200, 1000)]
    assert sms == sorted(sms) and sms[-1] == 10


@pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / "data" / "openb_pod_list_default.csv").exists(),
                    reason="needs data/openb_pod_list_default.csv")
def test_sharing_slices_same_jobs_two_modes():
    from cloudsim_gym.traces.openb import SharingSlices

    share, whole, tokens, info = SharingSlices(64).sample(np.random.default_rng(0), 0.8)
    assert np.array_equal(share[:, [0, 1, 4, 5, 6, 7]], whole[:, [0, 1, 4, 5, 6, 7]])
    assert (share[:, 6] <= 80).all() and (share[:, 7] <= 512 * 1024).all()
    assert (whole[:, 2] == 10).all() and (share[:, 2] <= 10).all() and (share[:, 2] < 10).any()
    assert info["load"] == pytest.approx(0.8, abs=0.05)
    assert (tokens[share[:, 5] != 2] == 0).all()                 # only latency-sensitive tasks serve tokens


def test_metrics_tokens_and_energy():
    from experiments.common import metrics

    table = np.array([[0, 1, 5, 8192, 100, 2], [0, 1, 10, 16384, 100, 1]], float)
    stats = {"weighted_score": 1, "avg_wait": 1, "makespan": 3600, "avg_gpu_util": 0.5, "rejected": 0,
             "energy_j": 3.6e6, "energy_cpu_j": 1.8e6, "energy_gpu_j": 1.8e6, "starts": [10, 20],
             "finishes": [110, 120]}
    out = metrics(stats, table, tokens_per_s=[50, 0], horizon=60)
    assert out["tokens_m"] == pytest.approx(50 * 100 / 1e6)
    assert out["tokens_per_min"] == pytest.approx(50 * 50)           # served from 10 s to the 60 s horizon
    assert out["work_gpu_h"] == pytest.approx((0.5 * 100 + 100) / 3600)
    assert out["energy_kwh"] == pytest.approx(1.0)


@pytest.mark.parametrize("cores,ram_mb", [(40, 1000), (8, 300 * 1024)])
def test_cpu_and_ram_bind_in_cloudsim_and_fastsim(cores, ram_mb):
    """One host with 4 free pGPUs and three 1-GPU jobs of 2 SMs: GPU-wise all fit at once, but with
    40 cores each (80 per host) or 300 GB each (512 GB per host) the CPU or RAM lets only 2 or 1 run.
    Hand-computed waits: arrival 0.5, first window 10, start +0.01, occupancy duration + 1.13 s."""
    from cloudsim_gym import CloudSimGpuEnv
    from cloudsim_gym.baselines import BestFit

    table = np.array([[0.5, 1, 2, 3276, 100, 1, cores, ram_mb]] * 3, float)
    env = CloudSimGpuEnv(config={"numHosts": 1, "queueSize": 4, "placementWindow": 10, "schedulingInterval": 10,
                                 "maxWait": 3600, "maxDuration": 1000}, jobs=table)
    try:
        policy = BestFit(env)
        obs, _ = env.reset()
        done = False
        while not done:
            obs, _, done, _, info = env.step(policy(obs))
        waits = np.array(info["episode_stats"]["waits"])
        assert info["episode_stats"]["invalid_actions"] == 0      # the tracker saw the CPU/RAM limit
    finally:
        env.close()
    after_first = 120 + ACK - 0.5          # released at 10.01 + 101.13 = 111.14 -> window 120
    expect = [9.51, 9.51, after_first] if cores == 40 else [9.51, after_first, 230 + ACK - 0.5]
    assert waits.tolist() == pytest.approx(expect, abs=1e-3)
    fs, _ = run_centralized(Cluster(1, pgpus=4, window=10, queue_size=4), table, "fifo", "bestfit",
                            tracker="aggregate")
    assert fs.tolist() == pytest.approx(expect, abs=1e-3)
