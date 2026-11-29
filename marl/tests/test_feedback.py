"""Tests of the pieces added after the advisor's feedback: the model survey, the GPU-sharing
workload, the metrics, CPU/RAM limits in CloudSim and the energy-aware baselines."""

from pathlib import Path

import numpy as np
import pytest

from cloudsim_gym.traces import models
ACK = 0.01  # CloudSim starts a job 0.01 s after its window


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
             "finishes": [110, 120], "waits": [10, 20]}
    out = metrics(stats, table, tokens_per_s=[50, 0], horizon=60)
    assert out["tokens_m"] == pytest.approx(50 * 100 / 1e6)
    assert out["tokens_per_min"] == pytest.approx(50 * 50)           # served from 10 s to the 60 s horizon
    assert out["work_gpu_h"] == pytest.approx((0.5 * 100 + 100) / 3600)
    assert out["energy_kwh"] == pytest.approx(1.0)


@pytest.mark.parametrize("cores,ram_mb", [(40, 1000), (8, 300 * 1024)])
def test_cpu_and_ram_bind_in_cloudsim(cores, ram_mb):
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


def test_pabfd_wakes_least_hardware():
    """By hand: host 0 is empty, host 1 has a pGPU half used (7.5 free SMs-worth, 7 idle pGPUs),
    host 2 has 6 idle pGPUs and no partly used one. The whole-GPU job (largest, placed first) wakes
    one pGPU on host 1 or 2 (12.5 W) rather than host 0 too (118 + 12.5 W); BestFit picks host 2.
    The 0.3-GPU job then fits in host 1's half-used pGPU and wakes nothing."""
    from types import SimpleNamespace

    from cloudsim_gym.baselines import PABFD

    p, H = 8, 3
    queue = np.zeros((2, 7), np.float32)
    queue[0, :5] = [1, 1 / p, 0.3, 0.3, 100]      # shared job: 1 vGPU of 0.3
    queue[1, :5] = [1, 1 / p, 1.0, 1.0, 100]      # whole-GPU job
    hosts = np.array([[1, 1, 1, 1], [7.5 / p, 7.5 / p, 7 / p, 0.9], [6 / p, 6 / p, 6 / p, 0.8]], np.float32)
    obs = {"queue": queue, "mask": np.ones((2, H)), "hosts": hosts, "host_ram": np.ones(H, np.float32),
           "demand": np.zeros((2, 2), np.float32)}
    env = SimpleNamespace(queue_size=2, defer_action=H, pgpus_per_host=p)
    assert list(PABFD(env)(obs)) == [1, 2]


def test_sla_and_esv_by_hand():
    """Waits 100 s (run 50 s: within the 120 s floor), 200 s (run 1000 s: within its run time),
    300 s (run 100 s: violated) and a rejected job: 2 of 4 violate; ESV = 10 kWh x 0.5."""
    from experiments.common import metrics

    table = np.array([[0, 1, 10, 16384, d, 1, 4, 16384] for d in (50, 1000, 100, 100)], float)
    stats = {"starts": [100, 200, 300, -1], "finishes": [150, 1200, 400, -1], "waits": [100, 200, 300, 9e9],
             "weighted_score": 0, "avg_wait": 0, "makespan": 0, "avg_gpu_util": 0, "rejected": 1,
             "energy_j": 10 * 3.6e6, "energy_cpu_j": 0, "energy_gpu_j": 0}
    m = metrics(stats, table)
    assert m["sla_violation"] == 0.5 and abs(m["esv"] - 5.0) < 1e-9
