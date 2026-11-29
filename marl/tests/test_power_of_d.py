"""experiments.power_of_d.PowerOfD on random whole-GPU windows: it only places jobs on hosts where
they fit, never over-commits a host, and gives a host at most one new job per round."""

import numpy as np

from cloudsim_gym.capacity import GPUS, VALID
from experiments.power_of_d import PowerOfD, heuristic_scorer
from validation.algorithms import GPUS_PER_HOST, HOSTS, QUEUE, Stub, committed, random_obs


def test_power_of_d_places_only_where_jobs_fit():
    rng = np.random.default_rng(3)
    env = Stub()
    for kind, d in (("pack", 4), ("spread", 4), ("random", 1)):
        policy = PowerOfD(env, heuristic_scorer(kind), d=d, rounds=4, seed=1)
        for _ in range(2000):
            obs = random_obs(rng)
            act = policy(obs)
            placed = (act >= 0) & (act < HOSTS)
            assert not (placed & (obs["queue"][:, VALID] == 0)).any()
            for k in np.flatnonzero(placed):
                assert obs["mask"][k, act[k]] == 1
            assert (committed(obs, act, GPUS_PER_HOST) >= 0).all()
            # at most `rounds` new jobs per host in one window (one per round)
            assert np.bincount(act[placed], minlength=HOSTS).max() <= 4


def test_power_of_d_with_every_host_asked_places_like_a_greedy_scheduler():
    """With d = HOSTS (every host asked) and pack scoring, every job that fits somewhere is placed
    within the rounds, except when it loses a round to a higher-priority job on the same host."""
    rng = np.random.default_rng(4)
    env = Stub()
    policy = PowerOfD(env, heuristic_scorer("pack"), d=64, rounds=QUEUE, seed=2)
    for _ in range(500):
        obs = random_obs(rng)
        act = policy(obs)
        free = committed(obs, act, GPUS_PER_HOST)
        need = np.rint(obs["queue"][:, GPUS] * GPUS_PER_HOST)
        deferred = (obs["queue"][:, VALID] > 0) & (act == env.defer_action)
        fits_left = deferred[:, None] & (obs["mask"] > 0) & (free[None, :] >= need[:, None])
        assert not fits_left.any()
