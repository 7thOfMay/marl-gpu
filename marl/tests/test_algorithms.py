"""validation.algorithms without the simulator: the baselines on random observations, the MAPPO parts."""

import numpy as np
import pytest

from validation.algorithms import Report, check_baselines, check_mappo, check_strandfit, random_obs


def test_baselines_match_their_definitions():
    rng = np.random.default_rng(1)
    report = Report()
    check_baselines(report, [random_obs(rng) for _ in range(1000)], "random")
    check_strandfit(report)
    assert report.checks and not report.failures


def test_mappo_parts():
    pytest.importorskip("torch")
    report = Report()
    check_mappo(report, seed=1)
    assert report.checks and not report.failures
