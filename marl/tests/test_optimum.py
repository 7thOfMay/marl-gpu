"""The optimum solvers of validation/optimum.py, without the simulator."""

import numpy as np
import pytest

from validation.optimum import GridInstance, brute_force, solve_cpsat
from validation.smith import smith_order, waits_of
from validation.tier1 import make_table

CONFIG = {"schedulingInterval": 10, "placementWindow": 10, "cpuSeconds": 0}


def test_window_rules():
    inst = GridInstance.from_table(np.array([[r, 1, 10, 16384, d, 1] for r, d in
                                             [(0, 95), (10, 100), (11, 5), (20, 99)]], float), 1, 4, CONFIG)
    # An arrival exactly at the first window misses it; at a later window it does not
    assert inst.earliest.tolist() == [0, 1, 1, 1]
    # kW - 5 occupies k windows, kW occupies k + 1
    assert inst.occupancy.tolist() == [10, 11, 1, 10]


@pytest.mark.parametrize("seed", range(8))
def test_brute_force_equals_cpsat(seed):
    rng = np.random.default_rng(seed)
    inst = GridInstance.from_table(make_table(rng, 6, 10), 2, 4, CONFIG)
    cp = solve_cpsat(inst)
    bf, k, host = brute_force(inst)
    assert cp.optimal and cp.score == pytest.approx(bf)
    assert not inst.check(cp.start, cp.host) and not inst.check(k, host)
    # Dropping the grid can only help
    assert solve_cpsat(inst, grid=False).score <= cp.score + 1e-9


@pytest.mark.parametrize("seed", range(4))
def test_cpsat_matches_smith(seed):
    """One host, whole-host jobs, all queued before the first window: Smith's rule is optimal."""
    rng = np.random.default_rng(seed)
    q = rng.integers(1, 11, 7) * 10
    w = rng.choice([0.5, 1, 2, 5], 7)
    table = np.column_stack([np.zeros(7), np.full(7, 4), np.full(7, 10), np.full(7, 16384), q - 5, w])
    inst = GridInstance.from_table(table, 1, 4, CONFIG)
    smith = waits_of(smith_order(q, w), q) + 10.01
    assert solve_cpsat(inst).score == pytest.approx(float((w * smith).sum() / w.sum()))
