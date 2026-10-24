"""Tier-0 cases as pytest tests: one test per (case, policy), same checks as python -m validation.tier0."""

import pytest

from cloudsim_gym.instances import load
from validation.tier0 import case_files, check

RUNS = [(path, i) for path in case_files() for i in range(len(load(path).expect))]


@pytest.mark.parametrize("path, index", RUNS, ids=[f"{p.stem}-{i}" for p, i in RUNS])
def test_tier0(path, index):
    inst = load(path)
    res = check(inst, inst.expect[index])
    failed = [text for ok, text in res.checks if not ok]
    assert not failed, "; ".join(failed + res.invariant_messages)
