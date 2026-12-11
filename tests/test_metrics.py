"""Tests for the statistics helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pusht_eval_audit.metrics import (
    bootstrap_mean_ci,
    paired_bootstrap_diff,
    success_rate,
    wilson_ci,
)


def test_wilson_ci_known_values():
    low, high = wilson_ci(0, 10)
    assert low == 0.0
    assert 0.25 < high < 0.30

    low, high = wilson_ci(5, 10)
    assert 0.23 < low < 0.24
    assert 0.76 < high < 0.77

    low, high = wilson_ci(10, 10)
    assert 0.70 < low < 0.73
    assert high == 1.0


def test_wilson_ci_rejects_bad_input():
    with pytest.raises(ValueError):
        wilson_ci(1, 0)
    with pytest.raises(ValueError):
        wilson_ci(11, 10)


def test_bootstrap_mean_ci_constant():
    low, high = bootstrap_mean_ci(np.ones(50), n_boot=500, seed=0)
    assert low == pytest.approx(1.0)
    assert high == pytest.approx(1.0)


def test_success_rate_by_model():
    frame = pd.DataFrame(
        {
            "model": ["a", "a", "a", "b", "b"],
            "max_reward": [1.0, 0.96, 0.90, 0.99, 0.80],
        }
    )
    rates = success_rate(frame, 0.95)
    assert rates["a"] == pytest.approx(2 / 3)
    assert rates["b"] == pytest.approx(1 / 2)


def test_paired_bootstrap_constant_difference():
    frame = pd.DataFrame(
        {
            "model": ["a"] * 20 + ["b"] * 20,
            "seed": list(range(20)) * 2,
            "value": [1.0] * 20 + [0.0] * 20,
        }
    )
    result = paired_bootstrap_diff(frame, "a", "b", "value", n_boot=500, seed=0)
    assert result["n_pairs"] == 20
    assert result["mean_diff"] == pytest.approx(1.0)
    assert result["ci_low"] == pytest.approx(1.0)
    assert result["ci_high"] == pytest.approx(1.0)
