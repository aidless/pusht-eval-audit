"""Tests for threshold sensitivity and rank flips."""

from __future__ import annotations

import pandas as pd
import pytest

from pusht_eval_audit.threshold import (
    infer_success_rule,
    near_miss_table,
    rank_flip_table,
    threshold_curve,
)


def make_frame() -> pd.DataFrame:
    rows = []
    # Model "strict": wins on success@0.95 but has lower cumulative reward.
    for i, (reward, total) in enumerate([(1.0, 50), (0.99, 50), (0.96, 50), (0.80, 10)]):
        rows.append(
            {
                "model": "strict",
                "model_label": "Strict",
                "seed": i,
                "episode": i,
                "max_reward": reward,
                "sum_reward": total,
                "success_reported": reward >= 1.0,
            }
        )
    # Model "sum": wins on cumulative reward but is worse at the 0.95 boundary.
    for i, (reward, total) in enumerate([(1.0, 100), (0.94, 100), (0.94, 100), (0.94, 100)]):
        rows.append(
            {
                "model": "sum",
                "model_label": "Sum",
                "seed": i,
                "episode": i,
                "max_reward": reward,
                "sum_reward": total,
                "success_reported": reward >= 1.0,
            }
        )
    return pd.DataFrame(rows)


def test_infer_success_rule_matches_ge_1():
    rule = infer_success_rule(make_frame())
    assert rule["mismatches_vs_ge_1_0"].sum() == 0
    assert rule.loc[rule["model"] == "strict", "success_min_reward"].item() == 1.0


def test_threshold_curve_changes_with_threshold():
    curve = threshold_curve(make_frame(), coverage_thresholds=(0.90, 0.95))
    strict_090 = curve.query("model == 'strict' and coverage_threshold == 0.90")["rate"].item()
    strict_095 = curve.query("model == 'strict' and coverage_threshold == 0.95")["rate"].item()
    # 0.90 coverage -> reward 0.947; three of four episodes pass.
    assert strict_090 == pytest.approx(3 / 4)
    # 0.95 coverage -> reward 1.0; only the perfect episode passes.
    assert strict_095 == pytest.approx(1 / 4)


def test_rank_flip_table_detects_a_flip():
    table = rank_flip_table(make_frame())
    strict = table.query("model == 'strict'").iloc[0]
    sum_model = table.query("model == 'sum'").iloc[0]
    assert strict["rank_success_095"] == 1
    assert sum_model["rank_sum"] == 1
    assert strict["rank_sum"] == 2


def test_near_miss_counts():
    table = near_miss_table(make_frame())
    strict = table.query("model == 'strict'").iloc[0]
    # rewards 0.99 and 0.96 -> coverage 0.9405 and 0.912
    assert strict["[0.90,0.95)"] == 2
    assert strict["at_least_0.95"] == 1
    assert strict["<0.80"] == 1
