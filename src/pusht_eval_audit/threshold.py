"""Threshold sensitivity and rank-stability analysis.

Important unit note: ``eval_info.json`` stores ``max_reward``, which is
``min(coverage / 0.95, 1.0)`` in gym-pusht. A reward of 1.0 therefore means
"coverage >= 0.95" (the environment's success condition), not "coverage = 1.0".
For rewards below 1.0, coverage = reward * 0.95.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import wilson_ci

# The environment's success threshold is 0.95 coverage, stored as reward 1.0.
SUCCESS_COVERAGE = 0.95
COVERAGE_THRESHOLDS = (0.80, 0.85, 0.90, 0.95)


def coverage_to_reward(coverage: float) -> float:
    """Map a coverage threshold to the corresponding clipped reward threshold."""
    if coverage < 0 or coverage > 1:
        raise ValueError("coverage must be in [0, 1]")
    return min(coverage / SUCCESS_COVERAGE, 1.0)


def success_count_at_coverage(group: pd.DataFrame, coverage: float) -> int:
    """Episodes whose max reward reaches the given coverage threshold."""
    return int((group["max_reward"] >= coverage_to_reward(coverage)).sum())


def threshold_curve(
    frame: pd.DataFrame, coverage_thresholds: tuple[float, ...] = COVERAGE_THRESHOLDS
) -> pd.DataFrame:
    """Success rate and Wilson interval at each coverage threshold."""
    rows = []
    for coverage in coverage_thresholds:
        reward_threshold = coverage_to_reward(coverage)
        for model, group in frame.groupby("model", sort=True):
            k = int((group["max_reward"] >= reward_threshold).sum())
            n = len(group)
            low, high = wilson_ci(k, n)
            rows.append(
                {
                    "model": model,
                    "model_label": group["model_label"].iloc[0],
                    "coverage_threshold": coverage,
                    "reward_threshold": reward_threshold,
                    "successes": k,
                    "n": n,
                    "rate": k / n,
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    return pd.DataFrame(rows)


def infer_success_rule(frame: pd.DataFrame) -> pd.DataFrame:
    """Check whether the reported ``success`` flag is ``max_reward >= 1.0``.

    For each model we report the lowest max_reward among reported successes and
    the highest max_reward among reported failures. A 1.0/1.0 split means the
    flag is the environment's coverage>=0.95 rule, expressed in reward units.
    """
    rows = []
    for model, group in frame.groupby("model", sort=True):
        successes = group.loc[group["success_reported"], "max_reward"]
        failures = group.loc[~group["success_reported"], "max_reward"]
        mismatches = int((group["success_reported"] != (group["max_reward"] >= 1.0)).sum())
        failure_max_reward = float(failures.max()) if len(failures) else np.nan
        rows.append(
            {
                "model": model,
                "model_label": group["model_label"].iloc[0],
                "success_min_reward": float(successes.min()) if len(successes) else np.nan,
                "failure_max_reward": failure_max_reward,
                "failure_max_coverage": (
                    failure_max_reward * SUCCESS_COVERAGE
                    if not np.isnan(failure_max_reward)
                    else np.nan
                ),
                "mismatches_vs_ge_1_0": mismatches,
                "n": len(group),
            }
        )
    return pd.DataFrame(rows)


def near_miss_table(
    frame: pd.DataFrame,
    edges: tuple[float, ...] = (0.80, 0.85, 0.90, 0.95),
) -> pd.DataFrame:
    """Count episodes by coverage band, including the 0.90-0.95 near-miss band."""
    rows = []
    for model, group in frame.groupby("model", sort=True):
        # max_reward == 1.0 is censored: coverage is at least 0.95.
        coverage = np.where(
            group["max_reward"] >= 1.0,
            np.nan,
            group["max_reward"].to_numpy() * SUCCESS_COVERAGE,
        )
        row = {"model": model, "model_label": group["model_label"].iloc[0]}
        row["<0.80"] = int((coverage < edges[0]).sum())
        for low, high in zip(edges[:-1], edges[1:]):
            row[f"[{low:.2f},{high:.2f})"] = int(((coverage >= low) & (coverage < high)).sum())
        row["at_least_0.95"] = int((group["max_reward"] >= 1.0).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def rank_flip_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Compare model ranks under three defensible metrics.

    Metric A: success at coverage >= 0.95 (the environment's rule).
    Metric B: success at coverage >= 0.90 (a 5-point looser bar).
    Metric C: mean cumulative reward per episode.
    """
    table = (
        frame.assign(
            success_095=(frame["max_reward"] >= 1.0).astype(int),
            success_090=(frame["max_reward"] >= coverage_to_reward(0.90)).astype(int),
        )
        .groupby(["model", "model_label"], as_index=False)
        .agg(
            success_095=("success_095", "mean"),
            success_090=("success_090", "mean"),
            mean_sum_reward=("sum_reward", "mean"),
        )
    )

    table["rank_success_095"] = table["success_095"].rank(ascending=False, method="min").astype(int)
    table["rank_success_090"] = table["success_090"].rank(ascending=False, method="min").astype(int)
    table["rank_sum"] = table["mean_sum_reward"].rank(ascending=False, method="min").astype(int)
    table["rank_change_095_vs_sum"] = table["rank_success_095"] - table["rank_sum"]
    table["rank_change_090_vs_sum"] = table["rank_success_090"] - table["rank_sum"]
    return table.sort_values("success_095", ascending=False).reset_index(drop=True)
