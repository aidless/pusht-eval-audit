"""Small, dependency-light statistics used by the audit."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        raise ValueError("n must be positive")
    if successes < 0 or successes > n:
        raise ValueError("successes must be in [0, n]")
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def bootstrap_mean_ci(
    values: np.ndarray | pd.Series,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean."""
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        raise ValueError("values must not be empty")
    rng = np.random.default_rng(seed)
    draws = rng.choice(array, size=(n_boot, array.size), replace=True).mean(axis=1)
    return float(np.quantile(draws, alpha / 2)), float(np.quantile(draws, 1 - alpha / 2))


def success_rate(frame: pd.DataFrame, threshold: float) -> pd.Series:
    """Per-model fraction of episodes with ``max_reward >= threshold``."""
    flagged = frame["max_reward"] >= threshold
    return flagged.groupby(frame["model"]).mean()


def summarize_at_threshold(frame: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Per-model success count, rate and Wilson interval at one threshold."""
    rows = []
    for model, group in frame.groupby("model", sort=True):
        k = int((group["max_reward"] >= threshold).sum())
        n = len(group)
        low, high = wilson_ci(k, n)
        rows.append(
            {
                "model": model,
                "model_label": group["model_label"].iloc[0],
                "threshold": threshold,
                "successes": k,
                "n": n,
                "rate": k / n,
                "ci_low": low,
                "ci_high": high,
            }
        )
    return pd.DataFrame(rows).sort_values("rate", ascending=False).reset_index(drop=True)


def paired_bootstrap_diff(
    frame: pd.DataFrame,
    model_a: str,
    model_b: str,
    column: str,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Paired bootstrap of ``model_a - model_b`` on rows sharing a seed.

    Returns a dict with the mean difference, its percentile interval and the
    number of paired episodes. Raises if the two models do not share seeds.
    """
    a = frame.loc[frame["model"] == model_a, ["seed", column]].rename(columns={column: "a"})
    b = frame.loc[frame["model"] == model_b, ["seed", column]].rename(columns={column: "b"})
    paired = a.merge(b, on="seed", how="inner")
    if paired.empty:
        raise ValueError(f"{model_a} and {model_b} share no seeds")

    diffs = (paired["a"] - paired["b"]).to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.choice(diffs, size=(n_boot, diffs.size), replace=True).mean(axis=1)
    return {
        "model_a": model_a,
        "model_b": model_b,
        "column": column,
        "n_pairs": int(diffs.size),
        "mean_diff": float(diffs.mean()),
        "ci_low": float(np.quantile(draws, alpha / 2)),
        "ci_high": float(np.quantile(draws, 1 - alpha / 2)),
    }


def rank_table(frame: pd.DataFrame, metric: str, ascending: bool = False) -> pd.DataFrame:
    """Rank models by a per-episode metric's mean, with a bootstrap interval."""
    rows = []
    for model, group in frame.groupby("model", sort=True):
        low, high = bootstrap_mean_ci(group[metric].to_numpy())
        rows.append(
            {
                "model": model,
                "model_label": group["model_label"].iloc[0],
                "mean": float(group[metric].mean()),
                "ci_low": low,
                "ci_high": high,
            }
        )
    table = pd.DataFrame(rows).sort_values("mean", ascending=ascending).reset_index(drop=True)
    table["rank"] = np.arange(1, len(table) + 1)
    return table
