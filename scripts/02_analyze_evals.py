#!/usr/bin/env python
"""Analyse public PushT eval logs.

Outputs (all under ``results/``):
  - model_metrics.csv      one row per checkpoint
  - threshold_curve.csv    success rate at coverage 0.80 ... 0.95
  - near_miss.csv          coverage bands, including 0.90-0.95
  - paired_diffs.csv       paired bootstrap for shared-seed checkpoints
  - rank_flip.csv          success vs mean cumulative reward
  - summary.json           machine-readable headline numbers
  - figures/*.png          four figures used in the report
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pusht_eval_audit.load import load_eval_logs
from pusht_eval_audit.metrics import paired_bootstrap_diff, wilson_ci
from pusht_eval_audit.threshold import (
    COVERAGE_THRESHOLDS,
    coverage_to_reward,
    infer_success_rule,
    near_miss_table,
    rank_flip_table,
    success_count_at_coverage,
    threshold_curve,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    raise TypeError(f"not JSON serialisable: {type(value)}")


def build_model_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, group in frame.groupby("model", sort=True):
        n = len(group)
        k_reported = int(group["success_reported"].sum())
        k_095 = success_count_at_coverage(group, 0.95)
        k_090 = success_count_at_coverage(group, 0.90)
        rep_low, rep_high = wilson_ci(k_reported, n)
        p95_low, p95_high = wilson_ci(k_095, n)
        p90_low, p90_high = wilson_ci(k_090, n)
        rows.append(
            {
                "model": model,
                "model_label": group["model_label"].iloc[0],
                "n": n,
                "success_reported": k_reported / n,
                "success_reported_ci_low": rep_low,
                "success_reported_ci_high": rep_high,
                "success_095": k_095 / n,
                "success_095_ci_low": p95_low,
                "success_095_ci_high": p95_high,
                "success_090": k_090 / n,
                "success_090_ci_low": p90_low,
                "success_090_ci_high": p90_high,
                "gap_pp": (k_090 - k_095) / n * 100,
                "mean_max_reward": float(group["max_reward"].mean()),
                "median_max_reward": float(group["max_reward"].median()),
                "mean_sum_reward": float(group["sum_reward"].mean()),
                "median_sum_reward": float(group["sum_reward"].median()),
            }
        )
    return pd.DataFrame(rows).sort_values("success_095", ascending=False).reset_index(drop=True)


def paired_table(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    work["success_095"] = (work["max_reward"] >= 1.0).astype(int)
    work["success_090"] = (work["max_reward"] >= coverage_to_reward(0.90)).astype(int)
    seed_sets = {m: set(g["seed"]) for m, g in work.groupby("model")}
    shared = [
        m for m, s in seed_sets.items() if s == seed_sets["lerobot/diffusion_pusht_keypoints"]
    ]
    rows = []
    for i, model_a in enumerate(shared):
        for model_b in shared[i + 1 :]:
            for column in ("success_095", "success_090", "sum_reward", "max_reward"):
                out = paired_bootstrap_diff(work, model_a, model_b, column)
                rows.append(
                    {
                        "model_a": out["model_a"],
                        "model_b": out["model_b"],
                        "column": column,
                        "n_pairs": out["n_pairs"],
                        "mean_diff": out["mean_diff"],
                        "ci_low": out["ci_low"],
                        "ci_high": out["ci_high"],
                        "significant_95": (out["ci_low"] > 0) or (out["ci_high"] < 0),
                    }
                )
    return pd.DataFrame(rows)


def plot_threshold_curve(curve: pd.DataFrame) -> None:
    pivot = curve.pivot(index="coverage_threshold", columns="model_label", values="rate")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for column in pivot.columns:
        ax.plot(pivot.index, pivot[column] * 100, marker="o", label=column)
    ax.axvline(0.95, color="black", linestyle="--", linewidth=1)
    ax.text(0.951, 5, "env success = 0.95", rotation=90, va="bottom", fontsize=8)
    ax.set_xlabel("Required coverage for success")
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Success rate depends heavily on the required coverage")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "threshold_curve.png", dpi=160)
    plt.close(fig)


def plot_ecdf(frame: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for model, group in frame.groupby("model_label"):
        values = np.sort(group["max_reward"].to_numpy())
        y = np.arange(1, len(values) + 1) / len(values)
        ax.plot(values, y * 100, label=model, linewidth=1.4)
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_xlim(0.80, 1.005)
    ax.set_xlabel("Episode max reward (1.0 = coverage >= 0.95)")
    ax.set_ylabel("Cumulative share of episodes (%)")
    ax.set_title("The success boundary sits in a dense part of the distribution")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "max_reward_ecdf.png", dpi=160)
    plt.close(fig)


def plot_rank_flip(table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.scatter(table["mean_sum_reward"], table["success_095"] * 100, s=60)
    for _, row in table.iterrows():
        ax.annotate(
            row["model_label"],
            (row["mean_sum_reward"], row["success_095"] * 100),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )
    ax.set_xlabel("Mean cumulative reward per episode")
    ax.set_ylabel("Success @ coverage >= 0.95 (%)")
    ax.set_title("The 'best' policy changes with the metric")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "rank_flip.png", dpi=160)
    plt.close(fig)


def plot_near_miss(table: pd.DataFrame) -> None:
    categories = ["at_least_0.95", "[0.90,0.95)", "[0.85,0.90)", "[0.80,0.85)", "<0.80"]
    labels = ["coverage >= 0.95", "0.90-0.95", "0.85-0.90", "0.80-0.85", "< 0.80"]
    colors = ["#2a9d8f", "#8ab17d", "#e9c46a", "#f4a261", "#e76f51"]
    table = table.set_index("model_label").loc[:, categories]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    left = np.zeros(len(table))
    for category, label, color in zip(categories, labels, colors):
        values = table[category].to_numpy()
        ax.barh(table.index, values, left=left, label=label, color=color)
        left += values
    ax.set_xlabel("Episodes")
    ax.set_title("Where the failures are: near-misses vs clear failures")
    ax.legend(fontsize=8, ncol=5, loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "near_miss.png", dpi=160)
    plt.close(fig)


def main() -> None:
    frame = load_eval_logs(ROOT / "data" / "eval_logs")
    model_table = build_model_table(frame)
    rule = infer_success_rule(frame)
    curve = threshold_curve(frame, COVERAGE_THRESHOLDS)
    near = near_miss_table(frame)
    rank = rank_flip_table(frame)
    paired = paired_table(frame)

    model_table.to_csv(RESULTS / "model_metrics.csv", index=False)
    rule.to_csv(RESULTS / "inferred_rule.csv", index=False)
    curve.to_csv(RESULTS / "threshold_curve.csv", index=False)
    near.to_csv(RESULTS / "near_miss.csv", index=False)
    rank.to_csv(RESULTS / "rank_flip.csv", index=False)
    paired.to_csv(RESULTS / "paired_diffs.csv", index=False)

    summary = {
        "n_models": int(frame["model"].nunique()),
        "n_episodes_per_model": int(frame.groupby("model").size().iloc[0]),
        "models": sorted(frame["model"].unique().tolist()),
        "reported_rule_mismatches": int(rule["mismatches_vs_ge_1_0"].sum()),
        "headline": {
            row["model"]: {
                "success_reported": float(row["success_reported"]),
                "success_095": float(row["success_095"]),
                "success_090": float(row["success_090"]),
                "gap_pp": float(row["gap_pp"]),
                "mean_sum_reward": float(row["mean_sum_reward"]),
            }
            for _, row in model_table.iterrows()
        },
        "rank_flip": rank.to_dict(orient="records"),
    }
    (RESULTS / "summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default), encoding="utf-8"
    )

    plot_threshold_curve(curve)
    plot_ecdf(frame)
    plot_rank_flip(rank)
    plot_near_miss(near)

    print("== Model table ==")
    print(model_table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n== Inferred success rule ==")
    print(rule.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n== Rank flip ==")
    print(rank.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n== Paired differences (shared seeds only) ==")
    sig = paired[paired["significant_95"]]
    print(sig.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved results to {RESULTS}")


if __name__ == "__main__":
    main()
