"""Tests for the dataset audit helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pusht_eval_audit.dataset_audit import (
    _action_stats,
    _episode_lengths,
    _label_stats,
    _timestamp_stats,
)


def make_frame() -> pd.DataFrame:
    rows = []
    for episode, length in [(0, 4), (1, 6)]:
        for i in range(length):
            rows.append(
                {
                    "observation.state": [float(i), float(i)],
                    "action": [float(i), float(i)],
                    "episode_index": episode,
                    "frame_index": i,
                    "timestamp": i * 0.1,
                    "next.reward": 0.0,
                    "next.done": i == length - 1,
                    "next.success": False,
                    "task_index": 0,
                }
            )
    return pd.DataFrame(rows)


def test_episode_lengths():
    stats = _episode_lengths(make_frame())
    assert stats["n_episodes"] == 2
    assert stats["n_frames"] == 10
    assert stats["min"] == 4
    assert stats["max"] == 6
    assert stats["mean"] == 5.0


def test_timestamps_are_consistent():
    stats = _timestamp_stats(make_frame())
    assert stats["mean_dt"] == 0.1
    assert stats["max_abs_deviation"] < 1e-6
    assert stats["non_monotonic_steps"] == 0


def test_action_stats_and_tracking_error():
    stats = _action_stats(make_frame())
    assert stats["dim"] == 2
    assert stats["min"] == [0.0, 0.0]
    assert stats["max"] == [5.0, 5.0]
    # action[t] == state[t], so the distance to the next state is sqrt(2)
    assert stats["tracking_error_median"] == pytest.approx(np.sqrt(2), rel=0.01)
    assert stats["state_action_corr_dim0"] > 0.99


def test_label_stats_flags_missing_success_labels():
    info = {"total_tasks": 1, "splits": {"train": "0:2"}, "fps": 10}
    stats = _label_stats(make_frame(), info)
    assert stats["success_true"] == 0
    assert stats["success_labels"] == [False]
    assert stats["tasks"] == 1
    assert stats["splits"] == {"train": "0:2"}
