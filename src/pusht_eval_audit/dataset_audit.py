"""Audit the PushT demonstration dataset itself.

The goal is not to declare the dataset good or bad. It is to make the
properties that affect training and evaluation visible: episode lengths,
action smoothness, timestamp consistency, label coverage and video quality.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def _episode_lengths(frame: pd.DataFrame) -> dict:
    lengths = frame.groupby("episode_index").size()
    return {
        "n_episodes": int(lengths.size),
        "n_frames": int(lengths.sum()),
        "mean": float(lengths.mean()),
        "std": float(lengths.std()),
        "cv": float(lengths.std() / lengths.mean()),
        "min": int(lengths.min()),
        "p25": float(lengths.quantile(0.25)),
        "median": float(lengths.median()),
        "p75": float(lengths.quantile(0.75)),
        "max": int(lengths.max()),
        "outliers_z_gt_2_5": int(((lengths - lengths.mean()).abs() > 2.5 * lengths.std()).sum()),
    }


def _timestamp_stats(frame: pd.DataFrame) -> dict:
    gaps = []
    violations = 0
    for _, group in frame.groupby("episode_index"):
        ts = group["timestamp"].to_numpy()
        d = np.diff(ts)
        gaps.append(d)
        violations += int((d <= 0).sum())
    gaps = np.concatenate(gaps) if gaps else np.array([])
    return {
        "expected_dt": 1.0 / 10.0,
        "mean_dt": float(gaps.mean()),
        "median_dt": float(np.median(gaps)),
        "max_abs_deviation": float(np.abs(gaps - 0.1).max()),
        "non_monotonic_steps": int(violations),
    }


def _action_stats(frame: pd.DataFrame) -> dict:
    actions = np.stack(frame["action"].to_numpy())
    states = np.stack(frame["observation.state"].to_numpy())

    first_deltas = []
    second_deltas = []
    tracking_errors = []
    for _, group in frame.groupby("episode_index"):
        a = np.stack(group["action"].to_numpy())
        s = np.stack(group["observation.state"].to_numpy())
        first_deltas.append(np.abs(np.diff(a, axis=0)).mean())
        if len(a) >= 3:
            second_deltas.append(np.abs(np.diff(a, n=2, axis=0)).mean())
        if len(a) >= 2:
            tracking_errors.append(np.linalg.norm(a[:-1] - s[1:], axis=1))

    tracking = np.concatenate(tracking_errors) if tracking_errors else np.array([np.nan])
    return {
        "shape": list(actions.shape),
        "dim": int(actions.shape[1]),
        "min": actions.min(axis=0).tolist(),
        "max": actions.max(axis=0).tolist(),
        "mean": actions.mean(axis=0).tolist(),
        "std": actions.std(axis=0).tolist(),
        "zero_fraction": float((np.abs(actions) < 1e-6).mean()),
        "saturation_fraction_at_0_or_512": float(((actions <= 0.5) | (actions >= 511.5)).mean()),
        "mean_abs_first_delta": float(np.mean(first_deltas)),
        "p95_abs_first_delta": float(np.quantile(first_deltas, 0.95)),
        "mean_abs_second_delta": float(np.mean(second_deltas)) if second_deltas else None,
        "p95_abs_second_delta": float(np.quantile(second_deltas, 0.95)) if second_deltas else None,
        "tracking_error_median": float(np.nanmedian(tracking)),
        "tracking_error_p95": float(np.nanquantile(tracking, 0.95)),
        "state_action_corr_dim0": float(np.corrcoef(actions[:, 0], states[:, 0])[0, 1]),
        "state_action_corr_dim1": float(np.corrcoef(actions[:, 1], states[:, 1])[0, 1]),
    }


def _label_stats(frame: pd.DataFrame, info: dict) -> dict:
    done_per_episode = frame.groupby("episode_index")["next.done"].sum()
    duplicated_terminal_reward = 0
    for _, group in frame.groupby("episode_index"):
        group = group.sort_values("frame_index")
        if len(group) >= 2 and np.isclose(
            group.iloc[-1]["next.reward"], group.iloc[-2]["next.reward"]
        ):
            duplicated_terminal_reward += 1
    return {
        "tasks": int(info.get("total_tasks", frame["task_index"].nunique())),
        "task_indices": sorted(int(x) for x in frame["task_index"].unique()),
        "success_labels": sorted(bool(x) for x in frame["next.success"].unique()),
        "success_true": int(frame["next.success"].sum()),
        "done_true": int(frame["next.done"].sum()),
        "done_per_episode": {int(k): int(v) for k, v in done_per_episode.value_counts().items()},
        "episodes_with_multiple_done": int((done_per_episode > 1).sum()),
        "episodes_with_duplicated_terminal_reward": duplicated_terminal_reward,
        "splits": info.get("splits", {}),
        "fps": float(info.get("fps", 10.0)),
    }


def _video_stats(path: Path, sample_every: int = 20) -> dict:
    try:
        import cv2
    except ImportError:
        return {"available": False, "reason": "opencv not installed"}

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return {"available": False, "reason": "video could not be opened"}

    brightness = []
    blur = []
    diffs = []
    previous = None
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index % sample_every == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness.append(float(gray.mean()))
            blur.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
            if previous is not None:
                diffs.append(float(np.abs(gray.astype(np.float32) - previous).mean()))
            previous = gray.astype(np.float32)
        frame_index += 1
    capture.release()

    diffs_array = np.array(diffs)
    return {
        "available": True,
        "sampled_frames": len(brightness),
        "brightness_mean": float(np.mean(brightness)),
        "brightness_std": float(np.std(brightness)),
        "blur_laplacian_median": float(np.median(blur)),
        "blur_laplacian_p05": float(np.quantile(blur, 0.05)),
        "consecutive_mean_abs_diff_median": float(np.median(diffs_array)),
        "near_duplicate_fraction_diff_lt_1": float((diffs_array < 1.0).mean()),
        "static_fraction_diff_lt_0_1": float((diffs_array < 0.1).mean()),
    }


def audit_dataset(dataset_dir: str | Path) -> dict:
    """Run the full audit and return a JSON-serialisable dict."""
    dataset_dir = Path(dataset_dir)
    parquet_paths = sorted(dataset_dir.glob("data/**/*.parquet"))
    if not parquet_paths:
        raise FileNotFoundError(f"No parquet files under {dataset_dir}")

    frame = pd.concat([pd.read_parquet(p) for p in parquet_paths], ignore_index=True)
    info = json.loads((dataset_dir / "meta" / "info.json").read_text())
    video_paths = sorted(dataset_dir.glob("videos/**/*.mp4"))

    result = {
        "dataset": str(dataset_dir),
        "episodes": _episode_lengths(frame),
        "timestamps": _timestamp_stats(frame),
        "actions": _action_stats(frame),
        "labels": _label_stats(frame, info),
        "video": _video_stats(video_paths[0]) if video_paths else {"available": False},
    }
    return result


def audit_json_default(value):
    """JSON default for numpy scalars."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    raise TypeError(f"Object of type {type(value)} is not JSON serializable")
