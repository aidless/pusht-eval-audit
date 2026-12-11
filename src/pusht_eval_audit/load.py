"""Load and validate public PushT evaluation logs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

# Human-readable labels for the checkpoints used in the audit.
MODEL_LABELS = {
    "lerobot/diffusion_pusht": "Diffusion (lerobot)",
    "lerobot/diffusion_pusht_keypoints": "Diffusion (keypoints)",
    "lerobot/vqbet_pusht": "VQ-BeT",
    "Amandee/diffusion_transformer_pusht": "Diffusion Transformer",
    "osanseviero/diffusion_pusht": "Diffusion (re-upload)",
}

REQUIRED_KEYS = {"episode_ix", "sum_reward", "max_reward", "success", "seed"}


def load_eval_logs(log_dir: str | Path) -> pd.DataFrame:
    """Load every ``*.json`` eval log in ``log_dir`` into one tidy frame.

    Each file is expected to contain either a list of per-episode records or a
    dict with a ``per_episode`` list (the format used by LeRobot checkpoints).
    """
    log_dir = Path(log_dir)
    paths = sorted(log_dir.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"No eval logs found in {log_dir}")

    rows: list[dict] = []
    for path in paths:
        raw = json.loads(path.read_text())
        per_episode = raw["per_episode"] if isinstance(raw, dict) else raw
        if not per_episode:
            raise ValueError(f"{path} contains no per-episode records")
        missing = REQUIRED_KEYS - set(per_episode[0])
        if missing:
            raise ValueError(f"{path} is missing keys: {sorted(missing)}")

        model = path.stem.replace("__", "/")
        for episode in per_episode:
            rows.append(
                {
                    "model": model,
                    "model_label": MODEL_LABELS.get(model, model),
                    "episode": int(episode["episode_ix"]),
                    "seed": int(episode["seed"]),
                    "sum_reward": float(episode["sum_reward"]),
                    "max_reward": float(episode["max_reward"]),
                    "success_reported": bool(episode["success"]),
                }
            )

    frame = pd.DataFrame(rows)
    _validate(frame)
    return frame


def _validate(frame: pd.DataFrame) -> None:
    if frame.duplicated(["model", "episode"]).any():
        raise ValueError("Duplicate (model, episode) rows found")
    if frame["max_reward"].isna().any() or frame["sum_reward"].isna().any():
        raise ValueError("NaN rewards found")
    if (frame["max_reward"] < 0).any() or (frame["max_reward"] > 1.0 + 1e-6).any():
        raise ValueError("max_reward outside [0, 1]")
    if (frame["sum_reward"] < 0).any():
        raise ValueError("Negative sum_reward found")
