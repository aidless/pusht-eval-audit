#!/usr/bin/env python
"""Download the public PushT dataset and the five eval logs used in the audit.

Everything is cached by ``huggingface_hub``. The dataset is about 185 MB; the
eval logs are a few hundred KB.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LOGS = DATA / "eval_logs"

MODELS = [
    "lerobot/diffusion_pusht",
    "lerobot/diffusion_pusht_keypoints",
    "lerobot/vqbet_pusht",
    "Amandee/diffusion_transformer_pusht",
    "osanseviero/diffusion_pusht",
]


def fetch_eval_logs() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    for model in MODELS:
        destination = LOGS / f"{model.replace('/', '__')}.json"
        if destination.exists():
            print(f"skip {destination.name}")
            continue
        cached = hf_hub_download(repo_id=model, filename="eval_info.json")
        shutil.copy(cached, destination)
        print(f"fetched {model} -> {destination.name}")


def fetch_dataset() -> None:
    target = DATA / "pusht"
    if (target / "meta" / "info.json").exists():
        print("skip dataset (already present)")
        return
    print("downloading lerobot/pusht (~185 MB) ...")
    snapshot_download(
        repo_id="lerobot/pusht",
        repo_type="dataset",
        local_dir=target,
        allow_patterns=["meta/*", "data/*", "videos/*"],
    )
    print(f"dataset at {target}")


if __name__ == "__main__":
    fetch_eval_logs()
    fetch_dataset()
