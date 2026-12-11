"""Regression tests for the headline numbers.

These tests are skipped when the public eval logs have not been downloaded.
Run ``python scripts/01_fetch_data.py`` first.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pusht_eval_audit.load import load_eval_logs
from pusht_eval_audit.threshold import infer_success_rule

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "data" / "eval_logs"

pytestmark = pytest.mark.skipif(
    not LOG_DIR.exists() or not list(LOG_DIR.glob("*.json")),
    reason="eval logs not downloaded; run scripts/01_fetch_data.py",
)


def test_log_shape_and_headline_numbers():
    frame = load_eval_logs(LOG_DIR)
    assert frame["model"].nunique() == 5
    assert frame.groupby("model").size().eq(500).all()

    diffusion = frame[frame["model"] == "lerobot/diffusion_pusht"]
    assert int(diffusion["success_reported"].sum()) == 327
    assert int((diffusion["max_reward"] >= 1.0).sum()) == 327
    # 0.90 coverage maps to reward 0.90/0.95 = 0.94737
    assert int((diffusion["max_reward"] >= 0.90 / 0.95).sum()) == 439

    rule = infer_success_rule(frame)
    assert rule["mismatches_vs_ge_1_0"].sum() == 0
    assert rule["success_min_reward"].min() == 1.0
