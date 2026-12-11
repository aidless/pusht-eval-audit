#!/usr/bin/env python
"""Audit the PushT demonstration dataset and write a JSON data card."""

from __future__ import annotations

import json
from pathlib import Path

from pusht_eval_audit.dataset_audit import audit_dataset, audit_json_default

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def main() -> None:
    result = audit_dataset(ROOT / "data" / "pusht")
    out = RESULTS / "dataset_audit.json"
    out.write_text(json.dumps(result, indent=2, default=audit_json_default), encoding="utf-8")

    ep = result["episodes"]
    act = result["actions"]
    labels = result["labels"]
    video = result["video"]
    print("== Episodes ==")
    print(
        f"{ep['n_episodes']} episodes, {ep['n_frames']} frames, "
        f"length mean={ep['mean']:.1f} sd={ep['std']:.1f} cv={ep['cv']:.3f} "
        f"min={ep['min']} median={ep['median']:.0f} max={ep['max']}"
    )
    print(
        f"length outliers (|z|>2.5): {ep['outliers_z_gt_2_5']} "
        f"({ep['outliers_z_gt_2_5'] / ep['n_episodes']:.1%})"
    )
    print("\n== Actions ==")
    print(
        f"dim={act['dim']} range={act['min']}..{act['max']} "
        f"zero_fraction={act['zero_fraction']:.4f} "
        f"saturation={act['saturation_fraction_at_0_or_512']:.4f}"
    )
    print(
        f"mean |Δa|={act['mean_abs_first_delta']:.3f} "
        f"mean |Δ²a|={act['mean_abs_second_delta']:.3f} "
        f"tracking error median={act['tracking_error_median']:.3f}"
    )
    print("\n== Labels ==")
    print(
        f"tasks={labels['tasks']} success_labels={labels['success_labels']} "
        f"done_true={labels['done_true']} splits={labels['splits']}"
    )
    print(
        f"done per episode={labels['done_per_episode']} "
        f"episodes_with_multiple_done={labels['episodes_with_multiple_done']} "
        f"duplicated terminal reward={labels['episodes_with_duplicated_terminal_reward']}"
    )
    print("\n== Video ==")
    print(json.dumps(video, indent=2, default=audit_json_default))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
