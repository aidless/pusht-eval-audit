# REPORT — What counts as success?

**中文摘要**：本文审计了 5 个公开 PushT checkpoint 的 2,500 条评测记录。报告的 `success` 与环境自带的 `coverage >= 0.95` 规则完全一致（0/2,500 不一致）。把门槛只降 5 个 coverage 点（0.95→0.90），成功率上涨 13.6–28.6 个百分点；多数失败其实是“差一点成功”。按 success 排名和按累计奖励排名，冠军会换人，但累计奖励的差异并不显著。结论不是“某个模型更好”，而是“单一 success 数字不足以支撑排名”。

---

## 1. Question

Robot-learning papers usually report one number: success rate. That number depends on at least four choices:

1. the success threshold (what counts as success),
2. the episode set and seeds,
3. the aggregation rule (mean, median, pass@k, cumulative reward),
4. what is reported alongside it (confidence interval, near-miss rate, failure distribution).

This audit asks: **for a standard benchmark with public per-episode logs, how much does the reported conclusion change when those choices change?**

PushT is a good case study because it is small, widely used, and the environment defines success explicitly: `success_threshold = 0.95` in `gym_pusht/envs/pusht.py`.

## 2. Data

### 2.1 Checkpoints

Five public checkpoints with per-episode `eval_info.json`:

| Label | Hub ID | Policy family | Episodes | Seeds |
|---|---|---|---:|---|
| Diffusion (keypoints) | `lerobot/diffusion_pusht_keypoints` | Diffusion, keypoint observations | 500 | 100000–100499 |
| Diffusion (lerobot) | `lerobot/diffusion_pusht` | Diffusion, image observations | 500 | 1000–1499 |
| Diffusion (re-upload) | `osanseviero/diffusion_pusht` | Diffusion, image observations | 500 | 100000–100499 |
| VQ-BeT | `lerobot/vqbet_pusht` | VQ-BeT | 500 | 100000–100499 |
| Diffusion Transformer | `Amandee/diffusion_transformer_pusht` | Diffusion Transformer | 500 | 100000–100499 |

Four checkpoints share the seed set `100000–100499`, so paired tests are possible. `lerobot/diffusion_pusht` uses a different seed set and is compared only descriptively. The "re-upload" may not be the exact same weights as `lerobot/diffusion_pusht`; it is treated as a same-family replication, not a controlled duplicate.

### 2.2 What is in `eval_info.json`

Each record contains:

```json
{"episode_ix": 0, "sum_reward": 191.17, "max_reward": 0.9812, "success": false, "seed": 1000}
```

The units matter:

- `gym_pusht` computes `reward = clip(coverage / 0.95, 0, 1)`.
- `max_reward = 1.0` therefore means `coverage >= 0.95`, not "coverage = 1.0".
- For `max_reward < 1.0`, `coverage = max_reward * 0.95`.
- `success` is `max_reward >= 1.0`, i.e. the environment's `coverage >= 0.95` rule.
- `sum_reward` is the sum of per-step clipped reward; it rewards both coverage and speed, and it is not a pure success measure.

### 2.3 Dataset

`lerobot/pusht`: 206 episodes, 25,650 frames, 10 fps, one task, one camera. The audit is in `results/dataset_audit.json`; the key properties are discussed in §4.6.

## 3. Method

- **Wilson score interval** for each binomial success rate (95%).
- **Paired percentile bootstrap** (10,000 resamples) for checkpoints sharing seeds. A difference is called significant when the 95% interval excludes zero.
- **Coverage thresholds**: 0.80, 0.85, 0.90, 0.95. The reward threshold is `min(coverage / 0.95, 1.0)`.
- **Rank comparison**: success at coverage ≥0.95 vs mean cumulative reward per episode.
- **Near-miss**: episodes with coverage in [0.90, 0.95).
- **Tests**: 14 pytest tests, including regression tests for the headline numbers (327/500 and 439/500 for `lerobot/diffusion_pusht`).

All code is in `src/pusht_eval_audit/`; the analysis is reproducible with `make reproduce`.

## 4. Findings

### 4.1 The reported flag is the environment rule

Across 2,500 episodes, `success_reported == (max_reward >= 1.0)` has **0 mismatches**. The lowest `max_reward` among reported successes is 1.0 for every checkpoint; the highest among failures is 0.9997 (Diffusion), 0.9996 (keypoints), 0.9992 (VQ-BeT), and 0.99998 (re-upload, transformer).

(`gym_pusht` uses `coverage > 0.95` for `is_success`, while `max_reward >= 1.0` is `coverage >= 0.95` because of clipping. No episode in these logs lands exactly on the boundary, so the two agree in practice.)

This is not a labeling bug. It is the environment's success rule, expressed in clipped reward units. The audit question is what the binary flag hides.

### 4.2 A five-point looser bar changes the number by 13.6–28.6 points

| Checkpoint | Success @0.95 | Success @0.90 | Δ |
|---|---:|---:|---:|
| Diffusion (keypoints) | 71.0% | 94.2% | +23.2 pp |
| Diffusion (lerobot) | 65.4% | 87.8% | +22.4 pp |
| Diffusion (re-upload) | 63.8% | 88.0% | +24.2 pp |
| VQ-BeT | 57.0% | 70.6% | +13.6 pp |
| Diffusion Transformer | 32.0% | 60.6% | +28.6 pp |

The ordering is similar at both thresholds, but the absolute numbers are not. A paper that reports "32% success" and a paper that reports "61% success" can be describing the same policy with a different bar.

### 4.3 Most failures are near-misses

| Checkpoint | Failures | Failures in [0.90, 0.95) | Share |
|---|---:|---:|---:|
| Diffusion (keypoints) | 145 | 116 | 80.0% |
| Diffusion (lerobot) | 173 | 112 | 64.7% |
| Diffusion (re-upload) | 181 | 121 | 66.9% |
| VQ-BeT | 215 | 68 | 31.6% |
| Diffusion Transformer | 340 | 143 | 42.1% |

This is the most useful number in the audit. For the keypoints checkpoint, four out of five failures are within five coverage points of success. For VQ-BeT, two out of three failures are below 0.80 coverage — a qualitatively different failure profile. A single success rate collapses both into "43% failure".

### 4.4 Ranking flips, but only one metric is decisive

| Checkpoint | Rank by success @0.95 | Rank by mean cumulative reward |
|---|---:|---:|
| Diffusion (keypoints) | **1** | 3 |
| Diffusion (lerobot) | 2 | 2 |
| Diffusion (re-upload) | 3 | **1** |
| VQ-BeT | 4 | 5 |
| Diffusion Transformer | 5 | 4 |

The point-estimate winner changes. The paired tests clarify how much of this is real:

| Comparison | Metric | Difference | 95% CI | Significant |
|---|---|---:|---|---|
| keypoints − re-upload | success @0.95 | +0.072 | [+0.014, +0.130] | yes |
| keypoints − re-upload | mean cumulative reward | −6.36 | [−13.43, +0.68] | no |
| keypoints − re-upload | mean max reward | +0.010 | [−0.0065, +0.026] | no |
| keypoints − VQ-BeT | success @0.95 | +0.140 | [+0.084, +0.198] | yes |
| keypoints − VQ-BeT | mean cumulative reward | +14.44 | [+7.41, +21.62] | yes |
| transformer − VQ-BeT | success @0.95 | −0.250 | [−0.308, −0.192] | yes |
| transformer − VQ-BeT | mean cumulative reward | +10.25 | [+3.34, +17.17] | yes |
| transformer − VQ-BeT | mean max reward | −0.018 | [−0.053, +0.017] | no |

The keypoints vs re-upload "rank flip" is not a clean win for either side: keypoints is significantly better on the success rate, but the cumulative-reward difference is not significant. The transformer vs VQ-BeT comparison is the opposite kind of flip: transformer is worse on success but better on cumulative reward, and its mean max reward is not significantly different. **The metric choice determines the headline, and neither metric alone tells the whole story.**

### 4.5 A threshold can amplify a non-significant mean difference

Keypoints vs re-upload:

- mean `max_reward`: +0.010, 95% CI [−0.0065, +0.026] — not significant.
- success @ coverage 0.95: +7.2 pp, 95% CI [+1.4, +13.0] — significant.

A 1-point difference in mean reward becomes a 7-point difference in the binary success rate because the threshold sits in a dense part of the distribution. This is not a paradox; it is what thresholding does. The practical lesson is: **do not report only the thresholded number.** Show the ECDF or the near-miss rate as well.

### 4.6 Dataset audit

`lerobot/pusht` is a clean toy dataset, but it has limits that matter for evaluation:

| Property | Value | Implication |
|---|---|---|
| Episodes / frames | 206 / 25,650 | Small; seed noise matters |
| Episode length | 124.5 ± 35.7 frames (4.9–24.6 s) | 2 outliers (|z| > 2.5, 1.0%) |
| Tasks | 1 | No language generalization |
| Success labels | all `False` | Evaluation must use environment reward |
| Splits | train only | No held-out episodes |
| `next.done` | 2 frames per episode (206/206) | Decide how to count terminal transitions |
| Terminal reward | duplicated on the last two frames (206/206) | Affects returns if both are counted |
| Video | 4.8% near-duplicate sampled frames; median Laplacian 851 | Sharp and bright; no obvious video defect |
| Actions | 2-D, range [12, 25]–[511, 511], no saturation | No action clipping |
| Tracking error | median 11.6 px | Action is a target, state is current position; expected lag |

The two `done` frames per episode are a dataset convention, not necessarily a bug, but they are a trap for anyone who computes returns or bootstrapping masks without checking. The absence of success labels means the dataset itself cannot be used to train or validate a success classifier; the evaluation signal is external.

## 5. What I would report instead

For a PushT-style result, report at least:

1. **The success definition** in coverage units, not only reward units.
2. **The full distribution**: ECDF or a histogram of final coverage.
3. **The near-miss rate**: share of episodes in [0.90, 0.95).
4. **A confidence interval** (Wilson or bootstrap), not a bare percentage.
5. **The seed set** and whether comparisons are paired.
6. **Cumulative reward and success rate together**, with a statement of which one is the headline.
7. **Per-episode logs**, not only the aggregate mean.

A compact "eval card" could look like:

```json
{
  "benchmark": "PushT",
  "success_definition": "coverage >= 0.95",
  "episodes": 500,
  "seeds": [1000, 1499],
  "success": 0.654,
  "success_ci95": [0.611, 0.694],
  "near_miss_090_095": 0.224,
  "mean_cumulative_reward": 104.8,
  "mean_max_reward": 0.955
}
```

## 6. Limitations

- **Reanalysis, not re-rollout.** The numbers come from public `eval_info.json`; I did not rerun the policies. The eval protocol may differ across checkpoints.
- **Five checkpoints, one benchmark.** This is a case study, not a leaderboard.
- **The "re-upload" is not a controlled duplicate.** It may use different weights or a different code version.
- **Seed sets differ.** Four checkpoints share 100000–100499; `lerobot/diffusion_pusht` uses 1000–1499. Paired tests exclude the latter.
- **`sum_reward` is not a pure efficiency metric.** It is a sum of clipped coverage reward; longer episodes can accumulate more reward even after success.
- **The 0.95 threshold is the environment's choice.** Other papers may use different success definitions; the audit's method transfers, but the numbers do not.
- **No GPU / real robot.** This piece is about measurement, not policy training or deployment.

## 7. Reproduction

```bash
make setup
make reproduce
```

Outputs:

- `results/model_metrics.csv` — per-checkpoint success, CIs, cumulative reward.
- `results/threshold_curve.csv` — success at coverage 0.80/0.85/0.90/0.95.
- `results/near_miss.csv` — failure composition by coverage band.
- `results/paired_diffs.csv` — paired bootstrap for shared seeds.
- `results/rank_flip.csv` — rank comparison.
- `results/dataset_audit.json` — dataset data card.
- `results/figures/*.png` — four figures.

The headline regression test asserts `lerobot/diffusion_pusht`: 327/500 reported successes and 439/500 at coverage ≥0.90. If the public logs change, the test fails.

## Appendix A — Success rate by coverage threshold

| Checkpoint | ≥0.80 | ≥0.85 | ≥0.90 | ≥0.95 |
|---|---:|---:|---:|---:|
| Diffusion (keypoints) | 97.0% | 97.0% | 94.2% | 71.0% |
| Diffusion (re-upload) | 93.2% | 91.8% | 88.0% | 63.8% |
| Diffusion (lerobot) | 89.8% | 89.4% | 87.8% | 65.4% |
| VQ-BeT | 71.8% | 71.8% | 70.6% | 57.0% |
| Diffusion Transformer | 70.8% | 68.0% | 60.6% | 32.0% |

## Appendix B — Paired differences (shared seeds only)

| Comparison | Metric | Diff | 95% CI | Significant |
|---|---|---:|---|---|
| transformer − keypoints | success @0.95 | −0.390 | [−0.446, −0.336] | yes |
| transformer − keypoints | cumulative reward | −4.19 | [−11.30, +2.99] | no |
| transformer − keypoints | max reward | −0.170 | [−0.199, −0.142] | yes |
| transformer − VQ-BeT | success @0.95 | −0.250 | [−0.308, −0.192] | yes |
| transformer − VQ-BeT | cumulative reward | +10.25 | [+3.34, +17.17] | yes |
| transformer − VQ-BeT | max reward | −0.018 | [−0.053, +0.017] | no |
| keypoints − VQ-BeT | success @0.95 | +0.140 | [+0.084, +0.198] | yes |
| keypoints − VQ-BeT | cumulative reward | +14.44 | [+7.41, +21.62] | yes |
| keypoints − VQ-BeT | max reward | +0.152 | [+0.124, +0.180] | yes |
| keypoints − re-upload | success @0.95 | +0.072 | [+0.014, +0.130] | yes |
| keypoints − re-upload | cumulative reward | −6.36 | [−13.43, +0.68] | no |
| keypoints − re-upload | max reward | +0.010 | [−0.0065, +0.026] | no |
| VQ-BeT − re-upload | success @0.95 | −0.068 | [−0.126, −0.010] | yes |
| VQ-BeT − re-upload | cumulative reward | −20.80 | [−27.75, −13.84] | yes |
| VQ-BeT − re-upload | max reward | −0.142 | [−0.171, −0.113] | yes |
