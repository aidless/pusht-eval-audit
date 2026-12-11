#!/usr/bin/env python
"""Build a self-contained HTML report from the committed result files."""

from __future__ import annotations

import base64
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)


def image_data(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def main() -> None:
    metrics = pd.read_csv(RESULTS / "model_metrics.csv")
    near = pd.read_csv(RESULTS / "near_miss.csv")
    rank = pd.read_csv(RESULTS / "rank_flip.csv")

    metrics = metrics.sort_values("success_095", ascending=False)
    near = near.set_index("model")
    rank = rank.set_index("model")

    result_rows = []
    for _, row in metrics.iterrows():
        near_row = near.loc[row["model"]]
        failures = int(row["n"] - near_row["at_least_0.95"])
        near_failures = int(near_row["[0.90,0.95)"])
        near_share = near_failures / failures if failures else 0.0
        result_rows.append(
            f"""
            <tr>
              <td><strong>{row["model_label"]}</strong></td>
              <td class="num">{pct(row["success_095"])}</td>
              <td class="num">{pct(row["success_090"])}</td>
              <td class="num accent">+{row["gap_pp"]:.1f} pp</td>
              <td class="num">{row["mean_sum_reward"]:.1f}</td>
              <td class="num">{pct(near_share)}</td>
            </tr>
            """
        )

    rank_rows = []
    for _, row in rank.iterrows():
        rank_rows.append(
            f"""
            <tr>
              <td>{row["model_label"]}</td>
              <td class="num">{int(row["rank_success_095"])}</td>
              <td class="num">{int(row["rank_sum"])}</td>
            </tr>
            """
        )

    figures = {
        "threshold_curve.png": "Success rate vs. required coverage",
        "near_miss.png": "Where the failures are",
        "rank_flip.png": "The ranking changes with the metric",
        "max_reward_ecdf.png": "The threshold sits in a dense region",
    }
    figure_html = []
    for filename, caption in figures.items():
        data = image_data(RESULTS / "figures" / filename)
        figure_html.append(
            f"""
            <figure>
              <img src="data:image/png;base64,{data}" alt="{caption}">
              <figcaption>{caption}</figcaption>
            </figure>
            """
        )

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>What counts as success? A PushT evaluation audit</title>
<style>
  :root {{
    --paper: #f7f5f1;
    --ink: #1d1d1b;
    --muted: #6b6a64;
    --line: #dcd7cd;
    --accent: #b5523b;
    --green: #2f6b5b;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: ui-sans-serif, -apple-system, "Segoe UI", "Noto Sans SC", sans-serif;
    line-height: 1.6;
  }}
  main {{ max-width: 980px; margin: 0 auto; padding: 56px 28px 80px; }}
  .kicker {{
    font-size: 12px; letter-spacing: .16em; text-transform: uppercase;
    color: var(--accent); font-weight: 700;
  }}
  h1 {{ font-size: clamp(36px, 5vw, 58px); line-height: 1.05; margin: 12px 0 18px; letter-spacing: -.02em; }}
  h2 {{ font-size: 24px; margin: 46px 0 14px; letter-spacing: -.01em; }}
  h3 {{ font-size: 18px; margin: 28px 0 8px; }}
  p {{ margin: 10px 0; }}
  .lede {{ font-size: 19px; color: #34332f; max-width: 780px; }}
  .muted {{ color: var(--muted); }}
  .cards {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 28px 0 8px; }}
  .card {{ background: #fffdf9; border: 1px solid var(--line); border-radius: 10px; padding: 16px; }}
  .card .big {{ font-size: 28px; font-weight: 750; letter-spacing: -.02em; }}
  .card .small {{ font-size: 12px; color: var(--muted); margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 16px 0 8px; font-size: 14px; }}
  th, td {{ text-align: left; padding: 9px 8px; border-bottom: 1px solid var(--line); }}
  th {{ font-size: 12px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  td.accent {{ color: var(--accent); font-weight: 700; }}
  figure {{ margin: 22px 0; }}
  figure img {{ width: 100%; border: 1px solid var(--line); border-radius: 8px; background: #fff; }}
  figcaption {{ font-size: 12px; color: var(--muted); margin-top: 6px; }}
  .note {{ background: #fffdf9; border-left: 3px solid var(--green); padding: 12px 16px; margin: 18px 0; }}
  .warn {{ background: #fff8f4; border-left: 3px solid var(--accent); padding: 12px 16px; margin: 18px 0; }}
  code {{ background: #efeae0; padding: 1px 5px; border-radius: 4px; font-size: 0.92em; }}
  pre {{ background: #1d1d1b; color: #f4f0e8; padding: 14px 16px; border-radius: 8px; overflow-x: auto; font-size: 13px; }}
  ul {{ padding-left: 20px; }}
  li {{ margin: 5px 0; }}
  footer {{ margin-top: 56px; padding-top: 18px; border-top: 1px solid var(--line); font-size: 13px; color: var(--muted); }}
  @media (max-width: 760px) {{
    .cards {{ grid-template-columns: repeat(2, 1fr); }}
    main {{ padding: 36px 18px 60px; }}
  }}
</style>
</head>
<body>
<main>
  <div class="kicker">Embodied AI · Evaluation audit</div>
  <h1>What counts as success?</h1>
  <p class="lede">Five public PushT checkpoints. 2,500 episodes. The reported success flag is the environment's
  <code>coverage ≥ 0.95</code> rule — exactly. But a five-point change in the bar moves the number by
  <strong>13.6–28.6 percentage points</strong>, and the “best” checkpoint changes when you rank by success
  instead of cumulative reward.</p>

  <div class="cards">
    <div class="card"><div class="big">2,500</div><div class="small">episodes re-analysed</div></div>
    <div class="card"><div class="big">0 / 2,500</div><div class="small">flag vs. env-rule mismatches</div></div>
    <div class="card"><div class="big">+13.6–28.6 pp</div><div class="small">from a 5-point looser bar</div></div>
    <div class="card"><div class="big">5</div><div class="small">public checkpoints</div></div>
  </div>

  <h2>The one-paragraph version</h2>
  <p><code>gym_pusht</code> defines <code>reward = clip(coverage / 0.95, 0, 1)</code>. So <code>max_reward = 1.0</code>
  means coverage ≥ 0.95, and the eval log's <code>success</code> is that rule. That part is consistent.
  The problem is what a single binary number hides: most failures are near-misses, the failure profile differs
  sharply between policies, and a threshold sitting in a dense part of the distribution can turn a
  non-significant mean difference into a significant success difference.</p>

  <h2>Results</h2>
  <table>
    <thead>
      <tr>
        <th>Checkpoint</th>
        <th class="num">Success @0.95</th>
        <th class="num">Success @0.90</th>
        <th class="num">Δ</th>
        <th class="num">Mean cumulative reward</th>
        <th class="num">Near-miss share of failures</th>
      </tr>
    </thead>
    <tbody>
      {"".join(result_rows)}
    </tbody>
  </table>
  <p class="muted">Near-miss = failures with coverage in [0.90, 0.95). The 0.95 rule is the environment's success
  condition; 0.90 is a deliberately looser robustness check, not a replacement.</p>

  {figure_html[0]}

  <div class="note">
    <strong>Most failures are near-misses.</strong> For the keypoints checkpoint, 116 of 145 failures (80%) are
    within five coverage points of success. For VQ-BeT, 141 of 215 failures (66%) are below 0.80 coverage.
    The same “29% failure” can describe two very different robots.
  </div>

  {figure_html[1]}

  <h2>The ranking flip</h2>
  <table>
    <thead><tr><th>Checkpoint</th><th class="num">Rank by success</th><th class="num">Rank by cumulative reward</th></tr></thead>
    <tbody>{"".join(rank_rows)}</tbody>
  </table>
  <p>The point-estimate winner changes. The paired tests say: keypoints is significantly better than the
  re-upload on success (<strong>+7.2 pp, 95% CI [1.4, 13.0]</strong>), but the cumulative-reward difference is
  <strong>not</strong> significant (<strong>−6.4, 95% CI [−13.4, 0.7]</strong>). The honest conclusion is not
  “the re-upload is better”; it is “the ranking is metric-dependent, and only one metric has a clear winner.”</p>

  {figure_html[2]}

  <h2>Why a threshold amplifies a small difference</h2>
  <p>Keypoints vs. re-upload: mean <code>max_reward</code> is <strong>+0.010</strong> (95% CI includes zero),
  but success at coverage 0.95 is <strong>+7.2 pp</strong> (95% CI excludes zero). A one-point mean shift becomes
  a seven-point binary difference because the threshold sits in a dense part of the distribution.</p>

  {figure_html[3]}

  <h2>What I would report instead</h2>
  <ul>
    <li>The success definition in <strong>coverage units</strong>, not only reward units.</li>
    <li>The <strong>ECDF</strong> or histogram of final coverage, not only the pass rate.</li>
    <li>The <strong>near-miss rate</strong> (coverage in [0.90, 0.95)).</li>
    <li>A <strong>confidence interval</strong> (Wilson or bootstrap).</li>
    <li>The <strong>seed set</strong> and whether comparisons are paired.</li>
    <li>Success and <strong>cumulative reward</strong> together, with an explicit headline metric.</li>
    <li><strong>Per-episode logs</strong>, not only the aggregate mean.</li>
  </ul>

  <h2>What this is not</h2>
  <div class="warn">
    <p>This is a re-analysis of public <code>eval_info.json</code> files, not a re-rollout. It does not train a
    policy, does not use a robot, and does not claim a new SOTA. It is a case study in how much of a reported
    robot-learning result can be the scoring rule rather than the policy.</p>
  </div>

  <h2>Reproduce</h2>
  <pre><code>make setup
make reproduce</code></pre>
  <p class="muted">14 tests, including regression tests for the headline numbers. Dataset:
  <a href="https://huggingface.co/datasets/lerobot/pusht">lerobot/pusht</a> (206 episodes, 25,650 frames).
  Environment: <a href="https://github.com/huggingface/gym-pusht">gym-pusht</a>,
  <code>success_threshold = 0.95</code>.</p>

  <footer>
    Built as a portfolio piece on evaluation reliability in embodied AI. All numbers come from the committed
    per-episode logs in <code>data/eval_logs/</code>; the analysis is reproducible with <code>make reproduce</code>.
  </footer>
</main>
</body>
</html>
"""
    out = DOCS / "index.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
