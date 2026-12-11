# Cloud runbook: re-rollout the five checkpoints

The local machine used for the audit has no GPU. This runbook is for re-running the policies on a GPU host (AutoDL, RunPod, or a lab server) so the analysis can use 100+ fresh seeds per checkpoint instead of the public logs.

> **Version note.** These PushT checkpoints are 2023–2024 models. They are used here as a reproduction/comparison case, not as a default baseline for new experiments. Record each model's version and release date in the experiment log; for new comparisons, use current (2026) checkpoints such as π0.7, GR00T 2, or Qwen-VLA, and state why the older checkpoint is included.

## 0. What you need

- A GPU with at least 16 GB of memory (RTX 4080/4090 is enough for PushT).
- Python 3.12 and `uv`.
- About 5 GB of disk for the environment and model weights.

Do **not** run a long training job on the laptop. A smoke test is fine; a full re-rollout belongs on the GPU host.

## 1. Set up

```bash
git clone <this repo>
cd pusht-eval-audit
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
uv pip install --python .venv/bin/python "lerobot[pusht,evaluation]"
```

If the host uses a CUDA-enabled PyTorch, install the matching wheel first; otherwise the CPU wheel is enough for PushT but slower.

## 2. Smoke test one episode

```bash
.venv/bin/lerobot-eval \
  --env.type=pusht \
  --policy.path=lerobot/diffusion_pusht \
  --eval.n_episodes=1 \
  --eval.batch_size=1 \
  --output_dir=outputs/smoke
```

Check:

- the command exits 0;
- `outputs/smoke/eval_info.json` exists;
- the record has `sum_reward`, `max_reward`, `success`, `seed`.

If the policy loads on CPU instead of GPU, check the `device` field in the checkpoint's `config.json` and the policy config.

## 3. Run one checkpoint at 100 episodes

```bash
.venv/bin/lerobot-eval \
  --env.type=pusht \
  --policy.path=lerobot/diffusion_pusht \
  --eval.n_episodes=100 \
  --eval.batch_size=1 \
  --output_dir=outputs/diffusion_100
```

Measure the wall-clock time before launching all five. PushT episodes are short, but the diffusion policy's inference cost dominates.

## 4. Run all five

```bash
for model in \
  lerobot/diffusion_pusht \
  lerobot/diffusion_pusht_keypoints \
  lerobot/vqbet_pusht \
  Amandee/diffusion_transformer_pusht \
  osanseviero/diffusion_pusht
do
  slug=$(echo "$model" | tr '/' '_')
  .venv/bin/lerobot-eval \
    --env.type=pusht \
    --policy.path="$model" \
    --eval.n_episodes=100 \
    --eval.batch_size=1 \
    --output_dir="outputs/${slug}_100"
done
```

## 5. Copy the logs back and re-analyze

Copy each `eval_info.json` into `data/eval_logs/` with the same naming convention:

```bash
cp outputs/diffusion_100/eval_info.json data/eval_logs/lerobot__diffusion_pusht.json
```

Then run:

```bash
make analyze
make test
```

The analysis code does not care whether the logs came from the public checkpoints or from your own re-rollout; it only needs the five fields.

## 6. Cautions

- `--eval.max_episode_steps` is useful for a smoke test, but success rates from capped episodes are **not meaningful**. Do not report them.
- The public logs may come from different LeRobot versions than the one you install. Record the version in your notes.
- Keep the seed range fixed across checkpoints; paired tests need shared seeds.
- If you change the success threshold, state it in coverage units and regenerate the threshold curve.

## 7. Cost estimate

A single PushT episode is short; the bottleneck is policy inference. Measure the smoke test and multiply. A 100-episode run on a 4090 should be minutes, not hours; if it is much slower, check that the policy is on the GPU.
