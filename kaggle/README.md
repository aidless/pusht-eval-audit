# Kaggle GPU re-rollout

The local machine has no GPU. This directory contains a private Kaggle notebook that re-runs the five PushT checkpoints on a Kaggle GPU, 20 episodes each, and writes per-episode `eval_info.json` files plus a `summary.csv`.

## Push and run

```bash
kaggle kernels push -p kaggle/full
kaggle kernels status liuzewen123/pusht-eval-gpu-v2
```

The notebook is private (`is_private: true`) and GPU-enabled. It handles both cases:

- Python >= 3.12: installs `lerobot[pusht,evaluation]` into the system Python.
- Python < 3.12: creates a 3.12 venv with `uv`, installs torch + LeRobot, and runs the eval there.

It sets `SDL_VIDEODRIVER=dummy` for headless pygame and writes everything under `/kaggle/working/out`.

## Download the results

```bash
kaggle kernels output liuzewen123/pusht-eval-gpu-v2 -p kaggle/output
unzip kaggle/output/pusht_eval_gpu.zip -d data/gpu_rerun
```

Then run the same analysis on the new logs. The current notebook writes `summary.csv`; the per-episode JSONs are in the zip.

## Notes

- These are 2023–2024 checkpoints used for reproduction/comparison, not a default 2026 baseline. Record the versions and release dates in the experiment log.
- Kaggle's GPU queue and the account's max concurrent GPU sessions can delay a run. The notebook is idempotent; re-push or re-run when a slot is free.
- 20 episodes is a smoke-scale re-run, not a replacement for the 500-episode public logs. Increase `N_EPISODES` only after the first run succeeds.
