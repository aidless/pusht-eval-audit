# Colab (free T4)

1. Open https://colab.research.google.com and sign in with a Google account.
2. File > Upload notebook > `pusht_eval_colab.ipynb`.
3. Runtime > Change runtime type > T4 GPU > Save.
4. Runtime > Run all. First cell installs LeRobot (several minutes).
5. Last cell downloads `pusht_eval_gpu.zip` containing per-model `eval_info.json` + `summary.csv`.

Models are 2023-2024 PushT checkpoints used for reproduction/comparison, not a 2026 baseline. Record versions in the experiment log.
