# Eval logs — provenance

Downloaded on **2026-12-11** with `scripts/01_fetch_data.py` from the public
Hugging Face checkpoints below. Each file is the checkpoint's
`eval_info.json`, not model weights. Every file contains 500 per-episode
records.

| File | Source | SHA-256 |
|---|---|---|
| `lerobot__diffusion_pusht.json` | [lerobot/diffusion_pusht](https://huggingface.co/lerobot/diffusion_pusht) | `94ec32a9c500e284dc7cdf13fc9b5a3f1a86fd25f898098f799ef254ee917613` |
| `lerobot__diffusion_pusht_keypoints.json` | [lerobot/diffusion_pusht_keypoints](https://huggingface.co/lerobot/diffusion_pusht_keypoints) | `e3724832c6878ddece7190f655051ddbb205458e994423df6d09e0fa1a0166f3` |
| `lerobot__vqbet_pusht.json` | [lerobot/vqbet_pusht](https://huggingface.co/lerobot/vqbet_pusht) | `987186a12a0307cf093a1121f3b9d69fd2016fd645305f90068a909c484a83fc` |
| `Amandee__diffusion_transformer_pusht.json` | [Amandee/diffusion_transformer_pusht](https://huggingface.co/Amandee/diffusion_transformer_pusht) | `fa51f305a8cfeed833d4dad2fb8c3630245d243fe3dffeca8d0bf2a7eabb5a66` |
| `osanseviero__diffusion_pusht.json` | [osanseviero/diffusion_pusht](https://huggingface.co/osanseviero/diffusion_pusht) | `eb7c5d55e9f89a5103d5cabea8193305085ebdafcef1c408f1f8ca4d990df625` |

Dataset reference (`lerobot/pusht`, downloaded for the data audit):

| File | SHA-256 |
|---|---|
| `meta/info.json` | `0b46becc21ad92b117da1e95daf44110bb21d0bde75638b4ad167c8ccd959d38` |
| `data/chunk-000/file-000.parquet` | `9abc0431f12d10c33b5b37b1bf1e6e557c8ae1c8c29fb86658969e48fcbbbf01` |

`success` in these logs is the environment's `coverage >= 0.95` rule,
represented as `max_reward >= 1.0` after the `coverage / 0.95` clipping in
`gym-pusht`. See `REPORT.md` §2.2 for the unit conversion.
