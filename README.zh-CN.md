# 什么才算成功？

## PushT 策略评测的可复现审计

**一句话**：五个公开 PushT checkpoint、每个 500 条 episode。报告的 `success` 与环境自带的 `coverage >= 0.95` 规则完全一致（2,500 条里 0 条不一致）。但把门槛只降 5 个 coverage 点（0.95 → 0.90），成功率就上涨 **13.6–28.6 个百分点**；按 success 排名和按累计奖励排名，冠军不是同一个。

[English README](README.md) · [完整报告](REPORT.md) · [HTML 版本](docs/index.html) · **在线页面：** [aidless.github.io/pusht-eval-audit](https://aidless.github.io/pusht-eval-audit/) · [中文长文](docs/blog/2026-12-12-pusht-eval-audit.md)

作者：[@aidless](https://github.com/aidless)

---

## 三个发现

### 1. 报告的 flag 不是 bug，而是环境规则

`gym_pusht` 里 `reward = clip(coverage / 0.95, 0, 1)`，所以 `max_reward = 1.0` 表示 coverage ≥ 0.95，而不是“完美覆盖”。2,500 条 episode 里，`success` 与 `max_reward >= 1.0` 完全一致。审计的问题不是“标错了”，而是“一个二值数字藏掉了什么”。

### 2. 大多数失败其实是“差一点成功”

| Checkpoint | 失败数 | 其中 coverage 在 [0.90, 0.95) | 占失败比例 |
|---|---:|---:|---:|
| Diffusion (keypoints) | 145 | 116 | **80.0%** |
| Diffusion (lerobot) | 173 | 112 | **64.7%** |
| Diffusion (re-upload) | 181 | 121 | **66.9%** |
| VQ-BeT | 215 | 68 | 31.6% |
| Diffusion Transformer | 340 | 143 | 42.1% |

keypoints 的失败里，80% 离成功只差 5 个 coverage 点；VQ-BeT 的失败里，66% 低于 0.80 coverage。同一个“29% 失败率”，描述的可能是两种完全不同的能力。

### 3. 排名会翻转，但只有一个指标是决定性的

| Checkpoint | 按 success 排名 | 按累计奖励排名 |
|---|---:|---:|
| Diffusion (keypoints) | **1** | 3 |
| Diffusion (lerobot) | 2 | 2 |
| Diffusion (re-upload) | 3 | **1** |
| VQ-BeT | 4 | 5 |
| Diffusion Transformer | 5 | 4 |

point estimate 的冠军会换人。但配对检验显示：keypoints 比 re-upload 的 success 显著更高（**+7.2 pp，95% CI [1.4, 13.0]**），累计奖励差异却不显著（**−6.4，95% CI [−13.4, 0.7]**）。所以诚实的结论不是“re-upload 更好”，而是“排名依赖指标，且只有一个指标有明确赢家”。

---

## 主结果

| Checkpoint | 报告 success (≥0.95) | success @0.90 | 5 点门槛变化 | 平均累计奖励 | 近失占失败比例 |
|---|---:|---:|---:|---:|---:|
| Diffusion (keypoints) | 71.0% | 94.2% | **+23.2 pp** | 101.7 | 80.0% |
| Diffusion (lerobot) | 65.4% | 87.8% | **+22.4 pp** | 104.8 | 64.7% |
| Diffusion (re-upload) | 63.8% | 88.0% | **+24.2 pp** | 108.0 | 66.9% |
| VQ-BeT | 57.0% | 70.6% | **+13.6 pp** | 87.2 | 31.6% |
| Diffusion Transformer | 32.0% | 60.6% | **+28.6 pp** | 97.5 | 42.1% |

> near-miss = 失败中 coverage 落在 [0.90, 0.95) 的比例；0.90 是放宽后的稳健性检查，不是替代环境规则。

## 一个阈值如何放大差异

keypoints vs re-upload：

- 平均 `max_reward`：**+0.010**，95% CI [−0.0065, 0.026] → 不显著
- success @ coverage 0.95：**+7.2 pp**，95% CI [1.4, 13.0] → 显著

一个 1 个点的均值差异，在阈值附近变成了 7 个点的二值差异。这不是悖论，是阈值化本身的性质。实际教训是：**不要只报阈值后的数字，要同时报分布或近失率。**

## 数据审计

`lerobot/pusht`：206 条 episode、25,650 帧、10 fps、1 个任务、1 个相机。

| 属性 | 值 | 含义 |
|---|---|---|
| episode 长度 | 124.5 ± 35.7 帧（4.9–24.6 秒） | 2 个长度离群点（1.0%） |
| 任务数 | 1 | 不能测语言泛化 |
| success 标签 | 全为 `False` | 评测只能依赖环境 reward |
| split | 只有 train | 没有留出集 |
| `next.done` | 每条 episode 2 帧（206/206） | 计算 return / terminal mask 时要小心 |
| 视频 | 4.8% 采样帧近重复；Laplacian 中位数 851 | 画面清晰，无明显缺陷 |
| 动作 | 2 维，范围 [12, 25]–[511, 511]，无饱和 | 没有动作裁剪 |

完整 JSON 在 `results/dataset_audit.json`。

## 复现

需要 Python 3.12 和 [`uv`](https://github.com/astral-sh/uv)。

```bash
make setup
make reproduce
```

`make reproduce` 会下载 5 份公开 eval log 和 `lerobot/pusht`（约 185 MB），重算所有 CSV/JSON/图，生成 `docs/index.html`，并跑 14 个测试。

## 这个作品证明什么

- 能读懂机器人学习的评测栈（LeRobot、gym-pusht），不只是读论文。
- 能从公开 per-episode 日志复算数字，并审计评分规则。
- 会用 Wilson CI、paired bootstrap、threshold curve，把“策略差异”和“评测选择”分开。
- 能交付可复现的分析：测试、Makefile、HTML 报告、数据卡。

## 这个作品不证明什么

- 没有训练或改进策略；没有用 GPU 训练。
- 是对公开日志的重分析，不是重跑策略；不同 checkpoint 的评测协议可能不同。
- 只覆盖 PushT 一个 benchmark、五个 checkpoint；是案例研究，不是榜单。
- `osanseviero/diffusion_pusht` 不一定是 `lerobot/diffusion_pusht` 的同一份权重，只能当作同族复现，不是受控重复。
- `lerobot/diffusion_pusht` 用 seed 1000–1499，其余四个用 100000–100499；配对检验只使用共享 seed 的四个。

## 下一步

1. 在 GPU 上用 `lerobot-eval` 重跑五个 checkpoint，每个 100+ seeds，记录逐 episode coverage。
2. 把同一套审计扩展到 LIBERO 和 RoboDojo。
3. 把 `eval_info.json` 变成一个小型 “eval card” schema：seed 集、阈值、CI、近失率、累计奖励。
4. 接真机：SO-101 + 50–100 条演示 + ACT，做第二个作品。

## 数据与 checkpoint

- 数据集：[`lerobot/pusht`](https://huggingface.co/datasets/lerobot/pusht)。
- 评测日志：[`lerobot/diffusion_pusht`](https://huggingface.co/lerobot/diffusion_pusht)、[`lerobot/diffusion_pusht_keypoints`](https://huggingface.co/lerobot/diffusion_pusht_keypoints)、[`lerobot/vqbet_pusht`](https://huggingface.co/lerobot/vqbet_pusht)、[`Amandee/diffusion_transformer_pusht`](https://huggingface.co/Amandee/diffusion_transformer_pusht)、[`osanseviero/diffusion_pusht`](https://huggingface.co/osanseviero/diffusion_pusht)。
- 环境：[`gym-pusht`](https://github.com/huggingface/gym-pusht)，`success_threshold = 0.95`。
