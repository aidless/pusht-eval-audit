# 同一个机器人策略，为什么能报出 32% 和 61% 两个成功率？

如果你只看论文里的一个数字，很容易以为 A 策略比 B 策略强一倍。但我最近审计了 5 个公开的 PushT checkpoint，发现：同一个 checkpoint，换一个成功门槛，成功率能从 32% 变成 61%；再换一个指标，冠军还会换人。

这不是造假。是评测本身没有统一的“什么算成功”。

## 我做了什么

PushT 是一个二维推块任务：一个圆形 agent 把 T 形块推到目标位姿。它的好处是环境小、成功规则明确，而且 LeRobot 生态里有公开的 checkpoint 和逐 episode 评测日志。

我抓了 5 个公开 checkpoint，每个 500 条 episode，一共 2,500 条记录：

- `lerobot/diffusion_pusht`（图像 Diffusion Policy）
- `lerobot/diffusion_pusht_keypoints`（关键点 Diffusion Policy）
- `osanseviero/diffusion_pusht`（同族复现）
- `lerobot/vqbet_pusht`（VQ-BeT）
- `Amandee/diffusion_transformer_pusht`（Diffusion Transformer）

每条记录只有五个字段：`sum_reward`、`max_reward`、`success`、`seed`、`episode_ix`。看起来很少，但足够回答一个问题：**一个 success 数字里，有多少是策略，有多少是评分规则？**

## 第一个发现：报告的 success 不是 bug

`gym_pusht` 的源码里有一行关键定义：

```python
self.success_threshold = 0.95
reward = np.clip(coverage / self.success_threshold, 0.0, 1.0)
```

所以 `max_reward = 1.0` 的意思是 **coverage ≥ 0.95**，不是“完美覆盖”。日志里的 `success` 就是 `max_reward >= 1.0`，2,500 条里 0 条不一致。

这不是标错。问题在于：一个二值数字，把连续的 coverage 分布压成了 0/1，然后把所有“差一点”的 episode 都归进了失败。

## 第二个发现：门槛降 5 个点，成功率涨 13.6–28.6 个点

我把成功门槛从 coverage 0.95 降到 0.90，同一个 checkpoint 的成功率变化是：

| Checkpoint | success @0.95 | success @0.90 | 变化 |
|---|---:|---:|---:|
| Diffusion (keypoints) | 71.0% | 94.2% | +23.2 pp |
| Diffusion (lerobot) | 65.4% | 87.8% | +22.4 pp |
| Diffusion (re-upload) | 63.8% | 88.0% | +24.2 pp |
| VQ-BeT | 57.0% | 70.6% | +13.6 pp |
| Diffusion Transformer | 32.0% | 60.6% | +28.6 pp |

注意，这不是说 0.90 更对。0.95 是环境自带的成功条件，0.90 只是我用来做稳健性检查的“放宽 5 个点”。它说明的是：**绝对数字对门槛非常敏感，跨论文比较时如果没有统一门槛，数字不可比。**

更刺眼的是失败构成。keypoints 的 145 个失败里，有 116 个（80%）落在 coverage [0.90, 0.95) —— 离成功只差 5 个点。VQ-BeT 的 215 个失败里，有 141 个（66%）低于 0.80 —— 是真的没推动。两者都叫“29% 失败率”或“43% 失败率”，但能力画像是两回事。

## 第三个发现：排名会换人，但只有一个指标是决定性的

按 success 排，keypoints 第一，re-upload 第三；按平均累计奖励排，re-upload 第一，keypoints 第三。

| Checkpoint | success 排名 | 累计奖励排名 |
|---|---:|---:|
| Diffusion (keypoints) | 1 | 3 |
| Diffusion (lerobot) | 2 | 2 |
| Diffusion (re-upload) | 3 | 1 |
| VQ-BeT | 4 | 5 |
| Diffusion Transformer | 5 | 4 |

如果只看这个表，你会说“排名不稳定”。但配对 bootstrap 给出了更有意思的答案：

- keypoints 比 re-upload 的 success 高 **+7.2 pp**，95% CI **[1.4, 13.0]**，显著；
- 两者的累计奖励差 **−6.4**，95% CI **[−13.4, 0.7]**，不显著；
- 两者的平均 `max_reward` 差 **+0.010**，95% CI **[−0.0065, 0.026]**，也不显著。

所以诚实的结论不是“re-upload 更好”，而是：**排名依赖指标，而且只有一个指标有明确赢家。** 一个 point estimate 的冠军，可能只是噪声。

## 第四个发现：阈值会把小差异放大

keypoints vs re-upload 是最典型的例子：平均 reward 只差 0.010，不显著；但 success 差 7.2 个百分点，显著。

原因不复杂：阈值正好落在一个很密的分布区间。1 个点的均值移动，跨过阈值后变成了 7 个点的二值差异。这不是悖论，是阈值化本身的性质。

这和 LLM 评测里的 judge 阈值、label matcher 是同一类问题：指标不是中立的，它会把连续分布压成二值，再把二值的差异放大。**只看阈值后的数字，很容易把“测量选择”误读成“能力差异”。**

## 数据本身也有坑

我还审计了 `lerobot/pusht` 数据集：206 条 episode、25,650 帧、10 fps、1 个任务、1 个相机。

- episode 长度 124.5 ± 35.7 帧，2 个长度离群点；
- `next.success` 全是 `False`：数据集本身没有成功标签，评测只能靠环境 reward；
- 只有 train split，没有留出集；
- 每条 episode 有 **2 帧** `next.done=True`（206/206），计算 return 或 terminal mask 时要小心；
- 视频很干净：4.8% 采样帧近重复，Laplacian 中位数 851，没有明显模糊。

这些不一定是“缺陷”，但都是训练/评测前应该知道的属性。

## 如果要报一个机器人结果，我会报什么

1. 成功定义，用 **coverage 单位**写清楚，不只写 reward；
2. 完整分布（ECDF 或直方图），不只写通过率；
3. **近失率**：coverage 在 [0.90, 0.95) 的比例；
4. 置信区间（Wilson 或 bootstrap），不只写一个百分数；
5. seed 集，以及比较是不是配对的；
6. success 和累计奖励一起报，并明确哪个是头条；
7. 逐 episode 日志，不只报聚合均值。

## 这个工作不证明什么

这是一次对公开日志的**重分析**，不是重跑策略；没有 GPU 训练，没有真机；只覆盖 PushT 一个 benchmark、五个 checkpoint。它是一个案例研究，不是榜单。

但它足以说明一件事：**在具身智能里，评测和策略一样重要。** 一个看起来很小的评分选择，可能比两个策略之间的真实差距还大。

## 代码和数据

- 仓库：[aidless/pusht-eval-audit](https://github.com/aidless/pusht-eval-audit)
- 在线报告：[aidless.github.io/pusht-eval-audit](https://aidless.github.io/pusht-eval-audit/)
- 复现：`make setup && make reproduce`，14 个测试，所有数字可从逐 episode 日志重算。

如果你也在做机器人评测，欢迎拿你自己的 `eval_info.json` 来试这套审计；尤其是 LIBERO、RoboDojo 这类长任务 benchmark，成功率对阈值只会更敏感。
