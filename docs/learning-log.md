# Learning notes

These are the notes I kept while building the audit. They are not a textbook; they are the minimum I had to understand to read the logs correctly.

## 1. What PushT is

PushT is a 2-D manipulation task: a circular agent pushes a T-shaped block into a target pose. The observation is an image (96×96) plus the agent state (2-D position); the action is a 2-D target position. The episode ends when coverage exceeds 0.95 or the step limit is reached.

The important detail is the reward:

```python
# gym_pusht/envs/pusht.py
self.success_threshold = 0.95  # 95% coverage
reward = np.clip(coverage / self.success_threshold, 0.0, 1.0)
terminated = is_success = coverage > self.success_threshold
```

So `max_reward = 1.0` means "coverage ≥ 0.95", not "coverage = 1.0". This one line explains the whole audit. If I had not read it, I would have mislabeled the success flag as an arbitrary strict rule.

## 2. The policy families in the logs

- **Diffusion Policy** (Chi et al., 2023): learns a visuomotor policy by denoising action sequences. Strong on multimodal action distributions; the PushT checkpoints are diffusion policies with image or keypoint observations.
- **VQ-BeT** (Lee et al., 2024): discretizes actions with a VQ-VAE and models behavior with a transformer. It is a strong imitation-learning baseline.
- **ACT / ALOHA** (Zhao et al., 2023): action chunking with a transformer, designed for low-cost bimanual manipulation. This is the natural next step after PushT because it connects to a real SO-101 arm.
- **VLA models** (OpenVLA, π0, SmolVLA, GR00T): vision-language-action models that take language instructions and output actions. They are the current frontier, but they need much more data and compute than PushT.

PushT is useful because it isolates the evaluation question: the policy is small, the environment is deterministic given a seed, and the success rule is explicit.

## 3. What the eval log actually contains

```json
{"episode_ix": 0, "sum_reward": 191.17, "max_reward": 0.9812, "success": false, "seed": 1000}
```

- `max_reward`: the best per-step reward in the episode, clipped to [0, 1]. This is a censored coverage signal.
- `sum_reward`: the sum of per-step rewards. It conflates coverage and speed; a policy that reaches success early and stays there accumulates a lot.
- `success`: `max_reward >= 1.0`, i.e. coverage ≥ 0.95.
- `seed`: the environment seed. Four checkpoints share 100000–100499, which makes paired tests possible.

The first surprise: a policy can have a median `max_reward` of 1.0 and still fail 29% of episodes. The distribution has a large mass just below the threshold.

## 4. The statistics I used

- **Wilson interval** for a binomial proportion. Better than the normal approximation when the rate is near 0 or 1.
- **Paired bootstrap**: resample episodes with replacement, compute the mean difference on the same seeds, and take the 2.5/97.5 percentiles. This respects the pairing and does not assume normality.
- **Threshold curve**: recompute success at coverage 0.80/0.85/0.90/0.95. A single threshold hides the shape of the distribution.
- **Near-miss rate**: share of episodes in [0.90, 0.95). This is the most interpretable "almost worked" number.

## 5. What surprised me

1. **The failure profile is policy-specific.** Keypoints fails near the boundary (80% of failures in [0.90, 0.95)); VQ-BeT fails catastrophically (66% below 0.80). The same "43% failure" can mean two different things.
2. **A non-significant mean difference can become a significant success difference.** Keypoints vs re-upload: +0.010 mean reward (CI includes 0), +7.2 pp success (CI excludes 0). The threshold amplifies the difference because it sits in a dense region.
3. **The ranking flip is not a clean win.** Keypoints is #1 on success but #3 on cumulative reward; the cumulative-reward difference is not significant. The honest statement is "the ranking is metric-dependent", not "the re-upload is better".
4. **The dataset has two `done` frames per episode.** 206/206 episodes. If I compute returns or terminal masks without checking, I can double-count the last transition.

## 6. What I would learn next

- Train ACT on an SO-101 arm with 50–100 demonstrations. This connects the PushT evaluation habits to a real robot.
- Run SmolVLA or π0 on the same data and compare ACT vs VLA under the same eval card.
- Extend the audit to LIBERO or RoboDojo, where language and long-horizon tasks enter.
- Build a generic `eval_info.json` schema so the same analysis works across benchmarks.

## Reading list

- Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion* (2023).
- Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT/ALOHA, 2023).
- Lee et al., *Behavior Generation with Latent Actions* (VQ-BeT, 2024).
- Kim et al., *OpenVLA: An Open-Source Vision-Language-Action Model* (2024).
- Black et al., *π0: A Vision-Language-Action Flow Model for General Robot Control* (2024).
- Black et al., *π0.7: a Steerable Generalist Robotic Foundation Model with Emergent Capabilities* (2026).
- NVIDIA, *GR00T 2* (2026).
- Google DeepMind, *Gemini Robotics 2* (2026).
