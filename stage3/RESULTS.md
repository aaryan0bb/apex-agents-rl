# Stage 3 results: overfit test

## Run 1 (tag `stage3`, 2026-11-27): LR 1e-5. No rise after 12 of 15 steps

- **Setup:** the 8 locked tasks, 4 per step × 8 attempts, importance-sampling loss, Adam (β 0.9/0.95), LR 1e-5, gradient clip 1.0, sync. Smoke step passed first (all 6 checks, $0.17).
- **Stopped at step 12:** the laptop lost network at 17:32; the Modal client then cancelled the training call. `--detach` keeps an app alive but does not protect a blocking `.remote()` call whose caller dies. Fix for the next run: launch with `.spawn()`. The step-5 and step-10 checkpoints (weights + Adam state) survived; steps 11-12 weights did not.
- **Cost:** $9.93 for 12 steps (384 attempts).

### Reward per task, by visit (step number)

| Task | Stage 2 | Visits | First → latest |
|---|---|---|---|
| world132-pm-task07 | 0.50 | s2 .50 · s4 .62 · s6 .33 · s8 .50 · s10 .50 · s12 .38 | 0.50 → 0.38 |
| lawworld417-ne-06 | 0.54 | s2 .50 · s3 .52 · s6 .52 · s7 .58 · s10 .48 · s11 .46 | 0.50 → 0.46 |
| world431-amk-02 | 0.45 | s1 .43 · s3 .47 · s5 .33 · s7 .55 · s9 .35 · s12 .33 | 0.43 → 0.33 |
| world-421-oo-01 | 0.62 | s2 .61 · s3 .56 · s6 .66 · s7 .61 · s9 .54 · s11 .67 | 0.61 → 0.67 |
| world416-tk-02 | 0.38 | s1 .50 · s4 .62 · s5 .44 · s8 .38 · s9 .50 · s12 .31 | 0.50 → 0.31 |
| world-129-cy-task-6 | 0.28 | s2 .33 · s4 .27 · s5 .39 · s7 .27 · s9 .20 · s11 .25 | 0.33 → 0.25 |
| world228-jp-02 | 0.75 | s1 1.0 · s4 .75 · s6 .75 · s8 .75 · s10 .62 · s12 .88 | 1.00 → 0.88 |
| world112-1-tk-04 | 0.12 | s1 .44 · s3 .56 · s5 .31 · s8 .44 · s10 .44 · s11 .31 | 0.44 → 0.31 |

- **Pooled trend** (each task's mean removed, 384 attempts): **−0.020 reward per visit (SE 0.008)**. Flat to slightly down; 1 of 8 tasks rose.
- **Plumbing:** sampler/trainer mismatch 0 every step; 0 infrastructure errors; 46 of 48 groups had contrast and trained; 2 attempts (both world132, slot 7, steps 2 and 12) hit an append-only fallback and became 2 examples. That is cost-only: on fallback the sampler continues from the re-rendered tokens, so data still matches sampling. Cause not yet found.
- **Ruled out:** judge drift (all 1,578 rubric verdicts status ok), sandbox drift (≈0 tool timeouts, steady tool-error rate), large behaviour drift (limit hits 20 in steps 1-6 vs 30 in 7-12: mild).
- Unclipped gradient norm 1,400-3,200 every step (clip 1.0 always binds). Entropy flat, 0.07-0.12.

### Diagnosis (in progress)
- **Learning rate looks too small.** Tinker's calibrated guide (`external/tinker-cookbook/skills/research/references/hyperparams.md`): RL starting LR = 0.1 × `get_lr(model)`; measured RL optima were 0.1-0.4 × `get_lr` (MATH, 3 models). For Nemotron-3.5-Lightning `get_lr` = 0.00075 × 0.92 = 6.9e-4, so **RL start ≈ 6.9e-5 (range 7e-5 to 2.8e-4)**; a constant schedule is about 0.5× (≈ 3.5e-5). We ran 1e-5. DECISIONS #34 pre-planned 3e-5 if flat.
- **But a too-small LR predicts flat, not down.** The slight decline is 2.4 SE: possibly chance, possibly updates moving in an unhelpful direction (32 noisy attempts per update, each advantage spread over thousands of tokens). Not yet tested directly: whether one update raises the probability of better-than-average attempts.

## One-update test (2026-11-27, `stage3/modal_app.py::probe`, `stage3/results/probe.json`)

12 base-model attempts (world228 ×4 all 1.0 so dropped; world132 ×4, world-129 ×4 used: 8 datums, 106k sampled tokens). For each LR a fresh adapter took ONE update on these attempts, then re-scored the same tokens.

| LR | KL base→updated (v1 / v2) | max \|Δlogp\| | Δlogp/token, better / worse attempts | moved the right way | objective change |
|---|---|---|---|---|---|
| 1e-5 | 0.0109 / 0.0158 | 12.7 | −0.011 / −0.009 | 3 of 8 | −24.9 |
| 3e-5 | 0.0104 / 0.0137 | 6.1 | −0.010 / −0.009 | 3 of 8 | −17.6 |
| 1e-4 | 0.0118 / 0.0159 | 6.5 | −0.009 / −0.014 | 3 of 8 | +75.1 |

- Before each update the trainer matched the sampler exactly (mismatch 0).
- **The policy moves by the same amount whatever the LR** (a 10× LR change should move it ~10-100× more), **and not in the advantage's direction** (3 of 8, and both better and worse attempts became less likely).
- So the "LR too small" diagnosis is not supported: something in each training step changes the model by a fixed amount, unrelated to the rewards.
- **Leading hypothesis (unconfirmed):** the MoE router's load-balancing bias is updated every optimizer step on our small, skewed batch (aux-loss-free balancing moves at a fixed rate, independent of LR). The same class of bug exists in Miles with Megatron LoRA ([radixark/miles#4708](https://github.com/radixark/miles/issues/4708)). Tinker's SDK (0.40.1) has no router or expert-bias setting; its `e_*` expert-load metrics are documented as monitoring only. Tinker's server is closed, so only a control test can tell.
- Next: the same test with controls (no optimizer step; LR 0; LR 1e-9; LR 1e-6; LR 1e-5), same LoRA seed for every variant.

## Control test (2026-11-27, `stage3-probe2`, `stage3/results/stage3-probe2.json`)

12 fresh base attempts (world132, world-129, world431 × 4; all groups mixed: 12 datums, 111k sampled tokens). Every variant uses a fresh adapter with the same LoRA seed (unclipped gradient norm 768 in all, so the gradient is identical).

| Variant | KL base→updated (v1) | tokens changed | max \|Δlogp\| | right way | objective change |
|---|---|---|---|---|---|
| forward_backward, no optimizer step | **0** | 0% | 0 | — | 0 |
| optimizer step at LR 0 | **0** | 0% | 0 | — | 0 |
| LR 1e-9 | 1.0e-3 | 53% | 5.77 | 5/12 | +8.8 |
| LR 1e-6 | 8.5e-3 | 100% | 5.77 | 4/12 | −7.5 |
| LR 1e-5 | 9.8e-3 | 100% | 8.12 | 4/12 | −0.5 |
| (first test) 1e-4 | 1.2e-2 | 100% | 6.5 | 3/8 | +75 |

- **Router-bias hypothesis refuted:** with LR 0 the model is bitwise unchanged, so Tinker changes nothing beyond our update.
- **Noise floor:** any non-zero update, even LR 1e-9, changes token log-probabilities by large amounts on some tokens (5.8 nats at 1e-9), and the KL saturates near 0.01 from about 1e-6 upward. Most likely mechanism (inferred, not proven): Nemotron is a mixture-of-experts model computed in bfloat16; each token's top-k expert choice flips when scores are near a tie, and any perturbation that survives bf16 rounding flips some of them. A flipped expert moves that token's probability a lot. So every update re-rolls some routing: a floor of ~0.001-0.01 KL of change that is unrelated to the rewards.
- **What it means for training:** the intended change per update grows with the LR; the floor does not. At LR ≤ 1e-5 the intended change is buried (objective change sign is random, ~1/3 of attempts move the right way), so run 1 was mostly random jolts. That fits its flat-to-slightly-down curve. The first test's objective change turned clearly positive only at 1e-4, inside Tinker's calibrated RL range for this model (7e-5 to 2.8e-4).

## Learning-rate scan (2026-11-27, `stage3-probe3`, `stage3/results/stage3-probe3.json`)

12 fresh base attempts (world132, world-129, world431 × 4; all mixed). One update each, two LoRA seeds per LR. "Right way, relative" = better-than-average attempts gain relative to their group's average change (the noise floor lowers every sampled attempt a little, so the relative shift is what GRPO uses).

| LR | seed | right way (raw / relative) | objective change | Δlogp/token better / worse | KL v1 / v2 | max \|Δlogp\| |
|---|---|---|---|---|---|---|
| 1e-4 | 0 | 6/12 / **12/12** | +89.6 | −0.0085 / −0.0129 | 0.0117 / 0.0149 | 8.7 |
| 1e-4 | 1 | 6/12 / **9/12** | +55.1 | −0.0082 / −0.0116 | 0.0107 / 0.0134 | 6.8 |
| 3e-4 | 0 | 10/12 / **12/12** | +803.5 | **+0.0046** / −0.0387 | 0.0177 / 0.0372 | 17.0 |
| 3e-4 | 1 | 10/12 / **12/12** | +795.3 | **+0.0038** / −0.0396 | 0.0183 / 0.0373 | 15.9 |

- **Rule (stated before the scan): the smallest LR where both seeds move ≥ 10 of 12 attempts the right way → 3e-4.** At 1e-4 one seed fails (9/12); at 3e-4 both are 12/12 and the objective change is ~10× larger, nearly identical across seeds (the signal now dominates the floor).
- 3e-4 is at the top of Tinker's calibrated RL range for this model (7e-5 to 2.8e-4). One step moves the policy by KL ≈ 0.018: real but moderate. Risk: instability over 10 steps; watched below.

## Run 2 (tag `stage3-r2`): 8 tasks × 8 attempts per step, 10 steps, LR 3e-4, spawned
Stop conditions coded in the trainer (mismatch ≠ 0; infra errors > 1/8 of attempts; fallbacks > 2%). Gate: step 1 (all 8 at base weights) vs the final pass, ≥ +0.10 and ≥ 5 of 8 tasks up.

### Run 2 result (2026-11-28): gate NOT passed; behaviour clearly learned

- **Gate:** step 1 (all 8 tasks at base weights) 0.520 → final pass 0.525: **+0.005** (≈ 0.1 SE), 4 of 8 tasks up. Needed ≥ +0.10 and ≥ 5 of 8.
- **Smoothed:** steps 1-3 vs steps 8-10 + final, mean of per-task means: 0.525 → 0.56 (+0.035). Step means: 0.52 0.55 0.51 0.58 0.55 0.55 0.53 0.56 0.57 0.58 | final 0.525.
- **Plumbing clean:** mismatch 0 every step, 0 infrastructure errors, 1 fallback in 704 attempts (step 2), no halts. Cost **$14.14**.

What the model learned (step 1 → step 10 / final):

| | step 1 | step 10 | final |
|---|---|---|---|
| limit hits (reply cap, context full, out of turns) | 7 | 1 | 1 |
| zero-reward attempts (of 64) | 9 | 3 | 5 |
| answers via `submit_answer` | 19 | 0 | 1 (rest plain text, graded the same) |
| sampled tokens per attempt (median) | 4,568 | 2,850 | 3,293 |
| turns / tool calls (median) | 13.5 / 13.5 | 11 / 10 | 11 / 10 |
| entropy | 0.09 | 0.15 | — |

Per task, steps 1-3 → steps 8-10 + final: world-129 **0.28 → 0.54** (more tool use), world132 **0.51 → 0.67**, world112 0.44 → 0.52, law417 0.53 → 0.56; world-421 0.60 → 0.50, world416 0.56 → 0.50 (tool calls 10 → 4), world431 0.47 → 0.41, world228 0.81 → 0.78.

**Reading:** the loop works and learns what the reward makes easy to learn: avoid the zero-reward failure modes (limit hits) and do less (−30% sampled tokens). Content-level gains show on 2-3 tasks but are offset by others, and in 10 steps the net is about +0.03. One candidate for the "do less" drift: Tinker sums the loss over tokens, so long attempts (which fail more often) carry more of the gradient and push toward shorter attempts. Mercor's largest ablation effect was the aggregation change (prompt_mean, +3.85).
