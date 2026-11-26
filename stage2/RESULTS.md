# Stage 2 results: baseline, untrained Nemotron (2026-11-26)

16 tasks from the 82-task training pool × 4 attempts = 64.
- **Tasks:** 16 worlds; law 7, consulting 5, banking 4. Half from the core (the stand-in solved them twice), half solved once.
- **Model:** untrained Nemotron-3.5-Lightning (LoRA rank 32 at init) on Tinker. Same world, tools, prompt and limits as 1b.
- **Records:** `stage2/results/baseline.json`. Analysis: `python3 stage2/analyze_baseline.py`.
- **Cost:** about $3 for the baseline, plus ~$0.8 for the two split diagnostics.

## Signal: is there something to learn from?

| | Tasks |
|---|---|
| **Mixed** (the 4 attempts scored differently: the only kind that gives GRPO a gradient) | **7** |
| Same partial score on all 4 (0.5 ×4) | 1 |
| Solved 4/4 (1.0 ×4) | 2 |
| All zero | 6 |

- Mean reward 0.34. The mixed tasks are mostly law and consulting; all 4 banking tasks scored 0 every time.
- **Gate (≥ 8 mixed tasks): missed by one** in this first probe. One mixed task (anti-SLAPP) lost an attempt to a grading timeout. The extra probe below passes it: **11 mixed tasks**.

## Harness on Nemotron

| How attempts ended | n |
|---|---|
| answered in plain text | 28 |
| submitted | 15 |
| out of turns (30) | 10 |
| a reply hit the 8k cap | 7 |
| context full | 3 |
| infra error (a grader timed out at 900 s while the judge retried) | 1 |

- Reply cap: 7 hits in 921 replies. Wrap-up note: 4 attempts. Empty-thinking turns: 0.
- Median attempt: 12 turns, 159 s, 24k final tokens. Nemotron samples 553 tokens per turn on average (median 166). Median Tinker call: 3.1 s.

## The split bug: found and fixed

- **Symptom:** 18 of 63 attempts became 2–4 training examples instead of 1 (in 1b it was 0 of 4).
- **Diagnosis** (`split_diag.json`): at every split, the decoded text is identical but the **token IDs differ**. The model sometimes emits a non-standard tokenization of a string. The cookbook rebuilds each prompt by re-rendering parsed messages, and that re-tokenizes in the standard way. This is **retokenization drift**: the trainer would see tokens the sampler never produced. A renderer patch can't fix it.
- **Fix** (`src/apexrl/tinker_env.py`, `ApexEnv`): append-only token history. Each next prompt = the previous prompt + the exact sampled reply + only the newly added messages' tokens, cut from the cookbook's render. If the render's shape is ever unexpected, it falls back to the re-render and counts `append_only_fallback`.
- **Verified** (`split_diag_fixed.json`): the same 4 most-splitting tasks × 2 gave **8/8 attempts = 1 example, 0 fallbacks**. Sampler vs trainer is still exactly equal (KL 0).

## Cost, measured

Tinker cost per attempt from real token counts (90% cache assumed) is **$0.032 mean** (max $0.107). The cost model's $0.091 assumes every attempt runs a full 30 turns; real attempts are shorter. All-in, about $0.045 per attempt with sandbox and judge. At this rate stage 3 would be **~$20–25**, not $53.

## Other changes made in this stage
- The grader's limit was raised from 900 s to 1,800 s.
- Each attempt now records its tool-call count, which flags closed-book answers.

## Extra probe: 8 more tasks × 4 (2026-11-27). Gate passed

`python3 stage2/analyze_baseline.py` now reads both runs (`baseline.json` + `baseline_more.json`).
- **Pick rule** (`stage2_more` in `stage1/modal_app.py`): one task per world, only from worlds with no mixed task yet, so each new mixed task can enter the overfit set. Untried worlds first, then domains by their mixed share in the first probe, then core tasks; at most one banking task. Result: law 3, consulting 4, banking 1; 5 new worlds; all core.
- **Rewards:** 4 mixed (world416-tk-02, world132-pm-task07, world-128-sf-task-2, world228-jp-02), 2 same-partial, 2 all-zero. Mean 0.41.
- **Domain prior was noise:** law gave 1 mixed of 3 this time (5 of 7 before); banking got its first mixed task (world228-jp-02).
- **Harness:** 32/32 attempts clean, **32/32 = 1 training example, 0 append-only fallbacks** (the fix holds). Ended: 18 plain-text answers, 5 submitted, 9 out of turns. Median 16 turns, 127 s per attempt.
- **Prefix cache, measured for the first time:** **91%** of prompt tokens were billed as cache hits (562 calls). The cost model's 90% holds.
- **Actual Tinker sampling cost:** $0.35 for 32 attempts ($0.011 each); training these tokens would add ~$0.007 each. With sandbox (~$0.005) and judge (~$0.002), about **$0.025 per attempt**, so stage 3's 480 attempts ≈ **$12–20**.

### Combined: 24 tasks, 95 usable attempts

| | Tasks |
|---|---|
| **Mixed** | **11** (gate ≥ 8: passed) |
| Same partial score ×4 | 3 |
| Solved 4/4 | 2 |
| All zero | 8 |

Mean reward 0.36.

### Overfit set: proposal (awaiting lock)

The script's rule (mixed, one per world, mean closest to 0.5) gives `stage2/results/overfit_candidates.json`. Proposed change: swap `law-world-423-dm-04` (rewards 0.25/0.12/0.12/0.12, spread 0.05: attempts differ by one rubric line in 8) for `world112-1-tk-04` (0/0/0/0.5, spread 0.22). Mean near 0.5 is the pass/fail rule; with partial credit the spread between siblings is what makes the push.

| Task | Domain | 4 rewards | Mean | Spread |
|---|---|---|---|---|
| world132-pm-task07 | consulting | 0.67, 0, 0.67, 0.67 | 0.50 | 0.29 |
| lawworld417-ne-06 | law | 0.5, 0.5, 0.5, 0.67 | 0.54 | 0.07 |
| world431-amk-02 | law | 0.6, 0.2, 0.6, 0.4 | 0.45 | 0.17 |
| world-421-oo-01 | law | 0.6, 0.7, 0.5, 0.7 | 0.62 | 0.08 |
| world416-tk-02 | law | 0, 0.5, 0.5, 0.5 | 0.38 | 0.22 |
| world-129-cy-task-6 | consulting | 0.62, 0, 0.5, 0 | 0.28 | 0.28 |
| world228-jp-02 | banking | 1, 1, 1, 0 | 0.75 | 0.43 |
| world112-1-tk-04 (swap in) | consulting | 0, 0, 0, 0.5 | 0.12 | 0.22 |

Left out: world-128-sf-task-2 and anti-SLAPP (means 0.92, little room to improve), law-world-423-dm-04 (swapped out).
