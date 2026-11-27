# DECISIONS (locked 2026-11-24)

What we're doing: Mercor's APEX-Agents RL **method**, at small scale, on hosted services.
- **Numbers** (context, turns, tool sizes, cost, room to grow): `KNOBS.md`.
- **How one step works:** `docs/06_ONE_RL_STEP_WALKTHROUGH.md`.
- **Evidence for any row:** `reports/A–F`.

## Locked

| # | Decision | Locked choice | Why | Mercor did |
|---|---|---|---|---|
| | **Frame and compute** | | | |
| 1 | Goal | Mercor's method (harness → overfit → real run → held-out eval), not their numbers | their numbers need their private data and 112 GPUs | full 1,928-task run |
| 2 | Trainer | tinker-cookbook RL loop + our own environment | SkyRL can't call hosted Tinker (issue #1949); `harbor_rl` ignores `task.toml` | SkyRL, fully async |
| 3 | Fine-tuning | LoRA, rank 32 | Tinker is LoRA-only; RL needs little capacity | full fine-tune |
| 4 | Compute | **Tinker** = GPUs. **Modal** = world sandboxes, the driver, Harbor validation, data. **Laptop** = edit and launch (profile `aaryangoel2002`) | no local compute | Ray GPU cluster + Modal |
| 5 | Sync vs async | sync: sample a batch, one optimizer step, repeat | pay-per-token, so async only buys wall-clock and adds staleness | fully async, staleness 3 |
| | **Data** | | | |
| 6 | Dataset | APEX-Agents v1.1 from Harbor Hub (`mercor/apex-agents-1-1@1.1.2`), 240 tasks, in `data/apex-agents-1-1/`; internal only | no login; Modal pulls the images from public ECR | 1,928 private tasks; public 480 as eval |
| 7 | Split | by world (`splits/v1.1_split.json`, seed 7): 8 held-out worlds (2 investment banking / 3 law / 3 consulting) = **57 tasks**; 23 training worlds = **143 tasks** | tasks in a world share files and facts | disjoint worlds |
| 8 | Task type | final-answer tasks only: the 200 with `HARBOR_NEEDS_SNAPSHOT = 0` | file-diff grading blocked Mercor's learning | both |
| 9 | Training-task filter | keep tasks with mixed baseline rewards | a zero-variance group teaches nothing | non-zero-variance overfit set |
| 10 | Accounting 10 tasks | smoke test + out-of-domain eval | public, Harbor-ready | — |
| | **Environment** | | | |
| 11 | Sandbox | fresh Modal sandbox per attempt, from the task's pinned world image; only that task's seed files are copied in (the data volume, which holds rubrics and expert answers, is never mounted). **Reserve 0.5 CPU / 1 GiB, cap 2 CPU / 4 GiB** (O5); 30-minute lifetime | attempts can't see each other's edits; Modal bills max(reserve, use) and the world uses ~170 MB at rest | Modal + private ECR |
| 12 | Harbor's role | Task format and source. Grading calls **Mercor's shipped grader** (`tests/grade.py` + the runner in the v1.1 verifier image) directly, as a Modal function (`grade_answer`), for validation **and** training. The Harbor CLI isn't needed | identical grading code everywhere | Harbor `Trial` per attempt |
| 13 | Where grading runs | in the driver, outside the world | no tampering path, no extra container | inside the sandbox |
| 14 | Permissions | the agent acts only through its 3 tools, which run inside its own world (as root, like Mercor's code tool); **internet blocked** (no open ports, so Modal's network block applies); the grader runs elsewhere | closes tampering and lookup paths | public network |
| 15 | Timeouts | on everything (values in `KNOBS.md`); a script kills leftover sandboxes after every stage | unbounded calls hang attempts; orphans cost money | same principle |
| 16 | Validation gates | per task: oracle = 1, empty = 0, hedged < 1, injection = 0 | RL finds the hack you didn't imagine | none described |
| | **Reward** | | | |
| 17 | Judge | **DeepSeek V4.1 Flash via Sarvam** (`deepseekv4.1-flash-1017`), the same model family as v1.1's own judge, run inside Mercor's grader with v1.1's judge prompt; temperature 0.1; each call capped at 90 s with 2 retries. In the 4-answer test it was 4/4 correct (GLM 5.3: 3/4) at ~11× lower cost. **Noise test** on all 200 tasks in stage 0. Raw verdicts stored. Final base-vs-trained grading in one batch. You hand-check 20 verdicts | benchmark's own judge family; cheap; clean JSON | Gemini (unstated) |
| 18 | Reward | v1.1's own scoring: fraction of criteria met, minus up to 0.2 for unwanted file edits (214 tasks), or a clamped average (26). Report mean reward and strict Pass@1 | dense signal; same scorer as the benchmark | fraction |
| 19 | Failed attempt (infra or judge) | retry; if it still fails, **drop that attempt only**: no gradient, left out of its siblings' average. Drop the whole group only if fewer than 4 of 8 survive | a failure is not a 0; whole-group drops waste ~⅓ of groups at 5% failures (F §3.5) | retry, then mask the group |
| 20 | Anti-hacking | "one answer per item" rule; judge sees only the final answer; read top and bottom 10 every 10 steps; count loops and malformed thinking | v1 scattergunning precedent; Marin's counters | — |
| 21 | Overflow / truncated turn | reward 0, trained on | punish, don't hide (hiding cost Mercor 1.5 pts) | same |
| | **Harness** | | | |
| 22 | Agent loop | our own tool-calling env: a cookbook `MessageEnv` for Tinker (stage 1b on), an OpenAI-API loop for the stand-in agent (1a); same tools, prompt and limits in both | token-exact; you own every line | own `BaseAgent` |
| 23 | Tools | **Locked (O5): `bash`, `python` (the world's own Python, with openpyxl, pandas, python-docx, pypdf and python-pptx) and `submit_answer`: ~0.5k tokens plus a ~300-token map of where the data lives; ~1 s per call.** Measured alternatives: v1.1's 74 MCP tools ≈ 32k model-visible tokens and ~14 s per call; the apps' compact mode ≈ 22k. If stage 1a finds data the code can't reach, add one specific read tool | fits the context; one string argument is the easiest call to get right; Mercor's 35B drifted to code and transferred | full MCP set |
| 24 | Harness fixes | from reading 20 baseline transcripts + per-tool error rates | cheapest gains (Mercor: 22.7 → 28.7 with no training) | same |
| 25 | Context and limits | **62k context, 30 turns** (20 → 30 after stage 1a: a third of stand-in attempts ran out of turns with context to spare), **8k tokens per reply** (kept; measure how often Nemotron's thinking hits it in 1b), **16k-char tool results**; 2 parse repairs; nudge once at 80% used, kept on at eval | your calls; the context cap, not the turn cap, bounds cost | 160k, 100 turns, 50k, 42k chars |
| | **Model and tokens** | | | |
| 26 | Model | **Nemotron-3.5-Lightning-30B-A3B only** (your call, 2026-11-24; Qwen3.6-35B-A3B dropped at ~2× the cost per attempt). Price risk: Tinker's 50% discount is "limited-time"; at list price an attempt costs +68% | cheapest MoE with a 64K context on Tinker; spend the budget on attempts, not a bake-off | Qwen3.6-35B-A3B |
| 27 | Renderer + history | `NemotronPreserveTrim` renderer **and append-only token history** (`ApexEnv` in `src/apexrl/tinker_env.py`): each next prompt = previous prompt + the exact sampled reply + only the new messages' tokens. Stage 2 found **retokenization drift** (same text, different token ids) splitting 29% of attempts under the cookbook's re-render; fixed and verified (8/8 attempts = 1 example, KL still 0) | the trainer must see exactly the tokens the sampler produced; 1 example vs 2–4× training tokens | append-only token list (same idea) |
| 28 | Loss mask | only tokens the model sampled (reasoning, tool calls, stop token) | tool outputs are conditioning, not targets | same |
| 29 | SFT warm-up | none | attribute any gain to RL | none |
| | **Algorithm** | | | |
| 30 | Advantage | `r − mean(siblings)`, no std division | std division over-weights near-solved tasks (Dr.GRPO) | same |
| 31 | Loss | `importance_sampling`. **Mismatch check done in 1b:** Tinker's sampler and trainer gave bitwise-identical log-probabilities for Nemotron (KL 0, mismatch fraction 0), so the ratio is exactly 1 on-policy and no PPO clipping is needed; keep logging `optim/kl_sample_train_*` every step | the ratio is the only thing importance sampling corrects; at exactly 1 it's plain policy gradient | DPPO (async) |
| 32 | Aggregation | Tinker's token sum; prompt_mean as the one ablation, if budget allows | Mercor's largest effect: +3.85 | prompt_mean |
| 33 | Batch | **4 tasks × 8 attempts = 32 per step**, 1 optimizer step | your call; keeps 8 siblings per task (P(mixed) = 0.83 at pass rate 0.2) | 16 × 16 |
| 34 | Optimizer | LR 1e-5 constant (3e-5 if flat); cookbook Adam; **gradient clip 1.0 from step 0** | LoRA wants ~10× the full-FT LR; a summed loss grows with length | 1e-6, AdamW, clip 1.0 |
| 35 | KL / entropy / temperature | none / none / 1.0 for training **and** eval | sampler must equal the trained policy | same |
| 36 | Zero-variance groups | dropped (tolerance 1e-6) | no signal | dropped |
| | **Process, logging, eval** | | | |
| 37 | Order | stage gates 0 → 5 below; never skip a gate | can't overfit → bug, not a hyperparameter | Steps 1–3 first |
| 38 | Eval | ~45 held-out tasks × 3 passes, base vs **final** checkpoint (never "best"), paired, bootstrap over worlds, at the training budget | claim only effects larger than the interval | 480 × 3 |
| 39 | Transcripts | you read them every 10 steps; any score of exactly 0 gets 10 transcripts read before it's reported | a judge can't audit a judge (Marin's rule) | — |
| 41 | Who writes | **Option B:** Claude writes all code and walks you through the high-value pieces (env step, reward, batch logic) line by line before anything runs. You own: the stage gates, reading 20 transcripts, hand-checking 20 judge verdicts, watching the kill-switch metrics, approving each paid stage | your time (~20 h/week) goes to judgement, not plumbing | — |
| 40 | Run records | log temperature, thinking flag, renderer, stop tokens and limits with every attempt. A `run_manifest.json` per run (git commit, task-list hash, judge id, model id, seeds); checkpoint paths saved every 5 steps | silent settings drift breaks before-vs-after (Marin's incident) | — |
| 42 | Training pool | **82 tasks** (`splits/v1.1_split.json` → `train_pool`; evidence in `splits/task_bank.json`): gated training tasks the stand-in (GLM 5.3 Flash, stronger than Nemotron) solved (> 0) in at least one of two runs, minus image tasks (19 in training; the agent had to OCR or decode an image). 21 worlds: law 38, consulting 24, banking 20. `train_pool_core` = 46 solved in both runs. **Held-out (55) is never filtered** | a task the stronger model can't solve gives Nemotron all-zero groups: no gradient, pure cost | train on everything |

## Stage gates (lean plan; **we stop after stage 3**, then decide)

A step = 32 attempts plus one weight update. Costs are Nemotron at the 50% discount (list price in brackets); the arithmetic is in `KNOBS.md` §5.

| Stage | What | Gate to pass | Cost |
|---|---|---|---|
| 0 ✅ | **Done 2026-11-24** (`stage0/RESULTS.md`): expert answers 0.99, empty answers 0.00; judge noise 0.4%; 195/200 tasks pass; world boots in 44 s | passed | ~$3 spent |
| 1a ✅ | **Done 2026-11-26** (`stage1/RESULTS.md`), two runs of the stand-in. Run 1 (20 turns): 138/140 clean, mean 0.34. Run 2 (30 turns, harness fixes v1, + held-out): 195/195 clean, training mean 0.48, held-out 0.39. Output: task bank, 82-task training pool | passed | ~$15–20 (est., both runs) |
| 1b ✅ | **Done 2026-11-26** (`stage1/RESULTS.md`): 4 Nemotron attempts on Tinker, 3 scored 1.0. **1 training example per attempt** (renderer fix verified); **sampler = trainer exactly** (KL 0, mismatch 0) | passed | ~$0.20 |
| 2 ✅ | **Done 2026-11-27** (`stage2/RESULTS.md`): 24 tasks × 4 untrained Nemotron, mean 0.36, **11 mixed tasks** (first probe 7 of 16, extra probe 4 of 8); retokenization-drift split bug found and fixed (32/32 = 1 example after the fix); prefix cache measured at 91%. Overfit set **locked 2026-11-27** (`splits/v1.1_split.json` → `overfit_set`); your transcripts pending | passed | ~$5 |
| 3 ⏳ | **Run 2 (8×8, 10 steps, LR 3e-4): gate not passed (+0.005; smoothed +0.035), but behaviour learned (limit hits 7→1, −30% tokens; world-129 0.28→0.54). Decision O3 pending.** Run 1 (LR 1e-5): no rise after 12/15 steps (pooled −0.020/visit, SE 0.008; cancelled by a laptop disconnect; `stage3/RESULTS.md`). Diagnosis: on bf16 MoE Nemotron any update re-rolls near-tied expert routing, a per-update noise floor (KL ≈ 0.01) that buried the 1e-5 push; zero-LR controls exact. **Run 2 locked 2026-11-27: 8 tasks × 8 attempts per step (all tasks every step), 10 steps, LR 3e-4** (scan rule: smallest LR where 2 seeds move ≥ 10/12 attempts the right way). Overfit: the 8 locked tasks (law 4, consulting 3, banking 1; one per world), 15 steps of 4 × 8, then a final pass of all 8 × 8 at the final weights. Code: `stage3/modal_app.py`, `src/apexrl/grpo.py`, `play_attempt` in `src/apexrl/tinker_env.py` | **locked 2026-11-27:** final-pass mean (8 × 8) beats each task's first-visit mean by ≥ +0.10 (~2 SE) and ≥ 5 of 8 tasks rise; stage 2 rewards as a second 'before'. Stop early if: sampler/trainer mismatch ≠ 0, > 1 example per attempt, any append-only fallback, > 4 infra errors in a step, entropy falling to 0, or reward falling 2 steps running | ~$53 ($96) by the cost model; **~$12–20 at stage 2's measured rate** |
| — | **Stop here (O1).** Decide on stages 4–5 with the overfit data in hand | | **≈ $70 total** ($120 at list price) |
| 4 | Real run: 30 steps over the training pool (#42) | stable curve, clean transcripts | ~$105 ($192) |
| 5 | Held-out eval: 55 gated tasks × 3 passes, base vs final | gain larger than its interval | ~$36 ($66) |

## Open

| # | Question | Status |
|---|---|---|
| O1 | Budget | **Resolved:** stop after stage 3 (≈ $70 with Nemotron only, 30 turns), then decide |
| O2 | Who writes what | **Resolved:** option B (row #41) |
| O3 | After stage 3 | widen the shape? run the prompt_mean ablation? go to stage 4? Decide from the overfit data |
| O4 | **B, noise floor** (parked) | evaluate the base model twice to see how much it differs from itself (~$21); revisit before stage 5 |
| O5 | Tool surface + sandbox size | **Resolved 2026-11-24:** code-first tools as direct commands (#23), reserve 0.5 CPU / 1 GiB with a 2 / 4 cap (#11), internet blocked (#14) |

## Mercor's ablation (35B, epoch-1 checkpoint, 3 passes over 480)

| Run | Changed | Mean reward | Pass@1 |
|---|---|---|---|
| Untrained | — | 22.74 | 9.10 |
| Baseline | token_mean + GLM-5 loss | 28.69 | 13.12 |
| prompt_mean | aggregation | **32.54** | **16.74** |
| DPPO | loss | 29.03 | 13.96 |
| Nudge | wrap-up notice in training | 31.64 | 15.69 |
| DPPO + prompt_mean + nudge | the hero config | 31.81 | 16.11 |
| + overlong filtering | hide overflowed attempts | 30.30 | 14.72 |
| Length penalty variants | ALP | 27.2–31.6 | 13.3–16.2 |

Read differences under about 1 point as ties (A §3).

## Say it in an interview (by decision #)

- **#1** "I reproduced Mercor's de-risking sequence at small scale; their headline needs their data and 112 GPUs."
- **#2** "SkyRL serves the Tinker API on your own GPUs; on hosted Tinker the cookbook is the loop and I wrote the environment."
- **#3, #34** "RL moves few bits per episode, so LoRA matches full fine-tuning; the LR is the one thing I re-derived: about 10× higher."
- **#4** "Only sampling and gradient steps need accelerators; the agent loop is I/O, so it runs on cheap CPU next to the sandboxes."
- **#5, #31** "On a pay-per-token API async only saves wall-clock. Staying on-policy keeps the ratio near 1, but my model is MoE, so I checked the sampler-vs-trainer mismatch before trusting plain importance sampling."
- **#7** "I split by world because tasks in one company share files and facts."
- **#8** "Mercor found file-diff grading blocked learning, so I took it out of the reward path."
- **#9, #33** "Only tasks the model sometimes solves give a gradient; 8 siblings per task gives an 83% chance of a mixed group at a 20% pass rate, so I shrank tasks per step, not attempts per task."
- **#12** "Harbor is a trial runner, not a trainer: the same task validates in Harbor and trains in my loop, graded by identical code."
- **#13, #14** "The agent touches the world only through unprivileged tools, and the grader runs elsewhere, so there's no tampering path."
- **#16, #20** "Every task ships with attack answers that must score zero; scattergunning is reward hacking against a binary rubric."
- **#17** "The judge is both reward and ruler, so I measured its noise before training, pinned it, stored raw verdicts, and graded base and trained answers in one batch."
- **#19** "A failure is missing data, not a zero: I drop only the failed attempt and keep its siblings, the way open labs do."
- **#21** "Overflow is a behaviour to unlearn, so it scores zero instead of being hidden."
- **#22, #24** "The harness is part of what the model learns; harness fixes from reading transcripts are the cheapest gains in RL."
- **#23, #25** "I measured the tool surface: 74 MCP tools were 32k tokens the model sees every turn and 14 s per call, so I went code-first (~0.5k tokens, ~1 s) and spent the context on the work: 62k, 20 turns."
- **#26** "I took the cheapest MoE with a 64K context and spent the budget on more attempts per task, because attempts per task is what creates learning signal."
- **#27** "Whether turn N+1 extends turn N decides linear vs quadratic training cost; the recommended renderer splintered 12.8×, so I measured before paying."
- **#28** "The model trains only on tokens it generated; tool outputs are conditioning."
- **#30** "I only centre advantages within siblings; different tasks are never compared, and std division over-weights near-solved tasks."
- **#32** "Aggregation decides whose tokens count; on hosted Tinker it's an advantage rescale, because the server sums token losses."
- **#37** "If you can't overfit a handful of tasks, a full run has no chance."
- **#38, #40** "I report the final checkpoint with its interval, and every run carries a manifest so a before-vs-after can't hide a settings change."
