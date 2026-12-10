# apex-agents-rl

A small-scale replication of Mercor's agentic-RL recipe for knowledge-work agents, run on hosted Tinker (GPUs) and Modal (everything else), with a laptop that only edits and launches.

I copied the **method** of Mercor's [APEX-Agents RL guide](https://www.mercor.com/blog/training-frontier-knowledge-work-agents-a-397b-rl-training-guide-with-skyrl/): fix the harness, overfit a handful of tasks, then do a real run and a held-out eval. I did not copy their numbers; those need their private data and 112 GPUs. The policy is Nemotron-3.5-Lightning-30B-A3B with LoRA rank 32. I built the environment, sandbox, grading path and loop, ran stages 0 to 3, and stopped there. **The stage 3 overfit gate was not passed.** The model learned to avoid failure modes, not to answer better. This repo is the evidence trail for that, including the bugs I hit.

## Results at a glance

| Stage | Question | Result | Cost |
|---|---|---|---|
| [0](stage0/RESULTS.md) | Do the grader, judge and world work? | Expert answers score 0.99, empty answers 0.00. Judge noise: 0.4% of verdicts flip on regrading. 195 of 200 tasks pass the gate (140 train, 55 held-out). World boots in 44 s. | about $3 |
| [1a](stage1/RESULTS.md) | Does the harness run, and do harness fixes help? (stand-in agent GLM 5.3 Flash, not the policy) | Run 1: 138 of 140 attempts clean, mean reward 0.34. Run 2 (30 turns, fixes v1, 195 tasks): 195/195 clean, training mean 0.342 to 0.481. | est. $5–8 (run 1), est. $8–12 (run 2) |
| [1b](stage1/RESULTS.md) | Does Nemotron run end to end on Tinker? | 3 of 4 attempts scored 1.0. Every attempt is exactly 1 training example. Sampler and trainer log-probabilities identical (KL 0). | est. $0.20 |
| [2](stage2/RESULTS.md) | Is there signal to learn from? (24 tasks, untrained Nemotron) | Mean reward 0.36. 11 mixed tasks (gate: 8). Found and fixed a split bug: 18 of 63 attempts became 2-4 examples. Prefix cache hit rate 91%. | about $3 plus about $0.8 diagnostics (first probe) |
| [3, run 1](stage3/RESULTS.md) | Does reward rise on 8 overfit tasks? LR 1e-5, 4 tasks x 8 attempts per step | No. Pooled trend -0.020 reward per visit (SE 0.008). Stopped at step 12 of 15 by a laptop disconnect. | $9.93 |
| [3, run 2](stage3/RESULTS.md) | Same, LR 3e-4, 8 tasks x 8 attempts per step, 10 steps | **Gate not passed.** Step 1 mean 0.520 to final pass 0.525 (+0.005); needed at least +0.10 and 5 of 8 tasks up, got 4. | $14.14 |

What stage 3 run 2 did learn (step 1 to step 10):

| Behaviour | Step 1 | Step 10 |
|---|---|---|
| Limit hits (reply cap, context full, out of turns) | 7 | 1 |
| Zero-reward attempts (of 64) | 9 | 3 |
| Sampled tokens per attempt (median) | 4,568 | 2,850 |

Per task (steps 1-3 vs steps 8-10 plus the final pass), world-129 rose from 0.28 to 0.54 and world-416 fell from 0.56 to 0.50. The net content gain was about +0.03.

## How it works

```mermaid
flowchart LR
  L["Laptop: edit code, modal run --detach"] --> D
  subgraph M["Modal (CPU)"]
    D["Driver: agent loop + GRPO loop (sync)"]
    W["World sandbox, one per attempt: offline, bash / python / submit_answer"]
    G["Grader container: Mercor's shipped v1.1 grader"]
  end
  T["Tinker (GPUs): sample with LoRA; forward_backward + optim_step"]
  J["LLM judge: DeepSeek V4.1 Flash via the Sarvam API"]
  D <-->|"tokens and log-probs"| T
  D -->|"direct exec"| W
  W -->|"stdout"| D
  D -->|"final answer"| G
  G -->|"one call per rubric line"| J
  J -->|"met / not met"| G
  G -->|"reward"| D
```

- One attempt = boot a fresh world, play up to 30 turns, grade the final answer, close the world.
- Per step: sample the batch, grade, `advantage = reward - mean(siblings)`, one `forward_backward` plus one `optim_step`, refresh the sampler.
- The grader runs outside the world, so the agent has no path to the rubric or expert answers.
- Code: [`src/apexrl/`](src/apexrl) (`world.py`, `tools.py`, `agent.py`, `tinker_env.py`, `grading.py`, `grpo.py`, `tasks.py`).

## What I found

- **Renderer splintering is real, and the Nemotron flag lied.** With the default `qwen3_5` renderer, 16 turns became 16 training examples (12.8x training tokens). Nemotron's `has_extension_property` flag was True, but it still split, because of a whitespace round-trip in parse-then-re-render. I added a one-step trim (`NemotronPreserveTrim`). Evidence: [reports/E_free_checks.md](reports/E_free_checks.md) sections 2.2 and 2.3.
- **Retokenization drift splits attempts, and a renderer patch cannot fix it.** In stage 2, 18 of 63 attempts became 2-4 examples. The decoded text was identical but the token IDs differed. Fix: an append-only token history (`ApexEnv`). After it, 8/8 and then 32/32 attempts were 1 example. Evidence: [stage2/RESULTS.md](stage2/RESULTS.md).
- **Tool surface: 74 MCP tools cost 32k tokens and about 14 s per call; 3 code-first tools cost about 0.5k tokens and about 0.8 s.** I went with `bash`, `python` and `submit_answer` run as direct commands in an offline world. Evidence: [stage1/RESULTS.md](stage1/RESULTS.md) probe table.
- **Harness fixes alone moved the stand-in agent from 0.342 to 0.481.** Attempts using `pdftotext` went from 9 to 85, attempts running out of turns from 47 to 30. 19 of 138 tasks (14%) still flipped between runs, which is why training samples 8 attempts per task. Evidence: [stage1/RESULTS.md](stage1/RESULTS.md) run 2.
- **The stage 3 flat curve was not a learning-rate problem I could fix by guessing.** A one-update test moved the policy by the same amount at every LR. A control at LR 0 changed nothing (KL 0), but even LR 1e-9 changed 53% of tokens. My inferred (not proven) explanation: bf16 MoE routing flips near ties on any update, a noise floor of KL about 0.01. A scan picked 3e-4, where 12 of 12 attempts moved the right way relative to their group's average, on both seeds. Evidence: [stage3/RESULTS.md](stage3/RESULTS.md).
- **The model learned behaviour, not content.** Limit hits fell 7 to 1 and sampled tokens fell about 30%, while the reward gate moved +0.005. See the second table above and [stage3/RESULTS.md](stage3/RESULTS.md).
- **Loss aggregation is my leading hypothesis for the "do less" drift, and it is untested.** Tinker sums the loss over tokens, so long attempts, which fail more often, carry more gradient. Mercor's largest ablation effect was the aggregation change (prompt_mean, +3.85, per [DECISIONS.md](DECISIONS.md)).

## Key decisions

Full table with reasons and what Mercor did: [DECISIONS.md](DECISIONS.md).

- **Model (#26):** "I took the cheapest MoE with a 64K context and spent the budget on more attempts per task, because attempts per task is what creates learning signal."
- **LoRA (#3, #34):** "RL moves few bits per episode, so LoRA matches full fine-tuning; the LR is the one thing I re-derived." Locked at 1e-5; stage 3 run 2 used 3e-4 after the scan.
- **Loss (#31):** "On a pay-per-token API async only saves wall-clock. Staying on-policy keeps the ratio near 1, but my model is MoE, so I checked the sampler-vs-trainer mismatch before trusting plain importance sampling."
- **Group size (#33):** "8 siblings per task gives an 83% chance of a mixed group at a 20% pass rate, so I shrank tasks per step, not attempts per task."
- **No KL, no entropy bonus (#35):** temperature 1.0 for training and eval, because the sampler must equal the trained policy.
- **Judge (#17):** "The judge is both reward and ruler, so I measured its noise before training, pinned it, stored raw verdicts, and graded base and trained answers in one batch."
- **Sandbox (#13, #14):** "The agent touches the world only through unprivileged tools, and the grader runs elsewhere, so there's no tampering path."
- **Split (#7):** "I split by world because tasks in one company share files and facts."

## Costs

Measured and modelled numbers are from [KNOBS.md](KNOBS.md) and the RESULTS files. Prices assume Tinker's "limited-time" 50% discount on Nemotron; list price is +68% per attempt.

| Item | Cost |
|---|---|
| Per attempt, modelled (30 full turns, 50% discount) | $0.110 ($0.200 at list) |
| Per attempt, modelled, if turns splinter | $0.486 |
| Per attempt, measured in stage 2 (Tinker only) | $0.032 mean (about $0.045 all-in) |
| Per attempt, measured, extra probe (all-in) | about $0.025 |
| Judge per attempt | about $0.002 |
| Per 32-attempt step, modelled | $3.5 |
| Stage 3 planned by the cost model | about $53 |
| Stage 3 actual | $9.93 (run 1) and $14.14 (run 2) |
| Planned total through stage 3 | about $70 ($120 at list price) |

Not run: stage 4 (30-step real run, about $105 planned) and stage 5 (held-out eval, about $36 planned).

## Repo map

| Path | What it holds |
|---|---|
| [`src/apexrl/`](src/apexrl) | World boot, tools, agent loop, Tinker environment, grading wrapper, GRPO bookkeeping, task index |
| [`stage0/`](stage0) | Grader, judge-noise and world-boot checks |
| [`stage1/`](stage1) | Tool-surface probes, stand-in agent runs, first Nemotron attempts |
| [`stage2/`](stage2) | Untrained Nemotron baseline and the split-bug diagnosis |
| [`stage3/`](stage3) | Overfit runs, one-update tests, LR scan |
| [`splits/`](splits) | Train / held-out split by world, task index, task bank |
| [`scripts/`](scripts) | Env check, data and repo fetchers, cost model |
| [`docs/`](docs) | Explainers and the one-step walkthrough |
| [`reports/`](reports) | Research notes behind each decision; [E_free_checks.md](reports/E_free_checks.md) has the renderer evidence |
| [`DECISIONS.md`](DECISIONS.md), [`KNOBS.md`](KNOBS.md) | Locked choices; every limit and what it costs |

## Explainers

- [Modal explained](https://aaryan0bb.github.io/apex-agents-rl/docs/07_MODAL_EXPLAINED.html) (live page)
- [Tinker explained](https://aaryan0bb.github.io/apex-agents-rl/docs/08_TINKER_EXPLAINED.html) (live page)
- [docs/02_HARBOR_INSIDE.md](docs/02_HARBOR_INSIDE.md): what the agent sees, and how cheating works
- [docs/04_TRAINING_STACK.md](docs/04_TRAINING_STACK.md): Tinker and the cookbook internals
- [docs/05_GLOSSARY.md](docs/05_GLOSSARY.md): terms
- [docs/06_ONE_RL_STEP_WALKTHROUGH.md](docs/06_ONE_RL_STEP_WALKTHROUGH.md): one training step with numbers

## Reproduce

Datasets and third-party repos are not included. The scripts fetch them. `harbor download` needs no login; `scripts/fetch_data.sh` pulls the gated Hugging Face copies (accept the terms, then set `HF_TOKEN`).

```bash
cp .env.example .env && chmod 600 .env     # fill in the keys
bash scripts/fetch_external.sh             # re-clone the pinned repos into external/
harbor download mercor/apex-agents-1-1@1.1.2 -o data/   # the 240 tasks (or: bash scripts/fetch_data.sh)
bash scripts/check_env.sh                  # names of keys and tools present, never values
python3 scripts/cost_model.py              # regenerate the cost tables
```

Everything below runs on Modal; the laptop only launches. Judge and Tinker keys live in two Modal secrets, `apexrl-judge` and `apexrl-tinker`.

```bash
# stage 0
PYTHONPATH=src modal run stage0/modal_app.py::judge_noise
# stage 1 (1a, 1b) and stage 2
PYTHONPATH=src modal run stage1/modal_app.py::prepull
PYTHONPATH=src modal run --detach stage1/modal_app.py::proxy_run --tag proxy2 --which all
PYTHONPATH=src modal run stage1/modal_app.py::stage1b
PYTHONPATH=src modal run --detach stage1/modal_app.py::stage2
# stage 3
PYTHONPATH=src modal run stage3/modal_app.py::check
PYTHONPATH=src modal run --detach stage3/modal_app.py::run --tag stage3-r2 --steps 10 --tasks-per-step 8 --lr 3e-4
python3 stage3/analyze.py --tag stage3-r2
```

See each `stageN/RESULTS.md` for the exact settings of a run.

## Next

- **Decide O3:** stop, continue run 2, or rerun with `prompt_mean` aggregation. See [DECISIONS.md](DECISIONS.md).
- **Test the aggregation hypothesis:** rerun stage 3 with `prompt_mean` to see if the "do less" drift goes away.
- **Measure the base model against itself** (O4, about $21) to size the noise floor before any held-out claim.
- **Stage 4 and 5** (real run over the 82-task training pool, then held-out eval) only after the overfit gate is understood.
