# apex-agents-rl

A small-scale replication of Mercor's RL training of knowledge-work agents on APEX-Agents ([blog](https://www.mercor.com/blog/training-frontier-knowledge-work-agents-a-397b-rl-training-guide-with-skyrl/)). We copy the **method** (fix the harness → overfit → real run → held-out eval), not their numbers. It runs on hosted services: **Tinker** does the GPU work and **Modal** runs everything else. The laptop only edits code and launches jobs.

## Read in this order

1. **`DECISIONS.md`**: every locked choice, the stage gates with costs, open questions, and interview one-liners.
2. **`KNOBS.md`**: context, turns, tool sizes, batch, cost per attempt, step and stage, and how far each can grow.
3. **`docs/06_ONE_RL_STEP_WALKTHROUGH.md`**: one training step with real numbers.
4. As needed:
   - `docs/02_HARBOR_INSIDE.md`: what the agent sees, and how cheating works
   - `docs/04_TRAINING_STACK.md`: Tinker and the cookbook internals
   - `docs/05_GLOSSARY.md`: terms

`reports/A–F` hold the research evidence behind every decision. You don't need to read them.

## What runs where

```
Laptop: edit, `modal run --detach`, watch logs ───────────────┐
                                                              ▼
Modal (CPU "driver")                              Tinker (GPUs)
 ├ tinker-cookbook RL loop, sync   ◄──tokens──►  sample with LoRA k / forward_backward + optim_step
 ├ our MCP agent loop, 1 per attempt
 ├ grader (Mercor's own) → judge per rubric line ► DeepSeek V4.1 Flash (Sarvam)
 └ MCP tool calls ──► Modal sandboxes: one APEX world per attempt (image pulled from public ECR)
```

## Status (2026-11-24)

- ✅ Decisions locked (`DECISIONS.md` #1–41). Model: **Nemotron-3.5-Lightning only**. Plan: stop after stage 3 (≈ $70).
- ✅ Data: 240 v1.1 tasks in `data/apex-agents-1-1/`, with rubrics, judge prompt, expert answers and graders.
- ✅ Keys in `.env` (git-ignored): Tinker, Modal (profile `aaryangoel2002`, verified), Sarvam judge (test call OK).
- ✅ Stage 0 passed (`stage0/RESULTS.md`): grader and judge valid, world boots in 44 s, 195/200 tasks gated in.
- 🔧 Stage 1 started: `src/apexrl/world.py` boots a world without the data volume (no rubric/answer leak); probes in `stage1/` measured the tool surface (74 tools ≈ 32k tokens, ~14 s per MCP call vs ~1 s direct).
- ✅ O5 locked: code-first tools (`bash`, `python`, `submit_answer`) as direct commands, internet blocked, sandbox reserve 0.5 CPU / 1 GiB.
- ✅ Agent loop written (`src/apexrl/`: `world.py`, `tools.py`, `agent.py`, `grading.py`; `stage1/modal_app.py`). Smoke test: 1 task, reward 1.0, 0.4 s per tool call (`stage1/RESULTS.md`).
- ✅ Stage 1a done: stand-in agent on 140 tasks, 138 clean, mean reward 0.34; findings on turns, reply cap, images and image pulls (`stage1/RESULTS.md`).
- ✅ Locked after 1a: 30 turns, 8k reply cap, image tasks removed. Harness fixes v1 applied; all 31 world images pre-pulled.
- ✅ Stand-in re-run (30 turns, all 195 tasks): training mean 0.34 → 0.48; task bank `splits/task_bank.json`; training pool = 82 tasks (#42).
- ✅ Stage 1b: Nemotron on Tinker, 3 of 4 attempts scored 1.0; 1 training example per attempt; sampler = trainer exactly.
- ✅ Stage 2 passed: 24 tasks × 4, mean 0.36, 11 mixed tasks (gate 8). Found and fixed retokenization drift with append-only token history; prefix cache measured at 91% (`stage2/RESULTS.md`).
- 📄 Explainers: `docs/07_MODAL_EXPLAINED.html`, `docs/08_TINKER_EXPLAINED.html`.
- ✅ Overfit set locked (`splits/v1.1_split.json` → `overfit_set`). Stage 3 code written (`stage3/modal_app.py`), free check passed.
- ✅ Stage 3 ran: run 1 (LR 1e-5) flat; diagnosis = bf16-MoE noise floor per update; LR scan → 3e-4; run 2 (8×8, 10 steps) learned behaviour but missed the gate (+0.005). `stage3/RESULTS.md`.
- ⏳ Next: decide O3 (stop / continue run 2 / aggregation rerun); your transcripts (`stage2/results/transcripts/`, `stage1/results/transcripts/`).

## Setup on a fresh machine

```bash
cp .env.example .env && chmod 600 .env     # fill in the keys
bash scripts/fetch_external.sh             # re-clone the pinned source repos into external/
harbor download mercor/apex-agents-1-1@1.1.2 -o data/   # the 240 tasks
bash scripts/check_env.sh                  # names of keys and tools present (never values)
python3 scripts/cost_model.py              # regenerate the cost tables
```

## Folder map

| Path | What | In git? |
|---|---|---|
| `DECISIONS.md`, `KNOBS.md`, `README.md`, `docs/`, `reports/`, `scripts/` | our work | yes |
| `external/` | tinker-cookbook, archipelago, harbor, pinned in `external/PINS.txt` | no (re-fetch) |
| `data/` | v1.1 tasks plus one accounting sample; internal only | no |
| `sessions/` | every Claude Code session on this repo: raw transcripts + readable digests (`INDEX.md`), saved each turn by a hook → `scripts/save_session.py` | never (has keys) |
| `CLAUDE.md` | what a new Claude session reads first | yes |
| `.env` | keys | never |

Licences: Archipelago, Harbor and tinker-cookbook are Apache-2.0. Mercor's recipe repo has no licence, so we read it and never copy it. Nothing derived from APEX-Agents is published.
