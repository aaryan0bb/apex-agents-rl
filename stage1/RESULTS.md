# Stage 1 results

## Probes that chose the tool surface (2026-11-24, ~$0.05; raw output in `stage1/results/*_probe.json`, `tools_*.json`)

One world (`128-jr-1`) booted five ways. The probe code was removed after O5 was locked; this is the record.

| Question | Measured | Consequence |
|---|---|---|
| How big are v1.1's tool definitions, as the model sees them? | 74 tools ≈ **32k tokens** (name + description + input schema). Stage 0's 67k also counted output schemas, which the model never sees | half our 62k context: unusable |
| Does the apps' own compact mode (`USE_INDIVIDUAL_TOOLS=false`, one meta-tool per app plus a schema tool) fix it? | 22 tools ≈ **22k tokens**: merged tools merge their argument schemas | still too big |
| What makes them big? | 88% argument schemas, 12% descriptions; the largest single tool is the spreadsheet batch-editor, 4.2k tokens | trimming descriptions can't fix it |
| How long does one MCP tool call take? | **~14 s every call**, warm or cold, even listing a folder (the gateway starts the app per call) | 20 turns × ~1.5 calls ≈ 7 min of waiting per attempt |
| How long does a direct command in the world take? | **~0.8 s**; reading 23 emails plus a spreadsheet in Python took 1.15 s | code-first via direct commands |
| Can the world be offline? | Modal refuses `block_network` with an open port (the MCP tunnel); with no port, the world boots offline in 45 s and the internet is unreachable | direct commands also close the internet hole |
| Is the data there without booting the apps? | No: `/filesystem` and `/.apps_data` are seeded by the image's boot script | the world still boots (~45–49 s) |
| What can code reach? | everything, as root: `/filesystem` documents, mail (one `.mbox`), calendar (`.ics`), chat (Google Chat JSON); the code tool's Python has openpyxl, pandas, python-docx, pypdf, python-pptx | the system prompt carries a ~300-token map instead of 32k of schemas |
| Leaks? | with the data volume no longer mounted, `/data`, `/tests` and `/solution` don't exist inside the world | rubric and expert answers out of reach |
| Memory | ~170 MB at rest; **1.7 GB peak** (sum of process RSS, includes app boot) | reserve 1 GiB, cap 4 GiB (#11) |

**Locked (O5):** `bash`, `python`, `submit_answer`, run as direct commands; internet blocked; reserve 0.5 CPU / 1 GiB, cap 2 CPU / 4 GiB.

## Smoke test (2026-11-24, 1 task, GLM 5.3 Flash, ~$0.02)

`128-jr-1-f7f95d92`: **reward 1.0** (6/6 rubric lines), `submitted` after 12 turns.
- 17 tool calls (9 bash, 7 python, 1 submit), **0.4 s per call**, no tool errors, no parse errors.
- The agent found the data with the map: listed `/filesystem`, read the v2 spreadsheets with openpyxl, read decks with python-pptx, read chat JSON and the mbox, then computed.
- Final context 24.9k tokens; 175k prompt tokens billed in total, 79% of them cache hits on Sarvam; ~1.2k sampled tokens per turn.
- Model time per turn 0.8–11.5 s; agent loop 49.5 s; boot 49 s.

## Stage 1a: stand-in agent on all 140 gated training tasks (2026-11-26, ~38 min, est. $5–8)

GLM 5.3 Flash via Sarvam, one attempt per task, our harness unchanged from the smoke test. Raw records:
`stage1/results/proxy_run.jsonl` (and `runs/stage1-proxy/` on the volume); summary: `python3 stage1/analyze_proxy.py`.

**Harness: works.** 138 of 140 attempts ran clean.
- 2 infra errors, both on world112 (its 2 tasks): the world wasn't ready within 600 s, almost certainly a very large first image pull.
- No parse errors.
- Tool errors ~5% (ordinary code errors); 9 tool timeouts.
- 5% of tool outputs hit the 16k-character cap.

| End reason | n | Reward |
|---|---|---|
| submitted | 78 | judged: 57 scored >0, 21 scored 0 |
| text reply (no tool) | 3 | judged |
| ran out of turns (20) | **47** | 0 |
| reply hit the 8k cap | 10 | 0 (9 of 10 were empty: hidden reasoning ran past the cap) |

**Rewards (stand-in model, not our policy):** mean 0.34; 81 zero, 23 partial, 34 full. By world, the mean ranges from 0.00 to 0.95.

**Measured:**

| | Median | p90 | Note |
|---|---|---|---|
| Turns used, attempts that scored >0 | 12 | 18 | 28% needed more than 15 |
| Context at the end, attempts that ran out of turns | 28k | max 53k | the 62k cap was rarely the limit |
| Sampled tokens per turn | 278 | | GLM is terse; Nemotron will think more |
| Prompt growth per turn | ~1.0k | | |
| Model seconds per turn | 1.1 | 2.7 | Sarvam |
| Tool seconds per call | 0.5 | 1.3–1.8 | |
| Agent loop | 36 s | 84 s | |
| Boot, a world's first sandbox | 349 s | | image pull, once per world |
| Boot, later sandboxes | 59 s | | |
| Peak memory | 1.7 GB | max 3.4 GB | under the 4 GB cap |
| Sarvam prompt cache hit | 81% | | |

- **Tokens:** 26.4M prompt (21.5M cached), 0.80M sampled.
- **Sandbox time:** 9.9 h total, 202 s median per attempt; boot dominates, not the agent.

**Findings that need a decision:**
1. **Turn budget.** 34% of attempts ran out of turns, all with context to spare. Successful attempts used 12 turns (median) and 18 (p90).
2. **Reply cap.** 10 replies hit 8k tokens with no visible output: thinking ran past the cap. Nemotron's thinking counts against the same cap.
3. **Images.** 14 attempts needed image files (charts, scans). 11 tried to decode pixels in code; most ran out of turns. A text-only model can't read them, so those tasks give all-zero groups.
4. **Image pulls.** A world's first sandbox waits ~6 min for its image. Pre-pulling all 31 images once removes this from every later stage. It also probably fixes world112.

## Stage 1a, run 2: 30 turns + harness fixes v1, all 195 gated tasks (2026-11-26, 816s, est. $8–12)

Changes from run 1:
- 30 turns
- an exact data map (mail, calendar and chat paths; names with spaces; a `pdftotext` tip)
- firmer "print less" tool descriptions, plus explanations for "broken pipe" and the 200 KB stop
- the boot clock starts once the container is up
- all 31 world images pre-pulled

Includes the 55 held-out tasks, as a reference only (never used to filter). Analysis: `python3 stage1/compare_runs.py`.

**Clean:** 195/195; world112 now boots. Tokens: 49.4M prompt (84% cache hits), 1.24M sampled. Sandbox time 5.8 h; boot median 47 s.

**Training tasks, run 1 → run 2:**

| Outcome | Tasks | Detail |
|---|---|---|
| solved in both runs | 47 | |
| newly solved | 30 | in run 1: 17 had run out of turns, 4 hit the reply cap, 9 were wrong answers |
| lost | 10 | in run 2: 6 ran out of turns, 4 were wrong answers |
| never solved | 51 | |
| no run-1 result | 2 | world112 |

Mean reward 0.342 → **0.481**.

**Did the fixes work?**

| | Run 1 | Run 2 |
|---|---|---|
| Attempts hitting the 16k-character cut | 52% | 32% |
| Tool timeouts | 9 | 5 |
| Attempts using `pdftotext` | 9 | 85 |
| File-not-found errors | 28 | 22 |
| Ran out of turns | 47 | 30 |
| Reply hit the 8k cap | 10 | 5 |

"Broken pipe" outputs stayed at 15 → 17. The note explains them rather than preventing them.

**Run-to-run noise:** 19 of 138 tasks (14%) flipped for reasons the changes don't explain: 9 newly right, 10 lost. One attempt per task is a noisy estimate; that is why training samples 8 attempts per task.

**Held-out (stand-in reference):** mean 0.392 (31 zero, 6 partial, 18 full).

**Tools found in every world:** `pdftotext` and `tesseract` (image-to-text). GLM solved 7 of the 19 training image tasks with OCR.

**Task bank:** `splits/task_bank.json`, all 195 tasks with the stand-in's rewards per run, end reasons and an image flag. An image task means the agent had to OCR or decode an image: 28 tasks in total.

**Training pool (DECISIONS #42): 82 tasks.** That is every training task the stand-in solved at least once, minus image tasks, across 21 worlds (law 38, consulting 24, banking 20). The core of 46 tasks was solved in both runs.

## Stage 1b: Nemotron on Tinker, 4 attempts (2026-11-26, est. $0.20)

Model `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`; LoRA rank 32 (untrained); renderer `NemotronPreserveTrim`; same world, tools, prompt and limits as 1a. Tasks: 4 the stand-in solved fully in both runs, from 4 different worlds. Record: `stage1/results/stage1b.json`.

| Task | Reward | Turns | How it ended | Training examples (tokens) |
|---|---|---|---|---|
| world417-ts-04 | 1.0 | 1 | answered in plain text, **no tool used** (the question holds every fact: closed-book) | 1 (2.1k) |
| world-420-zt-02 | 1.0 | 3 | submitted | 1 (5.0k) |
| world228-sm-task06 | 1.0 | 17 | submitted | 1 (27.0k) |
| world223-smn-05 | 0 | 18 | context full after two 16k-character tool outputs; the wrap-up note fired; the final reply hit the 8k cap | 1 (61.8k) |

- **Every attempt is exactly one training example.** No splits, and no empty-thinking turns. The renderer fix works (DECISIONS #27 verified).
- **Sampler and trainer agree exactly.** The trainer's forward pass recomputed every sampled token's log-probability: KL v1 = v2 = 0, mismatch fraction 0, max difference 0. Tinker serves this model with bitwise-identical sampling and training, so the importance ratio is exactly 1 on-policy. Plain `importance_sampling` stays (#31: no PPO clipping needed).
- **Speed:** ~3–5 s per Tinker call for short replies; an 8,192-token reply took 42 s (~200 tokens/s). Attempts took 73–205 s plus a 43–69 s boot.
- **Tokens:**
  - 22.3k sampled over 39 calls (mean ~570 per turn, median ~200). Short thinking on tool turns, 2.5–6k characters at decision points.
  - 454k prompt tokens across all calls; 96k tokens through the trainer.
- **Reply cap:** hit once in 39 calls, at the end of a context-full attempt.
