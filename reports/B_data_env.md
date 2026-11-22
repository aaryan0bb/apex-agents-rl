# B. Data and environment: what exists, how it is graded, what you can actually run

Scope: every public Mercor dataset usable as train or eval data, how grading works, what Archipelago is, a read-only run plan for one task, split options with statistics, and a DECISIONS section. Written 2026-11-22. Nothing was run; no Docker, no logins, no paid calls. Downloads are READMEs, file listings and one task directory, about 4.5 MB in total, in `data/samples/`.

Conventions. **UNVERIFIED** marks anything I could not check from files or public pages. Paths starting `external/` are in `~/Desktop/Rl/apex-agents-rl/external/`. "Card" means the dataset's README on Hugging Face.

---

## 0. The five findings that change the plan

Read these first. Each one contradicts an assumption in the brief.

1. **The public APEX-Agents data may not be used for training.** The card for `mercor/apex-agents` says: "intended exclusively for model evaluation. Any use of this dataset for training, fine-tuning, or parameter fitting is forbidden. Crawling or scraping the dataset is also forbidden." The same sentence is on `apex-agents-v1.1`, `APEX-v1-extended`, and the Mercor eval-traces dataset. The Archipelago README repeats it (`external/archipelago/README.md:503`). The licence tag says CC-BY-4.0, but the card adds this restriction on top. This is why Mercor trained on 1,928 private "off-the-shelf" (OTS) tasks and only evaluated on the public 480 (`external/apex-skyrl-recipe/README.md:49`: "Due to license issues, we cannot open-source the data"). So "split the 480 by world and train on part of it" is not a clean option for a replication you want to defend in interviews. Source: https://huggingface.co/datasets/mercor/apex-agents
2. **`apex-accounting-harbor` is 10 tasks in 1 world, not a training set.** Card: "10-task dev set (World 9)"; "The scored benchmark (160 tasks across 10 held-out worlds) is closed and not published." 5 GB is almost all Docker images, not tasks. It is a format sample and a smoke-test target. Source: https://huggingface.co/datasets/mercor/apex-accounting-harbor
3. **There is no public RL training set of this kind.** The only large pool of runnable tasks with rubrics is APEX-Agents (480 in v1, 240 in v1.1), and it is eval-only by licence. Any replication has to either (a) accept a licence grey zone, (b) train on a different task source and use APEX only as a held-out eval, or (c) build a small private task set with the same format.
4. **Everything shipped is `linux/amd64`.** The images for accounting and v1.1 are amd64 only (`manifest.json`: `"platform": "linux/amd64"`). Your M5 Mac is arm64. Docker Desktop can emulate amd64, but expect slow and possibly flaky runs (UNVERIFIED). Modal runs amd64 natively, so Modal is the natural place to run these environments.
5. **"Pass@1" and "mean reward" are different numbers, and SkyRL's built-in "pass@n" is a third thing.** Mercor's card: "MeanReward is the average reward over the 480 tasks (rewards are fractional, in [0, 1]); Pass@1 is the fraction of trials with a perfect reward of 1.0." SkyRL's `pass_at_n` counts a task as passed if any rollout has `reward > 0` (`external/skyrl/skyrl/train/generators/utils.py:252`). With fractional rewards, SkyRL's logged "pass@1" is partial-credit rate, much higher than the leaderboard Pass@1. Compute Pass@1 yourself from rewards equal to 1.0.

---

## 1. Plain-English glossary (used throughout)

- **Task**: one instruction ("propose a journal entry for the settled case") plus a grading rubric.
- **World**: a simulated company: about 160 files (PDFs, spreadsheets, slide decks, documents), plus mail, chat and calendar servers, plus a code-execution tool. Many tasks share one world. The agent works inside the world through tools.
- **MCP (Model Context Protocol)**: a standard way to expose tools to an LLM over HTTP. Each world runs MCP servers (Docs, PDF, Sheets, Slides, Mail, Chat, Calendar, Filesystem, Code); the agent loop lists their tools and calls them.
- **Rubric / criterion**: the task's grading checklist. Each criterion is one yes/no statement, for example "Proposes the journal entry as $29,700 Dr 4200 Contingency Fee Revenue, Cr 2050 Accrued Expenses". The expected answer is written inside the criterion text.
- **Judge**: an LLM that reads the agent's output and one criterion and answers Met / Not met.
- **Golden response**: the expert's reference answer, shipped with the task. Note: in the current grader the judge is not shown it (see 3.1); it is used to validate the rubric and for the Oracle test.
- **Pass@1**: fraction of tasks where one run meets all criteria. **Pass@k**: at least one of k runs passes. **Pass^k**: all k runs pass (consistency). **Mean reward / mean score**: average fraction of criteria met.
- **Contamination**: the model, or your training data, has seen the evaluation items, so the score overstates ability.
- **Harbor**: the framework (from the Terminal-Bench team) that defines a task as a directory, starts the sandbox, runs the agent, runs the verifier and records the reward. **Verifier**: the code that turns an episode into a reward. **Sandbox**: an isolated container the agent works in (local Docker, Modal, Daytona).
- **ATIF**: the trajectory JSON format Harbor uses; the Archipelago grader converts it (`tests/atif.py`).

---

## 2. Dataset inventory

Sizes are from the Hugging Face file listing (sum of file sizes at the current revision; `usedStorage` is larger because it counts old revisions).

| Dataset | Access / licence | Tasks, worlds | Size (listing) | Runnable how | Use for you |
|---|---|---|---|---|---|
| `mercor/apex-agents` (v1) | Gated, auto-approve. CC-BY-4.0 + "evaluation only, no training" | 480 tasks (160 each: IB, law, consulting), 33 worlds (10/12/11), avg 14.5 tasks per world | 9.0 GB listing (20.1 GB used) | Not Harbor. Raw world zips + task JSON. Run via the Archipelago examples | Eval only |
| `mercor/apex-agents-v1.1` (rev 1.1.2) | Gated, auto-approve. Same restriction | 240 tasks (80 per domain), 31 worlds (8 IB, 12 law, 11 consulting) | 15.3 GB listing (67.6 GB used) | Harbor 0.20.0 tasks plus 2 amd64 images | Eval only; best-maintained eval |
| `mercor/apex-accounting-harbor` | Public. CC-BY-4.0. No training ban on the card ("task-format inspection, agent development, and evaluation") | 10 tasks, 1 world (law firm month-end close) | 5.0 GB, of which images 4.99 GB | Harbor 0.20.0 tasks plus 3 amd64 images | Smoke test and format study |
| `mercor/OpenWorldEngineer` | Public. Apache-2.0 plus third-party notices | 26 long engineering tasks | 2.9 GB (2.6 GB is one task) | Harbor tasks; many need H100/B300 GPUs | Not relevant |
| `mercor/APEX-v1-extended` | Public. CC-BY-4.0 + evaluation-only | 100 open dev prompts (25 each: Legal, Medicine, Consulting, Finance); 400 held-out hidden | 38 MB | CSV: prompt, rubric JSON, attached documents. Single-turn, no tools | Cheap non-agentic rubric data, eval only |
| `mercor/ACE` | Public. CC-BY-4.0 | Criteria CSVs for consumer domains (DIY, Food, Shopping, Gaming); about 210 to 750 rows each | under 1 MB | Not agentic | Not relevant |
| `mercor/ApexAgentsRecipe-ApexAgents480-EvalTraces` | Gated auto. Evaluation-only | Full traces of Qwen3.5-397B and Qwen3.6-35B, before and after RL, 3 runs each over the 480 | 22.6 GB (12 tarballs of 1 to 3 GB) | Read-only traces | Useful to study failure modes and per-task pass rates (not for training) |
| `mercor/ApexAgentsRecipe-TBench2_1-EvalTraces` | Public. MIT | Terminal-Bench 2.1 traces of the same four models | about 1,074 files | Read-only | Optional |
| Harbor registry | `external/harbor/registry.json` has no APEX or Mercor entry (checked by grep) | n/a | n/a | n/a | The Hub page `hub.harborframework.com/datasets/mercor/apex-agents-1-1` is a JS app; I could not read task listings from it (UNVERIFIED) |

### 2.1 `mercor/apex-agents` (v1, 480 tasks)

- Card: https://huggingface.co/datasets/mercor/apex-agents. The card and the file listing are readable without login. The files themselves return "Access ... is restricted" (I confirmed with an unauthenticated fetch). Access is "auto": you accept the terms in the browser and get immediately approved.
- Layout (from the listing): `tasks_and_rubrics.json` (1.1 MB, all 480 tasks and rubrics), `world_descriptions.json` (46 KB), `metadata.json`, `eval.yaml`, `world_files_zipped/world_<id>.zip` (33 zips, 8.9 GB; largest 1.68 GB), `task_files/` (222 files, 123 MB, input files for tasks), `gold_files/` (58 files, 14 MB, expert output files for file-output tasks).
- Card statistics: 480 tasks, 33 worlds, mean 4.06 binary criteria per task (range 1 to 10), 58 tasks (12.1%) require file output (IB 27, law 20, consulting 11). Average about 166 files per world.
- Environment: no image. You build the Archipelago `environment` image from source (Dockerfile in `external/archipelago/environment/Dockerfile`, base `debian:trixie-slim`, no platform pin) and populate it from the world zip at run time (`POST /data/populate`).
- Leaderboard baselines on the card (Pass@1 / mean score): Claude Opus 4.5 18.4% / 34.8%; Gemini 3 Flash 24.0% / 39.5%; GPT-5.2 23.0% / 38.7%; GPT-OSS-120B 4.7% / 14.5%; Kimi K2 Thinking 4.0% / 11.5%.

### 2.2 `mercor/apex-agents-v1.1` (240 tasks)

Card: https://huggingface.co/datasets/mercor/apex-agents-v1.1 and blog https://www.mercor.com/blog/introducing-apex-agents-1-1/ (read 2026-11-22).

What changed versus v1 (blog plus card):
- **Subset, not a superset.** 80 tasks per domain (240) were chosen out of the original pool and put through three expert audits, so each has one well-specified answer.
- **Same task names, new world IDs.** v1.1 task slugs match v1 task names (for example `world221-tr-10` is v1's `World221_TR_10`, which the blog names as an APEX-Agents task). World numbers match (221, 228, 423, 419, 135 all appear in both) but the world IDs differ (0 of 31 v1.1 world IDs are among the 33 v1 world IDs; I compared the listings). So v1.1 is a repaired and re-issued subset of v1 with edited world files. For contamination, treat v1 and v1.1 as the same benchmark. The exact subset relation is UNVERIFIED because v1's task JSON is gated.
- **Anti-"scattergunning".** Models were gaming binary rubrics by listing several candidate answers. v1.1 adds a judge that scores hedged items as zero, an explicit system-prompt instruction, and clarifying facts planted in world files (mail, spreadsheets) so a single answer is derivable.
- **New judge.** `fireworks_ai/accounts/fireworks/models/deepseek-v4p1-flash`, temperature 0.1 (card). The v1 judge was Gemini 3 Flash with low thinking (paper, section 4.2).
- **Runtime.** Harbor 0.20.0 tasks. Two shared amd64 images instead of three. The agent harness now ships in the dataset (`environment/adapter/archipelago_agent.py`, 21 KB) and runs inside the world container.
- **Scores are higher and not comparable to v1.** Blog: top model 68.6% Pass@1 on v1.1; the v1 card tops out near 24%.
- Size: `environment/apex-world/image.tar` 6.75 GB, `apex-verifier/image.tar` 0.97 GB, `worlds/` 7.4 GB (31 world seeds, each a `filesystem.tar.gz`; examples 146 MB for law-423, 1.2 GB for consulting-113), `tasks/` 64 MB across 240 task dirs, `environment/mcp_servers/` and `world-runtime/` source (so the image can be rebuilt; `rebuild_images.sh` exists, content not readable because gated).
- Tasks per world, estimated from slug names (about 220 of 240 slugs contain a world number): 2 to 12 per world, typically 6 to 11. Treat as approximate.
- File-output tasks: 34 of 240 (14.2%). IB 20, law 10, consulting 4.

### 2.3 `mercor/apex-accounting-harbor` (public)

I downloaded the manifest, registry, run script, image manifests and one full task directory (`world-9-task-4-baa13987`) to `data/samples/apex-accounting-harbor/`.

- 10 tasks, all in World 9 (Sterling, Marsh & Associates LLP, a Philadelphia boutique law firm at a December 2024 month-end close). Categories: Reconciliation, Data Entry, Variance Analysis, Schedules and Accruals.
- 89 binary criteria (mean 8.9 per task; much denser than APEX-Agents at 4.06). All 10 are graded on the agent's final console message, none on files (`manifest.json` shows `needs_snapshot: false` for all ten).
- Per-task directory layout (verified on task 4):
  - `instruction.md`: the prompt. It begins with a generic "you are in a simulated workplace exposed over MCP" preamble, then the task.
  - `task.toml`: Harbor config. `agent.timeout_sec = 11700`; `[verifier] environment_mode = "separate"` (the verifier runs in its own container, so the agent cannot touch it); judge keys forwarded via `${VAR:-}` templating; `docker_image = "apex-agent:v1"`; one MCP server `world` at `http://world:8000/mcp`.
  - `agent.json`: the loop-agent config (max_steps 500, token budget 5,000,000, per-tool timeout 60 s, LLM timeout 600 s) and system prompt.
  - `environment/docker-compose.yaml`: two services. `world` (image `apex-world:v1`) mounts the world seed read-only from `worlds/...` and the task's extra files from `./task_files`; `main` (the agent container) waits for the world's health check.
  - `environment/task_files/`: task-specific input files overlaid on the world (task 4 has one PDF, 51 KB).
  - `solution/`: the Oracle (replays the golden answer through the same verifier): `answer.txt`, `oracle.py`, `solve.sh`.
  - `tests/`: `test.sh` (entrypoint), `grade.py` (7 KB), `atif.py`, `grading_config.json` (rubric), `golden_responses.json`, `golden_reference.txt`, `Dockerfile` (`FROM apex-verifier:v1`).
  - `mercor.json`: Studio metadata including reviewer notes.
- Images, all `linux/amd64`, `docker-archive+gzip`: world 3.67 GB, agent 0.75 GB, verifier 0.57 GB; total 4.99 GB compressed. Loaded size unknown (UNVERIFIED; typically 2 to 3 times compressed).
- Judge shipped: `vertex_ai/gemini-3-flash-preview` (needs Google Cloud credentials) unless you set `GRADING_MODEL`. The leaderboard judge (DeepSeek-v4-Flash with an unreleased grading template) is not included. The card says dev-set results "should not be reported as APEX-Accounting scores".
- Not in the 480: APEX-Accounting is a separate campaign (`camp_9f0b...`, separate Studio source) and a separate domain; the 480 are IB, law and consulting. World 9 is a law-firm world, but it is a different world, built for accounting. I could not diff its files against v1 worlds (gated), so overlap is UNVERIFIED but very unlikely.

### 2.4 OpenWorldEngineer (OWE-Bench)

26 long engineering tasks (GPU kernels, CAD, forecasting, ML training). Scoring is deterministic, no LLM judge, no network, held-out test cases that are now public (card warns it is "no longer being tested on unseen cases" once public). Several tasks need an H100 or B300 (`trusted_gpu_type = "H100!"`, 850 GB storage for the chess task). Licence: Apache-2.0 with GPL-2.0 and other third-party parts. It is a frontier agent eval, not a trainable set, and it does not overlap APEX. Skip. (One curiosity: `chess-puzzle-post-training` asks an agent to post-train Qwen3-8B through a training service, which is the same shape of problem as your project from the other side.)

### 2.5 Others

- **APEX-v1-extended**: single-turn prompts with source documents and a rubric (`Rubric JSON` column, criteria like "Drafts the response in the format of a legal opinion..."). Judge Gemini 2.5 Pro with thinking on. No tools, no world. The 100 open dev tasks could be a cheap non-agentic reward practice set but are eval-licensed.
- **ACE**: web-grounded consumer criteria. Not agentic. Ignore.
- **Eval traces** (480-task traces): with Mercor's own per-run rewards, these tell you which tasks the 35B model solves at baseline, so you can pre-compute difficulty without spending money. Access is gated and evaluation-only; reading them for analysis is fine, using them as training data is not.

---

## 3. Grading in detail

### 3.1 What a verifier does, step by step

Followed in code: `data/samples/apex-accounting-harbor/tasks/world-9-task-4-baa13987/tests/{test.sh,grade.py,grading_config.json}` and `external/archipelago/grading/`.

1. Harbor runs the agent to completion, then starts a separate verifier container (`apex-verifier:v1` plus the task's `tests/`).
2. `test.sh` runs `grade.py` (`tests/test.sh`). `grade.py` reads `grading_config.json`, converts the ATIF trajectory to Archipelago's native format, converts the before and after world snapshots from tar.gz to zip, and calls the Archipelago grading runner (`python -m runner.main ...`) (`grade.py` function `run_grading`).
3. The runner computes shared helpers once: the **final answer** (the last message in the trajectory; `external/archipelago/grading/runner/helpers/final_answer/main.py`) and the **snapshot diff** (which files were created, modified, deleted between initial and final snapshots).
4. For every criterion, it runs an `output_llm` verifier: build a prompt from the task prompt, the final answer, the relevant changed artifacts and the criterion; call the judge; parse a Met / Not met answer; score 1.0 or 0.0 (`external/archipelago/grading/runner/evals/output_llm/main.py:459`, `score=1.0 if is_criteria_true else 0.0`).
5. A scoring method reduces the list of criterion scores to one number. The accounting tasks use `scoring_defn_id = "template"`, which is a plain average: `sum(scores) / len(scores)` (`runner/scoring_methods/template/main.py:19`). Other methods exist (task_score_unweighted with a capped "universal penalty", weighted sum, difficulty weighted); which one v1.1 uses is UNVERIFIED because its `grading_config.json` is gated.
6. `grade.py` writes `reward.json` (`reward` plus one score per criterion) and `reward.txt`; Harbor reads `reward`. If grading itself fails it writes `grading_error.json` and exits non-zero so the trial errors instead of scoring a false zero. The README of the grader states the rule: "A row carries a score only if it was scored" (`grading/README.md`, "Reporting a criterion you could not judge").

**Does the judge see the golden response?** For `output_llm`, no. A grep for "golden" in `evals/output_llm/` finds only the "reference artifacts" feature (golden files used as context when the criterion points at them). The expected value is written inside the criterion text, for example "(acceptable value is $29,700)". The golden response is used for the Oracle test and for validating rubrics (paper: the judge "graded all of the associated criteria correctly" on the 480 gold outputs). The judge also does not see the agent's trajectory, only the final output and file changes (paper section 4.2).

**Judge model.** v1 paper: Gemini 3 Flash, thinking low. Validated against 747 human labels over 249 criteria: accuracy 98.5%, false negative 1.9%, false positive 1.3%. Differences under 1 point should be read cautiously. v1.1: DeepSeek V4 Flash, with a scattergun-aware prompt; false negative rate 8.0% versus 5.3% for the naive grader on a 354-item holdout (blog). Accounting dev set: Gemini 3 Flash preview via Vertex by default.

**Negative criteria are switched off** in the open code (`evals/output_llm/negative_criteria.py:33`, `NEGATIVE_CRITERIA_ENABLED = False`). So no penalty rows exist in the open runner.

### 3.2 Binary or fractional?

Per criterion: binary. Per task reward: **fractional** (fraction of criteria met) for training and for the "mean score". Per-task **Pass@1** on the leaderboard is derived from the same rollouts by asking whether the fraction equals 1.0.

Evidence:
- Paper section 4.3: "Pass@1, the proportion of tasks where the agents' outputs meet all criteria... Finally, we report the mean percentage of criteria passed per task. For training, this percentage can be more informative than Pass@1 because it provides a dense signal that rewards partial progress."
- The reviewer note in `mercor.json` for task 4: "Re-ran grading ... now it sits at 50%" (two criteria, one met).
- Recipe: `reward = results.verifier_result.rewards["reward"]` (`tito_harbor_generator.py:421`): the fractional reward goes straight to the trainer, except forced zeros for context overflow (`:415-416`) and for a turn truncated at max tokens (`:442-443`).
- Eval-traces card: MeanReward 31.29% and Pass@1 16.11% for the untrained 397B; both from the same traces.

Consequence for your design: with 1 to 3 criteria per task (92 of 480 v1 tasks have one criterion and 79 have two, paper section 5.2), the fractional reward is nearly binary on many tasks anyway. With accounting's 8.9 criteria, you get a much denser signal.

### 3.3 Judge calls per rollout, and cost (estimate)

Count: one judge call per criterion. Public code path: one call in `run_grading_judge` per criterion (`output_llm/main.py:~400-425`); negative criteria off; majority voting only for the optional `occurrence_judging` mode with a GLM judge. Add JSON-parse retries (`MAX_JSON_RETRIES`). For file tasks an auxiliary "artifact selection" judge picks which files each criterion refers to (paper section 4.2), which adds up to one more call per criterion.

| Dataset | Criteria per task | Judge calls per rollout |
|---|---|---|
| APEX-Agents v1 | mean 4.06 | about 4 (final-answer tasks), about 8 (file tasks, if artifact selection runs per criterion; UNVERIFIED) |
| APEX-Agents v1.1 | mean 3.98 | same |
| APEX-Accounting dev | mean 8.9 | about 9 |

Paper check: 30,720 trajectories times 4.06 gives about 125,000 grades, which is what the paper reports.

**Cost, as an estimate with stated assumptions** (I did not look up current prices; the ranges are assumptions):
- A "flash-class" judge, assumed $0.10 to $0.50 per million input tokens and $0.40 to $3 per million output tokens.
- Final-answer tasks: judge prompt about 2 to 5k tokens (task prompt, final answer, criterion, instructions), output about 100 to 400 tokens. So about 4 calls times 3.5k = 14k input and 1.2k output tokens per rollout, about $0.002 to $0.012.
- Accounting: 9 calls, same sizes, about $0.005 to $0.03.
- File tasks: each call may carry 10k to 50k tokens of extracted file text (the grader truncates to a budget); about $0.02 to $0.20 per rollout. Mercor's grader can cache the shared deliverable prefix (`GRADING_PROMPT_CACHE_TTL` in `grading/.env.example`; Anthropic judges only).
- Rollout-count arithmetic: 100 RL steps of 16 prompts times 8 samples is 12,800 rollouts; at $0.005 to $0.03 that is roughly $65 to $400 of judge spend. Eval of 160 tasks times 3 passes is 480 rollouts, about $2 to $15. Judge cost is small next to compute only at eval scale; at RL scale it is a real line item. UNVERIFIED against actual billing.
- Separate from the judge: the agent's own token traffic. Frontier models used 0.47M to 5.3M input tokens per run on v1 (paper Table 4: Opus 4.5 467k; Gemini 3 Flash 5.3M; GPT-OSS-120B 1.6M), because the whole history is re-sent each step. This will dominate your sampling bill on Tinker. See the DECISIONS on task selection.

### 3.4 Which tasks are graded on the answer, which on files?

- v1: 422 tasks return a message to the console (graded on the final answer); 58 (12.1%) create or edit a file and are graded by diffing the before and after snapshots (paper section 5.2). By domain: IB 16.9%, law 12.5%, consulting 6.9% (card).
- v1.1: 34 of 240 (14.2%).
- Accounting dev: 0 of 10 file tasks.
- File grading needs document text extraction. The runner tries, in order: Mercor's document-cache API, direct Reducto (a paid third-party document parser; `REDUCTO_API_KEY`), then a local extractor for xlsx/pptx/docx as last resort (`runner/utils/file_extraction/factory.py:81-121`). Mercor's recipe flags such tasks `needs_snapshot: true` and requires `MERCOR_DOCUMENT_API` for them (`apex-skyrl-recipe/README.md`). The blog says file-diff tasks were "much harder to overfit" until they switched to a third-party file-diffing tool for higher-fidelity extraction. Whether local-only extraction is accurate enough is UNVERIFIED.
- Practical rule: **filter to final-answer-only tasks**. That removes the Reducto dependency, removes the weakest part of the grader, and is 88% of v1.

---

## 4. Archipelago: what each piece does

Repo: https://github.com/Mercor-Intelligence/archipelago, Apache-2.0 (`external/archipelago/LICENSE`), pinned at `e85b5051da53`. Three components, each its own Docker image (README lines 11-18).

| Piece | Path | Role |
|---|---|---|
| **Environment server** | `environment/` | A FastAPI service on port 8080 (8000 in the Harbor images). It is a "headless gateway": `/data/populate` loads a world snapshot into `/filesystem` and `/.apps_data`; `/apps` hot-swaps which MCP servers run; `/mcp/` is the single MCP endpoint the agent talks to; `/data/snapshot` returns a tar.gz of the world state (this is how "before" and "after" are captured). |
| **MCP servers** | `mcp_servers/` | `documents` (Word), `pdfs`, `spreadsheets` (Excel), `presentations` (PowerPoint), `mail`, `chat`, `calendar`, `filesystem`, `code` (Python execution sandbox), plus finance data servers `edgar_sec` and `fmp` that need external keys. Each is a stdio subprocess behind the gateway. v1.1 ships forks under `environment/mcp_servers/{excel,word,powerpoint,stirrup_code_execution,...}`. |
| **Loop agent runner** | `agents/` | Registry of agent implementations (`react_toolbelt_agent` used in the paper at up to 250 steps; `loop_agent` used by the blog; others). A runner spawns the environment, populates it, configures MCP, runs the agent (connecting to `/mcp/`), snapshots the end state, and reports. Config fields for `loop_agent`: `max_steps` 100, `timeout` 10,800 s, `tool_call_timeout` 60 s (README). |
| **Grading runner** | `grading/` | Helpers, then verifiers (LLM judge per criterion), then a scoring method. Described in section 3. |

**How a world image is built.** The Dockerfile (`environment/Dockerfile`) starts from `debian:trixie-slim`, installs Chromium, LibreOffice (Writer, Calc, Impress), Python 3.13, Node, and then runs `uv sync` per MCP server. It copies `environment/` and `mcp_servers/`. The Dockerfile contains no world data. The world is a seed (`filesystem.tar.gz`, `apps_data.tar.gz`, `mcp_config.json`, `world.json`) loaded at start. In the Harbor deliveries, one shared `apex-world` image serves every world and the seed is bind-mounted read-only (`docker-compose.yaml`: `../../../worlds/<world>:/world:ro`). Mercor's own RL setup instead pushes one image per world to ECR (`apex-skyrl-recipe/README.md`, "Worlds vs. tasks").

**arm64 or amd64?** The open Dockerfile has no platform pin and uses Debian packages that also exist for arm64, so building natively on your Mac is plausible; I could not check every Python dependency for arm64 wheels (UNVERIFIED). The prebuilt images are amd64 only. The only x86-specific text I found is in a stage-tools script for the grader image (`grading/stage_tools.sh:199`, a path under `usr/lib/x86_64-linux-gnu`), so a rebuilt grader image may also need work (UNVERIFIED). Practical conclusion: either run on an amd64 machine (Modal), or accept Rosetta/QEMU emulation locally and measure it.

**How it plugs into Harbor.** Mercor ships Harbor-format tasks. There is no adapter in the Harbor repo (`adapters/` has nothing APEX-related; registry has no entry). Each task is a standard Harbor directory plus `docker-compose.yaml` with a `world` sidecar and the reserved `main` agent service (Harbor docs: `docs-mintlify/tasks/multi-container.mdx`). `run_task.sh` checks you have exactly Harbor 0.20.0 (the repo you cloned is 0.27.0, `pyproject.toml:3`), loads images, then calls `harbor run -y -p tasks/<slug> -a <agent> -m <model> --no-delete`. For v1.1 the agent class `arco:archipelago_agent:ArchipelagoAgent` is a custom Harbor agent that runs inside the world container and talks to `localhost:8000/mcp`.

**How it plugs into Modal.** Harbor supports Modal as a sandbox; for compose-style (multi-container) tasks it uses a Docker-in-Docker strategy (`_ModalDinD`, `external/harbor/src/harbor/environments/modal.py:376`). Mercor did not use that. Their recipe subclasses Modal's environment (`EcrModalEnvironment`, `apex-skyrl-recipe/apex_agents_skyrl_recipe/ecr_modal_env.py`) so a Modal sandbox boots directly from a per-world ECR image and exposes MCP port 8000 through a Modal tunnel; the agent loop runs on the GPU nodes and calls the tunnel URL. Their Modal secret `aws-ecr-oidc` federates to an ECR-read role. To copy this you need the world image in a registry Modal can pull from. The v1.1 verifier image is already public (`public.ecr.aws/k4t1e3r5/harbor-hub@sha256:fe6b7889...`, card); the card says Harbor Hub task packages pin world images by digest on public ECR, which would avoid pushing anything yourself. I could not verify that path (UNVERIFIED).

---

## 5. Practical run plan for ONE task (read-only; nothing executed)

Pick the easiest first: `apex-accounting-harbor`, task `world-9-task-4-baa13987` (final-answer graded, 2 criteria, no extra files beyond one PDF). Then repeat with one v1.1 task.

### 5.1 On the Mac, via Harbor and Docker

Steps from the card and `run_task.sh`:
1. Install Docker Desktop and `uv`; `uv tool install harbor==0.20.0` (the scripts refuse other versions).
2. `hf download mercor/apex-accounting-harbor --repo-type dataset --local-dir apex-accounting-harbor` (no token needed, public).
3. `bash environment/load_images.sh`. It checks SHA-256 of three archives and runs `docker load`. It needs `sha256sum`; macOS ships `shasum`, so install coreutils (my read of the script; UNVERIFIED).
4. Verify the harness first: `bash run_task.sh world-9-task-4-baa13987 oracle`. The Oracle replays the golden answer through the real verifier; if this gives reward 1.0 then the world, verifier and judge are all wired correctly. This costs one judge call set and zero agent tokens.
5. Then a real agent: `bash run_task.sh <slug> <agent> <provider/model>`.

Cautions: the images are amd64, so Docker will emulate (UNVERIFIED speed; the world container starts LibreOffice and Chromium, and the healthcheck allows 300 s start plus 120 retries of 10 s). Task resources are `cpus = 2, memory_mb = 8192` for agent and verifier each; the world is a third container. On 24 GB with Docker Desktop, set the VM to at least 12 GB and run one task at a time.

### 5.2 On Modal

Two routes.
- **Mercor's route**: push the world image to a registry Modal can read (ECR, GHCR or Docker Hub), write a small Harbor environment subclass like `EcrModalEnvironment`, tunnel port 8000, run the agent loop outside the sandbox. This is the route that scales to hundreds of concurrent rollouts, and it is what the blog describes.
- **Harbor's stock route**: `harbor run -e modal` on the task directory; compose tasks use Docker-in-Docker inside the sandbox. The compose file references local tags (`apex-world:v1`), so the images must be loaded or pulled inside the sandbox (UNVERIFIED how the shipped tasks behave here).

Bridge from your policy to the agent: the Archipelago agent calls the model through LiteLLM, so it needs an OpenAI- or Anthropic-compatible endpoint. `external/tinker-cookbook/tinker_cookbook/capture/proxy/` is exactly that: an OpenAI/Anthropic-compatible proxy that renders chat to tokens and samples through Tinker. Tool-calling support depends on the renderer. This is the other report's territory; I note it because it determines whether the environment is usable at all.

### 5.3 Keys and accounts

| Need | For | Notes |
|---|---|---|
| Hugging Face account and token | v1 and v1.1 download (gated, auto-approved after accepting terms); `hf auth login` | Accounting-harbor is public, no token |
| Judge-model API key | Every grade | Accounting default needs GCP Vertex credentials; set `GRADING_MODEL` to a model for which you have a key (for example a Gemini model through `GOOGLE_API_KEY`, as the recipe README suggests; v1.1 default needs `FIREWORKS_AI_API_KEY`). Changing the judge changes the numbers |
| Agent-model key | Only when testing with a hosted model | For your RL runs the agent is your Tinker-served policy, no extra key |
| Modal token (ID and secret) | Sandboxes | `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`; plus a registry secret if images live in a private registry |
| `REDUCTO_API_KEY` | File-output tasks only | Avoid by filtering to final-answer tasks |
| `FMP_API_KEY`, `TERRAPIN_API_KEY` | A few v1 worlds' finance tools (`required_env_keys` in the recipe format) | Avoid or exclude those worlds |

### 5.4 Disk

- Accounting-harbor: 5.0 GB download. After `docker load` the three images may be roughly 10 to 15 GB on disk (UNVERIFIED), plus the Docker VM disk image. Budget 25 GB free.
- v1.1, only what one task needs: `environment/` images 7.7 GB, `tasks/` 64 MB, one world seed (146 MB to 1.2 GB), adapter. Use `hf download ... --include 'environment/*' --include 'tasks/<slug>/*' --include 'worlds/<one world>/*'`. The full repo is 15.3 GB, plus loaded images; budget 50 GB if you take everything.
- v1 (480): the world zips are 8.9 GB for all 33; take only the worlds you use.

---

## 6. Train and eval split options, with contamination and statistical power

### 6.1 How noisy is the 480-task eval?

- Mercor's own measurements (eval-traces card, 3 runs over all 480): Qwen3.5-397B untrained Pass@1 16.11% ± 1.48, mean reward 31.29% ± 1.98; trained 27.29% ± 1.04 and 43.18% ± 0.93. Qwen3.6-35B untrained 13.96% ± 1.46; trained 22.71% ± 0.83. So run-to-run standard deviation is 1 to 2 points. The blog says single-pass runs are "noisy (±1–3 points run-to-run)".
- The two big effects (+11 and +9 Pass@1) are 6 to 10 times the run-to-run standard deviation; the knob ablations (+3.9, +3.0, -1.5) are in the noise band, which is why Mercor averaged 3 passes.
- My own binomial arithmetic (single run per task, 95% confidence interval half-width, in points, for Pass@1 = p):

| Eval tasks | p = 10% | p = 20% | p = 30% |
|---|---|---|---|
| 480 | ±2.7 | ±3.6 | ±4.1 |
| 240 | ±3.8 | ±5.1 | ±5.8 |
| 160 | ±4.6 | ±6.2 | ±7.1 |
| 100 | ±5.9 | ±7.8 | ±9.0 |
| 60 | ±7.6 | ±10.1 | ±11.6 |
| 30 | ±10.7 | ±14.3 | ±16.4 |

  Mercor's bootstrapped intervals are tighter than this table (for example Opus 4.5 18.4%, [15.5, 21.3], about ±2.9) because they average 8 runs per task, which removes within-task randomness.
- **Comparing before and after on the same tasks** is a paired comparison (McNemar test). Minimum detectable improvement at 80% power, 5% significance, assuming 10 to 25% of tasks flip between runs (my assumption; the flip rate is the unknown; Mercor's data would give it):

| Tasks | flip 10% | flip 15% | flip 25% |
|---|---|---|---|
| 480 | 4.0 pts | 4.9 pts | 6.4 pts |
| 240 | 5.7 | 7.0 | 9.0 |
| 160 | 7.0 | 8.5 | 11.0 |
| 100 | 8.8 | 10.7 | 13.8 |
| 60 | 11.2 | 13.7 | 17.7 |
| 30 | 15.5 | 19.0 | 24.6 |

  Reading: a 30-task eval cannot see anything under about 15 Pass@1 points. A 100-task eval sees a 10-point change. To see a 3-point change you need about 900 to 2,200 tasks, or many repeated runs. A small replication can only claim large effects.
- Ways to buy power cheaply: use the fractional mean reward (continuous, so lower variance than Pass@1); use 3 or more passes per task; use the same tasks, seeds and judge for before and after; report a bootstrap interval over tasks.

### 6.2 The options

**Option A: train on accounting-harbor, eval on apex-agents 480.**
- Contamination: none by design (different campaign, domain and world). The distribution shift is large (accounting versus IB, law, consulting), which is a feature for the claim "generalizes" and a bug for the claim "improves the benchmark".
- Power: training on 10 tasks of 1 world will overfit. It is a useful overfitting test (Mercor's Step 3 overfits 32 tasks: "if you cannot overfit a handful of tasks, an end-to-end run has no chance"), not a training set. Eval on 480 tasks has good power but costs 480 rollouts per pass, expensive for a small model that runs long.
- Licence: the accounting card does not forbid training. Using the 480 only to evaluate is exactly the intended use. This is the only licence-clean combination among public data.

**Option B: split the 480 by world and train on part of it.**
- Contamination: if you split by task, tasks in the same world share files, conventions and often answers, so train and test leak. By world there is no file overlap. But the 33 worlds are only 10 to 12 per domain, and per-world sizes vary a lot (v1 average 14.5; v1.1 about 2 to 12). A 70/30 split leaves about 10 test worlds, around 140 tasks: ±6 points at p = 20%.
- Licence: training on it is forbidden by the card. Also, Mercor's blog publishes results on the full public 480 as the held-out set; if you train on part of it your numbers are no longer comparable to theirs.
- Verdict: technically reasonable, licence-wise not defensible in an interview or a public post.

**Option C: use v1.1.**
- 240 tasks, cleaner rubrics, better-specified answers (less noise in the reward, which matters for RL), but still eval-only, and about half the tasks. Rewards are higher and judge differs, so v1.1 numbers cannot be compared to the blog's v1 numbers.
- Contamination relative to v1: effectively total overlap (same task names). Never train on v1 and eval on v1.1 or the reverse.
- Cost: 15.3 GB plus 7.7 GB images, amd64 images, harness runs inside the world container.

**Option D (not in the brief): build or find a small private training set.** Mercor's recipe repo documents the exact task-directory format (`apex-skyrl-recipe/README.md` lines 49-75: `instruction.md`, `task.toml`, `archipelago.json`, `tests/verifiers.json`, `golden_responses.json`). Writing 30 to 100 tasks in that format over a handful of worlds (or reusing the accounting world, writing more tasks over its 90 files) gives you a licence-clean train set and keeps APEX 480/240 as the held-out eval. Cost is your time plus judge calls; risk is rubric quality (Mercor's tasks cost experts hours each).

**Option E: train on accounting-harbor's world but with new tasks you write.** A variant of D that reuses the shipped world, verifier and images and only adds `instruction.md` plus a rubric per task. Probably the cheapest realistic training set, but all tasks share one world, so you can only claim "within one company".

---

## 7. DECISIONS

Each block: Decision, Options, What Mercor did (with evidence), Tool default, How practitioners decide, Recommendation for you, One-line interview answer.

### D1. Which dataset do I train on, which do I evaluate on?

- **Options:** (a) accounting-harbor (10 tasks); (b) APEX-Agents v1 480; (c) v1.1 240; (d) tasks you write; (e) a different public source with a verifier (code or math), keeping APEX as eval only.
- **What Mercor did:** trained on 1,928 private OTS tasks (consulting, IB, law) "same shape as the public benchmark, but none of their worlds or prompts appear in it, so there is no contamination" (blog, Background); evaluated on the public 480 (blog Figure 1). The recipe cannot ship the data "due to license issues" (`apex-skyrl-recipe/README.md:49`).
- **Tool default:** the recipe's dataset loader expects a Hugging Face dataset of Harbor task directories as parquet (`path`, `task_binary`) (`README.md`, "Data format").
- **How practitioners decide:** train and eval must come from the same task family but disjoint worlds, authored independently, and the eval must be frozen before training. The licence of the eval set matters as much as the statistics.
- **Recommendation:** train on a small set you can legally use (D or E, 30 to 60 tasks in the Archipelago format), use accounting-harbor's 10 tasks as the overfitting smoke test, and treat APEX v1.1 final-answer tasks (about 200) or v1's as eval only. If you cannot build tasks, say plainly that the replication is of the pipeline and the eval protocol, not of the headline gain.
- **Interview line:** "The public APEX data is licensed for evaluation only, so I trained on tasks I could legally use and kept the public benchmark purely as the held-out test, which is also how Mercor ran it."

### D2. Train and eval split rule

- **Options:** random by task; by world; by domain; by time.
- **What Mercor did:** the strongest possible split: train and test come from different worlds and different authors' prompts (blog, "none of their worlds or prompts appear in it"). Evidence of the leakage mechanism: tasks in a world share about 160 files and conventions (card).
- **Tool default:** SkyRL and Harbor have no split logic; the dataset is whatever list of task directories you hand them.
- **How practitioners decide:** split at the unit that shares hidden information. Here the world is that unit. A by-task split inflates eval by letting the model learn world-specific facts.
- **Recommendation:** split by world, never by task. If you write your own tasks, put at least 2 or 3 whole worlds aside as dev and keep the public benchmark as test. Freeze the eval list (and the judge, harness settings and seeds) before training.
- **Interview line:** "I split by world rather than by task because tasks in the same company share files and facts, so a task-level split leaks answers."

### D3. World-level split specifics

- **Options:** (a) k whole worlds for test; (b) hold out by domain; (c) leave-one-world-out cross-validation.
- **What Mercor did:** worlds disjoint across train and test by construction (OTS vs benchmark); evaluated on all 33 public worlds. No cross-validation (a 397B run is too expensive).
- **Tool default:** none.
- **How practitioners decide:** with few worlds, variance across worlds dominates; report a per-world breakdown and bootstrap over worlds, not only over tasks.
- **Recommendation:** with 31 to 33 public worlds averaging 8 to 14 tasks, an eval of 8 to 10 worlds (80 to 140 tasks) is the smallest set that can show a 10-point effect. Bootstrap over worlds as the resampling unit (it gives wider and more honest intervals than resampling tasks).
- **Interview line:** "Tasks in a world are correlated, so I resample worlds, not tasks, when I put error bars on the eval."

### D4. Reward shape: fractional or all-or-nothing

- **Options:** (a) fraction of criteria met (dense); (b) 1 only if all criteria met (sparse, matches Pass@1); (c) fractional plus a bonus for full pass; (d) shaped with length penalty.
- **What Mercor did:** fractional (`rewards["reward"]` goes straight to the trainer, `tito_harbor_generator.py:421`), with forced 0 for context overflow and truncated turns (`:415`, `:442`). They tried an adaptive length penalty: "neutral-to-negative at every setting" (blog Step 4). Paper: the percentage "can be more informative than Pass@1 because it provides a dense signal".
- **Tool default:** SkyRL takes any float per trajectory and normalizes within a group of rollouts for the same prompt. Its logged `pass_at_n` counts `reward > 0` (`utils.py:252`), which does not equal Mercor's Pass@1.
- **How practitioners decide:** use dense reward when the policy's success rate is under about 15%, because all-or-nothing gives zero variance on most prompts and the gradient vanishes; switch to or add binary when the model is strong. Always keep a binary metric for reporting.
- **Recommendation:** fractional reward for training, report both mean reward and Pass@1 (all criteria met) for eval. Log the zero-variance fraction (prompts where all rollouts get the same reward) every step; if above about 60% your batch carries little signal. With accounting-style rubrics (8.9 criteria), fractional is clearly better. With 1-criterion tasks, it is identical to binary.
- **Interview line:** "I train on the fraction of rubric items met because a 14%-success model gives mostly zero signal under all-or-nothing, and I report Pass@1 separately because that is what the benchmark publishes."

### D5. Judge model for training and for eval

- **Options:** the benchmark's judge (Gemini 3 Flash for v1; DeepSeek V4 Flash for v1.1; Gemini 3 Flash preview for accounting); a cheaper or open judge; the policy itself.
- **What Mercor did:** the recipe README says the judge is `GRADING_MODEL`, default a Gemini model via `GOOGLE_API_KEY` (`README.md:108-109`); they round-robin across several judge keys and retry with backoff because "RL at 800+ concurrent rollouts hits rate limits hard" (blog 1.1). Judge accuracy was measured against humans (98.5% in the paper) and re-tuned with GEPA prompt optimization for v1.1 (blog).
- **Tool default:** Archipelago reads `grading_settings.llm_judge_model`, overridden by `GRADING_MODEL` (`grade.py: judge_settings`).
- **How practitioners decide:** the judge must be stronger than the policy on the narrow task of checking a criterion, stable (temperature 0 to 0.1) and cheap enough for the call volume. Never change the judge between a "before" and "after" eval. A learned policy can exploit judge quirks (v1's "scattergunning" is the real example), so audit high-reward traces by hand.
- **Recommendation:** use one fixed judge for everything. For comparability with published numbers use the benchmark's own judge for eval (Gemini 3 Flash for v1, DeepSeek V4 Flash for v1.1). For training you may use the same judge to avoid distribution mismatch; its cost at your scale is tens of dollars (section 3.3, estimate). Spot-check 20 judged rollouts yourself before training and again after. Pin the exact model string in your run config.
- **Interview line:** "I fixed one judge for the whole project, pinned it, hand-checked a sample of its verdicts, and watched for reward hacking like hedged answers, because the policy will find any gap in the judge."

### D6. Filtering tasks by baseline pass rate

- **Options:** train on everything; drop tasks with 0% baseline success; keep only tasks with non-zero reward variance; also drop 100%-solved tasks.
- **What Mercor did:** for the overfitting run, "a 32-task subset (each with non-zero reward variance during offline eval)" (blog Step 3). For the main runs the blog does not state a filter on the 1,928 (UNVERIFIED in the text I have; the saved blog ends at Step 4, so Steps 5 and 6 may say more). They also used the context-nudge to avoid zeroing whole batches of over-long rollouts (blog: "fewer rollouts blow the context, so fewer get zeroed across the board, hence more usable signal per batch").
- **Tool default:** none. SkyRL's group-normalized advantage gives zero gradient for a prompt where all rollouts have the same reward.
- **How practitioners decide:** compute pass rate with k samples per prompt at the starting policy; drop prompts at 0 and 100%; keep a mix so the average batch has non-trivial variance (this is the idea in DAPO's dynamic sampling).
- **Recommendation:** run your base model k = 4 on every candidate training task once (this is also your "environment error rate" check), keep tasks with 0 < mean reward < 1 in at least one rollout, and record the kept list as an artifact. With a small model on tasks where frontier models score 15 to 25% Pass@1, expect many zero-reward tasks, so filtering matters more for you than for Mercor. Do it on train tasks only, never on the eval set (that would be tuning the test).
- **Interview line:** "Group-relative advantages are zero when every rollout for a prompt gets the same reward, so I measured baseline pass rates and kept only prompts that can produce a gradient."

### D7. Which domains

- **Options:** accounting only; one of IB, law, consulting; all three.
- **What Mercor did:** all three (management consulting, IB, corporate law), with different gains: "The 35B gains most in corporate law; the 397B gains most in management consulting" (blog Figure 2). Baselines differ by domain (Opus 4.5 Pass@1: IB 21.6, consulting 13.2, law 20.2; card).
- **Tool default:** n/a.
- **How practitioners decide:** pick the domain where (a) most tasks are final-answer graded, (b) the rubric is concrete and checkable (numbers, named clauses), (c) baseline is non-zero for your model, (d) the tools needed are few.
- **Recommendation:** per the card statistics, IB has the highest share of file-output tasks (16.9%) and lowest criteria per task (2.93, nearly binary), consulting has the fewest file tasks (6.9%) and 4.68 criteria, and law has long documents (2.4 expert-hours per task). For a final-answer-only, dense-reward replication, consulting final-answer tasks are the best fit on paper; accounting is best for an early debugging loop because its 8.9 criteria give the densest signal. Decide after you read 10 traces per domain; I have not read the v1 tasks (gated).
- **Interview line:** "I chose the domain by how checkable the rubric is and what share of tasks avoid file grading, not by which has the best headline score."

### D8. Whether to include file-output tasks

- **Options:** final-answer only; all tasks; file tasks later.
- **What Mercor did:** included both. Found file-diff graded tasks "much harder to overfit" and fixed it by changing the extraction tool (blog Step 3). Recipe carries `needs_snapshot` and a document-parse API for them.
- **Tool default:** Archipelago supports both (`FileTypeCategory.FINAL_ANSWER_ONLY` versus file categories, `artifact_filters.py`).
- **How practitioners decide:** remove everything from the reward path you cannot audit. File grading adds a paid parser, snapshot machinery and a known failure mode.
- **Recommendation:** final-answer only. About 88% of v1, 86% of v1.1 and 100% of accounting remain.
- **Interview line:** "Mercor found their file-diff grading was the thing that blocked learning, so I removed it from the reward path and kept tasks graded on the final message."

### D9. Eval subset size and number of passes

- **Options:** all 480 (or 240); about 100; about 30; k passes each.
- **What Mercor did:** 480 tasks, 3 passes per arm for ablations (Table 1 caption).
- **Tool default:** SkyRL's eval config has `eval_n_samples_per_prompt`.
- **How practitioners decide:** pick n so the confidence interval is smaller than the effect you want to claim, then spend leftover budget on passes.
- **Recommendation:** see the tables in 6.1. Eval-only budget guidance: about 100 final-answer tasks from at least 8 worlds, 3 passes, same judge, same harness settings, paired comparison against the untrained model on identical tasks. That detects about 9 to 11 points. A claim of "+3 points" is not supportable at that size; say "+X, interval [a, b]" instead.
- **Interview line:** "With 100 tasks the interval is roughly ±8 points, so I only claim effects larger than that and report the interval alongside the point estimate."

---

## 8. What I could not verify

- Contents of v1 and v1.1 files (gated): task JSON, rubrics, `manifest.json`, `registry.json`, Dockerfiles, v1.1 `grading_config.json` and its scoring method.
- Whether v1.1's 240 tasks are exactly a subset of v1's 480 (names and world numbers indicate yes).
- Loaded image sizes, arm64 emulation speed and stability, whether the Archipelago environment builds on arm64.
- The Harbor Hub route (public-ECR digest images) and how shipped compose tasks behave on Modal without a private registry.
- Real judge prices and per-call token counts; all cost numbers are labeled estimates.
- Steps 5 and 6 of the blog (the saved copy `reports/00_blog_mercor.md` ends partway through Step 4); anything on task filtering or the 1,928-task selection there is missing from this report.
- Whether any base model (Qwen, etc.) saw the public APEX data during pre-training. The v1 card has no canary string (OWE has one); contamination of base models cannot be ruled out.

## 9. Sources

- Cards and listings read via the public API: `https://huggingface.co/api/datasets/mercor/{apex-agents,apex-agents-v1.1,apex-accounting-harbor,OpenWorldEngineer,ACE,APEX-v1-extended,ApexAgentsRecipe-ApexAgents480-EvalTraces}` and `/resolve/main/README.md`. Saved in `data/samples/<dataset>/` (README.md, `_tree.json`; accounting also has the manifest, run script and task 4).
- Mercor blog, APEX-Agents 1.1: https://www.mercor.com/blog/introducing-apex-agents-1-1/
- Paper, APEX-Agents: https://arxiv.org/abs/2601.14242 (sections 4.1 to 5.2, Table 4; PDF read locally, text extracted to the scratchpad).
- Saved Mercor RL blog: `reports/00_blog_mercor.md`.
- Code: `external/archipelago/README.md`, `grading/README.md`, `grading/runner/scoring_methods/template/main.py`, `grading/runner/evals/output_llm/main.py`, `grading/runner/utils/file_extraction/factory.py`, `environment/Dockerfile`; `external/apex-skyrl-recipe/README.md`, `apex_agents_skyrl_recipe/tito_harbor_generator.py`, `ecr_modal_env.py`, `harbor_trial_config/archipelago_tito.yaml`; `external/skyrl/skyrl/train/generators/utils.py`; `external/harbor/src/harbor/environments/modal.py`, `docs-mintlify/tasks/multi-container.mdx`; `external/tinker-cookbook/tinker_cookbook/capture/proxy/README.md`.

---

# ADDENDUM (2026-11-22): grading internals, grading failures, per-task metadata

All paths below are under `external/archipelago/grading/runner/` unless stated. Everything here was read from code; nothing was executed.

## 10. Grading internals, small decisions

### 10.1 Separate call per criterion, or all at once?

**Separate.** Each rubric item is its own verifier row (`verifiers.json` is a list), and the runner fans them out with `asyncio.gather(return_exceptions=True)` (`main.py:333`). Each `output_llm` verifier makes its own judge call through `run_grading_judge` (`evals/output_llm/utils/services/grading_judge.py:24`). The code comment in `utils/prompts.py` (above `GRADING_XML_USER_PROMPT_PREFIX`) says so directly: "A grading run issues one call per criterion, so a 118-criterion task re-sends this identical PREFIX 118 times". The paper agrees ("each criterion graded independently"). Criteria cannot influence each other unless a verifier declares `verifier_dependencies`, which the APEX rubrics do not use (`verifier_dependencies: null` in `grading_config.json`).

### 10.2 Judge prompt structure

Judge input is structured output: schema `GradingResponseSchema {rationale: str, is_criteria_true: bool}` (`utils/prompts.py`, top). Note the order: rationale first, verdict second, so the judge writes its reasoning before committing.

System prompt (`GRADING_SYSTEM_PROMPT`, `utils/prompts.py:~426`) is assembled from:
1. `_GRADING_SYSTEM_BASE` (`:400`): "You are an expert evaluator grading an AI agent's work... Be precise, evidence-based, and objective", plus `<GRADING_PRINCIPLES>` ("Focus on what the criterion specifically asks - nothing more, nothing less") and `<ARTIFACT_RULES>` (only content inside `<ARTIFACT>` tags is evidence; the agent's claim "I updated the file" is not evidence; spreadsheet cells show computed values and formulas are listed in a separate block).
2. `STRICT_CRITERION_MATCHING`: every specific detail must be exactly verified; "correct answer with wrong explanation is a FAIL"; conjunctive requirements ("X AND Y") need each part; if the criterion names a file, only that file counts.
3. `TOLERANCE_NOTES`: formatting differences are fine ($153.5 equals $153.50); values that round to the criterion's precision pass ($2.07B meets "$2.1bn"); .xls and .xlsx are treated as the same.
4. A rationale format (Assessment: criterion requirement, evidence, conclusion; "under 300-400 words") and the JSON output spec.
5. Optionally `SCATTERGUNNING_GUARD` (`:419`), appended only when the world's eval config sets `scattergunning_guard: true` (`main.py:354-355`). It says hedging between candidates fails the criterion even if the right answer is among them, unless the prompt asked for multiple scenarios. This is the v1.1 anti-hedging mechanism, and it is a per-world switch, not global. Whether the v1.1 tasks set it is UNVERIFIED (gated config).

User prompt (`GRADING_XML_USER_PROMPT_*`, `:631-660`; simpler variants at `:571`/`:588`): `<ORIGINAL_TASK>` (the task prompt), optional `<REFERENCE>` artifacts, `<ARTIFACT_STRUCTURE>` explanation, `<AGENT_OUTPUT>` (final answer plus changed files), an `EVALUATION_SCOPE` line, then `<VERIFICATION_CRITERIA>` containing the one criterion, then a `<REMINDER>`. The prompt is split so everything above the criterion is a shared prefix that can be prompt-cached across criteria.

An `EVALUATION_SCOPE` line tells the judge what counts, chosen from the criterion's "grading target" (`expected_file_type`): final answer only; files only (final text ignored); or both (`EVAL_SCOPE_*` constants, `:50-70`). So a criterion tagged "Final Answer Only" never sees files, and a file-tagged criterion never sees the console message. If the tag is wrong, the criterion is graded on the wrong evidence. That is a source of label noise you cannot fix from outside.

Truncation: prompt allocation uses 90% of the judge's context window (`evals/output_llm/utils/context_allocation.py:22`); over-long artifacts are truncated and marked `(TRUNCATED)`, with a note telling the judge to judge only what it sees.

### 10.3 Judge temperature and sampling

The grader code sets no temperature of its own for the normal path. It passes whatever `grading_settings.llm_judge_extra_args` contains (`main.py:130`, `call_llm(extra_args=...)`). Values seen:
- Accounting dev set: `llm_judge_extra_args: null` (`grading_config.json`), so the provider default applies for `vertex_ai/gemini-3-flash-preview`. That is not deterministic.
- v1.1: `temperature 0.1` (card), model `deepseek-v4p1-flash`.
- v1 paper: Gemini 3 Flash with thinking set to low (paper 4.2); the temperature is not stated in the text I extracted (UNVERIFIED).
- Only the optional `occurrence_judging` mode forces `temperature 0` (`main.py:361-362`) and takes a 5-vote majority (`JUDGE_MAJORITY_VOTES = 5`, `utils/shared.py:20`). That mode requires a GLM 5.3 Flash judge (`main.py:~133`) and is not what APEX uses.

Consequence: the same output can get a different verdict on re-grading. Measure judge repeatability yourself: re-grade 50 stored rollouts twice and count flips.

### 10.4 Weights

Each criterion carries `verifier_values.is_primary_objective` (true/false) in the rubric. The scoring method decides whether weights matter. The one APEX accounting uses (`template`) ignores them: plain mean (`scoring_methods/template/main.py:19-39`). Other methods in the same folder do use weights (`task_score_weighted_sum`, `difficulty_weighted_average`; the weight lookup order is `numerical_weight`, then `weight`, then 1.0, `scoring_methods/utils.py:22-92`; the README example uses a primary-objective scale factor of 2.0 for `task_score_unweighted_and_universal_penalty`). For APEX v1 and v1.1, which method is configured is UNVERIFIED (gated). The paper's definition ("mean percentage of criteria passed per task", Pass@1 = all criteria) implies an unweighted mean. In the accounting task I read, task 4 has one `is_primary_objective: true` and one false, yet reward 0.5 for one-of-two met, consistent with the unweighted mean.

### 10.5 Negative or penalty criteria

- Per-criterion "negative_criteria" field exists in the README schema ("The agent deleted or corrupted existing data files"), but the flag `NEGATIVE_CRITERIA_ENABLED = False` (`evals/output_llm/negative_criteria.py:33`) turns it off, so it is never read in this code (`main.py:83-85`). If the positive criterion fails and a negative one exists (not the case here), the code would call a second judge for a possible negative score (`main.py:466-488`).
- "Universal" verifiers (world-level, no `task_id`) produce penalties capped by `universal_penalty_cap` (default 0.2) in `task_score_unweighted` (`scoring_methods/task_score_unweighted/main.py`). The APEX rubrics I read contain only task-level verifiers, so no universal penalty applies (v1.1 UNVERIFIED).
- Paper: unwanted file deletions are counted as an analysis metric (36 of 30,720 trajectories) but are not part of the score.
- Net: no penalty channel for "bad behavior" in the open reward. Hedging (scattergunning) and other hacks are only handled by the judge prompt in v1.1.

### 10.6 Aggregation to reward: all-pass, fraction, threshold

- Criterion verdict: 1.0 or 0.0 (`output_llm/main.py:459`).
- Task reward: mean of criterion scores for the accounting set (`template`).
- No threshold anywhere in the grader. "Pass" is defined only when reporting: reward equal to 1.0 (eval-traces card). The benchmark never binarizes at, say, 0.5.
- Clamping: `final_score_floor/ceiling` exist in some scoring configs (README example 0.0 to 1.0); irrelevant for a plain mean.

### 10.7 How xlsx, docx and pptx reach the judge

Pipeline for file-output tasks:
1. **Snapshots.** The environment streams tar.gz of `/filesystem` and `/.apps_data` before and after (`environment` `/data/snapshot`). `grade.py` zips them.
2. **Diff helper** (`helpers/snapshot_diff/main.py`). Compares initial and final, classifies each file as created, modified, deleted, or unchanged. For text it builds a plain `difflib` unified diff (`:169-215`, with a 50 MB cap, `_MAX_TEXT_DIFF_BYTES`). For tabular files it renders row-level diffs (`_render_tabular_diff`, `:229`). Formula text is carried in a separate block (`_carry_formula_block`, `:296`).
3. **Extraction to text.** Order in `utils/file_extraction/factory.py:81-121`: (1) Mercor's document cache API (needs `MERCOR_DOCUMENT_API` and key); (2) direct Reducto (a commercial document parsing API; `REDUCTO_API_KEY`) for layout-aware text, tables and images; (3) the local extractor (`methods/local_extractor.py`): openpyxl for xlsx (recalculating formulas through LibreOffice when no cached value exists, optional chart extraction by converting to PDF), python-docx for docx (it also reads tracked changes and comments), python-pptx for pptx, pypdf for PDF. Its own docstring calls it the "offline last-resort tier... text-only, no OCR or layout".
4. **Prompt.** Selected artifacts go into `<ARTIFACT>` blocks (changes plus optionally unchanged files, capped at 50 unchanged files, `SNAPSHOT_DIFF_MAX_UNCHANGED_FILES`), with embedded charts and images as screenshots when the judge model supports images. A small auxiliary judge picks which artifacts each criterion needs (`ArtifactSelectionResponseSchema`, `prompts.py:734`).

On "the third-party file-diffing tool" in the blog: the blog does not name it. The code points to Reducto (parsing) and a snapshot differ that is partly built in-house; I cannot tell which of them the blog means (UNVERIFIED). What is certain is that without Reducto or Mercor's cache you fall to the local extractor, which has no layout and is the tier Mercor moved away from.

### 10.8 Retries inside the judge call

- Network layer: `call_llm` is wrapped in `@with_retry(max_retries=5, base_backoff=5, jitter=5)` on rate limits, timeouts, service unavailable, connection, internal server, bad gateway and bad request errors; it never retries a context-window overflow (`utils/llm.py:1266-1281`). SDK-level retries are forced to zero so only this layer retries (`:1315`).
- Content layer: `run_grading_judge` retries up to `MAX_JSON_RETRIES = 10` times when the reply is empty, truncated, or not valid JSON; after a truncation it re-asks with a "keep the rationale under 150 words" nudge (`grading_judge.py:17-22`, `:36-93`).
- Judge timeout per call: 3600 s (`LLM_JUDGE_TIMEOUT`, `utils/shared.py:16`).
- Worst case per criterion: 5 network tries inside each of up to 10 JSON tries. That is how a single stuck judge can hold a rollout for a very long time; set your own wall-clock cap.

## 11. What happens to the reward when grading itself fails

Three layers, each with a different answer.

**Layer 1: inside the grader (Archipelago).** If a judge call finally fails, `llm_judge_eval` re-raises as `ValueError("LLM grading failed: ...")` (`output_llm/main.py:495-497`). The runner catches it per verifier and stores a row with `status=ERROR`, `score=0.0` as a placeholder, flagged `verifier_crashed` (`main.py:_errored_result`, `:345-366`; the comment says "Placeholder. status=ERROR is the signal; never read this number"). Siblings keep their verdicts. Then the scoring method runs: `template` (and `task_score_unweighted`) **raise** if any row is ERROR (`template/main.py:21-27`; `task_score_unweighted/main.py:46-52`). The run is then `GradingRunStatus.ERROR` with `final_score=None` and the partial verdicts saved (`main.py:756-775`). So: a failed criterion is not a zero; it voids the whole task grade. (Some other scoring methods exclude errored rows and average the rest; the code comment calls that out as a bug risk and tags crashes separately, `main.py:240-247`.)
Exceptions: "no deliverable at all" is a real zero (marked), and a world can list causes in `ungradeable_soft_causes` to score them 0.0 instead of voiding (`grading/README.md`, "Fatal by default"). The default list is empty.

**Layer 2: `grade.py` (Harbor verifier script).** `final_score is None` raises `GradingError`; every failure writes `grading_error.json` and exits 1 (`tests/grade.py: main, write_rewards`). A malformed or missing snapshot on a file-graded task also raises instead of grading as "agent changed nothing" (`snapshot_zip`, uses `/tests/needs_snapshot`). Comment in `test.sh`: "Grading failure ERRORS the trial; exiting 0 here would score it 0.0."

**Layer 3: Harbor and the trainer.**
- Harbor classifies the exception. Missing, empty or unparsable reward file (`RewardFileNotFoundError`, `RewardFileEmptyError`, `VerifierOutputParseError`) and `VerifierTimeoutError` are `should_retry=False, should_grade=True, has_valid_reward=False` (`external/harbor/src/harbor/models/trial/error_policy.py:71-82`). So Harbor does not rerun these trials and marks the reward as not valid. Judge-API-class errors raised by the agent side are retried (`:52-69`). Agent timeouts, context overflow and output overflow count as valid rewards (`:100-108`): the grader still runs on whatever the agent left, so these get a real fractional score. The card for v1.1 confirms the leaderboard semantics: "A trial with no numeric reward is a grading error, not a score of 0."
- Mercor's SkyRL generator: if there is no `verifier_result` it logs a failure and retries the whole trial, up to `MAX_NUM_RETRIES_PER_TRIAL = 2` (`tito_harbor_generator.py:53, 351, 410-411`). If all attempts fail it returns a placeholder with `reward=0`, `loss_mask=[0]`, `stop_reason="error"` (`:~455-475`): reward zero but **masked out of the loss**, so it does not teach anything. Then a second pass masks more: if any rollout in a group is an error the entire prompt group is zeroed and masked (`:~619-624`, "any error mask whole instance (strict)"); if 2 or more rollouts in a group time out (`timeout_mask_instance_threshold`, default 2, `:591`), the group is masked; with fewer timeouts only those rollouts are masked.
- Separately, two agent-side outcomes are trained on as real zeros (not masked): context-length overflow (`reward = 0`, `:415-416`) and a turn cut off at max tokens (`stop_reason="length"`, `:442-443`).
- So the blog's advice "Do not rely on 'masking errors during RL' too much" matters: Mercor's own code masks whole groups on one error, which silently shrinks the batch and biases it toward prompts that rarely error.

The upshot for your decisions: **mask, do not zero.** A judge outage scored as 0 trains the policy that correct answers are wrong.

## 12. Per-task metadata useful for filtering and curriculum

What is available, by dataset, and where it lives. "(visible)" means I read it; "(gated)" means the field is documented but the file needs login.

| Field | APEX-Accounting dev (visible) | APEX-Agents v1 / v1.1 | Notes |
|---|---|---|---|
| Domain | `task.toml [metadata] domain = "Accounting"` | card: IB, Law, Consulting; slug and world name carry it (`investment-banking-world-221-...`) | Cheap to filter |
| World id | `world_id`, `world_slug` (`task.toml`, `manifest.json`) | `world_id`; recipe `archipelago.json` has `world_id`, `world_short_name` | Use as split key (D2) |
| Task id and name | `task_id`, `task_name` ("World 9 - Task 4") | task name like `World221_TR_10` encodes world number, author initials, index | Authors (initials) is a free grouping key |
| Number of criteria | `grading_config.json` verifier list length (mean 8.9) | `tasks_and_rubrics.json` rubric length, 1 to 10 (v1.1: up to 11) (gated) | Easy to compute |
| Expected output type | `task.toml expected_output = "message_in_console"` | card: 58 of 480 (v1) and 34 of 240 (v1.1) are file outputs; recipe `needs_snapshot` flag; per-criterion `expected_file_type` | Filter file tasks with `needs_snapshot` |
| Input files | `manifest.json has_input_files` (8 of 10 true) | v1.1: 63 of 240 tasks have input files (card) | Input files are overlays under `environment/task_files/` |
| Golden files | `has_golden_files` in manifest | `gold_files/` (58 files, v1) | |
| Required API keys | `required_env_keys` (empty) | recipe `required_env_keys` e.g. `FMP_API_KEY` | Exclude tasks needing keys |
| Task category and topic | `custom_fields`: category ("Data Entry"), topic ("Revenue / contingency") in `mercor.json` | tags and workflow info in `tasks_and_rubrics.json` (gated) | Useful for balanced sampling |
| Estimated difficulty | `custom_fields.field_ed_expected_difficulty_001 = "Moderate"` | not stated in the visible parts | Human label, not measured |
| Estimated expert hours | `custom_fields...c70bed... = 1.5` (my reading of the column; unlabeled) | card: "Avg est. hours" per domain (IB 1.36, law 2.40, consulting 1.69) | Task-level hours exist per task (gated) |
| Calibration note | `custom_fields...6908b3...`: "Yes both trajectories were run on the most recent prompt and score below 70%" | not visible | Shows tasks were screened so reference model runs scored under 70% (a ceiling filter, not a floor) |
| Review status | `task_status_defn.status_name = "Approved"`, `review_cycle_count`, `version = 15`, reviewer notes | v1.1 card: "expert review clarified 36 prompts and corrected rubrics and gold outputs" | `version` is a proxy for how often a task was fixed |
| Baseline pass rate | none shipped | per-task reward only inside the eval-traces dataset (gated; 3 runs each for 4 model configs) | The only public source of per-task difficulty |

Three honest limits:
1. There is **no per-task pass-rate field** in any shipped task directory. The nearest public source is the 480-task eval-traces dataset (12 tarballs of 1 to 3 GB; each trial has `result.json` with the reward). You can derive per-task pass rates for Qwen3.6-35B at baseline from it without spending anything. Those are for tasks in the 480, which you will use as eval, so use them only to understand difficulty, never to select training tasks.
2. `field_c70bed...` and the other hashed custom-field names are unlabeled in `mercor.json`; I inferred meanings from values (confidence moderate). Do not build a filter on them without checking against 5 tasks.
3. v1 and v1.1 metadata beyond the cards is gated; this table's right column is from the cards, paper and recipe README, not from the task files.

## 13. Additional DECISIONS (from this addendum)

### D10. How to treat a grading failure (judge outage, malformed output)

- **Options:** (a) reward 0; (b) retry the grade only; (c) retry the whole rollout; (d) mask the rollout out of the loss; (e) mask the whole prompt group.
- **What Mercor did:** the grader voids the task on any crashed criterion (`template/main.py:21-27`); Harbor treats missing or unparsable reward as non-retryable and invalid (`error_policy.py:71-82`); the recipe retries the whole trial up to 2 times, then returns reward 0 with loss mask 0, and masks the entire prompt group if any rollout in it errored (`tito_harbor_generator.py:53, 351, 619-624`). Agent-side context overflow and truncation are trained as zeros (`:415, :442`). The blog warns against relying on masking.
- **Tool default:** judge retries are built in (5 network tries, 10 JSON tries, section 10.8); beyond that, the trial errors.
- **How practitioners decide:** a failure that is not the model's fault must not enter the reward as a zero; but masking too much biases the batch. Track the rate and fix the cause.
- **Recommendation:** never score grader errors as 0. Mask them and log the error rate per step; if it exceeds about 2 to 3% stop and fix infrastructure (Mercor's own advice: run the whole training set at target concurrency first and drive the non-model error rate near zero). Re-grade (rerun only the verifier on the stored final answer) before re-running the rollout; re-running a 100-step rollout to fix a 20-second judge failure wastes most of your sampling budget. Prefer masking only the single rollout over the whole group unless the group is too small to normalize. Treat context overflow and max-token truncation as real zeros, as Mercor does, since the model caused them.
- **Interview line:** "A grading failure isn't the policy's fault, so I mask it instead of scoring it zero, I re-grade before I re-roll, and I alarm if the error rate passes two or three percent."

### D11. Judge determinism: temperature and repeated judging

- **Options:** provider default; temperature 0 to 0.1; majority vote of 5; larger judge.
- **What Mercor did:** v1.1 uses 0.1; accounting dev ships with no setting (provider default); an optional 5-vote mode exists but is for a different judge model (`utils/shared.py:20`, `main.py:~133`).
- **Tool default:** whatever `llm_judge_extra_args` holds, else the provider's default.
- **How practitioners decide:** low temperature for a verdict, because judge noise adds directly to reward noise; majority voting only if the measured flip rate is high, because it multiplies cost.
- **Recommendation:** pin temperature to 0 or the lowest the provider allows via `GRADING_MODEL` plus extra args. Before training, regrade 50 stored outputs twice; if more than about 3% of verdicts flip, raise the cost budget for 3 votes or choose a different judge. Same pin for before and after evals.
- **Interview line:** "Judge randomness is reward noise, so I pinned temperature, measured the flip rate on repeated grading, and only paid for voting if the flip rate justified it."

### D12. Weights and the aggregation rule

- **Options:** unweighted mean; weight primary objectives double; require primary objective to pass; all-or-nothing.
- **What Mercor did:** unweighted mean in the shipped accounting config (`scoring_defn_id = "template"`), though each criterion carries an `is_primary_objective` flag that is then unused; the leaderboard uses all-criteria Pass@1 for reporting.
- **Tool default:** `template` ignores weights; other methods read `numerical_weight`, then `weight`, else 1.0 (`scoring_methods/utils.py:22-92`).
- **How practitioners decide:** keep training reward as close to the eval metric as possible, unless it is too sparse; weights add a free hyperparameter that is easy to overfit.
- **Recommendation:** use the shipped unweighted mean for training. Report two numbers always: mean reward and the share of tasks with reward 1.0. Optionally log an "primary objective met" rate on tasks that mark one, to see whether the model learns the main point or only the side criteria; do not put it in the reward until you have evidence.
- **Interview line:** "I used the benchmark's own unweighted mean as reward so training optimizes what gets reported, and I log the primary-objective hit rate separately to catch a model that games the easy criteria."

### D13. Which per-task metadata to curate and split on

- **Options:** domain only; plus number of criteria; plus expected output type; plus measured baseline pass rate.
- **What Mercor did:** the recipe carries `task_id, task_name, task_slug, world_id, world_short_name, ecr_image, required_env_keys, needs_snapshot` per task (`apex-skyrl-recipe/README.md`, `archipelago.json`). It used non-zero reward variance at offline eval to pick the overfit set (blog Step 3).
- **Tool default:** none.
- **How practitioners decide:** keep a per-task table (task, world, domain, criteria count, output type, baseline pass rate, error rate) and make every selection a query on that table, so the choice is reproducible.
- **Recommendation:** build that table once from the files you can read: domain, world id, author initials, criteria count, `needs_snapshot`, `required_env_keys`, `has_input_files`, plus the measured baseline mean reward and error rate from your own k = 4 base-model rollouts on train tasks. Exclude tasks with API-key needs and file outputs; stratify train batches by criteria count so 1-criterion tasks (binary signal) do not dominate. Do not use difficulty labels from the vendor as filters; they are human guesses.
- **Interview line:** "Every dataset selection is a query on a per-task table I built, so I can state exactly why each task is in or out."

### D14. Judge-scope tags and file-grading dependence

- **Options:** accept vendor tags (final-answer vs files per criterion); re-audit tags on your tasks; drop tasks where text-only and file-bearing criteria are mixed.
- **What Mercor did:** per-criterion `expected_file_type` decides what the judge sees (`EVAL_SCOPE_*`, `prompts.py:50-70`); a mis-tagged criterion is judged on the wrong evidence.
- **Tool default:** vendor tags as shipped.
- **How practitioners decide:** a reward you can't audit is a liability; audit a sample.
- **Recommendation:** for your final-answer-only set, check every kept task's criteria are all tagged "Final Answer Only"; drop mixed tasks. For tasks you write yourself, set the tag explicitly rather than rely on a default.
- **Interview line:** "Each criterion declares what evidence it's judged on, so I checked those tags rather than trust them."

## 14. Additional unverified items

- v1 and v1.1 scoring method and weight settings; whether v1.1 worlds enable `scattergunning_guard`.
- The judge temperature used for the v1 leaderboard (paper text does not state it in the part I extracted).
- Identity of "the third-party file-diffing tool" in the blog.
- Meaning of unlabeled custom-field IDs in `mercor.json`.
- Actual flip rate of the judge under repeated grading (not measured; needs a run).
