# F. What an open lab does: OpenAthena's blog and the Marin repo, against our 39 decisions

**Sources.** (1) Blog: "Post-Training in the Open" (Ben Feuer, Oct 2026), https://openathena.ai/blog/post-training-in-the-open/, read in full. (2) Marin repo, local clone `/Users/aaryangoyal/Desktop/marin`, commit `e3de9706b774c02117ec80d8a4693936543cc866`, dated Tue 24 Nov 2026 04:54 -0500 ("[verifyit] Reject partially parsed math references (#11989)"). (3) One public link the blog points at and I judged essential: Marin's eval policy, GitHub issue #10197 (read about 35k of its characters; the rest I did not read, so UNVERIFIED).

**Jargon, once.** *RLVR* = RL with verifiable rewards (a program checks the answer, no judge model). *Rollout* = one full attempt at a task. *Group* = the N attempts at the same task in one step. *Advantage* = how much better an attempt was than its group's baseline. *RLOO* = "leave one out": each attempt's baseline is the mean of the other attempts. *TIS* = truncated importance sampling, a correction for when the sampler's policy lags the trainer's. *Staleness* = how many optimizer steps old the policy that wrote a rollout is. *Mismatch* = the sampler (inference engine) and the trainer assign slightly different probabilities to the same tokens. *MoE* = mixture of experts, where a router picks which experts run for each token. *Router replay* = force the trainer to use the same expert choices the sampler made.

**Honest scope note.** Marin does RL on big models with full fine-tuning on its own GPUs. Its RL is mostly single-turn and verifiable, not LLM-judged. So it is a strong source on mechanics, hygiene and eval honesty, and a weak source on our three specifics: LoRA, hosted Tinker, and judge rewards. I say where that bites.

---

## 1. What each source says

### 1.1 The blog (short, about 1,500 words, mostly a release note)

- **Stack.** "Using popular open-source frameworks such as SkyRL and Harbor as starting points, we developed a custom in-house stack that handles everything from SFT to RL to agentic evals, all from the Marin monorepo." (section "Post-training Snowball".) This is the same pair we picked (SkyRL for training, Harbor for tasks), except we cannot run SkyRL on hosted Tinker (our #2).
- **Lineage, and honesty about regressions.** Over 100 post-trained models are tracked in a DAG; Snowball v0.1 is "14 models, 15 connections, and four distinct post-training techniques: SFT, RLVR, FTPO (final-token preference optimization) and model merging." Then the line that matters most for us: "Under the policy, each generation is a cumulative improvement, even though most checkpoints regress on at least some eval policy benchmarks."
- **Evals are a first-class object.** "We established a rigorous and comprehensive public-facing eval policy that allows anyone to audit the claims we make." They report rank uncertainty (Figure 2: "95% rank uncertainty bands; the Nemenyi critical difference is 4.14") and say plainly that "the science we are using to do this kind of comparison is immature."
- **Data scarcity.** "There is very little high-quality RL data publicly available" (links to their post "there is no post-training data commons"). Their choice: build in the open rather than "buying closed datasets from brokers".
- **Gaps they admit.** "The major capability gaps revealed by Snowball v0.1, including agentic skill, factuality, and complex instruction following." So an open lab with 40+ GPUs for RL has not yet solved agentic RL either.
- **Not in the blog.** No RL hyperparameters, no reward-design advice, no judge advice. The technical report is "coming in November"; it was not available to me. All numeric recipe facts below come from the repo.

### 1.2 The Marin repo: RL framework

Marin's RL is a vendored SkyRL fork (`vendor/skyrl`, run through a `marinskyrl` executable; `docs/dev-guide/skyrl.md:1-16`), launched by presets (`docs/recipes/rl-experiments.md`).

| Topic | What the repo does | Where |
|---|---|---|
| Sync or async | Both. Default `max_staleness_steps: 0` ("synchronous training"); the Snowball and Mochi training presets use staleness 2 and 3 with TIS. | `vendor/skyrl/skyrl-train/skyrl_train/config/ppo_base_config.yaml:230-233`; `experiments/post_training/snowball_rl.py:210-214`; `mochi_rl.py:95,119` |
| Inference and weight sync | vLLM engines, NCCL weight broadcast, trainer is Megatron (`strategy="megatron"`) | `rl_presets.py:92-119` (`RL_TRAINING_BASE`) |
| Advantage | `rloo_n`: leave-one-out baseline; groups with all-equal rewards are filtered ("Filter them instead of introducing noise that can push the policy toward entropy collapse"); `group_advantage_min_size=2`. No std division. | `rl_presets.py:104-109`; `vendor/skyrl/skyrl-train/skyrl_train/utils/advantage_estimators.py:181-260` |
| Infra failures vs agent failures | Infra failures (sandbox error, network) are excluded **from the baseline and given advantage 0**; agent failures (timeout, context overflow) count as reward 0. | docstring of `compute_rloo_n_outcome_advantage`, same file; `docs/dev-guide/skyrl.md:91-98` |
| Loss | `policy_loss_type="regular"` (PPO clip, eps 0.2 both sides), `loss_reduction="token_mean"`, `use_kl_loss=False`, `use_entropy_loss=False` | `rl_presets.py:104-109`; `snowball_rl.py:88-94` |
| Optimizer | Snowball: AdamW lr **1e-6**, weight decay 0, `max_grad_norm` **0.5**, constant, no warmup. Mochi (535B MoE): MuonH lr 1e-5, no clipping. | `snowball_rl.py:96-103`; `mochi_rl.py:98-110` |
| Sampling | Train temperature 1.0 (Snowball single-turn), **0.7** (Snowball agentic, Mochi); eval is **greedy** (temperature 0) with one answer per task, natural replies up to 8,192 tokens. | `snowball_rl.py:113,126-130,332`; `docs/recipes/rl-experiments.md` "Tasks and evaluation" |
| Batch | Snowball quick loop 128 prompts x 4 answers; agentic 64 x 8; Mochi 32 x 8. | `snowball_rl.py:164-167,296-304`; `mochi_rl.py:49-52` |
| MoE mismatch | `moe_router_replay=True` for the agentic Snowball and Mochi presets; a gate metric `policy/mismatch/staleness0/kl_k3` measured *even at staleness 0*; "mismatch measures policy agreement; exactness claims need an explicit zero-mismatch bound." | `snowball_rl.py:325-331`, `mochi_rl.py:116`, `snowball_rl.py:236`; recipe "Gaps" table |
| Agentic RL | Exists, but young. Agentic Snowball preset: 102,400-token window, 16,384 tokens per turn, **128 turns** (`snowball_rl.py:316`). In the recipe table it is "CPU plan only" for the long agentic presets and "Ran with ... reduced batches and a bounded attempt" for the medium one. The recipe's own Gaps row: "multi-turn tools and long context need separate qualification." | `docs/recipes/rl-experiments.md` tables and "Gaps" |
| Harbor | Used for eval cohorts (30 tasks each from BFCL, SWE-bench Verified, OpenThoughts-TBLite) on Daytona sandboxes. *Training* does not use Harbor agent harnesses: "This runtime does not support Harbor agent harnesses such as OpenCode and Terminus"; it runs Harbor task packages through Marin's own RolloutEngine harness. | `docs/references/rl-launching.md:95-97`; `docs/recipes/rl-experiments.md` "Harbor evaluation" |
| Rewards and judges | The RL launcher "refuses selections that contain AI-judged tasks" (`docs/references/task-curation.md:307`); the run-rl skill repeats "no AI-judged tasks" (`.agents/skills/run-rl/SKILL.md:24-25`). Judges are used for *evaluation* only, and are pinned and calibrated (see 1.4). | as cited |

### 1.3 The Marin repo: how they run experiments (the part we can copy for free)

- **Gated short loop.** Presets named `<question>-<length>` change one input against pinned control runs: `data-short` (256 candidate tasks x 4 answers, "Fraction of prompts with both passing and failing answers"), then `data-medium` (25 updates, evaluated at step 0 and step 25), `learning-medium`, `speed-*` (`rl-experiments.md` "Short loop"). Controls are replicated: `--replicates N` makes 1-5 copies, and "Every leave-one-out verdict must PASS" validates the control set itself (`rl-experiments.md` "Change a preset's default", step 5).
- **Statistical guard.** Tolerance = `t(1 - 0.025/k, df) * sd * sqrt(1/n_run + 1/n_control)` with `sd` the *controls'* standard deviation (`rl-experiments.md` "Compare with controls"). The noise floor comes from repeated control runs, not from resampling one run.
- **A toy canary.** A nightly "CatCount" RL task runs on CPU; the workflow step is named "Check learning, reversed rewards and async checkpoint resume" (`.github/workflows/marin-skyrl-cpu-nightly.yaml:29`). What "reversed rewards" tests exactly I did not trace (UNVERIFIED), but the shape is: a tiny task with a known answer proves the loop can learn, and proves it cannot "learn" the wrong thing. That is our stage 3 in miniature.
- **Provenance.** The run name includes the full tracked working-tree hash ("even a documentation edit can change it"); every run writes `resolved-launch.yaml`, `run_inputs.json`, run and attempt IDs; task selections are immutable and versioned with digests (`rl-experiments.md` "Run a preset", "What a run writes").
- **Task health.** A task is skipped after two attempts with a failed setup command or verifier error and no graded attempt; tasks sharing that image and setup are skipped too (`rl-experiments.md` "Task health records"). Close to our oracle gate (#16).
- **Trajectory retention.** Samples 10% of trajectories, but `always_retain_failures`, non-terminating runs and loops in the default config (`ppo_base_config.yaml` `trajectory_retention`, with `SAMPLED_TRAJECTORIES` overriding at `rl_presets.py:78-86`). There is also a `loop` detector with a penalty hook (`trajectory_reward_shaping.loop`).
- **Checkpoint handling.** Two rolling recovery checkpoints by default; "best eligible" checkpoint chosen by eval score; step zero is a candidate; a checkpoint is eligible only if it scores at least 99% of the EvalLite active set (and 90% of each Harbor cohort), i.e. a regression guard. Mochi's default path is `tmp/ttl=3d/`, so checkpoints silently expire unless you set a durable prefix (`rl-experiments.md` "Mochi saves no checkpoint or HF export by default ...").

### 1.4 The Marin repo: eval practice (policy issue #10197 plus repo)

- **Declared hyperparameters per benchmark**, repetitions ("1 run x 10 samples per item"), thinking on/off, allowed context. Everything pinned (judge model revision hash, agent version).
- **Pairwise comparison rule.** Decisive only when `|d| > 1.96 * hypot(s_a, s_b)`, with each SEM multiplied by `1/sqrt(0.9)` to account for the infrastructure-failure tolerance (issue #10197, "How do we choose which model to release?").
- **Infra vs model errors.** Unless the policy names an error a model error, it is infrastructure. An eval may be sealed at 90% valid trials, and uncertainty must include the 10%. In Harbor, `AgentTimeoutError` and `ContextLengthExceededError` are scoreable: "we do not automatically score Harbor model errors as 0's ... sometimes agents will solve the task correctly and then get stuck in a loop of self-doubt", so the verifier runs on whatever output exists.
- **Zero-score audit.** "A score of exactly zero shall be reported only after agent review of at least ten representative traces."
- **Judges.** Five evals use LLM judges. Pinned judge revision; `temperature=0`; the label constrained with `structured_outputs.choice` (`correct`/`incorrect`/`not_attempted`); raw completion and parsed label retained for audit; "When a judge call fails after retries, the sample is recorded as grader infrastructure failure ... rather than silently scored zero"; final scores come from an offline **fixed-grader replay of the already sealed model responses**, replacing the judge labels produced during generation. The judge's context is deliberately larger than the generator's "because responses can expand when re-tokenized by MiniMax." The model under test "never acts as its own judge" (SOTOPIA). Judge calibration for tool-use data uses a labelled challenge set, 3 repeats, and withholds aggregate accuracy "below 90% scored coverage" (`task-curation.md:660-696`).
- **Contamination rules.** In-distribution evals: dedup against SFT data; "We will not train on teacher rollouts from eval questions, use our ID eval instructions directly as the basis of RL data." Out-of-distribution evals: no looking at questions, no looking at own scores until the model is frozen. A benchmark (Harbor-Index) is dropped as "In Distribution but Not Currently Evaluated (by contamination)." Training-set construction removes matches against the full held-out set "by task ID, public semantics or exact conversation context", and the doc is candid: "These rules provide exact overlap checks, not semantic decontamination." (`task-curation.md:191-198`).
- **Health numbers worth knowing.** Across 34 models: OpenThoughts-TBLite grade-able error 29% +/- 26%, infrastructure error 3.7%; tau3-bench "failed jobs" 16.9 per 100 attempts; SWE-bench 0.62 pre-emptions per run (issue #10197, "Eval health check", 16 Oct 2026 snapshot).
- **Template and sampling traps.** HF exports write a `generation_config.json` with `temperature: 0.6, top_p: 0.95`; vLLM applies those to requests that omit values, so training sets `generation_config: vllm` so the checkpoint's defaults never reach rollouts (`rl-launching.md:338-346`). Reply text excludes the trailing EOS but `response_ids` keep every sampled token (`task-rollouts.md:140-144`). Chat templates "do not infer continuation from the last message's role" (`task-rollouts.md:175-178`). At startup, "the checkpoint and loaded tokenizer vocabularies must match before engines load" (`rl-experiments.md` "Add a model entry"). Thinking is switched explicitly: `chat_template_kwargs={"enable_thinking": True}` (`snowball_rl.py:331`, `mochi_rl.py`). A reward-shaping penalty of 0.1 exists for malformed reasoning spans (`rl_presets.py:127`), which tells us malformed `<think>` blocks were a real failure they had to shape against.

---

## 2. Comparison against our decisions

"Agree" = same choice. "Differ" = they chose otherwise, with why if the source says. "Unconsidered" = they do something we have not planned.

| Our # | Ours | OpenAthena / Marin | Verdict |
|---|---|---|---|
| 1 | Replicate method, not numbers | Same posture: pinned, small gated loops before big runs | Agree |
| 2 | tinker-cookbook + own env | Vendored SkyRL + own RolloutEngine; they too skip Harbor agent harnesses for training | Agree in spirit (own loop, Harbor for tasks) |
| 3 | LoRA rank 32 | Full fine-tune; repo default `lora.rank: 0` (`ppo_base_config.yaml:120-123`) | No evidence either way. Our LoRA support is from outside these sources |
| 5 | Sync | Sync by default (staleness 0); async (2-3) plus TIS for throughput on large clusters | Agree for our scale |
| 6, 7 | Split by world | Exact-overlap decontamination by ID, public semantics and context; they admit it is not semantic | Ours is stronger (whole worlds disjoint). Agree |
| 8 | Final-answer tasks only | Verifiable single-turn majority; their agentic path is young | Agree |
| 9 | Keep mixed-baseline tasks | `data-short`: "fraction of prompts with both passing and failing answers", 4 answers per task, before any training | Agree, independently converged |
| 12 | Harbor to validate, own loop to train | Same split | Agree |
| 13 | Grade outside the world | `GraderMachine` grades in a fresh verifier machine; a `judge` "grades on the host" (`task-rollouts.md:70`) | Agree |
| 16 | Oracle = 1, empty = 0, hedged < 1 | Task-health skip list; 95% control pass threshold (`rl-data-atlas.md:10-12`) | Agree |
| 17 | Pinned judge, temp 0.1, 20+20 hand checks | Pinned revision, temp 0, label forced by structured output, raw output stored, repeated-trial calibration, fixed-grader replay at eval | Partly differ; they do more (section 3, item 1) |
| 18 | Reward = fraction of criteria | Not applicable (their RL is verifiable, binary or shaped) | They avoid judges in RL entirely |
| 19, 36 | Failed grading: 3 retries, drop the **whole group** | Exclude only the failed sample from the baseline, advantage 0 for it, keep the others (`rloo_n`) | **Differ.** Theirs wastes less paid compute |
| 20 | One answer per item; read rollouts | Loop detector, malformed-reasoning penalty, always-retain failures | Unconsidered: loop and malformed-think counters |
| 21 | Overflow = 0, trained on | Context overflow and timeouts are agent errors (zero); `overlong penalty_scale=0.0`; `preserve_logprobs_on_timeout: true` | Agree for training. Eval differs: they score the partial work, not zero |
| 22, 23 | Own loop, slim tools | Own harness. Their agentic setting is 128 turns, 102k context, 16k per turn | Agree on own loop. Our budget is far smaller (item 8 below) |
| 25 | Nudge at 80% used, kept at eval | No equivalent found | Neutral |
| 26 | Compare two models by mixed-band count | They compare against 34 peer models and a tournament over 21 checkpoints | Agree on measuring first |
| 27 | Renderer with preserve-thinking, log examples from step 0 | Explicit stop-token ids, `skip_special_tokens=False`, explicit `enable_thinking`, tokenizer-vs-checkpoint vocab check, `generation_config: vllm` | Agree in spirit; add explicit-sampling-params check |
| 28 | Mask: only sampled tokens | Same (token-level logprobs of sampled tokens, tool outputs are not trained) | Agree |
| 29 | No SFT | Their RL starts from SFT exports (Snowball, Mochi). Ours starts from already post-trained instruct models | Neutral (different starting points) |
| 30 | `r - mean(group)`, no std | RLOO (`r - mean(others)`), no std; base config has `grpo_norm_by_std: true` but they use `rloo_n`, which does not | Agree. RLOO equals ours scaled by n/(n-1), 8/7 at n=8 |
| 31 | `importance_sampling` | PPO clip eps 0.2 plus TIS when async | Agree for sync on-policy |
| 32 | Token sum; prompt_mean ablation | `token_mean` | Neutral, consistent with Mercor's finding |
| 33 | 8 tasks x 8 samples | 128x4, 64x8, 32x8 | Ours is the smallest, within 4x of Mochi's 32x8 |
| 34 | LoRA lr 1e-5 constant; clip 1.0 only if spikes | Full-FT 1e-6 (Snowball), 1e-5 MuonH (Mochi); constant, no warmup; clip **0.5 always** on in Snowball | Agree on constant and no warmup. Differ on clipping (always on vs conditional) |
| 35 | No KL, no entropy, temp 1.0 train and eval | No KL, no entropy loss in the presets; train temp 1.0 or 0.7; **eval greedy** | Agree on KL and entropy. **Differ on eval temperature** |
| 36 | Drop zero-variance groups | Same, with the entropy-collapse justification | Agree |
| 37 | Stage gates | Gated presets; toy canary; short before long | Agree |
| 38 | ~53 tasks x 3 passes, bootstrap over worlds | Greedy x 1; decisive only if beyond 1.96 SE (SE inflated for infra loss); noise from replicated controls | Differ; see item 3 below |
| 39 | Read transcripts every 10 steps | Zero-score audit of at least 10 traces; retained failures | Agree. Their rule is a hard gate on reporting zeros |
| - (no row) | No out-of-domain regression eval beyond the 10 accounting tasks | Dozens of benchmarks tracked per checkpoint because "most checkpoints regress on at least some" | Unconsidered |
| - (no row) | No mismatch measurement | Mismatch KL measured at staleness 0; router replay for MoE | Unconsidered; matters (item 4) |
| - (no row) | One training seed | `--replicates` up to 5 for gated runs | Unconsidered; matters (item 3) |

---

## 3. Blind spots, ranked for OUR run

Ranking = (chance it silently corrupts our conclusion) x (cost to fix). Items 1-4 could make a $300-500 run unreadable.

### 1. The judge is both our reward and our ruler, and we measure it only by hand

Evidence: Marin will not put an AI judge in its RL loop (`task-curation.md:307`). Where it uses judges (eval), it constrains output to a label set, runs at temperature 0, stores the raw judge text, repeats calibration three times, and **re-grades sealed responses offline with one fixed judge** (#10197 "LLM judges"). Failure to judge is "grader infrastructure failure ... rather than silently scored zero."

Our exposure:
- Our judge runs at temperature 0.1 (#17). Two grades of the same answer can differ. We have no measure of that jitter, so we cannot tell a 0.03 reward change from judge noise. Per-criterion grading on ~10 criteria per task adds up.
- Hand-checking 20 verdicts before and 20 after tests bias at two points in time. It does not test whether the judge *drifts toward leniency on the kind of answer the policy learns to write*, which is exactly what RL optimizes.
- Reward hacking against a judge is cheaper than against a program: verbose hedged answers, restating the rubric, or hiding the answer among many numbers (our "scattergunning", #20). The "one answer per item" rule is a prompt rule enforced by the judge, i.e. by the thing being attacked. Marin sidesteps this by using programs.
- DeepSeek V4 Flash is a hosted model: "pinned" holds only if the provider keeps that revision alive for the whole project (UNVERIFIED whether our provider guarantees this).

### 2. Eval has to be read at the same judge, in one batch

Marin regrades sealed answers with one fixed judge after generation. We should do the same for the base-vs-trained comparison: save raw answers, grade base and trained answers in a single judging pass with the same pinned judge, same day. Otherwise a judge-side change between the two grading dates lands in the "gain."

### 3. The noise floor is not measured, and eval-set size makes it large

Evidence: Marin gets its noise from replicated *controls* (`--replicates`, `sd` of the controls in the tolerance formula) and inflates SEs for infra loss. Our #38 resamples worlds from one run.

Our exposure:
- With 8 held-out worlds and ~53 tasks, a bootstrap over worlds has very wide intervals. That is honest, but it means we may be unable to see a real gain. We should know this *before* paying $35-51 for the final eval.
- It captures eval-set sampling but not **training randomness** (which tasks were in each batch, sampling noise, GPU nondeterminism). One training run is one draw. A "gain" can be a lucky run. Marin's gated loop treats single runs as insufficient for exactly this reason.
- The 53 tasks are final-answer tasks with ~10 binary criteria each; per-task reward is coarse. A sanity bound: if base mean reward is about 0.25 with a per-task standard deviation near 0.25, 53 tasks x 3 passes at temperature 1 gives a standard error near 0.03-0.04 before world clustering, and larger after. UNVERIFIED: these are my back-of-envelope numbers, not measured. Stage 2 baseline data lets us compute the real one.

### 4. Train/inference mismatch, and our two models are both MoE

Evidence: Marin measures sampler-vs-trainer disagreement (`policy/mismatch/staleness0/kl_k3`) even in synchronous mode, built **router replay** for its MoE models (`moe_router_replay=True`, `snowball_rl.py:325-331`), and cautions "exactness claims need an explicit zero-mismatch bound" (recipe Gaps). Their docs also note batch-shape sensitivity in numerics persists (`skyrl.md:218-225`).

Our exposure: Nemotron-3.5-Lightning-30B-A3B and Qwen3.6-35B-A3B are both mixture-of-experts. Our #31 argument ("on-policy, ratio about 1") assumes the trainer scores the sampled tokens with the same probabilities the sampler used. In MoE models the router can pick different experts under different kernels and batch shapes, so ratios can sit away from 1 for reasons unrelated to staleness. We cannot enable router replay on hosted Tinker (UNVERIFIED whether Tinker exposes any equivalent), and `importance_sampling` with a poor ratio injects bias or variance without warning. This is the one item where our "no-PPO-clipping" choice is least protected.

### 5. Group handling wastes paid rollouts (#19, #36)

Marin keeps the 7 good attempts when 1 of 8 fails for infrastructure reasons, by excluding only the failed one from the baseline. Ours drops the whole group. KNOBS says the sandbox is 43-62% of rollout cost and we assumed a 3-minute boot; failures are not rare in agent sandboxes (Marin's own health table: TBLite 3.7% infra errors, tau3 16.9 failed jobs per 100). If 5% of rollouts fail independently, P(group of 8 loses at least one) = 1 - 0.95^8 = 34%. We would be discarding about a third of the groups.

### 6. Overlong and truncation interact with thinking models

Marin allows up to 16,384 tokens per turn and 102,400 context for agentic runs, thinking on. Our per-turn cap is 2-4k and a truncated turn scores 0. Mercor's own average was 590-840 tokens (KNOBS), which supports us, but Marin's tau3 ablation (issue #9743, cited in #10197) selected 131,072 context and 32,768 per turn for Qwen3.6, with only "153/373 scoreable trials" at the chosen setting. I read only the summary line. UNVERIFIED how it applies to us, but it is a warning that Qwen3.6 agentic runs can need far more room than we gave. If stage 2 shows many truncated turns, the reward will mostly measure "thinks briefly", not "answers correctly."

### 7. Eval temperature: we differ from Marin and the reason is ours alone

Marin evaluates greedily, one sample. We evaluate at temperature 1.0 x 3 passes (#35). Our reason (eval sampler must equal the trained policy) is coherent, and temperature-1 eval is a more faithful measure of what RL optimized. But it is noisier than greedy, and greedy is what readers of other papers expect. Cheap fix: a secondary greedy pass reported separately (UNVERIFIED cost; it is 53 more rollouts).

### 8. Regression elsewhere goes unseen

Marin: "most checkpoints regress on at least some eval policy benchmarks"; checkpoint eligibility requires 99% of the base score. We evaluate only on APEX-style tasks plus 10 accounting tasks (#10). LoRA RL for 30 steps is unlikely to wreck the model, but we would not know. A claim in an interview that "RL improved the agent" is stronger with a small "and did not break X" line.

### 9. Contamination: our split is good, but the model's memory is not controlled

World-disjoint splitting beats Marin's ID/exact-overlap approach for *leakage across our splits*. Not covered: whether base models saw APEX-Agents tasks or their answers in pre-training (the benchmark is public; UNVERIFIED for Qwen3.6 and Nemotron). Because we compare base against trained on identical tasks, contamination biases the level, not the delta. It matters for #9 (mixed-band selection) and for any reading of "solved from memory." Cheap probe below.

### 10. Silent defaults in sampling and templates

Marin's `generation_config.json` incident (checkpoint default temp 0.6/top_p 0.95 leaking into rollouts; fixed with `generation_config: vllm`) is the template for a trap we could hit: eval or baseline rollouts that omit sampling parameters and inherit the model's. Related: thinking on/off is explicit in Marin; ours should be logged per run, since a flip between base eval and final eval changes the score without any learning.

### 11. Checkpoints and reproducibility

- Mochi's default `tmp/ttl=3d/` path shows how a long run's checkpoints vanish. On Tinker I do not know the retention rule for saved weights (UNVERIFIED), so we should save the Tinker path and the sampler-weights path into our own file at once.
- Best-checkpoint-by-eval is selection on the test set. Marin guards this with the 99% eligibility rule, and the policy docs separate dev from release evals. With 30 steps we should pick "final", not "best".
- A run is only reproducible if the judge version, task list, model id and renderer are recorded. Marin's name-includes-tree-hash approach is the standard.

### 12. Cost traps from the sources

- Orphaned sandboxes: Marin has an ops runbook for stale-resource cleanup and quota (`.agents/ops/daytona.md`: "snapshot quota and stale-resource cleanup"). Our Modal sandboxes need a janitor.
- Cross-region data movement is flagged as a major cost driver in their `AGENTS.md:105` (GCS). Our analog is Modal Volume egress and judge calls from Modal to a hosted provider; small, but check.
- Infra retries: Marin's Harbor evals see pre-emptions and failed jobs routinely (health table). Our cost model has no retry line.

---

## 4. Concrete suggestions (small, prioritised, locked decisions respected)

**The simplest possible version, as a benchmark (axiom 14).** Do three things only: (a) log Tinker sampler logprobs against trainer logprobs each step and stop if they disagree; (b) grade the stage-2 baseline answers twice with the judge to see how big judge jitter is; (c) at the end, grade base and trained answers in one batch. Everything below is optional on top of that.

1. **Judge jitter test (replaces nothing in #17).** In stage 2, re-grade the same ~100 saved answers twice with the pinned judge. Report the per-task reward difference. If the typical jitter is larger than the effect we hope to see, set temperature to 0 (a change of 0.1 to 0, made *before* training, does not violate "never change judges mid-project"). Store the raw judge text for every verdict. Cost: roughly $0.01 x 100, about $1.
2. **Judge failure is infrastructure (already #19), but make it per-sample.** Retry, then exclude only that sample from the baseline and give it advantage 0, like `rloo_n`. This touches #19/#36 only in granularity, and it saves a third of groups at a 5% failure rate. In our own environment code it is a small change: groups are lists of trajectories we assemble. Keep "drop whole group if fewer than 4 of 8 survive."
3. **Add a mismatch gate to stage 3.** Each step, compare the sampler's logprob of each sampled token to the trainer's forward-pass logprob for the same tokens; log mean abs log-ratio, max, and a k3 KL estimate. I believe tinker-cookbook already logs a sampler-vs-trainer KL metric (UNVERIFIED, from memory of the library; check the metrics dict). Pass condition: set it from stage 3 itself; if it is large from step 0, the loss is wrong before any learning. If the mismatch is large for MoE, revisit #31: PPO clipping at eps 0.2 (Marin's setting) is the cheap protection, if the cookbook offers it.
4. **Measure the noise floor before the final eval.** Re-run the *base* model eval twice on the held-out set (independent samples) and compute the base-vs-base difference interval. If it is wider than the gain we plausibly expect, say so up front and report it as such. Option: a second seed of stage 4 only if the budget is raised (O1); otherwise state "one training seed" as a limitation next to the result.
5. **One fixed-judge replay.** Save raw answers during eval; grade base and trained in one pass, same day. No cost beyond the grading already planned.
6. **A reporting rule for zeros.** Adopt Marin's: any run, task, or eval cell reporting exactly 0 gets at least 10 traces read before it is cited. Extends #39.
7. **A "no-tools" memory probe on held-out tasks.** One tool-less attempt per held-out task, graded. Tasks scoring high with no files are answerable from priors or memory; flag them in the report. 53 cheap rollouts.
8. **Log the sampling and template config at every rollout** (temperature, top_p, `enable_thinking`, renderer name, stop tokens, max tokens). Fail the run if eval and training differ unintentionally. Marin's `generation_config` incident is the reason.
9. **Add three counters to the transcript review (#20, #39):** repeated-loop rate (Marin has a loop detector with minimum occurrences), malformed or unterminated `<think>` rate (they penalise it at 0.1), and truncated-turn rate (we already have).
10. **Checkpoint hygiene.** Write `run_manifest.json` at launch: git SHA, hash of `DECISIONS.md` and `KNOBS.md`, task-list digest, judge id, Tinker model id, renderer, seed, cookbook version. Save the weights path at steps 0, 10, 20, 30 to our own file. Report the final step, not the best.
11. **A sandbox janitor.** A script that lists Modal sandboxes older than the rollout timeout and kills them; run it at the end of every stage. Add a retry-and-failure line (assume 5-10%) to `cost_model.py`.
12. **Optional, small:** a secondary greedy pass on the held-out set, reported separately; and an out-of-domain regression check on the 10 accounting tasks before and after.
13. **Gradient clipping from step 0.** Marin clips at 0.5 in every Snowball run. Our "clip 1.0 if spikes" (#34) means we find a spike after paying for it. UNVERIFIED whether the cookbook exposes clipping; if it does, turn it on at the start. This is a small revisit of #34, justified only by Marin's practice, not by evidence about LoRA.

**Revisits, stated plainly.**
- **#19/#36 (whole-group drop):** the repo's `rloo_n` supports per-sample exclusion; I recommend it (suggestion 2).
- **#34 (conditional clip):** weak evidence; suggestion 13.
- **#31:** not wrong, but its premise (ratio about 1) is not verified for MoE on Tinker. Verify before relying on it (suggestion 3).
- **#38:** keep the design, add the noise-floor measurement (suggestion 4).
- No evidence in these sources against #3 (LoRA), #5 (sync), #30 (advantage), #35 (no KL, no entropy), #36 (zero-variance drop), #9, #12, #21.

---

## 5. Parallels and talking points for interviews

- **"I made the same call the open labs made on algorithm and reward hygiene."** Marin's presets use leave-one-out advantages with no std normalization, drop zero-variance groups ("noise that can push the policy toward entropy collapse"), turn off KL and entropy losses, and run constant learning rates without warmup. Mine does the same at small scale.
- **"Harbor validates, my own loop trains."** Marin does the same: its training runtime does not support Harbor agent harnesses and runs task packages through its own rollout engine, while Harbor cohorts handle eval.
- **"I filtered tasks by mixed pass/fail before training."** Marin's `data-short` does exactly this with 4 answers per task before any training spend; mine does it with 4 samples on 16 tasks (stage 2), then 8 samples per task in training.
- **"I did not use a judge in the loop because it was free; I used it because the task demands it, and I treated it as a measurement instrument."** The honest contrast: Marin's RL launcher refuses AI-judged tasks. Mine accepts the risk because APEX rewards are rubric-based, and mitigates it with a pinned judge, jitter test, one-batch regrade and hacking checks. That is a trade-off I can defend, and name.
- **"Failure is missing data, not zero."** Marin's `rloo_n` encodes it per sample (infra failures get no gradient and stay out of the baseline); agent failures (timeouts, overflow) are zero, as in my #21.
- **"I treat evals like Marin's policy."** Audit zeros with at least 10 traces, report uncertainty with an infrastructure-loss allowance, and keep the judge and thinking settings pinned.
- **"Open labs' multi-turn RL is also young."** Marin's own recipe marks multi-turn tools and long context as unqualified, its long agentic presets are "CPU plan only", and the blog lists "agentic skill" among Snowball's gaps. My run is a de-risked small attempt, not an underbuilt one.
- **Where I honestly differ.** Eval temperature (mine 1.0, theirs greedy); group handling (to be aligned); scale (their agentic run: 128 turns, 102k context, 512 rollouts per step; mine: 16 turns, 32k, 64 rollouts); LoRA vs full fine-tuning, for which these sources give no evidence.

---

## What I could not check (UNVERIFIED roll-call)

- The OpenAthena technical report (announced for November; not read).
- The remaining ~half of issue #10197 (Codebase pins, further warnings).
- Marin issues #9743 (tau3 context ablation), #10283 (GPT-OSS parity), #9735 (broad-domain RLVR campaign) and the Snowball family-tree app; I used only their one-line summaries.
- Whether Tinker exposes router replay, gradient clipping, PPO-style clipping, or retains saved weights; and which sampler-vs-trainer metrics the cookbook logs.
- Whether our hosted judge provider keeps the pinned revision available.
- What Marin's "reversed rewards" nightly check does in detail.
- All back-of-envelope numbers (noise, 34% group-loss) are mine, not measured.
