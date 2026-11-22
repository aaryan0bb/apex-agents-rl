# A. The Mercor recipe, end to end (ApexAgents-SkyRL-Recipe)

Scope: every file in `external/apex-skyrl-recipe/` (commit `8e7702f`, single "initial commit", 2026-09-01), cross-referenced into `external/skyrl` (pin `9cbb1bc`, which is SkyRL **main of 2026-11-20**) and `external/harbor`.

**Caveat on pins.** The recipe itself pins SkyRL **0.3.0 (`b8a5caaa`)** and `harbor[modal]==0.21.0` (`pyproject.toml:6-18`, README "Dependency pinning"). The `external/` clones are newer. Where I explain a SkyRL knob I read main; the 0.3.0 behaviour is **UNVERIFIED** unless stated. The recipe README says a few knobs "not present in OSS SkyRL 0.3.0 are omitted" from the scripts.

**Jargon defined at first use.** Terms are defined inline. Short list: *rollout* = one full agent attempt at a task; *trajectory* = the recorded tokens of a rollout; *group* = the N rollouts of one prompt; *policy* = the model being trained; *logprob* = log of the probability the model gave a token.

---

## 0. Ten findings you should know before reading the rest

1. **Mercor trained the whole model (full-parameter, Megatron), not LoRA.** The released checkpoints are full BF16 weights (35.1B and 396.8B parameters, HF API). Aaryan's LoRA-on-Tinker setup is a different regime. Every LR and clip value below is a full-fine-tune value, so none of them transfers.
2. **The recipe already contains a Tinker sampling backend** (`agents/archipelago.py:625-654`, `agents/llm.py:358-406`, `tito_backend="tinker"`). It only covers the *sampling* side (agent loop to Tinker `SamplingClient.sample_async` with token IDs). Training through Tinker is not in this repo.
3. **Tinker's built-in losses do not include DPPO or the GLM-5 "rollout_is" loss.** `tinker/src/tinker/types/loss_fn_type.py` lists: `cross_entropy, importance_sampling, ppo, cispo, dro, gspo, stable_reinforce, custom`. The two losses Mercor compared are SkyRL-only (`dppo`, `rollout_is`). On Tinker he would pick from that list or write a `custom` loss.
4. **"Pass@1" here is strict.** Eval-traces card: "Pass@1 is the fraction of trials with a perfect reward of 1.0"; reward is fractional in [0,1]. It is not SkyRL's built-in `pass_at_n` metric, which counts `reward > 0` (`skyrl/train/generators/utils.py:250-254`).
5. **The blog's "round-robin across judge API keys, as in agents/llm.py" is not in the repo.** `llm.py` has retry-with-backoff for the *agent's* LLM calls only. Grep for `round.?robin|api_keys|GRADING_MODEL|judge` finds nothing in code. The judge runs inside the sandbox from the vendored `tests/runner/`, which is not shipped. The exact judge model name is also not stated anywhere. See section 5.
6. **The nudge is documented as "one-shot" but the code fires it on every step once the threshold is crossed** (`archipelago.py:1043-1057`, no "already warned" flag). The parameter comment at lines 149-152 says one-shot.
7. **The blog's Table 1 uses different run numbers from the full table.** In the blog image: 2 prompt_mean, 3 DPPO, 4 nudge, 5 DPPO+prompt_mean+nudge. In `assets/full_ablation_table.md`: 4 prompt_mean, 3 DPPO, 5 nudge, 10 DPPO+prompt_mean+nudge. The blog text "(run 4 vs. 1)" for the nudge matches the blog's numbering (31.64-28.69 = +2.95). The same text "(run 4 vs. 1)" for prompt_mean is a typo; it should be run 2 vs 1 in the blog's numbering (32.54-28.69 = +3.85).
8. **The hero configuration is not the top row by mean reward.** Hero = DPPO + prompt_mean + nudge = 31.81. prompt_mean alone = 32.54. The gap is 0.73, inside the ±1-3 noise the authors themselves cite. They chose it partly on behaviour ("many turns, few tokens per turn, high tool-call success"), and say "We have no rigorous justification for reading the table this way".
9. **Headline 35B number: 28.69 → 38.69 mean reward, Pass@1 13.96 → 22.71** (global step 267). The 28.69 for the *untrained* model (card) equals the ablation's *trained baseline* row mean (28.69). The std differs (1.29 vs 0.80), so they are different measurements, but the blog sentence "harness fixes raised base from 22.74 to 28.69 ... roughly what one epoch of training would have bought" mixes the two. Treat the coincidence as **UNVERIFIED**. Also, the card says untrained Pass@1 13.96 and blog Table 2 says 13.97.
10. **The data is not public** ("Due to license issues, we cannot open-source the data", README). The recipe cannot be rerun as is. The 480 benchmark tasks are public (`mercor/apex-agents`), and the 1,928 training tasks are not.

---

## 1. One-trial data flow (with file:line)

Notation: `G` = `tito_harbor_generator.py`, `A` = `agents/archipelago.py`, `T` = `agents/tito.py`, `L` = `agents/llm.py`, `Y` = `harbor_trial_config/archipelago_tito.yaml`.

### 1.0 Who calls whom (before a trial exists)

1. Launch script runs `uv run -m apex_agents_skyrl_recipe.entrypoints.main_tito_harbor_fully_async` (`scripts/run_qwen36_35b_fully_async.sh:159-160`).
2. `load_config_and_launch` (`entrypoints/common.py:141-179`) parses CLI overrides into `TITOHarborConfig`, deep-merges `archipelago_tito.yaml` under the CLI overrides (`:146-154`), and forwards secrets (`MODAL_TOKEN_*`, `GOOGLE_API_KEY`, ...) into the Ray runtime env (`:59-67`, `:94-96`).
3. `TITOHarborFullyAsyncExp.get_trainer` returns SkyRL's `FullyAsyncRayPPOTrainer` (`entrypoints/main_tito_harbor_fully_async.py:21-42`). `TITOHarborExp.get_generator` returns `TITOHarborGenerator` (`common.py:117-124`). So the recipe's whole job is: a Dataset class, a Generator class, an Agent class, a YAML.
4. `HarborTaskDataset` (`dataset.py:47-160`) lists subdirectories containing `instruction.md`; each dataset item is `{"prompt": "<task dir path>", "uid": ...}`. **The "prompt" given to SkyRL is just a directory path.** The actual instruction text is read later by Harbor.
5. In the trainer, each *generation worker* pulls one prompt, then calls `generator.generate()` with `n_samples_per_prompt` copies (`fully_async_trainer.py:952-1010`). That is one **group** of 16 rollouts, gated by the staleness manager (section 2).

### 1.1 The trial, step by step

| # | Step | Where |
|---|------|-------|
| 1 | `generate()` computes a `cache_salt = "weight_version=<n>"` so vLLM's prefix cache is not shared across policy versions | `G:251-265`, `G:268` |
| 2 | One asyncio task per rollout → `_run_tito_trial` | `G:293-303` |
| 3 | Build a Harbor `TrialConfig` from the YAML template: set `task.path`, `agent.kwargs.session_id` (random UUID, used for sticky routing), `cache_salt`; eval gets a bigger context (`eval_max_model_len`) | `G:358-371` |
| 4 | Read `archipelago.json` in the task dir and inject its `ecr_image` as `environment.kwargs.registry_image` | `G:373-379` |
| 5 | Enter the rate limiter (token bucket 3 trials/s plus a concurrency semaphore of 550 or 300) | `G:384`, `skyrl/train/utils/rate_limiter.py` |
| 6 | Launch `_run_trial_in_process` as a Ray task (0.2 CPU, 0 GPU), round-robin pinned (soft) to inference nodes when node IDs are exposed. Each rollout gets its own OS process, so MCP client state is isolated | `G:56-95`, `G:395-402` |
| 7 | In that process: `Trial.create(trial_config)` then `trial.run()` (Harbor lifecycle) | `G:92-93` |
| 8 | Harbor boots the sandbox (`EcrModalEnvironment`: Modal sandbox from the world's ECR image, port 8000 declared as an encrypted tunnel, 2 CPU, 4 GB) | `Y:53-71`, `ecr_modal_env.py:55-122` |
| 9 | `ArchipelagoAgent.setup()`: read `archipelago.json`; sed-patch `start.sh` for missing API keys (offline mode); run the slides-fix script; `nohup /app/tools/start.sh <task_slug>` boots the MCP servers; `pip install` 13 packages as root; get the Modal tunnel URL; poll `/health` then `POST /mcp/ tools/list` (up to 900 s); `chmod -R a+rwX /filesystem`; capture the initial snapshot (if `needs_snapshot`) for later file-diff grading | `A:304-499` |
| 10 | `ArchipelagoAgent.run()`: append `extra_prompt` to the instruction (`A:730-731`), connect to the MCP gateway via FastMCP (`A:1273-1341`), load tools in OpenAI format, flatten single-envelope tools (`flatten_envelope_tools`, `utils.py:407-464`) | `A:733-734` |
| 11 | Build messages `[system, user]`, tokenize **once** with the HF chat template + tools + generation prompt → `prompt_ids` | `A:737-756`, `T:303-321` |
| 12 | **Loop** up to `max_steps` (100 train, 250 eval): (a) `max_tokens = min(per-turn cap, context_left)`; (b) POST token IDs to vLLM `/v1/completions` via LiteLLM `atext_completion` with `return_token_ids=True` and logprobs; (c) get back sampled token IDs and per-token logprobs; (d) decode text; (e) vLLM's reasoning parser then tool-call parser turn text into reasoning, content and tool calls | `A:774-815`, `L:300-347`, `L:409-504`, `T:376-562` |
| 13 | If no tool call: done (final answer). If a `<tool_call>` tag is present but unparseable: inject a corrective *tool* message and retry (max 2 per trajectory) | `A:917-989` |
| 14 | Else execute each tool call over MCP with a 600 s timeout, then truncate oversized results (head 2/3, tail 1/3 of 42,000 chars) | `A:1343-1464`, `tool_result.py:27-98` |
| 15 | Optionally append the context nudge to the last tool message | `A:1043-1057` |
| 16 | `tito.record_step(...)`: append generation tokens (mask 1), then **observation tokens tokenized via a fixed-base template trick** (mask 0) | `A:1061`, `T:148-265` |
| 17 | After the loop (`finally`): save the trajectory; put `tito_tokens`, `tito_loss_mask`, `tito_logprobs` plus messages and timings into `context.metadata`. Raise any stored error (e.g. `ContextLengthExceededError`) after finalizing | `A:1067-1120` |
| 18 | Harbor then runs the **verifier** in the sandbox: `tests/test.sh` → `grade.py` → vendored grading runner → LLM judge per rubric criterion → `/logs/verifier/reward.json` | `README.md` "Grading" (code not shipped) |
| 19 | Back in the generator: read `results.verifier_result.rewards["reward"]`; apply the override rules (below); slice `tito_tokens` into `prompt_ids`/`response_ids` at the first mask-1 token | `G:404-421`, `G:496-519` |
| 20 | Return the trajectory to SkyRL; the per-instance masking pass runs after the whole group completes | `G:307`, `G:571-700` |
| 21 | Trainer: group by uid → GRPO advantage → zero-variance filter → `prompt_mean` loss → one optimizer step per 16 groups → NCCL weight sync to vLLM | section 2 |

### 1.2 Reward override and masking rules (the part that shapes the training signal)

In `_run_tito_trial` (`G:351-480`), two attempts per trial (`MAX_NUM_RETRIES_PER_TRIAL = 2`, `G:53`; `range(2)`):

- `AgentTimeoutError`/`Timeout`/`TimeoutError` → **break, no retry** (`G:407-413`) → `stop_reason="agent_timeout"`.
- `ContextLengthExceededError` → **reward = 0**, trajectory kept and trained on (`G:414-416`).
- No `verifier_result` (judge or infra failure) → retry (`G:417-419`). After both attempts fail → `stop_reason="error"`, `loss_mask=[0]`.
- Missing any of the three TITO keys → retry (`G:426-432`).
- Agent `stop_reason == "length"` (a single turn hit the per-turn `max_tokens` cap with no tool call) → **reward forced to 0 whatever the judge said** (`G:441-443`).
- Then `response_ids` are truncated to `max_seq_len - len(prompt)` (`G:544-546`).
- Overlong filtering (OLF) is applied only if `apply_overlong_filtering` is true (`G:539-540`). It is **false** in both launch scripts.

Group-level masking after the group finishes (`G:571-700`):

- Any trajectory with `stop_reason == "error"` → the **whole group** (all 16) is zeroed (`reward=0`, `loss_mask=0`).
- `agent_timeout` count ≥ `timeout_mask_instance_threshold` (default 2) → whole group zeroed; else only the timed-out rollouts are zeroed.
- Why: a group with an infra-broken task gives biased advantages (the other 15 would all look "better than average" against a fake 0).

A zeroed group has all-equal rewards (0), so SkyRL's zero-variance filter also drops it (`trainer_utils.py:637-684`; a trajectory with `sum(loss_mask)==0` is not "live").

### 1.3 Where TITO bookkeeping happens, and how multi-turn alignment is kept

**TITO (token-in, token-out)** = never convert tokens → text → tokens between the sampler and the trainer. If you do, the tokenizer can split the same text differently (the blog's toy example: generated tokens `0,1,3` = `<`,`search`,`>`, but the text `<search>` may re-tokenize as `2,3`). The trainer would then compute logprobs for tokens the sampler never produced.

The recipe's mechanism (`T:65-265`):

1. **State** = three parallel lists: `tokens`, `loss_mask`, `logprobs`, initialised from the tokenized prompt (mask 0, logprob 0.0) (`T:99-102`).
2. **Strictly appending.** The prompt sent to vLLM at step *k* is exactly `tito.tokens` (`A:788-791`, `messages_tokens=tito.tokens`). Earlier model tokens are never re-rendered through the chat template.
3. **Generation tokens** come straight from vLLM `choice.token_ids` and are appended with mask 1 and the engine's own logprobs (`T:178-181`; `L:336-347` asserts token_ids, logprobs, top_logprobs have equal length).
4. **Observation tokens** (tool results) are the only text that gets tokenized mid-episode. They use a *fixed base* trick (`T:76-91`, `T:183-252`): render a constant dummy conversation `[system, user, assistant-with-tool-call]` plus the new tool message(s) with the generation prompt, and subtract the tokens of the dummy-only render. This gives the template's exact framing for "a tool message that follows an assistant tool call", at O(1) cost per step, with no re-tokenization of history.
5. **Stop-token overlap.** The model's last token is a stop token (`<|im_end|>` on Qwen) that is already in `tokens` (mask 1). Two cases are handled (`T:212-247`): for ChatML/Qwen the delta is re-anchored at the closing `<|im_end|>` so the trailing `\n` the model never emits is recovered, then the duplicated stop token is stripped; for GLM the template starts the tool section with the stop token, so it is stripped.
6. Observation tokens are appended with **mask 0 and logprob 0.0** (`T:249-252`). So the trainer sees one long sequence per trajectory; only model-written tokens carry loss.
7. `check_invariants()` asserts the three lists have equal length (`T:267-272`, called at `A:1094`).
8. The generator cuts the list at the first mask-1 token: everything before is `prompt_ids`, everything after (generation and observations interleaved) is `response_ids` (`G:496-519`).
9. **Consequence of strictly appending:** the model's reasoning from earlier turns stays in context. Qwen's stock chat template strips prior-turn reasoning. This design keeps what was sampled equal to what is trained on, so I infer it is deliberate (inference, not stated in the repo).
10. **Image-returning tools** are dropped from the token stream (`_normalize_tool_messages_for_tito`, `utils.py:155-182`: non-`tool` messages are skipped). The agent is told it is text-only (`DEFAULT_EXTRA_PROMPT`).

Known TITO weak spot (the authors say it too): harness-side retries. The agent LLM retries are all set to 0 in the YAML (`Y:34-37`), so a failed call kills the step instead of silently resampling and breaking bookkeeping.

---

## 2. Complete knob table

Sources: `scripts/run_qwen36_35b_fully_async.sh` (35B), `scripts/run_qwen35_397b_fully_async.sh` (397B), `run_eval.sh` (eval), `run_1gpu_colocated_smoke.sh` (smoke), `archipelago_tito.yaml` (YAML). "Ablated?" = in the blog's ablation table. "Y" = ablated, "N" = not ablated or no evidence, "partly" = ablated inside a combination. Unless stated, both scripts have the same value.

### 2.1 Model, data, schedule

| Knob | 35B | 397B | Plain English | Alternatives | Ablated? |
|---|---|---|---|---|---|
| `MODEL_NAME` | `Qwen/Qwen3.6-35B-A3B` | `Qwen/Qwen3.5-397B-A17B` | Base model; MoE ("A3B" = 3B active parameters per token of 35B total) | any model with a vLLM tool/reasoning parser | N |
| Training context `MAX_MODEL_LEN` / `trainer.algorithm.max_seq_len` | 160,000 | 160,000 | Max tokens (prompt + all turns) per trajectory in training; also `max_input_tokens` seen by the agent | shorter (cheaper) or longer | N |
| Eval context `EVAL_MAX_MODEL_LEN`, vLLM `max_model_len` | 262,144 | 262,144 | vLLM is started at the eval length; train trajectories are capped client-side at 160k | equal to train | N |
| `epochs` | 3 | 3 (UNVERIFIED actual; script default) | passes over the 1,928-task train set | 1 to many | Y (ablation evaluates the epoch-1 ckpt only) |
| Steps trained | **267** (card: `global_step_267`) | UNVERIFIED | ≈ 89 optimizer steps per epoch (inferred: 267/3) | | N |
| `train_batch_size` = `policy_mini_batch_size` | 16 prompts | 16 | Prompts per optimizer step. Fully-async asserts they are equal (`fully_async_trainer.py:~375`), so there is **one gradient update per step** | bigger batch, several minibatches | N |
| `n_samples_per_prompt` | 16 | 16 | Rollouts per prompt (group size). 16×16 = **256 trajectories per step** | 4, 8, 32 | N |
| `trainer.eval_interval` / `ckpt_interval` / `max_ckpts_to_keep` | 20 / 5 / 5 | same | | | N |
| Data | 1,928 expert tasks (`apex-agents-dev-1928`) | same | Not public | | N |
| Eval data | 480 held-out tasks (`apex-agents-eval-480-062926`), 3 passes | same | Public benchmark | | n/a |

### 2.2 Optimizer and loss

| Knob | 35B | 397B | Plain English | Alternatives | Ablated? |
|---|---|---|---|---|---|
| `advantage_estimator` | `grpo` | `grpo` | Advantage = reward minus the group mean | RLOO, GAE (needs a critic) | N |
| `grpo_norm_by_std` | false | false | Do **not** divide advantages by group std (Dr. GRPO style; `ppo_utils.py:1453-1456`) | true = original GRPO | N |
| `policy_loss_type` | `dppo` | `dppo` | Policy-gradient loss variant (see 2.2.1) | `rollout_is` (GLM-5), `cispo`, `reinforce`, `regular`... | **Y** (rows 3 vs 1) |
| `dppo.delta_low` / `delta_high` | 0.15 / 0.15 | 0.15 / 0.15 | DPPO trust-region width in **probability** units (SkyRL default 0.2). `dppo_type` left at default `binary_tv` | 0.05 for binary_kl | N |
| `eps_clip_low` / `eps_clip_high` | 0.5 / 4 | same | Used by the `rollout_is` loss band (0.5, 5.0). Set in the scripts but only the GLM-5 baseline loss reads them; DPPO uses `delta_*` | PPO default 0.2/0.2 | N |
| `loss_reduction` | `prompt_mean` | `prompt_mean` | How per-token losses are averaged (see 2.2.2) | token_mean, sequence_mean, seq_mean_token_sum_norm | **Y** (rows 4 vs 1) |
| `use_kl_loss` | false | false | No KL penalty to a reference model (so no reference model forward pass) | KL k3 with coef 0.001 (SkyRL default is true) | N |
| Entropy bonus | off (default) | off | `use_entropy_loss` is not set; SkyRL default false | | N |
| `zero_variance_filter` (+tol 1e-6) | true | true | Drop groups whose 16 rewards are all equal (no GRPO signal) | off | N |
| `sample_full_batch` | true | true | Keep pulling groups until 16 *non-zero-variance* groups fill the minibatch (async DAPO dynamic sampling) | false | N |
| `lr` | 1e-6 | 1e-6 | Peak LR, full fine-tune. Schedule is SkyRL's default `constant_with_warmup` with `num_warmup_steps=0` on main (0.3.0 UNVERIFIED), so effectively constant | cosine, warmup | N |
| Optimizer | AdamW, betas (0.9, 0.98), `weight_decay` 0.01 | same | β2 = 0.98 reacts faster than the 0.999 default | | N |
| `max_grad_norm` | 1.0 | 1.0 | Gradient clipping | | N |
| `temperature` | 1.0 | 1.0 | Sampling temperature = `trainer.algorithm.temperature` (must match so the trainer's logits are scaled the same) | <1 | N |
| top_p / top_k / min_p | 1.0 / -1 / 0.0 | same | Pure sampling (`Y:44-47`) | | N |
| `apply_overlong_filtering` (OLF) | false | false | If true, mask out context-exceeded rollouts from the loss | | **Y** (full table, run 11/7: -1.5 pts) |
| Adaptive length penalty (ALP) | not in launch scripts | | Coefficients "assistant / environment" on token types; tried 0.25/0.25, 0.1/0.1, 0.25/0.1 | | **Y**, neutral to negative |
| `trainer.fused_lm_head_logprob` | true | **false** | Kernel fusion for logprob computation | | N |
| Sample packing / dynamic micro-batching | `use_sample_packing=true`, `max_tokens_per_microbatch=160000` | same | Pack variable-length sequences into micro-batches of up to 160k tokens (soft cap; one longer sequence goes alone, `config.py:1906-1916`) | fixed samples per micro-batch | N (tuned in Step 2 with a dummy script) |

#### 2.2.1 What the losses do (plain English)

*Importance ratio* r = π_trainer(token) / π_rollout(token): how much more or less likely the trainer now finds the token the sampler picked. In fully-async RL the sampler's weights lag the trainer's, so r ≠ 1 even before the first update. *Clipping* limits how far a single token can pull the update when r is far from 1.

- `rollout_is` (the "GLM-5 loss", GLM-5 report section 4.1.2): `loss = -stopgrad(f(r)) · A · logπ`, where `f(r) = r` if `0.5 < r < 5.0` else **0** (`ppo_utils.py:868-913`, band from `eps_clip_low/high`, `off_policy_correction_utils.py:49-74`). Compares against the *rollout* logprobs (recorded at sampling time), so no extra "old logprob" forward pass is needed.
- `dppo` (DPPO, binary total-variation): compares **probabilities**, not ratios. For a token with positive advantage, keep it only if `p_trainer − p_rollout ≤ 0.15`; for negative advantage keep it only if `p_rollout − p_trainer ≤ 0.15` (`off_policy_correction_utils.py:110-133`, `ppo_utils.py:948-1000`). Intuition: a ratio of 3 on a token with probability 0.001 is harmless (0.003); a ratio of 1.3 on a token with probability 0.7 is a big move (0.21). Ratio clipping treats both the same; DPPO does not.
- **Why both skip the extra forward pass.** `FullyAsyncRayPPOTrainer.__init__` asserts the loss must not need old logprobs "since stale policies are not kept for logprob computation" (`fully_async_trainer.py:~391-400`). At 100k-token trajectories, skipping that pass saves real compute. This is why the baseline is `rollout_is` and not vanilla PPO.

#### 2.2.2 What the aggregation modes do

Mean of per-token losses, three ways (`ppo_utils.py:1219-1282`):

- `token_mean`: one global pool. A 128k-token trajectory has 64× the influence of a 2k one. The blog: "lets whichever prompts rolled out longest dominate the gradient".
- `sequence_mean`: each trajectory's token-mean, averaged. Treats a 2k and a 128k rollout equally per sequence but spreads a long one's loss thin per token.
- `prompt_mean`: token-mean within each group of 16, then average over groups. Each *task* counts equally. Matches what the DAPO objective specifies, per the blog.

### 2.3 Fully-async and systems knobs

*Fully-async (a.k.a. in-flight weight update)* = generation never waits for training. Rollouts keep running while the trainer takes a step, then weights are broadcast to vLLM mid-stream. *Staleness* of a trajectory = how many optimizer steps passed between starting its generation and training on it.

| Knob | 35B | 397B | Plain English | Alternatives | Ablated? |
|---|---|---|---|---|---|
| `fully_async.enabled` | true | true | | synchronous (every step waits for the slowest rollout) | N |
| `max_staleness_steps` | 3 | 3 | Capacity rule: `(max_staleness + current_step) × mini_batch − (accepted + running)` groups may be submitted (`_compute_capacity_unlocked`, `fully_async_trainer.py:~187`). SkyRL default 4 | 0 = on-policy-ish | N |
| `num_parallel_generation_workers` | 64 | 64 | Concurrent *groups* = `mini_batch × (staleness+1)` = 16×4. Each group = 16 rollouts, so up to 1,024 rollouts in flight | | N |
| `rate_limit.max_concurrency` | **550** | **300** | Max concurrent trials. Blog: set to the lower of the KV-cache ceiling and the staleness ceiling ((3+1)×16×16 = 1,024). The systems (KV cache) ceiling bound in both runs | | N (systems tuning) |
| `rate_limit.trajectories_per_second` | 3 | 3 | Token bucket on trial *starts*. SkyRL requires ≥ 1.0 | | N |
| `clear_kv_cache_on_weight_sync` | false | false | Reuse the stale prefix cache after weight sync; the generator salts the cache key with `weight_version` (`G:251-265`) | true ("ResetKV") | **Y** (full table run 2: no help) |
| Inference engines × TP | 10 × TP 8 (script) | 12 × TP 8 | vLLM replicas. **The blog says 12:4 for 35B, but the script defaults are 10:4** (script comment: "550 = 660 × 10/12") | | N |
| Training nodes | 4 × 8 GPUs | 8 × 8 GPUs | | | N |
| Megatron parallelism | TP 8, EP 8, CP 1, PP 1, ETP 1 | TP 4, EP 16, CP 2, PP 4, ETP 1 | TP = tensor, EP = expert (MoE), CP = context (sequence split), PP = pipeline | | N (swept overnight in Step 2) |
| Hardware | "14 usable H100 nodes" (comment) | 20 × 8 × H200 | 35B ≈ 112 GPUs; 397B ≈ 160 GPUs | | n/a |
| `gpu_memory_utilization` | 0.85 | **0.93** | vLLM memory fraction. 0.93 relies on KV-offload-during-sync that is not in 0.3.0 (script header: lower to ~0.84 if OOM) | | N |
| Optimizer CPU offload | true, fraction 1.0 | true, fraction 1.0 | Optimizer state in host RAM; "harbor trials add ~370 GB" of host RAM (`:36-37` comment) | | N |
| Router policy | `sticky_least_loaded` | same | All turns of one trajectory go to the same vLLM replica (prefix-cache reuse) via `session_id` | | N |
| Weight sync | NCCL, in-flight | same | | CUDA-IPC (colocated smoke test) | N |
| Checkpoints | local disk | **S3** (`$S3_PATH`) | "S3 checkpointing is a must at 397B" | | n/a |
| Tool-call parser / reasoning parser | `qwen3_xml` / `qwen3` | same | vLLM parsers (YAML default is `glm47`/`glm45`, from an older GLM run) | | N |
| `gdn_prefill_backend` | triton | triton | Qwen3.5/3.6 are "GDN hybrid" models (Gated DeltaNet linear-attention layers) | | N |

### 2.4 Harness, timeouts, retries

| Knob | Train value | Eval value | Meaning | Ablated? |
|---|---|---|---|---|
| `max_steps` (max turns) | 100 (`Y:20`) | **250** (`run_eval.sh:66`) | Hard cap on agent turns. No wrap-up logic at the cap; the loop just ends and the verifier grades current state | N |
| Per-turn `max_tokens` (`LLM_MAX_PER_TURN_TOKENS`) | 50,000 (35B); **40,000** (397B) | not set (only the remaining-context cap) | A turn that hits this cap with no tool call → reward forced to 0 | N |
| `AGENT_TIMEOUT` | 3600 s (script) / 3500 (YAML default) | | Harbor kills the agent loop | N |
| `override_setup_timeout_sec` | 1200 s | | `setup()` incl. boot and MCP readiness | N |
| MCP readiness timeout | 900 s | | `A:514` | N |
| `tool_call_timeout` | 600 s | | per tool call (`Y:21`); on timeout the model gets an error message and continues | N |
| `sandbox_timeout_secs` | 6000 | | Modal sandbox lifetime | N |
| LLM call timeout | 1800 s | 2000 s | per `/completions` call | N |
| `max_timeout_retries` / `max_rate_limit_retries` / `max_transient_retries` | 0 / 0 / 0 | | "disable retries for local vLLM" (`Y:34-37`); backoffs in `llm.py` (5 s, 30 s, 5·2^n + jitter 5 s) exist but are unused here | N |
| Trial retries | 2 attempts (`G:53`) | | Not for agent timeouts, and not for context overflow | N |
| MCP reconnect | one reconnect on fatal MCP error; connect retried 3× with 5/10 s backoff | | `A:999-1019`, `A:1224-1254` | N |
| Tool-result truncation | 42,000 chars (28,000 head + 14,000 tail) | same (`run_eval.sh:86`) | See section 4 | N (blog lists it as a harness fix) |
| Context nudge ratio `tito_budget_warning_ratio` | **0.2** | **null (off)** | See section 4 | **Y** |
| `tito_repair_unparsed_tool_calls` | true, 2 attempts | | See section 4 | N |
| `gui_enabled` | default True (`A:135`) | | Full individual-tool surface, not consolidated meta-tools | N |
| `use_hints` | false | | Per-verifier hints not shown to the agent | N |
| Sandbox size | 2 CPU, 4096 MB | | `Y:59-60` | N |
| `timeout_mask_instance_threshold` | 2 | 2 | See section 1.2 | N |

### 2.5 Judge settings

| Knob | Value | Evidence |
|---|---|---|
| Judge model | "default a Gemini model via `GOOGLE_API_KEY`", env `GRADING_MODEL` | README:107-109. **Exact model name UNVERIFIED** (not in repo; lives in the vendored runner) |
| Judge location | inside the sandbox, `tests/test.sh` → `grade.py` | README "Grading" |
| Judge key | `GOOGLE_API_KEY`, forwarded to trial processes (`G:216-227`); if missing, reward 0 with a warning | |
| Judge rate-limit handling | **UNVERIFIED** (blog claims round-robin keys plus backoff; not in the shipped code) | section 5 |

### 2.6 Smoke test (for scale reference)

`run_1gpu_colocated_smoke.sh`: Qwen3.5-0.8B (override: 9B), 1 GPU, batch 2×2, 2 steps, `MAX_MODEL_LEN=16384`, per-turn 4,096, tool result 8,000 chars, `MAX_CONCURRENCY=4`, `colocate_all=true`, synchronous `main_tito_harbor_train` entrypoint, dppo + prompt_mean, no async. README says "validated".

---

## 3. The ablation table, as text

Setup (table caption, `assets/full_ablation_table.md`): Qwen3.6-35B-A3B; every run evaluated at its **epoch-1 checkpoint** (global step ≈ 87-88), **3 passes** over the held-out 480 tasks, mean ± std over the 3 passes. Rows ranked by mean reward. "/" means same as baseline (token_mean, GLM-5 `rollout_is` loss, no nudge/OLF/ALP). Evals run **without the nudge**, so the nudge effect is training-time only. "# ctx len exceed" = per pass, count of rollouts that overran the window. Harness here is older than the final headline harness ("Absolute scores ... lower than our headline results").

Abbreviations: **ALP a/e** = adaptive length penalty with assistant/environment coefficients; **OLF** = overlong filtering; **ResetKV** = clear the KV cache on every weight sync.

| Run (full table) | What it changed vs baseline | Mean reward % | Pass@1 % | Avg turns | Avg tokens | Tokens/turn | Tool-call success % | ctx exceed (3 passes) |
|---|---|---|---|---|---|---|---|---|
| Untrained model | none, no training | 22.74 ± 1.04 | 9.10 ± 1.26 | 16.80 ± 0.13 | 87,703 ± 1,233 | 882.9 ± 19.0 | 96.60 ± 0.28 | 4 / 4 / 3 |
| **1. Baseline** (ep1, gs87) | token_mean + `rollout_is` (GLM-5) loss, no nudge, no OLF, no ALP | 28.69 ± 0.80 | 13.12 ± 1.63 | 21.21 ± 0.27 | 77,462 ± 873 | 834.0 ± 14.7 | 98.37 ± 0.32 | 0 / 0 / 0 |
| **2. ResetKV** | baseline + clear KV on every weight sync | 30.57 ± 1.75 | 14.86 ± 1.22 | 25.19 ± 0.51 | 86,522 ± 156 | 852.4 ± 13.9 | 98.40 ± 0.03 | 1 / 0 / 0 |
| **3. DPPO** (ep1, gs88) | DPPO instead of GLM-5 loss | 29.03 ± 0.45 | 13.96 ± 0.21 | 32.40 ± 0.66 | 87,124 ± 876 | 587.5 ± 13.1 | 97.16 ± 0.22 | 0 / 1 / 0 |
| **4. prompt_mean** | prompt_mean aggregation | **32.54 ± 1.19** | **16.74 ± 0.79** | 32.12 ± 0.64 | 95,792 ± 581 | 837.8 ± 8.2 | 95.88 ± 0.02 | 1 / 2 / 3 |
| **5. Nudge** | context nudge during training | 31.64 ± 0.68 | 15.69 ± 1.18 | 38.31 ± 0.64 | 96,297 ± 1,144 | 685.8 ± 5.8 | 97.31 ± 0.18 | 0 / 1 / 2 |
| **6. DPPO + ALP** | DPPO, ALP 0.25/0.25 | 28.12 ± 0.75 | 13.26 ± 0.48 | 24.99 ± 0.70 | 83,829 ± 391 | 765.2 ± 18.6 | 97.53 ± 0.06 | 0 / 0 / 1 |
| **7. DPPO + ALP + OLF** | DPPO, ALP 0.25/0.25, OLF | 30.00 ± 1.20 | 15.49 ± 0.87 | 25.77 ± 0.46 | 95,683 ± 663 | 844.3 ± 10.6 | 96.34 ± 0.14 | 2 / 1 / 0 |
| **8. DPPO + ALP + nudge** | DPPO, ALP 0.25/0.25, nudge | 27.24 ± 0.59 | 13.26 ± 0.52 | 25.20 ± 0.15 | 83,999 ± 1,427 | 813.8 ± 4.2 | 97.51 ± 0.18 | 0 / 1 / 1 |
| **9. prompt_mean + ALP** | prompt_mean, ALP 0.25/0.25 | 30.85 ± 0.99 | 16.11 ± 0.79 | 35.80 ± 1.10 | 88,535 ± 1,509 | 620.3 ± 8.4 | 97.90 ± 0.58 | 1 / 0 / 0 |
| **10. DPPO + prompt_mean + nudge** (**hero config**) | DPPO + prompt_mean + nudge | 31.81 ± 0.81 | 16.11 ± 0.43 | 35.99 ± 0.44 | 101,441 ± 790 | 775.3 ± 8.4 | 97.74 ± 0.14 | 0 / 3 / 4 |
| **11. DPPO + prompt_mean + nudge + OLF** | + overlong filtering | 30.30 ± 0.50 | 14.72 ± 0.43 | 32.25 ± 0.74 | 103,034 ± 1,541 | 794.1 ± 22.7 | 94.60 ± 0.27 | 0 / 2 / 2 |
| **12. DPPO + prompt_mean + nudge + ALP 0.1/0.1** | + ALP 0.1/0.1 | 30.93 ± 0.22 | 16.18 ± 1.18 | 43.77 ± 0.30 | 95,546 ± 796 | 549.8 ± 6.5 | 97.78 ± 0.17 | 1 / 0 / 0 |
| **13. DPPO + prompt_mean + nudge + ALP 0.25/0.1** | + ALP 0.25 (assistant) / 0.1 (env) | 31.60 ± 1.54 | 15.07 ± 1.27 | 44.96 ± 1.16 | 110,082 ± 1,029 | 761.2 ± 5.3 | 98.41 ± 0.11 | 2 / 3 / 1 |

Blog's Table 1 (6-row subset, different numbering): Untrained 22.74 / turns 16.80 / tok-per-turn 882.9 / success 96.60; 1 Baseline 28.69 / 21.21 / 834.0 / 98.37; 2 prompt_mean 32.54 / 32.12 / 837.8 / 95.88; 3 DPPO 29.03 / 32.40 / 587.5 / 97.16; 4 Context nudge 31.64 / 38.31 / 685.8 / 97.31; 5 DPPO+prompt_mean+nudge 31.81 / 35.99 / 775.3 / 97.74.

**Reading it honestly.**

- Effect sizes the blog states: prompt_mean +3.85 (32.54 vs 28.69); nudge +2.95; DPPO +0.34 (within noise, "score within noise of each other"); OLF −1.5 (run 11 vs 10: 30.30 vs 31.81 = −1.51); ALP neutral or negative.
- The std is across **3 evaluation passes of one trained checkpoint**, not across training seeds. There is one training run per arm, so run-to-run training variance is unmeasured. The ±1-3 point noise the authors quote is evaluation noise only (**my observation**).
- DPPO's clearest effect is behavioural: turns 21.2 → 32.4 and tokens/turn 834 → 588.
- The "# ctx len exceed" column is small (0-4 of 480) in every row, so the nudge's claimed mechanism (fewer context blow-ups) is hard to see in eval, where it is off anyway. The blog's mechanism is about training-time signal; the training-time context-overflow rate is not reported (**UNVERIFIED**).

**Headline results (not ablations)** from the eval-traces card and blog Tables 2-4:

| Model | MeanReward % | Pass@1 % |
|---|---|---|
| Qwen3.6-35B-A3B untrained (Archipelago) | 28.69 ± 1.29 (card; blog ±1.2) | 13.96 ± 1.46 (blog 13.97) |
| Qwen3.6-35B-A3B-Mercor | 38.69 ± 0.57 (blog ±0.49) | 22.71 ± 0.83 (blog ±0.95) |
| Qwen3.5-397B-A17B untrained | 31.29 ± 1.98 | 16.11 ± 1.48 |
| Qwen3.5-397B-A17B-Mercor | 43.18 ± 0.93 | 27.29 ± 1.04 |

The blog and card disagree slightly on some stds (different std definitions? **UNVERIFIED**).

Held-out harness (OpenCode, no MCP; blog Table 2): 35B 26.22 / 12.50 → 37.93 / 22.15 (+11.71 / +9.65); 397B 28.92 / 15.07 → 37.62 / 21.94 (+8.7 / +6.87).
Terminal-Bench 2.1 (Terminus-2, 3 passes): 35B 44.57 ± 2.85 → 50.94 ± 3.04; 397B 50.56 ± 2.66 → 55.43 ± 2.83.
HLE / GPQA (no regression): 35B HLE 21.07 → 21.95, GPQA 84.51 → 84.51; 397B HLE 28.93 → 29.72, GPQA 87.54 → 88.55.
Blog claim, relative: "improved Pass@1 by 70% relative, from 16.11% to 27.29%" (27.29/16.11 = 1.69).
Blog claim on tool use: the 35B learns to rely on code execution far more than MCP tools; the 397B stays with MCP. Plausible reason offered: Qwen3.6 got heavier agentic post-training (**blog hypothesis**).

---

## 4. The agent harness

### 4.1 System prompt (`A:48-74`, verbatim structure)

"You are an AI assistant that completes tasks by reasoning and using tools." with sections: *Think Before Acting* (before tool calls, explain reasoning in 1-3 sentences: what you learned, what you do next and why; "Don't over-explain"), *Tools* (generic mention of file management, code execution, documents, spreadsheets), *Workflow* (analyze → use tools → when done, give the final answer as text with no tool call), *Rules* (show calculations; finish with text and no tool calls). It is short and generic. The tool list comes from the MCP servers, not the prompt.

### 4.2 Task-instruction suffix (`DEFAULT_EXTRA_PROMPT`, both scripts, identical)

Appended to the task instruction (`A:730-731`). It says, in substance:

- You are text-only; image tools return nothing, so do not call them. If the info is only in an image, say it is inaccessible.
- To run code call `code_execution_code_exec` with the shell command in a `code` argument, and always write the argument name explicitly.
- Spreadsheets: `excel_read_tab` shows only computed values; for questions about structure or formulas, find the `.xlsx` with `filesystem_search_files` and re-read with openpyxl (`data_only=False` for formulas, `True` for values).
- PDFs with charts or tables: `pdfs_read_pdf_pages` flattens 2-D layout; instead re-extract with `pdfplumber` (`extract_tables()` or `extract_text(layout=True)`) or camelot/tabula and cross-check.
- Many Python packages are preinstalled; `pip install` does not work (HOME read-only), use `pip install --target=` if you must.

This is where "nudge the model to use pdfplumber" from the blog lives. It is a hand-written patch for specific tool defects found by reading traces.

### 4.3 Tools exposed

- One MCP **gateway** (`streamable-http`, `<tunnel>/mcp/`, `A:1185-1196`) fronting per-world servers. `metrics_helper.py:34-46` lists the buckets: `calendar, chat, code_execution, excel, filesystem, mail, pdfs, powerpoint, word` (the standard 9) plus legacy `stirrup_code_execution`, `web_search`. Tool names are `{server}_{tool}` (e.g. `code_execution_code_exec`, `excel_read_tab`, `pdfs_read_pdf_pages`, `filesystem_search_files`).
- The per-world server list comes from `/app/tools/mcp.json` in the image (`A:436-465`). Servers that fail to start are silently absent (`A:1312-1329`, with a TODO for a readiness gate).
- `gui_enabled=True` (default) means the full individual tool set; the code comment says LLM agents work "better with fewer, consolidated meta-tools" (`GUI_ENABLED=false`) but the recipe does not switch it. **Mercor's choice here is not explained.**
- Single-envelope tools (one `input`/`request` parameter holding a model) are flattened for the model and re-wrapped at dispatch (`utils.py:407-486`). Saves ≈ 23k tokens of tool schema per prompt (from the docstring) and lets the qwen3_xml parser type arguments natively.
- Tool-arg container fix: JSON-stringified lists/dicts are re-parsed (`coerce_stringified_container_args`, `utils.py:297-338`).
- External-data servers use real API keys when present (`FMP_API_KEY`, `TERRAPIN_API_KEY`), otherwise are forced into cached offline mode via `sed` on `start.sh` (`A:353-397`). So training-time tool behaviour depends on which keys the operator has. Missing keys with no offline mode get a dummy value and the server may fail at runtime.

### 4.4 Context nudge (`A:80-84`, `A:1034-1057`)

- **Trigger.** After each tool-execution step, compute `remaining = max_context − len(tito.tokens) − num_gen − est_obs_tokens`, where `est_obs_tokens` is the tokenized length of the tool-result text (an estimate; template framing is omitted, so slightly optimistic). If `remaining ≤ ratio × max_context` (0.2 × 160,000 = **32,000 tokens**) the notice fires.
- **Text.** `[SYSTEM NOTICE] You are almost out of context budget (~{pct}% of the context window remains). Limit the number of tool calls and provide your final answer soon.`
- **Placement.** Appended to the content of the last `role=tool` message of that step (`A:1143-1166`), so it enters the token stream as observation tokens (mask 0). The model sees it but is not trained to produce it.
- **Repetition.** No flag stops it re-firing at every later step. Inferred from code; the parameter comment says "one-shot".
- **Percentage not absolute.** Blog: because it fires at a percentage, it "absorbs the train-eval context-length mismatch slightly" (train 160k vs eval 262k). At eval (262k) the nudge is off (`run_eval.sh:67`, `TITO_BUDGET_WARNING_RATIO=null`).

### 4.5 Tool-result truncation (`tool_result.py`)

Char-based, not token-based. If text length ≤ 42,000 chars, untouched (≈95% of calls per the docstring). Otherwise keep the first 28,000 and last 14,000 chars and insert `[TRUNCATED: tool returned N chars (~N/4 tokens), showing first 28.0K and last 14.0K chars. Please use more specific queries to access full data. ...]`. Non-text blocks pass through. The docstring derives the original 48K from "220K token context window / 16.3 mean tool calls per trial"; the 220K figure does not match the 160k/262k used now. The launch scripts use 42K (**different from the 48K in the docstring**).

### 4.6 Retry on parse failure (`A:917-964`, `T:391-408`)

If the model produced no parsed tool call **and** the content contains `<tool_call>` **and** the turn was not cut by `max_tokens` **and** fewer than 2 repairs were used, the agent injects a synthetic `role=tool` message (`tool_call_id="repair_{step}"`):

> "Your previous message contained a <tool_call> block that could not be parsed as a valid tool call. Re-issue the tool call using the exact required tool-call format. If instead you intended to finish the task, reply with your final answer and do NOT include any <tool_call> block."

It must be a `tool` role message so it survives `_normalize_tool_messages_for_tito`, which drops non-tool roles. A `<tool_call>` without `</tool_call>` is flagged `parse_error` (`T:391-401`).

### 4.7 Wrap-up logic

There is no forced final-answer step. Four ways a rollout ends:

1. No tool call and clean stop → finished, graded.
2. Max steps (100 train / 250 eval) → loop exits, `finalized=False`; the verifier still runs and grades the sandbox files and whatever final text exists. The agent's final text may be absent.
3. Context exhausted (top-of-loop guard `A:781-787`, or generation consumed the whole remaining budget `A:898-915`) → `ContextLengthExceededError` → **reward 0** in training (`G:414-416`).
4. Turn truncated at the per-turn cap with no tool call → `stop_reason="length"` → reward forced 0 (`G:441-443`).

The nudge is the only soft wrap-up. Both the cutoff cases give 0, so the nudge converts "ran out of room" into "answered with whatever I had", which is usually better than 0.

---

## 5. Reward and grading

**What the repo shows.** Each task dir has `tests/verifiers.json` (rubric criteria, LLM-judged, hidden from the agent), `golden_responses.json`, `grade.py`, a vendored copy of the Archipelago grading runner (pinned commit `79668ba`), and `test.sh` (README:62-77, 100-111). After the agent finishes, Harbor runs `test.sh` in the sandbox; the runner judges the agent's output (and a snapshot diff of `/filesystem` if `needs_snapshot`) against each criterion with an LLM judge and writes `reward.json`. The generator reads `verifier_result.rewards["reward"]` (`G:421`).

**Binary or fractional?** The final reward is **fractional in [0, 1]** (card: "rewards are fractional, in [0, 1]"). Each rubric criterion is binary. The scoring method in the *public* Archipelago repo that matches is `apex_v1_grade_score`: `final_score = passed_count / total_count`, where a criterion passes if its score ≥ 0.99 (`external/archipelago/grading/runner/scoring_methods/apex_v1_grade_score/main.py`). **That the task's vendored copy uses this method is UNVERIFIED** (the clone is `e85b505`, newer than `79668ba`; other scoring methods exist such as `task_score_unweighted`, which subtracts a capped universal penalty).

**Definitions in this project.**
- *Mean reward* = average of the fractional reward over all trials.
- *Pass@1* = fraction of trials with reward **exactly 1.0**, i.e. every criterion passed (card). It is a strict "perfect task" rate. Pass@1 (≈13-27%) is much lower than mean reward (≈29-43%) because partial credit is common.
- Do not confuse with SkyRL's `eval/all/pass_at_n` (any reward > 0).

**Judge errors.** Verifier error statuses in the runner can void the run (`runner/utils/ungradeable.py` convention, `grading/README.md`), and a verifier error makes these scoring methods raise. In the recipe a missing `verifier_result` triggers a trial retry (`G:417-419`), and after 2 failures the whole group is zeroed (`G:616-621`). Judge flakiness therefore costs trials and can discard groups, not silently label rollouts 0. If `GOOGLE_API_KEY` is absent, the generator warns the grading "will fail (reward 0)" (`G:226-227`).

**Judge rate limits.** The blog: "RL at 800+ concurrent rollouts hits rate limits hard. Round-robin across judge API keys if needed and retry with backoff, as in agents/llm.py." What I can verify: `llm.py:102-216` retries *agent* LLM calls with backoff; the recipe forwards **one** `GOOGLE_API_KEY` (`G:216-227`, `common.py:59-67`); no multi-key rotation code exists in the repo. The rotation, if it exists, is inside the vendored grader or an internal gateway (the public Archipelago settings mention `LLM_GATEWAY_API_BASE`/`LITELLM_PROXY_*`, `grading/runner/utils/settings.py:125-180`). **UNVERIFIED.**

**Grading hazards the authors found.** Tasks graded by diffing file snapshots were "much harder to overfit" than final-answer-only tasks; fixing the file-extraction tool ("a third-party file-diffing tool", Reducto key `REDUCTO_API_KEY` is forwarded, `G:221`) made them learnable. `needs_snapshot` tasks need `MERCOR_DOCUMENT_API`/`_KEY`.

---

## 6. External artifacts

### 6.1 `mercor/ApexAgentsRecipe-ApexAgents480-EvalTraces` (HF API plus the page's public HTML; the raw README is gated)

- Gated "auto" (you must accept terms; I did not log in or request access). License tag `cc-by-4.0`, but the gate text and card say **evaluation only; training, fine-tuning, or parameter fitting is forbidden; crawling or scraping is forbidden.** Same restriction as the canonical `mercor/apex-agents`. Total 22.6 GB; last modified 2026-09-01.
- 12 tarballs, 3 runs × 4 sets: `Qwen3p5-397B_{trained,untrained}_traces/*_run{1,2,3}.tar.gz` (trained ≈ 2.1-2.3 GB each, untrained ≈ 1.0 GB); `Qwen3p6-35B_trained_traces/global_step_267_pass{1,2,3}.tar.gz` (≈ 2.9 GB each); `Qwen3p6-35B_untrained_traces/..._run{1,2,3}.tar.gz` (≈ 1.4 GB each).
- Per-trial layout: `<task_name>__<trial_id>/{config.json, result.json, trial.log, agent/{trajectory.json, tito_transitions.json, start.log, tito_debug.txt}, verifier/{reward.json (reward plus per-verifier judge grades and rationales), grade_log.txt, test-stdout.txt, reward.txt}, artifacts/manifest.json}`. `tito_transitions.json` is the training-format rollout (token IDs, logprobs).
- Harness for these evals: Archipelago MCP agent in a Harbor-style runner, `max_steps=250`, temperature 1.0, top_p 1.0, top_k disabled, 262k context.
- Reported numbers: section 3. A snippet in the card computes mean reward and Pass@1 from `verifier/reward.json`.
- **Implication for Aaryan.** The traces embed rubric criteria and judge rationales, so he must not train on them. Reading and analysing them to learn how rollouts look is within "model evaluation", but check the terms yourself before any use beyond that.

### 6.2 Model cards

- `mercor/Qwen3.6-35B-A3B-Mercor` and `mercor/Qwen3.5-397B-A17B-Mercor`: not gated; **Apache-2.0** (card front-matter); `qwen3_5_moe`, `image-text-to-text`, tags `skyrl, reinforcement-learning`. The README is one sentence plus a blog link ("RL post-trained ... on APEX-Agents off-the-shelf datasets"). No hyperparameters, step counts or numbers on the card.
- 35B: 26 safetensors shards plus a separate `model-visual.safetensors`, 35,107,181,936 BF16 parameters. 397B: 94 shards plus `model-vision-extra.safetensors`, 396,802,360,816 BF16 parameters. These are **full-weight** checkpoints (not adapters). The vision tower is carried over (training used `language_model_only=True`, so the vision weights are untouched; inferred).
- Final 35B checkpoint = `global_step_267` (from the traces dataset). The 397B step count is **UNVERIFIED**.

---

## 7. Licence implications of the recipe repo

Facts: `apex-skyrl-recipe` has no `LICENSE` file (I listed the repo; only `README.md`, `pyproject.toml`, `.gitignore`, `.pre-commit-config.yaml`, code, assets, scripts). Siblings are Apache-2.0: archipelago, harbor, skyrl, tinker, tinker-cookbook (all five have `LICENSE` with the Apache text). The checkpoints are Apache-2.0 per their cards. The traces are CC-BY-4.0 plus the eval-only restriction.

I am not a lawyer; this is the general rule. With no licence, default copyright applies: **all rights reserved by Mercor.** GitHub's Terms of Service give anyone a right to *view* and *fork within GitHub* public repos, nothing more.

| Action | Allowed? |
|---|---|
| Read it, learn from it, discuss it in an interview | Yes. Ideas, architecture and algorithms are not copyrightable (copyright covers the expression: the actual text and structure of the code) |
| Fork on GitHub (the button) | Yes, per GitHub ToS |
| Clone and run locally for personal study | Gray area; commonly done; no explicit grant. Mercor clearly intends people to use it ("a complete, public recipe", "release the full training script") but intent is not a licence |
| Copy files or substantial code into your own public repo | **Not permitted without permission.** Do not do it |
| Re-implement the same ideas in your own code | Fine. Write from your understanding, with your own structure and names |
| Quote short excerpts with attribution in notes or write-ups | Generally fine as commentary |

Practical recommendation: treat it as a **reference**, write your own agent/generator, and cite the repo. Several pieces are independently reusable under Apache-2.0: SkyRL's `fully_async_trainer`, losses and rate limiter, Harbor's `Trial`, Archipelago's `content_blocks_to_messages` and `is_fatal_mcp_error` (the recipe's `utils.py:59-60` says these are copied from Archipelago, so use the Apache-licensed originals). If he wants to copy something exactly, he can open an issue asking Mercor to add a licence. Public repos on GitHub *can* be asked this.

---

## 8. DECISIONS

Aaryan's regime throughout: small model, LoRA on Tinker (hosted, so no control over parallelism, weight sync or inference), no local GPU, tens to low hundreds of dollars, Harbor tasks on Modal. Each block is evidence-based; where I give a recommendation it is labelled **My take**.

### D1. Full fine-tune vs LoRA
- **Decision.** Which parameters to update.
- **Options.** Full-parameter (Megatron), LoRA/adapters.
- **What Mercor did.** Full fine-tune: released checkpoints are full BF16 weights (HF API: 35.1B/396.8B params). LR 1e-6 (script).
- **Tool default.** SkyRL/Megatron full fine-tune. Tinker is LoRA-only (**from your brief; confirm in the Tinker docs**).
- **How practitioners decide.** LoRA when memory/budget bound; for RL, small-rank LoRA tracks full fine-tune surprisingly well because RL updates carry few bits per sample (the "LoRA Without Regret" argument from Thinking Machines; **UNVERIFIED, not read here**). It needs a *much higher* LR (the Tinker cookbook defaults are 4e-5 with rank 32 in `recipes/rl_loop.py`; `lora_rank=32` in other recipes).
- **At your scale.** Forced choice. Do **not** copy the 1e-6. Start from the cookbook LR for LoRA and calibrate (`tinker_cookbook/lr_calibration`, `lr_multipliers.json` exist in the clone).
- **Interview line.** "I used LoRA because RL needs little capacity per update and a managed API makes the compute problem go away, but I re-tuned the LR upward by about 40× because 1e-6 is a full fine-tune number."

### D2. Base model
- **Decision.** Which model to train.
- **Options.** Dense small (0.8B-9B), small MoE (35B-A3B), large MoE.
- **What Mercor did.** Qwen3.6-35B-A3B for all the science; Qwen3.5-397B-A17B for the hero run. Smoke test used Qwen3.5-0.8B/9B (`run_1gpu_colocated_smoke.sh`). Blog: "the only real difference between a 35B run and a 397B run is the RL systems work".
- **Tool default.** None.
- **Practitioners.** Pick a model that already does tool calling with a reasoning mode, so the base success rate is non-zero (RL needs some rollouts to succeed). Untrained 35B had 22.74% mean reward and 9.1% Pass@1.
- **At your scale.** A model whose base success on your tasks is neither ~0 nor ~100. A tiny model on long-horizon office tasks may give almost all-zero groups, which the zero-variance filter discards, leaving no signal. Check the base pass rate **before** spending on training. The overfitting run (D16) is the cheap test.
- **Interview line.** "I chose the model by measuring its untrained pass rate on my tasks, because GRPO only learns from groups with mixed outcomes."

### D3. Harness (agent loop) and tool surface
- **Decision.** What the agent can do and how it talks to tools.
- **Options.** MCP tools; code-only (bash/read/write); hybrid.
- **What Mercor did.** MCP gateway with 9+ servers (full individual tools, `gui_enabled=True`) plus a `code_execution_code_exec` tool; tested transfer to a held-out OpenCode harness (no MCP, code only): the 35B gain barely dropped (+10.0 → +11.7 MeanReward) but the 397B's did (+11.9 → +8.7), per blog Table 2.
- **Tool default.** Harbor ships many agents; Mercor wrote its own (`BaseAgent` subclass) to match Archipelago's loop agent.
- **Practitioners.** Train on the harness you will deploy; check transfer.
- **At your scale.** A code-first harness (bash plus files) is far cheaper to host: no MCP servers or world images. Mercor's own data shows the small model drifted to code execution anyway.
- **Interview line.** "I trained on the harness I would deploy, and I measured transfer to a second harness, since RL gains can be welded to the scaffold."

### D4. TITO approach
- **Decision.** How to avoid token mismatch between sampler and trainer.
- **Options.** (1) Drive `/completions` with token IDs yourself; (2) ask `/chat/completions` to return token IDs (`return_token_ids`); (3) a proxy that translates and tracks tokens.
- **What Mercor did.** Option 1, `agents/tito.py` (strictly-appending token list; fixed-base observation tokenization). Blog explains why not 2: it "does not address misalignment (2)", so trajectories splinter into many sequences.
- **Tool default.** SkyRL's TITO proxy is "coming soon" (issue 1959 in the blog).
- **Practitioners.** Mismatch bugs are a leading cause of silent RL failure. A typical check is a trainer-vs-sampler logprob difference (blog Figure 4: mean < 0.03 healthy).
- **At your scale.** On Tinker the sampling API takes token IDs and returns tokens + logprobs, so the recipe's own `_sample_tinker` shows it is natural: you hold the token list, the service never re-tokenizes. You still must keep your own invariant: prompt tokens = exactly the earlier tokens, with observations appended through one fixed template path.
- **Interview line.** "I never detokenize in the loop; I append sampled token IDs and render only tool outputs through the template, so what is trained on is byte-for-byte what was sampled."

### D5. Policy loss
- **Decision.** The surrogate objective and its off-policy correction.
- **Options.** PPO/GRPO clip, GLM-5 `rollout_is`, DPPO (binary-TV/KL), CISPO, GSPO, REINFORCE-style.
- **What Mercor did.** Compared `rollout_is` vs `dppo`: tie on score (29.03 vs 28.69, "within noise"), DPPO shifted behaviour (more, shorter turns). Chose DPPO with δ=0.15 on both sides for the hero runs.
- **Tool default.** SkyRL main now defaults to `dppo` and `prompt_mean`; the config comments list `rollout_is`, `cispo`, etc.
- **Practitioners.** Under async, use losses that compare against the *rollout* logprobs (no old-policy pass). Fully-async SkyRL asserts this.
- **At your scale.** Tinker offers `importance_sampling, ppo, cispo, dro, gspo, stable_reinforce, custom` (SDK source); no DPPO/`rollout_is`. If you run **synchronously** (one update per fresh batch, little staleness) the choice matters less. **My take:** start with `importance_sampling` or `cispo`; do not burn budget replicating DPPO unless you do async.
- **Interview line.** "Both losses compared were within noise on reward, so I picked the one that matched my staleness regime; DPPO's probability-difference mask is a more sensible trust region than a ratio clip for low-probability tokens."

### D6. Loss aggregation
- **Decision.** token_mean vs sequence_mean vs prompt_mean.
- **What Mercor did.** prompt_mean; the **largest measured single effect** (+3.85 points, 32.54 vs 28.69). Rationale: trajectories span 2k-128k tokens.
- **Tool default.** SkyRL main defaults to prompt_mean. Older frameworks default to token_mean.
- **Practitioners.** Dr. GRPO normalizes by a constant; DAPO's objective is group-level.
- **At your scale.** If your trajectories vary in length 10× or more, prompt_mean matters. It is just arithmetic, so implement it on your side (compute per-group token means and scale advantages) if Tinker's built-ins lack it. **UNVERIFIED** whether Tinker exposes per-datum weights; look at `loss_fn_inputs`.
- **Interview line.** "With long-tailed trajectory lengths, a global token mean lets the longest rollout dominate, so I weight every task equally."

### D7. Advantage: std normalization, KL, entropy
- **Decision.** GRPO std-norm, KL to a reference model, entropy bonus.
- **What Mercor did.** `grpo_norm_by_std=false`, `use_kl_loss=false`, no entropy bonus (scripts). **No ablation of any of these** in the blog.
- **Tool default.** SkyRL ships KL on by default (coef 0.001 in `config.py`) while std-norm is off by default.
- **Practitioners.** Dr. GRPO, DAPO and most current open recipes drop KL and std-norm. Std-norm over-weights near-solved/near-failed tasks.
- **At your scale.** KL would need a reference-model forward pass (extra cost). Follow Mercor: none. Watch entropy and response length as the guard instead.
- **Interview line.** "No KL, no std normalization, because the reference pass costs compute and std normalization up-weights tasks with tiny reward spread; I monitored entropy as a collapse alarm."

### D8. Group size and batch size
- **Decision.** `n_samples_per_prompt`, prompts per step.
- **What Mercor did.** 16 × 16 = 256 trajectories per step, one optimizer step per step. Not ablated.
- **Practitioners.** Larger groups raise the chance a hard task has a mixed group; typical 8-64.
- **At your scale.** Cost per step scales linearly. With ~25-30% of tasks dropped as zero-variance (my estimate: 267 steps over 3 epochs of 1,928 prompts ≈ 89 steps × 16 = 1,424 kept of 1,928 per epoch ≈ 26% dropped; **inferred**), you need to over-sample. Consider 8 samples × 8-16 prompts to start, accepting a noisier gradient.
- **Interview line.** "Group size sets how likely a task is to yield a learning signal; I sized it to the base success rate and the budget, not to the 16 in the paper."

### D9. Learning rate and optimizer
- **Decision.** LR, betas, clipping.
- **What Mercor did.** 1e-6, AdamW (0.9, 0.98), wd 0.01, clip 1.0; constant schedule (main default). Not ablated.
- **At your scale.** LoRA needs a bigger LR (D1). Keep clip 1.0. The 0.98 β2 is a tuned choice with no stated evidence.
- **Interview line.** "LR is the one knob I re-derived rather than copied, since the adapter and full-weight parameterizations need LRs an order of magnitude or more apart."

### D10. Sync vs fully-async, and staleness
- **Decision.** Whether the trainer waits for rollouts.
- **What Mercor did.** Fully-async with in-flight weight updates, `max_staleness_steps=3`; blog: "to minimize the effect of stragglers", citing AReaL and others. Rollouts take up to an hour (agent timeout 3600 s).
- **Tool default.** SkyRL default staleness 4.
- **Practitioners.** Long-tail agent rollouts make sync training waste GPUs.
- **At your scale.** On Tinker you do not own GPUs, so GPU idleness is not your cost; wall-clock and API pricing are. A **synchronous** loop (sample a batch, train, repeat) is far simpler and avoids stale-policy bugs. Latency tails (waiting for the slowest sandbox) cost time, not dollars (unless sandboxes bill by the second; they do on Modal).
- **Interview line.** "Async fixes straggler idle time on owned GPUs; on a managed API that problem is not mine, so I chose synchronous training and kept off-policy correction out of the picture."

### D11. Concurrency ceiling
- **Decision.** How many rollouts run at once.
- **What Mercor did.** 550 (35B), 300 (397B); "the lower of" a KV-cache ceiling and a staleness ceiling (3+1)×16×16 = 1,024. KV ceiling bound.
- **At your scale.** Your ceilings are different: Tinker's sampler rate limits and Modal's concurrent-sandbox quota and your wallet. Each rollout holds a sandbox for up to an hour, so 256 concurrent rollouts at a few cents per sandbox-hour adds up (**no price verified; check Modal's pricing**). Start at 16-32 concurrent.
- **Interview line.** "Concurrency should be set by the binding resource; for me that was sandbox cost and API rate limits, not KV cache."

### D12. Context length and per-turn limits
- **Decision.** Training window, eval window, per-turn cap.
- **What Mercor did.** 160k train / 262k eval; per-turn cap 50k (35B) / 40k (397B); mean trajectory ≈ 77-110k tokens (`avg tokens` column). Tool results truncated to 42k chars.
- **Tool default.** None.
- **At your scale.** 100k-token trajectories are likely unaffordable and may exceed what a small model handles. Shorter-horizon tasks (≤ 32k) are the realistic target. The truncation and nudge mechanisms still apply, scaled.
- **Interview line.** "I sized the context window to the shortest horizon that still exercises tool use, because trajectory length multiplies everything: cost, staleness, and failure rate."

### D13. Context nudge
- **Decision.** Inject a wrap-up warning near the context limit.
- **Options.** None; nudge at X% remaining; compaction/summarization; hard cut.
- **What Mercor did.** Nudge at 20% remaining. Isolated effect +2.95 (31.64 vs 28.69) measured with the nudge **off at eval**, so it is a pure training effect. Context-exceeded rollouts get reward 0 (no partial credit), so a nudge reduces zeros.
- **Tool default.** Off (`tito_budget_warning_ratio=None`).
- **At your scale.** Cheap (a string and a counter). Worth keeping. Remember: the model sees the nudge during training but is not trained on those tokens (mask 0), so at deployment the nudge must also be present or behaviour may shift (**my observation**).
- **Interview line.** "The nudge turns a guaranteed zero into a chance of partial credit, which creates reward variance exactly where long rollouts would otherwise be wasted."

### D14. Overlong handling (OLF) and length penalty (ALP)
- **What Mercor did.** OLF false in scripts; adding OLF cost 1.5 points (run 11 vs 10); ALP neutral to negative at 0.25/0.25, 0.1/0.1, 0.25/0.1. Blog: "Composer 2's finding" is consistent. Possible reasons offered: horizon too short, coefficients untuned.
- **Practitioners.** DAPO uses overlong filtering and soft punishment, but this setup counts overlong as 0 reward and trains on it.
- **At your scale.** Skip both. Give reward 0 to context-overflow and train on it, as Mercor does.
- **Interview line.** "I tested the standard length-control tricks and they did not help, so I left them out rather than add complexity."

### D15. Reward design and judge
- **Decision.** Binary vs fractional reward; which judge; how to protect from judge failure.
- **What Mercor did.** Fractional reward (passed criteria / total, probable) from an in-sandbox LLM judge (Gemini; exact model **UNVERIFIED**). Forced 0 for context overflow and for per-turn truncation. Infra/judge errors mask the whole group.
- **Tool default.** Harbor expects `reward.json`/`reward.txt`.
- **Practitioners.** Rubric-based fractional rewards give denser signal than all-or-nothing. Judge noise is a known risk (reward hacking, inconsistency).
- **At your scale.** Judge calls cost money: 256 rollouts per step × (number of criteria) calls (**no estimate verified**). Prefer **programmatic** verifiers where the task allows (exact match on a file or number), or a cheap judge. Run the same judge on the base model first to measure score variance (D2). Keep the "void the group on grader error" rule, because it protects advantage estimates.
- **Interview line.** "I use rubric fractions for density, but I treat grader failures as missing data, not zeros, since a fake zero poisons the group baseline."

### D16. Overfit test before spending
- **What Mercor did.** 32 tasks (each with non-zero variance offline), batch 32 × 8 samples, synchronous; "if you cannot overfit a handful of tasks, an end-to-end run has no chance". This surfaced the file-diff grader problem.
- **At your scale.** The single most valuable cheap experiment. Do it first with 8-16 tasks.
- **Interview line.** "I proved the pipeline can learn at all on a tiny set before scaling, because failing there means a bug, not a hyperparameter."

### D17. Error handling (retries, masking)
- **What Mercor did.** 2 trial attempts; no retry on agent timeout; any error masks the group; ≥2 timeouts masks the group; one timeout masks only itself; LLM-call retries zero. Blog: "Put a timeout on everything", "Classify every remaining error as fail-the-trial vs. retry", drive non-model errors "as close to zero as possible" before training.
- **At your scale.** Same policy, because Tinker plus Modal introduce more transient failures than a local cluster. Log the error rate as a first-class metric.
- **Interview line.** "I never let infrastructure noise reach the gradient: errors are either retried or the whole group is dropped."

### D18. Rollout location (where the agent loop runs)
- **What Mercor did.** On the GPU/Ray nodes (one Ray task per rollout, one process each, for MCP client isolation), with sandboxes on Modal. Blog: it "could equally run inside the environment sandbox, in a separate container, or on other CPU nodes".
- **At your scale.** The loop runs on your Mac (or a small VM) and calls Tinker for tokens and Modal for tools. Process isolation per rollout still advisable; the Mac has no GPU need, but 24 GB RAM and your network bandwidth bound concurrency (**UNVERIFIED limits**).
- **Interview line.** "The agent loop is I/O-bound, so it lives on cheap CPU; only sampling and gradient steps need accelerators."

### D19. Sandbox provider and image strategy
- **What Mercor did.** Modal sandboxes from per-*world* ECR images (one image per simulated company, many tasks per image), 2 CPU / 4 GB, secret `aws-ecr-oidc` for pull auth, port 8000 tunnel for MCP.
- **Tool default.** Harbor supports Modal, Daytona and others; base `ModalEnvironment` has no ECR tunnel support, hence the recipe's `EcrModalEnvironment` subclass.
- **At your scale.** No ECR images. Use Harbor's standard Docker-image path on Modal (arm64 Mac, no KVM: build images remotely). Whether Harbor's built-in Modal environment exposes what you need without the subclass is **UNVERIFIED**; check `harbor/environments/modal.py`.
- **Interview line.** "Environment images are per world, not per task, so startup cost is amortized across tasks that share a world."

### D20. Evaluation protocol
- **What Mercor did.** 480 held-out tasks, 3 passes, mean ± std; epoch-1 checkpoint for ablations; temperature 1.0; 250 max steps; 262k context; no nudge. Authors: single passes are noisy (±1-3 points); "treat differences within ~1 point as ties."
- **At your scale.** With fewer tasks the noise is larger. Use a fixed eval set of ≥100 tasks × 3 passes; report both mean reward and strict Pass@1; do not claim wins under ~2 points. Remember the ablation std measures eval noise only, not training-seed noise.
- **Interview line.** "I reported mean ± std over repeated passes and treated sub-noise differences as ties; I also separated eval noise from training-seed noise."

### D21. Trace reading and harness repair before RL
- **What Mercor did.** Ran the untrained model, read traces, fixed environment defects (missing packages, PowerPoint tool returning None, PDF 2-D flattening). Harness fixes alone moved the base 22.74 → 28.69 mean reward (blog); "roughly what one epoch of training would have bought on the unfixed harness".
- **At your scale.** Best return on money: fixing a harness bug costs nothing; RL costs money. Budget a day for this.
- **Interview line.** "Before RL I read traces and fixed the environment, since an RL run will happily learn to route around a broken tool."

### D22. Which Mercor choices to NOT copy at your scale
Short list, **My take**, with reasoning from the above:
- Fully-async plus staleness (D10).
- DPPO specifically (D5: not in Tinker's list).
- The numeric LR (D1).
- 160k context (D12).
- 16-wide groups (D8), unless the budget allows.
- Gemini judge on 1,928 tasks (D15), without cost estimates.

And **what to copy**: prompt_mean (D6), no KL / no std-norm (D7), a nudge (D13), error-masking policy (D17), the overfit test (D16), trace-reading (D21), strict Pass@1 plus mean reward (D20), and the "truly minimal" version in section 9.

---

## 9. Option for "truly simplest, as-little-as-needed" (per your CLAUDE.md #14)

Smallest replication that still teaches the core ideas:

1. 8-16 tasks with a programmatic verifier (no LLM judge), code-only harness, 16-32k context.
2. Synchronous loop, one optimizer step per batch; group size 8; prompt_mean aggregation; no KL, no std-norm; a nudge at 20% remaining.
3. Zero-variance groups dropped; errors void the group.
4. Overfit test first; then eval before/after on a held-out slice with 3 passes.

This hits the recipe's most evidenced decisions (aggregation, nudge, TITO, masking) and defers its most expensive ones (async, 100k contexts, LLM judge).

---

## 10. Things I could not check (UNVERIFIED list)

- Exact judge model name and whether judge calls use multiple rotated keys (vendored runner not shipped).
- Whether the vendored grader uses `apex_v1_grade_score` (pinned `79668ba`, clone is `e85b505`).
- 397B step count, wall-clock and cost; the 35B wall-clock and cost. The blog gives none.
- SkyRL 0.3.0 (`b8a5caaa`) behaviour vs main for defaults (LR scheduler, `sample_full_batch`, loss defaults). I read main.
- Whether the 12:4 vs 10:4 inference-to-training split in the blog vs script is a typo or a different run.
- The 28.69 coincidence (untrained fixed-harness vs trained baseline).
- Tinker LoRA-only status, per-datum weighting support, pricing and rate limits (I did not read Tinker docs beyond SDK type files; no calls made).
- Eval-trace tarball contents (gated; I only used the public card and file listing).
- Blog figures for pass@1/pass@16/entropy curves, overfit run and logprob diff (images; I did not extract numbers).

---
---

# ADDENDUM (scope addition: every small decision, loss masking, harness detail, failure classification)

Line refs for scripts: `S35` = `scripts/run_qwen36_35b_fully_async.sh`, `S397` = `scripts/run_qwen35_397b_fully_async.sh` (its line numbers are within a few lines of `S35`; I give the `S35` line and note differences), `EV` = `scripts/run_eval.sh`, `Y` = `harbor_trial_config/archipelago_tito.yaml`, `SK` = SkyRL main files (pin `9cbb1bc`).

## A1. Exhaustive small-knob table (including the ones nobody would ablate)

Every `--key=value` the 35B script passes, plus the defaults that silently apply. "Not set" = the script does not pass it, so SkyRL's default applies (read from main; 0.3.0 UNVERIFIED).

### A1.1 Sampling and rollout

| Knob | Train | Eval | Where |
|---|---|---|---|
| Rollout `temperature` | 1.0 (`TEMPERATURE`) | 1.0 | `S35:131`, `:173`, `:200`; `EV:60`, `:89`. Passed twice on purpose: to the agent's LLM calls and to `trainer.algorithm.temperature`, which scales trainer logits (must match the sampler) |
| `top_p` | 1.0 | 1.0 | `Y:45` |
| `top_k` | -1 (off) | -1 | `Y:46` |
| `min_p` | 0.0 | 0.0 | `Y:47`. Note: Tinker's `SamplingParams` has no `min_p` (`llm.py:373-381` comment), so it would be silently dropped there |
| `logprobs` | 1 (per-token logprob of the sampled token; top_logprobs is also requested via `setdefault("logprobs", 5)` and asserted present, `llm.py:331`, `:343`) | same | `Y:48` |
| Per-turn `max_tokens` | `min(LLM_MAX_PER_TURN_TOKENS, context_left)`; 50,000 (35B) / 40,000 (397B) | only the context-left cap (not set) | `S35:143`, `S397:~142`, `llm.py:300-304`, `A:788-802` |
| Max context | 160,000 (`MAX_MODEL_LEN`; `max_input_tokens` and `max_output_tokens` both set to it, so the agent's "window" is the full 160k) | 262,144 | `S35:43`, `:171-172`; `EV:45`, `:87-88`; `G:368-371` |
| vLLM `max_model_len` | 262,144 (so the engine is already at eval length during training) | 262,144 | `S35:44`, `:242` |
| Max turns | 100 | 250 | `Y:20`; `EV:66`, `:84` |
| `session_id` / `cache_salt` | UUID per attempt; `weight_version=<n>` | same | `G:356-361`, `G:265`; `A:198-210` |
| `n_samples_per_prompt` | 16 | `eval_n_samples_per_prompt` default 1 (so 3 "passes" = 3 separate eval runs, not 3 samples) | `S35:74`; `EV:33`, `:141`; `SK config.py:1722` |
| Seed (trainer) | 42 (default `trainer.seed`) | | `SK config.py:1839`. Not set in any script |
| Seed (sampling) | **not set anywhere** → rollouts are not reproducible; temperature 1.0 sampling plus async scheduling makes any two runs differ | | grep: no `seed` in recipe |
| `stop` tokens | taken from the model's `generation_config.json` (fallback: config.json plus tokenizer EOS) | | `T:106-135` |
| Thinking mode | whatever the Qwen chat template and the `qwen3` reasoning parser do by default; recipe passes no `enable_thinking` flag. Reasoning tokens are generated tokens, so they are trained (mask 1) | | `T:176-181`; `S35:109` |

### A1.2 Optimizer, schedule, loss constants

| Knob | 35B / 397B | Where |
|---|---|---|
| `lr` | 1.0e-6 | `S35:135`, `:208` |
| Adam betas | [0.9, 0.98] | `S35:138`, `:209` |
| Adam eps | **not set**; Megatron/PyTorch default (1e-8), UNVERIFIED | none |
| `weight_decay` | 0.01 | `S35:136`, `:210` |
| `max_grad_norm` | 1.0 | `S35:137`, `:211` (SK default also 1.0, `config.py:236`) |
| LR scheduler | not set → `constant_with_warmup`, `num_warmup_steps=0` → **flat 1e-6 from step 1** | `SK config.py:245-247` |
| `dppo.delta_low/high` | 0.15 / 0.15 | `S35:126-127`, `:198-199` |
| `dppo_type` | not set → `binary_tv` | `SK config.py:1155` |
| DPPO log-ratio hard clip | 20.0 (`SAMPLER_LOG_RATIO_CLIP`): a token with \|log r\| > 20 gets zero weight | `SK off_policy_correction_utils.py:12`, `:141` |
| `eps_clip_low/high` | 0.5 / 4 (band (0.5, 5.0) for `rollout_is`; DPPO does not use them) | `S35:132-133`, `:203-204` |
| `off_policy_correction.*` (TIS) | not set → `tis_ratio_type=None` (off) | `SK config.py:1175-1178` |
| `advantage_batch_normalize` | not set → false | `SK config.py:1199` |
| `use_kl_loss` / `use_kl_in_reward` | false / not set (false in EV) | `S35:129`, `:202`; `EV:110-111` |
| `use_entropy_loss` | not set → false | `SK config.py:1186` |
| `zero_variance_filter_tol` | 1e-6 | `S35:207` |
| `gamma`, `lambd` | not set (1.0; only matter for GAE) | `SK config.py:1295-1298` |
| Mixed precision | not set → param bf16, reduce fp32 | `SK config.py:247-251` |
| `use_sample_packing` | true | `S35:222` |
| `max_tokens_per_microbatch` | 160,000 (35B and 397B; smoke 16,384) | `S35:75`, `:255` |
| `fused_lm_head_logprob` | true (35B) / **false** (397B) | `S35:223`; `S397:132`, `:221` |
| `empty_cuda_cache` | true | `S35:221` |
| Optimizer offload | true, fraction 1.0; flags `overlap_cpu_optimizer_d2h_h2d`, `use_precision_aware_optimizer`, `optimizer_cpu_offload` all = true | `S35:111-112`, `:217-220` |
| `balance_dp_tokens` | not set → false | `SK config.py:1917` |
| `recompute_old_logprobs_per_minibatch` | not set → true, but irrelevant: DPPO/rollout_is never read old logprobs | `SK config.py:1929`; `fully_async_trainer.py:~391-400` |
| `micro_*_batch_size_per_gpu` | not set in the async scripts (ignored because `max_tokens_per_microbatch>0`); set to 1 in `EV:105-106` | `SK config.py:1906-1911` |
| `flash_attn` | not passed in the train script; `true` in `EV:113` | |

### A1.3 Schedule, checkpoint, eval cadence

| Knob | Value | Where |
|---|---|---|
| `epochs` | 3 | `S35:228` |
| `eval_interval` | 20 steps | `S35:224` |
| `eval_before_train` | False | `S35:225` |
| `ckpt_interval` | 5 steps (also at the last step of each epoch) | `S35:226`; `fully_async_trainer.py:~655-660` |
| `max_ckpts_to_keep` | 5 | `S35:227` |
| `resume_mode` | `latest` unless `RESUME_PATH` is set (then `from_path`) | `S35:63-67`, `:229` |
| `hf_save_interval` | not set (-1: no HF export during training) | `SK config.py:1858` |
| Eval script: `eval_batch_size` 480, `ckpt_interval` 999, `epochs=2` (inert for eval), `eval_interval=10` (inert) | | `EV:34`, `:103`, `:114-118` |
| Eval concurrency | 240 (vs 550/300 in training) | `EV:53` |
| Eval cluster | 2 train nodes + 4 engines × TP 4 (`EV:54-57`); `gpu_memory_utilization` 0.9 | `EV:50-57` |
| Logger | wandb; project `apexagents-rl` | `S35:230-231` |
| NCCL / startup timeouts | `SKYRL_WORKER_NCCL_TIMEOUT_IN_S=3600`, `SKYRL_RAY_PG_TIMEOUT_IN_S=1800` ("first-launch timeouts": uv env build, TE JIT, vLLM warm-up on cold nodes) | `S35:33-34` |
| Misc env | `CUDA_DEVICE_MAX_CONNECTIONS=1`, `NVTE_FUSED_ATTN=0` (disables fused attention in TransformerEngine; no reason given) | `S35:26-27` |

### A1.4 Harness, trial and sandbox constants (all of them)

| Knob | Value | Where |
|---|---|---|
| `AGENT_TIMEOUT` (`override_timeout_sec`) | 3600 s (script) overrides YAML 3500 | `S35:145`, `:165`; `Y:16` |
| `override_setup_timeout_sec` | 1200 | `Y:17` |
| `timeout_multiplier` | 1.0 | `Y:11` |
| `tool_call_timeout` | 600 s | `Y:21` |
| `store_all_messages`, `store_reasoning_in_messages` | true, true (so `all_messages` goes into metadata and is used for tool-success metrics) | `Y:22-23`; `A:872-875` |
| `use_hints` | false | `Y:26` |
| `tito_dump_transitions` | true (default; writes `tito_transitions.json`) | `A:148` |
| `llm_kwargs.timeout` | YAML 1200, script overrides to 1800 (train) / 2000 (eval) | `Y:43`; `S35:144`, `:174`; `EV:65` |
| `max_*_retries` | 0 / 0 / 0 (agent defaults 3/5/3 are overridden) | `Y:34-37`; `A:127-129` |
| LLM retry backoffs (unused at 0) | timeout 5 s, rate-limit 30 s, transient 5·2^n s, jitter 5 s | `llm.py:102-110` |
| `tool_result_max_chars` | 42,000 → head 28,000 (`*2//3`), tail 14,000 | `S35:147`, `:170`; `A:1439-1447` |
| `tito_budget_warning_ratio` | 0.2 train / null eval | `S35:148`; `EV:67` |
| `tito_max_repair_attempts` | 2; `tito_repair_unparsed_tool_calls` true | `A:178-179` |
| `preinstall_packages` | 13 packages: pandas, openpyxl, numpy, python-docx, PyPDF2, xlrd, pdfplumber, pymupdf, pypdf, python-pptx, pillow, pytesseract, xlsxwriter; `pip install` timeout 300 s, non-fatal | `A:87-101`, `A:677-705` |
| `gui_enabled` | True default | `A:135` |
| MCP reconnect | 3 connect attempts, base delay 5 s doubling; tool-load: 3 attempts, 60 s each, with reconnect between | `A:1224-1254`, `A:1289-1308` |
| MCP disconnect timeout | 10 s | `A:1256-1271` |
| MCP readiness | `/health` poll every 3 s, then `tools/list` every 5 s, total timeout 900 s | `A:510-559` |
| Snapshot capture | 120 s; initial snapshot skipped if `needs_snapshot=false` | `A:587-598`, `A:494-499` |
| `start.sh` launch exec timeout | 30 s | `A:422` |
| `chmod -R a+rwX /filesystem` | 60 s | `A:486-489` |
| Sandbox | Modal, 2 CPU, 4096 MB, `delete: true`, `sandbox_timeout_secs` 6000, encrypted port 8000, region `us-east-1` for ECR | `Y:53-71` |
| `download_agent_logs` | false | `Y:76` |
| `verifier.disable` | false | `Y:73-74` |
| `MAX_NUM_RETRIES_PER_TRIAL` | 2 (attempts, i.e. one retry) | `G:53`, `G:351` |
| Ray trial task | `num_cpus=0.2`, `num_gpus=0` | `G:56` |
| `timeout_mask_instance_threshold` | 2 | `common.py:48`; `EV:61` |
| Rate limit | 3 trials/s, max concurrency 550 / 300 (eval 240) | `S35:118-119`; `EV:52-53` |
| Judge env forwarded | `GOOGLE_API_KEY`, `FMP_API_KEY`, `TERRAPIN_API_KEY`, `REDUCTO_API_KEY`, `HF_TOKEN`, `MODAL_TOKEN_*` | `G:216-225`; `common.py:59-67` |

## A2. Loss masking, precisely

### A2.1 Which tokens get gradient

**Only tokens the policy sampled.** Everything else in the sequence is mask 0.

| Token type | `loss_mask` | `rollout_logprob` | Where |
|---|---|---|---|
| System prompt, task instruction, tool schemas (rendered by the chat template), generation-prompt header | 0 | 0.0 | `T:99-102`; `tokenize_initial_prompt` `T:303-321` |
| Assistant output: reasoning (`<think>` block), visible text, tool-call XML, **and the final stop token** | **1** | real logprob from vLLM | `T:178-181`; `T:161-163` doc ("We keep it in generation (mask=1, real logprob)") |
| Tool result text (truncated), template framing around it (`<|im_start|>user\n<tool_response>...`), the "\n" after `<|im_end|>` | 0 | 0.0 | `T:249-252` |
| Context nudge text (appended to the last tool message) | 0 (it is part of an observation) | 0.0 | `A:1053`, `T:249-252` |
| Repair message ("Your previous message contained a <tool_call> block...") | 0 | 0.0 | `A:933-949` |
| Image-workaround user messages | not tokenized at all | | `utils.py:164-168` |

So the model is trained on its own reasoning, its tool-call syntax, and its final answer, and **not** on what the environment returned or what the harness injected. One consequence (my observation): the malformed turn that triggered a repair is itself mask 1 and **is trained on** with the trajectory's final reward, even though it was a parse failure.

**How the mask survives multi-turn.** One flat sequence per trajectory: `[prompt (0s)] [gen_1 (1s)] [obs_1 (0s)] [gen_2 (1s)] [obs_2 (0s)] ...`. `loss_mask` is parallel to `tokens` and `logprobs` (`T:99-102`, invariant `T:267-272`). The generator slices at the first `1` (`G:496-519`). From the trainer's view, the "response" contains the interleaved observation tokens with mask 0; they are still fed through the model forward (the transformer needs them as context) but contribute no loss. In SkyRL the mask tensor becomes `training_input["loss_mask"]` (`SK trainer.py:957-1020`) and is applied inside the loss reduction.

**Why not split into one sequence per turn?** Blog option 2 ("does not address misalignment (2) ... splinters into multiple training sequences, hurting systems performance"). The flat sequence costs one forward over up to 160k tokens but keeps one prefix cache and one gradient per rollout.

### A2.2 Truncated, over-length, and special-stop trajectories

| Case | Reward | `loss_mask` | Trajectory in batch? | Where |
|---|---|---|---|---|
| Context window exhausted (top-of-loop guard, or one generation filled the remaining budget) | **0** (override, even if the judge would give partial credit) | **kept** (unless `apply_overlong_filtering`, which is false) | yes | `A:781-787`, `A:898-915`; `G:414-416`, `G:526-540` |
| Final `response_ids` longer than `max_seq_len - len(prompt)` (a trailing tool result pushed it over) | as above | tokens and mask both **cut** to the cap (`[:max_response_tokens]`) | yes | `G:530-546` |
| Per-turn cap hit with no tool call (`stop_reason="length"`) | **0** (override) | kept; code comment: "takes priority over context_length so it is not masked out by overlong filtering — we want to train on it" | yes | `G:437-443`, `G:521-527` |
| Max steps reached (100) without a final answer | whatever the verifier gives (grader still runs on the sandbox state) | kept | yes | `A:774`; no special case in `G` |
| OLF on (ablation only): `stop_reason=="context_length"` | 0 | **all zeros** (masked out) | yes but inert | `G:538-540` |

So the default policy for over-length is "**punish, don't hide**": give 0 and train on it, which pushes the policy away from rambling. The ablation that masked them (OLF) lost 1.5 points.

### A2.3 Errored / failed trials: retry, zero-reward, or drop? (the "don't over-rely on masking errors" point)

The code does **all three, in order**:

1. **Retry** (first line of defence). Up to 2 attempts per trial (`G:351`). A missing verifier result, a missing TITO key, or any exception triggers `continue` (`G:417-419`, `G:431-432`, `G:449-451`). Agent timeouts do **not** retry (`G:411-413`).
2. **Neutral placeholder** if both attempts fail: `prompt_ids=[0]`, `response_ids=[0]`, `loss_mask=[0]`, `reward=0`, `rollout_logprobs=[0.0]`, `stop_reason="error"` (or `"agent_timeout"`) (`G:465-480`).
3. **Group-level masking** after the group completes (`G:571-635`): any `error` → all 16 get `_zero_out` (`stop_reason="error"`, `loss_mask=0`, `reward=0`, logprobs 0, `G:603-607`, `G:616-621`). Timeout count ≥ 2 → same. 1 timeout → only that rollout zeroed; the other 15 train normally (`G:630-635`).

**It is "mask with zero loss", not "delete from the batch".** The rows stay as all-zero-mask sequences (shape preserved). What happens next, from reading SkyRL:

- GRPO advantage uses group mean/std over `rewards` (`ppo_utils.py:1434-1456`); a zeroed group has rewards 0 → advantage 0 (std-norm is off), and loss mask 0 anyway → **no gradient** from it.
- `zero_variance_filter` treats a trajectory as *live* only if `sum(loss_mask) > 0`, and a group is dropped only if it has **more than 1 live** rollout with equal rewards (`trainer_utils.py:637-684`). A fully errored group has **0 live** rollouts, so it is **kept**, not dropped (code comment: "groups with <=1 live trajectory ... are always kept").
- Consequence (derived from code, **not verified in a run**): under `sample_full_batch`, `_has_nonzero_variance_group`-style check returns `len(kept_indices) > 0` (`fully_async_trainer.py:~838-850`), which is true for a masked group, so **an errored group counts toward the 16 "kept" groups of the minibatch** and contributes zero gradient. Under `prompt_mean`, `num_prompts = len(prompt_boundaries)` (`ppo_utils.py:1277-1282`), so such a dead group probably **dilutes the other groups' loss weights** (each group is weighted `1/num_prompts`). If so, an infra error rate of e.g. 10% silently lowers the effective step size by about 10%. **UNVERIFIED** whether `prompt_boundaries` includes fully masked groups; check `trainer.py:1041` and `:1602`.
- This is the concrete meaning of the blog's "Do not rely on 'masking errors during RL' too much": a masked error is not a retry. It wastes the whole 16-rollout generation cost, may dilute the step, and biases which tasks are trained on (tasks that tend to error, e.g. heavy worlds, are systematically under-represented).

Metrics emitted so you can see the rate: `generate/num_error_trajectories`, `num_masked_instances`, `num_timeout_trajectories`, `num_instance_with_timeouts_unmasked`, `num_traj_masked_individually` (`G:694-698`).

### A2.4 DPPO's token mask

Separate from `loss_mask`. Built per token, **no gradient through the mask**, from trainer logprobs vs *rollout* logprobs (`ppo_utils.py:948-1000`):

1. `ratio = exp(logp_trainer − logp_rollout)`.
2. Under `no_grad`: `keep_positive = (p_trainer − p_rollout) ≤ δ_high` and `keep_negative = (p_rollout − p_trainer) ≤ δ_low` (binary TV; `off_policy_correction_utils.py:121-124`).
3. `keep` = `keep_positive` where advantage > 0, `keep_negative` where advantage < 0, **True where advantage == 0** (`ppo_utils.py:~985`).
4. `loss = −(ratio · advantage · mask)`. Dropped tokens get zero gradient. Kept tokens use the raw ratio as a weight (no clamp in the loss) and a hard zero where |log ratio| > 20 (`off_policy_correction_utils.py:141`).
5. Then `loss_mask` is applied in `reduce_loss` and the `prompt_mean` scaling is applied to advantages beforehand (`apply_loss_reduction_to_advantages_minibatch`, `ppo_utils.py:1219-1282`).
6. Logged: `clip_ratio` = fraction of live tokens with `mask == 0`.

Meaning: a token that already became ≥ 0.15 more likely under the trainer than the sampler stops being pushed up (positive advantage); a token already ≥ 0.15 less likely stops being pushed down (negative advantage). The mask is **asymmetric by advantage sign**, which is the key difference from PPO's symmetric clip.

For the GLM-5 baseline the equivalent is the band `0.5 < r < 5.0` (hard zero outside, `ppo_utils.py:868-913`).

### A2.5 Zero-variance groups: filtered or kept at zero advantage?

Two code paths, and the recipe uses the first:

| Path | Behaviour | Where |
|---|---|---|
| Fully-async with `sample_full_batch=true` (**the recipe's setting**) | Zero-variance groups are **dropped**; the trainer keeps pulling groups until it has 16 non-zero-variance ones; dropped groups free capacity, are marked consumed (**not regenerated**, including on resume), and are only used for logging (`reward_dropped/...`). If the epoch runs out of prompts mid-minibatch, the partial batch is **discarded** and the epoch ends | `fully_async_trainer.py:860-910`; `SK config.py:1357-1366` |
| Synchronous trainer with `zero_variance_filter=true` (not the recipe's main path) | Groups are **kept but loss-masked to all zeros** (`[0]*len(mask)`), counted in `reward/num_zero_variance_filtered` | `SK trainer.py:1197-1212` |
| Neither (`zero_variance_filter=false`) | Kept; advantage is exactly 0 for them with `grpo_norm_by_std=false` (mean-subtracted), so they add no gradient but still enter the `prompt_mean` denominator | `ppo_utils.py:1453-1456` |

Practical effect on training: a dropped group still **cost a full generation** (16 rollouts of ~100k tokens plus 16 sandboxes plus 16 judge calls) for nothing. The data supports ~26% waste (inferred: 1,928 tasks → ≈ 89 steps/epoch × 16 = 1,424 kept → ≈ 504 dropped per epoch, assuming each dropped group is also consumed). Dropped groups also change which tasks the model sees: **easy-always-pass and hard-always-fail tasks vanish from the epoch** (and never return within it).

Also note `sample_full_batch=true` **requires** `zero_variance_filter=true` (asserted, `fully_async_trainer.py:~379-383`).

## A3. The agent harness, in detail

### A3.1 Full system prompt text

`A:48-74`, complete (it is short, so verbatim):

```
You are an AI assistant that completes tasks by reasoning and using tools.

## Think Before Acting

Before making tool calls, briefly explain your reasoning in 1-3 sentences:
- What you learned from the previous step
- What you're doing next and why

Don't over-explain. Be concise but show your thinking.

## Tools

You have access to various tools for file management, code execution, reading documents, spreadsheets, and more. Use the tools provided to complete the task.

## Workflow

1. Analyze the task and identify what information or actions are needed
2. Use available tools to gather information, read files, and execute actions
3. When done, provide your final answer as a text response (no tool call)

## Rules

- Show your work for calculations
- When you are done, respond with your final answer as text without any tool calls
```

(`system_prompt` is an agent kwarg; the scripts do not override it, so this is what runs, `A:212`.) The user turn = the task's `instruction.md` text as Harbor passes it, plus `\n\n` plus `DEFAULT_EXTRA_PROMPT` (text in section 4.2). Optional hints are off. The task instruction itself is **not public** (training data); the public 480 tasks include sample prompts on the APEX-Agents leaderboard.

### A3.2 Tool list and schemas

**Honest limit.** The recipe repo does not contain tool schemas. They are produced at runtime by the MCP gateway inside each world image (`/app/tools/mcp.json`, `A:436-465`) and flattened by `flatten_envelope_tools` (`utils.py:407-464`). I cannot dump them without booting a Modal sandbox (forbidden here) or reading the gated traces. What I can verify:

1. **Runtime name prefixes** (from `metrics_helper.py:34-46`, `A:1320`): `calendar_*, chat_*, code_execution_*, excel_*, filesystem_*, mail_*, pdfs_*, powerpoint_*, word_*`, legacy `web_search_*`, `stirrup_code_execution_*` (`run_shell`). Names mentioned in the prompt/code: `code_execution_code_exec` (argument `code`, a shell command), `excel_read_tab`, `pdfs_read_pdf_pages` (takes `pages`, a list), `pdfs_read_page_as_image`, `filesystem_search_files`, `*_read_image`. The envelope example in `utils.py:365-366` shows `excel_read_tab(input: ReadTabRequest)` and `code_exec(request: CodeExecRequest)`.
2. **Server-side tool modules** in the public Archipelago repo at `e85b505` (newer than the images used; the names may differ from what the agents saw, and the directory names differ from the runtime prefixes, e.g. `spreadsheets` vs `excel_`):
   - code: `code_exec`, `python_exec`
   - filesystem: `eml_reader, get_directory_tree, get_file_metadata, list_files, read_image_file, read_text_file, search_file_contents, search_files`
   - documents (word): `create_document, read_document_content, get_document_overview, add_content_text, edit_content_text, delete_content_text, apply_formatting, comments, header_footer, page_margins, page_orientation, add_image, modify_image, read_image, delete_document`
   - spreadsheets (excel): `create_spreadsheet, read_tab, read_csv, list_tabs_in_spreadsheet, add_tab, delete_tab, add_content_text, delete_content_cell, edit_spreadsheet, filter_tab, create_chart, delete_spreadsheet`
   - presentations (powerpoint): `create_slides, read_slides, read_individualslide, read_completedeck, add_slide, delete_slides, edit_slides, add_shape, add_image, modify_image, insert_chart, insert_table, read_image`
   - pdfs: `create_pdf, read_pdf_pages, read_page_as_image, search_pdf, read_image`
   - mail: `list_mails, read_mail, search_mail, send_mail, reply_mail, reply_all_mail, forward_mail`
   - chat: `list_channels, get_channel_history, get_thread_replies, get_users, get_user_profile, post_message, reply_to_thread, add_reaction, delete_post`
   - calendar: `create_event, read_event, list_events, update_event, delete_event`
   - also `edgar_sec`, `fmp` (financial data APIs; keys `FMP_API_KEY`, `TERRAPIN_API_KEY`).
   - `_meta_tools.py` files exist per server: consolidated meta-tools used when `GUI_ENABLED=false`; the recipe leaves GUI enabled (full individual tools).
3. **Schema size.** The flattening docstring says the nested envelope schemas were ~23k tokens larger than the flat surface (`utils.py:413-416`), so the flat tool block is non-trivial but unquantified; **the total tool-schema token count is UNVERIFIED** (every prompt carries it; it is mask 0 but occupies context).
4. The eval-traces' `agent/tito_debug.txt` (decoded full token stream with special tokens) would show the exact rendered prompt including schemas; gated, not read.

**Action for the guide:** to get exact schemas, run one free local call to the gateway, or open one trace after access is granted (evaluation-only terms apply).

### A3.3 Tool-call format and parsing

- **Format.** Qwen3.x uses the XML style rendered by vLLM's `qwen3_xml` parser (`S35:108`): `<tool_call>` … `<function=NAME>` … `<parameter=ARG>value</parameter>` … `</function>` `</tool_call>`. This format is the Qwen chat-template standard and the recipe never writes it down itself; the recipe only checks the outer `<tool_call>`/`</tool_call>` tags (`T:391-408`). The parser types values using the tool's JSON schema (blog/code comment: "qwen3_xml types each `<parameter=...>` value from the tool schema", `utils.py:297-310`). **Verify the exact inner syntax against vLLM's parser if you depend on it.**
- **Where parsing happens.** In the agent process (not in vLLM's server): the recipe imports vLLM's `ToolParserManager`/`ReasoningParserManager` and parses the *decoded text* of the `/v1/completions` result (`T:411-413`, `T:465-470`), because `/completions` returns no structured tool calls. This requires the `vllm` package in the agent environment (`T:343-358`, `T:411`).
- **Order.** Reasoning first (`qwen3` parser splits `<think>...</think>`), then tool parsing on the visible text (`T:503-517`).
- **Call IDs.** Synthetic `call_0`, `call_1`, … per turn (`T:533-543`). Multiple calls in one turn are executed sequentially (`A:1357`).
- **Container args.** Stringified lists/dicts re-parsed (`utils.py:297-338`); flattened envelope tools re-wrapped before dispatch (`A:1361-1365`).

### A3.4 What happens on parse failure

Five sub-cases (`T:391-442`, `A:917-989`):

1. Open tag, no close tag (truncated tool call) → `parse_error=True`, content = text before the tag, no tool calls. Because `hit_max_tokens` is the likely cause, the repair is *skipped* when the turn hit the per-turn cap (`A:926-931`) → ends the trajectory with `stop_reason="length"` → reward forced 0.
2. Both tags present but the vLLM parser fails or returns no calls → falls through to `content=extracted.content or text`, no calls (`T:438-442`) → the repair path triggers because `"<tool_call>" in content`.
3. Repair path: inject the corrective `tool` message (text in 4.6), up to 2 per trajectory (`A:933-964`). It costs a turn (a step counts toward `max_steps`).
4. After 2 repairs, a third malformed call → treated as a final answer → trajectory ends, graded on its current state.
5. No tag at all → the turn is a final answer (`T:403-408`).

Wrong *arguments* (valid XML, invalid schema) are not parse errors: they hit the MCP server and come back as tool errors such as "Invalid params", "Missing required argument", "Input should be a valid ..." (regexes in `metrics_helper.py:7-25`); the model gets the error text and continues.

### A3.5 Truncation limits (one list)

- Tool result text: 42,000 chars (28,000 head + 14,000 tail, marker text in 4.5); non-text blocks untouched (`tool_result.py`).
- Per-turn generation: 50,000 / 40,000 tokens (`S35:143`; `S397`).
- Context: 160k train, 262k eval; `max_tokens = remaining context` at each turn (`llm.py:300-304`).
- Truncated trajectories are cut to `max_seq_len − len(prompt)` (`G:544-546`).
- Reasoning is not truncated or stripped between turns (strictly appending).
- Logging truncations only (not model-visible): `result_text[:200]`, `arguments[:200]` (`A:1359`, `A:1462`).

### A3.6 Nudge: exact trigger and text (restated for completeness)

- Condition: `remaining ≤ 0.2 × max_context`, `remaining = max_context − len(tito.tokens) − num_gen − est_obs_tokens` (`A:1043-1050`). Train: `max_context=160,000` → fires when ≤ 32,000 tokens would remain at the start of the next turn.
- Text (`A:80-84`): `[SYSTEM NOTICE] You are almost out of context budget (~{pct}% of the context window remains). Limit the number of tool calls and provide your final answer soon.` with `pct = max(0, round(remaining / max_context × 100))` (`A:1050`).
- Fires every step after crossing, not once (no latch). Appended to the **last tool-role message** of that step (`A:1143-1166`); if the step produced no tool message (only images), it is silently skipped.
- Off at eval (`EV:67`). So **trained models are never shown the nudge at eval** and were trained to use it only in training.

## A4. Failure classification: retry vs fail-the-trial vs tell-the-model

There are four layers; each has its own rule. `metrics_helper.py` is **only for metrics**, not control flow.

### A4.1 Layer 1: inside the agent, per tool call (`A:1343-1464`)

| Failure | Handling | Model sees it? |
|---|---|---|
| Tool call exceeds 600 s (`asyncio.TimeoutError`) | error message appended: `Tool {name} timed out after {n}s`; **continue** | yes |
| Fatal MCP error (`is_fatal_mcp_error`: McpError code ±32600, "Session terminated", "Timed out while waiting for response"; RuntimeError "Client is not connected" / "Client failed to connect" / "Server disconnected"; anyio `BrokenResourceError`/`ClosedResourceError`, `utils.py:185-240`) | re-raised from `_execute_tool_calls`; `run()` catches, logs diagnostics, disconnects, **reconnects once** (3 connect tries with 5/10 s backoff), re-executes the same tool calls; if reconnect fails → raise → trial fails | no |
| Non-fatal exception during the call | `Error calling tool {name}: {e!r}` appended; **continue** | yes |
| Empty `call_result.content` | `Call result is not valid, received [...]`; **continue** | yes |
| Success | content blocks → one tool message; truncated | yes |

Note that a replay after reconnect re-runs side-effecting tools (e.g. `send_mail`, file writes) a second time (my observation; the recipe does not guard against it).

### A4.2 Layer 2: the LLM call (`llm.py`, `A:779-815`)

- Context-window errors (type `ContextWindowExceededError` or message patterns such as "maximum context length", "prompt is too long", `llm.py:36-58`) → translated to Harbor's `ContextLengthExceededError`, **never retried** (`llm.py:76-89`, `153-154`).
- Deterministic bad requests ("tools are supported", "too many tools", "model not found", "invalid api key", "unauthorized", ...) → never retried (`llm.py:61-73`).
- Timeout → retry up to `max_timeout_retries`; rate limit (429/`RESOURCE_EXHAUSTED`) → up to `max_rate_limit_retries`; transient (503/connection/500/502) → up to `max_transient_retries` (`llm.py:156-209`). **All three limits are 0 in the YAML** (`Y:34-37`), so every one of these is immediately fatal for the trial.
- Any exception → `raised_error = e; break` (`A:812-815`) → loop ends, `finally` block saves state, then **re-raised** after finalization (`A:1118-1120`) → Harbor records `exception_info`.
- Why 0 retries: a retry would resample, which can silently break TITO bookkeeping (blog: "implicitness (e.g. around harness-side retries)") and double-count latency.

### A4.3 Layer 3: the trial in the generator (`G:404-480`)

| Harbor `exception_type` / state | Action |
|---|---|
| `AgentTimeoutError`, `Timeout`, `TimeoutError` | **no retry**, `stop_reason=agent_timeout` (`G:407-413`) |
| `ContextLengthExceededError` | reward 0, **train on it** (`G:414-416`) |
| Any other exception or no `verifier_result` | **retry** (`G:417-419`); after 2 attempts → `stop_reason=error` |
| TITO keys missing | retry (`G:426-432`) |
| `stop_reason=length` | reward 0, train (`G:441-443`) |
| Verifier ran, reward present | use it (`G:421`) |

Whether Harbor still runs the verifier after an agent exception, or which exceptions Harbor retries internally (`@retry` in Harbor; the A:409-411 comment mentions a "trial-level retry in `_setup_environment_and_agent()`"), is **UNVERIFIED** here. Check `harbor/trial/*.py` `@retry` usage before trusting the retry count.

### A4.4 Layer 4: group-level (`G:571-700`) see A2.3.

### A4.5 `metrics_helper.py`: the "tool success" classifier (metrics only)

A tool result is a **failure iff** its first 150 chars (after `lstrip`) match one of: `Tool <name> timed out after N s`, `Error calling tool `, `Fatal MCP error during tool`, `Call result is not valid, received`, `Output validation error`, `Internal error: Validation error`, `Internal error: N validation error`, `validation error(s) for call`, `Invalid params`, `Invalid operations payload`, `Missing required argument`, `Unexpected keyword argument`, `Input should be a valid`, `is not of type` (`metrics_helper.py:7-25`, `:154-156`). Deliberately **not** failures: erroring *code* run by `code_execution` (`success:false`, "Command execution timed out") and valid-but-empty results ("No files found"): "the tool itself ran" (`:3-6`). The classifier feeds `generate/tool_call_success_rate` (the "Tool call success %" column in the ablation) and per-server fractions; it is shared with Mercor's offline scorer (`G:488`).
**Implication for reading the ablation:** "tool-call success 95-98%" excludes failing Python code, so it measures harness/MCP friction, not model competence. It is a harness-health metric, which is exactly how the blog used it ("per-tool failure rates to find patterns").

## A5. Extra DECISIONS (missing items)

### D23. Sampling temperature, top_p, top_k, min_p
- **Decision.** How random rollouts are.
- **Options.** T=1.0 pure sampling; lower T; top_p/top_k truncation.
- **What Mercor did.** T=1.0, top_p=1.0, top_k=-1, min_p=0 for training **and** eval (`Y:44-47`; `S35:131`; `EV:60`). Trainer temperature set equal (`S35:200`).
- **Tool default.** vLLM defaults are top_p=1, top_k=-1; SkyRL sets the trainer's temperature from the sampler's.
- **Practitioners.** For on-policy RL you sample the distribution you train on (T=1, no truncation), otherwise sampled tokens are off-distribution for the gradient. Eval at the same T keeps train/eval consistent; lower T is common for deployment.
- **At your scale.** Tinker's `SamplingParams` supports temperature/top_p/top_k but no `min_p` (`llm.py:373-381`). Keep T=1, top_p=1, top_k=-1 for training. Eval at T=1 with several passes is more honest than greedy.
- **Interview line.** "I train and evaluate at temperature 1 with no truncation so the sampled distribution equals the trained one, and I average passes to absorb the noise."

### D24. No sampling seed
- **What Mercor did.** No seed anywhere for rollouts; trainer seed 42 default.
- **At your scale.** You will want reproducibility for debugging: fix a seed for task order and, if Tinker supports it, for sampling. Otherwise store full trajectories so any run is analysable post hoc. (**Tinker seed support UNVERIFIED.**)
- **Interview line.** "RL runs are not bit-reproducible, so I logged every trajectory and judge verdict rather than relying on seeds."

### D25. Constant LR with no warmup
- **What Mercor did.** Flat 1e-6 from step 1 (SkyRL default scheduler `constant_with_warmup`, warmup 0; scripts do not override; 0.3.0 UNVERIFIED). Betas (0.9, 0.98) and wd 0.01 are explicit choices with no stated evidence.
- **Practitioners.** Most RL post-training uses constant or short-warmup LR because the data distribution shifts every step, so decay schedules tied to step count are awkward.
- **At your scale.** Constant LR is simplest. Pick the LR by a short sweep (Tinker cookbook has an LR-calibration helper in `tinker_cookbook/lr_calibration`).
- **Interview line.** "Constant LR, since RL data is non-stationary; I tuned the level, not the schedule."

### D26. Loss mask: assistant-only tokens
- **Decision.** Train on which tokens.
- **Options.** Assistant tokens only; assistant + tool results; whole sequence.
- **What Mercor did.** Assistant tokens only, including reasoning and the stop token; everything environment- or harness-written is mask 0 (A2.1).
- **Practitioners.** Standard for agentic RL (and SFT on agent traces): training on tool output teaches the model to hallucinate tool results.
- **At your scale.** On Tinker you provide `target_tokens`, `logprobs`, `advantages` per datum, with zero weights/advantages on observation tokens; one flat sequence per rollout works if the API accepts full-length sequences (**UNVERIFIED** for very long sequences and per-token weights; check `loss_fn_inputs` in the SDK).
- **Interview line.** "The model is only trained on tokens it generated; tool outputs and harness text are conditioning, not targets."

### D27. Training on malformed turns and context-overflow trajectories
- **What Mercor did.** Keep them in the batch with reward 0 (overflow, `length`) and train; do not drop. A malformed tool-call turn that was later repaired is trained at the final reward.
- **At your scale.** Same. Alternatively set the reward for a parse-failure turn to 0 explicitly; Mercor did not.
- **Interview line.** "Overflow and truncation are real failure modes the policy must learn to avoid, so they get zero reward instead of being hidden by masking."

### D28. Retry count and zero retries for LLM calls
- **What Mercor did.** 2 trial attempts; 0 LLM-call retries.
- **At your scale.** With a hosted sampler (Tinker) transient failures will be more common than with local vLLM. A retry that re-sends the same token prefix is safe for TITO as long as you only keep the successful sample and its logprobs; the recipe's concern was harness-side retry through `/chat/completions` (**my take**: with token-level calls you can retry safely). Keep retries on timeouts and 5xx, never on context overflow.
- **Interview line.** "Retries are safe when the unit is a token-level call whose result I record; they are dangerous when the harness hides a resample behind a text API."

### D29. Eval at a different context and turn budget than training
- **What Mercor did.** Train 160k / 100 turns / nudge on; eval 262k / 250 turns / nudge off. The blog says the percentage-based nudge "absorbs the train-eval context-length mismatch slightly".
- **At your scale.** Cheapest is to eval at the training budget; report both if you also want an "unconstrained" number. Note this mismatch means headline numbers are not on-policy w.r.t. horizon.
- **Interview line.** "I evaluate at the budget I deploy at; training at a shorter horizon than eval is a deliberate cost trade I would flag."

### D30. Dropping zero-variance groups and the cost it hides
- **What Mercor did.** Drop and keep sampling until the minibatch is full (async DAPO), dropped groups never regenerated within the epoch.
- **Practitioners.** DAPO's dynamic sampling; the cost is wasted generation.
- **At your scale.** Wasted generation = wasted API dollars and sandbox minutes. Estimate your zero-variance rate on a pilot (Mercor ≈ 26%, inferred) and scale the budget by 1/(1−rate). Prefer tasks with intermediate base success.
- **Interview line.** "Groups with identical rewards carry no signal, so I filter them, but I budget for the generation that filter throws away."

### D31. Counting masked groups toward the batch
- **Finding.** Under `sample_full_batch` an errored (fully loss-masked) group counts as a kept group, and under `prompt_mean` likely dilutes the minibatch (A2.3, UNVERIFIED).
- **At your scale.** In your own loop, **drop errored groups before batching** and refill, rather than carrying them as zero rows. That is cleaner than Mercor's behaviour and simple to implement in a synchronous loop.
- **Interview line.** "Infra failures must be removed from the batch, not masked inside it, otherwise they change the loss normalization."

---
