# D. Training stack and every RL algorithm decision

Research report for the DECISIONS guide. Written 2026-11-22. Pins used: tinker-cookbook `8bf7dd6192a3`, tinker SDK `62c4e8cde229`, SkyRL `9cbb1bc09f27`, apex-skyrl-recipe `8e7702f03b74` (all under `external/`, see `external/PINS.txt`).

Conventions: `file:line` paths are relative to `external/tinker-cookbook/tinker_cookbook/` (written `cb/`), `external/skyrl/skyrl/` (written `sky/`), `external/apex-skyrl-recipe/` (written `apex/`), `external/tinker/` (written `tk/`). Anything I could not check is marked **UNVERIFIED**. Nothing paid was called: no Tinker sampling or training, no LLM API, no Modal. I read code and public docs only.

---

## 0. Headline findings (read these first)

1. **The Mercor-shaped workload is not affordable on your budget, by roughly two orders of magnitude.** One step of "32 tasks x 8 samples" at 40k-token, 30-turn trajectories costs about $68 (Qwen3.5-9B) to $76 (Qwen3.6-35B-A3B) with an LLM judge and Modal sandboxes (section 6). A 20-step overfit run is about $1,400 to $1,500. Your caps are $30 per run and $250 total. The honest replica is a **shrunk** one: shorter episodes (8k to 20k tokens), fewer tasks per step, and (if you can) a programmatic verifier. Section 6.4 gives a right-sized plan.
2. **Qwen3.6-35B-A3B, Mercor's small model, IS on Tinker today** (rate card dated 2026-10-19: prefill $0.45, cached prefill $0.09, sample $1.335, train $1.177 per million tokens, 64K train context; the 256K-context variant trains at $2.14). Also available: Qwen3.5-4B/9B, Qwen3.5-397B-A17B (Mercor's big model), Nemotron-3.5-Lightning-30B-A3B (a second ~30B MoE, cheaper).
3. **Tinker is LoRA-only**, default rank 32, and the docs state RL needs very low capacity (rank 1 matches full fine-tuning for RL in their experiments). Learning rates in the cookbook are LoRA rates, about 10x a full-fine-tune rate.
4. **Tinker plus the cookbook is token-in, token-out (TITO) at the sampling layer** (prompts go in as integer token IDs, sampled token IDs and logprobs come back). It is **not** exact across turns: the cookbook re-renders the whole message history to tokens each turn. When that re-render is not a token-prefix of the previous turn plus its sample, the trajectory is split into several training examples (`cb/rl/data_processing.py:117-232`). Training is still correct (each example is an exact prompt/sample pair), but **cost goes from linear to quadratic in turns**, because Tinker bills the prompt tokens in every training example. The Qwen3.5/3.6 renderer declares it does NOT have the extension property (`cb/renderers/qwen3_5.py:83-93`). This can multiply your training bill by 4x to 9x on long episodes (section 6.3). The Nemotron-3.5-Lightning renderer with preserved thinking does have it (`cb/renderers/nemotron3.py:157-159`).
5. **Loss aggregation in Tinker is a token SUM** ("For all objectives we sum the token-level losses over the sequence length", Tinker losses doc). Combined with the cookbook's advantage (reward minus group mean, no std division, `cb/rl/data_processing.py:24-40`), the default is Dr.GRPO-style, effectively "token_mean" up to a global constant. Mercor's winning `prompt_mean` is **not built in**, but is a small patch: rescale advantages before `assemble_training_data` (`cb/rl/train.py:2056`).
6. **SkyRL cannot drive Thinking Machines' hosted Tinker today.** SkyRL implements the Tinker API as a *server* you run on your own GPUs (`sky/tinker/api.py`); the reverse direction (SkyRL's trainer using a hosted Tinker endpoint as compute) is issue #1949, still open (created 2026-07-27, one comment, no assignee, checked via the GitHub API on 2026-11-22). Issue #1959 (the TITO proxy) is an open RFC (created 2026-07-29, last update 2026-08-10).
7. **Mercor's recipe unchanged needs 112 H100s (35B run: 14 nodes x 8) or 160 H200s (397B run: 20 nodes x 8)** (`apex/scripts/run_qwen36_35b_fully_async.sh:94-104`, `run_qwen35_397b_fully_async.sh` header). At roughly $2.5 per H100-hour that is about $280 per hour for the 35B run. Not runnable by you. The recipe does ship a 1-GPU smoke script (`run_1gpu_colocated_smoke.sh`) for plumbing.
8. **Cookbook features that map to Mercor's choices out of the box:** async with in-flight weight updates (`AsyncConfig`, `cb/rl/train.py:457-585`), zero-variance group filtering (`remove_constant_reward_groups`, `cb/rl/train.py:668`), CISPO / PPO / importance sampling / GSPO / stable_reinforce losses, KL-to-reference as a reward term. **Needs a patch:** prompt_mean, DPPO (custom loss, 2x train tokens), context nudge, overlong filtering (as loss masking), length penalty. **Not possible on hosted Tinker:** full fine-tuning, Megatron/parallelism tuning, router replay.
9. **Traps already found in `harbor_rl`** (all re-verified in code): the "eval" set is the training task list at `group_size=1` (`cb/recipes/harbor_rl/harbor_env.py:244-247`), so it is not held out and is rolled out in full every `eval_every` steps (default 5 in this recipe, `train.py` CLIConfig, which is a hidden cost); any grading exception becomes reward 0.0 with `grading_error=1.0` (`harbor_tools.py:86-88`); Qwen models default to `FailFast`, so one sandbox error crashes the whole step (`cb/rl/rollout_presets.py:169-184`); `group_size=1` gives zero advantage (`data_processing.py:24-40`); tests are uploaded with `read_text()` so binary fixtures break (`harbor_tools.py:101`).
10. **A simplest-possible baseline exists** (your CLAUDE.md rule 14): run `harbor_rl` as shipped with `group_size=8`, sync, `importance_sampling`, no KL, `eval_every=0`, a programmatic verifier, on Qwen3.5-9B, 8x8 for about 15 steps. About $55 to $85 all in (section 6.4, "Option A").

---

## 1. Glossary (used throughout)

- **Rollout / trajectory / episode:** one full attempt by the model at a task: several turns of (model writes, tool runs, tool result comes back) until it finishes or hits a limit.
- **Group:** `group_size` rollouts of the *same* task. Reinforcement learning with groups (GRPO) judges each rollout against its siblings.
- **Reward:** the score from the verifier (here: rubric items judged by an LLM, or unit tests).
- **Advantage:** "how much better than expected was this rollout". In GRPO it is `reward - mean(reward of the group)`, optionally divided by the group's standard deviation. Positive advantage means push the model toward that rollout's tokens, negative means push away.
- **Zero-variance group:** every rollout in a group got the same reward (all 0 or all 1). Advantage is 0 for all, so the group teaches nothing and still costs money.
- **Logprob:** the log of the probability the model assigned to a token.
- **Importance ratio:** `p_train(token) / q_sampler(token)`. The model that *generated* the token (the sampler, `q`) is never exactly the model that is *being trained* (`p`) because of (a) numerical differences between inference and training kernels, and (b) staleness (below). The ratio corrects or limits the resulting bias.
- **Staleness / off-policy:** in async training the weights move while rollouts are still being generated, so a rollout may come from weights several optimizer steps old. "Steps stale" = how many.
- **Clipping / trust region:** limiting how far one update may move the policy: ignore or cap tokens whose ratio is far from 1.
- **KL (Kullback-Leibler divergence):** a measure of how different two probability distributions are. "KL to reference" = how far the trained model drifted from the starting model; adding it as a penalty keeps the model close to its start.
- **LoRA (low-rank adaptation) and rank:** instead of changing every weight `W`, train two small matrices `B` (n x r) and `A` (r x n) and use `W + B A`. `r` is the rank, the size of the small side. Higher rank = more capacity and more parameters.
- **TITO (token-in, token-out):** the trainer must see exactly the token IDs the sampler produced and the exact prompt tokens it saw. If you convert tokens to text and re-tokenize, the IDs can silently differ (the blog's `<search>` example).
- **Extension property:** a renderer (chat template implementation) has it if the prompt for turn N+1 is a token-for-token continuation of (prompt N + the model's sampled tokens N). Without it you cannot merge turns into one training sequence.
- **MoE (mixture of experts):** a model with many expert sub-networks where only a few run per token. "35B-A3B" = 35B total parameters, 3B active per token. Priced by active parameters.
- **Prefill / cached prefill:** the cost of reading the prompt. Re-sent conversation prefixes can hit a cache at a discount (about 0.2x on Tinker).

---

## 2. Tinker today

### 2.1 Models and prices

Source: https://thinkingmachines.ai/tinker/pricing/ ("as of October 19, 2026") and https://tinker-docs.thinkingmachines.ai/tinker/models/, both fetched 2026-11-22. Prices are USD per million tokens. Your `core/lab.py:40-47` PRICES table matches the page for the six models it lists (verified line by line for Qwen3.5-4B, Qwen3-8B, Qwen3.5-9B, Qwen3.6-35B-A3B, Nemotron-Lightning, Qwen3.8-27B).

| Model | Context (train) | Prefill | Cached prefill | Sample | Train | Notes |
|---|---|---|---|---|---|---|
| Qwen3.5-4B | 64K (256K variant) | 0.33 | 0.066 | 1.005 | 0.737 (1.34 at 256K) | dense |
| Qwen3.5-9B | 64K | 0.30 | 0.06 | 0.807 | 1.463 | dense; no 256K variant listed |
| Qwen3-8B | 32K | 0.195 | 0.039 | 0.60 | 0.44 | too short for 60k trajectories |
| **Qwen3.6-35B-A3B** | 64K (256K variant) | 0.45 | 0.09 | 1.335 | 1.177 (2.14 at 256K) | MoE, Mercor's small model |
| Qwen3.5-35B-A3B-Base | 64K | 0.54 | 0.108 | 1.335 | 1.177 | base (no chat tuning) |
| Qwen3.8-27B | 64K (256K) | 0.6975 | 0.1395 | 5.595 | 4.103 (7.46) | dense, expensive sampling |
| Qwen3.5-397B-A17B | 64K (256K) | 1.65 | 0.33 | 7.50 | 6.60 (12.00) | Mercor's big model |
| Nemotron-3.5-Lightning-30B-A3B | 64K (256K) | 0.184 | 0.0368 | 0.495 | 0.44 (0.80) | 50% limited-time discount; cheapest 30B MoE; extension-property renderer |
| GPT-OSS-20B | 32K | 0.18 | 0.036 | 0.45 | 0.396 | |

Roster is longer (Inkling family, Kimi, GLM-5.3, DeepSeek-V4.1-Flash, Nemotron-3 Super/Ultra). Cookbook model table: `cb/model_info.py:128-155`. Note "Limited-time 50% discount" labels on the Nemotron rows: those prices can rise.

Reading the price columns correctly:
- **Train** is billed on *every token in every training example*, prompt tokens included, not only the sampled tokens. "Forward-only passes invoked by training clients are billed at the training price." This is what makes the splitting issue in 2.4 expensive.
- **Cached prefill** applies "to input tokens that hit the prompt cache". The SDK reports it per call: `SampleResponse.prompt_cache_hit_tokens` ("Number of prompt tokens billed as prefix-cache hits", `tk/src/tinker/types/sample_response.py:45`, `tk/docs/api/types.md:1951`) and the cookbook's cost tracker bills with it (`cb/rl/train.py:816-836`, `cb/utils/cost_estimation.py:109-127`). So the discount is real and per-call visible, but the *hit rate* for a multi-turn rollout is not documented; I model 0%, 90% and 100% (section 6.1, and the full answer in section 10.1). Inflight sampling clients get a fresh cache namespace on every save (Tinker "inflight sampling" doc), so async runs may see lower hit rates.
- Checkpoint storage is $0.10 per GB-month. Cookbook periodic checkpoints expire after 7 days by default (`cb/rl/train.py` `ttl_seconds`, line ~708).

### 2.2 LoRA only, rank defaults, max context

- `create_lora_training_client(rank=32, train_mlp=True, train_attn=True, train_unembed=True)` (`tk/docs/api/serviceclient.md:86-104`). Default rank 32.
- Tinker's LoRA primer (https://tinker-docs.thinkingmachines.ai/tinker/lora-primer/): "LoRA performs equivalently to FullFT for reinforcement learning even with small ranks"; LoRA needs about 10x the full-fine-tune learning rate; the optimal LR does not depend on rank; apply LoRA to all matrices including MLP and MoE layers.
- `cb/hyperparam_utils.py:105-136`: `get_lr()` says "learning rates are calibrated for LoRA only" and raises for non-LoRA. The docs describe Tinker as "LoRA Fine-Tuning". So **LoRA only** for training. (I saw `:full:` mentioned in an error message at `hyperparam_utils.py:66-68`, so a full-FT variant string may exist internally; **UNVERIFIED**, and not in the public price list.)
- Max LoRA rank allowed: **UNVERIFIED** (not in the docs I read). Irrelevant for RL since low rank is enough.
- **Context length** is per model id: "Models with the `:peft:` suffix support extended context. Extended context costs more for training only; prefill and sampling prices are the same." Qwen3.6-35B-A3B: 64K default, `Qwen/Qwen3.6-35B-A3B:peft:262144` for 256K at $2.14 train. Qwen3.5-9B: 64K only. Your 10k to 60k trajectories fit the 64K variants, but a 60k trajectory plus a long judge-prompt-free tail is close to the 65,536 limit; Mercor trained at 160k context (`apex/scripts/run_qwen36_35b_fully_async.sh:43`), which would need the 256K variant.

### 2.3 Built-in loss functions (server-side)

Source: https://tinker-docs.thinkingmachines.ai/tinker/losses/ and sub-pages, fetched 2026-11-22. Notation: `p` = trainer logprob, `q` = sampler logprob (what you pass as `logprobs`), `A` = advantage, `r = exp(p - q)`. All are **summed over tokens** (output metric is `loss:sum`).

| `loss_fn` | Computes (per token, then summed) | Notes |
|---|---|---|
| `cross_entropy` | `-p` weighted by `weights` | supervised learning |
| `importance_sampling` | `-(r * A)` | plain policy gradient with ratio. Cookbook default for sync (`cb/rl/train.py:649`). Unbounded `r`, so unstable on stale data |
| `ppo` | `-min(r*A, clip(r, 1-e_lo, 1+e_hi)*A)` | thresholds default 0.2 ("currently fixed to 0.2" in the text, but the same page shows `loss_fn_config={"clip_low_threshold":..., "clip_high_threshold":...}`; treat as configurable, **UNVERIFIED**) |
| `cispo` | `-(stopgrad(clip(r, lo, hi)) * p * A)` | clipped ratio used as a gradient *coefficient*; never zeros a token. Defaults `clip_low=0.0, clip_high=4.0` (one-sided) |
| `dro` | `-(p*A - 0.5*beta*(p-q)^2)` | quadratic penalty on drift; needs client-side "soft" advantage |
| `gspo` | PPO-style but on one sequence-level ratio (geometric mean of token ratios), "GSPO-token" variant | needs `sequence_ratio_mask` |
| `stable_reinforce` (alpha) | REINFORCE plus a sampler-vs-learner KL term (`kl_coeff`) | needs `record_stability_info=True` on the sampler and "provenance" spans on every datum; cookbook async default |
| `forward_backward_custom` | any torch function of logprobs | client-side; implemented as one extra forward pass plus a surrogate backward, so about 2x train tokens billed |

The doc says explicitly: "The functional implementations of REINFORCE and PPO do not use an additional KL term like the original GRPO work, which has been noted to be mathematically inconsistent ... a KL regularization term as part of the reward ... is mathematically correct" and "If you would like to explore different aggregation schemes, you can include that in the advantage tensor computation." Those two sentences are the design contract for decisions D4 and D6 below.

### 2.4 Sampling, token IDs, logprobs, and what "TITO natively" means

- `SamplingClient.sample(prompt=ModelInput.from_ints(tokens), num_samples=n, sampling_params=...)`; each `SampledSequence` carries `tokens`, `logprobs`, `stop_reason`, `sequence_id` (`tk/src/tinker/types/sampled_sequence.py:16-41`). `lab.py:Run.sample` already uses this form.
- So the sampler API itself is token-in, token-out: you hand it exact IDs and get exact IDs plus the sampler's logprobs back. No text round trip, no `/chat/completions` re-tokenization.
- The cookbook builds each turn's prompt by re-rendering the **whole message history** with the renderer (`cb/rl/message_env.py:200-205`: `parse_response(action)` turns sampled tokens into a message; `_render_in_thread(next_messages)` renders the full history again). The model's own previous tokens are therefore re-derived from the parsed message, not reused.
- `trajectory_to_data` (`cb/rl/data_processing.py:117-232`) then compares: if the new prompt is a token-prefix of "everything so far" (`_is_prefix`, line 71-75, used at line 218-ish), the turn is appended to the *same* training example; otherwise it starts a *new* training example with the full prompt again. Every training example always holds an exact (prompt tokens, sampled tokens, sampler logprobs) triple, so **there is no silent misalignment** (the blog's failure mode 1) but there can be **splintering** (the blog's failure mode 2: "each trajectory splinters into multiple training sequences").
- Renderer status: `Qwen3_5Renderer.has_extension_property` returns **False** always, with a docstring explaining that a no-reasoning turn is sampled after an open `<think>\n` but re-rendered as a closed empty block whose `\n\n` the tokenizer merges (`cb/renderers/qwen3_5.py:83-93`). Qwen3.8 is the same (`qwen3_8.py:113-125`). `qwen3_5_preserve_thinking` (selectable renderer name, `cb/renderers/__init__.py:138,280`) keeps earlier thinking blocks, so in practice consecutive *reasoning* turns can still match as prefixes; only turns with empty thinking break it. How often that happens for your tasks is an empirical question. **UNVERIFIED**; the check is free (section 9, check 1).
- Nemotron-3.5-Lightning with `nemotron3_ultra_preserve_thinking`: `has_extension_property = not strip_thinking_from_history` = True (`cb/renderers/nemotron3.py:157-159`). The base class docstring spells out the consequence: extension property gives "O(T) compute scaling instead of O(T^2) for T-turn trajectories" (`cb/renderers/base.py:1391-1405`).
- The sampler also supports `kind="inflight"` clients: running rollouts pick up newly published weights without restarting (https://tinker-docs.thinkingmachines.ai/tinker/howto/inflight_sampling/). That is Tinker's equivalent of Mercor's in-flight NCCL weight sync. Caveat from that page: one sequence can mix tokens from several weight versions; each token's logprob is still the logprob under the distribution it was sampled from.

**Answer to "does Tinker plus cookbook renderers give TITO natively?":** Yes at the token level (exact sampled IDs and logprobs are what is trained on), but not "exact append" across turns. Mercor's TITO work (`apex/apex_agents_skyrl_recipe/agents/tito.py`) exists because their harness talks to vLLM through `/chat/completions`. With the cookbook you do not have that problem; you have the cost problem instead.

---

## 3. tinker-cookbook RL internals (with file:line)

### 3.1 The loop

All in `cb/rl/train.py` (2,956 lines).

- `Config` (lines 587-790): the whole configuration. Core fields: `learning_rate`, `dataset_builder`, `model_name`, `max_tokens`, `log_path`; `eval_every=20`, `save_every=20` (618-620); `kl_penalty_coef=0.0` (637); `loss_fn="importance_sampling"` (649); `num_substeps=1` (654); `lora_rank=32` (656); `temperature=1.0` with the comment "T=1 is near-optimal ... non-1 temperatures currently do not play well with KL penalty" (664); `remove_constant_reward_groups=False` (668); `rollout_error_tolerance`, `termination`; `async_config`, `stream_minibatch_config`; `num_epochs=1`, `max_steps`.
- Sync path: `do_sync_training` (2499-2695) calls `do_train_step_and_get_sampling_client` (2401). Async: `do_async_training` (1338-1928). Streaming minibatches: `do_sync_training_with_stream_minibatch` (1083). Entry: `main` (2697).
- One optimizer step: `_train_step_and_publish` (365-431). It splits the batch into `num_substeps` sub-batches; each sub-batch gets one `forward_backward` and one `optim_step`. Optimizer: `tinker.AdamParams(learning_rate, beta1=0.9, beta2=0.95, eps=1e-8)` at line 388, with Tinker's defaults `weight_decay=0.0` and `grad_clip_norm=0.0` (no clipping) from `tk/src/tinker/types/optimizer.py:29-46`. Compare Mercor: betas (0.9, 0.98), weight decay 0.01, grad clip 1.0 (`apex/scripts/...35b...sh:119-122`). You cannot change these in `train_step` without editing the cookbook (it hard-codes the Adam params), although the SDK accepts them.
- The learning rate schedule: constant per step as passed; no warmup or decay in this function. **UNVERIFIED** whether another layer applies a schedule (hyperparams doc mentions `"linear"` for SFT only).

### 3.2 Env abstractions

`cb/rl/types.py`:
- `Env` (195): single-use; `initial_observation()` returns `(ModelInput, stop_condition)`; `step(action_tokens)` returns `StepResult(reward, episode_done, next_observation, next_stop_condition, metrics, logs)` (122-150).
- `EnvGroupBuilder` (305): `make_envs()` returns `group_size` envs; `compute_group_rewards()` (340) can add a reward that depends on the whole group (pairwise judges); `cleanup()`; `logging_tags()`.
- `Transition`/`Trajectory`/`TrajectoryGroup` (153, 400): total reward of a trajectory = sum of per-step rewards plus the group reward (`get_total_rewards`, 429-441).
- Multi-turn message env: `cb/rl/message_env.py` (`EnvFromMessageEnv`, line 84) wraps a message-level `MessageEnv` and handles parsing, context overflow (reward `context_overflow_reward=-0.1` by default, lines 214-231), `terminate_on_length`, and parse errors. `tool_use.build_agent_tool_env` (`cb/tool_use/agent_tool_message_env.py:361-505`) is the convenience builder used by `harbor_rl`.
- Rollout limits and presets: `RolloutLimits` (max_turns, max_trajectory_tokens, max_sampled_tokens, max_tool_calls, max_turn_tokens, rollout and per-turn sampling timeouts; `cb/rl/rollout_limits.py:161-257`); `agentic()` preset = 10 turns, 65,536 trajectory tokens, 30 tool calls, up to 2 consecutive parse-error retries, and "grade normally then clamp limit-stopped trajectories to `min(reward, 0)`" (`cb/rl/rollout_presets.py:98-149`). Only Inkling models get that preset by default; Qwen gets `simple()` and `FailFast` (lines 152-184).

### 3.3 Advantage, loss aggregation, filtering (the maths that matters)

- **Advantage:** `compute_advantages` (`cb/rl/data_processing.py:24-40`): `advantages_G = rewards_G - rewards_G.mean()`. That is the whole thing: **group-mean centering, no standard-deviation division, no length normalisation**. A group of size 1 gives exactly 0. One scalar per trajectory, copied to every sampled token of every turn (`trajectory_to_data`, lines 160-232: `[traj_advantage] * len(tokens)`); prompt and tool-result tokens get advantage 0 (and `mask` 0).
- **Aggregation:** the server sums the per-token losses (Tinker losses doc; every formula above ends in `.sum()`). So each sampled token gets weight `advantage` regardless of which rollout or prompt it belongs to, i.e. a long rollout contributes proportionally more total gradient. Because the optimizer is Adam, a global constant scale mostly cancels, so this behaves like a global-token-pool `token_mean` (DAPO-style) and also like Dr.GRPO (`sum / constant`). It is **not** `sequence_mean` (GRPO original) and **not** `prompt_mean`.
- **Changing it:** you change aggregation by rescaling the advantages before they are packed. The single hook is `prepare_minibatch` (`cb/rl/train.py:2006-2074`), line 2056 `advantages_P = compute_advantages(trajectory_groups_P)`. There is no config flag. Patch sketch for prompt_mean: for each group, count action tokens `n_g = sum(len(t.ac.tokens) for traj in group for t in traj.transitions)`; multiply the group's advantages by `K / n_g` where `K` is a constant such as the batch-mean `n_g` (keeps the overall gradient scale near today's so your learning rate stays meaningful). For sequence_mean, divide each trajectory's advantage by its own action-token count. Roughly 15 lines.
- **Zero-variance filtering:** `remove_constant_reward_groups` (`cb/rl/data_processing.py:~290-315`; per-group variant `drop_constant_reward_group`, `cb/rl/train.py:906-931`). Default **off**. If every group is uniform it returns a singleton so the step does not crash (and logs "All rewards are uniform. There will be no gradient"). Dropped groups' rollout cost is still counted (`count_discarded_rollout`). Important: it only compares *rewards*; with float LLM-judge rewards you almost never get exactly equal rewards, so tolerance matters (Mercor uses `zero_variance_filter_tol=1e-6`, `apex/scripts/...35b...sh:206-207`). The cookbook uses exact equality (`all_same`). **Gap:** a judge returning 0.4167 for all 8 samples is filtered, one returning 0.4167 and 0.4166 is not.
- **KL penalty:** `kl_penalty_coef` (default 0.0) and `kl_discount_factor`; reference defaults to the training model's base (`KLReferenceConfig`, lines 86-101). Implemented as an advantage modification: `advantage += coef * mask * (avg_logp_diff - per_token_logp_diff)` after scoring the full sequences with a reference sampling client (`cb/rl/metrics.py:172-231`). That scoring is extra billed forward tokens (about +1x train-rate on all sequence tokens).
- **Async:** `AsyncConfig` (457-585). `sampling_steps_ahead` (alias `max_steps_off_policy`, deprecated and misleadingly named): "bounds how far sampling can run ahead, not staleness itself ... Nothing is discarded for staleness" (docstring). The buffer holds `groups_per_step * (steps_ahead + 1)` groups (`async_group_buffer_size`, line ~760; semaphore at 1445-1446). Default async loss is `stable_reinforce`; the docstring recommends a clipped loss like `ppo` if you pick another. `inflight_weight_updates=True` by default. Difference from SkyRL: SkyRL's `max_staleness_steps` also does not drop stale data (it logs a warning, `sky/train/fully_async_trainer.py:1091-1100`, with a TODO about dropping), so the two are closer than the names suggest.
- **Evaluators:** `Config.evaluator_builders` plus, automatically, a `RLTestSetEvaluator` over the dataset builder's second return value (`cb/rl/train.py:2872-2885`; class at `cb/rl/metric_util.py:164`). It "rolls out every environment group in the dataset" every `eval_every` steps and at the final step, on a snapshot of that step's weights, concurrently with training. So eval cost = (#eval groups x rollouts per group) per eval. No best-checkpoint selection exists; checkpoints are saved every `save_every` (`checkpoints.jsonl` in the log dir).

### 3.4 The `harbor_rl` recipe

Files: `cb/recipes/harbor_rl/{train.py (141 lines), harbor_env.py (248), harbor_tools.py (123), eval.py, scripts/}`.

- **Task source:** `load_harbor_tasks(dataset)` reads `~/.cache/harbor/tasks/<dataset>/<task>/` with `instruction.md`, `task.toml`, `environment/Dockerfile`, `tests/test.sh` (`harbor_env.py:60-76`). Tasks are sorted by name; `HarborDataset.get_batch` slices them in order (`harbor_env.py:191-194`), so batches are deterministic and un-shuffled.
- **How it drives Harbor:** it does **not** run the Harbor CLI or `Trial` machinery. It reuses only Harbor's *task directory format*. Per rollout it boots one sandbox from the task's `environment/Dockerfile`, gives the model a single `bash` tool (`harbor_tools.py:30-45`, output capped at 16,384 chars), runs up to `max_turns` turns, then uploads `tests/` and runs `bash /tests/test.sh`, reading `/logs/verifier/reward.txt` or `reward.json` (`HarborReward`, `harbor_tools.py:48-123`).
- **Modal requirement:** the default `sandbox_factory` builds `modal.Image.from_dockerfile` and `ModalSandbox.create` (`harbor_env.py:36-47`), and `harbor_env.py:20` imports `ModalSandbox` at module top, so `modal` must be installed even if you inject another backend. A custom backend is possible: implement the 5-method `SandboxInterface` (`run_command`, `read_file`, `write_file`, `send_heartbeat`, `cleanup`) and pass `sandbox_factory` to `cli_main` (README "SandboxFactory and injection"). A local-Docker backend is not shipped (`cb/sandbox/` has Modal and SandboxFusion only).
- **Defaults (`train.py` CLIConfig, lines ~19-61):** `model_name=moonshotai/Kimi-K2.6`, `lora_rank=32`, `max_tokens=8192`, `max_turns=10`, `sandbox_timeout=3600`, `command_timeout=120`, `grader_timeout=60`, `max_trajectory_tokens=32*1024`, `context_overflow_reward=-0.1`, `group_size=4`, `groups_per_batch=8`, `learning_rate=1e-5`, `kl_penalty_coef=0.0`, `eval_every=5`, `save_every=5`. `rollout_error_tolerance` is never passed, so Qwen runs are `FailFast`.
- **What it would take to point it at APEX-style Harbor tasks with LLM-judge verifiers.** APEX tasks differ from `harbor_rl`'s assumptions in five ways:
  1. *Environment:* an APEX world is a prebuilt image (Mercor pushes it to ECR; the per-task Dockerfile is a placeholder, `apex/README.md` "Worlds vs. tasks"). `default_sandbox_factory` would build the placeholder. You need a factory that boots Modal from a registry image (Mercor's `EcrModalEnvironment`, `apex/apex_agents_skyrl_recipe/ecr_modal_env.py`).
  2. *Tools:* the agent talks to MCP servers inside the world (Docs, PDF, Email, Chat). `HarborEnvGroupBuilder.make_envs` hard-codes `tools=[bash_tool.bash]` (`harbor_env.py:148-158`). You would write a new builder exposing MCP tools (a `@tool` wrapper per server tool) and the system prompt. Mercor's ~1,000-line agent (`apex/.../agents/archipelago.py`) also handles the PowerPoint tool bug, truncation, and parse retries.
  3. *Verifier:* `reward_fn` is already an injectable parameter (`harbor_env.py:109,126,149`), so an LLM-judge reward can be passed without forking. But the default grader timeout is 60 s (`grader_timeout`); Archipelago's verifier needs minutes (task.toml `[verifier] timeout_sec = 3600` in `data/samples/apex-accounting-harbor/.../task.toml`). Also `_upload_tests` reads files as text (`harbor_tools.py:101`), which breaks on binary fixtures, and judge API keys must be injected into the verifier env (`[verifier.environment.env]` in that task.toml lists ~10 provider keys).
  4. *Context:* `max_trajectory_tokens=32K` default; `agentic()` uses 64K; Qwen3.6 on Tinker trains at 64K unless you use the `:peft:262144` id.
  5. *Failure handling:* set `rollout_error_tolerance=RetryOnFailure(max_retries=3, per_rollout_timeout=...)` or a custom strategy. Without it a single Modal timeout kills the step, and the docstring warns that a hung rollout stalls training (`cb/rl/train.py:505-510`).
  The sensible first step is not APEX at all: use Harbor-format tasks with programmatic `test.sh` verifiers (your M05 plan), where `harbor_rl` works as shipped.

---

## 4. SkyRL

### 4.1 Architecture (what is in the pinned tree)

- Layout: `sky/train/` (trainer, fully-async trainer, generators, config), `sky/backends/skyrl_train/` (FSDP and Megatron workers, vLLM inference servers, losses in `utils/ppo_utils.py`), `sky/tinker/` (a Tinker-API **server**: `api.py`, `engine.py`, `loss_fns.py`), `sky/tx/` (the JAX implementation, "skyrl-tx"), plus `skyrl-gym` (tool-use environments) and `skyrl-agent`.
- Fully-async trainer: `sky/train/fully_async_trainer.py`. It keeps a generation buffer of size `mini_batch_size * (max_staleness_steps + 1)` (line 345), requires `mini_batch_size <= num_parallel_generation_workers <= mini_batch_size*(max_staleness_steps+1)` (359-363), runs an `AsyncStalenessManager` that limits submissions (138-231), and weights are pushed to vLLM engines in flight (NCCL) while generation continues. Violations are logged, not dropped (1091-1100).
- Generator interface: `sky/train/generators/base.py` `GeneratorInput`/`GeneratorOutput` (TypedDicts with `prompt_token_ids`, `response_ids`, `rewards`, `loss_masks`, `rollout_logprobs`, per-trajectory timings). Mercor implements exactly one of these (`apex/.../tito_harbor_generator.py`, `GeneratorInterface`), running each Harbor trial as a Ray task.
- Policy losses (`sky/backends/skyrl_train/utils/ppo_utils.py`): `regular`/`dual_clip` (PPO), `cispo`, `gspo`, `sapo`, `clip_cov`, `kl_cov`, `rollout_is` (the GLM-5 agentic loss; docstring at `sky/train/config/config.py:1240-1245`), `dppo` (`ppo_utils.py:947-998`, binary-TV or binary-KL mask using rollout logprobs), `reinforce`. Loss reductions (`ppo_utils.py:1218-1283`): `token_mean`, `token_mean_legacy`, `sequence_mean`, `seq_mean_token_sum_norm` (Dr.GRPO), **`prompt_mean`** (scale token (i,t) of prompt p by `1/(num_prompts * tokens_in_prompt_p)`). Defaults in SkyRL config: `loss_reduction="prompt_mean"`, `grpo_norm_by_std=False`, `zero_variance_filter` available with tolerance 1e-6 (`sky/train/config/config.py:1255-1275`). Mercor's hero script uses `policy_loss_type=dppo`, `loss_reduction=prompt_mean`, `grpo_norm_by_std=false`, `use_kl_loss=false`, `zero_variance_filter=true` (`apex/scripts/...35b...sh:118-131,195-207`).
- Off-policy corrections (`OffPolicyCorrectionConfig`, `config.py:1168-1184`): token or sequence TIS with clip caps (token 2.0, sequence 5.0 defaults) and geometric/product sequence masks. Rejected in combination with the anchored GLM-5 variant to avoid double counting (`ppo_utils.py:769-791`).

### 4.2 "Tinker-first design", SkyRL-tx

The README (`external/skyrl/README.md`) says: "SkyRL now implements the Tinker API! Run any training script written in the Tinker API on your local GPUs with SkyRL" (news 2026/02/13) and `skyrl-tx` is "a cross-platform library implementing a backend for the Tinker API". That is: **a Tinker-compatible server you host.** A script written against `tinker.ServiceClient` (like your `r09` lab and the cookbook recipes) can be pointed at a SkyRL server by changing the base URL (`Config.base_url` exists in the cookbook for this, `cb/rl/train.py:~690`; **UNVERIFIED** end-to-end, I did not run it). It is the opposite of "SkyRL using hosted Tinker".

### 4.3 Can SkyRL drive Thinking Machines' managed Tinker as the compute backend?

**Not today.** Evidence:
- https://github.com/skyrl-project/SkyRL/issues/1949 (repo moved from NovaSky-AI; the old URL 404s): title "[frontend] Support tinker as a backend for SkyRL's frontend training code", opened 2026-07-27 by a SkyRL maintainer (`CharlieFRuan`), state `open`, 1 comment, no assignee, no linked work. Body: "Reach parity with FSDP / Megatron but with a Tinker endpoint. This way we can use SkyRL's frontend code (e.g. training loop, sync or fully async; agent integration) but with a hosted service."
- In the pinned tree (`9cbb1bc`), the only file importing `tinker` outside `sky/tinker/` is `sky/benchmarks/benchmark_memory.py`; there is no backend class that sends batches to a hosted Tinker endpoint. grep for hosted-endpoint client code returned nothing.
- The blog's phrase "its Tinker-compatible training loop lets us swap compute backends" refers to SkyRL speaking the Tinker *API*, not to calling Thinking Machines.
- Practical consequence: the **cookbook** is the way to use hosted Tinker, with your own env code and (if wanted) your own harness. The Mercor recipe stack (SkyRL + Megatron + vLLM + Ray) is a different, GPU-owning path.

TITO proxy issue https://github.com/skyrl-project/SkyRL/issues/1959: an RFC (author `xinze-zheng`, 4 comments, open): a generator-owned FastAPI proxy exposes `/chat/completions` to agent frameworks (Harbor), renders messages to token IDs, calls the engine with exact prompt IDs, records sampled IDs and logprobs, and uses a "Trace" message graph so later turns extend the exact earlier tokens via a renderer "Bridge". Not merged. This is the same problem the cookbook handles with renderers, solved at the HTTP layer.

### 4.4 What Mercor's recipe, unchanged, requires

- 35B run (`apex/scripts/run_qwen36_35b_fully_async.sh`): "14 usable H100 nodes = 10 inference (10 engines x TP=8) + 4 training (Megatron TP=8, EP=8)". That is 112 H100s; vLLM at 85% memory, `MAX_MODEL_LEN=160000`, eval context 262,144; train batch 16 prompts x 16 samples; max concurrency 550; staleness 3.
- 397B run (header of `run_qwen35_397b_fully_async.sh`): "20x8xH200 = 12 inference engines x TP=8 + 8 training nodes (Megatron TP=4, EP=16, CP=2, PP=4)": 160 H200s; concurrency 300; S3 checkpointing.
- Additional infra: Ray cluster, EFA networking, a Modal workspace able to run 550 concurrent sandboxes, AWS ECR for the world images, a judge API with enough rate limit for 800+ concurrent rollouts (blog 1.1), about 370 GB host RAM on the entrypoint node ("harbor trials add ~370GB", script line 36-37).
- Smoke test: `run_1gpu_colocated_smoke.sh` runs "dataset -> harbor trial on Modal -> TITO rollout -> DPPO update -> checkpoint" on one GPU with Qwen3.5-0.8B, or Qwen3.5-9B "needs ~19GB HBM". A single rented H100 (about $2.5/h from Daytona's published preemptible rate, https://www.daytona.io/pricing, fetched 2026-11-22) would run it; this is the only part of Mercor's stack within reach, and only as a plumbing check.
- Run length and cost: the full blog (now complete in `reports/00_blog_mercor.md`, Steps 5 to 6 and Lessons re-read) gives no wall-clock, GPU-hours or dollar figure for either hero run, so those are not known from public sources (**UNVERIFIED**). Step 5 only says they pick "DPPO + prompt_mean + the harness nudge, without length penalty or curriculum learning" and that the 35B-vs-397B difference is "the RL systems work".

---

## 5. Modal and sandbox cost

### 5.1 Prices and credits (fetched 2026-11-22)

- **Modal sandbox** (https://modal.com/pricing): CPU $0.00003942 per physical core-second (a core = 2 vCPU equivalent; minimum 0.125 core), memory $0.00000667 per GiB-second (minimum 128 MiB). The page says "Sandboxes are billed at non-preemptible rates of 3x list price"; I read the displayed numbers as the sandbox rate already. **UNVERIFIED** whether the 3x is already included; if it is not, multiply sandbox cost by 3.
- Plans: **Starter $0 + usage, $30 per month free credits**, 100 containers + 10 GPU concurrency, 1 TiB egress. Team $250/month with $100 credits and 5,000 containers. Startup credit grants and academic grants (up to $10k) exist (https://modal.com/startups, /academics). Key constraint for you: **Starter caps at 100 concurrent containers**; 32 tasks x 8 samples = 256 simultaneous sandboxes would queue. (**UNVERIFIED** whether "containers" and "sandboxes" share the cap.)
- **Daytona** (https://www.daytona.io/pricing): vCPU $0.0504/hour, memory $0.0162/GiB-hour, storage $0.000108/GiB-hour (5 GiB free), per-second billing, "$200 in free compute included". That is $0.0000140 per vCPU-second, about 1.4x cheaper than Modal (Modal: $0.00003942 per core = 2 vCPU, so $0.0000197 per vCPU-second), and memory $0.0000045/GiB-s vs Modal's $0.0000067 (about 1.5x cheaper).
- **E2B** (https://e2b.dev/pricing): Hobby free with **$100 one-time credit**, 1-hour sessions, 10 concurrent sandboxes; Pro $150/month, 24-hour sessions, 100 concurrent; usage $0.000014 per second for 1 vCPU, $0.000028 for the default 2 vCPU.
- Harbor supports Modal, Daytona, E2B and others as environment types (blog 1.0; `external/harbor`, covered by the harbor researcher). `harbor_rl` (cookbook) supports Modal only without custom code.

### 5.2 Estimating sandbox cost per rollout (assumptions in bold)

- Mercor's per-trial sandbox: 2 CPUs and 4,096 MB (`apex/.../archipelago_tito.yaml`: `override_cpus: 2`, `override_memory_mb: 4096`), agent timeout 3,500 s, sandbox timeout 6,000 s, max 100 steps. If "cpus" means Modal cores the rate is `2*0.00003942 + 4*0.00000667 = $0.0001055/s` ($0.38 per hour).
- My small-replica assumption: **1 core + 2 GiB** for the agent sandbox: $0.0000527/s. Lifetime = **120 s boot + 20 s per turn** (model latency plus tool execution). A separate grading sandbox of **2 cores + 8 GiB** (the sample task.toml's `[verifier.environment]`) for **300 s**: $0.0001317/s, about $0.04 per rollout.
- Example, 30 turns: agent sandbox `(120 + 600) s * 0.0000527 = $0.038`; grading `$0.040`; total about $0.078 per rollout. 10,000 such rollouts is about $780. A 12k-token, 14-turn rollout: about $0.06 (with LLM-judge grading sandbox) or $0.02 (programmatic test in the same sandbox).
- Free tier coverage: Modal's $30 per month covers about 400 to 500 rollouts of the 30-turn kind. Daytona's $200 plus E2B's $100 together cover about 3,000+ at the rates above, but E2B's 10-concurrency cap and 1-hour limit make it slow.

---

## 6. Cost model for a small replication (clearly an ESTIMATE)

### 6.1 What is billed and how I model it

Per rollout with `T` turns, initial prompt `P0` tokens, `a` sampled tokens per turn, and tool-result `e` tokens per turn, so final context `C = P0 + T(a+e)`:
- **Sample tokens** `O = T*a`, billed at the sample rate.
- **Prefill:** each turn re-sends the whole context. Sum of prompt lengths `S = T*P0 + (a+e)*T*(T-1)/2`. First-time tokens `N = P0 + (T-1)(a+e)` are billed at full prefill; re-sent tokens `S - N` are billed at the cached rate for the **assumed 90%** that hit the cache and full rate for the rest.
- **Train tokens:** if the renderer has the extension property (or in practice the prefixes match), one training example per rollout: `C` tokens. If every turn splinters: `S + O` tokens (quadratic in `T`). Billed at the train rate on **all** tokens, prompt included.
- **Judge:** **assumption $0.05 per rollout** (about 5 rubric items x about 15k input tokens each on a cheap Gemini-class judge; Archipelago's grader calls the judge once per verifier item, `external/archipelago/grading/runner/evals/output_llm/`; the number of rubric items per task and the judge price are **UNVERIFIED**; the recipe's default `GRADING_MODEL` is "a Gemini model via GOOGLE_API_KEY", `apex/README.md:108-109`).
- **Sandbox:** as in 5.2.
- Not modelled: KL scoring (adds about one extra forward over all sequence tokens at the train rate), retries and failed rollouts, W&B, checkpoint storage, Tinker queue idle time (not billed), eval-during-training.

### 6.2 Scenarios

| Scenario | Final context C | Turns T | Initial prompt P0 | Sampled tokens per turn |
|---|---|---|---|---|
| XS | 12k | 14 | 3k | 500 |
| S | 20k | 20 | 4k | 500 |
| M | 40k | 30 | 4k | 700 |
| L | 60k | 40 | 4k | 900 |

(Mercor's own average is about 95k tokens, 21 to 36 turns, about 590 to 840 assistant tokens per turn: `apex/assets/full_ablation_table.md`.)

### 6.3 Per-rollout cost (USD), extension property holds vs every turn splinters

| Scenario | Model | Tinker sample+prefill+train (merged) | + LLM judge & sandboxes | **Total merged** | **Total if every turn splinters** |
|---|---|---|---|---|---|
| XS | Qwen3.5-9B | 0.034 | 0.111 | **0.145** | 0.285 |
| XS | Qwen3.6-35B-A3B | 0.040 | 0.111 | **0.151** | 0.263 |
| S | Qwen3.5-9B | 0.061 | 0.117 | **0.178** | 0.503 |
| S | Qwen3.6-35B-A3B | 0.072 | 0.117 | **0.189** | 0.451 |
| M | Qwen3.5-9B | 0.138 | 0.128 | **0.265** | 1.177 |
| M | Qwen3.6-35B-A3B | 0.169 | 0.128 | **0.296** | 1.029 |
| L | Qwen3.5-9B | 0.235 | 0.138 | **0.373** | 2.169 |
| L | Qwen3.6-35B-A3B | 0.295 | 0.138 | **0.434** | 1.879 |

(For reference, the 4B dense model at S merged: $0.168.) The Tinker part of a 40k-token merged rollout is already $0.14 to $0.17; judge and sandboxes are of similar size. With splintering the Tinker part is $0.9 to $1.0 for M. If your verifier is programmatic (no judge, no separate grading sandbox) subtract about $0.09 at XS and $0.09 at M from the totals.

### 6.4 Step, run and eval totals

**A. The workload as specified (32 tasks x 8 samples = 256 rollouts per step, LLM judge):**

| | 9B merged | 35B-A3B merged | 9B splintered | 35B-A3B splintered |
|---|---|---|---|---|
| Per step, S | $46 | $49 | $129 | $115 |
| Per step, M | $68 | $76 | $301 | $264 |
| Per step, L | $96 | $111 | $555 | $481 |
| **20-step overfit run, S** | $912 | $970 | $2,575 | $2,308 |
| **20-step overfit run, M** | $1,359 | $1,517 | $6,026 | $5,271 |
| **20-step overfit run, L** | $1,909 | $2,220 | $11,107 | $9,620 |
| 100-step run at 16 tasks x 8 per step, S | $2,279 | $2,425 | $6,436 | $5,769 |
| 200-step run at 16 x 8, S | $4,558 | $4,850 | $12,873 | $11,539 |
| 100-step run at 32 x 8, S | $4,558 | $4,850 | $12,873 | $11,539 |

These dwarf the $30 per run and $250 total caps. Mercor's own 16x16 per step at about 95k tokens needs the 112-GPU cluster for a reason.

**B. One baseline eval pass (sampling only, no training): 60 held-out tasks x 4 attempts = 240 rollouts, judge and sandbox included:**

| | XS | S | M |
|---|---|---|---|
| Qwen3.5-9B | $31 | $36 | $50 |
| Qwen3.6-35B-A3B | $33 | $40 | $60 |

(120 rollouts, i.e. 30 tasks x 4, is roughly half.) A single baseline pass costs about the same as your whole per-run cap.

**C. Right-sized replica (this is the recommendation) for a $250 total budget.** Tinker-only means "what your `lab.py` ledger will see"; "full" adds the assumed LLM judge and Modal; "programmatic" is Tinker plus agent sandbox only.

| Plan | Rollouts | Scenario | Tinker only | Full (judge) | Programmatic verifier |
|---|---|---|---|---|---|
| Overfit: 8 tasks x 8 x 15 steps, Qwen3.5-9B | 960 | XS | $33 | $139 | $53 |
| same | 960 | S | $59 | $171 | $85 |
| same, Qwen3.6-35B-A3B | 960 | XS | $38 | $145 | $58 |
| same | 960 | S | $69 | $182 | $96 |
| "Vmax-scale" real run: 8 x 8 x 40 steps, 9B | 2,560 | XS | $87 | $371 | $141 |
| same | 2,560 | S | $156 | $456 | $226 |
| Small real run: 4 tasks x 4 samples x 100 steps, 9B | 1,600 | XS | $55 | $232 | $88 |
| same | 1,600 | S | $98 | $285 | $141 |
| 16 x 8 x 100 steps, 9B | 12,800 | XS | $436 | $1,854 | $707 |

Reading: with an LLM judge, the whole $250 budget buys about 1,700 rollouts at XS (12k tokens). With a programmatic verifier it buys about 4,500. Your $30 per-run cap, which only sees Tinker spend (`lab.py:123-131` records tokens times Tinker rates), allows about 13 overfit steps of 64 merged XS rollouts on 9B ($2.2 Tinker per step), but only about 3 steps if training examples splinter ($11 per step). The judge and Modal costs are **not** in the ledger, so keep a second ledger for them.

Consistency check against your previous notes: "Qwen3.5-4B costs about $13 per 100 GRPO steps" is only consistent with very short episodes (about 3k to 4k tokens per rollout at 32 rollouts per step with the model's 4B rates). It does not extrapolate to 10k to 60k-token agentic episodes. The M05 estimate "Real run $20 to $65 on Tinker" for 40 steps at 64 rollouts is consistent with roughly $0.008 to $0.025 Tinker per rollout, i.e. 3k to 9k-token episodes.

### 6.5 Sensitivities that move the number most

1. **Splintering** (4x to 9x on training at M to L). Fix: choose a renderer/model with the extension property (Nemotron-3.5-Lightning-30B-A3B at $0.44 train, about 3x cheaper than Qwen3.6-35B-A3B's $1.177 per million training tokens, and its preserved-thinking renderer merges turns), or `qwen3_5_preserve_thinking` plus a check that prefixes match (section 9).
2. **Episode length** (linear to quadratic).
3. **Judge calls and sandbox grading time** (about $0.09 to $0.11 per rollout in my assumptions; this dominates at XS and S).
4. **Cache hit rate** (if only 50% hit rather than 90%, prefill at M rises from about $0.06 to about $0.09 per rollout for 9B; minor).
5. **Context variant:** Qwen3.6-35B-A3B's 256K train id costs $2.14 vs $1.177 per million training tokens (1.8x on train).
6. **Modal 3x question** (section 5.1).

Formulas and the script are reproducible: `external` is untouched; the script I used is `scripts/d_cost_model.py` in this repo.

---

## 7. Mercor's algorithm choices mapped to Tinker and the cookbook

Status key: **OOTB** = works out of the box; **PATCH** = small change (location given); **HARD** = large change; **NO** = not possible on hosted Tinker.

| Mercor choice | Evidence | Tinker / cookbook | Status |
|---|---|---|---|
| **prompt_mean** aggregation (+3.9 pts vs token_mean, blog Step 4; run 4 vs 1) | `LOSS_REDUCTION=prompt_mean` (35b script line 119); impl `sky/.../ppo_utils.py:1276-1283` | Server loss is a token sum. Default is effectively token_mean/Dr.GRPO. | **PATCH**: rescale advantages by `K/n_tokens_in_group` at `cb/rl/train.py:2056` (after `compute_advantages`, before `assemble_training_data`). ~15 lines. Keep `K` ~ batch-mean group token count so LR stays comparable |
| **token_mean** (their baseline) | table baseline | default (global token pool) | **OOTB** |
| **sequence_mean** | SkyRL option | divide each trajectory's advantage by its token count | **PATCH** (same hook) |
| **Dr.GRPO** (sum / constant, no std) | `grpo_norm_by_std=false` | exactly the cookbook default | **OOTB** |
| **GLM-5 loss** ("rollout_is": truncated/masked ratio from rollout logprobs, eps_low 0.5 / eps_high 4) | baseline in table; `sky/.../ppo_utils.py:866-901`; GLM-5 report 2602.15763 s4.1.2 | Closest built-in: `cispo` with `{"clip_low_threshold": 0.5, "clip_high_threshold": 4.0}`. Difference: SkyRL's calibrate function *zeroes* tokens outside the band; Tinker CISPO *clamps* them. Tinker's default CISPO is one-sided (`clip_low=0.0`) and the docs argue against a positive lower bound off-policy | **OOTB approximately** (not identical) |
| **DPPO** (binary-TV mask, delta 0.15) | `POLICY_LOSS_TYPE=dppo`, `DPPO_DELTA_*=0.15`; `sky/.../ppo_utils.py:947-998`; paper 2602.04879 | Not a built-in loss. Options: (a) `forward_backward_custom` with a torch implementation of the mask (extra forward pass, about 2x train tokens billed, "slower"); (b) approximate with `ppo` clipping; (c) skip it. Their own result: DPPO within noise of the GLM-5 loss on score (run 3 vs 1), only changes behaviour (more, shorter turns: 21 to 32 turns) | **PATCH/HARD** (custom loss), low priority |
| **TIS** (truncated importance sampling, needs a trainer forward pass in classic form) | blog Step 4 | `cispo` with `clip_low_threshold=0, clip_high_threshold=C` has the same gradient form (stop-gradient truncated ratio times A times grad logp) (my derivation from the two formulas; not stated in the docs). Tinker's trainer-side logprob is computed inside `forward_backward` anyway, so no extra pass | **OOTB (equivalent form)** |
| **Fully async + `max_staleness_steps`** | 35b script lines 87-91: staleness 3, 64 workers | `AsyncConfig(sampling_steps_ahead=k, groups_per_batch=...)` plus inflight sampling clients; default loss `stable_reinforce`. Caveat: not a hard cap, nothing dropped | **OOTB** (semantics differ slightly: a buffer bound, not a rejection threshold) |
| **Rollout concurrency** (`max_concurrency=550`, ceiling = min(KV cache, (staleness+1)*mini_batch*n)) | blog Step 2.3 | No concurrency knob. Concurrency = `groups_per_step*(sampling_steps_ahead+1)*group_size` (`cb/rl/train.py:1436-1450`, `rl.md:319`). Tinker's KV cache is not your problem; your ceilings are Modal containers (100 on Starter) and judge rate limits | **OOTB** (implicit); judge rate-limit round-robin is yours to build (Mercor `agents/llm.py`) |
| **Context nudge at 20% budget left** (+3.0 pts, run 5 vs 1) | `TITO_BUDGET_WARNING_RATIO=0.2`; `apex/.../agents/archipelago.py:1043-1053` | Not present. Implement inside your `MessageEnv.step` (`cb/rl/message_env.py:48`; `tool_use` env): when `len(next_observation)` passes `0.8*max_trajectory_tokens`, append a user/tool message "wrap up" to the next messages. One gotcha: the nudge is part of the prompt, not sampled, so its tokens get advantage 0 automatically | **PATCH** (~20 lines in your env) |
| **Overlong filtering** (mask over-length rollouts from the loss; cost 1.5 pts) | `generator.apply_overlong_filtering=false` | Cookbook gives `context_overflow_reward=-0.1` and, in the `agentic()` preset, grade-then-clamp to `min(reward,0)`. Mask-from-loss version: set `traj_advantage=0` for trajectories whose `stop_reason` is a limit (`data_processing.py:117`, `trajectory.stop_reason` in `types.py`) | **PATCH** (and Mercor found it does not help, so skip) |
| **Adaptive length penalty** (ALP; neutral to negative) | blog Step 4 | Put in the reward (`reward_fn` or `compute_group_rewards`) | **PATCH**, skip |
| **No SFT warmup** | blog Background | cookbook loop starts from the base weights (`load_checkpoint_path=None`) | **OOTB** |
| **Zero-variance filter, tol 1e-6** | `ZERO_VARIANCE_FILTER=true` | `remove_constant_reward_groups=True` (exact equality only) | **OOTB** (tolerance **PATCH** in `data_processing.py` `all_same`) |
| **GRPO without std norm, no KL** | `GRPO_NORM_BY_STD=false`, `USE_KL_LOSS=false` | exact cookbook defaults | **OOTB** |
| **LR 1e-6, betas (0.9,0.98), wd 0.01, grad clip 1.0** (full fine-tune, Megatron) | script lines 119-122 | LoRA rates are about 10x; Adam params hard-coded in `cb/rl/train.py:388` (0.9/0.95, eps 1e-8, no wd, no clip) | **PATCH** (one line) if you want clipping |
| **Train/inference mismatch check** (mean logprob diff < 0.03) | blog Fig. 4 | `compute_post_kl` and `optim/kl_sample_train_*` metrics; a standalone script `tests/compare_sampling_training_logprobs.py` exists | **OOTB** |
| **Megatron parallelism, KV offload, dynamic micro-batching, router replay (R3)** | blog Step 2 | Tinker manages hardware | **NO** (not your concern) |
| **160k train context, 256k eval** | scripts | `:peft:262144` variants (about 1.8x train price) | **OOTB** |
| **In-flight weight updates** | blog | `kind="inflight"` sampling clients | **OOTB** |
| **Per-process MCP isolation, Harbor retries, Ray task per trial** | blog 1.1 | Your env/rollout code; cookbook uses asyncio in one process | **HARD** at 800 concurrent; irrelevant at 64 |

---

## 8. The full RL decision catalogue

Each block: Decision, Options, What Mercor did, Tinker/cookbook default, How practitioners decide, Recommendation at your scale (your scale = ~1,000 to 3,000 rollouts total, 8k to 20k tokens per rollout, Tinker, one person), One-line interview answer. Paper IDs below were taken from the cookbook/Tinker/SkyRL docs I read unless marked **UNVERIFIED**.

### Part A. Algorithm

**D1. RL method family**
- *Options:* GRPO (group-mean baseline, original also divides by std and averages per-sequence), Dr.GRPO (drop std and length normalisation), DAPO (token-level loss, asymmetric clip, dynamic sampling of non-trivial groups), GSPO (sequence-level ratio and clip), CISPO (clip the importance weight, keep every token's gradient), plain REINFORCE with a group baseline.
- *Mercor:* GRPO advantage without std (`advantage_estimator=grpo`, `GRPO_NORM_BY_STD=false`), DPPO loss, `prompt_mean` (DAPO's objective, blog) reduction.
- *Tinker default:* group-mean advantage, no std, `importance_sampling` loss, token sum (sync); `stable_reinforce` (async).
- *Practitioners:* the family differs mostly in three small knobs (baseline normalisation, aggregation, clipping), and the evidence for which is best is thin and setup-specific. Dr.GRPO (Liu et al., https://arxiv.org/abs/2503.20783) shows std and length normalisation add biases; DAPO (https://dapo-sia.github.io/, cited in SkyRL config) uses token-level loss and filters constant groups; GSPO (https://arxiv.org/abs/2507.18071) argues token-level ratios are noisy for long sequences and MoE; CISPO (https://arxiv.org/abs/2506.13585) was designed for long CoT; ScaleRL (https://arxiv.org/abs/2510.13786, cited by the Tinker doc and Mercor) compares loss families at scale.
- *Recommendation:* keep the cookbook default family (group-mean advantage, no std). It is already Dr.GRPO-like and needs no code. Change the loss only for async.
- *Interview line:* "I used GRPO-style group-mean advantages without std or length normalisation, because those two normalisers add known biases, and I changed one thing at a time."

**D2. Group size (rollouts per task)**
- *Options:* 2 to 4 (cheap, noisy), 8 (common floor), 16 to 32 (stable, costly).
- *Mercor:* 16 for the 35B and 397B hero runs (`N_SAMPLES_PER_PROMPT=16`); 8 for the overfit run (blog Step 3).
- *Tinker default:* `group_size=4` in `harbor_rl` and `math_rl`; Tinker research skill's multi-turn quick-start is "8 groups x 4 rollouts" (`skills/research/references/hyperparams.md:177-183`).
- *Practitioners:* group size sets how reliably the group mean estimates the task's expected reward and the chance of a mixed group. If a task has pass rate p, the probability a group of G is mixed is `1 - p^G - (1-p)^G`: for p=0.2, G=4 gives 0.59, G=8 gives 0.83, G=16 gives 0.97. With an LLM judge giving partial credit, mixed groups are nearly guaranteed and G matters less.
- *Recommendation:* G=8 for tasks you expect at 20-60% pass rate; G=4 only if the verifier gives graded partial credit. Never 1 (zero advantage, `data_processing.py:24-40`).
- *Interview line:* "Group size trades advantage noise against cost; I picked 8 so that a task at 20% pass rate gives a mixed group 83% of the time."

**D3. Advantage normalisation (divide by std or not)**
- *Options:* centre only; centre and divide by group std (original GRPO); batch-level normalisation; RLOO leave-one-out baseline.
- *Mercor:* centre only (`grpo_norm_by_std=false`).
- *Tinker default:* centre only (`data_processing.py:36-37`).
- *Practitioners:* std division up-weights tasks where all rollouts are nearly equal (tiny std) and is the "question-level difficulty bias" Dr.GRPO removes (https://arxiv.org/abs/2503.20783). With 0/1 rewards, std-normalised advantages are large for very easy or very hard tasks.
- *Recommendation:* centre only (default).
- *Interview line:* "Dividing by std makes near-solved or near-hopeless tasks dominate the gradient, so I only centred."

**D4. Loss aggregation across the batch**
- *Options:* token_mean (global token pool), sequence_mean (per-rollout average), prompt_mean (per-task average, then across tasks), constant-normalised sum (Dr.GRPO).
- *Mercor:* `prompt_mean` won: +3.9 points over token_mean (runs 4 vs 1, 3 passes over 480 held-out tasks, 32.54 +/- 1.19 vs 28.69 +/- 0.80 mean reward; `apex/assets/full_ablation_table.md`). Reason given: trajectories range 2k to 128k tokens so token_mean lets the longest-rolling prompts dominate.
- *Tinker default:* token sum (effectively token_mean).
- *Practitioners:* DAPO specifies prompt-level normalisation, ScaleRL highlighted it (blog refs 12, 13); Dr.GRPO argues for a constant denominator (blog ref 14). The evidence here is one ablation at one scale with +/-1 to 3 point single-pass noise (the blog's own warning), so treat 3.9 as suggestive.
- *Recommendation:* start with the default (zero code). If tasks differ >5x in length, apply the 15-line prompt_mean patch (section 7). Run the comparison only if you can afford 2 runs.
- *Interview line:* "Aggregation decides whose tokens count: a global token pool lets long rollouts dominate, prompt_mean gives every task equal weight; Mercor measured +3.9 points for it."

**D5. Policy loss and off-policy correction**
- *Options:* `importance_sampling`, `ppo` (ratio clip), `cispo`, `dppo`, GLM-5 `rollout_is`, GSPO, TIS-corrected PPO, `stable_reinforce`, plain REINFORCE.
- *Mercor:* DPPO (binary TV, delta 0.15) for the hero runs; ablation shows DPPO and the GLM-5 loss tie on score (29.03 vs 28.69 at epoch 1) but DPPO yields more, shorter turns (32 vs 21 turns). Both use rollout logprobs directly, avoiding the extra trainer forward pass that classic TIS needs, "a real saving at 100k-token trajectories".
- *Tinker default:* `importance_sampling` sync; `stable_reinforce` async. Docs: `importance_sampling` is unbounded and "can become unstable on stale data"; prefer `ppo` or `cispo` with stale data (`cb/rl/train.py` AsyncConfig docstring, `rl.md:313`).
- *Practitioners:* loss choice only matters once data is off-policy (async, multiple optimizer steps per batch, or inference/training numeric mismatch, which Tinker's own doc cites: https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/). For fully on-policy single-step training, all these losses reduce to nearly the same gradient.
- *Recommendation:* sync, one optimizer step per batch, `importance_sampling`. If you go async or use substeps, `cispo` (defaults) or `ppo`. Do not build DPPO.
- *Interview line:* "With one optimizer step per fresh batch the importance ratio is about 1 and the losses coincide; clipping variants matter only when data is stale, which is why Mercor needed DPPO in fully-async mode and I didn't."

**D6. KL to a reference model**
- *Options:* none; KL penalty folded into reward (Tinker's way); KL as a loss term (original GRPO, flagged mathematically inconsistent by the Tinker docs, refs https://arxiv.org/abs/2505.17508, https://arxiv.org/abs/2506.09477); early stopping on drift.
- *Mercor:* none (`USE_KL_LOSS=false`).
- *Tinker default:* `kl_penalty_coef=0.0`; `kl_sample_train_*` metrics are diagnostics of sampler/trainer drift, not a leash (`rl/metrics.py`).
- *Practitioners:* for short LoRA RL runs with low learning rate, drift is small and the KL term mostly slows learning; it matters for long runs where policy collapse or reward hacking appears. Cost: extra reference scoring pass.
- *Recommendation:* 0.0. Track `kl_policy_base` only if you turn it on; otherwise watch entropy and held-out reward.
- *Interview line:* "I skipped the reference KL: at LoRA scale and tens of steps the drift is small, the term is mathematically awkward in GRPO form, and it costs an extra scoring pass."

**D7. Entropy bonus**
- *Options:* none; fixed bonus; adaptive.
- *Mercor:* none visible in the script.
- *Tinker default:* not available in any built-in loss (**UNVERIFIED** for undocumented options); would require `forward_backward_custom`.
- *Practitioners:* entropy bonuses help avoid early collapse but are fiddly; DAPO's "clip-higher" was introduced to address entropy collapse instead (**UNVERIFIED** here, from my memory of the DAPO paper).
- *Recommendation:* none. Monitor entropy as a warning sign.
- *Interview line:* "Entropy collapse is the usual failure; I monitored it and used asymmetric clipping rather than a bonus."

**D8. Clip ranges**
- *Options:* symmetric 0.2 (PPO), asymmetric (clip-higher), CISPO one-sided cap, DPPO delta.
- *Mercor:* `EPS_CLIP_HIGH=4, EPS_CLIP_LOW=0.5` (GLM-5 loss, run 1); `DPPO delta 0.15` (hero).
- *Tinker default:* PPO 0.2 both sides; CISPO `[0.0, 4.0]`; GSPO uses sequence-ratio clips (the page says GSPO's clip range is much tighter; see https://tinker-docs.thinkingmachines.ai/tinker/losses/gspo/).
- *Practitioners:* Tinker's CISPO page says "there is little downside to dropping the lower bound and a real upside off-policy". The clip should match the loss's ratio definition (token vs sequence).
- *Recommendation:* defaults. Do not tune.
- *Interview line:* "Clipping bounds how far one stale batch can move the policy; I kept the loss's own defaults because the ranges are tied to the ratio definition."

### Part B. Optimisation

**D9. Learning rate (LoRA vs full fine-tuning)**
- *Options:* about 1e-6 full FT, about 1e-5 LoRA (the 10x rule), or the cookbook's calibrated SFT-LR times about 0.1.
- *Mercor:* 1e-6, betas (0.9,0.98), wd 0.01, clip 1.0, full fine-tuning on Megatron (`apex/scripts/...sh:119-122`).
- *Tinker default:* `harbor_rl` and `verifiers_rl` use 1e-5 for LoRA, consistent with Mercor 1e-6 x 10. `get_lr()` gives an SFT starting point: reference 7.5e-4 x model multiplier (Qwen3.6-35B-A3B 0.5 gives 3.75e-4; Qwen3.5-9B 0.55 gives 4.1e-4); the RL objective multiplier "about 0.1" (basis: "limited MATH evidence") gives about 3.7e-5 to 4.1e-5 (`skills/research/references/hyperparams.md:66`, `cb/lr_multipliers.json`).
- *Practitioners:* LoRA needs about 10x the full-FT LR (https://thinkingmachines.ai/blog/lora, restated in the LoRA primer); the optimum does not depend on rank. RL can be destabilised by aggressive updates ("tune and check held-out reward on your task").
- *Recommendation:* 1e-5 first (matches both rules). If the reward curve is flat after about 10 steps, 3e-5 to 4e-5. Do not exceed 1e-4 (UNVERIFIED limit).
- *Interview line:* "Mercor trained full fine-tuning at 1e-6; LoRA wants about 10x, so 1e-5, which is also the cookbook's default."

**D10. LoRA rank**
- *Options:* 1 to 8, 32 (default), 64 to 128.
- *Mercor:* N/A (full fine-tuning).
- *Tinker default:* 32.
- *Practitioners:* "LoRA Without Regret" and the primer: RL has very low information per episode so small ranks match full FT; the first run already exceeding the information in a typical RL dataset happens at rank 1 (https://thinkingmachines.ai/blog/lora; the dossier's `fg-cookbooks.md` quotes it).
- *Recommendation:* 32 (default). Dropping to 8 saves nothing on Tinker pricing (not billed by rank, **UNVERIFIED**).
- *Interview line:* "RL carries little information per sample, so rank 32 is already generous."

**D11. Batch size, mini-batches, substeps**
- *Options:* one optimizer step per batch (on-policy); several mini-batches per batch (needs clipping); big batches.
- *Mercor:* train batch 16 prompts, mini-batch 16, so exactly one optimizer step per batch of 256 rollouts (`TRAIN_BATCH_SIZE=16`, `POLICY_MINI_BATCH_SIZE=16`); overfit run 32 tasks x 8 synchronous.
- *Tinker default:* `groups_per_batch=8`, `num_substeps=1` (`harbor_rl`); `num_substeps>1` "Requires PPO objective ... decrease LR with higher values" (`hyperparams.md:156-160`).
- *Practitioners:* more rollouts per step reduce gradient noise but cost linearly; one-step-per-batch keeps you on-policy so you do not need clipping. LoRA "is less tolerant of large batch sizes" and rank does not fix it (LoRA primer).
- *Recommendation:* 8 groups x 8 rollouts = 64 rollouts per step, `num_substeps=1`.
- *Interview line:* "One optimizer step per fresh batch keeps the data on-policy, so I could use the simplest loss."

**D12. Optimizer details (betas, weight decay, grad clip)**
- *Options:* Adam betas 0.9/0.95 (Tinker) vs 0.9/0.98 (Mercor); weight decay 0 vs 0.01; grad clip none vs 1.0.
- *Mercor:* 0.9/0.98, 0.01, 1.0.
- *Tinker default:* 0.9/0.95, eps 1e-8, no wd, no clip (`cb/rl/train.py:388`, `tk/.../optimizer.py:29-46`). The cookbook hard-codes these.
- *Practitioners:* gradient clipping guards against rare huge-advantage batches; in a sum-loss setting with no std normalisation the gradient scale scales with token counts, so a clip is a real safety net.
- *Recommendation:* keep defaults. If you see a loss spike, add `grad_clip_norm=1.0` (one-line patch). **UNVERIFIED** that `grad_clip_norm` is honoured server-side in all models.
- *Interview line:* "Clipping the gradient norm is cheap insurance when the loss is a token sum."

### Part C. Rollouts

**D13. Sync vs async**
- *Options:* sync (generate a full batch, train, repeat), sync with streaming minibatches, async with 1 to k steps ahead, fully async with in-flight weight updates.
- *Mercor:* fully async, max staleness 3, concurrency 550, because "long-horizon the default is fully-async ... to minimize the effect of stragglers" (blog Step 2).
- *Tinker default:* sync; async opt-in via `sampling_steps_ahead`; docs: "2 is a reasonable place to start".
- *Practitioners:* async removes idle GPU time waiting on the slowest rollout, at the cost of staleness (which needs a corrected loss). On a managed service you are not paying for idle GPUs, you pay per token, so async saves wall-clock, not dollars.
- *Recommendation:* sync (`sampling_steps_ahead=None`) for the overfit run and first real run. If rollouts are slow (Modal startup, judge latency), try `sampling_steps_ahead=1` with `loss_fn=ppo` or the default `stable_reinforce`.
- *Interview line:* "Async hides stragglers, but on a pay-per-token service it only saves wall-clock, so I stayed synchronous until wall-clock became the bottleneck."

**D14. Sampling temperature**
- *Options:* 1.0, below 1 (less exploration), above 1.
- *Mercor:* 1.0 (`TEMPERATURE=1.0`, also passed to the agent's LLM calls so train and sample match).
- *Tinker default:* 1.0 with the comment "T=1 is near-optimal ... non-1 temperatures currently do not play well with KL penalty" (`cb/rl/train.py:661-664`).
- *Practitioners:* the importance ratio assumes you sample from the distribution you train on; any temperature other than 1 makes the sampler differ from the trained policy. A counter-example in the dossier found T=0.1 better on a small logic task (single anecdote, `fg-cookbooks.md`).
- *Recommendation:* 1.0.
- *Interview line:* "Temperature 1 keeps the sampler equal to the policy I'm differentiating."

**D15. Max tokens, turns, context, and the wrap-up nudge**
- *Options:* per-turn cap, trajectory cap, turn cap, tool-call cap; what to do at the limit (penalise, zero, clamp, mask, nudge).
- *Mercor:* 160k train context, 256k eval, 50k tokens per turn (`LLM_MAX_PER_TURN_TOKENS=50000`; 40k for 397B), 100 steps max, agent timeout 3,500 s, tool results truncated to 42,000 chars, nudge at 20% remaining (+3.0 pts).
- *Tinker default:* `harbor_rl`: `max_tokens=8192`, `max_turns=10`, `max_trajectory_tokens=32K`, `context_overflow_reward=-0.1`; `agentic()` preset: 10 turns, 65,536 tokens, 30 tool calls, clamp to <=0 on limits.
- *Practitioners:* overflow looks like failure but is a harness artefact; the cookbook's own Kimi table had 60% of episodes ERROR from overflow at 32K. Mercor's nudge gets +3.0 because fewer rollouts blow the budget and get zeroed. Keep max_turns/tokens at the smallest values the task needs, because cost is quadratic in turns.
- *Recommendation:* `max_turns` 15 to 20, `max_trajectory_tokens` 20k, per-turn `max_tokens` 2k to 4k, tool-result truncation, a nudge at 80% (small patch). Treat overflow as a measured rate, not an error.
- *Interview line:* "I capped context at the smallest the tasks needed, truncated tool output, and added a wrap-up nudge because an overflowed rollout teaches nothing."

**D16. Error handling and infra failures**
- *Options:* fail the step; retry the rollout; drop the group; mask the trajectory; train the failure as reward 0.
- *Mercor:* fix errors before training, "do not rely on masking errors during RL too much"; classify each as fail-the-trial vs retry; per-process MCP isolation; timeouts on everything (blog 1.1).
- *Tinker default:* `FailFast` for Qwen (`cb/rl/rollout_presets.py:169-184`); `RetryOnFailure`, `MinViableGroup` available; `HarborReward` silently converts grader exceptions to reward 0.0 (`harbor_tools.py:86-88`).
- *Practitioners:* a failed sandbox scored as 0 teaches the model the task is hard; at group level it fabricates variance.
- *Recommendation:* `rollout_error_tolerance=RetryOnFailure(...)` with per-rollout timeout; change the grader to raise, or count `grading_error` and drop the group.
- *Interview line:* "I never let an infra failure be scored as a model failure; it poisons the advantage."

**D17. Reward design (judge, partial credit, penalties)**
- *Options:* binary pass/fail; fraction of rubric items; format bonus; length penalty; judge ensemble.
- *Mercor:* judge-scored rubric criteria, per-criterion scores become the reward (`apex/README.md:104-111`); no length penalty in the hero run (ALP did not help); judge keys round-robined with retries.
- *Tinker default:* whatever your `reward_fn`/`compute_group_rewards` returns; sum of per-step rewards plus group reward; a rubric recipe (`cb/recipes/rubric`) exists as a template.
- *Practitioners:* partial-credit rewards make mixed groups nearly certain and help early learning but are easier to game; a cheap judge adds noise. Hack-hunting by reading transcripts is the standard guard.
- *Recommendation:* programmatic verifier first (your M05 plan). If you use a judge, a rubric fraction with a fixed judge model and temperature 0, and read 10 transcripts per 10 steps.
- *Interview line:* "The reward is the product; I read transcripts for hacks every few steps."

### Part D. Data, evaluation, checkpoints

**D18. Filtering zero-variance groups**
- *Options:* keep; drop before training; resample until non-constant (DAPO dynamic sampling).
- *Mercor:* `ZERO_VARIANCE_FILTER=true`, tol 1e-6.
- *Tinker default:* off (`remove_constant_reward_groups=False`); exact equality; if all groups are constant, keeps one to avoid a crash.
- *Practitioners:* saves nothing on sampling cost (the rollouts are already paid) but avoids gradient dilution under token-mean aggregation. Under sum aggregation constant groups contribute exactly zero gradient anyway, so the benefit is mainly cleaner metrics and avoiding a no-op step.
- *Recommendation:* on.
- *Interview line:* "A group where everything scored the same carries no advantage; I dropped it so metrics reflect real learning signal."

**D19. Task filtering by pass rate, and curriculum**
- *Options:* train on all; keep only tasks with baseline pass rate strictly between 0 and 1; staged curriculum; online pruning.
- *Mercor:* overfit run uses 32 tasks "each with non-zero reward variance during offline eval"; hero runs use all 1,928 tasks for up to 3 epochs (`EPOCHS=3`, script) with explicitly "no curriculum learning" (blog Step 5).
- *Tinker default:* none; tasks served in sorted order, deterministic batches, `num_epochs=1`.
- *Practitioners:* tasks at pass 0/8 or 8/8 waste rollouts; your M05 plan already uses a 1/8 to 7/8 band.
- *Recommendation:* baseline each task with 8 samples (about $0.15 per rollout at XS with a judge), keep tasks in 1/8 to 7/8. Shuffle (the cookbook does not).
- *Interview line:* "Only tasks the model sometimes solves produce a gradient, so I measured pass rates first and trained inside that band."

**D20. Evaluation cadence and held-out set**
- *Options:* in-loop eval every k steps; offline eval of saved checkpoints; held-out frozen split.
- *Mercor:* eval every 20 steps (`EVAL_INTERVAL=20`) on a held-out 480-task benchmark; each ablation arm judged at its epoch-1 checkpoint over 3 passes; "single-pass evals over 480 tasks are noisy (+/-1 to 3 points)".
- *Tinker default:* `eval_every=20` in `Config`, but `harbor_rl` sets 5; its eval set is the training tasks at group_size 1 (`harbor_env.py:244-247`), rolled out in full each time.
- *Practitioners:* inline eval over all tasks multiplies cost; the cookbook's rubric README itself warns "even though the reward goes up, there is no guarantee the model is actually better".
- *Recommendation:* `eval_every=0`, freeze a held-out split before any training, evaluate base and final checkpoints offline with a paired bootstrap on tasks (M05 step 8).
- *Interview line:* "Reward on the training set tells you the optimizer works, not that the model improved; I only trust a frozen held-out split with a task-level bootstrap."

**D21. Checkpoint selection and cadence**
- *Options:* last; best on held-out; average; early stop on drift.
- *Mercor:* "We take the final checkpoint of each run" (blog intro); ablations use epoch-1 checkpoints.
- *Tinker default:* `save_every` periodic (7-day TTL by default) and final checkpoint kept; no best-checkpoint logic.
- *Practitioners:* selecting on a noisy eval overfits the eval; final-checkpoint reporting is simpler and honest.
- *Recommendation:* `save_every=5`, report the final checkpoint plus one earlier for the curve; select nothing on held-out.
- *Interview line:* "I report the final checkpoint so I'm not tuning on the test set."

**D22. Reference model**
- *Options:* the starting weights; an SFT'd model; none.
- *Mercor:* none needed (no KL).
- *Tinker default:* training model's base weights via `KLReferenceConfig` (only if `kl_penalty_coef>0`).
- *Recommendation:* none.
- *Interview line:* "With no KL penalty there is no reference model to choose."

**D23. Base model choice**
- *Options:* small dense (Qwen3.5-4B/9B), ~30B MoE (Qwen3.6-35B-A3B, Nemotron-3.5-Lightning-30B-A3B), bigger.
- *Mercor:* Qwen3.6-35B-A3B for ablations, Qwen3.5-397B-A17B for the hero run; base model score matters: untrained 35B scores 22.74% mean reward, 9.10% pass@1 on the held-out 480 (ablation table).
- *Tinker:* see 2.1. 35B-A3B costs about 1.2x to 1.3x the 9B per rollout at S to M (merged), a small premium for a model with agentic training (Mercor's choice).
- *Practitioners:* the base model must already solve a nontrivial fraction of your tasks, otherwise groups are all-zero. Cheaper models also let you afford more rollouts.
- *Recommendation:* Qwen3.5-9B (dense, flat price per token, thinking-capable) for the first run; Qwen3.6-35B-A3B if the 9B baseline is under about 10% and you can afford 1.3x; consider Nemotron-3.5-Lightning-30B-A3B if splintering turns out to be a problem (Section 6.5).
- *Interview line:* "I picked the cheapest model whose baseline was in the 20-60% band on my tasks, because below that RL has nothing to learn from."

**D24. SFT warmup**
- *Options:* none; SFT on filtered successful traces then RL; distillation.
- *Mercor:* none, deliberately ("RL without SFT warmup because RL is the hardest part to get right").
- *Tinker default:* n/a, loop starts from base weights.
- *Recommendation:* none; your goal is understanding RL.
- *Interview line:* "I skipped SFT so any gain would be attributable to the RL loop."

**D25. Renderer / thinking mode**
- *Options:* `qwen3_5` (thinking), `qwen3_5_disable_thinking`, `qwen3_5_preserve_thinking`; Nemotron preserved-thinking.
- *Mercor:* tool/reasoning parsers `qwen3_xml` / `qwen3`, TITO bookkeeping in harness.
- *Tinker default:* recommended renderer per model (`cb/model_info.py:24`: Qwen3.5 family names listed). None of the Qwen3.5/3.6 renderers claims the extension property.
- *Practitioners:* thinking tokens inflate sample and train cost; stripping history reasoning breaks prefix merging; preserving it increases prompt tokens.
- *Recommendation:* `qwen3_5_disable_thinking` for the cheapest first run (short outputs, fewer tokens), or `qwen3_5_preserve_thinking` if reasoning is needed; run the free prefix check first.
- *Interview line:* "Whether a turn can be appended to the previous one depends on the renderer; that decides if training cost is linear or quadratic in turns."

---

## 9. Verification status, free checks, and open items

**Verified in this session (code or fetched page):** Tinker rate card and model list; Qwen3.6-35B-A3B availability; loss formulas; LoRA primer; AdamParams defaults and cookbook's hard-coded Adam call; compute_advantages; token-sum aggregation statement; AsyncConfig semantics ("nothing discarded"); Qwen3.5 renderer extension-property flag; Nemotron renderer flag; harbor_rl structure, eval set not held out, FailFast default, grading-error-to-zero; SkyRL loss list and `prompt_mean`/`dppo`/`rollout_is` code; SkyRL Tinker-server direction; issue #1949 and #1959 status; Modal, Daytona and E2B price pages; Mercor script knobs and node counts.

**UNVERIFIED / assumptions:** the multi-turn cache hit *rate* (the field that reports it exists, see 10.1); judge cost and number of rubric items per APEX task; sandbox lifetime per turn; whether Modal's "3x" is already in the quoted price; whether Starter's 100 "containers" caps sandboxes; Tinker max LoRA rank; whether a full-FT variant exists; PPO threshold configurability (docs contradict themselves); whether `grad_clip_norm` is honoured; the DAPO entropy claim; that a SkyRL-served Tinker endpoint works with the cookbook unmodified; Mercor's hero-run wall-clock and cost (not published); real step-time per rollout on Tinker.

**Free checks to run before spending anything (no paid calls):**
1. *Prefix check:* with the tokenizer only (`tinker_cookbook.tokenizer_utils.get_tokenizer`, a Hugging Face download), render a fake 6-turn tool conversation with `qwen3_5`, `qwen3_5_disable_thinking`, `qwen3_5_preserve_thinking` and `nemotron3_ultra_preserve_thinking`, and count how many `Datum`s `trajectory_to_data` returns. This settles the merged-vs-splintered question that swings the cost 4x to 9x. The cookbook has a helper `_verify_extension_property` in `cb/renderers/renderers_test.py:1554`.
2. *Judge cost:* count rubric items and prompt sizes in `data/samples/*/tests/` and price them at the actual judge model.
3. *Modal:* confirm in the Modal dashboard whether sandbox rate shown includes the multiplier, and the sandbox concurrency cap.
4. *Cache hit rate:* the first paid smoke run reports `prompt_cache_hit_tokens` per turn; compute `hit / (prompt tokens)` per turn before extrapolating (section 10.1).
5. *Ledger:* add a second ledger line for judge and Modal; `lab.py` only sees Tinker tokens, and `lab.py:Run.record` charges full prefill (no cached discount), so it overestimates prefill cost by up to about 5x on the re-sent prefix.

**Options for your CLAUDE.md rule 14 ("simplest possible" baseline):** Option A (minimal): `harbor_rl` as shipped, Qwen3.5-9B, `group_size=8 groups_per_batch=8`, sync, `importance_sampling`, no KL, `lora_rank=32 learning_rate=1e-5 max_turns=15 max_trajectory_tokens=20000 eval_every=0`, a programmatic verifier, 15-step overfit then 40 steps. Estimated $53 to $85 (overfit) and $141 to $226 (40 more steps), per section 6.4C. No patches. Option B (Mercor-flavoured): Option A plus the prompt_mean advantage rescale, the 80% nudge, zero-variance filter with tolerance. About 40 lines of changes. Option C (faithful replica of the APEX pipeline on hosted Tinker): custom ECR-Modal sandbox factory, MCP tool wrapper, judge reward, retry strategy; weeks of work and the cost in 6.4A. Not recommended.

*Sources (all fetched 2026-11-22):* https://thinkingmachines.ai/tinker/pricing/ ; https://tinker-docs.thinkingmachines.ai/tinker/models/ ; https://tinker-docs.thinkingmachines.ai/tinker/losses/ (and /ppo/, /cispo/, /dro/, /gspo/, /importance-sampling/, /stable-reinforce/, /custom/) ; https://tinker-docs.thinkingmachines.ai/tinker/lora-primer/ ; https://tinker-docs.thinkingmachines.ai/tinker/howto/inflight_sampling/ ; https://api.github.com/repos/skyrl-project/SkyRL/issues/1949 and /1959 ; https://modal.com/pricing ; https://www.daytona.io/pricing ; https://e2b.dev/pricing. Local: `external/tinker-cookbook`, `external/tinker`, `external/skyrl`, `external/apex-skyrl-recipe`, `reports/00_blog_mercor.md`, `~/Desktop/Rl/r09/core/lab.py`, `~/Desktop/frontier-playbook/missions/M05-grpo-on-your-env.md`, `~/Desktop/frontier-dossier/reports/fg-cookbooks.md`.

---

# 10. Addendum (second and third requests): cache cost, masking, every small knob, zero-variance groups, renderers

Pins unchanged. `cb/` = `external/tinker-cookbook/tinker_cookbook/`, `tk/` = `external/tinker/`, `sky/` = `external/skyrl/skyrl/`, `apex/` = `external/apex-skyrl-recipe/`.

## 10.1 Does Tinker cache the prefix across turns, and is it discounted? (explicit answer)

**Short answer.** Yes, there is a prefix cache, it is billed at a discount, and the SDK tells you per call how many prompt tokens were billed as cache hits. What is NOT documented is the hit rate you will actually get across turns of one agent episode, so I price three cases (0%, 90%, 100%) and give you a free-to-read measurement.

**Evidence, in order of strength:**
1. *Pricing page* (https://thinkingmachines.ai/tinker/pricing/, https://tinker-docs.thinkingmachines.ai/tinker/models/, fetched 2026-11-22): a "Cached prefill" column for every model, about 0.2x the prefill price (Qwen3.6-35B-A3B $0.09 vs $0.45; Qwen3.5-9B $0.06 vs $0.30; Nemotron-Lightning $0.0368 vs $0.184), and the note "When sampling, input tokens reused from the prompt cache are billed at the cached prefill rate shown for each model."
2. *SDK field:* `SampleResponse.prompt_cache_hit_tokens: int` = "Number of prompt tokens billed as prefix-cache hits." For `num_samples > 1` the shared prompt is not multiplied; the other samples' prefill "is billed as cache hits" (`tk/src/tinker/types/sample_response.py:45-49`, `tk/docs/api/types.md:1951-1958`).
3. *Cookbook accounting:* `TokensWithLogprobs.prompt_cache_hit_tokens` is filled on every turn (`cb/completers.py:31-32,158-164`); `rollout_usage` splits each turn's prompt into cached vs uncached (`cb/rl/train.py:816-836`); `CostTracker` prices with all four rates fetched from https://tinker-docs.thinkingmachines.ai/tinker/models.json (`cb/utils/cost_estimation.py:44-154`) and logs `cost/step_usd` and `tokens/*` every step. A training run therefore tells you its own cache hit rate and cost per step for free once you start it.
4. *Docs on scoring:* `prompt_logprobs_last_n` explicitly relies on "its prefix cache" so that scoring a short suffix of "a long, recently used prompt costs about as much as the suffix" (`tk/docs/api/samplingclient.md:80-92,195-206`). The cache is a real, advertised feature.
5. *Caveats from the docs:* each inflight sampling client gets "its own KV cache"; "every save creates a new cache namespace" (inflight sampling doc), so async runs with inflight updates will restart cache more often. A cache hit also needs the new prompt to share a *token* prefix with an earlier request, which depends on the renderer (below).

**How the renderer affects the hit rate.** Turn N+1's prompt is the re-rendered full history. If the renderer reproduces the previous prompt plus the model's sampled tokens exactly (the extension property), the whole previous context is a prefix and can hit. If it rewrites the previous assistant turn (Qwen3.5/3.6 strip earlier reasoning by default and write empty think blocks, `cb/renderers/qwen3_5.py:73-93`), the prompt matches only up to the first changed token, so you lose the cache from the previous assistant message onward each turn. Still most of a long context is earlier turns that are unchanged, so I expect a high hit rate but I cannot prove it without a call. **UNVERIFIED hit rate.**

**Your lab ledger:** `core/lab.py:Run.sample` already stores `cached=resp.prompt_cache_hit_tokens` in the DB (lines 139-142), but `record()` prices all prefill at the full rate (lines 122-124), and passes `prefill=len(prompt)*n`, so for `n>1` it also overcounts shared prompts. Both errors go the safe direction. The Tinker rate table in `lab.py:40-47` matches the pricing page for the five models you listed (Qwen3.6-35B-A3B 0.45/1.335/1.177; Qwen3-8B 0.195/0.60/0.44; Qwen3.5-4B 0.33/1.005/0.737; Qwen3.5-9B 0.30/0.807/1.463; Nemotron-Lightning 0.184/0.495/0.44).

**How you would find out for real:** (a) run one 3-turn toy episode through `TinkerTokenCompleter` and print `prompt_cache_hit_tokens` against prompt length each turn; (b) let `CostTracker` run for the first training step and read `tokens/prefill_cached` vs `tokens/prefill_uncached`; (c) reconcile against the billed amount with your `lab.py reconcile`.

**Cost of the case you specified:** 30 turns, final context 60k, 20k sampled tokens in total (667 sampled and about 1,200 tool-result tokens per turn, 4k initial prompt). Total prompt tokens re-sent over the 30 turns = **932k** (of which only 58k are seen for the first time); training example = 60k tokens if turns merge, 952k if every turn splinters. Per rollout, Tinker only, USD (script: `scripts/d_cost_cache_case.py`, same formulas as section 6.1):

| Model | Sample | Prefill, 0% cache hit | Prefill, 90% hit | Prefill, 100% hit | Train, merged (60k) | Train, splintered (952k) |
|---|---|---|---|---|---|---|
| **Qwen3.6-35B-A3B** | 0.027 | 0.419 | 0.136 | 0.105 | 0.071 | 1.121 |
| Qwen3.5-9B | 0.016 | 0.280 | 0.091 | 0.070 | 0.088 | 1.393 |
| Qwen3.5-4B | 0.020 | 0.308 | 0.100 | 0.077 | 0.044 | 0.702 |
| Nemotron-3.5-Lightning-30B-A3B | 0.010 | 0.171 | 0.056 | 0.043 | 0.026 | 0.419 |
| Qwen3-8B (32K context only: cannot hold a 60k trajectory; shown for price only) | 0.012 | 0.182 | 0.059 | 0.045 | 0.026 | 0.419 |

Totals per rollout, Tinker only:

| Model | 0% hit, merged | 90% hit, merged | 100% hit, merged | 90% hit, splintered |
|---|---|---|---|---|
| **Qwen3.6-35B-A3B** | **$0.517** | **$0.234** | **$0.202** | **$1.283** |
| Qwen3.5-9B | 0.384 | 0.195 | 0.174 | 1.500 |
| Qwen3.5-4B | 0.372 | 0.164 | 0.141 | 0.822 |
| Nemotron-Lightning-30B-A3B | 0.208 | 0.092 | 0.079 | 0.484 |

Add about **$0.078** for Modal (1 core + 2 GiB agent sandbox for 720 s, plus a 2 core + 8 GiB grading sandbox for 300 s) and your **$0.005 to $0.03** judge: Qwen3.6-35B-A3B, 90% hit, merged = **$0.32 to $0.34** per rollout; 0% hit, merged = $0.60 to $0.62; 90% hit, splintered = $1.37 to $1.39. Nemotron-Lightning, 90% hit, merged = $0.18 to $0.20.

**What this means for the context cap.** Cost per rollout versus context cap (Qwen3.6-35B-A3B, 90% hit, 8 / 16 / 30 turns for 16k / 32k / 60k, 667 sampled tokens per turn): Tinker-only merged **$0.040 / $0.096 / $0.234**, splintered **$0.115 / $0.394 / $1.283** (Qwen3.5-9B: merged $0.037 / $0.085 / $0.195, splintered $0.130 / $0.455 / $1.500). Going from a 16k cap to 60k multiplies the merged Tinker cost by about 6x and the splintered cost by about 11x, because re-sent prefill grows quadratically in turns while the cache only discounts it. With judge and Modal added (about $0.08 to $0.11), your $250 buys about 1,700 rollouts at 16k, about 1,450 at 32k merged, about 780 at 60k merged (35B), about 180 at 60k splintered. Recommendation: **cap context at 16k to 32k for the first two runs**, and decide on 60k only after the free prefix check (section 9, check 1) shows turns merge; if they do not merge, either use a renderer that does (Nemotron-Lightning: about 2.5x cheaper than Qwen3.6-35B-A3B at 60k merged, and its renderer merges) or stay at 16k to 20k.

## 10.2 Loss masking and per-token advantages in multi-turn episodes

**How a training example is laid out** (`cb/rl/data_processing.py:117-232`, `trajectory_to_data`). For each turn the code appends, in order, the *new observation tokens* (system/user/tool text since the last turn) then the *sampled action tokens*. For each position it appends four parallel lists:
- `full_sequence` (token IDs), `sampled_logprobs`, `advantages`, `mask` (lines 251-258).
- Observation positions: logprob `0.0`, advantage `0`, mask `0.0`. Action positions: the sampler's logprob, the trajectory advantage, mask `1.0` (lines 253-258).
- Everything is shifted by one (`[1:]`, lines 177-179) so position i predicts token i+1.

So: **assistant-only loss, tool and environment tokens weighted 0, and the same scalar advantage broadcast to every sampled token of every turn in the trajectory** (`action_advantage = traj_advantage`, line 247). No per-turn or per-token credit assignment, no discounting: one trajectory-level number from `compute_advantages` (reward minus group mean).

**Where the mask actually lives.** The `mask` entry is *not* sent to the server: `_remove_mask` deletes it before `forward_backward` (`cb/rl/train.py:274-278`, applied at 395, 403, 2323). The server-side RL losses accept exactly `target_tokens`, `logprobs`, `advantages` ("passing an extra key such as `weights` is rejected"), and the Tinker doc says "the advantages act as the per-token mask ... 0 excludes a position from the loss". `mask` is used only client-side (KL penalty at `cb/rl/metrics.py:213-224`, metrics). For `importance_sampling`, `ppo`, `cispo`, `gspo` every term is multiplied by the advantage, so zero-advantage tokens contribute zero loss and zero gradient. **Hazard (UNVERIFIED):** the `dro` loss has a quadratic term `0.5*beta*(p - q)^2` that does not carry the advantage factor (formula in the DRO doc), and observation positions have `q = 0.0`, so unless the server masks them it would penalise prompt tokens. Do not use `dro` with the cookbook datum layout without checking. `gspo` needs an extra `sequence_ratio_mask` input that the cookbook's `trajectory_to_data` does not produce (only `recipes/rl_loop.py:272` builds it); using `loss_fn="gspo"` through `train.py` needs a patch.

**Turn-level masking that does exist:** transitions flagged `parse_error_masked` (set by `ParseErrorPolicy(mask_error_turns=True)`) get mask 0 and advantage 0 (`data_processing.py:244-247`, `cb/rl/types.py` `PARSE_ERROR_MASKED_METRIC_KEY`); surrounding turns still train.

**Truncated and max-token episodes.**
- *Per-turn truncation* (the sampler returns `stop_reason="length"`, i.e. the model ran out of `max_tokens` mid-turn): with the defaults `harbor_rl` uses, `build_agent_tool_env` is called with no `rollout_config`, so `terminate_on_length=True` (`cb/tool_use/agent_tool_message_env.py:484-491`). `EnvFromMessageEnv.step` then ends the episode with reward `context_overflow_reward` (-0.1) and `stop/max_tokens=1` and skips grading (`cb/rl/message_env.py:179-195`). The truncated action tokens are *already in the trajectory* as a transition, so they are trained on with the (negative-ish) advantage. If you pass a `rollout_config` with token limits, `terminate_on_length=False` ("LENGTH-continue"): the truncated turn is kept and the episode continues until a cumulative budget ends it (`rollout_limits.py` docstring, check order 2-3).
- *Context overflow* (next prompt would exceed `max_trajectory_tokens`): the episode ends with `context_overflow_reward` and no grading (`message_env.py:225-241`). With the `agentic()` preset the grader still runs and the reward is clamped to `min(reward, 0)` (`rollout_presets.py:98-149`).
- *Initial prompt too long:* `InitialObservationOverflow` returns a synthetic zero-token transition with `context_overflow_reward`; it produces no datum but its reward counts toward the group mean (`cb/rl/types.py:84-110`).
- Mercor, for comparison: per-turn truncation ("length") forces reward 0 *and trains on it* ("we want to train on it", `apex/.../tito_harbor_generator.py:520-529`); context-length overflow is trained unless `apply_overlong_filtering` (loss mask zeroed, lines 539-541); response is cut to `max_seq_len - len(prompt)` (543-545).

**Errored rollouts: dropped or reward 0?**
- *Cookbook:* depends on `rollout_error_tolerance`. Default for Qwen is `FailFast`: any exception propagates, cancels the group, and (in the sync loop) crashes the step (`cb/rl/rollout_strategy.py:113-146`). `RetryOnFailure(max_retries=3, per_rollout_timeout=...)` retries with fresh envs; if the budget runs out the exception is re-raised "to avoid partial-group bias" (149-175). `MinViableGroup` accepts a smaller group once `min_successful` rollouts finish, centring against the actual group size, or drops the whole group (295-330). So infra errors are dropped or retried, never silently scored.
- *But grader failures are scored as reward 0:* `HarborReward.__call__` catches any exception and returns `(0.0, {"grading_error": 1.0})` (`harbor_tools.py:86-88`), and a missing reward file also returns 0.0 (line 122-123). That is the one place where an error becomes a training signal. Count `grading_error` in metrics and treat as a failure to fix.
- *Mercor:* any error in a group zeroes the whole group (reward 0, loss mask 0), too many timeouts zero the group, a few timeouts mask only those trajectories (`tito_harbor_generator.py:596-640`, rules 1 and 2). In SkyRL the `zero_variance_filter` treats a trajectory with `sum(loss_mask)==0` as not "live", so masked trajectories do not make a constant group look varied (`sky/train/utils/trainer_utils.py:637-667`).

## 10.3 Every hyperparameter: cookbook default, Mercor value, recommendation at small scale

"Rec." is for roughly 1,000 to 3,000 total rollouts of 8k to 30k tokens on Qwen3.5-9B or Qwen3.6-35B-A3B via the cookbook. Defaults are for `harbor_rl` (`cb/recipes/harbor_rl/train.py` CLIConfig) unless stated; `Config` defaults from `cb/rl/train.py`.

| Knob | Cookbook default (file:line) | Mercor | Rec. | Why |
|---|---|---|---|---|
| Learning rate | 1e-5 (`harbor_rl/train.py` CLIConfig; `train.py:2736` docstring) | 1e-6 full fine-tune | **1e-5**; try 3e-5 to 4e-5 if flat after 10 steps | LoRA is about 10x full-FT; `get_lr` x 0.1 RL multiplier gives about 3.7e-5 to 4.1e-5 (`hyperparam_utils.py:105-136`, `lr_multipliers.json`) |
| LR schedule | constant: `learning_rate` passed unchanged every step, logged as `optim/lr` (`train.py:1146,1645,2562`) | none visible (constant) | constant | no warmup/decay in the RL loop; keep it |
| LoRA rank | 32 (`Config.lora_rank`, `train.py:656`; `serviceclient.md:86`) | n/a | **32** | RL needs little capacity; not rank-priced (UNVERIFIED) |
| Adam beta1/beta2 | 0.9 / 0.95 (`train.py:388,2341`) | 0.9 / 0.98 | defaults | SDK accepts other values but cookbook hard-codes these |
| Adam eps | 1e-8 in cookbook (`train.py:388`); SDK default 1e-12 (`optimizer.py:39`) | PyTorch default | default | |
| Weight decay | 0.0 (`optimizer.py:42`) | 0.01 | 0.0 | |
| Grad clip | 0.0 = none (`optimizer.py:45`) | 1.0 | 0.0; add 1.0 only after a loss spike | not exposed by cookbook, one-line patch |
| groups per step (`groups_per_batch`) | 8 (`harbor_rl`); 100 (`math_rl`) | 16 prompts | **8** (overfit), 8 to 16 (real) | cost is linear in it |
| `group_size` | 4 (`harbor_rl`) | 16 (hero), 8 (overfit) | **8**; 4 only with partial-credit rewards | mixed-group probability, D2 |
| `num_substeps` (minibatches per batch) | 1 (`train.py:654`) | 1 optimizer step per batch (`mini_batch=train_batch=16`) | **1** | `>1` needs a clipped loss and a lower LR (`hyperparams.md:156-160`) |
| Rollout temperature | 1.0 (`Config.temperature`, `train.py:664`; `completers.py:115`) | 1.0 | **1.0** | sampler must equal policy |
| top_p / top_k | not exposed: `TinkerTokenCompleter` passes only `stop`, `max_tokens`, `temperature` (`completers.py:147-151,214-216`); SDK supports `top_p`, `top_k`, `seed` (`tk/docs/api/types.md:182-202`) | top_p 1.0, top_k -1, min_p 0.0 (`archipelago_tito.yaml`) | leave unset (= 1.0 / -1) | any truncation makes the sampled distribution differ from the trained one and biases the ratio |
| Eval temperature | in-training `RLTestSetEvaluator` samples at 1.0 (`metric_util.py:311`); offline `harbor_rl/eval.py` defaults to **0.0** (greedy, line 51) | same temperature as training (`run_eval.sh` passes `$TEMPERATURE`) | report both once: T=1.0 for comparability with the training curve, T=0.0 only if you want a deterministic number | train/eval temperature mismatch silently moves the headline |
| `max_tokens` per turn | 8192 (`CLIConfig`, `Config.max_tokens`) | 50,000 (35B) / 40,000 (397B) | **2048 to 4096** | per-turn cap bounds a runaway thought; the nudge and context cap bound the rest |
| `max_turns` | 10 (`harbor_rl`, `agentic()`) ; fallback 5 (`agent_tool_message_env.py:464-468`); eval 10 | 100 steps (`archipelago_tito.yaml`) | **15 to 20** | cost grows about quadratically in turns |
| `max_trajectory_tokens` (context) | 32K (`CLIConfig`); 65,536 in `agentic()` | 160k train / 256k eval | **16k to 32k** (section 10.1) | |
| Command / grader / sandbox timeouts | 120 s / 60 s / 3,600 s | tool call 600 s, agent 3,500 s, sandbox 6,000 s | grader at least 300 s if it runs a judge | 60 s kills LLM-judge graders |
| `context_overflow_reward` | -0.1 | 0 (forced for per-turn length) | -0.1 or 0, but record the overflow rate | |
| KL coefficient | 0.0 (`train.py:637`); `kl_discount_factor` 0.0; `compute_post_kl` False | none | **0.0** | D6 |
| Seed | **none**: `Config` has no seed (no `seed` in `train.py`), sampler `seed` exists in the SDK but the completers never set it, dataset order is the sorted task list, un-shuffled (`harbor_env.py:75,191-194`; `shuffle_seed` exists only in `dataset_utils.py:29-38` and is not wired into `train.py`) | n/a | record git SHA, task list order and model/renderer names; if you want shuffling, permute the task list yourself with a fixed `random.Random(seed)` | runs are not reproducible by seed; budget for noise |
| Eval interval | 20 (`Config`, `train.py:618`); **5** in `harbor_rl` CLIConfig | 20 | **0** (offline eval) | in-loop eval rolls out every task in the eval dataset each time |
| Save interval | 20 (`Config`); 5 (`harbor_rl`); periodic TTL 7 days (`ttl_seconds`), final kept, `rolling_save_every` 0 | `ckpt_interval=5`, keep 5 | **5** | checkpoint storage is $0.10/GB-month |
| Epochs / steps | `num_epochs=1`, `max_steps=None` (`train.py:718-722`) | `EPOCHS=3` | set `max_steps` explicitly | |
| Zero-variance filter | off (`train.py:668`) | on, tol 1e-6 | on | 10.4 |
| Rollout error handling | `FailFast` for Qwen (`rollout_presets.py:169-184`) | fix errors before training | `RetryOnFailure(max_retries=3, per_rollout_timeout=1800)` | |
| Loss | `importance_sampling` sync (`train.py:649`), `stable_reinforce` async (`train.py:549`) | DPPO | `importance_sampling` | D5 |
| Renderer | `get_recommended_renderer_name(model)`, first of `_QWEN3_5` = `qwen3_5` (thinking) | n/a | decide per 10.5 | |

## 10.4 Zero-variance groups: dropped (DAPO dynamic sampling) or kept at advantage 0?

- **Cookbook default: kept, advantage exactly 0.** `remove_constant_reward_groups=False` (`cb/rl/train.py:668`). A constant group has `reward - mean = 0` for all members (`data_processing.py:36-37`), so every action token gets advantage 0; under the Tinker loss (sum of advantage-weighted terms) they add zero gradient. They are not "diluting" anything under token-sum, they just waste rollouts.
- **Optional drop, no resampling:** `remove_constant_reward_groups=True` drops them *after* sampling (`drop_constant_reward_group`, `train.py:906-931`, sync variant at `data_processing.py:~290-315`), counts the sampling cost as discarded (`count_discarded_rollout`), and the step simply trains on fewer groups. If every group is constant it keeps one group so nothing crashes ("All rewards are uniform. There will be no gradient"). Equality is exact (`all_same`), so float judge rewards are rarely "constant"; there is no tolerance parameter. **The cookbook has no DAPO-style dynamic sampling** (keep sampling until the batch is full of non-constant groups) in the sync loop. In async mode "each step trains `groups_per_batch` groups that survive filtering" (AsyncConfig docstring), which approximates it: filtered groups free their buffer slot and sampling continues.
- **Mercor/SkyRL:** `zero_variance_filter=true` with tolerance 1e-6 (script line 206-207). In the fully-async trainer `sample_full_batch=true` *requires* `zero_variance_filter=true` and is described as "the async-native equivalent of `dynamic_sampling='filter'`": zero-variance groups are dropped and the trainer keeps pulling groups until it has `mini_batch_size` non-constant groups (`sky/train/fully_async_trainer.py:374-385,852-900`). SkyRL's classic `dynamic_sampling` is not supported with fully-async (line 376-378). A group counts as zero-variance only over "live" trajectories (non-empty loss mask), with a tolerance for float judge rewards (`trainer_utils.py:637-667`).
- **Why it matters by aggregation:** under token-sum (cookbook) constant groups are harmless to the gradient; under `token_mean` (global pool) their tokens enter the denominator and shrink the effective step; under `prompt_mean` they contribute 0 to the mean of per-prompt losses but still count in `num_prompts`, so the step is scaled down by the fraction of constant groups. That is one reason SkyRL pairs `prompt_mean` with the filter.
- **Recommendation:** `remove_constant_reward_groups=True`, and use a judge/verifier whose scores are discrete enough that "same score" is meaningful (or patch `all_same` to a tolerance). Track the fraction of constant groups per step: if over about 70%, your task band is wrong (D19), not your optimizer.

## 10.5 Renderers and chat templates (Qwen3.x on Tinker)

**What a renderer is.** `cb/renderers/` converts between chat messages and token IDs for each model family, replacing `tokenizer.apply_chat_template` (README: `cb/renderers/README.md`). It does four jobs: build the generation prompt, render history, return the stop sequences, and parse sampled tokens back into a message (including tool calls). Select by name with `renderer_name` (`cb/renderers/__init__.py:138-145,270-300`), default from `get_recommended_renderer_names(model)` (`cb/model_info.py:335`; Qwen3.5/3.6 list `("qwen3_5", "qwen3_5_disable_thinking", "qwen3_5_preserve_thinking")` at line 24).

**Thinking on/off (Qwen3.5 and Qwen3.6, which share one renderer: `model_info.py:147-151`).**
- `qwen3_5` (thinking on): the generation prompt ends with `<|im_start|>assistant\n<think>\n` (`cb/renderers/qwen3_5.py:105-107`). The model continues *inside* an already open think block. Before parsing, the renderer prepends `<think>\n` back to the sampled tokens so the parser sees a complete block (lines 190-198). Earlier assistant turns have their reasoning stripped from history by default (`strip_thinking_from_history=True`); the HF template also writes empty `<think></think>` blocks on assistant turns after the last user message (lines 13-16, 73-77, 133-137).
- `qwen3_5_disable_thinking`: the prompt ends with `<think>\n\n</think>\n\n`, i.e. an empty closed block, so the model answers directly (`qwen3_5.py:378-391`). Cheapest in sampled tokens.
- `qwen3_5_preserve_thinking`: same as `qwen3_5` but earlier reasoning is kept in history (`Qwen3_5Renderer(..., strip_thinking_from_history=False)`, `__init__.py:280-283`). Heavier prompts, closer to prefix-merging.
- Qwen3.8 has its own family (`qwen3_8_*` with reasoning-effort levels and `disable_thinking`; `model_info.py:25`, `__init__.py:287-298`). Qwen3-8B has `qwen3`, `qwen3_disable_thinking`, `qwen3_instruct` (`qwen3.py`).

**Stop sequences.** `Renderer.get_stop_sequences()` is abstract (`cb/renderers/base.py:1414`); the Qwen family returns the single token ID of `<|im_end|>` (`cb/renderers/qwen3.py:316-324`; Qwen3.5 inherits it via `Qwen3VLRenderer` -> `Qwen3Renderer`, `qwen3.py:611`, `qwen3_5.py:66`). `EnvFromMessageEnv` passes it as the sampler stop condition (`message_env.py:~160-170`, `_base_stop_condition`). Note the SDK semantics: `stop=None` keeps implicit EOS, `[]` disables all stopping (`tk/docs/api/types.md:186-190`), so never pass an empty list.

**Tool-call parsing.** `parse_response(tokens)` decodes, strips the stop token and parses `<think>` and tool-call blocks in order (`qwen3.py:331-380`). Qwen3 uses JSON inside `<tool_call>`; **Qwen3.5/3.6 use XML**: `<tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n</function>\n</tool_call>`, regexes at `qwen3_5.py:35-43`, argument formatting at 275-297 (Qwen3.6's template serialises booleans/nulls as JSON but this renderer uses Python-style `True`/`None`, a documented divergence, lines 275-287). Consecutive tool responses are grouped into one `user` block (line ~78). The result is a `Message` with `tool_calls` plus `UnparsedToolCall` entries for malformed ones, and a `ParseTermination` (`is_clean`, structural vs content failure). Structural failure (no stop token): the episode ends immediately. Content failure (unparsable call inside clean framing): with `ParseErrorPolicy(max_consecutive=2)` the env injects a corrective user message and continues; with the default it ends the episode with `failed_parse_reward=-0.1` (`rollout_limits.py:85-160`, `message_env.py:204-222`). Mercor's equivalent: "when tool-call parsing fails, prompt the model to retry instead of failing the trajectory" (blog 1.2), which is `max_consecutive>0`.

**How token-level consistency (TITO) is guaranteed, and where it is not.**
1. The sampler receives `ModelInput` token IDs built by the renderer, and returns token IDs and logprobs. The `Transition` stores exactly `ob` (the prompt tokens actually sent) and `ac` (the tokens actually sampled), and `trajectory_to_data` trains on those, never on re-tokenized text (`data_processing.py:210-232`).
2. Merging a turn into the previous example only happens when the re-rendered prompt is a literal token prefix match (`_is_prefix`, line 71-75, used in the loop at line ~218); otherwise a new example starts with the full prompt. Therefore every example is internally consistent: the logprobs belong to exactly the tokens in the example. The failure mode is *cost* (splintering), not mis-attribution.
3. Renderers advertise `has_extension_property` and the test suite verifies it for the renderers that claim it (`cb/renderers/renderers_test.py:1554-1600,1623-1660`). Qwen3.5/3.6/3.8 honestly report False, with the reason documented (lone `\n` vs merged `\n\n` token, `qwen3_5.py:83-93`); Nemotron with preserved thinking reports True (`nemotron3.py:157-159`).
4. For `stable_reinforce`, each datum also carries *provenance spans* naming which sampled sequence (`sequence_id`) every token came from, so the server can tie tokens to recorded sampler state (`data_processing.py:204-211`, `train.py:281-299`).
5. What the renderer does **not** protect against: the model's raw sampled text differing from the re-rendered history (e.g. whitespace normalisation in `_trim_content`, `qwen3_5.py:96-98`) changes the *prompt* for the next turn relative to what the model actually produced. The trainer sees the re-rendered prompt (which is what the sampler also saw on that turn), so training is consistent with what the policy conditioned on, even though it differs from the model's own earlier output. Mercor's TITO insists on the stronger guarantee (later prompts are built from the exact earlier token IDs), which the cookbook only provides when the extension property holds.

## 10.6 Additional decision blocks (D26 to D32)

**D26. Prefix cache and context cap as a cost lever**
- *Options:* cap context at 16k, 32k, 60k; keep history vs summarise/compact; use an extension-property model.
- *Mercor:* 160k context, no compaction ("both without compaction", blog Step 4), because they own the GPUs: KV capacity, not dollars, is their ceiling.
- *Tinker default:* `max_trajectory_tokens` 32K (`harbor_rl`), 65,536 (`agentic()`); cached prefill about 0.2x.
- *Practitioners:* on a per-token service the cost driver is quadratic re-prefill (even discounted) plus, for splintered examples, quadratic training tokens (10.1).
- *Recommendation:* 16k to 32k cap; check merge behaviour first; log `prompt_cache_hit_tokens`.
- *Interview line:* "On a pay-per-token API, context length is a quadratic cost knob, so I capped it and measured the cache hit rate instead of assuming it."

**D27. Credit assignment granularity (one scalar per trajectory vs per turn)**
- *Options:* one trajectory advantage on all tokens (GRPO outcome reward); per-turn rewards with discounting/GAE; process rewards.
- *Mercor:* outcome reward from the rubric judge, GRPO advantage broadcast to all response tokens (`advantage_estimator=grpo`; `lambd`, `gamma` exist for GAE but are unused with GRPO, `sky/train/config/config.py:1275-1281`).
- *Tinker default:* broadcast (`data_processing.py:247,253-255`); per-step rewards from `Env.step` are summed into the trajectory total (`types.py:429-441`), so no per-turn credit.
- *Practitioners:* with sparse rubric rewards, per-turn credit needs a learned critic; group-relative outcome advantage is the cheap robust baseline.
- *Recommendation:* broadcast.
- *Interview line:* "Every token in a successful rollout gets the same credit; the group baseline is what keeps that unbiased."

**D28. Truncation and overflow as reward (what to do with a rollout that ran out of budget)**
- *Options:* penalty (-0.1), zero, clamp to <=0 after grading, mask from the loss (OLF), nudge so it rarely happens.
- *Mercor:* per-turn truncation forced to 0 and trained; context overflow trained (OLF off, because OLF cost 1.5 points); nudge at 20% (+3.0).
- *Tinker default:* -0.1 and episode ends (`message_env.py:179-195,225-241`).
- *Recommendation:* keep -0.1, add the 80% nudge, log overflow rate, do not mask.
- *Interview line:* "Training on overflowed rollouts with a penalty teaches the model to finish; masking them hides the problem."

**D29. Grader robustness (grader failure vs model failure)**
- *Options:* score 0 on error; raise and retry; exclude the group; run the grader twice.
- *Mercor:* strict: any error masks the whole group.
- *Tinker default:* error scored as 0 with `grading_error=1` (`harbor_tools.py:86-88`).
- *Recommendation:* make the reward function raise on infra errors (so `RetryOnFailure` retries), and keep `grading_error` as a hard-alarm metric.
- *Interview line:* "A flaky grader must never look like a bad model, so I made grading errors loud instead of zero."

**D30. Sampling-parameter truncation (top_p, top_k, min_p) in training**
- *Options:* none; nucleus; top-k.
- *Mercor:* none (top_p 1.0, top_k -1, min_p 0).
- *Tinker default:* not exposed by the cookbook completers.
- *Recommendation:* none, ever, during training.
- *Interview line:* "Truncated sampling makes the data come from a different distribution than the one I'm updating, which breaks the importance ratio."

**D31. Reproducibility (seeds, ordering)**
- *Options:* fixed task order and shuffle seed; sampler seed; multiple runs.
- *Mercor:* runs evaluated over 3 passes; ablation noise +/-1 to 3 points.
- *Tinker default:* no run seed; tasks in sorted order; sampler nondeterministic (also across inflight updates).
- *Recommendation:* fix the task list and order yourself, log everything, and report at least two seeds of the final comparison or admit single-run limits.
- *Interview line:* "At this scale one run is an anecdote; I report spread or say it's single-seed."

**D32. Eval protocol (temperature, attempts, frozen split)**
- *Options:* greedy vs T=1; k attempts; pass@1 vs pass@k; paired bootstrap.
- *Mercor:* same temperature as training, 3 passes over a held-out 480; reports Pass@1 and Pass@16 and entropy curves (blog Step 5).
- *Tinker default:* in-loop eval at T=1.0 over the training tasks; offline eval defaults to T=0.0.
- *Recommendation:* frozen held-out; k=4 at T=1.0 for the headline plus T=0.0 as a sanity row; bootstrap over tasks.
- *Interview line:* "Greedy hides variance and T=1 shows it; I report the T=1 mean over several attempts with a task-level interval."
