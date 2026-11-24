# 04. The training stack: how our pieces link together, and why

> **2026-11-24:** the model is now **Nemotron-3.5-Lightning only** (DECISIONS #26). Qwen3.6 appears below only as an example (it is Mercor's small model).

What this is: the stack we will actually run (the tinker-cookbook RL loop on the Mac, with Tinker as the remote trainer and sampler), explained from first principles, with the cookbook read file by file and the cost model unpacked.

Sources (under `~/Desktop/Rl/apex-agents-rl/`): `reports/D_training.md` (Tinker, cookbook, SkyRL, Modal, costs), `reports/C_harbor.md` (Harbor), `reports/_spine.md` (the default path), `reports/A_recipe.md` (Mercor's recipe), and the code in `external/` (pins in `external/PINS.txt`). Paths written `cb/` mean `external/tinker-cookbook/tinker_cookbook/`; `tk/` means `external/tinker/`. I re-read the lines marked below in the pinned tree; anything I did not re-read keeps the report's **UNVERIFIED** marker. Nothing paid was called.

---

## 1. The picture first

```
 YOUR MAC (cookbook, plain Python + asyncio)                 REMOTE
 -------------------------------------------                 ------------------------------------------
 RL loop  cb/rl/train.py                                     TINKER SERVICE (Thinking Machines)
   |                                                           - holds the LoRA adapter + base model
   | 1. get a batch of tasks (EnvGroupBuilders)                - runs sampling (inference)
   v                                                           - runs forward_backward + optim_step
 rollouts (many in parallel):                                  - bills per token
   Env.step() <---- tokens + logprobs ----  SamplingClient  <--sample(token IDs)-->  sampler
      |  tool call
      v
   MODAL SANDBOX (the task's world; one per rollout)
      |  files, tools, tests/test.sh -> LLM judge -> reward
      v
 reward  ->  advantage  ->  Datum (tokens, logprobs, advantages)
   | 2. forward_backward(data)   TrainingClient  --tokens-->  trainer computes grads (summed)
   | 3. optim_step(Adam lr)                                    applies the update
   | 4. save_weights_and_get_sampling_client() <--new sampler-- weights published for sampling
   v
 next batch uses the NEW sampler (synchronous: nothing in flight)
```

The design bet: **we write only the environment and the loop logic; someone else owns GPUs, parallelism, weight sync and the inference engine.** Mercor owned all of that (112 H100s) and spent a whole step (blog Step 2) tuning it. We rent it by the token and give up control of the things in the "Not possible on hosted Tinker" list: full fine-tuning, Megatron parallelism tuning, router replay, KV-cache offload (D section 0, point 8).

---

## 2. Why not SkyRL

SkyRL is the framework Mercor used. The question was whether we could keep SkyRL's trainer and use hosted Tinker as the compute behind it. Two facts say no.

**Fact 1: the GPU count.** Mercor's recipe unchanged needs **112 H100s** for the 35B run (14 nodes x 8 = 10 inference engines at tensor-parallel 8, plus 4 training nodes) and **160 H200s** for the 397B run, plus a Ray cluster, fast networking, 550 concurrent Modal sandboxes, ECR for the world images and a judge API that survives 800+ concurrent rollouts (D section 4.4; scripts `apex/scripts/run_qwen36_35b_fully_async.sh:94-104`). At roughly $2.5 per H100-hour that is about $280 per hour (D section 0, point 7). The only reachable piece is a 1-GPU plumbing smoke script, and only as a check that wiring works.

**Fact 2: SkyRL cannot use hosted Tinker as its compute (issue #1949).** "Tinker-first" in the blog means SkyRL *speaks the Tinker API*: `sky/tinker/api.py` implements a Tinker-compatible **server** that you run on **your** GPUs, so a script written against `tinker.ServiceClient` can point at it (D section 4.2). The reverse, SkyRL's trainer calling Thinking Machines' hosted endpoint, is `skyrl-project/SkyRL#1949` "Support tinker as a backend for SkyRL's frontend training code": opened 2026-07-27 by a SkyRL maintainer, **state open, 1 comment, no assignee, no linked work** (checked via the GitHub API on 2026-11-22). In the pinned tree the only file importing `tinker` outside `sky/tinker/` is a memory benchmark (D section 4.3). The sibling issue #1959, a TITO proxy, is an open RFC.

So: **tinker-cookbook is the way to use hosted Tinker.** It is also Apache-2.0, as are Harbor, Archipelago and SkyRL (A section 7); Mercor's recipe repo has no licence, so we read it and write our own.

What we lose by not using SkyRL: fully-async in-flight weight sync via NCCL (the cookbook has an equivalent, section 12), DPPO and `prompt_mean` as built-ins, Mercor's agent code. What we gain: no cluster, a loop small enough to read in an afternoon, and a pay-per-use bill.

---

## 3. What Tinker is

**Tinker is a remote API for LoRA training and sampling.** You write the training logic (what to sample, how to score, what loss) in your own Python process; the service runs the heavy numerics on its GPUs. You never see a GPU, a process group or a checkpoint shard.

### 3.1 LoRA, and why it is enough for RL

**LoRA (low-rank adaptation):** rather than update every entry of a weight matrix `W` (size n x n), freeze `W` and learn two thin matrices `B` (n x r) and `A` (r x n), using `W + B A`. `r` is the **rank**. Illustrative shape, not a specific model: with n = 4,096 and r = 32, the full matrix has about 16.8 million entries and the adapter has `2 x 4,096 x 32` = about 262 thousand, roughly 1.6%.

Why RL tolerates this: each rollout produces **one scalar** (reward) that says "better or worse than the group". SFT gives a label for every token. The information content per episode is tiny, so a small adapter can hold what is learned. Tinker's LoRA primer states "LoRA performs equivalently to FullFT for reinforcement learning even with small ranks" (D section 2.2); the docs report rank 1 matching full fine-tuning for RL in their experiments (D section 0, point 3). Default rank is **32** (`create_lora_training_client(rank=32, train_mlp=True, train_attn=True, train_unembed=True)`, `tk/docs/api/serviceclient.md:86-104`).

**LR and the ~10x rule.** The primer says LoRA needs about 10x the full-fine-tune learning rate, and the optimal LR does not depend on rank. Mercor's full fine-tune used 1e-6, so LoRA wants about **1e-5** (the cookbook's `harbor_rl` default is also 1e-5). The spine says 1e-5 first, 3e-5 if the reward curve is flat after about 10 steps (D decision D9). `cb/hyperparam_utils.py:105-136` `get_lr()` gives an SFT-scale starting point and says LRs are "calibrated for LoRA only".

### 3.2 The three clients

| Client | Made by | What it does | Key calls (file:line) |
|---|---|---|---|
| **ServiceClient** | `tinker.ServiceClient()` | Entry point: opens sessions, creates the other two clients | `create_lora_training_client` (`tk/src/tinker/lib/public_interfaces/service_client.py:299`), `create_sampling_client` (`:623`) |
| **TrainingClient** | from the service client | Holds the adapter being trained; runs gradient computation and the optimizer | `forward_backward` (`training_client.py:352`), `forward_backward_custom` (`:490`), `optim_step` (`:769`), `save_weights_and_get_sampling_client_async` (`:1458`) |
| **SamplingClient** | from the service or training client | Generates text from a *specific set of weights* (base or a saved adapter) | `sample` (`sampling_client.py:489`), `sample_async` (`:641`) |

**The two-call training step.** `forward_backward(data, loss_fn)` sends a list of `Datum` objects (token sequences plus loss inputs); the server runs the forward pass, computes the loss and **accumulates gradients**. `optim_step(AdamParams(...))` then applies one Adam update using the accumulated gradients. Splitting them lets a client send several `forward_backward` calls and then step once. Both return futures: you enqueue, then `await`. The cookbook enqueues the next batch before consuming the previous result "to stay on same clock cycle" (`cb/rl/train.py:392-431`), because Tinker applies work in clock cycles.

**Sampling is token-in, token-out.** `SamplingClient.sample(prompt=ModelInput.from_ints(tokens), num_samples=n, sampling_params=...)` takes exact integer IDs and returns, for each sample, a `SampledSequence` with `tokens`, `logprobs`, `stop_reason`, and `sequence_id` (`tk/src/tinker/types/sampled_sequence.py:16-41`). There is no text round trip, so Mercor's failure mode 1 (trainer sees different tokens than the sampler produced) cannot happen. The **logprobs the sampler returns are the `q`** used later in the loss.

**Weights flow:** after `optim_step`, `save_weights_and_get_sampling_client` publishes the new adapter and hands back a sampler bound to it. Sampling kinds include `inflight` (running rollouts pick up new weights without restarting; each token's logprob is still under the distribution it was sampled from, D section 2.4).

### 3.3 The price columns and what each bills

Rate card as of 2026-10-19, USD per million tokens (D section 2.1; `core/lab.py:40-47` matches for six models). The three that matter for us:

| Model | Prefill | Cached prefill | Sample | Train | Train context |
|---|---|---|---|---|---|
| Qwen3.5-9B | 0.30 | 0.06 | 0.807 | 1.463 | 64K only |
| Qwen3.6-35B-A3B (Mercor's small model) | 0.45 | 0.09 | 1.335 | 1.177 (2.14 at the 256K variant) | 64K (256K variant) |
| Nemotron-3.5-Lightning-30B-A3B | 0.184 | 0.0368 | 0.495 | 0.44 (0.80 at 256K) | 64K (256K); 50% limited-time discount, so prices can rise |

What each column charges for:

- **Prefill**: tokens of the **prompt** you send to the sampler. Every turn of an agent rollout re-sends the whole conversation so far, so the same early tokens are prefilled again each turn.
- **Cached prefill**: the subset of prompt tokens that **hit the prefix cache**, billed at about 0.2x. The SDK reports the count per call as `SampleResponse.prompt_cache_hit_tokens` (`tk/src/tinker/types/sample_response.py:45`), and the cookbook cost tracker bills with it (`cb/rl/train.py:816-836`). The *hit rate* in a multi-turn rollout is **not documented** (**UNVERIFIED**); the cost model uses 0%, 90% or 100%. Inflight sampling clients get a fresh cache namespace on every weight save, so async runs may see lower hit rates.
- **Sample**: tokens the model **generates**. Sampled-token billing includes reasoning tokens.
- **Train**: every token in **every training example**, **prompt tokens included**, not only the sampled ones. Forward-only passes made by training clients (for example scoring a KL reference) bill at the train price too. This is why splintering (section 8) is expensive.
- Checkpoint storage is $0.10 per GB-month; cookbook periodic checkpoints expire after 7 days by default.

**Context length is per model id.** Models with a `:peft:` suffix support extended context, which costs more **for training only**. Qwen3.6-35B-A3B: 64K default, `Qwen/Qwen3.6-35B-A3B:peft:262144` for 256K at $2.14 train. Mercor trained at 160k, which would need the 256K id.

---

## 4. The cookbook RL loop, file by file

Everything is in `cb/rl/`. Read in this order.

### 4.1 The abstractions (`cb/rl/types.py`, `cb/rl/message_env.py`)

| Name | Where | What it is |
|---|---|---|
| `StepResult` | `types.py:122` | What `Env.step` returns: `reward`, `episode_done`, `next_observation`, `next_stop_condition`, `metrics`, `logs` |
| `Transition` | `types.py:153` | One (observation, action, reward) tuple: `ob` (what the model saw), `ac` (`TokensWithLogprobs`: the sampled tokens and their logprobs), `reward`, `episode_done`, `metrics` |
| `Env` | `types.py:195` | **Single-use** environment for one rollout. `initial_observation()` returns the first prompt (as token IDs) and a stop condition; `step(action_tokens)` returns a `StepResult` |
| `Trajectory` | `types.py:261` | A frozen list of `Transition`s plus the final observation and a `stop_reason` |
| `EnvGroupBuilder` | `types.py:305` | Makes the `group_size` envs for one task via `make_envs()`; `compute_group_rewards()` (`:340`) can add a reward depending on the whole group; `cleanup()`; `logging_tags()` |
| `TrajectoryGroup` | `types.py:400` | The group's `trajectories_G`, `final_rewards_G`, `metrics_G`, `rollout_errors`. `get_total_rewards()` = sum of per-step rewards + group reward |
| `MessageEnv` | `message_env.py:39` | Message-level environment you actually write for chat/tool agents: `initial_observation()` returns messages; `step(message)` takes the parsed assistant message and returns the next messages |
| `EnvFromMessageEnv` | `message_env.py:84` | Adapter: wraps a `MessageEnv` into the token-level `Env`, handling render, parse, context overflow, length stops |

**How a `MessageEnv` becomes tokens each turn** (`message_env.py:200-231`): the sampled tokens are turned into a message by `renderer.parse_response(action)`; your `message_env.step(message)` runs the tool and returns `next_messages`; then `_render_in_thread(next_messages)` renders the **entire message history** back to tokens, and that becomes the next prompt. The model's own earlier tokens are re-derived from the parsed message rather than reused (D section 2.4). Hold on to that; it is the cause of splintering. Context overflow is checked here: if the next prompt plus budget exceeds the limit, the episode ends with `context_overflow_reward` (default **-0.1**), not 0 as in Mercor's recipe.

**Where the harness goes.** Our MCP/tool agent (the spine's own harness modelled on Archipelago's `loop_agent`) is a `MessageEnv`: it holds the sandbox, executes tool calls, truncates results, injects the wrap-up nudge and returns the reward. `tool_use.build_agent_tool_env` (`cb/tool_use/agent_tool_message_env.py:361-505`) is the convenience builder `harbor_rl` uses.

### 4.2 How one step runs (synchronous)

Orchestrated by `do_sync_training` (`cb/rl/train.py:2499-2695`), "fully synchronous on-policy training": all groups of the batch are sampled, then training runs on the full batch, then evals.

```mermaid
sequenceDiagram
  participant L as do_sync_training
  participant D as dataset.get_batch
  participant R as rollouts (async)
  participant P as prepare_minibatch
  participant T as _train_step_and_publish
  participant S as Tinker
  L->>D: batch i -> list of EnvGroupBuilders
  L->>R: gather all groups (group_size rollouts each) using the current SamplingClient
  R-->>L: TrajectoryGroups (rewards via Env.step / compute_group_rewards)
  L->>P: compute_advantages -> assemble_training_data -> Datums
  P-->>L: data_D, metrics
  L->>T: forward_backward(data) then optim_step(Adam)
  T->>S: forward_backward / optim_step / save_weights_and_get_sampling_client
  S-->>L: new SamplingClient (next step samples from it)
```

Concretely:

1. `dataset.get_batch(i)` returns `groups_per_batch` `EnvGroupBuilder`s (tasks).
2. For each builder, the rollout code makes `group_size` envs and runs them concurrently with the current `SamplingClient`; zero-variance groups can be dropped here if `remove_constant_reward_groups=True`.
3. `prepare_minibatch` (`cb/rl/train.py:2006-2074`) builds the training data. The line that matters: `advantages_P = compute_advantages(trajectory_groups_P)` at **`train.py:2056`**, then `assemble_training_data(...)`. This is the one hook for any change to aggregation.
4. `_train_step_and_publish` (`train.py:365-431`) splits the data into `num_substeps` sub-batches (default 1), and for each calls `training_client.forward_backward(...)` then `training_client.optim_step(adam_params)`, with `adam_params = tinker.AdamParams(learning_rate, beta1=0.9, beta2=0.95, eps=1e-8)` hard-coded at **`train.py:388`**. Tinker's defaults then apply: `weight_decay=0.0`, `grad_clip_norm=0.0` (no clipping) (`tk/src/tinker/types/optimizer.py:29-46`). Mercor used (0.9, 0.98), wd 0.01, clip 1.0; the cookbook does not let you change these without editing the loop.
5. After the final `optim_step` is *submitted*, the weights are saved for sampling and a new `SamplingClient` is obtained, before awaiting results.

`Config` is at `train.py:587-790`. Fields that matter: `loss_fn="importance_sampling"` (`:649`), `num_substeps=1` (`:654`), `lora_rank=32` (`:656`), `temperature=1.0` (`:664`), `remove_constant_reward_groups=False` (`:668`), `kl_penalty_coef=0.0` (`:637`), `eval_every=20` (`:618`).

### 4.3 `compute_advantages`: reward minus group mean, no std

`cb/rl/data_processing.py:24-40`, the whole function:

```python
rewards_G = torch.tensor(traj_group.get_total_rewards())
advantages_G = rewards_G - rewards_G.mean()      # centre within the group; that is all
```

Symbols: `G` = group size; `rewards_G` = one total reward per rollout; **advantage** = "how much better than this prompt's average was this rollout". Positive means push its tokens up, negative means push down. A group of size 1 gives advantage exactly 0, which is why `group_size=1` trains nothing.

**Worked group of 4.** Rewards (fraction of rubric criteria met): `[0.2, 0.6, 0.6, 1.0]`.

```
mean       = (0.2 + 0.6 + 0.6 + 1.0) / 4 = 0.6
advantages = [0.2-0.6, 0.6-0.6, 0.6-0.6, 1.0-0.6] = [-0.4, 0.0, 0.0, +0.4]
```

Two rollouts get zero push (they were exactly average); the best gets +0.4 on every token it sampled; the worst gets -0.4. With 0/1 rewards `[1, 0, 0, 0]`: mean 0.25, advantages `[+0.75, -0.25, -0.25, -0.25]`; the rare success is pushed up three times harder than each failure is pushed down. Advantages always sum to zero within a group.

**Why no division by the group's standard deviation** (original GRPO divides). Std division rescales every group to unit spread, including groups whose rewards barely differ. Take `[0.96, 1.0, 1.0, 1.0]` (a nearly solved task): mean 0.99, advantages `[-0.03, +0.01, +0.01, +0.01]`; population std is `sqrt((0.0009 + 3 x 0.0001) / 4)` = 0.0173; dividing gives `[-1.73, +0.58, +0.58, +0.58]`, as loud as the `[0.2, 0.6, 0.6, 1.0]` group's `[-1.41, 0, 0, +1.41]`. A near-solved task and a genuinely informative one would pull equally hard. Dr. GRPO identifies this "question-level difficulty bias"; Mercor and the cookbook both centre only (D decision D3).

### 4.4 Broadcasting the advantage to tokens, with zeros on prompt and tool tokens

`trajectory_to_data` (`cb/rl/data_processing.py:117-232`, with the body running to line 262) turns one trajectory and one scalar advantage into `Datum`s. For every transition it extends parallel lists:

```python
full_sequence.extend(delta_ob_flat); full_sequence.extend(ac.tokens)
sampled_logprobs.extend([0.0] * delta_ob_len + ac.logprobs)
advantages.extend([0]   * delta_ob_len + [action_advantage] * len(ac.tokens))
mask.extend(      [0.0] * delta_ob_len + [action_mask]      * len(ac.tokens))
```

So: **observation tokens** (prompt, tool results, the nudge, chat framing; `delta_ob`) get **logprob 0.0, advantage 0, mask 0**; **sampled tokens** get the engine's logprobs, the trajectory's one scalar advantage, and mask 1. The same scalar goes to every sampled token of every turn.

A 3-turn rollout with advantage `A = +0.4`, token counts in brackets:

```
position:    | prompt (1000) | turn1 sample (100) | tool result (200) | turn2 sample (100) | tool (200) | turn3 sample (100) |
advantage:   |      0        |        +0.4        |         0         |       +0.4         |     0      |       +0.4         |
mask:        |      0        |         1          |         0         |        1           |     0      |        1           |
```

Two details:

- Tokens are shifted by one: inputs drop the last token, targets drop the first, and logprobs/advantages/mask drop their first entry (`data_processing.py:175-179`), because position t predicts token t+1.
- **The `mask` is removed before the data is sent to Tinker.** `_remove_mask` (`train.py:274-278`) strips the `"mask"` key from `loss_fn_inputs`. So server-side, tool and prompt tokens contribute zero gradient because their **advantage is 0** (every loss is a multiple of `A`, section 5), not because the server sees a mask. The mask is used client-side, for example for the KL penalty (`advantage += coef x mask x ...`, `cb/rl/metrics.py:172-231` per D section 3.3). I did not find where else it is used (**UNVERIFIED**).
- Parse-error turns flagged for masking get mask 0 **and** advantage 0 while surrounding turns train normally (`data_processing.py:242-249`).

### 4.5 The server-side token-sum loss, and why it behaves like token_mean

Tinker's losses doc: "For all objectives we sum the token-level losses over the sequence length"; the output metric is `loss:sum`. So the objective the server differentiates is

```
L = sum over all sampled tokens in the batch of  l_i       (no division by anything)
```

where `l_i` is the per-token loss from section 5 (for `importance_sampling`, `-(r_i x A_i)`). Each sampled token therefore has weight equal to its advantage, whichever rollout or prompt it belongs to: a 128k-token rollout contributes 64x the total gradient of a 2k one.

`token_mean` is `L / N` with `N` = total tokens in the batch. Dividing by a constant only rescales the gradient, and **Adam** (the optimizer) normalizes gradient scale (it divides by a running estimate of gradient magnitude), so a global constant mostly cancels. So the cookbook default behaves like a global-token-pool `token_mean` and like Dr. GRPO's "sum over a constant" (D section 3.3). Honest caveat, my inference: `N` changes from step to step, so a step with unusually many tokens produces a bigger raw gradient than `token_mean` would; Adam's running average only partly absorbs that. It is not `sequence_mean`, and not `prompt_mean`.

### 4.6 The 15-line `prompt_mean` patch idea

Tinker's docs say: "If you would like to explore different aggregation schemes, you can include that in the advantage tensor computation." So aggregation is changed by **rescaling advantages before packing**. After `compute_advantages` at `train.py:2056`:

```python
# per group g: n_g = total sampled (action) tokens over all rollouts in the group
n_g = sum(len(t.ac.tokens) for traj in group.trajectories_G for t in traj.transitions)
K   = mean(n_g over groups in the batch)      # keeps overall gradient scale near today's
advantages_g = advantages_g * (K / n_g)
```

Effect: the per-token weight in group g becomes `A x K / n_g`; the group's total weight is proportional to `K`, the same for every group. Worked example with two groups, `n_1 = 130,000` and `n_2 = 4,000` sampled tokens, `K = 67,000`: scale 0.515 for group 1 and 16.75 for group 2; each group's total weight becomes `130,000 x 0.515 = 4,000 x 16.75 = 67,000`. Equal per task, which is what Mercor's `prompt_mean` does (it measured +3.85 mean reward for it).

Cautions: the short group's per-token advantages are scaled up 16.75x, which could spike the update (consider capping the scale; add `grad_clip_norm=1.0` if you see spikes, D decision D12, whether the server honours it is **UNVERIFIED**). `sequence_mean` is the same hook with `K / (tokens in that one rollout)`.

**The "truly minimal" option (CLAUDE.md rule 14):** do nothing. Run the default token-sum loss. Add the patch only if the lengths of tasks differ by more than about 5x and you can afford two runs to compare.

### 4.7 Other loop features, short

- **Zero-variance filter:** `remove_constant_reward_groups` (`data_processing.py` about 290-315; per-group `drop_constant_reward_group`, `train.py:906-931`). Default **off**. Exact equality only; if every group is uniform it keeps one so the step does not crash. Dropped groups still count as rollout cost.
- **KL penalty:** `kl_penalty_coef=0.0` default; implemented as an advantage modification after scoring with a reference sampler, which adds forward tokens billed at train rate. Spine: none.
- **Evaluators:** the `RLTestSetEvaluator` rolls out every group of the eval dataset every `eval_every` steps (`train.py:2872-2885`, `cb/rl/metric_util.py:164`). Cost = groups x rollouts, per eval.

---

## 5. The built-in losses

**Notation.** `p` = the trainer's logprob of the sampled token, `q` = the sampler's logprob (the `logprobs` you pass in the Datum), `A` = the token's advantage, and the **importance ratio** `r = exp(p - q) = P_trainer(token) / P_sampler(token)`. All losses are per token, then **summed** (section 4.5). Source: Tinker losses docs via D section 2.3.

**First principle: when does `r` differ from 1?** The sampler and trainer are the same weights only if (a) no optimizer step happened since sampling, and (b) the two engines compute numerically identical probabilities. In **synchronous, one-step-per-batch** training, (a) holds; (b) holds only approximately (different kernels; Mercor flags a mean logprob gap under 0.03 as healthy). So `r` is about 1, and every loss below has nearly the same gradient. The losses diverge only when data is **off-policy**: async sampling, `num_substeps > 1` (the second sub-batch is trained on after the first already moved the weights), or numeric mismatch. That is the single most important thing to say about this section.

Worked token for the formulas below: the sampler gave the token probability 0.20; the trainer now gives 0.30. Then `r = 0.30/0.20 = 1.5` (in logprobs: `p = -1.204`, `q = -1.609`, `p - q = 0.405`, `exp(0.405) = 1.5`).

| `loss_fn` | Per-token loss | What it asks, in words | Worked, `r = 1.5` |
|---|---|---|---|
| `importance_sampling` (cookbook default, sync; `train.py:649`) | `-(r x A)` | Plain policy gradient, with each token reweighted by how much more the trainer likes it than the sampler did. Gradient is `-A x r x grad(p)`: REINFORCE scaled by `r`. When `r = 1` it is exactly REINFORCE. `r` is unbounded, so unstable on stale data | `A = +0.4`: loss = `-(1.5 x 0.4) = -0.6`; at `r = 6` the weight is 6, no cap |
| `ppo` | `-min(r x A, clip(r, 1-e_lo, 1+e_hi) x A)` | Take the smaller of the unclipped and the clipped objective, so a token cannot be pushed far past the trust region. Thresholds 0.2; the docs say "currently fixed to 0.2" but also show `clip_low_threshold`/`clip_high_threshold` config (contradictory; **UNVERIFIED**) | `A = +0.4`: clipped = `1.2 x 0.4 = 0.48`, min(0.6, 0.48) = 0.48 and the clipped branch has **zero gradient**. For `A = -0.4`: min(-0.6, -0.48) = -0.6, the unclipped branch, so the gradient flows (pessimistic) |
| `cispo` | `-(stopgrad(clip(r, lo, hi)) x p x A)` | Clip the **weight** on each token's gradient, but never zero a token: the clipped ratio is a stop-gradient coefficient multiplying `p x A`. Defaults `lo = 0.0, hi = 4.0` (one-sided) | coefficient = 1.5 (inside the band); at `r = 6` the coefficient is 4, the token still contributes |
| `gspo` | PPO-style, but on **one ratio per sequence**: the geometric mean of the token ratios, `exp(mean(p - q))` | Judge drift per rollout instead of per token, so one noisy token cannot decide; designed for long sequences and MoE. Needs `sequence_ratio_mask` (details **UNVERIFIED**) | token ratios 1.5, 0.8, 1.1: logs `0.405, -0.223, 0.095`, mean `0.092`, sequence ratio `1.097` |
| `stable_reinforce` (alpha) | REINFORCE plus a sampler-vs-learner KL term (`kl_coeff`) | Stay close to the sampler's distribution while using REINFORCE. Needs `record_stability_info=True` on the sampler and "provenance" spans on every Datum; the cookbook's **async default** | n/a |
| `custom` (`forward_backward_custom`) | any torch function of the logprobs | Write your own loss on your machine. Implemented as one extra forward pass plus a surrogate backward, so about **2x train tokens billed** | the route to DPPO or an entropy bonus, at double train cost |
| also: `cross_entropy`, `dro` | `-p` weighted by `weights`; `-(p x A - 0.5 beta (p - q)^2)` | supervised learning; a quadratic penalty on drift | n/a |

**Related: Mercor's GLM-5 loss vs `cispo`.** The closest built-in is `cispo` with `{"clip_low_threshold": 0.5, "clip_high_threshold": 4.0}`. They differ: SkyRL's GLM-5 loss **zeros** tokens outside the band, Tinker's CISPO **clamps** them (D section 7).

**When it matters, summarised.** Sync, one optimizer step per fresh batch: `importance_sampling`, since `r` is about 1 and the losses coincide. Async or `num_substeps > 1`: `cispo` (defaults) or `ppo`. DPPO: only through `custom`, 2x train tokens; Mercor's own table shows DPPO tied the GLM-5 loss on score, so skip it (D decision D5; spine).

---

## 6. Sync vs async on a pay-per-token service

**What async means in the cookbook.** `AsyncConfig` (`train.py:457-585`): `sampling_steps_ahead` (alias `max_steps_off_policy`, "misleadingly named") "bounds how far sampling can run ahead, not staleness itself... Nothing is discarded for staleness." The buffer holds `groups_per_step x (steps_ahead + 1)` groups (about `train.py:760`; semaphore at 1445-1446). Default async loss is `stable_reinforce`. `inflight_weight_updates=True` by default (the Tinker analogue of Mercor's NCCL in-flight sync). SkyRL's staleness bound does not drop data either (it warns), so the two are closer than the names suggest.

**Why Mercor needed it:** it owned GPUs. With synchronous training, the whole cluster waits for the slowest rollout (agent timeout 3,600 s), and idle H100s are money burning. Fully async hides the stragglers at the price of staleness, which is what DPPO/GLM-5 losses exist to tolerate.

**Why we do not.** On Tinker you do not pay for idle GPUs; you pay per token. Waiting for the slowest sandbox costs **wall-clock**, not dollars (Modal sandboxes do bill per second while they wait, but a straggler is one sandbox). So async saves time, not money, and it costs correctness-risk (off-policy data needs a corrected loss) and possibly cache hit rate (a fresh cache namespace per weight save). The spine's rule: **synchronous until wall-clock becomes the bottleneck**; then try `sampling_steps_ahead=1` with `ppo` or the default `stable_reinforce` (D decision D13).

**Concurrency on our stack.** There is no concurrency knob; it is `groups_per_step x (sampling_steps_ahead + 1) x group_size` (`train.py:1436-1450`). Sync with 8 x 8 means 64 concurrent rollouts. The binding limits are Modal's container cap and judge rate limits, not KV cache (section 11).

---

## 7. Renderers, and the extension property

**A renderer** is the cookbook component that converts a list of chat messages into token IDs using a model's chat template, and parses sampled tokens back into a message (`renderer.parse_response`). Chat templates differ per model family: where `<think>` blocks go, how tool messages are framed, what is stripped from history.

**The extension property.** A renderer has it if, for every turn, the prompt for turn N+1 is a **token-for-token continuation** of (prompt N + the tokens the model sampled at turn N). Without it, the new prompt (re-rendered from messages) is not a token-prefix of "everything so far".

Why that matters: `trajectory_to_data` (section 4.4) checks `_is_prefix(full_sequence_so_far, new_ob_flat)` (`data_processing.py:50`, used at `:215`). If true, the turn is **appended to the same training example**. If false, the current example is emitted and a **new one** starts with the *whole prompt again*:

```python
elif _is_prefix(SequenceAccumulator.full_sequence, ob_flat):
    delta_ob_flat = ob_flat[len(SequenceAccumulator.full_sequence):]
else:
    data.append(make_datum_from_state())   # splinter: finish this example...
    SequenceAccumulator.clear()
    delta_ob_flat = ob_flat                # ...and start a new one with the full prompt
```

Every training example is still an exact (prompt, sample, logprobs) triple, so there is **no silent misalignment** (Mercor's failure mode 1). What changes is **cost**: Tinker bills train tokens on every token of every example, prompt included.

**Which renderers have it:**

- Qwen3.5/3.6: `Qwen3_5Renderer.has_extension_property` returns **False always** (`cb/renderers/qwen3_5.py:83-93`). The docstring explains: a turn with no reasoning is sampled after the prompt's open `<think>\n`, so its tokens continue with a lone `\n`; history then writes that turn either as a closed empty block (whose `\n\n` the tokenizer merges into one token) or with no block, so the sampled sequence is not a token-prefix of the next prompt. `qwen3_5_preserve_thinking` keeps earlier thinking, so consecutive *reasoning* turns can still match; only empty-thinking turns break it. How often that happens for our tasks is empirical (**UNVERIFIED**; the check is free, below).
- Nemotron-3.5-Lightning with `nemotron3_ultra_preserve_thinking`: `has_extension_property = not strip_thinking_from_history`, **True** (`cb/renderers/nemotron3.py:157-159`). The base class docstring spells out the payoff: "O(T) compute scaling instead of O(T^2) for T-turn trajectories" (`cb/renderers/base.py:1391-1405`).

### 7.1 A tiny 3-turn example: merged vs splintered

Setup: initial prompt 1,000 tokens; each turn the model samples 100 tokens; each tool result is 200 tokens; three turns, last turn ends with an answer.

**Merged (extension property holds): 1 training example.**

```
example 1: prompt 1,000 + sample 100 + tool 200 + sample 100 + tool 200 + sample 100 = 1,700 tokens
train tokens billed = 1,700
```

**Splintered (every turn's prompt is not a prefix of the last): 3 training examples.**

```
turn 1 example: prompt 1,000 + sample 100                = 1,100
turn 2 example: prompt 1,300 (1,000+100+200) + sample 100 = 1,400
turn 3 example: prompt 1,600 (1,300+100+200) + sample 100 = 1,700
train tokens billed = 1,100 + 1,400 + 1,700 = 4,200
```

4,200 vs 1,700 train tokens: **2.5x** already at 3 turns. The sum of prompts grows with `T x P0 + (a+e) x T(T-1)/2`, so train tokens grow **quadratically in turns**. At 14 to 40 turns the multiplier is the 4x to 9x in D section 0 point 4. The savings are not on sampling or prefill; only train tokens change.

### 7.2 The free check

Before spending anything: with only the tokenizer (`tinker_cookbook.tokenizer_utils.get_tokenizer`, a Hugging Face download), render a fake 6-turn tool conversation with `qwen3_5`, `qwen3_5_disable_thinking`, `qwen3_5_preserve_thinking` and `nemotron3_ultra_preserve_thinking`, run `trajectory_to_data`, and count the `Datum`s. The cookbook has a helper `_verify_extension_property` in `cb/renderers/renderers_test.py:1554`. This settles the merged-vs-splintered question, and the model choice with it (spine: Qwen3.6-35B-A3B for fidelity vs Nemotron-3.5-Lightning for cheaper train tokens that merge vs Qwen3.5-9B).

---

## 8. The `harbor_rl` recipe and its traps

`cb/recipes/harbor_rl/` (`train.py`, `harbor_env.py`, `harbor_tools.py`, `eval.py`). It reuses Harbor's **task directory format** only; it does **not** run the Harbor CLI or `Trial` (D section 3.4). Per rollout: boot a sandbox from the task's `environment/Dockerfile`, give the model one `bash` tool (output capped at 16,384 chars), run up to `max_turns`, upload `tests/`, run `bash /tests/test.sh`, read `/logs/verifier/reward.txt` or `reward.json`.

**The traps** (all re-verified in code, D section 0 point 9; lines I re-read are marked *):

| Trap | Evidence | Consequence |
|---|---|---|
| **Eval is not held out** | `harbor_env.py:244-247`*: `eval_dataset` is `_make_env_group_builders(group_size=1)` over the same task list | Eval reward measures the training tasks; also rolled out in full every `eval_every` steps (default 5 here), a hidden cost |
| **`FailFast` for Qwen** | `cb/rl/rollout_presets.py:169-184`*: only Inkling models get `MinViableGroup`; everything else `FailFast` | One sandbox error crashes the whole step. Set `rollout_error_tolerance=RetryOnFailure(...)` |
| **Grader error becomes reward 0** | `harbor_tools.py:86-88`*: `except Exception` returns `0.0` with `grading_error: 1.0` | A broken judge or sandbox is scored as a model failure: exactly the fabricated-variance problem. Change it to raise, or drop groups with `grading_error` |
| **Modal only** | `harbor_env.py:20, 36-47`: imports `ModalSandbox` at the top, default factory builds `modal.Image.from_dockerfile` | `modal` must be installed even to inject another backend; a custom backend implements a 5-method `SandboxInterface`; no local Docker shipped |
| **Ignores `task.toml`** | C section 7.1 (line 345): parsed but unused | No agent/verifier timeouts, no root/non-root users, no `[verifier.env]` keys, no network policy. **LLM-judge tasks do not grade here unchanged** |
| **Binary fixtures break** | `harbor_tools.py:101`*: `file_path.read_text()` on every file under `tests/` | A test dir with a binary file raises |
| **Grader timeout 60 s default** | CLIConfig `grader_timeout=60` | Archipelago's verifier needs minutes (task.toml `[verifier] timeout_sec = 3600`) |
| **One bash tool hard-coded** | `harbor_env.py:148-158` | MCP world tools need a new `EnvGroupBuilder` |
| **`group_size=1` gives zero advantage** | `data_processing.py:24-40` | The default eval dataset has no gradient anyway; fine for eval only |
| **Deterministic, un-shuffled batches** | `harbor_env.py:191-194`: tasks sorted by name, sliced in order | Shuffle yourself |

Defaults worth knowing (`train.py` CLIConfig, about lines 19-61): `model_name=moonshotai/Kimi-K2.6`, `lora_rank=32`, `max_tokens=8192`, `max_turns=10`, `max_trajectory_tokens=32*1024`, `context_overflow_reward=-0.1`, `group_size=4`, `groups_per_batch=8`, `learning_rate=1e-5`, `kl_penalty_coef=0.0`, `eval_every=5`, `save_every=5`.

**What it means for APEX-style tasks.** The spine's harness is our own `MessageEnv`; the verifier is the Archipelago grading runner behind an injectable `reward_fn` (`harbor_env.py:109,126,149`); the sandbox factory boots Modal from a registry image (Mercor's `EcrModalEnvironment` is the reference, not to be copied). Harbor's role stays: task format, validation (oracle = 1, nop = 0, attack scripts = 0), packaging, optional transfer eval (spine). The "simplest possible" first step is not APEX at all: Harbor-format tasks with programmatic `test.sh` verifiers, where `harbor_rl` works as shipped (D decision D17/option A).

---

## 9. Where the sandboxes run: Modal, Daytona, E2B

Prices and caps fetched 2026-11-22 (D section 5.1).

| Provider | Compute price | Free credits | Concurrency / session caps |
|---|---|---|---|
| **Modal** | CPU $0.00003942 per physical core-second (a core = 2 vCPU equivalent); memory $0.00000667 per GiB-second | Starter: $0 + usage, **$30/month free credits** | Starter: **100 containers** (+10 GPU). Team ($250/month, $100 credits): 5,000 containers. Unverified: whether "containers" and sandboxes share the cap |
| **Daytona** | vCPU $0.0504/hour ($0.000014/s), memory $0.0162/GiB-hour, storage $0.000108/GiB-hour (5 GiB free); per-second billing | $200 free compute | not captured in the reports (check before relying) |
| **E2B** | $0.000014/s for 1 vCPU, $0.000028/s for 2 vCPU | Hobby: **$100 one-time** | Hobby: **10 concurrent**, 1-hour sessions. Pro ($150/month): 100 concurrent, 24-hour sessions |

Notes:

- The Modal page says "Sandboxes are billed at non-preemptible rates of 3x list price"; I read the numbers as already including it, but that is **UNVERIFIED**. If not, multiply sandbox cost by 3.
- Daytona is about 1.4x cheaper than Modal per vCPU-second and about 1.5x cheaper per GiB-second.
- Harbor supports Modal, Daytona, E2B and others as environment types; `harbor_rl` supports Modal only without custom code (D section 5.1).
- **The binding constraint for us:** Modal Starter's 100-container cap. Mercor's 32 x 8 = 256 simultaneous sandboxes would queue; our 8 x 8 = 64 fits. Free tier coverage: Modal's $30/month covers about 400-500 rollouts of the 30-turn kind (D section 5.2).
- Mercor's per-trial sandbox: 2 CPU, 4,096 MB (`archipelago_tito.yaml`); ours is modelled at 1 core + 2 GiB for the agent and a separate 2 core + 8 GiB grading sandbox for 300 s.

---

## 10. The cost model

> **Update 2026-11-24:** the formula below is unchanged, but the locked shape (62k, 20 turns, 4 × 8 per step, GLM judge) and the stage totals now live in `KNOBS.md`, generated by `scripts/cost_model.py`. Use those numbers, not the scenario tables in this section.


**What it is.** An estimate (D section 6.1; script `scripts/d_cost_model.py`) of dollars per rollout, per step, per run. Treat all numbers as estimates built on stated assumptions.

### 10.1 The formula, unpacked

Symbols per rollout: `T` = turns; `P0` = initial prompt tokens; `a` = sampled tokens per turn; `e` = tool-result tokens per turn; so the final context is about `C = P0 + T(a + e)` (this counts one trailing tool result; the exact count with no final tool result is a little lower, as in the 1,700-token example above). `hit` = fraction of re-sent prefix billed at cached rate (assumed **0.90**, **UNVERIFIED**).

```
Sampled tokens        O  = T x a                                      -> billed at SAMPLE rate
Prompt tokens summed  S  = T x P0 + (a+e) x T(T-1)/2                  (every turn re-sends everything so far)
First-time prompt     N  = P0 + (T-1)(a+e)                            -> billed at full PREFILL
Re-sent prompt        S - N                                           -> hit x (S-N) at CACHED rate,
                                                                         (1-hit) x (S-N) at full PREFILL
Train tokens          merged:     C                                   -> TRAIN rate, one example
                      splintered: S + O                               -> TRAIN rate, prompt tokens included
Other                 judge ASSUMED $0.05 per rollout (5 rubric items x ~15k tokens, cheap judge, UNVERIFIED)
                      sandboxes: agent (120 s boot + 20 s/turn) + grading (300 s)
```

Why `S` is that sum: turn `k` re-sends the initial prompt plus `(k-1)` earlier (sample + tool) blocks, `P0 + (k-1)(a+e)`; summing `k = 1..T` gives `T x P0 + (a+e) x T(T-1)/2`.

### 10.2 One worked rollout

Scenario XS (D section 6.2): final context 12,000, `T = 14` turns, `P0 = 3,000`, `a = 500`. Then `e = (12,000 - 3,000 - 14 x 500) / 14` = 142.9, so `a + e` = 642.9. Model: **Qwen3.6-35B-A3B** (prefill $0.45, cached $0.09, sample $1.335, train $1.177 per million).

```
O  = 14 x 500                      = 7,000 sampled tokens
S  = 14 x 3,000 + 642.9 x 91       = 42,000 + 58,500 = 100,500 prompt tokens summed
N  = 3,000 + 13 x 642.9            = 11,357 first-time tokens
S-N                                = 89,143 re-sent tokens
                                      of which 90% cached = 80,229;  10% full = 8,914

Prefill  = 11,357 x 0.45e-6 + 8,914 x 0.45e-6 + 80,229 x 0.09e-6
         = 0.00511 + 0.00401 + 0.00722                           = $0.0163
Sample   = 7,000 x 1.335e-6                                     = $0.0093
Train, merged       = 12,000  x 1.177e-6                        = $0.0141
Train, splintered   = (S+O) 107,500 x 1.177e-6                  = $0.1265
Judge + sandboxes (D section 6.3)                               = $0.111

TOTAL merged      = 0.0163 + 0.0093 + 0.0141 + 0.111           = $0.151  (Tinker part $0.040)
TOTAL splintered  = 0.0163 + 0.0093 + 0.1265 + 0.111           = $0.263  (Tinker part $0.152)
```

This reproduces D's table (0.151 and 0.263). Check of the sandbox part: agent `(120 + 14 x 20) = 400 s x $0.0000528 = $0.021`; grading `300 s x $0.000132 = $0.040`; plus judge $0.05 gives $0.111.

Read it: at XS, the **judge and sandboxes ($0.111) cost three times the Tinker part ($0.040)**. Splintering makes Tinker 3.8x more expensive for this rollout and training the largest single line. Per step of 8 tasks x 8 samples = 64 rollouts: merged about **$9.65** ($2.55 Tinker), splintered about **$16.8** ($9.74 Tinker).

### 10.3 Budget tiers

From the spine (D section 6; judge and Modal included; the r09 lab caps of $30/run and $250 total see only Tinker tokens, so keep a second ledger):

| Tier | What | Estimate |
|---|---|---|
| **0** | Read, free prefix check, Harbor oracle/nop on local Docker (oracle needs a few judge calls) | **$0** (cents) |
| **1** | Baseline: chosen model on the 10 accounting tasks x 8 samples | **~$20-40** |
| **2** | Overfit run: 8-10 tasks x 8 x 15 steps | **~$60-180** |
| **3** | Real run on written tasks + held-out eval (base vs trained, 3 passes) | **~$150-450** |

Calibration from D section 6.4C: an 8 x 8 x 15-step overfit on Qwen3.5-9B at XS is $33 Tinker only, $139 with an LLM judge, $53 with a programmatic verifier. A baseline eval pass of 240 rollouts is $31-60 depending on model and length: "a single baseline pass costs about the same as your whole per-run cap." The same workload at Mercor's shape (32 x 8, 40k tokens, 30 turns) is about $68-76 per step and $1,400-1,500 per 20-step overfit.

**Sensitivities, largest first (D section 6.5):** splintering (4x-9x on training at M to L), episode length (linear to quadratic), judge and sandbox grading (about $0.09-0.11 per rollout, dominant at XS and S), cache hit rate (minor), context variant (256K train id is 1.8x), the Modal 3x question.

### 10.4 Not in the model

KL scoring (adds about one extra forward over all tokens), retries and failed rollouts, W&B, checkpoint storage, evals during training, and queue idle time (not billed).

---

## 11. Box: how to read a Tinker bill

```
+--------------------------------------------------------------------------------+
| HOW TO READ A TINKER BILL                                                      |
|                                                                                |
| Four token counters per run. Divide each by rollouts to compare.               |
|                                                                                |
|  prefill tokens   = new prompt tokens          x prefill $/M                   |
|  cached tokens    = re-sent prompt tokens that  x cached  $/M  (~0.2x prefill) |
|                     hit the prefix cache  (SampleResponse.prompt_cache_hit_tokens)
|  sample tokens    = tokens the model generated  x sample  $/M                  |
|  train tokens     = EVERY token in EVERY Datum  x train   $/M  (prompt included)
|                                                                                |
| Sanity ratios (per rollout):                                                   |
|  1. train tokens / final context C                                             |
|       ~1  -> turns are merging (extension property holds)                      |
|       >>1 -> splintering: ratio ~ (S+O)/C, 2.5x at 3 turns, ~9x at 14 turns    |
|           (12,000 -> 107,500 in the XS example)                                |
|  2. cached / (cached + re-sent prefill)  -> real cache hit rate; the model     |
|     assumes 90%, nobody has measured it for multi-turn Tinker (UNVERIFIED)     |
|  3. train tokens / sample tokens: merged ~1.7, splintered ~15 in the example   |
|                                                                                |
| Ledger caveats:                                                                |
|  - lab.py:Run.record charges FULL prefill (no cached discount), so it          |
|    overestimates prefill by up to ~5x on the re-sent prefix                    |
|  - it sees Tinker only: judge and Modal need their own ledger line             |
|  - custom loss (forward_backward_custom) bills ~2x train tokens                |
|  - a KL reference pass bills extra forward tokens at the train rate            |
|  - eval_every in harbor_rl re-runs the whole task list (group_size=1) each time|
+--------------------------------------------------------------------------------+
```

---

## 12. Mapping Mercor's algorithm choices onto this stack

Status: **OOTB** works out of the box; **PATCH** small change; **NO** not possible on hosted Tinker (D section 7).

| Mercor choice | Tinker / cookbook | Status |
|---|---|---|
| prompt_mean (+3.85) | server sums tokens; rescale advantages at `train.py:2056` | PATCH (~15 lines) |
| token_mean baseline, Dr. GRPO, GRPO without std, no KL | exactly the cookbook defaults | OOTB |
| GLM-5 loss | closest: `cispo` with `{0.5, 4.0}`; clamps instead of zeroing | OOTB approximately |
| DPPO | `forward_backward_custom` (2x train tokens) | PATCH/HARD, skip |
| Fully async, staleness | `AsyncConfig(sampling_steps_ahead=k)`, inflight sampling, `stable_reinforce` | OOTB (buffer bound, not a rejection threshold) |
| Zero-variance filter, tol 1e-6 | `remove_constant_reward_groups=True` (exact equality) | OOTB; tolerance is a PATCH |
| Context nudge at 20% left | not present; implement in your `MessageEnv.step` (nudge tokens get advantage 0 automatically) | PATCH (~20 lines) |
| OLF, ALP | no mask-from-loss flag; ALP goes in the reward | PATCH, skip |
| LR 1e-6, betas (0.9, 0.98), wd, clip | LoRA ~1e-5; Adam params hard-coded at `train.py:388` | PATCH (one line) for clipping |
| Train/inference mismatch check (< 0.03) | `kl_sample_train_*` metrics; `tests/compare_sampling_training_logprobs.py` | OOTB |
| Megatron parallelism, KV offload, router replay | Tinker owns hardware | NO |
| 160k train context | `:peft:262144` variants (1.8x train price) | OOTB |

---

## Say it in an interview

1. "Mercor's stack needs 112 H100s and SkyRL cannot use hosted Tinker as compute (issue #1949, still open), so I used the tinker-cookbook loop with a remote LoRA trainer and sampler."
2. "Tinker's train price bills every token in every training example, prompt included, so cost depends on whether multi-turn rollouts merge into one example or splinter into one per turn."
3. "Advantage is reward minus the group mean with no std division; for rewards 0.2, 0.6, 0.6, 1.0 that is minus 0.4, 0, 0, plus 0.4, copied to every sampled token, with zero on prompt and tool tokens."
4. "Tinker sums token losses server-side, so the default behaves like a global token mean under Adam; prompt_mean is about 15 lines rescaling advantages by K over the group's token count before packing."
5. "With one optimizer step per fresh batch the importance ratio is about 1 and importance_sampling, ppo and cispo coincide; clipping variants only matter off-policy, which is why async needed DPPO and my synchronous loop did not."
6. "A renderer has the extension property if the next prompt continues the last prompt plus sample token-for-token; without it, a 3-turn rollout goes from 1,700 to 4,200 training tokens and cost turns quadratic in turns."
7. "harbor_rl as shipped has eval on the training set, FailFast for Qwen, grader errors scored as 0, and ignores task.toml, so judge-based tasks need my own reward function and error handling."
8. "At 12k tokens and 14 turns, judge plus sandbox cost about three times the Tinker part, and splintering alone multiplied Tinker cost 3.8x; I check train tokens over final context before every real run."
