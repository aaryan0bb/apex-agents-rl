# One RL training step, end to end

> **Update 2026-11-24 (see `DECISIONS.md`):** locked batch is **4 tasks × 8 attempts = 32 per step** (this walkthrough uses 8 × 8 = 64 to show the arithmetic; halve the counts), context 62k / 20 turns / 16k-char tool results, judge **GLM 5.3 via Sarvam**, failed attempts are dropped one by one (not whole groups), and nothing runs on the laptop. Costs: `KNOBS.md`.

> **2026-11-24:** the model is now **Nemotron-3.5-Lightning only** (DECISIONS #26). Qwen3.6 appears below only as an example (it is Mercor's small model).

We follow **one optimizer step** of the default setup: synchronous training, 8 tasks per step, group size 8 (so 64 rollouts), LoRA on Tinker, one MCP world per rollout on Modal, an LLM judge. The protagonist is a real task: `world-9-task-4-baa13987` (Whitfield post-settlement holdback).

**How to read the numbers.** Anything marked *illustrative* is made up to make the arithmetic visible. Everything else comes from the reports or the cookbook code, with `file:line`. One honesty flag up front: our own MCP agent loop (a cookbook `MessageEnv`) is a plan, not yet code. The parts of the walkthrough that describe it use Mercor's harness ideas (`reports/A_recipe.md`) and the cookbook's real interfaces.

```
 weights k ──► sampler k ──► 64 rollouts ──► 64 rewards ──► 8 advantage vectors
     ▲                                                              │
     │                                                              ▼
 weights k+1 ◄── optim_step ◄── forward_backward ◄── 64+ training examples
```

## The task we follow

`instruction.md` (abridged): *"Review the contingency case status and the journal entry register, together with relevant documents, and propose a journal entry where applicable... If entries have already been posted into the QBO journal entry register 2024 document, do not propose a journal entry. Focus on the settled case. Provide answers in the console, present amounts in $, round to the nearest whole number."*

The rubric (`tests/grading_config.json`) has exactly two criteria, each judged Met / Not met:

| # | Criterion text | Primary? |
|---|---|---|
| C1 | Proposes the journal entry for Whitfield post-settlement holdback as **$29,700 Dr Contingency Fee Revenue (4200), Cr Accrued Expenses (2050)** | yes |
| C2 | States **exactly one FY2024 journal entry** in total, with interest excluded | no |

So a rollout's reward can only be 0, 0.5 or 1. The reviewer notes in `mercor.json` say real models failed in specific ways: they proposed $31,950 (the "proportionate share"), credited 2000 Accounts Payable instead of 2050, or booked interest for Dec 15–31. We will see those show up as low-reward rollouts.

---

## 0. The state before the step

Two objects exist, and the whole loop is about moving from one version of them to the next.

- **LoRA weights, version k.** The base model (say Qwen3.6-35B-A3B) is frozen. Training only changes small adapter matrices (section 9). "Version k" means the adapter after k optimizer steps. Version 0 is the untouched base model.
- **A sampling client for version k.** A handle to Tinker's inference service that serves exactly those weights. In the sync loop it is created at the start (`train.py:2499`, `do_sync_training`) and replaced after every step.

Because training is synchronous, every rollout in this step is sampled from **exactly version k**, and the gradient is applied to exactly version k. That property ("on-policy") is why the loss in section 8 is simple.

## 1. Pick 8 tasks, make 8 environments per task

`dataset.get_batch(i_batch)` returns 8 `EnvGroupBuilder`s (`train.py` sync loop). An **EnvGroupBuilder** is an object that knows one task and can produce environments for it. Calling `make_envs()` on it returns `group_size = 8` fresh `Env` objects (`types.py:305`). An `Env` is single-use: one episode, then thrown away.

So: 8 tasks x 8 envs = **64 independent episodes**. The 8 envs of one task form a **group**. Our protagonist is task #1 in the batch; its group is envs `A1..A8` (we will call them rollouts 1..8 below).

Why a group at all? RL needs to know whether an attempt was *better or worse than usual for this task*. Eight attempts at the same task give a local average to compare against (section 6).

## 2. Start a sandbox per rollout

Each env needs its own copy of the simulated company, otherwise one rollout's edits would leak into another's. For each of the 64 envs:

1. Modal boots a **sandbox** (an isolated container) from Mercor's public `apex-world` image. It holds the World 9 files (the Whitfield memo PDF, the QBO journal register xlsx, the contingency case workpaper) and the MCP servers.
2. The world's **MCP gateway** starts. MCP (Model Context Protocol) is a standard way to expose tools over HTTP: the agent loop calls `tools/list` to learn the tools and `tools/call` to run one. Mercor's setup polls `/health` and then `tools/list` for up to 900 s before the agent starts (`A_recipe.md` §1.1 step 9).
3. Our harness connects to the gateway and downloads the tool schemas (names such as `filesystem_search_files`, `excel_read_tab`, `pdfs_read_pdf_pages`, `code_execution_code_exec`; `A_recipe.md` §4.3).

Cost note: the Modal cost model assumes about 120 s of boot plus 20 s per turn (`D_training.md` §5.2, an assumption). The Starter plan caps at 100 containers, so 64 fits.

Everything now happens **64 times in parallel**. We narrate one rollout, then return to the group.

## 3. Turn 1: from messages to token IDs and back

**Render.** The model cannot read messages; it reads integers. The **renderer** (`Qwen3_5Renderer`, `renderers/qwen3_5.py`) turns `[system, user]` plus the tool schemas into token IDs using the model's chat format (ChatML, with `<|im_start|>` / `<|im_end|>` markers). The end of the prompt is the generation header `<|im_start|>assistant\n<think>\n`, which tells the model "your turn, start thinking". *Illustrative:* the prompt is `P0 = 3,000` tokens (system ~250, instruction ~250, tool schemas ~2,500).

**Sample.** The completer calls Tinker with token IDs in and token IDs out (`completers.py:~140`):

```python
sampling_client.sample(prompt=ModelInput(...3,000 ids...), num_samples=1,
    sampling_params=SamplingParams(stop=[<|im_end|>], max_tokens=..., temperature=1.0))
```

Back come `tokens` (the sampled IDs), `logprobs` (for each sampled token, the log of the probability the sampler gave it), and `stop_reason`. *Illustrative turn 1:* 420 tokens, e.g. a short thought plus a tool call.

A **logprob** `q = log P_sampler(token | everything before)`. A token the model gave probability 0.40 has `q = ln 0.40 = -0.92`. We keep these because the loss in section 8 needs them.

**Parse.** The renderer reads the tool call from the text. Qwen3.5/3.6 use an XML style (`qwen3_5.py:41-45, :143`; written by `:289-296`):

```
<think>
The task names Whitfield. I need the holdback memo. Search the filesystem first.
</think>
<tool_call>
<function=filesystem_search_files>
<parameter=query>
Whitfield
</parameter>
</function>
</tool_call>
```

The model's turn ends with `<|im_end|>`. The cookbook's adapter (`message_env.py:200`) calls `renderer.parse_response(action)`, getting a message with a tool call.

**Execute.** Our `MessageEnv.step(message)` sends `tools/call` to the gateway over MCP (`message_env.py:221`). Mercor allows 600 s per call. The result is a string, say a file listing.

**Truncate.** Oversized results are cut before the model sees them. Mercor keeps the first 28,000 and last 14,000 chars of anything over 42,000 chars and inserts a `[TRUNCATED ...]` marker (`A_recipe.md` §4.5). That size suits their 160k context. At our 20–32k context something like ~12,000 chars is more sensible (*illustrative*; set from baseline traces).

**Render the observation.** The tool result becomes a `tool` message, framed by the template as `<|im_start|>user\n<tool_response>...</tool_response><|im_end|>`. Those framing tokens plus the result are the **observation tokens**.

## 4. Turns 2..T: the sequence grows, and a mask tracks who wrote what

Each turn repeats: new prompt (everything so far) -> sample -> parse -> execute -> observation. *Illustrative* ledger for one successful rollout (6 turns):

| Turn | Model writes (a) | Tool | Observation (e) | Context after turn |
|---|---|---|---|---|
| prompt | | | | 3,000 |
| 1 | 420 | `filesystem_search_files` | 260 | 3,680 |
| 2 | 380 | `pdfs_read_pdf_pages` (the memo) | 1,900 | 5,960 |
| 3 | 450 | `excel_read_tab` (case status) | 1,300 | 7,710 |
| 4 | 400 | `excel_read_tab` (JE register) | 2,600 | 10,710 |
| 5 | 620 | `code_execution_code_exec` (arithmetic) | 350 | 11,680 |
| 6 | 540 | none: **final answer** | | 12,220 |

The trainer will see the whole thing as one flat sequence with a parallel **loss mask** (1 = this token was sampled by the model, 0 = it was not):

```
tokens:  [prompt 3000][gen1 420][obs1 260][gen2 380][obs2 1900][gen3 450] ... [gen6 540]
mask:    [0 0 0 ... 0][1 1 1 ..][0 0 0 .][1 1 1 ..][0 0 0 0 0 ][1 1 1 ..] ... [1 1 1 ..]
```

Why mask? The model should be rewarded or punished for what **it chose**: its reasoning, its tool-call syntax, its final answer, and the stop token. It did not choose the system prompt, the tool output, or any text the harness injected. Training on tool output would teach the model to hallucinate tool output (`A_recipe.md` A2.1).

**Mask 0 includes harness injections:**

- **Context nudge.** When the context is nearly used up, the harness appends a notice to the last tool message: `[SYSTEM NOTICE] You are almost out of context budget (~{pct}% remains)...`. Our rule: fire at 80% used. Mercor's formula (`A:1043-1050`): `remaining = max_context - len(tokens) - num_gen - est_obs`; fire if `remaining <= 0.2 x max_context`. With a 20,000 limit the threshold is 4,000. *Illustrative:* tokens 13,900, next gen 600, next obs 2,100 gives `remaining = 20,000 - 13,900 - 600 - 2,100 = 3,400 <= 4,000`, so it fires with `pct = round(3,400/20,000 x 100) = 17`. It is observation text, so mask 0. It converts "a guaranteed zero from overflow" into "answer with what you have".
- **Parse-failure repair.** If the model writes `<tool_call>` but the XML cannot be parsed, the harness injects a corrective `tool` message ("Your previous message contained a <tool_call> block that could not be parsed...") and lets the model retry, at most 2 times per rollout (`A_recipe.md` §4.6). The repair message is mask 0. The broken turn that caused it is mask 1 and *is* trained on with the final reward, an accepted quirk (`A2.1`). Whether to mask such turns is open: the cookbook can zero them (`data_processing.py:245`, `mask_error_turns`).

**Four ways a rollout ends:**

| End | What happens | Reward |
|---|---|---|
| Final answer (turn with no tool call) | Graded normally | judge fraction |
| Max turns (15–20) | Loop exits; the grader runs on whatever final text exists | judge fraction (probably low) |
| Context overflow | `message_env.py:229`: if next prompt + generation reserve exceeds the limit, the episode ends | **0** |
| Truncated turn (hit per-turn `max_tokens`, no stop token) | `message_env.py:182` | **0** |

The cookbook default for both zero cases is `context_overflow_reward = -0.1` (`message_env.py:99`), so we must set it to 0. "Punish, don't hide": the tokens still train, with a bad reward. Mercor's ablation that masked these (OLF) lost 1.5 points.

**Splintering, in one paragraph.** The cookbook does *not* append tokens like Mercor's harness. At every turn it **re-renders the whole message history** from scratch (`message_env.py:~225`). If the renderer reproduces the previous prompt plus the model's sampled tokens exactly, the new prompt extends the old one and the turns merge into one training example. That is the **extension property**. Qwen3.5/3.6 renderers return `False` for it (`qwen3_5.py:~83`), because a turn sampled after an open `<think>` is re-rendered as a closed empty block whose newlines the tokenizer merges. When the prefix check fails, `trajectory_to_data` starts a new example (`data_processing.py:215`). Section 7 shows the cost.

## 5. Grading: the final answer meets the judge

When the episode ends, Harbor-style verification runs in a **separate verifier container** (`task.toml`: `environment_mode = "separate"`). The Archipelago grading runner (`B_data_env.md` §3):

1. Takes the **final answer** (the last message).
2. For **each criterion**, makes one independent judge call: a prompt containing the original task, the agent output, and that one criterion. The judge (pinned for the whole project; the sample config says Gemini 3 Flash) writes a rationale, then `is_criteria_true`.
3. Maps Met to 1.0 and Not met to 0.0 per criterion.
4. Reduces with the `template` scoring method: a plain average.

**The formula.**

```
reward = (number of criteria Met) / (number of criteria)
```

Symbols: numerator and denominator are counts of rubric rows. *What it asks:* "what fraction of the checklist did this answer satisfy?" *Why this shape:* it is dense, since partial credit separates a near-miss from a total miss, which an all-or-nothing score cannot. For task 4 the possible values are 0, 1/2, 1. *Example:* C1 Met and C2 Not met gives 1/2 = 0.5.

The judge **never sees the golden answer**; the expected value ($29,700) is written inside C1's text.

**When grading itself fails.** A judge timeout or a missing reward file is not "the model got 0". Harbor's grader writes `grading_error.json` and exits non-zero so the trial errors rather than scoring a false zero (`B_data_env.md` §3.1). Our policy (spine): retry once, then **drop the whole group** from this step. A fake 0 for one rollout would make its 7 siblings look better than average and corrupt every advantage in the group. Warning: `harbor_rl` as shipped maps grading errors to 0; we must not inherit that.

## 6. The group of 8 rewards, then advantages

*Illustrative* outcomes for task #1's group, with the failure modes that `mercor.json` reports:

| Rollout | What it answered | C1 | C2 | Reward |
|---|---|---|---|---|
| 1 | $29,700 Dr 4200 / Cr 2050, one entry | Met | Met | **1.0** |
| 2 | $29,700 but credited 2000 Accounts Payable | No | Met | 0.5 |
| 3 | Right entry, plus a second entry accruing interest | Met | No | 0.5 |
| 4 | $31,950 "proportionate share", plus interest | No | No | 0.0 |
| 5 | "No entry needed, disclose only" | No | No | 0.0 |
| 6 | $31,950 as one entry | No | Met | 0.5 |
| 7 | Correct, one entry | Met | Met | **1.0** |
| 8 | Wandered; **context overflow** | n/a | n/a | 0.0 |

Rewards `[1, 0.5, 0.5, 0, 0, 0.5, 1, 0]`.

**The advantage formula** (`data_processing.py:24-40`):

```
A_i = r_i - mean(r_1 ... r_G)
```

1. *Symbols.* `r_i` is rollout i's reward. `G = 8` is the group size. `mean` is the group's average reward. `A_i` is the **advantage**: how much better than this task's usual outcome this rollout was.
2. *What it asks.* "Compared with its siblings, was this attempt above or below average?"
3. *Why this shape.* The average is a baseline. Without it, every positive reward would push up its tokens, even for a mediocre attempt. Subtracting the average makes only *better-than-usual* attempts get pushed up and *worse-than-usual* ones pushed down, and the advantages sum to zero. We do **not** divide by the standard deviation (Dr.GRPO: dividing over-weights tasks that are almost always solved or almost never solved).
4. *Worked.* mean = (1 + .5 + .5 + 0 + 0 + .5 + 1 + 0) / 8 = 3.5 / 8 = **0.4375**.

| Rollout | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| r | 1 | 0.5 | 0.5 | 0 | 0 | 0.5 | 1 | 0 |
| A = r - 0.4375 | +0.5625 | +0.0625 | +0.0625 | -0.4375 | -0.4375 | +0.0625 | +0.5625 | -0.4375 |

Check: 2(0.5625) + 3(0.0625) - 3(0.4375) = 1.125 + 0.1875 - 1.3125 = 0. Pass@1 for this group is 2/8, but mean reward is 0.4375: the partial credit is what makes the gradient informative.

**A zero-variance group.** Take task #5 in the batch, which the model always gets wrong: rewards `[0,0,0,0,0,0,0,0]`. mean = 0, every `A = 0`. Same for `[0.5] x 8` or `[1] x 8`. With `A = 0` the loss is 0 for every token: no learning, but 8 rollouts of full cost. So we **drop** such groups before the step (`remove_constant_reward_groups`, `data_processing.py:305`). Two caveats: the config default is *off*, so we switch it on; and it compares rewards with exact equality, while a float judge could return 0.4167 and 0.4166. We patch in a tolerance of 1e-6 as Mercor does. If every group is uniform the cookbook keeps one anyway so the step does not crash, and logs "There will be no gradient". Probability a task with pass rate p = 0.2 gives a mixed group at G = 8 is `1 - 0.2^8 - 0.8^8 = 0.83`.

## 7. From advantages to per-token weights

The trainer needs numbers per token. `trajectory_to_data` (`data_processing.py:117`) builds, for each training example, four parallel arrays (`:253-259`):

| Array | Prompt / tool / nudge tokens | Sampled tokens |
|---|---|---|
| `target_tokens` | the token itself (shifted by one: input drops the last token, targets drop the first) | same |
| `logprobs` (q) | 0.0 | the sampler's real logprob |
| `advantages` | **0** | **the trajectory's scalar A, copied to every sampled token** |
| `mask` | 0 | 1 |

So in rollout 1 *all 2,810 sampled tokens* carry `+0.5625`: the reasoning in turn 1, the tool-call XML in turn 4, the final answer. In rollout 4, all of its sampled tokens carry `-0.4375`. This is crude credit assignment: we do not know which turn mattered, only that the whole attempt scored as it did. Over many steps, tokens that recur in good attempts get pushed up more than they get pushed down.

Detail worth knowing: `_remove_mask` strips `mask` before sending to Tinker (`train.py:274`). The server never sees the mask; zero advantage on non-sampled tokens does the same job (loss = -r x 0 = 0).

**Merged vs splintered.** Using the ledger above. Merged: one example of 12,220 tokens. Splintered (every turn breaks the prefix): six examples, each with the whole prompt repeated:

| Example | Prompt so far | + gen | Tokens billed for training |
|---|---|---|---|
| 1 | 3,000 | 420 | 3,420 |
| 2 | 3,680 | 380 | 4,060 |
| 3 | 5,960 | 450 | 6,410 |
| 4 | 7,710 | 400 | 8,110 |
| 5 | 10,710 | 620 | 11,330 |
| 6 | 11,680 | 540 | 12,220 |
| **Sum** | | | **45,550** vs **12,220** merged: 3.7x |

Tinker bills training on **every** token of every example, prompt included, so splintering multiplies the training bill (4x to 9x at longer episodes, `D_training.md` §6.5). The sampled tokens and advantages are identical either way; only the cost and the number of examples change. Whether Qwen merges in practice is settled by a free tokenizer-only check before any spend.

## 8. The loss

Tinker's `importance_sampling` loss (`train.py:649` default). Per token, summed over all tokens in the batch:

```
loss_t = - r_t * A_t,      r_t = exp(p_t - q_t)
```

1. *Symbols.* `q_t`: logprob of token t recorded **when sampled** (sampler weights). `p_t`: logprob of the same token under the weights being trained **now**. `A_t`: the trajectory's advantage (0 on non-sampled tokens). `r_t`: the **importance ratio**, `P_now(token) / P_sampler(token)`.
2. *What it asks.* "Make tokens from above-average attempts more likely, and tokens from below-average attempts less likely, with each token's pull corrected for how the sampler's belief differs from the trainer's."
3. *Why this shape.* The goal is to raise expected reward. The policy-gradient result says the right direction is `A x grad(log P(token))`: scale the log-probability's gradient by the advantage. But our tokens were drawn from the sampler, not from the weights being differentiated. Multiplying by `P_now / P_sampler` corrects that mismatch, and the gradient of `r x A` is `r x A x grad(p)`. At `r = 1` that is exactly `A x grad(log P)`. Gradient descent on `-r A` therefore raises the probability of tokens with `A > 0`.
4. *Worked.* A token with `q = -0.9170`. At the start of the step the trainer sees `p = -0.9163`, so `r = exp(0.0007) = 1.0007`. With `A = +0.5625` the token's loss is `-1.0007 x 0.5625 = -0.5629`; its push is 0.5629 x grad(p), upward. Another token in rollout 4 with `A = -0.4375` and `r = 0.9997` is pushed down with weight 0.4374.

**Why r is about 1 here, and what that means.** In sync training the forward pass in `forward_backward` uses weights version k, the very weights that sampled. The only reason `r` is not exactly 1 is numerical: the sampler and trainer use different GPU kernels (`D_training.md` glossary). So `r` hovers within ~0.001 of 1. Consequence: clipped variants (PPO, CISPO) and Mercor's DPPO behave almost identically to plain `importance_sampling`; their protection matters when data is **stale** (async) or when you take several optimizer steps on one batch. That is why the spine says "Tinker has no DPPO; it matters only off-policy". Caution: if `num_substeps > 1`, later sub-batches see `r != 1`.

**Token-sum aggregation, and why it is a choice.** The server just **sums** `loss_t` over every token. So each sampled token has weight `A` regardless of whose it is, and a long rollout contributes proportionally more total gradient. (Because Adam is used, a global constant cancels, so this behaves like a global token pool.)

*Within one group, illustrative.* Rollout S: 2,000 sampled tokens, `A = +0.5625`. Rollout L: 12,000 sampled tokens, `A = -0.4375`.

```
token-sum weight of S = 2,000 x 0.5625 =  1,125
token-sum weight of L = 12,000 x 0.4375 = 5,250     (4.7x the push, from one rollout)
```

*Across tasks, illustrative.* Task P1 is easy and short: 8 rollouts x 2k = 16k sampled tokens. Task P2 is hard and long: 8 x 12k = 96k.

| | P1 (short) | P2 (long) |
|---|---|---|
| Token-sum: share of batch gradient mass | 16/112 = **14%** | 96/112 = **86%** |
| prompt_mean: share | **50%** | **50%** |

`prompt_mean` means: average per-token loss within each task, then average across tasks, so every task counts equally. Mercor measured +3.9 points for it over token mean (32.54 vs 28.69 mean reward; one run per arm, so treat as suggestive). Tinker has no flag, but the cookbook doc says to fold any scheme into the advantages. The ~15-line patch at `prepare_minibatch` (`train.py:2056`) multiplies each group's advantages by `K / n_g` (`n_g` = the group's sampled tokens, `K` = batch-mean `n_g`, which keeps the overall scale near today's). With K = (16k + 96k)/2 = 56k: P1 is scaled x3.5, P2 x0.583, and both now carry 56k units of weight. That patch is the one aggregation ablation in the plan; the default is zero code.

## 9. forward_backward and optim_step

Our 64 rollouts become roughly 64 training examples if merged (more if they splinter; dropped groups remove some). The loop (`_train_step_and_publish`, `train.py:365`):

1. `training_client.forward_backward(data, loss_fn="importance_sampling")`. On Tinker's GPUs the model reads each full sequence, computes `p_t` for every target token, evaluates the loss above, and back-propagates to get a **gradient**: for each trainable number, "which way and how much would changing it reduce the loss". Prompt and tool tokens still run through the forward pass (they are context the model attends to) but contribute zero loss.
2. `training_client.optim_step(AdamParams(lr=1e-5, beta1=0.9, beta2=0.95, eps=1e-8))` (`train.py:388`). **Adam** turns the gradient into an update. It tracks running averages of each parameter's gradient (`beta1`) and squared gradient (`beta2`), and moves each parameter by roughly `lr x gradient / RMS(gradient)`. The practical upshot: every trainable number moves by about `lr = 1e-5` per step regardless of gradient scale, which is why a constant factor in the loss cancels. No weight decay and no gradient clipping are applied (Tinker defaults); add clip 1.0 only if spikes appear.

**What "LoRA rank 32" means physically.** A transformer layer has a big weight matrix `W` (for example d x d with `d = 4,096`, so 16.8M numbers; *illustrative* dimension). Fully fine-tuning means changing all of `W`. LoRA freezes `W` and learns two thin matrices: `B` of shape d x r and `A` of shape r x d, with `r = 32`. The layer then uses

```
W_effective = W + B x A
```

1. *Symbols.* `W`: frozen original weights. `B`, `A`: trainable, rank `r = 32`. `BxA`: a d x d matrix, built from only `2 x d x r` numbers.
2. *What it asks.* "Learn a correction to `W` that is restricted to 32 directions."
3. *Why this shape.* RL gives few bits of signal per step (a handful of rewards), so the useful change is small and low-dimensional. Tinker's docs say LoRA matches full fine-tuning for RL "even with small ranks", and the cookbook trains attention, MLP and unembedding layers (`D_training.md` §2.2).
4. *Worked.* `2 x 4,096 x 32 = 262,144` trainable numbers, versus 16,777,216 in `W`: 1.6%. In the standard LoRA recipe `B` starts at zero, so `W + BA = W` at version 0.

**Why LR 1e-5.** Mercor used 1e-6 for full fine-tuning; Tinker's primer says LoRA wants about 10x that. If rewards stay flat, 3e-5 is the next try.

## 10. Publish weights k+1, build a new sampling client

Right after the final `optim_step` is submitted, the cookbook calls `training_client.save_weights_and_get_sampling_client(...)` (`train.py:414`) and awaits it. The result is a **new sampling client serving weights k+1**. The next iteration's 64 rollouts use it, and the old client is discarded. No sampling happens while training runs, which is what sync means. (Cost: GPUs idle part of the time; benefit: zero staleness.)

## 11. What gets logged

`compute_trajectory_metrics` (`metric_util.py:62`) and `compute_kl_sample_train` (`metrics.py:65`) fill most of this. Rows marked *ours* we must emit from our env.

| Metric | Where | What it tells you |
|---|---|---|
| `env/all/reward/total` | metric_util | Mean reward over all rollouts: the main learning curve |
| `by_group/frac_mixed`, `frac_all_good`, `frac_all_bad` | metric_util | Share of groups with signal vs solved vs hopeless. `1 - frac_mixed` is the zero-variance fraction. Many all-bad groups: tasks too hard; many all-good: too easy |
| context-overflow rate | *ours*: env emits `context_overflow: 1.0` (`message_env.py:237`); the logger averages it | Rising rate: the policy is rambling or the context limit is too tight |
| error rate | `rollout_errors/total`, `/groups_skipped` (`rollouts.py:68`) | Infra or judge failures. High: dropped groups waste money and bias which tasks train |
| `turns_per_episode` | metric_util | Rising count: more exploration, or looping; falling: the model answers sooner |
| `ac_tokens_per_turn`, `ob_tokens_per_turn` | metric_util | Model verbosity vs tool-output bulk; the latter drives context fill |
| tool-call success | *ours* (count MCP errors) | Whether the model learns valid arguments |
| `optim/entropy` | metrics.py | Mean `-q` over sampled tokens. A steady fall to near 0 means the policy is collapsing into one behaviour |
| `optim/kl_sample_train_v1/v2`, `sample_train_mismatch_frac`, `max_abs_diff` | metrics.py | Mean `q - p` over sampled tokens. Near 0 in sync (section 8). Growth means off-policy or a bug. Not a leash on drift from the base model |
| `total_cached_ob_tokens`, `cost/step_usd`, `tokens/*` | cost tracker | Real cache hit rate and spend |

Also log every full trajectory: RL is not bit-reproducible, so the logs are the only reproducibility we get. Read a few high-reward ones for reward hacking.

## 12. The cost of this one step

64 rollouts x per-rollout cost, Qwen3.6-35B-A3B, merged turns, LLM judge and Modal included (`D_training.md` §6.3). These are estimates with stated assumptions (judge ~$0.05 per rollout, sandbox 120 s + 20 s per turn, 90% cache hits).

| Scenario | Shape | Tinker per rollout | Judge + Modal | **Total per rollout** | **x 64** |
|---|---|---|---|---|---|
| XS | 12k tokens, 14 turns | $0.040 | $0.111 | $0.151 | **$9.66** (Tinker $2.56, other $7.10) |
| S | 20k tokens, 20 turns | $0.072 | $0.117 | $0.189 | **$12.10** (Tinker $4.61, other $7.49) |
| XS, splintered | | | | $0.263 | $16.83 |
| S, splintered | | | | $0.451 | $28.86 |

Reading: at these sizes the judge and sandboxes cost more than the Tinker tokens, and splintering can double the step. A 15-step overfit on this shape is about $145 (XS) to $180 (S), matching the $60–180 tier in the spine. The r09 lab's $30 cap sees only the Tinker column.

## 13. Where evaluation differs

Eval uses **the same rollout code**: same renderer, harness, tools, sandbox, judge, temperature 1.0. What changes:

- **No gradient.** No advantages, no `forward_backward`, no `optim_step`, no group dropping. Every trial counts, including zeros; errored trials are retried and reported, not silently removed (Harbor reasoning, `C_harbor.md` §7.3).
- **A frozen held-out list.** Tasks, judge model and harness settings are fixed before training; the split unit is the world. The cookbook's built-in evaluator (`RLTestSetEvaluator`) rolls out the dataset's second split every `eval_every` steps on a snapshot of the weights. In `harbor_rl` that set is not actually held out, so we supply our own.
- **3 passes**, i.e. 3 independent rollouts per task, report mean reward and Pass@1 (reward exactly 1.0) with a task-level interval, paired against the untrained model on identical tasks. At ~100 tasks the interval is about plus or minus 8 points, so small gains are not claimable.
- **Cost:** 60 tasks x 3 passes = 180 rollouts, about $25–30 (`D_training.md` §6.4B scaled, no training tokens).
- **Nudge:** Mercor turned it off at eval. Decide and freeze it before training.
- **Transfer check:** rerun under a different harness (Mercor used OpenCode with no MCP) to see whether gains were harness-specific.

---

# The whole step in 12 lines

1. Weights version k and a sampler for version k exist; all data this step is on-policy.
2. Pick 8 tasks; each yields a group of 8 single-use envs: 64 episodes.
3. Boot 64 Modal sandboxes, each with its own world and MCP gateway.
4. Each turn: render the history to token IDs, sample (tokens + logprobs), parse the XML tool call, run it over MCP, truncate, render the result as observation tokens.
5. Mask: 1 on tokens the model sampled; 0 on the prompt, tool output, nudge and repair messages.
6. Episodes end on a final answer, max turns, context overflow (reward 0) or a truncated turn (reward 0).
7. The judge makes one call per rubric criterion; reward = fraction Met. Grader errors retry, then the group is dropped, never scored 0.
8. Per group: `A = r - mean(r)`. Groups with all-equal rewards are dropped.
9. Each sampled token gets its rollout's A; all other tokens get 0. Merged turns make one example per rollout; splintered turns repeat the prompt.
10. Loss per token = `-r A`, `r = exp(p - q) ~ 1` because the step is on-policy; the server sums over tokens (prompt_mean is one optional rescale).
11. `forward_backward` computes gradients; `optim_step` (Adam, LR 1e-5) updates the rank-32 LoRA matrices B, A in `W + BA`.
12. Publish weights k+1, build a new sampling client, log reward, mixed-group fraction, overflow and error rates, entropy and sampler-vs-trainer KL; the step costs about $10–12 (XS/S, merged).
