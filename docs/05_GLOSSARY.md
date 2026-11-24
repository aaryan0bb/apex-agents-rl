# Glossary

> **2026-11-24:** the model is now **Nemotron-3.5-Lightning only** (DECISIONS #26). Qwen3.6 appears below only as an example (it is Mercor's small model).

Every term the reports use, alphabetical. Each entry is 1–3 plain sentences plus **Here:** where it shows up in this project (a file, a decision, or a number). Formulas come with their symbols. Companion to `docs/06_ONE_RL_STEP_WALKTHROUGH.md`, which uses most of these in order.

Notation used throughout: `p` = the logprob the trainer assigns a token now; `q` = the logprob the sampler assigned when it generated it; `A` = advantage; `r = exp(p - q)`; `G` = group size.

---

**Adam.** The optimizer that converts a gradient into a weight update. It keeps running averages of each parameter's gradient (`beta1`) and squared gradient (`beta2`), so each parameter moves by roughly the learning rate, whatever the gradient's scale. **Here:** cookbook hard-codes `AdamParams(beta1=0.9, beta2=0.95, eps=1e-8)`, no weight decay, no clipping (`train.py:388`). Mercor used (0.9, 0.98), decay 0.01, clip 1.0.

**Advantage (`A`).** "How much better than expected was this rollout?" Formula: `A_i = r_i - mean(r_1..r_G)`. `r_i` is rollout i's reward, `G` the group size. Positive A pushes the rollout's tokens up, negative pushes them down; the advantages in a group sum to zero. Example: rewards [1, 0, 0.5] have mean 0.5 and advantages [+0.5, -0.5, 0]. **Here:** `compute_advantages` (`data_processing.py:24`): centre only, no std division, no length normalisation. One scalar per rollout, copied to every sampled token.

**ALP (adaptive length penalty).** Extra penalty that discourages long outputs, with separate coefficients for model-written and environment tokens. **Here:** Mercor tried 0.25/0.25, 0.1/0.1 and 0.25/0.1; neutral to negative every time. We do not use it.

**Archipelago.** Mercor's open-source (Apache-2.0) environment server plus MCP servers plus grading runner for APEX worlds. **Here:** its grading runner is our verifier and its `loop_agent` is the model for our harness; `external/archipelago/`.

**Artifact.** A file or output produced by the agent (a spreadsheet it edited) that the grader may inspect; also, in Harbor, a path collected from the sandbox after the run (`artifacts = [...]` in `task.toml`). **Here:** we use final-answer tasks only, so grading needs no file artifacts (`B_data_env.md` §3.4).

**ATIF (Agent Trajectory Interchange Format).** Harbor's JSON format for a step-by-step agent log. It is for humans and analysis, not for training (no token IDs unless the agent adds them). **Here:** `tests/atif.py` in each task converts it to Archipelago's format before grading.

**Cached prefill.** Re-sent prompt tokens that Tinker's prefix cache recognises are billed at about 0.2x the normal prefill price. A multi-turn agent re-sends its whole history every turn, so this matters. **Here:** Qwen3.6-35B-A3B: $0.09 vs $0.45 per million; the hit rate is unverified, so the cost model assumes 90%; `prompt_cache_hit_tokens` reports it per call.

**CISPO.** A loss that clips the importance ratio but uses it only as a gradient *coefficient*, so no token is ever zeroed: `loss = -(stopgrad(clip(r, lo, hi)) * p * A)`. `stopgrad` means "treat as a constant when differentiating". Tinker defaults: lo 0.0, hi 4.0. **Here:** the pick if we go async or take several steps per batch; not needed in sync (`D_training.md` §2.3, D5).

**Clip / clipping.** Limiting how much one token can move the policy when the ratio `r` strays far from 1. PPO uses `-min(r*A, clip(r, 1-e, 1+e)*A)` with e = 0.2 by default. **Here:** irrelevant when `r ~ 1`; matters only off-policy.

**Context nudge.** A harness message appended to the last tool result when the context is nearly full: "[SYSTEM NOTICE] You are almost out of context budget (~N% remains). Limit tool calls and answer soon." Condition: `remaining = max_context - len(tokens) - num_gen - est_obs <= 0.2 x max_context`. **Here:** ours fires at 80% used; it is observation text (mask 0). Mercor measured +2.95 points and turned it off at eval (`A_recipe.md` §4.4).

**Context overflow.** The conversation no longer fits the window. **Here:** the episode ends with reward 0 (`context_overflow_reward`, cookbook default is -0.1 so we override it, `message_env.py:99`), and the tokens still train.

**Contamination.** The model or the training data has seen the evaluation items, so the score overstates ability. **Here:** the APEX-Agents v1/v1.1 licences forbid training on them; we split by world, never by task, and never train on v1 and test on v1.1 (same task names).

**Criterion.** One yes/no rubric statement, with the expected value written inside. **Here:** task 4 has two: C1 "$29,700 Dr 4200 / Cr 2050" and C2 "exactly one FY2024 entry, interest excluded" (`tests/grading_config.json`).

**DAPO.** A GRPO variant: token-level loss, asymmetric clipping ("clip-higher"), and dynamic sampling that drops constant-reward groups. **Here:** the source of `prompt_mean` and the zero-variance filter; its entropy-collapse claim is unverified in our reports (`D_training.md` D1, D7).

**DPPO.** Mercor's async loss. Instead of a ratio clip it compares probabilities: a token with A > 0 stops being pushed up once `p - q > 0.15` (probabilities, not logprobs), and a token with A < 0 stops being pushed down once `q - p > 0.15`. Intuition: a ratio of 3 on a token of probability 0.001 is harmless (0.003) but 1.3 on a token of probability 0.7 is a 0.21 jump. **Here:** Tinker has no DPPO; we use `importance_sampling` (sync).

**Dr.GRPO.** "GRPO done right": drops the std division and length normalisation, which add known biases. **Here:** our advantage rule is already this (`D_training.md` D3).

**Entropy.** How spread out the model's next-token distribution is; collapse to near 0 means the policy has become deterministic. The cookbook's estimate is `entropy = -mean(q)` over sampled tokens (`metrics.py:113`): if the model sampled tokens it gave probability 0.5 on average, `-ln 0.5 = 0.69`. **Here:** logged as `optim/entropy`; a collapse alarm, not an optimized term (no entropy bonus).

**Environment (`Env`).** A single-use object that holds one episode: `initial_observation()` then repeated `step(action_tokens)` returning reward, done flag and the next observation (`types.py:195`). **Here:** our MCP-world env is a `MessageEnv` wrapped by `EnvFromMessageEnv` (`message_env.py:84`).

**EnvGroupBuilder.** Object that knows one task and `make_envs()` returns `group_size` fresh envs; it can also score the whole group (`compute_group_rewards`) and clean up (`types.py:305`). **Here:** 8 builders per step, 8 envs each.

**Extension property.** A renderer has it if the prompt for turn N+1 is a token-for-token continuation of (prompt N + the model's sampled tokens N). Only then can a whole rollout be one training example. **Here:** `Qwen3_5Renderer.has_extension_property` is always False (`qwen3_5.py:~83`); Nemotron-3.5-Lightning's preserved-thinking renderer returns True; a free tokenizer-only check settles it (`D_training.md` §9).

**Fully-async.** Sampling and training overlap: rollouts keep running while weights update, so some data comes from older weights. **Here:** Mercor's mode; ours is sync, one optimizer step per fresh batch.

**GLM-5 loss (`rollout_is`).** `loss = -stopgrad(f(r)) * A * log pi`, where `f(r) = r` if `0.5 < r < 5.0` and 0 outside that band. It compares to the *rollout* logprobs, so no extra forward pass is needed. **Here:** Mercor's baseline loss, ablation row 1.

**Golden response.** The expert's reference answer shipped with a task. **Here:** the judge does not see it (the expected value is inside the criterion); it is used for the oracle test and rubric validation (`solution/answer.txt`, `tests/golden_responses.json`).

**GRPO (group relative policy optimization).** Use a group of rollouts for the same prompt and take each one's advantage relative to the group, with no learned value network. **Here:** the family we use: group mean, no std (`_spine.md` table).

**Group.** The `G` rollouts of the same task; the unit of advantage estimation. **Here:** G = 8 (Mercor 16). Chance a group is mixed (not all equal) for pass rate p: `1 - p^G - (1-p)^G`; p = 0.2, G = 8 gives 0.83.

**GSPO.** A loss using one *sequence-level* ratio (geometric mean of token ratios) instead of per-token ratios, argued to be steadier for long sequences and MoE. **Here:** available in Tinker as `gspo`; not used.

**Harbor.** The framework (from the Terminal-Bench team) that defines a task as a directory, starts the sandbox, runs an agent, runs the verifier and records the reward. It is a trial runner, not a trainer. **Here:** task format, validation, packaging and an optional transfer eval; the cookbook's `harbor_rl` reuses only its task directory format. Installed 0.24; upgrade to 0.27 for reward-file fixes.

**Harness.** The agent loop: system prompt, tool wiring, truncation, retries, nudge, stop rules. **Here:** ours, modelled on Archipelago's `loop_agent`; Mercor's fixes (truncation, parse repair, nudge, text-only) are copied as ideas, not code.

**Importance ratio (`r`).** `r = exp(p - q) = P_now(token) / P_sampler(token)`. It corrects for the sampler's weights differing from the trainer's. Example: `p - q = 0.0007` gives r = 1.0007. **Here:** about 1 in sync; wanders in async.

**`importance_sampling` (Tinker loss).** Per token `-(r * A)`, summed. Unbounded, so unstable on stale data. **Here:** cookbook default (`train.py:649`) and our choice.

**Judge.** An LLM that reads the agent's output and one criterion and answers Met / Not met (with a rationale first). **Here:** one pinned model for the whole project; sample config uses `vertex_ai/gemini-3-flash-preview`; temperature unset, so verdicts can flip on regrade.

**KL (Kullback-Leibler divergence).** A measure of how different two probability distributions are. Two uses here. (1) *KL to reference*: how far the trained model drifted from the base; we apply none (`kl_penalty_coef = 0`). (2) *Sampler-vs-trainer KL*, a diagnostic: `v1 = mean(q - p)`, `v2 = 0.5 * mean((q - p)^2)` over sampled tokens (`metrics.py:109-110`). **Here:** v1, v2 near 0 in sync; growth means staleness or a bug.

**LoRA (low-rank adaptation).** Freeze the weight matrix `W` and learn two thin matrices `B` (d x r) and `A` (r x d); the layer uses `W + B A`. `r` is the rank. `2 x d x r` trainable numbers replace `d x d`: for d = 4,096, r = 32 that is 262,144 vs 16.8M (*illustrative d*). **Here:** Tinker is LoRA-only, rank 32, applied to attention, MLP and unembedding; LR about 10x the full-fine-tune value (1e-5).

**Logprob.** Log of the probability a model gave a token: `ln 0.40 = -0.92`. **Here:** the sampler returns one per sampled token; stored as `logprobs` (q) in each training example.

**Loss mask.** A per-token 0/1 saying whether a token contributes loss: 1 for tokens the model sampled (reasoning, tool-call XML, final answer, stop token), 0 for the prompt, tool output, nudge and repair messages. **Here:** built in `trajectory_to_data`; the mask is stripped before upload (`train.py:274`) and zero advantages do the same job.

**MCP (Model Context Protocol).** A standard way to expose tools to an LLM over HTTP: `tools/list` to discover, `tools/call` to run. **Here:** each world has a gateway fronting servers (filesystem, mail, excel, pdfs, code execution...); tool names are `{server}_{tool}`.

**MessageEnv.** The cookbook interface for message-level environments (`initial_observation() -> messages`, `step(message) -> next messages`); `EnvFromMessageEnv` turns it into the token-level `Env`, handling parsing, overflow and truncation. **Here:** where our MCP harness plugs in.

**Modal.** Cloud sandbox provider. **Here:** one sandbox per rollout from the `apex-world` image; Starter plan caps at 100 containers and gives $30/month credit; the 3x "non-preemptible" question is unverified (`D_training.md` §5.1).

**MoE (mixture of experts).** A model with many expert sub-networks of which only a few run per token; "35B-A3B" = 35B total, 3B active, priced by active parameters. **Here:** Qwen3.6-35B-A3B and Nemotron-3.5-Lightning-30B-A3B.

**nop.** Harbor's do-nothing agent. **Here:** a validation step: a task must score 0 under nop (and 1 under oracle).

**OLF (overlong filtering).** Masking over-length rollouts out of the loss instead of penalizing them. **Here:** not used; Mercor's ablation lost 1.5 points. We train on overflows with reward 0.

**On-policy / off-policy.** On-policy: the data was sampled from the very weights being updated. Off-policy: from older or different weights. **Here:** sync + one optimizer step per batch = on-policy up to numerical noise.

**Oracle.** Harbor agent that runs a task's reference solution (`solution/solve.sh`) through the real verifier. **Here:** must score 1.0; proves world, verifier and judge work. Needs a few cheap judge calls.

**`optim_step`.** The Tinker call that applies the accumulated gradient with Adam. **Here:** one per batch (`num_substeps = 1`).

**`forward_backward`.** The Tinker call that runs the model over training sequences, evaluates the loss and computes gradients. **Here:** `train.py:394`.

**Pass@1.** Fraction of tasks where a single run meets *all* criteria (reward exactly 1.0). **Here:** the leaderboard metric next to mean reward; same rollouts.

**Pass@k.** At least one of k runs passes: with per-run pass probability p, `1 - (1-p)^k` (independent runs). p = 0.2, k = 4 gives 0.59. **Here:** Mercor also reports Pass@16.

**Pass^k.** All k runs pass (consistency): `p^k`. p = 0.8, k = 4 gives 0.41. **Here:** a robustness lens for eval; not logged by default.

**Parse-failure repair.** When the model writes a `<tool_call>` block that cannot be parsed, inject a corrective tool message and let it retry (max 2 per rollout). **Here:** Mercor's rule, ours as a design; repair message is mask 0, the broken turn is mask 1 (`A_recipe.md` §4.6, A2.1).

**Policy.** The model viewed as a function from context to a distribution over next tokens. **Here:** base weights plus the LoRA adapter at version k.

**Prefill.** Reading the prompt (all of it, every turn). **Here:** billed per token; Qwen3.6-35B-A3B $0.45 per million, cached $0.09.

**`prompt_mean`.** Loss aggregation: average per-token loss inside each task, then average across tasks, so every task counts equally. Versus `token_mean` (one global pool; a 128k rollout has 64x the influence of a 2k one) and `sequence_mean` (per-rollout average). **Here:** Mercor +3.9 points (one run per arm); ours is token sum by default and `prompt_mean` as one ablation via a ~15-line advantage rescale `A *= K / n_g`.

**Renderer.** Code that turns messages (and tool schemas) into token IDs for a given model's chat format, and parses sampled tokens back into a message. **Here:** `Qwen3_5Renderer` (XML tool calls); choice decides merged vs splintered training.

**Reward.** The scalar score for a rollout. **Here:** `reward = criteria Met / criteria`; forced to 0 on overflow and truncated turns.

**Reward hacking.** The policy finds a way to score high without doing the task (planting a reward file, hedging between answers). RL optimizes whatever the grader allows. **Here:** Harbor 0.24 has reward-file holes; read top-reward rollouts; attack scripts must score 0.

**Rollout.** One full attempt at a task: many turns of write, tool call, result, until it ends. Synonyms: episode, trajectory (when stored). **Here:** 64 per step.

**Rubric.** A task's checklist of criteria. **Here:** accounting tasks average 8.9 criteria; task 4 has 2.

**Sampling client.** Tinker handle that generates tokens from a fixed set of weights. **Here:** one per weights version; replaced after every step (`train.py:414`).

**Sandbox.** An isolated container the agent works in (local Docker, Modal, Daytona). **Here:** Modal for rollouts; local Docker (amd64 images on an arm64 Mac) only for task development.

**`sequence_mean`.** See `prompt_mean`.

**SkyRL.** The open RL training framework Mercor used (with Megatron, vLLM, Ray). **Here:** not used; it cannot use hosted Tinker as compute (issue #1949).

**Splintering.** One rollout becoming several training examples because the re-rendered prompt is not a token-prefix of what came before, so each piece repeats the prompt. **Here:** *illustrative* 6-turn rollout: 12,220 tokens merged vs 45,550 splintered (3.7x training tokens); 4x to 9x at longer episodes.

**Staleness.** How many optimizer steps old the weights were that generated a rollout. **Here:** zero in sync.

**Task.** One instruction plus a rubric (and a world). **Here:** a Harbor directory: `instruction.md`, `task.toml`, `environment/`, `tests/`, `solution/`.

**Temperature.** Scaling of the next-token distribution before sampling; 1.0 = sample from the model as is. **Here:** 1.0 for train and eval; the sampler must match the policy being differentiated.

**Tinker.** Thinking Machines' hosted LoRA training and sampling service. **Here:** all sampling and training compute; the loop is `tinker-cookbook`'s `rl/train.py` on the Mac.

**TITO (token-in, token-out).** Never convert tokens to text and back between sampler and trainer, because re-tokenizing can split text differently and the trainer would score tokens the sampler never produced. **Here:** Tinker's sampler is token-in/token-out natively, so no silent misalignment; the price is splintering instead.

**`token_mean`.** See `prompt_mean`. Tinker's token-sum behaves like it (`D_training.md` §3.3).

**Tool call.** The model's request to run a tool, in Qwen's XML form `<tool_call><function=NAME><parameter=ARG>value</parameter></function></tool_call>`. **Here:** parsed by the renderer (`qwen3_5.py:143`).

**Trajectory.** The recorded rollout: transitions of (observation, action, reward), plus logprobs. **Here:** `Trajectory` / `TrajectoryGroup` (`types.py`); total reward is the sum of step rewards plus the group reward.

**Trial.** Harbor's name for one run of an agent on a task (sandbox, agent, verifier, reward). **Here:** one rollout = one trial.

**Truncated turn.** A single turn that hits the per-turn `max_tokens` cap with no stop token. **Here:** reward 0 (`message_env.py:182`).

**Verifier.** The code that turns an episode into a reward. **Here:** `tests/test.sh` -> `grade.py` -> Archipelago runner -> judge, in a separate container.

**World.** A simulated company: about 160 files, mail, chat, calendar, a code tool; many tasks share one. **Here:** public World 9 (accounting) is our training world; split unit for eval.

**Zero-variance group.** All rewards in a group equal (all 0, all 0.5 or all 1), so every advantage is 0 and the group teaches nothing. **Here:** dropped before the step, with a 1e-6 tolerance patch (cookbook default off and exact equality; `data_processing.py:305`). Logged as `1 - by_group/frac_mixed`.

---

## Other terms you will meet

**`stop_reason`.** Why sampling ended: `stop` (stop sequence fired) or `length` (hit `max_tokens`). **Here:** `length` triggers the truncated-turn rule.

**`num_substeps`.** How many sub-batches one step is split into, each with its own `forward_backward` + `optim_step`. **Here:** 1; more makes later sub-batches off-policy.

**`stable_reinforce`.** REINFORCE plus a sampler-vs-learner KL term; the cookbook's async default. **Here:** not used in sync.

**ResetKV.** Clearing the inference cache on every weight sync; Mercor's ablation (run 2) showed no significant help; not ours.

**APEX-Agents v1 / v1.1.** Mercor's public benchmark (480 / 240 tasks, CC-BY plus an evaluation-only clause). **Here:** held-out eval only; v1.1 final-answer tasks are the eval list.

**OTS (off-the-shelf) tasks.** Mercor's private 1,928 training tasks. **Here:** not available to us; we write 30–60 tasks over World 9.

**`mercor/apex-accounting-harbor`.** The public Harbor-format set of 10 accounting tasks in one world. **Here:** the overfit set.

**Scattergunning guard.** A judge-prompt clause that fails a hedged answer listing several candidates. **Here:** per-world switch in v1.1; unverified for our tasks.

**Terminus-2.** Harbor's built-in agent that can record token IDs and logprobs via a Tinker backend. **Here:** an optional baseline path.
