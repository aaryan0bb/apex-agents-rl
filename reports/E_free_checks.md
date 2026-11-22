# E. Free checks: prefix/extension property, OpenAI-compatible endpoint, tool-block size

Written 2026-11-22. No Tinker API call was made (tokenizer and renderer only). Pins: tinker-cookbook `8bf7dd6192a3`, tinker SDK `62c4e8cde229` (installed as `tinker 0.39.2`).

## 0. Headline

1. **Splintering is real and depends on the renderer and on whether every turn reasons.** With `qwen3_5` (also the recommended renderer for Qwen3.6-35B-A3B) every turn splinters (16 turns gives 16 Datums, 12.8x training tokens). With `qwen3_5_preserve_thinking`, a trajectory where **every turn has non-empty reasoning merges into ONE Datum (1.0x)**. Each turn with empty reasoning breaks the chain.
2. **Nemotron-3.5-Lightning with `nemotron3_ultra_preserve_thinking` does NOT merge as shipped**, although its `has_extension_property` flag is True and the cookbook's own `_verify_extension_property` helper passes. The cause is a parse-then-re-render round trip bug (section 2.3). With a whitespace trim after parsing (simulated in my script only, nothing patched) it behaves like Qwen preserve: 1 Datum when all turns reason.
3. **An OpenAI-compatible endpoint exists, hosted by Tinker**, serves LoRA checkpoints, supports tool calls and logprobs. Details and gaps in section 3.
4. **The real Archipelago tool block is about 26k tokens** (21 tools, 9 servers), not a few thousand. It rides on every prompt. At the 12-20k-token episode target this is larger than the whole episode (section 4).

## 1. Environment and commands

Scratchpad: `/private/tmp/claude-501/-Users-aaryangoyal-Desktop/83222126-4496-4497-a694-f762c17520fc/scratchpad` (venvs and scripts live there, nothing in the repo).

```
uv venv --python 3.12 venv
uv pip install --python venv/bin/python ~/Desktop/Rl/apex-agents-rl/external/tinker-cookbook pytest   # non-editable
```
Versions: Python 3.12.13, tinker 0.39.2, tinker-cookbook 0.1.dev1+g8bf7dd619, tml-renderers 0.4.2, transformers 5.24.0, tokenizers 0.23.3, torch 2.15.0. Tokenizers (`Qwen/Qwen3.6-35B-A3B`, `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`) downloaded from HF unauthenticated; neither was gated.

Scripts (all in `scratchpad/scripts/`): `prefix_check.py` (main simulation), `prefix_check_fix.py` (same plus a post-parse trim), `prefix_check_real.py` (real Archipelago tool block), `dump_tools.py` and `tool_tokens.py` (section 4), `diag*.py` (divergence debugging).

### Method (what the loop is simulated as)
Per turn k: `ob_k = renderer.build_generation_prompt(H)`. Sampled tokens `ac_k` = `build_supervised_example(H + [A_k])` tokens after `ob_k` (the cookbook's own aligned rendering of a sampled turn). Then **what `EnvFromMessageEnv.step` really does** (`tinker_cookbook/rl/message_env.py`, `step`, near line 200): `renderer.parse_response(ac_k)` gives a message, the tool result is appended, the next prompt is `build_generation_prompt` of the whole parsed history. I built `Transition(ob, ac)` objects and called the real `trajectory_to_data` (`rl/data_processing.py:117`). "Prefix per turn" = is `ob_k + ac_k` a token-prefix of `ob_{k+1}`.

One assumption (UNVERIFIED as model behavior): for a turn with **no reasoning**, a model prefilled with `<think>\n` must emit the close tag next. Qwen: the cookbook's own supervised form gives `"\n</think>\n\n"`; Nemotron: I used `"</think>" + rest` (text fallback in `sample_tokens`). That is the only place I hand-built tokens.

Conversation: system + user, then 6 assistant turns each with one tool call, each followed by a ~40-row CSV tool result. Patterns: `mixed6` = think/none/think/none/none/think; `allthink6`; `nothink6`; plus 16-turn versions. Tool definitions passed via `create_conversation_prefix_with_tools(tools, system_prompt)`, as `harbor_rl` does (`recipes/harbor_rl/harbor_env.py:86`).

## 2. Check 1 results

### 2.1 Main table, 6 turns, small 3-tool block (~460 tokens), first run
Columns: prefix holds per turn k to k+1 (Y/N, 5 transitions) / Datums / actual training tokens (every token of every Datum; this is what Tinker bills) / ideal merged tokens (one Datum) / ratio.

| renderer (flag `has_extension_property`) | pattern | prefix per turn | Datums | actual | merged | ratio |
|---|---|---|---|---|---|---|
| `qwen3_5` (False) | mixed6 | NNNNN | 6 | 20,597 | 6,381 | 3.2x |
| `qwen3_5` | allthink6 | NNNNN | 6 | 20,726 | 6,381 | 3.2x |
| `qwen3_5_disable_thinking` (False) | nothink6 | YYYYY | **1** | 6,337 | 6,337 | 1.0x |
| `qwen3_5_disable_thinking` | any turn with reasoning | renderer refuses (`RendererError`: training reasoning under a no-think prompt) | n/a | | | |
| `qwen3_5_preserve_thinking` (False) | allthink6 | YYYYY | **1** | 6,601 | 6,601 | **1.0x** |
| `qwen3_5_preserve_thinking` | mixed6 | YNYNN | 4 | 17,535 | 6,469 | 2.7x |
| `qwen3_5_preserve_thinking` | nothink6 | NNNNN | 6 | 20,468 | 6,338 | 3.2x |
| `nemotron3_ultra_preserve_thinking` (True) | mixed6 | NNNNN | 6 | 21,849 | 6,717 | 3.3x |
| `nemotron3_ultra_preserve_thinking` | allthink6 | NNNNN | 6 | 22,266 | 6,843 | 3.3x |
| `nemotron3_ultra` (False) | allthink6 | NNNNN | 6 | 22,266 | 6,843 | 3.3x |

`qwen3_5` was also run for Qwen3.6, since `model_info.py:150-151` maps Qwen3.6-27B/35B-A3B to `_QWEN3_5`, whose recommended list is `['qwen3_5','qwen3_5_disable_thinking','qwen3_5_preserve_thinking']` (first item is the recommendation, verified by calling `get_recommended_renderer_names`). So **the Qwen3.6-35B-A3B recommended renderer is `qwen3_5`, which splinters every turn.** The Nemotron-3.5-Lightning recommended list is `['nemotron3_ultra','nemotron3_ultra_disable_thinking','nemotron3_ultra_preserve_thinking']`; its preserved-thinking renderer's registered name is `nemotron3_ultra_preserve_thinking` (`renderers/__init__.py:356`).

Empty versus non-empty visible text before the tool call made no difference for Qwen (checked both).

### 2.2 Realistic setting: the real 21-tool Archipelago block (~26k tokens) in the system prompt
Pattern with empty visible text before the tool call. Training tokens per rollout, and price at Tinker train rates quoted in `D_training.md` (Qwen3.6-35B-A3B $1.177/M, Nemotron-Lightning $0.44/M; arithmetic is mine).

| renderer | pattern | Datums | actual tokens | merged tokens | ratio | Tinker train $ per rollout (actual) |
|---|---|---|---|---|---|---|
| `qwen3_5` | 6 turns | 6 | 176,475 | 32,356 | 5.5x | $0.208 |
| `qwen3_5` | 16 turns | 16 | 564,188 | 44,066 | **12.8x** | $0.664 |
| `qwen3_5_preserve_thinking` | allthink6 | 1 | 32,564 | 32,564 | 1.0x | $0.038 |
| `qwen3_5_preserve_thinking` | allthink16 | 1 | 44,698 | 44,698 | 1.0x | $0.053 |
| `qwen3_5_preserve_thinking` | mixed6 | 4 | 121,451 | 32,444 | 3.7x | $0.143 |
| `qwen3_5_preserve_thinking` | mixed16 | 8 | 288,264 | 44,418 | 6.5x | $0.339 |
| `nemotron3_ultra_preserve_thinking` as shipped | 6 / 16 turns | 6 / 16 | 184k / 589k | 34k / 46k | 5.5x / 12.8x | $0.081 / $0.259 |
| same, plus post-parse trim (simulated) | allthink16 | 1 | 46,386 | 46,386 | 1.0x | $0.020 |
| same, plus post-parse trim | mixed16 | 8 | 299,530 | 46,106 | 6.5x | $0.132 |

Takeaway: because the tool block dominates every prompt, splintering multiplies it (12.8x at 16 turns). The merged cost is the same order for both models; Nemotron is cheaper per token ($0.44/M vs $1.177/M) but only if it merges.

### 2.3 Why the Nemotron flag is True and it still splinters (root cause, verified by diff of token streams)
`scripts/diag2.py`: the sampled turn is `...</think>\n<tool_call>...</tool_call>\n<|im_end|>`. `parse_response` returns content `[thinking, text '', text '\n']`: a stray whitespace-only text part for the newline that precedes `<tool_call>`. Re-rendering that message adds its own newline, giving `</think>\n\n<tool_call>`, so the prefix breaks at that token. Cause: `Nemotron3UltraRenderer._postprocess_parsed_message` only calls the Qwen3.5 version (`renderers/nemotron3.py:510-512`) and strips nothing there. The cookbook helper `_verify_extension_property` (`renderers_test.py:1554`) renders the **intended** message, not the parsed round trip, so it passes. **Use the Datum count from `trajectory_to_data`, not the helper, as the test.** Simulated trim (drop whitespace-only text parts, rstrip last text part) removes this divergence; it is not applied to any file.

Remaining break for both families: a turn whose thinking is empty. Prompt ends `<think>\n`; sampled continues `\n</think>` (Qwen) or `</think>` (Nemotron), while history re-renders `<think>\n\n</think>` / `<think></think>` (different tokens). This is the docstring at `renderers/qwen3_5.py:83-93`. Monitor "fraction of turns with empty reasoning" in training; it controls Datums per trajectory.

UNVERIFIED: real sampled behavior (does the policy ever skip reasoning on agentic turns, and does RL push it that way). The simulation uses tokens the cookbook's renderer itself would emit, not tokens from the live model.

## 3. Check 2: OpenAI-compatible endpoint

### 3.1 Tinker hosted (docs, fetched 2026-11-22, marked Beta)
- https://tinker-docs.thinkingmachines.ai/inference/openai/overview/index.md : "OpenAI-Compatible API (Beta)". Base URL `https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1`, auth with the Tinker API key. `model` can be a base-model id, **your checkpoint path `tinker://.../sampler_weights/000080`** (runs on the base model it was trained on), or `<base id>;<checkpoint path>` to pick a context length. "Fast feedback: sample from a checkpoint as soon as training saves it while the training run keeps going." A separate "production inference" URL is waitlist-only.
- https://tinker-docs.thinkingmachines.ai/inference/openai/chat-completions/index.md :
  - Tool calling: yes. `tools` in the request, `tool` role results, `finish_reason: "tool_calls"`. Needs a chat model. Server parses strictly in the model's format; unparsable output comes back as plain text in `content`. Reasoning comes back separately in `reasoning_content`, and docs say to send it back in later turns. `tool_choice` / `parallel_tool_calls`: leave default; violations return HTTP 422.
  - Logprobs: `logprobs` and `top_logprobs` (0-20) supported on chat completions.
  - Token ids: **not on chat completions**. Only `/completions` has `return_token_ids` (returns `token_ids` and `prompt_token_ids`) plus `logprobs`; there you send token IDs as `prompt`.
  - Multi-part replies (reasoning, text, more reasoning) are joined per kind, so exact sampled tokens need `/completions`.
  - No structured output; `seed`, `top_k`, `top_p`, `temperature`, `stop` supported.
- Anthropic-compatible variant also documented: https://tinker-docs.thinkingmachines.ai/inference/anthropic/index.md (not read in detail).
- UNVERIFIED: which renderer the hosted server uses to render `messages` for Qwen3.6 (docs say "the server renders messages", not which); price of OAI-path sampling (assumed same sample rate; not stated in what I read); rate limits; whether `thinking`/`preserve` behavior matches the cookbook renderers.

### 3.2 Local proxy in the cookbook: `tinker_cookbook/capture/proxy/`
- `capture/proxy/README.md`: Anthropic- and OpenAI-compatible chat proxy; `POST /v1/chat/completions` and `/v1/messages`, plus a capture-address prefix `/r/<key>/<value>/...`. Renders chat to tokens with a cookbook renderer, samples via `SamplingClient.sample`, decodes back. Run with `python -m tinker_cookbook.capture.proxy.serve --port 7462 --base-model ... [--model-path tinker://...] [--renderer-name ...]` (`serve.py:78-100`).
- Tool calling: supported through the renderer's `create_conversation_prefix_with_tools`; `tool_calls` and `tool` messages converted (`app.py:266-470`, OpenAI parse; response `_handle_openai` at `app.py:878`). Forced `tool_choice` rejected. `tool_choice: none` enforced.
- Logprobs in the API response: **rejected with 400** (`app.py:49-50`, `_UNSUPPORTED_OPENAI_KEYS` includes `logprobs`, `top_logprobs`). Instead, **prompt tokens, sampled tokens and logprobs are captured to a local store** via SDK instrumentation (`capture/README.md:3-6`, `capture/exporter.py`). So a harness calling the proxy gets chat responses, and you get token IDs and logprobs out of band, addressed by run/traj.
- Thinking: README says `thinking` is accepted and ignored and the proxy "never produces thinking blocks"; Qwen-style `<think>` text may surface inside `content`. For a harness that echoes assistant turns back, that means reasoning is not preserved as a separate field, which interacts with the preserve-thinking prefix behavior above. UNVERIFIED how this plays with `qwen3_5_preserve_thinking`.
- No token-by-token streaming (single-delta SSE).

### 3.3 Harbor `TinkerLLM` (`external/harbor/src/harbor/llms/tinker.py`)
Not an HTTP endpoint. It is an in-process `BaseLLM` for Terminus 2 using `llm_backend="tinker"`. It builds prompts with a cookbook renderer (`:228-229`, `build_generation_prompt`), samples with `SamplingClient.sample` (`:249-255`), takes `model_path=` for a `tinker://` checkpoint (`:63`, `:157-166`), and, if `collect_rollout_details` (default True), returns `prompt_token_ids`, `completion_token_ids` and `logprobs` (`:312-318`).
- Tool calling: **no.** `call()` takes `prompt` + `message_history` and only passes role/content/reasoning (`:200-211`); no `tools`, no tool-call parsing. It suits Terminus-2 (JSON in text), not MCP tool calls.
- Context limit defaults to 32,000 (`:56`) unless overridden.

### 3.4 Archipelago loop agent via LiteLLM
`agents/runner/agents/loop_agent/main.py` imports `litellm` (`:15-18`, MCP tool loading via `load_mcp_tools` / `call_openai_tool`) and reads `reasoning_content` from responses (`:184`, `:521`); `agents/runner/utils/llm.py` wraps `acompletion` with per-call routing. Pointing it at an OpenAI-compatible base URL is a standard LiteLLM `openai/<model>` + `api_base` setting. UNVERIFIED: I did not run it; the loop agent has gateway/proxy routing logic (`llm.py:194-208`) that I did not trace.

### 3.5 Answer
Yes, a LoRA checkpoint can be served for an external harness: hosted Tinker OAI endpoint (tool calls yes, logprobs yes on chat, token ids only on `/completions`), or the local capture proxy (tool calls yes, token ids and logprobs captured to a store, logprobs refused in the API response). Neither is the training path: training still needs cookbook-side token-exact rollouts; the endpoint serves harness-transfer eval.

## 4. Check 3: tool-schema size

Method: imported each Archipelago server's `main.py` (`external/archipelago/mcp_servers/*/mcp_servers/*/main.py`) in a scratch venv (fastmcp 3.3.1), called `mcp.list_tools()` after the servers' own schema flattening, saved to `scratchpad/tools_dump/*.json`, then rendered through `create_conversation_prefix_with_tools` and diffed token counts against an empty tool list. Note: the servers use "meta tools" (one tool per server with an `action` union, plus a `*_schema` helper), so **the 9 servers expose only 21 tools in total, not 40**; their schemas are large.

| server | tools | Qwen tokenizer tokens |
|---|---|---|
| spreadsheets (`sheets`, `sheets_schema`) | 2 | 10,505 |
| presentations | 2 | 4,526 |
| documents | 2 | 3,871 |
| filesystem (6 plain tools) | 6 | 2,327 |
| pdfs | 2 | 2,137 |
| mail | 2 | 1,591 |
| calendar | 2 | 1,312 |
| chat | 2 | 950 |
| code (`code_exec`) | 1 | 721 |
| **all nine** | **21** | **26,364** (1,255 per tool average) |

Nemotron tokenizer: 27,456. Without the `*_schema` helper tools: 25,461 (Qwen), so the helpers are not the cost; the `request` union in each main tool is. A five-server subset (filesystem, spreadsheets, documents, pdfs, code): 13 tools, 18,773. HF-template style wrapping adds nothing material (26,376). A "40 tools" figure by scaling average tokens per tool would be ~50k, but that is not what this tool set is; treat it as a rough extrapolation only.

UNVERIFIED: which servers the APEX world actually mounts per task (I assumed all nine), and whether the gateway adds or renames tools (e.g. server-prefixed names). Archipelago's own agent may send schemas in a different format than the cookbook's JSON lines; the token count would shift modestly, not by multiples.

Implication: a 12-20k-token episode budget cannot fit a 26k tool block; at 64K context the tool block is 40% of the window. Under splintering the block repeats in every Datum (section 2.2).

## 5. Recommendation (model and renderer decision)

1. **Do not use the default `qwen3_5` renderer for multi-turn training.** It splinters every turn (5.5x at 6 turns, 12.8x at 16 with the real tool block).
2. **First choice: Qwen3.6-35B-A3B (or Qwen3.5-9B) with `qwen3_5_preserve_thinking`.** It merges to one Datum when every turn has non-empty reasoning, with no code change. Track Datums per trajectory in the first smoke run; if the model often skips reasoning, cost reverts toward the 4-6x rows.
3. **Nemotron-3.5-Lightning is not currently the safe merge choice.** The flag and the cookbook helper are both misleading; it needs a one-line change to the parsed message (trim whitespace-only text parts) to match what Qwen preserve already does. Cheaper per token ($0.44/M) only once that is done and verified in a real run. Not worth switching models for before the baseline.
4. Because merged vs splintered swings 1.0x to 12.8x, treat "Datums per trajectory" as a metric to log from step 0, and rerun this check with real sampled turns from the first paid smoke run (that is the only way to retire the UNVERIFIED assumption about empty-reasoning turns).
5. Resolve the tool block before the cost model: 26k tokens per prompt changes the episode size assumption in `_spine.md` fact 3.

Nothing in the repo was modified except this report. Build artifacts that a pip install briefly created in `external/archipelago/.../filesystem/packages/` and `__pycache__` files created by imports were deleted; only directory mtimes changed.
