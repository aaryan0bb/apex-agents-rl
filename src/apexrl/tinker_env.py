"""Our attempt, played by the policy on Tinker through the tinker-cookbook (stage 1b onwards).

Same world, tools, prompt and limits as the stand-in loop (agent.py). The difference is the token level: the
cookbook renders the conversation into Nemotron's chat format, Tinker samples tokens, the renderer parses them
back into a message, and every sampled token is kept with its log-probability, which is what training needs.

Pieces:
  NemotronPreserveTrim  Nemotron's keep-past-thinking renderer plus a one-step fix for a parse bug that would
                        otherwise split each attempt into many training examples (reports/E_free_checks.md §2.3)
  ApexEnv               the cookbook's EnvFromMessageEnv, made append-only at the token level (each next prompt =
                        previous prompt + the exact sampled reply + only the new messages' tokens), plus our
                        one-time wrap-up nudge at 80% of the context
  make_env(...)         world + tools + grading -> a single-use cookbook Env
  play_attempt(...)     one whole attempt: boot the world, play, grade, close; returns (record, trajectory)
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Awaitable, Callable

import tinker
from tinker_cookbook.completers import TinkerTokenCompleter, TokenCompleter
from tinker_cookbook.renderers.base import get_text_content
from tinker_cookbook.renderers.nemotron3 import Nemotron3UltraPreserveThinkingRenderer
from tinker_cookbook.rl import types
from tinker_cookbook.rl.data_processing import _flatten_chunks
from tinker_cookbook.rl.message_env import EnvFromMessageEnv
from tinker_cookbook.rl.rollout_limits import ParseErrorPolicy
from tinker_cookbook.rl.rollouts import do_single_rollout
from tinker_cookbook.tool_use.agent_tool_message_env import AgentToolMessageEnv

from apexrl.agent import NUDGE, SYSTEM_PROMPT, Limits
from apexrl.tools import make_tools
from apexrl.world import DATA, World

MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"   # Hugging Face id: tokenizer, and Tinker's base model
CONTEXT_WINDOW = 65_536                                         # the model's hard limit on Tinker


class NemotronPreserveTrim(Nemotron3UltraPreserveThinkingRenderer):
    """Keep past <think> blocks (so turn N+1's prompt extends turn N's tokens exactly), and after parsing a reply,
    drop whitespace-only text pieces and right-strip the last one.

    Why: Nemotron writes `</think>\\n<tool_call>`. The stock parser keeps that `\\n` as a separate empty-looking text
    piece; re-rendering the message adds its own newline, so history reads `</think>\\n\\n<tool_call>`, which no
    longer matches what was sampled. The cookbook then starts a new training example at every turn (3-13x the
    training tokens). The trim makes the re-rendered history match the sampled tokens again."""

    def _postprocess_parsed_message(self, message) -> None:
        super()._postprocess_parsed_message(message)
        content = message.get("content")
        if isinstance(content, list):
            kept = [p for p in content if not (p.get("type") == "text" and not p.get("text", "").strip())]
            texts = [p for p in kept if p.get("type") == "text"]
            if texts:
                texts[-1]["text"] = texts[-1]["text"].rstrip()
            message["content"] = kept


class ApexEnv(EnvFromMessageEnv):
    """The cookbook's message->token adapter, made APPEND-ONLY at the token level, plus DECISIONS #25's nudge.

    The cookbook rebuilds every prompt from parsed messages. Any difference between how the model wrote a reply and
    how the renderer re-writes it (stage 2: whitespace around tool arguments) changes the history, so the trainer
    no longer sees the tokens the sampler saw and the attempt splits into several training examples. Here the next
    prompt is instead: previous prompt + the sampled reply token for token + the tokens of ONLY the messages added
    since (tool results, nudge, parse-retry note), cut from the cookbook's own render of the full conversation.
    If that render ever looks unexpected, we fall back to it and count `append_only_fallback`."""

    def __init__(self, *args, nudge_tokens: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.nudge_tokens = nudge_tokens
        self.nudged = False
        self.fallbacks = 0
        self._ob: list[int] | None = None                   # the exact prompt tokens of the current turn
        self._stop = next(t for t in self.renderer.get_stop_sequences() if isinstance(t, int))

    async def initial_observation(self):
        result = await super().initial_observation()
        if not isinstance(result, types.InitialObservationOverflow):
            self._ob = list(_flatten_chunks(result[0].chunks))
        return result

    async def step(self, action, *, extra=None):
        before = await self._render_in_thread(list(self.message_env.history))   # this turn's prompt, re-rendered
        result = await super().step(action, extra=extra)
        if result.episode_done:
            return result
        if not self.nudged and result.next_observation.length >= self.nudge_tokens:
            self.nudged = True
            messages = await self.message_env.add_messages([{"role": "user", "content": NUDGE}])
            result = replace(result, next_observation=await self._render_in_thread(messages),
                             metrics={**result.metrics, "nudged": 1.0})
        full = list(_flatten_chunks(result.next_observation.chunks))   # cookbook's re-render of everything
        head = list(_flatten_chunks(before.chunks))
        sampled = list(action)
        ok = (self._ob is not None and full[:len(head)] == head and self._stop in full[len(head):]
              and sampled and sampled[-1] == self._stop and all(isinstance(t, int) for t in full))
        if not ok:                                           # unexpected shape: keep the cookbook's render
            self.fallbacks += 1
            self._ob = full
            return replace(result, metrics={**result.metrics, "append_only_fallback": 1.0})
        end_of_reply = full.index(self._stop, len(head))     # end of the RE-RENDERED reply; what follows is new
        self._ob = self._ob + sampled + full[end_of_reply + 1:]
        if self._exceeds_context_limit(len(self._ob)):
            return types.StepResult(
                reward=self.context_overflow_reward, episode_done=True, next_observation=tinker.ModelInput.empty(),
                next_stop_condition=self._base_stop_condition,
                metrics={**result.metrics, "context_overflow": 1.0,
                         f"{types.STOP_METRIC_PREFIX}{types.StopReason.CONTEXT_OVERFLOW}": 1.0},
                logs=result.logs)
        return replace(result, next_observation=tinker.ModelInput.from_ints(self._ob))


def make_env(world, instruction: str, renderer, grade: Callable[[str], Awaitable[dict]],
             limits: Limits = Limits()):
    """One single-use env for one attempt. `grade(answer)` returns the grading record (reward may be None).
    Returns (env, message_env, grading_log): the message env holds the conversation; grading_log collects
    the grading record so the caller can tell 'graded 0' from 'grading failed' (DECISIONS #19)."""
    tools, submit = make_tools(world)
    specs = [t.to_spec() for t in tools]
    prefix = renderer.create_conversation_prefix_with_tools(
        tools=specs, system_prompt=SYSTEM_PROMPT.format(max_turns=limits.max_turns))
    grading_log: dict = {}

    async def reward_fn(history):
        """Called once when the episode ends by itself (submit, plain-text answer, or out of turns)."""
        answer = submit.answer
        if answer is None and history and history[-1].get("role") == "assistant" and not history[-1].get("tool_calls"):
            answer = get_text_content(history[-1]).strip() or None      # answered in plain text
        if not answer:
            grading_log.update(answer="", reward=0.0, end="no_answer")
            return 0.0, {"submitted": 0.0}
        g = await grade(answer)
        grading_log.update(answer=answer, **g)
        return (g["reward"] if g["reward"] is not None else 0.0), {
            "submitted": float(submit.answer is not None), "grading_error": float(g["reward"] is None)}

    policy = ParseErrorPolicy(max_consecutive=limits.parse_repairs, terminal_reward=0.0)
    message_env = AgentToolMessageEnv(
        tools=tools, initial_messages=prefix + [{"role": "user", "content": instruction.strip()}],
        max_turns=limits.max_turns, reward_fn=reward_fn, failed_parse_reward=0.0,
        terminate_on_parse_error=True, parse_error_policy=policy, tool_execution="sequential")
    env = ApexEnv(renderer, message_env, failed_parse_reward=0.0, terminate_on_parse_error=True,
                  max_trajectory_tokens=limits.context_tokens, max_generation_tokens=limits.reply_tokens,
                  context_overflow_reward=0.0, parse_error_policy=policy,
                  nudge_tokens=int(limits.nudge_at * limits.context_tokens))
    return env, message_env, grading_log


class TimedSampler(TokenCompleter):
    """The cookbook's Tinker sampler (temperature 1.0, DECISIONS #35), plus a log of every call: prompt length,
    sampled tokens, prompt tokens billed as prefix-cache hits, seconds."""

    def __init__(self, sampling_client: tinker.SamplingClient, limits: Limits):
        self.inner = TinkerTokenCompleter(sampling_client, max_tokens=limits.reply_tokens, temperature=1.0,
                                          context_window=CONTEXT_WINDOW)
        self.calls: list[dict] = []

    async def __call__(self, model_input, stop, **kw):
        t0 = time.time()
        r = await self.inner(model_input, stop, **kw)
        self.calls.append({"prompt": model_input.length, "sampled": len(r.tokens),
                           "cached": r.prompt_cache_hit_tokens, "secs": round(time.time() - t0, 1)})
        return r


async def play_attempt(slug: str, idx: int, sampling_client: tinker.SamplingClient, renderer,
                       grade: Callable[[str], Awaitable[dict]], app, limits: Limits = Limits()):
    """One attempt by the policy behind `sampling_client`: boot the task's world, play, grade, close the world.

    Returns (record, trajectory); the trajectory is None if the attempt hit an infrastructure error.
    record["train_reward"] is the reward training uses:
      a graded answer                                    -> the grader's reward
      no answer (out of turns, context full, reply cap,
        repeated parse errors: reward_fn never graded)   -> 0.0, and it is trained on (DECISIONS #21)
      grading failed twice, or an infrastructure error   -> None: no gradient, left out of the group mean (#19)
    """
    rec: dict = {"slug": slug, "idx": idx, "error": None, "train_reward": None}
    world, sampler, t0, traj = World(slug), TimedSampler(sampling_client, limits), time.time(), None
    try:
        await world.start(app)
        rec["boot_s"] = world.timings.get("ready_s")
        instruction = Path(f"{DATA}/{slug}/instruction.md").read_text()

        async def grade_twice(answer: str) -> dict:           # #19: retry a failed grading once
            g: dict = {}
            for _ in range(2):
                try:
                    g = await grade(answer)
                except Exception as e:                         # e.g. the grader function itself timed out
                    g = {"reward": None, "criteria": [], "error": f"{type(e).__name__}: {e}"[:300]}
                if g.get("reward") is not None:
                    break
            return g

        env, menv, glog = make_env(world, instruction, renderer, grade_twice, limits)
        traj = await do_single_rollout(sampler, env)
        if not glog:                                           # ended on a limit: never graded
            rec["train_reward"] = 0.0
        elif glog.get("reward") is not None:                   # graded (or "no answer" = 0.0)
            rec["train_reward"] = float(glog["reward"])
        history = menv.history
        thinking = [sum(len(p.get("thinking", "")) for p in (m.get("content") or []) if isinstance(p, dict)
                        and p.get("type") == "thinking") for m in history if m.get("role") == "assistant"]
        rec.update({
            "turns": len(traj.transitions), "stop_reason": str(traj.stop_reason),
            "reward": glog.get("reward"), "grading_error": glog.get("error"), "answer": glog.get("answer", ""),
            "criteria": glog.get("criteria", []), "nudged": env.nudged, "append_only_fallbacks": env.fallbacks,
            "thinking_chars_per_turn": thinking, "empty_thinking_turns": sum(1 for x in thinking if x == 0),
            "sampler_calls": sampler.calls,
            "reply_cap_hits": sum(c["sampled"] >= limits.reply_tokens for c in sampler.calls),
            "tool_calls": sum(len(m.get("tool_calls") or []) for m in history if m.get("role") == "assistant"),
            "metrics": {k: v for tr in traj.transitions for k, v in (tr.metrics or {}).items()},
            "messages": json.loads(json.dumps(history, default=str)),
        })
    except Exception as e:
        rec["error"], traj = f"{type(e).__name__}: {e}"[:800], None
    finally:
        await world.close()
    rec["secs"] = round(time.time() - t0, 1)
    return rec, traj
