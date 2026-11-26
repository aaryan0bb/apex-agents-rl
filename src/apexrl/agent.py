"""One attempt of the agent on one task: what it is told, the limits, and the loop.

This file holds the loop for an OpenAI-compatible model (stage 1a: GLM 5.3 Flash via Sarvam, standing in for
our policy). From stage 1b, Tinker attempts run in the tinker-cookbook's AgentToolMessageEnv with the SAME
prompt, tools and limits (DECISIONS #22, #25), so whatever 1a teaches us about the harness carries over.

End of an attempt, and what it scores (DECISIONS #21):
  submitted          the model called submit_answer        -> graded
  text_reply         the model answered without any tool   -> that text is graded
  max_turns / context_overflow / reply_truncated / parse_errors / attempt_timeout
                     no answer                              -> reward 0, no judge call
  an exception (model API or world failed)                  -> infra error: attempt dropped, never a 0 (#19)
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass

import httpx

from apexrl.tools import ToolInput, make_tools


@dataclass(frozen=True)
class Limits:
    max_turns: int = 30                 # model replies per attempt (20 -> 30 after stage 1a)
    context_tokens: int = 62_000        # whole conversation
    nudge_at: float = 0.80              # one wrap-up notice at 80% of the context
    reply_tokens: int = 8_192           # per reply, thinking included
    parse_repairs: int = 2              # malformed tool calls forgiven before the attempt ends
    attempt_seconds: int = 1_200        # wall clock


SYSTEM_PROMPT = """\
You are an analyst working on a company's computer. Complete the task using the tools provided, in at most \
{max_turns} steps. You cannot talk to the user during the task.

Where the company's information lives (read it, never change it: do not create, edit, send or delete anything):
- Documents: /filesystem (spreadsheets, Word documents, PDFs, slide decks, text files). Start by listing it.
- Email: /.apps_data/mail/Mail/*.mbox (list it for the exact file name; Python's `mailbox` module reads it).
- Calendar: /.apps_data/calendar/Calendar/*.ics (plain text, one BEGIN:VEVENT block per event).
- Chat: /.apps_data/chat/Google Chat/Groups/<space or DM>/messages.json, people in .../Users/<user>/user_info.json.
Some of these may be empty for a given company. Many folder and file names contain spaces: quote paths in bash, \
or use Python's `glob`. For long PDFs, `pdftotext -layout file.pdf -` is much faster than pypdf when available.

`bash` and `python` run on that computer; its Python has pandas, openpyxl, python-docx, pypdf and python-pptx. \
There is no internet.

When you are done, call `submit_answer` once. Its `answer` IS your final answer and the only thing graded: \
include every value, name and conclusion the task asks for, give exactly one answer per item asked (no \
alternatives or ranges unless asked), and state units."""

NUDGE = ("Note from the system: about 80% of your context budget is used. Stop exploring and call "
         "submit_answer with your best complete answer within the next step or two.")


def initial_messages(instruction: str, limits: Limits) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT.format(max_turns=limits.max_turns)},
            {"role": "user", "content": instruction.strip()}]


async def _chat(http: httpx.AsyncClient, url: str, key: str, body: dict, tries: int = 4) -> tuple[dict, float]:
    """One model call. Retries rate limits, server errors and timeouts; any other 4xx is our bug: raise."""
    for i in range(tries):
        t0 = time.time()
        try:
            r = await http.post(url, json=body, headers={"Authorization": f"Bearer {key}"})
            if r.status_code == 429 or r.status_code >= 500:
                raise httpx.HTTPStatusError(f"HTTP {r.status_code}: {r.text[:200]}", request=r.request, response=r)
            if r.status_code >= 400:
                raise RuntimeError(f"model API HTTP {r.status_code}: {r.text[:300]}")
            return r.json(), round(time.time() - t0, 2)
        except (httpx.HTTPError, json.JSONDecodeError):
            if i == tries - 1:
                raise
            await asyncio.sleep(3 * 2 ** i)
    raise AssertionError("unreachable")


async def run_openai_attempt(world, instruction: str, *, model: str, base_url: str, api_key: str,
                             limits: Limits = Limits(), temperature: float = 1.0) -> dict:
    """Run one attempt to its end. Returns the record (answer, end_reason, per-turn stats, full messages)."""
    tools, submit = make_tools(world)
    by_name = {t.name: t for t in tools}
    specs = [{"type": "function", "function": t.to_spec()} for t in tools]
    msgs = initial_messages(instruction, limits)
    rec = {"model": model, "limits": asdict(limits), "temperature": temperature, "answer": "", "end_reason": "",
           "turns": [], "nudged": False, "parse_errors": 0, "prompt_tokens": 0, "completion_tokens": 0,
           "cached_tokens": 0}
    url = base_url.rstrip("/") + "/chat/completions"
    t0 = time.time()
    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=20.0)) as http:
        for turn in range(1, limits.max_turns + 1):
            if time.time() - t0 > limits.attempt_seconds:
                rec["end_reason"] = "attempt_timeout"
                break
            body = {"model": model, "messages": msgs, "tools": specs, "max_tokens": limits.reply_tokens,
                    "temperature": temperature}
            resp, model_secs = await _chat(http, url, api_key, body)
            choice, usage = resp["choices"][0], resp.get("usage") or {}
            m = choice["message"]
            context = usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
            rec["prompt_tokens"] += usage.get("prompt_tokens", 0)
            rec["completion_tokens"] += usage.get("completion_tokens", 0)
            rec["cached_tokens"] += (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            calls = m.get("tool_calls") or []
            assistant = {"role": "assistant", "content": m.get("content") or ""}
            if calls:
                assistant["tool_calls"] = calls
            msgs.append(assistant)
            log = {"turn": turn, "model_secs": model_secs, "context_tokens": context,
                   "finish": choice.get("finish_reason"), "calls": []}
            rec["turns"].append(log)

            if choice.get("finish_reason") == "length":
                rec["end_reason"] = "reply_truncated"
                break
            if not calls:
                rec["answer"], rec["end_reason"] = (m.get("content") or "").strip(), "text_reply"
                break

            added_chars = 0
            for tc in calls:
                name = tc["function"]["name"]
                try:
                    args = json.loads(tc["function"].get("arguments") or "{}")
                    if not isinstance(args, dict):
                        raise ValueError("arguments must be a JSON object")
                except ValueError as e:
                    rec["parse_errors"] += 1
                    text, stats = (f"Error: the arguments for `{name}` were not a valid JSON object ({e}). "
                                   "Send the call again."), {"parse_error": 1.0}
                    should_stop = False
                else:
                    tool = by_name.get(name)
                    if tool is None:
                        text, stats, should_stop = (f"Error: there is no tool named `{name}`. Available: "
                                                    f"{', '.join(by_name)}."), {"tool_error": 1.0}, False
                    else:
                        res = await tool.run(ToolInput(arguments=args, call_id=tc.get("id")))
                        text, stats, should_stop = res.messages[0]["content"], res.metrics, res.should_stop
                msgs.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": text})
                added_chars += len(text)
                log["calls"].append({"tool": name, "chars": len(text), **stats})
                if should_stop:
                    break

            if submit.answer is not None:
                rec["answer"], rec["end_reason"] = submit.answer, "submitted"
                break
            if rec["parse_errors"] > limits.parse_repairs:
                rec["end_reason"] = "parse_errors"
                break
            next_context = context + added_chars / 3.5     # rough tokens for the tool output just added
            if next_context >= limits.context_tokens:
                rec["end_reason"] = "context_overflow"
                break
            if not rec["nudged"] and next_context >= limits.nudge_at * limits.context_tokens:
                msgs.append({"role": "user", "content": NUDGE})
                rec["nudged"] = True
        else:
            rec["end_reason"] = "max_turns"
    rec["n_turns"] = len(rec["turns"])
    rec["secs"] = round(time.time() - t0, 1)
    rec["messages"] = msgs
    return rec
