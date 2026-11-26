"""The agent's three tools (DECISIONS #23): `bash`, `python`, `submit_answer`.

`bash` and `python` run inside the agent's own world as direct commands (~1 s each), working directory
/filesystem, 60 s timeout, output capped at 16,000 characters (DECISIONS #25).

The classes follow the tinker-cookbook Tool protocol by shape (name, description, parameters_schema,
to_spec(), async run(input) -> result with .messages / .should_stop), so the same objects plug into the
cookbook's AgentToolMessageEnv for Tinker (stage 1b on) and into our OpenAI-API loop (stage 1a) without
importing the cookbook.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

TOOL_RESULT_CHARS = 16_000      # what the model sees, at most, per call
TOOL_TIMEOUT_S = 60
READ_CAP_BYTES = 200_000        # read back from the world before truncating (stops runaway prints)
MAX_INPUT_CHARS = 100_000       # a command/program travels as one environment variable (Linux caps it at 128 KB)
BASE_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"


@dataclass
class ToolInput:                # same fields as tinker_cookbook.tool_use.types.ToolInput
    arguments: dict
    call_id: str | None = None


@dataclass
class ToolResult:               # same fields as tinker_cookbook.tool_use.types.ToolResult
    messages: list[dict]
    should_stop: bool = False
    metrics: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)


def truncate(text: str, limit: int = TOOL_RESULT_CHARS) -> str:
    """Keep the head and the tail (errors usually print last), say how much was cut and how to avoid it."""
    if len(text) <= limit:
        return text
    head = int(limit * 0.75)
    return (text[:head] + f"\n[... {len(text) - limit:,} characters omitted. Print less: filter, slice or "
            f"summarise the data first ...]\n" + text[-(limit - head):])


def _result(text: str, call_id: str | None, name: str, should_stop: bool = False, **metrics: float) -> ToolResult:
    return ToolResult(messages=[{"role": "tool", "content": text, "tool_call_id": call_id or "", "name": name}],
                      should_stop=should_stop, metrics=metrics)


class _WorldTool:
    name: str
    description: str
    parameters_schema: dict
    arg: str                    # the single string argument

    def __init__(self, world):
        self.world = world

    def to_spec(self) -> dict:
        return {"name": self.name, "description": self.description, "parameters": self.parameters_schema}

    async def run(self, input: ToolInput) -> ToolResult:
        value = input.arguments.get(self.arg)
        if not isinstance(value, str) or not value.strip():
            return _result(f"Error: `{self.arg}` must be a non-empty string.", input.call_id, self.name, tool_error=1.0)
        if len(value) > MAX_INPUT_CHARS:
            return _result(f"Error: `{self.arg}` is longer than {MAX_INPUT_CHARS:,} characters; split the work.",
                           input.call_id, self.name, tool_error=1.0)
        env = {"APEX_INPUT": value, "APEX_PY": self.world.python,
               "PATH": f"{Path(self.world.python).parent}:{BASE_PATH}"}   # so `python3` in bash has the libraries
        # The command travels as an environment variable, so nothing in it is ever re-parsed by our shell.
        script = (f'timeout {TOOL_TIMEOUT_S} {self.runner} 2>&1 | head -c {READ_CAP_BYTES}; '
                  'exit ${PIPESTATUS[0]}')
        out, code, secs = await self.world.run(["bash", "-c", script], env=env, workdir="/filesystem",
                                               timeout_s=TOOL_TIMEOUT_S + 30)
        out = out if out.strip() else "(no output)"
        if len(out.encode("utf-8", "replace")) >= READ_CAP_BYTES - 16:
            out += f"\n[output passed {READ_CAP_BYTES:,} bytes; the program was stopped there. Print less.]"
        if "BrokenPipeError" in out or "Broken pipe" in out:
            out += ("\n[note: 'Broken pipe' only means a pipe such as `| head` stopped reading early; "
                    "the program's work did not fail because of it]")
        if code == 124:
            out += f"\n[timed out after {TOOL_TIMEOUT_S} s]"
        elif code != 0:
            out += f"\n[exit code {code}]"
        return _result(truncate(out), input.call_id, self.name, tool_secs=secs, tool_error=float(code != 0))


class Bash(_WorldTool):
    name = "bash"
    arg = "command"
    runner = 'bash -c "$APEX_INPUT"'
    description = ("Run a bash command on the company's computer (working directory /filesystem). "
                   "`python3` here has pandas, openpyxl, python-docx, pypdf and python-pptx. No internet. "
                   f"Output over {TOOL_RESULT_CHARS:,} characters is cut: check sizes first (wc, head, ls -lh) "
                   "and print only the part you need.")
    parameters_schema = {"type": "object", "required": ["command"],
                         "properties": {"command": {"type": "string", "description": "The bash command to run."}}}


class Python(_WorldTool):
    name = "python"
    arg = "code"
    runner = '"$APEX_PY" -c "$APEX_INPUT"'
    description = ("Run a Python 3 program on the company's computer (working directory /filesystem) and return "
                   "what it prints. Available: pandas, openpyxl, python-docx (import docx), pypdf, python-pptx "
                   "(import pptx) and the standard library (mailbox, json, csv, re, ...). Each call is a fresh "
                   f"process. Output over {TOOL_RESULT_CHARS:,} characters is cut: print shapes, column names, "
                   "slices or filtered rows, not whole files.")
    parameters_schema = {"type": "object", "required": ["code"],
                         "properties": {"code": {"type": "string", "description": "Python source; print() what you need."}}}


class SubmitAnswer:
    name = "submit_answer"
    description = ("Submit your final answer and end the task. The `answer` text IS your final answer and the only "
                   "thing that is graded: put the complete answer in it. Text outside this call is not graded.")
    parameters_schema = {"type": "object", "required": ["answer"],
                         "properties": {"answer": {"type": "string", "description": "Your complete final answer."}}}

    def __init__(self):
        self.answer: str | None = None

    def to_spec(self) -> dict:
        return {"name": self.name, "description": self.description, "parameters": self.parameters_schema}

    async def run(self, input: ToolInput) -> ToolResult:
        answer = input.arguments.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            return _result("Error: `answer` must be a non-empty string.", input.call_id, self.name, tool_error=1.0)
        self.answer = answer.strip()
        return _result("Answer submitted.", input.call_id, self.name, should_stop=True)


def make_tools(world) -> tuple[list, SubmitAnswer]:
    """Fresh tool objects for one attempt. The SubmitAnswer object holds the final answer once submitted."""
    submit = SubmitAnswer()
    return [Bash(world), Python(world), submit], submit
