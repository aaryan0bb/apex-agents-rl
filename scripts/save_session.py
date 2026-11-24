#!/usr/bin/env python3
"""Save Claude Code session transcripts for this repo into sessions/.

Two outputs per session:
  sessions/raw/<session-id>.jsonl   exact copy of Claude Code's transcript (+ <session-id>/ side folder:
                                    subagent transcripts, large tool outputs). Unredacted. Never read whole.
  sessions/<date>_<id8>.md          readable digest: your messages, Claude's chat replies, one line per
                                    tool call, failed tool calls, compaction summaries. Keys redacted.
  sessions/INDEX.md                 one row per saved session, newest first.

How it runs:
  - Hook mode (stdin JSON from Claude Code's Stop / SessionEnd hooks, set in ~/.claude/settings.json):
    saves the session if its cwd is inside this repo, or if it was saved before (once claimed, a session
    keeps syncing even after it cd's elsewhere). Any other session on the machine is ignored.
  - Manual mode: python3 scripts/save_session.py <transcript.jsonl> [...]   claims and saves those sessions.

Stdlib only; runs on the macOS system python3 (3.9).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "sessions"
RAW = OUT / "raw"

USER_MAX = 8000       # chars kept per user message (long pastes are cut)
PEER_MAX = 400        # teammate messages / task notifications
ERR_MAX = 200         # failed tool-call output

NOISE = re.compile(
    r"<system-reminder>.*?</system-reminder>"
    r"|<local-command-stdout>.*?</local-command-stdout>"
    r"|<local-command-caveat>.*?</local-command-caveat>"
    r"|<command-message>.*?</command-message>"
    r"|<command-args>\s*</command-args>",
    re.DOTALL,
)
KEY_SHAPES = re.compile(
    r"\b(sk_[A-Za-z0-9]{16,}|sk-[A-Za-z0-9_-]{20,}|tml-[A-Za-z0-9_-]{16,}|ak-[A-Za-z0-9]{12,}"
    r"|as-[A-Za-z0-9]{12,}|hf_[A-Za-z0-9]{20,})"
)


# ---------------------------------------------------------------- redaction
def _env_secrets() -> list[tuple[str, str]]:
    """Exact key values from .env (names ending in KEY/TOKEN/SECRET), longest first."""
    pairs = []
    env = REPO / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            m = re.match(r"\s*([A-Z0-9_]+)\s*=\s*['\"]?([^'\"\s#]+)", line)
            if m and re.search(r"(KEY|TOKEN|SECRET)", m.group(1)) and len(m.group(2)) >= 8:
                pairs.append((m.group(2), m.group(1)))
    return sorted(pairs, key=lambda p: -len(p[0]))


SECRETS = _env_secrets()


def redact(s: str) -> str:
    for value, name in SECRETS:
        s = s.replace(value, f"[REDACTED:{name}]")
    return KEY_SHAPES.sub("[REDACTED]", s)


# ---------------------------------------------------------------- copying
def _sync(src: Path, dst: Path) -> None:
    """Copy src -> dst only if size or mtime changed (cheap to call every turn)."""
    try:
        s = src.stat()
        if dst.exists():
            d = dst.stat()
            if d.st_size == s.st_size and int(d.st_mtime) == int(s.st_mtime):
                return
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    except OSError:
        pass


def copy_raw(transcript: Path, sid: str) -> None:
    _sync(transcript, RAW / f"{sid}.jsonl")
    side = transcript.with_suffix("")  # <session-id>/ folder next to the .jsonl
    if side.is_dir():
        for f in side.rglob("*"):
            if f.is_file():
                _sync(f, RAW / sid / f.relative_to(side))


# ---------------------------------------------------------------- digest
def _when(ts: str) -> str:
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone().strftime("%Y-%m-%d %H:%M")
    except (ValueError, AttributeError):
        return "?"


def _cut(s: str, n: int) -> str:
    s = s.strip()
    return s if len(s) <= n else s[:n].rstrip() + f" …[+{len(s) - n} chars]"


def _tool_line(name: str, inp: dict) -> str:
    if name == "Bash":
        what = inp.get("description") or inp.get("command", "")[:100]
    elif name in ("Read", "Write", "Edit", "NotebookEdit"):
        what = str(inp.get("file_path", "")).replace(str(REPO) + "/", "")
    elif name == "Agent":
        what = inp.get("description", "")
    elif name == "Skill":
        what = inp.get("skill", "")
    elif name in ("WebFetch", "mcp__fetch__fetch"):
        what = inp.get("url", "")
    elif name == "SendMessage":
        what = "to " + str(inp.get("to", ""))
    else:
        what = json.dumps(inp, ensure_ascii=False)[:100]
    return f"- `{name}` {' '.join(str(what).split())}"


def _user_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    return ""


def build_digest(transcript: Path, sid: str) -> tuple[str, dict]:
    out: list[str] = []
    meta = {"sid": sid, "start": None, "end": None, "title": "", "n_user": 0, "last_ask": ""}
    tools: list[str] = []

    def flush_tools():
        if tools:
            out.append("\n".join(tools))
            tools.clear()

    with open(transcript, encoding="utf-8") as f:
        for line in f:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = e.get("type")
            if t == "ai-title":
                meta["title"] = e.get("aiTitle", "") or meta["title"]
                continue
            if t not in ("user", "assistant") or e.get("isSidechain"):
                continue
            ts = e.get("timestamp", "")
            if ts:
                meta["start"] = meta["start"] or ts
                meta["end"] = ts
            content = (e.get("message") or {}).get("content")

            if t == "assistant":
                for b in content if isinstance(content, list) else []:
                    if b.get("type") == "text" and b.get("text", "").strip():
                        flush_tools()
                        out.append(f"**Claude:**\n\n{b['text'].strip()}")
                    elif b.get("type") == "tool_use":
                        tools.append(_tool_line(b.get("name", "?"), b.get("input") or {}))
                continue

            # --- user-role entries
            if e.get("isCompactSummary"):
                flush_tools()
                out.append(f"### {_when(ts)} · Compaction summary (written by Claude when context was compacted)\n\n"
                           f"{_user_text(content).strip()}")
                continue
            if e.get("isMeta"):
                continue
            if isinstance(content, list) and any(b.get("type") == "tool_result" for b in content if isinstance(b, dict)):
                for b in content:
                    if b.get("type") == "tool_result" and b.get("is_error"):
                        body = b.get("content")
                        body = body if isinstance(body, str) else _user_text(body)
                        tools.append(f"  - ✗ failed: {_cut(' '.join(body.split()), ERR_MAX)}")
                continue
            text = _user_text(content)
            cmd = re.search(r"<command-name>(.*?)</command-name>", text)
            text = NOISE.sub("", text)
            text = re.sub(r"<command-name>.*?</command-name>", "", text, flags=re.DOTALL).strip()
            text = re.sub(r'<(/?)pasted_content id="[^"]*">', lambda m: "[/pasted]" if m.group(1) else "[pasted]", text)
            if cmd and not text:
                flush_tools()
                out.append(f"_{_when(ts)} · you ran `{cmd.group(1)}`_")
                continue
            if not text:
                continue
            flush_tools()
            if text.startswith(("Another Claude session sent a message", "<task-notification>")):
                out.append(f"_{_when(ts)} · notification:_ {_cut(' '.join(text.split()), PEER_MAX)}")
                continue
            meta["n_user"] += 1
            meta["last_ask"] = " ".join(text.split())[:120]
            out.append(f"---\n\n### {_when(ts)} · You\n\n{_cut(text, USER_MAX)}")
    flush_tools()

    head = (f"# Session {sid[:8]} · {_when(meta['start'])} → {_when(meta['end'])}\n\n"
            f"- Title (auto): {meta['title'] or '—'}\n"
            f"- Your messages: {meta['n_user']}\n"
            f"- Last ask: {meta['last_ask'] or '—'}\n"
            f"- Raw transcript: `sessions/raw/{sid}.jsonl` (grep it, never read it whole)\n"
            f"- Digest: your messages, Claude's chat replies, one line per tool call (no tool output except "
            f"failures), compaction summaries. Keys redacted. Regenerated every turn by `scripts/save_session.py`.\n")
    return redact(head + "\n" + "\n\n".join(out) + "\n"), meta


# ---------------------------------------------------------------- index
def write_index() -> None:
    rows = []
    for md in OUT.glob("20*_*.md"):
        lines = md.read_text(encoding="utf-8").splitlines()[:6]
        title = next((l.split(": ", 1)[1] for l in lines if l.startswith("- Title")), "")
        n = next((l.split(": ", 1)[1] for l in lines if l.startswith("- Your messages")), "")
        ask = next((l.split(": ", 1)[1] for l in lines if l.startswith("- Last ask")), "").replace("|", "/")
        span = lines[0].split(" · ", 1)[1] if lines and " · " in lines[0] else ""
        rows.append((span, md.name, title, n, ask))
    rows.sort(reverse=True)
    body = ["# Session index (newest first)", "",
            "Every Claude Code session that worked in this repo. Start a new session by reading the newest "
            "digest's last part; grep `raw/` for exact commands, errors or numbers.", "",
            "| When (local time) | Digest | Auto title | Your msgs | Last ask |", "|---|---|---|---|---|"]
    body += [f"| {s} | [{name}]({name}) | {t} | {n} | {a} |" for s, name, t, n, a in rows]
    _atomic_write(OUT / "INDEX.md", "\n".join(body) + "\n")


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------- main
def save(transcript: Path) -> None:
    sid = transcript.stem
    OUT.mkdir(exist_ok=True)
    os.chmod(OUT, 0o700)
    copy_raw(transcript, sid)
    digest, meta = build_digest(transcript, sid)
    day = _when(meta["start"] or "")[:10] if meta["start"] else datetime.now().strftime("%Y-%m-%d")
    for old in OUT.glob(f"*_{sid[:8]}.md"):  # one digest per session even if the date label changes
        if old.name != f"{day}_{sid[:8]}.md":
            old.unlink()
    _atomic_write(OUT / f"{day}_{sid[:8]}.md", digest)
    write_index()


def _inside_repo(cwd: str) -> bool:
    try:
        return Path(cwd).resolve().is_relative_to(REPO)  # type: ignore[attr-defined]
    except AttributeError:  # python < 3.9 fallback
        return str(Path(cwd).resolve()).startswith(str(REPO))
    except (OSError, ValueError):
        return False


def main() -> None:
    if len(sys.argv) > 1:  # manual mode
        for p in sys.argv[1:]:
            save(Path(p).expanduser())
            print(f"saved {Path(p).stem}")
        return
    try:
        data = json.load(sys.stdin)
    except ValueError:
        return
    tp, sid = data.get("transcript_path"), data.get("session_id", "")
    if not tp or not Path(tp).exists():
        return
    if _inside_repo(data.get("cwd", "")) or (RAW / f"{sid}.jsonl").exists():
        save(Path(tp))


if __name__ == "__main__":
    main()
