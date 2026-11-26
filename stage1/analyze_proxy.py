"""Summarise stage 1a (stand-in agent on every gated training task) and pick transcripts for a human to read.

    python3 stage1/analyze_proxy.py                       # reads stage1/results/proxy_run.jsonl
    python3 stage1/analyze_proxy.py --from-volume         # first pulls runs/stage1-proxy/ from the Modal volume
    python3 stage1/analyze_proxy.py --file proxy2.jsonl   # another run

Answers four questions:
  1. Harness health: infra errors, end reasons, tool errors, timeouts, truncations, parse errors.
  2. Measured knobs vs KNOBS.md assumptions: seconds per turn, tokens per turn, memory, boot.
  3. Signal map for the stand-in: reward per task and per world (zero / partial / full).
  4. Which transcripts to read: zero-score attempts across different worlds, written as readable files to
     stage1/results/transcripts/ (git-ignored: APEX content).
"""

import json
import statistics as st
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
RES = HERE / "results"
INDEX = {t["slug"]: t for t in json.loads((HERE.parent / "splits" / "task_index.json").read_text())}


def load() -> list[dict]:
    if "--from-volume" in sys.argv:
        dst = RES / "volume_pull"
        subprocess.run(["modal", "volume", "get", "--force", "apexrl-data", "runs/stage1-proxy", str(dst)], check=True)
        return [json.loads(p.read_text()) for p in sorted(dst.rglob("*.json"))]
    name = sys.argv[sys.argv.index("--file") + 1] if "--file" in sys.argv else "proxy_run.jsonl"
    return [json.loads(line) for line in open(RES / name)]


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def summary(rows: list[dict]) -> None:
    ok = [r for r in rows if r["error"] is None]
    errs = [r for r in rows if r["error"]]
    print(f"attempts {len(rows)} | clean {len(ok)} | errors {len(errs)} "
          f"(infra {sum(r['error'].startswith('infra') for r in errs)}, grading {sum(r['error'].startswith('grading') for r in errs)})")
    for r in errs[:8]:
        print("   ERR", r["slug"][:36], r["error"][:160])
    print("end reasons:", dict(Counter(r.get("end_reason") for r in ok)))

    rw = [r["reward"] for r in ok]
    if rw:
        print(f"reward: mean {st.mean(rw):.3f} | zero {sum(x == 0 for x in rw)} | partial {sum(0 < x < 1 for x in rw)} "
              f"| full {sum(x == 1 for x in rw)}")

    # 1. harness health
    calls = [c for r in ok for t in r.get("turns", []) for c in t["calls"]]
    by_tool = defaultdict(list)
    for c in calls:
        by_tool[c["tool"]].append(c)
    print("\ntool calls:", len(calls), "| per attempt (median):",
          st.median([sum(len(t["calls"]) for t in r.get("turns", [])) for r in ok]) if ok else "-")
    for name, cs in sorted(by_tool.items(), key=lambda x: -len(x[1])):
        errs_ = sum(c.get("tool_error", 0) for c in cs)
        trunc = sum(c["chars"] >= 15_900 for c in cs)
        secs = [c["tool_secs"] for c in cs if "tool_secs" in c]
        print(f"   {name:14s} n={len(cs):4d} error/nonzero-exit {errs_ / len(cs):5.1%} | truncated {trunc:3d} | "
              f"secs median {st.median(secs) if secs else '-'} p90 {pct(secs, .9)}")
    timeouts = sum("[timed out after" in m.get("content", "") for r in ok for m in r.get("messages", [])
                   if m.get("role") == "tool")
    print(f"   tool timeouts {timeouts} | parse errors {sum(r.get('parse_errors', 0) for r in ok)} | "
          f"nudged {sum(r.get('nudged', False) for r in ok)}")

    if not ok:
        return
    # 2. measured knobs
    turns =[r["n_turns"] for r in ok if r.get("n_turns")]
    model_s = [t["model_secs"] for r in ok for t in r.get("turns", [])]
    ctx_end = [r["turns"][-1]["context_tokens"] for r in ok if r.get("turns")]
    gen_turn = [r["completion_tokens"] / r["n_turns"] for r in ok if r.get("n_turns")]
    obs_turn = [(r["turns"][-1]["context_tokens"] - r["completion_tokens"]) / r["n_turns"] for r in ok if r.get("n_turns")]
    boot = [r["world"]["ready_s"] for r in rows if r.get("world")]
    mem = [r["mem_peak_mb"] for r in ok if r.get("mem_peak_mb")]
    loop_s = [r["secs"] for r in ok if r.get("secs")]
    hit = sum(r["cached_tokens"] for r in ok) / max(1, sum(r["prompt_tokens"] for r in ok))
    print("\nmeasured (median / p90):")
    print(f"   turns {st.median(turns)} / {pct(turns, .9)} | model s/turn {st.median(model_s):.1f} / {pct(model_s, .9)} "
          f"| loop s {st.median(loop_s):.0f} / {pct(loop_s, .9)} | boot s {st.median(boot):.0f} / {pct(boot, .9)}")
    print(f"   final context {st.median(ctx_end):,.0f} / {pct(ctx_end, .9):,} tokens | sampled per turn "
          f"{st.median(gen_turn):,.0f} | prompt growth per turn (incl. tool output) {st.median(obs_turn):,.0f}")
    print(f"   memory peak {st.median(mem):,.0f} / {pct(mem, .9):,} MB (max {max(mem):,.0f}) | Sarvam cache hit {hit:.0%}")

    # 3. signal map per world (stand-in model, NOT our policy)
    by_world = defaultdict(list)
    for r in ok:
        by_world[INDEX[r["slug"]]["domain"] + " / " + INDEX[r["slug"]]["world_id"][-6:]].append(r["reward"])
    print("\nper world (n, mean reward):")
    for w, xs in sorted(by_world.items(), key=lambda x: st.mean(x[1])):
        print(f"   {w:40s} n={len(xs):2d} mean={st.mean(xs):.2f}")


def write_transcripts(rows: list[dict], k: int = 10) -> None:
    """Zero-score attempts, one per world first, ended by submit/text (the model tried and was wrong) or by
    limits (the model ran out): the two kinds a human should look at."""
    zeros = [r for r in rows if r["error"] is None and r["reward"] == 0]
    wrong = [r for r in zeros if r.get("end_reason") in ("submitted", "text_reply")]   # answered, and wrong
    ranout = [r for r in zeros if r not in wrong]                                        # hit a limit
    picked, seen = [], set()
    for pool, quota in ((wrong, k - k // 2), (ranout, k // 2)):    # half of each kind, one per world first
        got = 0
        for r in pool:
            w = INDEX[r["slug"]]["world_id"]
            if got < quota and w not in seen:
                picked.append(r); seen.add(w); got += 1
    picked = (picked + [r for r in zeros if r not in picked])[:k]
    out = RES / "transcripts"
    out.mkdir(exist_ok=True)
    for r in picked:
        lines = [f"# {r['slug']}  reward={r['reward']}  end={r.get('end_reason')}  turns={r.get('n_turns')}", ""]
        for m in r.get("messages", []):
            lines.append(f"## {m['role']}")
            if m.get("content"):
                lines.append(m["content"])
            for c in m.get("tool_calls") or []:
                lines.append(f"→ **{c['function']['name']}**\n```\n{c['function']['arguments']}\n```")
            lines.append("")
        lines.append("## Rubric verdicts")
        lines += [f"- {c['score']} {c['status']}: {c['values'][:400]}" for c in r.get("criteria", [])]
        (out / f"{r['slug']}.md").write_text("\n".join(lines))
    print(f"\n{len(picked)} transcripts to read -> {out}/")
    for r in picked:
        print(f"   {r['slug']:40s} end={r.get('end_reason')} turns={r.get('n_turns')}")


if __name__ == "__main__":
    rows = load()
    summary(rows)
    write_transcripts(rows)
