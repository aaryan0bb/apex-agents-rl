"""Stage 2 baseline analysis: untrained Nemotron, 4 attempts on each of 16 training-pool tasks.

    python3 stage2/analyze_baseline.py                  # reads stage2/results/baseline.json
    python3 stage2/analyze_baseline.py --from-volume    # first pulls runs/stage2/ from the Modal volume

Answers:
  1. Signal: per task, how many of 4 attempts scored; which tasks are MIXED (attempts differ), since only those
     give GRPO a gradient; the stage gate is >= 8 mixed tasks.
  2. Harness health on Nemotron: errors, how attempts ended, training examples per attempt (must be 1),
     reply-cap hits, nudges, closed-book answers (scored with zero tool calls).
  3. Measured cost per attempt (tokens actually sampled and prefilled) vs the cost model.
  4. Proposes the 8 overfit tasks (stage 3) and writes 20 transcripts to read to stage2/results/transcripts/.
"""

from __future__ import annotations

import json
import statistics as st
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
RES = HERE / "results"
ROOT = HERE.parent
INDEX = {t["slug"]: t for t in json.loads((ROOT / "splits" / "task_index.json").read_text())}
# Tinker prices for Nemotron-Lightning at the 50% discount, USD per 1M tokens (KNOBS.md)
PREFILL, CACHED, SAMPLE, TRAIN = 0.184, 0.0368, 0.495, 0.44


RUNS = {"baseline.json": "runs/stage2", "baseline_more.json": "runs/stage2-more"}   # first probe + the extra 8 tasks


def load() -> list[dict]:
    if "--from-volume" in sys.argv:
        rows = []
        for remote in RUNS.values():
            dst = RES / "volume_pull" / Path(remote).name
            subprocess.run(["modal", "volume", "get", "--force", "apexrl-data", remote, str(dst)], check=True)
            rows += [json.loads(p.read_text()) for p in sorted(dst.rglob("*.json"))]
        return rows
    return [r for f in RUNS if (RES / f).exists() for r in json.loads((RES / f).read_text())["attempts"]]


def reward(r: dict) -> float | None:
    """Attempts that ended on a limit have no grading record: under DECISIONS #21 they score 0."""
    if r.get("error"):
        return None
    if r.get("grading_error"):
        return None                       # grading failed: missing data, not a zero (#19)
    return r["reward"] if r.get("reward") is not None else 0.0


def main() -> None:
    rows = load()
    ok = [r for r in rows if reward(r) is not None]
    by = defaultdict(list)
    for r in ok:
        by[r["slug"]].append(r)
    print(f"attempts {len(rows)} | usable {len(ok)} | errors {len(rows) - len(ok)}")
    for r in [r for r in rows if reward(r) is None][:6]:
        print("   ERR", r["slug"][:36], (r.get("error") or r.get("grading_error") or "")[:150])

    # 1. signal per task
    print("\n== per task (rewards of the 4 attempts)")
    table = []
    for s, rs in by.items():
        rw = [reward(r) for r in rs]
        mixed = len(set(round(x, 6) for x in rw)) > 1
        closed = any(reward(r) > 0 and r.get("tool_calls", 1) == 0 for r in rs)
        table.append((s, rw, st.mean(rw), mixed, closed))
    for s, rw, m, mixed, closed in sorted(table, key=lambda t: -t[2]):
        tag = "MIXED" if mixed else ("all-0" if m == 0 else "same ")
        print(f"   {tag} {s[:38]:38s} {INDEX[s]['domain'][:10]:10s} mean={m:.2f} rewards={[round(x, 2) for x in rw]}"
              f"{'  CLOSED-BOOK' if closed else ''}")
    n_mixed = sum(t[3] for t in table)
    print(f"   mixed tasks: {n_mixed} of {len(table)} (gate: >= 8) | all-zero {sum(t[2] == 0 for t in table)} | "
          f"mean reward {st.mean(reward(r) for r in ok):.3f}")

    # 2. harness health
    calls = [c for r in ok for c in r.get("sampler_calls", [])]
    print("\n== harness on Nemotron")
    print("   how attempts ended:", dict(Counter(r.get("stop_reason") for r in ok)))
    print("   training examples per attempt:", dict(Counter(r.get("training_examples") for r in ok)),
          "| attempts with a split:", sum(bool(r.get("new_example_at_turns")) for r in ok))
    print(f"   reply-cap hits {sum(r.get('reply_cap_hits', 0) for r in ok)} of {len(calls)} replies | "
          f"nudged {sum(bool(r.get('nudged')) for r in ok)} | empty-thinking turns "
          f"{sum(r.get('empty_thinking_turns', 0) for r in ok)}")
    turns = [r["turns"] for r in ok]
    print(f"   turns median {st.median(turns)}, max {max(turns)} | sampled per turn mean "
          f"{st.mean(c['sampled'] for c in calls):.0f}, median {st.median(c['sampled'] for c in calls):.0f} | "
          f"seconds per Tinker call median {st.median(c['secs'] for c in calls):.1f} | attempt seconds median "
          f"{st.median(r['secs'] for r in ok):.0f}")
    ex = [sum(r.get("example_tokens") or [0]) for r in ok]
    print(f"   final sequence tokens median {st.median(ex):,.0f}, max {max(ex):,}")

    # 3. measured cost per attempt (Tinker part), with the cost model's 90% cache-hit assumption on re-sent prompt
    pre_all = [sum(c["prompt"] for c in r.get("sampler_calls", [])) for r in ok]
    new_tok = ex                                                  # first-time prompt+sample tokens ~ final sequence
    samp = [sum(c["sampled"] for c in r.get("sampler_calls", [])) for r in ok]
    cost = [((n + 0.1 * max(0, p - n)) * PREFILL + 0.9 * max(0, p - n) * CACHED + s * SAMPLE + n * TRAIN) / 1e6
            for p, n, s in zip(pre_all, new_tok, samp)]
    print(f"\n== Tinker cost per attempt (measured tokens, 90% cache assumed): mean ${st.mean(cost):.3f}, "
          f"max ${max(cost):.3f} | cost model said $0.091 for Tinker (+$0.019 sandbox + judge)")
    cached = [c for c in calls if "cached" in c]          # recorded from the extra probe on
    if cached:
        hit = sum(c["cached"] for c in cached) / max(1, sum(c["prompt"] for c in cached))
        new = sum(c["prompt"] for c in cached) - sum(c["cached"] for c in cached)
        print(f"   prefix-cache hits (measured on {len(cached)} calls): {hit:.0%} of prompt tokens "
              f"({new:,} prompt tokens billed at the full rate)")

    # 4. overfit candidates and transcripts
    cands = sorted([t for t in table if t[3] and not t[4]], key=lambda t: abs(t[2] - 0.5))
    picked, worlds = [], set()
    for s, rw, m, _, _ in cands:
        if INDEX[s]["world_id"] not in worlds:
            picked.append(s); worlds.add(INDEX[s]["world_id"])
    picked = picked[:8]
    print(f"\n== proposed overfit set ({len(picked)} mixed tasks, mean closest to 0.5 first):")
    for s in picked:
        print("   ", s, [round(reward(r), 2) for r in by[s]])
    (RES / "overfit_candidates.json").write_text(json.dumps(picked, indent=1))

    out = RES / "transcripts"
    out.mkdir(exist_ok=True)
    chosen = []
    for s in picked:                                    # one success and one failure per overfit task
        rs = sorted(by[s], key=reward)
        chosen += [rs[0], rs[-1]]
    for s, rw, m, _, _ in table:                        # then failures on all-zero tasks
        if m == 0 and len(chosen) < 20:
            chosen.append(by[s][0])
    for r in chosen[:20]:
        lines = [f"# {r['slug']} attempt {r['idx']}  reward={reward(r)}  turns={r['turns']}  end={r.get('stop_reason')}"
                 f"  tool calls={r.get('tool_calls')}", ""]
        for m in r.get("messages", []):
            lines.append(f"## {m.get('role')}")
            c = m.get("content")
            if isinstance(c, list):
                for p in c:
                    if isinstance(p, dict) and p.get("type") == "thinking":
                        lines.append(f"<details><summary>thinking</summary>\n\n{p.get('thinking', '')}\n\n</details>")
                    elif isinstance(p, dict):
                        lines.append(str(p.get("text", "")))
            elif c:
                lines.append(str(c))
            for tc in m.get("tool_calls") or []:
                lines.append(f"→ tool call: `{str(tc)[:3000]}`")
            lines.append("")
        lines.append("## Final answer\n\n" + (r.get("answer") or "(none)"))
        lines.append("\n## Rubric verdicts")
        lines += [f"- {c['score']} {c['status']}: {c['values'][:400]}" for c in r.get("criteria", [])]
        (out / f"{r['slug']}__{r['idx']}.md").write_text("\n".join(lines))
    print(f"\n{min(20, len(chosen))} transcripts to read -> {out}/")


if __name__ == "__main__":
    main()
