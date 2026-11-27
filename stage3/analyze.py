"""Stage 3 analysis: did reward rise on the 8 tasks we trained on? (gate locked in DECISIONS, stage 3 row)

    python3 stage3/analyze.py                 # pulls runs/stage3/ from the Modal volume, then analyses
    python3 stage3/analyze.py --tag stage3 --no-pull

Prints:
  1. one line per step: reward, groups used, the plumbing checks, entropy, gradient size, cost
  2. per task: reward at each visit, first visit vs the final pass (and the stage 2 baseline)
  3. the gate: final-pass mean beats the first-visit mean by >= +0.10 and >= 5 of 8 tasks rise
Writes transcripts to read (best 2 and worst 2 attempts at steps 5, 10, 15) to stage3/results/transcripts/.
"""

from __future__ import annotations

import json
import math
import statistics as st
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "stage3"
RUN = HERE / "results" / "volume_pull" / TAG


def pull() -> None:
    RUN.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["modal", "volume", "get", "--force", "apexrl-data", f"runs/{TAG}", str(RUN.parent)], check=True)


def graded(xs: list) -> list[float]:
    return [x for x in xs if x is not None]


def mean_se(xs: list[float]) -> tuple[float, float]:
    m = st.mean(xs)
    return m, (st.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0)


def stage2_baseline() -> dict[str, list[float]]:
    out = defaultdict(list)
    for f in ("baseline.json", "baseline_more.json"):
        for r in json.loads((ROOT / "stage2" / "results" / f).read_text())["attempts"]:
            if not r.get("error") and not r.get("grading_error"):
                out[r["slug"]].append(r["reward"] if r["reward"] is not None else 0.0)
    return out


def write_transcript(r: dict, path: Path) -> None:
    lines = [f"# {r['slug']} step {r.get('step')} attempt {r['idx']}  reward={r.get('train_reward')}  "
             f"advantage={r.get('advantage')}  turns={r.get('turns')}  end={r.get('stop_reason')}", ""]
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
    lines += ["## Final answer", "", r.get("answer") or "(none)", "", "## Rubric verdicts"]
    lines += [f"- {c['score']} {c['status']}: {c['values'][:400]}" for c in r.get("criteria", [])]
    path.write_text("\n".join(lines))


def main() -> None:
    if "--no-pull" not in sys.argv:
        pull()
    rows = [json.loads(l) for l in open(RUN / "metrics.jsonl")]
    steps = [m for m in rows if m["step"] != "final"]
    final = next((m for m in rows if m["step"] == "final"), None)
    tasks = json.loads((RUN / "manifest.json").read_text())["tasks"]

    # 1. step by step
    print(f"== {TAG}: {len(steps)} steps" + (" + final pass" if final else ""))
    print(" step reward used datums mismatch max_ex fallbacks infra entropy  grad_l2  ended                         $")
    for m in steps:
        print(f" {m['step'] + 1:4d} {m['mean_reward'] or 0:6.3f} {m['groups_used']}/{len(m['groups'])}  {m['datums']:5d} "
              f"{m.get('optim/sample_train_mismatch_frac', '-')!s:>8} {m['max_examples_per_attempt']:6d} "
              f"{m['append_only_fallbacks']:9d} {m['infra_errors']:5d} {m.get('optim/entropy', 0):7.3f} "
              f"{m.get('opt/unclipped_grad_l2:mean', 0):8.0f}  {str(m['ended']):30s} {m['usd_step']:.2f}")
    alarms = [f"step {m['step'] + 1}: {k}" for m in steps for k, bad in (
        ("sampler/trainer mismatch", (m.get("optim/sample_train_mismatch_frac") or 0) != 0),
        (">1 example per attempt", m["max_examples_per_attempt"] > 1),
        ("append-only fallback", m["append_only_fallbacks"] > 0),
        (">4 infra errors", m["infra_errors"] > 4)) if bad]
    print("   plumbing alarms:", alarms or "none")
    print(f"   cost: ${(final or steps[-1])['usd_total']} total")

    # 2. per task: every visit, then the final pass
    visits = defaultdict(list)
    for m in steps:
        for s, rw in m["rewards"].items():
            visits[s].append((m["step"] + 1, graded(rw)))
    base = stage2_baseline()
    print("\n== per task: mean reward at each visit (step number), stage 2 baseline, final pass")
    first_means, final_means, rises, se2 = [], [], 0, 0.0
    for s in tasks:
        v = visits[s]
        first = v[0][1]
        fin = graded(final["rewards"][s]) if final else []
        curve = "  ".join(f"s{n}:{st.mean(x):.2f}" for n, x in v if x)
        print(f"   {s[:28]:28s} stage2 {st.mean(base[s]):.2f} | {curve} | final {st.mean(fin):.2f}" if fin else
              f"   {s[:28]:28s} stage2 {st.mean(base[s]):.2f} | {curve}")
        if fin and first:
            (m1, e1), (mf, ef) = mean_se(first), mean_se(fin)
            first_means.append(m1); final_means.append(mf); rises += mf > m1; se2 += e1 ** 2 + ef ** 2

    # 3. the gate
    if final_means:
        n = len(final_means)
        delta, se = st.mean(final_means) - st.mean(first_means), math.sqrt(se2) / n
        ok = delta >= 0.10 and rises >= 5
        print(f"\n== GATE: first visit {st.mean(first_means):.3f} -> final pass {st.mean(final_means):.3f}  "
              f"(+{delta:.3f}, about {delta / se if se else float('inf'):.1f} standard errors); "
              f"{rises} of {n} tasks rose  =>  {'PASSED' if ok else 'NOT PASSED'} (needs >= +0.10 and >= 5 of 8)")

    # transcripts: best 2 and worst 2 at steps 5, 10, 15
    out = HERE / "results" / "transcripts"
    out.mkdir(parents=True, exist_ok=True)
    n_written = 0
    for k in (5, 10, 15):
        d = RUN / "attempts" / f"step{k - 1:02d}"
        if not d.exists():
            continue
        recs = sorted((json.loads(p.read_text()) for p in d.glob("*.json")),
                      key=lambda r: (r.get("train_reward") is None, r.get("train_reward") or 0))
        recs = [r for r in recs if r.get("train_reward") is not None]
        for r in recs[:2] + recs[-2:]:
            write_transcript(r, out / f"step{k:02d}_{r['slug'][:40]}__{r['idx']}.md")
            n_written += 1
    print(f"\n{n_written} transcripts to read -> {out}/")


if __name__ == "__main__":
    main()
