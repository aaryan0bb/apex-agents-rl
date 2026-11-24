"""Read stage0/results/judge_noise.jsonl and answer three questions:

  1. Validity: does the expert answer score 1.0 and the empty answer 0.0 (the oracle / empty gate)?
  2. Noise:    grading the SAME answer twice, how often does a rubric-line verdict flip?
  3. Gate:     which tasks pass (expert = 1.0 on both runs, empty = 0.0, no grading errors)?

    python3 stage0/analyze_judge.py      -> prints the summary, writes stage0/results/task_gate.json
"""

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
rows = [json.loads(l) for l in open(HERE / "results" / "judge_noise.jsonl")]
by = defaultdict(dict)  # slug -> tag -> row
for r in rows:
    by[r["slug"]][r["tag"]] = r

errors = [r for r in rows if r["error"]]
print(f"gradings: {len(rows)}   errors (no reward, NOT counted as 0): {len(errors)} ({len(errors)/len(rows):.1%})")
for e in errors[:5]:
    print("   ", e["slug"][:40], e["tag"], e["error"][:120])

def rewards(tag):
    return [t[tag]["reward"] for t in by.values() if tag in t and t[tag]["reward"] is not None]

for tag in ("expert#1", "expert#2", "empty", "partial#1", "partial#2"):
    v = rewards(tag)
    if v:
        print(f"{tag:10s} n={len(v):3d}  mean={st.mean(v):.3f}  share==1.0: {sum(x == 1.0 for x in v)/len(v):.1%}  "
              f"share==0.0: {sum(x == 0.0 for x in v)/len(v):.1%}")

def flips(a, b):
    """Per rubric line: same answer graded twice, did the score change?"""
    n = f = 0
    task_diffs = []
    for t in by.values():
        if a in t and b in t and not t[a]["error"] and not t[b]["error"]:
            sa = {c["id"]: c["score"] for c in t[a]["criteria"]}
            sb = {c["id"]: c["score"] for c in t[b]["criteria"]}
            for k in sa.keys() & sb.keys():
                n += 1
                f += sa[k] != sb[k]
            task_diffs.append(abs(t[a]["reward"] - t[b]["reward"]))
    return n, f, task_diffs

for a, b in (("expert#1", "expert#2"), ("partial#1", "partial#2")):
    n, f, d = flips(a, b)
    if n:
        print(f"noise {a[:-2]:8s}: {f}/{n} rubric-line verdicts flipped ({f/n:.1%}); "
              f"tasks whose reward changed: {sum(x > 0 for x in d)}/{len(d)}; mean |Δreward| = {st.mean(d):.3f}")

gate = {}
for slug, t in by.items():
    e1, e2, em = (t.get(k, {}).get("reward") for k in ("expert#1", "expert#2", "empty"))
    ok = e1 == 1.0 and e2 == 1.0 and em == 0.0
    reason = "" if ok else f"expert={e1},{e2} empty={em}"
    gate[slug] = {"pass": ok, "reason": reason}
bad = {s: g for s, g in gate.items() if not g["pass"]}
print(f"\ngate: {len(gate) - len(bad)}/{len(gate)} tasks pass (expert=1.0 twice, empty=0.0)")
for s, g in list(bad.items())[:15]:
    print("   FAIL", s[:50], g["reason"])
(HERE / "results" / "task_gate.json").write_text(json.dumps(gate, indent=1))
secs = [r["secs"] for r in rows if not r["error"]]
print(f"\ngrading time per answer: median {st.median(secs):.0f}s, p90 {sorted(secs)[int(.9*len(secs))]:.0f}s")
