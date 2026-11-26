"""Compare stand-in run 1 (20 turns, harness v0, training tasks) with run 2 (30 turns, harness fixes v1, all
gated tasks), and write the task bank.

    python3 stage1/compare_runs.py            # prints the comparison; writes splits/task_bank.json

Task bank = every gated task with its stand-in results (rewards per run, end reasons, image flag), so later
stages can pick pools (training, overfit, eval subsets) from evidence instead of guesses. It records; it
does not decide. The training pool rule lives in DECISIONS #42.
"""

import json
import re
import statistics as st
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
# an image task = the agent actually processed an image (OCR, PIL, PDF-to-image), not merely named a file
IMG = re.compile(r"(tesseract|Image\.open|from PIL|import PIL|pdftoppm|pdfimages|cv2\.)", re.I)


def load(name: str) -> dict:
    return {r["slug"]: r for r in (json.loads(l) for l in open(HERE / "results" / name))}


def calls(r: dict) -> list[str]:
    return [c["function"]["arguments"] for m in r.get("messages", []) if m["role"] == "assistant"
            for c in (m.get("tool_calls") or [])]


def tool_texts(r: dict) -> list[str]:
    return [m["content"] for m in r.get("messages", []) if m["role"] == "tool"]


def harness_stats(runs: list[dict]) -> dict:
    ok = [r for r in runs if r["error"] is None]
    texts = [t for r in ok for t in tool_texts(r)]
    return {"attempts": len(ok),
            "16k cut (share of attempts)": f"{sum(any('characters omitted' in t for t in tool_texts(r)) for r in ok) / len(ok):.0%}",
            "broken pipe outputs": sum("BrokenPipeError" in t for t in texts),
            "file not found": sum("No such file or directory" in t for t in texts),
            "tool timeouts": sum("[timed out after" in t for t in texts),
            "pdftotext used (attempts)": sum(any("pdftotext" in c for c in calls(r)) for r in ok),
            "end reasons": dict(Counter(r["end_reason"] for r in ok))}


def main() -> None:
    split = json.loads((ROOT / "splits" / "v1.1_split.json").read_text())
    index = {t["slug"]: t for t in json.loads((ROOT / "splits" / "task_index.json").read_text())}
    r1, r2 = load("proxy_run.jsonl"), load("proxy2.jsonl")
    train = split["train_gated"]

    def rew(run, s):
        r = run.get(s)
        return None if r is None or r["error"] else r["reward"]

    # 1. per-task transitions on the training tasks
    cats = Counter()
    moved = {"newly solved": [], "lost": []}
    for s in train:
        a, b = rew(r1, s), rew(r2, s)
        if a is None or b is None:
            cats["missing / infra error"] += 1
        elif a > 0 and b > 0:
            cats["solved both runs"] += 1
        elif a == 0 and b > 0:
            cats["newly solved in run 2"] += 1; moved["newly solved"].append((s, a, b, r1[s]["end_reason"]))
        elif a > 0 and b == 0:
            cats["lost in run 2"] += 1; moved["lost"].append((s, a, b, r2[s]["end_reason"]))
        else:
            cats["never solved"] += 1
    print("== training tasks (140): run 1 (20 turns, v0) vs run 2 (30 turns, fixes v1)")
    for k, v in cats.most_common():
        print(f"   {k:24s} {v}")
    newly_by_reason = Counter(e for *_, e in moved["newly solved"])
    print("   newly solved, by how run 1 had ended:", dict(newly_by_reason))
    print("   lost, by how run 2 ended:", dict(Counter(e for *_, e in moved["lost"])))
    m1 = [rew(r1, s) for s in train if rew(r1, s) is not None]
    m2 = [rew(r2, s) for s in train if rew(r2, s) is not None]
    print(f"   mean reward: run 1 {st.mean(m1):.3f} (n={len(m1)}) -> run 2 {st.mean(m2):.3f} (n={len(m2)})")

    # 2. did the harness fixes work?
    print("\n== harness: run 1 vs run 2 (training tasks)")
    h1, h2 = harness_stats([r1[s] for s in train if s in r1]), harness_stats([r2[s] for s in train if s in r2])
    for k in h1:
        print(f"   {k:28s} {h1[k]}  ->  {h2[k]}")
    has = Counter(tuple(r.get("world", {}).get("has", [])) for r in r2.values() if r.get("world"))
    print("   world tools present (run 2):", dict(has))

    # 3. held-out reference (never used to filter anything)
    held = [rew(r2, s) for s in split["held_out_gated"] if rew(r2, s) is not None]
    if held:
        print(f"\n== held-out (55), stand-in reference only: mean {st.mean(held):.3f}, zero {sum(x == 0 for x in held)}, "
              f"partial {sum(0 < x < 1 for x in held)}, full {sum(x == 1 for x in held)} (n={len(held)})")

    # 4. task bank
    bank = {}
    for s in split["train_gated"] + split["held_out_gated"]:
        runs = [("run1_20turns_v0", r1.get(s)), ("run2_30turns_v1", r2.get(s))]
        rows = [(n, r) for n, r in runs if r is not None]
        bank[s] = {
            "split": "train" if s in split["train_gated"] else "held_out",
            "world_id": index[s]["world_id"], "domain": index[s]["domain"], "n_criteria": index[s]["n_criteria"],
            "stand_in": {n: {"reward": r["reward"], "end": r.get("end_reason"), "error": (r["error"] or "")[:120] or None}
                         for n, r in rows},
            "image_task": any(IMG.search(c) for _, r in rows for c in calls(r)),
        }
        ok = [r["reward"] for _, r in rows if r["error"] is None]
        bank[s]["stand_in_best"] = max(ok) if ok else None
        bank[s]["stand_in_mean"] = round(st.mean(ok), 3) if ok else None
    (ROOT / "splits" / "task_bank.json").write_text(json.dumps(bank, indent=1))
    tr = [b for b in bank.values() if b["split"] == "train"]
    pool = [s for s, b in bank.items() if b["split"] == "train" and (b["stand_in_best"] or 0) > 0 and not b["image_task"]]
    print(f"\n== task bank written: {len(bank)} tasks ({len(tr)} train, {len(bank) - len(tr)} held-out); "
          f"image tasks {sum(b['image_task'] for b in bank.values())}")
    print(f"   training tasks solved (>0) in at least one run, not image: {len(pool)} "
          f"(was 54 after run 1) across {len({bank[s]['world_id'] for s in pool})} worlds")
    print("   by domain:", dict(Counter(bank[s]["domain"] for s in pool)))
    print("   solved in both runs (more reliable):",
          sum(1 for s in pool if all((v["reward"] or 0) > 0 for v in bank[s]["stand_in"].values() if not v["error"]))
          )


if __name__ == "__main__":
    main()
