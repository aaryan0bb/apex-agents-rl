"""APEX-Agents v1.1 task index and the world-level train / held-out split.

One deep function per job:
  load_tasks(root)            -> list[Task]   (everything we need from a Harbor task dir)
  make_split(tasks, seed)     -> dict         (DECISIONS #7: split by world, stratified by domain)

Pure stdlib (Python 3.11+, for tomllib), so it runs the same on the laptop and inside Modal.
"""

from __future__ import annotations

import json
import random
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

# DECISIONS #7: held-out worlds per domain (8 total).
HELD_OUT_WORLDS = {"investment-banking": 2, "law": 3, "management-consulting": 3}


@dataclass(frozen=True)
class Task:
    slug: str              # task directory name, e.g. "128-jr-1-f7f95d92"
    instance_id: str       # Mercor task id, e.g. "task_f7f95d92..."; the grader checks it
    world_id: str
    domain: str            # investment-banking | law | management-consulting
    final_answer_only: bool  # HARBOR_NEEDS_SNAPSHOT == 0 (DECISIONS #8)
    world_image: str       # public ECR digest; one per world, seed baked in
    n_criteria: int
    scoring: str           # v1.1 scoring method id
    instruction: str
    expert_answer: str     # solution/answer.txt (the oracle answer)


def load_tasks(root: Path) -> list[Task]:
    tasks = []
    for d in sorted(p for p in Path(root).iterdir() if (p / "task.toml").is_file()):
        toml = tomllib.loads((d / "task.toml").read_text())
        meta = toml["metadata"]
        grading = json.loads((d / "tests" / "grading_config.json").read_text())
        venv = toml.get("verifier", {}).get("environment", {}).get("env", {})
        tasks.append(Task(
            slug=d.name,
            instance_id=meta["task_id"],
            world_id=meta["world_id"],
            domain=meta["world_slug"].split("-world")[0],
            final_answer_only=str(venv.get("HARBOR_NEEDS_SNAPSHOT", "0")) == "0",
            world_image=toml["environment"]["docker_image"],
            n_criteria=len(grading["verifiers"]),
            scoring=grading["scoring_config"]["scoring_defn_id"],
            instruction=(d / "instruction.md").read_text(),
            expert_answer=(d / "solution" / "answer.txt").read_text(),
        ))
    return tasks


def make_split(tasks: list[Task], seed: int = 7) -> dict:
    """Hold out whole worlds (never single tasks): tasks in one world share files and facts."""
    rng = random.Random(seed)
    worlds_by_domain: dict[str, list[str]] = {}
    for t in tasks:
        worlds_by_domain.setdefault(t.domain, [])
        if t.world_id not in worlds_by_domain[t.domain]:
            worlds_by_domain[t.domain].append(t.world_id)
    held_out = set()
    for domain, n in HELD_OUT_WORLDS.items():
        held_out.update(rng.sample(sorted(worlds_by_domain[domain]), n))
    fa = [t for t in tasks if t.final_answer_only]
    return {
        "dataset": "mercor/apex-agents-1-1@1.1.2",
        "seed": seed,
        "rule": "split by world, stratified by domain; final-answer tasks only (HARBOR_NEEDS_SNAPSHOT=0)",
        "held_out_worlds": sorted(held_out),
        "train": sorted(t.slug for t in fa if t.world_id not in held_out),
        "held_out": sorted(t.slug for t in fa if t.world_id in held_out),
        "excluded_file_output": sorted(t.slug for t in tasks if not t.final_answer_only),
    }


if __name__ == "__main__":
    import sys
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/apex-agents-1-1")
    tasks = load_tasks(root)
    split = make_split(tasks)
    out = Path("splits/v1.1_split.json")
    out.write_text(json.dumps(split, indent=1) + "\n")
    by = {t.slug: t for t in tasks}
    for name in ("train", "held_out"):
        ts = [by[s] for s in split[name]]
        doms = {d: sum(t.domain == d for t in ts) for d in HELD_OUT_WORLDS}
        print(f"{name:9s} {len(ts):3d} tasks  {doms}  criteria/task {sum(t.n_criteria for t in ts)/len(ts):.2f}")
    print(f"excluded (file output): {len(split['excluded_file_output'])}; held-out worlds: {len(split['held_out_worlds'])}")
    Path("splits/task_index.json").write_text(json.dumps([asdict(t) | {"instruction": None, "expert_answer": None} for t in tasks], indent=1))
