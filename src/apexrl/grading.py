"""Grade one final answer with Mercor's own shipped v1.1 grader (DECISIONS #12, #17).

Runs inside the v1.1 verifier image (registered as the Modal function `grade_answer` by each stage's app),
with the judge pointed at DeepSeek V4.1 Flash on Sarvam (Modal secret `apexrl-judge`). It never returns a fake
0: any grading failure comes back as reward=None with the error (DECISIONS #19).
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import time
from pathlib import Path

DATA = "/data/apex-agents-1-1"


def grade(slug: str, answer: str, tag: str = "", messages: list | None = None) -> dict:
    """`messages` = the agent's conversation; None sends a minimal one (instruction + answer). The judge only
    ever sees the final answer; the grader just checks that a trajectory exists."""
    t0 = time.time()
    try:
        shutil.rmtree("/tests", ignore_errors=True)
        shutil.copytree(f"{DATA}/{slug}/tests", "/tests")
        for d in ("/logs/verifier", "/logs/agent"):
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(d, exist_ok=True)
        # The grader requires a trajectory showing the agent did work (grade.py _validate_agent_trajectory).
        msgs = messages or [{"role": "user", "content": Path(f"{DATA}/{slug}/instruction.md").read_text()},
                            {"role": "assistant", "content": answer}]
        Path("/logs/agent/trajectory.json").write_text(json.dumps({
            "messages": msgs, "output": {"final_answer": answer}, "status": "completed", "time_elapsed": 1.0,
            "final_metrics": {"total_completion_tokens": max(1, len(answer) // 4)}}))
        # Runtime-only settings (rubric, judge prompt and scoring untouched): bound every judge call
        # so one stuck request can't hang a grading; keep v1.1's temperature 0.1.
        cfg_path = Path("/tests/grading_config.json")
        cfg = json.loads(cfg_path.read_text())
        extra = dict(cfg["grading_settings"].get("llm_judge_extra_args") or {})
        extra.update({"timeout": 90, "num_retries": 2})
        cfg["grading_settings"]["llm_judge_extra_args"] = extra
        cfg_path.write_text(json.dumps(cfg))
        os.environ["GRADING_CONFIG"] = str(cfg_path)
        os.environ["HARBOR_NEEDS_SNAPSHOT"] = "0"
        os.environ["LOGURU_LEVEL"] = "WARNING"
        spec = importlib.util.spec_from_file_location(f"grade_{slug.replace('-', '_')}", "/tests/grade.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        details = mod.grade(cfg["metadata"]["task_id"], final_answer=answer)
        reward = json.loads(Path("/logs/verifier/reward.json").read_text())["reward"]
        crit = [{"id": c["verifier_id"], "score": c["score"], "status": c["status"],
                 "values": json.dumps(c.get("verifier_result_values"))[:600]}
                for c in details["verifier_results"]]
        return {"slug": slug, "tag": tag, "reward": reward, "criteria": crit,
                "judge": os.environ.get("GRADING_MODEL"), "secs": round(time.time() - t0, 1), "error": None}
    except Exception as e:  # infra / judge failure: missing data, not a zero
        return {"slug": slug, "tag": tag, "reward": None, "criteria": [],
                "secs": round(time.time() - t0, 1), "error": repr(e)[:600]}
