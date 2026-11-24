# Stage 0 results (2026-11-24)

**Gate: passed.** The grader, the judge and the world all work, and the tasks that fail validation are excluded. Cost about $3.

## 1. Grader + judge (`modal_app.py::judge_noise`, analysis `analyze_judge.py`)
- **Setup:** Mercor's shipped v1.1 grader (`tests/grade.py` + the runner from the verifier image) runs as the Modal function `grade_answer`. Its judge is DeepSeek V4.1 Flash via Sarvam (`openai/deepseekv4.1-flash-1017`), with v1.1's judge prompt at temperature 0.1.
- **Workload:** 200 final-answer tasks × 5 gradings (expert ×2, empty ×1, half-complete ×2). 999 of 1,000 completed; 1 hit the 900 s function timeout (infrastructure, not scored).

| Answer | Mean reward | Scored exactly 1.0 | Scored exactly 0.0 |
|---|---|---|---|
| Expert (oracle) | 0.99 | 98% | 0% |
| Empty | 0.00 | 0% | 100% |
| Half-complete | 0.71 | 42% | 0% |

- **Judge noise** (same answer graded twice): **0.4%** of rubric-line verdicts flipped on expert answers and 0.9% on half-complete answers. Mean |Δreward| was 0.004–0.005. That's negligible next to any training effect we could hope to see. Review item A is answered: keep temperature 0.1.
- **Gate:** 195 of 200 tasks pass (expert answer = 1.0 twice, empty = 0.0). These 5 fail and are excluded (`splits/v1.1_split.json` → `gate_failed`):
  - `law-world-423-dm-03`
  - `world415-dm-01`
  - `world420-ro-01`
  - `world425-jcf-02`
  - `world434-dpm-01`

  Gated split: **140 training tasks, 55 held-out tasks**.
- **Speed:** median 4 s per grading, p90 11 s.

## 2. World boot (`modal_app.py::world_probe_run`)
- **Image cache:** the first-ever pull of a world image took ~3.5 min; after that the image is cached and a sandbox is created in under 1 s.
- **Boot:** the world is ready in **44 s** at both 2 CPU / 8 GB and 1 CPU / 4 GB. **Chosen: 1 CPU / 4 GB.** Memory under real agent load gets re-checked in stage 1a.
- **Bug found and fixed:** the image already has a `/task_files` folder, so a symlink landed inside it, the world couldn't find its MCP config, and it shut down. We now copy the task files in.
- **Tools:** the world exposes **74 MCP tools across 9 apps** (calendar 5, chat 9, excel 12, filesystem 6, mail 7, pdfs 5, powerpoint 13, code exec "stirrup" 2, word 15), with **~67k tokens of schemas**. *Correction (stage 1 probe, 2026-11-24): 67k counted the output schemas, which the model never sees; the model-visible part is ≈32k tokens, still half our context.* That's more than our whole 62k context, which confirms the slim, code-first tool set (DECISIONS #23) is required, not optional.

## 3. What changed downstream
- **`KNOBS.md`:** boot 180 s → 44 s measured; sandbox 2/8 → 1/4; judge ~$0.002 per attempt.
- **Cost:** a Nemotron attempt went from $0.107 to **$0.098**. Total up to the stop: ≈ $79 then; **≈ $67 after Qwen was dropped** (2026-11-24).
- **Next: stage 1a.** The stand-in agent (GLM 5.3 Flash) tries all 140 gated training tasks once with the slim tools. That needs the agent loop written first, and you get the walkthrough before it runs.
