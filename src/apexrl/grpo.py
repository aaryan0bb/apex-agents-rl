"""The bookkeeping between "32 graded attempts" and "training data" (DECISIONS #19, #30, #33, #36).

  group_advantages(rewards)  one task's attempts -> one advantage per attempt (reward minus the group mean)
  schedule(tasks, ...)       which tasks each training step plays
  attempt_cost / train_cost  dollars, from measured token counts (prices in KNOBS.md)

Pure Python, no Tinker or Modal: easy to read and to test.
"""

from __future__ import annotations

import random

TOL = 1e-6      # rewards closer than this count as equal: the group has no contrast (#36)

# USD per 1M tokens, Nemotron-3.5-Lightning at Tinker's 50% discount (KNOBS.md)
PREFILL, CACHED, SAMPLE, TRAIN = 0.184, 0.0368, 0.495, 0.44
SANDBOX_PER_S = 0.5 * 0.00003942 + 1 * 0.00000667   # Modal sandbox: 0.5 CPU + 1 GiB reserved (#11)
JUDGE_PER_ATTEMPT = 0.0025                          # ~5 rubric lines x ~Rs 0.04 (stage 0)


def group_advantages(rewards: list[float | None], keep_constant: bool = False) -> tuple[list[float | None], str]:
    """Rewards of one task's attempts (None = the attempt failed: infrastructure or grading) -> advantages.

    advantage = reward - mean(rewards of the graded siblings), no division by the std (#30).
    Failed attempts get None: no gradient, and they are left out of the mean (#19).
    Returns (advantages, status):
      "used"      the group trains
      "too_few"   fewer than half the attempts were graded: the whole group is dropped (#19)
      "constant"  every graded attempt scored the same: all advantages would be 0, so it is dropped (#36);
                  with keep_constant=True (smoke test only) it is kept with advantage 0, which trains nothing
    """
    graded = [r for r in rewards if r is not None]
    if len(graded) < max(2, len(rewards) // 2):
        return [None] * len(rewards), "too_few"
    if max(graded) - min(graded) < TOL and not keep_constant:
        return [None] * len(rewards), "constant"
    mean = sum(graded) / len(graded)
    return [None if r is None else r - mean for r in rewards], "used"


def schedule(tasks: list[str], steps: int, per_step: int, seed: int = 7) -> list[list[str]]:
    """Each round shuffles the tasks and deals them out `per_step` at a time, so every task is played once per
    round. 8 tasks, 4 per step: a round is 2 steps; 15 steps give 4 tasks 8 visits and 4 tasks 7."""
    rng, plan = random.Random(seed), []
    while len(plan) < steps:
        order = list(tasks)
        rng.shuffle(order)
        plan += [order[i:i + per_step] for i in range(0, len(order), per_step)]
    return plan[:steps]


def attempt_cost(rec: dict) -> float:
    """Sampling (cache hits at the cached rate) + sandbox seconds + judge, for one attempt record."""
    calls = rec.get("sampler_calls") or []
    prompt = sum(c["prompt"] for c in calls)
    cached = sum(c.get("cached", 0) for c in calls)
    sampled = sum(c["sampled"] for c in calls)
    tinker_usd = ((prompt - cached) * PREFILL + cached * CACHED + sampled * SAMPLE) / 1e6
    return tinker_usd + rec.get("secs", 0) * SANDBOX_PER_S + (JUDGE_PER_ATTEMPT if rec.get("criteria") else 0)


def train_cost(tokens: int) -> float:
    """One forward_backward over `tokens` tokens."""
    return tokens * TRAIN / 1e6
