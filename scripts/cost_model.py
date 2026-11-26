"""Cost of one attempt, one step and each stage. Prints the tables used in KNOBS.md.

    python3 scripts/cost_model.py              # print the tables
    python3 scripts/cost_model.py --knobs      # rewrite KNOBS.md sections 2-5 from these numbers

Billing model (Tinker docs + reports/D_training.md §6.1):
  * Each turn re-sends the whole conversation as the prompt (prefill). Tokens seen for the first
    time pay full prefill; re-sent tokens hit the prompt cache for a fraction HIT, at the cached rate.
  * Sampled tokens pay the sample rate.
  * Training bills EVERY token of every training example (prompt included). Merged episode = one
    example of C tokens; splintered = sum of all prompts plus samples.
  * Above 65,536 tokens the model needs its extended-context variant (train price ~1.8x).
  * Sandbox: one Modal world container per attempt. Judge: flat per attempt.
Assumptions marked ASSUMED are unmeasured; stages 0-2 measure them (KNOBS.md §5).
"""

# USD per 1M tokens: prefill, cached prefill, sample, train (<=64K), train (extended context)
MODELS = {
    "Nemotron-Lightning (50% off)": (0.184, 0.0368, 0.495, 0.44, 0.80),
    "Nemotron-Lightning (list)":    (0.368, 0.0736, 0.990, 0.88, 1.60),  # extended price ASSUMED = 2x discount
}
HIT = 0.90             # ASSUMED share of re-sent prompt tokens that hit Tinker's cache
SBX_RATE = 0.5 * 0.00003942 + 1 * 0.00000667  # Modal sandbox (3x list): reserve 0.5 core + 1 GiB (O5); bursts above it not modelled
BOOT_S = 60            # MEASURED in stage 1a: world ready in ~59 s once its image is cached
SEC_PER_TURN = 20      # ASSUMED model latency + tool execution per turn
JUDGE = 0.002          # MEASURED: DeepSeek V4.1 Flash via Sarvam, ~Rs0.04 per rubric line x ~4 lines
FIXED_PROMPT = 2500    # ASSUMED system prompt + task instruction tokens
EXT_LIMIT = 65536


def episode(tool_block, turns, gen_per_turn, obs_per_turn):
    """Final context C, sum of prompts S, first-time prompt tokens N, sampled tokens O."""
    p0 = FIXED_PROMPT + tool_block
    step = gen_per_turn + obs_per_turn
    C = p0 + turns * step
    S = turns * p0 + step * turns * (turns - 1) / 2
    N = p0 + (turns - 1) * step
    O = turns * gen_per_turn
    return C, S, N, O


def attempt_cost(model, tool_block, turns, gen, obs, merged=True):
    pre, cac, samp, tr, tr_ext = MODELS[model]
    C, S, N, O = episode(tool_block, turns, gen, obs)
    R = S - N
    prefill = (N + (1 - HIT) * R) * pre / 1e6 + HIT * R * cac / 1e6
    sample = O * samp / 1e6
    train = (C if merged else S + O) * (tr_ext if C > EXT_LIMIT else tr) / 1e6
    sandbox = (BOOT_S + turns * SEC_PER_TURN) * SBX_RATE
    return dict(C=C, prefill=prefill, sample=sample, train=train, sandbox=sandbox, judge=JUDGE,
                total=prefill + sample + train + sandbox + JUDGE,
                minutes=(BOOT_S + turns * SEC_PER_TURN) / 60)


# Locked shape (DECISIONS #23, #25, #33): 62k cap, 30 turns; ~800 sampled (ASSUMED for Nemotron; the GLM stand-in
# sampled ~280) and ~1,000 observed tokens per turn (MEASURED in stage 1a); 3 tools + data map ~1k tokens.
# (label, tool_block, turns, gen/turn, obs/turn, tasks/step, attempts/task)
OURS = ("Ours (locked): 62k cap, 30 turns", 1000, 30, 800, 1000, 4, 8)
SENSITIVITY = [
    OURS,
    ("turns 30 -> 40",                    1000, 40, 800, 1000, 4, 8),
    ("sampled/turn 800 -> 1600",          1000, 30, 1600, 1000, 4, 8),
    ("tool result 1000 -> 2000 tokens",   1000, 30, 800, 2000, 4, 8),
    ("tool block 1k -> 22k (apps' compact mode, measured)", 22000, 30, 800, 1000, 4, 8),
    ("tool block 1k -> 32k (all 74 v1.1 tools, measured)",   32000, 30, 800, 1000, 4, 8),
    ("attempts/task 8 -> 16",             1000, 30, 800, 1000, 4, 16),
    ("tasks/step 4 -> 8",                 1000, 30, 800, 1000, 8, 8),
]
LADDER = [
    ("A. Earlier conservative: 32k, 16 turns, 8x8", 4000, 16, 500, 600, 8, 8),
    ("B. Ours (locked): 62k, 30 turns, 4x8",        1000, 30, 800, 1000, 4, 8),
    ("C. Full MCP tools, 20 turns, 4x8 (needs >64k)", 32000, 20, 800, 1300, 4, 8),
    ("D. Mercor-like episode, 160k, 30 turns, 4x8", 32000, 30, 800, 1800, 4, 8),
    ("E. Mercor exact: D at 16x16",                 32000, 30, 800, 1800, 16, 16),
]
# Stage plan (DECISIONS stage table): attempts per stage
STAGES = [
    ("0    grader + judge + world checks (spent)", None),
    ("1a   stand-in agent, 140 tasks x1 (done; est. actual)", "1a"),
    ("1b   4 Tinker attempts", 4),
    ("2    baseline: 16 tasks x 4", 64),
    ("3    overfit: 15 steps x 32", 15 * 32),
    ("4    real run: 30 steps x 32 (after the stop)", 30 * 32),
    ("5    held-out eval: 55 tasks x 3 passes x (base, trained)", 55 * 3 * 2),
]


def table(rows, names):
    print("| Shape | Context used | " + " | ".join(f"{m}: $/attempt · $/step" for m in names) + " |")
    print("|" + "---|" * (2 + len(names)))
    for label, tb, T, g, o, tasks, G in rows:
        cells = []
        for m in names:
            r = attempt_cost(m, tb, T, g, o)
            cells.append(f"{r['total']:.3f} · {r['total'] * tasks * G:,.1f}")
        C = episode(tb, T, g, o)[0]
        print(f"| {label} | {C/1000:.0f}k{' (extended)' if C > EXT_LIMIT else ''} | " + " | ".join(cells) + " |")


def knobs_markdown() -> str:
    """KNOBS.md sections 2-5, generated so the doc can't drift from this model."""
    N, L = "Nemotron-Lightning (50% off)", "Nemotron-Lightning (list)"
    def cell(m, row):
        r = attempt_cost(m, *row[1:5]); return f"{r['total']:.3f} · {r['total'] * row[5] * row[6]:,.1f}"
    def ctx(row):
        C = episode(*row[1:5])[0]; return f"{C/1000:.0f}k{' (extended)' if C > EXT_LIMIT else ''}"
    out = ["## 2. Where the money goes (per attempt, locked shape, turns merged)", "",
           "| Price | prefill | sample | train | sandbox | judge | **total** | if turns splinter |", "|---|---|---|---|---|---|---|---|"]
    for m, lab in ((N, 'Nemotron, 50% "limited-time" discount'), (L, "Nemotron, list price")):
        r, sp = attempt_cost(m, *OURS[1:5]), attempt_cost(m, *OURS[1:5], merged=False)
        out.append(f"| {lab} | {r['prefill']:.3f} | {r['sample']:.3f} | {r['train']:.3f} | {r['sandbox']:.3f} | "
                   f"{r['judge']:.3f} | **${r['total']:.3f}** | ${sp['total']:.3f} |")
    r = attempt_cost(N, *OURS[1:5])
    out += ["", f"Prefill (re-reading the growing conversation every turn) is the biggest line; the sandbox is ~{r['sandbox']/r['total']:.0%} "
            f"and the judge ~{r['judge']/r['total']:.0%}. Splintering (#27) would cost ~{attempt_cost(N, *OURS[1:5], merged=False)['total']/r['total']:.1f}×, "
            "so watch \"training examples per attempt\" from step 0.", "",
            "## 3. One knob at a time (from ours)", "", "Each cell is $ per attempt · $ per 32-attempt step. Rows marked *(extended)* don't fit in 62k.", "",
            "| Change | Context used | Nemotron (50% off) | Nemotron (list) |", "|---|---|---|---|"]
    for row in SENSITIVITY:
        lab = "**Ours**" if row is OURS else row[0].replace("->", "→")
        out.append(f"| {lab} | {ctx(row)} | {cell(N, row)} | {cell(L, row)} |")
    out += ["", "## 4. Expansion ladder (whole shapes)", "", "| Shape | Context used | Nemotron (50% off) $/step | Nemotron (list) $/step |", "|---|---|---|---|"]
    for row in LADDER:
        a = attempt_cost(N, *row[1:5])["total"] * row[5] * row[6]; b = attempt_cost(L, *row[1:5])["total"] * row[5] * row[6]
        lab = f"**{row[0]}**" if row[0].startswith("B.") else row[0]
        out.append(f"| {lab} | {ctx(row)} | {a:.1f} | {b:.1f} |")
    out += ["", "## 5. Stage costs: how the totals are built", "", "Each stage cost is attempts × cost per attempt (§2). A step is 32 attempts.", "",
            "| Stage | Attempts | Nemotron (50% off) | Nemotron (list) |", "|---|---|---|---|"]
    tot = {N: 0.0, L: 0.0}
    for label, n in STAGES:
        v = {m: (3.0 if n is None else 7.0 if n == "1a" else n * attempt_cost(m, *OURS[1:5])["total"]) for m in (N, L)}
        key, rest = label.split(None, 1)
        if key in ("0", "1a", "1b", "2", "3"):
            for m in v:
                tot[m] += v[m]
        f = lambda x: "<$1" if x < 0.5 else f"${x:,.0f}"
        out.append(f"| {key} {rest} | {n if isinstance(n, int) else '-'} | {f(v[N])} | {f(v[L])} |")
        if key == "3":
            out.append(f"| **Total up to the stop (stages 0–3)** | | **≈ ${tot[N]:,.0f}** | **≈ ${tot[L]:,.0f}** |")
    return "\n".join(out) + "\n\n"


if __name__ == "__main__":
    import sys
    if "--knobs" in sys.argv:
        from pathlib import Path
        k = Path(__file__).parents[1] / "KNOBS.md"; t = k.read_text()
        a, b = t.index("## 2. Where the money goes"), t.index("Wall-clock: about")
        k.write_text(t[:a] + knobs_markdown() + t[b:]); print("KNOBS.md sections 2-5 rewritten"); sys.exit()
    names = list(MODELS)
    print("## Breakdown per attempt, locked shape (turns merged)\n")
    print("| Model | prefill | sample | train | sandbox | judge | **total** | splintered |")
    print("|---|---|---|---|---|---|---|---|")
    for m in names:
        r, s = attempt_cost(m, *OURS[1:5]), attempt_cost(m, *OURS[1:5], merged=False)
        print(f"| {m} | {r['prefill']:.3f} | {r['sample']:.3f} | {r['train']:.3f} | {r['sandbox']:.3f} | "
              f"{r['judge']:.3f} | **{r['total']:.3f}** | {s['total']:.3f} |")
    print("\n## One knob at a time (from ours)\n")
    table(SENSITIVITY, names)
    print("\n## Expansion ladder\n")
    table(LADDER, names)
    print("\n## Stage costs\n")
    pick = ["Nemotron-Lightning (50% off)", "Nemotron-Lightning (list)"]
    per = {m: attempt_cost(m, *OURS[1:5])["total"] for m in pick}
    print("| Stage | attempts | " + " | ".join(pick) + " |")
    print("|---|---|---|---|")
    tot = {m: 0.0 for m in pick}
    for label, n in STAGES:
        if n is None:
            vals = {m: 3.0 for m in pick}
        elif n == "1a":
            vals = {m: 7.0 for m in pick}
        else:
            vals = {m: n * per[m] for m in pick}
        if label[:2].strip() in ("0", "1a", "1b", "2", "3"):
            for m in pick:
                tot[m] += vals[m]
        print(f"| {label} | {n if isinstance(n, int) else '-'} | " + " | ".join(f"${vals[m]:,.0f}" for m in pick) + " |")
    print("| **Total up to the stop (stages 0-3)** | | " + " | ".join(f"**${tot[m]:,.0f}**" for m in pick) + " |")
    r = attempt_cost(pick[0], *OURS[1:5])
    print(f"\nWall-clock per attempt ≈ {r['minutes']:.1f} min; a sync step ≈ that plus ~1-2 min training.")
