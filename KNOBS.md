# KNOBS: the numbers, what they cost, and how far they can go

Every size and limit in the run. **Model: Nemotron-3.5-Lightning-30B-A3B only** (DECISIONS #26, 2026-11-24). Boot time, judge cost and tool sizes are **measured** (stage 0 and the stage 1 probes); costs come from `python3 scripts/cost_model.py`; what's still estimated is in §6.

## 1. The numbers

| Knob | What it means | Mercor | Tool default | **Ours (locked)** | Room to grow |
|---|---|---|---|---|---|
| **Context window** | Max tokens in one attempt, across all turns | 160k train, 262k eval | Tinker trains Nemotron at 64K | **62k** | Up to ~64K at the same price. Past 65,536 the extended model is needed (training costs 1.8×) |
| **Max turns** | Model replies before the attempt is cut | 100 train, 250 eval | 10 | **30** (was 20; stage 1a: a third of attempts ran out of turns with context to spare) | the 62k context cap, not turns, now bounds cost |
| **Tokens per reply (cap)** | Most the model may write in one reply, thinking included | 50k | 8,192 | **8k** (average assumed ~800) | Raising the cap is free; cost follows real usage |
| **Tool-result cap** | Most text one tool call returns | 42,000 chars | 16,384 chars | **16,000 chars ≈ 4k tokens** (stage 1a average ~1,000 tokens per turn) | 42k chars needs a ≥100k context |
| **Tool definitions** | Tool schemas sent in every prompt | full set | — | **`bash` + `python` + `submit_answer`, ~0.5k tokens + ~300-token data map** (O5) | **Measured:** v1.1's 74 MCP tools = **≈32k tokens the model sees** (67k counting output schemas, which the model never sees); the apps' compact mode = ≈22k; 88% is argument schemas |
| **Wrap-up nudge** | "Almost out of context" notice | at 20% remaining | none | **once, at 80% used** | — |
| **Batch** | Tasks per step × attempts per task | 16 × 16 | 8 × 4 | **4 × 8 = 32** | linear; keep 8 per task |
| **Steps** | Weight updates | 267 | 1 epoch | **overfit 15 on 8 tasks; real run 30 (after the stop)** | linear |
| **Eval** | Held-out tasks × passes | 480 × 3 | — | **55 gated tasks × 3**, base and trained | B (noise floor) parked |
| **LoRA rank / LR / clip** | Adapter size, step size, gradient-size cap | full FT, 1e-6, 1.0 | 32, 1e-5, none | **32 / 1e-5 / 1.0 from step 0** | LR 3e-5 if flat |
| **Judge** | Grades each rubric line | Gemini | DeepSeek V4.1 Flash (Fireworks) | **DeepSeek V4.1 Flash via Sarvam, T 0.1, 90 s per call, 2 retries** | — |
| **Sandbox** | Modal container per attempt | 2 CPU / 4 GB | task: 2 CPU / 8 GB | **reserve 0.5 CPU / 1 GiB, cap 2 CPU / 4 GiB** (O5) | **Measured:** ~170 MB in use at rest; Modal bills max(reserved, used) |
| **Timeouts** | Hard stops | agent 3,600 s; tool 600 s | Harbor agent: unlimited | **attempt 20 min; tool 60 s; sample 300 s; judge 90 s; sandbox lifetime 30 min** | scale with turns |

## 2. Where the money goes (per attempt, locked shape, turns merged)

| Price | prefill | sample | train | sandbox | judge | **total** | if turns splinter |
|---|---|---|---|---|---|---|---|
| Nemotron, 50% "limited-time" discount | 0.053 | 0.012 | 0.025 | 0.017 | 0.002 | **$0.110** | $0.486 |
| Nemotron, list price | 0.106 | 0.024 | 0.051 | 0.017 | 0.002 | **$0.200** | $0.952 |

Prefill (re-reading the growing conversation every turn) is the biggest line; the sandbox is ~16% and the judge ~2%. Splintering (#27) would cost ~4.4×, so watch "training examples per attempt" from step 0.

## 3. One knob at a time (from ours)

Each cell is $ per attempt · $ per 32-attempt step. Rows marked *(extended)* don't fit in 62k.

| Change | Context used | Nemotron (50% off) | Nemotron (list) |
|---|---|---|---|
| **Ours** | 58k | 0.110 · 3.5 | 0.200 · 6.4 |
| turns 30 → 40 | 76k (extended) | 0.190 · 6.1 | 0.356 · 11.4 |
| sampled/turn 800 → 1600 | 82k (extended) | 0.183 · 5.8 | 0.346 · 11.1 |
| tool result 1000 → 2000 tokens | 88k (extended) | 0.181 · 5.8 | 0.342 · 10.9 |
| tool block 1k → 22k (apps' compact mode, measured) | 78k (extended) | 0.182 · 5.8 | 0.346 · 11.1 |
| tool block 1k → 32k (all 74 v1.1 tools, measured) | 88k (extended) | 0.207 · 6.6 | 0.395 · 12.6 |
| attempts/task 8 → 16 | 58k | 0.110 · 7.0 | 0.200 · 12.8 |
| tasks/step 4 → 8 | 58k | 0.110 · 7.0 | 0.200 · 12.8 |

## 4. Expansion ladder (whole shapes)

| Shape | Context used | Nemotron (50% off) $/step | Nemotron (list) $/step |
|---|---|---|---|
| A. Earlier conservative: 32k, 16 turns, 8x8 | 24k | 2.7 | 4.6 |
| **B. Ours (locked): 62k, 30 turns, 4x8** | 58k | 3.5 | 6.4 |
| C. Full MCP tools, 20 turns, 4x8 (needs >64k) | 76k (extended) | 4.8 | 9.1 |
| D. Mercor-like episode, 160k, 30 turns, 4x8 | 112k (extended) | 7.9 | 15.2 |
| E. Mercor exact: D at 16x16 | 112k (extended) | 63.3 | 121.7 |

## 5. Stage costs: how the totals are built

Each stage cost is attempts × cost per attempt (§2). A step is 32 attempts.

| Stage | Attempts | Nemotron (50% off) | Nemotron (list) |
|---|---|---|---|
| 0 grader + judge + world checks (spent) | - | $3 | $3 |
| 1a stand-in agent, 140 tasks x1 (done; est. actual) | - | $7 | $7 |
| 1b 4 Tinker attempts | 4 | <$1 | $1 |
| 2 baseline: 16 tasks x 4 | 64 | $7 | $13 |
| 3 overfit: 15 steps x 32 | 480 | $53 | $96 |
| **Total up to the stop (stages 0–3)** | | **≈ $70** | **≈ $120** |
| 4 real run: 30 steps x 32 (after the stop) | 960 | $105 | $192 |
| 5 held-out eval: 55 tasks x 3 passes x (base, trained) | 330 | $36 | $66 |

Wall-clock: at most ~11 minutes per attempt (60 s boot + 30 turns at an assumed 20 s), all 32 in parallel, plus 1–2 minutes of training. Stage 1a's stand-in needed ~2 s per turn (1.1 s model + 0.5 s tool) and 16 turns, so real attempts should be much shorter; 1b measures Tinker's sampling time.

**Costs while nothing runs:** Modal bills only running containers (per second), so idle = $0; the data volume (77 MB) is inside the free 1 TiB. Every world sandbox has a 30-minute lifetime, so an orphan can't bill for long. Tinker bills tokens, plus **$0.10/GB/month for saved checkpoints**: delete old ones after a stage.

## 6. Assumptions still unmeasured (stages 1–2 measure them)

| Assumption | Value used | Measured in | If it's wrong |
|---|---|---|---|
| Turns merge into one training example | **verified in 1b**: 4/4 attempts = 1 example | — | ×4 if an empty-thinking turn splits |
| Seconds per turn | 20 s | stage 1a / 2 | linear in the sandbox line |
| Prompt-cache hit rate | 90% → **measured 91%** (stage 2 extra probe, 562 calls) | — | at 0%, prefill ≈ 2.3× |
| Average sampled / observed tokens per turn | 800 / 1,000 (1b Nemotron: ~570 mean sampled; 1a: ~1,000 observed) | stage 2 | see §3 |
| Sandbox memory under real agent load | well under 4 GB (170 MB at rest) | stage 1a | raise the cap, not the reservation |
| Failed attempts needing a retry | not modelled | stage 1 | add 5–10% |
| Nemotron price | 50% "limited-time" discount | — | list price is +68% per attempt |

**Measured (no longer assumptions):**
- world boot: 44–48 s (with or without network)
- grading: median 4 s per answer, p90 11 s
- judge: ~₹0.04 per rubric line
- judge noise: 0.4% of verdicts flip on regrading
- tool surface: 74 tools ≈ 32k model-visible tokens; one MCP call ≈ 14 s; one direct command ≈ 0.5 s
- our system prompt + 3 tools in Nemotron's format: 956 tokens
- Tinker (1b): ~3–5 s per short Nemotron reply, ~200 tokens/s; sampler and trainer log-probabilities identical
- Stage 2 (64 Nemotron attempts): median 12 turns, 24k final tokens, 553 sampled tokens per turn on average; **Tinker ~$0.032 per attempt** (~$0.045 all-in), so the 30-full-turn shape above is an upper bound
- Stage 2 extra probe (32 attempts, cache hits recorded): **91% prefix-cache hits**; actual Tinker sampling **$0.011 per attempt**, + ~$0.007 to train those tokens; ≈ **$0.025 per attempt all-in**
