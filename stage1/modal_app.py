"""Stage 1a on Modal: a stand-in agent (GLM 5.3 Flash via Sarvam) attempts tasks with our harness.

    PYTHONPATH=src modal run stage1/modal_app.py::smoke                 # 1 task, prints the transcript (~$0.02)
    PYTHONPATH=src modal run stage1/modal_app.py::smoke --n 3           # first 3 training tasks
    PYTHONPATH=src modal run stage1/modal_app.py::prepull               # cache all 31 world images once
    PYTHONPATH=src modal run stage1/modal_app.py::env_check             # free: Tinker image + Nemotron renderer + prompt size
    PYTHONPATH=src modal run stage1/modal_app.py::stage1b               # 4 Nemotron attempts on Tinker (~$1)
    PYTHONPATH=src modal run --detach stage1/modal_app.py::stage2       # stage 2 baseline: 16 tasks x 4 (~$7)
    PYTHONPATH=src modal run --detach stage1/modal_app.py::stage2_more  # stage 2 extra: 8 tasks x 4 (~$1.50)
    PYTHONPATH=src modal run --detach stage1/modal_app.py::proxy_run    # all 140 gated training tasks x1 (~$7)
    PYTHONPATH=src modal run --detach stage1/modal_app.py::proxy_run --tag proxy2 --which all   # + 55 held-out

What it tests (DECISIONS stage 1a): the harness end to end (boot, tools, limits, grading), which tasks' data the
code-first tools can't reach, real memory and seconds per turn. It trains nothing and doesn't touch Tinker.

Per attempt (function `attempt`): boot the task's world (src/apexrl/world.py), run the loop
(src/apexrl/agent.py), grade the answer with Mercor's grader (`grade_answer`, src/apexrl/grading.py).
Everything runs on Modal; the laptop only launches and writes the returned records to stage1/results/. Each record
is also saved on the volume at runs/stage1-<tag>/<slug>.json, so a detached run survives the laptop.
"""

import json
import os
import time
from collections import Counter
from pathlib import Path

import modal

APP = modal.App("apexrl-stage1")
VOL = modal.Volume.from_name("apexrl-data")
SECRET = modal.Secret.from_name("apexrl-judge")   # Sarvam key + OpenAI-compatible base URL (agent and judge)
VERIFIER_IMAGE = ("public.ecr.aws/k4t1e3r5/harbor-hub@sha256:"
                  "fe6b7889a2cb63fc170d66fa5f99877afa985b9637baa35050b7a18a1b6deb62")
grader_image = modal.Image.from_registry(VERIFIER_IMAGE).add_local_python_source("apexrl")
driver_image = (modal.Image.debian_slim(python_version="3.12")
                .pip_install("httpx==0.28.1")
                .add_local_python_source("apexrl"))
TINKER_SECRET = modal.Secret.from_name("apexrl-tinker")   # TINKER_API_KEY
COOKBOOK = Path(__file__).parents[1] / "external" / "tinker-cookbook"   # pinned 8bf7dd61 (external/PINS.txt)
tinker_image = (modal.Image.debian_slim(python_version="3.12")
                .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
                .add_local_dir(str(COOKBOOK), "/opt/tinker-cookbook", copy=True,
                               ignore=[".git", "**/__pycache__", "**/*.pyc"])
                .run_commands("SETUPTOOLS_SCM_PRETEND_VERSION=0.1.dev1+g8bf7dd619 pip install /opt/tinker-cookbook httpx==0.28.1")
                .add_local_python_source("apexrl"))
STAND_IN = "glm5.3-flash"
RESULTS = Path(__file__).parent / "results"
ROOT = Path(__file__).parents[1]


@APP.function(image=grader_image, volumes={"/data": VOL}, secrets=[SECRET],
              timeout=1800, cpu=1.0, memory=2048, max_containers=24, retries=0)
def grade_answer(slug: str, answer: str, tag: str = "", messages: list | None = None) -> dict:
    from apexrl.grading import grade
    return grade(slug, answer, tag, messages)


@APP.function(image=driver_image, volumes={"/data": VOL}, secrets=[SECRET],
              timeout=2400, cpu=0.25, memory=512, max_containers=40, retries=0)
async def attempt(slug: str, model: str = STAND_IN, tag: str = "") -> dict:
    """One attempt on one task: boot world -> agent loop -> grade. Infra failures come back as `error`
    (the attempt is dropped, DECISIONS #19); a missing answer scores 0 without a judge call (#21)."""
    from apexrl.agent import run_openai_attempt
    from apexrl.world import World
    rec = {"slug": slug, "tag": tag, "reward": None, "error": None}
    instruction = Path(f"/data/apex-agents-1-1/{slug}/instruction.md").read_text()
    world = World(slug)
    try:
        app = await modal.App.lookup.aio("apexrl-stage1", create_if_missing=True)
        await world.start(app)
        rec["world"] = dict(world.timings, python=world.python)
        rec.update(await run_openai_attempt(world, instruction, model=model,
                                            base_url=os.environ["OPENAI_BASE_URL"], api_key=os.environ["OPENAI_API_KEY"]))
        rec["mem_peak_mb"] = await world.mem_peak_mb()
    except Exception as e:
        rec["error"] = f"infra: {e!r}"[:800]
    finally:
        await world.close()
    if rec["error"] is None:
        if rec.get("answer"):
            g = await grade_answer.remote.aio(slug, rec["answer"], tag)
            rec["reward"], rec["criteria"] = g["reward"], g["criteria"]
            if g["error"]:
                rec["error"] = f"grading: {g['error']}"
        else:
            rec["reward"] = 0.0
    # Durable copy on the volume, so a run survives the laptop disconnecting (modal volume get apexrl-data runs/).
    out = Path(f"/data/runs/stage1-{tag or 'adhoc'}")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{slug}.json").write_text(json.dumps(rec))
    await VOL.commit.aio()
    return rec


@APP.function(image=tinker_image, timeout=900)
def tinker_env_check() -> dict:
    """Free check (no Tinker calls): image builds, cookbook imports, Nemotron tokenizer + our renderer load,
    and how many tokens our system prompt + 3 tool definitions really are in Nemotron's format."""
    from apexrl.agent import Limits, SYSTEM_PROMPT
    from apexrl.tinker_env import MODEL, NemotronPreserveTrim
    from apexrl.tools import Bash, Python, SubmitAnswer
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    renderer = NemotronPreserveTrim(get_tokenizer(MODEL))
    specs = [Bash(None).to_spec(), Python(None).to_spec(), SubmitAnswer().to_spec()]
    prefix = renderer.create_conversation_prefix_with_tools(
        tools=specs, system_prompt=SYSTEM_PROMPT.format(max_turns=Limits().max_turns))
    full = renderer.build_generation_prompt(prefix + [{"role": "user", "content": "x"}])
    bare = renderer.build_generation_prompt([{"role": "user", "content": "x"}])
    return {"renderer": type(renderer).__name__, "stop": [str(x) for x in renderer.get_stop_sequences()][:4],
            "prompt_tokens_with_system_and_tools": full.length, "bare_user_prompt_tokens": bare.length}


@APP.function(image=tinker_image, volumes={"/data": VOL}, secrets=[SECRET, TINKER_SECRET],
              timeout=3600, cpu=2.0, memory=4096, retries=0)
async def tinker_probe(slugs: list[str], kl: bool = True, tag: str = "1b") -> dict:
    """Stage 1b: Nemotron on Tinker plays one attempt per task with the same world, tools and limits; then each
    attempt is turned into training examples (counted), and Tinker's trainer recomputes the log-probabilities of
    every sampled token so they can be compared with the sampler's (one forward pass, no weight update)."""
    import asyncio
    import tinker
    from tinker_cookbook.completers import TinkerTokenCompleter, TokenCompleter
    from tinker_cookbook.rl.data_processing import _flatten_chunks, _is_prefix, trajectory_to_data
    from tinker_cookbook.rl.metrics import compute_kl_sample_train
    from tinker_cookbook.rl.rollouts import do_single_rollout
    from tinker_cookbook.rl.train import _remove_mask
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    from apexrl.agent import Limits
    from apexrl.tinker_env import CONTEXT_WINDOW, MODEL, NemotronPreserveTrim, make_env
    from apexrl.world import World

    limits = Limits()
    svc = tinker.ServiceClient()
    names = [getattr(m, "model_name", str(m)) for m in svc.get_server_capabilities().supported_models]
    base = next((n for n in names if "Nemotron-3.5-Lightning" in n and ":peft" not in n), MODEL)
    training_client = await svc.create_lora_training_client(base_model=base, rank=32).result_async()
    sampling_client = await training_client.save_weights_and_get_sampling_client().result_async()
    renderer = NemotronPreserveTrim(get_tokenizer(MODEL))
    app = await modal.App.lookup.aio("apexrl-stage1", create_if_missing=True)

    class Timed(TokenCompleter):
        """The cookbook's Tinker sampler, plus a log of every call (prompt length, sampled tokens, seconds)."""
        def __init__(self):
            self.inner = TinkerTokenCompleter(sampling_client, max_tokens=limits.reply_tokens,
                                              temperature=1.0, context_window=CONTEXT_WINDOW)
            self.calls = []

        async def __call__(self, model_input, stop, **kw):
            t0 = time.time()
            r = await self.inner(model_input, stop, **kw)
            self.calls.append({"prompt": model_input.length, "sampled": len(r.tokens), "secs": round(time.time() - t0, 1),
                               "cached": r.prompt_cache_hit_tokens})   # prompt tokens Tinker billed as cache hits
            return r

    async def one(idx: int, slug: str):
        rec, data = {"slug": slug, "idx": idx, "error": None}, []
        world, timed, t0 = World(slug), Timed(), time.time()
        try:
            await world.start(app)
            rec["boot_s"] = world.timings.get("ready_s")
            instruction = Path(f"/data/apex-agents-1-1/{slug}/instruction.md").read_text()

            async def grade(answer: str) -> dict:
                return await grade_answer.remote.aio(slug, answer, tag)

            env, menv, glog = make_env(world, instruction, renderer, grade, limits)
            traj = await do_single_rollout(timed, env)
            data = trajectory_to_data(traj, traj_advantage=0.0)
            # where a new training example started (the next prompt did not extend the previous tokens)
            acc, breaks, break_text = [], [], []
            dec = renderer.tokenizer.decode
            for i, tr in enumerate(traj.transitions):
                ob = _flatten_chunks(tr.ob.chunks)
                if acc and not _is_prefix(acc, ob):
                    breaks.append(i)
                    j = next((k for k in range(min(len(acc), len(ob))) if acc[k] != ob[k]), min(len(acc), len(ob)))
                    ints = lambda xs: [x for x in xs if isinstance(x, int)]
                    break_text.append({"turn": i, "pos": j, "sampled": dec(ints(acc[max(0, j - 60):j + 60])),
                                       "rerendered": dec(ints(ob[max(0, j - 60):j + 60]))})
                    acc = []
                acc = (acc + ob[len(acc):] if acc else list(ob)) + list(tr.ac.tokens)
            history = menv.history
            thinking = [sum(len(p.get("thinking", "")) for p in (m.get("content") or []) if isinstance(p, dict)
                            and p.get("type") == "thinking") for m in history if m.get("role") == "assistant"]
            rec.update({
                "turns": len(traj.transitions), "stop_reason": str(traj.stop_reason),
                "reward": glog.get("reward"), "grading_error": glog.get("error"), "answer": glog.get("answer", ""),
                "criteria": glog.get("criteria", []), "nudged": env.nudged, "append_only_fallbacks": env.fallbacks,
                "training_examples": len(data), "example_tokens": [d.model_input.length for d in data],
                "new_example_at_turns": breaks, "break_text": break_text,
                "thinking_chars_per_turn": thinking, "empty_thinking_turns": sum(1 for x in thinking if x == 0),
                "sampler_calls": timed.calls,
                "reply_cap_hits": sum(c["sampled"] >= limits.reply_tokens for c in timed.calls),
                "tool_calls": sum(len(m.get("tool_calls") or []) for m in history if m.get("role") == "assistant"),
                "metrics": {k: v for tr in traj.transitions for k, v in (tr.metrics or {}).items()},
                "messages": json.loads(json.dumps(history, default=str)),
            })
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"[:800]
        finally:
            await world.close()
        rec["secs"] = round(time.time() - t0, 1)
        out_dir = Path(f"/data/runs/{tag}")           # durable copy, in case the laptop disconnects
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{slug}__{idx}.json").write_text(json.dumps(rec))
        await VOL.commit.aio()
        return rec, data

    results = await asyncio.gather(*[one(i, s) for i, s in enumerate(slugs)])
    out = {"base_model": base, "renderer": type(renderer).__name__, "attempts": [r for r, _ in results]}
    all_data = [d for _, ds in results for d in ds]
    if all_data and kl:   # trainer vs sampler on the same tokens: one forward pass, no weight update
        fwd = await training_client.forward([_remove_mask(d) for d in all_data], loss_fn="importance_sampling").result_async()
        logprobs = [o["logprobs"].to_torch() for o in fwd.loss_fn_outputs]
        out["kl_all"] = compute_kl_sample_train(all_data, logprobs)
        i = 0
        for rec, ds in results:
            if ds:
                rec["kl"] = compute_kl_sample_train(ds, logprobs[i:i + len(ds)])
                i += len(ds)
    return out


def _train_slugs() -> list[str]:
    return json.loads((ROOT / "splits" / "v1.1_split.json").read_text())["train_gated"]


def _line(r: dict) -> str:
    calls = [c for t in r.get("turns", []) for c in t["calls"]]
    tool_secs = [c["tool_secs"] for c in calls if "tool_secs" in c]
    return (f"{r['slug'][:34]:34s} reward={r['reward']} end={r.get('end_reason')} turns={r.get('n_turns')} "
            f"calls={len(calls)} tool_s/call={sum(tool_secs)/max(1, len(tool_secs)):.1f} "
            f"boot={r.get('world', {}).get('ready_s')}s total={r.get('secs')}s mem_peak={r.get('mem_peak_mb')}MB "
            f"err={(r['error'] or '')[:120]}")


@APP.local_entrypoint()
def smoke(n: int = 1):
    """First n training tasks; prints a readable transcript of each."""
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "smoke.jsonl", "a") as f:
        for r in attempt.map(_train_slugs()[:n], kwargs={"tag": "smoke"}, order_outputs=False):
            f.write(json.dumps(r) + "\n")
            print("\n" + "=" * 100 + "\n" + _line(r))
            for m in r.get("messages", [])[1:]:
                body = m.get("content") or ""
                if m.get("tool_calls"):
                    body += "".join(f"\n  -> {c['function']['name']}: {c['function']['arguments'][:400]}"
                                    for c in m["tool_calls"])
                print(f"--- {m['role']}: {body[:900]}")
            print("ANSWER:", (r.get("answer") or "")[:600])
            for c in r.get("criteria", []):
                print("  criterion:", c["score"], c["status"], c["values"][:200])


@APP.local_entrypoint()
def env_check():
    print(json.dumps(tinker_env_check.remote(), indent=1))


@APP.local_entrypoint()
def stage1b(n: int = 4):
    """n attempts by Nemotron on Tinker, on tasks the stand-in solved fully in both runs (distinct worlds, mixed
    domains, fewest stand-in turns first). Writes stage1/results/stage1b.json."""
    bank = json.loads((ROOT / "splits" / "task_bank.json").read_text())
    core = json.loads((ROOT / "splits" / "v1.1_split.json").read_text())["train_pool_core"]
    turns = {json.loads(l)["slug"]: json.loads(l).get("n_turns", 99) for l in open(RESULTS / "proxy2.jsonl")}
    full = sorted((s for s in core if all(v["reward"] == 1 for v in bank[s]["stand_in"].values())), key=lambda s: turns.get(s, 99))
    picked, worlds, domains = [], set(), Counter()
    for s in full:
        if bank[s]["world_id"] not in worlds and domains[bank[s]["domain"]] < (n + 2) // 3:
            picked.append(s); worlds.add(bank[s]["world_id"]); domains[bank[s]["domain"]] += 1
        if len(picked) == n:
            break
    print("tasks:", picked)
    out = tinker_probe.remote(picked)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "stage1b.json").write_text(json.dumps(out, indent=1))
    print("base model:", out["base_model"], "| renderer:", out["renderer"])
    for r in out["attempts"]:
        calls = r.get("sampler_calls", [])
        print(f"{r['slug'][:34]:34s} reward={r.get('reward')} turns={r.get('turns')} stop={r.get('stop_reason')} "
              f"examples={r.get('training_examples')} tokens={r.get('example_tokens')} breaks_at={r.get('new_example_at_turns')} "
              f"empty_think={r.get('empty_thinking_turns')} cap_hits={r.get('reply_cap_hits')} "
              f"s/call={sum(c['secs'] for c in calls)/max(1,len(calls)):.1f} sampled/turn={sum(c['sampled'] for c in calls)/max(1,len(calls)):.0f} "
              f"err={(r.get('error') or '')[:150]}")
        if r.get("kl"):
            print("   kl:", {k.split('/')[-1]: round(v, 5) for k, v in r["kl"].items()})
    if out.get("kl_all"):
        print("ALL kl:", {k.split('/')[-1]: round(v, 5) for k, v in out["kl_all"].items()})


@APP.local_entrypoint()
def stage2(tasks: int = 16, attempts: int = 4):
    """Stage 2 baseline: untrained Nemotron, `attempts` tries on each of `tasks` tasks from the training pool.
    Picks half from the core (stand-in solved twice) and half from the rest, one per world first, domains in
    proportion; skips the 1b tasks. Writes stage2/results/baseline.json (+ runs/stage2/ on the volume)."""
    import random
    bank = json.loads((ROOT / "splits" / "task_bank.json").read_text())
    sp = json.loads((ROOT / "splits" / "v1.1_split.json").read_text())
    done_1b = {r["slug"] for r in json.loads((RESULTS / "stage1b.json").read_text())["attempts"]}
    core = [s for s in sp["train_pool_core"] if s not in done_1b]
    rest = [s for s in sp["train_pool"] if s not in sp["train_pool_core"] and s not in done_1b]
    rng = random.Random(7)
    rng.shuffle(core); rng.shuffle(rest)
    quota = Counter({"law": round(tasks * 38 / 82), "management-consulting": round(tasks * 24 / 82)})
    quota["investment-banking"] = tasks - sum(quota.values())
    picked, worlds, doms = [], set(), Counter()
    for pool, n in ((core, tasks // 2), (rest, tasks - tasks // 2)):
        got = 0
        for relax in (False, True):          # one task per world first, then allow repeats if needed
            for s in pool:
                d, w = bank[s]["domain"], bank[s]["world_id"]
                if got < n and s not in picked and doms[d] < quota[d] and (relax or w not in worlds):
                    picked.append(s); worlds.add(w); doms[d] += 1; got += 1
    print(f"{len(picked)} tasks, {len(worlds)} worlds, domains {dict(doms)}")
    out = tinker_probe.remote([s for s in picked for _ in range(attempts)], kl=False, tag="stage2")
    res = ROOT / "stage2" / "results"
    res.mkdir(parents=True, exist_ok=True)
    out["tasks"] = picked
    (res / "baseline.json").write_text(json.dumps(out, indent=1))
    by = {}
    for r in out["attempts"]:
        by.setdefault(r["slug"], []).append(r)
    for s, rs in by.items():
        rw = [r.get("reward") for r in rs]
        print(f"{s[:36]:36s} rewards={rw} examples={[r.get('training_examples') for r in rs]} "
              f"tools={[r.get('tool_calls') for r in rs]} err={[(r.get('error') or '')[:40] for r in rs if r.get('error')]}")


@APP.local_entrypoint()
def stage2_more(tasks: int = 8, attempts: int = 4):
    """Stage 2, extra probe to reach the gate (>= 8 mixed tasks). `tasks` more pool tasks, one per world, only from
    worlds with no mixed task yet, so every new mixed task can enter the overfit set (one per world). Order: worlds
    not tried yet first, then domains by their mixed share in the first probe, then core tasks; at most one banking
    task (0 of 4 were mixed). Writes stage2/results/baseline_more.json (+ runs/stage2-more/ on the volume)."""
    import random
    bank = json.loads((ROOT / "splits" / "task_bank.json").read_text())
    sp = json.loads((ROOT / "splits" / "v1.1_split.json").read_text())
    res = ROOT / "stage2" / "results"
    first = json.loads((res / "baseline.json").read_text())
    done_1b = {r["slug"] for r in json.loads((RESULTS / "stage1b.json").read_text())["attempts"]}
    rewards = {}
    for r in first["attempts"]:
        if not (r.get("error") or r.get("grading_error")):
            rewards.setdefault(r["slug"], []).append(r.get("reward") or 0.0)
    mixed = {s for s, rw in rewards.items() if len({round(x, 6) for x in rw}) > 1}
    share = {d: sum(bank[s]["domain"] == d for s in mixed) / max(1, sum(bank[s]["domain"] == d for s in rewards))
             for d in {bank[s]["domain"] for s in rewards}}
    mixed_worlds = {bank[s]["world_id"] for s in mixed}
    tried_worlds = {bank[s]["world_id"] for s in first["tasks"]}
    core = set(sp["train_pool_core"])
    cands = [s for s in sp["train_pool"] if s not in set(first["tasks"]) | done_1b
             and bank[s]["world_id"] not in mixed_worlds]
    random.Random(7).shuffle(cands)
    cands.sort(key=lambda s: (bank[s]["world_id"] in tried_worlds, -share.get(bank[s]["domain"], 0), s not in core))
    picked, worlds, doms = [], set(), Counter()
    for s in cands:
        d, w = bank[s]["domain"], bank[s]["world_id"]
        if len(picked) < tasks and w not in worlds and not (d == "investment-banking" and doms[d] >= 1):
            picked.append(s); worlds.add(w); doms[d] += 1
    print(f"mixed share by domain (first probe): { {d: round(v, 2) for d, v in share.items()} }")
    print(f"{len(picked)} tasks, {len(worlds)} worlds, domains {dict(doms)}, "
          f"new worlds {sum(bank[s]['world_id'] not in tried_worlds for s in picked)}, core {sum(s in core for s in picked)}")
    for s in picked:
        print("   ", s)
    out = tinker_probe.remote([s for s in picked for _ in range(attempts)], kl=False, tag="stage2-more")
    out["tasks"] = picked
    (res / "baseline_more.json").write_text(json.dumps(out, indent=1))
    by = {}
    for r in out["attempts"]:
        by.setdefault(r["slug"], []).append(r)
    for s, rs in by.items():
        print(f"{s[:36]:36s} rewards={[r.get('reward') for r in rs]} examples={[r.get('training_examples') for r in rs]} "
              f"fallbacks={[r.get('append_only_fallbacks') for r in rs]} err={[(r.get('error') or '')[:40] for r in rs if r.get('error')]}")


@APP.local_entrypoint()
def split_diag():
    """Re-run attempts on the tasks that split most in stage 2, recording the text around each split."""
    slugs = ["world221-oa-8-67be0af1", "world-131-jr-1-2930a41b", "world223-smn-02-088bee6c", "world227-sk-task08-b138d09f"]
    out = tinker_probe.remote([s for s in slugs for _ in range(2)], kl=True, tag="split-diag-fixed")
    res = ROOT / "stage2" / "results"
    (res / "split_diag_fixed.json").write_text(json.dumps(out, indent=1))
    for r in out["attempts"]:
        print(f"{r['slug'][:30]} examples={r.get('training_examples')} breaks={r.get('new_example_at_turns')} "
              f"fallbacks={r.get('append_only_fallbacks')} turns={r.get('turns')} reward={r.get('reward')} err={(r.get('error') or '')[:80]}")
    if out.get("kl_all"):
        print("ALL kl:", {k.split('/')[-1]: round(v, 5) for k, v in out["kl_all"].items()})
        for b in r.get("break_text", []):
            print(f"  turn {b['turn']} pos {b['pos']}\n    SAMPLED   : {b['sampled']!r}\n    RERENDERED: {b['rerendered']!r}")


@APP.local_entrypoint()
def prepull():
    """Pull and cache every world image once, so no later sandbox waits minutes for its first pull."""
    from concurrent.futures import ThreadPoolExecutor
    imgs = sorted({t["world_image"] for t in json.loads((ROOT / "splits" / "task_index.json").read_text())})
    def build(ref):
        t = time.time()
        modal.Image.from_registry(ref).build(APP)
        return ref[-12:], round(time.time() - t)
    with ThreadPoolExecutor(16) as ex:
        for ref, secs in ex.map(build, imgs):
            print(f"cached {ref} in {secs}s")
    print(f"{len(imgs)} world images cached")


@APP.local_entrypoint()
def proxy_run(tag: str = "proxy", which: str = "train"):
    """Stand-in agent once per task. which=train (140 gated training tasks) or all (+ 55 held-out).
    Writes stage1/results/<tag>.jsonl as results arrive (and runs/stage1-<tag>/ on the volume)."""
    RESULTS.mkdir(exist_ok=True)
    sp = json.loads((ROOT / "splits" / "v1.1_split.json").read_text())
    slugs = sp["train_gated"] + (sp["held_out_gated"] if which == "all" else [])
    t0, rows = time.time(), []
    with open(RESULTS / f"{tag if tag != 'proxy' else 'proxy_run'}.jsonl", "w") as f:
        for r in attempt.map(slugs, kwargs={"tag": tag}, order_outputs=False):
            f.write(json.dumps(r) + "\n")
            f.flush()
            rows.append(r)
            print(f"[{len(rows)}/{len(slugs)} {time.time()-t0:.0f}s]", _line(r))
    ok = [r for r in rows if r["error"] is None]
    print(f"\n{len(rows)} attempts, {len(ok)} clean, {len(rows) - len(ok)} errors")
    print("end reasons:", Counter(r.get("end_reason") for r in ok))
    if ok:
        print(f"mean reward {sum(r['reward'] for r in ok) / len(ok):.3f}; "
              f"zero {sum(r['reward'] == 0 for r in ok)}, full {sum(r['reward'] == 1 for r in ok)}, "
              f"partial {sum(0 < r['reward'] < 1 for r in ok)}")
