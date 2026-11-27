"""Stage 3 on Modal + Tinker: the overfit test. Train Nemotron on the 8 locked tasks and see if their reward rises.

    PYTHONPATH=src modal run stage3/modal_app.py::check                 # free: SDK, optimizer settings, schedule
    PYTHONPATH=src modal run stage3/modal_app.py::smoke                 # 1 tiny step, 2 tasks x 4 (~$0.25)
    PYTHONPATH=src modal run --detach stage3/modal_app.py::run          # 15 steps x 32 attempts + final pass (~$15), spawned
    PYTHONPATH=src modal run --detach stage3/modal_app.py::probe        # one-update test with controls (~$1), spawned
    PYTHONPATH=src modal run stage3/modal_app.py::probe_show            # print the test's result once it is saved

One step (DECISIONS #5, #19, #21, #30-#36):
  1. sample   4 of the 8 tasks x 8 attempts, each in a fresh world, all from the current weights
  2. grade    Mercor's grader + the DeepSeek judge; limit hits score 0; failed gradings are retried, then dropped
  3. advantage per task: reward - mean of its graded siblings; drop groups with no contrast or < half graded
  4. update   one forward_backward (importance_sampling) + one optim_step (Adam, LR 1e-5, gradient clip 1.0)
  5. refresh  new sampler on the new weights; a full checkpoint every 5 steps
Everything is written to the volume as it happens (runs/<tag>/): manifest.json, metrics.jsonl (one line per step),
attempts/step<NN>/<task>__<k>.json (every transcript). The laptop only launches and prints.
"""

import json
import time
from collections import Counter
from pathlib import Path

import modal

APP = modal.App("apexrl-stage3")
VOL = modal.Volume.from_name("apexrl-data")
SECRET = modal.Secret.from_name("apexrl-judge")          # Sarvam key + base URL for the judge
TINKER_SECRET = modal.Secret.from_name("apexrl-tinker")  # TINKER_API_KEY
ROOT = Path(__file__).parents[1]
VERIFIER_IMAGE = ("public.ecr.aws/k4t1e3r5/harbor-hub@sha256:"
                  "fe6b7889a2cb63fc170d66fa5f99877afa985b9637baa35050b7a18a1b6deb62")
grader_image = modal.Image.from_registry(VERIFIER_IMAGE).add_local_python_source("apexrl")
COOKBOOK = ROOT / "external" / "tinker-cookbook"         # pinned 8bf7dd61 (external/PINS.txt)
tinker_image = (modal.Image.debian_slim(python_version="3.12")
                .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
                .add_local_dir(str(COOKBOOK), "/opt/tinker-cookbook", copy=True,
                               ignore=[".git", "**/__pycache__", "**/*.pyc"])
                .run_commands("SETUPTOOLS_SCM_PRETEND_VERSION=0.1.dev1+g8bf7dd619 pip install /opt/tinker-cookbook httpx==0.28.1")
                .add_local_python_source("apexrl"))


@APP.function(image=grader_image, volumes={"/data": VOL}, secrets=[SECRET],
              timeout=1800, cpu=1.0, memory=2048, max_containers=32, retries=0)
def grade_answer(slug: str, answer: str, tag: str = "", messages: list | None = None) -> dict:
    from apexrl.grading import grade
    return grade(slug, answer, tag, messages)


@APP.function(image=tinker_image, secrets=[TINKER_SECRET], timeout=600)
def check_env(tasks: list[str], steps: int, per_step: int, seed: int) -> dict:
    """Free: no sampling, no training. Confirms the optimizer takes our settings and the code imports."""
    import tinker
    from apexrl.grpo import schedule
    from apexrl.tinker_env import play_attempt  # noqa: F401  (import check)
    adam = tinker.AdamParams(learning_rate=1e-5, beta1=0.9, beta2=0.95, eps=1e-8, grad_clip_norm=1.0)
    names = [getattr(m, "model_name", str(m)) for m in tinker.ServiceClient().get_server_capabilities().supported_models]
    return {"tinker_version": getattr(tinker, "__version__", "?"), "adam": adam.model_dump(),
            "nemotron_ids": [n for n in names if "Nemotron-3.5-Lightning" in n],
            "plan": schedule(tasks, steps, per_step, seed)}


@APP.function(image=tinker_image, volumes={"/data": VOL}, secrets=[SECRET, TINKER_SECRET],
              timeout=6 * 3600, cpu=2.0, memory=4096, retries=0)
async def train(tasks: list[str], tag: str, steps: int = 15, tasks_per_step: int = 4, group_size: int = 8,
                lr: float = 1e-5, clip: float = 1.0, seed: int = 7, keep_constant: bool = False,
                final_pass: bool = True, save_every: int = 5, resume_state: str = "", start_step: int = 0) -> dict:
    import asyncio
    import statistics as st
    import tinker
    from tinker_cookbook.rl.data_processing import trajectory_to_data
    from tinker_cookbook.rl.metrics import compute_kl_sample_train
    from tinker_cookbook.rl.train import _remove_mask
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    from apexrl.agent import Limits
    from apexrl.grpo import attempt_cost, group_advantages, schedule, train_cost
    from apexrl.tinker_env import MODEL, NemotronPreserveTrim, play_attempt

    out = Path(f"/data/runs/{tag}")
    out.mkdir(parents=True, exist_ok=True)
    limits, plan = Limits(), schedule(tasks, steps, tasks_per_step, seed)
    svc = tinker.ServiceClient()
    names = [getattr(m, "model_name", str(m)) for m in svc.get_server_capabilities().supported_models]
    base = next((n for n in names if "Nemotron-3.5-Lightning" in n and ":peft" not in n), MODEL)
    if resume_state:                                    # crash recovery: weights + Adam state from a checkpoint
        tc = await svc.create_training_client_from_state_with_optimizer(resume_state)
    else:
        tc = await svc.create_lora_training_client(base_model=base, rank=32).result_async()
    sampler = await tc.save_weights_and_get_sampling_client().result_async()
    renderer = NemotronPreserveTrim(get_tokenizer(MODEL))
    adam = tinker.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8, grad_clip_norm=clip)
    app = await modal.App.lookup.aio("apexrl-stage3", create_if_missing=True)   # parent of the world sandboxes

    # Run manifest (#40): everything needed to say what this run was.
    (out / "manifest.json").write_text(json.dumps({
        "tag": tag, "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "base_model": base, "lora_rank": 32,
        "renderer": type(renderer).__name__, "history": "append-only tokens (ApexEnv)", "temperature": 1.0,
        "limits": limits.__dict__, "loss": "importance_sampling", "aggregation": "Tinker token sum",
        "adam": adam.model_dump(), "tasks": tasks, "plan": plan, "tasks_per_step": tasks_per_step,
        "group_size": group_size, "keep_constant": keep_constant, "seed": seed, "resume_state": resume_state,
        "start_step": start_step, "judge": "deepseekv4.1-flash-1017 via Sarvam", "cookbook": "8bf7dd61"}, indent=1))
    await VOL.commit.aio()

    async def play_group(slug: str, label: str, smp) -> list:
        async def grade(answer: str) -> dict:
            return await grade_answer.remote.aio(slug, answer, f"{tag}-{label}")

        async def one(k: int):
            rec, traj = await play_attempt(slug, k, smp, renderer, grade, app, limits)
            if rec["error"]:                            # infrastructure failure: one retry (#19)
                rec, traj = await play_attempt(slug, k, smp, renderer, grade, app, limits)
                rec["retried"] = True
            return rec, traj
        return await asyncio.gather(*[one(k) for k in range(group_size)])

    def save_attempts(label: str, groups: dict) -> None:
        d = out / "attempts" / label
        d.mkdir(parents=True, exist_ok=True)
        for slug, results in groups.items():
            for rec, _ in results:
                (d / f"{slug}__{rec['idx']}.json").write_text(json.dumps(rec))

    def describe(groups: dict) -> dict:
        """Per-step facts that don't depend on training: rewards, how attempts ended, tokens, cost."""
        recs = [r for results in groups.values() for r, _ in results]
        calls = [c for r in recs for c in r.get("sampler_calls", [])]
        graded = [r["train_reward"] for r in recs if r["train_reward"] is not None]
        prompt = sum(c["prompt"] for c in calls)
        return {
            "rewards": {s: [r["train_reward"] for r, _ in res] for s, res in groups.items()},
            "mean_reward": round(st.mean(graded), 4) if graded else None,
            "attempts": len(recs), "infra_errors": sum(bool(r["error"]) for r in recs),
            "grading_failed": sum(r["train_reward"] is None and not r["error"] for r in recs),
            "retried": sum(bool(r.get("retried")) for r in recs),
            "ended": dict(Counter((r.get("stop_reason") or "error").split(".")[-1] for r in recs)),
            "turns_median": st.median([r.get("turns", 0) for r in recs]),
            "reply_cap_hits": sum(r.get("reply_cap_hits", 0) for r in recs),
            "nudged": sum(bool(r.get("nudged")) for r in recs),
            "closed_book": sum((r["train_reward"] or 0) > 0 and r.get("tool_calls", 1) == 0 for r in recs),
            "append_only_fallbacks": sum(r.get("append_only_fallbacks", 0) for r in recs),
            "tokens_prompt": prompt, "tokens_sampled": sum(c["sampled"] for c in calls),
            "cache_hit": round(sum(c.get("cached", 0) for c in calls) / max(1, prompt), 3),
            "usd_attempts": round(sum(attempt_cost(r) for r in recs), 3),
        }

    usd_total, history = 0.0, []
    for step in range(start_step, steps):
        t0 = time.time()
        label = f"step{step:02d}"
        results = await asyncio.gather(*[play_group(s, label, sampler) for s in plan[step]])
        groups = dict(zip(plan[step], results))
        t_sample = time.time() - t0

        # Advantages and training data
        data, status = [], {}
        for slug, res in groups.items():
            advs, status[slug] = group_advantages([r["train_reward"] for r, _ in res], keep_constant)
            for (rec, traj), adv in zip(res, advs):
                rec["step"], rec["advantage"], rec["training_examples"] = step, adv, 0
                if adv is None or traj is None:
                    continue
                ds = trajectory_to_data(traj, traj_advantage=adv)
                rec["training_examples"], rec["example_tokens"] = len(ds), [d.model_input.length for d in ds]
                data += ds
        m = {"step": step, "tasks": plan[step], **describe(groups), "groups": status,
             "groups_used": sum(v == "used" for v in status.values()), "datums": len(data),
             "max_examples_per_attempt": max([r.get("training_examples", 0) for res in results for r, _ in res] or [0]),
             "tokens_train": sum(d.model_input.length for d in data), "secs_sample": round(t_sample)}

        # The update: one forward_backward + one optim_step, submitted together (same clock cycle on Tinker)
        t1 = time.time()
        if data:
            fb_future = tc.forward_backward([_remove_mask(d) for d in data], loss_fn="importance_sampling")
            opt_future = tc.optim_step(adam)
            fb = await fb_future.result_async()
            opt = await opt_future.result_async()
            m.update(compute_kl_sample_train(data, [o["logprobs"].to_torch() for o in fb.loss_fn_outputs]))
            m.update({f"fb/{k}": v for k, v in (getattr(fb, "metrics", None) or {}).items()})
            m.update({f"opt/{k}": v for k, v in (opt.metrics or {}).items()})
            sampler = await tc.save_weights_and_get_sampling_client().result_async()
        m["updated"] = bool(data)
        if (step + 1) % save_every == 0 or step + 1 == steps:    # full checkpoint: weights + Adam state (#40)
            name = f"{tag}-step{step + 1:03d}"
            ttl = None if step + 1 == steps else 30 * 86400
            st_future, sp_future = tc.save_state(name, ttl_seconds=ttl), tc.save_weights_for_sampler(name, ttl_seconds=ttl)
            m["state_path"] = (await st_future.result_async()).path
            m["sampler_path"] = (await sp_future.result_async()).path
        m["secs_train"] = round(time.time() - t1)
        halt = []                                       # the locked stop conditions, enforced here, not by a watcher
        if (m.get("optim/sample_train_mismatch_frac") or 0) != 0:
            halt.append("sampler/trainer mismatch")
        if m["infra_errors"] > m["attempts"] // 8:
            halt.append(f"{m['infra_errors']} infrastructure errors")
        if m["append_only_fallbacks"] > 0.02 * m["attempts"]:
            halt.append(f"{m['append_only_fallbacks']} append-only fallbacks")
        m["halt"] = halt
        m["usd_step"] = round(m["usd_attempts"] + train_cost(m["tokens_train"]), 3)
        usd_total += m["usd_step"]
        m["usd_total"] = round(usd_total, 2)

        save_attempts(label, groups)
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(m) + "\n")
        await VOL.commit.aio()
        history.append(m)
        if halt:
            print(f"[{tag}] STOPPED at step {step + 1}: {halt}", flush=True)
            raise RuntimeError(f"stopped at step {step + 1}: {halt}")
        print(f"[{tag}] step {step + 1}/{steps}  reward {m['mean_reward']}  groups used {m['groups_used']}/{len(status)} "
              f"{status}  datums {m['datums']}  kl_v1 {m.get('optim/kl_sample_train_v1')}  "
              f"mismatch {m.get('optim/sample_train_mismatch_frac')}  entropy {m.get('optim/entropy')}  "
              f"ended {m['ended']}  fallbacks {m['append_only_fallbacks']}  max_ex {m['max_examples_per_attempt']}  "
              f"cache {m['cache_hit']}  {m['secs_sample']}+{m['secs_train']}s  ${m['usd_step']} (total ${m['usd_total']})",
              flush=True)

    final = None
    if final_pass:                                      # all tasks at the final weights, no training
        t0 = time.time()
        results = await asyncio.gather(*[play_group(s, "final", sampler) for s in tasks])
        groups = dict(zip(tasks, results))
        final = {"step": "final", **describe(groups), "secs_sample": round(time.time() - t0)}
        usd_total += final["usd_attempts"]
        final["usd_total"] = round(usd_total, 2)
        save_attempts("final", groups)
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(final) + "\n")
        await VOL.commit.aio()
        print(f"[{tag}] final pass  reward {final['mean_reward']}  per task "
              f"{ {s[:22]: [x for x in v] for s, v in final['rewards'].items()} }  total ${final['usd_total']}", flush=True)
    return {"steps": history, "final": final}


@APP.function(image=tinker_image, volumes={"/data": VOL}, secrets=[SECRET, TINKER_SECRET],
              timeout=3600, cpu=2.0, memory=4096, retries=0)
async def update_probe(tasks: list[str], group_size: int, variants: list[dict], tag: str = "stage3-probe") -> dict:
    """The one-update test. Sample attempts once from the base model; then, for each variant, a fresh base adapter
    (same LoRA seed every time) takes ONE update on exactly those attempts and re-scores the same tokens.
    A variant is {"name", "lr"}; lr None = forward_backward only, no optimizer step (control). Two readings each:
      direction  sum_i A_i * (change in log-prob of attempt i's sampled tokens) must be > 0, i.e. better-than-
                 average attempts became more likely and worse ones less likely. If not: a sign or mask bug.
      size       KL between the base policy and the updated one on those tokens: how far one step moves it."""
    import asyncio
    import statistics as st
    import tinker
    import torch
    from tinker_cookbook.rl.data_processing import trajectory_to_data
    from tinker_cookbook.rl.metrics import compute_kl_sample_train
    from tinker_cookbook.rl.train import _remove_mask
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    from apexrl.agent import Limits
    from apexrl.grpo import group_advantages
    from apexrl.tinker_env import MODEL, NemotronPreserveTrim, play_attempt

    limits, svc = Limits(), tinker.ServiceClient()
    names = [getattr(m, "model_name", str(m)) for m in svc.get_server_capabilities().supported_models]
    base = next((n for n in names if "Nemotron-3.5-Lightning" in n and ":peft" not in n), MODEL)
    tc0 = await svc.create_lora_training_client(base_model=base, rank=32).result_async()
    sampler = await tc0.save_weights_and_get_sampling_client().result_async()
    renderer = NemotronPreserveTrim(get_tokenizer(MODEL))
    app = await modal.App.lookup.aio("apexrl-stage3", create_if_missing=True)

    async def play(slug: str, k: int):
        async def grade(answer: str) -> dict:
            return await grade_answer.remote.aio(slug, answer, tag)
        return await play_attempt(slug, k, sampler, renderer, grade, app, limits)

    results = await asyncio.gather(*[play(s, k) for s in tasks for k in range(group_size)])
    data, owner, attempts = [], [], []          # owner[d] = index of the attempt datum d came from
    for g, slug in enumerate(tasks):
        res = results[g * group_size:(g + 1) * group_size]
        advs, status = group_advantages([r["train_reward"] for r, _ in res])
        for (rec, traj), adv in zip(res, advs):
            attempts.append({"slug": slug, "idx": rec["idx"], "reward": rec["train_reward"], "adv": adv,
                             "status": status, "error": rec["error"]})
            if adv is None or traj is None:
                continue
            for d in trajectory_to_data(traj, traj_advantage=adv):
                data.append(d)
                owner.append(len(attempts) - 1)
    out = {"attempts": attempts, "datums": len(data), "tokens": sum(d.model_input.length for d in data),
           "sampled_tokens": sum(int(d.loss_fn_inputs["mask"].to_torch().sum()) for d in data), "variants": {}}
    if not data:
        return out

    for v in variants:
        lr = v["lr"]
        tc = await svc.create_lora_training_client(base_model=base, rank=32, seed=v.get("seed", 0)).result_async()
        fb_future = tc.forward_backward([_remove_mask(d) for d in data], loss_fn="importance_sampling")
        opt_future = None if lr is None else tc.optim_step(
            tinker.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8, grad_clip_norm=1.0))
        try:
            fb = await fb_future.result_async()
            opt = await opt_future.result_async() if opt_future is not None else None
        except Exception as e:                                    # e.g. the service rejects LR 0
            out["variants"][v["name"]] = {"error": f"{type(e).__name__}: {e}"[:300]}
            continue
        before_check = compute_kl_sample_train(data, [o["logprobs"].to_torch() for o in fb.loss_fn_outputs])
        after = await tc.forward([_remove_mask(d) for d in data], loss_fn="importance_sampling").result_async()
        lp_after = [o["logprobs"].to_torch() for o in after.loss_fn_outputs]
        moved = compute_kl_sample_train(data, lp_after)          # sampler = base, so this is base vs updated
        per = {}                                                  # attempt -> (sum, count) of log-prob change
        for d, la, a in zip(data, lp_after, owner):
            mask = d.loss_fn_inputs["mask"].to_torch() > 0
            delta = (la - d.loss_fn_inputs["logprobs"].to_torch())[mask]
            s, n = per.get(a, (0.0, 0))
            per[a] = (s + float(delta.sum()), n + int(mask.sum()))
        rows = [{"slug": attempts[a]["slug"], "adv": attempts[a]["adv"], "mean_dlogp": s / max(1, n), "sum_dlogp": s}
                for a, (s, n) in per.items()]
        # Relative to siblings: the noise floor makes every sampled attempt a little less likely, so what GRPO needs
        # is that better-than-average attempts gain RELATIVE to their group's average change.
        gmean = {s: st.mean(r["mean_dlogp"] for r in rows if r["slug"] == s) for s in {r["slug"] for r in rows}}
        for r in rows:
            r["rel_dlogp"] = r["mean_dlogp"] - gmean[r["slug"]]
        rel_right = sum((r["adv"] > 0) == (r["rel_dlogp"] > 0) for r in rows if r["adv"] != 0)
        pos = [r["mean_dlogp"] for r in rows if r["adv"] > 0]
        neg = [r["mean_dlogp"] for r in rows if r["adv"] < 0]
        out["variants"][v["name"]] = {"lr": lr,
            "objective_change": sum(r["adv"] * r["sum_dlogp"] for r in rows),
            "mean_dlogp_better_attempts": st.mean(pos) if pos else None,
            "mean_dlogp_worse_attempts": st.mean(neg) if neg else None,
            "attempts_moved_right_way": sum((r["adv"] > 0) == (r["mean_dlogp"] > 0) for r in rows if r["adv"] != 0),
            "attempts_with_advantage": sum(r["adv"] != 0 for r in rows),
            "right_way_relative": rel_right, "seed": v.get("seed", 0), "rows": rows,
            "kl_base_to_updated_v1": moved["optim/kl_sample_train_v1"],
            "kl_base_to_updated_v2": moved["optim/kl_sample_train_v2"],
            "tokens_changed_frac": moved["optim/sample_train_mismatch_frac"],
            "max_abs_dlogp": moved["optim/sample_train_max_abs_diff"],
            "before_update_mismatch": before_check["optim/sample_train_mismatch_frac"],
            "unclipped_grad_l2": ((opt.metrics or {}) if opt else {}).get("unclipped_grad_l2:mean"),
            "expert_load": {k: round(x, 3) for k, x in (getattr(fb, "metrics", None) or {}).items() if k.startswith("e_")},
        }
    (Path(f"/data/runs/{tag}")).mkdir(parents=True, exist_ok=True)
    Path(f"/data/runs/{tag}/probe.json").write_text(json.dumps(out, indent=1))
    await VOL.commit.aio()
    return out


def _overfit_set() -> list[str]:
    return json.loads((ROOT / "splits" / "v1.1_split.json").read_text())["overfit_set"]


@APP.local_entrypoint()
def check():
    """Free: SDK version, the optimizer settings Tinker will get, and the 15-step schedule."""
    r = check_env.remote(_overfit_set(), 15, 4, 7)
    print("tinker", r["tinker_version"], "| Nemotron ids:", r["nemotron_ids"])
    print("adam:", r["adam"])
    visits = Counter(t for s in r["plan"] for t in s)
    for i, s in enumerate(r["plan"]):
        print(f"  step {i + 1:2d}: {[t[:22] for t in s]}")
    print("visits per task:", {t[:22]: v for t, v in visits.items()})


@APP.local_entrypoint()
def smoke():
    """One small step on the two highest-spread tasks (2 x 4 attempts), constant groups kept, so the whole path runs
    at least once: sampling, grading, forward_backward + optim_step, new sampler, checkpoint save. Not a result."""
    tasks = ["world228-jp-02-141aa009", "world132-pm-task07-b206dfe1"]
    r = train.remote(tasks, tag="stage3-smoke", steps=1, tasks_per_step=2, group_size=4,
                     keep_constant=True, final_pass=False, save_every=1)
    m = r["steps"][0]
    checks = {
        "trained (forward_backward + optim_step ran)": m["updated"],
        "no infrastructure errors": m["infra_errors"] == 0,
        "every attempt is 1 training example": m["max_examples_per_attempt"] == 1,
        "no append-only fallbacks": m["append_only_fallbacks"] == 0,
        "sampler = trainer (mismatch 0)": m.get("optim/sample_train_mismatch_frac") == 0,
        "checkpoint saved": bool(m.get("state_path")),
    }
    print(json.dumps({k: v for k, v in m.items() if k not in ("rewards",)}, indent=1, default=str))
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    print("SMOKE", "PASSED" if all(checks.values()) else "FAILED")


def _read_volume_json(path: str) -> dict | None:
    try:
        return json.loads(b"".join(VOL.read_file(path)))
    except Exception:
        return None


def _print_probe(r: dict) -> None:
    print(f"attempts {len(r['attempts'])} | datums {r['datums']} | tokens {r['tokens']:,} (sampled {r['sampled_tokens']:,})")
    for a in r["attempts"]:
        print(f"   {a['slug'][:24]:24s} reward {a['reward']}  advantage {a['adv']}  {a['status']}  {a['error'] or ''}")
    for name, v in r["variants"].items():
        if "error" in v:
            print(f"{name}: ERROR {v['error']}")
            continue
        print(f"{name}: objective change {v['objective_change']:+.4f} | better attempts dlogp/token "
              f"{v['mean_dlogp_better_attempts']} | worse {v['mean_dlogp_worse_attempts']} | right way "
              f"{v['attempts_moved_right_way']}/{v['attempts_with_advantage']} (relative to siblings: "
              f"{v.get('right_way_relative', '-')}/{v['attempts_with_advantage']}) | KL v1 {v['kl_base_to_updated_v1']:.2e} "
              f"v2 {v['kl_base_to_updated_v2']:.2e} | tokens changed {v['tokens_changed_frac']:.2f} | "
              f"max |dlogp| {v['max_abs_dlogp']:.3f} | before-mismatch {v['before_update_mismatch']} | grad {v['unclipped_grad_l2']}"
              f" | experts {v['expert_load']}")


@APP.local_entrypoint()
def probe(tag: str = "stage3-probe3"):
    """The one-update test with controls, on 3 high-spread overfit tasks x 4 attempts (~$1): forward_backward with no
    optimizer step; an optimizer step at LR 0 and 1e-9 (should change nothing); and at 1e-6 and 1e-5.
    Spawned: it runs on Modal even if this laptop disconnects. Read the result with ::probe_show."""
    tasks = ["world132-pm-task07-b206dfe1", "world-129-cy-task-6-13a7957a", "world431-amk-02-78a4d3ea"]
    variants = [{"name": "LR 1e-4 seed 0", "lr": 1e-4, "seed": 0}, {"name": "LR 1e-4 seed 1", "lr": 1e-4, "seed": 1},
                {"name": "LR 3e-4 seed 0", "lr": 3e-4, "seed": 0}, {"name": "LR 3e-4 seed 1", "lr": 3e-4, "seed": 1}]
    call = update_probe.spawn(tasks, 4, variants, tag)
    print(f"spawned {call.object_id}; result will be at runs/{tag}/probe.json on the volume")


@APP.local_entrypoint()
def probe_show(tag: str = "stage3-probe3"):
    r = _read_volume_json(f"runs/{tag}/probe.json")
    if r is None:
        print("not finished yet")
        return
    res = ROOT / "stage3" / "results"
    res.mkdir(parents=True, exist_ok=True)
    (res / f"{tag}.json").write_text(json.dumps(r, indent=1))
    _print_probe(r)


@APP.local_entrypoint()
def run(tag: str = "stage3", steps: int = 15, tasks_per_step: int = 4, lr: float = 1e-5):
    """The overfit run on the locked 8 tasks. Results stream to runs/<tag>/ on the volume."""
    call = train.spawn(_overfit_set(), tag=tag, steps=steps, tasks_per_step=tasks_per_step, lr=lr)   # spawned
    print(f"spawned {call.object_id}; progress in runs/{tag}/metrics.jsonl; analyse with: python3 stage3/analyze.py --tag {tag}")
