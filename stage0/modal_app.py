"""Stage 0 on Modal: check the grader and the world before any model runs.

    PYTHONPATH=src modal run stage0/modal_app.py::judge_smoke          # 3 tasks: expert answer must score 1, empty must score 0
    PYTHONPATH=src modal run stage0/modal_app.py::judge_noise          # all 200 final-answer tasks: validity + judge noise
    PYTHONPATH=src modal run stage0/modal_app.py::world_probe_run      # boot one world at 2 CPU/8 GB and 1 CPU/4 GB, time it, list tools

Nothing runs on the laptop except this launcher. Two Modal pieces:
  grade_answer  runs Mercor's OWN shipped grader (tests/grade.py + the runner in the v1.1 verifier image),
                with the judge pointed at DeepSeek V4.1 Flash on Sarvam (secret `apexrl-judge`).
                The same function will grade training attempts later (DECISIONS #12, #13).
  world_probe   boots one task's world image in a Modal sandbox exactly as the task's compose file does.
                (Historical: it mounts the data volume into the world. Agent runs use src/apexrl/world.py,
                which never does, because the volume holds every rubric and expert answer.)
"""

import json
import time
from pathlib import Path

import modal

APP = modal.App("apexrl-stage0")
VOL = modal.Volume.from_name("apexrl-data")
DATA = "/data/apex-agents-1-1"
VERIFIER_IMAGE = ("public.ecr.aws/k4t1e3r5/harbor-hub@sha256:"
                  "fe6b7889a2cb63fc170d66fa5f99877afa985b9637baa35050b7a18a1b6deb62")
grader_image = modal.Image.from_registry(VERIFIER_IMAGE).add_local_python_source("apexrl")
probe_image = modal.Image.debian_slim(python_version="3.12")
RESULTS = Path(__file__).parent / "results"


@APP.function(image=grader_image, volumes={"/data": VOL}, secrets=[modal.Secret.from_name("apexrl-judge")],
              timeout=900, cpu=1.0, memory=2048, max_containers=12, retries=0)
def grade_answer(slug: str, answer: str, tag: str = "", messages: list | None = None) -> dict:
    """Grade one final answer with the shipped v1.1 grader; failures come back as reward=None (src/apexrl/grading.py)."""
    from apexrl.grading import grade
    return grade(slug, answer, tag, messages)


@APP.function(image=probe_image, volumes={"/data": VOL}, timeout=2400)
def world_probe(slug: str, cpu: float, memory_mb: int) -> dict:
    """Boot one task's world the way its compose file does; time it; list its MCP tools; read memory use."""
    import tomllib
    toml = tomllib.loads(Path(f"{DATA}/{slug}/task.toml").read_text())
    env = {"WORLD_TASK_ID": toml["metadata"]["task_id"], "PORT": "8000",
           "WORLD_MCP_CONFIG": "/task_files/.harbor/mcp_config.json", "WORLD_CAPTURE_INITIAL_SNAPSHOT": "0"}
    cmd = ["bash", "-c", f"mkdir -p /task_files && cp -a {DATA}/{slug}/environment/task_files/. /task_files/ && mkdir -p /logs/world && "
                         "(/app/tools/start.sh > /logs/world/boot.log 2>&1 &) && exec sleep infinity"]
    app = modal.App.lookup("apexrl-stage0", create_if_missing=True)
    t0 = time.time()
    sb = modal.Sandbox.create(*cmd, app=app, image=modal.Image.from_registry(toml["environment"]["docker_image"]),
                              cpu=cpu, memory=memory_mb, timeout=2000, volumes={"/data": VOL},
                              secrets=[modal.Secret.from_dict(env)])
    created = time.time() - t0
    ready, polls = False, 0
    while time.time() - t0 < 1200:
        p = sb.exec("python3", "/app/tools/world_ready.py")
        p.wait()
        polls += 1
        if p.returncode == 0:
            ready = True
            break
        time.sleep(5)
    ready_s = time.time() - t0
    out = {"slug": slug, "cpu": cpu, "memory_mb": memory_mb, "sandbox_created_s": round(created, 1),
           "ready": ready, "ready_s": round(ready_s, 1), "polls": polls}
    if ready:
        p = sb.exec("python3", "-c", LIST_TOOLS)
        p.wait()
        try:
            out["tools"] = json.loads(p.stdout.read().strip().splitlines()[-1])
        except Exception:
            out["tools_error"] = (p.stderr.read() or "")[-400:]
    p = sb.exec("bash", "-c", "cat /sys/fs/cgroup/memory.peak 2>/dev/null || cat /sys/fs/cgroup/memory.current 2>/dev/null; "
                              "echo; nproc; tail -5 /logs/world/boot.log")
    p.wait()
    out["mem_and_log"] = p.stdout.read()[-800:]
    sb.terminate()
    out["total_s"] = round(time.time() - t0, 1)
    return out


def _split():
    return json.loads((Path(__file__).parents[1] / "splits" / "v1.1_split.json").read_text())


def _expert(slug):
    return (Path(__file__).parents[1] / "data" / "apex-agents-1-1" / slug / "solution" / "answer.txt").read_text()


def _partial(text):
    """Drop every other non-empty line: a borderline answer where judge noise shows up."""
    lines = [l for l in text.splitlines() if l.strip()]
    return "\n".join(l for i, l in enumerate(lines) if i % 2 == 0)


@APP.local_entrypoint()
def grade_one(slug: str, empty: bool = False):
    t0 = time.time()
    r = grade_answer.remote(slug, "" if empty else _expert(slug), "debug")
    print(json.dumps({k: r[k] for k in ("slug", "reward", "secs", "error")}), f"wall {time.time()-t0:.0f}s")
    for c in r["criteria"]:
        print("  ", c["score"], c["status"], c["values"][:300])


@APP.local_entrypoint()
def judge_smoke():
    slugs = _split()["train"][:3]
    jobs = [(s, _expert(s), "expert") for s in slugs] + [(s, "", "empty") for s in slugs]
    for r in grade_answer.starmap(jobs, order_outputs=False):
        print(json.dumps({k: r[k] for k in ("slug", "tag", "reward", "secs", "error")}),
              [c["score"] for c in r["criteria"]])


@APP.local_entrypoint()
def judge_noise():
    sp = _split()
    slugs = sp["train"] + sp["held_out"]
    jobs = []
    for s in slugs:
        e = _expert(s)
        jobs += [(s, e, "expert#1"), (s, e, "expert#2"), (s, "", "empty"),
                 (s, _partial(e), "partial#1"), (s, _partial(e), "partial#2")]
    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()
    with open(RESULTS / "judge_noise.jsonl", "w") as f:
        for r in grade_answer.starmap(jobs, order_outputs=False):
            f.write(json.dumps(r) + "\n")
    print(f"{len(jobs)} gradings in {time.time() - t0:.0f}s -> {RESULTS / 'judge_noise.jsonl'}")


@APP.local_entrypoint()
def world_probe_run():
    slug = _split()["train"][0]
    RESULTS.mkdir(exist_ok=True)
    outs = list(world_probe.starmap([(slug, 2.0, 8192), (slug, 1.0, 4096)]))
    (RESULTS / "world_probe.json").write_text(json.dumps(outs, indent=1))
    for o in outs:
        print(json.dumps({k: v for k, v in o.items() if k != "mem_and_log"}))
        print("   ", o.get("mem_and_log", "").replace("\n", " | ")[:300])

@APP.function(image=probe_image, volumes={"/data": VOL}, timeout=1200)
def world_debug(slug: str, wait_s: int = 150) -> str:
    """Boot one world like world_probe, wait, then dump what the readiness check and boot log say."""
    import tomllib
    toml = tomllib.loads(Path(f"{DATA}/{slug}/task.toml").read_text())
    env = {"WORLD_TASK_ID": toml["metadata"]["task_id"], "PORT": "8000",
           "WORLD_MCP_CONFIG": "/task_files/.harbor/mcp_config.json", "WORLD_CAPTURE_INITIAL_SNAPSHOT": "0"}
    cmd = ["bash", "-c", f"mkdir -p /task_files && cp -a {DATA}/{slug}/environment/task_files/. /task_files/ && mkdir -p /logs/world && "
                         "(/app/tools/start.sh > /logs/world/boot.log 2>&1 &) && exec sleep infinity"]
    app = modal.App.lookup("apexrl-stage0", create_if_missing=True)
    t0 = time.time()
    sb = modal.Sandbox.create(*cmd, app=app, image=modal.Image.from_registry(toml["environment"]["docker_image"]),
                              cpu=2.0, memory=8192, timeout=1100, volumes={"/data": VOL},
                              secrets=[modal.Secret.from_dict(env)])
    out = [f"created in {time.time()-t0:.0f}s"]
    time.sleep(wait_s)
    def run(c):
        p = sb.exec("bash", "-c", c)
        p.wait()
        return f"\n$ {c}\n[rc={p.returncode}]\n{p.stdout.read()[-3000:]}{p.stderr.read()[-1500:]}"
    for c in ["id; nproc; cat /sys/fs/cgroup/memory.current 2>/dev/null",
              "python3 /app/tools/world_ready.py; echo rc=$?",
              "sed -n 1,80p /app/tools/world_ready.py",
              "sed -n 1,60p /app/tools/start.sh",
              "ls -la /task_files/ /task_files/.harbor 2>&1 | head -20",
              "grep -v -i 'GET /health' /logs/world/boot.log | head -60",
              "grep -i -E 'error|fail|denied|traceback|exception' /logs/world/boot.log | head -30",
              "ps aux --sort=-%mem | head -25"]:
        out.append(run(c))
    sb.terminate()
    return "\n".join(out)


@APP.local_entrypoint()
def world_debug_run(slug: str = "128-jr-1-f7f95d92"):
    txt = world_debug.remote(slug)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "world_debug.txt").write_text(txt)
    print(txt[-12000:])
