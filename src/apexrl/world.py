"""One simulated company ("world") in a Modal sandbox. The agent's tools run inside it as direct commands.

Boot (DECISIONS #11, #14):
  1. Start the task's pinned world image with the internet BLOCKED and no open ports.
  2. Copy in ONLY this task's seed files. The data volume is never mounted: it also holds every task's
     rubric and expert answer.
  3. Run the image's own boot script (it seeds the files, mail, calendar and chat); wait until it says ready.
  4. Find the world's Python that has the office libraries (the one Mercor's code tool uses).
Use:  out, exit_code, secs = await world.run(argv, env=..., workdir=...)
Resources: reserve 0.5 CPU / 1 GiB, cap 2 CPU / 4 GiB (Modal bills max(reserve, use)); 30-minute lifetime, so a
crashed driver can't leave a sandbox billing.
"""

from __future__ import annotations

import asyncio
import io
import tarfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import modal

DATA = "/data/apex-agents-1-1"     # the DRIVER's mount of the data volume (never mounted into the world)
GO_FLAG = "/tmp/.seeded"           # the world's entrypoint waits for this before booting the apps
MEM_FILE = "/tmp/.mem_peak_kb"     # peak total RSS of all processes in the world, sampled every second
PY_CANDIDATES = ("/app/services/stirrup_code_execution/.venv/bin/python", "/app/.venv/bin/python")
LIBS = "import openpyxl, pandas, docx, pypdf, pptx"


def _seed_tar(slug: str) -> bytes:
    """This task's environment/task_files/ only (median 8 KB): its MCP config and seed files."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(f"{DATA}/{slug}/environment/task_files", arcname=".")
    return buf.getvalue()


@dataclass
class World:
    slug: str
    cpu: tuple[float, float] = (0.5, 2.0)        # (reserve, cap) in cores
    memory_mb: tuple[int, int] = (1024, 4096)    # (reserve, cap) in MiB
    boot_timeout_s: int = 600
    lifetime_s: int = 1800
    sb: modal.Sandbox | None = None
    python: str = ""                             # found at boot
    timings: dict = field(default_factory=dict)

    async def start(self, app: modal.App) -> None:
        import tomllib  # driver image is Python 3.12
        t0 = time.time()
        toml = tomllib.loads(Path(f"{DATA}/{self.slug}/task.toml").read_text())
        env = {"WORLD_TASK_ID": toml["metadata"]["task_id"], "PORT": "8000",
               "WORLD_MCP_CONFIG": "/task_files/.harbor/mcp_config.json", "WORLD_CAPTURE_INITIAL_SNAPSHOT": "0"}
        mem_sampler = (f"(m=0; while sleep 1; do s=$(ps -eo rss= | awk '{{s+=$1}} END {{print s+0}}'); "
                       f"[ \"$s\" -gt \"$m\" ] && m=$s && echo $m > {MEM_FILE}; done) & ")
        boot = (f"while [ ! -f {GO_FLAG} ]; do sleep 0.2; done; {mem_sampler}mkdir -p /logs/world && "
                "(/app/tools/start.sh > /logs/world/boot.log 2>&1 &) && exec sleep infinity")
        self.sb = await modal.Sandbox.create.aio(
            "bash", "-c", boot, app=app, image=modal.Image.from_registry(toml["environment"]["docker_image"]),
            cpu=self.cpu, memory=self.memory_mb, timeout=self.lifetime_s,
            secrets=[modal.Secret.from_dict(env)], block_network=True)
        self.timings["sandbox_created_s"] = round(time.time() - t0, 1)

        # Seed: pipe this task's files in as a tar, then release the entrypoint.
        p = await self.sb.exec.aio("bash", "-c", f"mkdir -p /task_files && tar -xzf - -C /task_files && touch {GO_FLAG}")
        p.stdin.write(_seed_tar(self.slug))
        p.stdin.write_eof()
        await p.stdin.drain.aio()
        await p.wait.aio()
        if p.returncode != 0:
            raise RuntimeError(f"seeding failed: {(await p.stderr.read.aio())[-300:]}")
        # The seeding command only runs once the image is pulled and the container is up, so the boot clock
        # starts here: a slow first pull of a big image no longer counts against the boot timeout.
        self.timings["container_up_s"] = round(time.time() - t0, 1)
        t_boot = time.time()

        # Ready = the image's own readiness check passes (apps booted, data seeded).
        while time.time() - t_boot < self.boot_timeout_s:
            _, code, _ = await self.run(["python3", "/app/tools/world_ready.py"])
            if code == 0:
                break
            await asyncio.sleep(3)
        else:
            raise TimeoutError(f"world not ready after {self.boot_timeout_s}s: {await self.boot_log()}")

        out, _, _ = await self.run(["bash", "-c", f'for p in {" ".join(PY_CANDIDATES)}; do '
                                    f'"$p" -c "{LIBS}" 2>/dev/null && {{ echo "$p"; break; }}; done; '
                                    "command -v timeout >/dev/null || echo NO_TIMEOUT; "
                                    "for t in pdftotext tesseract; do command -v $t >/dev/null && echo HAS_$t; done"])
        self.timings["has"] = [w[4:] for w in out.split() if w.startswith("HAS_")]
        self.python = next((w for w in out.split() if w.startswith("/")), "")
        if not self.python or "NO_TIMEOUT" in out:
            raise RuntimeError(f"world lacks the office-library Python or coreutils `timeout`: {out[-300:]}")
        self.timings["ready_s"] = round(time.time() - t0, 1)

    async def run(self, argv: list[str], env: dict | None = None, workdir: str | None = None,
                  timeout_s: int = 120) -> tuple[str, int, float]:
        """Run one command in the world. Returns (stdout+stderr as text, exit code, seconds)."""
        t0 = time.time()
        p = await self.sb.exec.aio(*argv, env=env, workdir=workdir, timeout=timeout_s, text=False)
        await p.wait.aio()
        raw = (await p.stdout.read.aio()) + (await p.stderr.read.aio())
        return raw.decode("utf-8", "replace"), p.returncode, round(time.time() - t0, 2)

    async def mem_peak_mb(self) -> float | None:
        out, code, _ = await self.run(["cat", MEM_FILE])
        return round(int(out.strip()) / 1024, 1) if code == 0 and out.strip().isdigit() else None

    async def boot_log(self) -> str:
        out, _, _ = await self.run(["tail", "-20", "/logs/world/boot.log"])
        return out[-1500:]

    async def close(self) -> None:
        if self.sb:
            await self.sb.terminate.aio()
