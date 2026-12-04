"""Runs agent commands, one per run folder, and records how long each took."""

from __future__ import annotations

import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _stop(proc: subprocess.Popen) -> None:
    """Stop the command and what it started, and nothing else."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()
    proc.wait()


def run_one(cmd: str, run_dir: Path, log_dir: Path, run_id: str, timeout_s: float) -> dict:
    """Run one agent in its folder. Its stdout is the transcript; logs stay outside the folder
    so the agent never reads its own."""
    log_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    timed_out = False
    print(f"  start {run_id} (timeout {timeout_s / 60:.0f}m, log: {log_dir / (run_id + '.jsonl')})", flush=True)
    with open(log_dir / f"{run_id}.jsonl", "wb") as out, open(log_dir / f"{run_id}.stderr", "wb") as err:
        proc = subprocess.Popen(cmd, shell=True, cwd=run_dir, stdout=out, stderr=err, stdin=subprocess.DEVNULL)
        try:
            code = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            _stop(proc)
            code = -1
    timing = {"id": run_id, "started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started)),
              "seconds": round(time.time() - started, 1), "exit": code, "timed_out": timed_out}
    (log_dir / f"{run_id}.timing.json").write_text(json.dumps(timing, indent=1), encoding="utf-8")
    print(f"  done  {run_id}: {timing['seconds'] / 60:.1f} min, exit {code}{' (timed out)' if timed_out else ''}", flush=True)
    return timing


def run_all(jobs: list[tuple[str, str, Path, float]], log_dir: Path, parallel: int = 2) -> list[dict]:
    """jobs: (run_id, command, run_dir, timeout_s). Runs already timed are skipped."""
    todo = [j for j in jobs if not (log_dir / f"{j[0]}.timing.json").is_file()]
    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        return list(pool.map(lambda j: run_one(j[1], j[2], log_dir, j[0], j[3]), todo))
