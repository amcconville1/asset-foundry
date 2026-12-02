"""The same measurement for every candidate: Blender imports the delivered .glb, counts what
is in it and renders it from fixed cameras under fixed lights (`blender_side/bench_job.py`).
An agent's own renders are never judged; these are."""

from __future__ import annotations

import json
from pathlib import Path

from .. import blender_run

JOB = Path(__file__).parent.parent / "blender_side" / "bench_job.py"
VIEWS = ["front", "threeq", "side", "back", "posed", "clay_threeq"]


def measure(blender: str, glb: Path, out_dir: Path, timeout: float = 600.0) -> dict:
    """Render the neutral views and return the stats. Raises RuntimeError with Blender's last lines."""
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = blender_run.run(blender, JOB, [str(glb), str(out_dir)], timeout)
    stats_path = out_dir / "stats.json"
    if proc.returncode != 0 or not stats_path.is_file():
        raise RuntimeError(f"could not measure {glb}: " + " | ".join(proc.stdout.strip().splitlines()[-4:]))
    return json.loads(stats_path.read_text(encoding="utf-8"))


def check_limits(stats: dict, limits: dict) -> list[dict]:
    """One result per limit the case sets: {check, ok, value, limit}."""
    res = []

    def add(check, ok, value, limit):
        res.append({"check": check, "ok": bool(ok), "value": value, "limit": limit})

    if "max_tris" in limits:
        add("max_tris", stats["tris"] <= limits["max_tris"], stats["tris"], limits["max_tris"])
    if "min_height" in limits:
        add("min_height", stats["height_m"] >= limits["min_height"], stats["height_m"], limits["min_height"])
    if "max_height" in limits:
        add("max_height", stats["height_m"] <= limits["max_height"], stats["height_m"], limits["max_height"])
    if limits.get("skinned"):
        # most of the mesh is weighted, or rides a bone, and bones really move it
        share = stats["skinned_vert_share"]
        add("skinned", stats["armatures"] >= 1 and stats["deforming_bones"] >= 1
            and (share >= 0.5 or stats["bone_parented_meshes"] >= 1), share, ">= 0.5 weighted, bones deform")
    if "min_bones" in limits:
        add("min_bones", stats["deforming_bones"] >= limits["min_bones"], stats["deforming_bones"], limits["min_bones"])
    return res
