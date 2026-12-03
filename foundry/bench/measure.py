"""The same measurement for every candidate: Blender imports the delivered .glb, counts what
is in it and renders it from fixed cameras under fixed lights (`blender_side/bench_job.py`).
An agent's own renders are never judged; these are."""

from __future__ import annotations

import json
from pathlib import Path

from .. import blender_run
from ..anim.check import read_glb_json

JOB = Path(__file__).parent.parent / "blender_side" / "bench_job.py"
VIEWS = ["front", "threeq", "side", "back", "posed", "clay_threeq"]


def measure(blender: str, glb: Path, out_dir: Path, timeout: float = 600.0) -> dict:
    """Render the neutral views and return the stats. Raises RuntimeError with Blender's last lines."""
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = blender_run.run(blender, JOB, [str(glb), str(out_dir)], timeout)
    stats_path = out_dir / "stats.json"
    if proc.returncode != 0 or not stats_path.is_file():
        raise RuntimeError(f"could not measure {glb}: " + " | ".join(proc.stdout.strip().splitlines()[-4:]))
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    try:
        gltf = read_glb_json(glb)
        anims = gltf.get("animations") or []
        stats["clips"] = len(anims)
        stats["clip_names"] = [str(a.get("name") or f"clip_{i}") for i, a in enumerate(anims)]
        stats["scale_tracks"] = sum(
            1
            for a in anims
            for ch in (a.get("channels") or [])
            if (ch.get("target") or {}).get("path") == "scale"
        )
    except Exception:
        stats.setdefault("clips", 0)
        stats.setdefault("clip_names", [])
        stats.setdefault("scale_tracks", 0)
    stats_path.write_text(json.dumps(stats, indent=1), encoding="utf-8")
    return stats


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
    if "min_clips" in limits:
        clips_n = int(stats.get("clips", 0))
        add("min_clips", clips_n >= limits["min_clips"], clips_n, limits["min_clips"])
    if limits.get("no_scale_tracks"):
        sc_n = int(stats.get("scale_tracks", 0))
        add("no_scale_tracks", sc_n == 0, sc_n, 0)
    return res
