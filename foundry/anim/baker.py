"""Orchestrates Blender animation baking and motion contact-sheet generation."""

from __future__ import annotations

import json
import time
from pathlib import Path

from .. import blender_run
from .check import strip_glb_animation_channels
from .qa import evaluate_clip_qa
from .sheet import compose_anim_sheet
from .spec import resolved_cycle_params, validate_anim_spec

ANIM_JOB_SCRIPT = Path(__file__).resolve().parent.parent / "blender_side" / "anim_job.py"


def check_anim_spec(
    spec: dict,
    base_dir: Path | None = None,
    rig_override: str | None = None,
) -> dict:
    """Pure-Python validation and summary of an animation spec (no Blender required)."""
    validated = validate_anim_spec(spec, base_dir=base_dir, rig_override=rig_override)
    fps = validated["fps"]
    clips_summary = []
    for c in validated["clips"]:
        clips_summary.append({
            "name": c["name"],
            "kind": c["kind"],
            "frames": c["frames"],
            "duration_s": round(c["frames"] / fps, 3),
            "loop": c["loop"],
            "root_motion": c["root_motion"],
            "keys": len(c.get("keys") or []),
            "events": c.get("events") or [],
        })
    return {
        "ok": True,
        "name": validated["name"],
        "fps": fps,
        "rig": validated["rig"],
        "rig_exists": Path(validated["rig"]).is_file(),
        "poses": sorted((validated.get("poses") or {}).keys()),
        "clips": clips_summary,
    }


def bake_animations(
    spec: dict,
    out_dir: Path,
    profile=None,
    base_dir: Path | None = None,
    rig_override: str | None = None,
    render: bool = True,
    frames_per_strip: int = 6,
    render_size: int = 320,
    views: list[str] | None = None,
    still_frame: int | None = None,
    still_size: int = 1024,
    timeout: float = 600.0,
) -> dict:
    """Bake all clips in `spec` onto the rig in Blender, export `.glb`, and compose `anim_sheet.png`."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    validated = validate_anim_spec(spec, base_dir=base_dir, rig_override=rig_override)
    if not Path(validated["rig"]).is_file():
        raise FileNotFoundError(f"rig not found: {validated['rig']}")

    job = {
        **validated,
        "out_dir": str(out_dir.resolve()),
        "render": bool(render),
        "frames_per_strip": max(2, int(frames_per_strip)),
        "render_size": max(128, int(render_size)),
        "views": list(views) if views else ["3/4"],
        "still_frame": int(still_frame) if still_frame is not None else None,
        "still_size": max(256, int(still_size)),
    }
    job_path = out_dir / "anim_job.json"
    job_path.write_text(json.dumps(job, indent=1), encoding="utf-8")

    blender_cfg = getattr(profile, "blender", None) if profile is not None else None
    exe = blender_run.find(blender_cfg)
    proc = blender_run.run(exe, ANIM_JOB_SCRIPT, [str(job_path)], timeout=timeout)

    res_path = out_dir / "result.json"
    if not res_path.is_file():
        raise RuntimeError(f"anim job failed (rc={proc.returncode}):\n{proc.stdout[-2000:]}")
    res = json.loads(res_path.read_text(encoding="utf-8"))
    if not res.get("ok"):
        raise RuntimeError(f"anim job error:\n{res.get('error', proc.stdout[-2000:])}")

    # Prune constant scale & non-root/pelvis translation channels re-emitted by Blender's glTF sampler
    anim_glb_path = out_dir / "animations.glb"
    keep_all = any(c.get("keep_all_locations") for c in validated["clips"])
    if anim_glb_path.is_file() and not keep_all:
        strip_glb_animation_channels(anim_glb_path, keep_all_locations=False)

    # Attach normalized events & pure-Python QA metrics to clip reports, and write events.json
    events_by_name = {c["name"]: c.get("events") or [] for c in validated["clips"]}
    spec_by_name = {c["name"]: c for c in validated["clips"]}
    clips_out = res.get("clips", [])
    for crep in clips_out:
        crep["events"] = events_by_name.get(crep["name"], [])
        cspec = spec_by_name.get(crep["name"], {})
        if cspec.get("kind") == "cycle":
            crep["params"] = resolved_cycle_params(cspec)
        qa_samples = crep.pop("qa_samples", None)
        if qa_samples is not None:
            crep["qa"] = evaluate_clip_qa(
                qa_samples,
                loop=bool(crep.get("loop", False)),
                in_place_cycle=(cspec.get("kind") == "cycle" and cspec.get("root_motion", "in_place") == "in_place"),
            )

    events_manifest = {
        "name": validated["name"],
        "fps": validated["fps"],
        "clips": {c["name"]: c["events"] for c in clips_out},
    }
    (out_dir / "events.json").write_text(json.dumps(events_manifest, indent=2), encoding="utf-8")

    files_out = list(res.get("files", []))
    if "events.json" not in files_out:
        files_out.append("events.json")

    report = {
        "ok": True,
        "name": validated["name"],
        "fps": validated["fps"],
        "rig": validated["rig"],
        "seconds": round(time.perf_counter() - t0, 2),
        "clips": clips_out,
        "files": files_out,
    }
    if render:
        sheet_p = compose_anim_sheet(out_dir, report)
        if sheet_p is not None:
            report["sheet"] = sheet_p.name
            if sheet_p.name not in report["files"]:
                report["files"].append(sheet_p.name)
        for crep in report["clips"]:
            strip_rel = crep.get("strip")
            if strip_rel and strip_rel not in report["files"]:
                report["files"].append(strip_rel)

    (out_dir / "anim_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report
