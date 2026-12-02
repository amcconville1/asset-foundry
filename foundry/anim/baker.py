"""Orchestrates Blender animation baking and motion contact-sheet generation."""

from __future__ import annotations

import json
import time
from pathlib import Path

from .. import blender_run
from .sheet import compose_anim_sheet
from .spec import validate_anim_spec

ANIM_JOB_SCRIPT = Path(__file__).resolve().parent.parent / "blender_side" / "anim_job.py"


def bake_animations(
    spec: dict,
    out_dir: Path,
    profile=None,
    base_dir: Path | None = None,
    rig_override: str | None = None,
    render: bool = True,
    frames_per_strip: int = 6,
    render_size: int = 320,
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

    report = {
        "ok": True,
        "name": validated["name"],
        "fps": validated["fps"],
        "rig": validated["rig"],
        "seconds": round(time.perf_counter() - t0, 2),
        "clips": res.get("clips", []),
        "files": res.get("files", []),
    }
    if render:
        sheet_p = compose_anim_sheet(out_dir, report)
        if sheet_p is not None:
            report["sheet"] = sheet_p.name
            report["files"].append(sheet_p.name)

    (out_dir / "anim_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report
