"""Declarative character assembler (`foundry assemble manifest.json --out dir`).

Combines one `foundry rig` `.glb` (armature + optional base body mesh) with any number of
built `.glb` attachments (armour, cloth, props, held weapons), applying per-attachment
`transfer` or `bone` (including split `mirror_bone`) skinning and optional socket snapping
into a single unified skinned `model.glb`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import time
from pathlib import Path

from . import blender_run, build as builder, recipe as rec

ASSEMBLE_JOB_SCRIPT = Path(__file__).resolve().parent / "blender_side" / "assemble_job.py"
MANIFEST_KEYS = {"name", "rig", "keep_body", "attachments", "render_size", "bone_map"}
ATTACHMENT_KEYS = {
    "id", "mesh", "recipe", "skin_mode", "bone", "mirror_bone",
    "exclude_bones", "transfer_bones",
    "offset", "rotate", "scale", "snap_socket", "from_socket", "smooth_angle",
}
SKIN_MODES = {"transfer", "bone"}


def _resolve(raw: str, base_dir: Path | None) -> str:
    p = Path(raw)
    if p.is_absolute():
        return str(p)
    if base_dir is not None and (base_dir / p).exists():
        return str((base_dir / p).resolve())
    return str(p.resolve()) if p.exists() else str((base_dir / p).resolve() if base_dir is not None else p.resolve())


def validate_manifest(raw: dict, base_dir: Path | None = None) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("assemble manifest must be a JSON object")
    bad = sorted(set(raw) - MANIFEST_KEYS)
    if bad:
        raise ValueError(f"assemble manifest: unknown key(s) {bad}; allowed: {sorted(MANIFEST_KEYS)}")
    name = str(raw.get("name", "")).strip()
    if not name:
        raise ValueError("assemble manifest: missing non-empty 'name'")
    rig_raw = raw.get("rig")
    if not isinstance(rig_raw, str) or not rig_raw.strip():
        raise ValueError("assemble manifest: missing 'rig' path")
    keep_body = bool(raw.get("keep_body", True))
    render_size = int(raw.get("render_size", 640))
    if not (128 <= render_size <= 2048):
        raise ValueError(f"assemble manifest: render_size must be in [128, 2048] (got {render_size})")
    bone_map_raw = raw.get("bone_map")
    if bone_map_raw is not None:
        if not isinstance(bone_map_raw, dict) or not all(
            isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip()
            for k, v in bone_map_raw.items()
        ):
            raise ValueError("assemble manifest: 'bone_map' must be a dict of {old_bone: new_bone} strings")
        bone_map = {k.strip(): v.strip() for k, v in bone_map_raw.items()}
    else:
        bone_map = {}

    atts_raw = raw.get("attachments")
    if not isinstance(atts_raw, list):
        raise ValueError("assemble manifest: 'attachments' must be a list")

    seen: set[str] = set()
    attachments: list[dict] = []
    for i, a in enumerate(atts_raw):
        if not isinstance(a, dict):
            raise ValueError(f"attachments[{i}]: expected a JSON object")
        abad = sorted(set(a) - ATTACHMENT_KEYS)
        if abad:
            raise ValueError(f"attachments[{i}]: unknown key(s) {abad}; allowed: {sorted(ATTACHMENT_KEYS)}")
        aid = str(a.get("id") or f"part_{i}").strip()
        if aid in seen:
            raise ValueError(f"attachments[{i}]: duplicate id {aid!r}")
        seen.add(aid)
        mesh_raw = a.get("mesh")
        recipe_raw = a.get("recipe")
        has_mesh = isinstance(mesh_raw, str) and bool(mesh_raw.strip())
        has_recipe = isinstance(recipe_raw, str) and bool(recipe_raw.strip())
        if has_mesh and has_recipe:
            raise ValueError(f"attachment {aid!r}: set 'mesh' or 'recipe', not both")
        if not has_mesh and not has_recipe:
            raise ValueError(f"attachment {aid!r}: missing 'mesh' or 'recipe' path")
        mode = str(a.get("skin_mode", "transfer"))
        if mode not in SKIN_MODES:
            raise ValueError(f"attachment {aid!r}: unknown skin_mode {mode!r}; allowed: {sorted(SKIN_MODES)}")
        bone = a.get("bone")
        if mode == "bone" and (not isinstance(bone, str) or not bone.strip()):
            raise ValueError(f"attachment {aid!r}: 'bone' is required when skin_mode == 'bone'")
        mirror_bone = a.get("mirror_bone")
        if mirror_bone is not None and (not isinstance(mirror_bone, str) or not mirror_bone.strip()):
            raise ValueError(f"attachment {aid!r}: 'mirror_bone' must be a non-empty bone name")
        exclude_bones = a.get("exclude_bones")
        transfer_bones = a.get("transfer_bones")
        if exclude_bones is not None and not isinstance(exclude_bones, list):
            raise ValueError(f"attachment {aid!r}: 'exclude_bones' must be a list of bone names")
        if transfer_bones is not None and not isinstance(transfer_bones, list):
            raise ValueError(f"attachment {aid!r}: 'transfer_bones' must be a list of bone names")
        offset = list(a.get("offset", [0.0, 0.0, 0.0]))
        rotate = list(a.get("rotate", [0.0, 0.0, 0.0]))
        if len(offset) != 3 or len(rotate) != 3:
            raise ValueError(f"attachment {aid!r}: 'offset' and 'rotate' must be 3-number lists")
        scale = float(a.get("scale", 1.0))
        if scale <= 0.0:
            raise ValueError(f"attachment {aid!r}: 'scale' must be > 0")
        attachments.append({
            "id": aid,
            "mesh": _resolve(mesh_raw, base_dir) if has_mesh else None,
            "recipe": _resolve(recipe_raw, base_dir) if has_recipe else None,
            "skin_mode": mode,
            "bone": bone,
            "mirror_bone": mirror_bone,
            "exclude_bones": [str(b) for b in exclude_bones] if exclude_bones else [],
            "transfer_bones": [str(b) for b in transfer_bones] if transfer_bones else [],
            "offset": [float(x) for x in offset],
            "rotate": [float(x) for x in rotate],
            "scale": scale,
            "snap_socket": a.get("snap_socket"),
            "from_socket": a.get("from_socket"),
            "smooth_angle": float(a["smooth_angle"]) if a.get("smooth_angle") is not None else None,
        })

    return {
        "name": name,
        "rig": _resolve(rig_raw, base_dir),
        "keep_body": keep_body,
        "render_size": render_size,
        "bone_map": bone_map,
        "attachments": attachments,
    }


def assemble_character(
    manifest: dict,
    out_dir: Path,
    profile=None,
    base_dir: Path | None = None,
    render: bool = True,
    timeout: float = 300.0,
) -> dict:
    """Run Blender assembly job, export unified `model.glb`, and optionally render turnaround."""
    t0 = time.perf_counter()
    cfg = validate_manifest(manifest, base_dir=base_dir)
    if not Path(cfg["rig"]).is_file():
        raise FileNotFoundError(f"rig not found: {cfg['rig']}")
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build any direct `.json` recipe attachments in parallel (export-only) before assembling
    recipe_atts = [a for a in cfg["attachments"] if a.get("recipe")]
    for a in recipe_atts:
        if not Path(a["recipe"]).is_file():
            raise FileNotFoundError(f"attachment {a['id']!r} recipe not found: {a['recipe']}")
    if recipe_atts:
        parts_dir = out_dir / "_parts"

        def _build_one(att: dict) -> tuple[str, str]:
            r_data = rec.load(att["recipe"])
            p_out = parts_dir / att["id"]
            builder.build(r_data, p_out, profile, export_only=True)
            return att["id"], str((p_out / "model.glb").resolve())

        with ThreadPoolExecutor(max_workers=min(4, len(recipe_atts))) as ex:
            built_map = dict(ex.map(_build_one, recipe_atts))
        for a in recipe_atts:
            a["mesh"] = built_map[a["id"]]

    for a in cfg["attachments"]:
        if not a.get("mesh") or not Path(a["mesh"]).is_file():
            raise FileNotFoundError(f"attachment {a['id']!r} mesh not found: {a.get('mesh')}")

    job = {**cfg, "out_dir": str(out_dir), "render": bool(render)}
    job_path = out_dir / "assemble_job.json"
    job_path.write_text(json.dumps(job, indent=1), encoding="utf-8")

    blender_cfg = getattr(profile, "blender", None) if profile is not None else None
    exe = blender_run.find(blender_cfg)
    proc = blender_run.run(exe, ASSEMBLE_JOB_SCRIPT, [str(job_path)], timeout=timeout)

    res_path = out_dir / "result.json"
    if not res_path.is_file():
        raise RuntimeError(f"assemble job failed (rc={proc.returncode}):\n{proc.stdout[-2000:]}")
    res = json.loads(res_path.read_text(encoding="utf-8"))
    if not res.get("ok"):
        raise RuntimeError(f"assemble job error:\n{res.get('error', proc.stdout[-2000:])}")

    report = {
        "ok": True,
        "name": cfg["name"],
        "seconds": round(time.perf_counter() - t0, 2),
        "tris": res.get("tris", 0),
        "verts": res.get("verts", 0),
        "bones": res.get("bones", 0),
        "meshes": res.get("meshes", 0),
        "unweighted_verts": res.get("unweighted_verts", 0),
        "height_m": res.get("height_m", 0.0),
        "min_z": res.get("min_z", 0.0),
        "files": res.get("files", []),
    }
    if render:
        from . import sheet as sheet_mod
        from .rig.from_concept import compose_concept_turnaround

        title = f"{cfg['name']}  ({report['tris']} tris, {report['bones']} bones, {report['height_m']:.2f} m)"
        subtitle = f"{report['meshes']} meshes | {report['unweighted_verts']} unweighted verts | min_z={report['min_z']:.3f} m"
        sheet_p = compose_concept_turnaround(out_dir, title=title, subtitle=subtitle)
        if sheet_p is not None:
            report["sheet"] = sheet_p.name
            report["files"].append(sheet_p.name)
        mockup_p = sheet_mod.compose_mockup(out_dir, title=title, subtitle=subtitle, cell_px=cfg["render_size"])
        if mockup_p is not None:
            report["mockup"] = mockup_p.name
            report["files"].append(mockup_p.name)

    (out_dir / "assemble_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report
