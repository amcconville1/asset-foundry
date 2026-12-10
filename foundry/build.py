"""One variant: recipe in; model, parts map, report and sheet out (contract 2.4)."""

from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import blender_run, geom, glb, lineup, parts as registry, recipe as rec, rules, sheet, stats
from .profile import Profile

VIEWS = [
    {"name": "front", "dir": [0, -1, 0], "kind": "shaded"},
    {"name": "side", "dir": [-1, 0, 0], "kind": "shaded"},
    {"name": "back", "dir": [0, 1, 0], "kind": "shaded"},
    {"name": "three_quarter", "dir": [-0.55, -0.75, -0.35], "kind": "shaded"},
    {"name": "top", "dir": [0, 0, -1], "kind": "shaded"},
    {"name": "wire", "dir": [-0.55, -0.75, -0.35], "kind": "wire"},
    {"name": "scale", "dir": [0, -1, 0], "kind": "scale"},
    {"name": "silhouette", "dir": [0, -1, 0], "kind": "silhouette"},
]
RENDER_SIZE = 512


def views_for_front(front: str = "+y") -> list[dict]:
    """Return the 8 build views oriented for either '+y' (default) or '-y' (Blender character) front."""
    if front == "+y":
        return [dict(v) for v in VIEWS]
    if front == "-y":
        return [
            {"name": "front", "dir": [0, 1, 0], "kind": "shaded"},
            {"name": "side", "dir": [1, 0, 0], "kind": "shaded"},
            {"name": "back", "dir": [0, -1, 0], "kind": "shaded"},
            {"name": "three_quarter", "dir": [0.55, 0.75, -0.35], "kind": "shaded"},
            {"name": "top", "dir": [0, 0, -1], "kind": "shaded"},
            {"name": "wire", "dir": [0.55, 0.75, -0.35], "kind": "wire"},
            {"name": "scale", "dir": [0, 1, 0], "kind": "scale"},
            {"name": "silhouette", "dir": [0, 1, 0], "kind": "silhouette"},
        ]
    raise ValueError(f"front: unknown {front!r}; use '+y' or '-y'")


def can_fast_export(asm, family: dict, export_only: bool) -> bool:
    """Return True when `model.glb` can be written directly in Python without launching Blender."""
    if not export_only:
        return False
    if family.get("bake", False):
        return False
    if float(family.get("bevel", 0.0)) != 0.0:
        return False
    if family.get("skin_mode", "none") != "none":
        return False
    if family.get("rig"):
        return False
    user_rm = set(family.get("_user_region_materials", []))
    rm = family.get("region_materials", {})
    for reg in set(asm.mesh.regions) & user_rm:
        rgh = (rm.get(reg) or {}).get("roughness_map")
        if rgh and Path(rgh).is_file():
            try:
                from PIL import Image  # noqa: F401
            except ImportError:
                return False
            break
    return True


def build(recipe: dict, out_dir: Path, profile: Profile, render: bool = True, blender: str | None = None,
          bake_overrides: dict | None = None, export_only: bool = False, mockup: bool = False) -> dict:
    """Builds one variant into `out_dir` and returns its report (also written as report.json)."""
    started = time.monotonic()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "recipe.json").write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    specs = registry.load(profile.parts)
    report: dict = {"name": recipe.get("name"), "family": recipe.get("family"), "ok": False}
    errors = rec.check(recipe, specs)
    if errors:
        report["errors"] = errors
        return _finish(report, out_dir, started)
    try:
        asm = rec.assemble(recipe, specs)
    except (rec.RecipeError, ValueError, KeyError, IndexError, ZeroDivisionError) as e:
        report["errors"] = [str(e)]
        return _finish(report, out_dir, started)
    family = profile.family(asm.family)
    if bake_overrides:
        family = {**family, **{k: v for k, v in bake_overrides.items() if v is not None}}
        if family.get("bake") and family.get("smooth_angle") is None:
            family["smooth"] = True
    skin_mode = family.get("skin_mode", "none")
    if skin_mode not in {"none", "transfer", "bone"}:
        raise ValueError(f"skin_mode: unknown {skin_mode!r}; use none, transfer, or bone")
    if skin_mode == "bone" and not family.get("skin_bone"):
        raise ValueError("skin_bone is required when skin_mode is 'bone'")
    if skin_mode != "none" and not family.get("rig"):
        if profile.reference:
            family["rig"] = str(profile.reference)
        else:
            raise ValueError("skin_mode requires a rig .glb (--rig, family.rig, or foundry.reference)")
    warnings: list[str] = []
    known_regions = set(family["region_tints"]) | set(family.get("region_materials", {}))
    missing_regions = sorted(set(asm.mesh.regions) - known_regions)
    if missing_regions:
        warnings.append(
            f"unlisted region(s) {missing_regions}: no tint or region_materials entry (falling back to mid-grey)"
        )
    if not render and (family.get("rig") or skin_mode != "none"):
        warnings.append(
            "--no-render skips Blender so model.glb and --rig/--skin-mode were not exported; "
            "use --export-only to export without rendering sheets"
        )
    if warnings:
        report["warnings"] = warnings
    open_regions = {
        reg for reg, cfg in family.get("region_materials", {}).items()
        if cfg.get("double_sided") or str(cfg.get("alpha_mode", "OPAQUE")).upper() in ("MASK", "BLEND")
    }
    st = stats.mesh_stats(asm, open_regions=open_regions)
    results = rules.check(st, family)
    report.update(stats=st, rules=rules.as_json(results), mesh_hash=st["mesh_hash"])
    (out_dir / "parts.json").write_text(json.dumps(asm.parts_json(), indent=1), encoding="utf-8")
    run_blender = render or export_only
    if run_blender:
        if can_fast_export(asm, family, export_only):
            glb.export_glb(
                asm,
                out_dir / "model.glb",
                region_tints=family["region_tints"],
                region_materials=family.get("region_materials", {}),
                user_region_materials=family.get("_user_region_materials", []),
                smooth=bool(family.get("smooth", False)),
                smooth_angle=family.get("smooth_angle"),
            )
            report["blender_ok"] = True
            report["uv"] = True
            report["files"] = ["model.glb"]
        else:
            _blender(asm, out_dir, profile, family, report, blender, export_only=export_only)
            if report.get("blender_ok") and (out_dir / "model.glb").is_file():
                try:
                    exported = lineup.inspect_glb(out_dir / "model.glb")
                except (ValueError, OSError):
                    exported = None
                if exported is not None:
                    st["exported_tris"] = exported["tris"]
                    st["exported_tris_per_m"] = exported["tris_per_m"]
                    if exported["tris"] != st["tris"]:
                        st["pre_modifier_tris"] = st["tris"]
                        st["tris"] = exported["tris"]
                        st["tris_per_m"] = exported["tris_per_m"]
                        results = rules.check(st, family)
                        report["rules"] = rules.as_json(results)
            if not export_only and report.get("blender_ok"):
                try:
                    sheet.compose(out_dir, report, family, profile.views)
                    report["sheet"] = "sheet.png"
                    if mockup:
                        size_s = " x ".join(f"{v:.2f}" for v in st["size"]) + " m"
                        mp = sheet.compose_mockup(out_dir, f"{report['name']}  ({st['tris']} tris, {size_s})",
                                                  subtitle=f"family: {report['family']}")
                        if mp is not None:
                            report["mockup"] = mp.name
                except ImportError:
                    pass
    report["ok"] = rules.passed(results) and (not run_blender or report.get("blender_ok", False))
    return _finish(report, out_dir, started)


def _blender(asm, out_dir: Path, profile: Profile, family: dict, report: dict, blender: str | None,
             export_only: bool = False) -> None:
    work = out_dir / "_work"
    work.mkdir(exist_ok=True)
    mesh = asm.mesh
    if mesh.uvs is not None and len(mesh.uvs) == len(mesh.verts):
        fallback_uvs = geom.box_uvs(mesh) if any(u is None for u in mesh.uvs) else None
        uvs = [
            [list(mesh.uvs[a]), list(mesh.uvs[b]), list(mesh.uvs[c])]
            if (mesh.uvs[a] is not None and mesh.uvs[b] is not None and mesh.uvs[c] is not None)
            else fallback_uvs[fi]
            for fi, (a, b, c) in enumerate(mesh.faces)
        ]
    else:
        uvs = geom.box_uvs(mesh)
    data = {"name": asm.name, "verts": mesh.verts, "faces": mesh.faces, "regions": mesh.regions,
            "uvs": uvs, "parts": [{"id": p.id, "faces": [p.faces.start, p.faces.stop]} for p in asm.parts],
            "sockets": {k: f.as_lists() for k, f in asm.sockets.items()}}
    if mesh.colors is not None and len(mesh.colors) == len(mesh.verts):
        data["colors"] = mesh.colors
    (work / "mesh.json").write_text(json.dumps(data), encoding="utf-8")
    job = {"mesh": str(work / "mesh.json"), "out_dir": str(out_dir),
           "views": [] if export_only else views_for_front(family.get("front", "+y")),
           "size": int(family.get("render_size", RENDER_SIZE)),
           "render_engine": family.get("render_engine", "workbench"),
           "export_only": bool(export_only),
           "show_rig_body": bool(family.get("show_rig_body", True)),
           "extent": family.get("extent"), "region_tints": family["region_tints"],
           "region_materials": family.get("region_materials", {}),
           "user_region_materials": family.get("_user_region_materials", []),
           "smooth": bool(family.get("smooth", False)),
           "smooth_angle": family.get("smooth_angle"),
           "bevel": float(family.get("bevel", 0.0)),
           "bake": bool(family.get("bake", False)),
           "bake_size": int(family.get("bake_size", 1024)),
           "bake_samples": int(family.get("bake_samples", 24)),
           "rig": str(Path(family["rig"]).resolve()) if family.get("rig") else None,
           "skin_mode": family.get("skin_mode", "none"),
           "skin_bone": family.get("skin_bone"),
           "reference": str(profile.reference) if profile.reference else None,
           "reference_offset": family["reference_offset"]}
    (work / "job.json").write_text(json.dumps(job), encoding="utf-8")
    exe = blender or blender_run.find(profile.blender)
    proc = blender_run.run_job(exe, work / "job.json")
    result_path = out_dir / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {"ok": False}
    report["blender_ok"] = bool(result.get("ok"))
    report["uv"] = result.get("uv_layers", 0) > 0
    report["files"] = result.get("files", [])
    if not result.get("ok"):
        report.setdefault("errors", []).append("blender: " + (result.get("error") or proc.stdout[-2000:]))
    result_path.unlink(missing_ok=True)
    shutil.rmtree(work, ignore_errors=True)


def _finish(report: dict, out_dir: Path, started: float) -> dict:
    report["seconds"] = round(time.monotonic() - started, 2)
    (out_dir / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def unique_build_dirs(base: Path, items: list[tuple[dict, Path]]) -> list[Path]:
    """Assign collision-safe, case-insensitively unique build subdirectories under `base`."""
    base_dir = Path(base)
    used_lower: set[str] = set()
    out_dirs: list[Path] = []
    for recipe, rp in items:
        raw = str(recipe.get("name") or Path(rp).stem).strip()
        if not raw or raw == "." or "/" in raw or "\\" in raw or ".." in raw or ":" in raw:
            raise ValueError(
                f"unsafe recipe name {raw!r}; use a simple folder-safe name without path separators or '..'"
            )
        cand = raw
        k = 2
        while cand.lower() in used_lower:
            cand = f"{raw}_{k}"
            k += 1
        used_lower.add(cand.lower())
        out_dirs.append(base_dir / cand)
    return out_dirs


def build_many(
    jobs: list[tuple[dict, Path]],
    profile: Profile,
    render: bool = True,
    *,
    bake_overrides: dict | None = None,
    export_only: bool = False,
    mockup: bool = False,
) -> list[dict]:
    """Builds variants in parallel, `profile.parallel` Blender processes at a time."""
    exe = blender_run.find(profile.blender) if (render and not export_only) else None
    with ThreadPoolExecutor(max_workers=max(1, profile.parallel)) as pool:
        return list(
            pool.map(
                lambda j: build(
                    j[0],
                    j[1],
                    profile,
                    render=render,
                    blender=exe,
                    bake_overrides=bake_overrides,
                    export_only=export_only,
                    mockup=mockup,
                ),
                jobs,
            )
        )
