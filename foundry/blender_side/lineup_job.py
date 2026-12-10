"""Runs inside Blender (`blender --background --factory-startup --python lineup_job.py -- job.json`).

Imports multiple `.glb` assets at 1:1 relative scale, translates each asset by its
precomputed layout offset, adds a subtle studio ground plane at z = 0 without inflating
framing bounds, and renders the 4 orthographic turnaround panels into `out_dir`.
"""

from __future__ import annotations

import json
import os
import sys
import traceback

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import assemble_job
import bake as pbr_bake
import job as job_utils


def _add_ground_plane(centre: Vector, span: float) -> bpy.types.Object:
    half = 2.0 * max(float(span), 1.0)
    cx, cy = float(centre.x), float(centre.y)
    verts = [
        (cx - half, cy - half, 0.0),
        (cx + half, cy - half, 0.0),
        (cx + half, cy + half, 0.0),
        (cx - half, cy + half, 0.0),
    ]
    mesh = bpy.data.meshes.new("FoundryGround")
    mesh.from_pydata(verts, [], [(0, 1, 2, 3)])
    mesh.update()

    mat = bpy.data.materials.new("FoundryGroundMat")
    if mat.node_tree is None:
        mat.use_nodes = True
    mat.diffuse_color = (0.20, 0.22, 0.25, 1.0)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.20, 0.22, 0.25, 1.0)
        bsdf.inputs["Metallic"].default_value = 0.0
        bsdf.inputs["Roughness"].default_value = 0.90
    mesh.materials.append(mat)

    obj = bpy.data.objects.new("FoundryGround", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _configure_world_studio(world: bpy.types.World) -> None:
    if world.node_tree is None:
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.30, 0.32, 0.36, 1.0)
        bg.inputs[1].default_value = 0.85


def main() -> None:
    job_path = sys.argv[sys.argv.index("--") + 1]
    with open(job_path, encoding="utf-8") as f:
        job = json.load(f)
    out_dir = job["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    result: dict = {"ok": False, "files": [], "actual_bounds": {}, "error": None}
    try:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        mode = str(job.get("mode", "lineup")).strip().lower()
        imported_meshes: list[bpy.types.Object] = []
        asset_objects: list[tuple[str, list[bpy.types.Object]]] = []

        for asset in job["assets"]:
            objs = assemble_job._import_gltf_clean(asset["path"])
            asset_meshes = [o for o in objs if o.type == "MESH"]
            if not asset_meshes:
                raise ValueError(f"asset {asset['name']!r} ({asset['path']}) contains no MESH")
            off = Vector(asset["offset"])
            for o in objs:
                if o.parent is None:
                    o.location += off
            bpy.context.view_layer.update()
            alo, ahi = job_utils.bounds(asset_meshes)
            result["actual_bounds"][asset["name"]] = {
                "bounds_min": [round(float(alo.x), 6), round(float(alo.y), 6), round(float(alo.z), 6)],
                "bounds_max": [round(float(ahi.x), 6), round(float(ahi.y), 6), round(float(ahi.z), 6)],
            }
            imported_meshes.extend(asset_meshes)
            asset_objects.append((asset["name"], objs))

        if not imported_meshes:
            raise ValueError("lineup contains no imported meshes")

        # Compute combined framing bounds BEFORE adding the studio ground plane.
        lo, hi = job_utils.bounds(imported_meshes)
        centre = (lo + hi) * 0.5
        raw_span = max(float(hi.x - lo.x), float(hi.y - lo.y), float(hi.z - lo.z))
        if mode != "diff":
            _add_ground_plane(centre, raw_span)

        scene = bpy.context.scene
        size = int(job.get("size", 768))
        scene.render.resolution_x = scene.render.resolution_y = size
        world = bpy.data.worlds.new("World")
        scene.world = world

        engine = str(job.get("engine", "eevee")).strip().lower()
        light_span = max(raw_span * 1.15, 0.5)
        if engine == "cycles":
            pbr_bake.setup_cycles(samples=16)
            _configure_world_studio(world)
            scene.view_settings.view_transform = "AgX"
            job_utils._setup_studio_lights(centre, light_span)
        elif engine == "workbench":
            scene.render.engine = "BLENDER_WORKBENCH"
            job_utils.style(scene, world, "shaded")
        else:
            scene.render.engine = "BLENDER_EEVEE"
            _configure_world_studio(world)
            scene.view_settings.view_transform = "AgX"
            job_utils._setup_studio_lights(centre, light_span)

        cam = job_utils.camera(light_span)
        if mode == "diff":
            for idx, (asset_name, _) in enumerate(asset_objects):
                for other_idx, (_, other_objs) in enumerate(asset_objects):
                    hide = other_idx != idx
                    for o in other_objs:
                        o.hide_render = hide
                        o.hide_viewport = hide
                bpy.context.view_layer.update()
                for view in job["views"]:
                    v_extent = job_utils.projected_extent(lo, hi, view["dir"], pad=1.15)
                    job_utils.aim(cam, centre, Vector(view["dir"]), v_extent)
                    fname = f"{asset_name}_{view['name']}.png"
                    scene.render.filepath = os.path.join(out_dir, fname)
                    bpy.ops.render.render(write_still=True)
                    result["files"].append(fname)
        else:
            for view in job["views"]:
                v_extent = job_utils.projected_extent(lo, hi, view["dir"], pad=1.15)
                job_utils.aim(cam, centre, Vector(view["dir"]), v_extent)
                fname = f"{view['name']}.png"
                scene.render.filepath = os.path.join(out_dir, fname)
                bpy.ops.render.render(write_still=True)
                result["files"].append(fname)

        result["ok"] = True
    except Exception:
        result["error"] = traceback.format_exc()

    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)


if __name__ == "__main__":
    main()
