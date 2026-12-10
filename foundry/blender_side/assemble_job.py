"""Runs inside Blender to assemble a rig .glb + multiple built attachments into one skinned model.glb."""

from __future__ import annotations

import json
import math
import os
import sys
import traceback

import bpy
from mathutils import Euler, Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bake as pbr_bake
import job as job_utils


def _import_gltf_clean(path: str):
    before = set(bpy.data.objects)
    try:
        bpy.ops.import_scene.gltf(filepath=os.path.normpath(path), disable_bone_shape=True)
    except TypeError:
        bpy.ops.import_scene.gltf(filepath=os.path.normpath(path))
    view_objs = set(bpy.context.view_layer.objects)
    imported = [o for o in bpy.data.objects if o not in before and o in view_objs]
    for o in list(bpy.data.objects):
        if o not in before and o not in view_objs:
            bpy.data.objects.remove(o, do_unlink=True)
    return imported


def _apply_transform(obj: bpy.types.Object, mat: Matrix) -> None:
    obj.rotation_mode = "XYZ"
    obj.matrix_world = mat @ obj.matrix_world
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


def _bind_attachment(
    meshes: list[bpy.types.Object],
    armature: bpy.types.Object,
    body_source: bpy.types.Object | None,
    att: dict,
) -> None:
    mode = att["skin_mode"]
    bone_names = {b.name for b in armature.data.bones}
    for obj in meshes:
        obj.vertex_groups.clear()
        for m in list(obj.modifiers):
            if m.type == "ARMATURE":
                obj.modifiers.remove(m)

        if att.get("smooth_angle") is not None:
            pbr_bake.prepare_geometry(obj, smooth=True, bevel=0.0, triangulate=True, smooth_angle=att["smooth_angle"])

        if mode == "transfer":
            if body_source is None:
                raise ValueError(f"attachment {att['id']!r}: skin_mode='transfer' requires a weighted body mesh on the rig")
            for vg in body_source.vertex_groups:
                if vg.name not in obj.vertex_groups:
                    obj.vertex_groups.new(name=vg.name)
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            dt = obj.modifiers.new("FoundrySkinTransfer", "DATA_TRANSFER")
            dt.object = body_source
            dt.use_vert_data = True
            dt.data_types_verts = {"VGROUP_WEIGHTS"}
            dt.vert_mapping = "POLYINTERP_NEAREST"
            dt.layers_vgroup_select_src = "ALL"
            dt.layers_vgroup_select_dst = "NAME"
            bpy.ops.object.modifier_apply(modifier=dt.name)
            exc = set(att.get("exclude_bones") or [])
            inc = set(att.get("transfer_bones") or [])
            if exc or inc:
                for vg in list(obj.vertex_groups):
                    if (exc and vg.name in exc) or (inc and vg.name not in inc):
                        obj.vertex_groups.remove(vg)
                # Reassign any vertex orphaned by bone filtering to the nearest allowed deform bone
                allowed = [
                    (b.name, armature.matrix_world @ ((b.head_local + b.tail_local) * 0.5))
                    for b in armature.data.bones
                    if b.use_deform and (not exc or b.name not in exc) and (not inc or b.name in inc)
                ]
                if allowed:
                    mw = obj.matrix_world
                    for v in obj.data.vertices:
                        if not any(g.weight > 1e-6 for g in v.groups):
                            wp = mw @ v.co
                            best_name = min(allowed, key=lambda pair: (wp - pair[1]).length_squared)[0]
                            vg = obj.vertex_groups.get(best_name) or obj.vertex_groups.new(name=best_name)
                            vg.add([v.index], 1.0, "REPLACE")
            pbr_bake._smooth_and_normalize_weights(obj, factor=0.5, passes=2, limit=4)
        elif mode == "bone":
            bone = att["bone"]
            mirror_bone = att.get("mirror_bone")
            if bone not in bone_names:
                raise ValueError(f"attachment {att['id']!r}: bone {bone!r} not in rig")
            if mirror_bone and mirror_bone not in bone_names:
                raise ValueError(f"attachment {att['id']!r}: mirror_bone {mirror_bone!r} not in rig")
            if mirror_bone:
                vg_l = obj.vertex_groups.new(name=bone)
                vg_r = obj.vertex_groups.new(name=mirror_bone)
                mw = obj.matrix_world
                pos_idx, neg_idx = [], []
                for v in obj.data.vertices:
                    wx = (mw @ v.co).x
                    (pos_idx if wx >= 0.0 else neg_idx).append(v.index)
                if pos_idx:
                    vg_l.add(pos_idx, 1.0, "REPLACE")
                if neg_idx:
                    vg_r.add(neg_idx, 1.0, "REPLACE")
            else:
                vg = obj.vertex_groups.new(name=bone)
                vg.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")

        obj.parent = armature
        obj.matrix_parent_inverse = armature.matrix_world.inverted()
        arm_mod = obj.modifiers.new("Armature", "ARMATURE")
        arm_mod.object = armature


def _dedup_materials(meshes: list[bpy.types.Object]) -> None:
    """Merge duplicate `.001/.002` materials imported from multiple GLBs when their base name & BSDF values match."""
    import re

    def _sig(mat: bpy.types.Material):
        base = re.sub(r"\.\d{3}$", "", mat.name)
        if not mat.use_nodes or mat.node_tree is None:
            return (base, None)
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None or any(inp.is_linked for inp in bsdf.inputs):
            return None  # keep textured/custom shader graphs distinct
        vals = []
        for k in ("Base Color", "Metallic", "Roughness", "Emission Color", "Emission Strength", "Alpha"):
            inp = bsdf.inputs.get(k)
            if inp is not None:
                v = inp.default_value
                vals.append(tuple(round(float(x), 3) for x in v) if hasattr(v, "__len__") else round(float(v), 3))
        return (base, tuple(vals))

    canon: dict = {}
    for obj in meshes:
        for i, mat in enumerate(obj.data.materials):
            if mat is None:
                continue
            key = _sig(mat)
            if key is None:
                continue
            if key in canon:
                obj.data.materials[i] = canon[key]
            else:
                mat.name = key[0]
                canon[key] = mat


def _render_turnaround(meshes: list[bpy.types.Object], out_dir: str, size: int) -> list[str]:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = scene.render.resolution_y = size
    world = bpy.data.worlds.new("World")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.30, 0.32, 0.36, 1.0)
        bg.inputs[1].default_value = 0.85
    scene.view_settings.view_transform = "AgX"

    lo, hi = job_utils.bounds(meshes)
    centre = (lo + hi) / 2
    span = max(hi - lo) * 1.18
    cam = job_utils.camera(span)
    job_utils._setup_studio_lights(centre, max(span, 0.5))

    files = []
    for name, d in (
        ("front", (0.0, 1.0, 0.0)),
        ("three_quarter", (0.55, 0.75, -0.20)),
        ("side", (1.0, 0.0, 0.0)),
        ("back", (0.0, -1.0, 0.0)),
    ):
        job_utils.aim(cam, centre, Vector(d), span)
        path = os.path.join(out_dir, "renders", f"{name}.png")
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        files.append(f"renders/{name}.png")
    return files


def main():
    job_path = sys.argv[sys.argv.index("--") + 1]
    with open(job_path, encoding="utf-8") as f:
        cfg = json.load(f)
    out_dir = cfg["out_dir"]
    os.makedirs(os.path.join(out_dir, "renders"), exist_ok=True)
    result = {"ok": False, "files": []}
    try:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        rig_objs = _import_gltf_clean(cfg["rig"])
        armatures = [o for o in rig_objs if o.type == "ARMATURE"]
        if not armatures:
            raise ValueError(f"rig {cfg['rig']!r} contains no ARMATURE")
        armature = armatures[0]
        body_meshes = [o for o in rig_objs if o.type == "MESH" and len(o.vertex_groups) > 0]
        body_source = body_meshes[0] if body_meshes else None

        export_meshes: list[bpy.types.Object] = list(body_meshes) if cfg.get("keep_body", True) else []

        for att in cfg.get("attachments", []):
            att_objs = _import_gltf_clean(att["mesh"])
            att_meshes = [o for o in att_objs if o.type == "MESH"]
            att_empties = {o.name: o for o in att_objs if o.type == "EMPTY"}
            if not att_meshes:
                raise ValueError(f"attachment {att['id']!r} ({att['mesh']}) contains no MESH")

            # Compute placement transform
            rot_m = Euler([math.radians(a) for a in att["rotate"]], "XYZ").to_matrix().to_4x4()
            scl_m = Matrix.Diagonal((att["scale"], att["scale"], att["scale"], 1.0))
            off_m = Matrix.Translation(Vector(att["offset"]))
            xform = off_m @ rot_m @ scl_m

            snap = att.get("snap_socket")
            if snap:
                if snap not in armature.data.bones:
                    raise ValueError(f"attachment {att['id']!r}: snap_socket {snap!r} not in rig bones")
                b = armature.data.bones[snap]
                sock_world = armature.matrix_world @ b.matrix_local
                from_name = att.get("from_socket")
                from_inv = Matrix.Identity(4)
                if from_name:
                    target_e = att_empties.get(from_name) or att_empties.get("socket_" + from_name)
                    if target_e is not None:
                        from_inv = target_e.matrix_world.inverted()
                xform = sock_world @ off_m @ rot_m @ scl_m @ from_inv

            for m in att_meshes:
                m.parent = None
                _apply_transform(m, xform)
            _bind_attachment(att_meshes, armature, body_source, att)
            export_meshes.extend(att_meshes)

            # Remove duplicate armatures / helper empties from the attachment import
            for o in att_objs:
                if o not in att_meshes and o.name in bpy.data.objects:
                    bpy.data.objects.remove(o, do_unlink=True)

        # Drop rig body meshes after transfer if keep_body is false
        if not cfg.get("keep_body", True):
            for bm in body_meshes:
                if bm.name in bpy.data.objects:
                    bpy.data.objects.remove(bm, do_unlink=True)

        # Deduplicate materials with identical base names & Principled BSDF parameters across imported parts
        _dedup_materials(export_meshes)

        # Optional engine-specific bone renaming (updates armature bones & matching vertex groups)
        bone_map = cfg.get("bone_map") or {}
        if bone_map:
            for old, new in bone_map.items():
                if old in armature.data.bones:
                    armature.data.bones[old].name = new
                for m in export_meshes:
                    vg = m.vertex_groups.get(old)
                    if vg is not None:
                        vg.name = new

        export_objs = [armature, *export_meshes]
        out_glb = os.path.join(out_dir, "model.glb")
        job_utils.export(out_glb, export_objs, with_tangents=True, skinned=True)
        result["files"].append("model.glb")

        # Stats
        tris = verts = unweighted = 0
        for m in export_meshes:
            me = m.data
            me.calc_loop_triangles()
            tris += len(me.loop_triangles)
            verts += len(me.vertices)
            for v in me.vertices:
                if not any(g.weight > 1e-6 for g in v.groups):
                    unweighted += 1
        lo, hi = job_utils.bounds(export_meshes)
        result.update(
            tris=tris,
            verts=verts,
            bones=len(armature.data.bones),
            meshes=len(export_meshes),
            unweighted_verts=unweighted,
            min_z=round(lo.z, 4),
            height_m=round(hi.z - lo.z, 4),
        )
        if cfg.get("render", True):
            result["files"].extend(_render_turnaround(export_meshes, out_dir, int(cfg.get("render_size", 640))))
        result["ok"] = True
    except Exception:
        result["error"] = traceback.format_exc()
    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
