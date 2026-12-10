"""Runs inside Blender to normalize, decimate, UV-project, and auto-rig an organic humanoid mesh.

Expects a JSON job file passed after `--` with:
  - `name`: output character name
  - `raw_glb`: path to input sculpted / image-to-3D `.glb` mesh
  - `rgba_png`: optional path to transparent-background front-facing concept RGBA image
  - `out_dir`: directory for `rig.glb`, optional `albedo.png`, `renders/*.png`, and `result.json`
  - `proportions`: validated humanoid rig proportions dict
  - `joints`: precomputed bone joint dict from `foundry.rig.humanoid.compute_joints`
  - `target_tris`: triangle budget for collapse decimation (default 8500)
  - `erode_edge`: pixels eroded inward from RGBA alpha before color dilation (default 4)
  - `rot_z_deg`: optional manual Z rotation override in degrees (default 0.0)
  - `render`: bool (default True)
  - `size`: studio render resolution in pixels (default 512)
"""

from __future__ import annotations

import json
import math
import os
import sys
import traceback

import bmesh
import bpy
from mathutils import Euler, Vector
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import job as job_utils
import rig_job


def dilate_rgba_rgb(
    rgba: np.ndarray,
    iters: int = 32,
    erode_edge: int = 4,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Erode dark anti-aliased silhouette fringes, then dilate clean interior colors outward."""
    raw_alpha = rgba[:, :, 3] > 200
    ys, xs = np.where(raw_alpha)
    if len(xs) == 0:
        h, w = rgba.shape[:2]
        return rgba[:, :, :3].copy(), (0, 0, w - 1, h - 1)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))

    mask = raw_alpha.copy()
    for _ in range(max(0, erode_edge)):
        eroded = mask.copy()
        eroded[1:, :] &= mask[:-1, :]
        eroded[:-1, :] &= mask[1:, :]
        eroded[:, 1:] &= mask[:, :-1]
        eroded[:, :-1] &= mask[:, 1:]
        if eroded.sum() < 100:
            break
        mask = eroded

    rgb = rgba[:, :, :3].astype(np.float32).copy()
    for _ in range(max(1, iters)):
        if mask.all():
            break
        acc = np.zeros_like(rgb)
        cnt = np.zeros(mask.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sm = np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
            sc = np.roll(np.roll(rgb, dy, axis=0), dx, axis=1)
            if dy == 1:
                sm[0, :] = False
            elif dy == -1:
                sm[-1, :] = False
            if dx == 1:
                sm[:, 0] = False
            elif dx == -1:
                sm[:, -1] = False
            acc += sc * sm[:, :, None]
            cnt += sm.astype(np.float32)
        fill = (~mask) & (cnt > 0)
        rgb[fill] = acc[fill] / cnt[fill, None]
        mask[fill] = True
    return np.clip(rgb, 0, 255).astype(np.uint8), bbox


def sample_crown_color(rgb: np.ndarray, alpha: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """Sample median color near top-center of head (hair or hood) for clean back-of-head shading."""
    x0, y0, x1, y1 = bbox
    h = max(1, y1 - y0)
    cx = (x0 + x1) // 2
    hw = max(8, int((x1 - x0) * 0.06))
    y_start = y0 + int(h * 0.015)
    y_end = max(y_start + 1, y0 + int(h * 0.055))
    patch_m = alpha[y_start:y_end, max(0, cx - hw) : min(rgb.shape[1], cx + hw)] > 128
    patch_c = rgb[y_start:y_end, max(0, cx - hw) : min(rgb.shape[1], cx + hw)]
    if patch_m.any():
        return np.median(patch_c[patch_m], axis=0).astype(np.float32) / 255.0
    return np.array([0.24, 0.18, 0.13], dtype=np.float32)


def import_raw_mesh(glb_path: str) -> bpy.types.Object:
    bpy.ops.import_scene.gltf(filepath=glb_path)
    # Exclude glTF importer bone custom-shape helper meshes (e.g., 80-tri Icosphere)
    bone_shapes = set()
    for o in bpy.data.objects:
        if o.type == "ARMATURE" and o.pose:
            for pb in o.pose.bones:
                if pb.custom_shape:
                    bone_shapes.add(pb.custom_shape)
    meshes = [
        o for o in bpy.context.view_layer.objects
        if o.type == "MESH" and o not in bone_shapes and not o.name.startswith("Icosphere")
    ]
    if not meshes:
        raise RuntimeError(f"No mesh found in {glb_path}")
    for o in bpy.context.view_layer.objects:
        o.select_set(o in meshes)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for o in list(bpy.context.view_layer.objects):
        if o != obj:
            bpy.data.objects.remove(o, do_unlink=True)
    for mod in list(obj.modifiers):
        obj.modifiers.remove(mod)
    obj.vertex_groups.clear()
    return obj


def orient_and_normalize(obj: bpy.types.Object, target_height: float, rot_z_deg: float = 0.0) -> tuple[Vector, Vector]:
    """Orient upright (+Z up, arms spanning X, facing -Y), feet at Z=0, scaled to `target_height`."""
    if abs(rot_z_deg) > 1e-3:
        obj.rotation_euler = Euler((0.0, 0.0, math.radians(rot_z_deg)), "XYZ")
        bpy.context.view_layer.update()
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    def _bounds():
        vw = [obj.matrix_world @ v.co for v in obj.data.vertices]
        xs = [v.x for v in vw]
        ys = [v.y for v in vw]
        zs = [v.z for v in vw]
        return vw, min(xs), max(xs), min(ys), max(ys), min(zs), max(zs)

    vw, min_x, max_x, min_y, max_y, min_z, max_z = _bounds()
    if (max_y - min_y) > (max_x - min_x) * 1.15:
        obj.rotation_euler = Euler((0.0, 0.0, math.radians(90.0)), "XYZ")
        bpy.context.view_layer.update()
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        vw, min_x, max_x, min_y, max_y, min_z, max_z = _bounds()

    span_z = max(max_z - min_z, 1e-4)
    foot_verts = [v for v in vw if v.z < min_z + span_z * 0.08]
    if foot_verts:
        foot_mid_y = sum(v.y for v in foot_verts) / len(foot_verts)
        body_mid_y = (min_y + max_y) * 0.5
        if foot_mid_y > body_mid_y + 0.005 * span_z:
            obj.rotation_euler = Euler((0.0, 0.0, math.pi), "XYZ")
            bpy.context.view_layer.update()
            bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
            vw, min_x, max_x, min_y, max_y, min_z, max_z = _bounds()
            span_z = max(max_z - min_z, 1e-4)

    scale = target_height / span_z
    cx = (min_x + max_x) * 0.5
    cy = (min_y + max_y) * 0.5
    obj.location = Vector((-cx * scale, -cy * scale, -min_z * scale))
    obj.scale = Vector((scale, scale, scale))
    bpy.context.view_layer.update()
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    vw, min_x, max_x, min_y, max_y, min_z, max_z = _bounds()
    return Vector((min_x, min_y, min_z)), Vector((max_x, max_y, max_z))


def decimate_game_ready(obj: bpy.types.Object, target_tris: int = 8500) -> int:
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()

    cur_tris = len(obj.data.polygons)
    if target_tris > 0 and cur_tris > target_tris:
        mod = obj.modifiers.new("Decimate", "DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = max(0.02, min(1.0, target_tris / float(cur_tris)))
        mod.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=mod.name)

    for p in obj.data.polygons:
        p.use_smooth = True
    obj.data.update()
    return len(obj.data.polygons)


def apply_orthographic_uv_texture(
    obj: bpy.types.Object,
    rgba_path: str,
    out_dir: str,
    lo: Vector,
    hi: Vector,
    neck_z: float,
    erode_edge: int = 4,
) -> str:
    """Assign orthographic concept UVs (packed into glTF) + clean back-of-head crown material."""
    bl_im = bpy.data.images.load(rgba_path)
    w_img, h_img = bl_im.size[0], bl_im.size[1]
    pix = np.empty(w_img * h_img * 4, dtype=np.float32)
    bl_im.pixels.foreach_get(pix)
    rgba = np.clip(pix.reshape((h_img, w_img, 4))[::-1, :, :] * 255.0, 0, 255).astype(np.uint8)
    bpy.data.images.remove(bl_im)

    dilated_rgb, bbox = dilate_rgba_rgb(rgba, iters=32, erode_edge=erode_edge)
    crown_rgb = sample_crown_color(dilated_rgb, rgba[:, :, 3], bbox)
    x0, y0, x1, y1 = bbox

    cropped = dilated_rgb[y0 : y1 + 1, x0 : x1 + 1, :]
    ch, cw = cropped.shape[:2]
    tex_img = bpy.data.images.new(name=f"{obj.name}_albedo", width=cw, height=ch, alpha=False)
    rgba_f = np.ones((ch, cw, 4), dtype=np.float32)
    rgba_f[:, :, :3] = cropped[::-1, :, :].astype(np.float32) / 255.0
    tex_img.pixels.foreach_set(rgba_f.ravel())
    tex_path = os.path.join(out_dir, "albedo.png")
    tex_img.filepath_raw = tex_path
    tex_img.file_format = "PNG"
    tex_img.save()
    tex_img.pack()

    mat_body = bpy.data.materials.new("ConceptAlbedoMat")
    mat_body.use_nodes = True
    nt = mat_body.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = tex_img
    tex_node.extension = "EXTEND"
    nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.74
    bsdf.inputs["Metallic"].default_value = 0.0

    def _srgb_to_lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    cl = [_srgb_to_lin(float(c)) for c in crown_rgb]
    mat_back = bpy.data.materials.new("CrownBackMat")
    mat_back.use_nodes = True
    bsdf_b = mat_back.node_tree.nodes.get("Principled BSDF")
    bsdf_b.inputs["Base Color"].default_value = (cl[0], cl[1], cl[2], 1.0)
    bsdf_b.inputs["Roughness"].default_value = 0.78
    bsdf_b.inputs["Metallic"].default_value = 0.0

    mesh = obj.data
    mesh.materials.clear()
    mesh.materials.append(mat_body)
    mesh.materials.append(mat_back)

    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    uv_layer = mesh.uv_layers.active.data

    span_x = max(1e-4, hi.x - lo.x)
    span_z = max(1e-4, hi.z - lo.z)
    verts = mesh.vertices

    for poly in mesh.polygons:
        poly.material_index = 1 if (poly.center.z >= neck_z and poly.normal.y > 0.02) else 0
        for li in poly.loop_indices:
            co = verts[mesh.loops[li].vertex_index].co
            u = max(0.002, min(0.998, (co.x - lo.x) / span_x))
            v = max(0.002, min(0.998, (co.z - lo.z) / span_z))
            uv_layer[li].uv = (u, v)

    mesh.update()
    return tex_path


def rig_to_joints(body: bpy.types.Object, joints: dict) -> bpy.types.Object:
    """Build universal skeleton from `joints` and bind via bone-heat with distance-weight fallback."""
    arm_obj = rig_job.build_armature(joints)
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    body.select_set(True)
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj

    heat_ok = False
    try:
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
        weighted = sum(1 for v in body.data.vertices if len(v.groups) > 0)
        if weighted > len(body.data.vertices) * 0.92:
            heat_ok = True
    except Exception:
        heat_ok = False

    if not heat_ok:
        body.parent = None
        for mod in list(body.modifiers):
            if mod.type == "ARMATURE":
                body.modifiers.remove(mod)
        body.vertex_groups.clear()
        rig_job.skin_body_to_armature(body, arm_obj, joints, vert_regions=None)

    return arm_obj


def render_studio_views(body: bpy.types.Object, out_dir: str, size: int = 512) -> None:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.film_transparent = False

    world = bpy.data.worlds.new("StudioWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.16, 0.19, 0.24, 1.0)
        bg.inputs["Strength"].default_value = 0.75
    scene.world = world

    for lname, energy, loc, rot, color in (
        ("KeyLight", 2.4, (2.2, -3.0, 3.2), (math.radians(52), 0.0, math.radians(34)), (1.0, 0.96, 0.90)),
        ("FillLight", 1.3, (-2.6, -2.2, 2.0), (math.radians(66), 0.0, math.radians(-48)), (0.82, 0.90, 1.0)),
        ("BackKey", 2.2, (-1.4, 3.2, 2.8), (math.radians(-52), 0.0, math.radians(24)), (1.0, 0.95, 0.88)),
        ("BackFill", 1.1, (2.2, 2.6, 2.0), (math.radians(-64), 0.0, math.radians(-38)), (0.82, 0.89, 1.0)),
    ):
        ld = bpy.data.lights.new(lname, type="SUN")
        ld.energy = energy
        ld.color = color
        lo_obj = bpy.data.objects.new(lname, ld)
        lo_obj.location = loc
        lo_obj.rotation_euler = rot
        scene.collection.objects.link(lo_obj)

    lo, hi = job_utils.bounds([body])
    extent = max(hi - lo) * 1.12
    centre = (lo + hi) * 0.5
    cam = job_utils.camera(extent)
    views = (
        ("front", (0.0, 1.0, 0.0)),
        ("three_quarter", (-0.60, 0.78, -0.14)),
        ("side", (1.0, 0.0, 0.0)),
        ("back", (0.0, -1.0, 0.0)),
    )
    os.makedirs(os.path.join(out_dir, "renders"), exist_ok=True)
    for name, d in views:
        job_utils.aim(cam, centre, Vector(d), extent)
        scene.render.filepath = os.path.join(out_dir, "renders", f"{name}.png")
        bpy.ops.render.render(write_still=True)


def main() -> None:
    job_path = sys.argv[sys.argv.index("--") + 1]
    with open(job_path, encoding="utf-8") as f:
        cfg = json.load(f)
    out_dir = cfg["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    result = {"ok": False, "files": []}
    try:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        props = cfg["proportions"]
        joints = cfg["joints"]
        body = import_raw_mesh(cfg["raw_glb"])
        body.name = cfg["name"]
        lo, hi = orient_and_normalize(body, float(props["height"]), float(cfg.get("rot_z_deg", 0.0)))
        tris = decimate_game_ready(body, int(cfg.get("target_tris", 8500)))

        rgba_png = cfg.get("rgba_png")
        if rgba_png and os.path.isfile(rgba_png):
            neck_z = float(props["shoulder_height"]) + 0.03
            apply_orthographic_uv_texture(
                body, rgba_png, out_dir, lo, hi, neck_z, int(cfg.get("erode_edge", 4))
            )
            result["files"].append("albedo.png")

        arm = rig_to_joints(body, joints)
        out_glb = os.path.join(out_dir, "rig.glb")
        job_utils.export(out_glb, [arm, body], with_tangents=True, skinned=True)
        result["files"].append("rig.glb")

        if cfg.get("render", True):
            render_studio_views(body, out_dir, int(cfg.get("size", 512)))
            result["files"].extend([
                "renders/front.png",
                "renders/three_quarter.png",
                "renders/side.png",
                "renders/back.png",
            ])

        result["ok"] = True
        result["tris"] = tris
        result["bounds"] = {"lo": [round(c, 3) for c in lo], "hi": [round(c, 3) for c in hi]}
    except Exception:
        result["error"] = traceback.format_exc()
    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
