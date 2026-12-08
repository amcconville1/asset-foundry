"""Runs inside Blender to build a procedural sculpted humanoid rig + region-weighted body mesh."""

from __future__ import annotations

import json
import math
import os
import sys
import traceback

import bmesh
import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bake as pbr_bake
import job as job_utils


DEFAULT_COLORS = {
    "skin": [0.76, 0.58, 0.46],
    "tunic": [0.46, 0.36, 0.26],
    "trousers": [0.28, 0.22, 0.17],
    "leather": [0.30, 0.20, 0.12],
    "accent": [0.58, 0.44, 0.24],
    "hair": [0.22, 0.16, 0.11],
    "secondary": [0.36, 0.29, 0.22],
}

# Region IDs stored in a BMesh int layer so skinning isolates anatomy cleanly.
REG_TORSO = 0
REG_HEAD = 1
REG_ARM_L = 2
REG_ARM_R = 3
REG_LEG_L = 4
REG_LEG_R = 5
REG_HEM = 6

REGION_BONES: dict[int, set[str]] = {
    REG_TORSO: {"pelvis", "spine_01", "spine_02", "spine_03", "clavicle_l", "clavicle_r", "neck"},
    REG_HEAD: {"neck", "head", "spine_03"},
    REG_ARM_L: {"clavicle_l", "upper_arm_l", "lower_arm_l", "hand_l"},
    REG_ARM_R: {"clavicle_r", "upper_arm_r", "lower_arm_r", "hand_r"},
    REG_LEG_L: {"pelvis", "thigh_l", "shin_l", "foot_l", "toe_l"},
    REG_LEG_R: {"pelvis", "thigh_r", "shin_r", "foot_r", "toe_r"},
    REG_HEM: {"pelvis", "spine_01", "thigh_l", "thigh_r"},
}


def main():
    job_path = sys.argv[sys.argv.index("--") + 1]
    cfg = json.load(open(job_path, encoding="utf-8"))
    out_dir = cfg["out_dir"]
    os.makedirs(os.path.join(out_dir, "renders"), exist_ok=True)
    result = {"ok": False, "files": []}
    try:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        arm_obj = build_armature(cfg["joints"])
        body_obj, vert_regions = build_sculpted_body(
            cfg["name"],
            cfg["proportions"],
            cfg["joints"],
            cfg.get("materials", {}),
            cfg.get("features") or {},
        )
        skin_body_to_armature(
            body_obj,
            arm_obj,
            cfg["joints"],
            vert_regions,
            hip_z=cfg["joints"]["pelvis"]["head"][2],
        )
        result["skin_qa"] = measure_skin_qa(body_obj)

        out_glb = os.path.join(out_dir, "rig.glb")
        job_utils.export(out_glb, [arm_obj, body_obj], with_tangents=True, skinned=True)
        result["files"].append("rig.glb")
        result["tris"] = sum(len(p.vertices) - 2 for p in body_obj.data.polygons)

        if cfg.get("render", True):
            render_rig_views(body_obj, out_dir, int(cfg.get("size", 512)))
            result["files"].extend([
                "renders/front.png",
                "renders/three_quarter.png",
                "renders/side.png",
                "renders/back.png",
            ])
        if cfg.get("rom", False):
            rom_files = render_rom_views(arm_obj, body_obj, out_dir, min(512, int(cfg.get("size", 512))))
            result["files"].extend(rom_files)
        result["ok"] = True
    except Exception:
        result["error"] = traceback.format_exc()
    json.dump(result, open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8"), indent=1)


def build_armature(joints: dict) -> bpy.types.Object:
    arm_data = bpy.data.armatures.new("Rig")
    arm_obj = bpy.data.objects.new("Rig", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")

    ebones = {}
    for name, spec in joints.items():
        eb = arm_data.edit_bones.new(name)
        eb.head = Vector(spec["head"])
        eb.tail = Vector(spec["tail"])
        eb.use_deform = bool(spec.get("deform", True))
        ebones[name] = eb

    for name, spec in joints.items():
        parent = spec.get("parent")
        if parent and parent in ebones:
            ebones[name].parent = ebones[parent]
            ebones[name].use_connect = bool(spec.get("connected", False))

    for name, eb in ebones.items():
        if name.startswith("socket_"):
            eb.align_roll(Vector((0.0, 0.0, 1.0)))
        elif name in ("root", "foot_l", "foot_r", "toe_l", "toe_r"):
            eb.align_roll(Vector((0.0, 0.0, 1.0)))
        elif "hand" in name:
            eb.align_roll(Vector((0.0, -1.0, 0.0)))
        elif "arm" in name or "clavicle" in name:
            eb.align_roll(Vector((0.0, 0.0, 1.0)))
        else:
            eb.align_roll(Vector((0.0, -1.0, 0.0)))

    bpy.ops.object.mode_set(mode="OBJECT")
    arm_obj.show_in_front = True
    return arm_obj


def _make_material(name: str, rgb: list[float], roughness: float = 0.65, metallic: float = 0.0) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = (rgb[0], rgb[1], rgb[2], 1.0)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
    return mat


def _sculpted_xy(ang: float, rx: float, ry: float, shape: dict | None = None) -> tuple[float, float]:
    """Evaluate a sculpted anatomical cross-section point around angle `ang`.

    Convention: `cos(ang)` is +/-X (left/right), `sin(ang)` is +Y (back) / -Y (front).
    """
    ca, sa = math.cos(ang), math.sin(ang)
    if not shape:
        return rx * ca, ry * sa

    sq = float(shape.get("square", 0.0))
    if sq > 1e-4:
        # Superellipse exponent < 2 gives subtle natural planar chest/back/sides instead of a balloon tube
        p = max(1.15, 2.0 - sq * 0.68)
        ux = math.copysign(abs(ca) ** (2.0 / p), ca)
        uy = math.copysign(abs(sa) ** (2.0 / p), sa)
    else:
        ux, uy = ca, sa

    x = rx * ux
    y = ry * uy

    # Front pectoral shelf + subtle sternum depression (sa < 0 is front)
    pec = float(shape.get("pec", 0.0))
    if pec > 1e-4 and sa < 0.0:
        front_w = (-sa) ** 1.3
        bilateral = math.sin(abs(ca) * math.pi) ** 1.2  # peaks mid-left/right, dips at sternum
        sternum_dip = math.exp(-((ca * 4.5) ** 2))
        y -= ry * pec * (0.28 * bilateral - 0.10 * sternum_dip) * front_w

    # Back scapulae fullness + spinal valley (sa > 0 is back)
    back = float(shape.get("back", 0.0))
    if back > 1e-4 and sa > 0.0:
        back_w = sa ** 1.4
        spine_dip = math.exp(-((ca * 5.0) ** 2))
        scap = math.sin(abs(ca) * math.pi)
        y += ry * back * (0.16 * scap - 0.14 * spine_dip) * back_w

    # Posterior glute/hip fullness (sa > 0 is back)
    glute = float(shape.get("glute", 0.0))
    if glute > 1e-4 and sa > 0.0:
        y += ry * glute * (sa ** 1.5) * (0.35 + 0.65 * math.sin(abs(ca) * math.pi))

    # Front nose / brow / jaw shaping for sculpted head
    front_pinch = float(shape.get("front_pinch", 0.0))
    if front_pinch > 1e-4 and sa < 0.0:
        x *= 1.0 - front_pinch * ((-sa) ** 1.4)

    nose = float(shape.get("nose", 0.0))
    if nose > 1e-4 and sa < -0.55:
        y -= nose * math.exp(-((ca * 6.5) ** 2)) * ((-sa - 0.55) / 0.45)

    brow = float(shape.get("brow", 0.0))
    if brow > 1e-4 and sa < -0.35:
        y -= brow * math.exp(-((ca * 2.2) ** 2)) * ((-sa - 0.35) / 0.65)

    return x, y


def _add_sculpted_loft(
    bm: bmesh.types.BMesh,
    reg_layer,
    region: int,
    rings: list[tuple[Vector, float, float, dict | None]],
    mat_idx: int,
    segs: int = 16,
    cap_start: bool = True,
    cap_end: bool = True,
    smooth: bool = True,
    open_front_slot: bool = False,
) -> list[bmesh.types.BMVert]:
    """Loft a series of sculpted cross-section rings along Z."""
    ring_verts = []
    for center, rx, ry, shape in rings:
        rv = []
        for i in range(segs):
            ang = 2.0 * math.pi * i / segs
            dx, dy = _sculpted_xy(ang, rx, ry, shape)
            v = bm.verts.new(Vector((center.x + dx, center.y + dy, center.z)))
            v[reg_layer] = region
            rv.append(v)
        ring_verts.append(rv)

    for r0, r1 in zip(ring_verts, ring_verts[1:]):
        for i in range(segs):
            j = (i + 1) % segs
            if open_front_slot:
                ang_mid = 2.0 * math.pi * ((i + 0.5) / segs)
                # Leave a clean front coat split centered on -Y (ang = 3*pi/2)
                if math.sin(ang_mid) < -0.88:
                    continue
            f = bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
            f.material_index = mat_idx
            f.smooth = smooth

    if cap_start and ring_verts and not open_front_slot:
        f = bm.faces.new(list(reversed(ring_verts[0])))
        f.material_index = mat_idx
        f.smooth = smooth
    if cap_end and ring_verts and not open_front_slot:
        f = bm.faces.new(ring_verts[-1])
        f.material_index = mat_idx
        f.smooth = smooth

    return [v for r in ring_verts for v in r]


def _add_continuous_limb(
    bm: bmesh.types.BMesh,
    reg_layer,
    region: int,
    stations: list[tuple[Vector, float, float, int, float]],
    segs: int = 12,
    smooth: bool = True,
) -> None:
    """Build one continuous anatomical limb tube across joints with optional squareness per station."""
    if len(stations) < 2:
        return
    ring_verts = []
    prev_x = None
    for idx_s, (pt, rx, ry, _mat, _sq) in enumerate(stations):
        if idx_s == 0:
            tan = (stations[1][0] - pt).normalized()
        elif idx_s == len(stations) - 1:
            tan = (pt - stations[-2][0]).normalized()
        else:
            tan = (stations[idx_s + 1][0] - stations[idx_s - 1][0]).normalized()
        if prev_x is None:
            ref = Vector((0.0, -1.0, 0.0)) if abs(tan.y) < 0.92 else Vector((1.0, 0.0, 0.0))
            x_ax = ref.cross(tan).normalized()
        else:
            x_ax = prev_x - tan * prev_x.dot(tan)
            x_ax = x_ax.normalized() if x_ax.length > 1e-5 else Vector((1.0, 0.0, 0.0))
        y_ax = tan.cross(x_ax).normalized()
        prev_x = x_ax
        rv = []
        sq = float(_sq)
        for i in range(segs):
            ang = 2.0 * math.pi * i / segs
            dx, dy = _sculpted_xy(ang, rx, ry, {"square": sq} if sq > 1e-4 else None)
            v = bm.verts.new(pt + x_ax * dx + y_ax * dy)
            v[reg_layer] = region
            rv.append(v)
        ring_verts.append(rv)

    for idx_s, (r0, r1) in enumerate(zip(ring_verts, ring_verts[1:])):
        mat_idx = stations[idx_s + 1][3]
        for i in range(segs):
            j = (i + 1) % segs
            f = bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
            f.material_index = mat_idx
            f.smooth = smooth
    f0 = bm.faces.new(list(reversed(ring_verts[0])))
    f0.material_index = stations[0][3]
    f0.smooth = smooth
    f1 = bm.faces.new(ring_verts[-1])
    f1.material_index = stations[-1][3]
    f1.smooth = smooth


def _add_segment_loft(
    bm: bmesh.types.BMesh,
    reg_layer,
    region: int,
    p0: Vector,
    p1: Vector,
    radii: list[tuple[float, float, float, float]],
    mat_idx: int,
    segs: int = 10,
    smooth: bool = True,
) -> None:
    """Loft a sculpted segment from p0 to p1 with (t, rx, ry, squareness) stations."""
    d = p1 - p0
    if d.length < 1e-5:
        return
    z_ax = d.normalized()
    ref = Vector((0.0, -1.0, 0.0)) if abs(z_ax.y) < 0.92 else Vector((1.0, 0.0, 0.0))
    x_ax = ref.cross(z_ax).normalized()
    y_ax = z_ax.cross(x_ax).normalized()

    ring_verts = []
    for t, rx, ry, sq in radii:
        c = p0.lerp(p1, t)
        rv = []
        for i in range(segs):
            ang = 2.0 * math.pi * i / segs
            dx, dy = _sculpted_xy(ang, rx, ry, {"square": sq} if sq > 1e-4 else None)
            v = bm.verts.new(c + x_ax * dx + y_ax * dy)
            v[reg_layer] = region
            rv.append(v)
        ring_verts.append(rv)

    for r0, r1 in zip(ring_verts, ring_verts[1:]):
        for i in range(segs):
            j = (i + 1) % segs
            f = bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
            f.material_index = mat_idx
            f.smooth = smooth
    if ring_verts:
        f0 = bm.faces.new(list(reversed(ring_verts[0])))
        f0.material_index = mat_idx
        f0.smooth = smooth
        f1 = bm.faces.new(ring_verts[-1])
        f1.material_index = mat_idx
        f1.smooth = smooth


def _add_ellipsoid(
    bm: bmesh.types.BMesh,
    reg_layer,
    region: int,
    center: Vector,
    rx: float,
    ry: float,
    rz: float,
    mat_idx: int,
    segs: int = 10,
    rings: int = 6,
    smooth: bool = True,
) -> None:
    ring_verts = []
    for r in range(1, rings):
        phi = math.pi * r / rings
        sp, cp = math.sin(phi), math.cos(phi)
        rv = []
        for i in range(segs):
            ang = 2.0 * math.pi * i / segs
            v = bm.verts.new(Vector((
                center.x + rx * sp * math.cos(ang),
                center.y + ry * sp * math.sin(ang),
                center.z + rz * cp,
            )))
            v[reg_layer] = region
            rv.append(v)
        ring_verts.append(rv)
    top_v = bm.verts.new(center + Vector((0.0, 0.0, rz)))
    bot_v = bm.verts.new(center + Vector((0.0, 0.0, -rz)))
    top_v[reg_layer] = region
    bot_v[reg_layer] = region
    for i in range(segs):
        j = (i + 1) % segs
        f = bm.faces.new((top_v, ring_verts[0][i], ring_verts[0][j]))
        f.material_index = mat_idx
        f.smooth = smooth
    for r0, r1 in zip(ring_verts, ring_verts[1:]):
        for i in range(segs):
            j = (i + 1) % segs
            f = bm.faces.new((r0[i], r1[i], r1[j], r0[j]))
            f.material_index = mat_idx
            f.smooth = smooth
    for i in range(segs):
        j = (i + 1) % segs
        f = bm.faces.new((ring_verts[-1][i], bot_v, ring_verts[-1][j]))
        f.material_index = mat_idx
        f.smooth = smooth


def _add_head_and_hair(
    bm: bmesh.types.BMesh,
    reg_layer,
    neck_h: Vector,
    neck_t: Vector,
    head_t: Vector,
    thick: float,
    feats: dict,
    idx: dict,
    smooth: bool,
) -> None:
    """Build a sculpted anatomical head (jaw, chin, nose bridge, brow, cranium, ears) + hair/hood."""
    head_scale = float(feats.get("head_scale", 1.0))
    jaw_w = float(feats.get("jaw_width", 1.0))
    head_style = str(feats.get("head_style", "short_hair"))
    if head_style == "broad_jaw":
        jaw_w *= 1.14

    # Natural slight forward neck slant
    neck_rings = [
        (Vector((0.0, 0.008, neck_h.z - 0.015)), 0.064 * thick, 0.062 * thick, {"square": 0.15}),
        (Vector((0.0, -0.002, (neck_h.z + neck_t.z) * 0.5)), 0.054 * thick, 0.056 * thick, {"square": 0.10}),
        (Vector((0.0, -0.012, neck_t.z + 0.018)), 0.052 * thick, 0.056 * thick, {"square": 0.12}),
    ]
    _add_sculpted_loft(bm, reg_layer, REG_HEAD, neck_rings, idx["skin"], segs=12, smooth=smooth)

    # Sculpted skull & face profile
    hh = (head_t.z - neck_t.z) * head_scale
    base_z = neck_t.z - 0.005
    s = head_scale
    head_rings = [
        # Chin & underside of jaw
        (Vector((0.0, -0.026 * s, base_z + hh * 0.02)), 0.038 * s * jaw_w, 0.048 * s, {"front_pinch": 0.36, "square": 0.25}),
        # Lower jaw / mouth plane
        (Vector((0.0, -0.022 * s, base_z + hh * 0.16)), 0.064 * s * jaw_w, 0.078 * s, {"front_pinch": 0.24, "square": 0.32}),
        # Cheekbones & nose tip
        (Vector((0.0, -0.016 * s, base_z + hh * 0.36)), 0.079 * s, 0.092 * s, {"front_pinch": 0.12, "square": 0.28, "nose": 0.020 * s}),
        # Eye sockets & nose bridge
        (Vector((0.0, -0.012 * s, base_z + hh * 0.52)), 0.082 * s, 0.096 * s, {"front_pinch": 0.08, "square": 0.25, "nose": 0.012 * s}),
        # Brow ridge & temples
        (Vector((0.0, -0.010 * s, base_z + hh * 0.64)), 0.084 * s, 0.100 * s, {"square": 0.30, "brow": 0.012 * s}),
        # Forehead / parietal crown
        (Vector((0.0, 0.004 * s, base_z + hh * 0.80)), 0.082 * s, 0.098 * s, {"square": 0.22}),
        # Upper cranium
        (Vector((0.0, 0.008 * s, base_z + hh * 0.93)), 0.062 * s, 0.074 * s, {"square": 0.15}),
        # Crown top
        (Vector((0.0, 0.006 * s, base_z + hh * 1.00)), 0.026 * s, 0.030 * s, None),
    ]
    _add_sculpted_loft(bm, reg_layer, REG_HEAD, head_rings, idx["skin"], segs=16, smooth=smooth)

    # Subtle ears so head silhouette reads naturally from front & back
    if head_style != "hooded":
        for sign in (1.0, -1.0):
            ear_c = Vector((sign * 0.082 * s, 0.004 * s, base_z + hh * 0.48))
            _add_ellipsoid(bm, reg_layer, REG_HEAD, ear_c, 0.013 * s, 0.022 * s, 0.032 * s, idx["skin"], segs=8, rings=4, smooth=smooth)

    # Stylized hair / hood / beard / brow-band silhouette
    if head_style == "short_hair":
        hair_rings = [
            (Vector((0.0, 0.024 * s, base_z + hh * 0.36)), 0.074 * s, 0.072 * s, {"square": 0.25}),
            (Vector((0.0, 0.014 * s, base_z + hh * 0.64)), 0.090 * s, 0.098 * s, {"square": 0.28}),
            (Vector((0.0, 0.004 * s, base_z + hh * 0.84)), 0.090 * s, 0.106 * s, {"square": 0.24}),
            (Vector((0.0, 0.004 * s, base_z + hh * 0.98)), 0.068 * s, 0.082 * s, {"square": 0.18}),
            (Vector((0.0, 0.002 * s, base_z + hh * 1.05)), 0.032 * s, 0.038 * s, None),
        ]
        _add_sculpted_loft(bm, reg_layer, REG_HEAD, hair_rings, idx["hair"], segs=14, smooth=smooth)
    elif head_style == "swept_hair":
        hair_rings = [
            # Nape & trailing back hair volume
            (Vector((0.0, 0.044 * s, base_z + hh * 0.18)), 0.064 * s, 0.056 * s, {"square": 0.32}),
            (Vector((0.0, 0.032 * s, base_z + hh * 0.44)), 0.086 * s, 0.082 * s, {"square": 0.30}),
            (Vector((0.0, 0.016 * s, base_z + hh * 0.68)), 0.094 * s, 0.102 * s, {"square": 0.28}),
            (Vector((0.0, 0.004 * s, base_z + hh * 0.88)), 0.094 * s, 0.112 * s, {"square": 0.25}),
            (Vector((0.0, 0.012 * s, base_z + hh * 1.06)), 0.058 * s, 0.074 * s, {"square": 0.20}),
        ]
        _add_sculpted_loft(bm, reg_layer, REG_HEAD, hair_rings, idx["hair"], segs=14, smooth=smooth)
    elif head_style == "broad_jaw":
        # Rugged short hair + sculpted jaw/chin beard
        hair_rings = [
            (Vector((0.0, 0.022 * s, base_z + hh * 0.48)), 0.082 * s, 0.080 * s, {"square": 0.30}),
            (Vector((0.0, 0.008 * s, base_z + hh * 0.76)), 0.090 * s, 0.104 * s, {"square": 0.28}),
            (Vector((0.0, 0.006 * s, base_z + hh * 0.98)), 0.068 * s, 0.080 * s, {"square": 0.22}),
            (Vector((0.0, 0.004 * s, base_z + hh * 1.04)), 0.034 * s, 0.038 * s, None),
        ]
        _add_sculpted_loft(bm, reg_layer, REG_HEAD, hair_rings, idx["hair"], segs=14, smooth=smooth)
        beard_rings = [
            (Vector((0.0, -0.034 * s, base_z - hh * 0.05)), 0.040 * s * jaw_w, 0.044 * s, {"front_pinch": 0.30, "square": 0.35}),
            (Vector((0.0, -0.028 * s, base_z + hh * 0.10)), 0.068 * s * jaw_w, 0.076 * s, {"front_pinch": 0.20, "square": 0.32}),
            (Vector((0.0, -0.020 * s, base_z + hh * 0.28)), 0.076 * s * jaw_w, 0.078 * s, {"front_pinch": 0.15, "square": 0.28}),
        ]
        _add_sculpted_loft(bm, reg_layer, REG_HEAD, beard_rings, idx["hair"], segs=12, smooth=smooth)
    elif head_style == "bandana_brow":
        hair_rings = [
            (Vector((0.0, 0.020 * s, base_z + hh * 0.56)), 0.086 * s, 0.090 * s, {"square": 0.24}),
            (Vector((0.0, 0.006 * s, base_z + hh * 0.84)), 0.090 * s, 0.105 * s, {"square": 0.22}),
            (Vector((0.0, 0.004 * s, base_z + hh * 1.03)), 0.044 * s, 0.052 * s, None),
        ]
        _add_sculpted_loft(bm, reg_layer, REG_HEAD, hair_rings, idx["hair"], segs=14, smooth=smooth)
        band_rings = [
            (Vector((0.0, -0.008 * s, base_z + hh * 0.60)), 0.090 * s, 0.106 * s, {"square": 0.26}),
            (Vector((0.0, -0.006 * s, base_z + hh * 0.74)), 0.091 * s, 0.107 * s, {"square": 0.26}),
        ]
        _add_sculpted_loft(bm, reg_layer, REG_HEAD, band_rings, idx["accent"], segs=16, smooth=smooth)
        # Short trailing bandana ties at back of head
        for sign, dx in ((1.0, 0.024), (-1.0, -0.024)):
            _add_segment_loft(
                bm, reg_layer, REG_HEAD,
                Vector((dx, 0.098 * s, base_z + hh * 0.64)),
                Vector((dx * 2.1, 0.135 * s, base_z + hh * 0.26)),
                [(0.0, 0.015, 0.008, 0.3), (0.6, 0.018, 0.007, 0.3), (1.0, 0.010, 0.005, 0.3)],
                idx["accent"], segs=6, smooth=smooth,
            )
    elif head_style == "hooded":
        hood_rings = [
            (Vector((0.0, 0.010 * s, neck_h.z - 0.01)), 0.120 * s, 0.115 * s, {"square": 0.22}),
            (Vector((0.0, 0.018 * s, base_z + hh * 0.25)), 0.104 * s, 0.118 * s, {"square": 0.25}),
            (Vector((0.0, 0.014 * s, base_z + hh * 0.62)), 0.108 * s, 0.128 * s, {"square": 0.28}),
            (Vector((0.0, 0.018 * s, base_z + hh * 0.94)), 0.096 * s, 0.124 * s, {"square": 0.28}),
            (Vector((0.0, 0.052 * s, base_z + hh * 1.12)), 0.036 * s, 0.056 * s, {"square": 0.35}),
        ]
        _add_sculpted_loft(
            bm, reg_layer, REG_HEAD, hood_rings, idx["secondary"], segs=16, smooth=smooth, open_front_slot=True
        )
        # Crown cap closing top of hood
        _add_ellipsoid(
            bm, reg_layer, REG_HEAD,
            Vector((0.0, 0.024 * s, base_z + hh * 1.02)),
            0.072 * s, 0.096 * s, 0.036 * s,
            idx["secondary"], segs=12, rings=4, smooth=smooth,
        )


def build_sculpted_body(
    name: str,
    props: dict,
    joints: dict,
    mat_overrides: dict,
    features: dict,
) -> tuple[bpy.types.Object, list[int]]:
    """Build a sculpted anatomical humanoid mesh with modular garment & silhouette features."""
    overrides = dict(mat_overrides or {})
    if "shirt" in overrides and "tunic" not in overrides:
        overrides["tunic"] = overrides["shirt"]
    colors = {**DEFAULT_COLORS, **overrides}
    if "secondary" not in overrides:
        # Derive a harmonious darker cloth tone from tunic if not overridden
        colors["secondary"] = [max(0.05, c * 0.72) for c in colors["tunic"]]

    mat_order = ["tunic", "trousers", "leather", "skin", "accent", "hair", "secondary"]
    mats = [
        _make_material("tunic", colors["tunic"], roughness=0.76),
        _make_material("trousers", colors["trousers"], roughness=0.80),
        _make_material("leather", colors["leather"], roughness=0.50),
        _make_material("skin", colors["skin"], roughness=0.56),
        _make_material("accent", colors["accent"], roughness=0.36, metallic=0.45),
        _make_material("hair", colors["hair"], roughness=0.72),
        _make_material("secondary", colors["secondary"], roughness=0.78),
    ]
    idx = {m: i for i, m in enumerate(mat_order)}

    shading = str(features.get("shading", "smooth"))
    smooth_body = shading != "faceted"
    smooth_cloth = shading == "smooth"
    garment = str(features.get("torso_garment", "shirt"))
    hem_style = str(features.get("hem_style", "short"))
    collar_style = str(features.get("collar_style", "crew"))
    sleeve_style = str(features.get("sleeve_style", "full"))
    boot_style = str(features.get("boot_style", "ankle_boot"))
    belt_style = str(features.get("belt_style", "wide_leather"))
    chest_s = float(features.get("chest_scale", 1.0))
    waist_s = float(features.get("waist_scale", 1.0))
    hip_s = float(features.get("hip_scale", 1.0))
    hide_regions = set(features.get("hide_regions") or [])

    bm = bmesh.new()
    reg_layer = bm.verts.layers.int.new("region")

    thick = float(props.get("limb_thickness", 1.0))
    tw = props["torso_width"] * 0.5
    td = props["torso_depth"] * 0.5
    hip_z = props["hip_height"]
    sh_z = props["shoulder_height"]
    neck_h = Vector(joints["neck"]["head"])
    neck_t = Vector(joints["neck"]["tail"])
    head_t = Vector(joints["head"]["tail"])
    sh_x = abs(joints["upper_arm_l"]["head"][0])

    # 1. Sculpted anatomical torso with natural S-curve spine, pec shelf, waist taper, and glute contour
    torso_mat = idx["skin"] if garment == "bare_athletic" else idx["tunic"]
    garment_pad = 1.0 if garment == "bare_athletic" else (1.06 if garment in ("smock", "coat") else 1.02)
    torso_segs = 12 if shading == "faceted" else 18

    torso_rings = [
        # Lower pelvis / crotch saddle (bridges cleanly into upper thighs)
        (Vector((0.0, 0.012, hip_z - 0.13)), max(tw * 0.94 * hip_s, abs(joints["thigh_l"]["head"][0]) + 0.062 * thick), td * 0.80 * hip_s, {"square": 0.28, "glute": 0.42}),
        # Hip crest / greater trochanter & glute fullness (wider than thigh top so ZERO hip step!)
        (Vector((0.0, 0.012, hip_z - 0.01)), max(tw * 1.04 * hip_s * garment_pad, abs(joints["thigh_l"]["head"][0]) + 0.088 * thick), td * 0.92 * hip_s * garment_pad, {"square": 0.34, "glute": 0.55}),
        # Natural waist (subtle lumbar inward curve)
        (Vector((0.0, -0.006, hip_z + 0.13)), tw * 0.84 * waist_s * garment_pad, td * 0.80 * waist_s * garment_pad, {"square": 0.34, "back": 0.28}),
        # Lower ribcage flaring into lats
        (Vector((0.0, -0.016, hip_z + 0.27)), tw * 1.04 * chest_s * garment_pad, td * 0.98 * chest_s * garment_pad, {"square": 0.38, "pec": 0.32, "back": 0.42}),
        # Mid chest / pectoral shelf & shoulder blades
        (Vector((0.0, -0.022, sh_z - 0.10)), tw * 1.24 * chest_s * garment_pad, td * 1.12 * chest_s * garment_pad, {"square": 0.44, "pec": 0.62, "back": 0.52}),
        # Clavicle / upper shoulder line (envelops clavicle-to-deltoid transition smoothly)
        (Vector((0.0, -0.004, sh_z + 0.005)), max(tw * 1.18 * chest_s, sh_x * 0.94), td * 0.88 * chest_s, {"square": 0.40, "pec": 0.22, "back": 0.35}),
        # Trapezius slope into neck base
        (Vector((0.0, 0.008, neck_h.z + 0.008)), tw * 0.54, td * 0.52, {"square": 0.20}),
    ]
    if "torso" not in hide_regions:
        _add_sculpted_loft(bm, reg_layer, REG_TORSO, torso_rings, torso_mat, segs=torso_segs, smooth=smooth_body)

    # Optional layered outer vest / doublet / coat shell over the torso (generous clearance, zero z-fighting)
    if "torso" not in hide_regions and garment in ("vest", "doublet", "coat"):
        ov = 1.14 if garment == "coat" else 1.11
        ov_mat = idx["secondary"] if garment == "vest" else idx["tunic"]
        open_front = garment in ("vest", "coat")
        overlay_rings = [
            (Vector((0.0, 0.012, hip_z + 0.00)), max(tw * 1.04 * hip_s, abs(joints["thigh_l"]["head"][0]) + 0.088 * thick) * ov, td * 0.92 * hip_s * ov, {"square": 0.34}),
            (Vector((0.0, -0.006, hip_z + 0.13)), tw * 0.86 * waist_s * ov, td * 0.82 * waist_s * ov, {"square": 0.35}),
            (Vector((0.0, -0.016, hip_z + 0.28)), tw * 1.06 * chest_s * ov, td * 1.00 * chest_s * ov, {"square": 0.40}),
            (Vector((0.0, -0.022, sh_z - 0.09)), tw * 1.25 * chest_s * ov, td * 1.13 * chest_s * ov, {"square": 0.44}),
            (Vector((0.0, -0.004, sh_z + 0.015)), tw * 1.14 * chest_s * ov, td * 0.90 * chest_s * ov, {"square": 0.40}),
        ]
        _add_sculpted_loft(
            bm, reg_layer, REG_TORSO, overlay_rings, ov_mat,
            segs=torso_segs, cap_start=False, cap_end=False, smooth=smooth_cloth, open_front_slot=open_front,
        )

    # 2. Collar / mantle / shoulder drape modules
    if collar_style == "crew":
        _add_sculpted_loft(
            bm, reg_layer, REG_TORSO,
            [
                (Vector((0.0, 0.002, sh_z - 0.01)), tw * 0.72, td * 0.62, {"square": 0.24}),
                (Vector((0.0, 0.006, neck_h.z + 0.015)), tw * 0.44, td * 0.44, {"square": 0.18}),
            ],
            idx["secondary"], segs=14, cap_start=False, cap_end=False, smooth=smooth_cloth,
        )
    elif collar_style == "high_collar":
        _add_sculpted_loft(
            bm, reg_layer, REG_TORSO,
            [
                (Vector((0.0, 0.002, sh_z + 0.00)), tw * 0.76, td * 0.64, {"square": 0.28}),
                (Vector((0.0, 0.004, neck_h.z + 0.025)), 0.082 * thick, 0.080 * thick, {"square": 0.22}),
                (Vector((0.0, 0.004, neck_t.z + 0.005)), 0.088 * thick, 0.086 * thick, {"square": 0.22}),
            ],
            idx["secondary"], segs=14, cap_start=False, cap_end=False, smooth=smooth_cloth, open_front_slot=True,
        )
    elif collar_style == "scarf_wrap":
        _add_sculpted_loft(
            bm, reg_layer, REG_TORSO,
            [
                (Vector((0.0, -0.006, sh_z - 0.04)), tw * 1.02 * chest_s, td * 0.88 * chest_s, {"square": 0.30}),
                (Vector((0.0, -0.002, sh_z + 0.025)), tw * 0.84, td * 0.76, {"square": 0.24}),
                (Vector((0.0, 0.004, neck_h.z + 0.035)), 0.095 * thick, 0.092 * thick, {"square": 0.20}),
            ],
            idx["accent"], segs=16, cap_start=False, cap_end=False, smooth=smooth_cloth,
        )
    elif collar_style == "hood_down":
        _add_sculpted_loft(
            bm, reg_layer, REG_TORSO,
            [
                (Vector((0.0, 0.026, sh_z - 0.06)), tw * 1.12 * chest_s, td * 0.96, {"square": 0.32}),
                (Vector((0.0, 0.034, sh_z + 0.02)), tw * 0.94, td * 0.86, {"square": 0.26}),
                (Vector((0.0, 0.018, neck_h.z + 0.025)), 0.105, 0.098, {"square": 0.22}),
            ],
            idx["secondary"], segs=14, cap_start=False, cap_end=False, smooth=smooth_cloth,
        )
    elif collar_style == "shoulder_cape":
        # Short painterly traveler mantle draping across shoulders & upper back
        cape_rings = [
            (Vector((0.0, 0.035, hip_z + 0.16)), tw * 1.56 * chest_s, td * 1.18, {"square": 0.34}),
            (Vector((0.0, 0.022, sh_z - 0.14)), tw * 1.52 * chest_s, td * 1.12, {"square": 0.36}),
            (Vector((0.0, 0.008, sh_z + 0.02)), max(tw * 1.38 * chest_s, sh_x * 1.12), td * 0.96, {"square": 0.38}),
            (Vector((0.0, 0.004, neck_h.z + 0.02)), 0.096, 0.092, {"square": 0.22}),
        ]
        _add_sculpted_loft(
            bm, reg_layer, REG_TORSO, cape_rings, idx["secondary"],
            segs=16, cap_start=False, cap_end=False, smooth=smooth_cloth, open_front_slot=True,
        )
    elif collar_style == "shoulder_wrap":
        # Asymmetrical rugged leather/cloth wrap over left shoulder
        _add_ellipsoid(
            bm, reg_layer, REG_TORSO,
            Vector((sh_x * 0.82, 0.004, sh_z + 0.015)),
            0.105 * thick, 0.096 * thick, 0.072 * thick,
            idx["leather"], segs=12, rings=6, smooth=smooth_cloth,
        )

    # 3. Belt / sash / baldric (clears hip/waist contour cleanly with zero poke-through)
    belt_x = max(tw * 1.02 * hip_s * garment_pad, abs(joints["thigh_l"]["head"][0]) + 0.095 * thick)
    belt_y = max(td * 0.94 * hip_s * garment_pad, 0.118 * thick)
    if belt_style == "rope":
        _add_sculpted_loft(
            bm, reg_layer, REG_TORSO,
            [
                (Vector((0.0, 0.004, hip_z + 0.03)), belt_x * 1.01, belt_y * 1.02, {"square": 0.30}),
                (Vector((0.0, 0.002, hip_z + 0.075)), belt_x * 0.98, belt_y * 0.99, {"square": 0.30}),
            ],
            idx["accent"], segs=16, smooth=smooth_cloth,
        )
    elif belt_style in ("wide_leather", "double_strap", "baldric"):
        _add_sculpted_loft(
            bm, reg_layer, REG_TORSO,
            [
                (Vector((0.0, 0.006, hip_z + 0.015)), belt_x * 1.05, belt_y * 1.06, {"square": 0.34}),
                (Vector((0.0, 0.002, hip_z + 0.095)), belt_x * 0.99, belt_y * 1.00, {"square": 0.34}),
            ],
            idx["leather"], segs=16, smooth=smooth_cloth,
        )
        # Buckle accent at front waist
        _add_ellipsoid(
            bm, reg_layer, REG_TORSO,
            Vector((0.0, -belt_y * 1.04, hip_z + 0.055)),
            0.034, 0.016, 0.032, idx["accent"], segs=8, rings=4, smooth=False,
        )
        if belt_style == "baldric":
            # Diagonal leather chest strap from right shoulder to left hip
            p_sh = Vector((-sh_x * 0.72, -td * 0.62, sh_z + 0.02))
            p_hip = Vector((belt_x * 0.88, -belt_y * 0.75, hip_z + 0.07))
            _add_segment_loft(
                bm, reg_layer, REG_TORSO, p_sh, p_hip,
                [(0.0, 0.030, 0.018, 0.4), (0.5, 0.034, 0.020, 0.4), (1.0, 0.030, 0.018, 0.4)],
                idx["leather"], segs=8, smooth=smooth_cloth,
            )
    elif belt_style == "sash":
        _add_sculpted_loft(
            bm, reg_layer, REG_TORSO,
            [
                (Vector((0.0, 0.006, hip_z - 0.01)), belt_x * 1.07, belt_y * 1.08, {"square": 0.30}),
                (Vector((0.0, 0.002, hip_z + 0.11)), belt_x * 0.98, belt_y * 0.99, {"square": 0.30}),
            ],
            idx["accent"], segs=16, smooth=smooth_cloth,
        )

    # 4. Tunic / coat / skirt hem (always clears outer & front thigh cleanly with zero poke-through!)
    hip_clear_x = max(tw * 1.12 * hip_s, abs(joints["thigh_l"]["head"][0]) + 0.115 * thick)
    hip_clear_y = max(td * 1.04 * hip_s, 0.138 * thick)
    rings = hem_loft_rings(hem_style, hip_z, hip_clear_x, hip_clear_y)
    if rings:
        hem_rings = [(Vector(c), rx, ry, opts) for c, rx, ry, opts in rings]
        if hem_style in ("short", "belted_skirt"):
            _add_sculpted_loft(
                bm, reg_layer, REG_HEM, hem_rings,
                idx["tunic"], segs=torso_segs, cap_start=False, smooth=smooth_cloth,
            )
        elif hem_style == "split_coat":
            _add_sculpted_loft(
                bm, reg_layer, REG_HEM, hem_rings,
                idx["secondary"], segs=torso_segs, cap_start=False, cap_end=False, smooth=smooth_cloth, open_front_slot=True,
            )
        elif hem_style == "asym_sash":
            _add_sculpted_loft(
                bm, reg_layer, REG_HEM, hem_rings,
                idx["accent"], segs=torso_segs, cap_start=False, cap_end=False, smooth=smooth_cloth, open_front_slot=True,
            )

    # 5. Sculpted head + hair/hood
    if "head" not in hide_regions:
        _add_head_and_hair(bm, reg_layer, neck_h, neck_t, head_t, thick, features, idx, smooth_body)

    # 6. Continuous sculpted arms (integrated deltoid -> bicep -> elbow -> forearm -> sculpted hand + thumb!)
    limb_segs = 8 if shading == "faceted" else 12
    for side, reg in (() if "arms" in hide_regions else (("l", REG_ARM_L), ("r", REG_ARM_R))):
        sign = 1.0 if side == "l" else -1.0
        cl = Vector(joints[f"clavicle_{side}"]["head"])
        sh = Vector(joints[f"upper_arm_{side}"]["head"])
        el = Vector(joints[f"upper_arm_{side}"]["tail"])
        wr = Vector(joints[f"lower_arm_{side}"]["tail"])
        ht = Vector(joints[f"hand_{side}"]["tail"])

        up_mat = idx["skin"] if sleeve_style == "bare" else idx["tunic"]
        if sleeve_style == "bare":
            low_mat = idx["skin"]
            hand_mat = idx["skin"]
        elif sleeve_style == "short":
            low_mat = idx["skin"]
            hand_mat = idx["skin"]
        elif sleeve_style == "rolled":
            low_mat = idx["skin"]
            hand_mat = idx["skin"]
        elif sleeve_style == "fitted":
            low_mat = idx["tunic"]
            hand_mat = idx["leather"]
        elif sleeve_style == "layered_cuff":
            low_mat = idx["leather"]
            hand_mat = idx["leather"]
        else:  # full
            low_mat = idx["tunic"]
            hand_mat = idx["skin"]

        # Anchor deep inside upper chest and curve smoothly over deltoid — ZERO shoulder cap notch!
        sh_deep = cl.lerp(sh, 0.22) + Vector((0.0, -0.005, -0.028))
        sh_mid = cl.lerp(sh, 0.68) + Vector((0.0, -0.003, -0.008))
        arm_stations = [
            (sh_deep, 0.068 * thick, 0.070 * thick, up_mat, 0.24),
            (sh_mid, 0.072 * thick, 0.072 * thick, up_mat, 0.26),
            (sh + Vector((0.0, 0.0, -0.008)), 0.066 * thick, 0.066 * thick, up_mat, 0.26),   # smooth deltoid curve
            (sh.lerp(el, 0.22), 0.060 * thick, 0.060 * thick, up_mat, 0.24),                  # deltoid taper
            (sh.lerp(el, 0.54), 0.054 * thick, 0.056 * thick, up_mat, 0.22),                  # bicep/tricep belly
            (sh.lerp(el, 0.86), 0.047 * thick, 0.048 * thick, up_mat if sleeve_style != "short" else low_mat, 0.22),
            (el, 0.045 * thick, 0.046 * thick, low_mat if sleeve_style in ("short", "bare") else up_mat, 0.25),
            (el.lerp(wr, 0.16), 0.052 * thick, 0.049 * thick, idx["secondary"] if sleeve_style == "rolled" else low_mat, 0.26),
            (el.lerp(wr, 0.45), 0.046 * thick, 0.043 * thick, low_mat, 0.26),                 # forearm muscle taper
            (el.lerp(wr, 0.85), 0.034 * thick, 0.030 * thick, low_mat, 0.28),                 # narrow wrist
            (wr, 0.033 * thick, 0.027 * thick, hand_mat, 0.35),
            (wr.lerp(ht, 0.45), 0.043 * thick, 0.023 * thick, hand_mat, 0.48),                # broad palm plane
            (wr.lerp(ht, 0.82), 0.039 * thick, 0.019 * thick, hand_mat, 0.48),                # knuckles/fingers
            (ht, 0.025 * thick, 0.014 * thick, hand_mat, 0.42),
        ]
        _add_continuous_limb(bm, reg_layer, reg, arm_stations, segs=limb_segs, smooth=smooth_body)

        # Distinct thumb volume on inner/front palm edge so hands read like real human hands!
        hand_dir = (ht - wr).normalized()
        thumb_base = wr.lerp(ht, 0.28) + Vector((0.0, -0.026 * thick, 0.0))
        thumb_tip = thumb_base + hand_dir * (0.045 * thick) + Vector((-sign * 0.014 * thick, -0.022 * thick, -0.008))
        _add_segment_loft(
            bm, reg_layer, reg, thumb_base, thumb_tip,
            [(0.0, 0.015 * thick, 0.014 * thick, 0.2), (0.6, 0.013 * thick, 0.012 * thick, 0.2), (1.0, 0.009 * thick, 0.008 * thick, 0.2)],
            hand_mat, segs=6, smooth=smooth_body,
        )

    # 7. Continuous sculpted legs (quadriceps, patella, gastrocnemius calf taper) + structured footwear
    for side, reg in (() if "legs" in hide_regions else (("l", REG_LEG_L), ("r", REG_LEG_R))):
        hp = Vector(joints[f"thigh_{side}"]["head"])
        kn = Vector(joints[f"thigh_{side}"]["tail"])
        an = Vector(joints[f"shin_{side}"]["tail"])
        to = Vector(joints[f"toe_{side}"]["tail"])

        leg_mat = idx["skin"] if garment == "bare_athletic" else idx["trousers"]
        if boot_style == "bare":
            calf_mat, ankle_mat, foot_mat = idx["skin"], idx["skin"], idx["skin"]
        elif boot_style == "low_shoe":
            calf_mat, ankle_mat, foot_mat = leg_mat, leg_mat, idx["leather"]
        elif boot_style == "ankle_boot":
            calf_mat, ankle_mat, foot_mat = leg_mat, idx["leather"], idx["leather"]
        elif boot_style == "wrapped_puttee":
            calf_mat, ankle_mat, foot_mat = idx["secondary"], idx["secondary"], idx["leather"]
        else:  # tall_boot | heavy_cuffed
            calf_mat, ankle_mat, foot_mat = idx["leather"], idx["leather"], idx["leather"]

        cuff_boost = 1.14 if boot_style == "heavy_cuffed" else (1.06 if boot_style == "tall_boot" else 1.0)
        sign_leg = 1.0 if side == "l" else -1.0
        # Anchor top of thigh smoothly inside pelvis saddle (ZERO rectangular hip-top step!)
        hip_inner = hp + Vector((-sign_leg * 0.026, 0.008, 0.055))
        calf_peak = kn.lerp(an, 0.34) + Vector((0.0, 0.018 * thick, 0.0))  # anatomical posterior calf belly!
        leg_stations = [
            (hip_inner, 0.072 * thick, 0.076 * thick, leg_mat, 0.22),
            (hp + Vector((-sign_leg * 0.006, 0.004, 0.00)), 0.086 * thick, 0.090 * thick, leg_mat, 0.24),
            (hp.lerp(kn, 0.24) + Vector((0.0, -0.006, 0.0)), 0.088 * thick, 0.094 * thick, leg_mat, 0.26),  # quad fullness
            (hp.lerp(kn, 0.60), 0.076 * thick, 0.080 * thick, leg_mat, 0.28),
            (hp.lerp(kn, 0.90), 0.060 * thick, 0.065 * thick, leg_mat, 0.34),                               # patella
            (kn, 0.058 * thick, 0.063 * thick, leg_mat, 0.36),
            (kn.lerp(an, 0.18), 0.062 * thick * cuff_boost, 0.067 * thick * cuff_boost, calf_mat, 0.26),
            (calf_peak, 0.065 * thick * cuff_boost, 0.074 * thick * cuff_boost, calf_mat, 0.24),            # gastrocnemius
            (kn.lerp(an, 0.70), 0.050 * thick, 0.056 * thick, ankle_mat, 0.24),                             # achilles taper
            (kn.lerp(an, 0.92), 0.044 * thick, 0.048 * thick, ankle_mat, 0.28),
            (an, 0.046 * thick, 0.050 * thick, foot_mat, 0.32),
        ]
        _add_continuous_limb(bm, reg_layer, reg, leg_stations, segs=limb_segs, smooth=smooth_body)

        # Structured boot/foot with lower vamp & cleaner toe box grounded at z=0
        if "feet" not in hide_regions:
            heel = Vector((an.x, an.y + 0.054, 0.034))
            foot_tip = Vector((to.x, to.y - 0.022, 0.020))
            boot_w = 1.10 if boot_style == "heavy_cuffed" else 1.0
            _add_segment_loft(
                bm, reg_layer, reg, heel, foot_tip,
                [
                    (0.0, 0.044 * thick * boot_w, 0.036 * thick, 0.44),
                    (0.28, 0.048 * thick * boot_w, 0.042 * thick, 0.46),
                    (0.68, 0.052 * thick * boot_w, 0.030 * thick, 0.48),
                    (0.92, 0.045 * thick * boot_w, 0.022 * thick, 0.46),
                    (1.0, 0.030 * thick * boot_w, 0.015 * thick, 0.40),
                ],
                foot_mat, segs=10, smooth=smooth_body,
            )

    # Guarantee feet/soles never dip below z = 0.0 regardless of limb_thickness or boot_style
    for v in bm.verts:
        if v.co.z < 0.0:
            v.co.z = 0.0

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh.ops.triangulate(bm, faces=bm.faces)

    bm.verts.ensure_lookup_table()
    vert_regions = [int(v[reg_layer]) for v in bm.verts]

    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    for m in mats:
        mesh.materials.append(m)
    mesh.uv_layers.new(name="UVMap")
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    if shading == "faceted":
        for p in mesh.polygons:
            p.use_smooth = False
    return obj, vert_regions


def _point_seg_dist3(
    pt: tuple[float, float, float],
    a: tuple[float, float, float],
    b: tuple[float, float, float],
) -> float:
    """Euclidean distance from 3D point `pt` to segment `a -> b`."""
    abx = b[0] - a[0]
    aby = b[1] - a[1]
    abz = b[2] - a[2]
    denom = abx * abx + aby * aby + abz * abz
    if denom < 1e-8:
        dx, dy, dz = pt[0] - a[0], pt[1] - a[1], pt[2] - a[2]
        return math.sqrt(dx * dx + dy * dy + dz * dz)
    t = max(0.0, min(1.0, ((pt[0] - a[0]) * abx + (pt[1] - a[1]) * aby + (pt[2] - a[2]) * abz) / denom))
    dx = pt[0] - (a[0] + abx * t)
    dy = pt[1] - (a[1] + aby * t)
    dz = pt[2] - (a[2] + abz * t)
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def compute_region_weights(
    co: tuple[float, float, float],
    reg: int | None,
    deform_bones: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]],
    hip_z: float,
) -> list[tuple[str, float]]:
    """Compute top-4 normalized anatomical vertex weights with L/R thigh isolation on tunic hems."""
    allowed = REGION_BONES.get(reg) if reg is not None else None
    drop_t = (
        max(0.0, min(1.0, (hip_z - 0.02 - co[2]) / 0.18))
        if (reg == REG_HEM and co[2] < hip_z - 0.02)
        else 0.0
    )
    scores: list[tuple[str, float]] = []
    for name, a, b in deform_bones:
        if allowed is not None and name not in allowed:
            continue
        if allowed is None or reg == REG_HEM:
            if name.endswith("_l") and co[0] < -0.02:
                continue
            if name.endswith("_r") and co[0] > 0.02:
                continue
        d = _point_seg_dist3(co, a, b)
        w = 1.0 / ((d + 0.022) ** 3.6)
        if drop_t > 0.0:
            if name in ("thigh_l", "thigh_r"):
                w *= 1.0 + 3.0 * drop_t
            elif name == "spine_01":
                w *= 1.0 - 0.85 * drop_t
        scores.append((name, w))
    scores.sort(key=lambda kv: kv[1], reverse=True)
    top = scores[:4]
    total = sum(w for _, w in top)
    if total <= 1e-8:
        return []
    return [(name, w / total) for name, w in top]


def isolate_hem_weights(weights: dict[str, float], x: float, reg: int | None) -> dict[str, float]:
    """Post-smoothing L/R thigh isolation guard for closed tunic hems with safe pelvis fallback."""
    if reg != REG_HEM or abs(x) <= 0.02:
        return dict(weights)
    drop_bone = "thigh_r" if x > 0.02 else "thigh_l"
    if drop_bone not in weights:
        return dict(weights)
    kept = {k: float(v) for k, v in weights.items() if k != drop_bone and float(v) > 0.0}
    total = sum(kept.values())
    if total <= 1e-8:
        return {"pelvis": 1.0}
    return {k: v / total for k, v in kept.items()}


def hem_loft_rings(
    hem_style: str,
    hip_z: float,
    hip_clear_x: float,
    hip_clear_y: float,
) -> list[tuple[tuple[float, float, float], float, float, dict[str, float]]]:
    """Return sculpted loft ring specs `(center_xyz, rx, ry, profile_opts)` for tunic/coat/skirt hems."""
    if hem_style == "short":
        return [
            ((0.0, -0.012, hip_z - 0.20), hip_clear_x * 1.14, hip_clear_y * 1.22, {"square": 0.30, "glute": 0.22}),
            ((0.0, -0.004, hip_z - 0.08), hip_clear_x * 1.07, hip_clear_y * 1.12, {"square": 0.32, "glute": 0.26}),
            ((0.0, 0.004, hip_z + 0.03), hip_clear_x * 0.99, hip_clear_y * 0.98, {"square": 0.32}),
        ]
    if hem_style == "belted_skirt":
        return [
            ((0.0, -0.014, hip_z - 0.31), hip_clear_x * 1.24, hip_clear_y * 1.28, {"square": 0.28, "glute": 0.22}),
            ((0.0, -0.004, hip_z - 0.15), hip_clear_x * 1.12, hip_clear_y * 1.16, {"square": 0.30, "glute": 0.26}),
            ((0.0, 0.004, hip_z + 0.03), hip_clear_x * 1.00, hip_clear_y * 0.98, {"square": 0.32}),
        ]
    if hem_style == "split_coat":
        return [
            ((0.0, 0.014, hip_z - 0.38), hip_clear_x * 1.30, hip_clear_y * 1.24, {"square": 0.30}),
            ((0.0, 0.010, hip_z - 0.18), hip_clear_x * 1.15, hip_clear_y * 1.12, {"square": 0.32}),
            ((0.0, 0.004, hip_z + 0.03), hip_clear_x * 1.01, hip_clear_y * 1.00, {"square": 0.34}),
        ]
    if hem_style == "asym_sash":
        return [
            ((0.025, 0.008, hip_z - 0.25), hip_clear_x * 1.16, hip_clear_y * 1.12, {"square": 0.28}),
            ((0.010, 0.006, hip_z - 0.10), hip_clear_x * 1.08, hip_clear_y * 1.06, {"square": 0.30}),
            ((0.000, 0.004, hip_z + 0.02), hip_clear_x * 1.00, hip_clear_y * 0.99, {"square": 0.32}),
        ]
    return []


def skin_body_to_armature(
    body: bpy.types.Object,
    arm: bpy.types.Object,
    joints: dict,
    vert_regions: list[int] | None = None,
    hip_z: float | None = None,
) -> None:
    """Assign smooth region-aware anatomical vertex weights so limbs & torso deform cleanly."""
    if hip_z is None:
        hip_z = float(joints["pelvis"]["head"][2])
    deform_bones = [
        (name, tuple(float(c) for c in spec["head"]), tuple(float(c) for c in spec["tail"]))
        for name, spec in joints.items()
        if spec.get("deform", True)
    ]
    vgs = {name: body.vertex_groups.new(name=name) for name, _, _ in deform_bones}

    mesh = body.data
    for v in mesh.vertices:
        co = (v.co.x, v.co.y, v.co.z)
        reg = vert_regions[v.index] if vert_regions and v.index < len(vert_regions) else None
        top = compute_region_weights(co, reg, deform_bones, hip_z)
        for name, w in top:
            vgs[name].add([v.index], w, "REPLACE")

    pbr_bake._smooth_and_normalize_weights(body, factor=0.40, passes=2, limit=4)

    if vert_regions:
        idx_to_name = {vg.index: vg.name for vg in body.vertex_groups}
        for v in mesh.vertices:
            reg = vert_regions[v.index] if v.index < len(vert_regions) else None
            if reg != REG_HEM or abs(v.co.x) <= 0.02:
                continue
            cur = {
                idx_to_name[g.group]: g.weight
                for g in v.groups
                if g.weight > 1e-6 and g.group in idx_to_name
            }
            cleaned = isolate_hem_weights(cur, v.co.x, reg)
            if cleaned == cur:
                continue
            for gname in list(cur):
                if gname not in cleaned:
                    vgs[gname].remove([v.index])
            for gname, w in cleaned.items():
                if gname not in vgs:
                    vgs[gname] = body.vertex_groups.new(name=gname)
                vgs[gname].add([v.index], w, "REPLACE")

    body.parent = arm
    body.matrix_parent_inverse = arm.matrix_world.inverted()
    mod = body.modifiers.new("Armature", "ARMATURE")
    mod.object = arm


def render_rig_views(body: bpy.types.Object, out_dir: str, size: int = 512) -> None:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = scene.render.resolution_y = size
    world = bpy.data.worlds.new("World")
    scene.world = world
    job_utils.style(scene, world, "shaded")
    lo, hi = job_utils.bounds([body])
    extent = max(hi - lo) * 1.14
    centre = (lo + hi) * 0.5
    cam = job_utils.camera(extent)
    views = (
        ("front", (0.0, 1.0, 0.0)),
        ("three_quarter", (-0.62, 0.76, -0.16)),
        ("side", (1.0, 0.0, 0.0)),
        ("back", (0.0, -1.0, 0.0)),
    )
    for name, d in views:
        job_utils.aim(cam, centre, Vector(d), extent)
        scene.render.filepath = os.path.join(out_dir, "renders", f"{name}.png")
        bpy.ops.render.render(write_still=True)


def measure_skin_qa(body: bpy.types.Object) -> dict:
    """Measure vertex-group influence counts, normalization, and unweighted vertices."""
    verts = body.data.vertices
    max_inf = 0
    over_4 = 0
    unweighted = 0
    unnormalized = 0
    for v in verts:
        ws = [g.weight for g in v.groups if g.weight > 1e-6]
        n = len(ws)
        if n > max_inf:
            max_inf = n
        if n == 0:
            unweighted += 1
        else:
            if n > 4:
                over_4 += 1
            if abs(sum(ws) - 1.0) > 0.02:
                unnormalized += 1
    return {
        "verts": len(verts),
        "max_influences": max_inf,
        "over_4_verts": over_4,
        "unweighted_verts": unweighted,
        "unnormalized_verts": unnormalized,
    }


def render_rom_views(arm: bpy.types.Object, body: bpy.types.Object, out_dir: str, size: int = 384) -> list[str]:
    """Render 6 Range-of-Motion deformation stress poses to catch skinning pinch/clipping."""
    from mathutils import Euler, Matrix

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = scene.render.resolution_y = size
    world = bpy.data.worlds.new("RomWorld")
    scene.world = world
    job_utils.style(scene, world, "shaded")

    lo, hi = job_utils.bounds([body])
    extent = max(hi - lo) * 1.28
    centre = (lo + hi) * 0.5
    cam = job_utils.camera(extent)
    job_utils.aim(cam, centre, Vector((-0.55, 0.80, -0.18)), extent)

    rom_poses: list[tuple[str, dict[str, tuple[float, float, float]], tuple[float, float, float]]] = [
        ("rom_t_pose", {"upper_arm_l": (0, 0, -28), "upper_arm_r": (0, 0, 28)}, (0, 0, 0)),
        ("rom_overhead_reach", {"upper_arm_l": (0, 0, -110), "upper_arm_r": (0, 0, 110), "lower_arm_l": (0, 0, -20), "lower_arm_r": (0, 0, 20)}, (0, 0, 0)),
        ("rom_deep_squat", {"thigh_l": (78, 0, 0), "thigh_r": (78, 0, 0), "shin_l": (-92, 0, 0), "shin_r": (-92, 0, 0), "spine_01": (16, 0, 0)}, (0, 0, -0.32)),
        ("rom_torso_twist", {"spine_01": (0, 25, 0), "spine_02": (0, 30, 0), "spine_03": (0, 35, 0), "head": (0, -45, 0)}, (0, 0, 0)),
        ("rom_wrist_roll", {"upper_arm_r": (50, 0, 15), "lower_arm_r": (40, 85, 0), "hand_r": (0, 65, 0), "upper_arm_l": (50, 0, -15), "lower_arm_l": (40, -85, 0)}, (0, 0, 0)),
        ("rom_forward_lunge", {"thigh_l": (55, 0, 0), "shin_l": (-55, 0, 0), "thigh_r": (-35, 0, 0), "shin_r": (-40, 0, 0), "spine_01": (14, 0, 0)}, (0, -0.12, -0.18)),
    ]

    out_files: list[str] = []
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"

    for fname, rots, pel_shift in rom_poses:
        for pb in arm.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
        if any(abs(c) > 1e-5 for c in pel_shift) and "pelvis" in arm.pose.bones:
            pel = arm.pose.bones["pelvis"]
            pel.matrix = Matrix.Translation(Vector(pel_shift)) @ pel.matrix
        for bname, degs in rots.items():
            pb = arm.pose.bones.get(bname)
            if pb:
                pb.rotation_quaternion = Euler([math.radians(a) for a in degs]).to_quaternion()
        bpy.context.view_layer.update()
        rel = f"renders/{fname}.png"
        scene.render.filepath = os.path.join(out_dir, rel)
        bpy.ops.render.render(write_still=True)
        out_files.append(rel)

    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    return out_files


if __name__ == "__main__":
    main()
