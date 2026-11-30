"""Runs inside Blender to build a procedural humanoid rig + smoothly weighted base body mesh."""

from __future__ import annotations

import json
import math
import os
import sys
import traceback

import bmesh
import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bake as pbr_bake
import job as job_utils


DEFAULT_COLORS = {
    "skin": [0.76, 0.58, 0.46],
    "tunic": [0.24, 0.27, 0.32],
    "trousers": [0.18, 0.17, 0.16],
    "leather": [0.28, 0.19, 0.12],
    "accent": [0.58, 0.44, 0.24],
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
        body_obj = build_heroic_body(cfg["name"], cfg["proportions"], cfg["joints"], cfg.get("materials", {}))
        skin_body_to_armature(body_obj, arm_obj, cfg["joints"])

        out_glb = os.path.join(out_dir, "rig.glb")
        job_utils.export(out_glb, [arm_obj, body_obj], with_tangents=True, skinned=True)
        result["files"].append("rig.glb")
        result["tris"] = sum(len(p.vertices) - 2 for p in body_obj.data.polygons)

        if cfg.get("render", True):
            render_rig_views(body_obj, out_dir, int(cfg.get("size", 512)))
            result["files"].extend(["renders/front.png", "renders/side.png", "renders/three_quarter.png"])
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

    # Predictable, clean bone rolls:
    # - Spine/neck/head/pelvis: +Z axis faces forward (-Y world) so local X is right/left bend and local Y is twist.
    # - Legs: align +Z forward (-Y world) so knee bends cleanly around local X.
    # - Arms: align +Z forward (-Y world) so elbow bends cleanly around local Z/X.
    for name, eb in ebones.items():
        if name.startswith("socket_"):
            eb.align_roll(Vector((0.0, 0.0, 1.0)))
        elif name in ("root", "foot_l", "foot_r", "toe_l", "toe_r"):
            eb.align_roll(Vector((0.0, 0.0, 1.0)))
        elif "hand" in name:
            # Local +Z points forward (-Y world), matching socket_hand_* +Y blade axis & DAMPED_TRACK TRACK_Z.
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


def _add_loft(bm: bmesh.types.BMesh, rings: list[tuple[Vector, float, float]], mat_idx: int,
              segs: int = 12, cap_start: bool = True, cap_end: bool = True,
              axis: str = "Z") -> list[bmesh.types.BMVert]:
    """Create a closed lofted tube along Z or along a segment vector."""
    ring_verts = []
    for center, rx, ry in rings:
        rv = []
        for i in range(segs):
            ang = 2.0 * math.pi * i / segs
            ca, sa = math.cos(ang), math.sin(ang)
            if axis == "Z":
                pt = Vector((center.x + rx * ca, center.y + ry * sa, center.z))
            else:
                pt = Vector((center.x + rx * ca, center.y + ry * sa, center.z))
            rv.append(bm.verts.new(pt))
        ring_verts.append(rv)

    for r0, r1 in zip(ring_verts, ring_verts[1:]):
        for i in range(segs):
            j = (i + 1) % segs
            f = bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
            f.material_index = mat_idx
            f.smooth = True

    if cap_start and ring_verts:
        f = bm.faces.new(list(reversed(ring_verts[0])))
        f.material_index = mat_idx
        f.smooth = True
    if cap_end and ring_verts:
        f = bm.faces.new(ring_verts[-1])
        f.material_index = mat_idx
        f.smooth = True

    return [v for r in ring_verts for v in r]


def _add_bone_capsule(bm: bmesh.types.BMesh, p0: Vector, p1: Vector,
                      radii: list[tuple[float, float, float]], mat_idx: int,
                      segs: int = 10) -> None:
    """Loft a sculpted limb segment from p0 to p1 with elliptical cross-sections (t, rx, ry)."""
    d = p1 - p0
    length = d.length
    if length < 1e-5:
        return
    z_ax = d.normalized()
    ref = Vector((0.0, -1.0, 0.0)) if abs(z_ax.y) < 0.92 else Vector((1.0, 0.0, 0.0))
    x_ax = ref.cross(z_ax).normalized()
    y_ax = z_ax.cross(x_ax).normalized()

    ring_verts = []
    for t, rx, ry in radii:
        c = p0.lerp(p1, t)
        rv = []
        for i in range(segs):
            ang = 2.0 * math.pi * i / segs
            pt = c + x_ax * (rx * math.cos(ang)) + y_ax * (ry * math.sin(ang))
            rv.append(bm.verts.new(pt))
        ring_verts.append(rv)

    for r0, r1 in zip(ring_verts, ring_verts[1:]):
        for i in range(segs):
            j = (i + 1) % segs
            f = bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
            f.material_index = mat_idx
            f.smooth = True
    if ring_verts:
        f0 = bm.faces.new(list(reversed(ring_verts[0])))
        f0.material_index = mat_idx
        f0.smooth = True
        f1 = bm.faces.new(ring_verts[-1])
        f1.material_index = mat_idx
        f1.smooth = True


def _add_joint_sphere(bm: bmesh.types.BMesh, center: Vector, rx: float, ry: float, rz: float,
                      mat_idx: int, segs: int = 10, rings: int = 6) -> None:
    """Add a smooth ellipsoidal joint bridge (deltoid, hip, knee) so limbs never show hard seams."""
    ring_verts = []
    for r in range(1, rings):
        phi = math.pi * r / rings
        sp, cp = math.sin(phi), math.cos(phi)
        rv = []
        for i in range(segs):
            ang = 2.0 * math.pi * i / segs
            pt = Vector((
                center.x + rx * sp * math.cos(ang),
                center.y + ry * sp * math.sin(ang),
                center.z + rz * cp,
            ))
            rv.append(bm.verts.new(pt))
        ring_verts.append(rv)
    top_v = bm.verts.new(center + Vector((0.0, 0.0, rz)))
    bot_v = bm.verts.new(center + Vector((0.0, 0.0, -rz)))
    for i in range(segs):
        j = (i + 1) % segs
        f = bm.faces.new((top_v, ring_verts[0][i], ring_verts[0][j]))
        f.material_index = mat_idx
        f.smooth = True
    for r0, r1 in zip(ring_verts, ring_verts[1:]):
        for i in range(segs):
            j = (i + 1) % segs
            f = bm.faces.new((r0[i], r1[i], r1[j], r0[j]))
            f.material_index = mat_idx
            f.smooth = True
    for i in range(segs):
        j = (i + 1) % segs
        f = bm.faces.new((ring_verts[-1][i], bot_v, ring_verts[-1][j]))
        f.material_index = mat_idx
        f.smooth = True


def _add_continuous_limb(
    bm: bmesh.types.BMesh,
    stations: list[tuple[Vector, float, float, int]],
    segs: int = 12,
) -> None:
    """Build one continuous smooth-shaded limb tube across multiple joints (zero mid-limb caps/seams)."""
    if len(stations) < 2:
        return
    ring_verts = []
    prev_x = None
    for idx_s, (pt, rx, ry, _mat) in enumerate(stations):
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
        for i in range(segs):
            ang = 2.0 * math.pi * i / segs
            p = pt + x_ax * (rx * math.cos(ang)) + y_ax * (ry * math.sin(ang))
            rv.append(bm.verts.new(p))
        ring_verts.append(rv)

    for idx_s, (r0, r1) in enumerate(zip(ring_verts, ring_verts[1:])):
        mat_idx = stations[idx_s + 1][3]
        for i in range(segs):
            j = (i + 1) % segs
            f = bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
            f.material_index = mat_idx
            f.smooth = True
    f0 = bm.faces.new(list(reversed(ring_verts[0])))
    f0.material_index = stations[0][3]
    f0.smooth = True
    f1 = bm.faces.new(ring_verts[-1])
    f1.material_index = stations[-1][3]
    f1.smooth = True


def build_heroic_body(name: str, props: dict, joints: dict, mat_overrides: dict) -> bpy.types.Object:
    """Build a clean, heroic-proportion continuous humanoid mesh aligned exactly to `joints`."""
    overrides = dict(mat_overrides or {})
    if "shirt" in overrides and "tunic" not in overrides:
        overrides["tunic"] = overrides["shirt"]
    colors = {**DEFAULT_COLORS, **overrides}
    mat_order = ["tunic", "trousers", "leather", "skin", "accent"]
    mats = [
        _make_material("tunic", colors["tunic"], roughness=0.72),
        _make_material("trousers", colors["trousers"], roughness=0.78),
        _make_material("leather", colors["leather"], roughness=0.52),
        _make_material("skin", colors["skin"], roughness=0.58),
        _make_material("accent", colors["accent"], roughness=0.38, metallic=0.55),
    ]
    idx = {m: i for i, m in enumerate(mat_order)}

    bm = bmesh.new()
    thick = float(props.get("limb_thickness", 1.0))
    tw = props["torso_width"] * 0.5
    td = props["torso_depth"] * 0.5
    hip_z = props["hip_height"]
    sh_z = props["shoulder_height"]
    neck_h = Vector(joints["neck"]["head"])
    neck_t = Vector(joints["neck"]["tail"])
    head_t = Vector(joints["head"]["tail"])

    # 1. Pelvis / hips & belted waist + heroic V-taper torso
    torso_rings = [
        (Vector((0.0, 0.0, hip_z - 0.10)), tw * 0.90, td * 0.80),
        (Vector((0.0, 0.0, hip_z + 0.01)), tw * 0.92, td * 0.82),
        (Vector((0.0, 0.0, hip_z + 0.11)), tw * 0.82, td * 0.74),   # athletic waist taper
        (Vector((0.0, -0.01, hip_z + 0.25)), tw * 1.02, td * 0.90), # lower ribcage
        (Vector((0.0, -0.015, sh_z - 0.09)), tw * 1.28, td * 1.02), # broad heroic chest
        (Vector((0.0, -0.005, sh_z + 0.02)), tw * 1.18, td * 0.84), # upper chest / trapezius
        (Vector((0.0, 0.0, neck_h.z + 0.02)), tw * 0.48, td * 0.48),
    ]
    _add_loft(bm, torso_rings, idx["tunic"], segs=16)

    # Collar / shoulder mantle wrap bridging chest & neck cleanly
    collar_rings = [
        (Vector((0.0, 0.0, sh_z - 0.02)), tw * 1.16, td * 0.88),
        (Vector((0.0, 0.0, neck_h.z + 0.015)), tw * 0.54, td * 0.54),
    ]
    _add_loft(bm, collar_rings, idx["leather"], segs=16)

    # Belt / sash band + buckle accent
    belt_rings = [
        (Vector((0.0, 0.0, hip_z + 0.015)), tw * 0.98, td * 0.86),
        (Vector((0.0, 0.0, hip_z + 0.095)), tw * 0.94, td * 0.84),
    ]
    _add_loft(bm, belt_rings, idx["leather"], segs=16)
    # Flared tunic hem overlapping upper hips smoothly
    hem_rings = [
        (Vector((0.0, 0.0, hip_z - 0.22)), tw * 1.18, td * 0.98),
        (Vector((0.0, 0.0, hip_z - 0.08)), tw * 1.06, td * 0.90),
        (Vector((0.0, 0.0, hip_z + 0.03)), tw * 0.96, td * 0.85),
    ]
    _add_loft(bm, hem_rings, idx["tunic"], segs=16)

    # 2. Neck & sculpted heroic head
    neck_rings = [
        (Vector((0.0, 0.0, neck_h.z - 0.01)), 0.060 * thick, 0.060 * thick),
        (Vector((0.0, -0.005, neck_t.z + 0.015)), 0.052 * thick, 0.054 * thick),
    ]
    _add_loft(bm, neck_rings, idx["skin"], segs=12)

    head_h = head_t.z - neck_t.z
    head_rings = [
        (Vector((0.0, -0.015, neck_t.z + head_h * 0.02)), 0.052, 0.062),
        (Vector((0.0, -0.020, neck_t.z + head_h * 0.25)), 0.074, 0.088),
        (Vector((0.0, -0.012, neck_t.z + head_h * 0.55)), 0.084, 0.098),
        (Vector((0.0, 0.002, neck_t.z + head_h * 0.82)), 0.074, 0.086),
        (Vector((0.0, 0.006, head_t.z)), 0.032, 0.036),
    ]
    _add_loft(bm, head_rings, idx["skin"], segs=14)

    # 3. Continuous seamless arms (shoulder dome -> bicep -> elbow -> leather bracer -> gloved hand)
    for side in ("l", "r"):
        sh = Vector(joints[f"upper_arm_{side}"]["head"])
        el = Vector(joints[f"upper_arm_{side}"]["tail"])
        wr = Vector(joints[f"lower_arm_{side}"]["tail"])
        ht = Vector(joints[f"hand_{side}"]["tail"])
        _add_joint_sphere(bm, sh, 0.070 * thick, 0.068 * thick, 0.068 * thick, idx["tunic"], segs=12, rings=6)
        arm_stations = [
            (sh.lerp(el, -0.06), 0.056 * thick, 0.056 * thick, idx["tunic"]),
            (sh.lerp(el, 0.14), 0.066 * thick, 0.064 * thick, idx["tunic"]),
            (sh.lerp(el, 0.48), 0.056 * thick, 0.055 * thick, idx["tunic"]),
            (sh.lerp(el, 0.86), 0.049 * thick, 0.048 * thick, idx["tunic"]),
            (el, 0.047 * thick, 0.046 * thick, idx["tunic"]),
            (el.lerp(wr, 0.14), 0.050 * thick, 0.048 * thick, idx["leather"]),
            (el.lerp(wr, 0.52), 0.044 * thick, 0.042 * thick, idx["leather"]),
            (el.lerp(wr, 0.90), 0.036 * thick, 0.033 * thick, idx["leather"]),
            (wr, 0.034 * thick, 0.030 * thick, idx["leather"]),
            (wr.lerp(ht, 0.45), 0.040 * thick, 0.028 * thick, idx["leather"]),
            (ht, 0.030 * thick, 0.020 * thick, idx["leather"]),
        ]
        _add_continuous_limb(bm, arm_stations, segs=10)

    # 4. Continuous seamless legs (hip -> thigh -> knee -> boot cuff -> ankle) + sculpted boot foot
    for side in ("l", "r"):
        hp = Vector(joints[f"thigh_{side}"]["head"])
        kn = Vector(joints[f"thigh_{side}"]["tail"])
        an = Vector(joints[f"shin_{side}"]["tail"])
        to = Vector(joints[f"toe_{side}"]["tail"])
        _add_joint_sphere(bm, hp, 0.088 * thick, 0.086 * thick, 0.086 * thick, idx["trousers"], segs=12, rings=6)
        leg_stations = [
            (hp.lerp(kn, -0.04), 0.082 * thick, 0.084 * thick, idx["trousers"]),
            (hp.lerp(kn, 0.22), 0.088 * thick, 0.090 * thick, idx["trousers"]),
            (hp.lerp(kn, 0.62), 0.074 * thick, 0.076 * thick, idx["trousers"]),
            (hp.lerp(kn, 0.92), 0.062 * thick, 0.064 * thick, idx["trousers"]),
            (kn, 0.060 * thick, 0.063 * thick, idx["trousers"]),
            (kn.lerp(an, 0.16), 0.062 * thick, 0.065 * thick, idx["trousers"]),
            (kn.lerp(an, 0.30), 0.066 * thick, 0.068 * thick, idx["leather"]),
            (kn.lerp(an, 0.56), 0.058 * thick, 0.060 * thick, idx["leather"]),
            (kn.lerp(an, 0.88), 0.047 * thick, 0.049 * thick, idx["leather"]),
            (an, 0.048 * thick, 0.050 * thick, idx["leather"]),
        ]
        _add_continuous_limb(bm, leg_stations, segs=12)

        heel = Vector((an.x, an.y + 0.058, 0.044))
        foot_tip = Vector((to.x, to.y - 0.028, 0.032))
        _add_bone_capsule(
            bm, heel, foot_tip,
            [
                (0.0, 0.048 * thick, 0.044 * thick),
                (0.35, 0.052 * thick, 0.046 * thick),
                (0.75, 0.054 * thick, 0.038 * thick),
                (1.0, 0.042 * thick, 0.024 * thick),
            ],
            idx["leather"],
            segs=10,
        )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh.ops.triangulate(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    for m in mats:
        mesh.materials.append(m)
    mesh.uv_layers.new(name="UVMap")
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    for p in mesh.polygons:
        p.use_smooth = True
    return obj


def _point_seg_dist(pt: Vector, a: Vector, b: Vector) -> float:
    ab = b - a
    denom = ab.dot(ab)
    if denom < 1e-8:
        return (pt - a).length
    t = max(0.0, min(1.0, (pt - a).dot(ab) / denom))
    return (pt - (a + ab * t)).length


def skin_body_to_armature(body: bpy.types.Object, arm: bpy.types.Object, joints: dict) -> None:
    """Assign smooth anatomical vertex weights by bone capsule distance + side isolation."""
    deform_bones = [
        (name, Vector(spec["head"]), Vector(spec["tail"]))
        for name, spec in joints.items()
        if spec.get("deform", True)
    ]
    vgs = {name: body.vertex_groups.new(name=name) for name, _, _ in deform_bones}

    mesh = body.data
    for v in mesh.vertices:
        co = v.co
        scores: list[tuple[str, float]] = []
        for name, a, b in deform_bones:
            # Side-isolation prevents left-arm verts bleeding onto right-arm or torso bleeding awkwardly.
            if name.endswith("_l") and co.x < -0.02:
                continue
            if name.endswith("_r") and co.x > 0.02:
                continue
            d = _point_seg_dist(co, a, b)
            # Soft falloff weight with crisp separation between limbs & torso
            w = 1.0 / ((d + 0.022) ** 3.4)
            scores.append((name, w))
        scores.sort(key=lambda kv: kv[1], reverse=True)
        top = scores[:4]
        total = sum(w for _, w in top)
        if total > 1e-8:
            for name, w in top:
                vgs[name].add([v.index], w / total, "REPLACE")

    pbr_bake._smooth_and_normalize_weights(body, factor=0.45, passes=2, limit=4)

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
    extent = max(hi - lo) * 1.18
    centre = (lo + hi) * 0.5
    cam = job_utils.camera(extent)
    views = (
        ("front", (0.0, 1.0, 0.0)),
        ("side", (1.0, 0.0, 0.0)),
        ("three_quarter", (-0.65, 0.72, -0.22)),
    )
    for name, d in views:
        job_utils.aim(cam, centre, Vector(d), extent)
        scene.render.filepath = os.path.join(out_dir, "renders", f"{name}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
