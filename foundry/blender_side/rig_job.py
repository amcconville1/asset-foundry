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


def build_heroic_body(name: str, props: dict, joints: dict, mat_overrides: dict) -> bpy.types.Object:
    """Build a clean, heroic-proportion articulated humanoid mesh aligned exactly to `joints`."""
    colors = {**DEFAULT_COLORS, **(mat_overrides or {})}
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
        (Vector((0.0, 0.0, hip_z - 0.09)), tw * 0.88, td * 0.78),
        (Vector((0.0, 0.0, hip_z + 0.01)), tw * 0.90, td * 0.80),
        (Vector((0.0, 0.0, hip_z + 0.11)), tw * 0.80, td * 0.72),   # athletic waist taper
        (Vector((0.0, -0.01, hip_z + 0.25)), tw * 1.00, td * 0.90), # lower ribcage
        (Vector((0.0, -0.015, sh_z - 0.09)), tw * 1.24, td * 1.00), # broad heroic chest meeting deltoids
        (Vector((0.0, -0.005, sh_z + 0.02)), tw * 1.12, td * 0.80), # upper chest / trapezius
        (Vector((0.0, 0.0, neck_h.z + 0.01)), tw * 0.44, td * 0.46),
    ]
    _add_loft(bm, torso_rings, idx["tunic"], segs=16)

    # Belt / sash band around waist
    belt_rings = [
        (Vector((0.0, 0.0, hip_z + 0.02)), tw * 0.95, td * 0.84),
        (Vector((0.0, 0.0, hip_z + 0.095)), tw * 0.91, td * 0.82),
    ]
    _add_loft(bm, belt_rings, idx["leather"], segs=16)
    # Flared traveller tunic skirt overlapping upper hips cleanly
    hem_rings = [
        (Vector((0.0, 0.0, hip_z - 0.19)), tw * 1.12, td * 0.94),
        (Vector((0.0, 0.0, hip_z - 0.06)), tw * 1.02, td * 0.88),
        (Vector((0.0, 0.0, hip_z + 0.03)), tw * 0.93, td * 0.83),
    ]
    _add_loft(bm, hem_rings, idx["tunic"], segs=16)

    # 2. Neck & sculpted heroic head
    neck_rings = [
        (Vector((0.0, 0.0, neck_h.z - 0.01)), 0.058 * thick, 0.058 * thick),
        (Vector((0.0, -0.005, neck_t.z + 0.01)), 0.052 * thick, 0.054 * thick),
    ]
    _add_loft(bm, neck_rings, idx["skin"], segs=12)

    head_h = head_t.z - neck_t.z
    head_rings = [
        (Vector((0.0, -0.015, neck_t.z + head_h * 0.02)), 0.052, 0.062),  # jaw/chin
        (Vector((0.0, -0.020, neck_t.z + head_h * 0.25)), 0.074, 0.088),  # cheekbones
        (Vector((0.0, -0.012, neck_t.z + head_h * 0.55)), 0.084, 0.098),  # brow/cranium
        (Vector((0.0, 0.002, neck_t.z + head_h * 0.82)), 0.074, 0.086),   # upper cranium
        (Vector((0.0, 0.006, head_t.z)), 0.032, 0.036),                   # crown
    ]
    _add_loft(bm, head_rings, idx["skin"], segs=14)

    # 3. Arms (deltoid cap, bicep, bracer forearm, gloved hand)
    for side in ("l", "r"):
        sh = Vector(joints[f"upper_arm_{side}"]["head"])
        el = Vector(joints[f"upper_arm_{side}"]["tail"])
        wr = Vector(joints[f"lower_arm_{side}"]["tail"])
        ht = Vector(joints[f"hand_{side}"]["tail"])
        # Upper arm + deltoid shoulder cap
        _add_bone_capsule(
            bm, sh, el,
            [
                (-0.08, 0.048 * thick, 0.048 * thick),
                (0.06, 0.066 * thick, 0.064 * thick),
                (0.32, 0.058 * thick, 0.056 * thick),
                (0.70, 0.050 * thick, 0.049 * thick),
                (1.02, 0.044 * thick, 0.044 * thick),
            ],
            idx["tunic"],
            segs=10,
        )
        # Forearm / leather bracer
        _add_bone_capsule(
            bm, el, wr,
            [
                (-0.04, 0.044 * thick, 0.044 * thick),
                (0.22, 0.049 * thick, 0.047 * thick),
                (0.65, 0.041 * thick, 0.039 * thick),
                (1.02, 0.035 * thick, 0.032 * thick),
            ],
            idx["leather"],
            segs=10,
        )
        # Gloved hand
        _add_bone_capsule(
            bm, wr, ht,
            [
                (-0.04, 0.032 * thick, 0.028 * thick),
                (0.45, 0.040 * thick, 0.028 * thick),
                (0.95, 0.034 * thick, 0.022 * thick),
            ],
            idx["leather"],
            segs=8,
        )

    # 4. Legs (thigh, shin/greave boot, foot)
    for side in ("l", "r"):
        hp = Vector(joints[f"thigh_{side}"]["head"])
        kn = Vector(joints[f"thigh_{side}"]["tail"])
        an = Vector(joints[f"shin_{side}"]["tail"])
        ba = Vector(joints[f"foot_{side}"]["tail"])
        to = Vector(joints[f"toe_{side}"]["tail"])

        _add_bone_capsule(
            bm, hp, kn,
            [
                (-0.06, 0.072 * thick, 0.074 * thick),
                (0.18, 0.086 * thick, 0.088 * thick),
                (0.60, 0.074 * thick, 0.076 * thick),
                (1.02, 0.058 * thick, 0.060 * thick),
            ],
            idx["trousers"],
            segs=12,
        )
        # Upper shin + taller boot cuff
        knee_mid = kn.lerp(an, 0.32)
        _add_bone_capsule(
            bm, kn, knee_mid,
            [
                (-0.04, 0.058 * thick, 0.060 * thick),
                (0.50, 0.062 * thick, 0.064 * thick),
                (1.04, 0.060 * thick, 0.062 * thick),
            ],
            idx["trousers"],
            segs=10,
        )
        _add_bone_capsule(
            bm, knee_mid, an,
            [
                (-0.04, 0.064 * thick, 0.066 * thick),
                (0.35, 0.058 * thick, 0.060 * thick),
                (0.85, 0.046 * thick, 0.048 * thick),
                (1.05, 0.046 * thick, 0.048 * thick),
            ],
            idx["leather"],
            segs=10,
        )
        # Boot foot from heel to toe
        heel = Vector((an.x, an.y + 0.055, 0.042))
        foot_tip = Vector((to.x, to.y - 0.025, 0.032))
        _add_bone_capsule(
            bm, heel, foot_tip,
            [
                (0.0, 0.046 * thick, 0.042 * thick),
                (0.35, 0.050 * thick, 0.044 * thick),
                (0.75, 0.052 * thick, 0.036 * thick),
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
