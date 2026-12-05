"""Neutral judge for one character .glb: same cameras, same lights, same measurements for
every candidate. Args after `--`: <model.glb> <out_dir> [--frame <round-1 stats.json>]
(see `foundry/bench/measure.py`).

Writes <out_dir>/{front,threeq,side,back}.png (shaded), clay_threeq.png (form only),
posed.png (generic pose test) and stats.json. stats.json carries the arm-neutral mesh checks,
defined exactly as `foundry.bench.measure.mesh_stats` defines them.
"""

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
glb, out = Path(argv[0]), Path(argv[1])
# --frame <round-1 stats.json>: frame the camera on that model's bounds, not this one's,
# so a revision renders pixel-aligned with the model it revises
frame_path = Path(argv[argv.index("--frame") + 1]) if "--frame" in argv[2:] else None
out.mkdir(parents=True, exist_ok=True)

# camera: `foundry.bench.measure` repeats these to project a keep_region (a test keeps them equal)
FRAME_SPAN_PAD = 1.12   # span = longest side of the bounds * this
FRAME_ORTHO_PAD = 1.25  # ortho_scale = span * this (the frame's height)
FRAME_ASPECT = 0.8      # width / height (800 x 1000)
VIEW_ANGLES = {"front": (0.0, 0.0), "threeq": (35.0, 8.0), "side": (90.0, 0.0), "back": (180.0, 0.0)}

bpy.ops.wm.read_factory_settings(use_empty=True)
try:  # the importer otherwise adds an icosphere as a bone display shape
    bpy.ops.import_scene.gltf(filepath=str(glb), disable_bone_shape=True)
except TypeError:
    bpy.ops.import_scene.gltf(filepath=str(glb))
scene = bpy.context.scene
for ob in list(bpy.data.objects):  # drop importer helpers so they never count as the asset
    if any(c.name == "glTF_not_exported" for c in ob.users_collection):
        bpy.data.objects.remove(ob, do_unlink=True)
dg = bpy.context.evaluated_depsgraph_get
# sockets: the empties the file itself carries (read before the bench adds any of its own)
sockets = sorted(o.name for o in scene.objects if o.type == "EMPTY")
WELD_TOL, GROUND_TOL, DEGENERATE_AREA = 1e-5, 0.02, 1e-10


def world_bbox():
    lo, hi = Vector((1e9,) * 3), Vector((-1e9,) * 3)
    deps = dg()
    for ob in scene.objects:
        if ob.type != "MESH":
            continue
        ev = ob.evaluated_get(deps)
        me = ev.to_mesh()
        for v in me.vertices:
            w = ev.matrix_world @ v.co
            lo = Vector(map(min, lo, w))
            hi = Vector(map(max, hi, w))
        ev.to_mesh_clear()
    return lo, hi


meshes = [o for o in scene.objects if o.type == "MESH"]
arms = [o for o in scene.objects if o.type == "ARMATURE"]
tris = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in meshes)
lo, hi = world_bbox()

# --- skinning facts ---------------------------------------------------------
skinned_verts = total_verts = 0
skinned_meshes = bone_parented = 0
for o in meshes:
    total_verts += len(o.data.vertices)
    has_mod = any(m.type == "ARMATURE" and m.object for m in o.modifiers)
    if has_mod:
        skinned_meshes += 1
        skinned_verts += sum(1 for v in o.data.vertices if any(g.weight > 1e-4 for g in v.groups))
    p = o
    while p is not None:  # mesh or an ancestor parented to a bone
        if p.parent_type == "BONE" and p.parent_bone:
            bone_parented += 1
            break
        p = p.parent
bones = [b.name for a in arms for b in a.data.bones]


def moved_fraction(bone_name: str, arm) -> float:
    """Share of all mesh vertices that move when one bone turns 35 degrees."""
    deps = dg()
    before = []
    for o in meshes:
        ev = o.evaluated_get(deps)
        me = ev.to_mesh()
        before.append([ev.matrix_world @ v.co for v in me.vertices])
        ev.to_mesh_clear()
    pb = arm.pose.bones[bone_name]
    pb.rotation_mode = "XYZ"
    pb.rotation_euler = Euler((math.radians(35), 0, math.radians(20)))
    bpy.context.view_layer.update()
    deps = dg()
    moved = n = 0
    for o, b in zip(meshes, before):
        ev = o.evaluated_get(deps)
        me = ev.to_mesh()
        for v, c in zip(me.vertices, b):
            n += 1
            moved += (ev.matrix_world @ v.co - c).length > 0.005
        ev.to_mesh_clear()
    pb.rotation_euler = Euler((0, 0, 0))
    bpy.context.view_layer.update()
    return moved / max(n, 1)


deforming = {}
if arms:
    arm = max(arms, key=lambda a: len(a.data.bones))
    for b in arm.data.bones:
        f = moved_fraction(b.name, arm)
        if f > 0.0005:
            deforming[b.name] = round(f, 4)

mats = {m.name for o in meshes for m in o.data.materials if m}
emissive = 0
for name in mats:
    m = bpy.data.materials[name]
    if m.use_nodes:
        for n in m.node_tree.nodes:
            if n.type == "BSDF_PRINCIPLED":
                s = n.inputs.get("Emission Strength")
                c = n.inputs.get("Emission Color")
                if s and c and s.default_value > 0 and max(c.default_value[:3]) > 0.01:
                    emissive += 1

stats = {
    "file": glb.name, "bytes": glb.stat().st_size,
    "tris": tris, "mesh_objects": len(meshes), "verts": total_verts,
    "bbox_min": [round(v, 3) for v in lo], "bbox_max": [round(v, 3) for v in hi],
    "height_m": round(hi.z - lo.z, 3), "feet_z": round(lo.z, 3),
    "armatures": len(arms), "bones": len(bones), "bone_names": bones,
    "skinned_meshes": skinned_meshes, "skinned_vert_share": round(skinned_verts / max(total_verts, 1), 3),
    "bone_parented_meshes": bone_parented,
    "deforming_bones": len(deforming), "deform_share_by_bone": deforming,
    "materials": len(mats), "emissive_materials": emissive,
    "images": len([i for i in bpy.data.images if i.size[0] > 0]),
}

# --- mesh checks (same definitions as measure.mesh_stats) -----------------------
def mesh_checks() -> dict:
    bm = bmesh.new()
    deps = dg()
    for o in meshes:  # every mesh, evaluated and in world space, in one bmesh
        ev = o.evaluated_get(deps)
        me = ev.to_mesh()
        n0 = len(bm.verts)
        bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        bmesh.ops.transform(bm, matrix=ev.matrix_world, verts=bm.verts[n0:])
        ev.to_mesh_clear()
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    n_tris = len(bm.faces)
    degenerate = sum(1 for f in bm.faces if f.calc_area() <= DEGENERATE_AREA)
    min_z = min((v.co.z for v in bm.verts), default=0.0)
    has_verts = len(bm.verts) > 0
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=WELD_TOL)
    collapsed = [f for f in bm.faces if len(set(f.verts)) < 3]
    if collapsed:
        bmesh.ops.delete(bm, geom=collapsed, context="FACES_ONLY")
    faces = list(bm.faces)
    open_edges = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    nonmanifold = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    loose_verts = sum(1 for v in bm.verts if not v.link_faces)
    seen, volumes, parts = set(), [], 0
    for f0 in faces:  # components: faces joined through shared vertices
        if f0 in seen:
            continue
        parts += 1
        comp, stack = [], [f0]
        seen.add(f0)
        while stack:
            f = stack.pop()
            comp.append(f)
            for v in f.verts:
                for g in v.link_faces:
                    if g not in seen:
                        seen.add(g)
                        stack.append(g)
        if all(len(e.link_faces) == 2 for f in comp for e in f.edges):
            vol = 0.0
            for f in comp:
                a = f.verts[0].co
                for i in range(1, len(f.verts) - 1):
                    vol += a.dot(f.verts[i].co.cross(f.verts[i + 1].co)) / 6.0
            volumes.append(vol)
    n_post = len(faces)
    bm.free()
    outward = bool(volumes) and all(v > 0 for v in volumes)
    grounded = has_verts and abs(min_z) <= GROUND_TOL
    return {
        "degenerate_tris": degenerate, "open_edges": open_edges, "nonmanifold_edges": nonmanifold,
        "loose_verts": loose_verts, "loose_parts": parts, "outward_normals": outward, "grounded": grounded,
        "mesh_checks": {
            "closed": n_tris > 0 and n_post > 0 and open_edges == 0 and nonmanifold == 0,
            "outward_normals": outward, "grounded": grounded,
            "no_degenerate": n_tris > 0 and degenerate == 0,
            "single_part": n_post > 0 and parts == 1 and loose_verts == 0,
        },
    }


stats.update(mesh_checks())
stats["sockets"] = sockets

# --- render setup -----------------------------------------------------------
frame_lo, frame_hi = lo, hi
if frame_path is not None:
    framed = json.loads(frame_path.read_text(encoding="utf-8"))
    frame_lo, frame_hi = Vector(framed["bbox_min"]), Vector(framed["bbox_max"])
stats["framed_from"] = str(frame_path) if frame_path is not None else None
centre = (frame_lo + frame_hi) / 2
span = max(frame_hi - frame_lo) * FRAME_SPAN_PAD
scene.render.engine = "BLENDER_EEVEE"
scene.render.film_transparent = True
scene.render.resolution_y = 1000
scene.render.resolution_x = round(scene.render.resolution_y * FRAME_ASPECT)
scene.view_settings.view_transform = "Standard"
world = bpy.data.worlds.new("w")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.5, 0.52, 0.55, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.55
scene.world = world

cam_data = bpy.data.cameras.new("cam")
cam_data.type = "ORTHO"
cam_data.ortho_scale = span * FRAME_ORTHO_PAD  # portrait frame: height is the long side
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
pivot = bpy.data.objects.new("pivot", None)
scene.collection.objects.link(pivot)
pivot.location = centre
cam.parent = pivot
cam.location = (0, -12, 0)
cam.rotation_euler = (math.radians(90), 0, 0)
for name, energy, rot in (("key", 3.2, (50, 0, -35)), ("fill", 1.1, (65, 0, 60)), ("rim", 2.0, (-50, 0, 170))):
    ld = bpy.data.lights.new(name, "SUN")
    ld.energy = energy
    lob = bpy.data.objects.new(name, ld)
    lob.rotation_euler = tuple(math.radians(a) for a in rot)
    lob.parent = pivot  # lights turn with the camera so every view is lit the same
    scene.collection.objects.link(lob)


def shot(name: str, az: float, el: float = 0.0):
    pivot.rotation_euler = (math.radians(-el), 0, math.radians(az))
    scene.render.filepath = str(out / f"{name}.png")
    bpy.ops.render.render(write_still=True)


for view, (az, el) in VIEW_ANGLES.items():
    shot(view, az, el)

# Motion strip: if the glTF carries an animation action, sample 6 evenly spaced frames
# from both neutral 3/4 and side cameras so animation benchmarks judge actual motion.
if arms and bpy.data.actions:
    anim_arm = max(arms, key=lambda a: len(a.data.bones))
    for pb in anim_arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.matrix_basis = Matrix.Identity(4)
    act = (anim_arm.animation_data.action if anim_arm.animation_data and anim_arm.animation_data.action else None) or bpy.data.actions[0]
    anim_arm.animation_data_create()
    anim_arm.animation_data.action = act
    if hasattr(act, "slots") and act.slots and getattr(anim_arm.animation_data, "action_slot", None) is None:
        anim_arm.animation_data.action_slot = act.slots[0]
    f_start, f_end = act.frame_range
    if f_end <= f_start:
        f_end = f_start + 1.0
    sampled = [f_start + (f_end - f_start) * i / 5.0 for i in range(6)]
    stats["anim_frames"] = [round(fr, 1) for fr in sampled]
    for i, fr in enumerate(sampled):
        scene.frame_set(int(fr), subframe=fr - int(fr))
        bpy.context.view_layer.update()
        shot(f"anim_f{i:02d}", 35, 8)
        shot(f"anim_side_f{i:02d}", 90, 6)
    anim_arm.animation_data.action = None
    for pb in anim_arm.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()

# Bend test: the same pose for any rig. Bones are found by name, sides by where the bone
# sits, and turns are made about world axes so a rig's own bone axes don't change the pose:
# both arms sweep forward, forearms bend in, the legs take a stride, the chest twists.
def turn_world(arm, pb, axis: str, deg: float) -> None:
    world = arm.matrix_world @ pb.matrix
    head = world.translation.copy()
    turned = Matrix.Translation(head) @ Matrix.Rotation(math.radians(deg), 4, axis) @ Matrix.Translation(-head) @ world
    pb.matrix = arm.matrix_world.inverted() @ turned
    bpy.context.view_layer.update()


def named(arm, wanted: tuple, unwanted: tuple = ()) -> list:
    out = []
    for pb in arm.pose.bones:  # parents come before children
        n = pb.name.lower().replace(".", "_").replace(" ", "_")
        if any(k in n for k in wanted) and not any(k in n for k in unwanted + ("twist", "ik", "pole", "socket")):
            out.append(pb)
    return out


posed = []
if arms:
    arm = max(arms, key=lambda a: len(a.data.bones))
    upper = named(arm, ("upperarm", "upper_arm", "arm_upper", "uparm")) or named(arm, ("arm",), ("fore", "lower", "hand"))
    fore = named(arm, ("forearm", "fore_arm", "lowerarm", "lower_arm", "arm_lower"))
    thigh = named(arm, ("thigh", "upperleg", "upper_leg", "leg_upper", "upleg")) or named(arm, ("leg",), ("lower", "shin", "calf", "foot"))
    chest = named(arm, ("chest", "spine"))[:1]
    for group, axis, deg in ((chest, "Z", 12), (upper, "Z", -40), (fore, "Z", -35), (thigh, "X", 24)):
        for pb in group:
            side = 1 if (arm.matrix_world @ pb.head).x >= 0 else -1
            turn_world(arm, pb, axis, deg if group is chest else deg * side)
            posed.append(pb.name)
stats["pose_test_bones"] = posed
shot("posed", 35, 8)
for a in arms:
    for pb in a.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)

# clay: form without colour
clay = bpy.data.materials.new("clay")
clay.use_nodes = True
bsdf = clay.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (0.62, 0.62, 0.62, 1)
bsdf.inputs["Roughness"].default_value = 0.7
for o in meshes:
    for slot in o.material_slots:
        slot.material = clay
    if not o.material_slots:
        o.data.materials.append(clay)
shot("clay_threeq", 35, 8)

(out / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
print("NEUTRAL_OK", json.dumps({k: v for k, v in stats.items() if k not in ("bone_names", "deform_share_by_bone")}))
