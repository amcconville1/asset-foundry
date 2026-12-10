"""Runs inside Blender to bake pose, cycle, and additive animation clips onto a humanoid rig.

Exports:
- `animations.glb`: clean rig + baked animation actions (engine-ready).
- `preview.glb`: rig + optional preview armor/props + baked animation actions (for 3D review).
- `renders/<clip>_f<idx>.png`: optional motion contact-sheet frames.
"""

from __future__ import annotations

import json
import math
import os
import sys
import traceback

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import job as job_utils

EASES = {
    "linear": ("LINEAR", "AUTO"),
    "smooth": ("BEZIER", "AUTO"),
    "in": ("CUBIC", "EASE_IN"),
    "out": ("CUBIC", "EASE_OUT"),
}

DEFAULT_ELBOW_POLES: dict[str, list[float]] = {
    "R": [0.55, -0.55, 1.15],
    "L": [-0.55, -0.55, 1.15],
}


def auto_elbow_pole(
    side: str,
    hand_c: list[float] | tuple[float, ...],
    *,
    two_handed: bool = False,
) -> list[float]:
    """Compute a C0-continuous character-space elbow pole that auto-biases forward/outward on cross-body reach."""
    if side not in ("L", "R"):
        raise ValueError(f"unknown arm side {side!r}; use 'L' or 'R'")
    inward_x = float(hand_c[0]) if side == "L" else -float(hand_c[0])
    fwd_y = float(hand_c[1])
    up_z = float(hand_c[2])

    t_y = max(0.0, min(1.0, (fwd_y + 0.05) / 0.22))
    t_x = (
        max(0.0, min(1.0, (inward_x + 0.24) / 0.50))
        if two_handed
        else max(0.0, min(1.0, (inward_x + 0.14) / 0.40))
    )
    t = t_x * t_y
    if t <= 0.0:
        return list(DEFAULT_ELBOW_POLES[side])

    x_sign = -1.0 if side == "L" else 1.0
    target_z = min(1.12, max(0.88, up_z - 0.05))
    pole_y = -0.55 + t * 0.90
    pole_z = 1.15 + t * (target_z - 1.15)
    return [round(x_sign * 0.55, 4), round(pole_y, 4), round(pole_z, 4)]


def clamp_arm_hand_char(
    side: str,
    sh_c: list[float] | tuple[float, ...],
    hand_c: list[float] | tuple[float, ...],
    reach: float,
) -> list[float]:
    """Clamp an over-reaching character-space hand target, biasing cross-body over-reach forward around the chest."""
    if side not in ("L", "R"):
        raise ValueError(f"unknown arm side {side!r}; use 'L' or 'R'")
    v = [float(hand_c[i]) - float(sh_c[i]) for i in range(3)]
    d = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if d <= 1e-6 or reach <= 1e-6:
        return [round(float(c), 4) for c in hand_c]

    inward_x = float(hand_c[0]) if side == "L" else -float(hand_c[0])
    fwd_y = float(hand_c[1])
    t_over = max(0.0, min(1.0, (d - reach * 0.95) / (reach * 0.10)))
    t_cross = max(0.0, min(1.0, (inward_x + 0.04) / 0.24))
    t_fwd = max(0.0, min(1.0, (fwd_y + 0.05) / 0.15))
    w = t_over * t_cross * t_fwd
    lim = reach * (0.985 - 0.065 * w)

    if d <= lim and w <= 0.0:
        return [round(float(c), 4) for c in hand_c]

    x_sign = -1.0 if side == "L" else 1.0
    v_adj = [v[0] + x_sign * 0.10 * w, v[1] + 0.28 * w, v[2]]
    d_adj = math.sqrt(v_adj[0] * v_adj[0] + v_adj[1] * v_adj[1] + v_adj[2] * v_adj[2])
    if d_adj <= 1e-6:
        return [round(float(c), 4) for c in hand_c]
    r_eff = min(d, lim)
    return [round(float(sh_c[i]) + v_adj[i] / d_adj * r_eff, 4) for i in range(3)]


def resolve_arm_pole_char(
    side: str,
    hand_c: list[float] | tuple[float, ...],
    *,
    elbows: dict | None = None,
    clip_poles: dict | None = None,
    two_handed: bool = False,
) -> tuple[list[float], bool]:
    """Resolve character-space elbow pole and whether it follows chest `carry` transform."""
    if side not in ("L", "R"):
        raise ValueError(f"unknown arm side {side!r}; use 'L' or 'R'")
    if elbows and side in elbows:
        return [float(c) for c in elbows[side]], False
    if clip_poles and side in clip_poles:
        return [float(c) for c in clip_poles[side]], True
    return auto_elbow_pole(side, hand_c, two_handed=two_handed), True


def char_to_world(v) -> Vector:
    """Character space [right, forward, up] -> Blender world (-X right, -Y forward, +Z up)."""
    return Vector((-float(v[0]), -float(v[1]), float(v[2])))


def action_fcurve_collections(action):
    """Yield every FCurve collection container across Blender 4.4+/5.x layered channelbags or legacy fcurves."""
    if hasattr(action, "layers") and action.layers:
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    yield bag.fcurves
    elif hasattr(action, "fcurves"):
        yield action.fcurves


def action_fcurves(action):
    """Iterate F-curves across Blender 4.4+/5.x layered channelbags or legacy fcurves."""
    for fcs in action_fcurve_collections(action):
        yield from fcs


def _postprocess_baked_action(rig: bpy.types.Object, bm: dict, action: bpy.types.Action, clip: dict) -> None:
    """Apply root-motion extraction and strip unintended scale / non-pelvis location tracks."""
    root_name = bm.get("root", "root")
    pelvis_name = bm.get("pelvis", "pelvis")
    last = int(clip["frames"])

    if clip.get("root_motion") == "extract_root" and root_name in rig.pose.bones and pelvis_name in rig.pose.bones:
        rig.animation_data_create()
        rig.animation_data.action = action
        scene = bpy.context.scene
        root_pb = rig.pose.bones[root_name]
        pelvis_pb = rig.pose.bones[pelvis_name]
        pelvis_world_xy = []
        pelvis_locs = []
        for f in range(last + 1):
            scene.frame_set(f)
            bpy.context.view_layer.update()
            pw = (rig.matrix_world @ pelvis_pb.matrix).to_translation()
            pelvis_world_xy.append((pw.x, pw.y))
            pelvis_locs.append(pelvis_pb.location.copy())
        x0, y0 = pelvis_world_xy[0]
        # Transfer horizontal displacement relative to frame 0 onto root, and subtract from pelvis
        inv_root_rot = (rig.matrix_world @ root_pb.bone.matrix_local).to_3x3().inverted()
        inv_pelvis_rot = (rig.matrix_world @ pelvis_pb.bone.matrix_local).to_3x3().inverted()
        for f in range(last + 1):
            dx = pelvis_world_xy[f][0] - x0
            dy = pelvis_world_xy[f][1] - y0
            delta_w = Vector((dx, dy, 0.0))
            root_pb.location = inv_root_rot @ delta_w
            root_pb.keyframe_insert("location", frame=f)
            pelvis_pb.location = pelvis_locs[f] - (inv_pelvis_rot @ delta_w)
            pelvis_pb.keyframe_insert("location", frame=f)

    # Strip scale curves on all bones, and location curves on non-root/pelvis bones (for proportion-safe sharing)
    keep_all = bool(clip.get("keep_all_locations", False))
    allowed_loc_bones = {root_name, pelvis_name}
    for fcs in action_fcurve_collections(action):
        to_remove = []
        for fc in list(fcs):
            dp = fc.data_path
            if dp.endswith(".scale"):
                to_remove.append(fc)
            elif not keep_all and dp.endswith(".location") and dp.startswith('pose.bones["'):
                bname = dp.split('"')[1]
                if bname not in allowed_loc_bones:
                    to_remove.append(fc)
        for fc in to_remove:
            fcs.remove(fc)


def sample_clip_qa(rig: bpy.types.Object, bm: dict, action: bpy.types.Action, last: int) -> dict:
    """Sample world-space pelvis/foot/hand trajectories and pose quaternions for pure-Python QA."""
    rig.animation_data_create()
    rig.animation_data.action = action
    scene = bpy.context.scene

    pelvis_b = bm.get("pelvis", "pelvis")
    foot_l_b = bm.get("foot_l", "foot_l")
    foot_r_b = bm.get("foot_r", "foot_r")
    toe_l_b = bm.get("toe_l", "toe_l")
    toe_r_b = bm.get("toe_r", "toe_r")
    hand_r_b = bm.get("hand_r", "hand_r")
    elbow_l_b = bm.get("lower_arm_l", "lower_arm_l")
    elbow_r_b = bm.get("lower_arm_r", "lower_arm_r")
    tracked_rot_bones = [
        b for b in (
            bm.get("pelvis"), bm.get("spine_01"), bm.get("spine_03"),
            bm.get("upper_arm_r"), bm.get("lower_arm_r"), bm.get("hand_r"),
            bm.get("upper_arm_l"), bm.get("lower_arm_l"),
            bm.get("thigh_l"), bm.get("shin_l"), bm.get("thigh_r"), bm.get("shin_r"),
        )
        if b and b in rig.pose.bones
    ]

    pelvis_pos: list[list[float]] = []
    foot_l_pos: list[list[float]] = []
    foot_r_pos: list[list[float]] = []
    hand_r_pos: list[list[float]] = []
    elbow_l_pos: list[list[float]] = []
    elbow_r_pos: list[list[float]] = []
    min_z: list[float] = []
    bone_quats: dict[str, list[list[float]]] = {b: [] for b in tracked_rot_bones}

    for f in range(last + 1):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        mw = rig.matrix_world
        if pelvis_b in rig.pose.bones:
            p = mw @ rig.pose.bones[pelvis_b].head
            pelvis_pos.append([round(p.x, 4), round(p.y, 4), round(p.z, 4)])
        fl_z_vals = []
        if foot_l_b in rig.pose.bones:
            p = mw @ rig.pose.bones[foot_l_b].head
            foot_l_pos.append([round(p.x, 4), round(p.y, 4), round(p.z, 4)])
            fl_z_vals.append(p.z)
            fl_z_vals.append((mw @ rig.pose.bones[foot_l_b].tail).z)
        if toe_l_b in rig.pose.bones:
            fl_z_vals.append((mw @ rig.pose.bones[toe_l_b].tail).z)
        if foot_r_b in rig.pose.bones:
            p = mw @ rig.pose.bones[foot_r_b].head
            foot_r_pos.append([round(p.x, 4), round(p.y, 4), round(p.z, 4)])
            fl_z_vals.append(p.z)
            fl_z_vals.append((mw @ rig.pose.bones[foot_r_b].tail).z)
        if toe_r_b in rig.pose.bones:
            fl_z_vals.append((mw @ rig.pose.bones[toe_r_b].tail).z)
        if hand_r_b in rig.pose.bones:
            p = mw @ rig.pose.bones[hand_r_b].head
            hand_r_pos.append([round(p.x, 4), round(p.y, 4), round(p.z, 4)])
        if elbow_l_b in rig.pose.bones:
            p = mw @ rig.pose.bones[elbow_l_b].head
            elbow_l_pos.append([round(p.x, 4), round(p.y, 4), round(p.z, 4)])
        if elbow_r_b in rig.pose.bones:
            p = mw @ rig.pose.bones[elbow_r_b].head
            elbow_r_pos.append([round(p.x, 4), round(p.y, 4), round(p.z, 4)])
        min_z.append(round(min(fl_z_vals), 4) if fl_z_vals else 0.0)
        for b in tracked_rot_bones:
            q = rig.pose.bones[b].rotation_quaternion
            bone_quats[b].append([round(q.w, 5), round(q.x, 5), round(q.y, 5), round(q.z, 5)])

    return {
        "pelvis_pos": pelvis_pos,
        "foot_l_pos": foot_l_pos,
        "foot_r_pos": foot_r_pos,
        "hand_r_pos": hand_r_pos,
        "elbow_l_pos": elbow_l_pos,
        "elbow_r_pos": elbow_r_pos,
        "min_z": min_z,
        "bone_quats": bone_quats,
    }


def main():
    job_path = sys.argv[sys.argv.index("--") + 1]
    with open(job_path, encoding="utf-8") as f:
        cfg = json.load(f)
    out_dir = cfg["out_dir"]
    os.makedirs(os.path.join(out_dir, "renders"), exist_ok=True)
    result = {"ok": False, "clips": [], "files": []}
    try:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        fps = int(cfg.get("fps", 30))
        bpy.context.scene.render.fps = fps

        rig, base_meshes = import_rig(cfg["rig"], cfg["bone_map"])
        bm = cfg["bone_map"]
        for pb in rig.pose.bones:
            pb.rotation_mode = "QUATERNION"

        rest_info = capture_rest_info(rig, bm)

        baked_actions = []
        actions_by_name = {}
        clip_reports = []
        for clip in cfg["clips"]:
            kind = clip["kind"]
            if kind == "additive":
                act, rep = bake_additive_clip(rig, bm, clip, fps)
            elif kind == "retarget":
                act, rep = bake_retarget_clip(rig, bm, rest_info, clip, fps)
            elif kind == "compose":
                act, rep = bake_compose_clip(rig, bm, rest_info, clip, actions_by_name, fps)
            else:
                act, rep = bake_ik_clip(rig, bm, rest_info, clip, fps)
            baked_actions.append(act)
            actions_by_name[clip["name"]] = act
            clip_reports.append(rep)

        # Remove any non-baked scratch actions
        baked_set = set(baked_actions)
        for act in list(bpy.data.actions):
            if act not in baked_set:
                bpy.data.actions.remove(act)

        # Reset pose before exporting animations.glb
        reset_pose(rig)
        anim_glb = os.path.join(out_dir, "animations.glb")
        export_animated(anim_glb, [rig, *base_meshes])
        result["files"].append("animations.glb")

        # Attach optional preview armor & weapon props for preview.glb and strip renders
        preview_objs = list(base_meshes)
        extra_objs = []
        if cfg.get("armor") or cfg.get("props"):
            extra_objs.extend(attach_preview_armor(rig, cfg.get("armor") or []))
            extra_objs.extend(attach_preview_props(rig, bm, cfg.get("props") or []))
            preview_objs.extend(extra_objs)

        reset_pose(rig)
        preview_glb = os.path.join(out_dir, "preview.glb")
        export_animated(preview_glb, [rig, *preview_objs])
        result["files"].append("preview.glb")

        if cfg.get("render", True):
            n_frames = int(cfg.get("frames_per_strip", 6))
            size = int(cfg.get("render_size", 320))
            views = list(cfg.get("views") or ["3/4"])
            render_strips(rig, bm, preview_objs, baked_actions, clip_reports, out_dir, fps, n_frames, size, views)
            for rep in clip_reports:
                for fr in rep.get("strip_frames", []):
                    result["files"].append(fr["file"])
                for vlist in (rep.get("extra_views") or {}).values():
                    for fr in vlist:
                        result["files"].append(fr["file"])

        if cfg.get("still_frame") is not None and baked_actions:
            still_path = render_still(
                rig, preview_objs, baked_actions[0], out_dir,
                int(cfg["still_frame"]), int(cfg.get("still_size", 1024)),
            )
            result["files"].append(still_path)

        result["clips"] = clip_reports
        result["ok"] = True
    except Exception:
        result["error"] = traceback.format_exc()
    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


def import_rig(rig_path: str, bm: dict | None = None):
    bpy.ops.import_scene.gltf(filepath=rig_path, bone_heuristic="BLENDER")
    armatures = [o for o in bpy.context.view_layer.objects if o.type == "ARMATURE"]
    if not armatures:
        raise ValueError(f"rig {rig_path!r} contains no ARMATURE")
    rig = armatures[0]
    meshes = [o for o in bpy.context.view_layer.objects if o.type == "MESH"]
    # Clear any actions imported with the rig so only newly baked clips are exported
    for act in list(bpy.data.actions):
        bpy.data.actions.remove(act)
    rig.animation_data_clear()

    # Repair IK-chain bone tails when glTF import averages multiple children (e.g. lower_arm_l
    # has both hand_l and socket_forearm_l, which would otherwise chop forearm length in half).
    if bm:
        bpy.context.view_layer.objects.active = rig
        rig.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        ebones = rig.data.edit_bones
        for lower_k, child_k in (
            ("lower_arm_l", "hand_l"),
            ("lower_arm_r", "hand_r"),
            ("shin_l", "foot_l"),
            ("shin_r", "foot_r"),
        ):
            lb = ebones.get(bm.get(lower_k, lower_k))
            cb = ebones.get(bm.get(child_k, child_k))
            if lb is not None and cb is not None and (cb.head - lb.head).length > 1e-4:
                lb.tail = cb.head.copy()
        bpy.ops.object.mode_set(mode="OBJECT")

    return rig, meshes


def reset_pose(rig: bpy.types.Object) -> None:
    if rig.animation_data:
        rig.animation_data.action = None
    for pb in rig.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()


def capture_rest_info(rig: bpy.types.Object, bm: dict) -> dict:
    reset_pose(rig)
    info = {"feet": {}, "arms": {}, "chest_rest": (rig.matrix_world @ rig.pose.bones[bm["spine_03"]].matrix).copy()}
    for side, s in (("R", "r"), ("L", "l")):
        shin = rig.pose.bones[bm[f"shin_{s}"]]
        foot = rig.pose.bones[bm[f"foot_{s}"]]
        toe = rig.pose.bones[bm[f"toe_{s}"]]
        foot_w = rig.matrix_world @ foot.matrix
        toe_w = rig.matrix_world @ toe.matrix
        info["feet"][side] = {
            "ankle": (rig.matrix_world @ shin.tail).copy(),
            "ball": toe_w.to_translation().copy(),
            "across": Vector((1.0, 0.0, 0.0)),  # world +X runs left-to-right across the foot
            "foot_q": foot_w.to_quaternion().copy(),
            "toe_q": toe_w.to_quaternion().copy(),
        }
        ua = rig.pose.bones[bm[f"upper_arm_{s}"]]
        la = rig.pose.bones[bm[f"lower_arm_{s}"]]
        info["arms"][side] = {
            "reach": ua.length + la.length,
            "rest_wrist": (rig.matrix_world @ la.tail).copy(),
            "shoulder": (rig.matrix_world @ ua.head).copy(),
        }
    return info


def _verify_pole_angle(
    rig: bpy.types.Object,
    upper_name: str,
    lower_name: str,
    ik_constraint,
    target_obj: bpy.types.Object,
    pole_obj: bpy.types.Object,
) -> float:
    """Pick the pole_angle (among 0, +pi/2, -pi/2, pi) that bends the middle joint closest to `pole_obj`."""
    upper = rig.pose.bones[upper_name]
    lower = rig.pose.bones[lower_name]
    # Slightly bend the target inward toward the root so the 2-bone chain has a clear bend plane
    saved_t = target_obj.location.copy()
    saved_p = pole_obj.location.copy()
    a = rig.matrix_world @ upper.head
    c_rest = rig.matrix_world @ lower.tail
    chain_vec = c_rest - a
    target_obj.location = a + chain_vec * 0.82
    best_ang = 0.0
    best_dist = 1e9
    for cand in (0.0, math.pi * 0.5, -math.pi * 0.5, math.pi):
        ik_constraint.pole_angle = cand
        bpy.context.view_layer.update()
        mid = rig.matrix_world @ lower.head
        dist = (mid - pole_obj.location).length
        if dist < best_dist:
            best_dist = dist
            best_ang = cand
    ik_constraint.pole_angle = best_ang
    target_obj.location = saved_t
    pole_obj.location = saved_p
    bpy.context.view_layer.update()
    return best_ang


def _make_empty(name: str) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, None)
    obj.rotation_mode = "QUATERNION"
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _key_loc(obj: bpy.types.Object, pos: Vector, frame: int) -> None:
    obj.location = pos
    obj.keyframe_insert("location", frame=frame)


def _key_rot(obj: bpy.types.Object, q: Quaternion, frame: int) -> None:
    obj.rotation_quaternion = q
    obj.keyframe_insert("rotation_quaternion", frame=frame)


def _remove_constraints(rig: bpy.types.Object) -> None:
    for pb in rig.pose.bones:
        for c in list(pb.constraints):
            pb.constraints.remove(c)


def _apply_spine_and_pelvis(rig: bpy.types.Object, bm: dict, key: dict) -> None:
    for pb in rig.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()

    pelvis = rig.pose.bones[bm["pelvis"]]
    shift_r, shift_f = key.get("shift", (0.0, 0.0))
    move = char_to_world((shift_r, shift_f, -float(key.get("drop", 0.0))))
    pelvis.matrix = Matrix.Translation(move) @ pelvis.matrix
    pelvis_twist = float(key.get("pelvis_twist", 0.0))
    pelvis_roll = float(key.get("pelvis_roll", 0.0))
    if abs(pelvis_twist) > 1e-4 or abs(pelvis_roll) > 1e-4:
        pelvis.matrix_basis = pelvis.matrix_basis @ Euler((
            0.0,
            math.radians(-pelvis_twist),
            math.radians(pelvis_roll),
        )).to_matrix().to_4x4()
    bpy.context.view_layer.update()

    # Spine bend (forward around +X), twist (right around -Y), lean (right around +Z)
    spine_names = [bm["spine_01"], bm["spine_02"], bm["spine_03"]]
    bend = float(key.get("bend", 0.0))
    twist = float(key.get("twist", 0.0))
    lean = float(key.get("lean", 0.0))
    share = 1.0 / len(spine_names)
    for name in spine_names:
        pb = rig.pose.bones[name]
        turn = Euler((
            math.radians(bend * share),
            math.radians(-twist * share),
            math.radians(lean * share),
        ))
        pb.matrix_basis = pb.matrix_basis @ turn.to_matrix().to_4x4()
        bpy.context.view_layer.update()

    # Optional clavicle drop/shrug and shoulder protraction/retraction (`shoulder_yaw_r` / `shoulder_yaw_l`)
    sh_drop = float(key.get("shoulder_drop", 0.0))
    for s, sign in (("l", 1.0), ("r", -1.0)):
        cl = rig.pose.bones.get(bm[f"clavicle_{s}"])
        if not cl:
            continue
        sh_yaw = float(key.get(f"shoulder_yaw_{s}", 0.0))
        if abs(sh_drop) > 1e-4 or abs(sh_yaw) > 1e-4:
            cl.matrix_basis = cl.matrix_basis @ Euler((
                math.radians(sh_yaw),
                0.0,
                math.radians(-sign * sh_drop),
            )).to_matrix().to_4x4()

    # Head look (counter-rotates slightly or uses explicit yaw/pitch)
    head_pitch = float(key.get("head_pitch", -bend * 0.45))
    head_yaw = float(key.get("head_yaw", -twist * 0.40))
    neck = rig.pose.bones.get(bm["neck"])
    head = rig.pose.bones.get(bm["head"])
    if neck:
        neck.matrix_basis = neck.matrix_basis @ Euler((math.radians(head_pitch * 0.35), math.radians(-head_yaw * 0.35), 0.0)).to_matrix().to_4x4()
    if head:
        head.matrix_basis = head.matrix_basis @ Euler((math.radians(head_pitch * 0.65), math.radians(-head_yaw * 0.65), 0.0)).to_matrix().to_4x4()
    bpy.context.view_layer.update()


def _resolve_hands(key: dict, rest_info: dict, clip: dict) -> tuple[Vector, Vector, Vector | None, Vector | None]:
    """Return character-space (hand_r, hand_l, aim_r, aim_l) for a keyframe."""
    def_hr = clip.get("default_hand_r")
    def_hl = clip.get("default_hand_l")
    hr = Vector(key["hand_r"]) if "hand_r" in key else (Vector(def_hr) if def_hr else Vector((0.32, 0.14, 1.08)))
    aim_r = Vector(key["aim_r"]) if "aim_r" in key else (Vector(clip["default_aim_r"]) if clip.get("default_aim_r") else None)
    two_h = key.get("two_handed_grip", clip.get("two_handed_grip"))
    if two_h is not None and aim_r is not None and aim_r.length > 1e-5:
        hl = hr - aim_r.normalized() * float(two_h)
        aim_l = aim_r.copy()
    else:
        hl = Vector(key["hand_l"]) if "hand_l" in key else (Vector(def_hl) if def_hl else Vector((-0.32, 0.14, 1.08)))
        aim_l = Vector(key["aim_l"]) if "aim_l" in key else (Vector(clip["default_aim_l"]) if clip.get("default_aim_l") else None)
    return hr, hl, aim_r, aim_l


def bake_ik_clip(rig: bpy.types.Object, bm: dict, rest_info: dict, clip: dict, fps: int):
    """Bake a `"poses"` or `"cycle"` clip using 2-bone IK + weapon tracking + level feet."""
    reset_pose(rig)
    level_feet = bool(clip.get("level_feet", True))
    keys = clip["keys"]
    has_aim_r = any("aim_r" in k for k in keys) or bool(clip.get("default_aim_r"))
    has_aim_l = (
        any("aim_l" in k or "two_handed_grip" in k for k in keys)
        or clip.get("two_handed_grip") is not None
        or bool(clip.get("default_aim_l"))
    )

    t_names = ["handR", "handL", "poleR", "poleL", "footR", "footL", "kneeR", "kneeL"]
    if has_aim_r:
        t_names.append("aimR")
    if has_aim_l:
        t_names.append("aimL")
    if level_feet:
        t_names.extend(["soleR", "soleL", "toeR", "toeL"])
    targets = {n: _make_empty(n) for n in t_names}

    user_clip_poles = clip.get("elbow_pole") or {}

    # First pass: compute spine/pelvis poses & IK target positions for every key (before constraints)
    chest_rest = rest_info["chest_rest"]
    poses = {}
    reach_warnings = []
    for key in keys:
        f = int(key["f"])
        _apply_spine_and_pelvis(rig, bm, key)
        chest_now = rig.matrix_world @ rig.pose.bones[bm["spine_03"]].matrix
        carry = chest_now @ chest_rest.inverted()

        hr_c, hl_c, aim_r_c, aim_l_c = _resolve_hands(key, rest_info, clip)
        # Apply chest carry if `carry_hands` is true (default False for absolute character-space authoring,
        # or True when specified so torso twist carries weapon cleanly!)
        carry_hands = bool(key.get("carry_hands", clip.get("carry_hands", False)))
        if carry_hands:
            hr_w = carry @ char_to_world(hr_c)
            hl_w = carry @ char_to_world(hl_c)
            aim_r_w = (carry.to_3x3() @ char_to_world(aim_r_c)).normalized() if aim_r_c is not None else None
            aim_l_w = (carry.to_3x3() @ char_to_world(aim_l_c)).normalized() if aim_l_c is not None else None
        else:
            hr_w = char_to_world(hr_c)
            hl_w = char_to_world(hl_c)
            aim_r_w = char_to_world(aim_r_c).normalized() if aim_r_c is not None else None
            aim_l_w = char_to_world(aim_l_c).normalized() if aim_l_c is not None else None

        # Soft reach clamp against live posed shoulder (biases cross-body over-reach forward around chest)
        soft_clamp = bool(clip.get("clamp_arm_reach", True))
        clamped_w = {"R": hr_w, "L": hl_w}
        for side, s in (("R", "r"), ("L", "l")):
            sh_now = rig.matrix_world @ rig.pose.bones[bm[f"upper_arm_{s}"]].head
            reach = rest_info["arms"][side]["reach"]
            dist = (clamped_w[side] - sh_now).length
            if dist > reach + 0.08:
                reach_warnings.append(f"f{f} {side}: {dist:.2f}m > reach {reach:.2f}m")
            if soft_clamp:
                sh_c = (-sh_now.x, -sh_now.y, sh_now.z)
                tgt_w = clamped_w[side]
                tgt_c = (-tgt_w.x, -tgt_w.y, tgt_w.z)
                hand_c_clamped = clamp_arm_hand_char(side, sh_c, tgt_c, reach)
                clamped_w[side] = char_to_world(hand_c_clamped)
        hr_w, hl_w = clamped_w["R"], clamped_w["L"]

        _key_loc(targets["handR"], hr_w, f)
        _key_loc(targets["handL"], hl_w, f)
        if has_aim_r:
            _key_loc(targets["aimR"], hr_w + (aim_r_w if aim_r_w is not None else Vector((0.0, -1.0, 0.0))), f)
        if has_aim_l:
            _key_loc(targets["aimL"], hl_w + (aim_l_w if aim_l_w is not None else Vector((0.0, -1.0, 0.0))), f)

        elbows = key.get("elbow") or {}
        steps = key.get("step") or {}
        toes = key.get("toes") or {}
        is_2h = key.get("two_handed_grip", clip.get("two_handed_grip")) is not None
        for side in ("R", "L"):
            hand_c = hr_c if side == "R" else hl_c
            pole_c, use_carry = resolve_arm_pole_char(
                side,
                (hand_c.x, hand_c.y, hand_c.z),
                elbows=elbows,
                clip_poles=user_clip_poles,
                two_handed=is_2h,
            )
            pole_w = (carry @ char_to_world(pole_c)) if use_carry else char_to_world(pole_c)
            _key_loc(targets["pole" + side], pole_w, f)

            st = rest_info["feet"][side]
            ankle = st["ankle"].copy()
            foot_q = st["foot_q"].copy()
            toe_deg = float(toes.get(side, 0.0))
            if abs(toe_deg) > 1e-3 and level_feet:
                lift_q = Quaternion(st["across"], math.radians(toe_deg))
                ankle = st["ball"] + lift_q @ (ankle - st["ball"])
                foot_q = lift_q @ foot_q
            step_v = steps.get(side, (0.0, 0.0, 0.0))
            ankle = ankle + char_to_world(step_v)
            _key_loc(targets["foot" + side], ankle, f)
            if level_feet:
                _key_rot(targets["sole" + side], foot_q, f)
                _key_rot(targets["toe" + side], st["toe_q"], f)
            _key_loc(targets["knee" + side], ankle + char_to_world((0.0, 0.9, 0.45)), f)

        poses[f] = {pb.name: pb.matrix_basis.copy() for pb in rig.pose.bones}

    # Insert FK spine/pelvis/head keyframes
    rig.animation_data_clear()
    for f, pose in poses.items():
        for pb in rig.pose.bones:
            pb.matrix_basis = pose[pb.name]
            pb.keyframe_insert("location", frame=f)
            pb.keyframe_insert("rotation_quaternion", frame=f)

    # Apply per-key easing across all target & rig curves (Blender 5.1 channelbag safe!)
    ease_modes = {int(k["f"]): EASES.get(k.get("ease", "smooth"), EASES["smooth"]) for k in keys}
    for obj in [*targets.values(), rig]:
        ad = obj.animation_data
        if not ad or not ad.action:
            continue
        for fc in action_fcurves(ad.action):
            for kp in fc.keyframe_points:
                kp.interpolation, kp.easing = ease_modes.get(round(kp.co.x), EASES["smooth"])

    # Attach IK & tracking constraints, self-verifying every pole_angle at frame 0!
    bpy.context.scene.frame_set(0)
    bpy.context.view_layer.update()
    for side, s in (("R", "r"), ("L", "l")):
        ik_a = rig.pose.bones[bm[f"lower_arm_{s}"]].constraints.new("IK")
        ik_a.target = targets["hand" + side]
        ik_a.chain_count = 2
        ik_a.pole_target = targets["pole" + side]
        _verify_pole_angle(rig, bm[f"upper_arm_{s}"], bm[f"lower_arm_{s}"], ik_a, targets["hand" + side], targets["pole" + side])

        ik_l = rig.pose.bones[bm[f"shin_{s}"]].constraints.new("IK")
        ik_l.target = targets["foot" + side]
        ik_l.chain_count = 2
        ik_l.pole_target = targets["knee" + side]
        _verify_pole_angle(rig, bm[f"thigh_{s}"], bm[f"shin_{s}"], ik_l, targets["foot" + side], targets["knee" + side])

    if has_aim_r:
        tr = rig.pose.bones[bm["hand_r"]].constraints.new("DAMPED_TRACK")
        tr.target = targets["aimR"]
        tr.track_axis = "TRACK_Z"
    if has_aim_l:
        tl = rig.pose.bones[bm["hand_l"]].constraints.new("DAMPED_TRACK")
        tl.target = targets["aimL"]
        tl.track_axis = "TRACK_Z"
    if level_feet:
        for side, s in (("R", "r"), ("L", "l")):
            cf = rig.pose.bones[bm[f"foot_{s}"]].constraints.new("COPY_ROTATION")
            cf.target = targets["sole" + side]
            ct = rig.pose.bones[bm[f"toe_{s}"]].constraints.new("COPY_ROTATION")
            ct.target = targets["toe" + side]

    # Bake full visual pose into a clean standalone Action
    last = int(clip["frames"])
    bpy.context.scene.frame_start = 0
    bpy.context.scene.frame_end = last
    bpy.context.view_layer.objects.active = rig
    for obj in bpy.context.view_layer.objects:
        obj.select_set(obj == rig)
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.nla.bake(
        frame_start=0,
        frame_end=last,
        only_selected=False,
        visual_keying=True,
        clear_constraints=False,
        use_current_action=False,
        bake_types={"POSE"},
    )
    bpy.ops.object.mode_set(mode="OBJECT")
    baked = rig.animation_data.action
    baked.name = clip["name"]
    baked.use_fake_user = True

    _remove_constraints(rig)
    for obj in targets.values():
        bpy.data.objects.remove(obj, do_unlink=True)

    _postprocess_baked_action(rig, bm, baked, clip)
    qa_samples = sample_clip_qa(rig, bm, baked, last)
    cf = measure_contact_fraction(rig, bm["hand_r"], baked)
    rep = {
        "name": clip["name"],
        "kind": clip["kind"],
        "frames": last,
        "loop": bool(clip.get("loop", False)),
        "root_motion": clip.get("root_motion", "in_place"),
        "duration_s": round(last / fps, 3),
        "contact_fraction": round(cf, 3),
        "reach_warnings": reach_warnings,
        "qa_samples": qa_samples,
    }
    return baked, rep


def bake_additive_clip(rig: bpy.types.Object, bm: dict, clip: dict, fps: int):
    """Bake an additive posture/mood layer as pure rest-relative bone deltas (zero IK)."""
    reset_pose(rig)
    rig.animation_data_clear()
    rig.animation_data_create()
    act = bpy.data.actions.new(clip["name"])
    act.use_fake_user = True
    rig.animation_data.action = act

    last = int(clip["frames"])
    spine_bend = float(clip.get("spine_bend", 0.0))
    spine_lean = float(clip.get("spine_lean", 0.0))
    head_pitch = float(clip.get("head_pitch", 0.0))
    head_yaw = float(clip.get("head_yaw", 0.0))
    shoulder_drop = float(clip.get("shoulder_drop", 0.0))
    shoulder_roll = float(clip.get("shoulder_roll", 0.0))
    arm_spread = float(clip.get("arm_spread", 0.0))
    hip_drop = float(clip.get("hip_drop", 0.0))
    breath_amp = float(clip.get("breath_amp", 2.0))
    breath_cycles = float(clip.get("breath_cycles", 1.0))
    tremor_amp = float(clip.get("tremor_amp", 0.0))

    spine_names = [bm["spine_01"], bm["spine_02"], bm["spine_03"]]
    pelvis = rig.pose.bones[bm["pelvis"]]
    neck = rig.pose.bones.get(bm["neck"])
    head = rig.pose.bones.get(bm["head"])

    for f in range(last + 1):
        phase = f / max(last, 1)
        breath = math.sin(2.0 * math.pi * breath_cycles * phase)
        tremor = math.sin(2.0 * math.pi * 6.0 * phase) * tremor_amp if tremor_amp > 0.0 else 0.0

        # Subtle pelvis drop delta (in pelvis local +Y = up, so -hip_drop lowers hips)
        if abs(hip_drop) > 1e-5 or abs(breath_amp) > 1e-5:
            pelvis.location = Vector((0.0, -hip_drop + breath * 0.004 * breath_amp, 0.0))
            pelvis.keyframe_insert("location", frame=f)

        # Spine bend + breathing heave + optional aggressive tremor
        cur_bend = spine_bend + breath * breath_amp
        share = 1.0 / len(spine_names)
        for name in spine_names:
            pb = rig.pose.bones[name]
            pb.rotation_quaternion = Euler((
                math.radians(cur_bend * share),
                math.radians(tremor * 0.5),
                math.radians(spine_lean * share),
            )).to_quaternion()
            pb.keyframe_insert("rotation_quaternion", frame=f)

        # Head pitch/yaw counter/droop
        if neck:
            neck.rotation_quaternion = Euler((math.radians(head_pitch * 0.35), math.radians(-head_yaw * 0.35), 0.0)).to_quaternion()
            neck.keyframe_insert("rotation_quaternion", frame=f)
        if head:
            head.rotation_quaternion = Euler((
                math.radians(head_pitch * 0.65 - breath * breath_amp * 0.3),
                math.radians(-head_yaw * 0.65 - tremor),
                0.0,
            )).to_quaternion()
            head.keyframe_insert("rotation_quaternion", frame=f)

        # Shoulders & upper arms
        for s, sign in (("l", 1.0), ("r", -1.0)):
            cl = rig.pose.bones.get(bm[f"clavicle_{s}"])
            if cl:
                cl.rotation_quaternion = Euler((
                    math.radians(shoulder_roll + breath * breath_amp * 0.35),
                    0.0,
                    math.radians(-sign * (shoulder_drop + breath * breath_amp * 0.45)),
                )).to_quaternion()
                cl.keyframe_insert("rotation_quaternion", frame=f)
            ua = rig.pose.bones.get(bm[f"upper_arm_{s}"])
            if ua and abs(arm_spread) > 1e-4:
                ua.rotation_quaternion = Euler((
                    0.0,
                    0.0,
                    math.radians(sign * arm_spread),
                )).to_quaternion()
                ua.keyframe_insert("rotation_quaternion", frame=f)

    rep = {
        "name": clip["name"],
        "kind": "additive",
        "frames": last,
        "loop": bool(clip.get("loop", True)),
        "duration_s": round(last / fps, 3),
        "contact_fraction": None,
        "reach_warnings": [],
    }
    return act, rep


def _eval_time_warp(u: float, curve) -> float:
    u = max(0.0, min(1.0, float(u)))
    if not curve or len(curve) < 2:
        return u
    pts = sorted([(float(p[0]), float(p[1])) for p in curve], key=lambda x: x[0])
    if u <= pts[0][0]:
        return max(0.0, min(1.0, pts[0][1]))
    for i in range(1, len(pts)):
        x0, y0 = pts[i - 1]
        x1, y1 = pts[i]
        if u <= x1:
            t = (u - x0) / max(x1 - x0, 1e-6)
            return max(0.0, min(1.0, y0 + (y1 - y0) * t))
    return max(0.0, min(1.0, pts[-1][1]))


def _apply_loop_crossfade(frames_data: list[dict], blend_frames: int) -> None:
    """Spherical-linearly crossfade the final `blend_frames` toward frame 0 for seamless looping."""
    n = len(frames_data)
    k = min(max(0, int(blend_frames)), max(0, n // 2))
    if k <= 0 or n < 3:
        return
    f0 = frames_data[0]
    for i in range(1, k + 1):
        idx = n - 1 - k + i
        w = i / float(k)
        w = w * w * (3.0 - 2.0 * w)
        fd = frames_data[idx]
        for bname, q0 in f0["rot"].items():
            if bname in fd["rot"]:
                fd["rot"][bname] = fd["rot"][bname].slerp(q0, w)
        for bname, l0 in f0["loc"].items():
            if bname in fd["loc"]:
                fd["loc"][bname] = fd["loc"][bname].lerp(l0, w)


def bake_retarget_clip(rig: bpy.types.Object, bm: dict, rest_info: dict, clip: dict, fps: int):
    """Import an external .glb/.bvh/.fbx clip and retarget its motion onto `rig`."""
    src_path = clip["source"]
    if not os.path.isfile(src_path):
        raise FileNotFoundError(f"retarget source not found: {src_path}")

    before_objs = set(bpy.data.objects)
    before_acts = set(bpy.data.actions)
    ext = os.path.splitext(src_path)[1].lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=src_path, bone_heuristic="BLENDER")
    elif ext == ".bvh":
        bpy.ops.import_anim.bvh(filepath=src_path)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=src_path)
    else:
        raise ValueError(f"unsupported retarget source format {ext!r}; expected .glb, .gltf, .bvh, or .fbx")

    new_objs = [o for o in bpy.data.objects if o not in before_objs]
    new_acts = [a for a in bpy.data.actions if a not in before_acts]
    src_arms = [o for o in new_objs if o.type == "ARMATURE"]
    if not src_arms:
        raise ValueError(f"retarget source {src_path!r} contains no ARMATURE")
    src_rig = src_arms[0]
    for pb in src_rig.pose.bones:
        pb.rotation_mode = "QUATERNION"

    req_act = clip.get("action")
    src_act = None
    if req_act:
        for a in new_acts:
            if a.name == req_act:
                src_act = a
                break
        if src_act is None:
            raise ValueError(f"retarget action {req_act!r} not found in {src_path!r}; available: {[a.name for a in new_acts]}")
    elif src_rig.animation_data and src_rig.animation_data.action:
        src_act = src_rig.animation_data.action
    elif new_acts:
        src_act = new_acts[0]
    else:
        raise ValueError(f"retarget source {src_path!r} contains no animation actions")

    # Resolve source bone -> target bone pairs
    src_map = clip.get("resolved_source_map") or {}
    pairs: list[tuple[str, str]] = []
    for sb_name, canonical in src_map.items():
        tb_name = bm.get(canonical, canonical)
        if sb_name in src_rig.pose.bones and tb_name in rig.pose.bones:
            pairs.append((sb_name, tb_name))
    if not pairs:
        for sb in src_rig.pose.bones:
            if sb.name in rig.pose.bones:
                pairs.append((sb.name, sb.name))

    # Capture rest-pose world-space rotation deltas between source and target bones
    reset_pose(rig)
    reset_pose(src_rig)
    rest_delta: dict[str, tuple[Quaternion, Quaternion]] = {}
    for sb_name, tb_name in pairs:
        s_rest = (src_rig.matrix_world @ src_rig.data.bones[sb_name].matrix_local).to_quaternion()
        t_rest = (rig.matrix_world @ rig.data.bones[tb_name].matrix_local).to_quaternion()
        rest_delta[tb_name] = (s_rest, t_rest)

    src_rig.animation_data_create()
    src_rig.animation_data.action = src_act
    a_start, a_end = src_act.frame_range
    s_start = float(clip.get("start_frame", a_start))
    s_end = float(clip.get("end_frame", a_end))
    if s_end <= s_start:
        s_end = s_start + 1.0

    last = int(clip["frames"])
    speed_curve = clip.get("speed_curve")
    scene = bpy.context.scene
    pelvis_tb = bm.get("pelvis", "pelvis")
    pelvis_sb = next((sb for sb, tb in pairs if tb == pelvis_tb), None)
    src_pelvis_rest = (src_rig.matrix_world @ src_rig.data.bones[pelvis_sb].matrix_local).to_translation() if pelvis_sb else Vector()
    tgt_pelvis_rest_inv = (rig.matrix_world @ rig.data.bones[pelvis_tb].matrix_local).to_3x3().inverted() if pelvis_tb in rig.data.bones else Matrix.Identity(3)

    sampled: list[dict] = []
    for f in range(last + 1):
        u = f / max(last, 1)
        u_w = _eval_time_warp(u, speed_curve)
        sf = s_start + (s_end - s_start) * u_w
        scene.frame_set(int(sf), subframe=sf - int(sf))
        bpy.context.view_layer.update()
        rot_d: dict[str, Quaternion] = {}
        loc_d: dict[str, Vector] = {}
        for sb_name, tb_name in pairs:
            s_rest, t_rest = rest_delta[tb_name]
            q_s_local = src_rig.pose.bones[sb_name].matrix_basis.to_quaternion()
            # Conjugate source local delta into world, then into target bone local frame
            q_world_delta = s_rest @ q_s_local @ s_rest.inverted()
            q_t_local = t_rest.inverted() @ q_world_delta @ t_rest
            rot_d[tb_name] = q_t_local
        if pelvis_sb and pelvis_tb in rig.pose.bones:
            s_cur = (src_rig.matrix_world @ src_rig.pose.bones[pelvis_sb].matrix).to_translation()
            delta_w = s_cur - src_pelvis_rest
            loc_d[pelvis_tb] = tgt_pelvis_rest_inv @ delta_w
        sampled.append({"rot": rot_d, "loc": loc_d})

    if clip.get("loop") and clip.get("loop_blend_frames", 0) > 0:
        _apply_loop_crossfade(sampled, int(clip["loop_blend_frames"]))

    # Write baked action onto target rig
    reset_pose(rig)
    rig.animation_data_clear()
    rig.animation_data_create()
    act = bpy.data.actions.new(clip["name"])
    act.use_fake_user = True
    rig.animation_data.action = act

    for f, fd in enumerate(sampled):
        for bname, q in fd["rot"].items():
            pb = rig.pose.bones[bname]
            pb.rotation_quaternion = q
            pb.keyframe_insert("rotation_quaternion", frame=f)
        for bname, loc in fd["loc"].items():
            pb = rig.pose.bones[bname]
            pb.location = loc
            pb.keyframe_insert("location", frame=f)

    # Cleanup temporary source objects and actions
    for o in new_objs:
        if o.name in bpy.data.objects:
            bpy.data.objects.remove(o, do_unlink=True)
    for a in new_acts:
        if a.name in bpy.data.actions:
            bpy.data.actions.remove(a)

    _postprocess_baked_action(rig, bm, act, clip)
    qa_samples = sample_clip_qa(rig, bm, act, last)
    cf = measure_contact_fraction(rig, bm["hand_r"], act) if bm["hand_r"] in rig.pose.bones else 0.0
    rep = {
        "name": clip["name"],
        "kind": "retarget",
        "frames": last,
        "loop": bool(clip.get("loop", False)),
        "root_motion": clip.get("root_motion", "in_place"),
        "duration_s": round(last / fps, 3),
        "contact_fraction": round(cf, 3),
        "mapped_bones": len(pairs),
        "reach_warnings": [],
        "qa_samples": qa_samples,
    }
    return act, rep


def bake_compose_clip(
    rig: bpy.types.Object,
    bm: dict,
    rest_info: dict,
    clip: dict,
    actions_by_name: dict[str, bpy.types.Action],
    fps: int,
):
    """Compose a clip by blending masked override or additive layers onto a base clip."""
    base_act = actions_by_name[clip["base"]]
    last = int(clip["frames"])
    scene = bpy.context.scene
    all_bones = [pb.name for pb in rig.pose.bones]

    def _sample_action(action: bpy.types.Action) -> list[dict]:
        reset_pose(rig)
        rig.animation_data_create()
        rig.animation_data.action = action
        a_start, a_end = action.frame_range
        span = max(a_end - a_start, 0.0)
        out = []
        for f in range(last + 1):
            u = f / max(last, 1)
            sf = a_start + span * u
            scene.frame_set(int(sf), subframe=sf - int(sf))
            bpy.context.view_layer.update()
            out.append({
                "rot": {b: rig.pose.bones[b].rotation_quaternion.copy() for b in all_bones},
                "loc": {b: rig.pose.bones[b].location.copy() for b in all_bones},
            })
        return out

    composed = _sample_action(base_act)
    ident_q = Quaternion((1.0, 0.0, 0.0, 0.0))

    for lyr in clip["layers"]:
        l_act = actions_by_name[lyr["clip"]]
        l_samples = _sample_action(l_act)
        mask_bones = {bm.get(b, b) for b in lyr["bones"]}
        weight = float(lyr["weight"])
        mode = lyr["mode"]
        for f in range(last + 1):
            for b in mask_bones:
                if b not in composed[f]["rot"]:
                    continue
                q_base = composed[f]["rot"][b]
                q_lyr = l_samples[f]["rot"][b]
                if mode == "additive":
                    q_delta = ident_q.slerp(q_lyr, weight)
                    composed[f]["rot"][b] = q_base @ q_delta
                    composed[f]["loc"][b] = composed[f]["loc"][b] + l_samples[f]["loc"][b] * weight
                else:
                    composed[f]["rot"][b] = q_base.slerp(q_lyr, weight)
                    composed[f]["loc"][b] = composed[f]["loc"][b].lerp(l_samples[f]["loc"][b], weight)

    if clip.get("loop") and clip.get("loop_blend_frames", 0) > 0:
        _apply_loop_crossfade(composed, int(clip["loop_blend_frames"]))

    reset_pose(rig)
    rig.animation_data_clear()
    rig.animation_data_create()
    act = bpy.data.actions.new(clip["name"])
    act.use_fake_user = True
    rig.animation_data.action = act

    for f, fd in enumerate(composed):
        for b in all_bones:
            pb = rig.pose.bones[b]
            pb.rotation_quaternion = fd["rot"][b]
            pb.keyframe_insert("rotation_quaternion", frame=f)
            if b in (bm.get("root", "root"), bm.get("pelvis", "pelvis")):
                pb.location = fd["loc"][b]
                pb.keyframe_insert("location", frame=f)

    _postprocess_baked_action(rig, bm, act, clip)
    qa_samples = sample_clip_qa(rig, bm, act, last)
    cf = measure_contact_fraction(rig, bm["hand_r"], act) if bm["hand_r"] in rig.pose.bones else 0.0
    rep = {
        "name": clip["name"],
        "kind": "compose",
        "frames": last,
        "loop": bool(clip.get("loop", False)),
        "root_motion": clip.get("root_motion", "in_place"),
        "duration_s": round(last / fps, 3),
        "contact_fraction": round(cf, 3),
        "reach_warnings": [],
        "qa_samples": qa_samples,
    }
    return act, rep


def measure_contact_fraction(rig: bpy.types.Object, hand_bone: str, action: bpy.types.Action, samples: int = 120) -> float:
    rig.animation_data_create()
    rig.animation_data.action = action
    start, end = action.frame_range
    if end <= start:
        return 0.0
    scene = bpy.context.scene
    prev, best, best_at = None, -1.0, 0.0
    for i in range(samples + 1):
        t = start + (end - start) * i / samples
        scene.frame_set(int(t), subframe=t - int(t))
        pos = (rig.matrix_world @ rig.pose.bones[hand_bone].head).copy()
        if prev is not None:
            spd = (pos - prev).length
            if spd > best:
                best, best_at = spd, (t - start) / (end - start)
        prev = pos
    return best_at


def attach_preview_armor(rig: bpy.types.Object, armor_paths: list[str]) -> list[bpy.types.Object]:
    """Import pre-skinned armor .glb meshes and bind their Armature modifier to `rig`."""
    attached = []
    for path in armor_paths:
        if not os.path.isfile(path):
            continue
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=path, bone_heuristic="BLENDER")
        imported = [o for o in bpy.data.objects if o not in before]
        for o in imported:
            if o.type == "MESH":
                o.parent = rig
                o.matrix_parent_inverse = rig.matrix_world.inverted()
                for m in list(o.modifiers):
                    if m.type == "ARMATURE":
                        o.modifiers.remove(m)
                mod = o.modifiers.new("Armature", "ARMATURE")
                mod.object = rig
                attached.append(o)
        for o in imported:
            if o.type != "MESH" and o.name in bpy.data.objects:
                bpy.data.objects.remove(o, do_unlink=True)
    return attached


def attach_preview_props(rig: bpy.types.Object, bm: dict, props: list[dict]) -> list[bpy.types.Object]:
    """Import prop .glb meshes (weapons, shields) and bone-parent them cleanly to socket bones."""
    attached = []
    reset_pose(rig)
    for spec in props:
        path = spec["path"]
        if not os.path.isfile(path):
            continue
        bone_key = spec.get("bone", "socket_hand_r")
        bone_name = bm.get(bone_key, bone_key)
        if bone_name not in rig.data.bones:
            continue
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=path, bone_heuristic="BLENDER")
        imported = [o for o in bpy.data.objects if o not in before]
        meshes = [o for o in imported if o.type == "MESH"]
        # Join multi-part prop meshes cleanly so one rigid transform drives the prop
        if len(meshes) > 1:
            bpy.ops.object.select_all(action="DESELECT")
            for m in meshes:
                m.select_set(True)
            bpy.context.view_layer.objects.active = meshes[0]
            bpy.ops.object.join()
            meshes = [bpy.context.view_layer.objects.active]
        for o in imported:
            if o not in meshes and o.name in bpy.data.objects:
                bpy.data.objects.remove(o, do_unlink=True)
        if not meshes:
            continue
        obj = meshes[0]
        # Reset object world matrix, then apply Blender-Z-up -> bone-+Y alignment (-90° X) plus user offset/rot
        obj.parent = rig
        obj.parent_type = "BONE"
        obj.parent_bone = bone_name
        # In Blender BONE parenting, origin sits at the bone's TAIL by default; shift back by -bone.length along Y to sit at HEAD (palm)!
        bone_len = rig.data.bones[bone_name].length
        off = Vector(spec.get("offset", (0.0, 0.0, 0.0)))
        rot_deg = spec.get("rot_deg", (0.0, 0.0, 0.0))
        scale = float(spec.get("scale", 1.0))
        # Align prop +Z (blade up) to bone +Y (head->tail): rotate -90 deg around X
        base_rot = Euler((math.radians(-90.0), 0.0, 0.0)).to_matrix().to_4x4()
        user_rot = Euler([math.radians(a) for a in rot_deg]).to_matrix().to_4x4()
        local_m = (
            Matrix.Translation(Vector((0.0, -bone_len, 0.0)) + off)
            @ base_rot
            @ user_rot
            @ Matrix.Scale(scale, 4)
        )
        obj.matrix_parent_inverse = Matrix.Identity(4)
        obj.matrix_basis = local_m
        attached.append(obj)
    return attached


def export_animated(path: str, objects: list[bpy.types.Object]) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        if obj.name in bpy.data.objects:
            obj.select_set(True)
    with job_utils.long_path_isdir():
        bpy.ops.export_scene.gltf(
            filepath=os.path.normpath(path),
            export_format="GLB",
            use_selection=True,
            export_animations=True,
            export_animation_mode="ACTIONS",
            export_force_sampling=True,
            export_frame_step=1,
            export_skins=True,
            export_morph=False,
            export_yup=True,
            export_apply=False,
        )


VIEW_DIRS = {
    "3/4": Vector((-0.58, 0.78, -0.22)),
    "side": Vector((-1.0, 0.0, -0.10)),
    "front": Vector((0.0, 1.0, -0.10)),
}


def render_strips(
    rig: bpy.types.Object,
    bm: dict,
    meshes: list[bpy.types.Object],
    actions: list[bpy.types.Action],
    reports: list[dict],
    out_dir: str,
    fps: int,
    n_frames: int,
    size: int,
    views: list[str] | None = None,
) -> None:
    """Render N evenly spaced workbench frames per clip across requested views + 2D arc projections."""
    from bpy_extras.object_utils import world_to_camera_view

    req_views = [v for v in (views or ["3/4"]) if v in VIEW_DIRS] or ["3/4"]
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = scene.render.resolution_y = size
    world = bpy.data.worlds.new("AnimWorld")
    scene.world = world
    job_utils.style(scene, world, "shaded")

    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=1.25, depth=0.02, location=(0.0, 0.0, -0.01))
    floor = bpy.context.active_object
    fmat = bpy.data.materials.new("Ground")
    fmat.diffuse_color = (0.24, 0.26, 0.29, 1.0)
    floor.data.materials.append(fmat)

    centre = Vector((0.0, -0.05, 1.08))
    extent = 2.65
    cam = job_utils.camera(extent)

    rig.animation_data_create()
    for act, rep in zip(actions, reports):
        reset_pose(rig)
        rig.animation_data_create()
        rig.animation_data.action = act
        last = max(1, int(rep["frames"]))
        span = last - 1 if rep.get("loop") and last > n_frames else last
        sample_frames = [round(span * i / max(1, n_frames - 1)) for i in range(n_frames)]
        hand_pts = (rep.get("qa_samples") or {}).get("hand_r_pos") or []
        arc_uv: dict[str, list[list[float]]] = {}
        extra_views: dict[str, list[dict]] = {}

        for v_idx, vname in enumerate(req_views):
            job_utils.aim(cam, centre, VIEW_DIRS[vname], extent)
            bpy.context.view_layer.update()
            if hand_pts:
                uvs = []
                for p in hand_pts:
                    co = world_to_camera_view(scene, cam, Vector(p))
                    uvs.append([round(float(co.x), 4), round(float(1.0 - co.y), 4)])
                arc_uv[vname] = uvs

            strip = []
            vsuf = "" if v_idx == 0 else f"_{vname.replace('/', '')}"
            for idx, fr in enumerate(sample_frames):
                scene.frame_set(fr)
                bpy.context.view_layer.update()
                rel = f"renders/{rep['name']}{vsuf}_f{idx:02d}.png"
                scene.render.filepath = os.path.join(out_dir, rel)
                bpy.ops.render.render(write_still=True)
                strip.append({"frame": fr, "time_s": round(fr / fps, 3), "file": rel, "view": vname})
            if v_idx == 0:
                rep["strip_frames"] = strip
            else:
                extra_views[vname] = strip

        if arc_uv:
            rep["arc_uv"] = arc_uv
        if extra_views:
            rep["extra_views"] = extra_views

    bpy.data.objects.remove(floor, do_unlink=True)


def render_still(
    rig: bpy.types.Object,
    meshes: list[bpy.types.Object],
    action: bpy.types.Action,
    out_dir: str,
    frame: int,
    size: int = 1024,
) -> str:
    """Render a high-res EEVEE + AgX studio still of `frame` of `action` to `pose.png`."""
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = scene.render.resolution_y = size
    world = bpy.data.worlds.new("PoseWorld")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.28, 0.30, 0.35, 1.0)
        bg.inputs[1].default_value = 0.85
    scene.view_settings.view_transform = "AgX"

    reset_pose(rig)
    rig.animation_data_create()
    rig.animation_data.action = action
    scene.frame_set(frame)
    bpy.context.view_layer.update()

    # Evaluate deformed bounds for clean framing
    deps = bpy.context.evaluated_depsgraph_get()
    pts = []
    for obj in meshes:
        ev = obj.evaluated_get(deps)
        for corner in ev.bound_box:
            pts.append(ev.matrix_world @ Vector(corner))
    if pts:
        lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
        hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
        centre = (lo + hi) * 0.5
        span = max(hi - lo) * 1.18
    else:
        centre, span = Vector((0.0, 0.0, 1.0)), 2.4

    cam = job_utils.camera(span)
    job_utils._setup_studio_lights(centre, max(span, 0.5))
    job_utils.aim(cam, centre, Vector((0.48, 0.82, -0.18)), span)

    out_path = os.path.join(out_dir, "pose.png")
    scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    return "pose.png"


if __name__ == "__main__":
    main()
