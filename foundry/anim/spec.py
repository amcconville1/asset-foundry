"""Animation bundle spec validation and biomechanical procedural motion generators.

All coordinates in clip specs use intuitive character space `[right, forward, up]` in metres.
Supports four clip kinds:
- `poses`: explicit keyframes with IK/FK solving and curve easing.
- `cycle`: dense 16-phase biomechanical Walk/Jog/Sprint gait generator with inertia-lagged weapon carry.
- `swing`: dense per-frame circular/spherical weapon-arc generator with hip-lead, torso-whip,
           wrist blade-lag/snap, and damped follow-through settle.
- `additive`: pure rest-relative bone deltas for posture/mood layers.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

VALID_EASES = {"linear", "smooth", "in", "out"}
VALID_KINDS = {"poses", "cycle", "swing", "additive"}

DEFAULT_BONE_MAP: dict[str, str] = {
    "root": "root",
    "pelvis": "pelvis",
    "spine_01": "spine_01",
    "spine_02": "spine_02",
    "spine_03": "spine_03",
    "neck": "neck",
    "head": "head",
    "clavicle_l": "clavicle_l",
    "upper_arm_l": "upper_arm_l",
    "lower_arm_l": "lower_arm_l",
    "hand_l": "hand_l",
    "clavicle_r": "clavicle_r",
    "upper_arm_r": "upper_arm_r",
    "lower_arm_r": "lower_arm_r",
    "hand_r": "hand_r",
    "thigh_l": "thigh_l",
    "shin_l": "shin_l",
    "foot_l": "foot_l",
    "toe_l": "toe_l",
    "thigh_r": "thigh_r",
    "shin_r": "shin_r",
    "foot_r": "foot_r",
    "toe_r": "toe_r",
    "socket_hand_r": "socket_hand_r",
    "socket_hand_l": "socket_hand_l",
    "socket_forearm_l": "socket_forearm_l",
    "socket_back": "socket_back",
    "socket_hip_l": "socket_hip_l",
    "socket_hip_r": "socket_hip_r",
}


def _smootherstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _lerp3(a: list[float], b: list[float], t: float) -> list[float]:
    return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]


def _norm3(v: list[float]) -> list[float]:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n < 1e-6:
        return [0.0, 1.0, 0.0]
    return [v[0] / n, v[1] / n, v[2] / n]


def _rot_vec(v: list[float], roll_deg: float, pitch_deg: float, yaw_deg: float) -> list[float]:
    """Rotate character-space vector [r, f, u] by roll (about forward), pitch (about right), yaw (about up)."""
    x, y, z = v
    # Roll around forward (+Y)
    if abs(roll_deg) > 1e-5:
        cr, sr = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
        x, z = x * cr - z * sr, x * sr + z * cr
    # Pitch around right (+X): positive pitches forward (+Y) up (+Z)
    if abs(pitch_deg) > 1e-5:
        cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
        y, z = y * cp - z * sp, y * sp + z * cp
    # Yaw around up (+Z): positive turns forward (+Y) right (+X)
    if abs(yaw_deg) > 1e-5:
        cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        x, y = x * cy + y * sy, -x * sy + y * cy
    return [x, y, z]


def _gait_foot(phase: float, stride: float, lift: float, stance_duty: float) -> tuple[float, float, float]:
    """Asymmetric biomechanical foot curve for one leg (phase in [0, 1)).

    During [0, stance_duty): foot glides smoothly backward on the ground from +stride/2 to -stride/2
    with late push-off heel lift.
    During [stance_duty, 1): foot whips briskly forward through swing with natural arc height.
    Returns `(forward_m, up_m, toe_lift_deg)`.
    """
    p = phase % 1.0
    half = stride * 0.5
    if p < stance_duty:
        u = p / stance_duty
        # Smooth ground contact travel (planted foot moves steadily back relative to hips)
        fwd = half - stride * u
        up = 0.0
        # Heel lifts cleanly during the final 35% of stance (toe-off propulsion)
        toe = _smootherstep((u - 0.65) / 0.35) * 34.0 if u > 0.65 else 0.0
        return fwd, up, toe
    u = (p - stance_duty) / (1.0 - stance_duty)
    # Brisk minimum-jerk forward swing with slightly earlier apex for athletic knee drive
    fwd = -half + stride * _smootherstep(u)
    up = math.sin(math.pi * (u ** 0.85)) * lift
    toe = (1.0 - _smootherstep(u / 0.35)) * 28.0 if u < 0.35 else 0.0
    return fwd, up, toe


def expand_cycle(clip: dict) -> list[dict]:
    """Expand a `kind: "cycle"` locomotion spec into dense, seamlessly looping biomechanical keyframes."""
    frames = int(clip["frames"])
    stride = float(clip.get("stride_length", 0.72))
    width = float(clip.get("stride_width", 0.03))
    lift = float(clip.get("lift_height", 0.16))
    stance_duty = float(clip.get("stance_duty", 0.44))
    base_drop = float(clip.get("hip_drop", 0.07))
    bob = float(clip.get("hip_bob", 0.042))
    sway = float(clip.get("hip_sway", 0.028))
    bend = float(clip.get("torso_lean", 14.0))
    twist_amp = float(clip.get("torso_twist", 14.0))
    lean_amp = float(clip.get("torso_roll", 4.5))
    pelvis_twist_amp = float(clip.get("pelvis_twist", 8.0))
    pelvis_roll_amp = float(clip.get("pelvis_roll", 4.0))
    arm_swing = float(clip.get("arm_swing", 0.28))
    carry_bob = float(clip.get("carry_bob_scale", 0.70))
    carry_sway_r = float(clip.get("carry_sway_r", 0.055 if clip.get("two_handed_grip") is not None else 0.11))
    carry_sway_l = float(clip.get("carry_sway_l", 0.065))
    carry_aim_sway = float(clip.get("carry_aim_sway_deg", 10.0))
    shoulder_bob = float(clip.get("shoulder_bob", 3.0))

    carry_r = clip.get("carry_hand_r")
    carry_aim_r = clip.get("carry_aim_r")
    carry_l = clip.get("carry_hand_l")
    carry_aim_l = clip.get("carry_aim_l")
    two_hand = clip.get("two_handed_grip")
    elbow = clip.get("elbow")

    # Dense sampling (at least 16 intervals, capped at frames so every frame is strictly increasing)
    steps = min(frames, max(12, min(16, frames)))
    keys: list[dict] = []
    for idx in range(steps + 1):
        phase = idx / steps
        f = round(frames * phase)
        if keys and f <= keys[-1]["f"]:
            continue
        ang = 2.0 * math.pi * phase
        # Left leg strikes at phase=0.0, Right leg strikes at phase=0.5
        lf_fwd, lf_up, lf_toe = _gait_foot(phase, stride, lift, stance_duty)
        rf_fwd, rf_up, rf_toe = _gait_foot(phase + 0.5, stride, lift, stance_duty)

        # Double-frequency hip vertical bounce: dips right after heel-strike (weight absorption), rises mid-stance
        vert_bob = -math.sin(2.0 * ang + 0.35) * bob
        drop = base_drop - vert_bob
        # Weight shifts laterally over the grounded stance leg
        lat_shift = -math.sin(ang) * sway
        # Pelvis twists WITH stepping leg (left leg forward -> pelvis twists right +)
        p_twist = math.cos(ang) * pelvis_twist_amp
        p_roll = -math.sin(ang) * pelvis_roll_amp
        # Upper chest counter-rotates OPPOSITE pelvis, with clear organic shoulder roll over stance leg
        twist = -math.cos(ang) * (twist_amp + pelvis_twist_amp * 0.75)
        roll = math.sin(ang) * lean_amp
        # Head stabilizes smoothly forward while chest/shoulders sway underneath
        head_yaw = math.cos(ang) * (twist_amp * 0.65)
        head_pitch = -(bend * 0.55) - math.sin(2.0 * ang) * 2.0

        # Inertia-lagged weapon bob & natural shoulder-driven counter-sway
        lag_bob = -math.sin(2.0 * ang - 0.55) * bob * carry_bob
        lag_fwd_r = math.cos(ang - 0.25) * carry_sway_r
        lag_lat_r = -math.sin(ang - 0.25) * (carry_sway_r * 0.55)
        lag_fwd_l = -math.cos(ang - 0.25) * carry_sway_l
        lag_lat_l = -math.sin(ang - 0.25) * (carry_sway_l * 0.45)

        key: dict = {
            "f": f,
            "drop": round(drop, 4),
            "shift": [round(lat_shift, 4), 0.0],
            "pelvis_twist": round(p_twist, 2),
            "pelvis_roll": round(p_roll, 2),
            "bend": round(bend + math.sin(2.0 * ang) * 2.8, 2),
            "twist": round(twist, 2),
            "lean": round(roll, 2),
            "head_yaw": round(head_yaw, 2),
            "head_pitch": round(head_pitch, 2),
            "shoulder_drop": round(math.sin(2.0 * ang - 0.3) * shoulder_bob, 2),
            "step": {
                "L": [round(-width, 4), round(lf_fwd, 4), round(lf_up, 4)],
                "R": [round(width, 4), round(rf_fwd, 4), round(rf_up, 4)],
            },
            "toes": {
                "L": round(lf_toe, 1),
                "R": round(rf_toe, 1),
            },
            "ease": "linear" if steps >= 12 else "smooth",
        }
        if carry_r is not None:
            key["hand_r"] = [
                round(carry_r[0] + lag_lat_r, 4),
                round(carry_r[1] + lag_fwd_r, 4),
                round(carry_r[2] + lag_bob, 4),
            ]
        else:
            key["hand_r"] = [
                0.28,
                round(0.08 + math.cos(ang - 0.15) * arm_swing, 4),
                round(1.04 + max(0.0, math.cos(ang - 0.15)) * 0.12, 4),
            ]

        if carry_aim_r is not None:
            # Organic wrist/blade pendulum sway in rhythm with stride
            aim_wobble = _rot_vec(
                list(carry_aim_r),
                math.sin(ang - 0.35) * (carry_aim_sway * 0.6),
                math.cos(ang - 0.35) * carry_aim_sway,
                math.cos(ang - 0.25) * (carry_aim_sway * 0.7),
            )
            key["aim_r"] = [round(c, 4) for c in _norm3(aim_wobble)]

        if two_hand is not None:
            key["two_handed_grip"] = float(two_hand)
        elif carry_l is not None:
            key["hand_l"] = [
                round(carry_l[0] + lag_lat_l, 4),
                round(carry_l[1] + lag_fwd_l, 4),
                round(carry_l[2] + lag_bob * 0.85, 4),
            ]
            if carry_aim_l is not None:
                aim_lw = _rot_vec(
                    list(carry_aim_l),
                    math.sin(ang - 0.3) * 4.0,
                    math.sin(2.0 * ang - 0.4) * 3.5,
                    -math.cos(ang - 0.25) * 8.0,
                )
                key["aim_l"] = [round(c, 4) for c in _norm3(aim_lw)]
        else:
            key["hand_l"] = [
                -0.28,
                round(0.08 - math.cos(ang - 0.15) * arm_swing, 4),
                round(1.04 + max(0.0, -math.cos(ang - 0.15)) * 0.12, 4),
            ]

        if elbow:
            key["elbow"] = copy.deepcopy(elbow)
        keys.append(key)

    # Guarantee exact final frame matches frame 0 for seamless looping
    if keys[-1]["f"] != frames:
        end_k = copy.deepcopy(keys[0])
        end_k["f"] = frames
        keys.append(end_k)
    else:
        for k_name in (
            "drop", "shift", "pelvis_twist", "pelvis_roll", "bend", "twist", "lean",
            "head_yaw", "head_pitch", "shoulder_drop", "step", "toes",
            "hand_r", "hand_l", "aim_r", "aim_l",
        ):
            if k_name in keys[0]:
                keys[-1][k_name] = copy.deepcopy(keys[0][k_name])
    return keys


def _swing_progress(u: float, windup: float, contact: float, follow: float) -> tuple[float, float]:
    """Biomechanical swing progress `s` in [-0.12..1.08] and normalized angular velocity `vel` in [-1..1].

    - [0..windup]: smooth coil back from neutral guard (or ready) to `s = 0.0` (loaded windup)
    - [windup..contact]: explosive cubic whip acceleration through impact (`s = 0.0 -> 0.62`)
    - [contact..follow]: powerful follow-through sweep (`s = 0.62 -> 1.0`, slight overshoot `1.04`)
    - [follow..1.0]: smooth damped settle back toward guard
    """
    u = max(0.0, min(1.0, u))
    if u <= windup:
        t = u / max(windup, 1e-4)
        # Smooth ease into loaded coil
        return _smootherstep(t), 0.0
    if u <= contact:
        t = (u - windup) / max(contact - windup, 1e-4)
        # Explosive whip: accelerates hard into impact (ease-in cubic)
        p = t * t * (2.2 - 1.2 * t)
        vel = min(1.0, t * 1.4)
        return 1.0 + p * 0.62, vel
    if u <= follow:
        t = (u - contact) / max(follow - contact, 1e-4)
        # Decelerating follow-through with slight organic overshoot
        p = 1.0 - (1.0 - t) ** 2.4
        vel = max(0.0, 1.0 - t * 1.15)
        return 1.62 + p * 0.42, vel
    t = (u - follow) / max(1.0 - follow, 1e-4)
    return 2.04 + _smootherstep(t) * 0.96, 0.0


def expand_swing(clip: dict) -> list[dict]:
    """Expand a `kind: "swing"` spec into dense per-frame curved-arc biomechanical keyframes.

    The sword hand travels along a true circular arc around `arc_center` tilted by `plane_roll_deg`
    and `plane_pitch_deg`, while hips & spine lead the arms by 1-2 frames and the blade tip lags
    during windup then whips ahead at contact for genuine weight and snap.
    """
    frames = int(clip["frames"])
    windup_f = float(clip.get("windup_frac", 0.28))
    contact_f = float(clip.get("contact_frac", 0.50))
    follow_f = float(clip.get("follow_frac", 0.72))

    # Guard start/end poses (so swings start & finish seamlessly from/into Combat Idle!)
    guard_hand = list(clip.get("guard_hand_r", [0.14, 0.28, 1.10]))
    guard_aim = _norm3(list(clip.get("guard_aim_r", [-0.30, 0.70, 0.64])))
    guard_twist = float(clip.get("guard_twist", 12.0))
    guard_bend = float(clip.get("guard_bend", 10.0))
    guard_drop = float(clip.get("guard_drop", 0.09))

    # Circular arc definition in character space [right, forward, up]
    # Angle 0 deg = straight forward (+Y), +90 deg = character right (+X), -90 deg = character left (-X)
    # Centered near shoulder height with wide radius so swings drive from the shoulder (near-straight extended arm).
    arc_center = list(clip.get("arc_center", [0.06, 0.08, 1.36]))
    arc_radius = float(clip.get("arc_radius", 0.56))
    arc_start = float(clip.get("arc_start_deg", 108.0))
    arc_end = float(clip.get("arc_end_deg", -94.0))
    plane_roll = float(clip.get("plane_roll_deg", 0.0))    # tilt arc diagonally (or 90 deg for overhead vertical!)
    plane_pitch = float(clip.get("plane_pitch_deg", 0.0))  # pitch arc up/down
    blade_lag_deg = float(clip.get("blade_lag_deg", 26.0)) # blade trails during windup, snaps ahead at contact!
    blade_pitch_deg = float(clip.get("blade_pitch_deg", 6.0))
    shoulder_drive = float(clip.get("shoulder_drive_deg", 16.0))

    twist_windup = float(clip.get("twist_windup", 46.0))
    twist_follow = float(clip.get("twist_follow", -44.0))
    pelvis_windup = float(clip.get("pelvis_windup", twist_windup * 0.45))
    pelvis_follow = float(clip.get("pelvis_follow", twist_follow * 0.45))
    bend_windup = float(clip.get("bend_windup", 6.0))
    bend_impact = float(clip.get("bend_impact", 20.0))
    drop_windup = float(clip.get("drop_windup", 0.08))
    drop_impact = float(clip.get("drop_impact", 0.14))
    lunge_fwd = float(clip.get("lunge_fwd", 0.16))
    lunge_foot = str(clip.get("lunge_foot", "R"))
    elbow_lift = float(clip.get("elbow_lift", 0.24))

    two_hand = clip.get("two_handed_grip")
    off_guard = clip.get("off_hand_guard")
    off_peak = clip.get("off_hand_peak", off_guard)
    off_aim = clip.get("off_aim")

    sweep_dir = 1.0 if arc_end >= arc_start else -1.0

    def eval_arc(angle_deg: float, extra_aim_deg: float) -> tuple[list[float], list[float]]:
        rad = math.radians(angle_deg)
        # Base unit point on horizontal arc: 0 deg -> +Y (forward), +90 -> +X (right)
        local_pt = [math.sin(rad) * arc_radius, math.cos(rad) * arc_radius, 0.0]
        pt_rot = _rot_vec(local_pt, plane_roll, plane_pitch, 0.0)
        hand = [arc_center[i] + pt_rot[i] for i in range(3)]

        # Radial outward + tangential whip blade direction
        aim_rad = math.radians(angle_deg + extra_aim_deg)
        local_aim = [math.sin(aim_rad), math.cos(aim_rad), math.sin(math.radians(blade_pitch_deg))]
        aim = _norm3(_rot_vec(local_aim, plane_roll, plane_pitch, 0.0))
        return hand, aim

    keys: list[dict] = []
    for f in range(frames + 1):
        u = f / max(frames, 1)
        # Kinetic chain phase shifts: hips lead by 2 frames, spine leads by 1 frame!
        u_hip = min(1.0, (f + 2.0) / max(frames, 1)) if f < frames else 1.0
        u_spine = min(1.0, (f + 1.0) / max(frames, 1)) if f < frames else 1.0

        stage_arm, whip_vel = _swing_progress(u, windup_f, contact_f, follow_f)
        stage_spine, _ = _swing_progress(u_spine, windup_f, contact_f, follow_f)
        stage_hip, _ = _swing_progress(u_hip, windup_f, contact_f, follow_f)

        # Evaluate circular arc hand + blade aim with lag-to-snap wrist whip!
        if stage_arm <= 1.0:
            # Smooth windup from guard into arc_start (blade lags behind sweep direction)
            start_hand, start_aim = eval_arc(arc_start, -sweep_dir * blade_lag_deg)
            hand_r = _lerp3(guard_hand, start_hand, stage_arm)
            aim_r = _norm3(_lerp3(guard_aim, start_aim, stage_arm))
        elif stage_arm <= 2.04:
            # True circular sweep along arc from arc_start -> arc_end!
            s = min(1.04, stage_arm - 1.0)
            ang = _lerp(arc_start, arc_end, s)
            # Blade lags during early whip, snaps sharply ahead through contact and follow-through!
            blade_offset = _lerp(-sweep_dir * blade_lag_deg, sweep_dir * (blade_lag_deg * 0.85), _smootherstep(min(1.0, s * 1.25)))
            hand_r, aim_r = eval_arc(ang, blade_offset)
        else:
            # Smooth settle back from arc_end to combat guard
            t = min(1.0, (stage_arm - 2.04) / 0.96)
            end_hand, end_aim = eval_arc(arc_end, sweep_dir * (blade_lag_deg * 0.7))
            hand_r = _lerp3(end_hand, guard_hand, t)
            aim_r = _norm3(_lerp3(end_aim, guard_aim, t))

        # Spine twist & bend (leading the arms by 1 frame!)
        if stage_spine <= 1.0:
            twist = _lerp(guard_twist, twist_windup, stage_spine)
            bend = _lerp(guard_bend, bend_windup, stage_spine)
        elif stage_spine <= 2.04:
            s = min(1.04, stage_spine - 1.0)
            twist = _lerp(twist_windup, twist_follow, min(1.0, s))
            bend = _lerp(bend_windup, bend_impact, math.sin(min(1.0, s) * math.pi * 0.75))
        else:
            t = min(1.0, (stage_spine - 2.04) / 0.96)
            twist = _lerp(twist_follow, guard_twist, t)
            bend = _lerp(bend_impact * 0.75, guard_bend, t)

        # Hip drop, pelvis twist, forward lunge & step (leading by 2 frames!)
        if stage_hip <= 1.0:
            drop = _lerp(guard_drop, drop_windup, stage_hip)
            lunge = _lerp(0.0, -0.05, stage_hip)
            p_twist = _lerp(guard_twist * 0.35, pelvis_windup, stage_hip)
            sh_yaw = _lerp(0.0, shoulder_drive * (-sweep_dir), stage_hip)
        elif stage_hip <= 2.04:
            s = min(1.0, stage_hip - 1.0)
            drop = _lerp(drop_windup, drop_impact, _smootherstep(s))
            lunge = _lerp(-0.05, lunge_fwd, _smootherstep(min(1.0, s * 1.4)))
            p_twist = _lerp(pelvis_windup, pelvis_follow, s)
            sh_yaw = _lerp(shoulder_drive * (-sweep_dir), shoulder_drive * sweep_dir, _smootherstep(min(1.0, s * 1.15)))
        else:
            t = min(1.0, (stage_hip - 2.04) / 0.96)
            drop = _lerp(drop_impact, guard_drop, t)
            lunge = _lerp(lunge_fwd, 0.0, t)
            p_twist = _lerp(pelvis_follow, guard_twist * 0.35, t)
            sh_yaw = _lerp(shoulder_drive * sweep_dir, 0.0, t)

        step_l = [-0.09, 0.14 + (lunge if lunge_foot == "L" else 0.0), 0.0]
        step_r = [0.10, -0.12 + (lunge if lunge_foot == "R" else 0.0), 0.0]

        # Open elbow pole out & up in the swing plane so the cut drives from the shoulder, never pinned to ribs!
        active_w = math.sin(min(1.0, max(0.0, stage_arm - 0.15) / 1.95) * math.pi)
        elbow_r = [
            round(0.68 + hand_r[0] * 0.42, 4),
            round(-0.42 + hand_r[1] * 0.20, 4),
            round(1.18 + elbow_lift * active_w + max(0.0, hand_r[2] - 1.25) * 0.65, 4),
        ]
        elbow_l = [
            round(-0.62 + (-0.15 * active_w if two_hand is not None else 0.0), 4),
            round(-0.45 + (0.20 * active_w if two_hand is not None else 0.0), 4),
            round(1.18 + (elbow_lift * 0.85 * active_w if two_hand is not None else 0.0), 4),
        ]

        key: dict = {
            "f": f,
            "hand_r": [round(c, 4) for c in hand_r],
            "aim_r": [round(c, 4) for c in aim_r],
            "drop": round(drop, 4),
            "shift": [0.0, round(lunge * 0.58, 4)],
            "pelvis_twist": round(p_twist, 2),
            "pelvis_roll": round(whip_vel * sweep_dir * -4.0, 2),
            "bend": round(bend, 2),
            "twist": round(twist, 2),
            "lean": round(whip_vel * sweep_dir * -7.5, 2),
            "head_yaw": round(-(twist + p_twist) * 0.72, 2),
            "shoulder_yaw_r": round(sh_yaw, 2),
            "elbow": {"R": elbow_r, "L": elbow_l},
            "step": {
                "L": [round(c, 4) for c in step_l],
                "R": [round(c, 4) for c in step_r],
            },
            "ease": "linear",
        }
        if two_hand is not None:
            key["two_handed_grip"] = float(two_hand)
        elif off_guard is not None:
            t_off = math.sin(min(1.0, max(0.0, stage_arm - 0.5) / 1.5) * math.pi)
            hl = _lerp3(off_guard, off_peak, t_off)
            key["hand_l"] = [round(c, 4) for c in hl]
            if off_aim is not None:
                key["aim_l"] = list(off_aim)
        keys.append(key)

    return keys


def expand_clip(clip: dict) -> dict:
    """Validate and normalize a single clip definition."""
    if not isinstance(clip, dict):
        raise ValueError("each clip must be a JSON object")
    name = str(clip.get("name", "")).strip()
    if not name:
        raise ValueError("clip is missing a non-empty 'name'")
    kind = str(clip.get("kind", "poses"))
    if kind not in VALID_KINDS:
        raise ValueError(f"clip {name!r}: invalid kind {kind!r}; expected one of {sorted(VALID_KINDS)}")
    frames = int(clip.get("frames", 0))
    if frames <= 0:
        raise ValueError(f"clip {name!r}: 'frames' must be positive (got {frames})")

    out = copy.deepcopy(clip)
    out["name"] = name
    out["kind"] = kind
    out["frames"] = frames
    out["loop"] = bool(clip.get("loop", kind in ("cycle", "additive")))
    out["level_feet"] = bool(clip.get("level_feet", True))

    if kind == "cycle":
        out["keys"] = expand_cycle(out)
    elif kind == "swing":
        out["keys"] = expand_swing(out)
    elif kind == "poses":
        keys = out.get("keys")
        if not isinstance(keys, list) or len(keys) < 2:
            raise ValueError(f"clip {name!r}: 'poses' clip requires at least 2 keyframes")
        prev_f = -1
        for k in keys:
            f = int(k["f"])
            if f < 0 or f > frames:
                raise ValueError(f"clip {name!r}: keyframe f={f} outside [0, {frames}]")
            if f <= prev_f:
                raise ValueError(f"clip {name!r}: keyframes must be strictly increasing (f={f} after {prev_f})")
            ease = k.get("ease", "smooth")
            if ease not in VALID_EASES:
                raise ValueError(f"clip {name!r} f={f}: invalid ease {ease!r}; expected {sorted(VALID_EASES)}")
            prev_f = f
    return out


def validate_anim_spec(spec: dict, base_dir: Path | None = None, rig_override: str | None = None) -> dict:
    """Validate and resolve a full animation bundle JSON spec."""
    if not isinstance(spec, dict):
        raise ValueError("animation spec must be a JSON object")
    out = copy.deepcopy(spec)
    out["name"] = str(spec.get("name", "animations"))
    out["fps"] = int(spec.get("fps", 30))
    if out["fps"] <= 0:
        raise ValueError(f"fps must be positive (got {out['fps']})")

    if rig_override:
        rig_p = Path(rig_override).resolve()
    else:
        rig_raw = spec.get("rig")
        if not rig_raw:
            raise ValueError("animation spec must define 'rig' (or pass --rig)")
        rig_p = Path(rig_raw)
        if not rig_p.is_absolute() and base_dir is not None:
            rig_p = (base_dir / rig_p).resolve()
    out["rig"] = str(rig_p)

    bone_map = dict(DEFAULT_BONE_MAP)
    bone_map.update(spec.get("bone_map") or {})
    out["bone_map"] = bone_map

    props = []
    for p in spec.get("props") or []:
        pc = copy.deepcopy(p)
        pp = Path(pc["path"])
        if not pp.is_absolute() and base_dir is not None:
            pp = (base_dir / pp).resolve()
        pc["path"] = str(pp)
        props.append(pc)
    out["props"] = props

    armor = []
    for a in spec.get("armor") or []:
        ap = Path(a if isinstance(a, str) else a["path"])
        if not ap.is_absolute() and base_dir is not None:
            ap = (base_dir / ap).resolve()
        armor.append(str(ap))
    out["armor"] = armor

    clips = spec.get("clips")
    if not isinstance(clips, list) or not clips:
        raise ValueError("animation spec must define a non-empty 'clips' list")
    seen = set()
    expanded = []
    for c in clips:
        ec = expand_clip(c)
        if ec["name"] in seen:
            raise ValueError(f"duplicate clip name {ec['name']!r}")
        seen.add(ec["name"])
        expanded.append(ec)
    out["clips"] = expanded
    return out
