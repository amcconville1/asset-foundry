"""Pure-Python motion QA metrics for baked animation clips.

Evaluates sampled bone/foot trajectories without requiring Blender:
- Loop-seam continuity (position in metres, rotation in degrees) for looping clips.
- Stance foot-slide distance (horizontal XY drift while foot is grounded).
- Floor penetration depth below z = 0.
- Single-frame rotation pop detection (flags jumps > 60 deg).
"""

from __future__ import annotations

import math

LOOP_POS_WARN_M = 0.025
LOOP_ROT_WARN_DEG = 8.0
FOOT_SLIDE_WARN_M = 0.045
GROUND_DZ_MAX_M = 0.010
FLOOR_PEN_WARN_M = 0.015
POP_STEP_WARN_DEG = 60.0


def _dist3(a: list[float], b: list[float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _dist2_xy(a: list[float], b: list[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _quat_angle_deg(q1: list[float], q2: list[float]) -> float:
    dot = abs(q1[0] * q2[0] + q1[1] * q2[1] + q1[2] * q2[2] + q1[3] * q2[3])
    dot = max(0.0, min(1.0, dot))
    return math.degrees(2.0 * math.acos(dot))


def evaluate_clip_qa(samples: dict, loop: bool = False, *, in_place_cycle: bool = False) -> dict:
    """Compute automated motion QA metrics and actionable warnings from sampled trajectories."""
    pelvis = samples.get("pelvis_pos") or []
    foot_l = samples.get("foot_l_pos") or []
    foot_r = samples.get("foot_r_pos") or []
    hand_r = samples.get("hand_r_pos") or []
    min_zs = samples.get("min_z") or []
    bone_quats: dict[str, list[list[float]]] = samples.get("bone_quats") or {}

    loop_pos: float | None = None
    loop_rot: float | None = None
    if loop:
        pos_diffs = [
            _dist3(seq[0], seq[-1])
            for seq in (pelvis, foot_l, foot_r, hand_r)
            if len(seq) >= 2
        ]
        loop_pos = round(max(pos_diffs), 4) if pos_diffs else 0.0
        rot_diffs = [
            _quat_angle_deg(qs[0], qs[-1])
            for qs in bone_quats.values()
            if len(qs) >= 2
        ]
        loop_rot = round(max(rot_diffs), 2) if rot_diffs else 0.0

    # Foot slide: max XY movement between consecutive frames when foot is near its lowest contact plane.
    # For in-place treadmill cycles, grounded feet intentionally glide backward at constant stride velocity,
    # so measure deviation from median stance velocity instead of raw world-space speed.
    max_slide = 0.0
    slide_foot: str | None = None
    slide_frame: int | None = None
    for fname, fseq in (("foot_l", foot_l), ("foot_r", foot_r)):
        if len(fseq) < 2:
            continue
        low_z = min(p[2] for p in fseq)
        ground_thresh = max(0.03, low_z + 0.025)
        steps: list[tuple[int, float, float]] = []
        for i in range(1, len(fseq)):
            if (
                fseq[i - 1][2] <= ground_thresh
                and fseq[i][2] <= ground_thresh
                and abs(fseq[i][2] - fseq[i - 1][2]) <= GROUND_DZ_MAX_M
            ):
                steps.append((i, fseq[i][0] - fseq[i - 1][0], fseq[i][1] - fseq[i - 1][1]))
        if not steps:
            continue
        if in_place_cycle and len(steps) >= 3:
            xs = sorted(s[1] for s in steps)
            ys = sorted(s[2] for s in steps)
            mx, my = xs[len(xs) // 2], ys[len(ys) // 2]
            for frame_i, dx, dy in steps:
                slide = math.hypot(dx - mx, dy - my)
                if slide > max_slide:
                    max_slide = slide
                    slide_foot = fname
                    slide_frame = frame_i
        else:
            for frame_i, dx, dy in steps:
                slide = math.hypot(dx, dy)
                if slide > max_slide:
                    max_slide = slide
                    slide_foot = fname
                    slide_frame = frame_i
    foot_slide = round(max_slide, 4)
    if max_slide <= 0.0:
        slide_foot = None
        slide_frame = None

    # Floor penetration: deepest point below z = 0
    floor_pen = round(max(0.0, -min(min_zs)), 4) if min_zs else 0.0

    # Single-frame rotation pop detection (with per-bone attribution)
    max_step = 0.0
    pop_set: set[int] = set()
    pop_details: list[dict] = []
    for bname, qs in bone_quats.items():
        for i in range(1, len(qs)):
            step = _quat_angle_deg(qs[i - 1], qs[i])
            if step > max_step:
                max_step = step
            if step > POP_STEP_WARN_DEG:
                pop_set.add(i)
                pop_details.append({"frame": i, "bone": bname, "deg": round(step, 1)})
    max_step = round(max_step, 2)
    pop_frames = sorted(pop_set)
    pop_details.sort(key=lambda d: (-d["deg"], d["frame"], d["bone"]))

    warnings: list[str] = []
    if loop_pos is not None and loop_pos > LOOP_POS_WARN_M:
        warnings.append(
            f"loop seam pos {loop_pos:.3f}m (> {LOOP_POS_WARN_M}m): match frame 0 and last keyframe"
        )
    if loop_rot is not None and loop_rot > LOOP_ROT_WARN_DEG:
        warnings.append(
            f"loop seam rot {loop_rot:.1f}deg (> {LOOP_ROT_WARN_DEG}deg): match frame 0 and last pose"
        )
    if foot_slide > FOOT_SLIDE_WARN_M:
        loc = f"{slide_foot} @ f{slide_frame}, " if (slide_foot is not None and slide_frame is not None) else ""
        warnings.append(
            f"foot slide {foot_slide:.3f}m ({loc}> {FOOT_SLIDE_WARN_M}m): tighten stance_duty or foot planting"
        )
    if floor_pen > FLOOR_PEN_WARN_M:
        warnings.append(
            f"floor penetration {floor_pen:.3f}m (> {FLOOR_PEN_WARN_M}m): reduce drop or lift foot z"
        )
    if pop_frames:
        top = pop_details[0]
        warnings.append(
            f"rotation pop {top['deg']:.1f}deg ({top['bone']} @ f{top['frame']}) at f{pop_frames[:5]}: "
            "add intermediate keyframe or override elbow_pole"
        )

    return {
        "loop_seam_pos_m": loop_pos,
        "loop_seam_rot_deg": loop_rot,
        "foot_slide_m": foot_slide,
        "foot_slide_frame": slide_frame,
        "foot_slide_foot": slide_foot,
        "floor_penetration_m": floor_pen,
        "max_rot_step_deg": max_step,
        "pop_frames": pop_frames,
        "pop_details": pop_details[:10],
        "qa_warnings": warnings,
    }
