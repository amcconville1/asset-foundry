"""Animation bundle spec validation and procedural locomotion cycle keyframe generator.

All coordinates in clip specs use intuitive character space `[right, forward, up]` in metres.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

VALID_EASES = {"linear", "smooth", "in", "out"}
VALID_KINDS = {"poses", "cycle", "additive"}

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


def expand_cycle(clip: dict) -> list[dict]:
    """Expand a `kind: "cycle"` locomotion spec into 9 seamlessly looping keyframes.

    Standard 8-phase gait cycle (contact -> down -> passing -> up -> mirror contact -> ... -> contact)
    with optional upper-body weapon carry overrides so armed runs stay poised and grounded.
    """
    frames = int(clip["frames"])
    stride = float(clip.get("stride_length", 0.56))
    half_s = stride * 0.5
    width = float(clip.get("stride_width", 0.03))
    lift = float(clip.get("lift_height", 0.14))
    base_drop = float(clip.get("hip_drop", 0.05))
    bob = float(clip.get("hip_bob", 0.035))
    sway = float(clip.get("hip_sway", 0.025))
    bend = float(clip.get("torso_lean", 12.0))
    twist_amp = float(clip.get("torso_twist", 10.0))
    arm_swing = float(clip.get("arm_swing", 0.24))
    carry_bob = float(clip.get("carry_bob_scale", 0.45))

    carry_r = clip.get("carry_hand_r")
    carry_aim_r = clip.get("carry_aim_r")
    carry_l = clip.get("carry_hand_l")
    carry_aim_l = clip.get("carry_aim_l")
    two_hand = clip.get("two_handed_grip")
    elbow = clip.get("elbow")

    keys: list[dict] = []
    # 8 intervals -> 9 keys (index 0 and 8 are identical phase for seamless loop)
    for idx in range(9):
        phase = idx / 8.0
        f = round(frames * phase)
        ang = 2.0 * math.pi * phase
        # Left foot forward at phase=0, Right foot forward at phase=0.5
        lf_fwd = math.cos(ang) * half_s
        rf_fwd = -math.cos(ang) * half_s
        # Swing foot lifts during its forward swing (sin > 0 for R, sin < 0 for L)
        rf_up = max(0.0, math.sin(ang)) * lift
        lf_up = max(0.0, -math.sin(ang)) * lift
        # Heel lift during push-off
        rf_toe = max(0.0, math.sin(ang - 0.55)) * 28.0
        lf_toe = max(0.0, -math.sin(ang - 0.55)) * 28.0
        # Double-frequency vertical bob (lowest at down phase ~1/8 & 5/8, highest at up ~3/8 & 7/8)
        vert_bob = -math.sin(2.0 * ang) * bob
        drop = base_drop - vert_bob
        # Weight shifts over stance leg
        lat_shift = -math.sin(ang) * sway
        # Counter-rotation: chest twists opposite hips (right shoulder forward when left leg forward)
        twist = -math.cos(ang) * twist_amp

        key: dict = {
            "f": f,
            "drop": round(drop, 4),
            "shift": [round(lat_shift, 4), 0.0],
            "bend": round(bend + math.sin(2.0 * ang) * 2.0, 2),
            "twist": round(twist, 2),
            "step": {
                "L": [round(-width, 4), round(lf_fwd, 4), round(lf_up, 4)],
                "R": [round(width, 4), round(rf_fwd, 4), round(rf_up, 4)],
            },
            "toes": {
                "L": round(lf_toe, 1),
                "R": round(rf_toe, 1),
            },
            "ease": "smooth",
        }
        if carry_r is not None:
            # Slight rhythmic heave on the carried weapon hand
            dz = vert_bob * carry_bob
            df = math.cos(ang) * 0.025
            key["hand_r"] = [
                round(carry_r[0], 4),
                round(carry_r[1] + df, 4),
                round(carry_r[2] + dz, 4),
            ]
        else:
            key["hand_r"] = [
                0.28,
                round(0.08 + math.cos(ang) * arm_swing, 4),
                round(1.06 + abs(math.cos(ang)) * 0.07, 4),
            ]

        if carry_aim_r is not None:
            key["aim_r"] = list(carry_aim_r)

        if two_hand is not None:
            key["two_handed_grip"] = float(two_hand)
        elif carry_l is not None:
            dz = vert_bob * carry_bob
            df = -math.cos(ang) * 0.02
            key["hand_l"] = [
                round(carry_l[0], 4),
                round(carry_l[1] + df, 4),
                round(carry_l[2] + dz, 4),
            ]
            if carry_aim_l is not None:
                key["aim_l"] = list(carry_aim_l)
        else:
            key["hand_l"] = [
                -0.28,
                round(0.08 - math.cos(ang) * arm_swing, 4),
                round(1.06 + abs(math.cos(ang)) * 0.07, 4),
            ]

        if elbow:
            key["elbow"] = copy.deepcopy(elbow)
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

    rig_raw = rig_override or spec.get("rig")
    if not rig_raw:
        raise ValueError("animation spec must define 'rig' (or pass --rig)")
    rig_p = Path(rig_raw)
    if not rig_p.is_absolute() and base_dir is not None:
        rig_p = (base_dir / rig_p).resolve()
    out["rig"] = str(rig_p)

    bone_map = dict(DEFAULT_BONE_MAP)
    bone_map.update(spec.get("bone_map") or {})
    out["bone_map"] = bone_map

    # Resolve optional preview props & armor relative to spec file folder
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
