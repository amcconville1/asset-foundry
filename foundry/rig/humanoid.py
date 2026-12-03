"""Procedural heroic humanoid skeleton & sculpted base body builder.

Convention (Blender world space, exported with glTF Y-up):
- +Z is up, -Y is character forward, -X is character right, +X is character left.
- Exported via glTF (`export_yup=True`): +Y up, +Z forward, -X right, +X left.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .. import blender_run

RIG_JOB_SCRIPT = Path(__file__).resolve().parent.parent / "blender_side" / "rig_job.py"

DEFAULT_PROPORTIONS: dict[str, float] = {
    "height": 1.82,
    "hip_height": 0.95,
    "shoulder_height": 1.48,
    "shoulder_width": 0.44,
    "hip_width": 0.21,
    "upper_arm": 0.31,
    "lower_arm": 0.28,
    "hand_len": 0.11,
    "thigh_ratio": 0.52,
    "foot_height": 0.08,
    "foot_length": 0.24,
    "head_height": 0.22,
    "torso_depth": 0.24,
    "torso_width": 0.35,
    "limb_thickness": 1.0,
    "a_pose_deg": 28.0,
}

DEFAULT_FEATURES: dict[str, object] = {
    "shading": "smooth",           # smooth | faceted | soft_planar
    "torso_garment": "shirt",      # bare_athletic | shirt | doublet | vest | smock | coat
    "hem_style": "short",          # tucked | short | belted_skirt | split_coat | asym_sash
    "collar_style": "crew",        # none | crew | v_neck | high_collar | scarf_wrap | hood_down | shoulder_cape | shoulder_wrap
    "sleeve_style": "full",        # bare | short | rolled | full | fitted | layered_cuff
    "boot_style": "ankle_boot",    # bare | low_shoe | ankle_boot | tall_boot | wrapped_puttee | heavy_cuffed
    "head_style": "short_hair",    # sculpted_clean | short_hair | swept_hair | hooded | broad_jaw | bandana_brow
    "belt_style": "wide_leather",  # none | rope | wide_leather | double_strap | sash | baldric
    "chest_scale": 1.0,
    "waist_scale": 1.0,
    "hip_scale": 1.0,
    "head_scale": 1.0,
    "jaw_width": 1.0,
    "hide_regions": [],            # subset of: head, torso, arms, legs, feet
}

_HIDEABLE_REGIONS: tuple[str, ...] = ("head", "torso", "arms", "legs", "feet")

_ENUM_FEATURES: dict[str, tuple[str, ...]] = {
    "shading": ("smooth", "faceted", "soft_planar"),
    "torso_garment": ("bare_athletic", "shirt", "doublet", "vest", "smock", "coat"),
    "hem_style": ("tucked", "short", "belted_skirt", "split_coat", "asym_sash"),
    "collar_style": (
        "none",
        "crew",
        "v_neck",
        "high_collar",
        "scarf_wrap",
        "hood_down",
        "shoulder_cape",
        "shoulder_wrap",
    ),
    "sleeve_style": ("bare", "short", "rolled", "full", "fitted", "layered_cuff"),
    "boot_style": ("bare", "low_shoe", "ankle_boot", "tall_boot", "wrapped_puttee", "heavy_cuffed"),
    "head_style": ("sculpted_clean", "short_hair", "swept_hair", "hooded", "broad_jaw", "bandana_brow"),
    "belt_style": ("none", "rope", "wide_leather", "double_strap", "sash", "baldric"),
}

SOCKET_BONES: tuple[str, ...] = (
    "socket_hand_r",
    "socket_hand_l",
    "socket_forearm_l",
    "socket_back",
    "socket_hip_l",
    "socket_hip_r",
)

BONE_NAMES: tuple[str, ...] = (
    "root",
    "pelvis",
    "spine_01",
    "spine_02",
    "spine_03",
    "neck",
    "head",
    "clavicle_l",
    "upper_arm_l",
    "lower_arm_l",
    "hand_l",
    "clavicle_r",
    "upper_arm_r",
    "lower_arm_r",
    "hand_r",
    "thigh_l",
    "shin_l",
    "foot_l",
    "toe_l",
    "thigh_r",
    "shin_r",
    "foot_r",
    "toe_r",
    *SOCKET_BONES,
)

BONE_MASKS: dict[str, tuple[str, ...]] = {
    "upper_body": (
        "spine_01", "spine_02", "spine_03", "neck", "head",
        "clavicle_l", "upper_arm_l", "lower_arm_l", "hand_l",
        "clavicle_r", "upper_arm_r", "lower_arm_r", "hand_r",
    ),
    "lower_body": (
        "root", "pelvis",
        "thigh_l", "shin_l", "foot_l", "toe_l",
        "thigh_r", "shin_r", "foot_r", "toe_r",
    ),
    "left_arm": ("clavicle_l", "upper_arm_l", "lower_arm_l", "hand_l"),
    "right_arm": ("clavicle_r", "upper_arm_r", "lower_arm_r", "hand_r"),
    "arms_only": (
        "clavicle_l", "upper_arm_l", "lower_arm_l", "hand_l",
        "clavicle_r", "upper_arm_r", "lower_arm_r", "hand_r",
    ),
    "spine_head": ("spine_01", "spine_02", "spine_03", "neck", "head"),
}


def skeleton_fingerprint(joints: dict[str, dict]) -> str:
    """Deterministic 16-hex compatibility hash of bone hierarchy and rest-pose coordinates."""
    canonical = [
        [
            name,
            joints[name].get("parent"),
            bool(joints[name].get("deform", True)),
            [round(float(c), 4) for c in joints[name]["head"]],
            [round(float(c), 4) for c in joints[name]["tail"]],
        ]
        for name in sorted(joints)
    ]
    payload = json.dumps(canonical, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def validate_proportions(raw: dict | None) -> dict[str, float]:
    """Merge user overrides with defaults and validate anatomical invariants."""
    props = dict(DEFAULT_PROPORTIONS)
    if raw:
        for k, v in raw.items():
            if k not in props:
                raise ValueError(f"unknown rig proportion {k!r}; known: {sorted(props)}")
            props[k] = float(v)
    for k, v in props.items():
        if k != "a_pose_deg" and v <= 0.0:
            raise ValueError(f"rig proportion {k!r} must be positive (got {v})")
    if not (0.0 <= props["a_pose_deg"] <= 60.0):
        raise ValueError(f"a_pose_deg must be in [0, 60] (got {props['a_pose_deg']})")
    if not (0.35 <= props["thigh_ratio"] <= 0.65):
        raise ValueError(f"thigh_ratio must be in [0.35, 0.65] (got {props['thigh_ratio']})")
    if not (props["foot_height"] < props["hip_height"] < props["shoulder_height"] < props["height"]):
        raise ValueError("proportions must satisfy foot_height < hip_height < shoulder_height < height")
    if props["shoulder_height"] + props["head_height"] * 0.85 > props["height"] + 0.05:
        raise ValueError("shoulder_height + head_height exceeds total height")
    return props


def validate_features(raw: dict | None) -> dict[str, object]:
    """Merge optional humanoid anatomy/silhouette features with defaults."""
    feats = dict(DEFAULT_FEATURES)
    if not raw:
        return feats
    for k, v in raw.items():
        if k not in feats:
            raise ValueError(f"unknown rig feature {k!r}; known: {sorted(feats)}")
        if k == "hide_regions":
            if not isinstance(v, list):
                raise ValueError("rig feature 'hide_regions' must be a list of region names")
            cleaned = [str(x) for x in v]
            bad = [x for x in cleaned if x not in _HIDEABLE_REGIONS]
            if bad:
                raise ValueError(f"rig feature 'hide_regions' has unknown region(s) {bad}; allowed: {_HIDEABLE_REGIONS}")
            feats[k] = cleaned
        elif k in _ENUM_FEATURES:
            sv = str(v)
            if sv not in _ENUM_FEATURES[k]:
                raise ValueError(f"rig feature {k!r}={sv!r} not in {_ENUM_FEATURES[k]}")
            feats[k] = sv
        else:
            fv = float(v)
            if not (0.5 <= fv <= 1.8):
                raise ValueError(f"rig feature {k!r} must be in [0.5, 1.8] (got {fv})")
            feats[k] = fv
    return feats


CLOTH_CHAIN_PRESETS: dict[str, dict] = {
    "cape": {"name": "cape", "parent": "spine_03", "segments": 3, "offset": (0.0, 0.14, 0.06), "step": (0.0, 0.04, -0.26)},
    "skirt_f": {"name": "skirt_f", "parent": "pelvis", "segments": 2, "offset": (0.0, -0.13, -0.04), "step": (0.0, -0.02, -0.20)},
    "skirt_b": {"name": "skirt_b", "parent": "pelvis", "segments": 2, "offset": (0.0, 0.13, -0.04), "step": (0.0, 0.02, -0.20)},
    "hair": {"name": "hair", "parent": "head", "segments": 2, "offset": (0.0, 0.10, 0.04), "step": (0.0, 0.03, -0.14)},
}


def validate_extensions(raw: dict | None) -> dict:
    """Validate optional rig extensions (`forearm_twist`, `cloth_chains`) without altering the 29 core bones."""
    if not raw:
        return {"forearm_twist": False, "cloth_chains": []}
    if not isinstance(raw, dict):
        raise ValueError("rig 'extensions' must be a JSON object")
    bad = sorted(k for k in raw if k not in ("forearm_twist", "cloth_chains"))
    if bad:
        raise ValueError(f"unknown rig extension key(s) {bad}; allowed: ['cloth_chains', 'forearm_twist']")
    chains: list[dict] = []
    for idx, ch in enumerate(raw.get("cloth_chains") or []):
        if isinstance(ch, str):
            if ch not in CLOTH_CHAIN_PRESETS:
                raise ValueError(f"unknown cloth chain preset {ch!r}; allowed: {sorted(CLOTH_CHAIN_PRESETS)}")
            chains.append(dict(CLOTH_CHAIN_PRESETS[ch]))
        elif isinstance(ch, dict):
            cname = str(ch.get("name", "")).strip()
            parent = str(ch.get("parent", "spine_03")).strip()
            segs = int(ch.get("segments", 3))
            if not cname:
                raise ValueError(f"cloth_chains[{idx}]: missing non-empty 'name'")
            if parent not in BONE_NAMES:
                raise ValueError(f"cloth_chains[{idx}]: unknown parent bone {parent!r}")
            if not (1 <= segs <= 8):
                raise ValueError(f"cloth_chains[{idx}]: segments must be in [1, 8] (got {segs})")
            chains.append({
                "name": cname,
                "parent": parent,
                "segments": segs,
                "offset": tuple(float(c) for c in ch.get("offset", (0.0, 0.12, 0.0))),
                "step": tuple(float(c) for c in ch.get("step", (0.0, 0.03, -0.20))),
            })
        else:
            raise ValueError(f"cloth_chains[{idx}]: must be a preset name or JSON object")
    return {"forearm_twist": bool(raw.get("forearm_twist", False)), "cloth_chains": chains}


def compute_joints(props: dict[str, float], extensions: dict | None = None) -> dict[str, dict]:
    """Compute exact Blender-space head/tail coordinates, parents, and rolls for every bone.

    Returns `{bone_name: {"head": [x,y,z], "tail": [x,y,z], "parent": str|None, "connected": bool, "deform": bool}}`.
    """
    p = validate_proportions(props)
    h = p["height"]
    hip_z = p["hip_height"]
    sh_z = p["shoulder_height"]
    foot_z = p["foot_height"]
    head_h = p["head_height"]

    neck_base_z = sh_z + 0.04
    neck_top_z = h - head_h
    if neck_top_z <= neck_base_z + 0.03:
        neck_top_z = neck_base_z + 0.05

    spine_span = neck_base_z - (hip_z + 0.05)
    s1_z = hip_z + 0.05
    s2_z = s1_z + spine_span * 0.34
    s3_z = s1_z + spine_span * 0.68

    sh_x = p["shoulder_width"] * 0.5
    hip_x = p["hip_width"] * 0.5
    leg_span = hip_z - foot_z
    knee_z = hip_z - leg_span * p["thigh_ratio"]
    ankle_z = foot_z
    ball_y = -p["foot_length"] * 0.52
    toe_y = -p["foot_length"] * 0.82

    a_rad = math.radians(p["a_pose_deg"])
    ca, sa = math.cos(a_rad), math.sin(a_rad)
    ua, la, hl = p["upper_arm"], p["lower_arm"], p["hand_len"]

    def b(head, tail, parent, connected=False, deform=True):
        return {
            "head": [round(c, 5) for c in head],
            "tail": [round(c, 5) for c in tail],
            "parent": parent,
            "connected": connected,
            "deform": deform,
        }

    bones: dict[str, dict] = {}
    bones["root"] = b((0.0, 0.0, 0.0), (0.0, -0.20, 0.0), None, False, False)
    bones["pelvis"] = b((0.0, 0.0, hip_z), (0.0, 0.0, s1_z), "root", False, True)
    bones["spine_01"] = b((0.0, 0.0, s1_z), (0.0, 0.0, s2_z), "pelvis", True, True)
    bones["spine_02"] = b((0.0, 0.0, s2_z), (0.0, 0.0, s3_z), "spine_01", True, True)
    bones["spine_03"] = b((0.0, 0.0, s3_z), (0.0, 0.0, neck_base_z), "spine_02", True, True)
    bones["neck"] = b((0.0, 0.0, neck_base_z), (0.0, 0.0, neck_top_z), "spine_03", True, True)
    bones["head"] = b((0.0, 0.0, neck_top_z), (0.0, 0.0, h), "neck", True, True)

    for suffix, sign in (("l", 1.0), ("r", -1.0)):
        clav_h = (sign * 0.04, 0.0, sh_z - 0.01)
        sh_pt = (sign * sh_x, 0.0, sh_z)
        # Slight posterior elbow bend (+Y) gives 2-bone IK a reliable natural bend direction.
        elb_pt = (sign * (sh_x + ua * ca), 0.015, sh_z - ua * sa)
        wrist_pt = (sign * (sh_x + (ua + la) * ca), -0.01, sh_z - (ua + la) * sa)
        hand_tip = (sign * (sh_x + (ua + la + hl) * ca), -0.015, sh_z - (ua + la + hl) * sa)

        bones[f"clavicle_{suffix}"] = b(clav_h, sh_pt, "spine_03", False, True)
        bones[f"upper_arm_{suffix}"] = b(sh_pt, elb_pt, f"clavicle_{suffix}", True, True)
        bones[f"lower_arm_{suffix}"] = b(elb_pt, wrist_pt, f"upper_arm_{suffix}", True, True)
        bones[f"hand_{suffix}"] = b(wrist_pt, hand_tip, f"lower_arm_{suffix}", True, True)

        # Legs: subtle forward knee offset (-Y) gives leg IK an unambiguous natural bend.
        hip_pt = (sign * hip_x, 0.0, hip_z - 0.02)
        knee_pt = (sign * (hip_x * 0.96), -0.02, knee_z)
        ankle_pt = (sign * (hip_x * 0.92), 0.01, ankle_z)
        ball_pt = (sign * (hip_x * 0.92), ball_y, 0.02)
        toe_pt = (sign * (hip_x * 0.92), toe_y, 0.02)

        bones[f"thigh_{suffix}"] = b(hip_pt, knee_pt, "pelvis", False, True)
        bones[f"shin_{suffix}"] = b(knee_pt, ankle_pt, f"thigh_{suffix}", True, True)
        bones[f"foot_{suffix}"] = b(ankle_pt, ball_pt, f"shin_{suffix}", True, True)
        bones[f"toe_{suffix}"] = b(ball_pt, toe_pt, f"foot_{suffix}", True, True)

    # Weapon & equipment socket bones: clean local frames, non-deforming.
    for suffix, sign in (("r", -1.0), ("l", 1.0)):
        wh = bones[f"hand_{suffix}"]["head"]
        wt = bones[f"hand_{suffix}"]["tail"]
        palm = ((wh[0] + wt[0]) * 0.5, (wh[1] + wt[1]) * 0.5, (wh[2] + wt[2]) * 0.5)
        bones[f"socket_hand_{suffix}"] = b(palm, (palm[0], palm[1] - 0.14, palm[2]), f"hand_{suffix}", False, False)

    fa_h = bones["lower_arm_l"]["head"]
    fa_t = bones["lower_arm_l"]["tail"]
    fa_mid = ((fa_h[0] + fa_t[0]) * 0.5, (fa_h[1] + fa_t[1]) * 0.5, (fa_h[2] + fa_t[2]) * 0.5)
    bones["socket_forearm_l"] = b(
        (fa_mid[0], fa_mid[1] - 0.05, fa_mid[2]),
        (fa_mid[0], fa_mid[1] - 0.18, fa_mid[2]),
        "lower_arm_l",
        False,
        False,
    )

    td = p["torso_depth"] * 0.5
    tw = p["torso_width"] * 0.5
    bones["socket_back"] = b(
        (0.0, td + 0.03, s3_z + 0.06),
        (0.0, td + 0.03, s3_z + 0.22),
        "spine_03",
        False,
        False,
    )
    bones["socket_hip_l"] = b(
        (tw * 0.65, 0.02, hip_z - 0.02),
        (tw * 0.65, -0.14, hip_z - 0.08),
        "pelvis",
        False,
        False,
    )
    bones["socket_hip_r"] = b(
        (-tw * 0.65, 0.02, hip_z - 0.02),
        (-tw * 0.65, -0.14, hip_z - 0.08),
        "pelvis",
        False,
        False,
    )

    ext = validate_extensions(extensions)
    if ext["forearm_twist"]:
        for suffix in ("l", "r"):
            lh = bones[f"lower_arm_{suffix}"]["head"]
            lt = bones[f"lower_arm_{suffix}"]["tail"]
            mid = ((lh[0] + lt[0]) * 0.5, (lh[1] + lt[1]) * 0.5, (lh[2] + lt[2]) * 0.5)
            bones[f"forearm_twist_{suffix}"] = b(mid, lt, f"lower_arm_{suffix}", False, True)

    for ch in ext["cloth_chains"]:
        parent_name = ch["parent"]
        p_head = bones[parent_name]["head"]
        off = ch["offset"]
        step = ch["step"]
        cur = (p_head[0] + off[0], p_head[1] + off[1], p_head[2] + off[2])
        prev_parent = parent_name
        for i in range(1, ch["segments"] + 1):
            nxt = (cur[0] + step[0], cur[1] + step[1], cur[2] + step[2])
            bname = f"{ch['name']}_{i:02d}"
            bones[bname] = b(cur, nxt, prev_parent, i > 1, True)
            prev_parent = bname
            cur = nxt

    return bones


def _compose_turnaround(out_dir: Path, title: str, subtitle: str) -> Path | None:
    """Stitch front / 3/4 / side / back renders into a clean 4-view turnaround sheet."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None
    views = [
        ("Front", out_dir / "renders" / "front.png"),
        ("3/4 Front", out_dir / "renders" / "three_quarter.png"),
        ("Side", out_dir / "renders" / "side.png"),
        ("Back", out_dir / "renders" / "back.png"),
    ]
    loaded = [(label, Image.open(p).convert("RGB")) for label, p in views if p.is_file()]
    if not loaded:
        return None
    w, h = loaded[0][1].size
    header_h = 54
    label_h = 26
    pad = 10
    sheet_w = pad + len(loaded) * (w + pad)
    sheet_h = header_h + h + label_h + pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 28, 36))
    draw = ImageDraw.Draw(sheet)
    draw.text((pad + 4, 8), title, fill=(238, 242, 248))
    draw.text((pad + 4, 30), subtitle, fill=(156, 170, 192))
    for i, (label, im) in enumerate(loaded):
        x = pad + i * (w + pad)
        sheet.paste(im, (x, header_h))
        draw.text((x + 6, header_h + h + 5), label, fill=(205, 214, 226))
    out_path = out_dir / "turnaround.png"
    sheet.save(out_path)
    return out_path


def _compose_rom_sheet(out_dir: Path, title: str, subtitle: str) -> Path | None:
    """Stitch the 6 Range-of-Motion skinning stress-test poses into a 3x2 `rom_sheet.png`."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None
    poses = [
        ("T-Pose", out_dir / "renders" / "rom_t_pose.png"),
        ("Overhead Reach", out_dir / "renders" / "rom_overhead_reach.png"),
        ("Deep Squat", out_dir / "renders" / "rom_deep_squat.png"),
        ("90° Torso Twist", out_dir / "renders" / "rom_torso_twist.png"),
        ("Wrist Roll", out_dir / "renders" / "rom_wrist_roll.png"),
        ("Forward Lunge", out_dir / "renders" / "rom_forward_lunge.png"),
    ]
    loaded = [(label, Image.open(p).convert("RGB")) for label, p in poses if p.is_file()]
    if not loaded:
        return None
    w, h = loaded[0][1].size
    cols = 3
    rows = (len(loaded) + cols - 1) // cols
    header_h = 54
    label_h = 24
    pad = 10
    sheet_w = pad + cols * (w + pad)
    sheet_h = header_h + rows * (h + label_h + pad) + pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 28, 36))
    draw = ImageDraw.Draw(sheet)
    draw.text((pad + 4, 8), f"{title} — ROM Skinning Stress Test", fill=(238, 242, 248))
    draw.text((pad + 4, 30), subtitle, fill=(156, 170, 192))
    for i, (label, im) in enumerate(loaded):
        r, c = divmod(i, cols)
        x = pad + c * (w + pad)
        y = header_h + r * (h + label_h + pad)
        sheet.paste(im, (x, y))
        draw.text((x + 6, y + h + 4), label, fill=(205, 214, 226))
    out_path = out_dir / "rom_sheet.png"
    sheet.save(out_path, optimize=True)
    return out_path


def build_rig(spec: dict, out_dir: Path, profile=None, render: bool = True, rom: bool = False) -> dict:
    """Build a procedural humanoid rig `.glb` in Blender and write `rig_report.json`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = str(spec.get("name", "humanoid_rig"))
    props = validate_proportions(spec.get("proportions"))
    features = validate_features(spec.get("features"))
    extensions = validate_extensions(spec.get("extensions"))
    joints = compute_joints(props, extensions=extensions)
    skel_hash = skeleton_fingerprint(joints)

    job = {
        "name": name,
        "out_dir": str(out_dir.resolve()),
        "proportions": props,
        "features": features,
        "joints": joints,
        "materials": spec.get("materials", {}),
        "body_style": spec.get("body_style", "heroic"),
        "render": bool(render),
        "rom": bool(rom),
        "size": int(spec.get("render_size", 512)),
    }
    job_path = out_dir / "rig_job.json"
    job_path.write_text(json.dumps(job, indent=1), encoding="utf-8")

    blender_cfg = getattr(profile, "blender", None) if profile is not None else None
    exe = blender_run.find(blender_cfg)
    proc = blender_run.run(exe, RIG_JOB_SCRIPT, [str(job_path)])

    res_path = out_dir / "result.json"
    if not res_path.is_file():
        raise RuntimeError(f"rig job failed (rc={proc.returncode}):\n{proc.stdout[-1500:]}")
    res = json.loads(res_path.read_text(encoding="utf-8"))
    if not res.get("ok"):
        raise RuntimeError(f"rig job error:\n{res.get('error', proc.stdout[-1500:])}")

    files = list(res.get("files", []))
    tris = int(res.get("tris", 0))
    skin_qa = res.get("skin_qa") or {}
    if render:
        subtitle = (
            f"height {props['height']:.2f}m  |  {tris} tris  |  hash {skel_hash}  |  "
            f"style: {features['torso_garment']} / {features['shading']} / {features['head_style']}"
        )
        sheet = _compose_turnaround(out_dir, name, subtitle)
        if sheet is not None:
            files.append("turnaround.png")
    if rom:
        rom_sub = f"hash {skel_hash}  |  max_inf={skin_qa.get('max_influences', '?')}  |  unweighted={skin_qa.get('unweighted_verts', '?')}"
        rom_sheet = _compose_rom_sheet(out_dir, name, rom_sub)
        if rom_sheet is not None:
            files.append("rom_sheet.png")

    masks = {k: list(v) for k, v in BONE_MASKS.items()}
    cloth_bones = [b for b in joints if b not in BONE_NAMES and not b.startswith("forearm_twist_")]
    if cloth_bones:
        masks["cloth"] = cloth_bones

    report = {
        "ok": True,
        "name": name,
        "skeleton_hash": skel_hash,
        "proportions": props,
        "features": features,
        "extensions": extensions,
        "bones": list(joints.keys()),
        "bone_count": len(joints),
        "bone_masks": masks,
        "arm_reach_m": round(props["upper_arm"] + props["lower_arm"], 4),
        "skin_qa": skin_qa,
        "files": files,
        "tris": tris,
    }
    (out_dir / "rig_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
