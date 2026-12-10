"""Tests for T-020: cross-body auto elbow poles, tunic hem skinning/clearance,
anim --check missing-rig warning, and foot_slide_m frame attribution."""

from __future__ import annotations

import ast
import json
import math
import struct
from pathlib import Path

import pytest

from foundry import blender_run, cli
from foundry.anim import qa, spec as anim_spec
from foundry.rig import humanoid

REPO_ROOT = Path(__file__).resolve().parents[1]


def _dist3(a: list[float] | tuple[float, ...], b: list[float] | tuple[float, ...]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _exec_ast_defs(src_path: Path, names: set[str], extra_globals: dict | None = None) -> dict:
    """Extract and exec top-level assignments/functions from a Blender script without importing bpy."""
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(src_path))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(t in names for t in targets):
                selected.append(node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in names:
            selected.append(node)
    mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict = {"math": math}
    if extra_globals:
        ns.update(extra_globals)
    exec(compile(mod, str(src_path), "exec"), ns)
    return ns


def _function_calls(src_path: Path, func_name: str) -> set[str]:
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(src_path))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            called: set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Name):
                        called.add(sub.func.id)
                    elif isinstance(sub.func, ast.Attribute):
                        called.add(sub.func.attr)
            return called
    raise AssertionError(f"function {func_name!r} not found in {src_path}")


# ---------------------------------------------------------------------------
# 1. Cross-body auto_elbow_pole & resolve_arm_pole_char
# ---------------------------------------------------------------------------


def test_auto_elbow_pole_behavior_symmetry_and_validation():
    # Neutral side hand returns exact default pole; rear cross-body (fwd_y <= -0.05) stays default
    assert anim_spec.auto_elbow_pole("L", [-0.28, 0.15, 1.05], two_handed=False) == [-0.55, -0.55, 1.15]
    assert anim_spec.auto_elbow_pole("L", [0.15, -0.08, 1.05], two_handed=True) == [-0.55, -0.55, 1.15]

    # Cross-body two-handed left hand biases forward while keeping outer X sign
    p_l = anim_spec.auto_elbow_pole("L", [0.15, 0.20, 1.05], two_handed=True)
    assert p_l[0] == -0.55
    assert p_l[1] > 0.0

    # Deep cross-body two-handed left hand sweeps strongly forward (>= +0.30)
    p_l_deep = anim_spec.auto_elbow_pole("L", [0.26, 0.20, 0.92], two_handed=True)
    assert p_l_deep[0] == -0.55
    assert p_l_deep[1] >= 0.30

    # Right cross-body symmetry
    p_r = anim_spec.auto_elbow_pole("R", [-0.15, 0.20, 1.05], two_handed=False)
    assert p_r[0] == 0.55
    assert p_r[1] > 0.0

    # Invalid side raises ValueError
    with pytest.raises(ValueError, match="unknown arm side"):
        anim_spec.auto_elbow_pole("X", [0.0, 0.2, 1.0])


def test_auto_elbow_pole_3d_continuity_x_and_y_sweeps():
    # Uniform 0.04m inward_x sweep [-0.28 .. +0.20] at fwd_y=0.20 for multiple up_z values
    xs = [round(-0.28 + 0.04 * i, 4) for i in range(13)]
    for up_z in (0.90, 1.05, 1.25):
        pts = [anim_spec.auto_elbow_pole("L", [x, 0.20, up_z], two_handed=True) for x in xs]
        for a, b in zip(pts, pts[1:]):
            assert _dist3(a, b) < 0.08, f"discontinuity in X sweep (z={up_z}): {a} -> {b}"

    # Uniform 0.02m fwd_y sweep through 0.0 [-0.08 .. +0.14] at inward_x=+0.15, up_z=1.05
    ys = [round(-0.08 + 0.02 * i, 4) for i in range(12)]
    pts_y = [anim_spec.auto_elbow_pole("L", [0.15, y, 1.05], two_handed=True) for y in ys]
    for a, b in zip(pts_y, pts_y[1:]):
        assert _dist3(a, b) < 0.09, f"discontinuity in Y sweep: {a} -> {b}"


def test_resolve_arm_pole_char_precedence_and_carry():
    hand_cross = [0.15, 0.20, 1.05]

    # Explicit per-key elbow overrides everything and does not use chest carry
    pole, use_carry = anim_spec.resolve_arm_pole_char(
        "L", hand_cross, elbows={"L": [-0.7, -0.2, 1.2]}, clip_poles={"L": [-0.6, -0.3, 1.1]}, two_handed=True
    )
    assert pole == [-0.7, -0.2, 1.2]
    assert use_carry is False

    # Explicit clip-level elbow_pole overrides auto and follows chest carry
    pole, use_carry = anim_spec.resolve_arm_pole_char(
        "L", hand_cross, elbows={}, clip_poles={"L": [-0.6, -0.3, 1.1]}, two_handed=True
    )
    assert pole == [-0.6, -0.3, 1.1]
    assert use_carry is True

    # Setting R only still auto-biases L with use_carry=True
    pole, use_carry = anim_spec.resolve_arm_pole_char(
        "L", hand_cross, elbows={"R": [0.7, -0.2, 1.2]}, clip_poles={"R": [0.6, -0.3, 1.1]}, two_handed=True
    )
    assert pole == anim_spec.auto_elbow_pole("L", hand_cross, two_handed=True)
    assert pole[1] > 0.0
    assert use_carry is True


def _solve_2bone_elbow(
    sh: tuple[float, float, float] | list[float],
    hand: tuple[float, float, float] | list[float],
    pole: tuple[float, float, float] | list[float],
    l1: float,
    l2: float,
) -> list[float]:
    """Analytic 2-bone IK elbow position in character space."""
    dv = [hand[i] - sh[i] for i in range(3)]
    d = math.sqrt(dv[0] ** 2 + dv[1] ** 2 + dv[2] ** 2)
    u = [c / d for c in dv]
    d_eff = max(abs(l1 - l2) + 1e-6, min(l1 + l2 - 1e-6, d))
    a = (l1 * l1 + d_eff * d_eff - l2 * l2) / (2.0 * d_eff)
    h = math.sqrt(max(0.0, l1 * l1 - a * a))

    pv = [pole[i] - sh[i] for i in range(3)]
    p_dot_u = pv[0] * u[0] + pv[1] * u[1] + pv[2] * u[2]
    p_perp = [pv[i] - p_dot_u * u[i] for i in range(3)]
    p_len = math.sqrt(p_perp[0] ** 2 + p_perp[1] ** 2 + p_perp[2] ** 2)
    n = [c / p_len for c in p_perp]
    return [sh[i] + a * u[i] + h * n[i] for i in range(3)]


def test_clamp_arm_hand_char_in_reach_neutral_cross_body_symmetry_and_validation():
    l1 = humanoid.DEFAULT_PROPORTIONS["upper_arm"]
    l2 = humanoid.DEFAULT_PROPORTIONS["lower_arm"]
    reach = l1 + l2  # 0.59

    # Zero side-effects on in-reach poses (d <= 0.95 * reach)
    sh_walk = (-0.22, 0.04, 1.44)
    hand_chest = (0.0, 0.10, 1.20)
    assert _dist3(sh_walk, hand_chest) < 0.95 * reach
    assert anim_spec.clamp_arm_hand_char("L", sh_walk, hand_chest, reach) == [0.0, 0.1, 1.2]

    hand_2h_in = (0.10, 0.22, 1.15)
    assert _dist3(sh_walk, hand_2h_in) < 0.95 * reach
    assert anim_spec.clamp_arm_hand_char("L", sh_walk, hand_2h_in, reach) == [0.1, 0.22, 1.15]

    # Neutral side over-reach clamps radially to exact 0.985 * reach
    hand_side = (-0.90, 0.10, 1.44)
    clamped_side = anim_spec.clamp_arm_hand_char("L", sh_walk, hand_side, reach)
    assert _dist3(sh_walk, clamped_side) == pytest.approx(0.985 * reach, abs=1e-3)
    raw_dir = [(hand_side[i] - sh_walk[i]) / _dist3(sh_walk, hand_side) for i in range(3)]
    clamped_dir = [(clamped_side[i] - sh_walk[i]) / _dist3(sh_walk, clamped_side) for i in range(3)]
    assert clamped_dir == pytest.approx(raw_dir, abs=1e-3)

    # Composed cross-body over-reach clearance (analytic 2-bone IK matching bake_ik_clip)
    hand_raw = (0.26, 0.1207, 0.9237)
    pole_l = anim_spec.auto_elbow_pole("L", hand_raw, two_handed=True)

    sh_rest = (-0.22, 0.0, 1.48)
    clamped_rest = anim_spec.clamp_arm_hand_char("L", sh_rest, hand_raw, reach)
    assert _dist3(sh_rest, clamped_rest) <= 0.925 * reach
    assert clamped_rest[1] >= 0.25
    elb_rest = _solve_2bone_elbow(sh_rest, clamped_rest, pole_l, l1, l2)
    assert elb_rest[1] >= 0.14
    assert elb_rest[0] <= -0.14

    clamped_walk = anim_spec.clamp_arm_hand_char("L", sh_walk, hand_raw, reach)
    elb_walk = _solve_2bone_elbow(sh_walk, clamped_walk, pole_l, l1, l2)
    assert elb_walk[1] >= 0.17
    assert elb_walk[0] <= -0.14

    # Symmetric right-arm mirror
    sh_rest_r = (0.22, 0.0, 1.48)
    hand_raw_r = (-0.26, 0.1207, 0.9237)
    clamped_rest_r = anim_spec.clamp_arm_hand_char("R", sh_rest_r, hand_raw_r, reach)
    assert clamped_rest_r == [-clamped_rest[0], clamped_rest[1], clamped_rest[2]]
    pole_r = anim_spec.auto_elbow_pole("R", hand_raw_r, two_handed=True)
    elb_rest_r = _solve_2bone_elbow(sh_rest_r, clamped_rest_r, pole_r, l1, l2)
    assert elb_rest_r[1] >= 0.14
    assert elb_rest_r[0] >= 0.14

    # Invalid side raises ValueError
    with pytest.raises(ValueError, match="unknown arm side"):
        anim_spec.clamp_arm_hand_char("X", sh_rest, hand_raw, reach)


def test_clamp_arm_hand_char_continuity_across_reach_trigger():
    sh = (-0.22, 0.0, 1.48)
    target = (0.26, 0.1207, 0.9237)
    reach = 0.59
    ray_d = _dist3(sh, target)
    ray_u = [(target[i] - sh[i]) / ray_d for i in range(3)]

    ds = [round(0.50 + 0.01 * i, 4) for i in range(25)]  # 0.50 .. 0.74 m
    pts = [
        anim_spec.clamp_arm_hand_char("L", sh, [sh[j] + ray_u[j] * d for j in range(3)], reach)
        for d in ds
    ]
    max_step = max(_dist3(a, b) for a, b in zip(pts, pts[1:]))
    assert max_step < 0.06, f"discontinuity across reach trigger: max_step={max_step:.4f}m"


# ---------------------------------------------------------------------------
# 2. Tunic hem skinning (compute_region_weights, isolate_hem_weights, hem_loft_rings)
# ---------------------------------------------------------------------------


def _default_deform_bones():
    joints = humanoid.compute_joints(humanoid.DEFAULT_PROPORTIONS)
    hip_z = float(joints["pelvis"]["head"][2])
    deform = [
        (name, tuple(float(c) for c in spec["head"]), tuple(float(c) for c in spec["tail"]))
        for name, spec in joints.items()
        if spec.get("deform", True)
    ]
    return deform, hip_z


def test_compute_region_weights_hem_isolation_and_vertical_profile():
    deform, hip_z = _default_deform_bones()

    # Left lower front skirt: isolated to thigh_l, strictly zero thigh_r
    wl = dict(humanoid.compute_region_weights((0.12, -0.14, hip_z - 0.18), humanoid.REG_HEM, deform, hip_z))
    assert len(wl) <= 4
    assert sum(wl.values()) == pytest.approx(1.0, abs=1e-6)
    assert wl.get("thigh_r", 0.0) == 0.0
    assert wl.get("thigh_l", 0.0) > 0.85
    assert wl.get("thigh_l", 0.0) > wl.get("pelvis", 0.0) + wl.get("spine_01", 0.0)

    # Right lower front skirt: isolated to thigh_r, strictly zero thigh_l
    wr = dict(humanoid.compute_region_weights((-0.12, -0.14, hip_z - 0.18), humanoid.REG_HEM, deform, hip_z))
    assert wr.get("thigh_l", 0.0) == 0.0
    assert wr.get("thigh_r", 0.0) > 0.85

    # Center lower hem: symmetric thigh_l / thigh_r blend
    wc = dict(humanoid.compute_region_weights((0.0, -0.14, hip_z - 0.18), humanoid.REG_HEM, deform, hip_z))
    assert abs(wc.get("thigh_l", 0.0) - wc.get("thigh_r", 0.0)) < 1e-6
    assert wc.get("thigh_l", 0.0) + wc.get("thigh_r", 0.0) > 0.80

    # Center upper hem: anchored to pelvis + spine_01
    wu = dict(humanoid.compute_region_weights((0.0, -0.12, hip_z + 0.02), humanoid.REG_HEM, deform, hip_z))
    torso_w = wu.get("pelvis", 0.0) + wu.get("spine_01", 0.0)
    thigh_w = wu.get("thigh_l", 0.0) + wu.get("thigh_r", 0.0)
    assert torso_w > thigh_w
    assert torso_w > 0.65


def test_isolate_hem_weights_post_smoothing_guard():
    # Strips contralateral thigh_r on left side and re-normalizes to 1.0
    res = humanoid.isolate_hem_weights({"thigh_l": 0.6, "pelvis": 0.2, "thigh_r": 0.2}, 0.08, humanoid.REG_HEM)
    assert "thigh_r" not in res
    assert sum(res.values()) == pytest.approx(1.0, abs=1e-6)
    assert res["thigh_l"] == pytest.approx(0.75, abs=1e-6)
    assert res["pelvis"] == pytest.approx(0.25, abs=1e-6)

    # Falls back to {"pelvis": 1.0} if only contralateral thigh was present
    fallback = humanoid.isolate_hem_weights({"thigh_r": 1.0}, 0.08, humanoid.REG_HEM)
    assert fallback == {"pelvis": 1.0}

    # Preserves midline vertices (|x| <= 0.02)
    mid_in = {"thigh_l": 0.45, "thigh_r": 0.45, "pelvis": 0.10}
    assert humanoid.isolate_hem_weights(mid_in, 0.01, humanoid.REG_HEM) == mid_in

    # Preserves non-hem vertices
    assert humanoid.isolate_hem_weights(mid_in, 0.08, humanoid.REG_TORSO) == mid_in


def test_hem_loft_rings_front_clearance_and_unchanged_open_styles():
    hip_z = 0.95
    hx, hy = 0.22, 0.14

    short_rings = humanoid.hem_loft_rings("short", hip_z, hx, hy)
    assert len(short_rings) == 3
    assert short_rings[0][0][1] == pytest.approx(-0.012)
    assert short_rings[0][0][1] < 0.0
    assert short_rings[0][2] == pytest.approx(hy * 1.22)

    skirt_rings = humanoid.hem_loft_rings("belted_skirt", hip_z, hx, hy)
    assert len(skirt_rings) == 3
    assert skirt_rings[0][0][1] == pytest.approx(-0.014)
    assert skirt_rings[0][0][1] < 0.0
    assert skirt_rings[0][2] == pytest.approx(hy * 1.28)

    split_rings = humanoid.hem_loft_rings("split_coat", hip_z, hx, hy)
    assert split_rings == [
        ((0.0, 0.014, hip_z - 0.38), hx * 1.30, hy * 1.24, {"square": 0.30}),
        ((0.0, 0.010, hip_z - 0.18), hx * 1.15, hy * 1.12, {"square": 0.32}),
        ((0.0, 0.004, hip_z + 0.03), hx * 1.01, hy * 1.00, {"square": 0.34}),
    ]

    sash_rings = humanoid.hem_loft_rings("asym_sash", hip_z, hx, hy)
    assert sash_rings == [
        ((0.025, 0.008, hip_z - 0.25), hx * 1.16, hy * 1.12, {"square": 0.28}),
        ((0.010, 0.006, hip_z - 0.10), hx * 1.08, hy * 1.06, {"square": 0.30}),
        ((0.000, 0.004, hip_z + 0.02), hx * 1.00, hy * 0.99, {"square": 0.32}),
    ]

    assert humanoid.hem_loft_rings("tucked", hip_z, hx, hy) == []


# ---------------------------------------------------------------------------
# 3. AST / exec parity & wiring checks against blender_side scripts
# ---------------------------------------------------------------------------


def test_anim_job_elbow_pole_parity_and_wiring():
    anim_job_path = REPO_ROOT / "foundry" / "blender_side" / "anim_job.py"
    ns = _exec_ast_defs(
        anim_job_path,
        {"DEFAULT_ELBOW_POLES", "auto_elbow_pole", "resolve_arm_pole_char", "clamp_arm_hand_char"},
    )
    assert ns["DEFAULT_ELBOW_POLES"] == anim_spec.DEFAULT_ELBOW_POLES

    samples = [
        ("L", [-0.28, 0.15, 1.05], False),
        ("L", [0.15, 0.20, 1.05], True),
        ("L", [0.26, 0.20, 0.92], True),
        ("R", [-0.15, 0.20, 1.05], False),
        ("L", [0.05, -0.02, 0.92], True),
    ]
    for side, hand, two_h in samples:
        assert ns["auto_elbow_pole"](side, hand, two_handed=two_h) == anim_spec.auto_elbow_pole(
            side, hand, two_handed=two_h
        )
        assert ns["resolve_arm_pole_char"](side, hand, two_handed=two_h) == anim_spec.resolve_arm_pole_char(
            side, hand, two_handed=two_h
        )

    assert ns["resolve_arm_pole_char"](
        "L", [0.15, 0.20, 1.05], elbows={"L": [-0.8, 0.0, 1.1]}
    ) == anim_spec.resolve_arm_pole_char("L", [0.15, 0.20, 1.05], elbows={"L": [-0.8, 0.0, 1.1]})
    assert ns["resolve_arm_pole_char"](
        "L", [0.15, 0.20, 1.05], clip_poles={"L": [-0.8, 0.0, 1.1]}
    ) == anim_spec.resolve_arm_pole_char("L", [0.15, 0.20, 1.05], clip_poles={"L": [-0.8, 0.0, 1.1]})

    clamp_samples = [
        ("L", (-0.22, 0.04, 1.44), (0.0, 0.10, 1.20), 0.59),          # in-reach
        ("L", (-0.22, 0.04, 1.44), (-0.90, 0.10, 1.44), 0.59),        # neutral over-reach
        ("L", (-0.22, 0.0, 1.48), (0.26, 0.1207, 0.9237), 0.59),      # left cross-body over-reach
        ("R", (0.22, 0.0, 1.48), (-0.26, 0.1207, 0.9237), 0.59),      # right cross-body over-reach
    ]
    for side, sh, hand, reach in clamp_samples:
        assert ns["clamp_arm_hand_char"](side, sh, hand, reach) == anim_spec.clamp_arm_hand_char(
            side, sh, hand, reach
        )

    calls = _function_calls(anim_job_path, "bake_ik_clip")
    assert "resolve_arm_pole_char" in calls
    assert "clamp_arm_hand_char" in calls

    # Verify bake_ik_clip still passes pre-clamp, pre-carry (hr_c / hl_c) into resolve_arm_pole_char
    tree = ast.parse(anim_job_path.read_text(encoding="utf-8"), filename=str(anim_job_path))
    bake_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "bake_ik_clip")
    hand_c_assigns = [
        n for n in ast.walk(bake_fn)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "hand_c" for t in n.targets)
    ]
    assert hand_c_assigns, "hand_c assignment not found in bake_ik_clip"
    hand_c_refs = {n.id for a in hand_c_assigns for n in ast.walk(a.value) if isinstance(n, ast.Name)}
    assert {"hr_c", "hl_c"} <= hand_c_refs
    assert "clamped_w" not in hand_c_refs and "hand_c_clamped" not in hand_c_refs

    pole_calls = [
        n for n in ast.walk(bake_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "resolve_arm_pole_char"
    ]
    assert len(pole_calls) == 1
    arg1_names = {n.id for n in ast.walk(pole_calls[0].args[1]) if isinstance(n, ast.Name)}
    assert "hand_c" in arg1_names
    assert "hand_c_clamped" not in arg1_names and "clamped_w" not in arg1_names


def test_rig_job_hem_helpers_parity_and_wiring():
    rig_job_path = REPO_ROOT / "foundry" / "blender_side" / "rig_job.py"
    ns = _exec_ast_defs(
        rig_job_path,
        {
            "REG_TORSO",
            "REG_HEAD",
            "REG_ARM_L",
            "REG_ARM_R",
            "REG_LEG_L",
            "REG_LEG_R",
            "REG_HEM",
            "REGION_BONES",
            "_point_seg_dist3",
            "compute_region_weights",
            "isolate_hem_weights",
            "hem_loft_rings",
        },
    )
    deform, hip_z = _default_deform_bones()

    for pt in (
        (0.12, -0.14, hip_z - 0.18),
        (-0.12, -0.14, hip_z - 0.18),
        (0.0, -0.14, hip_z - 0.18),
        (0.0, -0.12, hip_z + 0.02),
    ):
        assert ns["compute_region_weights"](pt, humanoid.REG_HEM, deform, hip_z) == humanoid.compute_region_weights(
            pt, humanoid.REG_HEM, deform, hip_z
        )

    assert ns["isolate_hem_weights"]({"thigh_l": 0.6, "thigh_r": 0.4}, 0.08, humanoid.REG_HEM) == (
        humanoid.isolate_hem_weights({"thigh_l": 0.6, "thigh_r": 0.4}, 0.08, humanoid.REG_HEM)
    )
    for style in ("tucked", "short", "belted_skirt", "split_coat", "asym_sash"):
        assert ns["hem_loft_rings"](style, hip_z, 0.22, 0.14) == humanoid.hem_loft_rings(style, hip_z, 0.22, 0.14)

    skin_calls = _function_calls(rig_job_path, "skin_body_to_armature")
    assert "compute_region_weights" in skin_calls
    assert "isolate_hem_weights" in skin_calls

    body_calls = _function_calls(rig_job_path, "build_sculpted_body")
    assert "hem_loft_rings" in body_calls


# ---------------------------------------------------------------------------
# 4. foundry anim --check missing-rig warning
# ---------------------------------------------------------------------------


def test_anim_check_warns_on_missing_rig_and_stays_clean_when_present(tmp_path, capsys):
    spec_file = tmp_path / "anim.json"
    spec_file.write_text(
        json.dumps({
            "name": "walk_test",
            "rig": "missing_rig.glb",
            "fps": 30,
            "clips": [{"name": "Walk", "kind": "cycle", "frames": 24}],
        }),
        encoding="utf-8",
    )

    # Missing spec-relative rig warns and returns 0
    rc = cli.main(["anim", str(spec_file), "--check"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "warning: rig not found" in out
    assert "relative to spec dir" in out

    # Missing --rig override warns with CWD note and returns 0
    missing_override = tmp_path / "override_missing.glb"
    rc = cli.main(["anim", str(spec_file), "--check", "--rig", str(missing_override)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "warning: rig not found" in out
    assert "from --rig, resolved relative to CWD" in out

    # Existing rig prints no missing-rig warning
    (tmp_path / "missing_rig.glb").write_bytes(b"glTF")
    rc = cli.main(["anim", str(spec_file), "--check"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "warning: rig not found" not in out


# ---------------------------------------------------------------------------
# 5. evaluate_clip_qa foot_slide_m foot & frame attribution
# ---------------------------------------------------------------------------


def test_evaluate_clip_qa_foot_slide_attribution_raw_in_place_and_zero():
    # Raw branch (in_place_cycle=False): slide on foot_r at later-sample frame i=3
    raw_samples = {
        "pelvis_pos": [[0, 0, 0.95]] * 5,
        "foot_l_pos": [[0.1, 0.0, 0.01]] * 5,
        "foot_r_pos": [
            [-0.1, 0.0, 0.01],
            [-0.1, 0.0, 0.01],
            [-0.1, 0.0, 0.01],
            [-0.1, 0.09, 0.01],  # i=3 slide = 0.09m
            [-0.1, 0.09, 0.01],
        ],
        "hand_r_pos": [[0, 0, 1.1]] * 5,
        "min_z": [0.01] * 5,
        "bone_quats": {},
    }
    res_raw = qa.evaluate_clip_qa(raw_samples, loop=False, in_place_cycle=False)
    assert res_raw["foot_slide_foot"] == "foot_r"
    assert res_raw["foot_slide_frame"] == 3
    assert any("(foot_r @ f3" in w for w in res_raw["qa_warnings"])

    # in_place_cycle=True branch: constant stance velocity (-0.02/frame) with outlier jump at i=4 on foot_l
    cyc_samples = {
        "pelvis_pos": [[0, 0, 0.95]] * 6,
        "foot_l_pos": [
            [0.1, 0.00, 0.01],
            [0.1, -0.02, 0.01],
            [0.1, -0.04, 0.01],
            [0.1, -0.06, 0.01],
            [0.1, -0.18, 0.01],  # i=4 delta=-0.12 vs median=-0.02 -> slide=0.10m
            [0.1, -0.20, 0.01],
        ],
        "foot_r_pos": [
            [-0.1, 0.00, 0.01],
            [-0.1, -0.02, 0.01],
            [-0.1, -0.04, 0.01],
            [-0.1, -0.06, 0.01],
            [-0.1, -0.08, 0.01],
            [-0.1, -0.10, 0.01],
        ],
        "hand_r_pos": [[0, 0, 1.1]] * 6,
        "min_z": [0.01] * 6,
        "bone_quats": {},
    }
    res_cyc = qa.evaluate_clip_qa(cyc_samples, loop=False, in_place_cycle=True)
    assert res_cyc["foot_slide_foot"] == "foot_l"
    assert res_cyc["foot_slide_frame"] == 4
    assert any("(foot_l @ f4" in w for w in res_cyc["qa_warnings"])

    # Zero-slide trajectory sets both to None
    zero_samples = {
        "pelvis_pos": [[0, 0, 0.95]] * 4,
        "foot_l_pos": [[0.1, 0.0, 0.01]] * 4,
        "foot_r_pos": [[-0.1, 0.0, 0.01]] * 4,
        "hand_r_pos": [[0, 0, 1.1]] * 4,
        "min_z": [0.01] * 4,
        "bone_quats": {},
    }
    res_zero = qa.evaluate_clip_qa(zero_samples, loop=False, in_place_cycle=False)
    assert res_zero["foot_slide_m"] == 0.0
    assert res_zero["foot_slide_frame"] is None
    assert res_zero["foot_slide_foot"] is None


# ---------------------------------------------------------------------------
# 5b. T-024: cycle dense sampling, vertical-contact QA guard, resolved_cycle_params,
#     and baker/CLI params + strip reporting
# ---------------------------------------------------------------------------


def _interp_cycle_foot_samples(keys: list[dict], frames: int) -> dict:
    """Linearly interpolate expanded cycle keyframe foot trajectories across integer frames 0..frames."""
    foot_l: list[list[float]] = []
    foot_r: list[list[float]] = []
    pelvis: list[list[float]] = []
    hand_r: list[list[float]] = []
    min_z: list[float] = []

    def _lerp3(a: list[float], b: list[float], t: float) -> list[float]:
        return [a[i] + (b[i] - a[i]) * t for i in range(3)]

    ki = 0
    for f in range(frames + 1):
        while ki + 1 < len(keys) and keys[ki + 1]["f"] < f:
            ki += 1
        k0 = keys[ki]
        k1 = keys[min(ki + 1, len(keys) - 1)]
        if k1["f"] == k0["f"]:
            t = 0.0
        else:
            t = (f - k0["f"]) / (k1["f"] - k0["f"])
        fl = _lerp3(k0["step"]["L"], k1["step"]["L"], t)
        fr = _lerp3(k0["step"]["R"], k1["step"]["R"], t)
        hr = _lerp3(k0["hand_r"], k1["hand_r"], t)
        drop = k0["drop"] + (k1["drop"] - k0["drop"]) * t
        sh0 = k0.get("shift", [0.0, 0.0])
        sh1 = k1.get("shift", [0.0, 0.0])
        pelvis.append([sh0[0] + (sh1[0] - sh0[0]) * t, sh0[1] + (sh1[1] - sh0[1]) * t, 0.95 - drop])
        foot_l.append(fl)
        foot_r.append(fr)
        hand_r.append(hr)
        min_z.append(min(fl[2], fr[2]))

    return {
        "pelvis_pos": pelvis,
        "foot_l_pos": foot_l,
        "foot_r_pos": foot_r,
        "hand_r_pos": hand_r,
        "min_z": min_z,
        "bone_quats": {},
    }


@pytest.mark.parametrize("frames", (20, 24, 28, 30, 32, 36, 48, 60))
def test_expand_cycle_dense_sampling_and_zero_false_foot_slide_across_frame_counts(frames):
    clip = {"name": "Walk", "kind": "cycle", "frames": frames, "loop": True}
    keys = anim_spec.expand_cycle(clip)

    assert len(keys) == min(frames, 48) + 1
    assert keys[0]["f"] == 0
    assert keys[-1]["f"] == frames

    # Exact loop closure on all pose channels
    for field in (
        "drop", "shift", "pelvis_twist", "pelvis_roll", "bend", "twist", "lean",
        "head_yaw", "head_pitch", "shoulder_drop", "step", "toes", "hand_r", "hand_l",
    ):
        assert keys[0][field] == keys[-1][field], f"loop closure mismatch on {field} for frames={frames}"

    samples = _interp_cycle_foot_samples(keys, frames)
    res = qa.evaluate_clip_qa(samples, loop=True, in_place_cycle=True)
    assert res["foot_slide_m"] < qa.FOOT_SLIDE_WARN_M, (
        f"false foot slide on default cycle frames={frames}: {res}"
    )
    assert res["qa_warnings"] == [], f"unexpected QA warnings on frames={frames}: {res['qa_warnings']}"


def test_evaluate_clip_qa_vertical_contact_guard():
    assert qa.GROUND_DZ_MAX_M == pytest.approx(0.010)

    # Descending swing-landing step (|dz| = 0.025 > 0.010, horizontal step 0.09 m) is NOT stance slide
    landing_samples = {
        "pelvis_pos": [[0, 0, 0.95]] * 4,
        "foot_l_pos": [
            [0.1, 0.00, 0.08],
            [0.1, 0.00, 0.025],
            [0.1, 0.09, 0.00],  # |dz| = 0.025 > GROUND_DZ_MAX_M -> excluded
            [0.1, 0.09, 0.00],  # flat stance, zero horizontal drift
        ],
        "foot_r_pos": [[-0.1, 0.0, 0.00]] * 4,
        "hand_r_pos": [[0, 0, 1.1]] * 4,
        "min_z": [0.0] * 4,
        "bone_quats": {},
    }
    res_land = qa.evaluate_clip_qa(landing_samples, loop=False, in_place_cycle=False)
    assert res_land["foot_slide_m"] == 0.0
    assert res_land["qa_warnings"] == []

    # Flat-ground slide (|dz| = 0.0 <= 0.010, horizontal step 0.09 m) MUST still be flagged
    flat_slide_samples = {
        "pelvis_pos": [[0, 0, 0.95]] * 4,
        "foot_l_pos": [
            [0.1, 0.00, 0.00],
            [0.1, 0.00, 0.00],
            [0.1, 0.09, 0.00],  # flat slide = 0.09 m
            [0.1, 0.09, 0.00],
        ],
        "foot_r_pos": [[-0.1, 0.0, 0.00]] * 4,
        "hand_r_pos": [[0, 0, 1.1]] * 4,
        "min_z": [0.0] * 4,
        "bone_quats": {},
    }
    res_flat = qa.evaluate_clip_qa(flat_slide_samples, loop=False, in_place_cycle=False)
    assert res_flat["foot_slide_m"] == pytest.approx(0.09)
    assert res_flat["foot_slide_foot"] == "foot_l"
    assert res_flat["foot_slide_frame"] == 2
    assert any("foot slide" in w for w in res_flat["qa_warnings"])


def test_resolved_cycle_params_defaults_overrides_and_two_handed():
    defaults = anim_spec.resolved_cycle_params({"name": "Walk", "kind": "cycle", "frames": 24})
    expected_keys = {
        "stride_length", "stride_width", "lift_height", "stance_duty",
        "hip_drop", "hip_bob", "hip_sway", "torso_lean", "torso_twist", "torso_roll",
        "pelvis_twist", "pelvis_roll", "arm_swing", "carry_bob_scale",
        "carry_sway_r", "carry_sway_l", "carry_aim_sway_deg", "shoulder_bob",
    }
    assert set(defaults.keys()) == expected_keys
    assert all(isinstance(v, float) for v in defaults.values())
    assert defaults["stride_length"] == 0.72
    assert defaults["stance_duty"] == 0.44
    assert defaults["carry_sway_r"] == 0.11

    two_h = anim_spec.resolved_cycle_params(
        {"name": "Walk2H", "kind": "cycle", "frames": 24, "two_handed_grip": 0.20, "stride_length": 0.64}
    )
    assert two_h["carry_sway_r"] == 0.055
    assert two_h["stride_length"] == 0.64

    explicit = anim_spec.resolved_cycle_params(
        {"name": "WalkCustom", "kind": "cycle", "frames": 24, "two_handed_grip": 0.20, "carry_sway_r": 0.09}
    )
    assert explicit["carry_sway_r"] == 0.09


def test_bake_animations_and_cli_surface_cycle_params_and_strips(tmp_path, monkeypatch, capsys):
    pil_img = pytest.importorskip("PIL.Image")
    import subprocess

    rig_glb = tmp_path / "rig.glb"
    rig_glb.write_bytes(b"glTF")
    spec_file = tmp_path / "anim.json"
    spec_file.write_text(
        json.dumps({
            "name": "locomotion",
            "rig": str(rig_glb),
            "fps": 30,
            "clips": [
                {"name": "Walk", "kind": "cycle", "frames": 24, "stride_length": 0.68},
                {"name": "Idle", "kind": "poses", "frames": 12, "keys": [{"f": 0, "drop": 0.04}, {"f": 12, "drop": 0.04}]},
            ],
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(blender_run, "find", lambda cfg=None: "fake-blender")

    def fake_run(exe, script, args, timeout=600.0):
        job = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        out_dir = Path(job["out_dir"])
        rdir = out_dir / "renders"
        rdir.mkdir(parents=True, exist_ok=True)
        clips_res = []
        for c in job["clips"]:
            f0 = rdir / f"{c['name']}_f00.png"
            pil_img.new("RGB", (64, 64), (70, 90, 110)).save(f0)
            clips_res.append({
                "name": c["name"],
                "kind": c["kind"],
                "loop": c["loop"],
                "duration_s": round(c["frames"] / job["fps"], 2),
                "reach_warnings": [],
                "strip_frames": [{"frame": 0, "time_s": 0.0, "file": f"renders/{f0.name}", "view": "3/4"}],
            })
        (out_dir / "result.json").write_text(
            json.dumps({"ok": True, "clips": clips_res, "files": ["animations.glb"]}),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess([], 0, "", None)

    monkeypatch.setattr(blender_run, "run", fake_run)

    out_dir = tmp_path / "out_anim"
    rc = cli.main(["anim", str(spec_file), "--out", str(out_dir)])
    assert rc == 0
    stdout = capsys.readouterr().out

    rep = json.loads((out_dir / "anim_report.json").read_text(encoding="utf-8"))
    by_name = {c["name"]: c for c in rep["clips"]}

    assert by_name["Walk"]["params"] == anim_spec.resolved_cycle_params(
        {"name": "Walk", "kind": "cycle", "frames": 24, "stride_length": 0.68}
    )
    assert "params" not in by_name["Idle"]
    assert by_name["Walk"]["strip"] == "strips/Walk.png"
    assert by_name["Idle"]["strip"] == "strips/Idle.png"
    assert "strips/Walk.png" in rep["files"]
    assert "strips/Idle.png" in rep["files"]

    look_line = f"  look: {out_dir / 'anim_sheet.png'}"
    walk_strip_line = f"  strip: {out_dir / 'strips/Walk.png'}"
    idle_strip_line = f"  strip: {out_dir / 'strips/Idle.png'}"
    assert look_line in stdout
    assert walk_strip_line in stdout
    assert idle_strip_line in stdout
    assert stdout.index(look_line) < stdout.index(walk_strip_line) < stdout.index(idle_strip_line)


# ---------------------------------------------------------------------------
# 6. Optional Blender integration check for all 3 visual fixes
# ---------------------------------------------------------------------------


def _has_blender() -> bool:
    try:
        blender_run.find()
        return True
    except blender_run.BlenderMissing:
        return False


def _read_glb_accessor(doc: dict, bin_data: bytes, acc_idx: int) -> list[tuple]:
    acc = doc["accessors"][acc_idx]
    bv = doc["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc["count"]
    ctype = acc["componentType"]
    fmt_map = {5126: ("f", 4), 5123: ("H", 2), 5121: ("B", 1), 5125: ("I", 4)}
    fmt, csize = fmt_map[ctype]
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    stride = bv.get("byteStride") or (ncomp * csize)
    out = []
    for i in range(count):
        vals = struct.unpack_from(f"<{ncomp}{fmt}", bin_data, offset + i * stride)
        if acc.get("normalized"):
            scale = 255.0 if ctype == 5121 else (65535.0 if ctype == 5123 else 1.0)
            vals = tuple(v / scale for v in vals)
        out.append(vals)
    return out


def _parse_glb(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    _magic, _ver, _total = struct.unpack_from("<III", data, 0)
    json_len, _jtype = struct.unpack_from("<II", data, 12)
    doc = json.loads(data[20 : 20 + json_len].decode("utf-8"))
    bin_off = 20 + json_len
    bin_len, _btype = struct.unpack_from("<II", data, bin_off)
    bin_data = data[bin_off + 8 : bin_off + 8 + bin_len]
    return doc, bin_data


@pytest.mark.skipif(not _has_blender(), reason="Blender not installed")
def test_blender_hem_skinning_clearance_and_two_handed_auto_elbow_pole(tmp_path):
    rig_dir = tmp_path / "rig"
    rig_spec = tmp_path / "rig.json"
    rig_spec.write_text(
        json.dumps({"name": "hem_hero", "features": {"hem_style": "short"}}),
        encoding="utf-8",
    )
    assert cli.main(["rig", str(rig_spec), "--out", str(rig_dir), "--no-render"]) == 0
    rig_rep = json.loads((rig_dir / "rig_report.json").read_text(encoding="utf-8"))
    assert rig_rep["skin_qa"]["unweighted_verts"] == 0
    assert rig_rep["skin_qa"]["over_4_verts"] == 0

    hip_z = float(rig_rep["proportions"]["hip_height"])
    doc, bin_data = _parse_glb(rig_dir / "rig.glb")
    nodes = doc["nodes"]
    skin_joints = [nodes[j]["name"] for j in doc["skins"][0]["joints"]]
    thigh_l_idx = skin_joints.index("thigh_l")
    thigh_r_idx = skin_joints.index("thigh_r")

    tunic_prim = None
    materials = doc.get("materials") or []
    for mesh in doc.get("meshes") or []:
        for prim in mesh.get("primitives") or []:
            mat_i = prim.get("material")
            if mat_i is not None and materials[mat_i].get("name") == "tunic":
                tunic_prim = prim
                break
    assert tunic_prim is not None, "tunic primitive not found in exported rig.glb"

    positions = _read_glb_accessor(doc, bin_data, tunic_prim["attributes"]["POSITION"])
    joints0 = _read_glb_accessor(doc, bin_data, tunic_prim["attributes"]["JOINTS_0"])
    weights0 = _read_glb_accessor(doc, bin_data, tunic_prim["attributes"]["WEIGHTS_0"])

    left_checked = 0
    right_checked = 0
    front_z_vals: list[float] = []
    for (x, y_gltf, z_gltf), js, ws in zip(positions, joints0, weights0):
        # glTF Y-up: y_gltf == Blender Z, z_gltf == -Blender Y (forward)
        wmap: dict[int, float] = {}
        for j, w in zip(js, ws):
            if w > 0.0:
                wmap[j] = wmap.get(j, 0.0) + w
        if hip_z - 0.22 <= y_gltf <= hip_z - 0.08:
            if x > 0.03:
                left_checked += 1
                assert wmap.get(thigh_r_idx, 0.0) == 0.0, f"left hem vert {(x, y_gltf, z_gltf)} leaked thigh_r={wmap.get(thigh_r_idx)}"
            elif x < -0.03:
                right_checked += 1
                assert wmap.get(thigh_l_idx, 0.0) == 0.0, f"right hem vert {(x, y_gltf, z_gltf)} leaked thigh_l={wmap.get(thigh_l_idx)}"
        if hip_z - 0.22 <= y_gltf <= hip_z - 0.17:
            front_z_vals.append(z_gltf)

    assert left_checked > 0 and right_checked > 0
    assert front_z_vals and max(front_z_vals) > 0.17, f"front hem extent too shallow: {max(front_z_vals):.4f}m"

    # Bake Auto, OldDefault, and aggressive cross-body OverReach2H walk cycles in one foundry anim call
    anim_dir = tmp_path / "anim"
    anim_spec_file = tmp_path / "anim.json"
    base_clip = {
        "kind": "cycle",
        "frames": 24,
        "loop": True,
        "stride_length": 0.56,
        "stance_duty": 0.52,
        "lift_height": 0.12,
        "carry_hand_r": [0.22, 0.21, 1.16],
        "carry_aim_r": [0.28, 0.20, 0.94],
        "two_handed_grip": 0.14,
    }
    over_clip = {
        "kind": "cycle",
        "frames": 24,
        "loop": True,
        "stride_length": 0.56,
        "stance_duty": 0.52,
        "lift_height": 0.12,
        "carry_hand_r": [0.26, 0.22, 1.12],
        "carry_aim_r": [0.0, 0.45, 0.89],
        "two_handed_grip": 0.22,
    }
    anim_spec_file.write_text(
        json.dumps({
            "name": "two_hand_compare",
            "rig": str(rig_dir / "rig.glb"),
            "fps": 30,
            "clips": [
                {"name": "Auto", **base_clip},
                {"name": "OldDefault", **base_clip, "elbow_pole": {"L": [-0.55, -0.55, 1.15]}},
                {"name": "OverReach2H", **over_clip},
            ],
        }),
        encoding="utf-8",
    )
    assert cli.main(["anim", str(anim_spec_file), "--out", str(anim_dir), "--no-render"]) == 0

    anim_rep = json.loads((anim_dir / "anim_report.json").read_text(encoding="utf-8"))
    auto_rep = next(c for c in anim_rep["clips"] if c["name"] == "Auto")
    assert auto_rep["reach_warnings"] == []
    assert auto_rep["qa"]["qa_warnings"] == []

    over_rep = next(c for c in anim_rep["clips"] if c["name"] == "OverReach2H")
    assert len(over_rep["reach_warnings"]) > 0, "expected honest reach_warnings on over-reaching two-handed clip"

    assert cli.main(["anim-check", str(rig_dir / "rig.glb"), str(anim_dir / "animations.glb")]) == 0

    raw_res = json.loads((anim_dir / "result.json").read_text(encoding="utf-8"))
    by_name = {c["name"]: c for c in raw_res["clips"]}
    auto_elb = by_name["Auto"]["qa_samples"]["elbow_l_pos"]
    old_elb = by_name["OldDefault"]["qa_samples"]["elbow_l_pos"]
    over_elb = by_name["OverReach2H"]["qa_samples"]["elbow_l_pos"]
    assert len(auto_elb) == 25 and len(old_elb) == 25 and len(over_elb) == 25
    mean_y_auto = sum(p[1] for p in auto_elb) / len(auto_elb)
    mean_y_old = sum(p[1] for p in old_elb) / len(old_elb)
    # In Blender world space, -Y is forward, so smaller Y is strictly more forward
    assert mean_y_auto <= mean_y_old - 0.05, (
        f"Auto left elbow not moved forward enough: mean_y_auto={mean_y_auto:.4f}, mean_y_old={mean_y_old:.4f}"
    )

    # Every frame of OverReach2H must clear front chest plane (y <= -0.12) and stay positive outside chest midline;
    # with the spec's exact constants (t_y=(fwd_y+0.05)/0.22, t_fwd=(fwd_y+0.05)/0.15, x_bias=0.10), all forward-carry
    # frames (hl_y >= 0.09) keep elbow_l_x >= 0.10 and cycle mean_x >= 0.12 (pre-change Auto collapsed to [-0.003, +0.083]),
    # while the 7 back-sway frames where expand_cycle pulls hand_l back to fwd_y in [0.034, 0.074] under +20 deg torso
    # twist dip to x in [0.043, 0.088].
    over_keys = anim_spec.expand_cycle({"name": "OverReach2H", **over_clip})
    for fi, (pos, k) in enumerate(zip(over_elb, over_keys)):
        assert pos[1] <= -0.12, f"OverReach2H f{fi}: elbow_l_y={pos[1]:.4f} > -0.12 (inside chest depth)"
        assert pos[0] >= 0.04, f"OverReach2H f{fi}: elbow_l_x={pos[0]:.4f} < 0.04 (collapsed into chest midline)"
        hl_y = k["hand_r"][1] - k["aim_r"][1] * over_clip["two_handed_grip"]
        if hl_y >= 0.09:
            assert pos[0] >= 0.10, f"OverReach2H f{fi}: elbow_l_x={pos[0]:.4f} < 0.10 at hl_y={hl_y:.3f}"
    mean_x_over = sum(p[0] for p in over_elb) / len(over_elb)
    assert mean_x_over >= 0.12, f"OverReach2H mean elbow_l_x={mean_x_over:.4f} < 0.12"
