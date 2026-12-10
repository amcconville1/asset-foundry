"""Animation schema, cycles/swings/retarget/compose, QA, elbow poles, anim-check, sheets, and baker."""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from _helpers import exec_ast_defs, function_calls, parse_glb, read_glb_accessor, write_minimal_glb
from foundry import anim, blender_run, cli
from foundry.anim import check as anim_check, generators, qa, sheet as anim_sheet, spec as anim_spec
from foundry.rig import humanoid

REPO_ROOT = Path(__file__).resolve().parents[1]


def _quat_z(deg: float) -> list[float]:
    r = math.radians(deg) * 0.5
    return [math.cos(r), 0.0, 0.0, math.sin(r)]


def _dist3(a: list[float] | tuple[float, ...], b: list[float] | tuple[float, ...]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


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
        t = 0.0 if k1["f"] == k0["f"] else (f - k0["f"]) / (k1["f"] - k0["f"])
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


# ---------------------------------------------------------------------------
# 1. Strict schema, poses, events, root motion, cycles, swings, retarget, compose
# ---------------------------------------------------------------------------


def test_examples_anim_basic_validates_strictly():
    ex_path = REPO_ROOT / "examples" / "anim_basic.json"
    spec = json.loads(ex_path.read_text(encoding="utf-8-sig"))
    validated = anim.validate_anim_spec(spec, base_dir=ex_path.parent)
    assert validated["name"] == "basic_moves"
    assert len(validated["clips"]) >= 2


def test_strict_schema_rejects_unknown_top_clip_and_keyframe_keys():
    # Unknown top-level key
    with pytest.raises(ValueError, match="unknown key.*allowed"):
        anim.validate_anim_spec({
            "rig": "r.glb",
            "bogus_top": 1,
            "clips": [{"name": "A", "kind": "additive", "frames": 10}],
        })

    # Unknown clip-level key (e.g. old stale 'stride' instead of 'stride_length')
    with pytest.raises(ValueError, match="unknown key.*stride.*allowed"):
        anim.validate_anim_spec({
            "rig": "r.glb",
            "clips": [{"name": "Walk", "kind": "cycle", "frames": 24, "stride": 0.7}],
        })

    # Unknown keyframe-level key (e.g. old stale 'pelvis_drop' instead of 'drop')
    with pytest.raises(ValueError, match="unknown key.*pelvis_drop.*allowed"):
        anim.validate_anim_spec({
            "rig": "r.glb",
            "clips": [
                {
                    "name": "Guard",
                    "kind": "poses",
                    "frames": 20,
                    "keys": [
                        {"f": 0, "pelvis_drop": 0.05},
                        {"f": 20, "drop": 0.05},
                    ],
                }
            ],
        })


def test_shared_pose_presets_merge_with_overrides():
    spec = {
        "rig": "r.glb",
        "poses": {
            "guard": {
                "drop": 0.06,
                "twist": -12.0,
                "hand_r": [0.28, 0.36, 1.18],
                "aim_r": [0.15, 0.55, 0.82],
            }
        },
        "clips": [
            {
                "name": "Guard_Idle",
                "kind": "poses",
                "frames": 30,
                "keys": [
                    {"f": 0, "pose": "guard"},
                    {"f": 15, "pose": "guard", "drop": 0.08},
                    {"f": 30, "pose": "guard"},
                ],
            }
        ],
    }
    validated = anim.validate_anim_spec(spec)
    keys = validated["clips"][0]["keys"]
    assert keys[0]["drop"] == pytest.approx(0.06)
    assert keys[0]["twist"] == pytest.approx(-12.0)
    assert keys[1]["drop"] == pytest.approx(0.08)
    assert keys[1]["twist"] == pytest.approx(-12.0)
    assert "pose" not in keys[0]

    # Unknown pose name fails with fixable message
    bad = json.loads(json.dumps(spec))
    bad["clips"][0]["keys"][0]["pose"] = "nonexistent"
    with pytest.raises(ValueError, match="unknown pose 'nonexistent'.*guard"):
        anim.validate_anim_spec(bad)


def test_events_validation_and_normalization():
    spec = {
        "rig": "r.glb",
        "fps": 30,
        "clips": [
            {
                "name": "Slash",
                "kind": "swing",
                "frames": 30,
                "events": [
                    {"frame": 9, "name": "hit_start", "data": {"damage_scale": 1.0}},
                    {"frame": 15, "name": "hit_end"},
                ],
            }
        ],
    }
    validated = anim.validate_anim_spec(spec)
    evs = validated["clips"][0]["events"]
    assert len(evs) == 2
    assert evs[0]["time_s"] == pytest.approx(0.3)
    assert evs[0]["fraction"] == pytest.approx(0.3)
    assert evs[0]["data"] == {"damage_scale": 1.0}
    assert evs[1]["time_s"] == pytest.approx(0.5)

    # Out of range event frame
    bad = json.loads(json.dumps(spec))
    bad["clips"][0]["events"] = [{"frame": 31, "name": "late"}]
    with pytest.raises(ValueError, match="outside \\[0, 30\\]"):
        anim.validate_anim_spec(bad)


def test_root_motion_validation():
    spec = {
        "rig": "r.glb",
        "clips": [
            {"name": "Walk", "kind": "cycle", "frames": 24, "root_motion": "extract_root"},
        ],
    }
    validated = anim.validate_anim_spec(spec)
    assert validated["clips"][0]["root_motion"] == "extract_root"

    spec["clips"][0]["root_motion"] = "teleport"
    with pytest.raises(ValueError, match="invalid root_motion"):
        anim.validate_anim_spec(spec)


def test_anim_rig_override_resolves_against_cwd(tmp_path, monkeypatch):
    spec_dir = tmp_path / "work"
    deliver_dir = tmp_path / "deliver"
    spec_dir.mkdir()
    deliver_dir.mkdir()
    rig = deliver_dir / "rig.glb"
    rig.write_bytes(b"glb")
    monkeypatch.chdir(tmp_path)
    spec = {
        "name": "t",
        "rig": "unused.glb",
        "clips": [{"name": "Walk", "kind": "cycle", "frames": 24, "stride_length": 0.6, "lift_height": 0.1}],
    }
    validated = anim_spec.validate_anim_spec(spec, base_dir=spec_dir, rig_override="deliver/rig.glb")
    assert Path(validated["rig"]).resolve() == rig.resolve()


def test_cycle_expansion_produces_seamless_loop():
    spec = {
        "name": "test_pack",
        "rig": "dummy.glb",
        "clips": [
            {
                "name": "Run_Armed",
                "kind": "cycle",
                "frames": 24,
                "stride_length": 0.62,
                "carry_hand_r": [0.30, 0.20, 1.15],
                "carry_aim_r": [0.15, 0.85, 0.45],
                "two_handed_grip": 0.22,
            }
        ],
    }
    validated = anim.validate_anim_spec(spec)
    keys = validated["clips"][0]["keys"]
    assert len(keys) >= 13
    assert keys[0]["f"] == 0 and keys[-1]["f"] == 24
    # First and last keyframe match for seamless looping
    assert keys[0]["step"] == keys[-1]["step"]
    assert keys[0]["drop"] == keys[-1]["drop"]
    assert keys[0]["hand_r"] == keys[-1]["hand_r"]
    assert keys[0]["two_handed_grip"] == 0.22


def test_swing_expansion_sweeps_circular_outward_arc():
    spec = {
        "name": "swing_pack",
        "rig": "dummy.glb",
        "clips": [
            {
                "name": "Cleave_A",
                "kind": "swing",
                "frames": 20,
                "arc_center": [0.0, 0.08, 1.15],
                "arc_radius": 0.36,
                "arc_start_deg": 75.0,
                "arc_end_deg": -70.0,
                "two_handed_grip": 0.18,
            }
        ],
    }
    validated = anim.validate_anim_spec(spec)
    keys = validated["clips"][0]["keys"]
    assert len(keys) == 21
    assert keys[0]["f"] == 0 and keys[-1]["f"] == 20
    # Mid-swing passes OUTWARD in front of the torso (forward >= 0.38m), not through chest
    mid = keys[10]
    assert mid["hand_r"][1] > 0.36
    # End settles back to start guard
    assert keys[0]["hand_r"] == keys[-1]["hand_r"]


def test_expand_swing_respects_user_elbow_pole():
    spec = {
        "rig": "r.glb",
        "clips": [
            {
                "name": "Overhead",
                "kind": "swing",
                "frames": 12,
                "elbow_pole": {"R": [0.9, 0.0, 1.4], "L": [-0.9, 0.0, 1.4]},
            }
        ],
    }
    validated = anim.validate_anim_spec(spec)
    for k in validated["clips"][0]["keys"]:
        assert k["elbow"]["R"] == [0.9, 0.0, 1.4]
        assert k["elbow"]["L"] == [-0.9, 0.0, 1.4]


def test_anim_spec_rejects_bad_clips():
    with pytest.raises(ValueError, match="strictly increasing"):
        anim.validate_anim_spec({
            "rig": "r.glb",
            "clips": [{"name": "Bad", "kind": "poses", "frames": 10, "keys": [{"f": 5}, {"f": 5}]}],
        })
    with pytest.raises(ValueError, match="duplicate clip name"):
        anim.validate_anim_spec({
            "rig": "r.glb",
            "clips": [
                {"name": "A", "kind": "additive", "frames": 12},
                {"name": "A", "kind": "additive", "frames": 12},
            ],
        })


def test_retarget_spec_validation_and_preset_resolution(tmp_path):
    spec = {
        "name": "retarget_pack",
        "rig": "hero.glb",
        "clips": [
            {
                "name": "Run_Retarget",
                "kind": "retarget",
                "source": "mocap/run.bvh",
                "preset": "mixamo",
                "frames": 24,
                "loop": True,
                "start_frame": 5,
                "end_frame": 35,
                "loop_blend_frames": 4,
                "foot_lock": True,
                "speed_curve": [[0.0, 0.0], [0.5, 0.35], [1.0, 1.0]],
            }
        ],
    }
    validated = anim.validate_anim_spec(spec, base_dir=tmp_path)
    c = validated["clips"][0]
    assert c["kind"] == "retarget"
    assert c["source"].endswith("run.bvh")
    assert c["resolved_source_map"]["mixamorig:Hips"] == "pelvis"
    assert c["foot_lock"] is True

    # Unknown preset fails cleanly
    bad = json.loads(json.dumps(spec))
    bad["clips"][0]["preset"] = "unknown_rig"
    with pytest.raises(ValueError, match="unknown retarget preset"):
        anim.validate_anim_spec(bad, base_dir=tmp_path)


def test_compose_spec_validation_and_mask_resolution():
    spec = {
        "name": "compose_pack",
        "rig": "hero.glb",
        "clips": [
            {"name": "Walk_Base", "kind": "cycle", "frames": 24},
            {"name": "Mood_Tired", "kind": "additive", "frames": 24, "spine_bend": 12.0},
            {
                "name": "Walk_Tired",
                "kind": "compose",
                "base": "Walk_Base",
                "frames": 24,
                "loop": True,
                "layers": [
                    {"clip": "Mood_Tired", "mask": "upper_body", "weight": 0.75, "mode": "additive"},
                ],
            },
        ],
    }
    validated = anim.validate_anim_spec(spec)
    comp = validated["clips"][2]
    assert comp["kind"] == "compose"
    assert "spine_01" in comp["layers"][0]["bones"]
    assert "thigh_l" not in comp["layers"][0]["bones"]

    # Referencing an undefined clip fails cleanly
    bad = json.loads(json.dumps(spec))
    bad["clips"][2]["layers"][0]["clip"] = "Does_Not_Exist"
    with pytest.raises(ValueError, match="earlier clip"):
        anim.validate_anim_spec(bad)


def test_time_warp_evaluation():
    curve = [[0.0, 0.0], [0.5, 0.25], [1.0, 1.0]]
    assert anim_spec.eval_time_warp(0.0, curve) == pytest.approx(0.0)
    assert anim_spec.eval_time_warp(0.25, curve) == pytest.approx(0.125)
    assert anim_spec.eval_time_warp(0.5, curve) == pytest.approx(0.25)
    assert anim_spec.eval_time_warp(0.75, curve) == pytest.approx(0.625)
    assert anim_spec.eval_time_warp(1.0, curve) == pytest.approx(1.0)
    assert anim_spec.eval_time_warp(0.4, None) == pytest.approx(0.4)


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


# ---------------------------------------------------------------------------
# 2. QA metrics & foot-slide attribution
# ---------------------------------------------------------------------------


def test_qa_clean_looping_clip_passes_with_zero_warnings():
    # 5 frames, seamless loop, feet stay planted at z=0.01, smooth 10-deg steps
    samples = {
        "pelvis_pos": [[0, 0, 0.95], [0, 0, 0.93], [0, 0, 0.95], [0, 0, 0.93], [0, 0, 0.95]],
        "foot_l_pos": [[0.1, 0, 0.01], [0.1, 0, 0.01], [0.1, 0.05, 0.12], [0.1, 0.02, 0.06], [0.1, 0, 0.01]],
        "foot_r_pos": [[-0.1, 0, 0.01], [-0.1, 0.05, 0.12], [-0.1, 0, 0.01], [-0.1, 0, 0.01], [-0.1, 0, 0.01]],
        "hand_r_pos": [[-0.2, -0.3, 1.1], [-0.2, -0.32, 1.12], [-0.2, -0.3, 1.1], [-0.2, -0.28, 1.08], [-0.2, -0.3, 1.1]],
        "min_z": [0.01, 0.01, 0.01, 0.01, 0.01],
        "bone_quats": {
            "spine_01": [_quat_z(0), _quat_z(10), _quat_z(0), _quat_z(-10), _quat_z(0)],
        },
    }
    res = qa.evaluate_clip_qa(samples, loop=True)
    assert res["loop_seam_pos_m"] == pytest.approx(0.0, abs=1e-4)
    assert res["loop_seam_rot_deg"] == pytest.approx(0.0, abs=1e-2)
    assert res["foot_slide_m"] == pytest.approx(0.0, abs=1e-4)
    assert res["floor_penetration_m"] == pytest.approx(0.0, abs=1e-4)
    assert res["max_rot_step_deg"] == pytest.approx(10.0, abs=0.2)
    assert res["pop_frames"] == []
    assert res["qa_warnings"] == []


def test_qa_detects_loop_seam_foot_slide_penetration_and_rotation_pop():
    samples = {
        "pelvis_pos": [[0, 0, 0.95], [0, 0, 0.90], [0, 0.12, 0.95]],
        "foot_l_pos": [[0.1, 0.0, 0.005], [0.1, 0.08, 0.005], [0.1, 0.08, 0.005]],
        "foot_r_pos": [[-0.1, 0.0, 0.005], [-0.1, 0.0, -0.03], [-0.1, 0.0, 0.005]],
        "hand_r_pos": [[0, 0, 1.1], [0, 0, 1.1], [0, 0, 1.1]],
        "min_z": [0.005, -0.03, 0.005],
        "bone_quats": {
            "upper_arm_r": [_quat_z(0), _quat_z(95), _quat_z(30)],
        },
    }
    res = qa.evaluate_clip_qa(samples, loop=True)
    assert res["loop_seam_pos_m"] >= 0.11
    assert res["loop_seam_rot_deg"] == pytest.approx(30.0, abs=0.2)
    assert res["foot_slide_m"] >= 0.079
    assert res["floor_penetration_m"] == pytest.approx(0.03, abs=1e-4)
    assert res["max_rot_step_deg"] == pytest.approx(95.0, abs=0.2)
    assert 1 in res["pop_frames"]
    assert res["pop_details"][0]["bone"] == "upper_arm_r"
    assert res["pop_details"][0]["frame"] == 1
    assert any("upper_arm_r" in w for w in res["qa_warnings"])
    assert len(res["qa_warnings"]) >= 4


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


# ---------------------------------------------------------------------------
# 3. Cross-body auto elbow pole, arm clamp & anim_job AST parity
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


def test_anim_job_elbow_pole_parity_and_wiring():
    anim_job_path = REPO_ROOT / "foundry" / "blender_side" / "anim_job.py"
    ns = exec_ast_defs(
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

    calls = function_calls(anim_job_path, "bake_ik_clip")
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


# ---------------------------------------------------------------------------
# 4. anim-check, channel stripping, anim sheets, motion generators & baker
# ---------------------------------------------------------------------------


def test_cli_anim_check_runs_without_blender_or_out(tmp_path, capsys):
    spec_p = tmp_path / "anim.json"
    spec_p.write_text(
        json.dumps({
            "name": "check_pack",
            "rig": "missing_ok_in_check.glb",
            "fps": 30,
            "poses": {"ready": {"drop": 0.05, "hand_r": [0.25, 0.30, 1.15]}},
            "clips": [
                {
                    "name": "Idle",
                    "kind": "poses",
                    "frames": 20,
                    "keys": [{"f": 0, "pose": "ready"}, {"f": 20, "pose": "ready"}],
                    "events": [{"frame": 10, "name": "breath_peak"}],
                }
            ],
        }),
        encoding="utf-8",
    )
    rc = cli.main(["anim", str(spec_p), "--check"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "PASS" in out and "Idle" in out and "1 event" in out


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


def test_anim_check_passes_clean_compatible_glb(tmp_path):
    rig_glb = write_minimal_glb(
        tmp_path / "rig.glb",
        {
            "asset": {"version": "2.0"},
            "nodes": [{"name": "root"}, {"name": "pelvis"}, {"name": "spine_01"}, {"name": "hand_r"}],
            "skins": [{"joints": [0, 1, 2, 3]}],
        },
    )
    anim_glb = write_minimal_glb(
        tmp_path / "animations.glb",
        {
            "asset": {"version": "2.0"},
            "nodes": [{"name": "root"}, {"name": "pelvis"}, {"name": "spine_01"}, {"name": "hand_r"}],
            "animations": [
                {
                    "name": "Slash",
                    "channels": [
                        {"sampler": 0, "target": {"node": 1, "path": "translation"}},
                        {"sampler": 0, "target": {"node": 2, "path": "rotation"}},
                        {"sampler": 0, "target": {"node": 3, "path": "rotation"}},
                    ],
                    "samplers": [{"input": 0, "output": 0}],
                }
            ],
        },
    )
    res = anim_check.check_anim_compatibility(rig_glb, anim_glb)
    assert res["ok"] is True
    assert res["errors"] == []
    assert res["warnings"] == []
    assert len(res["clips"]) == 1 and res["clips"][0]["name"] == "Slash"


def test_anim_check_catches_missing_bones_scale_and_non_pelvis_translation(tmp_path):
    rig_glb = write_minimal_glb(
        tmp_path / "rig.glb",
        {
            "asset": {"version": "2.0"},
            "nodes": [{"name": "root"}, {"name": "pelvis"}, {"name": "hand_r"}],
            "skins": [{"joints": [0, 1, 2]}],
        },
    )
    anim_glb = write_minimal_glb(
        tmp_path / "bad_anims.glb",
        {
            "asset": {"version": "2.0"},
            "nodes": [{"name": "root"}, {"name": "pelvis"}, {"name": "hand_r"}, {"name": "ghost_bone"}],
            "animations": [
                {
                    "name": "Broken",
                    "channels": [
                        {"sampler": 0, "target": {"node": 3, "path": "rotation"}},
                        {"sampler": 0, "target": {"node": 2, "path": "translation"}},
                        {"sampler": 0, "target": {"node": 1, "path": "scale"}},
                    ],
                    "samplers": [{"input": 0, "output": 0}],
                }
            ],
        },
    )
    res = anim_check.check_anim_compatibility(rig_glb, anim_glb)
    assert res["ok"] is False
    assert any("ghost_bone" in e for e in res["errors"])
    assert any("scale" in w for w in res["warnings"])
    assert any("hand_r" in w and "translation" in w for w in res["warnings"])


def test_cli_anim_check_command(tmp_path, capsys):
    rig_glb = write_minimal_glb(
        tmp_path / "rig.glb",
        {"asset": {"version": "2.0"}, "nodes": [{"name": "pelvis"}], "skins": [{"joints": [0]}]},
    )
    anim_glb = write_minimal_glb(
        tmp_path / "anims.glb",
        {
            "asset": {"version": "2.0"},
            "nodes": [{"name": "pelvis"}],
            "animations": [
                {"name": "Idle", "channels": [{"sampler": 0, "target": {"node": 0, "path": "rotation"}}], "samplers": [{}]}
            ],
        },
    )
    rc = cli.main(["anim-check", str(rig_glb), str(anim_glb)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "PASS" in out and "Idle" in out


def test_strip_glb_animation_channels_removes_scale_and_limb_translation(tmp_path):
    rig_glb = write_minimal_glb(
        tmp_path / "rig.glb",
        {
            "asset": {"version": "2.0"},
            "nodes": [{"name": "root"}, {"name": "pelvis"}, {"name": "hand_r"}],
            "skins": [{"joints": [0, 1, 2]}],
        },
    )
    anim_glb = write_minimal_glb(
        tmp_path / "noisy.glb",
        {
            "asset": {"version": "2.0"},
            "nodes": [{"name": "root"}, {"name": "pelvis"}, {"name": "hand_r"}],
            "animations": [
                {
                    "name": "CleanMe",
                    "channels": [
                        {"sampler": 0, "target": {"node": 1, "path": "translation"}},
                        {"sampler": 0, "target": {"node": 1, "path": "scale"}},
                        {"sampler": 0, "target": {"node": 2, "path": "rotation"}},
                        {"sampler": 0, "target": {"node": 2, "path": "translation"}},
                        {"sampler": 0, "target": {"node": 2, "path": "scale"}},
                    ],
                    "samplers": [{"input": 0, "output": 0}],
                }
            ],
        },
    )
    removed = anim_check.strip_glb_animation_channels(anim_glb)
    assert removed == 3
    res = anim_check.check_anim_compatibility(rig_glb, anim_glb)
    assert res["ok"] is True
    assert res["warnings"] == []
    assert res["clips"][0]["channels"] == 2


def test_sheet_draws_dual_views_and_arc_trail_overlay(tmp_path):
    from PIL import Image

    rdir = tmp_path / "renders"
    rdir.mkdir()
    for name in ("Swing_f00.png", "Swing_f01.png", "Swing_side_f00.png", "Swing_side_f01.png"):
        Image.new("RGB", (128, 128), (40, 44, 52)).save(rdir / name)

    report = {
        "name": "overlay_demo",
        "fps": 30,
        "clips": [
            {
                "name": "Swing",
                "kind": "swing",
                "loop": False,
                "duration_s": 0.67,
                "contact_fraction": 0.5,
                "reach_warnings": [],
                "qa": {"loop_seam_pos_m": None, "foot_slide_m": 0.01, "floor_penetration_m": 0.0, "max_rot_step_deg": 18.0, "qa_warnings": []},
                "events": [{"frame": 10, "name": "hit_start", "time_s": 0.33, "fraction": 0.5}],
                "arc_uv": {"3/4": [[0.2, 0.3], [0.5, 0.5], [0.8, 0.7]]},
                "strip_frames": [
                    {"frame": 0, "time_s": 0.0, "file": "renders/Swing_f00.png", "view": "3/4"},
                    {"frame": 10, "time_s": 0.33, "file": "renders/Swing_f01.png", "view": "3/4"},
                ],
                "extra_views": {
                    "side": [
                        {"frame": 0, "time_s": 0.0, "file": "renders/Swing_side_f00.png", "view": "side"},
                        {"frame": 10, "time_s": 0.33, "file": "renders/Swing_side_f01.png", "view": "side"},
                    ]
                },
            }
        ],
    }
    sheet_path = anim_sheet.compose_anim_sheet(tmp_path, report, cell_px=128)
    assert sheet_path is not None and sheet_path.is_file()
    im = Image.open(sheet_path)
    # Dual view (3/4 + side) produces a taller strip than a single view
    assert im.size[1] > 280


def test_b4_motion_generator_license_guard_and_retarget_contract(tmp_path):
    commercial = generators.list_generators(commercial_only=True)
    assert all(g["commercial_ok"] for g in commercial)
    assert any(g["name"] == "video2mocap" for g in commercial)

    # Non-commercial generator rejected by default
    with pytest.raises(ValueError, match="non-commercial license"):
        generators.run_motion_generator(
            "wham_research", sys.executable, tmp_path, clip_name="Dodge", input_path="clip.mp4"
        )

    # Unknown generator rejected
    with pytest.raises(ValueError, match="unknown motion generator"):
        generators.run_motion_generator("magic_ai", sys.executable, tmp_path, clip_name="X", prompt="run")


def test_bake_animations_and_cli_surface_cycle_params_and_strips(tmp_path, monkeypatch, capsys):
    pil_img = pytest.importorskip("PIL.Image")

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
# 5. Live Blender animation integration tests
# ---------------------------------------------------------------------------


@pytest.mark.blender
def test_end_to_end_rig_and_anim_baker_in_blender(tmp_path):
    rig_dir = tmp_path / "rig"
    rig_spec = tmp_path / "rig.json"
    rig_spec.write_text(json.dumps({"name": "test_hero"}), encoding="utf-8")
    rc = cli.main(["rig", str(rig_spec), "--out", str(rig_dir), "--no-render"])
    assert rc == 0
    rig_glb = rig_dir / "rig.glb"
    assert rig_glb.is_file() and rig_glb.stat().st_size > 4000

    anim_dir = tmp_path / "anim"
    anim_spec_p = tmp_path / "anim.json"
    anim_spec_p.write_text(
        json.dumps({
            "name": "test_pack",
            "rig": str(rig_glb),
            "fps": 30,
            "clips": [
                {
                    "name": "Ready",
                    "kind": "poses",
                    "frames": 12,
                    "loop": True,
                    "keys": [
                        {"f": 0, "hand_r": [0.22, 0.30, 1.15], "aim_r": [0.0, 0.25, 0.96], "two_handed_grip": 0.22, "drop": 0.03},
                        {"f": 6, "hand_r": [0.22, 0.30, 1.17], "aim_r": [0.0, 0.25, 0.96], "two_handed_grip": 0.22, "drop": 0.02},
                        {"f": 12, "hand_r": [0.22, 0.30, 1.15], "aim_r": [0.0, 0.25, 0.96], "two_handed_grip": 0.22, "drop": 0.03},
                    ],
                },
                {
                    "name": "Run",
                    "kind": "cycle",
                    "frames": 20,
                    "stride_length": 0.54,
                    "carry_hand_r": [0.28, 0.18, 1.08],
                    "carry_aim_r": [0.35, -0.55, 0.72],
                    "two_handed_grip": 0.22,
                },
                {
                    "name": "State_Exhausted",
                    "kind": "additive",
                    "frames": 24,
                    "spine_bend": 14.0,
                    "head_pitch": 12.0,
                    "shoulder_drop": 8.0,
                    "breath_amp": 3.5,
                },
            ],
        }),
        encoding="utf-8",
    )
    rc = cli.main(["anim", str(anim_spec_p), "--out", str(anim_dir), "--frames-per-strip", "4"])
    assert rc == 0
    assert (anim_dir / "animations.glb").is_file()
    assert (anim_dir / "preview.glb").is_file()
    assert (anim_dir / "anim_sheet.png").is_file()
    rep = json.loads((anim_dir / "anim_report.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in rep["clips"]] == ["Ready", "Run", "State_Exhausted"]
    assert rep["clips"][2]["kind"] == "additive"


@pytest.mark.blender
def test_end_to_end_stage1_stage2_and_anim_check_in_blender(tmp_path):
    # 1. Build rig with --rom stress sheet
    rig_dir = tmp_path / "rig"
    rig_spec = tmp_path / "rig.json"
    rig_spec.write_text(json.dumps({"name": "stage2_hero"}), encoding="utf-8")
    assert cli.main(["rig", str(rig_spec), "--out", str(rig_dir), "--no-render", "--rom"]) == 0
    rig_rep = json.loads((rig_dir / "rig_report.json").read_text(encoding="utf-8"))
    assert len(rig_rep["skeleton_hash"]) == 16
    assert rig_rep["skin_qa"]["unweighted_verts"] == 0
    assert (rig_dir / "rom_sheet.png").is_file()
    rig_glb = rig_dir / "rig.glb"

    # 2. Bake base bundle (poses + cycle + additive + compose + events + dual views)
    anim1_dir = tmp_path / "anim1"
    anim1_spec = tmp_path / "anim1.json"
    anim1_spec.write_text(
        json.dumps({
            "name": "stage2_base",
            "rig": str(rig_glb),
            "fps": 30,
            "poses": {"guard": {"drop": 0.04, "hand_r": [0.24, 0.30, 1.15], "aim_r": [0.0, 0.4, 0.9]}},
            "clips": [
                {
                    "name": "Walk_Base",
                    "kind": "cycle",
                    "frames": 16,
                    "root_motion": "extract_root",
                    "events": [{"frame": 0, "name": "foot_l"}, {"frame": 8, "name": "foot_r"}],
                },
                {
                    "name": "Tired_Layer",
                    "kind": "additive",
                    "frames": 16,
                    "spine_bend": 12.0,
                },
                {
                    "name": "Walk_Tired",
                    "kind": "compose",
                    "base": "Walk_Base",
                    "frames": 16,
                    "loop": True,
                    "layers": [{"clip": "Tired_Layer", "mask": "upper_body", "weight": 0.8, "mode": "additive"}],
                },
            ],
        }),
        encoding="utf-8",
    )
    assert cli.main(["anim", str(anim1_spec), "--out", str(anim1_dir), "--frames-per-strip", "3", "--views", "3/4,side"]) == 0
    assert (anim1_dir / "events.json").is_file()
    assert (anim1_dir / "anim_sheet.png").is_file()
    rep1 = json.loads((anim1_dir / "anim_report.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in rep1["clips"]] == ["Walk_Base", "Tired_Layer", "Walk_Tired"]
    assert "qa" in rep1["clips"][0]
    assert "qa" in rep1["clips"][2]

    # 3. Verify pure-Python anim-check passes on the exported animations.glb
    assert cli.main(["anim-check", str(rig_glb), str(anim1_dir / "animations.glb")]) == 0

    # 4. Retarget Walk_Base from anim1/animations.glb onto the rig with time-warp & loop crossfade
    anim2_dir = tmp_path / "anim2"
    anim2_spec = tmp_path / "anim2.json"
    anim2_spec.write_text(
        json.dumps({
            "name": "stage2_retarget",
            "rig": str(rig_glb),
            "fps": 30,
            "clips": [
                {
                    "name": "Walk_Retargeted",
                    "kind": "retarget",
                    "source": str(anim1_dir / "animations.glb"),
                    "action": "Walk_Base",
                    "preset": "universal",
                    "frames": 16,
                    "loop": True,
                    "loop_blend_frames": 3,
                    "speed_curve": [[0.0, 0.0], [0.5, 0.4], [1.0, 1.0]],
                }
            ],
        }),
        encoding="utf-8",
    )
    assert cli.main(["anim", str(anim2_spec), "--out", str(anim2_dir), "--no-render"]) == 0
    assert (anim2_dir / "animations.glb").is_file()
    assert cli.main(["anim-check", str(rig_glb), str(anim2_dir / "animations.glb")]) == 0

    # 5. Regression test for PC-22: symmetric left/right arm targets at 0.54m from shoulder
    # must produce 0 reach warnings (lower_arm_l tail no longer chopped by socket_forearm_l)
    sym_dir = tmp_path / "anim_sym"
    sym_spec = tmp_path / "anim_sym.json"
    sym_spec.write_text(
        json.dumps({
            "name": "sym_reach",
            "rig": str(rig_glb),
            "fps": 30,
            "clips": [
                {
                    "name": "Sym_Guard",
                    "kind": "poses",
                    "frames": 8,
                    "loop": True,
                    "keys": [
                        {"f": 0, "hand_r": [0.22, 0.52, 1.48], "hand_l": [-0.22, 0.52, 1.48]},
                        {"f": 8, "hand_r": [0.22, 0.52, 1.48], "hand_l": [-0.22, 0.52, 1.48]},
                    ],
                }
            ],
        }),
        encoding="utf-8",
    )
    assert cli.main(["anim", str(sym_spec), "--out", str(sym_dir), "--no-render"]) == 0
    sym_rep = json.loads((sym_dir / "anim_report.json").read_text(encoding="utf-8"))
    assert sym_rep["clips"][0]["reach_warnings"] == []


@pytest.mark.blender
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
    doc, bin_data = parse_glb(rig_dir / "rig.glb")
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

    positions = read_glb_accessor(doc, bin_data, tunic_prim["attributes"]["POSITION"])
    joints0 = read_glb_accessor(doc, bin_data, tunic_prim["attributes"]["JOINTS_0"])
    weights0 = read_glb_accessor(doc, bin_data, tunic_prim["attributes"]["WEIGHTS_0"])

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

    over_keys = anim_spec.expand_cycle({"name": "OverReach2H", **over_clip})
    for fi, (pos, k) in enumerate(zip(over_elb, over_keys)):
        assert pos[1] <= -0.12, f"OverReach2H f{fi}: elbow_l_y={pos[1]:.4f} > -0.12 (inside chest depth)"
        assert pos[0] >= 0.04, f"OverReach2H f{fi}: elbow_l_x={pos[0]:.4f} < 0.04 (collapsed into chest midline)"
        hl_y = k["hand_r"][1] - k["aim_r"][1] * over_clip["two_handed_grip"]
        if hl_y >= 0.09:
            assert pos[0] >= 0.10, f"OverReach2H f{fi}: elbow_l_x={pos[0]:.4f} < 0.10 at hl_y={hl_y:.3f}"
    mean_x_over = sum(p[0] for p in over_elb) / len(over_elb)
    assert mean_x_over >= 0.12, f"OverReach2H mean elbow_l_x={mean_x_over:.4f} < 0.12"
