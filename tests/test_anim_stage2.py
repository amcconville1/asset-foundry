"""Tests for Stage 2: retarget & compose clip specs, bone-map presets, time-warp math, and Blender round-trip."""

from __future__ import annotations

import json

import pytest

from foundry import anim, blender_run, cli
from foundry.anim import spec as anim_spec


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


def _has_blender() -> bool:
    try:
        blender_run.find()
        return True
    except blender_run.BlenderMissing:
        return False


@pytest.mark.skipif(not _has_blender(), reason="Blender not installed")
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
