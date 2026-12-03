"""Tests for backlog items B1-B5: animation rounds & frame marks, twist/cloth rig extensions,
animation bench suite & limits, GPU motion generator contract, and non-humanoid rig archetypes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from foundry import anim, catalog as cat_mod, marks, rig, rounds
from foundry.anim import generators
from foundry.bench import measure, suite as bench_suite
from foundry.rig import archetypes


def test_b1_animation_round_frame_marks_feedback_and_export(tmp_path):
    cat = cat_mod.Catalog(tmp_path / "catalog")
    cat.create("sword_moves", "animation", "snappy two-handed slashes")
    r_data = cat.new_round(
        "sword_moves",
        "two timing takes",
        [
            {
                "name": "fast_slash",
                "brief": "fast windup",
                "rig": "hero.glb",
                "clips": [{"name": "Slash", "kind": "swing", "frames": 20}],
            },
            {
                "name": "heavy_slash",
                "brief": "heavy windup",
                "rig": "hero.glb",
                "clips": [{"name": "Slash", "kind": "swing", "frames": 30}],
            },
        ],
    )
    assert r_data["variants"] == ["r1-A", "r1-B"]

    # Simulate built artifacts + frame-pinned mark (no parts.json needed!)
    for vid in r_data["variants"]:
        vdir = cat.variant_dir("sword_moves", vid)
        (vdir / "animations.glb").write_bytes(b"glTF")
        (vdir / "events.json").write_text(json.dumps({"clips": {"Slash": []}}), encoding="utf-8")
        (vdir / "sheet.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        (vdir / "report.json").write_text(json.dumps({"ok": True, "kind": "animation", "stats": {"clips": 1}}), encoding="utf-8")
    cat.set_status("sword_moves", 1, "built")
    cat.submit("sword_moves", 1)

    cat.set_verdict(
        "sword_moves",
        "r1-A",
        "ana",
        "use",
        comment="good snap",
        marks=[{"kind": "frame", "n": 1, "clip": "Slash", "frame": 12, "note": "hold peak 1 frame longer"}],
    )
    cat.set_status("sword_moves", 1, "reviewed")

    fb = rounds.feedback(cat, "sword_moves", 1)
    txt = rounds.feedback_text(fb)
    assert "Slash @ f12" in txt
    assert "hold peak 1 frame longer" in txt

    exp_dir = tmp_path / "export"
    manifest = cat.export("sword_moves", exp_dir, close=True)
    assert len(manifest["variants"]) == 1
    assert "animations.glb" in manifest["variants"][0]["files"]
    assert "events.json" in manifest["variants"][0]["files"]
    assert (exp_dir / "r1-A" / "animations.glb").is_file()


def test_b2_rig_twist_bones_and_cloth_chains_preserve_core_bones():
    props = rig.validate_proportions({})
    joints = rig.compute_joints(
        props,
        extensions={"forearm_twist": True, "cloth_chains": ["cape", "hair"]},
    )
    # All 29 universal bones still intact
    assert set(rig.BONE_NAMES).issubset(set(joints.keys()))
    assert "forearm_twist_l" in joints and joints["forearm_twist_l"]["parent"] == "lower_arm_l"
    assert "forearm_twist_r" in joints and joints["forearm_twist_r"]["parent"] == "lower_arm_r"
    assert "cape_01" in joints and joints["cape_01"]["parent"] == "spine_03"
    assert "cape_03" in joints and joints["cape_03"]["parent"] == "cape_02"
    assert "hair_02" in joints and joints["hair_02"]["parent"] == "hair_01"

    with pytest.raises(ValueError, match="unknown cloth chain preset"):
        rig.validate_extensions({"cloth_chains": ["wings_magic"]})


def test_b3_bench_anim_limits_and_suite_load():
    limits = {"skinned": True, "min_bones": 15, "min_clips": 1, "no_scale_tracks": True}
    ok_stats = {
        "armatures": 1,
        "deforming_bones": 23,
        "skinned_vert_share": 1.0,
        "bone_parented_meshes": 0,
        "clips": 2,
        "scale_tracks": 0,
    }
    checks = measure.check_limits(ok_stats, limits)
    assert all(c["ok"] for c in checks)

    bad_stats = {**ok_stats, "clips": 0, "scale_tracks": 3}
    bad_checks = {c["check"]: c["ok"] for c in measure.check_limits(bad_stats, limits)}
    assert bad_checks["min_clips"] is False
    assert bad_checks["no_scale_tracks"] is False

    suite_path = Path(__file__).resolve().parent.parent / "bench" / "anims" / "suite.toml"
    loaded = bench_suite.load(suite_path)
    assert loaded["name"] == "anims"
    assert "gemini" in loaded["agents"]
    assert set(loaded["cases"].keys()) == {"guard_idle", "walk_cycle", "overhead_slash"}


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


def test_b5_non_humanoid_rig_archetypes():
    h = archetypes.get_archetype("humanoid")
    assert h.root_bone == "root" and len(h.ik_chains) == 4
    q = archetypes.get_archetype("quadruped")
    assert "front_paw_l" in q.ground_bones and "tail_03" in q.bones
    w = archetypes.get_archetype("winged")
    assert "wing_tip_r" in w.bones
    p = archetypes.get_archetype("articulated_prop")
    assert "turret_yaw" in p.bones
    with pytest.raises(ValueError, match="unknown rig archetype"):
        archetypes.get_archetype("centaur")
