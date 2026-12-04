"""Tests for Stage 1a animation pipeline: strict schema, pose presets, events, root motion, and --check."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from foundry import anim, cli


def test_examples_anim_basic_validates_strictly():
    ex_path = Path(__file__).resolve().parent.parent / "examples" / "anim_basic.json"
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
