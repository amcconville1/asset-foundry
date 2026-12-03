"""Tests for T3: skeleton fingerprint, bone masks, pure-Python glTF anim-check gate, and ROM sheet."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from foundry import cli, rig
from foundry.anim import check as anim_check


def _write_minimal_glb(path: Path, gltf_dict: dict) -> Path:
    body = json.dumps(gltf_dict, separators=(",", ":")).encode("utf-8")
    pad = (4 - (len(body) % 4)) % 4
    body += b" " * pad
    total_len = 12 + 8 + len(body)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    chunk = struct.pack("<II", len(body), 0x4E4F534A) + body
    path.write_bytes(header + chunk)
    return path


def test_skeleton_fingerprint_is_deterministic_and_sensitive_to_changes():
    j1 = rig.compute_joints(rig.validate_proportions({"height": 1.82}))
    j2 = rig.compute_joints(rig.validate_proportions({"height": 1.82}))
    j3 = rig.compute_joints(rig.validate_proportions({"height": 1.95}))

    h1 = rig.skeleton_fingerprint(j1)
    h2 = rig.skeleton_fingerprint(j2)
    h3 = rig.skeleton_fingerprint(j3)
    assert len(h1) == 16
    assert h1 == h2
    assert h1 != h3
    assert set(rig.BONE_MASKS["upper_body"]).issubset(set(rig.BONE_NAMES))
    assert set(rig.BONE_MASKS["lower_body"]).issubset(set(rig.BONE_NAMES))


def test_anim_check_passes_clean_compatible_glb(tmp_path):
    rig_glb = _write_minimal_glb(
        tmp_path / "rig.glb",
        {
            "asset": {"version": "2.0"},
            "nodes": [{"name": "root"}, {"name": "pelvis"}, {"name": "spine_01"}, {"name": "hand_r"}],
            "skins": [{"joints": [0, 1, 2, 3]}],
        },
    )
    anim_glb = _write_minimal_glb(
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
    rig_glb = _write_minimal_glb(
        tmp_path / "rig.glb",
        {
            "asset": {"version": "2.0"},
            "nodes": [{"name": "root"}, {"name": "pelvis"}, {"name": "hand_r"}],
            "skins": [{"joints": [0, 1, 2]}],
        },
    )
    anim_glb = _write_minimal_glb(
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
    rig_glb = _write_minimal_glb(
        tmp_path / "rig.glb",
        {"asset": {"version": "2.0"}, "nodes": [{"name": "pelvis"}], "skins": [{"joints": [0]}]},
    )
    anim_glb = _write_minimal_glb(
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
    rig_glb = _write_minimal_glb(
        tmp_path / "rig.glb",
        {
            "asset": {"version": "2.0"},
            "nodes": [{"name": "root"}, {"name": "pelvis"}, {"name": "hand_r"}],
            "skins": [{"joints": [0, 1, 2]}],
        },
    )
    anim_glb = _write_minimal_glb(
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
