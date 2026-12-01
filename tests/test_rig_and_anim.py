"""Tests for Pass 3 upgrades: procedural humanoid rig, layered animation baker, motion sheets, and direct review."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pytest

from foundry import anim, blender_run, cli, profile as prof, rig
from foundry.catalog import Catalog
from foundry.review.server import serve


def test_humanoid_proportions_and_joints_pure():
    props = rig.validate_proportions({"height": 1.86, "shoulder_width": 0.46})
    joints = rig.compute_joints(props)
    assert set(joints.keys()) == set(rig.BONE_NAMES)
    for sock in rig.SOCKET_BONES:
        assert sock in joints
        assert joints[sock]["deform"] is False
    # Symmetry check on shoulders & hips
    assert joints["upper_arm_l"]["head"][0] == pytest.approx(-joints["upper_arm_r"]["head"][0])
    assert joints["thigh_l"]["head"][0] == pytest.approx(-joints["thigh_r"]["head"][0])
    assert joints["head"]["tail"][2] == pytest.approx(1.86)


def test_humanoid_proportions_rejects_invalid():
    with pytest.raises(ValueError, match="unknown rig proportion"):
        rig.validate_proportions({"wingspan": 2.0})
    with pytest.raises(ValueError, match="foot_height < hip_height"):
        rig.validate_proportions({"hip_height": 1.6, "shoulder_height": 1.4})


def test_humanoid_features_validation():
    feats = rig.validate_features({"shading": "faceted", "head_style": "hooded", "chest_scale": 1.15})
    assert feats["shading"] == "faceted"
    assert feats["head_style"] == "hooded"
    assert feats["chest_scale"] == pytest.approx(1.15)
    with pytest.raises(ValueError, match="unknown rig feature"):
        rig.validate_features({"cape_magic": True})
    with pytest.raises(ValueError, match="not in"):
        rig.validate_features({"shading": "cel_neon"})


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


def test_direct_review_server_serves_anim_bundle(tmp_path):
    (tmp_path / "preview.glb").write_bytes(b"glTF")
    (tmp_path / "anim_sheet.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (tmp_path / "anim_report.json").write_text(json.dumps({"name": "demo_anim", "clips": [{"name": "Idle", "duration_s": 1.0}]}), encoding="utf-8")

    server = serve(Catalog(tmp_path / "cat"), prof.load(None), port=0, direct_dir=tmp_path)
    port = server.server_address[1]
    import threading

    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/direct") as resp:
            info = json.loads(resp.read().decode())
        assert info["active"] is True
        assert info["name"] == "demo_anim"
        assert info["glb"] == "/direct/preview.glb"
        assert info["sheet"] == "/direct/anim_sheet.png"
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/direct/preview.glb") as resp:
            assert resp.read() == b"glTF"
    finally:
        server.shutdown()
        server.server_close()


def _has_blender() -> bool:
    try:
        blender_run.find()
        return True
    except blender_run.BlenderMissing:
        return False


@pytest.mark.skipif(not _has_blender(), reason="Blender not installed")
def test_end_to_end_rig_and_anim_baker_in_blender(tmp_path):
    rig_dir = tmp_path / "rig"
    rig_spec = tmp_path / "rig.json"
    rig_spec.write_text(json.dumps({"name": "test_hero"}), encoding="utf-8")
    rc = cli.main(["rig", str(rig_spec), "--out", str(rig_dir), "--no-render"])
    assert rc == 0
    rig_glb = rig_dir / "rig.glb"
    assert rig_glb.is_file() and rig_glb.stat().st_size > 4000

    anim_dir = tmp_path / "anim"
    anim_spec = tmp_path / "anim.json"
    anim_spec.write_text(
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
    rc = cli.main(["anim", str(anim_spec), "--out", str(anim_dir), "--frames-per-strip", "4"])
    assert rc == 0
    assert (anim_dir / "animations.glb").is_file()
    assert (anim_dir / "preview.glb").is_file()
    assert (anim_dir / "anim_sheet.png").is_file()
    rep = json.loads((anim_dir / "anim_report.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in rep["clips"]] == ["Ready", "Run", "State_Exhausted"]
    assert rep["clips"][2]["kind"] == "additive"


def test_concept_rig_spec_validation_pure():
    cfg = rig.validate_concept_spec({"image": "hero.png", "target_tris": 6000, "proportions": {"height": 1.85}})
    assert cfg["name"] == "hero"
    assert cfg["target_tris"] == 6000
    assert cfg["proportions"]["height"] == pytest.approx(1.85)
    with pytest.raises(ValueError, match="at least one of"):
        rig.validate_concept_spec({})
    with pytest.raises(ValueError, match="target_tris"):
        rig.validate_concept_spec({"mesh": "a.glb", "target_tris": 100})
    with pytest.raises(ValueError, match="erode_edge"):
        rig.validate_concept_spec({"mesh": "a.glb", "erode_edge": 99})


@pytest.mark.skipif(not _has_blender(), reason="Blender not installed")
def test_end_to_end_concept_rig_from_mesh_and_rgba_in_blender(tmp_path):
    from PIL import Image

    # First generate a clean raw mesh .glb using the procedural rig builder
    src_dir = tmp_path / "src_mesh"
    src_spec = tmp_path / "src.json"
    src_spec.write_text(json.dumps({"name": "raw_sculpt"}), encoding="utf-8")
    assert cli.main(["rig", str(src_spec), "--out", str(src_dir), "--no-render"]) == 0
    raw_glb = src_dir / "rig.glb"

    # Synthesize a tiny transparent-background RGBA concept image (zero ML deps required!)
    rgba_path = tmp_path / "concept_rgba.png"
    im = Image.new("RGBA", (64, 128), (0, 0, 0, 0))
    for y in range(12, 116):
        for x in range(18, 46):
            color = (70, 50, 35, 255) if y < 28 else (160, 125, 85, 255)
            im.putpixel((x, y), color)
    im.save(rgba_path)

    out_dir = tmp_path / "concept_out"
    rc = cli.main([
        "concept-rig",
        str(rgba_path),
        "--mesh",
        str(raw_glb),
        "--out",
        str(out_dir),
        "--target-tris",
        "1200",
        "--height",
        "1.84",
        "--no-render",
    ])
    assert rc == 0
    assert (out_dir / "rig.glb").is_file() and (out_dir / "rig.glb").stat().st_size > 4000
    assert (out_dir / "albedo.png").is_file()
    rep = json.loads((out_dir / "rig_report.json").read_text(encoding="utf-8"))
    assert rep["ok"] is True
    assert rep["bone_count"] == len(rig.BONE_NAMES)
    assert rep["tris"] <= 1300
    assert rep["bounds"]["hi"][2] == pytest.approx(1.84, abs=0.03)
