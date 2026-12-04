"""Tests for Stage 1b: pure-Python motion QA metrics, warning thresholds, and arc-overlay sheet composition."""

from __future__ import annotations

import math

import pytest

from foundry.anim import qa, sheet


def _quat_z(deg: float) -> list[float]:
    r = math.radians(deg) * 0.5
    return [math.cos(r), 0.0, 0.0, math.sin(r)]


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
    sheet_path = sheet.compose_anim_sheet(tmp_path, report, cell_px=128)
    assert sheet_path is not None and sheet_path.is_file()
    im = Image.open(sheet_path)
    # Dual view (3/4 + side) produces a taller strip than a single view
    assert im.size[1] > 280
