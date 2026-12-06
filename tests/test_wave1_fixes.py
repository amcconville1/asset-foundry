"""Tests for Wave 1 foundry improvements (Tasks 1-4):
- Task 1: `foundry guide` compact agent reference + rig/anim example specs
- Task 2: `--export-only`, `--no-render` + `--rig` warning, settable front/engine/size/sheet_cell
- Task 3: Plain-export per-region PBR (emission/metallic/roughness/alpha/coat), sRGB tints, smooth_angle, unlisted region warning
- Task 4: Placement order (`offset` before `turn`), 3-axis `rotate`, `at: "world"`
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from foundry import build as builder, cli, profile as prof, recipe as rec
from foundry.anim import validate_anim_spec
from foundry.rig import validate_features, validate_proportions
from foundry.vec import Frame

ROOT = Path(__file__).resolve().parent.parent


# --- Task 1: Agent guide & worked rig/anim examples -------------------------

def test_cli_guide_prints_compact_agent_reference(capsys):
    rc = cli.main(["guide"])
    assert rc == 0
    out = capsys.readouterr().out
    lines = out.strip().splitlines()
    assert len(lines) <= 150, f"guide should be <= 150 lines, got {len(lines)}"
    for needle in ("parts_path", "region_materials", "export-only", "rig", "anim", "rotate", "world", "tint_space"):
        assert needle in out, f"guide missing {needle!r}"


def test_example_rig_and_anim_specs_exist_and_validate():
    rig_path = ROOT / "examples" / "rig_hero.json"
    anim_path = ROOT / "examples" / "anim_basic.json"
    assert rig_path.is_file(), "examples/rig_hero.json missing"
    assert anim_path.is_file(), "examples/anim_basic.json missing"
    rig_spec = json.loads(rig_path.read_text(encoding="utf-8"))
    anim_spec = json.loads(anim_path.read_text(encoding="utf-8"))
    assert rig_spec["name"]
    validate_proportions(rig_spec.get("proportions"))
    validate_features(rig_spec.get("features"))
    validated_anim = validate_anim_spec(anim_spec)
    assert validated_anim["clips"]


# --- Task 2: Export-only & settable views -----------------------------------

def test_views_for_front_supports_minus_y():
    v_pos = builder.views_for_front("+y")
    v_neg = builder.views_for_front("-y")
    f_pos = next(v for v in v_pos if v["name"] == "front")
    f_neg = next(v for v in v_neg if v["name"] == "front")
    b_neg = next(v for v in v_neg if v["name"] == "back")
    assert f_pos["dir"] == [0, -1, 0]
    assert f_neg["dir"] == [0, 1, 0]
    assert b_neg["dir"] == [0, -1, 0]


def test_profile_validates_view_and_render_options(tmp_path):
    p = tmp_path / "profile.toml"
    p.write_text(
        '[family.prop]\n'
        'front = "-y"\n'
        'render_size = 640\n'
        'render_engine = "eevee"\n'
        'sheet_cell = 360\n'
        'show_rig_body = false\n',
        encoding="utf-8",
    )
    loaded = prof.load(p)
    fam = loaded.family("prop")
    assert fam["front"] == "-y"
    assert fam["render_size"] == 640
    assert fam["render_engine"] == "eevee"
    assert fam["sheet_cell"] == 360
    assert fam["show_rig_body"] is False

    bad = tmp_path / "bad.toml"
    bad.write_text('[family.prop]\nfront = "+z"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="front"):
        prof.load(bad)


def test_no_render_with_rig_emits_warning(tmp_path):
    r = {"family": "prop", "name": "box", "parts": [{"id": "b", "part": "block"}]}
    p = prof.Profile(root=tmp_path, catalog=tmp_path / "cat")
    fake_rig = tmp_path / "rig.glb"
    fake_rig.write_bytes(b"glb")
    rep = builder.build(
        r,
        tmp_path / "out",
        p,
        render=False,
        bake_overrides={"rig": str(fake_rig), "skin_mode": "transfer"},
    )
    assert any("export-only" in w.lower() for w in rep.get("warnings", []))


def test_export_only_flag_passes_empty_views_to_blender(tmp_path, monkeypatch):
    r = {"family": "prop", "name": "box", "parts": [{"id": "b", "part": "block"}]}
    p = prof.Profile(root=tmp_path, catalog=tmp_path / "cat")
    captured = {}

    def fake_run_job(exe, job_path):
        captured["job"] = json.loads(Path(job_path).read_text(encoding="utf-8"))
        out = Path(captured["job"]["out_dir"])
        (out / "result.json").write_text(json.dumps({"ok": True, "files": ["model.glb"], "uv_layers": 1}), encoding="utf-8")
        return type("P", (), {"stdout": "", "returncode": 0})()

    monkeypatch.setattr(builder.blender_run, "find", lambda _: "blender")
    monkeypatch.setattr(builder.blender_run, "run_job", fake_run_job)

    # Plain export-only writes model.glb natively and skips Blender
    rep_fast = builder.build(r, tmp_path / "out_fast", p, render=True, export_only=True)
    assert rep_fast["ok"]
    assert "job" not in captured
    assert (tmp_path / "out_fast" / "model.glb").is_file()
    assert "sheet" not in rep_fast

    # Bevel requires Blender fallback and passes export_only=True with empty views
    rep = builder.build(r, tmp_path / "out", p, render=True, bake_overrides={"bevel": 0.01}, export_only=True)
    assert rep["ok"]
    assert captured["job"]["export_only"] is True
    assert captured["job"]["views"] == []
    assert "sheet" not in rep


# --- Task 3: Plain-export PBR, sRGB tints, smooth_angle, unlisted warning ---

def test_profile_accepts_plain_pbr_keys_srgb_and_smooth_angle(tmp_path):
    p = tmp_path / "profile.toml"
    p.write_text(
        '[family.weapon]\n'
        'tint_space = "srgb"\n'
        'smooth_angle = 42.0\n'
        '[family.weapon.region_tints]\n'
        'blade = [0.5, 0.5, 0.5]\n'
        '[family.weapon.region_materials.rune]\n'
        'base = [0.0, 0.8, 1.0]\n'
        'metallic = 0.0\n'
        'roughness = 0.25\n'
        'coat_weight = 0.5\n'
        'alpha = 0.9\n'
        'emission = [0.0, 0.8, 1.0]\n'
        'emission_strength = 4.0\n',
        encoding="utf-8",
    )
    loaded = prof.load(p)
    fam = loaded.family("weapon")
    assert fam["smooth_angle"] == pytest.approx(42.0)
    # sRGB 0.5 converts to ~0.214 linear
    assert fam["region_tints"]["blade"][0] == pytest.approx(0.21404, abs=1e-3)
    rune = fam["region_materials"]["rune"]
    assert rune["emission_strength"] == pytest.approx(4.0)
    assert rune["coat_weight"] == pytest.approx(0.5)
    assert rune["alpha"] == pytest.approx(0.9)
    assert rune["roughness"] == pytest.approx(0.25)
    assert rune["emission"][1] == pytest.approx(prof.srgb_to_linear([0.0, 0.8, 1.0])[1], abs=1e-4)


def test_unlisted_region_emits_warning(tmp_path):
    r = {
        "family": "prop",
        "name": "box",
        "parts": [{"id": "b", "part": "block", "region": "unlisted_purple"}],
    }
    p = prof.Profile(root=tmp_path, catalog=tmp_path / "cat")
    rep = builder.build(r, tmp_path / "out", p, render=False)
    assert any("unlisted_purple" in w for w in rep.get("warnings", []))


# --- Task 4: Placement order, 3-axis rotate, at="world" ---------------------

def test_offset_is_applied_in_anchor_frame_before_turn():
    """F-01 regression: offset [0, 0.5, 0] with turn=180 must land at y=+0.5, not y=-0.5."""
    r = {
        "family": "prop",
        "name": "place_test",
        "parts": [
            {"id": "a", "part": "block", "size": [0.1, 0.1, 0.1], "offset": [0.0, 0.5, 0.0], "turn": 180.0},
        ],
    }
    asm = rec.assemble(r)
    assert asm.parts[0].frame.origin == pytest.approx((0.0, 0.5, 0.0))
    # Turned 180 about Z: local +x points -x, local +y points -y
    assert asm.parts[0].frame.x == pytest.approx((-1.0, 0.0, 0.0))
    assert asm.parts[0].frame.y == pytest.approx((0.0, -1.0, 0.0))


def test_3axis_rotate_tilts_part_40_degrees():
    r = {
        "family": "prop",
        "name": "tilt_test",
        "parts": [
            {"id": "a", "part": "block", "size": [0.2, 0.2, 1.0], "rotate": [40.0, 0.0, 0.0]},
        ],
    }
    asm = rec.assemble(r)
    rad = math.radians(40.0)
    # Rotating +Z by +40 deg around +X moves +Z toward -Y: (0, -sin(40), cos(40))
    assert asm.parts[0].frame.z == pytest.approx((0.0, -math.sin(rad), math.cos(rad)), abs=1e-6)


def test_at_world_places_second_part_without_datum_hack():
    r = {
        "family": "prop",
        "name": "world_test",
        "parts": [
            {"id": "a", "part": "block", "at": "world", "size": [0.2, 0.2, 0.2], "offset": [1.0, 0.0, 0.0]},
            {"id": "b", "part": "block", "at": "world", "size": [0.2, 0.2, 0.2], "offset": [-1.0, 2.0, 0.5], "rotate": [0.0, 30.0, 0.0]},
        ],
    }
    assert rec.check(r) == []
    asm = rec.assemble(r)
    assert asm.parts[0].frame.origin == pytest.approx((1.0, 0.0, 0.0))
    assert asm.parts[1].frame.origin == pytest.approx((-1.0, 2.0, 0.5))


def test_usage_parses_agy_stream_json(tmp_path):
    from foundry.bench import usage

    log = tmp_path / "run.jsonl"
    log.write_text(
        json.dumps({"event": "init", "init": {"model": "test"}}) + "\n"
        + json.dumps({
            "event": "step_update",
            "step_update": {
                "step_index": 1, "state": "DONE", "step_type": "agent_response",
                "usage": {"input_tokens": 1000, "cache_read_tokens": 4000, "output_tokens": 250},
            },
        }) + "\n"
        + json.dumps({
            "event": "step_update",
            "step_update": {
                "step_index": 2, "state": "DONE", "step_type": "tool", "tool_name": "read_file",
                "tool_info": {"parameters": {"Path": "sheet.png"}, "output": "ok"},
            },
        }) + "\n"
        + json.dumps({"event": "result", "result": {"status": "SUCCESS", "duration_seconds": 12.3}}) + "\n",
        encoding="utf-8",
    )
    rep = usage.parse("json-stats", log)
    assert rep["finished"] is True
    assert rep["turns"] == 1
    assert rep["looks"] == 1
    assert rep["tokens"]["total"] == 5250
    assert rep["tokens"]["output"] == 250


# --- Polish Pass 1: guide Param/geom/vec, origin:null, plain-export textures ---

def test_guide_param_signature_and_geom_vec_helpers(capsys):
    rc = cli.main(["guide"])
    assert rc == 0
    out = capsys.readouterr().out
    assert len(out.strip().splitlines()) <= 150
    assert 'Param("width", 1.0, "metres"' in out
    assert "length/norm" in out
    assert "texture" in out and "normal_map" in out


def test_recipe_accepts_origin_null():
    r = {
        "family": "prop",
        "name": "null_origin",
        "origin": None,
        "parts": [{"id": "a", "part": "block"}],
    }
    assert rec.check(r) == []
    asm = rec.assemble(r)
    assert len(asm.parts) == 1


def test_profile_accepts_and_resolves_region_material_textures(tmp_path):
    tex = tmp_path / "tex" / "stone.png"
    nrm = tmp_path / "tex" / "stone_nrm.png"
    tex.parent.mkdir()
    tex.write_bytes(b"png")
    nrm.write_bytes(b"png")
    p = tmp_path / "profile.toml"
    p.write_text(
        '[foundry]\nroot = "."\n'
        '[family.building.region_materials.stone]\n'
        'texture = "tex/stone.png"\n'
        'normal_map = "tex/stone_nrm.png"\n'
        'roughness = 0.85\n'
        'uv_scale = [2.0, 2.0]\n',
        encoding="utf-8",
    )
    loaded = prof.load(p)
    stone = loaded.family("building")["region_materials"]["stone"]
    assert Path(stone["texture"]).resolve() == tex.resolve()
    assert Path(stone["normal_map"]).resolve() == nrm.resolve()
    assert stone["uv_scale"] == [2.0, 2.0]


