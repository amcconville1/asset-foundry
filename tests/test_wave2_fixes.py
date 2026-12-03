"""Tests for Wave 2 foundry improvements (Tasks 5-7):
- Task 5: `foundry assemble` declarative character assembler
- Task 6: Actionable locating errors (part_id on builder errors, per-part tri tally, degenerate part names, anim --rig CWD)
- Task 7: Recipe `repeat` array placement (linear & radial)
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from foundry import build as builder, cli, profile as prof, recipe as rec, rules, stats
from foundry.anim.spec import validate_anim_spec


# --- Task 6: Actionable locating errors -------------------------------------

def test_no_degenerate_names_part_and_tri_budget_lists_heaviest_parts():
    r = {
        "family": "weapon",
        "name": "bad_pommel",
        "parts": [
            {"id": "blade", "part": "blade", "length": 1.2},
            {"id": "pommel", "part": "lathe", "at": "blade.base", "sides": 32,
             "profile": [[0.05, 0.0], [0.05, 0.0], [0.0, 0.1]]},
        ],
    }
    st = stats.mesh_stats(rec.assemble(r))
    assert "pommel" in st["degenerate_parts"]
    assert st["part_tris"]["pommel"] > st["part_tris"]["blade"]
    res = {x.rule: x for x in rules.check(st, {"tri_budget": 100})}
    assert not res["no_degenerate"].ok and "pommel" in res["no_degenerate"].fix
    assert not res["tri_budget"].ok and "pommel" in res["tri_budget"].fix


def test_builder_failure_names_part_id(tmp_path):
    r = {
        "family": "prop",
        "name": "broken",
        "parts": [{"id": "zero_loft", "part": "loft", "sections": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]}],
    }
    # Force a ValueError inside a builder by mocking spec.build
    from foundry import parts as registry

    specs = dict(registry.load())
    orig_build = specs["block"].build

    def boom(params, ctx):
        raise ValueError("synthetic geometry error")

    specs["block"] = registry.PartSpec(
        specs["block"].name, specs["block"].family, specs["block"].doc,
        specs["block"].params, specs["block"].anchors, specs["block"].frame,
        specs["block"].region, boom,
    )
    r2 = {"family": "prop", "name": "broken", "parts": [{"id": "my_broken_wall", "part": "block"}]}
    with pytest.raises(rec.RecipeError, match="my_broken_wall"):
        rec.assemble(r2, specs)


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
    validated = validate_anim_spec(spec, base_dir=spec_dir, rig_override="deliver/rig.glb")
    assert Path(validated["rig"]).resolve() == rig.resolve()


# --- Task 7: Recipe repetition ----------------------------------------------

def test_repeat_linear_offset_array():
    r = {
        "family": "prop",
        "name": "fence",
        "parts": [
            {"id": "post", "part": "block", "size": [0.1, 0.1, 1.0],
             "repeat": {"count": 5, "offset": [1.0, 0.0, 0.0]}},
        ],
    }
    assert rec.check(r) == []
    st = stats.mesh_stats(rec.assemble(r))
    assert st["tris"] == 16 * 5
    assert st["bounds_min"][0] == pytest.approx(-0.05)
    assert st["bounds_max"][0] == pytest.approx(4.05)


def test_repeat_radial_array_matches_explicit_count():
    r = {
        "family": "prop",
        "name": "spokes",
        "parts": [
            {"id": "spoke", "part": "block", "size": [0.04, 0.4, 0.04],
             "offset": [0.0, 0.2, 0.0],
             "repeat": {"count": 12, "turn": 30.0}},
        ],
    }
    assert rec.check(r) == []
    st = stats.mesh_stats(rec.assemble(r))
    assert st["tris"] == 16 * 12
    assert st["inside_out_parts"] == []


# --- Task 5: foundry assemble -----------------------------------------------

def test_validate_assemble_manifest(tmp_path):
    from foundry.assemble import validate_manifest

    rig = tmp_path / "rig.glb"
    mesh = tmp_path / "armor.glb"
    rig.write_bytes(b"glb")
    mesh.write_bytes(b"glb")

    manifest = {
        "name": "assembled_hero",
        "rig": "rig.glb",
        "keep_body": True,
        "attachments": [
            {"id": "cuirass", "mesh": "armor.glb", "skin_mode": "transfer"},
            {"id": "pauldron", "mesh": "armor.glb", "skin_mode": "bone", "bone": "upper_arm_l", "mirror_bone": "upper_arm_r"},
            {"id": "sword", "mesh": "armor.glb", "skin_mode": "bone", "bone": "hand_r",
             "snap_socket": "socket_hand_r", "from_socket": "socket_grip", "rotate": [0.0, 0.0, 90.0]},
        ],
    }
    out = validate_manifest(manifest, base_dir=tmp_path)
    assert out["name"] == "assembled_hero"
    assert len(out["attachments"]) == 3
    assert Path(out["rig"]).resolve() == rig.resolve()

    bad = dict(manifest, attachments=[{"id": "x", "mesh": "armor.glb", "skin_mode": "bone"}])
    with pytest.raises(ValueError, match="bone"):
        validate_manifest(bad, base_dir=tmp_path)


def test_guide_documents_assemble_and_repeat(capsys):
    rc = cli.main(["guide"])
    assert rc == 0
    out = capsys.readouterr().out
    assert len(out.strip().splitlines()) <= 150
    assert "foundry assemble" in out
    assert "repeat" in out
