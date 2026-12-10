"""Tests for Pass 2 upgrades: PC-03 generic parts and PC-04 rig skinning config."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from foundry import build as builder, cli, parts, profile as prof, recipe as rec, stats


def test_arch_voussoirs_supports_pointed_and_round_arches():
    specs = parts.load()
    r_pointed = {
        "family": "ruin",
        "name": "pointed_arch",
        "parts": [{"id": "arch", "part": "arch_voussoirs", "span": 2.8, "rise": 2.0, "stones": 11, "pointed": 0.9}],
    }
    r_round = {
        "family": "ruin",
        "name": "round_arch",
        "parts": [{"id": "arch", "part": "arch_voussoirs", "span": 2.8, "rise": 1.4, "stones": 9, "pointed": 0.0}],
    }
    for r in (r_pointed, r_round):
        assert rec.check(r, specs) == []
        asm = rec.assemble(r, specs)
        st = stats.mesh_stats(asm)
        assert st["open_edges"] == 0 and st["inside_out_parts"] == []
        assert "arch.apex" in {f"{p.id}.{k}" for p in asm.parts for k in p.anchors}


def test_masonry_wall_crenellations_and_determinism():
    specs = parts.load()
    base = {"family": "ruin", "name": "w", "seed": 42, "parts": [{"id": "w", "part": "masonry_wall", "rows": 4, "cols": 4}]}
    cren = {"family": "ruin", "name": "w", "seed": 42, "parts": [{"id": "w", "part": "masonry_wall", "rows": 4, "cols": 4, "crenellations": 3}]}
    s1 = stats.mesh_stats(rec.assemble(base, specs))
    s2 = stats.mesh_stats(rec.assemble(base, specs))
    s3 = stats.mesh_stats(rec.assemble(cren, specs))
    assert s1["mesh_hash"] == s2["mesh_hash"]
    assert s3["tris"] > s1["tris"]
    assert s3["open_edges"] == 0 and s3["inside_out_parts"] == []


def test_profile_validates_skinning_options(tmp_path):
    rig = tmp_path / "rig.glb"
    rig.write_bytes(b"glTF")
    p = tmp_path / "p.toml"
    p.write_text(
        f"""
[family.armor]
rig = "{rig.name}"
skin_mode = "bone"
skin_bone = "DEF-head"
""",
        encoding="utf-8",
    )
    loaded = prof.load(p)
    fam = loaded.family("armor")
    assert fam["skin_mode"] == "bone"
    assert fam["skin_bone"] == "DEF-head"
    assert Path(fam["rig"]) == rig.resolve()

    bad_mode = tmp_path / "bad_mode.toml"
    bad_mode.write_text('[family.armor]\nskin_mode = "magic"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="skin_mode"):
        prof.load(bad_mode)

    missing_bone = tmp_path / "missing_bone.toml"
    missing_bone.write_text('[family.armor]\nskin_mode = "bone"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="skin_bone"):
        prof.load(missing_bone)


def test_cli_forwards_rig_and_skin_flags_into_job(tmp_path, monkeypatch, mock_blender_job):
    monkeypatch.setattr(builder.sheet, "compose", lambda *a, **kw: None)

    rig = tmp_path / "char.glb"
    rig.write_bytes(b"glTF")
    recipe_p = tmp_path / "pauldron.json"
    recipe_p.write_text(
        json.dumps({"family": "armor", "name": "pauldron", "parts": [{"id": "lame", "part": "shell_lame"}]}),
        encoding="utf-8",
    )
    out = tmp_path / "out"
    rc = cli.main(["build", str(recipe_p), "--out", str(out), "--rig", str(rig), "--skin-mode", "transfer"])
    assert rc == 0
    assert len(mock_blender_job) == 1
    captured = mock_blender_job[0]
    assert Path(captured["rig"]) == rig.resolve()
    assert captured["skin_mode"] == "transfer"
