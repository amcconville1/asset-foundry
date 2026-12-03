"""Tests for Wave 4 general 3D presentation & engine-interoperability features:
- `sheet.compose_mockup`: 2x2 full-res presentation turnaround
- `sheet.compose_compare` + `foundry compare` CLI: side-by-side + overlay reference diff
- `assemble.validate_manifest`: optional `bone_map` rename dict
- `foundry guide`: documents `--mockup`, `foundry compare`, and `bone_map` under 150 lines
"""

from __future__ import annotations

import pytest
from PIL import Image

from foundry import assemble, cli, sheet


def test_compose_mockup_2x2_full_resolution(tmp_path):
    renders = tmp_path / "renders"
    renders.mkdir()
    for name, color in (
        ("front", (180, 60, 60)),
        ("three_quarter", (60, 180, 60)),
        ("side", (60, 60, 180)),
        ("back", (180, 180, 60)),
    ):
        Image.new("RGB", (512, 512), color).save(renders / f"{name}.png")

    out = sheet.compose_mockup(tmp_path, "Test Asset", "1200 tris | 1.85 m")
    assert out is not None and out.is_file() and out.name == "mockup.png"
    im = Image.open(out)
    # 2x2 of 512px panels + header/padding -> > 1024px wide and tall
    assert im.width >= 1024 and im.height >= 1024


def test_compose_compare_and_cli(tmp_path):
    ren = tmp_path / "render.png"
    ref = tmp_path / "ref.png"
    out = tmp_path / "compare.png"
    Image.new("RGB", (400, 500), (80, 120, 200)).save(ren)
    Image.new("RGB", (600, 500), (200, 120, 80)).save(ref)

    rc = cli.main(["compare", str(ren), str(ref), "--out", str(out), "--blend", "0.5"])
    assert rc == 0
    assert out.is_file()
    im = Image.open(out)
    # 3 panels side-by-side (ref, render, blend) -> width > 1200
    assert im.width > 1200 and im.height >= 500


def test_assemble_validates_bone_map(tmp_path):
    rig = tmp_path / "rig.glb"
    mesh = tmp_path / "armor.glb"
    rig.write_bytes(b"glb")
    mesh.write_bytes(b"glb")

    cfg = assemble.validate_manifest(
        {
            "name": "hero",
            "rig": "rig.glb",
            "bone_map": {"pelvis": "hips", "spine_01": "spine"},
            "attachments": [{"id": "a", "mesh": "armor.glb", "skin_mode": "bone", "bone": "pelvis"}],
        },
        base_dir=tmp_path,
    )
    assert cfg["bone_map"] == {"pelvis": "hips", "spine_01": "spine"}

    with pytest.raises(ValueError, match="bone_map"):
        assemble.validate_manifest(
            {"name": "hero", "rig": "rig.glb", "bone_map": ["not_a_dict"], "attachments": []},
            base_dir=tmp_path,
        )


def test_guide_documents_wave4_features(capsys):
    rc = cli.main(["guide"])
    assert rc == 0
    out = capsys.readouterr().out
    assert len(out.strip().splitlines()) <= 150
    for token in ("--mockup", "foundry compare", "bone_map"):
        assert token in out, f"missing {token!r} in foundry guide"
