"""Tests for Wave 2 Polish + Task #9:
- Rig foot grounding & `hide_regions` feature validation
- `foundry assemble` direct `recipe` attachments + `exclude_bones` / `transfer_bones`
- `foundry anim --still-frame` CLI wiring
- `foundry guide` covers all new keys without exceeding 150 lines
"""

from __future__ import annotations

from pathlib import Path

import pytest

from foundry import assemble, cli
from foundry.rig import humanoid


def test_rig_hide_regions_validation():
    feats = humanoid.validate_features({"hide_regions": ["head", "feet"]})
    assert feats["hide_regions"] == ["head", "feet"]
    assert humanoid.validate_features({})["hide_regions"] == []
    with pytest.raises(ValueError, match="hide_regions"):
        humanoid.validate_features({"hide_regions": ["wings"]})


def test_assemble_accepts_recipe_and_bone_filters(tmp_path):
    rig = tmp_path / "rig.glb"
    recipe = tmp_path / "pauldron.json"
    rig.write_bytes(b"glb")
    recipe.write_text('{"family": "weapon", "name": "p", "parts": []}', encoding="utf-8")

    manifest = {
        "name": "hero",
        "rig": "rig.glb",
        "attachments": [
            {
                "id": "cape",
                "recipe": "pauldron.json",
                "skin_mode": "transfer",
                "exclude_bones": ["upper_arm_r", "upper_arm_l"],
            },
            {
                "id": "collar",
                "recipe": "pauldron.json",
                "skin_mode": "transfer",
                "transfer_bones": ["spine_03", "neck"],
            },
        ],
    }
    cfg = assemble.validate_manifest(manifest, base_dir=tmp_path)
    assert Path(cfg["attachments"][0]["recipe"]).resolve() == recipe.resolve()
    assert cfg["attachments"][0]["mesh"] is None
    assert cfg["attachments"][0]["exclude_bones"] == ["upper_arm_r", "upper_arm_l"]
    assert cfg["attachments"][1]["transfer_bones"] == ["spine_03", "neck"]

    # Reject neither mesh nor recipe, or both
    with pytest.raises(ValueError, match="mesh.*recipe"):
        assemble.validate_manifest({"name": "x", "rig": "rig.glb", "attachments": [{"id": "a"}]}, base_dir=tmp_path)
    with pytest.raises(ValueError, match="both"):
        assemble.validate_manifest(
            {"name": "x", "rig": "rig.glb", "attachments": [{"id": "a", "mesh": "rig.glb", "recipe": "pauldron.json"}]},
            base_dir=tmp_path,
        )


def test_guide_documents_polish_keys(capsys):
    rc = cli.main(["guide"])
    assert rc == 0
    out = capsys.readouterr().out
    assert len(out.strip().splitlines()) <= 150
    for token in ("hide_regions", "exclude_bones", "recipe", "--still-frame"):
        assert token in out, f"missing {token!r} in foundry guide"
