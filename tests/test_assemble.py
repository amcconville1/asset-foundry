"""Character assembly manifest validation, bone filters/maps, and `assemble_character` orchestration."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from foundry import assemble, blender_run, profile as prof


def _write_recipe(path: Path, name: str) -> Path:
    recipe = {
        "family": "prop",
        "name": name,
        "parts": [{"id": "body", "part": "block"}],
    }
    path.write_text(json.dumps(recipe), encoding="utf-8")
    return path


def test_validate_assemble_manifest(tmp_path):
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
    out = assemble.validate_manifest(manifest, base_dir=tmp_path)
    assert out["name"] == "assembled_hero"
    assert len(out["attachments"]) == 3
    assert Path(out["rig"]).resolve() == rig.resolve()

    bad = dict(manifest, attachments=[{"id": "x", "mesh": "armor.glb", "skin_mode": "bone"}])
    with pytest.raises(ValueError, match="bone"):
        assemble.validate_manifest(bad, base_dir=tmp_path)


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


def test_assemble_character_parallel_recipes_direct_glb_and_render(tmp_path, monkeypatch):
    rig_p = tmp_path / "hero_rig.glb"
    rig_p.write_bytes(b"glTF-rig")
    helm_p = tmp_path / "helm.glb"
    helm_p.write_bytes(b"glTF-helm")
    rec_a = _write_recipe(tmp_path / "buckler.json", "buckler")
    rec_b = _write_recipe(tmp_path / "pauldron.json", "pauldron")

    captured_jobs: list[dict] = []
    monkeypatch.setattr(blender_run, "find", lambda cfg=None: "fake-blender")

    def fake_run(exe, script, args, timeout=300.0):
        assert exe == "fake-blender"
        assert Path(script) == assemble.ASSEMBLE_JOB_SCRIPT
        job = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        captured_jobs.append(job)
        out = Path(job["out_dir"])
        (out / "result.json").write_text(
            json.dumps(
                {
                    "ok": True,
                    "tris": 9120,
                    "verts": 5100,
                    "bones": 29,
                    "meshes": 4,
                    "unweighted_verts": 0,
                    "height_m": 1.84,
                    "min_z": 0.0,
                    "files": ["model.glb"],
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess([], 0, "ok", "")

    monkeypatch.setattr(blender_run, "run", fake_run)

    # Stub sheet composers so orchestration assertions pass with or without Pillow
    from foundry import sheet as sheet_mod
    from foundry.rig import from_concept

    sheet_calls: list[tuple[str, str]] = []

    def fake_turnaround(out_dir: Path, title: str, subtitle: str, concept_image=None) -> Path:
        sheet_calls.append(("turnaround", title))
        p = out_dir / "turnaround.png"
        p.write_bytes(b"png")
        return p

    def fake_mockup(out_dir: Path, title: str, subtitle: str = "", cell_px=None) -> Path:
        sheet_calls.append(("mockup", title))
        p = out_dir / "mockup.png"
        p.write_bytes(b"png")
        return p

    monkeypatch.setattr(from_concept, "compose_concept_turnaround", fake_turnaround)
    monkeypatch.setattr(sheet_mod, "compose_mockup", fake_mockup)

    manifest = {
        "name": "paladin_v1",
        "rig": "hero_rig.glb",
        "render_size": 512,
        "attachments": [
            {"id": "buckler", "recipe": "buckler.json", "skin_mode": "bone", "bone": "lower_arm_l"},
            {"id": "pauldron", "recipe": "pauldron.json", "skin_mode": "transfer"},
            {"id": "helm", "mesh": "helm.glb", "skin_mode": "bone", "bone": "head"},
        ],
    }

    out_dir = tmp_path / "assembled"
    rep = assemble.assemble_character(
        manifest,
        out_dir,
        profile=prof.load(None),
        base_dir=tmp_path,
        render=True,
    )

    assert rep["ok"] is True
    assert rep["name"] == "paladin_v1"
    assert rep["tris"] == 9120
    assert rep["bones"] == 29
    assert rep["meshes"] == 4
    assert rep["sheet"] == "turnaround.png"
    assert rep["mockup"] == "mockup.png"
    assert set(rep["files"]) == {"model.glb", "turnaround.png", "mockup.png"}
    assert (out_dir / "assemble_report.json").is_file()
    assert [c[0] for c in sheet_calls] == ["turnaround", "mockup"]

    # Parallel pure-Python export-only builds produced real GLB files under _parts/<id>/model.glb
    for aid in ("buckler", "pauldron"):
        part_glb = out_dir / "_parts" / aid / "model.glb"
        assert part_glb.is_file() and part_glb.stat().st_size > 20

    job = captured_jobs[-1]
    assert job["render"] is True
    att_by_id = {a["id"]: a for a in job["attachments"]}
    assert Path(att_by_id["buckler"]["mesh"]) == (out_dir / "_parts" / "buckler" / "model.glb").resolve()
    assert Path(att_by_id["pauldron"]["mesh"]) == (out_dir / "_parts" / "pauldron" / "model.glb").resolve()
    assert Path(att_by_id["helm"]["mesh"]) == helm_p.resolve()
    assert rec_a.is_file() and rec_b.is_file()


def test_assemble_character_real_turnaround_and_mockup_with_pil(tmp_path, monkeypatch):
    pil_img = pytest.importorskip("PIL.Image")

    rig_p = tmp_path / "rig.glb"
    rig_p.write_bytes(b"rig")
    mesh_p = tmp_path / "cloak.glb"
    mesh_p.write_bytes(b"cloak")

    monkeypatch.setattr(blender_run, "find", lambda cfg=None: "fake-blender")

    def fake_run(exe, script, args, timeout=300.0):
        job = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        out = Path(job["out_dir"])
        rdir = out / "renders"
        rdir.mkdir(parents=True, exist_ok=True)
        for fname in ("front.png", "three_quarter.png", "side.png", "back.png"):
            pil_img.new("RGB", (64, 64), (70, 90, 110)).save(rdir / fname)
        (out / "result.json").write_text(
            json.dumps({"ok": True, "tris": 3200, "verts": 1800, "bones": 29, "meshes": 2, "height_m": 1.8, "files": ["model.glb"]}),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess([], 0, "ok", "")

    monkeypatch.setattr(blender_run, "run", fake_run)

    out_dir = tmp_path / "real_sheets"
    rep = assemble.assemble_character(
        {
            "name": "ranger",
            "rig": str(rig_p),
            "render_size": 128,
            "attachments": [{"id": "cloak", "mesh": str(mesh_p)}],
        },
        out_dir,
        render=True,
    )
    assert rep["sheet"] == "turnaround.png" and (out_dir / "turnaround.png").is_file()
    assert rep["mockup"] == "mockup.png" and (out_dir / "mockup.png").is_file()


def test_assemble_character_missing_files_and_blender_failures(tmp_path, monkeypatch):
    rig_p = tmp_path / "rig.glb"
    rig_p.write_bytes(b"rig")
    mesh_p = tmp_path / "sword.glb"
    mesh_p.write_bytes(b"sword")

    # Missing rig
    with pytest.raises(FileNotFoundError, match="rig not found"):
        assemble.assemble_character(
            {"name": "x", "rig": str(tmp_path / "no_rig.glb"), "attachments": []},
            tmp_path / "o1",
            render=False,
        )

    # Missing recipe
    with pytest.raises(FileNotFoundError, match="recipe not found"):
        assemble.assemble_character(
            {
                "name": "x",
                "rig": str(rig_p),
                "attachments": [{"id": "shield", "recipe": str(tmp_path / "missing.json")}],
            },
            tmp_path / "o2",
            render=False,
        )

    # Missing direct mesh
    with pytest.raises(FileNotFoundError, match="mesh not found"):
        assemble.assemble_character(
            {
                "name": "x",
                "rig": str(rig_p),
                "attachments": [{"id": "sword", "mesh": str(tmp_path / "missing.glb")}],
            },
            tmp_path / "o3",
            render=False,
        )

    monkeypatch.setattr(blender_run, "find", lambda cfg=None: "fake-blender")

    # Non-zero rc / missing result.json
    monkeypatch.setattr(
        blender_run,
        "run",
        lambda exe, script, args, timeout=300.0: subprocess.CompletedProcess([], 1, "Blender OOM", ""),
    )
    with pytest.raises(RuntimeError, match="assemble job failed"):
        assemble.assemble_character(
            {"name": "x", "rig": str(rig_p), "attachments": [{"id": "sword", "mesh": str(mesh_p)}]},
            tmp_path / "o4",
            render=False,
        )

    # result.json with ok=False
    def fake_not_ok(exe, script, args, timeout=300.0):
        job = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        (Path(job["out_dir"]) / "result.json").write_text(
            json.dumps({"ok": False, "error": "bone 'hand_z' not found"}),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess([], 0, "", "")

    monkeypatch.setattr(blender_run, "run", fake_not_ok)
    with pytest.raises(RuntimeError, match="bone 'hand_z' not found"):
        assemble.assemble_character(
            {"name": "x", "rig": str(rig_p), "attachments": [{"id": "sword", "mesh": str(mesh_p)}]},
            tmp_path / "o5",
            render=False,
        )
