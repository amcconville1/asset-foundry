"""Pure-Python unit tests for `foundry.assemble.assemble_character` orchestration."""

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
