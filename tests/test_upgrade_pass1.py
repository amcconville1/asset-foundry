"""Tests for CLI ergonomics (PC-02) and PBR bake/smooth/bevel config (PC-01, PC-05)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from foundry import build as builder, cli, profile as prof

EXAMPLE = Path(__file__).parent.parent / "examples" / "weapon" / "greatsword.json"
EXAMPLE_PROFILE = Path(__file__).parent.parent / "examples" / "profile.toml"


def test_python_dash_m_foundry_runs_check():
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "foundry", "check", str(EXAMPLE)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "ok  " in proc.stdout


def test_profile_flag_accepted_after_subcommand(tmp_path):
    out = tmp_path / "sword_out"
    rc = cli.main(["build", str(EXAMPLE), "--out", str(out), "--no-render", "--profile", str(EXAMPLE_PROFILE)])
    assert rc == 0
    assert (out / "report.json").is_file()


def test_profile_accepts_bake_and_smooth_keys(tmp_path):
    p = tmp_path / "p.toml"
    p.write_text(
        """
[family.weapon]
tri_budget = 1000
smooth = true
bevel = 0.004
bake = true
bake_size = 1024
bake_samples = 16
region_materials = { metal = { kind = "metal", metallic = 0.94, rough_min = 0.16, rough_max = 0.38 } }
""",
        encoding="utf-8",
    )
    loaded = prof.load(p)
    fam = loaded.family("weapon")
    assert fam["smooth"] is True
    assert fam["bevel"] == pytest.approx(0.004)
    assert fam["bake"] is True
    assert fam["bake_size"] == 1024
    assert fam["bake_samples"] == 16
    assert fam["region_materials"]["metal"]["metallic"] == pytest.approx(0.94)


def test_profile_rejects_invalid_bake_values(tmp_path):
    p = tmp_path / "bad.toml"
    p.write_text("[family.weapon]\nbake_size = 99999\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bake_size"):
        prof.load(p)

    p2 = tmp_path / "bad2.toml"
    p2.write_text("[family.weapon]\nbevel = -0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bevel"):
        prof.load(p2)


def test_build_job_payload_carries_bake_flags_and_cli_override(tmp_path, monkeypatch):
    captured_job = {}

    def fake_run_job(exe, job_path):
        captured_job.update(json.loads(Path(job_path).read_text(encoding="utf-8")))
        out_dir = Path(captured_job["out_dir"])
        (out_dir / "result.json").write_text(json.dumps({"ok": True, "files": ["model.glb"], "uv_layers": 1}), encoding="utf-8")
        return subprocess.CompletedProcess([], 0, "", "")

    monkeypatch.setattr(builder.blender_run, "find", lambda _: "fake-blender")
    monkeypatch.setattr(builder.blender_run, "run_job", fake_run_job)
    monkeypatch.setattr(builder.sheet, "compose", lambda *a, **kw: None)

    out = tmp_path / "baked"
    rc = cli.main(["build", str(EXAMPLE), "--out", str(out), "--bake", "--bake-size", "512", "--bevel", "0.005"])
    assert rc == 0
    assert captured_job["bake"] is True
    assert captured_job["smooth"] is True
    assert captured_job["bake_size"] == 512
    assert captured_job["bevel"] == pytest.approx(0.005)
    assert "metal" in captured_job["region_materials"]
