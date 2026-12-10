"""Tests for tools/eval_recipes_probe.py (Tier 0 inline eval)."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PROBE_PATH = REPO_ROOT / "tools" / "eval_recipes_probe.py"


def _load_probe_module():
    spec = importlib.util.spec_from_file_location("eval_recipes_probe", PROBE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_probe_happy_path_subprocess(tmp_path):
    out_file = tmp_path / "eval_out.json"
    env = os.environ.copy()
    env["HARNESS_EVAL_OUT"] = str(out_file)
    # Remove PYTHONPATH if set so the probe proves it resolves its own checkout from a different cwd.
    env.pop("PYTHONPATH", None)

    proc = subprocess.run(
        [sys.executable, "-B", str(PROBE_PATH)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    payload = json.loads(out_file.read_text(encoding="utf-8"))

    assert payload["schema"] == 1
    assert payload["suite"] == "recipes-probe"
    assert payload["valid"] is True

    metrics = payload["metrics"]
    assert metrics["specs_failed"] == 0.0
    assert metrics["specs_passed"] >= 1.0
    assert metrics["geometry_valid_rate"] == 1.0
    assert 50 <= metrics["guide_lines"] <= 200
    assert 1000 <= metrics["guide_tokens"] <= 5000

    import foundry.guide

    guide_text = foundry.guide.render_guide()
    assert metrics["guide_lines"] == float(len(guide_text.splitlines()))
    assert metrics["guide_tokens"] == round(len(guide_text) / 4.0, 1)


def test_probe_missing_env_var(tmp_path):
    env = os.environ.copy()
    env.pop("HARNESS_EVAL_OUT", None)
    proc = subprocess.run(
        [sys.executable, "-B", str(PROBE_PATH)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2


def test_load_foundry_worktree_isolation(tmp_path, monkeypatch):
    probe = _load_probe_module()
    monkeypatch.setattr(sys, "path", [str(tmp_path)] + list(sys.path))

    foundry_mod, recipe_mod, stats_mod, guide_mod = probe._load_foundry(REPO_ROOT)
    assert sys.path[0] == str(REPO_ROOT.resolve())
    assert Path(foundry_mod.__file__).resolve().is_relative_to(REPO_ROOT.resolve())
    assert recipe_mod is foundry_mod.recipe
    assert stats_mod is foundry_mod.stats
    assert guide_mod is foundry_mod.guide

    with pytest.raises(RuntimeError) as exc_info:
        probe._load_foundry(tmp_path)
    msg = str(exc_info.value)
    assert str(tmp_path.resolve()) in msg
    assert str(Path(foundry_mod.__file__).resolve()) in msg


def test_evaluate_geometry_handles_broken_recipe(tmp_path, monkeypatch):
    probe = _load_probe_module()
    monkeypatch.setattr(sys, "path", list(sys.path))
    _, recipe_mod, stats_mod, _ = probe._load_foundry(REPO_ROOT)

    valid_recipe = REPO_ROOT / "examples" / "weapon" / "greatsword.json"
    broken_recipe = tmp_path / "broken_recipe.json"
    broken_recipe.write_text("{not valid json", encoding="utf-8")

    ok, reason = probe.check_recipe_geometry(broken_recipe, recipe_mod=recipe_mod, stats_mod=stats_mod)
    assert ok is False
    assert "RecipeError" in reason or "JSONDecodeError" in reason

    rate, failed_geom = probe.evaluate_geometry(
        tmp_path,
        [valid_recipe, broken_recipe],
        recipe_mod=recipe_mod,
        stats_mod=stats_mod,
    )
    assert rate == 0.5
    assert len(failed_geom) == 1
    assert any(broken_recipe.name in entry for entry in failed_geom)


def test_evaluate_geometry_detects_mesh_stat_failure(tmp_path, monkeypatch):
    probe = _load_probe_module()
    monkeypatch.setattr(sys, "path", list(sys.path))
    foundry_mod, recipe_mod, stats_mod, _ = probe._load_foundry(REPO_ROOT)

    valid_a = REPO_ROOT / "examples" / "weapon" / "greatsword.json"
    valid_b = REPO_ROOT / "examples" / "prop" / "bottle.json"
    real_mesh_stats = foundry_mod.stats.mesh_stats

    def fake_mesh_stats(asm, *args, **kwargs):
        if asm.name == "bottle":
            return {
                "open_edges": 2,
                "nonmanifold_edges": 0,
                "loose_verts": 0,
                "degenerate_tris": 0,
                "inside_out_parts": [],
            }
        return real_mesh_stats(asm, *args, **kwargs)

    monkeypatch.setattr(foundry_mod.stats, "mesh_stats", fake_mesh_stats)

    rate, failed_geom = probe.evaluate_geometry(
        REPO_ROOT,
        [valid_a, valid_b],
        recipe_mod=recipe_mod,
        stats_mod=stats_mod,
    )
    assert rate == 0.5
    assert rate < 1.0
    assert len(failed_geom) == 1
    assert any("examples/prop/bottle.json" in entry for entry in failed_geom)
