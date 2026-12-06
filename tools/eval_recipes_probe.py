"""Fast deterministic pure-Python recipe & anim-spec probe for agent-harness [[evals]]."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys


def _load_foundry(root: Path):
    """Import foundry strictly from ``root`` so worktrees never resolve an editable install."""
    root_resolved = root.resolve()
    root_str = str(root_resolved)
    if not sys.path or sys.path[0] != root_str:
        sys.path.insert(0, root_str)

    import foundry
    import foundry.guide
    import foundry.recipe
    import foundry.stats

    foundry_file = Path(foundry.__file__).resolve() if foundry.__file__ else None
    if foundry_file is None or not foundry_file.is_relative_to(root_resolved):
        raise RuntimeError(
            f"foundry resolved to {foundry_file}, outside checkout root {root_resolved}"
        )
    return foundry, foundry.recipe, foundry.stats, foundry.guide


def check_recipe_geometry(path: Path, *, recipe_mod, stats_mod) -> tuple[bool, str]:
    """Assemble ``path`` in pure Python and verify closed, manifold, outward mesh hygiene."""
    try:
        rec = recipe_mod.load(path)
        asm = recipe_mod.assemble(rec)
        st = stats_mod.mesh_stats(asm)
        issues: list[str] = []
        for key in ("open_edges", "nonmanifold_edges", "loose_verts", "degenerate_tris"):
            if st[key] != 0:
                issues.append(f"{key}={st[key]}")
        if st["inside_out_parts"] != []:
            issues.append(f"inside_out_parts={st['inside_out_parts']}")
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"
    if issues:
        return False, ", ".join(issues)
    return True, ""


def evaluate_geometry(
    root: Path,
    recipes: list[Path],
    *,
    recipe_mod,
    stats_mod,
) -> tuple[float, list[str]]:
    """Run pure-Python geometry checks across ``recipes`` and return (valid_rate, failed_geom)."""
    root_resolved = root.resolve()
    passed = 0
    failed_geom: list[str] = []
    for rec in recipes:
        ok, reason = check_recipe_geometry(rec, recipe_mod=recipe_mod, stats_mod=stats_mod)
        if ok:
            passed += 1
        else:
            try:
                label = rec.resolve().relative_to(root_resolved).as_posix()
            except ValueError:
                label = rec.name
            failed_geom.append(f"{label} ({reason})" if reason else label)
    rate = round(passed / len(recipes), 4) if recipes else 0.0
    return rate, failed_geom


def main() -> int:
    out_env = os.environ.get("HARNESS_EVAL_OUT")
    if not out_env:
        print("HARNESS_EVAL_OUT is not set", file=sys.stderr)
        return 2

    root = Path(__file__).resolve().parents[1]
    _, recipe_mod, stats_mod, guide_mod = _load_foundry(root)

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{root}{os.pathsep}{existing_pp}" if existing_pp else str(root)

    recipes = sorted(root.glob("examples/*/*.json"))
    passed = 0
    failed_names: list[str] = []
    for rec in recipes:
        proc = subprocess.run(
            [sys.executable, "-m", "foundry", "check", str(rec)],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            passed += 1
        else:
            failed_names.append(rec.relative_to(root).as_posix())

    anim_spec = root / "examples" / "anim_basic.json"
    anim_ok = 0
    if anim_spec.is_file():
        proc = subprocess.run(
            [sys.executable, "-m", "foundry", "anim", str(anim_spec), "--check"],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            anim_ok = 1
        else:
            failed_names.append("examples/anim_basic.json")

    geom_rate, failed_geom = evaluate_geometry(
        root, recipes, recipe_mod=recipe_mod, stats_mod=stats_mod
    )
    guide_text = guide_mod.render_guide()
    guide_lines = float(len(guide_text.splitlines()))
    guide_tokens = round(len(guide_text) / 4.0, 1)

    total = len(recipes) + (1 if anim_spec.is_file() else 0)
    note_parts = [f"checked {total} example specs"]
    if failed_names:
        note_parts.append(f"spec failed: {', '.join(failed_names)}")
    if failed_geom:
        note_parts.append(f"geom failed: {', '.join(failed_geom)}")

    payload = {
        "schema": 1,
        "suite": "recipes-probe",
        "valid": total > 0,
        "sample_size": total,
        "metrics": {
            "specs_passed": float(passed + anim_ok),
            "specs_failed": float(len(failed_names)),
            "geometry_valid_rate": geom_rate,
            "guide_tokens": guide_tokens,
            "guide_lines": guide_lines,
        },
        "notes": ["; ".join(note_parts)],
    }
    Path(out_env).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
