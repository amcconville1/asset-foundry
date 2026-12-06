"""CLI help, `foundry guide`, and bench arm-brief hygiene tests."""

from pathlib import Path

import pytest

from foundry import cli, guide

REPO_ROOT = Path(__file__).resolve().parents[1]


def _help(capsys, cmd: str) -> str:
    with pytest.raises(SystemExit) as exc:
        cli.main([cmd, "-h"])
    assert exc.value.code == 0
    return capsys.readouterr().out


def test_rig_help_lists_spec_keys_and_examples(capsys):
    out = _help(capsys, "rig")
    for key in ("name", "proportions", "features", "extensions", "materials", "body_style", "render_size"):
        assert key in out
    assert "examples/rig_hero.json" in out
    assert "foundry guide" in out


def test_anim_help_lists_spec_keys_and_examples(capsys):
    out = _help(capsys, "anim")
    for key in ("rig", "fps", "poses", "clips", "cycle", "swing", "additive", "bone_map"):
        assert key in out
    assert "examples/anim_basic.json" in out
    assert "foundry guide" in out


def test_bench_help_lists_steps_and_flags(capsys):
    out = _help(capsys, "bench")
    for token in (
        "suite",
        "prepare",
        "run",
        "score",
        "report",
        "--out",
        "--parallel",
        "--only",
        "--agents",
        "--no-render",
        "--no-judge",
        "--no-ledger",
        "--publish",
        "--publish-dir",
    ):
        assert token in out


def test_bench_foundry_arm_briefs_start_with_guide():
    briefs = sorted(REPO_ROOT.glob("bench/*/arms/foundry*.md"))
    assert len(briefs) >= 5, f"expected at least 5 foundry arm briefs, got {briefs}"
    for path in briefs:
        text = path.read_text(encoding="utf-8")
        assert "foundry guide" in text, f"{path} missing 'foundry guide'"
        assert "Start with its `README.md`" not in text, f"{path} still directs agents to README.md"
        assert "Making assets with it" not in text, f"{path} still directs agents to AGENTS.md"
        guide_pos = text.index("foundry guide")
        for doc in ("README.md", "AGENTS.md"):
            if doc in text:
                assert guide_pos < text.index(doc), f"{path} mentions {doc} before 'foundry guide'"
                assert "no need to read" in text, f"{path} mentions {doc} without 'no need to read'"


def test_guide_budget_and_current_capabilities():
    text = guide.render_guide()
    lines = text.splitlines()
    assert len(lines) <= 130, f"guide exceeds 130 lines ({len(lines)})"
    assert len(text) <= 10_500, f"guide exceeds 10,500 chars ({len(text)})"

    assert "foundry bench" in text

    export_lines = [line for line in lines if "--export-only" in line]
    assert export_lines and any("without Blender" in line for line in export_lines)

    tint_lines = [line for line in lines if "tint_space" in line]
    assert tint_lines and any("paler" in line for line in tint_lines)

    parts_lines = [line for line in lines if "foundry parts <name>" in line]
    assert parts_lines and any("defaults" in line and "ranges" in line for line in parts_lines)

    assert "every other non-placement key" in text
    assert '"parts": [' in text
    assert '"part":' in text
