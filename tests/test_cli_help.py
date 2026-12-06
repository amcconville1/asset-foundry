"""`foundry rig -h` and `foundry anim -h` name the spec JSON keys and point at examples."""

import pytest

from foundry import cli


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
