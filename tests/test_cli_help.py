"""CLI help, `foundry guide`, `foundry parts --brief`, and bench arm-brief hygiene tests."""

import json
import re
from pathlib import Path

import pytest

from foundry import cli, guide, parts as parts_reg
from foundry.anim.spec import validate_anim_spec
from foundry.rig import humanoid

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


def test_bench_foundry_arm_briefs_hygiene():
    anim_brief = (REPO_ROOT / "bench" / "anims" / "arms" / "foundry.md").read_text(encoding="utf-8")
    assert "foundry guide anim" in anim_brief
    assert "no need to read" in anim_brief
    for token in ("README.md", "AGENTS.md", "PAPERCUTS.md", "examples/*", "foundry/*.py"):
        assert token in anim_brief, f"bench/anims/arms/foundry.md missing {token!r}"

    prop_brief_paths = [
        REPO_ROOT / "bench" / "public" / "arms" / "foundry.md",
        REPO_ROOT / "bench" / "public" / "arms" / "foundry_set.md",
        REPO_ROOT / "bench" / "public" / "arms" / "foundry_variants.md",
        REPO_ROOT / "bench" / "props" / "arms" / "foundry.md",
    ]
    for path in prop_brief_paths:
        text = path.read_text(encoding="utf-8")
        assert "foundry guide props" in text, f"{path} missing 'foundry guide props'"
        assert "foundry parts --brief" in text, f"{path} missing 'foundry parts --brief'"
        assert "no need to read" in text, f"{path} missing 'no need to read'"

    for set_path in (
        REPO_ROOT / "bench" / "public" / "arms" / "foundry_set.md",
        REPO_ROOT / "bench" / "public" / "arms" / "baseline_set.md",
    ):
        text = set_path.read_text(encoding="utf-8")
        assert "four assets" not in text.lower(), f"{set_path} still hardcodes 'four assets'"


def test_guide_budget_and_current_capabilities():
    text = guide.render_guide()
    lines = text.splitlines()
    assert len(lines) <= 118, f"guide exceeds 118 lines ({len(lines)})"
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


@pytest.mark.parametrize(
    ("topic", "char_cap"),
    [
        ("all", 10_500),
        ("props", 6_500),
        ("anim", 6_200),
        ("parts", 4_500),
        ("materials", 2_500),
    ],
)
def test_guide_topics_render_and_cli_caps(capsys, topic, char_cap):
    assert guide.GUIDE_TOPICS == ("all", "props", "anim", "parts", "materials")
    text = guide.render_guide(topic=topic)
    assert len(text) <= char_cap, f"guide topic {topic!r} exceeds {char_cap} chars ({len(text)})"
    if topic == "all":
        assert len(text.splitlines()) <= 118

    rc = cli.main(["guide", topic])
    assert rc == 0
    assert capsys.readouterr().out == text


def test_guide_unknown_topic_returns_exit_1_with_allowed(capsys):
    with pytest.raises(ValueError, match="unknown guide topic 'bogus'"):
        guide.render_guide(topic="bogus")
    rc = cli.main(["guide", "bogus"])
    assert rc == 1
    out = capsys.readouterr().out
    assert "bogus" in out
    for t in guide.GUIDE_TOPICS:
        assert t in out


def test_guide_documents_radial_repeat_turn_and_translucent_glass():
    for topic in ("all", "props", "parts"):
        text = guide.render_guide(topic=topic)
        assert "repeat.turn" in text
        assert "offset" in text
        assert "repeat.offset" in text
        assert "repeat.rotate" in text
        assert '"offset": [0.1, 0.1, 0], "repeat": {"count": 4, "turn": 90}' in text

    for topic in ("all", "props", "materials"):
        text = guide.render_guide(topic=topic)
        assert "alpha_mode" in text
        assert '"BLEND"' in text
        assert "eevee" in text.lower()
        assert "workbench" in text.lower()

    props_text = guide.render_guide(topic="props")
    assert "wall_min_z" in props_text
    assert "anchor `inner_base`" in props_text
    assert "26..30" in props_text


def test_guide_anim_skeletons_validate_and_omitted_from_all(tmp_path, capsys):
    all_text = guide.render_guide(topic="all")
    anim_text = guide.render_guide(topic="anim")

    for text in (all_text, anim_text):
        assert "examples/rig_hero.json" not in text
        assert "examples/anim_basic.json" not in text

    blocks_all = re.findall(r"```json\s*\n(.*?)\n```", all_text, flags=re.DOTALL)
    assert blocks_all == [], "minimal rig/anim JSON skeletons should be omitted from topic='all'"

    blocks_anim = re.findall(r"```json\s*\n(.*?)\n```", anim_text, flags=re.DOTALL)
    assert len(blocks_anim) == 2, f"expected 2 JSON skeletons in topic='anim', got {len(blocks_anim)}"
    assert '"R": [x,y,z]' in anim_text
    assert "stride_length=0.72m" in anim_text
    assert "preview.glb" in anim_text
    assert "strips/<clip>.png" in anim_text

    rig_spec = json.loads(blocks_anim[0])
    assert "proportions" in rig_spec
    humanoid.validate_proportions(rig_spec.get("proportions"))
    humanoid.validate_features(rig_spec.get("features"))
    humanoid.validate_extensions(rig_spec.get("extensions"))

    anim_spec = json.loads(blocks_anim[1])
    assert anim_spec["clips"][0]["kind"] == "cycle"
    validated = validate_anim_spec(anim_spec, base_dir=tmp_path)
    assert validated["clips"][0]["kind"] == "cycle"

    (tmp_path / "rig.glb").write_bytes(b"glTF")
    spec_file = tmp_path / "anim_skeleton.json"
    spec_file.write_text(json.dumps(anim_spec), encoding="utf-8")
    rc = cli.main(["anim", str(spec_file), "--check"])
    assert rc == 0
    assert "PASS" in capsys.readouterr().out


def test_parts_brief_is_compact_and_lists_all_builders(capsys):
    specs = parts_reg.load()
    rc = cli.main(["parts", "--brief"])
    assert rc == 0
    out = capsys.readouterr().out
    assert len(out) < 3_500, f"parts --brief too long: {len(out)} chars"
    lines = out.strip().splitlines()
    assert len(lines) == len(specs)
    for name, spec in specs.items():
        matching = [ln for ln in lines if ln.startswith(f"{name} ({spec.family}): ")]
        assert len(matching) == 1, f"missing brief line for {name}"
        assert "| anchors:" in matching[0]
        for anchor in spec.anchors:
            assert anchor in matching[0]

    # --json takes precedence over --brief
    rc_json = cli.main(["parts", "--brief", "--json"])
    assert rc_json == 0
    data = json.loads(capsys.readouterr().out)
    assert isinstance(data, list) and len(data) == len(specs)


def test_guide_warns_profile_bevel_multiplies_tris(capsys):
    for topic in ("props", "materials", "all"):
        rc = cli.main(["guide", topic])
        assert rc == 0
        out = capsys.readouterr().out
        assert "4-5x tris" in out, f"guide topic {topic!r} missing '4-5x tris' bevel warning"
        assert "prefer part" in out, f"guide topic {topic!r} missing 'prefer part' bevel guidance"


@pytest.mark.parametrize(
    ("topic", "tokens"),
    [
        (
            "all",
            (
                "parts_path",
                "region_materials",
                "export-only",
                "rig",
                "anim",
                "rotate",
                "world",
                "tint_space",
                'Param("width", 1.0, "metres"',
                "length/norm",
                "texture",
                "normal_map",
                "foundry assemble",
                "repeat",
                "hide_regions",
                "exclude_bones",
                "recipe",
                "--still-frame",
                "tube_spline",
                "displaced_blob",
                "mesh.colors",
                "alpha_mode",
                "double_sided",
                "tint",
                "--mockup",
                "foundry compare",
                "bone_map",
                "foundry lineup",
                "foundry diff",
            ),
        ),
        ("props", ("foundry lineup", "foundry diff")),
    ],
)
def test_guide_topic_documents_expected_features(capsys, topic, tokens):
    argv = ["guide"] if topic == "all" else ["guide", topic]
    rc = cli.main(argv)
    assert rc == 0
    out = capsys.readouterr().out
    for token in tokens:
        assert token in out, f"guide topic {topic!r} missing {token!r}"
