"""Style contract, readiness gate, golden anchors and Tier-1/Tier-2 style evals (no Blender)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from foundry import cli, profile as prof, recipe as rec, rounds, rules, stats, style
from foundry.catalog import Catalog, CatalogError, read, write


def make_block_recipe(name: str, family: str = "prop", size=(0.6, 0.6, 1.2), offset=(0.0, 0.0, 0.0),
                      region: str = "stone", extra_part: dict | None = None) -> dict:
    parts = [{"id": "body", "part": "block", "size": list(size), "offset": list(offset), "region": region}]
    if extra_part:
        parts.append(extra_part)
    return {"family": family, "name": name, "brief": f"take {name}", "parts": parts}


def make_silhouette(path: Path, shape: str = "pillar", size: int = 256) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("L", (size, size), 255)
    d = ImageDraw.Draw(im)
    if shape == "pillar":
        d.rectangle([size * 0.35, size * 0.12, size * 0.65, size * 0.88], fill=0)
    elif shape == "wide_arch":
        d.rectangle([size * 0.10, size * 0.45, size * 0.90, size * 0.88], fill=0)
        d.rectangle([size * 0.35, size * 0.58, size * 0.65, size * 0.88], fill=255)
    elif shape == "tiny_dot":
        d.rectangle([size * 0.49, size * 0.49, size * 0.51, size * 0.51], fill=0)
    elif shape == "solid_slab":
        d.rectangle([0, 0, size - 1, size - 1], fill=0)
    elif shape == "empty":
        pass
    im.save(path)
    return path


def setup_project(tmp_path: Path, approval_rock: str = "eval") -> tuple[Path, prof.Profile, Catalog]:
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "docs").mkdir()
    (proj / "docs" / "art-bible.md").write_text("# Bible\nBold primary silhouettes.\n", encoding="utf-8")
    cfg = proj / "profile.toml"
    cfg.write_text(
        '[foundry]\nroot = "."\ncatalog = "out/catalog"\n'
        '[views]\nnear = { distance = 5.0, fov = 60.0, screen_h = 1080 }\n'
        'far = { distance = 30.0, fov = 60.0, screen_h = 1080 }\n'
        '[style]\nbible = ["docs/art-bible.md"]\ncontract = "style.toml"\n'
        'rules = ["Bold silhouettes readable at 30 m."]\n'
        '[family.weapon]\ntri_budget = 500\napproval = "human"\nextent = 3.0\n'
        f'[family.rock]\ntri_budget = 300\napproval = "{approval_rock}"\nextent = 2.0\n'
        'grounded = true\naspect_min = 0.4\naspect_max = 2.5\n'
        'region_max_share = { accent = 0.20 }\nmin_silhouette_px = 18\n',
        encoding="utf-8",
    )
    p = prof.load(cfg)
    return cfg, p, Catalog(p.catalog)


def fake_variant(cat: Catalog, col: str, vid: str, recipe_data: dict, family_cfg: dict,
                 sil_shape: str | None = "pillar", with_glb: bool = True) -> None:
    vdir = cat.variant_dir(col, vid)
    asm = rec.assemble(recipe_data)
    st = stats.mesh_stats(asm)
    res = rules.check(st, family_cfg)
    write(vdir / "report.json", {
        "name": recipe_data["name"], "family": recipe_data["family"],
        "ok": rules.passed(res), "stats": st, "rules": rules.as_json(res),
        "mesh_hash": st["mesh_hash"],
    })
    Image.new("RGB", (64, 64), (80, 90, 100)).save(vdir / "sheet.png")
    if sil_shape is not None:
        make_silhouette(vdir / "renders" / "silhouette.png", sil_shape)
    if with_glb:
        (vdir / "model.glb").write_bytes(b"glTF-fake")


# --- profile validation & Tier-1 style geometry rules -----------------------

def test_profile_validates_style_and_approval_fields(tmp_path):
    bad_approval = tmp_path / "a.toml"
    bad_approval.write_text('[family.rock]\napproval = "auto"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="approval"):
        prof.load(bad_approval)

    bad_aspect = tmp_path / "b.toml"
    bad_aspect.write_text("[family.rock]\naspect_min = 2.0\naspect_max = 1.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="aspect_min"):
        prof.load(bad_aspect)

    bad_share = tmp_path / "c.toml"
    bad_share.write_text("[family.rock]\nregion_max_share = { accent = 1.5 }\n", encoding="utf-8")
    with pytest.raises(ValueError, match="region_max_share"):
        prof.load(bad_share)

    bad_px = tmp_path / "d.toml"
    bad_px.write_text("[family.rock]\nmin_silhouette_px = 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="min_silhouette_px"):
        prof.load(bad_px)


def test_tier1_geometry_rules_grounded_aspect_and_region_balance():
    fam = {"grounded": True, "aspect_min": 0.5, "aspect_max": 2.5, "region_max_share": {"accent": 0.25}}

    good = make_block_recipe("ok_rock", family="rock", size=(1.0, 1.0, 1.2), offset=(0, 0, 0), region="stone")
    st_good = stats.mesh_stats(rec.assemble(good))
    assert st_good["region_area_share"] == {"stone": 1.0}
    assert [r.rule for r in rules.check(st_good, fam) if not r.ok] == []

    floating = make_block_recipe("float_rock", family="rock", size=(1.0, 1.0, 1.2), offset=(0, 0, 0.5))
    assert "grounded" in [r.rule for r in rules.check(stats.mesh_stats(rec.assemble(floating)), fam) if not r.ok]

    squat = make_block_recipe("flat_rock", family="rock", size=(2.0, 2.0, 0.4), offset=(0, 0, 0))
    assert "aspect_min" in [r.rule for r in rules.check(stats.mesh_stats(rec.assemble(squat)), fam) if not r.ok]

    needle = make_block_recipe("needle", family="rock", size=(0.2, 0.2, 2.0), offset=(0, 0, 0))
    assert "aspect_max" in [r.rule for r in rules.check(stats.mesh_stats(rec.assemble(needle)), fam) if not r.ok]

    neon = make_block_recipe("neon", family="rock", size=(1.0, 1.0, 1.0), offset=(0, 0, 0), region="accent")
    res_neon = {r.rule: r for r in rules.check(stats.mesh_stats(rec.assemble(neon)), fam)}
    assert not res_neon["region_balance"].ok and "accent" in res_neon["region_balance"].fix


# --- style contract init, status gate, golden anchors & brief ---------------

def test_style_init_status_anchor_and_brief_flow(tmp_path, capsys):
    cfg, p, cat = setup_project(tmp_path)

    # 1. Before init: style status fails with clear blocker
    rc = cli.main(["--profile", str(cfg), "style", "status"])
    assert rc == 1
    assert "NOT READY" in capsys.readouterr().out

    # 2. Init template creates style.toml; refuses overwrite without --force
    assert cli.main(["--profile", str(cfg), "style", "init", "--required", "weapon"]) == 0
    contract_path = p.root / "style.toml"
    assert contract_path.is_file()
    assert cli.main(["--profile", str(cfg), "style", "init"]) == 1

    # Still NOT READY: TODOs + draft status + missing required weapon anchor
    rep = style.readiness(p, cat)
    assert not rep["ready"]
    assert len(rep["todos"]) >= 4
    assert not rep["required_anchors"]["weapon"]["locked"]

    # 3. Brief warns about missing required anchor before it is locked
    cat.create("swords", "weapon", "bold heavy swords")
    r1 = make_block_recipe("hero_sword", family="weapon", size=(0.4, 0.2, 1.8), offset=(0, 0, 0.9), region="metal")
    brief_before = rounds.brief(cat, p, "swords")
    assert brief_before["style"]["anchor_warning"] is not None
    assert "foundry style anchor weapon swords" in rounds.brief_text(brief_before)

    # 4. Build a variant and lock it as weapon golden anchor
    cat.new_round("swords", "anchor candidate", [r1])
    fake_variant(cat, "swords", "r1-A", r1, p.family("weapon"), sil_shape="pillar")
    assert cli.main(["--profile", str(cfg), "style", "anchor", "weapon", "swords", "r1-A"]) == 0
    capsys.readouterr()

    anchor_dir = p.root / "anchors" / "weapon"
    assert (anchor_dir / "recipe.json").is_file()
    assert (anchor_dir / "sheet.png").is_file()
    assert (anchor_dir / "silhouette.png").is_file()
    assert (anchor_dir / "anchor.json").is_file()

    # 5. Fill TODOs & lock style contract -> status becomes READY (exit 0)
    text = contract_path.read_text(encoding="utf-8")
    text = text.replace('status = "draft"', 'status = "locked"')
    text = text.replace("TODO:", "Locked:")
    contract_path.write_text(text, encoding="utf-8")
    assert cli.main(["--profile", str(cfg), "style", "status"]) == 0
    out = capsys.readouterr().out
    assert "READY" in out and "anchors/weapon" in out

    # 6. Subsequent brief injects locked golden anchor recipe & sheet automatically
    brief_after = rounds.brief(cat, p, "swords")
    assert brief_after["style"]["anchor_warning"] is None
    assert brief_after["style"]["anchor"]["exists"] is True
    btxt = rounds.brief_text(brief_after)
    assert "## Golden anchor (weapon: anchors/weapon)" in btxt
    assert '"hero_sword"' in btxt


# --- Tier-1 evals, clone detection, Tier-2 critic & auto-approve ------------

def test_eval_catches_bad_silhouettes_clones_and_auto_approves_eval_family(tmp_path, capsys):
    cfg, p, cat = setup_project(tmp_path, approval_rock="eval")
    style.init_contract(p.root / "style.toml", required_families=[])

    # Create an eval-tier filler collection (rocks)
    cat.create("boulders", "rock", "weathered meadow boulders")
    brief = rounds.brief(cat, p, "boulders")
    assert brief["family_config"]["approval"] == "eval"
    assert any("foundry eval boulders --auto-approve" in c for c in brief["next_commands"])

    r_good_a = make_block_recipe("boulder_a", family="rock", size=(1.0, 1.0, 1.2))
    r_good_b = make_block_recipe("boulder_b", family="rock", size=(1.4, 1.0, 0.9))
    r_clone = make_block_recipe("boulder_clone", family="rock", size=(1.0, 1.0, 1.21))
    r_tiny = make_block_recipe("boulder_tiny", family="rock", size=(1.0, 1.0, 1.0))
    r_slab = make_block_recipe("boulder_slab", family="rock", size=(1.0, 1.0, 1.0))

    cat.new_round("boulders", "first rock pass", [r_good_a, r_good_b, r_clone, r_tiny, r_slab])
    fam = p.family("rock")
    fake_variant(cat, "boulders", "r1-A", r_good_a, fam, sil_shape="pillar")
    fake_variant(cat, "boulders", "r1-B", r_good_b, fam, sil_shape="wide_arch")
    fake_variant(cat, "boulders", "r1-C", r_clone, fam, sil_shape="pillar")      # clone of r1-A
    fake_variant(cat, "boulders", "r1-D", r_tiny, fam, sil_shape="tiny_dot")     # fails fill & min_silhouette_px
    fake_variant(cat, "boulders", "r1-E", r_slab, fam, sil_shape="solid_slab")   # fails max fill

    rc = cli.main(["--profile", str(cfg), "eval", "boulders", "--auto-approve"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "auto-approved 2 variant(s)" in out

    rep = read(cat.round_dir("boulders", 1) / "eval_report.json")
    assert rep["passed"] == ["r1-A", "r1-B"]
    assert set(rep["failed"]) == {"r1-C", "r1-D", "r1-E"}
    assert rep["duplicates"][0]["a"] == "r1-A" and rep["duplicates"][0]["b"] == "r1-C"

    # Round is automatically reviewed and passing variants can export directly
    assert cat.round("boulders", 1)["status"] == "reviewed"
    assert read(cat.variant_dir("boulders", "r1-A") / "verdicts.json")["eval"]["verdict"] == "use"
    assert read(cat.variant_dir("boulders", "r1-C") / "verdicts.json")["eval"]["verdict"] == "cut"

    manifest = cat.export("boulders", tmp_path / "exported_rocks", close=True)
    assert [v["id"] for v in manifest["variants"]] == ["r1-A", "r1-B"]
    assert cat.collection("boulders")["status"] == "done"


def test_auto_approve_is_refused_on_human_family(tmp_path):
    cfg, p, cat = setup_project(tmp_path)
    cat.create("swords", "weapon", "hero sword")
    r1 = make_block_recipe("s1", family="weapon", size=(0.3, 0.2, 1.8), offset=(0, 0, 0.9))
    cat.new_round("swords", "r1", [r1])
    fake_variant(cat, "swords", "r1-A", r1, p.family("weapon"), sil_shape="pillar")

    with pytest.raises(CatalogError, match="approval = 'human'"):
        style.evaluate_round(cat, p, "swords", auto_approve=True)


def test_eval_detects_identical_mesh_hash_without_renders(tmp_path):
    cfg, p, cat = setup_project(tmp_path)
    cat.create("pebbles", "rock", "small stones")
    r1 = make_block_recipe("p1", family="rock", size=(0.8, 0.8, 0.8))
    r2 = make_block_recipe("p2", family="rock", size=(0.8, 0.8, 0.8))
    cat.new_round("pebbles", "r1", [r1, r2])
    fam = p.family("rock")
    fake_variant(cat, "pebbles", "r1-A", r1, fam, sil_shape=None)
    fake_variant(cat, "pebbles", "r1-B", r2, fam, sil_shape=None)

    rep = style.evaluate_round(cat, p, "pebbles")
    assert rep["passed"] == ["r1-A"] and rep["failed"] == ["r1-B"]
    assert rep["duplicates"] == [{"a": "r1-A", "b": "r1-B", "iou": 1.0, "kind": "mesh_hash"}]


def test_eval_runs_external_vision_critic_and_enforces_threshold(tmp_path):
    cfg, p, cat = setup_project(tmp_path)
    critic = tmp_path / "mock_critic.py"
    critic.write_text(
        "import json, sys\n"
        "payload = json.load(sys.stdin)\n"
        "ok = payload['variant'] == 'r1-A'\n"
        "print(json.dumps({'score': 0.91 if ok else 0.42, 'passed': ok, "
        "'summary': 'matches anchor' if ok else 'too boxy', "
        "'fixes': [] if ok else ['add taper to crown']}))\n",
        encoding="utf-8",
    )
    cat.create("stones", "rock", "meadow stones")
    r1 = make_block_recipe("s1", family="rock", size=(1.0, 1.0, 1.1))
    r2 = make_block_recipe("s2", family="rock", size=(1.3, 1.0, 0.9))
    cat.new_round("stones", "r1", [r1, r2])
    fam = p.family("rock")
    fake_variant(cat, "stones", "r1-A", r1, fam, sil_shape="pillar")
    fake_variant(cat, "stones", "r1-B", r2, fam, sil_shape="wide_arch")

    cmd = f'"{sys.executable}" "{critic}"'
    rep = style.evaluate_round(cat, p, "stones", auto_approve=True, critic_cmd=cmd)
    assert rep["passed"] == ["r1-A"]
    assert rep["failed"] == ["r1-B"]
    v_b = next(v for v in rep["variants"] if v["id"] == "r1-B")
    assert v_b["metrics"]["critic_score"] == 0.42
    assert any(c["check"] == "vision_critic" and "add taper to crown" in c["fix"] for c in v_b["checks"])
