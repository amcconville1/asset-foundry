"""Recipes, placement/repeat, profiles, stats, rules, and build CLI ergonomics (no Blender)."""

import copy
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from foundry import build as builder, cli, geom, parts, profile as prof, recipe as rec, rules, stats
from foundry.vec import Frame

EXAMPLE = Path(__file__).parent.parent / "examples" / "weapon" / "greatsword.json"
EXAMPLE_PROFILE = Path(__file__).parent.parent / "examples" / "profile.toml"
WEAPON = {"tri_budget": 500, "sockets": ["grip"], "size_min": 0.3, "size_max": 3.0}


def sword() -> dict:
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def built(recipe: dict) -> dict:
    return stats.mesh_stats(rec.assemble(recipe))


def failing(recipe: dict, family: dict = WEAPON) -> list[str]:
    return [r.rule for r in rules.check(built(recipe), family) if not r.ok]


# --- recipes --------------------------------------------------------------


def test_bool_param_kind_validation_in_recipe_check():
    # Ring's flat_front is kind="bool"; major_radius is float; sides is int
    base = {"family": "prop", "name": "r", "parts": [{"id": "r1", "part": "ring", "flat_front": True}]}
    assert rec.check(base) == []
    base["parts"][0]["flat_front"] = False
    assert rec.check(base) == []

    for bad in (1, 0, "yes"):
        r = copy.deepcopy(base)
        r["parts"][0]["flat_front"] = bad
        errs = rec.check(r)
        assert any("flat_front" in e and "true or false" in e for e in errs)

    for param, bad in (("major_radius", True), ("major_radius", False), ("sides", True), ("sides", False)):
        r = copy.deepcopy(base)
        r["parts"][0][param] = bad
        errs = rec.check(r)
        assert any(param in e and "number" in e for e in errs)

def test_same_recipe_and_seed_build_the_same_mesh():
    assert built(sword())["mesh_hash"] == built(sword())["mesh_hash"]


def test_a_changed_parameter_changes_the_mesh():
    r = sword()
    r["parts"][0]["length"] = 1.5
    assert built(r)["mesh_hash"] != built(sword())["mesh_hash"]


def test_the_example_sword_has_its_recipe_dimensions():
    st = built(sword())
    assert st["size"][0] == pytest.approx(0.58)  # guard span
    assert st["size"][2] == pytest.approx(1.9 + 0.1 + 0.55 + 0.1)  # blade + guard + grip + pommel


def test_origin_moves_the_named_socket_to_zero():
    asm = rec.assemble(sword())
    assert asm.sockets["grip"].origin == pytest.approx((0.0, 0.0, 0.0))


def test_unknown_parameter_lists_the_valid_ones():
    r = sword()
    r["parts"][0]["lenght"] = 2
    errors = rec.check(r)
    assert len(errors) == 1 and "'lenght'" in errors[0] and "'length'" in errors[0]


def test_unknown_part_lists_known_parts():
    r = sword()
    r["parts"][1]["part"] = "crossguard"
    assert any("known:" in e and "'guard'" in e for e in rec.check(r))


def test_bad_anchor_names_the_anchors_that_exist():
    r = sword()
    r["parts"][1]["at"] = "blade.bottom"
    assert any("'base'" in e and "'tip'" in e for e in rec.check(r))


def test_at_may_only_name_an_earlier_part():
    r = sword()
    r["parts"][1]["at"] = "grip.end"
    assert any("not an earlier part" in e for e in rec.check(r))


def test_unknown_top_level_key_is_an_error():
    r = sword()
    r["colour"] = "red"
    assert any("'colour'" in e for e in rec.check(r))


def test_out_of_range_value_says_the_limit():
    r = sword()
    r["parts"][3]["sides"] = 200
    assert any("maximum 64" in e for e in rec.check(r))


def test_parts_json_names_axes_with_real_spans():
    pj = rec.assemble(sword()).parts_json()
    blade = next(p for p in pj["parts"] if p["id"] == "blade")
    to_tip = next(a for a in blade["axes"] if a["name"] == "to_tip")
    assert to_tip["span"] == [0.0, 1.9] and to_tip["param"] == "length"
    assert blade["faces"][0] == 0 and blade["faces"][1] > 0


def test_mirror_adds_a_mirrored_copy():
    r = {"family": "x", "name": "m", "parts": [{"id": "a", "part": "block", "size": [0.1, 0.1, 0.1], "offset": [0.5, 0, 0]}]}
    plain = built(r)
    r["parts"][0]["mirror"] = True
    both = built(r)
    assert both["tris"] == 2 * plain["tris"]
    assert both["bounds_min"][0] == pytest.approx(-plain["bounds_max"][0])
    assert both["inside_out_parts"] == []


def test_radial_repeat_turn_orbits_entry_offset_and_ignores_repeat_offset_rotate():
    r_turn = {
        "family": "prop",
        "name": "corner_posts",
        "parts": [
            {
                "id": "post",
                "part": "block",
                "size": [0.02, 0.02, 0.2],
                "offset": [0.1, 0.1, 0],
                "repeat": {"count": 4, "turn": 90},
            }
        ],
    }
    asm = rec.assemble(r_turn)
    st = stats.mesh_stats(asm)
    assert st["open_edges"] == 0 and st["inside_out_parts"] == []
    assert st["bounds_min"] == pytest.approx([-0.11, -0.11, 0.0], abs=1e-4)
    assert st["bounds_max"] == pytest.approx([0.11, 0.11, 0.2], abs=1e-4)

    # Confirm 4 distinct corner posts centered at (+-0.1, +-0.1)
    quadrants = set()
    for x, y, _ in asm.mesh.verts:
        quadrants.add((1 if x > 0 else -1, 1 if y > 0 else -1))
    assert quadrants == {(1, 1), (-1, 1), (-1, -1), (1, -1)}
    for qx, qy in quadrants:
        qverts = [v for v in asm.mesh.verts if (1 if v[0] > 0 else -1) == qx and (1 if v[1] > 0 else -1) == qy]
        cx = sum(v[0] for v in qverts) / len(qverts)
        cy = sum(v[1] for v in qverts) / len(qverts)
        assert cx == pytest.approx(qx * 0.1, abs=1e-6)
        assert cy == pytest.approx(qy * 0.1, abs=1e-6)

    # When repeat.turn is non-zero, repeat.offset and repeat.rotate are ignored
    r_ignored = copy.deepcopy(r_turn)
    r_ignored["parts"][0]["repeat"] = {"count": 4, "turn": 90, "offset": [0, 0, 1], "rotate": [45, 0, 0]}
    assert built(r_ignored)["mesh_hash"] == st["mesh_hash"]


def test_mesh_stats_tris_per_m_and_cli_summary(tmp_path):
    r = {"family": "prop", "name": "box", "parts": [{"id": "b", "part": "block", "size": [0.2, 0.2, 0.5]}]}
    st = built(r)
    assert st["tris_per_m"] == pytest.approx(round(st["tris"] / 0.5, 1))
    # Zero-height mesh yields 0.0
    flat_mesh = geom.Mesh(verts=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)], faces=[(0, 1, 2)], regions=["base"])
    flat_asm = rec.Assembly("flat", "prop", flat_mesh, [])
    assert stats.mesh_stats(flat_asm)["tris_per_m"] == 0.0

    report = {"ok": True, "name": "box", "seconds": 0.1, "stats": st, "rules": []}
    out = cli.summary(report, tmp_path)
    assert f"{st['tris']} tris ({st['tris_per_m']:.0f}/m)" in out


@pytest.mark.parametrize("path", sorted((Path(__file__).parent.parent / "examples").glob("*/*.json")))
def test_every_example_recipe_builds_closed(path):
    st = built(json.loads(path.read_text(encoding="utf-8")))
    assert st["open_edges"] == 0 and st["inside_out_parts"] == [] and st["degenerate_tris"] == 0
    assert st["welded_nonmanifold_edges"] == 0 and st["welded_seam_parts"] == []


def test_welded_seam_detection_catches_flush_stacked_lathe_parts():
    flush = {
        "family": "prop",
        "name": "stacked",
        "parts": [
            {
                "id": "lower",
                "part": "lathe",
                "sides": 8,
                "profile": [[0.0, 0.0], [0.06, 0.0], [0.06, 0.12], [0.0, 0.12]],
            },
            {
                "id": "upper",
                "part": "lathe",
                "at": "lower.top",
                "sides": 8,
                "profile": [[0.0, 0.0], [0.06, 0.0], [0.05, 0.10], [0.0, 0.10]],
            },
        ],
    }
    st = built(flush)
    assert st["nonmanifold_edges"] == 0
    assert st["welded_nonmanifold_edges"] > 0
    assert ["lower", "upper"] in st["welded_seam_parts"]
    res = {r.rule: r for r in rules.check(st, {})}
    assert not res["manifold"].ok
    assert res["manifold"].value == st["welded_nonmanifold_edges"]
    assert "lower" in res["manifold"].fix and "upper" in res["manifold"].fix

    # Varying upper's seam radius by +0.002 m resolves the welded seam
    varied_r = copy.deepcopy(flush)
    varied_r["parts"][1]["profile"][1][0] = 0.062
    st_r = built(varied_r)
    assert st_r["welded_nonmanifold_edges"] == 0
    assert st_r["welded_seam_parts"] == []
    assert {r.rule: r for r in rules.check(st_r, {})}["manifold"].ok

    # Shifting upper down by 0.001 m also resolves the welded seam
    shifted_z = copy.deepcopy(flush)
    shifted_z["parts"][1]["offset"] = [0.0, 0.0, -0.001]
    st_z = built(shifted_z)
    assert st_z["welded_nonmanifold_edges"] == 0
    assert st_z["welded_seam_parts"] == []
    assert {r.rule: r for r in rules.check(st_z, {})}["manifold"].ok


def test_welded_seam_exempts_open_regions():
    # Three separate triangles meeting at coincident welded edge (0,0,0)-(1,0,0) on region "leaf"
    verts = [
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0),
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0),
    ]
    faces = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]
    mesh = geom.Mesh(verts=verts, faces=faces, regions=["leaf", "leaf", "leaf"])
    asm = rec.Assembly(
        "cards",
        "prop",
        mesh,
        [
            rec.PlacedPart("card_a", "block", "leaf", Frame(), range(2), {}, {}, {}),
            rec.PlacedPart("card_b", "block", "leaf", Frame(), range(2, 3), {}, {}, {}),
        ],
    )
    st_solid = stats.mesh_stats(asm)
    assert st_solid["nonmanifold_edges"] == 0
    assert st_solid["welded_nonmanifold_edges"] == 1
    assert st_solid["welded_seam_parts"] == [["card_a", "card_b"]]

    st_open = stats.mesh_stats(asm, open_regions={"leaf"})
    assert st_open["welded_nonmanifold_edges"] == 0
    assert st_open["welded_seam_parts"] == []


def test_weld_verts_matches_bench_measure_weld():
    from foundry.bench import measure

    verts = [
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),          # exact coincident
        (5e-6, 0.0, 0.0),         # within 1e-5
        (1.1e-5, 0.0, 0.0),       # transitive chain via 5e-6 (6e-6 apart)
        (2e-5, 0.0, 0.0),         # 9e-6 from 1.1e-5 (chains)
        (5e-5, 0.0, 0.0),         # separate cluster (> 1e-5 away)
        (5e-5, 2e-5, 0.0),        # outside 1e-5 from (5e-5, 0, 0)
        (5e-5, 2e-5 + 5e-6, 0.0), # within 1e-5 of previous
    ]
    for tol in (1e-5, 0.0):
        assert stats._weld_verts(verts, tol) == measure._weld(verts, tol)
    w = stats._weld_verts(verts, 1e-5)
    assert w[0] == w[1] == w[2]
    assert w[5] != w[6]
    assert w[6] == w[7]


def test_rules_manifold_compat_with_synthetic_stats_and_combined_fix():
    synthetic = {
        "tris": 12,
        "size": [0.2, 0.2, 0.2],
        "open_edges": 0,
        "nonmanifold_edges": 0,
        "loose_verts": 0,
        "degenerate_tris": 0,
        "inside_out_parts": [],
        "sockets": [],
    }
    res = {r.rule: r for r in rules.check(synthetic, {})}
    assert res["manifold"].ok and res["manifold"].value == 0

    both = {
        **synthetic,
        "nonmanifold_edges": 2,
        "welded_nonmanifold_edges": 8,
        "welded_seam_parts": [["cap", "ring"]],
    }
    res_both = {r.rule: r for r in rules.check(both, {})}
    assert not res_both["manifold"].ok
    assert res_both["manifold"].value == 2
    assert "more than two faces" in res_both["manifold"].fix
    assert "cap+ring" in res_both["manifold"].fix


# --- rules: one broken recipe per rule ------------------------------------

def test_a_clean_sword_passes_every_rule():
    assert failing(sword()) == []


def test_tri_budget_fails_with_a_fix():
    r = sword()
    r["parts"][3]["sides"] = 64
    res = {x.rule: x for x in rules.check(built(r), {**WEAPON, "tri_budget": 200})}
    assert not res["tri_budget"].ok and "sides" in res["tri_budget"].fix


def test_missing_socket_fails_naming_it():
    r = sword()
    del r["sockets"]["grip"]
    del r["origin"]
    res = {x.rule: x for x in rules.check(built(r), WEAPON)}
    assert not res["sockets"].ok and "grip" in res["sockets"].fix


def test_degenerate_faces_fail():
    r = sword()
    r["parts"][3]["profile"] = [[0.05, 0], [0.05, 0], [0, 0.1]]
    assert "no_degenerate" in failing(r) or "manifold" in failing(r)


def test_inside_out_fails():
    r = {"family": "x", "name": "neg", "parts": [{"id": "a", "part": "block", "size": [0.2, 0.2, 0.2]}]}
    st = built(r)
    st["inside_out_parts"] = ["a"]  # a builder bug can't be made from valid params; the rule still has to fire
    assert not {x.rule: x for x in rules.check(st, {})}["normals_out"].ok


def test_open_mesh_fails_unless_the_family_allows_it():
    st = built(sword())
    st["open_edges"] = 3
    assert "closed" in [r.rule for r in rules.check(st, WEAPON) if not r.ok]
    assert "closed" not in [r.rule for r in rules.check(st, {**WEAPON, "allow_open": True}) if not r.ok]


def test_size_limits():
    assert "size_max" in failing(sword(), {**WEAPON, "size_max": 2.0})
    assert "size_min" in failing(sword(), {**WEAPON, "size_min": 3.0})


# --- recipe validation & unsorted outlines --------------------------------

def test_bools_and_bad_arities_are_rejected():
    r = {"family": "x", "name": "t", "parts": [{"id": "b", "part": "block", "size": [True, 0.2, 0.2]}]}
    assert any("3 numbers" in e for e in rec.check(r))
    r["parts"][0]["size"] = [0.2, 0.2]
    assert any("3 numbers" in e for e in rec.check(r))
    r2 = sword()
    r2["parts"][0]["outline"] = [[0, 1, 2], [1, 0, 0]]
    assert any("2-number points" in e for e in rec.check(r2))
    r2["parts"][0]["outline"] = [[False, 1], [1, 0]]
    assert any("2-number points" in e for e in rec.check(r2))
    r3 = {"family": "prop", "name": "p", "parts": [{"id": "s", "part": "loft", "sections": [[0, 1], [1, 1]]}]}
    assert any("3-number points" in e for e in rec.check(r3))


def test_placement_keys_are_validated():
    r = {"family": "x", "name": "t", "parts": [
        {"id": "b", "part": "block", "offset": [1, 2], "turn": True, "mirror": "yes", "region": "  "}
    ]}
    errs = rec.check(r)
    assert any("'b'.offset" in e for e in errs)
    assert any("'b'.turn" in e for e in errs)
    assert any("'b'.mirror" in e for e in errs)
    assert any("'b'.region" in e for e in errs)


def test_unsorted_blade_outline_and_curve_at_match_sorted():
    pts = [[0.0, 1.0], [0.8, 0.9], [1.0, 0.0]]
    rev = list(reversed(pts))
    assert geom.curve_at(rev, 0.4) == pytest.approx(geom.curve_at(pts, 0.4))
    a, b = sword(), sword()
    a["parts"][0]["outline"] = pts
    b["parts"][0]["outline"] = rev
    assert built(a)["mesh_hash"] == built(b)["mesh_hash"]


# --- profile loading, validation & [style] --------------------------------

def test_profile_resolves_parts_path_and_style_relative_to_base(tmp_path):
    proj = tmp_path / "proj"
    cfg_dir = proj / "config"
    (proj / "custom_parts").mkdir(parents=True)
    (proj / "docs").mkdir(parents=True)
    bible = proj / "docs" / "bible.md"
    bible.write_text("# Style\nBold silhouettes.\n", encoding="utf-8")
    cfg = cfg_dir / "profile.toml"
    cfg_dir.mkdir(parents=True)
    cfg.write_text(
        '[foundry]\nroot = ".."\nparts_path = "custom_parts"\n'
        '[style]\nbible = ["docs/bible.md"]\nrules = ["Read at 30 m."]\n'
        '[family.weapon]\ntri_budget = 400\nguidance = "Heavy blades."\nexport_dir = "assets/weapons"\n',
        encoding="utf-8",
    )
    import sys
    before = list(sys.path)
    try:
        p = prof.load(cfg)
        assert p.root == proj.resolve()
        assert str((proj / "custom_parts").resolve()) in sys.path
        assert p.style["bible"] == [bible.resolve()]
        assert p.style["rules"] == ["Read at 30 m."]
        fam = p.family("weapon")
        assert fam["guidance"] == "Heavy blades." and fam["export_dir"] == "assets/weapons"
    finally:
        sys.path[:] = before


def test_profile_rejects_unknown_top_and_family_keys(tmp_path):
    bad_top = tmp_path / "top.toml"
    bad_top.write_text("[foundry]\nroot = '.'\n[bogus]\nx = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown key"):
        prof.load(bad_top)

    bad_fam = tmp_path / "fam.toml"
    bad_fam.write_text("[family.weapon]\ntri_budgets = 500\n", encoding="utf-8")
    with pytest.raises(ValueError, match="tri_budgets"):
        prof.load(bad_fam)

    bad_style = tmp_path / "style.toml"
    bad_style.write_text("[style]\nnote = 'x'\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown key"):
        prof.load(bad_style)


def test_example_profile_loads_cleanly():
    p = prof.load(Path(__file__).parent.parent / "examples" / "profile.toml")
    assert "weapon" in p.families and "prop" in p.families


def test_profile_syncs_explicit_material_base_into_region_tints(tmp_path):
    cfg = tmp_path / "profile.toml"
    cfg.write_text(
        '[family.prop]\n'
        'tint_space = "srgb"\n'
        '[family.prop.region_materials.gold]\n'
        'base = [0.91, 0.73, 0.30]\n'
        'metallic = 0.9\n'
        '[family.prop.region_materials.metal]\n'
        'roughness = 0.25\n',
        encoding="utf-8",
    )
    fam = prof.load(cfg).family("prop")
    expected_gold = prof.srgb_to_linear([0.91, 0.73, 0.30])
    assert fam["region_tints"]["gold"] == pytest.approx(expected_gold)
    assert fam["region_tints"]["gold"] == pytest.approx(fam["region_materials"]["gold"]["base"])
    # Non-base override must NOT copy DEFAULT_MATERIALS["metal"]["base"] over DEFAULT_TINTS["metal"]
    assert fam["region_tints"]["metal"] == prof.DEFAULT_TINTS["metal"]

    # Explicit region_tints still takes precedence over region_materials.base
    cfg_override = tmp_path / "override.toml"
    cfg_override.write_text(
        '[family.prop]\n'
        'tint_space = "srgb"\n'
        '[family.prop.region_tints]\n'
        'gold = [0.2, 0.3, 0.4]\n'
        '[family.prop.region_materials.gold]\n'
        'base = [0.91, 0.73, 0.30]\n',
        encoding="utf-8",
    )
    fam_ov = prof.load(cfg_override).family("prop")
    assert fam_ov["region_tints"]["gold"] == pytest.approx(prof.srgb_to_linear([0.2, 0.3, 0.4]))
    assert fam_ov["region_materials"]["gold"]["base"] == pytest.approx(expected_gold)


# --- multi-recipe parallel build & unique_build_dirs ----------------------


def test_unique_build_dirs_collision_case_stem_and_unsafe(tmp_path):
    from foundry import build as builder

    # Collision disambiguation: ["a", "a", "a_2"] -> 3 distinct dirs
    dirs = builder.unique_build_dirs(
        tmp_path,
        [({"name": "a"}, Path("r1.json")), ({"name": "a"}, Path("r2.json")), ({"name": "a_2"}, Path("r3.json"))],
    )
    assert len({d.name.lower() for d in dirs}) == 3
    assert dirs[0].name == "a"
    assert dirs[1].name == "a_2"
    assert dirs[2].name == "a_2_2"

    # Case-only collision: ["Vase", "vase"] -> 2 case-insensitively distinct dirs
    case_dirs = builder.unique_build_dirs(
        tmp_path,
        [({"name": "Vase"}, Path("v1.json")), ({"name": "vase"}, Path("v2.json"))],
    )
    assert len({d.name.lower() for d in case_dirs}) == 2
    assert case_dirs[0].name == "Vase"
    assert case_dirs[1].name == "vase_2"

    # Empty name falls back to filename stem
    stem_dirs = builder.unique_build_dirs(
        tmp_path,
        [({"name": ""}, Path("barrel.json")), ({}, Path("crate.json"))],
    )
    assert [d.name for d in stem_dirs] == ["barrel", "crate"]

    # Unsafe names rejected with actionable ValueError
    for bad in ("../escape", "sub/dir", "sub\\dir", "C:bad", ".", "   "):
        with pytest.raises(ValueError, match="unsafe recipe name"):
            builder.unique_build_dirs(tmp_path, [({"name": bad}, Path("x.json"))])


def test_multi_recipe_build_export_only_and_no_render_without_blender(tmp_path, monkeypatch, capsys):
    from foundry import blender_run

    blender_called = {"find": 0, "run": 0}
    monkeypatch.setattr(
        blender_run,
        "find",
        lambda *a, **kw: blender_called.__setitem__("find", blender_called["find"] + 1) or "fake",
    )
    monkeypatch.setattr(
        blender_run,
        "run",
        lambda *a, **kw: blender_called.__setitem__("run", blender_called["run"] + 1),
    )

    r1_data = {"family": "prop", "name": "crate", "parts": [{"id": "b", "part": "block", "size": [0.5, 0.5, 0.5]}]}
    r2_data = {
        "family": "prop",
        "name": "pillar",
        "parts": [{"id": "c", "part": "lathe", "sides": 16, "profile": [[0.0, 0.0], [0.2, 0.0], [0.2, 1.0], [0.0, 1.0]]}],
    }
    r1 = tmp_path / "r1.json"
    r2 = tmp_path / "r2.json"
    r1.write_text(json.dumps(r1_data), encoding="utf-8")
    r2.write_text(json.dumps(r2_data), encoding="utf-8")

    # (1) --export-only batch: exit 0, distinct subdirs with model.glb + report.json, zero Blender calls, set summary
    out_exp = tmp_path / "out_export"
    rc = cli.main(["build", str(r1), str(r2), "--out", str(out_exp), "--export-only"])
    assert rc == 0
    assert blender_called == {"find": 0, "run": 0}
    out_txt = capsys.readouterr().out
    assert "set summary: 2 assets | mean=" in out_txt
    assert "tri_density_cv=" in out_txt
    assert "passed: 2/2" in out_txt
    for name in ("crate", "pillar"):
        assert (out_exp / name / "model.glb").is_file()
        assert (out_exp / name / "report.json").is_file()

    # (2) One recipe fails a rule (tri_budget) -> exit 1 and passed: 1/2
    prof_tight = tmp_path / "tight.toml"
    prof_tight.write_text("[family.prop]\ntri_budget = 20\n", encoding="utf-8")
    out_fail = tmp_path / "out_fail"
    rc_fail = cli.main(["--profile", str(prof_tight), "build", str(r1), str(r2), "--out", str(out_fail), "--export-only"])
    assert rc_fail == 1
    assert blender_called == {"find": 0, "run": 0}
    fail_txt = capsys.readouterr().out
    assert "set summary: 2 assets | mean=" in fail_txt
    assert "passed: 1/2" in fail_txt

    # (3) --no-render batch: report.json + recipe.json (no model.glb), zero Blender calls, set summary
    out_nr = tmp_path / "out_norender"
    rc_nr = cli.main(["build", str(r1), str(r2), "--out", str(out_nr), "--no-render"])
    assert rc_nr == 0
    assert blender_called == {"find": 0, "run": 0}
    nr_txt = capsys.readouterr().out
    assert "set summary: 2 assets | mean=" in nr_txt
    assert "tri_density_cv=" in nr_txt
    assert "passed: 2/2" in nr_txt
    for name in ("crate", "pillar"):
        assert (out_nr / name / "report.json").is_file()
        assert (out_nr / name / "recipe.json").is_file()
        assert not (out_nr / name / "model.glb").exists()

    # (4) All recipes fail rec.check -> mean=n/a | tri_density_cv=n/a without ZeroDivisionError, exit 1
    bad1 = tmp_path / "bad1.json"
    bad2 = tmp_path / "bad2.json"
    bad1.write_text(json.dumps({"family": "prop", "name": "bad1", "parts": [{"id": "x", "part": "nope"}]}), encoding="utf-8")
    bad2.write_text(json.dumps({"family": "prop", "name": "bad2", "parts": [{"id": "x", "part": "nope"}]}), encoding="utf-8")
    out_all_bad = tmp_path / "out_all_bad"
    rc_bad = cli.main(["build", str(bad1), str(bad2), "--out", str(out_all_bad), "--no-render"])
    assert rc_bad == 1
    assert blender_called == {"find": 0, "run": 0}
    bad_txt = capsys.readouterr().out
    assert "set summary: 2 assets | mean=n/a | tri_density_cv=n/a | passed: 0/2" in bad_txt

    # (5) Unsafe recipe name via CLI -> exit 1 with actionable error
    esc = tmp_path / "esc.json"
    esc.write_text(json.dumps({"family": "prop", "name": "../escape", "parts": [{"id": "b", "part": "block"}]}), encoding="utf-8")
    rc_esc = cli.main(["build", str(r1), str(esc), "--out", str(tmp_path / "out_esc"), "--no-render"])
    assert rc_esc == 1
    esc_txt = capsys.readouterr().out
    assert "error:" in esc_txt and "unsafe recipe name" in esc_txt


# --- post-modifier exported GLB tri_budget verification -------------------


def test_build_rechecks_tri_budget_against_exported_glb(tmp_path, monkeypatch):
    from foundry import build as builder, glb

    block_recipe = {
        "family": "prop",
        "name": "crate",
        "parts": [{"id": "b", "part": "block", "size": [0.5, 0.5, 0.5]}],
    }
    block_asm = rec.assemble(block_recipe)
    pre_tris = stats.mesh_stats(block_asm)["tris"]
    assert pre_tris == 16

    heavy_recipe = {
        "family": "prop",
        "name": "heavy_lathe",
        "parts": [{
            "id": "l",
            "part": "lathe",
            "sides": 24,
            "profile": [[0.0, 0.0], [0.25, 0.0], [0.25, 0.25], [0.20, 0.5], [0.0, 0.5]],
        }],
    }
    heavy_asm = rec.assemble(heavy_recipe)
    heavy_tris = stats.mesh_stats(heavy_asm)["tris"]
    assert heavy_tris > 100

    cfg = tmp_path / "profile.toml"
    cfg.write_text("[family.prop]\ntri_budget = 60\nbevel = 0.005\n", encoding="utf-8")
    profile = prof.load(cfg)

    export_target = {"asm": heavy_asm, "raw": None}

    def fake_run_job(exe, job_path):
        job = json.loads(Path(job_path).read_text(encoding="utf-8"))
        out = Path(job["out_dir"])
        if export_target["raw"] is not None:
            (out / "model.glb").write_bytes(export_target["raw"])
        else:
            glb.export_glb(export_target["asm"], out / "model.glb")
        (out / "result.json").write_text(
            json.dumps({"ok": True, "files": ["model.glb"], "uv_layers": 1}),
            encoding="utf-8",
        )
        return type("P", (), {"stdout": "", "returncode": 0})()

    monkeypatch.setattr(builder.blender_run, "find", lambda _: "blender")
    monkeypatch.setattr(builder.blender_run, "run_job", fake_run_job)

    # (1) Exported GLB inflated past tri_budget -> build must FAIL and report exported tris
    out_inflated = tmp_path / "inflated"
    report = builder.build(block_recipe, out_inflated, profile, render=True, export_only=True)
    assert report["ok"] is False
    assert report["stats"]["pre_modifier_tris"] == pre_tris
    assert report["stats"]["exported_tris"] == heavy_tris
    assert report["stats"]["tris"] == report["stats"]["exported_tris"] > 60
    assert report["stats"]["tris_per_m"] == report["stats"]["exported_tris_per_m"]
    tri_rule = next(r for r in report["rules"] if r["rule"] == "tri_budget")
    assert tri_rule["ok"] is False
    assert tri_rule["value"] == heavy_tris
    assert "pre-modifier" in tri_rule["fix"]
    assert "bevel" in tri_rule["fix"]
    assert "chamfer" in tri_rule["fix"]

    saved = json.loads((out_inflated / "report.json").read_text(encoding="utf-8"))
    assert saved["ok"] is False
    assert saved["stats"]["tris"] == heavy_tris
    summary_text = cli.summary(report, out_inflated)
    assert summary_text.startswith("FAIL crate:")
    assert f"{heavy_tris} tris" in summary_text
    assert "bevel" in summary_text

    # (2) Exported GLB matches pre-modifier tri count -> PASS and no pre_modifier_tris key
    export_target["asm"] = block_asm
    report_same = builder.build(block_recipe, tmp_path / "same", profile, render=True, export_only=True)
    assert report_same["ok"] is True
    assert report_same["stats"]["tris"] == pre_tris
    assert report_same["stats"]["exported_tris"] == pre_tris
    assert "pre_modifier_tris" not in report_same["stats"]

    # (3) Mocked non-GLB stub file is ignored gracefully without crashing
    export_target["raw"] = b"not-a-valid-glb"
    report_stub = builder.build(block_recipe, tmp_path / "stub", profile, render=True, export_only=True)
    assert report_stub["ok"] is True
    assert report_stub["stats"]["tris"] == pre_tris
    assert "exported_tris" not in report_stub["stats"]


def test_rules_tri_budget_fix_with_and_without_pre_modifier_tris():
    base_stats = {
        "tris": 120,
        "size": [0.5, 0.5, 0.5],
        "open_edges": 0,
        "nonmanifold_edges": 0,
        "loose_verts": 0,
        "degenerate_tris": 0,
        "inside_out_parts": [],
        "sockets": [],
        "part_tris": {"body": 16},
    }
    fam = {"tri_budget": 60}

    plain = {r.rule: r for r in rules.check(base_stats, fam)}["tri_budget"]
    assert plain.ok is False
    assert plain.value == 120
    assert "pre-modifier" not in plain.fix
    assert "bevel" not in plain.fix
    assert "body=16" in plain.fix

    inflated = {r.rule: r for r in rules.check({**base_stats, "pre_modifier_tris": 16}, fam)}["tri_budget"]
    assert inflated.ok is False
    assert inflated.value == 120
    assert inflated.fix.startswith(
        "exported GLB has 120 tris (pre-modifier 16): "
        "remove or reduce profile 'bevel' and prefer part 'chamfer'/'chamfer_ends'; or "
    )
    assert "body=16" in inflated.fix

    reduced = {r.rule: r for r in rules.check({**base_stats, "pre_modifier_tris": 140}, fam)}["tri_budget"]
    assert reduced.ok is False
    assert "pre-modifier" not in reduced.fix

    within = {r.rule: r for r in rules.check({**base_stats, "tris": 50, "pre_modifier_tris": 16}, fam)}["tri_budget"]
    assert within.ok is True
    assert "pre-modifier" not in within.fix


# --- placement, repeat & locating errors ----------------------------------


def test_offset_is_applied_in_anchor_frame_before_turn():
    """F-01 regression: offset [0, 0.5, 0] with turn=180 must land at y=+0.5, not y=-0.5."""
    r = {
        "family": "prop",
        "name": "place_test",
        "parts": [
            {"id": "a", "part": "block", "size": [0.1, 0.1, 0.1], "offset": [0.0, 0.5, 0.0], "turn": 180.0},
        ],
    }
    asm = rec.assemble(r)
    assert asm.parts[0].frame.origin == pytest.approx((0.0, 0.5, 0.0))
    # Turned 180 about Z: local +x points -x, local +y points -y
    assert asm.parts[0].frame.x == pytest.approx((-1.0, 0.0, 0.0))
    assert asm.parts[0].frame.y == pytest.approx((0.0, -1.0, 0.0))


def test_3axis_rotate_tilts_part_40_degrees():
    r = {
        "family": "prop",
        "name": "tilt_test",
        "parts": [
            {"id": "a", "part": "block", "size": [0.2, 0.2, 1.0], "rotate": [40.0, 0.0, 0.0]},
        ],
    }
    asm = rec.assemble(r)
    rad = math.radians(40.0)
    # Rotating +Z by +40 deg around +X moves +Z toward -Y: (0, -sin(40), cos(40))
    assert asm.parts[0].frame.z == pytest.approx((0.0, -math.sin(rad), math.cos(rad)), abs=1e-6)


def test_at_world_places_second_part_without_datum_hack():
    r = {
        "family": "prop",
        "name": "world_test",
        "parts": [
            {"id": "a", "part": "block", "at": "world", "size": [0.2, 0.2, 0.2], "offset": [1.0, 0.0, 0.0]},
            {"id": "b", "part": "block", "at": "world", "size": [0.2, 0.2, 0.2], "offset": [-1.0, 2.0, 0.5], "rotate": [0.0, 30.0, 0.0]},
        ],
    }
    assert rec.check(r) == []
    asm = rec.assemble(r)
    assert asm.parts[0].frame.origin == pytest.approx((1.0, 0.0, 0.0))
    assert asm.parts[1].frame.origin == pytest.approx((-1.0, 2.0, 0.5))


def test_recipe_accepts_origin_null():
    r = {
        "family": "prop",
        "name": "null_origin",
        "origin": None,
        "parts": [{"id": "a", "part": "block"}],
    }
    assert rec.check(r) == []
    asm = rec.assemble(r)
    assert len(asm.parts) == 1


def test_repeat_linear_offset_array():
    r = {
        "family": "prop",
        "name": "fence",
        "parts": [
            {"id": "post", "part": "block", "size": [0.1, 0.1, 1.0],
             "repeat": {"count": 5, "offset": [1.0, 0.0, 0.0]}},
        ],
    }
    assert rec.check(r) == []
    st = stats.mesh_stats(rec.assemble(r))
    assert st["tris"] == 16 * 5
    assert st["bounds_min"][0] == pytest.approx(-0.05)
    assert st["bounds_max"][0] == pytest.approx(4.05)


def test_repeat_radial_array_matches_explicit_count():
    r = {
        "family": "prop",
        "name": "spokes",
        "parts": [
            {"id": "spoke", "part": "block", "size": [0.04, 0.4, 0.04],
             "offset": [0.0, 0.2, 0.0],
             "repeat": {"count": 12, "turn": 30.0}},
        ],
    }
    assert rec.check(r) == []
    st = stats.mesh_stats(rec.assemble(r))
    assert st["tris"] == 16 * 12
    assert st["inside_out_parts"] == []


def test_no_degenerate_names_part_and_tri_budget_lists_heaviest_parts():
    r = {
        "family": "weapon",
        "name": "bad_pommel",
        "parts": [
            {"id": "blade", "part": "blade", "length": 1.2},
            {"id": "pommel", "part": "lathe", "at": "blade.base", "sides": 32,
             "profile": [[0.05, 0.0], [0.05, 0.0], [0.0, 0.1]]},
        ],
    }
    st = stats.mesh_stats(rec.assemble(r))
    assert "pommel" in st["degenerate_parts"]
    assert st["part_tris"]["pommel"] > st["part_tris"]["blade"]
    res = {x.rule: x for x in rules.check(st, {"tri_budget": 100})}
    assert not res["no_degenerate"].ok and "pommel" in res["no_degenerate"].fix
    assert not res["tri_budget"].ok and "pommel" in res["tri_budget"].fix


def test_builder_failure_names_part_id(tmp_path):
    specs = dict(parts.load())

    def boom(params, ctx):
        raise ValueError("synthetic geometry error")

    specs["block"] = parts.PartSpec(
        specs["block"].name, specs["block"].family, specs["block"].doc,
        specs["block"].params, specs["block"].anchors, specs["block"].frame,
        specs["block"].region, boom,
    )
    r2 = {"family": "prop", "name": "broken", "parts": [{"id": "my_broken_wall", "part": "block"}]}
    with pytest.raises(rec.RecipeError, match="my_broken_wall"):
        rec.assemble(r2, specs)


# --- profile PBR/bake/skin/view options & build CLI ergonomics ------------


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


def test_build_job_payload_carries_bake_flags_and_cli_override(tmp_path, monkeypatch, mock_blender_job):
    monkeypatch.setattr(builder.sheet, "compose", lambda *a, **kw: None)

    out = tmp_path / "baked"
    rc = cli.main(["build", str(EXAMPLE), "--out", str(out), "--bake", "--bake-size", "512", "--bevel", "0.005"])
    assert rc == 0
    assert len(mock_blender_job) == 1
    captured_job = mock_blender_job[0]
    assert captured_job["bake"] is True
    assert captured_job["smooth"] is True
    assert captured_job["bake_size"] == 512
    assert captured_job["bevel"] == pytest.approx(0.005)
    assert "metal" in captured_job["region_materials"]


def test_profile_validates_skinning_options(tmp_path):
    rig = tmp_path / "rig.glb"
    rig.write_bytes(b"glTF")
    p = tmp_path / "p.toml"
    p.write_text(
        f"""
[family.armor]
rig = "{rig.name}"
skin_mode = "bone"
skin_bone = "DEF-head"
""",
        encoding="utf-8",
    )
    loaded = prof.load(p)
    fam = loaded.family("armor")
    assert fam["skin_mode"] == "bone"
    assert fam["skin_bone"] == "DEF-head"
    assert Path(fam["rig"]) == rig.resolve()

    bad_mode = tmp_path / "bad_mode.toml"
    bad_mode.write_text('[family.armor]\nskin_mode = "magic"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="skin_mode"):
        prof.load(bad_mode)

    missing_bone = tmp_path / "missing_bone.toml"
    missing_bone.write_text('[family.armor]\nskin_mode = "bone"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="skin_bone"):
        prof.load(missing_bone)


def test_cli_forwards_rig_and_skin_flags_into_job(tmp_path, monkeypatch, mock_blender_job):
    monkeypatch.setattr(builder.sheet, "compose", lambda *a, **kw: None)

    rig = tmp_path / "char.glb"
    rig.write_bytes(b"glTF")
    recipe_p = tmp_path / "pauldron.json"
    recipe_p.write_text(
        json.dumps({"family": "armor", "name": "pauldron", "parts": [{"id": "lame", "part": "shell_lame"}]}),
        encoding="utf-8",
    )
    out = tmp_path / "out"
    rc = cli.main(["build", str(recipe_p), "--out", str(out), "--rig", str(rig), "--skin-mode", "transfer"])
    assert rc == 0
    assert len(mock_blender_job) == 1
    captured = mock_blender_job[0]
    assert Path(captured["rig"]) == rig.resolve()
    assert captured["skin_mode"] == "transfer"


def test_views_for_front_supports_minus_y():
    v_pos = builder.views_for_front("+y")
    v_neg = builder.views_for_front("-y")
    f_pos = next(v for v in v_pos if v["name"] == "front")
    f_neg = next(v for v in v_neg if v["name"] == "front")
    b_neg = next(v for v in v_neg if v["name"] == "back")
    assert f_pos["dir"] == [0, -1, 0]
    assert f_neg["dir"] == [0, 1, 0]
    assert b_neg["dir"] == [0, -1, 0]


def test_profile_validates_view_and_render_options(tmp_path):
    p = tmp_path / "profile.toml"
    p.write_text(
        '[family.prop]\n'
        'front = "-y"\n'
        'render_size = 640\n'
        'render_engine = "eevee"\n'
        'sheet_cell = 360\n'
        'show_rig_body = false\n',
        encoding="utf-8",
    )
    loaded = prof.load(p)
    fam = loaded.family("prop")
    assert fam["front"] == "-y"
    assert fam["render_size"] == 640
    assert fam["render_engine"] == "eevee"
    assert fam["sheet_cell"] == 360
    assert fam["show_rig_body"] is False

    bad = tmp_path / "bad.toml"
    bad.write_text('[family.prop]\nfront = "+z"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="front"):
        prof.load(bad)


def test_no_render_with_rig_emits_warning(tmp_path):
    r = {"family": "prop", "name": "box", "parts": [{"id": "b", "part": "block"}]}
    p = prof.Profile(root=tmp_path, catalog=tmp_path / "cat")
    fake_rig = tmp_path / "rig.glb"
    fake_rig.write_bytes(b"glb")
    rep = builder.build(
        r,
        tmp_path / "out",
        p,
        render=False,
        bake_overrides={"rig": str(fake_rig), "skin_mode": "transfer"},
    )
    assert any("export-only" in w.lower() for w in rep.get("warnings", []))


def test_export_only_flag_passes_empty_views_to_blender(tmp_path, mock_blender_job):
    r = {"family": "prop", "name": "box", "parts": [{"id": "b", "part": "block"}]}
    p = prof.Profile(root=tmp_path, catalog=tmp_path / "cat")

    # Bevel requires Blender fallback and passes export_only=True with empty views
    rep = builder.build(r, tmp_path / "out", p, render=True, bake_overrides={"bevel": 0.01}, export_only=True)
    assert rep["ok"]
    assert len(mock_blender_job) == 1
    assert mock_blender_job[0]["export_only"] is True
    assert mock_blender_job[0]["views"] == []
    assert "sheet" not in rep


def test_profile_accepts_plain_pbr_keys_srgb_and_smooth_angle(tmp_path):
    p = tmp_path / "profile.toml"
    p.write_text(
        '[family.weapon]\n'
        'tint_space = "srgb"\n'
        'smooth_angle = 42.0\n'
        '[family.weapon.region_tints]\n'
        'blade = [0.5, 0.5, 0.5]\n'
        '[family.weapon.region_materials.rune]\n'
        'base = [0.0, 0.8, 1.0]\n'
        'tint = [0.5, 0.5, 0.5]\n'
        'metallic = 0.0\n'
        'roughness = 0.25\n'
        'coat_weight = 0.5\n'
        'alpha = 0.9\n'
        'emission = [0.0, 0.8, 1.0]\n'
        'emission_strength = 4.0\n',
        encoding="utf-8",
    )
    loaded = prof.load(p)
    fam = loaded.family("weapon")
    assert fam["smooth_angle"] == pytest.approx(42.0)
    # sRGB 0.5 converts to ~0.214 linear
    assert fam["region_tints"]["blade"][0] == pytest.approx(0.21404, abs=1e-3)
    rune = fam["region_materials"]["rune"]
    assert rune["tint"][0] == pytest.approx(0.21404, abs=1e-3)
    assert rune["emission_strength"] == pytest.approx(4.0)
    assert rune["coat_weight"] == pytest.approx(0.5)
    assert rune["alpha"] == pytest.approx(0.9)
    assert rune["roughness"] == pytest.approx(0.25)
    assert rune["emission"][1] == pytest.approx(prof.srgb_to_linear([0.0, 0.8, 1.0])[1], abs=1e-4)


def test_unlisted_region_emits_warning(tmp_path):
    r = {
        "family": "prop",
        "name": "box",
        "parts": [{"id": "b", "part": "block", "region": "unlisted_purple"}],
    }
    p = prof.Profile(root=tmp_path, catalog=tmp_path / "cat")
    rep = builder.build(r, tmp_path / "out", p, render=False)
    assert any("unlisted_purple" in w for w in rep.get("warnings", []))


def test_profile_accepts_and_resolves_region_material_textures(tmp_path):
    tex = tmp_path / "tex" / "stone.png"
    nrm = tmp_path / "tex" / "stone_nrm.png"
    tex.parent.mkdir()
    tex.write_bytes(b"png")
    nrm.write_bytes(b"png")
    p = tmp_path / "profile.toml"
    p.write_text(
        '[foundry]\nroot = "."\n'
        '[family.building.region_materials.stone]\n'
        'texture = "tex/stone.png"\n'
        'normal_map = "tex/stone_nrm.png"\n'
        'roughness = 0.85\n'
        'uv_scale = [2.0, 2.0]\n',
        encoding="utf-8",
    )
    loaded = prof.load(p)
    stone = loaded.family("building")["region_materials"]["stone"]
    assert Path(stone["texture"]).resolve() == tex.resolve()
    assert Path(stone["normal_map"]).resolve() == nrm.resolve()
    assert stone["uv_scale"] == [2.0, 2.0]
