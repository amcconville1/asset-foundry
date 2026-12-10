"""Tests for Wave 3 all-purpose 3D capabilities:
- Optional per-vertex `colors` (RGBA) and explicit `uvs` on `foundry.geom.Mesh`
- Built-in general organic primitives: `tube_spline` and `displaced_blob`
- `region_materials` `tint` sRGB conversion & `alpha_mode`/`double_sided` support
- `foundry guide` documents all new capabilities under 150 lines
"""

from __future__ import annotations

import pytest

from foundry import cli, geom, profile as prof, recipe as rec, stats
from foundry.vec import Frame


def test_mesh_colors_and_uvs_extend_transform_mirror():
    m1 = geom.Mesh(
        verts=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
        faces=[(0, 1, 2)],
        regions=["a"],
        colors=[(1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0), (0.0, 0.0, 1.0, 1.0)],
        uvs=[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)],
    )
    m2 = geom.Mesh(
        verts=[(0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (0.0, 1.0, 1.0)],
        faces=[(0, 1, 2)],
        regions=["b"],
    )
    m1.extend(m2)
    assert m1.colors is not None and len(m1.colors) == 6
    assert m1.colors[3] == (1.0, 1.0, 1.0, 1.0)
    assert m1.uvs is not None and len(m1.uvs) == 6
    assert m1.uvs[3] is None  # UV-less parts keep None so build.py falls back to box_uvs per face

    mt = m1.transformed(Frame((1.0, 0.0, 0.0)))
    assert mt.colors == m1.colors and mt.uvs == m1.uvs
    mm = m1.mirrored_x()
    assert mm.colors == m1.colors and mm.uvs == m1.uvs


def test_tube_spline_watertight_uvs_and_anchors():
    r = {
        "family": "prop",
        "name": "curved_branch",
        "parts": [
            {
                "id": "trunk",
                "part": "tube_spline",
                "points": [
                    [0.0, 0.0, 0.0, 0.25],
                    [0.15, 0.0, 1.0, 0.18],
                    [-0.10, 0.1, 2.2, 0.10],
                    [-0.35, 0.2, 3.0, 0.04],
                ],
                "sides": 10,
                "subdivisions": 2,
            }
        ],
    }
    assert rec.check(r) == []
    asm = rec.assemble(r)
    st = stats.mesh_stats(asm)
    assert st["tris"] > 100
    assert st["open_edges"] == 0 and st["nonmanifold_edges"] == 0
    assert st["degenerate_tris"] == 0
    assert st["inside_out_parts"] == []
    assert asm.mesh.uvs is not None and len(asm.mesh.uvs) == len(asm.mesh.verts)


def test_displaced_blob_watertight_and_vertex_colors():
    r = {
        "family": "prop",
        "name": "boulder_or_canopy",
        "parts": [
            {
                "id": "mound",
                "part": "displaced_blob",
                "scale": [1.2, 0.9, 0.6],
                "detail": 2,
                "noise_amp": 0.22,
                "noise_freq": 1.6,
                "flatten_bottom": 0.35,
                "color_top": [0.45, 0.60, 0.25],
                "color_bottom": [0.12, 0.22, 0.10],
            }
        ],
    }
    assert rec.check(r) == []
    asm = rec.assemble(r)
    st = stats.mesh_stats(asm)
    assert st["tris"] == 320  # icosphere detail 2 = 20 * 4^2 = 320 tris
    assert st["open_edges"] == 0 and st["nonmanifold_edges"] == 0
    assert st["degenerate_tris"] == 0
    assert st["inside_out_parts"] == []
    assert asm.mesh.colors is not None and len(asm.mesh.colors) == len(asm.mesh.verts)
    assert st["bounds_min"][2] == pytest.approx(0.0, abs=1e-4)


def test_profile_tint_srgb_conversion(tmp_path):
    p = tmp_path / "profile.toml"
    p.write_text(
        '[family.prop]\n'
        'tint_space = "srgb"\n'
        '[family.prop.region_materials.foliage]\n'
        'tint = [0.5, 0.5, 0.5]\n',
        encoding="utf-8",
    )
    loaded = prof.load(p)
    fam = loaded.family("prop")
    tint = fam["region_materials"]["foliage"]["tint"]
    assert 0.20 < tint[0] < 0.23  # sRGB 0.5 -> linear ~0.214


def test_open_regions_exempt_cards_while_enforcing_closed_solids():
    # A closed block ("wood") plus an open 2-tri card ("leaf_card")
    mesh = geom.Mesh()
    # Closed solid tetrahedron on "wood"
    v0 = mesh.add_vert((0.0, 0.0, 0.0))
    v1 = mesh.add_vert((1.0, 0.0, 0.0))
    v2 = mesh.add_vert((0.0, 1.0, 0.0))
    v3 = mesh.add_vert((0.0, 0.0, 1.0))
    mesh.add_face(v0, v2, v1, "wood")
    mesh.add_face(v0, v1, v3, "wood")
    mesh.add_face(v1, v2, v3, "wood")
    mesh.add_face(v2, v0, v3, "wood")
    # Open single quad (2 tris) on "leaf_card"
    c0 = mesh.add_vert((2.0, 0.0, 0.0))
    c1 = mesh.add_vert((3.0, 0.0, 0.0))
    c2 = mesh.add_vert((3.0, 0.0, 1.0))
    c3 = mesh.add_vert((2.0, 0.0, 1.0))
    mesh.add_face(c0, c1, c2, "leaf_card")
    mesh.add_face(c0, c2, c3, "leaf_card")

    asm = rec.Assembly("mixed", "prop", mesh, [
        rec.PlacedPart("solid", "block", "wood", Frame((0, 0, 0)), range(0, 4), {}, {}, {}),
        rec.PlacedPart("card", "block", "leaf_card", Frame((0, 0, 0)), range(4, 6), {}, {}, {}),
    ])
    # Without open_regions, open_edges == 4 (fails closed)
    assert stats.mesh_stats(asm)["open_edges"] == 4
    # With leaf_card marked open (double_sided / MASK), solid stays closed and open_edges == 0
    st = stats.mesh_stats(asm, open_regions={"leaf_card"})
    assert st["open_edges"] == 0
    assert st["inside_out_parts"] == []


def test_guide_documents_wave3_features(capsys):
    rc = cli.main(["guide"])
    assert rc == 0
    out = capsys.readouterr().out
    assert len(out.strip().splitlines()) <= 150
    for token in ("tube_spline", "displaced_blob", "mesh.colors", "alpha_mode", "double_sided", "tint"):
        assert token in out, f"missing {token!r} in foundry guide"
