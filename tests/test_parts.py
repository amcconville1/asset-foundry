"""Pure-Python geometry primitives, architectural builders, organic parts, vertex colors/UVs, and open regions."""

from __future__ import annotations

import math

import pytest

from foundry import cli, geom, parts, recipe as rec, rules, stats
from foundry.vec import Frame


def _mesh_stats_only(mesh: geom.Mesh, name: str = "p") -> dict:
    asm = rec.Assembly("t", "any", mesh, [rec.PlacedPart(name, "block", "base", Frame(), range(len(mesh.faces)), {}, {}, {})])
    return stats.mesh_stats(asm)


# ---------------------------------------------------------------------------
# 1. Core geometry & registered builder invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(parts.load()))
def test_every_builder_makes_a_closed_outward_mesh_from_its_defaults(name):
    spec = parts.load()[name]
    out = spec.build(spec.defaults(), parts.Ctx(__import__("random").Random(0), spec.region))
    asm = rec.Assembly("t", "any", out.mesh, [rec.PlacedPart("p", name, spec.region, Frame(), range(len(out.mesh.faces)), {}, {}, {})])
    st = stats.mesh_stats(asm)
    assert st["open_edges"] == 0 and st["nonmanifold_edges"] == 0
    assert st["inside_out_parts"] == [] and st["degenerate_tris"] == 0
    assert st["tris"] > 0


def test_a_section_shrunk_to_a_point_is_a_tip_not_a_cap():
    stations = [geom.Station(Frame(origin=(0, 0, 0)), geom.rect(1, 1)), geom.Station(Frame(origin=(0, 0, 1)), [(0, 0)] * 4)]
    mesh = geom.sweep(stations, "r")
    assert len(mesh.verts) == 4 + 1 + 1  # base ring, apex, base cap centre
    assert len(mesh.faces) == 4 + 4  # sides to the apex, base cap fan


def test_signed_volume_of_a_unit_cube_is_one():
    mesh = geom.sweep([geom.Station(Frame(origin=(0, 0, 0)), geom.rect(1, 1)), geom.Station(Frame(origin=(0, 0, 1)), geom.rect(1, 1))], "r")
    assert stats.signed_volume(mesh, range(len(mesh.faces))) == pytest.approx(1.0)


def test_sweep_closed_makes_watertight_outward_loop_and_validates():
    sec = [(0.1, -0.02), (0.14, -0.02), (0.14, 0.02), (0.1, 0.02)]
    stations = []
    for i in range(4):
        a = -2.0 * math.pi * i / 4
        c, s = math.cos(a), math.sin(a)
        frame = Frame((0.0, 0.0, 0.0), (c, s, 0.0), (0.0, 0.0, 1.0), (s, -c, 0.0))
        stations.append(geom.Station(frame, sec))
    mesh = geom.sweep_closed(stations, "base")
    st = _mesh_stats_only(mesh)
    assert st["open_edges"] == 0 and st["nonmanifold_edges"] == 0
    assert stats.signed_volume(mesh, range(len(mesh.faces))) > 0

    with pytest.raises(ValueError):
        geom.sweep_closed(stations[:2], "base")
    bad = [stations[0], stations[1], geom.Station(stations[2].frame, sec[:3])]
    with pytest.raises(ValueError):
        geom.sweep_closed(bad, "base")
    too_few_pts = [geom.Station(st.frame, sec[:2]) for st in stations]
    with pytest.raises(ValueError):
        geom.sweep_closed(too_few_pts, "base")


def test_regular_polygon_matches_circle_and_supports_flat_front_and_flat_radius():
    for sides in (4, 6, 8, 12):
        assert geom.regular_polygon(0.5, sides) == pytest.approx(geom.circle(0.5, sides))

    for sides in (4, 6, 8):
        r = 0.25
        pts = geom.regular_polygon(r, sides, flat_front=True, radius_mode="corner")
        expected_y = r * math.cos(math.pi / sides)
        max_y = max(y for _, y in pts)
        assert max_y == pytest.approx(expected_y)
        top_verts = [(x, y) for x, y in pts if abs(y - max_y) < 1e-9]
        assert len(top_verts) == 2
        assert top_verts[0][0] == pytest.approx(-top_verts[1][0])

        pts_flat = geom.regular_polygon(r, sides, flat_front=True, radius_mode="flat")
        assert max(y for _, y in pts_flat) == pytest.approx(r)

    with pytest.raises(ValueError, match="corner.*flat|flat.*corner"):
        geom.regular_polygon(0.5, 6, radius_mode="bad")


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
        rec.PlacedPart("solid", "block", "wood", Frame((0, 0, 0)), range(4), {}, {}, {}),
        rec.PlacedPart("card", "block", "leaf_card", Frame((0, 0, 0)), range(4, 6), {}, {}, {}),
    ])
    # Without open_regions, open_edges == 4 (fails closed)
    assert stats.mesh_stats(asm)["open_edges"] == 4
    # With leaf_card marked open (double_sided / MASK), solid stays closed and open_edges == 0
    st = stats.mesh_stats(asm, open_regions={"leaf_card"})
    assert st["open_edges"] == 0
    assert st["inside_out_parts"] == []


# ---------------------------------------------------------------------------
# 2. Primitives: ring, block, lathe
# ---------------------------------------------------------------------------


def test_ring_torus_axes_grounding_and_orientation():
    spec = parts.load()["ring"]
    ctx = parts.Ctx(__import__("random").Random(0), "base")

    # Torus axis='z': grounded at z=0, exact height = 2*minor_radius when tube_sides % 4 == 0
    out_z = spec.build({**spec.defaults(), "major_radius": 0.1, "minor_radius": 0.02, "tube_sides": 8, "axis": "z"}, ctx)
    lo, hi = out_z.mesh.bounds()
    assert lo[2] == pytest.approx(0.0)
    assert hi[2] == pytest.approx(0.04)
    st_z = _mesh_stats_only(out_z.mesh)
    assert st_z["open_edges"] == 0 and st_z["nonmanifold_edges"] == 0
    assert st_z["inside_out_parts"] == [] and st_z["degenerate_tris"] == 0
    assert out_z.anchors["base"].origin == pytest.approx((0.0, 0.0, 0.0))
    assert out_z.anchors["top"].origin == pytest.approx((0.0, 0.0, 0.04))
    assert out_z.anchors["mid"].origin == pytest.approx((0.0, 0.0, 0.02))
    assert out_z.spans["height"] == pytest.approx((0.0, 0.04))
    assert out_z.spans["radius"] == pytest.approx((lo[0], hi[0]))

    # Torus radius_mode='flat' scales major_radius by 1/cos(pi/sides)
    out_zf = spec.build({**spec.defaults(), "major_radius": 0.1, "minor_radius": 0.02, "sides": 6, "tube_sides": 8, "axis": "z", "flat_front": True, "radius_mode": "flat"}, ctx)
    _, hi_zf = out_zf.mesh.bounds()
    assert hi_zf[1] == pytest.approx(0.1 + 0.02 * math.cos(math.pi / 6))

    # Torus axis='y' at default sides=16
    R, r = 0.08, 0.015
    out_y = spec.build({**spec.defaults(), "major_radius": R, "minor_radius": r, "axis": "y"}, ctx)
    lo_y, hi_y = out_y.mesh.bounds()
    assert lo_y[2] == pytest.approx(0.0)
    assert hi_y[2] == pytest.approx(2.0 * (R + r) * math.cos(math.pi / 16))
    st_y = _mesh_stats_only(out_y.mesh)
    assert st_y["open_edges"] == 0 and st_y["nonmanifold_edges"] == 0 and st_y["inside_out_parts"] == []

    # Torus axis='y' on sides=6: flat_front=False hits corners at +-z; flat_front=True gives flat top chord
    out_y6_corner = spec.build({**spec.defaults(), "major_radius": R, "minor_radius": r, "sides": 6, "axis": "y", "flat_front": False}, ctx)
    lo6c, hi6c = out_y6_corner.mesh.bounds()
    assert lo6c[2] == pytest.approx(0.0)
    assert hi6c[2] == pytest.approx(2.0 * (R + r))

    out_y6_flat = spec.build({**spec.defaults(), "major_radius": R, "minor_radius": r, "sides": 6, "axis": "y", "flat_front": True}, ctx)
    lo6f, hi6f = out_y6_flat.mesh.bounds()
    expected_h = 2.0 * (R + r) * math.cos(math.pi / 6)
    assert lo6f[2] == pytest.approx(0.0)
    assert hi6f[2] == pytest.approx(expected_h)
    top_verts = [v for v in out_y6_flat.mesh.verts if abs(v[2] - hi6f[2]) < 1e-9]
    assert len(top_verts) >= 2 and len({round(v[0], 5) for v in top_verts}) == 2


def test_ring_custom_section_winding_modes_and_errors():
    spec = parts.load()["ring"]
    ctx = parts.Ctx(__import__("random").Random(0), "base")

    ccw = [[0.10, 0.0], [0.12, 0.0], [0.12, 0.02], [0.10, 0.02]]
    cw = list(reversed(ccw))

    # CCW and CW both produce outward watertight meshes, preserving Z on axis='z'
    for sec in (ccw, cw):
        out = spec.build({**spec.defaults(), "section": sec, "sides": 6, "axis": "z", "flat_front": True, "radius_mode": "flat"}, ctx)
        lo, hi = out.mesh.bounds()
        assert lo[2] == pytest.approx(0.0)
        assert hi[2] == pytest.approx(0.02)
        assert hi[1] == pytest.approx(0.12)
        assert stats.signed_volume(out.mesh, range(len(out.mesh.faces))) > 0
        st = _mesh_stats_only(out.mesh)
        assert st["open_edges"] == 0 and st["nonmanifold_edges"] == 0 and st["inside_out_parts"] == []

    # axis='z' preserves non-zero Z offset from section
    elevated = [[0.10, 0.05], [0.12, 0.05], [0.12, 0.08], [0.10, 0.08]]
    out_el = spec.build({**spec.defaults(), "section": elevated, "axis": "z"}, ctx)
    lo_el, hi_el = out_el.mesh.bounds()
    assert lo_el[2] == pytest.approx(0.05) and hi_el[2] == pytest.approx(0.08)

    # Custom section with axis='y' stands grounded at z=0
    out_sy = spec.build({**spec.defaults(), "section": ccw, "axis": "y"}, ctx)
    lo_sy, hi_sy = out_sy.mesh.bounds()
    assert lo_sy[2] == pytest.approx(0.0) and hi_sy[2] > 0.2
    assert stats.signed_volume(out_sy.mesh, range(len(out_sy.mesh.faces))) > 0
    st_sy = _mesh_stats_only(out_sy.mesh)
    assert st_sy["open_edges"] == 0 and st_sy["nonmanifold_edges"] == 0

    # Build-time ValueErrors
    bad_cases = [
        {"axis": "x"},
        {"radius_mode": "inscribed"},
        {"major_radius": 0.02, "minor_radius": 0.02},
        {"major_radius": 0.02, "minor_radius": 0.03},
        {"section": [[0.1, 0.0], [0.12, 0.02]]},
        {"section": [[0.1, 0.0, 0.0], [0.12, 0.0, 0.0], [0.12, 0.02, 0.0]]},
        {"section": [[0.0, 0.0], [0.12, 0.0], [0.12, 0.02]]},
        {"section": [[-0.01, 0.0], [0.12, 0.0], [0.12, 0.02]]},
        {"section": [[0.1, 0.0], [0.12, 0.0], [0.14, 0.0]]},
    ]
    for overrides in bad_cases:
        with pytest.raises(ValueError):
            spec.build({**spec.defaults(), **overrides}, ctx)


def test_primitive_backward_compat_mesh_hashes():
    reg = parts.load()
    ctx = parts.Ctx(__import__("random").Random(0), "base")

    lathe_spec = reg["lathe"]
    assert lathe_spec.build(lathe_spec.defaults(), ctx).mesh.hash() == "77b37f998911ac59"
    lathe_16 = lathe_spec.build(
        {**lathe_spec.defaults(), "sides": 16, "profile": [[0.0, 0.0], [0.1, 0.0], [0.08, 0.2], [0.0, 0.2]]},
        ctx,
    )
    assert lathe_16.mesh.hash() == "b9afe9f68c59fdc7"

    block_spec = reg["block"]
    assert block_spec.build(block_spec.defaults(), ctx).mesh.hash() == "658c2445232e3d86"
    block_ct = block_spec.build(
        {**block_spec.defaults(), "size": [0.4, 0.3, 0.2], "chamfer": 0.02, "taper": 0.8},
        ctx,
    )
    assert block_ct.mesh.hash() == "47d9d3a36ce6b704"


@pytest.mark.parametrize(
    "overrides",
    [
        {"size": [0.4, 0.3, 0.2], "chamfer": 0.0, "chamfer_ends": 0.02},
        {"size": [0.4, 0.3, 0.2], "chamfer": 0.02, "chamfer_ends": 0.02},
        {"size": [0.4, 0.3, 0.2], "chamfer": 0.02, "taper": 0.2, "chamfer_ends": 0.08},
        {"size": [0.4, 0.3, 0.2], "chamfer": 0.02, "taper": 0.0, "chamfer_ends": 0.02},
        {"size": [0.4, 0.3, 0.2], "chamfer": 0.0, "taper": 0.0, "chamfer_ends": 0.02},
    ],
)
def test_block_chamfer_ends_watertight_and_anchors(overrides):
    spec = parts.load()["block"]
    ctx = parts.Ctx(__import__("random").Random(0), "base")
    assert rec.check({"family": "prop", "name": "b", "parts": [{"id": "b1", "part": "block", **overrides}]}) == []
    p = {**spec.defaults(), **overrides}
    out = spec.build(p, ctx)
    plain = spec.build({**p, "chamfer_ends": 0.0}, ctx)
    w, _, h = p["size"]

    st = _mesh_stats_only(out.mesh)
    assert st["open_edges"] == 0 and st["nonmanifold_edges"] == 0
    assert st["inside_out_parts"] == [] and st["degenerate_tris"] == 0
    vol = stats.signed_volume(out.mesh, range(len(out.mesh.faces)))
    plain_vol = stats.signed_volume(plain.mesh, range(len(plain.mesh.faces)))
    assert 0 < vol < plain_vol
    assert out.mesh.hash() != plain.mesh.hash()

    lo, hi = out.mesh.bounds()
    assert lo[2] == pytest.approx(0.0)
    assert hi[2] == pytest.approx(h)
    assert out.anchors["base"].origin == pytest.approx((0.0, 0.0, 0.0))
    assert out.anchors["top"].origin == pytest.approx((0.0, 0.0, h))
    assert out.anchors["mid"].origin == pytest.approx((0.0, 0.0, h / 2.0))
    assert out.spans["height"] == pytest.approx((0.0, h))
    assert out.spans["width"] == pytest.approx((-w / 2.0, w / 2.0))


def test_lathe_hollow_mug_and_stemmed_chalice():
    spec = parts.load()["lathe"]
    ctx = parts.Ctx(__import__("random").Random(0), "base")

    # Flat-bottom mug (with leading centre point)
    mug_prof = [[0.0, 0.0], [0.06, 0.0], [0.06, 0.12], [0.0, 0.12]]
    mug_solid = spec.build({**spec.defaults(), "profile": mug_prof, "sides": 16}, ctx)
    mug = spec.build({**spec.defaults(), "profile": mug_prof, "sides": 16, "wall": 0.01}, ctx)

    st_mug = _mesh_stats_only(mug.mesh)
    assert st_mug["open_edges"] == 0 and st_mug["nonmanifold_edges"] == 0
    assert st_mug["inside_out_parts"] == [] and st_mug["degenerate_tris"] == 0
    assert stats.signed_volume(mug.mesh, range(len(mug.mesh.faces))) > 0
    assert stats.signed_volume(mug.mesh, range(len(mug.mesh.faces))) < stats.signed_volume(
        mug_solid.mesh, range(len(mug_solid.mesh.faces))
    )
    assert mug.anchors["top"].origin == pytest.approx(mug_solid.anchors["top"].origin)
    assert mug.spans["height"] == pytest.approx(mug_solid.spans["height"])
    # Inner floor apex at (0, 0, 0.01)
    floor_verts = [v for v in mug.mesh.verts if abs(v[0]) < 1e-9 and abs(v[1]) < 1e-9 and v[2] > 1e-6]
    assert floor_verts and any(abs(v[2] - 0.01) < 1e-9 for v in floor_verts)
    assert all(v[2] < 0.12 - 1e-6 for v in floor_verts)

    # Flat-bottom mug without leading centre point or trailing cap (start == 0)
    mug_open = spec.build({**spec.defaults(), "profile": [[0.06, 0.0], [0.06, 0.12]], "sides": 12, "wall": 0.01}, ctx)
    st_open = _mesh_stats_only(mug_open.mesh)
    assert st_open["open_edges"] == 0 and st_open["nonmanifold_edges"] == 0
    assert st_open["inside_out_parts"] == [] and st_open["degenerate_tris"] == 0
    assert any(abs(v[0]) < 1e-9 and abs(v[1]) < 1e-9 and abs(v[2] - 0.01) < 1e-9 for v in mug_open.mesh.verts)

    # Realistic stemmed chalice
    chalice_prof = [
        [0.0, 0.0],
        [0.08, 0.0],
        [0.07, 0.02],
        [0.02, 0.06],
        [0.02, 0.18],
        [0.06, 0.20],
        [0.10, 0.26],
        [0.11, 0.32],
        [0.0, 0.32],
    ]
    chalice_solid = spec.build({**spec.defaults(), "profile": chalice_prof, "sides": 16}, ctx)
    chalice = spec.build({**spec.defaults(), "profile": chalice_prof, "sides": 16, "wall": 0.025}, ctx)

    st_ch = _mesh_stats_only(chalice.mesh)
    assert st_ch["open_edges"] == 0 and st_ch["nonmanifold_edges"] == 0
    assert st_ch["inside_out_parts"] == [] and st_ch["degenerate_tris"] == 0
    assert stats.signed_volume(chalice.mesh, range(len(chalice.mesh.faces))) > 0
    assert stats.signed_volume(chalice.mesh, range(len(chalice.mesh.faces))) < stats.signed_volume(
        chalice_solid.mesh, range(len(chalice_solid.mesh.faces))
    )
    assert chalice.anchors["top"].origin == pytest.approx(chalice_solid.anchors["top"].origin)
    assert chalice.spans["height"] == pytest.approx(chalice_solid.spans["height"])
    ch_floor_verts = [v for v in chalice.mesh.verts if abs(v[0]) < 1e-9 and abs(v[1]) < 1e-9 and v[2] > 1e-6]
    assert len(ch_floor_verts) == 1
    assert 0.18 < ch_floor_verts[0][2] < 0.32 - 1e-6


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (
            {"profile": [[0.0, 0.0], [0.06, 0.0], [0.06, 0.12], [0.0, 0.12]], "wall": 0.06},
            "smaller than the top rim radius",
        ),
        (
            {"profile": [[0.0, 0.0], [0.20, 0.0], [0.20, 0.05], [0.0, 0.05]], "wall": 0.06},
            "exceeds hollow cup height",
        ),
        (
            {"profile": [[0.0, 0.0], [0.02, 0.0], [0.02, 0.20], [0.08, 0.21], [0.0, 0.21]], "wall": 0.06},
            "exceeds hollow cup height",
        ),
        (
            {"profile": [[0.0, 0.0], [0.06, 0.0], [0.06, 0.10], [0.0, 0.14]], "wall": 0.01},
            "flat top rim",
        ),
        (
            {"profile": [[0.0, 0.0], [0.06, 0.0], [0.06, 0.10], [0.08, 0.10], [0.08, 0.15], [0.0, 0.15]], "wall": 0.01},
            "strictly increasing heights",
        ),
        (
            {"radius_mode": "diagonal"},
            "corner.*flat|flat.*corner",
        ),
    ],
)
def test_lathe_wall_and_radius_mode_errors(overrides, match):
    spec = parts.load()["lathe"]
    ctx = parts.Ctx(__import__("random").Random(0), "base")
    with pytest.raises(ValueError, match=match):
        spec.build({**spec.defaults(), **overrides}, ctx)


def test_lathe_flat_front_and_radius_mode_alignment():
    spec = parts.load()["lathe"]
    ctx = parts.Ctx(__import__("random").Random(0), "base")
    r = 0.2
    prof = [[0.0, 0.0], [r, 0.0], [r, 0.3], [0.0, 0.3]]

    for sides in (4, 6, 8):
        out_flat = spec.build(
            {**spec.defaults(), "profile": prof, "sides": sides, "flat_front": True, "radius_mode": "flat"},
            ctx,
        )
        _, hi = out_flat.mesh.bounds()
        assert hi[1] == pytest.approx(r)
        top_front = [v for v in out_flat.mesh.verts if abs(v[1] - hi[1]) < 1e-9 and abs(v[2] - 0.3) < 1e-9]
        assert len(top_front) == 2 and top_front[0][0] == pytest.approx(-top_front[1][0])

    out_corner6 = spec.build(
        {**spec.defaults(), "profile": prof, "sides": 6, "flat_front": True, "radius_mode": "corner"},
        ctx,
    )
    _, hi6 = out_corner6.mesh.bounds()
    assert hi6[1] == pytest.approx(r * math.cos(math.pi / 6))
    top_front6 = [v for v in out_corner6.mesh.verts if abs(v[1] - hi6[1]) < 1e-9 and abs(v[2] - 0.3) < 1e-9]
    assert len(top_front6) == 2 and top_front6[0][0] == pytest.approx(-top_front6[1][0])


def test_lathe_wall_min_z_stemmed_goblet_and_inner_anchors():
    goblet_profile = [
        [0.0, 0.0],
        [0.08, 0.0],    # stepped foot
        [0.08, 0.02],
        [0.05, 0.02],   # horizontal step in foot
        [0.03, 0.05],
        [0.035, 0.09],  # knop overhang
        [0.02, 0.11],   # r = 0.035 -> 0.02
        [0.02, 0.18],   # narrow stem r = 0.02
        [0.06, 0.20],   # wide bowl z = 0.18..0.32
        [0.10, 0.26],
        [0.11, 0.32],
        [0.0, 0.32],
    ]
    recipe = {
        "family": "prop",
        "name": "stemmed_goblet",
        "parts": [
            {
                "id": "cup",
                "part": "lathe",
                "sides": 16,
                "wall": 0.008,
                "wall_min_z": 0.20,
                "profile": goblet_profile,
            }
        ],
    }
    asm = rec.assemble(recipe)
    st = stats.mesh_stats(asm)
    assert st["open_edges"] == 0
    assert st["nonmanifold_edges"] == 0
    assert st["welded_nonmanifold_edges"] == 0
    assert st["inside_out_parts"] == []
    assert st["loose_verts"] == 0
    assert st["parts"] == 1
    assert {r.rule: r for r in rules.check(st, {})}["normals_out"].ok is True

    placed_cup = asm.parts[0]
    assert placed_cup.anchors["inner_base"].origin[2] == pytest.approx(0.20)
    assert placed_cup.anchors["inner_rim"].origin[2] == pytest.approx(0.32)

    axis_above_base = [
        v for v in asm.mesh.verts if abs(v[0]) < 1e-6 and abs(v[1]) < 1e-6 and v[2] > 1e-6
    ]
    assert len(axis_above_base) == 1
    assert axis_above_base[0][2] == pytest.approx(0.20)
    assert asm.mesh.bounds()[0][2] == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("cup_params", "expected_floor_h"),
    [
        (
            {
                "sides": 16,
                "wall": 0.01,
                "wall_min_z": 0.0,
                "profile": [[0.0, 0.0], [0.06, 0.0], [0.06, 0.12], [0.0, 0.12]],
            },
            0.01,
        ),
        (
            {
                "sides": 16,
                "wall": 0.008,
                "wall_min_z": 0.20,
                "profile": [
                    [0.0, 0.0],
                    [0.08, 0.0],
                    [0.08, 0.02],
                    [0.05, 0.02],
                    [0.035, 0.09],
                    [0.02, 0.11],
                    [0.02, 0.18],
                    [0.06, 0.20],
                    [0.10, 0.26],
                    [0.11, 0.32],
                    [0.0, 0.32],
                ],
            },
            0.20,
        ),
    ],
)
def test_lathe_child_attached_at_inner_base_sits_upright_at_floor(cup_params, expected_floor_h):
    recipe = {
        "family": "prop",
        "name": "vessel_with_insert",
        "parts": [
            {"id": "cup", "part": "lathe", **cup_params},
            {
                "id": "insert",
                "part": "block",
                "at": "cup.inner_base",
                "size": [0.02, 0.02, 0.04],
            },
        ],
    }
    asm = rec.assemble(recipe)
    child = next(p for p in asm.parts if p.id == "insert")
    assert child.frame.z == pytest.approx((0.0, 0.0, 1.0))
    assert child.frame.origin[2] == pytest.approx(expected_floor_h)
    child_vert_ids = {vi for fi in child.faces for vi in asm.mesh.faces[fi]}
    child_min_z = min(asm.mesh.verts[vi][2] for vi in child_vert_ids)
    assert child_min_z == pytest.approx(expected_floor_h)


def test_lathe_solid_inner_anchors_and_negative_z_auto_hollow():
    spec = parts.load()["lathe"]
    ctx = parts.Ctx(__import__("random").Random(0), "base")

    solid_prof = [[0.0, 0.05], [0.06, 0.05], [0.06, 0.25], [0.0, 0.25]]
    solid = spec.build({**spec.defaults(), "profile": solid_prof, "wall": 0.0, "wall_min_z": 0.15}, ctx)
    assert solid.anchors["inner_base"].origin == pytest.approx((0.0, 0.0, 0.05))
    assert solid.anchors["inner_base"].z == pytest.approx((0.0, 0.0, 1.0))
    assert solid.anchors["inner_rim"].origin == pytest.approx((0.0, 0.0, 0.25))
    assert solid.anchors["inner_rim"].z == pytest.approx((0.0, 0.0, 1.0))

    neg_prof = [[0.0, -0.20], [0.06, -0.20], [0.06, -0.05], [0.0, -0.05]]
    neg_hollow = spec.build({**spec.defaults(), "profile": neg_prof, "sides": 16, "wall": 0.01}, ctx)
    st = _mesh_stats_only(neg_hollow.mesh)
    assert st["open_edges"] == 0 and st["nonmanifold_edges"] == 0 and st["inside_out_parts"] == []
    assert neg_hollow.anchors["inner_base"].origin[2] == pytest.approx(-0.19)
    assert neg_hollow.anchors["inner_base"].origin[2] < 0.0
    assert neg_hollow.anchors["inner_rim"].origin[2] == pytest.approx(-0.05)


def test_lathe_wall_min_z_pinch_fallback_and_validation_errors():
    spec = parts.load()["lathe"]
    ctx = parts.Ctx(__import__("random").Random(0), "base")

    # Pinch fallback: r0 <= wall, wall_min_z falls where r_at <= wall on expanding segment
    wall = 0.025
    pinch_prof = [
        [0.0, 0.0],
        [0.02, 0.0],
        [0.02, 0.18],
        [0.10, 0.26],
        [0.11, 0.32],
        [0.0, 0.32],
    ]
    out_pinch = spec.build(
        {**spec.defaults(), "profile": pinch_prof, "sides": 16, "wall": wall, "wall_min_z": 0.182},
        ctx,
    )
    t_cross = (wall - 0.02) / (0.10 - 0.02)
    h_cross = 0.18 + t_cross * (0.26 - 0.18)
    expected_floor = h_cross + wall * 0.25
    assert out_pinch.anchors["inner_base"].origin[2] == pytest.approx(expected_floor)
    st_pinch = _mesh_stats_only(out_pinch.mesh)
    assert st_pinch["open_edges"] == 0 and st_pinch["nonmanifold_edges"] == 0
    assert st_pinch["inside_out_parts"] == []

    # Vertical near-wall stem: r0 == r1 == wall + 5e-5 crossing wall_min_z -> actionable ValueError, no ZeroDivisionError
    near_r = 0.02 + 5e-5
    near_prof = [
        [0.0, 0.0],
        [near_r, 0.0],
        [near_r, 0.25],
        [0.08, 0.32],
        [0.0, 0.32],
    ]
    with pytest.raises(ValueError, match="insufficient clearance"):
        spec.build(
            {**spec.defaults(), "profile": near_prof, "sides": 12, "wall": 0.02, "wall_min_z": 0.15},
            ctx,
        )

    # wall_min_z >= top_z raises ValueError
    for bad_z in (0.32, 0.40):
        with pytest.raises(ValueError, match="lathe wall_min_z must be below the top rim height"):
            spec.build(
                {**spec.defaults(), "profile": pinch_prof, "sides": 12, "wall": 0.01, "wall_min_z": bad_z},
                ctx,
            )

    # Negative wall_min_z rejected by recipe.check
    neg_recipe = {
        "family": "prop",
        "name": "bad_min_z",
        "parts": [
            {"id": "c", "part": "lathe", "wall": 0.01, "wall_min_z": -0.05, "profile": pinch_prof}
        ],
    }
    errs = rec.check(neg_recipe)
    assert any("wall_min_z" in e and "minimum 0.0" in e for e in errs)


def test_ring_parts_doc_mentions_auto_oriented_outward_and_brief_cap(capsys):
    rc_ring = cli.main(["parts", "ring"])
    assert rc_ring == 0
    ring_out = capsys.readouterr().out
    assert "auto-oriented outward" in ring_out

    rc_brief = cli.main(["parts", "--brief"])
    assert rc_brief == 0
    brief_out = capsys.readouterr().out
    assert len(brief_out) < 3_500


# ---------------------------------------------------------------------------
# 3. Architectural & organic builders
# ---------------------------------------------------------------------------


def test_arch_voussoirs_supports_pointed_and_round_arches():
    specs = parts.load()
    r_pointed = {
        "family": "ruin",
        "name": "pointed_arch",
        "parts": [{"id": "arch", "part": "arch_voussoirs", "span": 2.8, "rise": 2.0, "stones": 11, "pointed": 0.9}],
    }
    r_round = {
        "family": "ruin",
        "name": "round_arch",
        "parts": [{"id": "arch", "part": "arch_voussoirs", "span": 2.8, "rise": 1.4, "stones": 9, "pointed": 0.0}],
    }
    for r in (r_pointed, r_round):
        assert rec.check(r, specs) == []
        asm = rec.assemble(r, specs)
        st = stats.mesh_stats(asm)
        assert st["open_edges"] == 0 and st["inside_out_parts"] == []
        assert "arch.apex" in {f"{p.id}.{k}" for p in asm.parts for k in p.anchors}


def test_masonry_wall_crenellations_and_determinism():
    specs = parts.load()
    base = {"family": "ruin", "name": "w", "seed": 42, "parts": [{"id": "w", "part": "masonry_wall", "rows": 4, "cols": 4}]}
    cren = {"family": "ruin", "name": "w", "seed": 42, "parts": [{"id": "w", "part": "masonry_wall", "rows": 4, "cols": 4, "crenellations": 3}]}
    s1 = stats.mesh_stats(rec.assemble(base, specs))
    s2 = stats.mesh_stats(rec.assemble(base, specs))
    s3 = stats.mesh_stats(rec.assemble(cren, specs))
    assert s1["mesh_hash"] == s2["mesh_hash"]
    assert s3["tris"] > s1["tris"]
    assert s3["open_edges"] == 0 and s3["inside_out_parts"] == []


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
