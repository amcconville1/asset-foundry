"""Shapes, recipes, stats and rules: everything that runs without Blender."""

import copy
import json
import math
from pathlib import Path

import pytest

from foundry import cli, geom, parts, profile as prof, recipe as rec, rules, sheet, stats
from foundry.vec import Frame

EXAMPLE = Path(__file__).parent.parent / "examples" / "weapon" / "greatsword.json"
WEAPON = {"tri_budget": 500, "sockets": ["grip"], "size_min": 0.3, "size_max": 3.0}


def sword() -> dict:
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def built(recipe: dict) -> dict:
    return stats.mesh_stats(rec.assemble(recipe))


def failing(recipe: dict, family: dict = WEAPON) -> list[str]:
    return [r.rule for r in rules.check(built(recipe), family) if not r.ok]


# --- shapes ---------------------------------------------------------------

@pytest.mark.parametrize("name", ["lathe", "block", "loft", "ring", "blade", "guard", "grip"])
def test_every_builder_makes_a_closed_outward_mesh_from_its_defaults(name):
    spec = parts.load()[name]
    out = spec.build(spec.defaults(), parts.Ctx(__import__("random").Random(0), spec.region))
    asm = rec.Assembly("t", "any", out.mesh, [rec.PlacedPart("p", name, spec.region, Frame(), range(len(out.mesh.faces)), {}, {}, {})])
    st = stats.mesh_stats(asm)
    assert st["open_edges"] == 0 and st["nonmanifold_edges"] == 0
    assert st["inside_out_parts"] == [] and st["degenerate_tris"] == 0


def test_a_section_shrunk_to_a_point_is_a_tip_not_a_cap():
    stations = [geom.Station(Frame(origin=(0, 0, 0)), geom.rect(1, 1)), geom.Station(Frame(origin=(0, 0, 1)), [(0, 0)] * 4)]
    mesh = geom.sweep(stations, "r")
    assert len(mesh.verts) == 4 + 1 + 1  # base ring, apex, base cap centre
    assert len(mesh.faces) == 4 + 4  # sides to the apex, base cap fan


def test_signed_volume_of_a_unit_cube_is_one():
    mesh = geom.sweep([geom.Station(Frame(origin=(0, 0, 0)), geom.rect(1, 1)), geom.Station(Frame(origin=(0, 0, 1)), geom.rect(1, 1))], "r")
    assert stats.signed_volume(mesh, range(len(mesh.faces))) == pytest.approx(1.0)


def _mesh_stats_only(mesh: geom.Mesh, name: str = "p") -> dict:
    asm = rec.Assembly("t", "any", mesh, [rec.PlacedPart(name, "block", "base", Frame(), range(len(mesh.faces)), {}, {}, {})])
    return stats.mesh_stats(asm)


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


# --- recipes --------------------------------------------------------------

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
            rec.PlacedPart("card_a", "block", "leaf", Frame(), range(0, 2), {}, {}, {}),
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


# --- sheet arithmetic -----------------------------------------------------

def test_screen_pixels_matches_the_pinhole_formula():
    # 2.65 m at 30 m, 70 degree vertical fov, 1080 p
    assert sheet.screen_pixels(2.65, 30, 70, 1080) == pytest.approx(2.65 * 1080 / (60 * math.tan(math.radians(35))))


def test_silhouette_scale_halves_with_twice_the_distance():
    a = sheet.silhouette_scale(3.0, 512, 8, 70, 1080)
    b = sheet.silhouette_scale(3.0, 512, 16, 70, 1080)
    assert a == pytest.approx(2 * b)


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


# --- round contact sheet --------------------------------------------------

def test_compose_round_creates_sheet_and_skips_when_pillow_missing(tmp_path, monkeypatch):
    from PIL import Image

    rdir = tmp_path / "round-1"
    for vid, ok, tris in (("r1-A", True, 120), ("r1-B", False, 650)):
        vdir = rdir / vid
        (vdir / "renders").mkdir(parents=True)
        (vdir / "report.json").write_text(json.dumps({"ok": ok, "stats": {"tris": tris}}), encoding="utf-8")
        Image.new("RGB", (64, 64), (100, 120, 140)).save(vdir / "renders" / "three_quarter.png")
        Image.new("RGB", (64, 64), (255, 255, 255)).save(vdir / "renders" / "silhouette.png")
    out = sheet.compose_round(rdir, ["r1-A", "r1-B"])
    assert out is not None and out.is_file()
    with Image.open(out) as im:
        assert im.width > 0 and im.height > 0

    # No renders -> returns None cleanly
    empty = tmp_path / "round-2"
    (empty / "r2-A").mkdir(parents=True)
    assert sheet.compose_round(empty, ["r2-A"]) is None

    # Pillow unavailable -> returns None gracefully
    import builtins
    real_import = builtins.__import__
    def no_pil(name, *args, **kwargs):
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("no PIL")
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", no_pil)
    assert sheet.compose_round(rdir, ["r1-A"]) is None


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
