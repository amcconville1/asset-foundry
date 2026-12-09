"""Family-free primitives a recipe can use directly as parts."""

from __future__ import annotations

import math

from .. import geom
from ..geom import Station
from ..vec import Frame, frame_from_z
from . import Axis, Built, Ctx, Param, part

UP = (0.0, 0.0, 1.0)
DOWN = (0.0, 0.0, -1.0)


def ends(height: float) -> dict[str, Frame]:
    """`base` hangs a child below the part, `top` stands one on it."""
    return {
        "base": frame_from_z((0.0, 0.0, 0.0), DOWN),
        "top": Frame(origin=(0.0, 0.0, height)),
        "mid": Frame(origin=(0.0, 0.0, height / 2)),
    }


def _interp_radius_at_z(seg_pts: list, target_h: float, default_r: float) -> float:
    for (r_a, h_a), (r_b, h_b) in zip(seg_pts, seg_pts[1:]):
        if h_a <= target_h <= h_b and h_b > h_a:
            u = (target_h - h_a) / (h_b - h_a)
            return r_a + u * (r_b - r_a)
    return default_r


@part("lathe", "any", "A profile turned round the z axis: pommels, bottles, pots, pillars, rings.",
      [Param("profile", [[0.0, 0.0], [0.05, 0.02], [0.05, 0.08], [0.0, 0.1]],
             "[[radius, height], ...] from the base up; a radius of 0 closes the end to a point", "points"),
       Param("sides", 8, "sides round the axis", "int", 3, 64),
       Param("wall", 0.0, "hollow top-open vessel radial wall thickness in metres; 0 = solid", "float", 0.0),
       Param("wall_min_z", 0.0, "minimum z height in metres where hollowing starts (> 0 for stemmed vessels; 0 = auto from base)", "float", 0.0),
       Param("radius_mode", "corner", "'corner' (vertex radius) | 'flat' (flat-to-flat radius)", "str"),
       Param("flat_front", False, "align a flat face toward +y for any side count", "bool")],
      {"base": "below the first profile point, facing down",
       "top": "above the last",
       "mid": "half height",
       "inner_base": "inside floor centre when wall > 0 (base height when solid; use slight embed offset if stacking parts)",
       "inner_rim": "inner rim height when wall > 0 (top height when solid)"},
      [Axis("height", "z", None, "base to top")])
def lathe(p: dict, ctx: Ctx) -> Built:
    profile = p["profile"]
    sides = p["sides"]
    wall = p["wall"]
    radius_mode = p["radius_mode"]
    flat_front = p["flat_front"]
    geom.regular_polygon(1.0, sides, flat_front=flat_front, radius_mode=radius_mode)
    top = profile[-1][1]

    if wall > 0.0:
        if profile[-1][0] <= 0.0:
            if not (len(profile) >= 3 and abs(profile[-1][1] - profile[-2][1]) <= 1e-9):
                raise ValueError("lathe wall requires a flat top rim, not a domed cap")
            outer = list(profile[:-1])
        else:
            outer = list(profile)

        if len(outer) < 2 or outer[-1][0] <= wall:
            raise ValueError("lathe wall must be smaller than the top rim radius")

        wall_min_z = float(p["wall_min_z"])
        if wall_min_z > 0.0 and not (wall_min_z < outer[-1][1] - 1e-6):
            raise ValueError("lathe wall_min_z must be below the top rim height")

        start = len(outer) - 1
        if wall_min_z > 0.0:
            while start > 0 and outer[start - 1][0] > wall and outer[start - 1][1] >= wall_min_z:
                start -= 1
        else:
            while start > 0 and outer[start - 1][0] > wall:
                start -= 1
        cup = outer[start:]

        if not all(cup[k + 1][1] > cup[k][1] + 1e-9 for k in range(len(cup) - 1)):
            raise ValueError(
                "lathe wall requires strictly increasing heights in the hollow cup (no horizontal steps or overhangs)"
            )

        if wall_min_z > 0.0 and start > 0 and outer[start - 1][1] < wall_min_z:
            r0, h0 = outer[start - 1]
            r1, h1 = outer[start]
            if not (h1 > h0 + 1e-9):
                raise ValueError("lathe wall_min_z crosses a horizontal or downward step")
            u = (wall_min_z - h0) / (h1 - h0)
            r_at = r0 + u * (r1 - r0)
            if r_at > wall + 1e-4:
                floor_h = wall_min_z
                r_floor = r_at
            elif r0 <= wall:
                t = (wall - r0) / (r1 - r0)
                h_cross = h0 + t * (h1 - h0)
                floor_h = h_cross + wall * 0.25
                r_floor = _interp_radius_at_z(outer[start - 1:], floor_h, outer[-1][0])
            else:
                raise ValueError(
                    f"lathe profile radius at wall_min_z ({r_at:.4f}m) leaves insufficient clearance "
                    f"for wall={wall}; reduce wall or raise wall_min_z"
                )
        else:
            is_flat_bottom = start == 0 or (
                start == 1 and outer[0][0] <= 0.0 and abs(outer[1][1] - outer[0][1]) <= 1e-9
            )
            if is_flat_bottom:
                auto_floor_h = outer[0][1] + wall
            else:
                r0, h0 = outer[start - 1]
                r1, h1 = outer[start]
                t = (wall - r0) / (r1 - r0)
                h_cross = h0 + t * (h1 - h0)
                auto_floor_h = h_cross + wall * 0.25
            floor_h = max(auto_floor_h, wall_min_z) if wall_min_z > 0.0 else auto_floor_h
            r_floor = _interp_radius_at_z(outer[max(start - 1, 0):], floor_h, outer[-1][0])

        if not (floor_h < outer[-1][1] - 1e-6):
            raise ValueError("lathe wall exceeds hollow cup height")

        inner: list[tuple[float, float]] = [(outer[-1][0] - wall, outer[-1][1])]
        for r, h in reversed(cup[:-1]):
            if h > floor_h + 1e-6:
                inner.append((r - wall, h))
        inner.append((max(r_floor - wall, 1e-4), floor_h))
        inner.append((0.0, floor_h))

        pts = [(float(r), float(h)) for r, h in outer] + inner
        inner_base_z = float(floor_h)
    else:
        pts = profile
        inner_base_z = float(profile[0][1])

    stations = [
        Station(
            Frame(origin=(0.0, 0.0, h)),
            geom.regular_polygon(r, sides, flat_front=flat_front, radius_mode=radius_mode)
            if r > 0
            else [(0.0, 0.0)] * sides,
        )
        for r, h in pts
    ]
    anchors = {
        **ends(top),
        "inner_base": Frame(origin=(0.0, 0.0, inner_base_z)),
        "inner_rim": Frame(origin=(0.0, 0.0, top)),
    }
    return Built(geom.sweep(stations, ctx.region), anchors, {"height": (profile[0][1], top)})


@part("block", "any", "A box from z=0 up, corners optionally chamfered: bricks, slabs, crates, plinths.",
      [Param("size", [0.5, 0.5, 0.5], "[width (x), depth (y), height (z)] metres", "vec", 0.001),
       Param("chamfer", 0.0, "corner cut in metres, round the vertical edges", "float", 0.0),
       Param("chamfer_ends", 0.0, "top and bottom edge bevel in metres", "float", 0.0),
       Param("taper", 1.0, "top size as a fraction of the bottom", "float", 0.0, 4.0)],
      {"base": "bottom face, facing down", "top": "top face", "mid": "half height"},
      [Axis("height", "z", "size.2", "base to top"), Axis("width", "x", "size.0", "left to right")])
def block(p: dict, ctx: Ctx) -> Built:
    w, d, h = p["size"]
    chamfer = p["chamfer"]
    chamfer_ends = p["chamfer_ends"]
    taper = p["taper"]
    if chamfer_ends <= 0.0:
        section = geom.rect(w, d, chamfer)
        top = geom.scaled(section, taper, taper)
        stations = [Station(Frame(origin=(0.0, 0.0, 0.0)), section), Station(Frame(origin=(0.0, 0.0, h)), top)]
        return Built(geom.sweep(stations, ctx.region), ends(h), {"height": (0.0, h), "width": (-w / 2, w / 2)})

    ce = min(chamfer_ends, h * 0.45)

    def scale_at(z: float) -> float:
        return 1.0 + (taper - 1.0) * (z / h)

    def sec(wi: float, di: float) -> list[geom.Point2]:
        return geom.rect(wi, di, min(chamfer, min(wi, di) * 0.45)) if chamfer > 0 else geom.rect(wi, di)

    c_bot = min(ce, w * 0.45, d * 0.45)
    s_bot = sec(w - 2.0 * c_bot, d - 2.0 * c_bot)
    s_low = sec(w * scale_at(ce), d * scale_at(ce))
    s_high = sec(w * scale_at(h - ce), d * scale_at(h - ce))
    if taper < 1e-3:
        s_top = [(0.0, 0.0)] * len(s_bot)
    else:
        w_top, d_top = w * taper, d * taper
        c_top = min(ce, w_top * 0.45, d_top * 0.45)
        s_top = sec(w_top - 2.0 * c_top, d_top - 2.0 * c_top)

    stations = [
        Station(Frame(origin=(0.0, 0.0, 0.0)), s_bot),
        Station(Frame(origin=(0.0, 0.0, ce)), s_low),
        Station(Frame(origin=(0.0, 0.0, h - ce)), s_high),
        Station(Frame(origin=(0.0, 0.0, h)), s_top),
    ]
    return Built(geom.sweep(stations, ctx.region), ends(h), {"height": (0.0, h), "width": (-w / 2, w / 2)})


SHAPES = {
    "rect": lambda w, d, sides: geom.rect(w, d),
    "lens": lambda w, d, sides: geom.lens(w, d),
    "round": lambda w, d, sides: geom.scaled(geom.circle(1.0, sides), w / 2, d / 2),
}


@part("loft", "any", "Sections stacked up z, each [height, width, depth]; a 0 width closes to a point. "
      "Hafts, posts, tapered columns, horns (straight), crystals.",
      [Param("sections", [[0.0, 0.1, 0.1], [1.0, 0.1, 0.1]], "[[height, width, depth], ...] from the base up", "points"),
       Param("shape", "rect", "section shape: rect | lens | round", "str"),
       Param("sides", 8, "sides for a round shape", "int", 3, 64)],
      {"base": "below the first section, facing down", "top": "above the last", "mid": "half height"},
      [Axis("height", "z", None, "base to top")])
def loft(p: dict, ctx: Ctx) -> Built:
    make = SHAPES.get(p["shape"])
    if make is None:
        raise ValueError(f"loft shape {p['shape']!r}: use one of {sorted(SHAPES)}")
    count = len(make(1.0, 1.0, p["sides"]))
    stations = []
    for h, w, d in p["sections"]:
        sec = make(w, d, p["sides"]) if w > 0 and d > 0 else [(0.0, 0.0)] * count
        stations.append(Station(Frame(origin=(0.0, 0.0, h)), sec))
    first, last = p["sections"][0][0], p["sections"][-1][0]
    return Built(geom.sweep(stations, ctx.region), ends(last), {"height": (first, last)})


@part("ring", "any", "A closed torus ring or revolved custom [radius, z] cross-section: collars, hoops, handles.",
      [Param("major_radius", 0.08, "ring centreline radius in metres (torus mode)", "float", 0.005),
       Param("minor_radius", 0.015, "tube cross-section radius in metres (torus mode)", "float", 0.001),
       Param("sides", 16, "segments around the ring", "int", 3, 64),
       Param("tube_sides", 10, "sides around the tube cross-section (torus mode)", "int", 3, 32),
       Param("axis", "z", "ring axis: 'z' (horizontal collar/hoop) | 'y' (upright handle ring)", "str"),
       Param("section", [], "optional closed [[radius, z], ...] profile revolved round axis (any winding, auto-oriented outward; overrides major/minor_radius)", "points"),
       Param("radius_mode", "corner", "'corner' (vertex radius) | 'flat' (flat-to-flat radius, scaled by 1/cos(pi/sides))", "str"),
       Param("flat_front", False, "align a flat face toward +y (for axis='z' polygonal rings)", "bool")],
      {"base": "bottom of the ring, facing down", "top": "top of the ring", "mid": "half height"},
      [Axis("height", "z", None, "base to top"), Axis("radius", "x", "major_radius", "centre to outer edge")])
def ring(p: dict, ctx: Ctx) -> Built:
    axis = p["axis"]
    if axis not in ("z", "y"):
        raise ValueError(f"ring axis {axis!r}: use 'z' or 'y'")
    radius_mode = p["radius_mode"]
    if radius_mode not in ("corner", "flat"):
        raise ValueError(f"ring radius_mode {radius_mode!r}: use 'corner' or 'flat'")

    sides = int(p["sides"])
    if sides < 3:
        raise ValueError(f"ring sides must be at least 3, got {sides}")
    scale_r = (1.0 / math.cos(math.pi / sides)) if radius_mode == "flat" else 1.0
    section = p["section"]
    is_custom = bool(section)

    if is_custom:
        if len(section) < 3:
            raise ValueError(f"ring section needs at least 3 [radius, z] points, got {len(section)}")
        pts: list[tuple[float, float]] = []
        for idx, row in enumerate(section):
            if not (isinstance(row, (list, tuple)) and len(row) == 2):
                raise ValueError(f"ring section[{idx}] must be [radius, z] (2 numbers), got {row!r}")
            r, z = float(row[0]), float(row[1])
            if not (math.isfinite(r) and math.isfinite(z) and r > 0.0):
                raise ValueError(f"ring section[{idx}] must have finite radius > 0 and finite z, got {row!r}")
            pts.append((r, z))
        area = 0.5 * sum(
            pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1]
            for i in range(len(pts))
        )
        if abs(area) < 1e-12:
            raise ValueError("ring section has near-zero area; provide a non-degenerate closed [radius, z] loop")
        if area < 0.0:
            pts.reverse()
        if scale_r != 1.0:
            pts = [(r * scale_r, z) for r, z in pts]
    else:
        major = float(p["major_radius"])
        minor = float(p["minor_radius"])
        if major <= minor:
            raise ValueError(
                f"ring major_radius ({major}) must be strictly greater than minor_radius ({minor})"
            )
        tube_sides = int(p["tube_sides"])
        if tube_sides < 3:
            raise ValueError(f"ring tube_sides must be at least 3, got {tube_sides}")
        major_eff = major * scale_r
        pts = [
            (major_eff + minor * math.cos(2.0 * math.pi * k / tube_sides),
             minor * math.sin(2.0 * math.pi * k / tube_sides))
            for k in range(tube_sides)
        ]

    # Step azimuth in -theta so CCW (r, z) sections skin outward under geom.sweep_closed.
    start_phase = (math.pi / 2.0 + math.pi / sides) if p["flat_front"] else (math.pi / sides)
    stations = []
    for i in range(sides):
        theta = start_phase - 2.0 * math.pi * i / sides
        c, s = math.cos(theta), math.sin(theta)
        frame = Frame(
            origin=(0.0, 0.0, 0.0),
            x=(c, s, 0.0),
            y=(0.0, 0.0, 1.0),
            z=(s, -c, 0.0),
        )
        stations.append(Station(frame, pts))

    mesh = geom.sweep_closed(stations, ctx.region)
    if axis == "y":
        mesh = mesh.transformed(Frame().rotated(rx_deg=90.0))
        lo, _ = mesh.bounds()
        mesh = mesh.transformed(Frame(origin=(0.0, 0.0, -lo[2])))
    elif not is_custom:
        lo, _ = mesh.bounds()
        mesh = mesh.transformed(Frame(origin=(0.0, 0.0, -lo[2])))

    lo, hi = mesh.bounds()
    anchors = {
        "base": frame_from_z((0.0, 0.0, lo[2]), DOWN),
        "top": Frame(origin=(0.0, 0.0, hi[2])),
        "mid": Frame(origin=(0.0, 0.0, (lo[2] + hi[2]) / 2.0)),
    }
    spans = {"height": (lo[2], hi[2]), "radius": (lo[0], hi[0])}
    return Built(mesh, anchors, spans)
