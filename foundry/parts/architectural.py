"""Composable architectural, masonry, armor-shell, and cloth-drape part builders.

All shapes are built in plain Python as closed, outward-normal, manifold meshes.
"""

from __future__ import annotations

import math

from .. import geom, vec
from ..geom import Mesh, Point2, Station
from ..vec import Frame, Vec, frame_from_z
from . import Axis, Built, Ctx, Param, part

DOWN = (0.0, 0.0, -1.0)


def _add_quad(mesh: Mesh, a: int, b: int, c: int, d: int, region: str) -> None:
    mesh.add_face(a, b, c, region)
    mesh.add_face(a, c, d, region)


def _thick_ribbon_mesh(outer: list[list[Vec]], inner: list[list[Vec]], region: str) -> Mesh:
    """Closed manifold solid between two matching (rows x cols) point grids.

    Orientation convention: grid indices increase along `r` (up/+z) and `c` (across/+x or +angle),
    such that `(d/dr) x (d/dc)` points from `inner` toward `outer`.
    """
    rows = len(outer)
    cols = len(outer[0])
    if rows < 2 or cols < 2:
        raise ValueError("thick ribbon needs at least a 2x2 grid")
    mesh = Mesh()
    o_idx = [[mesh.add_vert(p) for p in row] for row in outer]
    i_idx = [[mesh.add_vert(p) for p in row] for row in inner]

    for r in range(rows - 1):
        for c in range(cols - 1):
            _add_quad(mesh, o_idx[r][c], o_idx[r + 1][c], o_idx[r + 1][c + 1], o_idx[r][c + 1], region)
            _add_quad(mesh, i_idx[r][c], i_idx[r][c + 1], i_idx[r + 1][c + 1], i_idx[r + 1][c], region)

    # Bottom (r = 0) and top (r = rows - 1) rims
    for c in range(cols - 1):
        _add_quad(mesh, i_idx[0][c], o_idx[0][c], o_idx[0][c + 1], i_idx[0][c + 1], region)
        _add_quad(mesh, i_idx[-1][c], i_idx[-1][c + 1], o_idx[-1][c + 1], o_idx[-1][c], region)

    # Left (c = 0) and right (c = cols - 1) rims
    for r in range(rows - 1):
        _add_quad(mesh, i_idx[r][0], i_idx[r + 1][0], o_idx[r + 1][0], o_idx[r][0], region)
        _add_quad(mesh, i_idx[r][-1], o_idx[r][-1], o_idx[r + 1][-1], i_idx[r + 1][-1], region)

    return mesh


def _chamfered_stone(w: float, d: float, h: float, chamfer: float, origin: Vec, region: str) -> Mesh:
    """One closed stone block centred in x/y at `origin`, rising from origin.z to origin.z + h."""
    ch = min(chamfer, w * 0.22, d * 0.22, h * 0.22)
    ox, oy, oz = origin
    if ch <= 1e-5:
        sec = geom.rect(w, d, 0.0)
        stations = [Station(Frame(origin=(ox, oy, oz)), sec), Station(Frame(origin=(ox, oy, oz + h)), sec)]
        return geom.sweep(stations, region)
    full = geom.rect(w, d, ch)
    inset = geom.rect(max(w - 2 * ch, w * 0.4), max(d - 2 * ch, d * 0.4), ch * 0.6)
    stations = [
        Station(Frame(origin=(ox, oy, oz)), inset),
        Station(Frame(origin=(ox, oy, oz + ch)), full),
        Station(Frame(origin=(ox, oy, oz + h - ch)), full),
        Station(Frame(origin=(ox, oy, oz + h)), inset),
    ]
    return geom.sweep(stations, region)


@part(
    "shell_lame",
    "any",
    "Curved thickened plate shell facing +y: pauldrons, cuirass plates, greaves, helm shells, curved trim.",
    [
        Param("radius", 0.16, "outer radius at base (metres)", "float", 0.01),
        Param("arc_deg", 140.0, "angular span round z (degrees)", "float", 15.0, 350.0),
        Param("height", 0.18, "height along z (metres)", "float", 0.01),
        Param("thickness", 0.014, "wall thickness (metres)", "float", 0.002),
        Param("taper", 0.88, "top radius as fraction of base radius", "float", 0.2, 2.0),
        Param("dome", 0.06, "mid-height outward bulge as fraction of radius", "float", -0.4, 0.4),
        Param("ridge", 0.01, "central spine ridge protrusion along midline (metres)", "float", 0.0, 0.08),
        Param("segments", 12, "segments across the arc", "int", 3, 48),
        Param("rows", 4, "vertical subdivisions along height", "int", 2, 24),
    ],
    {
        "base": "bottom centre, facing down",
        "top": "top centre, facing up",
        "mid": "vertical centre",
        "outer": "mid-height front outer face, facing +y",
        "inner": "mid-height inner face, facing -y",
    },
    [Axis("height", "z", "height", "base to top")],
    region="metal",
)
def shell_lame(p: dict, ctx: Ctx) -> Built:
    radius = p["radius"]
    arc_rad = math.radians(p["arc_deg"])
    height = p["height"]
    thick = min(p["thickness"], radius * 0.75)
    taper = p["taper"]
    dome = p["dome"]
    ridge = p["ridge"]
    segs = p["segments"]
    rows = p["rows"]

    outer: list[list[Vec]] = []
    inner: list[list[Vec]] = []
    for r in range(rows + 1):
        v = r / rows
        z = v * height
        rad_v = max(thick + 0.003, radius * (vec.lerp(1.0, taper, v) + dome * math.sin(math.pi * v)))
        o_row: list[Vec] = []
        i_row: list[Vec] = []
        for c in range(segs + 1):
            u = c / segs
            ang = -0.5 * arc_rad + arc_rad * u
            crest = max(0.0, 1.0 - abs(2.0 * u - 1.0) * 3.0)
            r_out = rad_v + ridge * (crest * crest)
            r_in = max(0.002, rad_v - thick)
            sa, ca = math.sin(ang), math.cos(ang)
            o_row.append((r_out * sa, r_out * ca, z))
            i_row.append((r_in * sa, r_in * ca, z))
        outer.append(o_row)
        inner.append(i_row)

    mesh = _thick_ribbon_mesh(outer, inner, ctx.region)
    mid_r = max(thick + 0.003, radius * (0.5 * (1.0 + taper) + dome))
    anchors = {
        "base": frame_from_z((0.0, 0.0, 0.0), DOWN),
        "top": Frame(origin=(0.0, 0.0, height)),
        "mid": Frame(origin=(0.0, 0.0, height * 0.5)),
        "outer": frame_from_z((0.0, mid_r + ridge, height * 0.5), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
        "inner": frame_from_z((0.0, max(0.002, mid_r - thick), height * 0.5), (0.0, -1.0, 0.0), (-1.0, 0.0, 0.0)),
    }
    return Built(mesh, anchors, {"height": (0.0, height)})


@part(
    "masonry_wall",
    "ruin",
    "Staggered course wall of individual chamfered 3D stone blocks with optional crenellations.",
    [
        Param("width", 3.0, "wall width along x (metres)", "float", 0.3),
        Param("height", 2.4, "wall body height along z (metres)", "float", 0.2),
        Param("depth", 0.55, "wall thickness along y (metres)", "float", 0.1),
        Param("rows", 6, "stone courses vertically", "int", 1, 32),
        Param("cols", 5, "nominal stones per course", "int", 1, 32),
        Param("chamfer", 0.024, "3D stone edge bevel (metres)", "float", 0.0, 0.15),
        Param("gap", 0.016, "mortar gap between stones (metres)", "float", 0.0, 0.1),
        Param("jitter", 0.016, "deterministic face depth variation (metres)", "float", 0.0, 0.1),
        Param("crenellations", 0, "number of top battlement merlons (0 = flat top)", "int", 0, 16),
        Param("merlon_height", 0.55, "height of each battlement merlon (metres)", "float", 0.1, 2.0),
    ],
    {
        "base": "bottom centre, facing down",
        "top": "top of wall body (or merlons if crenellated)",
        "mid": "centre of wall body",
        "left": "left end at base",
        "right": "right end at base",
    },
    [
        Axis("width", "x", "width", "left to right"),
        Axis("height", "z", "height", "base to top"),
    ],
    region="stone",
)
def masonry_wall(p: dict, ctx: Ctx) -> Built:
    width, height, depth = p["width"], p["height"], p["depth"]
    rows, cols = p["rows"], p["cols"]
    chamfer, gap, jitter = p["chamfer"], p["gap"], p["jitter"]
    crens, merlon_h = p["crenellations"], p["merlon_height"]

    mesh = Mesh()
    row_h = height / rows
    col_w = width / cols
    x_min, x_max = -width * 0.5, width * 0.5

    for r in range(rows):
        z0 = r * row_h + gap * 0.5
        bh = max(0.02, row_h - gap)
        stagger = (col_w * 0.5) if (r % 2 == 1 and cols > 1) else 0.0
        start_c = -1 if stagger > 0.0 else 0
        for c in range(start_c, cols):
            sx0 = max(x_min, x_min + c * col_w + stagger)
            sx1 = min(x_max, x_min + (c + 1) * col_w + stagger)
            span = sx1 - sx0
            if span <= gap + 0.02:
                continue
            bw = span - gap
            cx = 0.5 * (sx0 + sx1)
            dy = ctx.rng.uniform(-jitter, jitter)
            bd = max(0.05, depth + ctx.rng.uniform(-jitter * 0.5, jitter * 0.5))
            mesh.extend(_chamfered_stone(bw, bd, bh, chamfer, (cx, dy, z0), ctx.region))

    top_z = height
    if crens > 0:
        slot_w = width / crens
        merlon_w = max(0.08, slot_w * 0.56 - gap)
        cap_h = min(0.14, merlon_h * 0.28)
        body_h = max(0.04, merlon_h - cap_h - gap)
        for i in range(crens):
            cx = x_min + (i + 0.5) * slot_w
            dy = ctx.rng.uniform(-jitter * 0.5, jitter * 0.5)
            mesh.extend(_chamfered_stone(merlon_w, depth * 0.96, body_h, chamfer, (cx, dy, height + gap * 0.5), ctx.region))
            mesh.extend(
                _chamfered_stone(
                    merlon_w + chamfer * 1.4,
                    depth + chamfer * 1.4,
                    cap_h,
                    chamfer * 0.8,
                    (cx, dy, height + body_h + gap),
                    ctx.region,
                )
            )
        top_z = height + body_h + cap_h + gap

    anchors = {
        "base": frame_from_z((0.0, 0.0, 0.0), DOWN),
        "top": Frame(origin=(0.0, 0.0, top_z)),
        "mid": Frame(origin=(0.0, 0.0, height * 0.5)),
        "left": Frame(origin=(x_min, 0.0, 0.0)),
        "right": Frame(origin=(x_max, 0.0, 0.0)),
    }
    return Built(mesh, anchors, {"width": (x_min, x_max), "height": (0.0, top_z)})


def _arch_point(t: float, span: float, rise: float, pointed: float) -> tuple[float, float]:
    """Arch intrados curve in XZ from left spring (-span/2, 0) through (0, rise) to (+span/2, 0)."""
    half = span * 0.5
    theta = math.pi * (1.0 - t)
    rx = half * math.cos(theta)
    rz = rise * math.sin(theta)
    if pointed <= 1e-6:
        return (rx, rz)

    # Exact two-center Gothic arc passing through (-half, 0) and (0, rise)
    cx = max(0.0, (rise * rise - half * half) / span)
    rad = cx + half
    a_apex = math.atan2(rise, -cx)
    if t <= 0.5:
        u = t * 2.0
        a = vec.lerp(math.pi, a_apex, u)
        px = cx + rad * math.cos(a)
        pz = rad * math.sin(a)
    else:
        u = (t - 0.5) * 2.0
        a = vec.lerp(math.pi - a_apex, 0.0, u)
        px = -cx + rad * math.cos(a)
        pz = rad * math.sin(a)
    if rise < half:
        # When rise < half-span, scale pointed z to match requested rise cleanly
        scale_z = rise / max(rad, 1e-6)
        pz *= scale_z
    return (vec.lerp(rx, px, pointed), vec.lerp(rz, pz, pointed))


def _arch_outward_normal(t: float, span: float, rise: float, pointed: float) -> tuple[float, float]:
    eps = 1e-4
    t0 = max(0.0, t - eps)
    t1 = min(1.0, t + eps)
    x0, z0 = _arch_point(t0, span, rise, pointed)
    x1, z1 = _arch_point(t1, span, rise, pointed)
    dx, dz = x1 - x0, z1 - z0
    nx, nz = -dz, dx
    n = math.hypot(nx, nz)
    return (nx / n, nz / n) if n > 1e-9 else (0.0, 1.0)


def _inset_poly(poly: list[Point2], amount: float) -> list[Point2]:
    cx = sum(p[0] for p in poly) / len(poly)
    cy = sum(p[1] for p in poly) / len(poly)
    out = []
    for x, y in poly:
        dx, dy = x - cx, y - cy
        dist = math.hypot(dx, dy)
        s = max(0.25, (dist - amount) / dist) if dist > 1e-9 else 1.0
        out.append((cx + dx * s, cy + dy * s))
    return out


@part(
    "arch_voussoirs",
    "ruin",
    "Radial wedge masonry stones forming a pointed or round arch in the XZ plane.",
    [
        Param("span", 2.6, "inner clear opening width along x (metres)", "float", 0.4),
        Param("rise", 1.8, "inner height from springing line to apex (metres)", "float", 0.2),
        Param("depth", 0.6, "arch depth along y (metres)", "float", 0.1),
        Param("thickness", 0.36, "radial stone thickness (metres)", "float", 0.05),
        Param("stones", 11, "number of radial voussoir stones (odd adds keystone)", "int", 3, 31),
        Param("pointed", 0.85, "0.0 = round arch, 1.0 = pointed arch", "float", 0.0, 1.0),
        Param("chamfer", 0.02, "3D stone edge bevel (metres)", "float", 0.0, 0.1),
        Param("gap", 0.015, "mortar joint gap between stones (metres)", "float", 0.0, 0.08),
        Param("keystone_scale", 1.18, "radial thickness multiplier for centre keystone", "float", 1.0, 1.6),
    ],
    {
        "base": "springing line centre, facing down",
        "apex": "outer top of the arch keystone",
        "center": "mid-opening centre",
        "left_spring": "left inner springing point, facing down",
        "right_spring": "right inner springing point, facing down",
    },
    [
        Axis("span", "x", "span", "left spring to right spring"),
        Axis("rise", "z", "rise", "springing line to inner apex"),
    ],
    region="stone",
)
def arch_voussoirs(p: dict, ctx: Ctx) -> Built:
    span, rise, depth = p["span"], p["rise"], p["depth"]
    thick, count, pointed = p["thickness"], p["stones"], p["pointed"]
    chamfer, gap, key_scale = p["chamfer"], p["gap"], p["keystone_scale"]

    mesh = Mesh()
    # Frame with x=+X, y=+Z, z=-Y (right-handed) so sweeping from +depth/2 to -depth/2 moves along +z_local
    def y_frame(y_pos: float) -> Frame:
        return Frame(origin=(0.0, y_pos, 0.0), x=(1.0, 0.0, 0.0), y=(0.0, 0.0, 1.0), z=(0.0, -1.0, 0.0))

    has_keystone = (count % 2 == 1)
    key_idx = count // 2
    arc_len = max(0.5, math.pi * 0.5 * (span * 0.5 + rise))
    dt_gap = min(0.35 / count, (gap / arc_len) * 0.5)

    for i in range(count):
        t0 = i / count + dt_gap
        t1 = (i + 1) / count - dt_gap
        if t1 <= t0 + 1e-4:
            t0, t1 = i / count, (i + 1) / count
        is_key = has_keystone and (i == key_idx)
        st_thick = thick * (key_scale if is_key else 1.0)
        st_depth = depth + (chamfer * 1.5 if is_key else 0.0)

        p0 = _arch_point(t0, span, rise, pointed)
        p1 = _arch_point(t1, span, rise, pointed)
        n0 = _arch_outward_normal(t0, span, rise, pointed)
        n1 = _arch_outward_normal(t1, span, rise, pointed)
        q0 = (p0[0] + n0[0] * st_thick, p0[1] + n0[1] * st_thick)
        q1 = (p1[0] + n1[0] * st_thick, p1[1] + n1[1] * st_thick)

        # CCW quad in (X, Z) plane
        poly: list[Point2] = [p0, p1, q1, q0]
        ch = min(chamfer, st_depth * 0.22, st_thick * 0.2)
        hd = st_depth * 0.5
        if ch <= 1e-5:
            stations = [Station(y_frame(hd), poly), Station(y_frame(-hd), poly)]
        else:
            inset = _inset_poly(poly, ch)
            stations = [
                Station(y_frame(hd), inset),
                Station(y_frame(hd - ch), poly),
                Station(y_frame(-hd + ch), poly),
                Station(y_frame(-hd), inset),
            ]
        mesh.extend(geom.sweep(stations, ctx.region))

    apex_top = rise + thick * (key_scale if has_keystone else 1.0)
    anchors = {
        "base": frame_from_z((0.0, 0.0, 0.0), DOWN),
        "apex": Frame(origin=(0.0, 0.0, apex_top)),
        "center": Frame(origin=(0.0, 0.0, rise * 0.5)),
        "left_spring": frame_from_z((-span * 0.5, 0.0, 0.0), DOWN),
        "right_spring": frame_from_z((span * 0.5, 0.0, 0.0), DOWN),
    }
    return Built(mesh, anchors, {"span": (-span * 0.5, span * 0.5), "rise": (0.0, rise)})


@part(
    "pleated_cloth",
    "any",
    "Thickened hanging cloth panel with pleats and wind bow: banners, tabards, capes, sashes.",
    [
        Param("width", 0.65, "top width along x (metres)", "float", 0.05),
        Param("length", 1.25, "hanging length along z (metres)", "float", 0.1),
        Param("thickness", 0.012, "cloth thickness (metres)", "float", 0.002),
        Param("pleats", 4, "vertical folds across width", "int", 1, 16),
        Param("pleat_depth", 0.032, "fold amplitude along y at the hem (metres)", "float", 0.0, 0.2),
        Param("taper", 1.12, "bottom width as fraction of top width", "float", 0.3, 2.5),
        Param("wave", 0.04, "gentle S-curve wind bow along y (metres)", "float", -0.3, 0.3),
        Param("segments", 20, "subdivisions across width", "int", 6, 64),
        Param("rows", 8, "subdivisions along length", "int", 2, 32),
    ],
    {
        "top": "top hanging edge centre",
        "bottom": "bottom hem centre, facing down",
        "mid": "panel centre",
    },
    [
        Axis("width", "x", "width", "left to right"),
        Axis("length", "z", "length", "bottom to top"),
    ],
    region="cloth",
)
def pleated_cloth(p: dict, ctx: Ctx) -> Built:
    width, length, thick = p["width"], p["length"], p["thickness"]
    pleats, pleat_d = p["pleats"], p["pleat_depth"]
    taper, wave = p["taper"], p["wave"]
    segs, rows = p["segments"], p["rows"]

    outer: list[list[Vec]] = []
    inner: list[list[Vec]] = []
    ht = thick * 0.5
    for r in range(rows + 1):
        v = r / rows  # 0 at bottom hem, 1 at top edge
        z = v * length
        w_v = width * vec.lerp(taper, 1.0, v)
        fold_env = 1.0 - 0.85 * (v * v)  # crisp pleats at hem, gathering smoothly toward top rod
        bow = wave * math.sin(math.pi * v) * (1.0 - 0.35 * v)
        o_row: list[Vec] = []
        i_row: list[Vec] = []
        for c in range(segs + 1):
            u = c / segs
            x = (u - 0.5) * w_v
            y_mid = bow + pleat_d * fold_env * math.cos(2.0 * math.pi * pleats * u)
            o_row.append((x, y_mid + ht, z))
            i_row.append((x, y_mid - ht, z))
        outer.append(o_row)
        inner.append(i_row)

    mesh = _thick_ribbon_mesh(outer, inner, ctx.region)
    anchors = {
        "top": Frame(origin=(0.0, 0.0, length)),
        "bottom": frame_from_z((0.0, 0.0, 0.0), DOWN),
        "mid": Frame(origin=(0.0, 0.0, length * 0.5)),
    }
    return Built(mesh, anchors, {"width": (-width * 0.5, width * 0.5), "length": (0.0, length)})
