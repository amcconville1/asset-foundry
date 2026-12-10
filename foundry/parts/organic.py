"""General-purpose organic and procedural 3D primitives (`tube_spline`, `displaced_blob`).

Useful across natural, architectural, and prop assets: tree trunks/branches, ropes, cables,
pipes, horns, boulders, foliage clusters, clouds, cushions, and terrain mounds.
"""

from __future__ import annotations

import math

from .. import geom, vec
from ..vec import Frame, frame_from_z
from . import Axis, Built, Ctx, Param, part


def _catmull_rom(pts: list[tuple[float, float, float, float]], subdivs: int) -> list[tuple[float, float, float, float]]:
    """Interpolate 4D control points `[x, y, z, r]` with centripetal-like Catmull-Rom splines."""
    if subdivs <= 1 or len(pts) < 3:
        return list(pts)
    ext = [pts[0], *pts, pts[-1]]
    out: list[tuple[float, float, float, float]] = []
    for i in range(len(pts) - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        for s in range(subdivs):
            t = s / subdivs
            t2, t3 = t * t, t * t * t
            vals = []
            for k in range(4):
                v = 0.5 * (
                    (2.0 * p1[k])
                    + (-p0[k] + p2[k]) * t
                    + (2.0 * p0[k] - 5.0 * p1[k] + 4.0 * p2[k] - p3[k]) * t2
                    + (-p0[k] + 3.0 * p1[k] - 3.0 * p2[k] + p3[k]) * t3
                )
                vals.append(v)
            vals[3] = max(0.002, vals[3])
            out.append((vals[0], vals[1], vals[2], vals[3]))
    out.append(pts[-1])
    return out


@part(
    name="tube_spline",
    family="prop",
    doc="tapered organic tube swept along a 3D [x,y,z,r] spline with flow-aligned UVs (branches, ropes, pipes, horns)",
    region="base",
    params=[
        Param("points", [[0.0, 0.0, 0.0, 0.15], [0.0, 0.0, 0.6, 0.10], [0.15, 0.0, 1.2, 0.04]],
              "control points [x, y, z, radius] in metres", kind="points"),
        Param("sides", 10, "cross-section segments", kind="int", min=4, max=32),
        Param("subdivisions", 2, "spline subdivisions per control segment", kind="int", min=1, max=8),
        Param("flutes", 0, "optional longitudinal fluting/bark ribs", kind="int", min=0, max=16),
        Param("flute_amp", 0.08, "relative radius modulation of flutes", min=0.0, max=0.4),
        Param("twist_deg", 0.0, "total twist around axis from base to tip in degrees", min=-720.0, max=720.0),
        Param("uv_v_scale", 1.0, "UV V tiling per metre of arc length", min=0.05, max=20.0),
        Param("color_base", [1.0, 1.0, 1.0], "optional base vertex color [r,g,b] (linear)", kind="vec"),
        Param("color_tip", [1.0, 1.0, 1.0], "optional tip vertex color [r,g,b] (linear)", kind="vec"),
    ],
    anchors={"base": "start of the spline (facing -tangent)", "mid": "midpoint of the spline", "tip": "end of the spline (+tangent)"},
)
def tube_spline(p: dict, ctx: Ctx) -> Built:
    raw = p["points"]
    if len(raw) < 2 or any(len(pt) != 4 for pt in raw):
        raise ValueError("tube_spline: 'points' needs >= 2 entries of [x, y, z, radius]")
    ctrl = [(float(pt[0]), float(pt[1]), float(pt[2]), max(0.002, float(pt[3]))) for pt in raw]
    pts = _catmull_rom(ctrl, int(p["subdivisions"]))
    sides = int(p["sides"])
    flutes = int(p["flutes"])
    flute_amp = float(p["flute_amp"])
    twist_rad = math.radians(float(p["twist_deg"]))
    uv_v_scale = float(p["uv_v_scale"])

    # Compute parallel-transport frames along the curve so the tube never pinches or flips
    frames: list[Frame] = []
    arc_len = [0.0]
    for i in range(len(pts)):
        pos = pts[i][:3]
        if i > 0:
            arc_len.append(arc_len[-1] + vec.length(vec.sub(pos, pts[i - 1][:3])))
        if i == 0:
            tan = vec.sub(pts[1][:3], pos)
        elif i == len(pts) - 1:
            tan = vec.sub(pos, pts[i - 1][:3])
        else:
            tan = vec.sub(pts[i + 1][:3], pts[i - 1][:3])
        if vec.length(tan) < 1e-8:
            tan = frames[-1].z if frames else (0.0, 0.0, 1.0)
        z_ax = vec.norm(tan)
        if not frames:
            frames.append(frame_from_z(pos, z_ax))
        else:
            prev_x = frames[-1].x
            proj = vec.sub(prev_x, vec.scale(z_ax, vec.dot(prev_x, z_ax)))
            if vec.length(proj) < 1e-6:
                frames.append(frame_from_z(pos, z_ax))
            else:
                x_ax = vec.norm(proj)
                y_ax = vec.norm(vec.cross(z_ax, x_ax))
                frames.append(Frame(pos, x_ax, y_ax, z_ax))

    total_len = max(arc_len[-1], 1e-6)
    c_base = [float(c) for c in p["color_base"]]
    c_tip = [float(c) for c in p["color_tip"]]
    use_colors = c_base != [1.0, 1.0, 1.0] or c_tip != [1.0, 1.0, 1.0]
    mesh = geom.Mesh(uvs=[], colors=[] if use_colors else None)
    rings: list[list[int]] = []
    for _idx, (pt, fr, s_len) in enumerate(zip(pts, frames, arc_len)):
        r_base = pt[3]
        t_frac = s_len / total_len
        tw = twist_rad * t_frac
        col = (
            c_base[0] + (c_tip[0] - c_base[0]) * t_frac,
            c_base[1] + (c_tip[1] - c_base[1]) * t_frac,
            c_base[2] + (c_tip[2] - c_base[2]) * t_frac,
            1.0,
        ) if use_colors else None
        ring = []
        for k in range(sides):
            ang = 2.0 * math.pi * k / sides
            r = r_base * (1.0 + flute_amp * math.sin(ang * flutes)) if flutes > 0 else r_base
            x2 = r * math.cos(ang + tw)
            y2 = r * math.sin(ang + tw)
            vi = mesh.add_vert(fr.point((x2, y2, 0.0)))
            mesh.uvs[vi] = (k / sides, s_len * uv_v_scale)
            if col is not None:
                mesh.colors[vi] = col
            ring.append(vi)
        rings.append(ring)

    for a, b in zip(rings, rings[1:]):
        for i in range(sides):
            j = (i + 1) % sides
            mesh.add_face(a[i], a[j], b[j], ctx.region)
            mesh.add_face(a[i], b[j], b[i], ctx.region)

    # Bottom and top caps
    c_bot = mesh.add_vert(frames[0].origin)
    mesh.uvs[c_bot] = (0.5, 0.0)
    if use_colors:
        mesh.colors[c_bot] = (*c_base, 1.0)
    c_top = mesh.add_vert(frames[-1].origin)
    mesh.uvs[c_top] = (0.5, total_len * uv_v_scale)
    if use_colors:
        mesh.colors[c_top] = (*c_tip, 1.0)
    for i in range(sides):
        j = (i + 1) % sides
        mesh.add_face(c_bot, rings[0][j], rings[0][i], ctx.region)
        mesh.add_face(c_top, rings[-1][i], rings[-1][j], ctx.region)

    mid_i = len(frames) // 2
    base_fr = Frame(frames[0].origin, frames[0].x, vec.scale(frames[0].y, -1.0), vec.scale(frames[0].z, -1.0))
    return Built(mesh, {"base": base_fr, "mid": frames[mid_i], "tip": frames[-1]}, {})


def _icosphere(detail: int) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Unit icosphere with outward-wound triangles (detail 0..3 -> 20..1280 tris)."""
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    raw_v = [
        (-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0),
        (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi),
        (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1),
    ]
    verts = [vec.norm((float(x), float(y), float(z))) for x, y, z in raw_v]
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    for _ in range(detail):
        mid_cache: dict[tuple[int, int], int] = {}

        def midpoint(i: int, j: int, mid_cache: dict[tuple[int, int], int] = mid_cache) -> int:
            key = (i, j) if i < j else (j, i)
            if key not in mid_cache:
                m = vec.norm(vec.scale(vec.add(verts[i], verts[j]), 0.5))
                mid_cache[key] = len(verts)
                verts.append(m)
            return mid_cache[key]

        new_faces = []
        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            new_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        faces = new_faces
    return verts, faces


def _fbm3(x: float, y: float, z: float, phase: tuple[float, float, float]) -> float:
    """Fast deterministic trigonometric 3-octave FBM in [-1, 1] (zero external deps)."""
    px, py, pz = phase
    v = 0.0
    amp = 0.55
    freq = 1.0
    for _ in range(3):
        v += amp * (
            math.sin(x * freq + px) * math.cos(y * freq + py)
            + math.sin(y * freq * 1.13 + pz) * math.cos(z * freq * 0.91 + px)
            + math.cos(z * freq * 1.27 + py) * math.sin(x * freq * 0.87 + pz)
        ) / 3.0
        amp *= 0.5
        freq *= 2.05
    return max(-1.0, min(1.0, v))


@part(
    name="displaced_blob",
    family="prop",
    doc="seeded organic displaced hull with optional bottom flattening and vertical vertex-color gradient (rocks, foliage, clouds)",
    region="base",
    params=[
        Param("scale", [0.8, 0.8, 0.6], "half-extents [rx, ry, rz] in metres", kind="vec"),
        Param("detail", 2, "subdivision level (0=20, 1=80, 2=320, 3=1280 tris)", kind="int", min=0, max=3),
        Param("noise_amp", 0.18, "surface displacement amplitude (0 = smooth ellipsoid)", min=0.0, max=0.55),
        Param("noise_freq", 1.8, "displacement spatial frequency", min=0.2, max=8.0),
        Param("flatten_bottom", 0.0, "flatten bottom fraction [0..0.7] for grounded rocks/canopies", min=0.0, max=0.7),
        Param("color_top", [1.0, 1.0, 1.0], "optional top vertex color [r,g,b] (linear)", kind="vec"),
        Param("color_bottom", [1.0, 1.0, 1.0], "optional bottom vertex color [r,g,b] (linear)", kind="vec"),
    ],
    anchors={"base": "bottom centre at z=0", "centre": "bounding box centre", "top": "top centre"},
    frame=[
        Axis("width", "x", "scale", "X radius"),
        Axis("depth", "y", "scale", "Y radius"),
        Axis("height", "z", "scale", "Z radius"),
    ],
)
def displaced_blob(p: dict, ctx: Ctx) -> Built:
    sx, sy, sz = (max(0.01, float(c)) for c in p["scale"])
    detail = int(p["detail"])
    amp = float(p["noise_amp"])
    freq = float(p["noise_freq"])
    flat = float(p["flatten_bottom"])
    c_top = [float(c) for c in p["color_top"]]
    c_bot = [float(c) for c in p["color_bottom"]]
    use_colors = c_top != [1.0, 1.0, 1.0] or c_bot != [1.0, 1.0, 1.0]

    phase = (ctx.rng.uniform(0.0, 6.28), ctx.rng.uniform(0.0, 6.28), ctx.rng.uniform(0.0, 6.28))
    unit_verts, faces = _icosphere(detail)

    raw_verts: list[tuple[float, float, float]] = []
    floor_z = -1.0 + 2.0 * flat
    for ux, uy, uz in unit_verts:
        d = 1.0 + amp * _fbm3(ux * freq, uy * freq, uz * freq, phase) if amp > 1e-6 else 1.0
        z_clamped = max(uz, floor_z) if flat > 1e-6 else uz
        raw_verts.append((ux * sx * d, uy * sy * d, z_clamped * sz * d))

    # Ground bottom cleanly at z = 0
    min_z = min(v[2] for v in raw_verts)
    max_z = max(v[2] for v in raw_verts)
    span_z = max(max_z - min_z, 1e-6)
    verts = [(x, y, z - min_z) for x, y, z in raw_verts]

    colors = None
    if use_colors:
        colors = []
        for _, _, z in verts:
            t = max(0.0, min(1.0, z / span_z))
            colors.append((
                c_bot[0] + (c_top[0] - c_bot[0]) * t,
                c_bot[1] + (c_top[1] - c_bot[1]) * t,
                c_bot[2] + (c_top[2] - c_bot[2]) * t,
                1.0,
            ))

    mesh = geom.Mesh(verts=verts, faces=faces, regions=[ctx.region] * len(faces), colors=colors)
    h = max_z - min_z
    anchors = {
        "base": Frame((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)),
        "centre": Frame((0.0, 0.0, h * 0.5)),
        "top": Frame((0.0, 0.0, h)),
    }
    return Built(mesh, anchors, {"width": (-sx, sx), "depth": (-sy, sy), "height": (0.0, h)})
