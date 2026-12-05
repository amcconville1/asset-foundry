"""Draws the public bench suite's references and truth views from six made-up solids.

    python bench/public/generate.py            # rewrite cases/ beside this file
    python bench/public/generate.py --out DIR  # write cases/ under DIR instead

Standalone on purpose: plain Python and Pillow, no foundry code, no recipes, no Blender,
nothing downloaded. Each model is a triangle mesh in Blender world terms (metres, x right,
y depth, z up, standing on z = 0) built from boxes and lathed profiles. Views use the
bench's own camera (`foundry/blender_side/bench_job.py`): 800 x 1000 portrait,
orthographic, centred on the model's bounds, `ortho_scale = max(hi - lo) * 1.12 * 1.25`,
turned (azimuth, elevation) front (0, 0), threeq (35, 8), side (90, 0), back (180, 0).
Faces are flat-shaded through a z-buffer sampled at pixel centres, so every run draws the same pixels.

Everything this script writes is dedicated to the public domain (CC0-1.0).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image

WIDTH, HEIGHT = 800, 1000
SPAN_PAD, ORTHO_PAD = 1.12, 1.25
VIEWS = {"front": (0.0, 0.0), "threeq": (35.0, 8.0), "side": (90.0, 0.0), "back": (180.0, 0.0)}
REFERENCE_VIEWS = ("front", "threeq", "side")
TRUTH_CASES = ("chalice", "lantern", "pillar")
LIGHT = (-0.45, -0.75, 0.5)   # towards the key light, in camera terms (right, towards camera, up)

# --- meshes: lists of (triangle, rgb) ------------------------------------------------


def box(lo, hi, rgb):
    """An axis-aligned box, faces wound outward."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    quads = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return [((v[a], v[b], v[c]), rgb) for q in quads for a, b, c in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))]


def lathe(profile, rgb, segments=24, closed=False, phase=0.0):
    """A profile [(radius, z), ...] turned round the z axis, from the bottom up along the outside.
    `closed` joins the last point back to the first (a ring); `phase` turns the first spoke (degrees)."""
    pts = list(profile) + ([profile[0]] if closed else [])
    turn = [math.radians(phase) + 2 * math.pi * j / segments for j in range(segments)]
    ring = [[(r * math.cos(turn[j]), r * math.sin(turn[j]), z)
             for j in range(segments)] for r, z in pts]
    tris = []
    for i in range(len(pts) - 1):
        for j in range(segments):
            k = (j + 1) % segments
            a, b, c, d = ring[i][j], ring[i][k], ring[i + 1][k], ring[i + 1][j]
            for t in ((a, b, c), (a, c, d)):
                if len(set(t)) == 3:
                    tris.append((t, rgb))
    return tris


def cylinder(r, z0, z1, rgb, segments=24):
    return lathe([(0, z0), (r, z0), (r, z1), (0, z1)], rgb, segments)


def move(mesh, dx=0.0, dy=0.0, dz=0.0):
    return [(tuple((x + dx, y + dy, z + dz) for x, y, z in t), rgb) for t, rgb in mesh]


def turn_x(mesh, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return [(tuple((x, y * c - z * s, y * s + z * c) for x, y, z in t), rgb) for t, rgb in mesh]


def turn_y(mesh, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return [(tuple((x * c + z * s, y, -x * s + z * c) for x, y, z in t), rgb) for t, rgb in mesh]


GOLD, BRASS, GLASS, STONE, IRON, STEEL = (205, 165, 70), (176, 132, 64), (214, 236, 240), (190, 186, 176), (88, 90, 96), (150, 156, 166)
WOOD, DARK_WOOD, RED = (176, 124, 74), (120, 82, 50), (150, 46, 40)


def chalice():
    profile = [(0, 0), (0.09, 0), (0.09, 0.015), (0.06, 0.03), (0.022, 0.06), (0.02, 0.12), (0.035, 0.135),
               (0.02, 0.15), (0.022, 0.18), (0.06, 0.2), (0.085, 0.25), (0.095, 0.31), (0.085, 0.315),
               (0, 0.315)]
    return lathe(profile, GOLD, 32)


def lantern():
    m = box((-0.11, -0.11, 0), (0.11, 0.11, 0.04), IRON)
    m += box((-0.08, -0.08, 0.04), (0.08, 0.08, 0.26), GLASS)
    for sx in (-1, 1):
        for sy in (-1, 1):
            m += box((sx * 0.095 - 0.015, sy * 0.095 - 0.015, 0.04), (sx * 0.095 + 0.015, sy * 0.095 + 0.015, 0.26), IRON)
    m += box((-0.11, -0.11, 0.26), (0.11, 0.11, 0.28), IRON)
    m += lathe([(0, 0.28), (0.17, 0.28), (0.03, 0.36), (0, 0.36)], IRON, 4, phase=45)
    ring = [(0.05 + 0.01 * math.cos(2 * math.pi * i / 8), 0.01 * math.sin(2 * math.pi * i / 8)) for i in range(8)]
    return m + move(turn_x(lathe(ring, IRON, 20, closed=True), 90), dz=0.41)


def pillar():
    m = box((-0.3, -0.3, 0), (0.3, 0.3, 0.12), STONE)
    m += box((-0.24, -0.24, 0.12), (0.24, 0.24, 0.2), STONE)
    m += lathe([(0, 0.2), (0.2, 0.2), (0.17, 1.6), (0, 1.6)], STONE, 20)
    m += box((-0.24, -0.24, 1.6), (0.24, 0.24, 1.68), STONE)
    return m + box((-0.32, -0.32, 1.68), (0.32, 0.32, 1.8), STONE)


def anvil():
    m = box((-0.2, -0.13, 0), (0.2, 0.13, 0.08), IRON)
    m += box((-0.12, -0.08, 0.08), (0.12, 0.08, 0.2), IRON)
    m += box((-0.25, -0.1, 0.2), (0.2, 0.1, 0.3), STEEL)
    return m + move(turn_y(lathe([(0, 0), (0.07, 0), (0, 0.22)], STEEL, 16), 90), dx=0.2, dz=0.25)


def shield():
    face = lathe([(0, 0), (0.42, 0), (0.42, 0.03), (0.38, 0.05), (0, 0.06)], RED, 32)
    rim = lathe([(0.37, 0.045), (0.44, 0.0), (0.44, 0.035), (0.37, 0.065)], STEEL, 32, closed=True)
    boss = lathe([(0, 0.05), (0.1, 0.05), (0.09, 0.09), (0.05, 0.12), (0, 0.125)], STEEL, 24)
    return move(turn_x(face + rim + boss, 90), dz=0.44)


def crate():
    w, h = 0.2, 0.66  # half width, height: tall enough that the three-quarter view fits the frame
    m = box((-w, -w, 0), (w, w, h - 0.01), WOOD)  # under the top band, not level with it
    for t in (0.0, h - 0.05):  # bands round the bottom and top
        m += box((-w - 0.01, -w - 0.01, t), (w + 0.01, w + 0.01, t + 0.05), DARK_WOOD)
    for sx in (-1, 1):  # corner posts, standing proud of the body
        for sy in (-1, 1):
            m += box((sx * w - 0.03, sy * w - 0.03, 0.05), (sx * w + 0.03, sy * w + 0.03, h - 0.05), DARK_WOOD)
    m += box((-0.03, -w - 0.012, 0.05), (0.03, -w, h - 0.05), DARK_WOOD)  # a front plank
    return m


MODELS = {"chalice": chalice, "lantern": lantern, "pillar": pillar, "anvil": anvil, "shield": shield, "crate": crate}
BRIEFS = {
    "chalice": "a lathed goblet: wide foot, thin stem with a knot, flared cup",
    "lantern": "a square lantern: base plate, glass box, four corner posts, pyramid roof and a ring handle",
    "pillar": "a stone column: stepped square base, tapered round shaft, stepped square capital",
    "anvil": "a smith's anvil: wide foot, narrow waist, flat face and a cone horn to one side",
    "shield": "a round shield standing on its rim: domed face, metal rim and a central boss",
    "crate": "a tall wooden crate: square body, bands top and bottom, corner posts and a front plank",
}

# --- the bench camera, in plain Python ------------------------------------------------


def bounds(mesh):
    pts = [p for t, _ in mesh for p in t]
    return tuple(min(p[i] for p in pts) for i in range(3)), tuple(max(p[i] for p in pts) for i in range(3))


def camera(az, el):
    """Right, up and forward (into the scene) for the bench's pivot turned (-el, 0, az)."""
    a, e = math.radians(az), math.radians(-el)
    ca, sa, ce, se = math.cos(a), math.sin(a), math.cos(e), math.sin(e)

    def rot(v):  # Rz(a) @ Rx(e) @ v
        x, y, z = v[0], v[1] * ce - v[2] * se, v[1] * se + v[2] * ce
        return (x * ca - y * sa, x * sa + y * ca, z)
    return rot((1, 0, 0)), rot((0, 0, 1)), rot((0, 1, 0))


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def render(mesh, az, el):
    """One shaded view on a transparent background, framed as the bench frames a model.
    A scanline z-buffer, one sample per pixel centre: the same pixels on every run."""
    lo, hi = bounds(mesh)
    centre = tuple((l + h) / 2 for l, h in zip(lo, hi))
    pixel = max(h - l for l, h in zip(lo, hi)) * SPAN_PAD * ORTHO_PAD / HEIGHT
    right, up, fwd = camera(az, el)
    norm = math.sqrt(dot(LIGHT, LIGHT))
    light = tuple(c / norm for c in LIGHT)
    depth = [math.inf] * (WIDTH * HEIGHT)
    owner = [-1] * (WIDTH * HEIGHT)
    colours = []
    for tri, rgb in mesh:
        a, b, c = tri
        u, v = (b[0] - a[0], b[1] - a[1], b[2] - a[2]), (c[0] - a[0], c[1] - a[1], c[2] - a[2])
        n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])  # outward, world
        length = math.sqrt(dot(n, n))
        if length == 0 or dot(n, fwd) >= 0:  # degenerate, or facing away from the camera
            continue
        n_cam = (dot(n, right) / length, dot(n, up) / length, -dot(n, fwd) / length)  # towards the camera is +
        shade = 0.45 + 0.6 * max(0.0, dot(n_cam, light))
        colours.append(tuple(min(255, round(ch * shade)) for ch in rgb))
        face = len(colours) - 1
        pts = []
        for p in tri:
            d = (p[0] - centre[0], p[1] - centre[1], p[2] - centre[2])
            pts.append((WIDTH / 2 + dot(d, right) / pixel, HEIGHT / 2 - dot(d, up) / pixel, dot(d, fwd)))
        (x0, y0, d0), (x1, y1, d1), (x2, y2, d2) = pts
        det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(det) < 1e-12:
            continue  # seen edge-on
        ddx = ((d1 - d0) * (y2 - y0) - (d2 - d0) * (y1 - y0)) / det  # depth = d0 + ddx (x - x0) + ddy (y - y0)
        ddy = ((d2 - d0) * (x1 - x0) - (d1 - d0) * (x2 - x0)) / det
        edges = ((x0, y0, x1, y1), (x1, y1, x2, y2), (x2, y2, x0, y0))
        top, bottom = max(0, math.ceil(min(y0, y1, y2) - 0.5)), min(HEIGHT, math.ceil(max(y0, y1, y2) - 0.5))
        for row in range(top, bottom):
            yc = row + 0.5
            xs = [ax + (yc - ay) * (bx - ax) / (by - ay) for ax, ay, bx, by in edges
                  if (ay <= yc < by) or (by <= yc < ay)]
            if len(xs) < 2:
                continue
            first, last = max(0, math.ceil(min(xs) - 0.5)), min(WIDTH, math.ceil(max(xs) - 0.5))
            base = row * WIDTH
            dd = d0 + ddy * (yc - y0) + ddx * (first + 0.5 - x0)
            for i in range(base + first, base + last):
                if dd < depth[i]:
                    depth[i], owner[i] = dd, face
                dd += ddx
    pixels = bytearray(WIDTH * HEIGHT * 4)
    for i, face in enumerate(owner):
        if face >= 0:
            pixels[4 * i:4 * i + 4] = bytes((*colours[face], 255))
    return Image.frombytes("RGBA", (WIDTH, HEIGHT), bytes(pixels))


def reference(views: list[Image.Image]) -> Image.Image:
    """Front, three-quarter and side side by side on grey panels, as the props references are."""
    pad, w, h = 12, WIDTH // 2, HEIGHT // 2
    sheet = Image.new("RGB", (pad + len(views) * (w + pad), h + 2 * pad), (244, 245, 247))
    for i, view in enumerate(views):
        panel = Image.new("RGBA", (w, h), (216, 218, 222, 255))
        panel.alpha_composite(view.resize((w, h), Image.Resampling.LANCZOS))
        sheet.paste(panel.convert("RGB"), (pad + i * (w + pad), pad))
    return sheet


SOURCE = """# Source: {name}

- Made by: `bench/public/generate.py` in this repository ({brief}).
- How: plain Python and Pillow draw a procedural triangle mesh with the bench's own camera.
  No recipe, no foundry code, no third-party image or model.
- Licence: CC0-1.0 (public domain dedication, https://creativecommons.org/publicdomain/zero/1.0/).
- Rebuild: `python bench/public/generate.py`.
"""


def generate(out: Path) -> list[Path]:
    """Write every case's reference.png, SOURCE.md and (for the truth cases) truth/*.png under out/cases."""
    written = []
    for name, build in MODELS.items():
        mesh = build()
        case = out / "cases" / name
        case.mkdir(parents=True, exist_ok=True)
        views = {v: render(mesh, *angles) for v, angles in VIEWS.items()}
        reference([views[v] for v in REFERENCE_VIEWS]).save(case / "reference.png", optimize=False)
        (case / "SOURCE.md").write_text(SOURCE.format(name=name, brief=BRIEFS[name]), encoding="utf-8", newline="\n")
        written += [case / "reference.png", case / "SOURCE.md"]
        if name in TRUTH_CASES:
            (case / "truth").mkdir(exist_ok=True)
            for v, im in views.items():
                im.save(case / "truth" / f"{v}.png", optimize=False)
                written.append(case / "truth" / f"{v}.png")
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Draw the public bench suite's references (CC0-1.0).")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent, help="folder to write cases/ into")
    args = ap.parse_args(argv)
    for path in generate(args.out):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
