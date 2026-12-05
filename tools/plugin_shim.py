"""Stdlib-only subprocess adapter for custom Python `@part` modules.

Injects minimal `foundry`, `foundry.vec`, `foundry.geom`, and `foundry.parts`
compatibility modules into `sys.modules` when the host `foundry` package is not
importable, imports the requested user module(s), and serves `--describe` /
`--build` JSON over stdio.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import importlib
import json
import math
from pathlib import Path
import random
import sys
import types
from typing import Any, Callable


def _build_vec_module() -> types.ModuleType:
    mod = types.ModuleType("foundry.vec")
    Vec = tuple[float, float, float]

    def add(a: Vec, b: Vec) -> Vec:
        return (a[0] + b[0], a[1] + b[1], a[2] + b[2])

    def sub(a: Vec, b: Vec) -> Vec:
        return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

    def scale(a: Vec, s: float) -> Vec:
        return (a[0] * s, a[1] * s, a[2] * s)

    def dot(a: Vec, b: Vec) -> float:
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    def cross(a: Vec, b: Vec) -> Vec:
        return (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )

    def length(a: Vec) -> float:
        return math.sqrt(dot(a, a))

    def norm(a: Vec) -> Vec:
        n = length(a)
        if n < 1e-12:
            raise ValueError("cannot normalise a zero vector")
        return scale(a, 1.0 / n)

    def lerp(a: float, b: float, t: float) -> float:
        return a + (b - a) * t

    @dataclass(frozen=True)
    class Frame:
        origin: Vec = (0.0, 0.0, 0.0)
        x: Vec = (1.0, 0.0, 0.0)
        y: Vec = (0.0, 1.0, 0.0)
        z: Vec = (0.0, 0.0, 1.0)

        def point(self, local: Vec) -> Vec:
            return add(
                self.origin,
                add(scale(self.x, local[0]), add(scale(self.y, local[1]), scale(self.z, local[2]))),
            )

        def direction(self, local: Vec) -> Vec:
            return add(scale(self.x, local[0]), add(scale(self.y, local[1]), scale(self.z, local[2])))

        def compose(self, child: "Frame") -> "Frame":
            return Frame(
                self.point(child.origin),
                self.direction(child.x),
                self.direction(child.y),
                self.direction(child.z),
            )

        def turned(self, degrees: float) -> "Frame":
            a = math.radians(degrees)
            c, s = math.cos(a), math.sin(a)
            return Frame(
                self.origin,
                add(scale(self.x, c), scale(self.y, s)),
                add(scale(self.x, -s), scale(self.y, c)),
                self.z,
            )

        def rotated(self, rx_deg: float = 0.0, ry_deg: float = 0.0, rz_deg: float = 0.0) -> "Frame":
            x, y, z = self.x, self.y, self.z
            if rx_deg:
                a = math.radians(rx_deg)
                c, s = math.cos(a), math.sin(a)
                y, z = add(scale(y, c), scale(z, s)), add(scale(y, -s), scale(z, c))
            if ry_deg:
                a = math.radians(ry_deg)
                c, s = math.cos(a), math.sin(a)
                z, x = add(scale(z, c), scale(x, s)), add(scale(z, -s), scale(x, c))
            if rz_deg:
                a = math.radians(rz_deg)
                c, s = math.cos(a), math.sin(a)
                x, y = add(scale(x, c), scale(y, s)), add(scale(x, -s), scale(y, c))
            return Frame(self.origin, x, y, z)

        def as_lists(self) -> dict:
            return {
                "origin": list(self.origin),
                "x": list(self.x),
                "y": list(self.y),
                "z": list(self.z),
            }

    def frame_from_z(origin: Vec, z: Vec, x_hint: Vec = (1.0, 0.0, 0.0)) -> Frame:
        z = norm(z)
        if abs(dot(z, norm(x_hint))) > 0.999:
            x_hint = (0.0, 1.0, 0.0) if abs(z[1]) < 0.9 else (0.0, 0.0, 1.0)
        x = norm(sub(x_hint, scale(z, dot(x_hint, z))))
        y = cross(z, x)
        return Frame(origin, x, y, z)

    mod.__dict__.update({
        "Vec": Vec,
        "add": add,
        "sub": sub,
        "scale": scale,
        "dot": dot,
        "cross": cross,
        "length": length,
        "norm": norm,
        "lerp": lerp,
        "Frame": Frame,
        "frame_from_z": frame_from_z,
        "IDENTITY": Frame(),
    })
    return mod


def _build_geom_module(vec_mod: types.ModuleType) -> types.ModuleType:
    mod = types.ModuleType("foundry.geom")
    Frame = vec_mod.Frame
    Vec = vec_mod.Vec
    Point2 = tuple[float, float]
    APEX_EPS = 1e-9

    @dataclass
    class Mesh:
        verts: list[Vec] = field(default_factory=list)
        faces: list[tuple[int, int, int]] = field(default_factory=list)
        regions: list[str] = field(default_factory=list)
        colors: list[tuple[float, float, float, float]] | None = None
        uvs: list[tuple[float, float] | None] | None = None

        def add_vert(self, v: Vec) -> int:
            self.verts.append(v)
            if self.colors is not None:
                self.colors.append((1.0, 1.0, 1.0, 1.0))
            if self.uvs is not None:
                self.uvs.append(None)
            return len(self.verts) - 1

        def add_face(self, a: int, b: int, c: int, region: str) -> None:
            self.faces.append((a, b, c))
            self.regions.append(region)

        def extend(self, other: "Mesh") -> range:
            base, first = len(self.verts), len(self.faces)
            if self.colors is not None or other.colors is not None:
                if self.colors is None:
                    self.colors = [(1.0, 1.0, 1.0, 1.0)] * base
                self.colors.extend(
                    other.colors if other.colors is not None else [(1.0, 1.0, 1.0, 1.0)] * len(other.verts)
                )
            if self.uvs is not None or other.uvs is not None:
                if self.uvs is None:
                    self.uvs = [None] * base
                self.uvs.extend(other.uvs if other.uvs is not None else [None] * len(other.verts))
            self.verts.extend(other.verts)
            self.faces.extend((a + base, b + base, c + base) for a, b, c in other.faces)
            self.regions.extend(other.regions)
            return range(first, len(self.faces))

        def transformed(self, frame: Any) -> "Mesh":
            return Mesh(
                [frame.point(v) for v in self.verts],
                list(self.faces),
                list(self.regions),
                list(self.colors) if self.colors is not None else None,
                list(self.uvs) if self.uvs is not None else None,
            )

        def mirrored_x(self) -> "Mesh":
            return Mesh(
                [(-x, y, z) for x, y, z in self.verts],
                [(a, c, b) for a, b, c in self.faces],
                list(self.regions),
                list(self.colors) if self.colors is not None else None,
                list(self.uvs) if self.uvs is not None else None,
            )

        def bounds(self) -> tuple[Vec, Vec]:
            xs, ys, zs = zip(*self.verts)
            return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))

        def hash(self) -> str:
            data = {
                "v": [[round(c, 5) + 0.0 for c in v] for v in self.verts],
                "f": self.faces,
                "r": self.regions,
            }
            return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()[:16]

    @dataclass(frozen=True)
    class Station:
        frame: Any
        section: list[Point2]

    def is_apex(section: list[Point2]) -> bool:
        return all(abs(x) < APEX_EPS and abs(y) < APEX_EPS for x, y in section)

    def _skin(mesh: Mesh, a: list[int], b: list[int], region: str) -> None:
        n = len(a)
        for i in range(n):
            j = (i + 1) % n
            if a[i] != a[j]:
                mesh.add_face(a[i], a[j], b[j], region)
            if b[i] != b[j]:
                mesh.add_face(a[i], b[j], b[i], region)

    def _cap(mesh: Mesh, station: Station, ring: list[int], region: str, bottom: bool) -> None:
        if is_apex(station.section):
            return
        cx = sum(p[0] for p in station.section) / len(station.section)
        cy = sum(p[1] for p in station.section) / len(station.section)
        c = mesh.add_vert(station.frame.point((cx, cy, 0.0)))
        n = len(ring)
        for i in range(n):
            j = (i + 1) % n
            if bottom:
                mesh.add_face(c, ring[j], ring[i], region)
            else:
                mesh.add_face(c, ring[i], ring[j], region)

    def sweep(stations: list[Station], region: str) -> Mesh:
        if len(stations) < 2:
            raise ValueError("a sweep needs at least two stations")
        count = len(stations[0].section)
        if count < 3 or any(len(s.section) != count for s in stations):
            raise ValueError("every section needs the same number of points, at least 3")
        mesh = Mesh()
        rings: list[list[int]] = []
        for st in stations:
            if is_apex(st.section):
                rings.append([mesh.add_vert(st.frame.origin)] * count)
            else:
                rings.append([mesh.add_vert(st.frame.point((x, y, 0.0))) for x, y in st.section])
        for lower, upper in zip(rings, rings[1:]):
            _skin(mesh, lower, upper, region)
        _cap(mesh, stations[0], rings[0], region, bottom=True)
        _cap(mesh, stations[-1], rings[-1], region, bottom=False)
        return mesh

    def straight(heights: list[float]) -> list[Any]:
        return [Frame(origin=(0.0, 0.0, h)) for h in heights]

    def circle(radius: float, sides: int) -> list[Point2]:
        off = math.pi / sides
        return [
            (radius * math.cos(off + 2 * math.pi * i / sides), radius * math.sin(off + 2 * math.pi * i / sides))
            for i in range(sides)
        ]

    def rect(w: float, d: float, chamfer: float = 0.0) -> list[Point2]:
        hw, hd = w / 2, d / 2
        if chamfer <= 0:
            return [(hw, -hd), (hw, hd), (-hw, hd), (-hw, -hd)]
        c = min(chamfer, hw * 0.99, hd * 0.99)
        return [
            (hw, -hd + c), (hw, hd - c), (hw - c, hd), (-hw + c, hd),
            (-hw, hd - c), (-hw, -hd + c), (-hw + c, -hd), (hw - c, -hd),
        ]

    def lens(w: float, d: float) -> list[Point2]:
        return [(w / 2, 0.0), (0.0, d / 2), (-w / 2, 0.0), (0.0, -d / 2)]

    def scaled(section: list[Point2], sx: float, sy: float) -> list[Point2]:
        return [(x * sx, y * sy) for x, y in section]

    def curve_at(points: list[list[float]], t: float) -> float:
        if not points:
            raise ValueError("curve_at needs at least one point")
        pts = sorted(points, key=lambda p: p[0])
        if t <= pts[0][0]:
            return pts[0][1]
        for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
            if t <= t1:
                return vec_mod.lerp(v0, v1, 0.0 if t1 == t0 else (t - t0) / (t1 - t0))
        return pts[-1][1]

    def box_uvs(mesh: Mesh) -> list[list[Point2]]:
        out = []
        for a, b, c in mesh.faces:
            pa, pb, pc = mesh.verts[a], mesh.verts[b], mesh.verts[c]
            n = vec_mod.cross(vec_mod.sub(pb, pa), vec_mod.sub(pc, pa))
            axis = max(range(3), key=lambda k: abs(n[k]))
            keep = [k for k in range(3) if k != axis]
            out.append([(p[keep[0]], p[keep[1]]) for p in (pa, pb, pc)])
        return out

    mod.__dict__.update({
        "Point2": Point2,
        "APEX_EPS": APEX_EPS,
        "Mesh": Mesh,
        "Station": Station,
        "is_apex": is_apex,
        "sweep": sweep,
        "straight": straight,
        "circle": circle,
        "rect": rect,
        "lens": lens,
        "scaled": scaled,
        "curve_at": curve_at,
        "box_uvs": box_uvs,
    })
    return mod


def _build_parts_module() -> types.ModuleType:
    mod = types.ModuleType("foundry.parts")

    @dataclass(frozen=True)
    class Param:
        name: str
        default: Any
        doc: str
        kind: str = "float"
        min: float | None = None
        max: float | None = None

    @dataclass(frozen=True)
    class Axis:
        name: str
        along: str
        param: str | None
        doc: str

    @dataclass
    class Built:
        mesh: Any
        anchors: dict[str, Any] = field(default_factory=dict)
        spans: dict[str, tuple[float, float]] = field(default_factory=dict)

    @dataclass
    class Ctx:
        rng: random.Random
        region: str

    @dataclass(frozen=True)
    class PartSpec:
        name: str
        family: str
        doc: str
        params: tuple[Param, ...]
        anchors: dict[str, str]
        frame: tuple[Axis, ...]
        region: str
        build: Callable[[dict, Ctx], Built]

        def defaults(self) -> dict:
            return {p.name: p.default for p in self.params}

        def describe(self) -> dict:
            return {
                "part": self.name,
                "family": self.family,
                "doc": self.doc,
                "region": self.region,
                "params": [
                    {"name": p.name, "default": p.default, "kind": p.kind, "min": p.min, "max": p.max, "doc": p.doc}
                    for p in self.params
                ],
                "anchors": self.anchors,
                "frame": [a.__dict__ for a in self.frame],
            }

    REGISTRY: dict[str, PartSpec] = {}

    def part(
        name: str,
        family: str,
        doc: str,
        params: list[Param],
        anchors: dict[str, str],
        frame: list[Axis] | None = None,
        region: str = "base",
    ):
        def register(fn: Callable[[dict, Ctx], Built]) -> Callable[[dict, Ctx], Built]:
            if name in REGISTRY:
                raise ValueError(f"part {name!r} is registered twice")
            REGISTRY[name] = PartSpec(
                name, family, doc, tuple(params), dict(anchors), tuple(frame or ()), region, fn
            )
            return fn

        return register

    mod.__dict__.update({
        "Param": Param,
        "Axis": Axis,
        "Built": Built,
        "Ctx": Ctx,
        "PartSpec": PartSpec,
        "REGISTRY": REGISTRY,
        "part": part,
    })
    return mod


def _ensure_foundry_shims() -> types.ModuleType:
    try:
        parts_mod = importlib.import_module("foundry.parts")
        importlib.import_module("foundry.geom")
        importlib.import_module("foundry.vec")
        return parts_mod
    except ImportError:
        for name in [k for k in sys.modules if k == "foundry" or k.startswith("foundry.")]:
            del sys.modules[name]

    pkg = types.ModuleType("foundry")
    pkg.__path__ = []
    vec_mod = _build_vec_module()
    geom_mod = _build_geom_module(vec_mod)
    parts_mod = _build_parts_module()
    pkg.vec = vec_mod
    pkg.geom = geom_mod
    pkg.parts = parts_mod
    sys.modules["foundry"] = pkg
    sys.modules["foundry.vec"] = vec_mod
    sys.modules["foundry.geom"] = geom_mod
    sys.modules["foundry.parts"] = parts_mod
    return parts_mod


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Plugin shim for custom Python @part modules.")
    ap.add_argument("--parts-path", default=None, help="Directory prepended to sys.path before importing modules")
    ap.add_argument("modules", nargs="+", help="Python module name(s) defining @part builders")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--describe", action="store_true", help="Print JSON array of PartSpec descriptors")
    mode.add_argument("--build", action="store_true", help="Read build request JSON on stdin and emit mesh JSON")
    args = ap.parse_args(argv)

    parts_mod = _ensure_foundry_shims()
    if args.parts_path:
        sys.path.insert(0, str(Path(args.parts_path).resolve()))
    for mod_name in args.modules:
        importlib.import_module(mod_name)

    registry = parts_mod.REGISTRY
    if args.describe:
        print(json.dumps([registry[k].describe() for k in sorted(registry)]))
        return 0

    req = json.load(sys.stdin)
    part_name = req["part"]
    spec = registry.get(part_name)
    if spec is None:
        print(f"error: unknown part {part_name!r}; known: {sorted(registry)}", file=sys.stderr)
        return 1
    params = {**spec.defaults(), **(req.get("params") or {})}
    region = req.get("region") or spec.region
    seed = int(req.get("seed", 0))
    built = spec.build(params, parts_mod.Ctx(random.Random(seed), region))

    out: dict[str, Any] = {
        "verts": [list(v) for v in built.mesh.verts],
        "faces": [list(f) for f in built.mesh.faces],
        "regions": list(built.mesh.regions),
        "anchors": {k: f.as_lists() for k, f in built.anchors.items()},
        "spans": {k: list(v) for k, v in built.spans.items()},
    }
    if built.mesh.colors is not None:
        out["colors"] = [list(c) for c in built.mesh.colors]
    if built.mesh.uvs is not None:
        out["uvs"] = [list(u) if u is not None else None for u in built.mesh.uvs]
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
