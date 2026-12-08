"""Mesh numbers the rules read: counts, bounds, closedness, winding."""

from __future__ import annotations

from collections import Counter

from . import vec
from .geom import Mesh
from .recipe import Assembly


def signed_volume(mesh: Mesh, faces) -> float:
    """Positive when the faces enclose space with outward normals."""
    total = 0.0
    for i in faces:
        a, b, c = (mesh.verts[k] for k in mesh.faces[i])
        total += vec.dot(a, vec.cross(b, c)) / 6.0
    return total


def mesh_stats(asm: Assembly, open_regions: set[str] | None = None) -> dict:
    mesh = asm.mesh
    open_regs = open_regions or set()
    edges: Counter = Counter()
    solid_edges: Counter = Counter()
    region_area: dict[str, float] = {}
    total_area = 0.0
    degenerate = 0
    degen_faces: set[int] = set()
    for idx, (a, b, c) in enumerate(mesh.faces):
        reg = mesh.regions[idx]
        is_open = reg in open_regs
        for u, v in ((a, b), (b, c), (c, a)):
            key = (min(u, v), max(u, v))
            edges[key] += 1
            if not is_open:
                solid_edges[key] += 1
        pa, pb, pc = mesh.verts[a], mesh.verts[b], mesh.verts[c]
        twice_area = vec.length(vec.cross(vec.sub(pb, pa), vec.sub(pc, pa)))
        if twice_area < 1e-12:
            degenerate += 1
            degen_faces.add(idx)
        else:
            area = 0.5 * twice_area
            total_area += area
            region_area[reg] = region_area.get(reg, 0.0) + area
    used = {i for f in mesh.faces for i in f}
    lo, hi = mesh.bounds() if mesh.verts else ((0, 0, 0), (0, 0, 0))
    inside_out = [
        p.id for p in asm.parts
        if any(mesh.regions[fi] not in open_regs for fi in p.faces)
        and signed_volume(mesh, [fi for fi in p.faces if mesh.regions[fi] not in open_regs]) < 0
    ]
    part_tris = {p.id: len(p.faces) for p in asm.parts}
    degenerate_parts = {
        p.id: sum(1 for fi in p.faces if fi in degen_faces)
        for p in asm.parts
        if any(fi in degen_faces for fi in p.faces)
    }
    area_share = {r: round(a / total_area, 4) for r, a in sorted(region_area.items())} if total_area > 0 else {}
    height = hi[2] - lo[2]
    return {
        "tris": len(mesh.faces),
        "tris_per_m": round(len(mesh.faces) / height, 1) if height > 1e-6 else 0.0,
        "verts": len(used),
        "bounds_min": [round(v, 4) for v in lo],
        "bounds_max": [round(v, 4) for v in hi],
        "size": [round(h - l, 4) for l, h in zip(lo, hi)],
        "regions": sorted(set(mesh.regions)),
        "region_area_share": area_share,
        "open_edges": sum(1 for n in solid_edges.values() if n == 1),
        "nonmanifold_edges": sum(1 for n in edges.values() if n > 2),
        "loose_verts": len(mesh.verts) - len(used),
        "degenerate_tris": degenerate,
        "degenerate_parts": degenerate_parts,
        "inside_out_parts": inside_out,
        "part_tris": part_tris,
        "sockets": sorted(asm.sockets),
        "parts": len(asm.parts),
        "mesh_hash": mesh.hash(),
    }
