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


def mesh_stats(asm: Assembly) -> dict:
    mesh = asm.mesh
    edges: Counter = Counter()
    region_area: dict[str, float] = {}
    total_area = 0.0
    degenerate = 0
    degen_faces: set[int] = set()
    for idx, (a, b, c) in enumerate(mesh.faces):
        for u, v in ((a, b), (b, c), (c, a)):
            edges[(min(u, v), max(u, v))] += 1
        pa, pb, pc = mesh.verts[a], mesh.verts[b], mesh.verts[c]
        twice_area = vec.length(vec.cross(vec.sub(pb, pa), vec.sub(pc, pa)))
        if twice_area < 1e-12:
            degenerate += 1
            degen_faces.add(idx)
        else:
            area = 0.5 * twice_area
            total_area += area
            reg = mesh.regions[idx]
            region_area[reg] = region_area.get(reg, 0.0) + area
    used = {i for f in mesh.faces for i in f}
    lo, hi = mesh.bounds() if mesh.verts else ((0, 0, 0), (0, 0, 0))
    inside_out = [p.id for p in asm.parts if signed_volume(mesh, p.faces) < 0]
    part_tris = {p.id: len(p.faces) for p in asm.parts}
    degenerate_parts = {
        p.id: sum(1 for fi in p.faces if fi in degen_faces)
        for p in asm.parts
        if any(fi in degen_faces for fi in p.faces)
    }
    area_share = {r: round(a / total_area, 4) for r, a in sorted(region_area.items())} if total_area > 0 else {}
    return {
        "tris": len(mesh.faces),
        "verts": len(used),
        "bounds_min": [round(v, 4) for v in lo],
        "bounds_max": [round(v, 4) for v in hi],
        "size": [round(h - l, 4) for l, h in zip(lo, hi)],
        "regions": sorted(set(mesh.regions)),
        "region_area_share": area_share,
        "open_edges": sum(1 for n in edges.values() if n == 1),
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
