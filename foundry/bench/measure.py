"""The same measurement for every candidate: Blender imports the delivered .glb, counts what
is in it and renders it from fixed cameras under fixed lights (`blender_side/bench_job.py`).
An agent's own renders are never judged; these are."""

from __future__ import annotations

import json
import math
from pathlib import Path

from .. import blender_run
from ..anim.check import read_glb_json

JOB = Path(__file__).parent.parent / "blender_side" / "bench_job.py"
VIEWS = ["front", "threeq", "side", "back", "posed", "clay_threeq"]
MESH_CHECKS = ("closed", "outward_normals", "grounded", "no_degenerate", "single_part")
TRUTH_VIEWS = ("front", "threeq", "side", "back")
DEGENERATE_AREA = 1e-10


def measure(blender: str, glb: Path, out_dir: Path, timeout: float = 600.0) -> dict:
    """Render the neutral views and return the stats. Raises RuntimeError with Blender's last lines."""
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = blender_run.run(blender, JOB, [str(glb), str(out_dir)], timeout)
    stats_path = out_dir / "stats.json"
    if proc.returncode != 0 or not stats_path.is_file():
        raise RuntimeError(f"could not measure {glb}: " + " | ".join(proc.stdout.strip().splitlines()[-4:]))
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    try:
        gltf = read_glb_json(glb)
        anims = gltf.get("animations") or []
        stats["clips"] = len(anims)
        stats["clip_names"] = [str(a.get("name") or f"clip_{i}") for i, a in enumerate(anims)]
        stats["scale_tracks"] = sum(
            1
            for a in anims
            for ch in (a.get("channels") or [])
            if (ch.get("target") or {}).get("path") == "scale"
        )
    except Exception:
        stats.setdefault("clips", 0)
        stats.setdefault("clip_names", [])
        stats.setdefault("scale_tracks", 0)
    stats_path.write_text(json.dumps(stats, indent=1), encoding="utf-8")
    return stats


def check_limits(stats: dict, limits: dict) -> list[dict]:
    """One result per limit the case sets: {check, ok, value, limit}."""
    res = []

    def add(check, ok, value, limit):
        res.append({"check": check, "ok": bool(ok), "value": value, "limit": limit})

    if "max_tris" in limits:
        add("max_tris", stats["tris"] <= limits["max_tris"], stats["tris"], limits["max_tris"])
    if "min_height" in limits:
        add("min_height", stats["height_m"] >= limits["min_height"], stats["height_m"], limits["min_height"])
    if "max_height" in limits:
        add("max_height", stats["height_m"] <= limits["max_height"], stats["height_m"], limits["max_height"])
    if limits.get("skinned"):
        # most of the mesh is weighted, or rides a bone, and bones really move it
        share = stats["skinned_vert_share"]
        add("skinned", stats["armatures"] >= 1 and stats["deforming_bones"] >= 1
            and (share >= 0.5 or stats["bone_parented_meshes"] >= 1), share, ">= 0.5 weighted, bones deform")
    if "min_bones" in limits:
        add("min_bones", stats["deforming_bones"] >= limits["min_bones"], stats["deforming_bones"], limits["min_bones"])
    if "min_clips" in limits:
        clips_n = int(stats.get("clips", 0))
        add("min_clips", clips_n >= limits["min_clips"], clips_n, limits["min_clips"])
    if limits.get("no_scale_tracks"):
        sc_n = int(stats.get("scale_tracks", 0))
        add("no_scale_tracks", sc_n == 0, sc_n, 0)
    checks = stats.get("mesh_checks") or {}
    for key in MESH_CHECKS:
        if limits.get(key) is True:  # false or unset: not asked for
            value = checks.get(key)  # None: not measured (a stats.json from before these checks)
            add(key, value is True, value, True)
    if limits.get("sockets"):
        required = list(limits["sockets"])
        found = stats.get("sockets")
        missing = required if found is None else [n for n in required if n not in found]
        add("sockets", not missing, found, required)
    return res


def _weld(verts: list, tol: float) -> list[int]:
    """Welded index per vertex: points within `tol` (Euclidean) share one, chains included."""
    parent = list(range(len(verts)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if tol <= 0:
        first: dict = {}
        for i, v in enumerate(verts):
            parent[i] = first.setdefault(tuple(v), i)
        return parent
    cells: dict[tuple, list[int]] = {}
    tol2 = tol * tol
    for i, v in enumerate(verts):
        key = tuple(math.floor(c / tol) for c in v)
        for dx in (-1, 0, 1):  # a pair within tol is at most one cell apart on every axis
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for j in cells.get((key[0] + dx, key[1] + dy, key[2] + dz), ()):
                        if sum((a - b) ** 2 for a, b in zip(v, verts[j])) <= tol2:
                            ri, rj = root(i), root(j)
                            if ri != rj:
                                parent[max(ri, rj)] = min(ri, rj)
        cells.setdefault(key, []).append(i)
    return [root(i) for i in range(len(verts))]


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def mesh_stats(verts: list[tuple[float, float, float]], tris: list[tuple[int, int, int]], *,
               weld_tol: float = 1e-5, ground_tol: float = 0.02) -> dict:
    """Mesh validity for any triangle soup in world space (Z up), the same for every arm.

    Degenerate triangles are counted before welding; then vertices within `weld_tol` are
    welded (UV and normal seams split vertices in an export) and triangles that collapse are
    dropped. A closed component is a connected set of triangles whose every edge has exactly
    two triangles; normals face outward when each such component has positive signed volume.
    `blender_side/bench_job.py` computes the same fields on an imported .glb."""
    degenerate = 0
    for a, b, c in tris:
        n = _cross(_sub(verts[b], verts[a]), _sub(verts[c], verts[a]))
        degenerate += 0.5 * math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2) <= DEGENERATE_AREA
    weld = _weld(verts, weld_tol)
    post = [t for t in ((weld[a], weld[b], weld[c]) for a, b, c in tris) if len(set(t)) == 3]

    edges: dict[tuple[int, int], int] = {}
    for t in post:
        for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            key = (min(e), max(e))
            edges[key] = edges.get(key, 0) + 1
    used = {i for t in post for i in t}
    welded = set(weld)

    parent = {i: i for i in used}  # components: triangles joined through shared welded vertices

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, c in post:
        for x in (b, c):
            ra, rx = root(a), root(x)
            if ra != rx:
                parent[rx] = ra
    comps: dict[int, list] = {}
    for t in post:
        comps.setdefault(root(t[0]), []).append(t)
    volumes = []
    for comp in comps.values():
        if all(edges[(min(e), max(e))] == 2 for t in comp for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))):
            vol = 0.0
            for a, b, c in comp:
                pa, pb, pc = verts[a], verts[b], verts[c]
                cr = _cross(pb, pc)
                vol += (pa[0] * cr[0] + pa[1] * cr[1] + pa[2] * cr[2]) / 6.0
            volumes.append(vol)

    open_edges = sum(1 for n in edges.values() if n == 1)
    nonmanifold = sum(1 for n in edges.values() if n > 2)
    loose_verts = len(welded - used)
    min_z = min((v[2] for v in verts), default=0.0)
    grounded = bool(verts) and abs(min_z) <= ground_tol
    return {
        "degenerate_tris": degenerate, "open_edges": open_edges, "nonmanifold_edges": nonmanifold,
        "loose_verts": loose_verts, "loose_parts": len(comps),
        "outward_normals": bool(volumes) and all(v > 0 for v in volumes), "grounded": grounded,
        "mesh_checks": {
            "closed": len(tris) > 0 and len(post) > 0 and open_edges == 0 and nonmanifold == 0,
            "outward_normals": bool(volumes) and all(v > 0 for v in volumes),
            "grounded": grounded,
            "no_degenerate": len(tris) > 0 and degenerate == 0,
            "single_part": len(post) > 0 and len(comps) == 1 and loose_verts == 0,
        },
    }


def _silhouette(path: Path):
    """Full-frame foreground mask as an L image (255 = model): alpha when the image has any
    transparency, else anything darker than near-white paper."""
    from PIL import Image

    im = Image.open(path).convert("RGBA")
    alpha = im.getchannel("A")
    if alpha.getextrema()[0] < 255:
        return alpha.point(lambda a: 255 if a > 127 else 0)
    return im.convert("L").point(lambda v: 255 if v < 245 else 0)


def truth_silhouette_iou(renders_dir: Path, truth_dir: Path, views: tuple[str, ...] = TRUTH_VIEWS) -> dict:
    """Silhouette overlap with ground-truth renders, view by view, where it counts position:
    the same shape drawn off-centre scores lower. Truth images follow the framing in
    `suite.py` (ortho, portrait 4:5); a view missing on either side, or framed at another
    aspect ratio, is skipped. {"views": {view: iou}, "mean": mean or None}."""
    from PIL import Image

    from ..style import mask_iou

    scores = {}
    for v in views:
        r_path, t_path = Path(renders_dir) / f"{v}.png", Path(truth_dir) / f"{v}.png"
        if not (r_path.is_file() and t_path.is_file()):
            continue
        rm, tm = _silhouette(r_path), _silhouette(t_path)
        (rw, rh), (tw, th) = rm.size, tm.size
        if abs(tw / th - rw / rh) > 0.02:
            continue
        if tm.size != rm.size:
            tm = tm.resize(rm.size, Image.Resampling.NEAREST)
        scores[v] = round(mask_iou(rm.tobytes(), tm.tobytes()), 4)
    return {"views": scores, "mean": round(sum(scores.values()) / len(scores), 4) if scores else None}
