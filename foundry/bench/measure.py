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
# the bench camera, as `blender_side/bench_job.py` sets it (a test keeps the two equal)
FRAME_SPAN_PAD = 1.12   # span = longest side of the bounds * this
FRAME_ORTHO_PAD = 1.25  # ortho_scale (the frame's height) = span * this
FRAME_ASPECT = 0.8      # width / height
VIEW_ANGLES = {"front": (0.0, 0.0), "threeq": (35.0, 8.0), "side": (90.0, 0.0), "back": (180.0, 0.0)}
REVISE_VIEWS = ("front", "threeq", "side", "back")


def measure(blender: str, glb: Path, out_dir: Path, timeout: float = 600.0, frame: Path | None = None) -> dict:
    """Render the neutral views and return the stats. Raises RuntimeError with Blender's last lines.
    `frame`: an earlier model's stats.json whose bounds frame the camera (a revision, aligned with it)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    args = [str(glb), str(out_dir)] + (["--frame", str(frame)] if frame is not None else [])
    proc = blender_run.run(blender, JOB, args, timeout)
    stats_path = out_dir / "stats.json"
    if proc.returncode != 0 or not stats_path.is_file():
        raise RuntimeError(f"could not measure {glb}: " + " | ".join(proc.stdout.strip().splitlines()[-4:]))
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    stats["framed_from"] = str(frame) if frame is not None else None  # what the score cache compares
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


def project_region(keep_region: list[float], bbox_min, bbox_max, az: float, el: float) -> tuple[float, float, float, float]:
    """A box given in 0..1 of a model's bounds, as the normalised image rect (origin top left,
    clamped to 0..1) it covers in the bench view turned `az` degrees round Z and `el` up,
    framed on those same bounds."""
    lo, hi = [float(v) for v in bbox_min], [float(v) for v in bbox_max]
    size = [h - l for l, h in zip(lo, hi)]
    centre = [(l + h) / 2 for l, h in zip(lo, hi)]
    height = max(size) * FRAME_SPAN_PAD * FRAME_ORTHO_PAD
    width = height * FRAME_ASPECT
    a, e = math.radians(az), math.radians(el)
    us, vs = [], []
    for ix in (0, 3):
        for iy in (1, 4):
            for iz in (2, 5):
                d = [lo[k] + keep_region[i] * size[k] - centre[k] for k, i in enumerate((ix, iy, iz))]
                # into the camera rig's frame: pivot.rotation_euler = (-el, 0, az), so undo Z then X
                x = d[0] * math.cos(a) + d[1] * math.sin(a)
                y = -d[0] * math.sin(a) + d[1] * math.cos(a)
                z = y * math.sin(e) + d[2] * math.cos(e)
                us.append(0.5 + x / width)
                vs.append(0.5 - z / height)

    def clamp(v: float) -> float:
        return min(1.0, max(0.0, v))

    return clamp(min(us)), clamp(min(vs)), clamp(max(us)), clamp(max(vs))


def _compare_crop(r1_path: Path, r2_path: Path, rect) -> dict:
    """Alpha-mask IoU and masked sRGB difference of two renders inside a normalised rect."""
    from PIL import Image, ImageChops

    a = Image.open(r1_path).convert("RGBA")
    b = Image.open(r2_path).convert("RGBA")
    if b.size != a.size:
        b = b.resize(a.size, Image.Resampling.NEAREST)
    w, h = a.size
    box = (max(0, math.floor(rect[0] * w)), max(0, math.floor(rect[1] * h)),
           min(w, math.ceil(rect[2] * w)), min(h, math.ceil(rect[3] * h)))
    out = {"rect": [round(v, 4) for v in rect], "mask_iou": 1.0, "rgb_l1": None, "psnr": None}
    if box[2] <= box[0] or box[3] <= box[1]:
        return out
    a, b = a.crop(box), b.crop(box)
    ma = a.getchannel("A").point(lambda v: 255 if v > 127 else 0)
    mb = b.getchannel("A").point(lambda v: 255 if v > 127 else 0)
    union = ImageChops.lighter(ma, mb)
    n_union = union.histogram()[255]
    if n_union == 0:  # nothing there in either round: nothing changed
        return out
    out["mask_iou"] = round(ImageChops.darker(ma, mb).histogram()[255] / n_union, 4)
    # colour over black by coverage, so a pixel only one round covers counts as changed
    black = Image.new("RGB", a.size, (0, 0, 0))
    ca = Image.composite(a.convert("RGB"), black, a.getchannel("A"))
    cb = Image.composite(b.convert("RGB"), black, b.getchannel("A"))
    hist = ImageChops.difference(ca, cb).histogram(mask=union)  # 3 x 256 bins
    total = abs_sum = sq_sum = 0
    for band in range(3):
        for d, n in enumerate(hist[band * 256:(band + 1) * 256]):
            total += n
            abs_sum += d * n
            sq_sum += d * d * n
    mse = sq_sum / total / (255.0 ** 2)
    out["rgb_l1"] = round(abs_sum / total / 255.0, 4)
    out["psnr"] = 99.0 if mse == 0 else round(min(99.0, 10 * math.log10(1.0 / mse)), 2)
    return out


def revise_checks(r1_dir: Path, r2_dir: Path, keep_region: list[float], r1_stats: dict | None = None,
                  views: tuple[str, ...] = REVISE_VIEWS) -> dict:
    """How well round 2 kept what it was told to keep: inside the keep_region on each view, the
    alpha-mask IoU with round 1 (alpha > 127) and the sRGB L1 (0..1) and PSNR (dB, 99 when
    identical) over pixels either round covers. Both rounds must be rendered with the same
    framing (round 2 measured with `frame=` round 1's stats.json).

    `keep_region` is [x0, y0, x1, y1], an image box (0..1, origin top left) used on every view,
    or [xmin, ymin, zmin, xmax, ymax, zmax], a box in 0..1 of round 1's bbox_min..bbox_max
    (Blender axes, Z up), which needs `r1_stats` and is projected into each view. A view
    missing on either side is skipped. Returns {"views": {view: {rect, mask_iou, rgb_l1,
    psnr}}, "mean_mask_iou", "mean_rgb_l1", "mean_psnr"} (means None when nothing to average)."""
    if len(keep_region) == 6:
        if not r1_stats or "bbox_min" not in r1_stats or "bbox_max" not in r1_stats:
            raise ValueError("a 6-value keep_region [xmin, ymin, zmin, xmax, ymax, zmax] is a box in round 1's "
                             "bounds and needs r1_stats with bbox_min and bbox_max (round 1's stats.json)")
    elif len(keep_region) != 4:
        raise ValueError(f"keep_region {keep_region!r}: expected 4 values (image box) or 6 (box in round-1 bounds)")
    res = {}
    for v in views:
        p1, p2 = Path(r1_dir) / f"{v}.png", Path(r2_dir) / f"{v}.png"
        if not (p1.is_file() and p2.is_file()):
            continue
        if len(keep_region) == 6:
            if v not in VIEW_ANGLES:
                raise ValueError(f"view {v!r} has no known camera angle; views with one: {sorted(VIEW_ANGLES)}")
            rect = project_region(keep_region, r1_stats["bbox_min"], r1_stats["bbox_max"], *VIEW_ANGLES[v])
        else:
            rect = tuple(keep_region)
        res[v] = _compare_crop(p1, p2, rect)

    def mean(key: str):
        vals = [r[key] for r in res.values() if r[key] is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    return {"views": res, "mean_mask_iou": mean("mask_iou"), "mean_rgb_l1": mean("rgb_l1"), "mean_psnr": mean("psnr")}


# --- multi-deliverable runs: a matching set, or a round of variants ---------------------

def expand_deliverables(run_dir: Path, patterns: list[str]) -> list[Path]:
    """Every existing .glb inside `run_dir` that one of `patterns` (relative paths or globs)
    names, sorted and without repeats. A pattern, or a match, outside `run_dir` is refused."""
    root = Path(run_dir).resolve()
    found = set()
    for pat in patterns:
        parts = Path(pat.replace("\\", "/")).parts
        if not pat.strip() or Path(pat).is_absolute() or pat.startswith(("/", "\\")) or ".." in parts \
                or (parts and ":" in parts[0]):
            raise ValueError(f"deliverable pattern {pat!r} leaves the run folder; use a relative path or glob "
                             "inside it, e.g. \"deliver/*.glb\"")
        for p in root.glob(pat.replace("\\", "/")):
            rp = p.resolve()
            if not rp.is_relative_to(root):
                raise ValueError(f"deliverable {p} (from {pat!r}) resolves outside the run folder {root}")
            if rp.is_file() and rp.suffix.lower() == ".glb":
                found.add(rp)
    return sorted(found)


LAB_QUANTILES = 64
_SRGB_TO_XYZ = ((0.4124564, 0.3575761, 0.1804375), (0.2126729, 0.7151522, 0.0721750),
                (0.0193339, 0.1191920, 0.9503041))
_D65 = (0.95047, 1.0, 1.08883)


def _lab(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    """sRGB (0..255) -> linear -> XYZ (D65) -> CIE L*a*b*."""
    lin = [c / 255.0 for c in rgb]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in lin]
    xyz = [sum(m * c for m, c in zip(row, lin)) / w for row, w in zip(_SRGB_TO_XYZ, _D65)]

    def f(t: float) -> float:
        return t ** (1 / 3) if t > (6 / 29) ** 3 else t / (3 * (6 / 29) ** 2) + 4 / 29

    fx, fy, fz = (f(v) for v in xyz)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def _palette(item_dir: Path, views: tuple[str, ...]) -> list[list[float]] | None:
    """Per Lab channel, the LAB_QUANTILES quantiles of the foreground (alpha > 127) pixels over
    `views`; None when no view has any foreground."""
    from PIL import Image

    counts: dict[tuple, int] = {}
    for v in views:
        path = Path(item_dir) / f"{v}.png"
        if not path.is_file():
            continue
        im = Image.open(path).convert("RGBA")
        for n, (r, g, b, a) in im.getcolors(im.width * im.height) or []:
            if a > 127:
                counts[(r, g, b)] = counts.get((r, g, b), 0) + n
    if not counts:
        return None
    labs = [(_lab(c), n) for c, n in counts.items()]
    total = sum(counts.values())
    out = []
    for ch in range(3):
        pts = sorted((lab[ch], n) for lab, n in labs)
        qs, i, seen = [], 0, pts[0][1]
        for k in range(LAB_QUANTILES):
            target = (k + 0.5) / LAB_QUANTILES * total
            while seen < target and i + 1 < len(pts):
                i += 1
                seen += pts[i][1]
            qs.append(pts[i][0])
        out.append(qs)
    return out


def _palette_dist(a: list[list[float]], b: list[list[float]]) -> float:
    """Sum over L*, a*, b* of the 1D Wasserstein-1 distance between two quantile palettes."""
    return sum(sum(abs(x - y) for x, y in zip(ca, cb)) / len(ca) for ca, cb in zip(a, b))


def set_consistency(item_dirs: list[Path], item_stats: list[dict],
                    views: tuple[str, ...] = ("front", "threeq", "side", "back")) -> dict:
    """How much a set of models reads as one family: `mean_lab_dist`, the mean over pairs of
    their foreground colour palettes' distance in CIE Lab (summed per-channel Wasserstein-1;
    0 = the same palette); `tri_density_cv`, the coefficient of variation (population std /
    mean) of triangles per metre of height; and `metallic_spread` / `roughness_spread`
    (max - min) where stats carry `materials_pbr`. Each None when fewer than two items count."""
    palettes = [p for p in (_palette(d, views) for d in item_dirs) if p is not None]
    dists = [_palette_dist(palettes[i], palettes[j]) for i in range(len(palettes)) for j in range(i + 1, len(palettes))]
    dens = [s["tris"] / max(float(s.get("height_m") or 0.0), 1e-6) for s in item_stats if s and "tris" in s]
    cv = None
    if len(dens) >= 2:
        mean = sum(dens) / len(dens)
        if mean > 0:
            cv = round(math.sqrt(sum((d - mean) ** 2 for d in dens) / len(dens)) / mean, 4)

    def spread(key: str) -> float | None:
        vals = [(s.get("materials_pbr") or {}).get(key) for s in item_stats if s and isinstance(s.get("materials_pbr"), dict)]
        vals = [float(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
        return round(max(vals) - min(vals), 4) if len(vals) >= 2 else None

    return {"items": len(item_dirs), "mean_lab_dist": round(sum(dists) / len(dists), 4) if dists else None,
            "tri_density_cv": cv, "metallic_spread": spread("metallic"), "roughness_spread": spread("roughness")}


DISTINCT_VIEWS = ("front", "side", "back")
# (view of A, view of B, mirror B) for B turned 0, 90, 180 and 270 degrees about Z. Opposite
# orthographic views are mirror images, and the bench's back camera is a real 180-degree
# camera, so a model turned 180 degrees shows its front in the back view unmirrored.
YAW_ALIGNMENTS = {
    0: (("front", "front", False), ("side", "side", False), ("back", "back", False)),
    90: (("front", "side", False), ("side", "back", False), ("back", "side", True)),
    180: (("front", "back", False), ("side", "side", True), ("back", "front", False)),
    270: (("front", "side", True), ("side", "front", False), ("back", "side", False)),
}


def _masks(item_dir: Path) -> dict:
    from PIL import Image

    out = {}
    for v in DISTINCT_VIEWS:
        path = Path(item_dir) / f"{v}.png"
        if path.is_file():
            m = _silhouette(path)
            out[v] = (m, m.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
    return out


def _pair_iou(a: dict, b: dict) -> float:
    """The highest mean silhouette IoU of a and b over the four yaw alignments (0 when no view compares)."""
    from PIL import Image

    from ..style import mask_iou

    best = 0.0
    for pairs in YAW_ALIGNMENTS.values():
        scores = []
        for va, vb, flip in pairs:
            if va not in a or vb not in b:
                continue
            ma, mb = a[va][0], b[vb][1 if flip else 0]
            if mb.size != ma.size:
                mb = mb.resize(ma.size, Image.Resampling.NEAREST)
            scores.append(mask_iou(ma.tobytes(), mb.tobytes()))
        if scores:
            best = max(best, sum(scores) / len(scores))
    return best


def variant_distinctness(item_dirs: list[Path], item_valid: list[bool], *, iou_max: float = 0.85) -> dict:
    """How many valid variants are really different shapes. Two variants match by their
    silhouettes in the cardinal views (front, side, back; the three-quarter view has no
    counterpart once turned), compared under each of the four quarter turns about Z and taking
    the best; a variant is kept when it overlaps every variant kept before it by less than
    `iou_max`. `mean_distinctness` is 1 - the mean pair overlap over valid pairs."""
    valid = [i for i, ok in enumerate(item_valid) if ok]
    masks = {i: _masks(item_dirs[i]) for i in valid}
    ious = {(i, j): _pair_iou(masks[i], masks[j]) for n, i in enumerate(valid) for j in valid[n + 1:]}
    kept: list[int] = []
    for i in valid:
        if all(ious[(k, i)] < iou_max for k in kept):
            kept.append(i)
    return {"total": len(item_dirs), "valid": len(valid), "distinct_valid": len(kept), "kept_indices": kept,
            "max_pair_iou": round(max(ious.values()), 4) if ious else None,
            "mean_distinctness": round(1.0 - sum(ious.values()) / len(ious), 4) if ious else None}
