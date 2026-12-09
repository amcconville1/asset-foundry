"""Pure-Python GLB inspection, relative-scale multi-asset lineup layout, and revision diff.

Zero Blender dependency: reads binary glTF 2.0 `.glb` files directly via `struct`,
computes deterministic ground-aligned 1:1 lineup layouts, and compares geometry/renders
across builds. Blender is invoked only when `render_lineup(..., render=True)` renders the
2x2 studio turnaround sheet via `foundry/blender_side/lineup_job.py`.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import struct
import tempfile
from pathlib import Path

from . import blender_run, sheet
from .anim.check import JSON_CHUNK, read_glb_json

IMAGE_SUFFIXES: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp")
LINEUP_JOB: Path = Path(__file__).parent / "blender_side" / "lineup_job.py"

_BIN_CHUNK = 0x004E4942  # b"BIN\0"
_COMPONENT_FLOAT = 5126
_UNSUPPORTED_COMPRESSION_EXTS = ("KHR_draco_mesh_compression", "EXT_meshopt_compression")
_ALLOWED_ENGINES = ("eevee", "cycles", "workbench")
_BUILD_DIFF_VIEWS = ("front", "three_quarter", "side", "back")

_Mat4 = tuple[
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
]

_IDENTITY_4: _Mat4 = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)


def _clean(v: float, digits: int = 6) -> float:
    r = round(float(v), digits)
    return 0.0 if abs(r) < 1e-12 else r


def _mat4_mul(a: _Mat4, b: _Mat4) -> _Mat4:
    return tuple(
        tuple(
            a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c] + a[r][3] * b[3][c]
            for c in range(4)
        )
        for r in range(4)
    )  # type: ignore[return-value]


def _node_local_matrix(node: dict) -> _Mat4:
    """Return a glTF node's local 4x4 transform matrix in row-major form."""
    if "matrix" in node and node["matrix"] is not None:
        m = node["matrix"]
        if len(m) != 16:
            raise ValueError(f"invalid glTF node matrix length {len(m)} (expected 16)")
        # glTF stores 4x4 matrices in column-major order.
        return tuple(
            tuple(float(m[c * 4 + r]) for c in range(4))
            for r in range(4)
        )  # type: ignore[return-value]

    t = node.get("translation") or (0.0, 0.0, 0.0)
    q = node.get("rotation") or (0.0, 0.0, 0.0, 1.0)
    s = node.get("scale") or (1.0, 1.0, 1.0)
    tx, ty, tz = float(t[0]), float(t[1]), float(t[2])
    qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sx, sy, sz = float(s[0]), float(s[1]), float(s[2])

    qn = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if qn > 1e-12:
        qx, qy, qz, qw = qx / qn, qy / qn, qz / qn, qw / qn
    else:
        qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0

    r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
    r01 = 2.0 * (qx * qy - qz * qw)
    r02 = 2.0 * (qx * qz + qy * qw)
    r10 = 2.0 * (qx * qy + qz * qw)
    r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
    r12 = 2.0 * (qy * qz - qx * qw)
    r20 = 2.0 * (qx * qz - qy * qw)
    r21 = 2.0 * (qy * qz + qx * qw)
    r22 = 1.0 - 2.0 * (qx * qx + qy * qy)

    return (
        (r00 * sx, r01 * sy, r02 * sz, tx),
        (r10 * sx, r11 * sy, r12 * sz, ty),
        (r20 * sx, r21 * sy, r22 * sz, tz),
        (0.0, 0.0, 0.0, 1.0),
    )


def resolve_asset_path(p: Path) -> Path:
    """Resolve a `.glb` file or a build directory containing `model.glb`."""
    path = Path(p)
    if path.is_dir():
        model = path / "model.glb"
        if model.is_file():
            return model
        raise FileNotFoundError(f"directory {path} does not contain model.glb")
    if path.is_file():
        return path
    raise FileNotFoundError(f"asset not found: {path}")


def _read_glb_bin_chunk(path: Path) -> bytes:
    """Extract the embedded BIN chunk from a binary glTF 2.0 `.glb` file."""
    data = path.read_bytes()
    if len(data) < 20:
        raise ValueError(f"{path}: file too small to be a valid GLB ({len(data)} bytes)")
    json_len, chunk_type = struct.unpack_from("<II", data, 12)
    if chunk_type != JSON_CHUNK or 20 + json_len > len(data):
        raise ValueError(f"{path}: missing or truncated JSON chunk")

    off = 20 + json_len
    while off + 8 <= len(data):
        c_len, c_type = struct.unpack_from("<II", data, off)
        end = off + 8 + c_len
        if end > len(data):
            raise ValueError(f"{path}: truncated glTF chunk at offset {off}")
        if c_type == _BIN_CHUNK:
            return data[off + 8 : end]
        off = end
    raise ValueError(f"{path}: missing BIN chunk in GLB")


def inspect_glb(path: Path) -> dict:
    """Inspect a binary glTF 2.0 `.glb` file in pure Python and return Z-up bounds, tris, and materials."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"GLB file not found: {p}")
    if p.suffix.lower() == ".gltf":
        raise ValueError(f"{p}: text .gltf files are not supported; export binary .glb instead")

    gltf = read_glb_json(p)

    # Check top-level unsupported compression extensions.
    for ext_list_key in ("extensionsRequired", "extensionsUsed"):
        for ext in gltf.get(ext_list_key) or []:
            if ext in _UNSUPPORTED_COMPRESSION_EXTS:
                raise ValueError(f"{p}: unsupported compressed glTF extension {ext!r}; export uncompressed .glb")

    # Reject external URI buffers.
    for buf_idx, buf in enumerate(gltf.get("buffers") or []):
        uri = buf.get("uri")
        if uri:
            raise ValueError(
                f"{p}: buffer {buf_idx} uses external URI {uri!r}; embed binary data inside a self-contained .glb"
            )

    bin_data = _read_glb_bin_chunk(p)

    nodes = gltf.get("nodes") or []
    meshes = gltf.get("meshes") or []
    accessors = gltf.get("accessors") or []
    buffer_views = gltf.get("bufferViews") or []
    materials_list = gltf.get("materials") or []
    scenes = gltf.get("scenes")

    if scenes:
        scene_idx = int(gltf.get("scene", 0))
        if not (0 <= scene_idx < len(scenes)):
            raise ValueError(f"{p}: invalid default scene index {scene_idx}")
        root_nodes = [int(i) for i in (scenes[scene_idx].get("nodes") or [])]
    else:
        children_all = {int(c) for n in nodes for c in (n.get("children") or [])}
        root_nodes = [i for i in range(len(nodes)) if i not in children_all]
        if nodes and not root_nodes:
            raise ValueError("cyclic glTF node hierarchy")

    # Collect rendered (mesh_idx, world_transform) pairs with cycle detection.
    rendered_instances: list[tuple[int, _Mat4]] = []
    visiting: set[int] = set()

    def _walk(node_idx: int, parent_world: _Mat4) -> None:
        if node_idx in visiting:
            raise ValueError("cyclic glTF node hierarchy")
        if not (0 <= node_idx < len(nodes)):
            raise ValueError(f"{p}: node index {node_idx} out of range")
        visiting.add(node_idx)
        try:
            node = nodes[node_idx]
            world = _mat4_mul(parent_world, _node_local_matrix(node))
            if "mesh" in node and node["mesh"] is not None:
                mesh_idx = int(node["mesh"])
                if not (0 <= mesh_idx < len(meshes)):
                    raise ValueError(f"{p}: mesh index {mesh_idx} out of range on node {node_idx}")
                # Per glTF 2.0 spec, skinned mesh nodes ignore their own node transform in bind pose.
                mesh_xform = _IDENTITY_4 if "skin" in node else world
                rendered_instances.append((mesh_idx, mesh_xform))
            for child_idx in node.get("children") or []:
                _walk(int(child_idx), world)
        finally:
            visiting.remove(node_idx)

    for root_idx in root_nodes:
        _walk(root_idx, _IDENTITY_4)

    # Cache unpacked raw Y-up positions per POSITION accessor index.
    pos_cache: dict[int, list[tuple[float, float, float]]] = {}
    unpack_vec3 = struct.Struct("<3f").unpack_from

    def _read_positions(acc_idx: int) -> list[tuple[float, float, float]]:
        cached = pos_cache.get(acc_idx)
        if cached is not None:
            return cached
        if not (0 <= acc_idx < len(accessors)):
            raise ValueError(f"{p}: POSITION accessor index {acc_idx} out of range")
        acc = accessors[acc_idx]
        if acc.get("sparse"):
            raise ValueError(f"{p}: sparse POSITION accessor {acc_idx} is not supported")
        if acc.get("componentType") != _COMPONENT_FLOAT or acc.get("type") != "VEC3":
            raise ValueError(
                f"{p}: unsupported POSITION accessor {acc_idx} "
                f"(expected float32 VEC3, got componentType={acc.get('componentType')}, type={acc.get('type')!r})"
            )
        if "bufferView" not in acc or acc["bufferView"] is None:
            raise ValueError(f"{p}: POSITION accessor {acc_idx} missing bufferView")
        bv_idx = int(acc["bufferView"])
        if not (0 <= bv_idx < len(buffer_views)):
            raise ValueError(f"{p}: bufferView index {bv_idx} out of range")
        bv = buffer_views[bv_idx]
        if int(bv.get("buffer", 0)) != 0:
            raise ValueError(f"{p}: unsupported non-zero buffer index {bv.get('buffer')} in bufferView {bv_idx}")
        bv_offset = int(bv.get("byteOffset", 0))
        acc_offset = int(acc.get("byteOffset", 0))
        stride = int(bv.get("byteStride") or 12)
        if stride < 12:
            raise ValueError(f"{p}: invalid POSITION byteStride {stride} (must be >= 12)")
        count = int(acc.get("count", 0))
        start = bv_offset + acc_offset
        if count > 0:
            last_end = start + (count - 1) * stride + 12
            if start < 0 or last_end > len(bin_data):
                raise ValueError(f"{p}: POSITION accessor {acc_idx} exceeds BIN chunk bounds")
        pts = [unpack_vec3(bin_data, start + i * stride) for i in range(count)]
        pos_cache[acc_idx] = pts
        return pts

    tris = 0
    used_materials: set[str] = set()
    lo_x = lo_y = lo_z = math.inf
    hi_x = hi_y = hi_z = -math.inf

    for mesh_idx, xform in rendered_instances:
        mesh_obj = meshes[mesh_idx]
        m00, m01, m02, m03 = xform[0]
        m10, m11, m12, m13 = xform[1]
        m20, m21, m22, m23 = xform[2]

        for prim in mesh_obj.get("primitives") or []:
            prim_exts = prim.get("extensions") or {}
            for ext in _UNSUPPORTED_COMPRESSION_EXTS:
                if ext in prim_exts:
                    raise ValueError(f"{p}: unsupported compressed glTF extension {ext!r}; export uncompressed .glb")
            mode = int(prim.get("mode", 4))
            if mode != 4:
                raise ValueError(f"{p}: unsupported primitive mode {mode} (only mode 4 TRIANGLES is supported)")

            attrs = prim.get("attributes") or {}
            if "POSITION" not in attrs:
                raise ValueError(f"{p}: mesh {mesh_idx} primitive missing POSITION attribute")
            pos_acc_idx = int(attrs["POSITION"])
            pts = _read_positions(pos_acc_idx)

            if "indices" in prim and prim["indices"] is not None:
                idx_acc_idx = int(prim["indices"])
                if not (0 <= idx_acc_idx < len(accessors)):
                    raise ValueError(f"{p}: indices accessor index {idx_acc_idx} out of range")
                tris += int(accessors[idx_acc_idx].get("count", 0)) // 3
            else:
                tris += len(pts) // 3

            if "material" in prim and prim["material"] is not None:
                mat_idx = int(prim["material"])
                mname = ""
                if 0 <= mat_idx < len(materials_list):
                    mname = str(materials_list[mat_idx].get("name") or "").strip()
                used_materials.add(mname if mname else f"material_{mat_idx}")

            # Transform Y-up vertex by world matrix, then convert glTF Y-up (x, y, z) -> Z-up (x, -z, y).
            for vx, vy, vz in pts:
                gx = m00 * vx + m01 * vy + m02 * vz + m03
                gy = m10 * vx + m11 * vy + m12 * vz + m13
                gz = m20 * vx + m21 * vy + m22 * vz + m23
                zx, zy, zz = gx, -gz, gy
                if zx < lo_x:
                    lo_x = zx
                if zx > hi_x:
                    hi_x = zx
                if zy < lo_y:
                    lo_y = zy
                if zy > hi_y:
                    hi_y = zy
                if zz < lo_z:
                    lo_z = zz
                if zz > hi_z:
                    hi_z = zz

    if math.isinf(lo_x):
        raise ValueError(f"{p}: GLB contains no rendered mesh vertices")

    resolved = p.resolve()
    base_name = resolved.parent.name if resolved.stem == "model" and resolved.parent.name else resolved.stem
    w = hi_x - lo_x
    d = hi_y - lo_y
    h = hi_z - lo_z
    tris_per_m = round(tris / h, 1) if h > 1e-6 else 0.0

    return {
        "name": base_name,
        "path": str(resolved),
        "bounds_min": [_clean(lo_x), _clean(lo_y), _clean(lo_z)],
        "bounds_max": [_clean(hi_x), _clean(hi_y), _clean(hi_z)],
        "size": [_clean(w), _clean(d), _clean(h)],
        "height_m": _clean(h),
        "min_z": _clean(lo_z),
        "grounded": abs(lo_z) <= 0.02,
        "tris": tris,
        "tris_per_m": tris_per_m,
        "materials": sorted(used_materials),
    }


def normalize_front(front: str) -> str:
    """Normalize front axis specifier to '+y' or '-y'."""
    key = str(front).strip().lower()
    if key in ("+y", "plus-y"):
        return "+y"
    if key in ("-y", "minus-y"):
        return "-y"
    raise ValueError(f"front: unknown {front!r}; use '+y', '-y', 'plus-y', or 'minus-y'")


def lineup_views(front: str = "+y") -> list[dict]:
    """Return the 4 orthographic camera views for `foundry lineup` oriented to `front`."""
    f = normalize_front(front)
    if f == "+y":
        return [
            {"name": "front", "dir": [0.0, -1.0, 0.0]},
            {"name": "three_quarter", "dir": [-0.55, -0.75, -0.35]},
            {"name": "rear_three_quarter", "dir": [0.55, 0.75, -0.35]},
            {"name": "top_three_quarter", "dir": [-0.45, -0.60, -0.65]},
        ]
    return [
        {"name": "front", "dir": [0.0, 1.0, 0.0]},
        {"name": "three_quarter", "dir": [0.55, 0.75, -0.35]},
        {"name": "rear_three_quarter", "dir": [-0.55, -0.75, -0.35]},
        {"name": "top_three_quarter", "dir": [0.45, 0.60, -0.65]},
    ]


def diff_views(front: str = "+y") -> list[dict]:
    """Return the 3 orthographic camera views (`front`, `three_quarter`, `side`) for auto-rendered `foundry diff`."""
    f = normalize_front(front)
    if f == "+y":
        return [
            {"name": "front", "dir": [0.0, -1.0, 0.0]},
            {"name": "three_quarter", "dir": [-0.55, -0.75, -0.35]},
            {"name": "side", "dir": [-1.0, 0.0, 0.0]},
        ]
    return [
        {"name": "front", "dir": [0.0, 1.0, 0.0]},
        {"name": "three_quarter", "dir": [0.55, 0.75, -0.35]},
        {"name": "side", "dir": [1.0, 0.0, 0.0]},
    ]


def compute_diff_framing(st_before: dict, st_after: dict) -> dict:
    """Preserve exact world-space 1:1 registration for before/after GLBs inside their shared union AABB."""
    b_lo, b_hi = st_before["bounds_min"], st_before["bounds_max"]
    a_lo, a_hi = st_after["bounds_min"], st_after["bounds_max"]
    return {
        "before_offset": [0.0, 0.0, 0.0],
        "after_offset": [0.0, 0.0, 0.0],
        "bounds_min": [_clean(min(float(b_lo[i]), float(a_lo[i]))) for i in range(3)],
        "bounds_max": [_clean(max(float(b_hi[i]), float(a_hi[i]))) for i in range(3)],
    }


def tri_density_summary(tpms: list[float]) -> tuple[float, float]:
    """Return `(mean_tris_per_m, tri_density_cv)` for a list of `tris_per_m` values."""
    if not tpms:
        return 0.0, 0.0
    vals = [float(x) for x in tpms]
    mean_tpm = sum(vals) / len(vals)
    mean_rounded = round(mean_tpm, 1)
    if len(vals) < 2 or mean_tpm <= 1e-12:
        return mean_rounded, 0.0
    var = sum((x - mean_tpm) ** 2 for x in vals) / len(vals)
    return mean_rounded, round(math.sqrt(var) / mean_tpm, 4)


def compute_lineup_layout(
    items: list[dict],
    gap_frac: float = 0.25,
    cols: int = 4,
    front: str = "+y",
) -> dict:
    """Compute ground-aligned, camera-ordered 1:1 lineup slot offsets and comparative metrics."""
    if not items:
        raise ValueError("items: lineup requires at least one asset")
    if float(gap_frac) < 0.0:
        raise ValueError(f"gap: must be >= 0.0, got {gap_frac!r}")
    if not isinstance(cols, int) or isinstance(cols, bool) or cols < 1:
        raise ValueError(f"cols: must be >= 1, got {cols!r}")
    norm_front = normalize_front(front)

    # Disambiguate duplicate names deterministically while preserving input order.
    used_names: set[str] = set()
    placed: list[dict] = []
    for raw in items:
        it = dict(raw)
        base = str(it["name"])
        if base not in used_names:
            name = base
        else:
            k = 2
            while f"{base}_{k}" in used_names:
                k += 1
            name = f"{base}_{k}"
        used_names.add(name)
        it["name"] = name
        placed.append(it)

    right_x = -1.0 if norm_front == "+y" else 1.0
    depth_y = -1.0 if norm_front == "+y" else 1.0

    gap_x = max(0.05, max(float(it["size"][0]) for it in placed) * float(gap_frac))
    gap_y = max(0.05, max(float(it["size"][1]) for it in placed) * float(gap_frac))

    n_rows = math.ceil(len(placed) / cols)
    rows_items = [placed[r * cols : (r + 1) * cols] for r in range(n_rows)]
    row_depths = [max(float(it["size"][1]) for it in r_items) for r_items in rows_items]
    total_d = sum(row_depths) + gap_y * (n_rows - 1)

    comb_lo = [math.inf, math.inf, math.inf]
    comb_hi = [-math.inf, -math.inf, -math.inf]

    v_cursor = -total_d / 2.0
    for r_items, row_d in zip(rows_items, row_depths):
        v_c = v_cursor + row_d / 2.0
        y_c = 0.0 if n_rows == 1 else depth_y * v_c
        v_cursor += row_d + gap_y

        row_w = sum(float(it["size"][0]) for it in r_items) + gap_x * (len(r_items) - 1)
        u_cursor = -row_w / 2.0
        for it in r_items:
            w_i = float(it["size"][0])
            u_c = u_cursor + w_i / 2.0
            x_c = right_x * u_c
            u_cursor += w_i + gap_x

            lo_x, lo_y, lo_z = (float(v) for v in it["bounds_min"])
            hi_x, hi_y, hi_z = (float(v) for v in it["bounds_max"])
            ox = x_c - (lo_x + hi_x) / 2.0
            oy = y_c - (lo_y + hi_y) / 2.0
            oz = -lo_z

            it["slot_center"] = [_clean(x_c), _clean(y_c)]
            it["offset"] = [_clean(ox), _clean(oy), _clean(oz)]

            plo = (lo_x + ox, lo_y + oy, lo_z + oz)
            phi = (hi_x + ox, hi_y + oy, hi_z + oz)
            for axis in range(3):
                if plo[axis] < comb_lo[axis]:
                    comb_lo[axis] = plo[axis]
                if phi[axis] > comb_hi[axis]:
                    comb_hi[axis] = phi[axis]

    tpms = [float(it["tris_per_m"]) for it in placed]
    mean_tris_per_m, tri_density_cv = tri_density_summary(tpms)

    return {
        "items": placed,
        "front": norm_front,
        "gap_x": _clean(gap_x),
        "gap_y": _clean(gap_y),
        "cols": cols,
        "rows": n_rows,
        "bounds_min": [_clean(v) for v in comb_lo],
        "bounds_max": [_clean(v) for v in comb_hi],
        "mean_tris_per_m": mean_tris_per_m,
        "tri_density_cv": tri_density_cv,
        "all_grounded": all(bool(it["grounded"]) for it in placed),
    }


def _lineup_subtitle(layout: dict) -> str:
    order = ", ".join(str(it["name"]) for it in layout["items"])
    subtitle = f"order: {order}"
    if int(layout.get("rows", 1)) > 1:
        subtitle += " | multi-row: see Hero/Elevated 3/4 for back rows"
    return subtitle


def format_lineup_table(layout: dict) -> str:
    """Format a compact row-order comparative metrics table + summary line."""
    headers = ("name", "size (m)", "tris", "tris/m", "min_z", "materials")
    rows: list[tuple[str, str, str, str, str, str]] = []
    for it in layout["items"]:
        sx, sy, sz = it["size"]
        size_s = f"{sx:.2f}x{sy:.2f}x{sz:.2f}"
        mats_s = ", ".join(it.get("materials") or []) or "-"
        rows.append((
            str(it["name"]),
            size_s,
            str(it["tris"]),
            f"{float(it['tris_per_m']):.1f}",
            f"{float(it['min_z']):.3f}",
            mats_s,
        ))

    widths = [max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(len(headers))]
    align_right = (False, False, True, True, True, False)

    def _fmt_row(vals: tuple[str, ...]) -> str:
        cells = [
            vals[i].rjust(widths[i]) if align_right[i] else vals[i].ljust(widths[i])
            for i in range(len(vals))
        ]
        return "  ".join(cells).rstrip()

    lines = [_fmt_row(headers), "  ".join("-" * w for w in widths)]
    lines.extend(_fmt_row(r) for r in rows)
    grounded_k = sum(1 for it in layout["items"] if it["grounded"])
    total_n = len(layout["items"])
    mean_tpm = float(layout.get("mean_tris_per_m", 0.0))
    lines.append(
        f"summary: {total_n} asset{'s' if total_n != 1 else ''} | "
        f"mean={mean_tpm:.1f}/m | "
        f"tri_density_cv={layout['tri_density_cv']:.4f} | grounded: {grounded_k}/{total_n}"
    )
    return "\n".join(lines)


def render_lineup(
    inputs: list[Path],
    out_path: Path | None,
    *,
    size: int = 768,
    engine: str = "eevee",
    gap_frac: float = 0.25,
    cols: int = 4,
    front: str = "+y",
    title: str | None = None,
    render: bool = True,
    check_bounds: bool = True,
    blender: str | None = None,
) -> dict:
    """Inspect, lay out at 1:1 relative scale, and optionally render a 2x2 studio lineup sheet."""
    # (1) Validate all arguments up front.
    if not inputs:
        raise ValueError("inputs: at least one .glb file or build directory is required")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ValueError(f"size: must be > 0, got {size!r}")
    if float(gap_frac) < 0.0:
        raise ValueError(f"gap: must be >= 0.0, got {gap_frac!r}")
    if not isinstance(cols, int) or isinstance(cols, bool) or cols < 1:
        raise ValueError(f"cols: must be >= 1, got {cols!r}")
    norm_front = normalize_front(front)
    eng = str(engine).strip().lower()
    if eng not in _ALLOWED_ENGINES:
        raise ValueError(f"engine: unknown {engine!r}; allowed: {', '.join(_ALLOWED_ENGINES)}")
    if render and out_path is None:
        raise ValueError("--out is required unless --no-render is passed")

    # (2) Inspect and lay out all GLBs in pure Python.
    resolved = [resolve_asset_path(Path(p)) for p in inputs]
    inspected = [inspect_glb(p) for p in resolved]
    layout = compute_lineup_layout(inspected, gap_frac=gap_frac, cols=cols, front=norm_front)

    # (3) Stats-only mode.
    if not render:
        return {"layout": layout, "out": None}

    # (4) Pre-flight Pillow check BEFORE locating or launching Blender.
    try:
        from PIL import Image, ImageDraw  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("Pillow is required for lineup sheets; install with: pip install pillow") from exc

    # (5) Resolve Blender and run headless lineup renderer in a temp work directory.
    exe = blender_run.find(blender)
    assert out_path is not None
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix=".lineup_tmp_", dir=dest.parent))
    try:
        views = lineup_views(norm_front)
        job_data = {
            "assets": [
                {"name": it["name"], "path": it["path"], "offset": it["offset"]}
                for it in layout["items"]
            ],
            "bounds_min": layout["bounds_min"],
            "bounds_max": layout["bounds_max"],
            "out_dir": str(work_dir),
            "size": size,
            "engine": eng,
            "views": views,
        }
        job_json = work_dir / "job.json"
        job_json.write_text(json.dumps(job_data, indent=1), encoding="utf-8")

        proc = blender_run.run(exe, LINEUP_JOB, [str(job_json)])
        if proc.returncode != 0:
            tail = (proc.stdout or "").strip()[-600:]
            raise RuntimeError(f"Blender lineup render failed (exit {proc.returncode}): {tail}")

        res_path = work_dir / "result.json"
        if not res_path.is_file():
            raise RuntimeError("Blender lineup render did not write result.json")
        res = json.loads(res_path.read_text(encoding="utf-8"))
        if res.get("ok") is not True:
            err = str(res.get("error") or "unknown Blender lineup error").strip()[-600:]
            raise RuntimeError(f"Blender lineup render failed: {err}")

        if check_bounds:
            actual_bounds = res.get("actual_bounds") or {}
            for it in layout["items"]:
                aname = it["name"]
                ab = actual_bounds.get(aname)
                if not ab or "bounds_min" not in ab or "bounds_max" not in ab:
                    raise RuntimeError(
                        f"lineup bounds check failed: missing actual_bounds for {aname!r} "
                        "(pass --allow-bounds-drift to skip)"
                    )
                alo = ab["bounds_min"]
                ahi = ab["bounds_max"]
                min_z = float(alo[2])
                if abs(min_z) > 0.02:
                    raise RuntimeError(
                        f"lineup bounds drift for {aname!r}: min_z={min_z:.4f} m deviates from 0.0 by > 0.02 m "
                        "(pass --allow-bounds-drift to allow)"
                    )
                cx = (float(alo[0]) + float(ahi[0])) * 0.5
                cy = (float(alo[1]) + float(ahi[1])) * 0.5
                tx, ty = float(it["slot_center"][0]), float(it["slot_center"][1])
                xy_err = math.hypot(cx - tx, cy - ty)
                if xy_err > 0.02:
                    raise RuntimeError(
                        f"lineup bounds drift for {aname!r}: XY centre ({cx:.4f}, {cy:.4f}) deviates from "
                        f"slot_center ({tx:.4f}, {ty:.4f}) by {xy_err:.4f} m (> 0.02 m; pass --allow-bounds-drift to allow)"
                    )

        items = layout["items"]
        sheet_title = (
            title
            if title is not None
            else (f"Lineup: {items[0]['name']}" if len(items) == 1 else f"Lineup ({len(items)} assets)")
        )
        sheet.compose_lineup(work_dir, dest, title=sheet_title, subtitle=_lineup_subtitle(layout))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    return {"layout": layout, "out": str(dest)}


def _classify_diff_input(p: Path) -> str:
    if p.is_dir():
        return "dir"
    if p.is_file():
        suf = p.suffix.lower()
        if suf in IMAGE_SUFFIXES:
            return "image"
        if suf == ".glb":
            return "glb"
    return "other"


def _compare_image_pair(before_path: Path, after_path: Path) -> dict:
    from PIL import Image, ImageChops, ImageStat

    with Image.open(before_path) as b_raw, Image.open(after_path) as a_raw:
        b_rgba = b_raw.convert("RGBA")
        b_has_alpha = ("A" in b_raw.getbands() or "transparency" in b_raw.info) and (
            b_rgba.getchannel("A").getextrema()[0] < 255
        )
        a_rgba = a_raw.convert("RGBA")
        a_has_alpha = ("A" in a_raw.getbands() or "transparency" in a_raw.info) and (
            a_rgba.getchannel("A").getextrema()[0] < 255
        )

        b_rgb = b_raw.convert("RGB")
        before_corner = b_rgb.getpixel((0, 0))

        if a_raw.size != b_rgb.size:
            a_rgb = sheet.fit_inside(a_raw, b_rgb.size, bg=before_corner)
            if a_has_alpha:
                tw, th = b_rgb.size
                scale = min(tw / max(a_raw.width, 1), th / max(a_raw.height, 1))
                new_w = max(1, min(tw, round(a_raw.width * scale)))
                new_h = max(1, min(th, round(a_raw.height * scale)))
                a_ch = a_rgba.getchannel("A")
                a_ch_fit = a_ch if (new_w, new_h) == a_ch.size else a_ch.resize((new_w, new_h), Image.Resampling.LANCZOS)
                a_alpha_ch = Image.new("L", (tw, th), 0)
                a_alpha_ch.paste(a_ch_fit, ((tw - new_w) // 2, (th - new_h) // 2))
            else:
                a_alpha_ch = None
        else:
            a_rgb = a_raw.convert("RGB")
            a_alpha_ch = a_rgba.getchannel("A") if a_has_alpha else None

        n_px = b_rgb.width * b_rgb.height
        diff_im = ImageChops.difference(b_rgb, a_rgb)
        rgb_l1 = round(sum(ImageStat.Stat(diff_im).sum) / (3.0 * 255.0 * n_px), 4) if n_px > 0 else 0.0

        def _fg_mask(rgb_im, alpha_ch, corner):
            if alpha_ch is not None:
                return alpha_ch.point(lambda v: 255 if v > 127 else 0)
            bg = Image.new("RGB", rgb_im.size, corner)
            r, g, b = ImageChops.difference(rgb_im, bg).split()
            max_c = ImageChops.lighter(ImageChops.lighter(r, g), b)
            return max_c.point(lambda v: 255 if v > 15 else 0)

        b_mask = _fg_mask(b_rgb, b_rgba.getchannel("A") if b_has_alpha else None, before_corner)
        a_mask = _fg_mask(a_rgb, a_alpha_ch, a_rgb.getpixel((0, 0)))

        inter = ImageChops.darker(b_mask, a_mask).histogram()[255]
        union = ImageChops.lighter(b_mask, a_mask).histogram()[255]
        mask_iou = 1.0 if union == 0 else round(inter / union, 4)

    return {"rgb_l1": rgb_l1, "mask_iou": mask_iou}


def diff_assets(
    before: Path,
    after: Path,
    out_path: Path | None = None,
    blend: float = 0.5,
    *,
    engine: str = "eevee",
    size: int = 512,
    front: str = "+y",
    blender: str | None = None,
) -> dict:
    """Compare two build directories, `.glb` files, or render images quantitatively and visually."""
    if not (0.0 <= float(blend) <= 1.0):
        raise ValueError(f"blend: must be between 0.0 and 1.0, got {blend!r}")
    eng = str(engine).strip().lower()
    if eng not in _ALLOWED_ENGINES:
        raise ValueError(f"engine: unknown {engine!r}; allowed: {', '.join(_ALLOWED_ENGINES)}")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ValueError(f"size: must be > 0, got {size!r}")
    norm_front = normalize_front(front)

    p_before = Path(before)
    p_after = Path(after)
    if not p_before.exists():
        raise FileNotFoundError(f"before path not found: {p_before}")
    if not p_after.exists():
        raise FileNotFoundError(f"after path not found: {p_after}")

    kb = _classify_diff_input(p_before)
    ka = _classify_diff_input(p_after)
    allowed_pairs = {("dir", "dir"), ("glb", "glb"), ("image", "image"), ("dir", "glb"), ("glb", "dir")}
    if (kb, ka) not in allowed_pairs:
        raise ValueError(
            f"incompatible diff inputs ({p_before.name} [{kb}] vs {p_after.name} [{ka}]); "
            "allowed pairs: (dir, dir), (.glb, .glb), (image, image), (dir, .glb), or (.glb, dir)"
        )

    metrics: dict | None = None
    glb_b: Path | None = None
    glb_a: Path | None = None
    st_b: dict | None = None
    st_a: dict | None = None
    if (kb, ka) != ("image", "image"):
        glb_b = resolve_asset_path(p_before)
        glb_a = resolve_asset_path(p_after)
        st_b = inspect_glb(glb_b)
        st_a = inspect_glb(glb_a)
        changed = hashlib.sha256(glb_b.read_bytes()).digest() != hashlib.sha256(glb_a.read_bytes()).digest()
        mats_b = set(st_b["materials"])
        mats_a = set(st_a["materials"])
        metrics = {
            "tris_before": st_b["tris"],
            "tris_after": st_a["tris"],
            "tris_delta": st_a["tris"] - st_b["tris"],
            "size_before": st_b["size"],
            "size_after": st_a["size"],
            "tris_per_m_before": st_b["tris_per_m"],
            "tris_per_m_after": st_a["tris_per_m"],
            "materials_added": sorted(mats_a - mats_b),
            "materials_removed": sorted(mats_b - mats_a),
            "glb_changed": changed,
            "mesh_hash_changed": changed,
            "hash_source": "glb",
        }

    image_pairs: list[tuple[str, Path, Path]] = []
    if (kb, ka) == ("image", "image"):
        image_pairs = [("image", p_before, p_after)]
    elif (kb, ka) == ("dir", "dir"):
        for vname in _BUILD_DIFF_VIEWS:
            pb = p_before / "renders" / f"{vname}.png"
            pa = p_after / "renders" / f"{vname}.png"
            if pb.is_file() and pa.is_file():
                image_pairs.append((vname, pb, pa))

    views: dict[str, dict] = {}
    written_out: str | None = None
    pillow_missing = False

    if out_path is not None and not image_pairs and (kb, ka) != ("image", "image"):
        try:
            from PIL import Image, ImageDraw  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("Pillow is required for image diff/sheets; install with: pip install pillow") from exc

        exe = blender_run.find(blender)
        assert glb_b is not None and glb_a is not None and st_b is not None and st_a is not None
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        work_dir = Path(tempfile.mkdtemp(prefix=".diff_tmp_", dir=dest.parent))
        try:
            framing = compute_diff_framing(st_b, st_a)
            render_views = diff_views(norm_front)
            job_data = {
                "mode": "diff",
                "out_dir": str(work_dir),
                "assets": [
                    {"name": "before", "path": str(glb_b.resolve()), "offset": framing["before_offset"]},
                    {"name": "after", "path": str(glb_a.resolve()), "offset": framing["after_offset"]},
                ],
                "bounds_min": framing["bounds_min"],
                "bounds_max": framing["bounds_max"],
                "views": render_views,
                "size": size,
                "engine": eng,
            }
            job_json = work_dir / "job.json"
            job_json.write_text(json.dumps(job_data, indent=1), encoding="utf-8")

            proc = blender_run.run(exe, LINEUP_JOB, [str(job_json)])
            if proc.returncode != 0:
                tail = (proc.stdout or "").strip()[-600:]
                raise RuntimeError(f"Blender diff render failed (exit {proc.returncode}): {tail}")

            res_path = work_dir / "result.json"
            if not res_path.is_file():
                raise RuntimeError("Blender diff render did not write result.json")
            res = json.loads(res_path.read_text(encoding="utf-8"))
            if res.get("ok") is not True:
                err = str(res.get("error") or "unknown Blender diff error").strip()[-600:]
                raise RuntimeError(f"Blender diff render failed: {err}")

            image_pairs = [
                (v["name"], work_dir / f"before_{v['name']}.png", work_dir / f"after_{v['name']}.png")
                for v in render_views
            ]
            for vname, pb, pa in image_pairs:
                if not pb.is_file() or not pa.is_file():
                    raise RuntimeError(f"Blender diff render missing view {vname!r} PNG(s)")
            for vname, pb, pa in image_pairs:
                views[vname] = _compare_image_pair(pb, pa)
            written_out = str(sheet.compose_diff(image_pairs, dest, blend=float(blend)))
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
    elif image_pairs:
        try:
            from PIL import Image  # noqa: F401
        except ImportError as exc:
            if (kb, ka) == ("image", "image") or out_path is not None:
                raise RuntimeError("Pillow is required for image diff/sheets; install with: pip install pillow") from exc
            pillow_missing = True
        else:
            for vname, pb, pa in image_pairs:
                views[vname] = _compare_image_pair(pb, pa)
            if out_path is not None:
                dest = sheet.compose_diff(image_pairs, Path(out_path), blend=float(blend))
                written_out = str(dest)

    return {
        "metrics": metrics,
        "views": views,
        "out": written_out,
        "pillow_missing": pillow_missing,
    }


def format_diff_summary(diff: dict) -> str:
    """Format a compact plain-text summary of `diff_assets()` output."""
    lines: list[str] = []
    m = diff.get("metrics")
    if m is not None:
        sb = "x".join(f"{v:.2f}" for v in m["size_before"])
        sa = "x".join(f"{v:.2f}" for v in m["size_after"])
        lines.append(
            f"tris: {m['tris_before']} -> {m['tris_after']} ({m['tris_delta']:+d}) | "
            f"tris/m: {m['tris_per_m_before']:.1f} -> {m['tris_per_m_after']:.1f}"
        )
        lines.append(f"size: {sb} -> {sa} m | glb_changed={m['glb_changed']} ({m['hash_source']})")
        if m["materials_added"] or m["materials_removed"]:
            added = ", ".join(m["materials_added"]) or "-"
            removed = ", ".join(m["materials_removed"]) or "-"
            lines.append(f"materials: +{added} | -{removed}")
    for vname, stats in (diff.get("views") or {}).items():
        lines.append(f"view {vname}: rgb_l1={stats['rgb_l1']:.4f}, mask_iou={stats['mask_iou']:.4f}")
    if diff.get("pillow_missing"):
        lines.append("note: visual render metrics skipped (Pillow not installed; install with: pip install pillow)")
    if diff.get("out"):
        lines.append(f"wrote diff sheet: {diff['out']}")
    return "\n".join(lines)
