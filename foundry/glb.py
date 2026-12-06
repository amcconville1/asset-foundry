"""Pure-Python binary glTF 2.0 (`.glb`) writer for fast `--export-only` builds.

Uses the Python standard library only (`PIL.Image` is imported lazily only when a
material references a grayscale `roughness_map` PNG that must be repacked into
glTF's `metallicRoughnessTexture` G/B channels).
"""

from __future__ import annotations

import io
import json
import math
import struct
from collections.abc import Iterable
from pathlib import Path

from . import geom, vec
from .profile import DEFAULT_TINTS
from .recipe import Assembly
from .vec import Frame, Vec

GLB_MAGIC = 0x46546C67  # b"glTF"
GLB_VERSION = 2
JSON_CHUNK = 0x4E4F534A  # b"JSON"
BIN_CHUNK = 0x004E4942  # b"BIN\0"

COMPONENT_UNSIGNED_SHORT = 5123
COMPONENT_UNSIGNED_INT = 5125
COMPONENT_FLOAT = 5126
TARGET_ARRAY_BUFFER = 34962
TARGET_ELEMENT_ARRAY_BUFFER = 34963

# M_yup maps Z-up (x, y, z) -> glTF Y-up (x, z, -y); det = +1 (preserves CCW winding).
_M_YUP = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0))
_M_YUP_T = ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0))


def _clean(v: float) -> float:
    return 0.0 if abs(v) < 1e-38 else float(v)


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _zup_to_yup(v: Vec) -> tuple[float, float, float]:
    return (_clean(v[0]), _clean(v[2]), _clean(-v[1]))


def _norm_or(v: Vec, fallback: Vec) -> Vec:
    n = vec.length(v)
    if n < 1e-12:
        return fallback
    return vec.scale(v, 1.0 / n)


def _mat3_mul(a: tuple[Vec, Vec, Vec], b: tuple[Vec, Vec, Vec]) -> tuple[Vec, Vec, Vec]:
    return tuple(
        tuple(sum(a[r][k] * b[k][c] for k in range(3)) for c in range(3))
        for r in range(3)
    )  # type: ignore[return-value]


def _mat3_to_quat(r: tuple[Vec, Vec, Vec]) -> list[float]:
    """Convert a 3x3 rotation matrix to unit quaternion [x, y, z, w] with w >= 0."""
    tr = r[0][0] + r[1][1] + r[2][2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2][1] - r[1][2]) / s
        y = (r[0][2] - r[2][0]) / s
        z = (r[1][0] - r[0][1]) / s
    elif r[0][0] > r[1][1] and r[0][0] > r[2][2]:
        s = math.sqrt(1.0 + r[0][0] - r[1][1] - r[2][2]) * 2.0
        w = (r[2][1] - r[1][2]) / s
        x = 0.25 * s
        y = (r[0][1] + r[1][0]) / s
        z = (r[0][2] + r[2][0]) / s
    elif r[1][1] > r[2][2]:
        s = math.sqrt(1.0 + r[1][1] - r[0][0] - r[2][2]) * 2.0
        w = (r[0][2] - r[2][0]) / s
        x = (r[0][1] + r[1][0]) / s
        y = 0.25 * s
        z = (r[1][2] + r[2][1]) / s
    else:
        s = math.sqrt(1.0 + r[2][2] - r[0][0] - r[1][1]) * 2.0
        w = (r[1][0] - r[0][1]) / s
        x = (r[0][2] + r[2][0]) / s
        y = (r[1][2] + r[2][1]) / s
        z = 0.25 * s

    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    x, y, z, w = x / n, y / n, z / n, w / n
    if w < 0.0:
        x, y, z, w = -x, -y, -z, -w
    return [_clean(x), _clean(y), _clean(z), _clean(w)]


def _socket_yup_transform(frame: Frame) -> tuple[list[float], list[float]]:
    """Convert a Z-up Frame to glTF Y-up (translation, quaternion [x, y, z, w])."""
    tr = [_clean(frame.origin[0]), _clean(frame.origin[2]), _clean(-frame.origin[1])]
    z = _norm_or(frame.z, (0.0, 0.0, 1.0))
    x_proj = vec.sub(frame.x, vec.scale(z, vec.dot(frame.x, z)))
    if vec.length(x_proj) < 1e-12:
        hint = (0.0, 1.0, 0.0) if abs(z[1]) < 0.9 else (0.0, 0.0, 1.0)
        x = _norm_or(vec.sub(hint, vec.scale(z, vec.dot(hint, z))), (1.0, 0.0, 0.0))
    else:
        x = vec.norm(x_proj)
    y = vec.cross(z, x)
    r_zup = ((x[0], y[0], z[0]), (x[1], y[1], z[1]), (x[2], y[2], z[2]))
    r_gltf = _mat3_mul(_mat3_mul(_M_YUP, r_zup), _M_YUP_T)
    return tr, _mat3_to_quat(r_gltf)


def _compute_corner_normals(
    mesh: geom.Mesh,
    smooth: bool,
    smooth_angle: float | None,
) -> list[tuple[Vec, Vec, Vec]]:
    """Compute per-face-corner Z-up unit normals (flat, smooth, or sharp-by-angle)."""
    verts = mesh.verts
    faces = mesh.faces
    face_raw: list[Vec] = []
    face_unit: list[Vec] = []
    for a, b, c in faces:
        pa, pb, pc = verts[a], verts[b], verts[c]
        raw = vec.cross(vec.sub(pb, pa), vec.sub(pc, pa))
        face_raw.append(raw)
        face_unit.append(_norm_or(raw, (0.0, 0.0, 1.0)))

    if smooth_angle is not None:
        max_angle = math.radians(_clamp(float(smooth_angle), 0.0, 180.0)) + 1e-9
        vert_faces: list[list[int]] = [[] for _ in range(len(verts))]
        edge_faces: dict[tuple[int, int], list[int]] = {}
        for fi, (a, b, c) in enumerate(faces):
            vert_faces[a].append(fi)
            vert_faces[b].append(fi)
            vert_faces[c].append(fi)
            for u, v in ((a, b), (b, c), (c, a)):
                key = (u, v) if u < v else (v, u)
                edge_faces.setdefault(key, []).append(fi)

        out = [[n, n, n] for n in face_unit]
        for vi, fs in enumerate(vert_faces):
            k = len(fs)
            if k <= 1:
                continue
            pos_by_face = {f: idx for idx, f in enumerate(fs)}
            visited = [False] * k
            for start in range(k):
                if visited[start]:
                    continue
                visited[start] = True
                comp = [start]
                head = 0
                while head < len(comp):
                    f_cur = fs[comp[head]]
                    head += 1
                    for other_v in faces[f_cur]:
                        if other_v == vi:
                            continue
                        ekey = (vi, other_v) if vi < other_v else (other_v, vi)
                        adj = edge_faces.get(ekey)
                        if adj is None or len(adj) != 2:
                            continue
                        f_nbr = adj[1] if adj[0] == f_cur else adj[0]
                        nbr_pos = pos_by_face.get(f_nbr)
                        if nbr_pos is None or visited[nbr_pos]:
                            continue
                        cos_a = _clamp(vec.dot(face_unit[f_cur], face_unit[f_nbr]), -1.0, 1.0)
                        if math.acos(cos_a) <= max_angle:
                            visited[nbr_pos] = True
                            comp.append(nbr_pos)
                sx = sy = sz = 0.0
                for pos in comp:
                    rx, ry, rz = face_raw[fs[pos]]
                    sx += rx
                    sy += ry
                    sz += rz
                n_len = math.sqrt(sx * sx + sy * sy + sz * sz)
                shared_nrm = (sx / n_len, sy / n_len, sz / n_len) if n_len >= 1e-12 else None
                for pos in comp:
                    fi = fs[pos]
                    nrm = shared_nrm if shared_nrm is not None else face_unit[fi]
                    a, b, c = faces[fi]
                    if a == vi:
                        out[fi][0] = nrm
                    if b == vi:
                        out[fi][1] = nrm
                    if c == vi:
                        out[fi][2] = nrm
        return [(c0, c1, c2) for c0, c1, c2 in out]

    if smooth:
        sx = [0.0] * len(verts)
        sy = [0.0] * len(verts)
        sz = [0.0] * len(verts)
        for fi, (a, b, c) in enumerate(faces):
            rx, ry, rz = face_raw[fi]
            sx[a] += rx
            sy[a] += ry
            sz[a] += rz
            sx[b] += rx
            sy[b] += ry
            sz[b] += rz
            sx[c] += rx
            sy[c] += ry
            sz[c] += rz
        vert_nrm: list[Vec | None] = []
        for i in range(len(verts)):
            n_len = math.sqrt(sx[i] * sx[i] + sy[i] * sy[i] + sz[i] * sz[i])
            vert_nrm.append((sx[i] / n_len, sy[i] / n_len, sz[i] / n_len) if n_len >= 1e-12 else None)
        return [
            (
                vert_nrm[a] if vert_nrm[a] is not None else face_unit[fi],
                vert_nrm[b] if vert_nrm[b] is not None else face_unit[fi],
                vert_nrm[c] if vert_nrm[c] is not None else face_unit[fi],
            )
            for fi, (a, b, c) in enumerate(faces)
        ]

    return [(n, n, n) for n in face_unit]


def _compute_face_uvs(mesh: geom.Mesh) -> list[list[tuple[float, float]]]:
    if mesh.uvs is not None and len(mesh.uvs) == len(mesh.verts):
        fallback = geom.box_uvs(mesh) if any(u is None for u in mesh.uvs) else None
        out: list[list[tuple[float, float]]] = []
        for fi, (a, b, c) in enumerate(mesh.faces):
            ua, ub, uc = mesh.uvs[a], mesh.uvs[b], mesh.uvs[c]
            if ua is not None and ub is not None and uc is not None:
                out.append([ua, ub, uc])
            else:
                assert fallback is not None
                out.append(fallback[fi])
        return out
    return geom.box_uvs(mesh)


def _detect_image_mime(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def _repack_roughness_png(path: Path) -> bytes:
    """Repack a grayscale roughness image into glTF metallicRoughnessTexture PNG (R=0, G=roughness, B=255)."""
    from PIL import Image

    with Image.open(path) as img:
        gray = img.convert("L")
        zero = Image.new("L", gray.size, 0)
        full = Image.new("L", gray.size, 255)
        repacked = Image.merge("RGB", (zero, gray, full))
        buf = io.BytesIO()
        repacked.save(buf, format="PNG")
        return buf.getvalue()


class _BinBuilder:
    def __init__(self) -> None:
        self.data = bytearray()
        self.buffer_views: list[dict] = []
        self.accessors: list[dict] = []

    def align4(self) -> None:
        rem = len(self.data) & 3
        if rem:
            self.data.extend(b"\x00" * (4 - rem))

    def push_buffer_view(self, raw: bytes, target: int | None = None) -> int:
        self.align4()
        offset = len(self.data)
        self.data.extend(raw)
        bv: dict = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        idx = len(self.buffer_views)
        self.buffer_views.append(bv)
        return idx

    def push_vec_accessor(
        self,
        raw: bytes,
        count: int,
        vec_type: str,
        *,
        with_bounds: bool = False,
    ) -> int:
        bv = self.push_buffer_view(raw, TARGET_ARRAY_BUFFER)
        acc: dict = {
            "bufferView": bv,
            "componentType": COMPONENT_FLOAT,
            "count": count,
            "type": vec_type,
        }
        if with_bounds and count > 0:
            it = struct.iter_unpack("<3f", raw)
            x0, y0, z0 = next(it)
            lo_x = hi_x = x0
            lo_y = hi_y = y0
            lo_z = hi_z = z0
            for x, y, z in it:
                if x < lo_x:
                    lo_x = x
                elif x > hi_x:
                    hi_x = x
                if y < lo_y:
                    lo_y = y
                elif y > hi_y:
                    hi_y = y
                if z < lo_z:
                    lo_z = z
                elif z > hi_z:
                    hi_z = z
            acc["min"] = [_clean(lo_x), _clean(lo_y), _clean(lo_z)]
            acc["max"] = [_clean(hi_x), _clean(hi_y), _clean(hi_z)]
        idx = len(self.accessors)
        self.accessors.append(acc)
        return idx

    def push_indices(self, indices: list[int], vert_count: int) -> int:
        # glTF 2.0 reserves 65535 (0xFFFF) as primitive restart for UNSIGNED_SHORT.
        use_u16 = vert_count < 65535
        fmt = f"<{len(indices)}H" if use_u16 else f"<{len(indices)}I"
        raw = struct.pack(fmt, *indices)
        bv = self.push_buffer_view(raw, TARGET_ELEMENT_ARRAY_BUFFER)
        idx = len(self.accessors)
        self.accessors.append({
            "bufferView": bv,
            "componentType": COMPONENT_UNSIGNED_SHORT if use_u16 else COMPONENT_UNSIGNED_INT,
            "count": len(indices),
            "type": "SCALAR",
        })
        return idx


class _TextureStore:
    def __init__(self) -> None:
        self.images: list[dict] = []
        self.textures: list[dict] = []
        self._cache: dict[tuple[str, bool], int] = {}

    def embed_raw(self, path_str: str | None, bin_builder: _BinBuilder) -> int | None:
        if not path_str:
            return None
        path = Path(path_str)
        if not path.is_file():
            return None
        key = (str(path.resolve()), False)
        if key in self._cache:
            return self._cache[key]
        raw = path.read_bytes()
        bv = bin_builder.push_buffer_view(raw)
        img_idx = len(self.images)
        self.images.append({"bufferView": bv, "mimeType": _detect_image_mime(raw), "name": path.name})
        tex_idx = len(self.textures)
        self.textures.append({"sampler": 0, "source": img_idx})
        self._cache[key] = tex_idx
        return tex_idx

    def embed_roughness(self, path_str: str | None, bin_builder: _BinBuilder) -> int | None:
        if not path_str:
            return None
        path = Path(path_str)
        if not path.is_file():
            return None
        key = (str(path.resolve()), True)
        if key in self._cache:
            return self._cache[key]
        raw = _repack_roughness_png(path)
        bv = bin_builder.push_buffer_view(raw)
        img_idx = len(self.images)
        self.images.append({"bufferView": bv, "mimeType": "image/png", "name": f"{path.name}#metallicRoughness"})
        tex_idx = len(self.textures)
        self.textures.append({"sampler": 0, "source": img_idx})
        self._cache[key] = tex_idx
        return tex_idx


def _build_material(
    region: str,
    tints: dict[str, list[float]],
    spec: dict | None,
    bin_builder: _BinBuilder,
    tex_store: _TextureStore,
    extensions_used: set[str],
) -> dict:
    tint = tints.get(region, [0.6, 0.6, 0.6])
    base_tex_idx = tex_store.embed_raw(spec.get("texture"), bin_builder) if spec else None
    normal_tex_idx = tex_store.embed_raw(spec.get("normal_map"), bin_builder) if spec else None
    mr_tex_idx = tex_store.embed_roughness(spec.get("roughness_map"), bin_builder) if spec else None

    if base_tex_idx is not None:
        base_rgb = (spec.get("tint") if spec else None) or [1.0, 1.0, 1.0]
    else:
        base_rgb = ((spec.get("base") or spec.get("tint")) if spec else None) or tint

    alpha = _clamp(float(spec.get("alpha", 1.0))) if spec is not None else 1.0

    if spec is not None:
        metallic = _clamp(float(spec.get("metallic", 0.0)))
        if spec.get("roughness") is not None:
            roughness = float(spec["roughness"])
        elif "rough_min" in spec or "rough_max" in spec:
            roughness = 0.5 * (float(spec.get("rough_min", 0.4)) + float(spec.get("rough_max", 0.7)))
        else:
            roughness = 0.34 if metallic > 0.5 else 0.72
        roughness = _clamp(roughness)
    else:
        is_metal = region in ("metal", "trim")
        metallic = 0.68 if is_metal else 0.0
        roughness = 0.34 if is_metal else 0.72

    if mr_tex_idx is not None:
        roughness = 1.0

    pbr: dict = {
        "baseColorFactor": [float(base_rgb[0]), float(base_rgb[1]), float(base_rgb[2]), alpha],
        "metallicFactor": metallic,
        "roughnessFactor": roughness,
    }
    if base_tex_idx is not None:
        pbr["baseColorTexture"] = {"index": base_tex_idx}
    if mr_tex_idx is not None:
        pbr["metallicRoughnessTexture"] = {"index": mr_tex_idx}

    mat: dict = {"name": region, "pbrMetallicRoughness": pbr}
    if normal_tex_idx is not None:
        mat["normalTexture"] = {"index": normal_tex_idx}

    if spec is not None:
        mat_exts: dict = {}
        if spec.get("emission") is not None:
            em = spec["emission"]
            strength = max(0.0, float(spec.get("emission_strength", 1.0)))
            if strength > 1.0:
                extensions_used.add("KHR_materials_emissive_strength")
                mat["emissiveFactor"] = [_clamp(float(em[0])), _clamp(float(em[1])), _clamp(float(em[2]))]
                mat_exts["KHR_materials_emissive_strength"] = {"emissiveStrength": strength}
            else:
                mat["emissiveFactor"] = [
                    _clamp(float(em[0]) * strength),
                    _clamp(float(em[1]) * strength),
                    _clamp(float(em[2]) * strength),
                ]
        if spec.get("coat_weight") is not None:
            coat = _clamp(float(spec["coat_weight"]))
            if coat > 0.0:
                extensions_used.add("KHR_materials_clearcoat")
                mat_exts["KHR_materials_clearcoat"] = {"clearcoatFactor": coat}
        if mat_exts:
            mat["extensions"] = mat_exts

        am = str(spec["alpha_mode"]).upper() if spec.get("alpha_mode") is not None else None
        if am == "MASK":
            mat["alphaMode"] = "MASK"
            mat["alphaCutoff"] = _clamp(float(spec.get("alpha_cutoff", 0.5)))
        elif am == "BLEND":
            mat["alphaMode"] = "BLEND"
        elif am == "OPAQUE":
            mat["alphaMode"] = "BLEND" if alpha < 0.999 else "OPAQUE"
        elif alpha < 0.999:
            mat["alphaMode"] = "BLEND"

        if spec.get("double_sided"):
            mat["doubleSided"] = True

    return mat


def write_glb(
    asm: Assembly,
    region_tints: dict[str, list[float]] | None = None,
    region_materials: dict[str, dict] | None = None,
    user_region_materials: Iterable[str] | None = None,
    smooth: bool = False,
    smooth_angle: float | None = None,
) -> bytes:
    """Serialize an assembled `Assembly` into a binary glTF 2.0 (`.glb`) payload.

    When `user_region_materials` is provided (even if empty), `region_materials` is
    honored only for regions in that set — matching `foundry/blender_side/job.py`
    plain-export parity. When `user_region_materials` is `None`, all keys present in
    `region_materials` are honored.
    """
    mesh = asm.mesh
    if not mesh.verts or not mesh.faces:
        raise ValueError("cannot export empty mesh to GLB")
    if len(mesh.regions) != len(mesh.faces):
        raise ValueError(f"regions length ({len(mesh.regions)}) != faces length ({len(mesh.faces)})")
    n_verts = len(mesh.verts)
    for fi, (a, b, c) in enumerate(mesh.faces):
        if not (0 <= a < n_verts and 0 <= b < n_verts and 0 <= c < n_verts):
            raise ValueError(f"face {fi} references out-of-range vertex index")

    tints = DEFAULT_TINTS if region_tints is None else region_tints
    rm = region_materials or {}
    user_set = set(user_region_materials) if user_region_materials is not None else None

    has_colors = mesh.colors is not None and len(mesh.colors) == n_verts
    corner_normals = _compute_corner_normals(mesh, bool(smooth), smooth_angle)
    face_uvs = _compute_face_uvs(mesh)

    region_faces: dict[str, list[int]] = {}
    for fi, reg in enumerate(mesh.regions):
        region_faces.setdefault(reg, []).append(fi)
    ordered_regions = sorted(region_faces)

    bin_builder = _BinBuilder()
    tex_store = _TextureStore()
    materials_json: list[dict] = []
    primitives_json: list[dict] = []
    extensions_used: set[str] = set()

    pack_vec3 = struct.Struct("<3f").pack
    pack_vec2 = struct.Struct("<2f").pack
    pack_vec4 = struct.Struct("<4f").pack
    verts = mesh.verts
    faces = mesh.faces
    mesh_colors = mesh.colors

    for mat_idx, region in enumerate(ordered_regions):
        spec = (rm.get(region) if region in user_set else None) if user_set is not None else rm.get(region)
        materials_json.append(_build_material(region, tints, spec, bin_builder, tex_store, extensions_used))

        uv_scale = spec.get("uv_scale") if spec else None
        sx, sy = (float(uv_scale[0]), float(uv_scale[1])) if uv_scale else (1.0, 1.0)

        pos_chunks: list[bytes] = []
        nrm_chunks: list[bytes] = []
        uv_chunks: list[bytes] = []
        col_chunks: list[bytes] = []
        indices: list[int] = []
        vert_map: dict[bytes, int] = {}

        for fi in region_faces[region]:
            face = faces[fi]
            f_nrms = corner_normals[fi]
            f_uvs = face_uvs[fi]
            for ci in range(3):
                vi = face[ci]
                px, py, pz = _zup_to_yup(verts[vi])
                nx, ny, nz = _zup_to_yup(f_nrms[ci])
                nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
                if nlen > 1e-6:
                    nx, ny, nz = _clean(nx / nlen), _clean(ny / nlen), _clean(nz / nlen)
                else:
                    nx, ny, nz = 0.0, 1.0, 0.0
                u_raw, v_raw = f_uvs[ci]
                u = _clean(u_raw * sx)
                v = _clean(1.0 - v_raw * sy)

                p_b = pack_vec3(px, py, pz)
                n_b = pack_vec3(nx, ny, nz)
                u_b = pack_vec2(u, v)
                if has_colors:
                    c = mesh_colors[vi]  # type: ignore[index]
                    c_b = pack_vec4(
                        _clean(c[0]),
                        _clean(c[1]),
                        _clean(c[2]),
                        _clean(c[3]) if len(c) >= 4 else 1.0,
                    )
                    key = p_b + n_b + u_b + c_b
                else:
                    c_b = b""
                    key = p_b + n_b + u_b

                out_idx = vert_map.get(key)
                if out_idx is None:
                    out_idx = len(pos_chunks)
                    vert_map[key] = out_idx
                    pos_chunks.append(p_b)
                    nrm_chunks.append(n_b)
                    uv_chunks.append(u_b)
                    if has_colors:
                        col_chunks.append(c_b)
                indices.append(out_idx)

        vert_count = len(pos_chunks)
        pos_acc = bin_builder.push_vec_accessor(b"".join(pos_chunks), vert_count, "VEC3", with_bounds=True)
        nrm_acc = bin_builder.push_vec_accessor(b"".join(nrm_chunks), vert_count, "VEC3")
        uv_acc = bin_builder.push_vec_accessor(b"".join(uv_chunks), vert_count, "VEC2")
        attrs: dict[str, int] = {"POSITION": pos_acc, "NORMAL": nrm_acc, "TEXCOORD_0": uv_acc}
        if has_colors:
            attrs["COLOR_0"] = bin_builder.push_vec_accessor(b"".join(col_chunks), vert_count, "VEC4")
        idx_acc = bin_builder.push_indices(indices, vert_count)

        primitives_json.append({
            "attributes": attrs,
            "indices": idx_acc,
            "material": mat_idx,
            "mode": 4,
        })

    bin_builder.align4()

    root_node: dict = {"name": asm.name, "mesh": 0}
    nodes_json: list[dict] = [root_node]
    if asm.sockets:
        root_children: list[int] = []
        for sock_name, sock_frame in asm.sockets.items():
            tr, rot = _socket_yup_transform(sock_frame)
            root_children.append(len(nodes_json))
            nodes_json.append({
                "name": f"socket_{sock_name}",
                "translation": tr,
                "rotation": rot,
            })
        root_node["children"] = root_children

    doc: dict = {
        "asset": {"version": "2.0", "generator": "asset-foundry"},
    }
    if extensions_used:
        doc["extensionsUsed"] = sorted(extensions_used)
    doc.update({
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": nodes_json,
        "meshes": [{"name": asm.name, "primitives": primitives_json}],
        "materials": materials_json,
    })
    if tex_store.textures:
        doc["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]
        doc["images"] = tex_store.images
        doc["textures"] = tex_store.textures
    doc["buffers"] = [{"byteLength": len(bin_builder.data)}]
    doc["bufferViews"] = bin_builder.buffer_views
    doc["accessors"] = bin_builder.accessors

    json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_bytes) & 3)) & 3
    if json_pad:
        json_bytes += b" " * json_pad

    bin_bytes = bytes(bin_builder.data)
    total_len = 12 + 8 + len(json_bytes) + (8 + len(bin_bytes) if bin_bytes else 0)
    parts = [
        struct.pack("<III", GLB_MAGIC, GLB_VERSION, total_len),
        struct.pack("<II", len(json_bytes), JSON_CHUNK),
        json_bytes,
    ]
    if bin_bytes:
        parts.append(struct.pack("<II", len(bin_bytes), BIN_CHUNK))
        parts.append(bin_bytes)
    return b"".join(parts)


def export_glb(
    asm: Assembly,
    out_path: str | Path,
    region_tints: dict[str, list[float]] | None = None,
    region_materials: dict[str, dict] | None = None,
    user_region_materials: Iterable[str] | None = None,
    smooth: bool = False,
    smooth_angle: float | None = None,
) -> Path:
    """Write `asm` as a binary glTF 2.0 file at `out_path` and return the path."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = write_glb(
        asm,
        region_tints=region_tints,
        region_materials=region_materials,
        user_region_materials=user_region_materials,
        smooth=smooth,
        smooth_angle=smooth_angle,
    )
    path.write_bytes(data)
    return path
