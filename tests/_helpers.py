"""Shared test helpers for pure-Python and Blender integration tests."""

from __future__ import annotations

import ast
import functools
import json
import math
import re
import struct
from collections.abc import Sequence
from pathlib import Path

from foundry import blender_run, glb


def want_blender(run_flag: bool, markexpr: str) -> bool:
    """Return True when Blender tests are explicitly requested via flag or `-m`."""
    if run_flag:
        return True
    expr = (markexpr or "").strip()
    return bool(re.search(r"\bblender\b", expr)) and not bool(re.search(r"\bnot\s+blender\b", expr))


@functools.lru_cache(maxsize=1)
def has_blender() -> bool:
    """Return True if headless Blender can be located on this machine."""
    try:
        blender_run.find()
        return True
    except blender_run.BlenderMissing:
        return False


def parse_glb(data_or_path: bytes | Path) -> tuple[dict, bytes]:
    """Parse a GLB 2.0 byte buffer or file with strict header and chunk checks."""
    data = data_or_path.read_bytes() if isinstance(data_or_path, Path) else data_or_path
    assert len(data) >= 20
    magic, version, total_len = struct.unpack_from("<III", data, 0)
    assert magic == glb.GLB_MAGIC
    assert version == glb.GLB_VERSION
    assert total_len == len(data)

    json_len, json_type = struct.unpack_from("<II", data, 12)
    assert json_type == glb.JSON_CHUNK
    assert json_len % 4 == 0
    json_end = 20 + json_len
    doc = json.loads(data[20:json_end].decode("utf-8"))

    bin_bytes = b""
    if json_end < len(data):
        bin_len, bin_type = struct.unpack_from("<II", data, json_end)
        assert bin_type == glb.BIN_CHUNK
        assert bin_len % 4 == 0
        assert json_end + 8 + bin_len == len(data)
        bin_bytes = data[json_end + 8 : json_end + 8 + bin_len]

    return doc, bin_bytes


def read_glb_accessor(doc: dict, bin_bytes: bytes, acc_idx: int) -> list:
    """Read a glTF accessor from a GLB binary chunk, supporting stride and normalization."""
    acc = doc["accessors"][acc_idx]
    bv = doc["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc["count"]
    ctype = acc["componentType"]
    atype = acc["type"]
    fmt_char, csize = {5121: ("B", 1), 5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}[ctype]
    n_comp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[atype]
    elem_size = n_comp * csize
    stride = bv.get("byteStride") or elem_size
    assert offset % 4 == 0
    assert offset + count * stride <= len(bin_bytes)

    normalized = bool(acc.get("normalized"))
    scale = 255.0 if ctype == 5121 else (65535.0 if ctype == 5123 else 1.0)
    if stride == elem_size and not normalized:
        vals = struct.unpack_from(f"<{count * n_comp}{fmt_char}", bin_bytes, offset)
        if n_comp == 1:
            return list(vals)
        return [tuple(vals[i : i + n_comp]) for i in range(0, len(vals), n_comp)]

    out: list = []
    for i in range(count):
        vals = struct.unpack_from(f"<{n_comp}{fmt_char}", bin_bytes, offset + i * stride)
        if normalized:
            vals = tuple(v / scale for v in vals)
        out.append(vals[0] if n_comp == 1 else vals)
    return out


def pack_glb(doc: dict, bin_data: bytes | None = None) -> bytes:
    """Pack a glTF JSON dict and optional BIN chunk into a 4-byte-aligned GLB 2.0 buffer."""
    json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    jpad = (4 - (len(json_bytes) & 3)) & 3
    json_bytes += b" " * jpad

    parts: list[bytes] = []
    if bin_data is not None:
        bpad = (4 - (len(bin_data) & 3)) & 3
        bin_padded = bin_data + (b"\x00" * bpad)
        total = 12 + 8 + len(json_bytes) + 8 + len(bin_padded)
        parts.append(struct.pack("<III", glb.GLB_MAGIC, glb.GLB_VERSION, total))
        parts.append(struct.pack("<II", len(json_bytes), glb.JSON_CHUNK))
        parts.append(json_bytes)
        parts.append(struct.pack("<II", len(bin_padded), glb.BIN_CHUNK))
        parts.append(bin_padded)
    else:
        total = 12 + 8 + len(json_bytes)
        parts.append(struct.pack("<III", glb.GLB_MAGIC, glb.GLB_VERSION, total))
        parts.append(struct.pack("<II", len(json_bytes), glb.JSON_CHUNK))
        parts.append(json_bytes)
    return b"".join(parts)


def write_minimal_glb(path: Path, doc: dict, bin_data: bytes | None = None) -> Path:
    """Write a minimal packed GLB 2.0 file to `path` and return `path`."""
    path.write_bytes(pack_glb(doc, bin_data))
    return path


def camera_basis(
    direction: Sequence[float],
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Compute orthonormal `(right, true_up, forward_dir)` basis for a camera view vector."""
    dx, dy, dz = (float(direction[0]), float(direction[1]), float(direction[2]))
    n = math.sqrt(dx * dx + dy * dy + dz * dz)
    forward = (dx / n, dy / n, dz / n)
    up = (0.0, 1.0, 0.0) if abs(forward[2]) > 0.99 else (0.0, 0.0, 1.0)
    rx = forward[1] * up[2] - forward[2] * up[1]
    ry = forward[2] * up[0] - forward[0] * up[2]
    rz = forward[0] * up[1] - forward[1] * up[0]
    rn = math.sqrt(rx * rx + ry * ry + rz * rz)
    right = (rx / rn, ry / rn, rz / rn)
    ux = right[1] * forward[2] - right[2] * forward[1]
    uy = right[2] * forward[0] - right[0] * forward[2]
    uz = right[0] * forward[1] - right[1] * forward[0]
    un = math.sqrt(ux * ux + uy * uy + uz * uz)
    true_up = (ux / un, uy / un, uz / un)
    return right, true_up, forward


def exec_ast_defs(src_path: Path, names: set[str], extra_globals: dict | None = None) -> dict:
    """Extract and exec top-level assignments/functions from a Blender script without importing bpy."""
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(src_path))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(t in names for t in targets):
                selected.append(node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in names:
            selected.append(node)
    mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict = {"math": math}
    if extra_globals:
        ns.update(extra_globals)
    exec(compile(mod, str(src_path), "exec"), ns)
    return ns


def function_calls(src_path: Path, func_name: str) -> set[str]:
    """Return the set of function/method names called directly inside top-level `func_name`."""
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(src_path))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            called: set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Name):
                        called.add(sub.func.id)
                    elif isinstance(sub.func, ast.Attribute):
                        called.add(sub.func.attr)
            return called
    raise AssertionError(f"function {func_name!r} not found in {src_path}")
