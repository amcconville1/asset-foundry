"""GLB 2.0 structural/accessor validator and `--export-only` performance eval.

Runs `foundry build <recipe> --out <tmp> --export-only` across all `examples/*/*.json`
recipes, validates every emitted `model.glb` at the binary/accessor/socket level, and
emits schema-v1 eval JSON (`glb_valid`, `glb_invalid`, `total_export_ms`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

GLB_MAGIC = 0x46546C67  # b"glTF"
JSON_CHUNK = 0x4E4F534A  # b"JSON"
BIN_CHUNK = 0x004E4942  # b"BIN\0"

COMPONENT_FMT: dict[int, tuple[str, int]] = {
    5120: ("b", 1),
    5121: ("B", 1),
    5122: ("h", 2),
    5123: ("H", 2),
    5125: ("I", 4),
    5126: ("f", 4),
}

TYPE_COUNTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def resolve_foundry_bin(root: Path) -> Path | None:
    env_bin = os.environ.get("FOUNDRY_BIN", "").strip()
    if env_bin:
        p = Path(env_bin)
        if not p.is_absolute():
            p = (root / p).resolve()
        return p if p.is_file() else None
    names = ("foundry.exe", "foundry") if os.name == "nt" else ("foundry", "foundry.exe")
    for profile in ("debug", "release"):
        for name in names:
            cand = root / "target" / profile / name
            if cand.is_file():
                return cand
    return None


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _unpack_accessor(
    acc_idx: int,
    acc: dict[str, Any],
    buffer_views: list[dict[str, Any]],
    bin_bytes: bytes,
) -> tuple[list[tuple[float | int, ...]], list[str]]:
    errors: list[str] = []
    comp_type = acc.get("componentType")
    acc_type = acc.get("type")
    count = acc.get("count")

    if comp_type not in COMPONENT_FMT:
        return [], [f"accessor[{acc_idx}]: unknown componentType {comp_type!r}"]
    if acc_type not in TYPE_COUNTS:
        return [], [f"accessor[{acc_idx}]: unknown type {acc_type!r}"]
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        return [], [f"accessor[{acc_idx}]: invalid count {count!r}"]

    bv_idx = acc.get("bufferView")
    if not isinstance(bv_idx, int) or isinstance(bv_idx, bool) or not (0 <= bv_idx < len(buffer_views)):
        return [], [f"accessor[{acc_idx}]: invalid bufferView {bv_idx!r}"]

    bv = buffer_views[bv_idx]
    if bv.get("buffer", 0) != 0:
        return [], [f"accessor[{acc_idx}]: bufferView[{bv_idx}] buffer != 0"]

    bv_off = bv.get("byteOffset", 0)
    bv_len = bv.get("byteLength")
    acc_off = acc.get("byteOffset", 0)
    if not isinstance(bv_off, int) or bv_off < 0 or not isinstance(bv_len, int) or bv_len < 0:
        return [], [f"accessor[{acc_idx}]: invalid bufferView byteOffset/byteLength"]
    if not isinstance(acc_off, int) or acc_off < 0:
        return [], [f"accessor[{acc_idx}]: invalid byteOffset {acc_off!r}"]
    if bv_off + bv_len > len(bin_bytes):
        return [], [f"accessor[{acc_idx}]: bufferView[{bv_idx}] exceeds BIN chunk ({bv_off + bv_len} > {len(bin_bytes)})"]

    fmt_char, comp_size = COMPONENT_FMT[comp_type]
    num_comps = TYPE_COUNTS[acc_type]
    elem_size = comp_size * num_comps
    stride = bv.get("byteStride") or elem_size
    if not isinstance(stride, int) or stride < elem_size:
        return [], [f"accessor[{acc_idx}]: invalid byteStride {stride!r} < {elem_size}"]

    if count > 0 and acc_off + (count - 1) * stride + elem_size > bv_len:
        return [], [f"accessor[{acc_idx}]: data overruns bufferView[{bv_idx}]"]

    normalized = bool(acc.get("normalized", False))
    unpack_fmt = "<" + fmt_char * num_comps
    values: list[tuple[float | int, ...]] = []
    base = bv_off + acc_off

    for i in range(count):
        raw = struct.unpack_from(unpack_fmt, bin_bytes, base + i * stride)
        if comp_type == 5126:
            if any(not math.isfinite(x) for x in raw):
                errors.append(f"accessor[{acc_idx}]: non-finite float at element {i}: {raw!r}")
                break
        elif normalized:
            if comp_type == 5121:
                raw = tuple(x / 255.0 for x in raw)
            elif comp_type == 5120:
                raw = tuple(max(x / 127.0, -1.0) for x in raw)
            elif comp_type == 5123:
                raw = tuple(x / 65535.0 for x in raw)
            elif comp_type == 5122:
                raw = tuple(max(x / 32767.0, -1.0) for x in raw)
        values.append(raw)

    if errors:
        return values, errors

    if count > 0:
        actual_min = [min(v[c] for v in values) for c in range(num_comps)]
        actual_max = [max(v[c] for v in values) for c in range(num_comps)]

        for bound_key, actual in (("min", actual_min), ("max", actual_max)):
            if bound_key in acc:
                declared = acc[bound_key]
                if not isinstance(declared, list) or len(declared) != num_comps:
                    errors.append(f"accessor[{acc_idx}].{bound_key}: expected list of len {num_comps}")
                    continue
                for c, (d_val, a_val) in enumerate(zip(declared, actual)):
                    if not _is_finite_num(d_val):
                        errors.append(f"accessor[{acc_idx}].{bound_key}[{c}]: non-finite {d_val!r}")
                        continue
                    tol = 1e-5 * max(1.0, abs(float(a_val))) if comp_type == 5126 or normalized else 0.0
                    if abs(float(d_val) - float(a_val)) > tol:
                        errors.append(
                            f"accessor[{acc_idx}].{bound_key}[{c}]: declared={d_val!r} != actual={a_val!r}"
                        )
                        break

    return values, errors


def validate_glb(glb_path: Path, expected_sockets: set[str] | None = None) -> list[str]:
    """Validate a binary GLB 2.0 file; returns a list of human-readable errors (empty = valid)."""
    data = glb_path.read_bytes()
    if len(data) < 12:
        return [f"file too small for GLB2 header ({len(data)} bytes)"]

    magic, version, total_len = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC:
        return [f"invalid GLB magic {magic:#x} (expected {GLB_MAGIC:#x})"]
    if version != 2:
        return [f"invalid GLB version {version} (expected 2)"]
    if total_len != len(data):
        return [f"GLB header length {total_len} != actual file size {len(data)}"]

    offset = 12
    chunks: list[tuple[int, bytes]] = []
    while offset < total_len:
        if offset + 8 > total_len:
            return [f"truncated chunk header at offset {offset}"]
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        if chunk_len % 4 != 0:
            return [f"chunk {chunk_type:#x} length {chunk_len} is not 4-byte aligned"]
        if offset + chunk_len > total_len:
            return [f"chunk {chunk_type:#x} overruns file ({offset + chunk_len} > {total_len})"]
        chunks.append((chunk_type, data[offset : offset + chunk_len]))
        offset += chunk_len

    if not chunks or chunks[0][0] != JSON_CHUNK:
        return ["chunk 0 is missing or not JSON"]

    try:
        doc = json.loads(chunks[0][1].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return [f"chunk 0 invalid UTF-8/JSON: {exc}"]

    if not isinstance(doc, dict):
        return ["glTF root JSON must be an object"]

    asset = doc.get("asset")
    if not isinstance(asset, dict) or asset.get("version") != "2.0":
        return [f"invalid asset.version {asset.get('version') if isinstance(asset, dict) else None!r} (expected '2.0')"]

    if len(chunks) < 2 or chunks[1][0] != BIN_CHUNK:
        return ["chunk 1 is missing or not BIN\\0"]
    if len(chunks) > 2:
        return [f"unexpected extra GLB chunks ({len(chunks)})"]

    bin_bytes = chunks[1][1]
    buffers = doc.get("buffers") or []
    if not buffers or not isinstance(buffers[0], dict):
        return ["missing glTF buffers[0]"]
    if int(buffers[0].get("byteLength", -1)) > len(bin_bytes):
        return [f"buffers[0].byteLength ({buffers[0].get('byteLength')}) > BIN chunk ({len(bin_bytes)})"]

    buffer_views = doc.get("bufferViews") or []
    accessors = doc.get("accessors") or []
    errors: list[str] = []
    unpacked: dict[int, list[tuple[float | int, ...]]] = {}

    for idx, acc in enumerate(accessors):
        vals, acc_errs = _unpack_accessor(idx, acc, buffer_views, bin_bytes)
        if acc_errs:
            errors.extend(acc_errs)
        else:
            unpacked[idx] = vals

    meshes = doc.get("meshes") or []
    if not meshes:
        errors.append("glTF contains no meshes")
    materials = doc.get("materials") or []

    for m_idx, mesh in enumerate(meshes):
        prims = mesh.get("primitives") or []
        if not prims:
            errors.append(f"mesh[{m_idx}] has no primitives")
        for p_idx, prim in enumerate(prims):
            attrs = prim.get("attributes") or {}
            for req in ("POSITION", "NORMAL", "TEXCOORD_0"):
                if req not in attrs:
                    errors.append(f"mesh[{m_idx}].primitive[{p_idx}]: missing {req} attribute")
            pos_idx = attrs.get("POSITION")
            nrm_idx = attrs.get("NORMAL")
            uv_idx = attrs.get("TEXCOORD_0")

            pos_count = None
            if isinstance(pos_idx, int) and 0 <= pos_idx < len(accessors):
                pa = accessors[pos_idx]
                pos_count = pa.get("count")
                if pa.get("type") != "VEC3" or pa.get("componentType") != 5126 or not pos_count:
                    errors.append(f"mesh[{m_idx}].primitive[{p_idx}]: invalid POSITION accessor[{pos_idx}]")
                if "min" not in pa or "max" not in pa:
                    errors.append(f"mesh[{m_idx}].primitive[{p_idx}]: POSITION accessor[{pos_idx}] missing min/max")
            elif pos_idx is not None:
                errors.append(f"mesh[{m_idx}].primitive[{p_idx}]: out-of-range POSITION accessor {pos_idx!r}")

            if isinstance(nrm_idx, int) and 0 <= nrm_idx < len(accessors):
                na = accessors[nrm_idx]
                if na.get("type") != "VEC3" or na.get("componentType") != 5126 or (pos_count is not None and na.get("count") != pos_count):
                    errors.append(f"mesh[{m_idx}].primitive[{p_idx}]: invalid NORMAL accessor[{nrm_idx}]")
                elif nrm_idx in unpacked:
                    for ni, nvec in enumerate(unpacked[nrm_idx]):
                        nlen = math.sqrt(nvec[0] * nvec[0] + nvec[1] * nvec[1] + nvec[2] * nvec[2])
                        if abs(nlen - 1.0) > 0.05:
                            errors.append(
                                f"mesh[{m_idx}].primitive[{p_idx}]: non-unit normal[{ni}] length={nlen:.4f}"
                            )
                            break
            elif nrm_idx is not None:
                errors.append(f"mesh[{m_idx}].primitive[{p_idx}]: out-of-range NORMAL accessor {nrm_idx!r}")

            if isinstance(uv_idx, int) and 0 <= uv_idx < len(accessors):
                ua = accessors[uv_idx]
                if ua.get("type") != "VEC2" or ua.get("componentType") != 5126 or (pos_count is not None and ua.get("count") != pos_count):
                    errors.append(f"mesh[{m_idx}].primitive[{p_idx}]: invalid TEXCOORD_0 accessor[{uv_idx}]")
            elif uv_idx is not None:
                errors.append(f"mesh[{m_idx}].primitive[{p_idx}]: out-of-range TEXCOORD_0 accessor {uv_idx!r}")

            if "indices" in prim:
                idx_acc = prim["indices"]
                if not isinstance(idx_acc, int) or not (0 <= idx_acc < len(accessors)):
                    errors.append(f"mesh[{m_idx}].primitive[{p_idx}]: invalid indices accessor {idx_acc!r}")
                else:
                    ia = accessors[idx_acc]
                    if ia.get("type") != "SCALAR" or ia.get("componentType") not in (5121, 5123, 5125):
                        errors.append(f"mesh[{m_idx}].primitive[{p_idx}]: invalid indices format")
                    icount = ia.get("count", 0)
                    if icount <= 0 or (prim.get("mode", 4) == 4 and icount % 3 != 0):
                        errors.append(f"mesh[{m_idx}].primitive[{p_idx}]: invalid triangle index count {icount}")
                    if idx_acc in unpacked and pos_count is not None:
                        max_i = max((v[0] for v in unpacked[idx_acc]), default=-1)
                        if max_i >= pos_count:
                            errors.append(
                                f"mesh[{m_idx}].primitive[{p_idx}]: index {max_i} >= vertex count {pos_count}"
                            )

            if "material" in prim:
                mat_i = prim["material"]
                if not isinstance(mat_i, int) or not (0 <= mat_i < len(materials)):
                    errors.append(f"mesh[{m_idx}].primitive[{p_idx}]: invalid material index {mat_i!r}")

    if expected_sockets:
        nodes = doc.get("nodes") or []
        by_name: dict[str, tuple[int, dict[str, Any]]] = {}
        parent_of: dict[int, int] = {}
        mesh_node_indices: set[int] = set()
        for idx, node in enumerate(nodes):
            if "mesh" in node:
                mesh_node_indices.add(idx)
            if node.get("name"):
                by_name[str(node["name"])] = (idx, node)
            for child_idx in node.get("children") or []:
                parent_of[int(child_idx)] = idx

        for sock_name in sorted(expected_sockets):
            node_name = f"socket_{sock_name}"
            if node_name not in by_name:
                errors.append(f"missing expected socket node {node_name!r}")
                continue
            s_idx, s_node = by_name[node_name]
            if "mesh" in s_node:
                errors.append(f"socket node {node_name!r} should not attach a mesh")
            if mesh_node_indices and parent_of.get(s_idx) not in mesh_node_indices:
                errors.append(f"socket node {node_name!r} is not a child of the root mesh node")
            if "translation" in s_node:
                tr = s_node["translation"]
                if not (isinstance(tr, list) and len(tr) == 3 and all(_is_finite_num(c) for c in tr)):
                    errors.append(f"socket node {node_name!r}: invalid translation {tr!r}")
            if "rotation" in s_node:
                rot = s_node["rotation"]
                if not (isinstance(rot, list) and len(rot) == 4 and all(_is_finite_num(c) for c in rot)):
                    errors.append(f"socket node {node_name!r}: invalid rotation {rot!r}")
                else:
                    qlen = math.sqrt(sum(float(c) ** 2 for c in rot))
                    if abs(qlen - 1.0) > 1e-3:
                        errors.append(f"socket node {node_name!r}: non-unit rotation quaternion (len={qlen:.4f})")

    return errors


def _emit(payload: dict, out_path: str | None) -> None:
    text = json.dumps(payload, indent=2) + "\n"
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None, help="output JSON path (defaults to $HARNESS_EVAL_OUT, else stdout)")
    ap.add_argument("--verbose", action="store_true", help="log per-recipe results to stderr")
    args = ap.parse_args(argv)

    harness_out = os.environ.get("HARNESS_EVAL_OUT", "").strip()
    target_out = args.out or harness_out or None

    bin_path = resolve_foundry_bin(ROOT)
    recipes = sorted(ROOT.glob("examples/*/*.json"))

    if bin_path is None:
        payload = {
            "schema": 1,
            "suite": "perf-glb-probe",
            "valid": False,
            "sample_size": 0,
            "metrics": {
                "glb_valid": 0.0,
                "glb_invalid": 0.0,
                "total_export_ms": 0.0,
            },
            "notes": ["foundry binary not found; set FOUNDRY_BIN or build target/debug/foundry"],
        }
        _emit(payload, target_out)
        return 0 if harness_out else 1

    glb_valid = 0
    glb_invalid = 0
    total_export_s = 0.0
    notes: list[str] = []

    with tempfile.TemporaryDirectory(prefix="foundry_perf_glb_") as tmp:
        tmp_dir = Path(tmp)
        for rec_path in recipes:
            rel = rec_path.relative_to(ROOT).as_posix()
            rec_obj = json.loads(rec_path.read_text(encoding="utf-8-sig"))
            expected_sockets = set((rec_obj.get("sockets") or {}).keys())
            out_dir = tmp_dir / rec_path.parent.name / rec_path.stem

            t0 = time.perf_counter()
            proc = subprocess.run(
                [str(bin_path), "build", str(rec_path), "--out", str(out_dir), "--export-only"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120.0,
            )
            elapsed = time.perf_counter() - t0
            total_export_s += elapsed

            glb_path = out_dir / "model.glb"
            if proc.returncode != 0 or not glb_path.is_file():
                glb_invalid += 1
                msg = (proc.stdout or proc.stderr or "").strip()[:200]
                notes.append(f"{rel}: build --export-only failed (rc={proc.returncode}): {msg}")
                if args.verbose:
                    print(f"[FAIL] {rel}: export failed (rc={proc.returncode})", file=sys.stderr)
                continue

            errs = validate_glb(glb_path, expected_sockets=expected_sockets)
            if errs:
                glb_invalid += 1
                notes.append(f"{rel}: {'; '.join(errs[:4])}")
                if args.verbose:
                    print(f"[FAIL] {rel}: {errs[0]}", file=sys.stderr)
            else:
                glb_valid += 1
                if args.verbose:
                    print(f"[PASS] {rel}: {glb_path.stat().st_size} bytes in {elapsed * 1000:.2f} ms", file=sys.stderr)

    total_ms = round(total_export_s * 1000.0, 2)
    notes.insert(
        0,
        f"binary={bin_path.name}; valid={glb_valid}/{len(recipes)}; total_export_ms={total_ms:.2f}",
    )

    payload = {
        "schema": 1,
        "suite": "perf-glb-probe",
        "valid": len(recipes) > 0,
        "sample_size": len(recipes),
        "metrics": {
            "glb_valid": float(glb_valid),
            "glb_invalid": float(glb_invalid),
            "total_export_ms": float(total_ms),
        },
        "notes": notes,
    }
    _emit(payload, target_out)
    if harness_out:
        return 0
    return 0 if (payload["valid"] and glb_invalid == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
