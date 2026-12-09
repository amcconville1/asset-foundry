"""Unit tests for `foundry lineup` (multi-asset relative-scale sheet) and `foundry diff`."""

from __future__ import annotations

import ast
import builtins
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from foundry import blender_run, cli, glb, guide, lineup, parts as parts_reg, recipe as rec, sheet

REPO_ROOT = Path(__file__).resolve().parents[1]
BLENDER_SIDE = REPO_ROOT / "foundry" / "blender_side"


def _make_box_glb(
    path: Path,
    size: tuple[float, float, float] = (0.4, 0.3, 1.0),
    *,
    name: str = "box",
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    region: str = "base",
    extra_part: dict | None = None,
    smooth: bool = False,
) -> Path:
    parts_list = [
        {
            "id": "body",
            "part": "block",
            "size": list(size),
            "at": "world",
            "offset": list(offset),
            "region": region,
        }
    ]
    if extra_part is not None:
        parts_list.append(extra_part)
    recipe_data = {"family": "prop", "name": name, "parts": parts_list}
    specs = parts_reg.load()
    asm = rec.assemble(recipe_data, specs)
    return glb.export_glb(asm, path, smooth=smooth)


def _block_tris() -> int:
    specs = parts_reg.load()
    asm = rec.assemble({"family": "prop", "name": "b", "parts": [{"id": "b", "part": "block", "size": [1, 1, 1]}]}, specs)
    return len(asm.mesh.faces)


def _pack_glb(doc: dict, bin_data: bytes | None) -> bytes:
    json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    jpad = (4 - (len(json_bytes) & 3)) & 3
    json_bytes += b" " * jpad
    parts = []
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


def _minimal_tri_doc(
    verts_yup: list[tuple[float, float, float]],
    *,
    indices: list[int] | None = None,
    nodes: list[dict] | None = None,
    scenes: list[dict] | None = None,
    materials: list[dict] | None = None,
    mode: int = 4,
    interleaved_stride: int | None = None,
    bv_offset: int = 0,
    acc_offset: int = 0,
    pos_component_type: int = 5126,
    pos_type: str = "VEC3",
    pos_sparse: dict | None = None,
    prim_extensions: dict | None = None,
    top_extensions_required: list[str] | None = None,
    buffer_uri: str | None = None,
    include_bin: bool = True,
) -> bytes:
    prefix = b"\x00" * bv_offset
    acc_pad = b"\x00" * acc_offset
    if interleaved_stride is not None:
        assert interleaved_stride >= 12
        extra = b"\x00" * (interleaved_stride - 12)
        pos_raw = b"".join(struct.pack("<3f", *v) + extra for v in verts_yup)
    else:
        pos_raw = b"".join(struct.pack("<3f", *v) for v in verts_yup)

    bin_buf = bytearray(prefix + acc_pad + pos_raw)
    pos_bv: dict = {"buffer": 0, "byteOffset": bv_offset, "byteLength": len(acc_pad) + len(pos_raw)}
    if interleaved_stride is not None:
        pos_bv["byteStride"] = interleaved_stride

    pos_acc: dict = {
        "bufferView": 0,
        "byteOffset": acc_offset,
        "componentType": pos_component_type,
        "count": len(verts_yup),
        "type": pos_type,
    }
    if pos_sparse is not None:
        pos_acc["sparse"] = pos_sparse

    buffer_views = [pos_bv]
    accessors = [pos_acc]
    prim: dict = {"attributes": {"POSITION": 0}, "mode": mode}
    if materials is not None:
        prim["material"] = 0
    if prim_extensions is not None:
        prim["extensions"] = prim_extensions

    if indices is not None:
        while len(bin_buf) % 4:
            bin_buf.append(0)
        idx_off = len(bin_buf)
        idx_raw = struct.pack(f"<{len(indices)}H", *indices)
        bin_buf.extend(idx_raw)
        buffer_views.append({"buffer": 0, "byteOffset": idx_off, "byteLength": len(idx_raw)})
        accessors.append({
            "bufferView": 1,
            "componentType": 5123,
            "count": len(indices),
            "type": "SCALAR",
        })
        prim["indices"] = 1

    buf_entry: dict = {"byteLength": len(bin_buf)}
    if buffer_uri is not None:
        buf_entry["uri"] = buffer_uri

    doc: dict = {
        "asset": {"version": "2.0"},
        "nodes": nodes if nodes is not None else [{"mesh": 0}],
        "meshes": [{"primitives": [prim]}],
        "buffers": [buf_entry],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }
    if scenes is not None:
        doc["scene"] = 0
        doc["scenes"] = scenes
    else:
        doc["scene"] = 0
        doc["scenes"] = [{"nodes": [0]}]
    if materials is not None:
        doc["materials"] = materials
    if top_extensions_required is not None:
        doc["extensionsRequired"] = top_extensions_required

    return _pack_glb(doc, bytes(bin_buf) if include_bin else None)


def _camera_basis(direction: list[float]) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    dx, dy, dz = (float(direction[0]), float(direction[1]), float(direction[2]))
    n = math.sqrt(dx * dx + dy * dy + dz * dz)
    d = (dx / n, dy / n, dz / n)
    up = (0.0, 1.0, 0.0) if abs(d[2]) > 0.99 else (0.0, 0.0, 1.0)
    rx = d[1] * up[2] - d[2] * up[1]
    ry = d[2] * up[0] - d[0] * up[2]
    rz = d[0] * up[1] - d[1] * up[0]
    rn = math.sqrt(rx * rx + ry * ry + rz * rz)
    return (rx / rn, ry / rn, rz / rn), d


def _block_pil_import(monkeypatch):
    real_import = builtins.__import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("No module named 'PIL'")
        return real_import(name, globals, locals, fromlist, level)

    for key in list(sys.modules):
        if key == "PIL" or key.startswith("PIL."):
            monkeypatch.delitem(sys.modules, key, raising=False)
    monkeypatch.setattr(builtins, "__import__", guarded)


# ---------------------------------------------------------------------------
# 1. resolve_asset_path & inspect_glb
# ---------------------------------------------------------------------------


def test_resolve_asset_path_and_inspect_real_glb(tmp_path):
    build_dir = tmp_path / "pillar_v1"
    build_dir.mkdir()
    model_path = _make_box_glb(
        build_dir / "model.glb",
        size=(0.6, 0.4, 2.0),
        name="pillar",
        region="stone",
        extra_part={
            "id": "cap",
            "part": "block",
            "size": [0.7, 0.5, 0.2],
            "at": "body.top",
            "region": "trim",
        },
    )

    assert lineup.resolve_asset_path(build_dir) == model_path
    assert lineup.resolve_asset_path(model_path) == model_path

    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="empty_dir"):
        lineup.resolve_asset_path(empty_dir)
    with pytest.raises(FileNotFoundError, match="missing.glb"):
        lineup.resolve_asset_path(tmp_path / "missing.glb")

    info = lineup.inspect_glb(model_path)
    expected_tris = _block_tris() * 2
    assert info["name"] == "pillar_v1"  # parent dir name when stem == "model"
    assert info["tris"] == expected_tris
    assert info["size"] == pytest.approx([0.7, 0.5, 2.2], abs=1e-4)
    assert info["height_m"] == pytest.approx(2.2, abs=1e-4)
    assert info["min_z"] == pytest.approx(0.0, abs=1e-4)
    assert info["grounded"] is True
    assert info["tris_per_m"] == pytest.approx(round(expected_tris / 2.2, 1), abs=1e-4)
    assert info["materials"] == ["stone", "trim"]

    # Standalone file uses file stem; offset off ground sets grounded=False
    floating = _make_box_glb(tmp_path / "crate.glb", size=(0.5, 0.5, 0.5), offset=(0.0, 0.0, 0.15))
    f_info = lineup.inspect_glb(floating)
    assert f_info["name"] == "crate"
    assert f_info["min_z"] == pytest.approx(0.15, abs=1e-4)
    assert f_info["grounded"] is False


def test_inspect_glb_custom_nodes_instancing_skin_stride_and_unnamed_material(tmp_path):
    # Triangle in glTF Y-up: (0,0,0), (1,0,0), (0,2,0) -> Z-up: (0,0,0), (1,0,0), (0,0,2)
    tri_yup = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 2.0, 0.0)]

    # (a) Translated node + unnamed material fallback -> material_0
    p_trans = tmp_path / "translated.glb"
    p_trans.write_bytes(
        _minimal_tri_doc(
            tri_yup,
            nodes=[{"mesh": 0, "translation": [2.0, 0.5, -1.0]}],  # Z-up shift: (+2, +1, +0.5)
            materials=[{}],
        )
    )
    t_info = lineup.inspect_glb(p_trans)
    assert t_info["tris"] == 1
    assert t_info["bounds_min"] == pytest.approx([2.0, 1.0, 0.5], abs=1e-5)
    assert t_info["bounds_max"] == pytest.approx([3.0, 1.0, 2.5], abs=1e-5)
    assert t_info["materials"] == ["material_0"]

    # (b) Two nodes instancing the same mesh -> 2 tris & combined bounds
    p_inst = tmp_path / "instanced.glb"
    p_inst.write_bytes(
        _minimal_tri_doc(
            tri_yup,
            indices=[0, 1, 2],
            nodes=[
                {"mesh": 0, "translation": [0.0, 0.0, 0.0]},
                {"mesh": 0, "translation": [3.0, 0.0, 0.0]},
            ],
            scenes=[{"nodes": [0, 1]}],
        )
    )
    i_info = lineup.inspect_glb(p_inst)
    assert i_info["tris"] == 2
    assert i_info["bounds_min"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-5)
    assert i_info["bounds_max"] == pytest.approx([4.0, 0.0, 2.0], abs=1e-5)

    # (c) Skinned node with non-zero translation -> node transform ignored per glTF 2.0 spec
    p_skin = tmp_path / "skinned.glb"
    p_skin.write_bytes(
        _minimal_tri_doc(
            tri_yup,
            nodes=[{"mesh": 0, "skin": 0, "translation": [10.0, 20.0, 30.0]}],
        )
    )
    s_info = lineup.inspect_glb(p_skin)
    assert s_info["bounds_min"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-5)
    assert s_info["bounds_max"] == pytest.approx([1.0, 0.0, 2.0], abs=1e-5)

    # (d) Interleaved byteStride + non-zero bufferView/accessor byteOffset
    p_stride = tmp_path / "interleaved.glb"
    p_stride.write_bytes(
        _minimal_tri_doc(
            tri_yup,
            interleaved_stride=24,
            bv_offset=16,
            acc_offset=4,
        )
    )
    st_info = lineup.inspect_glb(p_stride)
    assert st_info["tris"] == 1
    assert st_info["bounds_min"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-5)
    assert st_info["bounds_max"] == pytest.approx([1.0, 0.0, 2.0], abs=1e-5)

    # (d2) Column-major matrix node transform + scenes omitted fallback
    col_major_mat = [
        2.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        1.0, 0.5, -2.0, 1.0,
    ]
    p_mat = tmp_path / "matrix_noscenes.glb"
    pos_raw = b"".join(struct.pack("<3f", *v) for v in tri_yup)
    doc_mat = {
        "asset": {"version": "2.0"},
        "nodes": [{"mesh": 0, "matrix": col_major_mat}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "mode": 4}]}],
        "buffers": [{"byteLength": len(pos_raw)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos_raw)}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
    }
    p_mat.write_bytes(_pack_glb(doc_mat, pos_raw))
    m_info = lineup.inspect_glb(p_mat)
    # x scaled by 2 + 1 -> [1, 3]; y in Y-up [0.5, 2.5] -> Z-up z=[0.5, 2.5]; z in Y-up -2 -> Z-up y=+2
    assert m_info["bounds_min"] == pytest.approx([1.0, 2.0, 0.5], abs=1e-5)
    assert m_info["bounds_max"] == pytest.approx([3.0, 2.0, 2.5], abs=1e-5)


def test_inspect_glb_rejects_unsupported_and_cyclic_inputs(tmp_path):
    tri_yup = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]

    # (e) Non-triangle primitive mode (mode=1 LINES)
    p_lines = tmp_path / "lines.glb"
    p_lines.write_bytes(_minimal_tri_doc(tri_yup, mode=1))
    with pytest.raises(ValueError, match="mode"):
        lineup.inspect_glb(p_lines)

    # (f) Draco / meshopt / non-float32 / sparse POSITION
    p_draco = tmp_path / "draco.glb"
    p_draco.write_bytes(
        _minimal_tri_doc(tri_yup, top_extensions_required=["KHR_draco_mesh_compression"])
    )
    with pytest.raises(ValueError, match="KHR_draco_mesh_compression"):
        lineup.inspect_glb(p_draco)

    p_meshopt = tmp_path / "meshopt.glb"
    p_meshopt.write_bytes(
        _minimal_tri_doc(tri_yup, prim_extensions={"EXT_meshopt_compression": {}})
    )
    with pytest.raises(ValueError, match="EXT_meshopt_compression"):
        lineup.inspect_glb(p_meshopt)

    p_nonf32 = tmp_path / "short_pos.glb"
    p_nonf32.write_bytes(_minimal_tri_doc(tri_yup, pos_component_type=5122))
    with pytest.raises(ValueError, match="POSITION"):
        lineup.inspect_glb(p_nonf32)

    p_sparse = tmp_path / "sparse_pos.glb"
    p_sparse.write_bytes(_minimal_tri_doc(tri_yup, pos_sparse={"count": 1}))
    with pytest.raises(ValueError, match="sparse"):
        lineup.inspect_glb(p_sparse)

    # (g) .gltf text file, external URI buffer, missing BIN chunk
    p_gltf = tmp_path / "mesh.gltf"
    p_gltf.write_text('{"asset": {"version": "2.0"}}', encoding="utf-8")
    with pytest.raises(ValueError, match="\\.gltf"):
        lineup.inspect_glb(p_gltf)

    p_uri = tmp_path / "external_uri.glb"
    p_uri.write_bytes(_minimal_tri_doc(tri_yup, buffer_uri="mesh.bin"))
    with pytest.raises(ValueError, match="URI"):
        lineup.inspect_glb(p_uri)

    p_nobin = tmp_path / "no_bin.glb"
    p_nobin.write_bytes(_minimal_tri_doc(tri_yup, include_bin=False))
    with pytest.raises(ValueError, match="BIN"):
        lineup.inspect_glb(p_nobin)

    # Cyclic glTF node graph
    p_cyc = tmp_path / "cyclic.glb"
    p_cyc.write_bytes(
        _minimal_tri_doc(
            tri_yup,
            nodes=[
                {"children": [1]},
                {"children": [0], "mesh": 0},
            ],
            scenes=[{"nodes": [0]}],
        )
    )
    with pytest.raises(ValueError, match="cyclic glTF node hierarchy"):
        lineup.inspect_glb(p_cyc)


# ---------------------------------------------------------------------------
# 2. Layout math, multi-row camera projection, front normalization, table
# ---------------------------------------------------------------------------


def test_compute_lineup_layout_offsets_disambiguation_and_cv():
    items = [
        {
            "name": "model",
            "path": "/a.glb",
            "bounds_min": [-0.5, -0.25, 0.1],
            "bounds_max": [0.5, 0.25, 1.1],
            "size": [1.0, 0.5, 1.0],
            "height_m": 1.0,
            "min_z": 0.1,
            "grounded": False,
            "tris": 100,
            "tris_per_m": 100.0,
            "materials": ["wood"],
        },
        {
            "name": "model",
            "path": "/b.glb",
            "bounds_min": [0.0, 0.0, -0.01],
            "bounds_max": [2.0, 1.0, 1.99],
            "size": [2.0, 1.0, 2.0],
            "height_m": 2.0,
            "min_z": -0.01,
            "grounded": True,
            "tris": 600,
            "tris_per_m": 300.0,
            "materials": ["metal"],
        },
    ]
    layout = lineup.compute_lineup_layout(items, gap_frac=0.25, cols=4, front="+y")
    assert [it["name"] for it in layout["items"]] == ["model", "model_2"]
    assert layout["rows"] == 1
    assert layout["gap_x"] == pytest.approx(0.5)  # max(0.05, 2.0 * 0.25)
    assert layout["gap_y"] == pytest.approx(0.25)  # max(0.05, 1.0 * 0.25)

    # row_w = 1.0 + 2.0 + 0.5 = 3.5 -> u_c = [-1.25, +0.75]; front="+y" => right_x = -1 => x_c = [+1.25, -0.75]
    assert layout["items"][0]["slot_center"] == pytest.approx([1.25, 0.0])
    assert layout["items"][1]["slot_center"] == pytest.approx([-0.75, 0.0])
    assert layout["items"][0]["offset"] == pytest.approx([1.25, 0.0, -0.1])
    assert layout["items"][1]["offset"] == pytest.approx([-1.75, -0.5, 0.01])

    # Combined bounds have min_z == 0
    assert layout["bounds_min"][2] == pytest.approx(0.0)
    assert layout["all_grounded"] is False
    # tris_per_m = [100, 300] -> mean=200, pop_std=100 -> cv=0.5
    assert layout["mean_tris_per_m"] == pytest.approx(200.0)
    assert layout["tri_density_cv"] == pytest.approx(0.5)

    # Single item -> tri_density_cv == 0.0
    single = lineup.compute_lineup_layout([items[1]])
    assert single["mean_tris_per_m"] == pytest.approx(300.0)
    assert single["tri_density_cv"] == 0.0
    assert single["all_grounded"] is True

    table = lineup.format_lineup_table(layout)
    assert "model" in table and "model_2" in table
    assert "mean=200.0/m" in table
    assert "tri_density_cv" in table and "grounded: 1/2" in table

    # Direct tri_density_summary checks
    assert lineup.tri_density_summary([]) == (0.0, 0.0)
    assert lineup.tri_density_summary([250.0]) == (250.0, 0.0)
    assert lineup.tri_density_summary([0.0, 0.0]) == (0.0, 0.0)
    assert lineup.tri_density_summary([100.0, 300.0]) == (200.0, 0.5)


@pytest.mark.parametrize("front", ["+y", "-y"])
def test_compute_lineup_layout_8_items_left_to_right_and_front_to_back(front):
    items = [
        {
            "name": f"a{i}",
            "path": f"/a{i}.glb",
            "bounds_min": [-0.2, -0.15, 0.0],
            "bounds_max": [0.2 + 0.05 * i, 0.15 + 0.02 * i, 1.0],
            "size": [0.4 + 0.05 * i, 0.3 + 0.02 * i, 1.0],
            "height_m": 1.0,
            "min_z": 0.0,
            "grounded": True,
            "tris": 100,
            "tris_per_m": 100.0,
            "materials": ["base"],
        }
        for i in range(8)
    ]
    layout = lineup.compute_lineup_layout(items, gap_frac=0.25, cols=4, front=front)
    assert layout["rows"] == 2
    assert layout["cols"] == 4

    front_view = next(v for v in lineup.lineup_views(front) if v["name"] == "front")
    right, depth_dir = _camera_basis(front_view["dir"])

    for row_idx in range(2):
        row = layout["items"][row_idx * 4 : (row_idx + 1) * 4]
        u_projs = [it["slot_center"][0] * right[0] + it["slot_center"][1] * right[1] for it in row]
        assert u_projs == sorted(u_projs)
        assert all(u_projs[k] < u_projs[k + 1] for k in range(3))

    row0_y = layout["items"][0]["slot_center"][1]
    row1_y = layout["items"][4]["slot_center"][1]
    row0_depth = row0_y * depth_dir[1]
    row1_depth = row1_y * depth_dir[1]
    assert row0_depth < row1_depth

    subtitle = lineup._lineup_subtitle(layout)
    assert "order: a0, a1, a2, a3, a4, a5, a6, a7" in subtitle
    assert "multi-row: see Hero/Elevated 3/4 for back rows" in subtitle


def test_cli_lineup_front_flags_no_render_and_json(tmp_path, capsys):
    a = _make_box_glb(tmp_path / "alpha.glb", size=(0.4, 0.4, 1.0))
    b = _make_box_glb(tmp_path / "beta.glb", size=(0.6, 0.4, 1.5))

    rc1 = cli.main(["lineup", str(a), str(b), "--front", "minus-y", "--no-render", "--json"])
    assert rc1 == 0
    payload1 = json.loads(capsys.readouterr().out)
    assert payload1["out"] is None
    assert payload1["layout"]["front"] == "-y"

    rc2 = cli.main(["lineup", str(a), str(b), "--front=-y", "--no-render", "--json"])
    assert rc2 == 0
    payload2 = json.loads(capsys.readouterr().out)
    assert payload2["layout"]["front"] == "-y"

    rc3 = cli.main(["lineup", str(a), str(b), "--no-render"])
    assert rc3 == 0
    txt = capsys.readouterr().out
    assert "alpha" in txt and "beta" in txt and "tri_density_cv" in txt


# ---------------------------------------------------------------------------
# 3. Render path, job.json schema, actual_bounds drift, cleanup, CLI errors
# ---------------------------------------------------------------------------


def test_lineup_render_path_job_schema_drift_and_cli_errors(tmp_path, monkeypatch, capsys):
    PIL = pytest.importorskip("PIL")
    from PIL import Image

    a = _make_box_glb(tmp_path / "sword.glb", size=(0.5, 0.2, 1.4))
    b = _make_box_glb(tmp_path / "shield.glb", size=(0.8, 0.3, 1.0))

    captured_jobs: list[dict] = []
    captured_workdirs: list[Path] = []
    mode = {"rc": 0, "ok": True, "drift_z": 0.0, "drift_xy": 0.0}

    monkeypatch.setattr(blender_run, "find", lambda configured=None: "fake-blender")

    def fake_run(exe, script, args, timeout=300.0):
        assert exe == "fake-blender"
        assert Path(script).name == "lineup_job.py"
        job_path = Path(args[0])
        job = json.loads(job_path.read_text(encoding="utf-8"))
        captured_jobs.append(job)
        work_dir = Path(job["out_dir"])
        captured_workdirs.append(work_dir)

        if mode["rc"] != 0:
            return subprocess.CompletedProcess([], mode["rc"], "Blender crashed badly", None)

        actual_bounds = {}
        for asset in job["assets"]:
            info = lineup.inspect_glb(Path(asset["path"]))
            ox, oy, oz = asset["offset"]
            lo = [
                info["bounds_min"][0] + ox + mode["drift_xy"],
                info["bounds_min"][1] + oy,
                info["bounds_min"][2] + oz + mode["drift_z"],
            ]
            hi = [
                info["bounds_max"][0] + ox + mode["drift_xy"],
                info["bounds_max"][1] + oy,
                info["bounds_max"][2] + oz + mode["drift_z"],
            ]
            actual_bounds[asset["name"]] = {"bounds_min": lo, "bounds_max": hi}

        files = []
        for idx, view in enumerate(job["views"]):
            fname = f"{view['name']}.png"
            Image.new("RGB", (128, 128), (40 + idx * 40, 80, 120)).save(work_dir / fname)
            files.append(fname)

        res = {
            "ok": mode["ok"],
            "files": files,
            "actual_bounds": actual_bounds,
            "error": None if mode["ok"] else "simulated blender job error",
        }
        (work_dir / "result.json").write_text(json.dumps(res), encoding="utf-8")
        return subprocess.CompletedProcess([], 0, "ok", None)

    monkeypatch.setattr(blender_run, "run", fake_run)

    # Non-existent parent directory created + --json payload shape + temp dir cleaned up
    out_png = tmp_path / "nested" / "dir" / "lineup.png"
    rc = cli.main(["lineup", str(a), str(b), "--out", str(out_png), "--size", "512", "--engine", "workbench", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert set(payload.keys()) == {"layout", "out"}
    assert Path(payload["out"]) == out_png
    assert out_png.is_file()
    im = Image.open(out_png)
    assert im.width > 256 and im.height > 256

    job = captured_jobs[-1]
    assert job["size"] == 512
    assert job["engine"] == "workbench"
    assert job["views"] == lineup.lineup_views("+y")
    assert "bounds_min" in job and "bounds_max" in job
    assert [x["name"] for x in job["assets"]] == ["sword", "shield"]
    assert all("offset" in x and "path" in x for x in job["assets"])
    assert not captured_workdirs[-1].exists()  # temp work dir cleaned up

    # Overwriting existing --out succeeds
    old_size = out_png.stat().st_size
    out_png.write_bytes(b"stale")
    assert cli.main(["lineup", str(a), str(b), "--out", str(out_png)]) == 0
    assert out_png.stat().st_size == old_size
    capsys.readouterr()

    # Bounds drift > 0.02 m fails with error: and exit 1
    mode["drift_z"] = 0.05
    rc_drift = cli.main(["lineup", str(a), str(b), "--out", str(out_png)])
    assert rc_drift == 1
    out_drift = capsys.readouterr().out
    assert "error:" in out_drift and "sword" in out_drift

    # --allow-bounds-drift bypasses bounds drift check
    rc_allow = cli.main(["lineup", str(a), str(b), "--out", str(out_png), "--allow-bounds-drift"])
    assert rc_allow == 0
    capsys.readouterr()
    mode["drift_z"] = 0.0

    # XY drift > 0.02 m also fails
    mode["drift_xy"] = 0.05
    rc_xy = cli.main(["lineup", str(a), str(b), "--out", str(out_png)])
    assert rc_xy == 1
    assert "error:" in capsys.readouterr().out
    mode["drift_xy"] = 0.0

    # --out required without --no-render
    rc_no_out = cli.main(["lineup", str(a), str(b)])
    assert rc_no_out == 1
    assert "--out" in capsys.readouterr().out

    # result.json ok=False -> exit 1 with error:
    mode["ok"] = False
    rc_fail_ok = cli.main(["lineup", str(a), str(b), "--out", str(out_png)])
    assert rc_fail_ok == 1
    out_fail_ok = capsys.readouterr().out
    assert "error:" in out_fail_ok and "simulated blender job error" in out_fail_ok
    mode["ok"] = True

    # Non-zero Blender exit -> exit 1 with error:
    mode["rc"] = 1
    rc_crash = cli.main(["lineup", str(a), str(b), "--out", str(out_png)])
    assert rc_crash == 1
    out_crash = capsys.readouterr().out
    assert "error:" in out_crash and "Blender crashed badly" in out_crash


# ---------------------------------------------------------------------------
# 4. AST symbol check for lineup_job.py
# ---------------------------------------------------------------------------


def test_lineup_job_referenced_helper_symbols_exist():
    lineup_job_src = (BLENDER_SIDE / "lineup_job.py").read_text(encoding="utf-8")
    tree = ast.parse(lineup_job_src, filename="lineup_job.py")

    def defined_names(py_path: Path) -> set[str]:
        t = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        names: set[str] = set()
        for node in t.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        names.add(tgt.id)
        return names

    targets = {
        "job_utils": defined_names(BLENDER_SIDE / "job.py"),
        "assemble_job": defined_names(BLENDER_SIDE / "assemble_job.py"),
        "pbr_bake": defined_names(BLENDER_SIDE / "bake.py"),
    }

    referenced: dict[str, set[str]] = {k: set() for k in targets}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id in targets:
                referenced[node.value.id].add(node.attr)

    assert referenced["job_utils"], "expected lineup_job.py to call job_utils helpers"
    assert referenced["assemble_job"], "expected lineup_job.py to call assemble_job helpers"
    for alias, attrs in referenced.items():
        missing = attrs - targets[alias]
        assert not missing, f"lineup_job.py references missing {alias} symbol(s): {sorted(missing)}"


# ---------------------------------------------------------------------------
# 5. CLI validation tests
# ---------------------------------------------------------------------------


def test_lineup_validation_errors(tmp_path, capsys):
    a = _make_box_glb(tmp_path / "a.glb")
    cases = [
        (["lineup", str(a), "--size", "0", "--no-render"], "size"),
        (["lineup", str(a), "--gap", "-0.1", "--no-render"], "gap"),
        (["lineup", str(a), "--cols", "0", "--no-render"], "cols"),
        (["lineup", str(a), "--front", "+z", "--no-render"], "front"),
        (["lineup", str(a), "--engine", "unknown", "--no-render"], "engine"),
        (["lineup", str(tmp_path / "does_not_exist.glb"), "--no-render"], "does_not_exist"),
    ]
    for argv, expected in cases:
        rc = cli.main(argv)
        assert rc == 1, f"expected exit 1 for {argv}"
        out = capsys.readouterr().out
        assert "error:" in out and expected in out, f"unexpected output for {argv}: {out}"

    # Cyclic glTF through CLI
    cyc = tmp_path / "cyc.glb"
    cyc.write_bytes(
        _minimal_tri_doc(
            [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
            nodes=[{"children": [1]}, {"children": [0], "mesh": 0}],
            scenes=[{"nodes": [0]}],
        )
    )
    assert cli.main(["lineup", str(cyc), "--no-render"]) == 1
    assert "cyclic" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 6. Missing-Pillow tests (run even without Pillow installed)
# ---------------------------------------------------------------------------


def test_missing_pillow_behavior_for_lineup_and_diff(tmp_path, monkeypatch, capsys):
    a = _make_box_glb(tmp_path / "a.glb", size=(0.4, 0.4, 1.0))
    b = _make_box_glb(tmp_path / "b.glb", size=(0.5, 0.4, 1.2))

    img_a = tmp_path / "imgA.png"
    img_b = tmp_path / "imgB.png"
    img_a.write_bytes(b"\x89PNG\r\n\x1a\n")
    img_b.write_bytes(b"\x89PNG\r\n\x1a\n")

    dir_no_r_a = tmp_path / "dirNoRendersA"
    dir_no_r_b = tmp_path / "dirNoRendersB"
    dir_no_r_a.mkdir()
    dir_no_r_b.mkdir()
    _make_box_glb(dir_no_r_a / "model.glb", size=(0.4, 0.4, 1.0))
    _make_box_glb(dir_no_r_b / "model.glb", size=(0.5, 0.4, 1.0))

    dir_r_a = tmp_path / "dirWithRendersA"
    dir_r_b = tmp_path / "dirWithRendersB"
    (dir_r_a / "renders").mkdir(parents=True)
    (dir_r_b / "renders").mkdir(parents=True)
    _make_box_glb(dir_r_a / "model.glb", size=(0.4, 0.4, 1.0))
    _make_box_glb(dir_r_b / "model.glb", size=(0.5, 0.4, 1.0))
    (dir_r_a / "renders" / "front.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (dir_r_b / "renders" / "front.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    blender_called = {"find": 0, "run": 0}
    monkeypatch.setattr(blender_run, "find", lambda *a, **kw: blender_called.__setitem__("find", blender_called["find"] + 1) or "x")
    monkeypatch.setattr(blender_run, "run", lambda *a, **kw: blender_called.__setitem__("run", blender_called["run"] + 1))

    _block_pil_import(monkeypatch)

    with pytest.raises(RuntimeError, match="pip install pillow"):
        sheet.compose_lineup(tmp_path, tmp_path / "out.png", "Title")

    with pytest.raises(RuntimeError, match="pip install pillow"):
        sheet.compose_diff([("image", img_a, img_b)], tmp_path / "diff.png")

    # foundry lineup --out fails BEFORE touching Blender
    rc_lu = cli.main(["lineup", str(a), str(b), "--out", str(tmp_path / "lu.png")])
    assert rc_lu == 1
    assert "pip install pillow" in capsys.readouterr().out
    assert blender_called == {"find": 0, "run": 0}

    # foundry diff imgA.png imgB.png -> exit 1 naming pip install pillow
    rc_img = cli.main(["diff", str(img_a), str(img_b)])
    assert rc_img == 1
    assert "pip install pillow" in capsys.readouterr().out

    # foundry diff dirWithRendersA dirWithRendersB --out diff.png -> exit 1 naming pip install pillow
    rc_dir_out = cli.main(["diff", str(dir_r_a), str(dir_r_b), "--out", str(tmp_path / "d.png")])
    assert rc_dir_out == 1
    assert "pip install pillow" in capsys.readouterr().out

    # foundry diff a.glb b.glb -> succeeds cleanly, pillow_missing is False
    rc_glb = cli.main(["diff", str(a), str(b), "--json"])
    assert rc_glb == 0
    d_glb = json.loads(capsys.readouterr().out)
    assert d_glb["pillow_missing"] is False
    assert d_glb["metrics"] is not None

    # foundry diff dirNoRendersA dirNoRendersB -> succeeds cleanly, pillow_missing is False
    rc_dnr = cli.main(["diff", str(dir_no_r_a), str(dir_no_r_b), "--json"])
    assert rc_dnr == 0
    d_dnr = json.loads(capsys.readouterr().out)
    assert d_dnr["pillow_missing"] is False
    assert d_dnr["views"] == {}

    # foundry diff dirNoRendersA dirNoRendersB --out -> fails on Pillow BEFORE calling Blender
    rc_dnr_out = cli.main(["diff", str(dir_no_r_a), str(dir_no_r_b), "--out", str(tmp_path / "no_r.png")])
    assert rc_dnr_out == 1
    assert "pip install pillow" in capsys.readouterr().out
    assert blender_called == {"find": 0, "run": 0}

    # foundry diff a.glb b.glb --out -> fails on Pillow BEFORE calling Blender
    rc_glb_out = cli.main(["diff", str(a), str(b), "--out", str(tmp_path / "x.png")])
    assert rc_glb_out == 1
    assert "pip install pillow" in capsys.readouterr().out
    assert blender_called == {"find": 0, "run": 0}

    # foundry diff dirWithRendersA dirWithRendersB (no --out) -> succeeds cleanly, pillow_missing is True
    rc_dr = cli.main(["diff", str(dir_r_a), str(dir_r_b), "--json"])
    assert rc_dr == 0
    d_dr = json.loads(capsys.readouterr().out)
    assert d_dr["pillow_missing"] is True
    assert d_dr["views"] == {}


# ---------------------------------------------------------------------------
# 7. diff_assets + compose_diff + foundry diff CLI
# ---------------------------------------------------------------------------


def test_diff_glb_pairs_and_validation(tmp_path, capsys):
    a = _make_box_glb(tmp_path / "v1.glb", size=(0.5, 0.5, 1.0), region="wood")
    b = _make_box_glb(
        tmp_path / "v2.glb",
        size=(0.6, 0.5, 1.2),
        region="wood",
        extra_part={"id": "trim", "part": "block", "size": [0.2, 0.2, 0.2], "at": "body.top", "region": "metal"},
    )

    rc = cli.main(["diff", str(a), str(b), "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert set(data.keys()) == {"metrics", "views", "out", "pillow_missing"}
    assert data["views"] == {}
    assert data["out"] is None
    assert data["pillow_missing"] is False
    m = data["metrics"]
    assert m["hash_source"] == "glb"
    assert m["glb_changed"] is True
    assert m["mesh_hash_changed"] is True
    bt = _block_tris()
    assert m["tris_before"] == bt
    assert m["tris_after"] == bt * 2
    assert m["tris_delta"] == bt
    assert m["materials_added"] == ["metal"]
    assert m["materials_removed"] == []

    # (dir, glb) pair works cleanly without --out (pure Python, no Blender)
    bdir = tmp_path / "build_dir"
    bdir.mkdir()
    _make_box_glb(bdir / "model.glb", size=(0.5, 0.5, 1.0), region="wood")
    res_dg = lineup.diff_assets(bdir, b)
    assert res_dg["metrics"]["tris_delta"] == bt
    assert res_dg["views"] == {}
    assert res_dg["pillow_missing"] is False

    # Disallowed mix (.glb vs .png) and invalid --blend / --engine / --size / --front
    dummy_png = tmp_path / "pic.png"
    dummy_png.write_bytes(b"\x89PNG\r\n\x1a\n")
    assert cli.main(["diff", str(a), str(dummy_png)]) == 1
    assert "error:" in capsys.readouterr().out

    for argv, expected in (
        (["diff", str(a), str(b), "--blend", "1.5"], "blend"),
        (["diff", str(a), str(b), "--engine", "bogus"], "engine"),
        (["diff", str(a), str(b), "--size", "0"], "size"),
        (["diff", str(a), str(b), "--front", "bogus"], "front"),
    ):
        assert cli.main(argv) == 1, f"expected exit 1 for {argv}"
        out = capsys.readouterr().out
        assert "error:" in out and expected in out, f"unexpected output for {argv}: {out}"


def test_diff_views_and_compute_diff_framing_preserves_registration():
    v_plus = lineup.diff_views("+y")
    assert v_plus == [
        {"name": "front", "dir": [0.0, -1.0, 0.0]},
        {"name": "three_quarter", "dir": [-0.55, -0.75, -0.35]},
        {"name": "side", "dir": [-1.0, 0.0, 0.0]},
    ]
    v_minus = lineup.diff_views("-y")
    assert v_minus == [
        {"name": "front", "dir": [0.0, 1.0, 0.0]},
        {"name": "three_quarter", "dir": [0.55, 0.75, -0.35]},
        {"name": "side", "dir": [1.0, 0.0, 0.0]},
    ]
    assert lineup.diff_views("minus-y") == v_minus

    # Asymmetric one-sided revision: body [-0.2..0.2] vs body + side handle extending to +0.5
    st_before = {"bounds_min": [-0.2, -0.2, 0.0], "bounds_max": [0.2, 0.2, 1.0]}
    st_after = {"bounds_min": [-0.2, -0.2, 0.05], "bounds_max": [0.5, 0.2, 1.0]}
    framing = lineup.compute_diff_framing(st_before, st_after)
    assert framing["before_offset"] == [0.0, 0.0, 0.0]
    assert framing["after_offset"] == [0.0, 0.0, 0.0]
    assert framing["bounds_min"] == pytest.approx([-0.2, -0.2, 0.0])
    assert framing["bounds_max"] == pytest.approx([0.5, 0.2, 1.0])


def test_diff_glb_auto_render_mocked_and_blender_missing(tmp_path, monkeypatch, capsys):
    pytest.importorskip("PIL")
    from PIL import Image, ImageDraw

    a = _make_box_glb(tmp_path / "before.glb", size=(0.4, 0.4, 1.0), region="wood")
    b = _make_box_glb(
        tmp_path / "after.glb",
        size=(0.4, 0.4, 1.0),
        region="wood",
        extra_part={
            "id": "handle",
            "part": "block",
            "size": [0.3, 0.1, 0.2],
            "at": "world",
            "offset": [0.35, 0.0, 0.4],
            "region": "metal",
        },
    )

    captured_jobs: list[dict] = []
    captured_workdirs: list[Path] = []
    mode = {"rc": 0, "ok": True}

    monkeypatch.setattr(blender_run, "find", lambda configured=None: "fake-blender")

    def fake_run(exe, script, args, timeout=300.0):
        assert exe == "fake-blender"
        assert Path(script).name == "lineup_job.py"
        job = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        captured_jobs.append(job)
        work_dir = Path(job["out_dir"])
        captured_workdirs.append(work_dir)
        if mode["rc"] != 0:
            return subprocess.CompletedProcess([], mode["rc"], "diff blender crash", None)
        files = []
        for view in job["views"]:
            vname = view["name"]
            im_b = Image.new("RGB", (64, 64), (50, 50, 50))
            ImageDraw.Draw(im_b).rectangle([16, 16, 44, 52], fill=(200, 140, 60))
            im_b.save(work_dir / f"before_{vname}.png")
            files.append(f"before_{vname}.png")

            im_a = Image.new("RGB", (64, 64), (50, 50, 50))
            ImageDraw.Draw(im_a).rectangle([16, 16, 54, 52], fill=(200, 140, 60))
            im_a.save(work_dir / f"after_{vname}.png")
            files.append(f"after_{vname}.png")

        res = {"ok": mode["ok"], "files": files, "error": None if mode["ok"] else "diff render error"}
        (work_dir / "result.json").write_text(json.dumps(res), encoding="utf-8")
        return subprocess.CompletedProcess([], 0, "ok", None)

    monkeypatch.setattr(blender_run, "run", fake_run)

    out_png = tmp_path / "sub" / "diff.png"
    res = lineup.diff_assets(a, b, out_path=out_png, engine="workbench", size=256, front="-y")
    assert out_png.is_file()
    assert res["out"] == str(out_png)
    assert set(res["views"].keys()) == {"front", "three_quarter", "side"}
    for vname in ("front", "three_quarter", "side"):
        assert 0.0 < res["views"][vname]["rgb_l1"] < 1.0
        assert 0.0 < res["views"][vname]["mask_iou"] < 1.0

    job = captured_jobs[-1]
    assert job["mode"] == "diff"
    assert job["out_dir"]
    assert job["size"] == 256
    assert job["engine"] == "workbench"
    assert job["views"] == lineup.diff_views("-y")
    assert [x["name"] for x in job["assets"]] == ["before", "after"]
    assert job["assets"][0]["offset"] == [0.0, 0.0, 0.0]
    assert job["assets"][1]["offset"] == [0.0, 0.0, 0.0]
    assert job["bounds_min"] == pytest.approx([-0.2, -0.2, 0.0], abs=1e-4)
    assert job["bounds_max"] == pytest.approx([0.5, 0.2, 1.0], abs=1e-4)
    assert not captured_workdirs[-1].exists()

    # Non-zero exit and ok=False return CLI exit 1
    mode["ok"] = False
    assert cli.main(["diff", str(a), str(b), "--out", str(out_png)]) == 1
    assert "diff render error" in capsys.readouterr().out
    mode["ok"] = True

    mode["rc"] = 2
    assert cli.main(["diff", str(a), str(b), "--out", str(out_png)]) == 1
    assert "diff blender crash" in capsys.readouterr().out
    mode["rc"] = 0

    # BlenderMissing raises cleanly via CLI (exit 1)
    def missing_blender(configured=None):
        raise blender_run.BlenderMissing("Blender not found")

    monkeypatch.setattr(blender_run, "find", missing_blender)
    assert cli.main(["diff", str(a), str(b), "--out", str(out_png)]) == 1
    out_msg = capsys.readouterr().out
    assert "error:" in out_msg and "Blender not found" in out_msg


def _has_blender() -> bool:
    try:
        blender_run.find()
        return True
    except blender_run.BlenderMissing:
        return False


@pytest.mark.skipif(not _has_blender(), reason="Blender not installed")
def test_diff_glb_auto_render_live_blender_smoke(tmp_path, capsys):
    pytest.importorskip("PIL")

    a = _make_box_glb(tmp_path / "small.glb", size=(0.4, 0.4, 0.8), region="wood")
    b = _make_box_glb(tmp_path / "large.glb", size=(0.8, 0.8, 1.2), region="wood")
    diff_png = tmp_path / "diff.png"

    rc = cli.main(
        ["diff", str(a), str(b), "--out", str(diff_png), "--engine", "workbench", "--size", "128", "--json"]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert diff_png.is_file()
    assert set(payload["views"].keys()) == {"front", "three_quarter", "side"}
    assert payload["views"]["three_quarter"]["mask_iou"] < 0.90
    assert payload["views"]["three_quarter"]["rgb_l1"] > 0.0


def test_diff_build_dirs_and_mismatched_images_with_pillow(tmp_path, capsys):
    pytest.importorskip("PIL")
    from PIL import Image, ImageDraw

    # (b) Two build dirs with model.glb (different bytes via smooth flag) and partial renders
    d1 = tmp_path / "build_before"
    d2 = tmp_path / "build_after"
    (d1 / "renders").mkdir(parents=True)
    (d2 / "renders").mkdir(parents=True)
    _make_box_glb(d1 / "model.glb", size=(0.5, 0.5, 1.0), smooth=False)
    _make_box_glb(d2 / "model.glb", size=(0.5, 0.5, 1.0), smooth=True)

    for view_name, shift in (("front", 0), ("three_quarter", 10)):
        im1 = Image.new("RGB", (100, 100), (40, 40, 40))
        ImageDraw.Draw(im1).rectangle([20, 20, 70, 70], fill=(220, 180, 60))
        im1.save(d1 / "renders" / f"{view_name}.png")

        im2 = Image.new("RGB", (100, 100), (40, 40, 40))
        ImageDraw.Draw(im2).rectangle([20 + shift, 20, 70 + shift, 70], fill=(220, 180, 60))
        im2.save(d2 / "renders" / f"{view_name}.png")

    # Only d1 has side.png -> must be skipped cleanly
    Image.new("RGB", (100, 100), (40, 40, 40)).save(d1 / "renders" / "side.png")

    diff_png = tmp_path / "diff_sheet.png"
    rc = cli.main(["diff", str(d1), str(d2), "--out", str(diff_png), "--json"])
    assert rc == 0
    res = json.loads(capsys.readouterr().out)
    assert res["metrics"]["glb_changed"] is True
    assert res["metrics"]["hash_source"] == "glb"
    assert set(res["views"].keys()) == {"front", "three_quarter"}
    assert res["views"]["front"] == {"rgb_l1": 0.0, "mask_iou": 1.0}
    assert res["views"]["three_quarter"]["rgb_l1"] > 0.0
    assert 0.0 < res["views"]["three_quarter"]["mask_iou"] < 1.0
    assert diff_png.is_file()
    im_with_ov = Image.open(diff_png)

    # blend=0.0 omits overlay column (narrower width)
    diff_no_ov = tmp_path / "diff_no_ov.png"
    res_no_ov = lineup.diff_assets(d1, d2, out_path=diff_no_ov, blend=0.0)
    assert res_no_ov["out"] == str(diff_no_ov)
    im_no_ov = Image.open(diff_no_ov)
    assert im_no_ov.width < im_with_ov.width
    assert im_no_ov.height == im_with_ov.height

    # (c) Mismatched aspect-ratio PNGs (100x100 vs 300x100) + aspect-preserving overlay check
    p_sq = tmp_path / "sq.png"
    p_wide = tmp_path / "wide.png"
    Image.new("RGB", (100, 100), (200, 40, 40)).save(p_sq)
    Image.new("RGB", (300, 100), (255, 255, 255)).save(p_wide)

    out_mis = tmp_path / "mis_diff.png"
    res_mis = lineup.diff_assets(p_wide, p_sq, out_path=out_mis, blend=0.5)
    assert res_mis["metrics"] is None
    assert set(res_mis["views"].keys()) == {"image"}
    assert "rgb_l1" in res_mis["views"]["image"] and "mask_iou" in res_mis["views"]["image"]
    im_mis = Image.open(out_mis)
    # In overlay panel (rightmost 300x100 panel), p_sq (100x100) is centered without stretching:
    # left/right margins blend p_wide(255,255,255) with sheet.BG, center blends p_wide with p_sq(200,40,40)
    pad = 10
    ov_x0 = im_mis.width - pad - 300
    ov_y = pad + sheet.LABEL_H + 50
    margin_px = im_mis.getpixel((ov_x0 + 10, ov_y))
    center_px = im_mis.getpixel((ov_x0 + 150, ov_y))
    expected_margin = tuple(round((255 + sheet.BG[i]) * 0.5) for i in range(3))
    expected_center = tuple(round((255 + (200, 40, 40)[i]) * 0.5) for i in range(3))
    for ch in range(3):
        assert abs(margin_px[ch] - expected_margin[ch]) <= 1
        assert abs(center_px[ch] - expected_center[ch]) <= 1

    # RGBA alpha foreground mask_iou
    rgba1 = Image.new("RGBA", (60, 60), (0, 0, 0, 0))
    ImageDraw.Draw(rgba1).rectangle([10, 10, 39, 39], fill=(200, 200, 200, 255))
    rgba2 = Image.new("RGBA", (60, 60), (0, 0, 0, 0))
    ImageDraw.Draw(rgba2).rectangle([10, 10, 39, 39], fill=(100, 100, 100, 255))
    p_a1, p_a2 = tmp_path / "a1.png", tmp_path / "a2.png"
    rgba1.save(p_a1)
    rgba2.save(p_a2)
    res_alpha = lineup.diff_assets(p_a1, p_a2)
    assert res_alpha["views"]["image"]["mask_iou"] == 1.0
    assert res_alpha["views"]["image"]["rgb_l1"] > 0.0


# ---------------------------------------------------------------------------
# 8. Guide documentation & caps
# ---------------------------------------------------------------------------


def test_guide_mentions_lineup_and_diff_within_caps():
    all_text = guide.render_guide(topic="all")
    props_text = guide.render_guide(topic="props")

    for text in (all_text, props_text):
        assert "foundry lineup" in text
        assert "foundry diff" in text

    assert len(all_text.splitlines()) <= 118
    assert len(all_text) <= 10_500
    assert len(props_text) <= 6_500
