"""Pure-Python unit tests for `foundry/glb.py` and the `--export-only` fast-path."""

from __future__ import annotations

import builtins
import io
import json
import math
import struct
from pathlib import Path

import pytest

from foundry import blender_run, build as builder, geom, glb, profile as prof, recipe as rec
from foundry.anim.check import read_glb_json
from foundry.recipe import Assembly
from foundry.vec import Frame

ROOT = Path(__file__).resolve().parent.parent


def _parse_glb(data: bytes) -> tuple[dict, bytes]:
    assert len(data) >= 20
    magic, version, total_len = struct.unpack_from("<III", data, 0)
    assert magic == glb.GLB_MAGIC
    assert version == 2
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


def _read_accessor(doc: dict, bin_bytes: bytes, acc_idx: int) -> list:
    acc = doc["accessors"][acc_idx]
    bv = doc["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc["count"]
    ctype = acc["componentType"]
    atype = acc["type"]
    fmt_char = {5123: "H", 5125: "I", 5126: "f"}[ctype]
    n_comp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[atype]
    stride = struct.calcsize(fmt_char) * n_comp
    assert offset % 4 == 0
    assert offset + count * stride <= len(bin_bytes)
    vals = struct.unpack_from(f"<{count * n_comp}{fmt_char}", bin_bytes, offset)
    if n_comp == 1:
        return list(vals)
    return [tuple(vals[i : i + n_comp]) for i in range(0, len(vals), n_comp)]


def _quat_to_mat3(q: list[float]) -> tuple[tuple[float, float, float], ...]:
    x, y, z, w = q
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
        (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
        (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
    )


def _example_recipes() -> list[Path]:
    paths = sorted(ROOT.glob("examples/*/*.json"))
    assert paths, "expected example recipes under examples/*/*.json"
    return paths


@pytest.mark.parametrize("recipe_path", _example_recipes(), ids=lambda p: p.relative_to(ROOT).as_posix())
def test_all_example_recipes_export_valid_glb(recipe_path: Path, tmp_path: Path):
    recipe = rec.load(recipe_path)
    asm = rec.assemble(recipe)
    out_glb = tmp_path / "model.glb"
    glb.export_glb(asm, out_glb)

    raw = out_glb.read_bytes()
    doc, bin_bytes = _parse_glb(raw)
    assert read_glb_json(out_glb) == doc
    assert doc["asset"]["version"] == "2.0"
    assert doc["scene"] == 0
    assert doc["scenes"] == [{"nodes": [0]}]
    assert doc["buffers"] == [{"byteLength": len(bin_bytes)}]

    for bv in doc["bufferViews"]:
        assert bv["byteOffset"] % 4 == 0
        assert bv["byteOffset"] + bv["byteLength"] <= len(bin_bytes)

    prims = doc["meshes"][0]["primitives"]
    assert len(prims) == len(set(asm.mesh.regions))

    total_tris = 0
    for prim in prims:
        attrs = prim["attributes"]
        pos = _read_accessor(doc, bin_bytes, attrs["POSITION"])
        nrm = _read_accessor(doc, bin_bytes, attrs["NORMAL"])
        uv = _read_accessor(doc, bin_bytes, attrs["TEXCOORD_0"])
        idx = _read_accessor(doc, bin_bytes, prim["indices"])
        assert len(pos) == len(nrm) == len(uv)
        assert len(idx) % 3 == 0
        total_tris += len(idx) // 3
        assert all(0 <= i < len(pos) for i in idx)

        pos_acc = doc["accessors"][attrs["POSITION"]]
        for axis in range(3):
            vals = [p[axis] for p in pos]
            assert pos_acc["min"][axis] == pytest.approx(min(vals), abs=1e-6)
            assert pos_acc["max"][axis] == pytest.approx(max(vals), abs=1e-6)
        for nx, ny, nz in nrm:
            assert math.sqrt(nx * nx + ny * ny + nz * nz) == pytest.approx(1.0, abs=1e-5)

    assert total_tris == len(asm.mesh.faces)


def test_yup_vertex_winding_and_socket_transforms():
    # Single outward-facing triangle in Z-up: (0,0,0), (1,0,0), (0,2,3)
    mesh = geom.Mesh(
        verts=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 2.0, 3.0)],
        faces=[(0, 1, 2)],
        regions=["base"],
    )
    sockets = {
        "ident": Frame(origin=(1.0, 2.0, 3.0)),
        "turn90": Frame(origin=(0.5, -1.0, 2.5)).turned(90.0),
        "turn180": Frame(origin=(0.0, 0.0, 1.0)).turned(180.0),
        "tilted": Frame(origin=(-0.2, 0.4, 0.6)).rotated(35.0, -25.0, 50.0),
    }
    asm = Assembly(name="tri", family="prop", mesh=mesh, sockets=sockets)
    doc, bin_bytes = _parse_glb(glb.write_glb(asm))

    prim = doc["meshes"][0]["primitives"][0]
    pos = _read_accessor(doc, bin_bytes, prim["attributes"]["POSITION"])
    nrm = _read_accessor(doc, bin_bytes, prim["attributes"]["NORMAL"])
    idx = _read_accessor(doc, bin_bytes, prim["indices"])

    # Z-up (x, y, z) -> Y-up (x, z, -y)
    tri_pos = [pos[i] for i in idx]
    assert tri_pos[0] == pytest.approx((0.0, 0.0, 0.0))
    assert tri_pos[1] == pytest.approx((1.0, 0.0, 0.0))
    assert tri_pos[2] == pytest.approx((0.0, 3.0, -2.0))

    # Outward CCW winding preserved: cross(p1 - p0, p2 - p0) aligns with exported NORMAL
    e1 = tuple(tri_pos[1][k] - tri_pos[0][k] for k in range(3))
    e2 = tuple(tri_pos[2][k] - tri_pos[0][k] for k in range(3))
    cx = (e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0])
    clen = math.sqrt(sum(c * c for c in cx))
    expected_nrm = tuple(c / clen for c in cx)
    for n in nrm:
        assert n == pytest.approx(expected_nrm, abs=1e-5)

    root = doc["nodes"][0]
    assert root["name"] == "tri"
    assert root["mesh"] == 0
    assert len(root["children"]) == len(sockets)

    m_yup = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0))
    m_yup_t = ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0))
    nodes_by_name = {doc["nodes"][ci]["name"]: doc["nodes"][ci] for ci in root["children"]}

    for sname, frame in sockets.items():
        node = nodes_by_name[f"socket_{sname}"]
        assert node["translation"] == pytest.approx([frame.origin[0], frame.origin[2], -frame.origin[1]], abs=1e-6)
        q = node["rotation"]
        assert len(q) == 4
        assert q[3] >= 0.0
        assert math.sqrt(sum(c * c for c in q)) == pytest.approx(1.0, abs=1e-6)

        r_zup = (
            (frame.x[0], frame.y[0], frame.z[0]),
            (frame.x[1], frame.y[1], frame.z[1]),
            (frame.x[2], frame.y[2], frame.z[2]),
        )
        expected_r = glb._mat3_mul(glb._mat3_mul(m_yup, r_zup), m_yup_t)
        got_r = _quat_to_mat3(q)
        for row in range(3):
            assert got_r[row] == pytest.approx(expected_r[row], abs=1e-6)


def test_flat_smooth_and_smooth_angle_normals():
    # Pure 8-vertex, 12-triangle unit cube (90-degree edges everywhere)
    verts = [
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 1.0), (0.0, 1.0, 1.0),
    ]
    faces = [
        (0, 2, 1), (0, 3, 2),  # bottom (-z)
        (4, 5, 6), (4, 6, 7),  # top (+z)
        (0, 1, 5), (0, 5, 4),  # front (-y)
        (2, 3, 7), (2, 7, 6),  # back (+y)
        (0, 4, 7), (0, 7, 3),  # left (-x)
        (1, 2, 6), (1, 6, 5),  # right (+x)
    ]
    cube_mesh = geom.Mesh(
        verts=verts,
        faces=faces,
        regions=["base"] * len(faces),
        uvs=[(0.5, 0.5)] * len(verts),
    )
    cube_asm = Assembly("cube", "prop", cube_mesh)

    doc_flat, bin_flat = _parse_glb(glb.write_glb(cube_asm, smooth=False))
    nrm_flat = _read_accessor(doc_flat, bin_flat, doc_flat["meshes"][0]["primitives"][0]["attributes"]["NORMAL"])
    assert len(nrm_flat) == 24
    for nx, ny, nz in nrm_flat:
        assert sorted(abs(c) for c in (nx, ny, nz)) == pytest.approx([0.0, 0.0, 1.0], abs=1e-5)

    doc_smooth, bin_smooth = _parse_glb(glb.write_glb(cube_asm, smooth=True))
    prim_s = doc_smooth["meshes"][0]["primitives"][0]
    pos_smooth = _read_accessor(doc_smooth, bin_smooth, prim_s["attributes"]["POSITION"])
    nrm_smooth = _read_accessor(doc_smooth, bin_smooth, prim_s["attributes"]["NORMAL"])
    assert len(nrm_smooth) == 8
    inv_sqrt3 = 1.0 / math.sqrt(3.0)
    for (px, py, pz), (nx, ny, nz) in zip(pos_smooth, nrm_smooth):
        assert math.sqrt(nx * nx + ny * ny + nz * nz) == pytest.approx(1.0, abs=1e-5)
        assert min(abs(nx), abs(ny), abs(nz)) > 0.3
        # Corner (0,0,0) touches 2 triangles on each of -x, -y, -z -> equal area weight -> (-1, -1, +1)/sqrt(3) in Y-up
        if (px, py, pz) == (0.0, 0.0, 0.0):
            assert (nx, ny, nz) == pytest.approx((-inv_sqrt3, -inv_sqrt3, inv_sqrt3), abs=1e-5)

    # smooth_angle=30 keeps 90-degree cube edges sharp (same as flat)
    doc_ang30, bin_ang30 = _parse_glb(glb.write_glb(cube_asm, smooth_angle=30.0))
    nrm_ang30 = _read_accessor(doc_ang30, bin_ang30, doc_ang30["meshes"][0]["primitives"][0]["attributes"]["NORMAL"])
    assert len(nrm_ang30) == 24
    for nx, ny, nz in nrm_ang30:
        assert sorted(abs(c) for c in (nx, ny, nz)) == pytest.approx([0.0, 0.0, 1.0], abs=1e-5)

    # 12-sided cylinder: 30-degree side dihedral, 90-degree cap dihedral -> smooth_angle=60 smooths sides, splits caps
    cyl_recipe = {
        "family": "prop",
        "name": "cyl",
        "parts": [{"id": "c", "part": "lathe", "sides": 12, "profile": [[0.5, 0.0], [0.5, 1.0]]}],
    }
    cyl_asm = rec.assemble(cyl_recipe)
    cyl_asm.mesh.uvs = [(0.5, 0.5)] * len(cyl_asm.mesh.verts)
    doc_cyl, bin_cyl = _parse_glb(glb.write_glb(cyl_asm, smooth_angle=60.0))
    nrm_cyl = _read_accessor(doc_cyl, bin_cyl, doc_cyl["meshes"][0]["primitives"][0]["attributes"]["NORMAL"])
    cap_normals = [n for n in nrm_cyl if abs(n[1]) > 0.99]
    side_normals = [n for n in nrm_cyl if abs(n[1]) < 0.01]
    assert len(cap_normals) > 0
    assert len(side_normals) == 24  # 12 top ring + 12 bottom ring deduplicated smoothly
    assert len(cap_normals) + len(side_normals) == len(nrm_cyl)


def test_vertex_colors_color0_present_and_omitted():
    mesh = geom.Mesh(
        verts=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
        faces=[(0, 1, 2)],
        regions=["base"],
    )
    asm_no_col = Assembly("plain", "prop", mesh)
    doc_plain, _ = _parse_glb(glb.write_glb(asm_no_col))
    assert "COLOR_0" not in doc_plain["meshes"][0]["primitives"][0]["attributes"]

    mesh_col = geom.Mesh(
        verts=list(mesh.verts),
        faces=list(mesh.faces),
        regions=list(mesh.regions),
        colors=[(1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 0.5), (0.0, 0.0, 1.0, 0.25)],
    )
    doc_col, bin_col = _parse_glb(glb.write_glb(Assembly("colored", "prop", mesh_col)))
    prim = doc_col["meshes"][0]["primitives"][0]
    assert "COLOR_0" in prim["attributes"]
    cols = _read_accessor(doc_col, bin_col, prim["attributes"]["COLOR_0"])
    idx = _read_accessor(doc_col, bin_col, prim["indices"])
    assert [cols[i] for i in idx] == pytest.approx([
        (1.0, 0.0, 0.0, 1.0),
        (0.0, 1.0, 0.0, 0.5),
        (0.0, 0.0, 1.0, 0.25),
    ])


def test_explicit_vs_box_uvs_and_uv_scale_with_v_flip():
    # Two triangles: face 0 has explicit UVs, face 1 has a None vertex -> falls back to box_uvs
    mesh = geom.Mesh(
        verts=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0)],
        faces=[(0, 1, 2), (1, 3, 2)],
        regions=["stone", "stone"],
        uvs=[(0.1, 0.2), (0.4, 0.6), (0.2, 0.8), None],
    )
    asm = Assembly("uv_test", "prop", mesh)
    raw = glb.write_glb(
        asm,
        region_materials={"stone": {"uv_scale": [2.0, 3.0]}},
        user_region_materials=["stone"],
    )
    doc, bin_bytes = _parse_glb(raw)
    prim = doc["meshes"][0]["primitives"][0]
    uvs = _read_accessor(doc, bin_bytes, prim["attributes"]["TEXCOORD_0"])
    idx = _read_accessor(doc, bin_bytes, prim["indices"])

    # Face 0: explicit UVs scaled by (2, 3) and V flipped as (1.0 - v * sy)
    f0_uvs = [uvs[i] for i in idx[:3]]
    f0_exp = [
        (0.1 * 2.0, 1.0 - 0.2 * 3.0),
        (0.4 * 2.0, 1.0 - 0.6 * 3.0),
        (0.2 * 2.0, 1.0 - 0.8 * 3.0),
    ]
    for got, exp in zip(f0_uvs, f0_exp):
        assert got == pytest.approx(exp, abs=1e-5)

    # Face 1: box_uvs fallback scaled by (2, 3) and V flipped
    box = geom.box_uvs(mesh)[1]
    f1_uvs = [uvs[i] for i in idx[3:6]]
    for got, (u, v) in zip(f1_uvs, box):
        assert got == pytest.approx((u * 2.0, 1.0 - v * 3.0), abs=1e-5)


def test_materials_default_vs_user_pbr_extensions_and_textures(tmp_path: Path):
    PIL_Image = pytest.importorskip("PIL.Image")

    albedo_p = tmp_path / "albedo.png"
    normal_p = tmp_path / "normal.png"
    rough_p = tmp_path / "rough.png"
    PIL_Image.new("RGB", (2, 2), (200, 100, 50)).save(albedo_p, format="PNG")
    PIL_Image.new("RGB", (2, 2), (128, 128, 255)).save(normal_p, format="PNG")
    r_img = PIL_Image.new("L", (2, 2))
    r_img.putdata([20, 90, 160, 240])
    r_img.save(rough_p, format="PNG")

    mesh = geom.Mesh(
        verts=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
        faces=[(0, 1, 2)] * 5,
        regions=["metal", "wood", "rune", "glass", "textured"],
    )
    asm = Assembly("mats", "prop", mesh)
    rm = {
        "metal": {"base": [0.0, 0.0, 0.0], "metallic": 0.1},  # NOT in user_region_materials -> must be ignored
        "rune": {
            "base": [0.1, 0.2, 0.9],
            "metallic": 0.0,
            "rough_min": 0.2,
            "rough_max": 0.6,
            "emission": [0.0, 0.8, 1.0],
            "emission_strength": 3.5,
            "coat_weight": 0.75,
        },
        "glass": {
            "base": [0.7, 0.9, 1.0],
            "alpha": 0.4,
            "alpha_mode": "MASK",
            "alpha_cutoff": 0.35,
            "double_sided": True,
            "emission": [0.2, 0.4, 0.6],
            "emission_strength": 0.5,
            "coat_weight": 0.0,
        },
        "textured": {
            "tint": [0.8, 0.9, 1.0],
            "metallic": 0.25,
            "roughness": 0.5,
            "texture": str(albedo_p),
            "normal_map": str(normal_p),
            "roughness_map": str(rough_p),
            "alpha_mode": "BLEND",
        },
    }
    raw = glb.write_glb(
        asm,
        region_tints={"metal": [0.7, 0.72, 0.75], "wood": [0.5, 0.3, 0.2]},
        region_materials=rm,
        user_region_materials=["rune", "glass", "textured"],
    )
    doc, bin_bytes = _parse_glb(raw)
    mats = {m["name"]: m for m in doc["materials"]}

    assert sorted(doc["extensionsUsed"]) == [
        "KHR_materials_clearcoat",
        "KHR_materials_emissive_strength",
    ]

    # Default metal & wood (not in user_region_materials)
    assert mats["metal"]["pbrMetallicRoughness"]["baseColorFactor"] == pytest.approx([0.7, 0.72, 0.75, 1.0])
    assert mats["metal"]["pbrMetallicRoughness"]["metallicFactor"] == pytest.approx(0.68)
    assert mats["metal"]["pbrMetallicRoughness"]["roughnessFactor"] == pytest.approx(0.34)
    assert mats["wood"]["pbrMetallicRoughness"]["metallicFactor"] == pytest.approx(0.0)
    assert mats["wood"]["pbrMetallicRoughness"]["roughnessFactor"] == pytest.approx(0.72)

    # User rune: rough midpoint, emissive strength extension, clearcoat extension
    rune = mats["rune"]
    assert rune["pbrMetallicRoughness"]["roughnessFactor"] == pytest.approx(0.4)
    assert rune["emissiveFactor"] == pytest.approx([0.0, 0.8, 1.0])
    assert rune["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"] == pytest.approx(3.5)
    assert rune["extensions"]["KHR_materials_clearcoat"]["clearcoatFactor"] == pytest.approx(0.75)

    # User glass: MASK + cutoff, doubleSided, scaled emissive (<=1 -> no extension), coat_weight=0 omitted
    glass = mats["glass"]
    assert glass["alphaMode"] == "MASK"
    assert glass["alphaCutoff"] == pytest.approx(0.35)
    assert glass["doubleSided"] is True
    assert glass["emissiveFactor"] == pytest.approx([0.1, 0.2, 0.3])
    assert "extensions" not in glass

    # User textured: embedded albedo, normal, and repacked roughness (R=0, G=gray, B=255, roughnessFactor=1.0)
    tex_mat = mats["textured"]
    assert tex_mat["alphaMode"] == "BLEND"
    assert tex_mat["pbrMetallicRoughness"]["baseColorFactor"] == pytest.approx([0.8, 0.9, 1.0, 1.0])
    assert tex_mat["pbrMetallicRoughness"]["metallicFactor"] == pytest.approx(0.25)
    assert tex_mat["pbrMetallicRoughness"]["roughnessFactor"] == pytest.approx(1.0)
    assert "baseColorTexture" in tex_mat["pbrMetallicRoughness"]
    assert "metallicRoughnessTexture" in tex_mat["pbrMetallicRoughness"]
    assert "normalTexture" in tex_mat
    assert len(doc["images"]) == 3
    assert len(doc["textures"]) == 3
    assert len(doc["samplers"]) == 1

    mr_tex_idx = tex_mat["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"]
    mr_img_idx = doc["textures"][mr_tex_idx]["source"]
    mr_bv = doc["bufferViews"][doc["images"][mr_img_idx]["bufferView"]]
    mr_png = bin_bytes[mr_bv["byteOffset"] : mr_bv["byteOffset"] + mr_bv["byteLength"]]
    with PIL_Image.open(io.BytesIO(mr_png)) as decoded:
        assert decoded.mode == "RGB"
        assert decoded.tobytes() == bytes([0, 20, 255, 0, 90, 255, 0, 160, 255, 0, 240, 255])


def test_indices_switch_from_u16_to_u32_at_65535_verts():
    # Small mesh -> UNSIGNED_SHORT (5123)
    small = Assembly(
        "small",
        "prop",
        geom.Mesh(verts=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)], faces=[(0, 1, 2)], regions=["base"]),
    )
    doc_s, _ = _parse_glb(glb.write_glb(small))
    idx_acc_s = doc_s["accessors"][doc_s["meshes"][0]["primitives"][0]["indices"]]
    assert idx_acc_s["componentType"] == glb.COMPONENT_UNSIGNED_SHORT

    # 65535 distinct vertices (21845 disjoint triangles) -> UNSIGNED_INT (5125)
    n_tris = 21845  # 21845 * 3 = 65535
    verts = []
    faces = []
    for i in range(n_tris):
        x = float(i)
        b = i * 3
        verts.append((x, 0.0, 0.0))
        verts.append((x + 0.5, 0.0, 0.0))
        verts.append((x, 0.5, 0.0))
        faces.append((b, b + 1, b + 2))
    large = Assembly("large", "prop", geom.Mesh(verts=verts, faces=faces, regions=["base"] * n_tris))
    doc_l, bin_l = _parse_glb(glb.write_glb(large))
    prim_l = doc_l["meshes"][0]["primitives"][0]
    idx_acc_l = doc_l["accessors"][prim_l["indices"]]
    assert idx_acc_l["componentType"] == glb.COMPONENT_UNSIGNED_INT
    assert idx_acc_l["count"] == 65535
    decoded_idx = _read_accessor(doc_l, bin_l, prim_l["indices"])
    assert max(decoded_idx) == 65534


def test_fast_path_skips_blender_when_blender_missing(tmp_path: Path, monkeypatch):
    r = {"family": "prop", "name": "box", "parts": [{"id": "b", "part": "block"}]}
    p = prof.Profile(root=tmp_path, catalog=tmp_path / "cat")

    def boom(_=None):
        raise blender_run.BlenderMissing("no blender installed")

    monkeypatch.setattr(builder.blender_run, "find", boom)
    monkeypatch.setattr(builder.blender_run, "run_job", boom)

    rep = builder.build(r, tmp_path / "out", p, render=True, export_only=True)
    assert rep["ok"] is True
    assert rep["blender_ok"] is True
    assert rep["uv"] is True
    assert rep["files"] == ["model.glb"]
    assert "sheet" not in rep
    out_glb = tmp_path / "out" / "model.glb"
    assert out_glb.is_file()
    doc = read_glb_json(out_glb)
    assert doc["meshes"][0]["name"] == "box"


def test_can_fast_export_and_blender_fallbacks(tmp_path: Path, monkeypatch):
    r = {"family": "prop", "name": "box", "parts": [{"id": "b", "part": "block"}]}
    p = prof.Profile(root=tmp_path, catalog=tmp_path / "cat")
    asm = rec.assemble(r)
    base_fam = p.family("prop")

    assert builder.can_fast_export(asm, base_fam, export_only=True) is True
    assert builder.can_fast_export(asm, base_fam, export_only=False) is False
    assert builder.can_fast_export(asm, {**base_fam, "bake": True}, export_only=True) is False
    assert builder.can_fast_export(asm, {**base_fam, "bevel": 0.01}, export_only=True) is False
    assert builder.can_fast_export(asm, {**base_fam, "rig": "rig.glb"}, export_only=True) is False
    assert builder.can_fast_export(asm, {**base_fam, "skin_mode": "transfer"}, export_only=True) is False

    # Verify roughness_map fallback when Pillow cannot be imported
    rgh_file = tmp_path / "rgh.png"
    rgh_file.write_bytes(b"\x89PNG\r\n\x1a\n")
    fam_rgh = {
        **base_fam,
        "region_materials": {**base_fam["region_materials"], "base": {"roughness_map": str(rgh_file)}},
        "_user_region_materials": ["base"],
    }
    real_import = builtins.__import__

    def block_pil(name, *args, **kwargs):
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("Pillow blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_pil)
    assert builder.can_fast_export(asm, fam_rgh, export_only=True) is False
    monkeypatch.setattr(builtins, "__import__", real_import)

    # Verify build() actually routes bake/bevel/rig/skin_mode through Blender
    fake_rig = tmp_path / "rig.glb"
    fake_rig.write_bytes(b"glb")
    cases = [
        {"bake": True},
        {"bevel": 0.01},
        {"rig": str(fake_rig)},
        {"rig": str(fake_rig), "skin_mode": "transfer"},
    ]
    for i, overrides in enumerate(cases):
        called = []

        def fake_run_job(exe, job_path):
            job = json.loads(Path(job_path).read_text(encoding="utf-8"))
            called.append(job)
            (Path(job["out_dir"]) / "result.json").write_text(
                json.dumps({"ok": True, "files": ["model.glb"], "uv_layers": 1}),
                encoding="utf-8",
            )
            return type("P", (), {"stdout": "", "returncode": 0})()

        monkeypatch.setattr(builder.blender_run, "find", lambda _: "blender")
        monkeypatch.setattr(builder.blender_run, "run_job", fake_run_job)
        rep = builder.build(r, tmp_path / f"fb_{i}", p, render=True, bake_overrides=overrides, export_only=True)
        assert rep["ok"] is True
        assert len(called) == 1
        assert called[0]["export_only"] is True
        assert called[0]["views"] == []


def test_empty_mesh_raises():
    asm = Assembly("empty", "prop", geom.Mesh())
    with pytest.raises(ValueError, match="empty mesh"):
        glb.write_glb(asm)
