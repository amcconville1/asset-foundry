use std::collections::{BTreeSet, HashSet};
use std::path::PathBuf;

use foundry_core::geom::Mesh;
use foundry_core::glb::{
    self, BIN_CHUNK_TYPE, GLB_MAGIC, GLB_VERSION, GlbError, GlbMaterialSpec, JSON_CHUNK_TYPE,
    WriteGlbOpts,
};
use foundry_core::parts::PartRegistry;
use foundry_core::recipe::{self, Assembly};
use foundry_core::vec::{Frame, IDENTITY};
use serde_json::{Value, json};

fn examples_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("examples")
}

fn load_example(rel: &str) -> Value {
    let path = examples_dir().join(rel);
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    recipe::load_str(&raw, rel).unwrap()
}

fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn read_f32_le(b: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

struct ParsedGlb<'a> {
    doc: Value,
    bin: &'a [u8],
}

fn parse_and_validate_glb<'a>(bytes: &'a [u8], expected_name: &str) -> ParsedGlb<'a> {
    assert!(bytes.len() >= 20, "GLB too small");
    assert_eq!(read_u32_le(bytes, 0), GLB_MAGIC);
    assert_eq!(read_u32_le(bytes, 4), GLB_VERSION);
    let total_len = read_u32_le(bytes, 8) as usize;
    assert_eq!(total_len, bytes.len(), "GLB header total length mismatch");

    let json_len = read_u32_le(bytes, 12) as usize;
    assert_eq!(read_u32_le(bytes, 16), JSON_CHUNK_TYPE);
    assert_eq!(json_len % 4, 0, "JSON chunk not 4-byte aligned");
    let json_end = 20 + json_len;
    assert!(json_end <= bytes.len());

    let doc: Value = serde_json::from_slice(&bytes[20..json_end]).unwrap();
    assert_eq!(doc["asset"]["version"], "2.0");

    // Verify space padding at end of JSON chunk
    let trimmed = std::str::from_utf8(&bytes[20..json_end])
        .unwrap()
        .trim_end_matches(' ');
    assert!(
        bytes[20 + trimmed.len()..json_end]
            .iter()
            .all(|&b| b == b' '),
        "JSON chunk padding must be 0x20 spaces"
    );

    let bin = if json_end < bytes.len() {
        assert!(json_end + 8 <= bytes.len());
        let bin_len = read_u32_le(bytes, json_end) as usize;
        assert_eq!(read_u32_le(bytes, json_end + 4), BIN_CHUNK_TYPE);
        assert_eq!(bin_len % 4, 0, "BIN chunk not 4-byte aligned");
        assert_eq!(json_end + 8 + bin_len, bytes.len());
        assert_eq!(
            doc["buffers"][0]["byteLength"].as_u64().unwrap() as usize,
            bin_len
        );
        &bytes[json_end + 8..bytes.len()]
    } else {
        &[]
    };

    assert_eq!(glb::read_glb_json(bytes).unwrap(), doc);

    // Validate accessors, bounds, unit normals, and indices
    let bvs = doc["bufferViews"].as_array().unwrap();
    let accs = doc["accessors"].as_array().unwrap();

    for bv in bvs {
        let off = bv["byteOffset"].as_u64().unwrap() as usize;
        let len = bv["byteLength"].as_u64().unwrap() as usize;
        assert_eq!(off % 4, 0, "bufferView byteOffset must be 4-byte aligned");
        assert!(off + len <= bin.len(), "bufferView out of bounds");
    }

    let meshes = doc["meshes"].as_array().unwrap();
    assert_eq!(meshes.len(), 1);
    assert_eq!(meshes[0]["name"], expected_name);
    let prims = meshes[0]["primitives"].as_array().unwrap();
    assert!(!prims.is_empty());

    for prim in prims {
        let attrs = &prim["attributes"];
        let pos_idx = attrs["POSITION"].as_u64().unwrap() as usize;
        let nrm_idx = attrs["NORMAL"].as_u64().unwrap() as usize;
        let uv_idx = attrs["TEXCOORD_0"].as_u64().unwrap() as usize;

        let pos_acc = &accs[pos_idx];
        let nrm_acc = &accs[nrm_idx];
        let uv_acc = &accs[uv_idx];

        let count = pos_acc["count"].as_u64().unwrap() as usize;
        assert!(count > 0);
        assert_eq!(nrm_acc["count"].as_u64().unwrap() as usize, count);
        assert_eq!(uv_acc["count"].as_u64().unwrap() as usize, count);

        // Verify POSITION min/max exact match
        let pos_bv = &bvs[pos_acc["bufferView"].as_u64().unwrap() as usize];
        let pos_off = pos_bv["byteOffset"].as_u64().unwrap() as usize;
        let mut actual_lo = [f32::INFINITY; 3];
        let mut actual_hi = [f32::NEG_INFINITY; 3];
        for i in 0..count {
            for c in 0..3 {
                let v = read_f32_le(bin, pos_off + i * 12 + c * 4);
                assert!(v.is_finite());
                actual_lo[c] = actual_lo[c].min(v);
                actual_hi[c] = actual_hi[c].max(v);
            }
        }
        for c in 0..3 {
            let dec_lo = pos_acc["min"][c].as_f64().unwrap() as f32;
            let dec_hi = pos_acc["max"][c].as_f64().unwrap() as f32;
            assert!((dec_lo - actual_lo[c]).abs() < 1e-6);
            assert!((dec_hi - actual_hi[c]).abs() < 1e-6);
        }

        // Verify NORMAL unit vectors
        let nrm_bv = &bvs[nrm_acc["bufferView"].as_u64().unwrap() as usize];
        let nrm_off = nrm_bv["byteOffset"].as_u64().unwrap() as usize;
        for i in 0..count {
            let nx = read_f32_le(bin, nrm_off + i * 12);
            let ny = read_f32_le(bin, nrm_off + i * 12 + 4);
            let nz = read_f32_le(bin, nrm_off + i * 12 + 8);
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            assert!((len - 1.0).abs() < 1e-4, "non-unit normal length {len}");
        }

        // Verify indices
        let idx_acc = &accs[prim["indices"].as_u64().unwrap() as usize];
        let icount = idx_acc["count"].as_u64().unwrap() as usize;
        assert_eq!(icount % 3, 0);
        let idx_bv = &bvs[idx_acc["bufferView"].as_u64().unwrap() as usize];
        let idx_off = idx_bv["byteOffset"].as_u64().unwrap() as usize;
        let ctype = idx_acc["componentType"].as_u64().unwrap();
        for i in 0..icount {
            let vi = match ctype {
                5123 => {
                    u16::from_le_bytes([bin[idx_off + i * 2], bin[idx_off + i * 2 + 1]]) as usize
                }
                5125 => read_u32_le(bin, idx_off + i * 4) as usize,
                other => panic!("unexpected index componentType {other}"),
            };
            assert!(vi < count);
        }
    }

    ParsedGlb { doc, bin }
}

fn read_vec3_accessor(parsed: &ParsedGlb<'_>, acc_idx: usize) -> Vec<[f32; 3]> {
    let acc = &parsed.doc["accessors"][acc_idx];
    let count = acc["count"].as_u64().unwrap() as usize;
    let bv = &parsed.doc["bufferViews"][acc["bufferView"].as_u64().unwrap() as usize];
    let off = bv["byteOffset"].as_u64().unwrap() as usize;
    (0..count)
        .map(|i| {
            [
                read_f32_le(parsed.bin, off + i * 12),
                read_f32_le(parsed.bin, off + i * 12 + 4),
                read_f32_le(parsed.bin, off + i * 12 + 8),
            ]
        })
        .collect()
}

fn read_vec2_accessor(parsed: &ParsedGlb<'_>, acc_idx: usize) -> Vec<[f32; 2]> {
    let acc = &parsed.doc["accessors"][acc_idx];
    let count = acc["count"].as_u64().unwrap() as usize;
    let bv = &parsed.doc["bufferViews"][acc["bufferView"].as_u64().unwrap() as usize];
    let off = bv["byteOffset"].as_u64().unwrap() as usize;
    (0..count)
        .map(|i| {
            [
                read_f32_le(parsed.bin, off + i * 8),
                read_f32_le(parsed.bin, off + i * 8 + 4),
            ]
        })
        .collect()
}

#[test]
fn write_glb_validates_across_all_example_recipes_and_sockets() {
    let reg = PartRegistry::with_builtins();
    let examples = [
        "armor/pauldron.json",
        "prop/bottle.json",
        "prop/pillar.json",
        "ruin/archway.json",
        "weapon/greatsword.json",
    ];

    for rel in examples {
        let r = load_example(rel);
        let asm = recipe::assemble(&r, &reg).unwrap();
        let bytes = glb::write_glb(&asm, &WriteGlbOpts::default()).unwrap();
        let parsed = parse_and_validate_glb(&bytes, &asm.name);

        // Materials in sorted region order
        let expected_regions: Vec<String> = asm
            .mesh
            .regions
            .iter()
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let mat_names: Vec<String> = parsed.doc["materials"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["name"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(mat_names, expected_regions, "{rel}: sorted material order");

        // Verify tri count summed across primitives equals asm.mesh.faces.len()
        let accs = parsed.doc["accessors"].as_array().unwrap();
        let total_tris: usize = parsed.doc["meshes"][0]["primitives"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| {
                accs[p["indices"].as_u64().unwrap() as usize]["count"]
                    .as_u64()
                    .unwrap() as usize
                    / 3
            })
            .sum();
        assert_eq!(total_tris, asm.mesh.faces.len(), "{rel}: tri count");

        // Verify sockets are children of root node 0 (not scene siblings)
        let scene_nodes = parsed.doc["scenes"][0]["nodes"].as_array().unwrap();
        assert_eq!(scene_nodes, &[json!(0)], "{rel}: only root node in scene");

        let nodes = parsed.doc["nodes"].as_array().unwrap();
        if !asm.sockets.is_empty() {
            let children: Vec<usize> = nodes[0]["children"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            assert_eq!(children.len(), asm.sockets.len());
            for (sock_name, frame) in &asm.sockets {
                let expected_node_name = format!("socket_{sock_name}");
                let s_idx = children
                    .iter()
                    .copied()
                    .find(|&idx| nodes[idx]["name"] == expected_node_name)
                    .unwrap_or_else(|| panic!("{rel}: missing {expected_node_name} child"));
                let s_node = &nodes[s_idx];
                assert!(s_node.get("mesh").is_none());
                let tr = s_node["translation"].as_array().unwrap();
                assert!((tr[0].as_f64().unwrap() - frame.origin[0]).abs() < 1e-6);
                assert!((tr[1].as_f64().unwrap() - frame.origin[2]).abs() < 1e-6);
                assert!((tr[2].as_f64().unwrap() + frame.origin[1]).abs() < 1e-6);

                let rot = s_node["rotation"].as_array().unwrap();
                let qlen = rot
                    .iter()
                    .map(|v| v.as_f64().unwrap().powi(2))
                    .sum::<f64>()
                    .sqrt();
                assert!((qlen - 1.0).abs() < 1e-6);
            }
        }
    }
}

#[test]
fn socket_similarity_transform_identity_and_turned_frames() {
    let mut asm = Assembly::new(
        "sock_test",
        "weapon",
        Mesh {
            verts: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            faces: vec![[0, 1, 2]],
            regions: vec!["metal".into()],
            colors: None,
            uvs: None,
        },
    );
    asm.sockets.insert("id".into(), IDENTITY);
    asm.sockets.insert(
        "turned90".into(),
        Frame::from_origin([1.0, 2.0, 3.0]).turned(90.0),
    );

    let bytes = glb::write_glb(&asm, &WriteGlbOpts::default()).unwrap();
    let doc = glb::read_glb_json(&bytes).unwrap();
    let nodes = doc["nodes"].as_array().unwrap();

    let id_node = nodes.iter().find(|n| n["name"] == "socket_id").unwrap();
    assert_eq!(id_node["translation"], json!([0.0, 0.0, 0.0]));
    assert_eq!(id_node["rotation"], json!([0.0, 0.0, 0.0, 1.0]));

    let t90_node = nodes
        .iter()
        .find(|n| n["name"] == "socket_turned90")
        .unwrap();
    assert_eq!(t90_node["translation"], json!([1.0, 3.0, -2.0]));
    // +90 deg around Z-up corresponds to +90 deg around +Y in glTF: [0, sin(45), 0, cos(45)]
    let rot = t90_node["rotation"].as_array().unwrap();
    let s45 = std::f64::consts::FRAC_1_SQRT_2;
    assert!(rot[0].as_f64().unwrap().abs() < 1e-6);
    assert!((rot[1].as_f64().unwrap() - s45).abs() < 1e-6);
    assert!(rot[2].as_f64().unwrap().abs() < 1e-6);
    assert!((rot[3].as_f64().unwrap() - s45).abs() < 1e-6);
}

#[test]
fn normals_modes_flat_smooth_and_angle_split() {
    let reg = PartRegistry::with_builtins();

    // Cube (90-degree edges)
    let cube_rec = json!({
        "family": "prop",
        "name": "cube",
        "parts": [{"id": "b", "part": "block", "size": [1.0, 1.0, 1.0]}]
    });
    let cube_asm = recipe::assemble(&cube_rec, &reg).unwrap();

    // Flat: every normal is cardinal (+-1 on one axis)
    let flat_glb = glb::write_glb(&cube_asm, &WriteGlbOpts::default()).unwrap();
    let flat_parsed = parse_and_validate_glb(&flat_glb, "cube");
    let flat_nrms = read_vec3_accessor(
        &flat_parsed,
        flat_parsed.doc["meshes"][0]["primitives"][0]["attributes"]["NORMAL"]
            .as_u64()
            .unwrap() as usize,
    );
    for n in &flat_nrms {
        let max_c = n[0].abs().max(n[1].abs()).max(n[2].abs());
        assert!(
            (max_c - 1.0).abs() < 1e-5,
            "flat normal not cardinal: {n:?}"
        );
    }

    // Smooth: cube corner vertices average adjacent orthogonal faces -> non-cardinal
    let smooth_opts = WriteGlbOpts {
        smooth: true,
        ..Default::default()
    };
    let smooth_glb = glb::write_glb(&cube_asm, &smooth_opts).unwrap();
    let smooth_parsed = parse_and_validate_glb(&smooth_glb, "cube");
    let smooth_nrms = read_vec3_accessor(
        &smooth_parsed,
        smooth_parsed.doc["meshes"][0]["primitives"][0]["attributes"]["NORMAL"]
            .as_u64()
            .unwrap() as usize,
    );
    assert!(
        smooth_nrms
            .iter()
            .any(|n| n[0].abs() > 0.2 && n[1].abs() > 0.2 && n[2].abs() > 0.2),
        "smooth cube should have diagonal averaged normals"
    );

    // Angle-split at 45 deg on cube: 90 deg > 45 deg -> splits every edge back to cardinal!
    let split45_opts = WriteGlbOpts {
        smooth_angle: Some(45.0),
        ..Default::default()
    };
    let split_cube_glb = glb::write_glb(&cube_asm, &split45_opts).unwrap();
    let split_cube_parsed = parse_and_validate_glb(&split_cube_glb, "cube");
    let split_cube_nrms = read_vec3_accessor(
        &split_cube_parsed,
        split_cube_parsed.doc["meshes"][0]["primitives"][0]["attributes"]["NORMAL"]
            .as_u64()
            .unwrap() as usize,
    );
    for n in &split_cube_nrms {
        let max_c = n[0].abs().max(n[1].abs()).max(n[2].abs());
        assert!(
            (max_c - 1.0).abs() < 1e-5,
            "45-deg split cube must stay sharp: {n:?}"
        );
    }

    // Angle-split at 45 deg on a 12-sided lathe cylinder: side walls (30 deg) smooth, caps (90 deg) flat!
    let cyl_rec = json!({
        "family": "prop",
        "name": "cyl",
        "parts": [{
            "id": "c",
            "part": "lathe",
            "profile": [[0.5, 0.0], [0.5, 1.0]],
            "sides": 12
        }]
    });
    let cyl_asm = recipe::assemble(&cyl_rec, &reg).unwrap();
    let cyl_glb = glb::write_glb(&cyl_asm, &split45_opts).unwrap();
    let cyl_parsed = parse_and_validate_glb(&cyl_glb, "cyl");
    let cyl_nrms = read_vec3_accessor(
        &cyl_parsed,
        cyl_parsed.doc["meshes"][0]["primitives"][0]["attributes"]["NORMAL"]
            .as_u64()
            .unwrap() as usize,
    );
    // Caps have pure Y-up normals [0, +-1, 0]; sides have purely horizontal normals (ny == 0)
    // and radial directions (both nx != 0 and nz != 0 at 15-deg offsets)
    let has_flat_cap = cyl_nrms.iter().any(|n| n[1].abs() > 0.999);
    let has_smooth_side = cyl_nrms
        .iter()
        .any(|n| n[1].abs() < 1e-4 && n[0].abs() > 0.1 && n[2].abs() > 0.1);
    assert!(has_flat_cap && has_smooth_side);
}

#[test]
fn materials_colors_uvs_textures_and_roughness_repacking() {
    let reg = PartRegistry::with_builtins();
    let blob_rec = json!({
        "family": "prop",
        "name": "organic_mix",
        "parts": [
            {"id": "trunk", "part": "tube_spline"},
            {
                "id": "mound",
                "part": "displaced_blob",
                "at": "world",
                "offset": [1.0, 0.0, 0.0],
                "region": "foliage",
                "color_top": [0.4, 0.8, 0.2],
                "color_bottom": [0.1, 0.2, 0.1]
            }
        ]
    });
    let asm = recipe::assemble(&blob_rec, &reg).unwrap();
    assert!(asm.mesh.colors.is_some());
    assert!(asm.mesh.uvs.is_some());

    // Build a 2x2 PNG roughness_map using PNG signature + zlib stored block (values: 50, 100, 150, 200)
    let png_rgh = make_test_gray_png(2, 2, &[50, 100, 150, 200]);
    // Also verify a real Pillow dynamic-Huffman compressed + filtered 32x32 PNG roughness_map
    const COMPRESSED_PNG_32X32: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 32, 0, 0, 0, 32, 8,
        0, 0, 0, 0, 86, 17, 37, 40, 0, 0, 0, 170, 73, 68, 65, 84, 120, 156, 181, 82, 65, 10, 195,
        48, 12, 91, 130, 15, 67, 39, 63, 96, 79, 218, 75, 251, 164, 158, 250, 128, 29, 198, 78, 61,
        133, 97, 39, 41, 169, 73, 220, 82, 54, 7, 87, 8, 74, 21, 169, 10, 55, 248, 19, 152, 252,
        67, 140, 4, 111, 229, 29, 234, 237, 163, 32, 49, 128, 15, 8, 35, 84, 157, 88, 244, 42, 174,
        13, 215, 59, 220, 139, 94, 70, 218, 241, 172, 67, 52, 68, 189, 131, 204, 172, 207, 172,
        221, 114, 250, 125, 14, 79, 195, 207, 231, 16, 141, 255, 104, 115, 72, 198, 127, 221, 234,
        23, 155, 109, 218, 79, 176, 125, 152, 12, 255, 67, 14, 124, 57, 7, 30, 96, 167, 15, 105,
        67, 201, 198, 235, 3, 220, 62, 44, 7, 125, 192, 65, 14, 242, 37, 217, 78, 14, 175, 51, 57,
        172, 94, 31, 218, 46, 200, 134, 69, 253, 142, 79, 120, 155, 255, 111, 231, 11, 28, 73, 125,
        12, 246, 202, 38, 31, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
    ];
    let png_alb = make_test_gray_png(2, 2, &[255, 255, 255, 255]);
    let png_nrm = make_test_gray_png(2, 2, &[128, 128, 128, 128]);

    let mut opts = WriteGlbOpts::default();
    opts.textures.insert("albedo.png".into(), png_alb);
    opts.textures.insert("rough.png".into(), png_rgh);
    opts.textures
        .insert("rough_compressed.png".into(), COMPRESSED_PNG_32X32.to_vec());
    opts.textures.insert("normal.png".into(), png_nrm);
    opts.region_materials.insert(
        "base".into(),
        GlbMaterialSpec {
            texture: Some("albedo.png".into()),
            tint: Some([0.5, 0.6, 0.7]),
            roughness_map: Some("rough.png".into()),
            normal_map: Some("normal.png".into()),
            metallic: Some(0.25),
            uv_scale: Some([2.0, 3.0]),
            emission: Some([0.8, 0.4, 0.1]),
            emission_strength: Some(2.5),
            alpha_mode: Some("MASK".into()),
            alpha_cutoff: Some(0.35),
            double_sided: true,
            ..Default::default()
        },
    );
    opts.region_materials.insert(
        "foliage".into(),
        GlbMaterialSpec {
            base: Some([0.2, 0.5, 0.2]),
            roughness_map: Some("rough_compressed.png".into()),
            alpha: Some(0.8),
            emission: Some([0.4, 0.4, 0.0]),
            emission_strength: Some(0.5),
            ..Default::default()
        },
    );

    let bytes = glb::write_glb(&asm, &opts).unwrap();
    let parsed = parse_and_validate_glb(&bytes, "organic_mix");

    // Check COLOR_0 exists on both primitives
    for prim in parsed.doc["meshes"][0]["primitives"].as_array().unwrap() {
        assert!(prim["attributes"].get("COLOR_0").is_some());
    }

    // Check scaled UVs on primitive 0 ("base")
    let uv0 = read_vec2_accessor(
        &parsed,
        parsed.doc["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"]
            .as_u64()
            .unwrap() as usize,
    );
    let max_u = uv0.iter().map(|u| u[0]).fold(0.0f32, f32::max);
    let max_v = uv0.iter().map(|u| u[1]).fold(0.0f32, f32::max);
    assert!(
        max_u > 1.5,
        "uv_scale[0]=2.0 should scale U beyond 1.0 (got {max_u})"
    );
    assert!(
        max_v > 2.5,
        "uv_scale[1]=3.0 should scale V beyond 2.0 (got {max_v})"
    );

    // Check material 0 ("base")
    let m0 = &parsed.doc["materials"][0];
    assert_eq!(m0["name"], "base");
    assert_eq!(
        m0["pbrMetallicRoughness"]["baseColorFactor"],
        json!([0.5, 0.6, 0.7, 1.0])
    );
    assert_eq!(m0["pbrMetallicRoughness"]["metallicFactor"], json!(0.25));
    assert_eq!(m0["pbrMetallicRoughness"]["roughnessFactor"], json!(1.0));
    assert!(m0["pbrMetallicRoughness"].get("baseColorTexture").is_some());
    assert!(
        m0["pbrMetallicRoughness"]
            .get("metallicRoughnessTexture")
            .is_some()
    );
    assert!(m0.get("normalTexture").is_some());
    assert_eq!(m0["alphaMode"], "MASK");
    assert_eq!(m0["alphaCutoff"], json!(0.35));
    assert_eq!(m0["doubleSided"], json!(true));
    assert_eq!(m0["emissiveFactor"], json!([0.8, 0.4, 0.1]));
    assert_eq!(
        m0["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"],
        json!(2.5)
    );
    assert_eq!(
        parsed.doc["extensionsUsed"],
        json!(["KHR_materials_emissive_strength"])
    );

    // Inspect embedded metallicRoughnessTexture PNG bytes directly to confirm G=roughness, B=255
    let mr_tex_idx = m0["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"]
        .as_u64()
        .unwrap() as usize;
    let mr_img_idx = parsed.doc["textures"][mr_tex_idx]["source"]
        .as_u64()
        .unwrap() as usize;
    let mr_bv_idx = parsed.doc["images"][mr_img_idx]["bufferView"]
        .as_u64()
        .unwrap() as usize;
    let mr_bv = &parsed.doc["bufferViews"][mr_bv_idx];
    let mr_off = mr_bv["byteOffset"].as_u64().unwrap() as usize;
    let mr_len = mr_bv["byteLength"].as_u64().unwrap() as usize;
    let mr_png = &parsed.bin[mr_off..mr_off + mr_len];
    assert_eq!(&mr_png[..8], b"\x89PNG\r\n\x1a\n");
    let mr_rgb = decode_rgb_png(mr_png);
    assert_eq!(
        mr_rgb,
        vec![0, 50, 255, 0, 100, 255, 0, 150, 255, 0, 200, 255]
    );

    // Check material 1 ("foliage"): compressed roughness_map forces roughnessFactor=1.0, alpha < 1 -> BLEND, strength <= 1 scaled
    let m1 = &parsed.doc["materials"][1];
    assert_eq!(m1["name"], "foliage");
    assert_eq!(m1["pbrMetallicRoughness"]["roughnessFactor"], json!(1.0));
    let mr1_tex_idx = m1["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"]
        .as_u64()
        .unwrap() as usize;
    let mr1_img_idx = parsed.doc["textures"][mr1_tex_idx]["source"]
        .as_u64()
        .unwrap() as usize;
    let mr1_bv = &parsed.doc["bufferViews"][parsed.doc["images"][mr1_img_idx]["bufferView"]
        .as_u64()
        .unwrap() as usize];
    let mr1_off = mr1_bv["byteOffset"].as_u64().unwrap() as usize;
    let mr1_len = mr1_bv["byteLength"].as_u64().unwrap() as usize;
    let mr1_png = &parsed.bin[mr1_off..mr1_off + mr1_len];
    assert_eq!(&mr1_png[..8], b"\x89PNG\r\n\x1a\n");
    let mr1_rgb = decode_rgb_png(mr1_png);
    // Pixel (0,0) = 0, (1,0) = 10, (5,3) = (35+39+(5^3)*3)%256 = 92
    assert_eq!(&mr1_rgb[0..6], &[0, 0, 255, 0, 10, 255]);
    let idx_5_3 = (3 * 32 + 5) * 3;
    assert_eq!(&mr1_rgb[idx_5_3..idx_5_3 + 3], &[0, 92, 255]);
    assert_eq!(m1["alphaMode"], "BLEND");
    assert_eq!(m1["emissiveFactor"], json!([0.2, 0.2, 0.0]));
    assert!(m1.get("extensions").is_none());

    // Also verify rough_min/rough_max averaging when no roughness_map is set
    let mut opts_rm = WriteGlbOpts::default();
    opts_rm.region_materials.insert(
        "foliage".into(),
        GlbMaterialSpec {
            rough_min: Some(0.5),
            rough_max: Some(0.9),
            ..Default::default()
        },
    );
    let rm_doc = glb::read_glb_json(&glb::write_glb(&asm, &opts_rm).unwrap()).unwrap();
    let rm_mat = rm_doc["materials"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["name"] == "foliage")
        .unwrap();
    assert_eq!(
        rm_mat["pbrMetallicRoughness"]["roughnessFactor"],
        json!(0.7)
    );
}

#[test]
fn user_region_materials_gate_matches_job_py() {
    let reg = PartRegistry::with_builtins();
    let sword = load_example("weapon/greatsword.json");
    let asm = recipe::assemble(&sword, &reg).unwrap();

    let mut opts = WriteGlbOpts {
        user_region_materials: Some(BTreeSet::new()),
        ..Default::default()
    };
    opts.region_materials.insert(
        "metal".into(),
        GlbMaterialSpec {
            metallic: Some(0.1),
            roughness: Some(0.9),
            ..Default::default()
        },
    );

    let bytes = glb::write_glb(&asm, &opts).unwrap();
    let doc = glb::read_glb_json(&bytes).unwrap();
    let metal_mat = doc["materials"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["name"] == "metal")
        .unwrap();
    // Because "metal" is NOT in user_region_materials, it falls back to non-user metal defaults
    assert_eq!(
        metal_mat["pbrMetallicRoughness"]["metallicFactor"],
        json!(0.68)
    );
    assert_eq!(
        metal_mat["pbrMetallicRoughness"]["roughnessFactor"],
        json!(0.34)
    );
}

#[test]
fn read_glb_json_errors_and_strip_glb_animation_channels() {
    assert!(matches!(
        glb::read_glb_json(&[0; 10]),
        Err(GlbError::TooSmall(10))
    ));

    let mut bad_magic = vec![0u8; 20];
    bad_magic[8..12].copy_from_slice(&20u32.to_le_bytes());
    assert!(matches!(
        glb::read_glb_json(&bad_magic),
        Err(GlbError::InvalidMagic(_))
    ));

    // Build a synthetic GLB with animation channels and a trailing BIN chunk
    let doc = json!({
        "asset": { "version": "2.0" },
        "nodes": [
            { "name": "root" },
            { "name": "pelvis" },
            { "name": "hips" },
            { "name": "DEF-hips" },
            { "name": "mixamorig:Hips" },
            { "name": "upper_arm_l" },
            { "name": "spine_01" }
        ],
        "animations": [{
            "name": "Slash",
            "channels": [
                { "sampler": 0, "target": { "node": 0, "path": "translation" } },
                { "sampler": 0, "target": { "node": 1, "path": "translation" } },
                { "sampler": 0, "target": { "node": 2, "path": "translation" } },
                { "sampler": 0, "target": { "node": 3, "path": "translation" } },
                { "sampler": 0, "target": { "node": 4, "path": "translation" } },
                { "sampler": 0, "target": { "node": 5, "path": "translation" } },
                { "sampler": 0, "target": { "node": 6, "path": "translation" } },
                { "sampler": 0, "target": { "node": 5, "path": "rotation" } },
                { "sampler": 0, "target": { "node": 0, "path": "scale" } },
                { "sampler": 0, "target": { "node": 5, "path": "scale" } }
            ]
        }]
    });
    let bin_payload = [1u8, 2, 3, 4, 5, 6, 7, 8];
    let raw_glb = pack_glb(&doc, &bin_payload);

    // Default strip: removes 2 scale + 2 non-allowed translation = 4 channels
    let (stripped, removed) = glb::strip_glb_animation_channels(&raw_glb, false, None).unwrap();
    assert_eq!(removed, 4);
    let stripped_doc = glb::read_glb_json(&stripped).unwrap();
    assert_eq!(
        stripped_doc["animations"][0]["channels"]
            .as_array()
            .unwrap()
            .len(),
        6
    );
    assert_eq!(&stripped[stripped.len() - 8..], &bin_payload);

    // JSON chunk alignment check
    let jlen = read_u32_le(&stripped, 12) as usize;
    assert_eq!(jlen % 4, 0);

    // Stripping again returns untouched bytes with 0 removed
    let (again, removed2) = glb::strip_glb_animation_channels(&stripped, false, None).unwrap();
    assert_eq!(removed2, 0);
    assert_eq!(again, stripped);

    // keep_all_locations = true removes only the 2 scale channels
    let (kept_loc, removed_scale) =
        glb::strip_glb_animation_channels(&raw_glb, true, None).unwrap();
    assert_eq!(removed_scale, 2);
    assert_eq!(
        glb::read_glb_json(&kept_loc).unwrap()["animations"][0]["channels"]
            .as_array()
            .unwrap()
            .len(),
        8
    );

    // Custom allowed set
    let custom = HashSet::from(["spine_01".to_string()]);
    let (custom_glb, removed_custom) =
        glb::strip_glb_animation_channels(&raw_glb, false, Some(&custom)).unwrap();
    // 2 scale + 6 translation (all except spine_01) = 8 removed, leaving spine_01 translation + upper_arm_l rotation
    assert_eq!(removed_custom, 8);
    assert_eq!(
        glb::read_glb_json(&custom_glb).unwrap()["animations"][0]["channels"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
}

#[test]
#[ignore]
fn real_blender_imports_native_glb_with_sockets_and_normals() {
    let blender = find_blender_for_test()
        .expect("Blender not found (set BLENDER env or install Blender 5.1)");

    let reg = PartRegistry::with_builtins();
    let sword_rec = load_example("weapon/greatsword.json");
    let mut asm = recipe::assemble(&sword_rec, &reg).unwrap();
    // Also add a non-identity rotated socket to verify similarity-transformed quaternion in Blender
    asm.sockets.insert(
        "angled".into(),
        Frame::from_origin([0.1, -0.2, 0.5]).rotated(30.0, -20.0, 45.0),
    );

    let opts = WriteGlbOpts {
        smooth_angle: Some(35.0),
        ..Default::default()
    };
    let glb_bytes = glb::write_glb(&asm, &opts).unwrap();

    let tmp_dir = std::env::temp_dir().join(format!("foundry_m2_blender_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let glb_path = tmp_dir.join("greatsword.glb");
    std::fs::write(&glb_path, &glb_bytes).unwrap();

    let py_script = r#"
import json, sys, bpy
from mathutils import Matrix, Vector
glb_path = sys.argv[sys.argv.index('--') + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb_path)
meshes = [o for o in bpy.data.objects if o.type == 'MESH']
empties = {o.name: o for o in bpy.data.objects if o.type == 'EMPTY'}
assert len(meshes) == 1, f'expected 1 mesh, got {len(meshes)}'
m = meshes[0]
m.data.calc_loop_triangles()
tris = len(m.data.loop_triangles)
assert tris == 176, f'expected 176 tris, got {tris}'
for sname in ('socket_grip', 'socket_tip', 'socket_angled'):
    assert sname in empties, f'missing {sname} in {list(empties)}'
    assert empties[sname].parent == m, f'{sname} parent is {empties[sname].parent}'
angled = empties['socket_angled'].matrix_world
print(json.dumps({
    'tris': tris,
    'grip_pos': list(empties['socket_grip'].matrix_world.translation),
    'tip_pos': list(empties['socket_tip'].matrix_world.translation),
    'angled_pos': list(angled.translation),
    'angled_x': [angled[0][0], angled[1][0], angled[2][0]],
    'angled_y': [angled[0][1], angled[1][1], angled[2][1]],
    'angled_z': [angled[0][2], angled[1][2], angled[2][2]],
}))
"#;

    let out = std::process::Command::new(&blender)
        .args([
            "--background",
            "--factory-startup",
            "--python-expr",
            py_script,
            "--",
            glb_path.to_str().unwrap(),
        ])
        .output()
        .expect("failed to execute Blender");

    let _ = std::fs::remove_dir_all(&tmp_dir);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "Blender failed (status={:?}):\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}",
        out.status.code()
    );

    let json_line = stdout
        .lines()
        .rfind(|l| l.trim_start().starts_with('{'))
        .unwrap_or_else(|| panic!("missing JSON line in Blender output:\n{stdout}"));
    let info: Value = serde_json::from_str(json_line).unwrap();
    assert_eq!(info["tris"], 176);

    let angled_frame = asm.sockets["angled"];
    for (k, axis) in [
        ("angled_pos", angled_frame.origin),
        ("angled_x", angled_frame.x),
        ("angled_y", angled_frame.y),
        ("angled_z", angled_frame.z),
    ] {
        let got = info[k].as_array().unwrap();
        for c in 0..3 {
            assert!(
                (got[c].as_f64().unwrap() - axis[c]).abs() < 1e-4,
                "{k}[{c}]: got {}, expected {}",
                got[c],
                axis[c]
            );
        }
    }
}

fn find_blender_for_test() -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("BLENDER") {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Some(p);
        }
    }
    let candidates = [
        r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 4.3\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 4.2\blender.exe",
    ];
    for c in candidates {
        let p = PathBuf::from(c);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn pack_glb(doc: &Value, bin: &[u8]) -> Vec<u8> {
    let mut jb = serde_json::to_vec(doc).unwrap();
    while !jb.len().is_multiple_of(4) {
        jb.push(b' ');
    }
    let mut bb = bin.to_vec();
    while !bb.len().is_multiple_of(4) {
        bb.push(0);
    }
    let total = 12 + 8 + jb.len() + if bb.is_empty() { 0 } else { 8 + bb.len() };
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    out.extend_from_slice(&GLB_VERSION.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
    out.extend_from_slice(&JSON_CHUNK_TYPE.to_le_bytes());
    out.extend_from_slice(&jb);
    if !bb.is_empty() {
        out.extend_from_slice(&(bb.len() as u32).to_le_bytes());
        out.extend_from_slice(&BIN_CHUNK_TYPE.to_le_bytes());
        out.extend_from_slice(&bb);
    }
    out
}

fn decode_rgb_png(bytes: &[u8]) -> Vec<u8> {
    let decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    let mut reader = decoder.read_info().expect("valid PNG header");
    let mut buf = vec![0u8; reader.output_buffer_size().expect("PNG buffer size")];
    let info = reader.next_frame(&mut buf).expect("valid PNG frame");
    assert_eq!(info.color_type, png::ColorType::Rgb);
    buf[..info.buffer_size()].to_vec()
}

fn make_test_gray_png(w: u32, h: u32, pixels: &[u8]) -> Vec<u8> {
    let mut raw = Vec::new();
    for y in 0..h as usize {
        raw.push(0);
        raw.extend_from_slice(&pixels[y * w as usize..(y + 1) * w as usize]);
    }
    let mut zlib = vec![0x78, 0x01, 0x01];
    let l16 = raw.len() as u16;
    zlib.extend_from_slice(&l16.to_le_bytes());
    zlib.extend_from_slice(&(!l16).to_le_bytes());
    zlib.extend_from_slice(&raw);
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in &raw {
        s1 = (s1 + b as u32) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    zlib.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());

    let mut out = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 0;
    for (ct, pl) in [
        (b"IHDR", &ihdr[..]),
        (b"IDAT", &zlib[..]),
        (b"IEND", &[][..]),
    ] {
        out.extend_from_slice(&(pl.len() as u32).to_be_bytes());
        let s = out.len();
        out.extend_from_slice(ct);
        out.extend_from_slice(pl);
        out.extend_from_slice(&crc32fast::hash(&out[s..]).to_be_bytes());
    }
    out
}

#[test]
fn roughness_map_rejects_oversized_ihdr_without_oom_abort() {
    let asm = Assembly::new(
        "huge_png_test",
        "prop",
        Mesh {
            verts: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            faces: vec![[0, 1, 2]],
            regions: vec!["base".into()],
            colors: None,
            uvs: None,
        },
    );

    let mut huge_png = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&0x7FFF_FFFFu32.to_be_bytes());
    ihdr[4..8].copy_from_slice(&0x7FFF_FFFFu32.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 0;
    let idat = [
        0x78u8, 0x01, 0x01, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x01,
    ];
    for (ct, pl) in [
        (b"IHDR", &ihdr[..]),
        (b"IDAT", &idat[..]),
        (b"IEND", &[][..]),
    ] {
        huge_png.extend_from_slice(&(pl.len() as u32).to_be_bytes());
        let s = huge_png.len();
        huge_png.extend_from_slice(ct);
        huge_png.extend_from_slice(pl);
        huge_png.extend_from_slice(&crc32fast::hash(&huge_png[s..]).to_be_bytes());
    }

    let mut opts = WriteGlbOpts::default();
    opts.textures.insert("huge.png".into(), huge_png);
    opts.region_materials.insert(
        "base".into(),
        GlbMaterialSpec {
            roughness_map: Some("huge.png".into()),
            ..Default::default()
        },
    );

    let err = glb::write_glb(&asm, &opts).unwrap_err();
    assert!(
        matches!(err, GlbError::TextureDecode { .. }),
        "expected TextureDecode error, got {err:?}"
    );
}
