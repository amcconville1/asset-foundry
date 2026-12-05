use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;

use foundry_core::geom::{self, Mesh, Station};
use foundry_core::marks;
use foundry_core::parts::{
    AxisSpec, Built, FnPartBuilder, ParamSpec, PartContext, PartDescriptor, PartError, PartRegistry,
};
use foundry_core::recipe::{self, Assembly, PlacedPart};
use foundry_core::rules::{self, FamilyRules};
use foundry_core::stats;
use foundry_core::vec::Frame;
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

#[test]
fn non_rng_examples_match_python_mesh_hash_and_stats_bit_exactly() {
    let reg = PartRegistry::with_builtins();

    let expected: &[(&str, &str, usize, usize, [f64; 3])] = &[
        (
            "armor/pauldron.json",
            "18cfe2056ea99e5d",
            1172,
            594,
            [0.3386, 0.1811, 0.312],
        ),
        (
            "prop/bottle.json",
            "7e572c5c4425aae9",
            192,
            100,
            [0.1932, 0.1932, 0.295],
        ),
        (
            "prop/pillar.json",
            "59a675576765f6ab",
            88,
            50,
            [0.92, 0.92, 2.95],
        ),
        (
            "weapon/greatsword.json",
            "6225b688d15a67c2",
            176,
            96,
            [0.58, 0.1386, 2.65],
        ),
    ];

    for &(rel, exp_hash, exp_tris, exp_verts, exp_size) in expected {
        let r = load_example(rel);
        assert_eq!(recipe::check(&r, &reg), Vec::<String>::new(), "{rel}");
        let asm = recipe::assemble(&r, &reg).unwrap();
        let st = stats::mesh_stats(&asm, None);
        assert_eq!(st.mesh_hash, exp_hash, "{rel} mesh_hash");
        assert_eq!(st.tris, exp_tris, "{rel} tris");
        assert_eq!(st.verts, exp_verts, "{rel} verts");
        assert_eq!(st.size, exp_size, "{rel} size");
        assert_eq!(st.open_edges, 0, "{rel} open_edges");
        assert_eq!(st.nonmanifold_edges, 0, "{rel} nonmanifold_edges");
        assert_eq!(st.loose_verts, 0, "{rel} loose_verts");
        assert_eq!(st.degenerate_tris, 0, "{rel} degenerate_tris");
        assert!(st.inside_out_parts.is_empty(), "{rel} inside_out_parts");
    }
}

#[test]
fn archway_example_assembles_deterministic_closed_manifold() {
    let reg = PartRegistry::with_builtins();
    let r = load_example("ruin/archway.json");
    assert_eq!(recipe::check(&r, &reg), Vec::<String>::new());

    let asm1 = recipe::assemble(&r, &reg).unwrap();
    let asm2 = recipe::assemble(&r, &reg).unwrap();
    let st1 = stats::mesh_stats(&asm1, None);
    let st2 = stats::mesh_stats(&asm2, None);

    assert_eq!(st1.mesh_hash, st2.mesh_hash);
    assert_eq!(st1.tris, 5808);
    assert_eq!(st1.verts, 3076);
    assert_eq!(st1.open_edges, 0);
    assert_eq!(st1.nonmanifold_edges, 0);
    assert_eq!(st1.loose_verts, 0);
    assert_eq!(st1.degenerate_tris, 0);
    assert!(st1.inside_out_parts.is_empty());
    assert_eq!(
        st1.regions,
        vec!["cloth".to_string(), "stone".to_string(), "trim".to_string()]
    );
    assert_eq!(st1.part_tris["left_pier"], 1600);
    assert_eq!(st1.part_tris["right_pier"], 1600);
    assert_eq!(st1.part_tris["arch"], 352);
    assert_eq!(st1.part_tris["parapet"], 1472);
    assert_eq!(st1.part_tris["banner_rod"], 32);
    assert_eq!(st1.part_tris["banner"], 752);
}

#[test]
fn zero_rng_variants_match_python_mesh_hash_bit_exactly() {
    let reg = PartRegistry::with_builtins();

    let mw = json!({
        "family": "ruin",
        "name": "mw_zero",
        "seed": 3,
        "parts": [{"id": "w", "part": "masonry_wall", "jitter": 0.0, "crenellations": 3}]
    });
    let st_mw = stats::mesh_stats(&recipe::assemble(&mw, &reg).unwrap(), None);
    assert_eq!(st_mw.mesh_hash, "2c52977510be05f6");
    assert_eq!(st_mw.tris, 2496);
    assert_eq!(st_mw.verts, 1326);

    let blob = json!({
        "family": "prop",
        "name": "blob_zero",
        "seed": 3,
        "parts": [{"id": "b", "part": "displaced_blob", "noise_amp": 0.0, "flatten_bottom": 0.25}]
    });
    let st_blob = stats::mesh_stats(&recipe::assemble(&blob, &reg).unwrap(), None);
    assert_eq!(st_blob.mesh_hash, "6a64a8fd4e0c51a5");
    assert_eq!(st_blob.tris, 320);
    assert_eq!(st_blob.verts, 162);
}

#[test]
fn placement_combo_repeat_mirror_origin_matches_python_bit_exactly() {
    let reg = PartRegistry::with_builtins();
    let r = json!({
        "family": "weapon",
        "name": "placement_combo",
        "seed": 5,
        "parts": [
            {"id": "core", "part": "block", "size": [0.2, 0.3, 0.5], "rotate": [5.0, -10.0, 15.0]},
            {
                "id": "wing",
                "part": "block",
                "at": "core.top",
                "offset": [0.25, 0.0, 0.1],
                "turn": 20.0,
                "mirror": true,
                "size": [0.15, 0.1, 0.2]
            },
            {
                "id": "studs",
                "part": "lathe",
                "at": "core.mid",
                "offset": [0.15, 0.0, 0.0],
                "repeat": {"count": 3, "offset": [0.0, 0.05, 0.05], "turn": 45.0, "rotate": [0.0, 5.0, 0.0]}
            }
        ],
        "sockets": {"grip": "core.mid", "tip": "wing.top"},
        "origin": "grip"
    });

    assert_eq!(recipe::check(&r, &reg), Vec::<String>::new());
    let asm = recipe::assemble(&r, &reg).unwrap();
    let st = stats::mesh_stats(&asm, None);
    assert_eq!(st.mesh_hash, "459496d73d478a47");
    assert_eq!(st.tris, 144);
    assert_eq!(st.verts, 84);
    assert_eq!(st.size, [0.4447, 0.3832, 0.8729]);
    assert_eq!(st.bounds_min, [-0.179, -0.1907, -0.2701]);
    assert_eq!(st.bounds_max, [0.2658, 0.1925, 0.6028]);
    assert_eq!(asm.sockets["grip"].origin, [0.0, 0.0, 0.0]);
}

#[test]
fn recipe_placement_order_and_repeat_semantics() {
    let reg = PartRegistry::with_builtins();

    // offset before turn: offset [0, 0.5, 0] with turn=180 lands at y=+0.5
    let r = json!({
        "family": "prop",
        "name": "place_test",
        "parts": [
            {"id": "a", "part": "block", "size": [0.1, 0.1, 0.1], "offset": [0.0, 0.5, 0.0], "turn": 180.0}
        ]
    });
    let asm = recipe::assemble(&r, &reg).unwrap();
    assert!((asm.parts[0].frame.origin[1] - 0.5).abs() < 1e-12);
    assert!((asm.parts[0].frame.x[0] + 1.0).abs() < 1e-12);
    assert!((asm.parts[0].frame.y[1] + 1.0).abs() < 1e-12);

    // 3-axis rotate
    let r_rot = json!({
        "family": "prop",
        "name": "tilt_test",
        "parts": [
            {"id": "a", "part": "block", "size": [0.2, 0.2, 1.0], "rotate": [40.0, 0.0, 0.0]}
        ]
    });
    let asm_rot = recipe::assemble(&r_rot, &reg).unwrap();
    let rad = 40.0_f64.to_radians();
    assert!((asm_rot.parts[0].frame.z[1] + rad.sin()).abs() < 1e-6);
    assert!((asm_rot.parts[0].frame.z[2] - rad.cos()).abs() < 1e-6);

    // linear repeat
    let fence = json!({
        "family": "prop",
        "name": "fence",
        "parts": [
            {"id": "post", "part": "block", "size": [0.1, 0.1, 1.0], "repeat": {"count": 5, "offset": [1.0, 0.0, 0.0]}}
        ]
    });
    let st_fence = stats::mesh_stats(&recipe::assemble(&fence, &reg).unwrap(), None);
    assert_eq!(st_fence.tris, 16 * 5);
    assert_eq!(st_fence.bounds_min[0], -0.05);
    assert_eq!(st_fence.bounds_max[0], 4.05);

    // radial repeat
    let spokes = json!({
        "family": "prop",
        "name": "spokes",
        "parts": [
            {"id": "spoke", "part": "block", "size": [0.04, 0.4, 0.04], "offset": [0.0, 0.2, 0.0], "repeat": {"count": 12, "turn": 30.0}}
        ]
    });
    let st_spokes = stats::mesh_stats(&recipe::assemble(&spokes, &reg).unwrap(), None);
    assert_eq!(st_spokes.tris, 16 * 12);
    assert!(st_spokes.inside_out_parts.is_empty());
}

#[test]
fn recipe_strict_validation_errors_match_contract() {
    let reg = PartRegistry::with_builtins();
    let sword = load_example("weapon/greatsword.json");

    // Unknown top-level key
    let mut r = sword.clone();
    r["colour"] = json!("red");
    let errs = recipe::check(&r, &reg);
    assert!(
        errs.iter()
            .any(|e| e.contains("'colour'") && e.contains("allowed:"))
    );

    // Unknown param lists valid ones
    let mut r = sword.clone();
    r["parts"][0]["lenght"] = json!(2);
    let errs = recipe::check(&r, &reg);
    assert_eq!(errs.len(), 1);
    assert!(errs[0].contains("'lenght'") && errs[0].contains("'length'"));

    // Unknown part lists known parts
    let mut r = sword.clone();
    r["parts"][1]["part"] = json!("crossguard");
    let errs = recipe::check(&r, &reg);
    assert!(
        errs.iter()
            .any(|e| e.contains("known:") && e.contains("'guard'"))
    );

    // Bad anchor lists valid anchors
    let mut r = sword.clone();
    r["parts"][1]["at"] = json!("blade.bottom");
    let errs = recipe::check(&r, &reg);
    assert!(
        errs.iter()
            .any(|e| e.contains("'base'") && e.contains("'tip'"))
    );

    // Forward reference rejected
    let mut r = sword.clone();
    r["parts"][1]["at"] = json!("grip.end");
    let errs = recipe::check(&r, &reg);
    assert!(errs.iter().any(|e| e.contains("not an earlier part")));

    // Out-of-range value
    let mut r = sword.clone();
    r["parts"][3]["sides"] = json!(200);
    let errs = recipe::check(&r, &reg);
    assert!(errs.iter().any(|e| e.contains("maximum 64")));

    // Non-whole number for int param
    let mut r = sword.clone();
    r["parts"][3]["sides"] = json!(8.5);
    let errs = recipe::check(&r, &reg);
    assert!(errs.iter().any(|e| e.contains("whole number")));

    // First part with non-world 'at'
    let mut r = sword.clone();
    r["parts"][0]["at"] = json!("grip.mid");
    let errs = recipe::check(&r, &reg);
    assert!(
        errs.iter()
            .any(|e| e.contains("the first part is the root"))
    );

    // Bad bool & point arity
    let bad_vec = json!({"family": "x", "name": "t", "parts": [{"id": "b", "part": "block", "size": [true, 0.2, 0.2]}]});
    assert!(
        recipe::check(&bad_vec, &reg)
            .iter()
            .any(|e| e.contains("3 numbers"))
    );

    let bad_pts = json!({"family": "prop", "name": "p", "parts": [{"id": "s", "part": "loft", "sections": [[0, 1], [1, 1]]}]});
    assert!(
        recipe::check(&bad_pts, &reg)
            .iter()
            .any(|e| e.contains("3-number points"))
    );

    // Bad placement & repeat keys
    let bad_place = json!({
        "family": "x",
        "name": "t",
        "parts": [{
            "id": "b",
            "part": "block",
            "offset": [1, 2],
            "turn": true,
            "mirror": "yes",
            "region": "  ",
            "repeat": {"count": 0, "bogus": 1}
        }]
    });
    let errs = recipe::check(&bad_place, &reg);
    assert!(errs.iter().any(|e| e.contains("'b'.offset")));
    assert!(errs.iter().any(|e| e.contains("'b'.turn")));
    assert!(errs.iter().any(|e| e.contains("'b'.mirror")));
    assert!(errs.iter().any(|e| e.contains("'b'.region")));
    assert!(
        errs.iter()
            .any(|e| e.contains("'b'.repeat: unknown key(s)"))
    );
    assert!(errs.iter().any(|e| e.contains("'b'.repeat.count")));

    // Origin must name a socket
    let bad_origin = json!({
        "family": "prop",
        "name": "o",
        "parts": [{"id": "a", "part": "block"}],
        "sockets": {"base": "a.base"},
        "origin": "missing"
    });
    assert!(
        recipe::check(&bad_origin, &reg)
            .iter()
            .any(|e| e.contains("one of the recipe's sockets"))
    );

    // Origin null allowed
    let null_origin = json!({
        "family": "prop",
        "name": "o",
        "origin": null,
        "parts": [{"id": "a", "part": "block"}]
    });
    assert_eq!(recipe::check(&null_origin, &reg), Vec::<String>::new());

    // Duplicate id
    let dup = json!({
        "family": "prop",
        "name": "d",
        "parts": [
            {"id": "a", "part": "block"},
            {"id": "a", "part": "block", "at": "world"}
        ]
    });
    assert!(
        recipe::check(&dup, &reg)
            .iter()
            .any(|e| e.contains("id used twice"))
    );

    // UTF-8 BOM loading
    let bom_val = recipe::load_str("\u{feff}{\"family\":\"prop\",\"name\":\"b\",\"parts\":[{\"id\":\"a\",\"part\":\"block\"}]}", "bom.json").unwrap();
    assert_eq!(bom_val["name"], "b");
}

#[test]
fn parts_json_emits_axes_for_builtin_and_plugin_parts() {
    let mut reg = PartRegistry::with_builtins();
    let sword = load_example("weapon/greatsword.json");
    let asm = recipe::assemble(&sword, &reg).unwrap();
    let pj = asm.parts_json(&reg);

    assert_eq!(pj["name"], "greatsword");
    assert_eq!(pj["mesh_hash"], "6225b688d15a67c2");
    let parts = pj["parts"].as_array().unwrap();
    let blade = parts.iter().find(|p| p["id"] == "blade").unwrap();
    let to_tip = blade["axes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["name"] == "to_tip")
        .unwrap();
    assert_eq!(to_tip["span"], json!([0.0, 1.9]));
    assert_eq!(to_tip["param"], "length");
    assert_eq!(blade["faces"][0], 0);
    assert!(blade["faces"][1].as_u64().unwrap() > 0);
    assert_eq!(pj["sockets"]["grip"]["origin"], json!([0.0, 0.0, 0.0]));

    // Plugin part also emits "axes"
    let desc = PartDescriptor {
        name: "custom_pyr".to_string(),
        family: "prop".to_string(),
        doc: "Custom pyramid".to_string(),
        region: "stone".to_string(),
        params: vec![ParamSpec::float("height", 1.5, "height", Some(0.1), None)],
        anchors: BTreeMap::from([("top".to_string(), "apex".to_string())]),
        frame: vec![AxisSpec::new("height", "z", Some("height"), "base to apex")],
    };
    let builder = Arc::new(FnPartBuilder(
        |params: &BTreeMap<String, Value>, ctx: &mut PartContext| -> Result<Built, PartError> {
            let h = params["height"].as_f64().unwrap();
            let stations = vec![
                Station::new(
                    Frame::from_origin([0.0, 0.0, 0.0]),
                    geom::rect(1.0, 1.0, 0.0),
                ),
                Station::new(Frame::from_origin([0.0, 0.0, h]), vec![[0.0, 0.0]; 4]),
            ];
            let mesh = geom::sweep(&stations, &ctx.region)?;
            Ok(Built {
                mesh,
                anchors: BTreeMap::from([("top".to_string(), Frame::from_origin([0.0, 0.0, h]))]),
                spans: BTreeMap::from([("height".to_string(), [0.0, h])]),
            })
        },
    ));
    reg.register_plugin(desc, builder).unwrap();
    let plugin_rec = json!({
        "family": "prop",
        "name": "p_test",
        "parts": [{"id": "pyr", "part": "custom_pyr", "height": 2.0}]
    });
    let plugin_asm = recipe::assemble(&plugin_rec, &reg).unwrap();
    let plugin_pj = plugin_asm.parts_json(&reg);
    let pyr = &plugin_pj["parts"][0];
    assert_eq!(pyr["axes"][0]["name"], "height");
    assert_eq!(pyr["axes"][0]["span"], json!([0.0, 2.0]));
}

#[test]
fn stats_open_regions_and_rules_cover_all_eleven_rules_and_omit_fix_on_ok() {
    // Open-regions test matching tests/test_wave3_organic.py
    let mut mesh = Mesh::new();
    let v0 = mesh.add_vert([0.0, 0.0, 0.0]);
    let v1 = mesh.add_vert([1.0, 0.0, 0.0]);
    let v2 = mesh.add_vert([0.0, 1.0, 0.0]);
    let v3 = mesh.add_vert([0.0, 0.0, 1.0]);
    mesh.add_face(v0, v2, v1, "wood");
    mesh.add_face(v0, v1, v3, "wood");
    mesh.add_face(v1, v2, v3, "wood");
    mesh.add_face(v2, v0, v3, "wood");

    let c0 = mesh.add_vert([2.0, 0.0, 0.0]);
    let c1 = mesh.add_vert([3.0, 0.0, 0.0]);
    let c2 = mesh.add_vert([3.0, 0.0, 1.0]);
    let c3 = mesh.add_vert([2.0, 0.0, 1.0]);
    mesh.add_face(c0, c1, c2, "leaf_card");
    mesh.add_face(c0, c2, c3, "leaf_card");

    let asm = Assembly {
        name: "mixed".into(),
        family: "prop".into(),
        mesh,
        parts: vec![
            PlacedPart {
                id: "solid".into(),
                part: "block".into(),
                region: "wood".into(),
                frame: Frame::default(),
                faces: 0..4,
                spans: BTreeMap::new(),
                anchors: BTreeMap::new(),
                axes: Vec::new(),
                params: BTreeMap::new(),
            },
            PlacedPart {
                id: "card".into(),
                part: "block".into(),
                region: "leaf_card".into(),
                frame: Frame::default(),
                faces: 4..6,
                spans: BTreeMap::new(),
                anchors: BTreeMap::new(),
                axes: Vec::new(),
                params: BTreeMap::new(),
            },
        ],
        sockets: BTreeMap::new(),
    };
    assert_eq!(stats::mesh_stats(&asm, None).open_edges, 4);
    let open = BTreeSet::from(["leaf_card".to_string()]);
    let st_open = stats::mesh_stats(&asm, Some(&open));
    assert_eq!(st_open.open_edges, 0);
    assert!(st_open.inside_out_parts.is_empty());

    // Greatsword passes weapon rules, and as_json omits "fix" when ok == true
    let reg = PartRegistry::with_builtins();
    let sword = load_example("weapon/greatsword.json");
    let sword_st = stats::mesh_stats(&recipe::assemble(&sword, &reg).unwrap(), None);
    let weapon_rules = FamilyRules {
        tri_budget: Some(500),
        sockets: vec!["grip".to_string()],
        size_min: Some(0.3),
        size_max: Some(3.0),
        ..Default::default()
    };
    let res = rules::check(&sword_st, &weapon_rules);
    assert!(rules::passed(&res));
    let json_res = rules::as_json(&res);
    for item in json_res.as_array().unwrap() {
        assert_eq!(item["ok"], true);
        assert!(item.get("fix").is_none(), "ok rule must omit 'fix'");
    }

    // Stress failing all rules including grounded, aspect_min, aspect_max, region_balance, etc.
    let mut stress_st = sword_st.clone();
    stress_st.open_edges = 2;
    stress_st.nonmanifold_edges = 1;
    stress_st.loose_verts = 3;
    stress_st.degenerate_tris = 4;
    stress_st.degenerate_parts.insert("blade".to_string(), 4);
    stress_st.inside_out_parts.push("guard".to_string());

    let mut caps = BTreeMap::new();
    caps.insert("metal".to_string(), 0.2);

    let strict = FamilyRules {
        tri_budget: Some(50),
        sockets: vec!["grip".to_string(), "mount".to_string()],
        size_min: Some(5.0),
        size_max: Some(1.0),
        allow_open: false,
        grounded: true,
        ground_tol: 0.02,
        aspect_min: Some(10.0),
        aspect_max: Some(2.0),
        region_max_share: caps,
    };
    let fail_res = rules::check(&stress_st, &strict);
    assert!(!rules::passed(&fail_res));
    let failed_names: Vec<&str> = fail_res
        .iter()
        .filter(|r| !r.ok)
        .map(|r| r.rule.as_str())
        .collect();
    assert_eq!(
        failed_names,
        vec![
            "tri_budget",
            "closed",
            "manifold",
            "no_loose_verts",
            "no_degenerate",
            "normals_out",
            "sockets",
            "size_min",
            "size_max",
            "grounded",
            "aspect_min",
            "aspect_max",
            "region_balance",
        ]
    );
    let fail_json = rules::as_json(&fail_res);
    for item in fail_json.as_array().unwrap() {
        assert_eq!(item["ok"], false);
        assert!(
            item.get("fix")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty()),
            "failing rule {} must include non-empty fix",
            item["rule"]
        );
    }
}

#[test]
fn marks_resolve_pin_drag_area_and_frame_matching_python() {
    let reg = PartRegistry::with_builtins();
    let sword = load_example("weapon/greatsword.json");
    let pj = recipe::assemble(&sword, &reg).unwrap().parts_json(&reg);

    let to_gltf = |p: [f64; 3]| json!([p[0], p[2], -p[1]]);

    let blade = pj["parts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "blade")
        .unwrap();
    let tip = [
        blade["anchors"]["tip"]["origin"][0].as_f64().unwrap(),
        blade["anchors"]["tip"]["origin"][1].as_f64().unwrap(),
        blade["anchors"]["tip"]["origin"][2].as_f64().unwrap(),
    ];

    let guard = pj["parts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "guard")
        .unwrap();
    let tip_r = [
        guard["anchors"]["tip_r"]["origin"][0].as_f64().unwrap(),
        guard["anchors"]["tip_r"]["origin"][1].as_f64().unwrap(),
        guard["anchors"]["tip_r"]["origin"][2].as_f64().unwrap(),
    ];

    let all_marks = vec![
        json!({"kind": "pin", "n": 1, "part": "blade", "point": to_gltf(tip), "note": "x"}),
        json!({
            "kind": "drag",
            "n": 2,
            "part": "blade",
            "from": to_gltf(tip),
            "to": to_gltf([tip[0] + 0.01, tip[1], tip[2] + 0.23])
        }),
        json!({
            "kind": "drag",
            "n": 3,
            "part": "guard",
            "from": to_gltf(tip_r),
            "to": to_gltf([tip_r[0] + 0.1, tip_r[1], tip_r[2]])
        }),
        json!({"kind": "area", "n": 4, "parts": ["grip", "pommel", "nope"]}),
        json!({"kind": "frame", "n": 5, "clip": "Slash", "frame": 12}),
    ];

    let resolved = marks::resolve_all(&all_marks, Some(&pj)).unwrap();
    assert_eq!(resolved[0]["at"]["to_tip"], json!(1.0));
    assert_eq!(resolved[0]["at"]["across"], json!(0.5));

    assert_eq!(resolved[1]["axis"], "to_tip");
    assert_eq!(resolved[1]["param"], "length");
    assert_eq!(resolved[1]["metres"], json!(0.23));
    assert!((resolved[1]["to_at"]["to_tip"].as_f64().unwrap() - (1.0 + 0.23 / 1.9)).abs() <= 1e-3);

    assert_eq!(resolved[2]["axis"], "along_span");
    assert_eq!(resolved[2]["param"], "span");
    assert_eq!(resolved[2]["metres"], json!(0.1));
    assert!((resolved[2]["at"]["along_span"].as_f64().unwrap() - 1.0).abs() <= 1e-2);

    assert_eq!(resolved[3]["parts"], json!(["grip", "pommel"]));
    assert_eq!(resolved[4]["clip"], "Slash");
    assert_eq!(resolved[4]["frame"], 12);

    // Error cases
    assert!(
        marks::resolve(
            &json!({"kind": "pin", "part": "hilt", "point": [0, 0, 0]}),
            Some(&pj)
        )
        .is_err()
    );
    assert!(marks::resolve(&json!({"kind": "circle"}), Some(&pj)).is_err());
    assert!(
        marks::resolve(
            &json!({"kind": "pin", "part": "blade", "point": [0, 0, 0]}),
            None
        )
        .is_err()
    );
    assert!(marks::resolve(&json!({"kind": "frame", "clip": "  ", "frame": 1}), None).is_err());
    assert!(marks::resolve(&json!({"kind": "frame", "clip": "Walk"}), None).is_err());
}

#[test]
fn check_and_assemble_agree_on_invalid_seed() {
    let reg = PartRegistry::with_builtins();
    for bad_seed in [json!("3"), json!(1.5), json!(true)] {
        let rec = json!({
            "family": "prop",
            "name": "bad_seed_test",
            "seed": bad_seed,
            "parts": [{"id": "b", "part": "block"}]
        });
        let errs = recipe::check(&rec, &reg);
        assert!(
            errs.iter().any(|e| e.contains("'seed' must be an integer")),
            "check() must reject {bad_seed}: {errs:?}"
        );
        assert!(recipe::assemble(&rec, &reg).is_err());
    }
}

#[test]
fn missing_plugin_anchor_returns_build_error_instead_of_panicking() {
    use foundry_core::geom::Mesh;
    use foundry_core::parts::{
        Built, FnPartBuilder, PartContext, PartDescriptor, PartError, PartSpec,
    };
    use std::sync::Arc;

    fn flaky_build(
        _params: &BTreeMap<String, Value>,
        _ctx: &mut PartContext,
    ) -> Result<Built, PartError> {
        Ok(Built {
            mesh: Mesh {
                verts: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                faces: vec![[0, 1, 2]],
                regions: vec!["base".into()],
                colors: None,
                uvs: None,
            },
            anchors: BTreeMap::new(),
            spans: BTreeMap::new(),
        })
    }

    let mut reg = PartRegistry::with_builtins();
    let desc = PartDescriptor {
        name: "flaky_plugin".into(),
        family: "prop".into(),
        doc: "declares tip anchor but omits it in build".into(),
        region: "base".into(),
        params: vec![],
        anchors: BTreeMap::from([("tip".into(), "declared tip".into())]),
        frame: vec![],
    };
    let builder = Arc::new(FnPartBuilder(flaky_build));
    reg.register(PartSpec::from_descriptor(desc, builder))
        .unwrap();

    // Child referencing missing anchor
    let rec_child = json!({
        "family": "prop",
        "name": "missing_anchor_child",
        "parts": [
            {"id": "p", "part": "flaky_plugin"},
            {"id": "c", "part": "block", "at": "p.tip"}
        ]
    });
    assert!(recipe::check(&rec_child, &reg).is_empty());
    let err = recipe::assemble(&rec_child, &reg).unwrap_err();
    assert!(matches!(err, recipe::RecipeError::Build(_)));
    assert!(
        err.to_string()
            .contains("did not produce declared anchor 'tip'")
    );

    // Socket referencing missing anchor
    let rec_sock = json!({
        "family": "prop",
        "name": "missing_anchor_socket",
        "parts": [{"id": "p", "part": "flaky_plugin"}],
        "sockets": {"s": "p.tip"}
    });
    assert!(recipe::check(&rec_sock, &reg).is_empty());
    let err = recipe::assemble(&rec_sock, &reg).unwrap_err();
    assert!(matches!(err, recipe::RecipeError::Build(_)));
    assert!(
        err.to_string()
            .contains("did not produce declared anchor 'tip'")
    );
}
