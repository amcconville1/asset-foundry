//! Pure math, geometry, parts, recipe validation, GLB codec, rigging, and animation core.

pub mod anim;
pub mod geom;
pub mod glb;
pub mod marks;
pub mod parts;
pub mod recipe;
pub mod rig;
pub mod rng;
pub mod rules;
pub mod stats;
pub mod vec;

pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};
    use std::sync::Arc;

    use serde_json::{Value, json};

    use crate::geom::{self, Mesh, Station};
    use crate::parts::{
        AxisSpec, Built, FnPartBuilder, ParamSpec, PartContext, PartDescriptor, PartError,
        PartRegistry, anchor_docs, anchors_map, param_f64, spans_map,
    };
    use crate::vec::{self, Frame};

    use super::crate_version;

    fn assert_closed_manifold_positive(mesh: &Mesh, label: &str) {
        assert!(!mesh.faces.is_empty(), "{label}: no faces");
        let mut edges: HashMap<(usize, usize), usize> = HashMap::new();
        let mut vol = 0.0;
        for &[a, b, c] in &mesh.faces {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = if u < v { (u, v) } else { (v, u) };
                *edges.entry(key).or_insert(0) += 1;
            }
            let pa = mesh.verts[a];
            let pb = mesh.verts[b];
            let pc = mesh.verts[c];
            let twice_area = vec::length(vec::cross(vec::sub(pb, pa), vec::sub(pc, pa)));
            assert!(twice_area >= 1e-12, "{label}: degenerate triangle");
            vol += vec::dot(pa, vec::cross(pb, pc)) / 6.0;
        }
        let open_edges = edges.values().filter(|&&c| c == 1).count();
        let nonmanifold_edges = edges.values().filter(|&&c| c > 2).count();
        assert_eq!(open_edges, 0, "{label}: open edges");
        assert_eq!(nonmanifold_edges, 0, "{label}: nonmanifold edges");
        assert!(vol > 0.0, "{label}: non-positive signed volume {vol}");
    }

    #[test]
    fn workspace_smoke() {
        assert!(!crate_version().is_empty());
    }

    #[test]
    fn all_ten_non_rng_parts_match_python_mesh_hash_bit_exactly() {
        let reg = PartRegistry::with_builtins();
        assert_eq!(reg.names().len(), 12);

        let cases: &[(&str, Value, &str)] = &[
            ("lathe", json!({}), "77b37f998911ac59"),
            (
                "lathe",
                json!({"profile": [[0.0, 0.0], [0.2, 0.1], [0.1, 0.3], [0.25, 0.5], [0.0, 0.6]], "sides": 12}),
                "45e9135e5c2e5518",
            ),
            (
                "lathe",
                json!({"profile": [[0.1, -0.05], [0.15, 0.05], [0.05, 0.2]], "sides": 6}),
                "4d636465fb41fb78",
            ),
            ("block", json!({}), "658c2445232e3d86"),
            (
                "block",
                json!({"size": [1.2, 0.4, 0.8], "chamfer": 0.05, "taper": 0.75}),
                "09d19242d3fc8fb7",
            ),
            (
                "block",
                json!({"size": [0.3, 0.6, 0.2], "chamfer": 0.0, "taper": 1.5}),
                "9e067b2b31c56eb3",
            ),
            ("loft", json!({}), "c433fe6ec9953e95"),
            (
                "loft",
                json!({"sections": [[0.0, 0.2, 0.1], [0.5, 0.3, 0.2], [1.0, 0.0, 0.0]], "shape": "lens", "sides": 8}),
                "ddafb81d9a140908",
            ),
            (
                "loft",
                json!({"sections": [[0.0, 0.0, 0.0], [0.4, 0.2, 0.15], [1.2, 0.1, 0.1]], "shape": "round", "sides": 12}),
                "bcad820615c267a0",
            ),
            ("blade", json!({}), "a38db167d1f7e571"),
            (
                "blade",
                json!({"length": 1.5, "width": 0.12, "thickness": 0.03, "outline": [[1.0, 0.0], [0.0, 1.0], [0.6, 1.2]], "taper": 0.2, "section": "hexagonal", "flat": 0.5, "curve": 0.15}),
                "a7dfed8008276a21",
            ),
            (
                "blade",
                json!({"length": 0.8, "width": 0.06, "thickness": 0.015, "section": "flat", "curve": -0.08, "taper": 0.8}),
                "ec26f95c61217f29",
            ),
            ("guard", json!({}), "77787b265d166700"),
            (
                "guard",
                json!({"span": 0.5, "depth": 0.06, "thickness": 0.08, "curve": 0.05, "taper": 0.4, "segments": 10}),
                "a3779d0492852b9f",
            ),
            (
                "guard",
                json!({"span": 0.25, "depth": 0.03, "thickness": 0.04, "curve": -0.04, "taper": 1.5, "segments": 4}),
                "9035324b470f350d",
            ),
            ("grip", json!({}), "2240a5881ee3b6bc"),
            (
                "grip",
                json!({"length": 0.28, "radius": 0.022, "flare": 1.4, "waist": 0.75, "sides": 12}),
                "4f0cc5f457fa84bb",
            ),
            (
                "grip",
                json!({"length": 0.12, "radius": 0.014, "flare": 0.8, "waist": 1.2, "sides": 6}),
                "3ef062b141cdd04e",
            ),
            ("shell_lame", json!({}), "280b00c4392b7ac0"),
            (
                "shell_lame",
                json!({"radius": 0.25, "arc_deg": 200.0, "height": 0.3, "thickness": 0.02, "taper": 0.7, "dome": 0.15, "ridge": 0.03, "segments": 16, "rows": 6}),
                "e391ba5a2e20317c",
            ),
            (
                "shell_lame",
                json!({"radius": 0.12, "arc_deg": 90.0, "height": 0.15, "thickness": 0.01, "taper": 1.2, "dome": -0.1, "ridge": 0.0, "segments": 8, "rows": 3}),
                "0a78de7c2f163fde",
            ),
            ("arch_voussoirs", json!({}), "d53216064296ceec"),
            (
                "arch_voussoirs",
                json!({"span": 3.2, "rise": 1.2, "depth": 0.8, "thickness": 0.4, "stones": 8, "pointed": 0.0, "chamfer": 0.0, "gap": 0.02, "keystone_scale": 1.2}),
                "067dd1b30b877be6",
            ),
            (
                "arch_voussoirs",
                json!({"span": 2.0, "rise": 2.2, "depth": 0.5, "thickness": 0.3, "stones": 9, "pointed": 1.0, "chamfer": 0.03, "gap": 0.01, "keystone_scale": 1.3}),
                "ad40675d57ca4121",
            ),
            ("pleated_cloth", json!({}), "3617780f144208e9"),
            (
                "pleated_cloth",
                json!({"width": 0.9, "length": 1.8, "thickness": 0.018, "pleats": 6, "pleat_depth": 0.05, "taper": 1.4, "wave": -0.08, "segments": 24, "rows": 10}),
                "25a797b72421ea56",
            ),
            (
                "pleated_cloth",
                json!({"width": 0.4, "length": 0.7, "thickness": 0.008, "pleats": 2, "pleat_depth": 0.0, "taper": 0.7, "wave": 0.1, "segments": 10, "rows": 4}),
                "5f685e2ecd5f2254",
            ),
            ("tube_spline", json!({}), "e5b4e111d8842948"),
            (
                "tube_spline",
                json!({"points": [[0.0, 0.0, 0.0, 0.25], [0.15, 0.0, 1.0, 0.18], [-0.10, 0.1, 2.2, 0.10], [-0.35, 0.2, 3.0, 0.04]], "sides": 12, "subdivisions": 3, "flutes": 6, "flute_amp": 0.12, "twist_deg": 90.0, "uv_v_scale": 2.0, "color_base": [0.2, 0.1, 0.05], "color_tip": [0.5, 0.8, 0.2]}),
                "a0a02305dfea1e2d",
            ),
            (
                "tube_spline",
                json!({"points": [[0.0, 0.0, 0.0, 0.1], [0.0, 0.0, 1.0, 0.05]], "sides": 8, "subdivisions": 1, "twist_deg": -45.0}),
                "3e1a9632b84040f8",
            ),
        ];

        for (i, &(name, ref overrides, expected_hash)) in cases.iter().enumerate() {
            let spec = reg.get(name).unwrap();
            let map: BTreeMap<String, Value> = overrides
                .as_object()
                .unwrap()
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            let mut ctx = PartContext::new(0, "p", &spec.region);
            let built = reg.build_with_defaults(name, &map, &mut ctx).unwrap();
            assert_eq!(
                built.mesh.hash(),
                expected_hash,
                "case {i} ({name}) hash mismatch"
            );
            assert_closed_manifold_positive(&built.mesh, &format!("{name}[{i}]"));
        }
    }

    #[test]
    fn masonry_wall_and_displaced_blob_are_deterministic_and_manifold() {
        let reg = PartRegistry::with_builtins();

        for (name, ov) in [
            ("masonry_wall", json!({})),
            ("masonry_wall", json!({"crenellations": 4, "chamfer": 0.0})),
            ("displaced_blob", json!({})),
            (
                "displaced_blob",
                json!({
                    "scale": [1.2, 0.9, 0.6],
                    "detail": 3,
                    "noise_amp": 0.22,
                    "flatten_bottom": 0.35,
                    "color_top": [0.45, 0.60, 0.25],
                    "color_bottom": [0.12, 0.22, 0.10]
                }),
            ),
        ] {
            let spec = reg.get(name).unwrap();
            let map: BTreeMap<String, Value> = ov
                .as_object()
                .unwrap()
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            let mut ctx1 = PartContext::new(7, "part_a", &spec.region);
            let mut ctx2 = PartContext::new(7, "part_a", &spec.region);
            let mut ctx3 = PartContext::new(8, "part_a", &spec.region);
            let b1 = reg.build_with_defaults(name, &map, &mut ctx1).unwrap();
            let b2 = reg.build_with_defaults(name, &map, &mut ctx2).unwrap();
            let b3 = reg.build_with_defaults(name, &map, &mut ctx3).unwrap();
            assert_eq!(b1.mesh.hash(), b2.mesh.hash());
            assert_ne!(b1.mesh.hash(), b3.mesh.hash());
            assert_closed_manifold_positive(&b1.mesh, name);
            assert_closed_manifold_positive(&b3.mesh, name);
        }

        // Verify displaced_blob detail 2 tris count = 320 and bottom grounded at z=0
        let spec = reg.get("displaced_blob").unwrap();
        let mut ov = BTreeMap::new();
        ov.insert("flatten_bottom".into(), json!(0.35));
        ov.insert("color_top".into(), json!([0.45, 0.60, 0.25]));
        ov.insert("color_bottom".into(), json!([0.12, 0.22, 0.10]));
        let mut ctx = PartContext::new(0, "mound", &spec.region);
        let built = reg
            .build_with_defaults("displaced_blob", &ov, &mut ctx)
            .unwrap();
        assert_eq!(built.mesh.faces.len(), 320);
        let (lo, _) = built.mesh.bounds().unwrap();
        assert!(lo[2].abs() < 1e-6);
        assert_eq!(
            built.mesh.colors.as_ref().map(Vec::len),
            Some(built.mesh.verts.len())
        );
    }

    #[test]
    fn external_plugin_part_can_be_registered_and_built() {
        let mut reg = PartRegistry::with_builtins();
        let desc = PartDescriptor {
            name: "custom_pyramid".to_string(),
            family: "prop".to_string(),
            doc: "External plugin pyramid".to_string(),
            region: "stone".to_string(),
            params: vec![
                ParamSpec::float("width", 1.0, "base width", Some(0.1), None),
                ParamSpec::float("height", 1.0, "apex height", Some(0.1), None),
            ],
            anchors: anchor_docs([("top", "apex")]),
            frame: vec![AxisSpec::new("height", "z", Some("height"), "base to apex")],
        };

        let builder = Arc::new(FnPartBuilder(
            |params: &BTreeMap<String, Value>, ctx: &mut PartContext| -> Result<Built, PartError> {
                let w = param_f64(params, "width")?;
                let h = param_f64(params, "height")?;
                let stations = vec![
                    Station::new(Frame::from_origin([0.0, 0.0, 0.0]), geom::rect(w, w, 0.0)),
                    Station::new(Frame::from_origin([0.0, 0.0, h]), vec![[0.0, 0.0]; 4]),
                ];
                let mesh = geom::sweep(&stations, &ctx.region)?;
                Ok(Built {
                    mesh,
                    anchors: anchors_map([("top", Frame::from_origin([0.0, 0.0, h]))]),
                    spans: spans_map([("height", [0.0, h])]),
                })
            },
        ));

        reg.register_plugin(desc, builder).unwrap();
        let spec = reg.get("custom_pyramid").unwrap();
        assert_eq!(spec.describe()["part"], "custom_pyramid");

        let mut overrides = BTreeMap::new();
        overrides.insert("width".to_string(), json!(2.0));
        overrides.insert("height".to_string(), json!(3.0));
        let mut ctx = PartContext::new(0, "pyr", "stone");
        let built = reg
            .build_with_defaults("custom_pyramid", &overrides, &mut ctx)
            .unwrap();
        assert_closed_manifold_positive(&built.mesh, "custom_pyramid");
    }
}
