//! Builders for held weapons matching `foundry/parts/weapon.py`.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::{Value, json};

use crate::geom::{self, Point2, Station};
use crate::parts::primitives::DOWN;
use crate::parts::{
    AxisSpec, Built, FnPartBuilder, ParamSpec, PartContext, PartError, PartRegistry, PartSpec,
    anchor_docs, anchors_map, param_f64, param_points_n, param_str, param_usize, spans_map,
};
use crate::vec::{self, Frame, frame_from_z};

pub fn blade_section(kind: &str, w: f64, d: f64, flat: f64) -> Result<Vec<Point2>, PartError> {
    match kind {
        "diamond" => Ok(geom::lens(w, d)),
        "hexagonal" => {
            let f = flat.clamp(0.05, 0.95) * w / 2.0;
            Ok(vec![
                [w / 2.0, 0.0],
                [f, d / 2.0],
                [-f, d / 2.0],
                [-w / 2.0, 0.0],
                [-f, -d / 2.0],
                [f, -d / 2.0],
            ])
        }
        "flat" => Ok(geom::rect(w, d, 0.0)),
        _ => Err(PartError::Build(format!(
            "blade section {kind:?}: use one of [\"diamond\", \"hexagonal\", \"flat\"]"
        ))),
    }
}

pub fn blade(params: &BTreeMap<String, Value>, ctx: &mut PartContext) -> Result<Built, PartError> {
    let length = param_f64(params, "length")?;
    let width = param_f64(params, "width")?;
    let thickness = param_f64(params, "thickness")?;
    let mut outline = param_points_n::<2>(params, "outline")?;
    let taper = param_f64(params, "taper")?;
    let section = param_str(params, "section")?;
    let flat = param_f64(params, "flat")?;
    let curve = param_f64(params, "curve")?;

    outline.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let mut ts: Vec<f64> = outline
        .iter()
        .map(|pt| if pt[0] == 0.0 { 0.0 } else { pt[0] })
        .collect();
    ts.sort_by(f64::total_cmp);
    ts.dedup_by(|a, b| *a == *b);

    let count = blade_section(section, 1.0, 1.0, flat)?.len();
    let mut stations = Vec::with_capacity(ts.len());
    for t in ts {
        let w = width * geom::curve_at(&outline, t)?;
        let d = thickness * (1.0 + (taper - 1.0) * t);
        let x = curve * t * t;
        let sec = if w > 1e-6 && d > 1e-6 {
            blade_section(section, w, d, flat)?
        } else {
            vec![[0.0, 0.0]; count]
        };
        stations.push(Station::new(Frame::from_origin([x, 0.0, t * length]), sec));
    }

    let tip_dir = if curve != 0.0 {
        vec::norm([2.0 * curve, 0.0, length])?
    } else {
        [0.0, 0.0, 1.0]
    };
    let anchors = anchors_map([
        (
            "base",
            frame_from_z([0.0, 0.0, 0.0], DOWN, [1.0, 0.0, 0.0])?,
        ),
        (
            "tip",
            frame_from_z([curve, 0.0, length], tip_dir, [1.0, 0.0, 0.0])?,
        ),
    ]);
    let mesh = geom::sweep(&stations, &ctx.region)?;
    Ok(Built {
        mesh,
        anchors,
        spans: spans_map([
            ("to_tip", [0.0, length]),
            ("across", [-width / 2.0, width / 2.0]),
        ]),
    })
}

pub fn guard(params: &BTreeMap<String, Value>, ctx: &mut PartContext) -> Result<Built, PartError> {
    let span = param_f64(params, "span")?;
    let depth = param_f64(params, "depth")?;
    let thickness = param_f64(params, "thickness")?;
    let curve = param_f64(params, "curve")?;
    let taper = param_f64(params, "taper")?;
    let n = param_usize(params, "segments")?;

    let mut stations = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let u = (i as f64) / (n as f64);
        let x = (u - 0.5) * span;
        let k = 2.0 * x / span;
        let z = depth / 2.0 - curve * k * k;
        let dz = -curve * 8.0 * x / (span * span);
        let s = 1.0 + (taper - 1.0) * (2.0 * u - 1.0).abs();
        let sec = if s > 1e-6 {
            geom::rect(depth * s, thickness * s, 0.0)
        } else {
            vec![[0.0, 0.0]; 4]
        };
        stations.push(Station::new(
            frame_from_z([x, 0.0, z], [1.0, 0.0, dz], [0.0, 0.0, 1.0])?,
            sec,
        ));
    }

    let end_z = depth / 2.0 - curve;
    let anchors = anchors_map([
        (
            "front",
            Frame::new(
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, -1.0],
            ),
        ),
        ("back", Frame::from_origin([0.0, 0.0, depth])),
        (
            "tip_l",
            frame_from_z([-span / 2.0, 0.0, end_z], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0])?,
        ),
        (
            "tip_r",
            frame_from_z([span / 2.0, 0.0, end_z], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0])?,
        ),
    ]);
    let mesh = geom::sweep(&stations, &ctx.region)?;
    Ok(Built {
        mesh,
        anchors,
        spans: spans_map([("along_span", [-span / 2.0, span / 2.0])]),
    })
}

pub fn grip(params: &BTreeMap<String, Value>, ctx: &mut PartContext) -> Result<Built, PartError> {
    let length = param_f64(params, "length")?;
    let radius = param_f64(params, "radius")?;
    let flare = param_f64(params, "flare")?;
    let waist = param_f64(params, "waist")?;
    let sides = param_usize(params, "sides")?;

    let rows = [(0.0, 1.0), (0.5, waist), (1.0, flare)];
    let stations: Vec<Station> = rows
        .iter()
        .map(|&(t, k)| {
            Station::new(
                Frame::from_origin([0.0, 0.0, t * length]),
                geom::circle(radius * k, sides),
            )
        })
        .collect();
    let anchors = anchors_map([
        ("end", Frame::from_origin([0.0, 0.0, length])),
        ("mid", Frame::from_origin([0.0, 0.0, length / 2.0])),
    ]);
    let mesh = geom::sweep(&stations, &ctx.region)?;
    Ok(Built {
        mesh,
        anchors,
        spans: spans_map([("along", [0.0, length])]),
    })
}

pub fn register(registry: &mut PartRegistry) {
    let _ = registry.register(PartSpec {
        name: "blade".to_string(),
        family: "weapon".to_string(),
        doc: "A blade from its base (at the guard) up to the tip, shaped by an outline.".to_string(),
        params: vec![
            ParamSpec::float("length", 1.0, "base to tip, metres", Some(0.01), None),
            ParamSpec::float("width", 0.08, "edge to edge at the base, metres", Some(0.001), None),
            ParamSpec::float("thickness", 0.02, "ridge to ridge at the base, metres", Some(0.001), None),
            ParamSpec::points(
                "outline",
                json!([[0.0, 1.0], [0.8, 0.9], [1.0, 0.0]]),
                "[[t, width factor], ...], t from base (0) to tip (1); a last factor of 0 is a point",
            ),
            ParamSpec::float(
                "taper",
                0.5,
                "thickness at the tip as a fraction of the base",
                Some(0.0),
                Some(2.0),
            ),
            ParamSpec::str("section", "diamond", "cross-section: diamond | hexagonal | flat"),
            ParamSpec::float(
                "flat",
                0.4,
                "hexagonal only: the flat ridge's share of the width",
                Some(0.05),
                Some(0.95),
            ),
            ParamSpec::float(
                "curve",
                0.0,
                "sideways bow of the tip (+x), metres; a sabre's sweep",
                None,
                None,
            ),
        ],
        anchors: anchor_docs([
            ("base", "the blade's root, facing down (a guard hangs here)"),
            ("tip", "the point, facing up"),
        ]),
        frame: vec![
            AxisSpec::new("to_tip", "z", Some("length"), "base (0) to tip (1)"),
            AxisSpec::new("across", "x", Some("width"), "edge to edge"),
        ],
        region: "metal".to_string(),
        builder: Arc::new(FnPartBuilder(blade)),
    });

    let _ = registry.register(PartSpec {
        name: "guard".to_string(),
        family: "weapon".to_string(),
        doc: "A crossguard across x; its blade side at z=0, the grip side at z=depth.".to_string(),
        params: vec![
            ParamSpec::float("span", 0.3, "tip to tip, metres", Some(0.01), None),
            ParamSpec::float(
                "depth",
                0.04,
                "along the blade axis, metres",
                Some(0.005),
                None,
            ),
            ParamSpec::float(
                "thickness",
                0.05,
                "front to back (y), metres",
                Some(0.005),
                None,
            ),
            ParamSpec::float(
                "curve",
                0.0,
                "how far the tips bend toward the blade, metres (negative: toward the grip)",
                None,
                None,
            ),
            ParamSpec::float(
                "taper",
                1.0,
                "tip size as a fraction of the middle",
                Some(0.0),
                Some(3.0),
            ),
            ParamSpec::int("segments", 6, "stations tip to tip", Some(2), Some(32)),
        ],
        anchors: anchor_docs([
            ("front", "the blade side, facing up"),
            ("back", "the grip side, facing down (a grip hangs here)"),
            ("tip_l", "the left tip, facing out"),
            ("tip_r", "the right tip, facing out"),
        ]),
        frame: vec![AxisSpec::new(
            "along_span",
            "x",
            Some("span"),
            "left tip (0) to right tip (1)",
        )],
        region: "trim".to_string(),
        builder: Arc::new(FnPartBuilder(guard)),
    });

    let _ = registry.register(PartSpec {
        name: "grip".to_string(),
        family: "weapon".to_string(),
        doc: "A round grip from z=0 (the guard) to z=length (the pommel end).".to_string(),
        params: vec![
            ParamSpec::float("length", 0.15, "metres", Some(0.01), None),
            ParamSpec::float(
                "radius",
                0.016,
                "at the guard end, metres",
                Some(0.003),
                None,
            ),
            ParamSpec::float(
                "flare",
                1.0,
                "radius at the pommel end as a fraction of the guard end",
                Some(0.1),
                Some(3.0),
            ),
            ParamSpec::float(
                "waist",
                1.0,
                "radius at the middle as a fraction (below 1 pinches it)",
                Some(0.1),
                Some(3.0),
            ),
            ParamSpec::int("sides", 8, "sides round the axis", Some(3), Some(32)),
        ],
        anchors: anchor_docs([
            (
                "end",
                "the pommel end, facing down the grip (a pommel hangs here)",
            ),
            ("mid", "half way"),
        ]),
        frame: vec![AxisSpec::new(
            "along",
            "z",
            Some("length"),
            "guard end (0) to pommel end (1)",
        )],
        region: "wrap".to_string(),
        builder: Arc::new(FnPartBuilder(grip)),
    });
}
