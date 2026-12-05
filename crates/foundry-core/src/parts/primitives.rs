//! Family-free primitives matching `foundry/parts/primitives.py`.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::{Value, json};

use crate::geom::{self, Station};
use crate::parts::{
    AxisSpec, Built, FnPartBuilder, ParamSpec, PartContext, PartError, PartRegistry, PartSpec,
    anchor_docs, anchors_map, param_f64, param_points_n, param_str, param_usize, param_vec3,
    spans_map,
};
use crate::vec::{Frame, Vec3, frame_from_z};

pub const UP: Vec3 = [0.0, 0.0, 1.0];
pub const DOWN: Vec3 = [0.0, 0.0, -1.0];

pub fn ends(height: f64) -> Result<BTreeMap<String, Frame>, PartError> {
    Ok(anchors_map([
        (
            "base",
            frame_from_z([0.0, 0.0, 0.0], DOWN, [1.0, 0.0, 0.0])?,
        ),
        ("top", Frame::from_origin([0.0, 0.0, height])),
        ("mid", Frame::from_origin([0.0, 0.0, height / 2.0])),
    ]))
}

pub fn lathe(params: &BTreeMap<String, Value>, ctx: &mut PartContext) -> Result<Built, PartError> {
    let profile = param_points_n::<2>(params, "profile")?;
    if profile.is_empty() {
        return Err(PartError::InvalidParam {
            name: "profile",
            reason: "needs at least 2 profile points".to_string(),
        });
    }
    let sides = param_usize(params, "sides")?;
    let mut stations = Vec::with_capacity(profile.len());
    for &[r, h] in &profile {
        let sec = if r > 0.0 {
            geom::circle(r.max(0.0), sides)
        } else {
            vec![[0.0, 0.0]; sides]
        };
        stations.push(Station::new(Frame::from_origin([0.0, 0.0, h]), sec));
    }
    let first = profile[0][1];
    let top = profile[profile.len() - 1][1];
    let mesh = geom::sweep(&stations, &ctx.region)?;
    Ok(Built {
        mesh,
        anchors: ends(top)?,
        spans: spans_map([("height", [first, top])]),
    })
}

pub fn block(params: &BTreeMap<String, Value>, ctx: &mut PartContext) -> Result<Built, PartError> {
    let [w, d, h] = param_vec3(params, "size")?;
    let chamfer = param_f64(params, "chamfer")?;
    let taper = param_f64(params, "taper")?;
    let section = geom::rect(w, d, chamfer);
    let top = geom::scaled(&section, taper, taper);
    let stations = vec![
        Station::new(Frame::from_origin([0.0, 0.0, 0.0]), section),
        Station::new(Frame::from_origin([0.0, 0.0, h]), top),
    ];
    let mesh = geom::sweep(&stations, &ctx.region)?;
    Ok(Built {
        mesh,
        anchors: ends(h)?,
        spans: spans_map([("height", [0.0, h]), ("width", [-w / 2.0, w / 2.0])]),
    })
}

fn loft_section(shape: &str, w: f64, d: f64, sides: usize) -> Result<Vec<geom::Point2>, PartError> {
    match shape {
        "rect" => Ok(geom::rect(w, d, 0.0)),
        "lens" => Ok(geom::lens(w, d)),
        "round" => Ok(geom::scaled(&geom::circle(1.0, sides), w / 2.0, d / 2.0)),
        _ => Err(PartError::Build(format!(
            "loft shape {shape:?}: use one of [\"lens\", \"rect\", \"round\"]"
        ))),
    }
}

pub fn loft(params: &BTreeMap<String, Value>, ctx: &mut PartContext) -> Result<Built, PartError> {
    let sections = param_points_n::<3>(params, "sections")?;
    if sections.is_empty() {
        return Err(PartError::InvalidParam {
            name: "sections",
            reason: "needs at least 2 sections".to_string(),
        });
    }
    let shape = param_str(params, "shape")?;
    let sides = param_usize(params, "sides")?;
    let count = loft_section(shape, 1.0, 1.0, sides)?.len();

    let mut stations = Vec::with_capacity(sections.len());
    for &[h, w, d] in &sections {
        let sec = if w > 0.0 && d > 0.0 {
            loft_section(shape, w, d, sides)?
        } else {
            vec![[0.0, 0.0]; count]
        };
        stations.push(Station::new(Frame::from_origin([0.0, 0.0, h]), sec));
    }
    let first = sections[0][0];
    let last = sections[sections.len() - 1][0];
    let mesh = geom::sweep(&stations, &ctx.region)?;
    Ok(Built {
        mesh,
        anchors: ends(last)?,
        spans: spans_map([("height", [first, last])]),
    })
}

pub fn register(registry: &mut PartRegistry) {
    let _ = registry.register(PartSpec {
        name: "lathe".to_string(),
        family: "any".to_string(),
        doc: "A profile turned round the z axis: pommels, bottles, pots, pillars, rings."
            .to_string(),
        params: vec![
            ParamSpec::points(
                "profile",
                json!([[0.0, 0.0], [0.05, 0.02], [0.05, 0.08], [0.0, 0.1]]),
                "[[radius, height], ...] from the base up; a radius of 0 closes the end to a point",
            ),
            ParamSpec::int("sides", 8, "sides round the axis", Some(3), Some(64)),
        ],
        anchors: anchor_docs([
            ("base", "below the first profile point, facing down"),
            ("top", "above the last"),
            ("mid", "half height"),
        ]),
        frame: vec![AxisSpec::new("height", "z", None, "base to top")],
        region: "base".to_string(),
        builder: Arc::new(FnPartBuilder(lathe)),
    });

    let _ = registry.register(PartSpec {
        name: "block".to_string(),
        family: "any".to_string(),
        doc: "A box from z=0 up, corners optionally chamfered: bricks, slabs, crates, plinths."
            .to_string(),
        params: vec![
            ParamSpec::vec3(
                "size",
                [0.5, 0.5, 0.5],
                "[width (x), depth (y), height (z)] metres",
                Some(0.001),
                None,
            ),
            ParamSpec::float(
                "chamfer",
                0.0,
                "corner cut in metres, round the vertical edges",
                Some(0.0),
                None,
            ),
            ParamSpec::float(
                "taper",
                1.0,
                "top size as a fraction of the bottom",
                Some(0.0),
                Some(4.0),
            ),
        ],
        anchors: anchor_docs([
            ("base", "bottom face, facing down"),
            ("top", "top face"),
            ("mid", "half height"),
        ]),
        frame: vec![
            AxisSpec::new("height", "z", Some("size.2"), "base to top"),
            AxisSpec::new("width", "x", Some("size.0"), "left to right"),
        ],
        region: "base".to_string(),
        builder: Arc::new(FnPartBuilder(block)),
    });

    let _ = registry.register(PartSpec {
        name: "loft".to_string(),
        family: "any".to_string(),
        doc: "Sections stacked up z, each [height, width, depth]; a 0 width closes to a point. Hafts, posts, tapered columns, horns (straight), crystals.".to_string(),
        params: vec![
            ParamSpec::points(
                "sections",
                json!([[0.0, 0.1, 0.1], [1.0, 0.1, 0.1]]),
                "[[height, width, depth], ...] from the base up",
            ),
            ParamSpec::str("shape", "rect", "section shape: rect | lens | round"),
            ParamSpec::int("sides", 8, "sides for a round shape", Some(3), Some(64)),
        ],
        anchors: anchor_docs([
            ("base", "below the first section, facing down"),
            ("top", "above the last"),
            ("mid", "half height"),
        ]),
        frame: vec![AxisSpec::new("height", "z", None, "base to top")],
        region: "base".to_string(),
        builder: Arc::new(FnPartBuilder(loft)),
    });
}
