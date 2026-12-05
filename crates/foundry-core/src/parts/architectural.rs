//! Composable architectural, masonry, armor-shell, and cloth-drape part builders,
//! matching `foundry/parts/architectural.py`.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::sync::Arc;

use serde_json::Value;

use crate::geom::{self, Mesh, Point2, Station};
use crate::parts::primitives::DOWN;
use crate::parts::{
    AxisSpec, Built, FnPartBuilder, ParamSpec, PartContext, PartError, PartRegistry, PartSpec,
    anchor_docs, anchors_map, param_f64, param_usize, spans_map,
};
use crate::vec::{self, Frame, Vec3, frame_from_z};

fn add_quad(mesh: &mut Mesh, a: usize, b: usize, c: usize, d: usize, region: &str) {
    mesh.add_face(a, b, c, region);
    mesh.add_face(a, c, d, region);
}

fn thick_ribbon_mesh(
    outer: &[Vec<Vec3>],
    inner: &[Vec<Vec3>],
    region: &str,
) -> Result<Mesh, PartError> {
    let rows = outer.len();
    let cols = outer.first().map(Vec::len).unwrap_or(0);
    if rows < 2 || cols < 2 {
        return Err(PartError::Build(
            "thick ribbon needs at least a 2x2 grid".to_string(),
        ));
    }
    let mut mesh = Mesh::new();
    let o_idx: Vec<Vec<usize>> = outer
        .iter()
        .map(|row| row.iter().map(|&p| mesh.add_vert(p)).collect())
        .collect();
    let i_idx: Vec<Vec<usize>> = inner
        .iter()
        .map(|row| row.iter().map(|&p| mesh.add_vert(p)).collect())
        .collect();

    for r in 0..(rows - 1) {
        for c in 0..(cols - 1) {
            add_quad(
                &mut mesh,
                o_idx[r][c],
                o_idx[r + 1][c],
                o_idx[r + 1][c + 1],
                o_idx[r][c + 1],
                region,
            );
            add_quad(
                &mut mesh,
                i_idx[r][c],
                i_idx[r][c + 1],
                i_idx[r + 1][c + 1],
                i_idx[r + 1][c],
                region,
            );
        }
    }

    // Bottom (r = 0) and top (r = rows - 1) rims
    for c in 0..(cols - 1) {
        add_quad(
            &mut mesh,
            i_idx[0][c],
            o_idx[0][c],
            o_idx[0][c + 1],
            i_idx[0][c + 1],
            region,
        );
        add_quad(
            &mut mesh,
            i_idx[rows - 1][c],
            i_idx[rows - 1][c + 1],
            o_idx[rows - 1][c + 1],
            o_idx[rows - 1][c],
            region,
        );
    }

    // Left (c = 0) and right (c = cols - 1) rims
    for r in 0..(rows - 1) {
        add_quad(
            &mut mesh,
            i_idx[r][0],
            i_idx[r + 1][0],
            o_idx[r + 1][0],
            o_idx[r][0],
            region,
        );
        add_quad(
            &mut mesh,
            i_idx[r][cols - 1],
            o_idx[r][cols - 1],
            o_idx[r + 1][cols - 1],
            i_idx[r + 1][cols - 1],
            region,
        );
    }

    Ok(mesh)
}

fn chamfered_stone(
    w: f64,
    d: f64,
    h: f64,
    chamfer: f64,
    origin: Vec3,
    region: &str,
) -> Result<Mesh, PartError> {
    let ch = chamfer.min(w * 0.22).min(d * 0.22).min(h * 0.22);
    let [ox, oy, oz] = origin;
    if ch <= 1e-5 {
        let sec = geom::rect(w, d, 0.0);
        let stations = vec![
            Station::new(Frame::from_origin([ox, oy, oz]), sec.clone()),
            Station::new(Frame::from_origin([ox, oy, oz + h]), sec),
        ];
        return Ok(geom::sweep(&stations, region)?);
    }
    let full = geom::rect(w, d, ch);
    let inset = geom::rect(
        (w - 2.0 * ch).max(w * 0.4),
        (d - 2.0 * ch).max(d * 0.4),
        ch * 0.6,
    );
    let stations = vec![
        Station::new(Frame::from_origin([ox, oy, oz]), inset.clone()),
        Station::new(Frame::from_origin([ox, oy, oz + ch]), full.clone()),
        Station::new(Frame::from_origin([ox, oy, oz + h - ch]), full),
        Station::new(Frame::from_origin([ox, oy, oz + h]), inset),
    ];
    Ok(geom::sweep(&stations, region)?)
}

pub fn shell_lame(
    params: &BTreeMap<String, Value>,
    ctx: &mut PartContext,
) -> Result<Built, PartError> {
    let radius = param_f64(params, "radius")?;
    let arc_rad = param_f64(params, "arc_deg")?.to_radians();
    let height = param_f64(params, "height")?;
    let thick = param_f64(params, "thickness")?.min(radius * 0.75);
    let taper = param_f64(params, "taper")?;
    let dome = param_f64(params, "dome")?;
    let ridge = param_f64(params, "ridge")?;
    let segs = param_usize(params, "segments")?;
    let rows = param_usize(params, "rows")?;

    let mut outer = Vec::with_capacity(rows + 1);
    let mut inner = Vec::with_capacity(rows + 1);
    for r in 0..=rows {
        let v = (r as f64) / (rows as f64);
        let z = v * height;
        let rad_v =
            (radius * (vec::lerp(1.0, taper, v) + dome * (PI * v).sin())).max(thick + 0.003);
        let mut o_row = Vec::with_capacity(segs + 1);
        let mut i_row = Vec::with_capacity(segs + 1);
        for c in 0..=segs {
            let u = (c as f64) / (segs as f64);
            let ang = -0.5 * arc_rad + arc_rad * u;
            let crest = (1.0 - (2.0 * u - 1.0).abs() * 3.0).max(0.0);
            let r_out = rad_v + ridge * (crest * crest);
            let r_in = (rad_v - thick).max(0.002);
            let (sa, ca) = ang.sin_cos();
            o_row.push([r_out * sa, r_out * ca, z]);
            i_row.push([r_in * sa, r_in * ca, z]);
        }
        outer.push(o_row);
        inner.push(i_row);
    }

    let mesh = thick_ribbon_mesh(&outer, &inner, &ctx.region)?;
    let mid_r = (radius * (0.5 * (1.0 + taper) + dome)).max(thick + 0.003);
    let anchors = anchors_map([
        (
            "base",
            frame_from_z([0.0, 0.0, 0.0], DOWN, [1.0, 0.0, 0.0])?,
        ),
        ("top", Frame::from_origin([0.0, 0.0, height])),
        ("mid", Frame::from_origin([0.0, 0.0, height * 0.5])),
        (
            "outer",
            frame_from_z(
                [0.0, mid_r + ridge, height * 0.5],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
            )?,
        ),
        (
            "inner",
            frame_from_z(
                [0.0, (mid_r - thick).max(0.002), height * 0.5],
                [0.0, -1.0, 0.0],
                [-1.0, 0.0, 0.0],
            )?,
        ),
    ]);
    Ok(Built {
        mesh,
        anchors,
        spans: spans_map([("height", [0.0, height])]),
    })
}

pub fn masonry_wall(
    params: &BTreeMap<String, Value>,
    ctx: &mut PartContext,
) -> Result<Built, PartError> {
    let width = param_f64(params, "width")?;
    let height = param_f64(params, "height")?;
    let depth = param_f64(params, "depth")?;
    let rows = param_usize(params, "rows")?;
    let cols = param_usize(params, "cols")?;
    let chamfer = param_f64(params, "chamfer")?;
    let gap = param_f64(params, "gap")?;
    let jitter = param_f64(params, "jitter")?;
    let crens = param_usize(params, "crenellations")?;
    let merlon_h = param_f64(params, "merlon_height")?;

    let mut mesh = Mesh::new();
    let row_h = height / (rows as f64);
    let col_w = width / (cols as f64);
    let x_min = -width * 0.5;
    let x_max = width * 0.5;

    for r in 0..rows {
        let z0 = (r as f64) * row_h + gap * 0.5;
        let bh = (row_h - gap).max(0.02);
        let stagger = if r % 2 == 1 && cols > 1 {
            col_w * 0.5
        } else {
            0.0
        };
        let start_c: isize = if stagger > 0.0 { -1 } else { 0 };
        for c in start_c..(cols as isize) {
            let sx0 = x_min.max(x_min + (c as f64) * col_w + stagger);
            let sx1 = x_max.min(x_min + ((c + 1) as f64) * col_w + stagger);
            let span = sx1 - sx0;
            if span <= gap + 0.02 {
                continue;
            }
            let bw = span - gap;
            let cx = 0.5 * (sx0 + sx1);
            let dy = ctx.rng.uniform(-jitter, jitter);
            let bd = (depth + ctx.rng.uniform(-jitter * 0.5, jitter * 0.5)).max(0.05);
            mesh.extend(&chamfered_stone(
                bw,
                bd,
                bh,
                chamfer,
                [cx, dy, z0],
                &ctx.region,
            )?);
        }
    }

    let mut top_z = height;
    if crens > 0 {
        let slot_w = width / (crens as f64);
        let merlon_w = (slot_w * 0.56 - gap).max(0.08);
        let cap_h = (merlon_h * 0.28).min(0.14);
        let body_h = (merlon_h - cap_h - gap).max(0.04);
        for i in 0..crens {
            let cx = x_min + ((i as f64) + 0.5) * slot_w;
            let dy = ctx.rng.uniform(-jitter * 0.5, jitter * 0.5);
            mesh.extend(&chamfered_stone(
                merlon_w,
                depth * 0.96,
                body_h,
                chamfer,
                [cx, dy, height + gap * 0.5],
                &ctx.region,
            )?);
            mesh.extend(&chamfered_stone(
                merlon_w + chamfer * 1.4,
                depth + chamfer * 1.4,
                cap_h,
                chamfer * 0.8,
                [cx, dy, height + body_h + gap],
                &ctx.region,
            )?);
        }
        top_z = height + body_h + cap_h + gap;
    }

    let anchors = anchors_map([
        (
            "base",
            frame_from_z([0.0, 0.0, 0.0], DOWN, [1.0, 0.0, 0.0])?,
        ),
        ("top", Frame::from_origin([0.0, 0.0, top_z])),
        ("mid", Frame::from_origin([0.0, 0.0, height * 0.5])),
        ("left", Frame::from_origin([x_min, 0.0, 0.0])),
        ("right", Frame::from_origin([x_max, 0.0, 0.0])),
    ]);
    Ok(Built {
        mesh,
        anchors,
        spans: spans_map([("width", [x_min, x_max]), ("height", [0.0, top_z])]),
    })
}

fn arch_point(t: f64, span: f64, rise: f64, pointed: f64) -> Point2 {
    let half = span * 0.5;
    let theta = PI * (1.0 - t);
    let rx = half * theta.cos();
    let rz = rise * theta.sin();
    if pointed <= 1e-6 {
        return [rx, rz];
    }

    let cx = ((rise * rise - half * half) / span).max(0.0);
    let rad = cx + half;
    let a_apex = rise.atan2(-cx);
    let (px, mut pz) = if t <= 0.5 {
        let u = t * 2.0;
        let a = vec::lerp(PI, a_apex, u);
        (cx + rad * a.cos(), rad * a.sin())
    } else {
        let u = (t - 0.5) * 2.0;
        let a = vec::lerp(PI - a_apex, 0.0, u);
        (-cx + rad * a.cos(), rad * a.sin())
    };
    if rise < half {
        let scale_z = rise / rad.max(1e-6);
        pz *= scale_z;
    }
    [vec::lerp(rx, px, pointed), vec::lerp(rz, pz, pointed)]
}

fn arch_outward_normal(t: f64, span: f64, rise: f64, pointed: f64) -> Point2 {
    let eps = 1e-4;
    let t0 = (t - eps).max(0.0);
    let t1 = (t + eps).min(1.0);
    let [x0, z0] = arch_point(t0, span, rise, pointed);
    let [x1, z1] = arch_point(t1, span, rise, pointed);
    let dx = x1 - x0;
    let dz = z1 - z0;
    let nx = -dz;
    let nz = dx;
    let n = nx.hypot(nz);
    if n > 1e-9 {
        [nx / n, nz / n]
    } else {
        [0.0, 1.0]
    }
}

fn inset_poly(poly: &[Point2], amount: f64) -> Vec<Point2> {
    let n = poly.len() as f64;
    let cx = poly.iter().map(|p| p[0]).sum::<f64>() / n;
    let cy = poly.iter().map(|p| p[1]).sum::<f64>() / n;
    poly.iter()
        .map(|&[x, y]| {
            let dx = x - cx;
            let dy = y - cy;
            let dist = dx.hypot(dy);
            let s = if dist > 1e-9 {
                ((dist - amount) / dist).max(0.25)
            } else {
                1.0
            };
            [cx + dx * s, cy + dy * s]
        })
        .collect()
}

pub fn arch_voussoirs(
    params: &BTreeMap<String, Value>,
    ctx: &mut PartContext,
) -> Result<Built, PartError> {
    let span = param_f64(params, "span")?;
    let rise = param_f64(params, "rise")?;
    let depth = param_f64(params, "depth")?;
    let thick = param_f64(params, "thickness")?;
    let count = param_usize(params, "stones")?;
    let pointed = param_f64(params, "pointed")?;
    let chamfer = param_f64(params, "chamfer")?;
    let gap = param_f64(params, "gap")?;
    let key_scale = param_f64(params, "keystone_scale")?;

    let mut mesh = Mesh::new();
    let y_frame = |y_pos: f64| {
        Frame::new(
            [0.0, y_pos, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        )
    };

    let has_keystone = count % 2 == 1;
    let key_idx = count / 2;
    let arc_len = (PI * 0.5 * (span * 0.5 + rise)).max(0.5);
    let dt_gap = (0.35 / (count as f64)).min((gap / arc_len) * 0.5);

    for i in 0..count {
        let mut t0 = (i as f64) / (count as f64) + dt_gap;
        let mut t1 = ((i + 1) as f64) / (count as f64) - dt_gap;
        if t1 <= t0 + 1e-4 {
            t0 = (i as f64) / (count as f64);
            t1 = ((i + 1) as f64) / (count as f64);
        }
        let is_key = has_keystone && (i == key_idx);
        let st_thick = thick * if is_key { key_scale } else { 1.0 };
        let st_depth = depth + if is_key { chamfer * 1.5 } else { 0.0 };

        let p0 = arch_point(t0, span, rise, pointed);
        let p1 = arch_point(t1, span, rise, pointed);
        let n0 = arch_outward_normal(t0, span, rise, pointed);
        let n1 = arch_outward_normal(t1, span, rise, pointed);
        let q0 = [p0[0] + n0[0] * st_thick, p0[1] + n0[1] * st_thick];
        let q1 = [p1[0] + n1[0] * st_thick, p1[1] + n1[1] * st_thick];

        let poly = vec![p0, p1, q1, q0];
        let ch = chamfer.min(st_depth * 0.22).min(st_thick * 0.2);
        let hd = st_depth * 0.5;
        let stations = if ch <= 1e-5 {
            vec![
                Station::new(y_frame(hd), poly.clone()),
                Station::new(y_frame(-hd), poly),
            ]
        } else {
            let inset = inset_poly(&poly, ch);
            vec![
                Station::new(y_frame(hd), inset.clone()),
                Station::new(y_frame(hd - ch), poly.clone()),
                Station::new(y_frame(-hd + ch), poly),
                Station::new(y_frame(-hd), inset),
            ]
        };
        mesh.extend(&geom::sweep(&stations, &ctx.region)?);
    }

    let apex_top = rise + thick * if has_keystone { key_scale } else { 1.0 };
    let anchors = anchors_map([
        (
            "base",
            frame_from_z([0.0, 0.0, 0.0], DOWN, [1.0, 0.0, 0.0])?,
        ),
        ("apex", Frame::from_origin([0.0, 0.0, apex_top])),
        ("center", Frame::from_origin([0.0, 0.0, rise * 0.5])),
        (
            "left_spring",
            frame_from_z([-span * 0.5, 0.0, 0.0], DOWN, [1.0, 0.0, 0.0])?,
        ),
        (
            "right_spring",
            frame_from_z([span * 0.5, 0.0, 0.0], DOWN, [1.0, 0.0, 0.0])?,
        ),
    ]);
    Ok(Built {
        mesh,
        anchors,
        spans: spans_map([("span", [-span * 0.5, span * 0.5]), ("rise", [0.0, rise])]),
    })
}

pub fn pleated_cloth(
    params: &BTreeMap<String, Value>,
    ctx: &mut PartContext,
) -> Result<Built, PartError> {
    let width = param_f64(params, "width")?;
    let length = param_f64(params, "length")?;
    let thick = param_f64(params, "thickness")?;
    let pleats = param_usize(params, "pleats")?;
    let pleat_d = param_f64(params, "pleat_depth")?;
    let taper = param_f64(params, "taper")?;
    let wave = param_f64(params, "wave")?;
    let segs = param_usize(params, "segments")?;
    let rows = param_usize(params, "rows")?;

    let mut outer = Vec::with_capacity(rows + 1);
    let mut inner = Vec::with_capacity(rows + 1);
    let ht = thick * 0.5;
    for r in 0..=rows {
        let v = (r as f64) / (rows as f64);
        let z = v * length;
        let w_v = width * vec::lerp(taper, 1.0, v);
        let fold_env = 1.0 - 0.85 * (v * v);
        let bow = wave * (PI * v).sin() * (1.0 - 0.35 * v);
        let mut o_row = Vec::with_capacity(segs + 1);
        let mut i_row = Vec::with_capacity(segs + 1);
        for c in 0..=segs {
            let u = (c as f64) / (segs as f64);
            let x = (u - 0.5) * w_v;
            let y_mid = bow + pleat_d * fold_env * (2.0 * PI * (pleats as f64) * u).cos();
            o_row.push([x, y_mid + ht, z]);
            i_row.push([x, y_mid - ht, z]);
        }
        outer.push(o_row);
        inner.push(i_row);
    }

    let mesh = thick_ribbon_mesh(&outer, &inner, &ctx.region)?;
    let anchors = anchors_map([
        ("top", Frame::from_origin([0.0, 0.0, length])),
        (
            "bottom",
            frame_from_z([0.0, 0.0, 0.0], DOWN, [1.0, 0.0, 0.0])?,
        ),
        ("mid", Frame::from_origin([0.0, 0.0, length * 0.5])),
    ]);
    Ok(Built {
        mesh,
        anchors,
        spans: spans_map([
            ("width", [-width * 0.5, width * 0.5]),
            ("length", [0.0, length]),
        ]),
    })
}

pub fn register(registry: &mut PartRegistry) {
    let _ = registry.register(PartSpec {
        name: "shell_lame".to_string(),
        family: "any".to_string(),
        doc: "Curved thickened plate shell facing +y: pauldrons, cuirass plates, greaves, helm shells, curved trim.".to_string(),
        params: vec![
            ParamSpec::float("radius", 0.16, "outer radius at base (metres)", Some(0.01), None),
            ParamSpec::float(
                "arc_deg",
                140.0,
                "angular span round z (degrees)",
                Some(15.0),
                Some(350.0),
            ),
            ParamSpec::float("height", 0.18, "height along z (metres)", Some(0.01), None),
            ParamSpec::float("thickness", 0.014, "wall thickness (metres)", Some(0.002), None),
            ParamSpec::float(
                "taper",
                0.88,
                "top radius as fraction of base radius",
                Some(0.2),
                Some(2.0),
            ),
            ParamSpec::float(
                "dome",
                0.06,
                "mid-height outward bulge as fraction of radius",
                Some(-0.4),
                Some(0.4),
            ),
            ParamSpec::float(
                "ridge",
                0.01,
                "central spine ridge protrusion along midline (metres)",
                Some(0.0),
                Some(0.08),
            ),
            ParamSpec::int("segments", 12, "segments across the arc", Some(3), Some(48)),
            ParamSpec::int("rows", 4, "vertical subdivisions along height", Some(2), Some(24)),
        ],
        anchors: anchor_docs([
            ("base", "bottom centre, facing down"),
            ("top", "top centre, facing up"),
            ("mid", "vertical centre"),
            ("outer", "mid-height front outer face, facing +y"),
            ("inner", "mid-height inner face, facing -y"),
        ]),
        frame: vec![AxisSpec::new("height", "z", Some("height"), "base to top")],
        region: "metal".to_string(),
        builder: Arc::new(FnPartBuilder(shell_lame)),
    });

    let _ = registry.register(PartSpec {
        name: "masonry_wall".to_string(),
        family: "ruin".to_string(),
        doc: "Staggered course wall of individual chamfered 3D stone blocks with optional crenellations.".to_string(),
        params: vec![
            ParamSpec::float("width", 3.0, "wall width along x (metres)", Some(0.3), None),
            ParamSpec::float("height", 2.4, "wall body height along z (metres)", Some(0.2), None),
            ParamSpec::float("depth", 0.55, "wall thickness along y (metres)", Some(0.1), None),
            ParamSpec::int("rows", 6, "stone courses vertically", Some(1), Some(32)),
            ParamSpec::int("cols", 5, "nominal stones per course", Some(1), Some(32)),
            ParamSpec::float("chamfer", 0.024, "3D stone edge bevel (metres)", Some(0.0), Some(0.15)),
            ParamSpec::float("gap", 0.016, "mortar gap between stones (metres)", Some(0.0), Some(0.1)),
            ParamSpec::float(
                "jitter",
                0.016,
                "deterministic face depth variation (metres)",
                Some(0.0),
                Some(0.1),
            ),
            ParamSpec::int(
                "crenellations",
                0,
                "number of top battlement merlons (0 = flat top)",
                Some(0),
                Some(16),
            ),
            ParamSpec::float(
                "merlon_height",
                0.55,
                "height of each battlement merlon (metres)",
                Some(0.1),
                Some(2.0),
            ),
        ],
        anchors: anchor_docs([
            ("base", "bottom centre, facing down"),
            ("top", "top of wall body (or merlons if crenellated)"),
            ("mid", "centre of wall body"),
            ("left", "left end at base"),
            ("right", "right end at base"),
        ]),
        frame: vec![
            AxisSpec::new("width", "x", Some("width"), "left to right"),
            AxisSpec::new("height", "z", Some("height"), "base to top"),
        ],
        region: "stone".to_string(),
        builder: Arc::new(FnPartBuilder(masonry_wall)),
    });

    let _ = registry.register(PartSpec {
        name: "arch_voussoirs".to_string(),
        family: "ruin".to_string(),
        doc: "Radial wedge masonry stones forming a pointed or round arch in the XZ plane."
            .to_string(),
        params: vec![
            ParamSpec::float(
                "span",
                2.6,
                "inner clear opening width along x (metres)",
                Some(0.4),
                None,
            ),
            ParamSpec::float(
                "rise",
                1.8,
                "inner height from springing line to apex (metres)",
                Some(0.2),
                None,
            ),
            ParamSpec::float("depth", 0.6, "arch depth along y (metres)", Some(0.1), None),
            ParamSpec::float(
                "thickness",
                0.36,
                "radial stone thickness (metres)",
                Some(0.05),
                None,
            ),
            ParamSpec::int(
                "stones",
                11,
                "number of radial voussoir stones (odd adds keystone)",
                Some(3),
                Some(31),
            ),
            ParamSpec::float(
                "pointed",
                0.85,
                "0.0 = round arch, 1.0 = pointed arch",
                Some(0.0),
                Some(1.0),
            ),
            ParamSpec::float(
                "chamfer",
                0.02,
                "3D stone edge bevel (metres)",
                Some(0.0),
                Some(0.1),
            ),
            ParamSpec::float(
                "gap",
                0.015,
                "mortar joint gap between stones (metres)",
                Some(0.0),
                Some(0.08),
            ),
            ParamSpec::float(
                "keystone_scale",
                1.18,
                "radial thickness multiplier for centre keystone",
                Some(1.0),
                Some(1.6),
            ),
        ],
        anchors: anchor_docs([
            ("base", "springing line centre, facing down"),
            ("apex", "outer top of the arch keystone"),
            ("center", "mid-opening centre"),
            ("left_spring", "left inner springing point, facing down"),
            ("right_spring", "right inner springing point, facing down"),
        ]),
        frame: vec![
            AxisSpec::new("span", "x", Some("span"), "left spring to right spring"),
            AxisSpec::new("rise", "z", Some("rise"), "springing line to inner apex"),
        ],
        region: "stone".to_string(),
        builder: Arc::new(FnPartBuilder(arch_voussoirs)),
    });

    let _ = registry.register(PartSpec {
        name: "pleated_cloth".to_string(),
        family: "any".to_string(),
        doc: "Thickened hanging cloth panel with pleats and wind bow: banners, tabards, capes, sashes.".to_string(),
        params: vec![
            ParamSpec::float("width", 0.65, "top width along x (metres)", Some(0.05), None),
            ParamSpec::float("length", 1.25, "hanging length along z (metres)", Some(0.1), None),
            ParamSpec::float("thickness", 0.012, "cloth thickness (metres)", Some(0.002), None),
            ParamSpec::int("pleats", 4, "vertical folds across width", Some(1), Some(16)),
            ParamSpec::float(
                "pleat_depth",
                0.032,
                "fold amplitude along y at the hem (metres)",
                Some(0.0),
                Some(0.2),
            ),
            ParamSpec::float(
                "taper",
                1.12,
                "bottom width as fraction of top width",
                Some(0.3),
                Some(2.5),
            ),
            ParamSpec::float(
                "wave",
                0.04,
                "gentle S-curve wind bow along y (metres)",
                Some(-0.3),
                Some(0.3),
            ),
            ParamSpec::int("segments", 20, "subdivisions across width", Some(6), Some(64)),
            ParamSpec::int("rows", 8, "subdivisions along length", Some(2), Some(32)),
        ],
        anchors: anchor_docs([
            ("top", "top hanging edge centre"),
            ("bottom", "bottom hem centre, facing down"),
            ("mid", "panel centre"),
        ]),
        frame: vec![
            AxisSpec::new("width", "x", Some("width"), "left to right"),
            AxisSpec::new("length", "z", Some("length"), "bottom to top"),
        ],
        region: "cloth".to_string(),
        builder: Arc::new(FnPartBuilder(pleated_cloth)),
    });
}
