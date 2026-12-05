//! General-purpose organic and procedural 3D primitives (`tube_spline`, `displaced_blob`),
//! matching `foundry/parts/organic.py`.

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::{PI, TAU};
use std::sync::Arc;

use serde_json::{Value, json};

use crate::geom::Mesh;
use crate::parts::{
    AxisSpec, Built, FnPartBuilder, ParamSpec, PartContext, PartError, PartRegistry, PartSpec,
    anchor_docs, anchors_map, param_f64, param_points_n, param_usize, param_vec3, spans_map,
};
use crate::vec::{self, Frame, Vec3, frame_from_z};

fn catmull_rom(pts: &[[f64; 4]], subdivs: usize) -> Vec<[f64; 4]> {
    if subdivs <= 1 || pts.len() < 3 {
        return pts.to_vec();
    }
    let mut ext = Vec::with_capacity(pts.len() + 2);
    ext.push(pts[0]);
    ext.extend_from_slice(pts);
    ext.push(pts[pts.len() - 1]);

    let mut out = Vec::with_capacity((pts.len() - 1) * subdivs + 1);
    for i in 0..(pts.len() - 1) {
        let (p0, p1, p2, p3) = (ext[i], ext[i + 1], ext[i + 2], ext[i + 3]);
        for s in 0..subdivs {
            let t = (s as f64) / (subdivs as f64);
            let t2 = t * t;
            let t3 = t2 * t;
            let mut vals = [0.0; 4];
            for k in 0..4 {
                vals[k] = 0.5
                    * ((2.0 * p1[k])
                        + (-p0[k] + p2[k]) * t
                        + (2.0 * p0[k] - 5.0 * p1[k] + 4.0 * p2[k] - p3[k]) * t2
                        + (-p0[k] + 3.0 * p1[k] - 3.0 * p2[k] + p3[k]) * t3);
            }
            vals[3] = vals[3].max(0.002);
            out.push(vals);
        }
    }
    out.push(pts[pts.len() - 1]);
    out
}

pub fn tube_spline(
    params: &BTreeMap<String, Value>,
    ctx: &mut PartContext,
) -> Result<Built, PartError> {
    let raw = param_points_n::<4>(params, "points")?;
    if raw.len() < 2 {
        return Err(PartError::Build(
            "tube_spline: 'points' needs >= 2 entries of [x, y, z, radius]".to_string(),
        ));
    }
    let ctrl: Vec<[f64; 4]> = raw
        .into_iter()
        .map(|[x, y, z, r]| [x, y, z, r.max(0.002)])
        .collect();
    let subdivs = param_usize(params, "subdivisions")?;
    let pts = catmull_rom(&ctrl, subdivs);
    let sides = param_usize(params, "sides")?;
    let flutes = param_usize(params, "flutes")?;
    let flute_amp = param_f64(params, "flute_amp")?;
    let twist_rad = param_f64(params, "twist_deg")?.to_radians();
    let uv_v_scale = param_f64(params, "uv_v_scale")?;
    let c_base = param_vec3(params, "color_base")?;
    let c_tip = param_vec3(params, "color_tip")?;

    let mut frames: Vec<Frame> = Vec::with_capacity(pts.len());
    let mut arc_len: Vec<f64> = Vec::with_capacity(pts.len());
    arc_len.push(0.0);

    for i in 0..pts.len() {
        let pos = [pts[i][0], pts[i][1], pts[i][2]];
        if i > 0 {
            let prev = [pts[i - 1][0], pts[i - 1][1], pts[i - 1][2]];
            arc_len.push(arc_len[arc_len.len() - 1] + vec::length(vec::sub(pos, prev)));
        }
        let mut tan = if i == 0 {
            vec::sub([pts[1][0], pts[1][1], pts[1][2]], pos)
        } else if i == pts.len() - 1 {
            vec::sub(pos, [pts[i - 1][0], pts[i - 1][1], pts[i - 1][2]])
        } else {
            vec::sub(
                [pts[i + 1][0], pts[i + 1][1], pts[i + 1][2]],
                [pts[i - 1][0], pts[i - 1][1], pts[i - 1][2]],
            )
        };
        if vec::length(tan) < 1e-8 {
            tan = frames.last().map(|f| f.z).unwrap_or([0.0, 0.0, 1.0]);
        }
        let z_ax = vec::norm(tan)?;
        if frames.is_empty() {
            frames.push(frame_from_z(pos, z_ax, [1.0, 0.0, 0.0])?);
        } else {
            let prev_x = frames[frames.len() - 1].x;
            let proj = vec::sub(prev_x, vec::scale(z_ax, vec::dot(prev_x, z_ax)));
            if vec::length(proj) < 1e-6 {
                frames.push(frame_from_z(pos, z_ax, [1.0, 0.0, 0.0])?);
            } else {
                let x_ax = vec::norm(proj)?;
                let y_ax = vec::norm(vec::cross(z_ax, x_ax))?;
                frames.push(Frame::new(pos, x_ax, y_ax, z_ax));
            }
        }
    }

    let total_len = arc_len.last().copied().unwrap_or(0.0).max(1e-6);
    let use_colors = c_base != [1.0, 1.0, 1.0] || c_tip != [1.0, 1.0, 1.0];
    let mut mesh = Mesh {
        uvs: Some(Vec::new()),
        colors: if use_colors { Some(Vec::new()) } else { None },
        ..Default::default()
    };

    let mut rings: Vec<Vec<usize>> = Vec::with_capacity(pts.len());
    for ((pt, fr), &s_len) in pts.iter().zip(frames.iter()).zip(arc_len.iter()) {
        let r_base = pt[3];
        let t_frac = s_len / total_len;
        let tw = twist_rad * t_frac;
        let col = if use_colors {
            Some([
                c_base[0] + (c_tip[0] - c_base[0]) * t_frac,
                c_base[1] + (c_tip[1] - c_base[1]) * t_frac,
                c_base[2] + (c_tip[2] - c_base[2]) * t_frac,
                1.0,
            ])
        } else {
            None
        };
        let mut ring = Vec::with_capacity(sides);
        for k in 0..sides {
            let ang = 2.0 * PI * (k as f64) / (sides as f64);
            let r = if flutes > 0 {
                r_base * (1.0 + flute_amp * (ang * (flutes as f64)).sin())
            } else {
                r_base
            };
            let x2 = r * (ang + tw).cos();
            let y2 = r * (ang + tw).sin();
            let vi = mesh.add_vert(fr.point([x2, y2, 0.0]));
            if let Some(uvs) = &mut mesh.uvs {
                uvs[vi] = Some([(k as f64) / (sides as f64), s_len * uv_v_scale]);
            }
            if let (Some(colors), Some(c)) = (&mut mesh.colors, col) {
                colors[vi] = c;
            }
            ring.push(vi);
        }
        rings.push(ring);
    }

    for pair in rings.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        for i in 0..sides {
            let j = (i + 1) % sides;
            mesh.add_face(a[i], a[j], b[j], &ctx.region);
            mesh.add_face(a[i], b[j], b[i], &ctx.region);
        }
    }

    let c_bot = mesh.add_vert(frames[0].origin);
    if let Some(uvs) = &mut mesh.uvs {
        uvs[c_bot] = Some([0.5, 0.0]);
    }
    if let Some(colors) = &mut mesh.colors {
        colors[c_bot] = [c_base[0], c_base[1], c_base[2], 1.0];
    }
    let c_top = mesh.add_vert(frames[frames.len() - 1].origin);
    if let Some(uvs) = &mut mesh.uvs {
        uvs[c_top] = Some([0.5, total_len * uv_v_scale]);
    }
    if let Some(colors) = &mut mesh.colors {
        colors[c_top] = [c_tip[0], c_tip[1], c_tip[2], 1.0];
    }
    let last_ring = &rings[rings.len() - 1];
    for i in 0..sides {
        let j = (i + 1) % sides;
        mesh.add_face(c_bot, rings[0][j], rings[0][i], &ctx.region);
        mesh.add_face(c_top, last_ring[i], last_ring[j], &ctx.region);
    }

    let mid_i = frames.len() / 2;
    let base_fr = Frame::new(
        frames[0].origin,
        frames[0].x,
        vec::scale(frames[0].y, -1.0),
        vec::scale(frames[0].z, -1.0),
    );
    let anchors = anchors_map([
        ("base", base_fr),
        ("mid", frames[mid_i]),
        ("tip", frames[frames.len() - 1]),
    ]);
    Ok(Built {
        mesh,
        anchors,
        spans: BTreeMap::new(),
    })
}

fn icosphere(detail: usize) -> Result<(Vec<Vec3>, Vec<[usize; 3]>), PartError> {
    let phi = (1.0 + 5.0_f64.sqrt()) * 0.5;
    let raw_v = [
        [-1.0, phi, 0.0],
        [1.0, phi, 0.0],
        [-1.0, -phi, 0.0],
        [1.0, -phi, 0.0],
        [0.0, -1.0, phi],
        [0.0, 1.0, phi],
        [0.0, -1.0, -phi],
        [0.0, 1.0, -phi],
        [phi, 0.0, -1.0],
        [phi, 0.0, 1.0],
        [-phi, 0.0, -1.0],
        [-phi, 0.0, 1.0],
    ];
    let mut verts: Vec<Vec3> = raw_v
        .into_iter()
        .map(vec::norm)
        .collect::<Result<Vec<_>, _>>()?;
    let mut faces: Vec<[usize; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];

    for _ in 0..detail {
        let mut mid_cache: HashMap<(usize, usize), usize> = HashMap::new();
        let mut new_faces = Vec::with_capacity(faces.len() * 4);
        for [a, b, c] in faces {
            let ab = midpoint(a, b, &mut verts, &mut mid_cache)?;
            let bc = midpoint(b, c, &mut verts, &mut mid_cache)?;
            let ca = midpoint(c, a, &mut verts, &mut mid_cache)?;
            new_faces.push([a, ab, ca]);
            new_faces.push([b, bc, ab]);
            new_faces.push([c, ca, bc]);
            new_faces.push([ab, bc, ca]);
        }
        faces = new_faces;
    }
    Ok((verts, faces))
}

fn midpoint(
    i: usize,
    j: usize,
    verts: &mut Vec<Vec3>,
    cache: &mut HashMap<(usize, usize), usize>,
) -> Result<usize, PartError> {
    let key = if i < j { (i, j) } else { (j, i) };
    if let Some(&idx) = cache.get(&key) {
        return Ok(idx);
    }
    let m = vec::norm(vec::scale(vec::add(verts[i], verts[j]), 0.5))?;
    let idx = verts.len();
    verts.push(m);
    cache.insert(key, idx);
    Ok(idx)
}

fn fbm3(x: f64, y: f64, z: f64, phase: [f64; 3]) -> f64 {
    let [px, py, pz] = phase;
    let mut v = 0.0;
    let mut amp = 0.55;
    let mut freq = 1.0;
    for _ in 0..3 {
        v += amp
            * ((x * freq + px).sin() * (y * freq + py).cos()
                + (y * freq * 1.13 + pz).sin() * (z * freq * 0.91 + px).cos()
                + (z * freq * 1.27 + py).cos() * (x * freq * 0.87 + pz).sin())
            / 3.0;
        amp *= 0.5;
        freq *= 2.05;
    }
    v.clamp(-1.0, 1.0)
}

pub fn displaced_blob(
    params: &BTreeMap<String, Value>,
    ctx: &mut PartContext,
) -> Result<Built, PartError> {
    let raw_scale = param_vec3(params, "scale")?;
    let sx = raw_scale[0].max(0.01);
    let sy = raw_scale[1].max(0.01);
    let sz = raw_scale[2].max(0.01);
    let detail = param_usize(params, "detail")?;
    let amp = param_f64(params, "noise_amp")?;
    let freq = param_f64(params, "noise_freq")?;
    let flat = param_f64(params, "flatten_bottom")?;
    let c_top = param_vec3(params, "color_top")?;
    let c_bot = param_vec3(params, "color_bottom")?;
    let use_colors = c_top != [1.0, 1.0, 1.0] || c_bot != [1.0, 1.0, 1.0];

    let phase = [
        ctx.rng.uniform(0.0, TAU),
        ctx.rng.uniform(0.0, TAU),
        ctx.rng.uniform(0.0, TAU),
    ];
    let (unit_verts, faces) = icosphere(detail)?;

    let floor_z = -1.0 + 2.0 * flat;
    let mut raw_verts = Vec::with_capacity(unit_verts.len());
    for &[ux, uy, uz] in &unit_verts {
        let d = if amp > 1e-6 {
            1.0 + amp * fbm3(ux * freq, uy * freq, uz * freq, phase)
        } else {
            1.0
        };
        let z_clamped = if flat > 1e-6 { uz.max(floor_z) } else { uz };
        raw_verts.push([ux * sx * d, uy * sy * d, z_clamped * sz * d]);
    }

    let min_z = raw_verts.iter().map(|v| v[2]).fold(f64::INFINITY, f64::min);
    let max_z = raw_verts
        .iter()
        .map(|v| v[2])
        .fold(f64::NEG_INFINITY, f64::max);
    let span_z = (max_z - min_z).max(1e-6);
    let verts: Vec<Vec3> = raw_verts
        .into_iter()
        .map(|[x, y, z]| [x, y, z - min_z])
        .collect();

    let colors = if use_colors {
        Some(
            verts
                .iter()
                .map(|&[_, _, z]| {
                    let t = (z / span_z).clamp(0.0, 1.0);
                    [
                        c_bot[0] + (c_top[0] - c_bot[0]) * t,
                        c_bot[1] + (c_top[1] - c_bot[1]) * t,
                        c_bot[2] + (c_top[2] - c_bot[2]) * t,
                        1.0,
                    ]
                })
                .collect(),
        )
    } else {
        None
    };

    let regions = vec![ctx.region.clone(); faces.len()];
    let mesh = Mesh {
        verts,
        faces,
        regions,
        colors,
        uvs: None,
    };
    let h = max_z - min_z;
    let anchors = anchors_map([
        (
            "base",
            Frame::new(
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, -1.0],
            ),
        ),
        ("centre", Frame::from_origin([0.0, 0.0, h * 0.5])),
        ("top", Frame::from_origin([0.0, 0.0, h])),
    ]);
    Ok(Built {
        mesh,
        anchors,
        spans: spans_map([
            ("width", [-sx, sx]),
            ("depth", [-sy, sy]),
            ("height", [0.0, h]),
        ]),
    })
}

pub fn register(registry: &mut PartRegistry) {
    let _ = registry.register(PartSpec {
        name: "tube_spline".to_string(),
        family: "prop".to_string(),
        doc: "tapered organic tube swept along a 3D [x,y,z,r] spline with flow-aligned UVs (branches, ropes, pipes, horns)".to_string(),
        params: vec![
            ParamSpec::points(
                "points",
                json!([[0.0, 0.0, 0.0, 0.15], [0.0, 0.0, 0.6, 0.10], [0.15, 0.0, 1.2, 0.04]]),
                "control points [x, y, z, radius] in metres",
            ),
            ParamSpec::int("sides", 10, "cross-section segments", Some(4), Some(32)),
            ParamSpec::int(
                "subdivisions",
                2,
                "spline subdivisions per control segment",
                Some(1),
                Some(8),
            ),
            ParamSpec::int(
                "flutes",
                0,
                "optional longitudinal fluting/bark ribs",
                Some(0),
                Some(16),
            ),
            ParamSpec::float(
                "flute_amp",
                0.08,
                "relative radius modulation of flutes",
                Some(0.0),
                Some(0.4),
            ),
            ParamSpec::float(
                "twist_deg",
                0.0,
                "total twist around axis from base to tip in degrees",
                Some(-720.0),
                Some(720.0),
            ),
            ParamSpec::float(
                "uv_v_scale",
                1.0,
                "UV V tiling per metre of arc length",
                Some(0.05),
                Some(20.0),
            ),
            ParamSpec::vec3(
                "color_base",
                [1.0, 1.0, 1.0],
                "optional base vertex color [r,g,b] (linear)",
                None,
                None,
            ),
            ParamSpec::vec3(
                "color_tip",
                [1.0, 1.0, 1.0],
                "optional tip vertex color [r,g,b] (linear)",
                None,
                None,
            ),
        ],
        anchors: anchor_docs([
            ("base", "start of the spline (facing -tangent)"),
            ("mid", "midpoint of the spline"),
            ("tip", "end of the spline (+tangent)"),
        ]),
        frame: vec![],
        region: "base".to_string(),
        builder: Arc::new(FnPartBuilder(tube_spline)),
    });

    let _ = registry.register(PartSpec {
        name: "displaced_blob".to_string(),
        family: "prop".to_string(),
        doc: "seeded organic displaced hull with optional bottom flattening and vertical vertex-color gradient (rocks, foliage, clouds)".to_string(),
        params: vec![
            ParamSpec::vec3(
                "scale",
                [0.8, 0.8, 0.6],
                "half-extents [rx, ry, rz] in metres",
                None,
                None,
            ),
            ParamSpec::int(
                "detail",
                2,
                "subdivision level (0=20, 1=80, 2=320, 3=1280 tris)",
                Some(0),
                Some(3),
            ),
            ParamSpec::float(
                "noise_amp",
                0.18,
                "surface displacement amplitude (0 = smooth ellipsoid)",
                Some(0.0),
                Some(0.55),
            ),
            ParamSpec::float(
                "noise_freq",
                1.8,
                "displacement spatial frequency",
                Some(0.2),
                Some(8.0),
            ),
            ParamSpec::float(
                "flatten_bottom",
                0.0,
                "flatten bottom fraction [0..0.7] for grounded rocks/canopies",
                Some(0.0),
                Some(0.7),
            ),
            ParamSpec::vec3(
                "color_top",
                [1.0, 1.0, 1.0],
                "optional top vertex color [r,g,b] (linear)",
                None,
                None,
            ),
            ParamSpec::vec3(
                "color_bottom",
                [1.0, 1.0, 1.0],
                "optional bottom vertex color [r,g,b] (linear)",
                None,
                None,
            ),
        ],
        anchors: anchor_docs([
            ("base", "bottom centre at z=0"),
            ("centre", "bounding box centre"),
            ("top", "top centre"),
        ]),
        frame: vec![
            AxisSpec::new("width", "x", Some("scale"), "X radius"),
            AxisSpec::new("depth", "y", Some("scale"), "Y radius"),
            AxisSpec::new("height", "z", Some("scale"), "Z radius"),
        ],
        region: "base".to_string(),
        builder: Arc::new(FnPartBuilder(displaced_blob)),
    });
}
