//! Triangle meshes and the sweep primitive, matching `foundry/geom.py`.

use std::fmt::Write;
use std::ops::Range;

use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::vec::{self, Frame, Vec3};

pub type Point2 = [f64; 2];
pub const APEX_EPS: f64 = 1e-9;

#[derive(Debug, Error, Clone, PartialEq)]
pub enum GeomError {
    #[error("a sweep needs at least two stations")]
    TooFewStations,
    #[error("every section needs the same number of points, at least 3")]
    InvalidSection,
    #[error("curve_at needs at least one point")]
    EmptyCurve,
    #[error("mesh has no vertices")]
    EmptyMesh,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mesh {
    pub verts: Vec<Vec3>,
    pub faces: Vec<[usize; 3]>,
    pub regions: Vec<String>,
    pub colors: Option<Vec<[f64; 4]>>,
    pub uvs: Option<Vec<Option<Point2>>>,
}

impl Mesh {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_vert(&mut self, v: Vec3) -> usize {
        self.verts.push(v);
        if let Some(colors) = &mut self.colors {
            colors.push([1.0, 1.0, 1.0, 1.0]);
        }
        if let Some(uvs) = &mut self.uvs {
            uvs.push(None);
        }
        self.verts.len() - 1
    }

    pub fn add_face(&mut self, a: usize, b: usize, c: usize, region: impl Into<String>) {
        self.faces.push([a, b, c]);
        self.regions.push(region.into());
    }

    /// Appends `other`; returns the face index range it took.
    pub fn extend(&mut self, other: &Mesh) -> Range<usize> {
        let base = self.verts.len();
        let first = self.faces.len();

        if self.colors.is_some() || other.colors.is_some() {
            let colors = self
                .colors
                .get_or_insert_with(|| vec![[1.0, 1.0, 1.0, 1.0]; base]);
            if let Some(other_colors) = &other.colors {
                colors.extend_from_slice(other_colors);
            } else {
                colors.resize(base + other.verts.len(), [1.0, 1.0, 1.0, 1.0]);
            }
        }

        if self.uvs.is_some() || other.uvs.is_some() {
            let uvs = self.uvs.get_or_insert_with(|| vec![None; base]);
            if let Some(other_uvs) = &other.uvs {
                uvs.extend_from_slice(other_uvs);
            } else {
                uvs.resize(base + other.verts.len(), None);
            }
        }

        self.verts.extend_from_slice(&other.verts);
        self.faces.extend(
            other
                .faces
                .iter()
                .map(|&[a, b, c]| [a + base, b + base, c + base]),
        );
        self.regions.extend(other.regions.iter().cloned());

        first..self.faces.len()
    }

    pub fn transformed(&self, frame: &Frame) -> Mesh {
        Mesh {
            verts: self.verts.iter().map(|&v| frame.point(v)).collect(),
            faces: self.faces.clone(),
            regions: self.regions.clone(),
            colors: self.colors.clone(),
            uvs: self.uvs.clone(),
        }
    }

    /// Mirrored across `x = 0`, winding flipped so normals stay outward.
    pub fn mirrored_x(&self) -> Mesh {
        Mesh {
            verts: self.verts.iter().map(|&[x, y, z]| [-x, y, z]).collect(),
            faces: self.faces.iter().map(|&[a, b, c]| [a, c, b]).collect(),
            regions: self.regions.clone(),
            colors: self.colors.clone(),
            uvs: self.uvs.clone(),
        }
    }

    pub fn bounds(&self) -> Result<(Vec3, Vec3), GeomError> {
        let Some(&first) = self.verts.first() else {
            return Err(GeomError::EmptyMesh);
        };
        let mut lo = first;
        let mut hi = first;
        for &[x, y, z] in &self.verts[1..] {
            if x < lo[0] {
                lo[0] = x;
            }
            if y < lo[1] {
                lo[1] = y;
            }
            if z < lo[2] {
                lo[2] = z;
            }
            if x > hi[0] {
                hi[0] = x;
            }
            if y > hi[1] {
                hi[1] = y;
            }
            if z > hi[2] {
                hi[2] = z;
            }
        }
        Ok((lo, hi))
    }

    /// Canonical 16-char SHA-256 hex digest matching Python `Mesh.hash()`.
    pub fn hash(&self) -> String {
        let mut buf = String::with_capacity(self.verts.len() * 32 + self.faces.len() * 20 + 64);
        buf.push_str("{\"v\":[");
        for (i, &[x, y, z]) in self.verts.iter().enumerate() {
            if i > 0 {
                buf.push(',');
            }
            buf.push('[');
            buf.push_str(&format_py_float(round_half_even_5(x)));
            buf.push(',');
            buf.push_str(&format_py_float(round_half_even_5(y)));
            buf.push(',');
            buf.push_str(&format_py_float(round_half_even_5(z)));
            buf.push(']');
        }
        buf.push_str("],\"f\":[");
        for (i, &[a, b, c]) in self.faces.iter().enumerate() {
            if i > 0 {
                buf.push(',');
            }
            let _ = write!(buf, "[{a},{b},{c}]");
        }
        buf.push_str("],\"r\":[");
        for (i, r) in self.regions.iter().enumerate() {
            if i > 0 {
                buf.push(',');
            }
            push_py_json_str(&mut buf, r);
        }
        buf.push_str("]}");

        let digest = Sha256::digest(buf.as_bytes());
        let mut hex = String::with_capacity(16);
        for b in &digest[..8] {
            let _ = write!(hex, "{b:02x}");
        }
        hex
    }
}

/// Encode a JSON string identically to Python `json.dumps(s, ensure_ascii=True)`.
fn push_py_json_str(buf: &mut String, s: &str) {
    buf.push('"');
    for ch in s.chars() {
        match ch {
            '"' => buf.push_str("\\\""),
            '\\' => buf.push_str("\\\\"),
            '\u{0008}' => buf.push_str("\\b"),
            '\u{000C}' => buf.push_str("\\f"),
            '\n' => buf.push_str("\\n"),
            '\r' => buf.push_str("\\r"),
            '\t' => buf.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(buf, "\\u{:04x}", c as u32);
            }
            c if c.is_ascii() => buf.push(c),
            c if (c as u32) <= 0xFFFF => {
                let _ = write!(buf, "\\u{:04x}", c as u32);
            }
            c => {
                let mut pair = [0u16; 2];
                for unit in c.encode_utf16(&mut pair) {
                    let _ = write!(buf, "\\u{:04x}", *unit);
                }
            }
        }
    }
    buf.push('"');
}

/// Round to 5 decimal places using IEEE-754 exact half-to-even semantics, normalizing `-0.0` to `0.0`.
#[inline]
pub fn round_half_even_5(c: f64) -> f64 {
    if !c.is_finite() {
        return c;
    }
    let s = format!("{c:.5}");
    let v: f64 = s.parse().unwrap_or(0.0);
    if v == 0.0 { 0.0 } else { v }
}

/// Format an `f64` identically to Python `json.dumps` (`repr(float)`):
/// - `0.0` -> `"0.0"`
/// - `0 < |x| < 1e-4` or `|x| >= 1e16` -> scientific notation (`1e-05`, `1e+16`)
/// - `1e-4 <= |x| < 1e16` -> shortest decimal with `.0` for whole numbers.
pub fn format_py_float(v: f64) -> String {
    if v == 0.0 {
        return if v.is_sign_negative() {
            "-0.0".to_string()
        } else {
            "0.0".to_string()
        };
    }
    if v.is_nan() {
        return "NaN".to_string();
    }
    if v.is_infinite() {
        return if v.is_sign_negative() {
            "-Infinity".to_string()
        } else {
            "Infinity".to_string()
        };
    }
    let abs = v.abs();
    if !(1e-4..1e16).contains(&abs) {
        let s = format!("{v:e}");
        if let Some((mant, exp_str)) = s.split_once('e') {
            let exp: i32 = exp_str.parse().unwrap_or(0);
            if exp >= 0 {
                return format!("{mant}e+{exp:02}");
            }
            return format!("{mant}e-{:02}", -exp);
        }
        return s;
    }
    let mut s = v.to_string();
    if !s.contains('.') {
        s.push_str(".0");
    }
    s
}

#[derive(Debug, Clone, PartialEq)]
pub struct Station {
    pub frame: Frame,
    pub section: Vec<Point2>,
}

impl Station {
    pub fn new(frame: Frame, section: Vec<Point2>) -> Self {
        Self { frame, section }
    }
}

pub fn is_apex(section: &[Point2]) -> bool {
    section
        .iter()
        .all(|&[x, y]| x.abs() < APEX_EPS && y.abs() < APEX_EPS)
}

/// Skins the stations' sections into one closed mesh.
pub fn sweep(stations: &[Station], region: &str) -> Result<Mesh, GeomError> {
    if stations.len() < 2 {
        return Err(GeomError::TooFewStations);
    }
    let count = stations[0].section.len();
    if count < 3 || stations.iter().any(|s| s.section.len() != count) {
        return Err(GeomError::InvalidSection);
    }
    let mut mesh = Mesh::new();
    let mut rings: Vec<Vec<usize>> = Vec::with_capacity(stations.len());
    for st in stations {
        if is_apex(&st.section) {
            let v = mesh.add_vert(st.frame.origin);
            rings.push(vec![v; count]);
        } else {
            let ring = st
                .section
                .iter()
                .map(|&[x, y]| mesh.add_vert(st.frame.point([x, y, 0.0])))
                .collect();
            rings.push(ring);
        }
    }
    for pair in rings.windows(2) {
        skin(&mut mesh, &pair[0], &pair[1], region);
    }
    cap(&mut mesh, &stations[0], &rings[0], region, true);
    cap(
        &mut mesh,
        &stations[stations.len() - 1],
        &rings[rings.len() - 1],
        region,
        false,
    );
    Ok(mesh)
}

fn skin(mesh: &mut Mesh, a: &[usize], b: &[usize], region: &str) {
    let n = a.len();
    for i in 0..n {
        let j = (i + 1) % n;
        if a[i] != a[j] {
            mesh.add_face(a[i], a[j], b[j], region);
        }
        if b[i] != b[j] {
            mesh.add_face(a[i], b[j], b[i], region);
        }
    }
}

fn cap(mesh: &mut Mesh, station: &Station, ring: &[usize], region: &str, bottom: bool) {
    if is_apex(&station.section) {
        return;
    }
    let n = station.section.len();
    let cx = station.section.iter().map(|p| p[0]).sum::<f64>() / (n as f64);
    let cy = station.section.iter().map(|p| p[1]).sum::<f64>() / (n as f64);
    let c = mesh.add_vert(station.frame.point([cx, cy, 0.0]));
    for i in 0..ring.len() {
        let j = (i + 1) % ring.len();
        if bottom {
            mesh.add_face(c, ring[j], ring[i], region);
        } else {
            mesh.add_face(c, ring[i], ring[j], region);
        }
    }
}

/// Station frames along `+z`.
pub fn straight(heights: &[f64]) -> Vec<Frame> {
    heights
        .iter()
        .map(|&h| Frame::from_origin([0.0, 0.0, h]))
        .collect()
}

/// A regular polygon, a flat side facing `+y` so a low count still reads square-on.
pub fn circle(radius: f64, sides: usize) -> Vec<Point2> {
    let off = std::f64::consts::PI / (sides as f64);
    let step = 2.0 * std::f64::consts::PI / (sides as f64);
    (0..sides)
        .map(|i| {
            let ang = off + step * (i as f64);
            [radius * ang.cos(), radius * ang.sin()]
        })
        .collect()
}

/// A `w x d` rectangle centred on the origin, corners cut by `chamfer` metres.
pub fn rect(w: f64, d: f64, chamfer: f64) -> Vec<Point2> {
    let hw = w / 2.0;
    let hd = d / 2.0;
    if chamfer <= 0.0 {
        return vec![[hw, -hd], [hw, hd], [-hw, hd], [-hw, -hd]];
    }
    let c = chamfer.min(hw * 0.99).min(hd * 0.99);
    vec![
        [hw, -hd + c],
        [hw, hd - c],
        [hw - c, hd],
        [-hw + c, hd],
        [-hw, hd - c],
        [-hw, -hd + c],
        [-hw + c, -hd],
        [hw - c, -hd],
    ]
}

/// A diamond: edges at `+-x`, ridges at `+-y`.
pub fn lens(w: f64, d: f64) -> Vec<Point2> {
    vec![
        [w / 2.0, 0.0],
        [0.0, d / 2.0],
        [-w / 2.0, 0.0],
        [0.0, -d / 2.0],
    ]
}

pub fn scaled(section: &[Point2], sx: f64, sy: f64) -> Vec<Point2> {
    section.iter().map(|&[x, y]| [x * sx, y * sy]).collect()
}

/// Piecewise-linear value at `t` from `[[t, value], ...]` (sorted by `t`).
pub fn curve_at(points: &[Point2], t: f64) -> Result<f64, GeomError> {
    if points.is_empty() {
        return Err(GeomError::EmptyCurve);
    }
    let mut pts = points.to_vec();
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
    if t <= pts[0][0] {
        return Ok(pts[0][1]);
    }
    for pair in pts.windows(2) {
        let [t0, v0] = pair[0];
        let [t1, v1] = pair[1];
        if t <= t1 {
            let u = if t1 == t0 { 0.0 } else { (t - t0) / (t1 - t0) };
            return Ok(vec::lerp(v0, v1, u));
        }
    }
    Ok(pts[pts.len() - 1][1])
}

/// Per-corner UVs, each face projected on the axis plane it faces most.
pub fn box_uvs(mesh: &Mesh) -> Vec<[Point2; 3]> {
    let mut out = Vec::with_capacity(mesh.faces.len());
    for &[a, b, c] in &mesh.faces {
        let pa = mesh.verts[a];
        let pb = mesh.verts[b];
        let pc = mesh.verts[c];
        let n = vec::cross(vec::sub(pb, pa), vec::sub(pc, pa));
        let mut axis = 0;
        let mut best = n[0].abs();
        for (k, &nk) in n.iter().enumerate().skip(1) {
            let v = nk.abs();
            if v > best {
                best = v;
                axis = k;
            }
        }
        let (k0, k1) = match axis {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        };
        out.push([[pa[k0], pa[k1]], [pb[k0], pb[k1]], [pc[k0], pc[k1]]]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_float_rounding_and_formatting_edge_cases() {
        let cases = [
            (0.0, "0.0"),
            (-0.0, "0.0"),
            (-1e-9, "0.0"),
            (1e-5, "1e-05"),
            (5e-6, "1e-05"),
            (1.5e-5, "2e-05"),
            (9e-5, "9e-05"),
            (9.99999e-5, "0.0001"),
            (0.0001, "0.0001"),
            (0.123455, "0.12345"),
            (0.123445, "0.12344"),
            (0.123465, "0.12347"),
            (1.0, "1.0"),
            (100.0, "100.0"),
            (-1e-5, "-1e-05"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
        ];
        for (input, expected) in cases {
            let rounded = round_half_even_5(input);
            let formatted = format_py_float(rounded);
            assert_eq!(formatted, expected, "input={input}");
        }
    }

    #[test]
    fn sweep_apex_is_a_tip_not_a_cap() {
        let stations = vec![
            Station::new(Frame::from_origin([0.0, 0.0, 0.0]), rect(1.0, 1.0, 0.0)),
            Station::new(Frame::from_origin([0.0, 0.0, 1.0]), vec![[0.0, 0.0]; 4]),
        ];
        let mesh = sweep(&stations, "r").unwrap();
        assert_eq!(mesh.verts.len(), 6);
        assert_eq!(mesh.faces.len(), 8);
    }

    #[test]
    fn extend_colors_and_uvs_promotion() {
        let mut m1 = Mesh {
            verts: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            faces: vec![[0, 1, 2]],
            regions: vec!["a".into()],
            colors: Some(vec![
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
            ]),
            uvs: Some(vec![Some([0.0, 0.0]), Some([1.0, 0.0]), Some([0.0, 1.0])]),
        };
        let m2 = Mesh {
            verts: vec![[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
            faces: vec![[0, 1, 2]],
            regions: vec!["b".into()],
            colors: None,
            uvs: None,
        };
        let r = m1.extend(&m2);
        assert_eq!(r, 1..2);
        assert_eq!(m1.colors.as_ref().unwrap().len(), 6);
        assert_eq!(m1.colors.as_ref().unwrap()[3], [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(m1.uvs.as_ref().unwrap().len(), 6);
        assert_eq!(m1.uvs.as_ref().unwrap()[3], None);
    }

    #[test]
    fn mesh_hash_matches_python_ensure_ascii_for_non_ascii_regions() {
        let m_accent = Mesh {
            verts: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            faces: vec![[0, 1, 2]],
            regions: vec!["m\u{00e9}tal".into()],
            colors: None,
            uvs: None,
        };
        assert_eq!(m_accent.hash(), "275d6448c3fd155e");

        let m_non_bmp = Mesh {
            verts: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            faces: vec![[0, 1, 2]],
            regions: vec!["\u{1f5e1}".into()],
            colors: None,
            uvs: None,
        };
        assert_eq!(m_non_bmp.hash(), "12d04fcab653c4e2");
    }
}
