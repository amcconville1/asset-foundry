//! Native binary glTF 2.0 (`.glb`) reader, animation channel stripper, and fast-path writer.
//!
//! Pure in-memory implementation with zero filesystem, process, or external image crate
//! dependencies: texture bytes (PNG/JPEG/WebP) are passed in via [`WriteGlbOpts::textures`],
//! and grayscale `roughness_map` PNGs are decoded and repacked in pure Rust into glTF
//! `metallicRoughnessTexture` PNGs (`G = roughness`, `B = 255`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use glam::{DMat3, DQuat};
use serde_json::{Map, Value, json};
use thiserror::Error;

use crate::geom::{self, Mesh};
use crate::recipe::Assembly;
use crate::vec::{self, Frame, Vec3};

pub const GLB_MAGIC: u32 = 0x4654_6C67; // b"glTF"
pub const GLB_VERSION: u32 = 2;
pub const JSON_CHUNK_TYPE: u32 = 0x4E4F_534A; // b"JSON"
pub const BIN_CHUNK_TYPE: u32 = 0x004E_4942; // b"BIN\0"

/// Default bone names allowed to retain `translation` animation channels in
/// [`strip_glb_animation_channels`], matching `foundry/anim/check.py`.
pub const ALLOWED_TRANSLATION_BONES: [&str; 5] =
    ["root", "pelvis", "hips", "DEF-hips", "mixamorig:Hips"];

pub fn default_allowed_translation_bones() -> HashSet<String> {
    ALLOWED_TRANSLATION_BONES
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

/// Default region RGB tints matching `foundry/profile.py:DEFAULT_TINTS`.
pub fn default_region_tints() -> BTreeMap<String, [f64; 3]> {
    BTreeMap::from([
        ("metal".to_string(), [0.72, 0.74, 0.78]),
        ("trim".to_string(), [0.62, 0.52, 0.36]),
        ("wrap".to_string(), [0.32, 0.26, 0.22]),
        ("base".to_string(), [0.6, 0.6, 0.6]),
        ("stone".to_string(), [0.55, 0.55, 0.52]),
        ("wood".to_string(), [0.5, 0.38, 0.26]),
        ("cloth".to_string(), [0.45, 0.42, 0.5]),
        ("skin".to_string(), [0.7, 0.58, 0.5]),
        ("glow".to_string(), [0.85, 0.85, 0.6]),
    ])
}

#[derive(Debug, Error, Clone, PartialEq)]
pub enum GlbError {
    #[error("GLB data too small ({0} bytes; minimum 20)")]
    TooSmall(usize),
    #[error("invalid GLB magic {0:#010x} (expected 0x46546c67)")]
    InvalidMagic(u32),
    #[error("unsupported GLB version {0} (expected 2)")]
    UnsupportedVersion(u32),
    #[error("GLB total length {declared} does not match byte length {actual}")]
    InvalidTotalLength { declared: u32, actual: usize },
    #[error("invalid or truncated GLB JSON chunk: {0}")]
    InvalidChunk(String),
    #[error("GLB JSON chunk is not valid UTF-8: {0}")]
    Utf8(String),
    #[error("GLB JSON chunk parse/serialization error: {0}")]
    Json(String),
    #[error("cannot export empty mesh to GLB")]
    EmptyMesh,
    #[error("invalid mesh data for GLB export: {0}")]
    InvalidMesh(String),
    #[error("failed to decode/repack texture '{key}': {reason}")]
    TextureDecode { key: String, reason: String },
}

/// Material specification per region for [`write_glb`], mirroring `MATERIAL_KEYS` in `profile.py`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GlbMaterialSpec {
    pub kind: Option<String>,
    pub base: Option<[f64; 3]>,
    pub edge: Option<[f64; 3]>,
    pub tint: Option<[f64; 3]>,
    pub metallic: Option<f64>,
    pub roughness: Option<f64>,
    pub rough_min: Option<f64>,
    pub rough_max: Option<f64>,
    pub coat_weight: Option<f64>,
    pub alpha: Option<f64>,
    pub alpha_mode: Option<String>,
    pub alpha_cutoff: Option<f64>,
    pub double_sided: bool,
    pub emission: Option<[f64; 3]>,
    pub emission_strength: Option<f64>,
    pub texture: Option<String>,
    pub normal_map: Option<String>,
    pub roughness_map: Option<String>,
    pub uv_scale: Option<[f64; 2]>,
}

/// Options controlling [`write_glb`].
#[derive(Debug, Clone, PartialEq)]
pub struct WriteGlbOpts {
    pub region_tints: BTreeMap<String, [f64; 3]>,
    pub region_materials: BTreeMap<String, GlbMaterialSpec>,
    /// When `Some(set)`, only regions in `set` use `region_materials` (matching Blender non-bake
    /// parity when `region_materials` also contains profile defaults); when `None`, all keys in
    /// `region_materials` are honored.
    pub user_region_materials: Option<BTreeSet<String>>,
    /// Pre-loaded image bytes keyed by the texture identifiers referenced in [`GlbMaterialSpec`].
    pub textures: BTreeMap<String, Vec<u8>>,
    pub smooth: bool,
    pub smooth_angle: Option<f64>,
}

impl Default for WriteGlbOpts {
    fn default() -> Self {
        Self {
            region_tints: default_region_tints(),
            region_materials: BTreeMap::new(),
            user_region_materials: None,
            textures: BTreeMap::new(),
            smooth: false,
            smooth_angle: None,
        }
    }
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn parse_glb_json_chunk(bytes: &[u8]) -> Result<(Value, usize), GlbError> {
    if bytes.len() < 20 {
        return Err(GlbError::TooSmall(bytes.len()));
    }
    let magic = read_u32_le(bytes, 0);
    if magic != GLB_MAGIC {
        return Err(GlbError::InvalidMagic(magic));
    }
    let version = read_u32_le(bytes, 4);
    if version != GLB_VERSION {
        return Err(GlbError::UnsupportedVersion(version));
    }
    let total_len = read_u32_le(bytes, 8);
    if total_len < 20 || (total_len as usize) != bytes.len() {
        return Err(GlbError::InvalidTotalLength {
            declared: total_len,
            actual: bytes.len(),
        });
    }
    let chunk_len = read_u32_le(bytes, 12) as usize;
    let chunk_type = read_u32_le(bytes, 16);
    if chunk_type != JSON_CHUNK_TYPE {
        return Err(GlbError::InvalidChunk(format!(
            "chunk 0 type is {chunk_type:#010x}, expected JSON (0x4e4f534a)"
        )));
    }
    let json_end = 20usize
        .checked_add(chunk_len)
        .ok_or_else(|| GlbError::InvalidChunk("JSON chunk length overflow".to_string()))?;
    if json_end > bytes.len() {
        return Err(GlbError::InvalidChunk(format!(
            "JSON chunk overruns buffer ({json_end} > {})",
            bytes.len()
        )));
    }
    let json_str =
        std::str::from_utf8(&bytes[20..json_end]).map_err(|e| GlbError::Utf8(e.to_string()))?;
    let doc: Value = serde_json::from_str(json_str).map_err(|e| GlbError::Json(e.to_string()))?;
    Ok((doc, json_end))
}

/// Parse and return the glTF JSON chunk from a binary `.glb` buffer.
pub fn read_glb_json(bytes: &[u8]) -> Result<Value, GlbError> {
    let (doc, _) = parse_glb_json_chunk(bytes)?;
    Ok(doc)
}

/// Prune `scale` and disallowed `translation` animation channels from a binary `.glb` buffer.
///
/// Returns `(bytes, removed_count)` untouched if `removed_count == 0`, else re-serializes
/// compact JSON padded with `0x20` spaces to a 4-byte boundary and updates chunk/total lengths.
pub fn strip_glb_animation_channels(
    bytes: &[u8],
    keep_all_locations: bool,
    allowed_translation_bones: Option<&HashSet<String>>,
) -> Result<(Vec<u8>, usize), GlbError> {
    let (mut doc, json_end) = parse_glb_json_chunk(bytes)?;
    let rest = &bytes[json_end..];

    let default_allowed;
    let allow_trans = match allowed_translation_bones {
        Some(set) => set,
        None => {
            default_allowed = default_allowed_translation_bones();
            &default_allowed
        }
    };

    let node_names: Vec<String> = doc
        .get("nodes")
        .and_then(Value::as_array)
        .map(|nodes| {
            nodes
                .iter()
                .map(|n| {
                    n.get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string()
                })
                .collect()
        })
        .unwrap_or_default();

    let mut removed = 0usize;
    if let Some(anims) = doc.get_mut("animations").and_then(Value::as_array_mut) {
        for anim in anims.iter_mut() {
            let Some(channels) = anim.get_mut("channels").and_then(Value::as_array_mut) else {
                continue;
            };
            let mut kept = Vec::with_capacity(channels.len());
            for ch in channels.drain(..) {
                let tgt = ch.get("target");
                let n_idx = tgt
                    .and_then(|t| t.get("node"))
                    .and_then(Value::as_u64)
                    .map(|i| i as usize);
                let cpath = tgt
                    .and_then(|t| t.get("path"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let bname = n_idx
                    .and_then(|i| node_names.get(i))
                    .map(String::as_str)
                    .unwrap_or("");

                if cpath == "scale" {
                    removed += 1;
                    continue;
                }
                if !keep_all_locations && cpath == "translation" && !allow_trans.contains(bname) {
                    removed += 1;
                    continue;
                }
                kept.push(ch);
            }
            *channels = kept;
        }
    }

    if removed == 0 {
        return Ok((bytes.to_vec(), 0));
    }

    let mut new_json = serde_json::to_vec(&doc).map_err(|e| GlbError::Json(e.to_string()))?;
    while new_json.len() % 4 != 0 {
        new_json.push(b' ');
    }

    let new_total = 12usize + 8 + new_json.len() + rest.len();
    let new_total_u32 = u32::try_from(new_total)
        .map_err(|_| GlbError::InvalidChunk("GLB size exceeds 4 GiB".to_string()))?;
    let json_len_u32 = u32::try_from(new_json.len())
        .map_err(|_| GlbError::InvalidChunk("JSON chunk exceeds 4 GiB".to_string()))?;

    let mut out = Vec::with_capacity(new_total);
    out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    out.extend_from_slice(&GLB_VERSION.to_le_bytes());
    out.extend_from_slice(&new_total_u32.to_le_bytes());
    out.extend_from_slice(&json_len_u32.to_le_bytes());
    out.extend_from_slice(&JSON_CHUNK_TYPE.to_le_bytes());
    out.extend_from_slice(&new_json);
    out.extend_from_slice(rest);
    Ok((out, removed))
}

#[inline]
fn zup_to_yup(v: Vec3) -> [f32; 3] {
    [
        clean_f32(v[0] as f32),
        clean_f32(v[2] as f32),
        clean_f32((-v[1]) as f32),
    ]
}

#[inline]
fn clean_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
fn clean_f64(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Convert a Z-up [`Frame`] into glTF Y-up `(translation, quaternion [x, y, z, w])`
/// via similarity transform `R_gltf = M_yup * R_zup * M_yup^{-1}`.
fn socket_yup_transform(frame: &Frame) -> ([f64; 3], [f64; 4]) {
    let translation = [
        clean_f64(frame.origin[0]),
        clean_f64(frame.origin[2]),
        clean_f64(-frame.origin[1]),
    ];

    // Orthonormalize Z-up basis in case of tiny numerical drift across composed frames.
    let z = vec::norm(frame.z).unwrap_or([0.0, 0.0, 1.0]);
    let x_raw = vec::sub(frame.x, vec::scale(z, vec::dot(frame.x, z)));
    let x = vec::norm(x_raw).unwrap_or_else(|_| {
        let hint = if z[1].abs() < 0.9 {
            [0.0, 1.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        };
        vec::norm(vec::sub(hint, vec::scale(z, vec::dot(hint, z)))).unwrap_or([1.0, 0.0, 0.0])
    });
    let y = vec::cross(z, x);

    // M_yup maps Z-up (x, y, z) -> Y-up (x, z, -y)
    let m_yup = DMat3::from_cols(
        glam::DVec3::new(1.0, 0.0, 0.0),
        glam::DVec3::new(0.0, 0.0, -1.0),
        glam::DVec3::new(0.0, 1.0, 0.0),
    );
    let r_zup = DMat3::from_cols(
        glam::DVec3::from_array(x),
        glam::DVec3::from_array(y),
        glam::DVec3::from_array(z),
    );
    let r_gltf = m_yup * r_zup * m_yup.transpose();
    let mut q = DQuat::from_mat3(&r_gltf).normalize();
    if q.w < 0.0 {
        q = -q;
    }
    let rotation = [
        clean_f64(q.x),
        clean_f64(q.y),
        clean_f64(q.z),
        clean_f64(q.w),
    ];
    (translation, rotation)
}

/// Compute per-face-corner Z-up unit normals according to flat, smooth, or angle-split mode.
fn compute_corner_normals(mesh: &Mesh, smooth: bool, smooth_angle: Option<f64>) -> Vec<[Vec3; 3]> {
    let n_faces = mesh.faces.len();
    let mut face_raw = Vec::with_capacity(n_faces);
    let mut face_unit = Vec::with_capacity(n_faces);

    for &[a, b, c] in &mesh.faces {
        let pa = mesh.verts[a];
        let pb = mesh.verts[b];
        let pc = mesh.verts[c];
        let raw = vec::cross(vec::sub(pb, pa), vec::sub(pc, pa));
        let len = vec::length(raw);
        let unit = if len >= 1e-12 {
            vec::scale(raw, 1.0 / len)
        } else {
            [0.0, 0.0, 1.0]
        };
        face_raw.push(raw);
        face_unit.push(unit);
    }

    if let Some(deg) = smooth_angle {
        let max_angle = deg.clamp(0.0, 180.0).to_radians() + 1e-9;
        let mut edge_faces: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
        let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); mesh.verts.len()];

        for (fi, &[a, b, c]) in mesh.faces.iter().enumerate() {
            vert_faces[a].push(fi);
            vert_faces[b].push(fi);
            vert_faces[c].push(fi);
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = if u < v { (u, v) } else { (v, u) };
                edge_faces.entry(key).or_default().push(fi);
            }
        }

        let mut out: Vec<[Vec3; 3]> = face_unit.iter().map(|&n| [n; 3]).collect();

        // For each vertex, group its incident faces into smooth components connected by
        // manifold edges whose dihedral angle <= smooth_angle.
        for (vi, fs) in vert_faces.iter().enumerate() {
            if fs.len() <= 1 {
                continue;
            }
            let k = fs.len();
            let mut visited = vec![false; k];
            let mut queue = Vec::with_capacity(k);

            for start in 0..k {
                if visited[start] {
                    continue;
                }
                visited[start] = true;
                queue.clear();
                queue.push(start);
                let mut head = 0;
                while head < queue.len() {
                    let cur_pos = queue[head];
                    head += 1;
                    let f_cur = fs[cur_pos];
                    let face = mesh.faces[f_cur];
                    for &other_v in &face {
                        if other_v == vi {
                            continue;
                        }
                        let key = if vi < other_v {
                            (vi, other_v)
                        } else {
                            (other_v, vi)
                        };
                        if let Some(adj_fs) = edge_faces.get(&key)
                            && adj_fs.len() == 2
                        {
                            let f_nbr = if adj_fs[0] == f_cur {
                                adj_fs[1]
                            } else {
                                adj_fs[0]
                            };
                            let d = vec::dot(face_unit[f_cur], face_unit[f_nbr]).clamp(-1.0, 1.0);
                            if d.acos() <= max_angle
                                && let Some(nbr_pos) = fs.iter().position(|&f| f == f_nbr)
                                && !visited[nbr_pos]
                            {
                                visited[nbr_pos] = true;
                                queue.push(nbr_pos);
                            }
                        }
                    }
                }

                let mut sum = [0.0, 0.0, 0.0];
                for &pos in &queue {
                    sum = vec::add(sum, face_raw[fs[pos]]);
                }
                let nrm_opt = vec::norm(sum).ok();
                for &pos in &queue {
                    let fi = fs[pos];
                    let nrm = nrm_opt.unwrap_or(face_unit[fi]);
                    let face = mesh.faces[fi];
                    for c_idx in 0..3 {
                        if face[c_idx] == vi {
                            out[fi][c_idx] = nrm;
                        }
                    }
                }
            }
        }
        return out;
    }

    if smooth {
        let mut vert_sum = vec![[0.0, 0.0, 0.0]; mesh.verts.len()];
        for (fi, &[a, b, c]) in mesh.faces.iter().enumerate() {
            let raw = face_raw[fi];
            vert_sum[a] = vec::add(vert_sum[a], raw);
            vert_sum[b] = vec::add(vert_sum[b], raw);
            vert_sum[c] = vec::add(vert_sum[c], raw);
        }
        let mut out = Vec::with_capacity(n_faces);
        for (fi, &[a, b, c]) in mesh.faces.iter().enumerate() {
            let na = vec::norm(vert_sum[a]).unwrap_or(face_unit[fi]);
            let nb = vec::norm(vert_sum[b]).unwrap_or(face_unit[fi]);
            let nc = vec::norm(vert_sum[c]).unwrap_or(face_unit[fi]);
            out.push([na, nb, nc]);
        }
        return out;
    }

    face_unit.into_iter().map(|n| [n, n, n]).collect()
}

fn compute_face_uvs(mesh: &Mesh) -> Vec<[[f64; 2]; 3]> {
    if let Some(uvs) = &mesh.uvs
        && uvs.len() == mesh.verts.len()
    {
        let fallback = if uvs.iter().any(Option::is_none) {
            Some(geom::box_uvs(mesh))
        } else {
            None
        };
        return mesh
            .faces
            .iter()
            .enumerate()
            .map(|(fi, &[a, b, c])| {
                if let (Some(ua), Some(ub), Some(uc)) = (uvs[a], uvs[b], uvs[c]) {
                    [ua, ub, uc]
                } else {
                    fallback.as_ref().expect("computed when any None")[fi]
                }
            })
            .collect();
    }
    geom::box_uvs(mesh)
}

#[derive(Hash, Eq, PartialEq)]
struct CornerKey {
    pos: [u32; 3],
    nrm: [u32; 3],
    uv: [u32; 2],
    col: [u32; 4],
}

impl CornerKey {
    fn new(pos: [f32; 3], nrm: [f32; 3], uv: [f32; 2], col: [f32; 4]) -> Self {
        Self {
            pos: [pos[0].to_bits(), pos[1].to_bits(), pos[2].to_bits()],
            nrm: [nrm[0].to_bits(), nrm[1].to_bits(), nrm[2].to_bits()],
            uv: [uv[0].to_bits(), uv[1].to_bits()],
            col: [
                col[0].to_bits(),
                col[1].to_bits(),
                col[2].to_bits(),
                col[3].to_bits(),
            ],
        }
    }
}

struct BinBuilder {
    data: Vec<u8>,
    buffer_views: Vec<Value>,
    accessors: Vec<Value>,
}

impl BinBuilder {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            buffer_views: Vec::new(),
            accessors: Vec::new(),
        }
    }

    fn align4(&mut self) {
        while !self.data.len().is_multiple_of(4) {
            self.data.push(0);
        }
    }

    fn push_buffer_view(&mut self, bytes: &[u8], target: Option<u32>) -> usize {
        self.align4();
        let byte_offset = self.data.len();
        self.data.extend_from_slice(bytes);
        let idx = self.buffer_views.len();
        let mut bv = Map::new();
        bv.insert("buffer".to_string(), json!(0));
        bv.insert("byteOffset".to_string(), json!(byte_offset));
        bv.insert("byteLength".to_string(), json!(bytes.len()));
        if let Some(t) = target {
            bv.insert("target".to_string(), json!(t));
        }
        self.buffer_views.push(Value::Object(bv));
        idx
    }

    fn push_f32_vec2(&mut self, items: &[[f32; 2]]) -> usize {
        let mut raw = Vec::with_capacity(items.len() * 8);
        for &[x, y] in items {
            raw.extend_from_slice(&x.to_le_bytes());
            raw.extend_from_slice(&y.to_le_bytes());
        }
        let bv = self.push_buffer_view(&raw, Some(34962));
        let idx = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": bv,
            "componentType": 5126,
            "count": items.len(),
            "type": "VEC2",
        }));
        idx
    }

    fn push_f32_vec3(&mut self, items: &[[f32; 3]], with_bounds: bool) -> usize {
        let mut raw = Vec::with_capacity(items.len() * 12);
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for &[x, y, z] in items {
            if with_bounds {
                lo[0] = lo[0].min(x);
                lo[1] = lo[1].min(y);
                lo[2] = lo[2].min(z);
                hi[0] = hi[0].max(x);
                hi[1] = hi[1].max(y);
                hi[2] = hi[2].max(z);
            }
            raw.extend_from_slice(&x.to_le_bytes());
            raw.extend_from_slice(&y.to_le_bytes());
            raw.extend_from_slice(&z.to_le_bytes());
        }
        let bv = self.push_buffer_view(&raw, Some(34962));
        let idx = self.accessors.len();
        let mut acc = Map::new();
        acc.insert("bufferView".to_string(), json!(bv));
        acc.insert("componentType".to_string(), json!(5126));
        acc.insert("count".to_string(), json!(items.len()));
        acc.insert("type".to_string(), json!("VEC3"));
        if with_bounds && !items.is_empty() {
            acc.insert(
                "min".to_string(),
                json!([
                    clean_f64(lo[0] as f64),
                    clean_f64(lo[1] as f64),
                    clean_f64(lo[2] as f64)
                ]),
            );
            acc.insert(
                "max".to_string(),
                json!([
                    clean_f64(hi[0] as f64),
                    clean_f64(hi[1] as f64),
                    clean_f64(hi[2] as f64)
                ]),
            );
        }
        self.accessors.push(Value::Object(acc));
        idx
    }

    fn push_f32_vec4(&mut self, items: &[[f32; 4]]) -> usize {
        let mut raw = Vec::with_capacity(items.len() * 16);
        for &[r, g, b, a] in items {
            raw.extend_from_slice(&r.to_le_bytes());
            raw.extend_from_slice(&g.to_le_bytes());
            raw.extend_from_slice(&b.to_le_bytes());
            raw.extend_from_slice(&a.to_le_bytes());
        }
        let bv = self.push_buffer_view(&raw, Some(34962));
        let idx = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": bv,
            "componentType": 5126,
            "count": items.len(),
            "type": "VEC4",
        }));
        idx
    }

    fn push_indices(&mut self, indices: &[u32], vert_count: usize) -> usize {
        let use_u16 = vert_count < 65535;
        let mut raw = Vec::with_capacity(indices.len() * if use_u16 { 2 } else { 4 });
        if use_u16 {
            for &i in indices {
                raw.extend_from_slice(&(i as u16).to_le_bytes());
            }
        } else {
            for &i in indices {
                raw.extend_from_slice(&i.to_le_bytes());
            }
        }
        let bv = self.push_buffer_view(&raw, Some(34963));
        let idx = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": bv,
            "componentType": if use_u16 { 5123 } else { 5125 },
            "count": indices.len(),
            "type": "SCALAR",
        }));
        idx
    }
}

struct TextureStore<'a> {
    raw_textures: &'a BTreeMap<String, Vec<u8>>,
    images: Vec<Value>,
    textures: Vec<Value>,
    cache: HashMap<(String, bool), usize>,
}

impl<'a> TextureStore<'a> {
    fn new(raw_textures: &'a BTreeMap<String, Vec<u8>>) -> Self {
        Self {
            raw_textures,
            images: Vec::new(),
            textures: Vec::new(),
            cache: HashMap::new(),
        }
    }

    fn get_or_embed_raw(&mut self, key: &str, bin: &mut BinBuilder) -> Option<usize> {
        let bytes = self.raw_textures.get(key)?;
        if let Some(&tex_idx) = self.cache.get(&(key.to_string(), false)) {
            return Some(tex_idx);
        }
        let mime = detect_image_mime(bytes);
        let bv = bin.push_buffer_view(bytes, None);
        let img_idx = self.images.len();
        self.images.push(json!({
            "bufferView": bv,
            "mimeType": mime,
            "name": key,
        }));
        let tex_idx = self.textures.len();
        self.textures.push(json!({
            "sampler": 0,
            "source": img_idx,
        }));
        self.cache.insert((key.to_string(), false), tex_idx);
        Some(tex_idx)
    }

    fn get_or_embed_roughness(
        &mut self,
        key: &str,
        bin: &mut BinBuilder,
    ) -> Result<Option<usize>, GlbError> {
        let Some(bytes) = self.raw_textures.get(key) else {
            return Ok(None);
        };
        if let Some(&tex_idx) = self.cache.get(&(key.to_string(), true)) {
            return Ok(Some(tex_idx));
        }
        let repacked = repack_roughness_png(bytes).map_err(|reason| GlbError::TextureDecode {
            key: key.to_string(),
            reason,
        })?;
        let bv = bin.push_buffer_view(&repacked, None);
        let img_idx = self.images.len();
        self.images.push(json!({
            "bufferView": bv,
            "mimeType": "image/png",
            "name": format!("{key}#metallicRoughness"),
        }));
        let tex_idx = self.textures.len();
        self.textures.push(json!({
            "sampler": 0,
            "source": img_idx,
        }));
        self.cache.insert((key.to_string(), true), tex_idx);
        Ok(Some(tex_idx))
    }
}

fn detect_image_mime(bytes: &[u8]) -> &'static str {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        "image/png"
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        "image/jpeg"
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "image/webp"
    } else {
        "image/png"
    }
}

/// Export an assembled [`Assembly`] to a binary glTF 2.0 (`.glb`) buffer.
pub fn write_glb(asm: &Assembly, opts: &WriteGlbOpts) -> Result<Vec<u8>, GlbError> {
    let mesh = &asm.mesh;
    if mesh.verts.is_empty() || mesh.faces.is_empty() {
        return Err(GlbError::EmptyMesh);
    }
    if mesh.regions.len() != mesh.faces.len() {
        return Err(GlbError::InvalidMesh(format!(
            "regions length ({}) != faces length ({})",
            mesh.regions.len(),
            mesh.faces.len()
        )));
    }
    for (fi, &[a, b, c]) in mesh.faces.iter().enumerate() {
        if a >= mesh.verts.len() || b >= mesh.verts.len() || c >= mesh.verts.len() {
            return Err(GlbError::InvalidMesh(format!(
                "face {fi} references out-of-range vertex index"
            )));
        }
    }

    let has_colors = mesh
        .colors
        .as_ref()
        .is_some_and(|cols| cols.len() == mesh.verts.len());
    let corner_normals = compute_corner_normals(mesh, opts.smooth, opts.smooth_angle);
    let face_uvs = compute_face_uvs(mesh);

    let mut region_faces: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (fi, reg) in mesh.regions.iter().enumerate() {
        region_faces.entry(reg.clone()).or_default().push(fi);
    }

    let mut bin = BinBuilder::new();
    let mut tex_store = TextureStore::new(&opts.textures);
    let mut materials_json = Vec::with_capacity(region_faces.len());
    let mut primitives_json = Vec::with_capacity(region_faces.len());
    let mut uses_emissive_strength = false;

    for (mat_idx, (region, face_indices)) in region_faces.iter().enumerate() {
        let tint = opts
            .region_tints
            .get(region)
            .copied()
            .unwrap_or([0.6, 0.6, 0.6]);
        let spec: Option<&GlbMaterialSpec> = match &opts.user_region_materials {
            Some(user_set) => {
                if user_set.contains(region) {
                    opts.region_materials.get(region)
                } else {
                    None
                }
            }
            None => opts.region_materials.get(region),
        };

        let uv_scale = spec.and_then(|s| s.uv_scale).unwrap_or([1.0, 1.0]);

        let base_tex_idx = spec
            .and_then(|s| s.texture.as_deref())
            .and_then(|k| tex_store.get_or_embed_raw(k, &mut bin));
        let normal_tex_idx = spec
            .and_then(|s| s.normal_map.as_deref())
            .and_then(|k| tex_store.get_or_embed_raw(k, &mut bin));
        let mr_tex_idx = match spec.and_then(|s| s.roughness_map.as_deref()) {
            Some(k) => tex_store.get_or_embed_roughness(k, &mut bin)?,
            None => None,
        };

        let base_rgb = if base_tex_idx.is_some() {
            spec.and_then(|s| s.tint).unwrap_or([1.0, 1.0, 1.0])
        } else {
            spec.and_then(|s| s.base)
                .or_else(|| spec.and_then(|s| s.tint))
                .unwrap_or(tint)
        };
        let alpha = spec.and_then(|s| s.alpha).unwrap_or(1.0).clamp(0.0, 1.0);

        let (metallic, mut roughness) = if let Some(s) = spec {
            let m = s.metallic.unwrap_or(0.0).clamp(0.0, 1.0);
            let r = if let Some(rv) = s.roughness {
                rv
            } else if s.rough_min.is_some() || s.rough_max.is_some() {
                0.5 * (s.rough_min.unwrap_or(0.4) + s.rough_max.unwrap_or(0.7))
            } else if m > 0.5 {
                0.34
            } else {
                0.72
            };
            (m, r.clamp(0.0, 1.0))
        } else {
            let is_metal = region == "metal" || region == "trim";
            (
                if is_metal { 0.68 } else { 0.0 },
                if is_metal { 0.34 } else { 0.72 },
            )
        };
        if mr_tex_idx.is_some() {
            roughness = 1.0;
        }

        let mut pbr = Map::new();
        pbr.insert(
            "baseColorFactor".to_string(),
            json!([base_rgb[0], base_rgb[1], base_rgb[2], alpha]),
        );
        pbr.insert("metallicFactor".to_string(), json!(metallic));
        pbr.insert("roughnessFactor".to_string(), json!(roughness));
        if let Some(ti) = base_tex_idx {
            pbr.insert("baseColorTexture".to_string(), json!({ "index": ti }));
        }
        if let Some(ti) = mr_tex_idx {
            pbr.insert(
                "metallicRoughnessTexture".to_string(),
                json!({ "index": ti }),
            );
        }

        let mut mat = Map::new();
        mat.insert("name".to_string(), json!(region));
        mat.insert("pbrMetallicRoughness".to_string(), Value::Object(pbr));

        if let Some(ti) = normal_tex_idx {
            mat.insert("normalTexture".to_string(), json!({ "index": ti }));
        }

        if let Some(s) = spec {
            if let Some(em) = s.emission {
                let strength = s.emission_strength.unwrap_or(1.0).max(0.0);
                if strength > 1.0 {
                    uses_emissive_strength = true;
                    mat.insert(
                        "emissiveFactor".to_string(),
                        json!([
                            em[0].clamp(0.0, 1.0),
                            em[1].clamp(0.0, 1.0),
                            em[2].clamp(0.0, 1.0),
                        ]),
                    );
                    mat.insert(
                        "extensions".to_string(),
                        json!({
                            "KHR_materials_emissive_strength": {
                                "emissiveStrength": strength
                            }
                        }),
                    );
                } else {
                    mat.insert(
                        "emissiveFactor".to_string(),
                        json!([
                            (em[0] * strength).clamp(0.0, 1.0),
                            (em[1] * strength).clamp(0.0, 1.0),
                            (em[2] * strength).clamp(0.0, 1.0),
                        ]),
                    );
                }
            }

            let alpha_mode = s.alpha_mode.as_deref().map(str::to_ascii_uppercase);
            match alpha_mode.as_deref() {
                Some("MASK") => {
                    mat.insert("alphaMode".to_string(), json!("MASK"));
                    mat.insert(
                        "alphaCutoff".to_string(),
                        json!(s.alpha_cutoff.unwrap_or(0.5).clamp(0.0, 1.0)),
                    );
                }
                Some("BLEND") => {
                    mat.insert("alphaMode".to_string(), json!("BLEND"));
                }
                Some("OPAQUE") => {
                    if alpha < 0.999 {
                        mat.insert("alphaMode".to_string(), json!("BLEND"));
                    } else {
                        mat.insert("alphaMode".to_string(), json!("OPAQUE"));
                    }
                }
                _ if alpha < 0.999 => {
                    mat.insert("alphaMode".to_string(), json!("BLEND"));
                }
                _ => {}
            }

            if s.double_sided {
                mat.insert("doubleSided".to_string(), json!(true));
            }
        }
        materials_json.push(Value::Object(mat));

        // Pack primitive geometry buffers (with corner deduplication).
        let mut positions: Vec<[f32; 3]> = Vec::new();
        let mut normals: Vec<[f32; 3]> = Vec::new();
        let mut texcoords: Vec<[f32; 2]> = Vec::new();
        let mut colors: Vec<[f32; 4]> = Vec::new();
        let mut indices: Vec<u32> = Vec::with_capacity(face_indices.len() * 3);
        let mut vert_map: HashMap<CornerKey, u32> = HashMap::new();

        for &fi in face_indices {
            let face = mesh.faces[fi];
            let f_nrms = corner_normals[fi];
            let f_uvs = face_uvs[fi];
            for ci in 0..3 {
                let vi = face[ci];
                let pos = zup_to_yup(mesh.verts[vi]);
                let mut nrm = zup_to_yup(f_nrms[ci]);
                let nlen = (nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]).sqrt();
                if nlen > 1e-6 {
                    nrm = [
                        clean_f32(nrm[0] / nlen),
                        clean_f32(nrm[1] / nlen),
                        clean_f32(nrm[2] / nlen),
                    ];
                } else {
                    nrm = [0.0, 1.0, 0.0];
                }
                let uv = [
                    clean_f32((f_uvs[ci][0] * uv_scale[0]) as f32),
                    clean_f32((f_uvs[ci][1] * uv_scale[1]) as f32),
                ];
                let col = if has_colors {
                    let c = mesh.colors.as_ref().expect("has_colors")[vi];
                    [
                        clean_f32(c[0] as f32),
                        clean_f32(c[1] as f32),
                        clean_f32(c[2] as f32),
                        clean_f32(c[3] as f32),
                    ]
                } else {
                    [1.0, 1.0, 1.0, 1.0]
                };

                let key = CornerKey::new(pos, nrm, uv, col);
                let out_idx = if let Some(&existing) = vert_map.get(&key) {
                    existing
                } else {
                    let next = positions.len() as u32;
                    positions.push(pos);
                    normals.push(nrm);
                    texcoords.push(uv);
                    if has_colors {
                        colors.push(col);
                    }
                    vert_map.insert(key, next);
                    next
                };
                indices.push(out_idx);
            }
        }

        let pos_acc = bin.push_f32_vec3(&positions, true);
        let nrm_acc = bin.push_f32_vec3(&normals, false);
        let uv_acc = bin.push_f32_vec2(&texcoords);
        let mut attrs = Map::new();
        attrs.insert("POSITION".to_string(), json!(pos_acc));
        attrs.insert("NORMAL".to_string(), json!(nrm_acc));
        attrs.insert("TEXCOORD_0".to_string(), json!(uv_acc));
        if has_colors {
            let col_acc = bin.push_f32_vec4(&colors);
            attrs.insert("COLOR_0".to_string(), json!(col_acc));
        }
        let idx_acc = bin.push_indices(&indices, positions.len());

        primitives_json.push(json!({
            "attributes": Value::Object(attrs),
            "indices": idx_acc,
            "material": mat_idx,
            "mode": 4,
        }));
    }

    bin.align4();

    // Build nodes: root mesh node (0) + child socket empties (1..).
    let mut nodes_json = Vec::with_capacity(1 + asm.sockets.len());
    let mut root_children = Vec::with_capacity(asm.sockets.len());
    for (idx, (sock_name, sock_frame)) in asm.sockets.iter().enumerate() {
        let child_idx = idx + 1;
        root_children.push(child_idx);
        let (tr, rot) = socket_yup_transform(sock_frame);
        nodes_json.push(json!({
            "name": format!("socket_{sock_name}"),
            "translation": tr,
            "rotation": rot,
        }));
    }

    let mut root_node = Map::new();
    root_node.insert("name".to_string(), json!(asm.name));
    root_node.insert("mesh".to_string(), json!(0));
    if !root_children.is_empty() {
        root_node.insert("children".to_string(), json!(root_children));
    }
    nodes_json.insert(0, Value::Object(root_node));

    let mut doc = Map::new();
    doc.insert(
        "asset".to_string(),
        json!({ "version": "2.0", "generator": "asset-foundry" }),
    );
    if uses_emissive_strength {
        doc.insert(
            "extensionsUsed".to_string(),
            json!(["KHR_materials_emissive_strength"]),
        );
    }
    doc.insert("scene".to_string(), json!(0));
    doc.insert("scenes".to_string(), json!([{ "nodes": [0] }]));
    doc.insert("nodes".to_string(), Value::Array(nodes_json));
    doc.insert(
        "meshes".to_string(),
        json!([{ "name": asm.name, "primitives": primitives_json }]),
    );
    doc.insert("materials".to_string(), Value::Array(materials_json));
    if !tex_store.textures.is_empty() {
        doc.insert(
            "samplers".to_string(),
            json!([{
                "magFilter": 9729,
                "minFilter": 9987,
                "wrapS": 10497,
                "wrapT": 10497,
            }]),
        );
        doc.insert("images".to_string(), Value::Array(tex_store.images));
        doc.insert("textures".to_string(), Value::Array(tex_store.textures));
    }
    doc.insert(
        "buffers".to_string(),
        json!([{ "byteLength": bin.data.len() }]),
    );
    doc.insert("bufferViews".to_string(), Value::Array(bin.buffer_views));
    doc.insert("accessors".to_string(), Value::Array(bin.accessors));

    let mut json_bytes =
        serde_json::to_vec(&Value::Object(doc)).map_err(|e| GlbError::Json(e.to_string()))?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let has_bin = !bin.data.is_empty();
    let total_len = 12usize + 8 + json_bytes.len() + if has_bin { 8 + bin.data.len() } else { 0 };
    let total_u32 = u32::try_from(total_len)
        .map_err(|_| GlbError::InvalidMesh("GLB exceeds 4 GiB".to_string()))?;
    let json_u32 = u32::try_from(json_bytes.len())
        .map_err(|_| GlbError::InvalidMesh("GLB JSON exceeds 4 GiB".to_string()))?;

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    out.extend_from_slice(&GLB_VERSION.to_le_bytes());
    out.extend_from_slice(&total_u32.to_le_bytes());
    out.extend_from_slice(&json_u32.to_le_bytes());
    out.extend_from_slice(&JSON_CHUNK_TYPE.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    if has_bin {
        let bin_u32 = u32::try_from(bin.data.len())
            .map_err(|_| GlbError::InvalidMesh("GLB BIN exceeds 4 GiB".to_string()))?;
        out.extend_from_slice(&bin_u32.to_le_bytes());
        out.extend_from_slice(&BIN_CHUNK_TYPE.to_le_bytes());
        out.extend_from_slice(&bin.data);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Minimal pure-Rust PNG decoder + encoder for roughness_map -> metallicRoughnessTexture
// ---------------------------------------------------------------------------

const PNG_SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
const MAX_PNG_DIM: u32 = 16_384;
const MAX_PNG_RAW_BYTES: usize = 64 * 1024 * 1024;
const MAX_ZLIB_PREALLOC: usize = 1024 * 1024;

fn repack_roughness_png(png_bytes: &[u8]) -> Result<Vec<u8>, String> {
    let (w, h, gray) = decode_png_grayscale(png_bytes)?;
    let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
    for r in gray {
        rgb.push(0);
        rgb.push(r);
        rgb.push(255);
    }
    encode_png_rgb(w, h, &rgb)
}

fn decode_png_grayscale(data: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    if data.len() < 8 || data[..8] != PNG_SIG {
        return Err("not a PNG file".to_string());
    }
    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut ihdr_seen = false;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut idat = Vec::new();

    while pos + 12 <= data.len() {
        let len =
            u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let ctype = &data[pos + 4..pos + 8];
        let payload_start = pos + 8;
        let payload_end = payload_start
            .checked_add(len)
            .ok_or_else(|| "PNG chunk overflow".to_string())?;
        if payload_end + 4 > data.len() {
            return Err("truncated PNG chunk".to_string());
        }
        let payload = &data[payload_start..payload_end];
        pos = payload_end + 4;

        match ctype {
            b"IHDR" => {
                if payload.len() != 13 {
                    return Err("invalid IHDR length".to_string());
                }
                width = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                height = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
                bit_depth = payload[8];
                color_type = payload[9];
                let compression = payload[10];
                let filter = payload[11];
                let interlace = payload[12];
                if width == 0 || height == 0 {
                    return Err("zero-sized PNG".to_string());
                }
                if width > MAX_PNG_DIM || height > MAX_PNG_DIM {
                    return Err(format!(
                        "PNG dimensions {width}x{height} exceed maximum {MAX_PNG_DIM}"
                    ));
                }
                if compression != 0 || filter != 0 {
                    return Err("unsupported PNG compression/filter method".to_string());
                }
                if interlace != 0 {
                    return Err("interlaced PNGs are not supported".to_string());
                }
                if bit_depth != 8 && bit_depth != 16 {
                    return Err(format!("unsupported PNG bit depth {bit_depth}"));
                }
                ihdr_seen = true;
            }
            b"PLTE" => {
                if !payload.len().is_multiple_of(3) {
                    return Err("invalid PLTE chunk".to_string());
                }
                palette = payload
                    .chunks_exact(3)
                    .map(|c| [c[0], c[1], c[2]])
                    .collect();
            }
            b"IDAT" => idat.extend_from_slice(payload),
            b"IEND" => break,
            _ => {}
        }
    }

    if !ihdr_seen || idat.is_empty() {
        return Err("missing IHDR or IDAT chunk".to_string());
    }

    let channels = match color_type {
        0 => 1usize,
        2 => 3usize,
        3 => 1usize,
        4 => 2usize,
        6 => 4usize,
        other => return Err(format!("unsupported PNG color type {other}")),
    };
    if color_type == 3 && bit_depth != 8 {
        return Err("indexed PNG must have 8-bit depth".to_string());
    }
    let bytes_per_sample = if bit_depth == 16 { 2 } else { 1 };
    let bpp = channels * bytes_per_sample;
    let row_bytes = (width as usize)
        .checked_mul(bpp)
        .ok_or_else(|| "PNG row size overflow".to_string())?;
    let stride = row_bytes
        .checked_add(1)
        .ok_or_else(|| "PNG stride overflow".to_string())?;
    let expected_raw = (height as usize)
        .checked_mul(stride)
        .ok_or_else(|| "PNG buffer size overflow".to_string())?;
    if expected_raw > MAX_PNG_RAW_BYTES {
        return Err(format!(
            "PNG decoded size {expected_raw} exceeds maximum {MAX_PNG_RAW_BYTES} bytes"
        ));
    }
    let raw = inflate_zlib(&idat, expected_raw)?;
    if raw.len() < expected_raw {
        return Err(format!(
            "decompressed PNG too short ({} < {expected_raw})",
            raw.len()
        ));
    }

    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "PNG pixel count overflow".to_string())?;
    let mut prev_row = vec![0u8; row_bytes];
    let mut cur_row = vec![0u8; row_bytes];
    let mut gray = Vec::with_capacity(pixel_count);

    for y in 0..(height as usize) {
        let src = &raw[y * (1 + row_bytes)..(y + 1) * (1 + row_bytes)];
        let ftype = src[0];
        let filt = &src[1..];
        for i in 0..row_bytes {
            let x = filt[i];
            let a = if i >= bpp { cur_row[i - bpp] } else { 0 };
            let b = prev_row[i];
            let c = if i >= bpp { prev_row[i - bpp] } else { 0 };
            cur_row[i] = match ftype {
                0 => x,
                1 => x.wrapping_add(a),
                2 => x.wrapping_add(b),
                3 => x.wrapping_add(((a as u16 + b as u16) >> 1) as u8),
                4 => x.wrapping_add(paeth(a, b, c)),
                other => return Err(format!("unknown PNG scanline filter {other}")),
            };
        }

        for x in 0..(width as usize) {
            let p = &cur_row[x * bpp..(x + 1) * bpp];
            let g = match color_type {
                0 | 4 => p[0],
                2 | 6 => {
                    let (r, g, b) = (p[0], p[bytes_per_sample], p[2 * bytes_per_sample]);
                    if r == g && g == b {
                        r
                    } else {
                        ((0.299 * (r as f64) + 0.587 * (g as f64) + 0.114 * (b as f64)).round())
                            .clamp(0.0, 255.0) as u8
                    }
                }
                3 => {
                    let idx = p[0] as usize;
                    let [r, g, b] = *palette
                        .get(idx)
                        .ok_or_else(|| "PNG palette index out of range".to_string())?;
                    if r == g && g == b {
                        r
                    } else {
                        ((0.299 * (r as f64) + 0.587 * (g as f64) + 0.114 * (b as f64)).round())
                            .clamp(0.0, 255.0) as u8
                    }
                }
                _ => unreachable!(),
            };
            gray.push(g);
        }
        prev_row.copy_from_slice(&cur_row);
    }

    Ok((width, height, gray))
}

#[inline]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let a = a as i32;
    let b = b as i32;
    let c = c as i32;
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

fn encode_png_rgb(width: u32, height: u32, rgb: &[u8]) -> Result<Vec<u8>, String> {
    let row_bytes = (width as usize) * 3;
    if rgb.len() != (height as usize) * row_bytes {
        return Err("RGB buffer length mismatch".to_string());
    }
    let mut raw = Vec::with_capacity((height as usize) * (1 + row_bytes));
    for y in 0..(height as usize) {
        raw.push(0); // Filter None
        raw.extend_from_slice(&rgb[y * row_bytes..(y + 1) * row_bytes]);
    }

    let zlib = wrap_zlib_stored(&raw);
    let mut out = Vec::with_capacity(8 + 25 + 12 + zlib.len() + 12);
    out.extend_from_slice(&PNG_SIG);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // RGB
    write_png_chunk(&mut out, b"IHDR", &ihdr);
    write_png_chunk(&mut out, b"IDAT", &zlib);
    write_png_chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

fn write_png_chunk(out: &mut Vec<u8>, ctype: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(ctype);
    out.extend_from_slice(payload);
    let crc = crc32fast::hash(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn wrap_zlib_stored(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 1) * 5 + 6);
    out.push(0x78);
    out.push(0x01);

    let mut offset = 0usize;
    if raw.is_empty() {
        out.push(0x01);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0xFFFFu16.to_le_bytes());
    } else {
        while offset < raw.len() {
            let chunk_len = (raw.len() - offset).min(65535);
            let is_final = offset + chunk_len == raw.len();
            out.push(if is_final { 0x01 } else { 0x00 });
            let len16 = chunk_len as u16;
            out.extend_from_slice(&len16.to_le_bytes());
            out.extend_from_slice(&(!len16).to_le_bytes());
            out.extend_from_slice(&raw[offset..offset + chunk_len]);
            offset += chunk_len;
        }
    }

    let adler = adler32(raw);
    out.extend_from_slice(&adler.to_be_bytes());
    out
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in data {
        s1 = (s1 + b as u32) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u32,
    bit_count: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    fn ensure(&mut self, n: u8) -> Result<(), String> {
        while self.bit_count < n {
            if self.byte_pos >= self.data.len() {
                return Err("unexpected end of deflate stream".to_string());
            }
            self.bit_buf |= (self.data[self.byte_pos] as u32) << self.bit_count;
            self.byte_pos += 1;
            self.bit_count += 8;
        }
        Ok(())
    }

    fn read_bits(&mut self, n: u8) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure(n)?;
        let val = self.bit_buf & ((1u32 << n) - 1);
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop = self.bit_count % 8;
        self.bit_buf >>= drop;
        self.bit_count -= drop;
    }

    fn read_u16_aligned(&mut self) -> Result<u16, String> {
        let lo = self.read_bits(8)?;
        let hi = self.read_bits(8)?;
        Ok((lo | (hi << 8)) as u16)
    }

    fn read_bytes_aligned(&mut self, n: usize, out: &mut Vec<u8>) -> Result<(), String> {
        for _ in 0..n {
            out.push(self.read_bits(8)? as u8);
        }
        Ok(())
    }
}

struct HuffTree {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTree {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l as usize >= 16 {
                return Err("Huffman code length > 15".to_string());
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for bits in 1..=15 {
            offsets[bits] = total;
            total += counts[bits];
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = offsets[len as usize] as usize;
                offsets[len as usize] += 1;
                symbols[idx] = sym as u16;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..=15 {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                let idx = usize::try_from(index + (code - first))
                    .map_err(|_| "corrupt Huffman table".to_string())?;
                return self
                    .symbols
                    .get(idx)
                    .copied()
                    .ok_or_else(|| "corrupt Huffman table".to_string());
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err("invalid Huffman code in deflate stream".to_string())
    }
}

fn inflate_zlib(data: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    if data.len() < 6 {
        return Err("zlib stream too short".to_string());
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0F) != 8 {
        return Err(format!(
            "unsupported zlib compression method {}",
            cmf & 0x0F
        ));
    }
    if !((cmf as u16) * 256 + (flg as u16)).is_multiple_of(31) {
        return Err("invalid zlib header checksum".to_string());
    }
    let mut start = 2usize;
    if (flg & 0x20) != 0 {
        start += 4;
    }
    if start > data.len() {
        return Err("truncated zlib header".to_string());
    }

    let max_out = max_out.min(MAX_PNG_RAW_BYTES);
    let mut br = BitReader::new(&data[start..]);
    let mut out = Vec::with_capacity(max_out.min(MAX_ZLIB_PREALLOC));

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                br.align_byte();
                let len = br.read_u16_aligned()?;
                let nlen = br.read_u16_aligned()?;
                if len != !nlen {
                    return Err("invalid stored deflate block length".to_string());
                }
                if (len as usize) > max_out.saturating_sub(out.len()) {
                    return Err("deflate stored block exceeds maximum output size".to_string());
                }
                br.read_bytes_aligned(len as usize, &mut out)?;
            }
            1 => {
                let mut lit_len = [0u8; 288];
                lit_len[..144].fill(8);
                lit_len[144..256].fill(9);
                lit_len[256..280].fill(7);
                lit_len[280..288].fill(8);
                let lit_tree = HuffTree::from_lengths(&lit_len)?;
                let dist_tree = HuffTree::from_lengths(&[5u8; 32])?;
                decode_huff_block(&mut br, &lit_tree, &dist_tree, max_out, &mut out)?;
            }
            2 => {
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
                const CL_ORDER: [usize; 19] = [
                    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
                ];
                let mut cl_lens = [0u8; 19];
                for i in 0..hclen {
                    cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                }
                let cl_tree = HuffTree::from_lengths(&cl_lens)?;
                let mut lengths = Vec::with_capacity(hlit + hdist);
                while lengths.len() < hlit + hdist {
                    let sym = cl_tree.decode(&mut br)?;
                    match sym {
                        0..=15 => lengths.push(sym as u8),
                        16 => {
                            let prev = *lengths
                                .last()
                                .ok_or_else(|| "invalid repeat in deflate header".to_string())?;
                            let rep = br.read_bits(2)? as usize + 3;
                            if lengths.len() + rep > hlit + hdist {
                                return Err("deflate code length table overrun".to_string());
                            }
                            lengths.resize(lengths.len() + rep, prev);
                        }
                        17 => {
                            let rep = br.read_bits(3)? as usize + 3;
                            if lengths.len() + rep > hlit + hdist {
                                return Err("deflate code length table overrun".to_string());
                            }
                            lengths.resize(lengths.len() + rep, 0);
                        }
                        18 => {
                            let rep = br.read_bits(7)? as usize + 11;
                            if lengths.len() + rep > hlit + hdist {
                                return Err("deflate code length table overrun".to_string());
                            }
                            lengths.resize(lengths.len() + rep, 0);
                        }
                        _ => return Err("invalid code length symbol".to_string()),
                    }
                }
                let lit_tree = HuffTree::from_lengths(&lengths[..hlit])?;
                let dist_tree = HuffTree::from_lengths(&lengths[hlit..])?;
                decode_huff_block(&mut br, &lit_tree, &dist_tree, max_out, &mut out)?;
            }
            _ => return Err("reserved deflate block type".to_string()),
        }
        if bfinal == 1 {
            break;
        }
    }

    Ok(out)
}

fn decode_huff_block(
    br: &mut BitReader<'_>,
    lit_tree: &HuffTree,
    dist_tree: &HuffTree,
    max_out: usize,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];

    loop {
        let sym = lit_tree.decode(br)? as usize;
        if sym < 256 {
            if out.len() >= max_out {
                return Err("deflate output exceeds maximum size".to_string());
            }
            out.push(sym as u8);
        } else if sym == 256 {
            break;
        } else {
            let lidx = sym - 257;
            if lidx >= LEN_BASE.len() {
                return Err("invalid deflate length symbol".to_string());
            }
            let len = LEN_BASE[lidx] + br.read_bits(LEN_EXTRA[lidx])? as usize;
            let dsym = dist_tree.decode(br)? as usize;
            if dsym >= DIST_BASE.len() {
                return Err("invalid deflate distance symbol".to_string());
            }
            let dist = DIST_BASE[dsym] + br.read_bits(DIST_EXTRA[dsym])? as usize;
            if dist == 0 || dist > out.len() {
                return Err("deflate back-reference out of range".to_string());
            }
            if len > max_out.saturating_sub(out.len()) {
                return Err("deflate output exceeds maximum size".to_string());
            }
            for _ in 0..len {
                let b = out[out.len() - dist];
                out.push(b);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_png_gray_repack_produces_valid_rgb_png() {
        // Build a 2x2 grayscale PNG (type 0) using zlib stored block
        let mut raw = Vec::new();
        raw.extend_from_slice(&[0, 10, 80]);
        raw.extend_from_slice(&[0, 160, 250]);
        let zlib = wrap_zlib_stored(&raw);
        let mut src = Vec::new();
        src.extend_from_slice(&PNG_SIG);
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&2u32.to_be_bytes());
        ihdr[4..8].copy_from_slice(&2u32.to_be_bytes());
        ihdr[8] = 8;
        ihdr[9] = 0; // grayscale
        write_png_chunk(&mut src, b"IHDR", &ihdr);
        write_png_chunk(&mut src, b"IDAT", &zlib);
        write_png_chunk(&mut src, b"IEND", &[]);

        let repacked = repack_roughness_png(&src).unwrap();
        let (w, h, gray) = decode_png_grayscale(&repacked).unwrap();
        assert_eq!((w, h), (2, 2));
        assert_eq!(gray.len(), 4);
    }

    #[test]
    fn inflate_zlib_enforces_output_budget() {
        let raw = vec![0x42u8; 256];
        let zlib = wrap_zlib_stored(&raw);
        let err = inflate_zlib(&zlib, 64).unwrap_err();
        assert!(err.contains("exceeds maximum output size"));
    }

    #[test]
    fn decode_png_rejects_oversized_dimensions_without_oom() {
        let mut png = Vec::from(PNG_SIG);
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&(MAX_PNG_DIM + 1).to_be_bytes());
        ihdr[4..8].copy_from_slice(&1u32.to_be_bytes());
        ihdr[8] = 8;
        ihdr[9] = 0;
        write_png_chunk(&mut png, b"IHDR", &ihdr);
        write_png_chunk(
            &mut png,
            b"IDAT",
            &[
                0x78, 0x01, 0x01, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x01,
            ],
        );
        write_png_chunk(&mut png, b"IEND", &[]);
        let err = decode_png_grayscale(&png).unwrap_err();
        assert!(err.contains("exceed maximum"));
    }
}
