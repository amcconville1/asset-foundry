//! Mesh statistics read by the geometry rules, matching `foundry/stats.py`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::geom::Mesh;
use crate::recipe::Assembly;
use crate::vec;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshStats {
    pub tris: usize,
    pub verts: usize,
    pub bounds_min: [f64; 3],
    pub bounds_max: [f64; 3],
    pub size: [f64; 3],
    pub regions: Vec<String>,
    pub region_area_share: BTreeMap<String, f64>,
    pub open_edges: usize,
    pub nonmanifold_edges: usize,
    pub loose_verts: usize,
    pub degenerate_tris: usize,
    pub degenerate_parts: BTreeMap<String, usize>,
    pub inside_out_parts: Vec<String>,
    pub part_tris: BTreeMap<String, usize>,
    pub sockets: Vec<String>,
    pub parts: usize,
    pub mesh_hash: String,
}

/// Round to 4 decimal places using IEEE-754 half-to-even semantics, normalizing `-0.0` to `0.0`.
#[inline]
pub fn round_half_even_4(v: f64) -> f64 {
    if !v.is_finite() {
        return v;
    }
    let s = format!("{v:.4}");
    let out: f64 = s.parse().unwrap_or(0.0);
    if out == 0.0 { 0.0 } else { out }
}

/// Positive when the faces enclose space with outward normals.
pub fn signed_volume(mesh: &Mesh, faces: impl IntoIterator<Item = usize>) -> f64 {
    let mut total = 0.0;
    for i in faces {
        let [a, b, c] = mesh.faces[i];
        let va = mesh.verts[a];
        let vb = mesh.verts[b];
        let vc = mesh.verts[c];
        total += vec::dot(va, vec::cross(vb, vc)) / 6.0;
    }
    total
}

/// Compute geometry, topology, and per-part stats for an assembled mesh.
pub fn mesh_stats(asm: &Assembly, open_regions: Option<&BTreeSet<String>>) -> MeshStats {
    let mesh = &asm.mesh;
    let empty_set = BTreeSet::new();
    let open_regs = open_regions.unwrap_or(&empty_set);

    let mut edges: HashMap<(usize, usize), usize> = HashMap::new();
    let mut solid_edges: HashMap<(usize, usize), usize> = HashMap::new();
    let mut region_area: BTreeMap<String, f64> = BTreeMap::new();
    let mut total_area = 0.0;
    let mut degenerate = 0usize;
    let mut degen_faces: HashSet<usize> = HashSet::new();
    let mut used: HashSet<usize> = HashSet::with_capacity(mesh.verts.len());
    let mut regions_set: BTreeSet<String> = BTreeSet::new();

    for (idx, &[a, b, c]) in mesh.faces.iter().enumerate() {
        used.insert(a);
        used.insert(b);
        used.insert(c);

        let reg = &mesh.regions[idx];
        regions_set.insert(reg.clone());
        let is_open = open_regs.contains(reg);

        for (u, v) in [(a, b), (b, c), (c, a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            *edges.entry(key).or_insert(0) += 1;
            if !is_open {
                *solid_edges.entry(key).or_insert(0) += 1;
            }
        }

        let pa = mesh.verts[a];
        let pb = mesh.verts[b];
        let pc = mesh.verts[c];
        let twice_area = vec::length(vec::cross(vec::sub(pb, pa), vec::sub(pc, pa)));
        if twice_area < 1e-12 {
            degenerate += 1;
            degen_faces.insert(idx);
        } else {
            let area = 0.5 * twice_area;
            total_area += area;
            *region_area.entry(reg.clone()).or_insert(0.0) += area;
        }
    }

    let (lo, hi) = mesh.bounds().unwrap_or(([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]));

    let mut inside_out_parts = Vec::new();
    let mut part_tris = BTreeMap::new();
    let mut degenerate_parts = BTreeMap::new();

    for p in &asm.parts {
        let solid_faces: Vec<usize> = p
            .faces
            .clone()
            .filter(|fi| !open_regs.contains(&mesh.regions[*fi]))
            .collect();
        if !solid_faces.is_empty() && signed_volume(mesh, solid_faces) < 0.0 {
            inside_out_parts.push(p.id.clone());
        }
        part_tris.insert(p.id.clone(), p.faces.len());
        let degen_count = p
            .faces
            .clone()
            .filter(|fi| degen_faces.contains(fi))
            .count();
        if degen_count > 0 {
            degenerate_parts.insert(p.id.clone(), degen_count);
        }
    }

    let region_area_share = if total_area > 0.0 {
        region_area
            .into_iter()
            .map(|(r, a)| (r, round_half_even_4(a / total_area)))
            .collect()
    } else {
        BTreeMap::new()
    };

    MeshStats {
        tris: mesh.faces.len(),
        verts: used.len(),
        bounds_min: [
            round_half_even_4(lo[0]),
            round_half_even_4(lo[1]),
            round_half_even_4(lo[2]),
        ],
        bounds_max: [
            round_half_even_4(hi[0]),
            round_half_even_4(hi[1]),
            round_half_even_4(hi[2]),
        ],
        size: [
            round_half_even_4(hi[0] - lo[0]),
            round_half_even_4(hi[1] - lo[1]),
            round_half_even_4(hi[2] - lo[2]),
        ],
        regions: regions_set.into_iter().collect(),
        region_area_share,
        open_edges: solid_edges.values().filter(|&&n| n == 1).count(),
        nonmanifold_edges: edges.values().filter(|&&n| n > 2).count(),
        loose_verts: mesh.verts.len() - used.len(),
        degenerate_tris: degenerate,
        degenerate_parts,
        inside_out_parts,
        part_tris,
        sockets: asm.sockets.keys().cloned().collect(),
        parts: asm.parts.len(),
        mesh_hash: mesh.hash(),
    }
}
