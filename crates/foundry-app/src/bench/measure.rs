//! Neutral Blender measurement (`bench_job.py`), glTF clip/scale-track stats, and limit checks,
//! matching `foundry/bench/measure.py`.

use std::fs;
use std::path::Path;
use std::time::Duration;

use foundry_core::glb::read_glb_json;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::BenchError;
use super::suite::Limits;
use crate::blender;

pub const VIEWS: &[&str] = &["front", "threeq", "side", "back", "posed", "clay_threeq"];
pub const DEFAULT_MEASURE_TIMEOUT: Duration = Duration::from_secs(600);

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LimitCheck {
    pub check: String,
    pub ok: bool,
    pub value: Value,
    pub limit: Value,
}

/// Render neutral views via embedded `bench_job.py` and enrich `stats.json` with glTF clip
/// and scale-track counts from `foundry_core::glb::read_glb_json`.
pub fn measure(
    blender_bin: &Path,
    glb: &Path,
    out_dir: &Path,
    timeout: Duration,
) -> Result<Value, BenchError> {
    fs::create_dir_all(out_dir).map_err(|source| BenchError::Io {
        path: out_dir.to_path_buf(),
        source,
    })?;
    let glb_str = glb.to_string_lossy();
    let out_str = out_dir.to_string_lossy();
    let proc = blender::run_embedded(blender_bin, "bench_job.py", &[&glb_str, &out_str], timeout)?;
    let stats_path = out_dir.join("stats.json");
    if proc.timed_out || proc.status != 0 || !stats_path.is_file() {
        let lines: Vec<&str> = proc.stdout.trim().lines().collect();
        let tail = lines[lines.len().saturating_sub(4)..].join(" | ");
        return Err(BenchError::Runtime(format!(
            "could not measure {}: {tail}",
            glb.display()
        )));
    }

    let raw_stats = fs::read_to_string(&stats_path).map_err(|source| BenchError::Io {
        path: stats_path.clone(),
        source,
    })?;
    let mut stats: Value = serde_json::from_str(&raw_stats).map_err(|source| BenchError::Json {
        path: stats_path.clone(),
        source,
    })?;

    enrich_glb_anim_stats(glb, &mut stats);

    let pretty = serde_json::to_string_pretty(&stats).map_err(|source| BenchError::Json {
        path: stats_path.clone(),
        source,
    })?;
    fs::write(&stats_path, pretty).map_err(|source| BenchError::Io {
        path: stats_path,
        source,
    })?;

    Ok(stats)
}

pub(crate) fn enrich_glb_anim_stats(glb: &Path, stats: &mut Value) {
    let Some(obj) = stats.as_object_mut() else {
        return;
    };
    let parsed = fs::read(glb)
        .ok()
        .and_then(|bytes| read_glb_json(&bytes).ok());
    if let Some(gltf) = parsed {
        let anims = gltf
            .get("animations")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let clip_names: Vec<String> = anims
            .iter()
            .enumerate()
            .map(|(i, a)| {
                a.get("name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("clip_{i}"))
            })
            .collect();
        let scale_tracks: usize = anims
            .iter()
            .flat_map(|a| {
                a.get("channels")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
            })
            .filter(|ch| {
                ch.get("target")
                    .and_then(|t| t.get("path"))
                    .and_then(Value::as_str)
                    == Some("scale")
            })
            .count();
        obj.insert("clips".to_string(), json!(anims.len()));
        obj.insert("clip_names".to_string(), json!(clip_names));
        obj.insert("scale_tracks".to_string(), json!(scale_tracks));
    } else {
        obj.entry("clips").or_insert_with(|| json!(0));
        obj.entry("clip_names").or_insert_with(|| json!([]));
        obj.entry("scale_tracks").or_insert_with(|| json!(0));
    }
}

/// Evaluate all limits set by the case against measured `stats`.
pub fn check_limits(stats: &Value, limits: &Limits) -> Vec<LimitCheck> {
    let mut res = Vec::new();
    let mut add = |check: &str, ok: bool, value: Value, limit: Value| {
        res.push(LimitCheck {
            check: check.to_string(),
            ok,
            value,
            limit,
        });
    };

    if let Some(max_tris) = limits.max_tris {
        let tris = stats.get("tris").and_then(Value::as_u64).unwrap_or(0);
        add("max_tris", tris <= max_tris, json!(tris), json!(max_tris));
    }
    if let Some(min_h) = limits.min_height {
        let h = stats.get("height_m").and_then(Value::as_f64).unwrap_or(0.0);
        add("min_height", h >= min_h, json!(h), json!(min_h));
    }
    if let Some(max_h) = limits.max_height {
        let h = stats.get("height_m").and_then(Value::as_f64).unwrap_or(0.0);
        add("max_height", h <= max_h, json!(h), json!(max_h));
    }
    if limits.skinned == Some(true) {
        let share = stats
            .get("skinned_vert_share")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let armatures = stats.get("armatures").and_then(Value::as_u64).unwrap_or(0);
        let deforming_bones = stats
            .get("deforming_bones")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let bone_parented = stats
            .get("bone_parented_meshes")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let ok = armatures >= 1 && deforming_bones >= 1 && (share >= 0.5 || bone_parented >= 1);
        add(
            "skinned",
            ok,
            json!(share),
            json!(">= 0.5 weighted, bones deform"),
        );
    }
    if let Some(min_bones) = limits.min_bones {
        let bones = stats
            .get("deforming_bones")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        add(
            "min_bones",
            bones >= min_bones,
            json!(bones),
            json!(min_bones),
        );
    }
    if let Some(min_clips) = limits.min_clips {
        let clips = stats.get("clips").and_then(Value::as_u64).unwrap_or(0);
        add(
            "min_clips",
            clips >= min_clips,
            json!(clips),
            json!(min_clips),
        );
    }
    if limits.no_scale_tracks == Some(true) {
        let sc = stats
            .get("scale_tracks")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        add("no_scale_tracks", sc == 0, json!(sc), json!(0));
    }

    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn limits_check_tris_height_skinning_clips_and_scale_tracks() {
        let stats = json!({
            "tris": 800,
            "height_m": 1.84,
            "armatures": 1,
            "deforming_bones": 20,
            "skinned_vert_share": 0.97,
            "bone_parented_meshes": 0,
            "clips": 2,
            "scale_tracks": 0
        });
        let limits = Limits {
            max_tris: Some(1000),
            min_height: Some(1.6),
            max_height: Some(2.1),
            skinned: Some(true),
            min_bones: Some(15),
            min_clips: Some(1),
            no_scale_tracks: Some(true),
        };
        assert!(check_limits(&stats, &limits).iter().all(|c| c.ok));

        let mut bad_stats = stats.clone();
        bad_stats["tris"] = json!(2000);
        bad_stats["deforming_bones"] = json!(0);
        bad_stats["clips"] = json!(0);
        bad_stats["scale_tracks"] = json!(3);
        let failed: BTreeSet<String> = check_limits(&bad_stats, &limits)
            .into_iter()
            .filter(|c| !c.ok)
            .map(|c| c.check)
            .collect();
        assert_eq!(
            failed,
            BTreeSet::from([
                "max_tris".into(),
                "skinned".into(),
                "min_bones".into(),
                "min_clips".into(),
                "no_scale_tracks".into(),
            ])
        );

        assert!(check_limits(&stats, &Limits::default()).is_empty());
    }

    #[test]
    fn enrich_glb_anim_stats_reads_clips_and_scale_tracks() {
        let tmp =
            std::env::temp_dir().join(format!("foundry_bench_measure_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let glb_path = tmp.join("anim.glb");

        let gltf = json!({
            "asset": {"version": "2.0"},
            "animations": [
                {
                    "name": "Walk",
                    "channels": [
                        {"sampler": 0, "target": {"node": 0, "path": "rotation"}},
                        {"sampler": 1, "target": {"node": 0, "path": "scale"}}
                    ]
                },
                {
                    "channels": [
                        {"sampler": 0, "target": {"node": 1, "path": "translation"}}
                    ]
                }
            ]
        });
        let mut json_bytes = serde_json::to_vec(&gltf).unwrap();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }
        let total_len = (12 + 8 + json_bytes.len()) as u32;
        let mut glb_bytes = Vec::with_capacity(total_len as usize);
        glb_bytes.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
        glb_bytes.extend_from_slice(&2u32.to_le_bytes());
        glb_bytes.extend_from_slice(&total_len.to_le_bytes());
        glb_bytes.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb_bytes.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        glb_bytes.extend_from_slice(&json_bytes);
        fs::write(&glb_path, glb_bytes).unwrap();

        let mut stats = json!({"tris": 100});
        enrich_glb_anim_stats(&glb_path, &mut stats);
        assert_eq!(stats["clips"], 2);
        assert_eq!(stats["clip_names"], json!(["Walk", "clip_1"]));
        assert_eq!(stats["scale_tracks"], 1);

        let _ = fs::remove_dir_all(&tmp);
    }
}
