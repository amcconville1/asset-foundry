//! Animation baking orchestration, GLB channel cleanup, QA evaluation,
//! contact-sheet composition, and rig/animation compatibility checking,
//! matching `foundry/anim/baker.py` and `foundry/anim/check.py`.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

use foundry_core::anim::{
    self, AnimCheckSummary, AnimCompatibilityReport, AnimError, ValidatedAnimSpec,
    check_anim_compatibility_with_labels, evaluate_clip_qa_value, validate_anim_spec,
};
use foundry_core::glb::{GlbError, strip_glb_animation_channels};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use thiserror::Error;

use crate::blender::{self, BlenderError, BlenderOutput};
use crate::profile::Profile;
use crate::sheet::{self, SheetError};

pub const DEFAULT_ANIM_TIMEOUT: Duration = Duration::from_secs(600);
pub const ANIM_SHEET_CELL_PX: u32 = 240;

#[derive(Debug, Error)]
pub enum AnimRunError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON error{}: {source}", path.as_ref().map(|p| format!(" in {}", p.display())).unwrap_or_default())]
    Json {
        path: Option<PathBuf>,
        #[source]
        source: serde_json::Error,
    },
    #[error(transparent)]
    Anim(#[from] AnimError),
    #[error(transparent)]
    Glb(#[from] GlbError),
    #[error(transparent)]
    Blender(#[from] BlenderError),
    #[error(transparent)]
    Sheet(#[from] SheetError),
    #[error("{0}")]
    NotFound(String),
    #[error("{0}")]
    Runtime(String),
}

#[derive(Debug, Clone)]
pub struct AnimBakeOptions {
    pub render: bool,
    pub export_only: bool,
    pub frames_per_strip: usize,
    pub render_size: usize,
    pub views: Vec<String>,
    pub still_frame: Option<usize>,
    pub still_size: usize,
    pub clips: Vec<String>,
    pub blender: Option<PathBuf>,
    pub timeout: Duration,
}

impl Default for AnimBakeOptions {
    fn default() -> Self {
        Self {
            render: true,
            export_only: false,
            frames_per_strip: 6,
            render_size: 320,
            views: vec!["3/4".to_string()],
            still_frame: None,
            still_size: 1024,
            clips: Vec::new(),
            blender: None,
            timeout: DEFAULT_ANIM_TIMEOUT,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimReport {
    pub ok: bool,
    pub name: String,
    pub fps: usize,
    pub rig: String,
    pub seconds: f64,
    pub clips: Vec<Value>,
    pub files: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sheet: Option<String>,
}

/// Pure-Rust validation, expansion, and summary of an animation spec (no Blender).
pub fn check_anim(
    raw_spec: &Value,
    base_dir: Option<&Path>,
    rig_override: Option<&str>,
    clip_filter: &[String],
) -> Result<AnimCheckSummary, AnimRunError> {
    let mut summary =
        anim::check_anim_spec(raw_spec, base_dir, rig_override, |p| Path::new(p).is_file())?;
    if !clip_filter.is_empty() {
        let available: Vec<String> = summary.clips.iter().map(|c| c.name.clone()).collect();
        for req in clip_filter {
            if !available.iter().any(|n| n == req) {
                return Err(AnimError::Validation(format!(
                    "unknown clip {req:?}; available: {available:?}"
                ))
                .into());
            }
        }
        let wanted: BTreeSet<&str> = clip_filter.iter().map(String::as_str).collect();
        summary.clips.retain(|c| wanted.contains(c.name.as_str()));
    }
    Ok(summary)
}

/// Bake all (or selected) clips in `raw_spec` onto the rig in Blender, strip redundant GLB
/// animation channels, evaluate motion QA, write `events.json` + `anim_report.json`, and
/// optionally compose `anim_sheet.png` + `strips/<clip>.png`.
pub fn bake_anim(
    raw_spec: &Value,
    out_dir: &Path,
    profile: Option<&Profile>,
    base_dir: Option<&Path>,
    rig_override: Option<&str>,
    opts: &AnimBakeOptions,
) -> Result<AnimReport, AnimRunError> {
    let exe = resolve_blender_exe(opts.blender.as_deref(), profile)?;
    bake_anim_with_runner(
        raw_spec,
        out_dir,
        base_dir,
        rig_override,
        opts,
        |script, job_path, timeout| {
            let jp = job_path.to_string_lossy();
            blender::run_embedded(&exe, script, &[&jp], timeout)
        },
    )
}

/// Bake animation clips using an injected Blender runner (for unit tests/mocking).
pub fn bake_anim_with_runner<F>(
    raw_spec: &Value,
    out_dir: &Path,
    base_dir: Option<&Path>,
    rig_override: Option<&str>,
    opts: &AnimBakeOptions,
    mut run_blender: F,
) -> Result<AnimReport, AnimRunError>
where
    F: FnMut(&str, &Path, Duration) -> Result<BlenderOutput, BlenderError>,
{
    let t0 = Instant::now();
    let mut validated = validate_anim_spec(raw_spec, base_dir, rig_override)?;
    filter_validated_clips(&mut validated, &opts.clips)?;

    if !Path::new(&validated.rig).is_file() {
        return Err(AnimRunError::NotFound(format!(
            "rig not found: {}",
            validated.rig
        )));
    }

    fs::create_dir_all(out_dir).map_err(|source| AnimRunError::Io {
        path: out_dir.to_path_buf(),
        source,
    })?;
    let out_dir_abs = resolve_abs(out_dir);
    let effective_render = opts.render && !opts.export_only;
    let views: Vec<String> = if opts.views.is_empty() {
        vec!["3/4".to_string()]
    } else {
        let cleaned: Vec<String> = opts
            .views
            .iter()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .collect();
        if cleaned.is_empty() {
            vec!["3/4".to_string()]
        } else {
            cleaned
        }
    };

    let mut job_obj = match validated.to_value() {
        Value::Object(map) => map,
        _ => unreachable!("ValidatedAnimSpec always serializes to a JSON object"),
    };
    job_obj.insert("out_dir".into(), json!(out_dir_abs.to_string_lossy()));
    job_obj.insert("render".into(), json!(effective_render));
    job_obj.insert(
        "frames_per_strip".into(),
        json!(opts.frames_per_strip.max(2)),
    );
    job_obj.insert("render_size".into(), json!(opts.render_size.max(128)));
    job_obj.insert("views".into(), json!(views));
    job_obj.insert("still_frame".into(), json!(opts.still_frame));
    job_obj.insert("still_size".into(), json!(opts.still_size.max(256)));

    let job_path = out_dir.join("anim_job.json");
    write_json_pretty(&job_path, &Value::Object(job_obj))?;

    let proc_out = run_blender("anim_job.py", &job_path, opts.timeout)?;
    let res = read_blender_result(out_dir, &proc_out, "anim job")?;

    // Prune constant scale & non-root/pelvis translation channels re-emitted by Blender's glTF sampler
    let anim_glb_path = out_dir.join("animations.glb");
    let keep_all = validated.clips.iter().any(|c| {
        c.get("keep_all_locations")
            .and_then(Value::as_bool)
            .unwrap_or(false)
    });
    if anim_glb_path.is_file() && !keep_all {
        match fs::read(&anim_glb_path) {
            Ok(glb_bytes) => match strip_glb_animation_channels(&glb_bytes, false, None) {
                Ok((stripped, removed)) if removed > 0 => {
                    if let Err(e) = fs::write(&anim_glb_path, stripped) {
                        eprintln!(
                            "[foundry] warning: failed to write pruned {}: {e}",
                            anim_glb_path.display()
                        );
                    }
                }
                Ok(_) => {}
                Err(e) => {
                    eprintln!(
                        "[foundry] warning: skipping channel pruning for {} ({e}); keeping unpruned file",
                        anim_glb_path.display()
                    );
                }
            },
            Err(e) => {
                eprintln!(
                    "[foundry] warning: could not read {} for channel pruning ({e}); keeping unpruned file",
                    anim_glb_path.display()
                );
            }
        }
    }

    // Attach normalized events & pure-Rust QA metrics to clip reports, and write events.json
    let mut events_by_name: BTreeMap<String, Value> = BTreeMap::new();
    let mut spec_by_name: BTreeMap<String, &Value> = BTreeMap::new();
    for clip_val in &validated.clips {
        if let Some(cname) = clip_val.get("name").and_then(Value::as_str) {
            events_by_name.insert(
                cname.to_string(),
                clip_val.get("events").cloned().unwrap_or_else(|| json!([])),
            );
            spec_by_name.insert(cname.to_string(), clip_val);
        }
    }

    let raw_clips = res
        .get("clips")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut clips_out: Vec<Value> = Vec::with_capacity(raw_clips.len());
    for mut clip_val in raw_clips {
        if let Some(obj) = clip_val.as_object_mut() {
            let cname = obj
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let ev = events_by_name
                .get(&cname)
                .cloned()
                .unwrap_or_else(|| json!([]));
            obj.insert("events".into(), ev);

            if let Some(qa_samples) = obj.remove("qa_samples")
                && !qa_samples.is_null()
            {
                let loop_clip = obj.get("loop").and_then(Value::as_bool).unwrap_or(false);
                let in_place_cycle = spec_by_name.get(&cname).is_some_and(|cs| {
                    cs.get("kind").and_then(Value::as_str) == Some("cycle")
                        && cs
                            .get("root_motion")
                            .and_then(Value::as_str)
                            .unwrap_or("in_place")
                            == "in_place"
                });
                let qa_report = evaluate_clip_qa_value(&qa_samples, loop_clip, in_place_cycle)?;
                let qa_val = serde_json::to_value(qa_report)
                    .map_err(|source| AnimRunError::Json { path: None, source })?;
                obj.insert("qa".into(), qa_val);
            }
        }
        clips_out.push(clip_val);
    }

    let mut events_clips = Map::new();
    for crep in &clips_out {
        if let Some(cname) = crep.get("name").and_then(Value::as_str) {
            events_clips.insert(
                cname.to_string(),
                crep.get("events").cloned().unwrap_or_else(|| json!([])),
            );
        }
    }
    let events_manifest = json!({
        "name": validated.name,
        "fps": validated.fps,
        "clips": events_clips,
    });
    write_json_pretty(&out_dir.join("events.json"), &events_manifest)?;

    let mut files_out = extract_string_list(res.get("files"));
    if !files_out.iter().any(|f| f == "events.json") {
        files_out.push("events.json".to_string());
    }

    let mut report = AnimReport {
        ok: true,
        name: validated.name,
        fps: validated.fps,
        rig: validated.rig,
        seconds: round2(t0.elapsed().as_secs_f64()),
        clips: clips_out,
        files: files_out,
        sheet: None,
    };

    if effective_render {
        let report_val = serde_json::to_value(&report)
            .map_err(|source| AnimRunError::Json { path: None, source })?;
        if let Some(sheet_p) = sheet::compose_anim_sheet(out_dir, &report_val, ANIM_SHEET_CELL_PX)?
        {
            let sheet_name = sheet_p
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "anim_sheet.png".to_string());
            if !report.files.iter().any(|f| f == &sheet_name) {
                report.files.push(sheet_name.clone());
            }
            report.sheet = Some(sheet_name);
        }
    }

    write_json_pretty(&out_dir.join("anim_report.json"), &report)?;
    Ok(report)
}

/// Verify an exported `animations.glb` file against a target `rig.glb` file (no Blender).
pub fn check_anim_files(
    rig_glb: &Path,
    anim_glb: &Path,
    allowed_translation_bones: Option<&HashSet<String>>,
) -> Result<AnimCompatibilityReport, AnimRunError> {
    let rig_bytes = fs::read(rig_glb).map_err(|source| AnimRunError::Io {
        path: rig_glb.to_path_buf(),
        source,
    })?;
    let anim_bytes = fs::read(anim_glb).map_err(|source| AnimRunError::Io {
        path: anim_glb.to_path_buf(),
        source,
    })?;
    let rig_label = resolve_abs(rig_glb).to_string_lossy().into_owned();
    let anim_label = resolve_abs(anim_glb).to_string_lossy().into_owned();
    Ok(check_anim_compatibility_with_labels(
        &rig_bytes,
        &anim_bytes,
        &rig_label,
        &anim_label,
        allowed_translation_bones,
    )?)
}

fn filter_validated_clips(
    validated: &mut ValidatedAnimSpec,
    requested: &[String],
) -> Result<(), AnimRunError> {
    if requested.is_empty() {
        return Ok(());
    }
    let available: Vec<String> = validated
        .clips
        .iter()
        .filter_map(|c| c.get("name").and_then(Value::as_str).map(str::to_string))
        .collect();
    for req in requested {
        if !available.iter().any(|n| n == req) {
            return Err(AnimError::Validation(format!(
                "unknown clip {req:?}; available: {available:?}"
            ))
            .into());
        }
    }

    // Include transitive dependencies for any selected `compose` clip so `anim_job.py`
    // has `base` and `layers[*].clip` available in `actions_by_name`.
    let mut needed: BTreeSet<String> = requested.iter().cloned().collect();
    loop {
        let mut changed = false;
        for c in &validated.clips {
            let cname = c.get("name").and_then(Value::as_str).unwrap_or("");
            if !needed.contains(cname) {
                continue;
            }
            if c.get("kind").and_then(Value::as_str) == Some("compose") {
                if let Some(base) = c.get("base").and_then(Value::as_str)
                    && needed.insert(base.to_string())
                {
                    changed = true;
                }
                if let Some(layers) = c.get("layers").and_then(Value::as_array) {
                    for lyr in layers {
                        if let Some(lclip) = lyr.get("clip").and_then(Value::as_str)
                            && needed.insert(lclip.to_string())
                        {
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    validated.clips.retain(|c| {
        c.get("name")
            .and_then(Value::as_str)
            .is_some_and(|n| needed.contains(n))
    });
    Ok(())
}

fn resolve_blender_exe(
    override_path: Option<&Path>,
    profile: Option<&Profile>,
) -> Result<PathBuf, AnimRunError> {
    if let Some(p) = override_path {
        if p.exists() {
            return Ok(p.to_path_buf());
        }
        return Err(BlenderError::Missing.into());
    }
    Ok(blender::find(profile.and_then(|p| p.blender.as_deref()))?)
}

fn read_blender_result(
    out_dir: &Path,
    proc_out: &BlenderOutput,
    label: &str,
) -> Result<Value, AnimRunError> {
    let res_path = out_dir.join("result.json");
    if !res_path.is_file() {
        return Err(AnimRunError::Runtime(format!(
            "{label} failed (rc={}):\n{}",
            proc_out.status,
            tail_chars(&proc_out.stdout, 2000)
        )));
    }
    let txt = fs::read_to_string(&res_path).map_err(|source| AnimRunError::Io {
        path: res_path.clone(),
        source,
    })?;
    let res: Value = serde_json::from_str(&txt).map_err(|source| AnimRunError::Json {
        path: Some(res_path),
        source,
    })?;
    if res.get("ok").and_then(Value::as_bool) != Some(true) {
        let msg = res
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or_else(|| tail_chars(&proc_out.stdout, 2000));
        return Err(AnimRunError::Runtime(format!("{label} error:\n{msg}")));
    }
    Ok(res)
}

fn extract_string_list(val: Option<&Value>) -> Vec<String> {
    val.and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

use crate::util::tail_chars;

fn write_json_pretty<T: Serialize>(path: &Path, value: &T) -> Result<(), AnimRunError> {
    crate::util::write_json_pretty(path, value).map_err(|source| AnimRunError::Io {
        path: path.to_path_buf(),
        source,
    })
}

fn round2(v: f64) -> f64 {
    if !v.is_finite() {
        return v;
    }
    let parsed: f64 = format!("{v:.2}").parse().unwrap_or(0.0);
    if parsed == 0.0 { 0.0 } else { parsed }
}

fn resolve_abs(p: &Path) -> PathBuf {
    let abs = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(p)
    };
    let norm = normalize_path(&abs);
    if let Ok(canon) = fs::canonicalize(&norm) {
        strip_windows_verbatim(canon)
    } else {
        norm
    }
}

fn normalize_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push("..");
                }
            }
            Component::Normal(c) => out.push(c),
        }
    }
    out
}

fn strip_windows_verbatim(p: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        let s = p.to_string_lossy();
        if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use foundry_core::glb::{GLB_MAGIC, GLB_VERSION, JSON_CHUNK_TYPE};
    use image::{Rgb, RgbImage};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn temp_dir(tag: &str) -> PathBuf {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("foundry_anim_run_{tag}_{}_{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_rgb_png(path: &Path, w: u32, h: u32, color: [u8; 3]) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        RgbImage::from_pixel(w, h, Rgb(color)).save(path).unwrap();
    }

    fn make_glb_bytes(doc: &Value) -> Vec<u8> {
        let mut json_bytes = serde_json::to_vec(doc).unwrap();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }
        let total_len = (12 + 8 + json_bytes.len()) as u32;
        let mut out = Vec::with_capacity(total_len as usize);
        out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        out.extend_from_slice(&GLB_VERSION.to_le_bytes());
        out.extend_from_slice(&total_len.to_le_bytes());
        out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&JSON_CHUNK_TYPE.to_le_bytes());
        out.extend_from_slice(&json_bytes);
        out
    }

    #[test]
    fn check_anim_validates_example_and_filters_clips() {
        let ex_raw: Value = serde_json::from_str(include_str!("../../../examples/anim_basic.json"))
            .expect("examples/anim_basic.json parses");
        let summary = check_anim(&ex_raw, Some(Path::new("examples")), None, &[]).unwrap();
        assert!(summary.ok);
        assert_eq!(summary.name, "basic_moves");
        assert_eq!(summary.clips.len(), 2);

        let filtered = check_anim(
            &ex_raw,
            Some(Path::new("examples")),
            None,
            &["Walk_Loop".to_string()],
        )
        .unwrap();
        assert_eq!(filtered.clips.len(), 1);
        assert_eq!(filtered.clips[0].name, "Walk_Loop");

        let err = check_anim(
            &ex_raw,
            Some(Path::new("examples")),
            None,
            &["NoSuchClip".to_string()],
        )
        .unwrap_err();
        assert!(err.to_string().contains("unknown clip"));
    }

    #[test]
    fn bake_anim_forwards_props_and_armor_strips_glb_evaluates_qa_and_composes_sheets() {
        let dir = temp_dir("anim_mock");
        let rig_glb = dir.join("hero_rig.glb");
        fs::write(
            &rig_glb,
            make_glb_bytes(&json!({
                "asset": {"version": "2.0"},
                "nodes": [
                    {"name": "root"},
                    {"name": "pelvis"},
                    {"name": "spine_01"},
                    {"name": "hand_r"},
                    {"name": "socket_hand_r"}
                ],
                "skins": [{"joints": [0, 1, 2, 3]}]
            })),
        )
        .unwrap();

        let spec = json!({
            "name": "combat_pack",
            "rig": rig_glb.to_string_lossy(),
            "fps": 30,
            "props": [
                {
                    "path": "assets/sword.glb",
                    "bone": "socket_hand_r",
                    "offset": [0.01, 0.02, 0.03],
                    "rot_deg": [0.0, 90.0, 0.0],
                    "scale": 1.15
                }
            ],
            "armor": [
                "assets/helm.glb",
                {"path": "assets/cuirass.glb"}
            ],
            "clips": [
                {
                    "name": "Walk_Base",
                    "kind": "cycle",
                    "frames": 16,
                    "stride_length": 0.6,
                    "events": [{"frame": 8, "name": "footstep_r"}]
                },
                {
                    "name": "Tired_Layer",
                    "kind": "additive",
                    "frames": 16,
                    "spine_bend": 12.0
                },
                {
                    "name": "Walk_Tired",
                    "kind": "compose",
                    "base": "Walk_Base",
                    "frames": 16,
                    "loop": true,
                    "layers": [{"clip": "Tired_Layer", "mask": "upper_body", "weight": 0.75, "mode": "additive"}]
                }
            ]
        });

        let out_dir = dir.join("out");
        let opts = AnimBakeOptions {
            render: true,
            export_only: false,
            frames_per_strip: 3,
            render_size: 256,
            views: vec!["3/4".to_string(), "side".to_string()],
            still_frame: Some(4),
            still_size: 512,
            clips: Vec::new(),
            blender: None,
            timeout: Duration::from_secs(10),
        };

        let report = bake_anim_with_runner(
            &spec,
            &out_dir,
            Some(&dir),
            None,
            &opts,
            |script, job_path, _timeout| {
                assert_eq!(script, "anim_job.py");
                let job: Value =
                    serde_json::from_str(&fs::read_to_string(job_path).unwrap()).unwrap();

                // Verify props & armor forwarded verbatim (with paths resolved against base_dir)
                assert_eq!(job["props"].as_array().unwrap().len(), 1);
                assert_eq!(job["props"][0]["bone"], "socket_hand_r");
                assert_eq!(job["props"][0]["offset"], json!([0.01, 0.02, 0.03]));
                assert_eq!(job["props"][0]["rot_deg"], json!([0.0, 90.0, 0.0]));
                assert_eq!(job["props"][0]["scale"], json!(1.15));
                assert!(job["props"][0]["path"].as_str().unwrap().ends_with("sword.glb"));

                let armor = job["armor"].as_array().unwrap();
                assert_eq!(armor.len(), 2);
                assert!(armor[0].as_str().unwrap().ends_with("helm.glb"));
                assert!(armor[1].as_str().unwrap().ends_with("cuirass.glb"));

                assert_eq!(job["views"], json!(["3/4", "side"]));
                assert_eq!(job["frames_per_strip"], 3);
                assert_eq!(job["still_frame"], 4);
                assert!(job["clips"][0]["keys"].as_array().unwrap().len() >= 13);

                // Emit noisy animations.glb containing scale + non-pelvis translation channels
                let noisy_glb = make_glb_bytes(&json!({
                    "asset": {"version": "2.0"},
                    "nodes": [{"name": "root"}, {"name": "pelvis"}, {"name": "hand_r"}],
                    "animations": [{
                        "name": "Walk_Base",
                        "channels": [
                            {"sampler": 0, "target": {"node": 1, "path": "translation"}},
                            {"sampler": 0, "target": {"node": 1, "path": "scale"}},
                            {"sampler": 0, "target": {"node": 2, "path": "rotation"}},
                            {"sampler": 0, "target": {"node": 2, "path": "translation"}},
                            {"sampler": 0, "target": {"node": 2, "path": "scale"}}
                        ],
                        "samplers": [{"input": 0, "output": 0}]
                    }]
                }));
                fs::write(out_dir.join("animations.glb"), noisy_glb).unwrap();

                // Emit strip frames
                write_rgb_png(&out_dir.join("renders/Walk_Base_f00.png"), 64, 64, [70, 80, 90]);
                write_rgb_png(&out_dir.join("renders/Walk_Base_f01.png"), 64, 64, [80, 90, 100]);
                write_rgb_png(&out_dir.join("renders/Walk_Base_side_f00.png"), 64, 64, [90, 80, 70]);

                fs::write(
                    out_dir.join("result.json"),
                    json!({
                        "ok": true,
                        "files": ["animations.glb", "preview.glb"],
                        "clips": [{
                            "name": "Walk_Base",
                            "kind": "cycle",
                            "frames": 16,
                            "loop": true,
                            "duration_s": 0.533,
                            "contact_fraction": null,
                            "reach_warnings": [],
                            "qa_samples": {
                                "pelvis_pos": [[0.0, 0.0, 0.95], [0.0, 0.0, 0.93], [0.0, 0.0, 0.95]],
                                "foot_l_pos": [[0.1, 0.0, 0.01], [0.1, 0.0, 0.01], [0.1, 0.0, 0.01]],
                                "foot_r_pos": [[-0.1, 0.0, 0.01], [-0.1, 0.0, 0.01], [-0.1, 0.0, 0.01]],
                                "hand_r_pos": [[0.2, 0.1, 1.0], [0.2, 0.12, 1.0], [0.2, 0.1, 1.0]],
                                "min_z": [0.01, 0.01, 0.01],
                                "bone_quats": {"spine_01": [[1.0, 0.0, 0.0, 0.0], [0.996, 0.0, 0.0, 0.087], [1.0, 0.0, 0.0, 0.0]]}
                            },
                            "strip_frames": [
                                {"frame": 0, "time_s": 0.0, "file": "renders/Walk_Base_f00.png", "view": "3/4"},
                                {"frame": 8, "time_s": 0.267, "file": "renders/Walk_Base_f01.png", "view": "3/4"}
                            ],
                            "extra_views": {
                                "side": [
                                    {"frame": 0, "time_s": 0.0, "file": "renders/Walk_Base_side_f00.png", "view": "side"}
                                ]
                            }
                        }]
                    })
                    .to_string(),
                )
                .unwrap();

                Ok(BlenderOutput {
                    status: 0,
                    stdout: String::new(),
                    timed_out: false,
                })
            },
        )
        .unwrap();

        assert!(report.ok);
        assert_eq!(report.sheet.as_deref(), Some("anim_sheet.png"));
        assert!(out_dir.join("events.json").is_file());
        assert!(out_dir.join("anim_report.json").is_file());
        assert!(out_dir.join("anim_sheet.png").is_file());
        assert!(out_dir.join("strips/Walk_Base.png").is_file());

        // qa_samples popped and replaced with evaluated qa
        assert!(report.clips[0].get("qa_samples").is_none());
        assert_eq!(report.clips[0]["qa"]["qa_warnings"], json!([]));
        assert_eq!(report.clips[0]["events"][0]["name"], "footstep_r");

        // Verify stripped animations.glb passes check_anim_files with 0 warnings
        let compat = check_anim_files(&rig_glb, &out_dir.join("animations.glb"), None).unwrap();
        assert!(compat.ok);
        assert!(compat.errors.is_empty());
        assert!(compat.warnings.is_empty());
        assert_eq!(compat.clips[0].channels, 2);

        // Verify --clip filtering keeps compose dependencies + --export-only skips render
        let out_clip = dir.join("out_clip");
        let opts_clip = AnimBakeOptions {
            render: true,
            export_only: true,
            clips: vec!["Walk_Tired".to_string()],
            ..Default::default()
        };
        let mut baked_clip_names = Vec::new();
        bake_anim_with_runner(
            &spec,
            &out_clip,
            Some(&dir),
            None,
            &opts_clip,
            |_, jp, _| {
                let job: Value = serde_json::from_str(&fs::read_to_string(jp).unwrap()).unwrap();
                assert_eq!(job["render"], false);
                baked_clip_names = job["clips"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|c| c["name"].as_str().unwrap().to_string())
                    .collect();
                fs::write(
                    out_clip.join("result.json"),
                    json!({"ok": true, "clips": [], "files": []}).to_string(),
                )
                .unwrap();
                Ok(BlenderOutput {
                    status: 0,
                    stdout: String::new(),
                    timed_out: false,
                })
            },
        )
        .unwrap();
        assert_eq!(
            baked_clip_names,
            vec!["Walk_Base", "Tired_Layer", "Walk_Tired"]
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn check_anim_files_reports_missing_bones_scale_and_extra_translation() {
        let dir = temp_dir("anim_check");
        let rig_glb = dir.join("rig.glb");
        let anim_glb = dir.join("bad_anims.glb");

        fs::write(
            &rig_glb,
            make_glb_bytes(&json!({
                "asset": {"version": "2.0"},
                "nodes": [{"name": "root"}, {"name": "pelvis"}, {"name": "hand_r"}],
                "skins": [{"joints": [0, 1, 2]}]
            })),
        )
        .unwrap();
        fs::write(
            &anim_glb,
            make_glb_bytes(&json!({
                "asset": {"version": "2.0"},
                "nodes": [
                    {"name": "root"},
                    {"name": "pelvis"},
                    {"name": "hand_r"},
                    {"name": "ghost_bone"}
                ],
                "animations": [{
                    "name": "Broken",
                    "channels": [
                        {"sampler": 0, "target": {"node": 3, "path": "rotation"}},
                        {"sampler": 0, "target": {"node": 2, "path": "translation"}},
                        {"sampler": 0, "target": {"node": 1, "path": "scale"}}
                    ],
                    "samplers": [{"input": 0, "output": 0}]
                }]
            })),
        )
        .unwrap();

        let rep = check_anim_files(&rig_glb, &anim_glb, None).unwrap();
        assert!(!rep.ok);
        assert_eq!(rep.rig_bone_count, 3);
        assert!(rep.errors.iter().any(|e| e.contains("ghost_bone")));
        assert!(rep.warnings.iter().any(|w| w.contains("scale")));
        assert!(rep.warnings.iter().any(|w| w.contains("hand_r")));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn keep_all_locations_preserves_limb_translation_channels() {
        let dir = temp_dir("keep_all_loc");
        let rig_glb = dir.join("rig.glb");
        fs::write(
            &rig_glb,
            make_glb_bytes(&json!({
                "asset": {"version": "2.0"},
                "nodes": [{"name": "root"}, {"name": "pelvis"}, {"name": "hand_r"}],
                "skins": [{"joints": [0, 1, 2]}]
            })),
        )
        .unwrap();

        let spec = json!({
            "name": "keep_loc_pack",
            "rig": rig_glb.to_string_lossy(),
            "clips": [{
                "name": "KeepLoc",
                "kind": "poses",
                "frames": 6,
                "keep_all_locations": true,
                "keys": [{"f": 0}, {"f": 6}]
            }]
        });
        let out_dir = dir.join("out");
        let opts = AnimBakeOptions {
            render: false,
            ..Default::default()
        };
        bake_anim_with_runner(&spec, &out_dir, None, None, &opts, |_, _, _| {
            let glb = make_glb_bytes(&json!({
                "asset": {"version": "2.0"},
                "nodes": [{"name": "root"}, {"name": "pelvis"}, {"name": "hand_r"}],
                "animations": [{
                    "name": "KeepLoc",
                    "channels": [
                        {"sampler": 0, "target": {"node": 2, "path": "translation"}}
                    ],
                    "samplers": [{"input": 0, "output": 0}]
                }]
            }));
            fs::write(out_dir.join("animations.glb"), glb).unwrap();
            fs::write(
                out_dir.join("result.json"),
                json!({"ok": true, "clips": [{"name": "KeepLoc"}], "files": ["animations.glb"]})
                    .to_string(),
            )
            .unwrap();
            Ok(BlenderOutput {
                status: 0,
                stdout: String::new(),
                timed_out: false,
            })
        })
        .unwrap();

        let compat = check_anim_files(&rig_glb, &out_dir.join("animations.glb"), None).unwrap();
        assert_eq!(compat.clips[0].channels, 1);
        assert_eq!(compat.clips[0].extra_translation_bones, vec!["hand_r"]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mock_blender_executable_runs_bake_anim_end_to_end() {
        let dir = temp_dir("anim_mock_exe");
        let rig_glb = dir.join("rig.glb");
        fs::write(
            &rig_glb,
            make_glb_bytes(&json!({
                "asset": {"version": "2.0"},
                "nodes": [{"name": "root"}, {"name": "pelvis"}],
                "skins": [{"joints": [0, 1]}]
            })),
        )
        .unwrap();

        let out_dir = dir.join("out");

        #[cfg(windows)]
        let mock_exe = {
            let p = dir.join("mock_blender.cmd");
            let script = "@echo off\r\nsetlocal\r\nfor %%A in (%*) do set LAST=%%~A\r\npython -c \"import json,pathlib,struct,sys; j=json.loads(pathlib.Path(sys.argv[1]).read_text()); out=pathlib.Path(j['out_dir']); body=json.dumps({'asset':{'version':'2.0'},'nodes':[{'name':'pelvis'}],'animations':[{'name':'Idle','channels':[{'sampler':0,'target':{'node':0,'path':'rotation'}}],'samplers':[{}]}]}).encode(); body+=b' '*((-len(body))&3); hdr=struct.pack('<III',0x46546C67,2,20+len(body))+struct.pack('<II',len(body),0x4E4F534A); (out/'animations.glb').write_bytes(hdr+body); (out/'result.json').write_text(json.dumps({'ok':True,'clips':[{'name':'Idle','kind':'additive','frames':8,'loop':True}],'files':['animations.glb']}))\" \"%LAST%\"\r\n";
            fs::write(&p, script).unwrap();
            p
        };
        #[cfg(not(windows))]
        let mock_exe = {
            use std::os::unix::fs::PermissionsExt;
            let p = dir.join("mock_blender.sh");
            let script = "#!/bin/sh\nfor LAST in \"$@\"; do :; done\npython3 -c \"import json,pathlib,struct,sys; j=json.loads(pathlib.Path(sys.argv[1]).read_text()); out=pathlib.Path(j['out_dir']); body=json.dumps({'asset':{'version':'2.0'},'nodes':[{'name':'pelvis'}],'animations':[{'name':'Idle','channels':[{'sampler':0,'target':{'node':0,'path':'rotation'}}],'samplers':[{}]}]}).encode(); body+=b' '*((4-len(body)%4)%4); hdr=struct.pack('<III',0x46546C67,2,20+len(body))+struct.pack('<II',len(body),0x4E4F534A); (out/'animations.glb').write_bytes(hdr+body); (out/'result.json').write_text(json.dumps({'ok':True,'clips':[{'name':'Idle','kind':'additive','frames':8,'loop':True}],'files':['animations.glb']}))\" \"$LAST\"\n";
            fs::write(&p, script).unwrap();
            let mut perms = fs::metadata(&p).unwrap().permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&p, perms).unwrap();
            p
        };

        let spec = json!({
            "name": "cli_anim",
            "rig": rig_glb.to_string_lossy(),
            "clips": [{"name": "Idle", "kind": "additive", "frames": 8}]
        });
        let opts = AnimBakeOptions {
            render: false,
            blender: Some(mock_exe),
            timeout: Duration::from_secs(30),
            ..Default::default()
        };
        let rep = bake_anim(&spec, &out_dir, None, None, None, &opts).unwrap();
        assert!(rep.ok);
        assert!(out_dir.join("animations.glb").is_file());
        assert!(out_dir.join("events.json").is_file());
        assert!(out_dir.join("anim_report.json").is_file());

        let compat = check_anim_files(&rig_glb, &out_dir.join("animations.glb"), None).unwrap();
        assert!(compat.ok);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bake_anim_keeps_unprunable_glb_with_warning_instead_of_failing() {
        let dir = temp_dir("anim_trailing_glb");
        let rig_glb = dir.join("rig.glb");
        fs::write(
            &rig_glb,
            make_glb_bytes(&json!({
                "asset": {"version": "2.0"},
                "nodes": [{"name": "root"}, {"name": "pelvis"}],
                "skins": [{"joints": [0, 1]}]
            })),
        )
        .unwrap();
        let out_dir = dir.join("out");
        let spec = json!({
            "name": "padded_anim",
            "rig": rig_glb.to_string_lossy(),
            "clips": [{"name": "Idle", "kind": "additive", "frames": 8}]
        });

        // Emit a GLB with trailing bytes so parse_glb_json_chunk returns Err
        let mut padded_glb = make_glb_bytes(&json!({
            "asset": {"version": "2.0"},
            "nodes": [{"name": "pelvis"}],
            "animations": [{"name": "Idle", "channels": [], "samplers": []}]
        }));
        padded_glb.extend_from_slice(&[0u8; 8]);
        let expected_glb = padded_glb.clone();

        let opts = AnimBakeOptions {
            render: false,
            ..Default::default()
        };
        let rep = bake_anim_with_runner(&spec, &out_dir, None, None, &opts, |_, job_path, _| {
            let job: Value = serde_json::from_str(&fs::read_to_string(job_path).unwrap()).unwrap();
            let odir = PathBuf::from(job["out_dir"].as_str().unwrap());
            fs::write(odir.join("animations.glb"), &padded_glb).unwrap();
            fs::write(
                odir.join("result.json"),
                serde_json::to_string(&json!({
                    "ok": true,
                    "clips": [{"name": "Idle", "kind": "additive", "frames": 8, "loop": true}],
                    "files": ["animations.glb"]
                }))
                .unwrap(),
            )
            .unwrap();
            Ok(BlenderOutput {
                status: 0,
                stdout: String::new(),
                timed_out: false,
            })
        })
        .unwrap();

        assert!(rep.ok);
        assert_eq!(
            fs::read(out_dir.join("animations.glb")).unwrap(),
            expected_glb
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
