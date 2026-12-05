//! Declarative character assembler (`foundry assemble manifest.json --out dir`),
//! matching `foundry/assemble.py` and `foundry/blender_side/assemble_job.py`.
//!
//! Combines one `foundry rig` `.glb` (armature + optional base body mesh) with any number of
//! `.glb` or `.json` recipe attachments. Recipe attachments are built in parallel via a bounded
//! `std::thread::scope` pool (`profile.parallel`) calling `crate::build::build` with
//! `export_only = true` (hitting the native GLB fast-path when unbaked), then `assemble_job.py`
//! runs inside Blender to bind, snap, deduplicate materials, rename bones, and export a unified
//! skinned `model.glb` with optional `turnaround.png` and `mockup.png` sheets.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use foundry_core::recipe;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

use crate::blender::{self, BlenderError, BlenderOutput};
use crate::build::{self, BuildError, BuildOptions};
use crate::profile::Profile;
use crate::sheet::{self, SheetError};

pub const MANIFEST_KEYS: &[&str] = &[
    "attachments",
    "bone_map",
    "keep_body",
    "name",
    "render_size",
    "rig",
];

pub const ATTACHMENT_KEYS: &[&str] = &[
    "bone",
    "exclude_bones",
    "from_socket",
    "id",
    "mesh",
    "mirror_bone",
    "offset",
    "recipe",
    "rotate",
    "scale",
    "skin_mode",
    "smooth_angle",
    "snap_socket",
    "transfer_bones",
];

pub const SKIN_MODES: &[&str] = &["bone", "transfer"];

#[derive(Debug, Error)]
pub enum AssembleError {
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
    #[error("{0}")]
    Validation(String),
    #[error("{0}")]
    NotFound(String),
    #[error(transparent)]
    Build(#[from] BuildError),
    #[error(transparent)]
    Blender(#[from] BlenderError),
    #[error(transparent)]
    Sheet(#[from] SheetError),
    #[error("{0}")]
    Runtime(String),
}

#[derive(Debug, Clone)]
pub struct AssembleOptions {
    pub render: bool,
    pub export_only: bool,
    pub blender: Option<PathBuf>,
    pub timeout: Duration,
}

impl Default for AssembleOptions {
    fn default() -> Self {
        Self {
            render: true,
            export_only: false,
            blender: None,
            timeout: blender::DEFAULT_TIMEOUT,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidatedAttachment {
    pub id: String,
    pub mesh: Option<String>,
    pub recipe: Option<String>,
    pub skin_mode: String,
    pub bone: Option<String>,
    pub mirror_bone: Option<String>,
    pub exclude_bones: Vec<String>,
    pub transfer_bones: Vec<String>,
    pub offset: [f64; 3],
    pub rotate: [f64; 3],
    pub scale: f64,
    pub snap_socket: Option<String>,
    pub from_socket: Option<String>,
    pub smooth_angle: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidatedManifest {
    pub name: String,
    pub rig: String,
    pub keep_body: bool,
    pub render_size: u32,
    pub bone_map: BTreeMap<String, String>,
    pub attachments: Vec<ValidatedAttachment>,
}

#[derive(Debug, Clone, Serialize)]
struct AssembleJob<'a> {
    name: &'a str,
    rig: &'a str,
    keep_body: bool,
    render_size: u32,
    bone_map: &'a BTreeMap<String, String>,
    attachments: &'a [ValidatedAttachment],
    out_dir: String,
    render: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssembleReport {
    pub ok: bool,
    pub status: String,
    pub name: String,
    pub seconds: f64,
    pub tris: usize,
    pub verts: usize,
    pub bones: usize,
    pub meshes: usize,
    pub unweighted_verts: usize,
    pub height_m: f64,
    pub min_z: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds: Option<Value>,
    #[serde(default)]
    pub errors: Vec<String>,
    pub files: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sheet: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mockup: Option<String>,
}

/// Load a JSON assemble manifest from `path` (stripping optional UTF-8 BOM).
pub fn load_manifest(path: &Path) -> Result<Value, AssembleError> {
    let raw = fs::read_to_string(path).map_err(|source| AssembleError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let clean = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
    serde_json::from_str(clean).map_err(|source| AssembleError::Json {
        path: Some(path.to_path_buf()),
        source,
    })
}

/// Validate and normalize an assemble manifest, resolving relative paths against `base_dir`.
pub fn validate_manifest(
    raw: &Value,
    base_dir: Option<&Path>,
) -> Result<ValidatedManifest, AssembleError> {
    let obj = raw.as_object().ok_or_else(|| {
        AssembleError::Validation("assemble manifest must be a JSON object".into())
    })?;

    let allowed_top: BTreeSet<&str> = MANIFEST_KEYS.iter().copied().collect();
    let mut bad_top: Vec<&str> = obj
        .keys()
        .map(String::as_str)
        .filter(|k| !allowed_top.contains(k))
        .collect();
    bad_top.sort();
    if !bad_top.is_empty() {
        return Err(AssembleError::Validation(format!(
            "assemble manifest: unknown key(s) {bad_top:?}; allowed: {MANIFEST_KEYS:?}"
        )));
    }

    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            AssembleError::Validation("assemble manifest: missing non-empty 'name'".into())
        })?
        .to_string();

    let rig_raw = obj
        .get("rig")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| AssembleError::Validation("assemble manifest: missing 'rig' path".into()))?;

    let keep_body = match obj.get("keep_body") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(b)) => *b,
        Some(other) => {
            return Err(AssembleError::Validation(format!(
                "assemble manifest: 'keep_body' must be a boolean, got {other}"
            )));
        }
    };

    let render_size = match obj.get("render_size") {
        None | Some(Value::Null) => 640u32,
        Some(v) => {
            let n = parse_whole_i64(v).ok_or_else(|| {
                AssembleError::Validation(format!(
                    "assemble manifest: render_size must be an integer in [128, 2048] (got {v})"
                ))
            })?;
            if !(128..=2048).contains(&n) {
                return Err(AssembleError::Validation(format!(
                    "assemble manifest: render_size must be in [128, 2048] (got {n})"
                )));
            }
            n as u32
        }
    };

    let bone_map = match obj.get("bone_map") {
        None | Some(Value::Null) => BTreeMap::new(),
        Some(Value::Object(map)) => {
            let mut out = BTreeMap::new();
            for (k, v) in map {
                let kt = k.trim();
                let vt = v.as_str().map(str::trim).unwrap_or("");
                if kt.is_empty() || vt.is_empty() {
                    return Err(AssembleError::Validation(
                        "assemble manifest: 'bone_map' must be a dict of {old_bone: new_bone} strings"
                            .into(),
                    ));
                }
                out.insert(kt.to_string(), vt.to_string());
            }
            out
        }
        Some(_) => {
            return Err(AssembleError::Validation(
                "assemble manifest: 'bone_map' must be a dict of {old_bone: new_bone} strings"
                    .into(),
            ));
        }
    };

    let atts_raw = obj
        .get("attachments")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            AssembleError::Validation("assemble manifest: 'attachments' must be a list".into())
        })?;

    let allowed_att: BTreeSet<&str> = ATTACHMENT_KEYS.iter().copied().collect();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut attachments = Vec::with_capacity(atts_raw.len());

    for (i, att_val) in atts_raw.iter().enumerate() {
        let a = att_val.as_object().ok_or_else(|| {
            AssembleError::Validation(format!("attachments[{i}]: expected a JSON object"))
        })?;

        let mut bad_att: Vec<&str> = a
            .keys()
            .map(String::as_str)
            .filter(|k| !allowed_att.contains(k))
            .collect();
        bad_att.sort();
        if !bad_att.is_empty() {
            return Err(AssembleError::Validation(format!(
                "attachments[{i}]: unknown key(s) {bad_att:?}; allowed: {ATTACHMENT_KEYS:?}"
            )));
        }

        let aid = match a.get("id") {
            None | Some(Value::Null) => format!("part_{i}"),
            Some(Value::String(s)) => {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    format!("part_{i}")
                } else {
                    trimmed.to_string()
                }
            }
            Some(other) => {
                return Err(AssembleError::Validation(format!(
                    "attachments[{i}]: 'id' must be a string, got {other}"
                )));
            }
        };
        if !seen.insert(aid.clone()) {
            return Err(AssembleError::Validation(format!(
                "attachments[{i}]: duplicate id {aid:?}"
            )));
        }

        let mesh_raw = optional_str(a.get("mesh"), &format!("attachment {aid:?} 'mesh'"))?;
        let recipe_raw = optional_str(a.get("recipe"), &format!("attachment {aid:?} 'recipe'"))?;
        let has_mesh = mesh_raw.as_deref().is_some_and(|s| !s.trim().is_empty());
        let has_recipe = recipe_raw.as_deref().is_some_and(|s| !s.trim().is_empty());

        if has_mesh && has_recipe {
            return Err(AssembleError::Validation(format!(
                "attachment {aid:?}: set 'mesh' or 'recipe', not both"
            )));
        }
        if !has_mesh && !has_recipe {
            return Err(AssembleError::Validation(format!(
                "attachment {aid:?}: missing 'mesh' or 'recipe' path"
            )));
        }

        let mode = match a.get("skin_mode") {
            None | Some(Value::Null) => "transfer".to_string(),
            Some(Value::String(s)) => s.clone(),
            Some(other) => {
                return Err(AssembleError::Validation(format!(
                    "attachment {aid:?}: unknown skin_mode {other}; allowed: {SKIN_MODES:?}"
                )));
            }
        };
        if !SKIN_MODES.contains(&mode.as_str()) {
            return Err(AssembleError::Validation(format!(
                "attachment {aid:?}: unknown skin_mode {mode:?}; allowed: {SKIN_MODES:?}"
            )));
        }

        let bone = optional_str(a.get("bone"), &format!("attachment {aid:?} 'bone'"))?;
        if mode == "bone" && bone.as_deref().is_none_or(|s| s.trim().is_empty()) {
            return Err(AssembleError::Validation(format!(
                "attachment {aid:?}: 'bone' is required when skin_mode == 'bone'"
            )));
        }

        let mirror_bone = match a.get("mirror_bone") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if !s.trim().is_empty() => Some(s.clone()),
            Some(_) => {
                return Err(AssembleError::Validation(format!(
                    "attachment {aid:?}: 'mirror_bone' must be a non-empty bone name"
                )));
            }
        };

        let exclude_bones = parse_str_list(a.get("exclude_bones"), &aid, "exclude_bones")?;
        let transfer_bones = parse_str_list(a.get("transfer_bones"), &aid, "transfer_bones")?;

        let offset = match a.get("offset") {
            None | Some(Value::Null) => [0.0, 0.0, 0.0],
            Some(v) => parse_vec3(v).ok_or_else(|| {
                AssembleError::Validation(format!(
                    "attachment {aid:?}: 'offset' and 'rotate' must be 3-number lists"
                ))
            })?,
        };
        let rotate = match a.get("rotate") {
            None | Some(Value::Null) => [0.0, 0.0, 0.0],
            Some(v) => parse_vec3(v).ok_or_else(|| {
                AssembleError::Validation(format!(
                    "attachment {aid:?}: 'offset' and 'rotate' must be 3-number lists"
                ))
            })?,
        };

        let scale = match a.get("scale") {
            None | Some(Value::Null) => 1.0,
            Some(v) => v
                .as_f64()
                .filter(|f| f.is_finite() && *f > 0.0)
                .ok_or_else(|| {
                    AssembleError::Validation(format!("attachment {aid:?}: 'scale' must be > 0"))
                })?,
        };

        let snap_socket = optional_str(
            a.get("snap_socket"),
            &format!("attachment {aid:?} 'snap_socket'"),
        )?
        .filter(|s| !s.trim().is_empty());
        let from_socket = optional_str(
            a.get("from_socket"),
            &format!("attachment {aid:?} 'from_socket'"),
        )?
        .filter(|s| !s.trim().is_empty());

        let smooth_angle = match a.get("smooth_angle") {
            None | Some(Value::Null) => None,
            Some(v) => Some(v.as_f64().filter(|f| f.is_finite()).ok_or_else(|| {
                AssembleError::Validation(format!(
                    "attachment {aid:?}: 'smooth_angle' must be a number"
                ))
            })?),
        };

        attachments.push(ValidatedAttachment {
            id: aid,
            mesh: mesh_raw
                .filter(|_| has_mesh)
                .map(|m| resolve_ref(&m, base_dir)),
            recipe: recipe_raw
                .filter(|_| has_recipe)
                .map(|r| resolve_ref(&r, base_dir)),
            skin_mode: mode,
            bone,
            mirror_bone,
            exclude_bones,
            transfer_bones,
            offset,
            rotate,
            scale,
            snap_socket,
            from_socket,
            smooth_angle,
        });
    }

    Ok(ValidatedManifest {
        name,
        rig: resolve_ref(rig_raw, base_dir),
        keep_body,
        render_size,
        bone_map,
        attachments,
    })
}

/// Load a manifest file from `manifest_path` and assemble it into `out_dir`.
pub fn assemble_path(
    manifest_path: &Path,
    out_dir: &Path,
    profile: Option<&Profile>,
    opts: &AssembleOptions,
) -> Result<AssembleReport, AssembleError> {
    let manifest = load_manifest(manifest_path)?;
    let abs = resolve_abs(manifest_path);
    assemble_character(&manifest, out_dir, profile, abs.parent(), opts)
}

/// Build any recipe attachments in parallel (`export_only = true`), run `assemble_job.py`
/// in Blender, optionally compose `turnaround.png` + `mockup.png`, and write `assemble_report.json`.
pub fn assemble_character(
    manifest: &Value,
    out_dir: &Path,
    profile: Option<&Profile>,
    base_dir: Option<&Path>,
    opts: &AssembleOptions,
) -> Result<AssembleReport, AssembleError> {
    let exe = resolve_blender_exe(opts.blender.as_deref(), profile)?;
    assemble_character_with_runner(
        manifest,
        out_dir,
        profile,
        base_dir,
        opts,
        |script, job_path, timeout| {
            let jp = job_path.to_string_lossy();
            blender::run_embedded(&exe, script, &[&jp], timeout)
        },
    )
}

/// Assemble a character using an injected Blender runner (for unit tests/mocking).
pub fn assemble_character_with_runner<F>(
    manifest: &Value,
    out_dir: &Path,
    profile: Option<&Profile>,
    base_dir: Option<&Path>,
    opts: &AssembleOptions,
    mut run_blender: F,
) -> Result<AssembleReport, AssembleError>
where
    F: FnMut(&str, &Path, Duration) -> Result<BlenderOutput, BlenderError>,
{
    let t0 = Instant::now();
    let mut cfg = validate_manifest(manifest, base_dir)?;
    if !Path::new(&cfg.rig).is_file() {
        return Err(AssembleError::NotFound(format!(
            "rig not found: {}",
            cfg.rig
        )));
    }

    let out_abs = resolve_abs(out_dir);
    fs::create_dir_all(&out_abs).map_err(|source| AssembleError::Io {
        path: out_abs.clone(),
        source,
    })?;

    // Build any `.json` recipe attachments in parallel using bounded `std::thread::scope`
    // (`export_only = true` automatically hits the native GLB fast-path when unbaked).
    let recipe_indices: Vec<usize> = cfg
        .attachments
        .iter()
        .enumerate()
        .filter_map(|(i, a)| a.recipe.as_ref().map(|_| i))
        .collect();

    if !recipe_indices.is_empty() {
        for &idx in &recipe_indices {
            let att = &cfg.attachments[idx];
            let rec_path = Path::new(att.recipe.as_deref().expect("filtered"));
            if !rec_path.is_file() {
                let msg = format!(
                    "attachment {:?} recipe not found: {}",
                    att.id,
                    rec_path.display()
                );
                let _ = write_fail_report(&out_abs, &cfg.name, t0, vec![msg.clone()]);
                return Err(AssembleError::NotFound(msg));
            }
        }

        let parts_dir = out_abs.join("_parts");
        let default_profile;
        let build_profile = match profile {
            Some(p) => p,
            None => {
                default_profile = Profile::default_in(&out_abs);
                &default_profile
            }
        };
        let workers = build_profile.parallel.max(1).min(recipe_indices.len());
        let next_idx = AtomicUsize::new(0);
        let outcomes: Vec<Mutex<Option<Result<String, String>>>> = (0..recipe_indices.len())
            .map(|_| Mutex::new(None))
            .collect();

        let build_opts = BuildOptions {
            render: false,
            export_only: true,
            allow_fail: true,
            ..Default::default()
        };

        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    loop {
                        let slot_idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if slot_idx >= recipe_indices.len() {
                            break;
                        }
                        let att = &cfg.attachments[recipe_indices[slot_idx]];
                        let rec_path = Path::new(att.recipe.as_deref().expect("filtered"));
                        let p_out = parts_dir.join(&att.id);
                        let res = build_recipe_attachment(
                            &att.id,
                            rec_path,
                            &p_out,
                            build_profile,
                            &build_opts,
                        );
                        let mut slot = outcomes[slot_idx]
                            .lock()
                            .unwrap_or_else(|poison| poison.into_inner());
                        *slot = Some(res);
                    }
                });
            }
        });

        let mut att_errors = Vec::new();
        for (slot_idx, slot) in outcomes.into_iter().enumerate() {
            let res = slot
                .into_inner()
                .unwrap_or_else(|poison| poison.into_inner())
                .expect("every recipe attachment processed");
            match res {
                Ok(mesh_path) => {
                    cfg.attachments[recipe_indices[slot_idx]].mesh = Some(mesh_path);
                }
                Err(msg) => att_errors.push(msg),
            }
        }
        if !att_errors.is_empty() {
            let _ = write_fail_report(&out_abs, &cfg.name, t0, att_errors.clone());
            return Err(AssembleError::Runtime(att_errors.join("; ")));
        }
    }

    for att in &cfg.attachments {
        let missing = att.mesh.as_deref().is_none_or(|m| !Path::new(m).is_file());
        if missing {
            let msg = format!(
                "attachment {:?} mesh not found: {}",
                att.id,
                att.mesh.as_deref().unwrap_or("<none>")
            );
            let _ = write_fail_report(&out_abs, &cfg.name, t0, vec![msg.clone()]);
            return Err(AssembleError::NotFound(msg));
        }
    }

    let effective_render = opts.render && !opts.export_only;
    let job = AssembleJob {
        name: &cfg.name,
        rig: &cfg.rig,
        keep_body: cfg.keep_body,
        render_size: cfg.render_size,
        bone_map: &cfg.bone_map,
        attachments: &cfg.attachments,
        out_dir: out_abs.to_string_lossy().into_owned(),
        render: effective_render,
    };
    let job_path = out_abs.join("assemble_job.json");
    write_json_pretty(&job_path, &job)?;

    let proc_out = match run_blender("assemble_job.py", &job_path, opts.timeout) {
        Ok(o) => o,
        Err(e) => {
            let _ = write_fail_report(&out_abs, &cfg.name, t0, vec![e.to_string()]);
            return Err(e.into());
        }
    };

    let res = match read_blender_result(&out_abs, &proc_out) {
        Ok(r) => r,
        Err(e) => {
            let _ = write_fail_report(&out_abs, &cfg.name, t0, vec![e.to_string()]);
            return Err(e);
        }
    };

    let tris = res.get("tris").and_then(Value::as_u64).unwrap_or(0) as usize;
    let verts = res.get("verts").and_then(Value::as_u64).unwrap_or(0) as usize;
    let bones = res.get("bones").and_then(Value::as_u64).unwrap_or(0) as usize;
    let meshes = res.get("meshes").and_then(Value::as_u64).unwrap_or(0) as usize;
    let unweighted_verts = res
        .get("unweighted_verts")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let height_m = res.get("height_m").and_then(Value::as_f64).unwrap_or(0.0);
    let min_z = res.get("min_z").and_then(Value::as_f64).unwrap_or(0.0);
    let bounds = res
        .get("bounds")
        .filter(|v| !v.is_null())
        .cloned()
        .or_else(|| {
            Some(json!({
                "min_z": min_z,
                "height_m": height_m,
            }))
        });

    let mut files = extract_string_list(res.get("files"));
    let mut sheet_name: Option<String> = None;
    let mut mockup_name: Option<String> = None;

    if effective_render {
        let title = format!(
            "{}  ({tris} tris, {bones} bones, {height_m:.2} m)",
            cfg.name
        );
        let subtitle =
            format!("{meshes} meshes | {unweighted_verts} unweighted verts | min_z={min_z:.3} m");
        if let Some(sheet_p) = sheet::compose_concept_turnaround(&out_abs, &title, &subtitle, None)?
            && let Some(fname) = sheet_p.file_name().and_then(|s| s.to_str())
        {
            let name = fname.to_string();
            if !files.iter().any(|f| f == &name) {
                files.push(name.clone());
            }
            sheet_name = Some(name);
        }
        if let Some(mockup_p) =
            sheet::compose_mockup(&out_abs, &title, &subtitle, Some(cfg.render_size))?
            && let Some(fname) = mockup_p.file_name().and_then(|s| s.to_str())
        {
            let name = fname.to_string();
            if !files.iter().any(|f| f == &name) {
                files.push(name.clone());
            }
            mockup_name = Some(name);
        }
    }

    let report = AssembleReport {
        ok: true,
        status: "PASS".to_string(),
        name: cfg.name,
        seconds: round2(t0.elapsed().as_secs_f64()),
        tris,
        verts,
        bones,
        meshes,
        unweighted_verts,
        height_m,
        min_z,
        bounds,
        errors: Vec::new(),
        files,
        sheet: sheet_name,
        mockup: mockup_name,
    };
    write_json_pretty(&out_abs.join("assemble_report.json"), &report)?;
    Ok(report)
}

/// Format a concise human-readable summary matching `foundry assemble` CLI output.
pub fn format_summary(report: &AssembleReport, out_dir: &Path) -> String {
    let mut lines = vec![format!(
        "{} {}: {} tris, {} bones, {} meshes, {:.2} m, {} s ({} unweighted)",
        report.status,
        report.name,
        report.tris,
        report.bones,
        report.meshes,
        report.height_m,
        report.seconds,
        report.unweighted_verts
    )];
    for err in &report.errors {
        lines.push(format!("  error: {err}"));
    }
    lines.push(format!("  out: {}", out_dir.join("model.glb").display()));
    if let Some(sheet) = &report.sheet {
        lines.push(format!("  look: {}", out_dir.join(sheet).display()));
    }
    if let Some(mockup) = &report.mockup {
        lines.push(format!("  mockup: {}", out_dir.join(mockup).display()));
    }
    lines.join("\n")
}

fn build_recipe_attachment(
    att_id: &str,
    rec_path: &Path,
    out_dir: &Path,
    profile: &Profile,
    opts: &BuildOptions,
) -> Result<String, String> {
    let raw = fs::read_to_string(rec_path).map_err(|e| {
        format!(
            "attachment {att_id:?}: failed to read recipe {}: {e}",
            rec_path.display()
        )
    })?;
    let rec_val = recipe::load_str(&raw, &rec_path.to_string_lossy())
        .map_err(|e| format!("attachment {att_id:?}: {e}"))?;
    let report = build::build(&rec_val, out_dir, profile, opts)
        .map_err(|e| format!("attachment {att_id:?}: {e}"))?;

    if let Some(errs) = report.get("errors").and_then(Value::as_array) {
        let msgs: Vec<&str> = errs.iter().filter_map(Value::as_str).collect();
        if !msgs.is_empty() {
            return Err(format!("attachment {att_id:?}: {}", msgs.join("; ")));
        }
    }

    let glb_path = out_dir.join("model.glb");
    if !glb_path.is_file() {
        return Err(format!(
            "attachment {att_id:?}: recipe build did not produce model.glb"
        ));
    }
    Ok(resolve_abs(&glb_path).to_string_lossy().into_owned())
}

fn write_fail_report(
    out_dir: &Path,
    name: &str,
    started: Instant,
    errors: Vec<String>,
) -> Result<(), AssembleError> {
    let report = AssembleReport {
        ok: false,
        status: "FAIL".to_string(),
        name: name.to_string(),
        seconds: round2(started.elapsed().as_secs_f64()),
        tris: 0,
        verts: 0,
        bones: 0,
        meshes: 0,
        unweighted_verts: 0,
        height_m: 0.0,
        min_z: 0.0,
        bounds: None,
        errors,
        files: Vec::new(),
        sheet: None,
        mockup: None,
    };
    write_json_pretty(&out_dir.join("assemble_report.json"), &report)
}

fn resolve_blender_exe(
    override_path: Option<&Path>,
    profile: Option<&Profile>,
) -> Result<PathBuf, AssembleError> {
    if let Some(p) = override_path {
        if p.exists() {
            return Ok(p.to_path_buf());
        }
        return Err(BlenderError::Missing.into());
    }
    Ok(blender::find(profile.and_then(|p| p.blender.as_deref()))?)
}

fn read_blender_result(out_dir: &Path, proc_out: &BlenderOutput) -> Result<Value, AssembleError> {
    let res_path = out_dir.join("result.json");
    if !res_path.is_file() {
        return Err(AssembleError::Runtime(format!(
            "assemble job failed (rc={}):\n{}",
            proc_out.status,
            tail_chars(&proc_out.stdout, 2000)
        )));
    }
    let txt = fs::read_to_string(&res_path).map_err(|source| AssembleError::Io {
        path: res_path.clone(),
        source,
    })?;
    let res: Value = serde_json::from_str(&txt).map_err(|source| AssembleError::Json {
        path: Some(res_path),
        source,
    })?;
    if res.get("ok").and_then(Value::as_bool) != Some(true) {
        let msg = res
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or_else(|| tail_chars(&proc_out.stdout, 2000));
        return Err(AssembleError::Runtime(format!(
            "assemble job error:\n{msg}"
        )));
    }
    Ok(res)
}

fn optional_str(val: Option<&Value>, label: &str) -> Result<Option<String>, AssembleError> {
    match val {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(other) => Err(AssembleError::Validation(format!(
            "{label}: expected a string, got {other}"
        ))),
    }
}

fn parse_str_list(
    val: Option<&Value>,
    aid: &str,
    field: &str,
) -> Result<Vec<String>, AssembleError> {
    match val {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item.as_str().ok_or_else(|| {
                    AssembleError::Validation(format!(
                        "attachment {aid:?}: '{field}' must be a list of bone names"
                    ))
                })?;
                out.push(s.to_string());
            }
            Ok(out)
        }
        Some(_) => Err(AssembleError::Validation(format!(
            "attachment {aid:?}: '{field}' must be a list of bone names"
        ))),
    }
}

fn parse_vec3(v: &Value) -> Option<[f64; 3]> {
    let arr = v.as_array()?;
    if arr.len() != 3 {
        return None;
    }
    let x = arr[0].as_f64().filter(|f| f.is_finite())?;
    let y = arr[1].as_f64().filter(|f| f.is_finite())?;
    let z = arr[2].as_f64().filter(|f| f.is_finite())?;
    Some([x, y, z])
}

fn parse_whole_i64(v: &Value) -> Option<i64> {
    if let Some(i) = v.as_i64() {
        return Some(i);
    }
    if let Some(u) = v.as_u64() {
        return i64::try_from(u).ok();
    }
    v.as_f64()
        .filter(|f| {
            f.is_finite() && f.fract() == 0.0 && *f >= i64::MIN as f64 && *f <= i64::MAX as f64
        })
        .map(|f| f as i64)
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

fn write_json_pretty<T: Serialize>(path: &Path, value: &T) -> Result<(), AssembleError> {
    let txt = serde_json::to_string_pretty(value).map_err(|source| AssembleError::Json {
        path: Some(path.to_path_buf()),
        source,
    })?;
    fs::write(path, txt).map_err(|source| AssembleError::Io {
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

fn tail_chars(s: &str, max_chars: usize) -> &str {
    let total = s.chars().count();
    if total <= max_chars {
        return s;
    }
    let skip = total - max_chars;
    match s.char_indices().nth(skip) {
        Some((idx, _)) => &s[idx..],
        None => s,
    }
}

fn resolve_ref(raw: &str, base_dir: Option<&Path>) -> String {
    let p = Path::new(raw);
    if p.is_absolute() {
        return normalize_path(p).to_string_lossy().into_owned();
    }
    if let Some(bd) = base_dir {
        let joined = bd.join(p);
        if joined.exists() {
            return resolve_abs(&joined).to_string_lossy().into_owned();
        }
        if p.exists() {
            return resolve_abs(p).to_string_lossy().into_owned();
        }
        return resolve_abs(&joined).to_string_lossy().into_owned();
    }
    resolve_abs(p).to_string_lossy().into_owned()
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
    use foundry_core::glb::{self, GLB_MAGIC, GLB_VERSION, JSON_CHUNK_TYPE};
    use image::{Rgb, RgbImage};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn temp_dir(tag: &str) -> PathBuf {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("foundry_assemble_{tag}_{}_{n}", std::process::id()));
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

    fn sample_pauldron_recipe(name: &str) -> Value {
        json!({
            "family": "armor",
            "name": name,
            "parts": [
                {
                    "id": "lame",
                    "part": "shell_lame",
                    "radius": 0.16,
                    "segments": 10,
                    "rows": 3
                }
            ]
        })
    }

    #[test]
    fn validate_manifest_accepts_mesh_recipe_bone_filters_and_bone_map() {
        let dir = temp_dir("validate_ok");
        let rig = dir.join("rig.glb");
        let armor = dir.join("armor.glb");
        let recipe_p = dir.join("pauldron.json");
        fs::write(&rig, b"glTF").unwrap();
        fs::write(&armor, b"glTF").unwrap();
        fs::write(&recipe_p, sample_pauldron_recipe("p").to_string()).unwrap();

        let manifest = json!({
            "name": "assembled_hero",
            "rig": "rig.glb",
            "keep_body": true,
            "render_size": 512,
            "bone_map": {"pelvis": "hips", "spine_01": "spine"},
            "attachments": [
                {
                    "id": "cuirass",
                    "mesh": "armor.glb",
                    "skin_mode": "transfer",
                    "exclude_bones": ["upper_arm_r", "upper_arm_l"]
                },
                {
                    "id": "pauldron",
                    "recipe": "pauldron.json",
                    "skin_mode": "transfer",
                    "transfer_bones": ["spine_03", "neck"],
                    "smooth_angle": 35.0
                },
                {
                    "id": "sword",
                    "mesh": "armor.glb",
                    "skin_mode": "bone",
                    "bone": "hand_r",
                    "mirror_bone": "hand_l",
                    "snap_socket": "socket_hand_r",
                    "from_socket": "socket_grip",
                    "offset": [0.01, 0.0, 0.0],
                    "rotate": [0.0, 0.0, 90.0],
                    "scale": 1.1
                }
            ]
        });

        let cfg = validate_manifest(&manifest, Some(&dir)).unwrap();
        assert_eq!(cfg.name, "assembled_hero");
        assert!(cfg.keep_body);
        assert_eq!(cfg.render_size, 512);
        assert_eq!(cfg.bone_map.get("pelvis").map(String::as_str), Some("hips"));
        assert_eq!(cfg.attachments.len(), 3);
        assert_eq!(PathBuf::from(&cfg.rig), resolve_abs(&rig));
        assert_eq!(
            cfg.attachments[0].exclude_bones,
            vec!["upper_arm_r", "upper_arm_l"]
        );
        assert_eq!(
            cfg.attachments[1].recipe.as_deref().map(PathBuf::from),
            Some(resolve_abs(&recipe_p))
        );
        assert!(cfg.attachments[1].mesh.is_none());
        assert_eq!(cfg.attachments[1].transfer_bones, vec!["spine_03", "neck"]);
        assert_eq!(cfg.attachments[1].smooth_angle, Some(35.0));
        assert_eq!(cfg.attachments[2].mirror_bone.as_deref(), Some("hand_l"));
        assert_eq!(cfg.attachments[2].scale, 1.1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn validate_manifest_rejects_invalid_inputs() {
        let dir = temp_dir("validate_err");
        let base = Some(dir.as_path());

        let err = validate_manifest(&json!([]), base).unwrap_err();
        assert!(err.to_string().contains("JSON object"));

        let err = validate_manifest(
            &json!({"name": "x", "rig": "r.glb", "attachments": [], "extra": 1}),
            base,
        )
        .unwrap_err();
        assert!(err.to_string().contains("unknown key"));

        let err = validate_manifest(
            &json!({"name": "x", "rig": "r.glb", "render_size": 64, "attachments": []}),
            base,
        )
        .unwrap_err();
        assert!(err.to_string().contains("render_size"));

        let err = validate_manifest(
            &json!({"name": "x", "rig": "r.glb", "bone_map": ["bad"], "attachments": []}),
            base,
        )
        .unwrap_err();
        assert!(err.to_string().contains("bone_map"));

        let err = validate_manifest(
            &json!({"name": "x", "rig": "r.glb", "attachments": [{"id": "a"}]}),
            base,
        )
        .unwrap_err();
        assert!(err.to_string().contains("mesh") && err.to_string().contains("recipe"));

        let err = validate_manifest(
            &json!({"name": "x", "rig": "r.glb", "attachments": [{"id": "a", "mesh": "a.glb", "recipe": "b.json"}]}),
            base,
        )
        .unwrap_err();
        assert!(err.to_string().contains("not both"));

        let err = validate_manifest(
            &json!({"name": "x", "rig": "r.glb", "attachments": [{"id": "a", "mesh": "a.glb", "skin_mode": "bone"}]}),
            base,
        )
        .unwrap_err();
        assert!(err.to_string().contains("bone"));

        let err = validate_manifest(
            &json!({
                "name": "x",
                "rig": "r.glb",
                "attachments": [
                    {"id": "dup", "mesh": "a.glb"},
                    {"id": "dup", "mesh": "b.glb"}
                ]
            }),
            base,
        )
        .unwrap_err();
        assert!(err.to_string().contains("duplicate id"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mock_blender_assemble_builds_recipe_attachments_via_fast_path_and_writes_report() {
        let dir = temp_dir("mock_assemble");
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

        let sword_glb = dir.join("sword.glb");
        fs::write(
            &sword_glb,
            make_glb_bytes(&json!({"asset": {"version": "2.0"}})),
        )
        .unwrap();

        let pauldron_rec = dir.join("pauldron.json");
        fs::write(
            &pauldron_rec,
            sample_pauldron_recipe("hero_pauldron").to_string(),
        )
        .unwrap();

        let mut profile = Profile::default_in(&dir);
        // Non-existent blender path proves recipe attachment build hits native GLB fast-path.
        profile.blender = Some(dir.join("no_such_blender").to_string_lossy().into_owned());
        profile.parallel = 2;

        let manifest = json!({
            "name": "knight",
            "rig": "rig.glb",
            "keep_body": false,
            "render_size": 256,
            "bone_map": {"pelvis": "hips"},
            "attachments": [
                {
                    "id": "pauldron",
                    "recipe": "pauldron.json",
                    "skin_mode": "transfer",
                    "exclude_bones": ["hand_r"],
                    "offset": [0.1, 0.0, 1.4],
                    "smooth_angle": 40.0
                },
                {
                    "id": "sword",
                    "mesh": "sword.glb",
                    "skin_mode": "bone",
                    "bone": "hand_r",
                    "snap_socket": "socket_hand_r",
                    "from_socket": "socket_grip",
                    "rotate": [0.0, 0.0, 90.0],
                    "scale": 1.05
                }
            ]
        });

        let out_dir = dir.join("out");
        let opts = AssembleOptions {
            render: true,
            export_only: false,
            blender: None,
            timeout: Duration::from_secs(10),
        };

        let mut captured_job: Option<Value> = None;
        let report = assemble_character_with_runner(
            &manifest,
            &out_dir,
            Some(&profile),
            Some(&dir),
            &opts,
            |script, job_path, _timeout| {
                assert_eq!(script, "assemble_job.py");
                let job: Value =
                    serde_json::from_str(&fs::read_to_string(job_path).unwrap()).unwrap();
                captured_job = Some(job.clone());

                let odir = PathBuf::from(job["out_dir"].as_str().unwrap());
                fs::write(odir.join("model.glb"), b"glTF-assembled").unwrap();
                for view in ["front", "three_quarter", "side", "back"] {
                    write_rgb_png(
                        &odir.join("renders").join(format!("{view}.png")),
                        128,
                        128,
                        [90, 110, 130],
                    );
                }
                fs::write(
                    odir.join("result.json"),
                    json!({
                        "ok": true,
                        "files": ["model.glb", "renders/front.png"],
                        "tris": 2400,
                        "verts": 1350,
                        "bones": 29,
                        "meshes": 2,
                        "unweighted_verts": 0,
                        "min_z": 0.001,
                        "height_m": 1.82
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

        // Verify native GLB fast-path output for the recipe attachment
        let built_glb = out_dir.join("_parts").join("pauldron").join("model.glb");
        assert!(built_glb.is_file());
        let built_json = glb::read_glb_json(&fs::read(&built_glb).unwrap()).unwrap();
        assert_eq!(built_json["asset"]["version"], "2.0");
        assert_eq!(built_json["meshes"][0]["name"], "hero_pauldron");

        // Verify assemble_job.json schema matching blender_side/assemble_job.py
        let job = captured_job.unwrap();
        assert_eq!(job["name"], "knight");
        assert_eq!(job["keep_body"], false);
        assert_eq!(job["render_size"], 256);
        assert_eq!(job["render"], true);
        assert_eq!(job["bone_map"], json!({"pelvis": "hips"}));
        assert_eq!(
            job["out_dir"],
            json!(resolve_abs(&out_dir).to_string_lossy())
        );
        let atts = job["attachments"].as_array().unwrap();
        assert_eq!(atts.len(), 2);
        assert_eq!(atts[0]["id"], "pauldron");
        assert_eq!(
            PathBuf::from(atts[0]["mesh"].as_str().unwrap()),
            resolve_abs(&built_glb)
        );
        assert_eq!(atts[0]["exclude_bones"], json!(["hand_r"]));
        assert_eq!(atts[0]["smooth_angle"], json!(40.0));
        assert_eq!(atts[1]["id"], "sword");
        assert_eq!(atts[1]["skin_mode"], "bone");
        assert_eq!(atts[1]["bone"], "hand_r");
        assert_eq!(atts[1]["snap_socket"], "socket_hand_r");
        assert_eq!(atts[1]["from_socket"], "socket_grip");
        assert_eq!(atts[1]["scale"], json!(1.05));

        // Verify assemble_report.json and composed sheets
        assert!(report.ok);
        assert_eq!(report.status, "PASS");
        assert_eq!(report.tris, 2400);
        assert_eq!(report.bones, 29);
        assert_eq!(report.meshes, 2);
        assert!(report.errors.is_empty());
        assert_eq!(report.sheet.as_deref(), Some("turnaround.png"));
        assert_eq!(report.mockup.as_deref(), Some("mockup.png"));
        assert!(out_dir.join("turnaround.png").is_file());
        assert!(out_dir.join("mockup.png").is_file());

        let rep_disk: Value = serde_json::from_str(
            &fs::read_to_string(out_dir.join("assemble_report.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(rep_disk["status"], "PASS");
        assert_eq!(rep_disk["tris"], 2400);
        assert_eq!(rep_disk["bounds"]["height_m"], json!(1.82));
        assert_eq!(rep_disk["bounds"]["min_z"], json!(0.001));
        assert_eq!(rep_disk["sheet"], "turnaround.png");
        assert_eq!(rep_disk["mockup"], "mockup.png");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn no_render_and_export_only_skip_sheets_and_set_job_render_false() {
        let dir = temp_dir("no_render_export_only");
        let rig_glb = dir.join("rig.glb");
        let att_glb = dir.join("att.glb");
        fs::write(&rig_glb, b"glTF").unwrap();
        fs::write(&att_glb, b"glTF").unwrap();

        let manifest = json!({
            "name": "fast_char",
            "rig": "rig.glb",
            "attachments": [{"id": "belt", "mesh": "att.glb", "skin_mode": "bone", "bone": "pelvis"}]
        });

        for (tag, opts) in [
            (
                "no_render",
                AssembleOptions {
                    render: false,
                    export_only: false,
                    ..Default::default()
                },
            ),
            (
                "export_only",
                AssembleOptions {
                    render: true,
                    export_only: true,
                    ..Default::default()
                },
            ),
        ] {
            let out_dir = dir.join(tag);
            let rep = assemble_character_with_runner(
                &manifest,
                &out_dir,
                None,
                Some(&dir),
                &opts,
                |_, jp, _| {
                    let job: Value =
                        serde_json::from_str(&fs::read_to_string(jp).unwrap()).unwrap();
                    assert_eq!(job["render"], false);
                    let odir = PathBuf::from(job["out_dir"].as_str().unwrap());
                    fs::write(odir.join("model.glb"), b"glTF").unwrap();
                    fs::write(
                        odir.join("result.json"),
                        json!({"ok": true, "files": ["model.glb"], "tris": 100, "bones": 29, "meshes": 1})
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
            assert_eq!(rep.status, "PASS");
            assert!(rep.sheet.is_none());
            assert!(rep.mockup.is_none());
            assert!(!out_dir.join("turnaround.png").exists());
            assert!(!out_dir.join("mockup.png").exists());
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn attachment_recipe_error_writes_fail_report_and_returns_error() {
        let dir = temp_dir("att_fail");
        let rig_glb = dir.join("rig.glb");
        fs::write(&rig_glb, b"glTF").unwrap();
        let bad_rec = dir.join("bad.json");
        fs::write(
            &bad_rec,
            json!({"family": "armor", "name": "bad", "parts": [{"id": "x", "part": "no_such_part"}]})
                .to_string(),
        )
        .unwrap();

        let manifest = json!({
            "name": "broken_hero",
            "rig": "rig.glb",
            "attachments": [{"id": "bad_att", "recipe": "bad.json"}]
        });
        let out_dir = dir.join("out");
        let mut blender_called = false;
        let err = assemble_character_with_runner(
            &manifest,
            &out_dir,
            None,
            Some(&dir),
            &AssembleOptions::default(),
            |_, _, _| {
                blender_called = true;
                unreachable!("Blender should not run when recipe attachment fails");
            },
        )
        .unwrap_err();

        assert!(!blender_called);
        assert!(err.to_string().contains("bad_att"));

        let rep_disk: Value = serde_json::from_str(
            &fs::read_to_string(out_dir.join("assemble_report.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(rep_disk["ok"], false);
        assert_eq!(rep_disk["status"], "FAIL");
        let errs = rep_disk["errors"].as_array().unwrap();
        assert!(!errs.is_empty());
        assert!(errs[0].as_str().unwrap().contains("bad_att"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn blender_error_writes_fail_report_and_returns_error() {
        let dir = temp_dir("blender_fail");
        let rig_glb = dir.join("rig.glb");
        let att_glb = dir.join("att.glb");
        fs::write(&rig_glb, b"glTF").unwrap();
        fs::write(&att_glb, b"glTF").unwrap();

        let manifest = json!({
            "name": "bad_socket_hero",
            "rig": "rig.glb",
            "attachments": [{"id": "helm", "mesh": "att.glb", "snap_socket": "no_such_bone"}]
        });
        let out_dir = dir.join("out");
        let err = assemble_character_with_runner(
            &manifest,
            &out_dir,
            None,
            Some(&dir),
            &AssembleOptions::default(),
            |_, jp, _| {
                let job: Value = serde_json::from_str(&fs::read_to_string(jp).unwrap()).unwrap();
                let odir = PathBuf::from(job["out_dir"].as_str().unwrap());
                fs::write(
                    odir.join("result.json"),
                    json!({"ok": false, "error": "snap_socket 'no_such_bone' not in rig bones"})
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
        .unwrap_err();

        assert!(err.to_string().contains("no_such_bone"));
        let rep_disk: Value = serde_json::from_str(
            &fs::read_to_string(out_dir.join("assemble_report.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(rep_disk["ok"], false);
        assert_eq!(rep_disk["status"], "FAIL");
        assert!(
            rep_disk["errors"][0]
                .as_str()
                .unwrap()
                .contains("no_such_bone")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parallel_recipe_attachments_build_concurrently() {
        let dir = temp_dir("parallel_atts");
        let rig_glb = dir.join("rig.glb");
        fs::write(&rig_glb, b"glTF").unwrap();

        let mut attachments = Vec::new();
        for i in 0..4 {
            let rec_name = format!("part_{i}.json");
            fs::write(
                dir.join(&rec_name),
                sample_pauldron_recipe(&format!("armor_{i}")).to_string(),
            )
            .unwrap();
            attachments.push(json!({
                "id": format!("att_{i}"),
                "recipe": rec_name,
                "skin_mode": "transfer"
            }));
        }

        let mut profile = Profile::default_in(&dir);
        profile.parallel = 2;

        let manifest = json!({
            "name": "multi_armor",
            "rig": "rig.glb",
            "attachments": attachments
        });
        let out_dir = dir.join("out");
        let opts = AssembleOptions {
            render: false,
            ..Default::default()
        };

        let mut job_atts = Vec::new();
        let rep = assemble_character_with_runner(
            &manifest,
            &out_dir,
            Some(&profile),
            Some(&dir),
            &opts,
            |_, jp, _| {
                let job: Value =
                    serde_json::from_str(&fs::read_to_string(jp).unwrap()).unwrap();
                job_atts = job["attachments"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|a| {
                        (
                            a["id"].as_str().unwrap().to_string(),
                            a["mesh"].as_str().unwrap().to_string(),
                        )
                    })
                    .collect();
                let odir = PathBuf::from(job["out_dir"].as_str().unwrap());
                fs::write(odir.join("model.glb"), b"glTF").unwrap();
                fs::write(
                    odir.join("result.json"),
                    json!({"ok": true, "files": ["model.glb"], "tris": 400, "bones": 29, "meshes": 4})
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

        assert_eq!(rep.status, "PASS");
        assert_eq!(job_atts.len(), 4);
        for (i, (id, mesh_p)) in job_atts.iter().enumerate() {
            assert_eq!(id, &format!("att_{i}"));
            assert!(Path::new(mesh_p).is_file());
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mock_blender_executable_runs_assemble_character_end_to_end() {
        let dir = temp_dir("assemble_mock_exe");
        let rig_glb = dir.join("rig.glb");
        fs::write(
            &rig_glb,
            make_glb_bytes(&json!({"asset": {"version": "2.0"}, "nodes": [{"name": "pelvis"}]})),
        )
        .unwrap();
        let rec_p = dir.join("pauldron.json");
        fs::write(&rec_p, sample_pauldron_recipe("p").to_string()).unwrap();

        #[cfg(windows)]
        let mock_exe = {
            let p = dir.join("mock_blender.cmd");
            let script = "@echo off\r\nsetlocal\r\nfor %%A in (%*) do set LAST=%%~A\r\npython -c \"import json,pathlib,sys; j=json.loads(pathlib.Path(sys.argv[1]).read_text()); out=pathlib.Path(j['out_dir']); (out/'model.glb').write_bytes(b'glTF'); (out/'result.json').write_text(json.dumps({'ok':True,'files':['model.glb'],'tris':320,'verts':180,'bones':29,'meshes':1,'unweighted_verts':0,'min_z':0.0,'height_m':1.8}))\" \"%LAST%\"\r\n";
            fs::write(&p, script).unwrap();
            p
        };
        #[cfg(not(windows))]
        let mock_exe = {
            use std::os::unix::fs::PermissionsExt;
            let p = dir.join("mock_blender.sh");
            let script = "#!/bin/sh\nfor LAST in \"$@\"; do :; done\npython3 -c \"import json,pathlib,sys; j=json.loads(pathlib.Path(sys.argv[1]).read_text()); out=pathlib.Path(j['out_dir']); (out/'model.glb').write_bytes(b'glTF'); (out/'result.json').write_text(json.dumps({'ok':True,'files':['model.glb'],'tris':320,'verts':180,'bones':29,'meshes':1,'unweighted_verts':0,'min_z':0.0,'height_m':1.8}))\" \"$LAST\"\n";
            fs::write(&p, script).unwrap();
            let mut perms = fs::metadata(&p).unwrap().permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&p, perms).unwrap();
            p
        };

        let manifest = json!({
            "name": "cli_hero",
            "rig": "rig.glb",
            "attachments": [{"id": "pauldron", "recipe": "pauldron.json", "skin_mode": "transfer"}]
        });
        let out_dir = dir.join("out");
        let opts = AssembleOptions {
            render: false,
            export_only: true,
            blender: Some(mock_exe),
            timeout: Duration::from_secs(30),
        };
        let rep = assemble_character(&manifest, &out_dir, None, Some(&dir), &opts).unwrap();
        assert!(rep.ok);
        assert_eq!(rep.status, "PASS");
        assert!(out_dir.join("model.glb").is_file());
        assert!(out_dir.join("assemble_job.json").is_file());
        assert!(out_dir.join("assemble_report.json").is_file());
        assert!(format_summary(&rep, &out_dir).contains("PASS cli_hero: 320 tris"));

        let _ = fs::remove_dir_all(&dir);
    }
}
