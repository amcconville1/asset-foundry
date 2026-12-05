//! Variant build pipeline: validate, assemble, stats/rules, native GLB fast-path or Blender,
//! contact sheet + mockup, and `report.json`, matching `foundry/build.py`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use foundry_core::geom;
use foundry_core::glb::{self, GlbError, GlbMaterialSpec, WriteGlbOpts};
use foundry_core::parts::PartRegistry;
use foundry_core::recipe::{self, Assembly, frame_to_json};
use foundry_core::rules;
use foundry_core::stats;
use serde_json::{Map, Value, json};
use thiserror::Error;

use crate::blender::{self, BlenderError, BlenderOutput};
use crate::plugin::{self, PluginError};
use crate::profile::{MaterialSpec, Profile};
use crate::sheet::{self, SheetError};

pub const RENDER_SIZE: u32 = 512;

#[derive(Debug, Error)]
pub enum BuildError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON error at {path}: {message}")]
    Json { path: PathBuf, message: String },
    #[error("validation error: {0}")]
    Validation(String),
    #[error(transparent)]
    Plugin(#[from] PluginError),
    #[error(transparent)]
    Blender(#[from] BlenderError),
    #[error(transparent)]
    Glb(#[from] GlbError),
    #[error(transparent)]
    Sheet(#[from] SheetError),
    #[error("build failed: {0}")]
    Failed(String),
}

#[derive(Debug, Clone)]
pub struct BuildOptions {
    pub render: bool,
    pub export_only: bool,
    pub mockup: bool,
    pub allow_fail: bool,
    pub blender: Option<PathBuf>,
    pub family_override: Option<String>,
    pub smooth: Option<bool>,
    pub smooth_angle: Option<f64>,
    pub bevel: Option<f64>,
    pub bake: Option<bool>,
    pub bake_size: Option<u32>,
    pub bake_samples: Option<u32>,
    pub rig: Option<PathBuf>,
    pub skin_mode: Option<String>,
    pub skin_bone: Option<String>,
}

impl Default for BuildOptions {
    fn default() -> Self {
        Self {
            render: true,
            export_only: false,
            mockup: false,
            allow_fail: true,
            blender: None,
            family_override: None,
            smooth: None,
            smooth_angle: None,
            bevel: None,
            bake: None,
            bake_size: None,
            bake_samples: None,
            rig: None,
            skin_mode: None,
            skin_bone: None,
        }
    }
}

/// Return the 8 build views oriented for either `"+y"` (default) or `"-y"` (Blender character) front.
pub fn views_for_front(front: &str) -> Result<Vec<Value>, BuildError> {
    match front {
        "+y" => Ok(vec![
            json!({"name": "front", "dir": [0, -1, 0], "kind": "shaded"}),
            json!({"name": "side", "dir": [-1, 0, 0], "kind": "shaded"}),
            json!({"name": "back", "dir": [0, 1, 0], "kind": "shaded"}),
            json!({"name": "three_quarter", "dir": [-0.55, -0.75, -0.35], "kind": "shaded"}),
            json!({"name": "top", "dir": [0, 0, -1], "kind": "shaded"}),
            json!({"name": "wire", "dir": [-0.55, -0.75, -0.35], "kind": "wire"}),
            json!({"name": "scale", "dir": [0, -1, 0], "kind": "scale"}),
            json!({"name": "silhouette", "dir": [0, -1, 0], "kind": "silhouette"}),
        ]),
        "-y" => Ok(vec![
            json!({"name": "front", "dir": [0, 1, 0], "kind": "shaded"}),
            json!({"name": "side", "dir": [1, 0, 0], "kind": "shaded"}),
            json!({"name": "back", "dir": [0, -1, 0], "kind": "shaded"}),
            json!({"name": "three_quarter", "dir": [0.55, 0.75, -0.35], "kind": "shaded"}),
            json!({"name": "top", "dir": [0, 0, -1], "kind": "shaded"}),
            json!({"name": "wire", "dir": [0.55, 0.75, -0.35], "kind": "wire"}),
            json!({"name": "scale", "dir": [0, 1, 0], "kind": "scale"}),
            json!({"name": "silhouette", "dir": [0, 1, 0], "kind": "silhouette"}),
        ]),
        other => Err(BuildError::Validation(format!(
            "front: unknown {other:?}; use '+y' or '-y'"
        ))),
    }
}

/// Build one variant from a recipe file path into `out_dir` and return its report.
pub fn build_path(
    recipe_path: &Path,
    out_dir: &Path,
    profile: &Profile,
    opts: &BuildOptions,
) -> Result<Value, BuildError> {
    let raw = fs::read_to_string(recipe_path).map_err(|source| BuildError::Io {
        path: recipe_path.to_path_buf(),
        source,
    })?;
    let label = recipe_path.to_string_lossy();
    let rec = recipe::load_str(&raw, &label).map_err(|e| BuildError::Validation(e.to_string()))?;
    build(&rec, out_dir, profile, opts)
}

/// Build one variant into `out_dir` and return its report (also written as `report.json`).
pub fn build(
    recipe_val: &Value,
    out_dir: &Path,
    profile: &Profile,
    opts: &BuildOptions,
) -> Result<Value, BuildError> {
    let registry = plugin::load_registry(profile)?;
    build_with_registry(recipe_val, out_dir, profile, &registry, opts)
}

/// Build one variant using a pre-loaded `PartRegistry`.
pub fn build_with_registry(
    recipe_val: &Value,
    out_dir: &Path,
    profile: &Profile,
    registry: &PartRegistry,
    opts: &BuildOptions,
) -> Result<Value, BuildError> {
    build_with_runner(
        recipe_val,
        out_dir,
        profile,
        registry,
        opts,
        |blender_override, job_path| {
            let exe = match blender_override {
                Some(p) => p.to_path_buf(),
                None => blender::find(profile.blender.as_deref())?,
            };
            Ok(blender::run_job(&exe, job_path, blender::DEFAULT_TIMEOUT)?)
        },
    )
}

/// Build variants in parallel using a bounded `std::thread::scope` pool of `profile.parallel` workers.
pub fn build_many(
    jobs: &[(Value, PathBuf)],
    profile: &Profile,
    opts: &BuildOptions,
) -> Result<Vec<Value>, BuildError> {
    if jobs.is_empty() {
        return Ok(Vec::new());
    }
    let registry = plugin::load_registry(profile)?;
    let mut resolved_opts = opts.clone();
    if resolved_opts.blender.is_none() && resolved_opts.render && !resolved_opts.export_only {
        resolved_opts.blender = Some(blender::find(profile.blender.as_deref())?);
    }

    let workers = profile.parallel.max(1).min(jobs.len());
    let next_idx = AtomicUsize::new(0);
    let results: Vec<Mutex<Option<Result<Value, BuildError>>>> =
        (0..jobs.len()).map(|_| Mutex::new(None)).collect();

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= jobs.len() {
                        break;
                    }
                    let (ref rec_val, ref out_dir) = jobs[idx];
                    let res =
                        build_with_registry(rec_val, out_dir, profile, &registry, &resolved_opts);
                    let mut slot = results[idx]
                        .lock()
                        .unwrap_or_else(|poison| poison.into_inner());
                    *slot = Some(res);
                }
            });
        }
    });

    let mut out = Vec::with_capacity(jobs.len());
    for slot in results {
        let res = slot
            .into_inner()
            .unwrap_or_else(|poison| poison.into_inner())
            .expect("every job index processed");
        out.push(res?);
    }
    Ok(out)
}

pub(crate) fn build_with_runner<F>(
    recipe_val: &Value,
    out_dir: &Path,
    profile: &Profile,
    registry: &PartRegistry,
    opts: &BuildOptions,
    run_blender_job: F,
) -> Result<Value, BuildError>
where
    F: FnOnce(Option<&Path>, &Path) -> Result<BlenderOutput, BuildError>,
{
    let started = Instant::now();
    let out_abs = absolutize_path(out_dir);
    fs::create_dir_all(&out_abs).map_err(|source| BuildError::Io {
        path: out_abs.clone(),
        source,
    })?;
    write_pretty_json(&out_abs.join("recipe.json"), recipe_val)?;

    let mut report = Map::new();
    report.insert(
        "name".to_string(),
        recipe_val.get("name").cloned().unwrap_or(Value::Null),
    );
    report.insert(
        "family".to_string(),
        recipe_val.get("family").cloned().unwrap_or(Value::Null),
    );
    report.insert("ok".to_string(), json!(false));

    let errors = recipe::check(recipe_val, registry);
    if !errors.is_empty() {
        report.insert("errors".to_string(), json!(errors));
        return finish_report(report, &out_abs, started, opts.allow_fail);
    }

    let asm = match recipe::assemble(recipe_val, registry) {
        Ok(a) => a,
        Err(e) => {
            report.insert("errors".to_string(), json!([e.to_string()]));
            return finish_report(report, &out_abs, started, opts.allow_fail);
        }
    };

    let fam_name = opts
        .family_override
        .as_deref()
        .unwrap_or(asm.family.as_str());
    let mut family = profile.family(fam_name);
    if let Some(v) = opts.smooth {
        family.smooth = v;
    }
    if let Some(v) = opts.smooth_angle {
        family.smooth_angle = Some(v);
    }
    if let Some(v) = opts.bevel {
        family.bevel = v;
    }
    if let Some(v) = opts.bake {
        family.bake = v;
    }
    if let Some(v) = opts.bake_size {
        family.bake_size = v;
    }
    if let Some(v) = opts.bake_samples {
        family.bake_samples = v;
    }
    if let Some(v) = &opts.rig {
        family.rig = Some(absolutize_path(v).to_string_lossy().into_owned());
    }
    if let Some(v) = &opts.skin_mode {
        family.skin_mode = v.clone();
    }
    if let Some(v) = &opts.skin_bone {
        family.skin_bone = Some(v.clone());
    }
    if family.bake && family.smooth_angle.is_none() {
        family.smooth = true;
    }

    match family.skin_mode.as_str() {
        "none" | "transfer" | "bone" => {}
        other => {
            return Err(BuildError::Validation(format!(
                "skin_mode: unknown {other:?}; use none, transfer, or bone"
            )));
        }
    }
    if family.skin_mode == "bone"
        && family
            .skin_bone
            .as_deref()
            .is_none_or(|s| s.trim().is_empty())
    {
        return Err(BuildError::Validation(
            "skin_bone is required when skin_mode is 'bone'".to_string(),
        ));
    }
    if family.skin_mode != "none" && family.rig.is_none() {
        if let Some(ref_path) = &profile.reference {
            family.rig = Some(ref_path.to_string_lossy().into_owned());
        } else {
            return Err(BuildError::Validation(
                "skin_mode requires a rig .glb (--rig, family.rig, or foundry.reference)"
                    .to_string(),
            ));
        }
    }

    let mut warnings = Vec::new();
    let mut known_regions: BTreeSet<&str> =
        family.region_tints.keys().map(String::as_str).collect();
    known_regions.extend(family.region_materials.keys().map(String::as_str));
    let mesh_regions: BTreeSet<&str> = asm.mesh.regions.iter().map(String::as_str).collect();
    let missing_regions: Vec<String> = mesh_regions
        .difference(&known_regions)
        .map(|s| format!("'{s}'"))
        .collect();
    if !missing_regions.is_empty() {
        warnings.push(format!(
            "unlisted region(s) [{}]: no tint or region_materials entry (falling back to mid-grey)",
            missing_regions.join(", ")
        ));
    }
    if !opts.render && !opts.export_only && (family.rig.is_some() || family.skin_mode != "none") {
        warnings.push(
            "--no-render skips Blender so model.glb and --rig/--skin-mode were not exported; \
             use --export-only to export without rendering sheets"
                .to_string(),
        );
    }
    if !warnings.is_empty() {
        report.insert("warnings".to_string(), json!(warnings));
    }

    let open_regions = family.open_regions();
    let st = stats::mesh_stats(&asm, Some(&open_regions));
    let results = rules::check(&st, &family.to_rules());
    let stats_json = serde_json::to_value(&st).map_err(|e| BuildError::Json {
        path: out_abs.join("report.json"),
        message: e.to_string(),
    })?;
    report.insert("stats".to_string(), stats_json);
    report.insert("rules".to_string(), rules::as_json(&results));
    report.insert("mesh_hash".to_string(), json!(st.mesh_hash));

    write_pretty_json(&out_abs.join("parts.json"), &asm.parts_json(registry))?;

    let run_blender = opts.render || opts.export_only;
    if run_blender {
        let fast_glb = opts.export_only
            && !family.bake
            && family.bevel == 0.0
            && family.skin_mode == "none"
            && family.rig.is_none();

        if fast_glb {
            export_native_glb(&asm, &out_abs, &family, &mut report)?;
        } else {
            run_blender_stage(
                &asm,
                &out_abs,
                profile,
                &family,
                opts,
                &mut report,
                run_blender_job,
            )?;
            let blender_ok = report
                .get("blender_ok")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if !opts.export_only && blender_ok {
                sheet::compose_sheet(
                    &out_abs,
                    &Value::Object(report.clone()),
                    &family,
                    &profile.views,
                )?;
                report.insert("sheet".to_string(), json!("sheet.png"));
                if opts.mockup {
                    let size_s = format!(
                        "{} m",
                        st.size
                            .iter()
                            .map(|v| format!("{v:.2}"))
                            .collect::<Vec<_>>()
                            .join(" x ")
                    );
                    let title = format!("{}  ({} tris, {size_s})", asm.name, st.tris);
                    let subtitle = format!("family: {}", asm.family);
                    if let Some(mp) = sheet::compose_mockup(&out_abs, &title, &subtitle, None)?
                        && let Some(fname) = mp.file_name().and_then(|s| s.to_str())
                    {
                        report.insert("mockup".to_string(), json!(fname));
                    }
                }
            }
        }
    }

    let blender_ok = report
        .get("blender_ok")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let ok = rules::passed(&results) && (!run_blender || blender_ok);
    report.insert("ok".to_string(), json!(ok));

    finish_report(report, &out_abs, started, opts.allow_fail)
}

fn export_native_glb(
    asm: &Assembly,
    out_dir: &Path,
    family: &crate::profile::Family,
    report: &mut Map<String, Value>,
) -> Result<(), BuildError> {
    let user_set: BTreeSet<String> = family.user_region_materials.iter().cloned().collect();
    let mut region_materials = BTreeMap::new();
    let mut textures = BTreeMap::new();

    for (reg, spec) in &family.region_materials {
        region_materials.insert(reg.clone(), to_glb_material_spec(spec));
        if user_set.contains(reg) {
            for maybe_path in [&spec.texture, &spec.normal_map, &spec.roughness_map] {
                if let Some(path_str) = maybe_path
                    && !textures.contains_key(path_str)
                {
                    let p = Path::new(path_str);
                    if p.is_file() {
                        let bytes = fs::read(p).map_err(|source| BuildError::Io {
                            path: p.to_path_buf(),
                            source,
                        })?;
                        textures.insert(path_str.clone(), bytes);
                    }
                }
            }
        }
    }

    let glb_opts = WriteGlbOpts {
        region_tints: family.region_tints.clone(),
        region_materials,
        user_region_materials: Some(user_set),
        textures,
        smooth: family.smooth,
        smooth_angle: family.smooth_angle,
    };

    let glb_bytes = glb::write_glb(asm, &glb_opts)?;
    let glb_path = out_dir.join("model.glb");
    fs::write(&glb_path, &glb_bytes).map_err(|source| BuildError::Io {
        path: glb_path,
        source,
    })?;

    report.insert("blender_ok".to_string(), json!(true));
    report.insert("uv".to_string(), json!(true));
    report.insert("files".to_string(), json!(["model.glb"]));
    Ok(())
}

fn to_glb_material_spec(spec: &MaterialSpec) -> GlbMaterialSpec {
    GlbMaterialSpec {
        kind: spec.kind.clone(),
        base: spec.base,
        edge: spec.edge,
        tint: spec.tint,
        metallic: spec.metallic,
        roughness: spec.roughness,
        rough_min: spec.rough_min,
        rough_max: spec.rough_max,
        coat_weight: spec.coat_weight,
        alpha: spec.alpha,
        alpha_mode: spec.alpha_mode.clone(),
        alpha_cutoff: spec.alpha_cutoff,
        double_sided: spec.double_sided.unwrap_or(false),
        emission: spec.emission,
        emission_strength: spec.emission_strength,
        texture: spec.texture.clone(),
        normal_map: spec.normal_map.clone(),
        roughness_map: spec.roughness_map.clone(),
        uv_scale: spec.uv_scale,
    }
}

fn run_blender_stage<F>(
    asm: &Assembly,
    out_dir: &Path,
    profile: &Profile,
    family: &crate::profile::Family,
    opts: &BuildOptions,
    report: &mut Map<String, Value>,
    run_blender_job: F,
) -> Result<(), BuildError>
where
    F: FnOnce(Option<&Path>, &Path) -> Result<BlenderOutput, BuildError>,
{
    let work = out_dir.join("_work");
    fs::create_dir_all(&work).map_err(|source| BuildError::Io {
        path: work.clone(),
        source,
    })?;

    let mesh = &asm.mesh;
    let uvs: Vec<[[f64; 2]; 3]> = if let Some(vert_uvs) = &mesh.uvs
        && vert_uvs.len() == mesh.verts.len()
    {
        let fallback = if vert_uvs.iter().any(Option::is_none) {
            Some(geom::box_uvs(mesh))
        } else {
            None
        };
        mesh.faces
            .iter()
            .enumerate()
            .map(|(fi, &[a, b, c])| {
                if let (Some(ua), Some(ub), Some(uc)) = (vert_uvs[a], vert_uvs[b], vert_uvs[c]) {
                    [ua, ub, uc]
                } else {
                    fallback.as_ref().expect("computed when any None")[fi]
                }
            })
            .collect()
    } else {
        geom::box_uvs(mesh)
    };

    let parts_payload: Vec<Value> = asm
        .parts
        .iter()
        .map(|p| json!({"id": p.id, "faces": [p.faces.start, p.faces.end]}))
        .collect();
    let mut sockets_payload = Map::new();
    for (k, f) in &asm.sockets {
        sockets_payload.insert(k.clone(), frame_to_json(f));
    }

    let mut mesh_payload = Map::new();
    mesh_payload.insert("name".to_string(), json!(asm.name));
    mesh_payload.insert("verts".to_string(), json!(mesh.verts));
    mesh_payload.insert("faces".to_string(), json!(mesh.faces));
    mesh_payload.insert("regions".to_string(), json!(mesh.regions));
    mesh_payload.insert("uvs".to_string(), json!(uvs));
    mesh_payload.insert("parts".to_string(), Value::Array(parts_payload));
    mesh_payload.insert("sockets".to_string(), Value::Object(sockets_payload));
    if let Some(cols) = &mesh.colors
        && cols.len() == mesh.verts.len()
    {
        mesh_payload.insert("colors".to_string(), json!(cols));
    }

    let mesh_path = work.join("mesh.json");
    write_compact_json(&mesh_path, &Value::Object(mesh_payload))?;

    let views = if opts.export_only {
        Vec::new()
    } else {
        views_for_front(&family.front)?
    };
    let rig_resolved = family
        .rig
        .as_deref()
        .map(|r| absolutize_path(Path::new(r)).to_string_lossy().into_owned());
    let ref_str = profile
        .reference
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned());

    let job_payload = json!({
        "mesh": mesh_path.to_string_lossy(),
        "out_dir": out_dir.to_string_lossy(),
        "views": views,
        "size": family.render_size,
        "render_engine": family.render_engine,
        "export_only": opts.export_only,
        "show_rig_body": family.show_rig_body,
        "extent": family.extent,
        "region_tints": family.region_tints,
        "region_materials": family.region_materials,
        "user_region_materials": family.user_region_materials,
        "smooth": family.smooth,
        "smooth_angle": family.smooth_angle,
        "bevel": family.bevel,
        "bake": family.bake,
        "bake_size": family.bake_size,
        "bake_samples": family.bake_samples,
        "rig": rig_resolved,
        "skin_mode": family.skin_mode,
        "skin_bone": family.skin_bone,
        "reference": ref_str,
        "reference_offset": family.reference_offset,
    });

    let job_path = work.join("job.json");
    write_compact_json(&job_path, &job_payload)?;

    let proc_out = run_blender_job(opts.blender.as_deref(), &job_path);

    let result_path = out_dir.join("result.json");
    let result_val = if result_path.is_file() {
        let txt = fs::read_to_string(&result_path).unwrap_or_default();
        serde_json::from_str::<Value>(&txt).unwrap_or_else(|_| json!({"ok": false}))
    } else {
        json!({"ok": false})
    };

    let _ = fs::remove_file(&result_path);
    let _ = fs::remove_dir_all(&work);

    let proc_out = proc_out?;
    let blender_ok = result_val
        .get("ok")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let uv = result_val
        .get("uv_layers")
        .and_then(Value::as_u64)
        .unwrap_or(0)
        > 0;
    let files = result_val
        .get("files")
        .cloned()
        .unwrap_or_else(|| json!([]));

    report.insert("blender_ok".to_string(), json!(blender_ok));
    report.insert("uv".to_string(), json!(uv));
    report.insert("files".to_string(), files);

    if !blender_ok {
        let err_msg = result_val
            .get("error")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| tail_chars(&proc_out.stdout, 2000));
        let full_msg = format!("blender: {err_msg}");
        let errs = report
            .entry("errors".to_string())
            .or_insert_with(|| json!([]));
        if let Some(arr) = errs.as_array_mut() {
            arr.push(json!(full_msg));
        }
    }

    Ok(())
}

fn finish_report(
    mut report: Map<String, Value>,
    out_dir: &Path,
    started: Instant,
    allow_fail: bool,
) -> Result<Value, BuildError> {
    let secs = (started.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    report.insert("seconds".to_string(), json!(secs));
    let val = Value::Object(report);
    write_pretty_json(&out_dir.join("report.json"), &val)?;

    if !allow_fail && !val.get("ok").and_then(Value::as_bool).unwrap_or(false) {
        let name = val.get("name").and_then(Value::as_str).unwrap_or("variant");
        return Err(BuildError::Failed(format!("{name} failed checks or build")));
    }
    Ok(val)
}

fn tail_chars(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_string()
    } else {
        s.chars().skip(count - max_chars).collect()
    }
}

fn write_pretty_json(path: &Path, val: &Value) -> Result<(), BuildError> {
    let txt = serde_json::to_string_pretty(val).map_err(|e| BuildError::Json {
        path: path.to_path_buf(),
        message: e.to_string(),
    })?;
    fs::write(path, txt.as_bytes()).map_err(|source| BuildError::Io {
        path: path.to_path_buf(),
        source,
    })
}

fn write_compact_json(path: &Path, val: &Value) -> Result<(), BuildError> {
    let txt = serde_json::to_string(val).map_err(|e| BuildError::Json {
        path: path.to_path_buf(),
        message: e.to_string(),
    })?;
    fs::write(path, txt.as_bytes()).map_err(|source| BuildError::Io {
        path: path.to_path_buf(),
        source,
    })
}

fn absolutize_path(p: &Path) -> PathBuf {
    let raw = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(p)
    };
    let mut out = PathBuf::new();
    for comp in raw.components() {
        match comp {
            Component::Prefix(pr) => out.push(pr.as_os_str()),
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

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma, Rgb, RgbImage};

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .to_path_buf()
    }

    fn write_test_png(path: &Path, w: u32, h: u32, rgb: [u8; 3]) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        RgbImage::from_pixel(w, h, Rgb(rgb)).save(path).unwrap();
    }

    #[test]
    fn export_only_fast_path_builds_greatsword_without_blender() {
        let tmp = std::env::temp_dir().join(format!("foundry_build_fast_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);

        let root = repo_root();
        let profile = Profile::load(Some(&root.join("examples").join("profile.toml"))).unwrap();
        let sword_path = root.join("examples").join("weapon").join("greatsword.json");

        let opts = BuildOptions {
            render: true,
            export_only: true,
            // Point to a non-existent Blender to prove fast-path skips Blender completely.
            blender: Some(tmp.join("nonexistent_blender")),
            ..Default::default()
        };

        let out_dir = tmp.join("sword_fast");
        let report = build_path(&sword_path, &out_dir, &profile, &opts).unwrap();

        assert_eq!(report["ok"], json!(true));
        assert_eq!(report["name"], json!("greatsword"));
        assert_eq!(report["family"], json!("weapon"));
        assert_eq!(report["blender_ok"], json!(true));
        assert_eq!(report["uv"], json!(true));
        assert_eq!(report["files"], json!(["model.glb"]));
        assert!(report["stats"]["tris"].as_u64().unwrap() > 0);
        assert!(out_dir.join("parts.json").is_file());
        assert!(out_dir.join("report.json").is_file());
        assert!(out_dir.join("recipe.json").is_file());
        assert!(!out_dir.join("_work").exists());

        let glb_bytes = fs::read(out_dir.join("model.glb")).unwrap();
        let glb_json = glb::read_glb_json(&glb_bytes).unwrap();
        assert_eq!(glb_json["asset"]["version"], "2.0");
        assert_eq!(glb_json["meshes"][0]["name"], "greatsword");
        let node_names: Vec<&str> = glb_json["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|n| n["name"].as_str())
            .collect();
        assert!(node_names.contains(&"socket_grip"));
        assert!(node_names.contains(&"socket_tip"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn export_only_fast_path_embeds_user_region_material_textures() {
        let tmp = std::env::temp_dir().join(format!("foundry_build_tex_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let tex_path = tmp.join("albedo.png");
        write_test_png(&tex_path, 4, 4, [200, 100, 50]);

        let toml_str = r#"
[foundry]
root = "."

[family.prop.region_materials.crate_wood]
texture = "albedo.png"
roughness = 0.6
metallic = 0.0
"#;
        let profile = Profile::from_toml_str(toml_str, &tmp, None, "test.toml").unwrap();
        let rec = json!({
            "family": "prop",
            "name": "crate",
            "parts": [{"id": "box", "part": "block", "region": "crate_wood", "size": [0.5, 0.5, 0.5]}]
        });
        let opts = BuildOptions {
            render: true,
            export_only: true,
            ..Default::default()
        };

        let out_dir = tmp.join("out");
        let report = build(&rec, &out_dir, &profile, &opts).unwrap();
        assert_eq!(report["ok"], json!(true));
        let glb_bytes = fs::read(out_dir.join("model.glb")).unwrap();
        let glb_json = glb::read_glb_json(&glb_bytes).unwrap();
        assert_eq!(glb_json["images"].as_array().unwrap().len(), 1);
        assert_eq!(glb_json["textures"].as_array().unwrap().len(), 1);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn no_render_skips_glb_and_records_rig_warning() {
        let tmp =
            std::env::temp_dir().join(format!("foundry_build_norender_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let rig = tmp.join("rig.glb");
        fs::write(&rig, b"glTF").unwrap();

        let profile = Profile::default_in(&tmp);
        let rec = json!({
            "family": "armor",
            "name": "pauldron",
            "parts": [{"id": "lame", "part": "shell_lame"}]
        });
        let opts = BuildOptions {
            render: false,
            export_only: false,
            rig: Some(rig),
            skin_mode: Some("transfer".to_string()),
            ..Default::default()
        };

        let out_dir = tmp.join("out");
        let report = build(&rec, &out_dir, &profile, &opts).unwrap();
        assert_eq!(report["ok"], json!(true));
        assert!(!out_dir.join("model.glb").exists());
        assert!(out_dir.join("report.json").is_file());
        let warnings = report["warnings"].as_array().unwrap();
        assert!(warnings.iter().any(|w| {
            w.as_str()
                .is_some_and(|s| s.contains("--no-render skips Blender"))
        }));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn mock_blender_build_creates_sheet_and_mockup_and_cleans_work() {
        let tmp = std::env::temp_dir().join(format!("foundry_build_mock_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let root = repo_root();
        let profile = Profile::load(Some(&root.join("examples").join("profile.toml"))).unwrap();
        let sword_raw =
            fs::read_to_string(root.join("examples").join("weapon").join("greatsword.json"))
                .unwrap();
        let sword_val = recipe::load_str(&sword_raw, "greatsword").unwrap();
        let registry = PartRegistry::with_builtins();

        let out_dir = tmp.join("mock_out");
        let opts = BuildOptions {
            render: true,
            export_only: false,
            mockup: true,
            bake: Some(true),
            bake_size: Some(512),
            bevel: Some(0.005),
            ..Default::default()
        };

        let mut captured_job: Option<Value> = None;
        let report = build_with_runner(
            &sword_val,
            &out_dir,
            &profile,
            &registry,
            &opts,
            |_, job_p| {
                let job: Value = serde_json::from_str(&fs::read_to_string(job_p).unwrap()).unwrap();
                let mesh_p = PathBuf::from(job["mesh"].as_str().unwrap());
                assert!(mesh_p.is_file());
                let odir = PathBuf::from(job["out_dir"].as_str().unwrap());
                for name in [
                    "front",
                    "side",
                    "back",
                    "three_quarter",
                    "top",
                    "wire",
                    "scale",
                ] {
                    write_test_png(
                        &odir.join("renders").join(format!("{name}.png")),
                        64,
                        64,
                        [110, 120, 130],
                    );
                }
                let mut sil = GrayImage::from_pixel(64, 64, Luma([255]));
                for y in 16..48 {
                    for x in 24..40 {
                        sil.put_pixel(x, y, Luma([0]));
                    }
                }
                sil.save(odir.join("renders").join("silhouette.png"))
                    .unwrap();
                fs::write(odir.join("model.glb"), b"glTF-mock").unwrap();
                fs::write(
                    odir.join("result.json"),
                    json!({"ok": true, "files": ["model.glb", "parts.glb"], "uv_layers": 1})
                        .to_string(),
                )
                .unwrap();
                captured_job = Some(job);
                Ok(BlenderOutput {
                    status: 0,
                    stdout: String::new(),
                    timed_out: false,
                })
            },
        )
        .unwrap();

        let job = captured_job.unwrap();
        assert_eq!(job["bake"], json!(true));
        assert_eq!(job["smooth"], json!(true));
        assert_eq!(job["bake_size"], json!(512));
        assert_eq!(job["bevel"], json!(0.005));
        assert_eq!(job["views"].as_array().unwrap().len(), 8);

        assert_eq!(report["ok"], json!(true));
        assert_eq!(report["blender_ok"], json!(true));
        assert_eq!(report["sheet"], json!("sheet.png"));
        assert_eq!(report["mockup"], json!("mockup.png"));
        assert!(out_dir.join("sheet.png").is_file());
        assert!(out_dir.join("mockup.png").is_file());
        assert!(!out_dir.join("_work").exists());
        assert!(!out_dir.join("result.json").exists());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn build_many_runs_bounded_pool_and_preserves_order() {
        let tmp = std::env::temp_dir().join(format!("foundry_build_many_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let mut profile = Profile::default_in(&tmp);
        profile.parallel = 2;

        let jobs: Vec<(Value, PathBuf)> = (0..5)
            .map(|i| {
                let rec = json!({
                    "family": "prop",
                    "name": format!("box_{i}"),
                    "parts": [{"id": "b", "part": "block", "size": [0.2 + 0.05 * (i as f64), 0.2, 0.2]}]
                });
                (rec, tmp.join(format!("out_{i}")))
            })
            .collect();

        let opts = BuildOptions {
            render: true,
            export_only: true,
            ..Default::default()
        };
        let reports = build_many(&jobs, &profile, &opts).unwrap();
        assert_eq!(reports.len(), 5);
        for (i, rep) in reports.iter().enumerate() {
            assert_eq!(rep["ok"], json!(true));
            assert_eq!(rep["name"], json!(format!("box_{i}")));
            assert!(tmp.join(format!("out_{i}")).join("model.glb").is_file());
        }

        let _ = fs::remove_dir_all(&tmp);
    }
}
