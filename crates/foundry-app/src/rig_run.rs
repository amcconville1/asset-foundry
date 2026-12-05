//! Procedural humanoid rig and concept-to-3D rig orchestration,
//! matching `foundry/rig/humanoid.py` and `foundry/rig/from_concept.py`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use foundry_core::rig::{
    BONE_NAMES, ConceptRigSpec, Proportions, RigError, RigExtensions, RigFeatures, bone_masks_map,
    compute_joints, skeleton_fingerprint, validate_concept_spec, validate_rig_spec,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

use crate::blender::{self, BlenderError, BlenderOutput, run_process_with_timeout};
use crate::profile::Profile;
use crate::sheet::{self, SheetError};

pub const DEFAULT_GPU_TIMEOUT: Duration = Duration::from_secs(600);

const GPU_WORKER_SNIPPET: &str = r#"
import json, sys
from pathlib import Path
from PIL import Image
import rembg
import torch
import trimesh
from diffusers import ModularPipelineBlocks

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
src = Path(cfg["image"])
rgba_path = Path(cfg["rgba_png"])
raw_glb = Path(cfg["raw_glb"])

im = Image.open(src).convert("RGB")
if src.suffix.lower() == ".png":
    raw_im = Image.open(src)
    if raw_im.mode == "RGBA" and raw_im.getextrema()[3][0] < 240:
        rgba = raw_im
    else:
        rgba = rembg.remove(im)
else:
    rgba = rembg.remove(im)
rgba_path.parent.mkdir(parents=True, exist_ok=True)
rgba.save(rgba_path)

if cfg.get("run_3d", True):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for local image-to-3D generation (or pass --mesh <existing.glb>)")
    blocks = ModularPipelineBlocks.from_pretrained(
        cfg["model_blocks"],
        trust_remote_code=True,
        components_repo=cfg["model_weights"],
        trust_components_code=True,
    )
    pipe = blocks.init_pipeline()
    pipe.load_components(dtype=torch.float16)
    pipe.to("cuda")
    state = pipe(
        image=rgba,
        num_inference_steps=int(cfg["steps"]),
        octree_resolution=int(cfg["octree"]),
        generator=torch.manual_seed(int(cfg["seed"])),
    )
    raw_m = state.values["meshes"]
    if isinstance(raw_m, (list, tuple)):
        raw_m = raw_m[0]
    if hasattr(raw_m, "export"):
        mesh = raw_m
    elif isinstance(raw_m, dict) and "vertices" in raw_m and "faces" in raw_m:
        mesh = trimesh.Trimesh(vertices=raw_m["vertices"], faces=raw_m["faces"], process=False)
    elif hasattr(raw_m, "mesh_v") and hasattr(raw_m, "mesh_f"):
        mesh = trimesh.Trimesh(vertices=raw_m.mesh_v, faces=raw_m.mesh_f, process=False)
    elif hasattr(raw_m, "verts") and hasattr(raw_m, "faces"):
        mesh = trimesh.Trimesh(vertices=raw_m.verts, faces=raw_m.faces, process=False)
    else:
        raise RuntimeError(f"Unsupported mesh output type: {type(raw_m)}")
    raw_glb.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(raw_glb))
"#;

#[derive(Debug, Error)]
pub enum RigRunError {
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
    #[error("image error for {path}: {source}")]
    Image {
        path: PathBuf,
        #[source]
        source: image::ImageError,
    },
    #[error(transparent)]
    Rig(#[from] RigError),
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
pub struct RigBuildOptions {
    pub render: bool,
    pub rom: bool,
    pub export_only: bool,
    pub blender: Option<PathBuf>,
    pub timeout: Duration,
}

impl Default for RigBuildOptions {
    fn default() -> Self {
        Self {
            render: true,
            rom: false,
            export_only: false,
            blender: None,
            timeout: blender::DEFAULT_TIMEOUT,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RigCheckReport {
    pub ok: bool,
    pub name: String,
    pub skeleton_hash: String,
    pub proportions: Proportions,
    pub features: RigFeatures,
    pub extensions: RigExtensions,
    pub bones: Vec<String>,
    pub bone_count: usize,
    pub bone_masks: BTreeMap<String, Vec<String>>,
    pub arm_reach_m: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RigReport {
    pub ok: bool,
    pub name: String,
    pub skeleton_hash: String,
    pub proportions: Proportions,
    pub features: RigFeatures,
    pub extensions: RigExtensions,
    pub bones: Vec<String>,
    pub bone_count: usize,
    pub bone_masks: BTreeMap<String, Vec<String>>,
    pub arm_reach_m: f64,
    pub skin_qa: Value,
    pub files: Vec<String>,
    pub tris: usize,
}

#[derive(Debug, Clone)]
pub struct ConceptRigOptions {
    pub render: bool,
    pub export_only: bool,
    pub blender: Option<PathBuf>,
    pub gpu_python: Option<PathBuf>,
    pub timeout: Duration,
    pub gpu_timeout: Duration,
}

impl Default for ConceptRigOptions {
    fn default() -> Self {
        Self {
            render: true,
            export_only: false,
            blender: None,
            gpu_python: None,
            timeout: blender::DEFAULT_TIMEOUT,
            gpu_timeout: DEFAULT_GPU_TIMEOUT,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ConceptCliOverrides {
    pub image: Option<String>,
    pub mesh: Option<String>,
    pub name: Option<String>,
    pub height: Option<f64>,
    pub target_tris: Option<usize>,
    pub steps: Option<usize>,
    pub octree: Option<usize>,
    pub gpu_python: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConceptRigReport {
    pub ok: bool,
    pub name: String,
    pub source_image: Option<String>,
    pub source_mesh: String,
    pub proportions: Proportions,
    pub bones: Vec<String>,
    pub bone_count: usize,
    pub arm_reach_m: f64,
    pub bounds: Option<Value>,
    pub files: Vec<String>,
    pub tris: usize,
}

/// Pure validation and fingerprint check of a procedural humanoid rig spec (no Blender).
pub fn check_rig_spec(raw_spec: &Value) -> Result<RigCheckReport, RigRunError> {
    let spec = validate_rig_spec(raw_spec)?;
    let joints = compute_joints(&spec.proportions, Some(&spec.extensions))?;
    let skel_hash = skeleton_fingerprint(&joints);
    let masks = build_bone_masks(&joints);
    let bones: Vec<String> = joints.keys().cloned().collect();
    let bone_count = bones.len();
    let arm_reach_m = round4(spec.proportions.upper_arm + spec.proportions.lower_arm);

    Ok(RigCheckReport {
        ok: true,
        name: spec.name,
        skeleton_hash: skel_hash,
        proportions: spec.proportions,
        features: spec.features,
        extensions: spec.extensions,
        bones,
        bone_count,
        bone_masks: masks,
        arm_reach_m,
    })
}

/// Build a procedural humanoid rig `.glb` in Blender and write `rig_report.json`.
pub fn build_rig(
    raw_spec: &Value,
    out_dir: &Path,
    profile: Option<&Profile>,
    opts: &RigBuildOptions,
) -> Result<RigReport, RigRunError> {
    let exe = resolve_blender_exe(opts.blender.as_deref(), profile)?;
    build_rig_with_runner(raw_spec, out_dir, opts, |script, job_path, timeout| {
        let jp = job_path.to_string_lossy();
        blender::run_embedded(&exe, script, &[&jp], timeout)
    })
}

/// Build a procedural humanoid rig using an injected Blender runner (for tests/mocking).
pub fn build_rig_with_runner<F>(
    raw_spec: &Value,
    out_dir: &Path,
    opts: &RigBuildOptions,
    mut run_blender: F,
) -> Result<RigReport, RigRunError>
where
    F: FnMut(&str, &Path, Duration) -> Result<BlenderOutput, BlenderError>,
{
    let spec = validate_rig_spec(raw_spec)?;
    let joints = compute_joints(&spec.proportions, Some(&spec.extensions))?;
    let skel_hash = skeleton_fingerprint(&joints);

    fs::create_dir_all(out_dir).map_err(|source| RigRunError::Io {
        path: out_dir.to_path_buf(),
        source,
    })?;
    let out_dir_abs = resolve_abs(out_dir);
    let effective_render = opts.render && !opts.export_only;

    let job = json!({
        "name": spec.name,
        "out_dir": out_dir_abs.to_string_lossy(),
        "proportions": spec.proportions,
        "features": spec.features,
        "joints": joints,
        "materials": spec.materials,
        "body_style": spec.body_style,
        "render": effective_render,
        "rom": opts.rom,
        "size": spec.render_size,
    });
    let job_path = out_dir.join("rig_job.json");
    write_json_pretty(&job_path, &job)?;

    let proc_out = run_blender("rig_job.py", &job_path, opts.timeout)?;
    let res = read_blender_result(out_dir, &proc_out, "rig job")?;

    let mut files = extract_string_list(res.get("files"));
    let tris = res.get("tris").and_then(Value::as_u64).unwrap_or(0) as usize;
    let skin_qa = res
        .get("skin_qa")
        .filter(|v| !v.is_null())
        .cloned()
        .unwrap_or_else(|| json!({}));

    if effective_render {
        let subtitle = format!(
            "height {:.2}m  |  {} tris  |  hash {}  |  style: {} / {} / {}",
            spec.proportions.height,
            tris,
            skel_hash,
            spec.features.torso_garment.as_str(),
            spec.features.shading.as_str(),
            spec.features.head_style.as_str(),
        );
        if sheet::compose_turnaround(out_dir, &spec.name, &subtitle)?.is_some() {
            files.push("turnaround.png".to_string());
        }
    }
    if opts.rom {
        let max_inf = skin_qa
            .get("max_influences")
            .and_then(Value::as_u64)
            .map(|n| n.to_string())
            .unwrap_or_else(|| "?".to_string());
        let unweighted = skin_qa
            .get("unweighted_verts")
            .and_then(Value::as_u64)
            .map(|n| n.to_string())
            .unwrap_or_else(|| "?".to_string());
        let rom_sub = format!("hash {skel_hash}  |  max_inf={max_inf}  |  unweighted={unweighted}");
        if sheet::compose_rom_sheet(out_dir, &spec.name, &rom_sub)?.is_some() {
            files.push("rom_sheet.png".to_string());
        }
    }

    let masks = build_bone_masks(&joints);
    let bones: Vec<String> = joints.keys().cloned().collect();
    let bone_count = bones.len();
    let report = RigReport {
        ok: true,
        name: spec.name,
        skeleton_hash: skel_hash,
        proportions: spec.proportions,
        features: spec.features,
        extensions: spec.extensions,
        bones,
        bone_count,
        bone_masks: masks,
        arm_reach_m: round4(spec.proportions.upper_arm + spec.proportions.lower_arm),
        skin_qa,
        files,
        tris,
    };
    write_json_pretty(&out_dir.join("rig_report.json"), &report)?;
    Ok(report)
}

/// Apply CLI overrides (`--image`, `--mesh`, `--name`, `--height`, etc.) to a concept-rig spec JSON object.
pub fn merge_concept_overrides(
    raw_spec: &mut Value,
    ov: &ConceptCliOverrides,
) -> Result<(), RigRunError> {
    if raw_spec.is_null() {
        *raw_spec = json!({});
    }
    let obj = raw_spec.as_object_mut().ok_or_else(|| {
        RigError::Validation("concept-rig spec must be a JSON object".to_string())
    })?;

    if let Some(img) = &ov.image {
        obj.insert("image".into(), json!(img));
    }
    if let Some(mesh) = &ov.mesh {
        obj.insert("mesh".into(), json!(mesh));
    }
    if let Some(name) = &ov.name {
        obj.insert("name".into(), json!(name));
    }
    if let Some(height) = ov.height {
        let props = obj.entry("proportions").or_insert_with(|| json!({}));
        let props_obj = props.as_object_mut().ok_or_else(|| {
            RigError::Validation("rig 'proportions' must be a JSON object".to_string())
        })?;
        props_obj.insert("height".into(), json!(height));
    }
    if let Some(tris) = ov.target_tris {
        obj.insert("target_tris".into(), json!(tris));
    }
    if let Some(steps) = ov.steps {
        obj.insert("steps".into(), json!(steps));
    }
    if let Some(octree) = ov.octree {
        obj.insert("octree".into(), json!(octree));
    }
    if let Some(py) = &ov.gpu_python {
        obj.insert("gpu_python".into(), json!(py));
    }
    Ok(())
}

/// Validate a concept-rig spec without running GPU or Blender stages.
pub fn check_concept_spec(raw_spec: &Value) -> Result<ConceptRigSpec, RigRunError> {
    Ok(validate_concept_spec(raw_spec)?)
}

/// Native PNG alpha check via `image` crate (`min_alpha < 240`).
///
/// Returns `true` when `path` is a `.png` carrying an alpha channel whose minimum
/// alpha byte is strictly `< 240`, allowing concept-rig to skip `_run_gpu_stage` rembg.
pub fn png_has_transparent_alpha(path: &Path) -> Result<bool, RigRunError> {
    let is_png = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("png"));
    if !is_png {
        return Ok(false);
    }
    let img = image::open(path).map_err(|source| RigRunError::Image {
        path: path.to_path_buf(),
        source,
    })?;
    if !img.color().has_alpha() {
        return Ok(false);
    }
    let rgba = img.to_rgba8();
    let min_alpha = rgba.pixels().map(|p| p.0[3]).min().unwrap_or(255);
    Ok(min_alpha < 240)
}

/// Build a rigged universal-skeleton `.glb` from a 2D concept image and/or raw 3D mesh.
pub fn build_concept_rig(
    raw_spec: &Value,
    out_dir: &Path,
    profile: Option<&Profile>,
    opts: &ConceptRigOptions,
) -> Result<ConceptRigReport, RigRunError> {
    let exe = resolve_blender_exe(opts.blender.as_deref(), profile)?;
    build_concept_rig_with_runners(
        raw_spec,
        out_dir,
        opts,
        |script, job_path, timeout| {
            let jp = job_path.to_string_lossy();
            blender::run_embedded(&exe, script, &[&jp], timeout)
        },
        run_gpu_stage,
    )
}

/// Build a concept rig using injected Blender and GPU runners (for unit testing).
pub fn build_concept_rig_with_runners<FB, FG>(
    raw_spec: &Value,
    out_dir: &Path,
    opts: &ConceptRigOptions,
    mut run_blender: FB,
    mut run_gpu: FG,
) -> Result<ConceptRigReport, RigRunError>
where
    FB: FnMut(&str, &Path, Duration) -> Result<BlenderOutput, BlenderError>,
    FG: FnMut(
        &ConceptRigSpec,
        &Path,
        bool,
        Option<&Path>,
        Duration,
    ) -> Result<(PathBuf, Option<PathBuf>), RigRunError>,
{
    let cfg = validate_concept_spec(raw_spec)?;
    fs::create_dir_all(out_dir).map_err(|source| RigRunError::Io {
        path: out_dir.to_path_buf(),
        source,
    })?;

    let image_path = cfg.image.as_deref().map(|p| resolve_abs(Path::new(p)));
    let mut mesh_path = cfg.mesh.as_deref().map(|p| resolve_abs(Path::new(p)));

    if let Some(ip) = &image_path
        && !ip.is_file()
    {
        return Err(RigRunError::NotFound(format!(
            "concept image not found: {}",
            ip.display()
        )));
    }
    if let Some(mp) = &mesh_path
        && !mp.is_file()
    {
        return Err(RigRunError::NotFound(format!(
            "input mesh not found: {}",
            mp.display()
        )));
    }

    let mut rgba_png: Option<PathBuf> = None;
    let gpu_py_override = opts.gpu_python.as_deref();

    if mesh_path.is_none() {
        let (rgba, generated) = run_gpu(&cfg, out_dir, true, gpu_py_override, opts.gpu_timeout)?;
        rgba_png = Some(rgba);
        mesh_path = generated;
    } else if let Some(ip) = &image_path {
        if png_has_transparent_alpha(ip)? {
            rgba_png = Some(ip.clone());
        } else {
            let (rgba, _) = run_gpu(&cfg, out_dir, false, gpu_py_override, opts.gpu_timeout)?;
            rgba_png = Some(rgba);
        }
    }

    let resolved_mesh = mesh_path
        .ok_or_else(|| RigRunError::Runtime("concept-rig produced no mesh path".to_string()))?;

    let joints = compute_joints(&cfg.proportions, None)?;
    let out_dir_abs = resolve_abs(out_dir);
    let effective_render = opts.render && !opts.export_only;

    let job = json!({
        "name": cfg.name,
        "raw_glb": resolved_mesh.to_string_lossy(),
        "rgba_png": rgba_png.as_ref().map(|p| p.to_string_lossy().into_owned()),
        "out_dir": out_dir_abs.to_string_lossy(),
        "proportions": cfg.proportions,
        "joints": joints,
        "target_tris": cfg.target_tris,
        "erode_edge": cfg.erode_edge,
        "rot_z_deg": cfg.rot_z_deg,
        "render": effective_render,
        "size": cfg.render_size,
    });
    let job_path = out_dir.join("concept_rig_job.json");
    write_json_pretty(&job_path, &job)?;

    let proc_out = run_blender("concept_rig_job.py", &job_path, opts.timeout)?;
    let res = read_blender_result(out_dir, &proc_out, "concept-rig Blender job")?;

    let mut files = extract_string_list(res.get("files"));
    let tris = res.get("tris").and_then(Value::as_u64).unwrap_or(0) as usize;
    let bounds = res.get("bounds").filter(|v| !v.is_null()).cloned();

    if effective_render {
        let subtitle = format!(
            "height {:.2}m | {} tris | {} bones",
            cfg.proportions.height,
            tris,
            joints.len()
        );
        if sheet::compose_concept_turnaround(out_dir, &cfg.name, &subtitle, image_path.as_deref())?
            .is_some()
        {
            files.push("turnaround.png".to_string());
        }
    }

    let report = ConceptRigReport {
        ok: true,
        name: cfg.name,
        source_image: image_path.map(|p| p.to_string_lossy().into_owned()),
        source_mesh: resolved_mesh.to_string_lossy().into_owned(),
        proportions: cfg.proportions,
        bones: joints.keys().cloned().collect(),
        bone_count: joints.len(),
        arm_reach_m: round4(cfg.proportions.upper_arm + cfg.proportions.lower_arm),
        bounds,
        files,
        tris,
    };
    write_json_pretty(&out_dir.join("rig_report.json"), &report)?;
    Ok(report)
}

fn run_gpu_stage(
    cfg: &ConceptRigSpec,
    out_dir: &Path,
    run_3d: bool,
    gpu_python_override: Option<&Path>,
    timeout: Duration,
) -> Result<(PathBuf, Option<PathBuf>), RigRunError> {
    let image_raw = cfg.image.as_deref().ok_or_else(|| {
        RigRunError::Runtime("GPU stage requires a concept 'image' path".to_string())
    })?;
    let image_abs = resolve_abs(Path::new(image_raw));
    let out_abs = resolve_abs(out_dir);
    let rgba_png = out_abs.join("concept_rgba.png");
    let raw_glb = out_abs.join("raw_mesh.glb");

    let worker_cfg = json!({
        "image": image_abs.to_string_lossy(),
        "rgba_png": rgba_png.to_string_lossy(),
        "raw_glb": raw_glb.to_string_lossy(),
        "run_3d": run_3d,
        "steps": cfg.steps,
        "octree": cfg.octree,
        "seed": cfg.seed,
        "model_blocks": cfg.model_blocks,
        "model_weights": cfg.model_weights,
    });
    let cfg_path = out_dir.join("gen3d_job.json");
    write_json_pretty(&cfg_path, &worker_cfg)?;

    let py_exe = if let Some(ov) = gpu_python_override {
        ov.to_path_buf()
    } else if let Some(spec_py) = cfg.gpu_python.as_deref() {
        PathBuf::from(spec_py)
    } else {
        default_python_exe()
    };

    let mut cmd = Command::new(&py_exe);
    cmd.arg("-c").arg(GPU_WORKER_SNIPPET).arg(&cfg_path);
    let out =
        run_process_with_timeout(&mut cmd, None, timeout).map_err(|source| RigRunError::Io {
            path: py_exe.clone(),
            source,
        })?;

    if out.timed_out || out.status != 0 {
        let err = out.merged.trim();
        if err.contains("No module named") {
            return Err(RigRunError::Runtime(format!(
                "Missing optional concept-to-3D dependencies in {}.\n\
                 Install them into a CUDA Python venv (`pip install Pillow diffusers \
                 transformers accelerate trimesh rembg scikit-image einops omegaconf`) \
                 and pass `--gpu-python <venv>/python`, or supply `--mesh <sculpt.glb>` \
                 with an RGBA concept image.\n\
                 Details:\n{}",
                py_exe.display(),
                tail_chars(err, 800)
            )));
        }
        return Err(RigRunError::Runtime(format!(
            "Concept-to-3D stage failed (rc={}):\n{}",
            out.status,
            tail_chars(err, 1200)
        )));
    }

    Ok((rgba_png, if run_3d { Some(raw_glb) } else { None }))
}

fn default_python_exe() -> PathBuf {
    #[cfg(windows)]
    {
        PathBuf::from("python")
    }
    #[cfg(not(windows))]
    {
        PathBuf::from("python3")
    }
}

fn build_bone_masks(
    joints: &BTreeMap<String, foundry_core::rig::JointDef>,
) -> BTreeMap<String, Vec<String>> {
    let mut masks = bone_masks_map();
    let cloth_bones: Vec<String> = joints
        .keys()
        .filter(|b| !BONE_NAMES.contains(&b.as_str()) && !b.starts_with("forearm_twist_"))
        .cloned()
        .collect();
    if !cloth_bones.is_empty() {
        masks.insert("cloth".to_string(), cloth_bones);
    }
    masks
}

fn resolve_blender_exe(
    override_path: Option<&Path>,
    profile: Option<&Profile>,
) -> Result<PathBuf, RigRunError> {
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
) -> Result<Value, RigRunError> {
    let res_path = out_dir.join("result.json");
    if !res_path.is_file() {
        return Err(RigRunError::Runtime(format!(
            "{label} failed (rc={}):\n{}",
            proc_out.status,
            tail_chars(&proc_out.stdout, 1500)
        )));
    }
    let txt = fs::read_to_string(&res_path).map_err(|source| RigRunError::Io {
        path: res_path.clone(),
        source,
    })?;
    let res: Value = serde_json::from_str(&txt).map_err(|source| RigRunError::Json {
        path: Some(res_path),
        source,
    })?;
    if res.get("ok").and_then(Value::as_bool) != Some(true) {
        let msg = res
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or_else(|| tail_chars(&proc_out.stdout, 1500));
        return Err(RigRunError::Runtime(format!("{label} error:\n{msg}")));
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

fn write_json_pretty<T: Serialize>(path: &Path, value: &T) -> Result<(), RigRunError> {
    let txt = serde_json::to_string_pretty(value).map_err(|source| RigRunError::Json {
        path: Some(path.to_path_buf()),
        source,
    })?;
    fs::write(path, txt).map_err(|source| RigRunError::Io {
        path: path.to_path_buf(),
        source,
    })
}

fn round4(v: f64) -> f64 {
    if !v.is_finite() {
        return v;
    }
    let parsed: f64 = format!("{v:.4}").parse().unwrap_or(0.0);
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
    use image::{Rgb, RgbImage, Rgba, RgbaImage};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn temp_dir(tag: &str) -> PathBuf {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("foundry_rig_run_{tag}_{}_{n}", std::process::id()));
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

    fn write_rgba_png(path: &Path, w: u32, h: u32, bg: [u8; 4], fg: Option<[u8; 4]>) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let mut im = RgbaImage::from_pixel(w, h, Rgba(bg));
        if let Some(px) = fg {
            for y in 2..(h.saturating_sub(2)) {
                for x in 2..(w.saturating_sub(2)) {
                    im.put_pixel(x, y, Rgba(px));
                }
            }
        }
        im.save(path).unwrap();
    }

    #[test]
    fn check_rig_spec_computes_fingerprint_and_cloth_mask() {
        let spec = json!({
            "name": "paladin",
            "proportions": {"height": 1.85, "shoulder_height": 1.50, "hip_height": 0.96},
            "extensions": {
                "forearm_twist": true,
                "cloth_chains": ["cape"]
            }
        });
        let rep = check_rig_spec(&spec).unwrap();
        assert!(rep.ok);
        assert_eq!(rep.name, "paladin");
        assert_eq!(rep.skeleton_hash.len(), 16);
        assert_eq!(rep.bone_count, 29 + 2 + 3);
        assert!(rep.bone_masks.contains_key("upper_body"));
        assert_eq!(
            rep.bone_masks["cloth"],
            vec!["cape_01", "cape_02", "cape_03"]
        );
        assert!((rep.arm_reach_m - 0.59).abs() < 1e-6);
    }

    #[test]
    fn build_rig_writes_rig_job_composes_turnaround_and_rom_sheet_and_report() {
        let dir = temp_dir("rig_mock");
        let spec = json!({
            "name": "hero_test",
            "proportions": {"height": 1.85, "shoulder_height": 1.50, "hip_height": 0.96},
            "features": {"torso_garment": "doublet", "shading": "smooth", "head_style": "sculpted_clean"},
            "extensions": {"cloth_chains": ["cape"]},
            "materials": {"tunic": [0.2, 0.2, 0.25]},
            "render_size": 256
        });

        let opts = RigBuildOptions {
            render: true,
            rom: true,
            export_only: false,
            blender: None,
            timeout: Duration::from_secs(10),
        };

        let mut seen_script = String::new();
        let report = build_rig_with_runner(&spec, &dir, &opts, |script, job_path, _timeout| {
            seen_script = script.to_string();
            let job: Value = serde_json::from_str(&fs::read_to_string(job_path).unwrap()).unwrap();
            assert_eq!(job["name"], "hero_test");
            assert_eq!(job["render"], true);
            assert_eq!(job["rom"], true);
            assert_eq!(job["size"], 256);
            assert!(job["joints"]["pelvis"]["head"].is_array());
            assert_eq!(job["materials"]["tunic"], json!([0.2, 0.2, 0.25]));

            fs::write(dir.join("rig.glb"), b"glTF_mock").unwrap();
            for v in ["front", "three_quarter", "side", "back"] {
                write_rgb_png(
                    &dir.join("renders").join(format!("{v}.png")),
                    64,
                    64,
                    [90, 95, 110],
                );
            }
            for r in [
                "rom_t_pose",
                "rom_overhead_reach",
                "rom_deep_squat",
                "rom_torso_twist",
                "rom_wrist_roll",
                "rom_forward_lunge",
            ] {
                write_rgb_png(
                    &dir.join("renders").join(format!("{r}.png")),
                    64,
                    64,
                    [110, 95, 90],
                );
            }
            fs::write(
                dir.join("result.json"),
                json!({
                    "ok": true,
                    "tris": 2400,
                    "skin_qa": {"max_influences": 4, "unweighted_verts": 0},
                    "files": ["rig.glb", "renders/front.png"]
                })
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

        assert_eq!(seen_script, "rig_job.py");
        assert!(report.ok);
        assert_eq!(report.tris, 2400);
        assert_eq!(report.bone_count, 32);
        assert!(report.files.contains(&"turnaround.png".to_string()));
        assert!(report.files.contains(&"rom_sheet.png".to_string()));
        assert!(dir.join("rig_job.json").is_file());
        assert!(dir.join("turnaround.png").is_file());
        assert!(dir.join("rom_sheet.png").is_file());
        assert!(dir.join("rig_report.json").is_file());

        let rep_json: Value =
            serde_json::from_str(&fs::read_to_string(dir.join("rig_report.json")).unwrap())
                .unwrap();
        assert_eq!(rep_json["skeleton_hash"], report.skeleton_hash);
        assert_eq!(
            rep_json["bone_masks"]["cloth"],
            json!(["cape_01", "cape_02", "cape_03"])
        );

        // Verify --export-only disables render in rig_job.json
        let dir2 = temp_dir("rig_export_only");
        let opts_exp = RigBuildOptions {
            render: true,
            rom: false,
            export_only: true,
            ..Default::default()
        };
        let rep2 = build_rig_with_runner(&spec, &dir2, &opts_exp, |_script, job_path, _| {
            let job: Value = serde_json::from_str(&fs::read_to_string(job_path).unwrap()).unwrap();
            assert_eq!(job["render"], false);
            fs::write(
                dir2.join("result.json"),
                json!({"ok": true, "tris": 1000, "files": ["rig.glb"]}).to_string(),
            )
            .unwrap();
            Ok(BlenderOutput {
                status: 0,
                stdout: String::new(),
                timed_out: false,
            })
        })
        .unwrap();
        assert!(!rep2.files.contains(&"turnaround.png".to_string()));

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&dir2);
    }

    #[test]
    fn png_alpha_check_skips_gpu_stage_when_transparent_png_and_mesh_given() {
        let dir = temp_dir("concept_alpha");
        let mesh_path = dir.join("raw_sculpt.glb");
        fs::write(&mesh_path, b"glTF_stub").unwrap();

        let trans_png = dir.join("concept_trans.png");
        write_rgba_png(&trans_png, 32, 32, [0, 0, 0, 0], Some([180, 120, 80, 255]));
        assert!(png_has_transparent_alpha(&trans_png).unwrap());

        let opaque_png = dir.join("concept_opaque.png");
        write_rgba_png(&opaque_png, 32, 32, [100, 100, 100, 255], None);
        assert!(!png_has_transparent_alpha(&opaque_png).unwrap());

        let rgb_png = dir.join("concept_rgb.png");
        write_rgb_png(&rgb_png, 32, 32, [100, 100, 100]);
        assert!(!png_has_transparent_alpha(&rgb_png).unwrap());

        // 1. Transparent RGBA PNG + --mesh MUST skip GPU stage completely
        let out_skip = dir.join("out_skip");
        let spec_skip = json!({
            "name": "hero_concept",
            "image": trans_png.to_string_lossy(),
            "mesh": mesh_path.to_string_lossy(),
            "target_tris": 4500,
            "proportions": {"height": 1.84}
        });
        let mut gpu_calls = 0usize;
        let rep = build_concept_rig_with_runners(
            &spec_skip,
            &out_skip,
            &ConceptRigOptions::default(),
            |script, job_path, _| {
                assert_eq!(script, "concept_rig_job.py");
                let job: Value =
                    serde_json::from_str(&fs::read_to_string(job_path).unwrap()).unwrap();
                assert_eq!(job["target_tris"], 4500);
                assert_eq!(job["erode_edge"], 4);
                assert!(
                    job["rgba_png"]
                        .as_str()
                        .unwrap()
                        .ends_with("concept_trans.png")
                );
                for v in ["front", "three_quarter", "side", "back"] {
                    write_rgb_png(
                        &out_skip.join("renders").join(format!("{v}.png")),
                        64,
                        64,
                        [90, 100, 120],
                    );
                }
                fs::write(
                    out_skip.join("result.json"),
                    json!({
                        "ok": true,
                        "tris": 4200,
                        "bounds": {"lo": [-0.4, -0.2, 0.0], "hi": [0.4, 0.2, 1.84]},
                        "files": ["rig.glb", "albedo.png"]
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
            |_cfg, _out, _run_3d, _py, _to| {
                gpu_calls += 1;
                unreachable!(
                    "GPU stage must be skipped when transparent RGBA PNG + mesh are provided"
                );
            },
        )
        .unwrap();
        assert_eq!(gpu_calls, 0);
        assert_eq!(rep.tris, 4200);
        assert_eq!(rep.bone_count, 29);
        assert!(rep.files.contains(&"turnaround.png".to_string()));
        assert!(out_skip.join("concept_rig_job.json").is_file());
        assert!(out_skip.join("turnaround.png").is_file());
        assert!(out_skip.join("rig_report.json").is_file());

        // 2. Opaque PNG + --mesh invokes GPU stage with run_3d = false (rembg only)
        let out_rembg = dir.join("out_rembg");
        let spec_rembg = json!({
            "image": opaque_png.to_string_lossy(),
            "mesh": mesh_path.to_string_lossy(),
        });
        let mut seen_run_3d = None;
        let rep_rembg = build_concept_rig_with_runners(
            &spec_rembg,
            &out_rembg,
            &ConceptRigOptions {
                render: false,
                ..Default::default()
            },
            |_script, job_path, _| {
                let job: Value =
                    serde_json::from_str(&fs::read_to_string(job_path).unwrap()).unwrap();
                assert!(
                    job["rgba_png"]
                        .as_str()
                        .unwrap()
                        .ends_with("concept_rgba.png")
                );
                fs::write(
                    out_rembg.join("result.json"),
                    json!({"ok": true, "tris": 3000, "files": ["rig.glb"]}).to_string(),
                )
                .unwrap();
                Ok(BlenderOutput {
                    status: 0,
                    stdout: String::new(),
                    timed_out: false,
                })
            },
            |_cfg, out, run_3d, _py, _to| {
                seen_run_3d = Some(run_3d);
                let p = out.join("concept_rgba.png");
                write_rgba_png(&p, 16, 16, [0, 0, 0, 0], Some([200, 150, 100, 255]));
                Ok((p, None))
            },
        )
        .unwrap();
        assert_eq!(seen_run_3d, Some(false));
        assert_eq!(rep_rembg.name, "concept_opaque");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mock_blender_executable_runs_build_rig_end_to_end() {
        let dir = temp_dir("rig_mock_exe");
        let out_dir = dir.join("out");

        #[cfg(windows)]
        let mock_exe = {
            let p = dir.join("mock_blender.cmd");
            // Last arg is job_path; read out_dir and write result.json
            let script = "@echo off\r\nsetlocal\r\nfor %%A in (%*) do set LAST=%%~A\r\npython -c \"import json,pathlib,sys; j=json.loads(pathlib.Path(sys.argv[1]).read_text()); out=pathlib.Path(j['out_dir']); (out/'rig.glb').write_bytes(b'glTF'); (out/'result.json').write_text(json.dumps({'ok':True,'tris':900,'skin_qa':{'max_influences':3,'unweighted_verts':0},'files':['rig.glb']}))\" \"%LAST%\"\r\n";
            fs::write(&p, script).unwrap();
            p
        };
        #[cfg(not(windows))]
        let mock_exe = {
            use std::os::unix::fs::PermissionsExt;
            let p = dir.join("mock_blender.sh");
            let script = "#!/bin/sh\nfor LAST in \"$@\"; do :; done\npython3 -c \"import json,pathlib,sys; j=json.loads(pathlib.Path(sys.argv[1]).read_text()); out=pathlib.Path(j['out_dir']); (out/'rig.glb').write_bytes(b'glTF'); (out/'result.json').write_text(json.dumps({'ok':True,'tris':900,'skin_qa':{'max_influences':3,'unweighted_verts':0},'files':['rig.glb']}))\" \"$LAST\"\n";
            fs::write(&p, script).unwrap();
            let mut perms = fs::metadata(&p).unwrap().permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&p, perms).unwrap();
            p
        };

        let opts = RigBuildOptions {
            render: false,
            rom: false,
            export_only: false,
            blender: Some(mock_exe),
            timeout: Duration::from_secs(30),
        };
        let rep = build_rig(&json!({"name": "cli_rig"}), &out_dir, None, &opts).unwrap();
        assert!(rep.ok);
        assert_eq!(rep.tris, 900);
        assert!(out_dir.join("rig.glb").is_file());
        assert!(out_dir.join("rig_report.json").is_file());

        let _ = fs::remove_dir_all(&dir);
    }
}
