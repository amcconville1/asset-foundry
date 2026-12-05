use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, ExitCode};

use clap::{Args, Parser, Subcommand, ValueEnum};
use foundry_app::anim_run::{self, AnimBakeOptions};
use foundry_app::assemble::{self, AssembleOptions};
use foundry_app::bench::{self, BenchOptions, BenchStep};
use foundry_app::blender;
use foundry_app::build::{self, BuildOptions};
use foundry_app::catalog::{self, Catalog};
use foundry_app::guide;
use foundry_app::plugin;
use foundry_app::profile::Profile;
use foundry_app::review;
use foundry_app::rig_run::{self, ConceptCliOverrides, ConceptRigOptions, RigBuildOptions};
use foundry_app::rounds;
use foundry_app::sheet;
use foundry_app::style;
use foundry_core::anim;
use foundry_core::parts::ParamKind;
use foundry_core::recipe;
use foundry_core::rig::{compute_joints, validate_rig_spec};
use serde_json::{Value, json};

pub const RIG_EPILOG: &str = r#"spec JSON keys (all optional):
  name          rig name (default "humanoid_rig")
  proportions   metres/degrees: height, hip_height, shoulder_height, shoulder_width,
                hip_width, a_pose_deg (0..60); unknown keys are rejected
  features      look choices: shading, torso_garment, hem_style, collar_style,
                sleeve_style, boot_style, head_style, belt_style
  extensions    forearm_twist (bool), cloth_chains (presets or objects); core bones unchanged
  materials     slot -> [r, g, b] in 0..1 (tunic, trousers, leather, accent)
  body_style    body build (default "heroic")
  render_size   render pixel size (default 512)

example: examples/rig_hero.json    full reference: foundry guide"#;

pub const ANIM_EPILOG: &str = r#"spec JSON keys:
  rig           rig .glb path, relative to the spec (required unless --rig)
  clips         non-empty list; each clip has name, kind, frames, loop, events
                kind: poses (keys of named poses), cycle (stride_length, lift_height),
                swing, additive, retarget, compose
  poses         named poses reused by clip keys (drop, twist, hand_r, hand_l, aim_r)
  name, fps     bundle name (default "animations"), frames per second (default 30)
  bone_map, props, armor, family, brief, lineage   optional

example: examples/anim_basic.json    full reference: foundry guide"#;

#[derive(Debug, Parser)]
#[command(
    name = "foundry",
    version,
    about = "Recipe-built 3D assets in variant rounds."
)]
struct Cli {
    /// profile .toml (or $FOUNDRY_PROFILE)
    #[arg(long, env = "FOUNDRY_PROFILE", global = true)]
    profile: Option<PathBuf>,

    #[command(subcommand)]
    cmd: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// build one recipe: model, parts map, report, sheet
    Build(BuildArgs),
    /// check recipes without building
    Check(CheckArgs),
    /// every builder, its parameters, anchors and axes
    Parts(PartsArgs),
    /// Blender, profile and parts found
    Doctor,
    /// compact agent reference: axes, placement, @part hook, materials, rig/anim specs
    Guide,
    /// compose side-by-side + overlay diff of a render vs reference image
    Compare(CompareArgs),
    /// start a collection: one asset you want, in rounds
    New(NewArgs),
    /// prompt-ready packet: style bible, budgets, parts, feedback, next commands
    Brief(BriefArgs),
    /// open, build, fix, drop or submit a round
    Round(RoundArgs),
    /// collections and their rounds
    Status(StatusArgs),
    /// the last reviewed round, ready to plan the next from
    Feedback(FeedbackArgs),
    /// copy 'use' variants + manifest.json to an export folder
    Export(ExportArgs),
    /// open the review page
    Review(ReviewArgs),
    /// build a procedural humanoid rig .glb from a spec
    #[command(after_help = RIG_EPILOG)]
    Rig(RigArgs),
    /// build a rigged universal-skeleton .glb from a 2D concept image and/or sculpted mesh
    ConceptRig(ConceptRigArgs),
    /// bake poses, cycles and additive clips onto a rig
    #[command(after_help = ANIM_EPILOG)]
    Anim(AnimArgs),
    /// verify animations.glb compatibility against a rig.glb (no Blender)
    AnimCheck(AnimCheckArgs),
    /// combine a rig .glb and built attachments into one skinned model.glb
    Assemble(AssembleArgs),
    /// style contract, readiness gate and golden anchors
    Style(StyleArgs),
    /// run style & diversity evals on a round (auto-approves eval-tier families)
    Eval(EvalArgs),
    /// run agent benchmark suite steps (prepare, run, score, report)
    Bench(BenchArgs),
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum SkinModeArg {
    None,
    Transfer,
    Bone,
}

impl SkinModeArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Transfer => "transfer",
            Self::Bone => "bone",
        }
    }
}

#[derive(Debug, Args)]
struct BuildArgs {
    recipe: PathBuf,
    /// output folder (default: <catalog>/scratch/<name>)
    #[arg(long)]
    out: Option<PathBuf>,
    /// numbers only, no Blender
    #[arg(long)]
    no_render: bool,
    /// export model.glb (and skinning) via native fast-path or Blender, skip renders and parts.glb
    #[arg(long)]
    export_only: bool,
    /// also write a clean 2x2 full-res presentation mockup.png
    #[arg(long)]
    mockup: bool,
    /// smooth-shade exported mesh
    #[arg(long)]
    smooth: bool,
    /// sharp-by-angle EDGE_SPLIT degrees (0..180)
    #[arg(long)]
    smooth_angle: Option<f64>,
    /// bevel edge width in metres before export/bake
    #[arg(long)]
    bevel: Option<f64>,
    /// Cycles-bake PBR Albedo(AO)/Roughness/Normal maps
    #[arg(long)]
    bake: bool,
    /// baked texture resolution (256..4096)
    #[arg(long)]
    bake_size: Option<u32>,
    /// Cycles bake samples (4..256)
    #[arg(long)]
    bake_samples: Option<u32>,
    /// rig .glb path to skin the exported mesh onto
    #[arg(long)]
    rig: Option<PathBuf>,
    /// skinning mode: none | transfer | bone
    #[arg(long, value_enum)]
    skin_mode: Option<SkinModeArg>,
    /// bone name when --skin-mode bone
    #[arg(long)]
    skin_bone: Option<String>,
}

#[derive(Debug, Args)]
struct CheckArgs {
    #[arg(required = true)]
    recipes: Vec<PathBuf>,
}

#[derive(Debug, Args)]
struct PartsArgs {
    name: Option<String>,
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct CompareArgs {
    /// path to rendered PNG
    render: PathBuf,
    /// path to reference image
    reference: PathBuf,
    /// output comparison PNG path
    #[arg(long)]
    out: PathBuf,
    /// overlay blend factor 0..1 (0 disables overlay)
    #[arg(long, default_value_t = 0.5)]
    blend: f64,
}

#[derive(Debug, Args)]
struct NewArgs {
    collection: String,
    #[arg(long)]
    family: String,
    /// what was asked for, in the person's words
    #[arg(long)]
    ask: String,
}

#[derive(Debug, Args)]
struct BriefArgs {
    collection: String,
    #[arg(long)]
    round: Option<u32>,
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct RoundArgs {
    #[command(subcommand)]
    action: RoundAction,
}

#[derive(Debug, Subcommand)]
enum RoundAction {
    /// open the next round from recipe files, then build it
    New(RoundNewArgs),
    /// (re)build a round's variants in parallel
    Build(RoundBuildArgs),
    /// replace one variant's recipe and rebuild it
    Fix(RoundFixArgs),
    /// take a variant out of an unsubmitted round
    Drop(RoundDropArgs),
    /// send a round for review (every variant must pass)
    Submit(RoundSubmitArgs),
}

#[derive(Debug, Args)]
struct RoundNewArgs {
    collection: String,
    /// one recipe per variant; each may carry brief and lineage
    #[arg(required = true)]
    recipes: Vec<PathBuf>,
    /// what this round tries, in one or two lines
    #[arg(long)]
    brief: String,
    #[arg(long)]
    no_build: bool,
    /// numbers only, no Blender
    #[arg(long)]
    no_render: bool,
}

#[derive(Debug, Args)]
struct RoundBuildArgs {
    collection: String,
    #[arg(long)]
    round: Option<u32>,
    /// variant ids
    #[arg(long, num_args = 1..)]
    only: Vec<String>,
    /// numbers only, no Blender
    #[arg(long)]
    no_render: bool,
}

#[derive(Debug, Args)]
struct RoundFixArgs {
    collection: String,
    variant: String,
    recipe: PathBuf,
    /// numbers only, no Blender
    #[arg(long)]
    no_render: bool,
}

#[derive(Debug, Args)]
struct RoundDropArgs {
    collection: String,
    variant: String,
}

#[derive(Debug, Args)]
struct RoundSubmitArgs {
    collection: String,
    #[arg(long)]
    round: Option<u32>,
}

#[derive(Debug, Args)]
struct StatusArgs {
    collection: Option<String>,
}

#[derive(Debug, Args)]
struct FeedbackArgs {
    collection: String,
    #[arg(long)]
    round: Option<u32>,
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct ExportArgs {
    collection: String,
    /// destination folder (default: family export_dir or <catalog>/<collection>/export)
    #[arg(long)]
    out: Option<PathBuf>,
    /// mark the collection status = done
    #[arg(long)]
    close: bool,
}

#[derive(Debug, Args)]
struct ReviewArgs {
    #[arg(long, default_value_t = review::DEFAULT_PORT)]
    port: u16,
    #[arg(
        long = "as",
        visible_alias = "reviewer",
        env = "FOUNDRY_REVIEWER",
        default_value = ""
    )]
    reviewer: String,
    /// preview an animation/rig output folder directly
    #[arg(long = "dir")]
    direct_dir: Option<PathBuf>,
    #[arg(long)]
    no_open: bool,
}

#[derive(Debug, Args)]
struct RigArgs {
    spec: PathBuf,
    /// output folder for rig.glb and renders
    #[arg(long, required_unless_present = "check")]
    out: Option<PathBuf>,
    /// validate spec and compute skeleton fingerprint without launching Blender
    #[arg(long)]
    check: bool,
    /// output JSON report (used with --check)
    #[arg(long)]
    json: bool,
    /// skip workbench renders
    #[arg(long)]
    no_render: bool,
    /// also render 6-pose Range-of-Motion skinning stress sheet (rom_sheet.png)
    #[arg(long)]
    rom: bool,
}

#[derive(Debug, Args)]
struct ConceptRigArgs {
    /// front-facing A-pose concept image (.png/.jpg)
    image: Option<String>,
    /// existing sculpted 3D mesh .glb (skips local GPU image-to-3D)
    #[arg(long)]
    mesh: Option<String>,
    /// optional JSON spec file (proportions, target_tris, etc.)
    #[arg(long)]
    spec: Option<PathBuf>,
    /// output character name (default: input file stem)
    #[arg(long)]
    name: Option<String>,
    /// output folder for rig.glb, albedo.png and turnaround.png
    #[arg(long)]
    out: PathBuf,
    /// override character height in metres (default 1.82)
    #[arg(long)]
    height: Option<f64>,
    /// triangle budget after decimation (default 8500)
    #[arg(long)]
    target_tris: Option<usize>,
    /// diffusion steps for local GPU 3D generation (default 20)
    #[arg(long)]
    steps: Option<usize>,
    /// marching-cubes octree resolution (default 300)
    #[arg(long)]
    octree: Option<usize>,
    /// CUDA venv python for [gen3d]
    #[arg(long, env = "FOUNDRY_GPU_PYTHON")]
    gpu_python: Option<String>,
    /// skip studio turnaround renders
    #[arg(long)]
    no_render: bool,
}

#[derive(Debug, Args)]
struct AnimArgs {
    spec: PathBuf,
    /// output folder for animations.glb, preview.glb and anim_sheet.png (required unless --check)
    #[arg(long, required_unless_present = "check")]
    out: Option<PathBuf>,
    /// validate and expand spec in pure Rust without launching Blender
    #[arg(long)]
    check: bool,
    /// output JSON summary (used with --check)
    #[arg(long)]
    json: bool,
    /// override rig .glb path from spec
    #[arg(long)]
    rig: Option<String>,
    /// skip motion strip renders
    #[arg(long)]
    no_render: bool,
    /// frames rendered per clip strip
    #[arg(long, default_value_t = 6)]
    frames_per_strip: usize,
    /// comma-separated strip views: 3/4, side, front (e.g. 3/4,side)
    #[arg(long, default_value = "3/4")]
    views: String,
    /// also render an EEVEE studio still of frame N to pose.png
    #[arg(long)]
    still_frame: Option<usize>,
    /// pixel size for --still-frame pose.png (default 1024)
    #[arg(long, default_value_t = 1024)]
    still_size: usize,
}

#[derive(Debug, Args)]
struct AnimCheckArgs {
    /// target rig .glb
    rig_glb: PathBuf,
    /// exported animations .glb
    anim_glb: PathBuf,
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct AssembleArgs {
    /// JSON manifest naming rig and attachments
    manifest: PathBuf,
    /// output folder for model.glb and turnaround.png
    #[arg(long)]
    out: PathBuf,
    /// skip turnaround renders
    #[arg(long)]
    no_render: bool,
}

#[derive(Debug, Args)]
struct StyleArgs {
    #[command(subcommand)]
    action: StyleAction,
}

#[derive(Debug, Subcommand)]
enum StyleAction {
    /// scaffold a templated style.toml contract
    Init(StyleInitArgs),
    /// check whether style contract and required anchors are locked
    Status(StyleStatusArgs),
    /// lock a catalog variant as a family's golden anchor
    Anchor(StyleAnchorArgs),
}

#[derive(Debug, Args)]
struct StyleInitArgs {
    /// output path (default: profile [style].contract or <root>/style.toml)
    #[arg(long)]
    out: Option<PathBuf>,
    /// families requiring golden anchors
    #[arg(long, num_args = 1..)]
    required: Vec<String>,
    /// overwrite an existing contract
    #[arg(long)]
    force: bool,
}

#[derive(Debug, Args)]
struct StyleStatusArgs {
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct StyleAnchorArgs {
    family: String,
    collection: String,
    variant: String,
    /// destination folder (default: <root>/anchors/<family>)
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct EvalArgs {
    collection: String,
    #[arg(long)]
    round: Option<u32>,
    /// mark passing variants 'use' and close review (approval = 'eval' families only)
    #[arg(long)]
    auto_approve: bool,
    /// optional external vision critic command (overrides style.toml)
    #[arg(long)]
    critic_cmd: Option<String>,
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum BenchStepArg {
    Prepare,
    Run,
    Score,
    Report,
}

impl From<BenchStepArg> for BenchStep {
    fn from(s: BenchStepArg) -> Self {
        match s {
            BenchStepArg::Prepare => BenchStep::Prepare,
            BenchStepArg::Run => BenchStep::Run,
            BenchStepArg::Score => BenchStep::Score,
            BenchStepArg::Report => BenchStep::Report,
        }
    }
}

#[derive(Debug, Args)]
struct BenchArgs {
    /// suite .toml
    suite: PathBuf,
    /// benchmark step
    #[arg(value_enum)]
    step: BenchStepArg,
    /// folder for run folders, logs, scores and the report
    #[arg(long)]
    out: PathBuf,
    /// run: agents at once
    #[arg(long, default_value_t = 2)]
    parallel: usize,
    /// run: only these run ids
    #[arg(long, num_args = 1..)]
    only: Vec<String>,
    /// run: only these agents (others can be run later, or by someone else)
    #[arg(long, num_args = 1..)]
    agents: Vec<String>,
    /// score: skip Blender (cost numbers only)
    #[arg(long)]
    no_render: bool,
    /// score: skip the judge command
    #[arg(long)]
    no_judge: bool,
    /// report: don't append a ledger line
    #[arg(long)]
    no_ledger: bool,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(code) => ExitCode::from(code),
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::from(1)
        }
    }
}

fn run(cli: Cli) -> Result<u8, String> {
    if let Commands::Bench(args) = cli.cmd {
        return cmd_bench(args);
    }

    let profile_path = cli.profile.filter(|p| !p.as_os_str().is_empty());
    let profile = Profile::load(profile_path.as_deref()).map_err(|e| e.to_string())?;

    match cli.cmd {
        Commands::Build(args) => cmd_build(args, &profile),
        Commands::Check(args) => cmd_check(args, &profile),
        Commands::Parts(args) => cmd_parts(args, &profile),
        Commands::Doctor => cmd_doctor(&profile),
        Commands::Guide => cmd_guide(&profile),
        Commands::Compare(args) => cmd_compare(args),
        Commands::New(args) => cmd_new(args, &profile),
        Commands::Brief(args) => cmd_brief(args, &profile),
        Commands::Round(args) => cmd_round(args, &profile),
        Commands::Status(args) => cmd_status(args, &profile),
        Commands::Feedback(args) => cmd_feedback(args, &profile),
        Commands::Export(args) => cmd_export(args, &profile),
        Commands::Review(args) => cmd_review(args, &profile),
        Commands::Rig(args) => cmd_rig(args, &profile),
        Commands::ConceptRig(args) => cmd_concept_rig(args, &profile),
        Commands::Anim(args) => cmd_anim(args, &profile),
        Commands::AnimCheck(args) => cmd_anim_check(args),
        Commands::Assemble(args) => cmd_assemble(args, &profile),
        Commands::Style(args) => cmd_style(args, &profile),
        Commands::Eval(args) => cmd_eval(args, &profile),
        Commands::Bench(_) => unreachable!("handled above"),
    }
}

fn cmd_build(args: BuildArgs, profile: &Profile) -> Result<u8, String> {
    let raw =
        fs::read_to_string(&args.recipe).map_err(|e| format!("{}: {e}", args.recipe.display()))?;
    let label = args.recipe.to_string_lossy();
    let rec = recipe::load_str(&raw, &label).map_err(|e| e.to_string())?;

    let out = match args.out {
        Some(p) => p,
        None => {
            let fallback = args
                .recipe
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("asset");
            let name = match rec.get("name") {
                Some(Value::String(s)) if !s.is_empty() => s.clone(),
                Some(v) if !v.is_null() => fmt_scalar(v),
                _ => fallback.to_string(),
            };
            profile.catalog.join("scratch").join(name)
        }
    };

    let opts = BuildOptions {
        render: !args.no_render,
        export_only: args.export_only,
        mockup: args.mockup,
        allow_fail: true,
        blender: None,
        family_override: None,
        smooth: args.smooth.then_some(true),
        smooth_angle: args.smooth_angle,
        bevel: args.bevel,
        bake: args.bake.then_some(true),
        bake_size: args.bake_size,
        bake_samples: args.bake_samples,
        rig: args.rig.map(|p| absolutize_path(&p)),
        skin_mode: args.skin_mode.map(|m| m.as_str().to_string()),
        skin_bone: args.skin_bone,
    };

    let report = build::build(&rec, &out, profile, &opts).map_err(|e| e.to_string())?;
    println!("{}", build_summary(&report, &out));
    let ok = report.get("ok").and_then(Value::as_bool).unwrap_or(false);
    Ok(if ok { 0 } else { 1 })
}

fn build_summary(report: &Value, out: &Path) -> String {
    let mut lines = Vec::new();
    let ok = report.get("ok").and_then(Value::as_bool).unwrap_or(false);
    let head = if ok { "PASS" } else { "FAIL" };
    let name = report
        .get("name")
        .map(fmt_scalar)
        .unwrap_or_else(|| "None".to_string());

    if let Some(st) = report.get("stats").filter(|v| v.is_object()) {
        let tris = st
            .get("tris")
            .and_then(Value::as_u64)
            .map(|n| n.to_string())
            .unwrap_or_else(|| "?".to_string());
        let size_str = st
            .get("size")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .map(|v| format!("{:.2}", v.as_f64().unwrap_or(0.0)))
                    .collect::<Vec<_>>()
                    .join(" x ")
            })
            .unwrap_or_default();
        let seconds = report
            .get("seconds")
            .map(fmt_scalar)
            .unwrap_or_else(|| "0".to_string());
        let hash = st.get("mesh_hash").and_then(Value::as_str).unwrap_or("");
        lines.push(format!(
            "{head} {name}: {tris} tris, {size_str} m, {seconds} s, hash {hash}"
        ));
    } else {
        lines.push(format!("{head} {name}"));
    }

    if let Some(rules) = report.get("rules").and_then(Value::as_array) {
        for r in rules {
            if !r.get("ok").and_then(Value::as_bool).unwrap_or(false) {
                let rname = r.get("rule").and_then(Value::as_str).unwrap_or("");
                let val = r.get("value").map(fmt_scalar).unwrap_or_default();
                let lim = r.get("limit").map(fmt_scalar).unwrap_or_default();
                let fix = r.get("fix").and_then(Value::as_str).unwrap_or("");
                lines.push(format!("  rule {rname}: {val} (limit {lim}) -> {fix}"));
            }
        }
    }
    if let Some(errs) = report.get("errors").and_then(Value::as_array) {
        for e in errs {
            lines.push(format!("  error: {}", fmt_scalar(e)));
        }
    }
    if let Some(warns) = report.get("warnings").and_then(Value::as_array) {
        for w in warns {
            lines.push(format!("  warning: {}", fmt_scalar(w)));
        }
    }
    lines.push(format!("  out: {}", out.display()));
    if let Some(sheet) = report.get("sheet").and_then(Value::as_str) {
        lines.push(format!("  look: {}", out.join(sheet).display()));
    }
    lines.join("\n")
}

fn cmd_check(args: CheckArgs, profile: &Profile) -> Result<u8, String> {
    let specs = plugin::load_registry(profile).map_err(|e| e.to_string())?;
    let mut bad = false;
    for path in &args.recipes {
        let errors = match fs::read_to_string(path) {
            Ok(raw) => match recipe::load_str(&raw, &path.to_string_lossy()) {
                Ok(val) => recipe::check(&val, &specs),
                Err(e) => vec![e.to_string()],
            },
            Err(e) => vec![format!("{}: {e}", path.display())],
        };
        let tag = if errors.is_empty() { "ok  " } else { "FAIL" };
        println!("{tag} {}", path.display());
        for e in &errors {
            println!("  {e}");
        }
        if !errors.is_empty() {
            bad = true;
        }
    }
    Ok(if bad { 1 } else { 0 })
}

fn cmd_parts(args: PartsArgs, profile: &Profile) -> Result<u8, String> {
    let specs = plugin::load_registry(profile).map_err(|e| e.to_string())?;
    let chosen = if let Some(ref name) = args.name {
        let spec = specs.get(name).ok_or_else(|| {
            let known: Vec<String> = specs
                .names()
                .into_iter()
                .map(|s| format!("{s:?}"))
                .collect();
            format!("unknown part {name:?}; known: [{}]", known.join(", "))
        })?;
        vec![spec]
    } else {
        specs.iter().map(|(_, s)| s).collect()
    };

    if args.json {
        let described: Vec<Value> = chosen.iter().map(|s| s.describe()).collect();
        let text = serde_json::to_string_pretty(&described).map_err(|e| e.to_string())?;
        println!("{text}");
        return Ok(0);
    }

    for s in chosen {
        println!("{} ({}, region {}): {}", s.name, s.family, s.region, s.doc);
        for p in &s.params {
            let rng = if p.min.is_none() && p.max.is_none() {
                String::new()
            } else {
                let lo = p.min.map(|v| format_bound(p.kind, v)).unwrap_or_default();
                let hi = p.max.map(|v| format_bound(p.kind, v)).unwrap_or_default();
                format!(" [{lo}..{hi}]")
            };
            let def_json = serde_json::to_string(&p.default).unwrap_or_default();
            println!("    {} = {def_json}{rng}  {}", p.name, p.doc);
        }
        let anchors: Vec<String> = s.anchors.iter().map(|(k, v)| format!("{k}: {v}")).collect();
        println!("    anchors: {}", anchors.join("; "));
        if !s.frame.is_empty() {
            let axes: Vec<String> = s
                .frame
                .iter()
                .map(|a| {
                    let param = a.param.as_deref().unwrap_or("None");
                    format!("{} along {} -> {param}", a.name, a.along)
                })
                .collect();
            println!("    axes: {}", axes.join("; "));
        }
    }
    Ok(0)
}

fn format_bound(kind: ParamKind, v: f64) -> String {
    if kind == ParamKind::Int && v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

fn cmd_doctor(profile: &Profile) -> Result<u8, String> {
    let prof_label = profile
        .path
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "(none: defaults)".to_string());
    println!("profile: {prof_label}");
    println!("catalog: {}", profile.catalog.display());
    match blender::find(profile.blender.as_deref()) {
        Ok(exe) => {
            let ver = blender::version(&exe).map_err(|e| e.to_string())?;
            println!("blender: {} ({ver})", exe.display());
        }
        Err(e) => {
            println!("blender: MISSING - {e}");
            return Ok(1);
        }
    }
    let specs = plugin::load_registry(profile).map_err(|e| e.to_string())?;
    let names = specs.names().join(", ");
    println!("parts: {} ({names})", specs.names().len());
    let fams: Vec<&str> = profile.families.keys().map(String::as_str).collect();
    let fam_str = if fams.is_empty() {
        "(none)".to_string()
    } else {
        fams.join(", ")
    };
    println!("families: {fam_str}");
    Ok(0)
}

fn cmd_guide(profile: &Profile) -> Result<u8, String> {
    print!("{}", guide::render_guide(Some(profile)));
    Ok(0)
}

fn cmd_compare(args: CompareArgs) -> Result<u8, String> {
    let out = sheet::compose_compare(&args.render, &args.reference, &args.out, args.blend)
        .map_err(|e| e.to_string())?;
    println!("wrote comparison: {}", out.display());
    Ok(0)
}

fn cmd_new(args: NewArgs, profile: &Profile) -> Result<u8, String> {
    let cat = Catalog::new(&profile.catalog);
    cat.create(&args.collection, &args.family, &args.ask)
        .map_err(|e| e.to_string())?;
    let fam = profile.family(&args.family);
    println!(
        "collection {} ({}): first round {} variants, later rounds {} (profile sizes; any number is fine)",
        args.collection, args.family, fam.round_first, fam.round_next
    );
    println!(
        "  folder: {}",
        profile.catalog.join(&args.collection).display()
    );
    Ok(0)
}

fn resolve_round_n(cat: &Catalog, name: &str, n: Option<u32>) -> Result<u32, String> {
    let nums = cat.rounds(name).map_err(|e| e.to_string())?;
    if nums.is_empty() {
        return Err(format!("{name} has no rounds yet"));
    }
    Ok(n.unwrap_or_else(|| *nums.last().expect("non-empty")))
}

fn cmd_brief(args: BriefArgs, profile: &Profile) -> Result<u8, String> {
    let cat = Catalog::new(&profile.catalog);
    let data =
        rounds::brief(&cat, profile, &args.collection, args.round).map_err(|e| e.to_string())?;
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&data).map_err(|e| e.to_string())?
        );
    } else {
        println!("{}", rounds::brief_text(&data));
    }
    Ok(0)
}

fn cmd_round(args: RoundArgs, profile: &Profile) -> Result<u8, String> {
    let cat = Catalog::new(&profile.catalog);
    match args.action {
        RoundAction::New(a) => {
            let col = cat.collection(&a.collection).map_err(|e| e.to_string())?;
            let col_family = col.get("family").and_then(Value::as_str).unwrap_or("");
            let specs = plugin::load_registry(profile).map_err(|e| e.to_string())?;
            let mut recipes = Vec::with_capacity(a.recipes.len());
            let mut bad = false;

            for path in &a.recipes {
                let mut parsed: Option<Value> = None;
                let errors: Vec<String> = match fs::read_to_string(path) {
                    Ok(raw) => match recipe::load_str(&raw, &path.to_string_lossy()) {
                        Ok(mut r) => {
                            let is_anim = col_family == "animation" || r.get("clips").is_some();
                            let errs = if is_anim {
                                let resolved = resolve_existing_path(path);
                                match anim::validate_anim_spec(&r, resolved.parent(), None) {
                                    Ok(_) => {
                                        if let Some(rfam) = r.get("family").and_then(Value::as_str)
                                            && !rfam.is_empty()
                                            && rfam != col_family
                                        {
                                            vec![format!(
                                                "family is {rfam:?}, expected {col_family:?} for collection {:?}",
                                                a.collection
                                            )]
                                        } else {
                                            Vec::new()
                                        }
                                    }
                                    Err(e) => vec![e.to_string()],
                                }
                            } else {
                                let mut errs = recipe::check(&r, &specs);
                                if let Some(rfam) = r.get("family").and_then(Value::as_str)
                                    && !rfam.is_empty()
                                    && rfam != col_family
                                {
                                    errs.push(format!(
                                        "family is {rfam:?}, expected {col_family:?} for collection {:?}",
                                        a.collection
                                    ));
                                }
                                errs
                            };
                            if errs.is_empty() {
                                if let Some(obj) = r.as_object_mut()
                                    && obj.get("lineage").is_none_or(Value::is_null)
                                {
                                    obj.insert("lineage".to_string(), json!({}));
                                }
                                parsed = Some(r);
                            }
                            errs
                        }
                        Err(e) => vec![e.to_string()],
                    },
                    Err(e) => vec![format!("{}: {e}", path.display())],
                };

                if !errors.is_empty() {
                    println!("FAIL {}", path.display());
                    for e in errors {
                        println!("  {e}");
                    }
                    bad = true;
                } else if let Some(r) = parsed {
                    recipes.push(r);
                }
            }
            if bad {
                return Ok(1);
            }

            let data = cat
                .new_round(&a.collection, &a.brief, &recipes)
                .map_err(|e| e.to_string())?;
            let round_n = data.get("n").and_then(Value::as_u64).unwrap_or(0) as u32;
            let variants = data
                .get("variants")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .unwrap_or_default();
            println!("{} round {round_n}: {variants}", a.collection);
            if a.no_build {
                return Ok(0);
            }
            round_build_and_print(&cat, profile, &a.collection, round_n, None, !a.no_render)
        }
        RoundAction::Build(a) => {
            let n = resolve_round_n(&cat, &a.collection, a.round)?;
            let only = if a.only.is_empty() {
                None
            } else {
                Some(a.only.as_slice())
            };
            round_build_and_print(&cat, profile, &a.collection, n, only, !a.no_render)
        }
        RoundAction::Fix(a) => {
            let specs = plugin::load_registry(profile).map_err(|e| e.to_string())?;
            let rec_val = load_json_bom(&a.recipe)?;
            rounds::replace_recipe(&cat, &a.collection, &a.variant, &rec_val, Some(&specs))
                .map_err(|e| e.to_string())?;
            let n = catalog::parse_round(&a.variant).map_err(|e| e.to_string())?;
            let only = [a.variant];
            round_build_and_print(&cat, profile, &a.collection, n, Some(&only), !a.no_render)
        }
        RoundAction::Drop(a) => {
            let data = cat
                .drop(&a.collection, &a.variant)
                .map_err(|e| e.to_string())?;
            let n = data.get("n").and_then(Value::as_u64).unwrap_or(0);
            let variants = data
                .get("variants")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .unwrap_or_default();
            println!("dropped {}; round {n}: {variants}", a.variant);
            Ok(0)
        }
        RoundAction::Submit(a) => {
            let n = resolve_round_n(&cat, &a.collection, a.round)?;
            cat.submit(&a.collection, n).map_err(|e| e.to_string())?;
            println!(
                "{} round {n} is ready for review: foundry review",
                a.collection
            );
            if let Some(hook) = rounds::notify(profile, "ready", &a.collection, n) {
                println!("  {hook}");
            }
            Ok(0)
        }
    }
}

fn round_build_and_print(
    cat: &Catalog,
    profile: &Profile,
    name: &str,
    n: u32,
    only: Option<&[String]>,
    render: bool,
) -> Result<u8, String> {
    let reports =
        rounds::build_round(cat, profile, name, n, only, render).map_err(|e| e.to_string())?;
    let mut all_ok = true;
    for r in &reports {
        let ok = r.get("ok").and_then(Value::as_bool).unwrap_or(false);
        if !ok {
            all_ok = false;
        }
        let tag = if ok { "PASS" } else { "FAIL" };
        let vid = r.get("id").and_then(Value::as_str).unwrap_or("?");
        let tris = r
            .get("stats")
            .and_then(|s| s.get("tris"))
            .and_then(Value::as_u64)
            .map(|v| v.to_string())
            .unwrap_or_else(|| "?".to_string());
        let failed = catalog::failed_rules(r);
        let fail_suffix = if failed.is_empty() {
            String::new()
        } else {
            format!("; failed {}", failed.join(", "))
        };
        let err_suffix = r
            .get("errors")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(|e| {
                        let snippet: String = e.chars().take(200).collect();
                        format!("; {snippet}")
                    })
                    .collect::<String>()
            })
            .unwrap_or_default();
        println!("  {tag} {vid}: {tris} tris{fail_suffix}{err_suffix}");
    }

    let rdir = cat.round_dir(name, n).map_err(|e| e.to_string())?;
    let round_sheet = rdir.join("round_sheet.png");
    if round_sheet.is_file() {
        println!("  round sheet: {}", round_sheet.display());
    }
    println!(
        "  sheets: {}  (read every one before submitting)",
        rdir.join("<id>").join("sheet.png").display()
    );
    Ok(if all_ok { 0 } else { 1 })
}

fn cmd_status(args: StatusArgs, profile: &Profile) -> Result<u8, String> {
    let cat = Catalog::new(&profile.catalog);
    let names = match args.collection {
        Some(c) => vec![c],
        None => cat.names().map_err(|e| e.to_string())?,
    };
    if names.is_empty() {
        println!("no collections in {}", profile.catalog.display());
    }
    for name in &names {
        let text = rounds::status_text(&cat, name).map_err(|e| e.to_string())?;
        println!("{text}");
    }
    Ok(0)
}

fn cmd_feedback(args: FeedbackArgs, profile: &Profile) -> Result<u8, String> {
    let cat = Catalog::new(&profile.catalog);
    let fb = rounds::feedback(&cat, &args.collection, args.round).map_err(|e| e.to_string())?;
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&fb).map_err(|e| e.to_string())?
        );
    } else {
        println!("{}", rounds::feedback_text(&fb));
    }
    Ok(0)
}

fn cmd_export(args: ExportArgs, profile: &Profile) -> Result<u8, String> {
    let cat = Catalog::new(&profile.catalog);
    let col = cat
        .collection(&args.collection)
        .map_err(|e| e.to_string())?;
    let fam_name = col.get("family").and_then(Value::as_str).unwrap_or("");
    let fam = profile.family(fam_name);

    let out_dir = if let Some(p) = args.out {
        p
    } else if let Some(ref exp_dir) = fam.export_dir {
        absolutize_path(&profile.root.join(exp_dir).join(&args.collection))
    } else {
        absolutize_path(&profile.catalog.join(&args.collection).join("export"))
    };

    let manifest = cat
        .export(&args.collection, &out_dir, args.close)
        .map_err(|e| e.to_string())?;
    let variants = manifest
        .get("variants")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let vids: Vec<&str> = variants
        .iter()
        .filter_map(|v| v.get("id").and_then(Value::as_str))
        .collect();
    println!(
        "exported {} variant(s) from {}: {}",
        variants.len(),
        args.collection,
        vids.join(", ")
    );
    println!("  out: {}", out_dir.display());
    println!("  manifest: {}", out_dir.join("manifest.json").display());
    if args.close {
        println!("  status: done");
    }
    Ok(0)
}

fn cmd_review(args: ReviewArgs, profile: &Profile) -> Result<u8, String> {
    let direct = match args.direct_dir {
        Some(p) => {
            let abs = resolve_existing_path(&p);
            if !abs.is_dir() {
                return Err(format!("preview directory not found: {}", abs.display()));
            }
            Some(abs)
        }
        None => None,
    };
    let cat = Catalog::new(&profile.catalog);
    let server = review::serve(cat, profile.clone(), args.port, &args.reviewer, direct)
        .map_err(|e| e.to_string())?;
    let url = server.url();
    println!("review page: {url}/  (Ctrl+C to stop)");
    if !args.no_open {
        open_browser_url(&format!("{url}/"));
    }
    server.serve_forever();
    Ok(0)
}

fn open_browser_url(url: &str) {
    #[cfg(windows)]
    {
        let _ = Command::new("cmd").args(["/C", "start", "", url]).spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = Command::new("open").arg(url).spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = Command::new("xdg-open").arg(url).spawn();
    }
}

fn cmd_rig(args: RigArgs, profile: &Profile) -> Result<u8, String> {
    let spec = load_json_bom(&args.spec)?;
    if args.check {
        let rep = rig_run::check_rig_spec(&spec).map_err(|e| e.to_string())?;
        if args.json {
            let validated = validate_rig_spec(&spec).map_err(|e| e.to_string())?;
            let joints = compute_joints(&validated.proportions, Some(&validated.extensions))
                .map_err(|e| e.to_string())?;
            let mut val = serde_json::to_value(&rep).map_err(|e| e.to_string())?;
            if let Some(obj) = val.as_object_mut() {
                obj.insert(
                    "joints".to_string(),
                    serde_json::to_value(&joints).map_err(|e| e.to_string())?,
                );
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&val).map_err(|e| e.to_string())?
            );
        } else {
            println!(
                "PASS {}: {} bones, reach {:.2} m, hash {}",
                rep.name, rep.bone_count, rep.arm_reach_m, rep.skeleton_hash
            );
        }
        return Ok(0);
    }

    let out = args
        .out
        .ok_or_else(|| "foundry rig requires --out <dir> (or pass --check)".to_string())?;
    let opts = RigBuildOptions {
        render: !args.no_render,
        rom: args.rom,
        ..Default::default()
    };
    let rep = rig_run::build_rig(&spec, &out, Some(profile), &opts).map_err(|e| e.to_string())?;
    println!(
        "PASS {}: {} bones, {} tris, reach {:.2} m, hash {}",
        rep.name, rep.bone_count, rep.tris, rep.arm_reach_m, rep.skeleton_hash
    );
    println!("  out: {}", out.join("rig.glb").display());
    if rep.files.iter().any(|f| f == "rom_sheet.png") {
        println!("  rom: {}", out.join("rom_sheet.png").display());
    }
    Ok(0)
}

fn cmd_concept_rig(args: ConceptRigArgs, profile: &Profile) -> Result<u8, String> {
    let mut spec = match &args.spec {
        Some(p) => load_json_bom(p)?,
        None => json!({}),
    };
    let gpu_py = args.gpu_python.filter(|s| !s.trim().is_empty());
    let ov = ConceptCliOverrides {
        image: args.image,
        mesh: args.mesh,
        name: args.name,
        height: args.height,
        target_tris: args.target_tris,
        steps: args.steps,
        octree: args.octree,
        gpu_python: gpu_py.clone(),
    };
    rig_run::merge_concept_overrides(&mut spec, &ov).map_err(|e| e.to_string())?;

    let opts = ConceptRigOptions {
        render: !args.no_render,
        gpu_python: gpu_py.map(PathBuf::from),
        ..Default::default()
    };
    let rep = rig_run::build_concept_rig(&spec, &args.out, Some(profile), &opts)
        .map_err(|e| e.to_string())?;
    println!(
        "PASS {}: {} bones, {} tris, reach {:.2} m",
        rep.name, rep.bone_count, rep.tris, rep.arm_reach_m
    );
    println!("  out: {}", args.out.join("rig.glb").display());
    if rep.files.iter().any(|f| f == "turnaround.png") {
        println!("  look: {}", args.out.join("turnaround.png").display());
    }
    Ok(0)
}

fn cmd_anim(args: AnimArgs, profile: &Profile) -> Result<u8, String> {
    let spec_path = resolve_existing_path(&args.spec);
    let spec = load_json_bom(&spec_path)?;

    if args.check {
        let rep = anim_run::check_anim(&spec, spec_path.parent(), args.rig.as_deref(), &[])
            .map_err(|e| e.to_string())?;
        if args.json {
            println!(
                "{}",
                serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())?
            );
            return Ok(0);
        }
        println!(
            "PASS {}: {} clips ({} fps, {} pose presets)",
            rep.name,
            rep.clips.len(),
            rep.fps,
            rep.poses.len()
        );
        for c in &rep.clips {
            let ev_n = c.events.len();
            let ev_txt = if ev_n > 0 {
                let s = if ev_n == 1 { "" } else { "s" };
                format!(", {ev_n} event{s}")
            } else {
                String::new()
            };
            let rm_txt = if c.root_motion != "in_place" {
                format!(", {}", c.root_motion)
            } else {
                String::new()
            };
            println!(
                "  - {} [{}] {}f ({:.2}s{ev_txt}{rm_txt})",
                c.name, c.kind, c.frames, c.duration_s
            );
        }
        return Ok(0);
    }

    let out = args.out.ok_or_else(|| {
        "foundry anim requires --out <dir> (or pass --check for pure-Rust validation)".to_string()
    })?;
    let views: Vec<String> = args
        .views
        .split(',')
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .collect();
    let opts = AnimBakeOptions {
        render: !args.no_render,
        frames_per_strip: args.frames_per_strip,
        views,
        still_frame: args.still_frame,
        still_size: args.still_size,
        ..Default::default()
    };
    let rep = anim_run::bake_anim(
        &spec,
        &out,
        Some(profile),
        spec_path.parent(),
        args.rig.as_deref(),
        &opts,
    )
    .map_err(|e| e.to_string())?;

    println!(
        "PASS {}: {} clips in {} s",
        rep.name,
        rep.clips.len(),
        rep.seconds
    );
    for c in &rep.clips {
        let cname = c.get("name").and_then(Value::as_str).unwrap_or("");
        let kind = c.get("kind").and_then(Value::as_str).unwrap_or("");
        let dur = c.get("duration_s").and_then(Value::as_f64).unwrap_or(0.0);
        let cf = match c.get("contact_fraction").and_then(Value::as_f64) {
            Some(v) => format!(", peak@{v:.2}"),
            None => String::new(),
        };
        let qa_w: Vec<&str> = c
            .get("qa")
            .and_then(|q| q.get("qa_warnings"))
            .and_then(Value::as_array)
            .map(|arr| arr.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let r_w_len = c
            .get("reach_warnings")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        let total_w = r_w_len + qa_w.len();
        let w = if total_w > 0 {
            format!(" ({total_w} warn)")
        } else {
            String::new()
        };
        println!("  - {cname} [{kind}] {dur:.2}s{cf}{w}");
        for msg in qa_w {
            println!("      QA: {msg}");
        }
    }
    println!("  out: {}", out.join("animations.glb").display());
    if let Some(sheet) = &rep.sheet {
        println!("  look: {}", out.join(sheet).display());
    }
    Ok(0)
}

fn cmd_anim_check(args: AnimCheckArgs) -> Result<u8, String> {
    let rep = anim_run::check_anim_files(&args.rig_glb, &args.anim_glb, None)
        .map_err(|e| e.to_string())?;
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())?
        );
        return Ok(if rep.ok { 0 } else { 1 });
    }
    let status = if rep.ok { "PASS" } else { "FAIL" };
    println!(
        "{status} anim-check: {} clip(s) vs {} rig bones",
        rep.clips.len(),
        rep.rig_bone_count
    );
    for c in &rep.clips {
        println!("  - {}: {} bones, {} channels", c.name, c.bones, c.channels);
    }
    for e in &rep.errors {
        println!("  ERROR: {e}");
    }
    for w in &rep.warnings {
        println!("  WARN: {w}");
    }
    Ok(if rep.ok { 0 } else { 1 })
}

fn cmd_assemble(args: AssembleArgs, profile: &Profile) -> Result<u8, String> {
    let opts = AssembleOptions {
        render: !args.no_render,
        ..Default::default()
    };
    let rep = assemble::assemble_path(&args.manifest, &args.out, Some(profile), &opts)
        .map_err(|e| e.to_string())?;
    println!("{}", assemble::format_summary(&rep, &args.out));
    Ok(0)
}

fn cmd_style(args: StyleArgs, profile: &Profile) -> Result<u8, String> {
    match args.action {
        StyleAction::Init(a) => {
            let out = a.out.unwrap_or_else(|| {
                profile
                    .style
                    .contract
                    .clone()
                    .unwrap_or_else(|| profile.root.join("style.toml"))
            });
            let req_vec: Vec<String> = if a.required.is_empty() {
                profile
                    .families
                    .keys()
                    .filter(|k| profile.family(k).approval == "human")
                    .cloned()
                    .collect()
            } else {
                a.required
            };
            let req_opt = if req_vec.is_empty() {
                None
            } else {
                Some(req_vec.as_slice())
            };
            let written =
                style::init_contract(&out, req_opt, a.force).map_err(|e| e.to_string())?;
            println!("wrote style contract template: {}", written.display());
            if profile.style.contract.is_none() {
                let abs_written = resolve_existing_path(&written);
                let rel = match abs_written.strip_prefix(&profile.root) {
                    Ok(r) => r
                        .components()
                        .filter_map(|c| match c {
                            Component::Normal(s) => Some(s.to_string_lossy().into_owned()),
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                        .join("/"),
                    Err(_) => written.display().to_string(),
                };
                println!(
                    "  next: add `contract = \"{rel}\"` under [style] in your profile.toml, fill TODOs, then run `foundry style status`"
                );
            } else {
                println!(
                    "  next: fill every TODO, lock required golden anchors, then run `foundry style status`"
                );
            }
            Ok(0)
        }
        StyleAction::Status(a) => {
            let cat = Catalog::new(&profile.catalog);
            let rep = style::readiness(profile, Some(&cat)).map_err(|e| e.to_string())?;
            if a.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())?
                );
            } else {
                println!("{}", style::status_text(&rep));
            }
            Ok(if rep.ready { 0 } else { 1 })
        }
        StyleAction::Anchor(a) => {
            let cat = Catalog::new(&profile.catalog);
            let res = style::lock_anchor(
                &cat,
                profile,
                &a.family,
                &a.collection,
                &a.variant,
                a.out.as_deref(),
            )
            .map_err(|e| e.to_string())?;
            println!(
                "locked golden anchor for {}: {} ({})",
                res.family,
                res.anchor_ref,
                res.files.join(", ")
            );
            if res.updated_contract {
                if let Some(cp) = &profile.style.contract {
                    println!("  updated: {}", cp.display());
                }
            } else {
                println!(
                    "  tip: add `anchor = \"{}\"` under [family.{}] or wire [style].contract",
                    res.anchor_ref, res.family
                );
            }
            Ok(0)
        }
    }
}

fn cmd_eval(args: EvalArgs, profile: &Profile) -> Result<u8, String> {
    let cat = Catalog::new(&profile.catalog);
    let rep = style::evaluate_round(
        &cat,
        profile,
        &args.collection,
        args.round,
        args.auto_approve,
        args.critic_cmd.as_deref(),
    )
    .map_err(|e| e.to_string())?;
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())?
        );
    } else {
        println!("{}", style::eval_text(&rep));
    }
    if args.auto_approve {
        Ok(if !rep.passed.is_empty() { 0 } else { 1 })
    } else {
        Ok(if rep.ok { 0 } else { 1 })
    }
}

fn cmd_bench(args: BenchArgs) -> Result<u8, String> {
    let opts = BenchOptions {
        suite_path: args.suite,
        step: args.step.into(),
        out_dir: args.out,
        parallel: args.parallel,
        only: args.only,
        agents: args.agents,
        no_render: args.no_render,
        no_judge: args.no_judge,
        no_ledger: args.no_ledger,
    };
    bench::run_step(&opts).map_err(|e| e.to_string())?;
    Ok(0)
}

fn load_json_bom(path: &Path) -> Result<Value, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let clean = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
    serde_json::from_str(clean).map_err(|e| format!("{}: {e}", path.display()))
}

fn fmt_scalar(v: &Value) -> String {
    match v {
        Value::Null => "None".to_string(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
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

fn resolve_existing_path(p: &Path) -> PathBuf {
    let abs = absolutize_path(p);
    match fs::canonicalize(&abs) {
        Ok(c) => strip_windows_verbatim(c),
        Err(_) => abs,
    }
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
    use super::Cli;
    use clap::CommandFactory;

    #[test]
    fn cli_definition_valid() {
        Cli::command().debug_assert();
    }
}
