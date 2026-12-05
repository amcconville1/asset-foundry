use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use foundry_app::blender;
use foundry_app::build::{BuildOptions, build_path};
use foundry_app::profile::Profile;
use foundry_core::glb::{GLB_MAGIC, read_glb_json};
use serde_json::{Value, json};

fn foundry_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_foundry"))
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .to_path_buf()
}

fn temp_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("foundry_e2e_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct TempGuard(PathBuf);

impl TempGuard {
    fn new(tag: &str) -> Self {
        Self(temp_dir(tag))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run_cli(bin: &Path, args: &[&str], cwd: &Path) -> Output {
    Command::new(bin)
        .args(args)
        .current_dir(cwd)
        .env_remove("FOUNDRY_PROFILE")
        .output()
        .expect("spawn foundry binary")
}

fn stdout_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn assert_valid_glb(path: &Path) -> Value {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert!(
        bytes.len() >= 12,
        "GLB {} too small ({} bytes)",
        path.display(),
        bytes.len()
    );
    let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    assert_eq!(magic, GLB_MAGIC, "invalid GLB magic in {}", path.display());
    let doc = read_glb_json(&bytes)
        .unwrap_or_else(|e| panic!("invalid GLB JSON in {}: {e}", path.display()));
    assert_eq!(doc["asset"]["version"], "2.0");
    doc
}

fn assert_valid_png(path: &Path) {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert!(
        bytes.len() > 8,
        "PNG {} too small ({} bytes)",
        path.display(),
        bytes.len()
    );
    assert_eq!(
        &bytes[..8],
        b"\x89PNG\r\n\x1a\n",
        "invalid PNG signature in {}",
        path.display()
    );
}

fn collect_example_recipes(root: &Path) -> Vec<PathBuf> {
    let mut recipes = Vec::new();
    let ex_dir = root.join("examples");
    for fam_entry in fs::read_dir(&ex_dir).expect("read examples/") {
        let fam_path = fam_entry.expect("example dir entry").path();
        if !fam_path.is_dir() {
            continue;
        }
        for rec_entry in fs::read_dir(&fam_path).expect("read example family dir") {
            let rec_path = rec_entry.expect("recipe entry").path();
            if rec_path.extension().and_then(|s| s.to_str()) == Some("json") {
                recipes.push(rec_path);
            }
        }
    }
    recipes.sort();
    recipes
}

#[test]
fn fast_export_only_inprocess_all_examples_under_50ms() {
    let root = repo_root();
    let recipes = collect_example_recipes(&root);
    assert_eq!(
        recipes.len(),
        5,
        "expected 5 examples/*/*.json recipes, found: {recipes:?}"
    );

    let profile = Profile::load(Some(&root.join("examples").join("profile.toml"))).unwrap();
    let guard = TempGuard::new("fast_export_all");
    let opts = BuildOptions {
        render: false,
        export_only: true,
        allow_fail: false,
        ..Default::default()
    };

    let mut built_outputs = Vec::with_capacity(recipes.len());
    let started = Instant::now();
    for (idx, rec_path) in recipes.iter().enumerate() {
        let stem = rec_path.file_stem().and_then(|s| s.to_str()).unwrap();
        let out_dir = guard.path().join(format!("{idx}_{stem}"));
        let report = build_path(rec_path, &out_dir, &profile, &opts)
            .unwrap_or_else(|e| panic!("build_path failed for {}: {e}", rec_path.display()));
        built_outputs.push((rec_path, out_dir, report));
    }
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;

    for (rec_path, out_dir, report) in &built_outputs {
        assert_eq!(report["ok"], json!(true), "{}", rec_path.display());
        assert_eq!(report["blender_ok"], json!(true), "{}", rec_path.display());

        let glb_path = out_dir.join("model.glb");
        let glb_doc = assert_valid_glb(&glb_path);
        assert!(
            !glb_doc["meshes"].as_array().unwrap().is_empty(),
            "missing meshes in {}",
            glb_path.display()
        );
    }

    #[cfg(not(debug_assertions))]
    assert!(
        elapsed_ms < 50.0,
        "release fast-path for all 5 examples took {elapsed_ms:.2} ms (limit < 50 ms)"
    );
    #[cfg(debug_assertions)]
    assert!(
        elapsed_ms < 300.0,
        "debug fast-path for all 5 examples took {elapsed_ms:.2} ms (limit < 300 ms)"
    );
}

#[test]
#[ignore = "requires real Blender installation"]
fn real_blender_build_greatsword_produces_glb_and_sheet() {
    let root = repo_root();
    let guard = TempGuard::new("blender_greatsword");
    let out_dir = guard.path().join("out");

    let out = run_cli(
        &foundry_bin(),
        &[
            "build",
            "examples/weapon/greatsword.json",
            "--out",
            out_dir.to_str().unwrap(),
        ],
        &root,
    );
    assert!(
        out.status.success(),
        "stdout:\n{}\nstderr:\n{}",
        stdout_str(&out),
        stderr_str(&out)
    );

    let glb_doc = assert_valid_glb(&out_dir.join("model.glb"));
    assert!(
        !glb_doc["meshes"].as_array().unwrap().is_empty(),
        "model.glb has no meshes"
    );
    assert_valid_png(&out_dir.join("sheet.png"));

    let report: Value =
        serde_json::from_str(&fs::read_to_string(out_dir.join("report.json")).unwrap()).unwrap();
    assert_eq!(report["ok"], json!(true));
    assert_eq!(report["blender_ok"], json!(true));
    assert_eq!(report["mesh_hash"], json!("6225b688d15a67c2"));
}

#[test]
#[ignore = "requires real Blender installation"]
fn real_blender_rig_anim_and_anim_check_roundtrip() {
    let root = repo_root();
    let guard = TempGuard::new("rig_anim_roundtrip");
    let rig_dir = guard.path().join("rig_out");
    let anim_dir = guard.path().join("anim_out");

    // 1. Build procedural humanoid rig
    let rig_out = run_cli(
        &foundry_bin(),
        &[
            "rig",
            "examples/rig_hero.json",
            "--out",
            rig_dir.to_str().unwrap(),
        ],
        &root,
    );
    assert!(
        rig_out.status.success(),
        "rig failed:\nstdout:\n{}\nstderr:\n{}",
        stdout_str(&rig_out),
        stderr_str(&rig_out)
    );

    let rig_glb = rig_dir.join("rig.glb");
    assert_valid_glb(&rig_glb);
    assert_valid_png(&rig_dir.join("turnaround.png"));

    let rig_report: Value =
        serde_json::from_str(&fs::read_to_string(rig_dir.join("rig_report.json")).unwrap())
            .unwrap();
    assert_eq!(rig_report["ok"], json!(true));
    assert_eq!(rig_report["skeleton_hash"], json!("3886c01f72319181"));

    // 2. Bake animation clips onto the built rig
    let mut anim_spec: Value =
        serde_json::from_str(&fs::read_to_string(root.join("examples/anim_basic.json")).unwrap())
            .unwrap();
    anim_spec["rig"] = json!(rig_glb.to_string_lossy());
    let temp_anim_spec = guard.path().join("anim_spec.json");
    fs::write(
        &temp_anim_spec,
        serde_json::to_string_pretty(&anim_spec).unwrap(),
    )
    .unwrap();

    let anim_out = run_cli(
        &foundry_bin(),
        &[
            "anim",
            temp_anim_spec.to_str().unwrap(),
            "--out",
            anim_dir.to_str().unwrap(),
        ],
        &root,
    );
    assert!(
        anim_out.status.success(),
        "anim failed:\nstdout:\n{}\nstderr:\n{}",
        stdout_str(&anim_out),
        stderr_str(&anim_out)
    );

    let anim_glb = anim_dir.join("animations.glb");
    let anim_doc = assert_valid_glb(&anim_glb);
    assert_valid_png(&anim_dir.join("anim_sheet.png"));

    let anim_report: Value =
        serde_json::from_str(&fs::read_to_string(anim_dir.join("anim_report.json")).unwrap())
            .unwrap();
    assert_eq!(anim_report["ok"], json!(true));

    let events: Value =
        serde_json::from_str(&fs::read_to_string(anim_dir.join("events.json")).unwrap()).unwrap();
    assert!(events["clips"].is_object());

    // Verify 0 scale channels remain in animations.glb
    let animations = anim_doc["animations"].as_array().unwrap();
    assert!(!animations.is_empty());
    for anim in animations {
        for ch in anim["channels"].as_array().unwrap() {
            assert_ne!(
                ch["target"]["path"], "scale",
                "animations.glb still contains a scale channel"
            );
        }
    }

    // 3. Run foundry anim-check --json
    let ac_out = run_cli(
        &foundry_bin(),
        &[
            "anim-check",
            rig_glb.to_str().unwrap(),
            anim_glb.to_str().unwrap(),
            "--json",
        ],
        &root,
    );
    assert!(
        ac_out.status.success(),
        "anim-check failed:\nstdout:\n{}\nstderr:\n{}",
        stdout_str(&ac_out),
        stderr_str(&ac_out)
    );

    let ac_json: Value = serde_json::from_str(&stdout_str(&ac_out)).unwrap();
    assert_eq!(ac_json["ok"], json!(true));
    assert!(ac_json["errors"].as_array().unwrap().is_empty());
    let clips = ac_json["clips"].as_array().unwrap();
    assert!(!clips.is_empty());
    for clip in clips {
        assert!(
            clip["scale_bones"].as_array().unwrap().is_empty(),
            "clip {} had scale tracks: {:?}",
            clip["name"],
            clip["scale_bones"]
        );
        assert!(clip["missing_bones"].as_array().unwrap().is_empty());
    }
}

#[test]
#[ignore = "requires real Blender installation"]
fn real_blender_assemble_with_recipe_attachment() {
    let root = repo_root();
    let guard = TempGuard::new("assemble_recipe");
    let rig_dir = guard.path().join("rig_out");
    let asm_dir = guard.path().join("asm_out");

    // Build rig (skip renders here to keep the setup fast)
    let rig_out = run_cli(
        &foundry_bin(),
        &[
            "rig",
            "examples/rig_hero.json",
            "--out",
            rig_dir.to_str().unwrap(),
            "--no-render",
        ],
        &root,
    );
    assert!(
        rig_out.status.success(),
        "rig setup failed:\nstdout:\n{}\nstderr:\n{}",
        stdout_str(&rig_out),
        stderr_str(&rig_out)
    );
    let rig_glb = rig_dir.join("rig.glb");
    assert_valid_glb(&rig_glb);

    let sword_recipe = root.join("examples/weapon/greatsword.json");
    let manifest = json!({
        "name": "hero_armed",
        "rig": rig_glb.to_string_lossy(),
        "keep_body": true,
        "render_size": 320,
        "attachments": [
            {
                "id": "sword",
                "recipe": sword_recipe.to_string_lossy(),
                "skin_mode": "bone",
                "bone": "hand_r",
                "snap_socket": "socket_hand_r",
                "from_socket": "grip"
            }
        ]
    });
    let manifest_path = guard.path().join("manifest.json");
    fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let asm_out = run_cli(
        &foundry_bin(),
        &[
            "assemble",
            manifest_path.to_str().unwrap(),
            "--out",
            asm_dir.to_str().unwrap(),
        ],
        &root,
    );
    assert!(
        asm_out.status.success(),
        "assemble failed:\nstdout:\n{}\nstderr:\n{}",
        stdout_str(&asm_out),
        stderr_str(&asm_out)
    );

    let report: Value =
        serde_json::from_str(&fs::read_to_string(asm_dir.join("assemble_report.json")).unwrap())
            .unwrap();
    assert_eq!(report["ok"], json!(true));
    assert_eq!(report["status"], json!("PASS"));
    assert_eq!(report["unweighted_verts"], json!(0));
    assert!(report["meshes"].as_u64().unwrap() >= 2);

    assert_valid_glb(&asm_dir.join("model.glb"));
    assert_valid_png(&asm_dir.join("turnaround.png"));
}

#[test]
#[ignore = "requires real Blender installation"]
fn standalone_binary_runs_without_python_on_path() {
    let root = repo_root();
    let blender_exe = blender::find(None).expect("real Blender installation must be discoverable");

    let guard = TempGuard::new("standalone_no_python");
    let bin_dir = guard.path().join("bin");
    fs::create_dir_all(&bin_dir).unwrap();

    let src_bin = foundry_bin();
    let bin_name = src_bin.file_name().unwrap();
    let standalone_bin = bin_dir.join(bin_name);
    fs::copy(&src_bin, &standalone_bin).unwrap();

    // Copy recipe outside the repo so working dir is completely isolated from repo sources
    let work_dir = guard.path().join("work");
    fs::create_dir_all(&work_dir).unwrap();
    let local_recipe = work_dir.join("greatsword.json");
    fs::copy(root.join("examples/weapon/greatsword.json"), &local_recipe).unwrap();

    // Empty/minimal PATH excluding Python; pass Blender's dir or BLENDER env explicitly
    let empty_path_dir = guard.path().join("empty_path");
    fs::create_dir_all(&empty_path_dir).unwrap();
    let blender_dir = blender_exe.parent().unwrap();
    let isolated_path = std::env::join_paths([empty_path_dir.as_path(), blender_dir]).unwrap();

    let run_isolated = |args: &[&str]| -> Output {
        Command::new(&standalone_bin)
            .args(args)
            .current_dir(&work_dir)
            .env("PATH", &isolated_path)
            .env("BLENDER", &blender_exe)
            .env_remove("FOUNDRY_PROFILE")
            .env_remove("PYTHONPATH")
            .env_remove("PYTHONHOME")
            .output()
            .expect("spawn standalone foundry binary")
    };

    // 1. foundry doctor
    let doc_out = run_isolated(&["doctor"]);
    assert!(
        doc_out.status.success(),
        "doctor failed:\nstdout:\n{}\nstderr:\n{}",
        stdout_str(&doc_out),
        stderr_str(&doc_out)
    );
    let doc_stdout = stdout_str(&doc_out);
    assert!(doc_stdout.contains("blender:"), "stdout: {doc_stdout}");
    assert!(doc_stdout.contains("parts: 12"), "stdout: {doc_stdout}");

    // 2. foundry build --export-only
    let out1 = work_dir.join("out_fast");
    let b1 = run_isolated(&[
        "build",
        local_recipe.to_str().unwrap(),
        "--out",
        out1.to_str().unwrap(),
        "--export-only",
    ]);
    assert!(
        b1.status.success(),
        "build --export-only failed:\nstdout:\n{}\nstderr:\n{}",
        stdout_str(&b1),
        stderr_str(&b1)
    );
    assert_valid_glb(&out1.join("model.glb"));
    assert!(!out1.join("sheet.png").exists());
    let rep1: Value =
        serde_json::from_str(&fs::read_to_string(out1.join("report.json")).unwrap()).unwrap();
    assert_eq!(rep1["ok"], json!(true));
    assert_eq!(rep1["blender_ok"], json!(true));
    assert_eq!(rep1["mesh_hash"], json!("6225b688d15a67c2"));

    // 3. foundry build (full Blender + native sheet.png)
    let out2 = work_dir.join("out_full");
    let b2 = run_isolated(&[
        "build",
        local_recipe.to_str().unwrap(),
        "--out",
        out2.to_str().unwrap(),
    ]);
    assert!(
        b2.status.success(),
        "full build failed:\nstdout:\n{}\nstderr:\n{}",
        stdout_str(&b2),
        stderr_str(&b2)
    );
    assert_valid_glb(&out2.join("model.glb"));
    assert_valid_png(&out2.join("sheet.png"));
    let rep2: Value =
        serde_json::from_str(&fs::read_to_string(out2.join("report.json")).unwrap()).unwrap();
    assert_eq!(rep2["ok"], json!(true));
    assert_eq!(rep2["blender_ok"], json!(true));
    assert_eq!(rep2["mesh_hash"], json!("6225b688d15a67c2"));
}
