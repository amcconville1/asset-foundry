use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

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
    let dir = std::env::temp_dir().join(format!("foundry_cli_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_cli(args: &[&str], cwd: &Path) -> Output {
    Command::new(foundry_bin())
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

fn make_glb_bytes(doc: &Value) -> Vec<u8> {
    let mut json_bytes = serde_json::to_vec(doc).unwrap();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let total_len = (12 + 8 + json_bytes.len()) as u32;
    let mut out = Vec::with_capacity(total_len as usize);
    out.extend_from_slice(&0x46546C67u32.to_le_bytes()); // glTF
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&total_len.to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes()); // JSON
    out.extend_from_slice(&json_bytes);
    out
}

#[test]
fn help_lists_all_twenty_one_subcommands_and_epilogs_match_python() {
    let root = repo_root();
    let top = run_cli(&["--help"], &root);
    assert!(top.status.success(), "stderr: {}", stderr_str(&top));
    let top_out = stdout_str(&top);
    for cmd in [
        "build",
        "check",
        "parts",
        "doctor",
        "guide",
        "compare",
        "new",
        "brief",
        "round",
        "status",
        "feedback",
        "export",
        "review",
        "rig",
        "concept-rig",
        "anim",
        "anim-check",
        "assemble",
        "style",
        "eval",
        "bench",
    ] {
        assert!(top_out.contains(cmd), "missing subcommand {cmd} in --help");
    }

    // Mirrors tests/test_cli_help.py for both -h and --help
    for flag in ["-h", "--help"] {
        let rig_help = run_cli(&["rig", flag], &root);
        assert!(rig_help.status.success());
        let rig_out = stdout_str(&rig_help);
        for key in [
            "name",
            "proportions",
            "features",
            "extensions",
            "materials",
            "body_style",
            "render_size",
            "examples/rig_hero.json",
            "foundry guide",
        ] {
            assert!(rig_out.contains(key), "rig {flag} missing {key}");
        }

        let anim_help = run_cli(&["anim", flag], &root);
        assert!(anim_help.status.success());
        let anim_out = stdout_str(&anim_help);
        for key in [
            "rig",
            "fps",
            "poses",
            "clips",
            "cycle",
            "swing",
            "additive",
            "bone_map",
            "examples/anim_basic.json",
            "foundry guide",
        ] {
            assert!(anim_out.contains(key), "anim {flag} missing {key}");
        }
    }
}

#[test]
fn global_profile_works_before_and_after_subcommands_and_via_env() {
    let dir = temp_dir("profile");
    let root = repo_root();
    let prof_path = dir.join("custom.toml");
    fs::write(
        &prof_path,
        "[foundry]\nroot = \".\"\ncatalog = \"cat\"\n[family.weapon]\ntri_budget = 500\n",
    )
    .unwrap();
    let p_str = prof_path.to_str().unwrap();

    // Before subcommand
    let out1 = run_cli(&["--profile", p_str, "guide"], &root);
    assert!(out1.status.success());
    let s1 = stdout_str(&out1);
    assert!(s1.contains("Active profile:"));
    assert!(s1.contains("families: weapon"));

    // After subcommand
    let out2 = run_cli(&["guide", "--profile", p_str], &root);
    assert!(out2.status.success());
    assert_eq!(stdout_str(&out2), s1);

    // Via FOUNDRY_PROFILE env
    let out3 = Command::new(foundry_bin())
        .args(["guide"])
        .current_dir(&root)
        .env("FOUNDRY_PROFILE", p_str)
        .output()
        .unwrap();
    assert!(out3.status.success());
    assert_eq!(stdout_str(&out3), s1);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn parts_check_and_build_export_only_and_no_render() {
    let dir = temp_dir("build_check");
    let root = repo_root();

    // parts --json & parts blade --json & unknown
    let parts_all = run_cli(&["parts", "--json"], &root);
    assert!(parts_all.status.success());
    let arr: Vec<Value> = serde_json::from_str(&stdout_str(&parts_all)).unwrap();
    assert_eq!(arr.len(), 12);

    let parts_blade = run_cli(&["parts", "blade", "--json"], &root);
    assert!(parts_blade.status.success());
    let blade_arr: Vec<Value> = serde_json::from_str(&stdout_str(&parts_blade)).unwrap();
    assert_eq!(blade_arr.len(), 1);
    assert_eq!(blade_arr[0]["part"], "blade");

    let parts_bad = run_cli(&["parts", "no_such_part"], &root);
    assert_eq!(parts_bad.status.code(), Some(1));

    // check valid & invalid
    let sword = root.join("examples/weapon/greatsword.json");
    let chk_ok = run_cli(&["check", sword.to_str().unwrap()], &root);
    assert!(chk_ok.status.success());
    assert!(stdout_str(&chk_ok).starts_with("ok  "));

    let bad_rec = dir.join("bad.json");
    fs::write(
        &bad_rec,
        r#"{"family":"prop","name":"bad","bogus":1,"parts":[{"id":"a","part":"block"}]}"#,
    )
    .unwrap();
    let chk_bad = run_cli(&["check", bad_rec.to_str().unwrap()], &root);
    assert_eq!(chk_bad.status.code(), Some(1));
    assert!(stdout_str(&chk_bad).starts_with("FAIL "));

    // build --export-only fast path writes model.glb + report.json + parts.json
    let out_fast = dir.join("fast");
    let prof = root.join("examples/profile.toml");
    let b_fast = run_cli(
        &[
            "build",
            sword.to_str().unwrap(),
            "--out",
            out_fast.to_str().unwrap(),
            "--export-only",
            "--profile",
            prof.to_str().unwrap(),
        ],
        &root,
    );
    assert!(
        b_fast.status.success(),
        "stdout: {}\nstderr: {}",
        stdout_str(&b_fast),
        stderr_str(&b_fast)
    );
    assert!(stdout_str(&b_fast).starts_with("PASS greatsword:"));
    assert!(out_fast.join("model.glb").is_file());
    assert!(out_fast.join("parts.json").is_file());
    assert!(out_fast.join("report.json").is_file());

    // Failing rule returns exit code 1
    let strict_prof = dir.join("strict.toml");
    fs::write(&strict_prof, "[family.weapon]\ntri_budget = 4\n").unwrap();
    let out_fail = dir.join("fail_build");
    let b_fail = run_cli(
        &[
            "build",
            sword.to_str().unwrap(),
            "--out",
            out_fail.to_str().unwrap(),
            "--no-render",
            "--profile",
            strict_prof.to_str().unwrap(),
        ],
        &root,
    );
    assert_eq!(b_fail.status.code(), Some(1));
    assert!(stdout_str(&b_fail).starts_with("FAIL greatsword:"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rig_anim_and_anim_check_commands_work_pure_rust() {
    let dir = temp_dir("rig_anim");
    let root = repo_root();

    let rig_spec = root.join("examples/rig_hero.json");
    let rig_chk = run_cli(
        &["rig", rig_spec.to_str().unwrap(), "--check", "--json"],
        &root,
    );
    assert!(rig_chk.status.success(), "stderr: {}", stderr_str(&rig_chk));
    let rig_json: Value = serde_json::from_str(&stdout_str(&rig_chk)).unwrap();
    assert_eq!(rig_json["ok"], true);
    assert_eq!(rig_json["bone_count"], 29);
    assert!(rig_json["joints"].is_object());

    let anim_spec = root.join("examples/anim_basic.json");
    let anim_chk = run_cli(&["anim", anim_spec.to_str().unwrap(), "--check"], &root);
    assert!(anim_chk.status.success());
    assert!(stdout_str(&anim_chk).starts_with("PASS basic_moves: 2 clips"));

    let anim_chk_j = run_cli(
        &["anim", anim_spec.to_str().unwrap(), "--check", "--json"],
        &root,
    );
    assert!(anim_chk_j.status.success());
    let anim_json: Value = serde_json::from_str(&stdout_str(&anim_chk_j)).unwrap();
    assert_eq!(anim_json["ok"], true);
    assert_eq!(anim_json["clips"].as_array().unwrap().len(), 2);

    // anim-check pass and fail exit codes
    let rig_glb = dir.join("rig.glb");
    let ok_glb = dir.join("ok.glb");
    let bad_glb = dir.join("bad.glb");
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
        &ok_glb,
        make_glb_bytes(&json!({
            "asset": {"version": "2.0"},
            "nodes": [{"name": "root"}, {"name": "pelvis"}],
            "animations": [{
                "name": "Idle",
                "channels": [{"sampler": 0, "target": {"node": 1, "path": "rotation"}}],
                "samplers": [{"input": 0, "output": 0}]
            }]
        })),
    )
    .unwrap();
    fs::write(
        &bad_glb,
        make_glb_bytes(&json!({
            "asset": {"version": "2.0"},
            "nodes": [{"name": "missing_bone"}],
            "animations": [{
                "name": "Broken",
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "rotation"}}],
                "samplers": [{"input": 0, "output": 0}]
            }]
        })),
    )
    .unwrap();

    let ac_ok = run_cli(
        &[
            "anim-check",
            rig_glb.to_str().unwrap(),
            ok_glb.to_str().unwrap(),
            "--json",
        ],
        &root,
    );
    assert!(ac_ok.status.success());
    let ac_ok_j: Value = serde_json::from_str(&stdout_str(&ac_ok)).unwrap();
    assert_eq!(ac_ok_j["ok"], true);

    let ac_bad = run_cli(
        &[
            "anim-check",
            rig_glb.to_str().unwrap(),
            bad_glb.to_str().unwrap(),
        ],
        &root,
    );
    assert_eq!(ac_bad.status.code(), Some(1));
    assert!(stdout_str(&ac_bad).starts_with("FAIL anim-check:"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn catalog_round_style_eval_export_and_bench_cli_end_to_end() {
    let dir = temp_dir("catalog_e2e");
    let prof = dir.join("profile.toml");
    fs::write(
        &prof,
        "[foundry]\nroot = \".\"\ncatalog = \"catalog\"\n\
         [style]\ncontract = \"style.toml\"\n\
         [family.prop]\ntri_budget = 500\napproval = \"eval\"\n",
    )
    .unwrap();
    let p_str = prof.to_str().unwrap();

    // style init & status (not ready yet -> exit 1)
    let st_init = run_cli(&["style", "init", "--profile", p_str], &dir);
    assert!(st_init.status.success(), "stderr: {}", stderr_str(&st_init));
    assert!(dir.join("style.toml").is_file());

    let st_status = run_cli(&["style", "status", "--json", "--profile", p_str], &dir);
    assert_eq!(st_status.status.code(), Some(1));
    let st_j: Value = serde_json::from_str(&stdout_str(&st_status)).unwrap();
    assert_eq!(st_j["ready"], false);

    // new collection + brief
    let r_new_col = run_cli(
        &[
            "new",
            "crates",
            "--family",
            "prop",
            "--ask",
            "wooden crates",
            "--profile",
            p_str,
        ],
        &dir,
    );
    assert!(r_new_col.status.success());

    let r_brief = run_cli(&["brief", "crates", "--json", "--profile", p_str], &dir);
    assert!(r_brief.status.success());
    let b_j: Value = serde_json::from_str(&stdout_str(&r_brief)).unwrap();
    assert_eq!(b_j["collection"], "crates");
    assert_eq!(b_j["next_round"], 1);

    // round new (--no-render) + round drop
    let rec_a = dir.join("a.json");
    let rec_b = dir.join("b.json");
    fs::write(
        &rec_a,
        r#"{"family":"prop","name":"crate_a","parts":[{"id":"b","part":"block","size":[0.5,0.5,0.5]}]}"#,
    )
    .unwrap();
    fs::write(
        &rec_b,
        r#"{"family":"prop","name":"crate_b","parts":[{"id":"b","part":"block","size":[0.7,0.6,0.5]}]}"#,
    )
    .unwrap();

    let r_rnd = run_cli(
        &[
            "round",
            "new",
            "crates",
            rec_a.to_str().unwrap(),
            rec_b.to_str().unwrap(),
            "--brief",
            "two crates",
            "--no-render",
            "--profile",
            p_str,
        ],
        &dir,
    );
    assert!(r_rnd.status.success(), "stderr: {}", stderr_str(&r_rnd));

    let r_drop = run_cli(
        &["round", "drop", "crates", "r1-B", "--profile", p_str],
        &dir,
    );
    assert!(r_drop.status.success());
    assert!(stdout_str(&r_drop).contains("dropped r1-B"));

    // status
    let r_status = run_cli(&["status", "crates", "--profile", p_str], &dir);
    assert!(r_status.status.success());
    assert!(stdout_str(&r_status).contains("crates (prop, open)"));

    // Add dummy GLB for export after auto-approve eval
    let va_dir = dir.join("catalog/crates/round-1/r1-A");
    fs::write(va_dir.join("model.glb"), b"glTF-dummy").unwrap();
    let r_eval = run_cli(
        &[
            "eval",
            "crates",
            "--auto-approve",
            "--json",
            "--profile",
            p_str,
        ],
        &dir,
    );
    assert!(r_eval.status.success(), "stderr: {}", stderr_str(&r_eval));
    let ev_j: Value = serde_json::from_str(&stdout_str(&r_eval)).unwrap();
    assert_eq!(ev_j["auto_approved"], true);

    let r_fb = run_cli(&["feedback", "crates", "--json", "--profile", p_str], &dir);
    assert!(r_fb.status.success());
    let fb_j: Value = serde_json::from_str(&stdout_str(&r_fb)).unwrap();
    assert_eq!(fb_j["use"].as_array().unwrap().len(), 1);

    let r_exp = run_cli(&["export", "crates", "--close", "--profile", p_str], &dir);
    assert!(r_exp.status.success(), "stderr: {}", stderr_str(&r_exp));
    assert!(stdout_str(&r_exp).contains("status: done"));

    // bench prepare
    let suite_dir = dir.join("bench_suite");
    fs::create_dir_all(&suite_dir).unwrap();
    fs::write(suite_dir.join("TASK.md"), "Build a crate.\n").unwrap();
    fs::write(suite_dir.join("arm.md"), "Use foundry.\n").unwrap();
    fs::write(suite_dir.join("ref.png"), b"png").unwrap();
    let suite_toml = suite_dir.join("suite.toml");
    fs::write(
        &suite_toml,
        "[suite]\nname = \"cli_smoke\"\ntask = \"TASK.md\"\nrepeats = 1\n\
         [agents.small]\ncmd = \"echo {prompt}\"\ntranscript = \"none\"\n\
         [arms.foundry]\nbrief = \"arm.md\"\n\
         [cases.crate]\nreference = \"ref.png\"\n",
    )
    .unwrap();
    let bench_out = dir.join("bench_out");
    let r_bench = run_cli(
        &[
            "bench",
            suite_toml.to_str().unwrap(),
            "prepare",
            "--out",
            bench_out.to_str().unwrap(),
        ],
        &dir,
    );
    assert!(r_bench.status.success(), "stderr: {}", stderr_str(&r_bench));
    assert!(bench_out.join("run_index.json").is_file());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn doctor_runs_without_python_or_pillow_when_blender_missing_exits_1() {
    let dir = temp_dir("doctor");
    let prof = dir.join("profile.toml");
    fs::write(&prof, "[foundry]\nroot = \".\"\n").unwrap();

    // Clear PATH and BLENDER so find() checks standard install or reports missing cleanly,
    // without requiring python/Pillow anywhere.
    let out = Command::new(foundry_bin())
        .args(["doctor", "--profile", prof.to_str().unwrap()])
        .current_dir(&dir)
        .env("PATH", dir.to_str().unwrap())
        .env("BLENDER", "")
        .output()
        .unwrap();
    let stdout = stdout_str(&out);
    assert!(stdout.contains("profile:"));
    assert!(stdout.contains("catalog:"));
    // Either Blender is found via standard Windows install (exit 0 + parts) or missing (exit 1)
    if out.status.success() {
        assert!(stdout.contains("blender:"));
        assert!(stdout.contains("parts: 12"));
    } else {
        assert_eq!(out.status.code(), Some(1));
        assert!(stdout.contains("blender: MISSING"));
    }

    let _ = fs::remove_dir_all(&dir);
}
