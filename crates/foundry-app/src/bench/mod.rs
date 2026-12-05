//! Benchmark orchestrator (`foundry bench <suite.toml> {prepare,run,score,report}`),
//! matching `foundry/bench/__main__.py`.

pub mod judge;
pub mod measure;
pub mod report;
pub mod runner;
pub mod suite;
pub mod usage;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

use judge::{DEFAULT_JUDGE_TIMEOUT, JudgePass, JudgedResult};
use measure::DEFAULT_MEASURE_TIMEOUT;
use report::RunRow;
use runner::RunJob;
use suite::{RunEntry, Suite, absolutize_path};

pub const RIGGED_VIEWS: &[&str] = &["front", "threeq", "back", "clay_threeq", "posed"];
pub const STATIC_VIEWS: &[&str] = &["front", "threeq", "side", "back", "clay_threeq"];
pub const ANIM_VIEWS_3Q: &[&str] = &[
    "anim_f00", "anim_f01", "anim_f02", "anim_f03", "anim_f04", "anim_f05",
];
pub const ANIM_VIEWS_SIDE: &[&str] = &[
    "anim_side_f00",
    "anim_side_f01",
    "anim_side_f02",
    "anim_side_f03",
    "anim_side_f04",
    "anim_side_f05",
];

#[derive(Debug, Error)]
pub enum BenchError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("TOML parse error in {path}: {message}")]
    Toml { path: PathBuf, message: String },
    #[error("JSON error at {path}: {source}")]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("{path}: file(s) not found: {missing:?}")]
    FilesNotFound { path: PathBuf, missing: Vec<String> },
    #[error("{0}")]
    Validation(String),
    #[error("{0}")]
    NotFound(String),
    #[error("{0}")]
    Runtime(String),
    #[error(transparent)]
    Blender(#[from] crate::blender::BlenderError),
    #[error(transparent)]
    Sheet(#[from] crate::sheet::SheetError),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchStep {
    Prepare,
    Run,
    Score,
    Report,
}

#[derive(Debug, Clone)]
pub struct BenchOptions {
    pub suite_path: PathBuf,
    pub step: BenchStep,
    pub out_dir: PathBuf,
    pub parallel: usize,
    pub only: Vec<String>,
    pub agents: Vec<String>,
    pub no_render: bool,
    pub no_judge: bool,
    pub no_ledger: bool,
}

impl BenchOptions {
    pub fn new(suite_path: PathBuf, step: BenchStep, out_dir: PathBuf) -> Self {
        Self {
            suite_path,
            step,
            out_dir,
            parallel: 2,
            only: Vec::new(),
            agents: Vec::new(),
            no_render: false,
            no_judge: false,
            no_ledger: false,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct RunIndexFile {
    suite: String,
    runs: Vec<RunEntry>,
}

#[derive(Debug, Serialize, Deserialize)]
struct ResultsFile {
    suite: String,
    rows: Vec<RunRow>,
}

/// Resolve the `{foundry}` root directory:
/// 1. `$FOUNDRY_ROOT` env var (when non-empty)
/// 2. Walk ancestors from `suite_root`, `current_dir()`, and `current_exe()` looking for
///    `bench/judges/agent_judge.py` or `Cargo.toml`
/// 3. Fallback to `current_dir()`.
pub fn resolve_foundry_root(suite_root: Option<&Path>) -> PathBuf {
    let env_root = std::env::var("FOUNDRY_ROOT").ok();
    let cwd = std::env::current_dir().ok();
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    resolve_foundry_root_with_sources(
        env_root.as_deref(),
        suite_root,
        cwd.as_deref(),
        exe_dir.as_deref(),
    )
}

pub(crate) fn resolve_foundry_root_with_sources(
    env_root: Option<&str>,
    suite_root: Option<&Path>,
    cwd: Option<&Path>,
    exe_dir: Option<&Path>,
) -> PathBuf {
    if let Some(raw) = env_root
        && !raw.trim().is_empty()
    {
        return PathBuf::from(raw.trim());
    }
    let has_marker = |dir: &Path| -> bool {
        dir.join("bench")
            .join("judges")
            .join("agent_judge.py")
            .is_file()
            || dir.join("Cargo.toml").is_file()
    };
    let mut seeds: Vec<&Path> = Vec::new();
    if let Some(sr) = suite_root {
        seeds.push(sr);
    }
    if let Some(c) = cwd {
        seeds.push(c);
    }
    if let Some(e) = exe_dir {
        seeds.push(e);
    }
    for seed in seeds {
        let mut cur = Some(seed);
        while let Some(dir) = cur {
            if has_marker(dir) {
                return dir.to_path_buf();
            }
            cur = dir.parent();
        }
    }
    cwd.map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, BenchError> {
    let text = fs::read_to_string(path).map_err(|source| BenchError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    serde_json::from_str(&text).map_err(|source| BenchError::Json {
        path: path.to_path_buf(),
        source,
    })
}

fn load_runs(out: &Path) -> Result<Vec<RunEntry>, BenchError> {
    let index = out.join("run_index.json");
    if !index.is_file() {
        return Err(BenchError::NotFound(format!(
            "{} not found; run the `prepare` step first",
            index.display()
        )));
    }
    let parsed: RunIndexFile = read_json(&index)?;
    Ok(parsed.runs)
}

fn file_mtime(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).ok().and_then(|m| m.modified().ok())
}

pub fn step_prepare(
    s: &Suite,
    out: &Path,
    opts: &BenchOptions,
    foundry_root: &Path,
) -> Result<Vec<RunEntry>, BenchError> {
    let made = suite::prepare(s, out, foundry_root)?;
    println!(
        "{}: {} run(s), {} new folder(s) under {}",
        s.name,
        suite::matrix(s).len(),
        made.len(),
        out.join("runs").display()
    );
    for run in &made {
        println!("  {}", run.id);
    }
    println!(
        "  next: foundry bench {} run --out {}",
        opts.suite_path.display(),
        out.display()
    );
    Ok(made)
}

pub fn step_run(
    s: &Suite,
    out: &Path,
    opts: &BenchOptions,
    foundry_root: &Path,
) -> Result<Vec<runner::Timing>, BenchError> {
    let only_set: BTreeSet<&str> = opts.only.iter().map(String::as_str).collect();
    let agent_set: BTreeSet<&str> = opts.agents.iter().map(String::as_str).collect();
    let runs = load_runs(out)?;

    let mut jobs = Vec::new();
    for r in &runs {
        if !only_set.is_empty() && !only_set.contains(r.id.as_str()) {
            continue;
        }
        if !agent_set.is_empty() && !agent_set.contains(r.agent.as_str()) {
            continue;
        }
        let cmd = suite::command(s, r, out, foundry_root)?;
        let timeout_s = s.agents[&r.agent].timeout_min * 60.0;
        jobs.push(RunJob {
            id: r.id.clone(),
            cmd,
            run_dir: out.join("runs").join(&r.id),
            timeout_s,
        });
    }

    let timings = runner::run_all(&jobs, &out.join("logs"), opts.parallel)?;
    for t in &timings {
        let suffix = if t.timed_out { " (timed out)" } else { "" };
        println!(
            "  {}: {:.1} min, exit {}{}",
            t.id,
            t.seconds / 60.0,
            t.exit,
            suffix
        );
    }
    println!(
        "  next: foundry bench {} score --out {}",
        opts.suite_path.display(),
        out.display()
    );
    Ok(timings)
}

/// Measure one started run's transcript, timing, friction, delivered `.glb`, and case limits.
pub fn score_run(
    s: &Suite,
    out: &Path,
    run: &RunEntry,
    blender_bin: Option<&Path>,
    foundry_root: &Path,
) -> RunRow {
    let log = out.join("logs");
    let agent = &s.agents[&run.agent];
    let forbid = suite::forbidden_text(s, &run.arm, foundry_root);
    let usage_rep = usage::parse(
        &agent.transcript,
        &log.join(format!("{}.jsonl", run.id)),
        &forbid,
    );
    let timing_path = log.join(format!("{}.timing.json", run.id));
    let timing = if timing_path.is_file() {
        read_json(&timing_path).ok()
    } else {
        None
    };

    let run_dir = out.join("runs").join(&run.id);
    let friction_txt = usage::friction(&run_dir.join(&s.notes));
    let glb = run_dir.join(&s.deliverable);

    let mut delivered = glb.is_file();
    let mut limits = Vec::new();
    let mut stats: Option<Value> = None;
    let mut error: Option<String> = None;

    if delivered {
        if let Some(blender_path) = blender_bin {
            let scores_dir = out.join("scores").join(&run.id);
            let stats_path = scores_dir.join("stats.json");
            let cached_fresh = stats_path.is_file()
                && match (file_mtime(&stats_path), file_mtime(&glb)) {
                    (Some(st), Some(gt)) => st >= gt,
                    _ => false,
                };
            let measured = if cached_fresh {
                read_json::<Value>(&stats_path)
            } else {
                measure::measure(blender_path, &glb, &scores_dir, DEFAULT_MEASURE_TIMEOUT)
            };
            match measured {
                Ok(st) => {
                    limits = measure::check_limits(&st, &s.cases[&run.case].limits);
                    stats = Some(st);
                }
                Err(e) => {
                    delivered = false;
                    error = Some(e.to_string());
                }
            }
        }
    } else {
        error = Some(format!("no {}", s.deliverable));
    }

    let limits_ok = delivered && limits.iter().all(|c| c.ok);
    RunRow {
        id: run.id.clone(),
        case: run.case.clone(),
        arm: run.arm.clone(),
        agent: run.agent.clone(),
        repeat: run.repeat,
        usage: usage_rep,
        timing,
        friction: friction_txt,
        delivered,
        limits,
        stats,
        error,
        limits_ok,
        judged: None,
    }
}

/// Blind judging passes over one case's delivered runs.
pub fn judge_case(
    s: &Suite,
    out: &Path,
    case: &str,
    rows: &[RunRow],
    foundry_root: &Path,
) -> Result<BTreeMap<String, JudgedResult>, BenchError> {
    let ids: Vec<String> = rows
        .iter()
        .filter(|r| r.case == case && r.delivered && r.stats.is_some())
        .map(|r| r.id.clone())
        .collect();
    let cmds = &s.judge.cmds;
    if ids.is_empty() || cmds.is_empty() {
        return Ok(BTreeMap::new());
    }

    let case_cfg = &s.cases[case];
    let is_anim = case_cfg.limits.min_clips.is_some_and(|n| n > 0);
    let fallback_views = if case_cfg.limits.skinned == Some(true) {
        RIGGED_VIEWS
    } else {
        STATIC_VIEWS
    };
    let views: Vec<&str> = if is_anim {
        ANIM_VIEWS_3Q
            .iter()
            .chain(ANIM_VIEWS_SIDE.iter())
            .copied()
            .collect()
    } else {
        fallback_views.to_vec()
    };
    let criteria: Vec<String> = case_cfg
        .criteria
        .clone()
        .unwrap_or_else(|| s.judge.criteria.clone());

    let mut passes = Vec::with_capacity(s.judge.passes);
    for k in 1..=s.judge.passes {
        let labels = judge::blind(&ids, k as u64);
        let pdir = out.join("judge").join(case).join(format!("pass{k}"));
        fs::create_dir_all(&pdir).map_err(|source| BenchError::Io {
            path: pdir.clone(),
            source,
        })?;

        let mut strips: BTreeMap<String, PathBuf> = BTreeMap::new();
        for (letter, rid) in &labels {
            let sdir = out.join("scores").join(rid);
            let strip_out = pdir.join(format!("{letter}.png"));
            let path = if is_anim && sdir.join("anim_f00.png").is_file() {
                let row_3q: Vec<PathBuf> = ANIM_VIEWS_3Q
                    .iter()
                    .map(|v| sdir.join(format!("{v}.png")))
                    .filter(|p| p.is_file())
                    .collect();
                let row_sd: Vec<PathBuf> = ANIM_VIEWS_SIDE
                    .iter()
                    .map(|v| sdir.join(format!("{v}.png")))
                    .filter(|p| p.is_file())
                    .collect();
                let rows_imgs: Vec<Vec<PathBuf>> = [row_3q, row_sd]
                    .into_iter()
                    .filter(|r| !r.is_empty())
                    .collect();
                judge::strip_rows(letter, &rows_imgs, &strip_out, 240)?
            } else {
                let view_paths: Vec<PathBuf> = fallback_views
                    .iter()
                    .map(|v| sdir.join(format!("{v}.png")))
                    .collect();
                judge::strip(letter, &view_paths, &strip_out, 560)?
            };
            strips.insert(letter.clone(), path);
        }

        let ref_ext = case_cfg
            .reference
            .extension()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .map(|e| format!(".{e}"))
            .unwrap_or_default();
        let ref_name = format!("reference{ref_ext}");
        let reference = pdir.join(&ref_name);
        fs::copy(&case_cfg.reference, &reference).map_err(|source| BenchError::Io {
            path: reference.clone(),
            source,
        })?;

        let mut board_imgs = Vec::with_capacity(1 + strips.len());
        board_imgs.push(reference);
        board_imgs.extend(strips.values().cloned());
        judge::board(&board_imgs, &pdir.join("board.png"))?;

        let cands_json: BTreeMap<String, String> = strips
            .iter()
            .filter_map(|(k_, v)| {
                v.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| (k_.clone(), n.to_string()))
            })
            .collect();
        let payload = json!({
            "case": case,
            "reference": ref_name,
            "criteria": criteria,
            "scale": "0-10",
            "views": views,
            "candidates": cands_json,
        });
        let payload_path = pdir.join("payload.json");
        let payload_str =
            serde_json::to_string_pretty(&payload).map_err(|source| BenchError::Json {
                path: payload_path.clone(),
                source,
            })?;
        fs::write(&payload_path, payload_str).map_err(|source| BenchError::Io {
            path: payload_path,
            source,
        })?;

        let result_path = pdir.join("result.json");
        let labels_path = pdir.join("labels.json");
        let same = result_path.is_file()
            && labels_path.is_file()
            && read_json::<BTreeMap<String, String>>(&labels_path)
                .ok()
                .as_ref()
                == Some(&labels);
        let labels_str =
            serde_json::to_string_pretty(&labels).map_err(|source| BenchError::Json {
                path: labels_path.clone(),
                source,
            })?;
        fs::write(&labels_path, labels_str).map_err(|source| BenchError::Io {
            path: labels_path,
            source,
        })?;

        if !same {
            let cmd = cmds[(k - 1) % cmds.len()]
                .replace("{suite}", &s.root.to_string_lossy())
                .replace("{foundry}", &foundry_root.to_string_lossy());
            let asked = judge::ask(&cmd, &payload, &pdir, DEFAULT_JUDGE_TIMEOUT)?;
            let res_str =
                serde_json::to_string_pretty(&asked).map_err(|source| BenchError::Json {
                    path: result_path.clone(),
                    source,
                })?;
            fs::write(&result_path, res_str).map_err(|source| BenchError::Io {
                path: result_path.clone(),
                source,
            })?;
        }

        let result_val: Value = read_json(&result_path)?;
        passes.push(JudgePass {
            labels,
            result: result_val,
        });
    }

    Ok(judge::unblind(&passes, &criteria))
}

pub fn step_score(
    s: &Suite,
    out: &Path,
    opts: &BenchOptions,
    foundry_root: &Path,
) -> Result<Vec<RunRow>, BenchError> {
    let blender_bin = if opts.no_render {
        None
    } else {
        Some(crate::blender::find(None)?)
    };
    step_score_with(s, out, opts, foundry_root, |suite_ref, out_ref, run| {
        score_run(
            suite_ref,
            out_ref,
            run,
            blender_bin.as_deref(),
            foundry_root,
        )
    })
}

pub(crate) fn step_score_with<F>(
    s: &Suite,
    out: &Path,
    opts: &BenchOptions,
    foundry_root: &Path,
    mut scorer: F,
) -> Result<Vec<RunRow>, BenchError>
where
    F: FnMut(&Suite, &Path, &RunEntry) -> RunRow,
{
    let runs = load_runs(out)?;
    let started: Vec<RunEntry> = runs
        .into_iter()
        .filter(|r| {
            out.join("logs")
                .join(format!("{}.timing.json", r.id))
                .is_file()
                || out.join("logs").join(format!("{}.jsonl", r.id)).is_file()
        })
        .collect();

    let mut rows: Vec<RunRow> = started.iter().map(|r| scorer(s, out, r)).collect();

    for case in &s.case_order {
        let judged = if opts.no_judge {
            BTreeMap::new()
        } else {
            match judge_case(s, out, case, &rows, foundry_root) {
                Ok(j) => j,
                Err(e) => {
                    println!("  judge: {case}: {e}");
                    BTreeMap::new()
                }
            }
        };
        for r in &mut rows {
            if r.case == *case {
                r.judged = judged.get(&r.id).cloned();
            }
        }
    }

    let results_path = out.join("results.json");
    let results_json = serde_json::to_string_pretty(&ResultsFile {
        suite: s.name.clone(),
        rows: rows.clone(),
    })
    .map_err(|source| BenchError::Json {
        path: results_path.clone(),
        source,
    })?;
    fs::write(&results_path, results_json).map_err(|source| BenchError::Io {
        path: results_path.clone(),
        source,
    })?;

    for r in &rows {
        let q = r.judged.as_ref().and_then(|j| j.quality);
        let bad: Vec<&str> = r
            .limits
            .iter()
            .filter(|c| !c.ok)
            .map(|c| c.check.as_str())
            .collect();
        let status_str = if r.delivered {
            "delivered".to_string()
        } else {
            format!(
                "NOT delivered ({})",
                r.error.as_deref().unwrap_or("unknown error")
            )
        };
        let lim_str = if bad.is_empty() {
            String::new()
        } else {
            format!("; limits failed: {}", bad.join(", "))
        };
        let q_str = match q {
            Some(v) => format!("; quality {v}"),
            None => String::new(),
        };
        let forb_str = if r.usage.forbidden.is_empty() {
            String::new()
        } else {
            format!("; USED FORBIDDEN {:?}", r.usage.forbidden)
        };
        println!("  {}: {status_str}{lim_str}{q_str}{forb_str}", r.id);
    }
    println!("  results: {}", results_path.display());
    println!(
        "  look: {}",
        out.join("judge")
            .join("<case>")
            .join("pass1")
            .join("board.png")
            .display()
    );
    Ok(rows)
}

pub fn step_report(
    s: &Suite,
    out: &Path,
    opts: &BenchOptions,
    foundry_root: &Path,
) -> Result<String, BenchError> {
    let results_path = out.join("results.json");
    if !results_path.is_file() {
        return Err(BenchError::NotFound(format!(
            "{} not found; run the `score` step first",
            results_path.display()
        )));
    }
    let parsed: ResultsFile = read_json(&results_path)?;
    let text = report::markdown(&s.name, &parsed.rows, s.baseline.as_deref());
    let report_path = out.join("report.md");
    fs::write(&report_path, &text).map_err(|source| BenchError::Io {
        path: report_path.clone(),
        source,
    })?;
    print!("{text}");
    if !opts.no_ledger {
        let ledger = s.ledger.clone().unwrap_or_else(|| out.join("ledger.jsonl"));
        let rev = report::foundry_rev(foundry_root);
        report::append_ledger(&ledger, &s.name, &parsed.rows, s.baseline.as_deref(), &rev)?;
        println!("ledger: {}", ledger.display());
    }
    println!("report: {}", report_path.display());
    Ok(text)
}

/// Execute the requested benchmark step end-to-end.
pub fn run_step(opts: &BenchOptions) -> Result<(), BenchError> {
    let s = suite::load(&opts.suite_path)?;
    let out = absolutize_path(&opts.out_dir);
    let foundry_root = resolve_foundry_root(Some(&s.root));
    match opts.step {
        BenchStep::Prepare => {
            step_prepare(&s, &out, opts, &foundry_root)?;
        }
        BenchStep::Run => {
            step_run(&s, &out, opts, &foundry_root)?;
        }
        BenchStep::Score => {
            step_score(&s, &out, opts, &foundry_root)?;
        }
        BenchStep::Report => {
            step_report(&s, &out, opts, &foundry_root)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::suite::tests::{TEST_SUITE, make_suite};
    use crate::bench::usage::tests::write_stream_transcript;
    use crate::plugin::find_python;
    use image::{Rgba, RgbaImage};

    #[test]
    fn resolves_foundry_root_from_env_suite_cwd_or_exe() {
        let tmp = std::env::temp_dir().join(format!("bench_test_root_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);

        let repo = tmp.join("repo");
        let suite_sub = repo.join("bench").join("props");
        fs::create_dir_all(&suite_sub).unwrap();
        fs::create_dir_all(repo.join("bench").join("judges")).unwrap();
        fs::write(
            repo.join("bench").join("judges").join("agent_judge.py"),
            "# judge\n",
        )
        .unwrap();

        let elsewhere = tmp.join("elsewhere");
        fs::create_dir_all(&elsewhere).unwrap();

        // 1. $FOUNDRY_ROOT wins
        let env_p = tmp.join("custom_root");
        assert_eq!(
            resolve_foundry_root_with_sources(
                Some(env_p.to_str().unwrap()),
                Some(&suite_sub),
                Some(&elsewhere),
                None
            ),
            env_p
        );

        // 2. Empty env falls back to suite_root ancestor walk
        assert_eq!(
            resolve_foundry_root_with_sources(
                Some("   "),
                Some(&suite_sub),
                Some(&elsewhere),
                None
            ),
            repo
        );

        // 3. Cargo.toml marker in exe ancestor
        let cargo_repo = tmp.join("cargo_repo");
        let exe_dir = cargo_repo.join("target").join("release");
        fs::create_dir_all(&exe_dir).unwrap();
        fs::write(cargo_repo.join("Cargo.toml"), "[workspace]\n").unwrap();
        assert_eq!(
            resolve_foundry_root_with_sources(
                None,
                Some(&elsewhere),
                Some(&elsewhere),
                Some(&exe_dir)
            ),
            cargo_repo
        );

        // 4. Fallback to cwd
        assert_eq!(
            resolve_foundry_root_with_sources(None, Some(&elsewhere), Some(&elsewhere), None),
            elsewhere
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn prepare_score_report_steps_without_blender_or_judge() {
        let tmp = std::env::temp_dir().join(format!("bench_test_e2e_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let sp = make_suite(
            &tmp.join("suite"),
            &TEST_SUITE.replace("repeats = 2", "repeats = 1"),
        );
        let out = tmp.join("out");
        let foundry_root = tmp.join("foundry_root");

        let s = suite::load(&sp).unwrap();
        let prep_opts = BenchOptions::new(sp.clone(), BenchStep::Prepare, out.clone());
        step_prepare(&s, &out, &prep_opts, &foundry_root).unwrap();

        // Missing run_index.json errors mentioning `prepare`
        let nowhere = tmp.join("nowhere");
        let mut bad_opts = BenchOptions::new(sp.clone(), BenchStep::Score, nowhere.clone());
        bad_opts.no_render = true;
        bad_opts.no_judge = true;
        let err = step_score(&s, &nowhere, &bad_opts, &foundry_root)
            .unwrap_err()
            .to_string();
        assert!(err.contains("prepare"));

        write_stream_transcript(
            &out.join("logs").join("sword-foundry-small-r1.jsonl"),
            2.0,
            300,
            false,
        );
        write_stream_transcript(
            &out.join("logs").join("sword-baseline-small-r1.jsonl"),
            5.0,
            900,
            true,
        );
        let delivered = out
            .join("runs")
            .join("sword-foundry-small-r1")
            .join("deliver");
        fs::create_dir_all(&delivered).unwrap();
        fs::write(delivered.join("model.glb"), b"glTF").unwrap();
        fs::write(
            delivered.join("NOTES.md"),
            "## Friction\n- the docs had no example\n",
        )
        .unwrap();

        let mut score_opts = BenchOptions::new(sp.clone(), BenchStep::Score, out.clone());
        score_opts.no_render = true;
        score_opts.no_judge = true;
        step_score(&s, &out, &score_opts, &foundry_root).unwrap();

        let res: ResultsFile = read_json(&out.join("results.json")).unwrap();
        let by_id: BTreeMap<String, RunRow> =
            res.rows.into_iter().map(|r| (r.id.clone(), r)).collect();
        assert!(by_id["sword-foundry-small-r1"].delivered);
        assert_eq!(
            by_id["sword-foundry-small-r1"].friction,
            "- the docs had no example"
        );
        assert!(!by_id["sword-baseline-small-r1"].delivered);
        assert_eq!(
            by_id["sword-baseline-small-r1"].usage.forbidden,
            vec!["foundry"]
        );

        let rep_opts = BenchOptions::new(sp, BenchStep::Report, out.clone());
        step_report(&s, &out, &rep_opts, &foundry_root).unwrap();
        let rep_md = fs::read_to_string(out.join("report.md")).unwrap();
        assert!(rep_md.contains("| small | foundry | 1 | 1 |"));
        let ledger_line: Value =
            serde_json::from_str(&fs::read_to_string(out.join("ledger.jsonl")).unwrap()).unwrap();
        assert_eq!(ledger_line["suite"], "demo");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn score_leaves_out_unlaunched_runs_and_rejudges_when_board_changes() {
        let Some(python) = find_python() else {
            return;
        };
        let tmp = std::env::temp_dir().join(format!("bench_test_rejudge_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let judge_script = tmp.join("count_judge.py");
        fs::write(
            &judge_script,
            "import json, sys, pathlib\n\
             p = json.load(sys.stdin)\n\
             log = pathlib.Path(sys.argv[1]); log.write_text(log.read_text() + 'x' if log.exists() else 'x')\n\
             print(json.dumps({'scores': {k: {c: 5 for c in p['criteria']} for k in p['candidates']}}))\n",
        )
        .unwrap();
        let calls = tmp.join("calls.txt");
        let judge_cmd = format!(
            "\"{}\" \"{}\" \"{}\"",
            python.to_string_lossy().replace('\\', "/"),
            judge_script.to_string_lossy().replace('\\', "/"),
            calls.to_string_lossy().replace('\\', "/"),
        );

        let multi_txt = TEST_SUITE
            .replace("repeats = 2", "repeats = 1")
            .replace("passes = 2", &format!("passes = 1\ncmd = '{judge_cmd}'"))
            .replace(
                "[agents.small]\ncmd = 'agent --print \"{prompt}\" {arm_flags}'\ntranscript = \"stream-json\"",
                "[agents.small]\ncmd = 'agent --print \"{prompt}\" {arm_flags}'\ntranscript = \"stream-json\"\ndir_flag = '--add-dir \"{dir}\"'\n[agents.other]\ncmd = 'other -p \"{prompt}\" {arm_flags}'\ntranscript = \"json-stats\"\ndir_flag = '--include \"{dir}\"'",
            )
            .replace("flags = \"--add-dir {foundry}\"", "dirs = [\"{foundry}\"]");
        let sp = make_suite(&tmp.join("suite"), &multi_txt);
        let out = tmp.join("out");
        let foundry_root = tmp.join("foundry_root");

        let s = suite::load(&sp).unwrap();
        let prep_opts = BenchOptions::new(sp.clone(), BenchStep::Prepare, out.clone());
        step_prepare(&s, &out, &prep_opts, &foundry_root).unwrap();

        let deliver = |rid: &str| {
            write_stream_transcript(
                &out.join("logs").join(format!("{rid}.jsonl")),
                1.0,
                10,
                false,
            );
            let d = out.join("runs").join(rid).join("deliver");
            fs::create_dir_all(&d).unwrap();
            fs::write(d.join("model.glb"), b"glTF").unwrap();
            let sdir = out.join("scores").join(rid);
            fs::create_dir_all(&sdir).unwrap();
            for v in STATIC_VIEWS.iter().chain(std::iter::once(&"posed")) {
                RgbaImage::from_pixel(40, 50, Rgba([90, 90, 90, 255]))
                    .save(sdir.join(format!("{v}.png")))
                    .unwrap();
            }
        };

        let fake_score = |suite_ref: &Suite, out_ref: &Path, run: &RunEntry| -> RunRow {
            let mut row = score_run(suite_ref, out_ref, run, None, &foundry_root);
            if row.delivered {
                row.stats = Some(json!({"tris": 10}));
                row.limits_ok = true;
            }
            row
        };

        let mut score_opts = BenchOptions::new(sp, BenchStep::Score, out.clone());
        score_opts.no_render = true;

        deliver("sword-foundry-small-r1");
        step_score_with(&s, &out, &score_opts, &foundry_root, fake_score).unwrap();
        let res1: ResultsFile = read_json(&out.join("results.json")).unwrap();
        assert_eq!(res1.rows.len(), 1);
        assert_eq!(res1.rows[0].id, "sword-foundry-small-r1");
        assert_eq!(
            res1.rows[0].judged.as_ref().and_then(|j| j.quality),
            Some(5.0)
        );
        assert_eq!(fs::read_to_string(&calls).unwrap(), "x");

        // Same board: verdict is cached, judge is not called again
        step_score_with(&s, &out, &score_opts, &foundry_root, fake_score).unwrap();
        assert_eq!(fs::read_to_string(&calls).unwrap(), "x");

        // New candidate: board changes, judge is called again
        deliver("sword-baseline-other-r1");
        step_score_with(&s, &out, &score_opts, &foundry_root, fake_score).unwrap();
        assert_eq!(fs::read_to_string(&calls).unwrap(), "xx");
        let res2: ResultsFile = read_json(&out.join("results.json")).unwrap();
        assert_eq!(res2.rows.len(), 2);

        let _ = fs::remove_dir_all(&tmp);
    }
}
