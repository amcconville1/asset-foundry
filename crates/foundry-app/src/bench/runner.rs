//! Bounded parallel agent CLI runner with process-tree timeout and `.timing.json` skip-on-resume,
//! matching `foundry/bench/runner.py`.

use std::fs::{self, File};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use super::BenchError;
use crate::blender::kill_process_tree;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Timing {
    pub id: String,
    pub started: String,
    pub seconds: f64,
    pub exit: i32,
    pub timed_out: bool,
}

#[derive(Debug, Clone)]
pub struct RunJob {
    pub id: String,
    pub cmd: String,
    pub run_dir: PathBuf,
    pub timeout_s: f64,
}

#[cfg(windows)]
pub(crate) fn shell_command(cmd_str: &str) -> Command {
    use std::os::windows::process::CommandExt;
    let mut cmd = Command::new("cmd");
    cmd.raw_arg(format!("/S /C \"{cmd_str}\""));
    cmd
}

#[cfg(not(windows))]
pub(crate) fn shell_command(cmd_str: &str) -> Command {
    let mut cmd = Command::new("sh");
    cmd.arg("-c").arg(cmd_str);
    cmd
}

fn local_iso_timestamp() -> String {
    let dt = time::OffsetDateTime::now_local().unwrap_or_else(|_| time::OffsetDateTime::now_utc());
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}",
        dt.year(),
        u8::from(dt.month()),
        dt.day(),
        dt.hour(),
        dt.minute(),
        dt.second()
    )
}

/// Run one agent command in `run_dir`, capturing stdout to `<log_dir>/<run_id>.jsonl`
/// and stderr to `<log_dir>/<run_id>.stderr`, and writing `<log_dir>/<run_id>.timing.json`.
pub fn run_one(
    cmd_str: &str,
    run_dir: &Path,
    log_dir: &Path,
    run_id: &str,
    timeout_s: f64,
) -> Result<Timing, BenchError> {
    fs::create_dir_all(log_dir).map_err(|source| BenchError::Io {
        path: log_dir.to_path_buf(),
        source,
    })?;

    let started_ts = local_iso_timestamp();
    let started = Instant::now();
    let mut timed_out = false;
    let jsonl_path = log_dir.join(format!("{run_id}.jsonl"));
    let stderr_path = log_dir.join(format!("{run_id}.stderr"));

    println!(
        "  start {run_id} (timeout {:.0}m, log: {})",
        timeout_s / 60.0,
        jsonl_path.display()
    );
    let _ = std::io::stdout().flush();

    let out_file = File::create(&jsonl_path).map_err(|source| BenchError::Io {
        path: jsonl_path.clone(),
        source,
    })?;
    let err_file = File::create(&stderr_path).map_err(|source| BenchError::Io {
        path: stderr_path.clone(),
        source,
    })?;

    let mut cmd = shell_command(cmd_str);
    cmd.current_dir(run_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::from(out_file))
        .stderr(Stdio::from(err_file));

    let mut child = cmd.spawn().map_err(|source| BenchError::Io {
        path: run_dir.to_path_buf(),
        source,
    })?;

    let timeout = Duration::from_secs_f64(timeout_s.max(0.0));
    let deadline = started + timeout;
    let code = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status.code().unwrap_or(-1),
            Ok(None) => {
                let now = Instant::now();
                if now >= deadline {
                    timed_out = true;
                    kill_process_tree(child.id());
                    let _ = child.kill();
                    let _ = child.wait();
                    break -1;
                }
                let rem = deadline.saturating_duration_since(now);
                std::thread::sleep(rem.min(Duration::from_millis(15)));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break -1;
            }
        }
    };

    let seconds = (started.elapsed().as_secs_f64() * 10.0).round() / 10.0;
    let timing = Timing {
        id: run_id.to_string(),
        started: started_ts,
        seconds,
        exit: code,
        timed_out,
    };

    let timing_path = log_dir.join(format!("{run_id}.timing.json"));
    let timing_json = serde_json::to_string_pretty(&timing).map_err(|source| BenchError::Json {
        path: timing_path.clone(),
        source,
    })?;
    fs::write(&timing_path, timing_json).map_err(|source| BenchError::Io {
        path: timing_path,
        source,
    })?;

    let to_suffix = if timed_out { " (timed out)" } else { "" };
    println!(
        "  done  {run_id}: {:.1} min, exit {code}{to_suffix}",
        timing.seconds / 60.0
    );
    let _ = std::io::stdout().flush();

    Ok(timing)
}

/// Run jobs in parallel using a bounded `std::thread::scope` pool.
/// Jobs that already have `<log_dir>/<id>.timing.json` are skipped.
pub fn run_all(
    jobs: &[RunJob],
    log_dir: &Path,
    parallel: usize,
) -> Result<Vec<Timing>, BenchError> {
    let todo: Vec<&RunJob> = jobs
        .iter()
        .filter(|j| !log_dir.join(format!("{}.timing.json", j.id)).is_file())
        .collect();
    if todo.is_empty() {
        return Ok(Vec::new());
    }

    let workers = parallel.max(1).min(todo.len());
    let next_idx = Mutex::new(0usize);
    let results: Mutex<Vec<(usize, Result<Timing, BenchError>)>> =
        Mutex::new(Vec::with_capacity(todo.len()));

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let idx = {
                        let mut guard = next_idx.lock().unwrap_or_else(|p| p.into_inner());
                        let i = *guard;
                        if i >= todo.len() {
                            return;
                        }
                        *guard += 1;
                        i
                    };
                    let job = todo[idx];
                    let res = run_one(&job.cmd, &job.run_dir, log_dir, &job.id, job.timeout_s);
                    let mut out = results.lock().unwrap_or_else(|p| p.into_inner());
                    out.push((idx, res));
                }
            });
        }
    });

    let mut collected = results.into_inner().unwrap_or_else(|p| p.into_inner());
    collected.sort_by_key(|(idx, _)| *idx);
    let mut timings = Vec::with_capacity(collected.len());
    for (_, res) in collected {
        timings.push(res?);
    }
    Ok(timings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugin::find_python;

    #[test]
    fn records_transcript_and_timing_and_skips_done_runs() {
        let Some(python) = find_python() else {
            return;
        };
        let tmp = std::env::temp_dir().join(format!("foundry_bench_runner_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let run_dir = tmp.join("runs").join("a");
        fs::create_dir_all(&run_dir).unwrap();
        let logs = tmp.join("logs");

        let cmd = format!(
            "\"{}\" -c \"import os; print(os.path.basename(os.getcwd()))\"",
            python.display()
        );
        let jobs = vec![RunJob {
            id: "a".into(),
            cmd,
            run_dir,
            timeout_s: 60.0,
        }];
        let got = run_all(&jobs, &logs, 2).unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].exit, 0);
        assert!(!got[0].timed_out);
        assert_eq!(
            fs::read_to_string(logs.join("a.jsonl")).unwrap().trim(),
            "a"
        );
        // Second call skips already timed run
        assert!(run_all(&jobs, &logs, 2).unwrap().is_empty());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn stops_run_at_timeout() {
        let Some(python) = find_python() else {
            return;
        };
        let tmp =
            std::env::temp_dir().join(format!("foundry_bench_runner_to_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let run_dir = tmp.join("runs").join("slow");
        fs::create_dir_all(&run_dir).unwrap();
        let logs = tmp.join("logs");

        let cmd = format!(
            "\"{}\" -c \"import time; time.sleep(30)\"",
            python.display()
        );
        let t = run_one(&cmd, &run_dir, &logs, "slow", 0.5).unwrap();
        assert!(t.timed_out);
        assert_eq!(t.exit, -1);
        assert!(t.seconds < 15.0);

        let _ = fs::remove_dir_all(&tmp);
    }
}
