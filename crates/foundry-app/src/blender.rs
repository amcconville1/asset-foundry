//! Blender discovery, atomic embedded script caching, and timeout-guarded execution,
//! matching `foundry/blender_run.py`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Read, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};
use thiserror::Error;

pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(300);

pub const EMBEDDED_SCRIPTS: &[(&str, &str)] = &[
    (
        "__init__.py",
        include_str!("../../../assets/blender_side/__init__.py"),
    ),
    (
        "job.py",
        include_str!("../../../assets/blender_side/job.py"),
    ),
    (
        "bake.py",
        include_str!("../../../assets/blender_side/bake.py"),
    ),
    (
        "rig_job.py",
        include_str!("../../../assets/blender_side/rig_job.py"),
    ),
    (
        "concept_rig_job.py",
        include_str!("../../../assets/blender_side/concept_rig_job.py"),
    ),
    (
        "anim_job.py",
        include_str!("../../../assets/blender_side/anim_job.py"),
    ),
    (
        "assemble_job.py",
        include_str!("../../../assets/blender_side/assemble_job.py"),
    ),
    (
        "bench_job.py",
        include_str!("../../../assets/blender_side/bench_job.py"),
    ),
];

#[derive(Debug, Error)]
pub enum BlenderError {
    #[error("Blender not found: set [foundry] blender in the profile, or $BLENDER")]
    Missing,
    #[error("unknown embedded Blender script {0:?}")]
    UnknownScript(String),
    #[error("failed to cache embedded Blender scripts: {0}")]
    Cache(#[from] io::Error),
    #[error("failed to execute Blender ({executable}): {source}")]
    Exec {
        executable: PathBuf,
        #[source]
        source: io::Error,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlenderOutput {
    pub status: i32,
    pub stdout: String,
    pub timed_out: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProcessOutput {
    pub status: i32,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub merged: String,
    pub timed_out: bool,
}

static CACHE_EXTRACT_LOCK: Mutex<()> = Mutex::new(());
static DEFAULT_BLENDER_CACHE: OnceLock<PathBuf> = OnceLock::new();
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Locate the Blender executable in priority order:
/// 1. `configured` (`[foundry].blender`)
/// 2. `$BLENDER`
/// 3. `PATH` (`blender` / `blender.exe`)
/// 4. Newest `C:/Program Files/Blender Foundation/Blender */blender.exe` sorted by numeric version.
pub fn find(configured: Option<&str>) -> Result<PathBuf, BlenderError> {
    let env_blender = std::env::var_os("BLENDER").map(PathBuf::from);
    let path_env = std::env::var_os("PATH");
    let program_files = Path::new("C:/Program Files/Blender Foundation");
    find_with_sources(
        configured,
        env_blender.as_deref(),
        path_env.as_deref(),
        program_files,
    )
}

fn find_with_sources(
    configured: Option<&str>,
    env_blender: Option<&Path>,
    path_env: Option<&std::ffi::OsStr>,
    blender_foundation_dir: &Path,
) -> Result<PathBuf, BlenderError> {
    if let Some(cfg) = configured
        && !cfg.trim().is_empty()
    {
        let p = PathBuf::from(cfg);
        if p.exists() {
            return Ok(p);
        }
    }
    if let Some(env_p) = env_blender
        && !env_p.as_os_str().is_empty()
        && env_p.exists()
    {
        return Ok(env_p.to_path_buf());
    }
    if let Some(path_val) = path_env {
        let candidates: &[&str] = if cfg!(windows) {
            &["blender.exe", "blender"]
        } else {
            &["blender"]
        };
        for dir in std::env::split_paths(path_val) {
            for bin in candidates {
                let candidate = dir.join(bin);
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
    }
    if let Some(newest) = newest_standard_windows_install(blender_foundation_dir) {
        return Ok(newest);
    }
    Err(BlenderError::Missing)
}

fn newest_standard_windows_install(foundation_dir: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(foundation_dir).ok()?;
    let mut installs: Vec<(Vec<u64>, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let dir = entry.path();
        if !dir.is_dir() {
            continue;
        }
        let Some(name) = dir.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !name.starts_with("Blender") {
            continue;
        }
        let exe = dir.join("blender.exe");
        if exe.is_file() {
            installs.push((version_key(name), exe));
        }
    }
    installs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    installs.pop().map(|(_, p)| p)
}

fn version_key(folder_name: &str) -> Vec<u64> {
    let trimmed = folder_name.trim_start_matches("Blender").trim();
    trimmed
        .split('.')
        .map(|part| part.parse::<u64>().unwrap_or(0))
        .collect()
}

pub(crate) fn default_cache_root() -> PathBuf {
    #[cfg(windows)]
    let base = std::env::var_os("LOCALAPPDATA")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);

    #[cfg(not(windows))]
    let base = std::env::var_os("XDG_CACHE_HOME")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|s| !s.is_empty())
                .map(|h| PathBuf::from(h).join(".cache"))
        })
        .unwrap_or_else(std::env::temp_dir);

    base.join("asset-foundry")
}

/// Atomically extract an embedded file bundle into `<cache_root>/<prefix>-<sha256_16>/`,
/// guarded by an in-process mutex, sibling temp directory, atomic rename, and `.ready` sentinel.
pub(crate) fn extract_cached_bundle(
    cache_root: &Path,
    prefix: &str,
    files: &[(&str, &str)],
) -> io::Result<PathBuf> {
    let mut sorted: BTreeMap<&str, &str> = BTreeMap::new();
    for &(name, body) in files {
        sorted.insert(name, body);
    }
    let mut hasher = Sha256::new();
    for (name, body) in &sorted {
        hasher.update(name.as_bytes());
        hasher.update([0u8]);
        hasher.update(body.as_bytes());
        hasher.update([0u8]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(16);
    for b in &digest[..8] {
        let _ = write!(hex, "{b:02x}");
    }

    let target = cache_root.join(format!("{prefix}-{hex}"));
    let ready = target.join(".ready");
    if ready.is_file() {
        return Ok(target);
    }

    let _guard = CACHE_EXTRACT_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if ready.is_file() {
        return Ok(target);
    }

    fs::create_dir_all(cache_root)?;
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_dir = cache_root.join(format!("{prefix}-{hex}.tmp-{pid}-{seq}"));
    if tmp_dir.exists() {
        let _ = fs::remove_dir_all(&tmp_dir);
    }
    fs::create_dir_all(&tmp_dir)?;

    for (name, body) in &sorted {
        let dest = tmp_dir.join(name);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&dest, body.as_bytes())?;
    }
    fs::write(tmp_dir.join(".ready"), b"ready\n")?;

    match fs::rename(&tmp_dir, &target) {
        Ok(()) => Ok(target),
        Err(err)
            if matches!(
                err.kind(),
                io::ErrorKind::AlreadyExists
                    | io::ErrorKind::PermissionDenied
                    | io::ErrorKind::DirectoryNotEmpty
            ) =>
        {
            // Another process may have won the race and already created `target`.
            for _ in 0..10 {
                if ready.is_file() {
                    let _ = fs::remove_dir_all(&tmp_dir);
                    return Ok(target);
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            if target.is_dir() {
                // Target exists without `.ready` (e.g. interrupted prior run): populate directly.
                for (name, body) in &sorted {
                    let dest = target.join(name);
                    if let Some(parent) = dest.parent() {
                        fs::create_dir_all(parent)?;
                    }
                    fs::write(&dest, body.as_bytes())?;
                }
                fs::write(&ready, b"ready\n")?;
                let _ = fs::remove_dir_all(&tmp_dir);
                return Ok(target);
            }
            let _ = fs::remove_dir_all(&tmp_dir);
            Err(err)
        }
        Err(err) => {
            let _ = fs::remove_dir_all(&tmp_dir);
            Err(err)
        }
    }
}

/// Ensure all 8 embedded `blender_side/*.py` scripts are extracted in the default cache dir.
pub fn ensure_scripts_cached() -> Result<PathBuf, BlenderError> {
    if let Some(dir) = DEFAULT_BLENDER_CACHE.get()
        && dir.join(".ready").is_file()
    {
        return Ok(dir.clone());
    }
    let root = default_cache_root();
    let dir = extract_cached_bundle(&root, "blender_side", EMBEDDED_SCRIPTS)?;
    let _ = DEFAULT_BLENDER_CACHE.set(dir.clone());
    Ok(dir)
}

/// Extract embedded `blender_side/*.py` scripts into a caller-specified cache root.
pub fn ensure_scripts_cached_in(cache_root: &Path) -> Result<PathBuf, BlenderError> {
    Ok(extract_cached_bundle(
        cache_root,
        "blender_side",
        EMBEDDED_SCRIPTS,
    )?)
}

/// Return the path to a specific embedded script inside the default cache dir.
pub fn cached_script_path(script_name: &str) -> Result<PathBuf, BlenderError> {
    if !EMBEDDED_SCRIPTS
        .iter()
        .any(|(name, _)| *name == script_name)
    {
        return Err(BlenderError::UnknownScript(script_name.to_string()));
    }
    let dir = ensure_scripts_cached()?;
    Ok(dir.join(script_name))
}

/// Run Blender headless with an explicit script path and CLI arguments after `--`.
pub fn run(
    blender: &Path,
    script: &Path,
    args: &[&str],
    timeout: Duration,
) -> Result<BlenderOutput, BlenderError> {
    let mut cmd = Command::new(blender);
    cmd.arg("--background")
        .arg("--factory-startup")
        .arg("--python")
        .arg(script)
        .arg("--")
        .args(args);

    let out =
        run_process_with_timeout(&mut cmd, None, timeout).map_err(|source| BlenderError::Exec {
            executable: blender.to_path_buf(),
            source,
        })?;
    let stdout = if out.timed_out {
        format!(
            "{}\n[foundry] killed after {:.0} s",
            out.merged,
            timeout.as_secs_f64()
        )
    } else {
        out.merged
    };
    Ok(BlenderOutput {
        status: out.status,
        stdout,
        timed_out: out.timed_out,
    })
}

/// Materialize the embedded `blender_side/` cache and execute `script_name`.
pub fn run_embedded(
    blender: &Path,
    script_name: &str,
    args: &[&str],
    timeout: Duration,
) -> Result<BlenderOutput, BlenderError> {
    let script = cached_script_path(script_name)?;
    run(blender, &script, args, timeout)
}

/// Execute `blender_side/job.py` on `job_path`.
pub fn run_job(
    blender: &Path,
    job_path: &Path,
    timeout: Duration,
) -> Result<BlenderOutput, BlenderError> {
    let job_str = job_path.to_string_lossy();
    run_embedded(blender, "job.py", &[&job_str], timeout)
}

/// Query `blender --version` first line.
pub fn version(blender: &Path) -> Result<String, BlenderError> {
    let mut cmd = Command::new(blender);
    cmd.arg("--version");
    let out =
        run_process_with_timeout(&mut cmd, None, Duration::from_secs(30)).map_err(|source| {
            BlenderError::Exec {
                executable: blender.to_path_buf(),
                source,
            }
        })?;
    let line = out
        .merged
        .lines()
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown");
    Ok(line.to_string())
}

pub(crate) fn kill_process_tree(pid: u32) {
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill")
            .args(["/F", "/T", "/PID", &pid.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(unix)]
    {
        let _ = Command::new("kill")
            .args(["-KILL", &format!("-{pid}")])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = pid;
    }
}

/// Spawn `cmd`, optionally write `stdin_bytes`, capture stdout/stderr without pipe deadlock,
/// and kill only the child process tree if `timeout` elapses.
pub(crate) fn run_process_with_timeout(
    cmd: &mut Command,
    stdin_bytes: Option<&[u8]>,
    timeout: Duration,
) -> io::Result<ProcessOutput> {
    cmd.stdin(if stdin_bytes.is_some() {
        Stdio::piped()
    } else {
        Stdio::null()
    })
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }

    let mut child = cmd.spawn()?;
    if let Some(bytes) = stdin_bytes
        && let Some(mut stdin) = child.stdin.take()
    {
        let _ = stdin.write_all(bytes);
        // Drop `stdin` immediately so the child sees EOF.
    }

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    let merged_buf = Mutex::new(Vec::<u8>::new());
    let mut stdout_buf = Vec::new();
    let mut stderr_buf = Vec::new();
    let mut timed_out = false;
    let mut exit_status: Option<i32> = None;

    std::thread::scope(|scope| {
        let h_out = scope.spawn(|| -> Vec<u8> {
            let mut local = Vec::new();
            if let Some(mut r) = stdout_pipe {
                let mut chunk = [0u8; 4096];
                while let Ok(n) = r.read(&mut chunk) {
                    if n == 0 {
                        break;
                    }
                    local.extend_from_slice(&chunk[..n]);
                    if let Ok(mut guard) = merged_buf.lock() {
                        guard.extend_from_slice(&chunk[..n]);
                    }
                }
            }
            local
        });
        let h_err = scope.spawn(|| -> Vec<u8> {
            let mut local = Vec::new();
            if let Some(mut r) = stderr_pipe {
                let mut chunk = [0u8; 4096];
                while let Ok(n) = r.read(&mut chunk) {
                    if n == 0 {
                        break;
                    }
                    local.extend_from_slice(&chunk[..n]);
                    if let Ok(mut guard) = merged_buf.lock() {
                        guard.extend_from_slice(&chunk[..n]);
                    }
                }
            }
            local
        });

        let deadline = Instant::now() + timeout;
        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    exit_status = Some(status.code().unwrap_or(-1));
                    break;
                }
                Ok(None) => {
                    let now = Instant::now();
                    if now >= deadline {
                        timed_out = true;
                        let pid = child.id();
                        kill_process_tree(pid);
                        let _ = child.kill();
                        let _ = child.wait();
                        exit_status = Some(-1);
                        break;
                    }
                    let rem = deadline.saturating_duration_since(now);
                    std::thread::sleep(rem.min(Duration::from_millis(15)));
                }
                Err(_) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    exit_status = Some(-1);
                    break;
                }
            }
        }

        stdout_buf = h_out.join().unwrap_or_default();
        stderr_buf = h_err.join().unwrap_or_default();
    });

    let merged_bytes = merged_buf.into_inner().unwrap_or_default();
    let merged = String::from_utf8_lossy(&merged_bytes).into_owned();

    Ok(ProcessOutput {
        status: exit_status.unwrap_or(-1),
        stdout: stdout_buf,
        stderr: stderr_buf,
        merged,
        timed_out,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovery_priority_and_windows_version_sort() {
        let tmp = std::env::temp_dir().join(format!("foundry_blender_disc_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let cfg_bin = tmp.join("cfg_blender.exe");
        let env_bin = tmp.join("env_blender.exe");
        let path_dir = tmp.join("path_bin");
        let path_bin = path_dir.join(if cfg!(windows) {
            "blender.exe"
        } else {
            "blender"
        });
        let bf = tmp.join("Blender Foundation");
        let v4 = bf.join("Blender 4.2").join("blender.exe");
        let v5 = bf.join("Blender 5.10").join("blender.exe");
        let v5_1 = bf.join("Blender 5.2").join("blender.exe");

        for p in [&cfg_bin, &env_bin, &path_bin, &v4, &v5, &v5_1] {
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, b"stub").unwrap();
        }

        // 1. Configured wins over all
        assert_eq!(
            find_with_sources(
                Some(cfg_bin.to_str().unwrap()),
                Some(&env_bin),
                Some(path_dir.as_os_str()),
                &bf
            )
            .unwrap(),
            cfg_bin
        );

        // 2. $BLENDER wins over PATH and standard install
        assert_eq!(
            find_with_sources(None, Some(&env_bin), Some(path_dir.as_os_str()), &bf).unwrap(),
            env_bin
        );

        // 3. PATH wins over standard install
        assert_eq!(
            find_with_sources(None, None, Some(path_dir.as_os_str()), &bf).unwrap(),
            path_bin
        );

        // 4. Standard Windows install sorts numerically (5.10 > 5.2 > 4.2)
        assert_eq!(find_with_sources(None, None, None, &bf).unwrap(), v5);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn concurrent_cache_extraction_is_thread_safe_and_complete() {
        let cache_root =
            std::env::temp_dir().join(format!("foundry_blender_cache_{}", std::process::id()));
        let _ = fs::remove_dir_all(&cache_root);

        let results: Vec<PathBuf> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8)
                .map(|_| scope.spawn(|| ensure_scripts_cached_in(&cache_root).unwrap()))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let first = &results[0];
        for r in &results {
            assert_eq!(r, first);
            assert!(r.join(".ready").is_file());
        }
        for (name, _) in EMBEDDED_SCRIPTS {
            assert!(first.join(name).is_file(), "missing extracted {name}");
        }

        let _ = fs::remove_dir_all(&cache_root);
    }

    #[test]
    fn timeout_kills_child_process_cleanly() {
        #[cfg(windows)]
        let mut cmd = {
            let mut c = Command::new("cmd");
            c.args(["/C", "ping -n 10 127.0.0.1 >NUL"]);
            c
        };
        #[cfg(not(windows))]
        let mut cmd = {
            let mut c = Command::new("sh");
            c.args(["-c", "sleep 10"]);
            c
        };

        let started = Instant::now();
        let out = run_process_with_timeout(&mut cmd, None, Duration::from_millis(150)).unwrap();
        assert!(out.timed_out);
        assert_eq!(out.status, -1);
        assert!(started.elapsed() < Duration::from_secs(5));
    }
}
