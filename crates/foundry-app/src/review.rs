//! Localhost-only HTTP review server (`127.0.0.1`), matching `foundry/review/server.py`.
//!
//! Routes:
//! - `GET  /`                                   review UI HTML
//! - `GET  /static/<path>`                      embedded UI & vendored three.js assets
//! - `GET  /api/direct`                         direct-folder preview metadata
//! - `GET  /direct/<path>`                      files inside `direct_dir`
//! - `GET  /api/collections`                    collection summaries
//! - `GET  /api/config`                         reviewer, views, and region tints
//! - `GET  /api/collection/<name>`              `catalog.view(name)`
//! - `GET  /files/<name>/<round-n>/<id>/<file>` variant sheet, renders, model
//! - `POST /api/verdict`                        save reviewer verdict & marks
//! - `POST /api/round-note`                     save reviewer round note
//! - `POST /api/reviewed`                       mark round reviewed & run `hooks.reviewed`

use std::collections::BTreeMap;
use std::fs;
use std::io::{Cursor, Read};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use serde_json::{Map, Value, json};
use thiserror::Error;
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

use crate::catalog::{Catalog, CatalogError};
use crate::profile::Profile;
use crate::rounds;

pub const DEFAULT_PORT: u16 = 8766;
pub const SERVED_EXTENSIONS: &[&str] = &[".png", ".glb", ".json", ".jpg", ".webp"];
const REVIEW_WORKERS: usize = 8;
const MAX_POST_BODY_BYTES: usize = 16 * 1024 * 1024;

const STATIC_ASSETS: &[(&str, &[u8], &str)] = &[
    (
        "index.html",
        include_bytes!("../../../assets/review_static/index.html"),
        "text/html; charset=utf-8",
    ),
    (
        "review.js",
        include_bytes!("../../../assets/review_static/review.js"),
        "text/javascript; charset=utf-8",
    ),
    (
        "vendor/LICENSE-three.txt",
        include_bytes!("../../../assets/review_static/vendor/LICENSE-three.txt"),
        "text/plain; charset=utf-8",
    ),
    (
        "vendor/README.txt",
        include_bytes!("../../../assets/review_static/vendor/README.txt"),
        "text/plain; charset=utf-8",
    ),
    (
        "vendor/three.module.min.js",
        include_bytes!("../../../assets/review_static/vendor/three.module.min.js"),
        "text/javascript; charset=utf-8",
    ),
    (
        "vendor/controls/OrbitControls.js",
        include_bytes!("../../../assets/review_static/vendor/controls/OrbitControls.js"),
        "text/javascript; charset=utf-8",
    ),
    (
        "vendor/loaders/GLTFLoader.js",
        include_bytes!("../../../assets/review_static/vendor/loaders/GLTFLoader.js"),
        "text/javascript; charset=utf-8",
    ),
    (
        "vendor/utils/BufferGeometryUtils.js",
        include_bytes!("../../../assets/review_static/vendor/utils/BufferGeometryUtils.js"),
        "text/javascript; charset=utf-8",
    ),
];

#[derive(Debug, Error)]
pub enum ReviewError {
    #[error("failed to bind review server on {addr}: {message}")]
    Bind { addr: String, message: String },
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error(transparent)]
    Catalog(#[from] CatalogError),
}

struct ReviewState {
    cat: Catalog,
    profile: Profile,
    default_reviewer: String,
    direct_dir: Option<PathBuf>,
    write_lock: Mutex<()>,
}

/// Localhost HTTP server handle wrapping `tiny_http::Server`.
pub struct ReviewServer {
    server: Arc<Server>,
    state: Arc<ReviewState>,
    shutdown: Arc<AtomicBool>,
    port: u16,
}

/// Bind the review server strictly to `127.0.0.1:<port>`.
pub fn serve(
    cat: Catalog,
    profile: Profile,
    port: u16,
    reviewer: &str,
    direct_dir: Option<PathBuf>,
) -> Result<ReviewServer, ReviewError> {
    let addr = format!("127.0.0.1:{port}");
    let server = Server::http(&addr).map_err(|e| ReviewError::Bind {
        addr: addr.clone(),
        message: e.to_string(),
    })?;
    let bound_port = server
        .server_addr()
        .to_ip()
        .map(|a| a.port())
        .unwrap_or(port);

    Ok(ReviewServer {
        server: Arc::new(server),
        state: Arc::new(ReviewState {
            cat,
            profile,
            default_reviewer: reviewer.to_string(),
            direct_dir,
            write_lock: Mutex::new(()),
        }),
        shutdown: Arc::new(AtomicBool::new(false)),
        port: bound_port,
    })
}

impl ReviewServer {
    /// Port the server is listening on (useful when bound to ephemeral port `0`).
    pub fn port(&self) -> u16 {
        self.port
    }

    /// Bound socket address string (`127.0.0.1:<port>`).
    pub fn addr(&self) -> String {
        format!("127.0.0.1:{}", self.port)
    }

    /// Base HTTP URL (`http://127.0.0.1:<port>`).
    pub fn url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    /// Run a multi-threaded request worker pool synchronously until `shutdown()` is called.
    pub fn serve_forever(&self) {
        run_worker_pool(&self.server, &self.state, &self.shutdown);
    }

    /// Spawn a background worker pool serving requests concurrently until `shutdown()` is called.
    pub fn start_background(&self) -> JoinHandle<()> {
        let server = Arc::clone(&self.server);
        let state = Arc::clone(&self.state);
        let shutdown = Arc::clone(&self.shutdown);
        std::thread::spawn(move || {
            run_worker_pool(&server, &state, &shutdown);
        })
    }

    /// Signal the server loop to exit and wake all worker threads blocked in `recv()`.
    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::Release);
        for _ in 0..REVIEW_WORKERS {
            self.server.unblock();
        }
    }
}

fn run_worker_pool(server: &Arc<Server>, state: &Arc<ReviewState>, shutdown: &Arc<AtomicBool>) {
    std::thread::scope(|scope| {
        for _ in 0..REVIEW_WORKERS {
            scope.spawn(|| {
                while !shutdown.load(Ordering::Acquire) {
                    match server.recv() {
                        Ok(req) => {
                            if shutdown.load(Ordering::Acquire) {
                                break;
                            }
                            handle_request(req, state);
                        }
                        Err(_) => break,
                    }
                }
            });
        }
    });
}

impl Drop for ReviewServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn handle_request(req: Request, state: &ReviewState) {
    let raw_url = req.url().to_string();
    let raw_path = raw_url.split('?').next().unwrap_or(&raw_url);
    let path = percent_decode(raw_path);

    match req.method() {
        Method::Get => handle_get(req, &path, state),
        Method::Post => handle_post_req(req, &path, state),
        _ => respond_error(req, StatusCode(404), "no such page"),
    }
}

fn handle_get(req: Request, path: &str, state: &ReviewState) {
    if path == "/" {
        return serve_static(req, "index.html");
    }
    if let Some(rel) = path.strip_prefix("/static/") {
        return serve_static(req, rel);
    }
    if path == "/api/direct" {
        return respond_json(req, &direct_info(state.direct_dir.as_deref()));
    }
    if let Some(rel) = path.strip_prefix("/direct/")
        && let Some(ddir) = state.direct_dir.as_deref()
    {
        return serve_guarded_file(req, ddir, rel);
    }
    if path == "/api/collections" {
        return match collections(&state.cat) {
            Ok(data) => respond_json(req, &data),
            Err(e) => respond_error(req, StatusCode(404), &e.to_string()),
        };
    }
    if path == "/api/config" {
        let cfg = json!({
            "reviewer": state.default_reviewer,
            "views": state.profile.views,
            "tints": tints(&state.profile),
        });
        return respond_json(req, &cfg);
    }
    if let Some(name) = path.strip_prefix("/api/collection/") {
        return match state.cat.view(name) {
            Ok(data) => respond_json(req, &data),
            Err(e) => respond_error(req, StatusCode(404), &e.to_string()),
        };
    }
    if let Some(rel) = path.strip_prefix("/files/") {
        return serve_guarded_file(req, &state.cat.root, rel);
    }
    respond_error(req, StatusCode(404), "no such page");
}

fn dispatch_post(
    req: &mut Request,
    path: &str,
    state: &ReviewState,
) -> Result<Value, (StatusCode, String)> {
    let mut raw_body = Vec::new();
    req.as_reader()
        .take((MAX_POST_BODY_BYTES as u64) + 1)
        .read_to_end(&mut raw_body)
        .map_err(|e| (StatusCode(400), format!("failed to read request body: {e}")))?;
    if raw_body.len() > MAX_POST_BODY_BYTES {
        return Err((
            StatusCode(413),
            format!("request body exceeds {MAX_POST_BODY_BYTES} byte limit"),
        ));
    }
    let body: Value = if raw_body.is_empty() {
        json!({})
    } else {
        serde_json::from_slice(&raw_body)
            .map_err(|e| (StatusCode(400), format!("invalid JSON: {e}")))?
    };

    let guard = state
        .write_lock
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());

    match path {
        "/api/verdict" => {
            let collection = req_str(&body, "collection")?;
            let variant = req_str(&body, "variant")?;
            let by = body
                .get("by")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or(&state.default_reviewer);
            let verdict = match body.get("verdict") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => Some(s.as_str()),
                Some(other) => {
                    return Err((StatusCode(400), format!("invalid verdict: {other}")));
                }
            };
            let comment = body.get("comment").and_then(Value::as_str).unwrap_or("");
            let marks = match body.get("marks") {
                None | Some(Value::Null) => &[][..],
                Some(Value::Array(arr)) => arr.as_slice(),
                Some(_) => {
                    return Err((StatusCode(400), "'marks' must be a list".to_string()));
                }
            };
            state
                .cat
                .set_verdict(collection, variant, by, verdict, comment, marks)
                .map_err(|e| (StatusCode(400), e.to_string()))
        }
        "/api/round-note" => {
            let collection = req_str(&body, "collection")?;
            let round = req_round(&body, "round")?;
            let by = body
                .get("by")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or(&state.default_reviewer);
            let note = body.get("note").and_then(Value::as_str).unwrap_or("");
            state
                .cat
                .set_round_note(collection, round, by, note)
                .map_err(|e| (StatusCode(400), e.to_string()))
        }
        "/api/reviewed" => {
            let collection = req_str(&body, "collection")?;
            let round = req_round(&body, "round")?;
            let mut out = state
                .cat
                .mark_reviewed(collection, round)
                .map_err(|e| (StatusCode(400), e.to_string()))?;
            drop(guard);
            let hook = rounds::notify(&state.profile, "reviewed", collection, round);
            if let Some(obj) = out.as_object_mut() {
                obj.insert("hook".to_string(), json!(hook));
            }
            Ok(out)
        }
        _ => Err((StatusCode(404), "no such action".to_string())),
    }
}

fn req_str<'a>(body: &'a Value, key: &str) -> Result<&'a str, (StatusCode, String)> {
    body.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| (StatusCode(400), format!("missing key {key:?}")))
}

fn req_round(body: &Value, key: &str) -> Result<u32, (StatusCode, String)> {
    let val = body
        .get(key)
        .ok_or_else(|| (StatusCode(400), format!("missing key {key:?}")))?;
    if let Some(u) = val.as_u64() {
        return u32::try_from(u).map_err(|_| (StatusCode(400), format!("invalid round {u}")));
    }
    if let Some(s) = val.as_str()
        && let Ok(u) = s.trim().parse::<u32>()
    {
        return Ok(u);
    }
    Err((StatusCode(400), format!("invalid round {val}")))
}

fn serve_static(req: Request, rel: &str) {
    let normalized = match normalize_static_rel(rel) {
        Ok(p) => p,
        Err(msg) => return respond_error(req, StatusCode(403), msg),
    };
    if let Some((_, bytes, content_type)) = STATIC_ASSETS
        .iter()
        .find(|(name, _, _)| *name == normalized)
    {
        respond_static_bytes(req, StatusCode(200), bytes, content_type, "no-cache");
    } else {
        let fname = normalized.rsplit('/').next().unwrap_or(&normalized);
        respond_error(req, StatusCode(404), &format!("missing {fname}"));
    }
}

fn normalize_static_rel(rel: &str) -> Result<String, &'static str> {
    if rel.starts_with('/') || rel.starts_with('\\') {
        return Err("outside the served folder");
    }
    let p = Path::new(rel);
    if p.is_absolute() {
        return Err("outside the served folder");
    }
    let mut stack: Vec<&str> = Vec::new();
    for seg in rel.split(['/', '\\']) {
        match seg {
            "" | "." => {}
            ".." => {
                if stack.pop().is_none() {
                    return Err("outside the served folder");
                }
                // Even if `..` stayed inside static (e.g. `vendor/../review.js`), Python's
                // `_inside(STATIC, "../server.py")` rejects climbing out; reject any `..` that
                // escapes root, and check canonical semantics:
            }
            s => {
                if s.contains(':') {
                    return Err("outside the served folder");
                }
                stack.push(s);
            }
        }
    }
    Ok(stack.join("/"))
}

fn serve_guarded_file(req: Request, root: &Path, rel: &str) {
    let target = match inside(root, rel) {
        Ok(p) => p,
        Err(msg) => return respond_error(req, StatusCode(403), &msg),
    };
    if !has_allowed_extension(&target) {
        return respond_error(req, StatusCode(403), "not a served file type");
    }
    if !target.is_file() {
        let name = target
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("file");
        return respond_error(req, StatusCode(404), &format!("missing {name}"));
    }
    match fs::File::open(&target) {
        Ok(file) => {
            let ct = mime_type(&target);
            let mut resp = Response::from_file(file).with_status_code(StatusCode(200));
            if let Ok(h) = Header::from_bytes("Content-Type", ct) {
                resp = resp.with_header(h);
            }
            if let Ok(h) = Header::from_bytes("Cache-Control", "no-cache") {
                resp = resp.with_header(h);
            }
            let _ = req.respond(resp);
        }
        Err(e) => respond_error(req, StatusCode(404), &e.to_string()),
    }
}

/// Resolve `rel` under `root`, refusing anything that climbs out or escapes via symlinks.
pub fn inside(root: &Path, rel: &str) -> Result<PathBuf, String> {
    if rel.starts_with('/') || rel.starts_with('\\') {
        return Err("outside the served folder".to_string());
    }
    let rel_path = Path::new(rel);
    if rel_path.is_absolute() {
        return Err("outside the served folder".to_string());
    }

    let mut rel_parts: Vec<std::ffi::OsString> = Vec::new();
    for comp in rel_path.components() {
        match comp {
            Component::Prefix(_) | Component::RootDir => {
                return Err("outside the served folder".to_string());
            }
            Component::CurDir => {}
            Component::ParentDir => {
                if rel_parts.pop().is_none() {
                    return Err("outside the served folder".to_string());
                }
            }
            Component::Normal(seg) => {
                if seg.to_string_lossy().contains(':') {
                    return Err("outside the served folder".to_string());
                }
                rel_parts.push(seg.to_os_string());
            }
        }
    }

    let root_canon = canonicalize_best_effort(root);
    let mut candidate = root.to_path_buf();
    for seg in &rel_parts {
        candidate.push(seg);
    }
    let target_canon = canonicalize_best_effort(&candidate);

    if !target_canon.starts_with(&root_canon) {
        return Err("outside the served folder".to_string());
    }

    Ok(target_canon)
}

fn canonicalize_best_effort(path: &Path) -> PathBuf {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    let lexical = normalize_lexical(&abs);
    if let Ok(canon) = fs::canonicalize(&lexical) {
        return strip_windows_verbatim(canon);
    }

    let mut existing = lexical.clone();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    while !existing.exists() {
        if let Some(name) = existing.file_name() {
            tail.push(name.to_os_string());
            if !existing.pop() {
                break;
            }
        } else {
            break;
        }
    }
    let mut base = if existing.exists() {
        fs::canonicalize(&existing)
            .map(strip_windows_verbatim)
            .unwrap_or(existing)
    } else {
        lexical
    };
    for seg in tail.into_iter().rev() {
        base.push(seg);
    }
    base
}

fn normalize_lexical(path: &Path) -> PathBuf {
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

fn has_allowed_extension(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    let dotted = format!(".{}", ext.to_ascii_lowercase());
    SERVED_EXTENSIONS.contains(&dotted.as_str())
}

fn mime_type(path: &Path) -> &'static str {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    match ext.as_deref() {
        Some("html" | "htm") => "text/html; charset=utf-8",
        Some("js") => "text/javascript; charset=utf-8",
        Some("txt") => "text/plain; charset=utf-8",
        Some("json") => "application/json",
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("glb") => "model/gltf-binary",
        _ => "application/octet-stream",
    }
}

fn collections(cat: &Catalog) -> Result<Value, CatalogError> {
    let mut out = Vec::new();
    for name in cat.names()? {
        let col = cat.collection(&name)?;
        let round_nums = cat.rounds(&name)?;
        let mut rs = Vec::with_capacity(round_nums.len());
        for n in round_nums {
            rs.push(cat.round(&name, n)?);
        }
        let waiting = rs
            .iter()
            .filter(|r| r.get("status").and_then(Value::as_str) == Some("ready"))
            .count();
        let last_status = rs
            .last()
            .and_then(|r| r.get("status").cloned())
            .unwrap_or(Value::Null);
        let mut obj = col.as_object().cloned().unwrap_or_else(Map::new);
        obj.insert("rounds".to_string(), json!(rs.len()));
        obj.insert("waiting".to_string(), json!(waiting));
        obj.insert("last_status".to_string(), last_status);
        out.push(Value::Object(obj));
    }
    Ok(Value::Array(out))
}

fn tints(profile: &Profile) -> BTreeMap<String, BTreeMap<String, [f64; 3]>> {
    let mut out = BTreeMap::new();
    for fam in profile.families.keys() {
        out.insert(fam.clone(), profile.family(fam).region_tints);
    }
    out.insert(
        "_default".to_string(),
        profile.family("_default").region_tints,
    );
    out
}

fn direct_info(direct_dir: Option<&Path>) -> Value {
    let Some(dir) = direct_dir else {
        return json!({"active": false});
    };
    if !dir.is_dir() {
        return json!({"active": false});
    }
    let glb = [
        "preview.glb",
        "animations.glb",
        "rig.glb",
        "model.glb",
        "parts.glb",
    ]
    .into_iter()
    .find(|n| dir.join(n).is_file());
    let sheet = ["anim_sheet.png", "sheet.png"]
        .into_iter()
        .find(|n| dir.join(n).is_file());
    let report_p = ["anim_report.json", "rig_report.json", "report.json"]
        .into_iter()
        .map(|n| dir.join(n))
        .find(|p| p.is_file());
    let report: Value = report_p
        .and_then(|p| fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| json!({}));

    let default_name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();
    let name = report
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or(default_name);

    json!({
        "active": true,
        "name": name,
        "glb": glb.map(|g| format!("/direct/{g}")),
        "sheet": sheet.map(|s| format!("/direct/{s}")),
        "report": report,
    })
}

fn respond_json(req: Request, data: &Value) {
    let raw = serde_json::to_vec(data).unwrap_or_else(|_| b"{}".to_vec());
    respond_owned_bytes(req, StatusCode(200), raw, "application/json", "no-store");
}

fn respond_error(req: Request, status: StatusCode, message: &str) {
    let raw = serde_json::to_vec(&json!({"error": message})).unwrap_or_else(|_| b"{}".to_vec());
    let mut resp = Response::from_data(raw).with_status_code(status);
    if let Ok(h) = Header::from_bytes("Content-Type", "application/json") {
        resp = resp.with_header(h);
    }
    let _ = req.respond(resp);
}

fn respond_owned_bytes(
    req: Request,
    status: StatusCode,
    bytes: Vec<u8>,
    content_type: &str,
    cache_control: &str,
) {
    let mut resp = Response::from_data(bytes).with_status_code(status);
    if let Ok(h) = Header::from_bytes("Content-Type", content_type) {
        resp = resp.with_header(h);
    }
    if let Ok(h) = Header::from_bytes("Cache-Control", cache_control) {
        resp = resp.with_header(h);
    }
    let _ = req.respond(resp);
}

fn respond_static_bytes(
    req: Request,
    status: StatusCode,
    bytes: &'static [u8],
    content_type: &str,
    cache_control: &str,
) {
    let mut headers = Vec::with_capacity(2);
    if let Ok(h) = Header::from_bytes("Content-Type", content_type) {
        headers.push(h);
    }
    if let Ok(h) = Header::from_bytes("Cache-Control", cache_control) {
        headers.push(h);
    }
    let resp = Response::new(status, headers, Cursor::new(bytes), Some(bytes.len()), None);
    let _ = req.respond(resp);
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

// Fix handle_post call by using dispatch_post directly inside handle_request:
fn handle_post_req(mut req: Request, path: &str, state: &ReviewState) {
    match dispatch_post(&mut req, path, state) {
        Ok(out) => respond_json(req, &out),
        Err((status, msg)) => respond_error(req, status, &msg),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog;
    use crate::plugin::find_python;
    use std::io::{BufRead, BufReader, Read, Write as _};
    use std::net::TcpStream;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn temp_dir(tag: &str) -> PathBuf {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("foundry_review_{tag}_{}_{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    struct HttpResp {
        status: u16,
        headers: BTreeMap<String, String>,
        body: Vec<u8>,
    }

    fn http_request(addr: &str, method: &str, path: &str, body: Option<&[u8]>) -> HttpResp {
        let mut stream = TcpStream::connect(addr).expect("connect to review server");
        let payload = body.unwrap_or(&[]);
        let mut req_txt =
            format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n");
        if body.is_some() {
            req_txt.push_str(&format!(
                "Content-Type: application/json\r\nContent-Length: {}\r\n",
                payload.len()
            ));
        }
        req_txt.push_str("\r\n");
        stream.write_all(req_txt.as_bytes()).unwrap();
        if !payload.is_empty() {
            stream.write_all(payload).unwrap();
        }
        stream.flush().unwrap();

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        reader.read_line(&mut status_line).unwrap();
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .expect("valid HTTP status line");

        let mut headers = BTreeMap::new();
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() {
                break;
            }
            if let Some((k, v)) = trimmed.split_once(':') {
                headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
            }
        }

        let mut body_out = Vec::new();
        if let Some(len_str) = headers.get("content-length")
            && let Ok(len) = len_str.parse::<usize>()
        {
            body_out.resize(len, 0);
            reader.read_exact(&mut body_out).unwrap();
        } else {
            reader.read_to_end(&mut body_out).unwrap();
        }

        HttpResp {
            status,
            headers,
            body: body_out,
        }
    }

    fn get(addr: &str, path: &str) -> HttpResp {
        http_request(addr, "GET", path, None)
    }

    fn post_json(addr: &str, path: &str, val: &Value) -> HttpResp {
        let bytes = serde_json::to_vec(val).unwrap();
        http_request(addr, "POST", path, Some(&bytes))
    }

    fn setup_catalog_and_round(root: &Path) -> (Catalog, Profile) {
        let mut prof = Profile::default_in(root);
        prof.catalog = root.join("catalog");
        let cat = Catalog::new(&prof.catalog);
        cat.create("swords", "weapon", "heavy swords").unwrap();
        let recipes = ["a", "b", "c"].map(|n| {
            json!({
                "family": "weapon",
                "name": n,
                "brief": format!("take {n}"),
                "parts": [{"id": "b", "part": "block"}],
            })
        });
        let r = cat.new_round("swords", "first takes", &recipes).unwrap();
        for vid in r["variants"].as_array().unwrap() {
            let v = vid.as_str().unwrap();
            let vdir = cat.variant_dir("swords", v).unwrap();
            catalog::write_json(
                &vdir.join("report.json"),
                &json!({
                    "ok": true,
                    "stats": {"tris": 12, "size": [0.5, 0.5, 0.5]},
                    "rules": [{"rule": "tri_budget", "ok": true}],
                }),
            )
            .unwrap();
            fs::write(vdir.join("sheet.png"), b"\x89PNG fake").unwrap();
            fs::write(vdir.join("recipe.py"), b"print('not served')").unwrap();
        }
        cat.submit("swords", 1).unwrap();
        (cat, prof)
    }

    #[test]
    fn default_port_is_8766_and_binds_localhost() {
        assert_eq!(DEFAULT_PORT, 8766);
        let dir = temp_dir("bind");
        let (cat, prof) = setup_catalog_and_round(&dir);
        let srv = serve(cat, prof, 0, "ana", None).unwrap();
        assert!(srv.addr().starts_with("127.0.0.1:"));
        assert_ne!(srv.port(), 0);
        drop(srv);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn all_eleven_routes_security_guards_and_posts_work_over_live_http() {
        let dir = temp_dir("http");
        let (cat, mut prof) = setup_catalog_and_round(&dir);
        if let Some(python) = find_python() {
            prof.hooks.insert(
                "reviewed".to_string(),
                format!(
                    "\"{}\" -c \"import sys; print('reviewed:' + sys.argv[1] + ':' + sys.argv[2])\" {{collection}} {{round}}",
                    python.display()
                ),
            );
        }

        let direct_dir = dir.join("direct_preview");
        fs::create_dir_all(&direct_dir).unwrap();
        fs::write(direct_dir.join("animations.glb"), b"glTF-direct").unwrap();
        fs::write(direct_dir.join("anim_sheet.png"), b"\x89PNG direct").unwrap();
        fs::write(direct_dir.join("script.py"), b"print('blocked')").unwrap();
        catalog::write_json(
            &direct_dir.join("anim_report.json"),
            &json!({"name": "hero_moves", "clips": [{"name": "Walk"}]}),
        )
        .unwrap();

        let srv = serve(cat.clone(), prof, 0, "ana", Some(direct_dir)).unwrap();
        let addr = srv.addr();
        let handle = srv.start_background();

        // 1. GET /
        let r_root = get(&addr, "/");
        assert_eq!(r_root.status, 200);
        let html = String::from_utf8_lossy(&r_root.body);
        assert!(html.contains("Foundry review"));
        assert!(html.contains("id=\"btnturn\""));
        assert!(html.contains("id=\"btnwire\""));

        // 2. GET /static/<path> (including .js, NOT restricted by SERVED_EXTENSIONS!)
        let r_js = get(&addr, "/static/review.js");
        assert_eq!(r_js.status, 200);
        assert_eq!(
            r_js.headers.get("content-type").map(String::as_str),
            Some("text/javascript; charset=utf-8")
        );
        let js_txt = String::from_utf8_lossy(&r_js.body);
        assert!(js_txt.contains("disposeTree"));
        assert_eq!(get(&addr, "/static/vendor/three.module.min.js").status, 200);
        assert_eq!(
            get(&addr, "/static/vendor/controls/OrbitControls.js").status,
            200
        );
        assert_eq!(
            get(&addr, "/static/vendor/loaders/GLTFLoader.js").status,
            200
        );
        assert_eq!(
            get(&addr, "/static/vendor/utils/BufferGeometryUtils.js").status,
            200
        );
        assert_eq!(get(&addr, "/static/vendor/LICENSE-three.txt").status, 200);
        assert_eq!(get(&addr, "/static/vendor/README.txt").status, 200);
        assert_eq!(get(&addr, "/static/missing.js").status, 404);

        // 3. GET /api/direct
        let r_dir_api = get(&addr, "/api/direct");
        assert_eq!(r_dir_api.status, 200);
        let dir_json: Value = serde_json::from_slice(&r_dir_api.body).unwrap();
        assert_eq!(dir_json["active"], true);
        assert_eq!(dir_json["name"], "hero_moves");
        assert_eq!(dir_json["glb"], "/direct/animations.glb");
        assert_eq!(dir_json["sheet"], "/direct/anim_sheet.png");

        // 4. GET /direct/<path>
        let r_dir_glb = get(&addr, "/direct/animations.glb");
        assert_eq!(r_dir_glb.status, 200);
        assert_eq!(r_dir_glb.body, b"glTF-direct");
        assert_eq!(
            r_dir_glb.headers.get("content-type").map(String::as_str),
            Some("model/gltf-binary")
        );
        assert_eq!(get(&addr, "/direct/script.py").status, 403);
        assert_eq!(get(&addr, "/direct/../../etc/passwd.json").status, 403);

        // 5. GET /api/collections
        let r_cols = get(&addr, "/api/collections");
        assert_eq!(r_cols.status, 200);
        let cols: Value = serde_json::from_slice(&r_cols.body).unwrap();
        assert_eq!(cols[0]["name"], "swords");
        assert_eq!(cols[0]["waiting"], 1);
        assert_eq!(cols[0]["rounds"], 1);

        // 6. GET /api/config
        let r_cfg = get(&addr, "/api/config");
        assert_eq!(r_cfg.status, 200);
        let cfg: Value = serde_json::from_slice(&r_cfg.body).unwrap();
        assert_eq!(cfg["reviewer"], "ana");
        assert!(cfg["tints"]["_default"].is_object());

        // 7. GET /api/collection/<name>
        let r_col = get(&addr, "/api/collection/swords");
        assert_eq!(r_col.status, 200);
        let col_view: Value = serde_json::from_slice(&r_col.body).unwrap();
        assert_eq!(
            col_view["rounds"][0]["variants"].as_array().unwrap().len(),
            3
        );
        assert_eq!(get(&addr, "/api/collection/nonexistent").status, 404);

        // 8. GET /files/<path> + path traversal & extension allowlist
        let r_sheet = get(&addr, "/files/swords/round-1/r1-A/sheet.png");
        assert_eq!(r_sheet.status, 200);
        assert!(r_sheet.body.starts_with(b"\x89PNG"));
        assert_eq!(
            r_sheet.headers.get("content-type").map(String::as_str),
            Some("image/png")
        );
        assert_eq!(
            get(&addr, "/files/swords/round-1/r1-A/missing.png").status,
            404
        );
        assert_eq!(
            get(&addr, "/files/swords/round-1/r1-A/recipe.py").status,
            403
        );
        assert_eq!(get(&addr, "/files/../../etc/passwd.json").status, 403);
        assert_eq!(
            get(&addr, "/files/%2e%2e/%2e%2e/etc/passwd.json").status,
            403
        );
        assert_eq!(get(&addr, "/static/../server.py").status, 403);

        // 9. POST /api/verdict
        let r_ver = post_json(
            &addr,
            "/api/verdict",
            &json!({
                "collection": "swords",
                "variant": "r1-B",
                "by": "ana",
                "verdict": "like",
                "comment": "nice"
            }),
        );
        assert_eq!(r_ver.status, 200);
        let saved_v = catalog::read_json(
            &cat.variant_dir("swords", "r1-B")
                .unwrap()
                .join("verdicts.json"),
        )
        .unwrap()
        .unwrap();
        assert_eq!(saved_v["ana"]["verdict"], "like");
        assert_eq!(saved_v["ana"]["comment"], "nice");

        // Bad verdict -> 400
        let r_bad_ver = post_json(
            &addr,
            "/api/verdict",
            &json!({"collection": "swords", "variant": "r1-A", "verdict": "love"}),
        );
        assert_eq!(r_bad_ver.status, 400);

        // 10. POST /api/round-note (including empty reviewer rejection -> 400)
        let r_bad_note = post_json(
            &addr,
            "/api/round-note",
            &json!({"collection": "swords", "round": 1, "by": "   ", "note": "x"}),
        );
        // Empty `by` falls back to `default_reviewer` when `by` is empty? Wait: Python `body.get("by") or default_reviewer`
        // treats `"   "` as truthy and passes `"   "` to `cat.set_round_note`, which rejects whitespace!
        assert_eq!(r_bad_note.status, 400);

        let r_note = post_json(
            &addr,
            "/api/round-note",
            &json!({"collection": "swords", "round": 1, "by": "ana", "note": "wider"}),
        );
        assert_eq!(r_note.status, 200);
        assert_eq!(cat.round("swords", 1).unwrap()["notes"]["ana"], "wider");

        // 11. POST /api/reviewed
        let r_rev = post_json(
            &addr,
            "/api/reviewed",
            &json!({"collection": "swords", "round": 1}),
        );
        assert_eq!(r_rev.status, 200);
        let rev_json: Value = serde_json::from_slice(&r_rev.body).unwrap();
        assert_eq!(rev_json["status"], "reviewed");
        if find_python().is_some() {
            assert!(
                rev_json["hook"]
                    .as_str()
                    .unwrap()
                    .contains("reviewed:swords:1")
            );
        }

        // Unknown GET / POST routes
        assert_eq!(get(&addr, "/no-such-route").status, 404);
        assert_eq!(post_json(&addr, "/api/nope", &json!({})).status, 404);

        srv.shutdown();
        handle.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn direct_api_inactive_when_direct_dir_is_none() {
        let dir = temp_dir("nodirect");
        let (cat, prof) = setup_catalog_and_round(&dir);
        let srv = serve(cat, prof, 0, "", None).unwrap();
        let addr = srv.addr();
        let handle = srv.start_background();

        let resp = get(&addr, "/api/direct");
        assert_eq!(resp.status, 200);
        let data: Value = serde_json::from_slice(&resp.body).unwrap();
        assert_eq!(data, json!({"active": false}));
        assert_eq!(get(&addr, "/direct/anything.png").status, 404);

        srv.shutdown();
        handle.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn inside_rejects_colon_ntfs_ads_segments() {
        let dir = temp_dir("ads");
        let err = inside(&dir, "col/round-1/r1-A/report.json:x.png").unwrap_err();
        assert!(err.contains("outside"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn review_server_rejects_oversized_post_body_with_413() {
        let dir = temp_dir("oversize");
        let (cat, prof) = setup_catalog_and_round(&dir);
        let srv = serve(cat, prof, 0, "ana", None).unwrap();
        let addr = srv.addr();
        let handle = srv.start_background();

        let big_body = vec![b'a'; MAX_POST_BODY_BYTES + 64];
        let mut stream = std::net::TcpStream::connect(&addr).unwrap();
        let hdr = format!(
            "POST /api/verdict HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            big_body.len()
        );
        use std::io::Write;
        stream.write_all(hdr.as_bytes()).unwrap();
        let _ = stream.write_all(&big_body);
        let mut resp = Vec::new();
        let _ = stream.read_to_end(&mut resp);
        let resp_str = String::from_utf8_lossy(&resp);
        assert!(
            resp_str.starts_with("HTTP/1.1 413"),
            "expected 413 Payload Too Large, got: {}",
            resp_str.lines().next().unwrap_or("")
        );

        srv.shutdown();
        handle.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn review_server_serves_get_concurrently_during_slow_reviewed_hook() {
        let Some(py) = find_python() else {
            return;
        };
        let dir = temp_dir("concurrent");
        let (cat, mut prof) = setup_catalog_and_round(&dir);
        prof.hooks.insert(
            "reviewed".to_string(),
            format!(
                "\"{}\" -c \"import time; time.sleep(0.6); print('done')\"",
                py.display()
            ),
        );
        let srv = serve(cat, prof, 0, "ana", None).unwrap();
        let addr = srv.addr();
        let handle = srv.start_background();

        let addr_post = addr.clone();
        let post_thread = std::thread::spawn(move || {
            post_json(
                &addr_post,
                "/api/reviewed",
                &json!({"collection": "swords", "round": 1}),
            )
        });
        std::thread::sleep(std::time::Duration::from_millis(80));
        let t0 = std::time::Instant::now();
        let cfg_resp = get(&addr, "/api/config");
        let elapsed = t0.elapsed();
        assert_eq!(cfg_resp.status, 200);
        assert!(
            elapsed < std::time::Duration::from_millis(450),
            "GET /api/config was blocked by slow reviewed hook ({elapsed:?})"
        );
        let rev_resp = post_thread.join().unwrap();
        assert_eq!(rev_resp.status, 200);

        srv.shutdown();
        handle.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }
}
