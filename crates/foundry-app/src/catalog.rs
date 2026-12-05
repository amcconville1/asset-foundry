//! Catalog management (`collection.json`, `round-<n>/round.json`, `<vid>/*`),
//! matching `foundry/catalog.py`.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;

use foundry_core::marks;
use regex::Regex;
use serde_json::{Map, Value, json};
use thiserror::Error;
use time::OffsetDateTime;

pub const VERDICTS: &[&str] = &["like", "cut", "use"];
pub const EXPORT_FILES: &[&str] = &[
    "model.glb",
    "animations.glb",
    "preview.glb",
    "events.json",
    "recipe.json",
    "parts.json",
    "report.json",
    "anim_report.json",
];

static NAME_RE: OnceLock<Regex> = OnceLock::new();
static ROUND_VID_RE: OnceLock<Regex> = OnceLock::new();

fn name_re() -> &'static Regex {
    NAME_RE.get_or_init(|| Regex::new(r"^[a-z0-9][a-z0-9_-]{0,63}$").expect("valid NAME regex"))
}

fn round_vid_re() -> &'static Regex {
    ROUND_VID_RE.get_or_init(|| Regex::new(r"^r(\d+)-[A-Z]+$").expect("valid variant id regex"))
}

#[derive(Debug, Error)]
pub enum CatalogError {
    #[error("{0}")]
    Invalid(String),
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON error at {path}: {message}")]
    Json { path: PathBuf, message: String },
    #[error(transparent)]
    Mark(#[from] marks::MarkError),
}

/// Current local timestamp formatted as ISO-8601 seconds (`YYYY-MM-DDTHH:MM:SS+HH:MM`).
pub fn now() -> String {
    let dt = OffsetDateTime::now_local().unwrap_or_else(|_| OffsetDateTime::now_utc());
    let (oh, om, _) = dt.offset().as_hms();
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}{:+03}:{:02}",
        dt.year(),
        dt.month() as u8,
        dt.day(),
        dt.hour(),
        dt.minute(),
        dt.second(),
        oh,
        om.abs()
    )
}

/// Read JSON from `path`, returning `Ok(None)` when the file does not exist.
pub fn read_json(path: &Path) -> Result<Option<Value>, CatalogError> {
    match fs::read_to_string(path) {
        Ok(raw) => {
            let clean = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
            let val = serde_json::from_str(clean).map_err(|e| CatalogError::Json {
                path: path.to_path_buf(),
                message: e.to_string(),
            })?;
            Ok(Some(val))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(source) => Err(CatalogError::Io {
            path: path.to_path_buf(),
            source,
        }),
    }
}

/// Read JSON from `path`, returning `default` when the file does not exist.
pub fn read_json_or(path: &Path, default: Value) -> Result<Value, CatalogError> {
    Ok(read_json(path)?.unwrap_or(default))
}

/// Atomically write JSON via `<path>.tmp` + `rename` so readers never see partial files.
pub fn write_json(path: &Path, data: &Value) -> Result<(), CatalogError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| CatalogError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(".tmp");
    let tmp = PathBuf::from(tmp_os);

    let text = serde_json::to_string_pretty(data).map_err(|e| CatalogError::Json {
        path: path.to_path_buf(),
        message: e.to_string(),
    })?;
    fs::write(&tmp, text.as_bytes()).map_err(|source| CatalogError::Io {
        path: tmp.clone(),
        source,
    })?;
    fs::rename(&tmp, path).map_err(|source| CatalogError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(())
}

/// Column lettering: `0 -> "A"`, `25 -> "Z"`, `26 -> "AA"`, `27 -> "AB"`.
pub fn letters(mut i: usize) -> String {
    let mut chars = Vec::new();
    i += 1;
    while i > 0 {
        let r = (i - 1) % 26;
        i = (i - 1) / 26;
        chars.push((b'A' + (r as u8)) as char);
    }
    chars.into_iter().rev().collect()
}

/// Extract the round number from a variant ID such as `"r2-C"`.
pub fn parse_round(vid: &str) -> Result<u32, CatalogError> {
    let caps = round_vid_re().captures(vid).ok_or_else(|| {
        CatalogError::Invalid(format!("variant id {vid:?} should look like r2-C"))
    })?;
    caps[1]
        .parse::<u32>()
        .map_err(|_| CatalogError::Invalid(format!("variant id {vid:?} should look like r2-C")))
}

/// List failing rule names from a variant `report.json`.
pub fn failed_rules(report: &Value) -> Vec<String> {
    report
        .get("rules")
        .and_then(Value::as_array)
        .map(|rules| {
            rules
                .iter()
                .filter(|r| !r.get("ok").and_then(Value::as_bool).unwrap_or(false))
                .filter_map(|r| r.get("rule").and_then(Value::as_str).map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

#[derive(Debug, Clone)]
pub struct Catalog {
    pub root: PathBuf,
}

impl Catalog {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    // --- collections -----------------------------------------------------

    pub fn collection_dir(&self, name: &str) -> Result<PathBuf, CatalogError> {
        if !name_re().is_match(name) {
            return Err(CatalogError::Invalid(format!(
                "collection name {name:?}: lowercase letters, digits, - and _ only"
            )));
        }
        Ok(self.root.join(name))
    }

    pub fn create(&self, name: &str, family: &str, ask: &str) -> Result<Value, CatalogError> {
        let dir = self.collection_dir(name)?;
        let col_file = dir.join("collection.json");
        if col_file.exists() {
            return Err(CatalogError::Invalid(format!(
                "collection {name:?} already exists"
            )));
        }
        let data = json!({
            "name": name,
            "family": family,
            "ask": ask,
            "status": "open",
            "created": now(),
        });
        write_json(&col_file, &data)?;
        Ok(data)
    }

    /// Alias for [`Catalog::create`].
    pub fn new_collection(
        &self,
        name: &str,
        family: &str,
        ask: &str,
    ) -> Result<Value, CatalogError> {
        self.create(name, family, ask)
    }

    pub fn collection(&self, name: &str) -> Result<Value, CatalogError> {
        let path = self.collection_dir(name)?.join("collection.json");
        match read_json(&path)? {
            Some(data) => Ok(data),
            None => {
                let have = self.names().unwrap_or_default();
                Err(CatalogError::Invalid(format!(
                    "no collection {name:?}; have: {have:?}"
                )))
            }
        }
    }

    /// Alias for [`Catalog::collection`].
    pub fn load_collection(&self, name: &str) -> Result<Value, CatalogError> {
        self.collection(name)
    }

    pub fn names(&self) -> Result<Vec<String>, CatalogError> {
        if !self.root.exists() {
            return Ok(Vec::new());
        }
        let entries = fs::read_dir(&self.root).map_err(|source| CatalogError::Io {
            path: self.root.clone(),
            source,
        })?;
        let mut out = Vec::new();
        for entry in entries.flatten() {
            let p = entry.path();
            if p.join("collection.json").exists()
                && let Some(name) = p.file_name().and_then(|s| s.to_str())
            {
                out.push(name.to_string());
            }
        }
        out.sort();
        Ok(out)
    }

    /// Alias for [`Catalog::names`].
    pub fn list_collections(&self) -> Result<Vec<String>, CatalogError> {
        self.names()
    }

    // --- rounds ----------------------------------------------------------

    pub fn round_dir(&self, name: &str, n: u32) -> Result<PathBuf, CatalogError> {
        Ok(self.collection_dir(name)?.join(format!("round-{n}")))
    }

    pub fn rounds(&self, name: &str) -> Result<Vec<u32>, CatalogError> {
        let dir = self.collection_dir(name)?;
        if !dir.exists() {
            return Ok(Vec::new());
        }
        let entries = fs::read_dir(&dir).map_err(|source| CatalogError::Io {
            path: dir.clone(),
            source,
        })?;
        let mut nums = Vec::new();
        for entry in entries.flatten() {
            if let Some(fname) = entry.file_name().to_str()
                && let Some(rest) = fname.strip_prefix("round-")
                && !rest.is_empty()
                && rest.chars().all(|c| c.is_ascii_digit())
                && let Ok(n) = rest.parse::<u32>()
            {
                nums.push(n);
            }
        }
        nums.sort_unstable();
        Ok(nums)
    }

    pub fn latest_round(&self, name: &str) -> Result<Option<u32>, CatalogError> {
        Ok(self.rounds(name)?.into_iter().last())
    }

    pub fn round(&self, name: &str, n: u32) -> Result<Value, CatalogError> {
        let path = self.round_dir(name, n)?.join("round.json");
        match read_json(&path)? {
            Some(data) => Ok(data),
            None => {
                let existing = self.rounds(name).unwrap_or_default();
                Err(CatalogError::Invalid(format!(
                    "{name}: no round {n}; rounds: {existing:?}"
                )))
            }
        }
    }

    pub fn save_round(&self, name: &str, data: &Value) -> Result<(), CatalogError> {
        let n = data
            .get("n")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| CatalogError::Invalid("round data missing numeric 'n'".to_string()))?;
        let path = self.round_dir(name, n)?.join("round.json");
        write_json(&path, data)
    }

    pub fn new_round(
        &self,
        name: &str,
        brief: &str,
        recipes: &[Value],
    ) -> Result<Value, CatalogError> {
        let col = self.collection(name)?;
        let col_family = col
            .get("family")
            .and_then(Value::as_str)
            .ok_or_else(|| CatalogError::Invalid(format!("{name}: collection missing 'family'")))?;

        let existing = self.rounds(name)?;
        if let Some(&last_n) = existing.last() {
            let last = self.round(name, last_n)?;
            let status = last.get("status").and_then(Value::as_str).unwrap_or("");
            if status != "reviewed" {
                return Err(CatalogError::Invalid(format!(
                    "{name}: round {last_n} is {status}, not reviewed; a new round answers the last one's feedback"
                )));
            }
        }

        let mut bad_fam = Vec::new();
        for (i, r) in recipes.iter().enumerate() {
            let r_fam = r.get("family").and_then(Value::as_str);
            let is_anim_ok = col_family == "animation"
                && r.get("clips").is_some()
                && matches!(r_fam, None | Some("animation"));
            if r_fam != Some(col_family) && !is_anim_ok {
                let label = r
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("#{i}"));
                bad_fam.push(label);
            }
        }
        if !bad_fam.is_empty() {
            return Err(CatalogError::Invalid(format!(
                "{name}: family mismatch on {bad_fam:?}; expected {col_family:?}"
            )));
        }

        let n = existing.last().copied().unwrap_or(0) + 1;
        let rdir = self.round_dir(name, n)?;
        let mut ids = Vec::with_capacity(recipes.len());
        for (i, recipe) in recipes.iter().enumerate() {
            let vid = format!("r{n}-{}", letters(i));
            let vdir = rdir.join(&vid);
            let mut clean = recipe
                .as_object()
                .cloned()
                .ok_or_else(|| CatalogError::Invalid(format!("recipe #{i} must be an object")))?;
            let lineage_val = clean.remove("lineage").unwrap_or(Value::Null);
            let lineage_obj = lineage_val.as_object();
            let brief_str = clean
                .get("brief")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let parents = lineage_obj
                .and_then(|l| l.get("parents"))
                .cloned()
                .unwrap_or_else(|| json!([]));
            let answers = lineage_obj
                .and_then(|l| l.get("answers"))
                .cloned()
                .unwrap_or_else(|| json!([]));

            write_json(&vdir.join("recipe.json"), &Value::Object(clean))?;
            write_json(
                &vdir.join("lineage.json"),
                &json!({
                    "brief": brief_str,
                    "parents": parents,
                    "answers": answers,
                }),
            )?;
            ids.push(vid);
        }

        let data = json!({
            "n": n,
            "brief": brief,
            "status": "building",
            "variants": ids,
            "notes": {},
            "created": now(),
        });
        self.save_round(name, &data)?;
        Ok(data)
    }

    /// Alias for [`Catalog::new_round`].
    pub fn add_round(
        &self,
        name: &str,
        brief: &str,
        recipes: &[Value],
    ) -> Result<Value, CatalogError> {
        self.new_round(name, brief, recipes)
    }

    pub fn variant_dir(&self, name: &str, vid: &str) -> Result<PathBuf, CatalogError> {
        let n = parse_round(vid)?;
        Ok(self.round_dir(name, n)?.join(vid))
    }

    pub fn set_status(&self, name: &str, n: u32, status: &str) -> Result<Value, CatalogError> {
        let mut data = self.round(name, n)?;
        let obj = data
            .as_object_mut()
            .ok_or_else(|| CatalogError::Invalid("round.json must be an object".to_string()))?;
        obj.insert("status".to_string(), json!(status));
        obj.insert(format!("{status}_at"), json!(now()));
        self.save_round(name, &data)?;
        Ok(data)
    }

    pub fn submit(&self, name: &str, n: u32) -> Result<Value, CatalogError> {
        let data = self.round(name, n)?;
        let variants = data
            .get("variants")
            .and_then(Value::as_array)
            .ok_or_else(|| CatalogError::Invalid("round missing 'variants'".to_string()))?;
        let mut problems = Vec::new();
        for vid_val in variants {
            let Some(vid) = vid_val.as_str() else {
                continue;
            };
            let vdir = self.variant_dir(name, vid)?;
            match read_json(&vdir.join("report.json"))? {
                None => problems.push(format!("{vid}: not built")),
                Some(report) => {
                    let ok = report.get("ok").and_then(Value::as_bool).unwrap_or(false);
                    if !ok {
                        let failed = failed_rules(&report);
                        let detail = if failed.is_empty() {
                            "errors".to_string()
                        } else {
                            failed.join(", ")
                        };
                        problems.push(format!("{vid}: failed ({detail})"));
                    } else if !vdir.join("sheet.png").exists() {
                        problems.push(format!("{vid}: no sheet"));
                    }
                }
            }
        }
        if !problems.is_empty() {
            return Err(CatalogError::Invalid(format!(
                "round not ready: {}",
                problems.join("; ")
            )));
        }
        self.set_status(name, n, "ready")
    }

    pub fn drop(&self, name: &str, vid: &str) -> Result<Value, CatalogError> {
        let n = parse_round(vid)?;
        let mut data = self.round(name, n)?;
        let status = data
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if status != "building" && status != "built" {
            return Err(CatalogError::Invalid(format!(
                "{vid}: round {n} is {status}; only an unsubmitted round can drop variants"
            )));
        }
        let obj = data
            .as_object_mut()
            .ok_or_else(|| CatalogError::Invalid("round.json must be an object".to_string()))?;
        let variants = obj
            .get("variants")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter(|v| v.as_str() != Some(vid))
                    .cloned()
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        obj.insert("variants".to_string(), Value::Array(variants));
        let dropped = obj
            .entry("dropped".to_string())
            .or_insert_with(|| json!([]));
        if let Some(arr) = dropped.as_array_mut() {
            arr.push(json!(vid));
        }
        self.save_round(name, &data)?;
        Ok(data)
    }

    // --- review ----------------------------------------------------------

    pub fn set_verdict(
        &self,
        name: &str,
        vid: &str,
        by: &str,
        verdict: Option<&str>,
        comment: &str,
        marks_input: &[Value],
    ) -> Result<Value, CatalogError> {
        if let Some(v) = verdict
            && !VERDICTS.contains(&v)
        {
            return Err(CatalogError::Invalid(format!(
                "verdict {v:?}: use one of {VERDICTS:?} or none"
            )));
        }
        if by.trim().is_empty() {
            return Err(CatalogError::Invalid(
                "a verdict needs a reviewer name".to_string(),
            ));
        }
        let vdir = self.variant_dir(name, vid)?;
        if !vdir.exists() {
            return Err(CatalogError::Invalid(format!("no variant {vid} in {name}")));
        }
        let parts_json = read_json(&vdir.join("parts.json"))?;
        let placed = marks::resolve_all(marks_input, parts_json.as_ref())?;
        let path = vdir.join("verdicts.json");
        let mut all = read_json_or(&path, json!({}))?;
        let entry = json!({
            "verdict": verdict,
            "comment": comment,
            "marks": placed,
            "at": now(),
        });
        if let Some(map) = all.as_object_mut() {
            map.insert(by.to_string(), entry.clone());
        }
        write_json(&path, &all)?;
        Ok(entry)
    }

    /// Alias for [`Catalog::set_verdict`].
    pub fn save_verdict(
        &self,
        name: &str,
        vid: &str,
        by: &str,
        verdict: Option<&str>,
        comment: &str,
        marks_input: &[Value],
    ) -> Result<Value, CatalogError> {
        self.set_verdict(name, vid, by, verdict, comment, marks_input)
    }

    pub fn set_round_note(
        &self,
        name: &str,
        n: u32,
        by: &str,
        note: &str,
    ) -> Result<Value, CatalogError> {
        if by.trim().is_empty() {
            return Err(CatalogError::Invalid(
                "a round note needs a reviewer name".to_string(),
            ));
        }
        let mut data = self.round(name, n)?;
        let obj = data
            .as_object_mut()
            .ok_or_else(|| CatalogError::Invalid("round.json must be an object".to_string()))?;
        let notes = obj.entry("notes".to_string()).or_insert_with(|| json!({}));
        if let Some(map) = notes.as_object_mut() {
            map.insert(by.to_string(), json!(note));
        }
        self.save_round(name, &data)?;
        Ok(data)
    }

    pub fn export(&self, name: &str, out_dir: &Path, close: bool) -> Result<Value, CatalogError> {
        let mut col = self.collection(name)?;
        let mut picked: Vec<(u32, String, PathBuf, Vec<String>)> = Vec::new();
        for n in self.rounds(name)? {
            let r = self.round(name, n)?;
            let variants = r
                .get("variants")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            for vid_val in variants {
                let Some(vid) = vid_val.as_str() else {
                    continue;
                };
                let vdir = self.variant_dir(name, vid)?;
                let verdicts = read_json_or(&vdir.join("verdicts.json"), json!({}))?;
                let mut by_use = BTreeSet::new();
                if let Some(map) = verdicts.as_object() {
                    for (by, v) in map {
                        if v.get("verdict").and_then(Value::as_str) == Some("use") {
                            by_use.insert(by.clone());
                        }
                    }
                }
                if !by_use.is_empty() {
                    picked.push((n, vid.to_string(), vdir, by_use.into_iter().collect()));
                }
            }
        }
        if picked.is_empty() {
            return Err(CatalogError::Invalid(format!(
                "{name}: no variants marked 'use' yet; mark at least one in review before exporting"
            )));
        }

        let missing: Vec<&str> = picked
            .iter()
            .filter(|(_, _, vdir, _)| {
                !(vdir.join("model.glb").is_file() || vdir.join("animations.glb").is_file())
            })
            .map(|(_, vid, _, _)| vid.as_str())
            .collect();
        if !missing.is_empty() {
            return Err(CatalogError::Invalid(format!(
                "{name}: missing model.glb/animations.glb for {missing:?}; build with rendering before exporting"
            )));
        }

        let out_abs = absolutize_path(out_dir);
        fs::create_dir_all(&out_abs).map_err(|source| CatalogError::Io {
            path: out_abs.clone(),
            source,
        })?;

        let mut entries = Vec::with_capacity(picked.len());
        for (n, vid, vdir, by_use) in picked {
            let dest = out_abs.join(&vid);
            fs::create_dir_all(&dest).map_err(|source| CatalogError::Io {
                path: dest.clone(),
                source,
            })?;
            let mut copied = Vec::new();
            for fname in EXPORT_FILES {
                let src = vdir.join(fname);
                if src.is_file() {
                    let dst = dest.join(fname);
                    fs::copy(&src, &dst)
                        .map_err(|source| CatalogError::Io { path: dst, source })?;
                    copied.push((*fname).to_string());
                }
            }
            let rec_data = read_json_or(&vdir.join("recipe.json"), json!({}))?;
            let rep_data = read_json_or(&vdir.join("report.json"), json!({}))?;
            let parts_data = read_json_or(&vdir.join("parts.json"), json!({}))?;
            let lineage_data = read_json_or(&vdir.join("lineage.json"), json!({}))?;

            let st = rep_data.get("stats").and_then(Value::as_object);
            let mesh_hash = rep_data
                .get("mesh_hash")
                .cloned()
                .filter(|v| !v.is_null())
                .or_else(|| st.and_then(|s| s.get("mesh_hash")).cloned())
                .or_else(|| parts_data.get("mesh_hash").cloned())
                .unwrap_or(Value::Null);
            let tris = st
                .and_then(|s| s.get("tris"))
                .cloned()
                .unwrap_or(Value::Null);
            let size = st
                .and_then(|s| s.get("size"))
                .cloned()
                .unwrap_or(Value::Null);
            let var_name = rec_data
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or(&vid)
                .to_string();

            entries.push(json!({
                "id": vid,
                "round": n,
                "name": var_name,
                "mesh_hash": mesh_hash,
                "tris": tris,
                "size": size,
                "lineage": lineage_data,
                "files": copied,
                "reviewers": by_use,
            }));
        }

        let manifest = json!({
            "collection": name,
            "family": col.get("family").cloned().unwrap_or(Value::Null),
            "ask": col.get("ask").cloned().unwrap_or(Value::Null),
            "exported_at": now(),
            "variants": entries,
        });
        write_json(&out_abs.join("manifest.json"), &manifest)?;

        if close {
            if let Some(obj) = col.as_object_mut() {
                obj.insert("status".to_string(), json!("done"));
                obj.insert("closed_at".to_string(), json!(now()));
            }
            write_json(&self.collection_dir(name)?.join("collection.json"), &col)?;
        }

        Ok(manifest)
    }

    /// Alias for [`Catalog::export`].
    pub fn export_collection(
        &self,
        name: &str,
        out_dir: &Path,
        close: bool,
    ) -> Result<Value, CatalogError> {
        self.export(name, out_dir, close)
    }

    pub fn mark_reviewed(&self, name: &str, n: u32) -> Result<Value, CatalogError> {
        let data = self.round(name, n)?;
        let status = data.get("status").and_then(Value::as_str).unwrap_or("");
        if status != "ready" && status != "reviewed" {
            return Err(CatalogError::Invalid(format!(
                "round {n} is {status}; only a submitted round can be reviewed"
            )));
        }
        self.set_status(name, n, "reviewed")
    }

    pub fn view(&self, name: &str) -> Result<Value, CatalogError> {
        let col = self.collection(name)?;
        let mut rounds_out = Vec::new();
        for n in self.rounds(name)? {
            let r = self.round(name, n)?;
            let var_ids = r
                .get("variants")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let mut variants_out = Vec::with_capacity(var_ids.len());
            for vid_val in var_ids {
                let Some(vid) = vid_val.as_str() else {
                    continue;
                };
                let d = self.variant_dir(name, vid)?;
                let report = read_json_or(&d.join("report.json"), json!({}))?;
                let ok = report.get("ok").and_then(Value::as_bool).unwrap_or(false);
                let stats = report.get("stats").cloned().unwrap_or_else(|| json!({}));
                let failed = failed_rules(&report);
                variants_out.push(json!({
                    "id": vid,
                    "lineage": read_json_or(&d.join("lineage.json"), json!({}))?,
                    "verdicts": read_json_or(&d.join("verdicts.json"), json!({}))?,
                    "ok": ok,
                    "stats": stats,
                    "failed": failed,
                    "files": {
                        "sheet.png": d.join("sheet.png").exists(),
                        "model.glb": d.join("model.glb").exists(),
                        "parts.glb": d.join("parts.glb").exists(),
                        "parts.json": d.join("parts.json").exists(),
                    },
                }));
            }
            let mut r_obj = r.as_object().cloned().unwrap_or_else(Map::new);
            r_obj.insert("variants".to_string(), Value::Array(variants_out));
            rounds_out.push(Value::Object(r_obj));
        }

        let mut col_obj = col.as_object().cloned().unwrap_or_else(Map::new);
        col_obj.insert("rounds".to_string(), Value::Array(rounds_out));
        Ok(Value::Object(col_obj))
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

#[cfg(test)]
mod tests {
    use super::*;
    use foundry_core::{parts::PartRegistry, recipe};

    fn sample_recipe(name: &str, brief: &str, parents: &[&str]) -> Value {
        json!({
            "family": "weapon",
            "name": name,
            "brief": brief,
            "parts": [{"id": "b", "part": "block"}],
            "lineage": {"parents": parents, "answers": []},
        })
    }

    fn fake_build(cat: &Catalog, col: &str, vid: &str, ok: bool, with_glb: bool) {
        let d = cat.variant_dir(col, vid).unwrap();
        write_json(
            &d.join("report.json"),
            &json!({
                "ok": ok,
                "mesh_hash": format!("hash-{vid}"),
                "stats": {"tris": 12, "size": [0.5, 0.5, 0.5]},
                "rules": [{"rule": "tri_budget", "ok": ok}],
            }),
        )
        .unwrap();
        fs::write(d.join("sheet.png"), b"\x89PNG fake").unwrap();
        if with_glb {
            fs::write(d.join("model.glb"), b"glTF-binary").unwrap();
        }
    }

    #[test]
    fn letters_runs_past_z() {
        assert_eq!([0, 25, 26, 27].map(letters), ["A", "Z", "AA", "AB"]);
    }

    #[test]
    fn bad_collection_names_are_refused() {
        let tmp = std::env::temp_dir().join(format!("foundry_cat_bad_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let cat = Catalog::new(&tmp);
        assert!(cat.create("../escape", "weapon", "x").is_err());
        assert!(cat.create("UPPER", "weapon", "x").is_err());
        assert!(cat.create("ok-name_1", "weapon", "x").is_ok());
        assert_eq!(cat.list_collections().unwrap(), vec!["ok-name_1"]);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn round_lifecycle_verdicts_marks_and_export() {
        let tmp = std::env::temp_dir().join(format!("foundry_cat_life_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let cat = Catalog::new(tmp.join("catalog"));
        cat.new_collection("swords", "weapon", "heavy swords")
            .unwrap();

        let r1 = cat
            .add_round(
                "swords",
                "first takes",
                &[
                    sample_recipe("a", "wide", &["r0-A"]),
                    sample_recipe("b", "thin", &[]),
                    sample_recipe("c", "drop me", &[]),
                ],
            )
            .unwrap();
        assert_eq!(r1["variants"], json!(["r1-A", "r1-B", "r1-C"]));
        assert_eq!(cat.latest_round("swords").unwrap(), Some(1));

        let v_a = cat.variant_dir("swords", "r1-A").unwrap();
        let lin = read_json(&v_a.join("lineage.json")).unwrap().unwrap();
        assert_eq!(lin["parents"], json!(["r0-A"]));
        let rec_a = read_json(&v_a.join("recipe.json")).unwrap().unwrap();
        assert!(rec_a.get("lineage").is_none());

        // Drop r1-C before submission
        let dropped = cat.drop("swords", "r1-C").unwrap();
        assert_eq!(dropped["variants"], json!(["r1-A", "r1-B"]));

        // Submit fails when r1-B fails rules
        fake_build(&cat, "swords", "r1-A", true, true);
        fake_build(&cat, "swords", "r1-B", false, true);
        let err = cat.submit("swords", 1).unwrap_err().to_string();
        assert!(err.contains("r1-B: failed (tri_budget)"));

        // Fix r1-B -> submit succeeds
        fake_build(&cat, "swords", "r1-B", true, true);
        cat.submit("swords", 1).unwrap();

        // Cannot drop after submit, cannot open round 2 before reviewed
        assert!(cat.drop("swords", "r1-B").is_err());
        assert!(
            cat.add_round("swords", "next", &[sample_recipe("x", "", &[])])
                .is_err()
        );

        // Resolve marks on greatsword parts.json via save_verdict
        let sword_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("examples")
            .join("weapon")
            .join("greatsword.json");
        let sword_val =
            recipe::load_str(&fs::read_to_string(sword_path).unwrap(), "greatsword").unwrap();
        let reg = PartRegistry::with_builtins();
        let pj = recipe::assemble(&sword_val, &reg).unwrap().parts_json(&reg);
        write_json(&v_a.join("parts.json"), &pj).unwrap();
        let tip = pj["parts"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == "blade")
            .unwrap()["anchors"]["tip"]["origin"]
            .as_array()
            .unwrap();
        let tip_gl = json!([tip[0], tip[2], -tip[1].as_f64().unwrap()]);
        cat.save_verdict(
            "swords",
            "r1-A",
            "ana",
            Some("use"),
            "ship it",
            &[json!({"kind": "pin", "n": 1, "part": "blade", "point": tip_gl, "note": "good"})],
        )
        .unwrap();
        cat.save_verdict("swords", "r1-B", "ana", Some("cut"), "too plain", &[])
            .unwrap();

        let verdicts_a = read_json(&v_a.join("verdicts.json")).unwrap().unwrap();
        assert_eq!(verdicts_a["ana"]["verdict"], "use");
        assert!(
            (verdicts_a["ana"]["marks"][0]["at"]["to_tip"]
                .as_f64()
                .unwrap()
                - 1.0)
                .abs()
                < 1e-3
        );

        // View & review
        let view = cat.view("swords").unwrap();
        assert_eq!(view["rounds"][0]["variants"].as_array().unwrap().len(), 2);
        cat.mark_reviewed("swords", 1).unwrap();
        let r2 = cat
            .add_round("swords", "round two", &[sample_recipe("x", "", &[])])
            .unwrap();
        assert_eq!(r2["variants"], json!(["r2-A"]));

        // Export
        let export_dir = tmp.join("exported");
        let manifest = cat.export_collection("swords", &export_dir, true).unwrap();
        assert_eq!(manifest["collection"], "swords");
        assert_eq!(manifest["variants"].as_array().unwrap().len(), 1);
        assert_eq!(manifest["variants"][0]["id"], "r1-A");
        assert!(export_dir.join("manifest.json").is_file());
        assert!(export_dir.join("r1-A").join("model.glb").is_file());
        assert!(export_dir.join("r1-A").join("recipe.json").is_file());
        assert!(!export_dir.join("r1-B").exists());
        assert_eq!(cat.load_collection("swords").unwrap()["status"], "done");

        let _ = fs::remove_dir_all(&tmp);
    }
}
