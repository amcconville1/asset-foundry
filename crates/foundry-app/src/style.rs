//! Style contract, readiness gate, golden anchors, Tier-1 silhouette evals, and Tier-2 vision
//! critic integration, matching `foundry/style.py`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::Duration;

use image::imageops::{self, FilterType};
use image::{GrayImage, Luma};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use thiserror::Error;

use crate::blender::run_process_with_timeout;
use crate::catalog::{self, Catalog, CatalogError};
use crate::profile::{Family, Profile, ViewConfig};
use crate::sheet;

pub const CONTRACT_SECTIONS: &[&str] = &["meta", "proportions", "palette", "anchors", "eval"];
pub const SIL_GRID: u32 = 64;
pub const DEFAULT_MAX_CLONE_IOU: f64 = 0.88;
pub const DEFAULT_MIN_SILHOUETTE_FILL: f64 = 0.01;
pub const DEFAULT_MAX_SILHOUETTE_FILL: f64 = 0.85;
pub const DEFAULT_MIN_CRITIC_SCORE: f64 = 0.75;
pub const DEFAULT_CRITIC_TIMEOUT: Duration = Duration::from_secs(120);

static CATALOG_REF_RE: OnceLock<Regex> = OnceLock::new();

fn catalog_ref_re() -> &'static Regex {
    CATALOG_REF_RE.get_or_init(|| {
        Regex::new(r"^([a-z0-9][a-z0-9_-]{0,63})/(r\d+-[A-Z]+)$").expect("valid catalog ref regex")
    })
}

#[derive(Debug, Error)]
pub enum StyleError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("style contract already exists: {0} (pass --force to overwrite)")]
    AlreadyExists(PathBuf),
    #[error("failed to parse style contract {path}: {message}")]
    Toml { path: PathBuf, message: String },
    #[error("{0}")]
    Invalid(String),
    #[error(transparent)]
    Catalog(#[from] CatalogError),
    #[error("image error for {path}: {source}")]
    Image {
        path: PathBuf,
        #[source]
        source: image::ImageError,
    },
    #[error("{0}")]
    Critic(String),
}

/// `[eval]` section of `style.toml` with defaults matching `DEFAULT_EVAL` in `foundry/style.py`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StyleEvalConfig {
    pub max_clone_iou: f64,
    pub min_silhouette_fill: f64,
    pub max_silhouette_fill: f64,
    pub critic_cmd: Option<String>,
    pub min_critic_score: f64,
}

impl Default for StyleEvalConfig {
    fn default() -> Self {
        Self {
            max_clone_iou: DEFAULT_MAX_CLONE_IOU,
            min_silhouette_fill: DEFAULT_MIN_SILHOUETTE_FILL,
            max_silhouette_fill: DEFAULT_MAX_SILHOUETTE_FILL,
            critic_cmd: None,
            min_critic_score: DEFAULT_MIN_CRITIC_SCORE,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StyleAnchors {
    pub required: Vec<String>,
    pub locked: BTreeMap<String, String>,
}

/// Parsed `style.toml` contract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StyleContract {
    pub path: String,
    pub meta: Map<String, Value>,
    pub proportions: Map<String, Value>,
    pub palette: Map<String, Value>,
    pub anchors: StyleAnchors,
    pub eval: StyleEvalConfig,
}

impl StyleContract {
    /// Contract `[meta].status` (`"draft"` when omitted).
    pub fn status(&self) -> &str {
        self.meta
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("draft")
    }

    /// Convert to the exact JSON representation produced by `foundry.style.load_contract`.
    pub fn to_json(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }

    /// List every dotted key in this contract whose string still contains `"TODO"` (case-insensitive).
    pub fn find_todos(&self) -> Vec<String> {
        find_todos(&self.to_json())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnchorInfo {
    pub family: String,
    #[serde(rename = "ref")]
    pub anchor_ref: String,
    pub dir: Option<String>,
    pub recipe_path: Option<String>,
    pub sheet_path: Option<String>,
    pub silhouette_path: Option<String>,
    pub exists: bool,
    pub recipe: Option<Value>,
    pub stats: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockAnchorResult {
    pub family: String,
    pub dest: String,
    #[serde(rename = "ref")]
    pub anchor_ref: String,
    pub files: Vec<String>,
    pub updated_contract: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequiredAnchorStatus {
    pub locked: bool,
    pub exists: bool,
    pub has_sheet: bool,
    #[serde(rename = "ref")]
    pub anchor_ref: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FamilyReadiness {
    pub approval: String,
    pub required: bool,
    pub anchor_locked: bool,
    pub anchor_ref: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadinessReport {
    pub ready: bool,
    pub contract_path: Option<String>,
    pub contract_exists: bool,
    pub contract_status: String,
    pub todos: Vec<String>,
    pub missing_bibles: Vec<String>,
    pub required_anchors: BTreeMap<String, RequiredAnchorStatus>,
    pub families: BTreeMap<String, FamilyReadiness>,
    pub issues: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SilhouetteMask {
    pub fill_ratio: f64,
    pub bbox_aspect: f64,
    pub ink_height_px: u32,
    pub width: u32,
    pub height: u32,
    pub bits: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DuplicateInfo {
    pub a: String,
    pub b: String,
    pub iou: f64,
    pub kind: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VariantEval {
    pub id: String,
    pub ok: bool,
    pub duplicate_of: Option<String>,
    pub checks: Vec<Value>,
    pub metrics: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalReport {
    pub collection: String,
    pub family: String,
    pub approval: String,
    pub round: u32,
    pub evaluated_at: String,
    pub anchor_ref: Option<String>,
    pub ok: bool,
    pub passed: Vec<String>,
    pub failed: Vec<String>,
    pub duplicates: Vec<DuplicateInfo>,
    pub auto_approved: bool,
    pub variants: Vec<VariantEval>,
}

// --- Template, init, load, TODO scanner -------------------------------------

/// Render a templated `style.toml` contract matching `foundry/style.py`.
pub fn render_template(required_families: Option<&[String]>) -> String {
    let default_req = vec!["weapon".to_string(), "prop".to_string()];
    let req = match required_families {
        Some(list) if !list.is_empty() => list,
        _ => &default_req,
    };
    let req_toml = req
        .iter()
        .map(|f| serde_json::to_string(f).unwrap_or_else(|_| format!("{f:?}")))
        .collect::<Vec<_>>()
        .join(", ");

    format!(
        "# Style contract for asset-foundry.\n\
         # Fill in every TODO, lock golden anchors for required families, then set status = \"locked\".\n\
         # Check readiness any time with: foundry style status\n\n\
         [meta]\n\
         name = \"TODO: short style name (e.g. Painted Low-Poly, Crisp Miniature)\"\n\
         summary = \"TODO: 1-2 concrete sentences on form, lighting and silhouette\"\n\
         status = \"draft\"   # draft | locked\n\n\
         [proportions]\n\
         human_height_m = 1.8\n\
         min_feature_cm = 2.0\n\
         bevel_feel = \"TODO: sharp / medium / chunky\"\n\
         silhouette_notes = \"TODO: primary shape language (e.g. tapered blades, stepped masonry)\"\n\n\
         [palette]\n\
         rules = [\n\
         \x20 \"TODO: describe value contrast and shadow/highlight temperature\",\n\
         ]\n\
         avoid = [\n\
         \x20 \"TODO: list visual anti-patterns (e.g. floating parts, unchamfered cubes, noisy micro-detail)\",\n\
         ]\n\n\
         [anchors]\n\
         # Families that MUST have a locked golden anchor before bulk production.\n\
         required = [{req_toml}]\n\n\
         [anchors.locked]\n\
         # Populated by `foundry style anchor <family> <collection> <variant>` (or edit manually).\n\
         # weapon = \"anchors/weapon\"\n\n\
         [eval]\n\
         # Round-level defaults used by `foundry eval`.\n\
         max_clone_iou = 0.88\n\
         min_silhouette_fill = 0.01\n\
         max_silhouette_fill = 0.85\n\
         min_critic_score = 0.75\n\
         # Optional external vision critic command (reads JSON on stdin, prints JSON result):\n\
         # critic_cmd = \"python tools/style_critic.py\"\n"
    )
}

/// Write a templated `style.toml` to `out_path`, refusing to overwrite unless `force` is true.
pub fn init_style(
    out_path: &Path,
    required_families: Option<&[String]>,
    force: bool,
) -> Result<PathBuf, StyleError> {
    if out_path.exists() && !force {
        return Err(StyleError::AlreadyExists(out_path.to_path_buf()));
    }
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| StyleError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    let body = render_template(required_families);
    fs::write(out_path, body.as_bytes()).map_err(|source| StyleError::Io {
        path: out_path.to_path_buf(),
        source,
    })?;
    Ok(out_path.to_path_buf())
}

/// Alias for [`init_style`].
pub fn init_contract(
    out_path: &Path,
    required_families: Option<&[String]>,
    force: bool,
) -> Result<PathBuf, StyleError> {
    init_style(out_path, required_families, force)
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawAnchors {
    required: Option<Vec<toml::Value>>,
    locked: Option<BTreeMap<String, toml::Value>>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawEval {
    max_clone_iou: Option<f64>,
    min_silhouette_fill: Option<f64>,
    max_silhouette_fill: Option<f64>,
    critic_cmd: Option<String>,
    min_critic_score: Option<f64>,
}

/// Load and strictly validate `style.toml`. Returns `Ok(None)` when `path` is `None` or missing.
pub fn load_style(path: Option<&Path>) -> Result<Option<StyleContract>, StyleError> {
    let Some(p) = path else {
        return Ok(None);
    };
    if !p.is_file() {
        return Ok(None);
    }
    let raw = fs::read_to_string(p).map_err(|source| StyleError::Io {
        path: p.to_path_buf(),
        source,
    })?;
    let clean = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
    let label = p
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("style.toml");

    let table: toml::Table = toml::from_str(clean).map_err(|e| StyleError::Toml {
        path: p.to_path_buf(),
        message: e.to_string(),
    })?;

    let bad: Vec<String> = table
        .keys()
        .filter(|k| !CONTRACT_SECTIONS.contains(&k.as_str()))
        .cloned()
        .collect();
    if !bad.is_empty() {
        let mut allowed: Vec<&str> = CONTRACT_SECTIONS.to_vec();
        allowed.sort_unstable();
        return Err(StyleError::Invalid(format!(
            "style contract {label}: unknown section(s) {bad:?}; allowed: {allowed:?}"
        )));
    }

    let meta = section_to_json_map(table.get("meta"), label, "meta")?;
    let status = meta
        .get("status")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| {
            if meta.contains_key("status") {
                None
            } else {
                Some("draft".to_string())
            }
        });
    match status.as_deref() {
        Some("draft" | "locked") => {}
        _ => {
            let bad_val = meta.get("status").cloned().unwrap_or(Value::Null);
            return Err(StyleError::Invalid(format!(
                "style contract [meta].status: expected 'draft' or 'locked', got {bad_val}"
            )));
        }
    }

    let proportions = section_to_json_map(table.get("proportions"), label, "proportions")?;
    let palette = section_to_json_map(table.get("palette"), label, "palette")?;

    let anchors = if let Some(anc_val) = table.get("anchors") {
        let raw_anc: RawAnchors =
            anc_val
                .clone()
                .try_into()
                .map_err(|e: toml::de::Error| StyleError::Toml {
                    path: p.to_path_buf(),
                    message: format!("[anchors]: {e}"),
                })?;
        let mut required = Vec::new();
        for item in raw_anc.required.unwrap_or_default() {
            match item.as_str() {
                Some(s) if !s.trim().is_empty() => required.push(s.to_string()),
                _ => {
                    return Err(StyleError::Invalid(
                        "style contract [anchors].required: expected a list of family names"
                            .to_string(),
                    ));
                }
            }
        }
        let mut locked = BTreeMap::new();
        for (k, v) in raw_anc.locked.unwrap_or_default() {
            match v.as_str() {
                Some(s) if !k.trim().is_empty() && !s.trim().is_empty() => {
                    locked.insert(k, s.to_string());
                }
                _ => {
                    return Err(StyleError::Invalid(
                        "style contract [anchors.locked]: expected family = 'path-or-collection/variant'"
                            .to_string(),
                    ));
                }
            }
        }
        StyleAnchors { required, locked }
    } else {
        StyleAnchors::default()
    };

    let mut eval = StyleEvalConfig::default();
    if let Some(eval_val) = table.get("eval") {
        let raw_eval: RawEval =
            eval_val
                .clone()
                .try_into()
                .map_err(|e: toml::de::Error| StyleError::Toml {
                    path: p.to_path_buf(),
                    message: format!("[eval]: {e}"),
                })?;
        if let Some(v) = raw_eval.max_clone_iou {
            eval.max_clone_iou = v;
        }
        if let Some(v) = raw_eval.min_silhouette_fill {
            eval.min_silhouette_fill = v;
        }
        if let Some(v) = raw_eval.max_silhouette_fill {
            eval.max_silhouette_fill = v;
        }
        if let Some(v) = raw_eval.critic_cmd {
            eval.critic_cmd = Some(v);
        }
        if let Some(v) = raw_eval.min_critic_score {
            eval.min_critic_score = v;
        }
    }

    Ok(Some(StyleContract {
        path: p.to_string_lossy().into_owned(),
        meta,
        proportions,
        palette,
        anchors,
        eval,
    }))
}

/// Alias for [`load_style`].
pub fn load_contract(path: Option<&Path>) -> Result<Option<StyleContract>, StyleError> {
    load_style(path)
}

fn section_to_json_map(
    val: Option<&toml::Value>,
    label: &str,
    section: &str,
) -> Result<Map<String, Value>, StyleError> {
    let Some(v) = val else {
        return Ok(Map::new());
    };
    let toml::Value::Table(tbl) = v else {
        return Err(StyleError::Invalid(format!(
            "style contract {label}: [{section}] must be a table"
        )));
    };
    let json_val = serde_json::to_value(tbl).map_err(|e| StyleError::Invalid(e.to_string()))?;
    match json_val {
        Value::Object(m) => Ok(m),
        _ => Ok(Map::new()),
    }
}

/// List every dotted key in a parsed style contract whose string still contains `"TODO"`
/// (case-insensitive), skipping top-level `"path"`.
pub fn find_todos(val: &Value) -> Vec<String> {
    let mut hits = Vec::new();
    collect_todos(val, "", &mut hits);
    hits
}

fn collect_todos(val: &Value, prefix: &str, hits: &mut Vec<String>) {
    match val {
        Value::Object(map) => {
            for (k, v) in map {
                if k == "path" && prefix.is_empty() {
                    continue;
                }
                let key = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                collect_todos(v, &key, hits);
            }
        }
        Value::Array(arr) => {
            for (i, v) in arr.iter().enumerate() {
                collect_todos(v, &format!("{prefix}[{i}]"), hits);
            }
        }
        Value::String(s) => {
            if s.to_ascii_uppercase().contains("TODO") {
                hits.push(prefix.to_string());
            }
        }
        _ => {}
    }
}

// --- Golden anchors & readiness ---------------------------------------------

/// Resolve a family's golden anchor from `profile.family(name).anchor` or `contract.anchors.locked`.
pub fn resolve_anchor(
    profile: &Profile,
    family_name: &str,
    contract: Option<&StyleContract>,
    cat: Option<&Catalog>,
) -> Result<Option<AnchorInfo>, StyleError> {
    let fam = profile.family(family_name);
    let ref_str = fam
        .anchor
        .clone()
        .or_else(|| contract.and_then(|c| c.anchors.locked.get(family_name).cloned()));
    let Some(raw_ref) = ref_str else {
        return Ok(None);
    };

    let (anchor_dir, recipe_path) =
        if let (Some(caps), Some(c)) = (catalog_ref_re().captures(raw_ref.trim()), cat) {
            let dir = c.variant_dir(&caps[1], &caps[2])?;
            let rec = dir.join("recipe.json");
            (dir, rec)
        } else {
            let p = Path::new(&raw_ref);
            let resolved = if p.is_absolute() {
                normalize_path(p)
            } else {
                normalize_path(&profile.root.join(p))
            };
            let is_json = resolved
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("json"));
            if is_json {
                let dir = resolved
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .to_path_buf();
                (dir, resolved)
            } else {
                let rec = resolved.join("recipe.json");
                (resolved, rec)
            }
        };

    let exists = recipe_path.is_file();
    let sheet_cand = anchor_dir.join("sheet.png");
    let sheet_path = sheet_cand
        .is_file()
        .then(|| sheet_cand.to_string_lossy().into_owned());
    let sil_path = [
        anchor_dir.join("silhouette.png"),
        anchor_dir.join("renders").join("silhouette.png"),
    ]
    .into_iter()
    .find(|p| p.is_file())
    .map(|p| p.to_string_lossy().into_owned());
    let rep_path = anchor_dir.join("report.json");
    let rep = if rep_path.is_file() {
        catalog::read_json(&rep_path)?
    } else {
        None
    };
    let recipe = if exists {
        catalog::read_json(&recipe_path)?
    } else {
        None
    };
    let stats = rep
        .as_ref()
        .and_then(|r| r.as_object())
        .and_then(|o| o.get("stats"))
        .cloned();

    Ok(Some(AnchorInfo {
        family: family_name.to_string(),
        anchor_ref: raw_ref,
        dir: Some(anchor_dir.to_string_lossy().into_owned()),
        recipe_path: Some(recipe_path.to_string_lossy().into_owned()),
        sheet_path,
        silhouette_path: sil_path,
        exists,
        recipe,
        stats,
    }))
}

/// Copy a catalog variant's recipe, sheet, stats, and silhouette into a persistent anchor folder
/// and record it in `style.toml` when a contract exists.
pub fn lock_anchor(
    cat: &Catalog,
    profile: &Profile,
    family_name: &str,
    collection: &str,
    vid: &str,
    out_dir: Option<&Path>,
) -> Result<LockAnchorResult, StyleError> {
    let col = cat.collection(collection)?;
    let col_family = col.get("family").and_then(Value::as_str).unwrap_or("");
    if col_family != family_name {
        return Err(StyleError::Catalog(CatalogError::Invalid(format!(
            "{collection} is family {col_family:?}, expected {family_name:?}"
        ))));
    }
    let vdir = cat.variant_dir(collection, vid)?;
    if !vdir.join("recipe.json").is_file() {
        return Err(StyleError::Catalog(CatalogError::Invalid(format!(
            "no built variant {vid} in {collection}"
        ))));
    }

    let dest = match out_dir {
        Some(p) => absolutize_path(p),
        None => absolutize_path(&profile.root.join("anchors").join(family_name)),
    };
    fs::create_dir_all(&dest).map_err(|source| StyleError::Io {
        path: dest.clone(),
        source,
    })?;

    let mut copied = Vec::new();
    for fname in ["recipe.json", "sheet.png", "report.json", "parts.json"] {
        let src = vdir.join(fname);
        if src.is_file() {
            let dst = dest.join(fname);
            fs::copy(&src, &dst).map_err(|source| StyleError::Io { path: dst, source })?;
            copied.push(fname.to_string());
        }
    }
    let sil = vdir.join("renders").join("silhouette.png");
    if sil.is_file() {
        let dst = dest.join("silhouette.png");
        fs::copy(&sil, &dst).map_err(|source| StyleError::Io { path: dst, source })?;
        copied.push("silhouette.png".to_string());
    }

    let rep = catalog::read_json_or(&vdir.join("report.json"), json!({}))?;
    let mesh_hash = rep
        .get("mesh_hash")
        .cloned()
        .filter(|v| !v.is_null())
        .or_else(|| {
            rep.get("stats")
                .and_then(|s| s.get("mesh_hash"))
                .cloned()
                .filter(|v| !v.is_null())
        })
        .unwrap_or(Value::Null);
    let meta = json!({
        "family": family_name,
        "collection": collection,
        "variant": vid,
        "mesh_hash": mesh_hash,
        "locked_at": catalog::now(),
        "files": copied,
    });
    catalog::write_json(&dest.join("anchor.json"), &meta)?;

    let root_abs = absolutize_path(&profile.root);
    let rel_ref = match dest.strip_prefix(&root_abs) {
        Ok(rel) => path_to_posix(rel),
        Err(_) => dest.to_string_lossy().into_owned(),
    };

    let mut updated_contract = false;
    if let Some(contract_path) = profile.style.contract.as_ref()
        && contract_path.is_file()
    {
        set_contract_anchor(contract_path, family_name, &rel_ref)?;
        updated_contract = true;
    }

    Ok(LockAnchorResult {
        family: family_name.to_string(),
        dest: dest.to_string_lossy().into_owned(),
        anchor_ref: rel_ref,
        files: copied,
        updated_contract,
    })
}

fn set_contract_anchor(
    contract_path: &Path,
    family_name: &str,
    rel_ref: &str,
) -> Result<(), StyleError> {
    let raw = fs::read_to_string(contract_path).map_err(|source| StyleError::Io {
        path: contract_path.to_path_buf(),
        source,
    })?;
    let mut lines: Vec<String> = raw.lines().map(str::to_string).collect();
    let encoded = serde_json::to_string(rel_ref).unwrap_or_else(|_| format!("{rel_ref:?}"));
    let entry = format!("{family_name} = {encoded}");

    let header_idx = lines.iter().position(|ln| ln.trim() == "[anchors.locked]");

    match header_idx {
        None => {
            lines.push(String::new());
            lines.push("[anchors.locked]".to_string());
            lines.push(entry);
        }
        Some(h_idx) => {
            let end_idx = lines
                .iter()
                .enumerate()
                .skip(h_idx + 1)
                .find(|(_, ln)| ln.trim_start().starts_with('['))
                .map(|(idx, _)| idx)
                .unwrap_or(lines.len());
            let pat = Regex::new(&format!(r"^\s*{}\s*=", regex::escape(family_name)))
                .expect("valid anchor key regex");
            let mut replaced = false;
            for line in &mut lines[h_idx + 1..end_idx] {
                if pat.is_match(line) {
                    *line = entry.clone();
                    replaced = true;
                    break;
                }
            }
            if !replaced {
                lines.insert(end_idx, entry);
            }
        }
    }

    let mut out = lines.join("\n");
    out.push('\n');
    fs::write(contract_path, out.as_bytes()).map_err(|source| StyleError::Io {
        path: contract_path.to_path_buf(),
        source,
    })?;
    Ok(())
}

/// Check whether the project's style contract, art bibles, and required golden anchors are ready.
pub fn readiness(profile: &Profile, cat: Option<&Catalog>) -> Result<ReadinessReport, StyleError> {
    let contract_path = profile.style.contract.as_deref();
    let contract = load_style(contract_path)?;
    let mut issues = Vec::new();
    let mut todos = Vec::new();

    match (contract_path, &contract) {
        (None, _) => {
            issues.push(
                "no [style].contract configured in profile.toml (run `foundry style init`)"
                    .to_string(),
            );
        }
        (Some(cp), None) => {
            issues.push(format!(
                "style contract file missing: {} (run `foundry style init`)",
                cp.display()
            ));
        }
        (Some(_), Some(c)) => {
            todos = c.find_todos();
            for t in &todos {
                issues.push(format!("unfilled placeholder in style contract: {t}"));
            }
            if c.status() != "locked" {
                issues.push(
                    "style contract [meta].status is 'draft' (set status = 'locked' once finalized)"
                        .to_string(),
                );
            }
        }
    }

    let missing_bibles: Vec<String> = profile
        .style
        .bible
        .iter()
        .filter(|p| !p.is_file())
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    for mb in &missing_bibles {
        issues.push(format!("missing art bible file: {mb}"));
    }

    let req_list: Vec<String> = contract
        .as_ref()
        .map(|c| c.anchors.required.clone())
        .unwrap_or_default();
    let mut required_anchors = BTreeMap::new();
    for fam_name in &req_list {
        let anc = resolve_anchor(profile, fam_name, contract.as_ref(), cat)?;
        match anc {
            None => {
                required_anchors.insert(
                    fam_name.clone(),
                    RequiredAnchorStatus {
                        locked: false,
                        exists: false,
                        has_sheet: false,
                        anchor_ref: None,
                    },
                );
                issues.push(format!(
                    "required golden anchor missing for family {fam_name:?} \
                     (run `foundry style anchor {fam_name} <collection> <variant>`)"
                ));
            }
            Some(a) if !a.exists => {
                let rec_p = a.recipe_path.clone().unwrap_or_default();
                required_anchors.insert(
                    fam_name.clone(),
                    RequiredAnchorStatus {
                        locked: true,
                        exists: false,
                        has_sheet: false,
                        anchor_ref: Some(a.anchor_ref),
                    },
                );
                issues.push(format!(
                    "golden anchor for {fam_name:?} points to missing recipe: {rec_p}"
                ));
            }
            Some(a) => {
                required_anchors.insert(
                    fam_name.clone(),
                    RequiredAnchorStatus {
                        locked: true,
                        exists: true,
                        has_sheet: a.sheet_path.is_some(),
                        anchor_ref: Some(a.anchor_ref),
                    },
                );
            }
        }
    }

    let mut all_fams = BTreeSet::new();
    for k in profile.families.keys() {
        all_fams.insert(k.clone());
    }
    for k in &req_list {
        all_fams.insert(k.clone());
    }
    let req_set: BTreeSet<&str> = req_list.iter().map(String::as_str).collect();
    let mut families = BTreeMap::new();
    for fam_name in all_fams {
        let fam = profile.family(&fam_name);
        let anc = resolve_anchor(profile, &fam_name, contract.as_ref(), cat)?;
        let anchor_locked = anc.as_ref().is_some_and(|a| a.exists);
        let anchor_ref = anc.map(|a| a.anchor_ref);
        families.insert(
            fam_name.clone(),
            FamilyReadiness {
                approval: fam.approval,
                required: req_set.contains(fam_name.as_str()),
                anchor_locked,
                anchor_ref,
            },
        );
    }

    Ok(ReadinessReport {
        ready: issues.is_empty(),
        contract_path: contract_path.map(|p| p.to_string_lossy().into_owned()),
        contract_exists: contract.is_some(),
        contract_status: contract
            .as_ref()
            .map(|c| c.status().to_string())
            .unwrap_or_else(|| "missing".to_string()),
        todos,
        missing_bibles,
        required_anchors,
        families,
        issues,
    })
}

pub fn status_text(report: &ReadinessReport) -> String {
    let head = if report.ready {
        "READY".to_string()
    } else {
        format!("NOT READY ({} blocker(s))", report.issues.len())
    };
    let mut lines = vec![
        format!("style status: {head}"),
        format!(
            "  contract: {} [{}]",
            report.contract_path.as_deref().unwrap_or("(none)"),
            report.contract_status
        ),
    ];
    if !report.families.is_empty() {
        lines.push("  families:".to_string());
        for (fam, info) in &report.families {
            let req = if info.required {
                "required"
            } else {
                "optional"
            };
            let anc = if info.anchor_locked {
                format!("anchor={}", info.anchor_ref.as_deref().unwrap_or_default())
            } else {
                format!("anchor=MISSING ({req})")
            };
            lines.push(format!(
                "    {fam:<14} approval={:<5}  {anc}",
                info.approval
            ));
        }
    }
    if !report.issues.is_empty() {
        lines.push("  blockers:".to_string());
        for issue in &report.issues {
            lines.push(format!("    - {issue}"));
        }
    }
    lines.join("\n")
}

// --- Tier-1 silhouette math & Tier-2 critic evals ---------------------------

/// Extract fill ratio, bounding-box aspect ratio, ink height in pixels, and a normalized
/// `64x64` binary silhouette mask from a silhouette PNG (dark ink on white background).
pub fn silhouette_mask(path: &Path) -> Result<SilhouetteMask, StyleError> {
    let im = image::open(path)
        .map_err(|source| StyleError::Image {
            path: path.to_path_buf(),
            source,
        })?
        .to_luma8();
    let (w, h) = im.dimensions();
    let mut inv = GrayImage::new(w, h);
    let mut ink = 0usize;
    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0u32;
    let mut max_y = 0u32;

    for y in 0..h {
        for x in 0..w {
            let v = 255u8.saturating_sub(im.get_pixel(x, y).0[0]);
            inv.put_pixel(x, y, Luma([v]));
            if v > 127 {
                ink += 1;
            }
            if v > 0 {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x + 1);
                max_y = max_y.max(y + 1);
            }
        }
    }

    let total = (w as usize).saturating_mul(h as usize).max(1);
    let fill_ratio = (ink as f64) / (total as f64);

    if min_x == u32::MAX {
        return Ok(SilhouetteMask {
            fill_ratio,
            bbox_aspect: 0.0,
            ink_height_px: 0,
            width: w,
            height: h,
            bits: vec![0u8; (SIL_GRID * SIL_GRID) as usize],
        });
    }

    let bw = max_x - min_x;
    let bh = max_y - min_y;
    let crop = imageops::crop_imm(&inv, min_x, min_y, bw, bh).to_image();
    let scale = (SIL_GRID as f64) / (bw.max(bh) as f64);
    let nw = round_half_even_u32((bw as f64) * scale).clamp(1, SIL_GRID);
    let nh = round_half_even_u32((bh as f64) * scale).clamp(1, SIL_GRID);
    let resized = resize_inv_box(&crop, nw, nh);

    let mut canvas = GrayImage::from_pixel(SIL_GRID, SIL_GRID, Luma([0]));
    let ox = (SIL_GRID - nw) / 2;
    let oy = (SIL_GRID - nh) / 2;
    for y in 0..nh {
        for x in 0..nw {
            canvas.put_pixel(ox + x, oy + y, *resized.get_pixel(x, y));
        }
    }

    let mut bits = Vec::with_capacity((SIL_GRID * SIL_GRID) as usize);
    for y in 0..SIL_GRID {
        for x in 0..SIL_GRID {
            bits.push(u8::from(canvas.get_pixel(x, y).0[0] > 127));
        }
    }

    let bbox_aspect = (bh as f64) / (bw.max(1) as f64);
    Ok(SilhouetteMask {
        fill_ratio,
        bbox_aspect,
        ink_height_px: bh,
        width: w,
        height: h,
        bits,
    })
}

/// Intersection-over-Union of two equal-length binary silhouette masks.
pub fn mask_iou(a: &[u8], b: &[u8]) -> f64 {
    let mut inter = 0usize;
    let mut union = 0usize;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x != 0 && y != 0 {
            inter += 1;
        }
        if x != 0 || y != 0 {
            union += 1;
        }
    }
    if union == 0 {
        0.0
    } else {
        (inter as f64) / (union as f64)
    }
}

/// Symmetric Hausdorff edge distance (in `SIL_GRID` pixels) between boundary pixels of two masks.
pub fn mask_hausdorff_distance(a: &[u8], b: &[u8]) -> f64 {
    let edges_a = mask_boundary_points(a, SIL_GRID);
    let edges_b = mask_boundary_points(b, SIL_GRID);
    match (edges_a.is_empty(), edges_b.is_empty()) {
        (true, true) => 0.0,
        (true, false) | (false, true) => SIL_GRID as f64,
        (false, false) => {
            let dab = directed_hausdorff(&edges_a, &edges_b);
            let dba = directed_hausdorff(&edges_b, &edges_a);
            dab.max(dba)
        }
    }
}

fn mask_boundary_points(bits: &[u8], grid: u32) -> Vec<(i32, i32)> {
    let n = grid as usize;
    if bits.len() < n * n {
        return Vec::new();
    }
    let mut pts = Vec::new();
    for y in 0..n {
        for x in 0..n {
            if bits[y * n + x] == 0 {
                continue;
            }
            let is_edge = x == 0
                || y == 0
                || x + 1 == n
                || y + 1 == n
                || bits[y * n + (x - 1)] == 0
                || bits[y * n + (x + 1)] == 0
                || bits[(y - 1) * n + x] == 0
                || bits[(y + 1) * n + x] == 0;
            if is_edge {
                pts.push((x as i32, y as i32));
            }
        }
    }
    pts
}

fn directed_hausdorff(from: &[(i32, i32)], to: &[(i32, i32)]) -> f64 {
    let mut max_min_sq = 0i32;
    for &(ax, ay) in from {
        let mut min_sq = i32::MAX;
        for &(bx, by) in to {
            let dx = ax - bx;
            let dy = ay - by;
            let d2 = dx * dx + dy * dy;
            if d2 < min_sq {
                min_sq = d2;
            }
        }
        if min_sq > max_min_sq {
            max_min_sq = min_sq;
        }
    }
    (max_min_sq as f64).sqrt()
}

fn resize_inv_box(src: &GrayImage, dst_w: u32, dst_h: u32) -> GrayImage {
    let dst_w = dst_w.max(1);
    let dst_h = dst_h.max(1);
    let (sw, sh) = src.dimensions();
    if sw == dst_w && sh == dst_h {
        return src.clone();
    }
    if dst_w >= sw && dst_h >= sh {
        return imageops::resize(src, dst_w, dst_h, FilterType::Nearest);
    }
    let mut dst = GrayImage::new(dst_w, dst_h);
    let scale_x = (sw as f64) / (dst_w as f64);
    let scale_y = (sh as f64) / (dst_h as f64);
    for dy in 0..dst_h {
        let y0 = (dy as f64) * scale_y;
        let y1 = ((dy + 1) as f64) * scale_y;
        let iy0 = (y0.floor() as u32).min(sh - 1);
        let iy1 = (y1.ceil() as u32).min(sh);
        for dx in 0..dst_w {
            let x0 = (dx as f64) * scale_x;
            let x1 = ((dx + 1) as f64) * scale_x;
            let ix0 = (x0.floor() as u32).min(sw - 1);
            let ix1 = (x1.ceil() as u32).min(sw);
            let mut sum = 0.0f64;
            let mut wsum = 0.0f64;
            for sy in iy0..iy1 {
                let wy = ((sy as f64 + 1.0).min(y1) - (sy as f64).max(y0)).max(0.0);
                for sx in ix0..ix1 {
                    let wx = ((sx as f64 + 1.0).min(x1) - (sx as f64).max(x0)).max(0.0);
                    let w = wx * wy;
                    sum += (src.get_pixel(sx, sy).0[0] as f64) * w;
                    wsum += w;
                }
            }
            let v = if wsum > 0.0 {
                (sum / wsum).round().clamp(0.0, 255.0) as u8
            } else {
                0
            };
            dst.put_pixel(dx, dy, Luma([v]));
        }
    }
    dst
}

fn far_view(views: &BTreeMap<String, ViewConfig>) -> Option<(&str, &ViewConfig)> {
    views
        .iter()
        .max_by(|a, b| a.1.distance.total_cmp(&b.1.distance))
        .map(|(k, v)| (k.as_str(), v))
}

fn run_critic(cmd_str: &str, payload: &Value, cwd: &Path) -> Result<Value, StyleError> {
    let bytes = serde_json::to_vec(payload).map_err(|e| StyleError::Critic(e.to_string()))?;
    let mut cmd = shell_command(cmd_str, cwd);
    let out = run_process_with_timeout(&mut cmd, Some(&bytes), DEFAULT_CRITIC_TIMEOUT)
        .map_err(|e| StyleError::Critic(format!("critic failed to spawn: {e}")))?;
    if out.timed_out {
        return Err(StyleError::Critic(format!(
            "critic timed out after {:.0} s",
            DEFAULT_CRITIC_TIMEOUT.as_secs_f64()
        )));
    }
    if out.status != 0 {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let tail_src = if stderr.trim().is_empty() {
            stdout.trim()
        } else {
            stderr.trim()
        };
        return Err(StyleError::Critic(format!(
            "critic failed (exit {}): {}",
            out.status,
            tail_chars(tail_src, 300)
        )));
    }
    let parsed: Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| StyleError::Critic(format!("critic did not return valid JSON: {e}")))?;
    let obj = parsed.as_object().ok_or_else(|| {
        StyleError::Critic("critic JSON must include 'score' (float) and 'passed' (bool)".into())
    })?;
    if !obj.get("score").is_some_and(Value::is_number)
        || !obj.get("passed").is_some_and(Value::is_boolean)
    {
        return Err(StyleError::Critic(
            "critic JSON must include 'score' (float) and 'passed' (bool)".into(),
        ));
    }
    Ok(parsed)
}

fn shell_command(cmd_str: &str, cwd: &Path) -> Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let mut c = Command::new("cmd");
        c.raw_arg(format!("/S /C \"{cmd_str}\""));
        c.current_dir(cwd);
        c
    }
    #[cfg(not(windows))]
    {
        let mut c = Command::new("sh");
        c.arg("-c").arg(cmd_str);
        c.current_dir(cwd);
        c
    }
}

/// Context passed to [`evaluate_variant`] for per-variant Tier-1/Tier-2 evaluation.
pub struct VariantEvalContext<'a> {
    pub collection: &'a str,
    pub family_name: &'a str,
    pub profile: &'a Profile,
    pub family: &'a Family,
    pub contract: Option<&'a StyleContract>,
    pub eval_cfg: &'a StyleEvalConfig,
    pub anchor: Option<&'a AnchorInfo>,
    pub anchor_bits: Option<&'a [u8]>,
    pub critic_cmd: Option<&'a str>,
}

pub type VariantEvalOutcome = (VariantEval, Option<Vec<u8>>, Option<String>);

/// Evaluate a single variant directory for Tier-1 build/silhouette checks and optional Tier-2
/// vision critic.
pub fn evaluate_variant(
    vid: &str,
    vdir: &Path,
    ctx: &VariantEvalContext<'_>,
) -> Result<VariantEvalOutcome, StyleError> {
    let collection = ctx.collection;
    let fam_name = ctx.family_name;
    let profile = ctx.profile;
    let fam = ctx.family;
    let contract = ctx.contract;
    let eval_cfg = ctx.eval_cfg;
    let anchor = ctx.anchor;
    let anchor_bits = ctx.anchor_bits;
    let effective_critic = ctx.critic_cmd;
    let rep = catalog::read_json(&vdir.join("report.json"))?;
    let mut checks = Vec::new();
    let mut metrics = Map::new();
    let mut mask_bits: Option<Vec<u8>> = None;
    let mut mesh_hash: Option<String> = None;

    match &rep {
        None => {
            checks.push(json!({
                "check": "built",
                "ok": false,
                "fix": "variant is not built; run `foundry round build`",
            }));
        }
        Some(rep_val) => {
            let bad_rules = catalog::failed_rules(rep_val);
            let rule_fixes: Vec<String> = rep_val
                .get("rules")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter(|r| !r.get("ok").and_then(Value::as_bool).unwrap_or(false))
                        .map(|r| {
                            r.get("fix")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                                .or_else(|| r.get("rule").and_then(Value::as_str))
                                .unwrap_or("rule")
                                .to_string()
                        })
                        .collect()
                })
                .unwrap_or_default();
            let build_ok = rep_val.get("ok").and_then(Value::as_bool).unwrap_or(false);
            let value_field = if bad_rules.is_empty() {
                json!("pass")
            } else {
                json!(bad_rules)
            };
            checks.push(json!({
                "check": "build_rules",
                "ok": build_ok,
                "value": value_field,
                "fix": rule_fixes.join("; "),
            }));

            let st = rep_val.get("stats").and_then(Value::as_object);
            if let Some(mh) = st
                .and_then(|s| s.get("mesh_hash"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                mesh_hash = Some(mh.to_string());
            }

            let sil_path = vdir.join("renders").join("silhouette.png");
            if sil_path.is_file() {
                let mask = silhouette_mask(&sil_path)?;
                let fill_r = round_n(mask.fill_ratio, 4);
                let aspect_r = round_n(mask.bbox_aspect, 3);
                metrics.insert("silhouette_fill".to_string(), json!(fill_r));
                metrics.insert("silhouette_aspect".to_string(), json!(aspect_r));

                let lo = eval_cfg.min_silhouette_fill;
                let hi = eval_cfg.max_silhouette_fill;
                checks.push(json!({
                    "check": "silhouette_fill",
                    "ok": mask.fill_ratio >= lo && mask.fill_ratio <= hi,
                    "value": fill_r,
                    "limit": [lo, hi],
                    "fix": "silhouette is too sparse or fills the whole frame: adjust proportions or family extent",
                }));

                if let (Some(need_px), Some((fname, fv))) =
                    (fam.min_silhouette_px, far_view(&profile.views))
                {
                    let extent = fam.extent.filter(|&e| e > 0.0).unwrap_or_else(|| {
                        let max_dim = st
                            .and_then(|s| s.get("size"))
                            .and_then(Value::as_array)
                            .map(|arr| arr.iter().filter_map(Value::as_f64).fold(0.0_f64, f64::max))
                            .filter(|&m| m > 0.0)
                            .unwrap_or(1.0);
                        max_dim * 1.15
                    });
                    let scale = sheet::silhouette_scale(
                        extent,
                        mask.width,
                        fv.distance,
                        fv.fov,
                        fv.screen_h,
                    );
                    let far_px = round_n((mask.ink_height_px as f64) * scale, 1);
                    metrics.insert(format!("far_px_{fname}"), json!(far_px));
                    let dist_str = fmt_g(fv.distance);
                    checks.push(json!({
                        "check": "min_silhouette_px",
                        "ok": far_px >= (need_px as f64),
                        "value": far_px,
                        "limit": need_px,
                        "fix": format!("silhouette at {fname} ({dist_str} m) is {far_px} px tall (< {need_px} px): enlarge primary mass"),
                    }));
                }

                if let Some(abits) = anchor_bits {
                    let iou = round_n(mask_iou(&mask.bits, abits), 3);
                    metrics.insert("anchor_iou".to_string(), json!(iou));
                }

                mask_bits = Some(mask.bits);
            }
        }
    }

    let tier1_ok = checks
        .iter()
        .all(|c| c.get("ok").and_then(Value::as_bool).unwrap_or(false));
    if tier1_ok && let Some(critic) = effective_critic.filter(|s| !s.trim().is_empty()) {
        let sheet_path = vdir.join("sheet.png");
        let rec_path = vdir.join("recipe.json");
        let recipe_val = if rec_path.is_file() {
            catalog::read_json(&rec_path)?
        } else {
            None
        };
        let payload = json!({
            "collection": collection,
            "family": fam_name,
            "variant": vid,
            "sheet": sheet_path.is_file().then(|| sheet_path.to_string_lossy().into_owned()),
            "anchor_sheet": anchor.and_then(|a| a.sheet_path.clone()),
            "anchor_recipe": anchor.and_then(|a| a.recipe.clone()),
            "recipe": recipe_val,
            "style_contract": contract.map(StyleContract::to_json),
            "style_rules": profile.style.rules,
            "stats": rep.as_ref().and_then(|r| r.get("stats")).cloned(),
        });

        match run_critic(critic, &payload, &profile.root) {
            Ok(cres) => {
                let score = cres.get("score").and_then(Value::as_f64).unwrap_or(0.0);
                let passed = cres.get("passed").and_then(Value::as_bool).unwrap_or(false);
                let min_score = eval_cfg.min_critic_score;
                let cok = passed && score >= min_score;
                let score_r = round_n(score, 3);
                metrics.insert("critic_score".to_string(), json!(score_r));
                let summary = cres
                    .get("summary")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let fix = if cok {
                    String::new()
                } else {
                    cres.get("fixes")
                        .and_then(Value::as_array)
                        .map(|arr| {
                            arr.iter()
                                .filter_map(Value::as_str)
                                .collect::<Vec<_>>()
                                .join("; ")
                        })
                        .unwrap_or_default()
                };
                checks.push(json!({
                    "check": "vision_critic",
                    "ok": cok,
                    "value": score_r,
                    "limit": min_score,
                    "summary": summary,
                    "fix": fix,
                }));
            }
            Err(e) => {
                checks.push(json!({
                    "check": "vision_critic",
                    "ok": false,
                    "fix": e.to_string(),
                }));
            }
        }
    }

    let ok = checks
        .iter()
        .all(|c| c.get("ok").and_then(Value::as_bool).unwrap_or(false));
    Ok((
        VariantEval {
            id: vid.to_string(),
            ok,
            duplicate_of: None,
            checks,
            metrics,
        },
        mask_bits,
        mesh_hash,
    ))
}

/// Run Tier-1 deterministic style checks, round-level diversity check, and optional Tier-2
/// vision critic on a round. When `auto_approve` is true, records `'use'`/`'cut'` verdicts for
/// `approval == "eval"` families only.
pub fn eval_round(
    cat: &Catalog,
    profile: &Profile,
    collection: &str,
    n: Option<u32>,
    auto_approve: bool,
    critic_cmd: Option<&str>,
) -> Result<EvalReport, StyleError> {
    let col = cat.collection(collection)?;
    let fam_name = col
        .get("family")
        .and_then(Value::as_str)
        .ok_or_else(|| CatalogError::Invalid(format!("{collection}: missing family")))?
        .to_string();
    let fam = profile.family(&fam_name);
    if auto_approve && fam.approval != "eval" {
        return Err(StyleError::Catalog(CatalogError::Invalid(format!(
            "family {fam_name:?} uses approval = {:?}; --auto-approve is only allowed for \
             approval = 'eval' families (use `foundry round submit {collection}` and `foundry review` instead)",
            fam.approval
        ))));
    }

    let nums = cat.rounds(collection)?;
    let rn = match n {
        Some(num) => num,
        None => *nums
            .last()
            .ok_or_else(|| CatalogError::Invalid(format!("{collection} has no rounds yet")))?,
    };
    let rdata = cat.round(collection, rn)?;
    let contract = load_style(profile.style.contract.as_deref())?;
    let eval_cfg = contract
        .as_ref()
        .map(|c| c.eval.clone())
        .unwrap_or_default();
    let effective_critic = critic_cmd
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .or_else(|| eval_cfg.critic_cmd.clone());
    let anchor = resolve_anchor(profile, &fam_name, contract.as_ref(), Some(cat))?;
    let anchor_bits = match anchor.as_ref().and_then(|a| a.silhouette_path.as_deref()) {
        Some(sp) => Some(silhouette_mask(Path::new(sp))?.bits),
        None => None,
    };

    let variant_ids: Vec<String> = rdata
        .get("variants")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

    let mut variants_out = Vec::with_capacity(variant_ids.len());
    let mut masks: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut hashes: BTreeMap<String, String> = BTreeMap::new();

    let eval_ctx = VariantEvalContext {
        collection,
        family_name: &fam_name,
        profile,
        family: &fam,
        contract: contract.as_ref(),
        eval_cfg: &eval_cfg,
        anchor: anchor.as_ref(),
        anchor_bits: anchor_bits.as_deref(),
        critic_cmd: effective_critic.as_deref(),
    };

    for vid in &variant_ids {
        let vdir = cat.variant_dir(collection, vid)?;
        let (veval, mbits, mhash) = evaluate_variant(vid, &vdir, &eval_ctx)?;
        if let Some(bits) = mbits {
            masks.insert(vid.clone(), bits);
        }
        if let Some(h) = mhash {
            hashes.insert(vid.clone(), h);
        }
        variants_out.push(veval);
    }

    // Round-level diversity check (near-clones)
    let max_iou = eval_cfg.max_clone_iou;
    let mut duplicates = Vec::new();
    for i in 0..variants_out.len() {
        if !variants_out[i].ok {
            continue;
        }
        let a_id = variants_out[i].id.clone();
        for item in variants_out.iter_mut().skip(i + 1) {
            if !item.ok || item.duplicate_of.is_some() {
                continue;
            }
            let b_id = item.id.clone();
            if let (Some(ma), Some(mb)) = (masks.get(&a_id), masks.get(&b_id)) {
                let sim = round_n(mask_iou(ma, mb), 3);
                if sim > max_iou {
                    duplicates.push(DuplicateInfo {
                        a: a_id.clone(),
                        b: b_id.clone(),
                        iou: sim,
                        kind: "silhouette".to_string(),
                    });
                    item.duplicate_of = Some(a_id.clone());
                    item.ok = false;
                    item.checks.push(json!({
                        "check": "diversity",
                        "ok": false,
                        "value": sim,
                        "limit": max_iou,
                        "fix": format!("silhouette is a near-clone of {a_id} (IoU {sim} > {max_iou}): vary primary outline or proportions"),
                    }));
                }
            } else if let (Some(ha), Some(hb)) = (hashes.get(&a_id), hashes.get(&b_id))
                && ha == hb
            {
                duplicates.push(DuplicateInfo {
                    a: a_id.clone(),
                    b: b_id.clone(),
                    iou: 1.0,
                    kind: "mesh_hash".to_string(),
                });
                item.duplicate_of = Some(a_id.clone());
                item.ok = false;
                item.checks.push(json!({
                    "check": "diversity",
                    "ok": false,
                    "value": 1.0,
                    "limit": max_iou,
                    "fix": format!("identical geometry to {a_id}: change parameters so every variant explores a distinct form"),
                }));
            }
        }
    }

    let passed_ids: Vec<String> = variants_out
        .iter()
        .filter(|v| v.ok)
        .map(|v| v.id.clone())
        .collect();
    let failed_ids: Vec<String> = variants_out
        .iter()
        .filter(|v| !v.ok)
        .map(|v| v.id.clone())
        .collect();

    let mut auto_approved = false;
    if auto_approve {
        for v in &variants_out {
            if v.ok {
                let summary_bits: Vec<String> = v
                    .metrics
                    .iter()
                    .map(|(k, val)| format!("{k}={val}"))
                    .collect();
                let note = if summary_bits.is_empty() {
                    "auto-approved by eval".to_string()
                } else {
                    format!("auto-approved by eval ({})", summary_bits.join(", "))
                };
                cat.set_verdict(collection, &v.id, "eval", Some("use"), &note, &[])?;
            } else {
                let fixes: Vec<String> = v
                    .checks
                    .iter()
                    .filter(|c| !c.get("ok").and_then(Value::as_bool).unwrap_or(false))
                    .filter_map(|c| c.get("fix").and_then(Value::as_str))
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect();
                let msg = if fixes.is_empty() {
                    "failed style eval".to_string()
                } else {
                    fixes.join("; ")
                };
                cat.set_verdict(collection, &v.id, "eval", Some("cut"), &msg, &[])?;
            }
        }
        let dup_suffix = if duplicates.is_empty() {
            String::new()
        } else {
            format!("; {} duplicate(s)", duplicates.len())
        };
        let rnote = format!(
            "auto-eval: {}/{} passed{dup_suffix}",
            passed_ids.len(),
            variants_out.len()
        );
        cat.set_round_note(collection, rn, "eval", &rnote)?;
        cat.set_status(collection, rn, "reviewed")?;
        auto_approved = true;
    }

    let result = EvalReport {
        collection: collection.to_string(),
        family: fam_name,
        approval: fam.approval,
        round: rn,
        evaluated_at: catalog::now(),
        anchor_ref: anchor.filter(|a| a.exists).map(|a| a.anchor_ref),
        ok: failed_ids.is_empty() && !passed_ids.is_empty(),
        passed: passed_ids,
        failed: failed_ids,
        duplicates,
        auto_approved,
        variants: variants_out,
    };

    let rep_json = serde_json::to_value(&result).map_err(|e| StyleError::Invalid(e.to_string()))?;
    catalog::write_json(
        &cat.round_dir(collection, rn)?.join("eval_report.json"),
        &rep_json,
    )?;
    Ok(result)
}

/// Alias for [`eval_round`].
pub fn evaluate_round(
    cat: &Catalog,
    profile: &Profile,
    collection: &str,
    n: Option<u32>,
    auto_approve: bool,
    critic_cmd: Option<&str>,
) -> Result<EvalReport, StyleError> {
    eval_round(cat, profile, collection, n, auto_approve, critic_cmd)
}

pub fn eval_text(rep: &EvalReport) -> String {
    let head = if rep.ok {
        "PASS"
    } else if !rep.passed.is_empty() {
        "PARTIAL"
    } else {
        "FAIL"
    };
    let mut lines = vec![format!(
        "eval {} ({}, approval={}) round {}: {head} ({}/{} passed)",
        rep.collection,
        rep.family,
        rep.approval,
        rep.round,
        rep.passed.len(),
        rep.variants.len()
    )];
    if let Some(aref) = &rep.anchor_ref {
        lines.push(format!("  anchor: {aref}"));
    }
    for v in &rep.variants {
        let tag = if v.ok { "PASS" } else { "FAIL" };
        let m = v
            .metrics
            .iter()
            .map(|(k, val)| format!("{k}={val}"))
            .collect::<Vec<_>>()
            .join(", ");
        let suffix = if m.is_empty() {
            String::new()
        } else {
            format!(" ({m})")
        };
        lines.push(format!("  {tag} {}{suffix}", v.id));
        for c in &v.checks {
            if !c.get("ok").and_then(Value::as_bool).unwrap_or(false) {
                let cname = c.get("check").and_then(Value::as_str).unwrap_or("?");
                let fix = c.get("fix").and_then(Value::as_str).unwrap_or("");
                lines.push(format!("    - {cname}: {fix}"));
            }
        }
    }
    if rep.auto_approved {
        if !rep.passed.is_empty() {
            lines.push(format!(
                "  auto-approved {} variant(s) as 'use'; round marked reviewed. Next: foundry export {} --close",
                rep.passed.len(),
                rep.collection
            ));
        } else {
            lines.push(format!(
                "  0 variants passed; round marked reviewed with 'cut' feedback. Next: foundry brief {}",
                rep.collection
            ));
        }
    }
    lines.join("\n")
}

// --- Helpers ----------------------------------------------------------------

fn round_n(v: f64, decimals: u32) -> f64 {
    if !v.is_finite() {
        return v;
    }
    let factor = 10_f64.powi(decimals as i32);
    let out = (v * factor).round() / factor;
    if out == 0.0 { 0.0 } else { out }
}

fn round_half_even_u32(v: f64) -> u32 {
    if !v.is_finite() || v <= 0.0 {
        return 0;
    }
    let f = v.floor();
    let frac = v - f;
    let rounded = if (frac - 0.5).abs() < 1e-12 {
        let fi = f as u64;
        if (fi & 1) == 0 { fi } else { fi + 1 }
    } else {
        v.round() as u64
    };
    rounded as u32
}

fn fmt_g(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

fn tail_chars(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_string()
    } else {
        s.chars().skip(count - max_chars).collect()
    }
}

fn path_to_posix(p: &Path) -> String {
    p.components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("/")
}

fn absolutize_path(p: &Path) -> PathBuf {
    if p.is_absolute() {
        normalize_path(p)
    } else {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        normalize_path(&cwd.join(p))
    }
}

fn normalize_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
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
    use crate::plugin::find_python;
    use foundry_core::{parts::PartRegistry, recipe, rules, stats};
    use image::{Rgb, RgbImage};

    fn make_block_recipe(
        name: &str,
        family: &str,
        size: [f64; 3],
        offset: [f64; 3],
        region: &str,
    ) -> Value {
        json!({
            "family": family,
            "name": name,
            "brief": format!("take {name}"),
            "parts": [{
                "id": "body",
                "part": "block",
                "size": size,
                "offset": offset,
                "region": region,
            }],
        })
    }

    fn draw_rect(im: &mut GrayImage, x0: f64, y0: f64, x1: f64, y1: f64, val: u8) {
        let (w, h) = im.dimensions();
        let ix0 = (x0.floor() as i64).max(0) as u32;
        let iy0 = (y0.floor() as i64).max(0) as u32;
        let ix1 = ((x1.ceil() as i64).max(0) as u32).min(w - 1);
        let iy1 = ((y1.ceil() as i64).max(0) as u32).min(h - 1);
        for y in iy0..=iy1 {
            for x in ix0..=ix1 {
                im.put_pixel(x, y, Luma([val]));
            }
        }
    }

    fn make_silhouette(path: &Path, shape: &str, size: u32) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let mut im = GrayImage::from_pixel(size, size, Luma([255]));
        let s = size as f64;
        match shape {
            "pillar" => draw_rect(&mut im, s * 0.35, s * 0.12, s * 0.65, s * 0.88, 0),
            "wide_arch" => {
                draw_rect(&mut im, s * 0.10, s * 0.45, s * 0.90, s * 0.88, 0);
                draw_rect(&mut im, s * 0.35, s * 0.58, s * 0.65, s * 0.88, 255);
            }
            "tiny_dot" => draw_rect(&mut im, s * 0.49, s * 0.49, s * 0.51, s * 0.51, 0),
            "solid_slab" => draw_rect(&mut im, 0.0, 0.0, s - 1.0, s - 1.0, 0),
            "empty" => {}
            other => panic!("unknown test shape: {other}"),
        }
        im.save(path).unwrap();
    }

    fn setup_project(tmp: &Path, approval_rock: &str) -> (PathBuf, Profile, Catalog) {
        let proj = tmp.join("proj");
        fs::create_dir_all(proj.join("docs")).unwrap();
        fs::write(
            proj.join("docs").join("art-bible.md"),
            "# Bible\nBold primary silhouettes.\n",
        )
        .unwrap();
        let cfg = proj.join("profile.toml");
        fs::write(
            &cfg,
            format!(
                "[foundry]\nroot = \".\"\ncatalog = \"out/catalog\"\n\
                 [views]\nnear = {{ distance = 5.0, fov = 60.0, screen_h = 1080 }}\n\
                 far = {{ distance = 30.0, fov = 60.0, screen_h = 1080 }}\n\
                 [style]\nbible = [\"docs/art-bible.md\"]\ncontract = \"style.toml\"\n\
                 rules = [\"Bold silhouettes readable at 30 m.\"]\n\
                 [family.weapon]\ntri_budget = 500\napproval = \"human\"\nextent = 3.0\n\
                 [family.rock]\ntri_budget = 300\napproval = \"{approval_rock}\"\nextent = 2.0\n\
                 grounded = true\naspect_min = 0.4\naspect_max = 2.5\n\
                 region_max_share = {{ accent = 0.20 }}\nmin_silhouette_px = 18\n"
            ),
        )
        .unwrap();
        let p = Profile::load(Some(cfg.as_path())).unwrap();
        let cat = Catalog::new(p.catalog.as_path());
        (cfg, p, cat)
    }

    fn fake_variant(
        cat: &Catalog,
        col: &str,
        vid: &str,
        recipe_data: &Value,
        family: &Family,
        sil_shape: Option<&str>,
        with_glb: bool,
    ) {
        let vdir = cat.variant_dir(col, vid).unwrap();
        let reg = PartRegistry::with_builtins();
        let asm = recipe::assemble(recipe_data, &reg).unwrap();
        let st = stats::mesh_stats(&asm, None);
        let res = rules::check(&st, &family.to_rules());
        let ok = rules::passed(&res);
        catalog::write_json(
            &vdir.join("report.json"),
            &json!({
                "name": recipe_data["name"],
                "family": recipe_data["family"],
                "ok": ok,
                "stats": serde_json::to_value(&st).unwrap(),
                "rules": rules::as_json(&res),
                "mesh_hash": st.mesh_hash,
            }),
        )
        .unwrap();
        RgbImage::from_pixel(64, 64, Rgb([80, 90, 100]))
            .save(vdir.join("sheet.png"))
            .unwrap();
        if let Some(shape) = sil_shape {
            make_silhouette(&vdir.join("renders").join("silhouette.png"), shape, 256);
        }
        if with_glb {
            fs::write(vdir.join("model.glb"), b"glTF-fake").unwrap();
        }
    }

    #[test]
    fn style_toml_strict_validation_and_todos() {
        let tmp = std::env::temp_dir().join(format!("foundry_style_toml_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let p = tmp.join("style.toml");
        init_style(&p, Some(&["weapon".to_string()]), false).unwrap();
        assert!(matches!(
            init_style(&p, None, false),
            Err(StyleError::AlreadyExists(_))
        ));

        let loaded = load_style(Some(&p)).unwrap().unwrap();
        assert_eq!(loaded.status(), "draft");
        assert_eq!(loaded.anchors.required, vec!["weapon"]);
        let todos = loaded.find_todos();
        assert!(todos.len() >= 4);
        assert!(todos.contains(&"meta.name".to_string()));
        assert!(todos.contains(&"palette.rules[0]".to_string()));

        // Unknown top-level section rejected
        let bad_sec = tmp.join("bad_sec.toml");
        fs::write(&bad_sec, "[unknown_sec]\nx = 1\n").unwrap();
        let err = load_style(Some(&bad_sec)).unwrap_err().to_string();
        assert!(err.contains("unknown section"));

        // Invalid [meta].status rejected
        let bad_status = tmp.join("bad_status.toml");
        fs::write(&bad_status, "[meta]\nstatus = \"published\"\n").unwrap();
        let err = load_style(Some(&bad_status)).unwrap_err().to_string();
        assert!(err.contains("draft") && err.contains("locked"));

        // Unknown key in [eval] rejected
        let bad_eval = tmp.join("bad_eval.toml");
        fs::write(&bad_eval, "[eval]\nbogus_threshold = 0.5\n").unwrap();
        assert!(load_style(Some(&bad_eval)).is_err());

        // Missing file returns Ok(None)
        assert!(
            load_style(Some(&tmp.join("nonexistent.toml")))
                .unwrap()
                .is_none()
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn style_init_status_and_anchor_locking_flow() {
        let tmp = std::env::temp_dir().join(format!("foundry_style_flow_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let (_cfg, p, cat) = setup_project(&tmp, "eval");

        // 1. Before init: readiness fails with blocker
        let rep0 = readiness(&p, Some(&cat)).unwrap();
        assert!(!rep0.ready);
        assert!(status_text(&rep0).contains("NOT READY"));

        // 2. Init template creates style.toml; refuses overwrite without force
        let contract_path = p.root.join("style.toml");
        init_style(&contract_path, Some(&["weapon".to_string()]), false).unwrap();
        assert!(contract_path.is_file());
        assert!(init_style(&contract_path, None, false).is_err());

        let rep1 = readiness(&p, Some(&cat)).unwrap();
        assert!(!rep1.ready);
        assert!(rep1.todos.len() >= 4);
        assert!(!rep1.required_anchors["weapon"].locked);

        // 3. Build a variant and lock it as weapon golden anchor
        cat.create("swords", "weapon", "bold heavy swords").unwrap();
        let r1 = make_block_recipe(
            "hero_sword",
            "weapon",
            [0.4, 0.2, 1.8],
            [0.0, 0.0, 0.9],
            "metal",
        );
        cat.new_round("swords", "anchor candidate", std::slice::from_ref(&r1))
            .unwrap();
        fake_variant(
            &cat,
            "swords",
            "r1-A",
            &r1,
            &p.family("weapon"),
            Some("pillar"),
            true,
        );

        let locked = lock_anchor(&cat, &p, "weapon", "swords", "r1-A", None).unwrap();
        assert!(locked.updated_contract);
        assert_eq!(locked.anchor_ref, "anchors/weapon");

        let anchor_dir = p.root.join("anchors").join("weapon");
        assert!(anchor_dir.join("recipe.json").is_file());
        assert!(anchor_dir.join("sheet.png").is_file());
        assert!(anchor_dir.join("silhouette.png").is_file());
        assert!(anchor_dir.join("anchor.json").is_file());

        // Also test resolve_anchor via catalog shorthand "<collection>/<vid>"
        let mut p_shorthand = p.clone();
        p_shorthand.families.get_mut("weapon").unwrap().anchor = Some("swords/r1-A".to_string());
        let anc_short = resolve_anchor(&p_shorthand, "weapon", None, Some(&cat))
            .unwrap()
            .unwrap();
        assert!(anc_short.exists);
        assert!(anc_short.silhouette_path.is_some());

        // 4. Fill TODOs & lock style contract -> status becomes READY
        let txt = fs::read_to_string(&contract_path).unwrap();
        let updated = txt
            .replace("status = \"draft\"", "status = \"locked\"")
            .replace("TODO:", "Locked:");
        fs::write(&contract_path, updated).unwrap();

        let rep2 = readiness(&p, Some(&cat)).unwrap();
        assert!(rep2.ready, "expected ready, got issues: {:?}", rep2.issues);
        let stxt = status_text(&rep2);
        assert!(stxt.contains("READY") && stxt.contains("anchors/weapon"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn eval_catches_bad_silhouettes_clones_and_auto_approves_eval_family() {
        let tmp = std::env::temp_dir().join(format!("foundry_style_eval_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let (_cfg, p, cat) = setup_project(&tmp, "eval");
        init_style(&p.root.join("style.toml"), Some(&[]), false).unwrap();

        cat.create("boulders", "rock", "weathered meadow boulders")
            .unwrap();
        let r_good_a = make_block_recipe("boulder_a", "rock", [1.0, 1.0, 1.2], [0.0; 3], "stone");
        let r_good_b = make_block_recipe("boulder_b", "rock", [1.4, 1.0, 0.9], [0.0; 3], "stone");
        let r_clone =
            make_block_recipe("boulder_clone", "rock", [1.0, 1.0, 1.21], [0.0; 3], "stone");
        let r_tiny = make_block_recipe("boulder_tiny", "rock", [1.0, 1.0, 1.0], [0.0; 3], "stone");
        let r_slab = make_block_recipe("boulder_slab", "rock", [1.0, 1.0, 1.0], [0.0; 3], "stone");

        cat.new_round(
            "boulders",
            "first rock pass",
            &[
                r_good_a.clone(),
                r_good_b.clone(),
                r_clone.clone(),
                r_tiny.clone(),
                r_slab.clone(),
            ],
        )
        .unwrap();
        let fam = p.family("rock");
        fake_variant(
            &cat,
            "boulders",
            "r1-A",
            &r_good_a,
            &fam,
            Some("pillar"),
            true,
        );
        fake_variant(
            &cat,
            "boulders",
            "r1-B",
            &r_good_b,
            &fam,
            Some("wide_arch"),
            true,
        );
        fake_variant(
            &cat,
            "boulders",
            "r1-C",
            &r_clone,
            &fam,
            Some("pillar"),
            true,
        );
        fake_variant(
            &cat,
            "boulders",
            "r1-D",
            &r_tiny,
            &fam,
            Some("tiny_dot"),
            true,
        );
        fake_variant(
            &cat,
            "boulders",
            "r1-E",
            &r_slab,
            &fam,
            Some("solid_slab"),
            true,
        );

        let rep = eval_round(&cat, &p, "boulders", None, true, None).unwrap();
        let txt = eval_text(&rep);
        assert!(txt.contains("auto-approved 2 variant(s)"));
        assert_eq!(rep.passed, vec!["r1-A", "r1-B"]);
        let failed_set: BTreeSet<String> = rep.failed.iter().cloned().collect();
        assert_eq!(
            failed_set,
            ["r1-C", "r1-D", "r1-E"]
                .into_iter()
                .map(str::to_string)
                .collect()
        );
        assert_eq!(rep.duplicates.len(), 1);
        assert_eq!(rep.duplicates[0].a, "r1-A");
        assert_eq!(rep.duplicates[0].b, "r1-C");
        assert_eq!(rep.duplicates[0].kind, "silhouette");

        assert!(
            cat.round_dir("boulders", 1)
                .unwrap()
                .join("eval_report.json")
                .is_file()
        );
        assert_eq!(cat.round("boulders", 1).unwrap()["status"], "reviewed");
        let va_verdicts = catalog::read_json(
            &cat.variant_dir("boulders", "r1-A")
                .unwrap()
                .join("verdicts.json"),
        )
        .unwrap()
        .unwrap();
        assert_eq!(va_verdicts["eval"]["verdict"], "use");
        let vc_verdicts = catalog::read_json(
            &cat.variant_dir("boulders", "r1-C")
                .unwrap()
                .join("verdicts.json"),
        )
        .unwrap()
        .unwrap();
        assert_eq!(vc_verdicts["eval"]["verdict"], "cut");

        let manifest = cat
            .export("boulders", &tmp.join("exported_rocks"), true)
            .unwrap();
        let exported_ids: Vec<&str> = manifest["variants"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["id"].as_str().unwrap())
            .collect();
        assert_eq!(exported_ids, vec!["r1-A", "r1-B"]);
        assert_eq!(cat.collection("boulders").unwrap()["status"], "done");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn auto_approve_is_refused_on_human_family() {
        let tmp = std::env::temp_dir().join(format!("foundry_style_human_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let (_cfg, p, cat) = setup_project(&tmp, "eval");

        cat.create("swords", "weapon", "hero sword").unwrap();
        let r1 = make_block_recipe("s1", "weapon", [0.3, 0.2, 1.8], [0.0, 0.0, 0.9], "metal");
        cat.new_round("swords", "r1", std::slice::from_ref(&r1))
            .unwrap();
        fake_variant(
            &cat,
            "swords",
            "r1-A",
            &r1,
            &p.family("weapon"),
            Some("pillar"),
            true,
        );

        let err = eval_round(&cat, &p, "swords", None, true, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("approval = \"human\""));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn eval_detects_identical_mesh_hash_without_renders() {
        let tmp = std::env::temp_dir().join(format!("foundry_style_hash_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let (_cfg, p, cat) = setup_project(&tmp, "eval");

        cat.create("pebbles", "rock", "small stones").unwrap();
        let r1 = make_block_recipe("p1", "rock", [0.8, 0.8, 0.8], [0.0; 3], "stone");
        let r2 = make_block_recipe("p2", "rock", [0.8, 0.8, 0.8], [0.0; 3], "stone");
        cat.new_round("pebbles", "r1", &[r1.clone(), r2.clone()])
            .unwrap();
        let fam = p.family("rock");
        fake_variant(&cat, "pebbles", "r1-A", &r1, &fam, None, true);
        fake_variant(&cat, "pebbles", "r1-B", &r2, &fam, None, true);

        let rep = eval_round(&cat, &p, "pebbles", None, false, None).unwrap();
        assert_eq!(rep.passed, vec!["r1-A"]);
        assert_eq!(rep.failed, vec!["r1-B"]);
        assert_eq!(
            rep.duplicates,
            vec![DuplicateInfo {
                a: "r1-A".to_string(),
                b: "r1-B".to_string(),
                iou: 1.0,
                kind: "mesh_hash".to_string(),
            }]
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn eval_runs_external_vision_critic_and_enforces_threshold() {
        let Some(python) = find_python() else {
            return;
        };
        let tmp = std::env::temp_dir().join(format!("foundry_style_critic_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let (_cfg, p, cat) = setup_project(&tmp, "eval");

        let critic = tmp.join("mock_critic.py");
        fs::write(
            &critic,
            "import json, sys\n\
             payload = json.load(sys.stdin)\n\
             ok = payload['variant'] == 'r1-A'\n\
             print(json.dumps({'score': 0.91 if ok else 0.42, 'passed': ok, \
             'summary': 'matches anchor' if ok else 'too boxy', \
             'fixes': [] if ok else ['add taper to crown']}))\n",
        )
        .unwrap();

        cat.create("stones", "rock", "meadow stones").unwrap();
        let r1 = make_block_recipe("s1", "rock", [1.0, 1.0, 1.1], [0.0; 3], "stone");
        let r2 = make_block_recipe("s2", "rock", [1.3, 1.0, 0.9], [0.0; 3], "stone");
        cat.new_round("stones", "r1", &[r1.clone(), r2.clone()])
            .unwrap();
        let fam = p.family("rock");
        fake_variant(&cat, "stones", "r1-A", &r1, &fam, Some("pillar"), true);
        fake_variant(&cat, "stones", "r1-B", &r2, &fam, Some("wide_arch"), true);

        let cmd = format!("\"{}\" \"{}\"", python.display(), critic.display());
        let rep = eval_round(&cat, &p, "stones", None, true, Some(&cmd)).unwrap();
        assert_eq!(rep.passed, vec!["r1-A"]);
        assert_eq!(rep.failed, vec!["r1-B"]);
        let v_b = rep.variants.iter().find(|v| v.id == "r1-B").unwrap();
        assert_eq!(v_b.metrics["critic_score"], json!(0.42));
        assert!(v_b.checks.iter().any(|c| {
            c["check"] == "vision_critic"
                && c["fix"]
                    .as_str()
                    .is_some_and(|s| s.contains("add taper to crown"))
        }));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn silhouette_mask_iou_and_hausdorff_edge_distance() {
        let tmp = std::env::temp_dir().join(format!("foundry_style_sil_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let p_pillar = tmp.join("pillar.png");
        let p_arch = tmp.join("arch.png");
        let p_empty = tmp.join("empty.png");
        make_silhouette(&p_pillar, "pillar", 256);
        make_silhouette(&p_arch, "wide_arch", 256);
        make_silhouette(&p_empty, "empty", 256);

        let m_pillar = silhouette_mask(&p_pillar).unwrap();
        let m_arch = silhouette_mask(&p_arch).unwrap();
        let m_empty = silhouette_mask(&p_empty).unwrap();

        assert!((mask_iou(&m_pillar.bits, &m_pillar.bits) - 1.0).abs() < 1e-12);
        assert!(mask_iou(&m_pillar.bits, &m_arch.bits) < 0.88);
        assert_eq!(mask_iou(&m_empty.bits, &m_empty.bits), 0.0);
        assert_eq!(m_empty.ink_height_px, 0);

        assert_eq!(mask_hausdorff_distance(&m_pillar.bits, &m_pillar.bits), 0.0);
        assert!(mask_hausdorff_distance(&m_pillar.bits, &m_arch.bits) > 1.0);
        assert_eq!(
            mask_hausdorff_distance(&m_pillar.bits, &m_empty.bits),
            SIL_GRID as f64
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}
