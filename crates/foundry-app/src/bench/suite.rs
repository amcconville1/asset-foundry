//! Benchmark suite loader, matrix expansion, run-folder preparation, and command interpolation,
//! matching `foundry/bench/suite.py`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

use serde::de::{self, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

use super::BenchError;

pub const TOP_KEYS: &[&str] = &["suite", "limits", "agents", "arms", "cases", "judge"];
pub const SUITE_KEYS: &[&str] = &[
    "name",
    "task",
    "repeats",
    "deliverable",
    "notes",
    "ledger",
    "baseline",
    "prompt",
];
pub const AGENT_KEYS: &[&str] = &["cmd", "transcript", "timeout_min", "dir_flag"];
pub const ARM_KEYS: &[&str] = &["brief", "files", "flags", "dirs", "forbid"];
pub const CASE_KEYS: &[&str] = &["reference", "limits", "task", "note", "criteria"];
pub const LIMIT_KEYS: &[&str] = &[
    "max_tris",
    "min_height",
    "max_height",
    "skinned",
    "min_bones",
    "min_clips",
    "no_scale_tracks",
];
pub const JUDGE_KEYS: &[&str] = &["cmd", "criteria", "passes"];
pub const TRANSCRIPTS: &[&str] = &["stream-json", "json-stats", "agy-stream-json", "none"];
pub const DEFAULT_CRITERIA: &[&str] = &[
    "silhouette",
    "proportions",
    "parts_present",
    "materials",
    "mesh_quality",
    "overall",
];
pub const DEFAULT_PROMPT: &str = "Read TASK.md in this folder and carry out the task it describes.";

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Limits {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tris: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_height: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_height: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skinned: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_bones: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_clips: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_scale_tracks: Option<bool>,
}

impl Limits {
    fn from_table(where_str: &str, tbl: &OrderedTable) -> Result<Self, BenchError> {
        check_keys(where_str, tbl, LIMIT_KEYS)?;
        Ok(Self {
            max_tris: opt_u64(where_str, tbl, "max_tris")?,
            min_height: opt_f64(where_str, tbl, "min_height")?,
            max_height: opt_f64(where_str, tbl, "max_height")?,
            skinned: opt_bool(where_str, tbl, "skinned")?,
            min_bones: opt_u64(where_str, tbl, "min_bones")?,
            min_clips: opt_u64(where_str, tbl, "min_clips")?,
            no_scale_tracks: opt_bool(where_str, tbl, "no_scale_tracks")?,
        })
    }

    fn merge(&self, over: &Self) -> Self {
        Self {
            max_tris: over.max_tris.or(self.max_tris),
            min_height: over.min_height.or(self.min_height),
            max_height: over.max_height.or(self.max_height),
            skinned: over.skinned.or(self.skinned),
            min_bones: over.min_bones.or(self.min_bones),
            min_clips: over.min_clips.or(self.min_clips),
            no_scale_tracks: over.no_scale_tracks.or(self.no_scale_tracks),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentConfig {
    pub cmd: String,
    pub transcript: String,
    pub timeout_min: f64,
    pub dir_flag: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArmConfig {
    pub brief: PathBuf,
    pub files: Vec<PathBuf>,
    pub flags: String,
    pub dirs: Vec<String>,
    pub forbid: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaseConfig {
    pub reference: PathBuf,
    pub limits: Limits,
    pub task: Option<PathBuf>,
    pub note: String,
    pub criteria: Option<Vec<String>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JudgeConfig {
    pub cmds: Vec<String>,
    pub criteria: Vec<String>,
    pub passes: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Suite {
    pub name: String,
    pub root: PathBuf,
    pub task: PathBuf,
    pub repeats: usize,
    pub baseline: Option<String>,
    pub deliverable: String,
    pub notes: String,
    pub ledger: Option<PathBuf>,
    pub prompt: String,
    pub agents: BTreeMap<String, AgentConfig>,
    pub arms: BTreeMap<String, ArmConfig>,
    pub cases: BTreeMap<String, CaseConfig>,
    pub agent_order: Vec<String>,
    pub arm_order: Vec<String>,
    pub case_order: Vec<String>,
    pub judge: JudgeConfig,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunEntry {
    pub id: String,
    pub case: String,
    pub arm: String,
    pub agent: String,
    pub repeat: usize,
}

/// Insertion-order-preserving TOML value wrapper so `matrix()` matches TOML declaration order.
#[derive(Debug, Clone)]
enum OrderedValue {
    Table(OrderedTable),
    Array(Vec<OrderedValue>),
    Scalar(toml::Value),
}

#[derive(Debug, Clone, Default)]
struct OrderedTable {
    entries: Vec<(String, OrderedValue)>,
}

impl OrderedTable {
    fn get(&self, key: &str) -> Option<&OrderedValue> {
        self.entries
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    fn keys(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|(k, _)| k.as_str())
    }

    fn contains_key(&self, key: &str) -> bool {
        self.get(key).is_some()
    }
}

impl<'de> Deserialize<'de> for OrderedValue {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct ValVisitor;
        impl<'de> Visitor<'de> for ValVisitor {
            type Value = OrderedValue;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("any valid TOML value")
            }

            fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
                Ok(OrderedValue::Scalar(toml::Value::Boolean(v)))
            }

            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
                Ok(OrderedValue::Scalar(toml::Value::Integer(v)))
            }

            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                let iv = i64::try_from(v).map_err(|_| E::custom("integer overflow"))?;
                Ok(OrderedValue::Scalar(toml::Value::Integer(iv)))
            }

            fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E> {
                Ok(OrderedValue::Scalar(toml::Value::Float(v)))
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(OrderedValue::Scalar(toml::Value::String(v.to_string())))
            }

            fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
                Ok(OrderedValue::Scalar(toml::Value::String(v)))
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: de::SeqAccess<'de>,
            {
                let mut items = Vec::new();
                while let Some(elem) = seq.next_element()? {
                    items.push(elem);
                }
                Ok(OrderedValue::Array(items))
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut entries = Vec::new();
                while let Some((k, v)) = map.next_entry::<String, OrderedValue>()? {
                    entries.push((k, v));
                }
                Ok(OrderedValue::Table(OrderedTable { entries }))
            }
        }
        deserializer.deserialize_any(ValVisitor)
    }
}

impl OrderedValue {
    fn as_table(&self) -> Option<&OrderedTable> {
        match self {
            OrderedValue::Table(t) => Some(t),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            OrderedValue::Scalar(toml::Value::String(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            OrderedValue::Scalar(toml::Value::Boolean(b)) => Some(*b),
            _ => None,
        }
    }

    fn as_i64(&self) -> Option<i64> {
        match self {
            OrderedValue::Scalar(toml::Value::Integer(i)) => Some(*i),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            OrderedValue::Scalar(toml::Value::Float(f)) => Some(*f),
            OrderedValue::Scalar(toml::Value::Integer(i)) => Some(*i as f64),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[OrderedValue]> {
        match self {
            OrderedValue::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }
}

fn check_keys(where_str: &str, tbl: &OrderedTable, allowed: &[&str]) -> Result<(), BenchError> {
    let allowed_set: BTreeSet<&str> = allowed.iter().copied().collect();
    let bad: Vec<&str> = tbl
        .keys()
        .filter(|k| !allowed_set.contains(k))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if !bad.is_empty() {
        let mut allowed_sorted: Vec<&str> = allowed.to_vec();
        allowed_sorted.sort_unstable();
        return Err(BenchError::Validation(format!(
            "{where_str}: unknown key(s) {bad:?}; allowed: {allowed_sorted:?}"
        )));
    }
    Ok(())
}

fn need_val<'a>(
    where_str: &str,
    tbl: &'a OrderedTable,
    key: &str,
) -> Result<&'a OrderedValue, BenchError> {
    tbl.get(key)
        .ok_or_else(|| BenchError::Validation(format!("{where_str}: missing '{key}'")))
}

fn need_str(where_str: &str, tbl: &OrderedTable, key: &str) -> Result<String, BenchError> {
    let v = need_val(where_str, tbl, key)?;
    v.as_str()
        .map(str::to_string)
        .ok_or_else(|| BenchError::Validation(format!("{where_str}.{key}: expected string")))
}

fn opt_str(where_str: &str, tbl: &OrderedTable, key: &str) -> Result<Option<String>, BenchError> {
    match tbl.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_str()
            .map(|s| Some(s.to_string()))
            .ok_or_else(|| BenchError::Validation(format!("{where_str}.{key}: expected string"))),
    }
}

fn opt_bool(where_str: &str, tbl: &OrderedTable, key: &str) -> Result<Option<bool>, BenchError> {
    match tbl.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_bool()
            .map(Some)
            .ok_or_else(|| BenchError::Validation(format!("{where_str}.{key}: expected bool"))),
    }
}

fn opt_u64(where_str: &str, tbl: &OrderedTable, key: &str) -> Result<Option<u64>, BenchError> {
    match tbl.get(key) {
        None => Ok(None),
        Some(v) => {
            let i = v.as_i64().ok_or_else(|| {
                BenchError::Validation(format!("{where_str}.{key}: expected integer >= 0"))
            })?;
            u64::try_from(i).map(Some).map_err(|_| {
                BenchError::Validation(format!("{where_str}.{key}: expected integer >= 0"))
            })
        }
    }
}

fn opt_f64(where_str: &str, tbl: &OrderedTable, key: &str) -> Result<Option<f64>, BenchError> {
    match tbl.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or_else(|| BenchError::Validation(format!("{where_str}.{key}: expected number"))),
    }
}

fn opt_str_list(where_str: &str, tbl: &OrderedTable, key: &str) -> Result<Vec<String>, BenchError> {
    let Some(val) = tbl.get(key) else {
        return Ok(Vec::new());
    };
    let arr = val.as_array().ok_or_else(|| {
        BenchError::Validation(format!("{where_str}.{key}: expected list of strings"))
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item.as_str().ok_or_else(|| {
            BenchError::Validation(format!("{where_str}.{key}: expected list of strings"))
        })?;
        out.push(s.to_string());
    }
    Ok(out)
}

fn opt_table<'a>(
    where_str: &str,
    tbl: &'a OrderedTable,
    key: &str,
) -> Result<Option<&'a OrderedTable>, BenchError> {
    match tbl.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_table()
            .map(Some)
            .ok_or_else(|| BenchError::Validation(format!("{where_str}.{key}: expected table"))),
    }
}

/// Read and validate a benchmark suite TOML file. Paths inside it are resolved relative to the file.
pub fn load(path: &Path) -> Result<Suite, BenchError> {
    let resolved = absolutize_path(path);
    let raw = fs::read_to_string(&resolved).map_err(|source| BenchError::Io {
        path: resolved.clone(),
        source,
    })?;
    from_toml_str(&raw, &resolved)
}

pub fn from_toml_str(raw: &str, suite_path: &Path) -> Result<Suite, BenchError> {
    let resolved = absolutize_path(suite_path);
    let text = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let val =
        OrderedValue::deserialize(toml::Deserializer::new(text)).map_err(|e| BenchError::Toml {
            path: resolved.clone(),
            message: e.to_string(),
        })?;
    let data = val.as_table().ok_or_else(|| {
        BenchError::Validation(format!("{}: expected TOML table", resolved.display()))
    })?;

    let root = resolved
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let where_top = resolved.to_string_lossy().into_owned();
    check_keys(&where_top, data, TOP_KEYS)?;

    let empty_tbl = OrderedTable::default();
    let head = opt_table(&where_top, data, "suite")?.unwrap_or(&empty_tbl);
    check_keys("[suite]", head, SUITE_KEYS)?;

    let limits_tbl = opt_table(&where_top, data, "limits")?.unwrap_or(&empty_tbl);
    let base_limits = Limits::from_table("[limits]", limits_tbl)?;

    let mut agents = BTreeMap::new();
    let mut agent_order = Vec::new();
    if let Some(agents_tbl) = opt_table(&where_top, data, "agents")? {
        for (name, v) in &agents_tbl.entries {
            let section = format!("[agents.{name}]");
            let a = v
                .as_table()
                .ok_or_else(|| BenchError::Validation(format!("{section}: expected table")))?;
            check_keys(&section, a, AGENT_KEYS)?;
            let kind = opt_str(&section, a, "transcript")?.unwrap_or_else(|| "none".to_string());
            if !TRANSCRIPTS.contains(&kind.as_str()) {
                let mut allowed_sorted: Vec<&str> = TRANSCRIPTS.to_vec();
                allowed_sorted.sort_unstable();
                return Err(BenchError::Validation(format!(
                    "{section} transcript = {kind:?}; allowed: {allowed_sorted:?}"
                )));
            }
            let cmd = need_str(&section, a, "cmd")?;
            let timeout_min = opt_f64(&section, a, "timeout_min")?.unwrap_or(120.0);
            let dir_flag = opt_str(&section, a, "dir_flag")?.unwrap_or_default();
            agents.insert(
                name.clone(),
                AgentConfig {
                    cmd,
                    transcript: kind,
                    timeout_min,
                    dir_flag,
                },
            );
            agent_order.push(name.clone());
        }
    }

    let mut arms = BTreeMap::new();
    let mut arm_order = Vec::new();
    if let Some(arms_tbl) = opt_table(&where_top, data, "arms")? {
        for (name, v) in &arms_tbl.entries {
            let section = format!("[arms.{name}]");
            let a = v
                .as_table()
                .ok_or_else(|| BenchError::Validation(format!("{section}: expected table")))?;
            check_keys(&section, a, ARM_KEYS)?;
            let brief = root.join(need_str(&section, a, "brief")?);
            let files = opt_str_list(&section, a, "files")?
                .into_iter()
                .map(|f| root.join(f))
                .collect();
            let flags = opt_str(&section, a, "flags")?.unwrap_or_default();
            let dirs = opt_str_list(&section, a, "dirs")?;
            let forbid = if let Some(fval) = a.get("forbid") {
                let arr = fval.as_array().ok_or_else(|| {
                    BenchError::Validation(format!(
                        "{section} forbid: expected non-empty strings (text a tool call must not contain)"
                    ))
                })?;
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    let Some(s) = item.as_str() else {
                        return Err(BenchError::Validation(format!(
                            "{section} forbid: expected non-empty strings (text a tool call must not contain)"
                        )));
                    };
                    if s.trim().is_empty() {
                        return Err(BenchError::Validation(format!(
                            "{section} forbid: expected non-empty strings (text a tool call must not contain)"
                        )));
                    }
                    out.push(s.to_string());
                }
                out
            } else {
                Vec::new()
            };
            arms.insert(
                name.clone(),
                ArmConfig {
                    brief,
                    files,
                    flags,
                    dirs,
                    forbid,
                },
            );
            arm_order.push(name.clone());
        }
    }

    let mut cases = BTreeMap::new();
    let mut case_order = Vec::new();
    if let Some(cases_tbl) = opt_table(&where_top, data, "cases")? {
        for (name, v) in &cases_tbl.entries {
            let section = format!("[cases.{name}]");
            let c = v
                .as_table()
                .ok_or_else(|| BenchError::Validation(format!("{section}: expected table")))?;
            check_keys(&section, c, CASE_KEYS)?;
            let c_lim_tbl = opt_table(&section, c, "limits")?.unwrap_or(&empty_tbl);
            let c_limits = Limits::from_table(&format!("[cases.{name}.limits]"), c_lim_tbl)?;
            let merged_limits = base_limits.merge(&c_limits);
            let reference = root.join(need_str(&section, c, "reference")?);
            let task = opt_str(&section, c, "task")?.map(|t| root.join(t));
            let note = opt_str(&section, c, "note")?.unwrap_or_default();
            let criteria = if c.contains_key("criteria") {
                let list = opt_str_list(&section, c, "criteria")?;
                if list.is_empty() { None } else { Some(list) }
            } else {
                None
            };
            cases.insert(
                name.clone(),
                CaseConfig {
                    reference,
                    limits: merged_limits,
                    task,
                    note,
                    criteria,
                },
            );
            case_order.push(name.clone());
        }
    }

    for (kind, empty) in [
        ("agents", agents.is_empty()),
        ("arms", arms.is_empty()),
        ("cases", cases.is_empty()),
    ] {
        if empty {
            return Err(BenchError::Validation(format!(
                "{}: needs at least one entry under [{kind}.<name>]",
                resolved.display()
            )));
        }
    }

    let judge_tbl = opt_table(&where_top, data, "judge")?.unwrap_or(&empty_tbl);
    check_keys("[judge]", judge_tbl, JUDGE_KEYS)?;
    let judge_cmds = match judge_tbl.get("cmd") {
        None => Vec::new(),
        Some(v) => {
            if let Some(s) = v.as_str() {
                vec![s.to_string()]
            } else if let Some(arr) = v.as_array() {
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    let s = item.as_str().ok_or_else(|| {
                        BenchError::Validation(
                            "[judge].cmd: expected string or list of strings".into(),
                        )
                    })?;
                    out.push(s.to_string());
                }
                out
            } else {
                return Err(BenchError::Validation(
                    "[judge].cmd: expected string or list of strings".into(),
                ));
            }
        }
    };
    let judge_criteria = if judge_tbl.contains_key("criteria") {
        opt_str_list("[judge]", judge_tbl, "criteria")?
    } else {
        DEFAULT_CRITERIA.iter().map(|s| (*s).to_string()).collect()
    };
    let judge_passes = opt_u64("[judge]", judge_tbl, "passes")?.unwrap_or(2) as usize;

    let suite_task = root.join(need_str("[suite]", head, "task")?);
    let mut to_check: Vec<PathBuf> = vec![suite_task.clone()];
    for a in arms.values() {
        to_check.push(a.brief.clone());
        to_check.extend(a.files.iter().cloned());
    }
    for c in cases.values() {
        to_check.push(c.reference.clone());
        if let Some(t) = &c.task {
            to_check.push(t.clone());
        }
    }
    let missing: Vec<String> = to_check
        .into_iter()
        .filter(|p| !p.is_file())
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    if !missing.is_empty() {
        return Err(BenchError::FilesNotFound {
            path: resolved,
            missing,
        });
    }

    let baseline = if head.contains_key("baseline") {
        opt_str("[suite]", head, "baseline")?
    } else if arms.contains_key("baseline") {
        Some("baseline".to_string())
    } else {
        None
    };
    if let Some(b) = &baseline
        && !arms.contains_key(b)
    {
        let mut arm_names: Vec<&str> = arms.keys().map(String::as_str).collect();
        arm_names.sort_unstable();
        return Err(BenchError::Validation(format!(
            "[suite] baseline = {b:?} is not an arm; arms: {arm_names:?}"
        )));
    }

    let default_name = resolved
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("suite")
        .to_string();
    let name = opt_str("[suite]", head, "name")?.unwrap_or(default_name);
    let repeats = opt_u64("[suite]", head, "repeats")?.unwrap_or(1) as usize;
    let deliverable =
        opt_str("[suite]", head, "deliverable")?.unwrap_or_else(|| "deliver/model.glb".to_string());
    let notes =
        opt_str("[suite]", head, "notes")?.unwrap_or_else(|| "deliver/NOTES.md".to_string());
    let ledger = opt_str("[suite]", head, "ledger")?.map(|l| root.join(l));
    let prompt = opt_str("[suite]", head, "prompt")?.unwrap_or_else(|| DEFAULT_PROMPT.to_string());

    Ok(Suite {
        name,
        root,
        task: suite_task,
        repeats,
        baseline,
        deliverable,
        notes,
        ledger,
        prompt,
        agents,
        arms,
        cases,
        agent_order,
        arm_order,
        case_order,
        judge: JudgeConfig {
            cmds: judge_cmds,
            criteria: judge_criteria,
            passes: judge_passes,
        },
    })
}

/// Every run of the suite, in stable TOML declaration order.
pub fn matrix(suite: &Suite) -> Vec<RunEntry> {
    let mut out = Vec::with_capacity(
        suite.case_order.len() * suite.arm_order.len() * suite.agent_order.len() * suite.repeats,
    );
    for case in &suite.case_order {
        for arm in &suite.arm_order {
            for agent in &suite.agent_order {
                for n in 1..=suite.repeats {
                    out.push(RunEntry {
                        id: format!("{case}-{arm}-{agent}-r{n}"),
                        case: case.clone(),
                        arm: arm.clone(),
                        agent: agent.clone(),
                        repeat: n,
                    });
                }
            }
        }
    }
    out
}

/// What a tool call in this arm must not contain, `{foundry}` filled in.
pub fn forbidden_text(suite: &Suite, arm: &str, foundry_root: &Path) -> Vec<String> {
    let root_str = foundry_root.to_string_lossy();
    suite
        .arms
        .get(arm)
        .map(|a| {
            a.forbid
                .iter()
                .map(|f| f.replace("{foundry}", &root_str))
                .collect()
        })
        .unwrap_or_default()
}

/// Create the run folders that don't exist yet and write `run_index.json`. Returns newly created runs.
pub fn prepare(
    suite: &Suite,
    out: &Path,
    foundry_root: &Path,
) -> Result<Vec<RunEntry>, BenchError> {
    let out = absolutize_path(out);
    let out_low = out.to_string_lossy().to_lowercase();
    for arm in &suite.arm_order {
        let hit: Vec<String> = forbidden_text(suite, arm, foundry_root)
            .into_iter()
            .filter(|f| out_low.contains(&f.to_lowercase()))
            .collect();
        if let Some(first) = hit.first() {
            return Err(BenchError::Validation(format!(
                "--out {} contains {first:?}, which arm {arm:?} forbids in tool calls; choose an --out folder outside the foundry whose path does not contain it",
                out.display()
            )));
        }
    }

    let foundry_str = foundry_root.to_string_lossy();
    let runs = matrix(suite);
    let mut made = Vec::new();
    for run in &runs {
        let run_dir = out.join("runs").join(&run.id);
        if run_dir.exists() {
            continue;
        }
        fs::create_dir_all(&run_dir).map_err(|source| BenchError::Io {
            path: run_dir.clone(),
            source,
        })?;
        let arm = &suite.arms[&run.arm];
        let case = &suite.cases[&run.case];
        let brief = fs::read_to_string(&arm.brief)
            .map_err(|source| BenchError::Io {
                path: arm.brief.clone(),
                source,
            })?
            .replace("{foundry}", &foundry_str);
        let task_path = case.task.as_deref().unwrap_or(&suite.task);
        let task_raw = fs::read_to_string(task_path).map_err(|source| BenchError::Io {
            path: task_path.to_path_buf(),
            source,
        })?;
        let task = task_raw.trim_end();
        let note = if case.note.trim().is_empty() {
            String::new()
        } else {
            format!("\n\n## This case\n\n{}", case.note.trim())
        };
        let task_md = format!("{task}{note}\n\n{brief}");
        let task_dest = run_dir.join("TASK.md");
        fs::write(&task_dest, task_md).map_err(|source| BenchError::Io {
            path: task_dest,
            source,
        })?;

        let ref_name = match case.reference.extension().and_then(|s| s.to_str()) {
            Some(ext) if !ext.is_empty() => format!("reference.{ext}"),
            _ => "reference".to_string(),
        };
        let ref_dest = run_dir.join(ref_name);
        fs::copy(&case.reference, &ref_dest).map_err(|source| BenchError::Io {
            path: ref_dest,
            source,
        })?;

        for f in &arm.files {
            if let Some(fname) = f.file_name() {
                let dest = run_dir.join(fname);
                fs::copy(f, &dest).map_err(|source| BenchError::Io { path: dest, source })?;
            }
        }
        made.push(run.clone());
    }

    let idx_path = out.join("run_index.json");
    let idx_json = serde_json::to_string_pretty(&serde_json::json!({
        "suite": suite.name,
        "runs": runs,
    }))
    .map_err(|source| BenchError::Json {
        path: idx_path.clone(),
        source,
    })?;
    fs::write(&idx_path, idx_json).map_err(|source| BenchError::Io {
        path: idx_path,
        source,
    })?;
    Ok(made)
}

/// The agent's command line for one run, with placeholders filled in.
pub fn command(
    suite: &Suite,
    run: &RunEntry,
    out: &Path,
    foundry_root: &Path,
) -> Result<String, BenchError> {
    let arm = &suite.arms[&run.arm];
    let agent = &suite.agents[&run.agent];
    if !arm.dirs.is_empty() && agent.dir_flag.is_empty() {
        return Err(BenchError::Validation(format!(
            "arm {:?} gives the agent extra folders (dirs) but [agents.{:?}] has no dir_flag; add one, e.g. dir_flag = '--add-dir \"{{dir}}\"'",
            run.arm, run.agent
        )));
    }
    let mut flag_parts = Vec::with_capacity(1 + arm.dirs.len());
    flag_parts.push(arm.flags.clone());
    for d in &arm.dirs {
        flag_parts.push(agent.dir_flag.replace("{dir}", d));
    }
    let flags = flag_parts.join(" ").trim().to_string();

    let run_dir = out.join("runs").join(&run.id);
    let mut cmd = agent.cmd.replace("{arm_flags}", &flags);
    cmd = cmd.replace("{foundry}", &foundry_root.to_string_lossy());
    cmd = cmd.replace("{run_dir}", &run_dir.to_string_lossy());
    cmd = cmd.replace("{prompt}", &suite.prompt);
    Ok(cmd)
}

pub(crate) fn absolutize_path(p: &Path) -> PathBuf {
    if p.is_absolute() {
        normalize_path(p)
    } else {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        normalize_path(&cwd.join(p))
    }
}

pub(crate) fn normalize_path(path: &Path) -> PathBuf {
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

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    pub(crate) const TEST_SUITE: &str = r#"
[suite]
name = "demo"
task = "task.md"
repeats = 2
deliverable = "deliver/model.glb"
[limits]
max_tris = 1000
skinned = true
[agents.small]
cmd = 'agent --print "{prompt}" {arm_flags}'
transcript = "stream-json"
[arms.foundry]
brief = "arms/foundry.md"
files = ["profile.toml"]
flags = "--add-dir {foundry}"
[arms.baseline]
brief = "arms/baseline.md"
forbid = ["foundry"]
[cases.sword]
reference = "cases/sword/reference.png"
limits = { max_tris = 500 }
[judge]
criteria = ["silhouette", "overall"]
passes = 2
"#;

    pub(crate) fn make_suite(root: &Path, text: &str) -> PathBuf {
        fs::create_dir_all(root.join("arms")).unwrap();
        fs::create_dir_all(root.join("cases").join("sword")).unwrap();
        fs::write(root.join("task.md"), "# Task\nBuild it.\n").unwrap();
        fs::write(root.join("arms").join("foundry.md"), "Use the foundry.\n").unwrap();
        fs::write(root.join("arms").join("baseline.md"), "Use Blender only.\n").unwrap();
        fs::write(root.join("profile.toml"), "[foundry]\n").unwrap();
        RgbImage::from_pixel(40, 60, Rgb([200, 200, 200]))
            .save(root.join("cases").join("sword").join("reference.png"))
            .unwrap();
        let p = root.join("suite.toml");
        fs::write(&p, text).unwrap();
        p
    }

    #[test]
    fn loads_expands_and_prepares_run_folders() {
        let tmp = std::env::temp_dir().join(format!("bench_test_suite_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let sp = make_suite(&tmp.join("suite"), TEST_SUITE);
        let s = load(&sp).unwrap();

        assert_eq!(s.baseline.as_deref(), Some("baseline"));
        assert_eq!(s.cases["sword"].limits.max_tris, Some(500));
        assert_eq!(s.cases["sword"].limits.skinned, Some(true));

        let ids: Vec<String> = matrix(&s).into_iter().map(|r| r.id).collect();
        assert_eq!(
            ids,
            vec![
                "sword-foundry-small-r1",
                "sword-foundry-small-r2",
                "sword-baseline-small-r1",
                "sword-baseline-small-r2",
            ]
        );

        let out = tmp.join("out");
        let foundry_root = tmp.join("tools").join("foundry");
        assert_eq!(prepare(&s, &out, &foundry_root).unwrap().len(), 4);

        let with_tool = out.join("runs").join("sword-foundry-small-r1");
        let task_txt = fs::read_to_string(with_tool.join("TASK.md")).unwrap();
        assert!(task_txt.contains("Build it.") && task_txt.contains("Use the foundry."));
        assert!(with_tool.join("reference.png").is_file());
        assert!(with_tool.join("profile.toml").is_file());
        assert!(
            !out.join("runs")
                .join("sword-baseline-small-r1")
                .join("profile.toml")
                .exists()
        );

        // Second prepare never touches folders an agent may have worked in.
        fs::write(with_tool.join("TASK.md"), "edited by the agent").unwrap();
        assert!(prepare(&s, &out, &foundry_root).unwrap().is_empty());
        assert_eq!(
            fs::read_to_string(with_tool.join("TASK.md")).unwrap(),
            "edited by the agent"
        );

        let runs = matrix(&s);
        let cmd = command(&s, &runs[0], &out, Path::new("/tools/foundry")).unwrap();
        assert!(cmd.contains("Read TASK.md") && cmd.contains("--add-dir") && !cmd.contains('{'));
        let cmd_base = command(&s, &runs[2], &out, Path::new("/tools/foundry")).unwrap();
        assert!(!cmd_base.contains("--add-dir"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn errors_say_what_is_allowed() {
        let tmp = std::env::temp_dir().join(format!("bench_test_suite_err_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);

        let e1 = load(&make_suite(
            &tmp.join("a"),
            &TEST_SUITE.replace("repeats = 2", "repeets = 2"),
        ))
        .unwrap_err()
        .to_string();
        assert!(e1.contains("unknown key") && e1.contains("allowed"));

        let e2 = load(&make_suite(
            &tmp.join("b"),
            &TEST_SUITE.replace("\"stream-json\"", "\"xml\""),
        ))
        .unwrap_err()
        .to_string();
        assert!(e2.contains("transcript") && e2.contains("allowed"));

        let e3 = load(&make_suite(
            &tmp.join("c"),
            &TEST_SUITE.replace("arms/baseline.md", "arms/missing.md"),
        ))
        .unwrap_err()
        .to_string();
        assert!(e3.contains("missing.md"));

        let e4 = load(&make_suite(
            &tmp.join("d"),
            &TEST_SUITE.replace("name = \"demo\"", "name = \"demo\"\nbaseline = \"nope\""),
        ))
        .unwrap_err()
        .to_string();
        assert!(e4.contains("not an arm"));

        // agy-stream-json is valid in TRANSCRIPTS
        let ok_agy = load(&make_suite(
            &tmp.join("e"),
            &TEST_SUITE.replace("\"stream-json\"", "\"agy-stream-json\""),
        ));
        assert!(ok_agy.is_ok());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn prepare_fills_foundry_and_refuses_forbidden_out_and_handles_dirs_and_overrides() {
        let tmp = std::env::temp_dir().join(format!("bench_test_suite_adv_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);

        let sp = make_suite(
            &tmp.join("s1"),
            &TEST_SUITE.replace(
                "forbid = [\"foundry\"]",
                "forbid = [\"foundry \", \"{foundry}\"]",
            ),
        );
        fs::write(
            sp.parent().unwrap().join("arms").join("foundry.md"),
            "It lives at `{foundry}`.\n",
        )
        .unwrap();
        let s = load(&sp).unwrap();
        let tool = tmp.join("tools").join("the-tool");
        prepare(&s, &tmp.join("out1"), &tool).unwrap();
        let t1 = fs::read_to_string(
            tmp.join("out1")
                .join("runs")
                .join("sword-foundry-small-r1")
                .join("TASK.md"),
        )
        .unwrap();
        assert!(t1.contains(&tool.to_string_lossy().into_owned()));
        assert_eq!(
            forbidden_text(&s, "baseline", &tool),
            vec!["foundry ".to_string(), tool.to_string_lossy().into_owned()]
        );
        let err = prepare(&s, &tool.join("out").join("bench"), &tool)
            .unwrap_err()
            .to_string();
        assert!(err.contains("choose an --out folder outside"));

        // Judge cmd string vs list + shipped props suite
        let one = load(&make_suite(
            &tmp.join("ja"),
            &TEST_SUITE.replace("[judge]", "[judge]\ncmd = \"judge-a\""),
        ))
        .unwrap();
        let two = load(&make_suite(
            &tmp.join("jb"),
            &TEST_SUITE.replace("[judge]", "[judge]\ncmd = [\"judge-a\", \"judge-b\"]"),
        ))
        .unwrap();
        assert_eq!(one.judge.cmds, vec!["judge-a"]);
        assert_eq!(two.judge.cmds, vec!["judge-a", "judge-b"]);
        assert!(s.judge.cmds.is_empty());

        // Multi-agent dir_flag
        let other_flag = "dir_flag = '--include \"{dir}\"'";
        let multi = TEST_SUITE
            .replace(
                "[agents.small]\ncmd = 'agent --print \"{prompt}\" {arm_flags}'\ntranscript = \"stream-json\"",
                &format!(
                    "[agents.small]\ncmd = 'agent --print \"{{prompt}}\" {{arm_flags}}'\ntranscript = \"stream-json\"\ndir_flag = '--add-dir \"{{dir}}\"'\n[agents.other]\ncmd = 'other -p \"{{prompt}}\" {{arm_flags}}'\ntranscript = \"json-stats\"\n{other_flag}"
                ),
            )
            .replace("flags = \"--add-dir {foundry}\"", "dirs = [\"{foundry}\"]");
        let ms = load(&make_suite(&tmp.join("multi"), &multi)).unwrap();
        let runs: BTreeMap<String, RunEntry> =
            matrix(&ms).into_iter().map(|r| (r.id.clone(), r)).collect();
        let tool_p = Path::new("/tools/the-tool");
        assert!(
            command(&ms, &runs["sword-foundry-small-r1"], &tmp, tool_p)
                .unwrap()
                .contains(&format!("--add-dir \"{}\"", tool_p.display()))
        );
        assert!(
            command(&ms, &runs["sword-foundry-other-r1"], &tmp, tool_p)
                .unwrap()
                .contains(&format!("--include \"{}\"", tool_p.display()))
        );
        assert!(
            !command(&ms, &runs["sword-baseline-other-r1"], &tmp, tool_p)
                .unwrap()
                .contains("--include")
        );

        let no_flag = load(&make_suite(
            &tmp.join("noflag"),
            &multi.replace(other_flag, ""),
        ))
        .unwrap();
        let nf_err = command(&no_flag, &runs["sword-foundry-other-r1"], &tmp, tool_p)
            .unwrap_err()
            .to_string();
        assert!(nf_err.contains("has no dir_flag"));

        // Per-case task, note, criteria override
        let ov_txt = TEST_SUITE.replace(
            "reference = \"cases/sword/reference.png\"",
            "reference = \"cases/sword/reference.png\"\ntask = \"rigged.md\"\nnote = \"About 2 m long.\"\ncriteria = [\"pose_holds\"]",
        );
        let ov_dir = tmp.join("ov");
        let ov_sp = make_suite(&ov_dir, &ov_txt);
        fs::write(ov_dir.join("rigged.md"), "# Rigged task\n").unwrap();
        let ov_s = load(&ov_sp).unwrap();
        assert_eq!(
            ov_s.cases["sword"].criteria,
            Some(vec!["pose_holds".into()])
        );
        prepare(&ov_s, &tmp.join("ov_out"), &tool).unwrap();
        let task_ov = fs::read_to_string(
            tmp.join("ov_out")
                .join("runs")
                .join("sword-baseline-small-r1")
                .join("TASK.md"),
        )
        .unwrap();
        assert!(task_ov.starts_with("# Rigged task"));
        assert!(task_ov.contains("## This case\n\nAbout 2 m long."));
        assert!(!task_ov.contains("Build it."));
        assert!(task_ov.find("This case").unwrap() < task_ov.find("Use Blender only.").unwrap());

        // Shipped props suite loads cleanly if present in repo
        let shipped = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("bench")
            .join("props")
            .join("suite.toml");
        if shipped.is_file() {
            let ss = load(&shipped).unwrap();
            assert_eq!(ss.baseline.as_deref(), Some("baseline"));
            assert_eq!(ss.cases.len(), 3);
            assert_eq!(matrix(&ss).len(), 3 * 2 * ss.agents.len() * ss.repeats);
        }

        let _ = fs::remove_dir_all(&tmp);
    }
}
