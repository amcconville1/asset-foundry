//! Subprocess JSON plugin loader and legacy Python `@part` adapter, matching SPEC §3.3
//! and `tools/plugin_shim.py`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use foundry_core::geom::Mesh;
use foundry_core::parts::{
    AxisSpec, Built, ParamSpec, PartBuilder, PartContext, PartDescriptor, PartError, PartRegistry,
};
use foundry_core::vec::Frame;
use serde::Deserialize;
use serde_json::{Value, json};
use thiserror::Error;

use crate::blender::{default_cache_root, extract_cached_bundle, run_process_with_timeout};
use crate::profile::Profile;

pub const PLUGIN_SHIM_PY: &str = include_str!("../../../tools/plugin_shim.py");
pub const DEFAULT_PLUGIN_TIMEOUT: Duration = Duration::from_secs(60);

static DEFAULT_SHIM_CACHE: OnceLock<PathBuf> = OnceLock::new();

#[derive(Debug, Error)]
pub enum PluginError {
    #[error("failed to cache embedded plugin_shim.py: {0}")]
    Cache(#[from] std::io::Error),
    #[error("python interpreter not found on PATH (needed for [foundry].parts)")]
    PythonMissing,
    #[error("empty plugin command")]
    EmptyCommand,
    #[error("plugin {cmd} --describe failed: {message}")]
    Describe { cmd: String, message: String },
    #[error("failed to parse plugin {cmd} --describe JSON: {source}")]
    DescribeJson {
        cmd: String,
        #[source]
        source: serde_json::Error,
    },
    #[error(transparent)]
    Part(#[from] PartError),
}

#[derive(Debug, Deserialize)]
struct WirePartDescriptor {
    #[serde(rename = "part", alias = "name")]
    name: String,
    #[serde(default = "default_family")]
    family: String,
    #[serde(default)]
    doc: String,
    #[serde(default = "default_region")]
    region: String,
    #[serde(default)]
    params: Vec<ParamSpec>,
    #[serde(default)]
    anchors: BTreeMap<String, String>,
    #[serde(default)]
    frame: Vec<AxisSpec>,
}

fn default_family() -> String {
    "any".to_string()
}

fn default_region() -> String {
    "base".to_string()
}

impl From<WirePartDescriptor> for PartDescriptor {
    fn from(w: WirePartDescriptor) -> Self {
        Self {
            name: w.name,
            family: w.family,
            doc: w.doc,
            region: w.region,
            params: w.params,
            anchors: w.anchors,
            frame: w.frame,
        }
    }
}

#[derive(Debug, Deserialize)]
struct WireBuilt {
    verts: Vec<[f64; 3]>,
    faces: Vec<[usize; 3]>,
    regions: Vec<String>,
    #[serde(default)]
    colors: Option<Vec<[f64; 4]>>,
    #[serde(default)]
    uvs: Option<Vec<Option<[f64; 2]>>>,
    #[serde(default)]
    anchors: BTreeMap<String, Frame>,
    #[serde(default)]
    spans: BTreeMap<String, [f64; 2]>,
}

/// Materialize `tools/plugin_shim.py` in the default cache directory and return its path.
pub fn ensure_shim_cached() -> Result<PathBuf, PluginError> {
    if let Some(dir) = DEFAULT_SHIM_CACHE.get()
        && dir.join(".ready").is_file()
    {
        return Ok(dir.join("plugin_shim.py"));
    }
    let dir = extract_cached_bundle(
        &default_cache_root(),
        "plugin_shim",
        &[("plugin_shim.py", PLUGIN_SHIM_PY)],
    )?;
    let _ = DEFAULT_SHIM_CACHE.set(dir.clone());
    Ok(dir.join("plugin_shim.py"))
}

/// Materialize `tools/plugin_shim.py` in a specific cache root directory.
pub fn ensure_shim_cached_in(cache_root: &Path) -> Result<PathBuf, PluginError> {
    let dir = extract_cached_bundle(
        cache_root,
        "plugin_shim",
        &[("plugin_shim.py", PLUGIN_SHIM_PY)],
    )?;
    Ok(dir.join("plugin_shim.py"))
}

/// Subprocess `PartBuilder` speaking the `--describe` / `--build` JSON stdio protocol.
#[derive(Debug, Clone)]
pub struct SubprocessPartBuilder {
    pub part_name: String,
    pub command: Vec<String>,
    pub timeout: Duration,
}

impl SubprocessPartBuilder {
    pub fn new(
        part_name: impl Into<String>,
        command: Vec<String>,
        timeout: Duration,
    ) -> Result<Self, PluginError> {
        if command.is_empty() {
            return Err(PluginError::EmptyCommand);
        }
        Ok(Self {
            part_name: part_name.into(),
            command,
            timeout,
        })
    }
}

impl PartBuilder for SubprocessPartBuilder {
    fn build(
        &self,
        params: &BTreeMap<String, Value>,
        ctx: &mut PartContext,
    ) -> Result<Built, PartError> {
        let mut cmd = Command::new(&self.command[0]);
        if self.command.len() > 1 {
            cmd.args(&self.command[1..]);
        }
        cmd.arg("--build");

        let req = json!({
            "part": self.part_name,
            "part_id": ctx.part_id,
            "params": params,
            "seed": ctx.part_seed(),
            "region": ctx.region,
        });
        let payload = serde_json::to_vec(&req)
            .map_err(|e| PartError::Build(format!("failed to encode build request: {e}")))?;

        let out =
            run_process_with_timeout(&mut cmd, Some(&payload), self.timeout).map_err(|e| {
                PartError::Build(format!("failed to spawn plugin {}: {e}", self.command[0]))
            })?;

        if out.timed_out {
            return Err(PartError::Build(format!(
                "plugin part {:?} timed out after {:.0} s",
                self.part_name,
                self.timeout.as_secs_f64()
            )));
        }
        if out.status != 0 {
            let err_txt = String::from_utf8_lossy(&out.stderr);
            let msg = err_txt.trim();
            let detail = if msg.is_empty() {
                out.merged.trim()
            } else {
                msg
            };
            return Err(PartError::Build(format!(
                "plugin part {:?} failed (exit {}): {}",
                self.part_name, out.status, detail
            )));
        }

        let wire: WireBuilt = serde_json::from_slice(&out.stdout).map_err(|e| {
            PartError::Build(format!(
                "plugin part {:?} returned invalid JSON: {e}",
                self.part_name
            ))
        })?;

        if wire.regions.len() != wire.faces.len() {
            return Err(PartError::Build(format!(
                "plugin part {:?}: regions length ({}) != faces length ({})",
                self.part_name,
                wire.regions.len(),
                wire.faces.len()
            )));
        }
        for (fi, &[a, b, c]) in wire.faces.iter().enumerate() {
            if a >= wire.verts.len() || b >= wire.verts.len() || c >= wire.verts.len() {
                return Err(PartError::Build(format!(
                    "plugin part {:?}: face[{fi}] index out of bounds (verts={})",
                    self.part_name,
                    wire.verts.len()
                )));
            }
        }
        if let Some(cols) = &wire.colors
            && cols.len() != wire.verts.len()
        {
            return Err(PartError::Build(format!(
                "plugin part {:?}: colors length ({}) != verts length ({})",
                self.part_name,
                cols.len(),
                wire.verts.len()
            )));
        }
        if let Some(uvs) = &wire.uvs
            && uvs.len() != wire.verts.len()
        {
            return Err(PartError::Build(format!(
                "plugin part {:?}: uvs length ({}) != verts length ({})",
                self.part_name,
                uvs.len(),
                wire.verts.len()
            )));
        }

        let mesh = Mesh {
            verts: wire.verts,
            faces: wire.faces,
            regions: wire.regions,
            colors: wire.colors,
            uvs: wire.uvs,
        };

        Ok(Built {
            mesh,
            anchors: wire.anchors,
            spans: wire.spans,
        })
    }
}

/// Query `<command> --describe` and register all discovered parts into `registry`.
pub fn register_command_plugin(
    registry: &mut PartRegistry,
    command: &[String],
    timeout: Duration,
) -> Result<Vec<String>, PluginError> {
    if command.is_empty() {
        return Err(PluginError::EmptyCommand);
    }
    let cmd_label = command.join(" ");
    let mut cmd = Command::new(&command[0]);
    if command.len() > 1 {
        cmd.args(&command[1..]);
    }
    cmd.arg("--describe");

    let out =
        run_process_with_timeout(&mut cmd, None, timeout).map_err(|e| PluginError::Describe {
            cmd: cmd_label.clone(),
            message: e.to_string(),
        })?;

    if out.timed_out {
        return Err(PluginError::Describe {
            cmd: cmd_label,
            message: format!("timed out after {:.0} s", timeout.as_secs_f64()),
        });
    }
    if out.status != 0 {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let detail = if stderr.trim().is_empty() {
            out.merged.trim()
        } else {
            stderr.trim()
        };
        return Err(PluginError::Describe {
            cmd: cmd_label,
            message: format!("exit {}: {}", out.status, detail),
        });
    }

    let descriptors: Vec<WirePartDescriptor> =
        serde_json::from_slice(&out.stdout).map_err(|source| PluginError::DescribeJson {
            cmd: cmd_label,
            source,
        })?;

    let mut added = Vec::with_capacity(descriptors.len());
    for wire in descriptors {
        let desc: PartDescriptor = wire.into();
        let name = desc.name.clone();
        let builder = Arc::new(SubprocessPartBuilder::new(
            name.clone(),
            command.to_vec(),
            timeout,
        )?);
        registry.register_plugin(desc, builder)?;
        added.push(name);
    }
    Ok(added)
}

/// Build a `PartRegistry` containing all 12 built-in parts plus all configured `[foundry].plugins`
/// and legacy `[foundry].parts` (via embedded `plugin_shim.py`).
pub fn load_registry(profile: &Profile) -> Result<PartRegistry, PluginError> {
    let mut registry = PartRegistry::with_builtins();
    load_plugins_into(&mut registry, profile, DEFAULT_PLUGIN_TIMEOUT)?;
    Ok(registry)
}

/// Register `[foundry].plugins` and `[foundry].parts` into an existing `PartRegistry`.
pub fn load_plugins_into(
    registry: &mut PartRegistry,
    profile: &Profile,
    timeout: Duration,
) -> Result<(), PluginError> {
    for raw_cmd in &profile.plugins {
        let parts = split_command_line(raw_cmd);
        if parts.is_empty() {
            return Err(PluginError::EmptyCommand);
        }
        register_command_plugin(registry, &parts, timeout)?;
    }

    if !profile.parts.is_empty() {
        let shim = ensure_shim_cached()?;
        let python = find_python().ok_or(PluginError::PythonMissing)?;
        let mut cmd = vec![
            python.to_string_lossy().into_owned(),
            shim.to_string_lossy().into_owned(),
        ];
        if let Some(parts_dir) = &profile.parts_path {
            cmd.push("--parts-path".to_string());
            cmd.push(parts_dir.to_string_lossy().into_owned());
        }
        cmd.extend(profile.parts.iter().cloned());
        register_command_plugin(registry, &cmd, timeout)?;
    }

    Ok(())
}

pub(crate) fn find_python() -> Option<PathBuf> {
    let names: &[&str] = if cfg!(windows) {
        &["python.exe", "python", "python3.exe", "python3"]
    } else {
        &["python3", "python"]
    };
    if let Some(path_val) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_val) {
            for bin in names {
                let candidate = dir.join(bin);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

/// Split a command string into argv tokens, preserving quoted arguments and treating existing file
/// paths with spaces intact.
pub(crate) fn split_command_line(raw: &str) -> Vec<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if Path::new(trimmed).is_file() {
        return vec![trimmed.to_string()];
    }

    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut chars = trimmed.chars().peekable();
    let mut in_token = false;

    while let Some(ch) = chars.next() {
        match quote {
            Some(q) => {
                if ch == q {
                    quote = None;
                } else if ch == '\\' && chars.peek() == Some(&q) {
                    cur.push(chars.next().expect("peeked"));
                } else {
                    cur.push(ch);
                }
            }
            None => {
                if ch.is_whitespace() {
                    if in_token {
                        out.push(std::mem::take(&mut cur));
                        in_token = false;
                    }
                } else if ch == '"' || ch == '\'' {
                    quote = Some(ch);
                    in_token = true;
                } else {
                    cur.push(ch);
                    in_token = true;
                }
            }
        }
    }
    if in_token {
        out.push(cur);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use foundry_core::recipe;

    #[test]
    fn shim_cache_extraction_works_concurrently() {
        let root = std::env::temp_dir().join(format!("foundry_shim_cache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);

        let paths: Vec<PathBuf> = std::thread::scope(|scope| {
            (0..6)
                .map(|_| scope.spawn(|| ensure_shim_cached_in(&root).unwrap()))
                .collect::<Vec<_>>()
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect()
        });

        for p in &paths {
            assert_eq!(p, &paths[0]);
            assert!(p.is_file());
            assert!(p.parent().unwrap().join(".ready").is_file());
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn loads_and_builds_python_part_module_via_plugin_shim() {
        let Some(python) = find_python() else {
            return;
        };
        let tmp = std::env::temp_dir().join(format!("foundry_plugin_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let mod_file = tmp.join("test_wedge_part.py");
        std::fs::write(
            &mod_file,
            r#"
from foundry import geom
from foundry.parts import Axis, Built, Param, part
from foundry.vec import Frame

@part(
    "test_wedge",
    "prop",
    "A triangular prism wedge.",
    [
        Param("width", 1.0, "width in metres", min=0.1),
        Param("height", 0.8, "height in metres", min=0.1),
    ],
    {"base": "bottom centre", "top": "ridge"},
    [Axis("height", "z", "height", "base to ridge")],
    region="stone",
)
def build_wedge(p, ctx):
    w, h = p["width"], p["height"]
    stations = [
        geom.Station(Frame(origin=(0.0, 0.0, 0.0)), geom.rect(w, w)),
        geom.Station(Frame(origin=(0.0, 0.0, h)), [(0.0, 0.0)] * 4),
    ]
    mesh = geom.sweep(stations, ctx.region)
    return Built(
        mesh,
        {"base": Frame(), "top": Frame(origin=(0.0, 0.0, h))},
        {"height": (0.0, h)},
    )
"#,
        )
        .unwrap();

        let toml_str = format!(
            "[foundry]\nroot = \".\"\nparts = [\"test_wedge_part\"]\nparts_path = {:?}\n",
            tmp.to_string_lossy()
        );
        let prof = Profile::from_toml_str(&toml_str, &tmp, None, "test.toml").unwrap();
        let reg = load_registry(&prof).expect("load_registry must load @part plugin");
        assert!(reg.get("test_wedge").is_some());

        let rec_val = json!({
            "family": "prop",
            "name": "wedge_asset",
            "parts": [
                {"id": "w", "part": "test_wedge", "width": 1.2, "height": 0.9}
            ]
        });
        assert_eq!(recipe::check(&rec_val, &reg), Vec::<String>::new());
        let asm = recipe::assemble(&rec_val, &reg).unwrap();
        assert_eq!(asm.parts.len(), 1);
        assert_eq!(asm.mesh.faces.len(), 8);
        assert_eq!(asm.mesh.regions[0], "stone");

        // Also test a direct plugin script emitting "name" instead of "part" in --describe
        let alias_script = tmp.join("alias_plugin.py");
        std::fs::write(
            &alias_script,
            r#"
import json, sys
if "--describe" in sys.argv:
    print(json.dumps([{"name": "alias_box", "family": "prop", "region": "wood", "params": [], "anchors": {}, "frame": []}]))
else:
    req = json.load(sys.stdin)
    print(json.dumps({
        "verts": [[0,0,0],[1,0,0],[0,1,0],[0,0,1]],
        "faces": [[0,2,1],[0,1,3],[1,2,3],[2,0,3]],
        "regions": [req["region"]] * 4,
        "anchors": {},
        "spans": {}
    }))
"#,
        )
        .unwrap();
        let mut reg2 = PartRegistry::new();
        let cmd = vec![
            python.to_string_lossy().into_owned(),
            alias_script.to_string_lossy().into_owned(),
        ];
        let added = register_command_plugin(&mut reg2, &cmd, DEFAULT_PLUGIN_TIMEOUT).unwrap();
        assert_eq!(added, vec!["alias_box"]);
        let mut ctx = PartContext::new(0, "a", "wood");
        let built = reg2
            .build_with_defaults("alias_box", &BTreeMap::new(), &mut ctx)
            .unwrap();
        assert_eq!(built.mesh.faces.len(), 4);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn split_command_line_handles_quotes_and_spaces() {
        assert_eq!(
            split_command_line("python \"my dir/plugin.py\" --flag"),
            vec!["python", "my dir/plugin.py", "--flag"]
        );
    }

    #[test]
    fn plugin_receives_distinct_per_part_seed_for_different_ids() {
        let Some(python) = find_python() else {
            return;
        };
        let tmp =
            std::env::temp_dir().join(format!("foundry_plugin_seed_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let script = tmp.join("seed_echo_plugin.py");
        std::fs::write(
            &script,
            r#"
import json, random, sys
if "--describe" in sys.argv:
    print(json.dumps([{"part": "seeded_tri", "family": "prop", "region": "stone", "params": [], "anchors": {}, "frame": []}]))
else:
    req = json.load(sys.stdin)
    rng = random.Random(int(req["seed"]))
    z = round(rng.uniform(0.5, 2.5), 5)
    print(json.dumps({
        "verts": [[0,0,0],[1,0,0],[0,1,0],[0,0,z]],
        "faces": [[0,2,1],[0,1,3],[1,2,3],[2,0,3]],
        "regions": [req["region"]] * 4,
        "anchors": {},
        "spans": {}
    }))
"#,
        )
        .unwrap();

        let mut reg = PartRegistry::new();
        let cmd = vec![
            python.to_string_lossy().into_owned(),
            script.to_string_lossy().into_owned(),
        ];
        register_command_plugin(&mut reg, &cmd, DEFAULT_PLUGIN_TIMEOUT).unwrap();

        let rec = json!({
            "family": "prop",
            "name": "two_rocks",
            "seed": 7,
            "parts": [
                {"id": "rock_a", "part": "seeded_tri"},
                {"id": "rock_b", "part": "seeded_tri", "at": "world"}
            ]
        });
        let asm = foundry_core::recipe::assemble(&rec, &reg).unwrap();
        let za = asm.mesh.verts[3][2];
        let zb = asm.mesh.verts[7][2];
        assert_ne!(
            za, zb,
            "two plugin instances with distinct ids must receive distinct mixed seeds"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
