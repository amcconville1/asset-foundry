//! Building rounds, briefs, hooks, status, and reading feedback:
//! the agent's side of the round loop, matching `foundry/rounds.py`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use foundry_core::anim;
use foundry_core::parts::PartRegistry;
use foundry_core::recipe;
use serde_json::{Map, Value, json};
use thiserror::Error;

use crate::anim_run::{self, AnimBakeOptions, AnimRunError};
use crate::blender::{self, BlenderError, BlenderOutput, run_process_with_timeout};
use crate::build::{self, BuildError, BuildOptions};
use crate::catalog::{self, Catalog, CatalogError};
use crate::plugin::{self, PluginError};
use crate::profile::{Profile, ProfileError};
use crate::sheet::{self, SheetError};
use crate::style::{self, StyleError};

pub const BIBLE_MAX_CHARS: usize = 8000;
pub const DEFAULT_HOOK_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Debug, Error)]
pub enum RoundsError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error(transparent)]
    Catalog(#[from] CatalogError),
    #[error(transparent)]
    Profile(#[from] ProfileError),
    #[error(transparent)]
    Plugin(#[from] PluginError),
    #[error(transparent)]
    Build(#[from] BuildError),
    #[error(transparent)]
    Anim(#[from] AnimRunError),
    #[error(transparent)]
    Sheet(#[from] SheetError),
    #[error(transparent)]
    Style(#[from] StyleError),
    #[error("{0}")]
    Validation(String),
}

/// Build the round's variants in parallel; the round becomes `built` when every variant has a `report.json`.
pub fn build_round(
    cat: &Catalog,
    profile: &Profile,
    name: &str,
    n: u32,
    only: Option<&[String]>,
    render: bool,
) -> Result<Vec<Value>, RoundsError> {
    build_round_with_anim_runner(
        cat,
        profile,
        name,
        n,
        only,
        render,
        |script, jp, timeout| {
            let exe = blender::find(profile.blender.as_deref())?;
            let jp_str = jp.to_string_lossy();
            blender::run_embedded(&exe, script, &[&jp_str], timeout)
        },
    )
}

/// Build the round's variants with an injectable animation Blender runner (for testing).
pub fn build_round_with_anim_runner<F>(
    cat: &Catalog,
    profile: &Profile,
    name: &str,
    n: u32,
    only: Option<&[String]>,
    render: bool,
    run_anim_blender: F,
) -> Result<Vec<Value>, RoundsError>
where
    F: Fn(&str, &Path, Duration) -> Result<BlenderOutput, BlenderError> + Sync,
{
    let data = cat.round(name, n)?;
    let status = data.get("status").and_then(Value::as_str).unwrap_or("");
    if status != "building" && status != "built" {
        return Err(CatalogError::Invalid(format!(
            "round {n} is {status}; a submitted round doesn't rebuild"
        ))
        .into());
    }

    let variants: Vec<String> = data
        .get("variants")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

    let ids: Vec<String> = match only {
        Some(req) if !req.is_empty() => {
            let missing: Vec<&String> = req.iter().filter(|v| !variants.contains(v)).collect();
            if !missing.is_empty() {
                return Err(CatalogError::Invalid(format!(
                    "unknown variant(s) {missing:?} in {name} round {n}; have: {variants:?}"
                ))
                .into());
            }
            let wanted: BTreeSet<&str> = req.iter().map(String::as_str).collect();
            variants
                .iter()
                .filter(|v| wanted.contains(v.as_str()))
                .cloned()
                .collect()
        }
        _ => variants.clone(),
    };

    if ids.is_empty() {
        return Err(
            CatalogError::Invalid(format!("{name} round {n}: no variants to build")).into(),
        );
    }

    let col = cat.collection(name)?;
    let is_anim = col.get("family").and_then(Value::as_str) == Some("animation");

    let mut jobs: Vec<(Value, PathBuf)> = Vec::with_capacity(ids.len());
    for vid in &ids {
        let vdir = cat.variant_dir(name, vid)?;
        let rec_path = vdir.join("recipe.json");
        let rec_val = catalog::read_json(&rec_path)?
            .ok_or_else(|| CatalogError::Invalid(format!("{name} {vid}: missing recipe.json")))?;
        jobs.push((rec_val, vdir));
    }

    let has_clips = jobs.iter().any(|(r, _)| r.get("clips").is_some());
    let reports: Vec<Value> = if is_anim || has_clips {
        let anim_opts = AnimBakeOptions {
            render,
            ..Default::default()
        };
        let workers = profile.parallel.max(1).min(jobs.len());
        let next_idx = AtomicUsize::new(0);
        let slots: Vec<Mutex<Option<Result<Value, RoundsError>>>> =
            (0..jobs.len()).map(|_| Mutex::new(None)).collect();

        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    loop {
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= jobs.len() {
                            break;
                        }
                        let (ref spec_d, ref vdir) = jobs[idx];
                        let rep =
                            bake_one_variant(spec_d, vdir, profile, &anim_opts, &run_anim_blender);
                        let mut guard = slots[idx]
                            .lock()
                            .unwrap_or_else(|poison| poison.into_inner());
                        *guard = Some(rep);
                    }
                });
            }
        });

        let mut out = Vec::with_capacity(jobs.len());
        for slot in slots {
            let res = slot
                .into_inner()
                .unwrap_or_else(|poison| poison.into_inner())
                .expect("every animation job slot filled");
            out.push(res?);
        }
        out
    } else {
        let opts = BuildOptions {
            render,
            ..Default::default()
        };
        build::build_many(&jobs, profile, &opts)?
    };

    let mut all_built = true;
    for vid in &variants {
        let vdir = cat.variant_dir(name, vid)?;
        if !vdir.join("report.json").exists() {
            all_built = false;
            break;
        }
    }
    if all_built {
        cat.set_status(name, n, "built")?;
    }

    if render {
        sheet::compose_round_sheet(&cat.round_dir(name, n)?, &variants)?;
    }

    let mut out = Vec::with_capacity(ids.len());
    for (vid, rep) in ids.into_iter().zip(reports) {
        let mut obj = rep.as_object().cloned().unwrap_or_else(Map::new);
        obj.insert("id".to_string(), json!(vid));
        out.push(Value::Object(obj));
    }
    Ok(out)
}

fn bake_one_variant<F>(
    spec_d: &Value,
    vdir: &Path,
    profile: &Profile,
    anim_opts: &AnimBakeOptions,
    run_anim_blender: &F,
) -> Result<Value, RoundsError>
where
    F: Fn(&str, &Path, Duration) -> Result<BlenderOutput, BlenderError>,
{
    let rep = match anim_run::bake_anim_with_runner(
        spec_d,
        vdir,
        Some(&profile.root),
        None,
        anim_opts,
        |script, jp, timeout| run_anim_blender(script, jp, timeout),
    ) {
        Ok(arep) => {
            let anim_sheet = vdir.join("anim_sheet.png");
            if anim_sheet.is_file()
                && let Err(e) = fs::copy(&anim_sheet, vdir.join("sheet.png"))
            {
                json!({
                    "ok": false,
                    "kind": "animation",
                    "stats": {},
                    "rules": [],
                    "errors": [e.to_string()],
                })
            } else {
                let warns: usize = arep
                    .clips
                    .iter()
                    .map(|c| {
                        let rw = c
                            .get("reach_warnings")
                            .and_then(Value::as_array)
                            .map_or(0, Vec::len);
                        let qw = c
                            .get("qa")
                            .and_then(|q| q.get("qa_warnings"))
                            .and_then(Value::as_array)
                            .map_or(0, Vec::len);
                        rw + qw
                    })
                    .sum();
                let clip_count = arep.clips.len();
                json!({
                    "ok": arep.ok,
                    "kind": "animation",
                    "name": arep.name,
                    "clips": arep.clips,
                    "stats": {
                        "clips": clip_count,
                        "warnings": warns,
                    },
                    "rules": [],
                    "errors": [],
                })
            }
        }
        Err(exc) => json!({
            "ok": false,
            "kind": "animation",
            "stats": {},
            "rules": [],
            "errors": [exc.to_string()],
        }),
    };

    catalog::write_json(&vdir.join("report.json"), &rep)?;
    Ok(rep)
}

/// Replace a variant's recipe before submission; validates before writing and preserves lineage.
pub fn replace_recipe(
    cat: &Catalog,
    name: &str,
    vid: &str,
    recipe_val: &Value,
    specs: Option<&PartRegistry>,
) -> Result<(), RoundsError> {
    let col = cat.collection(name)?;
    let col_family = col
        .get("family")
        .and_then(Value::as_str)
        .ok_or_else(|| CatalogError::Invalid(format!("{name}: missing collection family")))?;
    let round_n = catalog::parse_round(vid)?;
    let data = cat.round(name, round_n)?;
    let status = data.get("status").and_then(Value::as_str).unwrap_or("");
    if status != "building" && status != "built" {
        return Err(CatalogError::Invalid(format!(
            "{vid}: round is {status}; start a new round instead"
        ))
        .into());
    }

    let variants: Vec<&str> = data
        .get("variants")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    if !variants.contains(&vid) {
        return Err(CatalogError::Invalid(format!(
            "{vid}: not in {name} round {round_n}; variants: {variants:?}"
        ))
        .into());
    }

    let is_anim = col_family == "animation" || recipe_val.get("clips").is_some();
    if is_anim {
        anim::validate_anim_spec(recipe_val, None, None)
            .map_err(|e| RoundsError::Validation(e.to_string()))?;
    } else {
        let fallback;
        let reg = match specs {
            Some(s) => s,
            None => {
                fallback = PartRegistry::with_builtins();
                &fallback
            }
        };
        let mut errors = recipe::check(recipe_val, reg);
        if let Some(rfam) = recipe_val.get("family").and_then(Value::as_str)
            && !rfam.is_empty()
            && rfam != col_family
        {
            errors.push(format!(
                "family is {rfam:?}, expected {col_family:?} for collection {name:?}"
            ));
        }
        if !errors.is_empty() {
            return Err(RoundsError::Validation(errors.join("; ")));
        }
    }

    let mut clean = recipe_val
        .as_object()
        .cloned()
        .ok_or_else(|| RoundsError::Validation("recipe must be a JSON object".to_string()))?;
    clean.remove("lineage");
    catalog::write_json(
        &cat.variant_dir(name, vid)?.join("recipe.json"),
        &Value::Object(clean),
    )?;
    Ok(())
}

/// Render a Python `str.format`-style hook template supporting `{collection}`, `{round}`,
/// `{catalog}`, and escaped literal braces `{{` / `}}`.
pub fn format_hook_template(template: &str, collection: &str, round: u32, catalog: &str) -> String {
    let round_str = round.to_string();
    let mut out = String::with_capacity(template.len() + 32);
    let bytes = template.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let rest = &template[i..];
        if rest.starts_with("{{") {
            out.push('{');
            i += 2;
        } else if rest.starts_with("}}") {
            out.push('}');
            i += 2;
        } else if rest.starts_with("{collection}") {
            out.push_str(collection);
            i += "{collection}".len();
        } else if rest.starts_with("{round}") {
            out.push_str(&round_str);
            i += "{round}".len();
        } else if rest.starts_with("{catalog}") {
            out.push_str(catalog);
            i += "{catalog}".len();
        } else {
            let ch = rest.chars().next().expect("non-empty slice");
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// Run the profile's hook for `event` (e.g. `hooks.ready = "python notify.py {collection} {round}"`).
pub fn notify(profile: &Profile, event: &str, name: &str, n: u32) -> Option<String> {
    let template = profile.hooks.get(event)?;
    if template.trim().is_empty() {
        return None;
    }
    let catalog_str = profile.catalog.to_string_lossy();
    let cmd_str = format_hook_template(template, name, n, &catalog_str);

    let mut cmd = shell_command(&cmd_str, &profile.root);
    let out = match run_process_with_timeout(&mut cmd, None, DEFAULT_HOOK_TIMEOUT) {
        Ok(o) => o,
        Err(e) => return Some(format!("hook {event}: error {e}")),
    };

    let stdout_s = String::from_utf8_lossy(&out.stdout);
    let stderr_s = String::from_utf8_lossy(&out.stderr);
    let out_tail = tail_chars(stdout_s.trim(), 300);
    let err_tail = tail_chars(stderr_s.trim(), 300);
    let msg = format!("hook {event}: exit {} {out_tail} {err_tail}", out.status);
    Some(msg.trim().to_string())
}

/// The last reviewed round (or round `n`) in the form an agent plans the next round from.
pub fn feedback(cat: &Catalog, name: &str, n: Option<u32>) -> Result<Value, RoundsError> {
    let col = cat.collection(name)?;
    let rounds = cat.rounds(name)?;
    let round_n = match n {
        Some(num) => num,
        None => {
            let mut reviewed = Vec::new();
            for r in &rounds {
                let rdata = cat.round(name, *r)?;
                if rdata.get("status").and_then(Value::as_str) == Some("reviewed") {
                    reviewed.push(*r);
                }
            }
            *reviewed.last().ok_or_else(|| {
                CatalogError::Invalid(format!(
                    "{name}: no reviewed round yet (rounds: {rounds:?})"
                ))
            })?
        }
    };

    let r = cat.round(name, round_n)?;
    let mut use_grp = Vec::new();
    let mut like_grp = Vec::new();
    let mut cut_grp = Vec::new();
    let mut none_grp = Vec::new();

    let variants = r
        .get("variants")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    for vid_val in variants {
        let Some(vid) = vid_val.as_str() else {
            continue;
        };
        let d = cat.variant_dir(name, vid)?;
        let verdicts = catalog::read_json_or(&d.join("verdicts.json"), json!({}))?;
        let lineage = catalog::read_json_or(&d.join("lineage.json"), json!({}))?;

        let mut reviews = Vec::new();
        let mut verdict_vals: Vec<Option<&str>> = Vec::new();
        if let Some(vmap) = verdicts.as_object() {
            let mut keys: Vec<&String> = vmap.keys().collect();
            keys.sort();
            for by in keys {
                let vobj = &vmap[by];
                verdict_vals.push(vobj.get("verdict").and_then(Value::as_str));
                let mut rv = vobj.as_object().cloned().unwrap_or_else(Map::new);
                rv.insert("by".to_string(), json!(by));
                reviews.push(Value::Object(rv));
            }
        }

        let entry = json!({
            "id": vid,
            "recipe": d.join("recipe.json").to_string_lossy(),
            "sheet": d.join("sheet.png").to_string_lossy(),
            "brief": lineage.get("brief").and_then(Value::as_str).unwrap_or(""),
            "parents": lineage.get("parents").cloned().unwrap_or_else(|| json!([])),
            "reviews": reviews,
        });

        match strongest(&verdict_vals) {
            "use" => use_grp.push(entry),
            "like" => like_grp.push(entry),
            "cut" => cut_grp.push(entry),
            _ => none_grp.push(entry),
        }
    }

    Ok(json!({
        "collection": name,
        "family": col.get("family").cloned().unwrap_or(Value::Null),
        "ask": col.get("ask").cloned().unwrap_or(Value::Null),
        "round": round_n,
        "status": r.get("status").cloned().unwrap_or(Value::Null),
        "round_notes": r.get("notes").cloned().unwrap_or_else(|| json!({})),
        "use": use_grp,
        "like": like_grp,
        "cut": cut_grp,
        "none": none_grp,
    }))
}

fn strongest<'a>(verdicts: &[Option<&'a str>]) -> &'a str {
    for target in ["use", "like", "cut"] {
        if verdicts.contains(&Some(target)) {
            return target;
        }
    }
    "none"
}

/// Human- and agent-readable feedback text matching `foundry/rounds.py:feedback_text`.
pub fn feedback_text(fb: &Value) -> String {
    let collection = fb.get("collection").and_then(Value::as_str).unwrap_or("");
    let family = fb.get("family").and_then(Value::as_str).unwrap_or("");
    let round_n = fb.get("round").and_then(Value::as_u64).unwrap_or(0);
    let status = fb.get("status").and_then(Value::as_str).unwrap_or("");
    let ask = fb.get("ask").and_then(Value::as_str).unwrap_or("");

    let mut lines = vec![
        format!("{collection} ({family}), round {round_n} [{status}]"),
        format!("ask: {ask}"),
    ];

    if let Some(notes) = fb.get("round_notes").and_then(Value::as_object) {
        for (by, note_val) in notes {
            if let Some(note) = note_val.as_str() {
                let trimmed = note.trim();
                if !trimmed.is_empty() {
                    lines.push(format!("round note ({by}): {trimmed}"));
                }
            }
        }
    }

    let titles = [
        ("use", "USE (done: take these to the game)"),
        (
            "like",
            "LIKED (answer every comment and mark in the next round)",
        ),
        ("cut", "CUT (don't bring these back; read why)"),
        ("none", "NO VERDICT"),
    ];

    for (key, title) in titles {
        let Some(entries) = fb.get(key).and_then(Value::as_array) else {
            continue;
        };
        if entries.is_empty() {
            continue;
        }
        lines.push(String::new());
        lines.push(title.to_string());
        for e in entries {
            let id = e.get("id").and_then(Value::as_str).unwrap_or("");
            let brief_s = e.get("brief").and_then(Value::as_str).unwrap_or("");
            let parents: Vec<&str> = e
                .get("parents")
                .and_then(Value::as_array)
                .map(|arr| arr.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default();
            let parents_str = if parents.is_empty() {
                String::new()
            } else {
                format!(" from {}", parents.join(", "))
            };
            lines.push(format!("  {id}{parents_str}: {brief_s}"));

            if let Some(reviews) = e.get("reviews").and_then(Value::as_array) {
                for rv in reviews {
                    let by = rv.get("by").and_then(Value::as_str).unwrap_or("");
                    if let Some(comment) = rv.get("comment").and_then(Value::as_str)
                        && !comment.is_empty()
                    {
                        lines.push(format!("    {by}: \"{comment}\""));
                    }
                    if let Some(marks) = rv.get("marks").and_then(Value::as_array) {
                        for m in marks {
                            let n_str = match m.get("n") {
                                Some(Value::Number(num)) => num.to_string(),
                                Some(Value::String(s)) => s.clone(),
                                _ => "?".to_string(),
                            };
                            let kind = m.get("kind").and_then(Value::as_str).unwrap_or("?");
                            let note = m.get("note").and_then(Value::as_str).unwrap_or("");
                            let where_s = format_where(m);
                            lines.push(format!(
                                "    {by} mark {n_str} ({kind}, {where_s}): \"{note}\""
                            ));
                        }
                    }
                }
            }
            let recipe_s = e.get("recipe").and_then(Value::as_str).unwrap_or("");
            lines.push(format!("    recipe: {recipe_s}"));
        }
    }

    lines.join("\n")
}

fn format_where(mark: &Value) -> String {
    let kind = mark.get("kind").and_then(Value::as_str).unwrap_or("");
    if kind == "frame" {
        let clip = mark.get("clip").and_then(Value::as_str).unwrap_or("?");
        let frame = match mark.get("frame") {
            Some(Value::Number(n)) => n.to_string(),
            Some(Value::String(s)) => s.clone(),
            _ => "?".to_string(),
        };
        return format!("{clip} @ f{frame}");
    }
    if kind == "area" {
        let parts: Vec<&str> = mark
            .get("parts")
            .and_then(Value::as_array)
            .map(|arr| arr.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        return format!("parts {}", parts.join(", "));
    }

    let part = mark.get("part").and_then(Value::as_str).unwrap_or("?");
    let mut extra_bits: Vec<String> = Vec::new();
    if let Some(at) = mark.get("at").and_then(Value::as_object) {
        let parts: Vec<String> = at
            .iter()
            .map(|(k, v)| {
                if let Some(f) = v.as_f64() {
                    format!("{k} {f:.2}")
                } else if let Some(s) = v.as_str() {
                    format!("{k} {s}")
                } else {
                    format!("{k} {v}")
                }
            })
            .collect();
        let joined = parts.join(", ");
        if !joined.is_empty() {
            extra_bits.push(joined);
        }
    }
    if kind == "drag"
        && let Some(axis) = mark.get("axis").and_then(Value::as_str)
        && !axis.is_empty()
    {
        let param = mark
            .get("param")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(|p| format!(" (changes {p})"))
            .unwrap_or_default();
        let metres = mark.get("metres").and_then(Value::as_f64).unwrap_or(0.0);
        extra_bits.push(format!("arrow {metres:+.3} m along {axis}{param}"));
    }

    if extra_bits.is_empty() {
        part.to_string()
    } else {
        format!("{part}: {}", extra_bits.join("; "))
    }
}

/// Status summary for a collection across all its rounds.
pub fn status_text(cat: &Catalog, name: &str) -> Result<String, RoundsError> {
    let col = cat.collection(name)?;
    let family = col.get("family").and_then(Value::as_str).unwrap_or("");
    let status = col.get("status").and_then(Value::as_str).unwrap_or("");
    let ask = col.get("ask").and_then(Value::as_str).unwrap_or("");
    let mut lines = vec![format!("{name} ({family}, {status}): {ask}")];

    for n in cat.rounds(name)? {
        let r = cat.round(name, n)?;
        let r_status = r.get("status").and_then(Value::as_str).unwrap_or("");
        let variants = r
            .get("variants")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);

        let mut counts = BTreeMap::from([("use", 0usize), ("like", 0usize), ("cut", 0usize)]);
        let mut bad = Vec::new();
        for vid_val in variants {
            let Some(vid) = vid_val.as_str() else {
                continue;
            };
            let d = cat.variant_dir(name, vid)?;
            let verdicts = catalog::read_json_or(&d.join("verdicts.json"), json!({}))?;
            if let Some(vmap) = verdicts.as_object() {
                for v in vmap.values() {
                    if let Some(kind) = v.get("verdict").and_then(Value::as_str)
                        && let Some(cnt) = counts.get_mut(kind)
                    {
                        *cnt += 1;
                    }
                }
            }
            if let Some(rep) = catalog::read_json(&d.join("report.json"))?
                && !rep.get("ok").and_then(Value::as_bool).unwrap_or(false)
            {
                let failed = catalog::failed_rules(&rep);
                let detail = if failed.is_empty() {
                    "error".to_string()
                } else {
                    failed.join(", ")
                };
                bad.push(format!("{vid} ({detail})"));
            }
        }

        let verdict_bits: Vec<String> = ["use", "like", "cut"]
            .into_iter()
            .filter_map(|k| {
                let c = counts[k];
                (c > 0).then(|| format!("{k} {c}"))
            })
            .collect();
        let verdicts_str = if verdict_bits.is_empty() {
            String::new()
        } else {
            format!("; {}", verdict_bits.join(", "))
        };
        let bad_str = if bad.is_empty() {
            String::new()
        } else {
            format!("; failing: {}", bad.join("; "))
        };
        lines.push(format!(
            "  round {n}: {r_status}, {} variants{verdicts_str}{bad_str}",
            variants.len()
        ));
    }

    Ok(lines.join("\n"))
}

fn read_bible(paths: &[PathBuf]) -> Vec<Value> {
    let mut out = Vec::with_capacity(paths.len());
    for p in paths {
        let fname = p
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        if p.is_file() {
            let bytes = fs::read(p).unwrap_or_default();
            let raw = String::from_utf8_lossy(&bytes).trim().to_string();
            let char_count = raw.chars().count();
            let truncated = char_count > BIBLE_MAX_CHARS;
            let text = if truncated {
                let prefix: String = raw.chars().take(BIBLE_MAX_CHARS).collect();
                format!("{prefix}\n... (truncated)")
            } else {
                raw
            };
            out.push(json!({
                "path": p.to_string_lossy(),
                "name": fname,
                "text": text,
                "truncated": truncated,
                "missing": false,
            }));
        } else {
            out.push(json!({
                "path": p.to_string_lossy(),
                "name": fname,
                "text": "",
                "truncated": false,
                "missing": true,
            }));
        }
    }
    out
}

/// Prompt-ready packet: style bible/rules, family budgets/tints/guidance, parts schemas,
/// optional prior round feedback + inline parent recipes, and exact next commands.
pub fn brief(
    cat: &Catalog,
    profile: &Profile,
    name: &str,
    n: Option<u32>,
) -> Result<Value, RoundsError> {
    let col = cat.collection(name)?;
    let col_family = col
        .get("family")
        .and_then(Value::as_str)
        .ok_or_else(|| CatalogError::Invalid(format!("{name}: missing collection family")))?;
    let fam = profile.family(col_family);
    let specs = plugin::load_registry(profile)?;

    let parts_list: Vec<Value> = specs
        .iter()
        .filter(|(_, s)| s.family == col_family || s.family == "any")
        .map(|(_, s)| s.describe())
        .collect();

    let existing = cat.rounds(name)?;
    let mut fb: Option<Value> = None;
    let (next_round, target) = match n {
        None => {
            let mut reviewed = Vec::new();
            for r in &existing {
                let rdata = cat.round(name, *r)?;
                if rdata.get("status").and_then(Value::as_str) == Some("reviewed") {
                    reviewed.push(*r);
                }
            }
            if let Some(&last_rev) = reviewed.last() {
                fb = Some(feedback(cat, name, Some(last_rev))?);
                (existing.last().copied().unwrap_or(0) + 1, fam.round_next)
            } else if let Some(&last_ex) = existing.last() {
                (last_ex, fam.round_next)
            } else {
                (1, fam.round_first)
            }
        }
        Some(0) => (1, fam.round_first),
        Some(rn) => {
            fb = Some(feedback(cat, name, Some(rn))?);
            (rn + 1, fam.round_next)
        }
    };

    let mut parent_recipes = Map::new();
    if let Some(fb_val) = &fb {
        for key in ["use", "like"] {
            if let Some(arr) = fb_val.get(key).and_then(Value::as_array) {
                for entry in arr {
                    if let (Some(vid), Some(rec_p)) = (
                        entry.get("id").and_then(Value::as_str),
                        entry.get("recipe").and_then(Value::as_str),
                    ) && let Some(rec_data) = catalog::read_json(Path::new(rec_p))?
                    {
                        parent_recipes.insert(vid.to_string(), rec_data);
                    }
                }
            }
        }
    }

    let contract = style::load_contract(profile.style.contract.as_deref())?;
    let anchor = style::resolve_anchor(profile, col_family, contract.as_ref(), Some(cat))?;
    let req_anchors: &[String] = contract
        .as_ref()
        .map(|c| c.anchors.required.as_slice())
        .unwrap_or(&[]);
    let anchor_warning = if req_anchors.iter().any(|r| r == col_family)
        && !anchor.as_ref().is_some_and(|a| a.exists)
    {
        Some(format!(
            "family '{col_family}' is a required golden anchor in style.toml and is not locked yet; \
             after picking a winner, run `foundry style anchor {col_family} {name} <variant>`"
        ))
    } else {
        None
    };

    let mut commands = vec![
        "foundry check <recipes...>".to_string(),
        format!(
            "foundry round new {name} <recipes...> --brief \"<one-line summary of round {next_round}>\""
        ),
        format!("foundry round fix {name} r{next_round}-A <fixed.json>"),
    ];
    if fam.approval == "eval" {
        commands.push(format!("foundry eval {name} --auto-approve"));
        commands.push(format!("foundry export {name} --close"));
    } else {
        commands.push(format!("foundry eval {name}"));
        commands.push(format!("foundry round submit {name}"));
        let has_use = fb
            .as_ref()
            .and_then(|f| f.get("use"))
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty());
        if has_use {
            commands.push(format!("foundry export {name}"));
        }
    }

    let budgets = json!({
        "tri_budget": fam.tri_budget,
        "sockets": fam.sockets,
        "size_min": fam.size_min,
        "size_max": fam.size_max,
        "allow_open": fam.allow_open,
        "extent": fam.extent,
        "round_first": fam.round_first,
        "round_next": fam.round_next,
        "grounded": fam.grounded,
        "aspect_min": fam.aspect_min,
        "aspect_max": fam.aspect_max,
        "region_max_share": fam.region_max_share,
        "min_silhouette_px": fam.min_silhouette_px,
    });

    Ok(json!({
        "collection": name,
        "family": col_family,
        "ask": col.get("ask").cloned().unwrap_or(Value::Null),
        "status": col.get("status").cloned().unwrap_or(Value::Null),
        "next_round": next_round,
        "target_variants": target,
        "style": {
            "rules": profile.style.rules,
            "bible": read_bible(&profile.style.bible),
            "contract": contract.map(|c| c.to_json()),
            "anchor": anchor,
            "anchor_warning": anchor_warning,
        },
        "family_config": {
            "approval": fam.approval,
            "budgets": budgets,
            "region_tints": fam.region_tints,
            "guidance": fam.guidance,
            "export_dir": fam.export_dir,
        },
        "parts": parts_list,
        "feedback": fb,
        "parent_recipes": parent_recipes,
        "next_commands": commands,
    }))
}

/// Render a brief packet as prompt-ready markdown/text matching `foundry/rounds.py:brief_text`.
pub fn brief_text(data: &Value) -> String {
    let collection = data.get("collection").and_then(Value::as_str).unwrap_or("");
    let family = data.get("family").and_then(Value::as_str).unwrap_or("");
    let next_round = data.get("next_round").and_then(Value::as_u64).unwrap_or(1);
    let target_variants = data
        .get("target_variants")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let ask = data.get("ask").and_then(Value::as_str).unwrap_or("");

    let mut lines = vec![
        format!(
            "# Brief: {collection} ({family}) — round {next_round} (target: {target_variants} variants)"
        ),
        format!("ask: {ask}"),
    ];

    let style = data.get("style");
    if let Some(warn) = style
        .and_then(|s| s.get("anchor_warning"))
        .and_then(Value::as_str)
        && !warn.is_empty()
    {
        lines.push(String::new());
        lines.push(format!("NOTE: {warn}"));
    }

    if let Some(rules) = style.and_then(|s| s.get("rules")).and_then(Value::as_array)
        && !rules.is_empty()
    {
        lines.push(String::new());
        lines.push("## Style rules".to_string());
        for r in rules {
            if let Some(rs) = r.as_str() {
                lines.push(format!("- {rs}"));
            }
        }
    }

    if let Some(contract) = style
        .and_then(|s| s.get("contract"))
        .filter(|v| v.is_object())
    {
        let meta = contract.get("meta").and_then(Value::as_object);
        let props = contract.get("proportions").and_then(Value::as_object);
        let pal = contract.get("palette").and_then(Value::as_object);
        let cname = meta
            .and_then(|m| m.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("unnamed");
        let cstatus = meta
            .and_then(|m| m.get("status"))
            .and_then(Value::as_str)
            .unwrap_or("draft");
        lines.push(String::new());
        lines.push(format!("## Style contract ({cname}, {cstatus})"));
        if let Some(summary) = meta
            .and_then(|m| m.get("summary"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            lines.push(format!("summary: {summary}"));
        }
        if let Some(p) = props
            && !p.is_empty()
        {
            let bits: Vec<String> = p
                .iter()
                .map(|(k, v)| match v {
                    Value::String(s) => format!("{k}={s}"),
                    _ => format!("{k}={v}"),
                })
                .collect();
            lines.push(format!("proportions: {}", bits.join(", ")));
        }
        if let Some(pal_obj) = pal {
            if let Some(prules) = pal_obj.get("rules").and_then(Value::as_array) {
                for r in prules {
                    if let Some(rs) = r.as_str() {
                        lines.push(format!("- palette: {rs}"));
                    }
                }
            }
            if let Some(pavoid) = pal_obj.get("avoid").and_then(Value::as_array) {
                for a in pavoid {
                    if let Some(as_str) = a.as_str() {
                        lines.push(format!("- avoid: {as_str}"));
                    }
                }
            }
        }
    }

    if let Some(anchor) = style
        .and_then(|s| s.get("anchor"))
        .filter(|a| a.get("exists").and_then(Value::as_bool) == Some(true))
    {
        let aref = anchor.get("ref").and_then(Value::as_str).unwrap_or("");
        lines.push(String::new());
        lines.push(format!("## Golden anchor ({family}: {aref})"));
        if let Some(sp) = anchor.get("sheet_path").and_then(Value::as_str) {
            lines.push(format!("sheet: {sp}"));
        }
        if let Some(st) = anchor.get("stats").filter(|v| v.is_object()) {
            let tris = st
                .get("tris")
                .map(|v| match v {
                    Value::Number(n) => n.to_string(),
                    _ => "?".to_string(),
                })
                .unwrap_or_else(|| "?".to_string());
            let size = st.get("size").cloned().unwrap_or(Value::Null);
            lines.push(format!("stats: {tris} tris, size={size}"));
        }
        if let Some(rec) = anchor.get("recipe").filter(|v| !v.is_null()) {
            lines.push(
                "Match the proportions, detail density and shape grammar of this locked anchor:"
                    .to_string(),
            );
            if let Ok(pretty) = serde_json::to_string_pretty(rec) {
                lines.push(pretty);
            }
        }
    }

    if let Some(bible) = style.and_then(|s| s.get("bible")).and_then(Value::as_array)
        && !bible.is_empty()
    {
        lines.push(String::new());
        lines.push("## Art bible".to_string());
        for doc in bible {
            let dname = doc.get("name").and_then(Value::as_str).unwrap_or("");
            if doc.get("missing").and_then(Value::as_bool) == Some(true) {
                let dpath = doc.get("path").and_then(Value::as_str).unwrap_or("");
                lines.push(format!("### {dname} (MISSING: {dpath})"));
            } else {
                lines.push(format!("### {dname}"));
                lines.push(
                    doc.get("text")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                );
            }
        }
    }

    if let Some(fc) = data.get("family_config") {
        let mut budget_bits = Vec::new();
        if let Some(b) = fc.get("budgets") {
            if let Some(tb) = b.get("tri_budget").and_then(Value::as_u64) {
                budget_bits.push(format!("tri_budget={tb}"));
            }
            if let Some(socks) = b.get("sockets").and_then(Value::as_array)
                && !socks.is_empty()
            {
                budget_bits.push(format!("sockets={}", Value::Array(socks.clone())));
            }
            let smin = b.get("size_min").filter(|v| !v.is_null());
            let smax = b.get("size_max").filter(|v| !v.is_null());
            if smin.is_some() || smax.is_some() {
                let lo = smin
                    .and_then(Value::as_f64)
                    .map(fmt_num)
                    .unwrap_or_else(|| "0".to_string());
                let hi = smax
                    .and_then(Value::as_f64)
                    .map(fmt_num)
                    .unwrap_or_else(|| "∞".to_string());
                budget_bits.push(format!("size={lo}..{hi} m"));
            }
            if let Some(ext) = b.get("extent").and_then(Value::as_f64) {
                budget_bits.push(format!("extent={} m", fmt_num(ext)));
            }
            if b.get("allow_open").and_then(Value::as_bool) == Some(true) {
                budget_bits.push("allow_open=true".to_string());
            }
            if b.get("grounded").and_then(Value::as_bool) == Some(true) {
                budget_bits.push("grounded=true (z=0)".to_string());
            }
            let amin = b.get("aspect_min").filter(|v| !v.is_null());
            let amax = b.get("aspect_max").filter(|v| !v.is_null());
            if amin.is_some() || amax.is_some() {
                let lo = amin
                    .and_then(Value::as_f64)
                    .map(fmt_num)
                    .unwrap_or_else(|| "0".to_string());
                let hi = amax
                    .and_then(Value::as_f64)
                    .map(fmt_num)
                    .unwrap_or_else(|| "∞".to_string());
                budget_bits.push(format!("aspect={lo}..{hi}"));
            }
            if let Some(rms) = b.get("region_max_share").and_then(Value::as_object)
                && !rms.is_empty()
            {
                budget_bits.push(format!("region_max_share={}", Value::Object(rms.clone())));
            }
            if let Some(mpx) = b.get("min_silhouette_px").and_then(Value::as_u64) {
                budget_bits.push(format!("min_silhouette_px={mpx}"));
            }
        }

        let approval = fc
            .get("approval")
            .and_then(Value::as_str)
            .unwrap_or("human");
        lines.push(String::new());
        lines.push(format!("## Family: {family} (approval: {approval})"));
        if !budget_bits.is_empty() {
            lines.push(format!("budgets: {}", budget_bits.join(", ")));
        }
        if let Some(guidance) = fc.get("guidance").and_then(Value::as_str)
            && !guidance.is_empty()
        {
            lines.push(format!("guidance: {guidance}"));
        }
        if let Some(tints) = fc.get("region_tints").and_then(Value::as_object) {
            let mut keys: Vec<&str> = tints.keys().map(String::as_str).collect();
            keys.sort_unstable();
            lines.push(format!("regions: {}", keys.join(", ")));
        }
    }

    lines.push(String::new());
    lines.push("## Parts".to_string());
    if let Some(parts) = data.get("parts").and_then(Value::as_array) {
        for s in parts {
            let pname = s.get("part").and_then(Value::as_str).unwrap_or("");
            let pfam = s.get("family").and_then(Value::as_str).unwrap_or("");
            let preg = s.get("region").and_then(Value::as_str).unwrap_or("");
            let pdoc = s.get("doc").and_then(Value::as_str).unwrap_or("");
            lines.push(format!("- {pname} ({pfam}, region {preg}): {pdoc}"));

            let params_str = s
                .get("params")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|p| {
                            let name = p.get("name").and_then(Value::as_str)?;
                            let def = p.get("default")?;
                            Some(format!("{name}={def}"))
                        })
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .unwrap_or_default();
            lines.push(format!("  params: {params_str}"));

            let anchors_str = s
                .get("anchors")
                .and_then(Value::as_object)
                .map(|map| {
                    let mut ks: Vec<&str> = map.keys().map(String::as_str).collect();
                    ks.sort_unstable();
                    ks.join(", ")
                })
                .unwrap_or_default();
            lines.push(format!("  anchors: {anchors_str}"));

            if let Some(frames) = s.get("frame").and_then(Value::as_array)
                && !frames.is_empty()
            {
                let axes_str = frames
                    .iter()
                    .filter_map(|a| {
                        let name = a.get("name").and_then(Value::as_str)?;
                        let along = a.get("along").and_then(Value::as_str)?;
                        let param = a.get("param").and_then(Value::as_str).unwrap_or("None");
                        Some(format!("{name} ({along} -> {param})"))
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                lines.push(format!("  axes: {axes_str}"));
            }
        }
    }

    if let Some(fb) = data.get("feedback").filter(|v| v.is_object()) {
        let rnum = fb.get("round").and_then(Value::as_u64).unwrap_or(0);
        lines.push(String::new());
        lines.push(format!("## Feedback (round {rnum})"));
        lines.push(feedback_text(fb));
    }

    if let Some(parents) = data
        .get("parent_recipes")
        .and_then(Value::as_object)
        .filter(|m| !m.is_empty())
    {
        lines.push(String::new());
        lines.push("## Parent recipes (use / liked)".to_string());
        for (vid, rec_data) in parents {
            lines.push(format!("### {vid}"));
            if let Ok(pretty) = serde_json::to_string_pretty(rec_data) {
                lines.push(pretty);
            }
        }
    }

    lines.push(String::new());
    lines.push("## Next commands".to_string());
    if let Some(cmds) = data.get("next_commands").and_then(Value::as_array) {
        for c in cmds {
            if let Some(cs) = c.as_str() {
                lines.push(cs.to_string());
            }
        }
    }

    lines.join("\n")
}

fn fmt_num(v: f64) -> String {
    if v.fract() == 0.0 {
        format!("{v:.1}")
    } else {
        format!("{v}")
    }
}

use crate::util::tail_chars;

fn shell_command(cmd_str: &str, cwd: &Path) -> Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let mut c = Command::new("cmd");
        c.raw_arg(format!("/S /C \"{cmd_str}\""));
        if cwd.is_dir() {
            c.current_dir(cwd);
        }
        c
    }
    #[cfg(not(windows))]
    {
        let mut c = Command::new("sh");
        c.arg("-c").arg(cmd_str);
        if cwd.is_dir() {
            c.current_dir(cwd);
        }
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugin::find_python;
    use foundry_core::parts::PartRegistry;
    use foundry_core::recipe;
    use image::{GrayImage, Luma, Rgb, RgbImage};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn temp_dir(tag: &str) -> PathBuf {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("foundry_rounds_{tag}_{}_{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn block_recipe(name: &str, family: &str, brief: &str, parents: &[&str]) -> Value {
        json!({
            "family": family,
            "name": name,
            "brief": brief,
            "parts": [{"id": "b", "part": "block"}],
            "lineage": {"parents": parents, "answers": []},
        })
    }

    fn fake_build(cat: &Catalog, col: &str, vid: &str, ok: bool) {
        let d = cat.variant_dir(col, vid).unwrap();
        catalog::write_json(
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
    }

    fn gl(p: &[Value]) -> Value {
        let x = p[0].as_f64().unwrap();
        let y = p[1].as_f64().unwrap();
        let z = p[2].as_f64().unwrap();
        json!([x, z, -y])
    }

    fn sword_recipe() -> Value {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("examples")
            .join("weapon")
            .join("greatsword.json");
        recipe::load_str(&fs::read_to_string(path).unwrap(), "greatsword").unwrap()
    }

    #[test]
    fn build_round_geometry_no_render_marks_built_and_respects_only() {
        let dir = temp_dir("geom");
        let prof = Profile::default_in(&dir);
        let cat = Catalog::new(&prof.catalog);
        cat.create("swords", "weapon", "heavy swords").unwrap();
        cat.new_round(
            "swords",
            "first",
            &[
                block_recipe("a", "weapon", "take a", &[]),
                block_recipe("b", "weapon", "take b", &[]),
            ],
        )
        .unwrap();

        // Unknown --only fails
        let err = build_round(&cat, &prof, "swords", 1, Some(&["r1-Z".to_string()]), false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("unknown variant"));

        // Build only r1-A -> status stays "building" because r1-B has no report.json yet
        let rep_a =
            build_round(&cat, &prof, "swords", 1, Some(&["r1-A".to_string()]), false).unwrap();
        assert_eq!(rep_a.len(), 1);
        assert_eq!(rep_a[0]["id"], "r1-A");
        assert_eq!(rep_a[0]["ok"], true);
        assert_eq!(cat.round("swords", 1).unwrap()["status"], "building");

        // Build all -> r1-B built too -> round becomes "built"
        let rep_all = build_round(&cat, &prof, "swords", 1, None, false).unwrap();
        assert_eq!(rep_all.len(), 2);
        assert_eq!(cat.round("swords", 1).unwrap()["status"], "built");

        // Submitted round refuses rebuild
        cat.submit("swords", 1).unwrap_err(); // no sheet.png when render=false
        for vid in ["r1-A", "r1-B"] {
            fs::write(
                cat.variant_dir("swords", vid).unwrap().join("sheet.png"),
                b"\x89PNG",
            )
            .unwrap();
        }
        cat.submit("swords", 1).unwrap();
        let err_sub = build_round(&cat, &prof, "swords", 1, None, false)
            .unwrap_err()
            .to_string();
        assert!(err_sub.contains("submitted round"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_round_animation_runs_parallel_copies_sheet_and_handles_errors() {
        let dir = temp_dir("anim");
        let prof = Profile::default_in(&dir);
        let rig_glb = dir.join("hero_rig.glb");
        fs::write(&rig_glb, b"glTF\x02\x00\x00\x00\x00\x00\x00\x00").unwrap();

        let cat = Catalog::new(&prof.catalog);
        cat.create("combat", "animation", "sword swings").unwrap();

        let valid_anim = json!({
            "name": "swing_a",
            "rig": rig_glb.to_string_lossy(),
            "fps": 30,
            "clips": [{
                "name": "Slash",
                "kind": "poses",
                "frames": 8,
                "keys": [{"f": 0, "drop": 0.0}, {"f": 7, "drop": 0.1}]
            }]
        });
        let missing_rig_anim = json!({
            "name": "swing_bad",
            "rig": dir.join("missing_rig.glb").to_string_lossy(),
            "fps": 30,
            "clips": [{
                "name": "Idle",
                "kind": "poses",
                "frames": 4,
                "keys": [{"f": 0, "drop": 0.0}, {"f": 3, "drop": 0.0}]
            }]
        });

        cat.new_round("combat", "anim pass", &[valid_anim, missing_rig_anim])
            .unwrap();

        let reports = build_round_with_anim_runner(
            &cat,
            &prof,
            "combat",
            1,
            None,
            true,
            |script, job_path, _timeout| {
                assert_eq!(script, "anim_job.py");
                let out_dir = job_path.parent().unwrap();
                let renders = out_dir.join("renders");
                fs::create_dir_all(&renders).unwrap();
                RgbImage::from_pixel(64, 64, Rgb([90, 100, 110]))
                    .save(renders.join("Slash_f00.png"))
                    .unwrap();
                fs::write(
                    out_dir.join("result.json"),
                    json!({
                        "ok": true,
                        "files": ["animations.glb"],
                        "clips": [{
                            "name": "Slash",
                            "kind": "poses",
                            "frames": 8,
                            "loop": false,
                            "duration_s": 0.267,
                            "reach_warnings": ["arm stretched"],
                            "strip_frames": [
                                {"frame": 0, "time_s": 0.0, "file": "renders/Slash_f00.png", "view": "3/4"}
                            ]
                        }]
                    })
                    .to_string(),
                )
                .unwrap();
                Ok(BlenderOutput {
                    status: 0,
                    stdout: String::new(),
                    timed_out: false,
                })
            },
        )
        .unwrap();

        assert_eq!(reports.len(), 2);
        assert_eq!(reports[0]["id"], "r1-A");
        assert_eq!(reports[0]["ok"], true);
        assert_eq!(reports[0]["kind"], "animation");
        assert_eq!(reports[0]["stats"]["clips"], 1);
        assert_eq!(reports[0]["stats"]["warnings"], 1);
        assert!(
            cat.variant_dir("combat", "r1-A")
                .unwrap()
                .join("sheet.png")
                .is_file()
        );

        assert_eq!(reports[1]["id"], "r1-B");
        assert_eq!(reports[1]["ok"], false);
        assert_eq!(reports[1]["kind"], "animation");
        assert!(
            reports[1]["errors"][0]
                .as_str()
                .unwrap()
                .contains("rig not found")
        );
        assert_eq!(cat.round("combat", 1).unwrap()["status"], "built");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn replace_recipe_validates_before_writing_and_strips_lineage() {
        let dir = temp_dir("replace");
        let cat = Catalog::new(dir.join("cat"));
        cat.create("swords", "weapon", "heavy swords").unwrap();
        cat.new_round(
            "swords",
            "r1",
            &[block_recipe("orig", "weapon", "orig", &["r0-A"])],
        )
        .unwrap();

        let vdir = cat.variant_dir("swords", "r1-A").unwrap();
        let before = catalog::read_json(&vdir.join("recipe.json"))
            .unwrap()
            .unwrap();

        // Wrong family rejected without touching recipe.json
        let bad = block_recipe("bad", "prop", "wrong fam", &[]);
        assert!(replace_recipe(&cat, "swords", "r1-A", &bad, None).is_err());
        assert_eq!(
            catalog::read_json(&vdir.join("recipe.json"))
                .unwrap()
                .unwrap(),
            before
        );

        // Valid replacement writes without lineage
        let good = block_recipe("fixed", "weapon", "better", &["r0-B"]);
        replace_recipe(&cat, "swords", "r1-A", &good, None).unwrap();
        let after = catalog::read_json(&vdir.join("recipe.json"))
            .unwrap()
            .unwrap();
        assert_eq!(after["name"], "fixed");
        assert!(after.get("lineage").is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn notify_interpolates_tokens_and_handles_missing_hook() {
        let dir = temp_dir("notify");
        let mut prof = Profile::default_in(&dir);
        assert!(notify(&prof, "ready", "swords", 1).is_none());

        let Some(python) = find_python() else {
            let _ = fs::remove_dir_all(&dir);
            return;
        };
        prof.hooks.insert(
            "ready".to_string(),
            format!(
                "\"{}\" -c \"import sys; print('|'.join(sys.argv[1:]))\" {{collection}} {{round}} {{catalog}}",
                python.display()
            ),
        );
        let out = notify(&prof, "ready", "swords", 2).expect("hook output");
        assert!(out.starts_with("hook ready: exit 0 "));
        assert!(out.contains("swords|2|"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn feedback_groups_strongest_verdict_formats_marks_and_requires_reviewed_round() {
        let dir = temp_dir("feedback");
        let cat = Catalog::new(dir.join("cat"));
        cat.create("swords", "weapon", "heavy swords").unwrap();
        let sword = sword_recipe();
        cat.new_round(
            "swords",
            "first takes",
            &[
                sword.clone(),
                block_recipe("b", "weapon", "take 1", &[]),
                block_recipe("c", "weapon", "take 2", &[]),
                block_recipe("d", "weapon", "take 3", &[]),
            ],
        )
        .unwrap();
        for vid in ["r1-A", "r1-B", "r1-C", "r1-D"] {
            fake_build(&cat, "swords", vid, true);
        }

        let reg = PartRegistry::with_builtins();
        let pj = recipe::assemble(&sword, &reg).unwrap().parts_json(&reg);
        let v_a = cat.variant_dir("swords", "r1-A").unwrap();
        catalog::write_json(&v_a.join("parts.json"), &pj).unwrap();
        let guard_tip = pj["parts"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == "guard")
            .unwrap()["anchors"]["tip_r"]["origin"]
            .as_array()
            .unwrap();
        let blade_tip = pj["parts"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == "blade")
            .unwrap()["anchors"]["tip"]["origin"]
            .as_array()
            .unwrap();

        cat.submit("swords", 1).unwrap();
        // Before review -> feedback errors
        assert!(
            feedback(&cat, "swords", None)
                .unwrap_err()
                .to_string()
                .contains("no reviewed round")
        );

        let drag_to = [
            json!(blade_tip[0].as_f64().unwrap()),
            json!(blade_tip[1].as_f64().unwrap()),
            json!(blade_tip[2].as_f64().unwrap() + 0.2),
        ];
        cat.set_verdict(
            "swords",
            "r1-A",
            "ana",
            Some("like"),
            "blade weight",
            &[
                json!({"kind": "pin", "n": 1, "part": "guard", "point": gl(guard_tip), "note": "curl"}),
                json!({"kind": "drag", "n": 2, "part": "blade", "from": gl(blade_tip), "to": gl(&drag_to), "note": "longer"}),
            ],
        )
        .unwrap();
        cat.set_verdict("swords", "r1-A", "sam", Some("cut"), "", &[])
            .unwrap();
        cat.set_verdict("swords", "r1-B", "ana", Some("cut"), "too thin", &[])
            .unwrap();
        cat.set_verdict("swords", "r1-C", "ana", Some("use"), "this one", &[])
            .unwrap();
        cat.set_round_note("swords", 1, "ana", "all a bit thin")
            .unwrap();
        cat.mark_reviewed("swords", 1).unwrap();

        let fb = feedback(&cat, "swords", None).unwrap();
        assert_eq!(fb["like"][0]["id"], "r1-A");
        assert_eq!(fb["cut"][0]["id"], "r1-B");
        assert_eq!(fb["use"][0]["id"], "r1-C");
        assert_eq!(fb["none"][0]["id"], "r1-D");

        let txt = feedback_text(&fb);
        assert!(txt.contains("round note (ana): all a bit thin"));
        assert!(txt.contains("ana: \"blade weight\""));
        assert!(txt.contains("mark 1 (pin, guard: along_span 1.00"));
        assert!(txt.contains("\"curl\""));
        assert!(txt.contains("arrow +0.200 m along to_tip (changes length)"));
        assert!(txt.contains("\"longer\""));

        let st = status_text(&cat, "swords").unwrap();
        assert!(st.contains("swords (weapon, open): heavy swords"));
        assert!(st.contains("round 1: reviewed, 4 variants; use 1, like 1, cut 2"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn brief_includes_style_contract_anchor_bible_parts_and_parent_recipes() {
        let dir = temp_dir("brief");
        fs::write(
            dir.join("art-bible.md"),
            "# Visual Rules\nAlways keep strong silhouettes.\n",
        )
        .unwrap();
        let prof_toml = dir.join("profile.toml");
        fs::write(
            &prof_toml,
            "[foundry]\nroot = \".\"\ncatalog = \"cat\"\n\
             [style]\nbible = [\"art-bible.md\", \"missing.md\"]\n\
             contract = \"style.toml\"\n\
             rules = [\"Bold primary forms.\"]\n\
             [family.weapon]\ntri_budget = 500\nsockets = [\"grip\"]\n\
             guidance = \"Heavy blades.\"\nround_first = 6\nround_next = 3\n",
        )
        .unwrap();
        let prof = Profile::load(Some(&prof_toml)).unwrap();
        style::init_contract(
            &dir.join("style.toml"),
            Some(&["weapon".to_string()]),
            false,
        )
        .unwrap();
        let cat = Catalog::new(&prof.catalog);
        cat.create("swords", "weapon", "heavy swords").unwrap();

        // Round 0 brief warns about missing required anchor
        let b0 = brief(&cat, &prof, "swords", None).unwrap();
        assert_eq!(b0["next_round"], 1);
        assert_eq!(b0["target_variants"], 6);
        assert!(b0["style"]["anchor_warning"].is_string());
        let txt0 = brief_text(&b0);
        assert!(txt0.contains("Bold primary forms."));
        assert!(txt0.contains("Always keep strong silhouettes."));
        assert!(txt0.contains("MISSING"));
        assert!(txt0.contains("Heavy blades."));
        assert!(txt0.contains("round 1 (target: 6 variants)"));
        assert!(txt0.contains("foundry style anchor weapon swords"));

        // Add round 1, lock anchor, mark reviewed -> round 2 brief includes anchor + parent recipes
        let sword = sword_recipe();
        cat.new_round(
            "swords",
            "r1",
            &[sword, block_recipe("cut_one", "weapon", "plain", &[])],
        )
        .unwrap();
        for vid in ["r1-A", "r1-B"] {
            fake_build(&cat, "swords", vid, true);
            let rdir = cat.variant_dir("swords", vid).unwrap().join("renders");
            fs::create_dir_all(&rdir).unwrap();
            GrayImage::from_pixel(64, 64, Luma([0]))
                .save(rdir.join("silhouette.png"))
                .unwrap();
        }
        style::lock_anchor(&cat, &prof, "weapon", "swords", "r1-A", None).unwrap();

        cat.submit("swords", 1).unwrap();
        cat.set_verdict("swords", "r1-A", "ana", Some("like"), "great mass", &[])
            .unwrap();
        cat.set_verdict("swords", "r1-B", "ana", Some("cut"), "too plain", &[])
            .unwrap();
        cat.mark_reviewed("swords", 1).unwrap();

        let b2 = brief(&cat, &prof, "swords", None).unwrap();
        assert_eq!(b2["next_round"], 2);
        assert_eq!(b2["target_variants"], 3);
        assert!(b2["style"]["anchor_warning"].is_null());
        assert_eq!(b2["style"]["anchor"]["exists"], true);
        assert!(b2["parent_recipes"].get("r1-A").is_some());
        assert!(b2["parent_recipes"].get("r1-B").is_none());
        let txt2 = brief_text(&b2);
        assert!(txt2.contains("## Golden anchor (weapon: anchors/weapon)"));
        assert!(txt2.contains("## Parent recipes (use / liked)"));
        assert!(txt2.contains("\"greatsword\""));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn format_hook_template_handles_doubled_brace_escapes() {
        let out = format_hook_template(
            r#"curl -d '{{"text":"{collection} r{round} ready","cat":"{catalog}"}}' $URL"#,
            "swords",
            2,
            "out/cat",
        );
        assert_eq!(
            out,
            r#"curl -d '{"text":"swords r2 ready","cat":"out/cat"}' $URL"#
        );
        assert_eq!(
            format_hook_template("literal {{collection}} and {{round}}", "swords", 1, "c"),
            "literal {collection} and {round}"
        );
    }
}
