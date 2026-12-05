//! Recipe loading, strict schema validation, and mesh assembly matching `foundry/recipe.py`.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use serde_json::{Map, Value, json};
use thiserror::Error;

use crate::geom::Mesh;
use crate::parts::{AxisSpec, ParamKind, ParamSpec, PartContext, PartRegistry, PartSpec};
use crate::vec::{Frame, IDENTITY, Vec3};

pub const TOP_KEYS: &[&str] = &[
    "brief",
    "family",
    "lineage",
    "name",
    "note",
    "origin",
    "parts",
    "reference",
    "seed",
    "sockets",
];

pub const REQUIRED_TOP: &[&str] = &["family", "name", "parts"];

pub const PLACEMENT_KEYS: &[&str] = &[
    "at", "id", "mirror", "note", "offset", "part", "region", "repeat", "rotate", "turn",
];

pub const REPEAT_KEYS: &[&str] = &["count", "offset", "rotate", "turn"];

#[derive(Debug, Error, Clone, PartialEq)]
pub enum RecipeError {
    #[error("{0}")]
    InvalidJson(String),
    #[error("{0}")]
    Validation(String),
    #[error("{0}")]
    Build(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct PlacedPart {
    pub id: String,
    pub part: String,
    pub region: String,
    pub frame: Frame,
    pub faces: Range<usize>,
    pub spans: BTreeMap<String, [f64; 2]>,
    pub anchors: BTreeMap<String, Frame>,
    pub axes: Vec<AxisSpec>,
    pub params: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Assembly {
    pub name: String,
    pub family: String,
    pub mesh: Mesh,
    pub parts: Vec<PlacedPart>,
    pub sockets: BTreeMap<String, Frame>,
}

impl Assembly {
    pub fn new(name: impl Into<String>, family: impl Into<String>, mesh: Mesh) -> Self {
        Self {
            name: name.into(),
            family: family.into(),
            mesh,
            parts: Vec::new(),
            sockets: BTreeMap::new(),
        }
    }

    /// `parts.json`: where each part is, in the exported model's space.
    pub fn parts_json(&self, registry: &PartRegistry) -> Value {
        let mut out = Vec::with_capacity(self.parts.len());
        for p in &self.parts {
            let (lo, hi) = part_face_bounds(&self.mesh, p.faces.clone());
            let frame_axes: &[AxisSpec] = registry
                .get(&p.part)
                .map(|s| s.frame.as_slice())
                .unwrap_or(p.axes.as_slice());

            let axes: Vec<Value> = frame_axes
                .iter()
                .map(|a| {
                    let span = p.spans.get(&a.name).copied().unwrap_or([0.0, 0.0]);
                    json!({
                        "name": a.name,
                        "along": a.along,
                        "param": a.param,
                        "doc": a.doc,
                        "span": [span[0], span[1]],
                    })
                })
                .collect();

            let mut anchors = Map::new();
            for (k, f) in &p.anchors {
                anchors.insert(k.clone(), frame_to_json(f));
            }

            let mut params = Map::new();
            for (k, v) in &p.params {
                params.insert(k.clone(), v.clone());
            }

            out.push(json!({
                "id": p.id,
                "part": p.part,
                "region": p.region,
                "faces": [p.faces.start, p.faces.end],
                "bounds": [
                    [lo[0], lo[1], lo[2]],
                    [hi[0], hi[1], hi[2]],
                ],
                "frame": frame_to_json(&p.frame),
                "anchors": Value::Object(anchors),
                "axes": axes,
                "params": Value::Object(params),
            }));
        }

        let mut sockets = Map::new();
        for (k, f) in &self.sockets {
            sockets.insert(k.clone(), frame_to_json(f));
        }

        json!({
            "name": self.name,
            "family": self.family,
            "mesh_hash": self.mesh.hash(),
            "parts": out,
            "sockets": Value::Object(sockets),
        })
    }
}

pub fn frame_to_json(f: &Frame) -> Value {
    json!({
        "origin": [f.origin[0], f.origin[1], f.origin[2]],
        "x": [f.x[0], f.x[1], f.x[2]],
        "y": [f.y[0], f.y[1], f.y[2]],
        "z": [f.z[0], f.z[1], f.z[2]],
    })
}

fn part_face_bounds(mesh: &Mesh, faces: Range<usize>) -> (Vec3, Vec3) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut any = false;
    for fi in faces {
        if let Some(&[a, b, c]) = mesh.faces.get(fi) {
            for vi in [a, b, c] {
                if let Some(&[x, y, z]) = mesh.verts.get(vi) {
                    any = true;
                    lo[0] = lo[0].min(x);
                    lo[1] = lo[1].min(y);
                    lo[2] = lo[2].min(z);
                    hi[0] = hi[0].max(x);
                    hi[1] = hi[1].max(y);
                    hi[2] = hi[2].max(z);
                }
            }
        }
    }
    if !any {
        return ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    }
    (lo, hi)
}

/// Parse a recipe JSON string (handling optional UTF-8 BOM like Python's `utf-8-sig`).
pub fn load_str(raw: &str, label: &str) -> Result<Value, RecipeError> {
    let text = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    serde_json::from_str(text)
        .map_err(|e| RecipeError::InvalidJson(format!("{label}: not valid JSON ({e})")))
}

/// Every problem with a recipe, as fix-it sentences; empty when it can build.
pub fn check(recipe: &Value, registry: &PartRegistry) -> Vec<String> {
    let mut errors = Vec::new();
    let Some(obj) = recipe.as_object() else {
        return vec!["a recipe is a JSON object".to_string()];
    };

    let top_allowed: BTreeSet<&str> = TOP_KEYS.iter().copied().collect();
    let mut unknown_top: Vec<&str> = obj
        .keys()
        .map(String::as_str)
        .filter(|k| !top_allowed.contains(k))
        .collect();
    unknown_top.sort();
    for key in unknown_top {
        errors.push(format!(
            "unknown key '{key}'; allowed: {}",
            fmt_str_list(TOP_KEYS)
        ));
    }

    for &key in REQUIRED_TOP {
        if !obj.contains_key(key) {
            errors.push(format!("missing '{key}'"));
        }
    }

    if let Some(seed_val) = obj.get("seed")
        && let Err(msg) = parse_seed(Some(seed_val))
    {
        errors.push(msg);
    }

    let mut seen = BTreeSet::new();
    let mut anchors_by_id: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    match obj.get("parts") {
        None | Some(Value::Null) => {
            errors.push("'parts' needs at least one part".to_string());
        }
        Some(Value::Array(arr)) => {
            for (i, entry) in arr.iter().enumerate() {
                errors.extend(check_part(
                    i,
                    entry,
                    registry,
                    &mut seen,
                    &mut anchors_by_id,
                ));
            }
            if arr.is_empty() {
                errors.push("'parts' needs at least one part".to_string());
            }
        }
        Some(_) => {
            errors.push("'parts' needs at least one part".to_string());
        }
    }

    let socket_names: BTreeSet<String> = match obj.get("sockets") {
        None | Some(Value::Null) => BTreeSet::new(),
        Some(Value::Object(sockets)) => {
            for (name, ref_val) in sockets {
                errors.extend(check_ref(
                    &format!("socket '{name}'"),
                    ref_val,
                    &anchors_by_id,
                ));
            }
            sockets.keys().cloned().collect()
        }
        Some(other) => {
            errors.push(format!("'sockets': expected an object, got {other}"));
            BTreeSet::new()
        }
    };

    if let Some(origin_val) = obj.get("origin")
        && !origin_val.is_null()
    {
        let valid = origin_val
            .as_str()
            .is_some_and(|s| socket_names.contains(s));
        if !valid {
            let names: Vec<&str> = socket_names.iter().map(String::as_str).collect();
            errors.push(format!(
                "origin {} is not one of the recipe's sockets {}",
                fmt_value(origin_val),
                fmt_str_list(&names)
            ));
        }
    }

    errors
}

fn check_part(
    i: usize,
    entry: &Value,
    registry: &PartRegistry,
    seen: &mut BTreeSet<String>,
    anchors_by_id: &mut BTreeMap<String, BTreeSet<String>>,
) -> Vec<String> {
    let Some(obj) = entry.as_object() else {
        return vec![format!("parts[{i}] is not an object")];
    };

    let mut errors = Vec::new();
    let pid = match obj.get("id").and_then(Value::as_str) {
        Some(id) => id.to_string(),
        None => {
            if obj.contains_key("id") {
                format!("{}", obj["id"])
            } else {
                format!("#{i}")
            }
        }
    };
    let where_str = format!("part '{pid}'");

    if !obj.contains_key("id") {
        errors.push(format!("parts[{i}] needs an 'id'"));
    } else if !obj["id"].is_string() {
        errors.push(format!("{where_str}: 'id' must be a string"));
    } else if seen.contains(&pid) {
        errors.push(format!("{where_str}: id used twice"));
    }
    seen.insert(pid.clone());

    let part_name = obj.get("part").and_then(Value::as_str);
    let Some(spec) = part_name.and_then(|name| registry.get(name)) else {
        let known = registry.names();
        let got = obj
            .get("part")
            .map(fmt_value)
            .unwrap_or_else(|| "None".to_string());
        errors.push(format!(
            "{where_str}: unknown part {got}; known: {}",
            fmt_str_list(&known)
        ));
        return errors;
    };

    let placement_allowed: BTreeSet<&str> = PLACEMENT_KEYS.iter().copied().collect();
    let param_map: BTreeMap<&str, &ParamSpec> =
        spec.params.iter().map(|p| (p.name.as_str(), p)).collect();
    let param_names: Vec<&str> = param_map.keys().copied().collect();

    let mut unknown_keys: Vec<&str> = obj
        .keys()
        .map(String::as_str)
        .filter(|k| !placement_allowed.contains(k) && !param_map.contains_key(k))
        .collect();
    unknown_keys.sort();
    for key in unknown_keys {
        errors.push(format!(
            "{where_str}: unknown key '{key}' for part '{}'; its parameters: {}",
            spec.name,
            fmt_str_list(&param_names)
        ));
    }

    for (key, param) in &param_map {
        if let Some(val) = obj.get(*key)
            && let Some(problem) = check_value(param, val)
        {
            errors.push(format!("{where_str}.{key}: {problem}"));
        }
    }

    errors.extend(check_placement(&where_str, obj));

    if i == 0
        && let Some(at_val) = obj.get("at")
        && at_val.as_str() != Some("world")
    {
        errors.push(format!(
            "{where_str}: the first part is the root; omit 'at' or use 'at': 'world'"
        ));
    }
    if i > 0 {
        match obj.get("at") {
            None => {
                errors.push(format!(
                    "{where_str}: needs 'at' ('world' or another part's anchor, e.g. 'blade.base')"
                ));
            }
            Some(at_val) if at_val.as_str() == Some("world") => {}
            Some(at_val) => {
                errors.extend(check_ref(&where_str, at_val, anchors_by_id));
            }
        }
    }

    let anchor_set: BTreeSet<String> = spec.anchors.keys().cloned().collect();
    anchors_by_id.insert(pid, anchor_set);
    errors
}

fn check_placement(where_str: &str, obj: &Map<String, Value>) -> Vec<String> {
    let mut errors = Vec::new();
    if let Some(v) = obj.get("offset")
        && !is_num_vec3(v)
    {
        errors.push(format!(
            "{where_str}.offset: expected [x, y, z] (3 numbers), got {}",
            fmt_value(v)
        ));
    }
    if let Some(v) = obj.get("turn")
        && !is_finite_num(v)
    {
        errors.push(format!(
            "{where_str}.turn: expected degrees (a number), got {}",
            fmt_value(v)
        ));
    }
    if let Some(v) = obj.get("rotate")
        && !is_num_vec3(v)
    {
        errors.push(format!(
            "{where_str}.rotate: expected [rx, ry, rz] degrees (3 numbers), got {}",
            fmt_value(v)
        ));
    }
    if let Some(rep) = obj.get("repeat") {
        let Some(rep_obj) = rep.as_object() else {
            errors.push(format!(
                "{where_str}.repeat: expected an object with 'count' and optional 'offset'/'turn'/'rotate'"
            ));
            return check_mirror_and_region(where_str, obj, errors);
        };
        let rep_allowed: BTreeSet<&str> = REPEAT_KEYS.iter().copied().collect();
        let mut bad: Vec<&str> = rep_obj
            .keys()
            .map(String::as_str)
            .filter(|k| !rep_allowed.contains(k))
            .collect();
        bad.sort();
        if !bad.is_empty() {
            errors.push(format!(
                "{where_str}.repeat: unknown key(s) {}; allowed: {}",
                fmt_str_list(&bad),
                fmt_str_list(REPEAT_KEYS)
            ));
        }
        let valid_cnt = rep_obj
            .get("count")
            .and_then(|c| c.as_i64())
            .is_some_and(|c| c >= 1);
        if !valid_cnt {
            let got = rep_obj
                .get("count")
                .map(fmt_value)
                .unwrap_or_else(|| "None".to_string());
            errors.push(format!(
                "{where_str}.repeat.count: expected integer >= 1, got {got}"
            ));
        }
        if let Some(ov) = rep_obj.get("offset")
            && !is_num_vec3(ov)
        {
            errors.push(format!(
                "{where_str}.repeat.offset: expected [dx, dy, dz] (3 numbers), got {}",
                fmt_value(ov)
            ));
        }
        if let Some(tv) = rep_obj.get("turn")
            && !is_finite_num(tv)
        {
            errors.push(format!(
                "{where_str}.repeat.turn: expected degrees (a number), got {}",
                fmt_value(tv)
            ));
        }
        if let Some(rv) = rep_obj.get("rotate")
            && !is_num_vec3(rv)
        {
            errors.push(format!(
                "{where_str}.repeat.rotate: expected [rx, ry, rz] (3 numbers), got {}",
                fmt_value(rv)
            ));
        }
    }
    check_mirror_and_region(where_str, obj, errors)
}

fn check_mirror_and_region(
    where_str: &str,
    obj: &Map<String, Value>,
    mut errors: Vec<String>,
) -> Vec<String> {
    if let Some(v) = obj.get("mirror")
        && !v.is_boolean()
    {
        errors.push(format!(
            "{where_str}.mirror: expected true or false, got {}",
            fmt_value(v)
        ));
    }
    if let Some(v) = obj.get("region") {
        let valid = v.as_str().is_some_and(|s| !s.trim().is_empty());
        if !valid {
            errors.push(format!(
                "{where_str}.region: expected a non-empty region name, got {}",
                fmt_value(v)
            ));
        }
    }
    errors
}

fn check_ref(
    where_str: &str,
    ref_val: &Value,
    anchors_by_id: &BTreeMap<String, BTreeSet<String>>,
) -> Vec<String> {
    let Some(ref_str) = ref_val.as_str() else {
        return vec![format!(
            "{where_str}: {} should be 'part_id.anchor'",
            fmt_value(ref_val)
        )];
    };
    let Some((pid, anchor)) = ref_str.split_once('.') else {
        return vec![format!(
            "{where_str}: '{ref_str}' should be 'part_id.anchor'"
        )];
    };
    let Some(anchors) = anchors_by_id.get(pid) else {
        let earlier: Vec<&str> = anchors_by_id.keys().map(String::as_str).collect();
        return vec![format!(
            "{where_str}: '{ref_str}' names part '{pid}', which is not an earlier part; earlier: {}",
            fmt_str_list(&earlier)
        )];
    };
    if !anchors.contains(anchor) {
        let valid: Vec<&str> = anchors.iter().map(String::as_str).collect();
        return vec![format!(
            "{where_str}: part '{pid}' has no anchor '{anchor}'; its anchors: {}",
            fmt_str_list(&valid)
        )];
    }
    Vec::new()
}

fn check_value(param: &ParamSpec, value: &Value) -> Option<String> {
    match param.kind {
        ParamKind::Float | ParamKind::Int => {
            let Some(num) = value.as_f64().filter(|f| f.is_finite()) else {
                return Some(format!("expected a number, got {}", fmt_value(value)));
            };
            if param.kind == ParamKind::Int {
                let is_whole = value.is_i64()
                    || value.is_u64()
                    || value.as_f64().is_some_and(|f| f.fract() == 0.0);
                if !is_whole {
                    return Some(format!("expected a whole number, got {}", fmt_value(value)));
                }
            }
            if let Some(min) = param.min
                && num < min
            {
                return Some(format!("{num} is below the minimum {min}"));
            }
            if let Some(max) = param.max
                && num > max
            {
                return Some(format!("{num} is above the maximum {max}"));
            }
            None
        }
        ParamKind::Str => {
            if !value.is_string() {
                Some(format!("expected text, got {}", fmt_value(value)))
            } else {
                None
            }
        }
        ParamKind::Vec3 => {
            if !is_num_vec3(value) {
                return Some(format!(
                    "expected [x, y, z] (3 numbers), got {}",
                    fmt_value(value)
                ));
            }
            let arr = value.as_array().expect("checked");
            if let Some(min) = param.min
                && arr.iter().any(|v| v.as_f64().unwrap_or(0.0) < min)
            {
                return Some(format!("every value must be at least {min}"));
            }
            if let Some(max) = param.max
                && arr.iter().any(|v| v.as_f64().unwrap_or(0.0) > max)
            {
                return Some(format!("every value must be at most {max}"));
            }
            None
        }
        ParamKind::Points => {
            let allow_empty = param.default.as_array().is_some_and(Vec::is_empty);
            let arity = param
                .default
                .as_array()
                .and_then(|a| a.first())
                .and_then(Value::as_array)
                .map(Vec::len);
            let Some(arr) = value.as_array() else {
                let n = arity
                    .map(|k| k.to_string())
                    .unwrap_or_else(|| "N".to_string());
                return Some(format!(
                    "expected a list of {n}-number points, e.g. {}",
                    param.default
                ));
            };
            if arr.is_empty() && !allow_empty {
                let n = arity
                    .map(|k| k.to_string())
                    .unwrap_or_else(|| "N".to_string());
                return Some(format!(
                    "expected a list of {n}-number points, e.g. {}",
                    param.default
                ));
            }
            if !arr.is_empty() {
                let row_len = arity
                    .unwrap_or_else(|| arr.first().and_then(Value::as_array).map_or(2, Vec::len));
                let ok = arr.iter().all(|row| {
                    row.as_array()
                        .is_some_and(|r| r.len() == row_len && r.iter().all(is_finite_num))
                });
                if !ok {
                    return Some(format!(
                        "expected a list of {row_len}-number points, e.g. {}",
                        param.default
                    ));
                }
            }
            None
        }
    }
}

fn is_finite_num(v: &Value) -> bool {
    v.as_f64().is_some_and(|f| f.is_finite())
}

fn is_num_vec3(v: &Value) -> bool {
    v.as_array()
        .is_some_and(|a| a.len() == 3 && a.iter().all(is_finite_num))
}

fn fmt_str_list(items: &[&str]) -> String {
    let inner: Vec<String> = items.iter().map(|s| format!("'{s}'")).collect();
    format!("[{}]", inner.join(", "))
}

fn fmt_value(v: &Value) -> String {
    match v {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::String(s) => format!("'{s}'"),
        other => other.to_string(),
    }
}

/// Validate and assemble a recipe into one `Assembly`.
pub fn assemble(recipe: &Value, registry: &PartRegistry) -> Result<Assembly, RecipeError> {
    let errors = check(recipe, registry);
    if !errors.is_empty() {
        return Err(RecipeError::Validation(errors.join("; ")));
    }

    let obj = recipe.as_object().expect("checked");
    let name = obj["name"]
        .as_str()
        .ok_or_else(|| RecipeError::Validation("'name' must be a string".to_string()))?;
    let family = obj["family"]
        .as_str()
        .ok_or_else(|| RecipeError::Validation("'family' must be a string".to_string()))?;
    let seed = parse_seed(obj.get("seed")).map_err(RecipeError::Validation)?;

    let mut asm = Assembly::new(name, family, Mesh::new());
    let mut placed: BTreeMap<String, PlacedPart> = BTreeMap::new();
    let placement_set: BTreeSet<&str> = PLACEMENT_KEYS.iter().copied().collect();

    let parts_arr = obj["parts"].as_array().expect("checked");
    for entry_val in parts_arr {
        let entry = entry_val.as_object().expect("checked");
        let id = entry["id"].as_str().expect("checked").to_string();
        let part_name = entry["part"].as_str().expect("checked");
        let spec: &PartSpec = registry.get(part_name).expect("checked");

        let mut params = spec.defaults();
        for (k, v) in entry {
            if !placement_set.contains(k.as_str()) {
                params.insert(k.clone(), v.clone());
            }
        }

        let region = entry
            .get("region")
            .and_then(Value::as_str)
            .unwrap_or(&spec.region)
            .to_string();

        let mut ctx = PartContext::new(seed, &id, &region);
        let built = spec.build(&params, &mut ctx).map_err(|e| {
            RecipeError::Build(format!("part '{id}' ({}) builder failed: {e}", spec.name))
        })?;

        let rep = entry.get("repeat").and_then(Value::as_object);
        let count: usize = rep
            .and_then(|r| r.get("count"))
            .and_then(Value::as_i64)
            .map(|c| c as usize)
            .unwrap_or(1);
        let step_off = rep
            .and_then(|r| r.get("offset"))
            .map(parse_vec3)
            .unwrap_or([0.0, 0.0, 0.0]);
        let step_turn = rep
            .and_then(|r| r.get("turn"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let step_rot = rep
            .and_then(|r| r.get("rotate"))
            .map(parse_vec3)
            .unwrap_or([0.0, 0.0, 0.0]);

        let base_frame = place(entry, &placed, &id)?;
        let mut combined = Mesh::new();
        let mirror = entry
            .get("mirror")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        for k in 0..count {
            let f_k = if k == 0 {
                base_frame
            } else {
                let kf = k as f64;
                let mut f = base_frame;
                if step_off != [0.0, 0.0, 0.0] {
                    f = Frame::new(
                        f.point([step_off[0] * kf, step_off[1] * kf, step_off[2] * kf]),
                        f.x,
                        f.y,
                        f.z,
                    );
                }
                if step_rot != [0.0, 0.0, 0.0] {
                    f = f.rotated(step_rot[0] * kf, step_rot[1] * kf, step_rot[2] * kf);
                }
                if step_turn != 0.0 {
                    let anchor_frame = match entry.get("at").and_then(Value::as_str) {
                        None | Some("world") => IDENTITY,
                        Some(at_ref) => resolve_anchor(&placed, at_ref, &format!("part '{id}'"))?,
                    };
                    let turned_anchor = anchor_frame.turned(step_turn * kf);
                    f = place_from(turned_anchor, entry);
                }
                f
            };

            let mut w_k = built.mesh.transformed(&f_k);
            if mirror {
                let mirrored = w_k.mirrored_x();
                w_k.extend(&mirrored);
            }
            combined.extend(&w_k);
        }

        let faces = asm.mesh.extend(&combined);
        let anchors: BTreeMap<String, Frame> = built
            .anchors
            .iter()
            .map(|(k, a)| (k.clone(), base_frame.compose(a)))
            .collect();

        let placed_part = PlacedPart {
            id: id.clone(),
            part: spec.name.clone(),
            region,
            frame: base_frame,
            faces,
            spans: built.spans,
            anchors,
            axes: spec.frame.clone(),
            params,
        };
        placed.insert(id.clone(), placed_part.clone());
        asm.parts.push(placed_part);
    }

    if let Some(sockets) = obj.get("sockets").and_then(Value::as_object) {
        for (name, ref_val) in sockets {
            let ref_str = ref_val.as_str().expect("checked");
            let frame = resolve_anchor(&placed, ref_str, &format!("socket '{name}'"))?;
            asm.sockets.insert(name.clone(), frame);
        }
    }

    if let Some(origin_name) = obj.get("origin").and_then(Value::as_str) {
        let origin = asm
            .sockets
            .get(origin_name)
            .ok_or_else(|| {
                RecipeError::Build(format!("origin socket '{origin_name}' was not built"))
            })?
            .origin;
        move_origin(&mut asm, origin);
    }

    Ok(asm)
}

fn parse_seed(val: Option<&Value>) -> Result<i64, String> {
    match val {
        None | Some(Value::Null) => Ok(0),
        Some(v) => v
            .as_i64()
            .or_else(|| {
                v.as_f64()
                    .filter(|f| f.is_finite() && f.fract() == 0.0)
                    .map(|f| f as i64)
            })
            .ok_or_else(|| format!("'seed' must be an integer, got {v}")),
    }
}

fn resolve_anchor(
    placed: &BTreeMap<String, PlacedPart>,
    at_ref: &str,
    context: &str,
) -> Result<Frame, RecipeError> {
    let (pid, anchor) = at_ref.split_once('.').ok_or_else(|| {
        RecipeError::Build(format!(
            "{context}: invalid anchor reference '{at_ref}' (expected '<part_id>.<anchor>')"
        ))
    })?;
    let parent = placed.get(pid).ok_or_else(|| {
        RecipeError::Build(format!(
            "{context}: referenced part '{pid}' has not been built"
        ))
    })?;
    parent.anchors.get(anchor).copied().ok_or_else(|| {
        let available: Vec<&str> = parent.anchors.keys().map(String::as_str).collect();
        RecipeError::Build(format!(
            "{context}: part '{pid}' ({}) did not produce declared anchor '{anchor}'; built anchors: {}",
            parent.part,
            fmt_str_list(&available)
        ))
    })
}

fn parse_vec3(v: &Value) -> Vec3 {
    let arr = v.as_array().expect("checked");
    [
        arr[0].as_f64().expect("checked"),
        arr[1].as_f64().expect("checked"),
        arr[2].as_f64().expect("checked"),
    ]
}

fn place_from(mut frame: Frame, entry: &Map<String, Value>) -> Frame {
    if let Some(off) = entry.get("offset") {
        let o = parse_vec3(off);
        frame = Frame::new(frame.point(o), frame.x, frame.y, frame.z);
    }
    if let Some(rot) = entry.get("rotate") {
        let [rx, ry, rz] = parse_vec3(rot);
        frame = frame.rotated(rx, ry, rz);
    }
    if let Some(turn) = entry.get("turn").and_then(Value::as_f64) {
        frame = frame.turned(turn);
    }
    frame
}

fn place(
    entry: &Map<String, Value>,
    placed: &BTreeMap<String, PlacedPart>,
    id: &str,
) -> Result<Frame, RecipeError> {
    let frame = match entry.get("at").and_then(Value::as_str) {
        None | Some("world") => IDENTITY,
        Some(at_ref) => resolve_anchor(placed, at_ref, &format!("part '{id}'"))?,
    };
    Ok(place_from(frame, entry))
}

fn move_origin(asm: &mut Assembly, origin: Vec3) {
    let shift = Frame::from_origin([-origin[0], -origin[1], -origin[2]]);
    asm.mesh = asm.mesh.transformed(&shift);

    let moved = |f: &Frame| Frame::new(shift.point(f.origin), f.x, f.y, f.z);

    for p in &mut asm.parts {
        p.frame = moved(&p.frame);
        for a in p.anchors.values_mut() {
            *a = moved(a);
        }
    }
    for s in asm.sockets.values_mut() {
        *s = moved(s);
    }
}
