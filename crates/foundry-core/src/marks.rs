//! Marks (contract 2.5): turning a click, arrow, lasso, or frame note on the model into
//! part terms, matching `foundry/marks.py`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use thiserror::Error;

use crate::stats::round_half_even_4;
use crate::vec::{self, Vec3};

pub const KINDS: &[&str] = &["pin", "drag", "area", "frame"];

#[derive(Debug, Error, Clone, PartialEq)]
pub enum MarkError {
    #[error("{0}")]
    Invalid(String),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DragInfo {
    pub axis: Option<String>,
    pub param: Option<String>,
    pub metres: f64,
    pub length: f64,
    pub off_axis: f64,
}

#[inline]
pub fn round_half_even_3(v: f64) -> f64 {
    if !v.is_finite() {
        return v;
    }
    let s = format!("{v:.3}");
    let out: f64 = s.parse().unwrap_or(0.0);
    if out == 0.0 { 0.0 } else { out }
}

/// Convert glTF coordinates `(x right, y up, z back)` to foundry space `(x right, y forward, z up)`.
#[inline]
pub fn from_gltf(p: Vec3) -> Vec3 {
    [p[0], -p[2], p[1]]
}

fn parse_vec3(v: &Value, label: &str) -> Result<Vec3, MarkError> {
    let arr = v
        .as_array()
        .filter(|a| a.len() == 3)
        .ok_or_else(|| MarkError::Invalid(format!("{label}: expected [x, y, z]")))?;
    let x = arr[0]
        .as_f64()
        .ok_or_else(|| MarkError::Invalid(format!("{label}: expected numeric coordinates")))?;
    let y = arr[1]
        .as_f64()
        .ok_or_else(|| MarkError::Invalid(format!("{label}: expected numeric coordinates")))?;
    let z = arr[2]
        .as_f64()
        .ok_or_else(|| MarkError::Invalid(format!("{label}: expected numeric coordinates")))?;
    Ok([x, y, z])
}

fn find_part<'a>(parts_json: &'a Value, pid: Option<&str>) -> Result<&'a Value, MarkError> {
    let parts = parts_json
        .get("parts")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    if let Some(pid) = pid
        && let Some(found) = parts
            .iter()
            .find(|p| p.get("id").and_then(Value::as_str) == Some(pid))
    {
        return Ok(found);
    }
    let ids: Vec<String> = parts
        .iter()
        .filter_map(|p| p.get("id").and_then(Value::as_str))
        .map(|s| format!("'{s}'"))
        .collect();
    let got = pid
        .map(|s| format!("'{s}'"))
        .unwrap_or_else(|| "None".to_string());
    Err(MarkError::Invalid(format!(
        "no part {got}; parts: [{}]",
        ids.join(", ")
    )))
}

fn axis_vector(part: &Value, along: &str) -> Result<Vec3, MarkError> {
    let frame = part
        .get("frame")
        .ok_or_else(|| MarkError::Invalid("part missing 'frame'".to_string()))?;
    let v = frame
        .get(along)
        .ok_or_else(|| MarkError::Invalid(format!("part frame missing axis {along:?}")))?;
    parse_vec3(v, along)
}

fn local_coords(part: &Value, p: Vec3) -> Result<[f64; 3], MarkError> {
    let frame = part
        .get("frame")
        .ok_or_else(|| MarkError::Invalid("part missing 'frame'".to_string()))?;
    let origin = parse_vec3(
        frame
            .get("origin")
            .ok_or_else(|| MarkError::Invalid("part frame missing 'origin'".to_string()))?,
        "origin",
    )?;
    let d = vec::sub(p, origin);
    let x = vec::dot(d, axis_vector(part, "x")?);
    let y = vec::dot(d, axis_vector(part, "y")?);
    let z = vec::dot(d, axis_vector(part, "z")?);
    Ok([x, y, z])
}

/// Where a point sits along each of the part's axes, 0 at the start and 1 at the end.
pub fn place(part: &Value, p: Vec3) -> Result<BTreeMap<String, f64>, MarkError> {
    let loc = local_coords(part, p)?;
    let mut out = BTreeMap::new();
    let axes = part
        .get("axes")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    for axis in axes {
        let name = axis
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| MarkError::Invalid("axis missing 'name'".to_string()))?;
        let along = axis
            .get("along")
            .and_then(Value::as_str)
            .ok_or_else(|| MarkError::Invalid("axis missing 'along'".to_string()))?;
        let span = axis
            .get("span")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 2)
            .ok_or_else(|| MarkError::Invalid("axis missing 'span'".to_string()))?;
        let start = span[0]
            .as_f64()
            .ok_or_else(|| MarkError::Invalid("axis span[0] must be numeric".to_string()))?;
        let end = span[1]
            .as_f64()
            .ok_or_else(|| MarkError::Invalid("axis span[1] must be numeric".to_string()))?;
        if (end - start).abs() > 1e-9 {
            let coord = match along {
                "x" => loc[0],
                "y" => loc[1],
                "z" => loc[2],
                other => {
                    return Err(MarkError::Invalid(format!(
                        "axis 'along' must be x, y, or z; got {other:?}"
                    )));
                }
            };
            out.insert(
                name.to_string(),
                round_half_even_3((coord - start) / (end - start)),
            );
        }
    }
    Ok(out)
}

/// The axis an arrow runs along most, and how far along it, in metres.
pub fn drag(part: &Value, a: Vec3, b: Vec3) -> Result<DragInfo, MarkError> {
    let delta = vec::sub(b, a);
    let axes = part
        .get("axes")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let mut best: Option<(String, Option<String>, f64)> = None;
    for axis in axes {
        let name = axis
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| MarkError::Invalid("axis missing 'name'".to_string()))?;
        let along = axis
            .get("along")
            .and_then(Value::as_str)
            .ok_or_else(|| MarkError::Invalid("axis missing 'along'".to_string()))?;
        let span = axis
            .get("span")
            .and_then(Value::as_array)
            .filter(|s| s.len() == 2)
            .ok_or_else(|| MarkError::Invalid("axis missing 'span'".to_string()))?;
        let start = span[0]
            .as_f64()
            .ok_or_else(|| MarkError::Invalid("axis span[0] must be numeric".to_string()))?;
        let end = span[1]
            .as_f64()
            .ok_or_else(|| MarkError::Invalid("axis span[1] must be numeric".to_string()))?;
        let direction = if end >= start { 1.0 } else { -1.0 };
        let metres = vec::dot(delta, axis_vector(part, along)?) * direction;
        if best
            .as_ref()
            .is_none_or(|(_, _, prev_m)| metres.abs() > prev_m.abs())
        {
            let param = axis
                .get("param")
                .and_then(Value::as_str)
                .map(str::to_string);
            best = Some((name.to_string(), param, round_half_even_4(metres)));
        }
    }

    let delta_len = vec::length(delta);
    let (axis, param, metres) = match best {
        Some((ax, pm, m)) => (Some(ax), pm, m),
        None => (None, None, 0.0),
    };
    let sideways = delta_len - metres.abs();
    Ok(DragInfo {
        axis,
        param,
        metres,
        length: round_half_even_4(delta_len),
        off_axis: round_half_even_4(sideways.max(0.0)),
    })
}

/// Resolve one mark into its part terms, preserving raw fields for redrawing.
pub fn resolve(mark: &Value, parts_json: Option<&Value>) -> Result<Value, MarkError> {
    let obj = mark
        .as_object()
        .ok_or_else(|| MarkError::Invalid("mark must be a JSON object".to_string()))?;
    let kind = obj.get("kind").and_then(Value::as_str);
    if !kind.is_some_and(|k| KINDS.contains(&k)) {
        let got = obj
            .get("kind")
            .map(|v| v.to_string())
            .unwrap_or_else(|| "None".to_string());
        return Err(MarkError::Invalid(format!(
            "mark kind {got}: use one of ('pin', 'drag', 'area', 'frame')"
        )));
    }
    let kind = kind.expect("checked");
    let mut out: Map<String, Value> = obj.clone();

    if kind == "frame" {
        let clip = obj
            .get("clip")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if clip.is_empty() {
            return Err(MarkError::Invalid(
                "frame mark requires a non-empty 'clip' name".to_string(),
            ));
        }
        let frame_val = obj.get("frame").ok_or_else(|| {
            MarkError::Invalid("frame mark requires an integer 'frame'".to_string())
        })?;
        let frame_num = frame_val
            .as_i64()
            .or_else(|| {
                frame_val
                    .as_f64()
                    .filter(|f| f.is_finite() && f.fract() == 0.0)
                    .map(|f| f as i64)
            })
            .ok_or_else(|| {
                MarkError::Invalid("frame mark requires an integer 'frame'".to_string())
            })?;
        out.insert("clip".to_string(), json!(clip));
        out.insert("frame".to_string(), json!(frame_num));
        return Ok(Value::Object(out));
    }

    let parts_json = parts_json.ok_or_else(|| {
        MarkError::Invalid(
            "this variant has no parts.json, so marks can't be placed on its parts".to_string(),
        )
    })?;

    if kind == "area" {
        let known: BTreeSet<&str> = parts_json
            .get("parts")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|p| p.get("id").and_then(Value::as_str))
            .collect();
        let filtered: Vec<Value> = obj
            .get("parts")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str())
            .filter(|id| known.contains(id))
            .map(|id| json!(id))
            .collect();
        out.insert("parts".to_string(), Value::Array(filtered));
        return Ok(Value::Object(out));
    }

    let part = find_part(parts_json, obj.get("part").and_then(Value::as_str))?;

    if kind == "pin" {
        let pt = parse_vec3(
            obj.get("point")
                .ok_or_else(|| MarkError::Invalid("pin mark missing 'point'".to_string()))?,
            "point",
        )?;
        let at = place(part, from_gltf(pt))?;
        out.insert("at".to_string(), json!(at));
        return Ok(Value::Object(out));
    }

    // kind == "drag"
    let from_pt = parse_vec3(
        obj.get("from")
            .ok_or_else(|| MarkError::Invalid("drag mark missing 'from'".to_string()))?,
        "from",
    )?;
    let to_pt = parse_vec3(
        obj.get("to")
            .ok_or_else(|| MarkError::Invalid("drag mark missing 'to'".to_string()))?,
        "to",
    )?;
    let a = from_gltf(from_pt);
    let b = from_gltf(to_pt);
    let at = place(part, a)?;
    let to_at = place(part, b)?;
    let info = drag(part, a, b)?;
    out.insert("at".to_string(), json!(at));
    out.insert("to_at".to_string(), json!(to_at));
    out.insert("axis".to_string(), json!(info.axis));
    out.insert("param".to_string(), json!(info.param));
    out.insert("metres".to_string(), json!(info.metres));
    out.insert("length".to_string(), json!(info.length));
    out.insert("off_axis".to_string(), json!(info.off_axis));
    Ok(Value::Object(out))
}

pub fn resolve_all(marks: &[Value], parts_json: Option<&Value>) -> Result<Vec<Value>, MarkError> {
    let mut out = Vec::with_capacity(marks.len());
    for m in marks {
        out.push(resolve(m, parts_json)?);
    }
    Ok(out)
}
