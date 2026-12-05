//! Part registry and parameter/builder contracts matching `foundry/parts/__init__.py`.

pub mod architectural;
pub mod organic;
pub mod primitives;
pub mod weapon;

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

use crate::geom::{GeomError, Mesh};
use crate::rng::SplitMix64;
use crate::vec::{Frame, VecError};

#[derive(Debug, Error)]
pub enum PartError {
    #[error("unknown part {0:?}")]
    UnknownPart(String),
    #[error("part {0:?} is registered twice")]
    DuplicatePart(String),
    #[error("missing parameter {0:?}")]
    MissingParam(&'static str),
    #[error("invalid parameter {name:?}: {reason}")]
    InvalidParam { name: &'static str, reason: String },
    #[error("{0}")]
    Build(String),
    #[error(transparent)]
    Geom(#[from] GeomError),
    #[error(transparent)]
    Vec(#[from] VecError),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ParamKind {
    Float,
    Int,
    Points,
    Str,
    #[serde(rename = "vec")]
    Vec3,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParamSpec {
    pub name: String,
    pub default: Value,
    pub doc: String,
    pub kind: ParamKind,
    pub min: Option<f64>,
    pub max: Option<f64>,
}

impl ParamSpec {
    pub fn float(
        name: impl Into<String>,
        default: f64,
        doc: impl Into<String>,
        min: Option<f64>,
        max: Option<f64>,
    ) -> Self {
        Self {
            name: name.into(),
            default: json!(default),
            doc: doc.into(),
            kind: ParamKind::Float,
            min,
            max,
        }
    }

    pub fn int(
        name: impl Into<String>,
        default: i64,
        doc: impl Into<String>,
        min: Option<i64>,
        max: Option<i64>,
    ) -> Self {
        Self {
            name: name.into(),
            default: json!(default),
            doc: doc.into(),
            kind: ParamKind::Int,
            min: min.map(|v| v as f64),
            max: max.map(|v| v as f64),
        }
    }

    pub fn points(name: impl Into<String>, default: Value, doc: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            default,
            doc: doc.into(),
            kind: ParamKind::Points,
            min: None,
            max: None,
        }
    }

    pub fn str(
        name: impl Into<String>,
        default: impl Into<String>,
        doc: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            default: json!(default.into()),
            doc: doc.into(),
            kind: ParamKind::Str,
            min: None,
            max: None,
        }
    }

    pub fn vec3(
        name: impl Into<String>,
        default: [f64; 3],
        doc: impl Into<String>,
        min: Option<f64>,
        max: Option<f64>,
    ) -> Self {
        Self {
            name: name.into(),
            default: json!(default),
            doc: doc.into(),
            kind: ParamKind::Vec3,
            min,
            max,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AxisSpec {
    pub name: String,
    pub along: String,
    pub param: Option<String>,
    pub doc: String,
}

impl AxisSpec {
    pub fn new(
        name: impl Into<String>,
        along: impl Into<String>,
        param: Option<&str>,
        doc: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            along: along.into(),
            param: param.map(str::to_string),
            doc: doc.into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Built {
    pub mesh: Mesh,
    pub anchors: BTreeMap<String, Frame>,
    pub spans: BTreeMap<String, [f64; 2]>,
}

#[derive(Debug, Clone)]
pub struct PartContext {
    pub rng: SplitMix64,
    pub region: String,
    pub part_id: String,
    pub seed: i64,
}

impl PartContext {
    pub fn new(seed: i64, part_id: impl Into<String>, region: impl Into<String>) -> Self {
        let part_id = part_id.into();
        let rng = SplitMix64::for_part(seed, &part_id);
        Self {
            rng,
            region: region.into(),
            part_id,
            seed,
        }
    }

    /// Deterministic per-part seed (`seed * 1_000_003 + crc32(part_id)`).
    pub fn part_seed(&self) -> i64 {
        crate::rng::part_seed(self.seed, &self.part_id)
    }
}

/// Trait implemented by built-in part builders and external plugin adapters.
pub trait PartBuilder: Send + Sync {
    fn build(
        &self,
        params: &BTreeMap<String, Value>,
        ctx: &mut PartContext,
    ) -> Result<Built, PartError>;
}

/// Adapter wrapping a closure or function pointer as a [`PartBuilder`].
pub struct FnPartBuilder<F>(pub F);

impl<F> PartBuilder for FnPartBuilder<F>
where
    F: Fn(&BTreeMap<String, Value>, &mut PartContext) -> Result<Built, PartError> + Send + Sync,
{
    fn build(
        &self,
        params: &BTreeMap<String, Value>,
        ctx: &mut PartContext,
    ) -> Result<Built, PartError> {
        (self.0)(params, ctx)
    }
}

/// Serializable descriptor for a part (used by `--describe` plugin discovery and docs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartDescriptor {
    #[serde(rename = "part")]
    pub name: String,
    pub family: String,
    pub doc: String,
    pub region: String,
    pub params: Vec<ParamSpec>,
    pub anchors: BTreeMap<String, String>,
    pub frame: Vec<AxisSpec>,
}

#[derive(Clone)]
pub struct PartSpec {
    pub name: String,
    pub family: String,
    pub doc: String,
    pub params: Vec<ParamSpec>,
    pub anchors: BTreeMap<String, String>,
    pub frame: Vec<AxisSpec>,
    pub region: String,
    pub builder: Arc<dyn PartBuilder>,
}

impl PartSpec {
    pub fn from_descriptor(desc: PartDescriptor, builder: Arc<dyn PartBuilder>) -> Self {
        Self {
            name: desc.name,
            family: desc.family,
            doc: desc.doc,
            params: desc.params,
            anchors: desc.anchors,
            frame: desc.frame,
            region: desc.region,
            builder,
        }
    }

    pub fn defaults(&self) -> BTreeMap<String, Value> {
        self.params
            .iter()
            .map(|p| (p.name.clone(), p.default.clone()))
            .collect()
    }

    pub fn descriptor(&self) -> PartDescriptor {
        PartDescriptor {
            name: self.name.clone(),
            family: self.family.clone(),
            doc: self.doc.clone(),
            region: self.region.clone(),
            params: self.params.clone(),
            anchors: self.anchors.clone(),
            frame: self.frame.clone(),
        }
    }

    pub fn describe(&self) -> Value {
        serde_json::to_value(self.descriptor()).expect("PartDescriptor serialization cannot fail")
    }

    pub fn build(
        &self,
        params: &BTreeMap<String, Value>,
        ctx: &mut PartContext,
    ) -> Result<Built, PartError> {
        self.builder.build(params, ctx)
    }
}

#[derive(Default, Clone)]
pub struct PartRegistry {
    specs: BTreeMap<String, PartSpec>,
}

impl PartRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registry pre-populated with all 12 built-in parts.
    pub fn with_builtins() -> Self {
        let mut reg = Self::new();
        primitives::register(&mut reg);
        weapon::register(&mut reg);
        architectural::register(&mut reg);
        organic::register(&mut reg);
        reg
    }

    pub fn register(&mut self, spec: PartSpec) -> Result<(), PartError> {
        if self.specs.contains_key(&spec.name) {
            return Err(PartError::DuplicatePart(spec.name));
        }
        self.specs.insert(spec.name.clone(), spec);
        Ok(())
    }

    pub fn register_plugin(
        &mut self,
        descriptor: PartDescriptor,
        builder: Arc<dyn PartBuilder>,
    ) -> Result<(), PartError> {
        self.register(PartSpec::from_descriptor(descriptor, builder))
    }

    pub fn get(&self, name: &str) -> Option<&PartSpec> {
        self.specs.get(name)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &PartSpec)> {
        self.specs.iter()
    }

    pub fn names(&self) -> Vec<&str> {
        self.specs.keys().map(String::as_str).collect()
    }

    pub fn build(
        &self,
        name: &str,
        params: &BTreeMap<String, Value>,
        ctx: &mut PartContext,
    ) -> Result<Built, PartError> {
        let spec = self
            .specs
            .get(name)
            .ok_or_else(|| PartError::UnknownPart(name.to_string()))?;
        spec.build(params, ctx)
    }

    pub fn build_with_defaults(
        &self,
        name: &str,
        overrides: &BTreeMap<String, Value>,
        ctx: &mut PartContext,
    ) -> Result<Built, PartError> {
        let spec = self
            .specs
            .get(name)
            .ok_or_else(|| PartError::UnknownPart(name.to_string()))?;
        let mut params = spec.defaults();
        for (k, v) in overrides {
            params.insert(k.clone(), v.clone());
        }
        spec.build(&params, ctx)
    }
}

// --- Parameter extraction helpers -----------------------------------------

pub(crate) fn param_f64(
    params: &BTreeMap<String, Value>,
    name: &'static str,
) -> Result<f64, PartError> {
    let v = params.get(name).ok_or(PartError::MissingParam(name))?;
    v.as_f64().ok_or_else(|| PartError::InvalidParam {
        name,
        reason: format!("expected a number, got {v}"),
    })
}

pub(crate) fn param_i64(
    params: &BTreeMap<String, Value>,
    name: &'static str,
) -> Result<i64, PartError> {
    let v = params.get(name).ok_or(PartError::MissingParam(name))?;
    if let Some(i) = v.as_i64() {
        return Ok(i);
    }
    if let Some(f) = v.as_f64()
        && f.is_finite()
        && f.fract() == 0.0
    {
        return Ok(f as i64);
    }
    Err(PartError::InvalidParam {
        name,
        reason: format!("expected an integer, got {v}"),
    })
}

pub(crate) fn param_usize(
    params: &BTreeMap<String, Value>,
    name: &'static str,
) -> Result<usize, PartError> {
    let i = param_i64(params, name)?;
    usize::try_from(i).map_err(|_| PartError::InvalidParam {
        name,
        reason: format!("expected non-negative integer, got {i}"),
    })
}

pub(crate) fn param_str<'a>(
    params: &'a BTreeMap<String, Value>,
    name: &'static str,
) -> Result<&'a str, PartError> {
    let v = params.get(name).ok_or(PartError::MissingParam(name))?;
    v.as_str().ok_or_else(|| PartError::InvalidParam {
        name,
        reason: format!("expected string, got {v}"),
    })
}

pub(crate) fn param_vec3(
    params: &BTreeMap<String, Value>,
    name: &'static str,
) -> Result<[f64; 3], PartError> {
    let v = params.get(name).ok_or(PartError::MissingParam(name))?;
    let arr = v.as_array().ok_or_else(|| PartError::InvalidParam {
        name,
        reason: format!("expected [x, y, z], got {v}"),
    })?;
    if arr.len() != 3 {
        return Err(PartError::InvalidParam {
            name,
            reason: format!("expected 3 numbers, got {}", arr.len()),
        });
    }
    let x = arr[0].as_f64().ok_or_else(|| PartError::InvalidParam {
        name,
        reason: "vec3 element must be a number".to_string(),
    })?;
    let y = arr[1].as_f64().ok_or_else(|| PartError::InvalidParam {
        name,
        reason: "vec3 element must be a number".to_string(),
    })?;
    let z = arr[2].as_f64().ok_or_else(|| PartError::InvalidParam {
        name,
        reason: "vec3 element must be a number".to_string(),
    })?;
    Ok([x, y, z])
}

pub(crate) fn param_points_n<const N: usize>(
    params: &BTreeMap<String, Value>,
    name: &'static str,
) -> Result<Vec<[f64; N]>, PartError> {
    let v = params.get(name).ok_or(PartError::MissingParam(name))?;
    let arr = v.as_array().ok_or_else(|| PartError::InvalidParam {
        name,
        reason: format!("expected list of {N}-number points, got {v}"),
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let pt = item.as_array().ok_or_else(|| PartError::InvalidParam {
            name,
            reason: format!("expected {N}-number point, got {item}"),
        })?;
        if pt.len() != N {
            return Err(PartError::InvalidParam {
                name,
                reason: format!("expected {N}-number point, got {}", pt.len()),
            });
        }
        let mut coords = [0.0; N];
        for (i, val) in pt.iter().enumerate() {
            coords[i] = val.as_f64().ok_or_else(|| PartError::InvalidParam {
                name,
                reason: "point coordinate must be a number".to_string(),
            })?;
        }
        out.push(coords);
    }
    Ok(out)
}

pub(crate) fn anchors_map<const N: usize>(pairs: [(&str, Frame); N]) -> BTreeMap<String, Frame> {
    pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect()
}

pub(crate) fn spans_map<const N: usize>(
    pairs: [(&str, [f64; 2]); N],
) -> BTreeMap<String, [f64; 2]> {
    pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect()
}

pub(crate) fn anchor_docs<const N: usize>(pairs: [(&str, &str); N]) -> BTreeMap<String, String> {
    pairs
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}
