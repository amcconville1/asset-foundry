//! Concept-to-3D & organic humanoid mesh rigging spec validation,
//! matching `foundry/rig/from_concept.py`.

use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::humanoid::{Proportions, RigError, parse_int_value, validate_proportions};

pub const DEFAULT_MODEL_BLOCKS: &str = "OzzyGT/hunyuan3d_2mini_custom_blocks";
pub const DEFAULT_MODEL_WEIGHTS: &str = "OzzyGT/hunyuan3d_2mini_turbo";

pub const CONCEPT_SPEC_KEYS: [&str; 14] = [
    "erode_edge",
    "gpu_python",
    "image",
    "mesh",
    "model_blocks",
    "model_weights",
    "name",
    "octree",
    "proportions",
    "render_size",
    "rot_z_deg",
    "seed",
    "steps",
    "target_tris",
];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConceptRigSpec {
    pub name: String,
    pub image: Option<String>,
    pub mesh: Option<String>,
    pub proportions: Proportions,
    pub target_tris: usize,
    pub steps: usize,
    pub octree: usize,
    pub seed: i64,
    pub erode_edge: usize,
    pub rot_z_deg: f64,
    pub render_size: usize,
    pub model_blocks: String,
    pub model_weights: String,
    pub gpu_python: Option<String>,
}

fn optional_non_empty_str(val: Option<&Value>, key: &str) -> Result<Option<String>, RigError> {
    match val {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let s = v
                .as_str()
                .ok_or_else(|| RigError::msg(format!("concept-rig {key:?} must be a string")))?;
            if s.is_empty() {
                Ok(None)
            } else {
                Ok(Some(s.to_string()))
            }
        }
    }
}

pub fn validate_concept_spec(raw: &Value) -> Result<ConceptRigSpec, RigError> {
    let obj = raw
        .as_object()
        .ok_or_else(|| RigError::msg("concept-rig spec must be a dict"))?;

    let mut bad: Vec<&str> = obj
        .keys()
        .map(String::as_str)
        .filter(|k| !CONCEPT_SPEC_KEYS.contains(k))
        .collect();
    bad.sort_unstable();
    if !bad.is_empty() {
        return Err(RigError::msg(format!(
            "unknown concept-rig key(s) {bad:?}; allowed: {CONCEPT_SPEC_KEYS:?}"
        )));
    }

    let image = optional_non_empty_str(obj.get("image"), "image")?;
    let mesh = optional_non_empty_str(obj.get("mesh"), "mesh")?;
    if image.is_none() && mesh.is_none() {
        return Err(RigError::msg(
            "concept-rig requires at least one of 'image' or 'mesh'",
        ));
    }

    let target_tris = match obj.get("target_tris") {
        None | Some(Value::Null) => 8500,
        Some(v) => parse_int_value(v, "target_tris")?,
    };
    if !(500..=100_000).contains(&target_tris) {
        return Err(RigError::msg(format!(
            "target_tris must be in [500, 100000] (got {target_tris})"
        )));
    }

    let steps = match obj.get("steps") {
        None | Some(Value::Null) => 20,
        Some(v) => parse_int_value(v, "steps")?,
    };
    if !(4..=100).contains(&steps) {
        return Err(RigError::msg(format!(
            "steps must be in [4, 100] (got {steps})"
        )));
    }

    let octree = match obj.get("octree") {
        None | Some(Value::Null) => 300,
        Some(v) => parse_int_value(v, "octree")?,
    };
    if !(128..=512).contains(&octree) {
        return Err(RigError::msg(format!(
            "octree must be in [128, 512] (got {octree})"
        )));
    }

    let erode_edge = match obj.get("erode_edge") {
        None | Some(Value::Null) => 4,
        Some(v) => parse_int_value(v, "erode_edge")?,
    };
    if !(0..=16).contains(&erode_edge) {
        return Err(RigError::msg(format!(
            "erode_edge must be in [0, 16] (got {erode_edge})"
        )));
    }

    let proportions = validate_proportions(obj.get("proportions"))?;

    let explicit_name = optional_non_empty_str(obj.get("name"), "name")?;
    let derived_name = explicit_name.unwrap_or_else(|| {
        let src = image.as_deref().or(mesh.as_deref()).unwrap_or("");
        Path::new(src)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default()
    });
    let name = derived_name.trim().to_string();
    if name.is_empty() {
        return Err(RigError::msg("concept-rig 'name' must be non-empty"));
    }

    let seed = match obj.get("seed") {
        None | Some(Value::Null) => 42,
        Some(v) => parse_int_value(v, "seed")?,
    };

    let rot_z_deg = match obj.get("rot_z_deg") {
        None | Some(Value::Null) => 0.0,
        Some(v) => {
            let f = v
                .as_f64()
                .ok_or_else(|| RigError::msg(format!("rot_z_deg must be a number (got {v})")))?;
            if !f.is_finite() {
                return Err(RigError::msg("rot_z_deg must be finite"));
            }
            f
        }
    };

    let render_size = match obj.get("render_size") {
        None | Some(Value::Null) => 512,
        Some(v) => {
            let sz = parse_int_value(v, "render_size")?;
            if sz <= 0 {
                return Err(RigError::msg(format!(
                    "render_size must be positive (got {sz})"
                )));
            }
            sz
        }
    };

    let model_blocks = match obj.get("model_blocks") {
        None | Some(Value::Null) => DEFAULT_MODEL_BLOCKS.to_string(),
        Some(v) => v
            .as_str()
            .ok_or_else(|| RigError::msg("concept-rig 'model_blocks' must be a string"))?
            .to_string(),
    };

    let model_weights = match obj.get("model_weights") {
        None | Some(Value::Null) => DEFAULT_MODEL_WEIGHTS.to_string(),
        Some(v) => v
            .as_str()
            .ok_or_else(|| RigError::msg("concept-rig 'model_weights' must be a string"))?
            .to_string(),
    };

    let gpu_python = optional_non_empty_str(obj.get("gpu_python"), "gpu_python")?;

    Ok(ConceptRigSpec {
        name,
        image,
        mesh,
        proportions,
        target_tris: target_tris as usize,
        steps: steps as usize,
        octree: octree as usize,
        seed,
        erode_edge: erode_edge as usize,
        rot_z_deg,
        render_size: render_size as usize,
        model_blocks,
        model_weights,
        gpu_python,
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn valid_concept_spec_defaults_and_name_derivation() {
        let cfg = validate_concept_spec(&json!({
            "image": "dir/hero.png",
            "target_tris": 6000,
            "proportions": {"height": 1.85}
        }))
        .unwrap();
        assert_eq!(cfg.name, "hero");
        assert_eq!(cfg.target_tris, 6000);
        assert!((cfg.proportions.height - 1.85).abs() < 1e-12);
        assert_eq!(cfg.steps, 20);
        assert_eq!(cfg.octree, 300);
        assert_eq!(cfg.seed, 42);
        assert_eq!(cfg.erode_edge, 4);
        assert_eq!(cfg.render_size, 512);
        assert_eq!(cfg.model_blocks, DEFAULT_MODEL_BLOCKS);
        assert_eq!(cfg.model_weights, DEFAULT_MODEL_WEIGHTS);
        assert_eq!(cfg.gpu_python, None);
    }

    #[test]
    fn concept_spec_rejects_missing_inputs_unknown_keys_and_out_of_range() {
        let err = validate_concept_spec(&json!({})).unwrap_err();
        assert!(err.to_string().contains("at least one of"));

        let err = validate_concept_spec(&json!({"mesh": "a.glb", "bogus": 1})).unwrap_err();
        assert!(err.to_string().contains("unknown concept-rig key(s)"));

        let err = validate_concept_spec(&json!({"mesh": "a.glb", "target_tris": 100})).unwrap_err();
        assert!(err.to_string().contains("target_tris"));

        let err =
            validate_concept_spec(&json!({"mesh": "a.glb", "target_tris": 200_000})).unwrap_err();
        assert!(err.to_string().contains("target_tris"));

        let err = validate_concept_spec(&json!({"mesh": "a.glb", "steps": 2})).unwrap_err();
        assert!(err.to_string().contains("steps"));

        let err = validate_concept_spec(&json!({"mesh": "a.glb", "octree": 64})).unwrap_err();
        assert!(err.to_string().contains("octree"));

        let err = validate_concept_spec(&json!({"mesh": "a.glb", "erode_edge": 99})).unwrap_err();
        assert!(err.to_string().contains("erode_edge"));

        let err = validate_concept_spec(&json!({"mesh": "a.glb", "render_size": 0})).unwrap_err();
        assert!(err.to_string().contains("render_size"));
    }
}
