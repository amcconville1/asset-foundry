//! Pure glTF (`.glb`) compatibility checker for rig + animation library bundles,
//! matching `foundry/anim/check.py`.
//!
//! Reads the JSON chunk via [`crate::glb::read_glb_json`] (no Blender or filesystem required)
//! to verify:
//! - Every animated target node exists as a bone/joint in the target rig.
//! - No unintended `scale` tracks or non-root/pelvis `translation` tracks that stretch shared proportions.

use std::collections::{BTreeSet, HashSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::glb::{GlbError, default_allowed_translation_bones, read_glb_json};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClipCompatibility {
    pub name: String,
    pub channels: usize,
    pub bones: usize,
    pub missing_bones: Vec<String>,
    pub scale_bones: Vec<String>,
    pub extra_translation_bones: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnimCompatibilityReport {
    pub ok: bool,
    pub rig: String,
    pub animations: String,
    pub rig_bone_count: usize,
    pub clips: Vec<ClipCompatibility>,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

/// Extract targetable rig bone/socket names from a parsed glTF JSON document.
pub fn extract_rig_bones(gltf: &Value) -> BTreeSet<String> {
    let empty: Vec<Value> = Vec::new();
    let nodes = gltf
        .get("nodes")
        .and_then(Value::as_array)
        .unwrap_or(&empty);
    let skins = gltf
        .get("skins")
        .and_then(Value::as_array)
        .unwrap_or(&empty);
    let mut bones = BTreeSet::new();

    for skin in skins {
        if let Some(joints) = skin.get("joints").and_then(Value::as_array) {
            for j in joints {
                if let Some(idx) = j.as_u64().map(|v| v as usize)
                    && idx < nodes.len()
                    && let Some(name) = nodes[idx].get("name").and_then(Value::as_str)
                    && !name.is_empty()
                {
                    bones.insert(name.to_string());
                }
            }
        }
    }

    if bones.is_empty() {
        // Fallback: every named node without a mesh (e.g., armature-only GLB)
        for n in nodes {
            if let Some(name) = n.get("name").and_then(Value::as_str)
                && !name.is_empty()
                && n.get("mesh").is_none()
            {
                bones.insert(name.to_string());
            }
        }
    }

    // Also include non-deforming socket/root nodes that appear in node hierarchy
    for n in nodes {
        if let Some(name) = n.get("name").and_then(Value::as_str)
            && !name.is_empty()
            && (name.starts_with("socket_") || name == "root")
        {
            bones.insert(name.to_string());
        }
    }

    bones
}

/// Verify an exported `animations.glb` byte slice against a target `rig.glb` byte slice.
pub fn check_anim_compatibility(
    rig_glb_bytes: &[u8],
    anim_glb_bytes: &[u8],
    allowed_translation_bones: Option<&HashSet<String>>,
) -> Result<AnimCompatibilityReport, GlbError> {
    check_anim_compatibility_with_labels(
        rig_glb_bytes,
        anim_glb_bytes,
        "rig.glb",
        "animations.glb",
        allowed_translation_bones,
    )
}

/// Same as [`check_anim_compatibility`], attaching caller-provided rig/animation labels.
pub fn check_anim_compatibility_with_labels(
    rig_glb_bytes: &[u8],
    anim_glb_bytes: &[u8],
    rig_label: &str,
    anim_label: &str,
    allowed_translation_bones: Option<&HashSet<String>>,
) -> Result<AnimCompatibilityReport, GlbError> {
    let rig_doc = read_glb_json(rig_glb_bytes)?;
    let anim_doc = read_glb_json(anim_glb_bytes)?;

    let rig_bones = extract_rig_bones(&rig_doc);
    let empty: Vec<Value> = Vec::new();
    let anim_nodes = anim_doc
        .get("nodes")
        .and_then(Value::as_array)
        .unwrap_or(&empty);
    let animations = anim_doc
        .get("animations")
        .and_then(Value::as_array)
        .unwrap_or(&empty);

    let default_allow;
    let allow_trans = match allowed_translation_bones {
        Some(set) => set,
        None => {
            default_allow = default_allowed_translation_bones();
            &default_allow
        }
    };

    let mut errors = Vec::new();
    let mut warnings = Vec::new();
    let mut clips_out = Vec::with_capacity(animations.len());

    if animations.is_empty() {
        let anim_name = Path::new(anim_label)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(anim_label);
        errors.push(format!("{anim_name}: contains no animations"));
    }

    for (idx, anim) in animations.iter().enumerate() {
        let cname = anim
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("clip_{idx}"));

        let mut missing = BTreeSet::new();
        let mut scale_bones = BTreeSet::new();
        let mut trans_bones = BTreeSet::new();
        let mut target_bones = BTreeSet::new();

        let channels = anim
            .get("channels")
            .and_then(Value::as_array)
            .unwrap_or(&empty);
        for ch in channels {
            let Some(tgt) = ch.get("target").and_then(Value::as_object) else {
                continue;
            };
            let Some(n_idx) = tgt.get("node").and_then(Value::as_u64).map(|v| v as usize) else {
                continue;
            };
            if n_idx >= anim_nodes.len() {
                continue;
            }
            let cpath = tgt.get("path").and_then(Value::as_str).unwrap_or("");
            let bname = anim_nodes[n_idx]
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| format!("node_{n_idx}"));

            target_bones.insert(bname.clone());
            if !rig_bones.contains(&bname) {
                missing.insert(bname.clone());
            }
            if cpath == "scale" {
                scale_bones.insert(bname);
            } else if cpath == "translation" && !allow_trans.contains(&bname) {
                trans_bones.insert(bname);
            }
        }

        let missing_vec: Vec<String> = missing.into_iter().collect();
        let scale_vec: Vec<String> = scale_bones.into_iter().collect();
        let trans_vec: Vec<String> = trans_bones.into_iter().collect();

        if !missing_vec.is_empty() {
            errors.push(format!(
                "clip {cname:?}: missing bone(s) in rig: {missing_vec:?}"
            ));
        }
        if !scale_vec.is_empty() {
            warnings.push(format!(
                "clip {cname:?}: unintended scale track(s) on {scale_vec:?}"
            ));
        }
        if !trans_vec.is_empty() {
            warnings.push(format!(
                "clip {cname:?}: non-root/pelvis translation track(s) on {trans_vec:?} (may stretch scaled rigs)"
            ));
        }

        clips_out.push(ClipCompatibility {
            name: cname,
            channels: channels.len(),
            bones: target_bones.len(),
            missing_bones: missing_vec,
            scale_bones: scale_vec,
            extra_translation_bones: trans_vec,
        });
    }

    Ok(AnimCompatibilityReport {
        ok: errors.is_empty(),
        rig: rig_label.to_string(),
        animations: anim_label.to_string(),
        rig_bone_count: rig_bones.len(),
        clips: clips_out,
        errors,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb::{GLB_MAGIC, GLB_VERSION, JSON_CHUNK_TYPE};
    use serde_json::json;

    fn make_glb_bytes(doc: &Value) -> Vec<u8> {
        let mut json_bytes = serde_json::to_vec(doc).unwrap();
        let pad = (4 - (json_bytes.len() % 4)) % 4;
        json_bytes.resize(json_bytes.len() + pad, b' ');
        let total_len = (12 + 8 + json_bytes.len()) as u32;
        let mut out = Vec::with_capacity(total_len as usize);
        out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        out.extend_from_slice(&GLB_VERSION.to_le_bytes());
        out.extend_from_slice(&total_len.to_le_bytes());
        out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&JSON_CHUNK_TYPE.to_le_bytes());
        out.extend_from_slice(&json_bytes);
        out
    }

    #[test]
    fn clean_and_broken_anim_compatibility() {
        let rig_doc = json!({
            "asset": {"version": "2.0"},
            "nodes": [
                {"name": "root"},
                {"name": "pelvis"},
                {"name": "spine_01"},
                {"name": "hand_r"},
                {"name": "socket_hand_r"}
            ],
            "skins": [{"joints": [0, 1, 2, 3]}]
        });
        let anim_ok_doc = json!({
            "asset": {"version": "2.0"},
            "nodes": [{"name": "root"}, {"name": "pelvis"}, {"name": "hand_r"}],
            "animations": [{
                "name": "Walk",
                "channels": [
                    {"sampler": 0, "target": {"node": 1, "path": "translation"}},
                    {"sampler": 0, "target": {"node": 1, "path": "rotation"}},
                    {"sampler": 0, "target": {"node": 2, "path": "rotation"}}
                ],
                "samplers": [{"input": 0, "output": 0}]
            }]
        });
        let anim_bad_doc = json!({
            "asset": {"version": "2.0"},
            "nodes": [{"name": "pelvis"}, {"name": "hand_r"}, {"name": "unknown_bone"}],
            "animations": [{
                "name": "Broken",
                "channels": [
                    {"sampler": 0, "target": {"node": 0, "path": "scale"}},
                    {"sampler": 0, "target": {"node": 1, "path": "translation"}},
                    {"sampler": 0, "target": {"node": 2, "path": "rotation"}}
                ],
                "samplers": [{"input": 0, "output": 0}]
            }]
        });
        let anim_empty_doc = json!({
            "asset": {"version": "2.0"},
            "nodes": [{"name": "pelvis"}]
        });

        let rig_bytes = make_glb_bytes(&rig_doc);
        let ok_bytes = make_glb_bytes(&anim_ok_doc);
        let bad_bytes = make_glb_bytes(&anim_bad_doc);
        let empty_bytes = make_glb_bytes(&anim_empty_doc);

        let ok_rep = check_anim_compatibility(&rig_bytes, &ok_bytes, None).unwrap();
        assert!(ok_rep.ok);
        assert_eq!(ok_rep.rig_bone_count, 5);
        assert_eq!(ok_rep.clips.len(), 1);
        assert_eq!(ok_rep.clips[0].name, "Walk");
        assert_eq!(ok_rep.clips[0].channels, 3);
        assert_eq!(ok_rep.clips[0].bones, 2);
        assert!(ok_rep.errors.is_empty());
        assert!(ok_rep.warnings.is_empty());

        let bad_rep = check_anim_compatibility(&rig_bytes, &bad_bytes, None).unwrap();
        assert!(!bad_rep.ok);
        assert_eq!(bad_rep.errors.len(), 1);
        assert_eq!(bad_rep.warnings.len(), 2);
        assert_eq!(bad_rep.clips[0].missing_bones, vec!["unknown_bone"]);
        assert_eq!(bad_rep.clips[0].scale_bones, vec!["pelvis"]);
        assert_eq!(bad_rep.clips[0].extra_translation_bones, vec!["hand_r"]);

        // Custom allowed_translation_bones removes the translation warning for hand_r
        let custom_trans = HashSet::from(["hand_r".to_string()]);
        let custom_rep =
            check_anim_compatibility(&rig_bytes, &bad_bytes, Some(&custom_trans)).unwrap();
        assert_eq!(custom_rep.warnings.len(), 1);
        assert!(custom_rep.clips[0].extra_translation_bones.is_empty());

        let empty_rep = check_anim_compatibility(&rig_bytes, &empty_bytes, None).unwrap();
        assert!(!empty_rep.ok);
        assert!(empty_rep.errors[0].contains("contains no animations"));
    }
}
