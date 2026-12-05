//! Animation bundle specification types, strict allowed key sets,
//! retarget presets, and bone map defaults matching `foundry/anim/spec.py`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::rig::humanoid::BONE_NAMES;

pub const VALID_EASES: [&str; 4] = ["linear", "smooth", "in", "out"];
pub const VALID_KINDS: [&str; 6] = ["poses", "cycle", "swing", "additive", "retarget", "compose"];
pub const VALID_ROOT_MOTION: [&str; 2] = ["in_place", "extract_root"];
pub const VALID_LAYER_MODES: [&str; 2] = ["override", "additive"];

pub const TOP_LEVEL_KEYS: [&str; 11] = [
    "armor", "bone_map", "brief", "clips", "family", "fps", "lineage", "name", "poses", "props",
    "rig",
];

pub const COMMON_CLIP_KEYS: [&str; 16] = [
    "carry_hands",
    "clamp_arm_reach",
    "default_aim_l",
    "default_aim_r",
    "default_hand_l",
    "default_hand_r",
    "elbow_pole",
    "events",
    "frames",
    "keep_all_locations",
    "kind",
    "level_feet",
    "loop",
    "name",
    "root_motion",
    "two_handed_grip",
];

pub const POSES_CLIP_KEYS: [&str; 17] = [
    "carry_hands",
    "clamp_arm_reach",
    "default_aim_l",
    "default_aim_r",
    "default_hand_l",
    "default_hand_r",
    "elbow_pole",
    "events",
    "frames",
    "keep_all_locations",
    "keys",
    "kind",
    "level_feet",
    "loop",
    "name",
    "root_motion",
    "two_handed_grip",
];

pub const CYCLE_CLIP_KEYS: [&str; 39] = [
    "arm_swing",
    "carry_aim_l",
    "carry_aim_r",
    "carry_aim_sway_deg",
    "carry_bob_scale",
    "carry_hand_l",
    "carry_hand_r",
    "carry_hands",
    "carry_sway_l",
    "carry_sway_r",
    "clamp_arm_reach",
    "default_aim_l",
    "default_aim_r",
    "default_hand_l",
    "default_hand_r",
    "elbow",
    "elbow_pole",
    "events",
    "frames",
    "hip_bob",
    "hip_drop",
    "hip_sway",
    "keep_all_locations",
    "kind",
    "level_feet",
    "lift_height",
    "loop",
    "name",
    "pelvis_roll",
    "pelvis_twist",
    "root_motion",
    "shoulder_bob",
    "stance_duty",
    "stride_length",
    "stride_width",
    "torso_lean",
    "torso_roll",
    "torso_twist",
    "two_handed_grip",
];

pub const SWING_CLIP_KEYS: [&str; 47] = [
    "arc_center",
    "arc_end_deg",
    "arc_radius",
    "arc_start_deg",
    "bend_impact",
    "bend_windup",
    "blade_lag_deg",
    "blade_pitch_deg",
    "carry_hands",
    "clamp_arm_reach",
    "contact_frac",
    "default_aim_l",
    "default_aim_r",
    "default_hand_l",
    "default_hand_r",
    "drop_impact",
    "drop_windup",
    "elbow_lift",
    "elbow_pole",
    "events",
    "follow_frac",
    "frames",
    "guard_aim_r",
    "guard_bend",
    "guard_drop",
    "guard_hand_r",
    "guard_twist",
    "keep_all_locations",
    "kind",
    "level_feet",
    "loop",
    "lunge_foot",
    "lunge_fwd",
    "name",
    "off_aim",
    "off_hand_guard",
    "off_hand_peak",
    "pelvis_follow",
    "pelvis_windup",
    "plane_pitch_deg",
    "plane_roll_deg",
    "root_motion",
    "shoulder_drive_deg",
    "twist_follow",
    "twist_windup",
    "two_handed_grip",
    "windup_frac",
];

pub const ADDITIVE_CLIP_KEYS: [&str; 16] = [
    "arm_spread",
    "breath_amp",
    "breath_cycles",
    "events",
    "frames",
    "head_pitch",
    "head_yaw",
    "hip_drop",
    "kind",
    "loop",
    "name",
    "shoulder_drop",
    "shoulder_roll",
    "spine_bend",
    "spine_lean",
    "tremor_amp",
];

pub const KEYFRAME_KEYS: [&str; 24] = [
    "aim_l",
    "aim_r",
    "bend",
    "carry_hands",
    "drop",
    "ease",
    "elbow",
    "f",
    "hand_l",
    "hand_r",
    "head_pitch",
    "head_yaw",
    "lean",
    "pelvis_roll",
    "pelvis_twist",
    "pose",
    "shift",
    "shoulder_drop",
    "shoulder_yaw_l",
    "shoulder_yaw_r",
    "step",
    "toes",
    "twist",
    "two_handed_grip",
];

pub const POSE_PRESET_KEYS: [&str; 22] = [
    "aim_l",
    "aim_r",
    "bend",
    "carry_hands",
    "drop",
    "ease",
    "elbow",
    "hand_l",
    "hand_r",
    "head_pitch",
    "head_yaw",
    "lean",
    "pelvis_roll",
    "pelvis_twist",
    "shift",
    "shoulder_drop",
    "shoulder_yaw_l",
    "shoulder_yaw_r",
    "step",
    "toes",
    "twist",
    "two_handed_grip",
];

pub const EVENT_KEYS: [&str; 3] = ["data", "frame", "name"];

pub const RETARGET_CLIP_KEYS: [&str; 16] = [
    "action",
    "end_frame",
    "events",
    "foot_lock",
    "frames",
    "keep_all_locations",
    "kind",
    "loop",
    "loop_blend_frames",
    "name",
    "preset",
    "root_motion",
    "source",
    "source_bone_map",
    "speed_curve",
    "start_frame",
];

pub const COMPOSE_CLIP_KEYS: [&str; 12] = [
    "base",
    "end_frame",
    "events",
    "frames",
    "keep_all_locations",
    "kind",
    "layers",
    "loop",
    "loop_blend_frames",
    "name",
    "root_motion",
    "start_frame",
];

pub const COMPOSE_LAYER_KEYS: [&str; 4] = ["clip", "mask", "mode", "weight"];

pub const UNIVERSAL_RETARGET_PRESET: [(&str, &str); 23] = [
    ("root", "root"),
    ("pelvis", "pelvis"),
    ("spine_01", "spine_01"),
    ("spine_02", "spine_02"),
    ("spine_03", "spine_03"),
    ("neck", "neck"),
    ("head", "head"),
    ("clavicle_l", "clavicle_l"),
    ("upper_arm_l", "upper_arm_l"),
    ("lower_arm_l", "lower_arm_l"),
    ("hand_l", "hand_l"),
    ("clavicle_r", "clavicle_r"),
    ("upper_arm_r", "upper_arm_r"),
    ("lower_arm_r", "lower_arm_r"),
    ("hand_r", "hand_r"),
    ("thigh_l", "thigh_l"),
    ("shin_l", "shin_l"),
    ("foot_l", "foot_l"),
    ("toe_l", "toe_l"),
    ("thigh_r", "thigh_r"),
    ("shin_r", "shin_r"),
    ("foot_r", "foot_r"),
    ("toe_r", "toe_r"),
];

pub const MIXAMO_RETARGET_PRESET: [(&str, &str); 22] = [
    ("mixamorig:Hips", "pelvis"),
    ("mixamorig:Spine", "spine_01"),
    ("mixamorig:Spine1", "spine_02"),
    ("mixamorig:Spine2", "spine_03"),
    ("mixamorig:Neck", "neck"),
    ("mixamorig:Head", "head"),
    ("mixamorig:LeftShoulder", "clavicle_l"),
    ("mixamorig:LeftArm", "upper_arm_l"),
    ("mixamorig:LeftForeArm", "lower_arm_l"),
    ("mixamorig:LeftHand", "hand_l"),
    ("mixamorig:RightShoulder", "clavicle_r"),
    ("mixamorig:RightArm", "upper_arm_r"),
    ("mixamorig:RightForeArm", "lower_arm_r"),
    ("mixamorig:RightHand", "hand_r"),
    ("mixamorig:LeftUpLeg", "thigh_l"),
    ("mixamorig:LeftLeg", "shin_l"),
    ("mixamorig:LeftFoot", "foot_l"),
    ("mixamorig:LeftToeBase", "toe_l"),
    ("mixamorig:RightUpLeg", "thigh_r"),
    ("mixamorig:RightLeg", "shin_r"),
    ("mixamorig:RightFoot", "foot_r"),
    ("mixamorig:RightToeBase", "toe_r"),
];

pub const RIGIFY_RETARGET_PRESET: [(&str, &str); 22] = [
    ("DEF-hips", "pelvis"),
    ("DEF-spine.001", "spine_01"),
    ("DEF-spine.002", "spine_02"),
    ("DEF-spine.003", "spine_03"),
    ("DEF-neck", "neck"),
    ("DEF-head", "head"),
    ("DEF-shoulder.L", "clavicle_l"),
    ("DEF-upper_arm.L", "upper_arm_l"),
    ("DEF-forearm.L", "lower_arm_l"),
    ("DEF-hand.L", "hand_l"),
    ("DEF-shoulder.R", "clavicle_r"),
    ("DEF-upper_arm.R", "upper_arm_r"),
    ("DEF-forearm.R", "lower_arm_r"),
    ("DEF-hand.R", "hand_r"),
    ("DEF-thigh.L", "thigh_l"),
    ("DEF-shin.L", "shin_l"),
    ("DEF-foot.L", "foot_l"),
    ("DEF-toe.L", "toe_l"),
    ("DEF-thigh.R", "thigh_r"),
    ("DEF-shin.R", "shin_r"),
    ("DEF-foot.R", "foot_r"),
    ("DEF-toe.R", "toe_r"),
];

pub const RETARGET_PRESETS: [(&str, &[(&str, &str)]); 3] = [
    ("universal", &UNIVERSAL_RETARGET_PRESET),
    ("mixamo", &MIXAMO_RETARGET_PRESET),
    ("rigify", &RIGIFY_RETARGET_PRESET),
];

pub fn retarget_preset(name: &str) -> Option<BTreeMap<String, String>> {
    RETARGET_PRESETS
        .iter()
        .find(|&&(k, _)| k == name)
        .map(|&(_, pairs)| {
            pairs
                .iter()
                .map(|&(k, v)| (k.to_string(), v.to_string()))
                .collect()
        })
}

pub fn default_bone_map() -> BTreeMap<String, String> {
    BONE_NAMES
        .iter()
        .map(|&b| (b.to_string(), b.to_string()))
        .collect()
}

pub fn clip_keys_for_kind(kind: ClipKind) -> &'static [&'static str] {
    match kind {
        ClipKind::Poses => &POSES_CLIP_KEYS,
        ClipKind::Cycle => &CYCLE_CLIP_KEYS,
        ClipKind::Swing => &SWING_CLIP_KEYS,
        ClipKind::Additive => &ADDITIVE_CLIP_KEYS,
        ClipKind::Retarget => &RETARGET_CLIP_KEYS,
        ClipKind::Compose => &COMPOSE_CLIP_KEYS,
    }
}

#[derive(Debug, Error, Clone, PartialEq)]
pub enum AnimError {
    #[error("{0}")]
    Validation(String),
}

impl AnimError {
    pub(crate) fn msg(s: impl Into<String>) -> Self {
        Self::Validation(s.into())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClipKind {
    Poses,
    Cycle,
    Swing,
    Additive,
    Retarget,
    Compose,
}

impl ClipKind {
    pub const ALL_STRS: &'static [&'static str] = &VALID_KINDS;

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Poses => "poses",
            Self::Cycle => "cycle",
            Self::Swing => "swing",
            Self::Additive => "additive",
            Self::Retarget => "retarget",
            Self::Compose => "compose",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s {
            "poses" => Some(Self::Poses),
            "cycle" => Some(Self::Cycle),
            "swing" => Some(Self::Swing),
            "additive" => Some(Self::Additive),
            "retarget" => Some(Self::Retarget),
            "compose" => Some(Self::Compose),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RootMotion {
    #[default]
    InPlace,
    ExtractRoot,
}

impl RootMotion {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InPlace => "in_place",
            Self::ExtractRoot => "extract_root",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s {
            "in_place" => Some(Self::InPlace),
            "extract_root" => Some(Self::ExtractRoot),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerMode {
    #[default]
    Override,
    Additive,
}

impl LayerMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Override => "override",
            Self::Additive => "additive",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s {
            "override" => Some(Self::Override),
            "additive" => Some(Self::Additive),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EaseKind {
    Linear,
    #[default]
    Smooth,
    In,
    Out,
}

impl EaseKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Smooth => "smooth",
            Self::In => "in",
            Self::Out => "out",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s {
            "linear" => Some(Self::Linear),
            "smooth" => Some(Self::Smooth),
            "in" => Some(Self::In),
            "out" => Some(Self::Out),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PropSpec {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bone: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rot_deg: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ArmorSpec {
    Path(String),
    Object {
        path: String,
        #[serde(flatten)]
        extra: BTreeMap<String, Value>,
    },
}

impl ArmorSpec {
    pub fn path(&self) -> &str {
        match self {
            Self::Path(s) => s,
            Self::Object { path, .. } => path,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EventSpec {
    pub frame: usize,
    pub name: String,
    pub time_s: f64,
    pub fraction: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedComposeLayer {
    pub clip: String,
    pub bones: Vec<String>,
    pub weight: f64,
    pub mode: LayerMode,
}

fn default_anim_name() -> String {
    "animations".to_string()
}

fn default_fps() -> usize {
    30
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimSpec {
    #[serde(default = "default_anim_name")]
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub brief: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lineage: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rig: Option<String>,
    #[serde(default = "default_fps")]
    pub fps: usize,
    #[serde(default)]
    pub bone_map: BTreeMap<String, String>,
    #[serde(default)]
    pub props: Vec<PropSpec>,
    #[serde(default)]
    pub armor: Vec<ArmorSpec>,
    #[serde(default)]
    pub poses: BTreeMap<String, Value>,
    pub clips: Vec<Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidatedAnimSpec {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub brief: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lineage: Option<Value>,
    pub rig: String,
    pub fps: usize,
    pub bone_map: BTreeMap<String, String>,
    pub props: Vec<PropSpec>,
    pub armor: Vec<String>,
    pub poses: BTreeMap<String, BTreeMap<String, Value>>,
    pub clips: Vec<Value>,
}

impl ValidatedAnimSpec {
    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).expect("ValidatedAnimSpec serialization cannot fail")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rig::humanoid::BONE_NAMES;
    use serde_json::json;

    #[test]
    fn key_sets_and_retarget_presets_match_python_counts() {
        assert_eq!(TOP_LEVEL_KEYS.len(), 11);
        assert_eq!(COMMON_CLIP_KEYS.len(), 16);
        assert_eq!(POSES_CLIP_KEYS.len(), 17);
        assert_eq!(CYCLE_CLIP_KEYS.len(), 39);
        assert_eq!(SWING_CLIP_KEYS.len(), 47);
        assert_eq!(ADDITIVE_CLIP_KEYS.len(), 16);
        assert_eq!(KEYFRAME_KEYS.len(), 24);
        assert_eq!(POSE_PRESET_KEYS.len(), 22);
        assert_eq!(EVENT_KEYS.len(), 3);
        assert_eq!(RETARGET_CLIP_KEYS.len(), 16);
        assert_eq!(COMPOSE_CLIP_KEYS.len(), 12);
        assert_eq!(COMPOSE_LAYER_KEYS.len(), 4);

        // Ensure COMPOSE_CLIP_KEYS is sorted properly in slice checks
        for &k in &COMMON_CLIP_KEYS {
            assert!(POSES_CLIP_KEYS.contains(&k));
            assert!(CYCLE_CLIP_KEYS.contains(&k));
            assert!(SWING_CLIP_KEYS.contains(&k));
        }

        assert_eq!(retarget_preset("universal").unwrap().len(), 23);
        assert_eq!(retarget_preset("mixamo").unwrap().len(), 22);
        assert_eq!(retarget_preset("rigify").unwrap().len(), 22);
        assert!(retarget_preset("unknown").is_none());

        let bm = default_bone_map();
        assert_eq!(bm.len(), BONE_NAMES.len());
        assert_eq!(bm["socket_hand_r"], "socket_hand_r");
    }

    #[test]
    fn anim_spec_deserializes_props_and_both_armor_forms() {
        let raw = json!({
            "name": "armed_pack",
            "rig": "hero.glb",
            "props": [
                {
                    "path": "sword.glb",
                    "bone": "socket_hand_r",
                    "offset": [0.01, 0.02, 0.03],
                    "rot_deg": [0.0, 90.0, 0.0],
                    "scale": 1.1
                }
            ],
            "armor": [
                "helm.glb",
                {"path": "cuirass.glb"}
            ],
            "clips": [
                {"name": "Idle", "kind": "additive", "frames": 10}
            ]
        });
        let spec: AnimSpec = serde_json::from_value(raw.clone()).unwrap();
        assert_eq!(spec.props.len(), 1);
        assert_eq!(spec.props[0].path, "sword.glb");
        assert_eq!(spec.props[0].bone.as_deref(), Some("socket_hand_r"));
        assert_eq!(spec.props[0].offset, Some([0.01, 0.02, 0.03]));
        assert_eq!(spec.props[0].rot_deg, Some([0.0, 90.0, 0.0]));
        assert_eq!(spec.props[0].scale, Some(1.1));

        assert_eq!(spec.armor.len(), 2);
        assert_eq!(spec.armor[0].path(), "helm.glb");
        assert_eq!(spec.armor[1].path(), "cuirass.glb");

        // Round-trip preserves verbatim structure
        let re = serde_json::to_value(&spec).unwrap();
        assert_eq!(re["props"], raw["props"]);
        assert_eq!(re["armor"], raw["armor"]);
    }
}
