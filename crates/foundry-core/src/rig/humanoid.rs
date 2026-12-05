//! Procedural heroic humanoid skeleton, validation, and fingerprinting.
//!
//! Matching `foundry/rig/humanoid.py`:
//! - Blender world space: `+Z` up, `-Y` forward, `-X` right, `+X` left.
//! - Exported via glTF (`export_yup=True`): `+Y` up, `+Z` forward, `-X` right, `+X` left.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::geom::{format_py_float, round_half_even_5};

pub const SOCKET_BONES: [&str; 6] = [
    "socket_hand_r",
    "socket_hand_l",
    "socket_forearm_l",
    "socket_back",
    "socket_hip_l",
    "socket_hip_r",
];

pub const BONE_NAMES: [&str; 29] = [
    "root",
    "pelvis",
    "spine_01",
    "spine_02",
    "spine_03",
    "neck",
    "head",
    "clavicle_l",
    "upper_arm_l",
    "lower_arm_l",
    "hand_l",
    "clavicle_r",
    "upper_arm_r",
    "lower_arm_r",
    "hand_r",
    "thigh_l",
    "shin_l",
    "foot_l",
    "toe_l",
    "thigh_r",
    "shin_r",
    "foot_r",
    "toe_r",
    "socket_hand_r",
    "socket_hand_l",
    "socket_forearm_l",
    "socket_back",
    "socket_hip_l",
    "socket_hip_r",
];

pub const BONE_MASKS: [(&str, &[&str]); 6] = [
    (
        "upper_body",
        &[
            "spine_01",
            "spine_02",
            "spine_03",
            "neck",
            "head",
            "clavicle_l",
            "upper_arm_l",
            "lower_arm_l",
            "hand_l",
            "clavicle_r",
            "upper_arm_r",
            "lower_arm_r",
            "hand_r",
        ],
    ),
    (
        "lower_body",
        &[
            "root", "pelvis", "thigh_l", "shin_l", "foot_l", "toe_l", "thigh_r", "shin_r",
            "foot_r", "toe_r",
        ],
    ),
    (
        "left_arm",
        &["clavicle_l", "upper_arm_l", "lower_arm_l", "hand_l"],
    ),
    (
        "right_arm",
        &["clavicle_r", "upper_arm_r", "lower_arm_r", "hand_r"],
    ),
    (
        "arms_only",
        &[
            "clavicle_l",
            "upper_arm_l",
            "lower_arm_l",
            "hand_l",
            "clavicle_r",
            "upper_arm_r",
            "lower_arm_r",
            "hand_r",
        ],
    ),
    (
        "spine_head",
        &["spine_01", "spine_02", "spine_03", "neck", "head"],
    ),
];

pub fn bone_mask(name: &str) -> Option<&'static [&'static str]> {
    BONE_MASKS
        .iter()
        .find(|&&(k, _)| k == name)
        .map(|&(_, bones)| bones)
}

pub fn bone_masks_map() -> BTreeMap<String, Vec<String>> {
    BONE_MASKS
        .iter()
        .map(|&(k, bones)| {
            (
                k.to_string(),
                bones.iter().map(|s| (*s).to_string()).collect(),
            )
        })
        .collect()
}

pub const HIDEABLE_REGIONS: [&str; 5] = ["head", "torso", "arms", "legs", "feet"];

#[derive(Debug, Error, Clone, PartialEq)]
pub enum RigError {
    #[error("{0}")]
    Validation(String),
}

impl RigError {
    pub(crate) fn msg(s: impl Into<String>) -> Self {
        Self::Validation(s.into())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Proportions {
    pub height: f64,
    pub hip_height: f64,
    pub shoulder_height: f64,
    pub shoulder_width: f64,
    pub hip_width: f64,
    pub upper_arm: f64,
    pub lower_arm: f64,
    pub hand_len: f64,
    pub thigh_ratio: f64,
    pub foot_height: f64,
    pub foot_length: f64,
    pub head_height: f64,
    pub torso_depth: f64,
    pub torso_width: f64,
    pub limb_thickness: f64,
    pub a_pose_deg: f64,
}

impl Default for Proportions {
    fn default() -> Self {
        Self {
            height: 1.82,
            hip_height: 0.95,
            shoulder_height: 1.48,
            shoulder_width: 0.44,
            hip_width: 0.21,
            upper_arm: 0.31,
            lower_arm: 0.28,
            hand_len: 0.11,
            thigh_ratio: 0.52,
            foot_height: 0.08,
            foot_length: 0.24,
            head_height: 0.22,
            torso_depth: 0.24,
            torso_width: 0.35,
            limb_thickness: 1.0,
            a_pose_deg: 28.0,
        }
    }
}

pub const PROPORTION_KEYS: [&str; 16] = [
    "a_pose_deg",
    "foot_height",
    "foot_length",
    "hand_len",
    "head_height",
    "height",
    "hip_height",
    "hip_width",
    "limb_thickness",
    "lower_arm",
    "shoulder_height",
    "shoulder_width",
    "thigh_ratio",
    "torso_depth",
    "torso_width",
    "upper_arm",
];

impl Proportions {
    pub fn validate(&self) -> Result<(), RigError> {
        let fields = [
            ("height", self.height),
            ("hip_height", self.hip_height),
            ("shoulder_height", self.shoulder_height),
            ("shoulder_width", self.shoulder_width),
            ("hip_width", self.hip_width),
            ("upper_arm", self.upper_arm),
            ("lower_arm", self.lower_arm),
            ("hand_len", self.hand_len),
            ("thigh_ratio", self.thigh_ratio),
            ("foot_height", self.foot_height),
            ("foot_length", self.foot_length),
            ("head_height", self.head_height),
            ("torso_depth", self.torso_depth),
            ("torso_width", self.torso_width),
            ("limb_thickness", self.limb_thickness),
            ("a_pose_deg", self.a_pose_deg),
        ];
        for (k, v) in fields {
            if !v.is_finite() {
                return Err(RigError::msg(format!(
                    "rig proportion {k:?} must be finite (got {v})"
                )));
            }
            if k != "a_pose_deg" && v <= 0.0 {
                return Err(RigError::msg(format!(
                    "rig proportion {k:?} must be positive (got {v})"
                )));
            }
        }
        if !(0.0..=60.0).contains(&self.a_pose_deg) {
            return Err(RigError::msg(format!(
                "a_pose_deg must be in [0, 60] (got {})",
                self.a_pose_deg
            )));
        }
        if !(0.35..=0.65).contains(&self.thigh_ratio) {
            return Err(RigError::msg(format!(
                "thigh_ratio must be in [0.35, 0.65] (got {})",
                self.thigh_ratio
            )));
        }
        if !(self.foot_height < self.hip_height
            && self.hip_height < self.shoulder_height
            && self.shoulder_height < self.height)
        {
            return Err(RigError::msg(
                "proportions must satisfy foot_height < hip_height < shoulder_height < height",
            ));
        }
        if self.shoulder_height + self.head_height * 0.85 > self.height + 0.05 {
            return Err(RigError::msg(
                "shoulder_height + head_height exceeds total height",
            ));
        }
        Ok(())
    }

    fn set_field(&mut self, key: &str, val: f64) -> Result<(), RigError> {
        match key {
            "height" => self.height = val,
            "hip_height" => self.hip_height = val,
            "shoulder_height" => self.shoulder_height = val,
            "shoulder_width" => self.shoulder_width = val,
            "hip_width" => self.hip_width = val,
            "upper_arm" => self.upper_arm = val,
            "lower_arm" => self.lower_arm = val,
            "hand_len" => self.hand_len = val,
            "thigh_ratio" => self.thigh_ratio = val,
            "foot_height" => self.foot_height = val,
            "foot_length" => self.foot_length = val,
            "head_height" => self.head_height = val,
            "torso_depth" => self.torso_depth = val,
            "torso_width" => self.torso_width = val,
            "limb_thickness" => self.limb_thickness = val,
            "a_pose_deg" => self.a_pose_deg = val,
            _ => {
                return Err(RigError::msg(format!(
                    "unknown rig proportion {key:?}; known: {PROPORTION_KEYS:?}"
                )));
            }
        }
        Ok(())
    }
}

pub fn validate_proportions(raw: Option<&Value>) -> Result<Proportions, RigError> {
    let mut props = Proportions::default();
    if let Some(val) = raw
        && !val.is_null()
    {
        let obj = val
            .as_object()
            .ok_or_else(|| RigError::msg("rig 'proportions' must be a JSON object"))?;
        for (k, v) in obj {
            let num = v.as_f64().ok_or_else(|| {
                RigError::msg(format!("rig proportion {k:?} must be a number (got {v})"))
            })?;
            props.set_field(k, num)?;
        }
    }
    props.validate()?;
    Ok(props)
}

macro_rules! feature_enum {
    ($name:ident { $($variant:ident => $str:literal),+ $(,)? }) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
        pub enum $name {
            $(
                #[serde(rename = $str)]
                $variant,
            )+
        }

        impl $name {
            pub const ALL_STRS: &'static [&'static str] = &[$($str),+];

            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $str,)+
                }
            }

            pub fn parse_str(s: &str) -> Option<Self> {
                match s {
                    $($str => Some(Self::$variant),)+
                    _ => None,
                }
            }
        }
    };
}

feature_enum!(Shading {
    Smooth => "smooth",
    Faceted => "faceted",
    SoftPlanar => "soft_planar",
});

feature_enum!(TorsoGarment {
    BareAthletic => "bare_athletic",
    Shirt => "shirt",
    Doublet => "doublet",
    Vest => "vest",
    Smock => "smock",
    Coat => "coat",
});

feature_enum!(HemStyle {
    Tucked => "tucked",
    Short => "short",
    BeltedSkirt => "belted_skirt",
    SplitCoat => "split_coat",
    AsymSash => "asym_sash",
});

feature_enum!(CollarStyle {
    None => "none",
    Crew => "crew",
    VNeck => "v_neck",
    HighCollar => "high_collar",
    ScarfWrap => "scarf_wrap",
    HoodDown => "hood_down",
    ShoulderCape => "shoulder_cape",
    ShoulderWrap => "shoulder_wrap",
});

feature_enum!(SleeveStyle {
    Bare => "bare",
    Short => "short",
    Rolled => "rolled",
    Full => "full",
    Fitted => "fitted",
    LayeredCuff => "layered_cuff",
});

feature_enum!(BootStyle {
    Bare => "bare",
    LowShoe => "low_shoe",
    AnkleBoot => "ankle_boot",
    TallBoot => "tall_boot",
    WrappedPuttee => "wrapped_puttee",
    HeavyCuffed => "heavy_cuffed",
});

feature_enum!(HeadStyle {
    SculptedClean => "sculpted_clean",
    ShortHair => "short_hair",
    SweptHair => "swept_hair",
    Hooded => "hooded",
    BroadJaw => "broad_jaw",
    BandanaBrow => "bandana_brow",
});

feature_enum!(BeltStyle {
    None => "none",
    Rope => "rope",
    WideLeather => "wide_leather",
    DoubleStrap => "double_strap",
    Sash => "sash",
    Baldric => "baldric",
});

feature_enum!(HideableRegion {
    Head => "head",
    Torso => "torso",
    Arms => "arms",
    Legs => "legs",
    Feet => "feet",
});

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RigFeatures {
    pub shading: Shading,
    pub torso_garment: TorsoGarment,
    pub hem_style: HemStyle,
    pub collar_style: CollarStyle,
    pub sleeve_style: SleeveStyle,
    pub boot_style: BootStyle,
    pub head_style: HeadStyle,
    pub belt_style: BeltStyle,
    pub chest_scale: f64,
    pub waist_scale: f64,
    pub hip_scale: f64,
    pub head_scale: f64,
    pub jaw_width: f64,
    pub hide_regions: Vec<HideableRegion>,
}

impl Default for RigFeatures {
    fn default() -> Self {
        Self {
            shading: Shading::Smooth,
            torso_garment: TorsoGarment::Shirt,
            hem_style: HemStyle::Short,
            collar_style: CollarStyle::Crew,
            sleeve_style: SleeveStyle::Full,
            boot_style: BootStyle::AnkleBoot,
            head_style: HeadStyle::ShortHair,
            belt_style: BeltStyle::WideLeather,
            chest_scale: 1.0,
            waist_scale: 1.0,
            hip_scale: 1.0,
            head_scale: 1.0,
            jaw_width: 1.0,
            hide_regions: Vec::new(),
        }
    }
}

pub const FEATURE_KEYS: [&str; 14] = [
    "belt_style",
    "boot_style",
    "chest_scale",
    "collar_style",
    "head_scale",
    "head_style",
    "hem_style",
    "hide_regions",
    "hip_scale",
    "jaw_width",
    "shading",
    "sleeve_style",
    "torso_garment",
    "waist_scale",
];

impl RigFeatures {
    pub fn validate(&self) -> Result<(), RigError> {
        let scales = [
            ("chest_scale", self.chest_scale),
            ("waist_scale", self.waist_scale),
            ("hip_scale", self.hip_scale),
            ("head_scale", self.head_scale),
            ("jaw_width", self.jaw_width),
        ];
        for (k, v) in scales {
            if !v.is_finite() || !(0.5..=1.8).contains(&v) {
                return Err(RigError::msg(format!(
                    "rig feature {k:?} must be in [0.5, 1.8] (got {v})"
                )));
            }
        }
        Ok(())
    }
}

fn parse_enum_feature<T>(
    key: &str,
    v: &Value,
    parse: fn(&str) -> Option<T>,
    allowed: &[&str],
) -> Result<T, RigError> {
    let s = v
        .as_str()
        .ok_or_else(|| RigError::msg(format!("rig feature {key:?} must be a string (got {v})")))?;
    parse(s).ok_or_else(|| RigError::msg(format!("rig feature {key:?}={s:?} not in {allowed:?}")))
}

fn parse_scale_feature(key: &str, v: &Value) -> Result<f64, RigError> {
    let fv = v
        .as_f64()
        .ok_or_else(|| RigError::msg(format!("rig feature {key:?} must be a number (got {v})")))?;
    if !fv.is_finite() || !(0.5..=1.8).contains(&fv) {
        return Err(RigError::msg(format!(
            "rig feature {key:?} must be in [0.5, 1.8] (got {fv})"
        )));
    }
    Ok(fv)
}

pub fn validate_features(raw: Option<&Value>) -> Result<RigFeatures, RigError> {
    let mut feats = RigFeatures::default();
    let Some(val) = raw else {
        return Ok(feats);
    };
    if val.is_null() {
        return Ok(feats);
    }
    let obj = val
        .as_object()
        .ok_or_else(|| RigError::msg("rig 'features' must be a JSON object"))?;
    for (k, v) in obj {
        match k.as_str() {
            "shading" => {
                feats.shading = parse_enum_feature(k, v, Shading::parse_str, Shading::ALL_STRS)?;
            }
            "torso_garment" => {
                feats.torso_garment =
                    parse_enum_feature(k, v, TorsoGarment::parse_str, TorsoGarment::ALL_STRS)?;
            }
            "hem_style" => {
                feats.hem_style =
                    parse_enum_feature(k, v, HemStyle::parse_str, HemStyle::ALL_STRS)?;
            }
            "collar_style" => {
                feats.collar_style =
                    parse_enum_feature(k, v, CollarStyle::parse_str, CollarStyle::ALL_STRS)?;
            }
            "sleeve_style" => {
                feats.sleeve_style =
                    parse_enum_feature(k, v, SleeveStyle::parse_str, SleeveStyle::ALL_STRS)?;
            }
            "boot_style" => {
                feats.boot_style =
                    parse_enum_feature(k, v, BootStyle::parse_str, BootStyle::ALL_STRS)?;
            }
            "head_style" => {
                feats.head_style =
                    parse_enum_feature(k, v, HeadStyle::parse_str, HeadStyle::ALL_STRS)?;
            }
            "belt_style" => {
                feats.belt_style =
                    parse_enum_feature(k, v, BeltStyle::parse_str, BeltStyle::ALL_STRS)?;
            }
            "chest_scale" => feats.chest_scale = parse_scale_feature(k, v)?,
            "waist_scale" => feats.waist_scale = parse_scale_feature(k, v)?,
            "hip_scale" => feats.hip_scale = parse_scale_feature(k, v)?,
            "head_scale" => feats.head_scale = parse_scale_feature(k, v)?,
            "jaw_width" => feats.jaw_width = parse_scale_feature(k, v)?,
            "hide_regions" => {
                let arr = v.as_array().ok_or_else(|| {
                    RigError::msg("rig feature 'hide_regions' must be a list of region names")
                })?;
                let mut cleaned = Vec::with_capacity(arr.len());
                let mut bad = Vec::new();
                for item in arr {
                    let s = item.as_str().ok_or_else(|| {
                        RigError::msg("rig feature 'hide_regions' entries must be strings")
                    })?;
                    if let Some(reg) = HideableRegion::parse_str(s) {
                        cleaned.push(reg);
                    } else {
                        bad.push(s);
                    }
                }
                if !bad.is_empty() {
                    return Err(RigError::msg(format!(
                        "rig feature 'hide_regions' has unknown region(s) {bad:?}; allowed: {HIDEABLE_REGIONS:?}"
                    )));
                }
                feats.hide_regions = cleaned;
            }
            _ => {
                return Err(RigError::msg(format!(
                    "unknown rig feature {k:?}; known: {FEATURE_KEYS:?}"
                )));
            }
        }
    }
    feats.validate()?;
    Ok(feats)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClothChainPreset {
    pub name: &'static str,
    pub parent: &'static str,
    pub segments: usize,
    pub offset: [f64; 3],
    pub step: [f64; 3],
}

impl ClothChainPreset {
    pub fn to_chain(self) -> ClothChain {
        ClothChain {
            name: self.name.to_string(),
            parent: self.parent.to_string(),
            segments: self.segments,
            offset: self.offset,
            step: self.step,
        }
    }
}

pub const CLOTH_CHAIN_PRESETS: [ClothChainPreset; 4] = [
    ClothChainPreset {
        name: "cape",
        parent: "spine_03",
        segments: 3,
        offset: [0.0, 0.14, 0.06],
        step: [0.0, 0.04, -0.26],
    },
    ClothChainPreset {
        name: "skirt_f",
        parent: "pelvis",
        segments: 2,
        offset: [0.0, -0.13, -0.04],
        step: [0.0, -0.02, -0.20],
    },
    ClothChainPreset {
        name: "skirt_b",
        parent: "pelvis",
        segments: 2,
        offset: [0.0, 0.13, -0.04],
        step: [0.0, 0.02, -0.20],
    },
    ClothChainPreset {
        name: "hair",
        parent: "head",
        segments: 2,
        offset: [0.0, 0.10, 0.04],
        step: [0.0, 0.03, -0.14],
    },
];

pub fn cloth_chain_preset(name: &str) -> Option<&'static ClothChainPreset> {
    CLOTH_CHAIN_PRESETS.iter().find(|p| p.name == name)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClothChain {
    pub name: String,
    pub parent: String,
    pub segments: usize,
    pub offset: [f64; 3],
    pub step: [f64; 3],
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct RigExtensions {
    pub forearm_twist: bool,
    pub cloth_chains: Vec<ClothChain>,
}

impl RigExtensions {
    pub fn validate(&self) -> Result<(), RigError> {
        for (idx, ch) in self.cloth_chains.iter().enumerate() {
            let cname = ch.name.trim();
            if cname.is_empty() {
                return Err(RigError::msg(format!(
                    "cloth_chains[{idx}]: missing non-empty 'name'"
                )));
            }
            let parent = ch.parent.trim();
            if !BONE_NAMES.contains(&parent) {
                return Err(RigError::msg(format!(
                    "cloth_chains[{idx}]: unknown parent bone {parent:?}"
                )));
            }
            if !(1..=8).contains(&ch.segments) {
                return Err(RigError::msg(format!(
                    "cloth_chains[{idx}]: segments must be in [1, 8] (got {})",
                    ch.segments
                )));
            }
            for (label, vec) in [("offset", ch.offset), ("step", ch.step)] {
                if vec.iter().any(|c| !c.is_finite()) {
                    return Err(RigError::msg(format!(
                        "cloth_chains[{idx}]: {label} coordinates must be finite"
                    )));
                }
            }
        }
        Ok(())
    }
}

pub(crate) fn parse_int_value(v: &Value, context: &str) -> Result<i64, RigError> {
    if let Some(i) = v.as_i64() {
        return Ok(i);
    }
    if let Some(f) = v.as_f64()
        && f.is_finite()
        && f.fract() == 0.0
        && f >= (i64::MIN as f64)
        && f <= (i64::MAX as f64)
    {
        return Ok(f as i64);
    }
    Err(RigError::msg(format!(
        "{context} must be an integer (got {v})"
    )))
}

fn parse_vec3_field(v: &Value, context: &str) -> Result<[f64; 3], RigError> {
    let arr = v
        .as_array()
        .ok_or_else(|| RigError::msg(format!("{context} must be a 3-number array (got {v})")))?;
    if arr.len() != 3 {
        return Err(RigError::msg(format!(
            "{context} must have 3 numbers (got {})",
            arr.len()
        )));
    }
    let mut out = [0.0; 3];
    for (i, item) in arr.iter().enumerate() {
        let num = item.as_f64().ok_or_else(|| {
            RigError::msg(format!("{context}[{i}] must be a number (got {item})"))
        })?;
        if !num.is_finite() {
            return Err(RigError::msg(format!("{context}[{i}] must be finite")));
        }
        out[i] = num;
    }
    Ok(out)
}

pub fn validate_extensions(raw: Option<&Value>) -> Result<RigExtensions, RigError> {
    let Some(val) = raw else {
        return Ok(RigExtensions::default());
    };
    if val.is_null() {
        return Ok(RigExtensions::default());
    }
    let obj = val
        .as_object()
        .ok_or_else(|| RigError::msg("rig 'extensions' must be a JSON object"))?;
    let bad: Vec<&str> = obj
        .keys()
        .map(String::as_str)
        .filter(|&k| k != "forearm_twist" && k != "cloth_chains")
        .collect();
    if !bad.is_empty() {
        return Err(RigError::msg(format!(
            "unknown rig extension key(s) {bad:?}; allowed: [\"cloth_chains\", \"forearm_twist\"]"
        )));
    }

    let forearm_twist = match obj.get("forearm_twist") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(other) => {
            return Err(RigError::msg(format!(
                "rig extension 'forearm_twist' must be a boolean (got {other})"
            )));
        }
    };

    let mut chains = Vec::new();
    if let Some(cc_val) = obj.get("cloth_chains")
        && !cc_val.is_null()
    {
        let arr = cc_val
            .as_array()
            .ok_or_else(|| RigError::msg("rig extension 'cloth_chains' must be an array"))?;
        for (idx, ch) in arr.iter().enumerate() {
            if let Some(preset_name) = ch.as_str() {
                let preset = cloth_chain_preset(preset_name).ok_or_else(|| {
                    let mut allowed: Vec<&str> =
                        CLOTH_CHAIN_PRESETS.iter().map(|p| p.name).collect();
                    allowed.sort_unstable();
                    RigError::msg(format!(
                        "unknown cloth chain preset {preset_name:?}; allowed: {allowed:?}"
                    ))
                })?;
                chains.push(preset.to_chain());
            } else if let Some(ch_obj) = ch.as_object() {
                let bad_ch: Vec<&str> = ch_obj
                    .keys()
                    .map(String::as_str)
                    .filter(|k| !matches!(*k, "name" | "parent" | "segments" | "offset" | "step"))
                    .collect();
                if !bad_ch.is_empty() {
                    return Err(RigError::msg(format!(
                        "cloth_chains[{idx}]: unknown key(s) {bad_ch:?}; allowed: [\"name\", \"offset\", \"parent\", \"segments\", \"step\"]"
                    )));
                }
                let cname = ch_obj
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or("")
                    .to_string();
                if cname.is_empty() {
                    return Err(RigError::msg(format!(
                        "cloth_chains[{idx}]: missing non-empty 'name'"
                    )));
                }
                let parent = match ch_obj.get("parent") {
                    None | Some(Value::Null) => "spine_03".to_string(),
                    Some(v) => v
                        .as_str()
                        .map(str::trim)
                        .ok_or_else(|| {
                            RigError::msg(format!("cloth_chains[{idx}]: 'parent' must be a string"))
                        })?
                        .to_string(),
                };
                if !BONE_NAMES.contains(&parent.as_str()) {
                    return Err(RigError::msg(format!(
                        "cloth_chains[{idx}]: unknown parent bone {parent:?}"
                    )));
                }
                let segs_i64 = match ch_obj.get("segments") {
                    None | Some(Value::Null) => 3,
                    Some(v) => parse_int_value(v, &format!("cloth_chains[{idx}].segments"))?,
                };
                if !(1..=8).contains(&segs_i64) {
                    return Err(RigError::msg(format!(
                        "cloth_chains[{idx}]: segments must be in [1, 8] (got {segs_i64})"
                    )));
                }
                let offset = match ch_obj.get("offset") {
                    None | Some(Value::Null) => [0.0, 0.12, 0.0],
                    Some(v) => parse_vec3_field(v, &format!("cloth_chains[{idx}].offset"))?,
                };
                let step = match ch_obj.get("step") {
                    None | Some(Value::Null) => [0.0, 0.03, -0.20],
                    Some(v) => parse_vec3_field(v, &format!("cloth_chains[{idx}].step"))?,
                };
                chains.push(ClothChain {
                    name: cname,
                    parent,
                    segments: segs_i64 as usize,
                    offset,
                    step,
                });
            } else {
                return Err(RigError::msg(format!(
                    "cloth_chains[{idx}]: must be a preset name or JSON object"
                )));
            }
        }
    }

    let ext = RigExtensions {
        forearm_twist,
        cloth_chains: chains,
    };
    ext.validate()?;
    Ok(ext)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RigSpec {
    pub name: String,
    pub proportions: Proportions,
    pub features: RigFeatures,
    pub extensions: RigExtensions,
    pub materials: BTreeMap<String, [f64; 3]>,
    pub body_style: String,
    pub render_size: usize,
}

impl Default for RigSpec {
    fn default() -> Self {
        Self {
            name: "humanoid_rig".to_string(),
            proportions: Proportions::default(),
            features: RigFeatures::default(),
            extensions: RigExtensions::default(),
            materials: BTreeMap::new(),
            body_style: "heroic".to_string(),
            render_size: 512,
        }
    }
}

pub const RIG_SPEC_KEYS: [&str; 7] = [
    "body_style",
    "extensions",
    "features",
    "materials",
    "name",
    "proportions",
    "render_size",
];

pub fn validate_rig_spec(raw: &Value) -> Result<RigSpec, RigError> {
    let obj = raw
        .as_object()
        .ok_or_else(|| RigError::msg("rig spec must be a JSON object"))?;
    let mut bad: Vec<&str> = obj
        .keys()
        .map(String::as_str)
        .filter(|k| !RIG_SPEC_KEYS.contains(k))
        .collect();
    bad.sort_unstable();
    if !bad.is_empty() {
        return Err(RigError::msg(format!(
            "unknown rig spec key(s) {bad:?}; allowed: {RIG_SPEC_KEYS:?}"
        )));
    }

    let name = match obj.get("name") {
        None | Some(Value::Null) => "humanoid_rig".to_string(),
        Some(v) => {
            let s = v
                .as_str()
                .map(str::trim)
                .ok_or_else(|| RigError::msg("rig 'name' must be a string"))?;
            if s.is_empty() {
                return Err(RigError::msg("rig 'name' must be non-empty"));
            }
            s.to_string()
        }
    };

    let proportions = validate_proportions(obj.get("proportions"))?;
    let features = validate_features(obj.get("features"))?;
    let extensions = validate_extensions(obj.get("extensions"))?;

    let mut materials = BTreeMap::new();
    if let Some(mval) = obj.get("materials")
        && !mval.is_null()
    {
        let mobj = mval
            .as_object()
            .ok_or_else(|| RigError::msg("rig 'materials' must be a JSON object"))?;
        for (slot, rgb_val) in mobj {
            let rgb = parse_vec3_field(rgb_val, &format!("materials.{slot}"))?;
            materials.insert(slot.clone(), rgb);
        }
    }

    let body_style = match obj.get("body_style") {
        None | Some(Value::Null) => "heroic".to_string(),
        Some(v) => v
            .as_str()
            .ok_or_else(|| RigError::msg("rig 'body_style' must be a string"))?
            .to_string(),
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
            sz as usize
        }
    };

    Ok(RigSpec {
        name,
        proportions,
        features,
        extensions,
        materials,
        body_style,
        render_size,
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JointDef {
    pub head: [f64; 3],
    pub tail: [f64; 3],
    pub parent: Option<String>,
    pub connected: bool,
    pub deform: bool,
}

#[inline]
fn round5_pt(p: [f64; 3]) -> [f64; 3] {
    [
        round_half_even_5(p[0]),
        round_half_even_5(p[1]),
        round_half_even_5(p[2]),
    ]
}

#[inline]
fn round_half_even_4(c: f64) -> f64 {
    if !c.is_finite() {
        return c;
    }
    let s = format!("{c:.4}");
    let v: f64 = s.parse().unwrap_or(0.0);
    if v == 0.0 { 0.0 } else { v }
}

fn make_joint(
    head: [f64; 3],
    tail: [f64; 3],
    parent: Option<&str>,
    connected: bool,
    deform: bool,
) -> JointDef {
    JointDef {
        head: round5_pt(head),
        tail: round5_pt(tail),
        parent: parent.map(str::to_string),
        connected,
        deform,
    }
}

pub fn compute_joints(
    props: &Proportions,
    extensions: Option<&RigExtensions>,
) -> Result<BTreeMap<String, JointDef>, RigError> {
    props.validate()?;
    let default_ext = RigExtensions::default();
    let ext = extensions.unwrap_or(&default_ext);
    ext.validate()?;

    let h = props.height;
    let hip_z = props.hip_height;
    let sh_z = props.shoulder_height;
    let foot_z = props.foot_height;
    let head_h = props.head_height;

    let neck_base_z = sh_z + 0.04;
    let mut neck_top_z = h - head_h;
    if neck_top_z <= neck_base_z + 0.03 {
        neck_top_z = neck_base_z + 0.05;
    }

    let spine_span = neck_base_z - (hip_z + 0.05);
    let s1_z = hip_z + 0.05;
    let s2_z = s1_z + spine_span * 0.34;
    let s3_z = s1_z + spine_span * 0.68;

    let sh_x = props.shoulder_width * 0.5;
    let hip_x = props.hip_width * 0.5;
    let leg_span = hip_z - foot_z;
    let knee_z = hip_z - leg_span * props.thigh_ratio;
    let ankle_z = foot_z;
    let ball_y = -props.foot_length * 0.52;
    let toe_y = -props.foot_length * 0.82;

    let a_rad = props.a_pose_deg.to_radians();
    let (sa, ca) = a_rad.sin_cos();
    let ua = props.upper_arm;
    let la = props.lower_arm;
    let hl = props.hand_len;

    let mut bones: BTreeMap<String, JointDef> = BTreeMap::new();
    bones.insert(
        "root".into(),
        make_joint([0.0, 0.0, 0.0], [0.0, -0.20, 0.0], None, false, false),
    );
    bones.insert(
        "pelvis".into(),
        make_joint(
            [0.0, 0.0, hip_z],
            [0.0, 0.0, s1_z],
            Some("root"),
            false,
            true,
        ),
    );
    bones.insert(
        "spine_01".into(),
        make_joint(
            [0.0, 0.0, s1_z],
            [0.0, 0.0, s2_z],
            Some("pelvis"),
            true,
            true,
        ),
    );
    bones.insert(
        "spine_02".into(),
        make_joint(
            [0.0, 0.0, s2_z],
            [0.0, 0.0, s3_z],
            Some("spine_01"),
            true,
            true,
        ),
    );
    bones.insert(
        "spine_03".into(),
        make_joint(
            [0.0, 0.0, s3_z],
            [0.0, 0.0, neck_base_z],
            Some("spine_02"),
            true,
            true,
        ),
    );
    bones.insert(
        "neck".into(),
        make_joint(
            [0.0, 0.0, neck_base_z],
            [0.0, 0.0, neck_top_z],
            Some("spine_03"),
            true,
            true,
        ),
    );
    bones.insert(
        "head".into(),
        make_joint(
            [0.0, 0.0, neck_top_z],
            [0.0, 0.0, h],
            Some("neck"),
            true,
            true,
        ),
    );

    for (suffix, sign) in [("l", 1.0_f64), ("r", -1.0_f64)] {
        let clav_h = [sign * 0.04, 0.0, sh_z - 0.01];
        let sh_pt = [sign * sh_x, 0.0, sh_z];
        let elb_pt = [sign * (sh_x + ua * ca), 0.015, sh_z - ua * sa];
        let wrist_pt = [sign * (sh_x + (ua + la) * ca), -0.01, sh_z - (ua + la) * sa];
        let hand_tip = [
            sign * (sh_x + (ua + la + hl) * ca),
            -0.015,
            sh_z - (ua + la + hl) * sa,
        ];

        let clav_name = format!("clavicle_{suffix}");
        let upper_name = format!("upper_arm_{suffix}");
        let lower_name = format!("lower_arm_{suffix}");
        let hand_name = format!("hand_{suffix}");

        bones.insert(
            clav_name.clone(),
            make_joint(clav_h, sh_pt, Some("spine_03"), false, true),
        );
        bones.insert(
            upper_name.clone(),
            make_joint(sh_pt, elb_pt, Some(&clav_name), true, true),
        );
        bones.insert(
            lower_name.clone(),
            make_joint(elb_pt, wrist_pt, Some(&upper_name), true, true),
        );
        bones.insert(
            hand_name,
            make_joint(wrist_pt, hand_tip, Some(&lower_name), true, true),
        );

        let hip_pt = [sign * hip_x, 0.0, hip_z - 0.02];
        let knee_pt = [sign * (hip_x * 0.96), -0.02, knee_z];
        let ankle_pt = [sign * (hip_x * 0.92), 0.01, ankle_z];
        let ball_pt = [sign * (hip_x * 0.92), ball_y, 0.02];
        let toe_pt = [sign * (hip_x * 0.92), toe_y, 0.02];

        let thigh_name = format!("thigh_{suffix}");
        let shin_name = format!("shin_{suffix}");
        let foot_name = format!("foot_{suffix}");
        let toe_name = format!("toe_{suffix}");

        bones.insert(
            thigh_name.clone(),
            make_joint(hip_pt, knee_pt, Some("pelvis"), false, true),
        );
        bones.insert(
            shin_name.clone(),
            make_joint(knee_pt, ankle_pt, Some(&thigh_name), true, true),
        );
        bones.insert(
            foot_name.clone(),
            make_joint(ankle_pt, ball_pt, Some(&shin_name), true, true),
        );
        bones.insert(
            toe_name,
            make_joint(ball_pt, toe_pt, Some(&foot_name), true, true),
        );
    }

    for suffix in ["r", "l"] {
        let hand_name = format!("hand_{suffix}");
        let (wh, wt) = {
            let hj = &bones[&hand_name];
            (hj.head, hj.tail)
        };
        let palm = [
            (wh[0] + wt[0]) * 0.5,
            (wh[1] + wt[1]) * 0.5,
            (wh[2] + wt[2]) * 0.5,
        ];
        bones.insert(
            format!("socket_hand_{suffix}"),
            make_joint(
                palm,
                [palm[0], palm[1] - 0.14, palm[2]],
                Some(&hand_name),
                false,
                false,
            ),
        );
    }

    let (fa_h, fa_t) = {
        let fa = &bones["lower_arm_l"];
        (fa.head, fa.tail)
    };
    let fa_mid = [
        (fa_h[0] + fa_t[0]) * 0.5,
        (fa_h[1] + fa_t[1]) * 0.5,
        (fa_h[2] + fa_t[2]) * 0.5,
    ];
    bones.insert(
        "socket_forearm_l".into(),
        make_joint(
            [fa_mid[0], fa_mid[1] - 0.05, fa_mid[2]],
            [fa_mid[0], fa_mid[1] - 0.18, fa_mid[2]],
            Some("lower_arm_l"),
            false,
            false,
        ),
    );

    let td = props.torso_depth * 0.5;
    let tw = props.torso_width * 0.5;
    bones.insert(
        "socket_back".into(),
        make_joint(
            [0.0, td + 0.03, s3_z + 0.06],
            [0.0, td + 0.03, s3_z + 0.22],
            Some("spine_03"),
            false,
            false,
        ),
    );
    bones.insert(
        "socket_hip_l".into(),
        make_joint(
            [tw * 0.65, 0.02, hip_z - 0.02],
            [tw * 0.65, -0.14, hip_z - 0.08],
            Some("pelvis"),
            false,
            false,
        ),
    );
    bones.insert(
        "socket_hip_r".into(),
        make_joint(
            [-tw * 0.65, 0.02, hip_z - 0.02],
            [-tw * 0.65, -0.14, hip_z - 0.08],
            Some("pelvis"),
            false,
            false,
        ),
    );

    if ext.forearm_twist {
        for suffix in ["l", "r"] {
            let lower_name = format!("lower_arm_{suffix}");
            let (lh, lt) = {
                let l = &bones[&lower_name];
                (l.head, l.tail)
            };
            let mid = [
                (lh[0] + lt[0]) * 0.5,
                (lh[1] + lt[1]) * 0.5,
                (lh[2] + lt[2]) * 0.5,
            ];
            bones.insert(
                format!("forearm_twist_{suffix}"),
                make_joint(mid, lt, Some(&lower_name), false, true),
            );
        }
    }

    for ch in &ext.cloth_chains {
        let p_head = bones[&ch.parent].head;
        let mut cur = [
            p_head[0] + ch.offset[0],
            p_head[1] + ch.offset[1],
            p_head[2] + ch.offset[2],
        ];
        let mut prev_parent = ch.parent.clone();
        for i in 1..=ch.segments {
            let nxt = [
                cur[0] + ch.step[0],
                cur[1] + ch.step[1],
                cur[2] + ch.step[2],
            ];
            let bname = format!("{}_{:02}", ch.name, i);
            bones.insert(
                bname.clone(),
                make_joint(cur, nxt, Some(&prev_parent), i > 1, true),
            );
            prev_parent = bname;
            cur = nxt;
        }
    }

    Ok(bones)
}

/// Deterministic 16-hex compatibility hash of bone hierarchy and rest-pose coordinates,
/// matching `foundry/rig/humanoid.py:skeleton_fingerprint`.
pub fn skeleton_fingerprint(joints: &BTreeMap<String, JointDef>) -> String {
    let mut buf = String::with_capacity(joints.len() * 80 + 16);
    buf.push('[');
    for (i, (name, j)) in joints.iter().enumerate() {
        if i > 0 {
            buf.push(',');
        }
        buf.push('[');
        buf.push_str(&serde_json::to_string(name).expect("String serialization cannot fail"));
        buf.push(',');
        match &j.parent {
            Some(p) => {
                buf.push_str(&serde_json::to_string(p).expect("String serialization cannot fail"));
            }
            None => buf.push_str("null"),
        }
        buf.push(',');
        buf.push_str(if j.deform { "true" } else { "false" });
        buf.push_str(",[");
        for (k, &c) in j.head.iter().enumerate() {
            if k > 0 {
                buf.push(',');
            }
            buf.push_str(&format_py_float(round_half_even_4(c)));
        }
        buf.push_str("],[");
        for (k, &c) in j.tail.iter().enumerate() {
            if k > 0 {
                buf.push(',');
            }
            buf.push_str(&format_py_float(round_half_even_4(c)));
        }
        buf.push_str("]]");
    }
    buf.push(']');

    let digest = Sha256::digest(buf.as_bytes());
    let mut hex = String::with_capacity(16);
    for b in &digest[..8] {
        let _ = write!(hex, "{b:02x}");
    }
    hex
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use serde_json::json;

    use super::*;

    #[test]
    fn constants_match_python_counts_and_masks() {
        assert_eq!(SOCKET_BONES.len(), 6);
        assert_eq!(BONE_NAMES.len(), 29);
        assert_eq!(BONE_MASKS.len(), 6);
        assert_eq!(CLOTH_CHAIN_PRESETS.len(), 4);

        let all_bones: BTreeSet<&str> = BONE_NAMES.iter().copied().collect();
        assert_eq!(all_bones.len(), 29);
        for sock in SOCKET_BONES {
            assert!(all_bones.contains(sock), "missing socket {sock}");
        }
        for &(mask_name, mask_bones) in &BONE_MASKS {
            for &b in mask_bones {
                assert!(
                    all_bones.contains(b),
                    "mask {mask_name} references unknown bone {b}"
                );
            }
        }
    }

    #[test]
    fn default_and_hero_skeleton_fingerprints_match_python() {
        let default_props = Proportions::default();
        let default_joints = compute_joints(&default_props, None).unwrap();
        assert_eq!(default_joints.len(), 29);
        assert_eq!(skeleton_fingerprint(&default_joints), "fac9667db060f5ba");

        let hero_raw = json!({
            "name": "hero_base",
            "proportions": {
                "height": 1.85,
                "hip_height": 0.96,
                "shoulder_height": 1.50,
                "shoulder_width": 0.46,
                "hip_width": 0.22,
                "a_pose_deg": 42.0
            },
            "features": {
                "shading": "smooth",
                "torso_garment": "doublet",
                "hem_style": "short",
                "collar_style": "high_collar",
                "sleeve_style": "fitted",
                "boot_style": "ankle_boot",
                "head_style": "sculpted_clean",
                "belt_style": "wide_leather"
            },
            "materials": {
                "tunic": [0.18, 0.20, 0.24],
                "trousers": [0.14, 0.14, 0.16],
                "leather": [0.22, 0.14, 0.08],
                "accent": [0.55, 0.45, 0.25]
            }
        });
        let spec = validate_rig_spec(&hero_raw).unwrap();
        assert_eq!(spec.name, "hero_base");
        let hero_joints = compute_joints(&spec.proportions, Some(&spec.extensions)).unwrap();
        assert_eq!(skeleton_fingerprint(&hero_joints), "3886c01f72319181");
        assert_eq!(hero_joints["root"].parent, None);
        assert!(!hero_joints["root"].deform);
        assert_eq!(hero_joints["pelvis"].head, [0.0, 0.0, 0.96]);
        assert_eq!(hero_joints["head"].tail, [0.0, 0.0, 1.85]);
        assert_eq!(hero_joints["upper_arm_l"].tail, [0.46037, 0.015, 1.29257]);
        assert_eq!(hero_joints["hand_r"].head, [-0.66846, -0.01, 1.10521]);
        assert_eq!(hero_joints["socket_back"].head, [0.0, 0.15, 1.4304]);
    }

    #[test]
    fn proportions_validation_errors_and_symmetry() {
        let props =
            validate_proportions(Some(&json!({"height": 1.86, "shoulder_width": 0.46}))).unwrap();
        let joints = compute_joints(&props, None).unwrap();
        for sock in SOCKET_BONES {
            assert!(!joints[sock].deform);
        }
        assert!((joints["upper_arm_l"].head[0] + joints["upper_arm_r"].head[0]).abs() < 1e-12);
        assert!((joints["thigh_l"].head[0] + joints["thigh_r"].head[0]).abs() < 1e-12);
        assert!((joints["head"].tail[2] - 1.86).abs() < 1e-12);

        let err = validate_proportions(Some(&json!({"wingspan": 2.0}))).unwrap_err();
        assert!(err.to_string().contains("unknown rig proportion"));

        let err = validate_proportions(Some(&json!({"hip_height": 1.6, "shoulder_height": 1.4})))
            .unwrap_err();
        assert!(err.to_string().contains("foot_height < hip_height"));

        let err = validate_proportions(Some(&json!({"a_pose_deg": 75.0}))).unwrap_err();
        assert!(err.to_string().contains("a_pose_deg must be in [0, 60]"));

        let err = validate_proportions(Some(&json!({"thigh_ratio": 0.2}))).unwrap_err();
        assert!(
            err.to_string()
                .contains("thigh_ratio must be in [0.35, 0.65]")
        );

        let err = validate_proportions(Some(&json!({"height": -1.0}))).unwrap_err();
        assert!(err.to_string().contains("must be positive"));

        let err = validate_proportions(Some(
            &json!({"shoulder_height": 1.80, "head_height": 0.30, "height": 1.82}),
        ))
        .unwrap_err();
        assert!(err.to_string().contains("exceeds total height"));
    }

    #[test]
    fn features_validation_and_error_cases() {
        let feats = validate_features(Some(&json!({
            "shading": "faceted",
            "head_style": "hooded",
            "collar_style": "v_neck",
            "chest_scale": 1.15,
            "hide_regions": ["head", "feet"]
        })))
        .unwrap();
        assert_eq!(feats.shading, Shading::Faceted);
        assert_eq!(feats.head_style, HeadStyle::Hooded);
        assert_eq!(feats.collar_style, CollarStyle::VNeck);
        assert!((feats.chest_scale - 1.15).abs() < 1e-12);
        assert_eq!(
            feats.hide_regions,
            vec![HideableRegion::Head, HideableRegion::Feet]
        );

        let err = validate_features(Some(&json!({"cape_magic": true}))).unwrap_err();
        assert!(err.to_string().contains("unknown rig feature"));

        let err = validate_features(Some(&json!({"shading": "cel_neon"}))).unwrap_err();
        assert!(err.to_string().contains("not in"));

        let err = validate_features(Some(&json!({"chest_scale": 2.5}))).unwrap_err();
        assert!(err.to_string().contains("[0.5, 1.8]"));

        let err = validate_features(Some(&json!({"hide_regions": ["wings"]}))).unwrap_err();
        assert!(err.to_string().contains("unknown region(s)"));
    }

    #[test]
    fn extensions_forearm_twist_and_cloth_chains_parity() {
        let props = Proportions::default();
        let ext = validate_extensions(Some(&json!({
            "forearm_twist": true,
            "cloth_chains": ["cape", "hair"]
        })))
        .unwrap();
        let joints = compute_joints(&props, Some(&ext)).unwrap();
        assert_eq!(skeleton_fingerprint(&joints), "600e9ecb9bf68075");

        for b in BONE_NAMES {
            assert!(joints.contains_key(b), "missing core bone {b}");
        }
        assert_eq!(
            joints["forearm_twist_l"].parent.as_deref(),
            Some("lower_arm_l")
        );
        assert_eq!(
            joints["forearm_twist_r"].parent.as_deref(),
            Some("lower_arm_r")
        );
        assert_eq!(joints["cape_01"].parent.as_deref(), Some("spine_03"));
        assert!(!joints["cape_01"].connected);
        assert_eq!(joints["cape_03"].parent.as_deref(), Some("cape_02"));
        assert!(joints["cape_03"].connected);
        assert_eq!(joints["hair_02"].parent.as_deref(), Some("hair_01"));

        // Custom cloth chain
        let custom_ext = validate_extensions(Some(&json!({
            "cloth_chains": [{
                "name": "tabard",
                "parent": "pelvis",
                "segments": 4,
                "offset": [0.0, -0.15, 0.0],
                "step": [0.0, 0.0, -0.12]
            }]
        })))
        .unwrap();
        let cjoints = compute_joints(&props, Some(&custom_ext)).unwrap();
        assert!(cjoints.contains_key("tabard_04"));
        assert_eq!(cjoints["tabard_01"].parent.as_deref(), Some("pelvis"));

        // Invalid extension cases
        let err = validate_extensions(Some(&json!({"cloth_chains": ["wings_magic"]}))).unwrap_err();
        assert!(err.to_string().contains("unknown cloth chain preset"));

        let err = validate_extensions(Some(&json!({"bogus": true}))).unwrap_err();
        assert!(err.to_string().contains("unknown rig extension key(s)"));

        let err = validate_extensions(Some(&json!({
            "cloth_chains": [{"name": "x", "parent": "pelvis", "segments": 12}]
        })))
        .unwrap_err();
        assert!(err.to_string().contains("segments must be in [1, 8]"));

        let err = validate_extensions(Some(&json!({
            "cloth_chains": [{"name": "x", "parent": "nonexistent_bone"}]
        })))
        .unwrap_err();
        assert!(err.to_string().contains("unknown parent bone"));
    }
}
