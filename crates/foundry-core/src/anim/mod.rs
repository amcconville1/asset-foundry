//! Layered procedural animation validation, motion expansion,
//! trajectory QA metrics, and glTF compatibility checks matching `foundry/anim/`.

pub mod check;
pub mod expand;
pub mod qa;
pub mod spec;

pub use check::{
    AnimCompatibilityReport, ClipCompatibility, check_anim_compatibility,
    check_anim_compatibility_with_labels, extract_rig_bones,
};
pub use expand::{
    AnimCheckSummary, ClipCheckSummary, check_anim_spec, eval_time_warp, expand_clip, expand_cycle,
    expand_swing, validate_anim_spec,
};
pub use qa::{
    ClipQaReport, ClipQaSamples, FLOOR_PEN_WARN_M, FOOT_SLIDE_WARN_M, LOOP_POS_WARN_M,
    LOOP_ROT_WARN_DEG, POP_STEP_WARN_DEG, PopDetail, evaluate_clip_qa, evaluate_clip_qa_value,
};
pub use spec::{
    ADDITIVE_CLIP_KEYS, AnimError, AnimSpec, ArmorSpec, COMMON_CLIP_KEYS, COMPOSE_CLIP_KEYS,
    COMPOSE_LAYER_KEYS, CYCLE_CLIP_KEYS, ClipKind, EVENT_KEYS, EaseKind, EventSpec, KEYFRAME_KEYS,
    LayerMode, MIXAMO_RETARGET_PRESET, POSE_PRESET_KEYS, POSES_CLIP_KEYS, PropSpec,
    RETARGET_CLIP_KEYS, RETARGET_PRESETS, RIGIFY_RETARGET_PRESET, ResolvedComposeLayer, RootMotion,
    SWING_CLIP_KEYS, TOP_LEVEL_KEYS, UNIVERSAL_RETARGET_PRESET, VALID_EASES, VALID_KINDS,
    VALID_LAYER_MODES, VALID_ROOT_MOTION, ValidatedAnimSpec, clip_keys_for_kind, default_bone_map,
    retarget_preset,
};
