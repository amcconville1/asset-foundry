//! Procedural & concept-to-3D humanoid rig contracts, joint kinematics,
//! and skeleton archetypes matching `foundry/rig/`.

pub mod archetypes;
pub mod concept;
pub mod humanoid;

pub use archetypes::{
    ARTICULATED_PROP_ARCHETYPE, HUMANOID_ARCHETYPE, QUADRUPED_ARCHETYPE, RIG_ARCHETYPES,
    RigArchetype, WINGED_ARCHETYPE, get_archetype,
};
pub use concept::{
    CONCEPT_SPEC_KEYS, ConceptRigSpec, DEFAULT_MODEL_BLOCKS, DEFAULT_MODEL_WEIGHTS,
    validate_concept_spec,
};
pub use humanoid::{
    BONE_MASKS, BONE_NAMES, BeltStyle, BootStyle, CLOTH_CHAIN_PRESETS, ClothChain,
    ClothChainPreset, CollarStyle, FEATURE_KEYS, HIDEABLE_REGIONS, HeadStyle, HemStyle,
    HideableRegion, JointDef, PROPORTION_KEYS, Proportions, RIG_SPEC_KEYS, RigError, RigExtensions,
    RigFeatures, RigSpec, SOCKET_BONES, Shading, SleeveStyle, TorsoGarment, bone_mask,
    bone_masks_map, cloth_chain_preset, compute_joints, skeleton_fingerprint, validate_extensions,
    validate_features, validate_proportions, validate_rig_spec,
};
