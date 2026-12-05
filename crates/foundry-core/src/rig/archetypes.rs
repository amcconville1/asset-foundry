//! Pluggable rig archetype contracts (humanoid, quadruped, winged, articulated_prop),
//! matching `foundry/rig/archetypes.py`.

use super::humanoid::{BONE_MASKS, BONE_NAMES, RigError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RigArchetype {
    pub name: &'static str,
    pub root_bone: &'static str,
    pub pelvis_bone: &'static str,
    pub bones: &'static [&'static str],
    pub ik_chains: &'static [(&'static str, &'static str, &'static str)],
    pub ground_bones: &'static [&'static str],
    pub masks: &'static [(&'static str, &'static [&'static str])],
}

impl RigArchetype {
    pub fn has_bone(&self, bone: &str) -> bool {
        self.bones.contains(&bone)
    }

    pub fn mask(&self, name: &str) -> Option<&'static [&'static str]> {
        self.masks
            .iter()
            .find(|&&(k, _)| k == name)
            .map(|&(_, bones)| bones)
    }
}

pub const HUMANOID_ARCHETYPE: RigArchetype = RigArchetype {
    name: "humanoid",
    root_bone: "root",
    pelvis_bone: "pelvis",
    bones: &BONE_NAMES,
    ik_chains: &[
        ("upper_arm_r", "lower_arm_r", "hand_r"),
        ("upper_arm_l", "lower_arm_l", "hand_l"),
        ("thigh_r", "shin_r", "foot_r"),
        ("thigh_l", "shin_l", "foot_l"),
    ],
    ground_bones: &["foot_l", "foot_r", "toe_l", "toe_r"],
    masks: &BONE_MASKS,
};

pub const QUADRUPED_ARCHETYPE: RigArchetype = RigArchetype {
    name: "quadruped",
    root_bone: "root",
    pelvis_bone: "pelvis",
    bones: &[
        "root",
        "pelvis",
        "spine_01",
        "spine_02",
        "chest",
        "neck",
        "head",
        "tail_01",
        "tail_02",
        "tail_03",
        "front_upper_l",
        "front_lower_l",
        "front_paw_l",
        "front_upper_r",
        "front_lower_r",
        "front_paw_r",
        "hind_upper_l",
        "hind_lower_l",
        "hind_paw_l",
        "hind_upper_r",
        "hind_lower_r",
        "hind_paw_r",
    ],
    ik_chains: &[
        ("front_upper_l", "front_lower_l", "front_paw_l"),
        ("front_upper_r", "front_lower_r", "front_paw_r"),
        ("hind_upper_l", "hind_lower_l", "hind_paw_l"),
        ("hind_upper_r", "hind_lower_r", "hind_paw_r"),
    ],
    ground_bones: &["front_paw_l", "front_paw_r", "hind_paw_l", "hind_paw_r"],
    masks: &[
        (
            "front_half",
            &[
                "chest",
                "neck",
                "head",
                "front_upper_l",
                "front_lower_l",
                "front_paw_l",
                "front_upper_r",
                "front_lower_r",
                "front_paw_r",
            ],
        ),
        (
            "hind_half",
            &[
                "pelvis",
                "tail_01",
                "tail_02",
                "tail_03",
                "hind_upper_l",
                "hind_lower_l",
                "hind_paw_l",
                "hind_upper_r",
                "hind_lower_r",
                "hind_paw_r",
            ],
        ),
        ("tail", &["tail_01", "tail_02", "tail_03"]),
    ],
};

pub const WINGED_ARCHETYPE: RigArchetype = RigArchetype {
    name: "winged",
    root_bone: "root",
    pelvis_bone: "pelvis",
    bones: &[
        "root",
        "pelvis",
        "spine_01",
        "chest",
        "neck",
        "head",
        "tail_01",
        "tail_02",
        "wing_upper_l",
        "wing_mid_l",
        "wing_tip_l",
        "wing_upper_r",
        "wing_mid_r",
        "wing_tip_r",
        "leg_l",
        "talon_l",
        "leg_r",
        "talon_r",
    ],
    ik_chains: &[
        ("wing_upper_l", "wing_mid_l", "wing_tip_l"),
        ("wing_upper_r", "wing_mid_r", "wing_tip_r"),
    ],
    ground_bones: &["talon_l", "talon_r"],
    masks: &[
        (
            "wings",
            &[
                "wing_upper_l",
                "wing_mid_l",
                "wing_tip_l",
                "wing_upper_r",
                "wing_mid_r",
                "wing_tip_r",
            ],
        ),
        (
            "body",
            &[
                "pelvis", "spine_01", "chest", "neck", "head", "tail_01", "tail_02",
            ],
        ),
    ],
};

pub const ARTICULATED_PROP_ARCHETYPE: RigArchetype = RigArchetype {
    name: "articulated_prop",
    root_bone: "root",
    pelvis_bone: "root",
    bones: &["root", "hinge_01", "hinge_02", "turret_yaw", "turret_pitch"],
    ik_chains: &[],
    ground_bones: &[],
    masks: &[(
        "all",
        &["root", "hinge_01", "hinge_02", "turret_yaw", "turret_pitch"],
    )],
};

pub const RIG_ARCHETYPES: [RigArchetype; 4] = [
    HUMANOID_ARCHETYPE,
    QUADRUPED_ARCHETYPE,
    WINGED_ARCHETYPE,
    ARTICULATED_PROP_ARCHETYPE,
];

pub fn get_archetype(name: &str) -> Result<&'static RigArchetype, RigError> {
    RIG_ARCHETYPES
        .iter()
        .find(|a| a.name == name)
        .ok_or_else(|| {
            let allowed = ["articulated_prop", "humanoid", "quadruped", "winged"];
            RigError::msg(format!(
                "unknown rig archetype {name:?}; allowed: {allowed:?}"
            ))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_four_archetypes_resolve_and_unknown_errors() {
        assert_eq!(RIG_ARCHETYPES.len(), 4);

        let h = get_archetype("humanoid").unwrap();
        assert_eq!(h.root_bone, "root");
        assert_eq!(h.ik_chains.len(), 4);
        assert_eq!(h.bones.len(), 29);

        let q = get_archetype("quadruped").unwrap();
        assert!(q.ground_bones.contains(&"front_paw_l"));
        assert!(q.has_bone("tail_03"));
        assert!(q.mask("tail").is_some());

        let w = get_archetype("winged").unwrap();
        assert!(w.has_bone("wing_tip_r"));
        assert_eq!(w.ik_chains.len(), 2);

        let p = get_archetype("articulated_prop").unwrap();
        assert!(p.has_bone("turret_yaw"));
        assert!(p.ik_chains.is_empty());

        let err = get_archetype("centaur").unwrap_err();
        assert!(err.to_string().contains("unknown rig archetype"));
    }
}
