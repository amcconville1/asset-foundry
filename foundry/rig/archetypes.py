"""Stage 4: Pluggable rig archetype contracts (humanoid, quadruped, winged, articulated_prop).

Centralizes skeleton topology, IK chains, ground-contact bones, and bone masks so
animation baking and QA checks can generalize cleanly beyond humanoid rigs.
"""

from __future__ import annotations

from dataclasses import dataclass

from .humanoid import BONE_MASKS as HUMANOID_MASKS, BONE_NAMES as HUMANOID_BONES


@dataclass(frozen=True)
class RigArchetype:
    name: str
    root_bone: str
    pelvis_bone: str
    bones: tuple[str, ...]
    ik_chains: tuple[tuple[str, str, str], ...]   # (upper, lower, end)
    ground_bones: tuple[str, ...]
    masks: dict[str, tuple[str, ...]]


RIG_ARCHETYPES: dict[str, RigArchetype] = {
    "humanoid": RigArchetype(
        name="humanoid",
        root_bone="root",
        pelvis_bone="pelvis",
        bones=HUMANOID_BONES,
        ik_chains=(
            ("upper_arm_r", "lower_arm_r", "hand_r"),
            ("upper_arm_l", "lower_arm_l", "hand_l"),
            ("thigh_r", "shin_r", "foot_r"),
            ("thigh_l", "shin_l", "foot_l"),
        ),
        ground_bones=("foot_l", "foot_r", "toe_l", "toe_r"),
        masks=HUMANOID_MASKS,
    ),
    "quadruped": RigArchetype(
        name="quadruped",
        root_bone="root",
        pelvis_bone="pelvis",
        bones=(
            "root", "pelvis", "spine_01", "spine_02", "chest", "neck", "head",
            "tail_01", "tail_02", "tail_03",
            "front_upper_l", "front_lower_l", "front_paw_l",
            "front_upper_r", "front_lower_r", "front_paw_r",
            "hind_upper_l", "hind_lower_l", "hind_paw_l",
            "hind_upper_r", "hind_lower_r", "hind_paw_r",
        ),
        ik_chains=(
            ("front_upper_l", "front_lower_l", "front_paw_l"),
            ("front_upper_r", "front_lower_r", "front_paw_r"),
            ("hind_upper_l", "hind_lower_l", "hind_paw_l"),
            ("hind_upper_r", "hind_lower_r", "hind_paw_r"),
        ),
        ground_bones=("front_paw_l", "front_paw_r", "hind_paw_l", "hind_paw_r"),
        masks={
            "front_half": ("chest", "neck", "head", "front_upper_l", "front_lower_l", "front_paw_l", "front_upper_r", "front_lower_r", "front_paw_r"),
            "hind_half": ("pelvis", "tail_01", "tail_02", "tail_03", "hind_upper_l", "hind_lower_l", "hind_paw_l", "hind_upper_r", "hind_lower_r", "hind_paw_r"),
            "tail": ("tail_01", "tail_02", "tail_03"),
        },
    ),
    "winged": RigArchetype(
        name="winged",
        root_bone="root",
        pelvis_bone="pelvis",
        bones=(
            "root", "pelvis", "spine_01", "chest", "neck", "head", "tail_01", "tail_02",
            "wing_upper_l", "wing_mid_l", "wing_tip_l",
            "wing_upper_r", "wing_mid_r", "wing_tip_r",
            "leg_l", "talon_l", "leg_r", "talon_r",
        ),
        ik_chains=(
            ("wing_upper_l", "wing_mid_l", "wing_tip_l"),
            ("wing_upper_r", "wing_mid_r", "wing_tip_r"),
        ),
        ground_bones=("talon_l", "talon_r"),
        masks={
            "wings": ("wing_upper_l", "wing_mid_l", "wing_tip_l", "wing_upper_r", "wing_mid_r", "wing_tip_r"),
            "body": ("pelvis", "spine_01", "chest", "neck", "head", "tail_01", "tail_02"),
        },
    ),
    "articulated_prop": RigArchetype(
        name="articulated_prop",
        root_bone="root",
        pelvis_bone="root",
        bones=("root", "hinge_01", "hinge_02", "turret_yaw", "turret_pitch"),
        ik_chains=(),
        ground_bones=(),
        masks={"all": ("root", "hinge_01", "hinge_02", "turret_yaw", "turret_pitch")},
    ),
}


def get_archetype(name: str) -> RigArchetype:
    if name not in RIG_ARCHETYPES:
        raise ValueError(f"unknown rig archetype {name!r}; allowed: {sorted(RIG_ARCHETYPES)}")
    return RIG_ARCHETYPES[name]
