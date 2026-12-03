"""Procedural & concept-to-3D humanoid rig builders."""

from .from_concept import build_from_concept, compose_concept_turnaround, validate_concept_spec
from .humanoid import (
    BONE_MASKS,
    BONE_NAMES,
    CLOTH_CHAIN_PRESETS,
    DEFAULT_FEATURES,
    DEFAULT_PROPORTIONS,
    SOCKET_BONES,
    build_rig,
    compute_joints,
    skeleton_fingerprint,
    validate_extensions,
    validate_features,
    validate_proportions,
)

__all__ = [
    "BONE_MASKS",
    "BONE_NAMES",
    "CLOTH_CHAIN_PRESETS",
    "DEFAULT_FEATURES",
    "DEFAULT_PROPORTIONS",
    "SOCKET_BONES",
    "build_from_concept",
    "build_rig",
    "compose_concept_turnaround",
    "compute_joints",
    "skeleton_fingerprint",
    "validate_concept_spec",
    "validate_extensions",
    "validate_features",
    "validate_proportions",
]
