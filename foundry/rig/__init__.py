"""Procedural humanoid rig builder."""

from .humanoid import (
    BONE_NAMES,
    DEFAULT_FEATURES,
    DEFAULT_PROPORTIONS,
    SOCKET_BONES,
    build_rig,
    compute_joints,
    validate_features,
    validate_proportions,
)

__all__ = [
    "BONE_NAMES",
    "DEFAULT_FEATURES",
    "DEFAULT_PROPORTIONS",
    "SOCKET_BONES",
    "build_rig",
    "compute_joints",
    "validate_features",
    "validate_proportions",
]
