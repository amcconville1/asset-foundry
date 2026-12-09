"""Layered procedural animation baker and motion contact-sheet generator."""

from .baker import bake_animations, check_anim_spec
from .check import check_anim_compatibility
from .qa import evaluate_clip_qa
from .sheet import compose_anim_sheet
from .spec import expand_clip, expand_cycle, expand_swing, resolved_cycle_params, validate_anim_spec

__all__ = [
    "bake_animations",
    "check_anim_compatibility",
    "check_anim_spec",
    "compose_anim_sheet",
    "evaluate_clip_qa",
    "expand_clip",
    "expand_cycle",
    "expand_swing",
    "resolved_cycle_params",
    "validate_anim_spec",
]
