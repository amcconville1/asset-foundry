"""Layered procedural animation baker and motion contact-sheet generator."""

from .baker import bake_animations
from .sheet import compose_anim_sheet
from .spec import expand_clip, expand_cycle, expand_swing, validate_anim_spec

__all__ = [
    "bake_animations",
    "compose_anim_sheet",
    "expand_clip",
    "expand_cycle",
    "expand_swing",
    "validate_anim_spec",
]
