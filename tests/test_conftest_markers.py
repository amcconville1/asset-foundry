"""Tests for pytest Blender marker gating and shared test helpers."""

from __future__ import annotations

import pytest

from _helpers import has_blender, want_blender
from foundry import blender_run


@pytest.mark.parametrize(
    ("run_flag", "markexpr", "expected"),
    [
        (False, "", False),
        (False, "not blender", False),
        (False, "blender", True),
        (False, "blender and not slow", True),
        (True, "", True),
        (True, "not slow", True),
    ],
)
def test_want_blender_gating(run_flag: bool, markexpr: str, expected: bool):
    assert want_blender(run_flag, markexpr) is expected


def test_has_blender_caches_and_handles_missing(monkeypatch: pytest.MonkeyPatch):
    def missing(_configured=None):
        raise blender_run.BlenderMissing("not installed")

    try:
        has_blender.cache_clear()
        monkeypatch.setattr(blender_run, "find", missing)
        assert has_blender() is False

        has_blender.cache_clear()
        monkeypatch.setattr(blender_run, "find", lambda _configured=None: "fake-blender")
        assert has_blender() is True
    finally:
        has_blender.cache_clear()
