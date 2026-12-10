"""Pytest hooks and shared fixtures for asset-foundry tests."""

from __future__ import annotations

import builtins
import contextlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

TESTS_DIR = str(Path(__file__).resolve().parent)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _helpers import has_blender, want_blender  # noqa: E402
from foundry import build as builder  # noqa: E402


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-blender",
        action="store_true",
        default=False,
        help="Run end-to-end tests that invoke headless Blender.",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    run_blender = want_blender(config.getoption("--run-blender"), config.option.markexpr or "")
    skip_opt_in = pytest.mark.skip(reason="needs --run-blender or -m blender")
    skip_missing = pytest.mark.skip(reason="Blender not installed")

    for item in items:
        if item.get_closest_marker("blender") is None:
            continue
        if not run_blender:
            item.add_marker(skip_opt_in)
        elif not has_blender():
            item.add_marker(skip_missing)


@pytest.fixture
def block_pil():
    """Return a context manager factory that temporarily blocks importing PIL."""

    @contextlib.contextmanager
    def _block():
        saved_modules = {
            key: sys.modules.pop(key)
            for key in list(sys.modules)
            if key == "PIL" or key.startswith("PIL.")
        }
        real_import = builtins.__import__

        def guarded(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "PIL" or name.startswith("PIL."):
                raise ImportError("No module named 'PIL'")
            return real_import(name, globals, locals, fromlist, level)

        builtins.__import__ = guarded
        try:
            yield
        finally:
            builtins.__import__ = real_import
            for key in list(sys.modules):
                if key == "PIL" or key.startswith("PIL."):
                    sys.modules.pop(key, None)
            sys.modules.update(saved_modules)

    return _block


@pytest.fixture
def mock_blender_job(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Stub `foundry.build.blender_run` and return the list of captured job dicts."""
    captured: list[dict] = []

    def fake_run_job(exe, job_path, timeout=300.0):
        job = json.loads(Path(job_path).read_text(encoding="utf-8"))
        captured.append(job)
        out_dir = Path(job["out_dir"])
        (out_dir / "result.json").write_text(
            json.dumps({"ok": True, "files": ["model.glb"], "uv_layers": 1}),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess([], 0, "", "")

    monkeypatch.setattr(builder.blender_run, "find", lambda *args, **kwargs: "fake-blender")
    monkeypatch.setattr(builder.blender_run, "run_job", fake_run_job)
    return captured
