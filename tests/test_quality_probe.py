"""Unit tests for tools/eval_quality_probe.py (pure-Python CRAP/coverage/CC probe).

IMPORTANT: No test in this file may invoke un-mocked ``run_coverage()`` or spawn
the full probe subprocess (which would recursively invoke pytest).
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PROBE_PATH = REPO_ROOT / "tools" / "eval_quality_probe.py"


def _load_probe_module():
    spec = importlib.util.spec_from_file_location("eval_quality_probe", PROBE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_func(src: str, name: str | None = None) -> ast.FunctionDef | ast.AsyncFunctionDef:
    tree = ast.parse(textwrap.dedent(src))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if name is None or node.name == name:
                return node
    raise AssertionError(f"function {name!r} not found")


# ---------------------------------------------------------------------------
# 1. McCabe cyclomatic complexity
# ---------------------------------------------------------------------------


def test_func_cyclomatic_complexity_simple():
    probe = _load_probe_module()
    node = _parse_func(
        """
        def simple(x, y):
            z = x + y
            return z * 2
        """
    )
    assert probe.func_cyclomatic_complexity(node) == 1


def test_func_cyclomatic_complexity_branches_and_comprehensions():
    probe = _load_probe_module()
    node = _parse_func(
        """
        async def complex_fn(items, flag_a, flag_b, flag_c):
            assert items is not None                 # +1 (Assert) -> 2
            if flag_a and flag_b or flag_c:          # +1 (If) +1 (BoolOp and) +1 (BoolOp or) -> 5
                val = 1 if flag_a else 2             # +1 (IfExp) -> 6
            elif flag_b:                             # +1 (If) -> 7
                val = 3
            else:
                val = 4
            for x in items:                          # +1 (For) -> 8
                while x > 0:                         # +1 (While) -> 9
                    x -= 1
            async for y in items:                    # +1 (AsyncFor) -> 10
                pass
            try:
                match val:
                    case 1:                          # +1 (match_case) -> 11
                        pass
                    case _:                          # +1 (match_case) -> 12
                        pass
            except ValueError:                       # +1 (ExceptHandler) -> 13
                pass
            ys = [i for i in items if i > 0 if i < 9]  # +1 + 2 (comprehension + 2 ifs) -> 16
            return ys
        """
    )
    assert probe.func_cyclomatic_complexity(node) == 16


def test_func_cyclomatic_complexity_ignores_nested_scopes():
    probe = _load_probe_module()
    node = _parse_func(
        """
        def outer(x):
            if x > 0:                                # +1 -> 2
                def inner(y):
                    if y > 0:
                        for i in range(y):
                            if i and y:
                                pass
                    return y

                async def async_inner(z):
                    while z:
                        z -= 1

                class Helper:
                    def method(self, v):
                        return 1 if v else 0

                return inner(x)
            return 0
        """
    )
    # Only outer's single `if x > 0:` contributes; nested def/async def/class are excluded.
    assert probe.func_cyclomatic_complexity(node) == 2


# ---------------------------------------------------------------------------
# 2. CRAP, nested-function line exclusion, path normalization & empty handling
# ---------------------------------------------------------------------------


def test_compute_quality_metrics_crap_formula_and_ordering(tmp_path):
    probe = _load_probe_module()
    foundry_dir = tmp_path / "foundry"
    foundry_dir.mkdir()
    mod_file = foundry_dir / "sample.py"

    # Build three functions with known CC and coverage:
    # - zero_cov: CC = 6, 0% covered -> CRAP = 6^2 * 1^3 + 6 = 42.0 (>= 30, < 50)
    # - half_cov: CC = 16, 50% covered -> CRAP = 16^2 * 0.5^3 + 16 = 32.0 + 16 = 48.0 (>= 30, CC >= 15)
    # - full_cov: CC = 3, 100% covered -> CRAP = 3^2 * 0^3 + 3 = 3.0
    # - severe:   CC = 7, 0% covered -> CRAP = 7^2 * 1^3 + 7 = 56.0 (>= 30, >= 50)
    src_lines = [
        "def zero_cov(a, b, c, d, e):",        # 1
        "    if a and b and c and d and e:",   # 2  (If + 4 BoolOp => CC = 6)
        "        return 1",                    # 3
        "    return 0",                        # 4
        "",                                    # 5
        "def half_cov(x):",                    # 6
        "    if x == 1:",                      # 7
        "        return 1",                    # 8
        "    elif x == 2:",                    # 9
        "        return 2",                    # 10
        "    elif x == 3:",                    # 11
        "        return 3",                    # 12
        "    elif x == 4:",                    # 13
        "        return 4",                    # 14
        "    elif x == 5:",                    # 15
        "        return 5",                    # 16
        "    elif x == 6:",                    # 17
        "        return 6",                    # 18
        "    elif x == 7:",                    # 19
        "        return 7",                    # 20
        "    elif x == 8:",                    # 21
        "        return 8",                    # 22
        "    elif x == 9:",                    # 23
        "        return 9",                    # 24
        "    elif x == 10:",                   # 25
        "        return 10",                   # 26
        "    elif x == 11:",                   # 27
        "        return 11",                   # 28
        "    elif x == 12:",                   # 29
        "        return 12",                   # 30
        "    elif x == 13:",                   # 31
        "        return 13",                   # 32
        "    elif x == 14:",                   # 33
        "        return 14",                   # 34
        "    elif x == 15:",                   # 35  (15 Ifs => CC = 16)
        "        return 15",                   # 36
        "    return 0",                        # 37
        "",                                    # 38
        "def full_cov(x):",                    # 39
        "    if x > 0:",                       # 40
        "        return 1",                    # 41
        "    elif x < 0:",                     # 42  (2 Ifs => CC = 3)
        "        return -1",                   # 43
        "    return 0",                        # 44
        "",                                    # 45
        "def severe(a, b, c, d, e, f):",       # 46
        "    if a and b and c and d and e and f:",  # 47 (If + 5 BoolOp => CC = 7)
        "        return 1",                    # 48
        "    return 0",                        # 49
    ]
    mod_file.write_text("\n".join(src_lines) + "\n", encoding="utf-8")

    # half_cov body has 31 lines (7..37); mark 15 executed and 15 missing (leave line 37 non-coverable? no,
    # to get exact 50% coverable, use 16 executed + 16 missing? 7..37 is 31 lines, so mark 15 executed + 15 missing
    # and omit line 37, or mark 10 executed + 10 missing in 7..36).
    half_exec = list(range(7, 22))    # 15 lines
    half_miss = list(range(22, 37))   # 15 lines -> 15 / 30 == 0.5 exact

    cov_json = {
        "files": {
            "foundry/sample.py": {
                "executed_lines": [1, 6, 39, 46, *half_exec, 40, 41, 42, 43, 44],
                "missing_lines": [2, 3, 4, *half_miss, 47, 48, 49],
            }
        },
        # Bogus totals to prove compute_quality_metrics never reads cov_json["totals"]
        "totals": {"percent_covered": 99.99},
    }

    res = probe.compute_quality_metrics(tmp_path, cov_json)
    assert res["func_count"] == 4
    # Recomputed line_coverage_pct: executed = 4 defs + 15 + 5 = 24; missing = 3 + 15 + 3 = 21; total = 45
    assert res["line_coverage_pct"] == round(100.0 * 24 / 45, 2)
    assert res["crap_over_30"] == 3.0   # severe(56), half_cov(48), zero_cov(42)
    assert res["crap_over_50"] == 1.0   # severe(56)
    assert res["max_crap"] == 56.0
    assert res["mean_crap"] == round((56.0 + 48.0 + 42.0 + 3.0) / 4.0, 2)
    assert res["cc_over_15"] == 1.0     # half_cov(16)

    names_in_order = [h["name"] for h in res["hotspots"]]
    assert names_in_order == ["severe", "half_cov", "zero_cov", "full_cov"]

    by_name = {h["name"]: h for h in res["hotspots"]}
    assert by_name["severe"]["crap"] == 56.0
    assert by_name["severe"]["cc"] == 7
    assert by_name["severe"]["cov"] == 0.0
    assert by_name["half_cov"]["crap"] == 48.0
    assert by_name["half_cov"]["cc"] == 16
    assert by_name["half_cov"]["cov"] == 0.5
    assert by_name["zero_cov"]["crap"] == 42.0
    assert by_name["zero_cov"]["cc"] == 6
    assert by_name["zero_cov"]["cov"] == 0.0
    assert by_name["full_cov"]["crap"] == 3.0
    assert by_name["full_cov"]["cc"] == 3
    assert by_name["full_cov"]["cov"] == 1.0


def test_compute_quality_metrics_nested_decorated_inner_exclusion(tmp_path):
    probe = _load_probe_module()
    foundry_dir = tmp_path / "foundry"
    foundry_dir.mkdir()
    mod_file = foundry_dir / "nested.py"

    src_lines = [
        "def identity(fn):",         # 1
        "    return fn",             # 2
        "",                          # 3
        "def outer(flag):",          # 4
        "    val = 1 if flag else 2",  # 5  (IfExp => outer CC = 2)
        "    @identity",             # 6  (decorator belongs to outer!)
        "    def inner(y):",         # 7  (def header belongs to outer!)
        "        if y > 0:",         # 8  (inner body: CC = 2)
        "            return y",      # 9
        "        return 0",          # 10
        "    return val",            # 11
    ]
    mod_file.write_text("\n".join(src_lines) + "\n", encoding="utf-8")

    # Outer is fully executed (lines 5, 6, 7, 11), while inner's body (lines 8, 9, 10) is 0% executed.
    cov_json = {
        "files": {
            "foundry/nested.py": {
                "executed_lines": [1, 2, 4, 5, 6, 7, 11],
                "missing_lines": [8, 9, 10],
            }
        }
    }

    res = probe.compute_quality_metrics(tmp_path, cov_json)
    assert res["func_count"] == 3
    by_name = {h["name"]: h for h in res["hotspots"]}
    assert "outer" in by_name
    inner_key = next(k for k in by_name if k == "inner" or k.endswith(".inner"))

    # outer has 100% coverage over its 4 own lines (5, 6, 7, 11) and CC = 2 -> CRAP == CC == 2.0
    assert by_name["outer"]["cc"] == 2
    assert by_name["outer"]["stmts"] == 4
    assert by_name["outer"]["cov"] == 1.0
    assert by_name["outer"]["crap"] == 2.0

    # inner has 0% coverage over its 3 body lines (8, 9, 10) and CC = 2 -> CRAP == 2^2 + 2 == 6.0
    assert by_name[inner_key]["cc"] == 2
    assert by_name[inner_key]["stmts"] == 3
    assert by_name[inner_key]["cov"] == 0.0
    assert by_name[inner_key]["crap"] == 6.0


def test_compute_quality_metrics_windows_backslashes_and_blender_side_exclusion(tmp_path):
    probe = _load_probe_module()
    (tmp_path / "foundry" / "blender_side").mkdir(parents=True)
    (tmp_path / "foundry" / "sample.py").write_text(
        "def keep(x):\n    if x:\n        return 1\n    return 0\n",
        encoding="utf-8",
    )
    (tmp_path / "foundry" / "blender_side" / "job.py").write_text(
        "def skip_me(a, b, c):\n    if a and b and c:\n        return 1\n    return 0\n",
        encoding="utf-8",
    )

    cov_json = {
        "files": {
            r"foundry\sample.py": {
                "executed_lines": [1, 2, 3],
                "missing_lines": [4],
            },
            r"foundry\blender_side\job.py": {
                "executed_lines": [],
                "missing_lines": [1, 2, 3, 4],
            },
        },
        # Deliberately wrong totals to confirm recomputation ignores totals
        "totals": {"percent_covered": 12.34},
    }

    res = probe.compute_quality_metrics(tmp_path, cov_json)
    assert res["func_count"] == 1
    assert res["hotspots"][0]["file"] == "foundry/sample.py"
    assert res["hotspots"][0]["name"] == "keep"
    # Strictly recomputed from foundry/sample.py only: 3 executed / 4 coverable = 75.0%
    assert res["line_coverage_pct"] == 75.0


def test_compute_quality_metrics_absolute_keys_os_independent(tmp_path):
    probe = _load_probe_module()
    foundry_dir = tmp_path / "foundry"
    foundry_dir.mkdir()
    abs_mod = foundry_dir / "abs_mod.py"
    abs_mod_posix = foundry_dir / "abs_mod_posix.py"
    abs_mod.write_text("def f_native():\n    return 1\n", encoding="utf-8")
    abs_mod_posix.write_text("def f_posix():\n    return 2\n", encoding="utf-8")

    cov_json = {
        "files": {
            str(abs_mod): {"executed_lines": [1, 2], "missing_lines": []},
            abs_mod_posix.as_posix(): {"executed_lines": [1], "missing_lines": [2]},
        }
    }

    res = probe.compute_quality_metrics(tmp_path, cov_json)
    assert res["func_count"] == 2
    files = {h["file"] for h in res["hotspots"]}
    assert files == {"foundry/abs_mod.py", "foundry/abs_mod_posix.py"}
    # 3 executed / 4 total = 75.0%
    assert res["line_coverage_pct"] == 75.0


def test_compute_quality_metrics_empty_input_safe(tmp_path):
    probe = _load_probe_module()
    res = probe.compute_quality_metrics(tmp_path, {"files": {}})
    assert res == {
        "func_count": 0,
        "line_coverage_pct": 0.0,
        "crap_over_30": 0.0,
        "crap_over_50": 0.0,
        "max_crap": 0.0,
        "mean_crap": 0.0,
        "cc_over_15": 0.0,
        "hotspots": [],
    }


# ---------------------------------------------------------------------------
# 3. run_coverage() isolation & error handling (mocked subprocess.run)
# ---------------------------------------------------------------------------


def test_run_coverage_isolates_env_and_temp_files(tmp_path, monkeypatch):
    probe = _load_probe_module()
    monkeypatch.setenv("HARNESS_EVAL_OUT", str(tmp_path / "should_be_stripped.json"))
    monkeypatch.setenv("PYTEST_ADDOPTS", "--run-blender -k something")

    calls: list[dict] = []
    expected_payload = {"files": {"foundry/demo.py": {"executed_lines": [1], "missing_lines": []}}}

    def fake_run(cmd, *, cwd=None, env=None, capture_output=False, text=False):
        calls.append({"cmd": list(cmd), "cwd": cwd, "env": dict(env or {})})
        if "json" in cmd:
            out_idx = cmd.index("-o") + 1
            Path(cmd[out_idx]).write_text(json.dumps(expected_payload), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(probe.subprocess, "run", fake_run)

    result = probe.run_coverage(tmp_path)
    assert result == expected_payload
    assert len(calls) == 2

    run_call, json_call = calls
    assert run_call["cwd"] == tmp_path
    assert json_call["cwd"] == tmp_path
    assert "run" in run_call["cmd"]
    assert "pytest" in run_call["cmd"]
    assert "--run-blender" not in run_call["cmd"]
    assert "-m" in run_call["cmd"]
    assert "json" in json_call["cmd"]

    # Both invocations share the same COVERAGE_FILE inside a temp dir (not inside tmp_path)
    cov_file_run = run_call["env"]["COVERAGE_FILE"]
    cov_file_json = json_call["env"]["COVERAGE_FILE"]
    assert cov_file_run == cov_file_json
    assert Path(cov_file_run).name == ".coverage"
    assert not Path(cov_file_run).resolve().is_relative_to(tmp_path.resolve())

    for call in calls:
        env = call["env"]
        assert "HARNESS_EVAL_OUT" not in env
        assert "PYTEST_ADDOPTS" not in env
        assert env["PYTHONDONTWRITEBYTECODE"] == "1"
        assert env["PYTHONPATH"].split(os.pathsep)[0] == str(tmp_path)
        if sys.version_info >= (3, 12):
            assert env.get("COVERAGE_CORE") == "sysmon"


def test_run_coverage_raises_on_pytest_failure(tmp_path, monkeypatch):
    probe = _load_probe_module()

    def fake_run(cmd, *, cwd=None, env=None, capture_output=False, text=False):
        return subprocess.CompletedProcess(cmd, 1, stdout="1 failed", stderr="boom")

    monkeypatch.setattr(probe.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="boom|1 failed"):
        probe.run_coverage(tmp_path)


def test_run_coverage_raises_on_coverage_json_failure(tmp_path, monkeypatch):
    probe = _load_probe_module()

    def fake_run(cmd, *, cwd=None, env=None, capture_output=False, text=False):
        if "json" in cmd:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="no data to report")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(probe.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="no data to report"):
        probe.run_coverage(tmp_path)


# ---------------------------------------------------------------------------
# 4. CLI main() modes
# ---------------------------------------------------------------------------


def test_main_missing_env_without_report_returns_2(monkeypatch, capsys):
    probe = _load_probe_module()
    monkeypatch.delenv("HARNESS_EVAL_OUT", raising=False)

    rc = probe.main([])
    assert rc == 2
    err = capsys.readouterr().err
    assert "HARNESS_EVAL_OUT" in err or "--report" in err


def test_main_eval_mode_valid_payload(tmp_path, monkeypatch):
    probe = _load_probe_module()
    out_file = tmp_path / "eval_out.json"
    monkeypatch.setenv("HARNESS_EVAL_OUT", str(out_file))

    fake_metrics = {
        "func_count": 2,
        "line_coverage_pct": 82.5,
        "crap_over_30": 1.0,
        "crap_over_50": 0.0,
        "max_crap": 35.2,
        "mean_crap": 19.1,
        "cc_over_15": 0.0,
        "hotspots": [
            {
                "crap": 35.2,
                "cc": 6,
                "cov": 0.1,
                "stmts": 10,
                "file": "foundry/foo.py",
                "name": "bar",
                "lineno": 10,
                "end_lineno": 25,
            }
        ],
    }
    monkeypatch.setattr(probe, "run_coverage", lambda root: {"files": {}})
    monkeypatch.setattr(probe, "compute_quality_metrics", lambda root, cov: fake_metrics)

    rc = probe.main([])
    assert rc == 0
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["schema"] == 1
    assert payload["suite"] == "code-quality"
    assert payload["valid"] is True
    assert payload["sample_size"] == 2
    assert payload["metrics"] == {
        "line_coverage_pct": 82.5,
        "crap_over_30": 1.0,
        "crap_over_50": 0.0,
        "max_crap": 35.2,
        "mean_crap": 19.1,
        "cc_over_15": 0.0,
    }
    assert len(payload["notes"]) >= 1
    assert "foundry/foo.py" in payload["notes"][0]


def test_main_eval_mode_zero_functions_exits_1(tmp_path, monkeypatch):
    probe = _load_probe_module()
    out_file = tmp_path / "eval_out.json"
    monkeypatch.setenv("HARNESS_EVAL_OUT", str(out_file))

    monkeypatch.setattr(probe, "run_coverage", lambda root: {"files": {}})
    monkeypatch.setattr(
        probe,
        "compute_quality_metrics",
        lambda root, cov: {
            "func_count": 0,
            "line_coverage_pct": 0.0,
            "crap_over_30": 0.0,
            "crap_over_50": 0.0,
            "max_crap": 0.0,
            "mean_crap": 0.0,
            "cc_over_15": 0.0,
            "hotspots": [],
        },
    )

    rc = probe.main([])
    assert rc == 1
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["schema"] == 1
    assert payload["suite"] == "code-quality"
    assert payload["valid"] is False
    assert payload["sample_size"] == 0


def test_main_runtime_error_returns_1_with_stderr(tmp_path, monkeypatch, capsys):
    probe = _load_probe_module()
    monkeypatch.delenv("HARNESS_EVAL_OUT", raising=False)

    def boom(root):
        raise RuntimeError("pytest failed catastrophically")

    monkeypatch.setattr(probe, "run_coverage", boom)

    rc = probe.main(["--report"])
    assert rc == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "pytest failed catastrophically" in captured.err

    # Also verify eval mode aborts cleanly with exit code 1 and writes no partial JSON
    out_file = tmp_path / "should_not_exist.json"
    monkeypatch.setenv("HARNESS_EVAL_OUT", str(out_file))
    rc_eval = probe.main([])
    assert rc_eval == 1
    assert not out_file.exists()
    assert "pytest failed catastrophically" in capsys.readouterr().err


def test_main_report_mode_prints_hotspot_table(monkeypatch, capsys):
    probe = _load_probe_module()
    monkeypatch.delenv("HARNESS_EVAL_OUT", raising=False)

    fake_metrics = {
        "func_count": 1,
        "line_coverage_pct": 77.5,
        "crap_over_30": 1.0,
        "crap_over_50": 1.0,
        "max_crap": 56.0,
        "mean_crap": 56.0,
        "cc_over_15": 0.0,
        "hotspots": [
            {
                "crap": 56.0,
                "cc": 7,
                "cov": 0.0,
                "stmts": 12,
                "file": "foundry/demo.py",
                "name": "risky_fn",
                "lineno": 5,
                "end_lineno": 20,
            }
        ],
    }
    monkeypatch.setattr(probe, "run_coverage", lambda root: {"files": {}})
    monkeypatch.setattr(probe, "compute_quality_metrics", lambda root, cov: fake_metrics)

    rc = probe.main(["--report", "--top", "5"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "77.5" in out
    assert "56.0" in out
    assert "foundry/demo.py" in out
    assert "risky_fn" in out
