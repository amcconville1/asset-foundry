"""Pure-Python CRAP / coverage / McCabe-complexity eval probe for agent-harness [[evals]]."""

from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

_BRANCH_NODES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.ExceptHandler,
    ast.IfExp,
    ast.Assert,
    ast.match_case,
)
_SCOPE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def func_cyclomatic_complexity(node: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    """Compute McCabe cyclomatic complexity of ``node`` without descending into nested scopes."""
    cc = 1
    stack: list[ast.AST] = list(node.body)
    while stack:
        cur = stack.pop()
        if isinstance(cur, _SCOPE_NODES):
            continue
        if isinstance(cur, _BRANCH_NODES):
            cc += 1
        elif isinstance(cur, ast.BoolOp):
            cc += len(cur.values) - 1
        elif isinstance(cur, ast.comprehension):
            cc += 1 + len(cur.ifs)
        stack.extend(ast.iter_child_nodes(cur))
    return cc


def _normalize_cov_path(rel: str, root_prefixes: tuple[str, ...]) -> str:
    """Normalize a coverage.py file key to a POSIX relative path under ``root_prefixes``."""
    norm = rel.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    for root_posix in root_prefixes:
        if norm.startswith(root_posix):
            return norm[len(root_posix) :]
        if (
            len(norm) >= 3
            and norm[1] == ":"
            and norm[2] == "/"
            and len(root_posix) >= 3
            and root_posix[1] == ":"
        ):
            if norm[:2].lower() == root_posix[:2].lower() and norm[2:].startswith(root_posix[2:]):
                return norm[len(root_posix) :]
            if os.name == "nt" and norm.lower().startswith(root_posix.lower()):
                return norm[len(root_posix) :]
    return norm


def _is_target_foundry_file(norm_path: str) -> bool:
    return (
        norm_path.startswith("foundry/")
        and norm_path.endswith(".py")
        and not norm_path.startswith("foundry/blender_side/")
    )


def _iter_functions(
    node: ast.AST, prefix: tuple[str, ...] = ()
) -> list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]:
    """Collect all FunctionDef / AsyncFunctionDef nodes with dotted qualified names."""
    found: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = []
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            qname = ".".join((*prefix, child.name))
            found.append((qname, child))
            found.extend(_iter_functions(child, (*prefix, child.name)))
        elif isinstance(child, ast.ClassDef):
            found.extend(_iter_functions(child, (*prefix, child.name)))
        else:
            found.extend(_iter_functions(child, prefix))
    return found


def _excluded_nested_lines(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[int]:
    """Return body line numbers of direct nested def/async def/class scopes inside ``node``."""
    excluded: set[int] = set()
    stack: list[ast.AST] = list(node.body)
    while stack:
        cur = stack.pop()
        if isinstance(cur, _SCOPE_NODES):
            if cur.body and cur.end_lineno is not None:
                excluded.update(range(cur.body[0].lineno, cur.end_lineno + 1))
            continue
        stack.extend(ast.iter_child_nodes(cur))
    return excluded


def compute_quality_metrics(root: Path, cov_json: dict) -> dict:
    """Compute pure-Python coverage, complexity, and Savoia/Agitar CRAP metrics."""
    root_resolved = root.resolve()
    root_prefixes = tuple(
        dict.fromkeys(
            (
                root_resolved.as_posix().rstrip("/") + "/",
                root.as_posix().rstrip("/") + "/",
            )
        )
    )

    merged_files: dict[str, tuple[set[int], set[int]]] = {}
    for raw_key, file_info in (cov_json.get("files") or {}).items():
        norm = _normalize_cov_path(str(raw_key), root_prefixes)
        if not _is_target_foundry_file(norm):
            continue
        executed = {int(ln) for ln in (file_info.get("executed_lines") or [])}
        missing = {int(ln) for ln in (file_info.get("missing_lines") or [])}
        if norm in merged_files:
            prev_exec, prev_miss = merged_files[norm]
            executed |= prev_exec
            missing |= prev_miss
        merged_files[norm] = (executed, missing - executed)

    total_executed = 0
    total_coverable = 0
    raw_entries: list[tuple[float, dict]] = []

    for norm_path in sorted(merged_files):
        src_path = root_resolved / norm_path
        if not src_path.is_file():
            continue
        executed, missing = merged_files[norm_path]
        total_executed += len(executed)
        total_coverable += len(executed) + len(missing)

        source = src_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=norm_path)
        for qname, fn in _iter_functions(tree):
            if not fn.body or fn.end_lineno is None:
                continue
            own_lines = set(range(fn.body[0].lineno, fn.end_lineno + 1)) - _excluded_nested_lines(fn)
            fn_exec = len(own_lines & executed)
            fn_miss = len(own_lines & missing)
            stmts = fn_exec + fn_miss
            if stmts == 0:
                continue
            cov = fn_exec / stmts
            cc = func_cyclomatic_complexity(fn)
            crap = (cc**2) * ((1.0 - cov) ** 3) + cc
            raw_entries.append(
                (
                    crap,
                    {
                        "crap": round(crap, 2),
                        "cc": cc,
                        "cov": round(cov, 4),
                        "stmts": stmts,
                        "file": norm_path,
                        "name": qname,
                        "lineno": fn.lineno,
                        "end_lineno": fn.end_lineno,
                    },
                )
            )

    line_coverage_pct = round(100.0 * total_executed / total_coverable, 2) if total_coverable > 0 else 0.0
    if not raw_entries:
        return {
            "func_count": 0,
            "line_coverage_pct": line_coverage_pct,
            "crap_over_30": 0.0,
            "crap_over_50": 0.0,
            "max_crap": 0.0,
            "mean_crap": 0.0,
            "cc_over_15": 0.0,
            "hotspots": [],
        }

    raw_entries.sort(
        key=lambda item: (-item[0], -item[1]["cc"], item[1]["cov"], item[1]["file"], item[1]["lineno"])
    )
    raw_craps = [item[0] for item in raw_entries]
    hotspots = [item[1] for item in raw_entries]

    return {
        "func_count": len(hotspots),
        "line_coverage_pct": line_coverage_pct,
        "crap_over_30": float(sum(1 for c in raw_craps if c >= 30.0)),
        "crap_over_50": float(sum(1 for c in raw_craps if c >= 50.0)),
        "max_crap": round(max(raw_craps), 2),
        "mean_crap": round(sum(raw_craps) / len(raw_craps), 2),
        "cc_over_15": float(sum(1 for h in hotspots if h["cc"] >= 15)),
        "hotspots": hotspots,
    }


def _format_proc_error(step: str, proc: subprocess.CompletedProcess[str]) -> str:
    parts = [f"{step} failed with exit code {proc.returncode}"]
    stderr = (proc.stderr or "").strip()
    stdout = (proc.stdout or "").strip()
    if stderr:
        parts.append("stderr:\n" + "\n".join(stderr.splitlines()[-25:]))
    if stdout:
        parts.append("stdout:\n" + "\n".join(stdout.splitlines()[-25:]))
    return "\n".join(parts)


def run_coverage(root: Path) -> dict:
    """Run default Blender-free pytest under coverage.py in an isolated temp dir and return JSON."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        cov_file = tmp_dir / ".coverage"
        cov_json_path = tmp_dir / "coverage.json"

        env = os.environ.copy()
        env.pop("HARNESS_EVAL_OUT", None)
        env.pop("PYTEST_ADDOPTS", None)
        env["COVERAGE_FILE"] = str(cov_file)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        existing_pp = env.get("PYTHONPATH")
        env["PYTHONPATH"] = f"{root}{os.pathsep}{existing_pp}" if existing_pp else str(root)
        if sys.version_info >= (3, 12):
            env["COVERAGE_CORE"] = "sysmon"

        run_cmd = [
            sys.executable,
            "-B",
            "-m",
            "coverage",
            "run",
            "--source=foundry",
            "--omit=foundry/blender_side/*",
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
        ]
        proc_run = subprocess.run(run_cmd, cwd=root, env=env, capture_output=True, text=True)
        if proc_run.returncode != 0:
            raise RuntimeError(_format_proc_error("coverage run pytest", proc_run))

        json_cmd = [
            sys.executable,
            "-B",
            "-m",
            "coverage",
            "json",
            "-o",
            str(cov_json_path),
        ]
        proc_json = subprocess.run(json_cmd, cwd=root, env=env, capture_output=True, text=True)
        if proc_json.returncode != 0:
            raise RuntimeError(_format_proc_error("coverage json", proc_json))

        return json.loads(cov_json_path.read_text(encoding="utf-8"))


def build_eval_payload(metrics_data: dict) -> dict:
    """Build schema-1 agent-harness eval payload."""
    func_count = int(metrics_data["func_count"])
    top5 = metrics_data["hotspots"][:5]
    if top5:
        summary = "; ".join(
            f"{h['file']}:{h['name']} (CRAP={h['crap']:.1f}, CC={h['cc']}, cov={h['cov'] * 100:.0f}%)"
            for h in top5
        )
        notes = [f"top hotspots: {summary}"]
    else:
        notes = ["no coverable functions measured under foundry/"]

    return {
        "schema": 1,
        "suite": "code-quality",
        "valid": func_count > 0,
        "sample_size": func_count,
        "metrics": {
            "line_coverage_pct": metrics_data["line_coverage_pct"],
            "crap_over_30": metrics_data["crap_over_30"],
            "crap_over_50": metrics_data["crap_over_50"],
            "max_crap": metrics_data["max_crap"],
            "mean_crap": metrics_data["mean_crap"],
            "cc_over_15": metrics_data["cc_over_15"],
        },
        "notes": notes,
    }


def format_report(metrics_data: dict, *, top: int = 15) -> str:
    """Format a human-readable coverage, CRAP, and hotspot report."""
    lines = [
        "=== Code Quality Probe (foundry/ pure-Python) ===",
        f"Functions measured : {metrics_data['func_count']}",
        f"Line coverage      : {metrics_data['line_coverage_pct']:.2f}%",
        f"CRAP >= 30         : {int(metrics_data['crap_over_30'])}",
        f"CRAP >= 50         : {int(metrics_data['crap_over_50'])}",
        f"Max CRAP           : {metrics_data['max_crap']:.2f}",
        f"Mean CRAP          : {metrics_data['mean_crap']:.2f}",
        f"CC >= 15           : {int(metrics_data['cc_over_15'])}",
    ]
    hotspots = metrics_data["hotspots"][: max(0, top)]
    if hotspots:
        lines.append("")
        lines.append(f"Top {len(hotspots)} CRAP hotspots:")
        lines.append(f"{'CRAP':>8}  {'CC':>4}  {'Cov':>6}  {'Stmts':>5}  Location")
        lines.append("-" * 72)
        for h in hotspots:
            lines.append(
                f"{h['crap']:8.2f}  {h['cc']:4d}  {h['cov'] * 100:5.1f}%  {h['stmts']:5d}  "
                f"{h['file']}:{h['lineno']} {h['name']}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute pure-Python coverage, McCabe complexity, and CRAP metrics for foundry/."
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print coverage/CRAP summary and top hotspot table to stdout.",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=15,
        help="Number of top CRAP hotspots to display in --report mode (default: 15).",
    )
    args = parser.parse_args(argv)

    out_env = os.environ.get("HARNESS_EVAL_OUT")
    if not args.report and not out_env:
        print(
            "error: HARNESS_EVAL_OUT is not set and --report was not passed. "
            "Set HARNESS_EVAL_OUT=<path> for eval mode or run with --report.",
            file=sys.stderr,
        )
        return 2

    root = Path(__file__).resolve().parents[1]
    try:
        cov_json = run_coverage(root)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    metrics_data = compute_quality_metrics(root, cov_json)
    if args.report:
        print(format_report(metrics_data, top=args.top))
    if out_env:
        payload = build_eval_payload(metrics_data)
        out_path = Path(out_env)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return 0 if metrics_data["func_count"] > 0 else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
