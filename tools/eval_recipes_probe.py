"""Fast deterministic recipe & anim-spec probe for agent-harness [[evals]]."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys


def resolve_foundry_cmd(root: Path) -> list[str]:
    env_bin = os.environ.get("FOUNDRY_BIN", "").strip()
    if env_bin:
        p = Path(env_bin)
        if not p.is_absolute():
            cand = (root / p).resolve()
            if cand.is_file():
                return [str(cand)]
        return [env_bin]
    names = ("foundry.exe", "foundry") if os.name == "nt" else ("foundry", "foundry.exe")
    for profile in ("debug", "release"):
        for name in names:
            cand = root / "target" / profile / name
            if cand.is_file():
                return [str(cand)]
    return ["foundry"]


def main() -> int:
    out_env = os.environ.get("HARNESS_EVAL_OUT")
    if not out_env:
        print("HARNESS_EVAL_OUT is not set", file=sys.stderr)
        return 2

    root = Path(__file__).resolve().parents[1]
    cmd_prefix = resolve_foundry_cmd(root)
    recipes = sorted(root.glob("examples/*/*.json"))
    passed = 0
    failed_names: list[str] = []
    for rec in recipes:
        proc = subprocess.run(
            [*cmd_prefix, "check", str(rec)],
            cwd=root,
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            passed += 1
        else:
            failed_names.append(rec.relative_to(root).as_posix())

    anim_spec = root / "examples" / "anim_basic.json"
    anim_ok = 0
    if anim_spec.is_file():
        proc = subprocess.run(
            [*cmd_prefix, "anim", str(anim_spec), "--check"],
            cwd=root,
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            anim_ok = 1
        else:
            failed_names.append("examples/anim_basic.json")

    total = len(recipes) + (1 if anim_spec.is_file() else 0)
    payload = {
        "schema": 1,
        "suite": "recipes-probe",
        "valid": total > 0,
        "sample_size": total,
        "metrics": {
            "specs_passed": float(passed + anim_ok),
            "specs_failed": float(len(failed_names)),
        },
        "notes": [f"checked {total} example specs" + (f"; failed: {', '.join(failed_names)}" if failed_names else "")],
    }
    Path(out_env).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
