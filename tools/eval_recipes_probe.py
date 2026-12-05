"""Fast deterministic pure-Python recipe & anim-spec probe for agent-harness [[evals]]."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys


def main() -> int:
    out_env = os.environ.get("HARNESS_EVAL_OUT")
    if not out_env:
        print("HARNESS_EVAL_OUT is not set", file=sys.stderr)
        return 2

    root = Path(__file__).resolve().parents[1]
    recipes = sorted(root.glob("examples/*/*.json"))
    passed = 0
    failed_names: list[str] = []
    for rec in recipes:
        proc = subprocess.run(
            [sys.executable, "-m", "foundry", "check", str(rec)],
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
            [sys.executable, "-m", "foundry", "anim", str(anim_spec), "--check"],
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
