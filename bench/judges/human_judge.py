"""A person as a bench judge: their blind scores count like any other judge's.

    [judges.ana]
    cmd = 'python "{foundry}/bench/judges/human_judge.py" --verdicts "{suite}/verdicts"'
    family = "human"

The bench runs this in the pass folder with the payload on stdin. The first time, there is
no verdict yet: it writes a blank one at `<verdicts>/<case>/<pass>.json`, says so, and exits
1, so the bench scores with the other judges and leaves this one out. Open `board.png` in the
pass folder, fill in a 0-10 score for every letter and criterion (notes are optional), and
run `score` again. A verdict carries the board's `labels_sha`; when a later run reshuffles
the board, the old verdict is refused rather than applied to the wrong candidates.

`--verdicts` may also name one .json file, used for every case and pass.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def template(payload: dict, pass_name: str) -> dict:
    return {"case": payload["case"], "pass": pass_name, "board": "board.png",
            "labels_sha": payload.get("labels_sha"),
            "scores": {letter: {c: None for c in payload["criteria"]} for letter in payload["candidates"]},
            "notes": {letter: "" for letter in payload["candidates"]}}


def problems(verdict: dict, payload: dict) -> list[str]:
    """What keeps a filled-in verdict from being used; empty when it is complete and for this board."""
    if "labels_sha" in payload and verdict.get("labels_sha") != payload["labels_sha"]:
        return [f"labels_sha {verdict.get('labels_sha')!r} does not match this board's {payload['labels_sha']!r}: "
                "the verdict is stale (the board was reshuffled since it was written); delete it and score "
                "again to get a fresh template for the new board"]
    scores = verdict.get("scores") if isinstance(verdict.get("scores"), dict) else {}
    bad = []
    for letter in payload["candidates"]:
        got = scores.get(letter) if isinstance(scores.get(letter), dict) else {}
        for c in payload["criteria"]:
            v = got.get(c)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 10:
                bad.append(f"{letter}.{c} = {json.dumps(v)}")
    return [f"every candidate needs a number 0-10 for every criterion; not yet: {', '.join(bad)}"] if bad else []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--verdicts", required=True, help="folder of <case>/<pass>.json verdicts, or one .json file")
    args = ap.parse_args(argv)
    payload = json.load(sys.stdin)
    pass_name = Path.cwd().name
    where = Path(args.verdicts)
    path = where if where.suffix.lower() == ".json" else where / payload["case"] / f"{pass_name}.json"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(template(payload, pass_name), indent=1), encoding="utf-8")
        print(f"human judge: no verdict yet; fill in {path.resolve()} while looking at "
              f"{(Path.cwd() / 'board.png').resolve()}, then score again", file=sys.stderr)
        return 1
    try:
        verdict = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        print(f"human judge: {path} is not valid JSON: {e}", file=sys.stderr)
        return 1
    if not isinstance(verdict, dict):
        print(f"human judge: {path} must hold one JSON object like the template", file=sys.stderr)
        return 1
    found = problems(verdict, payload)
    if found:
        print(f"human judge: {path}: " + "; ".join(found), file=sys.stderr)
        return 1
    print(json.dumps(verdict))
    return 0


if __name__ == "__main__":
    sys.exit(main())
