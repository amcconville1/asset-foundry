"""Reference judge for `python -m foundry.bench ... score`: asks an agent CLI that can read
images to score blind candidates against the reference.

    cmd = 'python "{foundry}/bench/judges/agent_judge.py" --agent "my-agent --print --allow-read"'

The bench runs this in the pass folder (reference and one strip per letter are there) with
the payload on stdin. The agent command gets the prompt on stdin and must print its answer;
the first JSON object in that answer is the verdict. Any other judge works the same way:
read the payload, print {"scores": {letter: {criterion: 0-10}}, "notes": {letter: "..."}}.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

MEANING = {
    "silhouette": "the outline from each angle reads as the reference's outline",
    "proportions": "relative sizes of the main masses match the reference",
    "parts_present": "every distinct part or feature in the reference exists on the model",
    "materials": "colours, metal against cloth, and glowing areas match the reference",
    "mesh_quality": "the clay view is clean: no holes, spikes, floating or intersecting pieces",
    "pose_holds": "in the pose view the model bends without tearing, collapsing or leaving parts behind",
    "pose_silhouette": "key poses across the 6 frames match the reference poses and silhouette",
    "timing_and_arc": "progression, pacing, and limb/weapon sweep across frames 0..5 match the reference",
    "weight_and_balance": "hips, torso lean, and grounded feet read with natural weight and balance",
    "loop_or_settle": "looping clips close smoothly from frame 5 back to frame 0; one-shots settle cleanly",
    "rig_cleanliness": "mesh deforms cleanly without torn joints, collapsing limbs, or severe clipping",
    "overall": "how close this is to what a reviewer would accept as this design in 3D",
}


MODE_MEANINGS: dict[str, dict[str, str]] = {
    "revise": {
        "silhouette": "round 2 (bottom row) applies the requested change cleanly while keeping the unchanged region's silhouette identical to round 1 (top row)",
        "proportions": "round 2 matches the requested dimensional edits without distorting kept proportions from round 1",
        "parts_present": "every added or edited feature requested in the change is clearly present and every kept part from round 1 remains intact",
        "materials": "new or edited parts have believable, well-matched materials while kept parts match round 1",
        "overall": "how cleanly round 2 executes the revision brief while preserving round 1's kept regions and overall 3D quality",
    },
    "set": {
        "silhouette": "every row's asset has a clear, readable silhouette fitting the brief and style family",
        "proportions": "proportions across every prop in the set are believable and match the brief",
        "parts_present": "all requested props and key features described in the brief are present across all rows",
        "materials": "all rows share a cohesive palette, material finish, and style family anchored to the reference",
        "overall": "how well all rows work together as one shippable, cohesive multi-asset set",
    },
    "variants": {
        "silhouette": "the rows present genuinely distinct silhouettes from each other while still reading as one design family",
        "proportions": "each variant has distinct, well-balanced proportions suited to its take",
        "parts_present": "each variant includes purposeful structural details fitting the brief rather than trivial swaps",
        "materials": "variants share the reference's palette and material language consistently across the round",
        "overall": "how strong and diverse this round of variants is for a reviewer choosing candidates",
    },
}

DEFAULT_TAIL = (
    "Anchors: 0 = unrelated or broken; 3 = the right kind of thing, few specifics; 5 = recognisably this "
    "design with clear misses; 8 = a close match with small notes; 10 = this design, nothing to add. "
    "Judge the asset/motion, not the background. Use the whole scale and score candidates against the reference, "
    "not against each other. You do not know who made which; do not guess.\n\n"
)

JSON_FORMAT = (
    "Reply with only this JSON and nothing else:\n"
    '{"scores": {"A": {"<criterion>": 0}}, "notes": {"A": "one sentence: the biggest miss"}, '
    '"ranking": ["best letter", "...", "worst letter"]}'
)


def _mode(payload: dict) -> str:
    views = payload.get("views", [])
    if views and str(views[0]).startswith("anim_"):
        return "anim"
    if payload.get("mode") == "revise" or payload.get("rows") == ["before", "after"]:
        return "revise"
    if payload.get("mode") in ("set", "variants"):
        return payload["mode"]
    return "single"


def prompt(payload: dict) -> str:
    letters = ", ".join(f"`{name}` ({letter})" for letter, name in payload["candidates"].items())
    views = payload.get("views", [])
    view_order = ", ".join(views)
    mode = _mode(payload)
    overrides = MODE_MEANINGS.get(mode, {})
    criteria = "\n".join(f"- {c}: {overrides.get(c, MEANING.get(c, c))}" for c in payload["criteria"])
    ref = payload["reference"]

    if mode == "anim":
        intro = (
            "You are judging 3D humanoid animation clips that were each built to match one reference motion strip.\n"
            f"Open the reference `{ref}` and every candidate strip: {letters}. They are in the "
            "current folder. Each candidate image shows 6 evenly spaced frames across the delivered animation "
            "(top row: 3/4 view, bottom row: side view) rendered from the same fixed cameras and lights.\n\n"
        )
        tail = DEFAULT_TAIL
    elif mode == "revise":
        brief_lines = [
            f"- {label}: {val}"
            for key, label in (("change", "Requested change"), ("keep", "Must keep unchanged"), ("note", "Case note"))
            if (val := str(payload.get(key) or "").strip())
        ]
        brief = ("Revision brief:\n" + "\n".join(brief_lines) + "\n\n") if brief_lines else ""
        intro = (
            "You are judging round-2 revisions of 3D models.\n"
            f"Open the case's design reference `{ref}` and every candidate strip: {letters}. They are in the "
            "current folder. Each candidate strip has two rows rendered from the same fixed cameras and lights: "
            "top row = Round 1 (`before`), bottom row = Round 2 (`after`). Every row shows the same fixed camera "
            f"columns in this order: {view_order} (clay is the form with no colour; posed is a bend test).\n\n"
            + brief
        )
        tail = (
            "Anchors: 0 = broken or ignores the revision brief; 3 = weak attempt with major misses or damaged kept "
            "parts; 5 = partial revision or noticeable drift in kept regions; 8 = cleanly applies the change while "
            "preserving kept regions with small notes; 10 = exact, clean revision with kept regions intact and "
            "nothing to add. Score how faithfully Round 2 (`after`) executed the revision relative to Round 1 "
            f"(`before`); do not penalize intentional requested edits for differing from `{ref}`. Judge the model, "
            "not the background. Use the whole scale and score each candidate on its own merits, not against the "
            "others. You do not know who made which; do not guess.\n\n"
        )
    elif mode == "set":
        count = payload.get("item_count")
        rows_desc = f"{count} rows, one row per delivered model" if count else "one row per delivered model"
        note = str(payload.get("note") or "").strip()
        brief = f"Set brief: {note}\n\n" if note else ""
        intro = (
            "You are judging multi-asset 3D prop sets built to share one style and material family.\n"
            f"Open the style/material anchor `{ref}` and every candidate strip: {letters}. They are in the "
            f"current folder. Each candidate strip shows a multi-asset set ({rows_desc}) rendered from the same fixed "
            f"cameras and lights, with every row showing the fixed camera columns in this order: {view_order} "
            "(clay is the form with no colour; posed is a bend test).\n\n"
            + brief
        )
        tail = (
            "Anchors: 0 = unrelated, broken, or missing the set; 3 = right theme, weak cohesion or major missing "
            "props; 5 = workable set with clear style, material, or completeness misses; 8 = strong, cohesive set "
            "fitting the brief with small notes; 10 = shippable, cohesive multi-asset set with nothing to add. "
            f"Evaluate all rows together as one cohesive set rather than grading only one row against `{ref}`. "
            "Judge the assets, not the background. Use the whole scale and score each candidate set on its own "
            "merits, not against the others. You do not know who made which; do not guess.\n\n"
        )
    elif mode == "variants":
        count = payload.get("item_count")
        rows_desc = f"{count} rows, one row per variant" if count else "one row per variant"
        note = str(payload.get("note") or "").strip()
        brief = f"Variant brief: {note}\n\n" if note else ""
        intro = (
            "You are judging rounds of distinct 3D design variants built within one style family.\n"
            f"Open the style/family anchor `{ref}` and every candidate strip: {letters}. They are in the "
            f"current folder. Each candidate strip shows a round of distinct variants ({rows_desc}) rendered from "
            f"the same fixed cameras and lights, with every row showing the fixed camera columns in this order: "
            f"{view_order} (clay is the form with no colour; posed is a bend test).\n\n"
            + brief
        )
        tail = (
            "Anchors: 0 = broken, unrelated, or identical duplicates; 3 = weak variation or breaks the style family; "
            "5 = recognisable family with modest variation or uneven quality; 8 = strong, genuinely distinct variants "
            "sharing the family's palette and quality with small notes; 10 = standout, diverse round of variants "
            "ready for reviewer selection. Reward distinct silhouettes across rows that stay in "
            f"`{ref}`'s palette and style family; never penalize intentional silhouette variation for differing from "
            f"`{ref}`'s single outline. Judge the models, not the background. Use the whole scale and score each "
            "candidate round on its own merits, not against the others. You do not know who made which; do not guess.\n\n"
        )
    else:
        intro = (
            "You are judging 3D models that were each built to match one reference image.\n"
            f"Open the reference `{ref}` and every candidate strip: {letters}. They are in the "
            "current folder. Each strip shows one candidate from the same fixed cameras and lights, in this "
            f"order: {view_order} (clay is the form with no colour; posed is a bend test).\n\n"
        )
        tail = DEFAULT_TAIL

    return (
        intro +
        "Score every candidate from 0 to 10 on each criterion:\n" + criteria + "\n\n"
        + tail
        + JSON_FORMAT
    )


def first_json(text: str) -> dict:
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            depth += (text[i] == "{") - (text[i] == "}")
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    break
        start = text.find("{", start + 1)
    raise ValueError("the agent's answer held no JSON object")


def main() -> int:
    ap = argparse.ArgumentParser(description="Blind judge that asks an agent CLI.")
    ap.add_argument("--agent", required=True, help="command that reads a prompt on stdin and prints an answer")
    ap.add_argument("--timeout", type=float, default=600.0)
    args = ap.parse_args()
    payload = json.load(sys.stdin)
    text = prompt(payload)
    if "{prompt}" in args.agent:
        # Pass prompt via a file in cwd so shell quoting never breaks on newlines/quotes
        from pathlib import Path
        pfile = Path("_judge_prompt.txt")
        pfile.write_text(text, encoding="utf-8")
        cmd = args.agent.replace("{prompt}", "Read _judge_prompt.txt and follow its instructions exactly.")
        proc = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=args.timeout)
        pfile.unlink(missing_ok=True)
    else:
        proc = subprocess.run(args.agent, shell=True, input=text, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=args.timeout)
    if proc.returncode != 0:
        print(f"agent failed (exit {proc.returncode}): {(proc.stderr or proc.stdout)[-300:]}", file=sys.stderr)
        return 1
    try:
        verdict = first_json(proc.stdout)
    except ValueError as e:
        print(f"{e}: {proc.stdout[-300:]}", file=sys.stderr)
        return 1
    print(json.dumps(verdict))
    return 0


if __name__ == "__main__":
    sys.exit(main())
