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


def prompt(payload: dict) -> str:
    letters = ", ".join(f"`{name}` ({letter})" for letter, name in payload["candidates"].items())
    criteria = "\n".join(f"- {c}: {MEANING.get(c, c)}" for c in payload["criteria"])
    views = payload.get("views", [])
    if views and str(views[0]).startswith("anim_"):
        intro = (
            "You are judging 3D humanoid animation clips that were each built to match one reference motion strip.\n"
            f"Open the reference `{payload['reference']}` and every candidate strip: {letters}. They are in the "
            "current folder. Each candidate image shows 6 evenly spaced frames across the delivered animation "
            "(top row: 3/4 view, bottom row: side view) rendered from the same fixed cameras and lights.\n\n"
        )
    else:
        intro = (
            "You are judging 3D models that were each built to match one reference image.\n"
            f"Open the reference `{payload['reference']}` and every candidate strip: {letters}. They are in the "
            "current folder. Each strip shows one candidate from the same fixed cameras and lights, in this "
            f"order: {', '.join(views)} (clay is the form with no colour; posed is a bend test).\n\n"
        )
    return (
        intro +
        "Score every candidate from 0 to 10 on each criterion:\n" + criteria + "\n\n"
        "Anchors: 0 = unrelated or broken; 3 = the right kind of thing, few specifics; 5 = recognisably this "
        "design with clear misses; 8 = a close match with small notes; 10 = this design, nothing to add. "
        "Judge the asset/motion, not the background. Use the whole scale and score candidates against the reference, "
        "not against each other. You do not know who made which; do not guess.\n\n"
        "Reply with only this JSON and nothing else:\n"
        '{"scores": {"A": {"<criterion>": 0}}, "notes": {"A": "one sentence: the biggest miss"}, '
        '"ranking": ["best letter", "...", "worst letter"]}'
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
