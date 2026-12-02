"""Blind judging. Candidates for one case go on a board beside the reference under shuffled
letters, so a judge never knows which arm or agent made which. The judge is any command
that reads a JSON payload on stdin and prints JSON scores (the same contract as the style
critic); run it several passes with different shuffles and average."""

from __future__ import annotations

import json
import random
import string
import subprocess
from pathlib import Path


def blind(run_ids: list[str], seed: int) -> dict[str, str]:
    """{letter: run_id}, shuffled the same way for the same seed."""
    ids = sorted(run_ids)
    random.Random(seed).shuffle(ids)
    return {string.ascii_uppercase[i]: rid for i, rid in enumerate(ids)}


def strip(label: str, views: list[Path], out: Path, cell_h: int = 560) -> Path:
    """One candidate's neutral views side by side under its letter: what a judge looks at."""
    from PIL import Image, ImageDraw  # optional dependency, like the sheet

    cells = []
    for path in views:
        im = Image.open(path).convert("RGBA")
        bg = Image.new("RGBA", im.size, (214, 216, 220, 255))
        bg.alpha_composite(im)
        cells.append(bg.convert("RGB").resize((max(1, round(im.width * cell_h / im.height)), cell_h)))
    pad, tag = 10, 30
    sheet = Image.new("RGB", (sum(c.width + pad for c in cells) + pad, cell_h + tag + pad), (245, 245, 247))
    ImageDraw.Draw(sheet).text((pad, 8), label, fill=(20, 20, 24))
    x = pad
    for cell in cells:
        sheet.paste(cell, (x, tag))
        x += cell.width + pad
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def board(images: list[Path], out: Path) -> Path:
    """Stack images (the reference, then each strip) into one sheet for a person to scan."""
    from PIL import Image

    ims = [Image.open(p).convert("RGB") for p in images]
    sheet = Image.new("RGB", (max(i.width for i in ims), sum(i.height for i in ims)), (245, 245, 247))
    y = 0
    for im in ims:
        sheet.paste(im, (0, y))
        y += im.height
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def ask(cmd: str, payload: dict, cwd: Path, timeout: float = 900.0) -> dict:
    """Run the judge. It must print {"scores": {letter: {criterion: 0-10}}, ...} for every letter."""
    proc = subprocess.run(cmd, shell=True, cwd=cwd, input=json.dumps(payload), capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"judge failed (exit {proc.returncode}): {(proc.stderr or proc.stdout).strip()[-300:]}")
    try:
        res = json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"judge did not print valid JSON: {e}") from e
    scores = res.get("scores")
    missing = [k for k in payload["candidates"] if not isinstance(scores, dict) or k not in scores]
    if missing:
        raise RuntimeError(f"judge JSON needs 'scores' for every candidate; missing {missing}")
    return res


def unblind(passes: list[dict], criteria: list[str]) -> dict[str, dict]:
    """passes: [{"labels": {letter: run_id}, "result": judge JSON}]. Returns per run the mean
    of each criterion, the mean of those (`quality`, 0-10), and the notes it drew."""
    per_run: dict[str, dict] = {}
    for p in passes:
        for letter, rid in p["labels"].items():
            got = p["result"]["scores"][letter]
            slot = per_run.setdefault(rid, {"scores": {c: [] for c in criteria}, "notes": []})
            for c in criteria:
                if isinstance(got.get(c), (int, float)):
                    slot["scores"][c].append(float(got[c]))
            note = (p["result"].get("notes") or {}).get(letter)
            if note:
                slot["notes"].append(note)
    out = {}
    for rid, slot in per_run.items():
        means = {c: round(sum(v) / len(v), 2) for c, v in slot["scores"].items() if v}
        out[rid] = {"criteria": means, "passes": max((len(v) for v in slot["scores"].values()), default=0),
                    "quality": round(sum(means.values()) / len(means), 2) if means else None,
                    "notes": slot["notes"]}
    return out
