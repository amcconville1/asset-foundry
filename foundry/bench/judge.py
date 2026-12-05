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
    return strip_rows(label, [views], out, cell_h=cell_h)


def strip_rows(label: str, rows: list[list[Path]], out: Path, cell_h: int = 280) -> Path:
    """One candidate's neutral views laid out in one or more horizontal rows under its letter."""
    from PIL import Image, ImageDraw  # optional dependency, like the sheet

    rendered_rows = []
    for row in rows:
        cells = []
        for path in row:
            im = Image.open(path).convert("RGBA")
            bg = Image.new("RGBA", im.size, (214, 216, 220, 255))
            bg.alpha_composite(im)
            cells.append(bg.convert("RGB").resize((max(1, round(im.width * cell_h / im.height)), cell_h)))
        rendered_rows.append(cells)
    pad, tag = 10, 30
    max_w = max(sum(c.width + pad for c in r) + pad for r in rendered_rows)
    total_h = tag + len(rendered_rows) * (cell_h + pad)
    sheet = Image.new("RGB", (max_w, total_h), (245, 245, 247))
    ImageDraw.Draw(sheet).text((pad, 8), label, fill=(20, 20, 24))
    y = tag
    for cells in rendered_rows:
        x = pad
        for cell in cells:
            sheet.paste(cell, (x, y))
            x += cell.width + pad
        y += cell_h + pad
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


def _means(scores: dict[str, list[float]]) -> tuple[dict[str, float], int, float | None]:
    """(mean per criterion, passes counted, mean of those means) for one run's collected scores."""
    means = {c: round(sum(v) / len(v), 2) for c, v in scores.items() if v}
    return (means, max((len(v) for v in scores.values()), default=0),
            round(sum(means.values()) / len(means), 2) if means else None)


def unblind(passes: list[dict], criteria: list[str]) -> dict[str, dict]:
    """passes: [{"labels": {letter: run_id}, "result": judge JSON}], each optionally naming its
    `judge` and that judge's `family`. Returns per run the mean of each criterion over every
    pass, the mean of those (`quality`, 0-10), and the notes it drew; when passes name their
    judges, also `by_judge`: {name: {"family", "criteria", "passes", "quality"}}, the same
    means taken over that judge's passes alone."""
    per_run: dict[str, dict] = {}
    named = any("judge" in p for p in passes)
    for p in passes:
        for letter, rid in p["labels"].items():
            got = p["result"]["scores"][letter]
            slot = per_run.setdefault(rid, {"scores": {c: [] for c in criteria}, "notes": [], "by_judge": {}})
            mine = None
            if named:
                mine = slot["by_judge"].setdefault(p.get("judge", ""), {"family": p.get("family", ""),
                                                                        "scores": {c: [] for c in criteria}})
            for c in criteria:
                if isinstance(got.get(c), (int, float)) and not isinstance(got.get(c), bool):
                    slot["scores"][c].append(float(got[c]))
                    if mine is not None:
                        mine["scores"][c].append(float(got[c]))
            note = (p["result"].get("notes") or {}).get(letter)
            if note:
                slot["notes"].append(note)
    out = {}
    for rid, slot in per_run.items():
        means, n, quality = _means(slot["scores"])
        out[rid] = {"criteria": means, "passes": n, "quality": quality, "notes": slot["notes"]}
        if named:
            out[rid]["by_judge"] = {}
            for name, j in slot["by_judge"].items():
                j_means, j_n, j_quality = _means(j["scores"])
                out[rid]["by_judge"][name] = {"family": j["family"], "criteria": j_means, "passes": j_n,
                                              "quality": j_quality}
    return out


def cross_family_quality(judged: dict | None, builder_family: str) -> float | None:
    """Mean quality over the judges outside the builder's model family (judges with no family
    are left out too, as they might be the same); every judge when the builder's family is unknown."""
    by_judge = (judged or {}).get("by_judge")
    if not isinstance(by_judge, dict):
        return None
    qs = [j["quality"] for j in by_judge.values() if j.get("quality") is not None
          and (not builder_family or (j.get("family") and j["family"] != builder_family))]
    return round(sum(qs) / len(qs), 2) if qs else None


def _ranks(values: list[float]) -> list[float]:
    """1-based ranks, tied values sharing the mean of their ranks."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(a: list[float], b: list[float]) -> float | None:
    """Spearman rank correlation (Pearson over average ranks); None when either side never varies."""
    ra, rb = _ranks(a), _ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    va, vb = sum((x - ma) ** 2 for x in ra), sum((y - mb) ** 2 for y in rb)
    if va == 0 or vb == 0:
        return None
    return sum((x - ma) * (y - mb) for x, y in zip(ra, rb)) / (va * vb) ** 0.5


def pairwise_agreement(rows: list[dict]) -> list[dict]:
    """How far each pair of named judges agree on run quality, over the runs both scored (two or
    more): mean absolute difference and Spearman rank correlation."""
    quality: dict[str, dict[int, float]] = {}
    for i, row in enumerate(rows):
        by_judge = (row.get("judged") or {}).get("by_judge")
        if not isinstance(by_judge, dict):
            continue
        for name, j in by_judge.items():
            if j.get("quality") is not None:
                quality.setdefault(name, {})[i] = float(j["quality"])
    out = []
    names = sorted(quality)
    for x, a in enumerate(names):
        for b in names[x + 1:]:
            common = sorted(set(quality[a]) & set(quality[b]))
            if len(common) < 2:
                continue
            qa, qb = [quality[a][i] for i in common], [quality[b][i] for i in common]
            out.append({"judge_a": a, "judge_b": b, "n": len(common),
                        "mae": sum(abs(p - q) for p, q in zip(qa, qb)) / len(common), "spearman": spearman(qa, qb)})
    return out
