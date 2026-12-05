"""Rolls run rows up into the answer: per agent and arm, what a delivered asset cost and how
good it was, and each arm against the baseline arm. Appends one ledger line per report so
the same suite can be compared across versions of the foundry."""

from __future__ import annotations

import importlib.util
import json
import random
import statistics
import subprocess
import time
from pathlib import Path

from .judge import pairwise_agreement

METRICS = [("cost_usd", "cost $", 2), ("tokens_total", "tokens", 0), ("tokens_output", "output tok", 0),
           ("minutes", "minutes", 1), ("turns", "turns", 0), ("tool_errors", "tool errors", 0),
           ("looks", "looks", 0), ("quality", "quality /10", 2), ("truth_iou", "truth IoU", 2)]


def flat(row: dict) -> dict:
    """One run as flat numbers (None where unknown)."""
    u, t = row.get("usage") or {}, row.get("timing") or {}
    seconds = u.get("seconds") or t.get("seconds")
    tok = u.get("tokens") or {}
    return {
        "id": row["id"], "case": row["case"], "arm": row["arm"], "agent": row["agent"], "repeat": row["repeat"],
        "delivered": bool(row.get("delivered")), "limits_ok": bool(row.get("limits_ok")),
        "clean": not (u.get("forbidden") or []),
        "cost_usd": u.get("cost_usd"), "tokens_total": tok.get("total") or None, "tokens_output": tok.get("output") or None,
        "minutes": round(seconds / 60, 1) if seconds else None, "turns": u.get("turns"),
        "tool_errors": u.get("tool_errors"), "looks": u.get("looks"),
        "quality": (row.get("judged") or {}).get("quality"),
        "cross_family_quality": (row.get("judged") or {}).get("cross_family_quality"),
        "truth_iou": (row.get("truth_iou") or {}).get("mean"),
        **revision(row), **multi(row, u.get("cost_usd")),
    }


def multi(row: dict, cost) -> dict:
    """A set or variants run: models delivered, the set's consistency, the variants' distinct count."""
    sm, vm = row.get("set_metrics") or {}, row.get("variant_metrics") or {}
    distinct = vm.get("distinct_valid")
    return {"items_delivered": len(row["items"]) if isinstance(row.get("items"), list) else None,
            "set_lab_dist": sm.get("mean_lab_dist"), "set_tri_cv": sm.get("tri_density_cv"),
            "set_floor_passed": sm.get("floor_passed"), "distinct_valid": distinct,
            "variants_valid": vm.get("valid"), "mean_distinctness": vm.get("mean_distinctness"),
            "variants_floor_passed": vm.get("floor_passed"),
            "cost_per_distinct_variant": round(cost / distinct, 4) if cost is not None and distinct else None}


def revision(row: dict) -> dict:
    """A round-2 run's cost against its round-1 run, and how much of what it was told to keep it kept."""
    r1, r2 = row.get("r1_cost_usd"), (row.get("usage") or {}).get("cost_usd")
    keep = row.get("preservation") or {}
    return {"r1_cost_usd": r1,
            "r1_plus_r2_cost": round(r1 + r2, 4) if r1 is not None and r2 is not None else None,
            "r2_over_r1_ratio": round(r2 / r1, 2) if r1 is not None and r1 > 0 and r2 is not None else None,
            "mean_mask_iou": keep.get("mean_mask_iou"), "mean_rgb_l1": keep.get("mean_rgb_l1")}


def _median(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def aggregate(rows: list[dict]) -> list[dict]:
    """Medians per (agent, arm) over runs that delivered and stayed inside their arm's rules."""
    groups: dict[tuple, list[dict]] = {}
    for r in map(flat, rows):
        groups.setdefault((r["agent"], r["arm"]), []).append(r)
    out = []
    for (agent, arm), rs in sorted(groups.items()):
        good = [r for r in rs if r["delivered"] and r["clean"]]
        agg = {"agent": agent, "arm": arm, "runs": len(rs), "delivered": sum(r["delivered"] for r in rs),
               "limits_ok": sum(r["limits_ok"] for r in rs), "contaminated": sum(not r["clean"] for r in rs)}
        for key, _, _ in METRICS:
            agg[key] = _median([r[key] for r in good])
        out.append(agg)
    return out


def versus(aggs: list[dict], baseline: str | None) -> list[dict]:
    """Each other arm against the baseline arm, per agent: ratios for costs, difference for quality."""
    if not baseline:
        return []
    by = {(a["agent"], a["arm"]): a for a in aggs}
    out = []
    for (agent, arm), a in sorted(by.items()):
        base = by.get((agent, baseline))
        if arm == baseline or not base:
            continue
        d = {"agent": agent, "arm": arm, "baseline": baseline}
        for key in ("cost_usd", "tokens_total", "tokens_output", "minutes", "turns"):
            d[key + "_ratio"] = round(a[key] / base[key], 2) if a[key] and base[key] else None
        d["quality_diff"] = round(a["quality"] - base["quality"], 2) if a["quality"] is not None and base["quality"] is not None else None
        out.append(d)
    return out


RATIOS = ("cost_usd", "tokens_total", "tokens_output", "minutes", "turns")


def _good(rows: list[dict]) -> list[dict]:
    return [r for r in map(flat, rows) if r["delivered"] and r["clean"]]


def spread(rows: list[dict]) -> list[dict]:
    """(min, max) per metric and (agent, arm) over runs that delivered and stayed clean; None where unknown."""
    groups: dict[tuple, list[dict]] = {(r["agent"], r["arm"]): [] for r in map(flat, rows)}
    for r in _good(rows):
        groups[(r["agent"], r["arm"])].append(r)
    out = []
    for (agent, arm), rs in sorted(groups.items()):
        s = {"agent": agent, "arm": arm}
        for key, _, _ in METRICS:
            values = [r[key] for r in rs if r[key] is not None]
            s[key] = (min(values), max(values)) if values else None
        out.append(s)
    return out


def thinnest_cell(rows: list[dict]) -> int:
    """The fewest delivered, clean runs in any (case, agent, arm) cell present in rows; 0 for no rows."""
    cells: dict[tuple, int] = {}
    for r in map(flat, rows):
        key = (r["case"], r["agent"], r["arm"])
        cells[key] = cells.get(key, 0) + (r["delivered"] and r["clean"])
    return min(cells.values(), default=0)


def _summary(values: list[float], rng: random.Random, resamples: int) -> dict | None:
    """Median, [min, max] and a case-resampled 95% bootstrap CI of the median (None under 2 cases)."""
    if not values:
        return None
    ci = None
    if len(values) >= 2:
        boots = sorted(statistics.median(rng.choices(values, k=len(values))) for _ in range(resamples))
        ci = [round(boots[int(0.025 * (resamples - 1))], 2), round(boots[int(0.975 * (resamples - 1))], 2)]
    return {"median": round(statistics.median(values), 2), "range": [round(min(values), 2), round(max(values), 2)], "ci": ci}


def paired_versus(rows: list[dict], baseline: str | None, *, seed: int = 0, resamples: int = 2000) -> list[dict]:
    """Each other arm against the baseline arm, per agent, paired by case: per-case ratios (and the quality
    difference) of per-case medians, summarised as median, range and a bootstrap CI over cases."""
    if not baseline:
        return []
    cells: dict[tuple, list[dict]] = {}
    for r in _good(rows):
        cells.setdefault((r["agent"], r["arm"], r["case"]), []).append(r)
    med = {k: {key: _median([r[key] for r in rs]) for key in (*RATIOS, "quality")} for k, rs in cells.items()}
    rng = random.Random(seed)
    out = []
    for agent, arm in sorted({(a, b) for a, b, _ in med}):
        if arm == baseline:
            continue
        cases = sorted(c for a, b, c in med if (a, b) == (agent, arm) and (agent, baseline, c) in med)
        if not cases:
            continue
        d = {"agent": agent, "arm": arm, "baseline": baseline, "cases": len(cases)}
        pairs = [(med[(agent, arm, c)], med[(agent, baseline, c)]) for c in cases]
        for key in RATIOS:
            d[key + "_ratio"] = _summary([a[key] / b[key] for a, b in pairs if a[key] and b[key]], rng, resamples)
        d["quality_diff"] = _summary([a["quality"] - b["quality"] for a, b in pairs
                                      if a["quality"] is not None and b["quality"] is not None], rng, resamples)
        out.append(d)
    return out


def _cell(value, digits: int) -> str:
    if value is None:
        return "-"
    return f"{value:,.{digits}f}"


def _paired_cell(s: dict | None, fmt: str = "{:.2f}") -> str:
    if s is None:
        return "-"
    ci = "-" if s["ci"] is None else f"{fmt.format(s['ci'][0])}–{fmt.format(s['ci'][1])}"
    return f"{fmt.format(s['median'])} [{fmt.format(s['range'][0])}–{fmt.format(s['range'][1])}] CI {ci}"


def markdown(suite_name: str, rows: list[dict], baseline: str | None) -> str:
    aggs = aggregate(rows)
    lines = [f"# Bench report: {suite_name}", "",
             "Medians over runs that delivered a model and kept to their arm's rules.", "",
             "| agent | arm | runs | delivered | limits ok | " + " | ".join(label for _, label, _ in METRICS) + " |",
             "|---|---|---|---|---|" + "---|" * len(METRICS)]
    for a in aggs:
        lines.append(f"| {a['agent']} | {a['arm']} | {a['runs']} | {a['delivered']} | {a['limits_ok']} | "
                     + " | ".join(_cell(a[key], d) for key, _, d in METRICS) + " |")
    vs = versus(aggs, baseline)
    if vs:
        lines += ["", f"## Against `{baseline}` (1.00 = the same; below 1 is cheaper or faster)", "",
                  "| agent | arm | cost | tokens | output tok | minutes | turns | quality diff |", "|---|---|---|---|---|---|---|---|"]
        for d in vs:
            lines.append(f"| {d['agent']} | {d['arm']} | " + " | ".join(
                _cell(d[k], 2) for k in ("cost_usd_ratio", "tokens_total_ratio", "tokens_output_ratio", "minutes_ratio", "turns_ratio"))
                + f" | {'-' if d['quality_diff'] is None else format(d['quality_diff'], '+.2f')} |")
    lines += ["", "## Spread (min–max per group, same runs as the medians)", "",
              "| agent | arm | " + " | ".join(label for _, label, _ in METRICS) + " |", "|---|---|" + "---|" * len(METRICS)]
    for sp in spread(rows):
        lines.append(f"| {sp['agent']} | {sp['arm']} | " + " | ".join(
            "-" if sp[key] is None else f"{_cell(sp[key][0], d)}–{_cell(sp[key][1], d)}" for key, _, d in METRICS) + " |")
    pv = paired_versus(rows, baseline)
    if pv:
        lines += ["", f"## Paired by case against `{baseline}`", "",
                  "Per case, the arm's median run over the baseline's; shown as median [min–max] over cases, "
                  "then the 95% bootstrap CI resampling cases (- under two cases).", "",
                  "| agent | arm | cases | cost | tokens | output tok | minutes | turns | quality diff |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for d in pv:
            lines.append(f"| {d['agent']} | {d['arm']} | {d['cases']} | "
                         + " | ".join(_paired_cell(d[k + "_ratio"]) for k in RATIOS) + f" | {_paired_cell(d['quality_diff'], '{:+.2f}')} |")
    lines += ["", "## Runs", "", "| run | delivered | limits ok | cost $ | tokens | minutes | turns | tool errors | quality | truth IoU |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in map(flat, rows):
        lines.append(f"| {r['id']}{'' if r['clean'] else ' (contaminated)'} | {'yes' if r['delivered'] else 'no'} | "
                     f"{'yes' if r['limits_ok'] else 'no'} | {_cell(r['cost_usd'], 2)} | {_cell(r['tokens_total'], 0)} | "
                     f"{_cell(r['minutes'], 1)} | {_cell(r['turns'], 0)} | {_cell(r['tool_errors'], 0)} | {_cell(r['quality'], 2)} | "
                     f"{_cell(r['truth_iou'], 2)} |")
    if any(r.get("r1_id") or r.get("r1_cost_usd") is not None or r.get("preservation") for r in rows):
        lines += ["", "## Revision (round 2 against round 1)", "",
                  "Cost is round 1's run plus this one; the ratio is round 2's cost over round 1's. Mask IoU (1 = the "
                  "same silhouette) and RGB L1 (0 = the same colours) are measured inside the case's keep_region.", "",
                  "| run | R1 cost $ | R2 cost $ | R1+R2 cost $ | R2/R1 | mask IoU | RGB L1 |", "|---|---|---|---|---|---|---|"]
        for r in map(flat, rows):
            lines.append(f"| {r['id']} | {_cell(r['r1_cost_usd'], 2)} | {_cell(r['cost_usd'], 2)} | "
                         f"{_cell(r['r1_plus_r2_cost'], 2)} | {_cell(r['r2_over_r1_ratio'], 2)} | "
                         f"{_cell(r['mean_mask_iou'], 3)} | {_cell(r['mean_rgb_l1'], 3)} |")
    lines += multi_section(rows)
    lines += judges_section(rows)
    n = thinnest_cell(rows)
    if n < 3:
        lines += ["", f"**Small sample:** the thinnest (case, agent, arm) cell has {n} delivered run(s). Treat differences as a "
                      "hint, not a result; three or more cases with repeats are needed to trust a ratio."]
    return "\n".join(lines) + "\n"


def _yes(value) -> str:
    return "-" if value is None else ("yes" if value else "no")


def multi_section(rows: list[dict]) -> list[str]:
    """Per run, the set's consistency and the variants' distinctness; nothing for single-model suites."""
    lines = []
    if any(r.get("set_metrics") for r in rows):
        lines += ["", "## Set consistency", "",
                  "Lab dist is the mean palette distance between the set's models (0 = the same colours); tri CV is "
                  "how much triangles per metre vary (0 = the same density). Floor: every model met its limits and "
                  "the run's judged quality reached the suite's quality_floor.", "",
                  "| run | models | Lab dist | tri CV | floor |", "|---|---|---|---|---|"]
        for r in rows:
            if r.get("set_metrics"):
                f = flat(r)
                lines.append(f"| {r['id']} | {_cell(f['items_delivered'], 0)} | {_cell(f['set_lab_dist'], 2)} | "
                             f"{_cell(f['set_tri_cv'], 3)} | {_yes(f['set_floor_passed'])} |")
    if any(r.get("variant_metrics") for r in rows):
        lines += ["", "## Variants", "",
                  "Valid variants met their limits; distinct valid ones differ in silhouette from every one kept "
                  "before them (under any quarter turn). A run under the quality floor keeps no distinct variants.", "",
                  "| run | valid | distinct valid | cost / distinct | mean distinctness | floor |",
                  "|---|---|---|---|---|---|"]
        for r in rows:
            if r.get("variant_metrics"):
                f = flat(r)
                lines.append(f"| {r['id']} | {_cell(f['variants_valid'], 0)} | {_cell(f['distinct_valid'], 0)} | "
                             f"{_cell(f['cost_per_distinct_variant'], 2)} | {_cell(f['mean_distinctness'], 2)} | "
                             f"{_yes(f['variants_floor_passed'])} |")
    return lines


def _by_judge(row: dict) -> dict:
    by = (row.get("judged") or {}).get("by_judge")
    return by if isinstance(by, dict) else {}


def judges_section(rows: list[dict]) -> list[str]:
    """Per named judge, median quality per (agent, arm) beside the cross-family median, then how
    far each pair of judges agree. Nothing when no row was scored by named judges."""
    if not any(_by_judge(r) for r in rows):
        return []
    names = sorted({name for r in rows for name in _by_judge(r)})
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        f = flat(r)
        if f["delivered"] and f["clean"]:
            groups.setdefault((f["agent"], f["arm"]), []).append(r)
    lines = ["", "## Judges", "",
             "Median quality per judge over the same runs as the medians above; x-family leaves out judges "
             "of the building agent's own model family.", "",
             "| agent | arm | " + " | ".join(names) + " | x-family |", "|---|---|" + "---|" * (len(names) + 1)]
    for (agent, arm), rs in sorted(groups.items()):
        cells = [_cell(_median([_by_judge(r).get(n, {}).get("quality") for r in rs]), 2) for n in names]
        xf = _cell(_median([flat(r)["cross_family_quality"] for r in rs]), 2)
        lines.append(f"| {agent} | {arm} | " + " | ".join(cells) + f" | {xf} |")
    pairs = pairwise_agreement(rows)
    lines += ["", "Agreement between judges over the runs both scored: mean absolute difference in quality "
                  "(0 = the same) and Spearman rank correlation (1 = the same order).", "",
              "| judge_a | judge_b | n | MAE | Spearman |", "|---|---|---|---|---|"]
    lines += [f"| {p['judge_a']} | {p['judge_b']} | {p['n']} | {_cell(p['mae'], 2)} | {_cell(p['spearman'], 2)} |"
              for p in pairs]
    if not pairs:
        lines.append("| - | - | 0 | - | - |")
    return lines


# What `report --publish` keeps of a results row: numbers and checks, never notes, errors,
# transcripts or paths. A key not listed here is dropped.
PUBLISH_ROW_KEYS = ("id", "case", "arm", "agent", "repeat", "delivered", "limits_ok", "limits", "stats",
                    "truth_iou", "preservation", "r1_id", "r1_cost_usd", "r1_plus_r2_cost", "r2_over_r1_ratio",
                    "usage", "timing", "judged", "items", "set_metrics", "variant_metrics")
PUBLISH_ITEM_KEYS = ("path", "score_dir", "stats", "limits", "limits_ok")
PUBLISH_TIMING_KEYS = ("seconds", "exit", "timed_out")
PUBLISH_USAGE_KEYS = ("finished", "cost_usd", "seconds", "api_seconds", "turns", "tokens", "tool_calls",
                      "tool_errors", "looks", "forbidden")
PUBLISH_JUDGED_KEYS = ("criteria", "passes", "quality", "by_judge", "cross_family_quality")   # never the judges' notes
PUBLISH_BY_JUDGE_KEYS = ("family", "criteria", "passes", "quality")
REDACTED = "<redacted>"
_CHECK_PRIVATE = Path(__file__).resolve().parents[2] / "tools" / "check_private.py"


def _private_patterns():
    """HOME_PATH, EMAIL and ALLOWED_EMAIL from the repo's own pre-commit check, so a published
    file is held to exactly the rules that check enforces."""
    if not _CHECK_PRIVATE.is_file():
        raise FileNotFoundError(f"{_CHECK_PRIVATE} not found; publish from a checkout of the foundry repo")
    spec = importlib.util.spec_from_file_location("_foundry_check_private", _CHECK_PRIVATE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.HOME_PATH, mod.EMAIL, mod.ALLOWED_EMAIL


def _pick(obj, keys):
    return {k: obj[k] for k in keys if k in obj} if isinstance(obj, dict) else obj


def scrub_results(payload: dict, *, root: Path | None = None) -> dict:
    """A copy of results.json fit to publish: the same {"suite", "rows"} shape, each row cut to
    the allowlisted keys (dropping friction, error and the judges' notes), and every string left
    with `root` written as `<foundry>`, home-folder paths and non-no-reply emails as `<redacted>`."""
    home, email, allowed = _private_patterns()
    roots = sorted({str(root), Path(root).as_posix()}, key=len, reverse=True) if root is not None else []

    def clean(value):
        if isinstance(value, str):
            for r in roots:
                value = value.replace(r, "<foundry>")
            value = home.sub(REDACTED, value)
            return email.sub(lambda m: m.group(0) if allowed.search(m.group(0)) else REDACTED, value)
        if isinstance(value, dict):
            return {clean(k): clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        return value

    rows = []
    for row in payload.get("rows", []):
        kept = _pick(row, PUBLISH_ROW_KEYS)
        for key, keys in (("timing", PUBLISH_TIMING_KEYS), ("usage", PUBLISH_USAGE_KEYS), ("judged", PUBLISH_JUDGED_KEYS)):
            if key in kept:
                kept[key] = _pick(kept[key], keys)
        if isinstance(kept.get("items"), list):  # paths are relative to the run folder; anything else is cut
            kept["items"] = [_pick(it, PUBLISH_ITEM_KEYS) for it in kept["items"]]
        by_judge = (kept.get("judged") or {}).get("by_judge")
        if isinstance(by_judge, dict):
            kept["judged"]["by_judge"] = {name: _pick(j, PUBLISH_BY_JUDGE_KEYS) for name, j in by_judge.items()}
        rows.append(clean(kept))
    return {"suite": clean(payload.get("suite")), "rows": rows}


def foundry_rev(root: Path) -> str:
    """The foundry commit this ran against, marked when the tree had uncommitted changes."""
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True).stdout.strip()
        return (rev or "unknown") + ("+dirty" if dirty else "")
    except OSError:
        return "unknown"


def append_ledger(path: Path, suite_name: str, rows: list[dict], baseline: str | None, rev: str) -> dict:
    aggs = aggregate(rows)
    entry = {"suite": suite_name, "date": time.strftime("%Y-%m-%d"), "foundry_rev": rev, "runs": len(rows),
             "groups": aggs, "versus": versus(aggs, baseline)}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry
