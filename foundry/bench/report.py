"""Rolls run rows up into the answer: per agent and arm, what a delivered asset cost and how
good it was, and each arm against the baseline arm. Appends one ledger line per report so
the same suite can be compared across versions of the foundry."""

from __future__ import annotations

import json
import statistics
import subprocess
import time
from pathlib import Path

METRICS = [("cost_usd", "cost $", 2), ("tokens_total", "tokens", 0), ("tokens_output", "output tok", 0),
           ("minutes", "minutes", 1), ("turns", "turns", 0), ("tool_errors", "tool errors", 0),
           ("looks", "looks", 0), ("quality", "quality /10", 2)]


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
    }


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


def _cell(value, digits: int) -> str:
    if value is None:
        return "-"
    return f"{value:,.{digits}f}"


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
    lines += ["", "## Runs", "", "| run | delivered | limits ok | cost $ | tokens | minutes | turns | tool errors | quality |", "|---|---|---|---|---|---|---|---|---|"]
    for r in map(flat, rows):
        lines.append(f"| {r['id']}{'' if r['clean'] else ' (contaminated)'} | {'yes' if r['delivered'] else 'no'} | "
                     f"{'yes' if r['limits_ok'] else 'no'} | {_cell(r['cost_usd'], 2)} | {_cell(r['tokens_total'], 0)} | "
                     f"{_cell(r['minutes'], 1)} | {_cell(r['turns'], 0)} | {_cell(r['tool_errors'], 0)} | {_cell(r['quality'], 2)} |")
    n = min((a["delivered"] for a in aggs), default=0)
    if n < 3:
        lines += ["", f"**Small sample:** the thinnest group has {n} delivered run(s). Treat differences as a "
                      "hint, not a result; three or more cases with repeats are needed to trust a ratio."]
    return "\n".join(lines) + "\n"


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
