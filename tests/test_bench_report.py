"""Bench reporting: medians, versus, paired_versus, spread, thinnest_cell, revision costs, scrub/publish, and ledger."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from _bench_helpers import (
    FAKE_EMAIL,
    FAKE_HOME,
    PRIVATE_BITS,
    SUITE,
    check_private_mod,
    make_suite,
    row,
)
from foundry.bench import __main__ as bench_cli, report


def _publish_fixture(tmp_path: Path, source: bool = True):
    path = make_suite(tmp_path, SUITE.replace("repeats = 2", "repeats = 1"))
    if source:
        (path.parent / "cases" / "sword" / "SOURCE.md").write_text("Made by hand. CC0-1.0.\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    r = {
        "id": "sword-foundry-small-r1",
        "case": "sword",
        "arm": "foundry",
        "agent": "small",
        "repeat": 1,
        "delivered": True,
        "limits_ok": True,
        "limits": [{"check": "max_tris", "ok": True, "value": 10}],
        "stats": {"tris": 10, "file": "model.glb", "framed_from": FAKE_HOME + "\\stats.json"},
        "truth_iou": None,
        "preservation": None,
        "usage": {
            "finished": True,
            "cost_usd": 1.5,
            "seconds": None,
            "turns": 4,
            "tokens": {"total": 100},
            "tool_calls": {"Bash": 2},
            "tool_errors": 0,
            "looks": 1,
            "forbidden": ["ran cat " + FAKE_HOME + "\\x"],
            "transcript": "raw text",
        },
        "timing": {"seconds": 600.0, "exit": 0, "timed_out": False, "cmd": "agent " + FAKE_HOME},
        "friction": "the private friction, mail " + FAKE_EMAIL,
        "error": "the private error",
        "judged": {"criteria": {"overall": 7.0}, "passes": 2, "quality": 7.0, "notes": ["the private judge note"]},
        "transcript_path": FAKE_HOME + "\\log.jsonl",
    }
    (out / "results.json").write_text(json.dumps({"suite": "demo", "rows": [r]}), encoding="utf-8")
    pdir = out / "judge" / "sword" / "pass1"
    pdir.mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(pdir / "board.png")
    (pdir / "stray.glb").write_bytes(b"glTF")
    (pdir / "payload.json").write_text("{}", encoding="utf-8")
    (out / "logs").mkdir()
    (out / "logs" / "sword-foundry-small-r1.jsonl").write_text("{}", encoding="utf-8")
    return path, out


def _judged_row(rid, agent, quality, by_judge, xf=None):
    r = row(rid, "foundry", 1.0, 100, 60, quality)
    r["agent"] = agent
    if by_judge is not None:
        r["judged"].update(
            by_judge={j: {"family": f, "criteria": {"overall": q}, "passes": 1, "quality": q} for j, (f, q) in by_judge.items()},
            cross_family_quality=xf,
            notes=["the private judge note"],
        )
    return r


def test_report_medians_and_arm_against_baseline(tmp_path):
    rows = [
        row("f1", "foundry", 2.0, 1000, 600, 7.0),
        row("f2", "foundry", 4.0, 3000, 1200, 8.0),
        row("f3", "foundry", 9.0, 9000, 99, None, delivered=False),
        row("b1", "baseline", 6.0, 4000, 1800, 6.5),
        row("b2", "baseline", 1.0, 100, 60, 9.9, forbidden=["foundry"]),
    ]
    aggs = {(a["agent"], a["arm"]): a for a in report.aggregate(rows)}
    f, b = aggs[("small", "foundry")], aggs[("small", "baseline")]
    assert (f["runs"], f["delivered"], f["cost_usd"], f["tokens_total"], f["minutes"], f["quality"]) == (3, 2, 3.0, 2000, 15.0, 7.5)
    assert (b["contaminated"], b["cost_usd"], b["quality"]) == (1, 6.0, 6.5)  # the contaminated run is not counted

    vs = report.versus(report.aggregate(rows), "baseline")
    assert vs == [{
        "agent": "small",
        "arm": "foundry",
        "baseline": "baseline",
        "cost_usd_ratio": 0.5,
        "tokens_total_ratio": 0.5,
        "tokens_output_ratio": 0.5,
        "minutes_ratio": 0.5,
        "turns_ratio": 1.0,
        "quality_diff": 1.0,
    }]
    text = report.markdown("demo", rows, "baseline")
    assert "| small | foundry | 3 | 2 |" in text and "b2 (contaminated)" in text and "Small sample" in text

    entry = report.append_ledger(tmp_path / "ledger.jsonl", "demo", rows, "baseline", "abc1234")
    report.append_ledger(tmp_path / "ledger.jsonl", "demo", rows, "baseline", "def5678")
    lines = (tmp_path / "ledger.jsonl").read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["foundry_rev"] == "abc1234" and entry["versus"][0]["cost_usd_ratio"] == 0.5


def test_report_small_sample_guards_the_thinnest_case_cell_not_the_group_total():
    rows = [
        row(f"{c}-{arm}", arm, 2.0, 1000, 600, 7.0, case=c)
        for c in ("sword", "bottle", "lamp")
        for arm in ("foundry", "baseline")
    ]
    assert all(a["delivered"] == 3 for a in report.aggregate(rows))
    assert report.thinnest_cell(rows) == 1 and report.thinnest_cell([]) == 0
    assert "Small sample" in report.markdown("demo", rows, "baseline")

    rows += [row("lamp-baseline-x", "baseline", 2.0, 1000, 600, None, delivered=False, case="lamp")]
    deep = [dict(r, id=f"{r['id']}-{i}", repeat=i) for r in rows for i in (1, 2, 3)]
    assert report.thinnest_cell(deep) == 3 and "Small sample" not in report.markdown("demo", deep, "baseline")
    # a cell where nothing delivered is the thinnest of all
    assert report.thinnest_cell(deep + [row("vase-foundry", "foundry", 1.0, 10, 60, None, delivered=False, case="vase")]) == 0


def test_report_spread_is_min_max_over_delivered_clean_runs():
    rows = [
        row("f1", "foundry", 2.0, 1000, 600, 7.0),
        row("f2", "foundry", 4.0, 3000, 1200, 8.0),
        row("f3", "foundry", 9.0, 9000, 99, None, delivered=False),
        row("b1", "baseline", 6.0, 4000, 1800, 6.5),
        row("b2", "baseline", 1.0, 100, 60, 9.9, forbidden=["foundry"]),
    ]
    sp = {(s["agent"], s["arm"]): s for s in report.spread(rows)}
    f, b = sp[("small", "foundry")], sp[("small", "baseline")]
    assert f["cost_usd"] == (2.0, 4.0) and f["tokens_total"] == (1000, 3000) and f["minutes"] == (10.0, 20.0)
    assert f["quality"] == (7.0, 8.0) and f["turns"] == (10, 10)
    assert b["cost_usd"] == (6.0, 6.0) and b["quality"] == (6.5, 6.5)  # the contaminated run is not counted
    text = report.markdown("demo", rows, "baseline")
    assert "## Spread" in text and "2.00–4.00" in text


def test_report_paired_ratios_by_case_differ_from_unpaired_medians():
    # a cheap case where foundry halves the cost and an expensive one where it doubles it
    rows = [
        row("a-f", "foundry", 1.0, 100, 60, 7.0, case="cheap"),
        row("a-b", "baseline", 2.0, 200, 120, 6.0, case="cheap"),
        row("x-f1", "foundry", 90.0, 9000, 6000, 5.0, case="dear"),
        row("x-f2", "foundry", 110.0, 11000, 6000, 5.0, case="dear"),
        row("x-b", "baseline", 50.0, 5000, 3000, 8.0, case="dear"),
        row("solo", "foundry", 5.0, 500, 300, 9.0, case="unpaired"),
    ]
    unpaired = report.versus(report.aggregate(rows), "baseline")[0]
    assert unpaired["cost_usd_ratio"] == round(47.5 / 26.0, 2)  # medians of 1, 5, 90, 110 and of 2, 50

    pv = report.paired_versus(rows, "baseline")
    assert len(pv) == 1
    p = pv[0]
    assert (p["agent"], p["arm"], p["baseline"], p["cases"]) == ("small", "foundry", "baseline", 2)
    cost = p["cost_usd_ratio"]
    assert cost["median"] == 1.25 and cost["range"] == [0.5, 2.0]  # case "dear" uses its median foundry run (100)
    assert cost["median"] != unpaired["cost_usd_ratio"]
    lo, hi = cost["ci"]
    assert 0.5 <= lo <= cost["median"] <= hi <= 2.0
    q = p["quality_diff"]
    assert q["median"] == -1.0 and q["range"] == [-3.0, 1.0]
    assert report.paired_versus(rows, "baseline", seed=3) == report.paired_versus(rows, "baseline", seed=3)
    assert report.paired_versus(rows, None) == []

    one = report.paired_versus(rows[:2], "baseline")[0]
    assert one["cases"] == 1 and one["cost_usd_ratio"] == {"median": 0.5, "range": [0.5, 0.5], "ci": None}

    text = report.markdown("demo", rows, "baseline")
    assert "## Paired by case" in text and "1.25 [0.50–2.00]" in text


def test_report_revision_costs_with_partial_and_zero_round_one(tmp_path):
    keep = {"mean_mask_iou": 0.95, "mean_rgb_l1": 0.02}
    rows = [
        {**row("a", "foundry", 1.0, 100, 60, 7.0), "r1_id": "a", "r1_cost_usd": 4.0, "preservation": keep},
        {**row("b", "foundry", 1.0, 100, 60, 7.0), "r1_id": "b", "r1_cost_usd": None},
        {**row("c", "foundry", 1.0, 100, 60, 7.0), "r1_id": "c", "r1_cost_usd": 0.0},
        {**row("d", "foundry", None, 100, 60, 7.0), "r1_id": "d", "r1_cost_usd": 2.0},
    ]
    got = {r["id"]: r for r in map(report.flat, rows)}
    assert (got["a"]["r1_plus_r2_cost"], got["a"]["r2_over_r1_ratio"], got["a"]["mean_mask_iou"], got["a"]["mean_rgb_l1"]) == (
        5.0, 0.25, 0.95, 0.02,
    )
    assert got["b"]["r1_plus_r2_cost"] is None and got["b"]["r2_over_r1_ratio"] is None
    assert got["c"]["r1_plus_r2_cost"] == 1.0 and got["c"]["r2_over_r1_ratio"] is None
    assert got["d"]["r1_plus_r2_cost"] is None and got["d"]["r2_over_r1_ratio"] is None
    text = report.markdown("demo", rows, None)
    assert "## Revision" in text and "| a | 4.00 | 1.00 | 5.00 | 0.25 | 0.950 | 0.020 |" in text
    assert "| b | - | 1.00 | - | - | - | - |" in text and "| c | 0.00 | 1.00 | 1.00 | - | - | - |" in text
    assert "## Revision" not in report.markdown("demo", [row("x", "foundry", 1.0, 100, 60, 7.0)], None)


def test_scrub_results_keeps_only_publishable_keys_and_redacts_private_strings(tmp_path):
    raw = json.loads(_publish_fixture(tmp_path)[1].joinpath("results.json").read_text(encoding="utf-8"))
    raw["rows"][0]["stats"]["note"] = f"under {tmp_path} and from noreply@anthropic.com"
    got = report.scrub_results(raw, root=tmp_path)
    assert set(got) == {"suite", "rows"} and got["suite"] == "demo"
    r = got["rows"][0]
    assert not {"friction", "error", "transcript_path"} & set(r)
    assert set(r["judged"]) == {"criteria", "passes", "quality"}
    assert set(r["timing"]) == {"seconds", "exit", "timed_out"} and "transcript" not in r["usage"]
    assert r["stats"]["note"] == "under <foundry> and from noreply@anthropic.com"
    text = json.dumps(got)
    assert not [bit for bit in PRIVATE_BITS if bit in text] and "someone" not in text
    assert raw["rows"][0]["friction"]  # the input is left alone
    assert report.markdown("demo", got["rows"], "baseline") == report.markdown("demo", got["rows"], "baseline")


def test_report_publish_writes_scrubbed_results_report_and_boards_only(tmp_path, capsys):
    path, out = _publish_fixture(tmp_path)
    pub = tmp_path / "published"
    assert bench_cli.main([str(path), "report", "--out", str(out), "--no-ledger", "--publish", "--publish-dir", str(pub)]) == 0
    files = sorted(p.relative_to(pub).as_posix() for p in pub.rglob("*") if p.is_file())
    assert files == ["judge/sword/pass1/board.png", "report.md", "results.json"]
    results, md = (pub / "results.json").read_text(encoding="utf-8"), (pub / "report.md").read_text(encoding="utf-8")
    assert json.loads(results)["rows"][0]["timing"]["seconds"] == 600.0
    assert "| 10.0 |" in md  # minutes come from timing.seconds when usage has none
    for text in (results, md):
        assert not [bit for bit in PRIVATE_BITS if bit in text] and "someone" not in text
    assert not list(pub.rglob("*.glb"))
    cp = check_private_mod()
    for name in ("results.json", "report.md"):
        assert cp.check_file(f"docs/bench/demo/2026-01-01/{name}", (pub / name).read_bytes(), []) == []


def test_report_publish_refuses_a_case_without_source(tmp_path, capsys):
    path, out = _publish_fixture(tmp_path, source=False)
    pub = tmp_path / "published"
    assert bench_cli.main([str(path), "report", "--out", str(out), "--no-ledger", "--publish", "--publish-dir", str(pub)]) == 1
    msg = capsys.readouterr().out
    assert "SOURCE.md" in msg and "sword" in msg and not pub.exists()


def test_report_judges_section_only_with_named_judges_and_publish_keeps_it(tmp_path):
    rows = [
        _judged_row("r1", "small", 6.0, {"ana": ("gemini", 8.0), "sam": ("claude", 4.0)}, 8.0),
        _judged_row("r2", "small", 5.0, {"ana": ("gemini", 6.0), "sam": ("claude", 4.0)}, 6.0),
        _judged_row("r3", "small", 7.0, {"ana": ("gemini", 9.0), "sam": ("claude", 5.0)}, 9.0),
    ]
    assert report.flat(rows[0])["cross_family_quality"] == 8.0
    md = report.markdown("demo", rows, None)
    assert "## Judges" in md
    assert "| agent | arm | ana | sam | x-family |" in md and "| small | foundry | 8.00 | 4.00 | 8.00 |" in md
    assert "| judge_a | judge_b | n | MAE | Spearman |" in md and "| ana | sam | 3 | 3.33 | 0.87 |" in md
    legacy = [row("r1", "foundry", 1.0, 100, 60, 6.0)]
    assert "## Judges" not in report.markdown("demo", legacy, None)
    assert report.flat(legacy[0])["cross_family_quality"] is None

    got = report.scrub_results({"suite": "demo", "rows": rows})
    judged = got["rows"][0]["judged"]
    assert judged["cross_family_quality"] == 8.0 and "notes" not in judged
    rows[0]["judged"]["by_judge"]["ana"]["notes"] = ["the private judge note"]
    rows[0]["judged"]["by_judge"]["ana"]["path"] = FAKE_HOME
    judged = report.scrub_results({"suite": "demo", "rows": rows})["rows"][0]["judged"]
    assert set(judged["by_judge"]["ana"]) == {"family", "criteria", "passes", "quality"}
    assert "private" not in json.dumps(judged) and "## Judges" in report.markdown("demo", got["rows"], None)
