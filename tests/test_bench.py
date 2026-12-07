"""The benchmark's plain-Python parts: suite layout, transcript costs, limits, blind judging
and the report. No Blender and no real agent."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from PIL import Image

from foundry.bench import __main__ as bench_cli, judge, measure, report, runner, suite as suites, usage

SUITE = """
[suite]
name = "demo"
task = "task.md"
repeats = 2
deliverable = "deliver/model.glb"
[limits]
max_tris = 1000
skinned = true
[agents.small]
cmd = 'agent --print "{prompt}" {arm_flags}'
transcript = "stream-json"
[arms.foundry]
brief = "arms/foundry.md"
files = ["profile.toml"]
flags = "--add-dir {foundry}"
[arms.baseline]
brief = "arms/baseline.md"
forbid = ["foundry"]
[cases.sword]
reference = "cases/sword/reference.png"
limits = { max_tris = 500 }
[judge]
criteria = ["silhouette", "overall"]
passes = 2
"""


def make_suite(tmp_path: Path, text: str = SUITE) -> Path:
    root = tmp_path / "suite"
    (root / "arms").mkdir(parents=True)
    (root / "cases" / "sword").mkdir(parents=True)
    (root / "task.md").write_text("# Task\nBuild it.\n", encoding="utf-8")
    (root / "arms" / "foundry.md").write_text("Use the foundry.\n", encoding="utf-8")
    (root / "arms" / "baseline.md").write_text("Use Blender only.\n", encoding="utf-8")
    (root / "profile.toml").write_text("[foundry]\n", encoding="utf-8")
    Image.new("RGB", (40, 60), (200, 200, 200)).save(root / "cases" / "sword" / "reference.png")
    (root / "suite.toml").write_text(text, encoding="utf-8")
    return root / "suite.toml"


def transcript(path: Path, cost: float, out_tokens: int, forbidden_call: bool = False) -> None:
    lines = [
        {"type": "system", "subtype": "init"},
        {"type": "assistant", "message": {"id": "m1", "usage": {"input_tokens": 5, "output_tokens": 7}, "content": [
            {"type": "tool_use", "name": "Read", "input": {"file_path": "reference.png"}},
            {"type": "tool_use", "name": "Bash", "input": {"command": "foundry doctor" if forbidden_call else "blender -b"}}]}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "is_error": True, "content": "boom"},
                                                 {"type": "tool_result", "content": "fine"}]}},
        {"type": "result", "is_error": False, "total_cost_usd": cost, "duration_ms": 120000, "duration_api_ms": 90000,
         "num_turns": 9, "usage": {"input_tokens": 10, "cache_creation_input_tokens": 100,
                                   "cache_read_input_tokens": 1000, "output_tokens": out_tokens}},
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n{\"truncated", encoding="utf-8")


# --- suite ------------------------------------------------------------------

def test_suite_loads_expands_and_prepares_run_folders(tmp_path):
    s = suites.load(make_suite(tmp_path))
    assert s["baseline"] == "baseline" and s["cases"]["sword"]["limits"] == {"max_tris": 500, "skinned": True}
    ids = [r["id"] for r in suites.matrix(s)]
    assert ids == ["sword-foundry-small-r1", "sword-foundry-small-r2", "sword-baseline-small-r1", "sword-baseline-small-r2"]

    out = tmp_path / "out"
    assert len(suites.prepare(s, out)) == 4
    with_tool = out / "runs" / "sword-foundry-small-r1"
    assert "Build it." in (with_tool / "TASK.md").read_text() and "Use the foundry." in (with_tool / "TASK.md").read_text()
    assert (with_tool / "reference.png").is_file() and (with_tool / "profile.toml").is_file()
    assert not (out / "runs" / "sword-baseline-small-r1" / "profile.toml").exists()

    # a second prepare never touches folders an agent may have worked in
    (with_tool / "TASK.md").write_text("edited by the agent", encoding="utf-8")
    assert suites.prepare(s, out) == []
    assert (with_tool / "TASK.md").read_text() == "edited by the agent"

    cmd = suites.command(s, suites.matrix(s)[0], out, Path("/tools/foundry"))
    assert "Read TASK.md" in cmd and "--add-dir" in cmd and "{" not in cmd
    assert "--add-dir" not in suites.command(s, suites.matrix(s)[2], out, Path("/tools/foundry"))


def test_suite_errors_say_what_is_allowed(tmp_path):
    with pytest.raises(ValueError, match="unknown key.*allowed"):
        suites.load(make_suite(tmp_path / "a", SUITE.replace('repeats = 2', 'repeets = 2')))
    with pytest.raises(ValueError, match="transcript.*allowed"):
        suites.load(make_suite(tmp_path / "b", SUITE.replace('"stream-json"', '"xml"')))
    with pytest.raises(FileNotFoundError, match="missing.md"):
        suites.load(make_suite(tmp_path / "c", SUITE.replace("arms/baseline.md", "arms/missing.md")))
    with pytest.raises(ValueError, match="not an arm"):
        suites.load(make_suite(tmp_path / "d", SUITE.replace('name = "demo"', 'name = "demo"\nbaseline = "nope"')))


# --- usage ------------------------------------------------------------------

def test_stream_json_usage_counts_cost_tools_errors_looks_and_forbidden(tmp_path):
    log = tmp_path / "t.jsonl"
    transcript(log, cost=1.25, out_tokens=400, forbidden_call=True)
    u = usage.parse("stream-json", log, forbid=["foundry"])
    assert u["finished"] and u["cost_usd"] == 1.25 and u["seconds"] == 120.0 and u["turns"] == 9
    assert u["tokens"] == {"input": 10, "cache_write": 100, "cache_read": 1000, "output": 400, "total": 1510}
    assert u["tool_calls"] == {"Read": 1, "Bash": 1} and u["tool_errors"] == 1 and u["looks"] == 1
    assert u["forbidden"] == ["foundry"]
    assert usage.parse("stream-json", log)["forbidden"] == []
    assert usage.parse("none", log)["cost_usd"] is None


def test_usage_without_result_line_sums_messages(tmp_path):
    log = tmp_path / "killed.jsonl"
    log.write_text(json.dumps({"type": "assistant", "message": {"id": "m1", "usage": {"input_tokens": 3, "output_tokens": 4}, "content": []}}) + "\n"
                   + json.dumps({"type": "assistant", "message": {"id": "m1", "usage": {"input_tokens": 3, "output_tokens": 9}, "content": []}}) + "\n",
                   encoding="utf-8")
    u = usage.parse("stream-json", log)
    assert not u["finished"] and u["tokens"]["output"] == 9 and u["tokens"]["total"] == 12


def test_stream_json_with_an_event_field_on_a_system_line_is_not_taken_for_agy(tmp_path):
    """A transcript whose early system lines carry an `event` field is still a `type` transcript."""
    log = tmp_path / "t.jsonl"
    transcript(log, cost=2.5, out_tokens=400)
    head = (json.dumps({"type": "system", "subtype": "session_state_changed", "state": "running"}) + "\n"
            + json.dumps({"type": "system", "subtype": "ui_invalidate", "event": "ui.render"}) + "\n")
    log.write_text(head + log.read_text(encoding="utf-8"), encoding="utf-8")
    u = usage.parse("stream-json", log)
    assert u["finished"] and u["cost_usd"] == 2.5 and u["turns"] == 9 and u["tokens"]["output"] == 400


def test_friction_section_is_pulled_from_notes(tmp_path):
    notes = tmp_path / "NOTES.md"
    notes.write_text("# Notes\n## Approach\nA.\n## Friction\n- cmd X failed\n### detail\nmore\n## Wishlist\nW.\n", encoding="utf-8")
    assert usage.friction(notes) == "- cmd X failed\n### detail\nmore"
    assert usage.friction(tmp_path / "none.md") == ""


# --- runner -----------------------------------------------------------------

def test_runner_records_transcript_and_timing_and_skips_done_runs(tmp_path):
    run_dir = tmp_path / "runs" / "a"
    run_dir.mkdir(parents=True)
    cmd = f'"{sys.executable}" -c "import os; print(os.path.basename(os.getcwd()))"'
    got = runner.run_all([("a", cmd, run_dir, 60.0)], tmp_path / "logs")
    assert got[0]["exit"] == 0 and not got[0]["timed_out"]
    assert (tmp_path / "logs" / "a.jsonl").read_text().strip() == "a"
    assert runner.run_all([("a", cmd, run_dir, 60.0)], tmp_path / "logs") == []


def test_runner_stops_a_run_at_its_timeout(tmp_path):
    run_dir = tmp_path / "runs" / "slow"
    run_dir.mkdir(parents=True)
    cmd = f'"{sys.executable}" -c "import time; time.sleep(30)"'
    t = runner.run_one(cmd, run_dir, tmp_path / "logs", "slow", timeout_s=1.0)
    assert t["timed_out"] and t["exit"] == -1 and t["seconds"] < 15


# --- limits -----------------------------------------------------------------

def test_limits_check_tris_height_and_real_skinning():
    stats = {"tris": 800, "height_m": 1.84, "armatures": 1, "deforming_bones": 20,
             "skinned_vert_share": 0.97, "bone_parented_meshes": 0}
    limits = {"max_tris": 1000, "min_height": 1.6, "max_height": 2.1, "skinned": True, "min_bones": 15}
    assert all(c["ok"] for c in measure.check_limits(stats, limits))
    failed = {c["check"] for c in measure.check_limits({**stats, "tris": 2000, "deforming_bones": 0}, limits) if not c["ok"]}
    assert failed == {"max_tris", "skinned", "min_bones"}
    assert measure.check_limits(stats, {}) == []


# --- judge ------------------------------------------------------------------

def test_blind_labels_are_stable_per_seed_and_differ_between_passes():
    ids = [f"run{i}" for i in range(6)]
    assert judge.blind(ids, 1) == judge.blind(list(reversed(ids)), 1)
    assert sorted(judge.blind(ids, 1).values()) == ids
    assert judge.blind(ids, 1) != judge.blind(ids, 2)


def test_strip_board_and_judge_command_round_trip(tmp_path):
    views = []
    for i in range(3):
        p = tmp_path / f"v{i}.png"
        Image.new("RGBA", (80, 100), (90, 90, 90, 255)).save(p)
        views.append(p)
    a = judge.strip("A", views, tmp_path / "j" / "A.png", cell_h=100)
    assert Image.open(a).size[0] > 240
    assert Image.open(judge.board([views[0], a], tmp_path / "j" / "board.png")).size[1] > 200

    script = tmp_path / "mock_judge.py"
    script.write_text(
        "import json, sys\n"
        "p = json.load(sys.stdin)\n"
        "print(json.dumps({'scores': {k: {c: (8 if k == 'A' else 4) for c in p['criteria']} for k in p['candidates']},"
        " 'notes': {'A': 'close'}}))\n", encoding="utf-8")
    payload = {"criteria": ["silhouette", "overall"], "candidates": {"A": str(a), "B": str(a)}}
    res = judge.ask(f'"{sys.executable}" "{script}"', payload, tmp_path)
    assert res["scores"]["B"]["overall"] == 4

    bad = tmp_path / "bad_judge.py"
    bad.write_text("print('{\"scores\": {\"A\": {}}}')\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="missing \\['B'\\]"):
        judge.ask(f'"{sys.executable}" "{bad}"', payload, tmp_path)


def test_unblind_averages_passes_back_onto_runs():
    passes = [
        {"labels": {"A": "x", "B": "y"}, "result": {"scores": {"A": {"silhouette": 8, "overall": 6}, "B": {"silhouette": 2, "overall": 4}}, "notes": {"A": "good"}}},
        {"labels": {"A": "y", "B": "x"}, "result": {"scores": {"A": {"silhouette": 4, "overall": 4}, "B": {"silhouette": 6, "overall": 8}}}},
    ]
    got = judge.unblind(passes, ["silhouette", "overall"])
    assert got["x"]["criteria"] == {"silhouette": 7.0, "overall": 7.0} and got["x"]["quality"] == 7.0
    assert got["y"]["quality"] == 3.5 and got["x"]["notes"] == ["good"] and got["x"]["passes"] == 2


# --- report -----------------------------------------------------------------

def row(rid, arm, cost, tokens, seconds, quality, delivered=True, forbidden=(), case="sword"):
    return {"id": rid, "case": case, "arm": arm, "agent": "small", "repeat": 1, "delivered": delivered,
            "limits_ok": delivered, "judged": {"quality": quality} if quality is not None else None,
            "usage": {"cost_usd": cost, "seconds": seconds, "turns": 10, "tool_errors": 1, "looks": 3,
                      "tokens": {"total": tokens, "output": tokens // 10}, "forbidden": list(forbidden)}}


def test_report_medians_and_arm_against_baseline(tmp_path):
    rows = [row("f1", "foundry", 2.0, 1000, 600, 7.0), row("f2", "foundry", 4.0, 3000, 1200, 8.0),
            row("f3", "foundry", 9.0, 9000, 99, None, delivered=False),
            row("b1", "baseline", 6.0, 4000, 1800, 6.5),
            row("b2", "baseline", 1.0, 100, 60, 9.9, forbidden=["foundry"])]
    aggs = {(a["agent"], a["arm"]): a for a in report.aggregate(rows)}
    f, b = aggs[("small", "foundry")], aggs[("small", "baseline")]
    assert (f["runs"], f["delivered"], f["cost_usd"], f["tokens_total"], f["minutes"], f["quality"]) == (3, 2, 3.0, 2000, 15.0, 7.5)
    assert (b["contaminated"], b["cost_usd"], b["quality"]) == (1, 6.0, 6.5)  # the contaminated run is not counted

    vs = report.versus(report.aggregate(rows), "baseline")
    assert vs == [{"agent": "small", "arm": "foundry", "baseline": "baseline", "cost_usd_ratio": 0.5,
                   "tokens_total_ratio": 0.5, "tokens_output_ratio": 0.5, "minutes_ratio": 0.5,
                   "turns_ratio": 1.0, "quality_diff": 1.0}]
    text = report.markdown("demo", rows, "baseline")
    assert "| small | foundry | 3 | 2 |" in text and "b2 (contaminated)" in text and "Small sample" in text

    entry = report.append_ledger(tmp_path / "ledger.jsonl", "demo", rows, "baseline", "abc1234")
    report.append_ledger(tmp_path / "ledger.jsonl", "demo", rows, "baseline", "def5678")
    lines = (tmp_path / "ledger.jsonl").read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["foundry_rev"] == "abc1234" and entry["versus"][0]["cost_usd_ratio"] == 0.5


def test_report_small_sample_guards_the_thinnest_case_cell_not_the_group_total():
    rows = [row(f"{c}-{arm}", arm, 2.0, 1000, 600, 7.0, case=c)
            for c in ("sword", "bottle", "lamp") for arm in ("foundry", "baseline")]
    assert all(a["delivered"] == 3 for a in report.aggregate(rows))
    assert report.thinnest_cell(rows) == 1 and report.thinnest_cell([]) == 0
    assert "Small sample" in report.markdown("demo", rows, "baseline")

    rows += [row("lamp-baseline-x", "baseline", 2.0, 1000, 600, None, delivered=False, case="lamp")]
    deep = [dict(r, id=f"{r['id']}-{i}", repeat=i) for r in rows for i in (1, 2, 3)]
    assert report.thinnest_cell(deep) == 3 and "Small sample" not in report.markdown("demo", deep, "baseline")
    # a cell where nothing delivered is the thinnest of all
    assert report.thinnest_cell(deep + [row("vase-foundry", "foundry", 1.0, 10, 60, None, delivered=False, case="vase")]) == 0


def test_report_spread_is_min_max_over_delivered_clean_runs():
    rows = [row("f1", "foundry", 2.0, 1000, 600, 7.0), row("f2", "foundry", 4.0, 3000, 1200, 8.0),
            row("f3", "foundry", 9.0, 9000, 99, None, delivered=False),
            row("b1", "baseline", 6.0, 4000, 1800, 6.5),
            row("b2", "baseline", 1.0, 100, 60, 9.9, forbidden=["foundry"])]
    sp = {(s["agent"], s["arm"]): s for s in report.spread(rows)}
    f, b = sp[("small", "foundry")], sp[("small", "baseline")]
    assert f["cost_usd"] == (2.0, 4.0) and f["tokens_total"] == (1000, 3000) and f["minutes"] == (10.0, 20.0)
    assert f["quality"] == (7.0, 8.0) and f["turns"] == (10, 10)
    assert b["cost_usd"] == (6.0, 6.0) and b["quality"] == (6.5, 6.5)  # the contaminated run is not counted
    text = report.markdown("demo", rows, "baseline")
    assert "## Spread" in text and "2.00–4.00" in text


def test_report_paired_ratios_by_case_differ_from_unpaired_medians():
    # a cheap case where foundry halves the cost and an expensive one where it doubles it
    rows = [row("a-f", "foundry", 1.0, 100, 60, 7.0, case="cheap"), row("a-b", "baseline", 2.0, 200, 120, 6.0, case="cheap"),
            row("x-f1", "foundry", 90.0, 9000, 6000, 5.0, case="dear"), row("x-f2", "foundry", 110.0, 11000, 6000, 5.0, case="dear"),
            row("x-b", "baseline", 50.0, 5000, 3000, 8.0, case="dear"),
            row("solo", "foundry", 5.0, 500, 300, 9.0, case="unpaired")]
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


# --- the steps together -----------------------------------------------------

def test_prepare_score_report_steps_without_blender_or_judge(tmp_path, capsys):
    path = make_suite(tmp_path, SUITE.replace("repeats = 2", "repeats = 1"))
    out = tmp_path / "out"
    assert bench_cli.main([str(path), "prepare", "--out", str(out)]) == 0
    assert bench_cli.main([str(path), "score", "--out", str(tmp_path / "nowhere")]) == 1
    assert "prepare" in capsys.readouterr().out

    transcript(out / "logs" / "sword-foundry-small-r1.jsonl", cost=2.0, out_tokens=300)
    transcript(out / "logs" / "sword-baseline-small-r1.jsonl", cost=5.0, out_tokens=900, forbidden_call=True)
    delivered = out / "runs" / "sword-foundry-small-r1" / "deliver"
    delivered.mkdir()
    (delivered / "model.glb").write_bytes(b"glTF")
    (delivered / "NOTES.md").write_text("## Friction\n- the docs had no example\n", encoding="utf-8")

    assert bench_cli.main([str(path), "score", "--out", str(out), "--no-render", "--no-judge"]) == 0
    rows = {r["id"]: r for r in json.loads((out / "results.json").read_text())["rows"]}
    assert rows["sword-foundry-small-r1"]["delivered"] and rows["sword-foundry-small-r1"]["friction"] == "- the docs had no example"
    assert not rows["sword-baseline-small-r1"]["delivered"] and rows["sword-baseline-small-r1"]["usage"]["forbidden"] == ["foundry"]

    assert bench_cli.main([str(path), "report", "--out", str(out)]) == 0
    assert "| small | foundry | 1 | 1 |" in (out / "report.md").read_text()
    assert json.loads((out / "ledger.jsonl").read_text())["suite"] == "demo"


# --- guards and the shipped suite -------------------------------------------

def test_prepare_fills_foundry_path_and_refuses_an_out_folder_that_looks_forbidden(tmp_path):
    path = make_suite(tmp_path, SUITE.replace('forbid = ["foundry"]', 'forbid = ["foundry ", "{foundry}"]'))
    (path.parent / "arms" / "foundry.md").write_text("It lives at `{foundry}`.\n", encoding="utf-8")
    s = suites.load(path)
    tool = tmp_path / "tools" / "the-tool"
    suites.prepare(s, tmp_path / "out", foundry_root=tool)
    assert str(tool) in (tmp_path / "out" / "runs" / "sword-foundry-small-r1" / "TASK.md").read_text()
    assert suites.forbidden_text(s, "baseline", tool) == ["foundry ", str(tool)]
    with pytest.raises(ValueError, match="choose an --out folder outside"):
        suites.prepare(s, tool / "out" / "bench", foundry_root=tool)


def test_judge_commands_rotate_and_shipped_props_suite_loads(tmp_path):
    one = suites.load(make_suite(tmp_path / "a", SUITE.replace("[judge]", '[judge]\ncmd = "judge-a"')))
    two = suites.load(make_suite(tmp_path / "b", SUITE.replace("[judge]", '[judge]\ncmd = ["judge-a", "judge-b"]')))
    assert one["judge"]["cmds"] == ["judge-a"] and two["judge"]["cmds"] == ["judge-a", "judge-b"]
    assert suites.load(make_suite(tmp_path / "c"))["judge"]["cmds"] == []

    shipped = suites.load(Path(__file__).parent.parent / "bench" / "props" / "suite.toml")
    assert set(shipped["cases"]) == {"greatsword", "bottle", "pauldron"} and shipped["baseline"] == "baseline"
    assert len(suites.matrix(shipped)) == 3 * 2 * 1 * shipped["repeats"]


def test_shipped_suite_judges_run_read_only():
    bench_root = Path(__file__).parent.parent / "bench"
    loaded = {name: suites.load(bench_root / name / "suite.toml") for name in ("props", "anims")}
    for name, s in loaded.items():
        cmds = s["judge"]["cmds"]
        assert cmds, name
        for cmd in cmds:
            assert "--dangerously-skip-permissions" not in cmd, (name, cmd)
            assert "--yolo" not in cmd, (name, cmd)
    assert all("--mode plan" in cmd for cmd in loaded["anims"]["judge"]["cmds"])


# --- several agents, per-case tasks and a second usage format ----------------

OTHER_FLAG = """dir_flag = '--include "{dir}"'"""
MULTI = SUITE.replace('''[agents.small]
cmd = 'agent --print "{prompt}" {arm_flags}'
transcript = "stream-json"''', '''[agents.small]
cmd = 'agent --print "{prompt}" {arm_flags}'
transcript = "stream-json"
dir_flag = '--add-dir "{dir}"'
[agents.other]
cmd = 'other -p "{prompt}" {arm_flags}'
transcript = "json-stats"
''' + OTHER_FLAG).replace('flags = "--add-dir {foundry}"', 'dirs = ["{foundry}"]')


def test_each_agent_gets_the_arms_folders_in_its_own_flag(tmp_path):
    s = suites.load(make_suite(tmp_path, MULTI))
    runs = {r["id"]: r for r in suites.matrix(s)}
    tool = Path("/tools/the-tool")
    assert f'--add-dir "{tool}"' in suites.command(s, runs["sword-foundry-small-r1"], tmp_path, tool)
    assert f'--include "{tool}"' in suites.command(s, runs["sword-foundry-other-r1"], tmp_path, tool)
    assert "--include" not in suites.command(s, runs["sword-baseline-other-r1"], tmp_path, tool)

    no_flag = suites.load(make_suite(tmp_path / "x", MULTI.replace(OTHER_FLAG, "")))
    with pytest.raises(ValueError, match="has no dir_flag"):
        suites.command(no_flag, runs["sword-foundry-other-r1"], tmp_path, tool)


def test_case_task_note_and_criteria_override_the_suite(tmp_path):
    text = SUITE.replace('reference = "cases/sword/reference.png"',
                         'reference = "cases/sword/reference.png"\ntask = "rigged.md"\nnote = "About 2 m long."\ncriteria = ["pose_holds"]')
    path = make_suite(tmp_path, text)
    (path.parent / "rigged.md").write_text("# Rigged task\n", encoding="utf-8")
    s = suites.load(path)
    assert s["cases"]["sword"]["criteria"] == ["pose_holds"]
    suites.prepare(s, tmp_path / "out")
    task = (tmp_path / "out" / "runs" / "sword-baseline-small-r1" / "TASK.md").read_text()
    assert task.startswith("# Rigged task") and "## This case\n\nAbout 2 m long." in task and "Build it." not in task
    assert task.index("This case") < task.index("Use Blender only.")


def test_json_stats_usage_reads_tokens_and_tool_counts(tmp_path):
    log = tmp_path / "g.jsonl"
    log.write_text("some banner line\n" + json.dumps({"response": "done", "stats": {
        "models": {"m-1": {"api": {"totalLatencyMs": 60000}, "tokens": {"prompt": 1000, "candidates": 200, "cached": 700, "thoughts": 50}},
                   "m-2": {"api": {"totalLatencyMs": 30000}, "tokens": {"prompt": 100, "candidates": 10, "cached": 0, "thoughts": 0}}},
        "tools": {"totalCalls": 5, "totalFail": 2, "byName": {"shell": {"count": 4}, "read_file": {"count": 1}}}}}), encoding="utf-8")
    u = usage.parse("json-stats", log)
    assert u["finished"] and u["cost_usd"] is None and u["api_seconds"] == 90.0
    assert u["tokens"] == {"input": 400, "cache_write": 0, "cache_read": 700, "output": 260, "total": 1360}
    assert u["tool_errors"] == 2 and u["tool_calls"] == {"shell": 4, "read_file": 1}
    (tmp_path / "bad.jsonl").write_text("not json at all", encoding="utf-8")
    assert usage.parse("json-stats", tmp_path / "bad.jsonl")["tokens"]["total"] == 0


def test_score_leaves_out_runs_not_launched_and_rejudges_when_the_board_changes(tmp_path):
    judge_script = tmp_path / "count_judge.py"
    judge_script.write_text(
        "import json, sys, pathlib\n"
        "p = json.load(sys.stdin)\n"
        "log = pathlib.Path(sys.argv[1]); log.write_text(log.read_text() + 'x' if log.exists() else 'x')\n"
        "print(json.dumps({'scores': {k: {c: 5 for c in p['criteria']} for k in p['candidates']}}))\n", encoding="utf-8")
    calls = tmp_path / "calls.txt"
    judge_cmd = f'"{Path(sys.executable).as_posix()}" "{judge_script.as_posix()}" "{calls.as_posix()}"'
    text = MULTI.replace("repeats = 2", "repeats = 1").replace("passes = 2", "passes = 1\ncmd = '" + judge_cmd + "'")
    path = make_suite(tmp_path, text)
    out = tmp_path / "out"
    assert bench_cli.main([str(path), "prepare", "--out", str(out)]) == 0

    def deliver(rid):
        transcript(out / "logs" / f"{rid}.jsonl", cost=1.0, out_tokens=10)
        d = out / "runs" / rid / "deliver"
        d.mkdir()
        (d / "model.glb").write_bytes(b"glTF")
        score = out / "scores" / rid
        score.mkdir(parents=True)
        for v in bench_cli.STATIC_VIEWS + ["posed"]:
            Image.new("RGBA", (40, 50), (90, 90, 90, 255)).save(score / f"{v}.png")

    def fake_score(s, o, run, blender):  # stands in for Blender: delivered runs get stats
        row = real_score(s, o, run, None)
        if row["delivered"]:
            row["stats"], row["limits_ok"] = {"tris": 10}, True
        return row

    real_score, bench_cli.score_run = bench_cli.score_run, fake_score
    try:
        deliver("sword-foundry-small-r1")
        assert bench_cli.main([str(path), "score", "--out", str(out), "--no-render"]) == 0
        rows = json.loads((out / "results.json").read_text())["rows"]
        assert [r["id"] for r in rows] == ["sword-foundry-small-r1"] and rows[0]["judged"]["quality"] == 5.0
        assert bench_cli.main([str(path), "score", "--out", str(out), "--no-render"]) == 0
        assert calls.read_text() == "x"            # same board: the verdict was kept
        deliver("sword-baseline-other-r1")
        assert bench_cli.main([str(path), "score", "--out", str(out), "--no-render"]) == 0
        assert calls.read_text() == "xx"           # a new candidate: judged again
        assert len(json.loads((out / "results.json").read_text())["rows"]) == 2
    finally:
        bench_cli.score_run = real_score


def test_forbidden_text_in_an_agents_own_notes_is_not_a_forbidden_call(tmp_path):
    log = tmp_path / "t.jsonl"
    log.write_text(json.dumps({"type": "assistant", "message": {"id": "m", "content": [
        {"type": "tool_use", "name": "Write", "input": {"file_path": "NOTES.md", "content": "I did not use the foundry tool."}},
        {"type": "tool_use", "name": "Bash", "input": {"command": "blender -b"}}]}}) + "\n", encoding="utf-8")
    assert usage.parse("stream-json", log, forbid=["foundry "])["forbidden"] == []


# --- neutral mesh checks ----------------------------------------------------

CUBE_V = [(x, y, z) for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)]
# outward-facing (counter-clockwise seen from outside) quads on the 8 corners above
CUBE_QUADS = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]


def cube_tris(offset: int = 0, quads=CUBE_QUADS) -> list[tuple[int, int, int]]:
    out = []
    for a, b, c, d in quads:
        out += [(a + offset, b + offset, c + offset), (a + offset, c + offset, d + offset)]
    return out


def split_cube(shift=(0.0, 0.0, 0.0), seam_x: float | None = None):
    """Each face gets its own corners (a UV-seamed export). With seam_x, the corners at x = 1 are
    nudged by +/- 2e-6 around seam_x so copies of one corner straddle a weld grid boundary (and
    the near side moves to x = -1, well clear of the weld distance)."""
    verts, tris = [], []
    for face, quad in enumerate(CUBE_QUADS):
        base = len(verts)
        for i in quad:
            x, y, z = CUBE_V[i]
            if seam_x is not None:
                x = -1.0 if x == 0 else seam_x + (2e-6 if face % 2 else -2e-6)
            verts.append((x + shift[0], y + shift[1], z + shift[2]))
        tris += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    return verts, tris


def test_mesh_stats_closed_cube_passes_every_check():
    s = measure.mesh_stats(CUBE_V, cube_tris())
    assert s["mesh_checks"] == {"closed": True, "outward_normals": True, "grounded": True,
                                "no_degenerate": True, "single_part": True}
    assert (s["open_edges"], s["nonmanifold_edges"], s["loose_verts"], s["loose_parts"], s["degenerate_tris"]) == (0, 0, 0, 1, 0)


def test_mesh_stats_welds_split_corners_across_a_grid_boundary():
    verts, tris = split_cube()
    s = measure.mesh_stats(verts, tris)
    assert s["mesh_checks"]["closed"] and s["mesh_checks"]["single_part"] and s["mesh_checks"]["outward_normals"]
    # the far corners sit at x = 1e-5 +/- 2e-6: the copies are 4e-6 apart, either side of a cell edge
    verts, tris = split_cube(seam_x=1e-5)
    s = measure.mesh_stats(verts, tris, weld_tol=1e-5)
    assert s["mesh_checks"]["closed"] is True and s["mesh_checks"]["single_part"] is True
    assert s["open_edges"] == 0


def test_mesh_stats_inverted_open_split_and_degenerate():
    inverted = [(a, c, b) for a, b, c in cube_tris()]
    s = measure.mesh_stats(CUBE_V, inverted)
    assert s["mesh_checks"]["closed"] and s["mesh_checks"]["outward_normals"] is False

    s = measure.mesh_stats(CUBE_V, cube_tris()[:-2])
    assert s["mesh_checks"]["closed"] is False and s["open_edges"] == 4 and s["mesh_checks"]["outward_normals"] is False

    two = [v for v in CUBE_V] + [(x + 3, y, z) for x, y, z in CUBE_V]
    s = measure.mesh_stats(two, cube_tris() + cube_tris(8))
    assert s["loose_parts"] == 2 and s["mesh_checks"]["single_part"] is False and s["mesh_checks"]["closed"]

    # an inner cavity shell facing inward makes outward_normals false
    inner = [(0.25 + 0.5 * x, 0.25 + 0.5 * y, 0.25 + 0.5 * z) for x, y, z in CUBE_V]
    s = measure.mesh_stats(CUBE_V + inner, cube_tris() + [(a, c, b) for a, b, c in cube_tris(8)])
    assert s["mesh_checks"]["outward_normals"] is False

    s = measure.mesh_stats(CUBE_V + [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)],
                           cube_tris() + [(8, 9, 10)])
    assert s["degenerate_tris"] == 1 and s["mesh_checks"]["no_degenerate"] is False

    lifted = [(x, y, z + 0.5) for x, y, z in CUBE_V]
    assert measure.mesh_stats(lifted, cube_tris())["mesh_checks"]["grounded"] is False
    s = measure.mesh_stats(CUBE_V + [(5.0, 5.0, 5.0)], cube_tris())
    assert s["loose_verts"] == 1 and s["mesh_checks"]["single_part"] is False
    empty = measure.mesh_stats([], [])
    assert not any(empty["mesh_checks"].values())


def test_limits_for_mesh_checks_and_sockets():
    checks = {"closed": True, "outward_normals": False, "grounded": True, "no_degenerate": True, "single_part": True}
    stats = {"mesh_checks": checks, "sockets": ["grip", "tip"], "tris": 12}
    got = {c["check"]: c for c in measure.check_limits(stats, {"closed": True, "outward_normals": True, "grounded": False,
                                                               "sockets": ["grip"]})}
    assert got["closed"]["ok"] and not got["outward_normals"]["ok"] and "grounded" not in got
    assert got["sockets"]["ok"] and got["sockets"]["value"] == ["grip", "tip"] and got["sockets"]["limit"] == ["grip"]
    got = {c["check"]: c for c in measure.check_limits(stats, {"sockets": ["Grip", "tip"], "single_part": None})}
    assert not got["sockets"]["ok"] and "single_part" not in got  # names are case-sensitive
    legacy = measure.check_limits({"tris": 12}, {"closed": True, "sockets": ["grip"], "no_degenerate": True})
    assert [(c["check"], c["ok"], c["value"]) for c in legacy] == [
        ("closed", False, None), ("no_degenerate", False, None), ("sockets", False, None)]


def test_suite_validates_mesh_check_limits_and_truth_dir(tmp_path):
    with pytest.raises(ValueError, match="sockets"):
        suites.load(make_suite(tmp_path / "a", SUITE.replace("skinned = true", 'skinned = true\nsockets = "hilt"')))
    with pytest.raises(ValueError, match="closed"):
        suites.load(make_suite(tmp_path / "b", SUITE.replace("skinned = true", 'skinned = true\nclosed = "yes"')))
    with pytest.raises(ValueError, match="sockets"):
        suites.load(make_suite(tmp_path / "c", SUITE.replace("skinned = true", 'skinned = true\nsockets = ["hilt", ""]')))
    with pytest.raises(FileNotFoundError, match="truth"):
        suites.load(make_suite(tmp_path / "d", SUITE.replace("limits = { max_tris = 500 }",
                                                             'limits = { max_tris = 500 }\ntruth_dir = "cases/sword/truth"')))
    path = make_suite(tmp_path / "e", SUITE.replace("limits = { max_tris = 500 }",
                                                    'limits = { max_tris = 500, closed = true, sockets = ["grip"] }\n'
                                                    'truth_dir = "cases/sword/truth"'))
    (path.parent / "cases" / "sword" / "truth").mkdir()
    s = suites.load(path)
    assert s["cases"]["sword"]["truth_dir"] == path.parent / "cases" / "sword" / "truth"
    assert s["cases"]["sword"]["limits"]["sockets"] == ["grip"] and s["cases"]["sword"]["limits"]["closed"] is True
    assert suites.load(make_suite(tmp_path / "f"))["cases"]["sword"]["truth_dir"] is None


# --- truth silhouettes ------------------------------------------------------

def sil(path: Path, size=(40, 50), box=(10, 10, 30, 40), alpha=True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if alpha:
        im = Image.new("RGBA", size, (0, 0, 0, 0))
        im.paste((120, 120, 120, 255), box)
    else:
        im = Image.new("RGB", size, (255, 255, 255))
        im.paste((40, 40, 40), box)
    im.save(path)
    return path


def test_truth_silhouette_iou_is_position_sensitive_and_skips_what_it_cannot_compare(tmp_path):
    pytest.importorskip("PIL")
    renders, truth = tmp_path / "r", tmp_path / "t"
    sil(renders / "front.png")
    sil(truth / "front.png", size=(80, 100), box=(20, 20, 60, 80), alpha=False)  # same shape, 2x, no alpha
    sil(renders / "side.png")
    sil(truth / "side.png", box=(0, 0, 20, 30))                                   # same shape, shifted
    sil(renders / "back.png")
    sil(truth / "back.png", size=(50, 50))                                        # other aspect: skipped
    sil(renders / "threeq.png")                                                   # no truth view: skipped
    got = measure.truth_silhouette_iou(renders, truth)
    assert set(got["views"]) == {"front", "side"}
    assert got["views"]["front"] == 1.0 and got["views"]["side"] < 1.0
    assert got["mean"] == round((1.0 + got["views"]["side"]) / 2, 4)
    sil(tmp_path / "t2" / "back.png", box=(0, 0, 5, 5))
    assert measure.truth_silhouette_iou(renders, tmp_path / "t2") == {"views": {"back": 0.0}, "mean": 0.0}
    assert measure.truth_silhouette_iou(renders, tmp_path / "empty") == {"views": {}, "mean": None}


def test_score_run_remeasures_legacy_stats_and_scores_truth(tmp_path, monkeypatch):
    path = make_suite(tmp_path, SUITE.replace("repeats = 2", "repeats = 1").replace(
        "limits = { max_tris = 500 }", 'limits = { max_tris = 500 }\ntruth_dir = "cases/sword/truth"'))
    sil(path.parent / "cases" / "sword" / "truth" / "front.png")
    s = suites.load(path)
    out = tmp_path / "out"
    suites.prepare(s, out)
    run = {"id": "sword-foundry-small-r1", "case": "sword", "arm": "foundry", "agent": "small", "repeat": 1}
    glb = out / "runs" / run["id"] / "deliver" / "model.glb"
    glb.parent.mkdir()
    glb.write_bytes(b"glTF")
    scores = out / "scores" / run["id"]
    scores.mkdir(parents=True)
    (scores / "stats.json").write_text(json.dumps({"tris": 10}), encoding="utf-8")  # measured before mesh checks
    sil(scores / "front.png")
    fresh = {"tris": 12, "height_m": 1.0, "armatures": 1, "deforming_bones": 1, "skinned_vert_share": 1.0,
             "bone_parented_meshes": 0, "mesh_checks": {}, "sockets": []}
    calls = []
    monkeypatch.setattr(measure, "measure", lambda b, g, o, frame=None: calls.append(o) or fresh)
    scored = bench_cli.score_run(s, out, run, "blender")
    assert calls and scored["stats"]["tris"] == 12 and scored["truth_iou"] == {"views": {"front": 1.0}, "mean": 1.0}
    (scores / "stats.json").write_text(json.dumps(fresh), encoding="utf-8")
    calls.clear()
    bench_cli.score_run(s, out, run, "blender")
    assert not calls  # current cache is kept

    plain = suites.load(make_suite(tmp_path / "p", SUITE.replace("repeats = 2", "repeats = 1")))
    assert bench_cli.score_run(plain, out, run, None)["truth_iou"] is None

    rows = [{**row("f1", "foundry", 2.0, 1000, 600, 7.0), "truth_iou": {"views": {}, "mean": 0.8125}},
            row("b1", "baseline", 6.0, 4000, 1800, 6.5)]
    assert report.flat(rows[0])["truth_iou"] == 0.8125 and report.flat(rows[1])["truth_iou"] is None
    text = report.markdown("demo", rows, "baseline")
    assert "truth IoU" in text and "0.81" in text


# --- Blender: the same checks on real imported .glb files --------------------

def write_glb(path: Path, parts, empties=()) -> Path:
    """A minimal glTF binary: one mesh node per (verts, tris) part, plus named empty nodes."""
    import struct
    blob, views, accessors, meshes = b"", [], [], []
    for verts, tris in parts:
        pos = b"".join(struct.pack("<3f", *v) for v in verts)
        idx = b"".join(struct.pack("<3I", *t) for t in tris)
        for data, target in ((pos, 34962), (idx, 34963)):
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data), "target": target})
            blob += data
        accessors += [{"bufferView": len(views) - 2, "componentType": 5126, "count": len(verts), "type": "VEC3",
                       "min": [min(v[i] for v in verts) for i in range(3)],
                       "max": [max(v[i] for v in verts) for i in range(3)]},
                      {"bufferView": len(views) - 1, "componentType": 5125, "count": 3 * len(tris), "type": "SCALAR"}]
        meshes.append({"primitives": [{"attributes": {"POSITION": len(accessors) - 2}, "indices": len(accessors) - 1}]})
    nodes = [{"mesh": i, "name": f"part{i}"} for i in range(len(meshes))] + [{"name": n, "translation": [0, 1, 0]} for n in empties]
    gltf = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes,
            "meshes": meshes, "buffers": [{"byteLength": len(blob)}], "bufferViews": views, "accessors": accessors}
    js = json.dumps(gltf).encode()
    js += b" " * (-len(js) % 4)
    blob += b"\0" * (-len(blob) % 4)
    body = struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(blob), b"BIN\0") + blob
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body)
    return path


def _has_blender() -> bool:
    from foundry import blender_run
    try:
        blender_run.find()
        return True
    except blender_run.BlenderMissing:
        return False


def test_bench_job_compiles():
    import py_compile
    py_compile.compile(str(measure.JOB), doraise=True)


@pytest.mark.skipif(not _has_blender(), reason="Blender not installed")
def test_bench_job_mesh_checks_on_real_glbs(tmp_path):
    from foundry import blender_run
    blender = blender_run.find()
    two_v = list(CUBE_V) + [(x + 3, y, z) for x, y, z in CUBE_V]
    cases = {  # name: (parts as separate mesh nodes, empties, the same mesh as one soup)
        "seamed": ([split_cube()], ("grip", "tip")),
        "inverted": ([(CUBE_V, [(a, c, b) for a, b, c in cube_tris()])], ()),
        "open": ([(CUBE_V, cube_tris()[:-2])], ()),
        "two": ([(CUBE_V, cube_tris()), (two_v[8:], cube_tris())], ()),
    }
    got = {}
    for name, (parts, empties) in cases.items():
        glb = write_glb(tmp_path / f"{name}.glb", parts, empties)
        got[name] = measure.measure(blender, glb, tmp_path / name)
        verts, tris = [], []
        for pv, pt in parts:
            tris += [(a + len(verts), b + len(verts), c + len(verts)) for a, b, c in pt]
            verts += list(pv)
        pure = measure.mesh_stats(verts, tris)
        assert got[name]["mesh_checks"] == pure["mesh_checks"], name
        for key in ("open_edges", "nonmanifold_edges", "loose_verts", "loose_parts", "degenerate_tris"):
            assert got[name][key] == pure[key], (name, key)
    assert got["seamed"]["mesh_checks"]["closed"] and got["seamed"]["mesh_checks"]["single_part"]
    assert got["seamed"]["sockets"] == ["grip", "tip"]
    assert got["inverted"]["mesh_checks"]["outward_normals"] is False
    assert got["open"]["mesh_checks"]["closed"] is False
    assert got["two"]["mesh_checks"]["single_part"] is False and got["two"]["mesh_objects"] == 2
    assert json.loads((tmp_path / "two" / "stats.json").read_text())["loose_parts"] == 2


# --- revise: round 2 from an earlier run ------------------------------------

REVISE = SUITE.replace("repeats = 2", "repeats = 1").replace(
    "limits = { max_tris = 500 }",
    'limits = { max_tris = 500 }\nchange = "Make the blade longer."\nkeep = "The guard and grip as they are."')


def round_one(tmp_path: Path, deliver: bool = True) -> Path:
    """A finished round 1: run folders with a model, its arm's sources, and files round 2 must not see."""
    s1 = suites.load(make_suite(tmp_path / "r1", SUITE.replace("repeats = 2", "repeats = 1")))
    out1 = tmp_path / "out1"
    suites.prepare(s1, out1)
    for run in suites.matrix(s1):
        rd = out1 / "runs" / run["id"]
        if deliver:
            (rd / "deliver").mkdir()
            (rd / "deliver" / "model.glb").write_bytes(b"glTF r1 " + run["id"].encode())
            (rd / "deliver" / "NOTES.md").write_text("## Friction\n- round one\n", encoding="utf-8")
            (rd / "deliver" / "front.png").write_bytes(b"png")
        sources = {"foundry": ["sword_a.json", "profile.toml", "deliver/recipe.json", "work/build.py"],
                   "baseline": ["scripts/make_sword.py", "work/sizes.json"]}[run["arm"]]
        junk = ["NOTES.md", "work/NOTES.md", "reference.v2.json", "work/render.png", "work/render.jpg", "work/r.jpeg",
                "work/r.webp", "work/__pycache__/build.cpython-312.pyc", "work/__pycache__/cache.json",
                "work/old.pyc", "work/old.pyo", "work/draft.glb", ".git/hooks/hook.py"]
        for rel in sources + junk:
            f = rd / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(f"{run['arm']} {rel}", encoding="utf-8")
    return out1


def files_under(folder: Path) -> list[str]:
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


def revise_suite(tmp_path: Path, out1: Path, text: str = REVISE) -> Path:
    return make_suite(tmp_path / "r2", text.replace('name = "demo"', f'name = "demo"\nstart_from = "{out1.as_posix()}"'))


def test_revise_suite_starts_each_run_from_its_round_one_model(tmp_path):
    out1 = round_one(tmp_path)
    s = suites.load(revise_suite(tmp_path, out1))
    assert s["start_from"] == out1.resolve()
    assert s["cases"]["sword"]["change"] == "Make the blade longer." and s["cases"]["sword"]["keep_region"] is None
    out2 = tmp_path / "out2"
    assert len(suites.prepare(s, out2)) == 2
    rd = out2 / "runs" / "sword-foundry-small-r1"
    assert (rd / "previous" / "deliver" / "model.glb").read_bytes() == b"glTF r1 sword-foundry-small-r1"
    # sources keep their relative paths; task, notes, reference, renders and caches stay behind
    assert files_under(rd / "previous") == ["deliver/model.glb", "deliver/recipe.json", "profile.toml",
                                            "sword_a.json", "work/build.py"]
    task = (rd / "TASK.md").read_text(encoding="utf-8")
    assert "## Revision\n\n- **Change:** Make the blade longer.\n- **Keep:** The guard and grip as they are." in task
    assert "previous/deliver/model.glb" in task and "round one" not in task
    assert "source files" in task and "`previous/`" in task
    assert not (rd / "deliver").exists()


def test_revise_carries_over_each_arms_own_sources(tmp_path):
    s = suites.load(revise_suite(tmp_path, round_one(tmp_path)))
    out2 = tmp_path / "out2"
    suites.prepare(s, out2)
    want = {"foundry": ["deliver/model.glb", "deliver/recipe.json", "profile.toml", "sword_a.json", "work/build.py"],
            "baseline": ["deliver/model.glb", "scripts/make_sword.py", "work/sizes.json"]}
    for arm, files in want.items():
        previous = out2 / "runs" / f"sword-{arm}-small-r1" / "previous"
        assert files_under(previous) == files  # so no TASK.md or NOTES.md either
        for rel in files[1:]:
            assert (previous / rel).read_text(encoding="utf-8") == f"{arm} {rel}"


def test_revise_leaves_out_notes_with_a_source_suffix(tmp_path):
    out1 = round_one(tmp_path)
    (out1 / "runs" / "sword-foundry-small-r1" / "deliver" / "log.json").write_text("{}", encoding="utf-8")
    text = REVISE.replace('name = "demo"', 'name = "demo"\nnotes = "deliver/log.json"')
    suites.prepare(suites.load(revise_suite(tmp_path, out1, text)), tmp_path / "out2")
    previous = tmp_path / "out2" / "runs" / "sword-foundry-small-r1" / "previous"
    assert (previous / "deliver" / "recipe.json").is_file() and not (previous / "deliver" / "log.json").exists()


def test_revise_does_not_follow_links_out_of_the_round_one_run(tmp_path):
    out1 = round_one(tmp_path)
    r1 = out1 / "runs" / "sword-foundry-small-r1"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.json").write_text("{}", encoding="utf-8")
    try:
        (r1 / "linked.json").symlink_to(outside / "secret.json")
        (r1 / "linked_dir").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks not permitted here")
    suites.prepare(suites.load(revise_suite(tmp_path, out1)), tmp_path / "out2")
    assert not [f for f in files_under(tmp_path / "out2" / "runs" / r1.name / "previous") if "linked" in f]


def test_revise_prepare_checks_every_run_before_making_any_folder(tmp_path):
    out1 = round_one(tmp_path)
    more = suites.load(revise_suite(tmp_path / "a", out1, REVISE.replace("repeats = 1", "repeats = 2")))
    with pytest.raises(ValueError, match="sword-foundry-small-r2.*available.*sword-foundry-small-r1"):
        suites.prepare(more, tmp_path / "a" / "out2")
    assert not (tmp_path / "a" / "out2" / "runs").exists()

    undelivered = round_one(tmp_path / "b", deliver=False)
    s = suites.load(revise_suite(tmp_path / "b", undelivered))
    with pytest.raises(FileNotFoundError, match="deliver/model.glb"):
        suites.prepare(s, tmp_path / "b" / "out2")
    assert not (tmp_path / "b" / "out2" / "runs").exists()

    with pytest.raises(FileNotFoundError, match="run_index.json"):
        suites.load(revise_suite(tmp_path / "c", tmp_path / "c"))


@pytest.mark.parametrize("region", ["[0.5, 0.1, 0.4, 0.9]", "[0, 0, 1]", "[0, 0, 0, 1.2, 1, 1]", '["a", 0, 1, 1]'])
def test_keep_region_must_be_an_image_box_or_a_box_in_round_one_bounds(tmp_path, region):
    text = SUITE.replace("limits = { max_tris = 500 }", f"limits = {{ max_tris = 500 }}\nkeep_region = {region}")
    with pytest.raises(ValueError, match="keep_region.*x0, y0, x1, y1.*xmin"):
        suites.load(make_suite(tmp_path, text))


def test_keep_region_loads_as_floats(tmp_path):
    text = SUITE.replace("limits = { max_tris = 500 }", "limits = { max_tris = 500 }\nkeep_region = [0, 0.5, 1, 1]")
    assert suites.load(make_suite(tmp_path, text))["cases"]["sword"]["keep_region"] == [0.0, 0.5, 1.0, 1.0]


def render(path: Path, boxes=(), size=(80, 100)) -> Path:
    """A transparent render with opaque boxes: [((x0, y0, x1, y1), (r, g, b)), ...]."""
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    for box, rgb in boxes:
        im.paste((*rgb, 255), box)
    im.save(path)
    return path


def test_camera_constants_match_bench_job():
    import ast
    tree = ast.parse(measure.JOB.read_text(encoding="utf-8"))
    got = {t.id: ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
           for t in node.targets if isinstance(t, ast.Name) and t.id.startswith(("FRAME_", "VIEW_ANGLES"))}
    assert got == {"FRAME_SPAN_PAD": measure.FRAME_SPAN_PAD, "FRAME_ORTHO_PAD": measure.FRAME_ORTHO_PAD,
                   "FRAME_ASPECT": measure.FRAME_ASPECT, "VIEW_ANGLES": measure.VIEW_ANGLES}


def test_box_in_round_one_bounds_projects_to_each_view():
    import math
    lo, hi = [-0.5, -0.5, 0.0], [0.5, 0.5, 1.0]
    # height 1 * 1.12 * 1.25 = 1.4, width 1.12; a 0.5 m cube in the middle
    want = (0.5 - 0.25 / 1.12, 0.5 - 0.25 / 1.4, 0.5 + 0.25 / 1.12, 0.5 + 0.25 / 1.4)
    for view in ("front", "side"):
        got = measure.project_region([0.25, 0.25, 0.25, 0.75, 0.75, 0.75], lo, hi, *measure.VIEW_ANGLES[view])
        assert all(math.isclose(g, w, abs_tol=0.01) for g, w in zip(got, want)), view
    # the front half (low y) is on the left in the side view (camera on +X), and not visible apart in front
    side = measure.project_region([0, 0, 0, 1, 0.5, 1], lo, hi, *measure.VIEW_ANGLES["side"])
    assert math.isclose(side[0], 0.5 - 0.5 / 1.12, abs_tol=0.01) and math.isclose(side[2], 0.5, abs_tol=0.01)
    front = measure.project_region([0, 0, 0, 1, 0.5, 1], lo, hi, *measure.VIEW_ANGLES["front"])
    assert math.isclose(front[0], 0.5 - 0.5 / 1.12, abs_tol=0.01) and math.isclose(front[2], 0.5 + 0.5 / 1.12, abs_tol=0.01)


def test_revise_checks_identical_edit_inside_and_edit_outside(tmp_path):
    grey = ((20, 20, 60, 80), (120, 120, 120))
    for v in ("front", "threeq", "side", "back"):
        render(tmp_path / "r1" / f"{v}.png", [grey])
        render(tmp_path / "same" / f"{v}.png", [grey])
        render(tmp_path / "outside" / f"{v}.png", [grey, ((0, 85, 80, 100), (255, 0, 0))])   # below the box
        render(tmp_path / "recolour" / f"{v}.png", [((20, 20, 60, 80), (120, 120, 200))])
    top = [0.0, 0.0, 1.0, 0.8]  # rows 0..80: the grey block, not the strip at the bottom
    same = measure.revise_checks(tmp_path / "r1", tmp_path / "same", top)
    assert set(same["views"]) == {"front", "threeq", "side", "back"}
    assert same["views"]["front"] == {"rect": [0.0, 0.0, 1.0, 0.8], "mask_iou": 1.0, "rgb_l1": 0.0, "psnr": 99.0}
    assert (same["mean_mask_iou"], same["mean_rgb_l1"], same["mean_psnr"]) == (1.0, 0.0, 99.0)
    assert measure.revise_checks(tmp_path / "r1", tmp_path / "outside", top)["mean_rgb_l1"] == 0.0
    assert measure.revise_checks(tmp_path / "r1", tmp_path / "outside", [0, 0, 1, 1])["mean_mask_iou"] < 1.0
    recol = measure.revise_checks(tmp_path / "r1", tmp_path / "recolour", top)
    assert recol["mean_mask_iou"] == 1.0 and recol["mean_rgb_l1"] == round(80 / 3 / 255, 4)
    assert 0 < recol["mean_psnr"] < 99.0


def test_revise_checks_empty_crop_and_box_in_bounds(tmp_path):
    for v in ("front", "side"):
        render(tmp_path / "r1" / f"{v}.png", [((30, 30, 50, 70), (90, 90, 90))])
        render(tmp_path / "r2" / f"{v}.png", [((30, 30, 50, 70), (90, 90, 90))])
    empty = measure.revise_checks(tmp_path / "r1", tmp_path / "r2", [0.0, 0.0, 0.2, 0.2])
    assert empty["views"]["front"]["mask_iou"] == 1.0 and empty["views"]["front"]["rgb_l1"] is None
    assert empty["mean_rgb_l1"] is None and empty["mean_psnr"] is None and empty["mean_mask_iou"] == 1.0

    region = [0.25, 0.25, 0.25, 0.75, 0.75, 0.75]
    with pytest.raises(ValueError, match="r1_stats.*bbox_min"):
        measure.revise_checks(tmp_path / "r1", tmp_path / "r2", region)
    stats = {"bbox_min": [-0.5, -0.5, 0.0], "bbox_max": [0.5, 0.5, 1.0]}
    got = measure.revise_checks(tmp_path / "r1", tmp_path / "r2", region, stats)
    assert set(got["views"]) == {"front", "side"}  # views missing on either side are skipped
    assert got["views"]["side"]["rect"] == [0.2768, 0.3214, 0.7232, 0.6786]
    assert got["mean_mask_iou"] == 1.0 and got["mean_psnr"] == 99.0


def revise_scored(tmp_path: Path, region: str = "[0.0, 0.0, 1.0, 1.0]"):
    """A round-2 suite with a keep_region, prepared, its first run delivered."""
    out1 = round_one(tmp_path)
    text = REVISE.replace('keep = "', f'keep_region = {region}\nkeep = "')
    s = suites.load(revise_suite(tmp_path, out1, text))
    out2 = tmp_path / "out2"
    suites.prepare(s, out2)
    run = suites.matrix(s)[0]
    glb = out2 / "runs" / run["id"] / "deliver" / "model.glb"
    glb.parent.mkdir()
    glb.write_bytes(b"glTF r2")
    return s, out1, out2, run


def fake_measure(calls: list):
    def go(blender, glb, out_dir, frame=None):
        calls.append(frame)
        for v in measure.REVISE_VIEWS:
            render(out_dir / f"{v}.png", [((20, 20, 60, 80), (120, 120, 120))])
        stats = {"tris": 12, "height_m": 1.0, "armatures": 1, "deforming_bones": 1, "skinned_vert_share": 1.0,
                 "bone_parented_meshes": 0, "mesh_checks": {}, "framed_from": str(frame) if frame else None}
        (out_dir / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
        return stats
    return go


def test_score_run_for_a_revision_needs_round_one_frame_and_reuses_it(tmp_path, monkeypatch):
    import os
    s, out1, out2, run = revise_scored(tmp_path)
    calls = []
    monkeypatch.setattr(measure, "measure", fake_measure(calls))
    r1_scores = out1 / "scores" / run["id"]
    row = bench_cli.score_run(s, out2, run, "blender")
    assert not calls and not row["delivered"] and row["error"] == f"missing round-1 frame/views at {r1_scores}"
    assert row["r1_id"] == run["id"] and row["r1_cost_usd"] is None

    (out1 / "results.json").write_text(json.dumps({"rows": [{"id": run["id"], "usage": {"cost_usd": 3.0}}]}), encoding="utf-8")
    frame = r1_scores / "stats.json"
    r1_scores.mkdir(parents=True)
    frame.write_text(json.dumps({"bbox_min": [-0.5, -0.5, 0.0], "bbox_max": [0.5, 0.5, 1.0]}), encoding="utf-8")
    row = bench_cli.score_run(s, out2, run, "blender")  # stats there, views not
    assert not calls and not row["delivered"] and "missing round-1" in row["error"]
    for v in measure.REVISE_VIEWS:
        render(r1_scores / f"{v}.png", [((20, 20, 60, 80), (120, 120, 120))])

    row = bench_cli.score_run(s, out2, run, "blender")
    assert calls == [frame] and row["delivered"] and row["r1_cost_usd"] == 3.0
    assert row["preservation"]["mean_mask_iou"] == 1.0 and row["preservation"]["mean_rgb_l1"] == 0.0
    bench_cli.score_run(s, out2, run, "blender")
    assert len(calls) == 1  # same frame, nothing newer: the cache holds

    stats_path = out2 / "scores" / run["id"] / "stats.json"
    stats_path.write_text(json.dumps({**json.loads(stats_path.read_text()), "framed_from": None}), encoding="utf-8")
    bench_cli.score_run(s, out2, run, "blender")
    assert len(calls) == 2  # rendered with its own framing: measured again

    later = stats_path.stat().st_mtime + 100
    os.utime(frame, (later, later))  # round 1 measured again since
    bench_cli.score_run(s, out2, run, "blender")
    assert len(calls) == 3


def test_judge_case_for_a_revision_shows_round_one_above_round_two(tmp_path):
    script = tmp_path / "judge.py"
    script.write_text("import json, sys\np = json.load(sys.stdin)\n"
                      "print(json.dumps({'scores': {k: {c: 5 for c in p['criteria']} for k in p['candidates']}}))\n",
                      encoding="utf-8")
    out1 = round_one(tmp_path)
    cmd = f'"{Path(sys.executable).as_posix()}" "{script.as_posix()}"'
    s = suites.load(revise_suite(tmp_path, out1, REVISE.replace("passes = 2", f"passes = 1\ncmd = '{cmd}'")))
    out2 = tmp_path / "out2"
    rid = "sword-foundry-small-r1"
    rows = [{"id": rid, "case": "sword", "delivered": True, "stats": {"tris": 1}}]
    views = bench_cli.RIGGED_VIEWS  # the suite's limits ask for skinning
    for v in views:
        render(out2 / "scores" / rid / f"{v}.png", [((0, 0, 80, 100), (0, 0, 255))], size=(80, 100))
    for v in views[:-1]:
        render(out1 / "scores" / rid / f"{v}.png", [((0, 0, 80, 100), (255, 0, 0))], size=(80, 100))
    with pytest.raises(RuntimeError, match=f"{rid}.*'{views[-1]}'"):
        bench_cli.judge_case(s, out2, "sword", rows)
    render(out1 / "scores" / rid / f"{views[-1]}.png", [((0, 0, 80, 100), (255, 0, 0))], size=(80, 100))

    judged = bench_cli.judge_case(s, out2, "sword", rows)
    assert judged[rid]["quality"] == 5.0
    pdir = out2 / "judge" / "sword" / "pass1"
    payload = json.loads((pdir / "payload.json").read_text())
    assert payload["rows"] == ["before", "after"] and payload["views"] == views
    strip = Image.open(pdir / "A.png").convert("RGB")
    assert strip.size[1] == 30 + 2 * (280 + 10)
    assert strip.getpixel((20, 30 + 140)) == (255, 0, 0)         # round 1 on top
    assert strip.getpixel((20, 30 + 290 + 140)) == (0, 0, 255)   # round 2 below


def test_report_revision_costs_with_partial_and_zero_round_one(tmp_path):
    keep = {"mean_mask_iou": 0.95, "mean_rgb_l1": 0.02}
    rows = [{**row("a", "foundry", 1.0, 100, 60, 7.0), "r1_id": "a", "r1_cost_usd": 4.0, "preservation": keep},
            {**row("b", "foundry", 1.0, 100, 60, 7.0), "r1_id": "b", "r1_cost_usd": None},
            {**row("c", "foundry", 1.0, 100, 60, 7.0), "r1_id": "c", "r1_cost_usd": 0.0},
            {**row("d", "foundry", None, 100, 60, 7.0), "r1_id": "d", "r1_cost_usd": 2.0}]
    got = {r["id"]: r for r in map(report.flat, rows)}
    assert (got["a"]["r1_plus_r2_cost"], got["a"]["r2_over_r1_ratio"], got["a"]["mean_mask_iou"], got["a"]["mean_rgb_l1"]) \
        == (5.0, 0.25, 0.95, 0.02)
    assert got["b"]["r1_plus_r2_cost"] is None and got["b"]["r2_over_r1_ratio"] is None
    assert got["c"]["r1_plus_r2_cost"] == 1.0 and got["c"]["r2_over_r1_ratio"] is None
    assert got["d"]["r1_plus_r2_cost"] is None and got["d"]["r2_over_r1_ratio"] is None
    text = report.markdown("demo", rows, None)
    assert "## Revision" in text and "| a | 4.00 | 1.00 | 5.00 | 0.25 | 0.950 | 0.020 |" in text
    assert "| b | - | 1.00 | - | - | - | - |" in text and "| c | 0.00 | 1.00 | 1.00 | - | - | - |" in text
    assert "## Revision" not in report.markdown("demo", [row("x", "foundry", 1.0, 100, 60, 7.0)], None)


@pytest.mark.skipif(not _has_blender(), reason="Blender not installed")
def test_bench_job_frames_on_round_one_bounds(tmp_path):
    from foundry import blender_run
    blender = blender_run.find()
    glb = write_glb(tmp_path / "cube.glb", [(CUBE_V, cube_tris())])
    plain = measure.measure(blender, glb, tmp_path / "plain")
    assert plain["framed_from"] is None
    r1 = tmp_path / "r1_stats.json"
    r1.write_text(json.dumps({"bbox_min": [-1.5, -1.5, 0.0], "bbox_max": [2.5, 2.5, 4.0]}), encoding="utf-8")
    framed = measure.measure(blender, glb, tmp_path / "framed", frame=r1)
    on_disk = json.loads((tmp_path / "framed" / "stats.json").read_text())
    assert framed["framed_from"] == on_disk["framed_from"] == str(r1)
    assert framed["bbox_max"] == plain["bbox_max"]  # the model's own bounds are still reported

    def covered(path):
        return Image.open(path).getchannel("A").point(lambda a: 255 if a > 127 else 0).histogram()[255]
    # framed on bounds four times as large: the cube covers about a sixteenth as many pixels
    ratio = covered(tmp_path / "framed" / "front.png") / covered(tmp_path / "plain" / "front.png")
    assert 0.04 < ratio < 0.09


# --- the public suite and published results ---------------------------------

REPO = Path(__file__).resolve().parent.parent
PUBLIC = REPO / "bench" / "public"
PUBLIC_CASES = ("chalice", "lantern", "pillar", "anvil", "shield", "crate")
TRUTH_CASES = ("chalice", "lantern", "pillar")


def _check_private():
    sys.path.insert(0, str(REPO / "tools"))
    try:
        import check_private
    finally:
        sys.path.pop(0)
    return check_private


def test_public_suite_loads_with_cc0_sources_truth_and_no_private_data():
    s = suites.load(PUBLIC / "suite.toml")
    assert tuple(s["cases"]) == PUBLIC_CASES and s["baseline"] == "baseline"
    for name, case in s["cases"].items():
        assert case["reference"] == PUBLIC / "cases" / name / "reference.png" and case["reference"].is_file()
        source = (case["reference"].parent / "SOURCE.md").read_text(encoding="utf-8")
        assert "CC0-1.0" in source and "generate.py" in source, name
        if name in TRUTH_CASES:
            assert case["truth_dir"] == PUBLIC / "cases" / name / "truth"
            assert sorted(p.name for p in case["truth_dir"].glob("*.png")) == ["back.png", "front.png", "side.png", "threeq.png"]
        else:
            assert case["truth_dir"] is None
    cp = _check_private()
    files = [p for p in PUBLIC.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    assert files and not [prob for p in files
                          for prob in cp.check_file(p.relative_to(REPO).as_posix(), p.read_bytes(), [])]


def test_public_generator_imports_nothing_from_the_foundry():
    import ast
    tree = ast.parse((PUBLIC / "generate.py").read_text(encoding="utf-8"))
    names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    names += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert names and not [m for m in names if m.split(".")[0] in ("foundry", "bpy", "bmesh", "mathutils")]
    assert {m.split(".")[0] for m in names} <= {"__future__", "argparse", "math", "pathlib", "PIL"}


def _mask(path: Path, background=None):
    im = Image.open(path)
    if background is None:
        return im.getchannel("A").point(lambda a: 255 if a > 0 else 0).tobytes()
    data, bg = im.convert("RGB").tobytes(), bytes(background)
    return bytes(0 if data[i:i + 3] == bg else 255 for i in range(0, len(data), 3))


def _iou(a: bytes, b: bytes) -> float:
    both = sum(1 for x, y in zip(a, b) if x and y)
    either = sum(1 for x, y in zip(a, b) if x or y)
    return both / either if either else 1.0


def test_public_generator_is_deterministic_and_matches_the_committed_images(tmp_path):
    pytest.importorskip("PIL")
    import subprocess
    for d in ("a", "b"):
        subprocess.run([sys.executable, str(PUBLIC / "generate.py"), "--out", str(tmp_path / d)], check=True,
                       capture_output=True)
    made = sorted(p.relative_to(tmp_path / "a").as_posix() for p in (tmp_path / "a").rglob("*.png"))
    assert len(made) == len(PUBLIC_CASES) + 4 * len(TRUTH_CASES)
    for rel in made:
        one, two = Image.open(tmp_path / "a" / rel).convert("RGBA"), Image.open(tmp_path / "b" / rel).convert("RGBA")
        assert one.size == two.size and one.tobytes() == two.tobytes(), rel
    for name in PUBLIC_CASES:
        assert (tmp_path / "a" / "cases" / name / "SOURCE.md").read_text(encoding="utf-8") == \
            (PUBLIC / "cases" / name / "SOURCE.md").read_text(encoding="utf-8")
        panel_grey = Image.open(PUBLIC / "cases" / name / "reference.png").convert("RGB").getpixel((20, 20))
        assert _iou(_mask(PUBLIC / "cases" / name / "reference.png", panel_grey),
                    _mask(tmp_path / "a" / "cases" / name / "reference.png", panel_grey)) >= 0.99, name
    for name in TRUTH_CASES:
        for view in ("front", "threeq", "side", "back"):
            committed = PUBLIC / "cases" / name / "truth" / f"{view}.png"
            im = Image.open(committed)
            assert im.size == (800, 1000) and im.mode == "RGBA"
            x0, y0, x1, y1 = im.getchannel("A").getbbox()  # non-empty, centred on the frame
            assert abs((x0 + x1) / 2 - 400) <= 3 and abs((y0 + y1) / 2 - 500) <= 30, (name, view)
            assert _iou(_mask(committed), _mask(tmp_path / "a" / "cases" / name / "truth" / f"{view}.png")) >= 0.99


# built in pieces so this file's own text passes tools/check_private.py
FAKE_HOME, FAKE_EMAIL = "C:" + "\\Users\\someone\\secret", "bad" + "@private.org"
PRIVATE_BITS = (FAKE_HOME, FAKE_EMAIL, "the private friction", "the private error",
                "the private judge note")


def publish_fixture(tmp_path: Path, source: bool = True):
    path = make_suite(tmp_path, SUITE.replace("repeats = 2", "repeats = 1"))
    if source:
        (path.parent / "cases" / "sword" / "SOURCE.md").write_text("Made by hand. CC0-1.0.\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    row = {"id": "sword-foundry-small-r1", "case": "sword", "arm": "foundry", "agent": "small", "repeat": 1,
           "delivered": True, "limits_ok": True, "limits": [{"check": "max_tris", "ok": True, "value": 10}],
           "stats": {"tris": 10, "file": "model.glb", "framed_from": FAKE_HOME + "\\stats.json"},
           "truth_iou": None, "preservation": None,
           "usage": {"finished": True, "cost_usd": 1.5, "seconds": None, "turns": 4, "tokens": {"total": 100},
                     "tool_calls": {"Bash": 2}, "tool_errors": 0, "looks": 1,
                     "forbidden": ["ran cat " + FAKE_HOME + "\\x"], "transcript": "raw text"},
           "timing": {"seconds": 600.0, "exit": 0, "timed_out": False, "cmd": "agent " + FAKE_HOME},
           "friction": "the private friction, mail " + FAKE_EMAIL, "error": "the private error",
           "judged": {"criteria": {"overall": 7.0}, "passes": 2, "quality": 7.0, "notes": ["the private judge note"]},
           "transcript_path": FAKE_HOME + "\\log.jsonl"}
    (out / "results.json").write_text(json.dumps({"suite": "demo", "rows": [row]}), encoding="utf-8")
    pdir = out / "judge" / "sword" / "pass1"
    pdir.mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(pdir / "board.png")
    (pdir / "stray.glb").write_bytes(b"glTF")
    (pdir / "payload.json").write_text("{}", encoding="utf-8")
    (out / "logs").mkdir()
    (out / "logs" / "sword-foundry-small-r1.jsonl").write_text("{}", encoding="utf-8")
    return path, out


def test_scrub_results_keeps_only_publishable_keys_and_redacts_private_strings(tmp_path):
    raw = json.loads(publish_fixture(tmp_path)[1].joinpath("results.json").read_text(encoding="utf-8"))
    raw["rows"][0]["stats"]["note"] = f"under {tmp_path} and from noreply@anthropic.com"
    got = report.scrub_results(raw, root=tmp_path)
    assert set(got) == {"suite", "rows"} and got["suite"] == "demo"
    row = got["rows"][0]
    assert not {"friction", "error", "transcript_path"} & set(row)
    assert set(row["judged"]) == {"criteria", "passes", "quality"}
    assert set(row["timing"]) == {"seconds", "exit", "timed_out"} and "transcript" not in row["usage"]
    assert row["stats"]["note"] == "under <foundry> and from noreply@anthropic.com"
    text = json.dumps(got)
    assert not [bit for bit in PRIVATE_BITS if bit in text] and "someone" not in text
    assert raw["rows"][0]["friction"]  # the input is left alone
    assert report.markdown("demo", got["rows"], "baseline") == report.markdown("demo", got["rows"], "baseline")


def test_report_publish_writes_scrubbed_results_report_and_boards_only(tmp_path, capsys):
    path, out = publish_fixture(tmp_path)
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
    cp = _check_private()
    for name in ("results.json", "report.md"):
        assert cp.check_file(f"docs/bench/demo/2026-01-01/{name}", (pub / name).read_bytes(), []) == []


def test_report_publish_refuses_a_case_without_source(tmp_path, capsys):
    path, out = publish_fixture(tmp_path, source=False)
    pub = tmp_path / "published"
    assert bench_cli.main([str(path), "report", "--out", str(out), "--no-ledger", "--publish", "--publish-dir", str(pub)]) == 1
    msg = capsys.readouterr().out
    assert "SOURCE.md" in msg and "sword" in msg and not pub.exists()


# --- named judges -------------------------------------------------------------

HUMAN_JUDGE = Path(__file__).resolve().parents[1] / "bench" / "judges" / "human_judge.py"


def scorer(tmp_path: Path, name: str, score: float) -> str:
    """A judge command that scores every candidate `score` and logs one 'x' per call to <name>.calls."""
    script = tmp_path / f"{name}_judge.py"
    script.write_text(
        "import json, sys, pathlib\n"
        "p = json.load(sys.stdin)\n"
        "log = pathlib.Path(sys.argv[1]); log.write_text((log.read_text() if log.exists() else '') + 'x')\n"
        f"print(json.dumps({{'scores': {{k: {{c: {score} for c in p['criteria']}} for k in p['candidates']}},"
        " 'notes': {k: 'n' for k in p['candidates']}}))\n", encoding="utf-8")
    return f'"{Path(sys.executable).as_posix()}" "{script.as_posix()}" "{(tmp_path / (name + ".calls")).as_posix()}"'


def judges_suite(tmp_path: Path, judges: dict[str, tuple[str, str]]) -> Path:
    tables = "".join(f"[judges.{n}]\ncmd = '{c}'\n" + (f'family = "{f}"\n' if f else "") for n, (c, f) in judges.items())
    text = SUITE.replace('transcript = "stream-json"', 'transcript = "stream-json"\nfamily = "claude"') + tables
    return make_suite(tmp_path, text)


def test_named_judges_and_agent_family_load(tmp_path):
    s = suites.load(judges_suite(tmp_path, {"ana": ("judge-a", "gemini"), "sam": ("judge-b", "")}))
    assert s["judge"]["judges"] == [{"name": "ana", "cmd": "judge-a", "family": "gemini"},
                                    {"name": "sam", "cmd": "judge-b", "family": ""}]
    assert s["judge"]["cmds"] == [] and s["judge"]["passes"] == 2
    assert s["agents"]["small"]["family"] == "claude"


def test_legacy_judge_cmd_still_loads_and_both_forms_together_are_refused(tmp_path):
    legacy = suites.load(make_suite(tmp_path / "a", SUITE.replace("[judge]", '[judge]\ncmd = ["j1", "j2"]')))
    assert legacy["judge"]["cmds"] == ["j1", "j2"] and legacy["judge"]["judges"] == []
    assert legacy["agents"]["small"]["family"] == ""
    both = judges_suite(tmp_path / "b", {"ana": ("judge-a", "")}).read_text(encoding="utf-8")
    path = make_suite(tmp_path / "c", both.replace("[judge]", '[judge]\ncmd = "j1"'))
    with pytest.raises(ValueError, match=r"\[judge\] cmd.*\[judges"):
        suites.load(path)
    path = make_suite(tmp_path / "d", SUITE + "[judges.ana]\nfamily = 'x'\n")
    with pytest.raises(ValueError, match="cmd"):
        suites.load(path)
    path = make_suite(tmp_path / "e", SUITE + "[judges.ana]\ncmd = 'x'\nmodel = 'y'\n")
    with pytest.raises(ValueError, match="unknown key"):
        suites.load(path)


def judge_rows(out: Path, rids: list[str]) -> list[dict]:
    for rid in rids:
        for v in bench_cli.RIGGED_VIEWS:
            render(out / "scores" / rid / f"{v}.png", [((10, 10, 60, 90), (90, 90, 90))])
    return [{"id": rid, "case": "sword", "delivered": True, "stats": {"tris": 1}} for rid in rids]


def calls(tmp_path: Path, name: str) -> int:
    f = tmp_path / f"{name}.calls"
    return len(f.read_text()) if f.exists() else 0


def test_every_named_judge_scores_every_pass_and_caches_on_its_own(tmp_path):
    s = suites.load(judges_suite(tmp_path, {"ana": (scorer(tmp_path, "ana", 8), "gemini"),
                                            "sam": (scorer(tmp_path, "sam", 4), "claude")}))
    out = tmp_path / "out"
    rows = judge_rows(out, ["r1", "r2"])
    got = bench_cli.judge_case(s, out, "sword", rows)
    assert calls(tmp_path, "ana") == 2 and calls(tmp_path, "sam") == 2
    for k in (1, 2):
        pdir = out / "judge" / "sword" / f"pass{k}"
        assert (pdir / "result_ana.json").is_file() and (pdir / "result_sam.json").is_file()
        payload = json.loads((pdir / "payload.json").read_text())
        labels = json.loads((pdir / "labels.json").read_text())
        assert payload["labels_sha"] == __import__("hashlib").sha256(
            json.dumps(labels, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        assert "r1" not in json.dumps(payload)
    assert got["r1"]["quality"] == 6.0 and got["r1"]["passes"] == 4
    assert got["r1"]["by_judge"]["ana"] == {"family": "gemini", "criteria": {"silhouette": 8.0, "overall": 8.0},
                                            "passes": 2, "quality": 8.0}

    for k in (1, 2):  # judge sam lost its verdicts; ana's are kept
        (out / "judge" / "sword" / f"pass{k}" / "result_sam.json").unlink()
    bench_cli.judge_case(s, out, "sword", rows)
    assert calls(tmp_path, "ana") == 2 and calls(tmp_path, "sam") == 4

    rows = judge_rows(out, ["r1", "r2", "r3"])  # a new candidate: every judge again
    got = bench_cli.judge_case(s, out, "sword", rows)
    assert calls(tmp_path, "ana") == 4 and calls(tmp_path, "sam") == 6 and got["r3"]["quality"] == 6.0


def test_a_pending_human_judge_does_not_stop_the_others(tmp_path, monkeypatch, capsys):
    verdicts = tmp_path / "verdicts"
    human = f'"{Path(sys.executable).as_posix()}" "{HUMAN_JUDGE.as_posix()}" --verdicts "{verdicts.as_posix()}"'
    path = judges_suite(tmp_path, {"bot": (scorer(tmp_path, "bot", 6), "gemini"), "ana": (human, "human")})
    text = path.read_text(encoding="utf-8").replace("passes = 2", "passes = 1").replace("repeats = 2", "repeats = 1")
    path.write_text(text, encoding="utf-8")
    out = tmp_path / "out"
    assert bench_cli.main([str(path), "prepare", "--out", str(out)]) == 0
    rids = ["sword-foundry-small-r1", "sword-baseline-small-r1"]
    judge_rows(out, rids)
    for rid in rids:
        transcript(out / "logs" / f"{rid}.jsonl", cost=1.0, out_tokens=10)
        (out / "runs" / rid / "deliver").mkdir()
        (out / "runs" / rid / "deliver" / "model.glb").write_bytes(b"glTF")
    real_score = bench_cli.score_run

    def fake_score(s, o, run, blender):
        row = real_score(s, o, run, None)
        row["stats"], row["limits_ok"] = {"tris": 10}, True
        return row

    monkeypatch.setattr(bench_cli, "score_run", fake_score)
    assert bench_cli.main([str(path), "score", "--out", str(out), "--no-render"]) == 0
    assert "pass1 ana" in capsys.readouterr().out
    template = verdicts / "sword" / "pass1.json"
    assert template.is_file()
    rows = json.loads((out / "results.json").read_text())["rows"]
    assert all(set(r["judged"]["by_judge"]) == {"bot"} for r in rows)
    assert rows[0]["agent_family"] == "claude" and rows[0]["judged"]["cross_family_quality"] == 6.0

    filled = json.loads(template.read_text())
    filled["scores"] = {k: {c: 9 for c in v} for k, v in filled["scores"].items()}
    template.write_text(json.dumps(filled))
    assert bench_cli.main([str(path), "score", "--out", str(out), "--no-render"]) == 0
    rows = json.loads((out / "results.json").read_text())["rows"]
    assert calls(tmp_path, "bot") == 1  # the machine verdict was kept
    assert all(set(r["judged"]["by_judge"]) == {"bot", "ana"} for r in rows)
    assert rows[0]["judged"]["quality"] == 7.5 and rows[0]["judged"]["cross_family_quality"] == 7.5


def test_legacy_rows_carry_no_cross_family_quality(tmp_path):
    s = suites.load(make_suite(tmp_path, SUITE.replace("passes = 2", f"passes = 1\ncmd = '{scorer(tmp_path, 'j', 5)}'")))
    out = tmp_path / "out"
    got = bench_cli.judge_case(s, out, "sword", judge_rows(out, ["r1"]))
    assert "by_judge" not in got["r1"] and (out / "judge" / "sword" / "pass1" / "result.json").is_file()


def test_unblind_with_named_judges_keeps_the_overall_mean_and_splits_by_judge():
    def res(a, b):
        return {"scores": {"A": {"silhouette": a, "overall": a}, "B": {"silhouette": b, "overall": b}}}
    passes = [{"labels": {"A": "x", "B": "y"}, "result": res(8, 2), "judge": "ana", "family": "gemini"},
              {"labels": {"A": "y", "B": "x"}, "result": res(4, 6), "judge": "ana", "family": "gemini"},
              {"labels": {"A": "x", "B": "y"}, "result": res(1, 3), "judge": "sam", "family": "claude"}]
    got = judge.unblind(passes, ["silhouette", "overall"])
    assert got["x"]["quality"] == 5.0 and got["x"]["passes"] == 3 and got["x"]["criteria"]["overall"] == 5.0
    assert got["x"]["by_judge"]["ana"] == {"family": "gemini", "criteria": {"silhouette": 7.0, "overall": 7.0},
                                           "passes": 2, "quality": 7.0}
    assert got["x"]["by_judge"]["sam"]["quality"] == 1.0 and got["y"]["by_judge"]["sam"]["passes"] == 1


def test_cross_family_quality_leaves_out_the_builders_family():
    judged = {"by_judge": {"a": {"family": "claude", "quality": 9.0}, "b": {"family": "gemini", "quality": 6.0},
                           "h": {"family": "human", "quality": 4.0}, "u": {"family": "", "quality": 1.0},
                           "n": {"family": "openai", "quality": None}}}
    assert judge.cross_family_quality(judged, "claude") == 5.0
    assert judge.cross_family_quality(judged, "") == 5.0
    assert judge.cross_family_quality(None, "claude") is None
    assert judge.cross_family_quality({"quality": 3.0}, "claude") is None
    assert judge.cross_family_quality({"by_judge": {"a": {"family": "claude", "quality": 9.0}}}, "claude") is None


def test_pairwise_agreement_mae_and_spearman_with_ties():
    def r(**q):
        return {"judged": {"by_judge": {j: {"family": "", "quality": v} for j, v in q.items()}}}
    rows = [r(a=1.0, b=2.0, c=5.0), r(a=2.0, b=2.0, c=5.0), r(a=3.0, b=4.0, c=5.0), r(a=4.0, b=None),
            {"judged": None}, {"judged": {"quality": 3.0}}, {}]
    got = {(p["judge_a"], p["judge_b"]): p for p in judge.pairwise_agreement(rows)}
    assert set(got) == {("a", "b"), ("a", "c"), ("b", "c")}
    ab = got[("a", "b")]
    assert ab["n"] == 3 and ab["mae"] == pytest.approx(2 / 3)
    # ranks a = 1, 2, 3; b = 1.5, 1.5, 3 -> Pearson of ranks = 0.866...
    assert ab["spearman"] == pytest.approx(3 ** 0.5 / 2)
    assert got[("a", "c")]["spearman"] is None and got[("a", "c")]["mae"] == pytest.approx(3.0)
    assert judge.pairwise_agreement([r(a=1.0, b=2.0)]) == []


def run_human(tmp_path: Path, payload: dict, verdicts: Path):
    import subprocess
    cwd = tmp_path / "pass1"
    cwd.mkdir(exist_ok=True)
    return subprocess.run([sys.executable, str(HUMAN_JUDGE), "--verdicts", str(verdicts)], cwd=cwd,
                          input=json.dumps(payload), capture_output=True, text=True)


def test_human_judge_writes_a_template_then_checks_and_prints_the_verdict(tmp_path):
    payload = {"case": "sword", "criteria": ["silhouette", "overall"], "candidates": {"A": "A.png", "B": "B.png"},
               "labels_sha": "abc123"}
    verdicts = tmp_path / "verdicts"
    p = run_human(tmp_path, payload, verdicts)
    file = verdicts / "sword" / "pass1.json"
    assert p.returncode == 1 and str(file) in p.stderr
    tpl = json.loads(file.read_text())
    assert tpl == {"case": "sword", "pass": "pass1", "board": "board.png", "labels_sha": "abc123",
                   "scores": {"A": {"silhouette": None, "overall": None}, "B": {"silhouette": None, "overall": None}},
                   "notes": {"A": "", "B": ""}}

    p = run_human(tmp_path, payload, verdicts)  # still blank
    assert p.returncode == 1 and "A" in p.stderr and "silhouette" in p.stderr

    tpl["scores"] = {"A": {"silhouette": 7, "overall": 8.5}, "B": {"silhouette": 2, "overall": 3}}
    file.write_text(json.dumps(tpl))
    p = run_human(tmp_path, payload, verdicts)
    assert p.returncode == 0 and json.loads(p.stdout)["scores"]["A"]["overall"] == 8.5

    tpl["scores"]["B"]["overall"] = 11
    file.write_text(json.dumps(tpl))
    assert run_human(tmp_path, payload, verdicts).returncode == 1

    tpl["scores"]["B"]["overall"] = 3
    file.write_text(json.dumps(tpl))
    p = run_human(tmp_path, {**payload, "labels_sha": "fff999"}, verdicts)
    assert p.returncode == 1 and "labels_sha" in p.stderr and "stale" in p.stderr

    single = tmp_path / "one.json"
    single.write_text(json.dumps(tpl))
    assert run_human(tmp_path, payload, single).returncode == 0


def judged_row(rid, agent, quality, by_judge, xf=None):
    r = row(rid, "foundry", 1.0, 100, 60, quality)
    r["agent"] = agent
    if by_judge is not None:
        r["judged"].update(by_judge={j: {"family": f, "criteria": {"overall": q}, "passes": 1, "quality": q}
                                     for j, (f, q) in by_judge.items()},
                           cross_family_quality=xf, notes=["the private judge note"])
    return r


def test_report_judges_section_only_with_named_judges_and_publish_keeps_it(tmp_path):
    rows = [judged_row("r1", "small", 6.0, {"ana": ("gemini", 8.0), "sam": ("claude", 4.0)}, 8.0),
            judged_row("r2", "small", 5.0, {"ana": ("gemini", 6.0), "sam": ("claude", 4.0)}, 6.0),
            judged_row("r3", "small", 7.0, {"ana": ("gemini", 9.0), "sam": ("claude", 5.0)}, 9.0)]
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


# --- multi-deliverable suites: a matching set, a round of variants -----------

SINGLE_ONE = SUITE.replace("repeats = 2", "repeats = 1")


def multi_suite(tmp_path: Path, mode: str = "set", head: str = 'deliverables = ["deliver/*.glb"]\nmin_count = 2',
                case: str = "") -> Path:
    text = SINGLE_ONE.replace('deliverable = "deliver/model.glb"', f'mode = "{mode}"\n{head}')
    text = text.replace("limits = { max_tris = 500 }", "limits = { max_tris = 500 }\n" + case)
    return make_suite(tmp_path, text)


def test_set_and_variants_suites_load_and_prepare_a_deliverables_note(tmp_path):
    s = suites.load(multi_suite(tmp_path / "a"))
    assert (s["mode"], s["quality_floor"], s["distinct_iou_max"]) == ("set", 5.0, 0.85)
    assert s["cases"]["sword"]["deliverables"] == ["deliver/*.glb"] and s["cases"]["sword"]["min_count"] == 2
    out = tmp_path / "out_a"
    suites.prepare(s, out)
    task = (out / "runs" / "sword-foundry-small-r1" / "TASK.md").read_text(encoding="utf-8")
    assert "## Deliverables" in task and "at least 2" in task and "`deliver/*.glb`" in task

    v = suites.load(multi_suite(tmp_path / "b", "variants", 'quality_floor = 6\ndistinct_iou_max = 0.8',
                                'deliverables = ["deliver/a.glb", "deliver/b.glb", "deliver/c.glb"]'))
    assert v["mode"] == "variants" and v["quality_floor"] == 6.0 and v["distinct_iou_max"] == 0.8
    assert v["cases"]["sword"]["min_count"] is None and suites.needed(v["cases"]["sword"]) == 3
    suites.prepare(v, tmp_path / "out_b")
    task = (tmp_path / "out_b" / "runs" / "sword-foundry-small-r1" / "TASK.md").read_text(encoding="utf-8")
    assert "at least 3" in task and "`deliver/c.glb`" in task

    single = suites.load(make_suite(tmp_path / "c", SINGLE_ONE))
    assert single["mode"] == "single" and single["cases"]["sword"]["deliverables"] is None
    suites.prepare(single, tmp_path / "out_c")
    assert "## Deliverables" not in (tmp_path / "out_c" / "runs" / "sword-foundry-small-r1" / "TASK.md").read_text()


@pytest.mark.parametrize("mode,head,case,match", [
    ("solo", 'deliverables = ["a.glb"]', "", "mode = 'solo'.*allowed"),
    ("single", 'deliverables = ["a.glb"]', "", r"\[suite\] deliverables: only for mode"),
    ("single", "", "min_count = 2", r"\[cases.sword\] min_count: only for mode"),
    ("set", "", "", r"\[cases.sword\]: mode = 'set' needs deliverables"),
    ("variants", 'deliverables = []', "", "non-empty list"),
    ("set", 'deliverables = ["../x.glb"]', "", "no '..'"),
    ("set", 'deliverables = ["/abs/x.glb"]', "", "not absolute"),
    ("set", 'deliverables = ["a.glb"]\nmin_count = 0', "", "min_count = 0"),
    ("set", 'deliverables = ["a.glb"]\nmin_count = true', "", "min_count = True"),
    ("set", 'deliverables = ["a.glb"]\nquality_floor = 11', "", r"quality_floor = 11.*\[0.0, 10.0\]"),
    ("set", 'deliverables = ["a.glb"]\nquality_floor = true', "", "quality_floor = True"),
    ("variants", 'deliverables = ["a.glb"]\ndistinct_iou_max = 1.0', "", r"distinct_iou_max = 1.0.*\(0.0, 1.0\)"),
    ("variants", 'deliverables = ["a.glb"]\ndistinct_iou_max = 0', "", "distinct_iou_max = 0"),
    ("set", 'deliverables = ["a.glb"]\nstart_from = "r1"', "", "start_from cannot be combined"),
    ("set", 'deliverables = ["a.glb"]', 'mode = "set"', "unknown key"),
])
def test_multi_deliverable_suite_errors_say_what_is_allowed(tmp_path, mode, head, case, match):
    with pytest.raises(ValueError, match=match):
        suites.load(multi_suite(tmp_path, mode, head, case))


def test_expand_deliverables_globs_lists_and_refuses_escapes(tmp_path):
    run = tmp_path / "run"
    for name in ("deliver/b.glb", "deliver/a.glb", "deliver/notes.txt", "extra/c.glb"):
        (run / name).parent.mkdir(parents=True, exist_ok=True)
        (run / name).write_bytes(b"glTF")
    (tmp_path / "outside.glb").write_bytes(b"glTF")
    root = run.resolve()
    assert measure.expand_deliverables(run, ["deliver/*.glb"]) == [root / "deliver/a.glb", root / "deliver/b.glb"]
    assert measure.expand_deliverables(run, ["extra/c.glb", "deliver/a.glb", "deliver/*.glb", "deliver/missing.glb"]) == [
        root / "deliver/a.glb", root / "deliver/b.glb", root / "extra/c.glb"]
    assert measure.expand_deliverables(run, ["**/*.glb"]) == [root / "deliver/a.glb", root / "deliver/b.glb",
                                                              root / "extra/c.glb"]
    for bad in ("../outside.glb", str(tmp_path / "outside.glb"), "deliver/../../outside.glb"):
        with pytest.raises(ValueError, match="leaves the run folder"):
            measure.expand_deliverables(run, [bad])


def views(item: Path, rgb=(200, 40, 40), boxes=None, size=(40, 50)) -> Path:
    """Front/threeq/side/back renders, each one box (or `boxes[view]`) in one colour."""
    boxes = boxes or {}
    for v in ("front", "threeq", "side", "back"):
        render(item / f"{v}.png", [(boxes.get(v, (10, 10, 30, 40)), rgb)], size=size)
    return item


def test_set_consistency_palette_distance_and_triangle_density_cv(tmp_path):
    red, red2, blue = views(tmp_path / "r"), views(tmp_path / "r2"), views(tmp_path / "b", (40, 40, 200))
    stats = [{"tris": 100, "height_m": 1.0}, {"tris": 300, "height_m": 3.0}]
    same = measure.set_consistency([red, red2], stats)
    assert same["mean_lab_dist"] == 0.0 and same["tri_density_cv"] == 0.0 and same["items"] == 2
    apart = measure.set_consistency([red, blue], [{"tris": 100, "height_m": 1.0}, {"tris": 300, "height_m": 1.0}])
    assert apart["mean_lab_dist"] > 50  # red and blue are far apart in a* and b*
    assert apart["tri_density_cv"] == 0.5  # densities 100 and 300: std 100 over mean 200
    assert apart["metallic_spread"] is None
    pbr = measure.set_consistency([red, blue], [{"tris": 1, "height_m": 0.0, "materials_pbr": {"metallic": 0.2, "roughness": 0.5}},
                                                {"tris": 1, "height_m": 0.0, "materials_pbr": {"metallic": 0.9, "roughness": 0.5}}])
    assert pbr["metallic_spread"] == 0.7 and pbr["roughness_spread"] == 0.0
    lone = measure.set_consistency([red, tmp_path / "nothing"], [stats[0], None])
    assert lone["mean_lab_dist"] is None and lone["tri_density_cv"] is None
    assert measure._lab((255, 255, 255))[0] == pytest.approx(100.0, abs=0.01)


# an asymmetric model: an L in front (mirrored from behind), a different L from the side
FRONT, SIDE = [(4, 4, 14, 46), (14, 36, 36, 46)], [(20, 4, 30, 46), (4, 4, 20, 14)]


def shaped(item: Path, front: list, side: list, back: list) -> Path:
    """Front, side and back renders, each a list of boxes as that camera sees them."""
    for v, bxs in (("front", front), ("side", side), ("back", back), ("threeq", front)):
        render(item / f"{v}.png", [(b, (90, 90, 90)) for b in bxs], size=(40, 50))
    return item


def mirror(boxes: list, w: int = 40) -> list:
    return [(w - x1, y0, w - x0, y1) for x0, y0, x1, y1 in boxes]


def test_variant_distinctness_counts_turned_duplicates_once(tmp_path):
    a = shaped(tmp_path / "a", FRONT, SIDE, mirror(FRONT))
    same = shaped(tmp_path / "same", FRONT, SIDE, mirror(FRONT))
    # the same model turned 90 degrees: its side camera sees a's front, its back camera a's side
    turn90 = shaped(tmp_path / "t90", mirror(SIDE), FRONT, SIDE)
    # turned 180 (the spec's alignment mirrors every view): front and back mirror a's back and
    # front, the side is mirrored; none of these silhouettes is mirror-symmetric
    turn180 = shaped(tmp_path / "t180", FRONT, mirror(SIDE), mirror(FRONT))
    # turned 270: the front camera sees a's side, the side camera a's back
    turn270 = shaped(tmp_path / "t270", SIDE, mirror(FRONT), mirror(SIDE))
    other = shaped(tmp_path / "o", [(15, 0, 25, 50)], [(0, 20, 40, 30)], [(15, 0, 25, 50)])
    for twin in (same, turn90, turn180, turn270):
        got = measure.variant_distinctness([a, twin], [True, True])
        assert got["distinct_valid"] == 1 and got["kept_indices"] == [0], twin.name
        assert got["max_pair_iou"] == 1.0 and got["mean_distinctness"] == 0.0
    assert measure.YAW_ALIGNMENTS[180] == (("front", "back", True), ("side", "side", True), ("back", "front", True))
    # comparing front and back unmirrored at 180 degrees would miss this duplicate
    from foundry.style import mask_iou
    ma, mt = measure._masks(a), measure._masks(turn180)
    wrong = [mask_iou(ma[va][0].tobytes(), mt[vb][1 if flip else 0].tobytes())
             for va, vb, flip in (("front", "back", False), ("side", "side", True), ("back", "front", False))]
    assert sum(wrong) / 3 < 0.85
    assert measure.variant_distinctness([a, turn180], [True, True])["max_pair_iou"] == 1.0
    got = measure.variant_distinctness([a, other], [True, True])
    assert got["distinct_valid"] == 2 and got["kept_indices"] == [0, 1] and got["max_pair_iou"] < 0.85
    got = measure.variant_distinctness([a, same, other], [False, True, True], iou_max=0.85)
    assert (got["total"], got["valid"], got["distinct_valid"], got["kept_indices"]) == (3, 2, 2, [1, 2])
    lone = measure.variant_distinctness([a, other], [True, False])
    assert lone["distinct_valid"] == 1 and lone["max_pair_iou"] is None and lone["mean_distinctness"] is None


def fake_item_measure(calls: list, tris=(12, 40)):
    """measure.measure for a multi-deliverable run: item n gets `tris[n]` and a box drawn n wide."""
    def go(blender, glb, out_dir, frame=None):
        n = int(out_dir.name.split("_")[1])
        calls.append(out_dir.name)
        boxes = {"front": (10, 10, 30 + 20 * n, 40), "side": (10, 10 + 30 * n, 30, 90), "back": (10, 10, 30 + 20 * n, 40)}
        for v in bench_cli.STATIC_VIEWS:
            render(out_dir / f"{v}.png", [(boxes.get(v, (10, 10, 30, 40)), (200, 40 + 150 * n, 40))])
        stats = {"tris": tris[n], "height_m": 1.0, "armatures": 1, "deforming_bones": 1, "skinned_vert_share": 1.0,
                 "bone_parented_meshes": 0, "mesh_checks": {}}
        (out_dir / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
        return stats
    return go


def multi_run(tmp_path: Path, mode: str, models=("a", "b"), head='deliverables = ["deliver/*.glb"]\nmin_count = 2',
              judge_cmd: str | None = None):
    path = multi_suite(tmp_path, mode, head)
    if judge_cmd:
        text = path.read_text(encoding="utf-8").replace("passes = 2", f"passes = 1\ncmd = '{judge_cmd}'")
        path.write_text(text, encoding="utf-8")
    s = suites.load(path)
    out = tmp_path / "out"
    suites.prepare(s, out)
    run = suites.matrix(s)[0]
    for m in models:
        glb = out / "runs" / run["id"] / "deliver" / f"{m}.glb"
        glb.parent.mkdir(exist_ok=True)
        glb.write_bytes(b"glTF")
    return s, out, run


def test_score_run_measures_each_item_and_needs_the_count(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(measure, "measure", fake_item_measure(calls))
    s, out, run = multi_run(tmp_path, "set")
    row = bench_cli.score_run(s, out, run, "blender")
    assert calls == ["item_00", "item_01"] and row["delivered"] and row["limits_ok"] and row["error"] is None
    assert [it["path"] for it in row["items"]] == ["deliver/a.glb", "deliver/b.glb"]
    assert [it["score_dir"] for it in row["items"]] == ["item_00", "item_01"]
    assert row["stats"] == {"items": 2, "tris": 52}
    sm = row["set_metrics"]
    assert sm["floor_passed"] and not sm["quality_checked"] and sm["mean_lab_dist"] > 0 and sm["tri_density_cv"] > 0
    bench_cli.score_run(s, out, run, "blender")
    assert len(calls) == 2  # unchanged models are not measured again

    monkeypatch.setattr(measure, "measure", fake_item_measure(calls, tris=(12, 900)))  # over max_tris = 500
    for f in (out / "scores" / run["id"]).glob("item_*/stats.json"):
        f.unlink()
    row = bench_cli.score_run(s, out, run, "blender")
    assert row["delivered"] and not row["limits_ok"] and [it["limits_ok"] for it in row["items"]] == [True, False]
    assert not row["set_metrics"]["floor_passed"]

    s1, out1, run1 = multi_run(tmp_path / "short", "variants", models=("a",))
    row = bench_cli.score_run(s1, out1, run1, "blender")
    assert not row["delivered"] and not row["limits_ok"]
    assert row["error"] == "delivered 1/2 items for ['deliver/*.glb']"
    assert row["stats"] == {"items": 1, "tris": 12}
    assert row["variant_metrics"]["valid"] == 1 and not row["variant_metrics"]["floor_passed"]

    s2, out2, run2 = multi_run(tmp_path / "list", "variants",
                               head='deliverables = ["deliver/a.glb", "deliver/b.glb", "deliver/c.glb"]')
    row = bench_cli.score_run(s2, out2, run2, None)  # no Blender: delivered is counted, nothing measured
    assert row["error"] == "delivered 2/3 items for ['deliver/a.glb', 'deliver/b.glb', 'deliver/c.glb']"
    assert row["stats"] is None and not row["limits_ok"]


def test_apply_quality_floor_after_judging(tmp_path):
    def vrow(q):
        return {"judged": {"quality": q} if q is not None else None,
                "variant_metrics": {"valid": 3, "distinct_valid": 3, "kept_indices": [0, 1, 2], "floor_passed": True,
                                    "quality_checked": False}}
    unjudged = vrow(None)
    bench_cli.apply_quality_floor(unjudged, "variants", 5.0)
    assert unjudged["variant_metrics"]["distinct_valid"] == 3 and not unjudged["variant_metrics"]["quality_checked"]
    good = vrow(6.0)
    bench_cli.apply_quality_floor(good, "variants", 5.0)
    vm = good["variant_metrics"]
    assert vm["quality_checked"] and vm["floor_passed"] and vm["distinct_valid"] == 3
    poor = vrow(4.5)
    bench_cli.apply_quality_floor(poor, "variants", 5.0, distinct_iou_max=0.8)
    vm = poor["variant_metrics"]
    assert vm["quality_checked"] and not vm["floor_passed"] and vm["distinct_valid"] == 0 and vm["kept_indices"] == []
    assert vm["valid"] == 3  # still valid meshes; they just do not count as distinct
    set_row = {"judged": {"quality": 4.0}, "set_metrics": {"mean_lab_dist": 3.0, "floor_passed": True}}
    bench_cli.apply_quality_floor(set_row, "set", 5.0)
    assert not set_row["set_metrics"]["floor_passed"] and set_row["set_metrics"]["mean_lab_dist"] == 3.0
    single = {"judged": {"quality": 1.0}}
    bench_cli.apply_quality_floor(single, "single", 5.0)
    assert single == {"judged": {"quality": 1.0}}


def test_multi_deliverable_score_judges_every_item_floors_and_reports(tmp_path, monkeypatch, capsys):
    script = tmp_path / "judge.py"
    script.write_text("import json, sys\np = json.load(sys.stdin)\n"
                      "print(json.dumps({'scores': {k: {c: 4 for c in p['criteria']} for k in p['candidates']}}))\n",
                      encoding="utf-8")
    cmd = f'"{Path(sys.executable).as_posix()}" "{script.as_posix()}"'
    monkeypatch.setattr(measure, "measure", fake_item_measure([], tris=(12, 40, 60)))
    s, out, run = multi_run(tmp_path, "variants", models=("a", "b", "c"), judge_cmd=cmd)
    monkeypatch.setattr(bench_cli.blender_run, "find", lambda _: "blender")
    (out / "logs").mkdir()
    transcript(out / "logs" / f"{run['id']}.jsonl", 3.0, 100)
    assert bench_cli.main([str(s["root"] / "suite.toml"), "score", "--out", str(out)]) == 0
    rows = json.loads((out / "results.json").read_text(encoding="utf-8"))["rows"]
    r = next(x for x in rows if x["id"] == run["id"])
    assert r["judged"]["quality"] == 4.0
    vm = r["variant_metrics"]
    assert vm["valid"] == 3 and vm["quality_checked"] and not vm["floor_passed"] and vm["distinct_valid"] == 0
    from PIL import Image
    strip_png = next((out / "judge" / "sword" / "pass1").glob("[A-Z].png"))
    w, h = Image.open(strip_png).size
    cell_h = max(120, min(280, 1400 // 3))
    assert h == 30 + 3 * (cell_h + 10)  # one row per delivered model, none left out
    payload = json.loads((out / "judge" / "sword" / "pass1" / "payload.json").read_text(encoding="utf-8"))
    assert payload["mode"] == "variants"

    good = {**r, "id": "good", "variant_metrics": {**vm, "distinct_valid": 2, "valid": 3, "floor_passed": True,
                                                    "mean_distinctness": 0.4}}
    set_row = {"id": "set1", "case": "sword", "arm": "baseline", "agent": "small", "repeat": 1, "delivered": True,
               "limits_ok": True, "usage": {"cost_usd": 2.0}, "items": [{"path": "deliver/a.glb"}] * 4,
               "set_metrics": {"mean_lab_dist": 7.25, "tri_density_cv": 0.125, "floor_passed": True}}
    f = report.flat(good)
    assert f["items_delivered"] == 3 and f["distinct_valid"] == 2 and f["cost_per_distinct_variant"] == 1.5
    assert report.flat(r)["cost_per_distinct_variant"] is None
    fs = report.flat(set_row)
    assert (fs["items_delivered"], fs["set_lab_dist"], fs["set_tri_cv"], fs["set_floor_passed"]) == (4, 7.25, 0.125, True)
    assert report.flat(row("x", "foundry", 1.0, 10, 60, 5.0))["items_delivered"] is None
    text = report.markdown("demo", [r, good, set_row], "baseline")
    assert "## Set consistency" in text and "| set1 | 4 | 7.25 | 0.125 | yes |" in text
    assert "## Variants" in text and "| good | 3 | 2 | 1.50 | 0.40 | yes |" in text
    assert f"| {r['id']} | 3 | 0 | - |" in text
    plain = report.markdown("demo", [row("x", "foundry", 1.0, 10, 60, 5.0)], "baseline")
    assert "## Set consistency" not in plain and "## Variants" not in plain

    raw = {"suite": "demo", "rows": [{**r, "items": [{**it, "error": "boom at " + FAKE_HOME,
                                                       "stats": {**it["stats"], "file": FAKE_HOME + "\\a.glb"}}
                                                      for it in r["items"]]}, set_row]}
    pub = report.scrub_results(raw, root=tmp_path)
    p0 = pub["rows"][0]
    assert p0["variant_metrics"] == vm and pub["rows"][1]["set_metrics"] == set_row["set_metrics"]
    assert [it["path"] for it in p0["items"]] == ["deliver/a.glb", "deliver/b.glb", "deliver/c.glb"]
    assert all(set(it) <= set(report.PUBLISH_ITEM_KEYS) for it in p0["items"])
    text = json.dumps(pub)
    assert not [bit for bit in PRIVATE_BITS if bit in text] and str(tmp_path) not in text


def test_cli_bench_subcommand_ignores_missing_profile_and_matches_prog(tmp_path, monkeypatch, capsys):
    from foundry import cli

    path = make_suite(tmp_path, SUITE.replace("repeats = 2", "repeats = 1"))
    out = tmp_path / "out"
    monkeypatch.setenv("FOUNDRY_PROFILE", str(tmp_path / "does_not_exist.toml"))

    assert cli.main(["bench", str(path), "prepare", "--out", str(out)]) == 0
    prep_out = capsys.readouterr().out
    assert f"next: foundry bench {path} run --out {out.resolve()}" in prep_out
    assert (out / "run_index.json").is_file()

    monkeypatch.setattr(runner, "run_all", lambda jobs, logs_dir, parallel: [])
    assert cli.main(["bench", str(path), "run", "--out", str(out)]) == 0
    run_out = capsys.readouterr().out
    assert f"next: foundry bench {path} score --out {out.resolve()}" in run_out

    # python -m foundry.bench remains 100% backwards-compatible with its own prog name
    out2 = tmp_path / "out2"
    assert bench_cli.main([str(path), "prepare", "--out", str(out2)]) == 0
    mod_prep_out = capsys.readouterr().out
    assert f"next: python -m foundry.bench {path} run --out {out2.resolve()}" in mod_prep_out

    assert bench_cli.main([str(path), "run", "--out", str(out2)]) == 0
    mod_run_out = capsys.readouterr().out
    assert f"next: python -m foundry.bench {path} score --out {out2.resolve()}" in mod_run_out


# --- mode-aware judge payloads and prompts -----------------------------------

def _load_agent_judge():
    import importlib.util
    path = REPO / "bench" / "judges" / "agent_judge.py"
    spec = importlib.util.spec_from_file_location("agent_judge", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_agent_judge_single_and_anim_prompts_are_byte_identical():
    aj = _load_agent_judge()
    single_payload = {
        "case": "sword",
        "reference": "reference.png",
        "criteria": ["silhouette", "proportions", "parts_present", "materials", "mesh_quality", "overall"],
        "scale": "0-10",
        "views": ["front", "threeq", "side", "back", "clay_threeq"],
        "candidates": {"A": "A.png", "B": "B.png"},
        "labels_sha": "0123456789abcdef",
    }
    expected_single = (
        "You are judging 3D models that were each built to match one reference image.\n"
        "Open the reference `reference.png` and every candidate strip: `A.png` (A), `B.png` (B). They are in the "
        "current folder. Each strip shows one candidate from the same fixed cameras and lights, in this "
        "order: front, threeq, side, back, clay_threeq (clay is the form with no colour; posed is a bend test).\n\n"
        "Score every candidate from 0 to 10 on each criterion:\n"
        "- silhouette: the outline from each angle reads as the reference's outline\n"
        "- proportions: relative sizes of the main masses match the reference\n"
        "- parts_present: every distinct part or feature in the reference exists on the model\n"
        "- materials: colours, metal against cloth, and glowing areas match the reference\n"
        "- mesh_quality: the clay view is clean: no holes, spikes, floating or intersecting pieces\n"
        "- overall: how close this is to what a reviewer would accept as this design in 3D\n\n"
        "Anchors: 0 = unrelated or broken; 3 = the right kind of thing, few specifics; 5 = recognisably this "
        "design with clear misses; 8 = a close match with small notes; 10 = this design, nothing to add. "
        "Judge the asset/motion, not the background. Use the whole scale and score candidates against the reference, "
        "not against each other. You do not know who made which; do not guess.\n\n"
        "Reply with only this JSON and nothing else:\n"
        '{"scores": {"A": {"<criterion>": 0}}, "notes": {"A": "one sentence: the biggest miss"}, '
        '"ranking": ["best letter", "...", "worst letter"]}'
    )
    assert aj.prompt(single_payload) == expected_single

    anim_payload = {
        "case": "slash",
        "reference": "reference.png",
        "criteria": ["pose_silhouette", "timing_and_arc", "overall"],
        "scale": "0-10",
        "views": [f"anim_f{i:02d}" for i in range(6)] + [f"anim_side_f{i:02d}" for i in range(6)],
        "candidates": {"A": "A.png"},
        "labels_sha": "fedcba9876543210",
    }
    expected_anim = (
        "You are judging 3D humanoid animation clips that were each built to match one reference motion strip.\n"
        "Open the reference `reference.png` and every candidate strip: `A.png` (A). They are in the "
        "current folder. Each candidate image shows 6 evenly spaced frames across the delivered animation "
        "(top row: 3/4 view, bottom row: side view) rendered from the same fixed cameras and lights.\n\n"
        "Score every candidate from 0 to 10 on each criterion:\n"
        "- pose_silhouette: key poses across the 6 frames match the reference poses and silhouette\n"
        "- timing_and_arc: progression, pacing, and limb/weapon sweep across frames 0..5 match the reference\n"
        "- overall: how close this is to what a reviewer would accept as this design in 3D\n\n"
        "Anchors: 0 = unrelated or broken; 3 = the right kind of thing, few specifics; 5 = recognisably this "
        "design with clear misses; 8 = a close match with small notes; 10 = this design, nothing to add. "
        "Judge the asset/motion, not the background. Use the whole scale and score candidates against the reference, "
        "not against each other. You do not know who made which; do not guess.\n\n"
        "Reply with only this JSON and nothing else:\n"
        '{"scores": {"A": {"<criterion>": 0}}, "notes": {"A": "one sentence: the biggest miss"}, '
        '"ranking": ["best letter", "...", "worst letter"]}'
    )
    assert aj.prompt(anim_payload) == expected_anim


def test_agent_judge_revise_prompt_explicit_and_legacy():
    aj = _load_agent_judge()
    views = ["front", "threeq", "side", "back", "clay_threeq"]
    base = {
        "case": "sword",
        "reference": "reference.png",
        "criteria": ["silhouette", "proportions", "parts_present", "materials", "mesh_quality", "overall", "edge_crispness"],
        "scale": "0-10",
        "views": views,
        "candidates": {"A": "A.png", "B": "B.png"},
        "rows": ["before", "after"],
        "change": "Make the blade 30% longer and add a fuller.",
        "keep": "Keep the guard, grip, and pommel unchanged.",
        "note": "Heavy two-handed claymore.",
    }
    for payload in ({**base, "mode": "revise"}, base):  # explicit mode and legacy rows-only
        text = aj.prompt(payload)
        assert "reference.png" in text
        assert "top row" in text.lower() and "before" in text
        assert "bottom row" in text.lower() and "after" in text
        assert "front, threeq, side, back, clay_threeq" in text
        assert "clay is the form with no colour; posed is a bend test" in text
        assert "Make the blade 30% longer and add a fuller." in text
        assert "Keep the guard, grip, and pommel unchanged." in text
        assert "Heavy two-handed claymore." in text
        assert "reads as the reference's outline" not in text
        assert aj.MODE_MEANINGS["revise"]["silhouette"] in text
        assert aj.MODE_MEANINGS["revise"]["overall"] in text
        assert f"- mesh_quality: {aj.MEANING['mesh_quality']}" in text
        assert "- edge_crispness: edge_crispness" in text
        assert '{"scores": {"A": {"<criterion>": 0}}' in text

    minimal = {k: v for k, v in base.items() if k not in ("change", "keep", "note")}
    minimal["mode"] = "revise"
    min_text = aj.prompt(minimal)
    assert "Requested change:" not in min_text and "Must keep unchanged:" not in min_text and "Case note:" not in min_text


def test_agent_judge_set_and_variants_prompts():
    aj = _load_agent_judge()
    views = ["front", "threeq", "side", "back", "clay_threeq"]
    common = {
        "case": "props",
        "reference": "reference.png",
        "criteria": ["silhouette", "proportions", "parts_present", "materials", "mesh_quality", "overall", "custom_check"],
        "scale": "0-10",
        "views": views,
        "candidates": {"A": "A.png", "B": "B.png"},
        "rows": "one row per delivered model",
        "item_count": 4,
    }

    set_text = aj.prompt({**common, "mode": "set", "note": "Deliver a lantern, crate, barrel, and bench."})
    assert "reference.png" in set_text and "4 rows" in set_text
    assert "front, threeq, side, back, clay_threeq" in set_text
    assert "Deliver a lantern, crate, barrel, and bench." in set_text
    assert "reads as the reference's outline" not in set_text
    assert aj.MODE_MEANINGS["set"]["silhouette"] in set_text
    assert aj.MODE_MEANINGS["set"]["overall"] in set_text
    assert f"- mesh_quality: {aj.MEANING['mesh_quality']}" in set_text
    assert "- custom_check: custom_check" in set_text
    assert "all rows together" in set_text.lower()
    assert '{"scores": {"A": {"<criterion>": 0}}' in set_text

    set_no_note = aj.prompt({**common, "mode": "set", "note": "   "})
    assert "Set brief:" not in set_no_note
    assert "Set brief:" not in aj.prompt({**common, "mode": "set"})

    var_text = aj.prompt({**common, "mode": "variants", "note": "Four distinct silhouettes for a tavern lantern."})
    assert "reference.png" in var_text and "4 rows" in var_text
    assert "front, threeq, side, back, clay_threeq" in var_text
    assert "Four distinct silhouettes for a tavern lantern." in var_text
    assert "reads as the reference's outline" not in var_text
    assert aj.MODE_MEANINGS["variants"]["silhouette"] in var_text
    assert aj.MODE_MEANINGS["variants"]["overall"] in var_text
    assert f"- mesh_quality: {aj.MEANING['mesh_quality']}" in var_text
    assert "- custom_check: custom_check" in var_text
    assert "distinct silhouettes" in var_text.lower()
    assert '{"scores": {"A": {"<criterion>": 0}}' in var_text

    var_no_note = aj.prompt({**common, "mode": "variants", "note": ""})
    assert "Variant brief:" not in var_no_note
    assert "Variant brief:" not in aj.prompt({**common, "mode": "variants"})


def test_judge_case_payload_fields_by_mode_and_invalidates_on_payload_change(tmp_path):
    # 1. Revise suite emits mode="revise", change, keep, note (skipping blank fields) and invalidates on payload change
    out1 = round_one(tmp_path / "rev")
    cmd = scorer(tmp_path / "rev", "revj", 7)
    rev_text = REVISE.replace("passes = 2", f"passes = 1\ncmd = '{cmd}'").replace(
        'keep = "The guard and grip as they are."',
        'keep = "The guard and grip as they are."\nnote = "Keep dark iron steel."',
    )
    s_rev = suites.load(revise_suite(tmp_path / "rev", out1, rev_text))
    out2 = tmp_path / "rev" / "out2"
    rid = "sword-foundry-small-r1"
    rev_rows = [{"id": rid, "case": "sword", "delivered": True, "stats": {"tris": 1}}]
    for v in bench_cli.RIGGED_VIEWS:
        render(out1 / "scores" / rid / f"{v}.png", [((0, 0, 80, 100), (255, 0, 0))])
        render(out2 / "scores" / rid / f"{v}.png", [((0, 0, 80, 100), (0, 0, 255))])
    bench_cli.judge_case(s_rev, out2, "sword", rev_rows)
    pdir = out2 / "judge" / "sword" / "pass1"
    rev_payload = json.loads((pdir / "payload.json").read_text(encoding="utf-8"))
    assert rev_payload["mode"] == "revise"
    assert rev_payload["rows"] == ["before", "after"]
    assert rev_payload["change"] == "Make the blade longer."
    assert rev_payload["keep"] == "The guard and grip as they are."
    assert rev_payload["note"] == "Keep dark iron steel."
    assert calls(tmp_path / "rev", "revj") == 1

    # Re-running with identical labels and payload keeps the cached verdict
    bench_cli.judge_case(s_rev, out2, "sword", rev_rows)
    assert calls(tmp_path / "rev", "revj") == 1

    # Changing payload content while labels.json stays identical invalidates stale result*.json
    old_labels = json.loads((pdir / "labels.json").read_text(encoding="utf-8"))
    s_rev["cases"]["sword"]["note"] = "   "  # blank note should disappear from payload
    s_rev["cases"]["sword"]["change"] = "Make the blade much wider."
    bench_cli.judge_case(s_rev, out2, "sword", rev_rows)
    assert json.loads((pdir / "labels.json").read_text(encoding="utf-8")) == old_labels
    assert calls(tmp_path / "rev", "revj") == 2
    rev_payload2 = json.loads((pdir / "payload.json").read_text(encoding="utf-8"))
    assert rev_payload2["change"] == "Make the blade much wider."
    assert "note" not in rev_payload2

    # 2. Set / variants suite emits mode, max item_count across candidates, and note when non-empty
    for mode in ("set", "variants"):
        sub = tmp_path / mode
        sub.mkdir()
        mcmd = scorer(sub, "mj", 6)
        path = multi_suite(sub, mode, 'deliverables = ["deliver/*.glb"]\nmin_count = 2',
                           'note = "Match the worn iron style."')
        path.write_text(path.read_text(encoding="utf-8").replace("passes = 2", f"passes = 1\ncmd = '{mcmd}'"),
                        encoding="utf-8")
        ms = suites.load(path)
        mout = sub / "out"
        mrows = []
        for rname, count in (("r1", 2), ("r2", 4)):
            items = []
            for i in range(count):
                sdir = f"item_{i:02d}"
                for v in bench_cli.RIGGED_VIEWS:
                    render(mout / "scores" / rname / sdir / f"{v}.png", [((0, 0, 40, 50), (100, 100, 100))])
                items.append({"path": f"deliver/m{i}.glb", "score_dir": sdir})
            mrows.append({"id": rname, "case": "sword", "delivered": True, "stats": {"items": count}, "items": items})
        bench_cli.judge_case(ms, mout, "sword", mrows)
        mpayload = json.loads((mout / "judge" / "sword" / "pass1" / "payload.json").read_text(encoding="utf-8"))
        assert mpayload["mode"] == mode
        assert mpayload["rows"] == "one row per delivered model"
        assert mpayload["item_count"] == 4
        assert mpayload["note"] == "Match the worn iron style."
        ms["cases"]["sword"]["note"] = "  "
        bench_cli.judge_case(ms, mout, "sword", mrows)
        mpayload2 = json.loads((mout / "judge" / "sword" / "pass1" / "payload.json").read_text(encoding="utf-8"))
        assert "note" not in mpayload2 and calls(sub, "mj") == 2

    # 3. Single suite omits mode, rows, note, change, keep, item_count (backward-compatible payload)
    single_dir = tmp_path / "single"
    single_dir.mkdir()
    scmd = scorer(single_dir, "sj", 8)
    s_text = SUITE.replace("passes = 2", f"passes = 1\ncmd = '{scmd}'").replace(
        "limits = { max_tris = 500 }", 'limits = { max_tris = 500 }\nnote = "A single sword note."')
    s_single = suites.load(make_suite(single_dir, s_text))
    sout = single_dir / "out"
    bench_cli.judge_case(s_single, sout, "sword", judge_rows(sout, ["r1"]))
    spayload = json.loads((sout / "judge" / "sword" / "pass1" / "payload.json").read_text(encoding="utf-8"))
    assert set(spayload) == {"case", "reference", "criteria", "scale", "views", "candidates", "labels_sha"}
