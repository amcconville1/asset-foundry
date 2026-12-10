"""Bench suite loading, matrix, prepare, revise carry-over, runner, usage/transcripts, and CLI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from _bench_helpers import (
    MULTI,
    OTHER_FLAG,
    REPO,
    REVISE,
    SINGLE_ONE,
    SUITE,
    files_under,
    judges_suite,
    make_suite,
    multi_suite,
    revise_suite,
    round_one,
    transcript,
)
from foundry.bench import __main__ as bench_cli, runner, suite as suites, usage


# --- suite loading, prepare & matrix ----------------------------------------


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
        suites.load(make_suite(tmp_path / "a", SUITE.replace("repeats = 2", "repeets = 2")))
    with pytest.raises(ValueError, match="transcript.*allowed"):
        suites.load(make_suite(tmp_path / "b", SUITE.replace('"stream-json"', '"xml"')))
    with pytest.raises(FileNotFoundError, match="missing.md"):
        suites.load(make_suite(tmp_path / "c", SUITE.replace("arms/baseline.md", "arms/missing.md")))
    with pytest.raises(ValueError, match="not an arm"):
        suites.load(make_suite(tmp_path / "d", SUITE.replace('name = "demo"', 'name = "demo"\nbaseline = "nope"')))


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

    shipped = suites.load(REPO / "bench" / "props" / "suite.toml")
    assert set(shipped["cases"]) == {"greatsword", "bottle", "pauldron"} and shipped["baseline"] == "baseline"
    assert len(suites.matrix(shipped)) == 3 * 2 * 1 * shipped["repeats"]


def test_shipped_suite_judges_run_read_only():
    bench_root = REPO / "bench"
    loaded = {name: suites.load(bench_root / name / "suite.toml") for name in ("props", "anims")}
    for name, s in loaded.items():
        cmds = s["judge"]["cmds"]
        assert cmds, name
        for cmd in cmds:
            assert "--dangerously-skip-permissions" not in cmd, (name, cmd)
            assert "--yolo" not in cmd, (name, cmd)
    assert all("--mode plan" in cmd for cmd in loaded["anims"]["judge"]["cmds"])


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
    text = SUITE.replace(
        'reference = "cases/sword/reference.png"',
        'reference = "cases/sword/reference.png"\ntask = "rigged.md"\nnote = "About 2 m long."\ncriteria = ["pose_holds"]',
    )
    path = make_suite(tmp_path, text)
    (path.parent / "rigged.md").write_text("# Rigged task\n", encoding="utf-8")
    s = suites.load(path)
    assert s["cases"]["sword"]["criteria"] == ["pose_holds"]
    suites.prepare(s, tmp_path / "out")
    task = (tmp_path / "out" / "runs" / "sword-baseline-small-r1" / "TASK.md").read_text()
    assert task.startswith("# Rigged task") and "## This case\n\nAbout 2 m long." in task and "Build it." not in task
    assert task.index("This case") < task.index("Use Blender only.")


def test_suite_validates_mesh_check_limits_and_truth_dir(tmp_path):
    with pytest.raises(ValueError, match="sockets"):
        suites.load(make_suite(tmp_path / "a", SUITE.replace("skinned = true", 'skinned = true\nsockets = "hilt"')))
    with pytest.raises(ValueError, match="closed"):
        suites.load(make_suite(tmp_path / "b", SUITE.replace("skinned = true", 'skinned = true\nclosed = "yes"')))
    with pytest.raises(ValueError, match="sockets"):
        suites.load(make_suite(tmp_path / "c", SUITE.replace("skinned = true", 'skinned = true\nsockets = ["hilt", ""]')))
    with pytest.raises(FileNotFoundError, match="truth"):
        suites.load(make_suite(tmp_path / "d", SUITE.replace(
            "limits = { max_tris = 500 }",
            'limits = { max_tris = 500 }\ntruth_dir = "cases/sword/truth"',
        )))
    path = make_suite(tmp_path / "e", SUITE.replace(
        "limits = { max_tris = 500 }",
        'limits = { max_tris = 500, closed = true, sockets = ["grip"] }\ntruth_dir = "cases/sword/truth"',
    ))
    (path.parent / "cases" / "sword" / "truth").mkdir()
    s = suites.load(path)
    assert s["cases"]["sword"]["truth_dir"] == path.parent / "cases" / "sword" / "truth"
    assert s["cases"]["sword"]["limits"]["sockets"] == ["grip"] and s["cases"]["sword"]["limits"]["closed"] is True
    assert suites.load(make_suite(tmp_path / "f"))["cases"]["sword"]["truth_dir"] is None


def test_named_judges_and_agent_family_load(tmp_path):
    s = suites.load(judges_suite(tmp_path, {"ana": ("judge-a", "gemini"), "sam": ("judge-b", "")}))
    assert s["judge"]["judges"] == [
        {"name": "ana", "cmd": "judge-a", "family": "gemini"},
        {"name": "sam", "cmd": "judge-b", "family": ""},
    ]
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


def test_set_and_variants_suites_load_and_prepare_a_deliverables_note(tmp_path):
    s = suites.load(multi_suite(tmp_path / "a"))
    assert (s["mode"], s["quality_floor"], s["distinct_iou_max"]) == ("set", 5.0, 0.85)
    assert s["cases"]["sword"]["deliverables"] == ["deliver/*.glb"] and s["cases"]["sword"]["min_count"] == 2
    out = tmp_path / "out_a"
    suites.prepare(s, out)
    task = (out / "runs" / "sword-foundry-small-r1" / "TASK.md").read_text(encoding="utf-8")
    assert "## Deliverables" in task and "at least 2" in task and "`deliver/*.glb`" in task

    v = suites.load(multi_suite(
        tmp_path / "b",
        "variants",
        "quality_floor = 6\ndistinct_iou_max = 0.8",
        'deliverables = ["deliver/a.glb", "deliver/b.glb", "deliver/c.glb"]',
    ))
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
    ("variants", "deliverables = []", "", "non-empty list"),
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


# --- revise carry-over & keep_region loading --------------------------------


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
    assert files_under(rd / "previous") == [
        "deliver/model.glb", "deliver/recipe.json", "profile.toml", "sword_a.json", "work/build.py",
    ]
    task = (rd / "TASK.md").read_text(encoding="utf-8")
    assert "## Revision\n\n- **Change:** Make the blade longer.\n- **Keep:** The guard and grip as they are." in task
    assert "previous/deliver/model.glb" in task and "round one" not in task
    assert "source files" in task and "`previous/`" in task
    assert not (rd / "deliver").exists()


def test_revise_carries_over_each_arms_own_sources(tmp_path):
    s = suites.load(revise_suite(tmp_path, round_one(tmp_path)))
    out2 = tmp_path / "out2"
    suites.prepare(s, out2)
    want = {
        "foundry": ["deliver/model.glb", "deliver/recipe.json", "profile.toml", "sword_a.json", "work/build.py"],
        "baseline": ["deliver/model.glb", "scripts/make_sword.py", "work/sizes.json"],
    }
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


# --- usage & transcripts ----------------------------------------------------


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
    log.write_text(
        json.dumps({"type": "assistant", "message": {"id": "m1", "usage": {"input_tokens": 3, "output_tokens": 4}, "content": []}}) + "\n"
        + json.dumps({"type": "assistant", "message": {"id": "m1", "usage": {"input_tokens": 3, "output_tokens": 9}, "content": []}}) + "\n",
        encoding="utf-8",
    )
    u = usage.parse("stream-json", log)
    assert not u["finished"] and u["tokens"]["output"] == 9 and u["tokens"]["total"] == 12


def test_stream_json_with_an_event_field_on_a_system_line_is_not_taken_for_agy(tmp_path):
    """A transcript whose early system lines carry an `event` field is still a `type` transcript."""
    log = tmp_path / "t.jsonl"
    transcript(log, cost=2.5, out_tokens=400)
    head = (
        json.dumps({"type": "system", "subtype": "session_state_changed", "state": "running"}) + "\n"
        + json.dumps({"type": "system", "subtype": "ui_invalidate", "event": "ui.render"}) + "\n"
    )
    log.write_text(head + log.read_text(encoding="utf-8"), encoding="utf-8")
    u = usage.parse("stream-json", log)
    assert u["finished"] and u["cost_usd"] == 2.5 and u["turns"] == 9 and u["tokens"]["output"] == 400


def test_json_stats_usage_reads_tokens_and_tool_counts(tmp_path):
    log = tmp_path / "g.jsonl"
    log.write_text(
        "some banner line\n"
        + json.dumps({
            "response": "done",
            "stats": {
                "models": {
                    "m-1": {"api": {"totalLatencyMs": 60000}, "tokens": {"prompt": 1000, "candidates": 200, "cached": 700, "thoughts": 50}},
                    "m-2": {"api": {"totalLatencyMs": 30000}, "tokens": {"prompt": 100, "candidates": 10, "cached": 0, "thoughts": 0}},
                },
                "tools": {"totalCalls": 5, "totalFail": 2, "byName": {"shell": {"count": 4}, "read_file": {"count": 1}}},
            },
        }),
        encoding="utf-8",
    )
    u = usage.parse("json-stats", log)
    assert u["finished"] and u["cost_usd"] is None and u["api_seconds"] == 90.0
    assert u["tokens"] == {"input": 400, "cache_write": 0, "cache_read": 700, "output": 260, "total": 1360}
    assert u["tool_errors"] == 2 and u["tool_calls"] == {"shell": 4, "read_file": 1}
    (tmp_path / "bad.jsonl").write_text("not json at all", encoding="utf-8")
    assert usage.parse("json-stats", tmp_path / "bad.jsonl")["tokens"]["total"] == 0


def test_usage_parses_agy_stream_json(tmp_path):
    log = tmp_path / "run.jsonl"
    log.write_text(
        json.dumps({"event": "init", "init": {"model": "test"}}) + "\n"
        + json.dumps({
            "event": "step_update",
            "step_update": {
                "step_index": 1, "state": "DONE", "step_type": "agent_response",
                "usage": {"input_tokens": 1000, "cache_read_tokens": 4000, "output_tokens": 250},
            },
        }) + "\n"
        + json.dumps({
            "event": "step_update",
            "step_update": {
                "step_index": 2, "state": "DONE", "step_type": "tool", "tool_name": "read_file",
                "tool_info": {"parameters": {"Path": "sheet.png"}, "output": "ok"},
            },
        }) + "\n"
        + json.dumps({"event": "result", "result": {"status": "SUCCESS", "duration_seconds": 12.3}}) + "\n",
        encoding="utf-8",
    )
    rep = usage.parse("json-stats", log)
    assert rep["finished"] is True
    assert rep["turns"] == 1
    assert rep["looks"] == 1
    assert rep["tokens"]["total"] == 5250
    assert rep["tokens"]["output"] == 250


def test_friction_section_is_pulled_from_notes(tmp_path):
    notes = tmp_path / "NOTES.md"
    notes.write_text("# Notes\n## Approach\nA.\n## Friction\n- cmd X failed\n### detail\nmore\n## Wishlist\nW.\n", encoding="utf-8")
    assert usage.friction(notes) == "- cmd X failed\n### detail\nmore"
    assert usage.friction(tmp_path / "none.md") == ""


def test_forbidden_text_in_an_agents_own_notes_is_not_a_forbidden_call(tmp_path):
    log = tmp_path / "t.jsonl"
    log.write_text(
        json.dumps({
            "type": "assistant",
            "message": {
                "id": "m",
                "content": [
                    {"type": "tool_use", "name": "Write", "input": {"file_path": "NOTES.md", "content": "I did not use the foundry tool."}},
                    {"type": "tool_use", "name": "Bash", "input": {"command": "blender -b"}},
                ],
            },
        }) + "\n",
        encoding="utf-8",
    )
    assert usage.parse("stream-json", log, forbid=["foundry "])["forbidden"] == []


# --- runner & CLI -----------------------------------------------------------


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
    t = runner.run_one(cmd, run_dir, tmp_path / "logs", "slow", timeout_s=0.25)
    assert t["timed_out"] and t["exit"] == -1 and t["seconds"] < 15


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
