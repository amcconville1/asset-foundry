"""Bench judging: blind labels, strips/boards, named judges, agreement, human judge, and mode-aware prompts."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from _bench_helpers import (
    FAKE_HOME,
    MULTI,
    PRIVATE_BITS,
    REPO,
    REVISE,
    SUITE,
    fake_item_measure,
    judge_rows,
    judges_suite,
    make_suite,
    multi_run,
    multi_suite,
    patch_judge_ask,
    render,
    revise_suite,
    round_one,
    row,
    transcript,
)
from foundry.bench import __main__ as bench_cli, judge, measure, report, suite as suites

HUMAN_JUDGE = REPO / "bench" / "judges" / "human_judge.py"


def _run_human(tmp_path: Path, payload: dict, verdicts: Path):
    cwd = tmp_path / "pass1"
    cwd.mkdir(exist_ok=True)
    return subprocess.run(
        [sys.executable, str(HUMAN_JUDGE), "--verdicts", str(verdicts)],
        cwd=cwd,
        input=json.dumps(payload),
        capture_output=True,
        text=True,
    )


def _load_agent_judge():
    path = REPO / "bench" / "judges" / "agent_judge.py"
    spec = importlib.util.spec_from_file_location("agent_judge", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


# --- blind labels, strips, boards & judge.ask() IPC -------------------------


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
        " 'notes': {'A': 'close'}}))\n",
        encoding="utf-8",
    )
    payload = {"criteria": ["silhouette", "overall"], "candidates": {"A": str(a), "B": str(a)}}
    res = judge.ask(f'"{sys.executable}" "{script}"', payload, tmp_path)
    assert res["scores"]["B"]["overall"] == 4

    bad = tmp_path / "bad_judge.py"
    bad.write_text('print(\'{"scores": {"A": {}}}\')\n', encoding="utf-8")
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


# --- judge_case caching, unblinding, named judges & human judge -------------


def test_score_leaves_out_runs_not_launched_and_rejudges_when_the_board_changes(tmp_path, monkeypatch):
    judge_cmd = "mock://count-judge"
    counts = patch_judge_ask(monkeypatch, {judge_cmd: 5})
    text = MULTI.replace("repeats = 2", "repeats = 1").replace("passes = 2", f"passes = 1\ncmd = '{judge_cmd}'")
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

    real_score = bench_cli.score_run

    def fake_score(s, o, run, blender):  # stands in for Blender: delivered runs get stats
        r = real_score(s, o, run, None)
        if r["delivered"]:
            r["stats"], r["limits_ok"] = {"tris": 10}, True
        return r

    monkeypatch.setattr(bench_cli, "score_run", fake_score)
    deliver("sword-foundry-small-r1")
    assert bench_cli.main([str(path), "score", "--out", str(out), "--no-render"]) == 0
    rows = json.loads((out / "results.json").read_text())["rows"]
    assert [r["id"] for r in rows] == ["sword-foundry-small-r1"] and rows[0]["judged"]["quality"] == 5.0
    assert bench_cli.main([str(path), "score", "--out", str(out), "--no-render"]) == 0
    assert counts[judge_cmd] == 1            # same board: the verdict was kept
    deliver("sword-baseline-other-r1")
    assert bench_cli.main([str(path), "score", "--out", str(out), "--no-render"]) == 0
    assert counts[judge_cmd] == 2            # a new candidate: judged again
    assert len(json.loads((out / "results.json").read_text())["rows"]) == 2


def test_judge_case_for_a_revision_shows_round_one_above_round_two(tmp_path, monkeypatch):
    cmd = "mock://rev-judge"
    patch_judge_ask(monkeypatch, {cmd: 5})
    out1 = round_one(tmp_path)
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


def test_every_named_judge_scores_every_pass_and_caches_on_its_own(tmp_path, monkeypatch):
    ana_cmd, sam_cmd = "mock://ana", "mock://sam"
    counts = patch_judge_ask(monkeypatch, {ana_cmd: 8, sam_cmd: 4})
    s = suites.load(judges_suite(tmp_path, {"ana": (ana_cmd, "gemini"), "sam": (sam_cmd, "claude")}))
    out = tmp_path / "out"
    rows = judge_rows(out, ["r1", "r2"])
    got = bench_cli.judge_case(s, out, "sword", rows)
    assert counts[ana_cmd] == 2 and counts[sam_cmd] == 2
    for k in (1, 2):
        pdir = out / "judge" / "sword" / f"pass{k}"
        assert (pdir / "result_ana.json").is_file() and (pdir / "result_sam.json").is_file()
        payload = json.loads((pdir / "payload.json").read_text())
        labels = json.loads((pdir / "labels.json").read_text())
        assert payload["labels_sha"] == hashlib.sha256(
            json.dumps(labels, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        assert "r1" not in json.dumps(payload)
    assert got["r1"]["quality"] == 6.0 and got["r1"]["passes"] == 4
    assert got["r1"]["by_judge"]["ana"] == {
        "family": "gemini",
        "criteria": {"silhouette": 8.0, "overall": 8.0},
        "passes": 2,
        "quality": 8.0,
    }

    for k in (1, 2):  # judge sam lost its verdicts; ana's are kept
        (out / "judge" / "sword" / f"pass{k}" / "result_sam.json").unlink()
    bench_cli.judge_case(s, out, "sword", rows)
    assert counts[ana_cmd] == 2 and counts[sam_cmd] == 4

    rows = judge_rows(out, ["r1", "r2", "r3"])  # a new candidate: every judge again
    got = bench_cli.judge_case(s, out, "sword", rows)
    assert counts[ana_cmd] == 4 and counts[sam_cmd] == 6 and got["r3"]["quality"] == 6.0


def test_a_pending_human_judge_does_not_stop_the_others(tmp_path, monkeypatch, capsys):
    verdicts = tmp_path / "verdicts"
    bot_cmd = "mock://bot"
    counts = patch_judge_ask(monkeypatch, {bot_cmd: 6})
    human = f'"{Path(sys.executable).as_posix()}" "{HUMAN_JUDGE.as_posix()}" --verdicts "{verdicts.as_posix()}"'
    path = judges_suite(tmp_path, {"bot": (bot_cmd, "gemini"), "ana": (human, "human")})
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
        r = real_score(s, o, run, None)
        r["stats"], r["limits_ok"] = {"tris": 10}, True
        return r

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
    assert counts[bot_cmd] == 1  # the machine verdict was kept
    assert all(set(r["judged"]["by_judge"]) == {"bot", "ana"} for r in rows)
    assert rows[0]["judged"]["quality"] == 7.5 and rows[0]["judged"]["cross_family_quality"] == 7.5


def test_legacy_rows_carry_no_cross_family_quality(tmp_path, monkeypatch):
    jcmd = "mock://legacy"
    patch_judge_ask(monkeypatch, {jcmd: 5})
    s = suites.load(make_suite(tmp_path, SUITE.replace("passes = 2", f"passes = 1\ncmd = '{jcmd}'")))
    out = tmp_path / "out"
    got = bench_cli.judge_case(s, out, "sword", judge_rows(out, ["r1"]))
    assert "by_judge" not in got["r1"] and (out / "judge" / "sword" / "pass1" / "result.json").is_file()


def test_unblind_with_named_judges_keeps_the_overall_mean_and_splits_by_judge():
    def res(a, b):
        return {"scores": {"A": {"silhouette": a, "overall": a}, "B": {"silhouette": b, "overall": b}}}
    passes = [
        {"labels": {"A": "x", "B": "y"}, "result": res(8, 2), "judge": "ana", "family": "gemini"},
        {"labels": {"A": "y", "B": "x"}, "result": res(4, 6), "judge": "ana", "family": "gemini"},
        {"labels": {"A": "x", "B": "y"}, "result": res(1, 3), "judge": "sam", "family": "claude"},
    ]
    got = judge.unblind(passes, ["silhouette", "overall"])
    assert got["x"]["quality"] == 5.0 and got["x"]["passes"] == 3 and got["x"]["criteria"]["overall"] == 5.0
    assert got["x"]["by_judge"]["ana"] == {
        "family": "gemini",
        "criteria": {"silhouette": 7.0, "overall": 7.0},
        "passes": 2,
        "quality": 7.0,
    }
    assert got["x"]["by_judge"]["sam"]["quality"] == 1.0 and got["y"]["by_judge"]["sam"]["passes"] == 1


def test_cross_family_quality_leaves_out_the_builders_family():
    judged = {
        "by_judge": {
            "a": {"family": "claude", "quality": 9.0},
            "b": {"family": "gemini", "quality": 6.0},
            "h": {"family": "human", "quality": 4.0},
            "u": {"family": "", "quality": 1.0},
            "n": {"family": "openai", "quality": None},
        }
    }
    assert judge.cross_family_quality(judged, "claude") == 5.0
    assert judge.cross_family_quality(judged, "") == 5.0
    assert judge.cross_family_quality(None, "claude") is None
    assert judge.cross_family_quality({"quality": 3.0}, "claude") is None
    assert judge.cross_family_quality({"by_judge": {"a": {"family": "claude", "quality": 9.0}}}, "claude") is None


def test_pairwise_agreement_mae_and_spearman_with_ties():
    def r(**q):
        return {"judged": {"by_judge": {j: {"family": "", "quality": v} for j, v in q.items()}}}
    rows = [
        r(a=1.0, b=2.0, c=5.0),
        r(a=2.0, b=2.0, c=5.0),
        r(a=3.0, b=4.0, c=5.0),
        r(a=4.0, b=None),
        {"judged": None},
        {"judged": {"quality": 3.0}},
        {},
    ]
    got = {(p["judge_a"], p["judge_b"]): p for p in judge.pairwise_agreement(rows)}
    assert set(got) == {("a", "b"), ("a", "c"), ("b", "c")}
    ab = got[("a", "b")]
    assert ab["n"] == 3 and ab["mae"] == pytest.approx(2 / 3)
    # ranks a = 1, 2, 3; b = 1.5, 1.5, 3 -> Pearson of ranks = 0.866...
    assert ab["spearman"] == pytest.approx(3 ** 0.5 / 2)
    assert got[("a", "c")]["spearman"] is None and got[("a", "c")]["mae"] == pytest.approx(3.0)
    assert judge.pairwise_agreement([r(a=1.0, b=2.0)]) == []


def test_human_judge_writes_a_template_then_checks_and_prints_the_verdict(tmp_path):
    payload = {
        "case": "sword",
        "criteria": ["silhouette", "overall"],
        "candidates": {"A": "A.png", "B": "B.png"},
        "labels_sha": "abc123",
    }
    verdicts = tmp_path / "verdicts"
    p = _run_human(tmp_path, payload, verdicts)
    file = verdicts / "sword" / "pass1.json"
    assert p.returncode == 1 and str(file) in p.stderr
    tpl = json.loads(file.read_text())
    assert tpl == {
        "case": "sword",
        "pass": "pass1",
        "board": "board.png",
        "labels_sha": "abc123",
        "scores": {"A": {"silhouette": None, "overall": None}, "B": {"silhouette": None, "overall": None}},
        "notes": {"A": "", "B": ""},
    }

    p = _run_human(tmp_path, payload, verdicts)  # still blank
    assert p.returncode == 1 and "A" in p.stderr and "silhouette" in p.stderr

    tpl["scores"] = {"A": {"silhouette": 7, "overall": 8.5}, "B": {"silhouette": 2, "overall": 3}}
    file.write_text(json.dumps(tpl))
    p = _run_human(tmp_path, payload, verdicts)
    assert p.returncode == 0 and json.loads(p.stdout)["scores"]["A"]["overall"] == 8.5

    tpl["scores"]["B"]["overall"] = 11
    file.write_text(json.dumps(tpl))
    assert _run_human(tmp_path, payload, verdicts).returncode == 1

    tpl["scores"]["B"]["overall"] = 3
    file.write_text(json.dumps(tpl))
    p = _run_human(tmp_path, {**payload, "labels_sha": "fff999"}, verdicts)
    assert p.returncode == 1 and "labels_sha" in p.stderr and "stale" in p.stderr

    single = tmp_path / "one.json"
    single.write_text(json.dumps(tpl))
    assert _run_human(tmp_path, payload, single).returncode == 0


def test_multi_deliverable_score_judges_every_item_floors_and_reports(tmp_path, monkeypatch, capsys):
    cmd = "mock://multi-judge"
    patch_judge_ask(monkeypatch, {cmd: 4})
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
    strip_png = next((out / "judge" / "sword" / "pass1").glob("[A-Z].png"))
    _, h = Image.open(strip_png).size
    cell_h = max(120, min(280, 1400 // 3))
    assert h == 30 + 3 * (cell_h + 10)  # one row per delivered model, none left out
    payload = json.loads((out / "judge" / "sword" / "pass1" / "payload.json").read_text(encoding="utf-8"))
    assert payload["mode"] == "variants"

    good = {
        **r,
        "id": "good",
        "variant_metrics": {**vm, "distinct_valid": 2, "valid": 3, "floor_passed": True, "mean_distinctness": 0.4},
    }
    set_row = {
        "id": "set1",
        "case": "sword",
        "arm": "baseline",
        "agent": "small",
        "repeat": 1,
        "delivered": True,
        "limits_ok": True,
        "usage": {"cost_usd": 2.0},
        "items": [{"path": "deliver/a.glb"}] * 4,
        "set_metrics": {"mean_lab_dist": 7.25, "tri_density_cv": 0.125, "floor_passed": True},
    }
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

    raw = {
        "suite": "demo",
        "rows": [
            {
                **r,
                "items": [
                    {**it, "error": "boom at " + FAKE_HOME, "stats": {**it["stats"], "file": FAKE_HOME + "\\a.glb"}}
                    for it in r["items"]
                ],
            },
            set_row,
        ],
    }
    pub = report.scrub_results(raw, root=tmp_path)
    p0 = pub["rows"][0]
    assert p0["variant_metrics"] == vm and pub["rows"][1]["set_metrics"] == set_row["set_metrics"]
    assert [it["path"] for it in p0["items"]] == ["deliver/a.glb", "deliver/b.glb", "deliver/c.glb"]
    assert all(set(it) <= set(report.PUBLISH_ITEM_KEYS) for it in p0["items"])
    text = json.dumps(pub)
    assert not [bit for bit in PRIVATE_BITS if bit in text] and str(tmp_path) not in text


# --- mode-aware judge payloads and prompts ----------------------------------


def test_agent_judge_single_and_anim_prompts_structure():
    aj = _load_agent_judge()
    reply_contract = (
        '{"scores": {"A": {"<criterion>": 0}}, "notes": {"A": "one sentence: the biggest miss"}, '
        '"ranking": ["best letter", "...", "worst letter"]}'
    )

    single_criteria = ["silhouette", "proportions", "parts_present", "materials", "mesh_quality", "overall"]
    single_text = aj.prompt({
        "case": "sword",
        "reference": "reference.png",
        "criteria": single_criteria,
        "scale": "0-10",
        "views": ["front", "threeq", "side", "back", "clay_threeq"],
        "candidates": {"A": "A.png", "B": "B.png"},
        "labels_sha": "0123456789abcdef",
    })
    assert "3D models" in single_text and "one reference image" in single_text
    assert "`reference.png`" in single_text and "`A.png` (A)" in single_text and "`B.png` (B)" in single_text
    assert "front, threeq, side, back, clay_threeq" in single_text
    assert "clay is the form with no colour; posed is a bend test" in single_text
    for c in single_criteria:
        assert f"- {c}: {aj.MEANING[c]}" in single_text
    assert "0 to 10" in single_text and "Anchors:" in single_text and "0 =" in single_text and "10 =" in single_text
    assert reply_contract in single_text

    anim_criteria = ["pose_silhouette", "timing_and_arc", "overall"]
    anim_text = aj.prompt({
        "case": "slash",
        "reference": "reference.png",
        "criteria": anim_criteria,
        "scale": "0-10",
        "views": [f"anim_f{i:02d}" for i in range(6)] + [f"anim_side_f{i:02d}" for i in range(6)],
        "candidates": {"A": "A.png"},
        "labels_sha": "fedcba9876543210",
    })
    assert "3D humanoid animation clips" in anim_text and "reference motion strip" in anim_text
    assert "`reference.png`" in anim_text and "`A.png` (A)" in anim_text
    assert "6 evenly spaced frames" in anim_text
    assert "top row: 3/4 view" in anim_text and "bottom row: side view" in anim_text
    for c in anim_criteria:
        assert f"- {c}: {aj.MEANING[c]}" in anim_text
    assert "0 to 10" in anim_text and "Anchors:" in anim_text and "0 =" in anim_text and "10 =" in anim_text
    assert reply_contract in anim_text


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


def test_judge_case_payload_fields_by_mode_and_invalidates_on_payload_change(tmp_path, monkeypatch):
    rev_cmd, set_cmd, var_cmd, single_cmd = "mock://revj", "mock://setj", "mock://varj", "mock://sj"
    counts = patch_judge_ask(monkeypatch, {rev_cmd: 7, set_cmd: 6, var_cmd: 6, single_cmd: 8})

    # 1. Revise suite emits mode="revise", change, keep, note (skipping blank fields) and invalidates on payload change
    out1 = round_one(tmp_path / "rev")
    rev_text = REVISE.replace("passes = 2", f"passes = 1\ncmd = '{rev_cmd}'").replace(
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
    assert counts[rev_cmd] == 1

    # Re-running with identical labels and payload keeps the cached verdict
    bench_cli.judge_case(s_rev, out2, "sword", rev_rows)
    assert counts[rev_cmd] == 1

    # Changing payload content while labels.json stays identical invalidates stale result*.json
    old_labels = json.loads((pdir / "labels.json").read_text(encoding="utf-8"))
    s_rev["cases"]["sword"]["note"] = "   "  # blank note should disappear from payload
    s_rev["cases"]["sword"]["change"] = "Make the blade much wider."
    bench_cli.judge_case(s_rev, out2, "sword", rev_rows)
    assert json.loads((pdir / "labels.json").read_text(encoding="utf-8")) == old_labels
    assert counts[rev_cmd] == 2
    rev_payload2 = json.loads((pdir / "payload.json").read_text(encoding="utf-8"))
    assert rev_payload2["change"] == "Make the blade much wider."
    assert "note" not in rev_payload2

    # 2. Set / variants suite emits mode, max item_count across candidates, and note when non-empty
    for mode, mcmd in (("set", set_cmd), ("variants", var_cmd)):
        sub = tmp_path / mode
        sub.mkdir()
        path = multi_suite(sub, mode, 'deliverables = ["deliver/*.glb"]\nmin_count = 2', 'note = "Match the worn iron style."')
        path.write_text(path.read_text(encoding="utf-8").replace("passes = 2", f"passes = 1\ncmd = '{mcmd}'"), encoding="utf-8")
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
        assert "note" not in mpayload2 and counts[mcmd] == 2

    # 3. Single suite omits mode, rows, note, change, keep, item_count (backward-compatible payload)
    single_dir = tmp_path / "single"
    single_dir.mkdir()
    s_text = SUITE.replace("passes = 2", f"passes = 1\ncmd = '{single_cmd}'").replace(
        "limits = { max_tris = 500 }",
        'limits = { max_tris = 500 }\nnote = "A single sword note."',
    )
    s_single = suites.load(make_suite(single_dir, s_text))
    sout = single_dir / "out"
    bench_cli.judge_case(s_single, sout, "sword", judge_rows(sout, ["r1"]))
    spayload = json.loads((sout / "judge" / "sword" / "pass1" / "payload.json").read_text(encoding="utf-8"))
    assert set(spayload) == {"case", "reference", "criteria", "scale", "views", "candidates", "labels_sha"}
