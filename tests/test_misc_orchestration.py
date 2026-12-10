"""Pure-Python unit tests for bench.measure, lineup.format_diff_summary, and rounds orchestration."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from _helpers import write_minimal_glb
from foundry import lineup, profile as prof, rounds
from foundry.bench import measure as bench_measure
from foundry.catalog import Catalog, read, write


# ---------------------------------------------------------------------------
# 1. foundry/bench/measure.py::measure()
# ---------------------------------------------------------------------------


def test_bench_measure_frame_clips_scale_tracks_corrupt_and_errors(tmp_path, monkeypatch):
    glb_anim = write_minimal_glb(
        tmp_path / "animated.glb",
        {
            "asset": {"version": "2.0"},
            "animations": [
                {
                    "name": "Walk",
                    "channels": [
                        {"target": {"node": 0, "path": "translation"}},
                        {"target": {"node": 1, "path": "scale"}},
                    ],
                },
                {
                    "channels": [
                        {"target": {"node": 2, "path": "rotation"}},
                        {"target": {"node": 3, "path": "scale"}},
                    ],
                },
            ],
        },
    )
    corrupt_glb = tmp_path / "corrupt.glb"
    corrupt_glb.write_bytes(b"not-a-valid-glb")
    prev_frame = tmp_path / "prev_stats.json"
    prev_frame.write_text('{"bbox_min": [0, 0, 0], "bbox_max": [1, 1, 1]}', encoding="utf-8")

    captured_calls: list[tuple[str, Path, list[str], float]] = []
    mode = {"rc": 0, "write_stats": True, "stdout": "line1\nline2\nboom"}

    def fake_run(blender, script, args, timeout=600.0):
        captured_calls.append((blender, Path(script), list(args), timeout))
        out_dir = Path(args[1])
        if mode["write_stats"]:
            (out_dir / "stats.json").write_text(
                json.dumps({"tris": 1200, "height_m": 1.8}),
                encoding="utf-8",
            )
        return subprocess.CompletedProcess([], mode["rc"], mode["stdout"], "")

    monkeypatch.setattr(bench_measure.blender_run, "run", fake_run)

    # With --frame and animated GLB
    out1 = tmp_path / "m1"
    stats1 = bench_measure.measure("fake-blender", glb_anim, out1, timeout=120.0, frame=prev_frame)
    assert captured_calls[-1][0] == "fake-blender"
    assert captured_calls[-1][1] == bench_measure.JOB
    assert captured_calls[-1][2] == [str(glb_anim), str(out1), "--frame", str(prev_frame)]
    assert captured_calls[-1][3] == 120.0
    assert stats1["framed_from"] == str(prev_frame)
    assert stats1["clips"] == 2
    assert stats1["clip_names"] == ["Walk", "clip_1"]
    assert stats1["scale_tracks"] == 2
    persisted = json.loads((out1 / "stats.json").read_text(encoding="utf-8"))
    assert persisted == stats1

    # Without --frame and corrupt/non-GLB falls back to clips=0, scale_tracks=0
    out2 = tmp_path / "m2"
    stats2 = bench_measure.measure("fake-blender", corrupt_glb, out2)
    assert captured_calls[-1][2] == [str(corrupt_glb), str(out2)]
    assert stats2["framed_from"] is None
    assert stats2["clips"] == 0
    assert stats2["clip_names"] == []
    assert stats2["scale_tracks"] == 0

    # Non-zero returncode raises RuntimeError even if stats.json exists
    mode["rc"] = 1
    mode["write_stats"] = True
    with pytest.raises(RuntimeError, match="could not measure.*boom"):
        bench_measure.measure("fake-blender", glb_anim, tmp_path / "m3")

    # Missing stats.json raises RuntimeError even if rc == 0
    mode["rc"] = 0
    mode["write_stats"] = False
    with pytest.raises(RuntimeError, match="could not measure"):
        bench_measure.measure("fake-blender", glb_anim, tmp_path / "m4")


# ---------------------------------------------------------------------------
# 2. foundry/lineup.py::format_diff_summary()
# ---------------------------------------------------------------------------


def test_format_diff_summary_full_partial_and_minimal():
    full_diff = {
        "metrics": {
            "tris_before": 1000,
            "tris_after": 1250,
            "tris_delta": 250,
            "tris_per_m_before": 500.0,
            "tris_per_m_after": 625.0,
            "size_before": [0.40, 0.20, 2.00],
            "size_after": [0.42, 0.20, 2.00],
            "glb_changed": True,
            "hash_source": "sha256",
            "materials_added": ["gold", "trim"],
            "materials_removed": ["rust"],
        },
        "views": {
            "front": {"rgb_l1": 0.0125, "mask_iou": 0.9812},
            "side": {"rgb_l1": 0.0050, "mask_iou": 0.9950},
        },
        "pillow_missing": True,
        "out": "out/diff.png",
    }
    txt = lineup.format_diff_summary(full_diff)
    assert "tris: 1000 -> 1250 (+250) | tris/m: 500.0 -> 625.0" in txt
    assert "size: 0.40x0.20x2.00 -> 0.42x0.20x2.00 m | glb_changed=True (sha256)" in txt
    assert "materials: +gold, trim | -rust" in txt
    assert "view front: rgb_l1=0.0125, mask_iou=0.9812" in txt
    assert "view side: rgb_l1=0.0050, mask_iou=0.9950" in txt
    assert "Pillow not installed" in txt
    assert "wrote diff sheet: out/diff.png" in txt

    # Only additions, no removals, no views, no pillow_missing, no out
    only_add = {
        "metrics": {
            **full_diff["metrics"],
            "tris_delta": -50,
            "tris_after": 950,
            "materials_added": ["leather"],
            "materials_removed": [],
        },
        "views": {},
        "pillow_missing": False,
        "out": None,
    }
    txt2 = lineup.format_diff_summary(only_add)
    assert "materials: +leather | --" in txt2
    assert "Pillow" not in txt2
    assert "wrote diff sheet" not in txt2

    # No material delta and no metrics
    assert lineup.format_diff_summary({"metrics": None, "views": {}, "pillow_missing": False, "out": None}) == ""
    no_mat = {
        "metrics": {**full_diff["metrics"], "materials_added": [], "materials_removed": []},
        "views": {},
    }
    assert "materials:" not in lineup.format_diff_summary(no_mat)


# ---------------------------------------------------------------------------
# 3. foundry/rounds.py::status_text() and build_round() animation branch
# ---------------------------------------------------------------------------


def test_rounds_status_text_mixed_verdicts_and_failing_variants(tmp_path):
    cat = Catalog(tmp_path / "catalog")
    cat.create("swords", "weapon", "heavy two-handers")

    # Round 1: reviewed with mixed verdicts (use, like, cut + empty/unknown verdict)
    r1 = cat.new_round(
        "swords",
        "first pass",
        [
            {"family": "weapon", "name": "a", "parts": [{"id": "b", "part": "block"}]},
            {"family": "weapon", "name": "b", "parts": [{"id": "b", "part": "block"}]},
            {"family": "weapon", "name": "c", "parts": [{"id": "b", "part": "block"}]},
        ],
    )
    for vid in r1["variants"]:
        d = cat.variant_dir("swords", vid)
        write(d / "report.json", {"ok": True, "stats": {"tris": 12}, "rules": []})
        (d / "sheet.png").write_bytes(b"\x89PNG fake")
    cat.submit("swords", 1)
    cat.set_verdict("swords", "r1-A", "ana", "use", "great")
    cat.set_verdict("swords", "r1-B", "ana", "like", "nice")
    cat.set_verdict("swords", "r1-B", "sam", "cut", "too thin")
    write(cat.variant_dir("swords", "r1-C") / "verdicts.json", {"sam": {"verdict": ""}})
    cat.mark_reviewed("swords", 1)

    # Round 2: building with two failing variants (failed_rules vs error) and one passing
    cat.new_round(
        "swords",
        "second pass",
        [
            {"family": "weapon", "name": "d", "parts": [{"id": "b", "part": "block"}]},
            {"family": "weapon", "name": "e", "parts": [{"id": "b", "part": "block"}]},
            {"family": "weapon", "name": "f", "parts": [{"id": "b", "part": "block"}]},
        ],
    )
    write(
        cat.variant_dir("swords", "r2-A") / "report.json",
        {"ok": False, "rules": [{"rule": "tri_budget", "ok": False}, {"rule": "closed", "ok": False}]},
    )
    write(
        cat.variant_dir("swords", "r2-B") / "report.json",
        {"ok": False, "rules": [], "errors": ["boom"]},
    )
    write(cat.variant_dir("swords", "r2-C") / "report.json", {"ok": True, "rules": []})

    txt = rounds.status_text(cat, "swords")
    lines = txt.splitlines()
    assert lines[0] == "swords (weapon, open): heavy two-handers"
    assert "round 1: reviewed, 3 variants; use 1, like 1, cut 1" in lines[1]
    assert "failing:" not in lines[1]
    assert "round 2: building, 3 variants; failing: r2-A (tri_budget, closed); r2-B (error)" in lines[2]


def test_rounds_build_round_animation_bake_one_success_and_error(tmp_path, monkeypatch):
    cat = Catalog(tmp_path / "catalog")
    cat.create("locomotion", "animation", "walk and run cycles")
    profile = prof.load(None)

    cat.new_round(
        "locomotion",
        "round 1",
        [
            {"name": "walk_good", "rig": "rig.glb", "clips": [{"name": "Walk", "kind": "cycle"}]},
            {"name": "walk_bad", "rig": "rig.glb", "clips": [{"name": "Run", "kind": "cycle"}]},
        ],
    )

    def fake_bake(spec_d, vdir, profile=None, base_dir=None, render=True):
        if spec_d["name"] == "walk_bad":
            raise RuntimeError("missing bone pelvis")
        (Path(vdir) / "anim_sheet.png").write_bytes(b"\x89PNG-anim-sheet")
        return {
            "ok": True,
            "name": spec_d["name"],
            "clips": [
                {
                    "name": "Walk",
                    "reach_warnings": ["hand_r overshoot"],
                    "qa": {"qa_warnings": ["foot_slide", "pop_frame"]},
                }
            ],
        }

    compose_calls: list[tuple[Path, list[str]]] = []
    monkeypatch.setattr(rounds.animator, "bake_animations", fake_bake)
    monkeypatch.setattr(
        rounds.sheet,
        "compose_round",
        lambda rdir, vids: compose_calls.append((Path(rdir), list(vids))),
    )

    results = rounds.build_round(cat, profile, "locomotion", 1, render=True)
    by_id = {r["id"]: r for r in results}

    # Variant A succeeded: anim_sheet.png copied -> sheet.png and warnings summed (1 reach + 2 QA = 3)
    assert by_id["r1-A"]["ok"] is True
    assert by_id["r1-A"]["kind"] == "animation"
    assert by_id["r1-A"]["stats"] == {"clips": 1, "warnings": 3}
    vdir_a = cat.variant_dir("locomotion", "r1-A")
    assert (vdir_a / "sheet.png").read_bytes() == b"\x89PNG-anim-sheet"
    assert read(vdir_a / "report.json")["stats"] == {"clips": 1, "warnings": 3}

    # Variant B raised: exception captured into ok=False report
    assert by_id["r1-B"]["ok"] is False
    assert by_id["r1-B"]["kind"] == "animation"
    assert by_id["r1-B"]["errors"] == ["missing bone pelvis"]
    assert read(cat.variant_dir("locomotion", "r1-B") / "report.json")["ok"] is False

    # Round transitioned to built and compose_round was invoked
    assert cat.round("locomotion", 1)["status"] == "built"
    assert compose_calls == [(cat.round_dir("locomotion", 1), ["r1-A", "r1-B"])]
