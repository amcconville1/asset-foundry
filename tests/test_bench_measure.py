"""Bench measurement: mesh checks, limits, truth IoU, revise projection, multi-deliverables, and public CC0 suite."""

from __future__ import annotations

import ast
import json
import math
import os
import py_compile
import struct
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from _bench_helpers import (
    REPO,
    REVISE,
    SUITE,
    check_private_mod,
    fake_item_measure,
    make_suite,
    multi_run,
    render,
    revise_suite,
    round_one,
    row,
)
from _helpers import write_minimal_glb
from foundry.bench import __main__ as bench_cli, measure, report, suite as suites

CUBE_V = [(x, y, z) for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)]
# outward-facing (counter-clockwise seen from outside) quads on the 8 corners above
CUBE_QUADS = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]

PUBLIC = REPO / "bench" / "public"
PUBLIC_CASES = ("chalice", "lantern", "pillar", "anvil", "shield", "crate")
TRUTH_CASES = ("chalice", "lantern", "pillar")

# an asymmetric model: an L in front (mirrored from behind), a different L from the side
FRONT, SIDE = [(4, 4, 14, 46), (14, 36, 36, 46)], [(20, 4, 30, 46), (4, 4, 20, 14)]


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


def write_glb(path: Path, parts, empties=()) -> Path:
    """A minimal glTF binary: one mesh node per (verts, tris) part, plus named empty nodes."""
    blob, views, accessors, meshes = b"", [], [], []
    for verts, tris in parts:
        pos = b"".join(struct.pack("<3f", *v) for v in verts)
        idx = b"".join(struct.pack("<3I", *t) for t in tris)
        for data, target in ((pos, 34962), (idx, 34963)):
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data), "target": target})
            blob += data
        accessors += [
            {
                "bufferView": len(views) - 2,
                "componentType": 5126,
                "count": len(verts),
                "type": "VEC3",
                "min": [min(v[i] for v in verts) for i in range(3)],
                "max": [max(v[i] for v in verts) for i in range(3)],
            },
            {"bufferView": len(views) - 1, "componentType": 5125, "count": 3 * len(tris), "type": "SCALAR"},
        ]
        meshes.append({"primitives": [{"attributes": {"POSITION": len(accessors) - 2}, "indices": len(accessors) - 1}]})
    nodes = [{"mesh": i, "name": f"part{i}"} for i in range(len(meshes))] + [
        {"name": n, "translation": [0, 1, 0]} for n in empties
    ]
    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": views,
        "accessors": accessors,
    }
    js = json.dumps(gltf).encode()
    js += b" " * (-len(js) % 4)
    blob += b"\0" * (-len(blob) % 4)
    body = struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(blob), b"BIN\0") + blob
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body)
    return path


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
        stats = {
            "tris": 12,
            "height_m": 1.0,
            "armatures": 1,
            "deforming_bones": 1,
            "skinned_vert_share": 1.0,
            "bone_parented_meshes": 0,
            "mesh_checks": {},
            "framed_from": str(frame) if frame else None,
        }
        (out_dir / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
        return stats
    return go


def views(item: Path, rgb=(200, 40, 40), boxes=None, size=(40, 50)) -> Path:
    """Front/threeq/side/back renders, each one box (or `boxes[view]`) in one colour."""
    boxes = boxes or {}
    for v in ("front", "threeq", "side", "back"):
        render(item / f"{v}.png", [(boxes.get(v, (10, 10, 30, 40)), rgb)], size=size)
    return item


def shaped(item: Path, front: list, side: list, back: list) -> Path:
    """Front, side and back renders, each a list of boxes as that camera sees them."""
    for v, bxs in (("front", front), ("side", side), ("back", back), ("threeq", front)):
        render(item / f"{v}.png", [(b, (90, 90, 90)) for b in bxs], size=(40, 50))
    return item


def mirror(boxes: list, w: int = 40) -> list:
    return [(w - x1, y0, w - x0, y1) for x0, y0, x1, y1 in boxes]


def _mask(path: Path, background=None):
    im = Image.open(path)
    if background is None:
        return im.getchannel("A").point(lambda a: 255 if a > 0 else 0).tobytes()
    data, bg = im.convert("RGB").tobytes(), bytes(background)
    return bytes(0 if data[i : i + 3] == bg else 255 for i in range(0, len(data), 3))


def _iou(a: bytes, b: bytes) -> float:
    both = sum(1 for x, y in zip(a, b) if x and y)
    either = sum(1 for x, y in zip(a, b) if x or y)
    return both / either if either else 1.0


# --- limits & measure() orchestration ---------------------------------------


def test_limits_check_tris_height_and_real_skinning():
    stats = {
        "tris": 800,
        "height_m": 1.84,
        "armatures": 1,
        "deforming_bones": 20,
        "skinned_vert_share": 0.97,
        "bone_parented_meshes": 0,
    }
    limits = {"max_tris": 1000, "min_height": 1.6, "max_height": 2.1, "skinned": True, "min_bones": 15}
    assert all(c["ok"] for c in measure.check_limits(stats, limits))
    failed = {c["check"] for c in measure.check_limits({**stats, "tris": 2000, "deforming_bones": 0}, limits) if not c["ok"]}
    assert failed == {"max_tris", "skinned", "min_bones"}
    assert measure.check_limits(stats, {}) == []


def test_b3_bench_anim_limits_and_suite_load():
    limits = {"skinned": True, "min_bones": 15, "min_clips": 1, "no_scale_tracks": True}
    ok_stats = {
        "armatures": 1,
        "deforming_bones": 23,
        "skinned_vert_share": 1.0,
        "bone_parented_meshes": 0,
        "clips": 2,
        "scale_tracks": 0,
    }
    checks = measure.check_limits(ok_stats, limits)
    assert all(c["ok"] for c in checks)

    bad_stats = {**ok_stats, "clips": 0, "scale_tracks": 3}
    bad_checks = {c["check"]: c["ok"] for c in measure.check_limits(bad_stats, limits)}
    assert bad_checks["min_clips"] is False
    assert bad_checks["no_scale_tracks"] is False

    suite_path = REPO / "bench" / "anims" / "suite.toml"
    loaded = suites.load(suite_path)
    assert loaded["name"] == "anims"
    assert "gemini" in loaded["agents"]
    assert set(loaded["cases"].keys()) == {"guard_idle", "walk_cycle", "overhead_slash"}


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

    monkeypatch.setattr(measure.blender_run, "run", fake_run)

    # With --frame and animated GLB
    out1 = tmp_path / "m1"
    stats1 = measure.measure("fake-blender", glb_anim, out1, timeout=120.0, frame=prev_frame)
    assert captured_calls[-1][0] == "fake-blender"
    assert captured_calls[-1][1] == measure.JOB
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
    stats2 = measure.measure("fake-blender", corrupt_glb, out2)
    assert captured_calls[-1][2] == [str(corrupt_glb), str(out2)]
    assert stats2["framed_from"] is None
    assert stats2["clips"] == 0
    assert stats2["clip_names"] == []
    assert stats2["scale_tracks"] == 0

    # Non-zero returncode raises RuntimeError even if stats.json exists
    mode["rc"] = 1
    mode["write_stats"] = True
    with pytest.raises(RuntimeError, match="could not measure.*boom"):
        measure.measure("fake-blender", glb_anim, tmp_path / "m3")

    # Missing stats.json raises RuntimeError even if rc == 0
    mode["rc"] = 0
    mode["write_stats"] = False
    with pytest.raises(RuntimeError, match="could not measure"):
        measure.measure("fake-blender", glb_anim, tmp_path / "m4")


# --- neutral mesh checks ----------------------------------------------------


def test_mesh_stats_closed_cube_passes_every_check():
    s = measure.mesh_stats(CUBE_V, cube_tris())
    assert s["mesh_checks"] == {
        "closed": True,
        "outward_normals": True,
        "grounded": True,
        "no_degenerate": True,
        "single_part": True,
    }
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

    s = measure.mesh_stats(CUBE_V + [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)], cube_tris() + [(8, 9, 10)])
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
    got = {c["check"]: c for c in measure.check_limits(stats, {"closed": True, "outward_normals": True, "grounded": False, "sockets": ["grip"]})}
    assert got["closed"]["ok"] and not got["outward_normals"]["ok"] and "grounded" not in got
    assert got["sockets"]["ok"] and got["sockets"]["value"] == ["grip", "tip"] and got["sockets"]["limit"] == ["grip"]
    got = {c["check"]: c for c in measure.check_limits(stats, {"sockets": ["Grip", "tip"], "single_part": None})}
    assert not got["sockets"]["ok"] and "single_part" not in got  # names are case-sensitive
    legacy = measure.check_limits({"tris": 12}, {"closed": True, "sockets": ["grip"], "no_degenerate": True})
    assert [(c["check"], c["ok"], c["value"]) for c in legacy] == [
        ("closed", False, None),
        ("no_degenerate", False, None),
        ("sockets", False, None),
    ]


# --- truth silhouettes & revise projection ----------------------------------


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
        "limits = { max_tris = 500 }",
        'limits = { max_tris = 500 }\ntruth_dir = "cases/sword/truth"',
    ))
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
    fresh = {
        "tris": 12,
        "height_m": 1.0,
        "armatures": 1,
        "deforming_bones": 1,
        "skinned_vert_share": 1.0,
        "bone_parented_meshes": 0,
        "mesh_checks": {},
        "sockets": [],
    }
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

    rows = [
        {**row("f1", "foundry", 2.0, 1000, 600, 7.0), "truth_iou": {"views": {}, "mean": 0.8125}},
        row("b1", "baseline", 6.0, 4000, 1800, 6.5),
    ]
    assert report.flat(rows[0])["truth_iou"] == 0.8125 and report.flat(rows[1])["truth_iou"] is None
    text = report.markdown("demo", rows, "baseline")
    assert "truth IoU" in text and "0.81" in text


def test_camera_constants_match_bench_job():
    tree = ast.parse(measure.JOB.read_text(encoding="utf-8"))
    got = {
        t.id: ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        for t in node.targets
        if isinstance(t, ast.Name) and t.id.startswith(("FRAME_", "VIEW_ANGLES"))
    }
    assert got == {
        "FRAME_SPAN_PAD": measure.FRAME_SPAN_PAD,
        "FRAME_ORTHO_PAD": measure.FRAME_ORTHO_PAD,
        "FRAME_ASPECT": measure.FRAME_ASPECT,
        "VIEW_ANGLES": measure.VIEW_ANGLES,
    }


def test_box_in_round_one_bounds_projects_to_each_view():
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


def test_score_run_for_a_revision_needs_round_one_frame_and_reuses_it(tmp_path, monkeypatch):
    s, out1, out2, run = revise_scored(tmp_path)
    calls = []
    monkeypatch.setattr(measure, "measure", fake_measure(calls))
    r1_scores = out1 / "scores" / run["id"]
    r = bench_cli.score_run(s, out2, run, "blender")
    assert not calls and not r["delivered"] and r["error"] == f"missing round-1 frame/views at {r1_scores}"
    assert r["r1_id"] == run["id"] and r["r1_cost_usd"] is None

    (out1 / "results.json").write_text(json.dumps({"rows": [{"id": run["id"], "usage": {"cost_usd": 3.0}}]}), encoding="utf-8")
    frame = r1_scores / "stats.json"
    r1_scores.mkdir(parents=True)
    frame.write_text(json.dumps({"bbox_min": [-0.5, -0.5, 0.0], "bbox_max": [0.5, 0.5, 1.0]}), encoding="utf-8")
    r = bench_cli.score_run(s, out2, run, "blender")  # stats there, views not
    assert not calls and not r["delivered"] and "missing round-1" in r["error"]
    for v in measure.REVISE_VIEWS:
        render(r1_scores / f"{v}.png", [((20, 20, 60, 80), (120, 120, 120))])

    r = bench_cli.score_run(s, out2, run, "blender")
    assert calls == [frame] and r["delivered"] and r["r1_cost_usd"] == 3.0
    assert r["preservation"]["mean_mask_iou"] == 1.0 and r["preservation"]["mean_rgb_l1"] == 0.0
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


# --- multi-deliverables, set consistency & variant distinctness -------------


def test_expand_deliverables_globs_lists_and_refuses_escapes(tmp_path):
    run = tmp_path / "run"
    for name in ("deliver/b.glb", "deliver/a.glb", "deliver/notes.txt", "extra/c.glb"):
        (run / name).parent.mkdir(parents=True, exist_ok=True)
        (run / name).write_bytes(b"glTF")
    (tmp_path / "outside.glb").write_bytes(b"glTF")
    root = run.resolve()
    assert measure.expand_deliverables(run, ["deliver/*.glb"]) == [root / "deliver/a.glb", root / "deliver/b.glb"]
    assert measure.expand_deliverables(run, ["extra/c.glb", "deliver/a.glb", "deliver/*.glb", "deliver/missing.glb"]) == [
        root / "deliver/a.glb", root / "deliver/b.glb", root / "extra/c.glb",
    ]
    assert measure.expand_deliverables(run, ["**/*.glb"]) == [
        root / "deliver/a.glb", root / "deliver/b.glb", root / "extra/c.glb",
    ]
    for bad in ("../outside.glb", str(tmp_path / "outside.glb"), "deliver/../../outside.glb"):
        with pytest.raises(ValueError, match="leaves the run folder"):
            measure.expand_deliverables(run, [bad])


def test_set_consistency_palette_distance_and_triangle_density_cv(tmp_path):
    red, red2, blue = views(tmp_path / "r"), views(tmp_path / "r2"), views(tmp_path / "b", (40, 40, 200))
    stats = [{"tris": 100, "height_m": 1.0}, {"tris": 300, "height_m": 3.0}]
    same = measure.set_consistency([red, red2], stats)
    assert same["mean_lab_dist"] == 0.0 and same["tri_density_cv"] == 0.0 and same["items"] == 2
    apart = measure.set_consistency([red, blue], [{"tris": 100, "height_m": 1.0}, {"tris": 300, "height_m": 1.0}])
    assert apart["mean_lab_dist"] > 50  # red and blue are far apart in a* and b*
    assert apart["tri_density_cv"] == 0.5  # densities 100 and 300: std 100 over mean 200
    assert apart["metallic_spread"] is None
    pbr = measure.set_consistency(
        [red, blue],
        [
            {"tris": 1, "height_m": 0.0, "materials_pbr": {"metallic": 0.2, "roughness": 0.5}},
            {"tris": 1, "height_m": 0.0, "materials_pbr": {"metallic": 0.9, "roughness": 0.5}},
        ],
    )
    assert pbr["metallic_spread"] == 0.7 and pbr["roughness_spread"] == 0.0
    lone = measure.set_consistency([red, tmp_path / "nothing"], [stats[0], None])
    assert lone["mean_lab_dist"] is None and lone["tri_density_cv"] is None
    assert measure._lab((255, 255, 255))[0] == pytest.approx(100.0, abs=0.01)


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
    wrong = [
        mask_iou(ma[va][0].tobytes(), mt[vb][1 if flip else 0].tobytes())
        for va, vb, flip in (("front", "back", False), ("side", "side", True), ("back", "front", False))
    ]
    assert sum(wrong) / 3 < 0.85
    assert measure.variant_distinctness([a, turn180], [True, True])["max_pair_iou"] == 1.0
    got = measure.variant_distinctness([a, other], [True, True])
    assert got["distinct_valid"] == 2 and got["kept_indices"] == [0, 1] and got["max_pair_iou"] < 0.85
    got = measure.variant_distinctness([a, same, other], [False, True, True], iou_max=0.85)
    assert (got["total"], got["valid"], got["distinct_valid"], got["kept_indices"]) == (3, 2, 2, [1, 2])
    lone = measure.variant_distinctness([a, other], [True, False])
    assert lone["distinct_valid"] == 1 and lone["max_pair_iou"] is None and lone["mean_distinctness"] is None


def test_score_run_measures_each_item_and_needs_the_count(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(measure, "measure", fake_item_measure(calls))
    s, out, run = multi_run(tmp_path, "set")
    r = bench_cli.score_run(s, out, run, "blender")
    assert calls == ["item_00", "item_01"] and r["delivered"] and r["limits_ok"] and r["error"] is None
    assert [it["path"] for it in r["items"]] == ["deliver/a.glb", "deliver/b.glb"]
    assert [it["score_dir"] for it in r["items"]] == ["item_00", "item_01"]
    assert r["stats"] == {"items": 2, "tris": 52}
    sm = r["set_metrics"]
    assert sm["floor_passed"] and not sm["quality_checked"] and sm["mean_lab_dist"] > 0 and sm["tri_density_cv"] > 0
    bench_cli.score_run(s, out, run, "blender")
    assert len(calls) == 2  # unchanged models are not measured again

    monkeypatch.setattr(measure, "measure", fake_item_measure(calls, tris=(12, 900)))  # over max_tris = 500
    for f in (out / "scores" / run["id"]).glob("item_*/stats.json"):
        f.unlink()
    r = bench_cli.score_run(s, out, run, "blender")
    assert r["delivered"] and not r["limits_ok"] and [it["limits_ok"] for it in r["items"]] == [True, False]
    assert not r["set_metrics"]["floor_passed"]

    s1, out1, run1 = multi_run(tmp_path / "short", "variants", models=("a",))
    r = bench_cli.score_run(s1, out1, run1, "blender")
    assert not r["delivered"] and not r["limits_ok"]
    assert r["error"] == "delivered 1/2 items for ['deliver/*.glb']"
    assert r["stats"] == {"items": 1, "tris": 12}
    assert r["variant_metrics"]["valid"] == 1 and not r["variant_metrics"]["floor_passed"]

    s2, out2, run2 = multi_run(
        tmp_path / "list",
        "variants",
        head='deliverables = ["deliver/a.glb", "deliver/b.glb", "deliver/c.glb"]',
    )
    r = bench_cli.score_run(s2, out2, run2, None)  # no Blender: delivered is counted, nothing measured
    assert r["error"] == "delivered 2/3 items for ['deliver/a.glb', 'deliver/b.glb', 'deliver/c.glb']"
    assert r["stats"] is None and not r["limits_ok"]


def test_apply_quality_floor_after_judging(tmp_path):
    def vrow(q):
        return {
            "judged": {"quality": q} if q is not None else None,
            "variant_metrics": {
                "valid": 3,
                "distinct_valid": 3,
                "kept_indices": [0, 1, 2],
                "floor_passed": True,
                "quality_checked": False,
            },
        }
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


# --- public CC0 suite & generator -------------------------------------------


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
    cp = check_private_mod()
    files = [p for p in PUBLIC.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    assert files and not [prob for p in files for prob in cp.check_file(p.relative_to(REPO).as_posix(), p.read_bytes(), [])]


def test_public_generator_imports_nothing_from_the_foundry():
    tree = ast.parse((PUBLIC / "generate.py").read_text(encoding="utf-8"))
    names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    names += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert names and not [m for m in names if m.split(".")[0] in ("foundry", "bpy", "bmesh", "mathutils")]
    assert {m.split(".")[0] for m in names} <= {"__future__", "argparse", "math", "pathlib", "PIL"}


@pytest.mark.slow
def test_public_generator_is_deterministic_and_matches_the_committed_images(tmp_path):
    pytest.importorskip("PIL")
    for d in ("a", "b"):
        subprocess.run(
            [sys.executable, str(PUBLIC / "generate.py"), "--out", str(tmp_path / d)],
            check=True,
            capture_output=True,
        )
    made = sorted(p.relative_to(tmp_path / "a").as_posix() for p in (tmp_path / "a").rglob("*.png"))
    assert len(made) == len(PUBLIC_CASES) + 4 * len(TRUTH_CASES)
    for rel in made:
        one, two = Image.open(tmp_path / "a" / rel).convert("RGBA"), Image.open(tmp_path / "b" / rel).convert("RGBA")
        assert one.size == two.size and one.tobytes() == two.tobytes(), rel
    for name in PUBLIC_CASES:
        assert (tmp_path / "a" / "cases" / name / "SOURCE.md").read_text(encoding="utf-8") == (
            PUBLIC / "cases" / name / "SOURCE.md"
        ).read_text(encoding="utf-8")
        panel_grey = Image.open(PUBLIC / "cases" / name / "reference.png").convert("RGB").getpixel((20, 20))
        assert _iou(
            _mask(PUBLIC / "cases" / name / "reference.png", panel_grey),
            _mask(tmp_path / "a" / "cases" / name / "reference.png", panel_grey),
        ) >= 0.99, name
    for name in TRUTH_CASES:
        for view in ("front", "threeq", "side", "back"):
            committed = PUBLIC / "cases" / name / "truth" / f"{view}.png"
            im = Image.open(committed)
            assert im.size == (800, 1000) and im.mode == "RGBA"
            x0, y0, x1, y1 = im.getchannel("A").getbbox()  # non-empty, centred on the frame
            assert abs((x0 + x1) / 2 - 400) <= 3 and abs((y0 + y1) / 2 - 500) <= 30, (name, view)
            assert _iou(_mask(committed), _mask(tmp_path / "a" / "cases" / name / "truth" / f"{view}.png")) >= 0.99


# --- bench_job compile & live Blender checks --------------------------------


def test_bench_job_compiles():
    py_compile.compile(str(measure.JOB), doraise=True)


@pytest.mark.blender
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


@pytest.mark.blender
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
