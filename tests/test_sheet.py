"""Unit tests for projected-bounds camera framing and aspect-safe `foundry compare`."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
from PIL import Image

from _helpers import camera_basis
from foundry import cli, sheet

REPO_ROOT = Path(__file__).resolve().parents[1]
JOB_PY = REPO_ROOT / "foundry" / "blender_side" / "job.py"

TEST_BOXES = [
    ("cube", (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
    ("pillar", (0.0, 0.0, 0.0), (0.3, 0.3, 2.0)),
    ("archway", (0.0, 0.0, 0.0), (2.0, 0.5, 1.0)),
    ("offset_box", (-1.0, 0.25, -0.5), (0.5, 1.75, 1.25)),
]

TEST_DIRS = [
    ("front", [0.0, -1.0, 0.0]),
    ("side", [-1.0, 0.0, 0.0]),
    ("back", [0.0, 1.0, 0.0]),
    ("three_quarter", [-0.55, -0.75, -0.35]),
    ("top", [0.0, 0.0, -1.0]),
    ("three_quarter_neg_y", [0.55, 0.75, -0.35]),
]


def _extract_job_framing_helpers():
    """Extract `projected_extent` and `view_extent` from `job.py` without importing `bpy`."""
    tree = ast.parse(JOB_PY.read_text(encoding="utf-8"), filename=str(JOB_PY))
    wanted = {"projected_extent", "view_extent"}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    assert {n.name for n in nodes} == wanted, f"missing helpers in {JOB_PY}: {wanted - {n.name for n in nodes}}"
    mod = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = {"math": math}
    exec(compile(mod, str(JOB_PY), "exec"), ns)
    return ns["projected_extent"], ns["view_extent"]


@pytest.mark.parametrize(("box_name", "lo", "hi"), TEST_BOXES)
@pytest.mark.parametrize(("dir_name", "direction"), TEST_DIRS)
def test_projected_extent_contains_all_aabb_corners(box_name, lo, hi, dir_name, direction):
    pad = 1.15
    span = sheet.projected_extent(lo, hi, direction, pad=pad)
    right, true_up, _ = camera_basis(direction)
    centre = tuple((lo[i] + hi[i]) * 0.5 for i in range(3))
    limit = span / (2.0 * pad) + 1e-9

    for x in (lo[0], hi[0]):
        for y in (lo[1], hi[1]):
            for z in (lo[2], hi[2]):
                p = (x - centre[0], y - centre[1], z - centre[2])
                u = p[0] * right[0] + p[1] * right[1] + p[2] * right[2]
                v = p[0] * true_up[0] + p[1] * true_up[1] + p[2] * true_up[2]
                assert abs(u) <= limit, f"{box_name}/{dir_name}: corner u={u} exceeds {limit}"
                assert abs(v) <= limit, f"{box_name}/{dir_name}: corner v={v} exceeds {limit}"


def test_projected_extent_cube_three_quarter_and_front_and_zero():
    lo, hi = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    tq = sheet.projected_extent(lo, hi, [-0.55, -0.75, -0.35])
    assert tq == pytest.approx(1.642, abs=0.01)
    assert tq > 1.15

    for _, blo, bhi in TEST_BOXES:
        front = sheet.projected_extent(blo, bhi, [0.0, -1.0, 0.0])
        max_axis = max(bhi[i] - blo[i] for i in range(3))
        assert front <= 1.15 * max_axis + 1e-12

    with pytest.raises(ValueError, match="non-zero"):
        sheet.projected_extent(lo, hi, [0.0, 0.0, 0.0])


def test_view_extent_modes():
    lo, hi = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    base = 1.15

    # Axis-aligned views equal base when extent is auto
    for direction in ([0, -1, 0], [-1, 0, 0], [0, 1, 0], [0, 0, -1]):
        assert sheet.view_extent(lo, hi, lo, hi, direction) == pytest.approx(base)

    # Angled three-quarter view expands beyond base when extent is auto
    tq = sheet.view_extent(lo, hi, lo, hi, [-0.55, -0.75, -0.35])
    assert tq == pytest.approx(sheet.projected_extent(lo, hi, [-0.55, -0.75, -0.35]))
    assert tq > base

    # Fixed configured_extent stays unchanged without with_ref
    assert sheet.view_extent(lo, hi, lo, hi, [-0.55, -0.75, -0.35], configured_extent=2.2) == pytest.approx(2.2)
    assert sheet.view_extent(lo, hi, lo, hi, [-0.55, -0.75, -0.35], configured_extent=1.0) == pytest.approx(1.0)

    # with_ref=True takes max(base, max(vhi-vlo)*1.1, projected_extent(vlo, vhi, pad=1.10))
    vlo, vhi = (0.0, 0.0, 0.0), (2.0, 1.5, 1.8)
    for cfg in (None, 1.5, 5.0):
        expected_base = float(cfg) if cfg else base
        for direction in ([0, -1, 0], [-0.55, -0.75, -0.35]):
            expected_ref = max(
                max(vhi[i] - vlo[i] for i in range(3)) * 1.1,
                sheet.projected_extent(vlo, vhi, direction, pad=1.10),
            )
            got = sheet.view_extent(lo, hi, vlo, vhi, direction, configured_extent=cfg, with_ref=True)
            assert got == pytest.approx(max(expected_base, expected_ref))


def test_job_py_framing_helpers_exact_parity_with_sheet():
    job_projected_extent, job_view_extent = _extract_job_framing_helpers()

    for _, lo, hi in TEST_BOXES:
        vlo = (lo[0] - 0.2, lo[1], lo[2])
        vhi = (hi[0] + 0.8, hi[1] + 0.3, hi[2] + 0.2)
        for _, direction in TEST_DIRS:
            for pad in (1.10, 1.15):
                assert job_projected_extent(lo, hi, direction, pad=pad) == pytest.approx(
                    sheet.projected_extent(lo, hi, direction, pad=pad), rel=0.0, abs=1e-12
                )
            for cfg in (None, 2.5):
                for with_ref in (False, True):
                    assert job_view_extent(
                        lo, hi, vlo, vhi, direction, configured_extent=cfg, with_ref=with_ref
                    ) == pytest.approx(
                        sheet.view_extent(
                            lo, hi, vlo, vhi, direction, configured_extent=cfg, with_ref=with_ref
                        ),
                        rel=0.0,
                        abs=1e-12,
                    )

    with pytest.raises(ValueError, match="non-zero"):
        job_projected_extent((0, 0, 0), (1, 1, 1), [0, 0, 0])


def _assert_rgb_close(actual: tuple[int, int, int], expected: tuple[int, int, int], tol: int = 1):
    for ch in range(3):
        assert abs(actual[ch] - expected[ch]) <= tol, f"channel {ch}: got {actual}, expected {expected}"


def test_compose_compare_wide_ref_auto_vertical_and_aspect_safe_overlay(tmp_path):
    ren_path = tmp_path / "render.png"
    ref_path = tmp_path / "ref.png"
    out_path = tmp_path / "compare.png"

    ref_color = (200, 40, 40)
    ren_color = (255, 255, 255)
    Image.new("RGB", (100, 100), ren_color).save(ren_path)
    Image.new("RGB", (300, 100), ref_color).save(ref_path)

    sheet.compose_compare(ren_path, ref_path, out_path, blend=0.5, stack="auto")
    im = Image.open(out_path)
    pad = 10

    assert im.height > im.width
    assert im.width == 300 + 2 * pad

    # Locate the Overlay panel (bottom panel, 300x100 ending `pad` pixels above bottom)
    ov_y = im.height - pad - 50
    left_margin_px = im.getpixel((pad + 10, ov_y))
    center_px = im.getpixel((pad + 150, ov_y))
    right_margin_px = im.getpixel((pad + 290, ov_y))

    expected_margin = tuple(round((ref_color[i] + sheet.BG[i]) * 0.5) for i in range(3))
    expected_center = tuple(round((ref_color[i] + ren_color[i]) * 0.5) for i in range(3))
    _assert_rgb_close(left_margin_px, expected_margin, tol=1)
    _assert_rgb_close(right_margin_px, expected_margin, tol=1)
    _assert_rgb_close(center_px, expected_center, tol=1)


def test_compose_compare_strip_vs_square_does_not_upscale(tmp_path):
    ren_path = tmp_path / "render.png"
    ref_path = tmp_path / "strip.png"
    out_path = tmp_path / "compare.png"

    Image.new("RGB", (512, 512), (90, 140, 210)).save(ren_path)
    Image.new("RGB", (1500, 300), (210, 140, 90)).save(ref_path)

    sheet.compose_compare(ren_path, ref_path, out_path, blend=0.5, stack="auto")
    im = Image.open(out_path)
    assert im.width <= 1540
    assert im.height <= 1250


def test_compose_compare_auto_horizontal_overrides_blend_and_invalid_stack(tmp_path, capsys):
    sq_ren = tmp_path / "sq_ren.png"
    sq_ref = tmp_path / "sq_ref.png"
    wide_ref = tmp_path / "wide_ref.png"
    Image.new("RGB", (100, 100), (200, 200, 200)).save(sq_ren)
    Image.new("RGB", (100, 100), (80, 120, 160)).save(sq_ref)
    Image.new("RGB", (300, 100), (160, 80, 80)).save(wide_ref)

    # Square vs square with stack="auto" -> horizontal
    out_h = tmp_path / "cmp_h.png"
    sheet.compose_compare(sq_ren, sq_ref, out_h, blend=0.5, stack="auto")
    im_h = Image.open(out_h)
    assert im_h.width > im_h.height

    # blend=0.0 omits overlay panel
    out_no_ov = tmp_path / "cmp_no_ov.png"
    sheet.compose_compare(sq_ren, sq_ref, out_no_ov, blend=0.0, stack="auto")
    im_no_ov = Image.open(out_no_ov)
    assert im_no_ov.width < im_h.width
    assert im_no_ov.height == im_h.height

    # Explicit stack="horizontal" overrides auto on wide ref
    out_force_h = tmp_path / "cmp_force_h.png"
    sheet.compose_compare(sq_ren, wide_ref, out_force_h, blend=0.5, stack="horizontal")
    im_force_h = Image.open(out_force_h)
    assert im_force_h.width > im_force_h.height

    # Explicit stack="vertical" overrides auto on square ref
    out_force_v = tmp_path / "cmp_force_v.png"
    sheet.compose_compare(sq_ren, sq_ref, out_force_v, blend=0.5, stack="vertical")
    im_force_v = Image.open(out_force_v)
    assert im_force_v.height > im_force_v.width

    # Invalid stack raises ValueError and CLI exits 1 with allowed list
    with pytest.raises(ValueError, match="auto, horizontal, vertical"):
        sheet.compose_compare(sq_ren, sq_ref, tmp_path / "bad.png", stack="grid")

    rc = cli.main(["compare", str(sq_ren), str(sq_ref), "--out", str(tmp_path / "bad.png"), "--stack", "grid"])
    assert rc == 1
    out_txt = capsys.readouterr().out
    assert "grid" in out_txt
    for allowed in ("auto", "horizontal", "vertical"):
        assert allowed in out_txt

    # CLI forwards --stack vertical / horizontal cleanly
    cli_v = tmp_path / "cli_v.png"
    assert cli.main(["compare", str(sq_ren), str(sq_ref), "--out", str(cli_v), "--stack", "vertical"]) == 0
    im_cli_v = Image.open(cli_v)
    assert im_cli_v.height > im_cli_v.width

    cli_h = tmp_path / "cli_h.png"
    assert cli.main(["compare", str(sq_ren), str(wide_ref), "--out", str(cli_h), "--stack", "horizontal"]) == 0
    im_cli_h = Image.open(cli_h)
    assert im_cli_h.width > im_cli_h.height


def test_safe_label_normalizes_punctuation_and_forces_ascii():
    assert sheet.safe_label("Keep Set — 2×3 45° ‘ok’ … Ω") == "Keep Set - 2x3 45 deg 'ok' ... ?"
    for sample in (
        "plain ASCII 123",
        "en–dash “quoted”\u00a0space",
        "日本語 café ☕ — 90° × 2…",
    ):
        cleaned = sheet.safe_label(sample)
        assert cleaned.isascii(), f"non-ASCII output for {sample!r}: {cleaned!r}"
    assert sheet.safe_label("en–dash “quoted”\u00a0space") == 'en-dash "quoted" space'


def test_all_sheet_composers_draw_strictly_ascii_labels(tmp_path, monkeypatch):
    pil_draw = pytest.importorskip("PIL.ImageDraw")
    pil_img = pytest.importorskip("PIL.Image")
    from foundry.anim import sheet as anim_sheet

    non_ascii = "Lantern — 2×3 45°"
    recorded: list[str] = []
    orig_text = pil_draw.ImageDraw.text

    def spy_text(self, xy, text, *args, **kwargs):
        recorded.append(str(text))
        return orig_text(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(pil_draw.ImageDraw, "text", spy_text)

    # 1. sheet.compose (_header, _cell, silhouette labels)
    c_dir = tmp_path / "build"
    (c_dir / "renders").mkdir(parents=True)
    for name in ("front", "side", "back", "three_quarter", "top", "wire", "scale", "silhouette"):
        pil_img.new("RGB", (64, 64), (120, 120, 120)).save(c_dir / "renders" / f"{name}.png")
    report = {
        "name": non_ascii,
        "family": "prop — test",
        "stats": {"tris": 42, "size": [0.3, 0.3, 0.5]},
        "rules": [{"rule": "check — 1", "ok": False}],
    }
    sheet.compose(c_dir, report, {"tri_budget": 500, "sheet_cell": 120}, {"near — 3m": {"distance": 3.0, "fov": 60.0, "screen_h": 1080}})

    # 2. sheet.compose_round
    r_dir = tmp_path / "round"
    v_dir = r_dir / non_ascii
    (v_dir / "renders").mkdir(parents=True)
    (v_dir / "report.json").write_text('{"ok": true, "stats": {"tris": 12}}', encoding="utf-8")
    pil_img.new("RGB", (64, 64), (100, 100, 100)).save(v_dir / "renders" / "three_quarter.png")
    pil_img.new("RGB", (64, 64), (255, 255, 255)).save(v_dir / "renders" / "silhouette.png")
    sheet.compose_round(r_dir, [non_ascii])

    # 3. sheet.compose_mockup
    sheet.compose_mockup(c_dir, title=non_ascii, subtitle="Sub — 90°", cell_px=64)

    # 4. sheet.compose_compare (both horizontal and vertical)
    ren_p = c_dir / "renders" / "front.png"
    ref_p = c_dir / "renders" / "back.png"
    sheet.compose_compare(ren_p, ref_p, tmp_path / "cmp_h.png", stack="horizontal")
    sheet.compose_compare(ren_p, ref_p, tmp_path / "cmp_v.png", stack="vertical")

    # 5. sheet.compose_lineup
    l_dir = tmp_path / "lineup_renders"
    l_dir.mkdir()
    for name in ("front", "three_quarter", "rear_three_quarter", "top_three_quarter"):
        pil_img.new("RGB", (64, 64), (90, 110, 130)).save(l_dir / f"{name}.png")
    sheet.compose_lineup(l_dir, tmp_path / "lineup.png", title=non_ascii, subtitle="Set — 2×3", cell_px=64)

    # 6. sheet.compose_diff
    sheet.compose_diff([(non_ascii, ren_p, ref_p)], tmp_path / "diff.png", blend=0.5)

    # 7. anim_sheet.compose_anim_sheet
    a_dir = tmp_path / "anim"
    (a_dir / "frames").mkdir(parents=True)
    pil_img.new("RGB", (64, 64), (80, 90, 100)).save(a_dir / "frames" / "f0.png")
    anim_report = {
        "name": non_ascii,
        "fps": 30,
        "clips": [
            {
                "name": non_ascii,
                "kind": "cycle",
                "loop": True,
                "duration_s": 1.0,
                "strip_frames": [{"view": "3/4 — hero", "frame": 0, "time_s": 0.0, "file": "frames/f0.png"}],
                "extra_views": {
                    "side — 90°": [{"view": "side — 90°", "frame": 0, "time_s": 0.0, "file": "frames/f0.png"}]
                },
            }
        ],
    }
    anim_sheet.compose_anim_sheet(a_dir, anim_report, cell_px=64)

    assert len(recorded) >= 20
    assert all(txt.isascii() for txt in recorded), [t for t in recorded if not t.isascii()]
    assert any("Lantern - 2x3 45 deg" in txt for txt in recorded)


def test_anim_strip_path_compare_image_metrics_crop_top_and_cli(tmp_path, capsys):
    pytest.importorskip("PIL")
    import json
    from PIL import Image, ImageDraw
    from foundry import lineup
    from foundry.anim import sheet as anim_sheet

    assert anim_sheet.SHEET_HEADER_H == 34

    # 1. Build a real anim sheet with non-uniform foreground shapes inside frames
    a_dir = tmp_path / "anim_out"
    (a_dir / "renders").mkdir(parents=True)
    for idx, x0 in enumerate((18, 36)):
        im = Image.new("RGB", (64, 64), (38, 41, 46))
        ImageDraw.Draw(im).rectangle([x0, 12, x0 + 18, 56], fill=(220, 180, 90))
        im.save(a_dir / "renders" / f"Walk_f0{idx}.png")

    anim_report = {
        "name": "walk_pack",
        "fps": 30,
        "clips": [
            {
                "name": "Walk",
                "kind": "cycle",
                "loop": True,
                "duration_s": 0.8,
                "strip_frames": [
                    {"view": "3/4", "frame": 0, "time_s": 0.0, "file": "renders/Walk_f00.png"},
                    {"view": "3/4", "frame": 12, "time_s": 0.4, "file": "renders/Walk_f01.png"},
                ],
            }
        ],
    }
    sheet_p = anim_sheet.compose_anim_sheet(a_dir, anim_report, cell_px=64)
    assert sheet_p is not None and sheet_p.is_file()
    assert anim_report["clips"][0]["strip"] == "strips/Walk.png"

    strip_p = a_dir / "strips" / "Walk.png"
    assert strip_p.is_file()
    strip_im = Image.open(strip_p)
    sheet_im = Image.open(sheet_p)
    # anim_sheet.png includes SHEET_HEADER_H + top/bottom padding compared to the single strip
    assert sheet_im.height == strip_im.height + anim_sheet.SHEET_HEADER_H + 16

    # 2. SHEET_HEADER_H-padded render vs strip ref: uncropped IoU < 1.0, cropped recovers exact match
    padded_render = tmp_path / "padded_render.png"
    padded = Image.new("RGB", (strip_im.width, strip_im.height + anim_sheet.SHEET_HEADER_H), (30, 32, 36))
    ImageDraw.Draw(padded).rectangle([8, 6, 120, 24], fill=(230, 230, 230))
    padded.paste(strip_im, (0, anim_sheet.SHEET_HEADER_H))
    padded.save(padded_render)

    uncropped = sheet.compare_image_metrics(strip_p, padded_render)
    assert uncropped["mask_iou"] < 1.0

    cropped = sheet.compare_image_metrics(strip_p, padded_render, crop_top_after=anim_sheet.SHEET_HEADER_H)
    assert cropped["mask_iou"] == 1.0
    assert cropped["rgb_l1"] == 0.0
    cropped_before = sheet.compare_image_metrics(padded_render, strip_p, crop_top_before=anim_sheet.SHEET_HEADER_H)
    assert cropped_before["mask_iou"] == 1.0
    assert cropped_before["rgb_l1"] == 0.0

    # 3. compose_compare with stack="vertical" and crop_top=SHEET_HEADER_H yields exact 3*(LABEL_H+ref.height+10)
    cmp_out = tmp_path / "cmp_v.png"
    sheet.compose_compare(padded_render, strip_p, cmp_out, blend=0.5, stack="vertical", crop_top=anim_sheet.SHEET_HEADER_H)
    cmp_im = Image.open(cmp_out)
    assert cmp_im.height == 3 * (sheet.LABEL_H + strip_im.height + 10)

    # Invalid crop_top values raise ValueError on both compose_compare and compare_image_metrics
    for bad in (-1, True, padded.height, padded.height + 10):
        with pytest.raises(ValueError, match="crop_top"):
            sheet.compose_compare(padded_render, strip_p, tmp_path / "bad.png", crop_top=bad)
        with pytest.raises(ValueError, match="crop_top"):
            sheet.compare_image_metrics(strip_p, padded_render, crop_top_after=bad)

    # 4. Regression check: lineup._compare_image_pair == sheet.compare_image_metrics on opaque & alpha PNGs
    op_a = tmp_path / "op_a.png"
    op_b = tmp_path / "op_b.png"
    im_a = Image.new("RGB", (80, 60), (40, 40, 40))
    ImageDraw.Draw(im_a).rectangle([15, 10, 50, 45], fill=(200, 120, 60))
    im_a.save(op_a)
    im_b = Image.new("RGB", (60, 60), (40, 40, 40))
    ImageDraw.Draw(im_b).rectangle([10, 10, 45, 45], fill=(180, 120, 80))
    im_b.save(op_b)
    assert lineup._compare_image_pair(op_a, op_b) == sheet.compare_image_metrics(op_a, op_b)

    al_a = tmp_path / "al_a.png"
    al_b = tmp_path / "al_b.png"
    rgba_a = Image.new("RGBA", (80, 60), (0, 0, 0, 0))
    ImageDraw.Draw(rgba_a).rectangle([15, 10, 50, 45], fill=(200, 120, 60, 255))
    rgba_a.save(al_a)
    rgba_b = Image.new("RGBA", (60, 60), (0, 0, 0, 0))
    ImageDraw.Draw(rgba_b).rectangle([10, 10, 45, 45], fill=(100, 160, 220, 255))
    rgba_b.save(al_b)
    assert lineup._compare_image_pair(al_a, al_b) == sheet.compare_image_metrics(al_a, al_b)

    # 5. foundry compare CLI text & --json output + --crop-top
    cli_out = tmp_path / "cli_cmp.png"
    rc = cli.main([
        "compare", str(padded_render), str(strip_p),
        "--out", str(cli_out), "--crop-top", str(anim_sheet.SHEET_HEADER_H),
    ])
    assert rc == 0
    txt = capsys.readouterr().out
    assert "wrote comparison:" in txt
    assert "mask_iou=1.0000" in txt
    assert "rgb_l1=0.0000" in txt

    rc_json = cli.main([
        "compare", str(padded_render), str(strip_p),
        "--out", str(cli_out), "--crop-top", str(anim_sheet.SHEET_HEADER_H), "--json",
    ])
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert set(payload.keys()) == {"out", "mask_iou", "rgb_l1"}
    assert payload["out"] == str(cli_out)
    assert payload["mask_iou"] == 1.0
    assert payload["rgb_l1"] == 0.0


def test_screen_pixels_matches_the_pinhole_formula():
    # 2.65 m at 30 m, 70 degree vertical fov, 1080 p
    assert sheet.screen_pixels(2.65, 30, 70, 1080) == pytest.approx(2.65 * 1080 / (60 * math.tan(math.radians(35))))


def test_silhouette_scale_halves_with_twice_the_distance():
    a = sheet.silhouette_scale(3.0, 512, 8, 70, 1080)
    b = sheet.silhouette_scale(3.0, 512, 16, 70, 1080)
    assert a == pytest.approx(2 * b)


def test_compose_round_creates_sheet_and_skips_when_pillow_missing(tmp_path, block_pil):
    import json

    rdir = tmp_path / "round-1"
    for vid, ok, tris in (("r1-A", True, 120), ("r1-B", False, 650)):
        vdir = rdir / vid
        (vdir / "renders").mkdir(parents=True)
        (vdir / "report.json").write_text(json.dumps({"ok": ok, "stats": {"tris": tris}}), encoding="utf-8")
        Image.new("RGB", (64, 64), (100, 120, 140)).save(vdir / "renders" / "three_quarter.png")
        Image.new("RGB", (64, 64), (255, 255, 255)).save(vdir / "renders" / "silhouette.png")
    out = sheet.compose_round(rdir, ["r1-A", "r1-B"])
    assert out is not None and out.is_file()
    with Image.open(out) as im:
        assert im.width > 0 and im.height > 0

    # No renders -> returns None cleanly
    empty = tmp_path / "round-2"
    (empty / "r2-A").mkdir(parents=True)
    assert sheet.compose_round(empty, ["r2-A"]) is None

    # Pillow unavailable -> returns None gracefully
    with block_pil():
        assert sheet.compose_round(rdir, ["r1-A"]) is None


def test_compose_mockup_2x2_full_resolution(tmp_path):
    renders = tmp_path / "renders"
    renders.mkdir()
    for name, color in (
        ("front", (180, 60, 60)),
        ("three_quarter", (60, 180, 60)),
        ("side", (60, 60, 180)),
        ("back", (180, 180, 60)),
    ):
        Image.new("RGB", (512, 512), color).save(renders / f"{name}.png")

    out = sheet.compose_mockup(tmp_path, "Test Asset", "1200 tris | 1.85 m")
    assert out is not None and out.is_file() and out.name == "mockup.png"
    im = Image.open(out)
    # 2x2 of 512px panels + header/padding -> > 1024px wide and tall
    assert im.width >= 1024 and im.height >= 1024


def test_compose_compare_and_cli(tmp_path):
    ren = tmp_path / "render.png"
    ref = tmp_path / "ref.png"
    out = tmp_path / "compare.png"
    Image.new("RGB", (400, 500), (80, 120, 200)).save(ren)
    Image.new("RGB", (600, 500), (200, 120, 80)).save(ref)

    rc = cli.main(["compare", str(ren), str(ref), "--out", str(out), "--blend", "0.5"])
    assert rc == 0
    assert out.is_file()
    im = Image.open(out)
    # 3 panels side-by-side (ref, render, blend) -> width > 1200
    assert im.width > 1200 and im.height >= 500
