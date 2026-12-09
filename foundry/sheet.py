"""sheet.png: one picture per variant, laid out from the raw renders (contract 2.4).

Row 1: front, side, back, three-quarter, top. Row 2: wireframe, beside the reference
model, and the silhouette at each of the profile's view distances, at the size it has on
screen (actual pixels, then enlarged 4x so it can be read).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

CELL = 300
LABEL_H = 22
BG = (36, 38, 42)
FG = (230, 230, 230)
BAD = (240, 110, 100)
GOOD = (140, 210, 140)

_SAFE_LABEL_MAP = {
    "\u2014": "-",
    "\u2013": "-",
    "\u00d7": "x",
    "\u00b0": " deg",
    "\u2026": "...",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u00a0": " ",
}


def safe_label(text: str) -> str:
    """Normalize common Unicode punctuation and replace remaining non-ASCII chars with '?' for Pillow's bitmap font."""
    return "".join(
        _SAFE_LABEL_MAP[ch] if ch in _SAFE_LABEL_MAP else (ch if ord(ch) <= 127 else "?")
        for ch in str(text)
    )


def screen_pixels(size_m: float, distance: float, fov_deg: float, screen_h: int) -> float:
    """How many pixels `size_m` metres covers on a screen `screen_h` tall, seen from
    `distance` metres with a vertical field of view `fov_deg`."""
    return size_m * screen_h / (2.0 * distance * math.tan(math.radians(fov_deg) / 2.0))


def silhouette_scale(extent_m: float, render_px: int, distance: float, fov_deg: float, screen_h: int) -> float:
    """Factor that shrinks an orthographic render covering `extent_m` metres over
    `render_px` pixels to its on-screen size at that distance."""
    return screen_pixels(extent_m, distance, fov_deg, screen_h) / render_px


def projected_extent(lo, hi, direction, pad: float = 1.15) -> float:
    """Orthographic frame size covering AABB `(lo, hi)` seen along `direction`, matching `job.py::aim()`."""
    dx, dy, dz = float(direction[0]), float(direction[1]), float(direction[2])
    n = math.sqrt(dx * dx + dy * dy + dz * dz)
    if n < 1e-12:
        raise ValueError("direction must be non-zero")
    d = (dx / n, dy / n, dz / n)
    up = (0.0, 1.0, 0.0) if abs(d[2]) > 0.99 else (0.0, 0.0, 1.0)
    rx = d[1] * up[2] - d[2] * up[1]
    ry = d[2] * up[0] - d[0] * up[2]
    rz = d[0] * up[1] - d[1] * up[0]
    rn = math.sqrt(rx * rx + ry * ry + rz * rz)
    right = (rx / rn, ry / rn, rz / rn)
    ux = right[1] * d[2] - right[2] * d[1]
    uy = right[2] * d[0] - right[0] * d[2]
    uz = right[0] * d[1] - right[1] * d[0]
    un = math.sqrt(ux * ux + uy * uy + uz * uz)
    true_up = (ux / un, uy / un, uz / un)
    cx = (float(lo[0]) + float(hi[0])) * 0.5
    cy = (float(lo[1]) + float(hi[1])) * 0.5
    cz = (float(lo[2]) + float(hi[2])) * 0.5
    us = []
    vs = []
    for x in (float(lo[0]), float(hi[0])):
        for y in (float(lo[1]), float(hi[1])):
            for z in (float(lo[2]), float(hi[2])):
                px, py, pz = x - cx, y - cy, z - cz
                us.append(px * right[0] + py * right[1] + pz * right[2])
                vs.append(px * true_up[0] + py * true_up[1] + pz * true_up[2])
    u_span = max(us) - min(us)
    v_span = max(vs) - min(vs)
    return max(u_span, v_span) * float(pad)


def view_extent(
    lo,
    hi,
    vlo,
    vhi,
    direction,
    configured_extent: float | None = None,
    with_ref: bool = False,
) -> float:
    """Orthographic camera extent for one view, expanding auto-framed angled views so corners never clip."""
    base = float(configured_extent) if configured_extent else max(float(hi[i]) - float(lo[i]) for i in range(3)) * 1.15
    if with_ref:
        ref_span = max(
            max(float(vhi[i]) - float(vlo[i]) for i in range(3)) * 1.1,
            projected_extent(vlo, vhi, direction, pad=1.10),
        )
        return max(base, ref_span)
    if configured_extent:
        return base
    return max(base, projected_extent(vlo, vhi, direction, pad=1.15))


def compose(out_dir: Path, report: dict, family: dict, views: dict) -> Path:
    from PIL import Image, ImageDraw

    renders = Path(out_dir) / "renders"
    row1 = ["front", "side", "back", "three_quarter", "top"]
    sil = Image.open(renders / "silhouette.png").convert("L")
    extent = family.get("extent") or _extent_from_stats(report)
    sil_cells = []
    for name, v in views.items():
        f = silhouette_scale(extent, sil.width, v["distance"], v["fov"], v["screen_h"])
        w = max(1, round(sil.width * f))
        on_screen = sil.resize((w, w), Image.Resampling.BOX)
        sil_cells.append((name, v, on_screen))
    cell_px = int(family.get("sheet_cell", CELL))
    width = cell_px * 5
    height = LABEL_H * 2 + (cell_px + LABEL_H) * 2 + 40
    sheet = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(sheet)
    _header(draw, report, family, width)
    y = LABEL_H * 2
    for i, name in enumerate(row1):
        _cell(sheet, draw, renders / f"{name}.png", name.replace("_", " "), i * cell_px, y, cell_px)
    y += cell_px + LABEL_H
    _cell(sheet, draw, renders / "wire.png", "wire", 0, y, cell_px)
    _cell(sheet, draw, renders / "scale.png", "beside reference", cell_px, y, cell_px)
    x = cell_px * 2
    for name, v, on_screen in sil_cells:
        if x >= width:
            break
        tall = _ink_height(on_screen)
        shown, zoom = _fit(on_screen, cell_px)
        draw.text((x + 4, y + 2), safe_label(f"{name} {v['distance']:g} m: {tall} px tall" + (f" (shown x{zoom})" if zoom > 1 else "")), fill=FG)
        cell = Image.new("L", (cell_px, cell_px), 255)
        cell.paste(shown, ((cell_px - shown.width) // 2, (cell_px - shown.height) // 2))
        sheet.paste(cell.convert("RGB"), (x, y + LABEL_H))
        x += cell_px
    path = Path(out_dir) / "sheet.png"
    sheet.save(path, optimize=True)
    return path


def _fit(img, cell_px: int = CELL):
    """The on-screen silhouette for a cell: cropped to its ink, enlarged by a whole factor
    (pixels kept square) when small, shrunk to fit when bigger. Returns (image, zoom)."""
    from PIL import Image

    box = Image.eval(img, lambda v: 255 - v).getbbox()
    if box:
        img = img.crop(box)
    zoom = max(1, min(8, (cell_px - 8) // max(img.width, img.height, 1)))
    if zoom > 1:
        return img.resize((img.width * zoom, img.height * zoom), Image.Resampling.NEAREST), zoom
    if max(img.width, img.height) > cell_px - 8:
        img = img.copy()
        img.thumbnail((cell_px - 8, cell_px - 8), Image.Resampling.BOX)
    return img, 1


def _ink_height(img) -> int:
    from PIL import Image

    box = Image.eval(img, lambda v: 255 - v).getbbox()
    return 0 if not box else box[3] - box[1]


def _extent_from_stats(report: dict) -> float:
    return max(report["stats"]["size"]) * 1.15


def _header(draw, report: dict, family: dict, width: int) -> None:
    st = report["stats"]
    budget = family.get("tri_budget")
    tris = f"{st['tris']} tris" + (f" / {budget}" if budget else "")
    size = " x ".join(f"{v:.2f}" for v in st["size"]) + " m"
    failed = [r["rule"] for r in report["rules"] if not r["ok"]]
    draw.text((8, 4), safe_label(f"{report['name']}   {report['family']}   {tris}   {size}"), fill=FG)
    draw.text((8, 4 + LABEL_H), safe_label("rules: all pass" if not failed else "FAILED: " + ", ".join(failed)), fill=GOOD if not failed else BAD)


def _cell(sheet, draw, path: Path, label: str, x: int, y: int, cell_px: int = CELL) -> None:
    from PIL import Image

    draw.text((x + 4, y + 2), safe_label(label), fill=FG)
    if path.exists():
        img = Image.open(path).convert("RGB").resize((cell_px, cell_px), Image.Resampling.LANCZOS)
        sheet.paste(img, (x, y + LABEL_H))


def compose_round(round_dir: Path, variant_ids: list[str]) -> Path | None:
    """Compact contact sheet (`round_sheet.png`) for every variant in a round:
    ID, pass/fail, tri count, 3/4 view, and silhouette. Skips gracefully if Pillow
    or renders are missing."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None
    round_dir = Path(round_dir)
    if not variant_ids:
        return None
    items = []
    has_renders = False
    for vid in variant_ids:
        vdir = round_dir / vid
        rep_path = vdir / "report.json"
        rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.is_file() else {}
        tq = vdir / "renders" / "three_quarter.png"
        sil = vdir / "renders" / "silhouette.png"
        if tq.is_file() or sil.is_file():
            has_renders = True
        items.append((vid, rep, tq, sil))
    if not has_renders:
        return None
    img_px = 180
    pad = 8
    tile_w = img_px * 2
    tile_h = LABEL_H + img_px
    cols = min(len(items), 4)
    rows = math.ceil(len(items) / cols)
    sheet = Image.new("RGB", (pad + cols * (tile_w + pad), pad + rows * (tile_h + pad)), BG)
    draw = ImageDraw.Draw(sheet)
    for idx, (vid, rep, tq, sil) in enumerate(items):
        col, row = idx % cols, idx // cols
        x = pad + col * (tile_w + pad)
        y = pad + row * (tile_h + pad)
        ok = bool(rep.get("ok"))
        tris = (rep.get("stats") or {}).get("tris", "?")
        status = "PASS" if ok else "FAIL"
        draw.text((x + 4, y + 4), safe_label(f"{vid}  {status}  {tris} tris"), fill=GOOD if ok else BAD)
        if tq.is_file():
            im = Image.open(tq).convert("RGB").resize((img_px, img_px), Image.Resampling.LANCZOS)
            sheet.paste(im, (x, y + LABEL_H))
        if sil.is_file():
            im = Image.open(sil).convert("RGB").resize((img_px, img_px), Image.Resampling.LANCZOS)
            sheet.paste(im, (x + img_px, y + LABEL_H))
    path = round_dir / "round_sheet.png"
    sheet.save(path, optimize=True)
    return path


def compose_mockup(out_dir: Path, title: str, subtitle: str = "", cell_px: int | None = None) -> Path | None:
    """Clean 2x2 full-resolution presentation mockup (`mockup.png`) from `renders/{front,three_quarter,side,back}.png`."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None
    out_dir = Path(out_dir)
    renders = out_dir / "renders"
    panels = [("front", "Front"), ("three_quarter", "Three-Quarter"), ("side", "Side"), ("back", "Back")]
    loaded = []
    max_side = 0
    for key, label in panels:
        p = renders / f"{key}.png"
        if p.is_file():
            im = Image.open(p).convert("RGB")
            max_side = max(max_side, im.width, im.height)
            loaded.append((label, im))
        else:
            loaded.append((label, None))
    if max_side == 0:
        return None
    size = min(1024, cell_px if cell_px is not None else max_side)
    pad = 12
    hdr = 44 if subtitle else 28
    w = pad * 3 + size * 2
    h = hdr + pad * 2 + (LABEL_H + size) * 2
    canvas = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 6), safe_label(title), fill=FG)
    if subtitle:
        draw.text((pad, 24), safe_label(subtitle), fill=(175, 180, 190))
    for idx, (label, im) in enumerate(loaded):
        col, row = idx % 2, idx // 2
        x = pad + col * (size + pad)
        y = hdr + row * (LABEL_H + size + pad)
        draw.text((x + 4, y + 2), safe_label(label), fill=FG)
        if im is not None:
            if im.size != (size, size):
                im = im.resize((size, size), Image.Resampling.LANCZOS)
            canvas.paste(im, (x, y + LABEL_H))
    out_path = out_dir / "mockup.png"
    canvas.save(out_path, optimize=True)
    return out_path


def fit_inside(im, target_size: tuple[int, int], bg: tuple[int, int, int] = BG):
    """Uniformly scale `im` to fit within `target_size` (preserving aspect ratio) and center-paste onto `bg`."""
    from PIL import Image

    tw, th = max(1, int(target_size[0])), max(1, int(target_size[1]))
    src = im.convert("RGB")
    scale = min(tw / max(src.width, 1), th / max(src.height, 1))
    new_w = max(1, min(tw, round(src.width * scale)))
    new_h = max(1, min(th, round(src.height * scale)))
    fitted = src if (new_w, new_h) == src.size else src.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (tw, th), bg)
    canvas.paste(fitted, ((tw - new_w) // 2, (th - new_h) // 2))
    return canvas


def _validate_crop_top(crop_top: int, height: int, name: str = "crop_top") -> int:
    if not isinstance(crop_top, int) or isinstance(crop_top, bool):
        raise ValueError(f"{name}: must be an integer >= 0, got {crop_top!r}")
    if crop_top < 0 or crop_top >= height:
        raise ValueError(f"{name}: must be in [0, {height - 1}], got {crop_top}")
    return crop_top


def compare_image_metrics(
    before_path: Path,
    after_path: Path,
    *,
    crop_top_before: int = 0,
    crop_top_after: int = 0,
) -> dict[str, float]:
    """Compute `rgb_l1` and foreground-silhouette `mask_iou` (`before_path` is the size base)."""
    from PIL import Image, ImageChops, ImageStat

    with Image.open(before_path) as b_raw, Image.open(after_path) as a_raw:
        cb = _validate_crop_top(crop_top_before, b_raw.height, "crop_top_before")
        ca = _validate_crop_top(crop_top_after, a_raw.height, "crop_top_after")

        b_rgba_full = b_raw.convert("RGBA")
        b_rgba = b_rgba_full.crop((0, cb, b_raw.width, b_raw.height)) if cb > 0 else b_rgba_full
        b_has_alpha = ("A" in b_raw.getbands() or "transparency" in b_raw.info) and (
            b_rgba.getchannel("A").getextrema()[0] < 255
        )
        a_rgba_full = a_raw.convert("RGBA")
        a_rgba = a_rgba_full.crop((0, ca, a_raw.width, a_raw.height)) if ca > 0 else a_rgba_full
        a_has_alpha = ("A" in a_raw.getbands() or "transparency" in a_raw.info) and (
            a_rgba.getchannel("A").getextrema()[0] < 255
        )

        b_rgb_full = b_raw.convert("RGB")
        b_rgb = b_rgb_full.crop((0, cb, b_raw.width, b_raw.height)) if cb > 0 else b_rgb_full
        before_corner = b_rgb.getpixel((0, 0))

        a_rgb_full = a_raw.convert("RGB")
        a_cropped = a_rgb_full.crop((0, ca, a_raw.width, a_raw.height)) if ca > 0 else a_rgb_full

        if a_cropped.size != b_rgb.size:
            a_rgb = fit_inside(a_cropped, b_rgb.size, bg=before_corner)
            if a_has_alpha:
                tw, th = b_rgb.size
                scale = min(tw / max(a_cropped.width, 1), th / max(a_cropped.height, 1))
                new_w = max(1, min(tw, round(a_cropped.width * scale)))
                new_h = max(1, min(th, round(a_cropped.height * scale)))
                a_ch = a_rgba.getchannel("A")
                a_ch_fit = a_ch if (new_w, new_h) == a_ch.size else a_ch.resize((new_w, new_h), Image.Resampling.LANCZOS)
                a_alpha_ch = Image.new("L", (tw, th), 0)
                a_alpha_ch.paste(a_ch_fit, ((tw - new_w) // 2, (th - new_h) // 2))
            else:
                a_alpha_ch = None
        else:
            a_rgb = a_cropped
            a_alpha_ch = a_rgba.getchannel("A") if a_has_alpha else None

        n_px = b_rgb.width * b_rgb.height
        diff_im = ImageChops.difference(b_rgb, a_rgb)
        rgb_l1 = round(sum(ImageStat.Stat(diff_im).sum) / (3.0 * 255.0 * n_px), 4) if n_px > 0 else 0.0

        def _fg_mask(rgb_im, alpha_ch, corner):
            if alpha_ch is not None:
                return alpha_ch.point(lambda v: 255 if v > 127 else 0)
            bg = Image.new("RGB", rgb_im.size, corner)
            r, g, b = ImageChops.difference(rgb_im, bg).split()
            max_c = ImageChops.lighter(ImageChops.lighter(r, g), b)
            return max_c.point(lambda v: 255 if v > 15 else 0)

        b_mask = _fg_mask(b_rgb, b_rgba.getchannel("A") if b_has_alpha else None, before_corner)
        a_mask = _fg_mask(a_rgb, a_alpha_ch, a_rgb.getpixel((0, 0)))

        inter = ImageChops.darker(b_mask, a_mask).histogram()[255]
        union = ImageChops.lighter(b_mask, a_mask).histogram()[255]
        mask_iou = 1.0 if union == 0 else round(inter / union, 4)

    return {"rgb_l1": rgb_l1, "mask_iou": mask_iou}


def compose_compare(
    render_path: Path,
    ref_path: Path,
    out_path: Path,
    blend: float = 0.5,
    stack: str = "auto",
    crop_top: int = 0,
) -> Path:
    """Side-by-side or stacked comparison + optional aspect-safe overlay of a render against a reference image."""
    from PIL import Image, ImageDraw

    if stack not in ("auto", "horizontal", "vertical"):
        raise ValueError(f"unknown stack {stack!r}; allowed: auto, horizontal, vertical")

    ren = Image.open(render_path).convert("RGB")
    ct = _validate_crop_top(crop_top, ren.height, "crop_top")
    if ct > 0:
        ren = ren.crop((0, ct, ren.width, ren.height))
    ref = Image.open(ref_path).convert("RGB")
    max_aspect = max(ref.width / max(ref.height, 1), ren.width / max(ren.height, 1))
    layout = "vertical" if (stack == "vertical" or (stack == "auto" and max_aspect >= 1.8)) else "horizontal"
    pad = 10

    if layout == "vertical":
        ref_panel, ren_panel = ref, ren
        panels = [("Reference", ref_panel), ("Render", ren_panel)]
        if 0.0 < blend < 1.0:
            ov = Image.blend(ref_panel, fit_inside(ren_panel, ref_panel.size, bg=BG), float(blend))
            panels.append((f"Overlay ({int(round(blend * 100))}%)", ov))
        canvas_w = max(ref.width, ren.width) + 2 * pad
        total_h = sum(LABEL_H + im.height + pad for _, im in panels)
        canvas = Image.new("RGB", (canvas_w, total_h), BG)
        draw = ImageDraw.Draw(canvas)
        y = 0
        for label, im in panels:
            x = (canvas_w - im.width) // 2
            draw.text((x + 4, y + 2), safe_label(label), fill=FG)
            canvas.paste(im, (x, y + LABEL_H))
            y += LABEL_H + im.height + pad
    else:
        target_h = max(ren.height, ref.height)

        def _fit_h(im: Image.Image) -> Image.Image:
            if im.height == target_h:
                return im
            new_w = max(1, round(im.width * target_h / im.height))
            return im.resize((new_w, target_h), Image.Resampling.LANCZOS)

        ref_panel = _fit_h(ref)
        ren_panel = _fit_h(ren)
        panels = [("Reference", ref_panel), ("Render", ren_panel)]
        if 0.0 < blend < 1.0:
            ov = Image.blend(ref_panel, fit_inside(ren_panel, ref_panel.size, bg=BG), float(blend))
            panels.append((f"Overlay ({int(round(blend * 100))}%)", ov))

        total_w = pad + sum(im.width + pad for _, im in panels)
        canvas = Image.new("RGB", (total_w, LABEL_H + target_h + pad), BG)
        draw = ImageDraw.Draw(canvas)
        x = pad
        for label, im in panels:
            draw.text((x + 4, 2), safe_label(label), fill=FG)
            canvas.paste(im, (x, LABEL_H))
            x += im.width + pad

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)
    return out_path


def compose_lineup(
    renders_dir: Path,
    out_path: Path,
    title: str,
    subtitle: str = "",
    cell_px: int | None = None,
) -> Path:
    """Compose a 2x2 studio lineup sheet from `renders_dir/{front,three_quarter,rear_three_quarter,top_three_quarter}.png`."""
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise RuntimeError("Pillow is required for lineup sheets; install with: pip install pillow") from exc

    rdir = Path(renders_dir)
    panels = [
        ("front", "Front (Relative Scale)"),
        ("three_quarter", "Hero 3/4"),
        ("rear_three_quarter", "Rear 3/4"),
        ("top_three_quarter", "Elevated 3/4"),
    ]
    loaded = []
    max_side = 0
    for key, label in panels:
        p = rdir / f"{key}.png"
        if p.is_file():
            im = Image.open(p).convert("RGB")
            max_side = max(max_side, im.width, im.height)
            loaded.append((label, im))
        else:
            loaded.append((label, None))
    if max_side == 0:
        raise FileNotFoundError(f"no lineup renders found in {rdir}")

    size = min(1024, cell_px if cell_px is not None else max_side)
    pad = 12
    hdr = 44 if subtitle else 28
    w = pad * 3 + size * 2
    h = hdr + pad * 2 + (LABEL_H + size) * 2
    canvas = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 6), safe_label(title), fill=FG)
    if subtitle:
        draw.text((pad, 24), safe_label(subtitle), fill=(175, 180, 190))

    for idx, (label, im) in enumerate(loaded):
        col, row = idx % 2, idx // 2
        x = pad + col * (size + pad)
        y = hdr + row * (LABEL_H + size + pad)
        draw.text((x + 4, y + 2), safe_label(label), fill=FG)
        if im is not None:
            if im.size != (size, size):
                im = im.resize((size, size), Image.Resampling.LANCZOS)
            canvas.paste(im, (x, y + LABEL_H))

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest, optimize=True)
    return dest


def compose_diff(
    pairs: list[tuple[str, Path, Path]],
    out_path: Path,
    blend: float = 0.5,
) -> Path:
    """Compose a multi-row `Before | After [| Overlay]` visual diff sheet with aspect-safe overlays."""
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise RuntimeError("Pillow is required for diff sheets; install with: pip install pillow") from exc

    if not pairs:
        raise ValueError("compose_diff requires at least one image pair")
    b_val = float(blend)
    if not (0.0 <= b_val <= 1.0):
        raise ValueError(f"blend: must be between 0.0 and 1.0, got {blend!r}")

    show_overlay = 0.0 < b_val < 1.0
    pad = 10
    rows_rendered: list[tuple[int, int, list[tuple[str, object]]]] = []

    for view_name, before_path, after_path in pairs:
        b_im = Image.open(before_path).convert("RGB")
        a_im = Image.open(after_path).convert("RGB")
        if a_im.height != b_im.height:
            new_w = max(1, round(a_im.width * b_im.height / max(a_im.height, 1)))
            a_panel = a_im.resize((new_w, b_im.height), Image.Resampling.LANCZOS)
        else:
            a_panel = a_im
        row_panels: list[tuple[str, object]] = [
            (f"{view_name}: Before", b_im),
            (f"{view_name}: After", a_panel),
        ]
        if show_overlay:
            ov = Image.blend(b_im, fit_inside(a_im, b_im.size, bg=BG), b_val)
            row_panels.append((f"{view_name}: Overlay ({int(round(b_val * 100))}%)", ov))
        row_w = pad + sum(im.width + pad for _, im in row_panels)
        rows_rendered.append((row_w, b_im.height, row_panels))

    canvas_w = max(rw for rw, _, _ in rows_rendered)
    canvas_h = pad + sum(LABEL_H + rh + pad for _, rh, _ in rows_rendered)
    canvas = Image.new("RGB", (canvas_w, canvas_h), BG)
    draw = ImageDraw.Draw(canvas)

    y = pad
    for _, rh, row_panels in rows_rendered:
        x = pad
        for label, im in row_panels:
            draw.text((x + 4, y + 2), safe_label(label), fill=FG)
            canvas.paste(im, (x, y + LABEL_H))
            x += im.width + pad
        y += LABEL_H + rh + pad

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest, optimize=True)
    return dest
