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


def screen_pixels(size_m: float, distance: float, fov_deg: float, screen_h: int) -> float:
    """How many pixels `size_m` metres covers on a screen `screen_h` tall, seen from
    `distance` metres with a vertical field of view `fov_deg`."""
    return size_m * screen_h / (2.0 * distance * math.tan(math.radians(fov_deg) / 2.0))


def silhouette_scale(extent_m: float, render_px: int, distance: float, fov_deg: float, screen_h: int) -> float:
    """Factor that shrinks an orthographic render covering `extent_m` metres over
    `render_px` pixels to its on-screen size at that distance."""
    return screen_pixels(extent_m, distance, fov_deg, screen_h) / render_px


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
        draw.text((x + 4, y + 2), f"{name} {v['distance']:g} m: {tall} px tall" + (f" (shown x{zoom})" if zoom > 1 else ""), fill=FG)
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
    draw.text((8, 4), f"{report['name']}   {report['family']}   {tris}   {size}", fill=FG)
    draw.text((8, 4 + LABEL_H), "rules: all pass" if not failed else "FAILED: " + ", ".join(failed), fill=GOOD if not failed else BAD)


def _cell(sheet, draw, path: Path, label: str, x: int, y: int, cell_px: int = CELL) -> None:
    from PIL import Image

    draw.text((x + 4, y + 2), label, fill=FG)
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
        draw.text((x + 4, y + 4), f"{vid}  {status}  {tris} tris", fill=GOOD if ok else BAD)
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
    draw.text((pad, 6), title, fill=FG)
    if subtitle:
        draw.text((pad, 24), subtitle, fill=(175, 180, 190))
    for idx, (label, im) in enumerate(loaded):
        col, row = idx % 2, idx // 2
        x = pad + col * (size + pad)
        y = hdr + row * (LABEL_H + size + pad)
        draw.text((x + 4, y + 2), label, fill=FG)
        if im is not None:
            if im.size != (size, size):
                im = im.resize((size, size), Image.Resampling.LANCZOS)
            canvas.paste(im, (x, y + LABEL_H))
    out_path = out_dir / "mockup.png"
    canvas.save(out_path, optimize=True)
    return out_path


def compose_compare(render_path: Path, ref_path: Path, out_path: Path, blend: float = 0.5) -> Path:
    """Side-by-side + optional alpha-blended overlay comparing a render against a reference image."""
    from PIL import Image, ImageDraw

    ren = Image.open(render_path).convert("RGB")
    ref = Image.open(ref_path).convert("RGB")
    target_h = max(ren.height, ref.height)

    def _fit_h(im: Image.Image) -> Image.Image:
        if im.height == target_h:
            return im
        new_w = max(1, round(im.width * target_h / im.height))
        return im.resize((new_w, target_h), Image.Resampling.LANCZOS)

    ren_s = _fit_h(ren)
    ref_s = _fit_h(ref)
    panels = [("Reference", ref_s), ("Render", ren_s)]
    if 0.0 < blend < 1.0:
        ren_ov = ren_s.resize(ref_s.size, Image.Resampling.LANCZOS)
        ov = Image.blend(ref_s, ren_ov, float(blend))
        panels.append((f"Overlay ({int(round(blend * 100))}%)", ov))

    pad = 10
    total_w = pad + sum(im.width + pad for _, im in panels)
    canvas = Image.new("RGB", (total_w, LABEL_H + target_h + pad), BG)
    draw = ImageDraw.Draw(canvas)
    x = pad
    for label, im in panels:
        draw.text((x + 4, 2), label, fill=FG)
        canvas.paste(im, (x, LABEL_H))
        x += im.width + pad
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)
    return out_path
