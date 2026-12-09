"""Motion contact-sheet composer for baked animation clips.

Supports single or multi-angle rows (e.g., 3/4 + side), phase-colored right-hand / weapon-tip
arc overlays, and compact QA warning badges per clip.
"""

from __future__ import annotations

from pathlib import Path

from ..sheet import safe_label

BG = (30, 32, 36)
ROW_BG = (38, 41, 46)
FG = (232, 232, 232)
DIM = (158, 162, 170)
GOOD = (140, 212, 144)
WARN = (238, 184, 92)
ARC_WINDUP = (240, 176, 72)
ARC_ACTIVE = (96, 224, 136)
ARC_RECOVER = (96, 168, 245)
LABEL_H = 26
FRAME_BAR_H = 18
SHEET_HEADER_H = 34


def _draw_arc_overlay(im, arc_uv: list[list[float]], contact_frac: float | None = None) -> None:
    """Draw a subtle phase-colored weapon/hand arc trail onto a cell image."""
    from PIL import ImageDraw

    if not arc_uv or len(arc_uv) < 2:
        return
    w, h = im.size
    draw = ImageDraw.Draw(im)
    peak = contact_frac if isinstance(contact_frac, (int, float)) else 0.5
    n = len(arc_uv) - 1
    for i in range(n):
        u0, v0 = arc_uv[i]
        u1, v1 = arc_uv[i + 1]
        if not (0.0 <= u0 <= 1.0 and 0.0 <= v0 <= 1.0 and 0.0 <= u1 <= 1.0 and 0.0 <= v1 <= 1.0):
            continue
        frac = i / max(1, n)
        if frac < max(0.15, peak - 0.14):
            col = ARC_WINDUP
        elif frac <= min(0.92, peak + 0.14):
            col = ARC_ACTIVE
        else:
            col = ARC_RECOVER
        draw.line([(u0 * w, v0 * h), (u1 * w, v1 * h)], fill=col, width=2)


def compose_anim_sheet(out_dir: Path, report: dict, cell_px: int = 240) -> Path | None:
    """Compose `anim_sheet.png` (all clips as horizontal strips) and per-clip `strips/<clip>.png`."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None

    out_dir = Path(out_dir)
    clips = report.get("clips") or []
    rendered_clips = [c for c in clips if c.get("strip_frames")]
    if not rendered_clips:
        return None

    strips_dir = out_dir / "strips"
    strips_dir.mkdir(parents=True, exist_ok=True)

    pad = 8
    header_h = SHEET_HEADER_H
    per_clip_imgs = []
    max_w = 0
    total_h = header_h + pad

    for clip in rendered_clips:
        primary_frames = clip["strip_frames"]
        primary_view = str(primary_frames[0].get("view", "3/4")) if primary_frames else "3/4"
        extra_views: dict[str, list[dict]] = clip.get("extra_views") or {}
        view_rows: list[tuple[str, list[dict]]] = [(primary_view, primary_frames)]
        for vname, vframes in extra_views.items():
            if vframes:
                view_rows.append((vname, vframes))

        max_cols = max(len(fr) for _, fr in view_rows)
        row_w = pad + max_cols * (cell_px + pad)
        row_block_h = cell_px + FRAME_BAR_H
        strip_h = LABEL_H + len(view_rows) * row_block_h + pad
        strip_img = Image.new("RGB", (row_w, strip_h), ROW_BG)
        sdraw = ImageDraw.Draw(strip_img)

        tag = clip["kind"]
        loop_txt = "loop" if clip.get("loop") else "once"
        dur = clip.get("duration_s", 0.0)
        cf = clip.get("contact_fraction")
        cf_txt = f"  peak@{cf:.2f}" if isinstance(cf, (int, float)) and clip["kind"] in ("poses", "swing") else ""
        ev_n = len(clip.get("events") or [])
        ev_txt = f"  {ev_n}ev" if ev_n else ""
        reach_warns = clip.get("reach_warnings") or []
        qa_warns = (clip.get("qa") or {}).get("qa_warnings") or []
        total_warns = len(reach_warns) + len(qa_warns)
        warn_txt = f"  WARN({total_warns})" if total_warns else ""
        header = f"{clip['name']}  [{tag} | {loop_txt} | {dur:.2f}s{cf_txt}{ev_txt}]{warn_txt}"
        sdraw.text((pad, 5), safe_label(header), fill=WARN if total_warns else GOOD)

        arc_by_view = clip.get("arc_uv") or {}
        for r_idx, (vname, frames) in enumerate(view_rows):
            ry = LABEL_H + r_idx * row_block_h
            arc_uv = arc_by_view.get(vname)
            for idx, finfo in enumerate(frames):
                fx = pad + idx * (cell_px + pad)
                fpath = out_dir / finfo["file"]
                if fpath.is_file():
                    im = Image.open(fpath).convert("RGB").resize((cell_px, cell_px), Image.Resampling.LANCZOS)
                    if arc_uv and clip["kind"] in ("poses", "swing"):
                        _draw_arc_overlay(im, arc_uv, cf)
                    strip_img.paste(im, (fx, ry))
                vtag = f"{vname} " if len(view_rows) > 1 else ""
                sdraw.text((fx + 4, ry + cell_px + 2), safe_label(f"{vtag}f{finfo['frame']} ({finfo['time_s']:.2f}s)"), fill=DIM)

        strip_rel = f"strips/{clip['name']}.png"
        strip_path = strips_dir / f"{clip['name']}.png"
        strip_img.save(strip_path, optimize=True)
        clip["strip"] = strip_rel
        per_clip_imgs.append(strip_img)
        max_w = max(max_w, row_w)
        total_h += strip_h + pad

    sheet = Image.new("RGB", (max_w, total_h), BG)
    draw = ImageDraw.Draw(sheet)
    title = f"{report.get('name', 'animations')}   ({len(rendered_clips)} clips, {report.get('fps', 30)} fps)"
    draw.text((pad, 8), safe_label(title), fill=FG)

    y = header_h
    for strip_img in per_clip_imgs:
        sheet.paste(strip_img, (0, y))
        y += strip_img.size[1] + pad

    sheet_path = out_dir / "anim_sheet.png"
    sheet.save(sheet_path, optimize=True)
    return sheet_path
