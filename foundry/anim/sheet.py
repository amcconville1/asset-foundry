"""Motion contact-sheet composer for baked animation clips."""

from __future__ import annotations

from pathlib import Path

BG = (30, 32, 36)
ROW_BG = (38, 41, 46)
FG = (232, 232, 232)
DIM = (158, 162, 170)
GOOD = (140, 212, 144)
WARN = (238, 184, 92)
LABEL_H = 26
FRAME_BAR_H = 18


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

    max_cols = max(len(c["strip_frames"]) for c in rendered_clips)
    pad = 8
    header_h = 34
    row_h = LABEL_H + cell_px + FRAME_BAR_H + pad
    sheet_w = pad + max_cols * (cell_px + pad)
    sheet_h = header_h + pad + len(rendered_clips) * row_h

    sheet = Image.new("RGB", (sheet_w, sheet_h), BG)
    draw = ImageDraw.Draw(sheet)
    title = f"{report.get('name', 'animations')}   ({len(rendered_clips)} clips, {report.get('fps', 30)} fps)"
    draw.text((pad, 8), title, fill=FG)

    y = header_h
    for clip in rendered_clips:
        frames = clip["strip_frames"]
        row_w = pad + len(frames) * (cell_px + pad)
        strip_img = Image.new("RGB", (row_w, LABEL_H + cell_px + FRAME_BAR_H + pad), ROW_BG)
        sdraw = ImageDraw.Draw(strip_img)

        tag = clip["kind"]
        loop_txt = "loop" if clip.get("loop") else "once"
        dur = clip.get("duration_s", 0.0)
        cf = clip.get("contact_fraction")
        cf_txt = f"  peak@{cf:.2f}" if isinstance(cf, (int, float)) and clip["kind"] == "poses" else ""
        warns = clip.get("reach_warnings") or []
        warn_txt = f"  WARN: {len(warns)} reach" if warns else ""
        header = f"{clip['name']}  [{tag} · {loop_txt} · {dur:.2f}s{cf_txt}]{warn_txt}"
        sdraw.text((pad, 5), header, fill=WARN if warns else GOOD)

        for idx, finfo in enumerate(frames):
            fx = pad + idx * (cell_px + pad)
            fpath = out_dir / finfo["file"]
            if fpath.is_file():
                im = Image.open(fpath).convert("RGB").resize((cell_px, cell_px), Image.Resampling.LANCZOS)
                strip_img.paste(im, (fx, LABEL_H))
            sdraw.text((fx + 4, LABEL_H + cell_px + 2), f"f{finfo['frame']} ({finfo['time_s']:.2f}s)", fill=DIM)

        strip_path = strips_dir / f"{clip['name']}.png"
        strip_img.save(strip_path, optimize=True)
        sheet.paste(strip_img, (0, y))
        y += row_h

    sheet_path = out_dir / "anim_sheet.png"
    sheet.save(sheet_path, optimize=True)
    return sheet_path
