//! Native PNG contact-sheet compositors using `image` + embedded `font8x8`, matching
//! `foundry/sheet.py`, `foundry/rig/humanoid.py`, `foundry/rig/from_concept.py`,
//! `foundry/anim/sheet.py`, and `foundry/bench/judge.py`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use image::imageops::{self, FilterType};
use image::{GrayImage, Luma, Rgb, RgbImage, Rgba, RgbaImage};
use serde_json::Value;
use thiserror::Error;

use crate::font8x8;
use crate::profile::{Family, ViewConfig};

pub const CELL: u32 = 300;
pub const LABEL_H: u32 = 22;
pub const BG: [u8; 3] = [36, 38, 42];
pub const FG: [u8; 3] = [230, 230, 230];
pub const BAD: [u8; 3] = [240, 110, 100];
pub const GOOD: [u8; 3] = [140, 210, 140];

const ANIM_BG: [u8; 3] = [30, 32, 36];
const ANIM_ROW_BG: [u8; 3] = [38, 41, 46];
const ANIM_FG: [u8; 3] = [232, 232, 232];
const ANIM_DIM: [u8; 3] = [158, 162, 170];
const ANIM_GOOD: [u8; 3] = [140, 212, 144];
const ANIM_WARN: [u8; 3] = [238, 184, 92];
const ARC_WINDUP: [u8; 3] = [240, 176, 72];
const ARC_ACTIVE: [u8; 3] = [96, 224, 136];
const ARC_RECOVER: [u8; 3] = [96, 168, 245];
const ANIM_LABEL_H: u32 = 26;
const FRAME_BAR_H: u32 = 18;

#[derive(Debug, Error)]
pub enum SheetError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("image error for {path}: {source}")]
    Image {
        path: PathBuf,
        #[source]
        source: image::ImageError,
    },
    #[error("invalid sheet input: {0}")]
    Invalid(String),
}

/// How many pixels `size_m` metres covers on a screen `screen_h` tall, seen from
/// `distance` metres with a vertical field of view `fov_deg`.
pub fn screen_pixels(size_m: f64, distance: f64, fov_deg: f64, screen_h: u32) -> f64 {
    size_m * (screen_h as f64) / (2.0 * distance * (fov_deg.to_radians() / 2.0).tan())
}

/// Factor that shrinks an orthographic render covering `extent_m` metres over
/// `render_px` pixels to its on-screen size at that distance.
pub fn silhouette_scale(
    extent_m: f64,
    render_px: u32,
    distance: f64,
    fov_deg: f64,
    screen_h: u32,
) -> f64 {
    screen_pixels(extent_m, distance, fov_deg, screen_h) / (render_px as f64)
}

/// 1. Main per-variant contact sheet (`sheet.png`).
pub fn compose_sheet(
    out_dir: &Path,
    report: &Value,
    family: &Family,
    views: &BTreeMap<String, ViewConfig>,
) -> Result<PathBuf, SheetError> {
    let renders = out_dir.join("renders");
    let sil_path = renders.join("silhouette.png");
    let sil = open_luma(&sil_path)?;
    let extent = family.extent.unwrap_or_else(|| extent_from_stats(report));

    let mut sil_cells = Vec::new();
    for (name, v) in views {
        let f = silhouette_scale(extent, sil.width(), v.distance, v.fov, v.screen_h);
        let w = ((sil.width() as f64) * f).round().max(1.0) as u32;
        let on_screen = resize_luma_box(&sil, w, w);
        sil_cells.push((name.as_str(), v, on_screen));
    }

    let cell_px = family.sheet_cell;
    let width = cell_px * 5;
    let height = LABEL_H * 2 + (cell_px + LABEL_H) * 2 + 40;
    let mut sheet = RgbImage::from_pixel(width, height, Rgb(BG));
    draw_sheet_header(&mut sheet, report, family);

    let row1 = ["front", "side", "back", "three_quarter", "top"];
    let mut y = LABEL_H * 2;
    for (i, name) in row1.iter().enumerate() {
        let label = name.replace('_', " ");
        draw_cell(
            &mut sheet,
            &renders.join(format!("{name}.png")),
            &label,
            (i as u32) * cell_px,
            y,
            cell_px,
        )?;
    }

    y += cell_px + LABEL_H;
    draw_cell(&mut sheet, &renders.join("wire.png"), "wire", 0, y, cell_px)?;
    draw_cell(
        &mut sheet,
        &renders.join("scale.png"),
        "beside reference",
        cell_px,
        y,
        cell_px,
    )?;

    let mut x = cell_px * 2;
    for (name, v, on_screen) in sil_cells {
        if x >= width {
            break;
        }
        let tall = ink_height(&on_screen);
        let (shown, zoom) = fit_silhouette(&on_screen, cell_px);
        let zoom_suffix = if zoom > 1 {
            format!(" (shown x{zoom})")
        } else {
            String::new()
        };
        let dist_str = fmt_g(v.distance);
        let label = format!("{name} {dist_str} m: {tall} px tall{zoom_suffix}");
        font8x8::draw_text_rgb(&mut sheet, x as i32 + 4, y as i32 + 4, &label, FG);

        let mut cell = GrayImage::from_pixel(cell_px, cell_px, Luma([255]));
        let ox = ((cell_px as i64) - (shown.width() as i64)) / 2;
        let oy = ((cell_px as i64) - (shown.height() as i64)) / 2;
        paste_luma(&mut cell, &shown, ox, oy);
        let cell_rgb = luma_to_rgb(&cell);
        paste_rgb(&mut sheet, &cell_rgb, x as i64, (y + LABEL_H) as i64);
        x += cell_px;
    }

    let path = out_dir.join("sheet.png");
    save_rgb(&sheet, &path)?;
    Ok(path)
}

/// 2. Compact contact sheet (`round_sheet.png`) for every variant in a round.
pub fn compose_round_sheet(
    round_dir: &Path,
    variant_ids: &[String],
) -> Result<Option<PathBuf>, SheetError> {
    if variant_ids.is_empty() {
        return Ok(None);
    }

    let mut items = Vec::with_capacity(variant_ids.len());
    let mut has_renders = false;
    for vid in variant_ids {
        let vdir = round_dir.join(vid);
        let rep_path = vdir.join("report.json");
        let rep: Value = if rep_path.is_file() {
            let txt = fs::read_to_string(&rep_path).map_err(|source| SheetError::Io {
                path: rep_path.clone(),
                source,
            })?;
            serde_json::from_str(&txt).unwrap_or(Value::Null)
        } else {
            Value::Null
        };
        let tq = vdir.join("renders").join("three_quarter.png");
        let sil = vdir.join("renders").join("silhouette.png");
        if tq.is_file() || sil.is_file() {
            has_renders = true;
        }
        items.push((vid.as_str(), rep, tq, sil));
    }
    if !has_renders {
        return Ok(None);
    }

    let img_px = 180u32;
    let pad = 8u32;
    let tile_w = img_px * 2;
    let tile_h = LABEL_H + img_px;
    let cols = items.len().min(4) as u32;
    let rows = (items.len() as u32).div_ceil(cols);
    let width = pad + cols * (tile_w + pad);
    let height = pad + rows * (tile_h + pad);

    let mut sheet = RgbImage::from_pixel(width, height, Rgb(BG));
    for (idx, (vid, rep, tq, sil)) in items.iter().enumerate() {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let x = pad + col * (tile_w + pad);
        let y = pad + row * (tile_h + pad);
        let ok = rep.get("ok").and_then(Value::as_bool).unwrap_or(false);
        let tris_str = rep
            .get("stats")
            .and_then(|s| s.get("tris"))
            .and_then(Value::as_u64)
            .map(|n| n.to_string())
            .unwrap_or_else(|| "?".to_string());
        let status = if ok { "PASS" } else { "FAIL" };
        let color = if ok { GOOD } else { BAD };
        font8x8::draw_text_rgb(
            &mut sheet,
            x as i32 + 4,
            y as i32 + 6,
            &format!("{vid}  {status}  {tris_str} tris"),
            color,
        );
        if tq.is_file() {
            let im = open_rgb(tq)?;
            let resized = imageops::resize(&im, img_px, img_px, FilterType::Lanczos3);
            paste_rgb(&mut sheet, &resized, x as i64, (y + LABEL_H) as i64);
        }
        if sil.is_file() {
            let im = open_rgb(sil)?;
            let resized = imageops::resize(&im, img_px, img_px, FilterType::Lanczos3);
            paste_rgb(
                &mut sheet,
                &resized,
                (x + img_px) as i64,
                (y + LABEL_H) as i64,
            );
        }
    }

    let path = round_dir.join("round_sheet.png");
    save_rgb(&sheet, &path)?;
    Ok(Some(path))
}

/// 3. Clean 2x2 full-resolution presentation mockup (`mockup.png`).
pub fn compose_mockup(
    out_dir: &Path,
    title: &str,
    subtitle: &str,
    cell_px: Option<u32>,
) -> Result<Option<PathBuf>, SheetError> {
    let renders = out_dir.join("renders");
    let panels = [
        ("front", "Front"),
        ("three_quarter", "Three-Quarter"),
        ("side", "Side"),
        ("back", "Back"),
    ];
    let mut loaded: Vec<(&str, Option<RgbImage>)> = Vec::with_capacity(4);
    let mut max_side = 0u32;
    for (key, label) in panels {
        let p = renders.join(format!("{key}.png"));
        if p.is_file() {
            let im = open_rgb(&p)?;
            max_side = max_side.max(im.width()).max(im.height());
            loaded.push((label, Some(im)));
        } else {
            loaded.push((label, None));
        }
    }
    if max_side == 0 {
        return Ok(None);
    }

    let size = cell_px.unwrap_or(max_side).min(1024);
    let pad = 12u32;
    let hdr = if subtitle.is_empty() { 28u32 } else { 44u32 };
    let w = pad * 3 + size * 2;
    let h = hdr + pad * 2 + (LABEL_H + size) * 2;

    let mut canvas = RgbImage::from_pixel(w, h, Rgb(BG));
    font8x8::draw_text_rgb(&mut canvas, pad as i32, 6, title, FG);
    if !subtitle.is_empty() {
        font8x8::draw_text_rgb(&mut canvas, pad as i32, 24, subtitle, [175, 180, 190]);
    }

    for (idx, (label, maybe_im)) in loaded.into_iter().enumerate() {
        let col = (idx as u32) % 2;
        let row = (idx as u32) / 2;
        let x = pad + col * (size + pad);
        let y = hdr + row * (LABEL_H + size + pad);
        font8x8::draw_text_rgb(&mut canvas, x as i32 + 4, y as i32 + 4, label, FG);
        if let Some(im) = maybe_im {
            let panel = if im.width() == size && im.height() == size {
                im
            } else {
                imageops::resize(&im, size, size, FilterType::Lanczos3)
            };
            paste_rgb(&mut canvas, &panel, x as i64, (y + LABEL_H) as i64);
        }
    }

    let out_path = out_dir.join("mockup.png");
    save_rgb(&canvas, &out_path)?;
    Ok(Some(out_path))
}

/// 4. Side-by-side + optional alpha-blended overlay comparing a render against a reference image.
pub fn compose_compare(
    render_path: &Path,
    ref_path: &Path,
    out_path: &Path,
    blend: f64,
) -> Result<PathBuf, SheetError> {
    let ren = open_rgb(render_path)?;
    let ref_im = open_rgb(ref_path)?;
    let target_h = ren.height().max(ref_im.height());

    let fit_h = |im: RgbImage| -> RgbImage {
        if im.height() == target_h {
            im
        } else {
            let new_w = ((im.width() as f64) * (target_h as f64) / (im.height() as f64))
                .round()
                .max(1.0) as u32;
            imageops::resize(&im, new_w, target_h, FilterType::Lanczos3)
        }
    };

    let ren_s = fit_h(ren);
    let ref_s = fit_h(ref_im);
    let mut panels: Vec<(String, RgbImage)> = vec![
        ("Reference".to_string(), ref_s.clone()),
        ("Render".to_string(), ren_s.clone()),
    ];
    if blend > 0.0 && blend < 1.0 {
        let ren_ov = if ren_s.dimensions() == ref_s.dimensions() {
            ren_s
        } else {
            imageops::resize(&ren_s, ref_s.width(), ref_s.height(), FilterType::Lanczos3)
        };
        let ov = blend_rgb(&ref_s, &ren_ov, blend);
        let pct = (blend * 100.0).round() as i64;
        panels.push((format!("Overlay ({pct}%)"), ov));
    }

    let pad = 10u32;
    let total_w = pad + panels.iter().map(|(_, im)| im.width() + pad).sum::<u32>();
    let mut canvas = RgbImage::from_pixel(total_w, LABEL_H + target_h + pad, Rgb(BG));
    let mut x = pad;
    for (label, im) in panels {
        font8x8::draw_text_rgb(&mut canvas, x as i32 + 4, 4, &label, FG);
        paste_rgb(&mut canvas, &im, x as i64, LABEL_H as i64);
        x += im.width() + pad;
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| SheetError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    save_rgb(&canvas, out_path)?;
    Ok(out_path.to_path_buf())
}

/// 5. 4-panel rig turnaround (`turnaround.png`).
pub fn compose_turnaround(
    out_dir: &Path,
    title: &str,
    subtitle: &str,
) -> Result<Option<PathBuf>, SheetError> {
    let views = [
        ("Front", out_dir.join("renders").join("front.png")),
        (
            "3/4 Front",
            out_dir.join("renders").join("three_quarter.png"),
        ),
        ("Side", out_dir.join("renders").join("side.png")),
        ("Back", out_dir.join("renders").join("back.png")),
    ];
    let mut loaded = Vec::new();
    for (label, p) in views {
        if p.is_file() {
            loaded.push((label, open_rgb(&p)?));
        }
    }
    if loaded.is_empty() {
        return Ok(None);
    }

    let (w, h) = loaded[0].1.dimensions();
    let header_h = 54u32;
    let label_h = 26u32;
    let pad = 10u32;
    let sheet_w = pad + (loaded.len() as u32) * (w + pad);
    let sheet_h = header_h + h + label_h + pad;

    let mut sheet = RgbImage::from_pixel(sheet_w, sheet_h, Rgb([24, 28, 36]));
    font8x8::draw_text_rgb(&mut sheet, pad as i32 + 4, 8, title, [238, 242, 248]);
    font8x8::draw_text_rgb(&mut sheet, pad as i32 + 4, 30, subtitle, [156, 170, 192]);
    for (i, (label, im)) in loaded.iter().enumerate() {
        let x = pad + (i as u32) * (w + pad);
        paste_rgb(&mut sheet, im, x as i64, header_h as i64);
        font8x8::draw_text_rgb(
            &mut sheet,
            x as i32 + 6,
            (header_h + h + 6) as i32,
            label,
            [205, 214, 226],
        );
    }

    let out_path = out_dir.join("turnaround.png");
    save_rgb(&sheet, &out_path)?;
    Ok(Some(out_path))
}

/// 6. 3x2 ROM skinning stress-test poses (`rom_sheet.png`).
pub fn compose_rom_sheet(
    out_dir: &Path,
    title: &str,
    subtitle: &str,
) -> Result<Option<PathBuf>, SheetError> {
    let poses = [
        ("T-Pose", "rom_t_pose.png"),
        ("Overhead Reach", "rom_overhead_reach.png"),
        ("Deep Squat", "rom_deep_squat.png"),
        ("90° Torso Twist", "rom_torso_twist.png"),
        ("Wrist Roll", "rom_wrist_roll.png"),
        ("Forward Lunge", "rom_forward_lunge.png"),
    ];
    let mut loaded = Vec::new();
    for (label, fname) in poses {
        let p = out_dir.join("renders").join(fname);
        if p.is_file() {
            loaded.push((label, open_rgb(&p)?));
        }
    }
    if loaded.is_empty() {
        return Ok(None);
    }

    let (w, h) = loaded[0].1.dimensions();
    let cols = 3u32;
    let rows = (loaded.len() as u32).div_ceil(cols);
    let header_h = 54u32;
    let label_h = 24u32;
    let pad = 10u32;
    let sheet_w = pad + cols * (w + pad);
    let sheet_h = header_h + rows * (h + label_h + pad) + pad;

    let mut sheet = RgbImage::from_pixel(sheet_w, sheet_h, Rgb([24, 28, 36]));
    font8x8::draw_text_rgb(
        &mut sheet,
        pad as i32 + 4,
        8,
        &format!("{title} — ROM Skinning Stress Test"),
        [238, 242, 248],
    );
    font8x8::draw_text_rgb(&mut sheet, pad as i32 + 4, 30, subtitle, [156, 170, 192]);

    for (i, (label, im)) in loaded.iter().enumerate() {
        let r = (i as u32) / cols;
        let c = (i as u32) % cols;
        let x = pad + c * (w + pad);
        let y = header_h + r * (h + label_h + pad);
        paste_rgb(&mut sheet, im, x as i64, y as i64);
        font8x8::draw_text_rgb(
            &mut sheet,
            x as i32 + 6,
            (y + h + 5) as i32,
            label,
            [205, 214, 226],
        );
    }

    let out_path = out_dir.join("rom_sheet.png");
    save_rgb(&sheet, &out_path)?;
    Ok(Some(out_path))
}

/// 7. Optional 2D Concept + 4 3D tiles at 420x420 (`turnaround.png`).
pub fn compose_concept_turnaround(
    out_dir: &Path,
    title: &str,
    subtitle: &str,
    concept_image: Option<&Path>,
) -> Result<Option<PathBuf>, SheetError> {
    let mut panels: Vec<(&str, RgbImage)> = Vec::new();
    if let Some(cp) = concept_image
        && cp.is_file()
    {
        panels.push(("2D Concept", open_rgb(cp)?));
    }
    for (label, fname) in [
        ("3D Front", "front.png"),
        ("3D 3/4", "three_quarter.png"),
        ("3D Side", "side.png"),
        ("3D Back", "back.png"),
    ] {
        let p = out_dir.join("renders").join(fname);
        if p.is_file() {
            panels.push((label, open_rgb(&p)?));
        }
    }
    if panels.is_empty() {
        return Ok(None);
    }

    let w = 420u32;
    let h = 420u32;
    let pad = 10u32;
    let header_h = 54u32;
    let label_h = 26u32;
    let sheet_w = pad + (panels.len() as u32) * (w + pad);
    let sheet_h = header_h + h + label_h + pad;

    let mut sheet = RgbImage::from_pixel(sheet_w, sheet_h, Rgb([20, 24, 31]));
    font8x8::draw_text_rgb(&mut sheet, pad as i32 + 4, 8, title, [240, 244, 250]);
    font8x8::draw_text_rgb(&mut sheet, pad as i32 + 4, 30, subtitle, [154, 170, 192]);

    for (i, (label, im)) in panels.iter().enumerate() {
        let x = pad + (i as u32) * (w + pad);
        let mut tile = RgbImage::from_pixel(w, h, Rgb([38, 44, 54]));
        let thumb = thumbnail_rgb(im, w, h);
        let ox = ((w as i64) - (thumb.width() as i64)) / 2;
        let oy = ((h as i64) - (thumb.height() as i64)) / 2;
        paste_rgb(&mut tile, &thumb, ox, oy);
        paste_rgb(&mut sheet, &tile, x as i64, header_h as i64);
        font8x8::draw_text_rgb(
            &mut sheet,
            x as i32 + 6,
            (header_h + h + 6) as i32,
            label,
            [212, 220, 232],
        );
    }

    let out_path = out_dir.join("turnaround.png");
    save_rgb(&sheet, &out_path)?;
    Ok(Some(out_path))
}

/// 8. Motion contact-sheet composer (`anim_sheet.png` + `strips/<clip>.png`).
pub fn compose_anim_sheet(
    out_dir: &Path,
    report: &Value,
    cell_px: u32,
) -> Result<Option<PathBuf>, SheetError> {
    let Some(clips) = report.get("clips").and_then(Value::as_array) else {
        return Ok(None);
    };
    let rendered_clips: Vec<&Value> = clips
        .iter()
        .filter(|c| {
            c.get("strip_frames")
                .and_then(Value::as_array)
                .is_some_and(|a| !a.is_empty())
        })
        .collect();
    if rendered_clips.is_empty() {
        return Ok(None);
    }

    let strips_dir = out_dir.join("strips");
    fs::create_dir_all(&strips_dir).map_err(|source| SheetError::Io {
        path: strips_dir.clone(),
        source,
    })?;

    let pad = 8u32;
    let header_h = 34u32;
    let mut per_clip_imgs = Vec::with_capacity(rendered_clips.len());
    let mut max_w = 0u32;
    let mut total_h = header_h + pad;

    for clip in rendered_clips {
        let primary_frames = clip["strip_frames"].as_array().expect("filtered");
        let primary_view = primary_frames
            .first()
            .and_then(|f| f.get("view"))
            .and_then(Value::as_str)
            .unwrap_or("3/4")
            .to_string();

        let mut view_rows: Vec<(String, Vec<&Value>)> =
            vec![(primary_view, primary_frames.iter().collect())];
        if let Some(extra) = clip.get("extra_views").and_then(Value::as_object) {
            for (vname, vframes) in extra {
                if let Some(arr) = vframes.as_array()
                    && !arr.is_empty()
                {
                    view_rows.push((vname.clone(), arr.iter().collect()));
                }
            }
        }

        let max_cols = view_rows.iter().map(|(_, fr)| fr.len()).max().unwrap_or(0) as u32;
        let row_w = pad + max_cols * (cell_px + pad);
        let row_block_h = cell_px + FRAME_BAR_H;
        let strip_h = ANIM_LABEL_H + (view_rows.len() as u32) * row_block_h + pad;
        let mut strip_img = RgbImage::from_pixel(row_w, strip_h, Rgb(ANIM_ROW_BG));

        let clip_name = clip.get("name").and_then(Value::as_str).unwrap_or("clip");
        let kind = clip.get("kind").and_then(Value::as_str).unwrap_or("");
        let is_loop = clip.get("loop").and_then(Value::as_bool).unwrap_or(false);
        let loop_txt = if is_loop { "loop" } else { "once" };
        let dur = clip
            .get("duration_s")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let cf = clip.get("contact_fraction").and_then(Value::as_f64);
        let cf_txt = match cf {
            Some(v) if matches!(kind, "poses" | "swing") => format!("  peak@{v:.2}"),
            _ => String::new(),
        };
        let ev_n = clip
            .get("events")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        let ev_txt = if ev_n > 0 {
            format!("  {ev_n}ev")
        } else {
            String::new()
        };
        let reach_warns = clip
            .get("reach_warnings")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        let qa_warns = clip
            .get("qa")
            .and_then(|q| q.get("qa_warnings"))
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        let total_warns = reach_warns + qa_warns;
        let warn_txt = if total_warns > 0 {
            format!("  WARN({total_warns})")
        } else {
            String::new()
        };
        let header =
            format!("{clip_name}  [{kind} · {loop_txt} · {dur:.2}s{cf_txt}{ev_txt}]{warn_txt}");
        font8x8::draw_text_rgb(
            &mut strip_img,
            pad as i32,
            6,
            &header,
            if total_warns > 0 {
                ANIM_WARN
            } else {
                ANIM_GOOD
            },
        );

        let arc_by_view = clip.get("arc_uv").and_then(Value::as_object);
        let multi_view = view_rows.len() > 1;
        for (r_idx, (vname, frames)) in view_rows.iter().enumerate() {
            let ry = ANIM_LABEL_H + (r_idx as u32) * row_block_h;
            let arc_uv = arc_by_view
                .and_then(|m| m.get(vname))
                .and_then(parse_arc_uv);
            for (idx, finfo) in frames.iter().enumerate() {
                let fx = pad + (idx as u32) * (cell_px + pad);
                if let Some(file_rel) = finfo.get("file").and_then(Value::as_str) {
                    let fpath = out_dir.join(file_rel);
                    if fpath.is_file() {
                        let im = open_rgb(&fpath)?;
                        let mut cell =
                            imageops::resize(&im, cell_px, cell_px, FilterType::Lanczos3);
                        if let Some(arc) = &arc_uv
                            && matches!(kind, "poses" | "swing")
                        {
                            draw_arc_overlay(&mut cell, arc, cf);
                        }
                        paste_rgb(&mut strip_img, &cell, fx as i64, ry as i64);
                    }
                }
                let frame_no = finfo.get("frame").and_then(Value::as_i64).unwrap_or(0);
                let time_s = finfo.get("time_s").and_then(Value::as_f64).unwrap_or(0.0);
                let vtag = if multi_view {
                    format!("{vname} ")
                } else {
                    String::new()
                };
                let flabel = format!("{vtag}f{frame_no} ({time_s:.2}s)");
                font8x8::draw_text_rgb(
                    &mut strip_img,
                    fx as i32 + 4,
                    (ry + cell_px + 4) as i32,
                    &flabel,
                    ANIM_DIM,
                );
            }
        }

        let strip_path = strips_dir.join(format!("{clip_name}.png"));
        save_rgb(&strip_img, &strip_path)?;
        max_w = max_w.max(row_w);
        total_h += strip_h + pad;
        per_clip_imgs.push(strip_img);
    }

    let mut sheet = RgbImage::from_pixel(max_w.max(1), total_h.max(1), Rgb(ANIM_BG));
    let name = report
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("animations");
    let fps = report.get("fps").and_then(Value::as_u64).unwrap_or(30);
    let title = format!("{name}   ({} clips, {fps} fps)", per_clip_imgs.len());
    font8x8::draw_text_rgb(&mut sheet, pad as i32, 8, &title, ANIM_FG);

    let mut y = header_h;
    for strip_img in per_clip_imgs {
        paste_rgb(&mut sheet, &strip_img, 0, y as i64);
        y += strip_img.height() + pad;
    }

    let sheet_path = out_dir.join("anim_sheet.png");
    save_rgb(&sheet, &sheet_path)?;
    Ok(Some(sheet_path))
}

/// 9a. Single-row candidate strip for blind judging (`compose_bench_strip`).
pub fn compose_bench_strip(
    label: &str,
    views: &[PathBuf],
    out: &Path,
    cell_h: u32,
) -> Result<PathBuf, SheetError> {
    compose_bench_strip_rows(label, &[views.to_vec()], out, cell_h)
}

/// 9b. Multi-row candidate strip for blind judging (alpha-composited onto `(214, 216, 220)`).
pub fn compose_bench_strip_rows(
    label: &str,
    rows: &[Vec<PathBuf>],
    out: &Path,
    cell_h: u32,
) -> Result<PathBuf, SheetError> {
    if rows.is_empty() || rows.iter().all(Vec::is_empty) {
        return Err(SheetError::Invalid(
            "compose_bench_strip_rows requires at least one view".to_string(),
        ));
    }

    let mut rendered_rows: Vec<Vec<RgbImage>> = Vec::with_capacity(rows.len());
    for row in rows {
        let mut cells = Vec::with_capacity(row.len());
        for path in row {
            let im = open_rgba(path)?;
            let composited = composite_over_rgb(&im, [214, 216, 220]);
            let new_w = ((im.width() as f64) * (cell_h as f64) / (im.height().max(1) as f64))
                .round()
                .max(1.0) as u32;
            let resized = imageops::resize(&composited, new_w, cell_h, FilterType::Lanczos3);
            cells.push(resized);
        }
        rendered_rows.push(cells);
    }

    let pad = 10u32;
    let tag = 30u32;
    let max_w = rendered_rows
        .iter()
        .map(|r| pad + r.iter().map(|c| c.width() + pad).sum::<u32>())
        .max()
        .unwrap_or(pad);
    let total_h = tag + (rendered_rows.len() as u32) * (cell_h + pad);

    let mut sheet = RgbImage::from_pixel(max_w, total_h, Rgb([245, 245, 247]));
    font8x8::draw_text_rgb(&mut sheet, pad as i32, 10, label, [20, 20, 24]);

    let mut y = tag;
    for cells in rendered_rows {
        let mut x = pad;
        for cell in cells {
            paste_rgb(&mut sheet, &cell, x as i64, y as i64);
            x += cell.width() + pad;
        }
        y += cell_h + pad;
    }

    if let Some(parent) = out.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| SheetError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    save_rgb(&sheet, out)?;
    Ok(out.to_path_buf())
}

/// 10. Vertical stack of reference + candidate strips (`compose_bench_board`).
pub fn compose_bench_board(images: &[PathBuf], out: &Path) -> Result<PathBuf, SheetError> {
    if images.is_empty() {
        return Err(SheetError::Invalid(
            "compose_bench_board requires at least one image".to_string(),
        ));
    }
    let mut ims = Vec::with_capacity(images.len());
    for p in images {
        ims.push(open_rgb(p)?);
    }
    let max_w = ims.iter().map(RgbImage::width).max().unwrap_or(1);
    let total_h = ims.iter().map(RgbImage::height).sum::<u32>();
    let mut sheet = RgbImage::from_pixel(max_w, total_h, Rgb([245, 245, 247]));
    let mut y = 0i64;
    for im in ims {
        paste_rgb(&mut sheet, &im, 0, y);
        y += im.height() as i64;
    }
    if let Some(parent) = out.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| SheetError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    save_rgb(&sheet, out)?;
    Ok(out.to_path_buf())
}

// --- Internal helpers -----------------------------------------------------

fn open_rgb(path: &Path) -> Result<RgbImage, SheetError> {
    image::open(path)
        .map(|im| im.to_rgb8())
        .map_err(|source| SheetError::Image {
            path: path.to_path_buf(),
            source,
        })
}

fn open_rgba(path: &Path) -> Result<RgbaImage, SheetError> {
    image::open(path)
        .map(|im| im.to_rgba8())
        .map_err(|source| SheetError::Image {
            path: path.to_path_buf(),
            source,
        })
}

fn open_luma(path: &Path) -> Result<GrayImage, SheetError> {
    image::open(path)
        .map(|im| im.to_luma8())
        .map_err(|source| SheetError::Image {
            path: path.to_path_buf(),
            source,
        })
}

fn save_rgb(img: &RgbImage, path: &Path) -> Result<(), SheetError> {
    img.save(path).map_err(|source| SheetError::Image {
        path: path.to_path_buf(),
        source,
    })
}

fn extent_from_stats(report: &Value) -> f64 {
    let max_dim = report
        .get("stats")
        .and_then(|s| s.get("size"))
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_f64).fold(0.0_f64, f64::max))
        .unwrap_or(1.0);
    max_dim * 1.15
}

fn draw_sheet_header(sheet: &mut RgbImage, report: &Value, family: &Family) {
    let name = report.get("name").and_then(Value::as_str).unwrap_or("?");
    let fam_name = report.get("family").and_then(Value::as_str).unwrap_or("?");
    let st = report.get("stats");
    let tris = st
        .and_then(|s| s.get("tris"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let budget_str = family
        .tri_budget
        .map(|b| format!(" / {b}"))
        .unwrap_or_default();
    let size_vals: Vec<String> = st
        .and_then(|s| s.get("size"))
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_f64)
                .map(|v| format!("{v:.2}"))
                .collect()
        })
        .unwrap_or_default();
    let size_str = format!("{} m", size_vals.join(" x "));

    let line1 = format!("{name}   {fam_name}   {tris} tris{budget_str}   {size_str}");
    font8x8::draw_text_rgb(sheet, 8, 6, &line1, FG);

    let failed: Vec<&str> = report
        .get("rules")
        .and_then(Value::as_array)
        .map(|rules| {
            rules
                .iter()
                .filter(|r| !r.get("ok").and_then(Value::as_bool).unwrap_or(true))
                .filter_map(|r| r.get("rule").and_then(Value::as_str))
                .collect()
        })
        .unwrap_or_default();

    if failed.is_empty() {
        font8x8::draw_text_rgb(sheet, 8, 6 + LABEL_H as i32, "rules: all pass", GOOD);
    } else {
        let msg = format!("FAILED: {}", failed.join(", "));
        font8x8::draw_text_rgb(sheet, 8, 6 + LABEL_H as i32, &msg, BAD);
    }
}

fn draw_cell(
    sheet: &mut RgbImage,
    path: &Path,
    label: &str,
    x: u32,
    y: u32,
    cell_px: u32,
) -> Result<(), SheetError> {
    font8x8::draw_text_rgb(sheet, x as i32 + 4, y as i32 + 4, label, FG);
    if path.is_file() {
        let im = open_rgb(path)?;
        let resized = imageops::resize(&im, cell_px, cell_px, FilterType::Lanczos3);
        paste_rgb(sheet, &resized, x as i64, (y + LABEL_H) as i64);
    }
    Ok(())
}

/// Area-averaging box filter downsample (or triangle/nearest if upsampling) for grayscale silhouette.
fn resize_luma_box(src: &GrayImage, dst_w: u32, dst_h: u32) -> GrayImage {
    let dst_w = dst_w.max(1);
    let dst_h = dst_h.max(1);
    let (sw, sh) = src.dimensions();
    if sw == dst_w && sh == dst_h {
        return src.clone();
    }
    if dst_w >= sw || dst_h >= sh {
        return imageops::resize(src, dst_w, dst_h, FilterType::Triangle);
    }
    let mut dst = GrayImage::new(dst_w, dst_h);
    let scale_x = (sw as f64) / (dst_w as f64);
    let scale_y = (sh as f64) / (dst_h as f64);
    for dy in 0..dst_h {
        let y0 = (dy as f64) * scale_y;
        let y1 = ((dy + 1) as f64) * scale_y;
        let iy0 = (y0.floor() as u32).min(sh - 1);
        let iy1 = (y1.ceil() as u32).min(sh);
        for dx in 0..dst_w {
            let x0 = (dx as f64) * scale_x;
            let x1 = ((dx + 1) as f64) * scale_x;
            let ix0 = (x0.floor() as u32).min(sw - 1);
            let ix1 = (x1.ceil() as u32).min(sw);
            let mut sum = 0.0f64;
            let mut wsum = 0.0f64;
            for sy in iy0..iy1 {
                let wy = ((sy as f64 + 1.0).min(y1) - (sy as f64).max(y0)).max(0.0);
                for sx in ix0..ix1 {
                    let wx = ((sx as f64 + 1.0).min(x1) - (sx as f64).max(x0)).max(0.0);
                    let w = wx * wy;
                    sum += (src.get_pixel(sx, sy).0[0] as f64) * w;
                    wsum += w;
                }
            }
            let v = if wsum > 0.0 {
                (sum / wsum).round().clamp(0.0, 255.0) as u8
            } else {
                255
            };
            dst.put_pixel(dx, dy, Luma([v]));
        }
    }
    dst
}

fn ink_bbox(img: &GrayImage) -> Option<(u32, u32, u32, u32)> {
    let (w, h) = img.dimensions();
    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut found = false;
    for y in 0..h {
        for x in 0..w {
            if img.get_pixel(x, y).0[0] < 255 {
                found = true;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x + 1);
                max_y = max_y.max(y + 1);
            }
        }
    }
    if found {
        Some((min_x, min_y, max_x, max_y))
    } else {
        None
    }
}

fn ink_height(img: &GrayImage) -> u32 {
    match ink_bbox(img) {
        Some((_, y0, _, y1)) => y1 - y0,
        None => 0,
    }
}

fn fit_silhouette(img: &GrayImage, cell_px: u32) -> (GrayImage, u32) {
    let cropped = match ink_bbox(img) {
        Some((x0, y0, x1, y1)) => imageops::crop_imm(img, x0, y0, x1 - x0, y1 - y0).to_image(),
        None => img.clone(),
    };
    let max_dim = cropped.width().max(cropped.height()).max(1);
    let avail = cell_px.saturating_sub(8);
    let zoom = (avail / max_dim).clamp(1, 8);
    if zoom > 1 {
        let enlarged = imageops::resize(
            &cropped,
            cropped.width() * zoom,
            cropped.height() * zoom,
            FilterType::Nearest,
        );
        return (enlarged, zoom);
    }
    if cropped.width().max(cropped.height()) > avail && avail > 0 {
        let scale = (avail as f64) / (max_dim as f64);
        let nw = ((cropped.width() as f64) * scale).round().max(1.0) as u32;
        let nh = ((cropped.height() as f64) * scale).round().max(1.0) as u32;
        return (resize_luma_box(&cropped, nw, nh), 1);
    }
    (cropped, 1)
}

fn luma_to_rgb(img: &GrayImage) -> RgbImage {
    let (w, h) = img.dimensions();
    let mut out = RgbImage::new(w, h);
    for (dst, src) in out.pixels_mut().zip(img.pixels()) {
        let v = src.0[0];
        *dst = Rgb([v, v, v]);
    }
    out
}

fn paste_rgb(dst: &mut RgbImage, src: &RgbImage, x: i64, y: i64) {
    let dw = dst.width() as i64;
    let dh = dst.height() as i64;
    for sy in 0..src.height() {
        let dy = y + (sy as i64);
        if dy < 0 || dy >= dh {
            continue;
        }
        for sx in 0..src.width() {
            let dx = x + (sx as i64);
            if dx < 0 || dx >= dw {
                continue;
            }
            dst.put_pixel(dx as u32, dy as u32, *src.get_pixel(sx, sy));
        }
    }
}

fn paste_luma(dst: &mut GrayImage, src: &GrayImage, x: i64, y: i64) {
    let dw = dst.width() as i64;
    let dh = dst.height() as i64;
    for sy in 0..src.height() {
        let dy = y + (sy as i64);
        if dy < 0 || dy >= dh {
            continue;
        }
        for sx in 0..src.width() {
            let dx = x + (sx as i64);
            if dx < 0 || dx >= dw {
                continue;
            }
            dst.put_pixel(dx as u32, dy as u32, *src.get_pixel(sx, sy));
        }
    }
}

fn composite_over_rgb(fg: &RgbaImage, bg: [u8; 3]) -> RgbImage {
    let (w, h) = fg.dimensions();
    let mut out = RgbImage::new(w, h);
    for (dst, src) in out.pixels_mut().zip(fg.pixels()) {
        let Rgba([r, g, b, a]) = *src;
        let alpha = (a as f64) / 255.0;
        let inv = 1.0 - alpha;
        dst.0 = [
            ((r as f64) * alpha + (bg[0] as f64) * inv)
                .round()
                .clamp(0.0, 255.0) as u8,
            ((g as f64) * alpha + (bg[1] as f64) * inv)
                .round()
                .clamp(0.0, 255.0) as u8,
            ((b as f64) * alpha + (bg[2] as f64) * inv)
                .round()
                .clamp(0.0, 255.0) as u8,
        ];
    }
    out
}

fn blend_rgb(a: &RgbImage, b: &RgbImage, t: f64) -> RgbImage {
    let (w, h) = a.dimensions();
    let mut out = RgbImage::new(w, h);
    let inv = 1.0 - t;
    for (dst, (pa, pb)) in out.pixels_mut().zip(a.pixels().zip(b.pixels())) {
        dst.0 = [
            ((pa.0[0] as f64) * inv + (pb.0[0] as f64) * t)
                .round()
                .clamp(0.0, 255.0) as u8,
            ((pa.0[1] as f64) * inv + (pb.0[1] as f64) * t)
                .round()
                .clamp(0.0, 255.0) as u8,
            ((pa.0[2] as f64) * inv + (pb.0[2] as f64) * t)
                .round()
                .clamp(0.0, 255.0) as u8,
        ];
    }
    out
}

fn thumbnail_rgb(im: &RgbImage, max_w: u32, max_h: u32) -> RgbImage {
    let (w, h) = im.dimensions();
    if w <= max_w && h <= max_h {
        return im.clone();
    }
    let scale = ((max_w as f64) / (w as f64)).min((max_h as f64) / (h as f64));
    let nw = ((w as f64) * scale).round().max(1.0) as u32;
    let nh = ((h as f64) * scale).round().max(1.0) as u32;
    imageops::resize(im, nw, nh, FilterType::Lanczos3)
}

fn parse_arc_uv(val: &Value) -> Option<Vec<[f64; 2]>> {
    let arr = val.as_array()?;
    let mut pts = Vec::with_capacity(arr.len());
    for item in arr {
        let pair = item.as_array()?;
        if pair.len() != 2 {
            return None;
        }
        pts.push([pair[0].as_f64()?, pair[1].as_f64()?]);
    }
    Some(pts)
}

fn draw_arc_overlay(im: &mut RgbImage, arc_uv: &[[f64; 2]], contact_frac: Option<f64>) {
    if arc_uv.len() < 2 {
        return;
    }
    let w = im.width() as f64;
    let h = im.height() as f64;
    let peak = contact_frac.unwrap_or(0.5);
    let n = arc_uv.len() - 1;
    for i in 0..n {
        let [u0, v0] = arc_uv[i];
        let [u1, v1] = arc_uv[i + 1];
        if !((0.0..=1.0).contains(&u0)
            && (0.0..=1.0).contains(&v0)
            && (0.0..=1.0).contains(&u1)
            && (0.0..=1.0).contains(&v1))
        {
            continue;
        }
        let frac = (i as f64) / (n.max(1) as f64);
        let col = if frac < 0.15_f64.max(peak - 0.14) {
            ARC_WINDUP
        } else if frac <= 0.92_f64.min(peak + 0.14) {
            ARC_ACTIVE
        } else {
            ARC_RECOVER
        };
        draw_thick_line(im, u0 * w, v0 * h, u1 * w, v1 * h, col);
    }
}

fn draw_thick_line(im: &mut RgbImage, x0: f64, y0: f64, x1: f64, y1: f64, color: [u8; 3]) {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let steps = dx.abs().max(dy.abs()).ceil().max(1.0) as i32;
    let w = im.width() as i32;
    let h = im.height() as i32;
    let px = Rgb(color);
    for s in 0..=steps {
        let t = (s as f64) / (steps as f64);
        let cx = (x0 + dx * t).round() as i32;
        let cy = (y0 + dy * t).round() as i32;
        // 2px line width
        for oy in 0..=1 {
            for ox in 0..=1 {
                let px_x = cx + ox;
                let px_y = cy + oy;
                if px_x >= 0 && px_x < w && px_y >= 0 && px_y < h {
                    im.put_pixel(px_x as u32, px_y as u32, px);
                }
            }
        }
    }
}

fn fmt_g(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::Profile;
    use serde_json::json;

    fn write_png(path: &Path, w: u32, h: u32, color: [u8; 3]) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        RgbImage::from_pixel(w, h, Rgb(color)).save(path).unwrap();
    }

    fn write_rgba_png(path: &Path, w: u32, h: u32, color: [u8; 4]) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        RgbaImage::from_pixel(w, h, Rgba(color)).save(path).unwrap();
    }

    fn read_png_dims(path: &Path) -> (u32, u32) {
        let bytes = fs::read(path).unwrap();
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
        image::open(path).unwrap().to_rgb8().dimensions()
    }

    #[test]
    fn screen_pixels_and_silhouette_scale_math() {
        let sp = screen_pixels(2.65, 30.0, 70.0, 1080);
        let expected = 2.65 * 1080.0 / (60.0 * 35.0_f64.to_radians().tan());
        assert!((sp - expected).abs() < 1e-9);

        let a = silhouette_scale(3.0, 512, 8.0, 70.0, 1080);
        let b = silhouette_scale(3.0, 512, 16.0, 70.0, 1080);
        assert!((a - 2.0 * b).abs() < 1e-12);
    }

    #[test]
    fn compose_sheet_round_mockup_compare_turnarounds_anim_and_bench() {
        let tmp = std::env::temp_dir().join(format!("foundry_sheet_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);

        // 1. compose_sheet
        let v1 = tmp.join("v1");
        for name in [
            "front",
            "side",
            "back",
            "three_quarter",
            "top",
            "wire",
            "scale",
        ] {
            write_png(
                &v1.join("renders").join(format!("{name}.png")),
                128,
                128,
                [120, 140, 160],
            );
        }
        let mut sil = GrayImage::from_pixel(128, 128, Luma([255]));
        for y in 40..88 {
            for x in 50..78 {
                sil.put_pixel(x, y, Luma([0]));
            }
        }
        sil.save(v1.join("renders").join("silhouette.png")).unwrap();

        let prof = Profile::default_in(&tmp);
        let fam = prof.family("prop");
        let report = json!({
            "name": "test_sword",
            "family": "weapon",
            "stats": {"tris": 240, "size": [0.4, 0.2, 1.5]},
            "rules": [{"rule": "tri_budget", "ok": true}]
        });
        let sheet_p = compose_sheet(&v1, &report, &fam, &prof.views).unwrap();
        let (sw, sh) = read_png_dims(&sheet_p);
        assert_eq!(sw, fam.sheet_cell * 5);
        assert_eq!(sh, LABEL_H * 2 + (fam.sheet_cell + LABEL_H) * 2 + 40);

        // 2. compose_round_sheet
        let rdir = tmp.join("round-1");
        for (vid, ok, tris) in [("r1-A", true, 120), ("r1-B", false, 650)] {
            let vd = rdir.join(vid);
            write_png(
                &vd.join("renders").join("three_quarter.png"),
                64,
                64,
                [100, 120, 140],
            );
            write_png(
                &vd.join("renders").join("silhouette.png"),
                64,
                64,
                [255, 255, 255],
            );
            fs::write(
                vd.join("report.json"),
                json!({"ok": ok, "stats": {"tris": tris}}).to_string(),
            )
            .unwrap();
        }
        let rs = compose_round_sheet(&rdir, &["r1-A".into(), "r1-B".into()])
            .unwrap()
            .unwrap();
        let (rw, rh) = read_png_dims(&rs);
        assert!(rw > 0 && rh > 0);

        // 3. compose_mockup
        let mdir = tmp.join("mockup");
        for name in ["front", "three_quarter", "side", "back"] {
            write_png(
                &mdir.join("renders").join(format!("{name}.png")),
                512,
                512,
                [100, 150, 200],
            );
        }
        let mp = compose_mockup(&mdir, "Test Asset", "1200 tris | 1.85 m", None)
            .unwrap()
            .unwrap();
        let (mw, mh) = read_png_dims(&mp);
        assert!(mw >= 1024 && mh >= 1024);

        // 4. compose_compare
        let ren = tmp.join("ren.png");
        let ref_p = tmp.join("ref.png");
        let cmp = tmp.join("cmp.png");
        write_png(&ren, 400, 500, [80, 120, 200]);
        write_png(&ref_p, 600, 500, [200, 120, 80]);
        compose_compare(&ren, &ref_p, &cmp, 0.5).unwrap();
        let (cw, ch) = read_png_dims(&cmp);
        assert!(cw > 1200 && ch >= 500);

        // 5 & 6. compose_turnaround & compose_rom_sheet
        let rig_dir = tmp.join("rig");
        for name in ["front", "three_quarter", "side", "back"] {
            write_png(
                &rig_dir.join("renders").join(format!("{name}.png")),
                256,
                256,
                [90, 90, 110],
            );
        }
        let tp = compose_turnaround(&rig_dir, "hero", "1.82m")
            .unwrap()
            .unwrap();
        let (tw, th) = read_png_dims(&tp);
        assert!(tw > 1000 && th > 256);

        for name in [
            "rom_t_pose",
            "rom_overhead_reach",
            "rom_deep_squat",
            "rom_torso_twist",
            "rom_wrist_roll",
            "rom_forward_lunge",
        ] {
            write_png(
                &rig_dir.join("renders").join(format!("{name}.png")),
                200,
                200,
                [80, 100, 120],
            );
        }
        let rp = compose_rom_sheet(&rig_dir, "hero", "ok").unwrap().unwrap();
        let (row, roh) = read_png_dims(&rp);
        assert!(row > 600 && roh > 400);

        // 7. compose_concept_turnaround
        let concept = tmp.join("concept.png");
        write_png(&concept, 300, 400, [200, 180, 160]);
        let cdir = tmp.join("concept_rig");
        for name in ["front", "three_quarter", "side", "back"] {
            write_png(
                &cdir.join("renders").join(format!("{name}.png")),
                300,
                300,
                [90, 110, 130],
            );
        }
        let ct = compose_concept_turnaround(&cdir, "hero", "sub", Some(&concept))
            .unwrap()
            .unwrap();
        let (ctw, cth) = read_png_dims(&ct);
        assert_eq!(ctw, 10 + 5 * (420 + 10));
        assert_eq!(cth, 54 + 420 + 26 + 10);

        // 8. compose_anim_sheet
        let adir = tmp.join("anim");
        write_png(
            &adir.join("renders").join("slash_0.png"),
            128,
            128,
            [60, 70, 80],
        );
        write_png(
            &adir.join("renders").join("slash_1.png"),
            128,
            128,
            [70, 80, 90],
        );
        write_png(
            &adir.join("renders").join("slash_side_0.png"),
            128,
            128,
            [80, 90, 100],
        );
        let arep = json!({
            "name": "hero_anims",
            "fps": 30,
            "clips": [{
                "name": "Slash",
                "kind": "swing",
                "loop": false,
                "duration_s": 0.6,
                "contact_fraction": 0.45,
                "events": [{"frame": 6, "name": "hit"}],
                "reach_warnings": [],
                "qa": {"qa_warnings": ["pop"]},
                "arc_uv": {"3/4": [[0.2, 0.2], [0.5, 0.5], [0.8, 0.7]]},
                "strip_frames": [
                    {"view": "3/4", "frame": 0, "time_s": 0.0, "file": "renders/slash_0.png"},
                    {"view": "3/4", "frame": 9, "time_s": 0.3, "file": "renders/slash_1.png"}
                ],
                "extra_views": {
                    "side": [
                        {"view": "side", "frame": 0, "time_s": 0.0, "file": "renders/slash_side_0.png"}
                    ]
                }
            }]
        });
        let ap = compose_anim_sheet(&adir, &arep, 160).unwrap().unwrap();
        assert!(adir.join("strips").join("Slash.png").is_file());
        let (aw, ah) = read_png_dims(&ap);
        assert!(aw > 320 && ah > 320);

        // 9 & 10. compose_bench_strip & compose_bench_board
        let bv1 = tmp.join("bench_v1.png");
        let bv2 = tmp.join("bench_v2.png");
        write_rgba_png(&bv1, 100, 100, [255, 0, 0, 128]);
        write_rgba_png(&bv2, 100, 100, [0, 255, 0, 255]);
        let strip_out = tmp.join("strip_A.png");
        compose_bench_strip("Candidate A", &[bv1, bv2], &strip_out, 200).unwrap();
        let (bsw, bsh) = read_png_dims(&strip_out);
        assert_eq!(bsw, 10 + (200 + 10) * 2);
        assert_eq!(bsh, 30 + 200 + 10);

        let board_out = tmp.join("board.png");
        compose_bench_board(&[strip_out.clone(), strip_out], &board_out).unwrap();
        let (bbw, bbh) = read_png_dims(&board_out);
        assert_eq!(bbw, bsw);
        assert_eq!(bbh, bsh * 2);

        let _ = fs::remove_dir_all(&tmp);
    }
}
