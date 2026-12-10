"""Concept-to-3D & organic humanoid mesh rigging pipeline.

Supports two workflows sharing the exact same universal 29-bone humanoid skeleton:
  1. Concept image -> optional local GPU image-to-3D (Hunyuan3D-2mini via diffusers) ->
     Blender normalize / decimate / painterly UV projection / auto-rigging.
  2. Existing raw sculpted mesh `.glb` (+ optional front concept image for UV projection) ->
     Blender normalize / decimate / UV projection / auto-rigging (no GPU/PyTorch required).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from .. import blender_run
from ..sheet import safe_label
from .humanoid import compute_joints, validate_proportions

CONCEPT_RIG_SCRIPT = Path(__file__).resolve().parent.parent / "blender_side" / "concept_rig_job.py"

DEFAULT_MODEL_BLOCKS = "OzzyGT/hunyuan3d_2mini_custom_blocks"
DEFAULT_MODEL_WEIGHTS = "OzzyGT/hunyuan3d_2mini_turbo"

_GPU_WORKER_SNIPPET = r"""
import json, sys
from pathlib import Path
from PIL import Image
import rembg
import torch
import trimesh
from diffusers import ModularPipelineBlocks

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
src = Path(cfg["image"])
rgba_path = Path(cfg["rgba_png"])
raw_glb = Path(cfg["raw_glb"])

im = Image.open(src).convert("RGB")
if src.suffix.lower() == ".png":
    raw_im = Image.open(src)
    if raw_im.mode == "RGBA" and raw_im.getextrema()[3][0] < 240:
        rgba = raw_im
    else:
        rgba = rembg.remove(im)
else:
    rgba = rembg.remove(im)
rgba_path.parent.mkdir(parents=True, exist_ok=True)
rgba.save(rgba_path)

if cfg.get("run_3d", True):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for local image-to-3D generation (or pass --mesh <existing.glb>)")
    blocks = ModularPipelineBlocks.from_pretrained(
        cfg["model_blocks"],
        trust_remote_code=True,
        components_repo=cfg["model_weights"],
        trust_components_code=True,
    )
    pipe = blocks.init_pipeline()
    pipe.load_components(dtype=torch.float16)
    pipe.to("cuda")
    state = pipe(
        image=rgba,
        num_inference_steps=int(cfg["steps"]),
        octree_resolution=int(cfg["octree"]),
        generator=torch.manual_seed(int(cfg["seed"])),
    )
    raw_m = state.values["meshes"]
    if isinstance(raw_m, (list, tuple)):
        raw_m = raw_m[0]
    if hasattr(raw_m, "export"):
        mesh = raw_m
    elif isinstance(raw_m, dict) and "vertices" in raw_m and "faces" in raw_m:
        mesh = trimesh.Trimesh(vertices=raw_m["vertices"], faces=raw_m["faces"], process=False)
    elif hasattr(raw_m, "mesh_v") and hasattr(raw_m, "mesh_f"):
        mesh = trimesh.Trimesh(vertices=raw_m.mesh_v, faces=raw_m.mesh_f, process=False)
    elif hasattr(raw_m, "verts") and hasattr(raw_m, "faces"):
        mesh = trimesh.Trimesh(vertices=raw_m.verts, faces=raw_m.faces, process=False)
    else:
        raise RuntimeError(f"Unsupported mesh output type: {type(raw_m)}")
    raw_glb.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(raw_glb))
"""


def validate_concept_spec(raw: dict) -> dict:
    """Validate a concept-rig specification dictionary."""
    if not isinstance(raw, dict):
        raise ValueError("concept-rig spec must be a dict")
    image = raw.get("image")
    mesh = raw.get("mesh")
    if not image and not mesh:
        raise ValueError("concept-rig requires at least one of 'image' or 'mesh'")
    target_tris = int(raw.get("target_tris", 8500))
    if target_tris < 500 or target_tris > 100_000:
        raise ValueError(f"target_tris must be in [500, 100000] (got {target_tris})")
    steps = int(raw.get("steps", 20))
    if steps < 4 or steps > 100:
        raise ValueError(f"steps must be in [4, 100] (got {steps})")
    octree = int(raw.get("octree", 300))
    if octree < 128 or octree > 512:
        raise ValueError(f"octree must be in [128, 512] (got {octree})")
    erode_edge = int(raw.get("erode_edge", 4))
    if erode_edge < 0 or erode_edge > 16:
        raise ValueError(f"erode_edge must be in [0, 16] (got {erode_edge})")

    props = validate_proportions(raw.get("proportions"))
    name = str(raw.get("name") or (Path(str(image or mesh)).stem)).strip()
    if not name:
        raise ValueError("concept-rig 'name' must be non-empty")

    return {
        "name": name,
        "image": str(image) if image else None,
        "mesh": str(mesh) if mesh else None,
        "proportions": props,
        "target_tris": target_tris,
        "steps": steps,
        "octree": octree,
        "seed": int(raw.get("seed", 42)),
        "erode_edge": erode_edge,
        "rot_z_deg": float(raw.get("rot_z_deg", 0.0)),
        "render_size": int(raw.get("render_size", 512)),
        "model_blocks": str(raw.get("model_blocks", DEFAULT_MODEL_BLOCKS)),
        "model_weights": str(raw.get("model_weights", DEFAULT_MODEL_WEIGHTS)),
        "gpu_python": str(raw["gpu_python"]) if raw.get("gpu_python") else None,
    }


def _run_gpu_stage(spec: dict, out_dir: Path, run_3d: bool) -> tuple[Path, Path | None]:
    """Run optional rembg segmentation and local GPU image-to-3D generation."""
    py_exe = spec["gpu_python"] or sys.executable
    rgba_png = out_dir / "concept_rgba.png"
    raw_glb = out_dir / "raw_mesh.glb"
    worker_cfg = {
        "image": str(Path(spec["image"]).resolve()),
        "rgba_png": str(rgba_png.resolve()),
        "raw_glb": str(raw_glb.resolve()),
        "run_3d": bool(run_3d),
        "steps": spec["steps"],
        "octree": spec["octree"],
        "seed": spec["seed"],
        "model_blocks": spec["model_blocks"],
        "model_weights": spec["model_weights"],
    }
    cfg_path = out_dir / "gen3d_job.json"
    cfg_path.write_text(json.dumps(worker_cfg, indent=2), encoding="utf-8")

    proc = subprocess.run([py_exe, "-c", _GPU_WORKER_SNIPPET, str(cfg_path)], capture_output=True, text=True)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        if "No module named" in err:
            raise RuntimeError(
                f"Missing optional [gen3d] dependencies in {py_exe!r}.\n"
                "Install them into a CUDA Python venv (`pip install -e \".[gen3d]\"`) "
                "and pass `--gpu-python <venv>/python`, or supply `--mesh <sculpt.glb>`.\n"
                f"Details:\n{err[-800:]}"
            )
        raise RuntimeError(f"Concept-to-3D stage failed (rc={proc.returncode}):\n{err[-1200:]}")
    return rgba_png, (raw_glb if run_3d else None)


def compose_concept_turnaround(
    out_dir: Path,
    title: str,
    subtitle: str,
    concept_image: Path | None = None,
) -> Path | None:
    """Stitch optional 2D concept + 4 studio 3D renders into a labeled `turnaround.png`."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None

    panels: list[tuple[str, Image.Image]] = []
    if concept_image and concept_image.is_file():
        panels.append(("2D Concept", Image.open(concept_image).convert("RGB")))
    for label, fname in (
        ("3D Front", "front.png"),
        ("3D 3/4", "three_quarter.png"),
        ("3D Side", "side.png"),
        ("3D Back", "back.png"),
    ):
        p = out_dir / "renders" / fname
        if p.is_file():
            panels.append((label, Image.open(p).convert("RGB")))
    if not panels:
        return None

    w, h = 420, 420
    pad, header_h, label_h = 10, 54, 26
    sheet = Image.new("RGB", (pad + len(panels) * (w + pad), header_h + h + label_h + pad), (20, 24, 31))
    draw = ImageDraw.Draw(sheet)
    draw.text((pad + 4, 8), safe_label(title), fill=(240, 244, 250))
    draw.text((pad + 4, 30), safe_label(subtitle), fill=(154, 170, 192))
    for i, (label, im) in enumerate(panels):
        x = pad + i * (w + pad)
        tile = Image.new("RGB", (w, h), (38, 44, 54))
        copy = im.copy()
        copy.thumbnail((w, h), Image.LANCZOS)
        tile.paste(copy, ((w - copy.width) // 2, (h - copy.height) // 2))
        sheet.paste(tile, (x, header_h))
        draw.text((x + 6, header_h + h + 5), safe_label(label), fill=(212, 220, 232))

    out_path = out_dir / "turnaround.png"
    sheet.save(out_path)
    return out_path


def build_from_concept(spec: dict, out_dir: Path, profile=None, render: bool = True) -> dict:
    """Convert a 2D concept image and/or raw 3D mesh into a rigged universal-skeleton `.glb`."""
    cfg = validate_concept_spec(spec)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_path = Path(cfg["image"]).resolve() if cfg["image"] else None
    mesh_path = Path(cfg["mesh"]).resolve() if cfg["mesh"] else None
    if image_path and not image_path.is_file():
        raise FileNotFoundError(f"concept image not found: {image_path}")
    if mesh_path and not mesh_path.is_file():
        raise FileNotFoundError(f"input mesh not found: {mesh_path}")

    rgba_png: Path | None = None
    if mesh_path is None:
        rgba_png, generated = _run_gpu_stage(cfg, out_dir, run_3d=True)
        mesh_path = generated
    elif image_path is not None:
        # If the user supplied an RGBA PNG directly with transparency, skip rembg so zero ML deps are required!
        use_direct_rgba = False
        if image_path.suffix.lower() == ".png":
            try:
                from PIL import Image

                im = Image.open(image_path)
                if im.mode == "RGBA" and im.getextrema()[3][0] < 240:
                    use_direct_rgba = True
            except ImportError:
                use_direct_rgba = True
        if use_direct_rgba:
            rgba_png = image_path
        else:
            rgba_png, _ = _run_gpu_stage(cfg, out_dir, run_3d=False)

    joints = compute_joints(cfg["proportions"])
    job = {
        "name": cfg["name"],
        "raw_glb": str(mesh_path.resolve()),
        "rgba_png": str(rgba_png.resolve()) if rgba_png else None,
        "out_dir": str(out_dir.resolve()),
        "proportions": cfg["proportions"],
        "joints": joints,
        "target_tris": cfg["target_tris"],
        "erode_edge": cfg["erode_edge"],
        "rot_z_deg": cfg["rot_z_deg"],
        "render": bool(render),
        "size": cfg["render_size"],
    }
    job_path = out_dir / "concept_rig_job.json"
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")

    blender_cfg = getattr(profile, "blender", None) if profile is not None else None
    exe = blender_run.find(blender_cfg)
    proc = blender_run.run(exe, CONCEPT_RIG_SCRIPT, [str(job_path)])

    res_path = out_dir / "result.json"
    if not res_path.is_file():
        raise RuntimeError(f"concept-rig Blender job failed (rc={proc.returncode}):\n{proc.stdout[-1500:]}")
    res = json.loads(res_path.read_text(encoding="utf-8"))
    if not res.get("ok"):
        raise RuntimeError(f"concept-rig Blender error:\n{res.get('error', proc.stdout[-1500:])}")

    files = list(res.get("files", []))
    tris = int(res.get("tris", 0))
    if render:
        subtitle = f"height {cfg['proportions']['height']:.2f}m | {tris} tris | {len(joints)} bones"
        sheet = compose_concept_turnaround(out_dir, cfg["name"], subtitle, concept_image=image_path)
        if sheet is not None:
            files.append("turnaround.png")

    report = {
        "ok": True,
        "name": cfg["name"],
        "source_image": str(image_path) if image_path else None,
        "source_mesh": str(mesh_path),
        "proportions": cfg["proportions"],
        "bones": list(joints.keys()),
        "bone_count": len(joints),
        "arm_reach_m": round(cfg["proportions"]["upper_arm"] + cfg["proportions"]["lower_arm"], 4),
        "bounds": res.get("bounds"),
        "files": files,
        "tris": tris,
    }
    (out_dir / "rig_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
