"""Stage 3: Pluggable local GPU motion generator contract (`--gpu-python`).

Keeps `asset-foundry` zero-dependency by delegating video-to-mocap or text-to-motion
generation to an external Python environment via subprocess, enforcing explicit
commercial-license metadata, and returning a Stage 2 `retarget` clip spec.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MotionGenerator:
    name: str
    modality: str          # "video" | "text"
    license: str           # e.g. "Apache-2.0", "MIT", "Research-NonCommercial"
    commercial_ok: bool
    output_format: str     # "bvh" | "glb"
    retarget_preset: str   # "universal" | "mixamo" | "rigify"
    cmd_template: str      # formatted with {python}, {input}, {prompt}, {out}, {frames}, {seed}


BUILTIN_GENERATORS: dict[str, MotionGenerator] = {
    "video2mocap": MotionGenerator(
        name="video2mocap",
        modality="video",
        license="Apache-2.0",
        commercial_ok=True,
        output_format="bvh",
        retarget_preset="mixamo",
        cmd_template='"{python}" -m video2mocap --input "{input}" --out "{out}"',
    ),
    "kimodo": MotionGenerator(
        name="kimodo",
        modality="text",
        license="NVIDIA-Open-Model",
        commercial_ok=True,
        output_format="glb",
        retarget_preset="universal",
        cmd_template='"{python}" -m kimodo_bridge --prompt "{prompt}" --frames {frames} --seed {seed} --out "{out}"',
    ),
    "wham_research": MotionGenerator(
        name="wham_research",
        modality="video",
        license="Research-NonCommercial (SMPL)",
        commercial_ok=False,
        output_format="bvh",
        retarget_preset="mixamo",
        cmd_template='"{python}" -m wham_cli --video "{input}" --out "{out}"',
    ),
}


def list_generators(*, commercial_only: bool = False) -> list[dict]:
    """Return metadata for registered local GPU motion generators."""
    out = []
    for g in BUILTIN_GENERATORS.values():
        if commercial_only and not g.commercial_ok:
            continue
        out.append({
            "name": g.name,
            "modality": g.modality,
            "license": g.license,
            "commercial_ok": g.commercial_ok,
            "output_format": g.output_format,
            "retarget_preset": g.retarget_preset,
        })
    return out


def run_motion_generator(
    generator_name: str,
    gpu_python: str | Path,
    out_dir: Path,
    *,
    clip_name: str,
    input_path: str | Path | None = None,
    prompt: str | None = None,
    frames: int = 30,
    seed: int = 1,
    allow_noncommercial: bool = False,
    timeout: float = 600.0,
) -> dict:
    """Invoke a local GPU motion generator and return a Stage 2 `retarget` clip spec."""
    if generator_name not in BUILTIN_GENERATORS:
        raise ValueError(
            f"unknown motion generator {generator_name!r}; available: {sorted(BUILTIN_GENERATORS)}"
        )
    gen = BUILTIN_GENERATORS[generator_name]
    if not gen.commercial_ok and not allow_noncommercial:
        raise ValueError(
            f"generator {gen.name!r} uses non-commercial license ({gen.license}); "
            "pass allow_noncommercial=True to opt in or pick a commercial_ok generator"
        )
    if gen.modality == "video" and not input_path:
        raise ValueError(f"generator {gen.name!r} (video) requires 'input_path'")
    if gen.modality == "text" and not (prompt and prompt.strip()):
        raise ValueError(f"generator {gen.name!r} (text) requires a non-empty 'prompt'")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_out = out_dir / f"{clip_name}_raw.{gen.output_format}"
    cmd = gen.cmd_template.format(
        python=str(gpu_python),
        input=str(input_path or ""),
        prompt=str(prompt or "").replace('"', "'"),
        out=str(raw_out),
        frames=int(frames),
        seed=int(seed),
    )
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not raw_out.is_file():
        raise RuntimeError(
            f"motion generator {gen.name!r} failed (rc={proc.returncode}):\n"
            f"{(proc.stderr or proc.stdout)[-1200:]}"
        )

    return {
        "name": clip_name,
        "kind": "retarget",
        "source": str(raw_out.resolve()),
        "preset": gen.retarget_preset,
        "frames": int(frames),
        "loop": False,
        "foot_lock": gen.modality == "video",
    }
