"""Pure-Python glTF (.glb) compatibility checker for rig + animation library bundles.

Reads the JSON chunk directly from binary glTF 2.0 files (no Blender required) to verify:
- Every animated target node exists as a bone/joint in the target rig.
- No unintended scale tracks or non-root/pelvis translation tracks that stretch shared proportions.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

GLB_MAGIC = 0x46546C67  # b"glTF"
JSON_CHUNK = 0x4E4F534A  # b"JSON"
ALLOWED_TRANSLATION_BONES = {"root", "pelvis", "hips", "DEF-hips", "mixamorig:Hips"}


def read_glb_json(path: Path) -> dict:
    """Parse and return the glTF JSON chunk from a binary `.glb` file."""
    data = Path(path).read_bytes()
    if len(data) < 20:
        raise ValueError(f"{path}: file too small to be a valid GLB ({len(data)} bytes)")
    magic, version, _total_len = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC or version != 2:
        raise ValueError(f"{path}: not a glTF 2.0 binary file")
    chunk_len, chunk_type = struct.unpack_from("<II", data, 12)
    if chunk_type != JSON_CHUNK or 20 + chunk_len > len(data):
        raise ValueError(f"{path}: missing or truncated JSON chunk")
    return json.loads(data[20 : 20 + chunk_len].decode("utf-8"))


def strip_glb_animation_channels(
    glb_path: Path,
    *,
    keep_all_locations: bool = False,
    allowed_translation_bones: set[str] | None = None,
) -> int:
    """Prune `scale` and non-root/pelvis `translation` channels from a binary `.glb` in place.

    Blender's glTF exporter with `export_force_sampling=True` re-emits constant TRS channels
    for every bone even after F-curves are removed. Pruning them in the GLB JSON chunk ensures
    proportion-safe rotation-only limb tracks and 0-warning `foundry anim-check` out of the box.
    Returns the number of channels removed.
    """
    path = Path(glb_path)
    data = path.read_bytes()
    if len(data) < 20:
        return 0
    magic, version, _total_len = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC or version != 2:
        return 0
    json_len, chunk_type = struct.unpack_from("<II", data, 12)
    if chunk_type != JSON_CHUNK or 20 + json_len > len(data):
        return 0

    doc = json.loads(data[20 : 20 + json_len].decode("utf-8"))
    rest = data[20 + json_len :]
    nodes = doc.get("nodes") or []
    allow_trans = allowed_translation_bones if allowed_translation_bones is not None else ALLOWED_TRANSLATION_BONES

    removed = 0
    for anim in doc.get("animations") or []:
        kept = []
        for ch in anim.get("channels") or []:
            tgt = ch.get("target") or {}
            n_idx = tgt.get("node")
            cpath = str(tgt.get("path") or "")
            bname = str(nodes[n_idx].get("name") or "") if isinstance(n_idx, int) and 0 <= n_idx < len(nodes) else ""
            if cpath == "scale":
                removed += 1
                continue
            if not keep_all_locations and cpath == "translation" and bname not in allow_trans:
                removed += 1
                continue
            kept.append(ch)
        anim["channels"] = kept

    if removed == 0:
        return 0

    new_json = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    pad = (4 - (len(new_json) % 4)) % 4
    new_json += b" " * pad
    new_total = 12 + 8 + len(new_json) + len(rest)
    new_header = struct.pack("<III", GLB_MAGIC, 2, new_total)
    new_chunk_hdr = struct.pack("<II", len(new_json), JSON_CHUNK)
    path.write_bytes(new_header + new_chunk_hdr + new_json + rest)
    return removed


def _extract_rig_bones(gltf: dict) -> set[str]:
    nodes = gltf.get("nodes") or []
    bones: set[str] = set()
    for skin in gltf.get("skins") or []:
        for idx in skin.get("joints") or []:
            if 0 <= idx < len(nodes) and nodes[idx].get("name"):
                bones.add(str(nodes[idx]["name"]))
    if not bones:
        # Fallback: every named node without a mesh (e.g., armature-only GLB)
        for n in nodes:
            if n.get("name") and "mesh" not in n:
                bones.add(str(n["name"]))
    # Also include non-deforming socket/root nodes that appear in node hierarchy
    for n in nodes:
        name = n.get("name")
        if name and (str(name).startswith("socket_") or str(name) == "root"):
            bones.add(str(name))
    return bones


def check_anim_compatibility(
    rig_glb: Path,
    anim_glb: Path,
    allowed_translation_bones: set[str] | None = None,
) -> dict:
    """Verify an exported `animations.glb` against a target `rig.glb` without Blender."""
    rig_doc = read_glb_json(Path(rig_glb))
    anim_doc = read_glb_json(Path(anim_glb))

    rig_bones = _extract_rig_bones(rig_doc)
    anim_nodes = anim_doc.get("nodes") or []
    animations = anim_doc.get("animations") or []
    allow_trans = allowed_translation_bones if allowed_translation_bones is not None else ALLOWED_TRANSLATION_BONES

    errors: list[str] = []
    warnings: list[str] = []
    clips_out: list[dict] = []

    if not animations:
        errors.append(f"{Path(anim_glb).name}: contains no animations")

    for idx, anim in enumerate(animations):
        cname = str(anim.get("name") or f"clip_{idx}")
        missing: set[str] = set()
        scale_bones: set[str] = set()
        trans_bones: set[str] = set()
        target_bones: set[str] = set()

        for ch in anim.get("channels") or []:
            tgt = ch.get("target") or {}
            n_idx = tgt.get("node")
            path = str(tgt.get("path") or "")
            if n_idx is None or not (0 <= n_idx < len(anim_nodes)):
                continue
            bname = str(anim_nodes[n_idx].get("name") or f"node_{n_idx}")
            target_bones.add(bname)
            if bname not in rig_bones:
                missing.add(bname)
            if path == "scale":
                scale_bones.add(bname)
            elif path == "translation" and bname not in allow_trans:
                trans_bones.add(bname)

        if missing:
            errors.append(f"clip {cname!r}: missing bone(s) in rig: {sorted(missing)}")
        if scale_bones:
            warnings.append(f"clip {cname!r}: unintended scale track(s) on {sorted(scale_bones)}")
        if trans_bones:
            warnings.append(
                f"clip {cname!r}: non-root/pelvis translation track(s) on {sorted(trans_bones)} (may stretch scaled rigs)"
            )

        clips_out.append({
            "name": cname,
            "channels": len(anim.get("channels") or []),
            "bones": len(target_bones),
            "missing_bones": sorted(missing),
            "scale_bones": sorted(scale_bones),
            "extra_translation_bones": sorted(trans_bones),
        })

    return {
        "ok": len(errors) == 0,
        "rig": str(Path(rig_glb).resolve()),
        "animations": str(Path(anim_glb).resolve()),
        "rig_bone_count": len(rig_bones),
        "clips": clips_out,
        "errors": errors,
        "warnings": warnings,
    }
