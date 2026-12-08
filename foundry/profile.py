"""A project's profile (TOML): where Blender is, its families and their budgets, round
sizes, the reference model, view distances, extra builders and hooks. The foundry knows
nothing about any game beyond what a profile says. Paths are relative to the profile file.
"""

from __future__ import annotations

import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_FAMILY = {
    "tri_budget": None,
    "sockets": [],
    "size_min": None,
    "size_max": None,
    "allow_open": False,
    "extent": None,
    "round_first": 8,
    "round_next": 4,
    "reference_offset": [0.8, 0.0, 0.0],
    "region_tints": {},
    "region_materials": {},
    "smooth": False,
    "smooth_angle": None,
    "bevel": 0.0,
    "bake": False,
    "bake_size": 1024,
    "bake_samples": 24,
    "tint_space": "linear",
    "front": "+y",
    "render_size": 512,
    "render_engine": "workbench",
    "sheet_cell": 300,
    "show_rig_body": True,
    "rig": None,
    "skin_mode": "none",
    "skin_bone": None,
    "guidance": "",
    "export_dir": None,
    "approval": "human",
    "anchor": None,
    "grounded": False,
    "ground_tol": 0.02,
    "aspect_min": None,
    "aspect_max": None,
    "region_max_share": {},
    "min_silhouette_px": None,
}

TOP_SECTIONS = {"foundry", "views", "family", "hooks", "style"}
FOUNDRY_KEYS = {"root", "blender", "catalog", "parallel", "parts", "parts_path", "reference"}
STYLE_KEYS = {"bible", "rules", "contract"}
FAMILY_KEYS = set(DEFAULT_FAMILY)
MATERIAL_KEYS = {
    "kind", "base", "edge", "tint", "metallic", "roughness", "rough_min", "rough_max",
    "coat_weight", "alpha", "alpha_mode", "alpha_cutoff", "double_sided",
    "emission", "emission_strength", "bump_scale", "bump_strength",
    "texture", "normal_map", "roughness_map", "uv_scale",
}
TEXTURE_KEYS = ("texture", "normal_map", "roughness_map")
MATERIAL_KINDS = {"metal", "stone", "wood", "leather", "cloth"}
SKIN_MODES = {"none", "transfer", "bone"}
APPROVAL_MODES = {"human", "eval"}
FRONT_AXES = {"+y", "-y"}
RENDER_ENGINES = {"workbench", "eevee", "cycles"}
TINT_SPACES = {"linear", "srgb"}


def srgb_to_linear(rgb: list[float]) -> list[float]:
    """Convert an sRGB [r, g, b] triplet in [0, 1] to linear RGB."""
    out = []
    for c in rgb:
        c = max(0.0, float(c))
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return out

DEFAULT_TINTS = {
    "metal": [0.72, 0.74, 0.78], "trim": [0.62, 0.52, 0.36], "wrap": [0.32, 0.26, 0.22],
    "base": [0.6, 0.6, 0.6], "stone": [0.55, 0.55, 0.52], "wood": [0.5, 0.38, 0.26],
    "cloth": [0.45, 0.42, 0.5], "skin": [0.7, 0.58, 0.5], "glow": [0.85, 0.85, 0.6],
}

DEFAULT_MATERIALS = {
    "metal": {"kind": "metal", "base": [0.34, 0.36, 0.40], "edge": [0.82, 0.85, 0.90], "metallic": 0.92, "rough_min": 0.16, "rough_max": 0.40, "bump_scale": 28.0, "bump_strength": 0.20},
    "trim": {"kind": "metal", "base": [0.58, 0.43, 0.17], "edge": [0.90, 0.74, 0.36], "metallic": 0.90, "rough_min": 0.20, "rough_max": 0.44, "bump_scale": 26.0, "bump_strength": 0.18},
    "wrap": {"kind": "leather", "base": [0.14, 0.085, 0.05], "edge": [0.24, 0.15, 0.09], "metallic": 0.0, "rough_min": 0.65, "rough_max": 0.85, "bump_scale": 34.0, "bump_strength": 0.34},
    "stone": {"kind": "stone", "base": [0.22, 0.21, 0.19], "edge": [0.40, 0.38, 0.34], "metallic": 0.0, "rough_min": 0.58, "rough_max": 0.92, "bump_scale": 14.0, "bump_strength": 0.65},
    "wood": {"kind": "wood", "base": [0.14, 0.09, 0.05], "edge": [0.25, 0.17, 0.10], "metallic": 0.0, "rough_min": 0.62, "rough_max": 0.90, "bump_scale": 8.0, "bump_strength": 0.45},
    "cloth": {"kind": "cloth", "base": [0.24, 0.06, 0.07], "edge": [0.38, 0.11, 0.11], "metallic": 0.0, "rough_min": 0.82, "rough_max": 0.95, "bump_scale": 32.0, "bump_strength": 0.30},
    "base": {"kind": "stone", "base": [0.32, 0.32, 0.32], "edge": [0.48, 0.48, 0.48], "metallic": 0.0, "rough_min": 0.55, "rough_max": 0.85, "bump_scale": 12.0, "bump_strength": 0.35},
}

DEFAULT_VIEWS = {"near": {"distance": 3.0, "fov": 60.0, "screen_h": 1080}}


def _check_keys(where: str, obj: dict, allowed: set[str]) -> None:
    bad = sorted(set(obj) - allowed)
    if bad:
        raise ValueError(f"{where}: unknown key(s) {bad}; allowed: {sorted(allowed)}")


def _str_list(where: str, value) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"{where}: expected a list of strings")
    return list(value)


@dataclass
class Profile:
    root: Path
    blender: str | None = None
    catalog: Path | None = None
    parallel: int = 4
    parts: list[str] = field(default_factory=list)
    reference: Path | None = None
    views: dict = field(default_factory=lambda: dict(DEFAULT_VIEWS))
    families: dict[str, dict] = field(default_factory=dict)
    hooks: dict[str, str] = field(default_factory=dict)
    style: dict = field(default_factory=lambda: {"bible": [], "rules": [], "contract": None})
    path: Path | None = None

    def family(self, name: str) -> dict:
        raw_fam = self.families.get(name, {})
        fam = {**DEFAULT_FAMILY, **raw_fam}
        is_srgb = fam.get("tint_space") == "srgb"
        raw_tints = raw_fam.get("region_tints", {})
        user_tints = {
            k: (srgb_to_linear(v) if is_srgb else list(v))
            for k, v in raw_tints.items()
        }
        fam["region_tints"] = {**DEFAULT_TINTS, **user_tints}
        fam["region_max_share"] = dict(fam.get("region_max_share") or {})
        merged_mats = {k: dict(v) for k, v in DEFAULT_MATERIALS.items()}
        user_mat_names: set[str] = set()
        for reg, cfg in raw_fam.get("region_materials", {}).items():
            user_mat_names.add(reg)
            c = dict(cfg)
            if is_srgb:
                for ck in ("base", "edge", "emission", "tint"):
                    if ck in c and isinstance(c[ck], list):
                        c[ck] = srgb_to_linear(c[ck])
            if isinstance(c.get("base"), list) and len(c["base"]) == 3 and reg not in raw_tints:
                fam["region_tints"][reg] = list(c["base"])
            merged_mats[reg] = {**merged_mats.get(reg, dict(DEFAULT_MATERIALS["base"])), **c}
        fam["region_materials"] = merged_mats
        fam["_user_region_materials"] = sorted(user_mat_names)
        return fam


def _validate_family_render_opts(where: str, fam_cfg: dict) -> None:
    for key in ("smooth", "bake", "show_rig_body"):
        if key in fam_cfg and not isinstance(fam_cfg[key], bool):
            raise ValueError(f"{where}.{key}: expected a boolean")
    if "smooth_angle" in fam_cfg and fam_cfg["smooth_angle"] is not None:
        v = fam_cfg["smooth_angle"]
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not (0.0 <= v <= 180.0):
            raise ValueError(f"{where}.smooth_angle: expected float in [0.0, 180.0]")
    if "front" in fam_cfg and fam_cfg["front"] not in FRONT_AXES:
        raise ValueError(f"{where}.front: unknown {fam_cfg['front']!r}; allowed: {sorted(FRONT_AXES)}")
    if "render_engine" in fam_cfg and fam_cfg["render_engine"] not in RENDER_ENGINES:
        raise ValueError(f"{where}.render_engine: unknown {fam_cfg['render_engine']!r}; allowed: {sorted(RENDER_ENGINES)}")
    if "tint_space" in fam_cfg and fam_cfg["tint_space"] not in TINT_SPACES:
        raise ValueError(f"{where}.tint_space: unknown {fam_cfg['tint_space']!r}; allowed: {sorted(TINT_SPACES)}")
    if "render_size" in fam_cfg:
        v = fam_cfg["render_size"]
        if not isinstance(v, int) or isinstance(v, bool) or not (128 <= v <= 2048):
            raise ValueError(f"{where}.render_size: expected int in [128, 2048]")
    if "sheet_cell" in fam_cfg:
        v = fam_cfg["sheet_cell"]
        if not isinstance(v, int) or isinstance(v, bool) or not (200 <= v <= 800):
            raise ValueError(f"{where}.sheet_cell: expected int in [200, 800]")
    if "bevel" in fam_cfg:
        v = fam_cfg["bevel"]
        if not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0.0 or v > 0.25:
            raise ValueError(f"{where}.bevel: expected float in [0.0, 0.25]")
    if "bake_size" in fam_cfg:
        v = fam_cfg["bake_size"]
        if not isinstance(v, int) or isinstance(v, bool) or v < 256 or v > 4096:
            raise ValueError(f"{where}.bake_size: expected int in [256, 4096]")
    if "bake_samples" in fam_cfg:
        v = fam_cfg["bake_samples"]
        if not isinstance(v, int) or isinstance(v, bool) or v < 4 or v > 256:
            raise ValueError(f"{where}.bake_samples: expected int in [4, 256]")
    if "region_materials" in fam_cfg:
        rm = fam_cfg["region_materials"]
        if not isinstance(rm, dict):
            raise ValueError(f"{where}.region_materials: expected a table")
        for reg, cfg in rm.items():
            if not isinstance(cfg, dict):
                raise ValueError(f"{where}.region_materials.{reg}: expected a table")
            _check_keys(f"{where}.region_materials.{reg}", cfg, MATERIAL_KEYS)
            if "kind" in cfg and cfg["kind"] not in MATERIAL_KINDS:
                raise ValueError(f"{where}.region_materials.{reg}.kind: unknown {cfg['kind']!r}; allowed: {sorted(MATERIAL_KINDS)}")
            for tk in TEXTURE_KEYS:
                if tk in cfg and (not isinstance(cfg[tk], str) or not cfg[tk].strip()):
                    raise ValueError(f"{where}.region_materials.{reg}.{tk}: expected a non-empty path string")
            if "uv_scale" in cfg:
                uvs = cfg["uv_scale"]
                if not (isinstance(uvs, list) and len(uvs) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in uvs)):
                    raise ValueError(f"{where}.region_materials.{reg}.uv_scale: expected [u, v] (2 numbers)")
    if "skin_mode" in fam_cfg:
        sm = fam_cfg["skin_mode"]
        if not isinstance(sm, str) or sm not in SKIN_MODES:
            raise ValueError(f"{where}.skin_mode: unknown {sm!r}; allowed: {sorted(SKIN_MODES)}")
    if "skin_bone" in fam_cfg:
        sb = fam_cfg["skin_bone"]
        if not isinstance(sb, str) or not sb.strip():
            raise ValueError(f"{where}.skin_bone: expected a non-empty bone name")
    if fam_cfg.get("skin_mode") == "bone" and not fam_cfg.get("skin_bone"):
        raise ValueError(f"{where}.skin_bone: required when skin_mode = 'bone'")
    if "rig" in fam_cfg and not isinstance(fam_cfg["rig"], str):
        raise ValueError(f"{where}.rig: expected a path string")
    if "approval" in fam_cfg:
        ap = fam_cfg["approval"]
        if not isinstance(ap, str) or ap not in APPROVAL_MODES:
            raise ValueError(f"{where}.approval: unknown {ap!r}; allowed: {sorted(APPROVAL_MODES)}")
    if "anchor" in fam_cfg and (not isinstance(fam_cfg["anchor"], str) or not fam_cfg["anchor"].strip()):
        raise ValueError(f"{where}.anchor: expected a non-empty path or 'collection/variant' string")
    if "grounded" in fam_cfg and not isinstance(fam_cfg["grounded"], bool):
        raise ValueError(f"{where}.grounded: expected a boolean")
    if "ground_tol" in fam_cfg:
        v = fam_cfg["ground_tol"]
        if not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0.0:
            raise ValueError(f"{where}.ground_tol: expected number >= 0")
    for key in ("aspect_min", "aspect_max"):
        if key in fam_cfg:
            v = fam_cfg[key]
            if not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0.0:
                raise ValueError(f"{where}.{key}: expected number > 0")
    if "aspect_min" in fam_cfg and "aspect_max" in fam_cfg and fam_cfg["aspect_min"] > fam_cfg["aspect_max"]:
        raise ValueError(f"{where}: aspect_min ({fam_cfg['aspect_min']}) > aspect_max ({fam_cfg['aspect_max']})")
    if "region_max_share" in fam_cfg:
        rms = fam_cfg["region_max_share"]
        if not isinstance(rms, dict):
            raise ValueError(f"{where}.region_max_share: expected a table of region = max_fraction")
        for reg, frac in rms.items():
            if not isinstance(frac, (int, float)) or isinstance(frac, bool) or not (0.0 < frac <= 1.0):
                raise ValueError(f"{where}.region_max_share.{reg}: expected float in (0.0, 1.0]")
    if "min_silhouette_px" in fam_cfg:
        v = fam_cfg["min_silhouette_px"]
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            raise ValueError(f"{where}.min_silhouette_px: expected int >= 1")


def load(path: str | Path | None) -> Profile:
    if path is None:
        return Profile(root=Path.cwd(), catalog=Path.cwd() / "out" / "catalog")
    path = Path(path).resolve()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"{path}: {e}") from e
    _check_keys(f"profile {path.name}", data, TOP_SECTIONS)
    root = path.parent
    top = data.get("foundry", {})
    _check_keys("[foundry]", top, FOUNDRY_KEYS)
    base = Path(top.get("root", ".")) if Path(top.get("root", ".")).is_absolute() else (root / top.get("root", ".")).resolve()
    families = data.get("family", {})
    for fam_name, fam_cfg in families.items():
        if not isinstance(fam_cfg, dict):
            raise ValueError(f"[family.{fam_name}]: expected a table")
        _check_keys(f"[family.{fam_name}]", fam_cfg, FAMILY_KEYS)
        _validate_family_render_opts(f"[family.{fam_name}]", fam_cfg)
        for key in ("guidance", "export_dir"):
            if key in fam_cfg and not isinstance(fam_cfg[key], str):
                raise ValueError(f"[family.{fam_name}].{key}: expected a string")
        if fam_cfg.get("rig"):
            rp = Path(fam_cfg["rig"])
            fam_cfg["rig"] = str(rp.resolve() if rp.is_absolute() else (base / rp).resolve())
        for reg_cfg in (fam_cfg.get("region_materials") or {}).values():
            if isinstance(reg_cfg, dict):
                for tk in TEXTURE_KEYS:
                    if reg_cfg.get(tk):
                        tp = Path(reg_cfg[tk])
                        reg_cfg[tk] = str(tp.resolve() if tp.is_absolute() else (base / tp).resolve())
    style_raw = data.get("style", {})
    if not isinstance(style_raw, dict):
        raise ValueError("[style]: expected a table")
    _check_keys("[style]", style_raw, STYLE_KEYS)
    bible = [(base / p).resolve() for p in _str_list("[style].bible", style_raw.get("bible", []))]
    style_rules = _str_list("[style].rules", style_raw.get("rules", []))
    contract_raw = style_raw.get("contract")
    if contract_raw is not None and (not isinstance(contract_raw, str) or not contract_raw.strip()):
        raise ValueError("[style].contract: expected a non-empty path string")
    contract = (base / contract_raw).resolve() if contract_raw else None
    prof = Profile(
        root=base,
        blender=top.get("blender"),
        catalog=(base / top.get("catalog", "out/catalog")).resolve(),
        parallel=int(top.get("parallel", 4)),
        parts=list(top.get("parts", [])),
        reference=(base / top["reference"]).resolve() if top.get("reference") else None,
        views=data.get("views", dict(DEFAULT_VIEWS)),
        families=families,
        hooks=data.get("hooks", {}),
        style={"bible": bible, "rules": style_rules, "contract": contract},
        path=path,
    )
    parts_dir = top.get("parts_path")
    if parts_dir:
        p = str((base / parts_dir).resolve())
        if p not in sys.path:
            sys.path.insert(0, p)
    return prof
