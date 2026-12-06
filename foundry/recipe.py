"""Recipes: load, check every key, and assemble the parts into one mesh plus what the
review and the agents need to name places on it (parts, anchors, spans, sockets).

Errors say what was wrong and what is allowed; nothing unknown is ignored.
"""

from __future__ import annotations

import json
import math
import random
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import parts as registry
from .geom import Mesh
from .vec import IDENTITY, Frame, Vec

TOP_KEYS = {"family", "name", "seed", "parts", "sockets", "origin", "reference", "brief", "note", "lineage"}
REQUIRED_TOP = ("family", "name", "parts")
PLACEMENT_KEYS = {"id", "part", "at", "offset", "turn", "rotate", "repeat", "region", "mirror", "note"}
REPEAT_KEYS = {"count", "offset", "turn", "rotate"}


class RecipeError(ValueError):
    """A recipe that cannot build; the message says where and how to fix it."""


@dataclass
class PlacedPart:
    id: str
    part: str
    region: str
    frame: Frame
    faces: range
    spans: dict[str, tuple[float, float]]
    anchors: dict[str, Frame]
    params: dict


@dataclass
class Assembly:
    name: str
    family: str
    mesh: Mesh
    parts: list[PlacedPart] = field(default_factory=list)
    sockets: dict[str, Frame] = field(default_factory=dict)

    def parts_json(self) -> dict:
        """parts.json: where each part is, in the exported model's space."""
        out = []
        for p in self.parts:
            spec = registry.REGISTRY[p.part]
            sub = Mesh(self.mesh.verts, [self.mesh.faces[i] for i in p.faces], [])
            lo, hi = _bounds(sub)
            out.append({
                "id": p.id, "part": p.part, "region": p.region,
                "faces": [p.faces.start, p.faces.stop],
                "bounds": [list(lo), list(hi)],
                "frame": p.frame.as_lists(),
                "anchors": {k: f.as_lists() for k, f in p.anchors.items()},
                "axes": [{"name": a.name, "along": a.along, "param": a.param, "doc": a.doc,
                          "span": list(p.spans.get(a.name, (0.0, 0.0)))} for a in spec.frame],
                "params": p.params,
            })
        return {"name": self.name, "family": self.family, "mesh_hash": self.mesh.hash(),
                "parts": out, "sockets": {k: f.as_lists() for k, f in self.sockets.items()}}


def _bounds(mesh: Mesh) -> tuple[Vec, Vec]:
    used = {i for f in mesh.faces for i in f}
    pts = [mesh.verts[i] for i in used]
    xs, ys, zs = zip(*pts)
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def load(path: str | Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as e:
        raise RecipeError(f"{path}: not valid JSON ({e})") from e


def check(recipe: dict, specs: dict[str, registry.PartSpec] | None = None) -> list[str]:
    """Every problem with a recipe, as fix-it sentences; empty when it can build."""
    specs = specs if specs is not None else registry.load()
    errors: list[str] = []
    if not isinstance(recipe, dict):
        return ["a recipe is a JSON object"]
    for key in sorted(set(recipe) - TOP_KEYS):
        errors.append(f"unknown key {key!r}; allowed: {sorted(TOP_KEYS)}")
    for key in REQUIRED_TOP:
        if key not in recipe:
            errors.append(f"missing {key!r}")
    seen: set[str] = set()
    anchors_by_id: dict[str, set[str]] = {}
    for i, entry in enumerate(recipe.get("parts") or []):
        errors.extend(_check_part(i, entry, specs, seen, anchors_by_id))
    if not recipe.get("parts"):
        errors.append("'parts' needs at least one part")
    for name, ref in (recipe.get("sockets") or {}).items():
        errors.extend(_check_ref(f"socket {name!r}", ref, anchors_by_id))
    if recipe.get("origin") is not None and recipe["origin"] not in (recipe.get("sockets") or {}):
        errors.append(f"origin {recipe['origin']!r} is not one of the recipe's sockets {sorted(recipe.get('sockets') or {})}")
    return errors


def _check_part(i: int, entry: Any, specs: dict, seen: set[str], anchors_by_id: dict[str, set[str]]) -> list[str]:
    if not isinstance(entry, dict):
        return [f"parts[{i}] is not an object"]
    pid = entry.get("id", f"#{i}")
    where = f"part {pid!r}"
    errors = []
    if "id" not in entry:
        errors.append(f"parts[{i}] needs an 'id'")
    elif pid in seen:
        errors.append(f"{where}: id used twice")
    seen.add(pid)
    spec = specs.get(entry.get("part"))
    if spec is None:
        errors.append(f"{where}: unknown part {entry.get('part')!r}; known: {sorted(specs)}")
        return errors
    names = {p.name: p for p in spec.params}
    for key in sorted(set(entry) - PLACEMENT_KEYS - set(names)):
        errors.append(f"{where}: unknown key {key!r} for part {spec.name!r}; its parameters: {sorted(names)}")
    for key, param in names.items():
        if key in entry:
            problem = _check_value(param, entry[key])
            if problem:
                errors.append(f"{where}.{key}: {problem}")
    errors.extend(_check_placement(where, entry))
    if i == 0 and "at" in entry and entry["at"] != "world":
        errors.append(f"{where}: the first part is the root; omit 'at' or use 'at': 'world'")
    if i > 0:
        if "at" not in entry:
            errors.append(f"{where}: needs 'at' ('world' or another part's anchor, e.g. 'blade.base')")
        elif entry["at"] != "world":
            errors.extend(_check_ref(where, entry["at"], anchors_by_id))
    anchors_by_id[pid] = set(spec.anchors)
    return errors


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_placement(where: str, entry: dict) -> list[str]:
    errors = []
    if "offset" in entry:
        v = entry["offset"]
        if not (isinstance(v, list) and len(v) == 3 and all(_is_num(x) for x in v)):
            errors.append(f"{where}.offset: expected [x, y, z] (3 numbers), got {v!r}")
    if "turn" in entry and not _is_num(entry["turn"]):
        errors.append(f"{where}.turn: expected degrees (a number), got {entry['turn']!r}")
    if "rotate" in entry:
        v = entry["rotate"]
        if not (isinstance(v, list) and len(v) == 3 and all(_is_num(x) for x in v)):
            errors.append(f"{where}.rotate: expected [rx, ry, rz] degrees (3 numbers), got {v!r}")
    if "repeat" in entry:
        rep = entry["repeat"]
        if not isinstance(rep, dict):
            errors.append(f"{where}.repeat: expected an object with 'count' and optional 'offset'/'turn'/'rotate'")
        else:
            bad = sorted(set(rep) - REPEAT_KEYS)
            if bad:
                errors.append(f"{where}.repeat: unknown key(s) {bad}; allowed: {sorted(REPEAT_KEYS)}")
            cnt = rep.get("count")
            if not (isinstance(cnt, int) and not isinstance(cnt, bool) and cnt >= 1):
                errors.append(f"{where}.repeat.count: expected integer >= 1, got {cnt!r}")
            if "offset" in rep:
                ov = rep["offset"]
                if not (isinstance(ov, list) and len(ov) == 3 and all(_is_num(x) for x in ov)):
                    errors.append(f"{where}.repeat.offset: expected [dx, dy, dz] (3 numbers), got {ov!r}")
            if "turn" in rep and not _is_num(rep["turn"]):
                errors.append(f"{where}.repeat.turn: expected degrees (a number), got {rep['turn']!r}")
            if "rotate" in rep:
                rv = rep["rotate"]
                if not (isinstance(rv, list) and len(rv) == 3 and all(_is_num(x) for x in rv)):
                    errors.append(f"{where}.repeat.rotate: expected [rx, ry, rz] (3 numbers), got {rv!r}")
    if "mirror" in entry and not isinstance(entry["mirror"], bool):
        errors.append(f"{where}.mirror: expected true or false, got {entry['mirror']!r}")
    if "region" in entry:
        v = entry["region"]
        if not (isinstance(v, str) and v.strip()):
            errors.append(f"{where}.region: expected a non-empty region name, got {v!r}")
    return errors


def _check_ref(where: str, ref: Any, anchors_by_id: dict[str, set[str]]) -> list[str]:
    if not isinstance(ref, str) or "." not in ref:
        return [f"{where}: {ref!r} should be 'part_id.anchor'"]
    pid, anchor = ref.split(".", 1)
    if pid not in anchors_by_id:
        return [f"{where}: {ref!r} names part {pid!r}, which is not an earlier part; earlier: {sorted(anchors_by_id)}"]
    if anchor not in anchors_by_id[pid]:
        return [f"{where}: part {pid!r} has no anchor {anchor!r}; its anchors: {sorted(anchors_by_id[pid])}"]
    return []


def _check_value(param: registry.Param, value: Any) -> str | None:
    kind = param.kind
    if kind in ("float", "int"):
        if not _is_num(value):
            return f"expected a number, got {value!r}"
        if kind == "int" and not float(value).is_integer():
            return f"expected a whole number, got {value!r}"
        if param.min is not None and value < param.min:
            return f"{value} is below the minimum {param.min}"
        if param.max is not None and value > param.max:
            return f"{value} is above the maximum {param.max}"
    elif kind == "bool":
        if not isinstance(value, bool):
            return f"expected true or false, got {value!r}"
    elif kind == "str":
        if not isinstance(value, str):
            return f"expected text, got {value!r}"
    elif kind == "vec":
        if not (isinstance(value, list) and len(value) == 3 and all(_is_num(v) for v in value)):
            return f"expected [x, y, z] (3 numbers), got {value!r}"
        if param.min is not None and any(v < param.min for v in value):
            return f"every value must be at least {param.min}"
        if param.max is not None and any(v > param.max for v in value):
            return f"every value must be at most {param.max}"
    elif kind == "points":
        allow_empty = isinstance(param.default, list) and len(param.default) == 0
        arity = len(param.default[0]) if isinstance(param.default, list) and param.default and isinstance(param.default[0], list) else None
        if not isinstance(value, list) or (not value and not allow_empty):
            return f"expected a list of {arity or 'N'}-number points, e.g. {param.default!r}"
        if value:
            row_len = arity if arity is not None else (len(value[0]) if isinstance(value[0], list) else 2)
            if not all(isinstance(r, list) and len(r) == row_len and all(_is_num(v) for v in r) for r in value):
                return f"expected a list of {row_len}-number points, e.g. {param.default!r}"
    return None


def assemble(recipe: dict, specs: dict[str, registry.PartSpec] | None = None) -> Assembly:
    specs = specs if specs is not None else registry.load()
    errors = check(recipe, specs)
    if errors:
        raise RecipeError("; ".join(errors))
    seed = int(recipe.get("seed", 0))
    asm = Assembly(recipe["name"], recipe["family"], Mesh())
    placed: dict[str, PlacedPart] = {}
    for entry in recipe["parts"]:
        spec = specs[entry["part"]]
        params = {**spec.defaults(), **{k: v for k, v in entry.items() if k not in PLACEMENT_KEYS}}
        region = entry.get("region", spec.region)
        rng = random.Random(seed * 1_000_003 + zlib.crc32(entry["id"].encode()))
        try:
            built = spec.build(params, registry.Ctx(rng, region))
        except Exception as e:
            raise RecipeError(f"part {entry['id']!r} ({spec.name}) builder failed: {e}") from e
        rep = entry.get("repeat")
        count = int(rep["count"]) if rep else 1
        step_off = tuple(float(x) for x in rep.get("offset", [0.0, 0.0, 0.0])) if rep else (0.0, 0.0, 0.0)
        step_turn = float(rep.get("turn", 0.0)) if rep else 0.0
        step_rot = tuple(float(x) for x in rep.get("rotate", [0.0, 0.0, 0.0])) if rep else (0.0, 0.0, 0.0)
        base_frame = _place(entry, placed)
        combined = Mesh()
        for k in range(count):
            if k == 0:
                f_k = base_frame
            else:
                f_k = base_frame
                if any(step_off):
                    f_k = Frame(
                        f_k.point((step_off[0] * k, step_off[1] * k, step_off[2] * k)),
                        f_k.x, f_k.y, f_k.z,
                    )
                if any(step_rot):
                    f_k = f_k.rotated(step_rot[0] * k, step_rot[1] * k, step_rot[2] * k)
                if step_turn:
                    # Radial turn around the anchor origin when offset is present on the entry
                    anchor_frame = IDENTITY if (not entry.get("at") or entry.get("at") == "world") else placed[entry["at"].split(".", 1)[0]].anchors[entry["at"].split(".", 1)[1]]
                    turned_anchor = anchor_frame.turned(step_turn * k)
                    e_k = dict(entry)
                    f_k = _place_from(turned_anchor, e_k)
            w_k = built.mesh.transformed(f_k)
            if entry.get("mirror"):
                w_k.extend(w_k.mirrored_x())
            combined.extend(w_k)
        faces = asm.mesh.extend(combined)
        anchors = {k: base_frame.compose(a) for k, a in built.anchors.items()}
        placed[entry["id"]] = PlacedPart(entry["id"], spec.name, region, base_frame, faces, built.spans, anchors, params)
        asm.parts.append(placed[entry["id"]])
    for name, ref in (recipe.get("sockets") or {}).items():
        pid, anchor = ref.split(".", 1)
        asm.sockets[name] = placed[pid].anchors[anchor]
    if recipe.get("origin") is not None:
        _move_origin(asm, asm.sockets[recipe["origin"]].origin)
    return asm


def _place_from(frame: Frame, entry: dict) -> Frame:
    if "offset" in entry:
        frame = Frame(frame.point(tuple(entry["offset"])), frame.x, frame.y, frame.z)
    if "rotate" in entry:
        rx, ry, rz = entry["rotate"]
        frame = frame.rotated(float(rx), float(ry), float(rz))
    if "turn" in entry:
        frame = frame.turned(float(entry["turn"]))
    return frame


def _place(entry: dict, placed: dict[str, PlacedPart]) -> Frame:
    at = entry.get("at")
    if not at or at == "world":
        frame = IDENTITY
    else:
        pid, anchor = at.split(".", 1)
        frame = placed[pid].anchors[anchor]
    return _place_from(frame, entry)


def _move_origin(asm: Assembly, origin: Vec) -> None:
    shift = Frame(origin=(-origin[0], -origin[1], -origin[2]))
    asm.mesh = asm.mesh.transformed(shift)

    def moved(f: Frame) -> Frame:
        return Frame(shift.point(f.origin), f.x, f.y, f.z)

    for p in asm.parts:
        p.frame = moved(p.frame)
        p.anchors = {k: moved(a) for k, a in p.anchors.items()}
    asm.sockets = {k: moved(s) for k, s in asm.sockets.items()}
