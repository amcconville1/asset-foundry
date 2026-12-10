"""The checks every variant passes before a person sees it. Pure functions over the stats
dict and the family's settings; each failure carries a `fix` written for the agent who has
to act on it."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class Result:
    rule: str
    ok: bool
    value: object
    limit: object
    fix: str = ""


def check(stats: dict, family: dict) -> list[Result]:
    """`family` comes from the profile: tri_budget, sockets, size_min, size_max, allow_open."""
    out = [
        _tri_budget(stats, family),
        Result("closed", family.get("allow_open", False) or stats["open_edges"] == 0, stats["open_edges"], 0,
               "a part has a hole: a section with fewer than 3 points, or a custom part that doesn't close"),
        _manifold(stats),
        Result("no_loose_verts", stats["loose_verts"] == 0, stats["loose_verts"], 0,
               "a custom part leaves unused vertices; drop them"),
        Result("no_degenerate", stats["degenerate_tris"] == 0, stats["degenerate_tris"], 0,
               _degenerate_fix(stats)),
        Result("normals_out", not stats["inside_out_parts"], stats["inside_out_parts"], [],
               "these parts are inside out: a negative size, or a mirrored custom part"),
        _sockets(stats, family),
    ]
    out.extend(_size(stats, family))
    out.extend(_style_geometry(stats, family))
    return out


def _manifold(stats: dict) -> Result:
    nm = stats["nonmanifold_edges"]
    wnm = stats.get("welded_nonmanifold_edges", 0)
    ok = nm == 0 and wnm == 0
    value = nm if nm > 0 else wnm
    base_fix = "an edge is shared by more than two faces: two stations in one sweep at the same place"
    seams = stats.get("welded_seam_parts") or []
    seam_desc = ", ".join("+".join(group) for group in seams)
    where = f" between parts {seam_desc}" if seam_desc else ""
    if nm == 0 and wnm > 0:
        fix = (
            f"coincident welded cap/seam edges{where} ({wnm} welded non-manifold edges): "
            "vary radius slightly (e.g. 1-2 mm) or offset Z by 0.5 mm "
            "(offsetting Z splits into separate components)"
        )
    elif nm > 0 and wnm > 0:
        fix = f"{base_fix}; also {wnm} welded non-manifold seam edges{where}"
    else:
        fix = base_fix
    return Result("manifold", ok, value, 0, fix)


def _degenerate_fix(stats: dict) -> str:
    dp = stats.get("degenerate_parts") or {}
    where = (" in " + ", ".join(f"{k} ({v} tris)" for k, v in sorted(dp.items()))) if dp else ""
    return f"zero-area faces{where}: two outline or profile points at the same t/height, or a 0 size"


def _tri_budget(stats: dict, family: dict) -> Result:
    budget = family.get("tri_budget")
    ok = budget is None or stats["tris"] <= budget
    pt = stats.get("part_tris") or {}
    top = sorted(pt.items(), key=lambda kv: kv[1], reverse=True)[:5]
    heavy = (" — heaviest: " + ", ".join(f"{k}={v}" for k, v in top)) if top else ""
    fix = f"fewer outline/profile points, fewer sides on round parts, or lower 'segments'{heavy}"
    if not ok and stats.get("pre_modifier_tris") is not None and stats["tris"] > stats["pre_modifier_tris"]:
        fix = (
            f"exported GLB has {stats['tris']} tris (pre-modifier {stats['pre_modifier_tris']}): "
            "remove or reduce profile 'bevel' and prefer part 'chamfer'/'chamfer_ends'; or "
            + fix
        )
    return Result("tri_budget", ok, stats["tris"], budget, fix)


def _sockets(stats: dict, family: dict) -> Result:
    need = sorted(set(family.get("sockets", [])) - set(stats["sockets"]))
    return Result("sockets", not need, stats["sockets"], family.get("sockets", []),
                  f"add to the recipe's 'sockets': {need}" if need else "")


def _size(stats: dict, family: dict) -> list[Result]:
    out = []
    lo, hi = family.get("size_min"), family.get("size_max")
    biggest = max(stats["size"]) if stats["size"] else 0.0
    if lo is not None:
        out.append(Result("size_min", biggest >= lo, biggest, lo, "the asset's longest side is too small for its family"))
    if hi is not None:
        out.append(Result("size_max", biggest <= hi, biggest, hi, "the asset's longest side is too big for its family"))
    return out


def _style_geometry(stats: dict, family: dict) -> list[Result]:
    """Optional style-contract geometry rules: grounding, aspect bounds, region area balance."""
    out: list[Result] = []
    if family.get("grounded"):
        tol = float(family.get("ground_tol", 0.02))
        zmin = float(stats["bounds_min"][2]) if stats.get("bounds_min") else 0.0
        out.append(Result(
            "grounded", abs(zmin) <= tol, round(zmin, 4), f"[-{tol}, +{tol}]",
            "mesh bottom is not grounded at z = 0: adjust part offsets or origin so bounds_min[2] is 0",
        ))
    amin, amax = family.get("aspect_min"), family.get("aspect_max")
    if (amin is not None or amax is not None) and stats.get("size"):
        sx, sy, sz = stats["size"]
        base = max(sx, sy)
        ratio = round(sz / base, 4) if base > 1e-9 else float("inf")
        if amin is not None:
            out.append(Result("aspect_min", ratio >= amin, ratio, amin,
                              "silhouette is too squat/wide for this family: increase height or narrow footprint"))
        if amax is not None:
            out.append(Result("aspect_max", ratio <= amax, ratio, amax,
                              "silhouette is too tall/thin for this family: widen base or lower height"))
    limits = family.get("region_max_share") or {}
    if limits:
        shares = stats.get("region_area_share") or {}
        over = {reg: shares.get(reg, 0.0) for reg, cap in sorted(limits.items()) if shares.get(reg, 0.0) > cap}
        out.append(Result(
            "region_balance", not over, over or {r: shares.get(r, 0.0) for r in sorted(limits)}, dict(sorted(limits.items())),
            "region(s) exceed max surface share: " + ", ".join(
                f"{r} is {v:.0%} (limit {limits[r]:.0%})" for r, v in over.items()
            ) if over else "",
        ))
    return out


def passed(results: list[Result]) -> bool:
    return all(r.ok for r in results)


def as_json(results: list[Result]) -> list[dict]:
    return [{k: v for k, v in asdict(r).items() if not (k == "fix" and r.ok)} for r in results]
