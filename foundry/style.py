"""Style contract, readiness gate, golden anchors and automated style evals.

Keeps high-taste families (`approval = "human"`) anchored to proven golden references while
allowing world-dressing families (`approval = "eval"`) to run end-to-end on deterministic
silhouette/geometry checks plus an optional external vision critic.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

from . import sheet
from .catalog import Catalog, CatalogError, failed_rules, now, parse_round, read, write
from .profile import Profile

CONTRACT_SECTIONS = {"meta", "proportions", "palette", "anchors", "eval"}
DEFAULT_EVAL = {
    "max_clone_iou": 0.88,
    "min_silhouette_fill": 0.01,
    "max_silhouette_fill": 0.85,
    "critic_cmd": None,
    "min_critic_score": 0.75,
}
SIL_GRID = 64


def render_template(required_families: list[str] | None = None) -> str:
    req = required_families or ["weapon", "prop"]
    req_toml = ", ".join(json.dumps(f) for f in req)
    return (
        "# Style contract for asset-foundry.\n"
        "# Fill in every TODO, lock golden anchors for required families, then set status = \"locked\".\n"
        "# Check readiness any time with: foundry style status\n\n"
        "[meta]\n"
        'name = "TODO: short style name (e.g. Painted Low-Poly, Crisp Miniature)"\n'
        'summary = "TODO: 1-2 concrete sentences on form, lighting and silhouette"\n'
        'status = "draft"   # draft | locked\n\n'
        "[proportions]\n"
        "human_height_m = 1.8\n"
        "min_feature_cm = 2.0\n"
        'bevel_feel = "TODO: sharp / medium / chunky"\n'
        'silhouette_notes = "TODO: primary shape language (e.g. tapered blades, stepped masonry)"\n\n'
        "[palette]\n"
        "rules = [\n"
        '  "TODO: describe value contrast and shadow/highlight temperature",\n'
        "]\n"
        "avoid = [\n"
        '  "TODO: list visual anti-patterns (e.g. floating parts, unchamfered cubes, noisy micro-detail)",\n'
        "]\n\n"
        "[anchors]\n"
        "# Families that MUST have a locked golden anchor before bulk production.\n"
        f"required = [{req_toml}]\n\n"
        "[anchors.locked]\n"
        "# Populated by `foundry style anchor <family> <collection> <variant>` (or edit manually).\n"
        '# weapon = "anchors/weapon"\n\n'
        "[eval]\n"
        "# Round-level defaults used by `foundry eval`.\n"
        "max_clone_iou = 0.88\n"
        "min_silhouette_fill = 0.01\n"
        "max_silhouette_fill = 0.85\n"
        "min_critic_score = 0.75\n"
        '# Optional external vision critic command (reads JSON on stdin, prints JSON result):\n'
        '# critic_cmd = "python tools/style_critic.py"\n'
    )


def init_contract(out_path: Path, required_families: list[str] | None = None, force: bool = False) -> Path:
    out_path = Path(out_path)
    if out_path.exists() and not force:
        raise FileExistsError(f"style contract already exists: {out_path} (pass --force to overwrite)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_template(required_families), encoding="utf-8")
    return out_path


def load_contract(path: Path | None) -> dict | None:
    if path is None or not path.is_file():
        return None
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    bad = sorted(set(data) - CONTRACT_SECTIONS)
    if bad:
        raise ValueError(f"style contract {path.name}: unknown section(s) {bad}; allowed: {sorted(CONTRACT_SECTIONS)}")
    meta = dict(data.get("meta") or {})
    status = meta.get("status", "draft")
    if status not in ("draft", "locked"):
        raise ValueError(f"style contract [meta].status: expected 'draft' or 'locked', got {status!r}")
    anchors_raw = dict(data.get("anchors") or {})
    required = list(anchors_raw.get("required") or [])
    if not all(isinstance(x, str) and x.strip() for x in required):
        raise ValueError("style contract [anchors].required: expected a list of family names")
    locked = dict(anchors_raw.get("locked") or {})
    if not all(isinstance(k, str) and isinstance(v, str) and v.strip() for k, v in locked.items()):
        raise ValueError("style contract [anchors.locked]: expected family = 'path-or-collection/variant'")
    eval_cfg = {**DEFAULT_EVAL, **(data.get("eval") or {})}
    return {
        "path": str(path),
        "meta": meta,
        "proportions": dict(data.get("proportions") or {}),
        "palette": dict(data.get("palette") or {}),
        "anchors": {"required": required, "locked": locked},
        "eval": eval_cfg,
    }


def find_todos(obj, prefix: str = "") -> list[str]:
    """Lists every dotted key in a parsed style contract whose string still contains 'TODO'."""
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "path" and not prefix:
                continue
            key = f"{prefix}.{k}" if prefix else k
            hits.extend(find_todos(v, key))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits.extend(find_todos(v, f"{prefix}[{i}]"))
    elif isinstance(obj, str) and "TODO" in obj.upper():
        hits.append(prefix)
    return hits


def resolve_anchor(profile: Profile, family_name: str, contract: dict | None = None,
                   cat: Catalog | None = None) -> dict | None:
    """Resolves a family's golden anchor from profile.family(name)['anchor'] or contract [anchors.locked]."""
    fam = profile.family(family_name)
    ref = fam.get("anchor")
    if not ref and contract:
        ref = (contract.get("anchors") or {}).get("locked", {}).get(family_name)
    if not ref:
        return None
    anchor_dir: Path | None = None
    recipe_path: Path | None = None
    # Catalog shorthand: "<collection>/<vid>" (e.g. "swords/r2-B")
    m = re.match(r"^([a-z0-9][a-z0-9_-]{0,63})/(r\d+-[A-Z]+)$", ref.strip())
    if m and cat is not None:
        anchor_dir = cat.variant_dir(m.group(1), m.group(2))
        recipe_path = anchor_dir / "recipe.json"
    else:
        p = Path(ref)
        resolved = p if p.is_absolute() else (profile.root / p).resolve()
        if resolved.suffix.lower() == ".json":
            recipe_path = resolved
            anchor_dir = resolved.parent
        else:
            anchor_dir = resolved
            recipe_path = anchor_dir / "recipe.json"
    exists = recipe_path is not None and recipe_path.is_file()
    sheet_path = (anchor_dir / "sheet.png") if anchor_dir and (anchor_dir / "sheet.png").is_file() else None
    sil_candidates = [anchor_dir / "silhouette.png", anchor_dir / "renders" / "silhouette.png"] if anchor_dir else []
    sil_path = next((p for p in sil_candidates if p.is_file()), None)
    rep_path = (anchor_dir / "report.json") if anchor_dir and (anchor_dir / "report.json").is_file() else None
    rep = read(rep_path) if rep_path else None
    return {
        "family": family_name,
        "ref": ref,
        "dir": str(anchor_dir) if anchor_dir else None,
        "recipe_path": str(recipe_path) if recipe_path else None,
        "sheet_path": str(sheet_path) if sheet_path else None,
        "silhouette_path": str(sil_path) if sil_path else None,
        "exists": exists,
        "recipe": read(recipe_path) if exists else None,
        "stats": (rep or {}).get("stats") if isinstance(rep, dict) else None,
    }


def lock_anchor(cat: Catalog, profile: Profile, family_name: str, collection: str, vid: str,
                out_dir: Path | None = None) -> dict:
    """Copies a catalog variant's recipe, sheet, stats and silhouette into a persistent anchor folder
    and records it in style.toml when a contract exists."""
    col = cat.collection(collection)
    if col["family"] != family_name:
        raise CatalogError(f"{collection} is family {col['family']!r}, expected {family_name!r}")
    vdir = cat.variant_dir(collection, vid)
    if not (vdir / "recipe.json").is_file():
        raise CatalogError(f"no built variant {vid} in {collection}")
    dest = Path(out_dir).resolve() if out_dir else (profile.root / "anchors" / family_name).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    copied = []
    for fname in ("recipe.json", "sheet.png", "report.json", "parts.json"):
        src = vdir / fname
        if src.is_file():
            shutil.copy2(src, dest / fname)
            copied.append(fname)
    sil = vdir / "renders" / "silhouette.png"
    if sil.is_file():
        shutil.copy2(sil, dest / "silhouette.png")
        copied.append("silhouette.png")
    rep = read(vdir / "report.json", {})
    meta = {
        "family": family_name,
        "collection": collection,
        "variant": vid,
        "mesh_hash": rep.get("mesh_hash") or (rep.get("stats") or {}).get("mesh_hash"),
        "locked_at": now(),
        "files": copied,
    }
    write(dest / "anchor.json", meta)
    try:
        rel_ref = dest.relative_to(profile.root).as_posix()
    except ValueError:
        rel_ref = str(dest)
    contract_path = profile.style.get("contract")
    updated_contract = False
    if contract_path and Path(contract_path).is_file():
        _set_contract_anchor(Path(contract_path), family_name, rel_ref)
        updated_contract = True
    return {"family": family_name, "dest": str(dest), "ref": rel_ref, "files": copied,
            "updated_contract": updated_contract}


def _set_contract_anchor(contract_path: Path, family_name: str, rel_ref: str) -> None:
    """Updates or inserts `family = "rel_ref"` inside `[anchors.locked]` preserving comments."""
    lines = contract_path.read_text(encoding="utf-8").splitlines()
    entry = f"{family_name} = {json.dumps(rel_ref)}"
    header_idx = next((i for i, ln in enumerate(lines) if ln.strip() == "[anchors.locked]"), None)
    if header_idx is None:
        lines += ["", "[anchors.locked]", entry]
    else:
        end_idx = len(lines)
        for i in range(header_idx + 1, len(lines)):
            if lines[i].strip().startswith("["):
                end_idx = i
                break
        pat = re.compile(rf"^\s*{re.escape(family_name)}\s*=")
        replaced = False
        for i in range(header_idx + 1, end_idx):
            if pat.match(lines[i]):
                lines[i] = entry
                replaced = True
                break
        if not replaced:
            lines.insert(end_idx, entry)
    contract_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def readiness(profile: Profile, cat: Catalog | None = None) -> dict:
    """Checks whether the project's style contract, bibles and required golden anchors are ready."""
    contract_path = profile.style.get("contract")
    contract = load_contract(contract_path)
    issues: list[str] = []
    todos: list[str] = []
    if contract_path is None:
        issues.append("no [style].contract configured in profile.toml (run `foundry style init`)")
    elif contract is None:
        issues.append(f"style contract file missing: {contract_path} (run `foundry style init`)")
    else:
        todos = find_todos(contract)
        for t in todos:
            issues.append(f"unfilled placeholder in style contract: {t}")
        if contract["meta"].get("status") != "locked":
            issues.append("style contract [meta].status is 'draft' (set status = 'locked' once finalized)")

    missing_bibles = [str(p) for p in profile.style.get("bible", []) if not Path(p).is_file()]
    for mb in missing_bibles:
        issues.append(f"missing art bible file: {mb}")

    req_list = list((contract.get("anchors") or {}).get("required", [])) if contract else []
    required_anchors: dict[str, dict] = {}
    for fam_name in req_list:
        anc = resolve_anchor(profile, fam_name, contract, cat)
        if anc is None:
            required_anchors[fam_name] = {"locked": False, "exists": False, "has_sheet": False, "ref": None}
            issues.append(f"required golden anchor missing for family {fam_name!r} "
                          f"(run `foundry style anchor {fam_name} <collection> <variant>`)")
        elif not anc["exists"]:
            required_anchors[fam_name] = {"locked": True, "exists": False, "has_sheet": False, "ref": anc["ref"]}
            issues.append(f"golden anchor for {fam_name!r} points to missing recipe: {anc['recipe_path']}")
        else:
            required_anchors[fam_name] = {"locked": True, "exists": True, "has_sheet": bool(anc["sheet_path"]),
                                          "ref": anc["ref"]}

    all_fams = sorted(set(profile.families) | set(req_list))
    families_info: dict[str, dict] = {}
    for fam_name in all_fams:
        fam = profile.family(fam_name)
        anc = resolve_anchor(profile, fam_name, contract, cat)
        families_info[fam_name] = {
            "approval": fam["approval"],
            "required": fam_name in req_list,
            "anchor_locked": bool(anc and anc["exists"]),
            "anchor_ref": anc["ref"] if anc else None,
        }
    return {
        "ready": not issues,
        "contract_path": str(contract_path) if contract_path else None,
        "contract_exists": contract is not None,
        "contract_status": contract["meta"].get("status", "draft") if contract else "missing",
        "todos": todos,
        "missing_bibles": missing_bibles,
        "required_anchors": required_anchors,
        "families": families_info,
        "issues": issues,
    }


def status_text(report: dict) -> str:
    head = "READY" if report["ready"] else f"NOT READY ({len(report['issues'])} blocker(s))"
    lines = [
        f"style status: {head}",
        f"  contract: {report['contract_path'] or '(none)'} [{report['contract_status']}]",
    ]
    if report["families"]:
        lines.append("  families:")
        for fam, info in report["families"].items():
            req = "required" if info["required"] else "optional"
            anc = f"anchor={info['anchor_ref']}" if info["anchor_locked"] else f"anchor=MISSING ({req})"
            lines.append(f"    {fam:<14} approval={info['approval']:<5}  {anc}")
    if report["issues"]:
        lines.append("  blockers:")
        for issue in report["issues"]:
            lines.append(f"    - {issue}")
    return "\n".join(lines)


# --- Tier-1 silhouette math & Tier-2 critic evals ---------------------------

def _silhouette_mask(path: Path):
    """Returns (fill_ratio, bbox_aspect, ink_height_px, normalized_grid_bytes) from a silhouette PNG."""
    from PIL import Image

    im = Image.open(path).convert("L")
    w, h = im.size
    inv = Image.eval(im, lambda v: 255 - v)
    raw = inv.tobytes()
    ink = sum(1 for b in raw if b > 127)
    fill = ink / max(1, w * h)
    box = inv.getbbox()
    if not box:
        return fill, 0.0, 0, bytes(SIL_GRID * SIL_GRID)
    bw, bh = box[2] - box[0], box[3] - box[1]
    crop = inv.crop(box)
    scale = SIL_GRID / max(bw, bh)
    nw = max(1, min(SIL_GRID, round(bw * scale)))
    nh = max(1, min(SIL_GRID, round(bh * scale)))
    resized = crop.resize((nw, nh), Image.Resampling.BOX)
    canvas = Image.new("L", (SIL_GRID, SIL_GRID), 0)
    canvas.paste(resized, ((SIL_GRID - nw) // 2, (SIL_GRID - nh) // 2))
    bits = bytes(1 if b > 127 else 0 for b in canvas.tobytes())
    return fill, bh / max(1, bw), bh, bits


def mask_iou(a: bytes, b: bytes) -> float:
    inter = sum(1 for x, y in zip(a, b) if x and y)
    union = sum(1 for x, y in zip(a, b) if x or y)
    return 0.0 if union == 0 else inter / union


def _far_view(views: dict) -> tuple[str, dict] | None:
    if not views:
        return None
    return max(views.items(), key=lambda kv: kv[1].get("distance", 0.0))


def _run_critic(cmd: str, payload: dict, cwd: Path) -> dict:
    proc = subprocess.run(
        cmd, shell=True, cwd=cwd, input=json.dumps(payload),
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"critic failed (exit {proc.returncode}): {(proc.stderr or proc.stdout).strip()[-300:]}")
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"critic did not return valid JSON: {e}") from e
    if "score" not in out or "passed" not in out:
        raise RuntimeError("critic JSON must include 'score' (float) and 'passed' (bool)")
    return out


def evaluate_round(cat: Catalog, profile: Profile, collection: str, n: int | None = None,
                   auto_approve: bool = False, critic_cmd: str | None = None) -> dict:
    """Runs Tier-1 deterministic style checks + round diversity + optional Tier-2 vision critic.
    When `auto_approve=True`, records 'use'/'cut' verdicts for `approval = 'eval'` families."""
    col = cat.collection(collection)
    fam_name = col["family"]
    fam = profile.family(fam_name)
    if auto_approve and fam["approval"] != "eval":
        raise CatalogError(
            f"family {fam_name!r} uses approval = {fam['approval']!r}; "
            f"--auto-approve is only allowed for approval = 'eval' families "
            f"(use `foundry round submit {collection}` and `foundry review` instead)"
        )
    nums = cat.rounds(collection)
    if not nums:
        raise CatalogError(f"{collection} has no rounds yet")
    rn = n if n is not None else nums[-1]
    rdata = cat.round(collection, rn)
    contract = load_contract(profile.style.get("contract"))
    eval_cfg = {**DEFAULT_EVAL, **((contract or {}).get("eval") or {})}
    effective_critic = critic_cmd or eval_cfg.get("critic_cmd")
    anchor = resolve_anchor(profile, fam_name, contract, cat)

    try:
        import PIL  # noqa: F401
        has_pil = True
    except ImportError:
        has_pil = False

    anchor_bits = None
    if has_pil and anchor and anchor.get("silhouette_path"):
        _, _, _, anchor_bits = _silhouette_mask(Path(anchor["silhouette_path"]))

    far = _far_view(profile.views)
    variants_out: list[dict] = []
    masks: dict[str, bytes] = {}
    hashes: dict[str, str] = {}

    for vid in rdata["variants"]:
        vdir = cat.variant_dir(collection, vid)
        rep = read(vdir / "report.json")
        checks: list[dict] = []
        metrics: dict = {}
        if rep is None:
            checks.append({"check": "built", "ok": False, "fix": "variant is not built; run `foundry round build`"})
        else:
            bad_rules = failed_rules(rep)
            rule_fixes = [r.get("fix", r["rule"]) for r in rep.get("rules", []) if not r.get("ok")]
            checks.append({
                "check": "build_rules",
                "ok": bool(rep.get("ok")),
                "value": bad_rules or "pass",
                "fix": "; ".join(rule_fixes) if rule_fixes else "",
            })
            st = rep.get("stats") or {}
            if st.get("mesh_hash"):
                hashes[vid] = st["mesh_hash"]
            sil_path = vdir / "renders" / "silhouette.png"
            if has_pil and sil_path.is_file():
                fill, aspect, raw_h, bits = _silhouette_mask(sil_path)
                masks[vid] = bits
                metrics["silhouette_fill"] = round(fill, 4)
                metrics["silhouette_aspect"] = round(aspect, 3)
                lo, hi = float(eval_cfg["min_silhouette_fill"]), float(eval_cfg["max_silhouette_fill"])
                checks.append({
                    "check": "silhouette_fill",
                    "ok": lo <= fill <= hi,
                    "value": round(fill, 4),
                    "limit": [lo, hi],
                    "fix": "silhouette is too sparse or fills the whole frame: adjust proportions or family extent",
                })
                if fam.get("min_silhouette_px") is not None and far is not None:
                    fname, fv = far
                    from PIL import Image
                    with Image.open(sil_path) as im:
                        render_px = im.width
                    extent = fam.get("extent") or (max(st.get("size") or [1.0]) * 1.15)
                    scale = sheet.silhouette_scale(extent, render_px, fv["distance"], fv["fov"], fv["screen_h"])
                    far_px = round(raw_h * scale, 1)
                    metrics[f"far_px_{fname}"] = far_px
                    need_px = int(fam["min_silhouette_px"])
                    checks.append({
                        "check": "min_silhouette_px",
                        "ok": far_px >= need_px,
                        "value": far_px,
                        "limit": need_px,
                        "fix": f"silhouette at {fname} ({fv['distance']:g} m) is {far_px} px tall (< {need_px} px): enlarge primary mass",
                    })
                if anchor_bits is not None:
                    metrics["anchor_iou"] = round(mask_iou(bits, anchor_bits), 3)

        tier1_ok = all(c["ok"] for c in checks)
        if tier1_ok and effective_critic:
            payload = {
                "collection": collection, "family": fam_name, "variant": vid,
                "sheet": str(vdir / "sheet.png") if (vdir / "sheet.png").is_file() else None,
                "anchor_sheet": anchor.get("sheet_path") if anchor else None,
                "anchor_recipe": anchor.get("recipe") if anchor else None,
                "recipe": read(vdir / "recipe.json"),
                "style_contract": contract,
                "style_rules": list(profile.style.get("rules", [])),
                "stats": (rep or {}).get("stats"),
            }
            try:
                cres = _run_critic(effective_critic, payload, profile.root)
                score = float(cres["score"])
                min_score = float(eval_cfg["min_critic_score"])
                cok = bool(cres["passed"]) and score >= min_score
                metrics["critic_score"] = round(score, 3)
                checks.append({
                    "check": "vision_critic",
                    "ok": cok,
                    "value": round(score, 3),
                    "limit": min_score,
                    "summary": cres.get("summary", ""),
                    "fix": "; ".join(cres.get("fixes") or []) if not cok else "",
                })
            except RuntimeError as e:
                checks.append({"check": "vision_critic", "ok": False, "fix": str(e)})

        variants_out.append({
            "id": vid,
            "ok": all(c["ok"] for c in checks),
            "duplicate_of": None,
            "checks": checks,
            "metrics": metrics,
        })

    # Round-level diversity check (clones)
    max_iou = float(eval_cfg["max_clone_iou"])
    duplicates: list[dict] = []
    vids = [v["id"] for v in variants_out]
    by_id = {v["id"]: v for v in variants_out}
    for i, a in enumerate(vids):
        if not by_id[a]["ok"]:
            continue
        for b in vids[i + 1:]:
            if not by_id[b]["ok"] or by_id[b]["duplicate_of"] is not None:
                continue
            if a in masks and b in masks:
                sim = round(mask_iou(masks[a], masks[b]), 3)
                if sim > max_iou:
                    duplicates.append({"a": a, "b": b, "iou": sim, "kind": "silhouette"})
                    by_id[b]["duplicate_of"] = a
                    by_id[b]["ok"] = False
                    by_id[b]["checks"].append({
                        "check": "diversity",
                        "ok": False,
                        "value": sim,
                        "limit": max_iou,
                        "fix": f"silhouette is a near-clone of {a} (IoU {sim} > {max_iou}): vary primary outline or proportions",
                    })
            elif a in hashes and b in hashes and hashes[a] == hashes[b]:
                duplicates.append({"a": a, "b": b, "iou": 1.0, "kind": "mesh_hash"})
                by_id[b]["duplicate_of"] = a
                by_id[b]["ok"] = False
                by_id[b]["checks"].append({
                    "check": "diversity",
                    "ok": False,
                    "value": 1.0,
                    "limit": max_iou,
                    "fix": f"identical geometry to {a}: change parameters so every variant explores a distinct form",
                })

    passed_ids = [v["id"] for v in variants_out if v["ok"]]
    failed_ids = [v["id"] for v in variants_out if not v["ok"]]

    auto_applied = False
    if auto_approve:
        for v in variants_out:
            if v["ok"]:
                summary_bits = [f"{k}={val}" for k, val in v["metrics"].items()]
                note = "auto-approved by eval" + (f" ({', '.join(summary_bits)})" if summary_bits else "")
                cat.set_verdict(collection, v["id"], "eval", "use", note)
            else:
                fixes = [c["fix"] for c in v["checks"] if not c["ok"] and c.get("fix")]
                cat.set_verdict(collection, v["id"], "eval", "cut", "; ".join(fixes) or "failed style eval")
        cat.set_round_note(collection, rn, "eval",
                           f"auto-eval: {len(passed_ids)}/{len(variants_out)} passed"
                           + (f"; {len(duplicates)} duplicate(s)" if duplicates else ""))
        cat.set_status(collection, rn, "reviewed")
        auto_applied = True

    result = {
        "collection": collection,
        "family": fam_name,
        "approval": fam["approval"],
        "round": rn,
        "evaluated_at": now(),
        "anchor_ref": anchor["ref"] if anchor and anchor["exists"] else None,
        "ok": len(failed_ids) == 0 and len(passed_ids) > 0,
        "passed": passed_ids,
        "failed": failed_ids,
        "duplicates": duplicates,
        "auto_approved": auto_applied,
        "variants": variants_out,
    }
    write(cat.round_dir(collection, rn) / "eval_report.json", result)
    return result


def eval_text(rep: dict) -> str:
    head = "PASS" if rep["ok"] else ("PARTIAL" if rep["passed"] else "FAIL")
    lines = [
        f"eval {rep['collection']} ({rep['family']}, approval={rep['approval']}) round {rep['round']}: "
        f"{head} ({len(rep['passed'])}/{len(rep['variants'])} passed)",
    ]
    if rep.get("anchor_ref"):
        lines.append(f"  anchor: {rep['anchor_ref']}")
    for v in rep["variants"]:
        tag = "PASS" if v["ok"] else "FAIL"
        m = ", ".join(f"{k}={val}" for k, val in v["metrics"].items())
        line = f"  {tag} {v['id']}" + (f" ({m})" if m else "")
        lines.append(line)
        for c in v["checks"]:
            if not c["ok"]:
                lines.append(f"    - {c['check']}: {c.get('fix', '')}")
    if rep.get("auto_approved"):
        if rep["passed"]:
            lines.append(f"  auto-approved {len(rep['passed'])} variant(s) as 'use'; round marked reviewed. "
                         f"Next: foundry export {rep['collection']} --close")
        else:
            lines.append(f"  0 variants passed; round marked reviewed with 'cut' feedback. "
                         f"Next: foundry brief {rep['collection']}")
    return "\n".join(lines)
