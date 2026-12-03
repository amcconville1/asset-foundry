"""Building rounds, briefs and reading feedback: the agent's side of the round loop (2.1)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import subprocess
from pathlib import Path

from . import anim as animator, build as builder, parts as registry, recipe as rec, sheet, style as styler
from .catalog import Catalog, CatalogError, failed_rules, parse_round, read, write
from .profile import Profile

BIBLE_MAX_CHARS = 8000


def build_round(cat: Catalog, profile: Profile, name: str, n: int, only: list[str] | None = None,
                render: bool = True) -> list[dict]:
    """Builds the round's variants in parallel; the round is `built` when every one has a report."""
    data = cat.round(name, n)
    if data["status"] not in ("building", "built"):
        raise CatalogError(f"round {n} is {data['status']}; a submitted round doesn't rebuild")
    if only:
        missing = [v for v in only if v not in data["variants"]]
        if missing:
            raise CatalogError(f"unknown variant(s) {missing} in {name} round {n}; have: {data['variants']}")
    ids = [v for v in data["variants"] if not only or v in only]
    if not ids:
        raise CatalogError(f"{name} round {n}: no variants to build")
    col = cat.collection(name)
    is_anim = col["family"] == "animation"
    jobs = [(read(cat.variant_dir(name, v) / "recipe.json"), cat.variant_dir(name, v)) for v in ids]
    if is_anim or any("clips" in j[0] for j in jobs):
        def _bake_one(pair: tuple[dict, Path]) -> dict:
            spec_d, vdir = pair
            try:
                arep = animator.bake_animations(spec_d, vdir, profile=profile, base_dir=profile.root, render=render)
                if (vdir / "anim_sheet.png").is_file():
                    shutil.copy2(vdir / "anim_sheet.png", vdir / "sheet.png")
                warns = sum(len(c.get("reach_warnings") or []) + len((c.get("qa") or {}).get("qa_warnings") or []) for c in arep.get("clips", []))
                rep = {
                    "ok": bool(arep.get("ok", True)),
                    "kind": "animation",
                    "name": arep.get("name"),
                    "clips": arep.get("clips", []),
                    "stats": {"clips": len(arep.get("clips", [])), "warnings": warns},
                    "rules": [],
                    "errors": [],
                }
            except Exception as exc:
                rep = {"ok": False, "kind": "animation", "stats": {}, "rules": [], "errors": [str(exc)]}
            write(vdir / "report.json", rep)
            return rep

        workers = max(1, min(int(getattr(profile, "parallel", 4)), len(jobs)))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            reports = list(ex.map(_bake_one, jobs))
    else:
        reports = builder.build_many(jobs, profile, render=render)
    if all((cat.variant_dir(name, v) / "report.json").exists() for v in data["variants"]):
        cat.set_status(name, n, "built")
    if render:
        sheet.compose_round(cat.round_dir(name, n), data["variants"])
    return [{"id": v, **r} for v, r in zip(ids, reports)]


def replace_recipe(cat: Catalog, name: str, vid: str, recipe: dict,
                   specs: dict[str, registry.PartSpec] | None = None) -> None:
    """A fixed recipe for a variant before submission; validates before writing and keeps lineage."""
    col = cat.collection(name)
    data = cat.round(name, parse_round(vid))
    if data["status"] not in ("building", "built"):
        raise CatalogError(f"{vid}: round is {data['status']}; start a new round instead")
    if vid not in data["variants"]:
        raise CatalogError(f"{vid}: not in {name} round {data['n']}; variants: {data['variants']}")
    if col["family"] == "animation" or "clips" in recipe:
        try:
            animator.validate_anim_spec(recipe)
        except ValueError as exc:
            raise rec.RecipeError(str(exc)) from exc
    else:
        errors = rec.check(recipe, specs)
        if recipe.get("family") and recipe["family"] != col["family"]:
            errors.append(f"family is {recipe['family']!r}, expected {col['family']!r} for collection {name!r}")
        if errors:
            raise rec.RecipeError("; ".join(errors))
    clean = {k: v for k, v in recipe.items() if k != "lineage"}
    write(cat.variant_dir(name, vid) / "recipe.json", clean)


def notify(profile: Profile, event: str, name: str, n: int) -> str | None:
    """Runs the profile's hook for `event` (e.g. hooks.ready = "python notify.py {collection} {round}")."""
    template = profile.hooks.get(event)
    if not template:
        return None
    cmd = template.format(collection=name, round=n, catalog=profile.catalog)
    proc = subprocess.run(cmd, shell=True, cwd=profile.root, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return f"hook {event}: exit {proc.returncode} {proc.stdout.strip()[-300:]} {proc.stderr.strip()[-300:]}".strip()


def feedback(cat: Catalog, name: str, n: int | None = None) -> dict:
    """The last reviewed round (or round n) in the form an agent plans the next round from."""
    col = cat.collection(name)
    rounds = cat.rounds(name)
    if n is None:
        reviewed = [r for r in rounds if cat.round(name, r)["status"] == "reviewed"]
        if not reviewed:
            raise CatalogError(f"{name}: no reviewed round yet (rounds: {rounds})")
        n = reviewed[-1]
    r = cat.round(name, n)
    groups: dict[str, list] = {"use": [], "like": [], "cut": [], "none": []}
    for vid in r["variants"]:
        d = cat.variant_dir(name, vid)
        verdicts = read(d / "verdicts.json", {})
        lineage = read(d / "lineage.json", {})
        entry = {
            "id": vid,
            "recipe": str(d / "recipe.json"),
            "sheet": str(d / "sheet.png"),
            "brief": lineage.get("brief", ""),
            "parents": lineage.get("parents", []),
            "reviews": [{"by": by, **v} for by, v in sorted(verdicts.items())],
        }
        groups[_strongest([v.get("verdict") for v in verdicts.values()])].append(entry)
    return {"collection": name, "family": col["family"], "ask": col["ask"], "round": n,
            "status": r["status"], "round_notes": r.get("notes", {}), **groups}


def _strongest(verdicts: list) -> str:
    """Several reviewers: use beats like beats cut; no verdict at all is 'none'."""
    for v in ("use", "like", "cut"):
        if v in verdicts:
            return v
    return "none"


def feedback_text(fb: dict) -> str:
    lines = [f"{fb['collection']} ({fb['family']}), round {fb['round']} [{fb['status']}]", f"ask: {fb['ask']}"]
    for by, note in fb["round_notes"].items():
        if note.strip():
            lines.append(f"round note ({by}): {note.strip()}")
    titles = {"use": "USE (done: take these to the game)", "like": "LIKED (answer every comment and mark in the next round)",
              "cut": "CUT (don't bring these back; read why)", "none": "NO VERDICT"}
    for key in ("use", "like", "cut", "none"):
        if not fb[key]:
            continue
        lines.append("")
        lines.append(titles[key])
        for e in fb[key]:
            parents = f" from {', '.join(e['parents'])}" if e["parents"] else ""
            lines.append(f"  {e['id']}{parents}: {e['brief']}")
            for rv in e["reviews"]:
                if rv.get("comment"):
                    lines.append(f"    {rv['by']}: \"{rv['comment']}\"")
                for m in rv.get("marks", []):
                    lines.append(f"    {rv['by']} mark {m.get('n', '?')} ({m.get('kind')}, {_where(m)}): \"{m.get('note', '')}\"")
            lines.append(f"    recipe: {e['recipe']}")
    return "\n".join(lines)


def _where(mark: dict) -> str:
    if mark.get("kind") == "frame":
        return f"{mark.get('clip', '?')} @ f{mark.get('frame', '?')}"
    if mark.get("kind") == "area":
        return "parts " + ", ".join(mark.get("parts", []))
    part = mark.get("part", "?")
    at = mark.get("at") or {}
    extra = ", ".join(f"{k} {v:.2f}" if isinstance(v, (int, float)) else f"{k} {v}" for k, v in at.items())
    if mark.get("kind") == "drag" and mark.get("axis"):
        param = f" (changes {mark['param']})" if mark.get("param") else ""
        extra = (extra + "; " if extra else "") + f"arrow {mark.get('metres', 0):+.3f} m along {mark['axis']}{param}"
    return part + (f": {extra}" if extra else "")


def status_text(cat: Catalog, name: str) -> str:
    col = cat.collection(name)
    lines = [f"{name} ({col['family']}, {col['status']}): {col['ask']}"]
    for n in cat.rounds(name):
        r = cat.round(name, n)
        counts = {"use": 0, "like": 0, "cut": 0}
        bad = []
        for vid in r["variants"]:
            d = cat.variant_dir(name, vid)
            for v in read(d / "verdicts.json", {}).values():
                if v.get("verdict") in counts:
                    counts[v["verdict"]] += 1
            rep = read(d / "report.json")
            if rep is not None and not rep.get("ok"):
                bad.append(f"{vid} ({', '.join(failed_rules(rep)) or 'error'})")
        verdicts = ", ".join(f"{k} {c}" for k, c in counts.items() if c)
        lines.append(f"  round {n}: {r['status']}, {len(r['variants'])} variants"
                     + (f"; {verdicts}" if verdicts else "") + (f"; failing: {'; '.join(bad)}" if bad else ""))
    return "\n".join(lines)


def _read_bible(paths: list[Path]) -> list[dict]:
    out = []
    for p in paths:
        if p.is_file():
            raw = p.read_text(encoding="utf-8", errors="replace").strip()
            truncated = len(raw) > BIBLE_MAX_CHARS
            text = raw[:BIBLE_MAX_CHARS] + "\n... (truncated)" if truncated else raw
            out.append({"path": str(p), "name": p.name, "text": text, "truncated": truncated, "missing": False})
        else:
            out.append({"path": str(p), "name": p.name, "text": "", "truncated": False, "missing": True})
    return out


def brief(cat: Catalog, profile: Profile, name: str, n: int | None = None) -> dict:
    """Prompt-ready packet: style bible/rules, family budgets/tints/guidance, parts schemas,
    optional prior round feedback + inline parent recipes, and exact next commands."""
    if n is not None and n < 0:
        raise CatalogError(f"round must be >= 0, got {n}")
    col = cat.collection(name)
    fam = profile.family(col["family"])
    specs = registry.load(profile.parts)
    parts_list = [specs[k].describe() for k in sorted(specs) if specs[k].family in (col["family"], "any")]
    existing = cat.rounds(name)
    fb = None
    if n is None:
        reviewed = [r for r in existing if cat.round(name, r)["status"] == "reviewed"]
        if reviewed:
            fb = feedback(cat, name, reviewed[-1])
            next_round = existing[-1] + 1
            target = fam["round_next"]
        else:
            next_round = 1 if not existing else existing[-1]
            target = fam["round_first"] if not existing else fam["round_next"]
    elif n == 0:
        next_round = 1
        target = fam["round_first"]
    else:
        fb = feedback(cat, name, n)
        next_round = n + 1
        target = fam["round_next"]
    parent_recipes = {}
    if fb:
        for e in fb["use"] + fb["like"]:
            data = read(Path(e["recipe"]))
            if data is not None:
                parent_recipes[e["id"]] = data
    contract = styler.load_contract(profile.style.get("contract"))
    anchor = styler.resolve_anchor(profile, col["family"], contract, cat)
    req_anchors = list((contract.get("anchors") or {}).get("required", [])) if contract else []
    anchor_warning = None
    if col["family"] in req_anchors and not (anchor and anchor["exists"]):
        anchor_warning = (
            f"family {col['family']!r} is a required golden anchor in style.toml and is not locked yet; "
            f"after picking a winner, run `foundry style anchor {col['family']} {name} <variant>`"
        )
    commands = [
        "foundry check <recipes...>",
        f'foundry round new {name} <recipes...> --brief "<one-line summary of round {next_round}>"',
        f"foundry round fix {name} r{next_round}-A <fixed.json>",
    ]
    if fam["approval"] == "eval":
        commands.append(f"foundry eval {name} --auto-approve")
        commands.append(f"foundry export {name} --close")
    else:
        commands.append(f"foundry eval {name}")
        commands.append(f"foundry round submit {name}")
        if fb and fb.get("use"):
            commands.append(f"foundry export {name}")
    budgets = {
        k: fam.get(k)
        for k in ("tri_budget", "sockets", "size_min", "size_max", "allow_open", "extent",
                  "round_first", "round_next", "grounded", "aspect_min", "aspect_max",
                  "region_max_share", "min_silhouette_px")
    }
    return {
        "collection": name,
        "family": col["family"],
        "ask": col["ask"],
        "status": col["status"],
        "next_round": next_round,
        "target_variants": target,
        "style": {
            "rules": list(profile.style.get("rules", [])),
            "bible": _read_bible(list(profile.style.get("bible", []))),
            "contract": contract,
            "anchor": anchor,
            "anchor_warning": anchor_warning,
        },
        "family_config": {
            "approval": fam["approval"],
            "budgets": budgets,
            "region_tints": fam["region_tints"],
            "guidance": fam.get("guidance", ""),
            "export_dir": fam.get("export_dir"),
        },
        "parts": parts_list,
        "feedback": fb,
        "parent_recipes": parent_recipes,
        "next_commands": commands,
    }


def brief_text(data: dict) -> str:
    lines = [
        f"# Brief: {data['collection']} ({data['family']}) — round {data['next_round']} (target: {data['target_variants']} variants)",
        f"ask: {data['ask']}",
    ]
    style = data["style"]
    if style.get("anchor_warning"):
        lines += ["", f"NOTE: {style['anchor_warning']}"]
    if style["rules"]:
        lines += ["", "## Style rules"] + [f"- {r}" for r in style["rules"]]
    contract = style.get("contract")
    if contract:
        meta = contract.get("meta") or {}
        props = contract.get("proportions") or {}
        pal = contract.get("palette") or {}
        lines += ["", f"## Style contract ({meta.get('name', 'unnamed')}, {meta.get('status', 'draft')})"]
        if meta.get("summary"):
            lines.append(f"summary: {meta['summary']}")
        if props:
            lines.append("proportions: " + ", ".join(f"{k}={v}" for k, v in props.items()))
        for r in pal.get("rules") or []:
            lines.append(f"- palette: {r}")
        for a in pal.get("avoid") or []:
            lines.append(f"- avoid: {a}")
    anchor = style.get("anchor")
    if anchor and anchor.get("exists"):
        lines += ["", f"## Golden anchor ({data['family']}: {anchor['ref']})"]
        if anchor.get("sheet_path"):
            lines.append(f"sheet: {anchor['sheet_path']}")
        if anchor.get("stats"):
            st = anchor["stats"]
            lines.append(f"stats: {st.get('tris', '?')} tris, size={st.get('size')}")
        if anchor.get("recipe"):
            lines.append("Match the proportions, detail density and shape grammar of this locked anchor:")
            lines.append(json.dumps(anchor["recipe"], indent=2))
    if style["bible"]:
        lines += ["", "## Art bible"]
        for doc in style["bible"]:
            if doc["missing"]:
                lines.append(f"### {doc['name']} (MISSING: {doc['path']})")
            else:
                lines.append(f"### {doc['name']}")
                lines.append(doc["text"])
    fc = data["family_config"]
    b = fc["budgets"]
    budget_bits = []
    if b["tri_budget"] is not None:
        budget_bits.append(f"tri_budget={b['tri_budget']}")
    if b["sockets"]:
        budget_bits.append(f"sockets={b['sockets']}")
    if b["size_min"] is not None or b["size_max"] is not None:
        budget_bits.append(f"size={b['size_min'] or 0}..{b['size_max'] or '∞'} m")
    if b["extent"] is not None:
        budget_bits.append(f"extent={b['extent']} m")
    if b["allow_open"]:
        budget_bits.append("allow_open=true")
    if b.get("grounded"):
        budget_bits.append("grounded=true (z=0)")
    if b.get("aspect_min") is not None or b.get("aspect_max") is not None:
        budget_bits.append(f"aspect={b.get('aspect_min') or 0}..{b.get('aspect_max') or '∞'}")
    if b.get("region_max_share"):
        budget_bits.append("region_max_share=" + json.dumps(b["region_max_share"]))
    if b.get("min_silhouette_px") is not None:
        budget_bits.append(f"min_silhouette_px={b['min_silhouette_px']}")
    lines += ["", f"## Family: {data['family']} (approval: {fc.get('approval', 'human')})"]
    if budget_bits:
        lines.append("budgets: " + ", ".join(budget_bits))
    if fc["guidance"]:
        lines.append(f"guidance: {fc['guidance']}")
    lines.append("regions: " + ", ".join(sorted(fc["region_tints"])))
    lines += ["", "## Parts"]
    for s in data["parts"]:
        lines.append(f"- {s['part']} ({s['family']}, region {s['region']}): {s['doc']}")
        params = ", ".join(f"{p['name']}={json.dumps(p['default'])}" for p in s["params"])
        lines.append(f"  params: {params}")
        lines.append("  anchors: " + ", ".join(sorted(s["anchors"])))
        if s["frame"]:
            lines.append("  axes: " + ", ".join(f"{a['name']} ({a['along']} -> {a['param']})" for a in s["frame"]))
    if data["feedback"]:
        lines += ["", f"## Feedback (round {data['feedback']['round']})", feedback_text(data["feedback"])]
    if data["parent_recipes"]:
        lines += ["", "## Parent recipes (use / liked)"]
        for vid, rec_data in data["parent_recipes"].items():
            lines.append(f"### {vid}")
            lines.append(json.dumps(rec_data, indent=2))
    lines += ["", "## Next commands"] + data["next_commands"]
    return "\n".join(lines)
