"""`foundry` command line. Every command prints a short summary and the paths to look at."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import anim as animator, assemble as assembler, blender_run, build as builder, guide as guider, lineup as lineuper, parts as registry, profile as prof, recipe as rec, rig as rigger, rounds, sheet as sheet_mod, style as styler
from .bench import __main__ as bench_cli
from .catalog import Catalog, CatalogError, parse_round
from .review.server import DEFAULT_PORT


RIG_EPILOG = """spec JSON keys (all optional):
  name          rig name (default "humanoid_rig")
  proportions   metres/degrees: height, hip_height, shoulder_height, shoulder_width,
                hip_width, a_pose_deg (0..60); unknown keys are rejected
  features      look choices: shading, torso_garment, hem_style, collar_style,
                sleeve_style, boot_style, head_style, belt_style
  extensions    forearm_twist (bool), cloth_chains (presets or objects); core bones unchanged
  materials     slot -> [r, g, b] in 0..1 (tunic, trousers, leather, accent)
  body_style    body build (default "heroic")
  render_size   render pixel size (default 512)

example: examples/rig_hero.json    full reference: foundry guide
"""

ANIM_EPILOG = """spec JSON keys:
  rig           rig .glb path, relative to the spec (required unless --rig)
  clips         non-empty list; each clip has name, kind, frames, loop, events
                kind: poses (keys of named poses), cycle (stride_length, lift_height),
                swing, additive, retarget, compose
  poses         named poses reused by clip keys (drop, twist, hand_r, hand_l, aim_r)
  name, fps     bundle name (default "animations"), frames per second (default 30)
  bone_map, props, armor, family, brief, lineage   optional

example: examples/anim_basic.json    full reference: foundry guide
"""

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="foundry", description="Recipe-built 3D assets in variant rounds.")
    ap.add_argument("--profile", default=os.environ.get("FOUNDRY_PROFILE"), help="profile .toml (or $FOUNDRY_PROFILE)")
    sub_common = argparse.ArgumentParser(add_help=False)
    sub_common.add_argument("--profile", default=argparse.SUPPRESS, help="profile .toml (or $FOUNDRY_PROFILE)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", parents=[sub_common], help="build one or more recipes: model, parts map, report, sheet")
    b.add_argument("recipes", nargs="+", help="recipe JSON file(s) (multiple recipes build in parallel into subdirs)")
    b.add_argument("--out", help="output folder (single recipe: directly here; multiple: parent folder for subdirs; default: <catalog>/scratch)")
    b.add_argument("--no-render", action="store_true", help="numbers only, no Blender")
    b.add_argument("--export-only", action="store_true", help="export model.glb natively without Blender (uses Blender only for bake/bevel/skinning), skip renders and parts.glb")
    b.add_argument("--mockup", action="store_true", help="also write a clean 2x2 full-res presentation mockup.png")
    b.add_argument("--smooth", action="store_true", default=None, help="smooth-shade exported mesh")
    b.add_argument("--smooth-angle", type=float, default=None, help="sharp-by-angle EDGE_SPLIT degrees (0..180)")
    b.add_argument("--bevel", type=float, default=None, help="bevel edge width in metres before export/bake")
    b.add_argument("--bake", action="store_true", default=None, help="Cycles-bake PBR Albedo(AO)/Roughness/Normal maps")
    b.add_argument("--bake-size", type=int, default=None, help="baked texture resolution (256..4096)")
    b.add_argument("--bake-samples", type=int, default=None, help="Cycles bake samples (4..256)")
    b.add_argument("--rig", default=None, help="rig .glb path to skin the exported mesh onto")
    b.add_argument("--skin-mode", choices=["none", "transfer", "bone"], default=None, help="skinning mode: none | transfer | bone")
    b.add_argument("--skin-bone", default=None, help="bone name when --skin-mode bone")

    c = sub.add_parser("check", parents=[sub_common], help="check recipes without building")
    c.add_argument("recipes", nargs="+")

    p = sub.add_parser("parts", parents=[sub_common], help="every builder, its parameters, anchors and axes")
    p.add_argument("name", nargs="?")
    p.add_argument("--json", action="store_true")
    p.add_argument("--brief", action="store_true", help="one compact line per builder")

    sub.add_parser("doctor", parents=[sub_common], help="Blender, profile and parts found")
    g = sub.add_parser("guide", parents=[sub_common], help="compact agent reference [all|props|anim|parts|materials]")
    g.add_argument("topic", nargs="?", default="all", help="guide topic: all, props, anim, parts, materials")

    cmp_p = sub.add_parser("compare", parents=[sub_common], help="compose side-by-side + overlay diff of a render vs reference image")
    cmp_p.add_argument("render", help="path to rendered PNG")
    cmp_p.add_argument("reference", help="path to reference image")
    cmp_p.add_argument("--out", required=True, help="output comparison PNG path")
    cmp_p.add_argument("--blend", type=float, default=0.5, help="overlay blend factor 0..1 (0 disables overlay)")
    cmp_p.add_argument("--stack", default="auto", help="panel layout: auto, horizontal, vertical")
    cmp_p.add_argument("--crop-top", type=int, default=0, help="crop N pixels from the top of render before comparing")
    cmp_p.add_argument("--json", action="store_true", help="print JSON output")

    lu_p = sub.add_parser("lineup", parents=[sub_common], help="ground-align multiple .glb assets at 1:1 scale, print metrics, and render a 2x2 sheet")
    lu_p.add_argument("inputs", nargs="+", help=".glb files or build directories containing model.glb")
    lu_p.add_argument("--out", default=None, help="output 2x2 lineup sheet PNG (required unless --no-render)")
    lu_p.add_argument("--size", type=int, default=768, help="per-panel render size in pixels (default 768)")
    lu_p.add_argument("--engine", default="eevee", help="render engine: eevee, cycles, workbench (default eevee)")
    lu_p.add_argument("--gap", type=float, default=0.25, help="spacing fraction of widest/deepest asset (default 0.25)")
    lu_p.add_argument("--cols", type=int, default=4, help="maximum assets per row (default 4)")
    lu_p.add_argument("--front", default="+y", help="asset front axis: plus-y, minus-y, +y, -y (default +y)")
    lu_p.add_argument("--allow-bounds-drift", action="store_true", help="skip post-import Blender bounds drift check")
    lu_p.add_argument("--title", default=None, help="override sheet title")
    lu_p.add_argument("--no-render", action="store_true", help="print comparative metrics table only (no Blender)")
    lu_p.add_argument("--json", action="store_true", help="print JSON output")

    df_p = sub.add_parser("diff", parents=[sub_common], help="compare two builds, .glb files, or renders quantitatively and visually")
    df_p.add_argument("before", help="before .glb, build directory, or image")
    df_p.add_argument("after", help="after .glb, build directory, or image")
    df_p.add_argument("--out", default=None, help="optional output visual diff sheet PNG")
    df_p.add_argument("--blend", type=float, default=0.5, help="overlay blend factor 0..1 (0 disables overlay)")
    df_p.add_argument("--engine", default="eevee", help="render engine when auto-rendering .glb inputs without existing renders/: eevee, cycles, workbench (default eevee)")
    df_p.add_argument("--size", type=int, default=512, help="per-panel render size in pixels when auto-rendering .glb inputs without existing renders/ (default 512)")
    df_p.add_argument("--front", default="+y", help="asset front axis when auto-rendering .glb inputs without existing renders/: +y, -y, plus-y, minus-y (default +y)")
    df_p.add_argument("--json", action="store_true", help="print JSON output")

    n = sub.add_parser("new", parents=[sub_common], help="start a collection: one asset you want, in rounds")
    n.add_argument("collection")
    n.add_argument("--family", required=True)
    n.add_argument("--ask", required=True, help="what was asked for, in the person's words")

    br = sub.add_parser("brief", parents=[sub_common], help="prompt-ready packet: style bible, budgets, parts, feedback, next commands")
    br.add_argument("collection")
    br.add_argument("--round", type=int)
    br.add_argument("--json", action="store_true")

    r = sub.add_parser("round", parents=[sub_common], help="open, build, fix, drop or submit a round")
    rs = r.add_subparsers(dest="action", required=True)
    rn = rs.add_parser("new", parents=[sub_common], help="open the next round from recipe files, then build it")
    rn.add_argument("collection")
    rn.add_argument("recipes", nargs="+", help="one recipe per variant; each may carry brief and lineage")
    rn.add_argument("--brief", required=True, help="what this round tries, in one or two lines")
    rn.add_argument("--no-build", action="store_true")
    rn.add_argument("--no-render", action="store_true", help="numbers only, no Blender")
    rb = rs.add_parser("build", parents=[sub_common], help="(re)build a round's variants in parallel")
    rb.add_argument("collection")
    rb.add_argument("--round", type=int)
    rb.add_argument("--only", nargs="+", help="variant ids")
    rb.add_argument("--no-render", action="store_true", help="numbers only, no Blender")
    rf = rs.add_parser("fix", parents=[sub_common], help="replace one variant's recipe and rebuild it")
    rf.add_argument("collection")
    rf.add_argument("variant")
    rf.add_argument("recipe")
    rf.add_argument("--no-render", action="store_true", help="numbers only, no Blender")
    rd = rs.add_parser("drop", parents=[sub_common], help="take a variant out of an unsubmitted round")
    rd.add_argument("collection")
    rd.add_argument("variant")
    rsub = rs.add_parser("submit", parents=[sub_common], help="send a round for review (every variant must pass)")
    rsub.add_argument("collection")
    rsub.add_argument("--round", type=int)

    s = sub.add_parser("status", parents=[sub_common], help="collections and their rounds")
    s.add_argument("collection", nargs="?")

    f = sub.add_parser("feedback", parents=[sub_common], help="the last reviewed round, ready to plan the next from")
    f.add_argument("collection")
    f.add_argument("--round", type=int)
    f.add_argument("--json", action="store_true")

    ex = sub.add_parser("export", parents=[sub_common], help="copy 'use' variants + manifest.json to an export folder")
    ex.add_argument("collection")
    ex.add_argument("--out", help="destination folder (default: family export_dir or <catalog>/<collection>/export)")
    ex.add_argument("--close", action="store_true", help="mark the collection status = done")

    v = sub.add_parser("review", parents=[sub_common], help="open the review page")
    v.add_argument("--port", type=int, default=DEFAULT_PORT)
    v.add_argument("--as", dest="reviewer", default=os.environ.get("FOUNDRY_REVIEWER", ""))
    v.add_argument("--dir", dest="direct_dir", default=None, help="preview an animation/rig output folder directly")
    v.add_argument("--no-open", action="store_true")

    rg = sub.add_parser("rig", parents=[sub_common], help="build a procedural humanoid rig .glb from a spec",
                        epilog=RIG_EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    rg.add_argument("spec")
    rg.add_argument("--out", required=True, help="output folder for rig.glb and renders")
    rg.add_argument("--no-render", action="store_true", help="skip workbench renders")
    rg.add_argument("--rom", action="store_true", help="also render 6-pose Range-of-Motion skinning stress sheet (rom_sheet.png)")

    cr = sub.add_parser(
        "concept-rig",
        parents=[sub_common],
        help="build a rigged universal-skeleton .glb from a 2D concept image and/or sculpted mesh",
    )
    cr.add_argument("image", nargs="?", default=None, help="front-facing A-pose concept image (.png/.jpg)")
    cr.add_argument("--mesh", default=None, help="existing sculpted 3D mesh .glb (skips local GPU image-to-3D)")
    cr.add_argument("--spec", default=None, help="optional JSON spec file (proportions, target_tris, etc.)")
    cr.add_argument("--name", default=None, help="output character name (default: input file stem)")
    cr.add_argument("--out", required=True, help="output folder for rig.glb, albedo.png and turnaround.png")
    cr.add_argument("--height", type=float, default=None, help="override character height in metres (default 1.82)")
    cr.add_argument("--target-tris", type=int, default=None, help="triangle budget after decimation (default 8500)")
    cr.add_argument("--steps", type=int, default=None, help="diffusion steps for local GPU 3D generation (default 20)")
    cr.add_argument("--octree", type=int, default=None, help="marching-cubes octree resolution (default 300)")
    cr.add_argument("--gpu-python", default=os.environ.get("FOUNDRY_GPU_PYTHON"), help="CUDA venv python for [gen3d]")
    cr.add_argument("--no-render", action="store_true", help="skip studio turnaround renders")

    an = sub.add_parser("anim", parents=[sub_common], help="bake poses, cycles and additive clips onto a rig",
                        epilog=ANIM_EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    an.add_argument("spec")
    an.add_argument("--out", default=None, help="output folder for animations.glb, preview.glb and anim_sheet.png (required unless --check)")
    an.add_argument("--check", action="store_true", help="validate and expand spec in pure Python without launching Blender")
    an.add_argument("--rig", default=None, help="override rig .glb path from spec")
    an.add_argument("--no-render", action="store_true", help="skip motion strip renders")
    an.add_argument("--frames-per-strip", type=int, default=6, help="frames rendered per clip strip")
    an.add_argument("--views", default="3/4", help="comma-separated strip views: 3/4, side, front (e.g. 3/4,side)")
    an.add_argument("--still-frame", type=int, default=None, help="also render an EEVEE studio still of frame N to pose.png")
    an.add_argument("--still-size", type=int, default=1024, help="pixel size for --still-frame pose.png (default 1024)")

    ac = sub.add_parser("anim-check", parents=[sub_common], help="verify animations.glb compatibility against a rig.glb (no Blender)")
    ac.add_argument("rig_glb", help="target rig .glb")
    ac.add_argument("anim_glb", help="exported animations .glb")
    ac.add_argument("--json", action="store_true")

    asm_p = sub.add_parser("assemble", parents=[sub_common], help="combine a rig .glb and built attachments into one skinned model.glb")
    asm_p.add_argument("manifest", help="JSON manifest naming rig and attachments")
    asm_p.add_argument("--out", required=True, help="output folder for model.glb and turnaround.png")
    asm_p.add_argument("--no-render", action="store_true", help="skip turnaround renders")

    st = sub.add_parser("style", parents=[sub_common], help="style contract, readiness gate and golden anchors")
    sts = st.add_subparsers(dest="style_action", required=True)
    sti = sts.add_parser("init", parents=[sub_common], help="scaffold a templated style.toml contract")
    sti.add_argument("--out", default=None, help="output path (default: profile [style].contract or <root>/style.toml)")
    sti.add_argument("--required", nargs="+", default=None, help="families requiring golden anchors")
    sti.add_argument("--force", action="store_true", help="overwrite an existing contract")
    stst = sts.add_parser("status", parents=[sub_common], help="check whether style contract and required anchors are locked")
    stst.add_argument("--json", action="store_true")
    sta = sts.add_parser("anchor", parents=[sub_common], help="lock a catalog variant as a family's golden anchor")
    sta.add_argument("family")
    sta.add_argument("collection")
    sta.add_argument("variant")
    sta.add_argument("--out", default=None, help="destination folder (default: <root>/anchors/<family>)")

    ev = sub.add_parser("eval", parents=[sub_common], help="run style & diversity evals on a round (auto-approves eval-tier families)")
    ev.add_argument("collection")
    ev.add_argument("--round", type=int)
    ev.add_argument("--auto-approve", action="store_true", help="mark passing variants 'use' and close review (approval = 'eval' families only)")
    ev.add_argument("--critic-cmd", default=None, help="optional external vision critic command (overrides style.toml)")
    ev.add_argument("--json", action="store_true")

    bn = sub.add_parser("bench", help="run blind A/B benchmark suites (prepare, run, score, report)",
                        description=bench_cli.DESCRIPTION)
    bench_cli.add_arguments(bn)

    args = ap.parse_args(argv)
    if args.cmd == "bench":
        return bench_cli.run_args(args, prog="foundry bench")
    commands = {"build": cmd_build, "check": cmd_check, "parts": cmd_parts, "doctor": cmd_doctor, "guide": cmd_guide,
                "compare": cmd_compare, "lineup": cmd_lineup, "diff": cmd_diff, "new": cmd_new, "brief": cmd_brief,
                "round": cmd_round, "status": cmd_status, "feedback": cmd_feedback,
                "export": cmd_export, "review": cmd_review, "rig": cmd_rig, "concept-rig": cmd_concept_rig,
                "anim": cmd_anim, "anim-check": cmd_anim_check, "assemble": cmd_assemble, "style": cmd_style, "eval": cmd_eval}
    try:
        profile = prof.load(args.profile)
        return commands[args.cmd](args, profile)
    except KeyError as e:
        print(f"error: missing key {e}")
        return 1
    except (CatalogError, rec.RecipeError, blender_run.BlenderMissing, FileExistsError, FileNotFoundError, OSError, ValueError) as e:
        print(f"error: {e}")
        return 1


def unique_build_dirs(base: Path, items: list[tuple[dict, Path]]) -> list[Path]:
    """Assign collision-safe, case-insensitively unique build subdirectories under `base`."""
    return builder.unique_build_dirs(base, items)


def cmd_build(args, profile) -> int:
    overrides = {
        "smooth": args.smooth,
        "smooth_angle": args.smooth_angle,
        "bevel": args.bevel,
        "bake": args.bake,
        "bake_size": args.bake_size,
        "bake_samples": args.bake_samples,
        "rig": str(Path(args.rig).resolve()) if args.rig else None,
        "skin_mode": args.skin_mode,
        "skin_bone": args.skin_bone,
    }
    if len(args.recipes) == 1:
        rp = Path(args.recipes[0])
        recipe = rec.load(rp)
        out = Path(args.out) if args.out else profile.catalog / "scratch" / str(recipe.get("name", rp.stem))
        report = builder.build(
            recipe,
            out,
            profile,
            render=not args.no_render,
            bake_overrides=overrides,
            export_only=args.export_only,
            mockup=args.mockup,
        )
        print(summary(report, out))
        return 0 if report["ok"] else 1

    loaded = [(rec.load(rp), Path(rp)) for rp in args.recipes]
    base = Path(args.out) if args.out else profile.catalog / "scratch"
    sub_dirs = unique_build_dirs(base, loaded)
    jobs = [(recipe, sub_out) for (recipe, _), sub_out in zip(loaded, sub_dirs)]
    reports = builder.build_many(
        jobs,
        profile,
        render=not args.no_render,
        bake_overrides=overrides,
        export_only=args.export_only,
        mockup=args.mockup,
    )
    for rep, sub_out in zip(reports, sub_dirs):
        print(summary(rep, sub_out))

    total_n = len(reports)
    ok_n = sum(1 for rep in reports if rep.get("ok"))
    tpms = [
        float(rep["stats"]["tris_per_m"])
        for rep in reports
        if rep.get("ok") and (rep.get("stats") or {}).get("tris_per_m", 0) > 0
    ]
    if tpms:
        mean_tpm, cv = lineuper.tri_density_summary(tpms)
        print(f"set summary: {total_n} assets | mean={mean_tpm:.1f}/m | tri_density_cv={cv:.4f} | passed: {ok_n}/{total_n}")
    else:
        print(f"set summary: {total_n} assets | mean=n/a | tri_density_cv=n/a | passed: {ok_n}/{total_n}")
    return 0 if ok_n == total_n else 1


def summary(report: dict, out: Path) -> str:
    lines = []
    st = report.get("stats")
    head = "PASS" if report["ok"] else "FAIL"
    if st:
        tpm = f" ({st['tris_per_m']:.0f}/m)" if (st.get("tris_per_m") or 0) > 0 else ""
        lines.append(f"{head} {report['name']}: {st['tris']} tris{tpm}, {' x '.join(f'{v:.2f}' for v in st['size'])} m, "
                     f"{report['seconds']} s, hash {st['mesh_hash']}")
    else:
        lines.append(f"{head} {report.get('name')}")
    for r in report.get("rules", []):
        if not r["ok"]:
            lines.append(f"  rule {r['rule']}: {r['value']} (limit {r['limit']}) -> {r.get('fix', '')}")
    for e in report.get("errors", []):
        lines.append(f"  error: {e}")
    for w in report.get("warnings", []):
        lines.append(f"  warning: {w}")
    lines.append(f"  out: {out}")
    if report.get("sheet"):
        lines.append(f"  look: {out / report['sheet']}")
    return "\n".join(lines)


def cmd_check(args, profile) -> int:
    specs = registry.load(profile.parts)
    bad = 0
    for path in args.recipes:
        try:
            errors = rec.check(rec.load(path), specs)
        except (rec.RecipeError, FileNotFoundError, OSError) as e:
            errors = [str(e)]
        print(f"{'ok  ' if not errors else 'FAIL'} {path}")
        for e in errors:
            print(f"  {e}")
        bad += bool(errors)
    return 1 if bad else 0


def cmd_parts(args, profile) -> int:
    specs = registry.load(profile.parts)
    if args.name and args.name not in specs:
        raise ValueError(f"unknown part {args.name!r}; known: {sorted(specs)}")
    chosen = [specs[args.name]] if args.name else [specs[k] for k in sorted(specs)]
    if args.json:
        print(json.dumps([s.describe() for s in chosen], indent=1))
        return 0
    if args.brief:
        for s in chosen:
            params = ", ".join(f"{p.name}={json.dumps(p.default)}" for p in s.params)
            anchors = ", ".join(s.anchors.keys())
            print(f"{s.name} ({s.family}): {params} | anchors: {anchors}")
        return 0
    for s in chosen:
        print(f"{s.name} ({s.family}, region {s.region}): {s.doc}")
        for p in s.params:
            rng = "" if p.min is None and p.max is None else f" [{p.min if p.min is not None else ''}..{p.max if p.max is not None else ''}]"
            print(f"    {p.name} = {json.dumps(p.default)}{rng}  {p.doc}")
        print("    anchors: " + "; ".join(f"{k}: {v}" for k, v in s.anchors.items()))
        if s.frame:
            print("    axes: " + "; ".join(f"{a.name} along {a.along} -> {a.param}" for a in s.frame))
    return 0


def cmd_doctor(args, profile) -> int:
    print(f"profile: {profile.path or '(none: defaults)'}")
    print(f"catalog: {profile.catalog}")
    try:
        exe = blender_run.find(profile.blender)
        print(f"blender: {exe} ({blender_run.version(exe)})")
    except blender_run.BlenderMissing as e:
        print(f"blender: MISSING - {e}")
        return 1
    specs = registry.load(profile.parts)
    print(f"parts: {len(specs)} ({', '.join(sorted(specs))})")
    print(f"families: {', '.join(sorted(profile.families)) or '(none)'}")
    return 0


def cmd_guide(args, profile) -> int:
    print(guider.render_guide(profile, topic=args.topic), end="")
    return 0


def cmd_compare(args, profile) -> int:
    out = sheet_mod.compose_compare(
        Path(args.render),
        Path(args.reference),
        Path(args.out),
        blend=args.blend,
        stack=args.stack,
        crop_top=args.crop_top,
    )
    m = sheet_mod.compare_image_metrics(
        Path(args.reference),
        Path(args.render),
        crop_top_after=args.crop_top,
    )
    if args.json:
        print(json.dumps({"out": str(out), "mask_iou": m["mask_iou"], "rgb_l1": m["rgb_l1"]}))
    else:
        print(f"wrote comparison: {out} (mask_iou={m['mask_iou']:.4f}, rgb_l1={m['rgb_l1']:.4f})")
    return 0


def cmd_lineup(args, profile) -> int:
    try:
        res = lineuper.render_lineup(
            [Path(p) for p in args.inputs],
            Path(args.out) if args.out else None,
            size=args.size,
            engine=args.engine,
            gap_frac=args.gap,
            cols=args.cols,
            front=args.front,
            title=args.title,
            render=not args.no_render,
            check_bounds=not args.allow_bounds_drift,
            blender=profile.blender,
        )
    except RuntimeError as e:
        print(f"error: {e}")
        return 1
    if args.json:
        print(json.dumps(res, indent=1))
    else:
        print(lineuper.format_lineup_table(res["layout"]))
        if res.get("out"):
            print(f"wrote lineup sheet: {res['out']}")
    return 0


def cmd_diff(args, profile) -> int:
    try:
        res = lineuper.diff_assets(
            Path(args.before),
            Path(args.after),
            out_path=Path(args.out) if args.out else None,
            blend=args.blend,
            engine=args.engine,
            size=args.size,
            front=args.front,
            blender=profile.blender,
        )
    except RuntimeError as e:
        print(f"error: {e}")
        return 1
    if args.json:
        print(json.dumps(res, indent=1))
    else:
        print(lineuper.format_diff_summary(res))
    return 0


def cmd_new(args, profile) -> int:
    Catalog(profile.catalog).create(args.collection, args.family, args.ask)
    fam = profile.family(args.family)
    print(f"collection {args.collection} ({args.family}): first round {fam['round_first']} variants, "
          f"later rounds {fam['round_next']} (profile sizes; any number is fine)")
    print(f"  folder: {profile.catalog / args.collection}")
    return 0


def _round_n(cat: Catalog, name: str, n: int | None) -> int:
    nums = cat.rounds(name)
    if not nums:
        raise CatalogError(f"{name} has no rounds yet")
    return n if n is not None else nums[-1]


def cmd_brief(args, profile) -> int:
    data = rounds.brief(Catalog(profile.catalog), profile, args.collection, args.round)
    print(json.dumps(data, indent=1) if args.json else rounds.brief_text(data))
    return 0


def cmd_round(args, profile) -> int:
    cat = Catalog(profile.catalog)
    if args.action == "new":
        col = cat.collection(args.collection)
        recipes = []
        specs = registry.load(profile.parts)
        bad = 0
        for path in args.recipes:
            try:
                r = rec.load(path)
                errors = rec.check(r, specs)
                if r.get("family") and r["family"] != col["family"]:
                    errors.append(f"family is {r['family']!r}, expected {col['family']!r} for collection {args.collection!r}")
            except (rec.RecipeError, FileNotFoundError, OSError) as e:
                errors = [str(e)]
                r = None
            if errors:
                print(f"FAIL {path}")
                for e in errors:
                    print(f"  {e}")
                bad += 1
                continue
            r["lineage"] = r.get("lineage") or {}
            recipes.append(r)
        if bad:
            return 1
        data = cat.new_round(args.collection, args.brief, recipes)
        print(f"{args.collection} round {data['n']}: {', '.join(data['variants'])}")
        if args.no_build:
            return 0
        return _build(cat, profile, args.collection, data["n"], None, render=not args.no_render)
    if args.action == "build":
        return _build(cat, profile, args.collection, _round_n(cat, args.collection, args.round), args.only,
                      render=not args.no_render)
    if args.action == "fix":
        specs = registry.load(profile.parts)
        rounds.replace_recipe(cat, args.collection, args.variant, rec.load(args.recipe), specs=specs)
        return _build(cat, profile, args.collection, parse_round(args.variant), [args.variant],
                      render=not args.no_render)
    if args.action == "drop":
        data = cat.drop(args.collection, args.variant)
        print(f"dropped {args.variant}; round {data['n']}: {', '.join(data['variants'])}")
        return 0
    n = _round_n(cat, args.collection, args.round)
    cat.submit(args.collection, n)
    print(f"{args.collection} round {n} is ready for review: foundry review")
    hook = rounds.notify(profile, "ready", args.collection, n)
    if hook:
        print(f"  {hook}")
    return 0


def _build(cat: Catalog, profile, name: str, n: int, only, render: bool = True) -> int:
    reports = rounds.build_round(cat, profile, name, n, only, render=render)
    for r in reports:
        st = r.get("stats") or {}
        failed = [x["rule"] for x in r.get("rules", []) if not x["ok"]]
        print(f"  {'PASS' if r['ok'] else 'FAIL'} {r['id']}: {st.get('tris', '?')} tris"
              + (f"; failed {', '.join(failed)}" if failed else "")
              + ("".join(f"; {e[:200]}" for e in r.get("errors", []))))
    round_sheet = cat.round_dir(name, n) / "round_sheet.png"
    if round_sheet.is_file():
        print(f"  round sheet: {round_sheet}")
    print(f"  sheets: {cat.round_dir(name, n) / '<id>' / 'sheet.png'}  (read every one before submitting)")
    return 0 if all(r["ok"] for r in reports) else 1


def cmd_export(args, profile) -> int:
    cat = Catalog(profile.catalog)
    col = cat.collection(args.collection)
    fam = profile.family(col["family"])
    if args.out:
        out_dir = Path(args.out)
    elif fam.get("export_dir"):
        out_dir = (profile.root / fam["export_dir"] / args.collection).resolve()
    else:
        out_dir = (profile.catalog / args.collection / "export").resolve()
    manifest = cat.export(args.collection, out_dir, close=args.close)
    vids = ", ".join(v["id"] for v in manifest["variants"])
    print(f"exported {len(manifest['variants'])} variant(s) from {args.collection}: {vids}")
    print(f"  out: {out_dir}")
    print(f"  manifest: {out_dir / 'manifest.json'}")
    if args.close:
        print("  status: done")
    return 0


def cmd_status(args, profile) -> int:
    cat = Catalog(profile.catalog)
    names = [args.collection] if args.collection else cat.names()
    if not names:
        print(f"no collections in {profile.catalog}")
    for name in names:
        print(rounds.status_text(cat, name))
    return 0


def cmd_feedback(args, profile) -> int:
    fb = rounds.feedback(Catalog(profile.catalog), args.collection, args.round)
    print(json.dumps(fb, indent=1) if args.json else rounds.feedback_text(fb))
    return 0


def cmd_rig(args, profile) -> int:
    spec_path = Path(args.spec)
    spec = json.loads(spec_path.read_text(encoding="utf-8-sig"))
    out = Path(args.out)
    rep = rigger.build_rig(spec, out, profile=profile, render=not args.no_render, rom=bool(args.rom))
    print(f"PASS {rep['name']}: {rep['bone_count']} bones, {rep['tris']} tris, reach {rep['arm_reach_m']:.2f} m, hash {rep['skeleton_hash']}")
    print(f"  out: {out / 'rig.glb'}")
    if "rom_sheet.png" in rep.get("files", []):
        print(f"  rom: {out / 'rom_sheet.png'}")
    return 0


def cmd_concept_rig(args, profile) -> int:
    spec: dict = {}
    if args.spec:
        spec = json.loads(Path(args.spec).read_text(encoding="utf-8-sig"))
    if args.image:
        spec["image"] = args.image
    if args.mesh:
        spec["mesh"] = args.mesh
    if args.name:
        spec["name"] = args.name
    if args.height is not None:
        props = dict(spec.get("proportions") or {})
        props["height"] = args.height
        spec["proportions"] = props
    if args.target_tris is not None:
        spec["target_tris"] = args.target_tris
    if args.steps is not None:
        spec["steps"] = args.steps
    if args.octree is not None:
        spec["octree"] = args.octree
    if args.gpu_python:
        spec["gpu_python"] = args.gpu_python
    out = Path(args.out)
    rep = rigger.build_from_concept(spec, out, profile=profile, render=not args.no_render)
    print(f"PASS {rep['name']}: {rep['bone_count']} bones, {rep['tris']} tris, reach {rep['arm_reach_m']:.2f} m")
    print(f"  out: {out / 'rig.glb'}")
    if "turnaround.png" in rep.get("files", []):
        print(f"  look: {out / 'turnaround.png'}")
    return 0


def cmd_anim(args, profile) -> int:
    spec_path = Path(args.spec).resolve()
    spec = json.loads(spec_path.read_text(encoding="utf-8-sig"))
    if args.check:
        rep = animator.check_anim_spec(spec, base_dir=spec_path.parent, rig_override=args.rig)
        print(f"PASS {rep['name']}: {len(rep['clips'])} clips ({rep['fps']} fps, {len(rep['poses'])} pose presets)")
        if not rep["rig_exists"]:
            if args.rig:
                print(f"  warning: rig not found at {rep['rig']} (from --rig, resolved relative to CWD)")
            else:
                print(f"  warning: rig not found at {rep['rig']} (note: 'rig' resolves relative to spec dir {spec_path.parent}, not CWD)")
        for c in rep["clips"]:
            ev_n = len(c["events"])
            ev_txt = f", {ev_n} event{'s' if ev_n != 1 else ''}" if ev_n else ""
            rm_txt = f", {c['root_motion']}" if c["root_motion"] != "in_place" else ""
            print(f"  - {c['name']} [{c['kind']}] {c['frames']}f ({c['duration_s']:.2f}s{ev_txt}{rm_txt})")
        return 0
    if not args.out:
        raise ValueError("foundry anim requires --out <dir> (or pass --check for pure-Python validation)")
    out = Path(args.out)
    views = [v.strip() for v in str(args.views).split(",") if v.strip()]
    rep = animator.bake_animations(
        spec,
        out,
        profile=profile,
        base_dir=spec_path.parent,
        rig_override=args.rig,
        render=not args.no_render,
        frames_per_strip=args.frames_per_strip,
        views=views,
        still_frame=args.still_frame,
        still_size=args.still_size,
    )
    print(f"PASS {rep['name']}: {len(rep['clips'])} clips in {rep['seconds']} s")
    for c in rep["clips"]:
        cf = f", peak@{c['contact_fraction']:.2f}" if c.get("contact_fraction") is not None else ""
        qa_w = (c.get("qa") or {}).get("qa_warnings") or []
        r_w = c.get("reach_warnings") or []
        w = f" ({len(r_w) + len(qa_w)} warn)" if (r_w or qa_w) else ""
        print(f"  - {c['name']} [{c['kind']}] {c['duration_s']:.2f}s{cf}{w}")
        for msg in qa_w:
            print(f"      QA: {msg}")
    print(f"  out: {out / 'animations.glb'}")
    if rep.get("sheet"):
        print(f"  look: {out / rep['sheet']}")
    for c in rep.get("clips") or []:
        if c.get("strip"):
            print(f"  strip: {out / c['strip']}")
    return 0


def cmd_anim_check(args, profile) -> int:
    rep = animator.check_anim_compatibility(Path(args.rig_glb), Path(args.anim_glb))
    if args.json:
        print(json.dumps(rep, indent=2))
        return 0 if rep["ok"] else 1
    status = "PASS" if rep["ok"] else "FAIL"
    print(f"{status} anim-check: {len(rep['clips'])} clip(s) vs {rep['rig_bone_count']} rig bones")
    for c in rep["clips"]:
        print(f"  - {c['name']}: {c['bones']} bones, {c['channels']} channels")
    for e in rep["errors"]:
        print(f"  ERROR: {e}")
    for w in rep["warnings"]:
        print(f"  WARN: {w}")
    return 0 if rep["ok"] else 1


def cmd_assemble(args, profile) -> int:
    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    out = Path(args.out)
    rep = assembler.assemble_character(
        manifest,
        out,
        profile=profile,
        base_dir=manifest_path.parent,
        render=not args.no_render,
    )
    print(f"PASS {rep['name']}: {rep['tris']} tris, {rep['bones']} bones, {rep['meshes']} meshes, "
          f"{rep['height_m']:.2f} m, {rep['seconds']} s ({rep['unweighted_verts']} unweighted)")
    print(f"  out: {out / 'model.glb'}")
    if rep.get("sheet"):
        print(f"  look: {out / rep['sheet']}")
    return 0


def cmd_style(args, profile) -> int:
    if args.style_action == "init":
        out = Path(args.out) if args.out else (profile.style.get("contract") or (profile.root / "style.toml"))
        req = args.required or [k for k, v in profile.families.items() if v.get("approval", "human") == "human"] or None
        written = styler.init_contract(out, required_families=req, force=args.force)
        print(f"wrote style contract template: {written}")
        if not profile.style.get("contract"):
            try:
                rel = written.resolve().relative_to(profile.root).as_posix()
            except ValueError:
                rel = str(written)
            print(f'  next: add `contract = "{rel}"` under [style] in your profile.toml, fill TODOs, then run `foundry style status`')
        else:
            print("  next: fill every TODO, lock required golden anchors, then run `foundry style status`")
        return 0
    cat = Catalog(profile.catalog)
    if args.style_action == "status":
        rep = styler.readiness(profile, cat)
        print(json.dumps(rep, indent=1) if args.json else styler.status_text(rep))
        return 0 if rep["ready"] else 1
    res = styler.lock_anchor(cat, profile, args.family, args.collection, args.variant,
                             out_dir=Path(args.out) if args.out else None)
    print(f"locked golden anchor for {res['family']}: {res['ref']} ({', '.join(res['files'])})")
    if res["updated_contract"]:
        print(f"  updated: {profile.style['contract']}")
    else:
        print(f'  tip: add `anchor = "{res["ref"]}"` under [family.{res["family"]}] or wire [style].contract')
    return 0


def cmd_eval(args, profile) -> int:
    cat = Catalog(profile.catalog)
    rep = styler.evaluate_round(
        cat, profile, args.collection, n=args.round,
        auto_approve=args.auto_approve, critic_cmd=args.critic_cmd,
    )
    print(json.dumps(rep, indent=1) if args.json else styler.eval_text(rep))
    if args.auto_approve:
        return 0 if rep["passed"] else 1
    return 0 if rep["ok"] else 1


def cmd_review(args, profile) -> int:
    import webbrowser

    from .review.server import serve

    direct = Path(args.direct_dir).resolve() if args.direct_dir else None
    if direct is not None and not direct.is_dir():
        raise FileNotFoundError(f"preview directory not found: {direct}")
    server = serve(Catalog(profile.catalog), profile, args.port, args.reviewer, direct_dir=direct)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"review page: {url}  (Ctrl+C to stop)")
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
