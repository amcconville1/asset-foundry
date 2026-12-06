"""`foundry bench <suite.toml> <step> --out <dir>` (also `python -m foundry.bench ...`)

Steps, in order: `prepare` (run folders), `run` (the agents), `score` (measure, then blind
judging), `report` (the table and one ledger line). Each step reads what the one before
wrote under --out, so a step can be redone on its own.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import shutil
from datetime import date
from pathlib import Path

from .. import blender_run
from . import judge, measure, report, runner, suite as suites, usage

FOUNDRY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROG = "python -m foundry.bench"
DESCRIPTION = __doc__.split("\n\n")[1]
RIGGED_VIEWS = ["front", "threeq", "back", "clay_threeq", "posed"]   # cases whose limits ask for skinning
STATIC_VIEWS = ["front", "threeq", "side", "back", "clay_threeq"]
ANIM_VIEWS_3Q = [f"anim_f{i:02d}" for i in range(6)]
ANIM_VIEWS_SIDE = [f"anim_side_f{i:02d}" for i in range(6)]


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _runs(out: Path) -> list[dict]:
    index = out / "run_index.json"
    if not index.is_file():
        raise FileNotFoundError(f"{index} not found; run the `prepare` step first")
    return _read(index)["runs"]


def step_prepare(s: dict, out: Path, args, *, prog: str = DEFAULT_PROG) -> int:
    made = suites.prepare(s, out)
    print(f"{s['name']}: {len(suites.matrix(s))} run(s), {len(made)} new folder(s) under {out / 'runs'}")
    for run in made:
        print(f"  {run['id']}")
    print(f"  next: {prog} {args.suite} run --out {out}")
    return 0


def step_run(s: dict, out: Path, args, *, prog: str = DEFAULT_PROG) -> int:
    jobs = [(r["id"], suites.command(s, r, out, FOUNDRY_ROOT), out / "runs" / r["id"],
             s["agents"][r["agent"]]["timeout_min"] * 60)
            for r in _runs(out) if (not args.only or r["id"] in args.only)
            and (not args.agents or r["agent"] in args.agents)]
    for t in runner.run_all(jobs, out / "logs", args.parallel):
        print(f"  {t['id']}: {t['seconds'] / 60:.1f} min, exit {t['exit']}{' (timed out)' if t['timed_out'] else ''}")
    print(f"  next: {prog} {args.suite} score --out {out}")
    return 0


def score_run(s: dict, out: Path, run: dict, blender: str | None) -> dict:
    """Everything known about one run without a judge: cost, timing, the model's stats and limits."""
    log = out / "logs"
    row = dict(run)
    row["agent_family"] = s["agents"][run["agent"]].get("family", "")
    row["usage"] = usage.parse(s["agents"][run["agent"]]["transcript"], log / f"{run['id']}.jsonl",
                               suites.forbidden_text(s, run["arm"], FOUNDRY_ROOT))
    timing = log / f"{run['id']}.timing.json"
    row["timing"] = _read(timing) if timing.is_file() else None
    run_dir = out / "runs" / run["id"]
    row["friction"] = usage.friction(run_dir / s["notes"])
    if s.get("mode", "single") != "single":
        return _score_items(s, out, run, row, blender)
    glb = run_dir / s["deliverable"]
    row["delivered"], row["limits"], row["stats"], row["error"] = glb.is_file(), [], None, None
    keep_region = s["cases"][run["case"]].get("keep_region")
    start = s.get("start_from")
    frame = r1_scores = None
    if start is not None:  # a revision: round 1's cost, and its framing so the two rounds line up
        row["r1_id"], row["r1_cost_usd"] = run["id"], None
        r1_results = start / "results.json"
        if r1_results.is_file():
            r1_row = next((r for r in _read(r1_results).get("rows", []) if r.get("id") == run["id"]), None)
            row["r1_cost_usd"] = ((r1_row or {}).get("usage") or {}).get("cost_usd")
        r1_scores = start / "scores" / run["id"]
        frame = r1_scores / "stats.json"
    row["preservation"] = None
    needed = ([frame] + ([r1_scores / f"{v}.png" for v in measure.REVISE_VIEWS] if keep_region else [])) if frame else []
    if row["delivered"] and blender and any(not p.is_file() for p in needed):
        # never fall back to round 2's own framing: the two rounds would not line up
        row["delivered"], row["error"] = False, f"missing round-1 frame/views at {r1_scores}"
    elif row["delivered"] and blender:
        try:
            score_dir = out / "scores" / run["id"]
            stats_path = score_dir / "stats.json"
            cached = _read(stats_path) if stats_path.is_file() and stats_path.stat().st_mtime >= glb.stat().st_mtime else None
            if cached is not None and (cached.get("framed_from") != (str(frame) if frame else None)
                                       or (frame and frame.stat().st_mtime > stats_path.stat().st_mtime)):
                cached = None  # framed on something else, or round 1 was measured again since
            if cached is not None and "mesh_checks" in cached:
                row["stats"] = cached  # measured already, by this version of the checks, and the model has not changed
            else:
                row["stats"] = measure.measure(blender, glb, score_dir, frame=frame)
            row["limits"] = measure.check_limits(row["stats"], s["cases"][run["case"]]["limits"])
            if keep_region:
                row["preservation"] = measure.revise_checks(r1_scores, score_dir, keep_region, _read(frame))
        except RuntimeError as e:
            row["delivered"], row["error"] = False, str(e)
    elif not row["delivered"]:
        row["error"] = f"no {s['deliverable']}"
    truth = s["cases"][run["case"]].get("truth_dir")
    row["truth_iou"] = measure.truth_silhouette_iou(out / "scores" / run["id"], truth) if truth else None
    row["limits_ok"] = row["delivered"] and all(c["ok"] for c in row["limits"])
    return row


def _measure_cached(blender: str, glb: Path, score_dir: Path) -> dict:
    """The model's stats, measured again only when the model is newer or the checks are older."""
    stats_path = score_dir / "stats.json"
    if stats_path.is_file() and stats_path.stat().st_mtime >= glb.stat().st_mtime:
        cached = _read(stats_path)
        if "mesh_checks" in cached:
            return cached
    return measure.measure(blender, glb, score_dir)


def _score_items(s: dict, out: Path, run: dict, row: dict, blender: str | None) -> dict:
    """A set or variants run: every delivered model measured on its own and checked against the
    case's limits, then the set's consistency or the variants' distinctness."""
    case = s["cases"][run["case"]]
    run_dir = out / "runs" / run["id"]
    patterns, need = case["deliverables"], suites.needed(case)
    try:
        glbs = measure.expand_deliverables(run_dir, patterns)
        row["error"] = None
    except ValueError as e:
        glbs, row["error"] = [], str(e)
    items = []
    for idx, glb in enumerate(glbs):
        score_dir = out / "scores" / run["id"] / f"item_{idx:02d}"
        item = {"path": glb.relative_to(run_dir.resolve()).as_posix(), "score_dir": f"item_{idx:02d}",
                "stats": None, "limits": [], "limits_ok": False}
        if blender:
            try:
                item["stats"] = _measure_cached(blender, glb, score_dir)
                item["limits"] = measure.check_limits(item["stats"], case["limits"])
                item["limits_ok"] = all(c["ok"] for c in item["limits"])
            except RuntimeError as e:
                item["error"] = str(e)
        items.append(item)
    row["items"], row["limits"], row["preservation"], row["truth_iou"] = items, [], None, None
    row["delivered"] = len(items) >= need
    if not row["delivered"] and row["error"] is None:
        row["error"] = f"delivered {len(items)}/{need} items for {patterns}"
    row["limits_ok"] = row["delivered"] and all(it["limits_ok"] for it in items)
    measured = [it for it in items if it["stats"]]
    row["stats"] = {"items": len(items), "tris": sum(it["stats"].get("tris", 0) for it in measured)} if measured else None
    dirs = [out / "scores" / run["id"] / it["score_dir"] for it in items]
    if s["mode"] == "set":
        row["set_metrics"] = {**measure.set_consistency(dirs, [it["stats"] for it in items]),
                              "floor_passed": row["limits_ok"], "quality_checked": False}
    else:
        row["variant_metrics"] = {**measure.variant_distinctness(dirs, [it["limits_ok"] for it in items],
                                                                 iou_max=s.get("distinct_iou_max", 0.85)),
                                  "floor_passed": row["limits_ok"], "quality_checked": False}
    return row


def apply_quality_floor(row: dict, mode: str, quality_floor: float, *, distinct_iou_max: float = 0.85) -> None:
    """After judging: a run whose judged quality is under the floor keeps none of its set
    consistency or variant distinctness, so poor models cannot buy a good score there.
    `distinct_iou_max` is the threshold the variant metrics were computed with (kept for the record)."""
    key = {"set": "set_metrics", "variants": "variant_metrics"}.get(mode)
    metrics = row.get(key) if key else None
    if metrics is None:
        return
    q = (row.get("judged") or {}).get("quality")
    if q is None:
        return
    metrics["quality_checked"] = True
    metrics["quality_floor"] = quality_floor
    if mode == "variants":
        metrics["distinct_iou_max"] = distinct_iou_max
    if q < quality_floor:
        metrics["floor_passed"] = False
        if mode == "variants":
            metrics["distinct_valid"], metrics["kept_indices"] = 0, []


def judge_case(s: dict, out: Path, case: str, rows: list[dict]) -> dict[str, dict]:
    """Blind passes over one case's delivered runs. Returns {run_id: judged}."""
    ids = [r["id"] for r in rows if r["case"] == case and r["delivered"] and r["stats"]]
    cmds, named = s["judge"]["cmds"], s["judge"].get("judges") or []
    if not ids or not (cmds or named):
        return {}
    start = s.get("start_from")
    is_anim = bool(s["cases"][case]["limits"].get("min_clips")) and start is None
    fallback_views = RIGGED_VIEWS if s["cases"][case]["limits"].get("skinned") else STATIC_VIEWS
    views = (ANIM_VIEWS_3Q + ANIM_VIEWS_SIDE) if is_anim else fallback_views
    criteria = s["cases"][case]["criteria"] or s["judge"]["criteria"]
    row_items = {r["id"]: r.get("items") for r in rows if r["id"] in ids}  # a set or variants: one row per model
    if start is not None:  # a revision is judged as round 1 above round 2, the same views
        for rid in ids:
            missing = [v for v in fallback_views if not (start / "scores" / rid / f"{v}.png").is_file()]
            if missing:
                raise RuntimeError(f"{rid}: round-1 view(s) {missing} missing in {start / 'scores' / rid}; "
                                   "score round 1 with renders before judging round 2")
    passes = []
    for k in range(1, s["judge"]["passes"] + 1):
        labels = judge.blind(ids, seed=k)
        pdir = out / "judge" / case / f"pass{k}"
        strips = {}
        for letter, rid in labels.items():
            sdir = out / "scores" / rid
            if row_items.get(rid):
                n = len(row_items[rid])
                grid = [[sdir / it["score_dir"] / f"{v}.png" for v in fallback_views
                         if (sdir / it["score_dir"] / f"{v}.png").is_file()] for it in row_items[rid]]
                strips[letter] = judge.strip_rows(letter, [g for g in grid if g], pdir / f"{letter}.png",
                                                  cell_h=max(120, min(280, 1400 // max(n, 1))))
            elif start is not None:
                before = [start / "scores" / rid / f"{v}.png" for v in fallback_views]
                after = [sdir / f"{v}.png" for v in fallback_views]
                strips[letter] = judge.strip_rows(letter, [before, after], pdir / f"{letter}.png", cell_h=280)
            elif is_anim and (sdir / "anim_f00.png").is_file():
                row_3q = [sdir / f"{v}.png" for v in ANIM_VIEWS_3Q if (sdir / f"{v}.png").is_file()]
                row_sd = [sdir / f"{v}.png" for v in ANIM_VIEWS_SIDE if (sdir / f"{v}.png").is_file()]
                strips[letter] = judge.strip_rows(letter, [r for r in (row_3q, row_sd) if r], pdir / f"{letter}.png", cell_h=240)
            else:
                strips[letter] = judge.strip(letter, [sdir / f"{v}.png" for v in fallback_views], pdir / f"{letter}.png")
        source = s["cases"][case]["reference"]
        reference = pdir / f"reference{source.suffix}"  # beside the strips: the judge works in this folder
        shutil.copyfile(source, reference)
        judge.board([reference, *strips.values()], pdir / "board.png")
        # names this board's shuffle without naming any run, so a verdict kept outside (a person's)
        # can be told apart from one given on another board
        labels_sha = hashlib.sha256(json.dumps(labels, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        payload = {"case": case, "reference": reference.name, "criteria": criteria, "scale": "0-10",
                   "views": views, "candidates": {k_: v.name for k_, v in strips.items()}, "labels_sha": labels_sha}
        case_cfg = s["cases"][case]
        if start is not None:
            payload["mode"] = "revise"
            payload["rows"] = ["before", "after"]  # top row round 1, bottom row round 2
            for key in ("change", "keep", "note"):
                if text := (case_cfg.get(key) or "").strip():
                    payload[key] = text
        elif any(row_items.values()):
            payload["mode"] = s.get("mode")
            payload["rows"] = "one row per delivered model"
            payload["item_count"] = max(len(v) for v in row_items.values() if v)
            if text := (case_cfg.get("note") or "").strip():
                payload["note"] = text
        payload_path = pdir / "payload.json"
        labels_path = pdir / "labels.json"
        # a finished verdict is kept so a failed one can be redone alone, but only while it judged
        # these same candidates under these same letters and the same payload
        same_labels = labels_path.is_file() and _read(labels_path) == labels
        same_payload = payload_path.is_file() and _read(payload_path) == payload
        if not (same_labels and same_payload):  # verdicts on another board or rubric must never pass for this one's
            for old in pdir.glob("result*.json"):
                old.unlink()
        payload_path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        labels_path.write_text(json.dumps(labels, indent=1), encoding="utf-8")
        if not named:
            result_path = pdir / "result.json"
            if not result_path.is_file():
                result_path.write_text(json.dumps(judge.ask(_fill(s, cmds[(k - 1) % len(cmds)]), payload, pdir),
                                                  indent=1), encoding="utf-8")
            passes.append({"labels": labels, "result": _read(result_path)})
            continue
        for j in named:  # every judge scores every pass; one that fails or waits on a person is left out
            result_path = pdir / f"result_{j['name']}.json"
            if not result_path.is_file():
                try:
                    result = judge.ask(_fill(s, j["cmd"]), payload, pdir)
                except RuntimeError as err:
                    print(f"  judge: {case} pass{k} {j['name']}: {err}")
                    continue
                result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
            passes.append({"labels": labels, "result": _read(result_path), "judge": j["name"], "family": j["family"]})
    return judge.unblind(passes, criteria) if passes else {}


def _fill(s: dict, cmd: str) -> str:
    return cmd.replace("{suite}", str(s["root"])).replace("{foundry}", str(FOUNDRY_ROOT))


def step_score(s: dict, out: Path, args) -> int:
    blender = None if args.no_render else blender_run.find(None)
    started = [r for r in _runs(out) if (out / "logs" / f"{r['id']}.timing.json").is_file()
               or (out / "logs" / f"{r['id']}.jsonl").is_file()]  # runs not launched yet are not failures
    rows = [score_run(s, out, r, blender) for r in started]
    for case in s["cases"]:
        try:
            judged = {} if args.no_judge else judge_case(s, out, case, rows)
        except RuntimeError as e:
            print(f"  judge: {case}: {e}")
            judged = {}
        for r in rows:
            if r["case"] == case:
                r["judged"] = judged.get(r["id"])
                if s["judge"].get("judges") and r["judged"]:
                    r["judged"]["cross_family_quality"] = judge.cross_family_quality(r["judged"], r.get("agent_family", ""))
                apply_quality_floor(r, s.get("mode", "single"), s.get("quality_floor", 5.0),
                                    distinct_iou_max=s.get("distinct_iou_max", 0.85))
    (out / "results.json").write_text(json.dumps({"suite": s["name"], "rows": rows}, indent=1), encoding="utf-8")
    for r in rows:
        q = (r.get("judged") or {}).get("quality")
        bad = [c["check"] for c in r["limits"] if not c["ok"]]
        print(f"  {r['id']}: {'delivered' if r['delivered'] else 'NOT delivered (' + str(r['error']) + ')'}"
              + (f"; limits failed: {', '.join(bad)}" if bad else "") + (f"; quality {q}" if q is not None else "")
              + (f"; USED FORBIDDEN {r['usage']['forbidden']}" if r["usage"]["forbidden"] else ""))
    print(f"  results: {out / 'results.json'}")
    print(f"  look: {out / 'judge' / '<case>' / 'pass1' / 'board.png'}")
    return 0


def step_report(s: dict, out: Path, args) -> int:
    results = out / "results.json"
    if not results.is_file():
        raise FileNotFoundError(f"{results} not found; run the `score` step first")
    raw = _read(results)
    if args.publish:
        unsourced = [name for name, c in s["cases"].items() if not (c["reference"].parent / "SOURCE.md").is_file()]
        if unsourced:
            raise ValueError(f"--publish: case(s) {unsourced} have no SOURCE.md beside their reference image; "
                             "only references with a stated source and licence (e.g. CC0-1.0) can be published")
    rows = raw["rows"]
    text = report.markdown(s["name"], rows, s["baseline"])
    (out / "report.md").write_text(text, encoding="utf-8")
    print(text)
    if not args.no_ledger:
        ledger = s["ledger"] or out / "ledger.jsonl"
        report.append_ledger(ledger, s["name"], rows, s["baseline"], report.foundry_rev(FOUNDRY_ROOT))
        print(f"ledger: {ledger}")
    print(f"report: {out / 'report.md'}")
    if args.publish:
        publish(s, out, raw, Path(args.publish_dir).resolve() if args.publish_dir
                else FOUNDRY_ROOT / "docs" / "bench" / s["name"] / date.today().isoformat())
    return 0


def publish(s: dict, out: Path, raw: dict, pub: Path) -> None:
    """Scrubbed results.json and report.md, and the judges' boards: never models, logs or notes."""
    scrubbed = report.scrub_results(raw, root=FOUNDRY_ROOT)
    pub.mkdir(parents=True, exist_ok=True)
    (pub / "results.json").write_text(json.dumps(scrubbed, indent=1) + "\n", encoding="utf-8")
    (pub / "report.md").write_text(report.markdown(s["name"], scrubbed["rows"], s["baseline"]), encoding="utf-8")
    for case in s["cases"]:
        for board in sorted((out / "judge" / case).glob("pass*/board.png")):
            target = pub / "judge" / case / board.parent.name / "board.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(board, target)
    print(f"published: {pub}")


def add_arguments(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("suite", help="suite .toml")
    ap.add_argument("step", choices=["prepare", "run", "score", "report"])
    ap.add_argument("--out", required=True, help="folder for run folders, logs, scores and the report")
    ap.add_argument("--parallel", type=int, default=2, help="run: agents at once")
    ap.add_argument("--only", nargs="+", help="run: only these run ids")
    ap.add_argument("--agents", nargs="+", help="run: only these agents (others can be run later, or by someone else)")
    ap.add_argument("--no-render", action="store_true", help="score: skip Blender (cost numbers only)")
    ap.add_argument("--no-judge", action="store_true", help="score: skip the judge command")
    ap.add_argument("--no-ledger", action="store_true", help="report: don't append a ledger line")
    ap.add_argument("--publish", action="store_true",
                    help="report: also write scrubbed results.json, report.md and judge boards for the repo's docs "
                         "(every case needs a SOURCE.md beside its reference)")
    ap.add_argument("--publish-dir", help="report --publish: where to write (default docs/bench/<suite>/<today>)")
    return ap


def run_args(args, *, prog: str = DEFAULT_PROG) -> int:
    try:
        suite = suites.load(args.suite)
        out = Path(args.out).resolve()
        if args.step == "prepare":
            return step_prepare(suite, out, args, prog=prog)
        if args.step == "run":
            return step_run(suite, out, args, prog=prog)
        if args.step == "score":
            return step_score(suite, out, args)
        return step_report(suite, out, args)
    except (FileNotFoundError, ValueError, OSError, blender_run.BlenderMissing) as e:
        print(f"error: {e}")
        return 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog=DEFAULT_PROG, description=DESCRIPTION)
    add_arguments(ap)
    return run_args(ap.parse_args(argv), prog=DEFAULT_PROG)


if __name__ == "__main__":
    sys.exit(main())
