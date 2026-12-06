"""A benchmark suite (TOML): cases x arms x agents x repeats, laid out as run folders.

A case is a reference image and limits. An arm is the tooling an agent is told to use: a
brief appended to the shared task, files copied in, flags added to the agent command. An
agent is a command line. Every combination is one run: a folder holding TASK.md, the
reference and the arm's files, in which the agent works alone.

Mesh limits hold for any delivered .glb, whoever made it: `closed`, `outward_normals`,
`grounded`, `no_degenerate` and `single_part` are true/false (true asks for the check), and
`sockets` lists empty names the model must carry (`measure.mesh_stats` says what each means).

A case may set `truth_dir`, a folder (relative to the suite file) of ground-truth renders
scored as `truth_iou`, silhouette overlap view by view. They must be framed as the bench
renders the candidate (`blender_side/bench_job.py`): 800 x 1000 portrait, orthographic,
centred on the model's world bounding box (`centre = (lo + hi) / 2`) with
`ortho_scale = max(hi - lo) * 1.12 * 1.25`, camera on -Y looking at the front, and saved as
`front.png` (azimuth 0), `threeq.png` (35 deg, 8 deg up), `side.png` (90) and `back.png`
(180), with a transparent background or a white one. Views that are missing, or framed at
another aspect ratio, are skipped.

A revise suite measures round 2: `[suite] start_from` names the --out folder of an earlier
run of the same matrix (relative to the suite file). Each run starts with that run's
delivered model in `previous/<deliverable>` and its source files (every `.json`, `.toml` and
`.py` in the run folder, whichever arm made them) at the same relative paths in `previous/`,
and a case says what to `change` and what to `keep`. `keep_region` marks the
part that must not change, either as an image box `[x0, y0, x1, y1]` (0..1, origin top
left, used on every view) or as a box in the round-1 model's bounds
`[xmin, ymin, zmin, xmax, ymax, zmax]` (0..1 of `bbox_min`..`bbox_max`, Z up). Round 2 is
rendered with round 1's framing so the two line up pixel for pixel.
"""

from __future__ import annotations

import json
import os
import shutil
import tomllib
from pathlib import Path

TOP_KEYS = {"suite", "limits", "agents", "arms", "cases", "judge", "judges"}
SUITE_KEYS = {"name", "task", "repeats", "deliverable", "notes", "ledger", "baseline", "prompt",
              "start_from", "deliverables", "min_count", "mode", "quality_floor", "distinct_iou_max"}
AGENT_KEYS = {"cmd", "transcript", "timeout_min", "dir_flag", "family"}
ARM_KEYS = {"brief", "files", "flags", "dirs", "forbid"}
CASE_KEYS = {"reference", "limits", "task", "note", "criteria", "truth_dir",
             "change", "keep", "keep_region", "deliverables", "min_count"}
MODES = ("single", "set", "variants")
CHECK_LIMITS = ("closed", "outward_normals", "grounded", "no_degenerate", "single_part")
LIMIT_KEYS = {"max_tris", "min_height", "max_height", "skinned", "min_bones", "min_clips", "no_scale_tracks",
              *CHECK_LIMITS, "sockets"}
JUDGE_KEYS = {"cmd", "criteria", "passes"}
NAMED_JUDGE_KEYS = {"cmd", "family"}
TRANSCRIPTS = {"stream-json", "json-stats", "none"}
SOURCE_SUFFIXES = {".json", ".toml", ".py"}  # what a revise run gets of round 1, besides the model
SKIP_DIRS = {"__pycache__", ".git"}
DEFAULT_CRITERIA = ["silhouette", "proportions", "parts_present", "materials", "mesh_quality", "overall"]
DEFAULT_PROMPT = "Read TASK.md in this folder and carry out the task it describes."
FOUNDRY_ROOT = Path(__file__).resolve().parents[2]


def _keys(where: str, obj: dict, allowed: set[str]) -> None:
    bad = sorted(set(obj) - allowed)
    if bad:
        raise ValueError(f"{where}: unknown key(s) {bad}; allowed: {sorted(allowed)}")


def _need(where: str, obj: dict, key: str):
    if key not in obj:
        raise ValueError(f"{where}: missing {key!r}")
    return obj[key]


def _limits(where: str, limits: dict) -> dict:
    _keys(where, limits, LIMIT_KEYS)
    for key in CHECK_LIMITS:
        if key in limits and not isinstance(limits[key], bool):
            raise ValueError(f"{where} {key} = {limits[key]!r}: expected true or false")
    socks = limits.get("sockets")
    if socks is not None and (not isinstance(socks, list) or any(not isinstance(n, str) or not n.strip() for n in socks)):
        raise ValueError(f"{where} sockets = {socks!r}: expected a list of non-empty names, e.g. [\"grip\"]")
    return limits


def _keep_region(where: str, region) -> list[float]:
    """[x0, y0, x1, y1] (image, 0..1) or [xmin, ymin, zmin, xmax, ymax, zmax] (round-1 bounds, 0..1)."""
    ok = isinstance(region, list) and len(region) in (4, 6) and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) for v in region)
    if ok:
        vals = [float(v) for v in region]
        half = len(vals) // 2
        ok = all(0.0 <= vals[i] < vals[i + half] <= 1.0 for i in range(half))
    if not ok:
        raise ValueError(f"{where} keep_region = {region!r}: expected [x0, y0, x1, y1] (image box) or "
                         "[xmin, ymin, zmin, xmax, ymax, zmax] (box in round-1 bounds), every value 0..1 "
                         "and each min below its max")
    return vals


def _deliverables(where: str, value) -> list[str]:
    ok = isinstance(value, list) and value and all(isinstance(v, str) and v.strip() for v in value)
    if ok:
        for v in value:
            parts = Path(v.replace("\\", "/")).parts
            if Path(v).is_absolute() or v.startswith(("/", "\\")) or ".." in parts or (parts and ":" in parts[0]):
                ok = False
    if not ok:
        raise ValueError(f"{where} deliverables = {value!r}: expected a non-empty list of relative paths or glob "
                         "patterns inside the run folder (no '..', not absolute), e.g. [\"deliver/*.glb\"]")
    return list(value)


def _min_count(where: str, value) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{where} min_count = {value!r}: expected a whole number, 1 or more")
    return value


def _number(where: str, key: str, value, lo: float, hi: float, lo_open: bool, hi_open: bool) -> float:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    if ok:
        ok = (lo < value if lo_open else lo <= value) and (value < hi if hi_open else value <= hi)
    if not ok:
        span = f"{'(' if lo_open else '['}{lo}, {hi}{')' if hi_open else ']'}"
        raise ValueError(f"{where} {key} = {value!r}: expected a number in {span}")
    return float(value)


def _modes(head: dict, cases: dict) -> dict:
    """Check mode, deliverables and min_count across [suite] and the cases; return the suite-level values."""
    mode = head.get("mode", "single")
    if mode not in MODES:
        raise ValueError(f"[suite] mode = {mode!r}; allowed: {list(MODES)}")
    tables = [("[suite]", head)] + [(f"[cases.{n}]", c) for n, c in cases.items()]
    if mode == "single":
        for where, obj in tables:
            for key in ("deliverables", "min_count"):
                if key in obj:
                    raise ValueError(f"{where} {key}: only for mode = \"set\" or \"variants\"; a single-asset "
                                     "suite names its one model with [suite] deliverable")
    elif head.get("start_from"):
        raise ValueError(f"[suite] start_from cannot be combined with mode = {mode!r}; revisions take one model "
                         "(mode = \"single\")")
    out = {"mode": mode,
           "quality_floor": _number("[suite]", "quality_floor", head.get("quality_floor", 5.0), 0.0, 10.0, False, False),
           "distinct_iou_max": _number("[suite]", "distinct_iou_max", head.get("distinct_iou_max", 0.85),
                                       0.0, 1.0, True, True),
           "deliverables": _deliverables("[suite]", head["deliverables"]) if "deliverables" in head else None,
           "min_count": _min_count("[suite]", head["min_count"]) if "min_count" in head else None}
    for where, obj in tables[1:]:
        if "deliverables" in obj:
            _deliverables(where, obj["deliverables"])
        if "min_count" in obj:
            _min_count(where, obj["min_count"])
        if mode != "single" and not (obj.get("deliverables") or out["deliverables"]):
            raise ValueError(f"{where}: mode = {mode!r} needs deliverables, on [suite] or on the case, "
                             "e.g. deliverables = [\"deliver/*.glb\"]")
    return out


def _text(where: str, value) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{where} = {value!r}: expected text, e.g. \"claude\", \"gemini\" or \"human\"")
    return value


def _named_judges(tables: dict) -> list[dict]:
    """[judges.<name>] tables as [{"name", "cmd", "family"}], in file order."""
    out = []
    for name, j in tables.items():
        where = f"[judges.{name}]"
        if not isinstance(j, dict):
            raise ValueError(f"{where}: expected a table with cmd (and an optional family)")
        _keys(where, j, NAMED_JUDGE_KEYS)
        cmd = _need(where, j, "cmd")
        if not isinstance(cmd, str) or not cmd.strip():
            raise ValueError(f"{where} cmd = {cmd!r}: expected one command line (text)")
        out.append({"name": name, "cmd": cmd, "family": _text(f"{where} family", j.get("family", ""))})
    return out


def load(path: str | Path) -> dict:
    """Read and check a suite file. Paths in it are relative to the file."""
    path = Path(path).resolve()
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    root = path.parent
    _keys(str(path), data, TOP_KEYS)
    head = data.get("suite", {})
    _keys("[suite]", head, SUITE_KEYS)
    limits = _limits("[limits]", data.get("limits", {}))

    agents = {}
    for name, a in data.get("agents", {}).items():
        _keys(f"[agents.{name}]", a, AGENT_KEYS)
        kind = a.get("transcript", "none")
        if kind not in TRANSCRIPTS:
            raise ValueError(f"[agents.{name}] transcript = {kind!r}; allowed: {sorted(TRANSCRIPTS)}")
        agents[name] = {"cmd": _need(f"[agents.{name}]", a, "cmd"), "transcript": kind,
                        "timeout_min": float(a.get("timeout_min", 120)),
                        # how this agent's CLI is given an extra folder; {dir} is one of the arm's `dirs`
                        "dir_flag": a.get("dir_flag", ""),
                        # the model family (e.g. "claude"): judges of the same family are left out of x-family quality
                        "family": _text(f"[agents.{name}] family", a.get("family", ""))}
    arms = {}
    for name, a in data.get("arms", {}).items():
        _keys(f"[arms.{name}]", a, ARM_KEYS)
        arms[name] = {"brief": root / _need(f"[arms.{name}]", a, "brief"),
                      "files": [root / f for f in a.get("files", [])],
                      "flags": a.get("flags", ""), "dirs": list(a.get("dirs", [])),
                      "forbid": list(a.get("forbid", []))}
        if any(not isinstance(f, str) or not f.strip() for f in arms[name]["forbid"]):
            raise ValueError(f"[arms.{name}] forbid: expected non-empty strings (text a tool call must not contain)")
    cases = {}
    for name, c in data.get("cases", {}).items():
        _keys(f"[cases.{name}]", c, CASE_KEYS)
        _limits(f"[cases.{name}.limits]", c.get("limits", {}))
        for key in ("change", "keep"):
            if key in c and not isinstance(c[key], str):
                raise ValueError(f"[cases.{name}] {key} = {c[key]!r}: expected text")
        truth = (root / c["truth_dir"]) if c.get("truth_dir") else None
        if truth is not None and not truth.is_dir():
            raise FileNotFoundError(f"[cases.{name}] truth_dir: folder not found: {truth}")
        cases[name] = {"reference": root / _need(f"[cases.{name}]", c, "reference"),
                       "limits": {**limits, **c.get("limits", {})},
                       # a case may bring its own task text, a note added to the task, and its own criteria
                       "task": (root / c["task"]) if c.get("task") else None, "note": c.get("note", ""),
                       "criteria": list(c["criteria"]) if c.get("criteria") else None,
                       "truth_dir": truth, "change": c.get("change", ""), "keep": c.get("keep", ""),
                       "keep_region": _keep_region(f"[cases.{name}]", c["keep_region"]) if "keep_region" in c else None}
    multi = _modes(head, data.get("cases", {}))
    for name, c in data.get("cases", {}).items():
        cases[name]["deliverables"] = list(c["deliverables"]) if "deliverables" in c else multi["deliverables"]
        cases[name]["min_count"] = c["min_count"] if "min_count" in c else multi["min_count"]
    for kind, group in (("agents", agents), ("arms", arms), ("cases", cases)):
        if not group:
            raise ValueError(f"{path}: needs at least one entry under [{kind}.<name>]")
    judge = data.get("judge", {})
    _keys("[judge]", judge, JUDGE_KEYS)
    judges = _named_judges(data.get("judges", {}))
    if judges and "cmd" in judge:
        raise ValueError("[judge] cmd and [judges.<name>] tables are both set; use one: [judges.<name>] with "
                         "cmd (and an optional family) names each judge, [judge] cmd is the older unnamed form")
    missing = [str(p) for p in [root / _need("[suite]", head, "task")]
               + [a["brief"] for a in arms.values()] + [f for a in arms.values() for f in a["files"]]
               + [c["reference"] for c in cases.values()]
               + [c["task"] for c in cases.values() if c["task"]] if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{path}: file(s) not found: {missing}")
    start_from = (root / head["start_from"]).resolve() if head.get("start_from") else None
    if start_from is not None and not (start_from.is_dir() and (start_from / "run_index.json").is_file()):
        raise FileNotFoundError(f"[suite] start_from: {start_from} is not an earlier bench --out folder "
                                "(it needs run_index.json); point it at round 1's --out")
    baseline = head.get("baseline", "baseline" if "baseline" in arms else None)
    if baseline is not None and baseline not in arms:
        raise ValueError(f"[suite] baseline = {baseline!r} is not an arm; arms: {sorted(arms)}")
    return {
        "name": head.get("name", path.stem), "root": root, "task": root / head["task"],
        "repeats": int(head.get("repeats", 1)), "baseline": baseline,
        "deliverable": head.get("deliverable", "deliver/model.glb"),
        "notes": head.get("notes", "deliver/NOTES.md"),
        "ledger": (root / head["ledger"]) if head.get("ledger") else None,
        "prompt": head.get("prompt", DEFAULT_PROMPT), "start_from": start_from,
        "agents": agents, "arms": arms, "cases": cases, **multi,
        # one judge command, or several taken in turn pass by pass (different judges, same boards);
        # or named judges, every one of which scores every pass
        "judge": {"cmds": [judge["cmd"]] if isinstance(judge.get("cmd"), str) else list(judge.get("cmd") or []),
                  "judges": judges,
                  "criteria": list(judge.get("criteria", DEFAULT_CRITERIA)), "passes": int(judge.get("passes", 2))},
    }


def matrix(suite: dict) -> list[dict]:
    """Every run of the suite, in a stable order."""
    return [{"id": f"{case}-{arm}-{agent}-r{n}", "case": case, "arm": arm, "agent": agent, "repeat": n}
            for case in suite["cases"] for arm in suite["arms"] for agent in suite["agents"]
            for n in range(1, suite["repeats"] + 1)]


def forbidden_text(suite: dict, arm: str, foundry_root: Path = FOUNDRY_ROOT) -> list[str]:
    """What a tool call in this arm must not contain, `{foundry}` filled in."""
    return [f.replace("{foundry}", str(foundry_root)) for f in suite["arms"][arm]["forbid"]]


def prepare(suite: dict, out: Path, foundry_root: Path = FOUNDRY_ROOT) -> list[dict]:
    """Make the run folders that don't exist yet and write the run index. Returns new runs."""
    out = Path(out).resolve()
    for arm in suite["arms"]:
        hit = [f for f in forbidden_text(suite, arm, foundry_root) if f.lower() in str(out).lower()]
        if hit:  # every `cd` into the run folder would look like a forbidden call
            raise ValueError(f"--out {out} contains {hit[0]!r}, which arm {arm!r} forbids in tool calls; "
                             "choose an --out folder outside the foundry whose path does not contain it")
    previous = _round_one(suite) if suite.get("start_from") else {}
    made = []
    for run in matrix(suite):
        run_dir = out / "runs" / run["id"]
        if run_dir.exists():
            continue  # never touch a folder an agent may already have worked in
        run_dir.mkdir(parents=True)
        arm, case = suite["arms"][run["arm"]], suite["cases"][run["case"]]
        brief = arm["brief"].read_text(encoding="utf-8").replace("{foundry}", str(foundry_root))
        task = (case["task"] or suite["task"]).read_text(encoding="utf-8").rstrip()
        note = f"\n\n## This case\n\n{case['note'].strip()}" if case["note"].strip() else ""
        revision = _revision_text(suite, case) if suite.get("start_from") else ""
        revision += _deliverables_text(case) if suite.get("mode", "single") != "single" else ""
        (run_dir / "TASK.md").write_text(task + note + "\n\n" + brief + revision, encoding="utf-8")
        for rel in previous.get(run["id"], []):  # round 1's model and sources: never its task, notes or renders
            target = run_dir / "previous" / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(suite["start_from"] / "runs" / run["id"] / rel, target)
        shutil.copyfile(case["reference"], run_dir / f"reference{case['reference'].suffix}")
        for f in arm["files"]:
            shutil.copyfile(f, run_dir / f.name)
        made.append(run)
    (out / "run_index.json").write_text(json.dumps({"suite": suite["name"], "runs": matrix(suite)}, indent=1),
                                        encoding="utf-8")
    return made


def _source_files(suite: dict, r1: Path) -> list[Path]:
    """The model and source files of a round-1 run folder, relative to it."""
    deliverable, notes, root = Path(suite["deliverable"]), Path(suite["notes"]), r1.resolve()
    found = [deliverable]
    for folder, dirs, names in os.walk(r1):
        dirs[:] = [d for d in dirs if d.lower() not in SKIP_DIRS]
        for name in names:
            path = Path(folder) / name
            rel = path.relative_to(r1)
            if (path.suffix.lower() not in SOURCE_SUFFIXES or rel in (deliverable, notes)
                    or (rel.parent == Path(".") and name.lower().startswith("reference."))):
                continue
            if path.is_file() and path.resolve().is_relative_to(root):  # not a link out of the run
                found.append(rel)
    return sorted(found)


def _round_one(suite: dict) -> dict[str, list[Path]]:
    """{run id: round-1 files to carry over, relative to its folder}, checked before any folder is made."""
    start = suite["start_from"]
    index = json.loads((start / "run_index.json").read_text(encoding="utf-8"))
    known = [r["id"] for r in index.get("runs", [])]
    ids = [r["id"] for r in matrix(suite)]
    unknown = [i for i in ids if i not in known]
    if unknown:
        raise ValueError(f"start_from {start}: run id(s) {unknown} are not in its run_index.json; available: {known}. "
                         "Round 2 needs the same cases, arms, agents and repeats as round 1")
    found, missing = {}, []
    for rid in ids:
        r1 = start / "runs" / rid
        glb = r1 / suite["deliverable"]
        if not glb.is_file():
            missing.append(str(glb))
            continue
        found[rid] = _source_files(suite, r1)
    if missing:
        raise FileNotFoundError(f"start_from {start}: round 1 has no {suite['deliverable']} for {missing}; "
                                "round 2 can only revise a delivered model")
    return found


def _revision_text(suite: dict, case: dict) -> str:
    """The round-2 section of TASK.md: what to change, what to keep, where round 1's files are."""
    lines = [f"- **{label}:** {case[key].strip()}" for key, label in (("change", "Change"), ("keep", "Keep"))
             if case[key].strip()]
    return ("\n\n## Revision\n\n" + "".join(line + "\n" for line in lines)
            + "\nRound 1's delivered model and its source files (recipes and profile, or scripts) are in `previous/`. "
            f"Start from `previous/{suite['deliverable']}` and the sources that made it, and deliver the revised "
            f"model to `{suite['deliverable']}` as before.\n")


def needed(case: dict) -> int:
    """How many models a multi-deliverable case must deliver."""
    return case["min_count"] if case.get("min_count") is not None else len(case["deliverables"])


def _deliverables_text(case: dict) -> str:
    """The section of TASK.md that says where the models go and how many are wanted."""
    lines = "".join(f"- `{p}`\n" for p in case["deliverables"])
    return (f"\n\n## Deliverables\n\nDeliver at least {needed(case)} .glb model(s), saved where these paths or "
            f"patterns (relative to this folder) find them:\n\n{lines}")


def command(suite: dict, run: dict, out: Path, foundry_root: Path) -> str:
    """The agent's command line for one run, placeholders filled in."""
    fill = {"{foundry}": str(foundry_root), "{run_dir}": str(Path(out) / "runs" / run["id"]),
            "{prompt}": suite["prompt"]}
    arm, agent = suite["arms"][run["arm"]], suite["agents"][run["agent"]]
    if arm["dirs"] and not agent["dir_flag"]:
        raise ValueError(f"arm {run['arm']!r} gives the agent extra folders (dirs) but [agents.{run['agent']}] has no "
                         "dir_flag; add one, e.g. dir_flag = '--add-dir \"{dir}\"'")
    flags = " ".join([arm["flags"]] + [agent["dir_flag"].replace("{dir}", d) for d in arm["dirs"]]).strip()
    cmd = agent["cmd"].replace("{arm_flags}", flags)
    for key, value in fill.items():
        cmd = cmd.replace(key, value)
    return cmd
