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
"""

from __future__ import annotations

import json
import shutil
import tomllib
from pathlib import Path

TOP_KEYS = {"suite", "limits", "agents", "arms", "cases", "judge"}
SUITE_KEYS = {"name", "task", "repeats", "deliverable", "notes", "ledger", "baseline", "prompt"}
AGENT_KEYS = {"cmd", "transcript", "timeout_min", "dir_flag"}
ARM_KEYS = {"brief", "files", "flags", "dirs", "forbid"}
CASE_KEYS = {"reference", "limits", "task", "note", "criteria", "truth_dir"}
CHECK_LIMITS = ("closed", "outward_normals", "grounded", "no_degenerate", "single_part")
LIMIT_KEYS = {"max_tris", "min_height", "max_height", "skinned", "min_bones", "min_clips", "no_scale_tracks",
              *CHECK_LIMITS, "sockets"}
JUDGE_KEYS = {"cmd", "criteria", "passes"}
TRANSCRIPTS = {"stream-json", "json-stats", "none"}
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
                        "dir_flag": a.get("dir_flag", "")}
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
        truth = (root / c["truth_dir"]) if c.get("truth_dir") else None
        if truth is not None and not truth.is_dir():
            raise FileNotFoundError(f"[cases.{name}] truth_dir: folder not found: {truth}")
        cases[name] = {"reference": root / _need(f"[cases.{name}]", c, "reference"),
                       "limits": {**limits, **c.get("limits", {})},
                       # a case may bring its own task text, a note added to the task, and its own criteria
                       "task": (root / c["task"]) if c.get("task") else None, "note": c.get("note", ""),
                       "criteria": list(c["criteria"]) if c.get("criteria") else None,
                       "truth_dir": truth}
    for kind, group in (("agents", agents), ("arms", arms), ("cases", cases)):
        if not group:
            raise ValueError(f"{path}: needs at least one entry under [{kind}.<name>]")
    judge = data.get("judge", {})
    _keys("[judge]", judge, JUDGE_KEYS)
    missing = [str(p) for p in [root / _need("[suite]", head, "task")]
               + [a["brief"] for a in arms.values()] + [f for a in arms.values() for f in a["files"]]
               + [c["reference"] for c in cases.values()]
               + [c["task"] for c in cases.values() if c["task"]] if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{path}: file(s) not found: {missing}")
    baseline = head.get("baseline", "baseline" if "baseline" in arms else None)
    if baseline is not None and baseline not in arms:
        raise ValueError(f"[suite] baseline = {baseline!r} is not an arm; arms: {sorted(arms)}")
    return {
        "name": head.get("name", path.stem), "root": root, "task": root / head["task"],
        "repeats": int(head.get("repeats", 1)), "baseline": baseline,
        "deliverable": head.get("deliverable", "deliver/model.glb"),
        "notes": head.get("notes", "deliver/NOTES.md"),
        "ledger": (root / head["ledger"]) if head.get("ledger") else None,
        "prompt": head.get("prompt", DEFAULT_PROMPT),
        "agents": agents, "arms": arms, "cases": cases,
        # one judge command, or several taken in turn pass by pass (different judges, same boards)
        "judge": {"cmds": [judge["cmd"]] if isinstance(judge.get("cmd"), str) else list(judge.get("cmd") or []),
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
        (run_dir / "TASK.md").write_text(task + note + "\n\n" + brief, encoding="utf-8")
        shutil.copyfile(case["reference"], run_dir / f"reference{case['reference'].suffix}")
        for f in arm["files"]:
            shutil.copyfile(f, run_dir / f.name)
        made.append(run)
    (out / "run_index.json").write_text(json.dumps({"suite": suite["name"], "runs": matrix(suite)}, indent=1),
                                        encoding="utf-8")
    return made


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
