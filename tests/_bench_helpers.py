"""Shared fixtures and builders for `foundry.bench` unit tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

from foundry.bench import __main__ as bench_cli, judge, suite as suites

REPO = Path(__file__).resolve().parent.parent

SUITE = """
[suite]
name = "demo"
task = "task.md"
repeats = 2
deliverable = "deliver/model.glb"
[limits]
max_tris = 1000
skinned = true
[agents.small]
cmd = 'agent --print "{prompt}" {arm_flags}'
transcript = "stream-json"
[arms.foundry]
brief = "arms/foundry.md"
files = ["profile.toml"]
flags = "--add-dir {foundry}"
[arms.baseline]
brief = "arms/baseline.md"
forbid = ["foundry"]
[cases.sword]
reference = "cases/sword/reference.png"
limits = { max_tris = 500 }
[judge]
criteria = ["silhouette", "overall"]
passes = 2
"""

OTHER_FLAG = """dir_flag = '--include "{dir}"'"""
MULTI = SUITE.replace(
    '''[agents.small]
cmd = 'agent --print "{prompt}" {arm_flags}'
transcript = "stream-json"''',
    '''[agents.small]
cmd = 'agent --print "{prompt}" {arm_flags}'
transcript = "stream-json"
dir_flag = '--add-dir "{dir}"'
[agents.other]
cmd = 'other -p "{prompt}" {arm_flags}'
transcript = "json-stats"
''' + OTHER_FLAG,
).replace('flags = "--add-dir {foundry}"', 'dirs = ["{foundry}"]')

REVISE = SUITE.replace("repeats = 2", "repeats = 1").replace(
    "limits = { max_tris = 500 }",
    'limits = { max_tris = 500 }\nchange = "Make the blade longer."\nkeep = "The guard and grip as they are."',
)

SINGLE_ONE = SUITE.replace("repeats = 2", "repeats = 1")

# built in pieces so this file's own text passes tools/check_private.py
FAKE_HOME, FAKE_EMAIL = "C:" + "\\Users\\someone\\secret", "bad" + "@private.org"
PRIVATE_BITS = (FAKE_HOME, FAKE_EMAIL, "the private friction", "the private error", "the private judge note")


def make_suite(tmp_path: Path, text: str = SUITE) -> Path:
    root = tmp_path / "suite"
    (root / "arms").mkdir(parents=True)
    (root / "cases" / "sword").mkdir(parents=True)
    (root / "task.md").write_text("# Task\nBuild it.\n", encoding="utf-8")
    (root / "arms" / "foundry.md").write_text("Use the foundry.\n", encoding="utf-8")
    (root / "arms" / "baseline.md").write_text("Use Blender only.\n", encoding="utf-8")
    (root / "profile.toml").write_text("[foundry]\n", encoding="utf-8")
    Image.new("RGB", (40, 60), (200, 200, 200)).save(root / "cases" / "sword" / "reference.png")
    (root / "suite.toml").write_text(text, encoding="utf-8")
    return root / "suite.toml"


def transcript(path: Path, cost: float, out_tokens: int, forbidden_call: bool = False) -> None:
    lines = [
        {"type": "system", "subtype": "init"},
        {"type": "assistant", "message": {"id": "m1", "usage": {"input_tokens": 5, "output_tokens": 7}, "content": [
            {"type": "tool_use", "name": "Read", "input": {"file_path": "reference.png"}},
            {"type": "tool_use", "name": "Bash", "input": {"command": "foundry doctor" if forbidden_call else "blender -b"}}]}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "is_error": True, "content": "boom"},
                                                 {"type": "tool_result", "content": "fine"}]}},
        {"type": "result", "is_error": False, "total_cost_usd": cost, "duration_ms": 120000, "duration_api_ms": 90000,
         "num_turns": 9, "usage": {"input_tokens": 10, "cache_creation_input_tokens": 100,
                                   "cache_read_input_tokens": 1000, "output_tokens": out_tokens}},
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n{\"truncated", encoding="utf-8")


def row(rid, arm, cost, tokens, seconds, quality, delivered=True, forbidden=(), case="sword"):
    return {
        "id": rid,
        "case": case,
        "arm": arm,
        "agent": "small",
        "repeat": 1,
        "delivered": delivered,
        "limits_ok": delivered,
        "judged": {"quality": quality} if quality is not None else None,
        "usage": {
            "cost_usd": cost,
            "seconds": seconds,
            "turns": 10,
            "tool_errors": 1,
            "looks": 3,
            "tokens": {"total": tokens, "output": tokens // 10},
            "forbidden": list(forbidden),
        },
    }


def round_one(tmp_path: Path, deliver: bool = True) -> Path:
    """A finished round 1: run folders with a model, its arm's sources, and files round 2 must not see."""
    s1 = suites.load(make_suite(tmp_path / "r1", SUITE.replace("repeats = 2", "repeats = 1")))
    out1 = tmp_path / "out1"
    suites.prepare(s1, out1)
    for run in suites.matrix(s1):
        rd = out1 / "runs" / run["id"]
        if deliver:
            (rd / "deliver").mkdir()
            (rd / "deliver" / "model.glb").write_bytes(b"glTF r1 " + run["id"].encode())
            (rd / "deliver" / "NOTES.md").write_text("## Friction\n- round one\n", encoding="utf-8")
            (rd / "deliver" / "front.png").write_bytes(b"png")
        sources = {
            "foundry": ["sword_a.json", "profile.toml", "deliver/recipe.json", "work/build.py"],
            "baseline": ["scripts/make_sword.py", "work/sizes.json"],
        }[run["arm"]]
        junk = [
            "NOTES.md", "work/NOTES.md", "reference.v2.json", "work/render.png", "work/render.jpg", "work/r.jpeg",
            "work/r.webp", "work/__pycache__/build.cpython-312.pyc", "work/__pycache__/cache.json",
            "work/old.pyc", "work/old.pyo", "work/draft.glb", ".git/hooks/hook.py",
        ]
        for rel in sources + junk:
            f = rd / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(f"{run['arm']} {rel}", encoding="utf-8")
    return out1


def files_under(folder: Path) -> list[str]:
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


def revise_suite(tmp_path: Path, out1: Path, text: str = REVISE) -> Path:
    return make_suite(tmp_path / "r2", text.replace('name = "demo"', f'name = "demo"\nstart_from = "{out1.as_posix()}"'))


def render(path: Path, boxes=(), size=(80, 100)) -> Path:
    """A transparent render with opaque boxes: [((x0, y0, x1, y1), (r, g, b)), ...]."""
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    for box, rgb in boxes:
        im.paste((*rgb, 255), box)
    im.save(path)
    return path


def multi_suite(
    tmp_path: Path,
    mode: str = "set",
    head: str = 'deliverables = ["deliver/*.glb"]\nmin_count = 2',
    case: str = "",
) -> Path:
    text = SINGLE_ONE.replace('deliverable = "deliver/model.glb"', f'mode = "{mode}"\n{head}')
    text = text.replace("limits = { max_tris = 500 }", "limits = { max_tris = 500 }\n" + case)
    return make_suite(tmp_path, text)


def fake_item_measure(calls: list, tris=(12, 40)):
    """measure.measure for a multi-deliverable run: item n gets `tris[n]` and a box drawn n wide."""
    def go(blender, glb, out_dir, frame=None):
        n = int(out_dir.name.split("_")[1])
        calls.append(out_dir.name)
        boxes = {"front": (10, 10, 30 + 20 * n, 40), "side": (10, 10 + 30 * n, 30, 90), "back": (10, 10, 30 + 20 * n, 40)}
        for v in bench_cli.STATIC_VIEWS:
            render(out_dir / f"{v}.png", [(boxes.get(v, (10, 10, 30, 40)), (200, 40 + 150 * n, 40))])
        stats = {
            "tris": tris[n],
            "height_m": 1.0,
            "armatures": 1,
            "deforming_bones": 1,
            "skinned_vert_share": 1.0,
            "bone_parented_meshes": 0,
            "mesh_checks": {},
        }
        (out_dir / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
        return stats
    return go


def multi_run(
    tmp_path: Path,
    mode: str,
    models=("a", "b"),
    head: str = 'deliverables = ["deliver/*.glb"]\nmin_count = 2',
    judge_cmd: str | None = None,
):
    path = multi_suite(tmp_path, mode, head)
    if judge_cmd:
        text = path.read_text(encoding="utf-8").replace("passes = 2", f"passes = 1\ncmd = '{judge_cmd}'")
        path.write_text(text, encoding="utf-8")
    s = suites.load(path)
    out = tmp_path / "out"
    suites.prepare(s, out)
    run = suites.matrix(s)[0]
    for m in models:
        glb = out / "runs" / run["id"] / "deliver" / f"{m}.glb"
        glb.parent.mkdir(exist_ok=True)
        glb.write_bytes(b"glTF")
    return s, out, run


def judges_suite(tmp_path: Path, judges: dict[str, tuple[str, str]]) -> Path:
    tables = "".join(f"[judges.{n}]\ncmd = '{c}'\n" + (f'family = "{f}"\n' if f else "") for n, (c, f) in judges.items())
    text = SUITE.replace('transcript = "stream-json"', 'transcript = "stream-json"\nfamily = "claude"') + tables
    return make_suite(tmp_path, text)


def judge_rows(out: Path, rids: list[str]) -> list[dict]:
    for rid in rids:
        for v in bench_cli.RIGGED_VIEWS:
            render(out / "scores" / rid / f"{v}.png", [((10, 10, 60, 90), (90, 90, 90))])
    return [{"id": rid, "case": "sword", "delivered": True, "stats": {"tris": 1}} for rid in rids]


def check_private_mod():
    sys.path.insert(0, str(REPO / "tools"))
    try:
        import check_private
    finally:
        sys.path.pop(0)
    return check_private


def patch_judge_ask(monkeypatch, scores_by_cmd: dict[str, float]) -> dict[str, int]:
    """Monkeypatch `judge.ask` for mock judge commands while forwarding unknown commands to real `judge.ask`."""
    real_ask = judge.ask
    counts: dict[str, int] = {cmd: 0 for cmd in scores_by_cmd}

    def fake_ask(cmd: str, payload: dict, cwd: Path, timeout: float = 900.0) -> dict:
        if cmd not in scores_by_cmd:
            return real_ask(cmd, payload, cwd, timeout=timeout)
        counts[cmd] += 1
        score = scores_by_cmd[cmd]
        return {
            "scores": {k: {c: score for c in payload["criteria"]} for k in payload["candidates"]},
            "notes": {k: "n" for k in payload["candidates"]},
        }

    monkeypatch.setattr(judge, "ask", fake_ask)
    return counts
