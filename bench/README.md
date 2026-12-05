# Bench: does the foundry help an agent?

The foundry exists to make agents better or cheaper at building assets. This is how to
check that, the same way every time.

One task ("build what this reference image shows") is given to agents under two **arms**:
with the foundry, and with Blender and Python only. Every run is then measured identically:

| Question | Measured by |
|---|---|
| What did it cost? | money, tokens, minutes and turns from the agent's transcript |
| Did it deliver? | the model file exists and meets the case's limits (triangles, height, skinning) |
| How close is it? | blind judges score fixed-camera renders against the reference, 0 to 10 |
| Where did the tool hurt? | failed tool calls, and the `Friction` section each agent writes |

The agent's own renders are never judged. Every model is re-rendered by
`foundry/blender_side/bench_job.py` from the same cameras under the same lights, and
judges see candidates under shuffled letters.

## Run it

```bash
python -m foundry.bench bench/props/suite.toml prepare --out ../bench-out/props   # run folders
python -m foundry.bench bench/props/suite.toml run     --out ../bench-out/props   # the agents (minutes to hours)
python -m foundry.bench bench/props/suite.toml score   --out ../bench-out/props   # measure, then judge
python -m foundry.bench bench/props/suite.toml report  --out ../bench-out/props   # table + one ledger line
```

Keep `--out` outside this repo: the baseline arm is told not to touch the foundry, and a
tool call that mentions it marks that run **contaminated** (it is left out of the medians).
Each step reads what the one before wrote, so any step can be redone alone. `run` skips
runs that already have a timing file; delete `logs/<id>.timing.json` to rerun one.

Several agents can share one suite and one `--out`: `run --agents <name> ...` runs only
those, `score` covers every run launched so far and judges a case again when a new
candidate joins its board. A case may bring its own `task`, a `note` (size, what to
ignore in the image) and its own `criteria`.

Look at `judge/<case>/pass1/board.png` yourself. The judges' numbers are a guide; the
person's eye is the verdict.

## Read the report

- **Against `baseline`** is the answer: `cost 0.70` means the foundry arm's median run cost
  70% of the baseline's; `quality diff +0.8` means judges scored it 0.8 points higher.
- Only delivered, uncontaminated runs count toward medians. A group that delivered fewer
  runs than it started is itself a finding: read its `runs` and `delivered` columns first.
- Under three delivered runs per group the report says **small sample**. One run per group
  shows what happens; it does not show what usually happens.
- Every report appends a line to the ledger with the foundry's commit, so the same suite
  can be compared before and after a change to the foundry.

## Publish results

`report --publish` also writes `results.json`, `report.md` and the judges' `board.png`
images to `docs/bench/<suite>/<date>/` (or `--publish-dir`). Rows keep only an allowlist of
numbers and checks: no `friction`, `error`, judge notes, transcripts, logs or models, and
any home-folder path or private email left in a string is replaced with `<redacted>`.
It refuses a suite whose cases lack a `SOURCE.md` beside the reference, so only references
with a stated source and licence are published. Run `python tools/check_private.py` before
committing the result.

## Suites and cases

A suite is a TOML file beside its task text, arm briefs and cases (`props/suite.toml`
documents every key). A case is one reference image plus limits.

- `props/` ships with the repo: three small objects whose references were rendered from the
  example recipes. The foundry arm has a head start on those shapes, so use it to track
  cost and speed across foundry versions, not to compare quality between arms.
- `public/` ships with the repo too: six objects (chalice, lantern, pillar, anvil, shield,
  crate) drawn by `public/generate.py` from made-up procedural meshes, with plain Python and
  Pillow and no foundry code, so neither arm has a head start. Every reference is CC0-1.0
  (each case's `SOURCE.md` says so); chalice, lantern and pillar also carry `truth/` renders
  scored as silhouette overlap. Rerun `python bench/public/generate.py` to redraw them.
- For a fair quality comparison, make a suite in your own project from references the
  foundry did not make (concept art, photos of your own, sketches) and keep it there: this
  repo is public and takes no project data. Aim for five or more cases across what you
  build (a weapon, a prop, armour, a character) with at least two repeats.

## Judges

A judge is any command that reads a JSON payload on stdin and prints
`{"scores": {letter: {criterion: 0-10}}, "notes": {letter: "..."}}`. It runs in the pass
folder, where `reference.png` and one strip per letter sit. `judges/agent_judge.py` is a
reference judge that asks an agent CLI able to read images. List several commands under
`[judge] cmd` to rotate judges across passes.

Or name each judge, and every one scores every pass:

```toml
[agents.builder]
cmd = '...'
family = "claude"          # the builder's model family

[judges.gem]
cmd = 'python "{foundry}/bench/judges/agent_judge.py" --agent "..."'
family = "gemini"

[judges.ana]               # a person, scoring the same blind boards
cmd = 'python "{foundry}/bench/judges/human_judge.py" --verdicts "{suite}/verdicts"'
family = "human"
```

Each judge's verdict is kept as `result_<name>.json` in the pass folder until the board
changes. A judge that fails is left out of that pass and the rest still count:
`human_judge.py` writes a blank verdict the first time, to fill in from `board.png` before
scoring again. The report adds a `## Judges` section: median quality per judge, `x-family`
quality (leaving out judges of the builder's own family, so a model does not mark its own
kind of work), and how far each pair of judges agree (mean absolute difference, Spearman).
`[judge] cmd` and `[judges.<name>]` cannot be used together.

## Not built yet

- Silhouette overlap against a known mesh, for cases built from a recipe (an objective
  score with no judge).
- A `foundry bench` subcommand; today it is `python -m foundry.bench`.
- Money for `json-stats` transcripts (tokens only), and readers for other formats.
