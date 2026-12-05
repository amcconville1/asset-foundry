# AGENTS.md — asset-foundry

Rules for any agent working in this repo or using it. Read `README.md` first; people
contributing follow the same rules in `CONTRIBUTING.md`.

## This repo is public: nothing from the project you came from

You are probably working for a project that uses the foundry. That project's names,
paths, recipes, profiles, catalogs, verdicts, people and emails stay in its own repo.

- Before writing anything here, ask: would this make sense to a stranger with no access to
  that project? If it names or describes the project, write the general version instead.
- Examples and tests use made-up, generic content (a sword, a bottle; reviewers "ana", "sam").
- Commit messages describe the change to the foundry, never the project that needed it.
- Run `python tools/check_private.py --staged` before committing (the hook does this if it's
  installed: `git config core.hooksPath tools/hooks`). A failure is a stop: remove the data,
  don't work around the check.
- Commit with the person's GitHub no-reply email, never a private one.

## Building the foundry

- **Game-agnostic.** Nothing here names a game, its paths or its engine. Anything
  project-specific goes in that project's profile or its own builder module/plugin.
- **Shapes stay in pure Rust.** Geometry, recipe validation, stats, rules, native GLB export,
  and PNG sheet compositing live in `crates/foundry-core` and `crates/foundry-app`; Blender
  (`assets/blender_side/`) only runs when rendering or Cycles-baking/beveling/skinning. A
  primitive that truly needs Blender (boolean, remesh) is a separate, documented exception.
- **Tests first** for anything that does maths, checks or changes state: `cargo test --workspace`
  runs without Blender (`cargo test --workspace -- --ignored` runs Blender E2E). Check
  formatting and lints with `cargo fmt --all -- --check` and
  `cargo clippy --workspace --all-targets -- -D warnings`. A behaviour change needs a test
  that fails on the old code.
- Every error a person or agent can hit says what was wrong and what is allowed.
- No new dependency without checking it is maintained. The standalone `foundry` binary has
  zero Python or Pillow runtime dependencies (sheet compositing is built in); custom parts
  plug in via `--describe`/`--build` JSON subprocess plugins or `tools/plugin_shim.py` for
  legacy Python `@part` modules.
- Commits: `feat(parts): ...`, `fix(sheet): ...`, `docs: ...`; first line under 72
  characters.
- Clean up only processes and files you started; output goes under `out/` (ignored).

## Making assets with it

The loop: `foundry feedback <collection>` (skip on round 1) -> write one recipe per variant,
each with a `brief` and, after round 1, `lineage` naming its parents and the notes it answers
-> `foundry round new` -> read every sheet, `round fix` / `round drop` what's wrong ->
`foundry round submit`. Round size: the family's `round_first` / `round_next` in the
profile, unless the person asked for a number.

- **Fan out.** In a round, every variant is a different take on the form, written as a
  one-line brief before building. Variants differ in outline, proportion or part choice,
  not only size or colour.
- **Look before you hand on.** Read every variant's `sheet.png`; numbers passing is not
  the check. Fix and rebuild what's wrong; a round goes to the person only when every
  variant passes its rules.
- **Answer every mark.** In `foundry feedback`, an arrow reads "arrow +0.23 m along to_tip
  (changes length)": change that parameter by about that much, scaled to the axis (a span
  measured from the middle, like a guard's, changes by twice the arrow). A pin or a lasso
  names a place ("guard: along_span 0.95"; "parts grip, pommel"); its note says what to do
  there. Name the mark you answered in the child variant's `lineage.answers`.
- Change the recipe, never the exported `.glb`.
- Don't download meshes, textures or add-ons; describe the quality you mean in briefs and
  notes.
- Taste belongs to the person reviewing: give a recommendation per variant, never a
  decision.

## Papercuts

Log recurring foundry friction, missing parts, or export gaps in `PAPERCUTS.md` (or bump `Hits`
if already listed), strictly generic and project-agnostic. Start each foundry upgrade pass by
triaging the highest-hit `open` items into test-first fixes, then mark them `Status: done`
with the fixing commit hash.

## Orchestration harness

This repo is managed by `agent-harness` via `harness.toml` at the repo root (`harness doctor`,
`harness status`, `harness task new "<title>" --review`, `harness run <id>`, `harness board`).
- In interactive sessions on `main`, check `harness status` first and route non-trivial work
  through scoped tickets rather than implementing directly on `main`.
- Inside a `task/<id>` worktree branch spawned by `agent-harness`, implement the assigned ticket
  directly.
