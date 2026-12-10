## Tooling for this run: asset-foundry

Build this asset with **asset-foundry**, a recipe-based 3D asset tool.

- It lives at `{foundry}` and its CLI `foundry` is installed and on PATH. Start by running
  `foundry guide props` for the compact reference on recipes, parts, profiles, and build commands
  (run `foundry parts --brief` for all builders, or `foundry parts <name>` for one builder's
  full parameters). There is no need to read the repo's docs or source files (`README.md`,
  `AGENTS.md`, `PAPERCUTS.md`, or `foundry/*.py`).
- A profile for this job is `profile.toml` in this folder (`foundry --profile profile.toml ...`).
  You may edit this copy.
- Do as much of the asset as you can through the foundry. One finished asset is wanted here,
  not a round of variants.
- If revising a prior asset, edit its existing recipe directly; for intermediate checks, run fast
  native `foundry build ... --export-only` and verify changes visually with
  `foundry diff <prior.glb> <new.glb> --out diff.png` (save a full `--mockup` build for the
  final pass instead of running both alongside `diff`).
- Where the foundry cannot do something you need, you may write your own Blender Python for
  that piece. List each such piece in `NOTES.md` under an extra heading
  `Left the foundry for`, with the reason.
- The foundry folder is read-only for you: do not edit, create or delete anything in it.
