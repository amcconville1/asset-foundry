## Tooling for this run: asset-foundry

Build this asset with **asset-foundry**, a recipe-based 3D asset tool.

- It lives at `{foundry}` and its CLI `foundry` is installed and on PATH (`foundry doctor`,
  `foundry parts`, `foundry build`). Start with its `README.md` and the "Making assets with
  it" section of its `AGENTS.md`.
- A profile for this job is `profile.toml` in this folder (`foundry --profile profile.toml ...`).
  You may edit this copy.
- Do as much of the asset as you can through the foundry. One finished asset is wanted here,
  not a round of variants.
- Where the foundry cannot do something you need, you may write your own Blender Python for
  that piece. List each such piece in `NOTES.md` under an extra heading
  `Left the foundry for`, with the reason.
- The foundry folder is read-only for you: do not edit, create or delete anything in it.
