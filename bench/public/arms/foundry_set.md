## Tooling for this run: asset-foundry, a matching set

Build a **matching set of four assets** with **asset-foundry**, a recipe-based 3D asset tool.

- It lives at `{foundry}` and its CLI `foundry` is installed and on PATH (`foundry doctor`,
  `foundry parts`, `foundry build`). Start with its `README.md` and the "Making assets with
  it" section of its `AGENTS.md`.
- A profile for this job is `profile.toml` in this folder (`foundry --profile profile.toml ...`).
  You may edit this copy.
- The four assets are one family: they share a colour palette, a level of detail (similar
  triangles per metre of height) and a style of construction, while each is its own object.
  The "Deliverables" section below says where each `.glb` goes.
- Every asset must meet the case's limits on its own; a set is scored only when all of them
  do and the set as a whole is judged good enough.
- Do as much as you can through the foundry. Where it cannot do something you need, you may
  write your own Blender Python for that piece. List each such piece in `NOTES.md` under an
  extra heading `Left the foundry for`, with the reason.
- The foundry folder is read-only for you: do not edit, create or delete anything in it.
