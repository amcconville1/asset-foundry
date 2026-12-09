## Tooling for this run: asset-foundry, a matching set

Build a **matching set of assets** with **asset-foundry**, a recipe-based 3D asset tool.

- It lives at `{foundry}` and its CLI `foundry` is installed and on PATH. Start by running
  `foundry guide props` for the compact reference on recipes, parts, profiles, and build commands
  (run `foundry parts --brief` for all builders, or `foundry parts <name>` for one builder's
  full parameters). There is no need to read the repo's docs or source files (`README.md`,
  `AGENTS.md`, `PAPERCUTS.md`, or `foundry/*.py`).
- A profile for this job is `profile.toml` in this folder (`foundry --profile profile.toml ...`).
  You may edit this copy.
- The assets in the set are one family: they share a colour palette, a level of detail (similar
  triangles per metre of height) and a style of construction, while each is its own object.
  The "Deliverables" section below says where each `.glb` goes.
- For fast pure-Python iteration, batch-check and export the set in parallel with
  `foundry build a.json b.json --out out --export-only`, then finish with one combined
  `foundry lineup <a.glb...> --out mockup.png` studio render.
- Use `foundry lineup <a.glb...> --out mockup.png` to inspect comparative metrics (`tris/m`,
  `tri_density_cv`, grounding) and render a combined side-by-side 1:1 turnaround mockup of the set.
- Every asset must meet the case's limits on its own; a set is scored only when all of them
  do and the set as a whole is judged good enough.
- Do as much as you can through the foundry. Where it cannot do something you need, you may
  write your own Blender Python for that piece. List each such piece in `NOTES.md` under an
  extra heading `Left the foundry for`, with the reason.
- The foundry folder is read-only for you: do not edit, create or delete anything in it.
