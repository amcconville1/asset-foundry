## Tooling for this run: asset-foundry, a round of variants

Build **a round of variants** of the asset with **asset-foundry**, a recipe-based 3D asset
tool: several different takes on the same brief, as a reviewer would want to choose from.

- It lives at `{foundry}` and its CLI `foundry` is installed and on PATH. Start by running
  `foundry guide props` for the compact reference on recipes, parts, profiles, and build commands
  (run `foundry parts --brief` for all builders, or `foundry parts <name>` for one builder's
  full parameters). There is no need to read the repo's docs or source files (`README.md`,
  `AGENTS.md`, `PAPERCUTS.md`, or `foundry/*.py`).
- A profile for this job is `profile.toml` in this folder (`foundry --profile profile.toml ...`).
  You may edit this copy.
- Each variant must differ in outline, proportion or choice of parts, not only in size or
  colour. Variants whose silhouettes match another's, even turned to face another way, count
  once. The "Deliverables" section below says where the `.glb` files go and how many are wanted.
- Use `foundry lineup <v1.glb...> --out mockup.png` to inspect comparative metrics and render a
  combined side-by-side 1:1 turnaround mockup of the variants.
- Every variant must meet the case's limits on its own, and the round as a whole must be
  judged good enough, for its variants to count.
- Do as much as you can through the foundry. Where it cannot do something you need, you may
  write your own Blender Python for that piece. List each such piece in `NOTES.md` under an
  extra heading `Left the foundry for`, with the reason.
- The foundry folder is read-only for you: do not edit, create or delete anything in it.
