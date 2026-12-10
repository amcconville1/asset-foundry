## Tooling for this run: asset-foundry

Build this rig and animation with **asset-foundry**.

- It lives at `{foundry}` and its CLI `foundry` is installed and on PATH. Start by running
  `foundry guide anim` for the compact reference and minimal JSON skeletons for `foundry rig`,
  `foundry anim`, `--check`, `--views 3/4,side`, and `foundry anim-check`. There is
  no need to read the repo's docs, examples, or source files (`README.md`, `AGENTS.md`,
  `PAPERCUTS.md`, `examples/*`, or `foundry/*.py`).
- Build a humanoid rig first (`foundry rig`), then author an animation spec JSON, validate it
  with `foundry anim spec.json --check`, bake it with `foundry anim spec.json --out ... --views 3/4,side`,
  inspect `anim_sheet.png` and `anim_report.json` QA metrics, and verify compatibility with
  `foundry anim-check rig.glb animations.glb`.
- To compare against a reference strip, compare per-clip `strips/<clip>.png` (omits
  `anim_sheet.png`'s top bundle header) directly via
  `foundry compare strips/<clip>.png reference.png --out cmp.png` (prints `mask_iou`/`rgb_l1`;
  pass `--crop-top 34` if comparing full `anim_sheet.png` as the first argument). Prioritize
  clean, non-clipping limbs and zero QA/reach warnings — do not chase sub-pixel `rgb_l1` diffs
  or reproduce clipping/warning artifacts from a reference image.
- Copy the final `animations.glb` and `anim_sheet.png` (as `sheet.png`) into `deliver/`.
- Where the foundry cannot do something you need, you may write your own Blender Python for
  that piece. List each such piece in `NOTES.md` under an extra heading
  `Left the foundry for`, with the reason.
- The foundry folder is read-only for you: do not edit, create or delete anything in it.
