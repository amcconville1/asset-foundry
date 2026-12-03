# Task: build a humanoid animation clip from a reference motion strip

`reference.png` in this folder shows a humanoid character performing a single animation clip
across evenly spaced frames (3/4 and side views). Look at it first, and keep looking back at it.
Your job is to build a rigged humanoid and bake that animation clip so the poses, timing,
balance, and arc match the reference as closely as you can.

This is a timed, measured run. Work on your own; nobody will answer questions. Make
sensible choices and write them down.

## Deliverables (all in `deliver/`)

1. `animations.glb`: binary glTF 2.0 containing the rigged humanoid skeleton + body mesh and
   the baked animation clip. Clean rotation-only tracks on limb bones (no unintended scale tracks),
   standing on the ground (`z >= 0`), Y-up glTF export.
2. `sheet.png`: a contact sheet showing at least 6 evenly spaced frames of your finished clip.
3. `NOTES.md`, with these headings:
   - `Approach`: how you built the rig and animation, in a few lines.
   - `Friction`: every place the tools cost you turns: errors, missing features, confusing
     output, things you had to work around. Be specific (command, message, what you did
     instead).
   - `Wishlist`: what tooling would have made this faster or better.
   - `Self-assessment`: what matches the reference and what does not.

## Rules

- Blender is installed; run it headless only (`blender -b`, or the path in `$BLENDER`).
- No network. Do not download or install anything.
- Write only inside this folder.
- Look at what you make: render a motion strip, compare with `reference.png`, fix, repeat.
- Stop when another pass would not clearly improve the match. Then make sure the three
  deliverables exist and finish with a three-line summary.
