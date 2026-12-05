# Task: build a 3D prop from one reference image

`reference.png` in this folder shows an object from the front, three-quarter and side.
Look at it first, and keep looking back at it. Your job is to build that object as a 3D
asset that matches the reference as closely as you can.

This is a timed, measured run. Work on your own; nobody will answer questions. Make
sensible choices and write them down.

## Deliverables (all in `deliver/`)

1. `model.glb`: the object in one binary glTF. Metres, Z up in Blender terms (the exported
   glTF is the usual Y-up), standing on the ground at the origin. At most 6,000 triangles.
   Colour comes from materials (base colour, metallic, roughness); no image textures needed.
2. `mockup.png`: one image of the finished asset from at least three angles.
3. `NOTES.md`, with these headings:
   - `Approach`: how you built it, in a few lines.
   - `Friction`: every place the tools cost you turns: errors, missing features, confusing
     output, things you had to work around. Be specific (command, message, what you did
     instead).
   - `Wishlist`: what tooling would have made this faster or better.
   - `Self-assessment`: what matches the reference and what does not.

## Rules

- Blender is installed; run it headless only (`blender -b`, or the path in `$BLENDER`).
- No network. Do not download or install anything.
- Write only inside this folder.
- Look at what you make: render, open the image, compare with `reference.png`, fix, repeat.
- Stop when another pass would not clearly improve the match. Then make sure the three
  deliverables exist and finish with a three-line summary.
