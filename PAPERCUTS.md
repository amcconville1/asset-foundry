# PAPERCUTS.md — asset-foundry

Append-only ledger of real friction hit while building or consuming assets through the foundry.
Keep every entry generic and project-agnostic (this repo is public — never include private
project names, paths, lore, or emails).

## How the loop works
1. **Log on friction:** when a tool limitation, CLI quirk, or missing part costs wasted turns,
   add an entry below (or bump `Hits` + update `Last hit` if it already exists).
2. **Intake:** before starting a foundry upgrade pass, triage the highest-hit `open` items into
   concrete fixes with failing tests first.
3. **Close:** change `Status` to `done` and note the commit hash once fixed.

---

### PC-01 — Flat-shaded, untextured glTF output only (no bevel or Cycles PBR bake stage)
- **Status:** open | **Hits:** 2 | **Area:** blender_side | **Added:** 2026-11-29
- **Symptom:** `foundry/blender_side/job.py` forces `use_smooth = False` and exports flat
  `diffuse_color` materials only, so assets look faceted/toy-like in PBR game engines until
  re-processed in custom Blender scripts.
- **Workaround used:** Exported `model.glb`, then ran a separate Blender Cycles script to bevel
  edges, map named regions (`metal`/`trim`/`wrap`) to procedural node shaders, zero `Metallic`
  during `DIFFUSE` bake, clone materials per object, and bake 1K/2K Albedo(AO+EdgeWear)/Roughness/Normal.
- **Proposed fix:** Add an optional `--bake` / profile material-bake pipeline in `blender_side`
  (smooth normals + optional bevel + Cycles GPU/CPU PBR bake with metallic-safe diffuse baking
  and per-object material cloning) driven by named material presets in the profile.

### PC-02 — Missing `python -m foundry` entry point and strict `--profile` argument order
- **Status:** open | **Hits:** 1 | **Area:** cli | **Added:** 2026-11-29
- **Symptom:** Running `python -m foundry ...` fails (`No module named foundry.__main__`), and
  passing `--profile` after the subcommand (`foundry build <recipe> --profile <toml>`) fails
  with unrecognized arguments.
- **Workaround used:** Invoked `python -c "from foundry.cli import main; ..."` and moved
  `--profile` before `build`.
- **Proposed fix:** Add `foundry/__main__.py` delegating to `foundry.cli.main` and allow
  `--profile` on both the root parser and subcommands.

### PC-03 — Thin part vocabulary beyond weapons and simple extrusions
- **Status:** open | **Hits:** 1 | **Area:** parts | **Added:** 2026-11-29
- **Symptom:** Only `lathe`, `block`, `loft`, and `weapon` parts exist; curved laminated shells
  (pauldrons, tassets, visors), individual beveled masonry courses / radial arch voussoirs, and
  pleated cloth banners require dropping out of the foundry into raw Blender scripts.
- **Workaround used:** Hand-wrote bespoke `bmesh` generators outside the foundry for architecture,
  curved armor lames, and cloth.
- **Proposed fix:** Add generic, composable parts (`shell_lame`, `arch_voussoirs`, `masonry_wall`,
  `pleated_cloth`) in `foundry/parts/` with pure-Python tests.

### PC-04 — No skeletal weight-transfer / rig-attachment export path for wearable gear
- **Status:** open | **Hits:** 1 | **Area:** blender_side | **Added:** 2026-11-29
- **Symptom:** Recipes cannot bind wearable gear (cuirass, sleeves, boots, capes) to a reference
  skeleton, forcing rigid bone attachments that leave gaps at flexing joints.
- **Workaround used:** Imported the reference rig GLB in a custom Blender script, ran a
  `DATA_TRANSFER` vertex-group modifier from the reference body mesh, culled occluded under-mesh
  faces, and exported the combined rigged GLB.
- **Proposed fix:** Add an optional rig-skinning step in `blender_side` (reference rig + bone or
  `DATA_TRANSFER` weight binding per part) so wearable armor/clothing recipes export ready to animate.

### PC-05 — Missing triangulation before glTF tangent export
- **Status:** open | **Hits:** 1 | **Area:** blender_side | **Added:** 2026-11-29
- **Symptom:** Curved quad/n-gon meshes emit Blender warnings (`Could not calculate tangents.
  Please try to triangulate the mesh first`) and produce broken normal-map shading in engines.
- **Workaround used:** Triangulated every bmesh explicitly before glTF export.
- **Proposed fix:** Triangulate (or pass `export_tangents=True` after a `TRIANGULATE` modifier)
  inside `foundry/blender_side/job.py` whenever normal maps / smooth shading are exported.
