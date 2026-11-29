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
- **Status:** done | **Hits:** 2 | **Area:** blender_side | **Added:** 2026-11-29 | **Closed:** 2026-11-29
- **Symptom:** `foundry/blender_side/job.py` forces `use_smooth = False` and exports flat
  `diffuse_color` materials only, so assets look faceted/toy-like in PBR game engines until
  re-processed in custom Blender scripts.
- **Workaround used:** Exported `model.glb`, then ran a separate Blender Cycles script to bevel
  edges, map named regions (`metal`/`trim`/`wrap`) to procedural node shaders, zero `Metallic`
  during `DIFFUSE` bake, clone materials per object, and bake 1K/2K Albedo(AO+EdgeWear)/Roughness/Normal.
- **Resolution:** Added opt-in `smooth`, `bevel`, `bake`, `bake_size`, `bake_samples`, and
  `region_materials` profile/CLI options plus `foundry/blender_side/bake.py` (Cycles OPTIX/CUDA/CPU
  baker with metallic-safe diffuse bake, per-object material cloning, and embedded PBR glTF export).

### PC-02 — Missing `python -m foundry` entry point and strict `--profile` argument order
- **Status:** done | **Hits:** 1 | **Area:** cli | **Added:** 2026-11-29 | **Closed:** 2026-11-29
- **Symptom:** Running `python -m foundry ...` fails (`No module named foundry.__main__`), and
  passing `--profile` after the subcommand (`foundry build <recipe> --profile <toml>`) fails
  with unrecognized arguments.
- **Workaround used:** Invoked `python -c "from foundry.cli import main; ..."` and moved
  `--profile` before `build`.
- **Resolution:** Added `foundry/__main__.py` and attached `--profile` via a shared subparser
  parent so `--profile` works before or after any subcommand.

### PC-03 — Thin part vocabulary beyond weapons and simple extrusions
- **Status:** done | **Hits:** 1 | **Area:** parts | **Added:** 2026-11-29 | **Closed:** 2026-11-29
- **Symptom:** Only `lathe`, `block`, `loft`, and `weapon` parts exist; curved laminated shells
  (pauldrons, tassets, visors), individual beveled masonry courses / radial arch voussoirs, and
  pleated cloth banners require dropping out of the foundry into raw Blender scripts.
- **Workaround used:** Hand-wrote bespoke `bmesh` generators outside the foundry for architecture,
  curved armor lames, and cloth.
- **Resolution:** Added `foundry/parts/architectural.py` (auto-loaded in `foundry/parts/__init__.py`)
  with four closed-manifold pure-Python builders: `shell_lame`, `masonry_wall`, `arch_voussoirs`,
  and `pleated_cloth`, plus generic examples (`examples/ruin/archway.json`, `examples/armor/pauldron.json`).

### PC-04 — No skeletal weight-transfer / rig-attachment export path for wearable gear
- **Status:** done | **Hits:** 1 | **Area:** blender_side | **Added:** 2026-11-29 | **Closed:** 2026-11-29
- **Symptom:** Recipes cannot bind wearable gear (cuirass, sleeves, boots, capes) to a reference
  skeleton, forcing rigid bone attachments that leave gaps at flexing joints.
- **Workaround used:** Imported the reference rig GLB in a custom Blender script, ran a
  `DATA_TRANSFER` vertex-group modifier from the reference body mesh, culled occluded under-mesh
  faces, and exported the combined rigged GLB.
- **Resolution:** Added opt-in `rig`, `skin_mode` (`none` | `transfer` | `bone`), and `skin_bone`
  profile/CLI options (`--rig`, `--skin-mode`, `--skin-bone`) wired into `attach_to_rig()` in
  `foundry/blender_side/bake.py` (filtering view-layer weighted source meshes, applying
  `DATA_TRANSFER` with 4-bone normalization or single-bone rigid weights, and exporting skinned
  glTF with `export_skins=True, export_animations=True, export_apply=False`).

### PC-05 — Missing triangulation before glTF tangent export
- **Status:** done | **Hits:** 1 | **Area:** blender_side | **Added:** 2026-11-29 | **Closed:** 2026-11-29
- **Symptom:** Curved quad/n-gon meshes emit Blender warnings (`Could not calculate tangents.
  Please try to triangulate the mesh first`) and produce broken normal-map shading in engines.
- **Workaround used:** Triangulated every bmesh explicitly before glTF export.
- **Resolution:** `prepare_geometry()` applies `TRIANGULATE` and `export()` enables
  `export_normals=True, export_tangents=True, export_texcoords=True` cleanly.

### PC-06 — Sharp weight seams at flexing joints after `DATA_TRANSFER` skinning
- **Status:** done | **Hits:** 1 | **Area:** blender_side | **Added:** 2026-11-29 | **Closed:** 2026-11-29
- **Symptom:** `POLYINTERP_NEAREST` weight transfer onto thick multi-part armor crossing shoulder/torso
  boundaries leaves sharp vertex-weight jumps that pinch corners when posed out of T-pose.
- **Workaround used:** Manually edited weights or detached parts onto rigid bones.
- **Resolution:** Added a `vertex_group_smooth(group_select_mode="ALL", factor=0.5, repeat=2)` pass
  in `attach_to_rig()` before 4-bone limiting and normalization.

### PC-07 — Wireframe preview spikes on beveled thin-shell meshes
- **Status:** done | **Hits:** 1 | **Area:** blender_side | **Added:** 2026-11-29 | **Closed:** 2026-11-29
- **Symptom:** Blender's `WIREFRAME` modifier defaults to `use_even_offset=True`, shooting long miter
  spikes in the sheet's `wire` view on acute triangles created by `--bevel`.
- **Workaround used:** Ignored visual spikes in the `wire` panel.
- **Resolution:** Disabled `mod.use_even_offset = False` in `job.py::wire_copy()`.
