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

### PC-08 — `offset` is applied after `turn`, in the turned frame (README says the anchor's frame)
- **Status:** done (d05716d) | **Hits:** 2 | **Area:** recipe | **Added:** 2026-12-01 | **Closed:** 2026-12-02
- **Symptom:** `"turn": 180, "offset": [0, 0.07, z]` lands at y = -0.07. `recipe._place` turns the
  frame, then offsets in it. Nothing fails and every rule passes; parts land mirrored or meet at
  the centre, found only by looking at a render.
- **Workaround used:** A recipe generator that pre-rotates offsets for turned parts.
- **Resolution:** `recipe._place_from` applies `offset` in the anchor's frame before `rotate` and `turn`.

### PC-09 — Placement only turns about z: no tilt, no aim, no placing on a bone
- **Status:** done (d05716d) | **Hits:** 2 | **Area:** recipe | **Added:** 2026-12-01 | **Closed:** 2026-12-02
- **Symptom:** A part cannot be tilted, so nothing fits an A-pose arm or follows a curved surface,
  and the first part of a recipe cannot be placed at all. Several anchors (`base` of `shell_lame`
  and `blade`) face down, so children go the wrong way.
- **Workaround used:** A hidden pivot part whose anchors give an arbitrary frame; arm pieces built
  in their own frame and placed with custom Blender code.
- **Resolution:** Added `rotate: [rx, ry, rz]` intrinsic XYZ degrees and `at: "world"` on any part including root.

### PC-10 — No way to assemble one character file from a rig and several skinned builds
- **Status:** done (d05716d, 5c22fcc) | **Hits:** 2 | **Area:** blender_side | **Added:** 2026-12-01 | **Closed:** 2026-12-02
- **Symptom:** One build takes one `--skin-mode`, so rigid pieces and blended pieces need separate
  builds; `attach_to_rig` drops the rig's body mesh and each `model.glb` carries its own copy of
  the armature. `mirror` cannot be combined with `--skin-mode bone` per side. `foundry anim`'s
  armour list binds pieces to one rig, but only for its preview.
- **Workaround used:** A custom Blender script to retarget, join, parent the prop to the hand bone
  and export.
- **Resolution:** Added `foundry assemble` (parallel recipe builds, `mirror_bone`, `exclude_bones`, `bone_map`, unified skinned `model.glb`).

### PC-11 — Plain export materials stop at a flat tint (no emission, fixed metallic by region name)
- **Status:** done (d05716d) | **Hits:** 2 | **Area:** blender_side | **Added:** 2026-12-01 | **Closed:** 2026-12-02
- **Symptom:** `region_tints` gives base colour only; metallic and roughness are fixed for regions
  literally named `metal` or `trim`; there is no emission anywhere. `region_materials` applies only
  with `--bake`. Export shading is all flat or all smooth, with no sharp-by-angle.
- **Workaround used:** Set metallic, roughness and emission per region name in a custom script.
- **Resolution:** `region_materials` (metallic, roughness, emission, maps) works on both plain export and `--bake`; added `smooth_angle` sharp-by-angle `EDGE_SPLIT`.

### PC-12 — Recipes face +y, the rig faces -y
- **Status:** done (d05716d) | **Hits:** 2 | **Area:** sheet | **Added:** 2026-12-01 | **Closed:** 2026-12-02
- **Symptom:** A piece authored to fit `foundry rig` output shows its back in the sheet's `front`
  panel and its front in `back`.
- **Workaround used:** Ignored the panel labels.
- **Resolution:** Added `[family.<name>] front = "-y"` profile option respected by `sheet.py` and renders.

### PC-13 — `--no-render` skips Blender entirely: no `model.glb`, `--rig` silently ignored
- **Status:** done (d05716d, c1b2ee9) | **Hits:** 2 | **Area:** cli | **Added:** 2026-12-01 | **Closed:** 2026-12-06
- **Symptom:** `foundry build --no-render` prints PASS with a new hash but writes no model and
  applies no skinning, so the next step uses a stale file. There is no "export, skip the renders"
  mode, so each iteration pays for renders nobody reads.
- **Workaround used:** Rebuilt without the flag.
- **Resolution:** Added `--export-only` (now pure-Python GLB 2.0 fast-path when no bake/bevel/skinning is needed) and warning when `--no-render` skips skinning.

### PC-14 — The glTF importer's bone-shape "Icosphere" mesh is picked up as the model
- **Status:** open | **Hits:** 2 | **Area:** blender_side | **Added:** 2026-12-01
- **Symptom:** Importing any `rig.glb` or skinned `model.glb` adds an `Icosphere` mesh; a script
  that takes "the mesh" joins into it (80 to 344 triangles, bounds of +/-1 m). The foundry handles
  this inside `concept_rig_job.import_raw_mesh` but does not expose it.
- **Workaround used:** `import_scene.gltf(..., disable_bone_shape=True)`.

### PC-15 — Sheets and pose strips are too small to check a character
- **Status:** done (d05716d, 5c22fcc) | **Hits:** 2 | **Area:** sheet | **Added:** 2026-12-01 | **Closed:** 2026-12-02
- **Symptom:** Build sheets are about 300 px a panel for a 2.8 m extent and do not draw the rig body
  under skinned pieces; the rig turnaround is 512 px; anim strips are 320 px workbench renders.
- **Workaround used:** Custom EEVEE turnaround and pose renders.
- **Resolution:** Added `sheet_cell`, `render_size`, `show_rig_body`, and full-res 2x2 `--mockup`.

### PC-16 — Rig and anim spec formats exist only in the source
- **Status:** done (9ddd49b) | **Hits:** 2 | **Area:** docs | **Added:** 2026-12-01
- **Symptom:** `foundry rig -h` and `foundry anim -h` show flags but not the JSON keys, and
  `examples/` has no rig or anim spec. Agents read `rig/humanoid.py`, `blender_side/rig_job.py`,
  `anim/spec.py` and `blender_side/anim_job.py` to find them (16 to 18 tool calls per run, carried
  in context for the rest of the run).
- **Workaround used:** Read the source.

### PC-17 — No character parts in the box
- **Status:** open | **Hits:** 1 | **Area:** parts | **Added:** 2026-12-01
- **Symptom:** None of the ten builders makes a limb plate along an arbitrary axis, a helm shell,
  fur, a torn hem or a raised glyph; `shell_lame` sections are circular only; `pleated_cloth` has
  no ragged edge.
- **Workaround used:** Six custom builders through the profile's `parts` hook (about 230 lines).

### PC-18 — Rig body dips below the ground and pokes through skinned armour
- **Status:** done (d05716d, 5c22fcc) | **Hits:** 1 | **Area:** rig | **Added:** 2026-12-01 | **Closed:** 2026-12-02
- **Symptom:** `foundry rig` output has toe vertices at z = -0.03, and the body shows through
  transfer-skinned pieces at the chest. No option to cull covered faces or to name bones.
- **Workaround used:** Clamped the toes, shrank the body proportions, renamed bones in a script.
- **Resolution:** Rig feet auto-clamp to `z >= 0.0`; added `hide_regions` and `bone_map`.

### PC-19 — Blender glTF exporter re-emits constant `scale` and non-pelvis `translation` channels on `foundry anim`
- **Status:** done | **Hits:** 3 | **Area:** anim | **Added:** 2026-12-03 | **Closed:** 2026-12-03
- **Symptom:** Even after `anim_job.py` strips `.scale` and non-root/pelvis `.location` F-curves, Blender's glTF exporter (`export_force_sampling=True`) writes all 87 TRS channels across 29 bones, tripping `foundry anim-check` warnings on every bake.
- **Workaround used:** All 3 animation eval runs wrote custom Python GLB channel-stripping scripts.
- **Resolution:** Added pure-Python `strip_glb_animation_channels()` in `foundry/anim/check.py` and invoked it automatically in `foundry/anim/baker.py` after export (unless `keep_all_locations` is set).

### PC-20 — In-place treadmill cycles trip world-space `foot_slide_m` QA warning
- **Status:** done | **Hits:** 1 | **Area:** anim | **Added:** 2026-12-03 | **Closed:** 2026-12-03
- **Symptom:** On `in_place` walk cycles, grounded feet intentionally glide backward at constant stride velocity, triggering a false-positive `foot slide > 0.045m` QA warning.
- **Workaround used:** Ignored the QA warning on treadmill cycles.
- **Resolution:** Updated `evaluate_clip_qa(..., in_place_cycle=True)` in `foundry/anim/qa.py` to measure deviation from median stance velocity on in-place cycles.

### PC-21 — `foundry guide` omitted most `swing` keys and the `+Z` weapon aim-axis convention
- **Status:** done | **Hits:** 2 | **Area:** docs | **Added:** 2026-12-03 | **Closed:** 2026-12-03
- **Symptom:** Agents had to read `foundry/anim/spec.py` directly to discover `windup_frac`/`contact_frac`/`twist_windup` and bent wrists downward until discovering `aim_r` tracks bone `+Z`.
- **Workaround used:** Read `foundry/anim/spec.py` and `foundry/blender_side/anim_job.py`.
- **Resolution:** Expanded `foundry/guide.py` §6 with full `cycle`/`swing` keys and an explicit `+Z` aim-axis note.

### PC-22 — `lower_arm_l` tail chopped in half on glTF import (`socket_forearm_l` sibling child)
- **Status:** done | **Hits:** 4 | **Area:** anim | **Added:** 2026-12-03 | **Closed:** 2026-12-03
- **Symptom:** Because `lower_arm_l` has two children (`hand_l` and `socket_forearm_l`), Blender's glTF importer (`bone_heuristic="BLENDER"`) places `lower_arm_l.tail` at the average of both children (0.153 m instead of 0.281 m), causing left-arm IK to overshoot by ~13 cm and emit false `reach 0.46m` warnings on every two-handed clip.
- **Workaround used:** Solved a custom 2-bone IK pre-compensation script outside the foundry.
- **Resolution:** In `foundry/blender_side/anim_job.py::import_rig()`, snap `lower_arm_l/r.tail` to `hand_l/r.head` and `shin_l/r.tail` to `foot_l/r.head` in Edit mode right after glTF import.

### PC-23 — `expand_swing` overrides clip-level `elbow_pole`
- **Status:** done | **Hits:** 1 | **Area:** anim | **Added:** 2026-12-03 | **Closed:** 2026-12-03
- **Symptom:** `expand_swing` unconditionally wrote per-key `elbow` poles, ignoring clip-level `elbow_pole` so overhead vertical swings could not tune poles to prevent IK flips.
- **Workaround used:** Dumped expanded keys to a `poses` clip and replaced `elbow` per key.
- **Resolution:** `expand_swing` in `foundry/anim/spec.py` now respects clip-level `elbow_pole["R"]` / `elbow_pole["L"]` when provided.

### PC-24 — `pop_frames` QA warning omitted bone names and `sheet.py` hardcoded `"3/4"` on first view
- **Status:** done | **Hits:** 2 | **Area:** anim | **Added:** 2026-12-03 | **Closed:** 2026-12-03
- **Symptom:** `anim_report.json` flagged `rotation pop` frame numbers without naming the popping bone, and `--views front,side` labeled the first row `"3/4"`.
- **Workaround used:** Wrote a custom GLB angle-step probe script.
- **Resolution:** Added `pop_details` (`[{frame, bone, deg}]`) and bone-named warnings in `foundry/anim/qa.py`, and read `strip_frames[0]["view"]` in `foundry/anim/sheet.py`.

### PC-25 — `foundry guide` omitted anim coordinate axes, `two_handed_grip` units, `ease` enum, and `peak@` meaning
- **Status:** done | **Hits:** 3 | **Area:** docs | **Added:** 2026-12-03 | **Closed:** 2026-12-03
- **Symptom:** Agents guessed `-Y` forward or passed `two_handed_grip: 1.0` (treating it as a weight instead of metres) and had to read source to find `ease` values and `peak@` meaning.
- **Workaround used:** Read `foundry/anim/spec.py` and `foundry/blender_side/anim_job.py`.
- **Resolution:** Documented all conventions and remaining `cycle` keys concisely in `foundry/guide.py` §6.

### PC-26 — Missing built-in `ring`/torus, 12-edge `block` chamfer, and hollow/flat-aligned `lathe` options
- **Status:** done | **Hits:** 1 | **Area:** parts | **Added:** 2026-12-06 | **Closed:** 2026-12-06
- **Symptom:** Built-in primitives lack a `ring`/torus builder, `block` chamfers only its 4 vertical edges rather than all 12 box edges, and `lathe` has no built-in hollow-wall thickness or flat-side alignment option for polygonal profiles.
- **Workaround used:** Wrote custom plain-Python `@part` builders or approximated rings and chamfered blocks from multiple stacked parts.
- **Resolution:** Added built-in `ring` primitive (`243eb23`), `block.chamfer_ends` for 12-edge bevels, and `lathe` `wall`/`radius_mode`/`flat_front` options in `foundry/parts/primitives.py` with full unit test coverage and updated `foundry/guide.py`.

### PC-27 — `--mockup` three-quarter framing clips wide/tall assets and `foundry compare` stretches single renders onto multi-panel references
- **Status:** done | **Hits:** 1 | **Area:** sheet | **Added:** 2026-12-06 | **Closed:** 2026-12-07
- **Symptom:** The `--mockup` three-quarter camera sizes its frame from `1.15 * max(size)` rather than projected bounding-box extents, clipping wide or tall assets at the corners; `foundry compare` resizes a single render to match the reference's full aspect ratio, stretching it when the reference image is a multi-panel sheet.
- **Workaround used:** Adjusted camera framing in custom render scripts or cropped references to single panels before running `foundry compare`.
- **Resolution:** Auto-framed `foundry build` views (when family `extent` is unset) now use camera-projected bounding-box extents (`projected_extent` / `view_extent` in `foundry/sheet.py` and `foundry/blender_side/job.py`), and `foundry compare` uses aspect-preserving overlay fitting (`fit_inside`) with `--stack auto|horizontal|vertical` without upscaling narrower renders.

### PC-28 — Missing `foundry diff` (revision verification) and multi-asset set/round presentation sheet command
- **Status:** done | **Hits:** 1 | **Area:** cli | **Added:** 2026-12-06 | **Closed:** 2026-12-07
- **Symptom:** When revising an asset against an earlier build or presenting a matching set/round of variants, there is no built-in `foundry diff` command to compare before/after renders and stats, nor a standalone multi-asset presentation sheet command outside `foundry round new`.
- **Workaround used:** Composed side-by-side comparison strips and multi-asset contact sheets with ad-hoc Pillow scripts.
- **Resolution:** Added pure-Python GLB inspection, relative-scale layout, and revision diff in `foundry/lineup.py`, studio lineup renderer `foundry/blender_side/lineup_job.py`, `sheet.compose_lineup`/`sheet.compose_diff`, and CLI commands `foundry lineup` and `foundry diff`.
