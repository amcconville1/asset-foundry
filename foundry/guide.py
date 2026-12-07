"""Compact agent reference printed by `foundry guide` (under 130 lines).

Gives an agent everything it needs to author recipes, custom parts, profiles, rigs and
animations in one read instead of inspecting source files.
"""

from __future__ import annotations

GUIDE_TEXT = """\
# asset-foundry — Quick Agent Guide

## 1. Coordinates & Front Convention
- Right-handed Z-up metres: +X right, +Z up.
- Recipes default to +Y forward (`front = "+y"`). `foundry rig` / Blender characters face -Y.
- Set `front = "-y"` under `[family.<name>]` in `profile.toml` so `sheet.png` labels -Y as Front.
- glTF export converts to Y-up (`export_yup = True`).

## 2. Commands
- `foundry doctor`                                  # verify Blender, profile, loaded parts
- `foundry parts [name]`                            # list every builder, params, anchors, axes
- `foundry check recipe.json`                       # validate JSON keys, ranges, anchors (no Blender)
- `foundry build recipe.json --out dir [--mockup]`    # full build: model.glb, parts.glb, renders, sheet.png (+ 2x2 mockup.png)
- `foundry compare render.png ref.png --out cmp.png`  # side-by-side + overlay visual diff against reference
- `foundry build recipe.json --out dir --export-only` # native GLB 2.0 export without Blender (falls back for bake/bevel/skinning)
- `foundry build recipe.json --out dir --no-render` # pure-Python stats/rules only (no Blender, no GLB!)
- `foundry rig spec.json --out dir`                 # build 29-bone humanoid rig.glb + turnaround.png
- `foundry assemble manifest.json --out dir`        # build recipes (parallel) + join rig + attachments -> model.glb
- `foundry anim spec.json --out dir [--rig r.glb] [--still-frame N]`  # bake clips + optional EEVEE pose.png
- `foundry concept-rig img.png --out dir`           # image/mesh -> decimate -> UV -> auto-rig
- `foundry bench <suite.toml> <step> --out dir`     # blind A/B benchmark (prepare|run|score|report)

## 3. Recipe Placement & Anchors
- Top keys: `family`, `name`, `seed`, `parts`, `sockets`, `origin`, `brief`, `note`, `lineage`.
- Placement keys per part: `id`, `part`, `at`, `offset`, `turn`, `rotate`, `repeat`, `mirror`, `region`, `note`.
- Flat params: `part` names a builder; every other non-placement key is that builder's parameter.
- Minimal recipe skeleton:
  {"family": "prop", "name": "crate", "parts": [
    {"id": "body", "part": "block", "size": [0.6, 0.6, 0.5], "region": "base"},
    {"id": "cap", "part": "lathe", "at": "body.top", "profile": [[0.2, 0], [0.15, 0.08], [0, 0.1]]}
  ], "sockets": {"base": "body.base"}}
- `repeat`: `{"count": N, "offset": [dx,dy,dz], "turn": deg, "rotate": [rx,ry,rz]}` for linear/radial arrays.
- `at`: `"world"` (identity origin, allowed on ANY part including root) or `"<earlier_part_id>.<anchor>"`.
- Order: `offset: [dx, dy, dz]` is applied in the anchor's frame FIRST, then `rotate: [rx, ry, rz]`
  (intrinsic XYZ degrees), then `turn` (Z degrees). `mirror: true` mirrors across world X=0.
- Down-facing anchors: `base` on `blade`, `block`, `lathe`, `loft`, `ring`, `shell_lame`, `arch_voussoirs`
  points `-Z` (children hang downward). Use `at: "world"` or `top` / `mid` for upright placement.

## 4. Custom Plain-Python `@part` Builders
- Built-in builders: run `foundry parts <name>` for exact parameter defaults, min/max ranges, anchors, and axes.
Wire local builders in `profile.toml`:
  [foundry]
  parts_path = "."          # relative to profile root
  parts = ["my_parts"]      # Python module name(s)
Inside `my_parts.py`:
  from foundry.parts import Built, Param, Axis, part
  from foundry.geom import Mesh, sweep, Station, rect, circle
  from foundry import vec
  from foundry.vec import IDENTITY, Frame, frame_from_z
  @part(name="my_part", family="prop", doc="...", region="base",
        params=[Param("width", 1.0, "metres", kind="float", min=0.05)],
        anchors={"base": "bottom", "top": "top"})
  def my_part(p, ctx): ... return Built(mesh, {"base": IDENTITY, "top": Frame((0,0,h))}, {})
- `Param(name, default, doc, kind="float", min=None, max=None)` — kinds: `float`, `int`, `bool`, `str`,
  `vec` (3 numbers), `points` (list of N-number lists; `[]` allowed when default is `[]`).
- `geom` helpers: `Mesh(verts, faces, regions, colors=None, uvs=None)`, `mesh.add_vert(v)`, `mesh.add_face(a,b,c,reg)`,
  `mesh.extend(other)`, `sweep(stations, region)`, `sweep_closed(stations, region)`, `Station(frame, pts2d)`, `rect(w,d)`, `circle(r,n)`, `regular_polygon(r,n,flat_front,radius_mode)`.
- Built-in primitives: `block` (`chamfer`, `chamfer_ends`, `taper`), `lathe` (`wall` for hollow cups, `flat_front`, `radius_mode`), `ring` (torus/custom `section`, `axis: "z"|"y"`, `flat_front`, `radius_mode`).
- Optional per-vertex `mesh.colors` (RGBA, exported as glTF `COLOR_0` and multiplied into Base Color) and
  explicit `mesh.uvs` (`(u,v)` per vert, bypasses box-projection). Built-in organic parts: `tube_spline`, `displaced_blob`.
- `vec` helpers: `vec.add/sub/scale/dot/cross/length/norm`, `Frame(origin, x, y, z)`, `frame_from_z`.
- Multi-region faces: set per-face region strings in `mesh.regions` (same length as `mesh.faces`).

## 5. Materials, Shading & Views (`profile.toml` -> `[family.<name>]`)
- `tint_space = "srgb"` recommended for sRGB RGB triples (auto-converted to linear; default `"linear"` renders noticeably paler on sRGB values).
- `region_tints = { metal = [0.7, 0.72, 0.76], ... }` (unlisted regions warn and fall back to grey).
- `region_materials.<reg>` works on BOTH plain export (`bake = false`) and `--bake`:
    `base`, `edge`, `tint` (multiplies `texture`), `metallic`, `roughness`, `rough_min`, `rough_max`,
    `coat_weight`, `alpha`, `alpha_mode` (`"OPAQUE"|"MASK"|"BLEND"`), `alpha_cutoff`, `double_sided`
    (regions with `double_sided` or `alpha_mode` MASK/BLEND allow open card/cloth geometry automatically),
    `emission` ([r,g,b]), `emission_strength`, `texture` (albedo PNG), `normal_map` (tangent PNG),
    `roughness_map` (grayscale PNG), `uv_scale` ([u, v]), `kind`, `bump_scale`, `bump_strength`.
- Shading: `smooth = true`, `smooth_angle = 40.0` (sharp-by-angle EDGE_SPLIT), `bevel = 0.005`.
- Views: `front = "-y" | "+y"`, `render_size = 512..2048`, `render_engine = "workbench"|"eevee"|"cycles"`,
  `sheet_cell = 300..800` (5 cols wide; `360` -> 1800 px sheet), `show_rig_body = true`.

## 6. Rig, Assemble & Anim Specs (see `examples/rig_hero.json`, `examples/anim_basic.json`)
- `foundry rig` JSON keys: `name`, `proportions` (`height`, `hip_height`, `shoulder_height`,
  `shoulder_width`, `hip_width`, `upper_arm`, `lower_arm`, `hand_len`, `thigh_ratio`, `foot_height`,
  `foot_length`, `head_height`, `torso_depth`, `torso_width`, `limb_thickness`, `a_pose_deg` — tip:
  `45..55` gives natural relaxed arms instead of stiff T-pose), `features` (`shading`, `torso_garment`,
  `hem_style`, `collar_style`, `sleeve_style`, `boot_style`, `head_style`, `belt_style`, `chest_scale`,
  `waist_scale`, `hip_scale`, `head_scale`, `jaw_width`, `hide_regions`: list of `"head"|"torso"|"arms"|"legs"|"feet"`
  to avoid armor poke-through), `materials` (`{region: [r, g, b]}`). Feet auto-clamp to `z >= 0.0`.
  Pass `--rom` to render a 6-pose `rom_sheet.png` skinning stress test; `rig_report.json` includes `skeleton_hash`, `bone_masks`, and `skin_qa`.
- Universal 29 bones: `root`, `pelvis`, `spine_01..03`, `neck`, `head`, `clavicle/upper_arm/lower_arm/hand_l|r`,
  `thigh/shin/foot/toe_l|r`, plus 6 sockets `socket_hand_r|l`, `socket_forearm_l`, `socket_back`, `socket_hip_l|r`.
- `foundry assemble` JSON keys: `name`, `rig`, `keep_body` (bool), `render_size`, `bone_map` (optional `{old: new}` rename),
  `attachments` list of `{id, mesh | recipe, skin_mode: "transfer"|"bone", bone, mirror_bone, exclude_bones,
    transfer_bones, offset, rotate, scale, snap_socket, from_socket, smooth_angle}`.
  Passing `recipe: "path.json"` auto-builds all recipe attachments in parallel (`--export-only`), deduplicates
  materials, skins, and exports one unified `model.glb` + `turnaround.png` + full-res 2x2 `mockup.png`.
- `foundry anim` JSON keys: `name`, `rig`, `fps`, `bone_map`, `armor` (optional .glb list), `props`,
  `poses` (optional `{preset_name: {drop, twist, hand_r, aim_r, ...}}` shared presets), `clips`:
  `{name, kind: "poses"|"cycle"|"swing"|"additive"|"retarget"|"compose", frames, loop, root_motion: "in_place"|"extract_root",
    events: [{frame, name, data?}], keys: [{f, pose?, ease?, drop, shift, bend, twist, lean, hand_r, hand_l,
    aim_r, aim_l, two_handed_grip, elbow, step, toes}]}`.
  Cycle keys: `stride_length`, `stride_width`, `lift_height`, `stance_duty`, `hip_drop`, `hip_bob`, `hip_sway`, `torso_lean`, `torso_twist`, `torso_roll`, `pelvis_twist`, `pelvis_roll`, `arm_swing`, `carry_bob_scale`, `carry_sway_r`, `carry_sway_l`, `carry_aim_sway_deg`, `shoulder_bob`, `carry_hand_r`, `carry_aim_r`, `carry_hand_l`, `carry_aim_l`, `elbow`, `two_handed_grip`.
  Swing keys: `windup_frac`, `contact_frac`, `follow_frac`, `guard_hand_r`, `guard_aim_r`, `guard_twist`, `guard_bend`, `guard_drop`, `arc_center`, `arc_radius`, `arc_start_deg`, `arc_end_deg`, `plane_roll_deg`, `plane_pitch_deg`, `blade_lag_deg`, `twist_windup`, `twist_follow`, `bend_windup`, `bend_impact`, `drop_windup`, `drop_impact`, `lunge_fwd`, `lunge_foot`, `elbow_lift`, `elbow_pole`, `two_handed_grip`.
  Anim conventions: coordinates (`hand_r/l`, `elbow`, `step`, `arc_center`) are character-space `[+X right, +Y forward, +Z up]` metres; `ease` is `"linear"|"smooth"|"in"|"out"`; `two_handed_grip` is hand separation in metres along the blade (`hand_l = hand_r - aim_r * d`, e.g. `0.18..0.24`, NOT a 0..1 weight); `aim_r`/`aim_l`/`carry_aim_*` align bone `+Z` (blade direction, e.g. `[0.0, 0.3, 0.95]` keeps wrists level); arc `0°` = forward, `+90°` = right, `plane_roll_deg: 90` = vertical overhead; sheet `peak@` = clip fraction at max right-hand speed; trail colors = orange windup, green strike, blue recovery.
  Retarget keys: `source` (.glb/.bvh/.fbx), `action?`, `preset` (`"universal"|"mixamo"|"rigify"`), `source_bone_map?`, `start_frame?`, `end_frame?`, `speed_curve?`, `loop_blend_frames?`, `foot_lock?`.
  Compose keys: `base` (earlier clip name), `layers: [{clip, mask: "upper_body"|"lower_body"|"arms_only"|..., weight, mode: "override"|"additive"}]`.
  Run `foundry anim spec.json --check` for pure-Python validation, `foundry anim-check rig.glb animations.glb` to verify rig/clip compatibility, `--views 3/4,side` for dual-angle sheets with arc overlays, and `--still-frame N` for EEVEE `pose.png`.
"""


def render_guide(profile=None) -> str:
    text = GUIDE_TEXT
    if profile and profile.path:
        fams = ", ".join(sorted(profile.families)) or "(none)"
        text += f"\nActive profile: {profile.path} (families: {fams})\n"
    return text
