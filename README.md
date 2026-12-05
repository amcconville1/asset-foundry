# asset-foundry

Recipe-built 3D assets, made in parallel **variant rounds** and reviewed in a **catalog**.

You ask for an asset. An agent (or you) writes a small JSON recipe per variant, and the
foundry builds 5–20 of them at once, checks each against your budgets and renders a sheet.
You scroll the round in a local review page: like, cut or comment on each variant, and pin,
arrow or lasso the exact spot you mean. The next round is made from your notes, and rounds
repeat until one to three variants are worth using.

It is built for working with AI agents. Every command prints short, fixable output; every
rule failure says how to fix the recipe; your marks come back as part terms ("blade, 95% to
the tip, +0.23 m along its length") rather than screen pixels. It works just as well by
hand.

![one variant's sheet: turnaround, wireframe, scale and silhouettes](docs/sheet-example.png)

## What it does

- **Recipes, not modelling.** An asset is a JSON list of parts (`blade`, `guard`, `grip`,
  `lathe`, `block`, `loft`, `tube_spline`, `displaced_blob`, ...) placed on each other's
  anchors or arrayed with `repeat`. Same recipe and seed, same mesh.
- **Shapes in pure Rust.** Geometry, optional per-vertex colors (`COLOR_0`), explicit UVs,
  GLB 2.0 fast-path export (`--export-only`), and PNG sheet compositing are built without
  Blender or Python/Pillow, so they are fast, deterministic, and unit-testable. Blender runs
  headless (`assets/blender_side/`) when rendering or Cycles-baking/beveling/skinning.
- **Checks before anyone looks.** Tri budget, closed mesh (with automatic per-region
  open-card exemption for `double_sided` / alpha-masked regions), outward normals, sockets,
  grounding, and size range, per asset family.
- **Sheets, 2×2 mockups & visual diffs.** Diagnostic turnaround/wireframe/silhouette sheets
  (`sheet.png`), full-res 2×2 presentation grids (`--mockup`), and side-by-side + overlay
  reference diffs (`foundry compare`).
- **Declarative character assembly & animation.** One 29-bone humanoid rig (`foundry rig`),
  parallel multi-part assembly & skinning (`foundry assemble` with `bone_map` renaming), and
  IK/FK clip baking (`foundry anim --still-frame`).
- **Rounds with lineage.** Each variant records which earlier variants it came from and
  which notes it answers.
- **A review page.** 3D view, sheet and side-by-side compare; like / cut / use by key;
  pin, arrow and lasso marks; notes per reviewer. Local only, works offline.
- **Game-agnostic.** A profile (TOML) sets your families, budgets, reference figure, view
  distances and hooks. Nothing here assumes an engine; the export is binary glTF, Y-up.

## Install

Needs [Rust](https://www.rust-lang.org/) 1.88+ and [Blender](https://www.blender.org/) 5.1+
(for renders, Cycles baking, beveling, and rig/anim jobs; recipes, checks, `--export-only`
GLB export, and unit tests run without it).

```bash
git clone <this repo> && cd asset-foundry
cargo build --release     # builds target/release/foundry (add to PATH or cargo install --path crates/foundry-cli)
foundry doctor            # finds Blender, lists parts and families
cargo test --workspace    # unit tests, no Blender needed
```

Blender is found from the profile's `[foundry] blender`, then `$BLENDER`, then `PATH`, then
the newest standard Windows install.

## Quick start

```bash
foundry guide                                                                    # compact agent/user quick reference
foundry --profile examples/profile.toml build examples/weapon/greatsword.json    # full build + sheet.png
foundry --profile examples/profile.toml build examples/weapon/greatsword.json --mockup       # also write 2x2 mockup.png
foundry --profile examples/profile.toml build examples/weapon/greatsword.json --export-only  # fast GLB export, skip renders
foundry compare out/renders/front.png reference.png --out out/compare.png        # side-by-side + 50% overlay diff
```

It prints PASS or FAIL, the tri count, size and mesh hash, any failed rule with its fix (naming the offending part), and the path of `sheet.png`. **Look at the sheet.**

## Rounds

```bash
export FOUNDRY_PROFILE=examples/profile.toml
foundry new swords --family weapon --ask "heavy two-handers, readable at 30 m"
foundry brief swords                         # prompt-ready packet: art bible, budgets, parts, feedback
foundry round new swords my_recipes/*.json --brief "twelve takes on the form"   # builds in parallel + round_sheet.png
foundry round fix swords r1-C fixed.json     # replace one recipe and rebuild it
foundry round drop swords r1-F               # take one out before submitting
foundry round submit swords                  # refuses unless every variant passes
foundry review                               # the review page: http://127.0.0.1:8766/
foundry feedback swords                      # after "Round reviewed": what to make next
foundry export swords --close                # copy "use" variants + manifest.json, mark done
foundry status
```

See [docs/art-bible-guide.md](docs/art-bible-guide.md) for wiring a one-page Art & Asset Bible into `[style]` and running the full agent loop.

A recipe in a round may carry `"brief"` (one line: the take) and
`"lineage": {"parents": ["r1-B"], "answers": ["r1-B: heavier guard"]}`.

**Review page keys:** arrows move · `L` like · `X` cut · `U` use · `0` clear · `C` comment ·
`Space` add to compare · `S` 3D/sheet · `V` compare · `T` turntable · `W` wireframe ·
`P` pin · `D` arrow · `A` lasso · `Esc` stop marking · `Z` undo. Verdicts save as you go,
one set per reviewer. "Round reviewed" hands the round back.

`foundry feedback` prints the reviewed round grouped as use / liked / cut / no verdict, with
every comment and mark in part terms, ready to plan the next round from (`--json` for
tools).

## Recipes

```json
{
  "family": "weapon", "name": "greatsword", "seed": 1,
  "parts": [
    {"id": "blade", "part": "blade", "length": 1.9, "width": 0.25, "outline": [[0, 1], [0.85, 0.92], [1, 0]]},
    {"id": "guard", "part": "guard", "at": "blade.base", "span": 0.58},
    {"id": "grip",  "part": "grip",  "at": "guard.back", "length": 0.55},
    {"id": "pommel", "part": "lathe", "at": "grip.end", "region": "trim", "profile": [[0.05, 0], [0.075, 0.03], [0, 0.1]]}
  ],
  "sockets": {"grip": "grip.mid"},
  "origin": "grip"
}
```

- Axes: x right, y forward, z up, metres.
- `part` names a builder; every other key is that builder's parameter (`foundry parts <name>`).
- `at` puts the part's origin on an earlier part's anchor (or `"world"` for world origin).
  Placement keys: `offset` `[x, y, z]` in the anchor's frame (applied before rotation),
  `rotate` `[rx, ry, rz]` (intrinsic XYZ degrees), `turn` (degrees about local z), `repeat`
  (`{"count": N, "offset": [dx,dy,dz], "turn": deg, "rotate": [rx,ry,rz]}` for linear/radial
  arrays), `mirror` (adds a copy mirrored across x), `region`. Run `foundry guide` for the
  full compact reference.
- `region` names a material region (exported as a named material slot). Profiles can define
  plain-export or Cycles-baked PBR `region_materials` (`base`, `metallic`, `roughness`,
  `coat_weight`, `emission`, `texture`, `tint`, `normal_map`, `roughness_map`, `alpha_mode`,
  `double_sided`, `tint_space = "srgb"`).
- `sockets` export as empty nodes; `origin` moves one socket to the model's origin.
- Unknown keys, parts and anchors are errors that list what is allowed.

More in `examples/`: a sword, a bottle and a pillar.

## Humanoid Rigs, Concept-to-3D & Animations

All character workflows target one shared 29-bone humanoid skeleton (`foundry_core::rig::BONE_NAMES`) with standard weapon/equipment sockets (`socket_hand_r`, `socket_hand_l`, `socket_forearm_l`, `socket_back`, `socket_hip_l`, `socket_hip_r`):

```bash
# 1. Procedural sculpted humanoid rig from JSON proportions + silhouette features (grounded at z=0, optional hide_regions)
foundry rig examples/rig_hero.json --out out/hero

# 2. Assemble a rig + modular armor/cloth/weapon recipes or GLBs into one unified skinned model.glb
#    (builds recipe attachments in parallel, deduplicates materials, supports bone/mirror_bone/transfer + exclude_bones + bone_map)
foundry assemble manifest.json --out out/assembled

# 3. Concept-to-3D -> Blender decimate, orthographic UV projection, and universal auto-rigging
foundry concept-rig concept_apose.png --out out/hero_3d --target-tris 8500 --gpu-python /path/to/cuda-venv/python

#    Or normalize, UV-project and auto-rig any existing sculpted .glb (no GPU/PyTorch needed)
foundry concept-rig --mesh sculpt.glb concept_apose.png --out out/hero_3d --target-tris 8500

# 4. Bake IK poses, locomotion cycles, swing arcs and additive moods onto any universal rig (+ optional EEVEE pose.png)
foundry anim examples/anim_basic.json --out out/anims --rig out/assembled/model.glb --still-frame 0
foundry review --dir out/anims --no-open
```

Optional local GPU image-to-3D (`Hunyuan3D-2mini-turbo` via `diffusers`) can run in a separate CUDA Python venv passed via `--gpu-python` (or `$FOUNDRY_GPU_PYTHON`), keeping the standalone `foundry` binary zero-dependency.

## Builders

| Part | Makes |
|---|---|
| `lathe` | a profile turned round an axis: pommels, bottles, pots, pillars |
| `block` | a box with chamfered corners and taper: bricks, slabs, crates, plinths |
| `loft` | sections stacked up z (rect, lens or round): hafts, posts, columns, crystals |
| `blade`, `guard`, `grip` | held-weapon parts |
| `tube_spline` | tapered, optionally fluted/twisted 3D spline with flow UVs & color gradient: branches, ropes, pipes, horns |
| `displaced_blob` | seeded 3D-noise hull with bottom flattening & vertical vertex-color gradient: rocks, foliage, clouds, mounds |

`foundry parts` prints each one's parameters, defaults, anchors and axes from the code.

### Adding a builder or plugin

- **External JSON plugin protocol (`--describe` / `--build`):** Wire any executable or script
  in `profile.toml` under `[foundry] plugins = ["my_plugin"]`. `foundry` calls `<cmd> --describe`
  to load `PartSpec` descriptors and pipes `{"part", "params", "seed", "region"}` to
  `<cmd> --build` on stdin, reading mesh JSON (`verts`, `faces`, `regions`, optional
  `colors`/`uvs`, `anchors`, `spans`) from stdout.
- **Legacy Python `@part` modules (`tools/plugin_shim.py`):** Existing `@part` modules wired
  via `[foundry] parts` and `parts_path` continue to work via the embedded `tools/plugin_shim.py`
  stdio adapter (no host `foundry` Python package install needed).
- **Built-in builders:** Live in `crates/foundry-core/src/parts/`. A builder constructs its
  mesh in its own frame (attach point at the origin, `+z` pointing away from its parent) and
  returns the mesh, its anchors, and the real spans of its parameter axes (which is how marks
  become part terms). Add it to the core tests that check every builder makes a closed,
  outward mesh.

## Profile

A TOML file; `examples/profile.toml` documents every key. `[foundry]` (root, blender,
catalog, parallel, reference, plugins, parts, parts_path), `[style]` (bible, rules), `[views]`
(silhouette distances), `[family.<name>]` (tri_budget, sockets, size_min/max, allow_open,
extent, reference_offset, round_first, round_next, region_tints, guidance, export_dir) and
`[hooks]` (commands run when a round is ready or reviewed).

## Outputs

Each variant's folder holds `recipe.json`, `model.glb` (one merged mesh plus socket nodes),
`parts.glb` (one node per part, for the review page), `parts.json` (each part's frame,
anchors and axes), `report.json` (stats and rule results), `renders/` and `sheet.png`.
Collections live under the profile's `catalog` as plain files.

## Contributing

See `CONTRIBUTING.md` (people) and `AGENTS.md` (AI agents). The short version: tests pass
without Blender, errors say how to fix, and nothing from your own projects comes into this
repo (a pre-commit check helps: `git config core.hooksPath tools/hooks`).

## Benchmarks

`foundry bench` runs blind A/B evaluations comparing `asset-foundry` against a raw
Blender baseline across reference images (measuring wall time, tokens, cost, geometry/rig
deform checks, and reshuffled blind multi-judge quality). See [bench/README.md](bench/README.md).

## Status

Active and used for weapons, props, architecture, vehicles, organic assets, and rigged
characters (pure-Rust core & CLI with zero Blender/Python runtime dependency for recipe
checks, `--export-only` GLB export, and sheet compositing). Not built yet: an MCP server
for agents (the CLI covers the same ground today) and parent marks redrawn on child variants.
See `CONTRIBUTING.md`.

## Licence

MIT, see `LICENSE`. Third-party notices: `THIRD_PARTY_NOTICES.md`.
