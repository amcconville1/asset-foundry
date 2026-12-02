# Art & Asset Bible Guide

AI agents generate far more coherent 3D assets when every round starts from the same short visual contract instead of ad-hoc prompts. This guide shows how to keep a one-page **Art & Asset Bible**, wire it into `profile.toml`, and run the full `brief -> build -> review -> export` loop.

## 1. Write a one-page Art & Asset Bible

Keep it under one page of concrete, checkable rules (e.g. `docs/art-bible.md` in your own project). Skip lore and adjectives; specify geometry, proportion, and silhouette:

```markdown
# Project Art Bible

## Silhouette & readability
- Every asset must read clearly at 30 m in pure black silhouette.
- Use bold primary forms and clear step changes; avoid sub-2 cm details that vanish on screen.
- Favour slight asymmetry or tapering over uniform boxes and cylinders.

## Scale & grounding
- Units are metres; human reference height is 1.8 m.
- Props rest cleanly at z = 0 with a grounded base.
- Held weapons balance around the `grip` socket.

## Material regions
- Assign only named regions (`metal`, `trim`, `wrap`, `stone`, `wood`, `glass`).
- Recipes never encode shaders or textures; the target engine maps region names to materials.

## Avoid
- Floating detached parts, razor-thin plates (< 1.5 cm), or dense high-segment curves that blow tri budgets.
```

## 2. Wire it into `profile.toml`

Add a `[style]` section and optional per-family `guidance` and `export_dir` keys in your project's profile. Paths in `bible` and `export_dir` resolve relative to `[foundry] root`:

```toml
[foundry]
root = "."
catalog = "out/catalog"
parallel = 4

[style]
bible = ["docs/art-bible.md"]
rules = [
  "Bold primary silhouettes; skip fine surface noise that vanishes at 30 m.",
  "Every variant in a round must explore a distinct silhouette or proportion.",
]

[family.weapon]
tri_budget = 500
sockets = ["grip"]
size_min = 0.2
size_max = 3.2
extent = 3.0
round_first = 12
round_next = 4
guidance = "Wide blades and clear guard silhouettes; grip fits two hands."
export_dir = "assets/weapons"

[family.prop]
tri_budget = 800
round_first = 8
round_next = 4
guidance = "Grounded bases with clear negative space or stepped tops."
export_dir = "assets/props"
```

## 3. Run the agent loop

### Round 1: fan out from the brief

```bash
export FOUNDRY_PROFILE=profile.toml
foundry new greatswords --family weapon --ask "heavy two-handers, readable at 30 m"
foundry brief greatswords
```

`foundry brief` outputs one prompt-ready packet containing:
- your `[style]` rules and excerpts from every `bible` document,
- the family's budgets, size bounds, region names, and `guidance`,
- schemas (params, defaults, anchors, axes) for every builder matching that family,
- exact next CLI commands.

Pass `--json` when feeding a tool or script. Give the brief to an AI agent to author the first batch of JSON recipes, then validate and build in parallel:

```bash
foundry check recipes/*.json
foundry round new greatswords recipes/*.json --brief "twelve distinct takes on silhouette and guard"
```

`round new` validates the whole batch (including checking every recipe's `family` matches the collection), builds variants in parallel, and writes:
- `<catalog>/greatswords/round-1/round_sheet.png` — a compact contact sheet of every variant (ID, PASS/FAIL, tris, 3/4 view, silhouette),
- `<catalog>/greatswords/round-1/<id>/sheet.png` — the full turnaround, wireframe, scale, and distance silhouettes per variant.

### Visual check and submit

Inspect `round_sheet.png` and individual `sheet.png` files before handing the round to a human reviewer:

```bash
foundry round fix greatswords r1-C fixed_c.json   # validates before replacing, then rebuilds
foundry round drop greatswords r1-F               # remove an unworkable take
foundry round submit greatswords                  # refuses unless every variant passes
```

### Human review

```bash
foundry review   # opens http://127.0.0.1:8766/
```

Scroll the round with arrow keys, toggle turntable (`T`) and wireframe (`W`), mark variants Like (`L`), Cut (`X`), or Use (`U`), and place Pin (`P`), Arrow (`D`), or Lasso (`A`) marks on exact spots. Click **Round reviewed** when finished.

### Round 2+: iterate with inline parents and marks

```bash
foundry brief greatswords
```

Once round 1 is reviewed, `foundry brief` automatically includes:
- all reviewer comments and marks resolved into part/axis terms (e.g. `arrow +0.200 m along to_tip (changes length)`),
- the full inline `recipe.json` of every `like` and `use` variant so the agent can fork directly from winning geometry,
- updated next commands for round 2.

Pass `--round N` to generate a brief anchored to a specific round (`--round 0` omits feedback).

### Export finished assets

When one or more variants are marked **Use**:

```bash
foundry export greatswords --close
```

This copies every `use` variant's `model.glb`, `recipe.json`, `parts.json`, and `report.json` into the family's `export_dir` (or `--out DIR`), writes a `manifest.json` recording mesh hashes and lineage, and (with `--close`) marks the collection `done`.

## 4. Style Contract, Golden Anchors & Automated Style Evals

Prose bibles drift once you scale past a few assets. Wire a structured **`style.toml` contract** and lock one **Golden Anchor** per core family so agents replicate a proven style instead of guessing:

```bash
foundry style init                          # scaffolds style.toml with TODO checklists
foundry style status                        # exits 0 only when TODOs are filled & required anchors locked
foundry style anchor weapon swords r2-B     # copies winning recipe/sheet/silhouette into anchors/weapon/
```

Add `contract = "style.toml"` under `[style]` in `profile.toml`. Every `foundry brief` then injects the structured style contract and the family's locked Golden Anchor recipe + sheet automatically.

### Two family approval tiers: `human` vs `eval`

Split families by how much human taste they require:
- **`approval = "human"` (default):** heroes, weapons, key enemies, signature landmarks. Run `foundry eval <collection>` as a pre-flight filter, then review in `foundry review` and lock the winner as a Golden Anchor.
- **`approval = "eval"`:** world-dressing families (rocks, flora, minor props, debris). Configure deterministic style rules on the family (`grounded = true`, `aspect_min`/`aspect_max`, `region_max_share`, `min_silhouette_px`) and optionally set `critic_cmd` in `style.toml` for a vision-model critic, then run hands-off:

```bash
foundry eval boulders --auto-approve        # checks geometry, silhouettes, diversity & optional critic
foundry export boulders --close             # exports every auto-approved 'use' variant
```

`--auto-approve` is refused on `approval = "human"` families so automated runs never bypass human taste.

### External vision critic protocol (`critic_cmd`)

Set `critic_cmd = "python my_critic.py"` under `[eval]` in `style.toml` (or pass `--critic-cmd`). For each Tier-1 passing variant, the command receives one JSON object on `stdin` (`collection`, `family`, `variant`, `sheet`, `anchor_sheet`, `anchor_recipe`, `recipe`, `style_contract`, `style_rules`, `stats`) and prints JSON to `stdout`:

```json
{"score": 0.86, "passed": true, "summary": "silhouette and taper match anchor", "fixes": []}
```
