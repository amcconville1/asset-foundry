# Animation Pipeline Architecture & Tickets

> **Tracker note:** Maintained here as the canonical game-agnostic roadmap and ticket list for `asset-foundry` animation & rigging work.

## Epic — Decoupled Animation Pipeline & Agent-Ready Rig/Anim Tooling

**Goal:** Upgrade `foundry anim` and `foundry rig` from a standalone procedural v1 into a decoupled, observable, agent-ready pipeline: pluggable motion sources (procedural recipes, external `.glb`/`.bvh`/`.fbx`, optional local GPU generators) feeding one deterministic **Blender retarget → compose/polish → automated QA → review** flow.

**Agent-readiness Done-when (applies to every ticket below):**
1. Strict schema validation with fixable error messages (no silently ignored keys).
2. Updated `foundry guide` and tested `examples/`.
3. Pure-Python unit tests (`python -m pytest`, no Blender required) written first.
4. Machine-readable QA metrics in `*_report.json` + high-signal visual inspection output.
5. `python tools/check_private.py` passes cleanly.

---

## Active Tickets (Highest Leverage — Build First)

### T1 — Stage 1a: Strict Anim Schema, Shared Pose Presets, Events & Root Motion
- **Status:** `done` | **Priority:** P0 | **Area:** `foundry/anim/spec.py`, `foundry/blender_side/anim_job.py`, `foundry/cli.py`, `foundry/guide.py`, `examples/anim_basic.json`
- **Problem:** `spec.py` silently ignores unknown keys (`examples/anim_basic.json` currently uses stale keys `pelvis_drop`, `torso_yaw`, `stride`, `lift`); there is no pure-Python pre-flight `check`; clips duplicate guard poses across specs; no authored gameplay event markers or root-motion extraction mode.
- **Scope:**
  - Reject unknown top-level, clip-level, and keyframe-level keys with fixable error messages listing allowed keys.
  - Fix `examples/anim_basic.json` and expand `foundry guide` §6 with complete, accurate `foundry anim` keys.
  - Add `foundry anim --check` (pure-Python validation & expansion summary without launching Blender).
  - Add top-level `"poses": {"name": {...}}` dictionary and keyframe `"pose": "name"` inheritance (with per-key overrides).
  - Add `"events": [{"frame": int, "name": str, "data": {...}}]` validated against `[0, frames]` and exported to `events.json` + `anim_report.json` (with `time_s` and normalized `fraction`).
  - Add `"root_motion": "in_place" | "extract_root"` (default `"in_place"`; `"extract_root"` transfers pelvis horizontal travel to the `root` bone and zeros pelvis XZ drift).

### T2 — Stage 1b: Automated Motion QA, Rotation-Only Track Hygiene & Upgraded Sheets
- **Status:** `done` | **Priority:** P0 | **Area:** `foundry/blender_side/anim_job.py`, `foundry/anim/sheet.py`, `foundry/anim/baker.py`
- **Problem:** `anim_report.json` only reports `contact_fraction` and arm reach. Silent motion bugs (loop-seam jumps, stance foot sliding, floor penetration, 180° quaternion pops, stray non-pelvis translation/scale tracks) go undetected, and single-angle 320 px strips make depth/timing hard for agents to judge.
- **Scope:**
  - Strip scale tracks and non-root/pelvis location tracks on baked actions (opt-out via `"keep_all_locations": true`) so shared clips work across different body proportions.
  - Compute automated QA metrics per clip in `anim_report.json`:
    - `loop_seam_pos_m` & `loop_seam_rot_deg` (frame `0` vs `frames` for looping clips).
    - `foot_slide_m` (max horizontal drift of grounded feet) and `floor_penetration_m` (max depth below `z = 0`).
    - `max_rot_step_deg` & `pop_frames` (flags single-frame bone rotation jumps > 60°).
    - `qa_warnings` summary list with actionable fix hints.
  - Support `--views` (e.g. `3/4,side` dual-angle strips) and draw a **weapon-tip / right-hand arc trail** + phase tint + QA badge on `anim_sheet.png`.

### T3 — Rig Observability: Skeleton Fingerprint, Bone Masks, ROM Stress-Test & `foundry anim-check`
- **Status:** `done` | **Priority:** P0 | **Area:** `foundry/rig/humanoid.py`, `foundry/blender_side/rig_job.py`, `foundry/anim/check.py`, `foundry/cli.py`
- **Problem:** Rig changes can silently break existing animation libraries; skinning defects (armpit collapse, knee pinch, >4 influences) are invisible in A-pose; there is no CLI gate to verify a clip bundle against a target rig.
- **Scope:**
  - Add deterministic `skeleton_hash` (bone names, parent hierarchy, rest-pose head/tail + local axes) and `bone_masks` (`upper_body`, `lower_body`, `left_arm`, `right_arm`, `spine_head`) to `rig_report.json`.
  - Add pure-Python glTF compatibility checker `foundry anim-check <rig.glb> <animations.glb>` (reads glTF JSON directly without Blender: verifies every animation target bone exists in the rig, checks for orphaned tracks, flags unintended scale/non-pelvis translation channels, prints PASS/FAIL + fixable diagnostics).
  - Add skinning weight QA (`max_influences`, `over_4_verts`, `unweighted_verts`, `unnormalized_verts`) to `rig_report.json` / `assemble` reports.
  - Add `--rom` flag to `foundry rig` (and `foundry assemble`) to render a 6-pose **Range-of-Motion stress sheet** (`rom_sheet.png`: overhead reach, deep squat, 90° torso twist, wrist roll, forward lunge, T-pose) for instant skinning QA.

### T4 — Stage 2: Blender Retargeting (`retarget`) & Clip Composition (`compose`) Backbone
- **Status:** `done` | **Priority:** P1 | **Area:** `foundry/anim/spec.py`, `foundry/blender_side/anim_job.py`, `foundry/guide.py`
- **Problem:** `foundry anim` cannot ingest external `.glb`/`.bvh`/`.fbx` clips or compose/layer clips (e.g., retargeted run legs + procedural upper-body weapon carry).
- **Scope:**
  - Add `kind: "retarget"`: import source `.glb`/`.bvh`/`.fbx`, select source action, map bone chains via `bone_map` (plus built-in presets like `"universal"`, `"mixamo"`, `"rigify"`), align rest-pose delta, optionally trim (`start_frame`, `end_frame`), time-warp (`speed_curve`), loop-crossfade (`loop_blend_frames`), and apply post-retarget IK foot-locking (`foot_lock: true`).
  - Add `kind: "compose"`: combine a `base` clip with one or more `layers` (`clip`, `mask`: `"upper_body"` | `"lower_body"` | `"arms_only"` | explicit bone list, `weight`, `mode`: `"override"` | `"additive"`), plus optional trim/loop-blend.
  - Update `foundry guide` and add unit tests for validation, preset bone maps, and time-warp/compose math.

---

## Backlog Tickets (Valuable Follow-Ups)

### B1 — Wire Animations into `foundry round` / `review` / `feedback`
- **Status:** `backlog` | **Priority:** P1
- Allow animation collections to run parallel variant rounds (`foundry round new`), store verdicts & lineage, support frame-pinned reviewer comments (`f14: windup too short`) in `foundry review`, and emit structured feedback via `foundry feedback`.

### B2 — Rig Extensions: Optional Forearm Twist Bones & Secondary Cloth Chains
- **Status:** `backlog` | **Priority:** P2
- Add opt-in `forearm_twist_l/r` and secondary attachment/cloth chains (`cape_01..03`, `skirt_*`, `hair_*`) under the 29 core bones so base animations remain 100% compatible while engine spring physics drives fabric and wrist twists stay pinch-free.

### B3 — Animation Bench Suite in `foundry.bench`
- **Status:** `backlog` | **Priority:** P2
- Add 2–3 reference animation cases to `foundry.bench` (measuring agent cost, turns, automated QA pass rate, and blind judge scores) to quantify whether animation tooling improvements actually help agents.

### B4 — Stage 3: Pluggable Local GPU Motion Generators (`--gpu-python`)
- **Status:** `backlog` | **Priority:** P2
- Thin subprocess contract for optional local video-to-mocap and text-to-motion generators outputting raw `.bvh`/`.glb` into Stage 2 (`retarget` + `compose`), with explicit commercial-license metadata per backend (avoiding silent non-commercial SMPL lock-in).

### B5 — Stage 4: Non-Humanoid Rig Archetypes
- **Status:** `backlog` | **Priority:** P3
- Extract hardcoded humanoid chains out of `anim_job.py` into pluggable rig-archetype definitions (`humanoid`, `quadruped`, `winged`, `articulated_prop`) when a concrete non-humanoid asset needs it.
