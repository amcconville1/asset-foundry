# Third-party notices

## three.js 0.170.0 (MIT)

Vendored, unmodified, in `assets/review_static/vendor/` for the review page's 3D view:
`three.module.min.js`, `loaders/GLTFLoader.js`, `controls/OrbitControls.js`,
`utils/BufferGeometryUtils.js`. Source: https://github.com/mrdoob/three.js (npm `three@0.170.0`).
Its licence is in `assets/review_static/vendor/LICENSE-three.txt`.

## Blender (GPL-2.0-or-later), not included

The foundry runs a separately installed Blender as a subprocess. The scripts in
`assets/blender_side/` (`job.py`, `bake.py`, `rig_job.py`, `concept_rig_job.py`,
`anim_job.py`, `assemble_job.py`, `bench_job.py`) execute inside Blender and use its
Python API (`bpy`).
Blender is not distributed with this project. This project's MIT licence is compatible
with the GPL.

## Test & lint tooling

The privacy checks (`tools/check_private.py`, `tests/test_private.py`) use Python and
[pytest](https://pytest.org/) (MIT) during development and CI, not bundled in the release
binary.
