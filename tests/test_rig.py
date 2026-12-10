"""Humanoid rigs, archetypes, skeleton fingerprints, hem skinning, concept-rig, and rig sheets."""

from __future__ import annotations

import json
import struct
import subprocess
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from _helpers import exec_ast_defs, function_calls
from foundry import blender_run, cli, rig
from foundry.anim import validate_anim_spec
from foundry.rig import archetypes, from_concept, humanoid

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_png(
    path: Path,
    rgba: tuple[int, int, int, int] = (200, 120, 80, 255),
    size: tuple[int, int] = (8, 8),
) -> Path:
    """Write a minimal valid RGBA PNG using only stdlib (`struct` + `zlib`)."""
    w, h = size

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    raw = (b"\x00" + bytes(rgba) * w) * h
    idat = zlib.compress(raw)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)
    return path


def _default_deform_bones():
    joints = humanoid.compute_joints(humanoid.DEFAULT_PROPORTIONS)
    hip_z = float(joints["pelvis"]["head"][2])
    deform = [
        (name, tuple(float(c) for c in spec["head"]), tuple(float(c) for c in spec["tail"]))
        for name, spec in joints.items()
        if spec.get("deform", True)
    ]
    return deform, hip_z


# ---------------------------------------------------------------------------
# 1. Humanoid proportions, features, extensions, archetypes & fingerprint
# ---------------------------------------------------------------------------


def test_humanoid_proportions_and_joints_pure():
    props = rig.validate_proportions({"height": 1.86, "shoulder_width": 0.46})
    joints = rig.compute_joints(props)
    assert set(joints.keys()) == set(rig.BONE_NAMES)
    for sock in rig.SOCKET_BONES:
        assert sock in joints
        assert joints[sock]["deform"] is False
    # Symmetry check on shoulders & hips
    assert joints["upper_arm_l"]["head"][0] == pytest.approx(-joints["upper_arm_r"]["head"][0])
    assert joints["thigh_l"]["head"][0] == pytest.approx(-joints["thigh_r"]["head"][0])
    assert joints["head"]["tail"][2] == pytest.approx(1.86)


def test_humanoid_proportions_rejects_invalid():
    with pytest.raises(ValueError, match="unknown rig proportion"):
        rig.validate_proportions({"wingspan": 2.0})
    with pytest.raises(ValueError, match="foot_height < hip_height"):
        rig.validate_proportions({"hip_height": 1.6, "shoulder_height": 1.4})


def test_humanoid_features_validation():
    feats = rig.validate_features({"shading": "faceted", "head_style": "hooded", "chest_scale": 1.15})
    assert feats["shading"] == "faceted"
    assert feats["head_style"] == "hooded"
    assert feats["chest_scale"] == pytest.approx(1.15)
    with pytest.raises(ValueError, match="unknown rig feature"):
        rig.validate_features({"cape_magic": True})
    with pytest.raises(ValueError, match="not in"):
        rig.validate_features({"shading": "cel_neon"})


def test_rig_hide_regions_validation():
    feats = humanoid.validate_features({"hide_regions": ["head", "feet"]})
    assert feats["hide_regions"] == ["head", "feet"]
    assert humanoid.validate_features({})["hide_regions"] == []
    with pytest.raises(ValueError, match="hide_regions"):
        humanoid.validate_features({"hide_regions": ["wings"]})


def test_example_rig_and_anim_specs_exist_and_validate():
    rig_path = REPO_ROOT / "examples" / "rig_hero.json"
    anim_path = REPO_ROOT / "examples" / "anim_basic.json"
    assert rig_path.is_file(), "examples/rig_hero.json missing"
    assert anim_path.is_file(), "examples/anim_basic.json missing"
    rig_spec = json.loads(rig_path.read_text(encoding="utf-8"))
    anim_spec = json.loads(anim_path.read_text(encoding="utf-8"))
    assert rig_spec["name"]
    rig.validate_proportions(rig_spec.get("proportions"))
    rig.validate_features(rig_spec.get("features"))
    validated_anim = validate_anim_spec(anim_spec)
    assert validated_anim["clips"]


def test_b2_rig_twist_bones_and_cloth_chains_preserve_core_bones():
    props = rig.validate_proportions({})
    joints = rig.compute_joints(
        props,
        extensions={"forearm_twist": True, "cloth_chains": ["cape", "hair"]},
    )
    # All 29 universal bones still intact
    assert set(rig.BONE_NAMES).issubset(set(joints.keys()))
    assert "forearm_twist_l" in joints and joints["forearm_twist_l"]["parent"] == "lower_arm_l"
    assert "forearm_twist_r" in joints and joints["forearm_twist_r"]["parent"] == "lower_arm_r"
    assert "cape_01" in joints and joints["cape_01"]["parent"] == "spine_03"
    assert "cape_03" in joints and joints["cape_03"]["parent"] == "cape_02"
    assert "hair_02" in joints and joints["hair_02"]["parent"] == "hair_01"

    with pytest.raises(ValueError, match="unknown cloth chain preset"):
        rig.validate_extensions({"cloth_chains": ["wings_magic"]})


def test_validate_extensions_all_branches():
    assert humanoid.validate_extensions(None) == {"forearm_twist": False, "cloth_chains": []}
    assert humanoid.validate_extensions({}) == {"forearm_twist": False, "cloth_chains": []}

    with pytest.raises(ValueError, match="JSON object"):
        humanoid.validate_extensions(["cape"])  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="unknown rig extension key"):
        humanoid.validate_extensions({"wings": True})

    with pytest.raises(ValueError, match="unknown cloth chain preset"):
        humanoid.validate_extensions({"cloth_chains": ["banner"]})

    # Preset + custom dict + forearm_twist bool coercion
    ext = humanoid.validate_extensions(
        {
            "forearm_twist": 1,
            "cloth_chains": [
                "cape",
                {"name": "ribbon", "parent": "head", "segments": 4, "offset": [0, 0.1, 0], "step": [0, 0.02, -0.1]},
            ],
        }
    )
    assert ext["forearm_twist"] is True
    assert len(ext["cloth_chains"]) == 2
    assert ext["cloth_chains"][0]["name"] == "cape"
    assert ext["cloth_chains"][1]["name"] == "ribbon"
    assert ext["cloth_chains"][1]["segments"] == 4
    assert ext["cloth_chains"][1]["offset"] == (0.0, 0.1, 0.0)
    assert ext["cloth_chains"][1]["step"] == (0.0, 0.02, -0.1)

    assert humanoid.validate_extensions({"forearm_twist": 0})["forearm_twist"] is False

    # Invalid custom dict chains
    with pytest.raises(ValueError, match="missing non-empty 'name'"):
        humanoid.validate_extensions({"cloth_chains": [{"name": "  ", "parent": "spine_03"}]})
    with pytest.raises(ValueError, match="unknown parent bone"):
        humanoid.validate_extensions({"cloth_chains": [{"name": "sash", "parent": "wing_01"}]})
    with pytest.raises(ValueError, match="segments must be in"):
        humanoid.validate_extensions({"cloth_chains": [{"name": "sash", "parent": "pelvis", "segments": 0}]})
    with pytest.raises(ValueError, match="segments must be in"):
        humanoid.validate_extensions({"cloth_chains": [{"name": "sash", "parent": "pelvis", "segments": 9}]})
    with pytest.raises(ValueError, match="preset name or JSON object"):
        humanoid.validate_extensions({"cloth_chains": [123]})


def test_b5_non_humanoid_rig_archetypes():
    h = archetypes.get_archetype("humanoid")
    assert h.root_bone == "root" and len(h.ik_chains) == 4
    q = archetypes.get_archetype("quadruped")
    assert "front_paw_l" in q.ground_bones and "tail_03" in q.bones
    w = archetypes.get_archetype("winged")
    assert "wing_tip_r" in w.bones
    p = archetypes.get_archetype("articulated_prop")
    assert "turret_yaw" in p.bones
    with pytest.raises(ValueError, match="unknown rig archetype"):
        archetypes.get_archetype("centaur")


def test_skeleton_fingerprint_is_deterministic_and_sensitive_to_changes():
    j1 = rig.compute_joints(rig.validate_proportions({"height": 1.82}))
    j2 = rig.compute_joints(rig.validate_proportions({"height": 1.82}))
    j3 = rig.compute_joints(rig.validate_proportions({"height": 1.95}))

    h1 = rig.skeleton_fingerprint(j1)
    h2 = rig.skeleton_fingerprint(j2)
    h3 = rig.skeleton_fingerprint(j3)
    assert len(h1) == 16
    assert h1 == h2
    assert h1 != h3
    assert set(rig.BONE_MASKS["upper_body"]).issubset(set(rig.BONE_NAMES))
    assert set(rig.BONE_MASKS["lower_body"]).issubset(set(rig.BONE_NAMES))


# ---------------------------------------------------------------------------
# 2. Tunic hem skinning & rig_job AST parity
# ---------------------------------------------------------------------------


def test_compute_region_weights_hem_isolation_and_vertical_profile():
    deform, hip_z = _default_deform_bones()

    # Left lower front skirt: isolated to thigh_l, strictly zero thigh_r
    wl = dict(humanoid.compute_region_weights((0.12, -0.14, hip_z - 0.18), humanoid.REG_HEM, deform, hip_z))
    assert len(wl) <= 4
    assert sum(wl.values()) == pytest.approx(1.0, abs=1e-6)
    assert wl.get("thigh_r", 0.0) == 0.0
    assert wl.get("thigh_l", 0.0) > 0.85
    assert wl.get("thigh_l", 0.0) > wl.get("pelvis", 0.0) + wl.get("spine_01", 0.0)

    # Right lower front skirt: isolated to thigh_r, strictly zero thigh_l
    wr = dict(humanoid.compute_region_weights((-0.12, -0.14, hip_z - 0.18), humanoid.REG_HEM, deform, hip_z))
    assert wr.get("thigh_l", 0.0) == 0.0
    assert wr.get("thigh_r", 0.0) > 0.85

    # Center lower hem: symmetric thigh_l / thigh_r blend
    wc = dict(humanoid.compute_region_weights((0.0, -0.14, hip_z - 0.18), humanoid.REG_HEM, deform, hip_z))
    assert abs(wc.get("thigh_l", 0.0) - wc.get("thigh_r", 0.0)) < 1e-6
    assert wc.get("thigh_l", 0.0) + wc.get("thigh_r", 0.0) > 0.80

    # Center upper hem: anchored to pelvis + spine_01
    wu = dict(humanoid.compute_region_weights((0.0, -0.12, hip_z + 0.02), humanoid.REG_HEM, deform, hip_z))
    torso_w = wu.get("pelvis", 0.0) + wu.get("spine_01", 0.0)
    thigh_w = wu.get("thigh_l", 0.0) + wu.get("thigh_r", 0.0)
    assert torso_w > thigh_w
    assert torso_w > 0.65


def test_isolate_hem_weights_post_smoothing_guard():
    # Strips contralateral thigh_r on left side and re-normalizes to 1.0
    res = humanoid.isolate_hem_weights({"thigh_l": 0.6, "pelvis": 0.2, "thigh_r": 0.2}, 0.08, humanoid.REG_HEM)
    assert "thigh_r" not in res
    assert sum(res.values()) == pytest.approx(1.0, abs=1e-6)
    assert res["thigh_l"] == pytest.approx(0.75, abs=1e-6)
    assert res["pelvis"] == pytest.approx(0.25, abs=1e-6)

    # Falls back to {"pelvis": 1.0} if only contralateral thigh was present
    fallback = humanoid.isolate_hem_weights({"thigh_r": 1.0}, 0.08, humanoid.REG_HEM)
    assert fallback == {"pelvis": 1.0}

    # Preserves midline vertices (|x| <= 0.02)
    mid_in = {"thigh_l": 0.45, "thigh_r": 0.45, "pelvis": 0.10}
    assert humanoid.isolate_hem_weights(mid_in, 0.01, humanoid.REG_HEM) == mid_in

    # Preserves non-hem vertices
    assert humanoid.isolate_hem_weights(mid_in, 0.08, humanoid.REG_TORSO) == mid_in


def test_hem_loft_rings_front_clearance_and_unchanged_open_styles():
    hip_z = 0.95
    hx, hy = 0.22, 0.14

    short_rings = humanoid.hem_loft_rings("short", hip_z, hx, hy)
    assert len(short_rings) == 3
    assert short_rings[0][0][1] == pytest.approx(-0.012)
    assert short_rings[0][0][1] < 0.0
    assert short_rings[0][2] == pytest.approx(hy * 1.22)

    skirt_rings = humanoid.hem_loft_rings("belted_skirt", hip_z, hx, hy)
    assert len(skirt_rings) == 3
    assert skirt_rings[0][0][1] == pytest.approx(-0.014)
    assert skirt_rings[0][0][1] < 0.0
    assert skirt_rings[0][2] == pytest.approx(hy * 1.28)

    split_rings = humanoid.hem_loft_rings("split_coat", hip_z, hx, hy)
    assert split_rings == [
        ((0.0, 0.014, hip_z - 0.38), hx * 1.30, hy * 1.24, {"square": 0.30}),
        ((0.0, 0.010, hip_z - 0.18), hx * 1.15, hy * 1.12, {"square": 0.32}),
        ((0.0, 0.004, hip_z + 0.03), hx * 1.01, hy * 1.00, {"square": 0.34}),
    ]

    sash_rings = humanoid.hem_loft_rings("asym_sash", hip_z, hx, hy)
    assert sash_rings == [
        ((0.025, 0.008, hip_z - 0.25), hx * 1.16, hy * 1.12, {"square": 0.28}),
        ((0.010, 0.006, hip_z - 0.10), hx * 1.08, hy * 1.06, {"square": 0.30}),
        ((0.000, 0.004, hip_z + 0.02), hx * 1.00, hy * 0.99, {"square": 0.32}),
    ]

    assert humanoid.hem_loft_rings("tucked", hip_z, hx, hy) == []


def test_rig_job_hem_helpers_parity_and_wiring():
    rig_job_path = REPO_ROOT / "foundry" / "blender_side" / "rig_job.py"
    ns = exec_ast_defs(
        rig_job_path,
        {
            "REG_TORSO",
            "REG_HEAD",
            "REG_ARM_L",
            "REG_ARM_R",
            "REG_LEG_L",
            "REG_LEG_R",
            "REG_HEM",
            "REGION_BONES",
            "_point_seg_dist3",
            "compute_region_weights",
            "isolate_hem_weights",
            "hem_loft_rings",
        },
    )
    deform, hip_z = _default_deform_bones()

    for pt in (
        (0.12, -0.14, hip_z - 0.18),
        (-0.12, -0.14, hip_z - 0.18),
        (0.0, -0.14, hip_z - 0.18),
        (0.0, -0.12, hip_z + 0.02),
    ):
        assert ns["compute_region_weights"](pt, humanoid.REG_HEM, deform, hip_z) == humanoid.compute_region_weights(
            pt, humanoid.REG_HEM, deform, hip_z
        )

    assert ns["isolate_hem_weights"]({"thigh_l": 0.6, "thigh_r": 0.4}, 0.08, humanoid.REG_HEM) == (
        humanoid.isolate_hem_weights({"thigh_l": 0.6, "thigh_r": 0.4}, 0.08, humanoid.REG_HEM)
    )
    for style in ("tucked", "short", "belted_skirt", "split_coat", "asym_sash"):
        assert ns["hem_loft_rings"](style, hip_z, 0.22, 0.14) == humanoid.hem_loft_rings(style, hip_z, 0.22, 0.14)

    skin_calls = function_calls(rig_job_path, "skin_body_to_armature")
    assert "compute_region_weights" in skin_calls
    assert "isolate_hem_weights" in skin_calls

    body_calls = function_calls(rig_job_path, "build_sculpted_body")
    assert "hem_loft_rings" in body_calls


# ---------------------------------------------------------------------------
# 3. Sheet composers & ASCII sanitization
# ---------------------------------------------------------------------------


def test_rig_and_concept_sheet_composers_draw_strictly_ascii_labels(tmp_path, monkeypatch):
    pil_draw = pytest.importorskip("PIL.ImageDraw")
    pil_img = pytest.importorskip("PIL.Image")

    non_ascii_title = "Hero — 2×3 45°"
    non_ascii_sub = "Scale — 1.82m × 90° ‘ok’"
    recorded: list[str] = []
    orig_text = pil_draw.ImageDraw.text

    def spy_text(self, xy, text, *args, **kwargs):
        recorded.append(str(text))
        return orig_text(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(pil_draw.ImageDraw, "text", spy_text)

    # 1. humanoid._compose_turnaround
    t_dir = tmp_path / "turnaround"
    (t_dir / "renders").mkdir(parents=True)
    for fname in ("front.png", "three_quarter.png", "side.png", "back.png"):
        pil_img.new("RGB", (64, 64), (100, 120, 140)).save(t_dir / "renders" / fname)
    t_out = humanoid._compose_turnaround(t_dir, non_ascii_title, non_ascii_sub)
    assert t_out == t_dir / "turnaround.png" and t_out.is_file()

    # 2. humanoid._compose_rom_sheet (contains hardcoded "90° Torso Twist" and "—")
    rom_dir = tmp_path / "rom"
    (rom_dir / "renders").mkdir(parents=True)
    for fname in (
        "rom_t_pose.png",
        "rom_overhead_reach.png",
        "rom_deep_squat.png",
        "rom_torso_twist.png",
        "rom_wrist_roll.png",
        "rom_forward_lunge.png",
    ):
        pil_img.new("RGB", (64, 64), (110, 130, 150)).save(rom_dir / "renders" / fname)
    rom_out = humanoid._compose_rom_sheet(rom_dir, non_ascii_title, non_ascii_sub)
    assert rom_out == rom_dir / "rom_sheet.png" and rom_out.is_file()

    # 3. from_concept.compose_concept_turnaround (with 2D concept panel + 4 3D panels)
    c_dir = tmp_path / "concept"
    (c_dir / "renders").mkdir(parents=True)
    concept_img = tmp_path / "concept_2d.png"
    pil_img.new("RGB", (64, 64), (180, 90, 70)).save(concept_img)
    for fname in ("front.png", "three_quarter.png", "side.png", "back.png"):
        pil_img.new("RGB", (64, 64), (80, 100, 120)).save(c_dir / "renders" / fname)
    c_out = from_concept.compose_concept_turnaround(
        c_dir, non_ascii_title, non_ascii_sub, concept_image=concept_img
    )
    assert c_out == c_dir / "turnaround.png" and c_out.is_file()

    assert len(recorded) >= 15
    assert all(txt.isascii() for txt in recorded), [t for t in recorded if not t.isascii()]
    assert any("Hero - 2x3 45 deg" in txt for txt in recorded)
    assert any("90 deg Torso Twist" in txt for txt in recorded)
    assert any("Hero - 2x3 45 deg - ROM Skinning Stress Test" in txt for txt in recorded)


def test_sheet_composers_return_none_when_empty_or_pillow_missing(tmp_path, block_pil):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert humanoid._compose_turnaround(empty, "t", "s") is None
    assert humanoid._compose_rom_sheet(empty, "t", "s") is None
    assert from_concept.compose_concept_turnaround(empty, "t", "s") is None

    with block_pil():
        assert humanoid._compose_turnaround(empty, "t", "s") is None
        assert humanoid._compose_rom_sheet(empty, "t", "s") is None
        assert from_concept.compose_concept_turnaround(empty, "t", "s") is None


# ---------------------------------------------------------------------------
# 4. build_rig, concept-rig validation, orchestration & CLI
# ---------------------------------------------------------------------------


def test_concept_rig_spec_validation_pure():
    cfg = rig.validate_concept_spec({"image": "hero.png", "target_tris": 6000, "proportions": {"height": 1.85}})
    assert cfg["name"] == "hero"
    assert cfg["target_tris"] == 6000
    assert cfg["proportions"]["height"] == pytest.approx(1.85)
    with pytest.raises(ValueError, match="at least one of"):
        rig.validate_concept_spec({})
    with pytest.raises(ValueError, match="target_tris"):
        rig.validate_concept_spec({"mesh": "a.glb", "target_tris": 100})
    with pytest.raises(ValueError, match="erode_edge"):
        rig.validate_concept_spec({"mesh": "a.glb", "erode_edge": 99})


def test_build_from_concept_mesh_and_rgba_and_render(tmp_path, monkeypatch, block_pil):
    mesh_p = tmp_path / "sculpt.glb"
    mesh_p.write_bytes(b"glTF-stub")
    rgba_p = _write_png(tmp_path / "hero_rgba.png", rgba=(180, 120, 90, 0))

    captured_jobs: list[dict] = []
    gpu_calls: list[list[str]] = []

    monkeypatch.setattr(blender_run, "find", lambda cfg=None: "fake-blender")

    def fake_run(exe, script, args, timeout=300.0):
        assert exe == "fake-blender"
        assert Path(script) == from_concept.CONCEPT_RIG_SCRIPT
        job = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        captured_jobs.append(job)
        out = Path(job["out_dir"])
        (out / "result.json").write_text(
            json.dumps({"ok": True, "tris": 6420, "bounds": [0.5, 0.3, 1.82], "files": ["rig.glb"]}),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess([], 0, "ok", "")

    monkeypatch.setattr(blender_run, "run", fake_run)
    monkeypatch.setattr(
        from_concept.subprocess,
        "run",
        lambda cmd, **kw: gpu_calls.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""),
    )

    composer_calls: list[tuple[Path, str, str, Path | None]] = []

    def fake_compose(out_dir: Path, title: str, subtitle: str, concept_image: Path | None = None) -> Path:
        composer_calls.append((out_dir, title, subtitle, concept_image))
        p = out_dir / "turnaround.png"
        p.write_bytes(b"png")
        return p

    monkeypatch.setattr(from_concept, "compose_concept_turnaround", fake_compose)

    # Mesh + transparent RGBA PNG skips GPU worker and calls compose_concept_turnaround when render=True
    out_dir = tmp_path / "out_rgba"
    rep = from_concept.build_from_concept(
        {"mesh": str(mesh_p), "image": str(rgba_p), "name": "wanderer", "target_tris": 7000},
        out_dir,
        profile=SimpleNamespace(blender="custom-blender"),
        render=True,
    )
    assert not gpu_calls
    assert rep["ok"] is True
    assert rep["name"] == "wanderer"
    assert rep["tris"] == 6420
    assert rep["bone_count"] == len(humanoid.BONE_NAMES)
    assert "turnaround.png" in rep["files"]
    assert (out_dir / "rig_report.json").is_file()
    assert captured_jobs[-1]["rgba_png"] == str(rgba_p.resolve())
    assert captured_jobs[-1]["raw_glb"] == str(mesh_p.resolve())
    assert composer_calls and composer_calls[-1][1] == "wanderer"
    assert composer_calls[-1][3] == rgba_p.resolve()

    # Mesh + PNG when PIL is unavailable falls back to direct rgba without GPU worker
    out_nopil = tmp_path / "out_nopil"
    with block_pil():
        rep_nopil = from_concept.build_from_concept(
            {"mesh": str(mesh_p), "image": str(rgba_p)},
            out_nopil,
            render=False,
        )
    assert not gpu_calls
    assert rep_nopil["ok"] is True
    assert "turnaround.png" not in rep_nopil["files"]
    assert captured_jobs[-1]["rgba_png"] == str(rgba_p.resolve())


def test_build_from_concept_missing_files_and_gpu_worker_and_blender_errors(tmp_path, monkeypatch):
    mesh_p = tmp_path / "sculpt.glb"
    mesh_p.write_bytes(b"glTF-stub")
    jpg_p = tmp_path / "concept.jpg"
    jpg_p.write_bytes(b"\xff\xd8\xff\xd9")

    with pytest.raises(FileNotFoundError, match="concept image not found"):
        from_concept.build_from_concept({"image": str(tmp_path / "missing.png")}, tmp_path / "o1")
    with pytest.raises(FileNotFoundError, match="input mesh not found"):
        from_concept.build_from_concept({"mesh": str(tmp_path / "missing.glb")}, tmp_path / "o2")

    # GPU worker path (image only -> run_3d=True; mesh + jpg -> run_3d=False)
    gpu_cfgs: list[dict] = []
    gpu_exes: list[str] = []

    def fake_subproc_ok(cmd, capture_output=True, text=True):
        gpu_exes.append(cmd[0])
        cfg = json.loads(Path(cmd[3]).read_text(encoding="utf-8"))
        gpu_cfgs.append(cfg)
        Path(cfg["rgba_png"]).write_bytes(b"rgba")
        if cfg["run_3d"]:
            Path(cfg["raw_glb"]).write_bytes(b"raw-glb")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(from_concept.subprocess, "run", fake_subproc_ok)
    monkeypatch.setattr(blender_run, "find", lambda cfg=None: "fake-blender")

    blender_mode = {"mode": "ok"}

    def fake_blender_run(exe, script, args, timeout=300.0):
        job = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        out = Path(job["out_dir"])
        if blender_mode["mode"] == "ok":
            (out / "result.json").write_text(json.dumps({"ok": True, "tris": 5000, "files": ["rig.glb"]}), encoding="utf-8")
            return subprocess.CompletedProcess([], 0, "ok", "")
        if blender_mode["mode"] == "not_ok":
            (out / "result.json").write_text(json.dumps({"ok": False, "error": "bad UV unwrap"}), encoding="utf-8")
            return subprocess.CompletedProcess([], 0, "", "")
        return subprocess.CompletedProcess([], 1, "Blender segfaulted", "")

    monkeypatch.setattr(blender_run, "run", fake_blender_run)

    # Image-only GPU path
    rep_gpu = from_concept.build_from_concept(
        {"image": str(jpg_p), "gpu_python": "/venv/bin/python", "steps": 12, "octree": 256},
        tmp_path / "out_gpu",
        render=False,
    )
    assert rep_gpu["ok"] is True
    assert gpu_exes[-1] == "/venv/bin/python"
    assert gpu_cfgs[-1]["run_3d"] is True
    assert gpu_cfgs[-1]["steps"] == 12 and gpu_cfgs[-1]["octree"] == 256

    # Mesh + JPG triggers rembg-only GPU stage (run_3d=False)
    rep_rembg = from_concept.build_from_concept(
        {"mesh": str(mesh_p), "image": str(jpg_p)},
        tmp_path / "out_rembg",
        render=False,
    )
    assert rep_rembg["ok"] is True
    assert gpu_cfgs[-1]["run_3d"] is False

    # Blender result.json missing
    blender_mode["mode"] = "missing"
    with pytest.raises(RuntimeError, match="concept-rig Blender job failed"):
        from_concept.build_from_concept({"mesh": str(mesh_p)}, tmp_path / "out_missing", render=False)

    # Blender result.json ok=False
    blender_mode["mode"] = "not_ok"
    with pytest.raises(RuntimeError, match="bad UV unwrap"):
        from_concept.build_from_concept({"mesh": str(mesh_p)}, tmp_path / "out_notok", render=False)

    # GPU worker missing [gen3d] dependency error
    monkeypatch.setattr(
        from_concept.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "ModuleNotFoundError: No module named 'rembg'"),
    )
    with pytest.raises(RuntimeError, match=r"Missing optional \[gen3d\] dependencies"):
        from_concept.build_from_concept({"image": str(jpg_p)}, tmp_path / "out_nomod", render=False)

    # GPU worker generic failure
    monkeypatch.setattr(
        from_concept.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 2, "", "CUDA out of memory"),
    )
    with pytest.raises(RuntimeError, match="Concept-to-3D stage failed"):
        from_concept.build_from_concept({"image": str(jpg_p)}, tmp_path / "out_oom", render=False)


def test_cli_cmd_concept_rig_forwarding_and_output(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("FOUNDRY_GPU_PYTHON", raising=False)

    spec_p = tmp_path / "base_spec.json"
    spec_p.write_text(json.dumps({"seed": 7, "proportions": {"shoulder_width": 0.46}}), encoding="utf-8")
    img_p = tmp_path / "hero.png"
    img_p.write_bytes(b"img")
    mesh_p = tmp_path / "hero.glb"
    mesh_p.write_bytes(b"glb")
    out_dir = tmp_path / "cli_out"

    calls: list[dict] = []

    def fake_build_from_concept(spec, out, profile=None, render=True):
        calls.append({"spec": dict(spec), "out": Path(out), "render": render})
        return {
            "ok": True,
            "name": spec.get("name", "hero"),
            "bone_count": 29,
            "tris": 7200,
            "arm_reach_m": 0.59,
            "files": ["rig.glb"] + (["turnaround.png"] if render else []),
        }

    monkeypatch.setattr(cli.rigger, "build_from_concept", fake_build_from_concept)

    rc = cli.main(
        [
            "concept-rig",
            str(img_p),
            "--spec",
            str(spec_p),
            "--mesh",
            str(mesh_p),
            "--name",
            "knight_v1",
            "--out",
            str(out_dir),
            "--height",
            "1.95",
            "--target-tris",
            "7200",
            "--steps",
            "16",
            "--octree",
            "256",
            "--gpu-python",
            "/cuda/python",
            "--no-render",
        ]
    )
    assert rc == 0
    out_txt = capsys.readouterr().out
    assert "PASS knight_v1: 29 bones, 7200 tris, reach 0.59 m" in out_txt
    assert str(out_dir / "rig.glb") in out_txt
    assert "look:" not in out_txt

    call = calls[-1]
    assert call["out"] == out_dir
    assert call["render"] is False
    spec = call["spec"]
    assert spec["seed"] == 7
    assert spec["image"] == str(img_p)
    assert spec["mesh"] == str(mesh_p)
    assert spec["name"] == "knight_v1"
    assert spec["proportions"] == {"shoulder_width": 0.46, "height": 1.95}
    assert spec["target_tris"] == 7200
    assert spec["steps"] == 16
    assert spec["octree"] == 256
    assert spec["gpu_python"] == "/cuda/python"

    # With rendering enabled, turnaround.png is reported on the look: line
    rc2 = cli.main(["concept-rig", str(img_p), "--out", str(out_dir)])
    assert rc2 == 0
    out_txt2 = capsys.readouterr().out
    assert "look:" in out_txt2 and str(out_dir / "turnaround.png") in out_txt2
    assert calls[-1]["render"] is True


def test_build_rig_render_rom_cloth_masks_and_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(blender_run, "find", lambda cfg=None: "fake-blender")

    mode = {"state": "ok"}
    captured_jobs: list[dict] = []

    def fake_run(exe, script, args, timeout=300.0):
        assert Path(script) == humanoid.RIG_JOB_SCRIPT
        job = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        captured_jobs.append(job)
        out = Path(job["out_dir"])
        if mode["state"] == "ok":
            (out / "result.json").write_text(
                json.dumps(
                    {
                        "ok": True,
                        "tris": 4100,
                        "files": ["rig.glb"],
                        "skin_qa": {"max_influences": 4, "unweighted_verts": 0},
                    }
                ),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess([], 0, "ok", "")
        if mode["state"] == "not_ok":
            (out / "result.json").write_text(json.dumps({"ok": False, "error": "skin weights empty"}), encoding="utf-8")
            return subprocess.CompletedProcess([], 0, "", "")
        return subprocess.CompletedProcess([], 1, "Blender crash", "")

    monkeypatch.setattr(blender_run, "run", fake_run)

    def fake_turnaround(out_dir: Path, title: str, subtitle: str) -> Path:
        p = out_dir / "turnaround.png"
        p.write_bytes(b"png")
        return p

    def fake_rom(out_dir: Path, title: str, subtitle: str) -> Path:
        p = out_dir / "rom_sheet.png"
        p.write_bytes(b"png")
        return p

    monkeypatch.setattr(humanoid, "_compose_turnaround", fake_turnaround)
    monkeypatch.setattr(humanoid, "_compose_rom_sheet", fake_rom)

    out_dir = tmp_path / "hero_rig"
    rep = humanoid.build_rig(
        {
            "name": "hero_cape",
            "extensions": {"forearm_twist": True, "cloth_chains": ["cape"]},
        },
        out_dir,
        profile=SimpleNamespace(blender="custom-blender"),
        render=True,
        rom=True,
    )
    assert rep["ok"] is True
    assert rep["name"] == "hero_cape"
    assert rep["tris"] == 4100
    assert "turnaround.png" in rep["files"]
    assert "rom_sheet.png" in rep["files"]
    assert rep["bone_masks"]["cloth"] == ["cape_01", "cape_02", "cape_03"]
    assert "forearm_twist_l" in rep["bones"] and "forearm_twist_l" not in rep["bone_masks"]["cloth"]
    assert (out_dir / "rig_report.json").is_file()
    assert captured_jobs[-1]["render"] is True and captured_jobs[-1]["rom"] is True

    # Missing result.json -> RuntimeError
    mode["state"] = "missing"
    with pytest.raises(RuntimeError, match="rig job failed"):
        humanoid.build_rig({"name": "bad"}, tmp_path / "fail_missing", render=False)

    # result.json ok=False -> RuntimeError
    mode["state"] = "not_ok"
    with pytest.raises(RuntimeError, match="skin weights empty"):
        humanoid.build_rig({"name": "bad"}, tmp_path / "fail_notok", render=False)


# ---------------------------------------------------------------------------
# 5. Live Blender integration test
# ---------------------------------------------------------------------------


@pytest.mark.blender
def test_end_to_end_concept_rig_from_mesh_and_rgba_in_blender(tmp_path):
    from PIL import Image

    # First generate a clean raw mesh .glb using the procedural rig builder
    src_dir = tmp_path / "src_mesh"
    src_spec = tmp_path / "src.json"
    src_spec.write_text(json.dumps({"name": "raw_sculpt"}), encoding="utf-8")
    assert cli.main(["rig", str(src_spec), "--out", str(src_dir), "--no-render"]) == 0
    raw_glb = src_dir / "rig.glb"

    # Synthesize a tiny transparent-background RGBA concept image (zero ML deps required!)
    rgba_path = tmp_path / "concept_rgba.png"
    im = Image.new("RGBA", (64, 128), (0, 0, 0, 0))
    for y in range(12, 116):
        for x in range(18, 46):
            color = (70, 50, 35, 255) if y < 28 else (160, 125, 85, 255)
            im.putpixel((x, y), color)
    im.save(rgba_path)

    out_dir = tmp_path / "concept_out"
    rc = cli.main([
        "concept-rig",
        str(rgba_path),
        "--mesh",
        str(raw_glb),
        "--out",
        str(out_dir),
        "--target-tris",
        "1200",
        "--height",
        "1.84",
        "--no-render",
    ])
    assert rc == 0
    assert (out_dir / "rig.glb").is_file() and (out_dir / "rig.glb").stat().st_size > 4000
    assert (out_dir / "albedo.png").is_file()
    rep = json.loads((out_dir / "rig_report.json").read_text(encoding="utf-8"))
    assert rep["ok"] is True
    assert rep["bone_count"] == len(rig.BONE_NAMES)
    assert rep["tris"] <= 1300
    assert rep["bounds"]["hi"][2] == pytest.approx(1.84, abs=0.03)
