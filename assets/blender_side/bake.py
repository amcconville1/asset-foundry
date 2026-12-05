"""Optional Cycles PBR baking stage run inside Blender for `foundry/blender_side/job.py`.

Turns flat named material regions into smooth, beveled, triangulated PBR assets with
baked Albedo (including raytraced Ambient Occlusion crevices + Pointiness edge-wear),
Roughness, and Tangent-Space Normal maps embedded into the exported glTF.
"""

from __future__ import annotations

import math
import os

import bpy

DEFAULT_MAT = {
    "kind": "stone",
    "base": [0.32, 0.32, 0.32],
    "edge": [0.52, 0.52, 0.52],
    "metallic": 0.0,
    "rough_min": 0.45,
    "rough_max": 0.85,
    "bump_scale": 16.0,
    "bump_strength": 0.35,
}


def setup_cycles(samples: int = 24) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = max(4, int(samples))
    scene.cycles.use_denoising = True
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for dev_type in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = dev_type
                prefs.get_devices()
                gpu_devs = [d for d in prefs.devices if d.type == dev_type]
                if gpu_devs:
                    for d in prefs.devices:
                        d.use = (d.type == dev_type)
                    scene.cycles.device = "GPU"
                    return
            except Exception:
                continue
    except Exception:
        pass
    scene.cycles.device = "CPU"


def build_procedural_material(name: str, spec: dict, fallback_tint: list[float]) -> bpy.types.Material:
    cfg = {**DEFAULT_MAT, **(spec or {})}
    base = cfg.get("base") or fallback_tint
    edge = cfg.get("edge") or [min(1.0, c * 1.45) for c in base]
    kind = cfg.get("kind", "stone")
    metallic = float(cfg.get("metallic", 0.0))
    r_min = float(cfg.get("rough_min", 0.35))
    r_max = float(cfg.get("rough_max", 0.75))
    b_scale = float(cfg.get("bump_scale", 18.0))
    b_str = float(cfg.get("bump_strength", 0.30))

    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    mat.diffuse_color = (*base[:3], 1.0)
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = metallic
    if cfg.get("coat_weight") is not None and "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = float(cfg["coat_weight"])
    if cfg.get("alpha") is not None and "Alpha" in bsdf.inputs:
        alpha_v = float(cfg["alpha"])
        bsdf.inputs["Alpha"].default_value = alpha_v
        if alpha_v < 0.999 and hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
    if cfg.get("emission") is not None and "Emission Color" in bsdf.inputs:
        em = cfg["emission"]
        bsdf.inputs["Emission Color"].default_value = (*em[:3], 1.0)
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = float(cfg.get("emission_strength", 1.0))
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    geom = nt.nodes.new("ShaderNodeNewGeometry")

    vec_out = tc.outputs["Object"]
    if kind == "wood":
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (1.5, 1.5, 10.0)
        nt.links.new(vec_out, mp.inputs["Vector"])
        vec_out = mp.outputs["Vector"]

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = b_scale
    noise.inputs["Detail"].default_value = 9.0
    noise.inputs["Roughness"].default_value = 0.68
    if kind == "wood":
        noise.inputs["Distortion"].default_value = 1.2
    nt.links.new(vec_out, noise.inputs["Vector"])

    # Edge-wear highlights via Geometry Pointiness (subtle on metal/stone, gentle mottling on organics)
    if kind in ("metal", "stone"):
        ramp_e = nt.nodes.new("ShaderNodeValToRGB")
        ramp_e.color_ramp.elements[0].position = 0.508
        ramp_e.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        ramp_e.color_ramp.elements[1].position = 0.560
        ramp_e.color_ramp.elements[1].color = (0.82, 0.82, 0.82, 1.0)
        nt.links.new(geom.outputs["Pointiness"], ramp_e.inputs["Fac"])
        edge_fac = ramp_e.outputs["Color"]
    else:
        edge_fac = noise.outputs["Fac"]

    mix_c = nt.nodes.new("ShaderNodeMix")
    mix_c.data_type = "RGBA"
    mix_c.inputs["A"].default_value = (*base[:3], 1.0)
    mix_c.inputs["B"].default_value = (*edge[:3], 1.0)
    nt.links.new(edge_fac, mix_c.inputs["Factor"])

    # Soft raytraced Cycles Ambient Occlusion for recessed crevices
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 12
    ao.inputs["Distance"].default_value = 0.25
    ramp_ao = nt.nodes.new("ShaderNodeValToRGB")
    ramp_ao.color_ramp.elements[0].position = 0.10
    ramp_ao.color_ramp.elements[0].color = (0.38, 0.38, 0.38, 1.0)
    ramp_ao.color_ramp.elements[1].position = 0.86
    ramp_ao.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(ao.outputs["AO"], ramp_ao.inputs["Fac"])

    mul_ao = nt.nodes.new("ShaderNodeMix")
    mul_ao.data_type = "RGBA"
    mul_ao.blend_type = "MULTIPLY"
    mul_ao.inputs["Factor"].default_value = 0.82
    nt.links.new(mix_c.outputs["Result"], mul_ao.inputs["A"])
    nt.links.new(ramp_ao.outputs["Color"], mul_ao.inputs["B"])
    nt.links.new(mul_ao.outputs["Result"], bsdf.inputs["Base Color"])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = r_min
    mr.inputs["To Max"].default_value = r_max
    nt.links.new(noise.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = b_str
    bump.inputs["Distance"].default_value = 0.012
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def prepare_geometry(
    obj: bpy.types.Object, smooth: bool, bevel: float, triangulate: bool, smooth_angle: float | None = None
) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    if bevel > 0.0:
        mod = obj.modifiers.new("FoundryBevel", "BEVEL")
        mod.width = bevel
        mod.segments = 2
        mod.limit_method = "ANGLE"
        mod.angle_limit = math.radians(30.0)
        bpy.ops.object.modifier_apply(modifier=mod.name)

    if smooth or smooth_angle is not None:
        for p in obj.data.polygons:
            p.use_smooth = True

    if smooth_angle is not None:
        es = obj.modifiers.new("FoundryEdgeSplit", "EDGE_SPLIT")
        es.use_edge_angle = True
        es.split_angle = math.radians(float(smooth_angle))
        es.use_edge_sharp = False
        bpy.ops.object.modifier_apply(modifier=es.name)

    if triangulate:
        mod = obj.modifiers.new("FoundryTriangulate", "TRIANGULATE")
        bpy.ops.object.modifier_apply(modifier=mod.name)


def bake_pbr(obj: bpy.types.Object, out_dir: str, size: int = 1024, samples: int = 24) -> list[str]:
    """Smart-UV unwrap and Cycles-bake Albedo(AO+EdgeWear), Roughness, and Tangent Normal.

    Clones material slots per object and temporarily zeroes Metallic during the DIFFUSE pass
    so metallic regions bake their true base color instead of black.
    """
    setup_cycles(samples)

    # Isolate object from any other meshes in the scene during raytraced AO baking
    prev_hide = {}
    for o in bpy.data.objects:
        if o.type == "MESH":
            prev_hide[o.name] = o.hide_render
            o.hide_render = (o != obj)

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    # Clone material datablocks so baking one object never mutates another's slots
    for i, mat in enumerate(list(obj.data.materials)):
        if mat:
            obj.data.materials[i] = mat.copy()

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(60.0), island_margin=0.015)
    bpy.ops.object.mode_set(mode="OBJECT")

    img_alb = bpy.data.images.new("baked_albedo", width=size, height=size, alpha=False)
    img_rgh = bpy.data.images.new("baked_roughness", width=size, height=size, alpha=False)
    img_rgh.colorspace_settings.name = "Non-Color"
    img_nrm = bpy.data.images.new("baked_normal", width=size, height=size, alpha=False)
    img_nrm.colorspace_settings.name = "Non-Color"

    target_nodes = []
    saved_metallic = {}
    for mat in obj.data.materials:
        if not mat or not mat.use_nodes:
            continue
        node = mat.node_tree.nodes.new("ShaderNodeTexImage")
        mat.node_tree.nodes.active = node
        target_nodes.append((mat, node))
        for n in mat.node_tree.nodes:
            if n.type == "BSDF_PRINCIPLED":
                saved_metallic[mat.name] = float(n.inputs["Metallic"].default_value)
                n.inputs["Metallic"].default_value = 0.0
                break

    scene = bpy.context.scene
    scene.render.bake.margin = 16
    scene.render.bake.use_clear = True

    for _, node in target_nodes:
        node.image = img_alb
    scene.cycles.bake_type = "DIFFUSE"
    scene.render.bake.use_pass_direct = False
    scene.render.bake.use_pass_indirect = False
    scene.render.bake.use_pass_color = True
    bpy.ops.object.bake(type="DIFFUSE")

    for _, node in target_nodes:
        node.image = img_rgh
    bpy.ops.object.bake(type="ROUGHNESS")

    for _, node in target_nodes:
        node.image = img_nrm
    bpy.ops.object.bake(type="NORMAL")

    for nm, was_h in prev_hide.items():
        if nm in bpy.data.objects:
            bpy.data.objects[nm].hide_render = was_h

    saved_files = []
    for fname, img in (
        ("baked_albedo.png", img_alb),
        ("baked_roughness.png", img_rgh),
        ("baked_normal.png", img_nrm),
    ):
        fpath = os.path.join(out_dir, fname)
        img.filepath_raw = fpath
        img.file_format = "PNG"
        img.save()
        saved_files.append(fname)

    # Rewire every material slot cleanly to baked PBR with restored Metallic
    for mat in list(obj.data.materials):
        if not mat:
            continue
        met_val = saved_metallic.get(mat.name, 0.0)
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Metallic"].default_value = met_val
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

        na = nt.nodes.new("ShaderNodeTexImage")
        na.image = img_alb
        nt.links.new(na.outputs["Color"], bsdf.inputs["Base Color"])

        nr = nt.nodes.new("ShaderNodeTexImage")
        nr.image = img_rgh
        nt.links.new(nr.outputs["Color"], bsdf.inputs["Roughness"])

        nn = nt.nodes.new("ShaderNodeTexImage")
        nn.image = img_nrm
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(nn.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    return saved_files


def _smooth_and_normalize_weights(
    model: bpy.types.Object, factor: float = 0.5, passes: int = 2, limit: int = 4
) -> None:
    """Pure-data Laplacian weight smoother + top-N bone limiter (no UI mode/poll needed)."""
    mesh = model.data
    n_verts = len(mesh.vertices)
    if n_verts == 0 or len(model.vertex_groups) == 0:
        return
    adj: list[list[int]] = [[] for _ in range(n_verts)]
    for e in mesh.edges:
        a, b = e.vertices[0], e.vertices[1]
        adj[a].append(b)
        adj[b].append(a)
    weights: list[dict[int, float]] = [
        {g.group: g.weight for g in v.groups if g.weight > 1e-6} for v in mesh.vertices
    ]
    for _ in range(passes):
        nxt: list[dict[int, float]] = []
        for i, cur in enumerate(weights):
            nbrs = adj[i]
            if not nbrs:
                nxt.append(cur)
                continue
            acc: dict[int, float] = {}
            for nb in nbrs:
                for g, w in weights[nb].items():
                    acc[g] = acc.get(g, 0.0) + w
            inv = 1.0 / len(nbrs)
            keys = set(cur) | set(acc)
            blended = {}
            for g in keys:
                val = (1.0 - factor) * cur.get(g, 0.0) + factor * (acc.get(g, 0.0) * inv)
                if val > 1e-5:
                    blended[g] = val
            nxt.append(blended)
        weights = nxt

    vgs = list(model.vertex_groups)
    for vg in vgs:
        vg.remove(list(range(n_verts)))
    for i, cur in enumerate(weights):
        top = sorted(cur.items(), key=lambda kv: kv[1], reverse=True)[:limit]
        total = sum(w for _, w in top)
        if total <= 1e-8:
            continue
        for g, w in top:
            vgs[g].add([i], w / total, "REPLACE")


def attach_to_rig(
    model: bpy.types.Object,
    rig_path: str,
    skin_mode: str,
    skin_bone: str | None = None,
    keep_body_for_render: bool = False,
):
    """Import a rig .glb, skin `model` onto its armature ('transfer' or 'bone').
    When `keep_body_for_render` is True, returns `(armature, body_meshes)` so sheets can draw the rig body."""
    if not rig_path or not os.path.isfile(rig_path):
        raise FileNotFoundError(f"rig not found: {rig_path}")

    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=rig_path)
    imported = [o for o in bpy.data.objects if o not in before]
    view_objs = set(bpy.context.view_layer.objects)
    armatures = [o for o in imported if o.type == "ARMATURE" and o in view_objs]
    if not armatures:
        raise ValueError(f"rig {rig_path!r} contains no ARMATURE object")
    armature = armatures[0]
    src_meshes = [o for o in imported if o.type == "MESH" and o in view_objs and len(o.vertex_groups) > 0]

    bpy.ops.object.select_all(action="DESELECT")
    model.select_set(True)
    bpy.context.view_layer.objects.active = model

    if skin_mode == "transfer":
        if not src_meshes:
            raise ValueError(f"rig {rig_path!r} has no weighted source MESH for skin_mode='transfer'; use skin_mode='bone'")
        if len(src_meshes) > 1:
            bpy.ops.object.select_all(action="DESELECT")
            for m in src_meshes:
                m.select_set(True)
            bpy.context.view_layer.objects.active = src_meshes[0]
            bpy.ops.object.join()
            src_mesh = bpy.context.view_layer.objects.active
            src_meshes = [src_mesh]
        else:
            src_mesh = src_meshes[0]

        bpy.ops.object.select_all(action="DESELECT")
        model.select_set(True)
        bpy.context.view_layer.objects.active = model
        for vg in src_mesh.vertex_groups:
            if vg.name not in model.vertex_groups:
                model.vertex_groups.new(name=vg.name)

        dt = model.modifiers.new("FoundrySkinTransfer", "DATA_TRANSFER")
        dt.object = src_mesh
        dt.use_vert_data = True
        dt.data_types_verts = {"VGROUP_WEIGHTS"}
        dt.vert_mapping = "POLYINTERP_NEAREST"
        dt.layers_vgroup_select_src = "ALL"
        dt.layers_vgroup_select_dst = "NAME"
        bpy.ops.object.modifier_apply(modifier=dt.name)

        _smooth_and_normalize_weights(model, factor=0.5, passes=2, limit=4)

    elif skin_mode == "bone":
        bone_names = [b.name for b in armature.data.bones]
        if not skin_bone or skin_bone not in bone_names:
            sample = ", ".join(bone_names[:12])
            raise ValueError(f"bone {skin_bone!r} not in rig; available (first 12): {sample}")
        vg = model.vertex_groups.new(name=skin_bone)
        vg.add(list(range(len(model.data.vertices))), 1.0, "REPLACE")
    else:
        raise ValueError(f"unknown skin_mode {skin_mode!r}")

    model.parent = armature
    model.matrix_parent_inverse = armature.matrix_world.inverted()
    arm_mod = model.modifiers.new("Armature", "ARMATURE")
    arm_mod.object = armature

    # Clean up temporary imported reference meshes/empties, keeping only the armature (and optionally body meshes)
    kept_bodies: list[bpy.types.Object] = []
    for obj in list(imported):
        if obj == armature or obj.name not in bpy.data.objects:
            continue
        if keep_body_for_render and obj in src_meshes:
            kept_bodies.append(obj)
            continue
        bpy.data.objects.remove(obj, do_unlink=True)

    return (armature, kept_bodies) if keep_body_for_render else armature
