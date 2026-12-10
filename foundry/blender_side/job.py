"""Runs inside Blender (`blender --background --factory-startup --python job.py -- job.json`).

Turns a built mesh (mesh.json, made in plain Python by the foundry) into the exported
models and the raw renders the sheet is laid out from. No shape-making happens here.

job.json:
  mesh          path to mesh.json (verts, faces, regions, uvs, parts, sockets)
  out_dir       where model.glb, parts.glb and renders/*.png go
  region_tints  {region: [r, g, b]} for the renders
  views         [{"name", "dir": [x, y, z] (camera toward the model), "kind": shaded|wire|silhouette}]
  extent        metres the orthographic camera shows (same for every variant of a family)
  size          render size in pixels (square)
  reference     optional path to a reference model (.glb) placed beside the asset
  reference_offset  [x, y, z] metres for it
Writes result.json in out_dir: {"ok", "files", "uv_layers", "error"}.
"""

import json
import math
import os
import sys
import traceback

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bake as pbr_bake


def main():
    job_path = sys.argv[sys.argv.index("--") + 1]
    with open(job_path, encoding="utf-8") as f:
        job = json.load(f)
    out = job["out_dir"]
    os.makedirs(os.path.join(out, "renders"), exist_ok=True)
    result = {"ok": False, "files": []}
    try:
        with open(job["mesh"], encoding="utf-8") as f:
            data = json.load(f)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        do_bake = bool(job.get("bake", False))
        smooth_angle = job.get("smooth_angle")
        do_smooth = bool(job.get("smooth", False)) or (do_bake and smooth_angle is None)
        bevel_w = float(job.get("bevel", 0.0))
        export_only = bool(job.get("export_only", False))
        mats = materials(
            data["regions"],
            job.get("region_tints", {}),
            job.get("region_materials", {}),
            do_bake=do_bake,
            user_region_materials=set(job.get("user_region_materials", [])),
            has_colors=bool(data.get("colors")),
        )
        model = make_object(data["name"], data, range(len(data["faces"])), mats, smooth=do_smooth)
        pbr_bake.prepare_geometry(
            model, smooth=do_smooth, bevel=bevel_w, triangulate=True, smooth_angle=smooth_angle
        )
        if do_bake:
            baked_files = pbr_bake.bake_pbr(
                model, out, size=int(job.get("bake_size", 1024)), samples=int(job.get("bake_samples", 24))
            )
            result["files"].extend(baked_files)
        skin_mode = job.get("skin_mode", "none")
        armature = None
        rig_bodies = []
        if skin_mode and skin_mode != "none":
            keep_body = (not export_only) and bool(job.get("show_rig_body", True))
            attached = pbr_bake.attach_to_rig(
                model, job.get("rig"), skin_mode, job.get("skin_bone"), keep_body_for_render=keep_body
            )
            if keep_body:
                armature, rig_bodies = attached
            else:
                armature = attached
        sockets = make_sockets(data, model)
        export_objs = ([armature] if armature is not None else []) + [model, *sockets]
        export(os.path.join(out, "model.glb"), export_objs, with_tangents=True, skinned=(armature is not None))
        result["files"].append("model.glb")
        if not export_only:
            part_objs = [make_object(p["id"], data, range(*p["faces"]), mats, smooth=do_smooth) for p in data["parts"]]
            export(os.path.join(out, "parts.glb"), part_objs, with_tangents=True)
            result["files"].append("parts.glb")
            for obj in part_objs:
                bpy.data.objects.remove(obj, do_unlink=True)
        result["uv_layers"] = len(model.data.uv_layers)
        if (not export_only) and job.get("views"):
            result["files"].extend(render_views(job, model, out, rig_bodies=rig_bodies))
        result["ok"] = True
    except Exception:
        result["error"] = traceback.format_exc()
    with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


def _wire_plain_textures(mat, bsdf, spec):
    """Attach optional packed albedo/roughness/normal PNGs to Principled BSDF for glTF export."""
    tex_path = spec.get("texture")
    rgh_path = spec.get("roughness_map")
    nrm_path = spec.get("normal_map")
    if not (tex_path or rgh_path or nrm_path):
        return
    nt = mat.node_tree
    uv_scale = spec.get("uv_scale")
    vec_out = None
    if uv_scale:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (float(uv_scale[0]), float(uv_scale[1]), 1.0)
        nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
        vec_out = mp.outputs["Vector"]

    def load_tex(path, non_color=False):
        img = bpy.data.images.load(os.path.normpath(path), check_existing=True)
        if non_color:
            img.colorspace_settings.name = "Non-Color"
        try:
            img.pack()
        except Exception:
            pass
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image = img
        if vec_out is not None:
            nt.links.new(vec_out, node.inputs["Vector"])
        return node

    if tex_path and os.path.isfile(tex_path):
        t_node = load_tex(tex_path, non_color=False)
        color_out = t_node.outputs["Color"]
        tint = spec.get("tint")
        if tint is not None:
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.inputs["Factor"].default_value = 1.0
            mix.inputs["B"].default_value = (*tint[:3], 1.0)
            nt.links.new(color_out, mix.inputs["A"])
            color_out = mix.outputs["Result"]
        nt.links.new(color_out, bsdf.inputs["Base Color"])
        alpha_mode = str(spec.get("alpha_mode", "OPAQUE")).upper()
        if alpha_mode == "MASK" and "Alpha" in bsdf.inputs:
            cutoff = float(spec.get("alpha_cutoff", 0.5))
            gt = nt.nodes.new("ShaderNodeMath")
            gt.operation = "GREATER_THAN"
            gt.inputs[1].default_value = cutoff
            nt.links.new(t_node.outputs["Alpha"], gt.inputs[0])
            nt.links.new(gt.outputs["Value"], bsdf.inputs["Alpha"])
            if hasattr(mat, "surface_render_method"):
                mat.surface_render_method = "DITHERED"
        elif alpha_mode == "BLEND" and "Alpha" in bsdf.inputs:
            nt.links.new(t_node.outputs["Alpha"], bsdf.inputs["Alpha"])
            if hasattr(mat, "surface_render_method"):
                mat.surface_render_method = "BLENDED"
    if rgh_path and os.path.isfile(rgh_path):
        r_node = load_tex(rgh_path, non_color=True)
        nt.links.new(r_node.outputs["Color"], bsdf.inputs["Roughness"])
    if nrm_path and os.path.isfile(nrm_path):
        n_node = load_tex(nrm_path, non_color=True)
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(n_node.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])


def _wire_vertex_color_multiply(mat, bsdf):
    """Multiply the current Base Color (linked texture/mix or constant) by vertex attribute `Color`."""
    nt = mat.node_tree
    vc = nt.nodes.new("ShaderNodeVertexColor")
    vc.layer_name = "Color"
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 1.0
    bc_inp = bsdf.inputs["Base Color"]
    if bc_inp.is_linked:
        src = bc_inp.links[0].from_socket
        nt.links.remove(bc_inp.links[0])
        nt.links.new(src, mix.inputs["A"])
    else:
        mix.inputs["A"].default_value = tuple(bc_inp.default_value)
    nt.links.new(vc.outputs["Color"], mix.inputs["B"])
    nt.links.new(mix.outputs["Result"], bc_inp)


def materials(regions, tints, region_materials=None, do_bake=False, user_region_materials=None, has_colors=False):
    mats = {}
    rm = region_materials or {}
    user_rm = user_region_materials or set()
    for name in sorted(set(regions)):
        tint = tints.get(name, [0.6, 0.6, 0.6])
        if do_bake:
            mats[name] = pbr_bake.build_procedural_material(name, rm.get(name), tint)
        else:
            spec = rm.get(name) if name in user_rm else None
            base = (spec.get("base") if spec else None) or tint
            mat = bpy.data.materials.new(name)
            if mat.node_tree is None:
                mat.use_nodes = True
            mat.diffuse_color = (*base[:3], 1.0)
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf:
                bsdf.inputs["Base Color"].default_value = (*base[:3], 1.0)
                if spec is not None:
                    metallic = float(spec.get("metallic", 0.0))
                    if "roughness" in spec:
                        roughness = float(spec["roughness"])
                    elif "rough_min" in spec or "rough_max" in spec:
                        roughness = 0.5 * (float(spec.get("rough_min", 0.4)) + float(spec.get("rough_max", 0.7)))
                    else:
                        roughness = 0.34 if metallic > 0.5 else 0.72
                    bsdf.inputs["Metallic"].default_value = metallic
                    bsdf.inputs["Roughness"].default_value = roughness
                    if "coat_weight" in spec and "Coat Weight" in bsdf.inputs:
                        bsdf.inputs["Coat Weight"].default_value = float(spec["coat_weight"])
                    if "alpha" in spec and "Alpha" in bsdf.inputs:
                        alpha_v = float(spec["alpha"])
                        bsdf.inputs["Alpha"].default_value = alpha_v
                        if alpha_v < 0.999 and hasattr(mat, "surface_render_method"):
                            mat.surface_render_method = "BLENDED"
                    if "emission" in spec and "Emission Color" in bsdf.inputs:
                        em = spec["emission"]
                        bsdf.inputs["Emission Color"].default_value = (*em[:3], 1.0)
                        if "Emission Strength" in bsdf.inputs:
                            bsdf.inputs["Emission Strength"].default_value = float(spec.get("emission_strength", 1.0))
                    if spec.get("double_sided"):
                        mat.use_backface_culling = False
                    _wire_plain_textures(mat, bsdf, spec)
                else:
                    is_metal = name in ("metal", "trim")
                    bsdf.inputs["Metallic"].default_value = 0.68 if is_metal else 0.0
                    bsdf.inputs["Roughness"].default_value = 0.34 if is_metal else 0.72
                if has_colors:
                    _wire_vertex_color_multiply(mat, bsdf)
            mats[name] = mat
    return mats


def make_object(name, data, faces, mats, smooth=False):
    faces = list(faces)
    all_faces = data["faces"]
    all_verts = data["verts"]
    all_regions = data["regions"]
    all_uvs = data["uvs"]
    used = sorted({i for f in faces for i in all_faces[f]})
    remap = {old: new for new, old in enumerate(used)}
    verts = [all_verts[i] for i in used]
    tris = [[remap[i] for i in all_faces[f]] for f in faces]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], tris)
    order = sorted({all_regions[f] for f in faces})
    idx_map = {r: i for i, r in enumerate(order)}
    for region in order:
        mesh.materials.append(mats[region])
    mat_indices = [idx_map[all_regions[f]] for f in faces]
    mesh.polygons.foreach_set("material_index", mat_indices)
    mesh.polygons.foreach_set("use_smooth", [smooth] * len(faces))
    uv = mesh.uv_layers.new(name="UVMap")
    flat_uvs = [coord for f in faces for corner in all_uvs[f] for coord in corner]
    if len(flat_uvs) == len(uv.data) * 2:
        uv.data.foreach_set("uv", flat_uvs)
    else:
        for poly, f in zip(mesh.polygons, faces):
            for loop_index, corner in zip(poly.loop_indices, all_uvs[f]):
                uv.data[loop_index].uv = corner
    all_colors = data.get("colors")
    if all_colors is not None and len(all_colors) == len(all_verts):
        ca = mesh.color_attributes.new(name="Color", type="FLOAT_COLOR", domain="POINT")
        flat_col = [float(c) for i in used for c in (all_colors[i] if len(all_colors[i]) == 4 else (*all_colors[i][:3], 1.0))]
        ca.data.foreach_set("color", flat_col)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def frame_matrix(f):
    m = Matrix.Identity(4)
    for col, axis in enumerate(("x", "y", "z")):
        for row in range(3):
            m[row][col] = f[axis][row]
    for row in range(3):
        m[row][3] = f["origin"][row]
    return m


def make_sockets(data, parent):
    out = []
    for name, f in data.get("sockets", {}).items():
        empty = bpy.data.objects.new("socket_" + name, None)
        empty.empty_display_size = 0.05
        bpy.context.scene.collection.objects.link(empty)
        empty.matrix_world = frame_matrix(f)
        empty.parent = parent
        out.append(empty)
    return out


def export(path, objects, with_tangents=False, skinned=False):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    with long_path_isdir():
        bpy.ops.export_scene.gltf(
            filepath=os.path.normpath(path),
            export_format="GLB",
            use_selection=True,
            export_apply=not skinned,
            export_yup=True,
            export_normals=True,
            export_tangents=with_tangents,
            export_texcoords=True,
            export_skins=skinned,
            export_animations=skinned,
        )


LONG_PREFIX = "\\\\?\\"  # the four characters \\?\


class long_path_isdir:
    """Blender sometimes hands the glTF exporter a long-path form (LONG_PREFIX) of the file path;
    the exporter appends "/" to its folder, which Windows rejects under that prefix, so its
    "does the folder exist" check fails and it tries to create it (seen on Blender 5.1,
    more often with several builds at once). While exporting, the check sees the folder
    through a normalised path. The folder always exists: the foundry makes it first."""

    def __enter__(self):
        self.original = os.path.isdir

        def isdir(p):
            s = os.fspath(p)
            if s.startswith(LONG_PREFIX):
                s = os.path.normpath(s[len(LONG_PREFIX):])
            return self.original(s)

        os.path.isdir = isdir
        return self

    def __exit__(self, *exc):
        os.path.isdir = self.original
        return False


def _setup_studio_lights(centre, span):
    lights = []
    for name, offset, energy, size in (
        ("FoundryKey", (1.6, -2.0, 2.2), 180.0 * span * span, span * 1.2),
        ("FoundryFill", (-2.2, -1.2, 1.0), 70.0 * span * span, span * 1.8),
        ("FoundryRim", (0.2, 2.4, 1.6), 95.0 * span * span, span * 1.4),
    ):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        ld.size = size
        lo = bpy.data.objects.new(name, ld)
        bpy.context.scene.collection.objects.link(lo)
        loc = centre + Vector(offset) * span
        lo.location = loc
        direction = (centre - loc).normalized()
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        lights.append(lo)
    return lights


def render_views(job, model, out, rig_bodies=None):
    scene = bpy.context.scene
    engine_pref = job.get("render_engine", "workbench")
    scene.render.resolution_x = scene.render.resolution_y = job.get("size", 512)
    world = bpy.data.worlds.new("World")
    scene.world = world
    rig_bodies = list(rig_bodies or [])
    base_objs = [model, *rig_bodies]
    lo, hi = bounds(base_objs)
    extent = job.get("extent") or max(hi - lo) * 1.15
    ref = load_reference(job)
    cam = camera(extent)
    lights = _setup_studio_lights((lo + hi) / 2, max(extent, 0.5)) if engine_pref in ("eevee", "cycles") else []
    files = []
    for view in job["views"]:
        kind = view["kind"]
        with_ref = bool(kind == "scale" and ref)
        for o in ref or []:
            o.hide_render = not with_ref
        for rb in rig_bodies:
            rb.hide_render = (kind == "silhouette")
        objs = [model, *(rig_bodies if kind != "silhouette" else []), *(ref if with_ref else [])]
        vlo, vhi = bounds(objs)
        span = view_extent(lo, hi, vlo, vhi, view["dir"], job.get("extent"), with_ref=with_ref)
        use_pbr = engine_pref in ("eevee", "cycles") and kind in ("shaded", "scale")
        if use_pbr:
            if engine_pref == "cycles":
                pbr_bake.setup_cycles(samples=16)
            else:
                scene.render.engine = "BLENDER_EEVEE"
            if world.node_tree is None:
                world.use_nodes = True
            bg = world.node_tree.nodes.get("Background")
            if bg:
                bg.inputs[0].default_value = (0.30, 0.32, 0.36, 1.0)
                bg.inputs[1].default_value = 0.85
            scene.view_settings.view_transform = "AgX"
        else:
            scene.render.engine = "BLENDER_WORKBENCH"
            style(scene, world, kind)
        for lobj in lights:
            lobj.hide_render = not use_pbr
        wire = wire_copy(model, span * 0.002) if kind == "wire" else None
        aim(cam, (vlo + vhi) / 2, Vector(view["dir"]), span)
        path = os.path.join(out, "renders", view["name"] + ".png")
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        files.append("renders/" + view["name"] + ".png")
        if wire is not None:
            bpy.data.objects.remove(wire, do_unlink=True)
    return files


def load_reference(job):
    path = job.get("reference")
    if not path:
        return None
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    off = Vector(job.get("reference_offset", [0.8, 0, 0]))
    for o in new:
        if o.parent is None:
            o.location += off
    return [o for o in new if o.type == "MESH"] or None


def projected_extent(lo, hi, direction, pad=1.15):
    """Orthographic frame size covering AABB `(lo, hi)` seen along `direction`, matching `aim()`."""
    dx, dy, dz = float(direction[0]), float(direction[1]), float(direction[2])
    n = math.sqrt(dx * dx + dy * dy + dz * dz)
    if n < 1e-12:
        raise ValueError("direction must be non-zero")
    d = (dx / n, dy / n, dz / n)
    up = (0.0, 1.0, 0.0) if abs(d[2]) > 0.99 else (0.0, 0.0, 1.0)
    rx = d[1] * up[2] - d[2] * up[1]
    ry = d[2] * up[0] - d[0] * up[2]
    rz = d[0] * up[1] - d[1] * up[0]
    rn = math.sqrt(rx * rx + ry * ry + rz * rz)
    right = (rx / rn, ry / rn, rz / rn)
    ux = right[1] * d[2] - right[2] * d[1]
    uy = right[2] * d[0] - right[0] * d[2]
    uz = right[0] * d[1] - right[1] * d[0]
    un = math.sqrt(ux * ux + uy * uy + uz * uz)
    true_up = (ux / un, uy / un, uz / un)
    cx = (float(lo[0]) + float(hi[0])) * 0.5
    cy = (float(lo[1]) + float(hi[1])) * 0.5
    cz = (float(lo[2]) + float(hi[2])) * 0.5
    us = []
    vs = []
    for x in (float(lo[0]), float(hi[0])):
        for y in (float(lo[1]), float(hi[1])):
            for z in (float(lo[2]), float(hi[2])):
                px, py, pz = x - cx, y - cy, z - cz
                us.append(px * right[0] + py * right[1] + pz * right[2])
                vs.append(px * true_up[0] + py * true_up[1] + pz * true_up[2])
    u_span = max(us) - min(us)
    v_span = max(vs) - min(vs)
    return max(u_span, v_span) * float(pad)


def view_extent(lo, hi, vlo, vhi, direction, configured_extent=None, with_ref=False):
    """Orthographic camera extent for one view, expanding auto-framed angled views so corners never clip."""
    base = float(configured_extent) if configured_extent else max(float(hi[i]) - float(lo[i]) for i in range(3)) * 1.15
    if with_ref:
        ref_span = max(
            max(float(vhi[i]) - float(vlo[i]) for i in range(3)) * 1.1,
            projected_extent(vlo, vhi, direction, pad=1.10),
        )
        return max(base, ref_span)
    if configured_extent:
        return base
    return max(base, projected_extent(vlo, vhi, direction, pad=1.15))


def bounds(objs):
    pts = [o.matrix_world @ v.co for o in objs if o.type == "MESH" for v in o.data.vertices]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi


def camera(extent):
    data = bpy.data.cameras.new("Cam")
    data.type = "ORTHO"
    data.ortho_scale = extent
    cam = bpy.data.objects.new("Cam", data)
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    return cam


def aim(cam, centre, direction, extent):
    """Points the camera along `direction`, world up (+z) kept up; straight down keeps +y up."""
    d = direction.normalized()
    cam.data.ortho_scale = extent
    location = centre - d * extent * 3
    up = Vector((0, 1, 0)) if abs(d.z) > 0.99 else Vector((0, 0, 1))
    right = d.cross(up).normalized()
    true_up = right.cross(d).normalized()
    rot = Matrix((right, true_up, -d)).transposed()
    cam.matrix_world = Matrix.Translation(location) @ rot.to_4x4()
    cam.data.clip_end = extent * 10


def style(scene, world, kind):
    shading = scene.display.shading
    if kind == "silhouette":
        shading.light = "FLAT"
        shading.color_type = "SINGLE"
        shading.single_color = (0.0, 0.0, 0.0)
        world.color = (1.0, 1.0, 1.0)
        scene.view_settings.view_transform = "Standard"
    else:
        shading.light = "STUDIO"
        shading.color_type = "SINGLE" if kind == "scale" else "MATERIAL"
        shading.single_color = (0.7, 0.7, 0.7)
        shading.show_cavity = True
        world.color = (0.32, 0.34, 0.37)
        scene.view_settings.view_transform = "Standard"


def wire_copy(model, thickness):
    wire = model.copy()
    wire.data = model.data.copy()
    bpy.context.scene.collection.objects.link(wire)
    mod = wire.modifiers.new("wire", "WIREFRAME")
    mod.thickness = thickness  # scales with the frame, so small and large assets read alike
    mod.use_even_offset = False
    mod.use_replace = True
    mat = bpy.data.materials.new("wire_black")
    mat.diffuse_color = (0.02, 0.02, 0.02, 1.0)
    wire.data.materials.clear()
    wire.data.materials.append(mat)
    return wire


if __name__ == "__main__":
    main()
