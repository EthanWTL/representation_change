"""Render one GridGrasp v2 spec with Blender 4.5 Cycles.

  CUDA_VISIBLE_DEVICES=0 blender -b --factory-startup -P render_blender.py -- --spec specs/X.json --out frames/X
      [--frame-start 29]            render only frames >= 29 (the _b video of a pair: frames 0-28 = those of _a)
      [--frames 0,72,96,120]        stills only
Writes <out>/rgb_XXXX.png (8-bit sRGB), <out>/idx.npz (uint8 object pass_index per pixel, from the index pass, which
Cycles writes from the first sample only, so it is not anti-aliased) and <out>/render_info.json.
v2 vs v1: objects are keyed by pass_index (no grid), the gripper is scaled per scene (spec["gripper"]), and the arm
leaves the wrist tilted back from vertical (it recedes from the close camera instead of growing toward it).
"""
import argparse
import json
import math
import os
import sys
import time

import bpy
from mathutils import Matrix, Vector


def srgb2lin(c):
    c = c / 255.0 if c > 1.0 else c
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def lin3(rgb255):
    return tuple(srgb2lin(float(v)) for v in rgb255)


def lin_from_unit(rgb01):  # sampler colours are sRGB in [0, 1]
    return tuple(srgb2lin(float(v)) if v > 0 else 0.0 for v in rgb01)


# ----------------------------------------------------------------------------------------------------------------
def principled(name, color, rough, metal=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1.0)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    return m, b


def table_material(p):
    c1 = lin_from_unit(p["c1"])
    m, b = principled("table", c1, p["rough"])
    if p["kind"] == "solid":
        return m
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    tc = N.new("ShaderNodeTexCoord")
    mp = N.new("ShaderNodeMapping")
    L.new(tc.outputs["Object"], mp.inputs["Vector"])
    ramp = N.new("ShaderNodeValToRGB")
    if p["kind"] == "wood":
        mp.inputs["Scale"].default_value = (1.0, p["stretch"], 1.0)
        mp.inputs["Rotation"].default_value = (0.0, 0.0, p["rot"])
        wave = N.new("ShaderNodeTexWave")
        wave.wave_type = "BANDS"
        wave.bands_direction = "X"
        wave.inputs["Scale"].default_value = p["scale"]
        wave.inputs["Distortion"].default_value = p["distortion"]
        wave.inputs["Detail"].default_value = 3.0
        wave.inputs["Detail Scale"].default_value = 1.5
        L.new(mp.outputs["Vector"], wave.inputs["Vector"])
        ramp.color_ramp.elements[0].color = (*lin_from_unit(p["c1"]), 1.0)
        ramp.color_ramp.elements[1].color = (*lin_from_unit(p["c2"]), 1.0)
        L.new(wave.outputs["Fac"], ramp.inputs["Fac"])
        L.new(ramp.outputs["Color"], b.inputs["Base Color"])
    elif p["kind"] == "speckle":
        nz = N.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = p["scale"]
        nz.inputs["Detail"].default_value = 2.0
        L.new(mp.outputs["Vector"], nz.inputs["Vector"])
        ramp.color_ramp.interpolation = "CONSTANT"
        ramp.color_ramp.elements[0].color = (*lin_from_unit(p["c1"]), 1.0)
        ramp.color_ramp.elements[1].position = 0.56
        ramp.color_ramp.elements[1].color = (*lin_from_unit(p["c2"]), 1.0)
        L.new(nz.outputs["Fac"], ramp.inputs["Fac"])
        L.new(ramp.outputs["Color"], b.inputs["Base Color"])
    elif p["kind"] == "marble":
        nz = N.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = p["scale"]
        nz.inputs["Detail"].default_value = 10.0
        nz.inputs["Distortion"].default_value = 2.5
        L.new(mp.outputs["Vector"], nz.inputs["Vector"])
        ramp.color_ramp.elements[0].position = 0.475
        ramp.color_ramp.elements[0].color = (*lin_from_unit(p["c1"]), 1.0)
        e = ramp.color_ramp.elements.new(0.5)
        e.color = (*lin_from_unit(p["c2"]), 1.0)
        ramp.color_ramp.elements[2].position = 0.525
        ramp.color_ramp.elements[2].color = (*lin_from_unit(p["c1"]), 1.0)
        L.new(nz.outputs["Fac"], ramp.inputs["Fac"])
        L.new(ramp.outputs["Color"], b.inputs["Base Color"])
    elif p["kind"] == "felt":
        nz = N.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = p["scale"]
        nz.inputs["Detail"].default_value = 4.0
        L.new(mp.outputs["Vector"], nz.inputs["Vector"])
        bump = N.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.15
        L.new(nz.outputs["Fac"], bump.inputs["Height"])
        L.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


_obj_mats = {}


def object_material(o):
    key = (o["color"], o["material"])
    if key not in _obj_mats:
        c = lin3(o["color_srgb"])
        if o["material"] == "rubber":
            m, _ = principled(f"obj_{key[0]}_{key[1]}", c, 0.65)
        else:
            m, _ = principled(f"obj_{key[0]}_{key[1]}", c, 0.22, metal=1.0)
        _obj_mats[key] = m
    return _obj_mats[key]


def set_active(ob):
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob


def smooth(ob, angle_deg):
    set_active(ob)
    try:
        bpy.ops.object.shade_smooth_by_angle(angle=math.radians(angle_deg))
    except Exception:
        bpy.ops.object.shade_smooth()


def add_box(name, sx, sy, sz, loc, bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    ob = bpy.context.object
    ob.name = name
    ob.scale = (sx, sy, sz)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel > 0:
        md = ob.modifiers.new("bevel", "BEVEL")
        md.width = bevel
        md.segments = 2
        md.limit_method = "ANGLE"
    return ob


def add_cyl(name, r, depth, loc, vertices=48):
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=r, depth=depth, location=loc)
    ob = bpy.context.object
    ob.name = name
    return ob


def add_object(o):
    sh, s, h = o["shape"], o["size"], o["height"]
    x, y = o["pos"]
    if sh == "cube":
        ob = add_box(f"obj_{o['pass_index']}", s, s, h, (x, y, h / 2), bevel=o["bevel"])
    elif sh == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=s / 2, location=(x, y, s / 2))
        ob = bpy.context.object
        smooth(ob, 180)
    elif sh == "cylinder":
        ob = add_cyl(f"obj_{o['pass_index']}", s / 2, h, (x, y, h / 2))
        smooth(ob, 35)
    elif sh == "cone":
        bpy.ops.mesh.primitive_cone_add(vertices=48, radius1=s / 2, radius2=s / 4, depth=h, location=(x, y, h / 2))
        ob = bpy.context.object
        smooth(ob, 35)
    elif sh == "hexprism":
        ob = add_cyl(f"obj_{o['pass_index']}", s / 2, h, (x, y, h / 2), vertices=6)
        smooth(ob, 35)
    elif sh == "triprism":  # out-of-distribution shapes (make_ood.py)
        ob = add_cyl(f"obj_{o['pass_index']}", s / 2, h, (x, y, h / 2), vertices=3)
        smooth(ob, 35)
    elif sh == "pyramid":  # 4-vertex cone turned 45 deg below: square base of side s
        bpy.ops.mesh.primitive_cone_add(vertices=4, radius1=s / math.sqrt(2), radius2=0.0, depth=h, location=(x, y, h / 2))
        ob = bpy.context.object
        smooth(ob, 35)
    elif sh == "egg":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=s / 2, location=(x, y, h / 2))
        ob = bpy.context.object
        ob.scale = (1.0, 1.0, h / s)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        smooth(ob, 180)
    elif sh == "torus":  # lying flat, outer diameter s, tube radius h / 2
        bpy.ops.mesh.primitive_torus_add(major_radius=s / 2 - h / 2, minor_radius=h / 2, major_segments=48,
                                         minor_segments=24, location=(x, y, h / 2))
        ob = bpy.context.object
        smooth(ob, 180)
    else:
        raise ValueError(sh)
    if o["bevel"] > 0 and sh != "cube":
        md = ob.modifiers.new("bevel", "BEVEL")
        md.width = o["bevel"]
        md.segments = 2
        md.limit_method = "ANGLE"
    ob.name = f"obj_{o['pass_index']}"
    ob.rotation_euler = (0.0, 0.0, math.radians(o["yaw"] + (45.0 if sh == "pyramid" else 0.0)))
    ob.data.materials.append(object_material(o))
    ob.pass_index = o["pass_index"]
    return ob


def build_gripper(spec):
    """Gripper in the TCP frame (origin between the finger pads), all sizes from spec["gripper"] (already scaled)."""
    g = spec["gripper"]
    root = bpy.data.objects.new("gripper_root", None)
    bpy.context.scene.collection.objects.link(root)
    alu, _ = principled("grip_alu", (0.55, 0.56, 0.58), 0.32, metal=1.0)
    dark, _ = principled("grip_dark", (0.025, 0.025, 0.028), 0.45)
    link, _ = principled("grip_link", (0.42, 0.43, 0.45), 0.55)   # matte painted arm link (chrome mirrored the scene)
    tip, ftop, gs = g["finger_tip"], g["finger_top"], g["scale"]
    palm = add_box("grip_palm", g["palm_w"], g["palm_d"], g["palm_h"], (0, 0, ftop + g["palm_h"] / 2),
                   bevel=0.004 * gs)
    palm.data.materials.append(alu)
    palm.pass_index = 250
    z_wr = ftop + g["palm_h"]
    wrist = add_cyl("grip_wrist", g["wrist_r"], g["wrist_h"], (0, 0, z_wr + g["wrist_h"] / 2))
    smooth(wrist, 35)
    wrist.data.materials.append(dark)
    wrist.pass_index = 250
    base = Vector((0.0, 0.0, z_wr + g["wrist_h"]))
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=g["wrist_r"], location=base)
    joint = bpy.context.object
    joint.name = "grip_joint"
    smooth(joint, 180)
    joint.data.materials.append(dark)
    joint.pass_index = 250
    th, ph = math.radians(g["arm_tilt"]), math.radians(g["arm_yaw"])
    d = Vector((math.sin(ph) * math.sin(th), math.cos(ph) * math.sin(th), math.cos(th)))
    arm_len = 3.0
    arm = add_cyl("grip_arm", g["rod_r"], arm_len, base + d * (arm_len / 2))
    arm.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    smooth(arm, 35)
    arm.data.materials.append(link)
    arm.pass_index = 252
    fl = add_box("grip_finger_l", g["finger_t"], g["finger_d"], ftop + tip, (0, 0, (ftop - tip) / 2), bevel=0.0015 * gs)
    fr = add_box("grip_finger_r", g["finger_t"], g["finger_d"], ftop + tip, (0, 0, (ftop - tip) / 2), bevel=0.0015 * gs)
    for f in (fl, fr):
        f.data.materials.append(dark)
        f.pass_index = 251
    for p in (palm, wrist, joint, arm, fl, fr):
        p.parent = root
    return root, fl, fr


# ----------------------------------------------------------------------------------------------------------------
def build_scene(spec):
    sc = bpy.context.scene
    # table (top at z = 0)
    t = spec["table"]
    cx, cy = 0.5 * (t["x0"] + t["x1"]), 0.5 * (t["y0"] + t["y1"])
    table = add_box("table", t["x1"] - t["x0"], t["y1"] - t["y0"], t["thickness"], (cx, cy, -t["thickness"] / 2),
                    bevel=0.004)
    table.data.materials.append(table_material(t))
    table.pass_index = 240
    # wall + floor
    w = spec["wall"]
    wall = add_box("wall", 12.0, 0.05, 6.0, (0.0, w["y"] + 0.025, 1.5))
    wall.data.materials.append(principled("wall", lin_from_unit(w["color"]), w["rough"])[0])
    wall.pass_index = 241
    fl = spec["floor"]
    floor = add_box("floor", 12.0, 12.0, 0.02, (0.0, 0.0, fl["z"] - 0.01))
    floor.data.materials.append(principled("floor", lin_from_unit(fl["color"]), fl["rough"])[0])
    floor.pass_index = 242
    # objects
    objs = {o["pass_index"]: add_object(o) for o in spec["objects"]}
    # lights
    lt = spec["light"]
    sun = bpy.data.lights.new("sun", type="SUN")
    sun.energy = lt["sun_strength"]
    sun.angle = math.radians(lt["sun_angle"])
    sun.color = tuple(lt["sun_color"])
    sun_ob = bpy.data.objects.new("sun", sun)
    sc.collection.objects.link(sun_ob)
    e, a = math.radians(lt["sun_elev"]), math.radians(lt["sun_az"])
    to_sun = Vector((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)))
    sun_ob.rotation_euler = to_sun.to_track_quat("Z", "Y").to_euler()
    fill = bpy.data.lights.new("fill", type="AREA")
    fill.energy = lt["fill_strength"]
    fill.size = 2.0
    fill_ob = bpy.data.objects.new("fill", fill)
    sc.collection.objects.link(fill_ob)
    fill_ob.location = (0.0, -0.6, 2.2)
    fill_ob.rotation_euler = Vector((0.0, -0.6, 2.2)).to_track_quat("Z", "Y").to_euler()
    world = bpy.data.worlds.new("world")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*lin_from_unit(lt["world_color"]), 1.0)
    bg.inputs["Strength"].default_value = lt["world_strength"]
    # camera
    cam_d = bpy.data.cameras.new("cam")
    cam_d.sensor_fit = "VERTICAL"
    cam_d.sensor_height = 24.0
    cam_d.lens = 12.0 / math.tan(math.radians(spec["camera"]["vfov_deg"]) / 2)
    cam_d.clip_start, cam_d.clip_end = 0.01, 50.0
    cam = bpy.data.objects.new("cam", cam_d)
    sc.collection.objects.link(cam)
    cam.matrix_world = Matrix(spec["camera"]["blender_matrix_world"])
    sc.camera = cam
    return objs


def bake_modifiers():
    """Apply all modifiers so mesh data is static -> Cycles keeps the per-mesh BVH across frames."""
    for ob in list(bpy.context.scene.objects):
        if ob.type == "MESH" and ob.modifiers:
            set_active(ob)
            for md in list(ob.modifiers):
                bpy.ops.object.modifier_apply(modifier=md.name)


def animate(spec, objs, root, fl, fr):
    tr = spec["traj"]
    tgt = objs[spec["target"]["pass_index"]]
    z0 = tgt.location.z
    ft = spec["gripper"]["finger_t"]
    for f in range(spec["num_frames"]):
        root.location = tr["tcp"][f]
        root.keyframe_insert("location", frame=f)
        half = tr["gap"][f] / 2 + ft / 2
        fl.location.x, fr.location.x = -half, half
        fl.keyframe_insert("location", index=0, frame=f)
        fr.keyframe_insert("location", index=0, frame=f)
        tgt.location.z = z0 + tr["target_dz"][f]
        tgt.keyframe_insert("location", index=2, frame=f)


def setup_render(spec, out, samples, device, frame_start=0):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    used = []
    if device == "CPU":   # quick tests only
        sc.cycles.device = "CPU"
        used = ["CPU"]
    else:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = device
        try:
            devs = prefs.get_devices_for_type(device)   # only this backend (get_devices() probes all, slow)
        except Exception:
            prefs.get_devices()
            devs = prefs.devices
        for d in devs:
            d.use = d.type == device
            if d.use:
                used.append(d.name)
        sc.cycles.device = "GPU"
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.02
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPTIX" if device == "OPTIX" else "OPENIMAGEDENOISE"
    if device not in ("OPTIX", "CPU"):
        sc.cycles.denoising_use_gpu = True
    sc.cycles.max_bounces = 6
    sc.cycles.diffuse_bounces = 3
    sc.cycles.glossy_bounces = 3
    sc.cycles.transmission_bounces = 2
    sc.cycles.caustics_reflective = False
    sc.cycles.caustics_refractive = False
    sc.cycles.use_animated_seed = False
    sc.cycles.use_light_tree = False   # 2 lights + world; the tree rebuild cost ~1 s per frame
    sc.render.use_persistent_data = True
    try:
        sc.cycles.debug_bvh_type = "DYNAMIC_BVH"
    except Exception as ex:  # noqa
        print("WARN debug_bvh_type", ex)
    sc.render.resolution_x, sc.render.resolution_y = spec["width"], spec["height"]
    sc.render.resolution_percentage = 100
    sc.render.fps = spec["fps"]
    sc.frame_start, sc.frame_end = frame_start, spec["num_frames"] - 1
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "8"
    sc.render.image_settings.compression = 15
    sc.render.filepath = os.path.join(out, "rgb_")
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.exposure = spec["exposure"]
    # object index pass -> EXR via compositor
    vl = sc.view_layers[0]
    vl.use_pass_object_index = True
    sc.use_nodes = True
    nt = sc.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    rl = nt.nodes.new("CompositorNodeRLayers")
    comp = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(rl.outputs["Image"], comp.inputs["Image"])
    fo = nt.nodes.new("CompositorNodeOutputFile")
    fo.base_path = out
    fo.format.file_format = "OPEN_EXR"
    fo.format.color_depth = "32"
    fo.format.color_mode = "BW"
    fo.format.exr_codec = "ZIP"
    fo.file_slots[0].path = "idx_"
    nt.links.new(rl.outputs["IndexOB"], fo.inputs[0])
    return used


def exr_to_uint8(out, frames):
    import numpy as np
    arrs = []
    for f in frames:
        im = bpy.data.images.load(os.path.join(out, f"idx_{f:04d}.exr"))
        w, h = im.size
        a = np.empty(w * h * im.channels, np.float32)
        im.pixels.foreach_get(a)
        a = a.reshape(h, w, im.channels)[::-1, :, 0]
        dev = float(np.abs(a - np.round(a)).max())
        if dev > 1e-3:
            raise RuntimeError(f"index pass not integer at frame {f}: {dev}")
        arrs.append(np.round(a).astype(np.uint8))
        bpy.data.images.remove(im)
    return np.stack(arrs)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--frames", default="", help="comma list for a quick test, default = all")
    ap.add_argument("--device", default="CUDA")
    ap.add_argument("--frame-start", type=int, default=0)
    args = ap.parse_args(argv)
    spec = json.load(open(args.spec))
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    objs = build_scene(spec)
    root, fl, fr = build_gripper(spec)
    bake_modifiers()
    animate(spec, objs, root, fl, fr)
    t_scene = time.time() - t0
    used = setup_render(spec, args.out, args.samples, args.device, args.frame_start)
    t_build = time.time() - t0
    print(f"TIMING scene {t_scene:.1f}s setup_render {t_build - t_scene:.1f}s")
    sc = bpy.context.scene
    if args.frames:
        for f in [int(x) for x in args.frames.split(",")]:
            sc.frame_set(f)
            sc.render.filepath = os.path.join(args.out, f"rgb_{f:04d}")
            bpy.ops.render.render(write_still=True)
    else:
        bpy.ops.render.render(animation=True)
    t_render = time.time() - t0 - t_build
    frames = ([int(x) for x in args.frames.split(",")] if args.frames
              else list(range(args.frame_start, spec["num_frames"])))
    idx = exr_to_uint8(args.out, frames)
    import numpy as np
    np.savez_compressed(os.path.join(args.out, "idx.npz"), idx=idx, frames=np.array(frames))
    for f in frames:
        os.remove(os.path.join(args.out, f"idx_{f:04d}.exr"))
    info = dict(vid=spec["vid"], devices=used, build_s=round(t_build, 2), render_s=round(t_render, 1),
                samples=args.samples, frames=args.frames or f"{args.frame_start}-{spec['num_frames'] - 1}",
                blender=bpy.app.version_string)
    json.dump(info, open(os.path.join(args.out, "render_info.json"), "w"), indent=1)
    print("RENDER_INFO", json.dumps(info))


if __name__ == "__main__":
    main()
