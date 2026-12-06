"""Render one HSSD scene with Blender Cycles: a few eye-level stills, one camera walk, a top-down view.

Input : Dataset/HSSD/hssd-scenes/scenes/<id>.glb  (Floorplanner export; top-level groups
        furniture / openings / walls / ceilings; PNG/JPG textures; no lights, no cameras)
Output: <out>/<id>/view_XX.png, traj/XXXX.png, traj.mp4, topdown.png, sheet.jpg, cameras.json

Run (Blender 5.2.1 from `module load blender/5.2.1`):
  blender -b --factory-startup -P render_hssd.py -- --scene 102344115
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

GROUPS = ['furniture', 'openings', 'walls', 'ceilings', 'other']


def get_args():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument('--scene', required=True, help='HSSD scene id, e.g. 102344115')
    p.add_argument('--data', default='/project/sds-rise/ethan/Dataset/HSSD/hssd-scenes/scenes')
    p.add_argument('--out', default='/project/sds-rise/ethan/world_model/dataset/hssd')
    p.add_argument('--width', type=int, default=832)
    p.add_argument('--height', type=int, default=480)
    p.add_argument('--hfov', type=float, default=72.0, help='horizontal FOV (deg)')
    p.add_argument('--eye', type=float, default=1.5, help='camera height above floor (m)')
    p.add_argument('--pitch', type=float, default=-8.0, help='camera pitch (deg, negative = down)')
    p.add_argument('--views', type=int, default=6)
    p.add_argument('--frames', type=int, default=81)
    p.add_argument('--fps', type=int, default=16)
    p.add_argument('--sweep', type=float, default=70.0, help='yaw sweep over the walk (deg)')
    p.add_argument('--samples', type=int, default=128)
    p.add_argument('--video_samples', type=int, default=64)
    p.add_argument('--lamp_power', type=float, default=80.0, help='W per ceiling area light')
    p.add_argument('--lamp_spacing', type=float, default=2.5, help='ceiling light grid (m)')
    p.add_argument('--sky', type=float, default=1.0)
    p.add_argument('--sun', type=float, default=3.0)
    p.add_argument('--exposure', type=float, default=0.0)
    p.add_argument('--device', default='auto', choices=['auto', 'gpu', 'cpu'])
    p.add_argument('--threads', type=int, default=0, help='CPU threads (0 = all)')
    p.add_argument('--skip', default='', help='comma list from: views,traj,topdown')
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args(argv)


# ---------------------------------------------------------------- scene + ray casting

def load_scene(glb):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb)
    group_of = {}
    for o in bpy.data.objects:  # group = child of the root node 'floorplan'
        r = o
        while r.parent is not None and r.parent.parent is not None:
            r = r.parent
        g = r.name.split('.')[0]
        group_of[o.name] = g if g in GROUPS else 'other'
    return group_of


class Ray:
    """One BVH over every mesh triangle in world space; cast() returns (distance, group)."""

    def __init__(self, group_of, exclude=()):
        """exclude: object names left out of the BVH (e.g. objects that will be moved)."""
        dg = bpy.context.evaluated_depsgraph_get()
        verts, tris, gids = [], [], []
        off = 0
        exclude = set(exclude)
        for o in bpy.data.objects:
            if o.type != 'MESH' or o.name in exclude:
                continue
            ev = o.evaluated_get(dg)
            me = ev.to_mesh()
            me.calc_loop_triangles()
            nv, nt = len(me.vertices), len(me.loop_triangles)
            if nv and nt:
                co = np.empty(nv * 3, np.float32)
                me.vertices.foreach_get('co', co)
                M = np.array(o.matrix_world)
                co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
                t = np.empty(nt * 3, np.int32)
                me.loop_triangles.foreach_get('vertices', t)
                verts.append(co)
                tris.append(t.reshape(-1, 3) + off)
                gids.append(np.full(nt, GROUPS.index(group_of[o.name]), np.int8))
                off += nv
            ev.to_mesh_clear()
        V = np.concatenate(verts)
        T = np.concatenate(tris)
        self.gid = np.concatenate(gids)
        self.bvh = BVHTree.FromPolygons(V.tolist(), T.tolist(), all_triangles=True)
        self.lo, self.hi = {}, {}
        tg = self.gid
        for i, g in enumerate(GROUPS):
            vi = np.unique(T[tg == i])
            if len(vi):
                self.lo[g], self.hi[g] = V[vi].min(0), V[vi].max(0)
        self.has_ceiling = 'ceilings' in self.lo
        print(f'[ray] {len(V)} verts, {len(T)} tris, groups {list(self.lo)}')

    def cast(self, origin, direction, dist=50.0):
        loc, _, idx, d = self.bvh.ray_cast(Vector(origin), Vector(direction), dist)
        if loc is None:
            return dist, None
        return d, GROUPS[self.gid[idx]]


# ---------------------------------------------------------------- where can a camera stand

def house_bounds(ray):
    g = 'walls' if 'walls' in ray.lo else next(iter(ray.lo))
    return ray.lo[g], ray.hi[g]


def column(ray, x, y, top, bottom):
    """All surfaces a vertical ray meets going down from `top`: [(z, group), ...]."""
    hits, z = [], top
    while len(hits) < 24:
        d, g = ray.cast((x, y, z), (0, 0, -1), z - bottom)
        if g is None:
            break
        z -= d
        hits.append((z, g))
        z -= 1e-3
    return hits


def analyze(ray, args, clear_eye=0.45, clear_knee=0.3, openness=True):
    """0.2 m grid under the ceilings. Per column, every floor ('walls' group) with at least 1.9 m of
    free space above it (to a ceiling or a door lintel; rugs < 5 cm ignored) is a candidate, so
    multi-level houses, sunken outdoor parts and doorways work. A spot is 'standing' if there is
    clearance at eye and knee height (clear_eye / clear_knee, m). Openness = ray distance per 5 deg of
    yaw at eye height (skipped when openness=False, D is then None). Returns stand as rows (x, y, floor_z)."""
    g = 'ceilings' if ray.has_ceiling else ('walls' if 'walls' in ray.lo else next(iter(ray.lo)))
    lo, hi = ray.lo[g], ray.hi[g]
    top, bottom = max(v[2] for v in ray.hi.values()) + 1.0, min(v[2] for v in ray.lo.values()) - 1.0
    step = 0.2
    dirs16 = [(math.cos(a), math.sin(a), 0.0) for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)]

    def clearance(x, y, z, cap):
        return min(ray.cast((x, y, z), d, cap)[0] for d in dirs16)

    stand, lamp = [], []
    for x in np.arange(lo[0] + step / 2, hi[0], step):
        for y in np.arange(lo[1] + step / 2, hi[1], step):
            hits = column(ray, x, y, top, bottom)
            for k, (zf, gf) in enumerate(hits):  # floor with >= 1.9 m free above (ceiling, or a door lintel)
                if gf != 'walls':
                    continue
                above = [z for z, _ in hits[:k] if z - zf >= 0.05]  # rugs (< 5 cm) don't count
                if not above or min(above) - zf < 1.9:
                    continue
                if clearance(x, y, zf + args.eye, 1.0) >= clear_eye and clearance(x, y, zf + 0.6, 1.0) >= clear_knee:
                    stand.append((x, y, zf))
            for i, (zc, gc) in enumerate(hits):  # ceiling lights only under real ceilings
                if not (gc == 'ceilings' or (not ray.has_ceiling and i == 0)):
                    continue
                below = hits[i + 1:]
                if below and zc - below[0][0] >= 0.95 and clearance(x, y, zc - 0.15, 0.5) >= 0.3:
                    lamp.append((x, y, zc - 0.12))
    stand = np.array(stand).reshape(-1, 3)
    if len(stand) == 0:
        raise SystemExit('[analyze] no standing spot found')
    yaws = np.radians(np.arange(0, 360, 5))
    dyaw = [(math.cos(a), math.sin(a), 0.0) for a in yaws]
    D = np.array([[ray.cast((x, y, zf + args.eye), d, 8.0)[0] for d in dyaw] for x, y, zf in stand]) \
        if openness else None
    floors = sorted({round(float(z), 1) for z in stand[:, 2]})
    print(f'[analyze] floor levels {floors}, standing spots {len(stand)}, lamp spots {len(lamp)}')
    return float(np.median(stand[:, 2])), stand, D, yaws, lamp


def best_yaw(D, yaws, hfov):
    """For every spot: yaw whose FOV window sees the most open space (mean ray distance)."""
    w = int(round(hfov / 5.0)) | 1
    Dp = np.concatenate([D[:, -(w // 2):], D, D[:, :w // 2]], 1)
    win = np.stack([Dp[:, i:i + w].mean(1) for i in range(D.shape[1])], 1)
    k = win.argmax(1)
    return yaws[k], win.max(1), k


def pick_views(stand, score, n):
    """Farthest-point sampling over the more open half of the standing spots."""
    xy = stand[:, :2]
    cand = np.where(score >= np.quantile(score, 0.4))[0]
    chosen = [cand[score[cand].argmax()]]
    dmin = np.linalg.norm(xy[cand] - xy[chosen[0]], axis=1)
    while len(chosen) < min(n, len(cand)):
        j = dmin.argmax()
        chosen.append(cand[j])
        dmin = np.minimum(dmin, np.linalg.norm(xy[cand] - xy[cand[j]], axis=1))
    return chosen


def plan_walk(ray, stand, D, yaws, yaw, score, args):
    """Walk forward along the most open direction while sweeping yaw left->right."""
    best = None
    for i in np.argsort(-score)[:50]:
        x, y, zf = stand[i]
        k = int(np.argmin(np.abs((yaws - yaw[i] + math.pi) % (2 * math.pi) - math.pi)))
        L = float(np.clip(0.5 * D[i, k] - 0.3, 0.0, 2.0))
        dx, dy = math.cos(yaw[i]), math.sin(yaw[i])
        for s in np.arange(0.1, L + 1e-6, 0.1):  # shorten until the whole path keeps clearance
            px, py = x + s * dx, y + s * dy
            if min(ray.cast((px, py, zf + args.eye), (math.cos(a), math.sin(a), 0), 1.0)[0]
                   for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)) < 0.3:
                L = s - 0.1
                break
        if best is None or L > best[3]:
            best = (x, y, yaw[i], L, zf)
        if L >= 1.5:
            break
    x, y, y0, L, zf = best
    mats = []
    for t in np.linspace(0, 1, args.frames):
        s = t * t * (3 - 2 * t)  # smoothstep
        p = (x + L * s * math.cos(y0), y + L * s * math.sin(y0), zf + args.eye)
        mats.append(look(p, y0 + math.radians(args.sweep) * (s - 0.5), math.radians(args.pitch)))
    print(f'[walk] start ({x:.2f},{y:.2f}) yaw {math.degrees(y0):.0f} deg, length {L:.2f} m')
    return mats


# ---------------------------------------------------------------- lights, materials, render

def add_lights(lamp, args):
    sc = bpy.context.scene
    world = bpy.data.worlds.new('sky')
    sc.world = world
    if world.node_tree is None:
        world.use_nodes = True
    bg = next(n for n in world.node_tree.nodes if n.type == 'BACKGROUND')
    bg.inputs['Color'].default_value = (0.75, 0.85, 1.0, 1.0)
    bg.inputs['Strength'].default_value = args.sky
    sun = bpy.data.lights.new('sun', 'SUN')
    sun.energy, sun.angle = args.sun, math.radians(1.0)
    so = bpy.data.objects.new('sun', sun)
    so.rotation_euler = (math.radians(50), 0.0, math.radians(30))
    sc.collection.objects.link(so)
    # ceiling panels on a lattice, each snapped to the nearest valid spot
    lamp = np.array(lamp)
    if len(lamp) == 0:
        return 0
    lo, hi, S = lamp[:, :2].min(0), lamp[:, :2].max(0), args.lamp_spacing
    n = 0
    for gx in np.arange(lo[0] + S / 2, hi[0] + S / 2, S):
        for gy in np.arange(lo[1] + S / 2, hi[1] + S / 2, S):
            d = np.linalg.norm(lamp[:, :2] - (gx, gy), axis=1)
            j = d.argmin()
            if d[j] > S / 2:
                continue
            L = bpy.data.lights.new(f'ceil{n}', 'AREA')
            L.energy, L.size = args.lamp_power, 0.6
            o = bpy.data.objects.new(f'ceil{n}', L)
            o.location = tuple(lamp[j])
            o.visible_camera = False
            sc.collection.objects.link(o)
            n += 1
    return n


def thin_glass():
    """Transmissive materials -> thin glass: Fresnel mix of Transparent and Glossy, no refraction.
    HSSD window panes are thin sheets with inconsistent normals; real refraction traps rays (total
    internal reflection) and the window renders black. Transparent also lets sun/sky shadow rays in."""
    n = 0
    for m in bpy.data.materials:
        nt = m.node_tree
        if nt is None:
            continue
        out = next((x for x in nt.nodes if x.type == 'OUTPUT_MATERIAL' and x.is_active_output), None)
        bsdf = next((x for x in nt.nodes if x.type == 'BSDF_PRINCIPLED'), None)
        if out is None or bsdf is None:
            continue
        tw = bsdf.inputs.get('Transmission Weight')
        if tw is None or (not tw.is_linked and tw.default_value < 0.5):
            continue
        fres = nt.nodes.new('ShaderNodeFresnel')
        fres.inputs['IOR'].default_value = 1.5
        tr = nt.nodes.new('ShaderNodeBsdfTransparent')
        base = bsdf.inputs['Base Color']
        if base.is_linked:
            nt.links.new(base.links[0].from_socket, tr.inputs['Color'])
        else:
            tr.inputs['Color'].default_value = base.default_value
        gl = nt.nodes.new('ShaderNodeBsdfGlossy' if hasattr(bpy.types, 'ShaderNodeBsdfGlossy')
                          else 'ShaderNodeBsdfAnisotropic')
        gl.inputs['Roughness'].default_value = bsdf.inputs['Roughness'].default_value
        mix = nt.nodes.new('ShaderNodeMixShader')
        nt.links.new(fres.outputs[0], mix.inputs[0])
        nt.links.new(tr.outputs[0], mix.inputs[1])
        nt.links.new(gl.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], out.inputs['Surface'])
        n += 1
    return n


def setup_render(args):
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    dev = 'CPU'
    if args.device != 'cpu':
        prefs = bpy.context.preferences.addons['cycles'].preferences
        for backend in ('OPTIX', 'CUDA'):
            try:
                prefs.compute_device_type = backend
                prefs.refresh_devices()
            except Exception:
                continue
            gpus = [d for d in prefs.devices if d.type == backend]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == backend
                sc.cycles.device = 'GPU'
                dev = f'{backend}: ' + ', '.join(d.name for d in gpus)
                break
        if dev == 'CPU' and args.device == 'gpu':
            raise SystemExit('no GPU found')
    if args.threads:
        sc.render.threads_mode, sc.render.threads = 'FIXED', args.threads
    c = sc.cycles
    c.samples = args.samples
    c.use_adaptive_sampling, c.adaptive_threshold = True, 0.01
    c.use_denoising, c.denoiser = True, 'OPENIMAGEDENOISE'
    if hasattr(c, 'denoising_use_gpu'):
        c.denoising_use_gpu = sc.cycles.device == 'GPU'
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces = 8, 4, 4
    c.transmission_bounces, c.transparent_max_bounces = 8, 16
    c.sample_clamp_indirect = 10.0
    c.seed, c.use_animated_seed = args.seed, False  # same noise pattern every frame -> less flicker
    sc.render.use_persistent_data = True  # keep the BVH between frames
    sc.render.resolution_x, sc.render.resolution_y = args.width, args.height
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = 'PNG'
    sc.view_settings.view_transform = 'AgX'
    sc.view_settings.exposure = args.exposure
    return dev


def look(pos, yaw, pitch):
    """c2w for a Blender camera (looks along -Z, +Y up) at pos, world Z-up."""
    f = Vector((math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), math.sin(pitch)))
    r = f.cross(Vector((0, 0, 1))).normalized()
    u = r.cross(f)
    M = Matrix.Identity(4)
    for i in range(3):
        M[i][0], M[i][1], M[i][2], M[i][3] = r[i], u[i], -f[i], pos[i]
    return M


def ffmpeg():
    """Static ffmpeg from the `world` env (system /usr/bin/ffmpeg misses libvmaf on this cluster)."""
    static = '/project/sds-rise/ethan/miniforge3/envs/world/lib/python3.11/site-packages/' \
             'imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2'
    return static if os.path.exists(static) else shutil.which('ffmpeg')


# ---------------------------------------------------------------- main

def main():
    args = get_args()
    out = os.path.join(args.out, args.scene)
    os.makedirs(out, exist_ok=True)
    skip = set(filter(None, args.skip.split(',')))
    T = {}
    t0 = time.time()
    group_of = load_scene(os.path.join(args.data, f'{args.scene}.glb'))
    T['import'] = time.time() - t0

    t0 = time.time()
    ray = Ray(group_of)
    zf, stand, D, yaws, lamp = analyze(ray, args)
    yaw, score, _ = best_yaw(D, yaws, args.hfov)
    T['analyze'] = time.time() - t0

    n_lamp = add_lights(lamp, args)
    n_glass = thin_glass()
    dev = setup_render(args)
    print(f'[setup] {n_lamp} ceiling lights, {n_glass} glass materials, device {dev}')

    sc = bpy.context.scene
    cam = bpy.data.cameras.new('cam')
    cam.sensor_fit, cam.sensor_width = 'HORIZONTAL', 36.0
    cam.lens = 18.0 / math.tan(math.radians(args.hfov) / 2)
    cam.clip_start, cam.clip_end = 0.05, 100.0
    cam_obj = bpy.data.objects.new('cam', cam)
    sc.collection.objects.link(cam_obj)
    sc.camera = cam_obj
    fx = args.width / 2 / math.tan(math.radians(args.hfov) / 2)
    meta = dict(scene=args.scene, width=args.width, height=args.height, fx=fx, fy=fx,
                cx=args.width / 2, cy=args.height / 2, floor_z=zf,
                convention='c2w 4x4, OpenGL camera (x right, y up, looks -z), world z-up, meters',
                device=dev, views=[], traj=None)

    if 'views' not in skip:
        t0 = time.time()
        pitch = math.radians(args.pitch)
        for i, j in enumerate(pick_views(stand, score, args.views)):
            M = look((stand[j][0], stand[j][1], stand[j][2] + args.eye), yaw[j], pitch)
            cam_obj.matrix_world = M
            sc.render.filepath = os.path.join(out, f'view_{i:02d}.png')
            bpy.ops.render.render(write_still=True)
            meta['views'].append(dict(file=f'view_{i:02d}.png', c2w=[list(r) for r in M]))
        T['views'] = time.time() - t0
        n = len(meta['views'])
        cols = min(3, n)
        subprocess.run([ffmpeg(), '-y', '-loglevel', 'error', '-i', os.path.join(out, 'view_%02d.png'),
                        '-vf', f'tile={cols}x{math.ceil(n / cols)}', '-frames:v', '1', '-q:v', '3',
                        os.path.join(out, 'sheet.jpg')], check=False)

    if 'traj' not in skip:
        t0 = time.time()
        mats = plan_walk(ray, stand, D, yaws, yaw, score, args)
        for k, M in enumerate(mats):
            cam_obj.matrix_world = M
            cam_obj.keyframe_insert('location', frame=k)
            cam_obj.keyframe_insert('rotation_euler', frame=k)
        sc.frame_start, sc.frame_end = 0, len(mats) - 1
        sc.cycles.samples = args.video_samples
        os.makedirs(os.path.join(out, 'traj'), exist_ok=True)
        sc.render.filepath = os.path.join(out, 'traj', '####')
        bpy.ops.render.render(animation=True)
        sc.cycles.samples = args.samples
        cam_obj.animation_data_clear()
        T['traj'] = time.time() - t0
        meta['traj'] = dict(fps=args.fps, frames=[dict(file=f'traj/{k:04d}.png', c2w=[list(r) for r in M])
                                                 for k, M in enumerate(mats)])
        subprocess.run([ffmpeg(), '-y', '-loglevel', 'error', '-framerate', str(args.fps),
                        '-i', os.path.join(out, 'traj', '%04d.png'), '-c:v', 'libx264',
                        '-pix_fmt', 'yuv420p', '-crf', '18', os.path.join(out, 'traj.mp4')], check=False)

    if 'topdown' not in skip:  # ceiling hidden, orthographic, square
        t0 = time.time()
        for o in bpy.data.objects:
            if group_of.get(o.name) == 'ceilings':
                o.hide_render = True
        lo, hi = house_bounds(ray)
        cam.type, cam.sensor_fit = 'ORTHO', 'AUTO'
        cam.ortho_scale = float(max(hi[0] - lo[0], hi[1] - lo[1])) * 1.05
        cam_obj.matrix_world = Matrix.Translation(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2] + 5.0))
        sc.render.resolution_x = sc.render.resolution_y = 1024
        sc.render.filepath = os.path.join(out, 'topdown.png')
        bpy.ops.render.render(write_still=True)
        T['topdown'] = time.time() - t0

    meta['timing_s'] = {k: round(v, 1) for k, v in T.items()}
    with open(os.path.join(out, 'cameras.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    print('[done]', out, meta['timing_s'])


if __name__ == '__main__':
    main()
