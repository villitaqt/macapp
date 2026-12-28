"""Procedurally builds a Mazda MX-5 (ND, 2016+) roadster in Blender.

Usage:
    blender --background --python build_mx5.py -- [--out DIR] [--render] [--samples N]
        [--resolution W H] [--gpu METAL|CUDA|OPTIX|HIP|ONEAPI]

Writes DIR/mx5.blend and DIR/mx5.glb, and with --render also
DIR/renders/mx5_{front,rear,side,top}.png. DIR defaults to this script's folder.

Units are metres; +X points forward, +Y to the car's left, +Z up.
"""

import argparse
import math
import os
import sys

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

WHEELBASE = 2.310
FRONT_AXLE = WHEELBASE / 2
REAR_AXLE = -WHEELBASE / 2
TRACK_HALF = 0.75
WHEEL_Z = 0.308


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    p.add_argument("--render", action="store_true")
    p.add_argument("--samples", type=int, default=96)
    p.add_argument("--resolution", type=int, nargs=2, default=(1600, 900))
    p.add_argument("--gpu", choices=("METAL", "CUDA", "OPTIX", "HIP", "ONEAPI"),
                   help="render Cycles on this GPU backend instead of the CPU")
    return p.parse_args(argv)


# ---------------------------------------------------------------- helpers

def activate(*objs):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]


def apply_transform(obj):
    activate(obj)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)


def apply_modifiers(obj):
    activate(obj)
    for m in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)


def smooth(obj, angle=None):
    activate(obj)
    if angle is None:
        bpy.ops.object.shade_smooth()
    else:
        bpy.ops.object.shade_smooth_by_angle(angle=math.radians(angle))


def set_mat(obj, mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def new_mesh_obj(name, verts, faces, mat=None):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    if mat:
        set_mat(obj, mat)
    return obj


def cube(name, loc, dims, mat=None, rot=(0, 0, 0), bevel=0.0, segments=3, taper=1.0):
    """Box; `taper` scales the top face's width (Y) for trapezoid shapes."""
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    o.scale = dims
    apply_transform(o)
    if taper != 1.0:
        for v in o.data.vertices:
            if v.co.z > 0:
                v.co.y *= taper
    if bevel:
        m = o.modifiers.new("Bevel", "BEVEL")
        m.width = bevel
        m.segments = segments
        apply_modifiers(o)
    if mat:
        set_mat(o, mat)
    return o


def cylinder(name, loc, radius, depth, mat=None, rot=(0, 0, 0), verts=48, fill="NGON"):
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=verts, radius=radius, depth=depth, location=loc, rotation=rot,
        end_fill_type=fill)
    o = bpy.context.active_object
    o.name = name
    if mat:
        set_mat(o, mat)
    return o


def sphere(name, loc, scale, mat=None, rot=(0, 0, 0), segments=48, rings=24):
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=segments, ring_count=rings, radius=1, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    o.scale = scale
    apply_transform(o)
    smooth(o)
    if mat:
        set_mat(o, mat)
    return o


def torus(name, loc, major, minor, mat=None, rot=(0, 0, 0), major_seg=64, minor_seg=16):
    bpy.ops.mesh.primitive_torus_add(
        major_radius=major, minor_radius=minor, major_segments=major_seg,
        minor_segments=minor_seg, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    smooth(o)
    if mat:
        set_mat(o, mat)
    return o


def tube(name, points, radius, mat, cyclic=False):
    cd = bpy.data.curves.new(name, "CURVE")
    cd.dimensions = "3D"
    cd.bevel_depth = radius
    cd.bevel_resolution = 4
    cd.use_fill_caps = True
    sp = cd.splines.new("POLY")
    sp.points.add(len(points) - 1)
    for p, co in zip(sp.points, points):
        p.co = (*co, 1.0)
    sp.use_cyclic_u = cyclic
    o = bpy.data.objects.new(name, cd)
    bpy.context.collection.objects.link(o)
    activate(o)
    bpy.ops.object.convert(target="MESH")
    o = bpy.context.active_object
    smooth(o)
    set_mat(o, mat)
    return o


def join(name, objs):
    activate(*objs)
    bpy.ops.object.join()
    o = bpy.context.active_object
    o.name = name
    o.data.name = name
    return o


# ---------------------------------------------------------------- materials

def material(name, color, metallic=0.0, roughness=0.5, coat=0.0, coat_roughness=0.03,
             transmission=0.0, ior=1.45, emission=None, emission_strength=0.0):
    m = bpy.data.materials.new(name)
    if bpy.app.version < (5, 0, 0):
        m.use_nodes = True
    bsdf = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    values = {
        "Base Color": (*color, 1.0),
        "Metallic": metallic,
        "Roughness": roughness,
        "Coat Weight": coat,
        "Coat Roughness": coat_roughness,
        "Transmission Weight": transmission,
        "IOR": ior,
    }
    if emission:
        values["Emission Color"] = (*emission, 1.0)
        values["Emission Strength"] = emission_strength
    for key, value in values.items():
        if key in bsdf.inputs:
            bsdf.inputs[key].default_value = value
    m.diffuse_color = (*color, 1.0)
    return m


def make_materials():
    return {
        # Soul Red Crystal-style multi-layer paint.
        "paint": material("Soul Red Paint", (0.30, 0.004, 0.009), metallic=0.35,
                          roughness=0.3, coat=1.0, coat_roughness=0.02),
        "black_gloss": material("Gloss Black", (0.008, 0.008, 0.009), roughness=0.12,
                                coat=1.0),
        "black_trim": material("Black Trim", (0.015, 0.015, 0.016), roughness=0.55),
        "grille": material("Grille", (0.01, 0.01, 0.011), roughness=0.45),
        "wheelwell": material("Wheel Well", (0.006, 0.006, 0.006), roughness=0.9),
        "interior": material("Interior Leather", (0.02, 0.018, 0.017), roughness=0.6),
        "seat": material("Seat Leather", (0.025, 0.02, 0.018), roughness=0.5),
        "seat_stitch": material("Seat Accent", (0.35, 0.05, 0.03), roughness=0.5),
        "chrome": material("Chrome", (0.9, 0.9, 0.9), metallic=1.0, roughness=0.05),
        "alloy": material("Gunmetal Alloy", (0.32, 0.33, 0.35), metallic=1.0,
                          roughness=0.22),
        "brake": material("Brake Disc", (0.45, 0.45, 0.45), metallic=1.0, roughness=0.4),
        "caliper": material("Caliper", (0.5, 0.02, 0.02), roughness=0.35, coat=0.5),
        "tire": material("Tire Rubber", (0.025, 0.025, 0.025), roughness=0.85),
        "glass": material("Glass", (0.75, 0.8, 0.82), roughness=0.0, transmission=1.0,
                          ior=1.5),
        "headlight": material("Headlight Housing", (0.05, 0.05, 0.055), metallic=0.9,
                              roughness=0.08, coat=1.0),
        "drl": material("LED White", (1, 1, 1), emission=(0.85, 0.92, 1.0),
                        emission_strength=12.0),
        "taillight": material("Tail Lens", (0.25, 0.0, 0.005), roughness=0.05, coat=1.0),
        "tail_led": material("LED Red", (1, 0.02, 0.01), emission=(1.0, 0.02, 0.01),
                             emission_strength=10.0),
        "plate": material("Plate", (0.85, 0.85, 0.82), roughness=0.4),
        "plate_text": material("Plate Text", (0.02, 0.03, 0.12), roughness=0.4),
    }


# ---------------------------------------------------------------- body

# x, z_bottom, half_width, z_shoulder, z_fender_peak, z_centreline
STATIONS = [
    (1.945, 0.33, 0.36, 0.44, 0.46, 0.47),
    (1.920, 0.25, 0.58, 0.49, 0.52, 0.515),
    (1.860, 0.18, 0.72, 0.555, 0.61, 0.565),
    (1.750, 0.15, 0.81, 0.625, 0.72, 0.585),
    (1.550, 0.14, 0.855, 0.695, 0.81, 0.62),
    (1.300, 0.14, 0.868, 0.735, 0.85, 0.665),
    (1.100, 0.14, 0.868, 0.755, 0.855, 0.715),
    (0.850, 0.14, 0.860, 0.775, 0.84, 0.76),
    (0.550, 0.14, 0.850, 0.795, 0.825, 0.815),
    (0.400, 0.14, 0.845, 0.81, 0.825, 0.845),
    (0.000, 0.14, 0.840, 0.82, 0.835, 0.85),
    (-0.400, 0.14, 0.845, 0.84, 0.865, 0.87),
    (-0.750, 0.15, 0.858, 0.87, 0.905, 0.895),
    (-1.155, 0.16, 0.868, 0.885, 0.930, 0.905),
    (-1.500, 0.18, 0.855, 0.89, 0.930, 0.915),
    (-1.720, 0.22, 0.815, 0.885, 0.915, 0.915),
    (-1.870, 0.27, 0.750, 0.865, 0.885, 0.90),
    (-1.950, 0.32, 0.640, 0.83, 0.845, 0.86),
    (-1.985, 0.38, 0.470, 0.76, 0.770, 0.78),
]


def catmull_rom(p0, p1, p2, p3, t):
    return 0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)


def dense_stations(sub=4):
    s = [STATIONS[0]] + STATIONS + [STATIONS[-1]]
    out = []
    for i in range(1, len(s) - 2):
        for k in range(sub):
            t = k / sub
            out.append(tuple(catmull_rom(s[i - 1][j], s[i][j], s[i + 1][j], s[i + 2][j], t)
                             for j in range(6)))
    out.append(STATIONS[-1])
    return out


def closed_catmull(points, sub=8):
    n = len(points)
    out = []
    for i in range(n):
        p0, p1, p2, p3 = (Vector(points[(i + k) % n]) for k in (-1, 0, 1, 2))
        for k in range(sub):
            out.append(tuple(catmull_rom(p0, p1, p2, p3, k / sub)))
    return out


def section(x, zb, w, zs, zf, zc):
    h = zs - zb
    half = [
        (0.55 * w, zb),
        (0.85 * w, zb + 0.01),
        (0.94 * w, zb + 0.07),
        (0.94 * w, zb + 0.30 * h),
        (1.00 * w, zb + 0.66 * h),
        (0.985 * w, zs - 0.05),
        (0.93 * w, zs),
        (0.80 * w, zf),
        (0.64 * w, zf - 0.012),
        (0.38 * w, zc + 0.12 * (zf - zc)),
    ]
    return ([(x, 0.0, zb)] + [(x, y, z) for y, z in half] + [(x, 0.0, zc)]
            + [(x, -y, z) for y, z in reversed(half)])


def end_cap_ring(ring, dx, shrink=0.35):
    c = sum((Vector(p) for p in ring), Vector()) / len(ring)
    return [tuple(c + (Vector(p) - c) * shrink + Vector((dx, 0, 0))) for p in ring]


def seam_cutter(name, outline, z0, z1, mat, thickness=0.004):
    """Thin closed wall that a boolean turns into a panel gap where it meets the skin."""
    pts = closed_catmull(outline)
    n = len(pts)
    verts = [(x, y, z0) for x, y in pts] + [(x, y, z1) for x, y in pts]
    faces = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    o = new_mesh_obj(name, verts, faces, mat)
    sol = o.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = thickness
    sol.offset = 0
    apply_modifiers(o)
    return o


def mirrored(half_outline):
    return half_outline + [(x, -y) for x, y in reversed(half_outline)]


def build_body(M):
    rings = [section(*st) for st in dense_stations()]
    rings = [end_cap_ring(rings[0], 0.02)] + rings + [end_cap_ring(rings[-1], -0.02)]
    n = len(rings[0])
    verts = [v for r in rings for v in r]
    faces = []
    for i in range(len(rings) - 1):
        a, b = i * n, (i + 1) * n
        for j in range(n):
            k = (j + 1) % n
            faces.append((a + j, a + k, b + k, b + j))
    faces.append(tuple(range(n)))
    last = (len(rings) - 1) * n
    faces.append(tuple(last + j for j in range(n)))
    body = new_mesh_obj("Body", verts, faces, M["paint"])
    sub = body.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 2
    sub.render_levels = 2
    apply_modifiers(body)

    cutters = bpy.data.collections.new("BodyCutters")
    bpy.context.scene.collection.children.link(cutters)

    def add_cutter(o):
        for c in o.users_collection:
            c.objects.unlink(o)
        cutters.objects.link(o)

    for ax in (FRONT_AXLE, REAR_AXLE):
        for s in (1, -1):
            add_cutter(cylinder("ArchCut", (ax, s * 0.86, WHEEL_Z), 0.372, 0.52,
                                M["wheelwell"], rot=(math.pi / 2, 0, 0), verts=96))
    add_cutter(cube("CockpitCut", (-0.11, 0, 0.90), (1.02, 1.32, 1.24), M["interior"],
                    bevel=0.14, segments=6))
    add_cutter(cube("GrilleCut", (2.03, 0, 0.335), (0.32, 0.80, 0.20), M["grille"],
                    bevel=0.07, segments=5, taper=1.22))
    for x, tilt in ((0.47, -0.10), (-0.60, 0.06)):
        for s in (1, -1):
            add_cutter(cube("DoorGap", (x, s * 0.82, 0.62), (0.005, 0.40, 0.76),
                            M["black_trim"], rot=(0, tilt, 0)))
    hood = mirrored([(0.43, 0.30), (0.45, 0.57), (1.00, 0.585), (1.52, 0.54),
                     (1.74, 0.42), (1.83, 0.22)])
    add_cutter(seam_cutter("HoodSeam", hood, 0.45, 1.2, M["black_trim"]))
    trunk = mirrored([(-0.80, 0.30), (-0.82, 0.56), (-1.30, 0.62), (-1.72, 0.58),
                      (-1.86, 0.40), (-1.90, 0.18)])
    add_cutter(seam_cutter("TrunkSeam", trunk, 0.70, 1.3, M["black_trim"]))

    mod = body.modifiers.new("Cuts", "BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.solver = "EXACT"
    mod.operand_type = "COLLECTION"
    mod.collection = cutters
    if hasattr(mod, "material_mode"):
        mod.material_mode = "TRANSFER"
    apply_modifiers(body)
    for o in list(cutters.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.collections.remove(cutters)

    # Unpainted lower bumper sections, split along clean edge loops.
    bm = bmesh.new()
    bm.from_mesh(body.data)
    for co, no in (((0, 0, 0.40), (0, 0, 1)), ((-1.75, 0, 0), (1, 0, 0)),
                   ((0, 0, 0.215), (0, 0, 1)), ((1.80, 0, 0), (1, 0, 0))):
        bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:],
                               plane_co=co, plane_no=no)
    mats = body.data.materials
    paint, trim = mats.find(M["paint"].name), mats.find(M["black_trim"].name)
    for f in bm.faces:
        x, _, z = f.calc_center_median()
        if f.material_index == paint and ((x < -1.75 and z < 0.40)
                                          or (x > 1.80 and z < 0.215)):
            f.material_index = trim
    bm.to_mesh(body.data)
    bm.free()
    smooth(body, angle=40)
    return body


# ---------------------------------------------------------------- details

def build_windshield(M):
    bl, tl = Vector((0.47, 0.67, 0.835)), Vector((0.04, 0.585, 1.165))
    nu, nv = 16, 6
    normal = Vector((0.6, 0, 0.8)).normalized()
    grid = []
    for i in range(nv + 1):
        v = i / nv
        for j in range(nu + 1):
            u = j / nu * 2 - 1
            p = bl.lerp(tl, v)
            p = Vector((p.x, u * p.y, p.z)) + normal * 0.045 * (1 - u * u)
            grid.append(tuple(p))
    faces = [(i * (nu + 1) + j, i * (nu + 1) + j + 1, (i + 1) * (nu + 1) + j + 1,
              (i + 1) * (nu + 1) + j) for i in range(nv) for j in range(nu)]
    glass = new_mesh_obj("Windshield", grid, faces, M["glass"])
    sol = glass.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = 0.006
    apply_modifiers(glass)
    smooth(glass)

    def at(i, j):
        return grid[i * (nu + 1) + j]

    loop = ([at(0, j) for j in range(nu + 1)] + [at(i, nu) for i in range(1, nv + 1)]
            + [at(nv, j) for j in range(nu - 1, -1, -1)]
            + [at(i, 0) for i in range(nv - 1, 0, -1)])
    tube("WindshieldFrame", loop, 0.018, M["black_trim"], cyclic=True)


def build_interior(M):
    cube("Dashboard", (0.33, 0, 0.72), (0.22, 1.30, 0.22), M["interior"], bevel=0.06)
    cube("Console", (0.0, 0, 0.42), (0.75, 0.22, 0.20), M["interior"], bevel=0.04)
    cube("Shifter", (0.02, 0, 0.56), (0.03, 0.03, 0.10), M["chrome"], bevel=0.01)
    sphere("ShiftKnob", (0.02, 0, 0.62), (0.03, 0.03, 0.03), M["interior"])
    for s in (1, -1):
        y = s * 0.34
        cushion = cube("SeatCushion", (-0.22, y, 0.36), (0.50, 0.46, 0.13), M["seat"],
                       bevel=0.05)
        back = cube("SeatBack", (-0.50, y, 0.72), (0.12, 0.46, 0.68), M["seat"],
                    rot=(0, -0.28, 0), bevel=0.05)
        bolsters = [cube("Bolster", (-0.50, y + d * 0.22, 0.66), (0.16, 0.06, 0.50),
                         M["seat_stitch"], rot=(0, -0.28, 0), bevel=0.025) for d in (1, -1)]
        seat = join("Seat", [cushion, back, *bolsters])
        smooth(seat, angle=50)
        hoop = [(-0.66, y + 0.2 * math.cos(a), 0.86 + 0.26 * math.sin(a))
                for a in (math.pi * k / 24 for k in range(25))]
        tube("RollHoop", hoop, 0.022, M["black_trim"])
    # Left-hand drive steering wheel.
    wheel_loc = Vector((0.12, 0.34, 0.80))
    rot = (0, math.radians(-62), 0)
    torus("SteeringWheel", wheel_loc, 0.18, 0.018, M["interior"], rot=rot)
    cylinder("SteeringHub", wheel_loc, 0.055, 0.05, M["interior"], rot=rot, verts=32)
    for a in (math.pi / 2, math.pi * 7 / 6, math.pi * 11 / 6):
        o = cube("SteeringSpoke", (0, 0, 0), (0.16, 0.035, 0.012), M["chrome"])
        o.data.transform(Matrix.Rotation(a, 4, "Z") @ Matrix.Translation((0.08, 0, 0)))
        o.location = wheel_loc
        o.rotation_euler = rot


def build_wheel(M):
    parts = []
    # 205/45 R17 tyre on a 17" rim.
    tire = torus("Tire", (0, 0, 0), 0.25, 0.06, M["tire"], major_seg=96, minor_seg=24)
    tire.scale = (1, 1, 1.7)
    apply_transform(tire)
    parts.append(tire)
    parts.append(cylinder("Barrel", (0, 0, 0), 0.214, 0.17, M["alloy"], verts=64,
                          fill="NOTHING"))
    parts.append(torus("Lip", (0, 0, 0.082), 0.214, 0.011, M["alloy"]))
    parts.append(cylinder("BackPlate", (0, 0, -0.065), 0.21, 0.01, M["wheelwell"],
                          verts=64))
    parts.append(cylinder("Disc", (0, 0, -0.03), 0.16, 0.022, M["brake"], verts=64))
    a = math.radians(160)
    parts.append(cube("Caliper", (0.145 * math.cos(a), 0.145 * math.sin(a), -0.02),
                      (0.055, 0.13, 0.05), M["caliper"], rot=(0, 0, a), bevel=0.012))
    parts.append(cylinder("Hub", (0, 0, 0.055), 0.06, 0.035, M["alloy"], verts=40))
    parts.append(cylinder("CenterCap", (0, 0, 0.074), 0.036, 0.008, M["black_gloss"],
                          verts=40))
    for i in range(5):
        base = math.radians(72 * i)
        for d in (-0.13, 0.13):
            ang = base + d
            r = 0.13
            parts.append(cube("Spoke", (r * math.cos(ang), r * math.sin(ang), 0.06),
                              (0.16, 0.026, 0.022), M["alloy"], rot=(0, 0, ang),
                              bevel=0.006, segments=2))
        lug = base + math.radians(36)
        parts.append(cylinder("Lug", (0.045 * math.cos(lug), 0.045 * math.sin(lug), 0.075),
                              0.008, 0.01, M["chrome"], verts=6))
    wheel = join("Wheel", parts)
    smooth(wheel, angle=35)
    return wheel


def place_wheels(M):
    wheel = build_wheel(M)
    steer = math.radians(10)
    for name, ax, s in (("FL", FRONT_AXLE, 1), ("FR", FRONT_AXLE, -1),
                        ("RL", REAR_AXLE, 1), ("RR", REAR_AXLE, -1)):
        o = wheel.copy()
        o.name = f"Wheel_{name}"
        bpy.context.collection.objects.link(o)
        o.location = (ax, s * TRACK_HALF, WHEEL_Z)
        o.rotation_mode = "ZXY"
        o.rotation_euler = (-s * math.pi / 2, 0, steer if ax > 0 else 0)
    bpy.data.objects.remove(wheel, do_unlink=True)


def build_lights(M):
    for s in (1, -1):
        rot = Euler((0, math.radians(20), -s * math.radians(28)))
        fwd = Vector((1, 0, 0))
        fwd.rotate(rot)
        out = Vector((0, s, 0))
        out.rotate(rot)
        centre = Vector((1.69, s * 0.58, 0.695))
        sphere("Headlight", centre, (0.24, 0.085, 0.05), M["headlight"], rot=rot)
        sphere("Projector", centre + fwd * 0.08 + Vector((0, 0, 0.03)),
               (0.034, 0.034, 0.028), M["chrome"])
        sphere("DRL", centre + out * 0.045 + Vector((0, 0, 0.022)),
               (0.15, 0.010, 0.010), M["drl"], rot=rot)

        lens = cylinder("TailLens", (-1.94, s * 0.56, 0.79), 0.07, 0.09, M["taillight"],
                        rot=(0, math.pi / 2, 0), verts=48)
        ring = torus("TailRing", (-1.987, s * 0.56, 0.79), 0.055, 0.009, M["tail_led"],
                     rot=(0, math.pi / 2, 0))
        for o in (lens, ring):
            o.scale = (1, 1.3, 1)
            apply_transform(o)
        sphere("TailCore", (-1.985, s * 0.56, 0.79), (0.01, 0.035, 0.026), M["tail_led"])

        sphere("Mirror", (0.39, s * 0.88, 0.905), (0.05, 0.09, 0.048), M["paint"])
        sphere("MirrorGlass", (0.355, s * 0.885, 0.905), (0.02, 0.078, 0.038), M["chrome"])
        sphere("MirrorArm", (0.42, s * 0.80, 0.845), (0.05, 0.065, 0.03), M["paint"],
               rot=(s * math.radians(-35), 0, 0))

        cylinder("Exhaust", (-1.965, s * 0.40, 0.30), 0.042, 0.10, M["chrome"],
                 rot=(0, math.pi / 2, 0), verts=40)
        cylinder("ExhaustInner", (-1.97, s * 0.40, 0.30), 0.033, 0.105, M["wheelwell"],
                 rot=(0, math.pi / 2, 0), verts=40)


    cube("Plate", (-2.005, 0, 0.56), (0.012, 0.305, 0.152), M["plate"], bevel=0.004)
    bpy.ops.object.text_add(location=(-2.013, 0, 0.56),
                            rotation=(math.pi / 2, 0, -math.pi / 2))
    t = bpy.context.active_object
    t.name = "PlateText"
    t.data.body = "MX-5"
    t.data.size = 0.09
    t.data.extrude = 0.002
    t.data.align_x = "CENTER"
    t.data.align_y = "CENTER"
    bpy.ops.object.convert(target="MESH")
    set_mat(bpy.context.active_object, M["plate_text"])

    torus("Badge", (1.945, 0, 0.465), 0.045, 0.006, M["chrome"], rot=(0, math.pi / 2, 0))
    cube("BadgeWing", (1.95, 0, 0.465), (0.006, 0.07, 0.012), M["chrome"])


# ---------------------------------------------------------------- scene

def build_studio(args):
    scene = bpy.context.scene
    world = bpy.data.worlds.new("Studio")
    scene.world = world
    if bpy.app.version < (5, 0, 0):
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.5, 0.55, 0.6, 1)
    bg.inputs["Strength"].default_value = 0.35

    bpy.ops.mesh.primitive_plane_add(size=400, location=(0, 0, 0))
    ground = bpy.context.active_object
    ground.name = "Ground"
    set_mat(ground, material("Studio Floor", (0.12, 0.12, 0.125), roughness=0.4))

    for name, loc, energy, size in (("Key", (-3.0, 1.0, 5.5), 1100, 6.0),
                                    ("Fill", (-4.0, -5.0, 3.0), 400, 4.0),
                                    ("Rim", (-6.0, 3.0, 2.5), 700, 3.0),
                                    ("Front", (7.0, -2.0, 2.0), 350, 3.0)):
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy = energy
        ld.size = size
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = loc
        direction = Vector((0, 0, 0.5)) - Vector(loc)
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    target = bpy.data.objects.new("CameraTarget", None)
    scene.collection.objects.link(target)
    target.location = (0, 0, 0.55)
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 55
    cam = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam)
    track = cam.constraints.new("TRACK_TO")
    track.target = target
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    scene.camera = cam
    cam.location = (6.2, 4.6, 1.7)

    scene.render.engine = "CYCLES"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = args.resolution
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    for look in ("AgX - Punchy", "Punchy"):
        try:
            scene.view_settings.look = look
            break
        except TypeError:
            pass
    if args.gpu:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = args.gpu
        prefs.get_devices()
        for d in prefs.devices:
            d.use = True
        scene.cycles.device = "GPU"
    return cam


VIEWS = {
    "front": ((6.0, 4.3, 1.35), 50),
    "rear": ((-6.0, -4.8, 1.9), 55),
    "side": ((0.0, 9.0, 0.9), 50),
    "top": ((3.0, 2.2, 9.0), 40),
}


def render_views(cam, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    scene = bpy.context.scene
    for name, (loc, lens) in VIEWS.items():
        cam.location = loc
        cam.data.lens = lens
        scene.render.filepath = os.path.join(out_dir, f"mx5_{name}.png")
        bpy.ops.render.render(write_still=True)
        print(f"rendered {scene.render.filepath}", flush=True)
    cam.location, cam.data.lens = VIEWS["front"]


def main():
    args = parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    car = bpy.data.collections.new("MX5")
    bpy.context.scene.collection.children.link(car)
    bpy.context.view_layer.active_layer_collection = \
        bpy.context.view_layer.layer_collection.children["MX5"]

    M = make_materials()
    build_body(M)
    build_windshield(M)
    build_interior(M)
    place_wheels(M)
    build_lights(M)

    bpy.context.view_layer.active_layer_collection = bpy.context.view_layer.layer_collection
    cam = build_studio(args)

    os.makedirs(args.out, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(args.out, "mx5.blend"))
    activate(*car.objects)
    bpy.ops.export_scene.gltf(filepath=os.path.join(args.out, "mx5.glb"),
                              export_format="GLB", use_selection=True)
    if args.render:
        render_views(cam, os.path.join(args.out, "renders"))


if __name__ == "__main__":
    main()
