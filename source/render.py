"""blender -b WeedPlants_All.blend -P render.py -- sheet <tier> <out.png> [W H samples]
                                           -- close <name> <out.png> [W H samples] [fov_mm] [zlook]"""
import bpy, sys, math
from mathutils import Vector as V

a = sys.argv[sys.argv.index("--") + 1:]
mode, target, out = a[0], a[1], a[2]
W = int(a[3]) if len(a) > 3 else 2400
H = int(a[4]) if len(a) > 4 else 700
SAMPLES = int(a[5]) if len(a) > 5 else 48
mm = float(a[6]) if len(a) > 6 else 50
zl = float(a[7]) if len(a) > 7 else 0.55

sc = bpy.context.scene
objs = [o for o in bpy.data.objects if o.name.startswith("Weed_")]
for o in objs:
    o.hide_render = True
if mode == "sheet":
    sel = [o for o in objs if o.name.startswith(f"Weed_T{target}_")]
elif mode == "stage":
    sel = sorted([o for o in objs if o.name.endswith(f"_S{target}")], key=lambda o: o.name)
    for i, o in enumerate(sel):
        o.location = (i * 1.0, 0, 0)
else:
    sel = [o for o in objs if o.name == target]
for o in sel:
    o.hide_render = False
cx = sum(o.location.x for o in sel) / len(sel)
cy = sel[0].location.y

# ground + backdrop
bpy.ops.mesh.primitive_plane_add(size=60, location=(cx, cy, 0))
g = bpy.context.object
gm = bpy.data.materials.new("floor")
gm.use_nodes = True
gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.03, 0.028, 0.026, 1)
gm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.6
g.data.materials.append(gm)
bpy.ops.mesh.primitive_plane_add(size=60, location=(cx, cy + 12, 0), rotation=(math.pi / 2, 0, 0))
bk = bpy.context.object
bm = bpy.data.materials.new("wall")
bm.use_nodes = True
bm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.05, 0.065, 0.06, 1)
bm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.9
bk.data.materials.append(bm)

# world
w = bpy.data.worlds.new("w")
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.04, 0.05, 0.06, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = 0.4
sc.world = w

def light(kind, loc, energy, color, size, target_pt):
    ld = bpy.data.lights.new(kind, "AREA")
    ld.energy = energy
    ld.color = color
    ld.size = size
    ob = bpy.data.objects.new(kind, ld)
    sc.collection.objects.link(ob)
    ob.location = loc
    d = V(target_pt) - V(loc)
    ob.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    return ob

span = (max(o.location.x for o in sel) - min(o.location.x for o in sel)) if len(sel) > 1 else 0
light("key", (cx - 2.5 - span * .2, cy - 3.0, 4.5), 700 + 200 * span, (1.0, 0.86, 0.68), 4.0 + span * .5, (cx, cy, 0.5))
light("rim", (cx + 2.5, cy + 2.8, 3.0), 500 + 150 * span, (0.55, 0.75, 1.0), 3.0 + span * .4, (cx, cy, 0.6))
light("fill", (cx + 3, cy - 4, 1.2), 130 + 50 * span, (0.9, 0.95, 1.0), 4.0, (cx, cy, 0.5))

cam = bpy.data.cameras.new("cam")
cam.lens = mm
cam.sensor_width = 36
co = bpy.data.objects.new("cam", cam)
sc.collection.objects.link(co)
sc.camera = co
if mode in ("sheet", "stage"):
    dist = (span + 1.2) / 2 / math.tan(math.atan(18 / mm)) * 1.02
    co.location = (cx, cy - dist, 0.62)
    look = (cx, cy, 0.62)
else:
    o = sel[0]
    dist = 1.9 * (50 / mm)
    co.location = (cx, cy - dist, zl)
    look = (cx, cy, zl)
co.rotation_euler = (V(look) - co.location).to_track_quat('-Z', 'Y').to_euler()
cam.dof.use_dof = False

sc.render.engine = "CYCLES"
sc.cycles.samples = SAMPLES
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 6
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.image_settings.file_format = "PNG"
sc.render.filepath = out
sc.view_settings.view_transform = "AgX"
try:
    sc.view_settings.look = "AgX - Medium High Contrast"
except Exception:
    pass
prefs = bpy.context.preferences.addons["cycles"].preferences
for t in ("OPTIX", "CUDA", "HIP", "ONEAPI"):
    try:
        prefs.compute_device_type = t
        prefs.get_devices()
        devs = [d for d in prefs.devices if d.type == t]
        if devs:
            for d in prefs.devices:
                d.use = d.type == t
            sc.cycles.device = "GPU"
            print("GPU:", t, [d.name for d in devs])
            break
    except Exception:
        pass
bpy.ops.render.render(write_still=True)
print("RENDERED", out)
