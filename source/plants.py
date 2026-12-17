"""Builds 4 tiers x 7 growth stages of a potted cannabis plant in Blender.
Run:  blender -b -P plants.py -- [--regen] [--tiers 1,2] [--stages 1,2,3] [--noexport]
"""
import bpy, math, random, os, sys, time
import numpy as np
from mathutils import Vector as V, Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import texgen as tg

ROOT = os.path.dirname(HERE)
TEXD = os.path.join(ROOT, "textures")
MODD = os.path.join(ROOT, "models")
for d in (TEXD, MODD):
    os.makedirs(d, exist_ok=True)

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
REGEN = "--regen" in args
NOEXPORT = "--noexport" in args
def _opt(name, default):
    if name in args:
        return [int(x) for x in args[args.index(name) + 1].split(",")]
    return default
TIER_IDS = _opt("--tiers", [1, 2, 3, 4])
STAGE_IDS = _opt("--stages", [1, 2, 3, 4, 5, 6, 7])

TIERS = {
    1: dict(name="Common", leaf=0.85, hsv=(0.235, 0.62, 0.50), purple=0.0, frost=0.08, bud=0.60, brf=0.30,
            hairs=2, kmax=7, nodebud=0.0, yellow=0.35, bud_hsv=(0.19, 0.55, 0.66), bud_purple=0.0,
            rough=0.55),
    2: dict(name="Select", leaf=1.0, hsv=(0.27, 0.68, 0.40), purple=0.0, frost=0.30, bud=0.85, brf=0.50,
            hairs=3, kmax=9, nodebud=0.4, yellow=0.2, bud_hsv=(0.22, 0.55, 0.62), bud_purple=0.0, rough=0.5),
    3: dict(name="Premium", leaf=1.06, hsv=(0.30, 0.72, 0.30), purple=0.25, frost=0.60, bud=1.10, brf=0.65,
            hairs=4, kmax=9, nodebud=0.8, yellow=0.08, bud_hsv=(0.25, 0.50, 0.55), bud_purple=0.25, rough=0.45),
    4: dict(name="Exotic", leaf=1.12, hsv=(0.345, 0.74, 0.29), purple=0.5, frost=1.0, bud=1.40, brf=0.80,
            hairs=5, kmax=9, nodebud=1.0, yellow=0.0, bud_hsv=(0.27, 0.45, 0.50), bud_purple=0.5, rough=0.42),
}
STAGES = {  # 1 seedling .. 7 harvest
    1: dict(H=0.07, nodes=1, ls=0.20, br=0.00, bud=0.00),
    2: dict(H=0.16, nodes=2, ls=0.40, br=0.00, bud=0.00),
    3: dict(H=0.32, nodes=4, ls=0.62, br=0.35, bud=0.00),
    4: dict(H=0.52, nodes=6, ls=0.82, br=0.65, bud=0.00),
    5: dict(H=0.72, nodes=8, ls=0.95, br=0.90, bud=0.28),
    6: dict(H=0.86, nodes=9, ls=1.00, br=1.00, bud=0.65),
    7: dict(H=0.95, nodes=9, ls=1.00, br=1.00, bud=1.00),
}
LEAF, STEM, BUD, PISTIL, POT, SOIL = range(6)
SOIL_Z = 0.172
Z = V((0, 0, 1))


# ----------------------------------------------------------------------------- mesh container
class MB:
    def __init__(s):
        s.v, s.f, s.uv, s.m = [], [], [], []

    def add(s, verts, faces, uvs, mat):
        o = len(s.v)
        s.v.extend(tuple(p) for p in verts)
        for f in faces:
            s.f.append([i + o for i in f])
            s.uv.append([uvs[i] for i in f])
            s.m.append(mat)


def dir2(yaw):
    return V((-math.sin(yaw), math.cos(yaw), 0))


def tube(mb, pts, radii, sides, mat, vscale=3.0, cap=True, uvbase=(0, 0), uvfix=None):
    n = len(pts)
    tang = [(pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized() for i in range(n)]
    ref = Z if abs(tang[0].z) < 0.9 else V((1, 0, 0))
    nm = tang[0].cross(ref).normalized()
    verts, uvs = [], []
    dist = 0.0
    for i in range(n):
        if i > 0:
            dist += (pts[i] - pts[i - 1]).length
            nm = (nm - tang[i] * nm.dot(tang[i])).normalized()
        bn = tang[i].cross(nm)
        for j in range(sides + 1):
            a = 2 * math.pi * j / sides
            verts.append(pts[i] + (nm * math.cos(a) + bn * math.sin(a)) * radii[i])
            uvs.append(uvfix if uvfix else (j / sides, dist * vscale))
    faces = []
    for i in range(n - 1):
        for j in range(sides):
            a = i * (sides + 1) + j
            faces.append((a, a + 1, a + sides + 2, a + sides + 1))
    if cap:
        verts.append(pts[-1] + tang[-1] * radii[-1] * 0.5)
        uvs.append(uvfix if uvfix else (0.5, dist * vscale))
        t = len(verts) - 1
        last = (n - 1) * (sides + 1)
        for j in range(sides):
            faces.append((last + j + 1, last + j, t))
    mb.add(verts, faces, uvs, mat)


def leaf(mb, base, yaw, pitch, size, cell, droop=0.35, cup=0.3, roll=0.0, seed=0.0):
    na, nb = 4, 5
    cx, cy = (cell % 4) * 0.25, (cell // 4) * 0.5
    M = Matrix.Rotation(yaw, 3, 'Z') @ Matrix.Rotation(pitch, 3, 'X') @ Matrix.Rotation(roll, 3, 'Y')
    verts, uvs = [], []
    for j in range(nb + 1):
        b = j / nb
        for i in range(na + 1):
            a = i / na
            x = (a - 0.5) * size * tg.ASPECT
            y = b * size
            e = (a - 0.5) * 2
            z = (-droop * size * b * b - cup * size * 0.25 * e * e * (0.25 + b)
                 + 0.012 * size * math.sin(b * 9 + a * 5 + seed))
            verts.append(M @ V((x, y, z)) + base)
            uvs.append((cx + a * 0.25, cy + b * 0.5))
    faces = []
    for j in range(nb):
        for i in range(na):
            a = j * (na + 1) + i
            faces.append((a, a + 1, a + na + 2, a + na + 1))
    mb.add(verts, faces, uvs, LEAF)


def leaf_dir(mb, base, d, size, cell, **kw):
    d = d.normalized()
    h = math.hypot(d.x, d.y)
    yaw = math.atan2(-d.x, d.y) if h > 1e-6 else 0.0
    leaf(mb, base, yaw, math.asin(max(-1, min(1, d.z))), size, cell, **kw)


# unit icosphere (subdiv 1 = 80 tris)
def _ico():
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0)
    vs = [v.co.copy() for v in bm.verts]
    fs = [[v.index for v in f.verts] for f in bm.faces]
    bm.free()
    return vs, fs
ICO_V, ICO_F = _ico()


def nug(mb, c, axis, rn, rng, hairs, pal_uv, elong=1.0, lump=0.05):
    a = axis.normalized()
    ref = Z if abs(a.z) < 0.95 else V((1, 0, 0))
    u = a.cross(ref).normalized()
    w = a.cross(u)
    M = Matrix((u, w, a)).transposed()
    off = rng.random()
    vs = []
    for v in ICO_V:
        d = 1 + rng.uniform(-lump, lump)
        tp = 1.0 - 0.55 * max(0.0, v.z)          # taper toward the tip -> teardrop calyx cluster
        vs.append(M @ V((v.x * rn * d * tp, v.y * rn * d * tp, (v.z * 1.25 + 0.35) * rn * elong * d)) + c)
    uvs_v = []
    for v in ICO_V:
        uvs_v.append(((math.atan2(v.y, v.x) / (2 * math.pi)) * 1.0, (v.z + 1) * 0.5))
    o = len(mb.v)
    mb.v.extend(tuple(p) for p in vs)
    for f in ICO_F:
        us = [uvs_v[i][0] for i in f]
        if max(us) - min(us) > 0.5:
            us = [x + 1 if x < 0.5 else x for x in us]
        mb.f.append([i + o for i in f])
        mb.uv.append([(us[k] * 0.9 + off, uvs_v[i][1] * 0.9 + off) for k, i in enumerate(f)])
        mb.m.append(BUD)
    # pistils
    for _ in range(hairs):
        i = rng.randrange(len(ICO_V))
        v = ICO_V[i]
        if v.z < -0.3:
            continue
        n = (M @ v).normalized()
        d = (n * 0.8 + a * 0.5 + V((rng.uniform(-.3, .3), rng.uniform(-.3, .3), rng.uniform(0, .3)))).normalized()
        hl = rn * rng.uniform(0.9, 1.9)
        p0 = vs[i]
        curl = V((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-0.2, 0.6))) * hl * 0.35
        pts = [p0 - n * rn * 0.15, p0 + d * hl * 0.55 + curl * 0.3, p0 + d * hl + curl]
        sd_ = d.cross(V((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)))).normalized()
        wd = (0.0009, 0.0006, 0.0001)
        rv = []
        for q, pt in enumerate(pts):
            rv += [pt - sd_ * wd[q], pt + sd_ * wd[q]]
        mb.add(rv, [(0, 1, 3, 2), (2, 3, 5, 4)], [pal_uv] * 6, PISTIL)


def cola(mb, base, axis, L, R, T, rng, pal_uv, bud_s):
    a = axis.normalized()
    ref = Z if abs(a.z) < 0.95 else V((1, 0, 0))
    u = a.cross(ref).normalized()
    w = a.cross(u)
    tube(mb, [base + a * (L * i / 3) for i in range(4)], [R * 0.32, R * 0.30, R * 0.2, R * 0.06], 5, STEM, vscale=6)
    def prof_at(t):
        return (0.42 + 0.58 * math.sin(math.pi * (0.12 + 0.78 * t))) * (1 - 0.55 * t ** 3)
    # smooth lumpy hull so the cola reads as one dense mass
    nl, sd = 16, 16
    hv, huv, hf = [], [], []
    ph = rng.random() * 6
    for i in range(nl + 1):
        t = i / nl
        r_ = R * prof_at(min(t, 0.999)) * 0.80 * (1 - t ** 6)
        for j in range(sd + 1):
            th = 2 * math.pi * j / sd
            lump = 1 + 0.10 * math.sin(th * 4 + t * 17 + ph) + 0.07 * math.sin(th * 7 - t * 29)
            hv.append(base + a * (L * t) + (u * math.cos(th) + w * math.sin(th)) * r_ * lump)
            huv.append((j / sd * 1.4, t * L / R * 0.45))
    for i in range(nl):
        for j in range(sd):
            q = i * (sd + 1) + j
            hf.append((q, q + 1, q + sd + 2, q + sd + 1))
    mb.add(hv, hf, huv, BUD)
    rn0 = R * 0.36
    nlev = max(3, int(L / (rn0 * 2.1)))
    ang0 = rng.random() * 6.28
    hairs = max(1, int(T["hairs"] * (0.5 + bud_s * 0.5)))
    for li in range(nlev):
        t = (li + 0.5) / nlev
        prof = prof_at(t)
        pr = R * prof
        m = max(2, round(3.2 * prof / 0.9))
        for k in range(m):
            th = ang0 + li * 1.3 + k * 2 * math.pi / m + rng.uniform(-.25, .25)
            rad = u * math.cos(th) + w * math.sin(th)
            c = base + a * (L * t) + rad * pr * 0.62
            rn = max(rn0 * 0.6, pr * 0.44) * rng.uniform(.85, 1.15)
            nug(mb, c, rad * 0.75 + a * 0.75, rn, rng, hairs, pal_uv)
        if li % 3 == 1 and t < 0.92:
            th = ang0 + li * 2.4
            rad = u * math.cos(th) + w * math.sin(th)
            leaf_dir(mb, base + a * (L * t) + rad * pr * 0.8, rad * 0.8 + a * 0.7, R * 2.2 * rng.uniform(.8, 1.1), 5,
                     droop=0.15, cup=0.4, seed=rng.random() * 6)
    nug(mb, base + a * L * 0.99, a, R * 0.22, rng, hairs, pal_uv, elong=1.7)


# ----------------------------------------------------------------------------- pot & soil
POT_PROFILE = [(0.0, 0.0), (0.066, 0.0), (0.072, 0.006), (0.114, 0.188), (0.120, 0.200), (0.125, 0.208),
               (0.126, 0.216), (0.122, 0.223), (0.115, 0.224), (0.109, 0.219), (0.106, 0.205), (0.105, 0.172)]
_cum = [0.0]
for _i in range(1, len(POT_PROFILE)):
    _cum.append(_cum[-1] + math.dist(POT_PROFILE[_i], POT_PROFILE[_i - 1]))
POT_V = [c / _cum[-1] for c in _cum]
RIM_V = (POT_V[4], POT_V[10])


def lathe(mb, rings, seg, mat):
    """rings: list of (r, z, u_or_x, v_or_y callable?) -> handled by caller; first ring may have r==0 (fan)."""
    raise NotImplementedError


def add_pot(mb):
    seg = 40
    verts, uvs = [(0.0, 0.0, 0.0)], [(0.5, 0.0)]
    for (r, z), vv in zip(POT_PROFILE[1:], POT_V[1:]):
        for j in range(seg + 1):
            a = 2 * math.pi * j / seg
            verts.append((r * math.cos(a), r * math.sin(a), z))
            uvs.append((j / seg, vv))
    faces = [(0, 1 + j + 1, 1 + j) for j in range(seg)]
    for i in range(len(POT_PROFILE) - 2):
        for j in range(seg):
            a = 1 + i * (seg + 1) + j
            faces.append((a, a + seg + 1, a + seg + 2, a + 1))
    mb.add(verts, faces, uvs, POT)


def add_soil(mb, rng):
    seg, rings, R = 40, 7, 0.106
    top = SOIL_Z + 0.008
    verts, uvs = [(0.0, 0.0, top)], [(0.5, 0.5)]
    for i in range(1, rings + 1):
        r = R * i / rings
        for j in range(seg + 1):
            a = 2 * math.pi * j / seg
            x, y = r * math.cos(a), r * math.sin(a)
            jit = 0.0 if j == seg else 0.0045 * (rng.random() - 0.5)
            if j == seg:
                jit = verts[-seg][2] - (SOIL_Z + 0.008 * (1 - (r / R) ** 2))
            z = SOIL_Z + 0.008 * (1 - (r / R) ** 2) + jit
            verts.append((x, y, z))
            uvs.append((x / (2 * R) * 1.2 + 0.5, y / (2 * R) * 1.2 + 0.5))
    faces = [(0, 1 + j, 1 + j + 1) for j in range(seg)]
    for i in range(rings - 1):
        for j in range(seg):
            a = 1 + i * (seg + 1) + j
            faces.append((a, a + 1, a + seg + 2, a + seg + 1))
    mb.add(verts, faces, uvs, SOIL)


# ----------------------------------------------------------------------------- plant
def pick_cell(T, kmax, f, node_idx, stage):
    kinds = [3, 5, 7, 9]
    ik = kinds.index(min(kmax, T["kmax"]))
    ik -= 0 if f < 0.55 else (1 if f < 0.8 else 2)
    ik = max(0, ik)
    k = kinds[ik]
    cell = {3: 1, 5: 2, 7: 3, 9: 4}[k]
    if stage >= 6 and f < 0.2 and T["yellow"] > 0 and k >= 7:
        cell = 6 if k == 7 else 7
    return cell


def build_plant(tier, stage):
    T, S = TIERS[tier], STAGES[stage]
    rng = random.Random(tier * 7919 + stage * 131 + 7)
    prng = random.Random(tier * 31 + 5)
    mb = MB()
    add_pot(mb)
    add_soil(mb, random.Random(3))
    pal = ((stage - 0.5) / 7, (tier - 0.5) / 4)
    H = S["H"]
    lean = V((prng.uniform(-.03, .03), prng.uniform(-.03, .03), 0))
    kcap = [3, 3, 5, 7, 9, 9, 9][stage - 1]
    Smax = 0.30 * T["leaf"] * S["ls"]
    bud_s = S["bud"] * T["bud"]
    base_pt = V((0, 0, SOIL_Z - 0.012))

    def stem_at(t):
        return V((lean.x * t * t, lean.y * t * t, SOIL_Z + H * t))

    # main stem
    npt = 9
    pts = [base_pt] + [stem_at(i / (npt - 1)) for i in range(npt)]
    r0 = 0.0035 + 0.011 * (H / 0.95) ** 0.8
    rad = [r0 * (1 - 0.6 * (i / npt)) for i in range(npt + 1)]
    cola_top = bud_s > 0
    top_t = 1.0
    if stage >= 5:
        # shorten visible stem; cola grows from top of it
        top_t = 0.80 if stage == 7 else 0.86
    if stage < 5:
        pts_s = pts
    else:
        cut = int((npt) * top_t)
        pts_s = pts[:cut + 2]
        rad = rad[:cut + 2]
    tube(mb, pts_s, rad[:len(pts_s)], 6, STEM, vscale=4)

    nn = S["nodes"]
    node_yaw0 = prng.uniform(0, 6.28)

    def leaf_pair(P, yaw, size, cell, f, pit_base=0.28, petiole=True):
        for side in (0, 1):
            yw = yaw + side * math.pi + rng.uniform(-.15, .15)
            pl = size * 0.45
            pp = pit_base + rng.uniform(-.06, .06)
            d = dir2(yw)
            Pm = P + d * pl * 0.5 * math.cos(pp) + Z * pl * 0.5 * math.sin(pp) + Z * pl * 0.1
            B = P + d * pl * math.cos(pp) + Z * pl * math.sin(pp)
            if petiole:
                tube(mb, [P, Pm, B], [0.0030, 0.0025, 0.0020], 4, STEM, vscale=4)
            leaf(mb, B, yw, rng.uniform(-0.05, 0.55) + 0.3 * f, size, cell,
                 droop=rng.uniform(0.3, 0.7), cup=rng.uniform(.25, .6), roll=rng.uniform(-.3, .3),
                 seed=rng.random() * 6)

    if stage == 1:
        P = stem_at(0.5)
        for side in (0, 1):
            yw = node_yaw0 + side * math.pi
            leaf(mb, P + dir2(yw) * 0.004, yw, 0.1, 0.048, 0, droop=0.15, cup=0.15)
        Pt = stem_at(1.0)
        leaf_pair(Pt, node_yaw0 + math.pi / 2, 0.062, 1, 1.0, pit_base=0.35)
    else:
        nodes = []
        for i in range(nn):
            f = (i + 1) / (nn + 0.55)
            nodes.append((i, f))
        for (i, f) in nodes:
            P = stem_at(f * (top_t if stage >= 5 else 1.0))
            yaw = node_yaw0 + i * math.pi / 2 + rng.uniform(-.1, .1)
            size = Smax * (0.55 + 0.45 * math.sin(math.pi * min(1, f * 0.9 + 0.08)))
            cell = pick_cell(T, kcap, f, i, stage)
            leaf_pair(P, yaw, size, cell, f)
            # branches
            if S["br"] > 0 and f < 0.88 and (i < max(1, round(nn * T["brf"] * 1.4))):
                for side in (0, 1):
                    yw = yaw + math.pi / 2 + side * math.pi
                    blen = H * (0.55 - 0.35 * f) * S["br"] * (0.6 + 0.5 * T["brf"] / 0.8) * rng.uniform(.85, 1.1)
                    branch(mb, P, yw, blen, T, S, stage, rng, Smax, pal, bud_s, kcap, f)
        # top
        topP = stem_at(top_t)
        if stage >= 5:
            L = 0.24 * T["bud"] * (0.25 + 0.75 * S["bud"])
            Rr = 0.036 * T["bud"] * (0.35 + 0.65 * S["bud"])
            cola(mb, topP, Z + lean * 0.3, L, Rr, T, rng, pal, S["bud"])
        else:
            for k in range(3):
                yw = node_yaw0 + k * 2.1
                leaf(mb, topP, yw, 0.9 + rng.uniform(-.1, .1), Smax * 0.35, 1, droop=0.1, cup=0.5)

    # buds in upper axils
    return mb


def branch(mb, P, yaw, blen, T, S, stage, rng, Smax, pal, bud_s, kcap, f0):
    out = dir2(yaw)

    def bp(t):
        return P + out * (blen * 0.75 * t ** 0.85) + Z * (blen * (0.22 * t + 0.6 * t * t))

    n = 8
    pts = [bp(i / (n - 1)) for i in range(n)]
    r0 = 0.0035 + 0.003 * min(1, blen / 0.4)
    tube(mb, pts, [r0 * (1 - 0.7 * i / n) for i in range(n)], 5, STEM, vscale=4)
    nnode = 1 + int(blen / 0.14)
    nnode = min(nnode, 4)
    for k in range(nnode):
        t = (k + 1) / (nnode + 0.9)
        Pn = bp(t)
        size = Smax * (0.62 - 0.22 * t) * rng.uniform(.85, 1.1) * (0.75 + 0.25 * min(1, blen / 0.3))
        cell = pick_cell(T, kcap, 0.5 + 0.4 * t, k, stage)
        nyaw = yaw + math.pi / 2 + k * math.pi / 2 + rng.uniform(-.1, .1)
        for side in (0, 1):
            yw = nyaw + side * math.pi
            pl = size * 0.42
            d = dir2(yw)
            B = Pn + d * pl * 0.95 + Z * pl * 0.3
            tube(mb, [Pn, Pn + d * pl * 0.5 + Z * pl * 0.25, B], [0.0022, 0.0019, 0.0015], 4, STEM, vscale=4)
            leaf(mb, B, yw, rng.uniform(.1, .4), size, cell, droop=rng.uniform(.25, .5), cup=rng.uniform(.2, .45),
                 seed=rng.random() * 6)
        # axil bud sites
        if stage >= 5 and bud_s > 0 and rng.random() < T["nodebud"] * 0.9 and t > 0.3:
            ax = (out * 0.7 + Z * 0.8)
            cola(mb, Pn, ax, 0.075 * T["bud"] * (0.25 + 0.75 * S["bud"]), 0.016 * T["bud"] * (0.4 + 0.6 * S["bud"]),
                 T, rng, pal, S["bud"])
    tip = bp(1.0)
    td = (bp(1.0) - bp(0.93)).normalized()
    if stage >= 5:
        L = 0.13 * T["bud"] * (0.25 + 0.75 * S["bud"]) * min(1.2, 0.5 + blen / 0.3)
        Rr = 0.025 * T["bud"] * (0.4 + 0.6 * S["bud"])
        cola(mb, tip, td * 0.6 + Z * 0.5, L, Rr, T, rng, pal, S["bud"])
    else:
        for k in range(2):
            leaf_dir(mb, tip, td + dir2(yaw + (k * 2 - 1) * 1.2) * 0.5 + Z * 0.3, Smax * 0.3, 1, droop=0.1)


# ----------------------------------------------------------------------------- images / materials
def save_img(arr, path, srgb=True):
    h, w = arr.shape[:2]
    img = bpy.data.images.new("tmp", w, h, alpha=True)
    img.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
    img.alpha_mode = "STRAIGHT"
    img.pixels.foreach_set(np.ascontiguousarray(arr, dtype=np.float32).ravel())
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def load_img(path, srgb=True, alpha_straight=True):
    img = bpy.data.images.load(path, check_existing=False)
    img.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
    if alpha_straight:
        img.alpha_mode = "STRAIGHT"
    return img


def tex_path(name):
    return os.path.join(TEXD, name)


def ensure(name, fn):
    p = tex_path(name)
    if REGEN or not os.path.exists(p):
        t0 = time.time()
        fn(p)
        print(f"  generated {name} ({time.time() - t0:.1f}s)", flush=True)
    return p


def make_textures(tier):
    T = TIERS[tier]
    t = f"T{tier}"
    seed = tier * 1000
    cache = {}

    def leaf_fn(p):
        c, n = tg.leaf_atlas(T, seed)
        save_img(c, p)
        save_img(n, tex_path(f"{t}_Leaf_Normal.png"), srgb=False)
    ensure(f"{t}_Leaf_BaseColor.png", leaf_fn)

    def bud_fn(p):
        c, n = tg.bud_tex(T, seed + 500)
        save_img(c, p)
        save_img(n, tex_path(f"{t}_Bud_Normal.png"), srgb=False)
    ensure(f"{t}_Bud_BaseColor.png", bud_fn)
    ensure(f"{t}_Stem_BaseColor.png", lambda p: save_img(tg.stem_tex(T, seed + 900), p))

    def pot_fn(p):
        c, n = tg.pot_tex(tier, seed + 300, RIM_V)
        save_img(c, p)
        save_img(n, tex_path(f"{t}_Pot_Normal.png"), srgb=False)
    ensure(f"{t}_Pot_BaseColor.png", pot_fn)


def make_shared_textures():
    def soil_fn(p):
        c, n = tg.soil_tex(42)
        save_img(c, p)
        save_img(n, tex_path("Soil_Normal.png"), srgb=False)
    ensure("Soil_BaseColor.png", soil_fn)
    ensure("Pistil_Palette.png", lambda p: save_img(tg.pistil_palette(), p))


def pbr(name, color, normal=None, alpha=False, rough=0.5, metal=0.0, extra=None, interp="Linear", repeat=True):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bs = nt.nodes["Principled BSDF"]
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Metallic"].default_value = metal
    for k, v in (extra or {}).items():
        try:
            bs.inputs[k].default_value = v
        except Exception as e:
            print("input skip", k, e)
    tn = nt.nodes.new("ShaderNodeTexImage")
    tn.image = color
    tn.interpolation = interp
    tn.extension = "REPEAT" if repeat else "CLIP"
    nt.links.new(tn.outputs["Color"], bs.inputs["Base Color"])
    if alpha:
        nt.links.new(tn.outputs["Alpha"], bs.inputs["Alpha"])
        try:
            m.surface_render_method = "DITHERED"
        except Exception:
            pass
        m.use_backface_culling = False
    if normal is not None:
        nn = nt.nodes.new("ShaderNodeTexImage")
        nn.image = normal
        nn.interpolation = interp
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = 1.0
        nt.links.new(nn.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bs.inputs["Normal"])
    return m


_shared = {}
def shared_mats():
    if not _shared:
        soil = pbr("Soil", load_img(tex_path("Soil_BaseColor.png")), load_img(tex_path("Soil_Normal.png"), False),
                   rough=0.95)
        pal = pbr("Pistil", load_img(tex_path("Pistil_Palette.png")), rough=0.5, interp="Closest", repeat=False)
        _shared["soil"], _shared["pistil"] = soil, pal
    return _shared


def tier_mats(tier):
    T = TIERS[tier]
    t = f"T{tier}"
    sh = shared_mats()
    leaf = pbr(f"{t}_Leaf", load_img(tex_path(f"{t}_Leaf_BaseColor.png")),
               load_img(tex_path(f"{t}_Leaf_Normal.png"), False), alpha=True, rough=0.78,
               extra={"Subsurface Weight": 0.12, "Subsurface Scale": 0.01, "Specular IOR Level": 0.2})
    stem = pbr(f"{t}_Stem", load_img(tex_path(f"{t}_Stem_BaseColor.png")), rough=0.6)
    bud = pbr(f"{t}_Bud", load_img(tex_path(f"{t}_Bud_BaseColor.png")), load_img(tex_path(f"{t}_Bud_Normal.png"), False),
              rough=0.5, extra={"Sheen Weight": 0.2, "Subsurface Weight": 0.08, "Subsurface Scale": 0.005})
    prough, pmetal = {1: (0.6, 0.0), 2: (0.85, 0.0), 3: (0.22, 0.0), 4: (0.2, 0.0)}[tier]
    pot = pbr(f"{t}_Pot", load_img(tex_path(f"{t}_Pot_BaseColor.png")), load_img(tex_path(f"{t}_Pot_Normal.png"), False),
              rough=prough, metal=pmetal,
              extra=({"Coat Weight": 0.6, "Coat Roughness": 0.05} if tier >= 3 else {}))
    return [leaf, stem, bud, sh["pistil"], pot, sh["soil"]]


def to_object(mb, name, mats, loc):
    me = bpy.data.meshes.new(name)
    me.from_pydata(mb.v, [], mb.f)
    me.update()
    uvl = me.uv_layers.new(name="UVMap")
    flat = [c for f in mb.uv for uv in f for c in uv]
    uvl.data.foreach_set("uv", flat)
    me.polygons.foreach_set("material_index", mb.m)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    for m in mats:
        me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = loc
    tris = sum(len(f) - 2 for f in mb.f)
    per = {}
    for f, m in zip(mb.f, mb.m):
        per[m] = per.get(m, 0) + len(f) - 2
    print("   by material (leaf,stem,bud,pistil,pot,soil):", [per.get(i, 0) for i in range(6)])
    return ob, tris


def export_fbx(ob, path):
    for o in bpy.context.scene.objects:
        o.select_set(False)
    loc = ob.location.copy()
    ob.location = (0, 0, 0)
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.export_scene.fbx(filepath=path, use_selection=True, object_types={'MESH'}, global_scale=1.0,
                             apply_unit_scale=True, apply_scale_options='FBX_SCALE_UNITS', axis_forward='-Z', axis_up='Y',
                             bake_space_transform=True, mesh_smooth_type='FACE', path_mode='RELATIVE')
    ob.location = loc
    ob.select_set(False)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    make_shared_textures()
    report = []
    for tier in TIER_IDS:
        t0 = time.time()
        print(f"== Tier {tier} ({TIERS[tier]['name']})", flush=True)
        make_textures(tier)
        mats = tier_mats(tier)
        for stage in STAGE_IDS:
            mb = build_plant(tier, stage)
            name = f"Weed_T{tier}_S{stage}"
            ob, tris = to_object(mb, name, mats, ((stage - 1) * 0.95, -(tier - 1) * 1.7, 0))
            report.append((name, tris))
            print(f"  {name}: {tris} tris", flush=True)
            if not NOEXPORT:
                export_fbx(ob, os.path.join(MODD, name + ".fbx"))
        print(f"  tier time {time.time() - t0:.1f}s", flush=True)
    # pack textures so the .blend is self contained
    for img in bpy.data.images:
        if img.source == 'FILE':
            img.pack()
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(ROOT, "WeedPlants_All.blend"))
    print("DONE")
    for r in report:
        print(r)


main()
