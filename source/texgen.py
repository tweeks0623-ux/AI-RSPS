"""Procedural texture generation (numpy only). All arrays are float32, row 0 = BOTTOM of image
(matches Blender image pixel order and OpenGL-style normal maps, which is what Unity expects)."""
import colorsys
import numpy as np

# ----------------------------------------------------------------------------- noise
def _sm(t):
    return t * t * (3 - 2 * t)


def vnoise(h, w, ny, nx, seed):
    """tileable value noise with ny x nx lattice cells"""
    g = np.random.default_rng(seed).random((ny, nx), dtype=np.float32)
    ys = np.arange(h) / h * ny
    xs = np.arange(w) / w * nx
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    fy = _sm(ys - y0)[:, None].astype(np.float32)
    fx = _sm(xs - x0)[None, :].astype(np.float32)
    y1, x1 = (y0 + 1) % ny, (x0 + 1) % nx
    y0, x0 = y0 % ny, x0 % nx
    a = g[y0][:, x0]
    b = g[y0][:, x1]
    c = g[y1][:, x0]
    d = g[y1][:, x1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def fbm(h, w, base, octv, seed, gain=0.5, aniso=1.0):
    tot = np.zeros((h, w), np.float32)
    amp, s = 1.0, 0.0
    for o in range(octv):
        n = base * 2 ** o
        tot += amp * vnoise(h, w, max(1, int(n)), max(1, int(n * aniso)), seed + o * 31)
        s += amp
        amp *= gain
    return tot / s


def cellular(h, w, n, seed):
    """tileable worley noise -> (F1 distance in cell units, random id per cell)"""
    r = np.random.default_rng(seed)
    pts = r.random((n, n, 2), dtype=np.float32)
    ids = r.random((n, n), dtype=np.float32)
    ys = (np.arange(h) / h * n)[:, None].astype(np.float32)
    xs = (np.arange(w) / w * n)[None, :].astype(np.float32)
    cy = np.floor(ys).astype(int)
    cx = np.floor(xs).astype(int)
    best = np.full((h, w), 9.0, np.float32)
    bid = np.zeros((h, w), np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            iy = cy + dy
            ix = cx + dx
            p = pts[iy % n, ix % n]
            d = (xs - (ix + p[..., 0])) ** 2 + (ys - (iy + p[..., 1])) ** 2
            m = d < best
            best = np.where(m, d, best)
            bid = np.where(m, ids[iy % n, ix % n], bid)
    return np.sqrt(best), bid


def blur(a, k=1):
    for _ in range(k):
        a = (a + np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1)) / 5.0
    return a


def normal_from_height(hm, strength):
    gy, gx = np.gradient(hm)
    n = np.stack([-gx * strength, -gy * strength, np.ones_like(hm)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    out = np.empty(hm.shape + (4,), np.float32)
    out[..., :3] = n * 0.5 + 0.5
    out[..., 3] = 1.0
    return out


def mix(a, b, t):
    return a * (1 - t[..., None]) + b * t[..., None]


def hsv(h, s, v):
    return np.array(colorsys.hsv_to_rgb(h, s, v), np.float32)


# ----------------------------------------------------------------------------- leaves
LEAF_ANG = {3: [0, 50], 5: [0, 38, 78], 7: [0, 30, 60, 90], 9: [0, 26, 52, 78, 104]}
LEAF_LEN = {3: [.95, .62], 5: [.95, .75, .50], 7: [.95, .82, .62, .40], 9: [.95, .84, .68, .50, .32]}
ASPECT = 1.3  # card is 1.3x wider than tall


def leaf_cell(S, k, seed, tier, yellow=0.0, frost=0.0):
    """one leaf cell. k: 1 = cotyledon, 3/5/7/9 = fan leaf leaflet count"""
    hs, ss, vs = tier["hsv"]
    purple = tier["purple"]
    ys = (np.arange(S) + 0.5) / S
    xs = (np.arange(S) + 0.5) / S
    X, Y = np.meshgrid(xs, ys)
    ox, oy = 0.5, 0.035
    dx = (X - ox) * ASPECT
    dy = Y - oy
    A = np.zeros((S, S), np.float32)
    U = np.zeros_like(A)
    TT = np.zeros_like(A)
    MID = np.zeros_like(A)
    LAT = np.zeros_like(A)
    BR = np.ones_like(A)
    rng = np.random.default_rng(seed)

    if k == 1:
        specs = [(0.0, 0.66, 0.31, 0.0, 0)]
    else:
        angs, lens = LEAF_ANG[k], LEAF_LEN[k]
        specs = []
        for j, (a_, l_) in enumerate(zip(angs, lens)):
            specs.append((a_, l_, 0.15, 1.0, j))

    for (a_deg, L, hwf, teeth, j) in specs:
        signs = [1] if a_deg == 0 else [1, -1]
        for sg in signs:
            th = np.radians(a_deg) * sg
            al = dx * np.sin(th) + dy * np.cos(th)
            ac = dx * np.cos(th) - dy * np.sin(th)
            t = al / L
            inside = ((t > 0) & (t < 1)).astype(np.float32)
            tt = np.clip(t, 0, 1)
            if k == 1:
                f = (tt ** 0.62) * ((1 - tt) ** 0.7) / (0.47 ** 0.62 * 0.53 ** 0.7)
                wd = hwf * L * f
            else:
                f = (tt ** 0.55) * ((1 - tt) ** 0.85) / 0.392
                nteeth = 12 + 2 * j
                saw = (tt * nteeth) % 1.0
                wd = hwf * L * f * (0.74 + 0.38 * saw * (0.4 + 0.6 * tt ** 0.3))
            a = np.clip((wd - np.abs(ac)) * S / 1.6 + 0.5, 0, 1) * inside
            upd = a > A
            u = np.clip(np.abs(ac) / (wd + 1e-5), 0, 1)
            mid = np.exp(-(ac / (0.0042 * L + 0.0016 * (1 - tt))) ** 2) * (1 - 0.6 * tt)
            ph = tt * (13 + 2 * j) - u * 1.7
            lat = (np.abs(np.sin(np.pi * ph)) < 0.10).astype(np.float32) * (1 - u) * (1 - tt ** 2) * (u > 0.04)
            lat = blur(lat, 1)
            br = np.float32(0.92 + 0.16 * rng.random())
            A = np.where(upd, a, A)
            U = np.where(upd, u, U)
            TT = np.where(upd, tt, TT)
            MID = np.where(upd, mid, MID)
            LAT = np.where(upd, lat, LAT)
            BR = np.where(upd, br, BR)

    n1 = fbm(S, S, 5, 4, seed + 1)
    n2 = fbm(S, S, 22, 3, seed + 2)
    base = hsv(hs, ss, vs)
    pale = hsv(hs - 0.03, 0.40, min(1.0, vs * 2.1 + 0.15))
    # waxy, slightly yellower toward base of leaflet, deeper at the edge
    shade = BR * (1.0 - 0.30 * U ** 2.2) * (0.86 + 0.28 * n1) * (0.93 + 0.14 * n2)
    rgb = base[None, None, :] * shade[..., None]
    rgb = mix(rgb, hsv(hs - 0.04, ss * 0.8, vs * 1.35)[None, None, :] * np.ones_like(rgb), (1 - TT) * 0.30)
    # between-vein puffiness: slightly lighter in cell middles
    rgb = mix(rgb, np.broadcast_to(pale, rgb.shape).copy(), np.clip(MID * 0.9 + LAT * 0.42, 0, 1))
    if purple > 0:
        pc = np.array([0.24, 0.07, 0.25], np.float32)
        rgb = mix(rgb, np.broadcast_to(pc, rgb.shape).copy(), np.clip(purple * (U ** 3 * 0.9 + TT ** 3 * 0.5) * (0.6 + 0.8 * n1), 0, 1) * 0.8)
    if yellow > 0:
        yc = np.array([0.72, 0.62, 0.10], np.float32)
        bc = np.array([0.34, 0.20, 0.06], np.float32)
        rgb = mix(rgb, np.broadcast_to(yc, rgb.shape).copy(), np.clip(yellow * (0.35 + 0.8 * n1) * (0.5 + U), 0, 1))
        rgb = mix(rgb, np.broadcast_to(bc, rgb.shape).copy(), np.clip(yellow * (U ** 3 + TT ** 5) * 0.8, 0, 1))
    if frost > 0:
        sp = (rng.random((S, S)) > 1 - 0.035 * frost).astype(np.float32)
        sp = np.maximum(sp, np.roll(sp, 1, 0) * 0.6)
        rgb = mix(rgb, np.ones_like(rgb), sp * 0.55 * frost * (A > 0.5))
    rgb = np.clip(rgb, 0, 1)

    hm = (0.5 + 0.10 * (n2 - 0.5) - 0.28 * MID - 0.14 * LAT
          + 0.07 * np.sin(TT * 40 - U * 3.0) * (1 - U))
    hm = blur(hm, 1)
    nrm = normal_from_height(hm, 5.0 * S / 256)
    nrm[..., :3] = np.where(A[..., None] > 0.02, nrm[..., :3], np.array([0.5, 0.5, 1.0], np.float32))
    col = np.empty((S, S, 4), np.float32)
    col[..., :3] = rgb
    col[..., 3] = A
    return col, nrm


# cells of the 4x2 atlas
ATLAS_CELLS = [  # (k, yellow, frost)
    (1, 0.0, 0.0),   # 0 cotyledon
    (3, 0.0, 0.0),   # 1
    (5, 0.0, 0.0),   # 2
    (7, 0.0, 0.0),   # 3
    (9, 0.0, 0.0),   # 4
    (3, 0.0, 1.0),   # 5 sugar leaf (frosted)
    (7, 1.0, 0.0),   # 6 old yellowing 7
    (9, 1.0, 0.0),   # 7 old yellowing 9
]


def leaf_atlas(tier, seed, S=1024):
    W, H = S * 4, S * 2
    col = np.zeros((H, W, 4), np.float32)
    nrm = np.zeros((H, W, 4), np.float32)
    nrm[...] = (0.5, 0.5, 1.0, 1.0)
    for i, (k, yel, fr) in enumerate(ATLAS_CELLS):
        yy = yel * (1.0 if tier["yellow"] > 0 else 0.55)
        if yel > 0:
            yy = max(0.55, 0.8 + tier["yellow"])
        fr_ = fr * (0.6 + 0.8 * tier["frost"]) if fr > 0 else 0.0
        c, n = leaf_cell(S, k, seed + i * 101, tier, yel and min(1.0, yy) or 0.0, fr_)
        cx, cy = (i % 4) * S, (i // 4) * S
        col[cy:cy + S, cx:cx + S] = c
        nrm[cy:cy + S, cx:cx + S] = n
    return col, nrm


# ----------------------------------------------------------------------------- buds / stem / pot / soil
def bud_tex(tier, seed, S=1024):
    hs, ss, vs = tier["bud_hsv"]
    f1, ids = cellular(S, S, 18, seed)
    f2, ids2 = cellular(S, S, 52, seed + 3)
    n1 = fbm(S, S, 4, 4, seed + 5)
    n2 = fbm(S, S, 30, 2, seed + 9)
    base = hsv(hs, ss, vs)
    light = hsv(hs - 0.02, ss * 0.7, min(1, vs * 1.7))
    shade = 0.55 + 0.45 * (1 - np.clip(f1, 0, 1) ** 1.5)
    rgb = base[None, None, :] * (0.8 + 0.4 * ids[..., None])
    rgb = rgb * shade[..., None] * (0.85 + 0.3 * n1[..., None])
    rgb = mix(rgb, np.broadcast_to(light, rgb.shape).copy(), np.clip((1 - f2) * 0.35 * ids2, 0, 1))
    if tier["bud_purple"] > 0:
        pc = np.array([0.30, 0.09, 0.36], np.float32)
        m = np.clip((n1 - 0.45) * 4, 0, 1) * tier["bud_purple"] * 1.6 * (0.5 + ids)
        rgb = mix(rgb, np.broadcast_to(pc, rgb.shape).copy(), np.clip(m, 0, 0.85))
    # trichome frost
    fr = tier["frost"]
    rng = np.random.default_rng(seed + 77)
    dots = (rng.random((S, S)) > 1 - 0.07 * fr).astype(np.float32)
    dots = np.maximum(dots, blur(dots, 1) * 2.2)
    haze = np.clip((n2 - 0.35) * 2.0, 0, 1) ** 2 * fr * 0.30
    fcol = np.array([0.93, 0.95, 0.88], np.float32)
    rgb = mix(rgb, np.broadcast_to(fcol, rgb.shape).copy(), np.clip(dots * 0.75 * fr + haze, 0, 0.9))
    # a few little orange calyx hairs baked in
    hairs = (rng.random((S, S)) > 0.9985).astype(np.float32)
    hairs = blur(hairs, 2) * 12
    rgb = mix(rgb, np.broadcast_to(np.array([0.85, 0.45, 0.12], np.float32), rgb.shape).copy(), np.clip(hairs, 0, 0.9))
    col = np.empty((S, S, 4), np.float32)
    col[..., :3] = np.clip(rgb, 0, 1)
    col[..., 3] = 1
    hm = blur(1 - np.clip(f1, 0, 1) ** 1.2 + 0.2 * (1 - np.clip(f2, 0, 1)) + 0.1 * n2, 1)
    return col, normal_from_height(hm, 9.0)


def stem_tex(tier, seed, W=256, H=512):
    hs, ss, vs = tier["hsv"]
    fib = vnoise(H, W, 6, 48, seed)
    n = fbm(H, W, 4, 3, seed + 3)
    base = hsv(hs - 0.02, ss * 0.75, min(1, vs * 1.0 + 0.05))
    rgb = base[None, None, :] * (0.75 + 0.5 * fib[..., None]) * (0.9 + 0.2 * n[..., None])
    ridge = (np.sin(np.linspace(0, 2 * np.pi * 5, W))[None, :] > 0.7).astype(np.float32) * 0.18
    rgb = rgb * (1 - ridge[..., None] * 0.5) + ridge[..., None] * 0.1
    if tier["purple"] > 0:
        rgb = mix(rgb, np.broadcast_to(np.array([0.30, 0.1, 0.22], np.float32), rgb.shape).copy(),
                  np.clip(fib * tier["purple"] * 0.6, 0, 1))
    col = np.empty((H, W, 4), np.float32)
    col[..., :3] = np.clip(rgb, 0, 1)
    col[..., 3] = 1
    return col


def pot_tex(tier_id, seed, rim, S=1024):
    """u = around (tileable), v = along pot profile. rim = (v0, v1) lip band."""
    U, Vv = np.meshgrid((np.arange(S) + 0.5) / S, (np.arange(S) + 0.5) / S)
    n1 = fbm(S, S, 6, 5, seed)
    n2 = fbm(S, S, 40, 3, seed + 4)
    band = ((Vv >= rim[0]) & (Vv <= rim[1])).astype(np.float32)
    if tier_id == 1:    # black nursery plastic, ribbed
        base = np.array([0.045, 0.047, 0.050], np.float32)
        rib = 0.5 + 0.5 * np.sin(U * 2 * np.pi * 48)
        rgb = base[None, None, :] * (0.8 + 0.5 * n1[..., None] + 0.5 * rib[..., None] * (Vv[..., None] < rim[0]))
        rgb += (n2[..., None] > 0.62) * 0.025
        hm = 0.5 + 0.12 * rib * (Vv < rim[0]) + 0.05 * n2
        rough = 0.62
    elif tier_id == 2:  # terracotta with mineral bloom
        base = np.array([0.60, 0.27, 0.13], np.float32)
        rgb = base[None, None, :] * (0.7 + 0.6 * n1[..., None]) * (0.92 + 0.16 * n2[..., None])
        bloom = np.clip((fbm(S, S, 5, 4, seed + 8) - 0.52) * 5, 0, 1) * (0.35 + 0.65 * (1 - Vv))
        bloom += band * 0.15
        rgb = mix(rgb, np.broadcast_to(np.array([0.82, 0.78, 0.68], np.float32), rgb.shape).copy(), np.clip(bloom, 0, 0.7))
        hm = 0.5 + 0.2 * n2 + 0.1 * n1
    elif tier_id == 3:  # glazed ceramic with drip line, raw clay above
        drip = 0.80 + 0.07 * np.sin(U * 2 * np.pi * 7) + 0.05 * (fbm(S, S, 9, 3, seed + 2) - 0.5) * 4
        drip += 0.04 * np.sin(U * 2 * np.pi * 23 + n1 * 5)
        glazed = np.clip((drip - Vv) * 90, 0, 1)
        deep = np.array([0.025, 0.17, 0.20], np.float32)
        pale = np.array([0.10, 0.38, 0.36], np.float32)
        gl = mix(np.broadcast_to(deep, (S, S, 3)).copy(), np.broadcast_to(pale, (S, S, 3)).copy(),
                 np.clip((n1 - 0.4) * 2.2, 0, 1) * 0.8)
        gl = gl * (0.9 + 0.2 * n2[..., None])
        raw = np.array([0.74, 0.62, 0.46], np.float32)[None, None, :] * (0.85 + 0.3 * n2[..., None])
        rgb = mix(raw * np.ones_like(gl), gl, glazed)
        hm = 0.5 + 0.1 * n2 - 0.05 * glazed
        rough = 0.28
    else:               # black marble with gold veins and gold rim
        base = np.array([0.012, 0.012, 0.016], np.float32)
        rgb = base[None, None, :] * (0.7 + 1.2 * n1[..., None]) * np.ones((S, S, 3), np.float32)
        warp = fbm(S, S, 3, 3, seed + 6)
        vein = np.exp(-(np.abs(fbm(S, S, 4, 5, seed + 12) + 0.15 * warp - 0.5) / 0.012) ** 2)
        vein += 0.5 * np.exp(-(np.abs(fbm(S, S, 7, 4, seed + 15) - 0.5) / 0.008) ** 2)
        gold = np.array([0.80, 0.56, 0.20], np.float32)
        rgb = mix(rgb, np.broadcast_to(gold, rgb.shape).copy(), np.clip(vein, 0, 1) * 0.9)
        rgb = mix(rgb, np.broadcast_to(gold * (0.85 + 0.3 * n2[..., None]), rgb.shape).copy(), band)
        hm = 0.5 + 0.02 * n2
    col = np.empty((S, S, 4), np.float32)
    col[..., :3] = np.clip(rgb, 0, 1)
    col[..., 3] = 1
    return col, normal_from_height(blur(hm, 1), 4.0)


def soil_tex(seed, S=1024):
    n1 = fbm(S, S, 8, 5, seed)
    n2 = fbm(S, S, 60, 3, seed + 3)
    base = np.array([0.075, 0.048, 0.030], np.float32)
    rgb = base[None, None, :] * (0.6 + 1.2 * n1[..., None]) * (0.7 + 0.6 * n2[..., None])
    f, ids = cellular(S, S, 90, seed + 8)
    perl = ((f < 0.22) & (ids > 0.8)).astype(np.float32)
    rgb = mix(rgb, np.broadcast_to(np.array([0.78, 0.76, 0.70], np.float32), rgb.shape).copy(), perl * 0.9)
    f2, ids2 = cellular(S, S, 40, seed + 11)
    bark = ((f2 < 0.30) & (ids2 < 0.25)).astype(np.float32)
    rgb = mix(rgb, np.broadcast_to(np.array([0.16, 0.09, 0.045], np.float32), rgb.shape).copy(), bark * 0.8)
    col = np.empty((S, S, 4), np.float32)
    col[..., :3] = np.clip(rgb, 0, 1)
    col[..., 3] = 1
    hm = blur(0.3 * n1 + 0.7 * n2 + 0.4 * perl + 0.3 * bark, 1)
    return col, normal_from_height(hm, 7.0)


PISTIL_STAGE_COLORS = {  # per tier, per stage (1..7): rgb
    1: [(1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 1, 1), (0.97, 0.96, 0.90), (0.93, 0.86, 0.66), (0.86, 0.66, 0.38)],
    2: [(1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 1, 1), (0.98, 0.96, 0.90), (0.98, 0.78, 0.50), (0.90, 0.52, 0.20)],
    3: [(1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 1, 1), (0.98, 0.97, 0.92), (0.98, 0.72, 0.40), (0.92, 0.44, 0.12)],
    4: [(1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 1, 1), (0.99, 0.97, 0.93), (1.00, 0.68, 0.32), (0.95, 0.38, 0.08)],
}


def pistil_palette():
    """7 columns (stages) x 4 rows (tiers), 16px cells"""
    c = 16
    img = np.ones((4 * c, 7 * c, 4), np.float32)
    for t in range(1, 5):
        for s in range(7):
            img[(t - 1) * c:t * c, s * c:(s + 1) * c, :3] = PISTIL_STAGE_COLORS[t][s]
    return img
