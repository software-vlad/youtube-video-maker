#!/usr/bin/env python3
"""
76 SECONDS OVER FLORIDA — Flight N722BD (Learjet 60)
3D Educational Aviation & Aerodynamics Documentary Generator
------------------------------------------------------------
Generates a self-contained 3D animated MP4 (with procedural soundtrack if ffmpeg
is available) visualizing the verified timeline, convective weather, aerodynamics,
structural overload, and NTSB investigation (ERA27MA026) of the Nov 1, 2026
Palm Beach County Learjet 60 accident — respectfully, accurately, and visually.

Dependencies: numpy, opencv-python, pillow (optional: ffmpeg on PATH for audio)
Usage:
    python learjet_n722bd_story.py
    python learjet_n722bd_story.py --res 1920x1080 --fps 30 --output n722bd_hd.mp4
    python learjet_n722bd_story.py --preview
"""

import os, sys, time, math, wave, shutil, argparse, subprocess
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

_FONTS = {}

def get_font(sz, mono=False):
    k = (int(sz), bool(mono))
    if k in _FONTS:
        return _FONTS[k]
    paths = [
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "C:/Windows/Fonts/consolab.ttf",
        "/System/Library/Fonts/Menlo.ttc",
    ] if mono else [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    font = None
    for p in paths:
        if os.path.exists(p):
            try:
                font = ImageFont.truetype(p, max(8, int(sz)))
                break
            except Exception:
                pass
    _FONTS[k] = font or ImageFont.load_default()
    return _FONTS[k]

def text_sz(draw, txt, font):
    bb = draw.textbbox((0, 0), txt, font=font)
    return bb[2] - bb[0], bb[3] - bb[1]

def ease_io(t):
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)

def ease_out(t):
    return 1.0 - (1.0 - float(np.clip(t, 0.0, 1.0))) ** 3

def lerp(a, b, t):
    return a + (b - a) * np.clip(t, 0.0, 1.0)

def euler_rot(p, y, r):
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    cr, sr = math.cos(r), math.sin(r)
    Rr = np.array([[cr, sr, 0], [-sr, cr, 0], [0, 0, 1]], np.float32)
    Rp = np.array([[1, 0, 0], [0, cp, sp], [0, -sp, cp]], np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
    return Ry @ Rp @ Rr

def look_at_R(cam, tgt, up=np.array([0.0, 1.0, 0.0], np.float32)):
    fwd = np.asarray(tgt, np.float32) - np.asarray(cam, np.float32)
    fwd /= (np.linalg.norm(fwd) + 1e-8)
    right = np.cross(up, fwd)
    if np.linalg.norm(right) < 1e-4:
        right = np.array([1.0, 0.0, 0.0], np.float32)
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(fwd, right), fwd], 0).astype(np.float32)

def make_sky_bg(W, H, top_rgb, mid_rgb, hor_rgb, bot_rgb, hor_y=0.58):
    y = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    bg = np.zeros((H, 3), np.float32)
    t1 = np.clip(y / max(hor_y * 0.65, 0.01), 0, 1)
    t2 = np.clip((y - hor_y * 0.65) / max(hor_y * 0.35, 0.01), 0, 1)
    t3 = np.clip((y - hor_y) / max(1.0 - hor_y, 0.01), 0, 1)
    m1 = y[:, 0] < hor_y * 0.65
    m2 = (y[:, 0] >= hor_y * 0.65) & (y[:, 0] < hor_y)
    m3 = y[:, 0] >= hor_y
    top, mid, hor, bot = [np.array(c, np.float32)[::-1] for c in (top_rgb, mid_rgb, hor_rgb, bot_rgb)]
    bg[m1] = top * (1 - t1[m1]) + mid * t1[m1]
    bg[m2] = mid * (1 - t2[m2]) + hor * t2[m2]
    bg[m3] = hor * (1 - t3[m3]) + bot * t3[m3]
    out = np.repeat(np.clip(bg[:, None, :], 0, 255).astype(np.uint8), W, axis=1)
    Yg, Xg = np.ogrid[:H, :W]
    nx, ny = (Xg - W * 0.5) / (W * 0.5), (Yg - H * 0.5) / (H * 0.5)
    vig = np.clip(1.0 - 0.25 * (nx**2 + ny**2), 0.72, 1.0)[:, :, None]
    return np.clip(out.astype(np.float32) * vig, 0, 255).astype(np.uint8)

# ==============================================================================
# 3D MESH & ASSET LIBRARY
# ==============================================================================
def ensure_outward(V, F, piv=None):
    p = V.mean(0) if piv is None else piv
    if np.sum((V[F[:, 0]] - p) * np.cross(V[F[:, 1]] - p, V[F[:, 2]] - p)) < 0:
        F = F[:, [0, 2, 1]]
    return F

def build_loft(rings, col_fn, cap0=True, cap1=True):
    V = np.vstack(rings).astype(np.float32)
    ns, nr = len(rings[0]), len(rings)
    F, C, M = [], [], []
    for i in range(nr - 1):
        for j in range(ns):
            j2 = (j + 1) % ns
            a, b, d, e = i * ns + j, i * ns + j2, (i + 1) * ns + j, (i + 1) * ns + j2
            col, mat = col_fn(i, j, nr - 1, ns)
            F.extend([[a, b, d], [b, e, d]])
            C.extend([col, col])
            M.extend([mat, mat])
    if cap0:
        ci = len(V)
        V = np.vstack([V, rings[0].mean(0, keepdims=True).astype(np.float32)])
        col, mat = col_fn(0, 0, nr - 1, ns)
        for j in range(ns):
            F.append([ci, (j + 1) % ns, j]); C.append(col); M.append(mat)
    if cap1:
        ci = len(V)
        base = (nr - 1) * ns
        V = np.vstack([V, rings[-1].mean(0, keepdims=True).astype(np.float32)])
        col, mat = col_fn(nr - 2, 0, nr - 1, ns)
        for j in range(ns):
            F.append([ci, base + j, base + (j + 1) % ns]); C.append(col); M.append(mat)
    return V, ensure_outward(V, np.array(F, np.int32)), np.array(C, np.float32), np.array(M, np.int32)

def airfoil_pts(ch, th, cam=0.015, nh=7):
    t = np.linspace(0, 1, nh)
    yt = 5 * th * ch * (0.2969 * np.sqrt(t + 1e-6) - 0.1260 * t - 0.3516 * t**2 + 0.2843 * t**3 - 0.1036 * t**4)
    yc = cam * ch * 4 * t * (1 - t)
    return np.concatenate([(0.5 - t) * ch, (0.5 - t[::-1][1:-1]) * ch]), np.concatenate([yc + yt, yc[::-1][1:-1] - yt[::-1][1:-1]])

def make_box(cx, cy, cz, sx, sy, sz, col, mat=0):
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    V = np.array([[cx+dx, cy+dy, cz+dz] for dz in (-hz, hz) for dy, dx in ((-hy,-hx),(-hy,hx),(hy,hx),(hy,-hx))], np.float32)
    F = ensure_outward(V, np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[3,7,6],[3,6,2],[0,4,7],[0,7,3],[1,2,6],[1,6,5]], np.int32), np.array([cx,cy,cz], np.float32))
    return V, F, np.tile(np.array(col, np.float32), (len(F), 1)), np.full(len(F), mat, np.int32)

def make_cyl(p0, p1, r0, r1, ns, col, mat=0):
    p0, p1 = np.asarray(p0, np.float32), np.asarray(p1, np.float32)
    u = (p1 - p0) / (np.linalg.norm(p1 - p0) + 1e-8)
    ref = np.array([0, 1, 0], np.float32) if abs(u[1]) < 0.9 else np.array([1, 0, 0], np.float32)
    t1 = np.cross(ref, u); t1 /= np.linalg.norm(t1)
    t2 = np.cross(u, t1)
    ang = np.linspace(0, 2 * np.pi, ns, endpoint=False)
    V = np.vstack([
        p0 + r0 * (np.cos(ang)[:, None] * t1 + np.sin(ang)[:, None] * t2),
        p1 + r1 * (np.cos(ang)[:, None] * t1 + np.sin(ang)[:, None] * t2),
        p0[None, :], p1[None, :],
    ]).astype(np.float32)
    c0, c1, F = 2 * ns, 2 * ns + 1, []
    for j in range(ns):
        j2 = (j + 1) % ns
        F.extend([[j, j2, ns + j], [j2, ns + j2, ns + j], [c0, j2, j], [c1, ns + j, ns + j2]])
    F = ensure_outward(V, np.array(F, np.int32), (p0 + p1) * 0.5)
    return V, F, np.tile(np.array(col, np.float32), (len(F), 1)), np.full(len(F), mat, np.int32)

def merge_parts(plist):
    vs, fs, cs, ms, off = [], [], [], [], 0
    for V, F, C, M in plist:
        vs.append(V); fs.append(F + off); cs.append(C); ms.append(M); off += len(V)
    return np.vstack(vs), np.vstack(fs), np.vstack(cs), np.concatenate(ms)

def build_learjet_60():
    parts, th = {}, np.linspace(0, 2 * np.pi, 24, endpoint=False)
    prof = [(-8.9,.05,.05,.28),(-7.6,.22,.24,.24),(-5.8,.48,.52,.16),(-3.6,.78,.82,.06),(-1.4,.90,.94,0),(.8,.90,.94,0),
            (2.8,.90,.94,0),(4.6,.86,.90,-.02),(5.9,.74,.78,-.08),(6.8,.56,.56,-.18),(7.7,.36,.36,-.28),(8.5,.18,.18,-.35),(9.0,.03,.03,-.39)]
    rings = [np.stack([rx*np.cos(th), ry*np.sin(th)+yo, np.full_like(th, z)], 1) for z, rx, ry, yo in prof]
    def fcol(i, j, ni, nj):
        sy = np.sin(2 * np.pi * j / nj)
        if i >= ni - 2: return ([52, 60, 76], 4)
        if i in (8, 9) and 0.14 < sy < 0.94: return ([28, 82, 136], 3)
        if 3 <= i <= 7 and 0.09 < sy < 0.36: return ([20, 52, 88], 3)
        if -0.13 < sy <= 0.09 and 1 <= i <= 9: return ([26, 54, 114], 1)
        if -0.21 < sy <= -0.13 and 1 <= i <= 8: return ([224, 178, 66], 2)
        return ([196, 206, 220], 0) if sy < -0.35 else ([244, 248, 255], 0)
    parts['fuselage'] = build_loft(rings, fcol)

    for side, sgn in (('R', 1.0), ('L', -1.0)):
        wst = [(0.79*sgn,-.43,.32,3.05,.12,0),(2.40*sgn,-.34,-.15,2.42,.11,0),(4.40*sgn,-.22,-.78,1.75,.10,0),
               (6.18*sgn,-.11,-1.35,1.15,.09,0),(6.42*sgn,.08,-1.55,.98,.08,.60*sgn),(6.72*sgn,.76,-1.98,.52,.07,1.25*sgn)]
        wr = [np.stack([x - ya*np.sin(tl), y0 + ya*np.cos(tl), za + z0], 1) for x, y0, z0, ch, thk, tl in wst for za, ya in [airfoil_pts(ch, thk, nh=7)]]
        parts[f'wing_{side}'] = build_loft(wr, lambda i,j,ni,nj: ([30,56,118],1) if i>=ni-2 else (([215,225,238],4) if j in (0,nj-1) else ([240,245,252],0)))
        za, ya = airfoil_pts(0.46, 0.08, 0, 5)
        parts[f'aileron_{side}'] = build_loft([np.stack([np.full_like(za, x), ya+y0, za+z0], 1) for x, y0, z0 in [(4.2*sgn,-.22,-1.55),(6.05*sgn,-.12,-1.88)]], lambda i,j,ni,nj: ([220,175,68],2))
        et = np.linspace(0, 2*np.pi, 16, endpoint=False)
        er = [np.stack([1.34*sgn + r*np.cos(et), 0.36 + r*np.sin(et), np.full_like(et, z)], 1) for z, r in [(-6.28,.27),(-5.8,.37),(-4.7,.43),(-3.5,.42),(-3.02,.35)]]
        parts[f'engine_{side}'] = build_loft(er, lambda i,j,ni,nj: ([218,226,238],4) if i==ni-1 else (([255,130,45],6) if i==0 else (([28,52,108],1) if abs(np.sin(2*np.pi*j/nj))<.24 else ([238,243,250],0))))
        zp, yp = airfoil_pts(2.15, 0.10, 0, 5)
        parts[f'pylon_{side}'] = build_loft([np.stack([np.full_like(zp, x0), yp*0.45+0.34, zp-4.7], 1) for x0 in [0.68*sgn, 1.28*sgn]], lambda i,j,ni,nj: ([225,232,242],0))
        dfr = [np.stack([0.24*sgn + d*0.56*sgn + xa*0.7, -0.05 - d*0.80 + xa*0.5*sgn, za - 7.1 - d*0.8], 1) for d in (0.0, 0.72) for za, xa in [airfoil_pts(1.80-0.78*d, 0.06, 0, 5)]]
        parts[f'ventral_{side}'] = build_loft(dfr, lambda i,j,ni,nj: ([28,52,108],1))
        hr = [np.stack([np.full_like(za, x), ya+3.58, za+z0], 1) for x, z0, ch in [(0.08*sgn,-7.85,1.05),(1.35*sgn,-8.25,0.82),(2.55*sgn,-8.65,0.56)] for za, ya in [airfoil_pts(ch, 0.09, 0, 5)]]
        parts[f'hstab_{side}'] = build_loft(hr, lambda i,j,ni,nj: ([242,246,254],0))
        pt = np.linspace(0, 2*np.pi, 8, endpoint=False)
        parts[f'pitot_{side}'] = build_loft([
            np.stack([0.38*sgn+.03*np.cos(pt), -.34+.03*np.sin(pt), np.full_like(pt, 7.65)], 1),
            np.stack([0.44*sgn+.025*np.cos(pt), -.34+.025*np.sin(pt), np.full_like(pt, 8.20)], 1),
        ], lambda i,j,ni,nj: ([220,232,246],4))

    vr = [np.stack([xa, np.full_like(za, y), za+z0], 1) for y, z0, ch, thk in [(0.72,-6.1,2.75,.10),(2.15,-7.1,2.02,.09),(3.62,-8.1,1.38,.08)] for za, xa in [airfoil_pts(ch, thk, 0, 6)]]
    parts['vstab'] = build_loft(vr, lambda i,j,ni,nj: ([28,52,108],1) if i==ni-1 else ([240,245,252],0))
    parts['elev_L_chunks'] = [
        build_loft([np.stack([np.full_like(za, x), ya+3.58, za+zc], 1) for x, zc, ch in [(x0,z0,.44-idx*.04),(x1,z1,.40-idx*.04)] for za, ya in [airfoil_pts(ch,.08,0,5)]], lambda i,j,ni,nj: ([235,240,248],7))
        for idx, (x0,x1,z0,z1) in enumerate([(-.10,-.90,-8.35,-8.62),(-.90,-1.72,-8.62,-8.90),(-1.72,-2.50,-8.90,-9.18)])
    ]
    parts['elev_R'] = build_loft([np.stack([np.full_like(za, x), ya+3.58, za+zc], 1) for x, zc, ch in [(.10,-8.35,.44),(2.50,-9.18,.32)] for za, ya in [airfoil_pts(ch,.08,0,5)]], lambda i,j,ni,nj: ([235,240,248],8))
    parts['xray_fuel'] = make_box(0, -.35, -.3, 4.2, .22, 1.35, (40,225,255), 9)
    parts['xray_jackscrew'] = make_cyl([0, 2.0, -7.2], [0, 3.55, -8.0], .11, .11, 8, (255,210,55), 9)
    parts['xray_cvr'] = make_box(0, .35, -6.5, .48, .38, .72, (255,110,30), 9)
    parts['xray_pitot_lines'] = make_cyl([0, -.25, 4.5], [0, -.34, 7.8], .07, .07, 8, (80,255,175), 9)
    return parts

def build_gulf_florida_map():
    nx, nz = 48, 34
    X, Z = np.meshgrid(np.linspace(-42, 42, nx), np.linspace(-28, 28, nz))
    Y = np.zeros_like(X)
    tx = (X < -10) & (Z > 0.35*(X+10)+1.0)
    gn = (X >= -10) & (X < 8) & (Z > 10.0 - 0.15*(X+10))
    fl = (X >= 4.5) & (X <= 13.5 - 0.12*(10-Z)) & (Z <= 12) & (Z >= -11.5) & ((X-(9.5-0.12*Z))**2/14.0 + (Z/24.0)**2 < 1.0)
    b1, b2 = ((X-24.5)**2/4.5 + (Z+7.5)**2/14.0) < 1.0, ((X-31.0)**2/3.0 + (Z+11.0)**2/8.0) < 1.0
    land = tx | gn | fl | b1 | b2
    Y[land] = 0.8 + 0.45 * np.sin(X[land]*0.3) * np.cos(Z[land]*0.3)
    Y[fl] = 0.78 + 0.25 * np.cos((X[fl]-9)*0.5)
    lake = ((X-9.2)**2/1.8 + (Z+5.8)**2/2.2) < 1.0
    Y[lake] = 0.15
    V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1).astype(np.float32)
    F, C = [], []
    for iz in range(nz - 1):
        for ix in range(nx - 1):
            a = iz * nx + ix; b, c, d = a + 1, a + nx, a + nx + 1
            col = [26,98,175] if lake[iz,ix] else (([46,118,102] if (ix+iz)%2==0 else [38,102,90]) if (land[iz,ix] or land[iz,ix+1] or land[iz+1,ix]) else ([16,42,78] if (ix%4==0 or iz%4==0) else [10,26,54]))
            F.extend([[a, c, b], [b, c, d]]); C.extend([col, col])
    return V, np.array(F, np.int32), np.array(C, np.float32), np.zeros(len(F), np.int32)

def build_airfoil_tunnel_wing():
    za, ya = airfoil_pts(4.6, 0.14, 0.03, 12)
    wing = build_loft([np.stack([np.full_like(za, x), ya, za], 1) for x in np.linspace(-3.4, 3.4, 7)],
                      lambda i,j,ni,nj: ([225,236,252],4) if j in (0,1,nj-1) else ([202,215,235],0))
    rng = np.random.default_rng(42)
    ice = [make_box(x, (rng.random()-.5)*.28, 2.38 + (0.36+0.26*rng.random())*.25, 0.36, 0.24+0.14*rng.random(), 0.48, (190,242,255), 3) for x in np.linspace(-3.1, 3.1, 18)]
    return wing, merge_parts(ice)

def build_pitot_probe():
    return merge_parts([
        make_box(-1.6, 0, 0, .25, 2.4, 3.2, (220,230,244), 0),
        make_cyl([-1.5,-.1,-.3], [-.2,0,.1], .22, .16, 12, (200,215,235), 4),
        make_cyl([-.2,0,-.8], [-.2,0,2.4], .18, .15, 16, (222,235,250), 4),
        make_cyl([-.2,0,2.4], [-.2,0,3.05], .15, .08, 16, (238,245,255), 4),
        make_cyl([-.2,0,3.02], [-.2,0,3.10], .055, .055, 12, (40,210,255), 6),
    ])

def build_cockpit_interior():
    hull = merge_parts([
        make_box(-1.35,.7,1.85,.14,1.35,.18,(62,72,92)), make_box(1.35,.7,1.85,.14,1.35,.18,(62,72,92)),
        make_box(0,.72,2.05,.09,1.30,.12,(66,78,96)), make_box(0,1.35,1.92,2.95,.16,.35,(55,64,82)),
        make_box(0,-.15,1.78,2.95,.16,.85,(58,68,86)), make_box(-.55,-.09,1.35,.22,.07,.06,(255,65,50),6),
        make_box(.55,-.09,1.35,.22,.07,.06,(255,185,45),6), make_box(0,-.68,1.55,2.85,.95,.35,(68,78,96)),
        make_box(0,-.95,1.15,.56,.65,.95,(76,86,104)), make_cyl([-.12,-.62,1.15],[-.12,-.40,1.25],.04,.04,8,(215,225,240),4),
        make_cyl([.12,-.62,1.15],[.12,-.40,1.25],.04,.04,8,(215,225,240),4), make_box(-.78,-.52,1.36,.58,.46,.04,(35,145,235),9),
        make_box(0,-.50,1.36,.48,.44,.04,(40,195,155),9), make_box(.78,-.52,1.36,.58,.46,.04,(35,145,235),9),
    ])
    yoke = merge_parts([make_box(0,0,0,.54,.09,.07,(58,66,80)), make_box(-.25,.12,0,.08,.28,.07,(48,56,68)),
                        make_box(.25,.12,0,.08,.28,.07,(48,56,68)), make_box(0,-.02,.02,.18,.10,.08,(235,190,72),2)])
    return hull, yoke

def build_greenacres_corridor():
    nx, nz = 24, 24
    xs, zs = np.linspace(-60, 60, nx), np.linspace(-60, 120, nz)
    X, Z = np.meshgrid(xs, zs)
    V = np.stack([X.ravel(), np.zeros_like(X).ravel(), Z.ravel()], 1).astype(np.float32)
    F, C = [], []
    for iz in range(nz - 1):
        for ix in range(nx - 1):
            a = iz * nx + ix; b, c, d = a + 1, a + nx, a + nx + 1
            xc, zc = 0.5*(xs[ix]+xs[ix+1]), 0.5*(zs[iz]+zs[iz+1])
            col = [48,54,68] if (abs(xc)<4.5 or abs(zc-35.0)<3.8) else ([22,50,48] if (ix+iz)%2==0 else [18,42,42])
            F.extend([[a, c, b], [b, c, d]]); C.extend([col, col])
    parts = [(V, np.array(F, np.int32), np.array(C, np.float32), np.zeros(len(F), np.int32))]
    rng = np.random.default_rng(7)
    for z in np.linspace(-10, 100, 14):
        for sgn in (-1.0, 1.0):
            tx = sgn * (6.5 + rng.random() * 2.0)
            parts.extend([make_cyl([tx,0,z],[tx,5.2,z],.35,.20,6,(115,86,58)), make_cyl([tx,5.0,z],[tx,7.2,z],2.2,.15,7,(42,150,78)),
                          make_cyl([sgn*5,0,z],[sgn*5,4.8,z],.10,.08,6,(165,180,200),4), make_box(sgn*4.7,4.85,z,.7,.25,.3,(255,225,140),6)])
            if rng.random() > 0.35:
                bh = 3.0 + rng.random() * 5.0
                parts.append(make_box(sgn*(16+rng.random()*14), bh*.5, z+3, 7.5, bh, 8.5, (58,74,98)))
    car = merge_parts([make_box(0,.7,0,2.0,.9,4.2,(62,130,210)), make_box(0,1.35,-.2,1.65,.65,2.1,(40,92,150),3),
                       make_box(-.7,.6,2.12,.35,.22,.08,(255,245,195),6), make_box(.7,.6,2.12,.35,.22,.08,(255,245,195),6)])
    return merge_parts(parts), car

def build_cvr_black_box():
    return {
        'shell': merge_parts([make_box(0,0,0,2.1,1.55,3.2,(255,96,24)), make_box(0,0,.85,2.14,.32,.45,(245,248,255))]),
        'front': merge_parts([make_box(0,0,1.72,2.0,1.45,.28,(220,82,24),4), make_cyl([0,.25,1.85],[0,.25,2.55],.26,.24,14,(210,222,236),4)]),
        'csmu': make_cyl([0,0,-.3],[0,0,.9],.56,.56,16,(255,180,48),6),
        'chip': make_box(0,0,.3,.72,.72,.95,(45,235,255),9),
    }

# ==============================================================================
# FAST VECTORIZED 3D RENDERER WITH BLOOM & X-RAY
# ==============================================================================
class Engine3D:
    def __init__(self, W, H, fov=850.0):
        self.W, self.H, self.fov = W, H, fov
        self.reset()

    def reset(self):
        self.verts, self.faces, self.cols, self.mats, self.v_off, self.lines, self.spheres = [], [], [], [], 0, [], []

    def add_mesh(self, V, F, C, M, xform_R=None, xform_T=None, scale=1.0, override_col=None):
        vv = V * scale
        if xform_R is not None: vv = vv @ xform_R.T
        if xform_T is not None: vv = vv + np.asarray(xform_T, np.float32)
        self.verts.append(vv.astype(np.float32))
        self.faces.append(F.astype(np.int32) + self.v_off)
        self.cols.append(C.copy() if override_col is None else np.tile(np.array(override_col, np.float32), (len(F), 1)))
        self.mats.append(M.copy())
        self.v_off += len(vv)

    def add_line(self, p0, p1, rgb, th=2, glow=True):
        self.lines.append((np.asarray(p0, np.float32), np.asarray(p1, np.float32), rgb, th, glow))

    def add_arrow(self, s, e, rgb, th=4, head_len=0.85):
        s, e = np.asarray(s, np.float32), np.asarray(e, np.float32)
        d = e - s; L = np.linalg.norm(d)
        if L < 1e-4: return
        u = d / L; ref = np.array([0,1,0], np.float32) if abs(u[1]) < 0.9 else np.array([1,0,0], np.float32)
        p1 = np.cross(u, ref); p1 /= np.linalg.norm(p1); p2 = np.cross(u, p1)
        self.add_line(s, e, rgb, th, True)
        hl = min(head_len, L * 0.45); base = e - u * hl
        for a in (0.0, 1.57, 3.14, 4.71):
            self.add_line(e, base + (math.cos(a)*p1 + math.sin(a)*p2)*(hl*0.42), rgb, max(2, th-1), True)

    def add_sphere(self, center, radius, rgb, alpha=0.55, glow=False, layer='auto'):
        self.spheres.append((np.asarray(center, np.float32), float(radius), rgb, float(alpha), glow, layer))

    def project(self, pt, cam_pos, R_cam):
        p = (np.asarray(pt, np.float32) - cam_pos) @ R_cam.T
        if p[2] <= 0.2: return None
        iz = self.fov / p[2]
        return (int(p[0]*iz + self.W*0.5), int(-p[1]*iz + self.H*0.5), float(p[2]))

    def _draw_spheres(self, img, glow, items):
        for depth, cp, rad, rgb, alp, is_g in items:
            iz = self.fov / depth
            px, py, pr = int(cp[0]*iz + self.W*0.5), int(-cp[1]*iz + self.H*0.5), max(1, min(self.W, int(rad*iz)))
            if -pr < px < self.W + pr and -pr < py < self.H + pr:
                bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
                if is_g:
                    cv2.circle(glow, (px//2, py//2), max(1, pr//2), bgr, -1, cv2.LINE_AA)
                    cv2.circle(img, (px, py), max(1, pr//3), tuple(min(255, c+65) for c in bgr), -1, cv2.LINE_AA)
                else:
                    x0, y0, x1, y1 = max(0, px-pr), max(0, py-pr), min(self.W, px+pr), min(self.H, py+pr)
                    if x1 > x0 and y1 > y0:
                        patch = img[y0:y1, x0:x1].copy()
                        cv2.circle(patch, (px-x0, py-y0), pr, bgr, -1, cv2.LINE_AA)
                        cv2.addWeighted(patch, alp, img[y0:y1, x0:x1], 1.0 - alp, 0, img[y0:y1, x0:x1])

    def render(self, bg_img, cam_pos, R_cam, light_dir=np.array([0.55, 0.72, -0.42], np.float32),
               fog_rgb=(18, 28, 48), fog_dist=260.0, xray_alpha=0.0, cull_back=True, split_z=None, ambient=0.24):
        img = bg_img.copy()
        glow = np.zeros((self.H // 2, self.W // 2, 3), np.uint8)
        light_dir = light_dir / (np.linalg.norm(light_dir) + 1e-8)
        lc = light_dir @ R_cam.T

        back_sp, front_sp = [], []
        if self.spheres:
            zc = 1e9 if split_z is None else split_z
            for ctr, rad, rgb, alp, is_g, layer in self.spheres:
                cp = (ctr - cam_pos) @ R_cam.T
                if cp[2] > 0.35:
                    (front_sp if (layer=='front' or (layer=='auto' and split_z is not None and cp[2]<zc)) else back_sp).append((cp[2], cp, rad, rgb, alp, is_g))
            back_sp.sort(key=lambda x: -x[0]); front_sp.sort(key=lambda x: -x[0])
            self._draw_spheres(img, glow, back_sp)

        if self.verts:
            V, F, C, M = np.vstack(self.verts), np.vstack(self.faces), np.vstack(self.cols), np.concatenate(self.mats)
            tv = (V - cam_pos) @ R_cam.T
            v0, v1, v2 = tv[F[:, 0]], tv[F[:, 1]], tv[F[:, 2]]
            n = np.cross(v1 - v0, v2 - v0)
            nu = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-8)
            ctr = (v0 + v1 + v2) / 3.0; depths = ctr[:, 2]
            vd = -ctr / (np.linalg.norm(ctr, axis=1, keepdims=True) + 1e-8)
            mask = (depths > 0.35) & (v0[:, 2] > 0.2) & (v1[:, 2] > 0.2) & (v2[:, 2] > 0.2)
            if cull_back:
                mask &= (np.sum(nu * vd, axis=1) > -0.02)
            else:
                fl = np.sum(nu * vd, axis=1) < 0; nu[fl] *= -1
            idx = np.where(mask)[0]
            if len(idx) > 0:
                order = idx[np.argsort(-depths[idx])]
                iz = self.fov / np.maximum(tv[:, 2], 0.1)
                px, py = (tv[:, 0]*iz + self.W*0.5).astype(np.int32), (-tv[:, 1]*iz + self.H*0.5).astype(np.int32)
                ns, vs, ms, ds = nu[order], vd[order], M[order], depths[order]
                ndotl = np.clip(np.sum(ns * lc, axis=1), 0, 1)
                hemi = 0.5 + 0.5 * np.sum(ns * (np.array([0,1,0], np.float32) @ R_cam.T), axis=1)
                hv = lc + vs; hv /= (np.linalg.norm(hv, axis=1, keepdims=True) + 1e-8)
                ndoth = np.clip(np.sum(ns * hv, axis=1), 0, 1)
                fres = np.power(1.0 - np.clip(np.sum(ns * vs, axis=1), 0, 1), 2.6)
                spec = np.power(ndoth, 34.0) * 135.0
                gm, cm, em = (ms == 3), (ms == 4), (ms == 6) | (ms == 9) | (ms == 10)
                spec[gm], spec[cm] = np.power(ndoth[gm], 80.0)*230.0, np.power(ndoth[cm], 50.0)*210.0
                csel = C[order].copy()
                lit = csel * (ambient + 0.15*hemi[:, None] + 0.72*ndotl[:, None]) + spec[:, None]
                lit += np.array([75,130,195], np.float32) * (0.34 * fres[:, None])
                lit[gm] += np.array([40,115,175], np.float32) * fres[gm, None]
                lit[em] = csel[em] * 1.22
                ft = np.clip((ds - 35.0) / fog_dist, 0.0, 0.85)[:, None]
                sh = np.clip(lit * (1.0 - ft) + np.array(fog_rgb, np.float32) * ft, 0, 255).astype(np.uint8)
                tris = np.stack([np.stack([px[F[order,k]], py[F[order,k]]], 1) for k in range(3)], 1)
                vis = np.where((tris[:,:,0].max(1)>=0)&(tris[:,:,0].min(1)<self.W)&(tris[:,:,1].max(1)>=0)&(tris[:,:,1].min(1)<self.H))[0]
                if xray_alpha > 0.01:
                    solid = img.copy()
                    for k in vis:
                        if ms[k] != 9: cv2.fillConvexPoly(solid, tris[k], (int(sh[k,2]),int(sh[k,1]),int(sh[k,0])), cv2.LINE_8)
                    cv2.addWeighted(solid, 1.0 - xray_alpha, img, xray_alpha, 0, img)
                    for k in vis[::2]:
                        if ms[k] != 9: cv2.polylines(img, [tris[k]], True, (185,145,50), 1, cv2.LINE_AA)
                    for k in vis:
                        if ms[k] == 9:
                            bgr = (int(sh[k,2]),int(sh[k,1]),int(sh[k,0]))
                            cv2.fillConvexPoly(img, tris[k], bgr, cv2.LINE_8); cv2.fillConvexPoly(glow, tris[k]//2, bgr, cv2.LINE_8)
                else:
                    for k in vis:
                        bgr = (int(sh[k,2]),int(sh[k,1]),int(sh[k,0]))
                        cv2.fillConvexPoly(img, tris[k], bgr, cv2.LINE_8)
                        if em[k]: cv2.fillConvexPoly(glow, tris[k]//2, bgr, cv2.LINE_8)

        if front_sp: self._draw_spheres(img, glow, front_sp)
        for p0, p1, rgb, th, is_g in self.lines:
            c0, c1 = (p0 - cam_pos) @ R_cam.T, (p1 - cam_pos) @ R_cam.T
            if c0[2] < 0.25 and c1[2] < 0.25: continue
            if c0[2] < 0.25: c0 = c0 + (c1 - c0) * ((0.25 - c0[2]) / (c1[2] - c0[2] + 1e-8))
            elif c1[2] < 0.25: c1 = c1 + (c0 - c1) * ((0.25 - c1[2]) / (c0[2] - c1[2] + 1e-8))
            x0, y0 = int(c0[0]*self.fov/c0[2] + self.W*0.5), int(-c0[1]*self.fov/c0[2] + self.H*0.5)
            x1, y1 = int(c1[0]*self.fov/c1[2] + self.W*0.5), int(-c1[1]*self.fov/c1[2] + self.H*0.5)
            if (x0 < -self.W and x1 < -self.W) or (x0 > 2*self.W and x1 > 2*self.W): continue
            bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
            cv2.line(img, (x0, y0), (x1, y1), bgr, th, cv2.LINE_AA)
            if is_g: cv2.line(glow, (x0//2, y0//2), (x1//2, y1//2), bgr, max(1, th), cv2.LINE_AA)

        if glow.any():
            img = cv2.add(img, cv2.resize(cv2.GaussianBlur(glow, (0,0), 7.0, 7.0), (self.W, self.H), interpolation=cv2.INTER_LINEAR))
        return img

def add_learjet(eng, lj, Rb, pos, scale=1.0, ail=0.0, elv=0.0, broken=False, offs=None, rots=None, stress=0.0, xray=False, ice=0.0, tint=None):
    for name, val in lj.items():
        if name.startswith('xray_') and not xray: continue
        if name == 'elev_L_chunks':
            for i, (V, F, C, M) in enumerate(val):
                vv, cc, mm = V.copy(), C.copy(), M.copy()
                if stress > 0.01:
                    t = min(1.0, stress + i * 0.12)
                    cc[:] = lerp(cc, np.array([[255, 220*(1-t)+30, 40*(1-t)]], np.float32), min(1.0, stress*1.2))
                    if stress > 0.65: mm[:] = 10
                if broken and offs is not None:
                    ctr = vv.mean(0); vv = (vv - ctr) @ rots[i].T + ctr + offs[i]
                else:
                    piv = np.array([0, 3.58, -8.65], np.float32); vv = (vv - piv) @ euler_rot(elv, 0, 0).T + piv
                eng.add_mesh(vv, F, cc, mm, Rb, pos, scale, tint)
            continue
        V, F, C, M = val; vv, cc = V.copy(), C.copy()
        if name in ('aileron_R', 'aileron_L'):
            piv = np.array([0, -0.18, -1.70], np.float32)
            vv = (vv - piv) @ euler_rot(ail if name == 'aileron_R' else -ail, 0, 0).T + piv
        elif name == 'elev_R':
            piv = np.array([0, 3.58, -8.65], np.float32); vv = (vv - piv) @ euler_rot(elv, 0, 0).T + piv
        elif name == 'hstab_L' and stress > 0.2:
            t = min(1.0, stress * 0.85); cc[:] = lerp(cc, np.array([[255, 200*(1-t)+40, 50*(1-t)]], np.float32), t*0.85)
        eng.add_mesh(vv, F, cc, M, Rb, pos, scale, tint)
    if tint is None:
        for sx in (-6.72, 6.72):
            eng.add_sphere((np.array([sx,.76,-1.98],np.float32)*scale)@Rb.T+pos, .17*scale, (255,50,50) if sx<0 else (40,255,110), .9, True, 'front')
        for sx in (-1.34, 1.34):
            eng.add_sphere((np.array([sx,.36,-6.45],np.float32)*scale)@Rb.T+pos, .29*scale, (255,155,55), .85, True, 'front')
        if ice > 0.05:
            for sx in np.linspace(-5.5, 5.5, 12):
                if abs(sx) >= 0.9:
                    eng.add_sphere((np.array([sx,-.35+abs(sx)*.04,1.5-abs(sx)*.32],np.float32)*scale)@Rb.T+pos, (.08+.13*ice)*scale, (195,240,255), .7, True, 'front')

# ==============================================================================
# HUD & PFD OVERLAYS
# ==============================================================================
def draw_panel(img, x, y, w, h, accent=(45, 210, 255), alpha=0.72):
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, int(x)), max(0, int(y)), min(W, int(x+w)), min(H, int(y+h))
    if x1 <= x0 or y1 <= y0: return
    sub = img[y0:y1, x0:x1]
    cv2.addWeighted(np.full_like(sub, (22, 14, 8)), alpha, sub, 1.0 - alpha, 0, sub)
    cv2.rectangle(img, (x0, y0), (x1, y1), (75, 65, 55), 1, cv2.LINE_AA)
    cv2.line(img, (x0, y0), (x0, y1), (int(accent[2]), int(accent[1]), int(accent[0])), 3, cv2.LINE_AA)

def draw_roi_texts(img, x, y, w, h, items):
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, int(x)), max(0, int(y)), min(W, int(x+w)), min(H, int(y+h))
    if x1 <= x0 or y1 <= y0: return
    pil = Image.fromarray(cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for tx, ty, txt, font, col in items:
        d.text((int(tx - x0), int(ty - y0)), txt, font=font, fill=col)
    img[y0:y1, x0:x1] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

def draw_hud_chrome(img, idx, title, sub, clk, gp, accent=(45, 215, 255)):
    H, W = img.shape[:2]; s = W / 1280.0
    pw, ph, rw, rh = int(410*s), int(58*s), int(265*s), int(48*s)
    draw_panel(img, int(24*s), int(20*s), pw, ph, accent, 0.76)
    draw_panel(img, W - rw - int(24*s), int(20*s), rw, rh, accent, 0.76)
    by, bx0, bx1 = H - int(20*s), int(28*s), W - int(28*s)
    cv2.line(img, (bx0, by), (bx1, by), (55, 60, 72), max(2, int(3*s)), cv2.LINE_AA)
    px = int(lerp(bx0, bx1, gp))
    cv2.line(img, (bx0, by), (px, by), (int(accent[2]), int(accent[1]), int(accent[0])), max(2, int(4*s)), cv2.LINE_AA)
    cv2.circle(img, (px, by), max(3, int(5*s)), (255, 255, 255), -1, cv2.LINE_AA)
    ft, fs, fc = get_font(int(18*s)), get_font(int(12*s), True), get_font(int(15*s), True)
    draw_roi_texts(img, int(24*s), int(20*s), pw, ph, [(int(38*s), int(26*s), f"{idx:02d} // {title}", ft, (245,250,255)), (int(38*s), int(50*s), sub, fs, accent)])
    cw, _ = text_sz(ImageDraw.Draw(Image.new("RGB", (4, 4))), clk, fc)
    draw_roi_texts(img, W - rw - int(24*s), int(20*s), rw, rh, [(W - int(24*s) - (rw + cw)//2, int(34*s), clk, fc, (230,242,255))])
    return img, s

def draw_callout(img, pt, off, label, val="", accent=(45, 220, 255)):
    if pt is None: return img
    H, W = img.shape[:2]; s = W / 1280.0; px, py = pt[0], pt[1]
    if not (16 < px < W - 16 and 16 < py < H - 16): return img
    tx = int(np.clip(px + off[0]*s, int(100*s), W - int(240*s)))
    ty = int(np.clip(py + off[1]*s, int(92*s), H - int(78*s)))
    bgr = (int(accent[2]), int(accent[1]), int(accent[0]))
    cv2.circle(img, (px, py), int(10*s), bgr, 2, cv2.LINE_AA)
    cv2.circle(img, (px, py), 3, (255, 255, 255), -1, cv2.LINE_AA)
    mx = int(px + (tx - px) * 0.45)
    cv2.line(img, (px, py), (mx, ty), bgr, 2, cv2.LINE_AA)
    cv2.line(img, (mx, ty), (tx, ty), bgr, 2, cv2.LINE_AA)
    fl, fv = get_font(int(13*s)), get_font(int(11*s), True)
    tmp = ImageDraw.Draw(Image.new("RGB", (4, 4)))
    lw, _ = text_sz(tmp, label, fl); vw, _ = text_sz(tmp, val, fv) if val else (0, 0)
    bw, bh = max(lw, vw) + int(24*s), int((40 if val else 24)*s)
    bx = int(np.clip(tx if tx >= px else tx - bw, int(18*s), W - bw - int(18*s)))
    by0 = max(0, ty - bh // 2)
    draw_panel(img, bx, by0, bw, bh, accent, 0.80)
    items = [(bx + int(11*s), by0 + int(4*s), label, fl, (255,255,255))]
    if val: items.append((bx + int(11*s), by0 + int(21*s), val, fv, accent))
    draw_roi_texts(img, bx, by0, bw, bh, items)
    return img

def draw_pfd(img, pitch_deg, roll_deg, ias, mach, alt, vsi, warn=False):
    H, W = img.shape[:2]; s = W / 1280.0
    cx, cy, pw, ph = W // 2, int(H * 0.51), int(360*s), int(256*s)
    x0, y0 = cx - pw // 2, cy - ph // 2
    draw_panel(img, x0, y0, pw, ph, (255,70,60) if warn else (45,220,255), 0.70)
    ar = int(78*s)
    rx0, ry0, rx1, ry1 = max(0, cx-ar), max(0, cy-ar), min(W, cx+ar+1), min(H, cy+ar+1)
    roi = img[ry0:ry1, rx0:rx1]; lcx, lcy = cx - rx0, cy - ry0; layer = roi.copy()
    cv2.circle(layer, (lcx, lcy), ar, (125, 72, 34), -1)
    rr = math.radians(roll_deg); dx, dy = math.cos(rr), math.sin(rr); nx, ny = -dy, dx
    ps = pitch_deg * 2.1 * s; hx, hy = lcx - nx * ps, lcy - ny * ps
    poly = np.array([[int(hx-dx*220),int(hy-dy*220)],[int(hx+dx*220),int(hy+dy*220)],
                     [int(hx+dx*220+nx*240),int(hy+dy*220+ny*240)],[int(hx-dx*220+nx*240),int(hy-dy*220+ny*240)]], np.int32)
    cv2.fillPoly(layer, [poly], (36, 56, 102))
    cm = np.zeros(roi.shape[:2], np.uint8); cv2.circle(cm, (lcx, lcy), ar, 255, -1)
    roi[cm > 0] = cv2.addWeighted(layer, 0.78, roi, 0.22, 0)[cm > 0]
    cv2.circle(img, (cx, cy), ar, (210, 235, 255), 2, cv2.LINE_AA)
    cv2.line(img, (int(cx-nx*ps-dx*ar*.85), int(cy-ny*ps-dy*ar*.85)), (int(cx-nx*ps+dx*ar*.85), int(cy-ny*ps+dy*ar*.85)), (255,255,255), 2, cv2.LINE_AA)
    cv2.line(img, (cx-int(26*s), cy), (cx-int(8*s), cy), (50,240,255), 3, cv2.LINE_AA)
    cv2.line(img, (cx+int(8*s), cy), (cx+int(26*s), cy), (50,240,255), 3, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 3, (50,240,255), -1)
    fm, fb = get_font(int(13*s), True), get_font(int(16*s))
    tmp = ImageDraw.Draw(Image.new("RGB", (4, 4)))
    scol = (255,85,75) if mach > 0.81 else (85,245,195)
    vcol = (255,85,75) if vsi < -8000 else (180,235,255)
    astr, vstr, bstr = f"{int(alt):,}", f"{int(vsi):+,}", f"BANK {int(roll_deg)}°"
    aw, _ = text_sz(tmp, astr, fb); vw, _ = text_sz(tmp, vstr, fm); bw, _ = text_sz(tmp, bstr, fm)
    items = [
        (x0+int(12*s), cy-int(22*s), f"{int(ias)} KT", fb, scol), (x0+int(12*s), cy+int(4*s), f"M {mach:.2f}", fm, scol),
        (x0+pw-aw-int(12*s), cy-int(24*s), astr, fb, (245,250,255)), (x0+pw-vw-int(12*s), cy+int(4*s), vstr, fm, vcol),
        (cx - bw//2, y0+int(8*s), bstr, fm, (255,205,75)),
    ]
    if warn:
        wstr = "!! OVERSPEED / BANK !!"; ww, _ = text_sz(tmp, wstr, fb)
        items.append((cx - ww//2, y0+ph-int(28*s), wstr, fb, (255,75,65)))
    draw_roi_texts(img, x0, y0, pw, ph, items)
    return img

# ==============================================================================
# 10-SCENE DYNAMIC 3D ANIMATOR
# ==============================================================================
SCENES = [
    ("ROUTE & STORM CELL", 6.5), ("LEARJET 60 ANATOMY", 7.0), ("CONVECTIVE TRAP", 7.0),
    ("-47C ICE & COFFIN CORNER", 8.0), ("COCKPIT UPSET", 8.0), ("SPIRAL DIVE PHYSICS", 8.0),
    ("T-TAIL BREAKUP", 7.0), ("76 SECONDS TO GROUND", 6.0), ("NTSB FORENSIC MAP", 7.0),
    ("BLACK BOX & TRIBUTE", 7.5),
]
TOTAL_DURATION = sum(d for _, d in SCENES)

class StoryAnimator:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.eng = Engine3D(W, H, fov=850.0 * (W / 1280.0))
        self.lj = build_learjet_60()
        self.gulf_map = build_gulf_florida_map()
        self.wing_m, self.ice_m = build_airfoil_tunnel_wing()
        self.pitot_m = build_pitot_probe()
        self.ck_hull, self.ck_yoke = build_cockpit_interior()
        self.corr_map, self.dash_car = build_greenacres_corridor()
        self.cvr = build_cvr_black_box()
        self.puffs = [((3.5+10.5*(i/68.)**1.6 if i/68.>.65 else 4.5+2.5*math.sin(i/68.*4))*((0.25+0.75*((i*37%100)/100.))*math.cos(i*2.399)),
                       i/68., (3.5+10.5*(i/68.)**1.6 if i/68.>.65 else 4.5+2.5*math.sin(i/68.*4))*((0.25+0.75*((i*37%100)/100.))*math.sin(i*2.399)), 2.8+(i%4)*.85) for i in range(68)]
        tp = np.linspace(0, 1, 60)
        self.route = np.stack([lerp(-26,11.5,tp), 0.9+5.8*np.sin(np.pi*np.clip(tp*1.12,0,1))-1.4*np.maximum(0,tp-0.65), lerp(8.5,-6.2,tp)+2.4*np.sin(np.pi*tp)], 1).astype(np.float32)
        self.bg_space = make_sky_bg(W, H, (5,11,28), (12,26,54), (24,58,102), (7,14,30), 0.56)
        self.bg_hangar = make_sky_bg(W, H, (8,14,30), (16,28,56), (26,48,84), (9,14,26), 0.65)
        self.bg_storm = make_sky_bg(W, H, (10,16,34), (24,36,64), (52,62,92), (18,24,38), 0.60)
        self.bg_tunnel = make_sky_bg(W, H, (6,16,32), (12,32,60), (22,64,98), (9,18,32), 0.62)
        self.bg_dawn = make_sky_bg(W, H, (14,34,78), (40,88,152), (240,170,102), (38,50,74), 0.64)

    def render_frame(self, gt):
        acc = 0.0
        for i, (_, dur) in enumerate(SCENES):
            if gt <= acc + dur or i == len(SCENES) - 1:
                lt = float(np.clip((gt - acc) / dur, 0, 1))
                self.eng.reset()
                img = getattr(self, f"_scene_{i+1}")(lt, float(np.clip(gt / TOTAL_DURATION, 0, 1)))
                if lt < 0.035 and i > 0:
                    f = lt / 0.035
                    img = cv2.addWeighted(img, f, np.zeros_like(img), 1.0 - f, 0)
                return img
            acc += dur

    def _scene_1(self, t, gp):
        idx_f = t * (len(self.route)-1); i0 = min(len(self.route)-2, int(idx_f))
        jp = lerp(self.route[i0], self.route[i0+1], idx_f - i0)
        fw = self.route[i0+1] - self.route[i0]
        cam = jp + np.array([lerp(-18,-9,t), lerp(14,7.5,t), lerp(-18,12,t)], np.float32)
        Rc = look_at_R(cam, lerp(jp, np.array([10.5,3.8,-6.0], np.float32), 0.35*t))
        self.eng.add_mesh(*self.gulf_map)
        for k in range(i0 + 1):
            self.eng.add_line(self.route[k], self.route[k+1], (55,235,255) if k<42 else (255,165,50), 3, True)
            if k % 6 == 0: self.eng.add_line(self.route[k], [self.route[k][0], 0.8, self.route[k][2]], (35,135,195), 1, False)
        for wp in (self.route[0], np.array([7.5,.8,-6.5]), np.array([25.,.8,-7.8])):
            self.eng.add_line(wp, wp + np.array([0,2.2,0]), (55,235,255), 2, True)
            self.eng.add_sphere(wp + np.array([0,2.2,0]), 0.35, (55,235,255), 0.9, True, 'front')
        sc = np.array([11.2, 2.5, -6.0], np.float32); pulse = 0.7 + 0.3*math.sin(t*14)
        for h in np.linspace(1.0, 5.5 + 3.0*ease_io(t), 7):
            self.eng.add_sphere(sc + np.array([0, h*.8, 0]), 1.6 + 0.35*h, (205,58,80), 0.38*pulse, True, 'front')
        add_learjet(self.eng, self.lj, euler_rot(math.atan2(fw[1], math.hypot(fw[0],fw[2])), math.atan2(fw[0],fw[2]), -0.15*math.sin(t*4)), jp, 0.32)
        ap, sp = self.eng.project(self.route[0]+np.array([0,2.2,0]), cam, Rc), self.eng.project(sc+np.array([0,4.5,0]), cam, Rc)
        img = self.eng.render(self.bg_space, cam, Rc, fog_rgb=(8,16,36), fog_dist=180.0, cull_back=False)
        img = draw_callout(img, ap, (-110,-55), "AUSTIN (AUS)", "DEP 15:37 UTC", (55,225,255))
        img = draw_callout(img, sp, (-165,-75), "SUPERCELL GROWING", "TOP 48,300 FT", (255,85,75))
        img, _ = draw_hud_chrome(img, 1, "FLIGHT N722BD · ROUTE", f"AUS -> BAHAMAS · FL{int(lerp(41000,35000,np.clip((t-.55)/.45,0,1)))//100}", "15:37 -> 17:35 UTC", gp)
        return img

    def _scene_2(self, t, gp):
        ang, dist = t*2.1*math.pi + 0.6, lerp(18.5, 13.5, math.sin(t*math.pi))
        cam = np.array([dist*math.sin(ang), 3.6+2.8*math.sin(t*3), dist*math.cos(ang)], np.float32)
        Rc = look_at_R(cam, np.array([0, 0.8, lerp(0, -3.5, ease_io(max(0,t-0.5)*2))], np.float32))
        for gx in range(-18, 19, 3):
            self.eng.add_line([gx,-3.2,-18],[gx,-3.2,18],(26,76,125),1,False); self.eng.add_line([-18,-3.2,gx],[18,-3.2,gx],(26,76,125),1,False)
        sz = lerp(9.5, -9.5, (t*1.4)%1.0)
        rp = [[3.8*math.cos(a), 3.8*math.sin(a)+0.5, sz] for a in np.linspace(0, 2*math.pi, 25)]
        for k in range(24): self.eng.add_line(rp[k], rp[k+1], (45,240,255), 3, True)
        xa = 0.65 * math.sin(np.clip((t-0.15)/0.75, 0, 1)*math.pi)
        add_learjet(self.eng, self.lj, euler_rot(0.05, 0, 0.12*math.sin(t*3)), np.zeros(3, np.float32), ail=0.38*math.sin(t*10), elv=0.28*math.cos(t*8), xray=(xa>0.1))
        tp, pp, cp, ep = [self.eng.project(p, cam, Rc) for p in ([-1.4,3.6,-8.6],[0.44,-0.34,8.2],[0,0.35,-6.5],[1.34,0.36,-4.5])]
        img = self.eng.render(self.bg_hangar, cam, Rc, xray_alpha=xa)
        img = draw_callout(img, tp, (-150,-75), "T-TAIL & ELEVATORS", "PITCH CONTROL", (255,195,55))
        img = draw_callout(img, pp, (85,50), "PITOT PROBES", "AIRSPEED SENSORS", (55,230,255))
        img = draw_callout(img, cp, (-155,65), "ORANGE CVR", "AFT BLACK BOX", (255,120,40)) if xa>0.2 else draw_callout(img, ep, (105,-50), "PW305A TURBOFANS", "2 CREW · 7 PAX", (85,240,180))
        img, _ = draw_hud_chrome(img, 2, "AIRCRAFT ANATOMY · N722BD", "LEARJET 60 · X-RAY TELEMETRY", "1,300+ HR FO · CAPT", gp)
        return img

    def _scene_3(self, t, gp):
        jp = np.array([0.0, 0.65*math.sin(t*17)+0.35*math.cos(t*29), lerp(-26,10,t)], np.float32)
        ca = lerp(0.75, 2.35, ease_io(t))
        cam = jp + np.array([16.5*math.sin(ca), lerp(3.0,-2.8,t), 16.5*math.cos(ca)], np.float32)
        Rc = look_at_R(cam, jp + np.array([1.5, 2.8*t, 6.0], np.float32))
        for ay, col in ((0.0,(55,220,255)), (3.2,(120,255,170))):
            for gx in (-22, 22): self.eng.add_line([gx,ay,-35],[gx,ay,45],col,1,False)
            for gz in range(-30, 45, 15): self.eng.add_line([-22,ay,gz],[22,ay,gz],col,1,False)
        sb, sh = np.array([4.0,-4.0,24.0], np.float32), lerp(10.0, 26.0, ease_io(t))
        for px, hf, pz, pr in self.puffs:
            ic = (hf < 0.72) and (math.hypot(px, pz) < 5.5)
            self.eng.add_sphere(sb + np.array([px, hf*sh, pz], np.float32), pr*lerp(.75,1.35,hf), (195,52,98) if ic else (125,138,168), 0.45 if ic else 0.36, ic, 'auto')
        if int(t*18)%4 == 0 or int(t*23)%6 == 0:
            pts = [[sb[0]+math.sin(t*41)*4, sb[1]+sh*0.85, sb[2]+math.cos(t*37)*3]]
            for k in range(6): pts.append([pts[-1][0]+math.sin(k*7+t*50)*1.8, pts[-1][1]-sh*.13, pts[-1][2]+math.cos(k*5+t*40)*1.5])
            for k in range(6): self.eng.add_line(pts[k], pts[k+1], (205,245,255), 3, True)
        add_learjet(self.eng, self.lj, euler_rot(0.08*math.sin(t*11)+(0.09 if t>0.65 else 0), 0, 0.14*math.sin(t*9)), jp, ice=np.clip((t-0.3)*1.4,0,1))
        img = self.eng.render(self.bg_storm, cam, Rc, fog_rgb=(24,30,48), split_z=float(((jp-cam)@Rc.T)[2]))
        s = self.W / 1280.0
        bx, by, bw, bh = self.W - int(205*s), int(95*s), int(175*s), int(260*s)
        draw_panel(img, bx, by, bw, bh, (255,85,75))
        bar_x, bb, bt = bx + int(24*s), by + bh - int(25*s), by + int(45*s)
        cv2.rectangle(img, (bar_x, bt), (bar_x+int(22*s), bb), (45,52,68), -1)
        sft = int(lerp(33000, 48300, ease_io(t)))
        fy, fl350 = int(lerp(bb, bt, (sft-25000)/26000.)), int(lerp(bb, bt, (35000-25000)/26000.))
        cv2.rectangle(img, (bar_x, fy), (bar_x+int(22*s), bb), (70,80,255), -1)
        cv2.line(img, (bar_x-6, fl350), (bar_x+int(40*s), fl350), (55,235,255), 2)
        draw_roi_texts(img, bx, by, bw, bh, [(bx+int(14*s), by+int(12*s), "STORM TOP", get_font(int(13*s)), (255,110,95)),
                                             (bar_x+int(30*s), fy-6, f"{sft:,} FT", get_font(int(12*s),True), (255,180,120)),
                                             (bar_x+int(30*s), fl350-6, "N722BD FL350", get_font(int(12*s),True), (85,235,255))])
        img, _ = draw_hud_chrome(img, 3, "STORM INTERCEPT · FL350", "OAT -47°C · TURB ±700 FT · REQ FL370", "17:47 UTC", gp, (255,165,55))
        return img

    def _scene_4(self, t, gp):
        if t < 0.52:
            lt = t / 0.52; ice_t = ease_io(np.clip((lt-0.25)/0.55, 0, 1)); ang = lerp(-0.55, 0.72, ease_io(lt))
            cam = np.array([8.8*math.sin(ang), 2.4+1.2*math.cos(lt*3), 8.8*math.cos(ang)], np.float32)
            Rc = look_at_R(cam, np.array([0, 0.3, 0.3], np.float32))
            self.eng.add_mesh(*self.wing_m)
            if ice_t > 0.05: self.eng.add_mesh(*self.ice_m, xform_T=[0, 0, lerp(0.18, 0.0, ice_t)])
            for sx in np.linspace(-2.6, 2.6, 7):
                pts = [[sx, 0.25 + (0.42*math.cos((3.8-k*.44)/2.3*1.4)+max(0,ice_t*(.65*math.sin((lt*8+k*.35+sx)*2.2)+.55*(2.3-(3.8-k*.44))*.35)) if abs(3.8-k*.44)<2.3 else ice_t*.35*math.sin(lt*8+k*.35+sx)), 3.8-k*.44] for k in range(18)]
                col = (55,235,255) if ice_t<0.4 else (255, int(230*(1-ice_t)+60), 65)
                for k in range(17): self.eng.add_line(pts[k], pts[k+1], col, 2, True)
            ll, lc = lerp(3.8, 1.95, ice_t), (60,255,150) if ice_t<0.45 else (255,95,65)
            self.eng.add_arrow([0,0.55,0.2], [0,0.55+ll,0.2], lc, 5, 0.7)
            ltip = self.eng.project([0,0.55+ll,0.2], cam, Rc)
            img = draw_callout(self.eng.render(self.bg_tunnel, cam, Rc, fog_rgb=(10,24,46)), ltip, (85,-35), "WING LIFT", f"-{int(ice_t*48)}% MAX LIFT (NASA)" if ice_t>0.3 else "CLEAN AIRFLOW", lc)
        else:
            lt = (t - 0.52) / 0.48; ang = lerp(0.85, -0.35, ease_io(lt))
            cam = np.array([5.8*math.sin(ang)+0.5, 1.4, 5.8*math.cos(ang)+1.2], np.float32)
            Rc = look_at_R(cam, np.array([-0.2, 0, 1.4], np.float32))
            self.eng.add_mesh(*self.pitot_m)
            blk = ease_io(np.clip(lt*1.3, 0, 1))
            for k in range(36):
                pz = lerp(6.0, 2.95, (k/36.+lt*2.2)%1.0)
                self.eng.add_sphere([-0.2+0.38*math.sin(k*3.1)*(pz/5.), 0.38*math.cos(k*2.7)*(pz/5.), pz], 0.06, (195,242,255), 0.85, True, 'front')
            if blk > 0.3: self.eng.add_sphere([-0.2, 0, 3.05], 0.16*blk, (255,75,65), 0.85, True, 'front')
            tp = self.eng.project([-0.2, 0, 3.05], cam, Rc)
            img = draw_callout(self.eng.render(self.bg_tunnel, cam, Rc, fog_rgb=(10,24,46)), tp, (95,-60), "PITOT TUBE (-47°C)", "ICE CRYSTALS RISK", (255,95,75))
            s = self.W / 1280.0
            gx, gy, gw, gh = int(32*s), int(105*s), int(235*s), int(190*s)
            draw_panel(img, gx, gy, gw, gh, (55,225,255))
            pb, pt, cg = gy + gh - int(26*s), gy + int(44*s), gx + gw // 2
            cv2.line(img, (gx+int(38*s), pb), (cg-int(12*s), pt), (65,195,255), 3, cv2.LINE_AA)
            cv2.line(img, (gx+gw-int(38*s), pb), (cg+int(12*s), pt), (65,75,255), 3, cv2.LINE_AA)
            cv2.circle(img, (cg, int(lerp(pb, pt, lerp(0.55, 0.84, lt)))), int(6*s), (55,240,255), -1)
            draw_roi_texts(img, gx, gy, gw, gh, [(gx+int(14*s), gy+int(10*s), "COFFIN CORNER", get_font(int(13*s)), (55,225,255)),
                                                 (gx+int(16*s), pb+int(4*s), "STALL Vs", get_font(int(11*s),True), (255,195,55)),
                                                 (gx+gw-int(76*s), pb+int(4*s), "MMO 0.81", get_font(int(11*s),True), (255,95,85))])
        img, _ = draw_hud_chrome(img, 4, "ICE & COFFIN CORNER", "-47°C ICE CRYSTALS · LIFT LOSS & PROBES", "FL350 -> FL370", gp, (55,225,255))
        return img

    def _scene_5(self, t, gp):
        up = ease_io(np.clip((t-0.25)/0.55, 0, 1))
        pd = lerp(4.0, -38.0, up) + 3.5*math.sin(t*22)*(0.4+up)
        rd = lerp(0.0, 58.0, up) + 5.0*math.cos(t*19)*up
        mach, ias = lerp(0.76, 0.92, ease_io(np.clip((t-0.32)/0.65,0,1))), lerp(265, 415, up)
        alt = lerp(35000, 35450, np.clip(t/.28,0,1)) if t<0.28 else lerp(35450, 21000, ((t-.28)/.72)**1.6)
        vsi = lerp(800, -24000, up)
        cam = np.array([math.sin(t*63), math.cos(t*79), 0], np.float32)*(0.015+0.045*up) + np.array([0,0.42,0], np.float32)
        Rc = look_at_R(cam, np.array([0, 0.28, 4.0], np.float32))
        Re = euler_rot(math.radians(-pd), 0, math.radians(-rd))
        fl = 1.0 if int(t*24)%9 == 0 else 0.0
        for k in range(28):
            wpt = np.array([math.sin(k*2.3)*18, math.cos(k*1.9)*10-2, ((k*4.5-t*95)%105)+6], np.float32) @ Re.T
            if wpt[2] > 4.0: self.eng.add_sphere(wpt, 3.0+(k%3), (165,195,240) if fl>.5 else (95,118,155), 0.48, fl>.5, 'back')
            sz = ((k*2.1 - t*55)%16) + 2.5; sx, sy = math.sin(k*5.7)*3.8, math.cos(k*4.1)*2.5 + 0.4
            self.eng.add_line([sx,sy,sz], [sx,sy,sz+1.4], (200,236,255), 2, True)
        self.eng.add_mesh(*self.ck_hull)
        yR = euler_rot(math.radians(-12*up), 0, math.radians(rd*0.55))
        for yx in (-0.62, 0.62): self.eng.add_mesh(*self.ck_yoke, xform_R=yR, xform_T=[yx, -0.45, 1.05 - 0.14*up])
        bg = cv2.add(self.bg_storm, np.full_like(self.bg_storm, (45,35,25))) if fl > 0.5 else self.bg_storm
        bg = cv2.warpAffine(bg, cv2.getRotationMatrix2D((self.W//2, self.H//2), rd, 1.35), (self.W, self.H), borderMode=cv2.BORDER_REPLICATE)
        img = self.eng.render(bg, cam, Rc, light_dir=np.array([-0.25,0.72,0.65], np.float32), fog_rgb=(28,34,52), fog_dist=80.0, ambient=0.45)
        img = draw_pfd(img, pd, rd, ias, mach, alt, vsi, (mach > 0.81) and (int(t*14)%2 == 0))
        s = self.W / 1280.0; bx0, bw, wy = int(190*s), self.W - int(380*s), self.H - int(80*s)
        draw_panel(img, bx0, wy, bw, int(48*s), (255,85,70))
        for k in range(34):
            bx = int(bx0 + 18*s + k*13*s); bh = int((5 + 15*abs(math.sin(t*28 + k*0.8)))*s)
            cv2.line(img, (bx, wy+int(24*s)-bh), (bx, wy+int(24*s)+bh), (75,110,255), 3)
        fr = get_font(int(12*s), True); rtxt = '"MAYDAY 722BD · OVERSPEED · 20,000 FPM"'
        rw_t, _ = text_sz(ImageDraw.Draw(Image.new("RGB",(4,4))), rtxt, fr)
        draw_roi_texts(img, bx0, wy, bw, int(48*s), [(bx0+bw-rw_t-int(18*s), wy+int(16*s), rtxt, fr, (255,225,215))])
        img, _ = draw_hud_chrome(img, 5, "COCKPIT UPSET · 58° BANK", f"MACH {mach:.2f} OVERSPEED · {int(vsi):,} FPM", "17:48:25 UTC", gp, (255,75,65))
        return img

    def _scene_6(self, t, gp):
        ang_s, rad_s = t*1.45*math.pi, lerp(9.0, 5.5, t)
        jp = np.array([rad_s*math.cos(ang_s), lerp(9,-7,t), rad_s*math.sin(ang_s)], np.float32)
        tan = np.array([-rad_s*math.sin(ang_s), -10.5, rad_s*math.cos(ang_s)], np.float32); tan /= np.linalg.norm(tan)
        yaw, pitch, bank = math.atan2(tan[0], tan[2]), math.asin(np.clip(tan[1], -.95, .95)), math.radians(60.0)
        cam = jp + np.array([15*math.cos(ang_s+0.8), 5.0, 15*math.sin(ang_s+0.8)], np.float32)
        Rc = look_at_R(cam, jp)
        pts = [np.array([lerp(9,5.5,k/59.)*math.cos(k/59.*1.45*math.pi), lerp(9,-7,k/59.), lerp(9,5.5,k/59.)*math.sin(k/59.*1.45*math.pi)], np.float32) for k in range(60)]
        for k in range(59): self.eng.add_line(pts[k], pts[k+1], (255,70,65), 3, True)
        Rb = euler_rot(pitch, yaw, bank)
        add_learjet(self.eng, self.lj, Rb, jp, 0.85, ail=(0.45 if t>0.5 else 0.0))
        ld = np.array([0,1,0], np.float32) @ Rb.T
        self.eng.add_arrow(jp, jp + ld*6.5, (255,195,55), 5, 0.9)
        self.eng.add_arrow(jp, jp + np.array([0,-5.5,0], np.float32), (255,80,80), 4, 0.8)
        self.eng.add_arrow(jp, jp + np.array([ld[0],0,ld[2]], np.float32)*6.5, (255,70,140), 3, 0.6)
        g_pt = None
        if t > 0.45:
            rt = ease_io((t-0.45)/0.55); gpos = jp + np.array([0,3.8*rt,0], np.float32) - tan*2.0
            gR = euler_rot(lerp(pitch, 0.05, rt), yaw, lerp(bank, 0, rt))
            add_learjet(self.eng, self.lj, gR, gpos, 0.80, tint=(65,255,165))
            gl = np.array([0,1,0], np.float32) @ gR.T
            self.eng.add_arrow(gpos, gpos + gl*6.0, (65,255,165), 5, 0.9)
            g_pt = self.eng.project(gpos + gl*6.0, cam, Rc)
        lp, wp = self.eng.project(jp + ld*6.5, cam, Rc), self.eng.project(jp + np.array([0,-5.5,0]), cam, Rc)
        img = self.eng.render(self.bg_space, cam, Rc, fog_rgb=(10,18,38))
        img = draw_callout(img, lp, (80,-45), "TILTED LIFT (60°)", "PULLS INWARD -> TIGHTENS SPIRAL", (255,195,55))
        img = draw_callout(img, wp, (90,50), "GRAVITY", "2.0+ TO 3.6G LOAD", (255,85,85))
        if g_pt is not None: img = draw_callout(img, g_pt, (-175,-60), "CORRECT: ROLL LEVEL", "AIM LIFT STRAIGHT UP FIRST", (65,255,165))
        img, _ = draw_hud_chrome(img, 6, "SPIRAL DIVE AERODYNAMICS", "WHY PULLING IN A BANK TIGHTENS THE DIVE", "GRAVEYARD SPIRAL", gp, (255,195,55))
        return img

    def _scene_7(self, t, gp):
        br, bt = t >= 0.42, np.clip((t - 0.42) / 0.58, 0, 1)
        Rb = euler_rot(-0.35, 0, 0.35)
        focus = np.array([-0.8, 3.3, -8.3], np.float32) @ Rb.T
        ang, dist = lerp(-0.65, 0.85, ease_io(t)), lerp(7.8, 9.8, bt)
        cam = focus + np.array([dist*math.sin(ang), 1.6+1.4*math.sin(t*2), -dist*math.cos(ang)], np.float32)
        Rc = look_at_R(cam, focus)
        for k in range(36):
            z0 = ((k*1.4 - t*68)%24) - 16; x0, y0 = math.sin(k*4.3)*4.5, math.cos(k*3.1)*3 + 2.8
            self.eng.add_line([x0,y0,z0], [x0,y0,z0+2.5], (110,215,255), 1, True)
        st = np.clip(t / 0.42, 0, 1)
        flt = (0.28*math.sin(t*78)*st) if not br else 0.05*math.sin(t*15)
        offs = [np.array([-0.6*bt,1.4*bt,-4.8*bt],np.float32), np.array([-1.5*bt,.4*bt,-6.2*bt],np.float32), np.array([-2.3*bt,-.7*bt,-7.8*bt],np.float32)] if br else None
        rots = [euler_rot(bt*4.5,bt*2.8,bt*5.2), euler_rot(-bt*6,bt*4.1,-bt*3.8), euler_rot(bt*5.2,-bt*5,bt*7.1)] if br else None
        if br and bt < 0.35: self.eng.add_sphere(np.array([-1.2,3.58,-8.8], np.float32)@Rb.T, 0.5+bt*4, (255,165,65), .75*(1-bt/.35), True, 'front')
        add_learjet(self.eng, self.lj, Rb, np.zeros(3, np.float32), elv=flt, broken=br, offs=offs, rots=rots, stress=(1.0 if br else st))
        sp = self.eng.project(np.array([-1.3, 3.6, -8.8], np.float32) @ Rb.T, cam, Rc)
        img = draw_callout(self.eng.render(self.bg_storm, cam, Rc, fog_rgb=(20,26,44)), sp, (-175,-80),
                           "LEFT ELEVATOR SEPARATED!" if br else "FLUTTER & OVERLOAD STRESS",
                           "3 TUMBLING PIECES · >32,640 FPM" if br else f"MACH {lerp(0.84,0.94,st):.2f} · >MMO 0.81", (255,70,60) if br else (255,190,50))
        img, _ = draw_hud_chrome(img, 7, "STRUCTURAL FAILURE · T-TAIL", "AERODYNAMIC OVERLOAD > MACH 0.90", "FLIGHT BREAKUP", gp, (255,70,60))
        return img

    def _scene_8(self, t, gp):
        if t < 0.45:
            lt = t / 0.45; jp = np.array([0, lerp(12,-9,lt), lerp(-8,6,lt)], np.float32)
            cam = jp + np.array([12.0, -2.5, 11.0], np.float32); Rc = look_at_R(cam, jp)
            for ay in (10.0, 2.0, -6.0): self.eng.add_line([-6,ay,-12], [-6,ay,12], (50,175,225), 1, False)
            self.eng.add_line([0, 14, -10], jp, (255,75,65), 3, True)
            add_learjet(self.eng, self.lj, euler_rot(-1.05, 0.25, 0.55+lt*2.5), jp, broken=True, offs=[np.array([0,50,0])]*3, rots=[np.eye(3)]*3)
            img = self.eng.render(self.bg_storm, cam, Rc, fog_rgb=(18,26,44))
            s = self.W / 1280.0; px, py, pw, ph = int(32*s), int(108*s), int(305*s), int(155*s)
            draw_panel(img, px, py, pw, ph, (255,80,65))
            cv2.rectangle(img, (px+int(18*s), py+int(56*s)), (px+int(265*s), py+int(76*s)), (65,75,255), -1)
            cv2.rectangle(img, (px+int(18*s), py+int(105*s)), (px+int(116*s), py+int(125*s)), (215,175,55), -1)
            draw_roi_texts(img, px, py, pw, ph, [(px+int(16*s), py+int(12*s), "DESCENT RATE COMPARISON", get_font(int(13*s)), (255,185,95)),
                                                 (px+int(18*s), py+int(36*s), "N722BD DIVE: ~300+ MPH AVG", get_font(int(12*s),True), (255,110,100)),
                                                 (px+int(18*s), py+int(85*s), "SKYDIVER TERMINAL: 120 MPH", get_font(int(12*s),True), (120,225,255))])
        else:
            lt = (t - 0.45) / 0.55; cz = lerp(-2.0, 24.0, lt)
            cam = np.array([lerp(18,4.5,ease_io(lt)), lerp(14,3.2,ease_io(lt)), lerp(-14,cz-9,ease_io(lt))], np.float32)
            Rc = look_at_R(cam, np.array([0, lerp(4,9,lt), 65.0], np.float32))
            self.eng.add_mesh(*self.corr_map); self.eng.add_mesh(*self.dash_car, xform_T=[2.2, 0, cz])
            self.eng.add_line([2.2,1.3,cz+1], [-8,14,58], (45,230,255), 2, True)
            self.eng.add_line([2.2,1.3,cz+1], [12,14,58], (45,230,255), 2, True)
            jp = np.array([lerp(-8,2,lt), lerp(36,4.5,lt**1.2), lerp(42,72,lt)], np.float32)
            add_learjet(self.eng, self.lj, euler_rot(-0.95, 0.15, 0.4), jp, 0.65, broken=True, offs=[np.array([0,99,0])]*3, rots=[np.eye(3)]*3)
            if lt > 0.85: self.eng.add_sphere([2,3,72], (lt-0.85)*45, (255,140,55), 0.55, True, 'front')
            cp = self.eng.project([2.2, 1.8, cz], cam, Rc)
            img = draw_callout(self.eng.render(self.bg_storm, cam, Rc, fog_rgb=(18,22,34), fog_dist=170.0), cp, (95,-55), "DASHCAM PERSPECTIVE", "MILITARY TRAIL & 10TH AVE N", (55,230,255))
        img, _ = draw_hud_chrome(img, 8, "76 SECONDS TO GROUND", "35,250 FT -> GREENACRES FL · 9 LIVES LOST", f"T+{int(lerp(0,76,t)):02d}S · 17:49 UTC", gp, (255,70,60))
        return img

    def _scene_9(self, t, gp):
        ang = lerp(-0.45, 0.40, ease_io(t))
        cam = np.array([38*math.sin(ang), lerp(38,24,ease_io(t)), -22+18*t], np.float32)
        Rc = look_at_R(cam, np.array([0, 2.0, 25.0], np.float32))
        self.eng.add_mesh(*self.corr_map); self.eng.add_line([0,.4,-20], [0,.4,95], (255,195,55), 3, True)
        imp = np.array([2.0, 0.8, 72.0], np.float32); self.eng.add_sphere(imp, 2.2, (255,80,65), .85, True, 'front')
        ap = ease_io(np.clip((t-0.15)/0.70, 0, 1))
        pcs = [(np.array([-16,.6,8.],np.float32),"PIECE 1 · 1.3 MI",(-130,-35)), (np.array([15,.6,-10.],np.float32),"PIECE 2 · 2.4 MI",(-110,45)), (np.array([-22,.6,-24.],np.float32),"PIECE 3 · 3.8 MI",(-120,40))]
        p_proj = []
        for idx_p, (ppt, lbl, off) in enumerate(pcs):
            self.eng.add_sphere(ppt, 1.4, (55,235,255), 0.9, True, 'front')
            arc = [lerp(imp+np.array([0,16,-25]), ppt, k/23.) + np.array([0, math.sin(k/23.*math.pi)*(8+idx_p*3), 0]) for k in range(max(2, int(24*ap)))]
            for k in range(len(arc)-1): self.eng.add_line(arc[k], arc[k+1], (55,235,255), 2, True)
            p_proj.append((self.eng.project(ppt, cam, Rc), lbl, off))
        ip = self.eng.project(imp, cam, Rc)
        img = draw_callout(self.eng.render(self.bg_space, cam, Rc, fog_rgb=(12,20,38), fog_dist=220.0), ip, (-145,-35), "IMPACT SITE", "GREENACRES, FL", (255,85,75))
        for pp, lbl, off in p_proj: img = draw_callout(img, pp, off, lbl, "LEFT ELEVATOR", (55,235,255))
        s = self.W / 1280.0; px, py, pw, ph = self.W - int(320*s), int(84*s), int(296*s), int(162*s)
        draw_panel(img, px, py, pw, ph, (55,230,255))
        fm = get_font(int(12*s), True)
        draw_roi_texts(img, px, py, pw, ph, [
            (px+int(14*s), py+int(10*s), "NTSB ERA27MA026 · OPEN", get_font(int(13*s)), (55,230,255)),
            (px+int(16*s), py+int(42*s), "1. CONVECTIVE UPSET?", fm, (235,245,255)),
            (px+int(16*s), py+int(70*s), "2. ICED PITOT PROBES?", fm, (235,245,255)),
            (px+int(16*s), py+int(98*s), "3. T-TAIL FAILURE SEQUENCE?", fm, (235,245,255)),
            (px+int(16*s), py+int(132*s), "CAUSE STILL UNDETERMINED", get_font(int(11*s),True), (255,195,70)),
        ])
        img, _ = draw_hud_chrome(img, 9, "NTSB FORENSIC PUZZLE", "DEBRIS SCATTER 1.3 - 3.8 MI BACKTRACK", "ERA27MA026", gp, (55,230,255))
        return img

    def _scene_10(self, t, gp):
        if t < 0.55:
            lt = t / 0.55; ex = ease_io(np.clip((lt-0.25)/0.55, 0, 1)); ang = lerp(-0.6, 1.4, ease_io(lt))
            cam = np.array([7.2*math.sin(ang), 2.2+0.8*math.sin(lt*4), 7.2*math.cos(ang)], np.float32)
            Rc = look_at_R(cam, np.array([0, 0, 0.3], np.float32))
            for k, tr in (('shell',[0,0,-1.3*ex]), ('front',[0,0,1.6*ex]), ('csmu',[0,.8*ex,.2*ex]), ('chip',[0,1.9*ex,.2*ex])):
                self.eng.add_mesh(*self.cvr[k], xform_T=tr)
            if ex > 0.3:
                r = 0.7 + ((lt*3)%1.0)*1.8
                for a in np.linspace(0, 2*math.pi, 17)[:-1]:
                    self.eng.add_line([r*math.cos(a), 1.9*ex, 0.2+r*math.sin(a)], [r*math.cos(a+math.pi/8), 1.9*ex, 0.2+r*math.sin(a+math.pi/8)], (55,240,255), 2, True)
            cp = self.eng.project([0, 1.9*ex, 0.2], cam, Rc)
            img = draw_callout(self.eng.render(self.bg_hangar, cam, Rc, fog_rgb=(12,18,34)), cp, (110,-50), "CVR MEMORY MODULE", "RECOVERED NOV 9 · LAB READOUT", (255,130,50))
        else:
            lt = (t - 0.55) / 0.45
            jp = np.array([0, lerp(-1.0, 3.8, ease_io(lt)), lerp(-6.0, 10.0, ease_io(lt))], np.float32)
            cam = np.array([lerp(11,15,lt), lerp(2.5,4.5,lt), lerp(4,18,lt)], np.float32)
            Rc = look_at_R(cam, jp + np.array([0, 1, 2], np.float32))
            for k in range(18): self.eng.add_sphere([math.sin(k*2.1)*26, -4.5+(k%3)*1.2, 6+k*2.8], 4.5, (235,185,145), 0.35, False, 'back')
            add_learjet(self.eng, self.lj, euler_rot(0.14, 0, -0.08*(1-lt)), jp)
            img = self.eng.render(self.bg_dawn, cam, Rc, fog_rgb=(215,165,115), fog_dist=180.0)
            s = self.W / 1280.0; bw, bx, by = int(920*s), (self.W - int(920*s))//2, self.H - int(168*s)
            draw_panel(img, bx, by, bw, int(110*s), (255,200,90), 0.78*ease_out(min(1, lt*1.8)))
            fl, fm = get_font(int(12*s), True), get_font(int(16*s))
            t1 = "SAFETY LESSONS:  [1] WIDE STORM BUFFER   [2] FLY PITCH/POWER IN ICE   [3] ROLL WINGS LEVEL FIRST"
            t2 = "IN MEMORY OF THE 9 LIVES LOST  ·  FLIGHT N722BD  ·  NOVEMBER 1, 2026"
            tmp = ImageDraw.Draw(Image.new("RGB",(4,4)))
            w1, _ = text_sz(tmp, t1, fl); w2, _ = text_sz(tmp, t2, fm)
            draw_roi_texts(img, bx, by, bw, int(110*s), [(self.W//2-w1//2, by+int(18*s), t1, fl, (85,235,255)),
                                                         (self.W//2-w2//2, by+int(56*s), t2, fm, (255,238,210))])
        img, _ = draw_hud_chrome(img, 10, "BLACK BOX & SAFETY TRIBUTE", "NTSB LAB ANALYSIS ONGOING · FLIGHT N722BD", "MEMORIAL", gp, (255,195,75))
        return img

# ==============================================================================
# PROCEDURAL SOUNDTRACK & CLI
# ==============================================================================
def synthesize_soundtrack(wav_path, duration=TOTAL_DURATION, sr=22050):
    t = np.linspace(0.0, duration, int(duration * sr), dtype=np.float32)
    audio = 0.14*np.sin(2*np.pi*55*t) + 0.08*np.sin(2*np.pi*110*t) + 0.05*np.sin(2*np.pi*82.4*t)*(0.5+0.5*np.sin(0.3*t))
    acc, wins = 0.0, []
    for _, dur in SCENES: wins.append((acc, acc+dur)); acc += dur
    noise = np.random.default_rng(101).normal(0, 1, len(t)).astype(np.float32)
    rumble = np.convolve(noise, np.ones(18, np.float32)/18.0, mode='same')
    audio += 0.18 * rumble * np.clip((t-wins[2][0])/2, 0, 1) * np.clip((wins[6][1]-t)/1.5, 0, 1)
    audio += 0.12 * ((np.sin(2*np.pi*4.5*t) > 0.25) * np.sin(2*np.pi*920*t)) * ((t >= wins[4][0]+2.2) & (t <= wins[4][1]))
    st = wins[6][0] + 0.42*(wins[6][1]-wins[6][0])
    audio += 0.45 * noise * np.exp(-np.maximum(0.0, t-st)*14.0) * (t >= st)
    s10 = wins[9][0] + 3.5
    audio += 0.08 * (np.sin(2*np.pi*220*t) + 0.7*np.sin(2*np.pi*277.18*t) + 0.6*np.sin(2*np.pi*329.63*t)) * np.clip((t-s10)/2.5, 0, 1) * (t >= s10)
    audio = np.tanh(audio * np.clip(t/1.2, 0, 1) * np.clip((duration-t)/1.5, 0, 1) * 1.15) * 0.85
    with wave.open(wav_path, 'wb') as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes((audio * 32767.0).astype(np.int16).tobytes())

def main():
    p = argparse.ArgumentParser(description="Render 3D Learjet 60 N722BD Educational Documentary MP4")
    p.add_argument("--res", default="1280x720", help="Resolution WxH (e.g. 1280x720 or 1920x1080)")
    p.add_argument("--fps", type=int, default=30, help="Frames per second (default: 30)")
    p.add_argument("--output", default="learjet_n722bd_story.mp4", help="Output MP4 filename")
    p.add_argument("--no-audio", action="store_true", help="Skip procedural audio synthesis")
    p.add_argument("--preview", action="store_true", help="Fast 854x480 @ 15fps draft render")
    p.add_argument("--seconds", type=float, default=0.0, help="Render only N seconds (0 = full 72s film)")
    a = p.parse_args()
    W, H, fps = (854, 480, 15) if a.preview else (*[int(v) for v in a.res.lower().split("x")], a.fps)
    dur_sec = TOTAL_DURATION if a.seconds <= 0 else min(TOTAL_DURATION, a.seconds)
    n_frames = max(1, int(round(dur_sec * fps)))
    print(f"[N722BD 3D Documentary] Rendering {n_frames} frames ({dur_sec:.1f}s) @ {W}x{H} {fps} FPS -> {a.output}")

    anim = StoryAnimator(W, H)
    raw = a.output + ".tmp_video.mp4" if not a.no_audio else a.output
    writer = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not writer.isOpened(): raise RuntimeError(f"Cannot open VideoWriter for {raw}")
    t0 = time.time()
    for f in range(n_frames):
        writer.write(anim.render_frame(f / float(fps)))
        if f % max(1, fps * 2) == 0 or f == n_frames - 1:
            el = time.time() - t0; eta = (el / (f + 1)) * (n_frames - f - 1)
            print(f"  [{100*(f+1)/n_frames:5.1f}%] Frame {f+1}/{n_frames} | Elapsed {el:5.1f}s | ETA {eta:5.1f}s")
    writer.release()

    if not a.no_audio:
        ff = shutil.which("ffmpeg")
        if ff:
            wav = a.output + ".tmp_audio.wav"
            print("  Synthesizing procedural aviation soundtrack & muxing via ffmpeg...")
            synthesize_soundtrack(wav, duration=dur_sec)
            cmd = [ff, "-y", "-i", raw, "-i", wav, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-c:a", "aac", "-b:a", "192k", "-shortest", a.output]
            if subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
                os.remove(raw); os.remove(wav)
                print(f"[DONE] Final H.264 + Audio MP4 saved: {a.output}")
                return
            print("  [Warn] ffmpeg mux failed; keeping silent MP4.")
        else:
            print("  [Info] ffmpeg not found; saving silent MP4 (install ffmpeg to include audio).")
        if os.path.exists(raw): os.replace(raw, a.output)
    print(f"[DONE] Saved MP4: {a.output}")

if __name__ == "__main__":
    main()
