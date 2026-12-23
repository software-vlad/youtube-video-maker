#!/usr/bin/env python3
"""
Pro Minecraft 3D Animated Cartoon ("STEVE vs. PIG: THE LOVE STORY")
Pure Python + NumPy + OpenCV (+ FFmpeg H.264 + procedural chiptune audio)

Run:
    python minecraft_cartoon.py
Optional options:
    python minecraft_cartoon.py --width 1280 --height 720 --fps 24 --out minecraft_cartoon.mp4
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import math
import time
import wave
import shutil
import argparse
import subprocess
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import cv2

# ==============================================================================
# 1. MATH & VOXEL PRIMITIVES
# ==============================================================================
UNIT_CORNERS = np.array([
    [-0.5, -0.5,  0.5], [ 0.5, -0.5,  0.5], [ 0.5,  0.5,  0.5], [-0.5,  0.5,  0.5],
    [-0.5, -0.5, -0.5], [ 0.5, -0.5, -0.5], [ 0.5,  0.5, -0.5], [-0.5,  0.5, -0.5],
], dtype=np.float32)

# Screen-space clockwise winding (TL, TR, BR, BL) -> positive 2D area when front-facing
FACE_CORNER_IDX = np.array([
    [3, 2, 1, 0],  # +Z front
    [6, 7, 4, 5],  # -Z back
    [2, 6, 5, 1],  # +X right
    [7, 3, 0, 4],  # -X left
    [7, 6, 2, 3],  # +Y top
    [0, 1, 5, 4],  # -Y bottom
], dtype=np.int32)

FACE_NORMALS_LOCAL = np.array([
    [0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]
], dtype=np.float32)

MAT_NORMAL, MAT_WATER, MAT_SPECULAR, MAT_EMISSIVE = 0, 1, 2, 3


def mat_rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], np.float32)


def mat_rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]], np.float32)


def mat_rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)


def mat_trans(x, y, z):
    m = np.eye(4, dtype=np.float32)
    m[0, 3], m[1, 3], m[2, 3] = x, y, z
    return m


def emit_box(M, sx, sy, sz, face_tids, mat_flag=MAT_NORMAL):
    c = UNIT_CORNERS * np.array([sx, sy, sz], np.float32)
    ch = np.concatenate([c, np.ones((8, 1), np.float32)], axis=1)
    cw = (ch @ M.T)[:, :3]
    norms = FACE_NORMALS_LOCAL @ M[:3, :3].T
    norms /= np.maximum(1e-6, np.linalg.norm(norms, axis=1, keepdims=True))
    return cw[FACE_CORNER_IDX], norms, np.array(face_tids, np.int32), np.full(6, mat_flag, np.int32)


def look_at_basis(cam_pos, target, roll=0.0):
    fwd = target - cam_pos
    fwd = fwd / max(1e-6, float(np.linalg.norm(fwd)))
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0], np.float32))
    rn = float(np.linalg.norm(right))
    right = right / rn if rn > 1e-6 else np.array([1.0, 0.0, 0.0], np.float32)
    up = np.cross(right, fwd)
    if abs(roll) > 1e-5:
        cr, sr = math.cos(roll), math.sin(roll)
        return right * cr + up * sr, -right * sr + up * cr, fwd
    return right, up, fwd


def lerp(a, b, t): return a + (b - a) * t
def clamp01(t): return 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
def smoothstep(e0, e1, x):
    t = clamp01((x - e0) / max(1e-6, e1 - e0))
    return t * t * (3.0 - 2.0 * t)
def ease_out_back(t):
    t = clamp01(t)
    return 1.0 + 2.70158 * ((t - 1.0) ** 3) + 1.70158 * ((t - 1.0) ** 2)


# ==============================================================================
# 2. PROCEDURAL PIXEL-ART TEXTURE ATLAS
# ==============================================================================
def build_textures():
    rng = np.random.default_rng(777)
    T = {}

    g = np.full((16, 16, 3), [62, 182, 78], np.uint8)
    n = rng.integers(-22, 24, (16, 16))
    for ch, div in [(0, 2), (1, 1), (2, 2)]:
        g[:, :, ch] = np.clip(g[:, :, ch].astype(int) + n // div, 0, 255)
    T["grass_top"] = g

    d = np.clip(np.full((16, 16, 3), [58, 92, 136], int) + rng.integers(-18, 20, (16, 16, 1)), 0, 255).astype(np.uint8)
    for _ in range(16):
        d[int(rng.integers(0, 16)), int(rng.integers(0, 16))] = [84, 114, 158]
    T["dirt"] = d

    gs = d.copy()
    for x in range(16):
        drop = int(rng.integers(3, 6))
        gs[:drop, x] = g[:drop, x]
        gs[drop, x] = [38, 116, 48]
    T["grass_side"] = gs

    c = np.full((16, 16, 3), 138, np.uint8)
    for y in range(0, 16, 4):
        c[y, :] = 88
        for x in range((y // 4) % 2 * 2, 16, 4):
            c[y:min(16, y + 4), x] = 92
            c[y + 1:min(16, y + 4), x + 1:min(16, x + 4)] = np.clip(142 + int(rng.integers(-20, 26)), 72, 198)
    T["cobble"] = c

    pl = np.full((16, 16, 3), [76, 128, 178], np.uint8)
    for y in range(0, 16, 4):
        pl[y, :] = [50, 88, 128]
        pl[y + 1:y + 4, :] = np.clip(np.array([76, 128, 178]) + int(rng.integers(-10, 14)), 0, 255)
        pl[y:y + 4, ((y // 4) * 5) % 14 + 1] = [52, 92, 132]
    T["plank"] = pl

    log = np.full((16, 16, 3), [42, 68, 102], np.uint8)
    for x in range(16):
        log[:, x] = np.clip(log[:, x].astype(int) + int(rng.integers(-16, 17)), 0, 255)
    T["log_side"] = log
    lt = np.full((16, 16, 3), [78, 118, 162], np.uint8)
    lt[0, :] = lt[-1, :] = lt[:, 0] = lt[:, -1] = [42, 68, 102]
    lt[3:13, 3:13] = [98, 142, 185]; lt[5:11, 5:11] = [74, 114, 154]
    T["log_top"] = lt

    lv = np.full((16, 16, 3), [38, 136, 44], np.uint8)
    r_lv = rng.random((16, 16))
    lv[r_lv < 0.22] = [18, 76, 22]
    lv[(r_lv >= 0.22) & (r_lv < 0.54)] = [58, 168, 64]
    T["leaves"] = lv

    for k in range(8):
        w = np.full((16, 16, 3), [220, 135, 38], np.uint8)
        yy, xx = np.mgrid[:16, :16]
        xx, yy = (xx + k * 2) % 16, (yy + k) % 16
        w[(xx + yy * 2) % 7 == 0] = [250, 198, 115]
        w[(xx * 3 + yy) % 11 == 0] = [195, 110, 28]
        T[f"water_{k}"] = w

    jb = np.full((16, 16, 3), [48, 68, 116], np.uint8)
    jb[:2, :] = jb[-2:, :] = jb[:, :2] = jb[:, -2:] = [34, 48, 86]
    jb[4:12, 4:12] = [62, 86, 142]; jb[6:10, 6:10] = [44, 58, 98]
    T["jukebox_side"] = jb
    jbt = jb.copy(); jbt[7:9, 3:13] = [16, 16, 20]
    T["jukebox_top"] = jbt

    T["torch_wood"] = np.full((8, 8, 3), [52, 82, 122], np.uint8)
    tf = np.full((8, 8, 3), [40, 175, 255], np.uint8)
    tf[1:7, 2:6] = [120, 235, 255]; tf[2:5, 3:5] = [235, 255, 255]
    T["torch_flame"] = tf
    T["flower_stem"] = np.full((8, 8, 3), [40, 145, 45], np.uint8)
    fr = np.full((8, 8, 3), [40, 45, 230], np.uint8); fr[2:6, 2:6] = [55, 165, 250]; T["flower_red"] = fr
    fy = np.full((8, 8, 3), [35, 225, 250], np.uint8); fy[2:6, 2:6] = [40, 175, 225]; T["flower_yellow"] = fy

    T["sword_hilt"] = np.full((8, 8, 3), [46, 74, 112], np.uint8)
    T["sword_guard"] = np.full((8, 8, 3), [135, 125, 24], np.uint8)
    sb = np.full((8, 8, 3), [235, 225, 72], np.uint8); sb[:, 0] = [190, 175, 45]; sb[:, 7] = [255, 252, 185]
    T["sword_blade"] = sb
    sbg = np.full((8, 8, 3), [255, 215, 190], np.uint8); sbg[2:6, 2:6] = [255, 250, 245]
    T["sword_blade_glow"] = sbg
    gc = np.full((8, 8, 3), [38, 198, 250], np.uint8); gc[1:4, 1:4] = [120, 240, 255]
    T["gold_carrot"] = gc
    T["carrot_leaf"] = np.full((8, 8, 3), [42, 185, 58], np.uint8)
    T["cloud"] = np.full((8, 8, 3), [250, 248, 246], np.uint8)
    sun = np.full((8, 8, 3), [130, 242, 255], np.uint8); sun[1:7, 1:7] = [205, 252, 255]; T["sun_tex"] = sun
    moon = np.full((8, 8, 3), [245, 238, 225], np.uint8); moon[2:5, 2:5] = [205, 198, 185]; T["moon_tex"] = moon

    # Steve Textures
    SKIN, SKIN_D = [135, 172, 220], [112, 148, 196]
    HAIR, HAIR_L = [30, 48, 76], [48, 68, 98]
    WHITE, IRIS = [248, 248, 248], [165, 72, 46]
    SHIRT, SHIRT_D = [184, 172, 26], [142, 130, 20]
    PANTS, PANTS_D, SHOE = [154, 74, 48], [116, 54, 34], [68, 68, 74]

    ht = np.full((8, 8, 3), HAIR, np.uint8); ht[1:7, 1:7] = HAIR_L; T["steve_head_top"] = ht
    T["steve_head_back"] = np.full((8, 8, 3), HAIR, np.uint8)
    hs = np.full((8, 8, 3), SKIN, np.uint8); hs[:3, :] = HAIR; hs[3, :2] = HAIR
    T["steve_head_right"] = hs.copy(); T["steve_head_left"] = hs[:, ::-1].copy()

    for expr in ("happy", "angry", "shocked", "sad", "kiss", "wink"):
        f = np.full((8, 8, 3), SKIN, np.uint8)
        f[:2, :] = HAIR; f[2, 0] = f[2, 7] = HAIR; f[5, 3:5] = SKIN_D
        if expr == "happy":
            f[4, 1] = f[4, 6] = WHITE; f[4, 2] = f[4, 5] = IRIS
            f[6, 2:6] = [100, 118, 178]; f[6, 3:5] = [235, 235, 245]
        elif expr == "angry":
            f[3, 1:3] = f[3, 5:7] = HAIR
            f[4, 1] = f[4, 6] = WHITE; f[4, 2] = f[4, 5] = [38, 42, 225]; f[6, 2:6] = [56, 58, 128]
        elif expr == "shocked":
            f[3:5, 1] = f[3:5, 6] = WHITE; f[4, 2] = f[4, 5] = IRIS; f[6, 3:5] = [52, 54, 120]
        elif expr == "sad":
            f[3, 1] = f[3, 6] = HAIR; f[4, 1] = f[4, 6] = WHITE; f[4, 2] = f[4, 5] = IRIS
            f[5, 1] = f[5, 6] = [245, 200, 130]; f[6, 2:6] = [85, 95, 145]
        elif expr == "kiss":
            f[4, 1:3] = f[4, 5:7] = HAIR; f[5, 1] = f[5, 6] = [135, 130, 245]; f[6, 3:5] = [90, 88, 225]
        elif expr == "wink":
            f[4, 1] = WHITE; f[4, 2] = IRIS; f[4, 5:7] = HAIR; f[6, 2:6] = [230, 230, 242]
        T[f"steve_face_{expr}"] = f

    tf_s = np.full((16, 8, 3), SHIRT, np.uint8)
    tf_s[:2, 3:5] = SKIN; tf_s[2, 3:5] = SKIN_D; tf_s[13:, :] = SHIRT_D
    T["steve_torso_front"] = tf_s
    T["steve_torso_back"] = np.full((16, 8, 3), SHIRT_D, np.uint8)
    T["steve_torso_side"] = np.full((16, 4, 3), SHIRT_D, np.uint8)
    arm = np.full((16, 4, 3), SKIN, np.uint8); arm[:5, :] = SHIRT; arm[13:, :] = SKIN_D; T["steve_arm"] = arm
    leg = np.full((16, 4, 3), PANTS, np.uint8); leg[:2, :] = PANTS_D; leg[12:, :] = SHOE; T["steve_leg"] = leg

    # Pig Textures
    PINK, PINK_D, PINK_L, NOST = [170, 152, 246], [142, 120, 218], [194, 180, 252], [92, 68, 170]
    pb = np.full((8, 8, 3), PINK, np.uint8); pb[0, :] = PINK_L; pb[-1, :] = PINK_D; T["pig_skin"] = pb

    for expr in ("cute", "angry", "dizzy", "puppy", "blush", "wink"):
        f = np.full((8, 8, 3), PINK, np.uint8); f[0, 1:7] = PINK_L
        if expr == "cute":
            f[3, 0] = f[3, 7] = WHITE; f[3, 1] = f[3, 6] = [24, 24, 28]
        elif expr == "angry":
            f[2, 0:2] = f[2, 6:8] = [85, 50, 145]; f[3, 0] = f[3, 7] = WHITE; f[3, 1] = f[3, 6] = [30, 30, 230]
        elif expr == "dizzy":
            f[2, 0] = f[4, 1] = f[2, 1] = f[4, 0] = [32, 32, 48]
            f[2, 6] = f[4, 7] = f[2, 7] = f[4, 6] = [32, 32, 48]
        elif expr == "puppy":
            # Big sparkling watery puppy eyes + rosy blush
            f[2:4, 0:2] = f[2:4, 6:8] = [38, 24, 34]
            f[2, 1] = f[2, 6] = [255, 255, 255]
            f[3, 0] = f[3, 7] = [245, 225, 170]
            f[4, 0:2] = f[4, 6:8] = [148, 108, 255]
        elif expr == "blush":
            f[3, 0:2] = f[3, 6:8] = [42, 34, 60]; f[4, 0:2] = f[4, 6:8] = [148, 108, 255]
        elif expr == "wink":
            f[3, 0] = WHITE; f[3, 1] = [24, 24, 28]; f[3, 6:8] = [42, 34, 60]; f[4, 0:2] = f[4, 6:8] = [148, 108, 255]
        T[f"pig_face_{expr}"] = f

    sn = np.full((4, 4, 3), PINK_L, np.uint8); sn[0, :] = sn[3, :] = PINK_D; sn[1:3, 0] = sn[1:3, 3] = NOST
    T["pig_snout"] = sn
    plg = np.full((8, 4, 3), PINK, np.uint8); plg[6:, :] = PINK_D; T["pig_leg"] = plg
    T["pig_ear"] = np.full((4, 4, 3), PINK_D, np.uint8)

    names = sorted(T.keys())
    return {n: i for i, n in enumerate(names)}, [T[n].astype(np.float32) / 255.0 for n in names]


# ==============================================================================
# 3. VOXEL WORLD & GREEDY MESHING
# ==============================================================================
def build_world_voxels():
    vox = {}
    for x in range(-12, 13):
        for z in range(-12, 13):
            dist = max(abs(x), abs(z))
            h = 1 + int((math.sin(x * 0.48) * math.cos(z * 0.46) + 1.0) * 1.25) if dist >= 7 else 0
            if -8 <= x <= -5 and -2 <= z <= 2:
                vox[(x, -2, z)] = "dirt"; vox[(x, -1, z)] = "water"
                continue
            for y in range(-1, h):
                if y == h - 1:
                    vox[(x, y, z)] = ("plank" if (abs(x) == 4 or abs(z) == 4) else "cobble") if (-4 <= x <= 4 and -4 <= z <= 4 and h == 0) else "grass"
                else:
                    vox[(x, y, z)] = "dirt"

    for tx, tz, th in [(-8, -8, 4), (8, -8, 5), (-9, 5, 4), (9, -4, 4)]:
        by = 0
        while (tx, by, tz) in vox:
            by += 1
        for dy in range(th):
            vox[(tx, by + dy, tz)] = "log"
        for lx in range(-2, 3):
            for lz in range(-2, 3):
                for ly in range(-1, 2):
                    if (abs(lx) == 2 and abs(lz) == 2 and ly != 0) or (ly == 1 and (abs(lx) > 1 or abs(lz) > 1)):
                        continue
                    vox.setdefault((tx + lx, by + th + ly, tz + lz), "leaves")

    for px, pz in [(-4, -4), (4, -4)]:
        vox[(px, 0, pz)] = "cobble"
    return vox


def greedy_mesh_voxels(vox, tid_map, max_merge=4):
    DIRS = [(0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
    xs, ys, zs = [k[0] for k in vox], [k[1] for k in vox], [k[2] for k in vox]
    min_b, max_b = [min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)]
    vl, nl, tl, uvl, fll, water_idx = [], [], [], [], [], []

    for fi, (dx, dy, dz) in enumerate(DIRS):
        n_ax, u_ax, v_ax = (2, 0, 1) if fi < 2 else ((0, 2, 1) if fi < 4 else (1, 0, 2))
        slices = {}
        for (x, y, z), bt in vox.items():
            nb = (x + dx, y + dy, z + dz)
            if nb in vox and not (vox[nb] == "water" and bt != "water"):
                continue
            if (y == min_b[1] and fi == 5) or (x == min_b[0] and fi == 3) or (x == max_b[0] and fi == 2) or (z == min_b[2] and fi == 1) or (z == max_b[2] and fi == 0):
                continue
            c = (x, y, z)
            slices.setdefault((c[n_ax], bt), set()).add((c[u_ax], c[v_ax]))

        base, norm = UNIT_CORNERS[FACE_CORNER_IDX[fi]] + 0.5, FACE_NORMALS_LOCAL[fi]
        for (sv, bt), cells in slices.items():
            while cells:
                u0, v0 = min(cells); w = 1; h = 1
                while w < max_merge and (u0 + w, v0) in cells: w += 1
                while h < max_merge and all((uu, v0 + h) in cells for uu in range(u0, u0 + w)): h += 1
                for uu in range(u0, u0 + w):
                    for vv in range(v0, v0 + h): cells.remove((uu, vv))
                verts = np.zeros((4, 3), np.float32)
                for k in range(4):
                    verts[k, n_ax] = sv + base[k, n_ax]
                    verts[k, u_ax] = u0 + base[k, u_ax] * w
                    verts[k, v_ax] = v0 + base[k, v_ax] * h
                flag = MAT_WATER if bt == "water" else MAT_NORMAL
                if bt == "water" and fi == 4:
                    verts[:, 1] -= 0.16
                tid = tid_map["water_0"] if bt == "water" else (
                    (tid_map["grass_top"] if fi == 4 else (tid_map["dirt"] if fi == 5 else tid_map["grass_side"])) if bt == "grass" else
                    (tid_map["log_top"] if fi in (4, 5) else tid_map["log_side"]) if bt == "log" else tid_map.get(bt, tid_map["dirt"])
                )
                if bt == "water": water_idx.append(len(vl))
                vl.append(verts); nl.append(norm); tl.append(tid); uvl.append([float(w), float(h)]); fll.append(flag)

    for fx, fz, ft in [(-5.5, 4.5, "flower_red"), (5.5, 4.2, "flower_yellow"), (-3.2, 5.4, "flower_yellow"),
                       (3.5, 5.5, "flower_red"), (5.6, -2.5, "flower_red"), (-6.0, -4.5, "flower_yellow"),
                       (6.0, 1.5, "flower_red"), (1.2, -5.8, "flower_yellow")]:
        for dy, sx, sy, tid in [(0.16, 0.10, 0.32, "flower_stem"), (0.36, 0.24, 0.16, ft)]:
            v, n, t, fl = emit_box(mat_trans(fx, dy, fz), sx, sy, sx, [tid_map[tid]] * 6)
            vl.extend(v); nl.extend(n); tl.extend(t); uvl.extend([[1.0, 1.0]] * 6); fll.extend(fl)

    for px, pz in [(-3.5, -3.5), (4.5, -3.5)]:
        v, n, t, fl = emit_box(mat_trans(px, 1.32, pz), 0.16, 0.64, 0.16, [tid_map["torch_wood"]] * 6)
        vl.extend(v); nl.extend(n); tl.extend(t); uvl.extend([[1.0, 1.0]] * 6); fll.extend(fl)
        v, n, t, fl = emit_box(mat_trans(px, 1.72, pz), 0.20, 0.22, 0.20, [tid_map["torch_flame"]] * 6, MAT_EMISSIVE)
        vl.extend(v); nl.extend(n); tl.extend(t); uvl.extend([[1.0, 1.0]] * 6); fll.extend(fl)

    return tuple(np.array(x) for x in (vl, nl, tl, uvl, fll, water_idx))


# ==============================================================================
# 4. ARTICULATED CHARACTER RIGS & PROPS
# ==============================================================================
def build_diamond_sword(M_hand, tid_map, glow=False):
    btid = tid_map["sword_blade_glow" if glow else "sword_blade"]
    parts = [
        (mat_trans(0, -0.02, 0.12), 0.06, 0.06, 0.22, tid_map["sword_hilt"], MAT_NORMAL),
        (mat_trans(0, -0.02, -0.01), 0.10, 0.10, 0.08, tid_map["sword_guard"], MAT_SPECULAR),
        (mat_trans(0, -0.02, 0.26), 0.08, 0.28, 0.08, tid_map["sword_guard"], MAT_SPECULAR),
        (mat_trans(0, -0.02, 0.56), 0.05, 0.12, 0.52, btid, MAT_SPECULAR),
        (mat_trans(0, -0.02, 0.90), 0.05, 0.08, 0.18, btid, MAT_SPECULAR),
    ]
    res = [emit_box(M_hand @ m, sx, sy, sz, [tid] * 6, fl) for m, sx, sy, sz, tid, fl in parts]
    return tuple(np.concatenate([r[k] for r in res]) for k in range(4))


def build_golden_carrot(pos, yaw, pitch, sc, tid_map):
    M = mat_trans(*pos) @ mat_rot_y(yaw) @ mat_rot_x(pitch)
    parts = [
        (0.00, 0.10, 0.14, "gold_carrot"), (0.14, 0.18, 0.16, "gold_carrot"),
        (0.30, 0.24, 0.18, "gold_carrot"), (0.48, 0.16, 0.20, "carrot_leaf"),
    ]
    res = [emit_box(M @ mat_trans(0, y * sc, 0), w * sc, h * sc, w * sc, [tid_map[t]] * 6, MAT_SPECULAR) for y, w, h, t in parts]
    return tuple(np.concatenate([r[k] for r in res]) for k in range(4))


def build_steve(pose, tid_map):
    px, py, pz = pose["pos"]
    drop = pose.get("knee_drop", 0.0)
    hip_y = 0.75 - drop
    M_root = mat_trans(px, py, pz) @ mat_rot_y(pose.get("yaw", 0.0))
    res = []

    leg_h = 0.75 - drop * 0.65
    for sx, rxk, rzk in [(0.125, "l_leg_rx", "l_leg_rz"), (-0.125, "r_leg_rx", "r_leg_rz")]:
        M_l = M_root @ mat_trans(sx, hip_y, 0) @ mat_rot_x(pose.get(rxk, 0)) @ mat_rot_z(pose.get(rzk, 0)) @ mat_trans(0, -leg_h * 0.5, 0)
        res.append(emit_box(M_l, 0.25, leg_h, 0.25, [tid_map["steve_leg"]] * 6))

    M_waist = M_root @ mat_trans(0, hip_y, 0) @ mat_rot_x(pose.get("body_pitch", 0)) @ mat_rot_z(pose.get("body_roll", 0))
    res.append(emit_box(M_waist @ mat_trans(0, 0.375, 0), 0.50, 0.75, 0.25, [
        tid_map["steve_torso_front"], tid_map["steve_torso_back"],
        tid_map["steve_torso_side"], tid_map["steve_torso_side"],
        tid_map["steve_torso_side"], tid_map["steve_torso_side"],
    ]))

    for sx, rxk, rzk, is_r in [(0.375, "l_arm_rx", "l_arm_rz", False), (-0.375, "r_arm_rx", "r_arm_rz", True)]:
        M_sh = M_waist @ mat_trans(sx, 0.68, 0) @ mat_rot_x(pose.get(rxk, 0)) @ mat_rot_z(pose.get(rzk, 0))
        res.append(emit_box(M_sh @ mat_trans(0, -0.31, 0), 0.25, 0.75, 0.25, [tid_map["steve_arm"]] * 6))
        if is_r and pose.get("has_sword", False):
            M_h = M_sh @ mat_trans(0, -0.64, 0.08) @ mat_rot_x(pose.get("sword_pitch", -0.55))
            res.append(build_diamond_sword(M_h, tid_map, pose.get("sword_glow", False)))

    M_head = (M_waist @ mat_trans(0, 0.75, 0) @ mat_rot_y(pose.get("head_yaw", 0))
              @ mat_rot_x(pose.get("head_pitch", 0)) @ mat_rot_z(pose.get("head_roll", 0)) @ mat_trans(0, 0.25, 0))
    res.append(emit_box(M_head, 0.50, 0.50, 0.50, [
        tid_map[f"steve_face_{pose.get('expr', 'happy')}"], tid_map["steve_head_back"],
        tid_map["steve_head_right"], tid_map["steve_head_left"],
        tid_map["steve_head_top"], tid_map["steve_head_back"],
    ]))
    return tuple(np.concatenate([r[k] for r in res]) for k in range(4))


def build_pig(pose, tid_map):
    px, py, pz = pose["pos"]
    sy = pose.get("scale_y", 1.0)
    M_root = mat_trans(px, py, pz) @ mat_rot_y(pose.get("yaw", 0)) @ mat_rot_x(pose.get("body_pitch", 0)) @ mat_rot_z(pose.get("body_roll", 0))
    res = []

    for lx, lz, key in [(0.1875, 0.3125, "fl_rx"), (-0.1875, 0.3125, "fr_rx"), (0.1875, -0.4375, "bl_rx"), (-0.1875, -0.4375, "br_rx")]:
        M_l = M_root @ mat_trans(lx, 0.375 * sy, lz) @ mat_rot_x(pose.get(key, 0)) @ mat_trans(0, -0.1875 * sy, 0)
        res.append(emit_box(M_l, 0.25, 0.375 * sy, 0.25, [tid_map["pig_leg"]] * 6))

    res.append(emit_box(M_root @ mat_trans(0, 0.625 * sy, -0.0625), 0.625, 0.50 * sy, 1.00, [tid_map["pig_skin"]] * 6))
    M_head = (M_root @ mat_trans(0, 0.72 * sy, 0.42) @ mat_rot_y(pose.get("head_yaw", 0))
              @ mat_rot_x(pose.get("head_pitch", 0)) @ mat_rot_z(pose.get("head_roll", 0)) @ mat_trans(0, 0.05, 0.16))
    res.append(emit_box(M_head, 0.50, 0.50, 0.50, [tid_map[f"pig_face_{pose.get('expr', 'cute')}"]] + [tid_map["pig_skin"]] * 5))
    res.append(emit_box(M_head @ mat_trans(0, -0.08 + pose.get("snout_wiggle", 0), 0.29), 0.25, 0.19, 0.09, [tid_map["pig_snout"]] + [tid_map["pig_skin"]] * 5))
    ew = pose.get("ear_wiggle", 0.0)
    for ex in (0.24, -0.24):
        res.append(emit_box(M_head @ mat_trans(ex, 0.20, 0.04) @ mat_rot_z(ew * (1 if ex > 0 else -1)), 0.10, 0.12, 0.06, [tid_map["pig_ear"]] * 6))
    return tuple(np.concatenate([r[k] for r in res]) for k in range(4))


# ==============================================================================
# 5. STORYBOARD & CHOREOGRAPHY (75 SECONDS / 4 ACTS)
# ==============================================================================
def get_scene_state(t):
    cel_pos = None
    if t < 18.0:
        sun_dir = np.array([-0.42, 0.82, 0.38], np.float32)
        sky_top = np.array([232, 160, 76], np.float32) / 255.0
        sky_hor = np.array([252, 232, 198], np.float32) / 255.0
        sun_col = np.array([0.85, 0.95, 1.00], np.float32)
        amb_col = np.array([0.46, 0.44, 0.42], np.float32)
        torch_pow, is_night = 0.15, False
    elif t < 38.0:
        u = smoothstep(18.0, 24.0, t)
        sun_dir = lerp(np.array([-0.42, 0.82, 0.38]), np.array([-0.68, 0.42, 0.50]), u).astype(np.float32)
        sky_top = lerp(np.array([232, 160, 76]), np.array([62, 74, 195]), u) / 255.0
        sky_hor = lerp(np.array([252, 232, 198]), np.array([75, 165, 252]), u) / 255.0
        sun_col = lerp(np.array([0.85, 0.95, 1.00]), np.array([0.48, 0.76, 1.05]), u).astype(np.float32)
        amb_col = lerp(np.array([0.46, 0.44, 0.42]), np.array([0.46, 0.43, 0.54]), u).astype(np.float32)
        torch_pow, is_night = lerp(0.15, 0.55, u), False
    elif t < 58.0:
        u = smoothstep(38.0, 46.0, t)
        sun_dir = lerp(np.array([-0.68, 0.42, 0.50]), np.array([-0.45, 0.58, 0.62]), u).astype(np.float32)
        sky_top = lerp(np.array([62, 74, 195]), np.array([128, 72, 110]), u) / 255.0
        sky_hor = lerp(np.array([75, 165, 252]), np.array([170, 138, 242]), u) / 255.0
        sun_col = lerp(np.array([0.48, 0.76, 1.05]), np.array([0.78, 0.74, 0.98]), u).astype(np.float32)
        amb_col = lerp(np.array([0.38, 0.36, 0.46]), np.array([0.42, 0.38, 0.50]), u).astype(np.float32)
        torch_pow, is_night = lerp(0.55, 1.05, u), False
    else:
        u = smoothstep(58.0, 62.0, t)
        sun_dir = np.array([-0.38, 0.72, 0.48], np.float32)
        sky_top = lerp(np.array([128, 72, 110]), np.array([76, 32, 22]), u) / 255.0
        sky_hor = lerp(np.array([170, 138, 242]), np.array([134, 72, 128]), u) / 255.0
        sun_col = lerp(np.array([0.78, 0.74, 0.98]), np.array([0.72, 0.64, 0.62]), u).astype(np.float32)
        amb_col = np.array([0.36, 0.32, 0.44], np.float32)
        torch_pow, is_night = 1.35, True
        cel_pos = np.array([-10.2, 5.4, -20.0], np.float32)

    sun_dir = (sun_dir / np.linalg.norm(sun_dir)).astype(np.float32)
    if cel_pos is None:
        cel_pos = sun_dir * 26.0

    steve = {"pos": [-1.2, 0.0, 0.0], "yaw": 0.25, "expr": "happy", "l_arm_rz": 0.08, "r_arm_rz": -0.08}
    pig = {"pos": [1.3, 0.0, 0.3], "yaw": -0.35, "expr": "cute"}
    carrot = {"visible": False, "pos": [0.0, 0.35, 0.25], "yaw": t * 2.5, "pitch": 0.15, "scale": 1.0}
    ground_sword = {"visible": False, "pos": [-2.1, 0.92, -1.35], "pitch": 2.85, "yaw": 0.5}
    letterbox = shake = flash = speed_lines = stars_orbit = shockwave = 0.0
    shock_pt = None
    fov = 50.0
    popups = []

    if t < 16.0:  # ACT 1: THE DANCE-OFF
        beat = t * (128.0 / 60.0) * math.pi * 2.0
        ba = abs(math.sin(beat * 0.5))
        steve.update({
            "pos": [-1.15, ba * 0.22, 0.1 + math.sin(beat * 0.25) * 0.25],
            "yaw": 0.25 + math.sin(beat * 0.25) * 0.35 + (smoothstep(5.0, 6.0, t) * math.pi * 2.0 if 5.0 <= t < 6.0 else 0.0),
            "l_arm_rx": math.sin(beat) * 1.15 - 0.5, "r_arm_rx": -math.sin(beat) * 1.15 - 0.5,
            "l_arm_rz": 0.35 + 0.25 * math.cos(beat), "r_arm_rz": -0.35 - 0.25 * math.cos(beat),
            "l_leg_rx": math.sin(beat) * 0.55, "r_leg_rx": -math.sin(beat) * 0.55,
            "head_roll": math.sin(beat * 0.5) * 0.18, "head_pitch": -0.08 + abs(math.sin(beat)) * 0.16,
        })
        if t < 5.0:
            pig.update({"pos": [-6.0, 0.0, -3.5], "yaw": 1.2})
        elif t < 8.0:
            u = smoothstep(5.0, 7.6, t)
            pig.update({"pos": [lerp(-5.5, 1.3, u), abs(math.sin(t * 14.0)) * 0.12 * (1 - smoothstep(7.4, 7.8, t)), lerp(-2.8, 0.3, u)],
                        "yaw": lerp(1.2, -0.55, smoothstep(7.0, 8.0, t))})
            if t < 7.5:
                w = math.sin(t * 14.0) * 0.65
                pig.update({"fl_rx": w, "br_rx": w, "fr_rx": -w, "bl_rx": -w})
            else:
                pig["head_roll"] = 0.42
                popups.append(("?", [1.3, 1.50, 0.3], (255, 255, 120), 1.05))
        else:
            pig.update({
                "pos": [1.25 + math.sin(beat * 0.25) * 0.2, ba * 0.30, 0.3],
                "yaw": -0.35 + (smoothstep(10.5, 11.7, t) * math.pi * 2.0 if t >= 10.5 else math.sin(beat * 0.5) * 0.4),
                "body_roll": math.sin(beat * 0.5) * 0.22,
                "fl_rx": math.sin(beat) * 0.85, "fr_rx": -math.sin(beat) * 0.85,
                "bl_rx": -math.sin(beat) * 0.75, "br_rx": math.sin(beat) * 0.75,
                "ear_wiggle": math.sin(beat * 2.0) * 0.35, "snout_wiggle": math.sin(beat * 2.0) * 0.03,
                "scale_y": 1.0 - ba * 0.10,
            })
        if t < 3.2:
            u = smoothstep(0.0, 3.2, t)
            cam_pos = lerp(np.array([4.6, 3.7, 7.8]), np.array([-0.4, 2.3, 5.6]), u)
            target = lerp(np.array([-0.3, 1.15, 0.0]), np.array([-1.0, 1.1, 0.0]), u)
        elif t < 9.5:
            u = smoothstep(3.2, 9.5, t)
            cam_pos = lerp(np.array([-0.4, 2.3, 5.6]), np.array([0.2, 2.1, 6.2]), u)
            target = lerp(np.array([-1.0, 1.1, 0.0]), np.array([0.1, 0.9, 0.1]), u)
        else:
            ang = (t - 9.5) * 0.42
            cam_pos = np.array([math.sin(ang) * 5.8, 2.2 + math.sin(t * 1.2) * 0.3, math.cos(ang) * 5.8], np.float32)
            target = np.array([0.05, 0.95, 0.15], np.float32)

    elif t < 22.5:  # ACT 2A: GOLDEN CARROT DROP & STARE-DOWN
        carrot["visible"] = True
        u = smoothstep(16.0, 17.4, t)
        carrot["pos"] = [0.0, lerp(5.5, 0.35, u * u), 0.25] if t < 17.5 else [0.0, 0.35 + math.sin(t * 5.0) * 0.07, 0.25]
        if 17.2 < t < 18.4: popups.append(("*DING!*", [0.0, 1.25, 0.25], (80, 235, 255), 1.1))
        steve.update({"pos": [-1.45, 0.0, 0.2], "yaw": 1.48})
        pig.update({"pos": [1.45, 0.0, 0.25], "yaw": -1.48})
        if t < 18.6:
            steve.update({"expr": "shocked", "head_pitch": 0.25}); pig["head_pitch"] = 0.22
            cam_pos, target = np.array([0.0, 2.0, 5.2], np.float32), np.array([0.0, 0.75, 0.2], np.float32)
        elif t < 20.1:
            letterbox = smoothstep(18.6, 19.0, t); steve["expr"] = "angry"; fov = 38.0
            cam_pos, target = np.array([0.0, 1.88, 2.15], np.float32), np.array([-1.42, 1.74, 0.2], np.float32)
            popups.append(("MINE!", [-1.35, 2.08, 0.2], (60, 80, 255), 1.10))
        elif t < 21.5:
            letterbox = 1.0; steve["expr"] = "angry"; pig.update({"expr": "angry", "snout_wiggle": math.sin(t * 28.0) * 0.025}); fov = 38.0
            cam_pos, target = np.array([0.05, 1.10, 2.05], np.float32), np.array([1.28, 0.82, 0.25], np.float32)
            popups.append(("OINK!", [1.15, 1.24, 0.25], (140, 120, 255), 1.10))
        else:
            letterbox = 1.0; pig["expr"] = "angry"
            steve.update({"expr": "angry", "has_sword": True, "sword_glow": True, "r_arm_rx": -1.35, "r_arm_rz": -0.35})
            if t > 21.8: popups.append(("*SHING!*", [-1.2, 2.18, 0.2], (255, 245, 120), 1.05))
            cam_pos, target = np.array([0.0, 1.5, 5.4], np.float32), np.array([0.0, 1.0, 0.2], np.float32)

    elif t < 38.0:  # ACT 2B: EPIC ANIME FIGHT
        letterbox = 1.0
        carrot.update({"visible": True, "pos": [0.0, 0.35 + math.sin(t * 5.0) * 0.06, -1.6]})
        steve.update({"expr": "angry", "has_sword": True, "sword_glow": True})
        pig["expr"] = "angry"

        if t < 27.5:
            u = smoothstep(22.5, 24.5, t)
            sw = math.sin((t - 23.4) * 10.0) if t > 23.4 else 0.0
            steve.update({"pos": [lerp(-1.6, 0.5, u), abs(math.sin(t * 16.0)) * 0.14, 0.25], "yaw": 1.55,
                          "r_arm_rx": -1.2 + sw * 1.4, "body_pitch": 0.25,
                          "l_leg_rx": math.sin(t * 16.0) * 0.65, "r_leg_rx": -math.sin(t * 16.0) * 0.65})
            if t < 25.0:
                lean = smoothstep(23.6, 24.4, t) * (1.0 - smoothstep(24.5, 25.0, t))
                pig.update({"pos": [1.55, 0.0, 0.25], "yaw": -1.55, "body_pitch": -lean * 0.85})
                speed_lines = lean * 0.9
                if 24.0 < t < 24.9: popups.append(("DODGE!", [1.65, 1.58, 0.25], (255, 235, 100), 1.1))
            else:
                u2 = smoothstep(25.0, 27.3, t)
                pig.update({"pos": [lerp(1.55, -1.55, u2), math.sin(u2 * math.pi) * 2.35, 0.25], "yaw": -1.55, "body_pitch": u2 * math.pi * 2.0})
                speed_lines = 0.75
                if 25.6 < t < 26.6: popups.append(("WHOOSH!", [0.0, 2.55, 0.25], (255, 255, 255), 1.0))
            cam_pos = np.array([lerp(-0.4, 0.4, smoothstep(22.5, 27.5, t)), 1.9, 6.2], np.float32)
            target = np.array([0.0, 1.15, 0.25], np.float32)

        elif t < 32.0:
            if t < 28.8:
                u = smoothstep(27.5, 28.75, t)
                pig.update({"pos": [lerp(-2.2, 0.15, u), 0.25 + math.sin(u * math.pi) * 0.45, 0.25], "yaw": 1.55, "body_pitch": 0.35})
                steve.update({"pos": [0.65, 0.0, 0.25], "yaw": 1.55})
                speed_lines = 0.95
            else:
                u = smoothstep(28.8, 31.0, t)
                flash = 0.38 * max(0.0, 1.0 - (t - 28.8) / 0.16)
                shake = 0.24 if t < 29.05 else (0.12 if t < 29.6 else 0.0)
                if t < 29.5:
                    shockwave = (t - 28.8) / 0.7
                    shock_pt = [0.65, 0.95, 0.25]
                steve.update({"expr": "shocked", "pos": [lerp(0.65, 2.8, ease_out_back(u)), math.sin(min(1.0, u * 1.4) * math.pi) * 0.5, 0.25],
                              "yaw": lerp(1.55, -1.55, smoothstep(30.4, 31.6, t)), "body_pitch": -0.35 * (1.0 - u), "r_arm_rx": -0.8})
                pig.update({"pos": [0.1, 0.0, 0.25], "yaw": 1.55})
                if t < 30.3:
                    popups.append(("POW!!", [0.85, 2.15, 0.25], (60, 195, 255), 1.40))
                    popups.append(("-3 HP", [1.85, 2.48, 0.25], (80, 95, 255), 1.05))
            cam_pos, target = np.array([0.8, 1.85, 5.5], np.float32), np.array([0.85, 1.05, 0.25], np.float32)

        else:
            if t < 35.1:
                u = smoothstep(32.0, 35.0, t)
                steve.update({"pos": [lerp(2.7, 0.65, u), math.sin(u * math.pi) * 1.05, 0.25], "yaw": -1.55,
                              "r_arm_rx": lerp(-2.6, -0.3, smoothstep(33.8, 35.0, t)), "sword_pitch": -0.25})
                pig.update({"pos": [-0.2, 0.0, 0.25], "yaw": 1.55})
                speed_lines = 0.7 if t > 33.6 else 0.0
                cam_pos, target = np.array([0.6, 2.35, 6.5], np.float32), np.array([0.6, 1.62, 0.25], np.float32)
            else:
                u = smoothstep(35.1, 36.8, t)
                flash = 0.42 * max(0.0, 1.0 - (t - 35.1) / 0.16)
                shake = 0.26 if t < 35.3 else (0.12 if t < 35.9 else 0.0)
                if t < 35.8:
                    shockwave = (t - 35.1) / 0.7
                    shock_pt = [1.45, 0.75, 0.25]
                steve.update({"pos": [0.55, 0.0, 0.25], "yaw": 1.55, "r_arm_rx": -1.0})
                pig.update({"expr": "dizzy", "pos": [lerp(-0.2, 3.35, min(1.0, u * 1.15)), math.sin(min(1.0, u * 1.2) * math.pi) * 0.9, 0.3],
                            "yaw": -1.55, "body_roll": 0.45 + math.sin(t * 8.0) * 0.08 * (1.0 - smoothstep(36.5, 38.0, t)),
                            "head_yaw": math.sin(t * 7.0) * 0.22})
                stars_orbit = 1.0
                if t < 36.6: popups.append(("BONK!", [1.85, 1.85, 0.3], (50, 225, 255), 1.4))
                cam_pos, target = np.array([2.2, 1.7, 5.0], np.float32), np.array([2.4, 0.85, 0.3], np.float32)

    elif t < 58.0:  # ACT 3: REGRET & THE KISS
        carrot.update({"visible": True, "pos": [0.0, 0.35 + math.sin(t * 3.0) * 0.05, -1.8]})
        letterbox = 1.0 - smoothstep(54.0, 56.5, t)

        if t < 44.5:
            u = smoothstep(38.0, 42.0, t)
            shock_pose = (t >= 43.2)
            steve.update({"pos": [lerp(0.55, 1.70, u), 0.0, 0.3], "yaw": 1.55, "has_sword": True,
                          "r_arm_rx": 0.25 if shock_pose else -1.3,
                          "r_arm_rz": -0.22 if shock_pose else -0.08,
                          "sword_pitch": 0.45 if shock_pose else -0.55,
                          "l_leg_rx": math.sin(t * 6.0) * 0.4 * (1 - u), "r_leg_rx": -math.sin(t * 6.0) * 0.4 * (1 - u),
                          "expr": "angry" if t < 43.2 else "shocked", "head_pitch": 0.14 if shock_pose else 0.0})
            pig.update({"pos": [3.35, 0.0, 0.3], "yaw": -1.55, "body_roll": lerp(0.45, 0.0, smoothstep(39.0, 40.5, t)),
                        "expr": "dizzy" if t < 40.8 else "puppy", "head_pitch": -0.35 if t >= 40.8 else 0.0,
                        "snout_wiggle": math.sin(t * 16.0) * 0.015 if t >= 41.0 else 0.0})
            stars_orbit = max(0.0, 1.0 - smoothstep(39.5, 41.0, t))
            if t < 41.2:
                cam_pos, target = np.array([2.2, 1.65, 4.6], np.float32), np.array([2.4, 0.88, 0.3], np.float32)
            elif t < 43.2:
                fov = 38.0; cam_pos, target = np.array([2.25, 1.06, 1.68], np.float32), np.array([3.12, 0.78, 0.3], np.float32)
            else:
                fov = 39.0; cam_pos, target = np.array([3.02, 1.84, 1.42], np.float32), np.array([1.72, 1.66, 0.3], np.float32)

        elif t < 46.8:
            steve.update({"pos": [1.70, 0.0, 0.3], "yaw": 1.55, "expr": "sad"})
            u_t = smoothstep(44.5, 46.2, t)
            if t < 44.7:
                steve.update({"has_sword": True, "r_arm_rx": -0.45, "r_arm_rz": -0.45})
            else:
                steve["r_arm_rx"] = lerp(-0.45, 0.1, smoothstep(44.7, 45.5, t))
                ground_sword.update({"visible": True, "pitch": lerp(0.0, math.pi * 2.0 + 2.85, u_t),
                                     "pos": [lerp(1.5, -2.1, u_t), lerp(1.6, 0.92, u_t) + math.sin(u_t * math.pi) * 1.4, lerp(0.1, -1.35, u_t)]})
            pig.update({"pos": [3.35, 0.0, 0.3], "yaw": -1.55, "expr": "puppy", "head_pitch": -0.32})
            cam_pos, target = np.array([1.6, 1.65, 4.6], np.float32), np.array([1.9, 1.05, 0.1], np.float32)

        elif t < 53.0:
            ground_sword["visible"] = True
            kb = smoothstep(46.8, 48.8, t) * (1.0 - smoothstep(51.2, 52.8, t))
            steve.update({"pos": [lerp(1.70, 1.72, kb), 0.0, 0.3], "yaw": 1.55, "knee_drop": 0.35 * kb,
                          "body_pitch": 0.46 * kb, "head_pitch": -0.05 * kb, "l_arm_rx": -0.50 * kb, "r_arm_rx": -0.50 * kb,
                          "expr": "kiss" if kb > 0.35 else "sad"})
            pig.update({"pos": [lerp(3.35, 3.27, kb), 0.22 * kb, 0.3], "yaw": -1.55, "body_pitch": -0.20 * kb,
                        "head_pitch": -0.22 * kb, "expr": "blush" if t >= 48.7 else "puppy", "ear_wiggle": math.sin(t * 14.0) * 0.25 * kb})
            if 48.75 <= t <= 51.4: popups.append(("*SMOOCH!*", [2.50, 1.62, 0.3], (180, 110, 255), 1.25))
            ang, dist = lerp(-0.2, 0.55, smoothstep(46.8, 53.0, t)), lerp(4.0, 3.05, kb)
            cam_pos = np.array([2.50 + math.sin(ang) * dist, 1.25 + 0.15 * (1 - kb), 0.3 + math.cos(ang) * dist], np.float32)
            target = np.array([2.50, 0.94, 0.3], np.float32); fov = lerp(46.0, 41.0, kb)

        else:
            ground_sword["visible"] = True; u = smoothstep(53.0, 58.0, t)
            steve.update({"pos": [lerp(1.75, -1.1, u), abs(math.sin(t * 10.0)) * 0.12, 0.2], "yaw": lerp(1.55, 0.2, u),
                          "expr": "wink" if t < 55.5 else "happy",
                          "l_arm_rx": -0.6 + math.sin(t * 10.0) * 0.4, "r_arm_rx": -0.6 - math.sin(t * 10.0) * 0.4})
            pig.update({"pos": [lerp(3.2, 1.15, u), abs(math.sin(t * 12.0)) * 0.25, 0.3 + math.sin(u * math.pi * 2) * 0.7],
                        "yaw": -1.5 + u * math.pi * 2.0, "expr": "blush", "ear_wiggle": math.sin(t * 18.0) * 0.4})
            cam_pos, target = np.array([lerp(2.0, 0.2, u), 1.85, 5.4], np.float32), np.array([lerp(2.2, 0.0, u), 1.0, 0.2], np.float32)

    else:  # ACT 4: VICTORY FINALE DANCE + OUTRO
        ground_sword["visible"] = True
        carrot.update({"visible": True, "pos": [0.0, 1.05 + math.sin(t * 4.5) * 0.14, 0.3], "scale": 1.15})
        beat = t * (128.0 / 60.0) * math.pi * 2.0
        ba = abs(math.sin(beat * 0.5))
        steve.update({
            "pos": [-1.15, ba * 0.26, 0.2], "yaw": 0.22 + math.sin(beat * 0.25) * 0.35,
            "expr": "happy" if int(t) % 3 != 0 else "wink",
            "l_arm_rx": math.sin(beat) * 1.2 - 0.8, "r_arm_rx": -math.sin(beat) * 1.2 - 0.8,
            "l_arm_rz": 0.45, "r_arm_rz": -0.45,
            "l_leg_rx": math.sin(beat) * 0.55, "r_leg_rx": -math.sin(beat) * 0.55,
            "head_roll": math.sin(beat * 0.5) * 0.2,
        })
        pig.update({
            "pos": [1.15, ba * 0.30, 0.25], "yaw": -0.22 + math.sin(beat * 0.25) * 0.35,
            "expr": "wink" if int(t * 2) % 4 == 0 else "blush", "body_roll": math.sin(beat * 0.5) * 0.2,
            "fl_rx": math.sin(beat) * 0.8, "fr_rx": -math.sin(beat) * 0.8,
            "bl_rx": -math.sin(beat) * 0.7, "br_rx": math.sin(beat) * 0.7,
            "ear_wiggle": math.sin(beat * 2.0) * 0.4, "scale_y": 1.0 - ba * 0.12,
        })
        if t < 68.5:
            ang = (t - 58.0) * 0.45
            cam_pos = np.array([math.sin(ang) * 5.6, 2.1 + math.sin(t * 0.9) * 0.3, math.cos(ang) * 5.6], np.float32)
            target = np.array([0.0, 1.0, 0.2], np.float32)
        else:
            u = smoothstep(68.5, 75.0, t)
            cam_pos = lerp(np.array([0.0, 2.2, 5.5]), np.array([2.5, 5.0, 9.8]), u)
            target = np.array([0.0, 1.1, 0.0], np.float32)

    if shake > 0.0:
        cam_pos = cam_pos + np.array([math.sin(t * 95.0) * shake, math.cos(t * 113.0) * shake * 0.8, math.sin(t * 77.0) * shake * 0.5], np.float32)

    return {
        "sun_dir": sun_dir, "cel_pos": cel_pos, "sky_top": sky_top, "sky_hor": sky_hor, "sun_col": sun_col, "amb_col": amb_col,
        "torch_pow": torch_pow, "is_night": is_night, "steve": steve, "pig": pig, "carrot": carrot,
        "ground_sword": ground_sword, "cam_pos": cam_pos.astype(np.float32), "target": target.astype(np.float32),
        "fov": fov, "letterbox": letterbox, "flash": flash, "speed_lines": speed_lines,
        "stars_orbit": stars_orbit, "shockwave": shockwave, "shock_pt": shock_pt, "popups": popups,
    }


# ==============================================================================
# 6. SHADOW MAP & DIRECT-QUAD Z-BUFFER RASTERIZER
# ==============================================================================
def compute_light_basis(sun_dir):
    lf = -sun_dir / np.linalg.norm(sun_dir)
    lr = np.cross(lf, np.array([0.0, 1.0, 0.0], np.float32))
    rn = float(np.linalg.norm(lr))
    lr = lr / rn if rn > 1e-6 else np.array([1.0, 0.0, 0.0], np.float32)
    return lr, np.cross(lr, lf), lf


def project_shadow_tris(verts, norms, sun_dir, lr, lu, lf, sm_size=512, radius=16.0):
    keep = (norms @ sun_dir) > 0.0
    if not keep.any():
        e = np.empty((0, 3), np.float32); return e, e, e
    v = verts[keep]
    sc = (sm_size - 1) / (2.0 * radius)
    sx, sy, lz = (v @ lr + radius) * sc, (radius - v @ lu) * sc, v @ lf
    s = [np.stack([sx[:, k], sy[:, k], lz[:, k]], 1) for k in range(4)]
    return np.concatenate([s[0], s[0]], 0), np.concatenate([s[1], s[2]], 0), np.concatenate([s[2], s[3]], 0)


def rasterize_shadow(sm, t0, t1, t2, sm_size=512):
    xs_all = np.arange(sm_size, dtype=np.float32)[None, :]
    ys_all = np.arange(sm_size, dtype=np.float32)[:, None]
    for i in range(len(t0)):
        x0, y0, z0 = t0[i]; x1, y1, z1 = t1[i]; x2, y2, z2 = t2[i]
        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(area) < 0.25: continue
        if area < 0:
            x1, y1, z1, x2, y2, z2 = x2, y2, z2, x1, y1, z1
            area = -area
        x0i, x1i = max(0, int(min(x0, x1, x2))), min(sm_size - 1, int(max(x0, x1, x2)))
        y0i, y1i = max(0, int(min(y0, y1, y2))), min(sm_size - 1, int(max(y0, y1, y2)))
        if x1i < x0i or y1i < y0i: continue
        xs, ys = xs_all[:, x0i:x1i + 1], ys_all[y0i:y1i + 1, :]
        w0 = (x2 - x1) * (ys - y1) - (y2 - y1) * (xs - x1)
        w1 = (x0 - x2) * (ys - y2) - (y0 - y2) * (xs - x2)
        mask = (w0 >= -0.01) & (w1 >= -0.01) & ((area - w0 - w1) >= -0.01)
        if not mask.any(): continue
        my_l, mx_l = np.nonzero(mask)
        w2 = area - w0[my_l, mx_l] - w1[my_l, mx_l]
        z = (w0[my_l, mx_l] * z0 + w1[my_l, mx_l] * z1 + w2 * z2) / area
        my, mx = my_l + y0i, mx_l + x0i
        zm = z < sm[my, mx]
        if zm.any():
            sm[my[zm], mx[zm]] = z[zm]


def clip_znear(t0, t1, t2, tid, sdot, hemi, flag, tl, sp, zn=0.30):
    cnt = (t0[:, 2] >= zn).astype(np.int32) + (t1[:, 2] >= zn).astype(np.int32) + (t2[:, 2] >= zn).astype(np.int32)
    ai = (cnt == 3)
    part = np.where((cnt == 1) | (cnt == 2))[0]
    if len(part) == 0:
        return t0[ai], t1[ai], t2[ai], tid[ai], sdot[ai], hemi[ai], flag[ai], tl[ai], sp[ai]
    o = [[t0[ai]], [t1[ai]], [t2[ai]], [tid[ai]], [sdot[ai]], [hemi[ai]], [flag[ai]], [tl[ai]], [sp[ai]]]
    pt = [[] for _ in range(9)]
    for idx in part:
        vs = [t0[idx], t1[idx], t2[idx]]
        ins = [v[2] >= zn for v in vs]
        poly = []
        for k in range(3):
            va, vb = vs[k], vs[(k + 1) % 3]
            if ins[k]: poly.append(va)
            if ins[k] != ins[(k + 1) % 3]: poly.append(va + ((zn - va[2]) / (vb[2] - va[2])) * (vb - va))
        for k in range(1, len(poly) - 1):
            for lst, val in zip(pt, (poly[0], poly[k], poly[k + 1], tid[idx], sdot[idx], hemi[idx], flag[idx], tl[idx], sp[idx])):
                lst.append(val)
    if pt[0]:
        for k, dt in enumerate([np.float32]*3 + [np.int32] + [np.float32]*2 + [np.int32] + [np.float32]*2):
            o[k].append(np.array(pt[k], dt))
    return tuple(np.concatenate(lst) for lst in o)


def render_3d_pass(all_v, all_n, all_t, all_uvs, all_flags, state, sm, lr, lu, lf, tex_list, W, H, xs_all, ys_all, yg, star_yx):
    cam_pos, target, sun_dir = state["cam_pos"], state["target"], state["sun_dir"]
    sky_top, sky_hor, sun_col, amb_col, torch_pow = state["sky_top"], state["sky_hor"], state["sun_col"], state["amb_col"], state["torch_pow"]

    c_right, c_up, c_fwd = look_at_basis(cam_pos, target)
    focal = (H * 0.5) / math.tan(math.radians(state["fov"]) * 0.5)

    centers = all_v.mean(axis=1)
    fm = np.einsum("ij,ij->i", centers - cam_pos, all_n) < 0.0
    v_w, n_w, t_id, uv_m, fl_w, c_w = all_v[fm], all_n[fm], all_t[fm], all_uvs[fm], all_flags[fm], centers[fm]

    dv = v_w - cam_pos
    xc, yc, zc = dv @ c_right, dv @ c_up, dv @ c_fwd
    inf = zc.max(axis=1) >= 0.30
    v_w, n_w, t_id, uv_m, fl_w, c_w = v_w[inf], n_w[inf], t_id[inf], uv_m[inf], fl_w[inf], c_w[inf]
    xc, yc, zc = xc[inf], yc[inf], zc[inf]

    v_off = v_w + n_w[:, None, :] * 0.065
    sm_size = sm.shape[0]
    inv_2r = (sm_size - 1) / 32.0
    sm_x, sm_y, lz = (v_off @ lr + 16.0) * inv_2r, (16.0 - v_off @ lu) * inv_2r, v_off @ lf

    sun_dot = np.maximum(0.0, (n_w @ sun_dir + 0.18) / 1.18)
    sky_hemi = 0.5 + 0.5 * n_w[:, 1]

    vdir = cam_pos - c_w
    vdir /= np.maximum(1e-6, np.linalg.norm(vdir, axis=1, keepdims=True))
    hv = vdir + sun_dir[None, :]
    hv /= np.maximum(1e-6, np.linalg.norm(hv, axis=1, keepdims=True))
    spec_l = (np.maximum(0.0, np.einsum("ij,ij->i", n_w, hv)) ** 24) * 0.65

    torch_l = np.zeros(len(v_w), np.float32)
    if torch_pow > 0.02:
        for tp in [np.array([-3.5, 1.85, -3.5], np.float32), np.array([4.5, 1.85, -3.5], np.float32)]:
            tv = tp[None, :] - c_w
            d2 = np.sum(tv * tv, axis=1)
            td = np.maximum(0.15, np.einsum("ij,ij->i", n_w, tv / np.maximum(1e-4, np.sqrt(d2))[:, None]))
            torch_l += (torch_pow * td) / (1.0 + 0.24 * d2)

    M = len(v_w)
    su, sv = uv_m[:, 0:1], uv_m[:, 1:2]
    z0s = np.zeros((M, 1), np.float32)
    u_q, v_q = np.concatenate([z0s, su, su, z0s], 1), np.concatenate([z0s, z0s, sv, sv], 1)
    va = np.stack([xc, yc, zc, u_q, v_q, sm_x, sm_y, lz], axis=2)

    cbuf = np.broadcast_to(sky_top * (1.0 - yg) + sky_hor * yg, (H, W, 3)).copy()
    if state["is_night"]:
        sy_s, sx_s = star_yx
        cbuf[sy_s, sx_s] = [1.0, 0.96, 0.92]
        cbuf[np.minimum(H - 1, sy_s + 1), sx_s] = [0.85, 0.82, 0.90]
    zbuf = np.full((H, W), 1e9, np.float32)
    sm_max, torch_col = sm_size - 2, np.array([0.16, 0.58, 1.05], np.float32)
    xm_vec, ym_vec = xs_all[0], ys_all[:, 0]
    zflat = zbuf.ravel()
    cflat = cbuf.reshape(-1, 3)
    sm_f = sm.ravel()

    def shade_and_write(p0, p1, p2, a0, a1, a2, z_sel, tid, sdot, hemi, flag, tl_v, sp_v, lin_idx):
        tex = tex_list[tid]
        th, tw = tex.shape[:2]
        tu = ((p0 * a0[3] + p1 * a1[3] + p2 * a2[3]) * tw).astype(np.int32) & (tw - 1)
        tv = ((p0 * a0[4] + p1 * a1[4] + p2 * a2[4]) * th).astype(np.int32) & (th - 1)
        albedo = tex[tv, tu]
        if flag == MAT_EMISSIVE:
            col = albedo * 1.15
        else:
            smx = np.maximum(0, np.minimum((p0 * a0[5] + p1 * a1[5] + p2 * a2[5]).astype(np.int32), sm_max))
            smy = np.maximum(0, np.minimum((p0 * a0[6] + p1 * a1[6] + p2 * a2[6]).astype(np.int32), sm_max))
            lzp = p0 * a0[7] + p1 * a1[7] + p2 * a2[7]
            s_base = smy * sm_size + smx
            in_sun = ((lzp <= sm_f[s_base]).view(np.uint8) +
                      (lzp <= sm_f[s_base + 1]).view(np.uint8) +
                      (lzp <= sm_f[s_base + sm_size]).view(np.uint8) +
                      (lzp <= sm_f[s_base + sm_size + 1]).view(np.uint8)).astype(np.float32) * 0.25
            light = (amb_col * (0.78 + 0.34 * hemi))[None, :] + (sun_col * sdot)[None, :] * in_sun[:, None]
            if tl_v > 0.01:
                light += torch_col[None, :] * tl_v
            col = albedo * light
            if flag in (MAT_WATER, MAT_SPECULAR):
                col += (sp_v * in_sun)[:, None] * sun_col[None, :]
            fog = np.minimum(0.70, np.maximum(0.0, (z_sel - 15.0) * (1.0 / 18.0)))[:, None]
            col = col * (1.0 - fog) + sky_hor[None, :] * fog
        np.minimum(col, 1.0, out=col)
        zflat[lin_idx] = z_sel
        cflat[lin_idx] = col

    all4 = (zc.min(axis=1) >= 0.30)
    if all4.any():
        vq = va[all4]
        iz = 1.0 / vq[:, :, 2]
        sx, sy = W * 0.5 + vq[:, :, 0] * iz * focal, H * 0.5 - vq[:, :, 1] * iz * focal
        area012 = (sx[:, 1] - sx[:, 0]) * (sy[:, 2] - sy[:, 0]) - (sy[:, 1] - sy[:, 0]) * (sx[:, 2] - sx[:, 0])
        minx, maxx = sx.min(axis=1), sx.max(axis=1)
        miny, maxy = sy.min(axis=1), sy.max(axis=1)
        idxs = np.where((area012 > 0.5) & (maxx >= 0) & (minx < W) & (maxy >= 0) & (miny < H))[0]
        idxs = idxs[np.argsort(vq[idxs, :, 2].mean(axis=1))]
        qt, qs, qh, qf, qtl, qsp = t_id[all4], sun_dot[all4], sky_hemi[all4], fl_w[all4], torch_l[all4], spec_l[all4]
        z_mins = vq[:, :, 2].min(axis=1)
        for i in idxs:
            xl, xh = max(0, int(minx[i])), min(W - 1, int(maxx[i]))
            yl, yh = max(0, int(miny[i])), min(H - 1, int(maxy[i]))
            if xh < xl or yh < yl: continue
            zb_sub = zbuf[yl:yh + 1, xl:xh + 1]
            if z_mins[i] >= zb_sub.max():
                continue
            x0, x1, x2, x3 = sx[i]; y0, y1, y2, y3 = sy[i]
            xs, ys = xs_all[:, xl:xh + 1], ys_all[yl:yh + 1, :]
            e1 = (x2 - x1) * (ys - y1) - (y2 - y1) * (xs - x1)
            mask = (((x1 - x0) * (ys - y0) - (y1 - y0) * (xs - x0)) >= 0) & (e1 >= 0) & \
                   (((x3 - x2) * (ys - y2) - (y3 - y2) * (xs - x2)) >= 0) & \
                   (((x0 - x3) * (ys - y3) - (y0 - y3) * (xs - x3)) >= 0)
            if not mask.any(): continue
            my_l, mx_l = np.nonzero(mask)
            inv_a = 1.0 / area012[i]
            b0 = e1[my_l, mx_l] * inv_a
            b1 = ((x0 - x2) * (ym_vec[yl + my_l] - y2) - (y0 - y2) * (xm_vec[xl + mx_l] - x2)) * inv_a
            i0, i1, i2 = iz[i, 0], iz[i, 1], iz[i, 2]
            z = 1.0 / (b0 * i0 + b1 * i1 + (1.0 - b0 - b1) * i2)
            zm = z < zb_sub[my_l, mx_l]
            if not zm.any(): continue
            z_sel = z[zm]
            p0, p1 = (b0[zm] * i0) * z_sel, (b1[zm] * i1) * z_sel
            lin_idx = (my_l[zm] + yl) * W + (mx_l[zm] + xl)
            shade_and_write(p0, p1, 1.0 - p0 - p1, vq[i, 0], vq[i, 1], vq[i, 2], z_sel,
                            qt[i], qs[i], qh[i], qf[i], qtl[i], qsp[i], lin_idx)

    part = ~all4
    if part.any():
        vp = va[part]
        t0 = np.concatenate([vp[:, 0], vp[:, 0]], 0)
        t1 = np.concatenate([vp[:, 1], vp[:, 2]], 0)
        t2 = np.concatenate([vp[:, 2], vp[:, 3]], 0)
        dup = lambda a: np.concatenate([a[part], a[part]], 0)
        t0, t1, t2, tid_t, sdot_t, hemi_t, flag_t, torch_t, spec_t = clip_znear(
            t0, t1, t2, dup(t_id), dup(sun_dot), dup(sky_hemi), dup(fl_w), dup(torch_l), dup(spec_l)
        )
        if len(t0) > 0:
            iz0, iz1, iz2 = 1.0 / t0[:, 2], 1.0 / t1[:, 2], 1.0 / t2[:, 2]
            sx0, sy0 = W * 0.5 + t0[:, 0] * iz0 * focal, H * 0.5 - t0[:, 1] * iz0 * focal
            sx1, sy1 = W * 0.5 + t1[:, 0] * iz1 * focal, H * 0.5 - t1[:, 1] * iz1 * focal
            sx2, sy2 = W * 0.5 + t2[:, 0] * iz2 * focal, H * 0.5 - t2[:, 1] * iz2 * focal
            area = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0)
            minx, maxx = np.minimum(sx0, np.minimum(sx1, sx2)), np.maximum(sx0, np.maximum(sx1, sx2))
            miny, maxy = np.minimum(sy0, np.minimum(sy1, sy2)), np.maximum(sy0, np.maximum(sy1, sy2))
            for i in np.where((area > 0.5) & (maxx >= 0) & (minx < W) & (maxy >= 0) & (miny < H))[0]:
                x0, y0, x1, y1, x2, y2, a = sx0[i], sy0[i], sx1[i], sy1[i], sx2[i], sy2[i], area[i]
                xl, xh = max(0, int(minx[i])), min(W - 1, int(maxx[i]))
                yl, yh = max(0, int(miny[i])), min(H - 1, int(maxy[i]))
                if xh < xl or yh < yl: continue
                xs, ys = xs_all[:, xl:xh + 1], ys_all[yl:yh + 1, :]
                w0 = (x2 - x1) * (ys - y1) - (y2 - y1) * (xs - x1)
                w1 = (x0 - x2) * (ys - y2) - (y0 - y2) * (xs - x2)
                mask = (w0 >= 0) & (w1 >= 0) & ((a - w0 - w1) >= 0)
                if not mask.any(): continue
                my_l, mx_l = np.nonzero(mask)
                inv_a = 1.0 / a
                b0, b1 = w0[my_l, mx_l] * inv_a, w1[my_l, mx_l] * inv_a
                z = 1.0 / (b0 * iz0[i] + b1 * iz1[i] + (1.0 - b0 - b1) * iz2[i])
                zm = z < zbuf[yl:yh + 1, xl:xh + 1][my_l, mx_l]
                if not zm.any(): continue
                z_sel = z[zm]
                p0, p1 = (b0[zm] * iz0[i]) * z_sel, (b1[zm] * iz1[i]) * z_sel
                lin_idx = (my_l[zm] + yl) * W + (mx_l[zm] + xl)
                shade_and_write(p0, p1, 1.0 - p0 - p1, t0[i], t1[i], t2[i], z_sel,
                                tid_t[i], sdot_t[i], hemi_t[i], flag_t[i], torch_t[i], spec_t[i], lin_idx)

    return cbuf, zbuf, c_right, c_up, c_fwd, focal


# ==============================================================================
# 7. PARTICLES, SHADER POST-FX & OVERLAYS
# ==============================================================================
def project_point(pt, cam_pos, cr, cu, cf, focal, W, H):
    d = np.array(pt, np.float32) - cam_pos
    zc = float(d @ cf)
    if zc < 0.35: return None
    return int(W * 0.5 + (float(d @ cr) / zc) * focal), int(H * 0.5 - (float(d @ cu) / zc) * focal), zc


def _make_sprite_mask(grid):
    h, w = len(grid), len(grid[0])
    arr = np.zeros((h, w), np.uint8)
    for y, row in enumerate(grid):
        for x, ch in enumerate(row):
            arr[y, x] = int(ch)
    return arr


HEART_MASK = _make_sprite_mask(["01100110", "12211221", "12111111", "11111111", "01111110", "00111100", "00011000"])
NOTE1_MASK = _make_sprite_mask(["001110", "001011", "001001", "001000", "011000", "111000", "111000"])
NOTE2_MASK = _make_sprite_mask(["00111111", "00100001", "00100001", "00100001", "01100011", "11100111", "11100111"])


def draw_pixel_sprite(img, smask, cx, cy, ps, col_bgr):
    ps = max(2, int(ps))
    sh, sw = smask.shape
    pw, ph = sw * ps, sh * ps
    x0, y0 = cx - pw // 2, cy - ph // 2
    H, W = img.shape[:2]
    if x0 >= W or y0 >= H or x0 + pw <= 0 or y0 + ph <= 0: return
    b, g, r = col_bgr
    hi = (min(255, b + 80), min(255, g + 80), min(255, r + 60))
    out = (max(0, b - 115), max(0, g - 115), max(0, r - 115))
    big = np.repeat(np.repeat(smask, ps, axis=0), ps, axis=1)
    # Dark 1px outline around active sprite cells
    pad = cv2.dilate((big > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    ox0, oy0 = max(0, x0), max(0, y0)
    ox1, oy1 = min(W, x0 + pw), min(H, y0 + ph)
    sx0, sy0 = ox0 - x0, oy0 - y0
    sx1, sy1 = sx0 + (ox1 - ox0), sy0 + (oy1 - oy0)
    roi = img[oy0:oy1, ox0:ox1]
    b_sub = big[sy0:sy1, sx0:sx1]
    p_sub = pad[sy0:sy1, sx0:sx1]
    roi[(p_sub > 0) & (b_sub == 0)] = out
    roi[b_sub == 1] = col_bgr
    roi[b_sub == 2] = hi


def draw_outlined_text(img, text, pos, scale, color, thickness=2, outline=5):
    font = cv2.FONT_HERSHEY_DUPLEX
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x, y = int(pos[0]) - tw // 2, int(pos[1]) + th // 2
    cv2.putText(img, text, (x, y), font, scale, (18, 16, 22), thickness + outline, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def apply_post_fx(cbuf, zbuf, state, t, cr, cu, cf, focal, W, H, vignette):
    cam_pos = state["cam_pos"]
    small = cv2.resize(cbuf, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    np.subtract(small, 0.72, out=small)
    np.maximum(small, 0.0, out=small)
    small *= 1.65
    bright = cv2.GaussianBlur(small, (0, 0), 7.0)
    img_f = cbuf
    img_f += cv2.resize(bright, (W, H), interpolation=cv2.INTER_LINEAR) * 0.55
    np.minimum(img_f, 1.0, out=img_f)

    cel = project_point(state["cel_pos"], cam_pos, cr, cu, cf, focal, W, H)
    if cel and -W * 0.3 < cel[0] < W * 1.3 and -H * 0.3 < cel[1] < H * 1.3:
        yy, xx = np.ogrid[:H:4, :W:4]
        dist2 = ((xx * 4 - cel[0]) ** 2 + (yy * 4 - cel[1]) ** 2).astype(np.float32) / ((W * 0.42) ** 2)
        halo = np.exp(-dist2 * 4.5)[:, :, None] * (state["sun_col"] * (0.28 if state["is_night"] else 0.34))
        img_f += cv2.resize(halo, (W, H), interpolation=cv2.INTER_LINEAR)
        np.minimum(img_f, 1.0, out=img_f)

    if state["flash"] > 0.01:
        fl = state["flash"]
        img_f *= (1.0 - fl)
        img_f += fl
    img_f *= vignette
    np.clip(img_f, 0.0, 1.0, out=img_f)
    img_f *= 255.0
    img = img_f.astype(np.uint8)

    if state["shockwave"] > 0.0 and state["shock_pt"] is not None:
        pr = project_point(state["shock_pt"], cam_pos, cr, cu, cf, focal, W, H)
        if pr:
            sw_u = state["shockwave"]
            rad = max(8, int(sw_u * W * 0.38))
            thick = max(2, int((1.0 - sw_u) * 12 * H / 720))
            cv2.circle(img, (pr[0], pr[1]), rad, (120, 235, 255), thick, cv2.LINE_AA)
            cv2.circle(img, (pr[0], pr[1]), int(rad * 0.72), (255, 255, 255), max(1, thick // 2), cv2.LINE_AA)

    if t < 16.0 or t >= 58.0:
        cols = [(80, 235, 255), (255, 130, 230), (120, 255, 160), (255, 200, 90)]
        for k in range(5):
            age = (t * 1.3 + k * 0.42) % 2.1
            pr = project_point((-3.5 + math.sin(age * 4 + k) * 0.45, 1.15 + age * 1.15, -2.5 + math.cos(age * 3 + k) * 0.35), cam_pos, cr, cu, cf, focal, W, H)
            if pr and 0 <= pr[0] < W and 0 <= pr[1] < H and pr[2] < zbuf[pr[1], pr[0]] + 0.4:
                draw_pixel_sprite(img, NOTE2_MASK if k % 2 else NOTE1_MASK, pr[0], pr[1], max(2, int((6.5 / pr[2]) * H / 720)), cols[k % 4])

    if t >= 36.0:
        for px0, pz0 in [(-3.5, -3.5), (4.5, -3.5)]:
            for k in range(3):
                age = (t * 1.6 + k * 0.5) % 1.5
                pr = project_point((px0 + math.sin(age * 8 + k) * 0.14, 1.85 + age * 0.9, pz0), cam_pos, cr, cu, cf, focal, W, H)
                if pr and 0 <= pr[0] < W and 0 <= pr[1] < H and pr[2] < zbuf[pr[1], pr[0]] + 0.3:
                    cv2.circle(img, (pr[0], pr[1]), max(2, int(4 * H / 720)), (60, 195, 255), -1)
        for k in range(14):
            pr = project_point((math.sin(t * 0.7 + k * 1.7) * 5.2, 0.7 + abs(math.sin(t * 1.1 + k * 2.3)) * 2.4, math.cos(t * 0.6 + k * 1.3) * 4.8), cam_pos, cr, cu, cf, focal, W, H)
            if pr and 0 <= pr[0] < W and 0 <= pr[1] < H and pr[2] < zbuf[pr[1], pr[0]] + 0.3:
                rad = max(2, int((2 + 3 * (0.5 + 0.5 * math.sin(t * 6 + k * 2))) * H / 720))
                cv2.circle(img, (pr[0], pr[1]), rad + 3, (40, 140, 160), -1); cv2.circle(img, (pr[0], pr[1]), rad, (140, 255, 255), -1)

    if state["stars_orbit"] > 0.05:
        pp = state["pig"]["pos"]
        for k in range(3):
            ang = t * 5.2 + k * 2.0944
            pr = project_point((pp[0] + math.cos(ang) * 0.52, pp[1] + 1.35, pp[2] + math.sin(ang) * 0.52), cam_pos, cr, cu, cf, focal, W, H)
            if pr and 0 <= pr[0] < W and 0 <= pr[1] < H:
                draw_outlined_text(img, "*", (pr[0], pr[1]), 1.3 * H / 720, (50, 240, 255), 3, 4)

    if 48.6 <= t <= 75.0:
        for k in range(22 if t <= 56.0 else 12):
            age = ((t - 48.6) * (1.1 if t <= 56.0 else 0.75) + k * 0.23) % 2.2
            ang = k * 2.39996
            sp = 2.1 if t <= 56.0 else 3.4
            pr = project_point(((2.50 if t <= 55.0 else 0.0) + math.cos(ang) * (0.2 + age * sp * 0.5), 1.0 + age * 1.45,
                                (0.3 if t <= 55.0 else 0.2) + math.sin(ang) * (0.2 + age * sp * 0.5)), cam_pos, cr, cu, cf, focal, W, H)
            if pr and 0 <= pr[0] < W and 0 <= pr[1] < H and pr[2] < zbuf[pr[1], pr[0]] + 0.5:
                draw_pixel_sprite(img, HEART_MASK, pr[0], pr[1], max(2, int((7.2 / pr[2]) * (H / 720.0) * (1.0 - age * 0.28))), (140, 75, 255) if k % 2 == 0 else (95, 50, 245))

    if 28.8 <= t <= 30.2 or 35.1 <= t <= 36.8:
        org = (0.85, 0.35, 0.25) if t < 32.0 else (1.55, 0.45, 0.3)
        ti = t - (28.8 if t < 32.0 else 35.1)
        for k in range(12):
            ang = k * 0.5236 + 0.2
            pr = project_point((org[0] + math.cos(ang) * ti * 2.1, org[1] + abs(math.sin(ang * 2)) * ti * 1.3, org[2] + math.sin(ang) * ti * 2.1), cam_pos, cr, cu, cf, focal, W, H)
            if pr and 0 <= pr[0] < W and 0 <= pr[1] < H:
                sz = max(4, int((18 - ti * 9) * H / 720))
                sh = 235 if k % 2 == 0 else 205
                cv2.rectangle(img, (pr[0] - sz, pr[1] - sz), (pr[0] + sz, pr[1] + sz), (sh, sh, sh), -1)
                cv2.rectangle(img, (pr[0] - sz, pr[1] - sz), (pr[0] + sz, pr[1] + sz), (140, 140, 145), 1)

    if state["speed_lines"] > 0.05:
        rng_l = np.random.default_rng(int(t * 24))
        for _ in range(int(34 * state["speed_lines"])):
            ang = float(rng_l.uniform(0, 6.283))
            r1 = float(rng_l.uniform(0.32, 0.46)) * W
            cv2.line(img, (int(W * 0.5 + math.cos(ang) * r1), int(H * 0.5 + math.sin(ang) * r1)),
                     (int(W * 0.5 + math.cos(ang) * 0.72 * W), int(H * 0.5 + math.sin(ang) * 0.72 * W)), (255, 255, 255), max(1, int(2 * H / 720)), cv2.LINE_AA)

    for text, pt3, col, scm in state["popups"]:
        pr = project_point(pt3, cam_pos, cr, cu, cf, focal, W, H)
        if pr:
            px, py = pr[0], max(int(H * 0.16), pr[1]) if state["letterbox"] > 0.5 else pr[1]
            draw_outlined_text(img, text, (px, py), scm * (H / 720.0) * 1.05, col, 3, 5)
            if text == "-3 HP":
                draw_pixel_sprite(img, HEART_MASK, px + int(82 * H / 720), py, max(3, int(4 * H / 720)), (95, 50, 245))

    if state["letterbox"] > 0.01:
        bh = int(H * 0.095 * state["letterbox"])
        if bh > 0:
            img[:bh, :] = 12; img[H - bh:, :] = 12

    if 0.3 <= t <= 3.0:
        pop = ease_out_back(smoothstep(0.3, 0.85, t)) * (1.0 - smoothstep(2.4, 3.0, t))
        if pop > 0.05:
            draw_outlined_text(img, "STEVE vs. PIG", (W // 2, int(H * 0.19)), 1.95 * pop * (H / 720), (80, 230, 255), 4, 8)
            draw_outlined_text(img, "THE LOVE STORY", (W // 2, int(H * 0.29)), 0.95 * pop * (H / 720), (190, 145, 255), 2, 5)

    if t >= 69.5:
        uo = ease_out_back(smoothstep(69.5, 70.6, t))
        draw_outlined_text(img, "THANKS FOR WATCHING!", (W // 2, int(H * 0.20)), 1.45 * uo * (H / 720), (255, 255, 255), 3, 7)
        p = 1.0 + 0.08 * math.sin(t * 8.0)
        bw, bh = int(340 * uo * (W / 1280) * p), int(64 * uo * (H / 720) * p)
        if bw > 20 and bh > 12:
            bx1, by1 = W // 2 - bw // 2, int(H * 0.78) - bh // 2
            cv2.rectangle(img, (bx1, by1), (bx1 + bw, by1 + bh), (38, 38, 225), -1)
            cv2.rectangle(img, (bx1, by1), (bx1 + bw, by1 + bh), (255, 255, 255), 3)
            draw_outlined_text(img, "LIKE & SUBSCRIBE!", (W // 2, int(H * 0.78)), 0.88 * uo * p * (H / 720), (255, 255, 255), 2, 4)
            draw_pixel_sprite(img, HEART_MASK, W // 2 + bw // 2 + int(34 * H / 720), int(H * 0.78), int(5 * p * H / 720), (130, 75, 255))

    return img


# ==============================================================================
# 8. PROCEDURAL CHIPTUNE SOUNDTRACK & SFX
# ==============================================================================
def synthesize_audio(wav_path, duration=75.0, sr=22050):
    N = int(duration * sr)
    buf = np.zeros(N, dtype=np.float32)

    def note(s, d, f, wt="square", amp=0.14):
        if f <= 0 or s >= duration: return
        i0, i1 = max(0, int(s * sr)), min(N, int((s + d) * sr))
        if i1 <= i0: return
        tt = np.arange(i1 - i0, dtype=np.float32) / sr
        env = np.minimum(1.0, tt / 0.012) * np.exp(-tt * (3.8 / max(0.08, d)))
        ph = 2.0 * math.pi * f * tt
        w = np.where(np.sin(ph) >= 0, 1.0, -1.0).astype(np.float32) if wt == "square" else ((2.0 / math.pi) * np.arcsin(np.sin(ph)) if wt == "tri" else np.sin(ph))
        buf[i0:i1] += w * env * amp

    def kick(s, amp=0.22):
        i0, i1 = int(s * sr), min(N, int(s * sr) + int(0.14 * sr))
        if i1 <= i0 or i0 < 0: return
        tt = np.arange(i1 - i0, dtype=np.float32) / sr
        buf[i0:i1] += np.sin(2.0 * math.pi * np.cumsum(135.0 * np.exp(-tt * 24.0) + 38.0) / sr) * np.exp(-tt * 18.0) * amp

    def impact(s, amp=0.40):
        i0, i1 = int(s * sr), min(N, int(s * sr) + int(0.28 * sr))
        if i1 <= i0 or i0 < 0: return
        tt = np.arange(i1 - i0, dtype=np.float32) / sr
        nz = np.random.default_rng(int(s * 100)).uniform(-1, 1, i1 - i0).astype(np.float32)
        buf[i0:i1] += (nz * 0.55 + np.sin(2.0 * math.pi * (110.0 * np.exp(-tt * 14.0)) * tt) * 0.85) * np.exp(-tt * 12.0) * amp

    def shing(s):
        i0, i1 = int(s * sr), min(N, int(s * sr) + int(0.32 * sr))
        if i1 <= i0 or i0 < 0: return
        tt = np.arange(i1 - i0, dtype=np.float32) / sr
        buf[i0:i1] += np.sin(2.0 * math.pi * (1400.0 + tt * 2600.0) * tt) * np.exp(-tt * 9.0) * 0.20

    def smooch(s):
        i0, i1 = int(s * sr), min(N, int(s * sr) + int(0.22 * sr))
        if i1 <= i0 or i0 < 0: return
        tt = np.arange(i1 - i0, dtype=np.float32) / sr
        buf[i0:i1] += np.sin(2.0 * math.pi * (450.0 + np.sin(tt * 28.0) * 180.0 + tt * 900.0) * tt) * np.exp(-tt * 11.0) * 0.25

    step = 60.0 / 128.0 / 2.0
    mel_d = [523.25, 659.25, 783.99, 659.25, 880.00, 783.99, 659.25, 587.33]
    bas_d = [130.81, 130.81, 164.81, 196.00, 174.61, 174.61, 196.00, 146.83]
    for st, en in [(0.0, 16.0), (58.0, 75.0)]:
        tc, i = st, 0
        while tc < en:
            note(tc, step * 0.85, mel_d[i % 8], "square", 0.10)
            note(tc, step * 0.9, bas_d[(i // 2) % 8], "tri", 0.16)
            if i % 2 == 0: kick(tc, 0.20)
            tc += step; i += 1

    note(17.2, 0.55, 1318.5, "sine", 0.22); note(17.32, 0.65, 1760.0, "sine", 0.20); shing(21.7)
    step_b, mel_b, tc, i = 60.0 / 152.0 / 2.0, [329.63, 392.00, 493.88, 440.00, 392.00, 349.23, 329.63, 293.66], 22.0, 0
    while tc < 37.5:
        note(tc, step_b * 0.8, mel_b[i % 8], "square", 0.11)
        note(tc, step_b * 0.85, 110.0 if (i // 4) % 2 == 0 else 98.0, "tri", 0.16)
        if i % 2 == 0: kick(tc, 0.22)
        tc += step_b; i += 1
    shing(23.5); impact(28.8, 0.42); impact(35.1, 0.46)

    rom = [523.25, 659.25, 783.99, 1046.5, 783.99, 659.25, 587.33, 698.46, 880.0, 1046.5]
    tc, i = 38.2, 0
    while tc < 57.6:
        note(tc, 0.42, rom[i % len(rom)], "sine", 0.14)
        if i % 3 == 0: note(tc, 0.85, 261.63 if (i // 6) % 2 == 0 else 220.0, "tri", 0.12)
        tc += 0.34; i += 1
    smooch(48.8)
    for k in range(6): note(49.1 + k * 0.14, 0.35, 880.0 + k * 140.0, "sine", 0.12)

    pcm = (np.clip(np.tanh(buf * 1.15) * 0.85, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(pcm.tobytes())


# ==============================================================================
# 9. MULTIPROCESSING RENDER DRIVER
# ==============================================================================
_G = {}


def _init_worker(w, h, fps):
    tid_map, tex_list = build_textures()
    vox = build_world_voxels()
    tv, tn, tt, tuv, tfl, water_idx = greedy_mesh_voxels(vox, tid_map, max_merge=4)
    yv = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xv = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    vignette = (1.0 - 0.24 * (xv * xv * 0.65 + yv * yv))[:, :, None].astype(np.float32)
    rng_s = np.random.default_rng(99)
    star_yx = (rng_s.integers(0, int(h * 0.56), 140), rng_s.integers(0, w, 140))
    _G.update({
        "W": w, "H": h, "fps": fps, "tid_map": tid_map, "tex_list": tex_list,
        "tv": tv, "tn": tn, "tt": tt, "tuv": tuv, "tfl": tfl, "water_idx": water_idx,
        "water_tids": np.array([tid_map[f"water_{k}"] for k in range(8)], np.int32),
        "xs_all": np.arange(w, dtype=np.float32)[None, :],
        "ys_all": np.arange(h, dtype=np.float32)[:, None],
        "yg": np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None],
        "vignette": vignette, "star_yx": star_yx,
        "sm_key": None, "sm_static": None, "lbasis": None,
    })


def render_single_frame(frame_idx):
    W, H, fps = _G["W"], _G["H"], _G["fps"]
    t = frame_idx / float(fps)
    t_anim = 28.82 if abs(t - 28.85) < 0.045 else (35.12 if abs(t - 35.15) < 0.045 else t)
    st, tm = get_scene_state(t_anim), _G["tid_map"]

    tt = _G["tt"].copy()
    tt[_G["water_idx"]] = _G["water_tids"][int(t * 6.0) % 8]

    dyn = []
    jbp = 1.0 + (0.08 * abs(math.sin(t * (128.0 / 60.0) * math.pi)) if (t < 16.0 or t >= 58.0) else 0.0)
    dyn.append(emit_box(mat_trans(-3.5, 0.5 * jbp, -2.5), 2.0 - jbp, jbp, 2.0 - jbp,
                        [tm["jukebox_side"]] * 4 + [tm["jukebox_top"], tm["jukebox_side"]]))
    dyn.append(build_steve(st["steve"], tm))
    dyn.append(build_pig(st["pig"], tm))
    if st["carrot"]["visible"]:
        c = st["carrot"]
        dyn.append(build_golden_carrot(c["pos"], c["yaw"], c["pitch"], c["scale"], tm))
    if st["ground_sword"]["visible"]:
        gs = st["ground_sword"]
        dyn.append(build_diamond_sword(mat_trans(*gs["pos"]) @ mat_rot_y(gs["yaw"]) @ mat_rot_x(gs["pitch"]), tm, glow=True))

    cast_v = np.concatenate([d[0] for d in dyn], 0)
    cast_n = np.concatenate([d[1] for d in dyn], 0)

    for cx, cy, cz, sx, sy, sz in [(-9, 13.8, -6, 4.2, 0.85, 2.5), (4, 14.5, -9, 5.0, 0.9, 3.0),
                                   (-3, 13.5, 5, 3.6, 0.8, 2.2), (9, 14.2, 3.5, 4.0, 0.85, 2.6)]:
        dyn.append(emit_box(mat_trans(((cx + t * 0.22 + 16.0) % 32.0) - 16.0, cy, cz), sx, sy, sz, [tm["cloud"]] * 6, MAT_EMISSIVE))
    csz = 2.6 if st["is_night"] else 3.4
    dyn.append(emit_box(mat_trans(*st["cel_pos"]), csz, csz, csz, [tm["moon_tex" if st["is_night"] else "sun_tex"]] * 6, MAT_EMISSIVE))

    dv, dn, dt, dfl = (np.concatenate([d[k] for d in dyn], 0) for k in range(4))
    duv = np.ones((len(dv), 2), np.float32)

    sd = st["sun_dir"]
    skey = (round(float(sd[0]), 2), round(float(sd[1]), 2), round(float(sd[2]), 2))
    if _G["sm_key"] != skey:
        lr, lu, lf = compute_light_basis(sd)
        sm_s = np.full((512, 512), 1e9, np.float32)
        rasterize_shadow(sm_s, *project_shadow_tris(_G["tv"], _G["tn"], sd, lr, lu, lf))
        _G["sm_static"], _G["lbasis"], _G["sm_key"] = sm_s, (lr, lu, lf), skey

    lr, lu, lf = _G["lbasis"]
    sm = _G["sm_static"].copy()
    rasterize_shadow(sm, *project_shadow_tris(cast_v, cast_n, sd, lr, lu, lf))

    cbuf, zbuf, cr, cu, cf, focal = render_3d_pass(
        np.concatenate([_G["tv"], dv], 0), np.concatenate([_G["tn"], dn], 0),
        np.concatenate([tt, dt], 0), np.concatenate([_G["tuv"], duv], 0),
        np.concatenate([_G["tfl"], dfl], 0), st, sm, lr, lu, lf, _G["tex_list"],
        W, H, _G["xs_all"], _G["ys_all"], _G["yg"], _G["star_yx"]
    )
    return apply_post_fx(cbuf, zbuf, st, t, cr, cu, cf, focal, W, H, _G["vignette"])


def main():
    p = argparse.ArgumentParser(description="Render 3D Minecraft Cartoon (Steve vs Pig)")
    p.add_argument("--out", default="minecraft_cartoon.mp4")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--duration", type=float, default=75.0)
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--no-audio", action="store_true")
    args = p.parse_args()

    W, H, fps, dur = args.width, args.height, args.fps, args.duration
    f0 = int(round(args.start * fps))
    nf = int(round(dur * fps))
    workers = args.workers if args.workers > 0 else max(1, min(4, os.cpu_count() or 1))
    ffmpeg = shutil.which("ffmpeg")
    has_audio = bool(ffmpeg) and (not args.no_audio)
    tmp_v = args.out + ".silent.mp4" if ffmpeg else args.out
    tmp_w = args.out + ".audio.wav"

    print(f"=== STEVE vs. PIG ({W}x{H} @ {fps}fps, frames {f0}..{f0+nf-1}, {dur:.1f}s, workers={workers}) ===")
    t0 = time.perf_counter()
    if has_audio:
        synthesize_audio(tmp_w, duration=args.start + dur)

    if ffmpeg:
        cmd_enc = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
                   "-s", f"{W}x{H}", "-pix_fmt", "bgr24", "-r", str(fps), "-i", "-",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-threads", "2", "-pix_fmt", "yuv420p"]
        if not has_audio:
            cmd_enc.extend(["-movflags", "+faststart"])
        cmd_enc.append(tmp_v if has_audio else args.out)
        enc_proc = subprocess.Popen(cmd_enc, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        def write_fn(fr):
            enc_proc.stdin.write(fr.tobytes())
    else:
        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        if not writer.isOpened():
            raise RuntimeError(f"Cannot open VideoWriter for {args.out}")
        write_fn = writer.write

    if workers == 1:
        _init_worker(W, H, fps)
        for idx in range(nf):
            write_fn(render_single_frame(f0 + idx))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(W, H, fps)) as ex:
            for idx, frame in enumerate(ex.map(render_single_frame, range(f0, f0 + nf), chunksize=2)):
                write_fn(frame)
                if (idx + 1) % (fps * 5) == 0 or idx + 1 == nf:
                    print(f"  Rendered {idx + 1}/{nf} ({(idx + 1) / nf * 100:.0f}%) in {time.perf_counter() - t0:.1f}s", flush=True)

    if ffmpeg:
        enc_proc.stdin.flush()
        enc_proc.stdin.close()
        err = enc_proc.stderr.read()
        enc_proc.wait()
        if enc_proc.returncode != 0:
            raise RuntimeError(f"FFmpeg encode failed:\n{err.decode(errors='ignore')}")
        if has_audio:
            cmd_mux = [ffmpeg, "-y", "-i", tmp_v, "-ss", f"{args.start:.3f}", "-i", tmp_w,
                       "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", args.out]
            res = subprocess.run(cmd_mux, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"FFmpeg mux failed:\n{res.stderr}")
            os.remove(tmp_v)
            if os.path.exists(tmp_w):
                os.remove(tmp_w)
    else:
        writer.release()

    print(f"DONE! {args.out} ({os.path.getsize(args.out) / 1048576:.2f} MB) in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
