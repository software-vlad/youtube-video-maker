#!/usr/bin/env python3
"""
Fern-Style 3D Animated Documentary: "TRANSIT PROTOCOL" (2m 30s / 150s)
Pure Python + NumPy + OpenCV (+ FFmpeg H.264 + procedural dark-ambient audio)

Features:
- Smooth-shaded articulated 3D Mannequins (spherical joints, tapered limbs, suits, rim glow)
- Perspective-correct 1/z Z-Buffer + dynamic orthographic PCF Shadow Map + Phong + Fresnel Rim + DOF
- Act 1: Inside & Outside the Black Stretch Limo (passing D.C. lights & Washington Monument)
- Act 2: Airport Tarmac, Limo Arrival & Step-by-Step Climbing Up Airplane Airstairs
- Act 3: Inside VIP Jet Cabin Briefing + Exterior Aerial Flight Through 3D Clouds
- Act 4: White House Portico Arrival, Walking Between Columns & Through Opening Doors
- Act 5: White House Grand Corridor + Oval Office Resolute Desk Briefing
- Act 6: Dramatic Pull-Back Epilogue & Documentary End Card

Run full 150s 720p render:
    python fern_documentary.py
Quick visual inspection across all 6 acts (writes PNGs to ./previews):
    python fern_documentary.py --keyframes
Fast 540p draft preview:
    python fern_documentary.py --width 960 --height 540 --out preview_540p.mp4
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
# 1. MATH, TRANSFORMS & EASING
# ==============================================================================
MAT_MATTE = 0
MAT_SUIT = 1
MAT_GLOSS = 2
MAT_GLASS = 3
MAT_EMISSIVE = 4
MAT_CARPET = 5


def clamp01(t):
    return 0.0 if t < 0.0 else (1.0 if t > 1.0 else float(t))


def lerp(a, b, t):
    return a + (b - a) * t


def smoothstep(e0, e1, x):
    t = clamp01((x - e0) / max(1e-6, e1 - e0))
    return t * t * (3.0 - 2.0 * t)


def ease_out_cubic(t):
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out(t):
    t = clamp01(t)
    return 2.0 * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 2) / 2.0


def mat_trans(x, y, z):
    m = np.eye(4, dtype=np.float32)
    m[0, 3], m[1, 3], m[2, 3] = float(x), float(y), float(z)
    return m


def mat_rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], np.float32)


def mat_rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]], np.float32)


def mat_rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)


def mat_scale(sx, sy, sz):
    return np.diag([float(sx), float(sy), float(sz), 1.0]).astype(np.float32)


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


# ==============================================================================
# 2. UNIT 3D SMOOTH PRIMITIVES (STRICTLY CCW OUTWARD WINDING)
# ==============================================================================
def _make_unit_sphere(segs=12, rings=8):
    pts = []
    for r in range(rings + 1):
        phi = math.pi * r / rings
        y = math.cos(phi)
        rad = math.sin(phi)
        row = []
        for s in range(segs):
            th = 2.0 * math.pi * s / segs
            row.append([rad * math.cos(th), y, rad * math.sin(th)])
        pts.append(row)
    pts = np.array(pts, dtype=np.float32)
    tris = []
    for r in range(rings):
        for s in range(segs):
            sn = (s + 1) % segs
            p00, p01 = pts[r, s], pts[r, sn]
            p10, p11 = pts[r + 1, s], pts[r + 1, sn]
            if r > 0:
                tris.append([p00, p01, p11])
            if r < rings - 1:
                tris.append([p00, p11, p10])
    tris = np.array(tris, dtype=np.float32)
    return tris, tris.copy()


def _make_unit_box(subdiv=(1, 1, 1)):
    sx, sy, sz = subdiv
    tris = []
    norms = []
    faces = [
        ([0, 0, 1],  [1, 0, 0],  [0, 1, 0],  sx, sy),   # +Z
        ([0, 0, -1], [-1, 0, 0], [0, 1, 0],  sx, sy),   # -Z
        ([1, 0, 0],  [0, 0, -1], [0, 1, 0],  sz, sy),   # +X
        ([-1, 0, 0], [0, 0, 1],  [0, 1, 0],  sz, sy),   # -X
        ([0, 1, 0],  [1, 0, 0],  [0, 0, -1], sx, sz),   # +Y
        ([0, -1, 0], [1, 0, 0],  [0, 0, 1],  sx, sz),   # -Y
    ]
    for n, u, v, nu, nv in faces:
        n = np.array(n, np.float32)
        u = np.array(u, np.float32)
        v = np.array(v, np.float32)
        center = n * 0.5
        for iu in range(nu):
            u0 = -0.5 + iu / nu
            u1 = -0.5 + (iu + 1) / nu
            for iv in range(nv):
                v0 = -0.5 + iv / nv
                v1 = -0.5 + (iv + 1) / nv
                p00 = center + u * u0 + v * v0
                p10 = center + u * u1 + v * v0
                p11 = center + u * u1 + v * v1
                p01 = center + u * u0 + v * v1
                tris.append([p00, p10, p11]); norms.append([n, n, n])
                tris.append([p00, p11, p01]); norms.append([n, n, n])
    return np.array(tris, np.float32), np.array(norms, np.float32)


def _make_tapered_cyl(r0, r1, h, segs=12, cap0=True, cap1=True):
    tris, norms = [], []
    y0, y1 = -0.5 * h, 0.5 * h
    slope = (r0 - r1) / max(1e-5, h)
    for s in range(segs):
        sn = (s + 1) % segs
        a0, a1 = 2.0 * math.pi * s / segs, 2.0 * math.pi * sn / segs
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        p00 = [r0 * c0, y0, r0 * s0]; p01 = [r0 * c1, y0, r0 * s1]
        p10 = [r1 * c0, y1, r1 * s0]; p11 = [r1 * c1, y1, r1 * s1]
        n0 = np.array([c0, slope, s0], np.float32); n0 /= np.linalg.norm(n0)
        n1 = np.array([c1, slope, s1], np.float32); n1 /= np.linalg.norm(n1)
        tris.append([p00, p10, p11]); norms.append([n0, n0, n1])
        tris.append([p00, p11, p01]); norms.append([n0, n1, n1])
        if cap0 and r0 > 1e-5:
            tris.append([[0, y0, 0], p00, p01]); norms.append([[0, -1, 0]] * 3)
        if cap1 and r1 > 1e-5:
            tris.append([[0, y1, 0], p11, p10]); norms.append([[0, 1, 0]] * 3)
    return np.array(tris, np.float32), np.array(norms, np.float32)


def _make_wedge():
    p_bl = np.array([-0.5, 0.0,  0.5], np.float32)
    p_br = np.array([ 0.5, 0.0,  0.5], np.float32)
    p_tp = np.array([ 0.0, 1.0,  0.5], np.float32)
    q_bl = np.array([-0.5, 0.0, -0.5], np.float32)
    q_br = np.array([ 0.5, 0.0, -0.5], np.float32)
    q_tp = np.array([ 0.0, 1.0, -0.5], np.float32)
    raw = [
        (p_bl, p_br, p_tp),
        (q_br, q_bl, q_tp),
        (q_bl, p_bl, p_tp), (q_bl, p_tp, q_tp),
        (p_br, q_br, q_tp), (p_br, q_tp, p_tp),
        (p_bl, q_bl, q_br), (p_bl, q_br, p_br),
    ]
    tris = np.array(raw, np.float32)
    fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    fn /= np.maximum(1e-6, np.linalg.norm(fn, axis=1, keepdims=True))
    norms = np.repeat(fn[:, None, :], 3, axis=1)
    return tris, norms


_PRIM_CACHE = {
    "sphere_hi": _make_unit_sphere(14, 10),
    "sphere_lo": _make_unit_sphere(8, 6),
    "box_1": _make_unit_box((1, 1, 1)),
    "box_3": _make_unit_box((3, 1, 3)),
    "box_6": _make_unit_box((6, 1, 6)),
    "cyl_8": _make_tapered_cyl(1.0, 1.0, 1.0, segs=8),
    "cyl_12": _make_tapered_cyl(1.0, 1.0, 1.0, segs=12),
    "cyl_16": _make_tapered_cyl(1.0, 1.0, 1.0, segs=16),
    "wedge": _make_wedge(),
}
_TAPERED_CACHE = {}

for _pname, (_pt, _pn) in _PRIM_CACHE.items():
    _fn = np.cross(_pt[:, 1] - _pt[:, 0], _pt[:, 2] - _pt[:, 0])
    _d = np.sum(_fn * _pn.mean(axis=1), axis=1)
    assert float(_d.min()) > 0.0, f"Inward winding in {_pname}: {_d.min()}"


class MeshBuilder:
    def __init__(self):
        self.v = []
        self.n = []
        self.fn = []
        self.c = []
        self.m = []
        self.sh = []

    def add_raw(self, M, tris, vnorms, color_bgr, mat=MAT_MATTE, cast_shadow=True):
        T = len(tris)
        if T == 0:
            return
        flat = tris.reshape(-1, 3)
        hom = np.concatenate([flat, np.ones((len(flat), 1), np.float32)], axis=1)
        vw = (hom @ M.T)[:, :3].reshape(T, 3, 3)
        lin = M[:3, :3]
        try:
            inv_t = np.linalg.inv(lin).T.astype(np.float32)
        except np.linalg.LinAlgError:
            inv_t = lin
        nw = vnorms.reshape(-1, 3) @ inv_t.T
        nw /= np.maximum(1e-6, np.linalg.norm(nw, axis=1, keepdims=True))
        nw = nw.reshape(T, 3, 3)

        if float(np.linalg.det(lin)) < 0.0:
            vw = vw[:, [0, 2, 1], :]
            nw = nw[:, [0, 2, 1], :]

        fn = np.cross(vw[:, 1] - vw[:, 0], vw[:, 2] - vw[:, 0])
        fn /= np.maximum(1e-6, np.linalg.norm(fn, axis=1, keepdims=True))

        self.v.append(vw)
        self.n.append(nw)
        self.fn.append(fn)
        self.c.append(np.broadcast_to(np.array(color_bgr, np.float32), (T, 3)).copy())
        self.m.append(np.full(T, mat, np.int32))
        self.sh.append(np.full(T, 1 if cast_shadow else 0, np.uint8))

    def box(self, M, sx, sy, sz, color_bgr, mat=MAT_MATTE, cast_shadow=True, subdiv=1):
        key = "box_6" if subdiv >= 6 else ("box_3" if subdiv >= 3 else "box_1")
        tr, nm = _PRIM_CACHE[key]
        self.add_raw(M @ mat_scale(sx, sy, sz), tr, nm, color_bgr, mat, cast_shadow)

    def ellipsoid(self, M, rx, ry, rz, color_bgr, mat=MAT_MATTE, cast_shadow=True, hi=False):
        tr, nm = _PRIM_CACHE["sphere_hi" if hi else "sphere_lo"]
        self.add_raw(M @ mat_scale(rx, ry, rz), tr, nm, color_bgr, mat, cast_shadow)

    def cyl(self, M, r0, r1, h, color_bgr, mat=MAT_MATTE, cast_shadow=True, segs=12):
        if abs(r0 - r1) < 1e-4:
            key = "cyl_16" if segs >= 16 else ("cyl_12" if segs >= 12 else "cyl_8")
            tr, nm = _PRIM_CACHE[key]
            self.add_raw(M @ mat_scale(r0, h, r0), tr, nm, color_bgr, mat, cast_shadow)
        else:
            key = (round(float(r0), 4), round(float(r1), 4), round(float(h), 4), int(segs))
            if key not in _TAPERED_CACHE:
                _TAPERED_CACHE[key] = _make_tapered_cyl(r0, r1, h, segs=segs)
            tr, nm = _TAPERED_CACHE[key]
            self.add_raw(M, tr, nm, color_bgr, mat, cast_shadow)

    def wedge(self, M, sx, sy, sz, color_bgr, mat=MAT_MATTE, cast_shadow=True):
        tr, nm = _PRIM_CACHE["wedge"]
        self.add_raw(M @ mat_scale(sx, sy, sz), tr, nm, color_bgr, mat, cast_shadow)

    def build(self):
        return (
            np.concatenate(self.v, 0),
            np.concatenate(self.n, 0),
            np.concatenate(self.fn, 0),
            np.concatenate(self.c, 0),
            np.concatenate(self.m, 0),
            np.concatenate(self.sh, 0),
        )


# ==============================================================================
# 3. ARTICULATED FERN-STYLE 3D MANNEQUINS & LOCOMOTION RIG
# ==============================================================================
ROLES = {
    "vip": {
        "skin": (0.76, 0.80, 0.85),
        "joint": (0.28, 0.30, 0.34),
        "suit": (0.14, 0.13, 0.14),
        "shirt": (0.88, 0.90, 0.92),
        "tie": (0.18, 0.22, 0.72),
        "shoe": (0.06, 0.06, 0.07),
        "visor": None,
        "earpiece": None,
    },
    "agent": {
        "skin": (0.58, 0.62, 0.68),
        "joint": (0.18, 0.20, 0.23),
        "suit": (0.12, 0.10, 0.09),
        "shirt": (0.80, 0.83, 0.86),
        "tie": (0.18, 0.15, 0.14),
        "shoe": (0.05, 0.05, 0.06),
        "visor": (0.04, 0.04, 0.05),
        "earpiece": (0.95, 0.78, 0.20),
    },
    "guard": {
        "skin": (0.52, 0.55, 0.60),
        "joint": (0.16, 0.18, 0.21),
        "suit": (0.18, 0.13, 0.10),
        "shirt": (0.85, 0.87, 0.89),
        "tie": (0.15, 0.20, 0.62),
        "shoe": (0.04, 0.04, 0.05),
        "visor": (0.04, 0.04, 0.05),
        "earpiece": (0.25, 0.65, 0.95),
    },
}


def emit_mannequin(mb, pose, role_name="vip"):
    role = ROLES[role_name]
    px, py, pz = pose["pos"]
    hip_h = 0.905 + pose.get("pelvis_y_off", 0.0)

    M_root = mat_trans(px, py, pz) @ mat_rot_y(pose.get("yaw", 0.0))
    M_pelvis = (
        M_root
        @ mat_trans(0.0, hip_h, 0.0)
        @ mat_rot_x(pose.get("pelvis_pitch", 0.0))
        @ mat_rot_z(pose.get("pelvis_roll", 0.0))
    )

    mb.ellipsoid(M_pelvis @ mat_trans(0, 0.03, 0), 0.145, 0.095, 0.105, role["suit"], MAT_SUIT, hi=False)

    for sx, side in [(0.098, "l"), (-0.098, "r")]:
        M_hip = (
            M_pelvis
            @ mat_trans(sx, -0.02, 0.0)
            @ mat_rot_x(pose.get(f"{side}_hip_rx", 0.0))
            @ mat_rot_z(pose.get(f"{side}_hip_rz", 0.0))
        )
        mb.ellipsoid(M_hip, 0.068, 0.068, 0.068, role["joint"], MAT_MATTE)
        mb.cyl(M_hip @ mat_trans(0, -0.21, 0), 0.060, 0.078, 0.40, role["suit"], MAT_SUIT, segs=8)
        M_knee = M_hip @ mat_trans(0, -0.42, 0.0) @ mat_rot_x(pose.get(f"{side}_knee_rx", 0.0))
        mb.ellipsoid(M_knee, 0.056, 0.056, 0.056, role["joint"], MAT_MATTE)
        mb.cyl(M_knee @ mat_trans(0, -0.20, 0), 0.044, 0.058, 0.39, role["suit"], MAT_SUIT, segs=8)
        M_ank = M_knee @ mat_trans(0, -0.40, 0.0) @ mat_rot_x(pose.get(f"{side}_ankle_rx", 0.0))
        mb.ellipsoid(M_ank, 0.040, 0.040, 0.040, role["joint"], MAT_MATTE)
        mb.box(M_ank @ mat_trans(0, -0.028, 0.048), 0.092, 0.065, 0.21, role["shoe"], MAT_GLOSS)

    M_torso = (
        M_pelvis
        @ mat_trans(0, 0.07, 0)
        @ mat_rot_y(pose.get("torso_yaw", 0.0))
        @ mat_rot_x(pose.get("torso_pitch", 0.0))
        @ mat_rot_z(pose.get("torso_roll", 0.0))
    )
    mb.cyl(M_torso @ mat_trans(0, 0.23, 0), 0.135, 0.175, 0.45, role["suit"], MAT_SUIT, segs=12)
    mb.ellipsoid(M_torso @ mat_trans(0, 0.33, 0.015), 0.178, 0.165, 0.118, role["suit"], MAT_SUIT)
    mb.cyl(M_torso @ mat_trans(0, 0.04, 0), 0.150, 0.138, 0.16, role["suit"], MAT_SUIT, segs=12)
    mb.box(M_torso @ mat_trans(0, 0.36, 0.115), 0.085, 0.16, 0.03, role["shirt"], MAT_MATTE)
    mb.box(M_torso @ mat_trans(0, 0.30, 0.132), 0.034, 0.24, 0.02, role["tie"], MAT_SUIT)

    M_neck = (
        M_torso
        @ mat_trans(0, 0.46, 0)
        @ mat_rot_y(pose.get("head_yaw", 0.0))
        @ mat_rot_x(pose.get("head_pitch", 0.0))
        @ mat_rot_z(pose.get("head_roll", 0.0))
    )
    mb.cyl(M_neck @ mat_trans(0, 0.055, 0), 0.048, 0.045, 0.11, role["skin"], MAT_MATTE, segs=8)
    M_head = M_neck @ mat_trans(0, 0.20, 0.012)
    mb.ellipsoid(M_head, 0.102, 0.130, 0.115, role["skin"], MAT_MATTE, hi=True)
    mb.ellipsoid(M_head @ mat_trans(0, -0.068, 0.025), 0.072, 0.062, 0.082, role["skin"], MAT_MATTE)

    if role["visor"] is not None:
        mb.box(M_head @ mat_trans(0, 0.015, 0.105), 0.155, 0.042, 0.035, role["visor"], MAT_GLOSS)
    if role["earpiece"] is not None:
        mb.ellipsoid(M_head @ mat_trans(-0.102, -0.015, 0.0), 0.018, 0.018, 0.018, role["earpiece"], MAT_EMISSIVE)

    for sx, side in [(0.205, "l"), (-0.205, "r")]:
        M_sh = (
            M_torso
            @ mat_trans(sx, 0.405, 0.0)
            @ mat_rot_x(pose.get(f"{side}_sh_rx", 0.0))
            @ mat_rot_z(pose.get(f"{side}_sh_rz", 0.08 if sx > 0 else -0.08))
        )
        mb.ellipsoid(M_sh, 0.058, 0.058, 0.058, role["joint"], MAT_MATTE)
        mb.cyl(M_sh @ mat_trans(0, -0.14, 0), 0.044, 0.054, 0.27, role["suit"], MAT_SUIT, segs=8)

        M_el = M_sh @ mat_trans(0, -0.28, 0.0) @ mat_rot_x(pose.get(f"{side}_el_rx", -0.22))
        mb.ellipsoid(M_el, 0.046, 0.046, 0.046, role["joint"], MAT_MATTE)
        mb.cyl(M_el @ mat_trans(0, -0.13, 0), 0.035, 0.044, 0.25, role["suit"], MAT_SUIT, segs=8)

        M_hand = M_el @ mat_trans(0, -0.27, 0.0)
        mb.ellipsoid(M_hand, 0.036, 0.052, 0.028, role["skin"], MAT_MATTE)

        if side == "r" and pose.get("hold_briefcase", False):
            mb.box(M_hand @ mat_trans(-0.03, -0.15, 0.0), 0.09, 0.26, 0.36, (0.28, 0.27, 0.26), MAT_GLOSS)
            mb.box(M_hand @ mat_trans(-0.03, -0.02, 0.0), 0.03, 0.04, 0.11, (0.55, 0.55, 0.58), MAT_GLOSS)
        if side == "l" and pose.get("hold_tablet", False):
            mb.box(M_hand @ mat_trans(0.0, -0.02, 0.12) @ mat_rot_x(-0.6), 0.18, 0.015, 0.24, (0.10, 0.10, 0.12), MAT_GLOSS)
            mb.box(M_hand @ mat_trans(0.0, -0.01, 0.12) @ mat_rot_x(-0.6), 0.15, 0.008, 0.20, (0.95, 0.78, 0.25), MAT_EMISSIVE)


def pose_walk(phase, pos, yaw, speed=1.0, hold_briefcase=False):
    s = math.sin(phase)
    l_lift = max(0.0, math.sin(phase + 0.5))
    r_lift = max(0.0, -math.sin(phase + 0.5))
    return {
        "pos": pos, "yaw": yaw,
        "pelvis_y_off": abs(s) * 0.028 * speed - 0.02,
        "pelvis_roll": s * 0.04,
        "torso_yaw": -s * 0.07,
        "torso_pitch": 0.06 * speed,
        "head_yaw": s * 0.04,
        "l_hip_rx": -s * 0.52 * speed,
        "l_knee_rx": 0.15 + l_lift * 0.65 * speed,
        "l_ankle_rx": s * 0.15,
        "r_hip_rx": s * 0.52 * speed,
        "r_knee_rx": 0.15 + r_lift * 0.65 * speed,
        "r_ankle_rx": -s * 0.15,
        "l_sh_rx": s * 0.42 * speed,
        "l_el_rx": -0.25 - max(0.0, -s) * 0.30,
        "r_sh_rx": (-s * 0.18 if hold_briefcase else -s * 0.42 * speed),
        "r_el_rx": (-0.15 if hold_briefcase else -0.25 - max(0.0, s) * 0.30),
        "l_sh_rz": 0.09, "r_sh_rz": -0.09,
        "hold_briefcase": hold_briefcase,
    }


def pose_climb_stairs(phase, pos, yaw, hold_briefcase=False):
    s = math.sin(phase)
    l_swing = max(0.0, s)
    r_swing = max(0.0, -s)
    return {
        "pos": pos, "yaw": yaw,
        "pelvis_y_off": -0.05 + abs(math.cos(phase)) * 0.035,
        "torso_pitch": 0.16,
        "head_pitch": -0.08,
        "l_hip_rx": -0.35 - l_swing * 0.72,
        "l_knee_rx": 0.35 + l_swing * 0.95,
        "l_ankle_rx": -0.15,
        "r_hip_rx": -0.35 - r_swing * 0.72,
        "r_knee_rx": 0.35 + r_swing * 0.95,
        "r_ankle_rx": -0.15,
        "l_sh_rx": -0.30 + s * 0.38,
        "l_el_rx": -0.65,
        "r_sh_rx": (-0.15 if hold_briefcase else -0.30 - s * 0.38),
        "r_el_rx": (-0.20 if hold_briefcase else -0.65),
        "l_sh_rz": 0.10, "r_sh_rz": -0.10,
        "hold_briefcase": hold_briefcase,
    }


def pose_sit_talk(t, pos, yaw, talk_amp=1.0, head_turn=0.0, lean=0.05, hold_tablet=False):
    g = math.sin(t * 2.4) * talk_amp
    g2 = math.cos(t * 1.7) * talk_amp
    return {
        "pos": pos, "yaw": yaw,
        "pelvis_y_off": -0.43,
        "torso_pitch": lean + math.sin(t * 1.1) * 0.03,
        "torso_yaw": head_turn * 0.35,
        "head_yaw": head_turn * 0.65 + math.sin(t * 1.5) * 0.08,
        "head_pitch": math.sin(t * 2.1) * 0.06,
        "l_hip_rx": -1.46, "l_knee_rx": 1.46, "l_ankle_rx": 0.0,
        "r_hip_rx": -1.46, "r_knee_rx": 1.46, "r_ankle_rx": 0.0,
        "l_sh_rx": -0.65 + g * 0.22 if not hold_tablet else -0.82,
        "l_el_rx": -0.85 + g2 * 0.25 if not hold_tablet else -0.95,
        "r_sh_rx": -0.58 - g2 * 0.26,
        "r_el_rx": -0.95 + g * 0.30,
        "l_sh_rz": 0.10, "r_sh_rz": -0.12,
        "hold_tablet": hold_tablet,
    }


def pose_stand_alert(t, pos, yaw, phase=0.0):
    return {
        "pos": pos, "yaw": yaw,
        "pelvis_y_off": 0.0,
        "torso_pitch": 0.02,
        "head_yaw": math.sin(t * 0.7 + phase) * 0.14,
        "l_hip_rz": 0.03, "r_hip_rz": -0.03,
        "l_sh_rx": -0.08, "l_el_rx": -0.35,
        "r_sh_rx": -0.08, "r_el_rx": -0.35,
        "l_sh_rz": 0.06, "r_sh_rz": -0.06,
    }


# ==============================================================================
# 4. HERO 3D VEHICLES & ARCHITECTURAL ENVIRONMENTS
# ==============================================================================
def emit_limo_exterior(mb, pos, yaw, door_open=0.0):
    M = mat_trans(*pos) @ mat_rot_y(yaw)
    BLACK_GLOSS = (0.04, 0.04, 0.05)
    CHROME = (0.68, 0.70, 0.74)
    GLASS = (0.14, 0.10, 0.08)
    TIRE = (0.04, 0.04, 0.04)

    mb.box(M @ mat_trans(0, 0.56, 0.0), 1.92, 0.58, 5.70, BLACK_GLOSS, MAT_GLOSS, subdiv=3)
    mb.box(M @ mat_trans(0, 1.06, -0.35), 1.66, 0.48, 3.35, BLACK_GLOSS, MAT_GLOSS, subdiv=3)
    mb.box(M @ mat_trans(0, 1.02, 1.38) @ mat_rot_x(0.68), 1.62, 0.08, 0.68, GLASS, MAT_GLASS)
    mb.box(M @ mat_trans(0, 1.02, -2.06) @ mat_rot_x(-0.62), 1.62, 0.08, 0.62, GLASS, MAT_GLASS)
    for sx in (-0.84, 0.84):
        mb.box(M @ mat_trans(sx, 1.05, -0.35), 0.04, 0.36, 3.00, GLASS, MAT_GLASS)
        mb.box(M @ mat_trans(sx * 1.15, 0.83, 0.0), 0.03, 0.035, 5.55, CHROME, MAT_GLOSS)

    mb.box(M @ mat_trans(0, 0.54, 2.86), 0.96, 0.28, 0.05, (0.20, 0.21, 0.23), MAT_GLOSS)
    mb.box(M @ mat_trans(0, 0.66, 2.87), 1.02, 0.04, 0.06, CHROME, MAT_GLOSS)
    for sx in (-0.70, 0.70):
        mb.box(M @ mat_trans(sx, 0.58, 2.86), 0.32, 0.14, 0.06, (0.85, 0.94, 1.00), MAT_EMISSIVE)
        mb.box(M @ mat_trans(sx, 0.62, -2.86), 0.40, 0.12, 0.06, (0.15, 0.18, 0.98), MAT_EMISSIVE)

    for wx in (-0.94, 0.94):
        for wz in (1.92, -1.88):
            Mw = M @ mat_trans(wx, 0.34, wz) @ mat_rot_z(math.pi * 0.5)
            mb.cyl(Mw, 0.34, 0.34, 0.24, TIRE, MAT_MATTE, segs=16)
            mb.cyl(Mw, 0.20, 0.20, 0.26, CHROME, MAT_GLOSS, segs=12)

    # Hinged Rear Passenger Door on -X side (positive door_open swings outward)
    if door_open > 0.02:
        Md = M @ mat_trans(-0.96, 0.72, 0.15) @ mat_rot_y(door_open) @ mat_trans(0.0, 0.0, -0.58)
        mb.box(Md, 0.10, 0.64, 1.16, BLACK_GLOSS, MAT_GLOSS)
        mb.box(Md @ mat_trans(0.0, 0.44, 0.0), 0.06, 0.34, 1.02, GLASS, MAT_GLASS)


def emit_limo_interior(mb, t, city_scroll):
    LEATHER = (0.10, 0.09, 0.09)
    TRIM = (0.16, 0.14, 0.13)
    WOOD = (0.10, 0.14, 0.24)
    AMBER_LED = (0.28, 0.66, 0.98)

    mb.box(mat_trans(0, -0.05, 0.1), 2.10, 0.10, 3.60, (0.06, 0.06, 0.07), MAT_CARPET, cast_shadow=False, subdiv=3)
    mb.box(mat_trans(0, 1.44, 0.1), 2.00, 0.08, 3.60, (0.18, 0.17, 0.18), MAT_MATTE, cast_shadow=False, subdiv=3)
    mb.box(mat_trans(0, 1.38, -0.25), 0.55, 0.03, 0.16, (0.72, 0.86, 0.98), MAT_EMISSIVE, cast_shadow=False)

    mb.box(mat_trans(0, 0.22, -0.68), 1.88, 0.38, 0.68, LEATHER, MAT_SUIT, cast_shadow=False, subdiv=3)
    mb.box(mat_trans(0, 0.74, -1.04) @ mat_rot_x(-0.18), 1.86, 0.72, 0.22, LEATHER, MAT_SUIT, cast_shadow=False, subdiv=3)
    for hx in (-0.44, 0.44):
        mb.ellipsoid(mat_trans(hx, 1.15, -1.08), 0.14, 0.11, 0.09, LEATHER, MAT_SUIT, cast_shadow=False)

    mb.box(mat_trans(0, 0.46, -0.64), 0.26, 0.20, 0.56, WOOD, MAT_GLOSS, cast_shadow=False)
    mb.box(mat_trans(0.0, 0.60, -0.68), 0.22, 0.08, 0.32, (0.34, 0.33, 0.32), MAT_GLOSS, cast_shadow=False)
    mb.box(mat_trans(0.0, 0.57, -0.44), 0.10, 0.015, 0.10, AMBER_LED, MAT_EMISSIVE, cast_shadow=False)

    for sx in (-0.98, 0.98):
        mb.box(mat_trans(sx, 0.35, 0.1), 0.12, 0.70, 3.60, TRIM, MAT_MATTE, cast_shadow=False, subdiv=3)
        mb.box(mat_trans(sx * 0.93, 0.68, -0.1), 0.03, 0.025, 2.80, AMBER_LED, MAT_EMISSIVE, cast_shadow=False)
        mb.box(mat_trans(sx, 1.33, 0.1), 0.12, 0.18, 3.60, TRIM, MAT_MATTE, cast_shadow=False)
        mb.box(mat_trans(sx, 1.00, 0.62), 0.12, 0.65, 0.22, TRIM, MAT_MATTE, cast_shadow=False)
        mb.box(mat_trans(sx, 1.00, -1.10), 0.12, 0.65, 0.36, TRIM, MAT_MATTE, cast_shadow=False)

    mb.box(mat_trans(0, 0.38, 1.05), 1.96, 0.76, 0.14, WOOD, MAT_GLOSS, cast_shadow=False)
    mb.box(mat_trans(0, 0.80, 1.04), 0.80, 0.14, 0.06, (0.14, 0.15, 0.18), MAT_MATTE, cast_shadow=False)
    mb.box(mat_trans(0, 0.72, 0.97), 0.42, 0.06, 0.02, (0.95, 0.75, 0.25), MAT_EMISSIVE, cast_shadow=False)
    mb.ellipsoid(mat_trans(-0.42, 1.06, 1.55), 0.10, 0.12, 0.11, (0.12, 0.12, 0.14), MAT_MATTE, cast_shadow=False)
    mb.box(mat_trans(-0.42, 0.82, 1.55), 0.36, 0.28, 0.18, (0.06, 0.06, 0.07), MAT_SUIT, cast_shadow=False)

    mb.box(mat_trans(-8.0, -0.40, 0.0), 12.0, 0.10, 50.0, (0.05, 0.05, 0.06), MAT_MATTE, cast_shadow=False, subdiv=3)
    mb.box(mat_trans(8.0, -0.40, 0.0), 12.0, 0.10, 50.0, (0.05, 0.05, 0.06), MAT_MATTE, cast_shadow=False, subdiv=3)
    for k in range(-3, 5):
        lz = ((k * 7.0 - city_scroll) % 49.0) - 24.5
        for side_x in (-3.6, 3.6):
            mb.cyl(mat_trans(side_x, 1.6, lz), 0.06, 0.08, 4.0, (0.12, 0.12, 0.14), MAT_MATTE, cast_shadow=False, segs=8)
            mb.ellipsoid(mat_trans(side_x * 0.88, 3.55, lz), 0.18, 0.10, 0.18, (0.35, 0.75, 1.00), MAT_EMISSIVE, cast_shadow=False)
        bh = 5.5 + (k % 3) * 2.5
        mb.box(mat_trans(-9.5, bh * 0.5 - 0.4, lz), 3.6, bh, 4.8, (0.06, 0.06, 0.09), MAT_MATTE, cast_shadow=False)
        mb.box(mat_trans(9.5, bh * 0.45 - 0.4, lz + 2.0), 3.8, bh * 0.9, 5.2, (0.07, 0.06, 0.08), MAT_MATTE, cast_shadow=False)
        mb.box(mat_trans(-7.65, 1.25, lz), 0.08, 0.55, 2.4, (0.32, 0.65, 0.88), MAT_EMISSIVE, cast_shadow=False)
        mb.box(mat_trans(-7.65, 2.45, lz), 0.08, 0.55, 2.4, (0.32, 0.65, 0.88), MAT_EMISSIVE, cast_shadow=False)
        mb.box(mat_trans(7.55, 1.35, lz + 2.0), 0.08, 0.55, 2.0, (0.75, 0.58, 0.25), MAT_EMISSIVE, cast_shadow=False)

    mz = ((-city_scroll * 0.35) % 40.0) - 18.0
    mb.cyl(mat_trans(-17.0, 5.0, mz), 0.90, 0.55, 11.0, (0.28, 0.28, 0.32), MAT_MATTE, cast_shadow=False, segs=8)
    mb.cyl(mat_trans(-17.0, 11.3, mz), 0.55, 0.02, 1.6, (0.45, 0.45, 0.50), MAT_MATTE, cast_shadow=False, segs=8)


def emit_airplane(mb, pos, yaw=0.0, pitch=0.0, roll=0.0, gear_down=True, hatch_open=True, strobe_on=True):
    M = mat_trans(*pos) @ mat_rot_y(yaw) @ mat_rot_x(roll) @ mat_rot_z(pitch)
    FUS_Y = 2.75
    WHITE = (0.86, 0.87, 0.89)
    NAVY = (0.32, 0.16, 0.08)
    GOLD = (0.22, 0.66, 0.88)
    METAL = (0.45, 0.47, 0.52)
    GLASS = (0.06, 0.06, 0.08)
    WIN_GLOW = (0.45, 0.80, 1.00)

    Mf = M @ mat_trans(0.0, FUS_Y, 0.0) @ mat_rot_z(-math.pi * 0.5)
    mb.cyl(Mf, 1.45, 1.45, 11.5, WHITE, MAT_GLOSS, segs=16)
    mb.cyl(M @ mat_trans(0.0, FUS_Y - 0.12, 0.0) @ mat_rot_z(-math.pi * 0.5), 1.47, 1.47, 11.4, NAVY, MAT_GLOSS, segs=16)
    mb.box(M @ mat_trans(0.0, FUS_Y + 0.05, 0.0), 11.4, 0.16, 2.95, GOLD, MAT_GLOSS)

    # Concentric nose & tail cones
    mb.cyl(M @ mat_trans(7.15, FUS_Y, 0.0) @ mat_rot_z(-math.pi * 0.5), 1.45, 0.72, 2.80, WHITE, MAT_GLOSS, segs=16)
    mb.cyl(M @ mat_trans(9.05, FUS_Y, 0.0) @ mat_rot_z(-math.pi * 0.5), 0.72, 0.06, 1.02, WHITE, MAT_GLOSS, segs=16)
    mb.box(M @ mat_trans(6.95, FUS_Y + 0.76, 0.0) @ mat_rot_z(-0.34), 0.95, 0.32, 1.55, GLASS, MAT_GLASS)
    mb.cyl(M @ mat_trans(-7.60, FUS_Y + 0.05, 0.0) @ mat_rot_z(-math.pi * 0.5), 0.28, 1.45, 3.70, WHITE, MAT_GLOSS, segs=16)

    for wx in np.linspace(-4.2, 3.0, 9):
        for wz in (-1.44, 1.44):
            mb.box(M @ mat_trans(float(wx), FUS_Y + 0.32, wz), 0.36, 0.24, 0.08, WIN_GLOW, MAT_EMISSIVE)

    if hatch_open:
        mb.box(M @ mat_trans(4.55, FUS_Y + 0.05, -1.42), 1.05, 1.55, 0.16, (0.48, 0.80, 1.00), MAT_EMISSIVE, cast_shadow=False)
        mb.box(M @ mat_trans(5.18, FUS_Y + 0.05, -1.85) @ mat_rot_y(0.95), 0.92, 1.50, 0.10, WHITE, MAT_GLOSS)
    else:
        mb.box(M @ mat_trans(4.55, FUS_Y + 0.05, -1.44), 0.95, 1.50, 0.08, WHITE, MAT_GLOSS)

    for sgn in (-1.0, 1.0):
        Mw = M @ mat_trans(-0.4, FUS_Y - 0.55, sgn * 4.5) @ mat_rot_y(sgn * 0.42) @ mat_rot_x(sgn * -0.06)
        mb.box(Mw, 2.35, 0.20, 7.6, (0.78, 0.80, 0.84), MAT_GLOSS, subdiv=3)
        scol = (0.15, 0.20, 1.00) if sgn < 0 else (0.20, 0.95, 0.25)
        if not strobe_on:
            scol = (0.12, 0.12, 0.14)
        mb.ellipsoid(M @ mat_trans(-2.1, FUS_Y - 0.32, sgn * 7.85), 0.16, 0.12, 0.16, scol, MAT_EMISSIVE if strobe_on else MAT_MATTE)

        Me = M @ mat_trans(1.15, FUS_Y - 1.18, sgn * 3.45) @ mat_rot_z(-math.pi * 0.5)
        mb.cyl(Me, 0.58, 0.54, 2.25, WHITE, MAT_GLOSS, segs=16)
        mb.cyl(M @ mat_trans(2.26, FUS_Y - 1.18, sgn * 3.45) @ mat_rot_z(-math.pi * 0.5), 0.46, 0.46, 0.12, (0.06, 0.06, 0.07), MAT_MATTE, segs=12)
        mb.ellipsoid(M @ mat_trans(0.02, FUS_Y - 1.18, sgn * 3.45), 0.18, 0.36, 0.36, (0.22, 0.55, 0.95), MAT_EMISSIVE)

    mb.box(M @ mat_trans(-7.3, FUS_Y + 2.15, 0.0) @ mat_rot_z(0.38), 2.40, 3.30, 0.18, NAVY, MAT_GLOSS)
    mb.box(M @ mat_trans(-7.4, FUS_Y + 2.40, 0.0) @ mat_rot_z(0.38), 2.15, 0.22, 0.22, GOLD, MAT_GLOSS)
    for sgn in (-1.0, 1.0):
        mb.box(M @ mat_trans(-7.6, FUS_Y + 0.55, sgn * 1.9) @ mat_rot_y(sgn * 0.36), 1.30, 0.12, 3.2, (0.76, 0.78, 0.82), MAT_GLOSS)

    if gear_down:
        for gx, gz in [(6.3, 0.0), (-0.8, -1.65), (-0.8, 1.65)]:
            mb.cyl(M @ mat_trans(gx, 0.85, gz), 0.08, 0.10, 1.45, METAL, MAT_GLOSS, segs=8)
            for ws in (-0.16, 0.16):
                mb.cyl(M @ mat_trans(gx, 0.34, gz + ws) @ mat_rot_x(math.pi * 0.5), 0.34, 0.34, 0.18, (0.05, 0.05, 0.06), MAT_MATTE, segs=12)


def emit_airstairs(mb, x_hatch=4.55, z_hatch=-1.45):
    STEEL = (0.58, 0.60, 0.64)
    TREAD = (0.14, 0.15, 0.17)
    RAIL = (0.76, 0.78, 0.82)
    CARPET = (0.14, 0.16, 0.55)

    mb.box(mat_trans(x_hatch, 1.94, -1.72), 1.24, 0.12, 0.56, STEEL, MAT_GLOSS)
    mb.box(mat_trans(x_hatch, 2.01, -1.72), 0.92, 0.02, 0.54, CARPET, MAT_CARPET)

    for k in range(10):
        sz = -4.80 + k * 0.30
        sy = (k + 1) * 0.20
        mb.box(mat_trans(x_hatch, sy - 0.06, sz), 1.18, 0.12, 0.31, TREAD, MAT_MATTE)
        mb.box(mat_trans(x_hatch, sy + 0.01, sz), 0.86, 0.02, 0.30, CARPET, MAT_CARPET)

    for sx in (x_hatch - 0.62, x_hatch + 0.62):
        mb.box(mat_trans(sx, 1.02, -3.45) @ mat_rot_x(-0.588), 0.08, 0.22, 3.72, STEEL, MAT_GLOSS)
        mb.box(mat_trans(sx, 1.88, -3.45) @ mat_rot_x(-0.588), 0.05, 0.05, 3.75, RAIL, MAT_GLOSS)
        for k in (0, 3, 6, 9):
            sz = -4.80 + k * 0.30
            sy = (k + 1) * 0.20
            mb.cyl(mat_trans(sx, sy + 0.44, sz), 0.028, 0.028, 0.88, RAIL, MAT_GLOSS, segs=8)
        mb.cyl(mat_trans(sx, 0.95, -2.05), 0.05, 0.05, 1.90, STEEL, MAT_GLOSS, segs=8)
        mb.cyl(mat_trans(sx, 0.18, -2.05) @ mat_rot_z(math.pi * 0.5), 0.18, 0.18, 0.10, (0.06, 0.06, 0.07), MAT_MATTE, segs=12)
        mb.cyl(mat_trans(sx, 0.18, -4.75) @ mat_rot_z(math.pi * 0.5), 0.18, 0.18, 0.10, (0.06, 0.06, 0.07), MAT_MATTE, segs=12)


def emit_jet_cabin(mb, t):
    WALL = (0.72, 0.70, 0.68)
    WOOD = (0.14, 0.20, 0.34)
    LEATHER = (0.20, 0.22, 0.26)
    CARPET = (0.22, 0.15, 0.12)

    mb.box(mat_trans(0, -0.05, 0), 3.0, 0.10, 7.6, CARPET, MAT_CARPET, cast_shadow=False, subdiv=3)
    mb.box(mat_trans(0, 2.25, 0), 2.8, 0.12, 7.6, WALL, MAT_MATTE, cast_shadow=False, subdiv=3)
    mb.box(mat_trans(0, 2.18, 0), 0.55, 0.03, 6.8, (0.78, 0.88, 0.98), MAT_EMISSIVE, cast_shadow=False)
    mb.box(mat_trans(0, 1.1, -3.7), 3.0, 2.3, 0.16, WOOD, MAT_GLOSS, cast_shadow=False)
    mb.box(mat_trans(0, 1.1,  3.7), 3.0, 2.3, 0.16, WOOD, MAT_GLOSS, cast_shadow=False)

    for sx in (-1.45, 1.45):
        mb.box(mat_trans(sx, 0.45, 0), 0.12, 0.90, 7.6, WOOD, MAT_GLOSS, cast_shadow=False, subdiv=3)
        mb.box(mat_trans(sx, 1.85, 0), 0.12, 0.72, 7.6, WALL, MAT_MATTE, cast_shadow=False, subdiv=3)
        for wz in (-2.4, -0.8, 0.8, 2.4):
            mb.box(mat_trans(sx, 1.20, wz + 0.8), 0.12, 0.62, 0.80, WALL, MAT_MATTE, cast_shadow=False)
            mb.box(mat_trans(sx * 0.96, 1.20, wz), 0.05, 0.44, 0.34, (0.35, 0.55, 0.85), MAT_EMISSIVE, cast_shadow=False)

    mb.box(mat_trans(0, 0.74, 0.0), 1.05, 0.07, 1.95, WOOD, MAT_GLOSS, cast_shadow=False)
    mb.cyl(mat_trans(0, 0.37, -0.5), 0.08, 0.08, 0.74, (0.3, 0.3, 0.34), MAT_GLOSS, cast_shadow=False, segs=8)
    mb.cyl(mat_trans(0, 0.37,  0.5), 0.08, 0.08, 0.74, (0.3, 0.3, 0.34), MAT_GLOSS, cast_shadow=False, segs=8)
    mb.box(mat_trans(0, 0.785, 0.0), 0.76, 0.015, 1.35, (0.95, 0.78, 0.22), MAT_EMISSIVE, cast_shadow=False)
    wx = math.sin(t * 1.4) * 0.15
    mb.ellipsoid(mat_trans(wx, 0.85, 0.2), 0.05, 0.05, 0.05, (0.25, 0.30, 1.00), MAT_EMISSIVE, cast_shadow=False)

    for cx, cz, cyaw in [(-0.82, 0.2, 1.45), (0.82, -0.2, -1.45)]:
        Mc = mat_trans(cx, 0.0, cz) @ mat_rot_y(cyaw)
        mb.box(Mc @ mat_trans(0, 0.40, 0), 0.54, 0.12, 0.54, LEATHER, MAT_SUIT, cast_shadow=False)
        mb.box(Mc @ mat_trans(0, 0.78, -0.24), 0.52, 0.72, 0.12, LEATHER, MAT_SUIT, cast_shadow=False)


def emit_white_house_exterior(mb, door_open=0.0):
    STONE = (0.86, 0.86, 0.84)
    STONE_D = (0.72, 0.72, 0.70)
    WINDOW_GLOW = (0.32, 0.65, 0.94)
    DOOR_MAHOG = (0.10, 0.13, 0.24)
    FOYER_GLOW = (0.36, 0.68, 0.96)
    LAWN = (0.09, 0.15, 0.08)
    ASPHALT = (0.09, 0.09, 0.10)

    mb.box(mat_trans(0, -0.05, 10.0), 46.0, 0.10, 36.0, LAWN, MAT_MATTE, cast_shadow=False, subdiv=6)
    mb.box(mat_trans(0, 0.015, 11.5), 32.0, 0.03, 5.2, ASPHALT, MAT_MATTE, cast_shadow=False, subdiv=6)

    # Portico terrace (top y=0.60) + 4 stone steps (z = 8.15 -> 7.19)
    mb.box(mat_trans(0, 0.30, 5.25), 11.2, 0.60, 3.7, STONE_D, MAT_MATTE, subdiv=3)
    for s in range(4):
        sy = 0.075 + s * 0.15
        sz = 8.15 - s * 0.32
        mb.box(mat_trans(0, sy, sz), 6.2, 0.15, 0.36, STONE, MAT_MATTE)

    # Facade split around center doorway (x in [-1.0, +1.0], y in [0.60, 3.60])
    mb.box(mat_trans(-7.5, 4.5, 1.5), 13.0, 9.0, 4.0, STONE, MAT_MATTE, subdiv=3)
    mb.box(mat_trans( 7.5, 4.5, 1.5), 13.0, 9.0, 4.0, STONE, MAT_MATTE, subdiv=3)
    mb.box(mat_trans(0.0, 6.3, 1.5), 2.2, 5.4, 4.0, STONE, MAT_MATTE)

    # Foyer floor (top flush at y=0.60) + glowing foyer backdrop
    mb.box(mat_trans(0.0, 0.58, 1.4), 3.6, 0.04, 4.2, (0.62, 0.56, 0.52), MAT_GLOSS, cast_shadow=False)
    mb.box(mat_trans(0.0, 2.1, -0.6), 3.6, 3.2, 0.2, FOYER_GLOW, MAT_EMISSIVE, cast_shadow=False)

    mb.box(mat_trans(0, 9.15, 1.55), 28.4, 0.45, 4.3, STONE_D, MAT_MATTE)
    mb.box(mat_trans(0, 9.65, 3.55), 28.2, 0.55, 0.25, STONE, MAT_MATTE)

    # 6 Tall Portico Columns with generous center aisle clearance
    for cx in (-4.6, -2.9, -1.25, 1.25, 2.9, 4.6):
        mb.box(mat_trans(cx, 0.72, 6.4), 0.80, 0.24, 0.80, STONE_D, MAT_MATTE)
        mb.cyl(mat_trans(cx, 3.85, 6.4), 0.30, 0.26, 6.02, STONE, MAT_MATTE, segs=16)
        mb.box(mat_trans(cx, 6.96, 6.4), 0.82, 0.22, 0.82, STONE_D, MAT_MATTE)

    mb.box(mat_trans(0, 7.35, 5.15), 10.6, 0.62, 3.3, STONE, MAT_MATTE)
    mb.wedge(mat_trans(0, 7.66, 5.15), 10.8, 1.85, 3.35, STONE, MAT_MATTE)

    for sgn in (-1.0, 1.0):
        Md = mat_trans(sgn * 0.95, 2.05, 3.50) @ mat_rot_y(sgn * (-door_open)) @ mat_trans(-sgn * 0.47, 0.0, 0.0)
        mb.box(Md, 0.94, 2.90, 0.12, DOOR_MAHOG, MAT_GLOSS)
        mb.box(Md @ mat_trans(0, 0.45, 0.01), 0.56, 1.25, 0.14, FOYER_GLOW, MAT_EMISSIVE, cast_shadow=False)
    mb.box(mat_trans(0, 3.85, 3.52), 1.80, 0.52, 0.14, WINDOW_GLOW, MAT_EMISSIVE, cast_shadow=False)

    for wx in (-9.6, -7.2, -5.2, 5.2, 7.2, 9.6):
        for wy in (2.3, 5.5):
            mb.box(mat_trans(wx, wy, 3.52), 1.10, 1.95, 0.12, WINDOW_GLOW, MAT_EMISSIVE, cast_shadow=False)
            mb.box(mat_trans(wx, wy + 1.05, 3.58), 1.32, 0.18, 0.18, STONE_D, MAT_MATTE)

    for fx in np.linspace(-18.0, 18.0, 19):
        if abs(fx) > 4.5:
            mb.cyl(mat_trans(float(fx), 0.9, 17.5), 0.06, 0.06, 1.8, (0.08, 0.08, 0.09), MAT_MATTE, cast_shadow=False, segs=8)
    mb.box(mat_trans(-11.5, 1.65, 17.5), 14.0, 0.08, 0.08, (0.08, 0.08, 0.09), MAT_MATTE, cast_shadow=False)
    mb.box(mat_trans( 11.5, 1.65, 17.5), 14.0, 0.08, 0.08, (0.08, 0.08, 0.09), MAT_MATTE, cast_shadow=False)

    mb.cyl(mat_trans(-19.5, 11.0, -18.0), 1.3, 0.85, 22.0, (0.42, 0.44, 0.48), MAT_MATTE, cast_shadow=False, segs=8)
    mb.cyl(mat_trans(-19.5, 23.8, -18.0), 0.85, 0.04, 3.6, (0.55, 0.58, 0.62), MAT_MATTE, cast_shadow=False, segs=8)


def emit_white_house_corridor(mb):
    CREAM = (0.78, 0.80, 0.82)
    MARBLE_W = (0.72, 0.74, 0.76)
    MARBLE_D = (0.28, 0.30, 0.34)
    CARPET = (0.14, 0.15, 0.56)
    GOLD = (0.22, 0.64, 0.86)

    for ix in range(-2, 3):
        for iz in range(-6, 7):
            col = MARBLE_W if (ix + iz) % 2 == 0 else MARBLE_D
            mb.box(mat_trans(ix * 1.2, -0.05, iz * 1.5), 1.2, 0.10, 1.5, col, MAT_GLOSS, cast_shadow=False)
    mb.box(mat_trans(0, 0.012, 0.0), 1.85, 0.025, 18.5, CARPET, MAT_CARPET, cast_shadow=False, subdiv=6)
    mb.box(mat_trans(0, 4.65, 0.0), 5.8, 0.14, 19.0, CREAM, MAT_MATTE, cast_shadow=False, subdiv=3)

    for sx in (-2.85, 2.85):
        mb.box(mat_trans(sx, 2.3, 0.0), 0.24, 4.6, 19.0, CREAM, MAT_MATTE, cast_shadow=False, subdiv=3)
    for cz in (-6.0, -3.0, 0.0, 3.0, 6.0):
        for sx in (-2.15, 2.15):
            mb.cyl(mat_trans(sx, 2.25, cz), 0.24, 0.21, 4.5, (0.86, 0.86, 0.85), MAT_MATTE, cast_shadow=False, segs=12)
        mb.ellipsoid(mat_trans(0, 4.25, cz), 0.28, 0.18, 0.28, (0.48, 0.82, 1.00), MAT_EMISSIVE, cast_shadow=False)
        for sx in (-2.68, 2.68):
            mb.ellipsoid(mat_trans(sx, 2.45, cz + 1.5), 0.08, 0.14, 0.08, (0.35, 0.72, 0.98), MAT_EMISSIVE, cast_shadow=False)
    mb.box(mat_trans(0, 1.65, -9.2), 2.2, 3.3, 0.2, GOLD, MAT_EMISSIVE, cast_shadow=False)


def emit_oval_office(mb, t):
    CREAM = (0.80, 0.82, 0.84)
    NAVY_RUG = (0.34, 0.16, 0.10)
    GOLD = (0.24, 0.68, 0.90)
    WOOD = (0.10, 0.15, 0.28)
    WIN_GLOW = (0.75, 0.68, 0.56)

    mb.box(mat_trans(0, -0.05, 0), 14.0, 0.10, 14.0, (0.20, 0.24, 0.34), MAT_GLOSS, cast_shadow=False, subdiv=6)
    mb.box(mat_trans(0, 4.75, 0), 14.0, 0.12, 14.0, CREAM, MAT_MATTE, cast_shadow=False, subdiv=3)

    mb.cyl(mat_trans(0, 0.012, -0.4), 3.6, 3.6, 0.025, GOLD, MAT_CARPET, cast_shadow=False, segs=16)
    mb.cyl(mat_trans(0, 0.018, -0.4), 3.38, 3.38, 0.025, NAVY_RUG, MAT_CARPET, cast_shadow=False, segs=16)
    mb.cyl(mat_trans(0, 0.024, -0.4), 0.72, 0.72, 0.025, GOLD, MAT_CARPET, cast_shadow=False, segs=12)

    segs = 16
    for s in range(segs):
        ang = 2.0 * math.pi * s / segs
        wx = math.sin(ang) * 6.2
        wz = -math.cos(ang) * 5.4
        if s in (15, 0, 1):
            Mw = mat_trans(wx, 0.0, wz) @ mat_rot_y(-ang)
            mb.box(Mw @ mat_trans(0, 0.45, 0), 2.5, 0.90, 0.30, CREAM, MAT_MATTE, cast_shadow=False)
            mb.box(Mw @ mat_trans(0, 2.35, 0.05), 1.45, 2.90, 0.14, WIN_GLOW, MAT_EMISSIVE, cast_shadow=False)
            mb.box(Mw @ mat_trans(-1.05, 2.35, 0), 0.65, 2.90, 0.30, CREAM, MAT_MATTE, cast_shadow=False)
            mb.box(Mw @ mat_trans( 1.05, 2.35, 0), 0.65, 2.90, 0.30, CREAM, MAT_MATTE, cast_shadow=False)
            mb.box(Mw @ mat_trans(0, 4.25, 0), 2.5, 0.90, 0.30, CREAM, MAT_MATTE, cast_shadow=False)
        else:
            Mw = mat_trans(wx, 2.35, wz) @ mat_rot_y(-ang)
            mb.box(Mw, 2.55, 4.70, 0.30, CREAM, MAT_MATTE, cast_shadow=False)

    Md = mat_trans(0.0, 0.0, -1.9)
    mb.box(Md @ mat_trans(0.0, 0.76, 0.0), 2.15, 0.09, 1.08, WOOD, MAT_GLOSS)
    mb.box(Md @ mat_trans(-0.72, 0.37, 0.0), 0.58, 0.74, 0.96, WOOD, MAT_GLOSS)
    mb.box(Md @ mat_trans( 0.72, 0.37, 0.0), 0.58, 0.74, 0.96, WOOD, MAT_GLOSS)
    mb.box(Md @ mat_trans(0.0, 0.42, 0.42), 0.92, 0.66, 0.10, (0.14, 0.19, 0.34), MAT_GLOSS)
    mb.cyl(Md @ mat_trans(0.0, 0.46, 0.49) @ mat_rot_x(math.pi * 0.5), 0.18, 0.18, 0.04, GOLD, MAT_GLOSS, segs=12)

    mb.cyl(Md @ mat_trans(-0.76, 0.95, -0.15), 0.06, 0.04, 0.34, GOLD, MAT_GLOSS, segs=8)
    mb.ellipsoid(Md @ mat_trans(-0.76, 1.12, -0.15), 0.16, 0.08, 0.12, (0.35, 0.85, 0.45), MAT_EMISSIVE)
    pulse = 0.02 * math.sin(t * 3.0)
    mb.box(Md @ mat_trans(0.05, 0.82, 0.05), 0.55, 0.015, 0.38, (0.95, 0.78, 0.22), MAT_EMISSIVE, cast_shadow=False)
    mb.ellipsoid(Md @ mat_trans(0.05, 0.98 + pulse, 0.05), 0.11, 0.06, 0.11, (0.20, 0.30, 1.00), MAT_EMISSIVE, cast_shadow=False)

    for fx, fcol in [(-1.85, (0.22, 0.24, 0.78)), (1.85, (0.36, 0.18, 0.12))]:
        mb.cyl(mat_trans(fx, 1.45, -3.55), 0.035, 0.035, 2.9, GOLD, MAT_GLOSS, segs=8)
        mb.box(mat_trans(fx + (0.18 if fx < 0 else -0.18), 2.15, -3.45), 0.42, 1.20, 0.16, fcol, MAT_SUIT)

    for sx, srot in [(-2.3, 1.2), (2.3, -1.2)]:
        Ms = mat_trans(sx, 0.0, 0.2) @ mat_rot_y(srot)
        mb.box(Ms @ mat_trans(0, 0.25, 0), 1.9, 0.38, 0.76, (0.76, 0.76, 0.74), MAT_SUIT, cast_shadow=False)
        mb.box(Ms @ mat_trans(0, 0.62, -0.30), 1.9, 0.56, 0.18, (0.76, 0.76, 0.74), MAT_SUIT, cast_shadow=False)


# ==============================================================================
# 5. CHOREOGRAPHY & STORYBOARD (150 SECONDS / 6 ACTS)
# ==============================================================================
def get_scene_state(t):
    mb = MeshBuilder()
    HUD = {
        "act_tag": "", "title": "", "subtitle": "", "title_alpha": 0.0,
        "telemetry": f"REC // 00:{int(t)//60:02d}:{int(t)%60:02d}:{int((t%1)*24):02d}",
        "callouts": [],
        "route_prog": -1.0,
        "end_card": 0.0,
    }
    point_lights = []
    is_night = True
    sky_top = np.array([0.10, 0.06, 0.04], np.float32)
    sky_hor = np.array([0.24, 0.16, 0.10], np.float32)
    amb_col = np.array([0.22, 0.19, 0.17], np.float32)
    sun_dir = np.array([-0.45, 0.72, 0.52], np.float32)
    sun_col = np.array([0.75, 0.80, 0.88], np.float32)
    rim_col = np.array([0.90, 0.72, 0.35], np.float32)
    dof_focus = 4.5
    dof_range = 10.0
    shadow_center = np.array([0.0, 1.0, 0.0], np.float32)
    shadow_radius = 12.0
    cam_roll = 0.0

    # --------------------------------------------------------------------------
    # ACT 1 (0 - 24s): IN THE BACKSEAT OF A LIMO -> LIMO NIGHT DRIVE
    # --------------------------------------------------------------------------
    if t < 24.0:
        HUD["act_tag"] = "WASHINGTON CORRIDOR // 01:40 AM"
        if 0.6 <= t <= 5.8:
            HUD["title"] = "TRANSIT PROTOCOL"
            HUD["subtitle"] = "ACT I  |  THE BACKSEAT"
            HUD["title_alpha"] = smoothstep(0.6, 1.3, t) * (1.0 - smoothstep(4.8, 5.8, t))

        if t < 15.5:
            city_scroll = t * 9.5
            emit_limo_interior(mb, t, city_scroll)
            sweep_z = 3.5 - ((city_scroll % 7.0) * 1.1)
            point_lights.append((np.array([-2.2, 1.5, sweep_z], np.float32), np.array([0.38, 0.76, 1.05], np.float32), 2.4))
            point_lights.append((np.array([0.0, 1.28, -0.35], np.float32), np.array([0.55, 0.78, 0.98], np.float32), 1.1))
            point_lights.append((np.array([0.0, 0.65, -0.60], np.float32), np.array([0.95, 0.78, 0.25], np.float32), 0.7))

            vip_turn = lerp(-0.55, 0.45, smoothstep(5.0, 9.5, t)) * (1.0 - smoothstep(11.5, 14.0, t))
            emit_mannequin(mb, pose_sit_talk(t, [0.46, 0.0, -0.60], 0.08, talk_amp=0.45, head_turn=vip_turn, lean=0.06), "vip")
            emit_mannequin(mb, pose_sit_talk(t + 1.2, [-0.46, 0.0, -0.60], -0.14, talk_amp=1.05, head_turn=-0.52, lean=0.14, hold_tablet=True), "agent")

            sun_dir = np.array([-0.82, 0.42, 0.38], np.float32)
            sun_col = np.array([0.55, 0.65, 0.80], np.float32)
            amb_col = np.array([0.28, 0.25, 0.24], np.float32)
            shadow_center = np.array([0.0, 0.6, -0.5], np.float32)
            shadow_radius = 4.0

            if t < 5.0:
                u = ease_in_out(t / 5.0)
                cam_pos = lerp(np.array([-0.15, 0.74, -0.02]), np.array([0.05, 0.98, 0.78]), u)
                target = lerp(np.array([0.0, 0.62, -0.62]), np.array([0.0, 0.86, -0.60]), u)
                fov = lerp(42.0, 48.0, u)
                dof_focus, dof_range = 0.9, 2.2
            elif t < 10.5:
                u = smoothstep(5.0, 10.5, t)
                cam_pos = lerp(np.array([0.05, 0.98, 0.78]), np.array([0.62, 0.96, 0.56]), u)
                target = lerp(np.array([0.0, 0.86, -0.60]), np.array([-0.24, 0.92, -0.60]), u)
                fov = 46.0
                dof_focus, dof_range = 1.4, 2.8
                if 6.2 < t < 10.0:
                    HUD["callouts"].append(([-0.46, 1.18, -0.60], "HANDLER // BRIEFING", (245, 200, 65)))
            else:
                u = smoothstep(10.5, 15.5, t)
                cam_pos = lerp(np.array([0.66, 1.06, -0.18]), np.array([0.28, 1.02, 0.52]), u)
                target = lerp(np.array([-0.55, 0.92, -0.78]), np.array([0.10, 0.90, -0.65]), u)
                fov = 45.0
                dof_focus, dof_range = 1.2, 2.4
                if 11.2 < t < 14.8:
                    HUD["callouts"].append(([0.46, 1.18, -0.60], "PRINCIPAL", (70, 90, 240)))
        else:
            u = smoothstep(15.5, 24.0, t)
            limo_z = lerp(-6.0, 10.0, u)
            mb.box(mat_trans(0, -0.05, 0), 16.0, 0.10, 48.0, (0.06, 0.06, 0.07), MAT_MATTE, cast_shadow=False, subdiv=6)
            mb.box(mat_trans(0, 0.01, 0), 0.20, 0.02, 48.0, (0.22, 0.56, 0.85), MAT_MATTE, cast_shadow=False)
            for k in range(-3, 5):
                lz = k * 6.5
                mb.cyl(mat_trans(-4.8, 2.2, lz), 0.08, 0.09, 4.4, (0.14, 0.14, 0.16), MAT_MATTE, segs=8)
                mb.ellipsoid(mat_trans(-4.2, 4.4, lz), 0.24, 0.12, 0.24, (0.38, 0.78, 1.00), MAT_EMISSIVE, cast_shadow=False)
                mb.box(mat_trans(-9.5, 4.0, lz), 4.0, 8.0, 4.5, (0.08, 0.07, 0.09), MAT_MATTE, cast_shadow=False)
            emit_limo_exterior(mb, [0.0, 0.0, limo_z], 0.0)
            point_lights.append((np.array([0.0, 0.65, limo_z + 3.6], np.float32), np.array([0.85, 0.92, 1.00], np.float32), 3.0))
            point_lights.append((np.array([0.0, 0.75, limo_z - 3.2], np.float32), np.array([0.15, 0.18, 0.95], np.float32), 1.8))
            cam_pos = np.array([-4.4, 1.35, limo_z + 4.8], np.float32)
            target = np.array([0.0, 0.75, limo_z + 0.5], np.float32)
            fov = 44.0
            shadow_center = np.array([0.0, 0.6, limo_z], np.float32)
            dof_focus, dof_range = 6.0, 14.0
            if t > 20.0:
                HUD["route_prog"] = smoothstep(20.0, 23.8, t)

    # --------------------------------------------------------------------------
    # ACT 2 (24 - 56s): TARMAC ARRIVAL & CLIMBING UP THE AIRPLANE STAIRS
    # --------------------------------------------------------------------------
    elif t < 56.0:
        HUD["act_tag"] = "ANDREWS AIRFIELD // 02:05 AM"
        if 24.4 <= t <= 29.2:
            HUD["title"] = "BOARDING PROTOCOL"
            HUD["subtitle"] = "ACT II  |  AIR FORCE JET"
            HUD["title_alpha"] = smoothstep(24.4, 25.1, t) * (1.0 - smoothstep(28.2, 29.2, t))

        mb.box(mat_trans(0, -0.05, 0), 50.0, 0.10, 44.0, (0.08, 0.08, 0.09), MAT_GLOSS, cast_shadow=False, subdiv=6)
        mb.box(mat_trans(4.55, 0.01, -7.8), 1.25, 0.02, 5.8, (0.14, 0.16, 0.55), MAT_CARPET, cast_shadow=False)
        for k in range(-3, 4):
            mb.box(mat_trans(k * 4.0, 0.008, -11.0), 1.8, 0.016, 0.16, (0.15, 0.68, 0.90), MAT_EMISSIVE, cast_shadow=False)
            mb.ellipsoid(mat_trans(k * 4.5, 0.14, -14.5), 0.14, 0.14, 0.14, (1.00, 0.55, 0.12), MAT_EMISSIVE, cast_shadow=False)

        strobe = (int(t * 2.5) % 3 == 0)
        emit_airplane(mb, [0.0, 0.0, 0.0], yaw=0.0, gear_down=True, hatch_open=True, strobe_on=strobe)
        emit_airstairs(mb, x_hatch=4.55, z_hatch=-1.45)

        point_lights.append((np.array([4.55, 2.9, -1.6], np.float32), np.array([0.45, 0.80, 1.05], np.float32), 2.5))
        point_lights.append((np.array([2.5, 5.5, -7.5], np.float32), np.array([0.85, 0.90, 0.98], np.float32), 2.8))
        sky_top = np.array([0.14, 0.08, 0.05], np.float32)
        sky_hor = np.array([0.30, 0.20, 0.14], np.float32)
        sun_dir = np.array([-0.35, 0.78, -0.52], np.float32)

        # Limo pulls up smoothly and aligns rear door with the red carpet (x ~ 4.55)
        u_limo = ease_out_cubic(smoothstep(24.0, 31.2, t))
        limo_x = lerp(-12.0, 5.05, u_limo)
        door_ang = smoothstep(31.4, 32.8, t) * 1.25 * (1.0 - smoothstep(42.0, 44.0, t))
        emit_limo_exterior(mb, [limo_x, 0.0, -9.8], yaw=math.pi * 0.5, door_open=door_ang)

        emit_mannequin(mb, pose_stand_alert(t, [3.55, 0.0, -6.2], 1.55, 0.2), "guard")
        emit_mannequin(mb, pose_stand_alert(t, [5.55, 0.0, -6.2], -1.55, 1.7), "guard")

        if t < 32.2:
            emit_mannequin(mb, pose_stand_alert(t, [4.55, 0.0, -8.8], 0.0), "vip")
            emit_mannequin(mb, pose_stand_alert(t, [4.05, 0.0, -9.0], 0.0), "agent")
        elif t < 40.5:
            uw = smoothstep(32.2, 40.5, t)
            vz = lerp(-8.8, -4.95, uw)
            az = lerp(-9.0, -5.55, uw)
            emit_mannequin(mb, pose_walk(t * 5.2, [4.55, 0.0, vz], 0.0, hold_briefcase=True), "vip")
            emit_mannequin(mb, pose_walk(t * 5.2 + 0.8, [4.05, 0.0, az], 0.05), "agent")
        elif t < 52.5:
            uv = smoothstep(40.5, 49.0, t)
            if uv < 1.0:
                vz = lerp(-4.95, -1.95, uv)
                vy = uv * 2.00
                p_vip = pose_climb_stairs(uv * 10.0 * math.pi, [4.55, vy, vz], 0.0, hold_briefcase=True)
            else:
                u_in = smoothstep(49.0, 52.5, t)
                p_vip = pose_walk(t * 4.2, [4.55, 2.00, lerp(-1.95, -1.05, u_in)], 0.0, speed=0.7, hold_briefcase=True)
                p_vip["torso_pitch"] = 0.24 * smoothstep(49.5, 51.5, t)
                p_vip["head_pitch"] = 0.16 * smoothstep(49.5, 51.5, t)
            emit_mannequin(mb, p_vip, "vip")

            ua = smoothstep(42.5, 51.8, t)
            if ua <= 0.01:
                u_app = smoothstep(40.5, 42.5, t)
                p_ag = pose_walk(t * 5.0, [lerp(4.05, 4.35, u_app), 0.0, lerp(-5.55, -4.95, u_app)], 0.0)
            else:
                az = lerp(-4.95, -1.95, ua)
                ay = ua * 2.00
                p_ag = pose_climb_stairs(ua * 10.0 * math.pi + 1.0, [4.35, ay, az], 0.0)
            emit_mannequin(mb, p_ag, "agent")
        else:
            u_ag = smoothstep(52.5, 55.6, t)
            p_ag = pose_walk(t * 4.5, [4.35, 2.00, lerp(-1.95, -0.95, u_ag)], 0.0, speed=0.75)
            p_ag["torso_pitch"] = 0.24
            emit_mannequin(mb, p_ag, "agent")

        if t < 30.5:
            u = smoothstep(24.0, 30.5, t)
            cam_pos = lerp(np.array([13.5, 3.6, -13.5]), np.array([8.8, 2.2, -13.2]), u)
            target = lerp(np.array([2.5, 2.0, -3.5]), np.array([3.8, 1.4, -8.5]), u)
            fov = 46.0
            shadow_center = np.array([3.5, 1.2, -6.0], np.float32); shadow_radius = 15.0
        elif t < 40.5:
            u = smoothstep(30.5, 40.5, t)
            cam_pos = lerp(np.array([7.6, 1.45, -10.8]), np.array([7.2, 1.8, -5.8]), u)
            target = lerp(np.array([4.3, 1.15, -8.5]), np.array([4.5, 1.35, -4.6]), u)
            fov = 44.0
            shadow_center = np.array([4.4, 1.2, -6.2], np.float32); shadow_radius = 10.0
            if 35.0 < t < 39.5:
                HUD["callouts"].append(([4.55, 1.95, lerp(-8.8, -4.95, smoothstep(32.2, 40.5, t))], "BOARDING // VIP", (245, 200, 65)))
        elif t < 50.5:
            u = smoothstep(40.5, 50.5, t)
            cam_pos = lerp(np.array([8.8, 1.5, -6.2]), np.array([8.1, 3.6, -2.8]), u)
            target = lerp(np.array([4.5, 1.1, -4.4]), np.array([4.5, 2.65, -2.2]), u)
            fov = 44.0
            shadow_center = np.array([4.4, 1.6, -3.2], np.float32); shadow_radius = 9.0
        else:
            u = smoothstep(50.5, 56.0, t)
            cam_pos = lerp(np.array([7.6, 3.4, -2.5]), np.array([6.2, 2.9, -2.8]), u)
            target = np.array([4.55, 2.75, -1.65], np.float32)
            fov = 42.0
            shadow_center = np.array([4.5, 2.2, -2.0], np.float32); shadow_radius = 7.0
        dof_focus = float(np.linalg.norm(target - cam_pos))
        dof_range = 12.0

    # --------------------------------------------------------------------------
    # ACT 3 (56 - 82s): JET CABIN BRIEFING -> BANKING THROUGH NIGHT CLOUDS
    # --------------------------------------------------------------------------
    elif t < 82.0:
        HUD["act_tag"] = "AIRBORNE // ALT 34,000 FT"
        if 56.4 <= t <= 61.2:
            HUD["title"] = "AIRBORNE BRIEFING"
            HUD["subtitle"] = "ACT III  |  EN ROUTE TO D.C."
            HUD["title_alpha"] = smoothstep(56.4, 57.1, t) * (1.0 - smoothstep(60.2, 61.2, t))

        if t < 69.5:
            emit_jet_cabin(mb, t)
            for k in range(4):
                cz = ((k * 4.5 - t * 6.5) % 18.0) - 9.0
                mb.ellipsoid(mat_trans(-4.2, 1.2 + (k % 2) * 0.4, cz), 1.4, 0.5, 2.0, (0.28, 0.28, 0.34), MAT_MATTE, cast_shadow=False)
                mb.ellipsoid(mat_trans( 4.2, 1.1 + (k % 2) * 0.5, cz + 1.5), 1.5, 0.5, 2.1, (0.28, 0.28, 0.34), MAT_MATTE, cast_shadow=False)

            point_lights.append((np.array([0.0, 2.05, 0.0], np.float32), np.array([0.82, 0.88, 0.98], np.float32), 2.2))
            point_lights.append((np.array([0.0, 1.05, 0.0], np.float32), np.array([0.98, 0.78, 0.22], np.float32), 1.6))

            emit_mannequin(mb, pose_sit_talk(t, [0.80, 0.0, -0.20], -1.52, talk_amp=0.65, lean=0.14), "vip")
            emit_mannequin(mb, pose_sit_talk(t + 2.0, [-0.80, 0.0, 0.20], 1.52, talk_amp=1.20, lean=0.18, hold_tablet=False), "agent")
            emit_mannequin(mb, pose_stand_alert(t, [0.0, 0.0, -3.05], 0.0), "guard")

            sun_dir = np.array([-0.55, 0.65, 0.52], np.float32)
            amb_col = np.array([0.30, 0.28, 0.28], np.float32)
            shadow_center = np.array([0.0, 1.0, 0.0], np.float32); shadow_radius = 5.0

            u = smoothstep(56.0, 69.5, t)
            ang = lerp(-0.55, 0.65, u)
            cam_pos = np.array([math.sin(ang) * 1.15, 1.48 - 0.15 * math.sin(u * math.pi), 2.45 - u * 0.5], np.float32)
            target = np.array([0.0, 0.92, -0.15], np.float32)
            fov = 46.0
            dof_focus = 2.6; dof_range = 4.5
            if 61.5 < t < 67.5:
                HUD["callouts"].append(([0.0, 1.05, 0.0], "FLIGHT VECTOR // WHITE HOUSE", (245, 200, 65)))
        else:
            u = smoothstep(69.5, 82.0, t)
            bank = math.sin(u * math.pi) * 0.28
            pitch = -0.06 * smoothstep(76.0, 82.0, t)
            strobe = (int(t * 3.0) % 2 == 0)
            emit_airplane(mb, [0.0, 0.0, 0.0], yaw=0.0, pitch=pitch, roll=bank, gear_down=False, hatch_open=False, strobe_on=strobe)
            for k in range(18):
                cx = 28.0 - ((t * 11.0 + k * 4.7) % 56.0)
                cy = -4.5 + ((k * 37) % 10) * 0.85
                cz = -14.0 + ((k * 53) % 28)
                if abs(cz) < 3.2 and abs(cy - 2.5) < 2.2:
                    cz += 6.5
                mb.ellipsoid(mat_trans(cx, cy, cz), 3.6 + (k % 3), 1.1, 2.6 + (k % 2), (0.34, 0.30, 0.28), MAT_MATTE, cast_shadow=False)
                mb.ellipsoid(mat_trans(cx + 1.8, cy + 0.3, cz + 0.8), 2.6, 0.9, 2.0, (0.38, 0.33, 0.30), MAT_MATTE, cast_shadow=False)

            sky_top = np.array([0.16, 0.09, 0.06], np.float32)
            sky_hor = np.array([0.36, 0.22, 0.14], np.float32)
            sun_dir = np.array([0.35, 0.65, -0.68], np.float32)
            sun_col = np.array([0.82, 0.86, 0.96], np.float32)
            amb_col = np.array([0.28, 0.24, 0.24], np.float32)
            shadow_center = np.array([0.0, 2.5, 0.0], np.float32); shadow_radius = 12.0

            ang = lerp(-0.55, 0.72, u)
            cam_pos = np.array([math.cos(ang) * 11.5 - 2.0, 5.0 - u * 1.4, math.sin(ang) * 13.5 - 4.0], np.float32)
            target = np.array([0.5, 2.6, 0.0], np.float32)
            fov = 44.0
            cam_roll = -bank * 0.35
            dof_focus = float(np.linalg.norm(target - cam_pos)); dof_range = 18.0
            HUD["route_prog"] = smoothstep(72.0, 81.5, t)

    # --------------------------------------------------------------------------
    # ACT 4 (82 - 114s): ARRIVAL -> PORTICO COLUMNS -> INTO THE WHITE HOUSE
    # --------------------------------------------------------------------------
    elif t < 114.0:
        HUD["act_tag"] = "1600 PENNSYLVANIA AVE // 03:10 AM"
        if 82.4 <= t <= 87.2:
            HUD["title"] = "THE WHITE HOUSE"
            HUD["subtitle"] = "ACT IV  |  NORTH PORTICO ENTRY"
            HUD["title_alpha"] = smoothstep(82.4, 83.1, t) * (1.0 - smoothstep(86.2, 87.2, t))

        sky_top = np.array([0.18, 0.11, 0.07], np.float32)
        sky_hor = np.array([0.36, 0.27, 0.22], np.float32)
        sun_dir = np.array([0.38, 0.65, 0.65], np.float32)
        sun_col = np.array([0.86, 0.88, 0.94], np.float32)
        amb_col = np.array([0.26, 0.24, 0.23], np.float32)

        door_open = smoothstep(103.5, 106.2, t) * 1.38
        emit_white_house_exterior(mb, door_open=door_open)

        point_lights.append((np.array([0.0, 4.5, 5.2], np.float32), np.array([0.48, 0.78, 1.00], np.float32), 2.2))
        point_lights.append((np.array([0.0, 2.2, 2.0], np.float32), np.array([0.45, 0.78, 1.02], np.float32), 1.5 + door_open * 1.8))

        u_car = ease_out_cubic(smoothstep(82.0, 91.5, t))
        limo_x = lerp(-16.0, 0.45, u_car)
        limo_door = smoothstep(91.8, 93.2, t) * 1.25 * (1.0 - smoothstep(98.0, 100.0, t))
        emit_limo_exterior(mb, [limo_x, 0.0, 11.2], yaw=-math.pi * 0.5, door_open=limo_door)

        emit_mannequin(mb, pose_stand_alert(t, [-1.75, 0.60, 5.8], 0.15, 0.1), "guard")
        emit_mannequin(mb, pose_stand_alert(t, [ 1.75, 0.60, 5.8], -0.15, 1.4), "guard")

        if t >= 92.4:
            uw = smoothstep(92.4, 113.5, t)
            vz = lerp(9.8, 0.8, uw)
            vy = (1.0 - smoothstep(6.95, 8.35, vz)) * 0.60
            on_steps = 1.0 if (7.0 < vz < 8.4) else 0.0
            p_vip = pose_walk(t * 5.0, [0.35, vy, vz], math.pi, speed=0.9, hold_briefcase=True)
            if on_steps > 0.5:
                p_vip["l_hip_rx"] *= 1.25; p_vip["r_hip_rx"] *= 1.25
            emit_mannequin(mb, p_vip, "vip")

            az = lerp(10.3, 1.4, smoothstep(93.2, 113.8, t))
            ay = (1.0 - smoothstep(6.95, 8.35, az)) * 0.60
            emit_mannequin(mb, pose_walk(t * 5.0 + 1.1, [-0.45, ay, az], math.pi, speed=0.9), "agent")

        if t < 93.0:
            u = smoothstep(82.0, 93.0, t)
            cam_pos = lerp(np.array([10.5, 3.6, 19.5]), np.array([3.6, 1.85, 15.2]), u)
            target = lerp(np.array([0.0, 3.8, 4.5]), np.array([0.0, 1.8, 7.5]), u)
            fov = 46.0
            shadow_center = np.array([0.0, 2.0, 7.0], np.float32); shadow_radius = 16.0
        elif t < 104.5:
            u = smoothstep(93.0, 104.5, t)
            cam_pos = lerp(np.array([2.8, 1.65, 13.5]), np.array([0.85, 1.85, 8.8]), u)
            target = lerp(np.array([0.0, 1.45, 7.5]), np.array([0.0, 2.15, 4.2]), u)
            fov = 44.0
            shadow_center = np.array([0.0, 1.5, 6.2], np.float32); shadow_radius = 11.0
        else:
            u = smoothstep(104.5, 114.0, t)
            cam_pos = lerp(np.array([0.65, 1.95, 8.4]), np.array([0.12, 2.05, 4.1]), u)
            target = lerp(np.array([0.0, 1.95, 3.5]), np.array([0.0, 1.85, 0.2]), u)
            fov = 46.0
            shadow_center = np.array([0.0, 1.6, 3.2], np.float32); shadow_radius = 8.0
        dof_focus = float(np.linalg.norm(target - cam_pos)); dof_range = 16.0

    # --------------------------------------------------------------------------
    # ACT 5 (114 - 138s): GRAND CORRIDOR -> THE OVAL OFFICE BRIEFING
    # --------------------------------------------------------------------------
    elif t < 138.0:
        if t < 124.0:
            HUD["act_tag"] = "WEST WING // CROSS HALL"
            emit_white_house_corridor(mb)
            point_lights.append((np.array([0.0, 3.9, 0.0], np.float32), np.array([0.52, 0.82, 1.02], np.float32), 2.4))
            point_lights.append((np.array([0.0, 3.9, -6.0], np.float32), np.array([0.52, 0.82, 1.02], np.float32), 2.0))
            amb_col = np.array([0.32, 0.30, 0.30], np.float32)

            u = smoothstep(114.0, 124.0, t)
            cz = lerp(5.5, -4.5, u)
            emit_mannequin(mb, pose_walk(t * 5.6, [0.35, 0.0, cz], math.pi, speed=1.0, hold_briefcase=True), "vip")
            emit_mannequin(mb, pose_walk(t * 5.6 + 1.0, [-0.45, 0.0, cz + 0.55], math.pi, speed=1.0), "agent")
            emit_mannequin(mb, pose_stand_alert(t, [-1.55, 0.0, -3.0], 1.55, 0.3), "guard")
            emit_mannequin(mb, pose_stand_alert(t, [ 1.55, 0.0, -3.0], -1.55, 1.1), "guard")

            cam_pos = np.array([-0.35, 1.48, cz - 3.2], np.float32)
            target = np.array([0.0, 1.25, cz + 0.2], np.float32)
            fov = 45.0
            shadow_center = np.array([0.0, 1.0, cz], np.float32); shadow_radius = 6.0
            dof_focus = 3.5; dof_range = 7.0
        else:
            HUD["act_tag"] = "THE OVAL OFFICE // 03:18 AM"
            if 124.4 <= t <= 128.5:
                HUD["title"] = "THE OVAL OFFICE"
                HUD["subtitle"] = "ACT V  |  FINAL BRIEFING"
                HUD["title_alpha"] = smoothstep(124.4, 125.0, t) * (1.0 - smoothstep(127.6, 128.5, t))

            emit_oval_office(mb, t)
            point_lights.append((np.array([-0.75, 1.35, -2.05], np.float32), np.array([0.45, 0.85, 0.65], np.float32), 1.8))
            point_lights.append((np.array([0.05, 1.15, -1.85], np.float32), np.array([0.95, 0.78, 0.25], np.float32), 1.4))
            point_lights.append((np.array([0.0, 3.6, -1.2], np.float32), np.array([0.80, 0.85, 0.96], np.float32), 2.2))

            sun_dir = np.array([0.15, 0.45, 0.88], np.float32)
            sun_col = np.array([0.82, 0.80, 0.76], np.float32)
            amb_col = np.array([0.30, 0.29, 0.30], np.float32)

            # VIP walks behind the Resolute Desk (never intersecting the desk mesh)
            u_in = smoothstep(124.0, 127.2, t)
            if u_in < 1.0:
                vx = lerp(-2.1, 0.0, u_in)
                vyaw = lerp(math.pi * 0.5, 0.0, smoothstep(126.2, 127.2, t))
                p_vip = pose_walk(t * 4.5, [vx, 0.0, -2.75], vyaw, speed=0.8)
            else:
                g = math.sin(t * 2.2)
                p_vip = {
                    "pos": [0.0, 0.0, -2.75], "yaw": 0.0,
                    "torso_pitch": 0.24 + 0.04 * math.sin(t * 1.2),
                    "head_yaw": g * 0.22, "head_pitch": 0.14,
                    "l_sh_rx": -0.78 + g * 0.15, "l_el_rx": -0.55,
                    "r_sh_rx": -0.82 - g * 0.18, "r_el_rx": -0.60,
                    "l_sh_rz": 0.14, "r_sh_rz": -0.14,
                }
            emit_mannequin(mb, p_vip, "vip")

            g2 = math.sin(t * 2.6 + 1.0)
            p_ag = {
                "pos": [-0.55, 0.0, -0.95], "yaw": 2.95,
                "torso_pitch": 0.16, "head_yaw": -0.15, "head_pitch": 0.10,
                "l_sh_rx": -0.65 + g2 * 0.28, "l_el_rx": -0.75,
                "r_sh_rx": -0.45, "r_el_rx": -0.85,
                "l_sh_rz": 0.08, "r_sh_rz": -0.08,
            }
            emit_mannequin(mb, p_ag, "agent")
            emit_mannequin(mb, pose_stand_alert(t, [0.65, 0.0, -0.95], -2.85, 0.8), "guard")

            u_cam = smoothstep(124.0, 138.0, t)
            ang = lerp(-0.48, 0.42, u_cam)
            cam_pos = np.array([math.sin(ang) * 3.8, lerp(2.15, 1.55, u_cam), -1.8 + math.cos(ang) * 3.6], np.float32)
            target = np.array([0.0, 1.15, -1.95], np.float32)
            fov = lerp(46.0, 39.0, u_cam)
            shadow_center = np.array([0.0, 1.0, -1.8], np.float32); shadow_radius = 6.0
            dof_focus = float(np.linalg.norm(target - cam_pos)); dof_range = 6.5
            if 129.0 < t < 136.5:
                HUD["callouts"].append(([0.05, 1.05, -1.85], "DIRECTIVE // CONFIRMED", (70, 90, 240)))

    # --------------------------------------------------------------------------
    # ACT 6 (138 - 150s): EPILOGUE PULL-BACK & CLOSING DOCUMENTARY CARD
    # --------------------------------------------------------------------------
    else:
        HUD["act_tag"] = "WASHINGTON, D.C. // 03:25 AM"
        sky_top = np.array([0.20, 0.12, 0.08], np.float32)
        sky_hor = np.array([0.42, 0.30, 0.24], np.float32)
        sun_dir = np.array([0.40, 0.62, 0.66], np.float32)
        sun_col = np.array([0.85, 0.86, 0.92], np.float32)

        emit_white_house_exterior(mb, door_open=0.0)
        emit_limo_exterior(mb, [0.45, 0.0, 11.2], yaw=-math.pi * 0.5, door_open=0.0)
        emit_mannequin(mb, pose_stand_alert(t, [-1.75, 0.60, 5.8], 0.15, 0.1), "guard")
        emit_mannequin(mb, pose_stand_alert(t, [ 1.75, 0.60, 5.8], -0.15, 1.4), "guard")
        point_lights.append((np.array([0.0, 4.5, 5.2], np.float32), np.array([0.48, 0.78, 1.00], np.float32), 2.2))

        u = smoothstep(138.0, 148.5, t)
        cam_pos = lerp(np.array([0.0, 2.2, 10.8]), np.array([-8.5, 7.8, 28.0]), u)
        target = lerp(np.array([0.0, 3.2, 3.5]), np.array([-3.0, 4.8, 1.0]), u)
        fov = 45.0
        shadow_center = np.array([0.0, 2.5, 4.0], np.float32); shadow_radius = 18.0
        dof_focus = float(np.linalg.norm(target - cam_pos)); dof_range = 24.0
        if t >= 143.0:
            HUD["end_card"] = smoothstep(143.0, 145.5, t)

    sun_dir = (sun_dir / np.linalg.norm(sun_dir)).astype(np.float32)
    verts, vnorms, fnorms, cols, mats, cast_sh = mb.build()

    return {
        "verts": verts, "vnorms": vnorms, "fnorms": fnorms, "cols": cols, "mats": mats, "cast_sh": cast_sh,
        "cam_pos": cam_pos.astype(np.float32), "target": target.astype(np.float32), "fov": fov, "roll": cam_roll,
        "sky_top": sky_top, "sky_hor": sky_hor, "amb_col": amb_col, "sun_dir": sun_dir, "sun_col": sun_col,
        "rim_col": rim_col, "point_lights": point_lights,
        "shadow_center": shadow_center, "shadow_radius": shadow_radius,
        "dof_focus": dof_focus, "dof_range": dof_range,
        "HUD": HUD, "is_night": is_night,
    }


# ==============================================================================
# 6. SHADOW MAP & SMOOTH PHONG + FRESNEL Z-BUFFER RASTERIZER
# ==============================================================================
def compute_light_basis(sun_dir):
    lf = -sun_dir / np.linalg.norm(sun_dir)
    lr = np.cross(lf, np.array([0.0, 1.0, 0.0], np.float32))
    rn = float(np.linalg.norm(lr))
    lr = lr / rn if rn > 1e-6 else np.array([1.0, 0.0, 0.0], np.float32)
    return lr, np.cross(lr, lf), lf


def rasterize_shadow(sm, verts, fnorms, cast_sh, sun_dir, shadow_center, shadow_radius, lr, lu, lf):
    sm_size = sm.shape[0]
    keep = (cast_sh > 0) & ((fnorms @ sun_dir) > 0.0)
    if not keep.any():
        return
    dv = verts[keep] - shadow_center[None, None, :]
    sc = (sm_size - 1) / (2.0 * shadow_radius)
    sx = (dv @ lr + shadow_radius) * sc
    sy = (shadow_radius - dv @ lu) * sc
    lz = dv @ lf

    xs_all = np.arange(sm_size, dtype=np.float32)[None, :]
    ys_all = np.arange(sm_size, dtype=np.float32)[:, None]

    areas = (sx[:, 1] - sx[:, 0]) * (sy[:, 2] - sy[:, 0]) - (sy[:, 1] - sy[:, 0]) * (sx[:, 2] - sx[:, 0])
    minx, maxx = sx.min(axis=1), sx.max(axis=1)
    miny, maxy = sy.min(axis=1), sy.max(axis=1)
    valid = np.where((np.abs(areas) >= 0.45) & (maxx >= 0) & (minx < sm_size) & (maxy >= 0) & (miny < sm_size))[0]

    for i in valid:
        x0, x1, x2 = sx[i, 0], sx[i, 1], sx[i, 2]
        y0, y1, y2 = sy[i, 0], sy[i, 1], sy[i, 2]
        z0, z1, z2 = lz[i, 0], lz[i, 1], lz[i, 2]
        area = areas[i]
        if area < 0:
            x1, y1, z1, x2, y2, z2 = x2, y2, z2, x1, y1, z1
            area = -area
        x0i, x1i = max(0, int(minx[i])), min(sm_size - 1, int(maxx[i]))
        y0i, y1i = max(0, int(miny[i])), min(sm_size - 1, int(maxy[i]))
        if x1i < x0i or y1i < y0i:
            continue
        xs, ys = xs_all[:, x0i:x1i + 1], ys_all[y0i:y1i + 1, :]
        w0 = (x2 - x1) * (ys - y1) - (y2 - y1) * (xs - x1)
        w1 = (x0 - x2) * (ys - y2) - (y0 - y2) * (xs - x2)
        mask = (w0 >= -0.01) & (w1 >= -0.01) & ((area - w0 - w1) >= -0.01)
        if not mask.any():
            continue
        my_l, mx_l = np.nonzero(mask)
        w2 = area - w0[my_l, mx_l] - w1[my_l, mx_l]
        z = (w0[my_l, mx_l] * z0 + w1[my_l, mx_l] * z1 + w2 * z2) / area
        my, mx = my_l + y0i, mx_l + x0i
        zm = z < sm[my, mx]
        if zm.any():
            sm[my[zm], mx[zm]] = z[zm]


def clip_triangles_znear(attr_tris, zn=0.22):
    zc = attr_tris[:, :, 2]
    cnt = (zc >= zn).sum(axis=1)
    all_in = (cnt == 3)
    part_idx = np.where((cnt == 1) | (cnt == 2))[0]
    if len(part_idx) == 0:
        return attr_tris[all_in], np.where(all_in)[0]
    out_tris = [attr_tris[all_in]]
    out_orig = [np.where(all_in)[0]]
    extra_t, extra_o = [], []
    for idx in part_idx:
        vs = attr_tris[idx]
        ins = [vs[k, 2] >= zn for k in range(3)]
        poly = []
        for k in range(3):
            va, vb = vs[k], vs[(k + 1) % 3]
            if ins[k]:
                poly.append(va)
            if ins[k] != ins[(k + 1) % 3]:
                t_c = (zn - va[2]) / (vb[2] - va[2])
                poly.append(va + t_c * (vb - va))
        for k in range(1, len(poly) - 1):
            extra_t.append(np.stack([poly[0], poly[k], poly[k + 1]], axis=0))
            extra_o.append(idx)
    if extra_t:
        out_tris.append(np.array(extra_t, dtype=np.float32))
        out_orig.append(np.array(extra_o, dtype=np.int32))
    return np.concatenate(out_tris, 0), np.concatenate(out_orig, 0)


def render_3d_pass(state, sm, lr, lu, lf, W, H, xs_all, ys_all, yg, star_yx):
    verts = state["verts"]
    vnorms = state["vnorms"]
    fnorms = state["fnorms"]
    cols = state["cols"]
    mats = state["mats"]
    cam_pos = state["cam_pos"]
    target = state["target"]
    sun_dir = state["sun_dir"]
    sky_top, sky_hor = state["sky_top"], state["sky_hor"]
    amb_col, sun_col, rim_col = state["amb_col"], state["sun_col"], state["rim_col"]
    scenter, srad = state["shadow_center"], state["shadow_radius"]
    plights = state["point_lights"]

    cr, cu, cf = look_at_basis(cam_pos, target, state["roll"])
    focal = (H * 0.5) / math.tan(math.radians(state["fov"]) * 0.5)

    centers = verts.mean(axis=1)
    fm = np.einsum("ij,ij->i", centers - cam_pos, fnorms) < 0.0
    if not fm.any():
        cbuf = np.broadcast_to(sky_top * (1.0 - yg) + sky_hor * yg, (H, W, 3)).copy()
        return cbuf, np.full((H, W), 1e9, np.float32), cr, cu, cf, focal

    vw, nw, cw, mw, cenw = verts[fm], vnorms[fm], cols[fm], mats[fm], centers[fm]

    dv = vw - cam_pos[None, None, :]
    xc, yc, zc = dv @ cr, dv @ cu, dv @ cf
    inf = zc.max(axis=1) >= 0.22
    vw, nw, cw, mw, cenw = vw[inf], nw[inf], cw[inf], mw[inf], cenw[inf]
    xc, yc, zc = xc[inf], yc[inf], zc[inf]

    sm_size = sm.shape[0]
    v_off = vw + nw * 0.035 - scenter[None, None, :]
    inv_2r = (sm_size - 1) / (2.0 * srad)
    sm_x = (v_off @ lr + srad) * inv_2r
    sm_y = (srad - v_off @ lu) * inv_2r
    lz = v_off @ lf

    N = len(vw)
    pt_l = np.zeros((N, 3), np.float32)
    if plights:
        fn_sel = fnorms[fm][inf]
        for lp, lcol, lpow in plights:
            lv = lp[None, :] - cenw
            d2 = np.sum(lv * lv, axis=1)
            dist = np.maximum(1e-3, np.sqrt(d2))
            ndotl = np.maximum(0.22, np.einsum("ij,ij->i", fn_sel, lv / dist[:, None]))
            att = (lpow * ndotl) / (1.0 + 0.14 * d2)
            pt_l += att[:, None] * lcol[None, :]

    attr = np.stack([xc, yc, zc, nw[:, :, 0], nw[:, :, 1], nw[:, :, 2], sm_x, sm_y, lz], axis=2)
    attr_c, orig_idx = clip_triangles_znear(attr, zn=0.22)

    cbuf = np.broadcast_to(sky_top * (1.0 - yg) + sky_hor * yg, (H, W, 3)).copy()
    if state["is_night"]:
        sy_s, sx_s = star_yx
        cbuf[sy_s, sx_s] = [0.65, 0.58, 0.54]
    zbuf = np.full((H, W), 1e9, np.float32)

    if len(attr_c) == 0:
        return cbuf, zbuf, cr, cu, cf, focal

    iz = 1.0 / attr_c[:, :, 2]
    sx = W * 0.5 + attr_c[:, :, 0] * iz * focal
    sy = H * 0.5 - attr_c[:, :, 1] * iz * focal
    area = (sx[:, 2] - sx[:, 0]) * (sy[:, 1] - sy[:, 0]) - (sy[:, 2] - sy[:, 0]) * (sx[:, 1] - sx[:, 0])
    minx, maxx = sx.min(axis=1), sx.max(axis=1)
    miny, maxy = sy.min(axis=1), sy.max(axis=1)

    keep_s = (area > 0.35) & (maxx >= 0) & (minx < W) & (maxy >= 0) & (miny < H)
    idxs = np.where(keep_s)[0]
    idxs = idxs[np.argsort(attr_c[idxs, :, 2].mean(axis=1))]

    sm_max = sm_size - 2
    sm_f = sm.ravel()
    zflat = zbuf.ravel()
    cflat = cbuf.reshape(-1, 3)
    z_mins = attr_c[:, :, 2].min(axis=1)

    c_sel_all = cw[orig_idx]
    m_sel_all = mw[orig_idx]
    pt_sel_all = pt_l[orig_idx]
    cen_sel_all = cenw[orig_idx]

    for i in idxs:
        xl, xh = max(0, int(minx[i])), min(W - 1, int(maxx[i]))
        yl, yh = max(0, int(miny[i])), min(H - 1, int(maxy[i]))
        if xh < xl or yh < yl:
            continue
        zb_sub = zbuf[yl:yh + 1, xl:xh + 1]
        if z_mins[i] >= zb_sub.max():
            continue

        x0, x1, x2 = sx[i]
        y0, y1, y2 = sy[i]
        xs, ys = xs_all[:, xl:xh + 1], ys_all[yl:yh + 1, :]
        w0 = (x1 - x2) * (ys - y1) - (y1 - y2) * (xs - x1)
        w1 = (x2 - x0) * (ys - y2) - (y2 - y0) * (xs - x2)
        mask = (w0 >= -0.001) & (w1 >= -0.001) & ((area[i] - w0 - w1) >= -0.001)
        if not mask.any():
            continue

        my_l, mx_l = np.nonzero(mask)
        inv_a = 1.0 / area[i]
        b0 = w0[my_l, mx_l] * inv_a
        b1 = w1[my_l, mx_l] * inv_a
        b2 = 1.0 - b0 - b1
        i0, i1, i2 = iz[i, 0], iz[i, 1], iz[i, 2]
        z = 1.0 / (b0 * i0 + b1 * i1 + b2 * i2)
        zm = z < zb_sub[my_l, mx_l]
        if not zm.any():
            continue

        z_sel = z[zm]
        p0 = (b0[zm] * i0) * z_sel
        p1 = (b1[zm] * i1) * z_sel
        p2 = 1.0 - p0 - p1
        lin_idx = (my_l[zm] + yl) * W + (mx_l[zm] + xl)

        mat = m_sel_all[i]
        albedo = c_sel_all[i]

        if mat == MAT_EMISSIVE:
            col = np.broadcast_to(albedo * 1.35, (len(z_sel), 3)).copy()
        else:
            a0, a1, a2 = attr_c[i, 0], attr_c[i, 1], attr_c[i, 2]
            nx = p0 * a0[3] + p1 * a1[3] + p2 * a2[3]
            ny = p0 * a0[4] + p1 * a1[4] + p2 * a2[4]
            nz = p0 * a0[5] + p1 * a1[5] + p2 * a2[5]
            nlen = np.maximum(1e-6, np.sqrt(nx * nx + ny * ny + nz * nz))
            nx /= nlen; ny /= nlen; nz /= nlen

            smx = np.maximum(0, np.minimum((p0 * a0[6] + p1 * a1[6] + p2 * a2[6]).astype(np.int32), sm_max))
            smy = np.maximum(0, np.minimum((p0 * a0[7] + p1 * a1[7] + p2 * a2[7]).astype(np.int32), sm_max))
            lzp = p0 * a0[8] + p1 * a1[8] + p2 * a2[8]
            sb = smy * sm_size + smx
            in_sun = (
                (lzp <= sm_f[sb]).view(np.uint8)
                + (lzp <= sm_f[sb + 1]).view(np.uint8)
                + (lzp <= sm_f[sb + sm_size]).view(np.uint8)
                + (lzp <= sm_f[sb + sm_size + 1]).view(np.uint8)
            ).astype(np.float32) * 0.25

            ndotl = np.maximum(0.0, nx * sun_dir[0] + ny * sun_dir[1] + nz * sun_dir[2])
            hemi = 0.72 + 0.36 * (0.5 + 0.5 * ny)
            light = (amb_col * hemi[:, None]) + (ndotl * in_sun)[:, None] * sun_col[None, :] + pt_sel_all[i][None, :]
            col = albedo[None, :] * light

            vx = cam_pos[0] - cen_sel_all[i, 0]
            vy = cam_pos[1] - cen_sel_all[i, 1]
            vz = cam_pos[2] - cen_sel_all[i, 2]
            vlen = max(1e-5, math.sqrt(vx * vx + vy * vy + vz * vz))
            vx /= vlen; vy /= vlen; vz /= vlen
            ndotv = np.maximum(0.0, nx * vx + ny * vy + nz * vz)

            rim = ((1.0 - ndotv) ** 3.2) * (0.38 if mat in (MAT_MATTE, MAT_SUIT) else 0.52)
            col += rim[:, None] * rim_col[None, :]

            if mat in (MAT_GLOSS, MAT_GLASS, MAT_SUIT):
                hx, hy, hz = vx + sun_dir[0], vy + sun_dir[1], vz + sun_dir[2]
                hlen = max(1e-5, math.sqrt(hx * hx + hy * hy + hz * hz))
                ndoth = np.maximum(0.0, (nx * hx + ny * hy + nz * hz) / hlen)
                sp_pow, sp_str = (36, 0.70) if mat in (MAT_GLOSS, MAT_GLASS) else (14, 0.16)
                spec = (ndoth ** sp_pow) * sp_str * (0.35 + 0.65 * in_sun)
                col += spec[:, None] * sun_col[None, :]

            fog = np.minimum(0.72, np.maximum(0.0, (z_sel - 14.0) * (1.0 / 30.0)))[:, None]
            col = col * (1.0 - fog) + sky_hor[None, :] * fog

        np.minimum(col, 1.0, out=col)
        zflat[lin_idx] = z_sel
        cflat[lin_idx] = col

    return cbuf, zbuf, cr, cu, cf, focal


# ==============================================================================
# 7. CINEMATIC POST-FX (BLOOM, DOF BLUR, FILM GRAIN, VIGNETTE, FERN HUD)
# ==============================================================================
def project_point(pt, cam_pos, cr, cu, cf, focal, W, H):
    d = np.array(pt, np.float32) - cam_pos
    zc = float(d @ cf)
    if zc < 0.25:
        return None
    return int(W * 0.5 + (float(d @ cr) / zc) * focal), int(H * 0.5 - (float(d @ cu) / zc) * focal), zc


def draw_outlined_text(img, text, pos, scale, color, thickness=2, outline=4, align="center"):
    font = cv2.FONT_HERSHEY_DUPLEX
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    if align == "center":
        x, y = int(pos[0]) - tw // 2, int(pos[1]) + th // 2
    elif align == "right":
        x, y = int(pos[0]) - tw, int(pos[1]) + th // 2
    else:
        x, y = int(pos[0]), int(pos[1]) + th // 2
    cv2.putText(img, text, (x, y), font, scale, (10, 10, 14), thickness + outline, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def apply_post_fx(cbuf, zbuf, state, t, frame_idx, cr, cu, cf, focal, W, H, vignette, grain_bank):
    img_f = cbuf

    half_b = cv2.GaussianBlur(cv2.resize(img_f, (W // 2, H // 2), interpolation=cv2.INTER_AREA), (0, 0), 1.4)
    blurred = cv2.resize(half_b, (W, H), interpolation=cv2.INTER_LINEAR)
    coc = np.clip((np.abs(zbuf - state["dof_focus"]) - state["dof_range"] * 0.45) / state["dof_range"], 0.0, 0.72)
    coc[zbuf > 1e8] = 0.45
    img_f = img_f * (1.0 - coc[:, :, None]) + blurred * coc[:, :, None]

    small = cv2.resize(img_f, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    np.subtract(small, 0.65, out=small)
    np.maximum(small, 0.0, out=small)
    small *= 1.85
    bloom = cv2.GaussianBlur(small, (0, 0), 7.5)
    img_f += cv2.resize(bloom, (W, H), interpolation=cv2.INTER_LINEAR) * 0.55

    img_f *= vignette
    np.clip(img_f, 0.0, 1.0, out=img_f)
    img_f = img_f * img_f * (3.0 - 2.0 * img_f) * 0.25 + img_f * 0.75

    img_f += grain_bank[frame_idx % len(grain_bank)]
    np.clip(img_f, 0.0, 1.0, out=img_f)

    img = (img_f * 255.0).astype(np.uint8)
    HUD = state["HUD"]
    sc_h = H / 720.0

    bh = int(H * 0.088)
    img[:bh, :] = 10
    img[H - bh:, :] = 10

    draw_outlined_text(img, HUD["act_tag"], (int(36 * sc_h), int(bh * 0.5)), 0.55 * sc_h, (215, 220, 228), 1, 2, align="left")
    rec_col = (60, 70, 235) if (int(t * 2) % 2 == 0) else (120, 125, 165)
    cv2.circle(img, (W - int(260 * sc_h), int(bh * 0.5)), max(4, int(5 * sc_h)), rec_col, -1, cv2.LINE_AA)
    draw_outlined_text(img, HUD["telemetry"], (W - int(36 * sc_h), int(bh * 0.5)), 0.52 * sc_h, (185, 195, 210), 1, 2, align="right")

    for pt3, label, col in HUD["callouts"]:
        pr = project_point(pt3, state["cam_pos"], cr, cu, cf, focal, W, H)
        if pr and int(W * 0.08) < pr[0] < int(W * 0.92) and bh + 20 < pr[1] < H - bh - 20:
            px, py = pr[0], pr[1]
            lx = px + int(56 * sc_h) if px < W * 0.6 else px - int(56 * sc_h)
            ly = max(bh + int(42 * sc_h), py - int(62 * sc_h))
            cv2.circle(img, (px, py), max(4, int(5 * sc_h)), col, -1, cv2.LINE_AA)
            cv2.circle(img, (px, py), max(9, int(11 * sc_h)), col, max(1, int(2 * sc_h)), cv2.LINE_AA)
            cv2.line(img, (px, py), (lx, ly), col, max(1, int(2 * sc_h)), cv2.LINE_AA)
            ex = lx + int(185 * sc_h) if px < W * 0.6 else lx - int(185 * sc_h)
            cv2.line(img, (lx, ly), (ex, ly), col, max(1, int(2 * sc_h)), cv2.LINE_AA)
            draw_outlined_text(img, label, ((lx + ex) // 2, ly - int(14 * sc_h)), 0.48 * sc_h, (245, 245, 250), 1, 3)

    if HUD["route_prog"] >= 0.0:
        rp = HUD["route_prog"]
        x0, y0 = int(W * 0.06), H - bh - int(44 * sc_h)
        x1 = int(W * 0.28)
        cv2.line(img, (x0, y0), (x1, y0), (90, 95, 110), max(2, int(3 * sc_h)), cv2.LINE_AA)
        xm = int(lerp(x0, x1, rp))
        cv2.line(img, (x0, y0), (xm, y0), (70, 80, 240), max(2, int(4 * sc_h)), cv2.LINE_AA)
        cv2.circle(img, (xm, y0), max(5, int(6 * sc_h)), (240, 245, 255), -1, cv2.LINE_AA)
        draw_outlined_text(img, "ROUTE VECTOR LOCKED", ((x0 + x1) // 2, y0 - int(18 * sc_h)), 0.44 * sc_h, (220, 225, 235), 1, 2)

    ta = HUD["title_alpha"]
    if ta > 0.02:
        ov = img.copy()
        draw_outlined_text(ov, HUD["title"], (W // 2, int(H * 0.44)), 1.65 * sc_h, (245, 247, 250), 3, 6)
        draw_outlined_text(ov, HUD["subtitle"], (W // 2, int(H * 0.53)), 0.72 * sc_h, (85, 110, 240), 2, 4)
        cv2.addWeighted(ov, ta, img, 1.0 - ta, 0.0, img)

    ec = HUD["end_card"]
    if ec > 0.01:
        img = (img.astype(np.float32) * (1.0 - ec * 0.72)).astype(np.uint8)
        draw_outlined_text(img, "TRANSIT COMPLETE", (W // 2, int(H * 0.45)), 1.45 * sc_h, (240, 242, 246), 3, 6)
        draw_outlined_text(img, "CASE FILE // 03:25 AM  |  WHITE HOUSE ARCHIVE", (W // 2, int(H * 0.54)), 0.65 * sc_h, (90, 115, 240), 2, 4)

    if t < 1.2:
        img = (img.astype(np.float32) * smoothstep(0.0, 1.2, t)).astype(np.uint8)
    elif t > 148.5:
        img = (img.astype(np.float32) * (1.0 - smoothstep(148.5, 150.0, t))).astype(np.uint8)

    return img


# ==============================================================================
# 8. PROCEDURAL FERN DARK-AMBIENT SOUNDTRACK & FOLEY SFX
# ==============================================================================
def synthesize_audio(wav_path, duration=150.0, sr=22050):
    N = int(duration * sr)
    buf = np.zeros(N, dtype=np.float32)
    tt_all = np.arange(N, dtype=np.float32) / sr

    bass_freqs = np.full(N, 55.0, dtype=np.float32)
    bass_freqs[(tt_all >= 24.0) & (tt_all < 56.0)] = 48.999
    bass_freqs[(tt_all >= 56.0) & (tt_all < 82.0)] = 65.406
    bass_freqs[(tt_all >= 82.0) & (tt_all < 114.0)] = 55.0
    bass_freqs[(tt_all >= 114.0) & (tt_all < 138.0)] = 43.654
    bass_freqs[(tt_all >= 138.0)] = 55.0
    kernel = np.ones(int(sr * 0.8), dtype=np.float32) / int(sr * 0.8)
    bass_freqs = np.convolve(bass_freqs, kernel, mode="same")
    ph = 2.0 * math.pi * np.cumsum(bass_freqs) / sr
    buf += (np.sin(ph) * 0.22 + np.sin(ph * 2.0) * 0.08 + np.sin(ph * 1.498) * 0.05) * (0.85 + 0.15 * np.sin(2.0 * math.pi * 0.22 * tt_all))

    rng = np.random.default_rng(404)
    noise = rng.uniform(-1.0, 1.0, N).astype(np.float32)
    low_noise = np.convolve(noise, np.ones(64, dtype=np.float32) / 64.0, mode="same")
    bed_amp = np.full(N, 0.08, dtype=np.float32)
    bed_amp[(tt_all >= 56.0) & (tt_all < 82.0)] = 0.16
    bed_amp[(tt_all >= 124.0)] = 0.04
    buf += low_noise * bed_amp

    def pulse_note(s, d, f, amp=0.10):
        i0, i1 = max(0, int(s * sr)), min(N, int((s + d) * sr))
        if i1 <= i0:
            return
        tt = np.arange(i1 - i0, dtype=np.float32) / sr
        env = np.minimum(1.0, tt / 0.015) * np.exp(-tt * (3.2 / max(0.1, d)))
        buf[i0:i1] += (np.sin(2.0 * math.pi * f * tt) * 0.75 + np.sin(4.0 * math.pi * f * tt) * 0.25) * env * amp

    def thud(s, amp=0.16, freq=95.0):
        i0, i1 = max(0, int(s * sr)), min(N, int((s + 0.18) * sr))
        if i1 <= i0:
            return
        tt = np.arange(i1 - i0, dtype=np.float32) / sr
        buf[i0:i1] += np.sin(2.0 * math.pi * np.cumsum(freq * np.exp(-tt * 22.0) + 32.0) / sr) * np.exp(-tt * 18.0) * amp

    arp = [220.0, 261.63, 329.63, 293.66, 220.0, 261.63, 392.00, 329.63]
    tc, idx = 0.5, 0
    while tc < duration - 1.5:
        if idx % 2 == 0:
            thud(tc, amp=0.14 if (24 <= tc < 124) else 0.10)
        pulse_note(tc, 0.48, arp[idx % len(arp)], amp=0.075 if (tc < 138) else 0.045)
        if idx % 4 == 0 and tc > 10.0:
            pulse_note(tc, 1.2, arp[idx % len(arp)] * 2.0, amp=0.04)
        tc += 0.50
        idx += 1

    for ts in [24.0, 56.0, 82.0, 114.0, 124.0, 138.0]:
        thud(ts, amp=0.28, freq=115.0)
        pulse_note(ts, 1.8, 440.0, amp=0.08)
    for ts in [31.5, 92.0, 104.0]:
        thud(ts, amp=0.20, freq=140.0)

    pcm = (np.clip(np.tanh(buf * 1.15) * 0.86, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


# ==============================================================================
# 9. MULTIPROCESSING RENDER DRIVER
# ==============================================================================
_G = {}


def _init_worker(w, h, fps):
    yv = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xv = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    vignette = (1.0 - 0.34 * (xv * xv * 0.65 + yv * yv))[:, :, None].astype(np.float32)
    rng_s = np.random.default_rng(77)
    star_yx = (rng_s.integers(0, int(h * 0.58), 160), rng_s.integers(0, w, 160))
    rng_g = np.random.default_rng(19)
    grain_bank = [
        cv2.resize(
            rng_g.uniform(-0.014, 0.014, (h // 2, w // 2, 1)).astype(np.float32),
            (w, h),
            interpolation=cv2.INTER_NEAREST,
        )[:, :, None]
        for _ in range(16)
    ]
    _G.update({
        "W": w, "H": h, "fps": fps,
        "xs_all": np.arange(w, dtype=np.float32)[None, :],
        "ys_all": np.arange(h, dtype=np.float32)[:, None],
        "yg": np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None],
        "vignette": vignette, "star_yx": star_yx, "grain_bank": grain_bank,
    })


def render_single_frame(frame_idx):
    W, H, fps = _G["W"], _G["H"], _G["fps"]
    t = frame_idx / float(fps)
    state = get_scene_state(t)

    lr, lu, lf = compute_light_basis(state["sun_dir"])
    sm = np.full((288, 288), 1e9, np.float32)
    rasterize_shadow(
        sm, state["verts"], state["fnorms"], state["cast_sh"],
        state["sun_dir"], state["shadow_center"], state["shadow_radius"], lr, lu, lf
    )

    cbuf, zbuf, cr, cu, cf, focal = render_3d_pass(
        state, sm, lr, lu, lf, W, H, _G["xs_all"], _G["ys_all"], _G["yg"], _G["star_yx"]
    )
    return apply_post_fx(cbuf, zbuf, state, t, frame_idx, cr, cu, cf, focal, W, H, _G["vignette"], _G["grain_bank"])


def main():
    p = argparse.ArgumentParser(description="Render 2.5m Fern-Style 3D Mannequin Documentary")
    p.add_argument("--out", default="fern_documentary.mp4")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--duration", type=float, default=150.0)
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--no-audio", action="store_true")
    p.add_argument("--keyframes", action="store_true", help="Render PNG inspection stills across all 6 acts")
    args = p.parse_args()

    W, H, fps, dur = args.width, args.height, args.fps, args.duration

    if args.keyframes:
        os.makedirs("previews", exist_ok=True)
        _init_worker(W, H, fps)
        times = [2.5, 8.0, 12.5, 19.5, 28.5, 36.5, 45.5, 52.0, 62.5, 75.5, 88.5, 99.5, 108.5, 118.5, 130.5, 144.5]
        for tk in times:
            t0 = time.perf_counter()
            fr = render_single_frame(int(round(tk * fps)))
            fn = f"previews/kf_{tk:05.1f}s.png"
            cv2.imwrite(fn, fr)
            print(f"  Saved {fn} ({time.perf_counter() - t0:.2f}s, mean_luma={fr.mean():.1f})")
        return

    f0 = int(round(args.start * fps))
    nf = int(round(dur * fps))
    workers = args.workers if args.workers > 0 else max(1, min(6, os.cpu_count() or 1))
    ffmpeg = shutil.which("ffmpeg")
    has_audio = bool(ffmpeg) and (not args.no_audio)
    tmp_v = args.out + ".silent.mp4" if ffmpeg else args.out
    tmp_w = args.out + ".audio.wav"

    print(f"=== TRANSIT PROTOCOL ({W}x{H} @ {fps}fps, {dur:.1f}s / {nf} frames, workers={workers}) ===")
    t0 = time.perf_counter()
    if has_audio:
        synthesize_audio(tmp_w, duration=args.start + dur)

    if ffmpeg:
        cmd_enc = [
            ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W}x{H}", "-pix_fmt", "bgr24", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-threads", "2", "-pix_fmt", "yuv420p"
        ]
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
            if (idx + 1) % (fps * 10) == 0 or idx + 1 == nf:
                print(f"  Rendered {idx + 1}/{nf} ({(idx + 1) / nf * 100:.0f}%) in {time.perf_counter() - t0:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(W, H, fps)) as ex:
            for idx, frame in enumerate(ex.map(render_single_frame, range(f0, f0 + nf), chunksize=4)):
                write_fn(frame)
                if (idx + 1) % (fps * 10) == 0 or idx + 1 == nf:
                    print(f"  Rendered {idx + 1}/{nf} ({(idx + 1) / nf * 100:.0f}%) in {time.perf_counter() - t0:.1f}s", flush=True)

    if ffmpeg:
        enc_proc.stdin.flush()
        enc_proc.stdin.close()
        err = enc_proc.stderr.read()
        enc_proc.wait()
        if enc_proc.returncode != 0:
            raise RuntimeError(f"FFmpeg encode failed:\n{err.decode(errors='ignore')}")
        if has_audio:
            cmd_mux = [
                ffmpeg, "-y", "-i", tmp_v, "-ss", f"{args.start:.3f}", "-i", tmp_w,
                "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", args.out
            ]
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
