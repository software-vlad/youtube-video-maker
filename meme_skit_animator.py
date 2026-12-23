#!/usr/bin/env python3
"""
================================================================================
  MEME STUDIOS: "WHAT COLOR IS YOUR PEPE?" — 3-Minute Animated Cartoon Skit
================================================================================
  Pure OpenCV (cv2) + NumPy procedural 2D vector rigging & animation engine.
  Characters: Pepe the Frog, Top G (Andrew Tate meme), Wojak, Gigachad.
  Props & Sets: Bugatti Chirons, 2003 Corolla, Living Room, Neon Street,
                5 AM Gym, Wall Street Crypto Exchange, Showroom, Highway.

  Usage:
    pip install opencv-python numpy
    python meme_skit_animator.py                  # Renders 3-min MP4 (1280x720 @ 24fps)
    python meme_skit_animator.py --1080p          # Renders crisp 1920x1080 MP4
    python meme_skit_animator.py --fast           # Renders fast preview (960x540 @ 20fps)
    python meme_skit_animator.py --storyboard-only # Saves 16-frame PNG storyboards (no MP4)
================================================================================
"""

import os
import sys
import math
import time
import wave
import shutil
import argparse
import subprocess
from dataclasses import dataclass
import numpy as np
import cv2


# ==============================================================================
# 1. MATH, EASING & FAST VECTOR GEOMETRY HELPERS
# ==============================================================================

def clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)

def lerp(a, b, t):
    return a + (b - a) * t

def smoothstep(t):
    t = clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

def ease_out_back(t, s=1.70158):
    t = clamp(t, 0.0, 1.0) - 1.0
    return t * t * ((s + 1.0) * t + s) + 1.0

def ease_out_cubic(t):
    t = clamp(t, 0.0, 1.0) - 1.0
    return 1.0 + t * t * t

def seg_t(t, t0, t1):
    if t1 <= t0:
        return 1.0 if t >= t1 else 0.0
    return clamp((t - t0) / (t1 - t0), 0.0, 1.0)

def quad_bezier(p0, p1, p2, steps=10):
    t = np.linspace(0.0, 1.0, steps)[:, None]
    u = 1.0 - t
    return (u * u) * np.array(p0, dtype=np.float32) + 2.0 * u * t * np.array(p1, dtype=np.float32) + (t * t) * np.array(p2, dtype=np.float32)

def catmull_rom_chain(points, steps_per_seg=6, closed=False):
    pts = [np.array(p, dtype=np.float32) for p in points]
    if closed:
        pts = [pts[-1]] + pts + [pts[0], pts[1]]
    else:
        pts = [pts[0] + (pts[0] - pts[1])] + pts + [pts[-1] + (pts[-1] - pts[-2])]
    out = []
    t = np.linspace(0.0, 1.0, steps_per_seg, endpoint=False)[:, None]
    t2 = t * t
    t3 = t2 * t
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        seg = 0.5 * ((2.0 * p1) + (-p0 + p2) * t + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
        out.append(seg)
    if not closed:
        out.append(pts[-2][None, :])
    return np.vstack(out)

def to_i32(pts):
    return np.round(pts).astype(np.int32).reshape(-1, 1, 2)

def draw_poly_aa(img, pts, fill_color=None, line_color=None, thickness=2, closed=True):
    ipts = to_i32(pts)
    if fill_color is not None:
        cv2.fillPoly(img, [ipts], fill_color, lineType=cv2.LINE_AA)
    if line_color is not None and thickness > 0:
        cv2.polylines(img, [ipts], closed, line_color, max(1, int(round(thickness))), lineType=cv2.LINE_AA)

def xform_pts(pts, cx, cy, scale=1.0, angle_deg=0.0, sx=1.0, sy=1.0, flip_x=1.0):
    p = np.array(pts, dtype=np.float32).copy()
    p[:, 0] *= sx * flip_x * scale
    p[:, 1] *= sy * scale
    if angle_deg != 0.0:
        rad = math.radians(angle_deg)
        c, s = math.cos(rad), math.sin(rad)
        rx = p[:, 0] * c - p[:, 1] * s
        ry = p[:, 0] * s + p[:, 1] * c
        p[:, 0], p[:, 1] = rx, ry
    p[:, 0] += cx
    p[:, 1] += cy
    return p

def draw_capsule(img, p0, p1, r0, r1, fill_color, line_color=(20, 20, 20), thickness=2):
    p0 = np.array(p0, dtype=np.float32)
    p1 = np.array(p1, dtype=np.float32)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    if L < 1e-3:
        cv2.circle(img, tuple(np.round(p0).astype(int)), int(round(max(1, r0))), fill_color, -1, cv2.LINE_AA)
        if thickness > 0 and line_color is not None:
            cv2.circle(img, tuple(np.round(p0).astype(int)), int(round(max(1, r0))), line_color, int(max(1, round(thickness))), cv2.LINE_AA)
        return
    u = d / L
    ang0 = math.atan2(u[1], u[0])
    a_start = np.linspace(ang0 + math.pi / 2, ang0 + 3 * math.pi / 2, 7)
    cap0 = p0 + np.stack([np.cos(a_start), np.sin(a_start)], axis=1) * r0
    a_end = np.linspace(ang0 - math.pi / 2, ang0 + math.pi / 2, 7)
    cap1 = p1 + np.stack([np.cos(a_end), np.sin(a_end)], axis=1) * r1
    draw_poly_aa(img, np.vstack([cap0, cap1]), fill_color, line_color, thickness, closed=True)

def blend_roi_ellipse(img, cx, cy, rx, ry, color, alpha=0.25):
    """Fast local ROI alpha-blended ellipse (avoids copying full 1280x720 frame!)."""
    h, w = img.shape[:2]
    x0, y0 = max(0, int(cx - rx - 2)), max(0, int(cy - ry - 2))
    x1, y1 = min(w, int(cx + rx + 3)), min(h, int(cy + ry + 3))
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    ov = roi.copy()
    cv2.ellipse(ov, (int(cx - x0), int(cy - y0)), (max(1, int(rx)), max(1, int(ry))), 0, 0, 360, color, -1, cv2.LINE_AA)
    cv2.addWeighted(ov, alpha, roi, 1.0 - alpha, 0, roi)

def blend_roi_poly(img, pts, color, alpha=0.22):
    """Fast local ROI alpha-blended polygon."""
    h, w = img.shape[:2]
    xs = pts[:, 0]
    ys = pts[:, 1]
    x0, y0 = max(0, int(np.min(xs)) - 2), max(0, int(np.min(ys)) - 2)
    x1, y1 = min(w, int(np.max(xs)) + 3), min(h, int(np.max(ys)) + 3)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    ov = roi.copy()
    local_pts = pts - np.array([[x0, y0]], dtype=np.float32)
    cv2.fillPoly(ov, [to_i32(local_pts)], color, lineType=cv2.LINE_AA)
    cv2.addWeighted(ov, alpha, roi, 1.0 - alpha, 0, roi)


# ==============================================================================
# 2. CHARACTER RIGGING & PROCEDURAL ANIMATION CONTROLLERS
# ==============================================================================

@dataclass
class CharPose:
    x: float = 0.0
    y: float = 0.0
    scale: float = 1.0
    facing: int = 1
    squash_x: float = 1.0
    stretch_y: float = 1.0
    torso_lean: float = 0.0
    hip_bob: float = 0.0
    head_tilt: float = 0.0
    head_turn: float = 0.0
    l_shoulder: float = 22.0
    l_elbow: float = 15.0
    r_shoulder: float = -22.0
    r_elbow: float = -15.0
    l_hip: float = 5.0
    l_knee: float = 0.0
    r_hip: float = -5.0
    r_knee: float = 0.0
    l_hand_pose: str = "open"
    r_hand_pose: str = "open"
    expr: str = "neutral"
    blink: float = 0.0
    eyelid_top: float = 0.35
    brow_ang: float = 0.0
    brow_lift: float = 0.0
    gaze_x: float = 0.0
    gaze_y: float = 0.0
    mouth_open: float = 0.0
    mouth_wide: float = 0.0
    mouth_shape: str = "auto"
    sweat: float = 0.0
    tears: float = 0.0
    veins: float = 0.0
    glasses_drop: float = 0.0
    prop_r: str = ""
    prop_l: str = ""
    cigar_in_mouth: bool = False
    smoke_phase: float = 0.0
    aura: float = 0.0
    outfit: str = "default"
    body_visible: bool = True
    legs_visible: bool = True

def auto_blink(t, seed=0.0):
    period = 3.4
    p = (t + seed * 1.37) % period
    if p < 0.14:
        return math.sin((p / 0.14) * math.pi)
    return 0.0

def auto_lip_sync(t, active=True, energy=1.0, speed=11.0):
    if not active:
        return 0.0, "auto"
    v = abs(math.sin(t * speed) * 0.65 + math.sin(t * speed * 1.73 + 0.8) * 0.35)
    v = clamp(v * energy, 0.0, 1.0)
    if v < 0.14:
        return 0.0, "auto"
    shape = "open_o" if math.sin(t * 5.3) > 0.55 else "auto"
    return v, shape

def apply_walk_cycle(pose: CharPose, t, speed=7.5, amp=1.0, swing_arms=True):
    ph = t * speed
    s1 = math.sin(ph)
    c2 = abs(math.cos(ph))
    pose.hip_bob += -c2 * 9.0 * amp
    pose.l_hip = s1 * 28.0 * amp
    pose.r_hip = -s1 * 28.0 * amp
    pose.l_knee = max(0.0, -math.cos(ph) * 28.0 * amp)
    pose.r_knee = max(0.0, math.cos(ph) * 28.0 * amp)
    pose.torso_lean += 4.0 * amp
    if swing_arms:
        pose.l_shoulder = 14.0 - s1 * 24.0 * amp
        pose.r_shoulder = -14.0 + s1 * 24.0 * amp
        pose.l_elbow = 24.0
        pose.r_elbow = -24.0

def draw_hand(img, pos, ang_deg, scale, skin_col, line_col, hand_pose="open", prop="", smoke_phase=0.0, side=1):
    lw = max(1.5, 2.0 * scale)
    r = 9.5 * scale
    p = np.array(pos, dtype=np.float32)
    rad = math.radians(ang_deg)
    fwd = np.array([math.cos(rad), math.sin(rad)])
    perp = np.array([-fwd[1], fwd[0]]) * side

    if hand_pose == "point":
        cv2.circle(img, tuple(np.round(p).astype(int)), int(round(r * 0.92)), skin_col, -1, cv2.LINE_AA)
        cv2.circle(img, tuple(np.round(p).astype(int)), int(round(r * 0.92)), line_col, int(max(1, round(lw))), cv2.LINE_AA)
        tip = p + fwd * (21 * scale)
        draw_capsule(img, p + fwd * (3 * scale), tip, 3.6 * scale, 2.5 * scale, skin_col, line_col, lw)
        draw_capsule(img, p - perp * (4 * scale), p + fwd * (7 * scale) - perp * (8 * scale), 3.0 * scale, 2.4 * scale, skin_col, line_col, lw * 0.85)
    elif hand_pose == "fist":
        cv2.circle(img, tuple(np.round(p).astype(int)), int(round(r * 1.05)), skin_col, -1, cv2.LINE_AA)
        cv2.circle(img, tuple(np.round(p).astype(int)), int(round(r * 1.05)), line_col, int(max(1, round(lw))), cv2.LINE_AA)
        for k in (-0.35, 0.0, 0.35):
            kp = p + perp * (k * r * 1.1) + fwd * (r * 0.35)
            cv2.circle(img, tuple(np.round(kp).astype(int)), int(max(1, round(1.8 * scale))), line_col, 1, cv2.LINE_AA)
    elif hand_pose == "thumbs_up":
        cv2.circle(img, tuple(np.round(p).astype(int)), int(round(r * 0.95)), skin_col, -1, cv2.LINE_AA)
        cv2.circle(img, tuple(np.round(p).astype(int)), int(round(r * 0.95)), line_col, int(max(1, round(lw))), cv2.LINE_AA)
        for k in (-0.4, 0.0, 0.4):
            fp = p + fwd * (5 * scale) + np.array([0, k * 7 * scale])
            cv2.circle(img, tuple(np.round(fp).astype(int)), int(max(2, round(3 * scale))), line_col, 1, cv2.LINE_AA)
        thumb_tip = p + np.array([-2 * scale * side, -17 * scale])
        draw_capsule(img, p + np.array([0, -4 * scale]), thumb_tip, 4.0 * scale, 3.0 * scale, skin_col, line_col, lw)
    else:
        cv2.circle(img, tuple(np.round(p).astype(int)), int(round(r * 0.88)), skin_col, -1, cv2.LINE_AA)
        cv2.circle(img, tuple(np.round(p).astype(int)), int(round(r * 0.88)), line_col, int(max(1, round(lw))), cv2.LINE_AA)
        t_tip = p + fwd * (4 * scale) - perp * (11 * scale)
        draw_capsule(img, p - perp * (3 * scale), t_tip, 3.0 * scale, 2.3 * scale, skin_col, line_col, max(1, lw * 0.85))
        for k in (-0.3, 0.25, 0.75):
            base = p + fwd * (4 * scale) + perp * (k * 6.5 * scale)
            tip = base + fwd * (9.5 * scale) + perp * (k * 2.5 * scale)
            draw_capsule(img, base, tip, 2.6 * scale, 2.0 * scale, skin_col, line_col, max(1, lw * 0.8))

    if prop == "cigar":
        c0 = p + fwd * (4 * scale)
        c1 = c0 + fwd * (26 * scale) + np.array([0, -11 * scale])
        draw_capsule(img, c0, c1, 3.2 * scale, 3.0 * scale, (45, 72, 118), (20, 25, 35), max(1, lw * 0.8))
        cv2.circle(img, tuple(np.round(c1).astype(int)), int(max(2, round(3.3 * scale))), (40, 120, 255), -1, cv2.LINE_AA)
        cv2.circle(img, tuple(np.round(c1).astype(int)), int(max(1, round(1.8 * scale))), (90, 215, 255), -1, cv2.LINE_AA)
        for s_idx in range(3):
            t_off = (smoke_phase + s_idx * 0.33) % 1.0
            sx0 = c1[0] + math.sin(t_off * 6.0 + s_idx) * 6 * scale
            sy0 = c1[1] - t_off * 48 * scale
            alpha_gray = int(205 - t_off * 85)
            pts_s = [[sx0 + math.sin((k / 7.0) * 5 + smoke_phase * 4 + s_idx) * 7 * scale, sy0 - (k / 7.0) * 22 * scale] for k in range(8)]
            draw_poly_aa(img, np.array(pts_s), None, (alpha_gray, alpha_gray, alpha_gray), max(1, 2.0 * scale * (1 - t_off * 0.5)), closed=False)
    elif prop == "water":
        b0 = p + np.array([0, -16 * scale])
        b1 = p + np.array([0, 14 * scale])
        draw_capsule(img, b0, b1, 9 * scale, 9 * scale, (238, 218, 175), (40, 80, 120), max(1, lw * 0.8))
        draw_capsule(img, b0 + np.array([0, -8 * scale]), b0, 4 * scale, 6 * scale, (240, 225, 200), (40, 80, 120), max(1, lw * 0.8))
        cv2.rectangle(img, (int(p[0] - 8 * scale), int(p[1] - 6 * scale)), (int(p[0] + 8 * scale), int(p[1] + 6 * scale)), (60, 160, 230), -1)
    elif prop == "key":
        k0 = p + fwd * (8 * scale)
        draw_capsule(img, k0, k0 + fwd * (16 * scale), 6 * scale, 4.5 * scale, (35, 35, 42), (180, 180, 195), max(1, lw * 0.8))
        cv2.circle(img, tuple(np.round(k0 + fwd * (7 * scale)).astype(int)), int(max(2, round(2.5 * scale))), (40, 60, 220), -1, cv2.LINE_AA)
    elif prop == "coffee":
        mx, my = int(p[0]), int(p[1] - 4 * scale)
        w, h = int(11 * scale), int(13 * scale)
        cv2.ellipse(img, (mx + w, my), (int(6 * scale), int(7 * scale)), 0, -90, 90, (240, 240, 245), max(2, int(3 * scale)), cv2.LINE_AA)
        cv2.rectangle(img, (mx - w, my - h), (mx + w, my + h), (240, 242, 245), -1)
        cv2.rectangle(img, (mx - w, my - h), (mx + w, my + h), (40, 40, 45), max(1, int(lw)))
        # Hot steam squiggle
        st = [[mx - 4 * scale + math.sin(smoke_phase * 6 + k) * 3 * scale, my - h - 4 * scale - k * 5 * scale] for k in range(5)]
        draw_poly_aa(img, np.array(st), None, (225, 230, 235), max(1, 1.8 * scale), False)

def draw_body_rig(img, pose: CharPose, palette: dict):
    s = pose.scale
    sx, sy = pose.squash_x, pose.stretch_y
    f = float(pose.facing)
    gx, gy = pose.x, pose.y
    lw = max(1.5, 2.5 * s)
    line_col = palette["line"]

    if pose.body_visible and pose.legs_visible:
        blend_roi_ellipse(img, gx, gy, 50 * s * sx, 11 * s, (22, 24, 30), alpha=0.25)

    hip_y = gy - (96 * s * sy) + pose.hip_bob * s
    hip_c = np.array([gx, hip_y], dtype=np.float32)

    thigh_L, shin_L = 46 * s * sy, 46 * s * sy
    leg_col = palette.get("pants", (55, 58, 68))
    shoe_col = palette.get("shoes", (28, 28, 34))

    if pose.body_visible and pose.legs_visible:
        for side, hip_ang, knee_ang in [(-1, pose.l_hip, pose.l_knee), (1, pose.r_hip, pose.r_knee)]:
            hx = hip_c[0] + side * 16 * s * sx * f
            h_pt = np.array([hx, hip_c[1]], dtype=np.float32)
            a1 = math.radians(90 + hip_ang * f)
            k_pt = h_pt + np.array([math.cos(a1), math.sin(a1)]) * thigh_L
            a2 = math.radians(90 + (hip_ang + knee_ang) * f)
            f_pt = k_pt + np.array([math.cos(a2), math.sin(a2)]) * shin_L
            draw_capsule(img, h_pt, k_pt, 10.5 * s * sx, 8.5 * s * sx, leg_col, line_col, lw)
            draw_capsule(img, k_pt, f_pt, 8.5 * s * sx, 6.8 * s * sx, leg_col, line_col, lw)
            toe = f_pt + np.array([15 * s * f, 2 * s])
            draw_capsule(img, f_pt, toe, 7.2 * s, 5.5 * s, shoe_col, line_col, lw)

    torso_h = 92 * s * sy
    t_rad = math.radians(-90 + pose.torso_lean * f)
    shoulder_c = hip_c + np.array([math.cos(t_rad), math.sin(t_rad)]) * torso_h

    arm_col = palette.get("sleeve", palette["shirt"])
    skin_col = palette["skin"]
    sh_w_half = palette.get("shoulder_half", 36) * s * sx
    hip_w_half = palette.get("hip_half", 27) * s * sx

    def draw_arm(side, sh_deg, el_deg, hand_pose, prop):
        if not pose.body_visible:
            return
        sh_pt = shoulder_c + np.array([side * sh_w_half * f * 0.9, 8 * s])
        u_deg = 90 + sh_deg * f + pose.torso_lean * f
        el_pt = sh_pt + np.array([math.cos(math.radians(u_deg)), math.sin(math.radians(u_deg))]) * (42 * s)
        f_deg = u_deg + el_deg * f
        wr_pt = el_pt + np.array([math.cos(math.radians(f_deg)), math.sin(math.radians(f_deg))]) * (38 * s)
        sleeve_len = palette.get("sleeve_ratio", 0.55)
        arm_r0 = palette.get("arm_r", 10.5) * s
        draw_capsule(img, sh_pt, el_pt, arm_r0, arm_r0 * 0.85, arm_col if sleeve_len > 0.3 else skin_col, line_col, lw)
        if sleeve_len > 0.8:
            draw_capsule(img, el_pt, wr_pt, arm_r0 * 0.82, arm_r0 * 0.65, arm_col, line_col, lw)
        else:
            draw_capsule(img, el_pt, wr_pt, arm_r0 * 0.80, arm_r0 * 0.64, skin_col, line_col, lw)
        draw_hand(img, wr_pt, f_deg, s, skin_col, line_col, hand_pose, prop, pose.smoke_phase, side=int(f))

    draw_arm(-1, pose.l_shoulder, pose.l_elbow, pose.l_hand_pose, pose.prop_l)

    if pose.body_visible:
        torso_pts = np.array([
            [-sh_w_half, 0], [sh_w_half, 0],
            [hip_w_half, torso_h], [-hip_w_half, torso_h]
        ], dtype=np.float32)
        torso_pts_rot = xform_pts(torso_pts, shoulder_c[0], shoulder_c[1], 1.0, pose.torso_lean * f)
        smooth_torso = catmull_rom_chain(torso_pts_rot, steps_per_seg=5, closed=True)
        draw_poly_aa(img, smooth_torso, palette["shirt"], line_col, lw, closed=True)

        shirt_style = palette.get("shirt_style", "collar")
        if shirt_style == "collar":
            v_pts = xform_pts([[-14 * s, 1 * s], [0, 20 * s], [14 * s, 1 * s]], shoulder_c[0], shoulder_c[1], 1.0, pose.torso_lean * f)
            draw_poly_aa(img, v_pts, palette.get("shirt_dark", palette["shirt"]), line_col, lw * 0.8, True)
            fl_l = xform_pts([[-15 * s, 1 * s], [-3 * s, 17 * s], [-19 * s, 19 * s], [-22 * s, 5 * s]], shoulder_c[0], shoulder_c[1], 1.0, pose.torso_lean * f)
            fl_r = xform_pts([[15 * s, 1 * s], [3 * s, 17 * s], [19 * s, 19 * s], [22 * s, 5 * s]], shoulder_c[0], shoulder_c[1], 1.0, pose.torso_lean * f)
            draw_poly_aa(img, fl_l, palette["shirt"], line_col, lw * 0.8, True)
            draw_poly_aa(img, fl_r, palette["shirt"], line_col, lw * 0.8, True)
            b0 = xform_pts([[0, 20 * s], [0, torso_h * 0.88]], shoulder_c[0], shoulder_c[1], 1.0, pose.torso_lean * f)
            draw_poly_aa(img, b0, None, line_col, lw * 0.65, False)
        elif shirt_style == "turtleneck_gold":
            neck_ring = xform_pts([[-17 * s, -6 * s], [17 * s, -6 * s], [19 * s, 9 * s], [-19 * s, 9 * s]], shoulder_c[0], shoulder_c[1], 1.0, pose.torso_lean * f)
            draw_poly_aa(img, neck_ring, (22, 22, 26), line_col, lw * 0.8, True)
            chain = catmull_rom_chain([[-16 * s, 7 * s], [0, 30 * s], [16 * s, 7 * s]], 7, False)
            chain_r = xform_pts(chain, shoulder_c[0], shoulder_c[1], 1.0, pose.torso_lean * f)
            draw_poly_aa(img, chain_r, None, (55, 198, 245), max(2, 3.4 * s), False)
        elif shirt_style == "suit":
            v_pts = xform_pts([[-15 * s, 1 * s], [0, 42 * s], [15 * s, 1 * s]], shoulder_c[0], shoulder_c[1], 1.0, pose.torso_lean * f)
            draw_poly_aa(img, v_pts, (238, 240, 244), line_col, lw * 0.7, True)
            tie = xform_pts([[-4 * s, 4 * s], [4 * s, 4 * s], [6 * s, 48 * s], [0, 58 * s], [-6 * s, 48 * s]], shoulder_c[0], shoulder_c[1], 1.0, pose.torso_lean * f)
            draw_poly_aa(img, tie, palette.get("tie", (45, 45, 175)), line_col, lw * 0.65, True)
            lap_l = xform_pts([[-26 * s, 2 * s], [-4 * s, 42 * s]], shoulder_c[0], shoulder_c[1], 1.0, pose.torso_lean * f)
            lap_r = xform_pts([[26 * s, 2 * s], [4 * s, 42 * s]], shoulder_c[0], shoulder_c[1], 1.0, pose.torso_lean * f)
            draw_poly_aa(img, lap_l, None, (55, 58, 64), lw * 0.8, False)
            draw_poly_aa(img, lap_r, None, (55, 58, 64), lw * 0.8, False)

        neck_top = shoulder_c + np.array([math.cos(t_rad), math.sin(t_rad)]) * (22 * s)
        draw_capsule(img, shoulder_c, neck_top, palette.get("neck_r", 14) * s, palette.get("neck_r", 14) * s * 0.9, skin_col, line_col, lw)
    else:
        neck_top = shoulder_c + np.array([math.cos(t_rad), math.sin(t_rad)]) * (22 * s)

    head_c = neck_top + np.array([math.cos(t_rad), math.sin(t_rad)]) * (36 * s)
    return head_c, lambda: draw_arm(1, pose.r_shoulder, pose.r_elbow, pose.r_hand_pose, pose.prop_r)


# ==============================================================================
# 3. THE FOUR ICONIC MEME CHARACTERS
# ==============================================================================

def draw_pepe(img, pose: CharPose):
    palette = {
        "skin": (74, 170, 90), "skin_dark": (48, 120, 60), "skin_hi": (114, 202, 126),
        "lips": (132, 152, 214), "lips_dark": (106, 124, 186),
        "shirt": (182, 102, 42), "shirt_dark": (132, 70, 24),
        "pants": (58, 60, 72), "shoes": (32, 32, 38), "line": (22, 46, 24),
        "shirt_style": "collar", "sleeve_ratio": 0.48, "neck_r": 17, "shoulder_half": 38,
    }
    head_c, draw_front_arm = draw_body_rig(img, pose, palette)
    s, f = pose.scale, float(pose.facing)
    ang = (pose.head_tilt + pose.torso_lean * 0.4) * f
    sx, sy = pose.squash_x, pose.stretch_y
    lw = max(1.5, 2.5 * s)
    line_col = palette["line"]
    px_shift = pose.head_turn * 14 * f

    def T(pts, parallax=1.0):
        p = np.array(pts, dtype=np.float32).copy()
        p[:, 0] += px_shift * parallax
        return xform_pts(p, head_c[0], head_c[1], s, ang, sx, sy, f)

    head_ctrl = [
        [-72, 12], [-64, -22], [-48, -62], [-24, -72], [0, -56], [24, -72],
        [48, -62], [64, -22], [72, 12], [56, 44], [0, 56], [-56, 44]
    ]
    head_poly = catmull_rom_chain(head_ctrl, 6, True)
    draw_poly_aa(img, T(head_poly, 0.2), palette["skin"], None, 0)
    chin_shade = catmull_rom_chain([[-54, 34], [-28, 49], [0, 54], [28, 49], [54, 34], [42, 46], [0, 52], [-42, 46]], 4, True)
    draw_poly_aa(img, T(chin_shade, 0.2), palette["skin_dark"], None, 0)
    for dx in (-25, 25):
        hi_pts = catmull_rom_chain([[dx - 13, -58], [dx, -66], [dx + 13, -58], [dx, -52]], 4, True)
        draw_poly_aa(img, T(hi_pts, 0.5), palette["skin_hi"], None, 0)
    draw_poly_aa(img, T(head_poly, 0.2), None, line_col, lw, True)

    eyelid_top, brow_ang, mouth_wide = pose.eyelid_top, pose.brow_ang, pose.mouth_wide
    if pose.expr == "sad":
        eyelid_top, brow_ang, mouth_wide = max(eyelid_top, 0.44), -0.75, -0.82
    elif pose.expr == "smug":
        eyelid_top, brow_ang, mouth_wide = max(eyelid_top, 0.46), 0.28, 0.78
    elif pose.expr in ("monkas", "shocked"):
        eyelid_top, brow_ang, mouth_wide = 0.04, -0.35, -0.35
    elif pose.expr == "happy":
        eyelid_top, mouth_wide = 0.18, 0.9
    elif pose.expr == "determined":
        eyelid_top, brow_ang, mouth_wide = 0.36, 0.85, 0.2
    eff_lid = max(eyelid_top, pose.blink)

    rx, ry = 20.5, 14.5
    theta = np.linspace(0, 2 * math.pi, 22)
    for idx, (ex, ey) in enumerate([(-25, -34), (25, -34)]):
        oval = np.stack([ex + np.cos(theta) * rx, ey + np.sin(theta) * ry], axis=1)
        draw_poly_aa(img, T(oval, 0.85), (246, 248, 248), None, 0)
        gx, gy = clamp(pose.gaze_x, -1, 1) * 7.0, clamp(pose.gaze_y, -1, 1) * 4.0
        if eff_lid < 0.92:
            iris_r = 8.6 if pose.expr not in ("monkas", "shocked") else 6.8
            pupil_r = 4.6 if pose.expr not in ("monkas", "shocked") else 2.8
            ic = T([[ex + gx, ey + gy]], 0.85)[0]
            cv2.circle(img, tuple(np.round(ic).astype(int)), int(max(2, round(iris_r * s))), (42, 68, 118), -1, cv2.LINE_AA)
            cv2.circle(img, tuple(np.round(ic).astype(int)), int(max(1, round(pupil_r * s))), (18, 20, 22), -1, cv2.LINE_AA)
            hc = T([[ex + gx - 2.3, ey + gy - 2.3]], 0.85)[0]
            cv2.circle(img, tuple(np.round(hc).astype(int)), int(max(1, round(2.2 * s))), (255, 255, 255), -1, cv2.LINE_AA)

        if pose.tears > 0.1:
            tear_pool = catmull_rom_chain([[ex - 16, ey + 8], [ex, ey + 14], [ex + 16, ey + 8], [ex, ey + 17]], 4, True)
            draw_poly_aa(img, T(tear_pool, 0.85), (242, 205, 120), None, 0)

        lid_y = ey - ry + eff_lid * (2.0 * ry)
        tilt = brow_ang * 5.5 * (1 if idx == 0 else -1)
        top_arc = np.stack([ex + np.cos(np.linspace(math.pi, 2 * math.pi, 12)) * rx,
                            ey + np.sin(np.linspace(math.pi, 2 * math.pi, 12)) * ry], axis=1)
        lid_poly = np.vstack([top_arc, np.array([[ex + rx, lid_y + tilt], [ex, lid_y + 1.5], [ex - rx, lid_y - tilt]])])
        draw_poly_aa(img, T(lid_poly, 0.85), palette["skin"], None, 0)
        lid_line = quad_bezier([ex - rx - 1, lid_y - tilt], [ex, lid_y + 2], [ex + rx + 1, lid_y + tilt], 9)
        draw_poly_aa(img, T(lid_line, 0.85), None, line_col, lw * 0.85, False)
        draw_poly_aa(img, T(oval, 0.85), None, line_col, lw * 0.85, True)
        bag = quad_bezier([ex - rx * 0.82, ey + ry + 3], [ex, ey + ry + 6.5], [ex + rx * 0.82, ey + ry + 3], 8)
        draw_poly_aa(img, T(bag, 0.85), None, palette["skin_dark"], lw * 0.75, False)

        side_s = 1 if idx == 0 else -1
        br_y = -62 - pose.brow_lift * 5
        b_pts = quad_bezier([ex - 15, br_y - brow_ang * 3.5 * side_s], [ex, br_y - 3.5], [ex + 15, br_y + brow_ang * 3.5 * side_s], 8)
        draw_poly_aa(img, T(b_pts, 0.85), None, line_col, lw * 0.75, False)

    if pose.tears > 0.25:
        for ex in (-28, 28):
            drop = catmull_rom_chain([[ex, -14], [ex + 5, -3], [ex, 4], [ex - 5, -3]], 4, True)
            draw_poly_aa(img, T(drop, 0.9), (246, 212, 130), (190, 145, 75), lw * 0.45, True)

    for nx in (-5.5, 5.5):
        draw_poly_aa(img, T([[nx - 1.5, -10], [nx + 1.5, -8]], 1.0), None, line_col, lw * 0.85, False)

    ly_base = 22.0
    if pose.mouth_open > 0.08:
        mh = 5.0 + pose.mouth_open * 18.0
        mw = 26.0 + (1.0 - pose.mouth_open * 0.3) * 14.0
        if pose.mouth_shape == "open_o" or pose.expr == "pog":
            mw, mh = 19.0, 20.0 * max(0.4, pose.mouth_open)
        outer_lip = catmull_rom_chain([[-mw - 8, ly_base], [0, ly_base - mh * 0.55 - 8], [mw + 8, ly_base], [0, ly_base + mh * 0.85 + 9]], 6, True)
        inner_mouth = catmull_rom_chain([[-mw, ly_base], [0, ly_base - mh * 0.45], [mw, ly_base], [0, ly_base + mh * 0.75]], 6, True)
        draw_poly_aa(img, T(outer_lip, 1.0), palette["lips"], line_col, lw * 0.85, True)
        draw_poly_aa(img, T(inner_mouth, 1.0), (35, 25, 48), line_col, lw * 0.8, True)
        tongue = catmull_rom_chain([[-mw * 0.55, ly_base + mh * 0.45], [0, ly_base + mh * 0.2], [mw * 0.55, ly_base + mh * 0.45], [0, ly_base + mh * 0.72]], 4, True)
        draw_poly_aa(img, T(tongue, 1.0), (95, 100, 210), None, 0)
    else:
        if pose.expr == "smug":
            c_left, y_left, c_right, y_right, mid_y = -40, ly_base + 5, 46, ly_base - 11, ly_base + 2
        else:
            c_left, c_right = -45.0, 45.0
            droop = -mouth_wide * 12.0
            y_left, y_right, mid_y = ly_base + droop, ly_base + droop, ly_base - droop * 0.35
        u_top = quad_bezier([c_left, y_left], [0, mid_y - 9], [c_right, y_right], 10)
        l_bot = quad_bezier([c_right * 0.92, y_right], [0, mid_y + 13], [c_left * 0.92, y_left], 10)
        u_mid = quad_bezier([c_left, y_left], [0, mid_y + 1], [c_right, y_right], 10)
        full_lip = np.vstack([u_top, l_bot])
        draw_poly_aa(img, T(full_lip, 1.0), palette["lips"], None, 0)
        draw_poly_aa(img, T(np.vstack([u_mid, l_bot]), 1.0), palette["lips_dark"], None, 0)
        draw_poly_aa(img, T(full_lip, 1.0), None, line_col, lw * 0.8, True)
        draw_poly_aa(img, T(u_mid, 1.0), None, line_col, lw * 0.95, False)

    if pose.sweat > 0.1 or pose.expr == "monkas":
        sw_pts = np.array([[-52, -40], [-57, -26], [-52, -20], [-47, -26]], dtype=np.float32)
        draw_poly_aa(img, T(catmull_rom_chain(sw_pts, 4, True), 0.7), (245, 212, 120), (170, 110, 45), lw * 0.55, True)
        sw_pts2 = np.array([[54, -22], [58, -10], [54, -5], [50, -10]], dtype=np.float32)
        draw_poly_aa(img, T(catmull_rom_chain(sw_pts2, 4, True), 0.7), (245, 212, 120), (170, 110, 45), lw * 0.55, True)

    draw_front_arm()


def draw_top_g(img, pose: CharPose):
    palette = {
        "skin": (132, 168, 212), "skin_dark": (95, 126, 174), "skin_hi": (178, 208, 240),
        "beard": (34, 36, 42),
        "shirt": (28, 28, 34) if pose.outfit == "default" else (48, 34, 98),
        "pants": (24, 24, 30), "shoes": (18, 18, 22), "line": (22, 22, 26),
        "shirt_style": "turtleneck_gold", "sleeve_ratio": 0.95, "neck_r": 16, "shoulder_half": 40,
    }
    head_c, draw_front_arm = draw_body_rig(img, pose, palette)
    s, f = pose.scale, float(pose.facing)
    ang = (pose.head_tilt + pose.torso_lean * 0.35) * f
    sx, sy = pose.squash_x, pose.stretch_y
    lw = max(1.5, 2.4 * s)
    line_col = palette["line"]
    px_shift = pose.head_turn * 14 * f

    def T(pts, parallax=1.0):
        p = np.array(pts, dtype=np.float32).copy()
        p[:, 0] += px_shift * parallax
        return xform_pts(p, head_c[0], head_c[1], s, ang, sx, sy, f)

    for ex in (-44, 44):
        ear = catmull_rom_chain([[ex, -20], [ex + (7 if ex > 0 else -7), -16], [ex + (6 if ex > 0 else -6), 4], [ex, 7]], 4, True)
        draw_poly_aa(img, T(ear, 0.1), palette["skin_dark"], line_col, lw * 0.75, True)

    head_ctrl = [[0, -84], [30, -75], [44, -44], [45, -12], [40, 22], [20, 50], [0, 56], [-20, 50], [-40, 22], [-45, -12], [-44, -44], [-30, -75]]
    head_poly = catmull_rom_chain(head_ctrl, 5, True)
    draw_poly_aa(img, T(head_poly, 0.2), palette["skin"], None, 0)
    for side in (-1, 1):
        chk = catmull_rom_chain([[side * 42, -8], [side * 36, 18], [side * 22, 24], [side * 30, 0]], 4, True)
        draw_poly_aa(img, T(chk, 0.3), palette["skin_dark"], None, 0)

    gloss = catmull_rom_chain([[-20, -68], [-6, -77], [10, -73], [-4, -60]], 4, True)
    draw_poly_aa(img, T(gloss, 0.4), palette["skin_hi"], None, 0)
    gloss2 = catmull_rom_chain([[-26, -56], [-18, -61], [-12, -55], [-20, -50]], 3, True)
    draw_poly_aa(img, T(gloss2, 0.4), (218, 232, 248), None, 0)

    beard_outer = catmull_rom_chain([
        [-43, -4], [-40, 22], [-21, 51], [0, 57], [21, 51], [40, 22], [43, -4],
        [36, 10], [26, 22], [18, 17], [0, 15], [-18, 17], [-26, 22], [-36, 10]
    ], 4, True)
    draw_poly_aa(img, T(beard_outer, 0.7), palette["beard"], None, 0)
    stache = catmull_rom_chain([[-21, 17], [-6, 12], [0, 14], [6, 12], [21, 17], [15, 22], [0, 20], [-15, 22]], 4, True)
    draw_poly_aa(img, T(stache, 0.9), palette["beard"], None, 0)
    draw_poly_aa(img, T(head_poly, 0.2), None, line_col, lw, True)

    nose = catmull_rom_chain([[-3, -24], [-6, 4], [0, 9], [6, 4], [3, -24]], 4, False)
    draw_poly_aa(img, T(nose, 1.0), palette["skin_dark"], line_col, lw * 0.7, False)

    for side in (-1, 1):
        ex, ey = side * 20, -30
        eye_ov = catmull_rom_chain([[ex - 11, ey], [ex, ey - 5], [ex + 11, ey], [ex, ey + 5]], 4, True)
        draw_poly_aa(img, T(eye_ov, 0.85), (242, 244, 245), line_col, lw * 0.65, True)
        ic = T([[ex + pose.gaze_x * 3, ey + pose.gaze_y * 2]], 0.85)[0]
        cv2.circle(img, tuple(np.round(ic).astype(int)), int(max(2, round(3.8 * s))), (38, 42, 52), -1, cv2.LINE_AA)
        cv2.circle(img, tuple(np.round(ic - np.array([1.2 * s, 1.2 * s])).astype(int)), int(max(1, round(1.2 * s))), (255, 255, 255), -1, cv2.LINE_AA)

    brow_ang = pose.brow_ang if pose.expr != "angry" else 0.9
    for side in (-1, 1):
        bx = side * 20
        by = -45 - pose.brow_lift * 6
        b_pts = np.array([[bx - 13 * side, by + brow_ang * 4], [bx, by - 4], [bx + 13 * side, by - brow_ang * 3]], dtype=np.float32)
        draw_poly_aa(img, T(b_pts, 0.9), None, (28, 30, 35), max(2, 4.2 * s), False)

    ly = 29.0
    m_open = pose.mouth_open if pose.expr != "shout" else max(pose.mouth_open, 0.85)
    if m_open > 0.1:
        mh = 6 + m_open * 15
        mw = 19 + pose.mouth_wide * 4
        mouth_p = catmull_rom_chain([[-mw, ly], [0, ly - mh * 0.42], [mw, ly], [0, ly + mh * 0.82]], 5, True)
        draw_poly_aa(img, T(mouth_p, 0.95), (26, 20, 28), (75, 85, 115), lw * 0.65, True)
        teeth = catmull_rom_chain([[-mw * 0.75, ly - 1], [0, ly - mh * 0.33], [mw * 0.75, ly - 1], [0, ly + 3]], 4, True)
        draw_poly_aa(img, T(teeth, 0.95), (242, 242, 245), None, 0)
        b_teeth = catmull_rom_chain([[-mw * 0.65, ly + mh * 0.55], [0, ly + mh * 0.4], [mw * 0.65, ly + mh * 0.55], [0, ly + mh * 0.72]], 4, True)
        draw_poly_aa(img, T(b_teeth, 0.95), (226, 228, 232), None, 0)
    else:
        sm = 4.5 if pose.expr in ("smug", "neutral") else pose.mouth_wide * 6
        m_line = quad_bezier([-15, ly + 1], [0, ly + 2], [17, ly - sm], 9)
        draw_poly_aa(img, T(m_line, 0.95), None, (85, 98, 130), lw * 1.4, False)
        draw_poly_aa(img, T(m_line, 0.95), None, (18, 18, 20), lw * 0.9, False)

    if pose.cigar_in_mouth:
        c0 = T([[10, ly + 2]], 0.95)[0]
        c1 = T([[48, ly + 12]], 0.95)[0]
        draw_capsule(img, c0, c1, 3.2 * s, 3.0 * s, (45, 72, 118), (20, 25, 35), lw * 0.7)
        cv2.circle(img, tuple(np.round(c1).astype(int)), int(max(2, round(3.3 * s))), (40, 125, 255), -1, cv2.LINE_AA)

    gd = pose.glasses_drop * 22.0
    draw_poly_aa(img, T([[-42, -37 + gd], [42, -37 + gd]], 1.05), None, (165, 150, 95), max(1.5, 2.5 * s), False)
    for side in (-1, 1):
        cx_l = side * 22
        lens = np.array([
            [cx_l - 17, -37 + gd], [cx_l + 17, -37 + gd], [cx_l + 18, -32 + gd], [cx_l + 16, -20 + gd],
            [cx_l + 11, -17 + gd], [cx_l - 11, -17 + gd], [cx_l - 16, -20 + gd], [cx_l - 18, -32 + gd]
        ], dtype=np.float32)
        draw_poly_aa(img, T(lens, 1.05), (18, 18, 22), (165, 150, 95), lw * 0.7, True)
        glare = np.array([[cx_l - 10, -35 + gd], [cx_l - 4, -35 + gd], [cx_l + 5, -19 + gd], [cx_l - 1, -19 + gd]], dtype=np.float32)
        draw_poly_aa(img, T(glare, 1.05), (195, 212, 228), None, 0)
    draw_poly_aa(img, T([[-40, -35 + gd], [-45, -28 + gd]], 1.05), None, (30, 30, 35), max(1.5, 2.3 * s), False)
    draw_poly_aa(img, T([[40, -35 + gd], [45, -28 + gd]], 1.05), None, (30, 30, 35), max(1.5, 2.3 * s), False)

    draw_front_arm()


def draw_wojak(img, pose: CharPose):
    palette = {
        "skin": (235, 238, 242), "skin_dark": (195, 198, 208),
        "shirt": (58, 60, 68), "pants": (42, 44, 52), "shoes": (24, 24, 28),
        "line": (22, 22, 25), "shirt_style": "default", "sleeve_ratio": 0.95, "neck_r": 12.5,
    }
    head_c, draw_front_arm = draw_body_rig(img, pose, palette)
    s, f = pose.scale, float(pose.facing)
    ang = (pose.head_tilt + pose.torso_lean * 0.4) * f
    sx, sy = pose.squash_x, pose.stretch_y
    lw = max(1.5, 2.2 * s)
    line_col = palette["line"]
    px_shift = pose.head_turn * 14 * f

    def T(pts, parallax=1.0):
        p = np.array(pts, dtype=np.float32).copy()
        p[:, 0] += px_shift * parallax
        return xform_pts(p, head_c[0], head_c[1], s, ang, sx, sy, f)

    head_ctrl = [[-6, -86], [26, -80], [44, -50], [42, -16], [45, 12], [33, 42], [4, 54], [-24, 46], [-41, 18], [-42, -14], [-46, -46], [-34, -76]]
    head_poly = catmull_rom_chain(head_ctrl, 5, True)
    draw_poly_aa(img, T(head_poly, 0.2), palette["skin"], None, 0)

    ear = catmull_rom_chain([[-42, -12], [-52, -8], [-49, 14], [-40, 15]], 4, True)
    draw_poly_aa(img, T(ear, 0.1), palette["skin"], line_col, lw * 0.8, True)

    if pose.sweat > 0.2 or pose.expr in ("stressed", "crying"):
        stress = catmull_rom_chain([[-40, -52], [-25, -75], [0, -82], [25, -75], [40, -52], [20, -45], [-20, -45]], 4, True)
        draw_poly_aa(img, T(stress, 0.2), (208, 195, 214), None, 0)

    draw_poly_aa(img, T(head_poly, 0.2), None, line_col, lw, True)

    for wy, wlen in [(-62, 18), (-54, 24)]:
        wr = quad_bezier([-wlen, wy], [0, wy - 3], [wlen, wy], 7)
        draw_poly_aa(img, T(wr, 0.6), None, (85, 85, 92), lw * 0.65, False)

    is_crying = pose.expr in ("crying", "smug_mask") or pose.tears > 0.3
    if is_crying:
        for ex in (-16, 22):
            t_stream = catmull_rom_chain([[ex - 6, -20], [ex - 10, 14], [ex - 7, 46], [ex + 6, 46], [ex + 8, 14], [ex + 4, -20]], 4, True)
            draw_poly_aa(img, T(t_stream, 0.85), (242, 198, 125), (195, 145, 75), lw * 0.5, True)

    for idx, (ex, ey) in enumerate([(-15, -26), (22, -26)]):
        if is_crying:
            red_ring = catmull_rom_chain([[ex - 14, ey], [ex, ey - 9], [ex + 14, ey], [ex, ey + 9]], 4, True)
            draw_poly_aa(img, T(red_ring, 0.85), (155, 155, 238), None, 0)
        eye_p = catmull_rom_chain([[ex - 10.5, ey], [ex, ey - 5.5], [ex + 10.5, ey], [ex, ey + 4.5]], 4, True)
        draw_poly_aa(img, T(eye_p, 0.85), (250, 250, 252), line_col, lw * 0.8, True)
        if pose.blink < 0.7:
            pr = 2.4 if pose.expr in ("stressed", "scream") else 3.6
            ic = T([[ex + pose.gaze_x * 3, ey + pose.gaze_y * 2]], 0.85)[0]
            cv2.circle(img, tuple(np.round(ic).astype(int)), int(max(1, round(pr * s))), (25, 25, 28), -1, cv2.LINE_AA)
        bag = quad_bezier([ex - 12, ey + 7], [ex, ey + 13], [ex + 12, ey + 7], 7)
        draw_poly_aa(img, T(bag, 0.85), None, (105, 105, 115), lw * 0.75, False)
        b_tilt = -5 if pose.expr in ("sad", "crying", "stressed", "smug_mask") else pose.brow_ang * 5
        side_s = 1 if idx == 0 else -1
        draw_poly_aa(img, T([[ex - 11, ey - 10 - b_tilt * side_s], [ex + 11, ey - 10 + b_tilt * side_s]], 0.85), None, line_col, lw * 0.85, False)

    nose = catmull_rom_chain([[4, -26], [8, -4], [14, 4], [4, 7], [-2, 3]], 5, False)
    draw_poly_aa(img, T(nose, 1.0), None, line_col, lw * 0.85, False)

    ly = 27.0
    if pose.mouth_open > 0.1 or pose.expr in ("crying", "scream"):
        mh = 8 + max(pose.mouth_open, 0.55 if pose.expr in ("crying", "scream") else 0) * 14
        mw = 18
        m_pts = catmull_rom_chain([[-mw, ly + 3], [0, ly - mh * 0.5], [mw, ly + 3], [mw * 0.8, ly + mh * 0.7], [-mw * 0.8, ly + mh * 0.7]], 5, True)
        draw_poly_aa(img, T(m_pts, 0.95), (38, 25, 42), line_col, lw * 0.85, True)
        tongue = catmull_rom_chain([[-10, ly + mh * 0.4], [0, ly + mh * 0.15], [10, ly + mh * 0.4], [0, ly + mh * 0.65]], 4, True)
        draw_poly_aa(img, T(tongue, 0.95), (110, 105, 200), None, 0)
    else:
        droop = 4.5 if pose.expr in ("sad", "depressed", "stressed") else -pose.mouth_wide * 6
        m_pts = quad_bezier([-15, ly + droop], [2, ly - 1], [18, ly + droop], 8)
        draw_poly_aa(img, T(m_pts, 0.95), None, line_col, lw * 0.95, False)

    if pose.expr == "smug_mask":
        mask_poly = catmull_rom_chain([[-26, -34], [32, -30], [34, 34], [-24, 32]], 4, True)
        draw_poly_aa(img, T(mask_poly, 1.08), (249, 250, 252), line_col, lw * 0.85, True)
        draw_poly_aa(img, T([[-33, -24], [-18, -38], [-14, -33], [-28, -19]], 1.08), (190, 222, 232), (140, 160, 170), 1, True)
        draw_poly_aa(img, T([[20, -35], [38, -20], [33, -15], [15, -30]], 1.08), (190, 222, 232), (140, 160, 170), 1, True)
        for mx in (-10, 15):
            draw_poly_aa(img, T(quad_bezier([mx - 7, -10], [mx, -16], [mx + 7, -10], 6), 1.08), None, line_col, lw * 0.85, False)
            cv2.circle(img, tuple(np.round(T([[mx, -8]], 1.08)[0]).astype(int)), int(max(2, round(2.5 * s))), line_col, -1, cv2.LINE_AA)
        draw_poly_aa(img, T(quad_bezier([-14, 11], [4, 26], [20, 9], 8), 1.08), None, line_col, lw * 0.95, False)

    if pose.veins > 0.2 or pose.expr == "stressed":
        vx, vy = 26, -54
        for dx, dy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
            draw_poly_aa(img, T([[vx + dx * 2, vy + dy * 7], [vx + dx * 3, vy + dy * 2.5], [vx + dx * 7, vy + dy * 2]], 0.9), None, (45, 45, 200), lw * 0.65, False)
    if pose.sweat > 0.2:
        sw = catmull_rom_chain([[-34, -34], [-38, -22], [-34, -17], [-30, -22]], 4, True)
        draw_poly_aa(img, T(sw, 0.8), (240, 210, 120), (160, 120, 60), 1, True)

    draw_front_arm()


def draw_gigachad(img, pose: CharPose):
    palette = {
        "skin": (176, 178, 182), "skin_dark": (78, 80, 86), "skin_hi": (236, 238, 242),
        "shirt": (26, 27, 30), "pants": (22, 23, 26), "shoes": (16, 16, 18), "line": (14, 15, 17),
        "shirt_style": "suit", "tie": (48, 50, 56), "sleeve_ratio": 0.95,
        "neck_r": 20, "shoulder_half": 50, "hip_half": 29, "arm_r": 12.5,
    }
    head_c, draw_front_arm = draw_body_rig(img, pose, palette)
    s, f = pose.scale, float(pose.facing)
    ang = (pose.head_tilt + pose.torso_lean * 0.3) * f
    sx, sy = pose.squash_x, pose.stretch_y
    lw = max(1.5, 2.4 * s)
    line_col = palette["line"]
    px_shift = pose.head_turn * 14 * f

    def T(pts, parallax=1.0):
        p = np.array(pts, dtype=np.float32).copy()
        p[:, 0] += px_shift * parallax
        return xform_pts(p, head_c[0], head_c[1], s, ang, sx, sy, f)

    hair_back = np.array([[-44, -40], [-48, -68], [-32, -88], [-4, -98], [26, -94], [46, -72], [46, -38]], dtype=np.float32)
    draw_poly_aa(img, T(hair_back, 0.2), (32, 34, 38), line_col, lw, True)

    jaw = np.array([
        [-43, -46], [0, -64], [43, -46], [46, -12], [42, 26],
        [32, 54], [18, 62], [-18, 62], [-32, 54], [-42, 26], [-46, -12]
    ], dtype=np.float32)
    draw_poly_aa(img, T(jaw, 0.25), palette["skin"], None, 0)

    for side in (-1, 1):
        draw_poly_aa(img, T([[side * 44, -10], [side * 40, 24], [side * 21, 28], [side * 28, 0]], 0.4), palette["skin_dark"], None, 0)
        draw_poly_aa(img, T([[side * 41, -16], [side * 27, -7], [side * 25, 3], [side * 39, -7]], 0.4), palette["skin_hi"], None, 0)
    draw_poly_aa(img, T([[-16, 46], [16, 46], [14, 58], [-14, 58]], 0.5), palette["skin_hi"], None, 0)
    draw_poly_aa(img, T([[0, 50], [0, 61]], 0.5), None, (70, 72, 76), lw * 0.8, False)

    beard = np.array([
        [-44, -2], [-42, 26], [-32, 54], [-18, 62], [18, 62], [32, 54], [42, 26], [44, -2],
        [36, 14], [24, 30], [18, 22], [0, 18], [-18, 22], [-24, 30], [-36, 14]
    ], dtype=np.float32)
    draw_poly_aa(img, T(beard, 0.65), (42, 44, 48), None, 0)
    draw_poly_aa(img, T([[-18, 24], [0, 20], [18, 24], [16, 36], [0, 38], [-16, 36]], 0.9), (170, 172, 176), None, 0)
    draw_poly_aa(img, T([[-21, 22], [0, 15], [21, 22], [15, 26], [0, 22], [-15, 26]], 0.92), (34, 36, 40), None, 0)
    draw_poly_aa(img, T(jaw, 0.25), None, line_col, lw, True)

    hair_f = np.array([
        [-44, -44], [-28, -56], [0, -60], [26, -56], [44, -44],
        [44, -68], [22, -88], [-12, -92], [-38, -76]
    ], dtype=np.float32)
    draw_poly_aa(img, T(hair_f, 0.35), (32, 34, 38), line_col, lw * 0.75, True)
    for x0, y0, x1, y1 in [(-24, -60, -4, -86), (-4, -62, 14, -88), (16, -58, 34, -78)]:
        draw_poly_aa(img, T(quad_bezier([x0, y0], [(x0 + x1) / 2 - 4, (y0 + y1) / 2 - 4], [x1, y1], 7), 0.35), None, (125, 128, 134), lw * 0.85, False)

    for side in (-1, 1):
        ex, ey = side * 18, -28
        draw_poly_aa(img, T([[ex - 14, ey - 8], [ex + 14, ey - 8], [ex + 11, ey + 2], [ex - 11, ey + 2]], 0.85), palette["skin_dark"], None, 0)
        draw_poly_aa(img, T([[ex - 10, ey], [ex, ey - 3.5], [ex + 10, ey], [ex, ey + 3]], 0.85), (235, 236, 238), line_col, lw * 0.7, True)
        if pose.blink < 0.7:
            ic = T([[ex + pose.gaze_x * 3, ey]], 0.85)[0]
            cv2.circle(img, tuple(np.round(ic).astype(int)), int(max(1, round(2.8 * s))), (20, 22, 24), -1, cv2.LINE_AA)
        br = [[ex - 14 * side, ey - 6], [ex + 13 * side, ey - 11]]
        draw_poly_aa(img, T(br, 0.9), None, (22, 24, 26), max(2, 4.5 * s), False)

    draw_poly_aa(img, T([[-4, -26], [4, -26], [7, 8], [-5, 8]], 1.0), palette["skin_hi"], None, 0)
    draw_poly_aa(img, T([[-4, 8], [0, 12], [6, 8], [4, -22]], 1.0), None, line_col, lw * 0.75, False)

    ly = 30.0
    if pose.mouth_open > 0.1:
        mh = 5 + pose.mouth_open * 10
        m_p = catmull_rom_chain([[-15, ly], [0, ly - mh * 0.3], [15, ly], [0, ly + mh * 0.65]], 4, True)
        draw_poly_aa(img, T(m_p, 0.95), (24, 24, 28), (110, 112, 116), lw * 0.65, True)
        draw_poly_aa(img, T([[-10, ly], [10, ly], [8, ly + 3], [-8, ly + 3]], 0.95), (238, 240, 242), None, 0)
    else:
        smirk = quad_bezier([-13, ly + 2], [0, ly + 2], [16, ly - 4], 8)
        draw_poly_aa(img, T(smirk, 0.95), None, (215, 218, 222), lw * 0.7, False)
        draw_poly_aa(img, T(smirk, 0.95), None, (18, 18, 20), lw * 0.95, False)

    if pose.aura > 0.1:
        for sx0, sy0, sr in [(-65, -70, 11), (68, -50, 13), (-60, 12, 9), (66, 22, 10)]:
            sp = np.array([
                [sx0, sy0 - sr], [sx0 + sr * 0.22, sy0 - sr * 0.22], [sx0 + sr, sy0],
                [sx0 + sr * 0.22, sy0 + sr * 0.22], [sx0, sy0 + sr], [sx0 - sr * 0.22, sy0 + sr * 0.22],
                [sx0 - sr, sy0], [sx0 - sr * 0.22, sy0 - sr * 0.22]
            ], dtype=np.float32)
            draw_poly_aa(img, xform_pts(sp, head_c[0], head_c[1], s, 0), (255, 255, 255), (255, 225, 140), 1, True)

    draw_front_arm()


# ==============================================================================
# 4. VEHICLES, PROPS, SPEECH BUBBLES & KINETIC COMIC EFFECTS
# ==============================================================================

def draw_bugatti(img, cx, cy, scale=1.0, facing=1, color_main=(40, 115, 225), color_sec=(32, 34, 40),
                 wheel_rot=0.0, bounce=0.0, headlights=True, decal="", broken_smoke=0.0):
    s, f = scale, float(facing)
    lw = max(1.5, 2.3 * s)
    line_col = (18, 20, 24)
    def T(pts):
        return xform_pts(pts, cx, cy + bounce * s, s, 0.0, 1.0, 1.0, f)

    blend_roi_ellipse(img, cx, cy + 36 * s, 165 * s, 16 * s, (20, 22, 28), 0.35)

    body_pts = catmull_rom_chain([
        [-160, 18], [-152, -10], [-110, -24], [-48, -48], [15, -52],
        [75, -30], [142, -16], [165, 2], [162, 26], [-158, 26]
    ], 4, True)
    draw_poly_aa(img, T(body_pts), color_main, line_col, lw, True)

    rear_split = catmull_rom_chain([
        [-158, 25], [-152, -10], [-110, -24], [-40, -47], [-12, -48], [-24, -10], [-18, 25]
    ], 4, True)
    draw_poly_aa(img, T(rear_split), color_sec, line_col, lw * 0.8, True)

    c_curve = catmull_rom_chain([[20, -45], [-18, -32], [-28, -4], [-18, 20], [18, 22]], 6, False)
    draw_poly_aa(img, T(c_curve), None, (215, 222, 232), max(2, 4.5 * s), False)

    win = catmull_rom_chain([[-32, -42], [12, -45], [58, -24], [-8, -22]], 4, True)
    draw_poly_aa(img, T(win), (36, 46, 62), line_col, lw * 0.75, True)
    draw_poly_aa(img, T([[6, -42], [22, -40], [34, -24], [18, -24]]), (145, 175, 205), None, 0)

    hl = np.array([[132, -11], [156, -6], [152, 2], [128, -3]], dtype=np.float32)
    draw_poly_aa(img, T(hl), (255, 250, 235) if headlights else (140, 145, 150), line_col, 1.5, True)
    if headlights:
        blend_roi_poly(img, T([[156, -5], [275, -26], [275, 28], [154, 4]]), (215, 248, 255), 0.20)
    draw_poly_aa(img, T([[-156, -4], [-134, -4], [-136, 2], [-156, 2]]), (55, 55, 245), None, 0)

    if decal == "pepe":
        dc = T([[84, 2]])[0]
        r_d = int(max(5, round(12 * s)))
        cv2.circle(img, tuple(np.round(dc).astype(int)), r_d, (245, 245, 245), -1, cv2.LINE_AA)
        cv2.circle(img, tuple(np.round(dc).astype(int)), int(r_d * 0.8), (74, 175, 92), -1, cv2.LINE_AA)
        cv2.circle(img, (int(dc[0] - 3 * s), int(dc[1] - 2 * s)), max(1, int(2 * s)), (250, 250, 250), -1)
        cv2.circle(img, (int(dc[0] + 3 * s), int(dc[1] - 2 * s)), max(1, int(2 * s)), (250, 250, 250), -1)
        cv2.ellipse(img, (int(dc[0]), int(dc[1] + 3 * s)), (max(2, int(4 * s)), max(1, int(2 * s))), 0, 0, 180, (125, 145, 210), -1)

    for wx in (-98, 96):
        wc = T([[wx, 24]])[0]
        wr = int(max(6, round(26 * s)))
        cv2.circle(img, tuple(np.round(wc).astype(int)), wr, (22, 22, 26), -1, cv2.LINE_AA)
        cv2.circle(img, tuple(np.round(wc).astype(int)), int(wr * 0.68), (185, 192, 202), -1, cv2.LINE_AA)
        cv2.circle(img, tuple(np.round(wc).astype(int)), int(wr * 0.68), (35, 38, 45), max(1, int(2 * s)), cv2.LINE_AA)
        cv2.circle(img, (int(wc[0] - wr * 0.25 * f), int(wc[1])), int(max(2, wr * 0.2)), color_main, -1, cv2.LINE_AA)
        for k in range(5):
            a = wheel_rot + k * (2 * math.pi / 5)
            p1 = (int(wc[0] + math.cos(a) * wr * 0.64), int(wc[1] + math.sin(a) * wr * 0.64))
            cv2.line(img, tuple(np.round(wc).astype(int)), p1, (65, 70, 80), max(1, int(2 * s)), cv2.LINE_AA)
        cv2.circle(img, tuple(np.round(wc).astype(int)), int(max(2, wr * 0.18)), (40, 42, 48), -1, cv2.LINE_AA)

    if broken_smoke > 0.0:
        for i in range(4):
            ph = (broken_smoke + i * 0.25) % 1.0
            hc = T([[108 + math.sin(ph * 6 + i) * 14, -22 - ph * 68]])[0]
            cv2.circle(img, tuple(np.round(hc).astype(int)), int(max(4, (10 + ph * 16) * s)), (185, 188, 195), -1, cv2.LINE_AA)
            cv2.circle(img, tuple(np.round(hc).astype(int)), int(max(4, (10 + ph * 16) * s)), (95, 98, 105), 1, cv2.LINE_AA)


def draw_corolla(img, cx, cy, scale=1.0, facing=1, wheel_rot=0.0, bounce=0.0):
    s, f = scale, float(facing)
    lw = max(1.5, 2.2 * s)
    line_col = (24, 24, 28)
    def T(pts):
        return xform_pts(pts, cx, cy + bounce * s, s, 0.0, 1.0, 1.0, f)

    blend_roi_ellipse(img, cx, cy + 36 * s, 145 * s, 14 * s, (20, 22, 28), 0.35)
    body = np.array([
        [-138, 22], [-134, -14], [-92, -18], [-62, -52], [38, -52],
        [74, -16], [136, -12], [142, 16], [136, 26], [-136, 26]
    ], dtype=np.float32)
    draw_poly_aa(img, T(body), (190, 194, 198), line_col, lw, True)
    w1 = np.array([[-58, -46], [-10, -46], [-10, -18], [-82, -18]], dtype=np.float32)
    w2 = np.array([[-4, -46], [34, -46], [64, -18], [-4, -18]], dtype=np.float32)
    draw_poly_aa(img, T(w1), (85, 98, 112), line_col, lw * 0.7, True)
    draw_poly_aa(img, T(w2), (85, 98, 112), line_col, lw * 0.7, True)
    draw_poly_aa(img, T([[-136, 12], [140, 12]]), None, (70, 72, 76), max(2, 4 * s), False)
    draw_poly_aa(img, T([[122, -8], [139, -6], [139, 4], [122, 4]]), (225, 245, 255), line_col, 1, True)
    st_pt = T([[-60, 4]])[0]
    cv2.putText(img, "2003 COROLLA", (int(st_pt[0] - 42 * s), int(st_pt[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.35 * s, (55, 58, 64), 1, cv2.LINE_AA)

    for wx in (-86, 86):
        wc = T([[wx, 25]])[0]
        wr = int(max(5, round(22 * s)))
        cv2.circle(img, tuple(np.round(wc).astype(int)), wr, (22, 22, 26), -1, cv2.LINE_AA)
        cv2.circle(img, tuple(np.round(wc).astype(int)), int(wr * 0.64), (175, 178, 182), -1, cv2.LINE_AA)
        for k in range(4):
            a = wheel_rot + k * (math.pi / 2)
            p1 = (int(wc[0] + math.cos(a) * wr * 0.58), int(wc[1] + math.sin(a) * wr * 0.58))
            cv2.line(img, tuple(np.round(wc).astype(int)), p1, (90, 92, 98), max(1, int(2 * s)), cv2.LINE_AA)


def draw_cardboard_car(img, cx, cy, scale=1.0):
    s = scale
    x0, y0 = int(cx - 75 * s), int(cy - 32 * s)
    x1, y1 = int(cx + 75 * s), int(cy + 20 * s)
    cv2.rectangle(img, (x0, y0), (x1, y1), (115, 155, 198), -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), (45, 58, 72), 2)
    cv2.putText(img, "PEPE-MOBILE ($3)", (x0 + int(10 * s), y0 + int(32 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * s, (30, 35, 40), 2, cv2.LINE_AA)
    for wx in (-48, 48):
        cv2.circle(img, (int(cx + wx * s), int(cy + 24 * s)), int(14 * s), (28, 28, 32), -1, cv2.LINE_AA)
        cv2.circle(img, (int(cx + wx * s), int(cy + 24 * s)), int(6 * s), (150, 150, 155), -1, cv2.LINE_AA)


def draw_speech_bubble(img, text, tail_x, tail_y, box_cx, box_cy, style="normal", max_chars=28, pop=1.0):
    if not text or pop <= 0.05:
        return
    words = text.split(" ")
    lines, cur = [], ""
    for w in words:
        if len(cur) + len(w) + 1 <= max_chars:
            cur = (cur + " " + w).strip()
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)

    font = cv2.FONT_HERSHEY_DUPLEX
    fscale = (0.62 if style != "shout" else 0.72) * clamp(pop, 0.5, 1.15)
    thick = 1 if style != "shout" else 2
    sizes = [cv2.getTextSize(ln, font, fscale, thick)[0] for ln in lines]
    max_w = max(s[0] for s in sizes)
    line_h = max(s[1] for s in sizes) + 10
    pad_x, pad_y = 18, 14
    bw = max_w + pad_x * 2
    bh = line_h * len(lines) + pad_y * 2

    x0 = int(clamp(box_cx - bw // 2, 16, img.shape[1] - bw - 16))
    y0 = int(clamp(box_cy - bh // 2, 16, img.shape[0] - bh - 26))
    x1, y1 = x0 + bw, y0 + bh
    bcx, bcy = (x0 + x1) // 2, (y0 + y1) // 2

    if style == "shout":
        bg_col, txt_col, border_col = (55, 225, 255), (15, 15, 20), (15, 15, 20)
    elif style == "chad":
        bg_col, txt_col, border_col = (32, 34, 38), (242, 245, 248), (220, 225, 232)
    else:
        bg_col, txt_col, border_col = (250, 251, 252), (20, 22, 26), (20, 22, 26)

    tx = int(clamp(tail_x, 20, img.shape[1] - 20))
    ty = int(clamp(tail_y, 20, img.shape[0] - 20))
    base_x = int(clamp(tx, x0 + 26, x1 - 26))
    base_y = y1 - 4 if ty > bcy else y0 + 4
    tail_poly = np.array([[base_x - 13, base_y], [tx, ty], [base_x + 13, base_y]], dtype=np.float32)

    if style == "shout":
        pts = []
        n_spikes = 18
        for i in range(n_spikes):
            a = (i / n_spikes) * 2 * math.pi
            rad_x = (bw * 0.56) * (1.16 if i % 2 == 0 else 0.94)
            rad_y = (bh * 0.62) * (1.22 if i % 2 == 0 else 0.94)
            pts.append([bcx + math.cos(a) * rad_x, bcy + math.sin(a) * rad_y])
        box_poly = np.array(pts, dtype=np.float32)
    elif style == "chad":
        box_poly = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
    else:
        r = 12
        box_poly = catmull_rom_chain([
            [x0 + r, y0], [x1 - r, y0], [x1, y0 + r], [x1, y1 - r],
            [x1 - r, y1], [x0 + r, y1], [x0, y1 - r], [x0, y0 + r]
        ], 3, True)

    sh_off = np.array([[5, 5]], dtype=np.float32)
    draw_poly_aa(img, box_poly + sh_off, (20, 22, 28), None, 0, True)
    draw_poly_aa(img, tail_poly + sh_off, (20, 22, 28), None, 0, True)

    draw_poly_aa(img, tail_poly, bg_col, border_col, 3, True)
    draw_poly_aa(img, box_poly, bg_col, border_col, 3, True)
    draw_poly_aa(img, tail_poly, bg_col, None, 0, True)

    cur_y = y0 + pad_y + sizes[0][1] + 2
    for idx, ln in enumerate(lines):
        tw = sizes[idx][0]
        cv2.putText(img, ln, (bcx - tw // 2, cur_y), font, fscale, txt_col, thick, cv2.LINE_AA)
        cur_y += line_h


def draw_sfx_text(img, text, x, y, scale=1.2, angle=-8, color=(55, 220, 255)):
    font = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(img, text, (int(x) + 3, int(y) + 3), font, scale, (15, 15, 20), 6, cv2.LINE_AA)
    cv2.putText(img, text, (int(x), int(y)), font, scale, color, 3, cv2.LINE_AA)


def draw_speed_lines(img, intensity=1.0, phase=0.0):
    if intensity <= 0.05:
        return
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    n = int(28 * intensity)
    for i in range(n):
        a = (i / max(1, n)) * 2 * math.pi + phase * 0.4
        r0 = min(w, h) * (0.42 + 0.08 * math.sin(i * 3.1 + phase * 10))
        r1 = max(w, h) * 0.78
        p0 = (int(cx + math.cos(a) * r0), int(cy + math.sin(a) * r0))
        p1 = (int(cx + math.cos(a) * r1), int(cy + math.sin(a) * r1))
        cv2.line(img, p0, p1, (240, 248, 255), 2, cv2.LINE_AA)


# ==============================================================================
# 5. CACHED OVERSCAN SCENE BACKGROUNDS (1536x864 for Zero-Border Camera Shake!)
# ==============================================================================

BW, BH = 1536, 864
BX_OFF, BY_OFF = 128, 72

def make_vertical_gradient(w, h, top_bgr, bot_bgr):
    t = np.linspace(0.0, 1.0, h)[:, None, None]
    grad = (np.array(top_bgr)[None, None, :] * (1.0 - t) + np.array(bot_bgr)[None, None, :] * t)
    return np.broadcast_to(grad, (h, w, 3)).astype(np.uint8).copy()

def build_bg_cache():
    bgs = {}

    # 1. ACT 1: APARTMENT LIVING ROOM
    bg1 = make_vertical_gradient(BW, BH, (58, 52, 68), (85, 76, 94))
    cv2.rectangle(bg1, (0, 620), (BW, BH), (52, 46, 42), -1)
    for fx in range(0, BW, 120):
        cv2.line(bg1, (fx, 620), (fx - 80, BH), (38, 34, 32), 2)
    cv2.rectangle(bg1, (0, 608), (BW, 622), (40, 36, 42), -1)
    wx0, wy0, wx1, wy1 = BX_OFF + 180, BY_OFF + 85, BX_OFF + 520, BY_OFF + 350
    cv2.rectangle(bg1, (wx0, wy0), (wx1, wy1), (75, 42, 32), -1)
    for bx in range(wx0 + 20, wx1 - 30, 52):
        bh_r = 70 + ((bx * 37) % 110)
        cv2.rectangle(bg1, (bx, wy1 - bh_r), (bx + 38, wy1), (35, 25, 28), -1)
        for wy_w in range(wy1 - bh_r + 12, wy1 - 12, 24):
            cv2.rectangle(bg1, (bx + 8, wy_w), (bx + 18, wy_w + 10), (140, 210, 245), -1)
    cv2.rectangle(bg1, (wx0, wy0), (wx1, wy1), (220, 215, 210), 8)
    cv2.line(bg1, ((wx0 + wx1) // 2, wy0), ((wx0 + wx1) // 2, wy1), (220, 215, 210), 6)
    px0, py0 = BX_OFF + 630, BY_OFF + 95
    cv2.rectangle(bg1, (px0, py0), (px0 + 210, py0 + 160), (235, 232, 224), -1)
    cv2.rectangle(bg1, (px0, py0), (px0 + 210, py0 + 160), (35, 35, 40), 4)
    cv2.putText(bg1, "STONKS", (px0 + 42, py0 + 36), cv2.FONT_HERSHEY_DUPLEX, 0.85, (30, 30, 35), 2, cv2.LINE_AA)
    cv2.polylines(bg1, [np.array([[px0 + 25, py0 + 60], [px0 + 80, py0 + 75], [px0 + 115, py0 + 55], [px0 + 175, py0 + 140]])], False, (45, 45, 235), 6, cv2.LINE_AA)
    cv2.rectangle(bg1, (BX_OFF + 140, BY_OFF + 410), (BX_OFF + 540, BY_OFF + 560), (62, 68, 128), -1)
    cv2.rectangle(bg1, (BX_OFF + 140, BY_OFF + 410), (BX_OFF + 540, BY_OFF + 560), (30, 32, 58), 3)
    cv2.rectangle(bg1, (BX_OFF + 760, BY_OFF + 455), (BX_OFF + 1140, BY_OFF + 560), (68, 52, 40), -1)
    cv2.rectangle(bg1, (BX_OFF + 880, BY_OFF + 355), (BX_OFF + 1040, BY_OFF + 455), (28, 30, 35), -1)
    cv2.rectangle(bg1, (BX_OFF + 888, BY_OFF + 363), (BX_OFF + 1032, BY_OFF + 445), (30, 28, 52), -1)
    cv2.polylines(bg1, [np.array([[BX_OFF + 895, BY_OFF + 375], [BX_OFF + 945, BY_OFF + 388], [BX_OFF + 965, BY_OFF + 435], [BX_OFF + 1020, BY_OFF + 440]])], False, (55, 55, 245), 4, cv2.LINE_AA)
    bgs["apartment"] = bg1

    # 2. ACT 2: NEON TWILIGHT STREET
    bg2 = make_vertical_gradient(BW, BH, (68, 32, 62), (95, 110, 215))
    cv2.circle(bg2, (BX_OFF + 960, BY_OFF + 250), 110, (120, 195, 255), -1, cv2.LINE_AA)
    for x in range(0, BW, 95):
        h_b = 140 + ((x * 53) % 180)
        cv2.rectangle(bg2, (x, 535 - h_b), (x + 82, 535), (42, 32, 52), -1)
        for wy in range(535 - h_b + 16, 515, 28):
            for wx in range(x + 12, x + 70, 22):
                if ((wx + wy) * 13) % 3 != 0:
                    cv2.rectangle(bg2, (wx, wy), (wx + 10, wy + 12), (120, 210, 245), -1)
    for px in (BX_OFF + 130, BX_OFF + 1140):
        cv2.line(bg2, (px, 535), (px + 12, 280), (28, 22, 35), 14, cv2.LINE_AA)
        for ang in range(-150, 40, 35):
            r = math.radians(ang)
            cv2.ellipse(bg2, (px + 12 + int(math.cos(r)*48), 280 + int(math.sin(r)*24)), (58, 12), ang, 0, 360, (28, 22, 35), -1, cv2.LINE_AA)
    cv2.rectangle(bg2, (0, 520), (BW, 565), (105, 100, 115), -1)
    cv2.rectangle(bg2, (0, 565), (BW, BH), (44, 44, 52), -1)
    for rx in range(0, BW, 130):
        cv2.rectangle(bg2, (rx, 675), (rx + 70, 688), (65, 210, 245), -1)
    bgs["street"] = bg2

    # 3. ACT 3: 5 AM GRINDSET GYM
    bg3 = make_vertical_gradient(BW, BH, (34, 36, 44), (52, 55, 65))
    cv2.rectangle(bg3, (0, 600), (BW, BH), (32, 34, 38), -1)
    cv2.rectangle(bg3, (BX_OFF + 380, BY_OFF + 60), (BX_OFF + 900, BY_OFF + 150), (22, 22, 28), -1)
    cv2.rectangle(bg3, (BX_OFF + 380, BY_OFF + 60), (BX_OFF + 900, BY_OFF + 150), (65, 210, 255), 4)
    cv2.putText(bg3, "5 AM GRINDSET GYM", (BX_OFF + 412, BY_OFF + 120), cv2.FONT_HERSHEY_DUPLEX, 1.15, (65, 225, 255), 3, cv2.LINE_AA)
    cv2.rectangle(bg3, (BX_OFF + 90, BY_OFF + 120), (BX_OFF + 270, BY_OFF + 290), (225, 228, 232), -1)
    cv2.putText(bg3, "BREATHE", (BX_OFF + 115, BY_OFF + 190), cv2.FONT_HERSHEY_DUPLEX, 0.85, (25, 25, 30), 2, cv2.LINE_AA)
    cv2.putText(bg3, "AIR!", (BX_OFF + 145, BY_OFF + 240), cv2.FONT_HERSHEY_DUPLEX, 1.0, (45, 45, 215), 3, cv2.LINE_AA)
    cv2.rectangle(bg3, (BX_OFF + 850, BY_OFF + 520), (BX_OFF + 1130, BY_OFF + 565), (28, 30, 35), -1)
    cv2.line(bg3, (BX_OFF + 1090, BY_OFF + 530), (BX_OFF + 1055, BY_OFF + 350), (50, 52, 60), 12)
    cv2.rectangle(bg3, (BX_OFF + 1020, BY_OFF + 335), (BX_OFF + 1100, BY_OFF + 365), (40, 180, 240), -1)
    bgs["gym"] = bg3

    # 4. ACT 4: WALL STREET MEME EXCHANGE
    bg4 = make_vertical_gradient(BW, BH, (18, 28, 22), (24, 42, 32))
    cv2.rectangle(bg4, (0, 610), (BW, BH), (38, 42, 46), -1)
    sx0, sy0, sx1, sy1 = BX_OFF + 140, BY_OFF + 55, BX_OFF + 1140, BY_OFF + 410
    cv2.rectangle(bg4, (sx0, sy0), (sx1, sy1), (16, 22, 18), -1)
    cv2.rectangle(bg4, (sx0, sy0), (sx1, sy1), (80, 220, 110), 5)
    for gx in range(sx0 + 80, sx1, 80):
        cv2.line(bg4, (gx, sy0), (gx, sy1), (28, 48, 34), 1)
    for gy in range(sy0 + 60, sy1, 60):
        cv2.line(bg4, (sx0, gy), (sx1, gy), (28, 48, 34), 1)
    cv2.putText(bg4, "$PEPE / USD  MEME EXCHANGE", (sx0 + 30, sy0 + 42), cv2.FONT_HERSHEY_DUPLEX, 0.9, (110, 245, 140), 2, cv2.LINE_AA)
    bgs["exchange"] = bg4

    # 5. ACT 5: GRAND SHOWROOM PLAZA
    bg5 = make_vertical_gradient(BW, BH, (185, 130, 95), (210, 185, 165))
    cv2.rectangle(bg5, (0, 540), (BW, BH), (165, 168, 174), -1)
    for lx in range(0, BW, 160):
        cv2.line(bg5, (lx, 540), (lx - 100, BH), (135, 138, 144), 2)
    cv2.line(bg5, (0, 540), (BW, 540), (95, 98, 104), 4)
    for cx in (BX_OFF + 110, BX_OFF + 1170):
        cv2.rectangle(bg5, (cx - 35, 0), (cx + 35, 540), (205, 208, 212), -1)
        cv2.rectangle(bg5, (cx - 35, 0), (cx + 35, 540), (95, 98, 104), 2)
    bgs["plaza"] = bg5

    # 6. ACT 6: SUNSET COASTAL HIGHWAY
    bg6 = make_vertical_gradient(BW, BH, (130, 82, 165), (90, 145, 245))
    cv2.circle(bg6, (BX_OFF + 640, BY_OFF + 350), 120, (115, 215, 255), -1, cv2.LINE_AA)
    cv2.rectangle(bg6, (0, 440), (BW, 545), (165, 110, 62), -1)
    cv2.rectangle(bg6, (0, 545), (BW, 575), (135, 195, 225), -1)
    cv2.rectangle(bg6, (0, 575), (BW, BH), (52, 54, 62), -1)
    bgs["highway"] = bg6

    return bgs


# ==============================================================================
# 6. CHOREOGRAPHY FOR THE FULL 3-MINUTE (180s) CARTOON SKIT
# ==============================================================================

def draw_banner(img, title, sub, alpha=1.0):
    if alpha <= 0.05:
        return
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 18), (w, 92), (18, 20, 26), -1)
    cv2.line(img, (0, 92), (w, 92), (65, 220, 255), 3)
    cv2.putText(img, title, (42, 56), cv2.FONT_HERSHEY_DUPLEX, 0.95, (65, 225, 255), 2, cv2.LINE_AA)
    cv2.putText(img, sub, (44, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (220, 225, 232), 1, cv2.LINE_AA)


def render_frame(t, bgs, out_w=1280, out_h=720):
    """Renders exact world frame at timestamp t in [0, 180] seconds."""
    cam_x, cam_y, cam_zoom = 0.0, 0.0, 1.0
    shake_amp = 0.0
    speed_lines = 0.0
    desaturate = 0.0
    banner = None

    # --------------------------------------------------------------------------
    # ACT 1 (0s - 30s): APARTMENT LIVING ROOM — "THE GREAT RUGPULL"
    # --------------------------------------------------------------------------
    if t < 30.0:
        canvas = bgs["apartment"].copy()
        if 4.0 < t < 24.0:
            blend_roi_ellipse(canvas, BX_OFF + 960, BY_OFF + 400, 160, 120, (45, 45, 230), 0.14 + 0.06 * math.sin(t * 8))

        pepe = CharPose(x=BX_OFF + 340, y=BY_OFF + 575, scale=1.05, facing=1, expr="sad", tears=0.6)
        wojak = CharPose(x=BX_OFF + 760, y=BY_OFF + 575, scale=1.05, facing=1, expr="stressed", sweat=0.8)
        pepe.blink = auto_blink(t, 0.2)
        wojak.blink = auto_blink(t, 1.4)

        if t < 8.0:
            wojak.torso_lean = 10.0 + math.sin(t * 14) * 2.5
            wojak.r_shoulder, wojak.r_elbow = -55, -25
            wojak.l_shoulder, wojak.l_elbow = -35, -35
            pepe.gaze_x = 0.7
            if 1.0 < t < 4.5:
                m, ms = auto_lip_sync(t, True, 0.8)
                pepe.mouth_open, pepe.mouth_shape = m, ms
            if 4.5 < t < 8.0:
                wojak.expr = "scream"
                m, _ = auto_lip_sync(t, True, 1.0)
                wojak.mouth_open = m
                shake_amp = 4.0 if 5.0 < t < 6.8 else 0.0
        elif t < 16.0:
            wojak.facing = -1
            wojak.expr = "smug_mask"
            wojak.l_hand_pose = "thumbs_up"
            wojak.l_shoulder, wojak.l_elbow = -48, -32
            pepe.expr = "monkas"
            pepe.sweat = 0.9
            if 8.5 < t < 13.5:
                m, _ = auto_lip_sync(t, True, 0.85)
                wojak.mouth_open = m
            if 13.5 < t < 16.0:
                m, ms = auto_lip_sync(t, True, 0.9)
                pepe.mouth_open, pepe.mouth_shape = m, ms
        elif t < 24.0:
            pepe.expr = "sad"
            pepe.tears = 1.0
            pepe.hip_bob = math.sin(t * 9) * 3.0
            wojak.facing = -1
            wojak.expr = "crying"
            wojak.tears = 1.0
            wojak.r_shoulder, wojak.r_elbow = -85, -45
            wojak.l_shoulder, wojak.l_elbow = 85, 45
            if 16.5 < t < 21.5:
                m, ms = auto_lip_sync(t, True, 0.8)
                pepe.mouth_open, pepe.mouth_shape = m, ms
        else:
            flash = 0.5 + 0.5 * math.sin(t * 14)
            blend_roi_poly(canvas, np.array([[BX_OFF + 180, BY_OFF + 85], [BX_OFF + 520, BY_OFF + 85], [BX_OFF + 680, BY_OFF + 590], [BX_OFF + 120, BY_OFF + 590]], dtype=np.float32), (170, 225, 255), 0.25 * flash)
            pepe.expr = "shocked"
            pepe.facing = -1
            pepe.gaze_x = -0.8
            wojak.expr = "stressed"
            wojak.facing = -1
            shake_amp = 7.0 * seg_t(t, 24.0, 26.0) + 2.5
            speed_lines = 0.65
            cam_zoom = 1.0 + 0.08 * seg_t(t, 25.0, 30.0)
            m, ms = auto_lip_sync(t, True, 1.0)
            pepe.mouth_open, pepe.mouth_shape = m, ms

        draw_pepe(canvas, pepe)
        draw_wojak(canvas, wojak)

        if 1.0 < t < 4.5:
            draw_speech_bubble(canvas, "Wojak... my entire $3 PepeCoin portfolio just went to zero.", pepe.x + 20, pepe.y - 310, pepe.x + 110, pepe.y - 420)
        elif 4.5 < t < 8.0:
            draw_speech_bubble(canvas, "SELL EVERYTHING!! WE ARE COOKED!!", wojak.x - 10, wojak.y - 310, wojak.x - 50, wojak.y - 425, style="shout")
        elif 8.5 < t < 13.5:
            draw_speech_bubble(canvas, "Actually, I meant to lose 99%. Buying the dip is basic alpha math.", wojak.x - 20, wojak.y - 310, wojak.x - 80, wojak.y - 425)
        elif 13.5 < t < 16.0:
            draw_speech_bubble(canvas, "Bro your mask is literally leaking tears...", pepe.x + 25, pepe.y - 310, pepe.x + 90, pepe.y - 420)
        elif 16.5 < t < 21.5:
            draw_speech_bubble(canvas, "Feels bad man. Guess I am riding the cardboard Pepe-Mobile forever.", pepe.x + 25, pepe.y - 310, pepe.x + 110, pepe.y - 425)
        elif 24.2 < t < 29.8:
            draw_sfx_text(canvas, "*REVVVVVVV!! VROOOOOM!*", BX_OFF + 610, BY_OFF + 135, 1.05, color=(55, 225, 255))
            draw_speech_bubble(canvas, "WHAT ON EARTH IS PARKING OUTSIDE?!", pepe.x - 10, pepe.y - 310, pepe.x + 70, pepe.y - 425, style="shout")

        banner = ("ACT I: THE GREAT RUGPULL", "Inside Pepe & Wojak's Broke Apartment") if t < 3.0 else None

    # --------------------------------------------------------------------------
    # ACT 2 (30s - 60s): NEON TWILIGHT STREET — "WHAT COLOR IS YOUR BUGATTI?"
    # --------------------------------------------------------------------------
    elif t < 60.0:
        lt = t - 30.0
        canvas = bgs["street"].copy()
        draw_cardboard_car(canvas, BX_OFF + 205, BY_OFF + 575, scale=0.98)

        if lt < 3.2:
            prog = ease_out_cubic(seg_t(lt, 0.0, 3.2))
            car_x = lerp(1650, 910, prog)
            w_rot = -lt * 14.0
            bounce = math.sin(lt * 24.0) * 2.5
            speed_lines = 1.0 - prog
        else:
            car_x = 910
            w_rot = 0.0
            bounce = math.sin(lt * 12) * 0.4 if lt < 4.5 else 0.0

        draw_bugatti(canvas, BX_OFF + car_x, BY_OFF + 585, scale=1.08, facing=-1, color_main=(40, 118, 226), wheel_rot=w_rot, bounce=bounce)

        pepe = CharPose(x=BX_OFF + 355, y=BY_OFF + 635, scale=1.02, facing=1, expr="monkas", sweat=0.7)
        pepe.blink = auto_blink(t, 0.5)
        wojak = CharPose(x=BX_OFF + 170, y=BY_OFF + 630, scale=0.95, facing=1, expr="stressed", sweat=0.8)
        wojak.blink = auto_blink(t, 2.1)

        if lt >= 3.5:
            exit_t = seg_t(lt, 3.5, 5.2)
            tate_x = lerp(890, 690, ease_out_back(exit_t))
            tate = CharPose(x=BX_OFF + tate_x, y=BY_OFF + 635, scale=1.08, facing=-1, expr="smug", cigar_in_mouth=True, smoke_phase=t * 0.6)
            if lt < 5.0:
                apply_walk_cycle(tate, lt, speed=8.0, amp=1.0 - exit_t)
            tate.blink = auto_blink(t, 0.9)

            if 5.2 <= lt < 12.0:
                tate.glasses_drop = smoothstep(seg_t(lt, 5.2, 6.2))
                tate.l_shoulder, tate.l_elbow, tate.l_hand_pose = -88, -6, "point"
                tate.expr = "shout" if lt > 6.5 else "smug"
                m, _ = auto_lip_sync(t, True, 0.95)
                tate.mouth_open = m
                if 6.2 <= lt < 11.0:
                    cam_zoom = 1.0 + 0.14 * smoothstep(seg_t(lt, 6.2, 7.2))
                    cam_x = 120 * smoothstep(seg_t(lt, 6.2, 7.2))
            elif 12.0 <= lt < 18.0:
                tate.glasses_drop = 0.0
                tate.r_shoulder, tate.r_elbow, tate.prop_r = -42, -70, "water"
                pepe.expr = "sad"
                pepe.tears = 0.7
                m, ms = auto_lip_sync(t, True, 0.85)
                pepe.mouth_open, pepe.mouth_shape = m, ms
            elif 18.0 <= lt < 25.0:
                tate.expr = "shout"
                tate.r_shoulder, tate.r_elbow, tate.prop_r = -75, -45, "water"
                tate.l_shoulder, tate.l_elbow, tate.l_hand_pose = -65, -20, "fist"
                m, _ = auto_lip_sync(t, True, 1.0)
                tate.mouth_open = m
                shake_amp = 3.0 if 19.0 < lt < 21.5 else 0.0
            else:
                pepe.expr = "determined"
                pepe.tears, pepe.sweat = 0.0, 0.0
                pepe.r_shoulder, pepe.r_elbow, pepe.r_hand_pose = -80, -25, "fist"
                m, ms = auto_lip_sync(t, True, 0.9)
                pepe.mouth_open, pepe.mouth_shape = m, ms
                tate.expr = "smug"

            draw_pepe(canvas, pepe)
            draw_wojak(canvas, wojak)
            draw_top_g(canvas, tate)

            if 5.5 < lt < 11.8:
                draw_speech_bubble(canvas, "Tell me right now... WHAT COLOR IS YOUR BUGATTI?!", tate.x - 20, tate.y - 320, tate.x - 40, tate.y - 435, style="shout")
            elif 12.2 < lt < 17.8:
                draw_speech_bubble(canvas, "Uhh... cardboard brown? It gets 80 miles per tear!", pepe.x + 20, pepe.y - 305, pepe.x + 50, pepe.y - 420)
            elif 18.2 < lt < 24.8:
                draw_speech_bubble(canvas, "UNACCEPTABLE! Drink sparkling water and join my 5 AM bootcamp!", tate.x - 20, tate.y - 320, tate.x - 45, tate.y - 435, style="shout")
            elif 25.2 < lt < 29.8:
                draw_speech_bubble(canvas, "Bet. I will buy a FROG-GREEN Bugatti by 6 PM!", pepe.x + 20, pepe.y - 305, pepe.x + 70, pepe.y - 420)
        else:
            draw_pepe(canvas, pepe)
            draw_wojak(canvas, wojak)
            draw_sfx_text(canvas, "*SKRRRRRRT!!*", BX_OFF + 760, BY_OFF + 440, 1.25, color=(65, 225, 255))

        banner = ("ACT II: WHAT COLOR IS YOUR BUGATTI?", "Enter Top G on Neon Boulevard") if lt < 3.0 else None

    # --------------------------------------------------------------------------
    # ACT 3 (60s - 92s): 5 AM GRINDSET GYM — "TRAINING MONTAGE"
    # --------------------------------------------------------------------------
    elif t < 92.0:
        lt = t - 60.0
        canvas = bgs["gym"].copy()
        for k in range(6):
            bx = BX_OFF + 865 + int(((k * 44) - (lt * 180)) % 250)
            cv2.line(canvas, (bx, BY_OFF + 525), (bx + 12, BY_OFF + 525), (140, 145, 160), 4)

        tate = CharPose(x=BX_OFF + 280, y=BY_OFF + 595, scale=1.08, facing=1, expr="shout", prop_r="cigar", smoke_phase=t * 0.7)
        pepe = CharPose(x=BX_OFF + 630, y=BY_OFF + 595, scale=1.02, facing=-1, expr="monkas", sweat=0.9)
        wojak = CharPose(x=BX_OFF + 980, y=BY_OFF + 518, scale=0.92, facing=1, expr="stressed", sweat=1.0)
        apply_walk_cycle(wojak, lt, speed=14.0, amp=1.15)

        if lt < 10.0:
            sq = abs(math.sin(lt * 5.0))
            pepe.hip_bob = sq * 44.0
            pepe.squash_x = 1.0 + sq * 0.14
            pepe.stretch_y = 1.0 - sq * 0.14
            pepe.l_knee, pepe.r_knee = sq * 45, sq * 45
            pepe.r_shoulder, pepe.r_elbow = -80, -30
            pepe.l_shoulder, pepe.l_elbow = -80, -30
            tate.r_shoulder, tate.r_elbow, tate.r_hand_pose = -60, -40, "point"
            m, _ = auto_lip_sync(t, True, 1.0)
            tate.mouth_open = m
        elif lt < 21.0:
            tate.facing = 1
            tate.expr = "smug"
            tate.r_shoulder, tate.r_elbow, tate.prop_r = -68, -22, "water"
            pepe.facing = -1
            if lt < 15.0:
                pepe.prop_l = "water"
                pepe.l_shoulder, pepe.l_elbow = -95, -55
                pepe.expr = "happy"
                m, ms = auto_lip_sync(t, True, 0.85)
                pepe.mouth_open, pepe.mouth_shape = m, ms
            else:
                pepe.expr = "determined"
                pepe.sweat = 0.0
                pepe.aura = 1.0
                pepe.r_shoulder, pepe.r_elbow, pepe.r_hand_pose = -135, -10, "fist"
                pepe.l_shoulder, pepe.l_elbow, pepe.l_hand_pose = -135, -10, "fist"
                shake_amp = 4.5
                speed_lines = 0.75
                blend_roi_ellipse(canvas, pepe.x, pepe.y - 130, 120, 160, (120, 255, 140), 0.22 + 0.1 * math.sin(t * 16))
        else:
            pepe.expr = "smug"
            pepe.facing = 1
            pepe.r_shoulder, pepe.r_elbow, pepe.prop_r = -40, -60, "coffee"
            tate.expr = "smug"
            tate.r_shoulder, tate.r_elbow, tate.r_hand_pose = -55, -35, "thumbs_up"
            m, _ = auto_lip_sync(t, True, 0.9)
            pepe.mouth_open = m
            wojak.expr = "crying"
            wojak.tears = 1.0

        draw_top_g(canvas, tate)
        draw_pepe(canvas, pepe)
        draw_wojak(canvas, wojak)

        if 1.0 < lt < 8.5:
            draw_speech_bubble(canvas, "MORE SQUATS FROG!! SLEEP IS FOR PEOPLE WITHOUT BUGATTIS!", tate.x + 20, tate.y - 315, tate.x + 120, tate.y - 425, style="shout")
        elif 9.5 < lt < 14.5:
            draw_speech_bubble(canvas, "*GULP* Wait... this sparkling water hits harder than Red Bull!", pepe.x - 10, pepe.y - 305, pepe.x - 20, pepe.y - 415)
        elif 15.0 < lt < 20.5:
            draw_sfx_text(canvas, "SIGMA FROG UNLOCKED!!", BX_OFF + 410, BY_OFF + 220, 1.05, color=(120, 255, 140))
        elif 21.5 < lt < 27.0:
            draw_speech_bubble(canvas, "Time to take my 5 AM discipline to Wall Street.", pepe.x, pepe.y - 305, pepe.x + 20, pepe.y - 415)
        elif 27.0 < lt < 31.8:
            draw_speech_bubble(canvas, "Can I please get off the treadmill... it has been 4 hours...", wojak.x - 20, wojak.y - 285, wojak.x - 130, wojak.y - 385)

        banner = ("ACT III: 5 AM GRINDSET GYM", "Sparkling Water & Cardio Torture") if lt < 3.0 else None

    # --------------------------------------------------------------------------
    # ACT 4 (92s - 124s): WALL STREET MEME EXCHANGE — "$PEPE TO THE MOON!"
    # --------------------------------------------------------------------------
    elif t < 124.0:
        lt = t - 92.0
        canvas = bgs["exchange"].copy()

        sx0, sy0, sx1, sy1 = BX_OFF + 160, BY_OFF + 110, BX_OFF + 1120, BY_OFF + 395
        n_pts = 18
        prog = seg_t(lt, 4.0, 22.0)
        pts_c = []
        for i in range(n_pts):
            px = lerp(sx0 + 15, sx1 - 15, i / (n_pts - 1))
            if i < 7:
                py = sy1 - 35 + math.sin(i * 1.9 + lt) * 14
            else:
                rocket = ((i - 6) / (n_pts - 7)) ** 2.1
                py = lerp(sy1 - 40, sy0 + 20, clamp(rocket * prog * 1.15, 0.0, 1.0))
            pts_c.append([px, py])
        col_line = (90, 255, 120) if prog > 0.1 else (60, 60, 240)
        draw_poly_aa(canvas, np.array(pts_c, dtype=np.float32), None, col_line, 6, False)
        if prog > 0.5:
            cv2.putText(canvas, "+999,420%!!", (sx1 - 310, sy0 + 85), cv2.FONT_HERSHEY_DUPLEX, 1.25, (110, 255, 140), 3, cv2.LINE_AA)

        cv2.rectangle(canvas, (BX_OFF + 520, BY_OFF + 515), (BX_OFF + 760, BY_OFF + 615), (45, 50, 58), -1)
        cv2.rectangle(canvas, (BX_OFF + 550, BY_OFF + 490), (BX_OFF + 635, BY_OFF + 518), (65, 225, 95), -1)
        cv2.putText(canvas, "BUY", (BX_OFF + 568, BY_OFF + 510), cv2.FONT_HERSHEY_DUPLEX, 0.6, (15, 25, 15), 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (BX_OFF + 650, BY_OFF + 490), (BX_OFF + 735, BY_OFF + 518), (55, 65, 235), -1)
        cv2.putText(canvas, "SELL", (BX_OFF + 662, BY_OFF + 510), cv2.FONT_HERSHEY_DUPLEX, 0.6, (245, 245, 245), 2, cv2.LINE_AA)

        pepe = CharPose(x=BX_OFF + 420, y=BY_OFF + 625, scale=1.06, facing=1, expr="smug")
        wojak = CharPose(x=BX_OFF + 880, y=BY_OFF + 625, scale=1.05, facing=-1, expr="stressed", sweat=0.9)

        if lt < 6.0:
            pepe.r_shoulder, pepe.r_elbow, pepe.r_hand_pose = -75, -15, "fist"
            pepe.hip_bob = -abs(math.sin(lt * 10)) * 8
            m, ms = auto_lip_sync(t, True, 0.95)
            pepe.mouth_open, pepe.mouth_shape = m, ms
        elif lt < 18.0:
            pepe.expr = "happy"
            pepe.hip_bob = -abs(math.sin(lt * 7)) * 22
            pepe.l_shoulder, pepe.l_elbow = -140, -10
            pepe.r_shoulder, pepe.r_elbow = -140, -10
            wojak.expr = "scream"
            wojak.veins = 1.0
            shake_amp = 4.5
            speed_lines = 0.7
            for c_i in range(12):
                cx_c = BX_OFF + 120 + ((c_i * 113 + int(lt * 40)) % 1040)
                cy_c = BY_OFF + int(((lt * 260 + c_i * 95) % 680))
                cv2.circle(canvas, (cx_c, cy_c), 16, (50, 210, 248), -1, cv2.LINE_AA)
                cv2.circle(canvas, (cx_c, cy_c), 16, (20, 120, 165), 2, cv2.LINE_AA)
                cv2.putText(canvas, "$", (cx_c - 7, cy_c + 7), cv2.FONT_HERSHEY_DUPLEX, 0.65, (20, 95, 130), 2, cv2.LINE_AA)
        else:
            pepe.expr = "smug"
            pepe.r_shoulder, pepe.r_elbow, pepe.prop_r = -70, -35, "cigar"
            pepe.smoke_phase = t * 0.8
            wojak.expr = "crying"
            wojak.tears = 1.0
            m, _ = auto_lip_sync(t, True, 0.85)
            if lt < 25.0:
                pepe.mouth_open = m
            else:
                wojak.mouth_open = m

        draw_pepe(canvas, pepe)
        draw_wojak(canvas, wojak)

        if 0.8 < lt < 5.5:
            draw_speech_bubble(canvas, "ALL IN WITH MY REMAINING $3!! DIAMOND HANDS!", pepe.x, pepe.y - 310, pepe.x - 40, pepe.y - 430, style="shout")
        elif 6.5 < lt < 12.0:
            draw_sfx_text(canvas, "TO THE MOOOOON!!", BX_OFF + 410, BY_OFF + 225, 1.35, color=(100, 255, 135))
        elif 12.2 < lt < 17.5:
            draw_speech_bubble(canvas, "WAIT I HIT +2%! I BETTER PANIC SELL RIGHT NOW!!", wojak.x, wojak.y - 315, wojak.x + 20, wojak.y - 435, style="shout")
        elif 18.2 < lt < 24.8:
            draw_speech_bubble(canvas, "Bro just turned $3 into $40 million in 12 seconds.", pepe.x + 15, pepe.y - 315, pepe.x - 20, pepe.y - 430)
        elif 25.2 < lt < 31.5:
            draw_speech_bubble(canvas, "WHY DID I SELL FOR A $0.06 PROFIT?!", wojak.x, wojak.y - 315, wojak.x + 10, wojak.y - 435, style="shout")

        banner = ("ACT IV: $PEPE TO THE MOON", "Wall Street Meme Exchange") if lt < 3.0 else None

    # --------------------------------------------------------------------------
    # ACT 5 (124s - 156s): GRAND SHOWROOM PLAZA — "ENTER GIGACHAD"
    # --------------------------------------------------------------------------
    elif t < 156.0:
        lt = t - 124.0
        canvas = bgs["plaza"].copy()

        draw_bugatti(canvas, BX_OFF + 255, BY_OFF + 520, scale=0.86, facing=1, color_main=(40, 118, 226), headlights=True)
        draw_bugatti(canvas, BX_OFF + 1025, BY_OFF + 520, scale=0.86, facing=-1, color_main=(62, 168, 86), color_sec=(28, 82, 42), decal="pepe", headlights=True)

        tate = CharPose(x=BX_OFF + 350, y=BY_OFF + 630, scale=1.02, facing=1, expr="smug", cigar_in_mouth=True, smoke_phase=t * 0.6)
        pepe = CharPose(x=BX_OFF + 930, y=BY_OFF + 630, scale=1.02, facing=-1, expr="smug", prop_r="key")

        if lt < 12.0:
            if lt < 5.5:
                tate.expr = "shocked" if lt > 2.5 else "smug"
                tate.glasses_drop = smoothstep(seg_t(lt, 2.5, 4.0))
                pepe.r_shoulder, pepe.r_elbow = -65, -25
                m, ms = auto_lip_sync(t, True, 0.9)
                pepe.mouth_open, pepe.mouth_shape = m, ms
            else:
                tate.expr = "happy"
                tate.l_shoulder, tate.l_elbow, tate.l_hand_pose = -65, -20, "thumbs_up"
                m, _ = auto_lip_sync(t, True, 0.9)
                tate.mouth_open = m
            draw_top_g(canvas, tate)
            draw_pepe(canvas, pepe)
        else:
            desaturate = smoothstep(seg_t(lt, 12.0, 14.5)) * 0.65
            chad_walk = smoothstep(seg_t(lt, 12.0, 16.5))
            chad_y = lerp(520, 645, chad_walk)
            chad_s = lerp(0.55, 1.15, chad_walk)
            chad = CharPose(x=BX_OFF + 640, y=BY_OFF + chad_y, scale=chad_s, facing=1, aura=1.0)
            if lt < 16.5:
                apply_walk_cycle(chad, lt, speed=6.5, amp=1.0 - chad_walk * 0.5)
            else:
                chad.r_shoulder, chad.r_elbow, chad.r_hand_pose = -32, -55, "fist"
                chad.l_shoulder, chad.l_elbow, chad.l_hand_pose = 25, 25, "open"
                if 17.5 < lt < 28.0:
                    m, _ = auto_lip_sync(t, True, 0.75, speed=8.5)
                    chad.mouth_open = m
                    cam_zoom = 1.0 + 0.1 * smoothstep(seg_t(lt, 17.5, 20.0))

            tate.expr = "shocked"
            tate.glasses_drop = 1.0
            tate.gaze_x = 0.2
            pepe.expr = "monkas"
            pepe.sweat = 0.8

            draw_top_g(canvas, tate)
            draw_pepe(canvas, pepe)
            draw_gigachad(canvas, chad)

        if 0.8 < lt < 5.5:
            draw_speech_bubble(canvas, "FROG-GREEN BUGATTI!! Check the custom hood badge!", pepe.x - 10, pepe.y - 305, pepe.x - 10, pepe.y - 425)
        elif 6.0 < lt < 11.5:
            draw_speech_bubble(canvas, "Okay, respect! Two Bugattis means we rule the planet!", tate.x + 10, tate.y - 315, tate.x + 20, tate.y - 430)
        elif 13.0 < lt < 17.0:
            draw_sfx_text(canvas, "*CAN YOU FEEL MY HEART INTENSIFIES*", BX_OFF + 250, BY_OFF + 150, 0.95, color=(235, 238, 245))
        elif 17.5 < lt < 25.0:
            draw_speech_bubble(canvas, "Cute Italian toys. Real kings drive a paid-off 2003 Toyota Corolla.", BX_OFF + 640, BY_OFF + 290, BX_OFF + 640, BY_OFF + 150, style="chad", max_chars=30)
        elif 25.5 < lt < 31.5:
            draw_speech_bubble(canvas, "WAIT... DOES IT HAVE 300,000 MILES AND ZERO CAR PAYMENTS?!", tate.x + 10, tate.y - 315, tate.x + 60, tate.y - 435, style="shout")

        banner = ("ACT V: DOUBLE BUGATTI SHOWDOWN", "Until the True Sigma Arrives...") if lt < 3.0 else None

    # --------------------------------------------------------------------------
    # ACT 6 (156s - 180s): COASTAL HIGHWAY & YOUTUBE END CARD
    # --------------------------------------------------------------------------
    else:
        lt = t - 156.0
        canvas = bgs["highway"].copy()

        scroll_x = int((lt * 480) % 160)
        for rx in range(-160, BW + 160, 160):
            cv2.rectangle(canvas, (rx - scroll_x, 690), (rx - scroll_x + 85, 704), (80, 225, 250), -1)
        palm_scroll = int((lt * 220) % 420)
        for px in range(-200, BW + 420, 420):
            px_s = px - palm_scroll
            cv2.line(canvas, (px_s, 575), (px_s + 10, 380), (35, 28, 38), 10, cv2.LINE_AA)
            for ang in range(-150, 40, 45):
                r = math.radians(ang)
                cv2.ellipse(canvas, (px_s + 10 + int(math.cos(r)*38), 380 + int(math.sin(r)*18)), (44, 9), ang, 0, 360, (35, 28, 38), -1, cv2.LINE_AA)

        if lt < 17.5:
            draw_bugatti(canvas, BX_OFF + 210, BY_OFF + 545, scale=0.68, facing=1, color_main=(40, 118, 226), headlights=False, broken_smoke=lt * 0.7)
            draw_bugatti(canvas, BX_OFF + 470, BY_OFF + 545, scale=0.68, facing=1, color_main=(62, 168, 86), headlights=False, broken_smoke=(lt + 0.4) * 0.7)

            tate = CharPose(x=BX_OFF + 185, y=BY_OFF + 585, scale=0.72, facing=1, expr="angry", sweat=0.6)
            wojak = CharPose(x=BX_OFF + 345, y=BY_OFF + 585, scale=0.72, facing=1, expr="crying", tears=0.8)
            draw_top_g(canvas, tate)
            draw_wojak(canvas, wojak)

            cx_cor = lerp(680, 960, smoothstep(seg_t(lt, 0.0, 6.0))) + math.sin(lt * 2.2) * 18
            cor_bounce = math.sin(lt * 20) * 1.2
            pepe_roof = CharPose(x=BX_OFF + cx_cor - 24, y=BY_OFF + 650 + cor_bounce, scale=0.72, facing=1, expr="smug", prop_r="coffee", smoke_phase=t * 0.8, legs_visible=False)
            pepe_roof.r_shoulder, pepe_roof.r_elbow = -50, -55
            draw_pepe(canvas, pepe_roof)
            draw_corolla(canvas, BX_OFF + cx_cor, BY_OFF + 635, scale=1.08, facing=1, wheel_rot=lt * 16.0, bounce=cor_bounce)
            chad_drv = CharPose(x=BX_OFF + cx_cor + 18, y=BY_OFF + 676 + cor_bounce, scale=0.25, facing=1, body_visible=False)
            draw_gigachad(canvas, chad_drv)

            if 1.0 < lt < 6.5:
                draw_speech_bubble(canvas, "Wait... why do BOTH Bugattis need a $45,000 oil change already?!", tate.x + 15, tate.y - 230, BX_OFF + 310, BY_OFF + 230, style="shout")
            elif 7.0 < lt < 12.5:
                draw_speech_bubble(canvas, "2003 Corolla never breaks. 40 MPG. See ya boys!", pepe_roof.x, pepe_roof.y - 230, BX_OFF + 880, BY_OFF + 265)
            elif 12.8 < lt < 17.2:
                draw_speech_bubble(canvas, "Wait up! Does the Corolla take sparkling water?!", tate.x + 15, tate.y - 230, BX_OFF + 330, BY_OFF + 240)
        else:
            canvas = make_vertical_gradient(BW, BH, (28, 32, 48), (64, 44, 88))
            pop = ease_out_back(seg_t(lt, 17.5, 18.8))
            bob1 = math.sin(t * 6.0) * 6.0
            bob2 = math.sin(t * 6.0 + 1.2) * 6.0
            draw_pepe(canvas, CharPose(x=BX_OFF + 220, y=BY_OFF + 615, scale=0.95 * pop, facing=1, expr="smug", prop_r="coffee", smoke_phase=t, hip_bob=bob1, blink=auto_blink(t, 0.1)))
            draw_top_g(canvas, CharPose(x=BX_OFF + 490, y=BY_OFF + 615, scale=0.95 * pop, facing=1, expr="smug", cigar_in_mouth=True, smoke_phase=t, hip_bob=bob2, r_shoulder=-55 + math.sin(t*5)*12, r_elbow=-35, r_hand_pose="thumbs_up"))
            draw_gigachad(canvas, CharPose(x=BX_OFF + 780, y=BY_OFF + 615, scale=1.0 * pop, facing=-1, aura=1.0, hip_bob=bob1 * 0.6))
            draw_wojak(canvas, CharPose(x=BX_OFF + 1060, y=BY_OFF + 615, scale=0.95 * pop, facing=-1, expr="smug_mask", l_hand_pose="thumbs_up", l_shoulder=-55 + math.sin(t*7)*14, l_elbow=-30, hip_bob=bob2))

            cv2.rectangle(canvas, (BX_OFF + 220, BY_OFF + 55), (BX_OFF + 1060, BY_OFF + 245), (20, 22, 30), -1)
            cv2.rectangle(canvas, (BX_OFF + 220, BY_OFF + 55), (BX_OFF + 1060, BY_OFF + 245), (65, 225, 255), 4)
            cv2.putText(canvas, "LIKE & SUBSCRIBE!", (BX_OFF + 355, BY_OFF + 135), cv2.FONT_HERSHEY_DUPLEX, 1.55, (65, 225, 255), 3, cv2.LINE_AA)
            cv2.putText(canvas, "Comment which meme wins: Pepe, Top G, Wojak, or Corolla Chad!", (BX_OFF + 255, BY_OFF + 195), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (235, 240, 248), 2, cv2.LINE_AA)

        banner = ("ACT VI: 2003 COROLLA SUPREMACY", "The Ultimate Twist Ending") if lt < 3.0 else None

    # --------------------------------------------------------------------------
    # POST-PROCESSING: CAMERA SHAKE, ZOOM, SPEED LINES & GIGACHAD DESATURATION
    # --------------------------------------------------------------------------
    if desaturate > 0.05:
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        gray3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        canvas = cv2.addWeighted(gray3, desaturate, canvas, 1.0 - desaturate, 0)

    sx_off = math.sin(t * 47.0) * shake_amp
    sy_off = math.cos(t * 53.0) * shake_amp
    crop_w = int(round(1280.0 / cam_zoom))
    crop_h = int(round(720.0 / cam_zoom))
    cx0 = int(clamp(BX_OFF + (1280 - crop_w) * 0.5 + cam_x + sx_off, 0, BW - crop_w))
    cy0 = int(clamp(BY_OFF + (720 - crop_h) * 0.5 + cam_y + sy_off, 0, BH - crop_h))

    frame = canvas[cy0:cy0 + crop_h, cx0:cx0 + crop_w]
    if frame.shape[1] != out_w or frame.shape[0] != out_h:
        frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

    if speed_lines > 0.05:
        draw_speed_lines(frame, speed_lines, t * 4.0)
    if banner is not None:
        draw_banner(frame, banner[0], banner[1])

    return frame


# ==============================================================================
# 7. SYNTHESIZED RETRO CARTOON & SIGMA SOUNDTRACK GENERATOR (PURE NUMPY!)
# ==============================================================================

def generate_soundtrack(wav_path, duration=180.0, sr=22050):
    n_samples = int(duration * sr)
    t = np.linspace(0.0, duration, n_samples, endpoint=False, dtype=np.float32)
    audio = np.zeros(n_samples, dtype=np.float32)

    beat_hz = 2.0
    beat_phase = (t * beat_hz) % 1.0
    kick = np.exp(-beat_phase * 14.0) * np.sin(2 * math.pi * (95.0 - beat_phase * 55.0) * t) * 0.30

    notes = np.where(t < 30, 65.4, np.where(t < 60, 82.4, np.where(t < 92, 98.0, np.where(t < 124, 110.0, np.where(t < 156, 73.4, 87.3)))))
    bass = np.tanh(np.sin(2 * math.pi * notes * t) * 2.2) * 0.16 * (0.6 + 0.4 * (1.0 - beat_phase))
    lead_freq = notes * np.where((t * 4).astype(int) % 4 == 0, 4.0, np.where((t * 4).astype(int) % 4 == 2, 3.0, 5.0))
    lead = np.sin(2 * math.pi * lead_freq * t) * np.exp(-((t * 4.0) % 1.0) * 6.0) * 0.08
    audio += kick + bass + lead

    def add_boom(ts, dur=1.2, amp=0.55):
        i0, i1 = int(ts * sr), min(n_samples, int((ts + dur) * sr))
        if i0 >= n_samples or i1 <= i0:
            return
        lt = np.linspace(0, dur * (i1 - i0) / max(1, int(dur * sr)), i1 - i0, dtype=np.float32)
        audio[i0:i1] += np.sin(2 * math.pi * (68 * np.exp(-lt * 2.5)) * lt) * np.exp(-lt * 3.5) * amp

    for ts in (24.2, 35.5, 60.0, 98.0, 136.0, 156.0):
        add_boom(ts)

    audio = np.clip(audio, -0.92, 0.92)
    pcm = (audio * 32767.0).astype(np.int16)
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


# ==============================================================================
# 8. STORYBOARD GENERATOR & MAIN MP4 RENDERER
# ==============================================================================

def render_storyboards(bgs, out_dir="."):
    """Renders 3 4x4 storyboard sheets (48 key frames across all 180 seconds) without writing any MP4."""
    os.makedirs(out_dir, exist_ok=True)
    batches = [
        ("storyboard_acts_1_2.png", [1.5, 5.5, 10.5, 18.0, 25.5, 29.0, 31.5, 34.5, 36.8, 39.5, 44.5, 50.0, 56.5, 58.8, 61.5, 65.0]),
        ("storyboard_acts_3_4.png", [71.5, 76.5, 83.0, 88.5, 93.0, 96.5, 101.5, 106.5, 111.5, 116.0, 120.5, 123.5, 126.5, 131.5, 135.0, 138.0]),
        ("storyboard_acts_5_6.png", [140.5, 143.5, 148.0, 152.5, 157.5, 160.5, 164.0, 167.5, 171.0, 173.0, 174.5, 176.0, 177.5, 178.5, 179.2, 179.8]),
    ]
    tw, th = 400, 225
    for fname, times in batches:
        sheet = np.full((th * 4, tw * 4, 3), 24, dtype=np.uint8)
        for idx, ts in enumerate(times):
            fr = render_frame(ts, bgs, 1280, 720)
            thumb = cv2.resize(fr, (tw, th), interpolation=cv2.INTER_AREA)
            cv2.rectangle(thumb, (0, 0), (88, 22), (18, 20, 26), -1)
            cv2.putText(thumb, f"t={ts:05.1f}s", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (65, 225, 255), 1, cv2.LINE_AA)
            r, c = divmod(idx, 4)
            sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = thumb
        out_path = os.path.join(out_dir, fname)
        cv2.imwrite(out_path, sheet)
        print(f"Saved storyboard: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Render 3-Minute Meme Cartoon Skit to MP4 using OpenCV")
    parser.add_argument("--out", default="meme_skit_final.mp4", help="Output MP4 filename")
    parser.add_argument("--fps", type=int, default=24, help="Frames per second (default 24)")
    parser.add_argument("--duration", type=float, default=180.0, help="Duration in seconds (default 180)")
    parser.add_argument("--1080p", dest="hd1080", action="store_true", help="Render at 1920x1080")
    parser.add_argument("--fast", action="store_true", help="Fast preview render (960x540 @ 20fps)")
    parser.add_argument("--no-audio", action="store_true", help="Skip synthesized soundtrack muxing")
    parser.add_argument("--storyboard-only", action="store_true", help="Generate PNG storyboards only (no MP4)")
    args = parser.parse_args()

    print("Building cached 6-scene backgrounds...")
    bgs = build_bg_cache()

    if args.storyboard_only:
        t0 = time.time()
        render_storyboards(bgs)
        print(f"Storyboards done in {time.time() - t0:.2f}s!")
        return

    if args.hd1080:
        w, h, fps = 1920, 1080, args.fps
    elif args.fast:
        w, h, fps = 960, 540, 20
    else:
        w, h, fps = 1280, 720, args.fps

    total_frames = int(round(args.duration * fps))
    raw_mp4 = args.out if args.no_audio else "_temp_silent_skit.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(raw_mp4, fourcc, float(fps), (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open cv2.VideoWriter for {raw_mp4}")

    print(f"Rendering {total_frames} frames ({args.duration:.0f}s @ {fps}fps, {w}x{h})...")
    t_start = time.time()
    for i in range(total_frames):
        ts = i / float(fps)
        frame = render_frame(ts, bgs, w, h)
        writer.write(frame)
        if (i + 1) % (fps * 10) == 0 or i + 1 == total_frames:
            elapsed = time.time() - t_start
            cur_fps = (i + 1) / max(1e-3, elapsed)
            eta = (total_frames - i - 1) / max(1e-3, cur_fps)
            print(f"  [{i+1:4d}/{total_frames}] {100*(i+1)/total_frames:5.1f}% | {cur_fps:5.1f} render-fps | ETA {eta:5.1f}s")
    writer.release()

    if not args.no_audio:
        wav_path = "_temp_skit_audio.wav"
        print("Synthesizing retro meme soundtrack + SFX...")
        generate_soundtrack(wav_path, duration=args.duration)
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            print("Muxing audio + H.264 video with ffmpeg...")
            cmd = [ffmpeg_bin, "-y", "-i", raw_mp4, "-i", wav_path, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", args.out]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if res.returncode == 0:
                os.remove(raw_mp4)
                os.remove(wav_path)
                print(f"SUCCESS! Rendered full 3-minute cartoon with audio -> {args.out}")
                return
        if os.path.exists(args.out):
            os.remove(args.out)
        os.rename(raw_mp4, args.out)
        print(f"Saved video -> {args.out} (Also generated {wav_path}; install ffmpeg to mux audio automatically)")
    else:
        print(f"SUCCESS! Rendered video -> {args.out}")


if __name__ == "__main__":
    main()
