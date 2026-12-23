#!/usr/bin/env python3
"""
Learjet 60 (N722BD) — Nov 1, 2026 Palm Beach County, Florida
2D Hand-Sketched Illustrator Cartoon + Interactive Game HUD Animation Generator

Generates a 1280x720 @ 24fps (~65s) MP4 video locally on your machine:
    python learjet_n722bd_story.py

Optional flags:
    --preview     Save a 10-panel storyboard contact sheet PNG only
    --out NAME    Output filename (default: learjet_n722bd_story.mp4)
    --fps 24      Frames per second (default: 24)

Dependencies:
    pip install numpy pillow opencv-python
(Optional: ffmpeg in PATH to automatically mux synthesized sound effects + H.264)
"""

import argparse
import math
import os
import shutil
import subprocess
import sys
import wave

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720


# ==============================================================================
# 1. CROSS-PLATFORM FONT LOADER
# ==============================================================================
def find_font(size=24, bold=True, mono=False):
    candidates = []
    if mono:
        candidates += [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
            "C:/Windows/Fonts/consolab.ttf",
            "C:/Windows/Fonts/lucon.ttf",
            "/System/Library/Fonts/Menlo.ttc",
            "/Library/Fonts/Courier New Bold.ttf",
        ]
    elif bold:
        candidates += [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        ]
    else:
        candidates += [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
        ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


FONTS = {
    "title": find_font(42, bold=True),
    "h1": find_font(30, bold=True),
    "h2": find_font(22, bold=True),
    "hud": find_font(18, bold=True, mono=True),
    "hud_sm": find_font(14, bold=True, mono=True),
    "comic": find_font(19, bold=True),
    "tiny": find_font(13, bold=True),
}


# ==============================================================================
# 2. ILLUSTRATOR INK & WATERCOLOR PALETTE
# ==============================================================================
INK = (28, 24, 22)
INK_SOFT = (65, 58, 52)
PAPER_WARM = (246, 239, 224)
SKY_TOP = (92, 164, 218)
SKY_BOT = (212, 236, 248)
STORM_TOP = (22, 28, 42)
STORM_BOT = (52, 66, 88)
CLOUD_LIGHT = (252, 250, 244)
CLOUD_SHADOW = (196, 210, 224)
STORM_CLOUD = (72, 82, 98)
STORM_DARK = (42, 48, 60)
JET_WHITE = (248, 245, 238)
JET_SHADE = (202, 212, 224)
JET_STRIPE = (216, 62, 54)
JET_GOLD = (232, 146, 44)
GLASS_CYAN = (120, 210, 245)
ALERT_RED = (228, 56, 56)
RADAR_GREEN = (56, 216, 122)
ICE_BLUE = (146, 234, 255)
AMBER = (246, 178, 48)


# ==============================================================================
# 3. SKETCHBOOK PAPER TEXTURE & HAND-DRAWN INK ENGINE
# ==============================================================================
_PAPER_CACHE = {}


def get_paper_bg(mode="warm"):
    if mode in _PAPER_CACHE:
        return _PAPER_CACHE[mode].copy()
    rng = np.random.default_rng(42 if mode == "warm" else 99)
    if mode == "warm":
        base = np.zeros((H, W, 3), dtype=np.float32)
        base[:, :] = PAPER_WARM
        yy = np.linspace(0, 1, H)[:, None, None]
        base = base * (1.0 - 0.05 * yy)
    elif mode == "sky":
        yy = np.linspace(0, 1, H)[:, None, None]
        top = np.array(SKY_TOP, dtype=np.float32)
        bot = np.array(SKY_BOT, dtype=np.float32)
        base = top * (1 - yy) + bot * yy
    elif mode == "storm":
        yy = np.linspace(0, 1, H)[:, None, None]
        top = np.array(STORM_TOP, dtype=np.float32)
        bot = np.array(STORM_BOT, dtype=np.float32)
        base = top * (1 - yy) + bot * yy
    elif mode == "blueprint":
        base = np.zeros((H, W, 3), dtype=np.float32)
        base[:, :] = (24, 42, 68)
        for x in range(0, W, 40):
            base[:, x:x + 1] += 10
        for y in range(0, H, 40):
            base[y:y + 1, :] += 10
    elif mode == "cork":
        base = np.zeros((H, W, 3), dtype=np.float32)
        base[:, :] = (196, 162, 120)
    elif mode == "sunset":
        yy = np.linspace(0, 1, H)[:, None, None]
        top = np.array((46, 54, 92), dtype=np.float32)
        mid = np.array((198, 108, 96), dtype=np.float32)
        bot = np.array((248, 198, 120), dtype=np.float32)
        base = np.where(yy < 0.5, top * (1 - 2 * yy) + mid * (2 * yy),
                        mid * (2 - 2 * yy) + bot * (2 * yy - 1))
    else:
        base = np.full((H, W, 3), 240.0, dtype=np.float32)

    grain = rng.normal(0, 4.5, (H, W, 1)).astype(np.float32)
    xx = np.linspace(-1, 1, W)[None, :, None]
    yy = np.linspace(-1, 1, H)[:, None, None]
    vig = 1.0 - 0.16 * (xx ** 2 + yy ** 2)
    arr = np.clip((base + grain) * vig, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    _PAPER_CACHE[mode] = img
    return img.copy()


def _hash01(a, b):
    n = math.sin(a * 12.9898 + b * 78.233) * 43758.5453
    return n - math.floor(n)


def _boil(frame):
    # 8fps line boil seed for authentic hand-drawn animation feel
    return (frame // 3) * 31 + 7


def wobble_segment(p1, p2, step=18, amp=2.0, seed=0):
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    dist = math.hypot(dx, dy)
    if dist < 2:
        return [p1, p2]
    n = max(2, int(dist / step))
    nx, ny = -dy / dist, dx / dist
    pts = []
    for i in range(n + 1):
        t = i / n
        env = math.sin(t * math.pi)
        w = (_hash01(seed + i * 1.7, dist * 0.13) - 0.5) * 2.0 * amp * (0.35 + 0.65 * env)
        pts.append((x1 + dx * t + nx * w, y1 + dy * t + ny * w))
    return pts


def ink_polyline(draw, pts, color=INK, width=3, amp=1.8, seed=1, pencil_ghost=True):
    if len(pts) < 2:
        return
    all_pts = []
    for i in range(len(pts) - 1):
        seg = wobble_segment(pts[i], pts[i + 1], step=16, amp=amp, seed=seed + i * 17)
        if i > 0:
            seg = seg[1:]
        all_pts.extend(seg)
    if pencil_ghost and width >= 2:
        ghost = [(x + 1.5, y + 1.5) for x, y in all_pts]
        col_g = (min(255, color[0] + 45), min(255, color[1] + 45), min(255, color[2] + 45))
        draw.line(ghost, fill=col_g, width=max(1, width - 1), joint="curve")
    draw.line(all_pts, fill=color, width=width, joint="curve")


def ink_poly(draw, pts, fill=None, outline=INK, width=3, amp=1.8, seed=1,
             hatch=False, hatch_col=(140, 140, 150)):
    if fill is not None:
        draw.polygon(pts, fill=fill)
    if hatch and len(pts) >= 3:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
        r = min(max(xs) - min(xs), max(ys) - min(ys)) * 0.35
        for k in range(-6, 7):
            off = k * 9
            draw.line([(cx - r + off * 0.5, cy + r * 0.5),
                       (cx + r * 0.3 + off * 0.5, cy - r * 0.4)], fill=hatch_col, width=1)
    if outline is not None:
        closed = list(pts) + [pts[0]]
        ink_polyline(draw, closed, color=outline, width=width, amp=amp, seed=seed)


def ink_circle(draw, cx, cy, r, fill=None, outline=INK, width=3, amp=1.6, seed=1, steps=22):
    pts = []
    for i in range(steps):
        a = (2 * math.pi * i) / steps
        rr = r + (_hash01(seed + i, r) - 0.5) * 2.0 * amp
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    ink_poly(draw, pts, fill=fill, outline=outline, width=width, amp=amp * 0.5, seed=seed)


def ink_round_box(draw, x, y, w, h, r=12, fill=None, outline=INK, width=3, amp=1.2, seed=1):
    pts = [
        (x + r, y), (x + w - r, y),
        (x + w, y + r), (x + w, y + h - r),
        (x + w - r, y + h), (x + r, y + h),
        (x, y + h - r), (x, y + r),
    ]
    ink_poly(draw, pts, fill=fill, outline=outline, width=width, amp=amp, seed=seed)


def draw_arrow_head(draw, p_prev, p_tip, color=RADAR_GREEN, size=12):
    dx = p_tip[0] - p_prev[0]
    dy = p_tip[1] - p_prev[1]
    d = max(1e-5, math.hypot(dx, dy))
    ux, uy = dx / d, dy / d
    nx, ny = -uy, ux
    p1 = (p_tip[0] - ux * size + nx * size * 0.55, p_tip[1] - uy * size + ny * size * 0.55)
    p2 = (p_tip[0] - ux * size - nx * size * 0.55, p_tip[1] - uy * size - ny * size * 0.55)
    draw.polygon([p_tip, p1, p2], fill=color)


def rot_pts(pts, cx, cy, angle_deg):
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    return [(cx + x * c - y * s, cy + x * s + y * c) for x, y in pts]


def draw_cloud(draw, cx, cy, scale=1.0, fill=CLOUD_LIGHT, shadow=CLOUD_SHADOW, outline=INK, seed=1):
    lobes = [(-48, 12, 28), (-22, -8, 34), (16, -14, 38), (50, 4, 30), (24, 18, 26), (-16, 18, 26)]
    for dx, dy, r in lobes:
        sx, sy, sr = cx + dx * scale + 4 * scale, cy + dy * scale + 7 * scale, r * scale
        draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=shadow)
    for dx, dy, r in lobes:
        sx, sy, sr = cx + dx * scale, cy + dy * scale, r * scale
        draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=fill)
    outer_pts = [
        (cx - 72 * scale, cy + 16 * scale), (cx - 66 * scale, cy - 10 * scale),
        (cx - 42 * scale, cy - 30 * scale), (cx - 12 * scale, cy - 42 * scale),
        (cx + 22 * scale, cy - 48 * scale), (cx + 52 * scale, cy - 28 * scale),
        (cx + 76 * scale, cy - 4 * scale), (cx + 72 * scale, cy + 22 * scale),
        (cx + 35 * scale, cy + 32 * scale), (cx - 25 * scale, cy + 32 * scale),
        (cx - 68 * scale, cy + 26 * scale),
    ]
    ink_polyline(draw, outer_pts + [outer_pts[0]], color=outline,
                 width=max(2, int(2.5 * scale)), amp=2.2 * scale, seed=seed)


def draw_lightning(draw, x, y1, y2, seed=1, col=(255, 238, 110)):
    pts = [(x, y1)]
    steps = 7
    for i in range(1, steps):
        t = i / steps
        jitter = (((seed * 19 + i * 37) % 50) - 25) * 1.4
        pts.append((x + jitter, y1 + (y2 - y1) * t))
    pts.append((x + 10, y2))
    ink_polyline(draw, pts, color=(255, 255, 220), width=7, amp=1.0, seed=seed, pencil_ghost=False)
    ink_polyline(draw, pts, color=col, width=3, amp=1.0, seed=seed + 1, pencil_ghost=False)


def draw_learjet_60(draw, cx, cy, scale=1.0, pitch_deg=0.0, seed=1,
                    gear_down=False, ice_level=0.0, xray=False, damage_tail=0.0):
    def T(pts):
        scaled = [(x * scale, y * scale) for x, y in pts]
        return rot_pts(scaled, cx, cy, pitch_deg)

    base_fill = (42, 74, 118) if xray else JET_WHITE
    shade_fill = (28, 52, 86) if xray else JET_SHADE
    outline_col = (140, 225, 255) if xray else INK
    stripe_col = (255, 110, 90) if xray else JET_STRIPE

    far_wing = T([(-10, -2), (-52, -26), (-36, -30), (14, -4)])
    ink_poly(draw, far_wing, fill=shade_fill, outline=outline_col, width=max(2, int(2.2 * scale)), seed=seed + 1)

    if gear_down:
        ink_polyline(draw, T([(44, 10), (46, 28)]), color=outline_col, width=max(2, int(3 * scale)), seed=seed + 2)
        ink_circle(draw, *T([(46, 30)])[0], 5 * scale, fill=(60, 60, 65), outline=outline_col, width=2, seed=seed + 3)
        ink_polyline(draw, T([(-8, 12), (-10, 29)]), color=outline_col, width=max(2, int(3 * scale)), seed=seed + 4)
        ink_circle(draw, *T([(-10, 31)])[0], 6 * scale, fill=(60, 60, 65), outline=outline_col, width=2, seed=seed + 5)

    if damage_tail < 0.7:
        vtail = T([(-58, -4), (-86, -46), (-64, -46), (-42, -6)])
        ink_poly(draw, vtail, fill=base_fill, outline=outline_col, width=max(2, int(2.6 * scale)), seed=seed + 6)
        tstripe = T([(-78, -38), (-84, -45), (-65, -45), (-61, -38)])
        ink_poly(draw, tstripe, fill=stripe_col, outline=None, width=1, seed=seed + 7)
        htail = T([(-94, -48), (-56, -48), (-52, -43), (-88, -43)])
        ink_poly(draw, htail, fill=shade_fill, outline=outline_col, width=max(2, int(2.5 * scale)), seed=seed + 8)
    else:
        vtail = T([(-58, -4), (-78, -34), (-58, -34), (-42, -6)])
        ink_poly(draw, vtail, fill=base_fill, outline=outline_col, width=max(2, int(2.6 * scale)), seed=seed + 6)

    fuse_pts = T([
        (78, 4), (62, -6), (38, -14), (-36, -13), (-68, -6), (-74, 2),
        (-62, 10), (-20, 14), (42, 13), (72, 9),
    ])
    ink_poly(draw, fuse_pts, fill=base_fill, outline=outline_col, width=max(2, int(3 * scale)), seed=seed + 9)

    belly = T([(-60, 5), (-20, 13), (42, 12), (68, 7), (40, 6), (-20, 7)])
    ink_poly(draw, belly, fill=shade_fill, outline=None, seed=seed + 10)

    ink_polyline(draw, T([(-56, 2), (48, 2), (64, 5)]), color=stripe_col, width=max(2, int(3.5 * scale)), amp=0.9, seed=seed + 11)
    ink_polyline(draw, T([(-56, 5), (46, 5)]), color=JET_GOLD, width=max(1, int(1.8 * scale)), amp=0.7, seed=seed + 12)

    windshield = T([(58, -1), (42, -11), (26, -11), (34, -1)])
    ink_poly(draw, windshield, fill=GLASS_CYAN, outline=outline_col, width=max(1, int(2 * scale)), seed=seed + 13)

    for wx in [14, 0, -14, -28]:
        win = T([(wx + 4, -5), (wx - 4, -5), (wx - 4, 0), (wx + 4, 0)])
        ink_poly(draw, win, fill=(75, 118, 155), outline=outline_col, width=max(1, int(1.5 * scale)), seed=seed + 20 + wx)

    if xray:
        for rx in range(-50, 50, 14):
            ink_polyline(draw, T([(rx, -10), (rx, 10)]), color=(90, 210, 255),
                         width=1, amp=0.5, seed=seed + rx, pencil_ghost=False)

    eng = T([(-26, -2), (-54, -2), (-56, 8), (-24, 8)])
    ink_poly(draw, eng, fill=shade_fill, outline=outline_col, width=max(2, int(2.4 * scale)), seed=seed + 14)
    intake = T([(-24, -2), (-20, 3), (-24, 8)])
    ink_poly(draw, intake, fill=(45, 50, 60), outline=outline_col, width=2, seed=seed + 15)

    near_wing = T([(10, 6), (-36, 28), (-54, 26), (-18, 4)])
    ink_poly(draw, near_wing, fill=base_fill, outline=outline_col, width=max(2, int(2.6 * scale)), seed=seed + 16)
    winglet = T([(-36, 28), (-48, 15), (-54, 17), (-54, 26)])
    ink_poly(draw, winglet, fill=stripe_col, outline=outline_col, width=max(1, int(2 * scale)), seed=seed + 17)

    if ice_level > 0:
        ice_pts = T([(78, 4), (62, -6), (48, -11), (60, -2), (72, 7)])
        ink_poly(draw, ice_pts, fill=ICE_BLUE, outline=(220, 250, 255), width=2, seed=seed + 18)
        wing_ice = T([(10, 6), (-36, 28), (-42, 24), (2, 4)])
        ink_polyline(draw, wing_ice, color=ICE_BLUE, width=max(2, int(4 * scale * ice_level)), amp=2.2, seed=seed + 19)


def draw_comic_callout(draw, x, y, text, bg=(255, 244, 198), fg=INK, border=INK,
                       tail_dir=None, seed=1, font_key="comic"):
    font = FONTS[font_key]
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 14, 9
    bw, bh = tw + pad_x * 2, th + pad_y * 2
    ink_round_box(draw, x + 4, y + 4, bw, bh, r=10, fill=(30, 28, 28), outline=None, seed=seed)
    ink_round_box(draw, x, y, bw, bh, r=10, fill=bg, outline=border, width=3, seed=seed + 1)
    if tail_dir == "down":
        tpts = [(x + bw * 0.4, y + bh), (x + bw * 0.48, y + bh + 16), (x + bw * 0.58, y + bh)]
        ink_poly(draw, tpts, fill=bg, outline=border, width=2, seed=seed + 2)
        draw.line([(x + bw * 0.4 + 2, y + bh), (x + bw * 0.58 - 2, y + bh)], fill=bg, width=4)
    draw.text((x + pad_x, y + pad_y - 2), text, font=font, fill=fg)


def draw_game_hud(draw, alt_ft, kts, vsi_fpm, phase_idx, radio_txt=None, alert=False, frame=0):
    panel_bg = (42, 16, 22) if alert else (22, 30, 42)
    accent = ALERT_RED if (alert and (frame // 4) % 2 == 0) else (AMBER if alert else RADAR_GREEN)

    # Top-Left: Altimeter
    ink_round_box(draw, 22, 18, 210, 68, r=10, fill=panel_bg, outline=accent, width=3, amp=0.8, seed=101)
    draw.text((34, 24), "ALTITUDE", font=FONTS["hud_sm"], fill=(170, 190, 210))
    draw.text((34, 42), f"{int(alt_ft):,} FT", font=FONTS["h2"], fill=accent)

    # Top-Right: Speed & Vertical Speed
    ink_round_box(draw, W - 265, 18, 243, 68, r=10, fill=panel_bg, outline=accent, width=3, amp=0.8, seed=102)
    draw.text((W - 250, 24), "SPEED", font=FONTS["hud_sm"], fill=(170, 190, 210))
    draw.text((W - 250, 42), f"{int(kts)} KTS", font=FONTS["h2"], fill=accent)
    draw.text((W - 134, 24), "VERT", font=FONTS["hud_sm"], fill=(170, 190, 210))
    v_col = ALERT_RED if vsi_fpm < -4000 else (AMBER if vsi_fpm < -1000 else (235, 245, 255))
    draw.text((W - 134, 42), f"{int(vsi_fpm):+d}", font=FONTS["hud"], fill=v_col)

    # Bottom-Center: Auto-Sized Radio Waveform Bar
    if radio_txt:
        bbox = draw.textbbox((0, 0), radio_txt, font=FONTS["comic"])
        tw = bbox[2] - bbox[0]
        rw = max(500, tw + 124)
        rh = 46
        rx, ry = (W - rw) // 2, H - 96
        ink_round_box(draw, rx, ry, rw, rh, r=10, fill=(20, 24, 34), outline=accent, width=3, amp=0.8, seed=103)
        for i in range(10):
            bh = int(6 + 22 * abs(math.sin(frame * 0.45 + i * 0.9)))
            bx = rx + 18 + i * 7
            draw.rectangle([bx, ry + 23 - bh // 2, bx + 4, ry + 23 + bh // 2], fill=accent)
        draw.text((rx + 100, ry + 11), radio_txt, font=FONTS["comic"], fill=(250, 245, 235))

    # Bottom Chapter Progress Bar (10 Scenes)
    bar_y = H - 30
    bar_x1, bar_x2 = 40, W - 40
    draw.line([(bar_x1, bar_y), (bar_x2, bar_y)], fill=(70, 80, 95), width=5)
    prog_x = bar_x1 + (bar_x2 - bar_x1) * (phase_idx / 9.0)
    draw.line([(bar_x1, bar_y), (prog_x, bar_y)], fill=AMBER if not alert else ALERT_RED, width=5)
    for i in range(10):
        px = bar_x1 + (bar_x2 - bar_x1) * (i / 9.0)
        col = AMBER if i <= phase_idx else (100, 110, 125)
        r = 7 if i == phase_idx else 4
        draw.ellipse([px - r, bar_y - r, px + r, bar_y + r], fill=col, outline=INK, width=2)


# ==============================================================================
# 4. ALL 10 COHESIVE ILLUSTRATED SCENES
# ==============================================================================
def render_scene_0(t, frame):
    img = get_paper_bg("sky")
    draw = ImageDraw.Draw(img)
    s = _boil(frame)

    for i, (bx, by, sc) in enumerate([(220, 170, 0.9), (620, 130, 1.15), (1050, 210, 1.0), (880, 480, 1.25)]):
        cx = (bx - frame * (2.5 + i * 0.6)) % (W + 240) - 120
        draw_cloud(draw, cx, by, scale=sc, seed=s + i * 13)

    mx, my, mw, mh = 42, 120, 390, 450
    ink_round_box(draw, mx + 6, my + 6, mw, mh, r=14, fill=(30, 35, 45), outline=None, seed=1)
    ink_round_box(draw, mx, my, mw, mh, r=14, fill=(246, 238, 218), outline=INK, width=4, seed=2)
    ink_round_box(draw, mx + 14, my + 54, mw - 28, mh - 68, r=8, fill=(176, 218, 236), outline=INK, width=2, seed=3)

    land_us = [
        (mx + 16, my + 56), (mx + 220, my + 56), (mx + 215, my + 150), (mx + 245, my + 180),
        (mx + 268, my + 290), (mx + 282, my + 330), (mx + 264, my + 340), (mx + 240, my + 265),
        (mx + 200, my + 215), (mx + 135, my + 220), (mx + 105, my + 285), (mx + 55, my + 265),
        (mx + 16, my + 200),
    ]
    ink_poly(draw, land_us, fill=(214, 224, 178), outline=INK, width=2, seed=4)
    for bx, by, br in [(mx + 312, my + 325, 10), (mx + 332, my + 342, 8), (mx + 324, my + 365, 7)]:
        ink_circle(draw, bx, by, br, fill=(214, 224, 178), outline=INK, width=2, seed=5)

    p_aus = (mx + 75, my + 165)
    p_fl = (mx + 272, my + 305)
    p_bah = (mx + 325, my + 338)
    ink_polyline(draw, [p_aus, p_fl, p_bah], color=JET_STRIPE, width=4, amp=1.5, seed=s + 9)
    ink_circle(draw, *p_aus, 7, fill=AMBER, outline=INK, width=2, seed=6)
    ink_circle(draw, *p_bah, 7, fill=RADAR_GREEN, outline=INK, width=2, seed=7)
    draw.text((mx + 28, my + 18), "FLIGHT PLAN • N722BD", font=FONTS["h2"], fill=INK)
    draw.text((p_aus[0] - 24, p_aus[1] - 26), "AUSTIN", font=FONTS["tiny"], fill=INK)
    draw.text((p_bah[0] - 68, p_bah[1] + 28), "BAHAMAS", font=FONTS["tiny"], fill=INK)

    if t < 0.7:
        u = t / 0.7
        px = p_aus[0] + (p_fl[0] - p_aus[0]) * u
        py = p_aus[1] + (p_fl[1] - p_aus[1]) * u
    else:
        u = (t - 0.7) / 0.3
        px = p_fl[0] + (p_bah[0] - p_fl[0]) * u
        py = p_fl[1] + (p_bah[1] - p_fl[1]) * u
    ink_circle(draw, px, py, 7, fill=ALERT_RED, outline=(255, 255, 255), width=2, seed=s)

    jx = 620 + t * 280
    jy = 470 - t * 200 + math.sin(frame * 0.25) * 4
    pitch = -22 + t * 8
    for k in range(6):
        ex = jx - 110 - k * 34
        ey = jy + 34 + k * 14 + math.sin(frame * 0.3 + k) * 4
        r = max(4, 16 - k * 2)
        ink_circle(draw, ex, ey, r, fill=(255, 255, 255), outline=CLOUD_SHADOW, width=2, seed=s + k)

    draw_learjet_60(draw, jx, jy, scale=2.1, pitch_deg=pitch, seed=s, gear_down=(t < 0.28))

    draw_comic_callout(draw, 480, 115, "LEARJET 60 • NOV 1, 2026", bg=(255, 232, 140), seed=s + 30, font_key="h1")
    if t > 0.35:
        draw_comic_callout(draw, int(jx - 80), int(jy - 135), "SMOOTH CLIMB TO FL410!",
                           bg=CLOUD_LIGHT, tail_dir="down", seed=s + 31)

    alt = 2000 + t * 39000
    draw_game_hud(draw, alt, 280 + t * 170, +3200 if t < 0.85 else +400, 0,
                  radio_txt="722BD CLEARED FL410 DIRECT BAHAMAS", frame=frame)
    return img


def render_scene_1(t, frame):
    img = get_paper_bg("sky")
    draw = ImageDraw.Draw(img)
    s = _boil(frame)

    draw.rectangle([0, 330, W, H], fill=(82, 134, 178))
    for cx, cy, sc in [(940, 260, 1.5), (1080, 240, 1.8), (820, 285, 1.2)]:
        draw_cloud(draw, cx, cy, scale=sc, fill=(92, 102, 122), shadow=(56, 62, 78), seed=s + cx)

    frame_pts = [(0, 0), (W, 0), (W, 95), (W - 80, 95), (660, 55), (620, 55), (80, 95), (0, 95)]
    ink_poly(draw, frame_pts, fill=(48, 54, 66), outline=INK, width=4, seed=1)
    ink_poly(draw, [(622, 40), (658, 40), (668, 390), (612, 390)], fill=(48, 54, 66), outline=INK, width=4, seed=2)
    ink_poly(draw, [(0, 380), (W, 380), (W, H), (0, H)], fill=(54, 60, 72), outline=INK, width=4, seed=3)
    ink_poly(draw, [(30, 405), (W - 30, 405), (W - 20, 650), (20, 650)], fill=(34, 38, 48), outline=INK, width=3, seed=4)

    for dx in [120, 180, 1090, 1150]:
        ink_circle(draw, dx, 475, 22, fill=(18, 22, 30), outline=(110, 130, 150), width=2, seed=dx)
        draw.arc([dx - 16, 459, dx + 16, 491], start=180, end=360, fill=(90, 190, 240), width=3)

    def draw_pilot(px, py, is_copilot=False):
        ink_round_box(draw, px - 78, py - 115, 156, 220, r=28, fill=(68, 76, 92), outline=INK, width=3, seed=s + 10)
        ink_round_box(draw, px - 50, py - 130, 100, 34, r=14, fill=(84, 92, 110), outline=INK, width=3, seed=s + 9)
        ink_poly(draw, [(px - 88, py + 120), (px - 66, py + 24), (px + 66, py + 24), (px + 88, py + 120)],
                 fill=(242, 242, 246), outline=INK, width=3, seed=s + 11)
        ink_round_box(draw, px - 62, py + 28, 30, 12, r=3, fill=(28, 32, 42), outline=JET_GOLD, width=2, seed=s + 12)
        ink_round_box(draw, px + 32, py + 28, 30, 12, r=3, fill=(28, 32, 42), outline=JET_GOLD, width=2, seed=s + 12)
        ink_poly(draw, [(px - 8, py + 34), (px + 8, py + 34), (px + 12, py + 110), (px - 12, py + 110)],
                 fill=(32, 42, 68), outline=INK, width=2, seed=s + 13)
        skin = (232, 186, 154) if is_copilot else (228, 178, 148)
        ink_circle(draw, px, py - 28, 44, fill=skin, outline=INK, width=3, seed=s + 14)
        if is_copilot:
            ink_poly(draw, [(px - 46, py - 34), (px - 36, py - 72), (px + 12, py - 78),
                            (px + 46, py - 52), (px + 44, py - 18), (px + 24, py - 44), (px - 22, py - 44)],
                     fill=(54, 34, 24), outline=INK, width=3, seed=s + 15)
            ink_poly(draw, [(px + 36, py - 45), (px + 72, py - 25), (px + 64, py + 10), (px + 38, py - 20)],
                     fill=(54, 34, 24), outline=INK, width=3, seed=s + 16)
        else:
            ink_poly(draw, [(px - 44, py - 34), (px - 30, py - 72), (px + 28, py - 72),
                            (px + 44, py - 36), (px + 20, py - 52), (px - 20, py - 52)],
                     fill=(92, 92, 98), outline=INK, width=3, seed=s + 15)
        for ex in [px - 16, px + 14]:
            ink_circle(draw, ex, py - 28, 7, fill=(255, 255, 255), outline=INK, width=2, seed=s + 17)
            ink_circle(draw, ex + 2, py - 28, 3, fill=INK, outline=None, seed=s + 18)
        ink_polyline(draw, [(px - 46, py - 28), (px - 42, py - 74), (px, py - 82),
                            (px + 42, py - 74), (px + 46, py - 28)], color=INK, width=6, seed=s + 19)
        ink_round_box(draw, px - 54, py - 42, 16, 30, r=6, fill=(38, 42, 48), outline=INK, width=2, seed=s + 20)
        ink_polyline(draw, [(px - 44, py - 18), (px - 10, py - 6)], color=INK, width=3, seed=s + 21)
        ink_polyline(draw, [(px - 38, py + 72), (px - 38, py + 95), (px + 38, py + 95), (px + 38, py + 72)],
                     color=(28, 30, 36), width=8, seed=s + 22)

    draw_pilot(310, 420, is_copilot=False)
    draw_pilot(970, 420, is_copilot=True)

    rx, ry, rw, rh = 510, 420, 260, 210
    ink_round_box(draw, rx, ry, rw, rh, r=12, fill=(14, 26, 22), outline=(120, 140, 160), width=4, seed=s + 30)
    cx, cy = rx + rw // 2, ry + rh - 24
    for rr in [50, 100, 145]:
        draw.arc([cx - rr, cy - rr, cx + rr, cy + rr], start=210, end=330, fill=(35, 110, 65), width=2)
    ink_circle(draw, cx + 28, cy - 108, 28, fill=(50, 190, 80), outline=None, seed=s + 31)
    ink_circle(draw, cx + 32, cy - 112, 18, fill=AMBER, outline=None, seed=s + 32)
    ink_circle(draw, cx + 34, cy - 114, 9, fill=ALERT_RED, outline=None, seed=s + 33)
    ang = math.radians(-90 + 45 * math.sin(frame * 0.14))
    draw.line([(cx, cy), (cx + 150 * math.cos(ang), cy + 150 * math.sin(ang))], fill=RADAR_GREEN, width=3)
    draw.text((rx + 14, ry + 8), "WX RADAR • 40 NM", font=FONTS["hud_sm"], fill=RADAR_GREEN)

    draw_comic_callout(draw, 115, 125, "CAPT. JEFFREY (55)", bg=(220, 236, 250), tail_dir="down", seed=s + 40)
    draw_comic_callout(draw, 805, 125, "CO-PILOT NATHALIA (20)", bg=(255, 228, 210), tail_dir="down", seed=s + 41)
    if t > 0.35:
        draw_comic_callout(draw, 540, 325, "CELL AHEAD!", bg=(255, 225, 130), border=ALERT_RED, tail_dir="down", seed=s + 42)

    draw_game_hud(draw, 41000, 448, 0, 1, radio_txt="STORM CELLS BUILDING OVER SOUTH FL", frame=frame)
    return img


def render_scene_2(t, frame):
    img = get_paper_bg("storm")
    draw = ImageDraw.Draw(img)
    s = _boil(frame)

    levels = [(140, "45,000 FT"), (240, "41,000 FT (SAFE TOP)"), (380, "35,000 FT (DESCENT)"), (540, "20,000 FT")]
    for ly, lbl in levels:
        ink_polyline(draw, [(40, ly), (W - 40, ly)], color=(70, 92, 122), width=2, amp=0.5, seed=ly, pencil_ghost=False)
        draw.text((48, ly - 22), lbl, font=FONTS["hud_sm"], fill=(160, 195, 230))

    storm_top_y = 390 - t * 255
    storm_x = 920
    anvil_pts = [
        (storm_x - 130, 650), (storm_x - 110, storm_top_y + 70),
        (storm_x - 210, storm_top_y + 40), (storm_x - 180, storm_top_y),
        (storm_x + 190, storm_top_y), (storm_x + 220, storm_top_y + 45),
        (storm_x + 120, storm_top_y + 80), (storm_x + 140, 650),
    ]
    ink_poly(draw, anvil_pts, fill=(58, 66, 84), outline=(140, 165, 200), width=3,
             seed=s + 1, hatch=True, hatch_col=(36, 42, 56))
    core_pts = [
        (storm_x - 55, 650), (storm_x - 45, storm_top_y + 90),
        (storm_x + 55, storm_top_y + 90), (storm_x + 65, 650),
    ]
    ink_poly(draw, core_pts, fill=(138, 42, 54), outline=AMBER, width=2, seed=s + 2)

    for ay in range(int(storm_top_y + 110), 560, 75):
        off = (frame * 5) % 75
        yy = ay - off
        ink_polyline(draw, [(storm_x, yy + 24), (storm_x, yy), (storm_x - 10, yy + 10)], color=AMBER, width=3, seed=s + ay)
        ink_polyline(draw, [(storm_x, yy), (storm_x + 10, yy + 10)], color=AMBER, width=3, seed=s + ay + 1)

    if (frame % 9) < 3:
        draw_lightning(draw, storm_x - 30, storm_top_y + 80, 560, seed=s + 5)

    jx = 180 + t * 500
    jy = 240 + min(1.0, t * 1.4) * 140
    ink_polyline(draw, [(120, 240), (380, 240), (540, 380), (jx, jy)], color=RADAR_GREEN, width=4, amp=1.0, seed=s + 8)

    for rr in [110, 180, 250]:
        draw.arc([jx + 40 - rr, jy - rr, jx + 40 + rr, jy + rr], start=-24, end=24, fill=AMBER, width=3)
    draw.line([(jx + 55, jy), (jx + 305, jy - 100)], fill=AMBER, width=2)
    draw.line([(jx + 55, jy), (jx + 305, jy + 100)], fill=AMBER, width=2)
    draw.text((storm_x - 46, 365), "BLIND", font=FONTS["hud_sm"], fill=(255, 220, 180))
    draw.text((storm_x - 46, 385), "CORE!", font=FONTS["hud_sm"], fill=(255, 220, 180))

    draw_learjet_60(draw, jx, jy, scale=1.35, pitch_deg=(10 if t < 0.6 else 0), seed=s + 10)

    draw_comic_callout(draw, 470, 98, "STORM GREW +12,000 FT IN 8 MIN!", bg=(255, 224, 130), border=ALERT_RED, seed=s + 20)
    draw_comic_callout(draw, int(jx - 110), int(jy + 58), "DESCENDED TO 35,000 FT", bg=(210, 235, 255), seed=s + 21)

    alt = 41000 - min(1.0, t * 1.3) * 6000
    draw_game_hud(draw, alt, 430, -1500 if t < 0.7 else 0, 2,
                  radio_txt="REQUESTING CLIMB TO FL370...", frame=frame)
    return img


def render_scene_3(t, frame):
    img = get_paper_bg("storm")
    draw = ImageDraw.Draw(img)
    s = _boil(frame)

    sx = int(math.sin(frame * 1.9) * 8)
    sy = int(math.cos(frame * 2.3) * 10)

    for i in range(28):
        rx = (i * 53 + frame * 18) % W
        ry = (i * 89 + frame * 32) % H
        draw.line([(rx, ry), (rx - 28, ry + 42)], fill=(130, 170, 210), width=2)

    draw_cloud(draw, 260 + sx, 220 + sy, scale=1.5, fill=STORM_CLOUD, shadow=STORM_DARK, seed=s + 1)
    if (frame % 7) < 2:
        draw_lightning(draw, 220, 110, 560, seed=s + 2)
    jy = 370 + math.sin(frame * 0.55) * 48 + sy
    jpitch = math.sin(frame * 0.48) * 18
    draw_learjet_60(draw, 300 + sx, jy, scale=1.75, pitch_deg=jpitch, seed=s + 3, ice_level=min(1.0, t * 1.4))

    ink_polyline(draw, [(105, 290), (105, 450)], color=AMBER, width=4, seed=s + 4)
    draw_arrow_head(draw, (105, 320), (105, 285), color=AMBER, size=12)
    draw_arrow_head(draw, (105, 420), (105, 455), color=AMBER, size=12)
    draw_comic_callout(draw, 50, 215, "+/- 700 FT TURBULENCE!", bg=(255, 210, 120), border=ALERT_RED, seed=s + 5)

    lx, ly, lr = 930, 360, 232
    ink_circle(draw, lx + 6, ly + 6, lr, fill=(15, 20, 30), outline=None, seed=s + 6)
    ink_circle(draw, lx, ly, lr, fill=(24, 42, 64), outline=ICE_BLUE, width=5, seed=s + 7)
    ink_polyline(draw, [(310 + sx, jy + 22), (lx - lr + 15, ly)], color=ICE_BLUE, width=3, seed=s + 8)

    foil = [
        (lx - 125, ly + 10), (lx - 105, ly - 32), (lx - 30, ly - 44), (lx + 135, ly + 6),
        (lx + 40, ly + 26), (lx - 80, ly + 28),
    ]
    ink_poly(draw, foil, fill=(215, 222, 232), outline=INK, width=4, seed=s + 9)
    ink_polyline(draw, [(lx - 70, ly - 24), (lx - 70, ly + 22)], color=(110, 120, 135), width=3, seed=s + 10)

    for i in range(10):
        dx = lx - 210 + ((frame * 14 + i * 35) % 95)
        dy = ly - 35 + (i % 5) * 18
        ink_circle(draw, dx, dy, 5, fill=ICE_BLUE, outline=(255, 255, 255), width=1, seed=s + i)

    ice_build = 0.3 + 0.7 * t
    ice_cap = [
        (lx - 125 - 22 * ice_build, ly + 16), (lx - 135 - 12 * ice_build, ly - 4),
        (lx - 115 - 16 * ice_build, ly - 26), (lx - 92, ly - 40),
        (lx - 58, ly - 42), (lx - 94, ly - 22), (lx - 115, ly + 10), (lx - 84, ly + 26),
    ]
    ink_poly(draw, ice_cap, fill=ICE_BLUE, outline=(235, 255, 255), width=3, seed=s + 11)

    for k, off_y in enumerate([-62, -34, 44]):
        pts = []
        for step in range(10):
            ax = lx - 170 + step * 37
            ay = ly + off_y
            if step > 4 and off_y < 0:
                ay -= math.sin(frame * 0.6 + step * 1.4 + k) * 26 * (0.4 + t)
            pts.append((ax, ay))
        col = ALERT_RED if (off_y < 0 and t > 0.3) else RADAR_GREEN
        ink_polyline(draw, pts, color=col, width=3, amp=1.5, seed=s + 20 + k)
        draw_arrow_head(draw, pts[-2], pts[-1], color=col, size=11)

    draw_comic_callout(draw, lx - 155, ly - 215, "WING ZOOM: -47°C CLEAR ICE", bg=ICE_BLUE, seed=s + 30)
    draw_comic_callout(draw, lx - 125, ly + 145, "AIRFLOW SEPARATES -> LIFT LOST!", bg=(255, 200, 200), border=ALERT_RED, seed=s + 31)

    draw_game_hud(draw, 35400, 395, +700 if sy < 0 else -700, 3,
                  radio_txt="\"WE'VE GOT TURBULENCE, WE'VE GOT ICE\"", alert=True, frame=frame)
    return img


def render_scene_4(t, frame):
    img = get_paper_bg("blueprint")
    draw = ImageDraw.Draw(img)
    s = _boil(frame)

    draw_comic_callout(draw, 345, 98, "HIGH-ALTITUDE TRAP: COFFIN CORNER", bg=(255, 232, 140), seed=s + 1, font_key="h1")

    gx, gy, gw, gh = 200, 175, 880, 425
    ink_round_box(draw, gx, gy, gw, gh, r=14, fill=(16, 28, 46), outline=(120, 200, 255), width=3, seed=s + 2)

    stall_pts = [(gx + 35, gy + gh - 20), (gx + 165, gy + 260), (gx + 390, gy + 55), (gx + 35, gy + 55)]
    ink_poly(draw, stall_pts, fill=(48, 92, 156), outline=ICE_BLUE, width=4,
             seed=s + 3, hatch=True, hatch_col=(80, 150, 210))

    over_pts = [(gx + gw - 35, gy + gh - 20), (gx + gw - 165, gy + 260), (gx + 490, gy + 55), (gx + gw - 35, gy + 55)]
    ink_poly(draw, over_pts, fill=(146, 38, 46), outline=ALERT_RED, width=4,
             seed=s + 4, hatch=True, hatch_col=(210, 70, 70))

    draw.polygon([(gx + 402, gy + 70), (gx + 478, gy + 70), (gx + gw - 185, gy + 260), (gx + 185, gy + 260)],
                 outline=RADAR_GREEN, width=2)

    draw.text((gx + 55, gy + 145), "TOO SLOW", font=FONTS["h1"], fill=ICE_BLUE)
    draw.text((gx + 55, gy + 185), "STALL ZONE", font=FONTS["comic"], fill=(210, 240, 255))
    draw.text((gx + gw - 215, gy + 145), "TOO FAST", font=FONTS["h1"], fill=(255, 160, 160))
    draw.text((gx + gw - 215, gy + 185), "OVERSPEED", font=FONTS["comic"], fill=(255, 200, 200))
    draw.text((gx + 355, gy + 340), "SAFE CORRIDOR", font=FONTS["h2"], fill=RADAR_GREEN)

    if t < 0.55:
        u = t / 0.55
        jx = gx + 440 - u * 45 + math.sin(frame * 0.7) * 12
        jy = gy + 240 - u * 145
        jpitch = -8
        badge = "CLIMBING IN THIN AIR"
        bcol = AMBER
        bx, by = int(jx - 115), int(jy - 85)
    else:
        u = (t - 0.55) / 0.45
        jx = gx + 395 + u * 110
        jy = gy + 95 + u * 190
        jpitch = 48 * min(1.0, u * 1.5)
        badge = "STALL -> NOSE DROPS!"
        bcol = ALERT_RED
        bx, by = int(jx - 135), int(jy - 85)

    draw_learjet_60(draw, jx, jy, scale=0.95, pitch_deg=jpitch, seed=s + 5, ice_level=0.7)
    draw_comic_callout(draw, bx, by, badge, bg=(255, 230, 160), border=bcol, seed=s + 6)

    draw_game_hud(draw, 35400 - max(0, (t - 0.55) * 6000), 340 + max(0, (t - 0.55) * 180),
                  -8000 if t > 0.65 else +1200, 4,
                  radio_txt="7 SEC LATER: VERTICAL RATE FLIPS!", alert=(t > 0.5), frame=frame)
    return img


def render_scene_5(t, frame):
    img = get_paper_bg("storm")
    draw = ImageDraw.Draw(img)
    s = _boil(frame)

    sx = int(math.sin(frame * 2.7) * (6 + 8 * t))
    sy = int(math.cos(frame * 3.1) * (6 + 8 * t))

    hy = 680 - t * 210 + sy
    horiz_pts = rot_pts([(-900, 0), (900, 0), (900, 900), (-900, 900)], W // 2, hy, -28)
    ink_poly(draw, horiz_pts, fill=(44, 62, 54), outline=(110, 140, 120), width=3, seed=s + 1)

    for i in range(6):
        cx = 140 + (i * 210) + sx
        cy = (780 - ((frame * 26 + i * 160) % 900))
        draw_cloud(draw, cx, cy, scale=0.85 + (i % 3) * 0.25, fill=(84, 94, 112), shadow=(48, 56, 70), seed=s + i)

    cx0, cy0 = 610 + sx, 360 + sy
    for i in range(28):
        ang = (2 * math.pi * i) / 28 + (frame % 3) * 0.04
        r1 = 230 + ((i * 37 + frame * 19) % 120)
        r2 = 760
        p1 = (cx0 + r1 * math.cos(ang), cy0 + r1 * math.sin(ang))
        p2 = (cx0 + r2 * math.cos(ang), cy0 + r2 * math.sin(ang))
        col = (255, 160, 140) if i % 4 == 0 else (180, 205, 235)
        draw.line([p1, p2], fill=col, width=2 if i % 3 else 4)

    jx, jy = 590 + sx, 345 + sy
    for k in range(3):
        off = k * 14
        ink_polyline(draw, [(jx + 40 - off, jy + 80 - off), (jx + 85, jy + 100), (jx + 105 - off, jy + 35 - off)],
                     color=(255, 220, 200), width=3, seed=s + 10 + k)
    draw_learjet_60(draw, jx, jy, scale=2.15, pitch_deg=62 + math.sin(frame * 0.8) * 4, seed=s + 15, ice_level=0.4)

    gx, gy, gr = 175, 340, 105
    ink_circle(draw, gx, gy, gr, fill=(20, 24, 34), outline=ALERT_RED, width=5, seed=s + 20)
    draw.arc([gx - 82, gy - 82, gx + 82, gy + 82], start=135, end=360, fill=RADAR_GREEN, width=10)
    draw.arc([gx - 82, gy - 82, gx + 82, gy + 82], start=360, end=405, fill=ALERT_RED, width=12)
    n_ang = math.radians(28 + math.sin(frame * 1.9) * 9)
    draw.line([(gx, gy), (gx + 76 * math.cos(n_ang), gy + 76 * math.sin(n_ang))], fill=ALERT_RED, width=5)
    ink_circle(draw, gx, gy, 10, fill=(240, 240, 240), outline=INK, width=2, seed=s + 21)
    draw.text((gx - 48, gy + 36), "OVERSPEED!", font=FONTS["hud_sm"], fill=ALERT_RED)

    draw_comic_callout(draw, 770, 165, "20,000 FT/MIN DIVE!", bg=ALERT_RED, fg=(255, 255, 255),
                       border=(255, 230, 120), seed=s + 30, font_key="h1")
    draw_comic_callout(draw, 780, 240, "-27,000 FT IN 60 SEC", bg=(255, 232, 180), border=ALERT_RED, seed=s + 31)

    alt = max(4500, 34000 - t * 26000)
    draw_game_hud(draw, alt, 510 + t * 85, -20000, 5,
                  radio_txt="\"MAYDAY! OVERSPEED! 20,000 FT/MIN!\"", alert=True, frame=frame)
    return img


def render_scene_6(t, frame):
    img = get_paper_bg("blueprint")
    draw = ImageDraw.Draw(img)
    s = _boil(frame)

    draw_comic_callout(draw, 330, 96, "STRUCTURAL OVERLOAD: TAIL BREAKUP",
                       bg=(255, 224, 130), border=ALERT_RED, seed=s + 1, font_key="h1")

    jx, jy = 665, 420
    vib = math.sin(frame * 2.2) * (10 if t < 0.55 else 2)
    snap = (t >= 0.55)
    draw_learjet_60(draw, jx, jy + vib * 0.3, scale=2.5, pitch_deg=16, seed=s + 2,
                    xray=True, damage_tail=(1.0 if snap else 0.0))

    tail_x, tail_y = 485, 300
    arrow_scale = 0.6 + 0.8 * min(1.0, t * 1.4)
    for ay_off in [-30, 0, 30]:
        ax1 = tail_x + 150
        ax2 = tail_x + 150 - 120 * arrow_scale
        ay = tail_y + ay_off
        ink_polyline(draw, [(ax1, ay), (ax2, ay)], color=ALERT_RED, width=5, seed=s + ay_off)
        ink_poly(draw, [(ax2, ay), (ax2 + 16, ay - 9), (ax2 + 16, ay + 9)], fill=ALERT_RED, outline=None, seed=s + ay_off + 1)

    ink_round_box(draw, 45, 200, 290, 122, r=12, fill=(16, 30, 50), outline=AMBER, width=3, seed=s + 10)
    draw.text((62, 214), "AIR LOAD: q = 0.5 * p * v^2", font=FONTS["hud"], fill=AMBER)
    draw.text((62, 248), "2x SPEED  = 4x AIR FORCE!", font=FONTS["hud_sm"], fill=(220, 240, 255))
    draw.text((62, 278), "DENSER LOWER AIR -> SNAP!", font=FONTS["hud_sm"], fill=ALERT_RED)

    if snap:
        u = (t - 0.55) / 0.45
        for k, (dx, dy, rot) in enumerate([(-35, -35, -25), (-85, 10, 42), (-55, -65, 85)]):
            px = tail_x + dx * (0.2 + u * 1.3)
            py = tail_y + dy * (0.2 + u * 1.2)
            frag = rot_pts([(-22, -7), (20, -8), (15, 7), (-16, 6)], px, py, rot + u * 90)
            ink_poly(draw, frag, fill=(248, 245, 238), outline=ALERT_RED, width=3, seed=s + 20 + k)
        draw_comic_callout(draw, 405, 178, "SNAP! LEFT ELEVATOR GONE!", bg=ALERT_RED, fg=(255, 255, 255), seed=s + 30)
    else:
        draw_comic_callout(draw, 420, 178, "EXTREME TAIL FLUTTER!", bg=AMBER, seed=s + 30)

    ix, iy, iw, ih = 960, 210, 280, 270
    ink_round_box(draw, ix, iy, iw, ih, r=12, fill=(18, 32, 52), outline=(120, 200, 255), width=3, seed=s + 40)
    draw.text((ix + 20, iy + 14), "PITCH CONTROL", font=FONTS["h2"], fill=(220, 240, 255))
    ycx, ycy = ix + 140, iy + 125
    ink_polyline(draw, [(ycx - 52, ycy - 25), (ycx - 52, ycy + 10), (ycx + 52, ycy + 10), (ycx + 52, ycy - 25)],
                 color=(225, 230, 240), width=9, seed=s + 41)
    ink_circle(draw, ycx, ycy + 10, 16, fill=(70, 80, 95), outline=(225, 230, 240), width=3, seed=s + 42)
    ink_polyline(draw, [(ycx, ycy + 30), (ycx, ycy + 75)], color=RADAR_GREEN if not snap else ALERT_RED, width=4, seed=s + 43)
    if snap:
        ink_polyline(draw, [(ycx - 18, ycy + 58), (ycx + 18, ycy + 92)], color=ALERT_RED, width=6, seed=s + 44)
        ink_polyline(draw, [(ycx + 18, ycy + 58), (ycx - 18, ycy + 92)], color=ALERT_RED, width=6, seed=s + 45)
        draw.text((ix + 32, iy + 230), "NO PITCH RECOVERY!", font=FONTS["hud"], fill=ALERT_RED)
    else:
        draw.text((ix + 50, iy + 230), "PULLING FULL UP!", font=FONTS["hud"], fill=AMBER)

    draw_game_hud(draw, 11200 - t * 6500, 560, -20000, 6,
                  radio_txt="PARTS FOUND 1.3 TO 3.8 MILES FROM SITE", alert=True, frame=frame)
    return img


def render_scene_7(t, frame):
    img = get_paper_bg("storm")
    draw = ImageDraw.Draw(img)
    s = _boil(frame)

    for i in range(32):
        rx = (i * 47 + frame * 14) % W
        ry = (i * 83 + frame * 28) % 520
        draw.line([(rx, ry), (rx - 18, ry + 34)], fill=(120, 150, 185), width=2)

    for cx in [180, 480, 780, 1080]:
        draw_cloud(draw, cx, 130, scale=1.6, fill=STORM_CLOUD, shadow=STORM_DARK, seed=s + cx)

    draw.rectangle([0, 460, W, H], fill=(42, 54, 48))
    ink_poly(draw, [(0, 540), (W, 500), (W, H), (0, H)], fill=(54, 58, 66), outline=INK, width=3, seed=s + 1)
    for rx in range(40, W, 110):
        ink_polyline(draw, [(rx, 615 - rx * 0.02), (rx + 55, 613 - rx * 0.02)], color=AMBER, width=5, seed=s + rx)

    def draw_palm(px, py, h, lean):
        trunk = [(px, py), (px + lean * 0.5, py - h * 0.5), (px + lean, py - h)]
        ink_polyline(draw, trunk, color=(86, 66, 46), width=9, seed=s + px)
        tx, ty = px + lean, py - h
        for a_deg in [-150, -110, -40, 10, 45]:
            ang = math.radians(a_deg + math.sin(frame * 0.2 + px) * 6)
            frond = [(tx, ty), (tx + 38 * math.cos(ang), ty + 24 * math.sin(ang) - 8),
                     (tx + 68 * math.cos(ang), ty + 34 * math.sin(ang) + 8)]
            ink_polyline(draw, frond, color=(48, 98, 56), width=6, seed=s + px + a_deg)

    for px, py, h in [(130, 530, 175), (270, 515, 145), (1030, 505, 165), (1170, 520, 185)]:
        draw_palm(px, py, h, lean=22 + math.sin(frame * 0.18) * 6)

    car_x, car_y = 260, 575
    ink_poly(draw, [(car_x + 95, car_y + 12), (car_x + 270, car_y - 12), (car_x + 270, car_y + 38)],
             fill=(255, 240, 160), outline=None, seed=s + 5)
    ink_round_box(draw, car_x, car_y, 105, 34, r=10, fill=(210, 72, 68), outline=INK, width=3, seed=s + 6)
    ink_poly(draw, [(car_x + 18, car_y), (car_x + 35, car_y - 22), (car_x + 75, car_y - 22), (car_x + 88, car_y)],
             fill=(180, 215, 235), outline=INK, width=3, seed=s + 7)
    ink_circle(draw, car_x + 22, car_y + 34, 11, fill=(38, 40, 45), outline=INK, width=3, seed=s + 8)
    ink_circle(draw, car_x + 82, car_y + 34, 11, fill=(38, 40, 45), outline=INK, width=3, seed=s + 9)

    imp_x, imp_y = 780, 470
    if t < 0.45:
        u = t / 0.45
        jx = 690 + u * 90
        jy = 135 + u * 320
        draw_learjet_60(draw, jx, jy, scale=0.85, pitch_deg=78, seed=s + 10)
    else:
        u = (t - 0.45) / 0.55
        glow_r = 25 + 45 * math.sin(min(1.0, u * 2) * math.pi * 0.5)
        ink_circle(draw, imp_x, imp_y, glow_r, fill=AMBER, outline=ALERT_RED, width=3, seed=s + 11)
        for k in range(6):
            sy_p = imp_y - k * 38 * u - 18
            sx_p = imp_x + math.sin(frame * 0.15 + k) * 14
            sr = 22 + k * 10 * u
            ink_circle(draw, sx_p, sy_p, sr, fill=(52, 54, 62), outline=INK, width=2, seed=s + 20 + k)

    draw_comic_callout(draw, 545, 115, "GREENACRES, FL • NOV 1, 12:49 PM", bg=(245, 236, 215), seed=s + 30)
    draw_game_hud(draw, max(0, 3500 * (1 - min(1.0, t / 0.45))), 520 if t < 0.45 else 0,
                  -20000 if t < 0.45 else 0, 7,
                  radio_txt="\"WE'RE OUT OF TIME.\"", alert=True, frame=frame)
    return img


def render_scene_8(t, frame):
    img = get_paper_bg("cork")
    draw = ImageDraw.Draw(img)
    s = _boil(frame)

    ink_round_box(draw, 18, 95, W - 36, H - 145, r=10, fill=None, outline=(92, 58, 34), width=14, seed=1)
    draw_comic_callout(draw, 395, 102, "NTSB INVESTIGATION: THE CLUES", bg=(255, 240, 185), seed=s + 1, font_key="h1")

    cards = [
        (70, 195, 270, 290, "1. TAIL DEBRIS", "1.3 - 3.8 MI BACK"),
        (370, 215, 265, 275, "2. STORM RADAR", "+12,000 FT IN 8 MIN"),
        (665, 190, 270, 295, "3. BLACK BOX (CVR)", "RECOVERED NOV 9"),
        (965, 210, 250, 280, "4. KEY QUESTION", "SEQUENCE OF EVENTS"),
    ]
    pins = [(c[0] + c[2] // 2, c[1] + 12) for c in cards]
    ink_polyline(draw, pins, color=ALERT_RED, width=3, amp=2.5, seed=s + 2, pencil_ghost=False)

    for idx, (cx, cy, cw, ch, title, sub) in enumerate(cards):
        ink_round_box(draw, cx + 6, cy + 6, cw, ch, r=8, fill=(90, 68, 46), outline=None, seed=s + idx)
        ink_round_box(draw, cx, cy, cw, ch, r=8, fill=(250, 245, 232), outline=INK, width=3, seed=s + 10 + idx)
        ink_circle(draw, cx + cw // 2, cy + 12, 9, fill=ALERT_RED, outline=INK, width=2, seed=s + 20 + idx)
        draw.text((cx + 16, cy + 30), title, font=FONTS["h2"], fill=INK)
        draw.text((cx + 16, cy + ch - 36), sub, font=FONTS["hud_sm"], fill=JET_STRIPE)

        if idx == 0:
            ink_polyline(draw, [(cx + 35, cy + 190), (cx + 230, cy + 100)], color=(80, 120, 180), width=3, seed=s + 30)
            for fx, fy in [(cx + 60, cy + 178), (cx + 95, cy + 162), (cx + 135, cy + 144)]:
                draw.text((fx - 6, fy - 12), "X", font=FONTS["h2"], fill=ALERT_RED)
            ink_circle(draw, cx + 225, cy + 102, 10, fill=AMBER, outline=INK, width=2, seed=s + 31)
        elif idx == 1:
            for b_i, bh in enumerate([35, 65, 95, 130]):
                bx = cx + 40 + b_i * 48
                ink_round_box(draw, bx, cy + 215 - bh, 30, bh, r=4,
                              fill=(180, 60, 65) if b_i >= 2 else AMBER, outline=INK, width=2, seed=s + 40 + b_i)
        elif idx == 2:
            ink_round_box(draw, cx + 68, cy + 75, 134, 86, r=8, fill=(242, 118, 34), outline=INK, width=3, seed=s + 50)
            draw.text((cx + 88, cy + 106), "CVR REC", font=FONTS["hud"], fill=(255, 255, 255))
            for b_i in range(14):
                bh = int(8 + 26 * abs(math.sin(frame * 0.35 + b_i * 0.7)))
                bx = cx + 38 + b_i * 14
                draw.rectangle([bx, cy + 205 - bh // 2, bx + 7, cy + 205 + bh // 2], fill=RADAR_GREEN)
        elif idx == 3:
            ink_polyline(draw, [(cx + 125, cy + 90), (cx + 125, cy + 200)], color=INK, width=4, seed=s + 60)
            tilt = math.sin(frame * 0.12) * 14
            ink_polyline(draw, [(cx + 50, cy + 125 + tilt), (cx + 200, cy + 125 - tilt)], color=INK, width=4, seed=s + 61)
            ink_circle(draw, cx + 50, cy + 155 + tilt, 22, fill=ICE_BLUE, outline=INK, width=2, seed=s + 62)
            ink_circle(draw, cx + 200, cy + 155 - tilt, 22, fill=(255, 190, 170), outline=INK, width=2, seed=s + 63)
            draw.text((cx + 34, cy + 148 + tilt), "ICE", font=FONTS["tiny"], fill=INK)
            draw.text((cx + 181, cy + 148 - tilt), "TAIL", font=FONTS["tiny"], fill=INK)

    draw_game_hud(draw, 0, 0, 0, 8, radio_txt="ACTIVE NTSB LAB ANALYSIS • WASHINGTON DC", frame=frame)
    return img


def render_scene_9(t, frame):
    img = get_paper_bg("sunset")
    draw = ImageDraw.Draw(img)
    s = _boil(frame)

    badges = [
        (65, "20 NM RULE", "GIVE STORMS WIDE SPACE", AMBER),
        (465, "RAPID CELLS", "GROW FASTER THAN RADAR", (255, 195, 165)),
        (865, "HIGH ALTITUDE", "ICE + COFFIN CORNER", ICE_BLUE),
    ]
    for idx, (bx, h1, h2, col) in enumerate(badges):
        if t > idx * 0.10:
            ink_round_box(draw, bx + 5, 110, 350, 118, r=14, fill=(35, 30, 45), outline=None, seed=s + idx)
            ink_round_box(draw, bx, 105, 350, 118, r=14, fill=col, outline=INK, width=3, seed=s + 10 + idx)
            draw.text((bx + 22, 122), h1, font=FONTS["h1"], fill=INK)
            draw.text((bx + 22, 168), h2, font=FONTS["hud"], fill=INK_SOFT)

    for cx, cy, sc in [(200, 480, 1.3), (640, 510, 1.5), (1060, 470, 1.3)]:
        draw_cloud(draw, cx - frame * 0.5, cy, scale=sc, fill=(252, 224, 186), shadow=(218, 162, 134), seed=s + cx)

    jx = 360 + t * 520
    jy = 400 - t * 100
    draw_learjet_60(draw, jx, jy, scale=1.55, pitch_deg=-10, seed=s + 50)

    tbw, tbh = 940, 106
    tbx, tby = (W - tbw) // 2, 540
    ink_round_box(draw, tbx, tby, tbw, tbh, r=16, fill=(28, 32, 46), outline=JET_GOLD, width=3, seed=s + 60)
    t1 = "IN MEMORY OF ALL 9 LIVES ABOARD N722BD"
    t2 = "CO-PILOT NATHALIA FILGUEIRAS (20) • BRAVE TO THE FINAL SECOND"
    b1 = draw.textbbox((0, 0), t1, font=FONTS["h1"])
    b2 = draw.textbbox((0, 0), t2, font=FONTS["hud"])
    draw.text((tbx + (tbw - (b1[2] - b1[0])) // 2, tby + 16), t1, font=FONTS["h1"], fill=(255, 238, 195))
    draw.text((tbx + (tbw - (b2[2] - b2[0])) // 2, tby + 62), t2, font=FONTS["hud"], fill=JET_GOLD)

    draw_game_hud(draw, 41000, 440, +500, 9, radio_txt=None, frame=frame)
    return img


SCENES = [
    ("Takeoff & Route", 6.0, render_scene_0),
    ("Cockpit Crew & Radar", 6.0, render_scene_1),
    ("Growing Storm Trap", 6.5, render_scene_2),
    ("-47C Clear Ice & Lift", 7.0, render_scene_3),
    ("Coffin Corner Squeeze", 6.5, render_scene_4),
    ("20,000 ft/min Dive", 7.0, render_scene_5),
    ("X-Ray Tail Overload", 7.0, render_scene_6),
    ("Greenacres Ground View", 6.0, render_scene_7),
    ("NTSB Investigation", 6.5, render_scene_8),
    ("Lessons & Tribute", 6.5, render_scene_9),
]


# ==============================================================================
# 5. PROCEDURAL SOUNDTRACK & SFX GENERATOR (ZERO EXTERNAL DEPS!)
# ==============================================================================
def generate_audio_wav(wav_path, fps=24):
    sr = 22050
    total_dur = sum(d for _, d, _ in SCENES)
    n_samples = int(total_dur * sr)
    t_arr = np.linspace(0, total_dur, n_samples, endpoint=False)
    rng = np.random.default_rng(123)

    audio = np.zeros(n_samples, dtype=np.float32)

    starts = []
    cur = 0.0
    for _, d, _ in SCENES:
        starts.append((cur, cur + d))
        cur += d

    # 1. Jet turbine hum (scenes 0..7)
    end_flight = starts[7][1]
    flight_mask = (t_arr < end_flight).astype(np.float32)
    hum = 0.06 * np.sin(2 * np.pi * 110 * t_arr) + 0.03 * np.sin(2 * np.pi * 220 * t_arr)
    audio += hum * flight_mask

    # 2. Radar sweeps (scene 1)
    s1_0, s1_1 = starts[1]
    for pt in np.arange(s1_0 + 0.4, s1_1, 1.4):
        idx = int(pt * sr)
        L = int(0.18 * sr)
        if idx + L < n_samples:
            env = np.exp(-np.linspace(0, 6, L))
            audio[idx:idx + L] += 0.16 * np.sin(2 * np.pi * 1240 * np.linspace(0, 0.18, L)) * env

    # 3. Storm thunder & turbulence rumble (scenes 2..5)
    s2_0, s5_1 = starts[2][0], starts[5][1]
    storm_m = ((t_arr >= s2_0) & (t_arr < s5_1)).astype(np.float32)
    noise = rng.normal(0, 1, n_samples).astype(np.float32)
    kernel = np.ones(45, dtype=np.float32) / 45.0
    rumble = np.convolve(noise, kernel, mode="same") * 0.45
    audio += rumble * storm_m

    # 4. Cockpit Master Warning / Overspeed Clacker (scenes 5..6)
    s5_0, s6_1 = starts[5][0], starts[6][1]
    for pt in np.arange(s5_0, s6_1, 0.45):
        idx = int(pt * sr)
        L = int(0.14 * sr)
        if idx + L < n_samples:
            tt = np.linspace(0, 0.14, L)
            tone = 0.18 * (np.sin(2 * np.pi * 880 * tt) + 0.6 * np.sin(2 * np.pi * 660 * tt))
            audio[idx:idx + L] += tone * np.hanning(L)

    # 5. Tail Snap Crack (middle of scene 6)
    snap_t = starts[6][0] + (starts[6][1] - starts[6][0]) * 0.55
    idx = int(snap_t * sr)
    L = int(0.35 * sr)
    if idx + L < n_samples:
        crack = rng.normal(0, 1, L) * np.exp(-np.linspace(0, 12, L)) * 0.65
        audio[idx:idx + L] += crack

    # 6. Solemn warm tribute chord (scene 9)
    s9_0, s9_1 = starts[9]
    idx0, idx1 = int(s9_0 * sr), min(n_samples, int(s9_1 * sr))
    tt = np.linspace(0, (idx1 - idx0) / sr, idx1 - idx0)
    chord = (np.sin(2 * np.pi * 220 * tt) + 0.7 * np.sin(2 * np.pi * 277.18 * tt) +
             0.6 * np.sin(2 * np.pi * 329.63 * tt)) * 0.08
    fade = np.minimum(1.0, tt / 1.0) * np.minimum(1.0, ((idx1 - idx0) / sr - tt) / 1.0)
    audio[idx0:idx1] += chord * np.maximum(0, fade)

    audio = np.clip(audio, -0.92, 0.92)
    pcm = (audio * 32767).astype(np.int16)
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


# ==============================================================================
# 6. STORYBOARD & MP4 RENDER PIPELINE
# ==============================================================================
def render_preview_sheet(out_png="storyboard_preview.png"):
    cols, rows = 2, 5
    sheet = Image.new("RGB", (cols * 640, rows * 360), (20, 20, 24))
    for i, (name, dur, fn) in enumerate(SCENES):
        im = fn(0.68, i * 150 + 40).resize((640, 360), Image.Resampling.LANCZOS)
        r, c = divmod(i, cols)
        sheet.paste(im, (c * 640, r * 360))
    sheet.save(out_png)
    print(f"Saved 10-scene storyboard preview -> {out_png}")


def render_mp4(out_mp4="learjet_n722bd_story.mp4", fps=24):
    total_frames = sum(max(1, int(round(dur * fps))) for _, dur, _ in SCENES)
    temp_mp4 = out_mp4 + ".silent.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(temp_mp4, fourcc, fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError("Could not open OpenCV VideoWriter for MP4.")

    print(f"Rendering {len(SCENES)} scenes ({total_frames} frames @ {fps} fps) -> {out_mp4}")
    global_frame = 0
    prev_last = None
    trans_frames = min(8, max(2, fps // 3))

    for s_idx, (name, dur, fn) in enumerate(SCENES):
        n_f = max(1, int(round(dur * fps)))
        print(f"  [{s_idx + 1}/{len(SCENES)}] {name} ({n_f} frames)...")
        for f in range(n_f):
            t = f / max(1, n_f - 1)
            pil_img = fn(t, global_frame)
            if prev_last is not None and f < trans_frames:
                alpha = (f + 1) / (trans_frames + 1)
                pil_img = Image.blend(prev_last, pil_img, alpha)
            bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            writer.write(bgr)
            if f == n_f - 1:
                prev_last = pil_img
            global_frame += 1

    writer.release()

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        wav_path = out_mp4 + ".sfx.wav"
        try:
            print("Synthesizing procedural aviation SFX & muxing via ffmpeg...")
            generate_audio_wav(wav_path, fps=fps)
            cmd = [
                ffmpeg_bin, "-y", "-i", temp_mp4, "-i", wav_path,
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                "-c:a", "aac", "-b:a", "160k", "-shortest", out_mp4
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            os.remove(temp_mp4)
            os.remove(wav_path)
            print(f"DONE! Video with audio saved -> {out_mp4}")
            return
        except Exception as e:
            print(f"ffmpeg mux skipped ({e}); keeping silent MP4.")
            if os.path.exists(wav_path):
                os.remove(wav_path)

    os.replace(temp_mp4, out_mp4)
    print(f"DONE! Video saved -> {out_mp4}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Learjet 60 N722BD 2D Cartoon Animation Generator")
    parser.add_argument("--preview", action="store_true", help="Render 10-scene storyboard PNG only")
    parser.add_argument("--out", default="learjet_n722bd_story.mp4", help="Output MP4 path")
    parser.add_argument("--fps", type=int, default=24, help="Frames per second")
    args = parser.parse_args()

    if args.preview:
        render_preview_sheet()
    else:
        render_mp4(out_mp4=args.out, fps=args.fps)
