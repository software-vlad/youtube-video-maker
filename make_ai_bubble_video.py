#!/usr/bin/env python3
"""
MS Paint Finance Monkey — 2026 AI Bubble YouTube Video Generator (macOS)
=======================================================================
Generates a full ~3.8-minute 1080p animated YouTube explainer video in the viral
"Primate Economics / WSB MS Paint Monkey" style, complete with:
  - Hand-drawn MS Paint Cartoon Monkey with 9 poses, 10 moods, 5 outfits & line-boil
  - Animated GIF-style loops (Banana Circular Economy, Bubble Pump & POP, Rocket Crash)
  - Auto-downloaded Google Fonts (Bangers + Comic Neue) with OS fallbacks
  - Default macOS TTS (`say`) narration + real audio-amplitude lip-sync
  - Procedural NumPy sound effects (boom, cash ding, bubble pop, crash, UI tick)
  - Highlighted word-synced bottom YouTube captions + camera zoom/snap/shake

Usage on macOS:
  pip install pillow numpy
  brew install ffmpeg
  python3 make_ai_bubble_video.py                # Build full ~3.8 min 1080p MP4
  python3 make_ai_bubble_video.py --storyboard   # Render poses sheet, storyboard PNG & GIFs only
  python3 make_ai_bubble_video.py --fast         # Faster 18fps ultrafast preview MP4
  python3 make_ai_bubble_video.py --voice Daniel # Optional specific macOS voice
"""

import argparse
import math
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------- CONFIGURATION ----------------

W, H = 1920, 1080
SR = 44100
OUTLINE = (16, 16, 16)

GOOGLE_FONTS = {
    "display": (
        "Bangers-Regular.ttf",
        "https://raw.githubusercontent.com/google/fonts/main/ofl/bangers/Bangers-Regular.ttf",
    ),
    "body": (
        "ComicNeue-Bold.ttf",
        "https://raw.githubusercontent.com/google/fonts/main/ofl/comicneue/ComicNeue-Bold.ttf",
    ),
}

FALLBACK_FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Comic Sans MS.ttf",
    "/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf",
    "/System/Library/Fonts/Supplemental/Impact.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]

_FONT_PATHS = {}
_FONT_CACHE = {}


def ensure_fonts(asset_dir: Path, allow_download: bool = True):
    font_dir = asset_dir / "fonts"
    font_dir.mkdir(parents=True, exist_ok=True)
    for role, (fname, url) in GOOGLE_FONTS.items():
        fpath = font_dir / fname
        if not fpath.exists() and allow_download:
            try:
                print(f"[Fonts] Downloading {fname} from Google Fonts...")
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=12) as resp:
                    data = resp.read()
                if len(data) > 20_000:
                    fpath.write_bytes(data)
            except Exception as e:
                print(f"[Fonts] Could not download {fname} ({e}); using fallback font.")
        if fpath.exists() and fpath.stat().st_size > 20_000:
            try:
                ImageFont.truetype(str(fpath), 32)
                _FONT_PATHS[role] = str(fpath)
                continue
            except Exception:
                pass
        for cand in FALLBACK_FONT_CANDIDATES:
            if os.path.exists(cand):
                try:
                    ImageFont.truetype(cand, 32)
                    _FONT_PATHS[role] = cand
                    break
                except Exception:
                    continue


def get_font(size: int, role: str = "body"):
    sz = max(10, int(size))
    key = (role, sz)
    if key not in _FONT_CACHE:
        path = _FONT_PATHS.get(role) or _FONT_PATHS.get("body")
        if path:
            _FONT_CACHE[key] = ImageFont.truetype(path, sz)
        else:
            _FONT_CACHE[key] = ImageFont.load_default()
    return _FONT_CACHE[key]


# ---------------- MS PAINT DRAWING PRIMITIVES ----------------

def catmull_rom_spline(points, n_points=8, closed=False):
    pts = list(points)
    if len(pts) < 3:
        return pts
    if closed:
        pts = [pts[-1]] + pts + [pts[0], pts[1]]
    else:
        pts = [pts[0]] + pts + [pts[-1]]
    out = []
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        for j in range(n_points):
            t = j / float(n_points)
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                (2 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
            )
            out.append((x, y))
    if not closed:
        out.append(pts[-2])
    return out


def jitter_pts(pts, amp=1.3, seed=0):
    if amp <= 0:
        return pts
    rng = random.Random(seed)
    return [(x + rng.uniform(-amp, amp), y + rng.uniform(-amp, amp)) for (x, y) in pts]


def draw_thick_polyline(draw, pts, color=OUTLINE, width=6, closed=False):
    if len(pts) < 2:
        return
    p = list(pts)
    if closed:
        p.append(p[0])
    w = max(1, int(round(width)))
    draw.line(p, fill=color, width=w, joint="curve")
    if not closed and w >= 4:
        r = w / 2.0
        for x, y in (p[0], p[-1]):
            draw.ellipse((x - r, y - r, x + r, y + r), fill=color)


def paint_poly(
    draw,
    ctrl_pts,
    fill,
    outline=OUTLINE,
    width=6,
    closed=True,
    steps=7,
    jitter=1.1,
    seed=0,
    spline=True,
):
    pts = catmull_rom_spline(ctrl_pts, n_points=steps, closed=closed) if spline else list(ctrl_pts)
    pts = jitter_pts(pts, amp=jitter, seed=seed)
    if fill is not None and closed:
        draw.polygon(pts, fill=fill)
    if outline is not None and width > 0:
        draw_thick_polyline(draw, pts, color=outline, width=width, closed=closed)
    return pts


def oval_pts(cx, cy, rx, ry, n=10, rot=0.0):
    cr, sr = math.cos(rot), math.sin(rot)
    pts = []
    for i in range(n):
        a = 2 * math.pi * i / n
        lx, ly = rx * math.cos(a), ry * math.sin(a)
        pts.append((cx + lx * cr - ly * sr, cy + lx * sr + ly * cr))
    return pts


def draw_paint_box(draw, box, fill=(255, 255, 255), outline=OUTLINE, width=5, jitter=1.4, seed=0):
    x0, y0, x1, y1 = box
    pts = [
        (x0, y0), ((x0 + x1) / 2, y0), (x1, y0),
        (x1, (y0 + y1) / 2), (x1, y1), ((x0 + x1) / 2, y1),
        (x0, y1), (x0, (y0 + y1) / 2),
    ]
    paint_poly(draw, pts, fill=fill, outline=outline, width=width, spline=False, jitter=jitter, seed=seed)


def draw_arrow(draw, p1, p2, color=(220, 38, 38), width=8, head=24):
    draw_thick_polyline(draw, [p1, p2], color=color, width=width)
    ang = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    a1 = ang + math.pi * 0.80
    a2 = ang - math.pi * 0.80
    h1 = (p2[0] + head * math.cos(a1), p2[1] + head * math.sin(a1))
    h2 = (p2[0] + head * math.cos(a2), p2[1] + head * math.sin(a2))
    draw.polygon([p2, h1, h2], fill=color)


def draw_text_outlined(draw, pos, text, font, fill=(255, 255, 255), stroke_fill=OUTLINE, stroke_width=5, anchor="lt"):
    draw.text(pos, text, font=font, fill=fill, stroke_fill=stroke_fill, stroke_width=stroke_width, anchor=anchor)


# ---------------- PROPS ----------------

def draw_banana(draw, cx, cy, scale=1.0, angle=0.0, width=5, seed=0):
    pts_local = [
        (-48, -28), (-34, 6), (-8, 28), (24, 24), (50, -4),
        (56, -18), (44, -22), (24, 4), (-4, 8), (-28, -10), (-40, -32),
    ]
    ca, sa = math.cos(angle), math.sin(angle)
    def xf(pt):
        px, py = pt[0] * scale, pt[1] * scale
        return (cx + px * ca - py * sa, cy + px * sa + py * ca)
    pts = [xf(p) for p in pts_local]
    paint_poly(draw, pts, fill=(255, 224, 48), width=max(2, int(width * scale)), steps=5, jitter=0.8 * scale, seed=seed)
    stem = [xf((-40, -32)), xf((-50, -38)), xf((-53, -31)), xf((-48, -26))]
    paint_poly(draw, stem, fill=(102, 62, 30), width=max(2, int(width * 0.7 * scale)), steps=3, jitter=0.4 * scale, seed=seed + 1)
    tip = xf((53, -12))
    r = max(2, 4 * scale)
    draw.ellipse((tip[0] - r, tip[1] - r, tip[0] + r, tip[1] + r), fill=(90, 55, 25))


def draw_tinfoil_hat(draw, hx, hy, s=1.0, width=5, seed=0):
    w = max(2, int(width * s))
    cone = [
        (hx - 76 * s, hy - 56 * s),
        (hx - 50 * s, hy - 92 * s),
        (hx - 18 * s, hy - 128 * s),
        (hx + 2 * s,  hy - 156 * s),
        (hx + 24 * s, hy - 124 * s),
        (hx + 56 * s, hy - 90 * s),
        (hx + 78 * s, hy - 54 * s),
        (hx + 34 * s, hy - 66 * s),
        (hx - 4 * s,  hy - 60 * s),
        (hx - 44 * s, hy - 68 * s),
    ]
    paint_poly(draw, cone, fill=(205, 214, 224), width=w, spline=False, jitter=2.2 * s, seed=seed)
    paint_poly(draw, [(hx - 44 * s, hy - 68 * s), (hx - 14 * s, hy - 116 * s), (hx + 5 * s, hy - 60 * s)], fill=(170, 182, 196), width=max(2, int(3 * s)), spline=False, jitter=1.2 * s, seed=seed + 3)
    paint_poly(draw, [(hx + 5 * s, hy - 60 * s), (hx + 22 * s, hy - 118 * s), (hx + 52 * s, hy - 80 * s)], fill=(232, 238, 245), width=max(2, int(3 * s)), spline=False, jitter=1.2 * s, seed=seed + 4)
    ant = [(hx + 2 * s, hy - 156 * s), (hx - 9 * s, hy - 172 * s), (hx + 12 * s, hy - 185 * s), (hx - 5 * s, hy - 198 * s), (hx + 4 * s, hy - 208 * s)]
    draw_thick_polyline(draw, ant, color=(40, 40, 40), width=max(2, int(4 * s)))
    draw.ellipse((hx + 4 * s - 6 * s, hy - 208 * s - 6 * s, hx + 4 * s + 6 * s, hy - 208 * s + 6 * s), fill=(255, 55, 55), outline=OUTLINE, width=max(2, int(3 * s)))


def draw_clown_wig(draw, hx, hy, s=1.0, width=5, seed=0):
    w = max(2, int(width * s))
    puffs = [
        (-85, -45, 34, (255, 59, 48)),
        (-75, -82, 32, (255, 160, 20)),
        (-42, -105, 32, (255, 220, 30)),
        (0, -112, 34, (45, 200, 85)),
        (45, -104, 32, (40, 150, 255)),
        (78, -80, 32, (165, 70, 240)),
        (86, -42, 34, (255, 75, 165)),
    ]
    for dx, dy, r, col in puffs:
        paint_poly(draw, oval_pts(hx + dx * s, hy + dy * s, r * s, r * 0.92 * s, n=8), fill=col, width=w, steps=4, jitter=1.5 * s, seed=seed + int(dx))


# ---------------- MS PAINT MONKEY CHARACTER RENDERER ----------------

def draw_monkey(
    draw, x, y, scale=1.0,
    pose="host", mood="normal", outfit="casual",
    mouth=0.0, blink=False, look=(0.0, 0.0),
    t=0.0, facing=1, seed=1, draw_legs=True, boil_fps=6,
):
    s = scale
    w = max(2, int(round(6 * s)))
    boil_seed = seed * 100 + (int(t * boil_fps) % 3)

    FUR = (130, 78, 42)
    TAN = (238, 198, 154)
    SUIT_BLACK = (34, 38, 46)
    SHIRT_WHITE = (245, 246, 250)
    TIE_RED = (225, 38, 38)
    LEATHER = (28, 28, 32)

    bob_y = -abs(math.sin(t * 14.0)) * (5.5 * mouth) * s
    shake_x = math.sin(t * 58.0) * (5.0 * s) if mood in ("panicked", "tinfoil") else 0.0
    shake_y = math.cos(t * 47.0) * (3.0 * s) if mood == "panicked" else 0.0
    if pose == "pump":
        bob_y += math.sin(t * 10.0) * 10.0 * s

    cx = x + shake_x
    cy = y + bob_y + shake_y

    def fx(dx):
        return cx + dx * s * facing

    def fy(dy):
        return cy + dy * s

    # 1) Wagging Tail
    wag = math.sin(t * 3.8 + seed) * 18.0
    tail_pts = [
        (fx(-42), fy(85)), (fx(-95), fy(95 + wag * 0.4)),
        (fx(-135), fy(52 + wag * 0.8)), (fx(-120), fy(5 + wag)), (fx(-148), fy(-10 + wag * 1.1)),
    ]
    paint_poly(draw, tail_pts, fill=None, outline=OUTLINE, width=max(4, int(18 * s)), closed=False, steps=7, jitter=0.9 * s, seed=boil_seed + 1)
    paint_poly(draw, tail_pts, fill=None, outline=FUR, width=max(2, int(9 * s)), closed=False, steps=7, jitter=0.9 * s, seed=boil_seed + 1)

    # 2) Legs & Feet
    if draw_legs and pose != "desk":
        for side in (-1, 1):
            lx = fx(side * 38)
            leg_col = SUIT_BLACK if outfit == "suit" else FUR
            leg_pts = [(lx - 14 * s * facing, fy(98)), (lx - 18 * s * facing, fy(155)), (lx + 14 * s * facing, fy(155)), (lx + 14 * s * facing, fy(98))]
            paint_poly(draw, leg_pts, fill=leg_col, width=w, steps=4, jitter=0.8 * s, seed=boil_seed + 10 + side)
            foot_col = (30, 30, 35) if outfit == "suit" else TAN
            paint_poly(draw, oval_pts(lx + side * 8 * s * facing, fy(162), 26 * s, 13 * s, n=8), fill=foot_col, width=w, steps=4, jitter=0.7 * s, seed=boil_seed + 15 + side)

    # 3) Torso & Outfit
    torso_ctrl = [
        (fx(-55), fy(10)), (fx(0), fy(-5)), (fx(55), fy(10)),
        (fx(66), fy(72)), (fx(46), fy(112)), (fx(0), fy(118)),
        (fx(-46), fy(112)), (fx(-66), fy(72)),
    ]
    torso_fill = SUIT_BLACK if outfit == "suit" else (LEATHER if outfit == "jensen" else ((55, 60, 72) if outfit == "shady" else FUR))
    paint_poly(draw, torso_ctrl, fill=torso_fill, width=w, steps=6, jitter=1.0 * s, seed=boil_seed + 20)

    if outfit in ("casual", "retail"):
        paint_poly(draw, oval_pts(fx(0), fy(64), 38 * s, 42 * s, n=10), fill=TAN, width=max(2, int(4 * s)), steps=4, jitter=0.8 * s, seed=boil_seed + 21)
    elif outfit == "suit":
        paint_poly(draw, [(fx(-22), fy(4)), (fx(22), fy(4)), (fx(0), fy(68))], fill=SHIRT_WHITE, width=max(2, int(4 * s)), spline=False)
        paint_poly(draw, [(fx(-6), fy(10)), (fx(6), fy(10)), (fx(10), fy(62)), (fx(0), fy(82)), (fx(-10), fy(62))], fill=TIE_RED, width=max(2, int(3 * s)), spline=False)
        draw_thick_polyline(draw, [(fx(-24), fy(5)), (fx(-32), fy(35)), (fx(-8), fy(65))], color=(75, 82, 95), width=max(2, int(3 * s)))
        draw_thick_polyline(draw, [(fx(24), fy(5)), (fx(32), fy(35)), (fx(8), fy(65))], color=(75, 82, 95), width=max(2, int(3 * s)))
    elif outfit == "jensen":
        draw_thick_polyline(draw, [(fx(0), fy(6)), (fx(0), fy(112))], color=(190, 195, 205), width=max(2, int(4 * s)))
        paint_poly(draw, [(fx(-28), fy(4)), (fx(-38), fy(30)), (fx(-8), fy(26))], fill=(48, 48, 54), width=max(2, int(3 * s)), spline=False)
        paint_poly(draw, [(fx(28), fy(4)), (fx(38), fy(30)), (fx(8), fy(26))], fill=(48, 48, 54), width=max(2, int(3 * s)), spline=False)

    # 4) Arms & Props
    arm_col = torso_fill if outfit in ("suit", "jensen", "shady") else FUR

    def draw_arm_segment(pts, hand_pos, prop=None, fingers=False):
        paint_poly(draw, pts, fill=None, outline=OUTLINE, width=max(5, int(25 * s)), closed=False, steps=5, jitter=0.6 * s, seed=boil_seed + 30)
        paint_poly(draw, pts, fill=None, outline=arm_col, width=max(3, int(14 * s)), closed=False, steps=5, jitter=0.6 * s, seed=boil_seed + 30)
        hx_p, hy_p = hand_pos
        paint_poly(draw, oval_pts(hx_p, hy_p, 16 * s, 14 * s, n=8), fill=TAN, width=max(2, int(4 * s)), steps=4, jitter=0.6 * s, seed=boil_seed + 31)
        if fingers:
            for ang_off in (-0.5, 0.0, 0.5):
                fx2 = hx_p + math.sin(ang_off) * 14 * s
                fy2 = hy_p - math.cos(ang_off) * 18 * s
                draw_thick_polyline(draw, [(hx_p, hy_p - 8 * s), (fx2, fy2)], color=OUTLINE, width=max(2, int(3 * s)))
        if prop == "pointer":
            p2 = (hx_p + 135 * s * facing, hy_p - 115 * s)
            draw_thick_polyline(draw, [(hx_p - 15 * s * facing, hy_p + 15 * s), p2], color=(160, 105, 50), width=max(2, int(5 * s)))
            draw.ellipse((p2[0] - 5 * s, p2[1] - 5 * s, p2[0] + 5 * s, p2[1] + 5 * s), fill=(235, 60, 50), outline=OUTLINE, width=2)
        elif prop == "banana":
            draw_banana(draw, hx_p + 20 * s * facing, hy_p - 28 * s, scale=0.70 * s, angle=-0.3 * facing, width=5, seed=boil_seed + 32)

    wave = math.sin(t * 7.0) * 14.0 if mouth > 0.1 else math.sin(t * 2.5) * 4.0
    if pose == "host":
        draw_arm_segment([(fx(-50), fy(22)), (fx(-74), fy(58)), (fx(-58), fy(88))], (fx(-58), fy(88)))
        draw_arm_segment([(fx(52), fy(22)), (fx(92), fy(30 + wave * 0.4)), (fx(112), fy(-5 + wave))], (fx(112), fy(-5 + wave)), prop="pointer")
    elif pose == "point_right":
        draw_arm_segment([(fx(-50), fy(22)), (fx(-70), fy(64)), (fx(-52), fy(92))], (fx(-52), fy(92)))
        draw_arm_segment([(fx(52), fy(22)), (fx(104), fy(16)), (fx(145), fy(8 + wave * 0.5))], (fx(145), fy(8 + wave * 0.5)))
    elif pose == "point_up":
        draw_arm_segment([(fx(-50), fy(22)), (fx(-74), fy(62)), (fx(-54), fy(90))], (fx(-54), fy(90)))
        draw_arm_segment([(fx(52), fy(22)), (fx(105), fy(-12)), (fx(116), fy(-78 + wave * 0.4))], (fx(116), fy(-78 + wave * 0.4)), fingers=True)
    elif pose == "hold_banana":
        draw_arm_segment([(fx(-50), fy(22)), (fx(-74), fy(58)), (fx(-54), fy(88))], (fx(-54), fy(88)))
        draw_arm_segment([(fx(52), fy(22)), (fx(98), fy(44)), (fx(108), fy(6 + wave * 0.3))], (fx(108), fy(6 + wave * 0.3)), prop="banana")
    elif pose == "hands_up":
        j = math.sin(t * 22.0) * 8.0
        draw_arm_segment([(fx(-52), fy(20)), (fx(-112), fy(-18)), (fx(-126), fy(-88 + j))], (fx(-126), fy(-88 + j)), fingers=True)
        draw_arm_segment([(fx(52), fy(20)), (fx(112), fy(-18)), (fx(126), fy(-88 - j))], (fx(126), fy(-88 - j)), fingers=True)
    elif pose == "think":
        draw_arm_segment([(fx(-50), fy(22)), (fx(-72), fy(62)), (fx(-44), fy(88))], (fx(-44), fy(88)))
        draw_arm_segment([(fx(52), fy(24)), (fx(84), fy(52)), (fx(24), fy(-8))], (fx(24), fy(-8)))
    elif pose == "shrug":
        draw_arm_segment([(fx(-52), fy(22)), (fx(-102), fy(46)), (fx(-128), fy(6))], (fx(-128), fy(6)), fingers=True)
        draw_arm_segment([(fx(52), fy(22)), (fx(102), fy(46)), (fx(128), fy(6))], (fx(128), fy(6)), fingers=True)
    elif pose == "pump":
        py_off = math.sin(t * 10.0) * 26.0
        draw_arm_segment([(fx(-52), fy(22)), (fx(-88), fy(38)), (fx(-35), fy(35 + py_off))], (fx(-35), fy(35 + py_off)))
        draw_arm_segment([(fx(52), fy(22)), (fx(88), fy(38)), (fx(35), fy(35 + py_off))], (fx(35), fy(35 + py_off)))
    elif pose == "desk":
        bang = abs(math.sin(t * 16.0)) * 12.0 if mood == "panicked" else 0.0
        draw_arm_segment([(fx(-52), fy(22)), (fx(-76), fy(52 - bang)), (fx(-38), fy(65 - bang))], (fx(-38), fy(65 - bang)))
        draw_arm_segment([(fx(52), fy(22)), (fx(76), fy(52 - bang)), (fx(38), fy(65 - bang))], (fx(38), fy(65 - bang)))
    else:
        draw_arm_segment([(fx(-50), fy(22)), (fx(-72), fy(60)), (fx(-54), fy(88))], (fx(-54), fy(88)))
        draw_arm_segment([(fx(50), fy(22)), (fx(72), fy(60)), (fx(54), fy(88))], (fx(54), fy(88)))

    # 5) Head, Ears & Hair Tuft
    hx, hy = fx(0), fy(-62)
    if mood == "clown":
        draw_clown_wig(draw, hx, hy, s=s, width=6, seed=boil_seed + 40)

    for side in (-1, 1):
        ex, ey = hx + side * 86 * s, hy - 8 * s
        paint_poly(draw, oval_pts(ex, ey, 28 * s, 31 * s, n=8), fill=FUR, width=w, steps=4, jitter=0.8 * s, seed=boil_seed + 45 + side)
        paint_poly(draw, oval_pts(ex - side * 3 * s, ey + 2 * s, 16 * s, 19 * s, n=8), fill=TAN, width=max(2, int(4 * s)), steps=3, jitter=0.5 * s, seed=boil_seed + 48 + side)

    head_ctrl = [
        (hx - 78 * s, hy - 12 * s), (hx - 70 * s, hy - 68 * s), (hx - 22 * s, hy - 88 * s), (hx + 22 * s, hy - 88 * s),
        (hx + 70 * s, hy - 68 * s), (hx + 78 * s, hy - 12 * s), (hx + 76 * s, hy + 38 * s), (hx + 45 * s, hy + 68 * s),
        (hx, hy + 72 * s), (hx - 45 * s, hy + 68 * s), (hx - 76 * s, hy + 38 * s),
    ]
    paint_poly(draw, head_ctrl, fill=FUR, width=w, steps=6, jitter=1.0 * s, seed=boil_seed + 50)

    if mood not in ("tinfoil", "clown"):
        tuft = [(hx - 14 * s, hy - 85 * s), (hx - 22 * s, hy - 108 * s), (hx - 4 * s, hy - 94 * s), (hx + 4 * s, hy - 118 * s), (hx + 14 * s, hy - 93 * s), (hx + 28 * s, hy - 104 * s), (hx + 16 * s, hy - 84 * s)]
        paint_poly(draw, tuft, fill=FUR, width=max(2, int(4 * s)), spline=False, jitter=0.6 * s, seed=boil_seed + 52)

    face_mask = [
        (hx - 66 * s, hy + 18 * s), (hx - 62 * s, hy - 36 * s), (hx - 32 * s, hy - 60 * s), (hx, hy - 42 * s),
        (hx + 32 * s, hy - 60 * s), (hx + 62 * s, hy - 36 * s), (hx + 66 * s, hy + 18 * s), (hx + 62 * s, hy + 52 * s),
        (hx + 28 * s, hy + 66 * s), (hx, hy + 67 * s), (hx - 28 * s, hy + 66 * s), (hx - 62 * s, hy + 52 * s),
    ]
    paint_poly(draw, face_mask, fill=TAN, width=max(2, int(4 * s)), steps=5, jitter=0.8 * s, seed=boil_seed + 55)

    if outfit == "retail":
        band = [(hx - 74 * s, hy - 52 * s), (hx, hy - 60 * s), (hx + 74 * s, hy - 52 * s), (hx + 71 * s, hy - 36 * s), (hx, hy - 44 * s), (hx - 71 * s, hy - 36 * s)]
        paint_poly(draw, band, fill=(225, 32, 32), width=max(2, int(4 * s)), steps=4, jitter=0.6 * s, seed=boil_seed + 58)
        paint_poly(draw, [(hx + 73 * s, hy - 46 * s), (hx + 108 * s, hy - 56 * s), (hx + 100 * s, hy - 36 * s)], fill=(225, 32, 32), width=max(2, int(3 * s)), spline=False)

    # 6) Eyes & Brows
    eye_y, lex, rex = hy - 18 * s, hx - 25 * s, hx + 25 * s
    ew, eh = (19 * s, 21 * s) if mood != "panicked" else (22 * s, 25 * s)

    if blink and mood not in ("rekt", "laser", "shades"):
        for ex in (lex, rex):
            draw_thick_polyline(draw, [(ex - ew, eye_y), (ex, eye_y + 4 * s), (ex + ew, eye_y)], color=OUTLINE, width=max(2, int(5 * s)))
    elif mood == "rekt":
        for ex in (lex, rex):
            r = 12 * s
            draw_thick_polyline(draw, [(ex - r, eye_y - r), (ex + r, eye_y + r)], color=OUTLINE, width=max(3, int(6 * s)))
            draw_thick_polyline(draw, [(ex - r, eye_y + r), (ex + r, eye_y - r)], color=OUTLINE, width=max(3, int(6 * s)))
    else:
        for idx, ex in enumerate((lex, rex)):
            er_scale = 1.08 if (mood == "panicked" and idx == 1) else 1.0
            paint_poly(draw, oval_pts(ex, eye_y, ew * er_scale, eh * er_scale, n=8), fill=(255, 255, 255), width=max(2, int(4 * s)), steps=3, jitter=0.4 * s, seed=boil_seed + 60 + idx)
            if mood in ("tinfoil", "panicked"):
                draw.line([(ex - ew * 0.75, eye_y + 4 * s), (ex - ew * 0.3, eye_y + 2 * s), (ex - ew * 0.45, eye_y + 9 * s)], fill=(230, 45, 45), width=max(1, int(2 * s)))
                draw.line([(ex + ew * 0.75, eye_y - 3 * s), (ex + ew * 0.35, eye_y - 1 * s)], fill=(230, 45, 45), width=max(1, int(2 * s)))
            px, py = ex + look[0] * 7 * s, eye_y + look[1] * 7 * s
            if mood == "panicked":
                pr = (3.5 if idx == 0 else 5.0) * s
                draw.ellipse((px - pr, py - pr, px + pr, py + pr), fill=OUTLINE)
            elif mood == "greed":
                pr = 10 * s
                draw.ellipse((px - pr, py - pr, px + pr, py + pr), fill=(25, 180, 65))
                draw_thick_polyline(draw, [(px + 4 * s, py - 6 * s), (px - 4 * s, py - 5 * s), (px + 4 * s, py + 2 * s), (px - 4 * s, py + 6 * s)], color=(255, 255, 255), width=max(1, int(2 * s)))
            elif mood == "laser":
                draw.ellipse((px - 9 * s, py - 9 * s, px + 9 * s, py + 9 * s), fill=(255, 40, 40))
                draw.ellipse((px - 4 * s, py - 4 * s, px + 4 * s, py + 4 * s), fill=(255, 240, 120))
            else:
                pr = 7.2 * s
                draw.ellipse((px - pr, py - pr, px + pr, py + pr), fill=OUTLINE)
                draw.ellipse((px - pr * 0.45, py - pr * 0.45, px, py), fill=(255, 255, 255))
            if mood == "smug":
                paint_poly(draw, [(ex - ew - 2 * s, eye_y - eh), (ex + ew + 2 * s, eye_y - eh), (ex + ew + 2 * s, eye_y - 2 * s), (ex - ew - 2 * s, eye_y + 2 * s)], fill=TAN, width=max(2, int(4 * s)), spline=False)

    if mood in ("panicked", "tinfoil"):
        draw_thick_polyline(draw, [(lex - 16 * s, eye_y - 22 * s), (lex + 10 * s, eye_y - 32 * s)], color=OUTLINE, width=max(2, int(5 * s)))
        draw_thick_polyline(draw, [(rex - 10 * s, eye_y - 32 * s), (rex + 16 * s, eye_y - 22 * s)], color=OUTLINE, width=max(2, int(5 * s)))
    elif mood == "smug":
        draw_thick_polyline(draw, [(lex - 16 * s, eye_y - 16 * s), (lex + 14 * s, eye_y - 12 * s)], color=OUTLINE, width=max(2, int(5 * s)))
        draw_thick_polyline(draw, [(rex - 14 * s, eye_y - 20 * s), (rex + 16 * s, eye_y - 24 * s)], color=OUTLINE, width=max(2, int(5 * s)))
    elif mood == "thinking":
        draw_thick_polyline(draw, [(lex - 15 * s, eye_y - 18 * s), (lex + 13 * s, eye_y - 18 * s)], color=OUTLINE, width=max(2, int(5 * s)))
        draw_thick_polyline(draw, [(rex - 14 * s, eye_y - 26 * s), (rex + 14 * s, eye_y - 32 * s)], color=OUTLINE, width=max(2, int(5 * s)))
    elif mood not in ("shades", "rekt"):
        draw_thick_polyline(draw, [(lex - 14 * s, eye_y - 24 * s), (lex, eye_y - 28 * s), (lex + 14 * s, eye_y - 24 * s)], color=OUTLINE, width=max(2, int(4 * s)))
        draw_thick_polyline(draw, [(rex - 14 * s, eye_y - 24 * s), (rex, eye_y - 28 * s), (rex + 14 * s, eye_y - 24 * s)], color=OUTLINE, width=max(2, int(4 * s)))

    if mood == "shades":
        draw.rectangle((lex - 24 * s, eye_y - 12 * s, lex + 18 * s, eye_y + 12 * s), fill=OUTLINE)
        draw.rectangle((rex - 18 * s, eye_y - 12 * s, rex + 24 * s, eye_y + 12 * s), fill=OUTLINE)
        draw.rectangle((lex + 16 * s, eye_y - 10 * s, rex - 16 * s, eye_y - 2 * s), fill=OUTLINE)
        draw.line([(lex - 18 * s, eye_y - 6 * s), (lex - 6 * s, eye_y + 6 * s)], fill=(255, 255, 255), width=max(2, int(3 * s)))
        draw.line([(rex - 12 * s, eye_y - 6 * s), (rex, eye_y + 6 * s)], fill=(255, 255, 255), width=max(2, int(3 * s)))
    elif outfit == "jensen":
        for ex in (lex, rex):
            draw.ellipse((ex - 20 * s, eye_y - 18 * s, ex + 20 * s, eye_y + 18 * s), outline=(60, 65, 75), width=max(2, int(4 * s)))
        draw.line([(lex + 20 * s, eye_y), (rex - 20 * s, eye_y)], fill=(60, 65, 75), width=max(2, int(4 * s)))
    elif mood == "laser":
        for ex in (lex, rex):
            bx, by = 850 * s * facing, -180 * s
            draw.line([(ex, eye_y), (ex + bx, eye_y + by)], fill=(255, 35, 35), width=max(6, int(18 * s)))
            draw.line([(ex, eye_y), (ex + bx, eye_y + by)], fill=(255, 210, 180), width=max(2, int(7 * s)))

    # 7) Nostrils / Clown Nose
    ny = hy + 12 * s
    if mood == "clown":
        paint_poly(draw, oval_pts(hx, ny, 16 * s, 15 * s, n=8), fill=(240, 35, 35), width=max(2, int(4 * s)), steps=3)
        draw.ellipse((hx - 7 * s, ny - 8 * s, hx - 1 * s, ny - 2 * s), fill=(255, 190, 190))
    else:
        draw.ellipse((hx - 12 * s, ny - 3 * s, hx - 5 * s, ny + 4 * s), fill=OUTLINE)
        draw.ellipse((hx + 5 * s, ny - 3 * s, hx + 12 * s, ny + 4 * s), fill=OUTLINE)

    # 8) Lip-synced Mouth
    my = hy + 38 * s
    if mood == "rekt":
        draw_thick_polyline(draw, [(hx - 24 * s, my), (hx - 8 * s, my - 5 * s), (hx + 10 * s, my + 4 * s), (hx + 26 * s, my - 2 * s)], color=OUTLINE, width=max(2, int(5 * s)))
        paint_poly(draw, oval_pts(hx + 14 * s, my + 12 * s, 9 * s, 12 * s, n=8), fill=(255, 115, 145), width=max(2, int(3 * s)))
    elif mood == "panicked":
        oh = max(14.0, 22.0 * mouth + 14.0) * s
        wavy = [(hx - 28 * s, my), (hx - 16 * s, my - oh * 0.7), (hx, my - oh * 0.9), (hx + 16 * s, my - oh * 0.7), (hx + 28 * s, my), (hx + 16 * s, my + oh * 0.8), (hx, my + oh * 0.95), (hx - 16 * s, my + oh * 0.8)]
        paint_poly(draw, wavy, fill=(95, 20, 28), width=max(2, int(4 * s)), steps=4, jitter=1.0 * s, seed=boil_seed + 70)
        paint_poly(draw, oval_pts(hx, my + oh * 0.45, 13 * s, oh * 0.35, n=8), fill=(245, 105, 125), width=0)
    elif mouth > 0.12:
        mh, mw = (8.0 + 18.0 * mouth) * s, (24.0 + 6.0 * mouth) * s
        mpts = [(hx - mw, my - 2 * s), (hx, my - 5 * s), (hx + mw, my - 2 * s), (hx + mw * 0.75, my + mh), (hx, my + mh * 1.15), (hx - mw * 0.75, my + mh)]
        paint_poly(draw, mpts, fill=(90, 20, 25), width=max(2, int(4 * s)), steps=4, jitter=0.5 * s, seed=boil_seed + 71)
        draw.rectangle((hx - mw * 0.55, my - 1 * s, hx + mw * 0.55, my + 4 * s), fill=(255, 255, 255))
        paint_poly(draw, oval_pts(hx, my + mh * 0.65, mw * 0.45, mh * 0.32, n=8), fill=(245, 105, 125), width=0)
    else:
        if mood == "smug":
            draw_thick_polyline(draw, [(hx - 18 * s, my + 2 * s), (hx + 6 * s, my + 5 * s), (hx + 26 * s, my - 6 * s)], color=OUTLINE, width=max(2, int(5 * s)))
        elif mood in ("thinking", "tinfoil"):
            draw_thick_polyline(draw, [(hx - 18 * s, my + 2 * s), (hx - 4 * s, my - 3 * s), (hx + 10 * s, my + 3 * s), (hx + 22 * s, my - 2 * s)], color=OUTLINE, width=max(2, int(5 * s)))
        else:
            draw_thick_polyline(draw, [(hx - 24 * s, my - 2 * s), (hx - 10 * s, my + 8 * s), (hx + 10 * s, my + 8 * s), (hx + 24 * s, my - 2 * s)], color=OUTLINE, width=max(2, int(5 * s)))

    # 9) Tinfoil Hat & Sweat Drops
    if mood == "tinfoil":
        draw_tinfoil_hat(draw, hx, hy, s=s, width=5, seed=boil_seed + 80)
    if mood in ("panicked", "tinfoil"):
        drop_phase = (t * 2.5) % 1.0
        for dx, dy in [(-88, -60), (92, -45)]:
            ddx = hx + dx * s + (dx / abs(dx)) * drop_phase * 18 * s
            ddy = hy + dy * s + drop_phase * 22 * s
            paint_poly(draw, [(ddx, ddy - 12 * s), (ddx + 9 * s, ddy + 4 * s), (ddx, ddy + 12 * s), (ddx - 9 * s, ddy + 4 * s)], fill=(85, 185, 255), width=max(1, int(3 * s)), steps=3)


# ---------------- SCENE RENDERERS ----------------

def render_title_card(img, p, t, mouth, blink, data):
    draw = ImageDraw.Draw(img)
    cx, cy = 1260, 460
    for i in range(18):
        a0 = 2 * math.pi * i / 18 + t * 0.25
        a1 = a0 + math.pi / 24
        col = (255, 245, 175) if i % 2 == 0 else (235, 246, 255)
        draw.polygon([(cx, cy), (cx + 1600 * math.cos(a0), cy + 1600 * math.sin(a0)), (cx + 1600 * math.cos(a1), cy + 1600 * math.sin(a1))], fill=col)
    r = 285 + math.sin(t * 4) * 14
    paint_poly(draw, oval_pts(cx, cy, r, r * 0.92, n=14), fill=(210, 242, 255), outline=(45, 145, 225), width=8, seed=1)
    draw_text_outlined(draw, (cx, cy - 72), "THE 2026", font=get_font(76, "display"), fill=(255, 255, 255), stroke_width=8, anchor="mm")
    draw_text_outlined(draw, (cx, cy + 25), "AI BUBBLE", font=get_font(126, "display"), fill=(255, 220, 40), stroke_width=10, anchor="mm")
    draw_text_outlined(draw, (cx, cy + 132), "WHEN DOES IT POP?!", font=get_font(62, "display"), fill=(240, 45, 45), stroke_width=7, anchor="mm")
    draw_monkey(draw, 420, 560, scale=1.28, pose="point_right", mood="panicked" if p > 0.5 else "normal", outfit="casual", mouth=mouth, blink=blink, look=(0.5, -0.1), t=t, seed=2)


def render_banana_circle(img, p, t, mouth, blink, data):
    draw = ImageDraw.Draw(img)
    mode = data.get("mode", "banana")
    if mode == "vendor":
        labels = [("NVIDIA\n(CHIP MONKEY)", "suit", "smug"), ("OPENAI / LABS\n(CHATBOT)", "suit", "greed"), ("ORACLE / CLOUD\n(DATA CENTERS)", "suit", "laser")]
        vals = ["$300B EQUITY", "$650B DEBT", "$1.4T PROMISED", "$1.4T IOUs!!"]
        sub_lbl = "IMF CIRCULAR LOOP VALUE:"
    else:
        labels = [("YOU", "suit", "smug"), ("STEVE", "suit", "greed"), ("BOB", "suit", "laser" if (p > 0.65 or mode == "fast") else "smug")]
        vals = ["$1 BILLION", "$2 BILLION", "$3 BILLION", "$10 TRILLION!"]
        sub_lbl = "COMBINED MARKET CAP:"

    nodes = [
        (460, 560, labels[0][0], labels[0][1], labels[0][2]),
        (960, 290, labels[1][0], labels[1][1], labels[1][2]),
        (1460, 560, labels[2][0], labels[2][1], labels[2][2]),
    ]
    cycle = [(460, 500), (960, 240), (1460, 500)]
    for i in range(3):
        a, b = cycle[i], cycle[(i + 1) % 3]
        draw_arrow(
            draw,
            ((a[0] + b[0]) * 0.5 - (b[0] - a[0]) * 0.22, (a[1] + b[1]) * 0.5 - (b[1] - a[1]) * 0.22),
            ((a[0] + b[0]) * 0.5 + (b[0] - a[0]) * 0.22, (a[1] + b[1]) * 0.5 + (b[1] - a[1]) * 0.22),
            color=(35, 165, 65), width=10, head=28,
        )

    for idx, (nx, ny, label, outf, md) in enumerate(nodes):
        draw_monkey(draw, nx, ny, scale=0.86, pose="shrug" if idx == 1 else "host", mood=md, outfit=outf, mouth=mouth if idx == 0 else 0.1, blink=blink, t=t, facing=1 if nx <= 960 else -1, seed=idx + 1)
        lines = label.split("\n")
        box_h = 54 if len(lines) == 1 else 78
        f = get_font(26)
        bw = max(draw.textlength(l, font=f) for l in lines)
        draw_paint_box(draw, (nx - bw / 2 - 18, ny + 180, nx + bw / 2 + 18, ny + 180 + box_h), fill=(255, 245, 180), width=4)
        draw.multiline_text((nx, ny + 180 + box_h / 2), label, font=f, fill=OUTLINE, anchor="mm", align="center")

    speed = 1.15 if mode in ("fast", "vendor") else 0.65
    loop_t = (t * speed) % 1.0
    seg = int(loop_t * 3) % 3
    seg_p = (loop_t * 3) % 1.0
    p0, p1 = cycle[seg], cycle[(seg + 1) % 3]
    bx = p0[0] + (p1[0] - p0[0]) * seg_p
    by = p0[1] + (p1[1] - p0[1]) * seg_p - math.sin(seg_p * math.pi) * 110
    draw_banana(draw, bx, by, scale=1.35, angle=t * 5.0, width=6, seed=int(t * 6) % 3)

    val_idx = min(3, int(p * 4)) if mode != "part1" else 0
    draw_paint_box(draw, (710, 620, 1210, 770), fill=(255, 255, 255), outline=OUTLINE, width=6)
    draw.text((960, 655), sub_lbl, font=get_font(26), fill=(80, 80, 80), anchor="mm")
    draw_text_outlined(draw, (960, 718), vals[val_idx], font=get_font(62, "display"), fill=(35, 210, 80), stroke_width=6, anchor="mm")


def render_host_whiteboard(img, p, t, mouth, blink, data):
    draw = ImageDraw.Draw(img)
    side = data.get("monkey_side", "left")
    mx = 350 if side == "left" else 1570
    facing = 1 if side == "left" else -1
    bx0, bx1 = (690, 1830) if side == "left" else (90, 1230)
    draw_paint_box(draw, (bx0, 120, bx1, 840), fill=(252, 253, 255), outline=(45, 55, 70), width=8)
    draw.rectangle((bx0 + 80, 834, bx0 + 320, 852), fill=(80, 90, 105), outline=OUTLINE, width=3)
    title = data.get("board_title", "HOW IT WORKS")
    draw_text_outlined(draw, ((bx0 + bx1) / 2, 195), title, font=get_font(54, "display"), fill=data.get("title_col", (235, 50, 50)), stroke_width=5, anchor="mm")
    draw.line([(bx0 + 60, 245), (bx1 - 60, 245)], fill=(180, 190, 205), width=4)

    bullets = data.get("bullets", [])
    n = max(1, len(bullets))
    shown = max(1, int(math.ceil(p * (n + 0.25))))
    for idx, (b_txt, b_col) in enumerate(bullets[:shown]):
        by = 325 + idx * 125
        draw.ellipse((bx0 + 65, by - 20, bx0 + 105, by + 20), fill=b_col, outline=OUTLINE, width=4)
        draw.text((bx0 + 85, by), str(idx + 1), font=get_font(24), fill=(255, 255, 255), anchor="mm")
        draw.text((bx0 + 130, by), b_txt, font=get_font(36), fill=(22, 24, 30), anchor="lm")

    draw_monkey(draw, mx, 570, scale=1.2, pose=data.get("pose", "host"), mood=data.get("mood", "normal"), outfit=data.get("outfit", "casual"), mouth=mouth, blink=blink, look=(0.5 * facing, -0.1), t=t, facing=facing, seed=4)


def render_bar_chart(img, p, t, mouth, blink, data):
    draw = ImageDraw.Draw(img)
    draw_monkey(draw, 320, 560, scale=1.18, pose="point_right", mood=data.get("mood", "panicked"), outfit=data.get("outfit", "casual"), mouth=mouth, blink=blink, look=(0.6, -0.1), t=t, seed=5)
    cx0, cy0, cx1, cy1 = 680, 150, 1820, 830
    draw_paint_box(draw, (cx0, cy0, cx1, cy1), fill=(250, 251, 253), width=6)
    for gy in range(cy0 + 100, cy1, 110):
        draw.line([(cx0 + 20, gy), (cx1 - 20, gy)], fill=(220, 226, 234), width=3)
    draw.text((1250, 200), data.get("title", "AI SPENDING vs CASH"), font=get_font(50, "display"), fill=OUTLINE, anchor="mm")

    bars = data.get("bars", [])
    anim = min(1.0, p * 2.2)
    zero_y = data.get("zero_y", 740)
    if data.get("has_negative"):
        draw.line([(cx0 + 50, zero_y), (cx1 - 50, zero_y)], fill=OUTLINE, width=5)
        draw.text((cx0 + 40, zero_y - 25), "$0", font=get_font(28), fill=OUTLINE, anchor="rm")
    n = max(1, len(bars))
    slot = (cx1 - cx0 - 160) / n
    for i, (lbl, val, val_str, col) in enumerate(bars):
        bx_c = cx0 + 110 + slot * (i + 0.5)
        bw = min(220, slot * 0.55)
        bar_h = val * 440 * anim
        y_top, y_bot = (zero_y - bar_h, zero_y) if val >= 0 else (zero_y, zero_y - bar_h)
        draw_paint_box(draw, (bx_c - bw / 2, min(y_top, y_bot), bx_c + bw / 2, max(y_top, y_bot)), fill=col, width=5, seed=i + 10)
        draw.text((bx_c, 795), lbl, font=get_font(32), fill=OUTLINE, anchor="mm")
        ty = y_top - 32 if val >= 0 else y_bot + 32
        draw_text_outlined(draw, (bx_c, ty), val_str, font=get_font(40, "display"), fill=col, stroke_width=5, anchor="mm")


def render_493_vs_7(img, p, t, mouth, blink, data):
    draw = ImageDraw.Draw(img)
    draw.line([(960, 100), (960, 860)], fill=(180, 185, 195), width=6)
    draw_paint_box(draw, (70, 110, 910, 200), fill=(230, 252, 230), width=5)
    draw.text((490, 155), "THE MAGNIFICENT 7 (AI GIANTS)", font=get_font(38, "display"), fill=(20, 140, 50), anchor="mm")
    for bi in range(18):
        bx = 160 + (bi * 47) % 660
        by = 770 - (bi // 6) * 44
        draw_banana(draw, bx, by, scale=0.95, angle=(bi % 5 - 2) * 0.25, seed=bi)
    draw_monkey(draw, 480, 465, scale=1.15, pose="hold_banana", mood="greed", outfit="suit", mouth=mouth, blink=blink, t=t, seed=7)

    draw_paint_box(draw, (1010, 110, 1850, 200), fill=(255, 232, 232), width=5)
    draw.text((1430, 155), "OTHER 493 S&P 500 COMPANIES", font=get_font(38, "display"), fill=(205, 35, 35), anchor="mm")
    for row in range(3):
        for col in range(6):
            sx, sy = 1090 + col * 130, 345 + row * 165
            draw.ellipse((sx - 28, sy - 28, sx + 28, sy + 28), fill=(130, 78, 42), outline=OUTLINE, width=3)
            draw.ellipse((sx - 38, sy - 16, sx - 24, sy - 2), fill=(130, 78, 42), outline=OUTLINE, width=2)
            draw.ellipse((sx + 24, sy - 16, sx + 38, sy - 2), fill=(130, 78, 42), outline=OUTLINE, width=2)
            draw.ellipse((sx - 20, sy - 14, sx + 20, sy + 24), fill=(238, 198, 154))
            draw.ellipse((sx - 10, sy - 8, sx - 4, sy - 2), fill=OUTLINE)
            draw.ellipse((sx + 4, sy - 8, sx + 10, sy - 2), fill=OUTLINE)
            draw.arc((sx - 10, sy + 6, sx + 10, sy + 18), 190, 350, fill=OUTLINE, width=3)
            draw.line([(sx, sy + 28), (sx, sy + 68)], fill=OUTLINE, width=4)
            draw.line([(sx - 22, sy + 44), (sx + 22, sy + 44)], fill=OUTLINE, width=4)
    draw_paint_box(draw, (1160, 760, 1700, 845), fill=(255, 250, 210), width=5)
    draw.text((1430, 802), "AI FINANCIAL PAYOFF: $0.00", font=get_font(36, "display"), fill=(215, 35, 35), anchor="mm")


def render_conspiracy_board(img, p, t, mouth, blink, data):
    draw = ImageDraw.Draw(img)
    draw_paint_box(draw, (640, 110, 1850, 860), fill=(242, 224, 188), outline=(110, 68, 32), width=10)
    cards = [
        (820, 230, "NVIDIA\n15 LOOPS"),
        (1250, 210, "OPENAI\n$250B?"),
        (1660, 250, "SK GROUP\n$500B"),
        (860, 560, "META\n-$2.1B FCF\n$27B SPV"),
        (1280, 530, "ORACLE\n$155B DEBT\nBBB-"),
        (1660, 600, "IMF REPORT\n$1.4T IOUs"),
    ]
    links = [(0, 1), (1, 2), (0, 3), (0, 4), (1, 4), (3, 5), (4, 5), (0, 5), (2, 1)]
    for i, (a, b) in enumerate(links):
        if p * len(links) >= i * 0.5:
            draw.line([(cards[a][0], cards[a][1]), (cards[b][0], cards[b][1])], fill=(215, 25, 25), width=5)
    for idx, (cx, cy, txt) in enumerate(cards):
        draw_paint_box(draw, (cx - 125, cy - 70, cx + 125, cy + 70), fill=(255, 253, 240), width=4, seed=idx + 30)
        draw.ellipse((cx - 9, cy - 64, cx + 9, cy - 46), fill=(230, 35, 35), outline=OUTLINE, width=2)
        draw.multiline_text((cx, cy + 6), txt, font=get_font(26), fill=OUTLINE, anchor="mm", align="center")
    if data.get("imf_stamp"):
        draw_paint_box(draw, (930, 340, 1580, 455), fill=(255, 235, 235), outline=(220, 25, 25), width=8, seed=99)
        draw_text_outlined(draw, (1255, 398), "14 DEALS = $1.4 TRILLION IOUs!", font=get_font(44, "display"), fill=(225, 30, 30), stroke_width=4, anchor="mm")
    draw_monkey(draw, 330, 570, scale=1.22, pose="point_up", mood="tinfoil", outfit="casual", mouth=mouth, blink=blink, look=(0.5, -0.2), t=t, seed=9)


def render_spv_rug(img, p, t, mouth, blink, data):
    draw = ImageDraw.Draw(img)
    draw_monkey(draw, 460, 540, scale=1.1, pose="point_right", mood="shades", outfit="shady", mouth=mouth, blink=blink, t=t, seed=13)
    rug = [(820, 740), (1050, 740), (1180, 620), (1320, 625), (1440, 740), (1760, 740), (1820, 820), (760, 820)]
    paint_poly(draw, rug, fill=(185, 52, 48), width=6, steps=6)
    draw.text((1290, 780), "OFF-BALANCE-SHEET SPV (NOTHING TO SEE HERE)", font=get_font(30), fill=(255, 235, 175), anchor="mm")
    bx = 960 + min(1.0, p * 1.4) * 260
    by = 640
    if p < 0.78:
        draw.ellipse((bx - 75, by - 75, bx + 75, by + 75), fill=(35, 35, 40), outline=OUTLINE, width=6)
        draw.text((bx, by), "$27B\nDEBT", font=get_font(32), fill=(255, 70, 70), anchor="mm", align="center")
        draw_thick_polyline(draw, [(bx, by - 75), (bx + 22, by - 108), (bx + 45, by - 96)], color=(180, 140, 80), width=5)
        draw.ellipse((bx + 38, by - 104, bx + 56, by - 86), fill=(255, 190, 40))


def render_desk_panic(img, p, t, mouth, blink, data):
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, W, 88), fill=(225, 35, 35) if int(t * 6) % 2 == 0 else (165, 25, 25))
    draw.text((W / 2, 44), "NOV 2026 WIPEOUT: MAG 7 LOSES -$1 TRILLION!", font=get_font(44, "display"), fill=(255, 255, 255), anchor="mm")
    draw_monkey(draw, 540, 520, scale=1.22, pose="desk", mood="panicked", outfit="retail", mouth=mouth, blink=blink, look=(0.7, -0.1), t=t, draw_legs=False, seed=8)
    draw_paint_box(draw, (140, 620, 1800, 860), fill=(185, 130, 78), width=7)
    draw_paint_box(draw, (960, 190, 1740, 610), fill=(24, 28, 36), outline=(55, 62, 74), width=10)
    draw.text((1350, 235), "NASDAQ / AI STOCKS", font=get_font(32), fill=(255, 100, 100), anchor="mm")
    pts = [(1010, 480), (1120, 410), (1230, 320), (1320, 290), (1410, 330), (1500, 490), (1600, 560), (1690, 585)]
    max_i = max(2, int(p * len(pts)) + 2)
    draw_thick_polyline(draw, pts[:min(len(pts), max_i)], color=(255, 55, 55), width=10)
    draw_text_outlined(draw, (1350, 440), "-$1,000,000,000,000", font=get_font(54, "display"), fill=(255, 65, 65), stroke_width=6, anchor="mm")


def render_rocket_crash(img, p, t, mouth, blink, data):
    draw = ImageDraw.Draw(img)
    wall_x = 1240
    draw_paint_box(draw, (wall_x, 180, 1520, 840), fill=(185, 72, 56), width=7)
    for row_y in range(220, 840, 60):
        draw.line([(wall_x, row_y), (1520, row_y)], fill=(120, 40, 30), width=4)
    draw_paint_box(draw, (wall_x + 20, 390, 1500, 580), fill=(255, 240, 190), width=5)
    draw.text((1380, 485), "NO PROFITS\n+ CHEAP\nAI RIVALS", font=get_font(32), fill=(200, 30, 30), anchor="mm", align="center")
    crashed = p > 0.50
    if not crashed:
        prog = p / 0.50
        rx, ry = 260 + prog * 860, 720 - prog * 360
        paint_poly(draw, [(rx - 140, ry + 65), (rx - 230, ry + 110), (rx - 175, ry + 30)], fill=(255, 135, 30), width=4, spline=False)
        paint_poly(draw, [(rx - 110, ry + 35), (rx + 90, ry - 55), (rx + 155, ry - 50), (rx + 110, ry + 5), (rx - 90, ry + 95)], fill=(235, 240, 248), width=6, spline=False)
        draw.text((rx, ry + 20), "AI HYPE", font=get_font(28), fill=(220, 35, 35), anchor="mm")
        draw_monkey(draw, rx - 10, ry - 105, scale=0.68, pose="hands_up", mood="greed", outfit="retail", mouth=0.8, t=t, draw_legs=False, seed=14)
    else:
        cp = (p - 0.50) / 0.50
        rx, ry = wall_x - 150, 380 + cp * 330
        paint_poly(draw, [(rx - 60, ry - 80), (rx + 40, ry - 60), (rx + 10, ry + 90), (rx - 90, ry + 60)], fill=(220, 225, 232), width=6, spline=False)
        draw.text((rx - 25, ry + 5), "REKT", font=get_font(26), fill=(220, 35, 35), anchor="mm")
        if cp < 0.6:
            paint_poly(draw, oval_pts(wall_x, 360, 115, 115, n=10), fill=(255, 200, 40), outline=(230, 40, 40), width=6, jitter=18, seed=int(t * 12))
            draw_text_outlined(draw, (wall_x - 20, 360), "SMASH!", font=get_font(62, "display"), fill=(255, 50, 50), stroke_width=6, anchor="mm")
        draw_monkey(draw, rx - 170, ry, scale=0.72, pose="hands_up", mood="rekt", outfit="retail", mouth=0.0, t=t, seed=15)


def render_power_grid(img, p, t, mouth, blink, data):
    draw = ImageDraw.Draw(img)
    draw_paint_box(draw, (140, 240, 620, 820), fill=(115, 128, 145), width=6)
    draw.text((380, 300), "MEGA AI\nDATA CENTER\n(10 GIGAWATTS!)", font=get_font(32), fill=(255, 255, 255), anchor="mm", align="center")
    for wy in range(420, 770, 55):
        for wx in range(190, 580, 65):
            col = (255, 65, 65) if (wx + wy + int(t * 6)) % 2 == 0 else (60, 235, 110)
            draw.rectangle((wx, wy, wx + 36, wy + 24), fill=col, outline=OUTLINE, width=2)
    draw_thick_polyline(draw, [(620, 480), (850, 430), (1050, 510), (1240, 460)], color=(255, 200, 30), width=10)
    draw_paint_box(draw, (740, 220, 1140, 345), fill=(255, 240, 150), width=5)
    draw.text((940, 282), "ELECTRIC BILL: +400%!", font=get_font(34, "display"), fill=(215, 35, 35), anchor="mm")
    draw_paint_box(draw, (1240, 380, 1420, 640), fill=(210, 215, 224), width=6)
    lever_y = 430 if p < 0.45 else 590
    draw_thick_polyline(draw, [(1330, 510), (1330, lever_y)], color=(40, 40, 40), width=14)
    draw.ellipse((1300, lever_y - 28, 1360, lever_y + 28), fill=(235, 40, 40), outline=OUTLINE, width=5)
    draw.text((1330, 345), "MIDTERM CRACKDOWN", font=get_font(28), fill=(215, 35, 35), anchor="mm")
    draw_monkey(draw, 1600, 560, scale=1.08, pose="point_right", mood="panicked", outfit="casual", mouth=mouth, blink=blink, look=(-0.6, 0.0), t=t, facing=-1, seed=24)


def render_jensen_parachute(img, p, t, mouth, blink, data):
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, W, 92), fill=(215, 24, 24))
    draw.text((W / 2, 46), "BREAKING NEWS  •  NOV 12, 2026  •  NVIDIA CEO STEPS DOWN!", font=get_font(42, "display"), fill=(255, 255, 255), anchor="mm")
    draw_paint_box(draw, (180, 290, 560, 840), fill=(95, 108, 125), width=6)
    draw.text((370, 350), "NVIDIA / AI\nNOV 17 EARNINGS", font=get_font(30), fill=(255, 255, 255), anchor="mm", align="center")
    for wx in range(230, 520, 75):
        for wy in range(430, 780, 90):
            draw.rectangle((wx, wy, wx + 40, wy + 50), fill=(255, 215, 90), outline=OUTLINE, width=3)
    jx = 760 + p * 250
    jy = 380 + p * 195
    paint_poly(draw, [(jx - 160, jy - 170), (jx - 80, jy - 260), (jx, jy - 280), (jx + 80, jy - 260), (jx + 160, jy - 170)], fill=(255, 210, 45), width=6, steps=6)
    for sx in (-130, -45, 45, 130):
        draw.line([(jx + sx, jy - 170), (jx, jy - 10)], fill=(60, 60, 60), width=3)
    draw_monkey(draw, jx, jy, scale=0.82, pose="shrug", mood="shades", outfit="jensen", mouth=0.2, t=t, seed=17)
    draw_paint_box(draw, (jx + 95, jy - 180, jx + 395, jy - 102), fill=(255, 255, 255), width=4)
    draw.text((jx + 245, jy - 141), '"GOOD LUCK BROS!"', font=get_font(25), fill=OUTLINE, anchor="mm")
    draw_monkey(draw, 1640, 620, scale=0.92, pose="hands_up", mood="clown", outfit="retail", mouth=0.9, t=t, facing=-1, seed=19)


def render_cisco_split(img, p, t, mouth, blink, data):
    draw = ImageDraw.Draw(img)
    draw.line([(960, 110), (960, 860)], fill=OUTLINE, width=7)
    draw_paint_box(draw, (110, 120, 880, 215), fill=(225, 236, 255), width=5)
    draw.text((495, 168), "1999: CISCO DOT-COM", font=get_font(44, "display"), fill=(30, 80, 190), anchor="mm")
    c_pts = [(160, 680), (300, 620), (420, 480), (500, 260), (580, 450), (720, 660), (830, 690)]
    draw_thick_polyline(draw, c_pts, color=(40, 100, 220), width=10)
    draw_text_outlined(draw, (650, 420), "-80% CRASH", font=get_font(48, "display"), fill=(235, 45, 45), stroke_width=5, anchor="mm")
    draw.text((495, 760), "Real Internet — Overbuilt 5 Yrs Too Early", font=get_font(28), fill=(40, 40, 40), anchor="mm")

    draw_paint_box(draw, (1040, 120, 1810, 215), fill=(255, 230, 230), width=5)
    draw.text((1425, 168), "2026: AI DATA CENTERS", font=get_font(44, "display"), fill=(205, 35, 35), anchor="mm")
    a_pts = [(1090, 680), (1230, 600), (1380, 420), (1540, 260), (1680, 270)]
    draw_thick_polyline(draw, a_pts, color=(35, 185, 75), width=10)
    draw_text_outlined(draw, (1675, 350), "2X OVERCAPACITY\nBY LATE 2027?", font=get_font(34), fill=(235, 45, 45), stroke_width=5, anchor="mm")
    draw.text((1425, 760), "Real AI — Massive Capex Ahead of Profit?", font=get_font(28), fill=(40, 40, 40), anchor="mm")
    draw_monkey(draw, 960, 560, scale=0.95, pose="think", mood="thinking", outfit="casual", mouth=mouth, blink=blink, look=(0.0, -0.3), t=t, seed=16)


def render_checklist_triggers(img, p, t, mouth, blink, data):
    draw = ImageDraw.Draw(img)
    draw_monkey(draw, 320, 570, scale=1.15, pose="host", mood="thinking", outfit="casual", mouth=mouth, blink=blink, look=(0.6, -0.1), t=t, seed=27)
    cards = [
        ("1. CREDIT FREEZE", "Bond & private credit lenders stop funding SPVs -> loops short-circuit"),
        ("2. CAPEX CUT (2027-28)", "Hyperscalers slow spending as US data centers hit 2x actual demand"),
        ("3. MISSED LEASE RENT", "$1 equity supports ~$5 in IOUs; 1 big domino hits all 15 loops at once"),
    ]
    hi = data.get("highlight", 2)
    for idx, (head, desc) in enumerate(cards):
        y0 = 155 + idx * 235
        y1 = y0 + 195
        active = (idx <= hi)
        bg = (255, 245, 200) if idx == hi else ((242, 250, 242) if active else (240, 242, 246))
        border_col = (230, 45, 45) if idx == hi else OUTLINE
        draw_paint_box(draw, (650, y0, 1840, y1), fill=bg, outline=border_col, width=7 if idx == hi else 5, seed=idx + 50)
        draw.ellipse((695, y0 + 52, 775, y0 + 132), fill=(235, 45, 45) if active else (160, 165, 175), outline=OUTLINE, width=4)
        draw.text((735, y0 + 92), "!" if active else "?", font=get_font(48), fill=(255, 255, 255), anchor="mm")
        draw.text((810, y0 + 58), head, font=get_font(44, "display"), fill=(205, 30, 30) if active else (90, 95, 105), anchor="lm")
        draw.text((810, y0 + 128), desc, font=get_font(25), fill=(30, 32, 38), anchor="lm")


def render_pump_bubble(img, p, t, mouth, blink, data):
    draw = ImageDraw.Draw(img)
    popped = p > 0.76
    px = 680
    draw.rectangle((px - 45, 760, px + 45, 785), fill=(40, 40, 45), outline=OUTLINE, width=4)
    draw.rectangle((px - 16, 560, px + 16, 760), fill=(225, 40, 40), outline=OUTLINE, width=5)
    handle_y = 480 + math.sin(t * 10.0) * 35 if not popped else 540
    draw.line([(px, handle_y), (px, 565)], fill=(180, 185, 195), width=8)
    draw.rectangle((px - 65, handle_y - 14, px + 65, handle_y + 14), fill=(30, 30, 35), outline=OUTLINE, width=4)
    draw_thick_polyline(draw, [(px + 16, 740), (880, 770), (1120, 680)], color=(35, 35, 35), width=8)
    draw_monkey(draw, 430, 560, scale=1.1, pose="hands_up" if popped else "pump", mood="panicked" if popped else "greed", outfit="suit", mouth=0.9 if popped else mouth, blink=blink, t=t, seed=11)

    bx, by = 1320, 460
    if not popped:
        r = 85 + (p / 0.76) * 260 + math.sin(t * 14) * 6
        paint_poly(draw, oval_pts(bx, by, r * 1.05, r * 0.95, n=14), fill=(195, 238, 255), outline=(40, 140, 220), width=7, jitter=3.0 if p > 0.55 else 1.2, seed=int(t * 8) % 4)
        draw.arc((bx - r * 0.7, by - r * 0.7, bx + r * 0.7, by + r * 0.7), 205, 255, fill=(255, 255, 255), width=12)
        draw_text_outlined(draw, (bx, by - 25), "AI BUBBLE", font=get_font(int(42 + p * 38), "display"), fill=(255, 225, 50), stroke_width=6, anchor="mm")
        draw_text_outlined(draw, (bx, by + 42), f"${0.5 + p * 4.0:.1f} TRILLION", font=get_font(40), fill=(255, 255, 255), stroke_width=5, anchor="mm")
        if p > 0.52:
            draw_thick_polyline(draw, [(bx - r * 0.6, by - r * 0.4), (bx - r * 0.35, by - r * 0.2), (bx - r * 0.5, by - r * 0.05)], color=(230, 40, 40), width=6)
    else:
        ep = (p - 0.76) / 0.24
        pts = []
        for i in range(16):
            ang = 2 * math.pi * i / 16
            rad = (260 if i % 2 == 0 else 150) * (0.7 + 0.5 * ep)
            pts.append((bx + rad * math.cos(ang), by + rad * math.sin(ang)))
        paint_poly(draw, pts, fill=(255, 225, 65), outline=(230, 35, 35), width=8, spline=False)
        draw_text_outlined(draw, (bx, by), "POP!!", font=get_font(140, "display"), fill=(255, 45, 45), stroke_width=10, anchor="mm")


def render_outro_shades(img, p, t, mouth, blink, data):
    draw = ImageDraw.Draw(img)
    for bi in range(8):
        bx = 220 + bi * 210
        by = 250 + ((bi * 97 + int(t * 90)) % 450)
        draw.ellipse((bx - 35, by - 35, bx + 35, by + 35), outline=(140, 200, 245), width=4)
    draw_monkey(draw, 540, 550, scale=1.32, pose="hold_banana", mood="shades", outfit="suit", mouth=mouth, blink=False, t=t, seed=21)
    draw_paint_box(draw, (930, 220, 1800, 460), fill=(255, 245, 175), width=7)
    draw_text_outlined(draw, (1365, 300), 'COMMENT: "BANANA"', font=get_font(62, "display"), fill=(255, 215, 30), stroke_width=7, anchor="mm")
    draw.text((1365, 390), "IF THE POP HITS BEFORE 2027!", font=get_font(36), fill=(20, 20, 20), anchor="mm")
    draw_paint_box(draw, (1080, 540, 1650, 700), fill=(230, 35, 35), width=7)
    draw.text((1365, 620), "SUBSCRIBE FOR MORE!", font=get_font(52, "display"), fill=(255, 255, 255), anchor="mm")


RENDERERS = {
    "title_card": render_title_card,
    "banana_circle": render_banana_circle,
    "host_whiteboard": render_host_whiteboard,
    "bar_chart": render_bar_chart,
    "493_vs_7": render_493_vs_7,
    "conspiracy_board": render_conspiracy_board,
    "spv_rug": render_spv_rug,
    "desk_panic": render_desk_panic,
    "rocket_crash": render_rocket_crash,
    "power_grid": render_power_grid,
    "jensen_parachute": render_jensen_parachute,
    "cisco_split": render_cisco_split,
    "checklist_triggers": render_checklist_triggers,
    "pump_bubble": render_pump_bubble,
    "outro_shades": render_outro_shades,
}


# ---------------- MASTER ~3.8 MIN SCRIPT (23 SCENES) ----------------

SCENES = [
    {
        "id": "01_hook_title", "scene": "title_card", "badge": "", "sfx": "boom", "cam": "zoom_in",
        "text": "Welcome to the 2026 AI Bubble. Everyone is screaming that the crash is coming, so let's figure out what is actually going on, and when this thing pops.",
    },
    {
        "id": "02_banana_one", "scene": "banana_circle", "badge": "BANANA ECONOMICS 101", "sfx": "ding", "cam": "static",
        "data": {"mode": "part1"},
        "text": "Imagine you and your two monkey friends only own one single banana. You sell that banana to Steve for a billion dollars.",
    },
    {
        "id": "03_banana_loop", "scene": "banana_circle", "badge": "INFINITE MONEY GLITCH?", "sfx": "ding", "cam": "shake",
        "data": {"mode": "fast"},
        "text": "Steve sells it to Bob for two billion. Bob sells it right back to you for three billion. Nobody ate a banana, yet Wall Street says you are worth ten trillion dollars.",
    },
    {
        "id": "04_hook_punch", "scene": "host_whiteboard", "badge": "SPOILER ALERT", "sfx": "pop", "cam": "snap",
        "data": {
            "board_title": "HOW TO MAKE $10 TRILLION", "title_col": (30, 155, 55),
            "pose": "shrug", "mood": "clown", "outfit": "suit",
            "bullets": [
                ("Step 1: Pass 1 banana in a circle", (35, 165, 70)),
                ("Step 2: Call it 'AI Infrastructure'", (45, 125, 220)),
                ("Step 3: Pray nobody checks profits", (225, 45, 45)),
            ],
        },
        "text": "Congratulations, you just invented the 2026 AI economy. And spoiler alert: the banana just started to slip.",
    },
    {
        "id": "05_early_cash", "scene": "host_whiteboard", "badge": "ACT 1: THE CASH BURN", "sfx": "tick", "cam": "static",
        "data": {
            "board_title": "2023-2024: EASY MODE", "title_col": (35, 155, 65),
            "pose": "host", "mood": "smug", "outfit": "suit",
            "bullets": [
                ("Paid with real operating cash", (35, 165, 70)),
                ("Almost zero debt needed", (35, 165, 70)),
                ("Line went straight up forever!", (235, 155, 20)),
            ],
        },
        "text": "At the start of the AI boom, Big Tech paid for all those shiny chips with normal pocket money from ads and cloud profits.",
    },
    {
        "id": "06_negative_fcf", "scene": "bar_chart", "badge": "UH OH...", "sfx": "crash", "cam": "shake",
        "data": {
            "title": "2026 FREE CASH FLOW SHOCK", "has_negative": True, "zero_y": 510, "mood": "panicked", "outfit": "casual",
            "bars": [
                ("OLD CASH MACHINE", 0.55, "+$80B/YR", (40, 180, 80)),
                ("GOOGLE Q2 '26", -0.25, "-$5.9B", (235, 42, 42)),
                ("META Q3 '26", -0.16, "-$2.1B", (235, 42, 42)),
            ],
        },
        "text": "Then 2026 happened. Google's free cash flow turned negative five point nine billion in Q2, its first red quarter in twenty-two years. And Meta flipped negative too!",
    },
    {
        "id": "07_three_trillion", "scene": "bar_chart", "badge": "SPENDING FEVER", "sfx": "boom", "cam": "zoom_in",
        "data": {
            "title": "AI-7 PROMISED COMMITMENTS (KBRA)", "has_negative": False, "zero_y": 730, "mood": "greed", "outfit": "suit",
            "bars": [
                ("END OF 2024", 0.17, "$575 BILLION", (55, 145, 235)),
                ("AUGUST 2026", 0.88, "$3.2 TRILLION!", (230, 40, 40)),
            ],
        },
        "text": "Why? Because credit analysts estimate the top seven AI tech giants have stacked up three point two trillion dollars in future spending promises, up six X from 2024.",
    },
    {
        "id": "08_493_vs_7", "scene": "493_vs_7", "badge": "WHERE IS THE ROI?", "sfx": "tick", "cam": "static",
        "text": "Meanwhile, Apollo Global Management noticed a tiny detail: outside those top seven tech companies, the other 493 S&P 500 companies saw basically zero AI financial payoff yet.",
    },
    {
        "id": "09_tinfoil_intro", "scene": "conspiracy_board", "badge": "ACT 2: THE CONSPIRACY", "sfx": "boom", "cam": "zoom_in",
        "text": "So if cash flow ran dry and normal companies aren't making money from AI yet... who is paying for all these trillions in chips? Put on your tinfoil hat.",
    },
    {
        "id": "10_imf_report", "scene": "conspiracy_board", "badge": "OFFICIAL IMF DATA", "sfx": "boom", "cam": "shake",
        "data": {"imf_stamp": True},
        "text": "In October 2026, the IMF tracked fourteen massive circular AI deals: three hundred billion of equity and six hundred fifty billion of debt tied to one point four trillion in future IOUs.",
    },
    {
        "id": "11_how_loop_works", "scene": "banana_circle", "badge": "THE VENDOR LOOP", "sfx": "ding", "cam": "static",
        "data": {"mode": "vendor"},
        "text": "Here is the trick. Chip Monkey invests in or guarantees loans for Cloud Monkey and Chatbot Monkey. Then they turn around and spend that exact cash buying GPUs back from Chip Monkey!",
    },
    {
        "id": "12_wild_deals", "scene": "host_whiteboard", "badge": "15 LOOPS DEEP", "sfx": "tick", "cam": "static",
        "data": {
            "board_title": "THE 2026 CIRCULAR WEB", "title_col": (215, 40, 40),
            "monkey_side": "right", "pose": "host", "mood": "tinfoil", "outfit": "casual",
            "bullets": [
                ("Nvidia in 15+ circular loops", (225, 45, 45)),
                ("$105B-$250B OpenAI lease talks", (235, 130, 20)),
                ("$500B SK Group framework", (45, 130, 220)),
                ("Nvidia + AMD bought $4B Meta stock", (145, 65, 210)),
            ],
        },
        "text": "Analysts found Nvidia tied into fifteen of these loops, including huge backstop talks for OpenAI data centers, a giant SK Group framework, and even buying Meta shares with AMD.",
    },
    {
        "id": "13_spv_rug", "scene": "spv_rug", "badge": "SNEAKY ACCOUNTING", "sfx": "boom", "cam": "zoom_in",
        "text": "And it gets shadier. To keep Wall Street calm, Meta stuffed twenty-seven billion dollars of Louisiana data-center debt off its main balance sheet inside a shell Special Purpose Vehicle.",
    },
    {
        "id": "14_oracle_debt", "scene": "host_whiteboard", "badge": "BOND MARKET FEVER", "sfx": "crash", "cam": "static",
        "data": {
            "board_title": "HIDING THE DEBT BILL", "title_col": (180, 50, 35),
            "pose": "point_right", "mood": "panicked", "outfit": "suit",
            "bullets": [
                ("Meta SPV: $27B off-balance-sheet", (225, 45, 45)),
                ("Oracle debt: $94B -> $155B!", (225, 45, 45)),
                ("S&P cut Oracle rating to BBB-", (230, 120, 20)),
                ("Every $1 equity = ~$5 IOUs!", (30, 30, 30)),
            ],
        },
        "text": "Meta paid billions in extra financing just to hide the borrowing. Meanwhile Oracle's debt surged to one hundred fifty-five billion, getting downgraded to one notch above junk.",
    },
    {
        "id": "15_nov_wipeout", "scene": "desk_panic", "badge": "", "sfx": "crash", "cam": "shake",
        "text": "And right now in November 2026, the smoke alarm finally went off. In one brutal week, the Magnificent Seven wiped out over a trillion dollars in market value.",
    },
    {
        "id": "16_rocket_rivals", "scene": "rocket_crash", "badge": "HYPE MEETS REALITY", "sfx": "crash", "cam": "shake",
        "text": "Cheap open-weight AI rivals undercut pricing, enterprise customers complained about costs, and suddenly traders realized GPUs depreciate way faster than thirty-year loans.",
    },
    {
        "id": "17_power_grid", "scene": "power_grid", "badge": "POWER GRID BACKLASH", "sfx": "boom", "cam": "static",
        "text": "Even worse: voters in the November midterms elected state leaders promising to crack down on mega data centers spiking local electricity bills. No new data centers means no new debt loops!",
    },
    {
        "id": "18_jensen_shock", "scene": "jensen_parachute", "badge": "", "sfx": "boom", "cam": "snap",
        "text": "And then came the ultimate plot twist on November twelfth: right ahead of Nvidia's massive earnings report, CEO Jensen Huang abruptly resigned, sending shockwaves across the entire AI trade.",
    },
    {
        "id": "19_cisco_parallel", "scene": "cisco_split", "badge": "HISTORY RHYMES", "sfx": "tick", "cam": "static",
        "text": "So when does the bubble actually pop? Look back at Cisco in 1999. The internet wasn't fake, Cisco just financed too many customers too fast—and crashed eighty percent anyway.",
    },
    {
        "id": "20_three_signals", "scene": "checklist_triggers", "badge": "THE 3 POP TRIGGERS", "sfx": "tick", "cam": "zoom_in",
        "data": {"highlight": 0},
        "text": "Don't guess the exact Tuesday. Watch these three concrete triggers: Number one, private credit and bond markets freeze up and refuse to fund new SPVs.",
    },
    {
        "id": "21_capex_cut", "scene": "checklist_triggers", "badge": "TRIGGER #2 & #3", "sfx": "boom", "cam": "static",
        "data": {"highlight": 2},
        "text": "Number two, one Big Tech giant cuts capex guidance—analysts warn US data-center supply could hit double demand by late 2027. Number three, one major lab misses a lease payment.",
    },
    {
        "id": "22_bubble_pop_odds", "scene": "pump_bubble", "badge": "2027-2028 DANGER ZONE", "sfx": "pop", "cam": "shake",
        "text": "When those dominoes tip—most likely between 2027 and 2028—either we get a slow, painful valuation bleed, or a full dot-com style pop that wipes out leveraged hype plays overnight!",
    },
    {
        "id": "23_outro", "scene": "outro_shades", "badge": "STAY SHARP, APES", "sfx": "ding", "cam": "static",
        "text": "So ask yourself, fellow monkey: do you own real cash flow, or are you the last primate holding a hundred-billion-dollar banana on credit? Comment BANANA below and subscribe!",
    },
]


# ---------------- CAPTIONS, CAMERA & COMPOSITOR ----------------

def draw_header_badge(draw, title, color=(225, 42, 42)):
    if not title:
        return
    f = get_font(38, "display")
    tw = draw.textlength(title, font=f)
    draw_paint_box(draw, (48, 30, 96 + tw, 92), fill=color, outline=OUTLINE, width=5)
    draw.text((72, 62), title, font=f, fill=(255, 255, 255), anchor="lm")


def build_caption_chunks(text, max_chars_per_chunk=56):
    tokens = text.split()
    chunks, cur, cur_len = [], [], 0
    for tok in tokens:
        add_len = len(tok) + (1 if cur else 0)
        if cur and (cur_len + add_len > max_chars_per_chunk or (cur_len > 28 and cur[-1][-1] in ".?!,;:")):
            chunks.append(cur)
            cur, cur_len = [tok], len(tok)
        else:
            cur.append(tok)
            cur_len += add_len
    if cur:
        chunks.append(cur)
    weights = [sum(len(w) + (4 if w[-1] in ".?!," else 0) for w in ch) for ch in chunks]
    tot = max(1, sum(weights))
    timed, acc = [], 0.0
    for ch, wt in zip(chunks, weights):
        t0 = acc / tot
        acc += wt
        timed.append((t0, acc / tot, ch))
    return timed


def draw_captions_timed(img, text, p=0.5, timed_chunks=None):
    if not text:
        return
    draw = ImageDraw.Draw(img)
    timed = timed_chunks if timed_chunks is not None else build_caption_chunks(text)
    active_chunk, local_p = timed[-1][2], 1.0
    for t0, t1, ch in timed:
        if t0 <= p <= t1:
            active_chunk = ch
            local_p = (p - t0) / max(1e-6, (t1 - t0))
            break
    font = get_font(52, "body")
    active_word = min(len(active_chunk) - 1, int(local_p * len(active_chunk)))
    lines, cur = [], []
    for w in active_chunk:
        if cur and len(" ".join(cur + [w])) > 34:
            lines.append(cur)
            cur = [w]
        else:
            cur.append(w)
    if cur:
        lines.append(cur)
    line_h = 62
    start_y = H - 55 - (len(lines) - 1) * line_h
    w_idx = 0
    for li, lw in enumerate(lines):
        widths = [draw.textlength(w + " ", font=font) for w in lw]
        tot_w = sum(widths) - draw.textlength(" ", font=font)
        x = (W - tot_w) / 2.0
        y = start_y + li * line_h
        for wi, w in enumerate(lw):
            col = (255, 232, 48) if (w_idx == active_word) else (255, 255, 255)
            draw_text_outlined(draw, (x, y), w, font=font, fill=col, stroke_fill=OUTLINE, stroke_width=8, anchor="lm")
            x += widths[wi]
            w_idx += 1


def apply_camera(img, cam_mode, p, t):
    if cam_mode == "static":
        return img
    scale, dx, dy = 1.0, 0.0, 0.0
    if cam_mode == "zoom_in":
        scale = 1.0 + 0.08 * p
    elif cam_mode == "snap":
        snap_p = min(1.0, p / 0.18)
        scale = 1.12 - 0.12 * (1.0 - (1.0 - snap_p) ** 2)
    elif cam_mode == "shake":
        decay = max(0.0, 1.0 - p * 1.6) if p < 0.7 else 0.35
        scale = 1.04
        dx = math.sin(t * 55.0) * 18.0 * decay
        dy = math.cos(t * 48.0) * 12.0 * decay
    if scale <= 1.001 and abs(dx) < 0.5 and abs(dy) < 0.5:
        return img
    cw, ch = W / scale, H / scale
    x0 = max(0.0, min(W - cw, W / 2.0 + dx - cw / 2.0))
    y0 = max(0.0, min(H - ch, H / 2.0 + dy - ch / 2.0))
    return img.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H), Image.Resampling.BILINEAR)


# ---------------- AUDIO: MACOS SAY + LIP-SYNC + SYNTH SFX ----------------

def sanitize_for_mac_say(text: str) -> str:
    rep = [
        ("AI-7", "A I seven"), ("S&P 500", "S and P 500"),
        ("Q2", "Q two"), ("Q3", "Q three"),
        ("SPVs", "S P Vs"), ("SPV", "S P V"),
        ("GPUs", "G P Us"), ("IMF", "I M F"), ("AMD", "A M D"),
        ("6x", "six times"), ("2x", "two times"), ("->", "to"),
    ]
    out = text
    for a, b in rep:
        out = out.replace(a, b)
    return out


def make_sfx(kind: str) -> np.ndarray:
    if kind == "pop":
        n = int(0.18 * SR)
        t = np.linspace(0, 0.18, n)
        freq = 580 * np.exp(-t * 28) + 110
        sig = 0.7 * np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-t * 32)
        sig += 0.3 * np.random.default_rng(1).normal(0, 1, n) * np.exp(-t * 55)
        return np.clip(sig, -1, 1)
    if kind == "boom":
        n = int(0.65 * SR)
        t = np.linspace(0, 0.65, n)
        freq = 115 * np.exp(-t * 6.5) + 36
        sig = np.tanh(1.8 * np.sin(2 * np.pi * np.cumsum(freq) / SR)) * np.minimum(1.0, t / 0.008) * np.exp(-t * 5.2) * 0.85
        return np.clip(sig, -1, 1)
    if kind == "ding":
        n = int(0.45 * SR)
        t = np.linspace(0, 0.45, n)
        env = np.minimum(1.0, t / 0.004) * np.exp(-t * 9.0)
        return np.clip((0.55 * np.sin(2 * np.pi * 1318.5 * t) + 0.35 * np.sin(2 * np.pi * 1975.5 * t) + 0.15 * np.sin(2 * np.pi * 2637 * t)) * env, -1, 1)
    if kind == "crash":
        n = int(0.60 * SR)
        t = np.linspace(0, 0.60, n)
        freq = 720 * np.exp(-t * 4.5) + 90
        whistle = 0.35 * np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-t * 4.0)
        noise = 0.45 * np.random.default_rng(2).normal(0, 1, n) * np.exp(-t * 6.5)
        return np.clip(whistle + noise, -1, 1)
    if kind == "tick":
        n = int(0.10 * SR)
        t = np.linspace(0, 0.10, n)
        return np.clip(0.45 * np.sin(2 * np.pi * (950 - 4000 * t) * t) * np.exp(-t * 45), -1, 1)
    return np.zeros(int(0.05 * SR))


def read_wav_float(wav_path: Path) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def compute_mouth_envelope(samples: np.ndarray, fps: int) -> np.ndarray:
    n_frames = max(1, int(math.ceil((len(samples) / float(SR)) * fps)))
    rms = np.zeros(n_frames, dtype=np.float32)
    for fi in range(n_frames):
        s0 = int(round(fi * SR / float(fps)))
        s1 = int(round((fi + 1) * SR / float(fps)))
        seg = samples[s0:s1]
        if len(seg) > 0:
            rms[fi] = float(np.sqrt(np.mean(seg * seg)))
    peak = float(np.percentile(rms, 95)) if len(rms) > 0 else 1.0
    if peak > 1e-6:
        rms = np.clip(rms / peak, 0.0, 1.0)
    rms[rms < 0.12] = 0.0
    for fi in range(1, n_frames):
        rms[fi] = 0.65 * rms[fi] + 0.35 * rms[fi - 1]
    return rms


def synthesize_audio_tracks(asset_dir: Path, fps: int, voice: str = None, rate: int = 185, use_sfx: bool = True):
    say_bin = shutil.which("say")
    ffmpeg_bin = shutil.which("ffmpeg")
    if not say_bin:
        raise RuntimeError("macOS 'say' command not found! Run this on macOS or use --storyboard.")
    if not ffmpeg_bin:
        raise RuntimeError("'ffmpeg' not found! Install via: brew install ffmpeg")

    audio_dir = asset_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    scene_tracks = []
    master_chunks = []
    pad_samples = int(0.24 * SR)

    for idx, sc in enumerate(SCENES):
        aiff_path = audio_dir / f"{sc['id']}.aiff"
        wav_path = audio_dir / f"{sc['id']}.wav"
        spoken = sanitize_for_mac_say(sc["text"])

        cmd_say = [say_bin, "-r", str(rate), "-o", str(aiff_path)]
        if voice:
            cmd_say += ["-v", voice]
        cmd_say += ["--", spoken]
        subprocess.run(cmd_say, check=True)

        subprocess.run(
            [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(aiff_path), "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", str(wav_path)],
            check=True,
        )

        speech = read_wav_float(wav_path)
        padded = np.concatenate([speech, np.zeros(pad_samples, dtype=np.float32)])
        if use_sfx and sc.get("sfx"):
            sfx = make_sfx(sc["sfx"]).astype(np.float32) * 0.24
            offset = int(0.76 * len(padded)) if sc["scene"] == "pump_bubble" else 0
            end = min(len(padded), offset + len(sfx))
            padded[offset:end] += sfx[: end - offset]

        dur = len(padded) / float(SR)
        n_frames = max(1, int(round(dur * fps)))
        mouth_env = compute_mouth_envelope(speech, fps)
        if len(mouth_env) < n_frames:
            mouth_env = np.pad(mouth_env, (0, n_frames - len(mouth_env)))
        else:
            mouth_env = mouth_env[:n_frames]

        scene_tracks.append({"scene": sc, "duration": dur, "n_frames": n_frames, "mouth_env": mouth_env})
        master_chunks.append(padded)
        print(f"  [TTS {idx+1:02d}/{len(SCENES)}] {sc['id']} -> {dur:.2f}s ({n_frames} frames)")

    master = np.concatenate(master_chunks)
    peak = float(np.max(np.abs(master))) if len(master) else 1.0
    if peak > 0.85:
        master = master * (0.85 / peak)

    master_wav = asset_dir / "master_audio.wav"
    pcm16 = (np.clip(master, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(master_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm16.tobytes())

    return master_wav, scene_tracks


# ---------------- FRAME COMPOSITOR & EXPORT MODES ----------------

def render_scene_frame(sc, p: float, t: float, mouth: float, blink: bool, timed_chunks=None) -> Image.Image:
    img = Image.new("RGB", (W, H), (255, 255, 255))
    fn = RENDERERS[sc["scene"]]
    fn(img, p, t, mouth, blink, sc.get("data", {}))
    img = apply_camera(img, sc.get("cam", "static"), p, t)
    if sc.get("badge"):
        draw_header_badge(ImageDraw.Draw(img), sc["badge"])
    draw_captions_timed(img, sc["text"], p=p, timed_chunks=timed_chunks)
    return img


def export_storyboard_and_gifs(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1) Character Poses & Moods Sheet
    sheet = Image.new("RGB", (1800, 960), (255, 255, 255))
    sd = ImageDraw.Draw(sheet)
    sd.text((900, 42), "MS PAINT MONKEY — POSES, MOODS & OUTFITS", font=get_font(48, "display"), fill=OUTLINE, anchor="mm")
    samples = [
        ("host", "normal", "casual", "HOST / POINTER"),
        ("point_up", "tinfoil", "casual", "TINFOIL CONSPIRACY"),
        ("hold_banana", "greed", "suit", "WALL ST SUIT"),
        ("desk", "panicked", "retail", "PANIC / REKT"),
        ("shrug", "shades", "jensen", "TECH CEO"),
        ("hands_up", "clown", "casual", "CLOWN MODE"),
        ("think", "thinking", "casual", "THINKING"),
        ("point_right", "laser", "suit", "LASER EYES"),
    ]
    for i, (po, mo, ou, lbl) in enumerate(samples):
        cx = 225 + (i % 4) * 450
        cy = 275 + (i // 4) * 440
        draw_paint_box(sd, (cx - 205, cy - 180, cx + 205, cy + 230), fill=(250, 251, 253), width=4, seed=i)
        draw_monkey(sd, cx, cy, scale=0.88, pose=po, mood=mo, outfit=ou, mouth=0.5 if i % 2 == 0 else 0.0, t=0.4 * i, draw_legs=(po != "desk"), seed=i + 1)
        sd.text((cx, cy + 195), lbl, font=get_font(26), fill=OUTLINE, anchor="mm")
    poses_path = out_dir / "poses_sheet.png"
    sheet.save(poses_path)

    # 2) Full 23-Scene Storyboard Grid
    cols, rows = 4, 6
    tw, th = 480, 270
    board = Image.new("RGB", (cols * tw, rows * th), (242, 244, 248))
    bd = ImageDraw.Draw(board)
    for idx, sc in enumerate(SCENES):
        p = 0.72 if sc["scene"] in ("rocket_crash", "pump_bubble", "jensen_parachute") else 0.58
        frame = render_scene_frame(sc, p=p, t=idx * 1.1 + 0.6, mouth=0.55, blink=False)
        thumb = frame.resize((tw, th), Image.Resampling.LANCZOS)
        r, c = divmod(idx, cols)
        board.paste(thumb, (c * tw, r * th))
        bd.rectangle((c * tw, r * th, (c + 1) * tw - 1, (r + 1) * th - 1), outline=(40, 40, 40), width=3)
    sb_path = out_dir / "storyboard_all23.png"
    board.save(sb_path)

    # 3) Animated GIF exports (great for inspecting loops or dropping into thumbnails/shorts!)
    gif_specs = [
        ("banana_circle.gif", SCENES[2], 18, 120),
        ("rocket_crash.gif", SCENES[15], 20, 110),
        ("bubble_pop.gif", SCENES[21], 24, 100),
    ]
    for gname, gsc, n_fr, dur_ms in gif_specs:
        gframes = []
        for fi in range(n_fr):
            gp = fi / float(n_fr - 1)
            gt = gp * 2.4
            fr = render_scene_frame(gsc, p=gp, t=gt, mouth=0.55 if fi % 4 < 2 else 0.1, blink=(fi == n_fr // 2))
            gframes.append(fr.resize((854, 480), Image.Resampling.LANCZOS).convert("P", palette=Image.Palette.ADAPTIVE, colors=128))
        gframes[0].save(out_dir / gname, save_all=True, append_images=gframes[1:], duration=dur_ms, loop=0)

    print(f"[Storyboard] Saved:\n  - {poses_path}\n  - {sb_path}\n  - {out_dir / 'banana_circle.gif'}\n  - {out_dir / 'rocket_crash.gif'}\n  - {out_dir / 'bubble_pop.gif'}")


def build_video(args):
    asset_dir = Path(args.assets)
    asset_dir.mkdir(parents=True, exist_ok=True)
    ensure_fonts(asset_dir, allow_download=True)

    if args.storyboard:
        export_storyboard_and_gifs(Path(args.storyboard_dir))
        return

    fps = 18 if args.fast else args.fps
    print(f"[1/3] Synthesizing macOS 'say' narration + SFX ({len(SCENES)} scenes)...")
    master_wav, scene_tracks = synthesize_audio_tracks(asset_dir, fps=fps, voice=args.voice, rate=args.rate)
    total_frames = sum(tr["n_frames"] for tr in scene_tracks)
    total_dur = sum(tr["duration"] for tr in scene_tracks)
    print(f"[2/3] Total duration: {total_dur / 60:.2f} min ({total_dur:.1f}s, {total_frames} frames @ {fps}fps)")

    ffmpeg_bin = shutil.which("ffmpeg")
    preset = "ultrafast" if args.fast else "medium"
    crf = "23" if args.fast else "18"
    out_mp4 = Path(args.output)
    cmd = [
        ffmpeg_bin, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
        "-i", "-",
        "-i", str(master_wav),
        "-c:v", "libx264", "-preset", preset, "-crf", crf, "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart", "-shortest",
        str(out_mp4),
    ]

    print(f"[3/3] Rendering 1080p frames -> {out_mp4} ...")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0_wall = time.time()
    global_t = 0.0
    rendered = 0

    try:
        for s_idx, tr in enumerate(scene_tracks):
            sc = tr["scene"]
            n_frames = tr["n_frames"]
            mouth_env = tr["mouth_env"]
            timed_chunks = build_caption_chunks(sc["text"])
            for fi in range(n_frames):
                p = fi / max(1.0, float(n_frames - 1))
                mouth = float(mouth_env[fi])
                blink = (global_t % 3.4) < 0.13
                frame = render_scene_frame(sc, p=p, t=global_t, mouth=mouth, blink=blink, timed_chunks=timed_chunks)
                proc.stdin.write(frame.tobytes())
                global_t += 1.0 / fps
                rendered += 1
            elapsed = time.time() - t0_wall
            pct = 100.0 * rendered / max(1, total_frames)
            print(f"  Scene {s_idx + 1:02d}/{len(scene_tracks)} ({sc['id']}) | {pct:5.1f}% | {elapsed:.1f}s")
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with code {ret}")
    finally:
        if proc.poll() is None:
            proc.kill()

    print(f"\nDONE! Saved {total_dur:.1f}s video to: {out_mp4.resolve()}")


def parse_args():
    ap = argparse.ArgumentParser(description="Generate a ~3.8 min MS Paint Finance Monkey AI Bubble YouTube video.")
    ap.add_argument("-o", "--output", default="ai_bubble_monkey_2026.mp4", help="Output MP4 path")
    ap.add_argument("--assets", default="assets_monkey", help="Cache folder for fonts & audio")
    ap.add_argument("--fps", type=int, default=24, help="Frames per second (default: 24)")
    ap.add_argument("--rate", type=int, default=185, help="macOS 'say' speaking rate WPM (default: 185)")
    ap.add_argument("--voice", default=None, help="Optional macOS voice (default: your macOS System Voice)")
    ap.add_argument("--fast", action="store_true", help="Fast 18fps ultrafast preview render")
    ap.add_argument("--storyboard", action="store_true", help="Render poses sheet, storyboard PNG & animated GIFs without ffmpeg/say")
    ap.add_argument("--storyboard-dir", default="storyboard_out", help="Directory for --storyboard outputs")
    return ap.parse_args()


if __name__ == "__main__":
    build_video(parse_args())
