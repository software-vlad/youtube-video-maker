#!/usr/bin/env python3
"""
THE NVDA FALLOUT: DENNY'S TO $4.5T TO RESIGNATION (5-6 MIN ANIMATED DOCUMENTARY)
================================================================================
Self-contained Python video generator combining:
  - Reusable Game-Comic Animation Library (easing, glows, ink primitives, text sprite cache)
  - Data-driven Expressive Character Rig Engine (8 distinct characters, lip-sync, blinks, props)
  - PropBank & Game HUD (spinning GPUs, Air Force One, CCTV, stock charts, Boss HP bar, ticker)
  - Cross-Platform Default OS TTS Engine (macOS say / Windows SAPI / Linux espeak / chatter fallback)
  - Procedural Multi-Act Synthwave Soundtrack + Event SFX + Auto-Ducking Audio Mixer
  - Direct RGB Pipe to FFmpeg (zero temp PNG clutter!)

Requirements:
  pip install pillow numpy
  ffmpeg on PATH (or imageio-ffmpeg installed)

Usage:
  python nvidia_fallout_video.py                   # Full 1280x720 @ 24fps MP4 (~5.3 min)
  python nvidia_fallout_video.py --preview         # Fast 854x480 @ 15fps preview MP4
  python nvidia_fallout_video.py --storyboard      # Save 12-scene storyboard PNG only
  python nvidia_fallout_video.py --out custom.mp4  # Custom output filename
"""

import os
import sys
import json
import math
import time
import wave
import shutil
import hashlib
import argparse
import platform
import tempfile
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ==============================================================================
# 1. CONFIG, PALETTE, MATH, EASING & FONT BANK
# ==============================================================================
W, H = 1280, 720
SAMPLE_RATE = 22050

PAL = {
    'bg_dark':  (10, 13, 24),
    'bg_panel': (18, 25, 44),
    'ink':      (7, 9, 15),
    'nv_green': (118, 225, 0),
    'nv_dark':  (52, 118, 0),
    'cyan':     (0, 235, 255),
    'magenta':  (255, 48, 140),
    'red':      (255, 58, 76),
    'gold':     (255, 204, 42),
    'amber':    (255, 145, 24),
    'white':    (245, 248, 255),
    'muted':    (148, 165, 198),
    'purple':   (152, 82, 255),
    'cream':    (252, 242, 220),
}

def clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else (hi if x > hi else x)

def lerp(a, b, t):
    return a + (b - a) * t

def lerp_col(c1, c2, t):
    t = clamp(t)
    return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))

def ease_out_cubic(t):
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3

def ease_out_back(t, s=1.70158):
    t = clamp(t) - 1.0
    return t * t * ((s + 1.0) * t + s) + 1.0

def hash01(seed):
    h = hashlib.md5(str(seed).encode()).digest()
    return int.from_bytes(h[:4], 'little') / 4294967295.0

class FontBank:
    def __init__(self):
        try:
            import matplotlib
            mpl_dir = os.path.join(os.path.dirname(matplotlib.__file__), 'mpl-data', 'fonts', 'ttf')
        except Exception:
            mpl_dir = ''
        groups = {
            'bold': [
                '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
                '/Library/Fonts/Arial Bold.ttf',
                'C:\\Windows\\Fonts\\arialbd.ttf',
                'C:\\Windows\\Fonts\\segoeuib.ttf',
                '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',
                '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
                os.path.join(mpl_dir, 'DejaVuSans-Bold.ttf'),
            ],
            'reg': [
                '/System/Library/Fonts/Supplemental/Arial.ttf',
                'C:\\Windows\\Fonts\\arial.ttf',
                '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
                '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                os.path.join(mpl_dir, 'DejaVuSans.ttf'),
            ],
            'mono': [
                '/System/Library/Fonts/Menlo.ttc',
                'C:\\Windows\\Fonts\\consolab.ttf',
                '/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf',
                '/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf',
                os.path.join(mpl_dir, 'DejaVuSansMono-Bold.ttf'),
            ],
            'serif': [
                '/System/Library/Fonts/Supplemental/Georgia Bold.ttf',
                'C:\\Windows\\Fonts\\georgiab.ttf',
                '/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf',
                '/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf',
                os.path.join(mpl_dir, 'DejaVuSerif-Bold.ttf'),
            ],
        }
        self.paths = {k: next((p for p in lst if p and os.path.exists(p)), None) for k, lst in groups.items()}
        self.cache = {}

    def get(self, style='bold', size=24):
        size = max(8, int(round(size)))
        key = (style, size)
        if key not in self.cache:
            p = self.paths.get(style) or self.paths.get('bold') or self.paths.get('reg')
            if p:
                self.cache[key] = ImageFont.truetype(p, size)
            else:
                try:
                    self.cache[key] = ImageFont.load_default(size=size)
                except TypeError:
                    self.cache[key] = ImageFont.load_default()
        return self.cache[key]

FONTS = FontBank()

# ==============================================================================
# 2. TEXT SPRITE CACHE, GLOWS, INK PRIMITIVES & BACKGROUNDS
# ==============================================================================
_TEXT_CACHE = {}
_DUMMY_DRAW = ImageDraw.Draw(Image.new('RGBA', (1, 1)))

def text_spr(target_img, xy, text, font, fill=PAL['white'], outline=PAL['ink'], stroke=3, anchor='mm'):
    if not text:
        return
    key = (id(font), text, fill[:3], outline[:3] if outline else None, stroke)
    entry = _TEXT_CACHE.get(key)
    if entry is None:
        bbox = _DUMMY_DRAW.multiline_textbbox((0, 0), text, font=font, stroke_width=stroke, align='center')
        pad = stroke + 4
        tw = max(4, int(bbox[2] - bbox[0] + pad * 2))
        th = max(4, int(bbox[3] - bbox[1] + pad * 2))
        spr = Image.new('RGBA', (tw, th), (0, 0, 0, 0))
        sd = ImageDraw.Draw(spr)
        ox, oy = pad - bbox[0], pad - bbox[1]
        if stroke > 0 and outline is not None:
            sd.multiline_text((ox, oy), text, font=font, fill=fill, stroke_width=stroke, stroke_fill=outline, align='center')
        else:
            sd.multiline_text((ox, oy), text, font=font, fill=fill, align='center')
        entry = (spr, tw, th)
        if len(_TEXT_CACHE) < 2200:
            _TEXT_CACHE[key] = entry
    spr, tw, th = entry
    x, y = xy
    if anchor == 'mm':
        dx, dy = int(x - tw * 0.5), int(y - th * 0.5)
    elif anchor == 'lm':
        dx, dy = int(x), int(y - th * 0.5)
    elif anchor == 'rm':
        dx, dy = int(x - tw), int(y - th * 0.5)
    else:
        dx, dy = int(x), int(y)
    target_img.paste(spr, (dx, dy), spr)

_WRAP_CACHE = {}
def wrap_lines(text, font, max_w):
    key = (id(font), text, max_w)
    res = _WRAP_CACHE.get(key)
    if res is not None:
        return res
    words = text.split()
    lines, cur = [], []
    for w in words:
        test = ' '.join(cur + [w])
        bbox = _DUMMY_DRAW.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] <= max_w or not cur:
            cur.append(w)
        else:
            lines.append(' '.join(cur))
            cur = [w]
    if cur:
        lines.append(' '.join(cur))
    if len(_WRAP_CACHE) < 600:
        _WRAP_CACHE[key] = lines
    return lines

_GLOW_CACHE = {}
def paste_glow(canvas, cx, cy, r, color, alpha=105):
    key = (int(r), color[:3], int(alpha))
    spr = _GLOW_CACHE.get(key)
    if spr is None:
        sz = max(8, int(r * 2 + 4))
        y, x = np.ogrid[:sz, :sz]
        c = sz / 2.0
        dist = np.sqrt((x - c) ** 2 + (y - c) ** 2) / max(1.0, r)
        falloff = np.clip(1.0 - dist, 0.0, 1.0) ** 2.2
        arr = np.zeros((sz, sz, 4), dtype=np.uint8)
        arr[..., 0], arr[..., 1], arr[..., 2] = color[0], color[1], color[2]
        arr[..., 3] = (falloff * alpha).astype(np.uint8)
        spr = Image.fromarray(arr, 'RGBA')
        _GLOW_CACHE[key] = spr
    w, h = spr.size
    canvas.paste(spr, (int(cx - w // 2), int(cy - h // 2)), spr)

def ink_poly(d, pts, fill, outline=PAL['ink'], width=4):
    d.polygon(pts, fill=fill, outline=outline, width=width)

def ink_ellipse(d, cx, cy, rx, ry, fill, outline=PAL['ink'], width=4):
    d.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=fill, outline=outline, width=width)

def ink_round(d, box, r, fill, outline=PAL['ink'], width=4):
    d.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=width)

_BG_CACHE = {}
def get_bg(kind):
    if kind in _BG_CACHE:
        return _BG_CACHE[kind].copy()
    arr = np.zeros((H, W, 3), dtype=np.uint8)
    y_norm = np.linspace(0, 1, H)[:, None]
    pal_map = {
        'dennys':  (np.array([34, 14, 24]), np.array([16, 10, 22])),
        'keynote': (np.array([8, 22, 18]),  np.array([10, 14, 28])),
        'warroom': (np.array([22, 10, 16]), np.array([10, 14, 26])),
        'sky':     (np.array([16, 48, 98]), np.array([72, 138, 198])),
        'news':    (np.array([32, 14, 28]), np.array([14, 14, 26])),
        'cctv':    (np.array([10, 26, 28]), np.array([6, 14, 18])),
        'court':   (np.array([42, 20, 16]), np.array([18, 12, 16])),
        'sunset':  (np.array([28, 10, 48]), np.array([110, 28, 72])),
    }
    top, bot = pal_map.get(kind, (np.array([10, 16, 34]), np.array([12, 14, 24])))
    grad = (top * (1 - y_norm) + bot * y_norm).astype(np.uint8)
    arr[:, :] = grad[:, None, :]
    arr[::4, :, :] = (arr[::4, :, :].astype(np.int32) * 90 // 100).astype(np.uint8)
    im = Image.fromarray(arr, 'RGB')
    d = ImageDraw.Draw(im, 'RGBA')

    if kind == 'dennys':
        for bx in range(0, W, 90):
            d.rectangle((bx, 0, bx+45, H), fill=(48, 20, 30, 50))
        d.rectangle((0, 460, W, H), fill=(26, 16, 24))
        for cx in range(0, W, 64):
            for cy in range(460, H, 64):
                if ((cx // 64) + (cy // 64)) % 2 == 0:
                    d.rectangle((cx, cy, cx+64, cy+64), fill=(40, 26, 36, 160))
        ink_round(d, (160, 74, 480, 138), 16, (30, 12, 20), PAL['gold'], 5)
        text_spr(im, (320, 106), "DENNY'S // 1993", FONTS.get('bold', 30), fill=PAL['gold'], stroke=3)
    elif kind == 'sky':
        m1 = [(0, 520), (140, 310), (310, 440), (490, 260), (690, 430), (910, 280), (1120, 420), (1280, 320), (1280, 720), (0, 720)]
        d.polygon(m1, fill=(32, 62, 104))
        m2 = [(0, 580), (210, 410), (420, 520), (640, 380), (880, 530), (1080, 390), (1280, 490), (1280, 720), (0, 720)]
        d.polygon(m2, fill=(22, 42, 76))
        for px, py in [(140, 310), (490, 260), (910, 280)]:
            d.polygon([(px, py), (px-46, py+68), (px-10, py+55), (px+12, py+70), (px+48, py+66)], fill=(232, 244, 255))
    elif kind == 'court':
        for wx in range(60, W, 160):
            ink_round(d, (wx, 80, wx+130, 540), 8, (64, 34, 24), (28, 14, 10), 3)
        d.rectangle((0, 520, W, H), fill=(36, 18, 14))
    elif kind == 'sunset':
        d.ellipse((460, 110, 820, 470), fill=(255, 110, 68))
        for sy in range(290, 470, 22):
            d.rectangle((450, sy, 830, sy+8), fill=(52, 18, 54))
        d.rectangle((0, 430, W, H), fill=(18, 10, 32))
        for gx in range(-600, W+600, 120):
            d.line([(640 + (gx-640)*0.15, 430), (gx, H)], fill=(255, 48, 140, 110), width=2)
        for gy in [455, 490, 535, 595, 665]:
            d.line([(0, gy), (W, gy)], fill=(0, 235, 255, 110), width=2)
    else:
        for gx in range(0, W, 64):
            d.line([(gx, 0), (gx, H)], fill=(40, 70, 110, 42), width=1)
        for gy in range(0, H, 64):
            d.line([(0, gy), (W, gy)], fill=(40, 70, 110, 42), width=1)
    _BG_CACHE[kind] = im
    return im.copy()

# ==============================================================================
# 3. ANIMATION FX & PROP BANK
# ==============================================================================
def draw_speed_lines(d, cx, cy, t, color=PAL['white'], count=32, inner_r=190):
    phase = (t * 2.5) % 1.0
    for i in range(count):
        ang = (i / count) * math.pi * 2 + phase * 0.15
        r0 = inner_r + 35 * math.sin(i * 3.1 + t * 14)
        x0, y0 = cx + math.cos(ang) * r0, cy + math.sin(ang) * r0
        x1, y1 = cx + math.cos(ang) * 820, cy + math.sin(ang) * 820
        d.line([(x0, y0), (x1, y1)], fill=(color[0], color[1], color[2], 95), width=2 + (i % 3))

def draw_particles(canvas, d, t, origin, count, kind='chip', seed=1, upward=False):
    ox, oy = origin
    for i in range(count):
        r1, r2, r3 = hash01((seed, i, 'a')), hash01((seed, i, 'b')), hash01((seed, i, 'c'))
        age = (t * (0.65 + r3 * 0.7) + r1 * 3.0) % 1.4
        if upward:
            px = ox + (r2 - 0.5) * 65 + math.sin(t * 4 + i) * 10
            py = oy - age * 110
        else:
            ang = r2 * math.pi * 2
            dist = age * (140 + r1 * 180)
            px = ox + math.cos(ang) * dist
            py = oy + math.sin(ang) * dist - age * 40
        sz = 12 + int(r3 * 10)
        if kind == 'cash':
            text_spr(canvas, (px, py), '$', FONTS.get('bold', sz+8), fill=PAL['nv_green'], stroke=2)
        elif kind == 'heart':
            text_spr(canvas, (px, py), '♥', FONTS.get('bold', sz+8), fill=PAL['magenta'], stroke=2)
        elif kind == 'alert':
            text_spr(canvas, (px, py), '!' if i % 2 else '?', FONTS.get('bold', sz+10), fill=PAL['red'] if i % 2 else PAL['gold'], stroke=2)
        elif kind == 'chip':
            ink_round(d, (px-sz*0.7, py-sz*0.5, px+sz*0.7, py+sz*0.5), 3, (26, 48, 32), PAL['nv_green'], 2)

def draw_gpu_card(canvas, d, cx, cy, s, t, label='H200', col=PAL['nv_green']):
    paste_glow(canvas, cx, cy, int(90*s), col, 50)
    w, h = int(172*s), int(96*s)
    ink_round(d, (cx-w//2, cy-h//2, cx+w//2, cy+h//2), int(10*s), (22, 30, 34), col, max(2, int(3*s)))
    d.rectangle((cx-w//2+4, cy-h//2+4, cx+w//2-4, cy-h//2+int(24*s)), fill=(14, 20, 24))
    text_spr(canvas, (cx, cy - h//2 + int(14*s)), label, FONTS.get('mono', 14*s), fill=col, stroke=2)
    for px in range(int(cx-w*0.35), int(cx+w*0.15), max(4, int(8*s))):
        d.rectangle((px, cy+h//2, px+int(4*s), cy+h//2+int(8*s)), fill=PAL['gold'])
    fy = cy + int(10*s)
    for fx in (cx - int(38*s), cx + int(38*s)):
        ink_ellipse(d, fx, fy, 24*s, 24*s, (14, 18, 22), col, 2)
        for b in range(5):
            ang = t * 9.0 + b * (math.pi * 2 / 5)
            d.line([(fx, fy), (fx + math.cos(ang)*20*s, fy + math.sin(ang)*20*s)], fill=col, width=max(2, int(3*s)))

def draw_jacket_museum(canvas, d, cx, cy, t, label="1993 - 2026\nJACKET RETIRED"):
    ink_round(d, (cx-135, cy+45, cx+135, cy+165), 10, (48, 54, 74), PAL['gold'], 4)
    text_spr(canvas, (cx, cy+105), label, FONTS.get('mono', 18), fill=PAL['gold'], stroke=2)
    ink_round(d, (cx-115, cy-115, cx+115, cy+48), 10, (120, 210, 255, 36), PAL['cyan'], 3)
    jy = cy - 35 + math.sin(t * 2.5) * 6
    ink_poly(d, [(cx-68, jy-35), (cx-86, jy+45), (cx-48, jy+52), (cx-42, jy-10),
                 (cx-36, jy+55), (cx+36, jy+55), (cx+42, jy-10), (cx+48, jy+52),
                 (cx+86, jy+45), (cx+68, jy-35), (cx+26, jy-50), (cx, jy-32), (cx-26, jy-50)],
             (26, 30, 42), PAL['nv_green'], 3)
    d.line([(cx+12, jy-22), (cx+20, jy+52)], fill=(210, 220, 235), width=3)
    d.line([(cx-92, cy-95), (cx-52, cy-55)], fill=(255, 255, 255, 110), width=4)

def draw_flowers(d, cx, cy, t):
    sway = math.sin(t * 2.5) * 3
    cols = [PAL['magenta'], PAL['gold'], PAL['cyan'], (255, 120, 180), PAL['nv_green']]
    for i, off_x in enumerate((-54, -28, 0, 28, 54)):
        fx = cx + off_x + sway * (0.5 + i * 0.1)
        fy = cy - (18 if i % 2 else 8)
        d.line([(cx + off_x * 0.5, cy + 28), (fx, fy)], fill=PAL['nv_green'], width=3)
        c = cols[i % len(cols)]
        for p in range(5):
            pa = p * (2 * math.pi / 5) + t * 0.5
            ink_ellipse(d, fx + math.cos(pa)*8, fy + math.sin(pa)*8, 5, 5, c, PAL['ink'], 1)
        ink_ellipse(d, fx, fy, 5, 5, PAL['gold'], PAL['ink'], 1)

def draw_plane(canvas, d, cx, cy, s, t):
    ink_poly(d, [(cx-130*s, cy-6*s), (cx-165*s, cy-68*s), (cx-128*s, cy-68*s), (cx-86*s, cy-18*s)], (24, 62, 132), PAL['ink'], 3)
    ink_poly(d, [(cx-140*s, cy+8*s), (cx-90*s, cy-24*s), (cx+95*s, cy-22*s), (cx+165*s, cy+6*s),
                 (cx+110*s, cy+26*s), (cx-110*s, cy+24*s)], (238, 244, 252), PAL['ink'], 4)
    d.line([(cx-115*s, cy+12*s), (cx+138*s, cy+12*s)], fill=(28, 86, 178), width=max(3, int(9*s)))
    ink_poly(d, [(cx+95*s, cy-16*s), (cx+132*s, cy-4*s), (cx+95*s, cy-2*s)], (18, 34, 64), PAL['ink'], 2)
    for wx in range(-65, 80, 22):
        d.ellipse((cx+wx*s-4*s, cy-8*s, cx+wx*s+4*s, cy+2*s), fill=(30, 56, 98))
    ink_poly(d, [(cx-25*s, cy+8*s), (cx+25*s, cy+8*s), (cx-45*s, cy+48*s), (cx-75*s, cy+48*s)], (186, 200, 224), PAL['ink'], 3)
    fl = 18 + 10 * math.sin(t * 28)
    ink_poly(d, [(cx-135*s, cy+4*s), (cx-(140+fl)*s, cy+12*s), (cx-135*s, cy+20*s)], PAL['amber'], PAL['red'], 2)
    text_spr(canvas, (cx-10*s, cy-3*s), 'AIR FORCE ONE', FONTS.get('mono', 12*s), fill=(24, 62, 132), stroke=0)

def draw_stamp(canvas, d, text, cx, cy, col, lt):
    if lt < 0:
        return
    sc = lerp(2.8, 1.0, ease_out_back(clamp(lt / 0.25)))
    font = FONTS.get('bold', int(36 * sc))
    bw = int(len(text) * 22 * sc + 38 * sc)
    bh = int(58 * sc)
    ink_round(d, (cx - bw//2, cy - bh//2, cx + bw//2, cy + bh//2), int(10*sc), (18, 12, 18, 225), col, max(3, int(5*sc)))
    text_spr(canvas, (cx, cy), text, font, fill=col, stroke=max(2, int(4*sc)))

def draw_chart(canvas, d, box, pts, col, title, sub=''):
    x0, y0, x1, y1 = box
    ink_round(d, box, 14, (12, 16, 28, 235), col, 3)
    text_spr(canvas, (x0+18, y0+24), title, FONTS.get('mono', 17), fill=col, stroke=2, anchor='lm')
    if sub:
        text_spr(canvas, (x1-18, y0+24), sub, FONTS.get('mono', 17), fill=PAL['white'], stroke=2, anchor='rm')
    gx0, gy0, gx1, gy1 = x0+24, y0+52, x1-24, y1-22
    for gy in range(gy0, gy1, 32):
        d.line([(gx0, gy), (gx1, gy)], fill=(38, 48, 72), width=1)
    if len(pts) >= 2:
        mn, mx = min(pts), max(pts)
        span = max(0.01, mx - mn)
        coords = [(lerp(gx0, gx1, i / max(1, len(pts)-1)), lerp(gy1, gy0, (v - mn) / span)) for i, v in enumerate(pts)]
        d.polygon(coords + [(coords[-1][0], gy1), (coords[0][0], gy1)], fill=(col[0], col[1], col[2], 55))
        d.line(coords, fill=col, width=5)
        ink_ellipse(d, coords[-1][0], coords[-1][1], 8, 8, PAL['white'], col, 3)

def apply_camera(canvas, zoom=1.0, pan_x=0.0, pan_y=0.0, shake=0.0, t=0.0):
    if abs(zoom - 1.0) < 0.002 and abs(pan_x) < 0.5 and abs(pan_y) < 0.5 and shake < 0.5:
        return canvas
    sx = math.sin(t * 53.0) * shake
    sy = math.cos(t * 67.0) * shake
    vw, vh = W / max(1.0, zoom), H / max(1.0, zoom)
    cx = clamp(W * 0.5 + pan_x + sx, vw * 0.5, W - vw * 0.5)
    cy = clamp(H * 0.5 + pan_y + sy, vh * 0.5, H - vh * 0.5)
    return canvas.crop((int(cx - vw*0.5), int(cy - vh*0.5), int(cx + vw*0.5), int(cy + vh*0.5))).resize((W, H), Image.Resampling.BILINEAR)

def apply_transition(prev_img, cur_img, frac):
    if prev_img is None or frac >= 1.0:
        return cur_img
    p = ease_out_cubic(clamp(frac))
    slash_x = int(lerp(-180, W + 220, p))
    mask = Image.new('L', (W, H), 0)
    md = ImageDraw.Draw(mask)
    md.polygon([(0, 0), (slash_x, 0), (slash_x - 200, H), (0, H)], fill=255)
    out = Image.composite(cur_img, prev_img, mask)
    od = ImageDraw.Draw(out)
    od.line([(slash_x, 0), (slash_x - 200, H)], fill=PAL['cyan'], width=8)
    od.line([(slash_x - 10, 0), (slash_x - 210, H)], fill=PAL['nv_green'], width=3)
    return out

# ==============================================================================
# 4. DATA-DRIVEN CHARACTER RIG ENGINE
# ==============================================================================
CHARS = {
    'jensen':   {'name': 'JENSEN',       'skin': (236, 188, 152), 'skin_sh': (198, 146, 112), 'hair': (225, 232, 244), 'hair_hi': (248, 252, 255), 'hair_sh': (155, 168, 188), 'hair_style': 'jensen_sweep', 'brow_col': (52, 58, 70),   'glasses': 'rect_titanium', 'outfit': 'leather_jacket',  'accent': PAL['nv_green'], 'badge': 'NV',   'role': 'EX-CEO // LEATHER JACKET'},
    'alice':    {'name': 'ALICE HUANG',  'skin': (244, 206, 184), 'skin_sh': (208, 164, 142), 'hair': (24, 26, 38),    'hair_hi': (68, 78, 112),   'hair_sh': (12, 14, 22),    'hair_style': 'sleek_bob',    'brow_col': (24, 26, 38),   'glasses': 'spy_shades',    'outfit': 'spy_trench',      'accent': PAL['red'],      'badge': 'MS',   'role': 'MEGASPEED EXEC'},
    'kimberly': {'name': 'KIMBERLY P.',  'skin': (246, 208, 186), 'skin_sh': (210, 166, 144), 'hair': (226, 182, 92),  'hair_hi': (250, 222, 144), 'hair_sh': (176, 132, 54),  'hair_style': 'blonde_waves', 'brow_col': (145, 108, 52), 'glasses': None,            'outfit': 'exec_healthcare', 'accent': PAL['cyan'],     'badge': 'MED',  'role': 'VP HEALTHCARE'},
    'trump':    {'name': 'TRUMP',        'skin': (242, 170, 98),  'skin_sh': (204, 128, 64),  'eye_ring': (248, 210, 174), 'hair': (246, 206, 82), 'hair_hi': (255, 236, 146), 'hair_sh': (200, 152, 42), 'hair_style': 'pompadour', 'brow_col': (195, 150, 56), 'glasses': None, 'outfit': 'suit_red_tie', 'accent': PAL['red'], 'badge': 'AF1', 'role': 'AIR FORCE ONE'},
    'rubio':    {'name': 'MARCO RUBIO',  'skin': (228, 182, 146), 'skin_sh': (188, 140, 106), 'hair': (48, 34, 28),    'hair_hi': (84, 62, 50),    'hair_sh': (26, 18, 14),    'hair_style': 'neat_part',    'brow_col': (42, 30, 24),   'glasses': None,            'outfit': 'suit_blue_tie',   'accent': PAL['gold'],     'badge': 'SEC',  'role': 'SEC. OF STATE'},
    'colette':  {'name': 'COLETTE KRESS','skin': (244, 204, 180), 'skin_sh': (208, 162, 138), 'hair': (224, 212, 186), 'hair_hi': (248, 242, 224), 'hair_sh': (178, 164, 136), 'hair_style': 'cfo_bob',      'brow_col': (138, 126, 104),'glasses': 'cat_exec',      'outfit': 'cfo_suit',        'accent': PAL['amber'],    'badge': 'CFO',  'role': 'INTERIM CEO'},
    'trader':   {'name': 'WALL ST.',     'skin': (236, 198, 172), 'skin_sh': (198, 158, 132), 'hair': (72, 54, 44),    'hair_hi': (108, 82, 68),   'hair_sh': (44, 32, 26),    'hair_style': 'messy_spiky',  'brow_col': (55, 42, 34),   'glasses': 'visor',         'outfit': 'trader_vest',     'accent': PAL['red'],      'badge': 'PUTS', 'role': 'PANICKED TRADER'},
    'rival':    {'name': 'RIVALS',       'skin': (238, 196, 168), 'skin_sh': (198, 154, 126), 'hair': (32, 34, 44),    'hair_hi': (72, 76, 98),    'hair_sh': (18, 18, 26),    'hair_style': 'sleek_bob',    'brow_col': (32, 34, 44),   'glasses': 'cool_shades',   'outfit': 'amd_red',         'accent': PAL['nv_green'], 'badge': '+UP',  'role': 'AMD / INTC / AVGO'},
}

def draw_character(canvas, char_id, cx, cy, scale=1.0, expr='neutral', talk=0.0, t=0.0,
                   flip=False, crown=False, censor=False, glint=False, blush=False,
                   sweat=False, hand_prop=None, no_jacket=False):
    c = CHARS[char_id]
    s = scale
    dir_x = -1 if flip else 1
    cy = cy + math.sin(t * 3.2 + len(char_id)) * 3.5 * s
    bw, bh = max(80, int(360 * s)), max(80, int(400 * s))
    spr = Image.new('RGBA', (bw, bh), (0, 0, 0, 0))
    d = ImageDraw.Draw(spr)
    ox, oy = bw // 2, int(bh * 0.44)
    def P(x, y): return (ox + x * s * dir_x, oy + y * s)
    def R(x, y, rx, ry):
        px, py = P(x, y)
        return (px - rx * s, py - ry * s, px + rx * s, py + ry * s)
    w_ink = max(2, int(round(4.0 * s)))

    hs = c['hair_style']
    if hs == 'blonde_waves':
        ink_poly(d, [P(-78, -35), P(-95, 55), P(-74, 130), P(74, 130), P(95, 55), P(78, -35)], c['hair_sh'], PAL['ink'], w_ink)
    elif hs == 'sleek_bob':
        ink_poly(d, [P(-74, -30), P(-82, 72), P(-50, 95), P(50, 95), P(82, 72), P(74, -30)], c['hair_sh'], PAL['ink'], w_ink)
    elif hs == 'cfo_bob':
        ink_poly(d, [P(-76, -28), P(-84, 58), P(-56, 82), P(56, 82), P(84, 58), P(76, -28)], c['hair_sh'], PAL['ink'], w_ink)

    outfit = 'white_tee' if no_jacket else c['outfit']
    sh_pts = [P(-124, 185), P(-108, 102), P(-44, 78), P(44, 78), P(108, 102), P(124, 185)]
    if outfit == 'white_tee':
        ink_poly(d, sh_pts, (28, 32, 42), PAL['ink'], w_ink)
        ink_poly(d, [P(-34, 80), P(0, 120), P(34, 80)], (18, 22, 32), PAL['ink'], max(2, w_ink-1))
    elif outfit == 'leather_jacket':
        ink_poly(d, sh_pts, (26, 30, 40), PAL['ink'], w_ink)
        ink_poly(d, [P(-34, 82), P(0, 152), P(34, 82)], (16, 18, 26), PAL['ink'], max(2, w_ink-1))
        ink_poly(d, [P(-46, 78), P(-76, 128), P(-32, 145), P(-20, 96)], (48, 55, 70), PAL['ink'], max(2, w_ink-1))
        ink_poly(d, [P(46, 78), P(76, 128), P(32, 145), P(20, 96)], (48, 55, 70), PAL['ink'], max(2, w_ink-1))
        d.line([P(24, 118), P(36, 184)], fill=(185, 195, 210), width=max(2, int(3*s)))
        for snap_xy in [(-58, 116), (58, 116), (-42, 132), (42, 132)]:
            ink_ellipse(d, *P(*snap_xy), 5*s, 5*s, (200, 210, 225), PAL['ink'], max(1, w_ink-2))
    elif outfit == 'spy_trench':
        ink_poly(d, sh_pts, (26, 28, 38), PAL['ink'], w_ink)
        ink_poly(d, [P(-42, 80), P(-62, 136), P(0, 148), P(62, 136), P(42, 80)], (145, 24, 52), PAL['ink'], max(2, w_ink-1))
    elif outfit == 'exec_healthcare':
        ink_poly(d, sh_pts, (230, 236, 248), PAL['ink'], w_ink)
        ink_poly(d, [P(-32, 80), P(0, 154), P(32, 80)], (28, 62, 115), PAL['ink'], max(2, w_ink-1))
    elif outfit == 'suit_red_tie':
        ink_poly(d, sh_pts, (24, 38, 76), PAL['ink'], w_ink)
        ink_poly(d, [P(-32, 80), P(0, 150), P(32, 80)], (245, 248, 255), PAL['ink'], max(2, w_ink-1))
        ink_poly(d, [P(-12, 92), P(12, 92), P(18, 184), P(-18, 184)], (226, 30, 44), PAL['ink'], max(2, w_ink-1))
    elif outfit == 'suit_blue_tie':
        ink_poly(d, sh_pts, (42, 48, 64), PAL['ink'], w_ink)
        ink_poly(d, [P(-28, 80), P(0, 144), P(28, 80)], (242, 245, 252), PAL['ink'], max(2, w_ink-1))
        ink_poly(d, [P(-10, 92), P(10, 92), P(14, 182), P(-14, 182)], (34, 102, 214), PAL['ink'], max(2, w_ink-1))
    elif outfit == 'cfo_suit':
        ink_poly(d, sh_pts, (32, 74, 88), PAL['ink'], w_ink)
        ink_poly(d, [P(-30, 80), P(0, 145), P(30, 80)], (240, 244, 250), PAL['ink'], max(2, w_ink-1))
    elif outfit == 'trader_vest':
        ink_poly(d, sh_pts, (38, 128, 72), PAL['ink'], w_ink)
        ink_poly(d, [P(-28, 80), P(0, 145), P(28, 80)], (238, 242, 248), PAL['ink'], max(2, w_ink-1))
        ink_poly(d, [P(-6, 94), P(10, 94), P(26, 178), P(4, 178)], (235, 58, 68), PAL['ink'], max(2, w_ink-1))
    else:
        ink_poly(d, sh_pts, (175, 32, 46), PAL['ink'], w_ink)
        ink_poly(d, [P(-28, 80), P(0, 140), P(28, 80)], (24, 26, 36), PAL['ink'], max(2, w_ink-1))

    bx, by = P(-56, 144)
    ink_round(d, (bx-24*s, by-12*s, bx+24*s, by+12*s), int(5*s), (16, 22, 34), c['accent'], max(2, int(2.5*s)))
    text_spr(spr, (bx, by), c['badge'], FONTS.get('mono', 12*s), fill=c['accent'], stroke=max(1, int(2*s)))

    ink_round(d, (ox - 24*s, oy + 52*s, ox + 24*s, oy + 102*s), int(12*s), c['skin_sh'], PAL['ink'], w_ink)
    ink_ellipse(d, *P(-68, 6), 14*s, 20*s, c['skin_sh'], PAL['ink'], w_ink)
    ink_ellipse(d, *P(68, 6), 14*s, 20*s, c['skin'], PAL['ink'], w_ink)
    ink_ellipse(d, ox, oy, 68*s, 78*s, c['skin'], PAL['ink'], w_ink)
    d.arc(R(0, 2, 62, 72), start=95, end=230, fill=c['skin_sh'], width=max(4, int(10*s)))
    if 'eye_ring' in c:
        d.ellipse(R(-24, -8, 22, 14), fill=c['eye_ring'])
        d.ellipse(R(24, -8, 22, 14), fill=c['eye_ring'])
    if blush or expr in ('heart_eyes', 'caught', 'sweating'):
        bl_col = lerp_col(c['skin'], (255, 90, 120), 0.36)
        d.ellipse(R(-40, 18, 14, 8), fill=bl_col)
        d.ellipse(R(40, 18, 14, 8), fill=bl_col)

    blink = ((t * 1.13 + len(char_id) * 0.7) % 3.6) < 0.13
    ex_l, ex_r, ey = -25, 25, -8
    if blink and expr not in ('shocked', 'panicked', 'crying'):
        for ex in (ex_l, ex_r):
            d.line([P(ex - 13, ey), P(ex + 13, ey)], fill=PAL['ink'], width=max(2, int(4*s)))
    elif expr == 'money_eyes':
        for ex in (ex_l, ex_r):
            ink_ellipse(d, *P(ex, ey), 14*s, 15*s, (240, 255, 235), PAL['ink'], max(2, w_ink-1))
            text_spr(spr, P(ex, ey), '$', FONTS.get('bold', 22*s), fill=PAL['nv_green'], stroke=2)
    else:
        eye_h = 16 if expr in ('shocked', 'panicked', 'caught') else (9 if expr in ('smug', 'squint') else 13)
        pup_r = 3.5 if expr in ('shocked', 'panicked', 'caught') else 6.5
        look_x = math.sin(t * 2.2) * 3.5 if expr in ('shifty', 'caught', 'sweating') else 1.5
        for ex in (ex_l, ex_r):
            ink_ellipse(d, *P(ex, ey), 13*s, eye_h*s, PAL['white'], PAL['ink'], max(2, w_ink-1))
            d.ellipse(R(ex + look_x, ey, pup_r, pup_r * 1.15), fill=(20, 24, 36))
            d.ellipse(R(ex + look_x - 2, ey - 3, 2.5, 2.5), fill=PAL['white'])
            if expr in ('smug', 'squint'):
                d.rectangle(R(ex, ey - 9, 14, 5), fill=c['skin'])
                d.line([P(ex-13, ey-4), P(ex+13, ey-4)], fill=PAL['ink'], width=max(2, int(3*s)))

    bw_w = max(3, int(5 * s))
    if expr in ('angry', 'determined'):
        d.line([P(-40, -28), P(-10, -20)], fill=c['brow_col'], width=bw_w)
        d.line([P(40, -28), P(10, -20)], fill=c['brow_col'], width=bw_w)
    elif expr in ('shocked', 'panicked', 'caught'):
        d.arc(R(-26, -30, 16, 10), 190, 350, fill=c['brow_col'], width=bw_w)
        d.arc(R(26, -30, 16, 10), 190, 350, fill=c['brow_col'], width=bw_w)
    elif expr in ('crying', 'sweating', 'sad'):
        d.line([P(-39, -20), P(-12, -29)], fill=c['brow_col'], width=bw_w)
        d.line([P(39, -20), P(12, -29)], fill=c['brow_col'], width=bw_w)
    elif expr == 'smug':
        d.line([P(-38, -26), P(-12, -24)], fill=c['brow_col'], width=bw_w)
        d.arc(R(25, -28, 15, 8), 190, 350, fill=c['brow_col'], width=bw_w)
    else:
        d.line([P(-38, -25), P(-12, -26)], fill=c['brow_col'], width=bw_w)
        d.line([P(38, -25), P(12, -26)], fill=c['brow_col'], width=bw_w)
    d.arc(R(2, 10, 8, 10), 290, 95, fill=c['skin_sh'], width=max(2, int(3*s)))

    my = 38
    if talk > 0.08:
        open_h = clamp(talk, 0.1, 1.0) * 16
        open_w = 14 + 5 * math.sin(t * 18)
        ink_ellipse(d, *P(0, my), open_w*s, open_h*s, (125, 24, 42), PAL['ink'], max(2, int(3*s)))
        if open_h > 6:
            d.ellipse(R(0, my + open_h*0.45, open_w*0.55, open_h*0.35), fill=(235, 95, 115))
            d.rectangle(R(0, my - open_h*0.6, open_w*0.6, 3), fill=PAL['white'])
    elif expr in ('shocked', 'panicked', 'caught'):
        ink_ellipse(d, *P(0, my + 2), 16*s, 20*s, (90, 18, 32), PAL['ink'], max(2, int(3.5*s)))
        d.ellipse(R(0, my + 12, 9, 6), fill=(225, 88, 108))
    elif expr in ('crying', 'sad', 'sweating'):
        d.arc(R(0, my + 10, 22, 12), 195, 345, fill=PAL['ink'], width=max(3, int(4*s)))
    elif expr == 'angry':
        ink_round(d, R(0, my + 2, 22, 9), int(4*s), PAL['white'], PAL['ink'], max(2, int(3*s)))
        d.line([P(-20, my+2), P(20, my+2)], fill=PAL['ink'], width=max(1, int(2*s)))
    elif expr in ('smug', 'happy', 'keynote'):
        ink_poly(d, [P(-24, my-2), P(24, my-5), P(16, my+14), P(-16, my+14)], PAL['white'], PAL['ink'], max(2, int(3*s)))
    else:
        d.arc(R(0, my - 4, 18, 10), 15, 165, fill=PAL['ink'], width=max(3, int(4*s)))

    gl = c['glasses']
    if gl == 'rect_titanium':
        for gx in (-26, 26):
            ink_round(d, R(gx, -7, 21, 14), int(5*s), None, (34, 40, 54), max(3, int(3.8*s)))
        d.line([P(-5, -9), P(5, -9)], fill=(34, 40, 54), width=max(3, int(4*s)))
        d.line([P(-64, -10), P(-47, -8)], fill=(34, 40, 54), width=max(2, int(3*s)))
        d.line([P(47, -8), P(64, -10)], fill=(34, 40, 54), width=max(2, int(3*s)))
        if glint:
            gx_shift = ((t * 1.8) % 1.0) * 76 - 38
            d.line([P(gx_shift - 14, -18), P(gx_shift + 8, 6)], fill=(255, 255, 255), width=max(3, int(5*s)))
    elif gl == 'spy_shades' and expr not in ('shocked', 'caught'):
        for gx in (-26, 26):
            ink_poly(d, [P(gx-22, -18), P(gx+20, -14), P(gx+18, 6), P(gx-16, 6)], (16, 18, 28), PAL['ink'], max(2, int(3*s)))
            d.line([P(gx-12, -13), P(gx-2, 2)], fill=(255, 70, 120), width=max(2, int(3*s)))
        d.line([P(-6, -12), P(6, -12)], fill=PAL['ink'], width=max(3, int(3.5*s)))
    elif gl == 'cat_exec':
        for gx in (-26, 26):
            ink_round(d, R(gx, -7, 20, 13), int(6*s), None, (72, 42, 92), max(3, int(3.5*s)))
        d.line([P(-6, -9), P(6, -9)], fill=(72, 42, 92), width=max(2, int(3*s)))
    elif gl == 'visor':
        ink_round(d, R(0, -18, 56, 12), int(8*s), (42, 195, 96), PAL['ink'], max(2, int(3*s)))
    elif gl == 'cool_shades':
        for gx in (-26, 26):
            ink_round(d, R(gx, -7, 22, 13), int(3*s), (14, 16, 24), PAL['ink'], max(2, int(3*s)))
        d.line([P(-5, -9), P(5, -9)], fill=PAL['ink'], width=max(3, int(4*s)))

    if censor:
        ink_round(d, R(0, -8, 62, 16), int(2*s), (8, 10, 16), PAL['red'], max(2, int(2.5*s)))
        text_spr(spr, P(0, -8), 'CLASSIFIED', FONTS.get('mono', 12*s), fill=PAL['red'], stroke=1)

    if hs == 'jensen_sweep':
        pts = [P(-70, -12), P(-74, -52), P(-48, -86), P(-6, -98), P(38, -94), P(68, -68), P(74, -22), P(58, -46), P(28, -56), P(-14, -52), P(-48, -44), P(-62, -16)]
        ink_poly(d, pts, c['hair'], PAL['ink'], w_ink)
        d.polygon([P(-38, -76), P(10, -88), P(44, -76), P(16, -64)], fill=c['hair_hi'])
    elif hs == 'pompadour':
        pts = [P(-68, -14), P(-72, -55), P(-45, -88), P(12, -104), P(66, -84), P(84, -56), P(54, -46), P(14, -54), P(-32, -48), P(-56, -34)]
        ink_poly(d, pts, c['hair'], PAL['ink'], w_ink)
        d.polygon([P(-28, -76), P(22, -94), P(62, -74), P(24, -60)], fill=c['hair_hi'])
    elif hs == 'sleek_bob':
        pts = [P(-72, -12), P(-72, -58), P(-36, -88), P(22, -90), P(66, -66), P(74, -14), P(56, -42), P(16, -52), P(-46, -24)]
        ink_poly(d, pts, c['hair'], PAL['ink'], w_ink)
    elif hs == 'blonde_waves':
        pts = [P(-72, -10), P(-70, -58), P(-32, -88), P(32, -88), P(70, -58), P(72, -10), P(56, -46), P(12, -58), P(-12, -48), P(-54, -42)]
        ink_poly(d, pts, c['hair'], PAL['ink'], w_ink)
    elif hs == 'neat_part':
        pts = [P(-68, -16), P(-66, -56), P(-32, -86), P(26, -88), P(64, -62), P(68, -20), P(48, -48), P(-18, -56), P(-56, -36)]
        ink_poly(d, pts, c['hair'], PAL['ink'], w_ink)
    elif hs == 'cfo_bob':
        pts = [P(-70, -14), P(-68, -56), P(-28, -86), P(32, -86), P(68, -56), P(70, -14), P(52, -46), P(8, -56), P(-48, -42)]
        ink_poly(d, pts, c['hair'], PAL['ink'], w_ink)
    elif hs == 'messy_spiky':
        pts = [P(-68, -22), P(-78, -58), P(-44, -76), P(-28, -98), P(-6, -76), P(16, -102), P(36, -74), P(68, -82), P(70, -24), P(44, -48), P(-44, -48)]
        ink_poly(d, pts, c['hair'], PAL['ink'], w_ink)

    if sweat or expr in ('sweating', 'panicked', 'caught'):
        sw_y = -46 + abs(math.sin(t * 7)) * 12
        ink_poly(d, [P(52, sw_y-14), P(44, sw_y+2), P(52, sw_y+8), P(60, sw_y+2)], PAL['cyan'], PAL['ink'], 2)
    if expr == 'crying':
        for side in (-1, 1):
            ty_off = (t * 80) % 24
            d.rectangle(R(25*side, 22 + ty_off*0.5, 6, 22), fill=PAL['cyan'])
    if crown:
        pts = [P(-38, -82), P(-46, -124), P(-18, -104), P(0, -132), P(18, -104), P(46, -124), P(38, -82)]
        ink_poly(d, pts, PAL['gold'], PAL['ink'], max(2, w_ink-1))
        text_spr(spr, P(0, -96), 'INTERIM', FONTS.get('mono', 11*s), fill=PAL['ink'], stroke=0)

    if hand_prop == 'gpu':
        hx, hy = P(94, 128)
        ink_round(d, (hx-38*s, hy-24*s, hx+38*s, hy+24*s), int(6*s), (28, 38, 30), PAL['nv_green'], max(2, int(3*s)))
        ink_ellipse(d, hx-14*s, hy, 12*s, 12*s, (18, 22, 26), PAL['nv_green'], 2)
        ink_ellipse(d, hx+14*s, hy, 12*s, 12*s, (18, 22, 26), PAL['nv_green'], 2)
        text_spr(spr, (hx, hy-30*s), 'H200', FONTS.get('mono', 11*s), fill=PAL['nv_green'], stroke=2)
    elif hand_prop == 'memo':
        hx, hy = P(96, 128)
        ink_round(d, (hx-34*s, hy-42*s, hx+34*s, hy+32*s), int(4*s), (205, 42, 52), PAL['ink'], max(2, int(3*s)))
        text_spr(spr, (hx, hy-8*s), 'TOP\nSECRET', FONTS.get('mono', 11*s), fill=PAL['gold'], stroke=2)
    elif hand_prop == 'phone':
        hx, hy = P(98, 124)
        ink_round(d, (hx-22*s, hy-38*s, hx+22*s, hy+38*s), int(6*s), (20, 26, 40), PAL['cyan'], max(2, int(3*s)))
        text_spr(spr, (hx, hy), 'POST!', FONTS.get('mono', 10*s), fill=PAL['white'], stroke=1)
    elif hand_prop == 'extinguisher':
        hx, hy = P(98, 130)
        ink_round(d, (hx-18*s, hy-34*s, hx+18*s, hy+42*s), int(8*s), PAL['red'], PAL['ink'], max(2, int(3*s)))
        d.line([(hx, hy-34*s), (hx+22*s, hy-44*s)], fill=(220, 230, 245), width=max(2, int(4*s)))

    canvas.paste(spr, (int(cx - bw // 2), int(cy - bh * 0.44)), spr)

# ==============================================================================
# 5. GAME HUD (BOSS BAR, STAGE BANNER, DIALOGUE, CAPTIONS, SCROLLING TICKER)
# ==============================================================================
def draw_boss_hp(canvas, d, frac, val_str, label='NVDA MARKET CAP BOSS HP', flash=0.0):
    frac = clamp(frac)
    bx0, by0, bx1, by1 = 230, 10, 1050, 44
    col = PAL['nv_green'] if frac > 0.78 else (PAL['gold'] if frac > 0.55 else PAL['red'])
    if flash > 0:
        paste_glow(canvas, 640, 27, 170, PAL['red'], int(115 * flash))
    ink_round(d, (bx0, by0, bx1, by1), 9, (16, 20, 32), PAL['white'], 3)
    fill_w = int((bx1 - bx0 - 8) * frac)
    if fill_w > 6:
        ink_round(d, (bx0+4, by0+4, bx0+4+fill_w, by1-4), 6, col, PAL['ink'], 2)
    text_spr(canvas, (bx0 + 14, (by0+by1)//2), label, FONTS.get('mono', 14), fill=PAL['white'], stroke=3, anchor='lm')
    text_spr(canvas, (bx1 - 14, (by0+by1)//2), val_str, FONTS.get('mono', 17), fill=PAL['gold'] if frac < 0.8 else PAL['white'], stroke=3, anchor='rm')

def draw_stage_banner(canvas, d, num, title, sub, lt):
    if lt > 2.2:
        return
    enter = ease_out_back(clamp(lt / 0.40))
    exit_t = 1.0 - clamp((lt - 1.7) / 0.45)
    if enter * exit_t <= 0.05:
        return
    y = int(lerp(-60, 74, enter) if lt < 1.7 else lerp(74, -60, 1.0 - exit_t))
    ink_round(d, (250, y-24, 1030, y+24), 12, (12, 18, 36, 240), PAL['cyan'], 3)
    text_spr(canvas, (640, y-6), f"STAGE {num:02d} // {title}", FONTS.get('bold', 21), fill=PAL['gold'], stroke=3)
    text_spr(canvas, (640, y+13), sub, FONTS.get('mono', 12), fill=PAL['cyan'], stroke=2)

def draw_dialogue_box(canvas, d, speaker, role, text, accent, progress=1.0):
    box = (60, 536, 1220, 672)
    ink_round(d, box, 14, (12, 16, 30, 235), accent, 4)
    ink_round(d, (82, 512, 330, 548), 8, accent, PAL['ink'], 3)
    text_spr(canvas, (206, 530), speaker, FONTS.get('bold', 20), fill=PAL['ink'], stroke=0)
    ink_round(d, (342, 514, 595, 546), 8, (18, 24, 42), accent, 2)
    text_spr(canvas, (468, 530), role, FONTS.get('mono', 13), fill=accent, stroke=1)
    shown = text[:max(1, int(len(text) * clamp(progress)))]
    font = FONTS.get('bold', 24)
    lines = wrap_lines(shown, font, 1090)
    for i, ln in enumerate(lines[:3]):
        text_spr(canvas, (92, 580 + i * 31), ln, font, fill=PAL['white'], stroke=3, anchor='lm')

def draw_caption(canvas, d, text, accent=PAL['nv_green']):
    font = FONTS.get('bold', 25)
    lines = wrap_lines(text, font, 1060)[:2]
    h_box = 42 + len(lines) * 32
    y1 = 672
    y0 = y1 - h_box
    ink_round(d, (90, y0, 1190, y1), 14, (8, 12, 22, 230), accent, 3)
    for i, ln in enumerate(lines):
        text_spr(canvas, (640, y0 + 26 + i * 32), ln, font, fill=PAL['white'], stroke=3)

_TICKER_STR = "BREAKING: NVDA MARKET CAP VOLATILITY // MEGASPEED PROBE // COLETTE KRESS NAMED INTERIM CEO // -$855B PEAK DROP // 242 HASHTAGS TRENDING //   "
_TICKER_RIBBON = None
_TICKER_W = 0
def draw_ticker(canvas, d, t):
    global _TICKER_RIBBON, _TICKER_W
    if _TICKER_RIBBON is None:
        font = FONTS.get('mono', 16)
        _TICKER_W = int(_DUMMY_DRAW.textbbox((0, 0), _TICKER_STR, font=font)[2])
        _TICKER_RIBBON = Image.new('RGB', (_TICKER_W * 2, 34), (16, 18, 28))
        td = ImageDraw.Draw(_TICKER_RIBBON)
        td.text((0, 8), _TICKER_STR + _TICKER_STR, font=font, fill=PAL['gold'])
    y0 = 684
    off = int((t * 145) % max(100, _TICKER_W))
    strip = _TICKER_RIBBON.crop((off, 0, off + (W - 170), 34))
    canvas.paste(strip, (170, y0 + 2))
    d.line([(0, y0), (W, y0)], fill=PAL['red'], width=3)
    d.rectangle((0, y0, 170, 720), fill=PAL['red'])
    text_spr(canvas, (85, y0 + 18), "LIVE DRAMA", FONTS.get('bold', 17), fill=PAL['white'], stroke=2)

# ==============================================================================
# 6. 12-SCENE STORYBOARD & FRAME RENDERER
# ==============================================================================
SCENES = [
    {'id': 1, 'title': "DENNY'S TO $4.5 TRILLION", 'sub': "ORIGIN SPEEDRUN (1993 - 2026)", 'bg': 'dennys', 'hp': 1.0, 'hp_lbl': '$4.50T',
     'beats': [
         ("narrator", "1993. Inside a greasy Denny's booth, Jensen Huang sketched a gaming chip on a paper napkin.", 6.0, None),
         ("narrator", "Why did GPUs conquer AI? A CPU moves one brick at a time. A GPU unleashes thousands of parallel cores at once!", 7.2, None),
         ("jensen",   "And then the black leather jacket dropped from heaven! Plus nine-nine-nine charisma!", 6.2, 'ching'),
         ("narrator", "Thirty-three years later, that napkin sketch hit four-point-five trillion dollars — the biggest boss in tech.", 7.0, 'ching'),
     ]},
    {'id': 2, 'title': "THE AI KINGMAKER", 'sub': "CIRCULAR MONEY WHEEL & GTC", 'bg': 'keynote', 'hp': 1.0, 'hp_lbl': '$4.50T',
     'beats': [
         ("narrator", "On the keynote stage, Jensen wasn't just a CEO. Wall Street treated him like the AI Kingmaker.", 6.2, None),
         ("narrator", "Watch the infinite AI money glitch: Nvidia invests cash into AI startups, who immediately spend that cash buying Nvidia chips!", 7.6, 'ching'),
         ("jensen",   "One trillion dollar order backlog, baby! What could possibly go wrong?", 5.5, None),
         ("narrator", "Spoiler alert: whenever someone says 'what could go wrong' in a documentary, federal alarms are about to ring.", 6.8, 'alarm'),
     ]},
    {'id': 3, 'title': "THE SINGAPORE LOOPHOLE", 'sub': "MEGASPEED & EXPORT CONTROLS", 'bg': 'warroom', 'hp': 0.98, 'hp_lbl': '$4.42T',
     'beats': [
         ("narrator", "Enter Player Two: Alice Huang, executive at Singapore data center startup Megaspeed.", 6.0, None),
         ("narrator", "Here's the export loophole: U.S. bans block direct chip shipments to China, so Megaspeed bought billions of GPUs in Singapore and rented out the compute remotely!", 9.0, 'alarm'),
         ("narrator", "By December 2023, spy hunters noticed Jensen and Alice sharing cozy dinners in Asia.", 6.4, None),
         ("narrator", "And across Washington D.C., intelligence dashboards instantly turned crimson red.", 5.8, 'alarm'),
     ]},
    {'id': 4, 'title': "MARCO'S CLASSIFIED MEMO", 'sub': "SPRING 2026 // SITUATION ROOM", 'bg': 'warroom', 'hp': 0.95, 'hp_lbl': '$4.28T',
     'beats': [
         ("narrator", "Spring 2026. Secretary of State Marco Rubio walks into the Situation Room holding a red-hot classified folder.", 6.6, None),
         ("rubio",    "Electronic surveillance flags warn Alice Huang may be a Chinese intelligence asset funneling secrets to Beijing!", 7.0, 'slam'),
         ("narrator", "Commerce probes, Justice Department files, red yarn everywhere — the Pentagon was sweating bullets.", 6.4, None),
         ("narrator", "Yet Wall Street knew zero percent of this while Nvidia kept printing all-time highs.", 5.8, None),
     ]},
    {'id': 5, 'title': "AIR FORCE ONE: ALASKA TWIST", 'sub': "MAY 2026 // ANCHORAGE REFUEL", 'bg': 'sky', 'hp': 0.94, 'hp_lbl': '$4.23T',
     'beats': [
         ("narrator", "May 2026. Rubio briefs President Trump aboard Air Force One right before an Anchorage refueling stop.", 6.4, None),
         ("narrator", "Plot twist! Jensen wasn't even on the official China trip list — then suddenly hops onto the plane in Alaska!", 7.0, 'ching'),
         ("narrator", "CNBC ran a headline claiming Jensen was left off the guest list. Bad idea.", 5.5, None),
         ("trump",    "CNBC said Jensen wasn't invited? FAKE NEWS!! Jensen is literally sitting right here on Air Force One!", 6.8, 'slam'),
     ]},
    {'id': 6, 'title': "THE NYT BOMBSHELL", 'sub': "OCT 29 - NOV 5, 2026", 'bg': 'news', 'hp': 0.90, 'hp_lbl': '$4.05T',
     'beats': [
         ("narrator", "October 29, 2026. The New York Times drops a front-page nuke exposing the suspected Chinese spy probe.", 6.6, 'slam'),
         ("narrator", "U.S. Congress demands a closed-door briefing while Beijing fires back calling the story a smear!", 6.6, None),
         ("trader",   "Hold on... our four-trillion-dollar AI king is starring in an espionage thriller?!", 6.0, 'alarm'),
         ("narrator", "The green HP bar cracks for the first time as institutional investors hover over the sell button.", 6.2, None),
     ]},
    {'id': 7, 'title': "CONFESSION & 5-MIN LAWSUIT", 'sub': "NOV 8-10, 2026 // -$190B DAY", 'bg': 'dark', 'hp': 0.85, 'hp_lbl': '$3.85T',
     'beats': [
         ("jensen",   "Sunday night email to staff: I was unfaithful to my wife. I am deeply sorry.", 5.8, None),
         ("narrator", "Nvidia's board launches an investigation while simultaneously declaring full confidence in him. Classic corporate split-brain!", 7.2, 'scratch'),
         ("narrator", "Monday market open: Nvidia stock dives 4.3 percent, erasing one hundred ninety billion dollars in one day!", 6.8, 'alarm'),
         ("trader",   "Four oh five PM! A shareholder class-action lawsuit drops five minutes after the closing bell!", 6.2, 'slam'),
     ]},
    {'id': 8, 'title': "THE SAN JOSE HOTEL VIDEO", 'sub': "NOV 11 // ENTER KIMBERLY POWELL", 'bg': 'cctv', 'hp': 0.82, 'hp_lbl': '$3.70T',
     'beats': [
         ("narrator", "Wednesday, November 11. The New York Times hits Nvidia with a second steel chair!", 5.8, 'slam'),
         ("narrator", "A second reported affair — with Kimberly Powell, Nvidia's VP of Healthcare and direct report to Jensen.", 6.8, None),
         ("narrator", "Caught on phone video at a San Jose conference hotel, while security allegedly offered the filmer an N.D.A.!", 7.0, 'alarm'),
         ("narrator", "Why did this detonate the board? Jensen had sixty direct reports under one boss — making a secret relationship a legal HR nightmare.", 7.8, None),
     ]},
    {'id': 9, 'title': "WEDNESDAY BOARDROOM KO", 'sub': "NOV 12 // -$855B CRIT HIT!", 'bg': 'court', 'hp': 0.72, 'hp_lbl': '$3.25T',
     'beats': [
         ("narrator", "Wednesday night emergency board meeting. Red lights flashing. Thirty-three years of empire on the table.", 6.4, 'alarm'),
         ("narrator", "Thursday morning: Jensen Huang resigns effective immediately! The iconic leather jacket goes straight into the museum!", 7.0, 'slam'),
         ("narrator", "Shares crash up to twelve percent intraday — bringing total losses from peak to eight hundred fifty-five billion dollars!", 7.0, 'slam'),
         ("rival",    "Meanwhile AMD, Intel, and Broadcom hit the victory emote as billions rotate across Wall Street!", 6.2, 'ching'),
     ]},
    {'id': 10, 'title': "INTERIM BOSS COLETTE KRESS", 'sub': "CLEANUP ON AISLE $4 TRILLION", 'bg': 'keynote', 'hp': 0.74, 'hp_lbl': '$3.34T',
     'beats': [
         ("colette",  "Wait, I'm the CFO AND Interim CEO now?! Hand me a fire extinguisher and a much bigger spreadsheet!", 6.6, 'alarm'),
         ("narrator", "Harvey Jones steps in as Nvidia's first board chair to stabilize the ship after the shock exit.", 6.4, None),
         ("narrator", "Headhunters spin the permanent CEO roulette wheel: Ian Buck? Arm boss Rene Haas? An outside titan?", 6.8, None),
         ("narrator", "Because flattening a sixty-direct-report empire takes more than an interim gold crown.", 5.8, None),
     ]},
    {'id': 11, 'title': "THE COSMIC AI MEME IRONY", 'sub': "242 HASHTAGS & DOJ TWIST", 'bg': 'news', 'hp': 0.75, 'hp_lbl': '$3.38T',
     'beats': [
         ("narrator", "Over two hundred forty hashtags exploded across social media, turning Silicon Valley into a meme factory.", 6.4, None),
         ("narrator", "And here's the cosmic irony: the internet roasted Jensen with millions of AI memes — literally rendered on Nvidia's own GPUs!", 7.2, 'ching'),
         ("narrator", "Plot twist! The DOJ and CNN later noted prosecutors STILL hadn't proven Alice Huang was actually a spy!", 6.8, 'scratch'),
         ("narrator", "Meaning the empire didn't fall to a proven spy — it fell to secrecy, poor governance, and one hotel camcorder.", 6.8, None),
     ]},
    {'id': 12, 'title': "SINGLE POINT OF FAILURE", 'sub': "MISSION REPORT // LESSON LEARNED", 'bg': 'sunset', 'hp': 0.75, 'hp_lbl': '$3.38T',
     'beats': [
         ("narrator", "Thirty-three years at the helm. Four-point-five trillion peak. Half a trillion dollars wiped out in a week.", 6.8, None),
         ("narrator", "Outside Santa Clara headquarters, fans left flowers beside a glass museum case of an era gone by.", 6.2, None),
         ("narrator", "The core lesson for every founder and investor? Never build a trillion-dollar empire with a single point of failure!", 7.2, 'ching'),
         ("narrator", "One jacket leaves the stage, and the AI chip war just became a free-for-all. Subscribe for episode two!", 6.8, None),
     ]},
]

def render_scene_frame(sc_idx, lt, beat_idx, beat_t, beat_dur, active_speaker, active_text, tts_talking=False):
    scene = SCENES[sc_idx]
    canvas = get_bg(scene['bg'])
    d = ImageDraw.Draw(canvas, 'RGBA')
    t = lt
    sid = scene['id']
    talk = (0.4 + 0.55 * abs(math.sin(t * 17.0))) if (active_speaker != 'narrator' and tts_talking) else 0.0
    zoom, pan_x, pan_y, shake = 1.0, 0.0, 0.0, 0.0

    if sid == 1:
        has_jacket = (beat_idx >= 2 and beat_t > 0.8)
        draw_character(canvas, 'jensen', 255, 300, scale=0.86, expr='keynote' if has_jacket else 'smug',
                       talk=talk, t=t, glint=has_jacket, no_jacket=(not has_jacket))
        ink_round(d, (90, 418, 520, 505), 16, (118, 48, 38), PAL['ink'], 4)
        ink_ellipse(d, 405, 442, 42, 13, PAL['cream'], PAL['ink'], 3)
        for py in (434, 424, 414):
            ink_ellipse(d, 405, py, 32, 9, (226, 164, 72), PAL['ink'], 2)
        ink_round(d, (396, 402, 414, 410), 2, PAL['gold'], PAL['ink'], 2)
        ink_round(d, (462, 412, 496, 452), 6, PAL['white'], PAL['ink'], 3)
        for st in range(3):
            sx = 472 + st*8 + math.sin(t*5+st)*4
            sy = 398 - ((t*30+st*10)%24)
            d.ellipse((sx-3, sy-3, sx+3, sy+3), fill=(255, 255, 255, 140))
        ink_round(d, (120, 434, 215, 486), 4, PAL['cream'], PAL['ink'], 2)
        d.rectangle((142, 446, 192, 474), outline=PAL['nv_green'], width=3)
        if beat_idx == 2 and beat_t < 1.2:
            jy = lerp(-120, 385, ease_out_back(clamp(beat_t / 0.8)))
            ink_round(d, (180, jy-34, 330, jy+34), 14, (28, 32, 44), PAL['nv_green'], 4)
            text_spr(canvas, (255, jy), "LEATHER JACKET\n+999 CHARISMA", FONTS.get('mono', 15), fill=PAL['nv_green'], stroke=2)
            if beat_t > 0.75: shake = 8.0 * (1.2 - beat_t)
        ink_round(d, (545, 135, 1220, 492), 16, (12, 18, 34, 240), PAL['nv_green'], 4)
        text_spr(canvas, (882, 165), "WHY GPUs CONQUERED AI (CPU vs GPU)", FONTS.get('bold', 22), fill=PAL['gold'], stroke=3)
        ink_round(d, (570, 198, 865, 468), 12, (20, 28, 48), PAL['cyan'], 3)
        text_spr(canvas, (717, 224), "CPU (1-8 BIG CORES)", FONTS.get('mono', 16), fill=PAL['cyan'], stroke=2)
        cpu_x = lerp(615, 815, (t * 0.45) % 1.0)
        ink_round(d, (cpu_x-22, 315, cpu_x+22, 359), 6, PAL['cyan'], PAL['ink'], 3)
        text_spr(canvas, (717, 432), "1 TASK AT A TIME...", FONTS.get('mono', 14), fill=PAL['muted'], stroke=1)
        ink_round(d, (890, 198, 1195, 468), 12, (16, 34, 24), PAL['nv_green'], 3)
        text_spr(canvas, (1042, 224), "GPU (1000s PARALLEL CORES)", FONTS.get('mono', 15), fill=PAL['nv_green'], stroke=2)
        for r in range(4):
            for c in range(6):
                gx, gy = 925 + c * 46, 268 + r * 36
                pulse = 0.5 + 0.5 * math.sin(t * 10 + r + c)
                ink_round(d, (gx-15, gy-10, gx+15, gy+10), 4, lerp_col(PAL['nv_dark'], PAL['nv_green'], pulse), PAL['ink'], 2)
        text_spr(canvas, (1042, 432), "ALL MATRIX MATH AT ONCE!", FONTS.get('mono', 14), fill=PAL['nv_green'], stroke=2)
        if beat_idx >= 2:
            draw_particles(canvas, d, t, (440, 350), 7, 'cash', seed=11, upward=True)

    elif sid == 2:
        for sx in (260, 1020):
            ang = math.sin(t * 1.8 + sx) * 0.28
            d.polygon([(sx, 0), (sx + math.sin(ang)*520 - 150, 720), (sx + math.sin(ang)*520 + 150, 720)], fill=(118, 225, 0, 28))
        draw_character(canvas, 'jensen', 275, 325, scale=1.02, expr='keynote', talk=talk, t=t, glint=True, hand_prop='gpu')
        draw_particles(canvas, d, t, (410, 260), 7, 'cash', seed=22, upward=True)
        wcx, wcy, wr, r_node = 890, 315, 130, 162
        ink_ellipse(d, wcx, wcy, 198, 198, (14, 20, 36, 225), PAL['cyan'], 3)
        text_spr(canvas, (wcx, 88), "THE INFINITE AI MONEY WHEEL", FONTS.get('bold', 24), fill=PAL['gold'], stroke=3)
        d.ellipse((wcx-wr, wcy-wr, wcx+wr, wcy+wr), outline=PAL['nv_green'], width=5)
        orb_ang = t * 1.9
        draw_gpu_card(canvas, d, wcx + math.cos(orb_ang)*wr, wcy + math.sin(orb_ang)*wr, 0.34, t, 'H200')
        for ang, lbl, col in [(0, "NVIDIA\nINVESTS $$", PAL['nv_green']), (2.094, "AI STARTUPS\n& CLOUDS", PAL['cyan']), (4.188, "BUY MORE\nNVIDIA GPUs!", PAL['gold'])]:
            nx, ny = wcx + math.cos(ang - 1.57)*r_node, wcy + math.sin(ang - 1.57)*r_node
            ink_round(d, (nx-82, ny-34, nx+82, ny+34), 12, (18, 26, 46), col, 4)
            text_spr(canvas, (nx, ny), lbl, FONTS.get('bold', 15), fill=PAL['white'], stroke=2)
        text_spr(canvas, (wcx, wcy), "STOCK\nGOES UP!", FONTS.get('bold', 21), fill=PAL['nv_green'], stroke=3)

    elif sid == 3:
        ink_round(d, (46, 86, 860, 495), 16, (10, 18, 30, 235), PAL['cyan'], 3)
        text_spr(canvas, (453, 114), "HOW THE EXPORT LOOPHOLE ALLEGEDLY WORKED", FONTS.get('bold', 21), fill=PAL['gold'], stroke=3)
        rx, ry = 530, 295
        for rr in (65, 120, 175):
            d.ellipse((rx-rr, ry-rr, rx+rr, ry+rr), outline=(0, 235, 255, 65), width=2)
        sw = t * 2.4
        d.line([(rx, ry), (rx + math.cos(sw)*180, ry + math.sin(sw)*180)], fill=PAL['nv_green'], width=3)
        d.line([(155, 280), (155, 445), (732, 445), (732, 285)], fill=PAL['amber'], width=4)
        p_t = (t * 0.45) % 1.0
        draw_gpu_card(canvas, d, lerp(180, 720, p_t), 445, 0.30, t, 'GPU', PAL['nv_green'] if p_t < 0.45 else PAL['red'])
        ink_round(d, (75, 190, 235, 275), 12, (20, 46, 92), PAL['cyan'], 3)
        text_spr(canvas, (155, 232), "USA\nNVIDIA CHIPS", FONTS.get('bold', 16), fill=PAL['white'], stroke=2)
        d.line([(395, 165), (395, 310)], fill=PAL['red'], width=8)
        text_spr(canvas, (395, 148), "EXPORT BAN", FONTS.get('mono', 14), fill=PAL['red'], stroke=2)
        d.line([(235, 232), (382, 232)], fill=PAL['red'], width=4)
        text_spr(canvas, (315, 210), "BLOCKED!", FONTS.get('mono', 13), fill=PAL['red'], stroke=2)
        ink_round(d, (295, 340, 515, 418), 12, (36, 18, 42), PAL['magenta'], 3)
        text_spr(canvas, (405, 379), "SINGAPORE\nMEGASPEED", FONTS.get('bold', 16), fill=PAL['magenta'], stroke=2)
        ink_round(d, (640, 190, 825, 280), 12, (74, 18, 28), PAL['red'], 3)
        text_spr(canvas, (732, 235), "CHINA\nAI ACCESS?", FONTS.get('bold', 16), fill=PAL['gold'], stroke=2)
        draw_character(canvas, 'alice', 1055, 310, scale=0.95, expr='smug', talk=talk, t=t, censor=(beat_idx == 0))
        if beat_idx >= 2:
            draw_particles(canvas, d, t, (915, 260), 6, 'heart', seed=33, upward=True)

    elif sid == 4:
        draw_speed_lines(d, 950, 290, t, PAL['red'], 24, 210)
        ink_round(d, (55, 92, 745, 495), 14, (72, 48, 32), PAL['gold'], 5)
        text_spr(canvas, (400, 122), "INTEL BRIEFING // RED YARN BOARD", FONTS.get('mono', 19), fill=PAL['gold'], stroke=3)
        cards = [(180, 215, "JENSEN"), (590, 205, "ALICE H."), (220, 395, "MEGASPEED"), (580, 395, "BEIJING?!")]
        for i in range(len(cards)):
            for j in range(i+1, len(cards)):
                d.line([(cards[i][0], cards[i][1]), (cards[j][0], cards[j][1])], fill=PAL['red'], width=4)
        for cx, cy, lbl in cards:
            ink_round(d, (cx-88, cy-38, cx+88, cy+38), 8, PAL['cream'], PAL['ink'], 3)
            ink_ellipse(d, cx, cy-28, 8, 8, PAL['red'], PAL['ink'], 2)
            text_spr(canvas, (cx, cy+6), lbl, FONTS.get('bold', 20), fill=PAL['ink'], stroke=0)
        draw_character(canvas, 'rubio', 990, 315, scale=0.98, expr='determined', talk=talk, t=t, hand_prop='memo')
        if beat_idx >= 1:
            draw_stamp(canvas, d, "TOP SECRET", 400, 305, PAL['red'], beat_t)

    elif sid == 5:
        for i in range(7):
            cx = 1280 - ((t * 280 + i * 230) % 1560)
            cy = 120 + (i % 3) * 110
            ink_ellipse(d, cx, cy, 85, 32, (235, 245, 255), (140, 175, 220), 2)
        px, py = 460 + math.sin(t*2.2)*35, 225 + math.cos(t*2.8)*14
        draw_plane(canvas, d, px, py, 1.45, t)
        if beat_idx == 1:
            jx = lerp(120, px + 30, clamp(beat_t / 2.5))
            jy = lerp(520, py + 20, ease_out_cubic(clamp(beat_t / 2.5)))
            draw_character(canvas, 'jensen', jx, jy, scale=0.45, expr='smug', t=t, glint=True)
        if beat_idx >= 1:
            draw_character(canvas, 'trump', 1030, 330, scale=0.95, expr='angry' if beat_idx >= 2 else 'smug', talk=talk, t=t, hand_prop='phone')
        if beat_idx >= 2:
            ink_round(d, (80, 340, 740, 495), 14, (22, 26, 46, 240), PAL['cyan'], 4)
            text_spr(canvas, (410, 376), "CNBC: 'JENSEN LEFT OFF CHINA TRIP!'", FONTS.get('mono', 19), fill=PAL['white'], stroke=2)
        if beat_idx == 3:
            draw_stamp(canvas, d, "FAKE NEWS!!", 410, 435, PAL['red'], beat_t)
            if beat_t < 0.45: shake = 9.0

    elif sid == 6:
        if beat_idx == 0:
            sc_f = ease_out_back(clamp(beat_t / 0.6))
            nw, nh = int(760 * sc_f), int(410 * sc_f)
            ink_round(d, (640-nw//2, 290-nh//2, 640+nw//2, 290+nh//2), 10, PAL['cream'], PAL['ink'], 6)
            if sc_f > 0.5:
                text_spr(canvas, (640, 140), "THE NEW YORK TIMES // OCT 29, 2026", FONTS.get('serif', 28), fill=PAL['ink'], stroke=0)
                d.line([(290, 168), (990, 168)], fill=PAL['ink'], width=4)
                text_spr(canvas, (640, 245), "JENSEN HUANG TARGETED IN\nALLEGED CHINA SPY PLOT", FONTS.get('bold', 36), fill=PAL['red'], stroke=2)
                text_spr(canvas, (640, 355), "U.S. Officials Scrutinize Ties to Megaspeed Exec", FONTS.get('reg', 20), fill=PAL['ink'], stroke=0)
                draw_stamp(canvas, d, "BOMBSHELL!", 860, 405, PAL['red'], beat_t - 0.5)
        else:
            panels = [(60, 96, 430, 490, "U.S. CONGRESS", PAL['gold'], 'rubio', 'determined'),
                      (455, 96, 825, 490, "MEGASPEED / BEIJING", PAL['magenta'], 'alice', 'angry'),
                      (850, 96, 1220, 490, "WALL STREET", PAL['red'], 'trader', 'panicked')]
            for x0, y0, x1, y1, lbl, col, cid, ex in panels:
                ink_round(d, (x0, y0, x1, y1), 14, (16, 20, 34), col, 4)
                text_spr(canvas, ((x0+x1)//2, y0+28), lbl, FONTS.get('mono', 17), fill=col, stroke=2)
                draw_character(canvas, cid, (x0+x1)//2, 325, scale=0.82, expr=ex, talk=talk if beat_idx >= 2 and cid == 'trader' else 0, t=t, sweat=(cid == 'trader'))
            if beat_idx >= 2:
                draw_particles(canvas, d, t, (1175, 290), 5, 'alert', seed=66, upward=True)

    elif sid == 7:
        draw_character(canvas, 'jensen', 235, 330, scale=0.92, expr='crying' if beat_idx == 0 else 'sweating', talk=talk, t=t, sweat=True)
        if beat_idx == 0:
            ink_round(d, (430, 102, 1210, 485), 14, (242, 245, 252), PAL['cyan'], 4)
            d.rectangle((430, 102, 1210, 150), fill=(26, 36, 62))
            text_spr(canvas, (460, 126), "FROM: jensen@nvidia.com  //  SUBJECT: APOLOGY", FONTS.get('mono', 16), fill=PAL['white'], stroke=1, anchor='lm')
            msg = '"To my family and Nvidia colleagues:\nI was unfaithful to my wife.\nThere is no excuse for what I did.\nI am deeply sorry."'
            text_spr(canvas, (820, 305), msg, FONTS.get('serif', 25), fill=PAL['ink'], stroke=0)
        elif beat_idx == 1:
            ink_round(d, (450, 110, 1190, 475), 16, (20, 26, 46), PAL['gold'], 4)
            text_spr(canvas, (820, 165), "NVIDIA BOARD STATEMENT:", FONTS.get('mono', 22), fill=PAL['gold'], stroke=2)
            text_spr(canvas, (820, 255), "1. WE ARE LAUNCHING AN\nINDEPENDENT PROBE!", FONTS.get('bold', 28), fill=PAL['red'], stroke=2)
            text_spr(canvas, (820, 375), "2. ALSO WE HAVE FULL\nCONFIDENCE IN JENSEN! :D", FONTS.get('bold', 28), fill=PAL['nv_green'], stroke=2)
        else:
            draw_chart(canvas, d, (440, 102, 1210, 485), [100, 99, 101, 98, 97, 89, 83, 81, 79], PAL['red'], "NVDA MONDAY DROP: -4.3%", "-$190B IN 1 DAY!")
            if beat_idx == 3:
                draw_stamp(canvas, d, "CLASS ACTION 4:05 PM!", 825, 300, PAL['gold'], beat_t - 0.4)
                if 0.4 < beat_t < 0.8: shake = 9.0

    elif sid == 8:
        if beat_idx < 3:
            ink_round(d, (55, 96, 1225, 495), 8, (12, 24, 26), PAL['cyan'], 4)
            for (bx, by, dx, dy) in [(75, 114, 26, 26), (1205, 114, -26, 26), (75, 477, 26, -26), (1205, 477, -26, -26)]:
                d.line([(bx, by), (bx+dx, by)], fill=PAL['white'], width=3)
                d.line([(bx, by), (bx, by+dy)], fill=PAL['white'], width=3)
            text_spr(canvas, (98, 134), "● REC  03:14:26 // SAN JOSE HOTEL", FONTS.get('mono', 18), fill=PAL['red'], stroke=2, anchor='lm')
            draw_character(canvas, 'jensen', 440, 318, scale=0.92, expr='caught', t=t, blush=True, sweat=True)
            draw_character(canvas, 'kimberly', 740, 318, scale=0.92, expr='caught', talk=talk, t=t, blush=True, flip=True)
            draw_particles(canvas, d, t, (590, 260), 6, 'heart', seed=82, upward=True)
            if beat_idx == 2:
                draw_stamp(canvas, d, "OFFERED N.D.A.!", 1015, 255, PAL['gold'], beat_t)
        else:
            ink_round(d, (60, 96, 720, 492), 14, (14, 18, 32), PAL['red'], 4)
            text_spr(canvas, (390, 126), "WHY THIS BROKE THE BOARD: GOVERNANCE", FONTS.get('bold', 20), fill=PAL['gold'], stroke=2)
            ink_round(d, (300, 160, 480, 210), 10, PAL['nv_green'], PAL['ink'], 3)
            text_spr(canvas, (390, 185), "CEO (JENSEN)", FONTS.get('bold', 18), fill=PAL['ink'], stroke=0)
            for i in range(12):
                ex = 105 + i * 52
                col = PAL['magenta'] if i == 6 else PAL['cyan']
                d.line([(390, 210), (ex, 350)], fill=col, width=3 if i == 6 else 2)
                ink_round(d, (ex-18, 350, ex+18, 390), 6, col, PAL['ink'], 2)
            text_spr(canvas, (390, 440), "60 DIRECT REPORTS TO ONE BOSS!\nINTERNAL AFFAIR = LEGAL & HR CRISIS", FONTS.get('mono', 16), fill=PAL['red'], stroke=2)
            draw_character(canvas, 'kimberly', 990, 315, scale=0.92, expr='sweating', t=t, sweat=True)

    elif sid == 9:
        draw_speed_lines(d, 640, 280, t, PAL['red'] if beat_idx < 3 else PAL['nv_green'], 36, 180)
        if beat_idx == 0:
            draw_character(canvas, 'jensen', 350, 315, scale=0.96, expr='panicked', t=t, sweat=True)
            draw_character(canvas, 'colette', 930, 315, scale=0.96, expr='shocked', t=t, flip=True)
            draw_stamp(canvas, d, "EMERGENCY MEETING!", 640, 250, PAL['red'], beat_t)
        elif beat_idx in (1, 2):
            draw_character(canvas, 'jensen', 310, 320, scale=0.9, expr='sad', t=t, no_jacket=True)
            draw_jacket_museum(canvas, d, 920, 305, t, "1993 - 2026\nJACKET RETIRED")
            draw_stamp(canvas, d, "RESIGNED!!" if beat_idx == 1 else "-$855B CRIT HIT!", 620, 185, PAL['red'], beat_t)
            if beat_t < 0.5: shake = 10.0
        else:
            draw_chart(canvas, d, (60, 100, 620, 485), [100, 96, 92, 85, 76, 68, 63], PAL['red'], "NVDA CRASH", "-$855B PEAK LOSS!")
            ink_round(d, (650, 100, 1220, 485), 14, (14, 34, 22), PAL['nv_green'], 4)
            text_spr(canvas, (935, 134), "RIVALS VICTORY SCREEN!", FONTS.get('bold', 24), fill=PAL['nv_green'], stroke=3)
            draw_character(canvas, 'rival', 935, 325, scale=0.92, expr='money_eyes', talk=talk, t=t)
            draw_particles(canvas, d, t, (1120, 280), 8, 'cash', seed=99, upward=True)

    elif sid == 10:
        draw_character(canvas, 'colette', 310, 325, scale=0.98, expr='panicked' if beat_idx == 0 else 'determined',
                       talk=talk, t=t, crown=True, sweat=(beat_idx == 0), hand_prop='extinguisher')
        ink_round(d, (600, 102, 1220, 485), 16, (16, 22, 40, 235), PAL['amber'], 4)
        text_spr(canvas, (910, 138), "WHO BECOMES PERMANENT CEO?", FONTS.get('bold', 22), fill=PAL['gold'], stroke=3)
        cands = ["COLETTE KRESS (CFO)", "IAN BUCK (AI/CUDA)", "RENE HAAS (ARM CEO)", "MYSTERY OUTSIDER?"]
        sel = int(t * 4.0) % len(cands)
        for i, name in enumerate(cands):
            ry0 = 175 + i * 70
            is_sel = (i == sel)
            ink_round(d, (645, ry0, 1175, ry0+54), 10, (44, 68, 32) if is_sel else (24, 30, 52),
                      PAL['nv_green'] if is_sel else PAL['muted'], 3)
            text_spr(canvas, (910, ry0+27), (">> " if is_sel else "") + name, FONTS.get('mono', 19),
                     fill=PAL['nv_green'] if is_sel else PAL['white'], stroke=2)

    elif sid == 11:
        for i in range(4):
            cx = 220 + (i % 2) * 340
            cy = 185 + (i // 2) * 185 + math.sin(t * 4 + i) * 10
            ink_round(d, (cx-145, cy-72, cx+145, cy+72), 12, (20, 26, 48), PAL['magenta'] if i % 2 else PAL['cyan'], 3)
            draw_gpu_card(canvas, d, cx-65, cy, 0.52, t, 'GPU', PAL['nv_green'])
            text_spr(canvas, (cx+65, cy), f"MEME #{i+1}\n#242 TREND", FONTS.get('mono', 16), fill=PAL['gold'], stroke=2)
        draw_character(canvas, 'jensen', 990, 320, scale=0.95, expr='shocked' if beat_idx >= 2 else 'crying', t=t, sweat=True)
        if beat_idx >= 2:
            draw_stamp(canvas, d, "NO SPY PROOF YET?!", 520, 290, PAL['cyan'], beat_t)

    elif sid == 12:
        ink_round(d, (75, 102, 720, 485), 16, (16, 12, 34, 235), PAL['cyan'], 4)
        text_spr(canvas, (397, 138), "MISSION REPORT // FINAL STATS", FONTS.get('bold', 25), fill=PAL['gold'], stroke=3)
        stats = [("YEARS AT HELM:", "33 YEARS", PAL['white']), ("PEAK VALUATION:", "$4.50 TRILLION", PAL['nv_green']),
                 ("WEEKLY WIPEOUT:", "-$500B+ (PEAK -$855B)", PAL['red']), ("CORE LESSON:", "DON'T BE 1 POINT OF FAILURE!", PAL['cyan'])]
        for i, (k, v, col) in enumerate(stats):
            sy = 205 + i * 68
            text_spr(canvas, (105, sy), k, FONTS.get('mono', 17), fill=PAL['muted'], stroke=2, anchor='lm')
            text_spr(canvas, (690, sy), v, FONTS.get('bold', 19), fill=col, stroke=2, anchor='rm')
        draw_jacket_museum(canvas, d, 990, 305, t, "ONE JACKET\nERA OVER")
        if beat_idx >= 1:
            draw_flowers(d, 855, 442, t)

    draw_stage_banner(canvas, d, scene['id'], scene['title'], scene['sub'], lt)
    draw_boss_hp(canvas, d, scene['hp'], scene['hp_lbl'], flash=1.0 if (sid in (7, 9) and beat_idx >= 1) else 0.0)
    if active_speaker == 'narrator':
        draw_caption(canvas, d, active_text, PAL['nv_green'] if sid < 6 else PAL['gold'])
    else:
        ch = CHARS[active_speaker]
        draw_dialogue_box(canvas, d, ch['name'], ch['role'], active_text, ch['accent'], clamp(beat_t / 1.4))
    draw_ticker(canvas, d, t)
    if lt < 0.25:
        zoom = lerp(1.10, 1.0, ease_out_cubic(lt / 0.25))
    return apply_camera(canvas, zoom=zoom, pan_x=pan_x, pan_y=pan_y, shake=shake, t=t)

# ==============================================================================
# 7. CROSS-PLATFORM DEFAULT TTS + PROCEDURAL SOUNDTRACK & SFX MIXER
# ==============================================================================
def _read_wav_as_float(path, target_sr=SAMPLE_RATE):
    with wave.open(path, 'rb') as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if not raw:
        return np.zeros(0, dtype=np.float32)
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        return np.zeros(0, dtype=np.float32)
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    if sr != target_sr and len(arr) > 1:
        new_len = max(1, int(round(len(arr) * (target_sr / float(sr)))))
        arr = np.interp(np.linspace(0, len(arr) - 1, new_len), np.arange(len(arr)), arr).astype(np.float32)
    return arr

def _synth_game_chatter(text, out_wav, base_hz=180.0):
    words = max(1, len(text.split()))
    dur = max(1.4, words / 2.7)
    n = int(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    syl = np.sin(2 * np.pi * 6.5 * t) > -0.2
    freq = base_hz * (1.0 + 0.14 * np.sin(2 * np.pi * 3.1 * t))
    ph = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    sig = (0.55 * np.sin(ph) + 0.25 * np.sin(2 * ph)) * syl * 0.25
    pcm = (np.clip(sig, -1, 1) * 32767).astype(np.int16)
    with wave.open(out_wav, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())

def synthesize_all_tts(beats_flat, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    sys_name = platform.system()
    out_paths = []
    missing = []

    for idx, (sc_idx, b_idx, spk, text, planned_dur, sfx) in enumerate(beats_flat):
        key = hashlib.md5(f"{sys_name}|default|{spk}|{text}".encode('utf-8')).hexdigest()[:16]
        wav_path = os.path.join(cache_dir, f"tts_{idx:02d}_{key}.wav")
        out_paths.append(wav_path)
        if not os.path.exists(wav_path) or os.path.getsize(wav_path) < 256:
            missing.append((idx, spk, text, wav_path))

    if missing:
        print(f"[TTS] Synthesizing {len(missing)} voice lines via default {sys_name} TTS...")
        if sys_name == 'Windows':
            jobs = [{'wav': os.path.abspath(w), 'text': txt, 'rate': 1 if spk == 'narrator' else 0}
                    for (_, spk, txt, w) in missing]
            j_path = os.path.join(cache_dir, 'tts_jobs.json')
            ps_path = os.path.join(cache_dir, 'tts_run.ps1')
            with open(j_path, 'w', encoding='utf-8') as f:
                json.dump(jobs, f, ensure_ascii=False)
            with open(ps_path, 'w', encoding='utf-8') as f:
                f.write(
                    "Add-Type -AssemblyName System.Speech\n"
                    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
                    "$jobs = Get-Content -Raw -Encoding UTF8 $args[0] | ConvertFrom-Json\n"
                    "foreach ($j in $jobs) {\n"
                    "  $s.Rate = [int]$j.rate\n"
                    "  $s.SetOutputToWaveFile($j.wav)\n"
                    "  $s.Speak([string]$j.text)\n"
                    "  $s.SetOutputToNull()\n"
                    "}\n"
                )
            subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', ps_path, j_path],
                           check=False)

        elif sys_name == 'Darwin' and shutil.which('say') and shutil.which('afconvert'):
            for (_, spk, txt, w) in missing:
                aiff = w + '.aiff'
                rate = '185' if spk == 'narrator' else '175'
                r = subprocess.run(['say', '-r', rate, '-o', aiff, txt], capture_output=True)
                if r.returncode != 0:
                    subprocess.run(['say', '-o', aiff, txt], capture_output=True)
                if os.path.exists(aiff):
                    subprocess.run(['afconvert', '-f', 'WAVE', '-d', f'LEI16@{SAMPLE_RATE}', aiff, w], capture_output=True)
                    try:
                        os.remove(aiff)
                    except OSError:
                        pass

        else:
            espeak = shutil.which('espeak-ng') or shutil.which('espeak')
            pico = shutil.which('pico2wave')
            for (_, spk, txt, w) in missing:
                if espeak:
                    subprocess.run([espeak, '-w', w, '-s', '168', txt], capture_output=True)
                elif pico:
                    subprocess.run([pico, '-w', w, txt], capture_output=True)

        still_missing = [(i, spk, txt, w) for (i, spk, txt, w) in missing if not os.path.exists(w) or os.path.getsize(w) < 256]
        if still_missing:
            try:
                import pyttsx3
                eng = pyttsx3.init()
                eng.setProperty('rate', 175)
                for (_, spk, txt, w) in still_missing:
                    eng.save_to_file(txt, w)
                eng.runAndWait()
            except Exception:
                pass
        for (_, spk, txt, w) in missing:
            if not os.path.exists(w) or os.path.getsize(w) < 256:
                _synth_game_chatter(txt, w, base_hz=175.0 if spk == 'narrator' else 220.0)

    return out_paths

def build_full_soundtrack(timeline, total_dur, out_wav):
    n = int(math.ceil(total_dur * SAMPLE_RATE)) + SAMPLE_RATE
    music = np.zeros(n, dtype=np.float32)
    sfx_buf = np.zeros(n, dtype=np.float32)
    voice = np.zeros(n, dtype=np.float32)
    duck = np.ones(n, dtype=np.float32)

    def add_tone(buf, t0, d, f0, f1, amp=0.12, wave_type='sine'):
        i0, ln = int(t0 * SAMPLE_RATE), int(d * SAMPLE_RATE)
        if i0 >= n or ln <= 0:
            return
        i1 = min(n, i0 + ln)
        tt = np.arange(i1 - i0, dtype=np.float32) / SAMPLE_RATE
        freqs = np.linspace(f0, f1, len(tt), dtype=np.float32)
        ph = 2 * np.pi * np.cumsum(freqs) / SAMPLE_RATE
        env = np.exp(-tt * (4.2 / max(0.05, d))) * np.minimum(1.0, tt * 80.0)
        if wave_type == 'saw':
            sig = 2.0 * ((ph / (2 * np.pi)) % 1.0) - 1.0
        elif wave_type == 'square':
            sig = np.sign(np.sin(ph))
        else:
            sig = np.sin(ph)
        buf[i0:i1] += sig * env * amp

    act_notes = {
        1: [130.8, 130.8, 196.0, 164.8, 110.0, 110.0, 174.6, 146.8],
        2: [146.8, 146.8, 174.6, 146.8, 116.5, 116.5, 196.0, 130.8],
        3: [130.8, 155.6, 196.0, 130.8, 103.8, 130.8, 174.6, 196.0],
        4: [174.6, 196.0, 220.0, 196.0, 130.8, 146.8, 164.8, 196.0],
    }
    step = 0.25
    cur_sc = 0
    for k in range(int(total_dur / step)):
        t_step = k * step
        while cur_sc + 1 < len(timeline['scenes']) and timeline['scenes'][cur_sc + 1]['t0'] <= t_step:
            cur_sc += 1
        sid = timeline['scenes'][cur_sc]['id']
        act = 1 if sid <= 2 else (2 if sid <= 6 else (3 if sid <= 9 else 4))
        freq = act_notes[act][k % 8]
        add_tone(music, t_step, 0.22, freq * 0.5, freq * 0.5, amp=0.09, wave_type='saw')
        if k % 2 == 0:
            add_tone(music, t_step, 0.16, freq * 2.0, freq * 2.0, amp=0.04, wave_type='sine')

    rng = np.random.default_rng(7)
    for sc in timeline['scenes'][1:]:
        i0 = int(sc['t0'] * SAMPLE_RATE)
        ln = int(0.28 * SAMPLE_RATE)
        i1 = min(n, i0 + ln)
        if i1 > i0:
            tt = np.arange(i1 - i0, dtype=np.float32) / SAMPLE_RATE
            sfx_buf[i0:i1] += rng.uniform(-1, 1, i1 - i0).astype(np.float32) * np.sin(np.pi * tt / 0.28) * 0.12

    for b in timeline['beats']:
        wav_arr = _read_wav_as_float(b['wav'], SAMPLE_RATE)
        i0 = int(b['t0'] * SAMPLE_RATE)
        i1 = min(n, i0 + len(wav_arr))
        if i1 > i0:
            pk = float(np.max(np.abs(wav_arr)))
            if pk > 0.01:
                wav_arr = wav_arr * (0.85 / max(0.85, pk))
            voice[i0:i1] += wav_arr[:i1 - i0]
            pad = int(0.15 * SAMPLE_RATE)
            duck[max(0, i0 - pad):min(n, i1 + pad)] = 0.28
        sfx = b.get('sfx')
        st = b['t0'] + 0.35
        if sfx == 'ching':
            add_tone(sfx_buf, st, 0.24, 1318.5, 1318.5, amp=0.14)
            add_tone(sfx_buf, st + 0.06, 0.36, 1975.5, 1975.5, amp=0.16)
        elif sfx == 'alarm':
            add_tone(sfx_buf, st, 0.14, 880, 740, amp=0.11, wave_type='square')
            add_tone(sfx_buf, st + 0.17, 0.14, 880, 740, amp=0.11, wave_type='square')
        elif sfx == 'slam':
            add_tone(sfx_buf, st, 0.30, 145, 38, amp=0.36)
        elif sfx == 'scratch':
            add_tone(sfx_buf, st, 0.26, 920, 140, amp=0.18, wave_type='saw')

    mix = np.tanh((voice + music * duck + sfx_buf) * 0.92)
    pcm = (np.clip(mix[:int(total_dur * SAMPLE_RATE)], -1, 1) * 32767).astype(np.int16)
    with wave.open(out_wav, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())

# ==============================================================================
# 8. TIMELINE BUILDER, FFMPEG PIPE & CLI RUNNER
# ==============================================================================
def find_ffmpeg():
    exe = shutil.which('ffmpeg')
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None

def build_timeline(cache_dir):
    beats_flat = []
    for sc_idx, sc in enumerate(SCENES):
        for b_idx, (spk, txt, p_dur, sfx) in enumerate(sc['beats']):
            beats_flat.append((sc_idx, b_idx, spk, txt, p_dur, sfx))
    wavs = synthesize_all_tts(beats_flat, cache_dir)

    timeline = {'scenes': [], 'beats': []}
    cur_t = 0.0
    beat_ptr = 0
    for sc_idx, sc in enumerate(SCENES):
        sc_t0 = cur_t
        for b_idx, (spk, txt, p_dur, sfx) in enumerate(sc['beats']):
            w = wavs[beat_ptr]
            beat_ptr += 1
            with wave.open(w, 'rb') as wf:
                tts_dur = wf.getnframes() / float(wf.getframerate())
            dur = max(p_dur * 0.80, tts_dur + 0.60)
            timeline['beats'].append({
                'sc_idx': sc_idx, 'b_idx': b_idx, 'spk': spk, 'text': txt,
                't0': cur_t, 't1': cur_t + dur, 'dur': dur, 'tts_dur': tts_dur,
                'wav': w, 'sfx': sfx,
            })
            cur_t += dur
        timeline['scenes'].append({'sc_idx': sc_idx, 'id': sc['id'], 't0': sc_t0, 't1': cur_t})
    return timeline, cur_t

def save_storyboard(out_path='storyboard_12scenes.png'):
    grid = Image.new('RGB', (1280, 720), PAL['bg_dark'])
    for idx, sc in enumerate(SCENES):
        b_last = sc['beats'][-1]
        fr = render_scene_frame(idx, 12.0, len(sc['beats'])-1, 1.4, b_last[2], b_last[0], b_last[1])
        col, row = idx % 4, idx // 4
        grid.paste(fr.resize((312, 156), Image.Resampling.BILINEAR), (col*320+4, row*180+22))
        text_spr(grid, (col*320+160, row*180+11), f"SC{sc['id']:02d}: {sc['title'][:24]}", FONTS.get('mono', 13), fill=PAL['gold'], stroke=2)
    grid.save(out_path)
    print(f"Saved storyboard to {out_path}")

def render_video(out_mp4='nvidia_fallout_story.mp4', fps=24, out_w=1280, out_h=720, max_secs=None):
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        print("ERROR: ffmpeg not found! Install ffmpeg (e.g. brew install ffmpeg / winget install Gyan.FFmpeg / apt install ffmpeg) or `pip install imageio-ffmpeg`.")
        sys.exit(1)

    work_dir = os.path.join(tempfile.gettempdir(), 'nvda_drama_cache')
    os.makedirs(work_dir, exist_ok=True)
    timeline, total_dur = build_timeline(work_dir)
    if max_secs is not None:
        total_dur = min(total_dur, max_secs)

    print(f"[TIMELINE] {len(SCENES)} scenes | {len(timeline['beats'])} beats | Total duration: {total_dur:.1f}s ({total_dur/60:.2f} min)")
    audio_wav = os.path.join(work_dir, 'soundtrack.wav')
    print("[AUDIO] Mixing TTS narration + adaptive synthwave soundtrack + SFX...")
    build_full_soundtrack(timeline, total_dur, audio_wav)

    n_frames = int(round(total_dur * fps))
    cmd = [
        ffmpeg, '-y',
        '-f', 'rawvideo', '-vcodec', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{out_w}x{out_h}', '-r', str(fps), '-i', 'pipe:0',
        '-i', audio_wav,
        '-c:v', 'libx264', '-preset', 'fast', '-crf', '20', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-b:a', '192k', '-shortest', out_mp4,
    ]
    print(f"[VIDEO] Rendering {n_frames} frames ({out_w}x{out_h} @ {fps}fps) -> {out_mp4}")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    b_ptr, sc_ptr = 0, 0
    prev_sc_end_frame = None
    last_sc_idx = 0
    last_frame = None
    t_start = time.perf_counter()

    try:
        for f_idx in range(n_frames):
            t_abs = f_idx / float(fps)
            while b_ptr + 1 < len(timeline['beats']) and timeline['beats'][b_ptr + 1]['t0'] <= t_abs:
                b_ptr += 1
            b = timeline['beats'][b_ptr]
            sc_idx = b['sc_idx']
            while sc_ptr + 1 < len(timeline['scenes']) and timeline['scenes'][sc_ptr + 1]['t0'] <= t_abs:
                sc_ptr += 1
            sc_t0 = timeline['scenes'][sc_idx]['t0']
            if sc_idx != last_sc_idx:
                prev_sc_end_frame = last_frame
                last_sc_idx = sc_idx

            lt = t_abs - sc_t0
            beat_t = t_abs - b['t0']
            tts_talking = beat_t <= b['tts_dur']
            fr = render_scene_frame(sc_idx, lt, b['b_idx'], beat_t, b['dur'], b['spk'], b['text'], tts_talking=tts_talking)
            if sc_idx > 0 and lt < 0.32 and prev_sc_end_frame is not None:
                fr = apply_transition(prev_sc_end_frame, fr, lt / 0.32)
            last_frame = fr

            out_fr = fr if (out_w == W and out_h == H) else fr.resize((out_w, out_h), Image.Resampling.BILINEAR)
            proc.stdin.write(out_fr.tobytes())

            if (f_idx + 1) % (fps * 10) == 0 or (f_idx + 1) == n_frames:
                el = time.perf_counter() - t_start
                cur_fps = (f_idx + 1) / max(0.01, el)
                eta = (n_frames - (f_idx + 1)) / max(0.01, cur_fps)
                print(f"  Frame {f_idx+1}/{n_frames} ({100*(f_idx+1)/n_frames:5.1f}%) | {cur_fps:5.1f} fps | ETA {eta:5.1f}s")
    finally:
        proc.stdin.close()
        ret = proc.wait()
    if ret != 0:
        print(f"ERROR: ffmpeg exited with code {ret}")
        sys.exit(ret)
    print(f"DONE! Video written to: {os.path.abspath(out_mp4)}")

def main():
    ap = argparse.ArgumentParser(description="Render the 5-6 min animated Nvidia Fallout Documentary MP4.")
    ap.add_argument('--out', default='nvidia_fallout_story.mp4', help='Output MP4 path')
    ap.add_argument('--preview', action='store_true', help='Fast 854x480 @ 15fps preview render')
    ap.add_argument('--storyboard', action='store_true', help='Render 12-scene storyboard PNG only')
    ap.add_argument('--smoke-test', action='store_true', help='Render 8s test clip to verify pipeline')
    args = ap.parse_args()

    if args.storyboard:
        save_storyboard()
    elif args.smoke_test:
        render_video(args.out, fps=24, out_w=1280, out_h=720, max_secs=8.0)
    elif args.preview:
        render_video('preview_' + args.out, fps=15, out_w=854, out_h=480)
    else:
        render_video(args.out, fps=24, out_w=1280, out_h=720)

if __name__ == '__main__':
    main()
