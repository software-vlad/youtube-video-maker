#!/usr/bin/env python3
"""
MARKET CHESS: THE LIQUIDITY GAME (4m 32s Animated Trading Film)
Pro Animator Procedural Motion Engine + Synced Stereo Synth & SFX.

Usage:
  python market_chess_video.py                   # Render 1280x720 30fps MP4 with synced audio (~2-3 mins)
  python market_chess_video.py --res 1080p       # Render 1920x1080 Full HD MP4
  python market_chess_video.py --fps 60          # Render ultra-smooth 60 FPS
  python market_chess_video.py --preview         # Quick 14-second montage preview MP4
  python market_chess_video.py --storyboard      # Export contact sheets for all 71 scenes
"""

import argparse
import math
import os
import shutil
import subprocess
import time
import wave
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

try:
    import matplotlib
    _MPL_FONT_DIR = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
except Exception:
    _MPL_FONT_DIR = ""


# ==============================================================================
# 1. CROSS-PLATFORM FONTS & EASING TOOLKIT
# ==============================================================================
def resolve_fonts():
    bold_c = [
        "C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/SFNS.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        os.path.join(_MPL_FONT_DIR, "DejaVuSans-Bold.ttf") if _MPL_FONT_DIR else "",
    ]
    mono_c = [
        "C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/lucon.ttf",
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        os.path.join(_MPL_FONT_DIR, "DejaVuSansMono-Bold.ttf") if _MPL_FONT_DIR else "",
    ]
    return (
        next((p for p in bold_c if p and os.path.exists(p)), None),
        next((p for p in mono_c if p and os.path.exists(p)), None),
    )


FONT_BOLD, FONT_MONO = resolve_fonts()
_FONT_CACHE = {}


def get_font(path, px):
    px = max(8, int(round(px)))
    key = (path, px)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(path, px) if (path and os.path.exists(path)) else ImageFont.load_default()
    return _FONT_CACHE[key]


def clamp(x, a=0.0, b=1.0): return a if x < a else (b if x > b else x)
def lerp(a, b, t): return a + (b - a) * t
def ease_out_cubic(t): t = clamp(t); return 1.0 - (1.0 - t) ** 3
def ease_in_out_cubic(t): t = clamp(t); return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0
def ease_out_back(t, s=1.70158): t = clamp(t) - 1.0; return 1.0 + t * t * ((s + 1.0) * t + s)


# ==============================================================================
# 2. THEMES & ATMOSPHERIC WORLD GENERATION
# ==============================================================================
THEMES = {
    "cyber": {
        "bg0": (7, 10, 20), "bg1": (16, 28, 52), "grid": (26, 46, 80), "text": (244, 248, 255),
        "muted": (132, 154, 192), "cyan": (0, 240, 255), "green": (0, 255, 157), "red": (255, 46, 99),
        "gold": (255, 190, 11), "purple": (176, 96, 255), "panel": (13, 20, 38), "is_light": False,
    },
    "blueprint": {
        "bg0": (7, 22, 52), "bg1": (16, 50, 102), "grid": (38, 92, 162), "text": (240, 248, 255),
        "muted": (142, 186, 236), "cyan": (76, 201, 240), "green": (52, 211, 153), "red": (255, 77, 109),
        "gold": (251, 191, 36), "purple": (192, 132, 252), "panel": (10, 31, 68), "is_light": False,
    },
    "riso": {
        "bg0": (244, 238, 224), "bg1": (234, 225, 208), "grid": (210, 200, 182), "text": (22, 25, 38),
        "muted": (102, 98, 90), "cyan": (37, 99, 235), "green": (5, 150, 105), "red": (225, 29, 72),
        "gold": (217, 119, 6), "purple": (124, 58, 237), "panel": (253, 249, 242), "is_light": True,
    },
    "sniper": {
        "bg0": (8, 13, 16), "bg1": (18, 30, 32), "grid": (28, 56, 52), "text": (238, 252, 245),
        "muted": (126, 165, 152), "cyan": (45, 212, 191), "green": (34, 197, 94), "red": (244, 63, 94),
        "gold": (250, 204, 21), "purple": (167, 139, 250), "panel": (13, 22, 25), "is_light": False,
    },
    "arcade": {
        "bg0": (14, 7, 32), "bg1": (36, 14, 68), "grid": (64, 30, 112), "text": (250, 245, 255),
        "muted": (170, 142, 208), "cyan": (6, 182, 212), "green": (16, 185, 129), "red": (236, 72, 153),
        "gold": (251, 191, 36), "purple": (192, 132, 252), "panel": (24, 12, 50), "is_light": False,
    },
}


def bake_backgrounds(W, H):
    bgs = {}
    y, x = np.mgrid[0:H, 0:W]
    dist = np.clip(np.sqrt(((x - W * 0.5) / (W * 0.68)) ** 2 + ((y - H * 0.46) / (H * 0.68)) ** 2), 0.0, 1.0)
    mix = (1.0 - dist)[:, :, None]
    step = max(24, int(round(W / 24)))
    grid_mask = (x % step == 0) | (y % step == 0)
    dot_mask = (x % (step * 2) <= 1) & (y % (step * 2) <= 1)
    rng = np.random.default_rng(1337)
    noise_dark = rng.normal(0.0, 3.2, (H, W, 1))
    noise_light = rng.normal(0.0, 4.6, (H, W, 1))
    vig = 1.0 - 0.24 * np.clip(dist ** 1.8, 0.0, 1.0)[:, :, None]
    for name, th in THEMES.items():
        bg0, bg1 = np.array(th["bg0"], dtype=np.float32), np.array(th["bg1"], dtype=np.float32)
        canvas = bg0 * (1.0 - mix) + bg1 * mix
        gcol = np.array(th["grid"], dtype=np.float32)
        ag = 0.36 if not th["is_light"] else 0.44
        canvas[grid_mask] = canvas[grid_mask] * (1.0 - ag) + gcol * ag
        canvas[dot_mask] = np.clip(canvas[dot_mask] + (26 if not th["is_light"] else -24), 0, 255)
        canvas = (canvas + noise_light) if th["is_light"] else (canvas * vig + noise_dark)
        bgs[name] = np.clip(canvas, 0, 255).astype(np.uint8)
    return bgs


class FrameCtx:
    def __init__(self, theme_name, bgs, W, H, t_global):
        self.theme_name = theme_name
        self.th = THEMES[theme_name]
        self.W, self.H = W, H
        self.S = W / 1920.0
        self.t = t_global
        self.base = bgs[theme_name].copy()
        self.glow = np.zeros((H, W, 3), dtype=np.uint8)

    def sx(self, v): return int(round(v * self.S))
    def sf(self, v): return max(1, int(round(v * self.S)))


# ==============================================================================
# 3. VECTOR PRIMITIVES & DUAL-PASS NEON BLOOM
# ==============================================================================
def blend_rect(img, x1, y1, x2, y2, color, alpha=0.72, radius=18, border=None, bw=2, shadow_off=0):
    H, W = img.shape[:2]
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    if shadow_off > 0:
        blend_rect(img, x1 + shadow_off, y1 + shadow_off, x2 + shadow_off, y2 + shadow_off,
                   (12, 14, 22), alpha=0.28, radius=radius, border=None, shadow_off=0)
    cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    if cx2 <= cx1 or cy2 <= cy1: return
    sub = img[cy1:cy2, cx1:cx2]
    ov = Image.new("RGBA", (cx2 - cx1, cy2 - cy1), (0, 0, 0, 0))
    r = max(0, min(int(radius), (cx2 - cx1) // 2, (cy2 - cy1) // 2))
    ImageDraw.Draw(ov).rounded_rectangle(
        [0, 0, cx2 - cx1 - 1, cy2 - cy1 - 1], radius=r,
        fill=(*color, int(255 * clamp(alpha))), outline=(*border, 235) if border else None, width=max(1, int(bw)),
    )
    ov_np = np.asarray(ov)
    a = ov_np[:, :, 3:4].astype(np.float32) / 255.0
    img[cy1:cy2, cx1:cx2] = (sub.astype(np.float32) * (1.0 - a) + ov_np[:, :, :3].astype(np.float32) * a).astype(np.uint8)


def panel(ctx, x1, y1, x2, y2, bcol=None, rad=24, alpha=0.84, bw=2.5):
    th = ctx.th
    blend_rect(ctx.base, ctx.sx(x1), ctx.sx(y1), ctx.sx(x2), ctx.sx(y2), th["panel"],
               alpha=alpha, radius=ctx.sf(rad), border=bcol or th["cyan"], bw=ctx.sf(bw), shadow_off=ctx.sf(9))


def box_v(ctx, x1, y1, x2, y2, col, alpha=0.25, rad=12, border=None, bw=2):
    blend_rect(ctx.base, ctx.sx(x1), ctx.sx(y1), ctx.sx(x2), ctx.sx(y2), col, alpha=alpha,
               radius=ctx.sf(rad), border=border, bw=ctx.sf(bw))


def line_v(ctx, x1, y1, x2, y2, col, w=4, glow=False):
    cv2.line(ctx.base, (ctx.sx(x1), ctx.sx(y1)), (ctx.sx(x2), ctx.sx(y2)), col, ctx.sf(w), cv2.LINE_AA)
    if glow and not ctx.th["is_light"]:
        cv2.line(ctx.glow, (ctx.sx(x1), ctx.sx(y1)), (ctx.sx(x2), ctx.sx(y2)), col, ctx.sf(w + 2), cv2.LINE_AA)


def dash_v(ctx, x1, y1, x2, y2, col, w=3, dash=18, gap=14):
    p1, p2 = (ctx.sx(x1), ctx.sx(y1)), (ctx.sx(x2), ctx.sx(y2))
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    dist = math.hypot(dx, dy)
    if dist < 1: return
    ux, uy = dx / dist, dy / dist
    d_px, g_px, pos = ctx.sf(dash), ctx.sf(gap), 0.0
    while pos < dist:
        end = min(dist, pos + d_px)
        cv2.line(ctx.base, (int(p1[0] + ux * pos), int(p1[1] + uy * pos)),
                 (int(p1[0] + ux * end), int(p1[1] + uy * end)), col, ctx.sf(w), cv2.LINE_AA)
        pos += d_px + g_px


def circ_v(ctx, x, y, r, col, fill=-1, glow=False):
    th = ctx.sf(fill) if fill > 0 else -1
    cv2.circle(ctx.base, (ctx.sx(x), ctx.sx(y)), ctx.sf(r), col, th, cv2.LINE_AA)
    if glow and not ctx.th["is_light"]:
        cv2.circle(ctx.glow, (ctx.sx(x), ctx.sx(y)), ctx.sf(r + 3), col, th, cv2.LINE_AA)


def curve_v(ctx, pts, col, w=6, glow=True, arrow=False):
    if len(pts) < 2: return
    arr = np.array([[ctx.sx(x), ctx.sx(y)] for x, y in pts], dtype=np.float32)
    out = []
    for i in range(len(arr) - 1):
        p0, p1, p2, p3 = arr[max(0, i - 1)], arr[i], arr[i + 1], arr[min(len(arr) - 1, i + 2)]
        for k in range(12):
            t = k / 12.0; t2, t3 = t * t, t * t * t
            pt = 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
            out.append(pt.astype(np.int32))
    out.append(arr[-1].astype(np.int32))
    poly = np.array(out, dtype=np.int32)
    cv2.polylines(ctx.base, [poly], False, col, ctx.sf(w), cv2.LINE_AA)
    if glow and not ctx.th["is_light"]:
        cv2.polylines(ctx.glow, [poly], False, col, ctx.sf(w + 3), cv2.LINE_AA)
    if arrow and len(out) >= 4:
        cv2.arrowedLine(ctx.base, tuple(out[-4]), tuple(out[-1]), col, ctx.sf(w), cv2.LINE_AA, tipLength=1.4)


def txt(ctx, text, x, y, col=None, size=48, mono=False, anchor="mm", shadow=True):
    th = ctx.th; col = col or th["text"]
    fnt = get_font(FONT_MONO if mono else FONT_BOLD, size * ctx.S)
    pil = Image.fromarray(ctx.base); d = ImageDraw.Draw(pil)
    px, py = ctx.sx(x), ctx.sx(y)
    if shadow:
        off = ctx.sf(3.5)
        d.text((px + off, py + off), text, font=fnt, fill=(188, 178, 160) if th["is_light"] else (0, 0, 0), anchor=anchor)
    d.text((px, py), text, font=fnt, fill=col, anchor=anchor)
    ctx.base[:] = np.asarray(pil)


def tag(ctx, text, x, y, col=None, size=30, pop=1.0):
    th = ctx.th; col = col or th["cyan"]
    sc = ease_out_back(clamp(pop))
    if sc <= 0.06: return
    fnt = get_font(FONT_BOLD, size * ctx.S * clamp(sc, 0.45, 1.12))
    pil = Image.fromarray(ctx.base); d = ImageDraw.Draw(pil)
    bb = d.textbbox((0, 0), text, font=fnt)
    tw, th_px = bb[2] - bb[0], bb[3] - bb[1]
    pad_x, pad_y = ctx.sf(22), ctx.sf(12)
    cx, cy = ctx.sx(x), ctx.sx(y)
    wb, hb = tw + pad_x * 2, th_px + pad_y * 2
    x1, y1, x2, y2 = int(cx - wb / 2), int(cy - hb / 2), int(cx + wb / 2), int(cy + hb / 2)
    blend_rect(ctx.base, x1, y1, x2, y2, th["panel"], alpha=0.92, radius=ctx.sf(13), border=col, bw=ctx.sf(2.5), shadow_off=ctx.sf(5))
    pil = Image.fromarray(ctx.base)
    ImageDraw.Draw(pil).text((cx, cy), text, font=fnt, fill=col if th["is_light"] else th["text"], anchor="mm")
    ctx.base[:] = np.asarray(pil)
    if not th["is_light"]:
        cv2.rectangle(ctx.glow, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), tuple(int(v * 0.28) for v in col), ctx.sf(2))


def draw_candle(ctx, cx, yo, yh, yl, yc, w, col=None, glow=True):
    th = ctx.th
    c = col or (th["green"] if yc < yo else th["red"])
    cx, yh, yl, yo, yc, w = ctx.sx(cx), ctx.sx(yh), ctx.sx(yl), ctx.sx(yo), ctx.sx(yc), max(4, ctx.sx(w))
    top, bot = min(yo, yc), max(yo, yc)
    if bot - top < max(3, ctx.sf(4)): bot = top + max(3, ctx.sf(4))
    ww = max(2, w // 5)
    cv2.line(ctx.base, (cx, yh), (cx, yl), c, ww, cv2.LINE_AA)
    cv2.rectangle(ctx.base, (cx - w // 2, top), (cx + w // 2, bot), c, -1)
    cv2.rectangle(ctx.base, (cx - w // 2, top), (cx + w // 2, bot), tuple(min(255, int(v * 1.22 + 24)) for v in c), max(1, ctx.sf(1.2)))
    if glow and not th["is_light"]:
        cv2.line(ctx.glow, (cx, yh), (cx, yl), c, ww + 1, cv2.LINE_AA)
        cv2.rectangle(ctx.glow, (cx - w // 2, top), (cx + w // 2, bot), tuple(int(v * 0.45) for v in c), -1)


def chart_series(ctx, candles, x0, step_x, w_c, count_float=None):
    n = len(candles)
    cf = float(n) if count_float is None else count_float
    fn = int(math.floor(cf)); frac = cf - fn
    for i in range(min(n, fn)):
        o, h, l, c = candles[i]
        draw_candle(ctx, x0 + i * step_x, o, h, l, c, w_c)
    if fn < n and frac > 0.02:
        o, h, l, c = candles[fn]; p = ease_out_cubic(frac)
        draw_candle(ctx, x0 + fn * step_x, o, lerp(o, h, p), lerp(o, l, p), lerp(o, c, p), w_c)


def chart_bg(ctx, x1, y1, x2, y2, border=None):
    panel(ctx, x1, y1, x2, y2, bcol=border or ctx.th["grid"], alpha=0.86, bw=2)
    for k in range(1, 5):
        dash_v(ctx, x1 + 28, y1 + (y2 - y1) * k / 5.0, x2 - 28, y1 + (y2 - y1) * k / 5.0, ctx.th["grid"], w=1.2, dash=10, gap=12)


def coin(ctx, x, y, r=24, label="$", col=None):
    th = ctx.th; c = col or th["gold"]
    cx, cy, rp = ctx.sx(x), ctx.sx(y), max(6, ctx.sf(r))
    cv2.circle(ctx.base, (cx, cy), rp, c, -1, cv2.LINE_AA)
    cv2.circle(ctx.base, (cx, cy), max(3, int(rp * 0.78)), tuple(max(0, int(v * 0.72)) for v in c), max(1, int(rp * 0.12)), cv2.LINE_AA)
    cv2.circle(ctx.base, (cx, cy), rp, th["text"] if th["is_light"] else (255, 245, 200), max(1, ctx.sf(2)), cv2.LINE_AA)
    if label:
        sf = 1.15 if len(label) == 1 else (0.76 if len(label) <= 3 else 0.50)
        fnt = get_font(FONT_BOLD, max(9, int(rp * sf)))
        pil = Image.fromarray(ctx.base)
        ImageDraw.Draw(pil).text((cx, cy), label, font=fnt, fill=(15, 16, 24), anchor="mm")
        ctx.base[:] = np.asarray(pil)
    if not th["is_light"]:
        cv2.circle(ctx.glow, (cx, cy), rp, tuple(int(v * 0.35) for v in c), max(1, ctx.sf(2)), cv2.LINE_AA)


def shield(ctx, x, y, size=48, col=None, cracked=False):
    th = ctx.th; c = col or th["cyan"]; s = size * ctx.S; cx, cy = ctx.sx(x), ctx.sx(y)
    pts = np.array([[cx - int(0.85 * s), cy - int(0.85 * s)], [cx, cy - int(1.05 * s)], [cx + int(0.85 * s), cy - int(0.85 * s)],
                    [cx + int(0.72 * s), cy + int(0.25 * s)], [cx, cy + int(1.05 * s)], [cx - int(0.72 * s), cy + int(0.25 * s)]], dtype=np.int32)
    cv2.fillPoly(ctx.base, [pts], tuple(int(v * 0.25) for v in c) if not th["is_light"] else (245, 245, 240), cv2.LINE_AA)
    cv2.polylines(ctx.base, [pts], True, c, max(2, ctx.sf(3.5)), cv2.LINE_AA)
    if cracked:
        cr = np.array([[cx - int(0.2 * s), cy - int(0.7 * s)], [cx + int(0.15 * s), cy - int(0.1 * s)],
                       [cx - int(0.2 * s), cy + int(0.2 * s)], [cx + int(0.1 * s), cy + int(0.75 * s)]], dtype=np.int32)
        cv2.polylines(ctx.base, [cr], False, th["red"], max(2, ctx.sf(3)), cv2.LINE_AA)
    if not th["is_light"]: cv2.polylines(ctx.glow, [pts], True, c, max(2, ctx.sf(4)), cv2.LINE_AA)


def bot(ctx, x, y, scale=1.0, mood="happy", t=0.0, accent=None):
    th = ctx.th; s = ctx.S * scale; cx, cy = ctx.sx(x), ctx.sx(y) + int(math.sin(t * 5.2) * 5 * ctx.S * scale)
    col = accent or th["cyan"]
    cv2.ellipse(ctx.base, (cx, cy + int(76 * s)), (int(42 * s), int(10 * s)), 0, 0, 360, (182, 174, 158) if th["is_light"] else (7, 9, 16), -1, cv2.LINE_AA)
    ant = (cx, cy - int(66 * s)); cv2.line(ctx.base, (cx, cy - int(38 * s)), ant, col, max(2, int(4 * s)), cv2.LINE_AA)
    acol = th["red"] if mood in ("rekt", "tilt") else th["gold"]
    cv2.circle(ctx.base, ant, max(4, int(8 * s)), acol, -1, cv2.LINE_AA)
    if not th["is_light"]: cv2.circle(ctx.glow, ant, max(6, int(12 * s)), acol, -1, cv2.LINE_AA)
    pil = Image.fromarray(ctx.base); d = ImageDraw.Draw(pil)
    hw, hh = int(48 * s), int(40 * s)
    hf = (75, 18, 32) if mood == "tilt" else ((32, 42, 70) if not th["is_light"] else (28, 34, 52))
    d.rounded_rectangle([cx - hw, cy - hh, cx + hw, cy + hh], radius=int(24 * s), fill=hf, outline=col, width=max(2, int(4 * s)))
    d.rounded_rectangle([cx - int(34 * s), cy - int(19 * s), cx + int(34 * s), cy + int(25 * s)], radius=int(12 * s), fill=(10, 14, 24))
    d.rounded_rectangle([cx - int(30 * s), cy + hh - int(2 * s), cx + int(30 * s), cy + hh + int(22 * s)], radius=int(12 * s), fill=hf, outline=col, width=max(2, int(3 * s)))
    ctx.base[:] = np.asarray(pil)
    ex, ey = int(14 * s), cy + int(3 * s)
    ec = th["green"] if mood in ("happy", "cool", "sniper") else (th["red"] if mood in ("rekt", "panic", "tilt") else th["cyan"])
    if mood == "happy":
        for sx in (-1, 1):
            cv2.polylines(ctx.base, [np.array([[cx + sx * ex - int(8 * s), ey + int(4 * s)], [cx + sx * ex, ey - int(6 * s)], [cx + sx * ex + int(8 * s), ey + int(4 * s)]])], False, ec, max(2, int(4 * s)), cv2.LINE_AA)
    elif mood == "panic":
        for sx in (-1, 1):
            cv2.circle(ctx.base, (cx + sx * ex, ey), max(4, int(9 * s)), ec, -1, cv2.LINE_AA)
            cv2.circle(ctx.base, (cx + sx * ex, ey), max(2, int(3 * s)), (255, 255, 255), -1, cv2.LINE_AA)
    elif mood == "sniper":
        for sx in (-1, 1): cv2.line(ctx.base, (cx + sx * ex - int(9 * s), ey), (cx + sx * ex + int(9 * s), ey), ec, max(2, int(4.5 * s)), cv2.LINE_AA)
        cv2.circle(ctx.base, (cx + ex, ey), max(6, int(15 * s)), th["gold"], max(1, int(2.5 * s)), cv2.LINE_AA)
    elif mood == "cool":
        cv2.rectangle(ctx.base, (cx - int(28 * s), ey - int(7 * s)), (cx - int(4 * s), ey + int(7 * s)), th["gold"], -1)
        cv2.rectangle(ctx.base, (cx + int(4 * s), ey - int(7 * s)), (cx + int(28 * s), ey + int(7 * s)), th["gold"], -1)
    elif mood in ("rekt", "tilt"):
        r = int(7 * s)
        for sx in (-1, 1):
            cv2.line(ctx.base, (cx + sx * ex - r, ey - r), (cx + sx * ex + r, ey + r), ec, max(2, int(3.5 * s)), cv2.LINE_AA)
            cv2.line(ctx.base, (cx + sx * ex - r, ey + r), (cx + sx * ex + r, ey - r), ec, max(2, int(3.5 * s)), cv2.LINE_AA)


def whale(ctx, x, y, scale=1.0, t=0.0, jaw=0.4):
    th = ctx.th; s = ctx.S * scale; cx, cy = ctx.sx(x), ctx.sx(y); w = int(math.sin(t * 4.2) * 6 * s)
    body = np.array([[cx - int(135 * s), cy + w], [cx - int(182 * s), cy - int(48 * s) + w], [cx - int(158 * s), cy + int(4 * s) + w],
                     [cx - int(182 * s), cy + int(52 * s) + w], [cx - int(122 * s), cy + int(18 * s) + w], [cx - int(20 * s), cy + int(48 * s)],
                     [cx + int(95 * s), cy + int(32 * s) + int(jaw * 24 * s)], [cx + int(34 * s), cy + int(8 * s)],
                     [cx + int(115 * s), cy - int(10 * s) - int(jaw * 18 * s)], [cx + int(48 * s), cy - int(58 * s)],
                     [cx - int(28 * s), cy - int(66 * s)], [cx - int(56 * s), cy - int(110 * s)], [cx - int(82 * s), cy - int(52 * s)]], dtype=np.int32)
    cv2.fillPoly(ctx.base, [body], (20, 28, 56) if not th["is_light"] else (28, 38, 68), cv2.LINE_AA)
    cv2.polylines(ctx.base, [body], True, th["purple"], max(2, int(4 * s)), cv2.LINE_AA)
    for k in range(3):
        tx = cx + int((50 + k * 18) * s)
        cv2.line(ctx.base, (tx, cy - int((8 + jaw * 8) * s)), (tx - int(5 * s), cy + int(2 * s)), th["text"], max(1, int(2 * s)), cv2.LINE_AA)
    eye = (cx + int(58 * s), cy - int(22 * s))
    cv2.circle(ctx.base, eye, max(4, int(10 * s)), th["red"], -1, cv2.LINE_AA)
    cv2.circle(ctx.base, eye, max(2, int(4 * s)), (255, 255, 255), -1, cv2.LINE_AA)
    for i in range(3):
        gx = cx - int((12 + i * 16) * s)
        cv2.line(ctx.base, (gx, cy - int(15 * s)), (gx - int(8 * s), cy + int(18 * s)), th["cyan"], max(2, int(3 * s)), cv2.LINE_AA)
    if not th["is_light"]:
        cv2.polylines(ctx.glow, [body], True, tuple(int(v * 0.55) for v in th["purple"]), max(2, int(4 * s)), cv2.LINE_AA)
        cv2.circle(ctx.glow, eye, max(6, int(14 * s)), th["red"], -1, cv2.LINE_AA)


def iso_box(ctx, x, y, wx, wy, h, col, glow=False):
    cx, cy, wx, wy, h = ctx.sx(x), ctx.sx(y), ctx.sx(wx), ctx.sx(wy), max(4, ctx.sx(h))
    dx1, dy1, dx2, dy2 = int(wx * 0.866), int(wx * 0.5), int(-wy * 0.866), int(wy * 0.5)
    t_top, t_r, t_f, t_l = (cx, cy - h - dy1 - dy2), (cx + dx1, cy - h - dy2), (cx + dx1 + dx2, cy - h), (cx + dx2, cy - h - dy1)
    b_r, b_f, b_l = (t_r[0], t_r[1] + h), (t_f[0], t_f[1] + h), (t_l[0], t_l[1] + h)
    cv2.fillPoly(ctx.base, [np.array([t_top, t_r, t_f, t_l])], tuple(min(255, int(v * 1.15 + 22)) for v in col), cv2.LINE_AA)
    cv2.fillPoly(ctx.base, [np.array([t_l, t_f, b_f, b_l])], tuple(int(v * 0.72) for v in col), cv2.LINE_AA)
    cv2.fillPoly(ctx.base, [np.array([t_f, t_r, b_r, b_f])], tuple(int(v * 0.48) for v in col), cv2.LINE_AA)
    cv2.polylines(ctx.base, [np.array([t_top, t_r, t_f, t_l])], True, tuple(min(255, int(v * 1.38 + 30)) for v in col), max(1, ctx.sf(1.5)), cv2.LINE_AA)
    if glow and not ctx.th["is_light"]:
        cv2.polylines(ctx.glow, [np.array([t_top, t_r, t_f, t_l])], True, col, max(1, ctx.sf(2)), cv2.LINE_AA)


def particles(ctx, x, y, prog, col, seed=7, count=24, spread=220):
    if prog <= 0.0 or prog >= 1.0: return
    cx, cy = ctx.sx(x), ctx.sx(y)
    rng = np.random.default_rng(seed)
    angles, speeds, sizes = rng.uniform(0, 2 * math.pi, count), rng.uniform(0.35, 1.25, count) * spread * ctx.S, rng.integers(3, 9, count) * ctx.S
    pcol = tuple(int(c * (1.0 - prog)) for c in col)
    for i in range(count):
        d = speeds[i] * ease_out_cubic(prog)
        px, py = int(cx + math.cos(angles[i]) * d), int(cy + math.sin(angles[i]) * d + 100 * ctx.S * (prog ** 2))
        r = max(2, int(sizes[i] * (1.0 - 0.45 * prog)))
        cv2.circle(ctx.base, (px, py), r, pcol, -1, cv2.LINE_AA)
        if not ctx.th["is_light"]: cv2.circle(ctx.glow, (px, py), r + 1, pcol, -1, cv2.LINE_AA)


def speed_lines(ctx, x, y, intensity, col, seed=99):
    if intensity <= 0.05: return
    cx, cy = ctx.sx(x), ctx.sx(y); rng = np.random.default_rng(seed)
    angles, r1, r2 = rng.uniform(0, 2 * math.pi, 36), rng.uniform(220, 420, 36) * ctx.S, rng.uniform(760, 1200, 36) * ctx.S
    lc = tuple(int(c * clamp(intensity)) for c in col)
    for i in range(36):
        a = angles[i]
        cv2.line(ctx.base, (int(cx + math.cos(a) * r1[i]), int(cy + math.sin(a) * r1[i])),
                 (int(cx + math.cos(a) * r2[i]), int(cy + math.sin(a) * r2[i])), lc, max(1, ctx.sf(2)), cv2.LINE_AA)


def crosshair(ctx, x, y, r=42, col=None, spin=0.0):
    th = ctx.th; c = col or th["gold"]; cx, cy, rp = ctx.sx(x), ctx.sx(y), max(8, ctx.sf(r))
    cv2.circle(ctx.base, (cx, cy), rp, c, ctx.sf(3), cv2.LINE_AA)
    cv2.circle(ctx.base, (cx, cy), max(3, rp // 3), c, ctx.sf(2), cv2.LINE_AA)
    for k in range(4):
        a = spin + k * math.pi / 2.0
        cv2.line(ctx.base, (int(cx + math.cos(a) * rp * 0.55), int(cy + math.sin(a) * rp * 0.55)),
                 (int(cx + math.cos(a) * rp * 1.45), int(cy + math.sin(a) * rp * 1.45)), c, ctx.sf(2.5), cv2.LINE_AA)
    if not th["is_light"]: cv2.circle(ctx.glow, (cx, cy), rp, c, ctx.sf(3), cv2.LINE_AA)


def chest(ctx, x1, y1, x2, y2, fill_pct, t, label="", col=None):
    th = ctx.th; c = col or th["gold"]
    bg = (36, 22, 8) if not th["is_light"] else (255, 240, 210)
    blend_rect(ctx.base, ctx.sx(x1), ctx.sx(y1), ctx.sx(x2), ctx.sx(y2), bg, alpha=0.88, radius=ctx.sf(18), border=c, bw=ctx.sf(3), shadow_off=ctx.sf(6))
    cw, ch = (x2 - x1 - 70) / 5.0, (y2 - y1 - 66) / 1.0
    total = int(round(fill_pct * 12)); idx = 0
    for r in range(2):
        for k in range(6):
            if idx >= total: break
            coin(ctx, x1 + 35 + k * cw, y1 + 35 + r * ch + math.sin(t * 4.0 + idx * 0.6) * 3, r=18, label="$", col=c)
            idx += 1
    if not th["is_light"]:
        cv2.rectangle(ctx.glow, (ctx.sx(x1), ctx.sx(y1)), (ctx.sx(x2), ctx.sx(y2)), tuple(int(v * 0.35) for v in c), ctx.sf(3))
    if label: tag(ctx, label, (x1 + x2) / 2, y2 + 38, col=c, size=28)


def compose_frame(ctx, sid, total_scenes, act_label, shake=(0.0, 0.0), glitch=0.0, t_global=0.0):
    img = ctx.base.copy()
    if not ctx.th["is_light"]:
        small = cv2.resize(ctx.glow, (max(1, ctx.W // 4), max(1, ctx.H // 4)), interpolation=cv2.INTER_LINEAR)
        bloom = cv2.resize(cv2.GaussianBlur(small, (0, 0), max(2, int(8 * ctx.S))), (ctx.W, ctx.H), interpolation=cv2.INTER_LINEAR)
        img = cv2.add(img, bloom)
        img = cv2.add(img, (ctx.glow * 0.50).astype(np.uint8))
    if glitch > 0.01:
        sh = max(2, int(22 * glitch * ctx.S))
        img[:, :, 0] = np.roll(img[:, :, 0], sh, axis=1)
        img[:, :, 2] = np.roll(img[:, :, 2], -sh, axis=1)
        rng = np.random.default_rng(int(t_global * 60) + 1)
        for _ in range(int(6 * glitch)):
            ry = int(rng.integers(0, ctx.H - 12)); rh = int(rng.integers(4, 14))
            img[ry:ry + rh] = np.roll(img[ry:ry + rh], int(rng.integers(-35, 35)), axis=1)
    if abs(shake[0]) > 0.2 or abs(shake[1]) > 0.2:
        img = cv2.warpAffine(img, np.float32([[1, 0, int(shake[0] * ctx.S)], [0, 1, int(shake[1] * ctx.S)]]),
                             (ctx.W, ctx.H), borderMode=cv2.BORDER_REFLECT)
    pw = int(ctx.W * (sid / float(total_scenes)))
    cv2.rectangle(img, (0, 0), (ctx.W, ctx.sf(5)), ctx.th["grid"], -1)
    cv2.rectangle(img, (0, 0), (pw, ctx.sf(5)), ctx.th["cyan"], -1)
    fnt_sm = get_font(FONT_MONO, 19 * ctx.S)
    blend_rect(img, ctx.sx(32), ctx.sx(22), ctx.sx(335), ctx.sx(58), ctx.th["panel"], alpha=0.78, radius=ctx.sf(10), border=ctx.th["grid"], bw=1)
    blend_rect(img, ctx.W - ctx.sx(150), ctx.sx(22), ctx.W - ctx.sx(32), ctx.sx(58), ctx.th["panel"], alpha=0.78, radius=ctx.sf(10), border=ctx.th["grid"], bw=1)
    pil = Image.fromarray(img); d = ImageDraw.Draw(pil)
    d.text((ctx.sx(50), ctx.sx(40)), act_label, font=fnt_sm, fill=ctx.th["muted"], anchor="lm")
    d.text((ctx.W - ctx.sx(91), ctx.sx(40)), f"{sid:02d}/{total_scenes:02d}", font=fnt_sm, fill=ctx.th["cyan"], anchor="mm")
    img = np.array(pil, copy=True)
    gap = ctx.sf(14); sx0 = ctx.W // 2 - (28 * gap) // 2; by = ctx.H - ctx.sf(10)
    bp = math.exp(-((t_global * 2.0) % 1.0) * 5.0)
    bcol = ctx.th["grid"] if ctx.th["is_light"] else tuple(int(v * 0.45) for v in ctx.th["cyan"])
    for k in range(28):
        bh = int((4 + 14 * (0.35 + 0.65 * abs(math.sin(t_global * 4.5 + k * 0.45))) * (0.5 + 0.5 * bp)) * ctx.S)
        cv2.rectangle(img, (sx0 + k * gap, by - bh), (sx0 + k * gap + max(3, ctx.sf(6)), by), bcol, -1)
    return img


# Candlestick chart datasets
TRAP_C = [(560, 490, 580, 510), (510, 450, 530, 470), (470, 445, 565, 545), (545, 525, 675, 650), (650, 575, 682, 595),
          (595, 535, 620, 555), (555, 540, 678, 655), (655, 635, 780, 622), (622, 415, 640, 435), (435, 290, 450, 315)]
EQL_C = [(390, 350, 520, 490), (490, 470, 665, 610), (610, 490, 635, 505), (505, 405, 525, 420), (420, 400, 565, 545),
         (545, 525, 665, 625), (625, 480, 645, 495), (495, 385, 515, 405), (405, 390, 585, 560), (560, 540, 665, 620),
         (620, 490, 640, 510), (510, 495, 795, 580), (580, 345, 595, 365)]
PB_C = [(490, 455, 625, 600), (600, 580, 765, 740), (740, 705, 865, 725), (725, 615, 742, 630), (630, 415, 640, 435),
        (435, 365, 540, 390), (390, 375, 515, 495), (495, 480, 585, 575), (575, 410, 592, 425), (425, 290, 442, 310)]


SCENES = [
    (1, 3.0, "ACT 01 // THE TRAP", "cyber", "impact"), (2, 4.0, "ACT 01 // THE TRAP", "cyber", "whoosh"),
    (3, 3.0, "ACT 01 // THE TRAP", "cyber", "coin"), (4, 3.0, "ACT 01 // THE TRAP", "cyber", "laser"),
    (5, 4.0, "ACT 01 // THE TRAP", "cyber", "impact"), (6, 4.0, "ACT 01 // THE TRAP", "cyber", "whoosh"),
    (7, 3.0, "ACT 01 // THE TRAP", "cyber", "glitch"), (8, 3.5, "ACT 01 // THE TRAP", "cyber", "laser"),
    (9, 4.0, "ACT 01 // THE TRAP", "blueprint", "whoosh"), (10, 4.0, "ACT 01 // THE TRAP", "blueprint", "coin"),
    (11, 4.0, "ACT 01 // THE TRAP", "cyber", "laser"), (12, 3.5, "ACT 01 // THE TRAP", "cyber", "impact"),
    (13, 4.0, "ACT 02 // THE ENGINE", "blueprint", "whoosh"), (14, 4.0, "ACT 02 // THE ENGINE", "blueprint", "laser"),
    (15, 4.0, "ACT 02 // THE ENGINE", "blueprint", "whoosh"), (16, 4.0, "ACT 02 // THE ENGINE", "blueprint", "impact"),
    (17, 4.0, "ACT 02 // THE ENGINE", "blueprint", "laser"), (18, 4.0, "ACT 02 // THE ENGINE", "blueprint", "glitch"),
    (19, 4.0, "ACT 02 // THE ENGINE", "blueprint", "impact"), (20, 4.0, "ACT 02 // THE ENGINE", "blueprint", "glitch"),
    (21, 4.0, "ACT 02 // THE ENGINE", "blueprint", "coin"), (22, 3.5, "ACT 02 // THE ENGINE", "blueprint", "laser"),
    (23, 4.5, "ACT 02 // THE ENGINE", "cyber", "impact"), (24, 3.0, "ACT 02 // THE ENGINE", "cyber", "coin"),
    (25, 3.0, "ACT 03 // MAGNETS", "riso", "whoosh"), (26, 4.0, "ACT 03 // MAGNETS", "riso", "coin"),
    (27, 4.0, "ACT 03 // MAGNETS", "riso", "impact"), (28, 4.0, "ACT 03 // MAGNETS", "riso", "glitch"),
    (29, 4.0, "ACT 03 // MAGNETS", "riso", "coin"), (30, 4.5, "ACT 03 // MAGNETS", "cyber", "laser"),
    (31, 4.0, "ACT 03 // MAGNETS", "riso", "whoosh"), (32, 4.0, "ACT 03 // MAGNETS", "blueprint", "laser"),
    (33, 4.0, "ACT 03 // MAGNETS", "cyber", "whoosh"), (34, 4.0, "ACT 03 // MAGNETS", "cyber", "impact"),
    (35, 3.5, "ACT 03 // MAGNETS", "cyber", "laser"), (36, 3.5, "ACT 03 // MAGNETS", "cyber", "whoosh"),
    (37, 2.5, "ACT 03 // MAGNETS", "riso", "coin"),
    (38, 3.5, "ACT 04 // PLAYBOOK", "sniper", "whoosh"), (39, 4.0, "ACT 04 // PLAYBOOK", "sniper", "laser"),
    (40, 4.0, "ACT 04 // PLAYBOOK", "sniper", "glitch"), (41, 4.0, "ACT 04 // PLAYBOOK", "sniper", "coin"),
    (42, 4.0, "ACT 04 // PLAYBOOK", "sniper", "impact"), (43, 3.5, "ACT 04 // PLAYBOOK", "sniper", "whoosh"),
    (44, 4.0, "ACT 04 // PLAYBOOK", "sniper", "laser"), (45, 4.0, "ACT 04 // PLAYBOOK", "sniper", "coin"),
    (46, 3.5, "ACT 04 // PLAYBOOK", "sniper", "whoosh"), (47, 4.0, "ACT 04 // PLAYBOOK", "sniper", "laser"),
    (48, 4.0, "ACT 04 // PLAYBOOK", "sniper", "victory"), (49, 3.5, "ACT 04 // PLAYBOOK", "sniper", "coin"),
    (50, 3.5, "ACT 05 // CHEAT MATH", "arcade", "whoosh"), (51, 4.0, "ACT 05 // CHEAT MATH", "arcade", "coin"),
    (52, 4.5, "ACT 05 // CHEAT MATH", "arcade", "coin"), (53, 4.5, "ACT 05 // CHEAT MATH", "arcade", "victory"),
    (54, 3.5, "ACT 05 // CHEAT MATH", "arcade", "whoosh"), (55, 4.5, "ACT 05 // CHEAT MATH", "arcade", "impact"),
    (56, 4.0, "ACT 05 // CHEAT MATH", "arcade", "glitch"), (57, 5.0, "ACT 05 // CHEAT MATH", "arcade", "laser"),
    (58, 3.5, "ACT 05 // CHEAT MATH", "arcade", "impact"), (59, 4.0, "ACT 05 // CHEAT MATH", "arcade", "coin"),
    (60, 4.0, "ACT 05 // CHEAT MATH", "arcade", "victory"),
    (61, 3.5, "ACT 06 // BOSS RUN", "cyber", "whoosh"), (62, 4.0, "ACT 06 // BOSS RUN", "cyber", "laser"),
    (63, 3.5, "ACT 06 // BOSS RUN", "cyber", "coin"), (64, 3.5, "ACT 06 // BOSS RUN", "cyber", "glitch"),
    (65, 4.0, "ACT 06 // BOSS RUN", "cyber", "impact"), (66, 4.0, "ACT 06 // BOSS RUN", "cyber", "laser"),
    (67, 4.0, "ACT 06 // BOSS RUN", "cyber", "whoosh"), (68, 4.5, "ACT 06 // BOSS RUN", "cyber", "victory"),
    (69, 4.0, "ACT 06 // BOSS RUN", "cyber", "coin"), (70, 4.0, "ACT 06 // BOSS RUN", "cyber", "impact"),
    (71, 3.0, "ACT 06 // BOSS RUN", "cyber", "victory"),
]


# ==============================================================================
# 4. BESPOKE SCENE DIRECTORS (71 INDIVIDUAL CHOREOGRAPHED SCENES)
# ==============================================================================
def render_scene(sid, p, t, bgs, W, H, act_label, theme_name):
    ctx = FrameCtx(theme_name, bgs, W, H, t)
    th = ctx.th; shake = (0.0, 0.0); glitch = 0.0

    # ---- ACT 1: THE TRAP (1..12) ----
    if sid == 1:
        for ri in range(4):
            a = 1.0 - ((p * 1.4 + ri * 0.25) % 1.0)
            circ_v(ctx, 960, 540, ((p * 1.4 + ri * 0.25) % 1.0) * 650, tuple(int(c * a) for c in th["cyan"]), 2.5, glow=True)
        speed_lines(ctx, 960, 540, 0.35 * (1.0 - p), th["cyan"])
        txt(ctx, "MARKET CHESS", 960, 440, size=112 * clamp(ease_out_back(p * 1.6), 0.5, 1.05))
        tag(ctx, "LEVEL 1: THE LIQUIDITY TRAP", 960, 590, th["gold"], 38, (p - 0.15) * 3.0)
        if p < 0.25: glitch = 0.65 * (1.0 - p / 0.25)

    elif sid == 2:
        txt(ctx, "LOOKS LIKE SAFE SUPPORT", 960, 130, size=50)
        chart_bg(ctx, 130, 220, 1790, 930, th["cyan"])
        line_v(ctx, 210, 685, lerp(210, 1700, ease_out_cubic(p * 1.8)), 685, th["cyan"], 4, glow=True)
        chart_series(ctx, TRAP_C[:7], 280, 185, 58, 2.0 + p * 5.2)
        tag(ctx, "TRIPLE BOUNCE", 1420, 765, th["cyan"], 32, (p - 0.45) * 3.0)

    elif sid == 3:
        txt(ctx, "RETAIL ENTERS LONG", 960, 130, size=50)
        chart_bg(ctx, 130, 220, 1290, 930, th["cyan"])
        line_v(ctx, 170, 685, 1250, 685, th["cyan"], 3)
        chart_series(ctx, TRAP_C[:7], 240, 145, 50)
        panel(ctx, 1340, 220, 1810, 930, th["green"])
        bot(ctx, 1575, 440, 1.7, "happy", t, th["green"])
        bp = math.sin(clamp((p - 0.35) * 5.0) * math.pi) * 10
        box_v(ctx, 1425, 660 + bp, 1725, 750 + bp, th["green"], alpha=0.92, rad=18)
        txt(ctx, "BUY NOW", 1575, 705 + bp, col=(10, 20, 20), size=36, shadow=False)
        if p > 0.45:
            rp = (p - 0.45) / 0.55
            circ_v(ctx, 1575, 705, 45 + rp * 85, th["green"], fill=3)
            dash_v(ctx, 170, 645, 1250, 645, th["green"], 3)
            tag(ctx, "BUY ENTRY", 310, 310, th["green"], 28, (p - 0.45) * 4.0)

    elif sid == 4:
        txt(ctx, "SHIELD BELOW SUPPORT", 960, 130, size=50)
        chart_bg(ctx, 130, 220, 1290, 930, th["cyan"])
        line_v(ctx, 170, 685, 1250, 685, th["cyan"], 3)
        chart_series(ctx, TRAP_C[:7], 240, 145, 50)
        dash_v(ctx, 170, 745, 1250, 745, th["red"], 3.5)
        panel(ctx, 1340, 220, 1810, 930, th["red"])
        bot(ctx, 1575, 420, 1.6, "cool", t)
        shield(ctx, 960, lerp(620, 745, ease_out_back(p * 1.4)), 48, th["red"])
        tag(ctx, "STOP LOSS LOCKED", 1575, 740, th["red"], 30, (p - 0.25) * 3.0)

    elif sid == 5:
        txt(ctx, "WHY DOES THIS ALWAYS HAPPEN?", 960, 130, size=50)
        chart_bg(ctx, 130, 220, 1290, 930, th["red"])
        line_v(ctx, 170, 685, 1250, 685, th["cyan"], 3); dash_v(ctx, 170, 745, 1250, 745, th["red"], 3)
        chart_series(ctx, TRAP_C[:8], 240, 130, 48, 7.0 + clamp(p * 1.3))
        hit = p > 0.38
        if hit:
            hp = (p - 0.38) / 0.62
            circ_v(ctx, 240 + 7 * 130, 780, 18 + hp * 75, th["red"], fill=4, glow=True)
            particles(ctx, 240 + 7 * 130, 780, hp, th["red"], seed=11, count=28, spread=200)
            shake = (math.sin(t * 55) * 14 * (1 - hp), math.cos(t * 48) * 10 * (1 - hp))
            tag(ctx, "1 PIXEL PAST SL", 820, 860, th["gold"], 30, hp * 3.0)
        panel(ctx, 1340, 220, 1810, 930, th["red"])
        bot(ctx, 1575, 440, 1.7, "rekt" if hit else "panic", t, th["red"])
        hw = lerp(320, 95, ease_out_cubic((p - 0.38) * 2.5)) if hit else 320
        box_v(ctx, 1410, 620, 1740, 660, (30, 14, 24), 0.9, 10, th["red"], 2)
        box_v(ctx, 1414, 624, 1414 + hw, 656, th["red"], 0.95, 8)
        tag(ctx, "STOPPED OUT!" if hit else "DANGER...", 1575, 755, th["red"], 32)

    elif sid == 6:
        txt(ctx, "THEN IT ROCKETS WITHOUT YOU", 960, 130, size=50)
        chart_bg(ctx, 130, 220, 1290, 930, th["green"])
        dash_v(ctx, 170, 290, 1250, 290, th["gold"], 3)
        chart_series(ctx, TRAP_C, 210, 102, 44, 8.0 + p * 2.2)
        if p > 0.35:
            speed_lines(ctx, 1120, 310, 0.35, th["green"], 6)
            tag(ctx, "TP HIT!", 1110, 255, th["gold"], 30, (p - 0.35) * 3.0)
        panel(ctx, 1340, 220, 1810, 930, th["red"])
        bot(ctx, 1575, 470, 1.8, "rekt", t, th["red"])
        tag(ctx, "LEFT BEHIND", 1575, 745, th["red"], 32)

    elif sid == 7:
        chart_bg(ctx, 130, 220, 1790, 930, th["purple"])
        chart_series(ctx, TRAP_C, 260, 150, 56, max(1.0, 10.0 - p * 2.5))
        glitch = 0.9 * math.sin(p * math.pi)
        for k in range(3):
            rx = ctx.sx(960 - 110 + k * 90 - ((p * 220) % 90))
            pts = np.array([[rx + ctx.sx(50), ctx.sx(480)], [rx, ctx.sx(540)], [rx + ctx.sx(50), ctx.sx(600)]], dtype=np.int32)
            cv2.polylines(ctx.base, [pts], False, th["purple"], ctx.sf(8), cv2.LINE_AA)
            cv2.polylines(ctx.glow, [pts], False, th["purple"], ctx.sf(10), cv2.LINE_AA)
        tag(ctx, "<< REWIND TO THE WICK", 960, 720, th["purple"], 40)

    elif sid == 8:
        txt(ctx, "LOOK CLOSER AT THAT WICK", 960, 130, size=50)
        panel(ctx, 260, 210, 1660, 930, th["gold"])
        circ_v(ctx, 960, 580, 280, (8, 14, 28))
        draw_candle(ctx, 960, 330, 310, 760, 440, 90 * lerp(1.0, 2.4, ease_out_cubic(p)) * 0.5, th["red"])
        dash_v(ctx, 700, 675, 1220, 675, th["red"], 4)
        circ_v(ctx, 960, 580, 280, th["gold"], fill=6, glow=True)
        crosshair(ctx, 960, 760, 55, th["cyan"], t * 2.5)
        tag(ctx, "400% MACRO ZOOM", 960, 895, th["gold"], 32)

    elif sid == 9:
        txt(ctx, "IT WASN'T BAD LUCK", 960, 130, size=50)
        chart_bg(ctx, 130, 220, 1790, 930, th["cyan"])
        chart_series(ctx, TRAP_C[:8], 270, 180, 56)
        sx_v = lerp(170, 1750, ease_in_out_cubic(p))
        if sx_v > 350: box_v(ctx, 240, 715, min(sx_v, 1680), 865, th["red"], 0.22, 14, th["red"], 2)
        line_v(ctx, sx_v, 240, sx_v, 910, th["cyan"], 6, glow=True)
        tag(ctx, "THERMAL SCAN: HIDDEN ORDERS", 960, 800, th["gold"], 34, (p - 0.35) * 2.5)

    elif sid == 10:
        txt(ctx, "EVERYBODY HIDES IN THE SAME SPOT", 960, 130, size=48)
        panel(ctx, 140, 220, 1780, 930, th["cyan"])
        for i in range(6):
            bx = 300 + i * 260
            bot(ctx, bx, 390, 0.85, "happy", t + i * 0.4, th["cyan"])
            coin(ctx, bx, lerp(470, 725, ease_out_cubic(clamp(p * 1.4 - i * 0.12))), 24, "$", th["red"])
        dash_v(ctx, 200, 620, 1720, 620, th["cyan"], 3)
        box_v(ctx, 200, 675, 1720, 820, th["red"], 0.16, 16, th["red"], 2)
        tag(ctx, "CROWD STOP LOSSES", 960, 865, th["red"], 34)

    elif sid == 11:
        txt(ctx, "STOPS BECOME MARKET FUEL", 960, 130, size=50)
        chest(ctx, 560, 460, 1360, 740, clamp(0.2 + p * 0.85), t, "$$$ LIQUIDITY FUEL", th["gold"])
        for sd in (-1, 1):
            curve_v(ctx, [(960 + sd * 680, 300), (960 + sd * 320, 380), (960 + sd * 120, 490)], th["cyan"], 5, arrow=True)

    elif sid == 12:
        txt(ctx, "THIS IS THE REAL GAME", 960, 130, size=48)
        whale(ctx, lerp(620, 860, ease_out_cubic(p)), 520, 2.2, t, 0.25 + 0.35 * math.sin(p * math.pi))
        chest(ctx, 1140, 520, 1660, 740, 1.0, t, "", th["gold"])
        tag(ctx, "LIQUIDITY", 960, 875, th["purple"], 58, p * 2.2)

    # ---- ACT 2: THE ENGINE (13..24) ----
    elif sid == 13:
        txt(ctx, "WHAT YOU SEE  VS  WHAT MOVES PRICE", 960, 130, size=46)
        chart_bg(ctx, 110, 220, 910, 930, th["cyan"])
        chart_series(ctx, EQL_C[:7], 190, 100, 44)
        tag(ctx, "SURFACE CHART", 510, 875, th["cyan"], 30)
        panel(ctx, 1010, 220, 1810, 930, th["gold"])
        rng = np.random.default_rng(13)
        for r in range(8):
            for c_i in range(6):
                w = lerp(35, 95, rng.random()) * (0.8 + 0.25 * (0.5 + 0.5 * math.sin(t * 5 + r + c_i)))
                box_v(ctx, 1080 + c_i * 115, 285 + r * 66, 1080 + c_i * 115 + w, 329 + r * 66, th["green"] if r >= 4 else th["red"], 0.72, 8)
        tag(ctx, "ORDER ENGINE", 1410, 875, th["gold"], 30)

    elif sid == 14:
        txt(ctx, "INSIDE ONE CANDLESTICK", 960, 130, size=50)
        draw_candle(ctx, 390, 660, 280, 830, 370, 130, th["green"])
        tag(ctx, "SHELL", 390, 910, th["cyan"], 30)
        cv2.arrowedLine(ctx.base, (ctx.sx(520), ctx.sx(540)), (ctx.sx(690), ctx.sx(540)), th["gold"], ctx.sf(6), cv2.LINE_AA, tipLength=0.25)
        box_v(ctx, 760, 365, 1000, 675, th["cyan"], 0.14, 14, th["cyan"], 2)
        line_v(ctx, 880, 275, 880, 845, th["muted"], 2)
        pts = [(880, 660), (820, 750), (880, 825), (945, 680), (805, 550), (955, 435), (880, 290), (892, 375)]
        nv = max(2, int(2 + p * (len(pts) - 1)))
        spts = np.array([[ctx.sx(x), ctx.sx(y)] for x, y in pts[:nv]], dtype=np.int32)
        cv2.polylines(ctx.base, [spts], False, th["gold"], ctx.sf(5), cv2.LINE_AA)
        cv2.polylines(ctx.glow, [spts], False, th["gold"], ctx.sf(7), cv2.LINE_AA)
        for k, pt in enumerate(spts): cv2.circle(ctx.base, tuple(pt), ctx.sf(8), th["green"] if k % 2 else th["red"], -1, cv2.LINE_AA)
        tag(ctx, "LIVE TICKS", 880, 910, th["gold"], 30)
        panel(ctx, 1140, 240, 1790, 860, th["purple"])
        for bx, bh, bc in [(1280, 50, th["red"]), (1380, 90, th["red"]), (1480, 150, th["purple"]), (1580, 240, th["cyan"]), (1680, 320, th["green"])]:
            iso_box(ctx, bx, 720, 42, 42, bh * ease_out_cubic(p * 1.4), bc, glow=True)
        tag(ctx, "DEPTH STACKS", 1465, 820, th["purple"], 30)

    elif sid == 15:
        txt(ctx, "EVERY TICK IS A BATTLE", 960, 130, size=50)
        panel(ctx, 130, 220, 1790, 920, th["cyan"])
        cx_b = 960 + math.sin(t * 7.0) * 140
        line_v(ctx, 260, 540, cx_b, 540, th["green"], 24, glow=True)
        line_v(ctx, 1660, 540, cx_b, 540, th["red"], 24, glow=True)
        circ_v(ctx, cx_b, 540, 42, th["gold"], glow=True)
        particles(ctx, cx_b, 540, (p * 3.0) % 1.0, th["gold"], 15, 16, 130)
        tag(ctx, "BUY ORDERS", 360, 760, th["green"], 34); tag(ctx, "SELL ORDERS", 1560, 760, th["red"], 34)

    elif sid == 16:
        txt(ctx, "THIN WALLS SHATTER. THICK WALLS BOUNCE.", 960, 130, size=44)
        panel(ctx, 130, 220, 910, 920, th["red"])
        if p < 0.45: iso_box(ctx, 560, 680, 55, 55, 110, th["red"], glow=True)
        else: particles(ctx, 560, 620, (p - 0.45) / 0.55, th["red"], 16, 26, 200)
        circ_v(ctx, lerp(230, 820, ease_in_out_cubic(p)), 620, 28, th["cyan"], glow=True)
        tag(ctx, "THIN = BREAKS", 520, 855, th["red"], 30)
        panel(ctx, 1010, 220, 1790, 920, th["green"])
        iso_box(ctx, 1480, 720, 75, 75, 380, th["green"], glow=True)
        circ_v(ctx, lerp(1120, 1390, ease_out_cubic(1.0 - abs(p * 2.0 - 1.0))), 560, 28, th["gold"], glow=True)
        tag(ctx, "THICK = BOUNCES", 1400, 855, th["green"], 30)

    elif sid == 17:
        txt(ctx, "PRICE IS DRAWN TO LIQUIDITY", 960, 130, size=50)
        panel(ctx, 140, 220, 1780, 920, th["cyan"])
        chest(ctx, 1260, 430, 1680, 680, 1.0, t, "ORDER CLUSTER", th["gold"])
        for oy in (-140, 0, 140): curve_v(ctx, [(300, 555), (780, 555 + oy), (1240, 555)], th["cyan"], 3)
        ox = lerp(310, 1220, ease_in_out_cubic(p))
        circ_v(ctx, ox, 555, 34, th["green"], glow=True)
        tag(ctx, "PRICE", ox, 470, th["green"], 26)

    elif sid == 18:
        txt(ctx, "YOUR STOP LOSS = A FORCED SELL", 960, 130, size=48)
        panel(ctx, 180, 220, 1740, 920, th["red"])
        shield(ctx, 520, 540, 85, th["cyan"], cracked=(p > 0.35))
        tag(ctx, "LONG STOP LOSS", 520, 730, th["cyan"], 30)
        cv2.arrowedLine(ctx.base, (ctx.sx(720), ctx.sx(540)), (ctx.sx(1080), ctx.sx(540)), th["gold"], ctx.sf(8), cv2.LINE_AA, tipLength=0.25)
        if p > 0.35:
            cv2.arrowedLine(ctx.base, (ctx.sx(1380), ctx.sx(340)), (ctx.sx(1380), ctx.sx(780)), th["red"], ctx.sf(18), cv2.LINE_AA, tipLength=0.22)
            cv2.arrowedLine(ctx.glow, (ctx.sx(1380), ctx.sx(340)), (ctx.sx(1380), ctx.sx(780)), th["red"], ctx.sf(24), cv2.LINE_AA, tipLength=0.22)
            tag(ctx, "MARKET SELL ORDER!", 1380, 845, th["red"], 32, (p - 0.35) * 3.0)

    elif sid == 19:
        txt(ctx, "STOP CASCADE = CHAIN REACTION", 960, 130, size=48)
        panel(ctx, 140, 220, 1780, 920, th["red"])
        line_v(ctx, 220, 705, 1700, 705, th["grid"], 4)
        for i in range(7):
            dx, dy = ctx.sx(340 + i * 205), ctx.sx(700)
            fall = clamp((p * 1.4 - i * 0.13) * 3.0)
            ang = lerp(0.0, 1.12, ease_out_cubic(fall))
            ux, uy, nx, ny, hd, hw = math.sin(ang), -math.cos(ang), math.cos(ang), math.sin(ang), ctx.sx(235), ctx.sx(32)
            poly = np.array([[dx - nx * hw, dy - ny * hw], [dx + nx * hw, dy + ny * hw],
                             [dx + ux * hd + nx * hw, dy + uy * hd + ny * hw], [dx + ux * hd - nx * hw, dy + uy * hd - ny * hw]], dtype=np.int32)
            cv2.fillPoly(ctx.base, [poly], th["red"] if fall > 0.3 else th["cyan"], cv2.LINE_AA)
            cv2.polylines(ctx.base, [poly], True, th["text"], ctx.sf(2.5), cv2.LINE_AA)
            cv2.line(ctx.base, (int(dx + ux * hd * 0.5 - nx * hw * 0.7), int(dy + uy * hd * 0.5 - ny * hw * 0.7)),
                     (int(dx + ux * hd * 0.5 + nx * hw * 0.7), int(dy + uy * hd * 0.5 + ny * hw * 0.7)), (14, 18, 32), ctx.sf(3), cv2.LINE_AA)
            cv2.circle(ctx.base, (int(dx + ux * hd * 0.75), int(dy + uy * hd * 0.75)), ctx.sf(8), (14, 18, 32), -1, cv2.LINE_AA)
            cv2.circle(ctx.base, (int(dx + ux * hd * 0.25), int(dy + uy * hd * 0.25)), ctx.sf(8), (14, 18, 32), -1, cv2.LINE_AA)
            if 0.25 < fall < 0.85: particles(ctx, (dx + ux * hd) / ctx.S, (dy + uy * hd) / ctx.S, (fall - 0.25) / 0.6, th["gold"], i + 20, 8, 90)
        tag(ctx, "DOMINO SELL PRESSURE", 960, 845, th["red"], 36)

    elif sid == 20:
        txt(ctx, "WHALES CAN'T BUY IN SMALL POOLS", 960, 130, size=46)
        panel(ctx, 140, 220, 1780, 920, th["purple"])
        whale(ctx, 520, 530, 2.0, t, 0.35)
        tag(ctx, "$500M ORDER", 520, 765, th["purple"], 34)
        coin(ctx, 960, 620, 32, "$", th["cyan"]); tag(ctx, "TINY POOL", 960, 695, th["cyan"], 24)
        gx, gy, gr = ctx.sx(1380), ctx.sx(580), ctx.sf(200)
        cv2.ellipse(ctx.base, (gx, gy), (gr, gr), 0, 180, 360, th["grid"], ctx.sf(28), cv2.LINE_AA)
        sw = int(lerp(180, 355, ease_out_cubic(p * 1.2)))
        cv2.ellipse(ctx.base, (gx, gy), (gr, gr), 0, 180, sw, th["red"], ctx.sf(28), cv2.LINE_AA)
        cv2.ellipse(ctx.glow, (gx, gy), (gr, gr), 0, 180, sw, th["red"], ctx.sf(28), cv2.LINE_AA)
        tag(ctx, "SLIPPAGE: EXTREME!", 1380, 745, th["red"], 32)

    elif sid == 21:
        txt(ctx, "WHALES NEED MASSIVE SELLERS", 960, 130, size=50)
        gap = lerp(260, 16, ease_out_back(p * 1.35))
        panel(ctx, 240, 320, 960 - gap, 760, th["green"])
        txt(ctx, "WHALE BUY", 600 - gap / 2, 490, th["green"], 46); txt(ctx, "+$500M", 600 - gap / 2, 590, th["text"], 58)
        panel(ctx, 960 + gap, 320, 1680, 760, th["red"])
        txt(ctx, "RETAIL STOPS", 1320 + gap / 2, 490, th["red"], 46); txt(ctx, "-$500M", 1320 + gap / 2, 590, th["text"], 58)
        if gap < 30:
            particles(ctx, 960, 540, clamp((p - 0.5) * 2.5), th["gold"], 21, 26, 210)
            tag(ctx, "PERFECT MATCH!", 960, 855, th["gold"], 38)

    elif sid == 22:
        txt(ctx, "WHERE DO MASSIVE SELLS HIDE?", 960, 130, size=48)
        chart_bg(ctx, 130, 220, 1790, 930, th["cyan"])
        chart_series(ctx, EQL_C[:10], 260, 145, 52)
        chest(ctx, 320, 680, 1580, 845, 1.0, t, "", th["gold"])
        crosshair(ctx, lerp(420, 1180, ease_in_out_cubic(p)), 760, 62, th["red"], t * 3.0)
        tag(ctx, "TARGET ACQUIRED", 960, 890, th["red"], 34)

    elif sid == 23:
        txt(ctx, "DIVE. SWALLOW. LAUNCH.", 960, 130, size=52)
        chart_bg(ctx, 130, 220, 1790, 930, th["purple"])
        if p < 0.5:
            q = p / 0.5
            chest(ctx, 760, 620, 1260, 820, 1.0 - 0.8 * q, t, "", th["gold"])
            whale(ctx, lerp(320, 960, q), lerp(440, 680, ease_in_out_cubic(q)), 1.8, t, 0.75)
        else:
            q = (p - 0.5) / 0.5
            chest(ctx, 420, 680, 900, 840, 0.12, t, "EMPTIED POOL", th["muted"])
            wx, wy = lerp(960, 1490, q), lerp(660, 360, ease_out_cubic(q))
            curve_v(ctx, [(780, 690), (1150, 570), (wx, wy)], th["green"], 14)
            whale(ctx, wx, wy, 1.85, t, 0.25)
            speed_lines(ctx, wx, wy, 0.35, th["green"], 23)
            tag(ctx, "FULL TANK -> LAUNCH!", 1440, 780, th["green"], 36)

    elif sid == 24:
        txt(ctx, "SAME CANDLE. DIFFERENT EYES.", 960, 130, size=50)
        panel(ctx, 150, 260, 880, 870, th["red"])
        txt(ctx, "RETAIL SEES:", 515, 370, th["muted"], 34); txt(ctx, "BREAKDOWN!", 515, 520, th["red"], 58); tag(ctx, "PANIC SELLS", 515, 710, th["red"], 34)
        panel(ctx, 1040, 260, 1770, 870, th["green"])
        txt(ctx, "SMART MONEY SEES:", 1405, 370, th["muted"], 34); txt(ctx, "REFILL COMPLETE", 1405, 520, th["green"], 52); tag(ctx, "RIDE THE WAVE", 1405, 710, th["green"], 34)

    # ---- ACT 3: MAGNETS & TRAPS (25..37) ----
    elif sid == 25:
        txt(ctx, "3 LIQUIDITY MAGNETS", 960, 150, size=62)
        for idx, (num, title, col) in enumerate([("1", "EQUAL LOWS", th["red"]), ("2", "TRENDLINES", th["cyan"]), ("3", "ROUND NUMBERS", th["purple"])]):
            cx_c = 380 + idx * 580; pop = ease_out_back(clamp((p * 1.8) - idx * 0.28))
            if pop > 0.05:
                panel(ctx, cx_c - 230, 310, cx_c + 230, 820, col, bw=3)
                txt(ctx, f"#{num}", cx_c, 460, col, 96); tag(ctx, title, cx_c, 680, col, 32, pop)

    elif sid == 26:
        txt(ctx, "MAGNET #1: EQUAL LOWS", 960, 130, size=52)
        chart_bg(ctx, 130, 220, 1790, 930, th["text"])
        dash_v(ctx, 200, 665, 1700, 665, th["red"], 4)
        box_v(ctx, 200, 679, 1700, 830, th["red"], 0.15, 16, th["red"], 2)
        chart_series(ctx, EQL_C[:11], 240, 118, 46, 3.0 + p * 8.2)
        for i in range(9): coin(ctx, 290 + i * 165, 755, 24, "$", th["gold"])
        tag(ctx, "$$$ POOL BELOW TRIPLE FLOOR", 960, 875, th["red"], 34)

    elif sid == 27:
        txt(ctx, "THE STOP-RUN TRAP", 960, 130, size=52)
        chart_bg(ctx, 130, 220, 1790, 930, th["red"])
        dash_v(ctx, 200, 665, 1700, 665, th["red"], 3.5)
        chart_series(ctx, EQL_C, 220, 114, 46, 11.0 + p * 2.2)
        if p > 0.3:
            crosshair(ctx, 220 + 11 * 114, 795, 55, th["red"], t * 3.5)
            tag(ctx, "TRAP! SNAP BACK!", 1440, 355, th["green"], 34, (p - 0.3) * 3.0)

    elif sid == 28:
        txt(ctx, "MAGNET #2: TRENDLINE BAIT", 960, 130, size=52)
        chart_bg(ctx, 130, 220, 1790, 930, th["cyan"])
        line_v(ctx, 250, 780, 1450, 440, th["cyan"], 5)
        pts = [(260, 770), (460, 560), (650, 665), (860, 440), (1050, 550), (1250, 340), (1440, 620), (1650, 320)]
        curve_v(ctx, pts[:max(2, int(2 + p * (len(pts) - 1)))], th["text"], 7, glow=False)
        for px, py in [(260, 770), (650, 665), (1050, 550)]: coin(ctx, px + 25, py + 52, 20, "$", th["red"])
        if p > 0.65:
            crosshair(ctx, 1440, 620, 50, th["red"], t * 3)
            tag(ctx, "4TH TOUCH = SWEEP!", 1410, 760, th["red"], 34)

    elif sid == 29:
        txt(ctx, "MAGNET #3: ROUND NUMBERS", 960, 130, size=52)
        panel(ctx, 260, 250, 1660, 880, th["purple"])
        val = lerp(97.45, 100.00, ease_out_cubic(clamp(p * 1.35)))
        co = th["gold"] if val >= 99.95 else th["text"]
        box_v(ctx, 520, 380, 1400, 610, (20, 24, 36), 0.95, 24, co, 4)
        txt(ctx, f"${val:06.2f}", 960, 495, co, 118, mono=True)
        tag(ctx, "HUMAN BRAIN LOVES $100.00", 960, 725, th["purple"], 36)

    elif sid == 30:
        txt(ctx, "THE HEATMAP VIEW", 960, 130, size=52)
        panel(ctx, 130, 220, 1790, 930, th["gold"])
        pulse = 0.85 + 0.15 * math.sin(t * 5.0)
        for by1, by2, heat in [(290, 330, 0.92), (370, 395, 0.38), (470, 500, 0.25), (640, 675, 0.42), (760, 810, 0.96), (845, 870, 0.30)]:
            c = th["gold"] if heat > 0.7 else th["purple"]
            box_v(ctx, 170, by1, 1750, by2, c, heat * 0.65 * pulse, 6)
            if heat > 0.7: cv2.rectangle(ctx.glow, (ctx.sx(170), ctx.sx(by1)), (ctx.sx(1750), ctx.sx(by2)), tuple(int(v * 0.45) for v in c), -1)
        hm_c = [(550, 500, 585, 515), (515, 470, 535, 485), (485, 480, 625, 605), (605, 590, 795, 730), (730, 520, 750, 540), (540, 415, 555, 430), (430, 300, 445, 315)]
        chart_series(ctx, hm_c, 280, 210, 46, 2.0 + p * 5.1)
        pts = [(280, 550), (490, 485), (700, 605), (910, 785), (1120, 540), (1330, 430), (1540, 310)]
        curve_v(ctx, pts[:max(2, int(2 + p * (len(pts) - 1)))], th["cyan"], 7, arrow=True)
        tag(ctx, "BRIGHTEST GLOW = MAGNET", 960, 895, th["gold"], 32)

    elif sid == 31:
        txt(ctx, "TEXTBOOK MYTH  VS  REALITY", 960, 130, size=50)
        panel(ctx, 130, 230, 910, 910, th["red"])
        line_v(ctx, 200, 660, 840, 660, th["muted"], 4)
        curve_v(ctx, [(230, 420), (520, 650), (810, 390)], th["red"], 8, glow=False)
        tag(ctx, "MYTH: CLEAN BOUNCE", 520, 835, th["red"], 32)
        panel(ctx, 1010, 230, 1790, 910, th["green"])
        line_v(ctx, 1080, 660, 1720, 660, th["muted"], 4)
        curve_v(ctx, [(1110, 420), (1340, 650), (1410, 765), (1690, 360)], th["green"], 8, glow=False, arrow=True)
        crosshair(ctx, 1410, 755, 38, th["gold"], t * 3)
        tag(ctx, "REALITY: SWEEP FIRST", 1400, 835, th["green"], 32)

    elif sid == 32:
        txt(ctx, "WHEN DO THE RAIDS HAPPEN?", 960, 130, size=50)
        cx, cy, r = ctx.sx(960), ctx.sx(575), ctx.sf(275)
        cv2.circle(ctx.base, (cx, cy), r, th["grid"], ctx.sf(32), cv2.LINE_AA)
        for a0, a1, col, w_e in [(270, 390, th["cyan"], 32), (30, 140, th["red"], 34), (145, 255, th["green"], 32)]:
            cv2.ellipse(ctx.base, (cx, cy), (r, r), 0, a0, a1, col, ctx.sf(w_e), cv2.LINE_AA)
        ang = math.radians(-90 + p * 360)
        cv2.line(ctx.base, (cx, cy), (int(cx + math.cos(ang) * r * 0.85), int(cy + math.sin(ang) * r * 0.85)), th["gold"], ctx.sf(7), cv2.LINE_AA)
        circ_v(ctx, 960, 575, 18, th["gold"])
        tag(ctx, "ASIA: BUILD RANGE", 1510, 390, th["cyan"], 28)
        tag(ctx, "LONDON: RAID SWEEP!", 1510, 760, th["red"], 28)
        tag(ctx, "NEW YORK: EXPAND", 410, 620, th["green"], 28)

    elif sid == 33:
        txt(ctx, "THE ASIAN CAGE BUILDS FUEL", 960, 130, size=50)
        chart_bg(ctx, 150, 220, 1770, 920, th["cyan"])
        box_v(ctx, 280, 420, 1440, 690, th["cyan"], 0.14, 12, th["cyan"], 3)
        pts = [(330, 560), (490, 440), (650, 665), (810, 445), (970, 665), (1140, 445), (1320, 660)]
        curve_v(ctx, pts[:max(2, int(2 + p * (len(pts) - 1)))], th["text"], 7, glow=False)
        for k in range(4):
            coin(ctx, 450 + k * 250, 375, 20, "$", th["gold"]); coin(ctx, 450 + k * 250, 740, 20, "$", th["gold"])
        tag(ctx, "$$$ TOP + BOTTOM CHARGED", 960, 865, th["gold"], 34)

    elif sid == 34:
        txt(ctx, "THE LONDON JUDAS SWING", 960, 130, size=52)
        chart_bg(ctx, 150, 220, 1770, 920, th["red"])
        box_v(ctx, 240, 460, 940, 690, th["cyan"], 0.16, 10, th["cyan"], 2)
        tag(ctx, "ASIA BOX", 590, 415, th["cyan"], 26)
        pts = [(280, 580), (460, 480), (640, 660), (880, 485), (1080, 325), (1290, 590), (1560, 815)]
        curve_v(ctx, pts[:max(2, int(2 + p * (len(pts) - 1)))], th["red"], 9, arrow=True)
        if p > 0.45:
            crosshair(ctx, 1080, 325, 48, th["gold"], t * 3.5)
            tag(ctx, "FAKEOUT UP -> REAL MOVE DOWN", 1455, 270, th["red"], 28)

    elif sid == 35:
        txt(ctx, "IMBALANCE: THE FAIR VALUE GAP", 960, 130, size=48)
        chart_bg(ctx, 150, 220, 1770, 920, th["cyan"])
        chart_series(ctx, [(740, 610, 760, 650), (650, 390, 660, 410), (410, 290, 470, 320)], 520, 220, 90, 1.0 + p * 2.2)
        if p > 0.45:
            box_v(ctx, 440, 470, 1620, 610, th["cyan"], 0.26, 10, th["cyan"], 3)
            tag(ctx, "FAIR VALUE GAP (UNFILLED)", 1310, 540, th["cyan"], 30, (p - 0.45) * 3.0)

    elif sid == 36:
        txt(ctx, "PRICE REBALANCES THE GAP", 960, 130, size=50)
        chart_bg(ctx, 150, 220, 1770, 920, th["cyan"])
        box_v(ctx, 350, 495, 1620, 635, th["cyan"], 0.25, 10, th["cyan"], 2)
        pts = [(420, 740), (620, 380), (840, 355), (1050, 565), (1300, 410), (1560, 270)]
        curve_v(ctx, pts[:max(2, int(2 + p * (len(pts) - 1)))], th["green"], 9, arrow=True)
        if p > 0.5:
            crosshair(ctx, 1050, 565, 48, th["green"], t * 3)
            tag(ctx, "FILLED & LAUNCHED", 1050, 745, th["green"], 32)

    elif sid == 37:
        txt(ctx, "YOUR NEW EYES ARE ONLINE", 960, 160, size=56)
        for i, (lbl, col) in enumerate([("EQUAL HIGHS / LOWS", th["red"]), ("TIME-ZONE RAIDS", th["cyan"]), ("FAIR VALUE GAPS", th["green"])]):
            pop = ease_out_back(clamp((p * 1.9) - i * 0.25))
            if pop > 0.05: panel(ctx, 360, 290 + i * 200, 1560, 435 + i * 200, col, bw=3); tag(ctx, lbl, 960, 362 + i * 200, col, 40, pop)

    # ---- ACT 4: THE SNIPER PLAYBOOK (38..49) ----
    elif sid == 38:
        txt(ctx, "GAMBLER  VS  SNIPER", 960, 130, size=56)
        panel(ctx, 130, 220, 910, 920, th["red"]); bot(ctx, 520, 470, 1.9, "panic", t * 1.8, th["red"]); tag(ctx, "CHASES EVERY CANDLE", 520, 775, th["red"], 32)
        panel(ctx, 1010, 220, 1790, 920, th["green"]); bot(ctx, 1400, 470, 1.9, "sniper", t, th["green"]); crosshair(ctx, 1400, 470, 110, th["gold"], t * 1.2); tag(ctx, "WAITS FOR THE TRAP", 1400, 775, th["green"], 32)

    elif sid == 39:
        txt(ctx, "STEP 1: MARK THE LIQUIDITY POOL", 960, 130, size=50)
        chart_bg(ctx, 130, 220, 1790, 920, th["gold"]); chart_series(ctx, PB_C[:2], 320, 145, 58)
        dash_v(ctx, 230, 765, 1660, 765, th["gold"], 4)
        for i in range(5): coin(ctx, 420 + i * 240, 825, 24, "$", th["gold"])
        crosshair(ctx, lerp(420, 1180, p), 765, 55, th["gold"], t * 2.5); tag(ctx, "WAIT FOR PRICE HERE", 1410, 660, th["gold"], 30)

    elif sid == 40:
        txt(ctx, "STEP 2: DO NOT GUESS. HOLD FIRE.", 960, 130, size=50)
        chart_bg(ctx, 130, 220, 1790, 920, th["red"]); dash_v(ctx, 230, 765, 1660, 765, th["gold"], 3.5)
        chart_series(ctx, PB_C[:3], 320, 145, 58, 2.0 + clamp(p * 0.7)); tag(ctx, "HOLD FIRE! WAIT FOR CLOSE!", 1280, 470, th["red"], 36)

    elif sid == 41:
        txt(ctx, "SWEEP CONFIRMED!", 960, 130, size=56)
        chart_bg(ctx, 130, 220, 1790, 920, th["green"]); dash_v(ctx, 230, 765, 1660, 765, th["gold"], 3)
        chart_series(ctx, PB_C[:4], 320, 145, 58, 2.6 + p * 1.4)
        crosshair(ctx, 610, 865, 52, th["green"], t * 3); particles(ctx, 610, 865, p, th["green"], 41, 20, 160)
        tag(ctx, "FUEL GRABBED -> SNAPPED BACK", 1240, 845, th["green"], 34)

    elif sid == 42:
        txt(ctx, "STEP 3: BREAK OF STRUCTURE (BOS)", 960, 130, size=50)
        chart_bg(ctx, 130, 220, 1790, 920, th["green"]); dash_v(ctx, 230, 455, 1660, 455, th["green"], 4)
        chart_series(ctx, PB_C[:6], 320, 145, 58, 4.0 + p * 2.0)
        if p > 0.35: particles(ctx, 900, 455, (p - 0.35) / 0.65, th["green"], 42, 26, 200); tag(ctx, "CEILING SHATTERED!", 1320, 375, th["green"], 36)

    elif sid == 43:
        txt(ctx, "CONTROL JUST CHANGED HANDS", 960, 140, size=52)
        panel(ctx, 180, 260, 1740, 880, th["green"])
        for i in range(6):
            cx, cy = ctx.sx(360 + i * 240), ctx.sx(560); fl = p > (0.15 + i * 0.12)
            col = th["green"] if fl else th["red"]; dy = -ctx.sx(55) if fl else ctx.sx(55)
            pts = np.array([[cx - ctx.sx(50), cy - dy // 2], [cx, cy + dy], [cx + ctx.sx(50), cy - dy // 2]], dtype=np.int32)
            cv2.polylines(ctx.base, [pts], False, col, ctx.sf(14), cv2.LINE_AA); cv2.polylines(ctx.glow, [pts], False, col, ctx.sf(18), cv2.LINE_AA)
        tag(ctx, "BEARS OUT -> BULLS IN CHARGE", 960, 810, th["green"], 36)

    elif sid == 44:
        txt(ctx, "STEP 4: SET LIMIT INSIDE THE GAP", 960, 130, size=50)
        chart_bg(ctx, 130, 220, 1790, 920, th["cyan"]); chart_series(ctx, PB_C[:6], 320, 145, 58)
        box_v(ctx, 760, 540, 1650, 615, th["cyan"], 0.28, 8, th["cyan"], 3); tag(ctx, "LIMIT BUY NET", 1400, 578, th["cyan"], 30, p * 2.5)

    elif sid == 45:
        txt(ctx, "PRICE WALKS INTO YOUR TRAP", 960, 130, size=50)
        chart_bg(ctx, 130, 220, 1790, 920, th["green"]); box_v(ctx, 760, 540, 1650, 615, th["cyan"], 0.22, 8, th["cyan"], 2)
        chart_series(ctx, PB_C[:8], 320, 145, 58, 6.0 + p * 2.0)
        if p > 0.45: crosshair(ctx, 1335, 575, 54, th["green"], t * 3.5); particles(ctx, 1335, 575, (p - 0.45) / 0.55, th["green"], 45, 22, 160); tag(ctx, "SNIPER FILL!", 1335, 700, th["green"], 34)

    elif sid == 46:
        txt(ctx, "HIDE BEHIND THE EMPTIED POOL", 960, 130, size=50)
        chart_bg(ctx, 130, 220, 1790, 920, th["green"]); chart_series(ctx, PB_C[:8], 320, 145, 58)
        dash_v(ctx, 230, 875, 1660, 875, th["green"], 4); shield(ctx, 610, 875, 48, th["green"]); tag(ctx, "POOL ALREADY EMPTIED = SAFE", 1280, 829, th["green"], 30)

    elif sid == 47:
        txt(ctx, "TARGET THE NEXT UNTOUCHED POOL", 960, 130, size=50)
        chart_bg(ctx, 130, 220, 1790, 920, th["gold"]); chart_series(ctx, PB_C[:9], 320, 145, 58, 8.0 + p)
        dash_v(ctx, 230, 290, 1660, 290, th["gold"], 4)
        for i in range(4): coin(ctx, 880 + i * 190, 258, 22, "$", th["gold"])
        crosshair(ctx, 1480, 290, 52, th["gold"], t * 2.5); tag(ctx, "TAKE PROFIT POOL", 460, 335, th["gold"], 30)

    elif sid == 48:
        txt(ctx, "TARGET SMASHED: +3.5R", 960, 130, size=56)
        chart_bg(ctx, 130, 220, 1790, 920, th["green"]); chart_series(ctx, PB_C, 320, 145, 58, 9.0 + p)
        particles(ctx, 1625, 290, p, th["gold"], 48, 36, 260); speed_lines(ctx, 1625, 290, 0.35 * (1 - p), th["gold"], 48)
        tag(ctx, "+3.5R HIT!", 520, 330, th["gold"], 44, p * 2.5)

    elif sid == 49:
        txt(ctx, "THE 4-STEP SNIPER COMBO", 960, 150, size=54)
        for i, (lbl, col) in enumerate([("1. POOL", th["gold"]), ("2. SWEEP", th["red"]), ("3. BOS", th["green"]), ("4. FILL", th["cyan"])]):
            cx_b = 330 + i * 420; lit = p > i * 0.2; pop = ease_out_back(clamp((p - i * 0.2) * 3.5))
            panel(ctx, cx_b - 165, 360, cx_b + 165, 720, col if lit else th["grid"], bw=4 if lit else 2)
            txt(ctx, str(i + 1), cx_b, 475, col if lit else th["muted"], 88); tag(ctx, lbl, cx_b, 625, col, 30, pop if lit else 0.0)

    # ---- ACT 5: CHEAT CODE MATH (50..60) ----
    elif sid == 50:
        txt(ctx, "THE BIGGEST LIE IN TRADING", 960, 130, size=52)
        panel(ctx, 150, 230, 1770, 910, th["purple"])
        tilt = lerp(-0.18, 0.26, ease_out_back(p * 1.4)); cx, cy, L = ctx.sx(960), ctx.sx(610), ctx.sx(520)
        cv2.fillPoly(ctx.base, [np.array([[cx, cy], [cx - ctx.sx(70), cy + ctx.sx(130)], [cx + ctx.sx(70), cy + ctx.sx(130)]], dtype=np.int32)], th["muted"], cv2.LINE_AA)
        p1, p2 = (int(cx - math.cos(tilt) * L), int(cy - math.sin(tilt) * L)), (int(cx + math.cos(tilt) * L), int(cy + math.sin(tilt) * L))
        cv2.line(ctx.base, p1, p2, th["text"], ctx.sf(16), cv2.LINE_AA)
        coin(ctx, p1[0] / ctx.S, p1[1] / ctx.S - 55, 38, "%", th["cyan"]); tag(ctx, "WIN RATE", p1[0] / ctx.S, p1[1] / ctx.S - 135, th["cyan"], 28)
        box_v(ctx, p2[0] / ctx.S - 95, p2[1] / ctx.S - 150, p2[0] / ctx.S + 95, p2[1] / ctx.S - 12, th["gold"], 0.95, 14)
        txt(ctx, "PAYOFF", p2[0] / ctx.S, p2[1] / ctx.S - 80, (20, 16, 10), 36, shadow=False)

    elif sid == 51:
        txt(ctx, "RISK $100 -> MAKE $300", 960, 130, size=52)
        panel(ctx, 160, 240, 890, 900, th["muted"]); txt(ctx, "1 : 1", 525, 345, th["muted"], 68)
        coin(ctx, 525, 530, 48, "-$100", th["red"]); coin(ctx, 525, 685, 48, "+$100", th["cyan"]); tag(ctx, "TREADMILL", 525, 825, th["muted"], 32)
        panel(ctx, 1030, 240, 1760, 900, th["gold"]); txt(ctx, "1 : 3", 1395, 345, th["gold"], 74); coin(ctx, 1395, 515, 44, "-$100", th["red"])
        for k in range(3):
            pc = clamp(p * 2.2 - k * 0.25)
            if pc > 0.05: coin(ctx, 1255 + k * 140, 685, 48 * ease_out_back(pc), "+$100", th["green"])
        tag(ctx, "3X PAYOFF", 1395, 825, th["gold"], 34)

    elif sid == 52:
        txt(ctx, "LOSE 60% OF THE TIME...", 960, 130, size=52)
        panel(ctx, 140, 230, 1780, 910, th["purple"])
        for i, v in enumerate([-1, -1, 3, -1, 3, -1, -1, 3, -1, 3]):
            sc = ease_out_back(clamp(p * 1.4 - i * 0.08))
            if sc > 0.05: coin(ctx, 420 + (i % 5) * 270, 410 + (i // 5) * 230, 68 * sc, "+3R" if v > 0 else "-1R", th["green"] if v > 0 else th["red"])
        tag(ctx, "ONLY 4 WINS OUT OF 10 (40%)", 960, 835, th["purple"], 36)

    elif sid == 53:
        txt(ctx, "...AND STILL FINISH AT +6R", 960, 130, size=56)
        panel(ctx, 140, 230, 1780, 910, th["green"])
        cum = [0]
        for v in [-1, -1, 3, -1, 3, -1, -1, 3, -1, 3]: cum.append(cum[-1] + v)
        pts = [(280 + i * 136, 730 - cum[i] * 55) for i in range(len(cum))]
        nv = max(2, min(len(pts), int(2 + p * (len(pts) - 1))))
        dash_v(ctx, 240, 730, 1680, 730, th["muted"], 2.5); curve_v(ctx, pts[:nv], th["green"], 10)
        for px, py in pts[:nv]: circ_v(ctx, px, py, 11, th["gold"])
        tag(ctx, f"NET SCORE: {cum[nv - 1]:+d}R", 1420, 330, th["gold"], 42)

    elif sid == 54:
        txt(ctx, "SURVIVAL RULE: POSITION SIZING", 960, 130, size=50)
        panel(ctx, 150, 240, 890, 900, th["red"]); bot(ctx, 520, 470, 1.7, "cool", t, th["red"]); txt(ctx, "YOLO: 25% / TRADE", 520, 700, th["red"], 40); tag(ctx, "HP: 100%", 520, 810, th["red"], 32)
        panel(ctx, 1030, 240, 1770, 900, th["green"]); bot(ctx, 1400, 470, 1.7, "sniper", t, th["green"]); txt(ctx, "PRO: 1% / TRADE", 1400, 700, th["green"], 40); tag(ctx, "HP: 100%", 1400, 810, th["green"], 32)

    elif sid == 55:
        txt(ctx, "AFTER A 5-LOSS STREAK", 960, 130, size=54)
        losses = int(clamp(p * 5.4, 0, 5)); hp_y, hp_p = int(round(100 * (0.75 ** losses))), int(round(100 * (0.99 ** losses)))
        for fb in range(5):
            if p > fb * 0.16:
                fp = clamp((p - fb * 0.16) * 4.5)
                if fp < 0.95: circ_v(ctx, lerp(960, 520, ease_out_cubic(fp)), lerp(240, 500, fp), 16, th["red"], glow=True)
        panel(ctx, 150, 240, 890, 900, th["red"]); bot(ctx, 520, 460, 1.6, "rekt" if losses >= 3 else "panic", t, th["red"])
        box_v(ctx, 240, 660, 800, 720, (30, 10, 20), 0.9, 12, th["red"], 2); box_v(ctx, 244, 664, 244 + 552 * hp_y / 100.0, 716, th["red"], 0.95, 10)
        tag(ctx, f"YOLO HP: {hp_y}%", 520, 810, th["red"], 36)
        panel(ctx, 1030, 240, 1770, 900, th["green"]); bot(ctx, 1400, 460, 1.6, "sniper", t, th["green"])
        box_v(ctx, 1120, 660, 1680, 720, (10, 30, 20), 0.9, 12, th["green"], 2); box_v(ctx, 1124, 664, 1124 + 552 * hp_p / 100.0, 716, th["green"], 0.95, 10)
        tag(ctx, f"PRO HP: {hp_p}%", 1400, 810, th["green"], 36)

    elif sid == 56:
        txt(ctx, "THE RECOVERY MATH TRAP", 960, 130, size=52)
        panel(ctx, 140, 230, 1780, 910, th["gold"])
        for i, (lbl, frac, need, col) in enumerate([("-10% LOSS", 0.11, "+11%", th["green"]), ("-25% LOSS", 0.33, "+33%", th["cyan"]),
                                                    ("-50% LOSS", 0.65, "+100%", th["gold"]), ("-80% LOSS", 0.96, "+400%!!", th["red"])]):
            y1 = 300 + i * 145; wb = lerp(40, 800 * frac, ease_out_cubic(clamp(p * 1.4 - i * 0.12)))
            txt(ctx, lbl, 230, y1 + 42, th["text"], 34, anchor="lm"); box_v(ctx, 500, y1 + 10, 500 + wb, y1 + 74, col, 0.9, 12); txt(ctx, f"NEEDS {need}", 525 + wb, y1 + 42, col, 32, anchor="lm")

    elif sid == 57:
        txt(ctx, "50 SIMULATIONS: SAME STRATEGY, DIFFERENT RISK", 960, 130, size=44)
        panel(ctx, 130, 220, 1790, 920, th["cyan"])
        rng = np.random.default_rng(2026); steps = 45; nv = max(2, min(steps, int(2 + clamp(p * 1.15) * (steps - 1))))
        dash_v(ctx, 200, 620, 1720, 620, th["muted"], 2)
        for _ in range(20):
            er, ep = [1.0], [1.0]
            for _ in range(steps - 1):
                w = rng.random() < 0.42
                er.append(max(0.03, er[-1] * (1.32 if w else 0.76))); ep.append(ep[-1] * (1.024 if w else 0.99))
            cv2.polylines(ctx.base, [np.array([[ctx.sx(200 + k * 34), ctx.sx(clamp(620 - math.log2(max(0.04, er[k])) * 90, 260, 875))] for k in range(nv)], dtype=np.int32)], False, (200, 45, 92), ctx.sf(2), cv2.LINE_AA)
            cv2.polylines(ctx.base, [np.array([[ctx.sx(200 + k * 34), ctx.sx(clamp(620 - math.log2(max(0.04, ep[k])) * 310, 260, 875))] for k in range(nv)], dtype=np.int32)], False, th["green"], ctx.sf(3), cv2.LINE_AA)
        tag(ctx, "1% RISK = STEADY CLIMB", 440, 290, th["green"], 30); tag(ctx, "22% RISK = VOLATILITY CRASH", 440, 845, th["red"], 30)

    elif sid == 58:
        txt(ctx, "THE REAL ACCOUNT KILLER: TILT", 960, 130, size=52)
        panel(ctx, 180, 230, 1740, 910, th["red"]); bot(ctx, 580, 520, 2.1, "tilt", t * 2.2, th["red"])
        if p > 0.55:
            shake = (math.sin(t * 60) * 12, math.cos(t * 50) * 10)
            particles(ctx, 1320, 540, (p - 0.55) / 0.45, th["red"], 58, 34, 250)
            txt(ctx, "$0.00", 1320, 520, th["red"], 110); tag(ctx, "REVENGE 2X -> BLOWN", 1320, 720, th["red"], 34)
        else: tag(ctx, "MASHING 2X SIZE!", 1320, 540, th["red"], 40)

    elif sid == 59:
        txt(ctx, "INSTALL A DAILY CIRCUIT BREAKER", 960, 130, size=50)
        panel(ctx, 320, 240, 1600, 900, th["cyan"])
        g = lerp(340, 8, ease_out_cubic(p * 1.3))
        box_v(ctx, 380, 310, 960 - g, 780, (40, 56, 92), 0.92, 14, th["cyan"], 3)
        box_v(ctx, 960 + g, 310, 1540, 780, (40, 56, 92), 0.92, 14, th["cyan"], 3)
        shield(ctx, 960, 540, 95, th["gold"]); tag(ctx, "MAX DAILY LOSS: -2R LOCK", 960, 825, th["gold"], 36)

    elif sid == 60:
        txt(ctx, "SMALL EDGE + DISCIPLINE = SNOWBALL", 960, 130, size=48)
        panel(ctx, 140, 220, 1780, 920, th["green"])
        curve_v(ctx, [(260, 790), (620, 740), (960, 650), (1300, 490), (1640, 280)], th["green"], 8)
        bx, by, r = lerp(300, 1520, ease_in_out_cubic(p)), lerp(740, 340, ease_in_out_cubic(p) ** 1.5), lerp(28, 125, ease_in_out_cubic(p))
        circ_v(ctx, bx, by, r, th["cyan"], glow=True); circ_v(ctx, bx, by, r, th["text"], fill=4)
        tag(ctx, "COMPOUNDING", 960, 845, th["green"], 38)

    # ---- ACT 6: BOSS RUN FINALE (61..71) ----
    elif sid == 61:
        txt(ctx, "FINAL BOSS RUN: PUT IT ALL TOGETHER", 960, 130, size=48)
        chart_bg(ctx, 130, 220, 1280, 920, th["cyan"])
        panel(ctx, 1330, 220, 1800, 550, th["gold"]); txt(ctx, "ACCOUNT HP", 1565, 310, th["muted"], 30); txt(ctx, "100%", 1565, 420, th["green"], 74)
        panel(ctx, 1330, 590, 1800, 920, th["purple"]); txt(ctx, "RISK PER TRADE", 1565, 690, th["muted"], 28); txt(ctx, "1.0%", 1565, 795, th["cyan"], 74)
        tag(ctx, "HUD ARMED", 705, 570, th["cyan"], 48, p * 2.2)

    elif sid == 62:
        txt(ctx, "STEP 1: SCAN BOTH POOLS", 960, 130, size=52)
        chart_bg(ctx, 130, 220, 1790, 920, th["cyan"]); chart_series(ctx, PB_C[:2], 320, 145, 58)
        dash_v(ctx, 230, 290, 1660, 290, th["gold"], 3.5); dash_v(ctx, 230, 765, 1660, 765, th["red"], 3.5)
        tag(ctx, "TOP TARGET $$$", 1440, 255, th["gold"], 28); tag(ctx, "BOTTOM BAIT $$$", 1440, 815, th["red"], 28)

    elif sid == 63:
        txt(ctx, "RETAIL STOPS CHARGE THE BOTTOM POOL", 960, 130, size=48)
        chart_bg(ctx, 130, 220, 1790, 920, th["gold"]); chart_series(ctx, PB_C[:2], 320, 145, 58)
        chest(ctx, 350, 770, 1550, 895, clamp(0.3 + p * 0.7), t, "", th["gold"]); tag(ctx, "BAIT READY", 960, 700, th["gold"], 34)

    elif sid == 64:
        txt(ctx, "THE SWEEP STRIKES. WAIT FOR CLOSE.", 960, 130, size=50)
        chart_bg(ctx, 130, 220, 1790, 920, th["red"]); chart_series(ctx, PB_C[:3], 320, 145, 58, 2.0 + p * 0.9)
        crosshair(ctx, 610, 865, 55, th["gold"], t * 3); tag(ctx, "WAIT... NO IMPULSE", 1310, 500, th["gold"], 38)

    elif sid == 65:
        txt(ctx, "STRUCTURE SHATTERED -> GREEN LIGHT!", 960, 130, size=50)
        chart_bg(ctx, 130, 220, 1790, 920, th["green"]); dash_v(ctx, 230, 455, 1660, 455, th["green"], 4)
        chart_series(ctx, PB_C[:6], 320, 145, 58, 4.0 + p * 2.0); tag(ctx, "BOS CONFIRMED", 1350, 385, th["green"], 36)

    elif sid == 66:
        txt(ctx, "SNIPER FILL AT FVG // 1% RISK", 960, 130, size=50)
        chart_bg(ctx, 130, 220, 1790, 920, th["cyan"]); box_v(ctx, 740, 540, 1650, 615, th["cyan"], 0.25, 8, th["cyan"], 2)
        chart_series(ctx, PB_C[:8], 320, 145, 58, 6.0 + p * 2.0); shield(ctx, 610, 870, 44, th["green"])
        dash_v(ctx, 230, 290, 1660, 290, th["gold"], 3.5); tag(ctx, "TARGET: +4.0R", 1440, 255, th["gold"], 30)

    elif sid == 67:
        txt(ctx, "TRAIL SHIELD TO BREAKEVEN", 960, 130, size=52)
        chart_bg(ctx, 130, 220, 1790, 920, th["green"]); chart_series(ctx, PB_C[:9], 320, 145, 58, 8.0 + p)
        sy = lerp(870, 575, ease_out_cubic(p)); shield(ctx, 1335, sy, 48, th["cyan"]); tag(ctx, "RISK FREE TRADE", 1335, sy + 75, th["cyan"], 30)

    elif sid == 68:
        txt(ctx, "POOL SWEPT! +4.0R VICTORY!", 960, 130, size=58)
        chart_bg(ctx, 130, 220, 1790, 920, th["gold"]); chart_series(ctx, PB_C, 320, 145, 58)
        particles(ctx, 1625, 290, p, th["gold"], 68, 42, 320); speed_lines(ctx, 1625, 290, 0.45 * (1 - p * 0.5), th["gold"], 68)
        tag(ctx, "+4.0R BANKED!", 540, 335, th["gold"], 48, p * 2.5)

    elif sid == 69:
        txt(ctx, "THE 3 GOLDEN RULES", 960, 150, size=60)
        for i, (rtxt, col) in enumerate([("1. FIND THE LIQUIDITY POOL", th["gold"]), ("2. WAIT FOR SWEEP + SHIFT", th["green"]), ("3. RISK 1% FOR 3R+", th["cyan"])]):
            pop = ease_out_back(clamp((p * 1.9) - i * 0.28))
            if pop > 0.05: panel(ctx, 290, 275 + i * 205, 1630, 425 + i * 205, col, bw=4); tag(ctx, rtxt, 960, 350 + i * 205, col, 40, pop)

    elif sid == 70:
        txt(ctx, "STOP PLAYING CHECKERS. PLAY CHESS.", 960, 130, size=52)
        panel(ctx, 220, 220, 1700, 920, th["purple"])
        for r in range(4):
            for c_i in range(4):
                iso_box(ctx, 920 + (c_i - r) * 82.27, 650 + (c_i + r - 3) * 42.75, 85, 85, 18, (46, 56, 92) if (r + c_i) % 2 == 0 else (20, 26, 48))
        cp = clamp((p - 0.55) / 0.45); chx, chy = ctx.sx(lerp(1080, 1480, ease_out_cubic(cp))), ctx.sx(lerp(560, 740, cp * cp) - math.sin(cp * math.pi) * 90)
        cv2.ellipse(ctx.base, (chx, chy), (ctx.sf(42), ctx.sf(22)), 0, 0, 360, th["red"], -1, cv2.LINE_AA)
        cv2.ellipse(ctx.base, (chx, chy - ctx.sf(8)), (ctx.sf(42), ctx.sf(22)), 0, 0, 360, (255, 110, 145), ctx.sf(2.5), cv2.LINE_AA)
        lp = clamp(p * 1.45); kx, ky = ctx.sx(lerp(720, 1080, ease_in_out_cubic(lp))), ctx.sx(575 - math.sin(lp * math.pi) * 190); sk = ctx.S
        kn = np.array([[kx - int(45 * sk), ky], [kx + int(45 * sk), ky], [kx + int(32 * sk), ky - int(32 * sk)], [kx + int(22 * sk), ky - int(95 * sk)],
                       [kx + int(52 * sk), ky - int(112 * sk)], [kx + int(60 * sk), ky - int(142 * sk)], [kx + int(26 * sk), ky - int(185 * sk)],
                       [kx + int(10 * sk), ky - int(218 * sk)], [kx - int(18 * sk), ky - int(188 * sk)], [kx - int(42 * sk), ky - int(120 * sk)], [kx - int(34 * sk), ky - int(32 * sk)]], dtype=np.int32)
        cv2.fillPoly(ctx.base, [kn], th["gold"], cv2.LINE_AA); cv2.polylines(ctx.base, [kn], True, (255, 245, 200), ctx.sf(3), cv2.LINE_AA)
        cv2.polylines(ctx.glow, [kn], True, th["gold"], ctx.sf(5), cv2.LINE_AA); cv2.circle(ctx.base, (kx + int(20 * sk), ky - int(152 * sk)), ctx.sf(7), (20, 20, 28), -1, cv2.LINE_AA)
        tag(ctx, "CHESS KNIGHT", 500, 780, th["gold"], 32)
        if p > 0.65: particles(ctx, 1080, 575, (p - 0.65) / 0.35, th["gold"], 70, 28, 200)

    elif sid == 71:
        for ri in range(4):
            a = 1.0 - ((p * 1.5 + ri * 0.25) % 1.0)
            circ_v(ctx, 960, 520, ((p * 1.5 + ri * 0.25) % 1.0) * 580, tuple(int(c * a) for c in th["cyan"]), 2.5, glow=True)
        txt(ctx, "SEE THE FUEL. TRADE THE TRAP.", 960, 465, th["text"], 68); tag(ctx, "SAVE THIS PLAYBOOK", 960, 615, th["gold"], 38, p * 2.5)

    return compose_frame(ctx, sid, len(SCENES), act_label, shake=shake, glitch=glitch, t_global=t)


# ==============================================================================
# 5. PROCEDURAL STEREO SYNTH & FOLEY SFX (NUMPY VECTORIZED)
# ==============================================================================
def synthesize_soundtrack(wav_path, scenes):
    sr = 44100; total_dur = sum(s[1] for s in scenes); n_tot = int(round(total_dur * sr))
    t = np.arange(n_tot, dtype=np.float32) / sr; bpm = 120.0; bt = 60.0 / bpm
    bp = (t % bt) / bt; s16 = (t % (bt / 4.0)) / (bt / 4.0)
    bi = np.floor(t / bt).astype(np.int32); bar = bi // 4

    kick = np.sin(2.0 * np.pi * np.cumsum(44.0 + 115.0 * np.exp(-bp * 32.0)) / sr) * np.exp(-bp * 14.0) * 0.42
    rng = np.random.default_rng(42)
    snare = rng.uniform(-1.0, 1.0, n_tot).astype(np.float32) * np.where((bi % 2) == 1, np.exp(-bp * 22.0), 0.0) * 0.14
    hat = rng.uniform(-1.0, 1.0, n_tot).astype(np.float32) * np.exp(-s16 * 40.0) * 0.055

    chords = [(110.0, 220.0, 261.63, 329.63), (87.31, 174.61, 220.0, 261.63), (130.81, 261.63, 329.63, 392.0), (98.0, 196.0, 246.94, 293.66)]
    cs = bar % 4
    fb, fp1, fp2, fp3 = [np.choose(cs, [c[i] for c in chords]).astype(np.float32) for i in range(4)]
    sc = 1.0 - 0.65 * np.exp(-bp * 8.0)
    bass = np.tanh(np.sin(2.0 * np.pi * np.cumsum(fb) / sr) * 1.9) * sc * 0.22
    pad_l = (np.sin(2 * np.pi * fp1 * t) + 0.7 * np.sin(2 * np.pi * fp2 * t + 0.3) + 0.5 * np.sin(2 * np.pi * fp3 * t * 1.003)) * 0.055 * sc
    pad_r = (np.sin(2 * np.pi * fp1 * t * 1.002) + 0.7 * np.sin(2 * np.pi * fp2 * t * 0.998) + 0.5 * np.sin(2 * np.pi * fp3 * t)) * 0.055 * sc
    ai = (np.floor(t / (bt / 2.0)).astype(np.int32)) % 3
    fa = np.where(ai == 0, fp1 * 2.0, np.where(ai == 1, fp2 * 2.0, fp3 * 2.0))
    arp = np.sin(2.0 * np.pi * np.cumsum(fa) / sr) * np.exp(-((t % (bt / 2.0)) / (bt / 2.0)) * 9.0) * 0.065

    left = kick + snare + hat + bass + pad_l + arp * 0.85
    right = kick + snare + hat + bass + pad_r + arp * 1.15

    cur = 0.0
    for _, dur, _, _, sfx in scenes:
        i0 = int(cur * sr)
        if sfx == "impact":
            sl = min(int(0.42 * sr), n_tot - i0); st = np.arange(sl, dtype=np.float32) / sr
            w = np.sin(2 * np.pi * (145.0 * np.exp(-st * 9.0)) * st) * np.exp(-st * 7.0) * 0.50
            left[i0:i0 + sl] += w; right[i0:i0 + sl] += w
        elif sfx == "whoosh":
            sl = min(int(0.32 * sr), n_tot - i0); st = np.arange(sl, dtype=np.float32) / sr
            w = rng.uniform(-1, 1, sl).astype(np.float32) * np.sin(np.pi * st / (sl / sr)) * 0.14
            left[i0:i0 + sl] += w; right[i0:i0 + sl] += w * 0.9
        elif sfx == "coin":
            sl = min(int(0.30 * sr), n_tot - i0); st = np.arange(sl, dtype=np.float32) / sr
            w = np.sin(2 * np.pi * np.where(st < 0.08, 987.77, 1318.51) * st) * np.exp(-st * 12.0) * 0.22
            left[i0:i0 + sl] += w * 0.9; right[i0:i0 + sl] += w
        elif sfx == "laser":
            sl = min(int(0.26 * sr), n_tot - i0); st = np.arange(sl, dtype=np.float32) / sr
            w = np.sin(2 * np.pi * np.cumsum(1350.0 * np.exp(-st * 8.0) + 220.0) / sr) * np.exp(-st * 11.0) * 0.20
            left[i0:i0 + sl] += w; right[i0:i0 + sl] += w
        elif sfx == "glitch":
            sl = min(int(0.24 * sr), n_tot - i0); st = np.arange(sl, dtype=np.float32) / sr
            w = np.sign(np.sin(2 * np.pi * 240.0 * st)) * rng.uniform(0, 1, sl).astype(np.float32) * np.exp(-st * 10.0) * 0.16
            left[i0:i0 + sl] += w; right[i0:i0 + sl] -= w
        elif sfx == "victory":
            sl = min(int(0.65 * sr), n_tot - i0); st = np.arange(sl, dtype=np.float32) / sr
            w = ((np.sin(2 * np.pi * 523.25 * st) + np.sin(2 * np.pi * 659.25 * st) + np.sin(2 * np.pi * 783.99 * st)) / 3.0) * np.exp(-st * 4.5) * 0.30
            left[i0:i0 + sl] += w; right[i0:i0 + sl] += w
        cur += dur

    fi, fo = min(n_tot, sr), min(n_tot, 2 * sr)
    left[:fi] *= np.linspace(0, 1, fi, dtype=np.float32); right[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)
    left[-fo:] *= np.linspace(1, 0, fo, dtype=np.float32); right[-fo:] *= np.linspace(1, 0, fo, dtype=np.float32)
    pcm = (np.clip(np.stack([np.tanh(left), np.tanh(right)], axis=1), -0.98, 0.98) * 32767.0).astype(np.int16)
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(pcm.tobytes())
    return total_dur


# ==============================================================================
# 6. STORYBOARD & VIDEO PIPELINE
# ==============================================================================
def render_storyboard(out_dir, W=1280, H=720):
    os.makedirs(out_dir, exist_ok=True); bgs = bake_backgrounds(W, H)
    tw, th_px = 426, 240; thumbs = []
    for sid, _, act, theme, _ in SCENES:
        thumbs.append(cv2.resize(render_scene(sid, 0.78, sid * 1.7, bgs, W, H, act, theme), (tw, th_px), interpolation=cv2.INTER_AREA))
    saved = []
    for s_idx in range(6):
        group = thumbs[s_idx * 12:(s_idx + 1) * 12]
        if not group: continue
        grid = np.zeros((3 * th_px, 4 * tw, 3), dtype=np.uint8)
        for idx, im in enumerate(group):
            r, c = idx // 4, idx % 4
            grid[r * th_px:(r + 1) * th_px, c * tw:(c + 1) * tw] = im
        path = os.path.join(out_dir, f"all_scenes_sheet_{s_idx + 1}.png")
        Image.fromarray(grid).save(path); saved.append(path)
    return saved


def render_video(out_mp4, res="720p", fps=30, preview=False, no_audio=False):
    W, H = (1920, 1080) if res == "1080p" else (1280, 720)
    scenes_run = [(sid, 0.8, act, th, sfx) for (sid, _, act, th, sfx) in SCENES[:18]] if preview else SCENES
    total_dur = sum(s[1] for s in scenes_run); total_frames = int(round(total_dur * fps))
    print(f"[1/3] Pre-baking 5 textured worlds at {W}x{H}...")
    bgs = bake_backgrounds(W, H)

    wav_path = os.path.splitext(out_mp4)[0] + "_audio.wav"; has_audio = not no_audio
    if has_audio:
        print(f"[2/3] Synthesizing {total_dur:.1f}s stereo synth soundtrack + {len(scenes_run)} synced SFX cues...")
        synthesize_soundtrack(wav_path, scenes_run)

    ff = shutil.which("ffmpeg"); proc = writer = None
    if ff:
        cmd = [ff, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-"]
        if has_audio: cmd += ["-i", wav_path, "-c:a", "aac", "-b:a", "192k"]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium", "-shortest", out_mp4]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        print(f"[3/3] Streaming {total_frames} frames @ {fps} FPS into FFmpeg -> {out_mp4}")
    else:
        print("[!] ffmpeg not found on PATH; falling back to OpenCV mp4v writer (audio kept in .wav).")
        writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    t0 = time.time(); frame_idx = 0; t_cur = 0.0
    for sid, dur, act, theme, _ in scenes_run:
        n_sc = max(1, int(round(dur * fps)))
        for fi in range(n_sc):
            rgb = render_scene(sid, fi / float(max(1, n_sc - 1)), t_cur + fi / float(fps), bgs, W, H, act, theme)
            if fi < 2 and sid > 1: rgb = (rgb.astype(np.float32) * (0.4 + 0.3 * fi)).astype(np.uint8)
            if ff: proc.stdin.write(rgb.tobytes())
            else: writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            frame_idx += 1
            if frame_idx % (fps * 5) == 0 or frame_idx == total_frames:
                el = max(0.01, time.time() - t0)
                print(f"   Frame {frame_idx}/{total_frames} ({100.0 * frame_idx / total_frames:5.1f}%) | {frame_idx / el:5.1f} fps | ETA {(total_frames - frame_idx) / (frame_idx / el):5.1f}s")
        t_cur += dur

    if ff:
        proc.stdin.close(); err = proc.stderr.read().decode("utf-8", errors="ignore")
        if proc.wait() != 0: raise RuntimeError(f"FFmpeg failed:\n{err}")
        if has_audio and os.path.exists(wav_path): os.remove(wav_path)
    else: writer.release()
    print(f"DONE! Rendered {out_mp4} in {time.time() - t0:.1f}s.")


def main():
    p = argparse.ArgumentParser(description="Market Chess: 4m30s Animated Trading Film Generator")
    p.add_argument("--out", default="market_chess_liquidity.mp4", help="Output MP4 path")
    p.add_argument("--res", choices=["720p", "1080p"], default="720p", help="Resolution")
    p.add_argument("--fps", type=int, default=30, help="Frames per second")
    p.add_argument("--storyboard", action="store_true", help="Render storyboard sheets for all 71 scenes")
    p.add_argument("--preview", action="store_true", help="Fast 14s highlight MP4 test")
    p.add_argument("--no-audio", action="store_true", help="Silent MP4")
    args = p.parse_args()
    if args.storyboard: print("Saved storyboards:", render_storyboard("storyboards_all"))
    else: render_video(args.out, res=args.res, fps=args.fps, preview=args.preview, no_audio=args.no_audio)


if __name__ == "__main__":
    main()
