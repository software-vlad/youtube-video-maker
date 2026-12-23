#!/usr/bin/env python3
"""
================================================================================
VIRAL ECONOMICS DOCUMENTARY VIDEO GENERATOR (2:30 / 150s Full Production)
Title: "Why Falling Gas Prices Terrify Economists (2008, 1933 & 2014)"
================================================================================
Features:
  - Auto-fetching Google Fonts (Montserrat, Space Grotesk, JetBrains Mono,
    Playfair Display) with instant offline-safe local TrueType fallback.
  - 2x supersampled cartoon stick-figure bobblehead cast:
      * Sir Ledger (bowler hat w/ gold ribbon, monocle, crimson tie, spring head)
      * John Maynard Keynes (tweed flat cap & waistcoat)
      * Irving Fisher (round gold spectacles & emerald bow tie)
  - 6 bright, textured editorial/motion-graphics scenes + live Polaroid zoom-out
    transition + kinetic multi-color YouTube captions.
  - Built-in procedural 44.1 kHz stereo documentary soundtrack + synced SFX
    muxed via FFmpeg (H.264 + AAC MP4).

Usage:
  python3 viral_economics_video.py --keyframes
  python3 viral_economics_video.py --clip 14 22 --res 720p --out zoom_test.mp4
  python3 viral_economics_video.py --out gas_crash_doc.mp4 --res 1080p --fps 30
================================================================================
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
import math
import time
import wave
import shutil
import argparse
import urllib.request
import subprocess
from multiprocessing import Pool, cpu_count

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ==============================================================================
# 1. CONFIGURATION & GOOGLE FONTS MANAGER
# ==============================================================================
TOTAL_DURATION = 150.0  # 2 minutes 30 seconds

GOOGLE_FONT_URLS = {
    "display": (
        "Montserrat-ExtraBold.ttf",
        "https://github.com/google/fonts/raw/main/ofl/montserrat/static/Montserrat-ExtraBold.ttf",
    ),
    "condensed": (
        "SpaceGrotesk-Bold.ttf",
        "https://github.com/google/fonts/raw/main/ofl/spacegrotesk/static/SpaceGrotesk-Bold.ttf",
    ),
    "serif": (
        "PlayfairDisplay-Black.ttf",
        "https://github.com/google/fonts/raw/main/ofl/playfairdisplay/static/PlayfairDisplay-Black.ttf",
    ),
    "mono": (
        "JetBrainsMono-Bold.ttf",
        "https://github.com/google/fonts/raw/main/ofl/jetbrainsmono/static/JetBrainsMono-Bold.ttf",
    ),
}

FALLBACK_FONTS = {
    "display": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/opentype/tlwg/Loma-Bold.otf",
        "/System/Library/Fonts/Helvetica.ttc",
        "C:/Windows/Fonts/arialbd.ttf",
    ],
    "condensed": [
        "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "C:/Windows/Fonts/arialbd.ttf",
    ],
    "serif": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        "/System/Library/Fonts/Times.ttc",
        "C:/Windows/Fonts/georgiab.ttf",
    ],
    "mono": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "/System/Library/Fonts/Courier.ttc",
        "C:/Windows/Fonts/consolab.ttf",
    ],
}


class FontManager:
    def __init__(self, cache_dir="./fonts_cache", download=True):
        self.cache_dir = cache_dir
        self.paths = {}
        self._cache = {}
        os.makedirs(cache_dir, exist_ok=True)
        network_ok = download
        for key, (fname, url) in GOOGLE_FONT_URLS.items():
            fpath = os.path.join(cache_dir, fname)
            if network_ok and not os.path.exists(fpath):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=2.0) as resp:
                        data = resp.read()
                    if len(data) > 10000:
                        with open(fpath, "wb") as f:
                            f.write(data)
                except Exception:
                    # Immediately disable further remote fetches if offline
                    network_ok = False
            if os.path.exists(fpath) and os.path.getsize(fpath) > 10000:
                self.paths[key] = fpath
            else:
                for fb in FALLBACK_FONTS[key]:
                    if os.path.exists(fb):
                        self.paths[key] = fb
                        break
                if key not in self.paths:
                    self.paths[key] = None

    def get(self, key, size):
        size = max(8, int(round(size)))
        ck = (key, size)
        if ck not in self._cache:
            p = self.paths.get(key)
            if p:
                self._cache[ck] = ImageFont.truetype(p, size)
            else:
                self._cache[ck] = ImageFont.load_default()
        return self._cache[ck]


# ==============================================================================
# 2. EASING, MATH & VECTOR / LIGHTING HELPERS
# ==============================================================================
def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, float(x)))


def ease_out_cubic(t):
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t):
    t = clamp(t)
    return 4 * t * t * t if t < 0.5 else 1.0 - ((-2 * t + 2) ** 3) / 2.0


def ease_out_back(t, s=1.55):
    t = clamp(t) - 1.0
    return t * t * ((s + 1) * t + s) + 1.0


def spring_bobble(t, freq=8.5, decay=2.2):
    if t < 0:
        return 0.0
    return math.sin(t * freq) * math.exp(-t * decay)


def alpha_layer(base):
    return Image.new("RGBA", base.size, (0, 0, 0, 0))


def text_w(draw, text, font):
    bb = draw.textbbox((0, 0), text, font=font)
    return bb[2] - bb[0]


def draw_centered_text(draw, cx, y, text, font, fill, shadow_col=None, shadow_off=(2, 3)):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    tx = cx - tw / 2.0 - bbox[0]
    ty = y - bbox[1]
    if shadow_col:
        draw.text((tx + shadow_off[0], ty + shadow_off[1]), text, font=font, fill=shadow_col)
    draw.text((tx, ty), text, font=font, fill=fill)
    return tw


def fit_text_centered(draw, fm, cx, cy, text, role, max_size, max_w, fill, shadow_col=None, shadow_off=(2, 3)):
    lines = text.split("\n")
    size = max(8, int(round(max_size)))
    f = fm.get(role, size)
    bboxes = [draw.textbbox((0, 0), ln, font=f) for ln in lines]
    max_lw = max((b[2] - b[0]) for b in bboxes)
    while size > 8 and max_lw > max_w:
        size -= 1
        f = fm.get(role, size)
        bboxes = [draw.textbbox((0, 0), ln, font=f) for ln in lines]
        max_lw = max((b[2] - b[0]) for b in bboxes)

    line_h = int(size * 1.18)
    tot_h = line_h * len(lines)
    start_y = cy - tot_h / 2.0
    for idx, (ln, b) in enumerate(zip(lines, bboxes)):
        tw, th = b[2] - b[0], b[3] - b[1]
        tx = cx - tw / 2.0 - b[0]
        ty = start_y + idx * line_h + (line_h - th) / 2.0 - b[1]
        if shadow_col:
            draw.text((tx + shadow_off[0], ty + shadow_off[1]), ln, font=f, fill=shadow_col)
        draw.text((tx, ty), ln, font=f, fill=fill)
    return max_lw, tot_h


def draw_shadow_box(base, xy, radius, fill=(15, 23, 42, 65), offset=(7, 9), blur=12):
    ov = alpha_layer(base)
    ImageDraw.Draw(ov).rounded_rectangle(
        [xy[0] + offset[0], xy[1] + offset[1], xy[2] + offset[0], xy[3] + offset[1]],
        radius=max(1, int(radius)),
        fill=fill,
    )
    if blur > 0:
        k = max(3, int(blur * 2) | 1)
        arr = cv2.GaussianBlur(np.array(ov), (k, k), blur * 0.5)
        ov = Image.fromarray(arr, "RGBA")
    return Image.alpha_composite(base, ov)


def add_bloom(base_rgba, glow_rgba, radius=18, intensity=0.82):
    g_arr = np.array(glow_rgba, dtype=np.float32)
    k = max(3, int(radius * 2) | 1)
    blurred = cv2.GaussianBlur(g_arr, (k, k), radius * 0.45)
    b_arr = np.array(base_rgba, dtype=np.float32)
    alpha = (blurred[:, :, 3:4] / 255.0) * intensity
    b_arr[:, :, :3] = np.clip(b_arr[:, :, :3] + blurred[:, :, :3] * alpha, 0, 255)
    return Image.fromarray(b_arr.astype(np.uint8), "RGBA")


def draw_7seg_char(draw, x, y, w, h, ch, on_col, off_col=(20, 27, 42, 255), glow_draw=None):
    SEG_MAP = {
        "0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc",
        "5": "afgcd", "6": "afgcde", "7": "abc", "8": "abcdefg", "9": "abcdfg",
        "-": "g", " ": "",
    }
    if ch == ".":
        r = max(2.0, w * 0.17)
        draw.ellipse([x, y + h - 2.1 * r, x + 2.1 * r, y + h], fill=on_col)
        if glow_draw:
            glow_draw.ellipse([x - 2, y + h - 2.1 * r - 2, x + 2.1 * r + 2, y + h + 2], fill=on_col)
        return
    t = max(2.2, w * 0.22)
    ht = t * 0.5
    segs = {
        "a": [(x + t * 0.7, y), (x + w - t * 0.7, y), (x + w - t * 1.2, y + t), (x + t * 1.2, y + t)],
        "b": [(x + w, y + ht), (x + w, y + h * 0.48), (x + w - t, y + h * 0.44), (x + w - t, y + t * 1.05)],
        "c": [(x + w, y + h * 0.52), (x + w, y + h - ht), (x + w - t, y + h - t * 1.05), (x + w - t, y + h * 0.56)],
        "d": [(x + t * 1.2, y + h - t), (x + w - t * 1.2, y + h - t), (x + w - t * 0.7, y + h), (x + t * 0.7, y + h)],
        "e": [(x, y + h * 0.52), (x + t, y + h * 0.56), (x + t, y + h - t * 1.05), (x, y + h - ht)],
        "f": [(x, y + ht), (x + t, y + t * 1.05), (x + t, y + h * 0.44), (x, y + h * 0.48)],
        "g": [
            (x + t * 0.6, y + h * 0.5), (x + t * 1.2, y + h * 0.5 - ht), (x + w - t * 1.2, y + h * 0.5 - ht),
            (x + w - t * 0.6, y + h * 0.5), (x + w - t * 1.2, y + h * 0.5 + ht), (x + t * 1.2, y + h * 0.5 + ht),
        ],
    }
    active = SEG_MAP.get(ch, "")
    for k, pts in segs.items():
        if k in active:
            draw.polygon(pts, fill=on_col)
            if glow_draw:
                glow_draw.polygon(pts, fill=on_col)
        else:
            draw.polygon(pts, fill=off_col)


def draw_7seg_string(draw, x, y, ch_w, ch_h, gap, text, on_col, glow_draw=None):
    cx = x
    for ch in text:
        if ch == ".":
            draw_7seg_char(draw, cx - gap * 0.35, y, ch_w, ch_h, ".", on_col, glow_draw=glow_draw)
            cx += ch_w * 0.42
        else:
            draw_7seg_char(draw, cx, y, ch_w, ch_h, ch, on_col, glow_draw=glow_draw)
            cx += ch_w + gap


def draw_gear(draw, cx, cy, r_outer, r_inner, teeth, angle, fill, outline, hub_col, S=1.0):
    pts = []
    for i in range(teeth * 2):
        a0 = angle + (i * math.pi / teeth)
        a1 = angle + ((i + 0.5) * math.pi / teeth)
        r = r_outer if i % 2 == 0 else r_inner
        pts.append((cx + r * math.cos(a0), cy + r * math.sin(a0)))
        pts.append((cx + r * math.cos(a1), cy + r * math.sin(a1)))
    draw.polygon(pts, fill=fill, outline=outline)
    hr = r_inner * 0.44
    draw.ellipse([cx - hr, cy - hr, cx + hr, cy + hr], fill=hub_col, outline=outline, width=max(2, int(3 * S)))
    draw.ellipse(
        [cx - hr * 0.42, cy - hr * 0.42, cx + hr * 0.42, cy + hr * 0.42],
        fill=(248, 250, 255, 255), outline=outline, width=max(1, int(2 * S)),
    )


# ==============================================================================
# 3. 2x SUPERSAMPLED CARTOON STICK-FIGURE BOBBLEHEAD CAST
# ==============================================================================
def draw_bobblehead(
    canvas, fm, cx, cy, scale=1.0, bob_angle=0.0, bob_dx=0.0, bob_dy=0.0,
    mood="neutral", look=(0.0, 0.0), wave_phase=0.0, scarf=False,
    variant="ledger", point_dir=None, prop=None, shadow=True, blink=False, hat_tip=0.0
):
    ss = 2
    pw, ph = max(32, int(380 * scale * ss)), max(32, int(460 * scale * ss))
    patch = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    d = ImageDraw.Draw(patch)
    ox, oy = pw // 2, int(ph * 0.62)
    S = scale * ss

    def p(x, y):
        return (ox + x * S, oy + y * S)

    outline = (18, 22, 34, 255)
    head_fill = (255, 251, 242, 255)
    head_shade = (232, 222, 204, 255)
    red_tie = (242, 36, 66, 255)
    gold = (255, 206, 48, 255)
    gold_dark = (204, 144, 18, 255)
    hat_col = (34, 42, 62, 255)
    hat_hi = (105, 120, 155, 255)

    # Legs + glossy cartoon shoes
    lw = max(2, int(7.5 * S))
    step_dx = 5 * math.sin(wave_phase) if mood == "walk" else 0.0
    l_leg = [p(-4, 22), p(-20 + step_dx, 56), p(-24 + step_dx, 88)]
    r_leg = [p(4, 22), p(20 - step_dx, 56), p(24 - step_dx, 88)]
    d.line(l_leg, fill=outline, width=lw, joint="curve")
    d.line(r_leg, fill=outline, width=lw, joint="curve")
    for sx, flip in [(-24 + step_dx, -1), (24 - step_dx, 1)]:
        x0 = ox + (sx - (22 if flip < 0 else 10)) * S
        x1 = ox + (sx + (10 if flip < 0 else 22)) * S
        d.ellipse([x0, oy + 81 * S, x1, oy + 96 * S], fill=hat_col, outline=outline, width=max(1, int(2.6 * S)))
        d.arc([x0 + 4 * S, oy + 84 * S, x1 - 4 * S, oy + 92 * S], 200, 320, fill=(215, 228, 248, 220), width=max(1, int(2 * S)))

    # Torso & Outfit
    d.line([p(0, -32), p(0, 22)], fill=outline, width=max(3, int(8.5 * S)))
    if variant == "fisher":
        d.polygon([p(0, -24), p(-14, -31), p(-14, -17)], fill=(0, 200, 145, 255), outline=outline)
        d.polygon([p(0, -24), p(14, -31), p(14, -17)], fill=(0, 200, 145, 255), outline=outline)
        d.ellipse([ox - 4 * S, oy - 28 * S, ox + 4 * S, oy - 20 * S], fill=gold, outline=outline)
    elif variant == "keynes":
        d.polygon([p(-10, -28), p(10, -28), p(7, 14), p(-7, 14)], fill=(125, 100, 72, 255), outline=outline)
        d.polygon([p(0, -24), p(-12, -30), p(-12, -18)], fill=(45, 105, 210, 255), outline=outline)
        d.polygon([p(0, -24), p(12, -30), p(12, -18)], fill=(45, 105, 210, 255), outline=outline)
    else:
        d.polygon([p(0, -25), p(-6, -18), p(-8, 8), p(0, 18), p(8, 8), p(6, -18)], fill=red_tie, outline=outline)
        d.polygon([p(-5, -27), p(5, -27), p(3, -19), p(-3, -19)], fill=(200, 22, 48, 255), outline=outline)

    if scarf:
        flutter = 7 * math.sin(wave_phase * 2.2)
        d.polygon([p(-10, -26), p(-38, -10 + flutter), p(-30, 2 + flutter), p(-4, -20)],
                  fill=(242, 44, 68, 255), outline=outline)
        d.line([p(-33, -7 + flutter), p(-27, -2 + flutter)], fill=gold, width=max(1, int(3 * S)))
        d.rounded_rectangle([ox - 16 * S, oy - 35 * S, ox + 16 * S, oy - 21 * S],
                            radius=max(1, int(6 * S)), fill=(242, 44, 68, 255), outline=outline, width=max(1, int(2.5 * S)))

    # Expressive Arms & White Cartoon Gloves
    arm_w = max(2, int(6.2 * S))
    if point_dir == "right":
        l_pts = [p(-2, -20), p(-24, -4), p(-18, 16)]
        r_pts = [p(2, -20), p(34, -28), p(64, -38 + 4 * math.sin(wave_phase))]
    elif point_dir == "up_right":
        l_pts = [p(-2, -20), p(-26, -4), p(-22, 16)]
        r_pts = [p(2, -20), p(36, -34), p(66, -48 + 3 * math.sin(wave_phase))]
    elif mood == "shocked":
        l_pts = [p(-2, -20), p(-40, -34), p(-54, -58)]
        r_pts = [p(2, -20), p(40, -34), p(54, -58)]
    elif mood == "cheer":
        l_pts = [p(-2, -20), p(-34, -42), p(-46, -68 + 5 * math.sin(wave_phase))]
        r_pts = [p(2, -20), p(34, -42), p(46, -68 - 5 * math.sin(wave_phase))]
    elif mood == "shiver":
        jit = 2.5 * math.sin(wave_phase * 5.0)
        l_pts = [p(-2, -20), p(-22 + jit, -6), p(-6 + jit, -2)]
        r_pts = [p(2, -20), p(22 - jit, -6), p(6 - jit, -2)]
    else:
        l_pts = [p(-2, -20), p(-24, -2), p(-26, 18)]
        r_pts = [p(2, -20), p(26, -6), p(38, -22 + 5 * math.sin(wave_phase))]

    d.line(l_pts, fill=outline, width=arm_w, joint="curve")
    d.line(r_pts, fill=outline, width=arm_w, joint="curve")
    if point_dir == "up_right":
        hx_pt, hy_pt = r_pts[-1]
        d.line([(hx_pt, hy_pt), (hx_pt + 75 * S, hy_pt - 38 * S)], fill=(185, 120, 48, 255), width=max(2, int(3.8 * S)))
        d.ellipse([hx_pt + 71 * S, hy_pt - 42 * S, hx_pt + 79 * S, hy_pt - 34 * S], fill=(242, 36, 68, 255))
    elif prop == "cash":
        hx_pt, hy_pt = r_pts[-1]
        d.rounded_rectangle([hx_pt - 8 * S, hy_pt - 24 * S, hx_pt + 34 * S, hy_pt - 2 * S],
                            radius=max(1, int(3 * S)), fill=(0, 200, 100, 255), outline=outline, width=max(1, int(2 * S)))
        d.text((hx_pt + 6 * S, hy_pt - 23 * S), "$", font=fm.get("display", int(16 * S)), fill=(255, 255, 255, 255))
    elif prop == "laser":
        hx_pt, hy_pt = r_pts[-1]
        d.line([(hx_pt, hy_pt), (hx_pt + 22 * S, hy_pt - 14 * S)], fill=(50, 58, 75, 255), width=max(2, int(5 * S)))
        d.ellipse([hx_pt + 19 * S, hy_pt - 17 * S, hx_pt + 26 * S, hy_pt - 10 * S], fill=(0, 235, 125, 255))

    for gx, gy in [l_pts[-1], r_pts[-1]]:
        gr = 9.5 * S
        d.ellipse([gx - gr, gy - gr, gx + gr, gy + gr], fill=(255, 255, 255, 255), outline=outline, width=max(1, int(2.5 * S)))

    # Coiled Neck Spring
    ntx, nty = bob_dx, -46 + bob_dy
    d.line([p(0, -32), p(ntx * 0.4 - 4, -36), p(ntx * 0.7 + 4, -41), p(ntx, nty)],
           fill=(130, 145, 175, 255), width=max(1, int(3.2 * S)))

    # Oversized Head Layer
    hs = max(24, int(250 * S))
    head_img = Image.new("RGBA", (hs, hs), (0, 0, 0, 0))
    hd = ImageDraw.Draw(head_img)
    hx, hy = hs // 2, int(hs * 0.59)
    R = 46 * S
    hd.ellipse([hx - R, hy - R, hx + R, hy + R], fill=head_fill, outline=outline, width=max(2, int(3.8 * S)))
    hd.arc([hx - R + 3 * S, hy - R + 3 * S, hx + R - 3 * S, hy + R - 3 * S], 15, 115, fill=head_shade, width=max(2, int(7 * S)))
    hd.ellipse([hx - R, hy - R, hx + R, hy + R], outline=outline, width=max(2, int(3.8 * S)))
    hd.ellipse([hx - 33 * S, hy + 2 * S, hx - 21 * S, hy + 10 * S], fill=(255, 130, 138, 110))
    hd.ellipse([hx + 21 * S, hy + 2 * S, hx + 33 * S, hy + 10 * S], fill=(255, 130, 138, 110))

    eye_y = hy - 7 * S
    eye_r = (11.5 if mood == "shocked" else 9.5) * S
    for side in (-1, 1):
        ex = hx + side * 16.5 * S
        if blink:
            hd.arc([ex - eye_r, eye_y - 4 * S, ex + eye_r, eye_y + 6 * S], 10, 170, fill=outline, width=max(1, int(3 * S)))
        else:
            hd.ellipse([ex - eye_r, eye_y - eye_r, ex + eye_r, eye_y + eye_r],
                       fill=(255, 255, 255, 255), outline=outline, width=max(1, int(2.6 * S)))
            pr = (3.4 if mood == "shocked" else 4.8) * S
            px, py = ex + look[0] * 4.2 * S, eye_y + look[1] * 4.2 * S
            hd.ellipse([px - pr, py - pr, px + pr, py + pr], fill=outline)
            sr = 1.8 * S
            hd.ellipse([px - pr * 0.55 - sr, py - pr * 0.55 - sr, px - pr * 0.55 + sr, py - pr * 0.55 + sr],
                       fill=(255, 255, 255, 255))
        by = eye_y - eye_r - 5 * S
        if mood == "shocked":
            hd.arc([ex - 11 * S, by - 7 * S, ex + 11 * S, by + 5 * S], 195, 345, fill=outline, width=max(1, int(3.2 * S)))
        elif mood == "serious":
            tilt = 5 * S if side == -1 else -5 * S
            hd.line([ex - 10 * S, by - tilt * 0.5, ex + 10 * S, by + tilt * 0.5], fill=outline, width=max(1, int(3.5 * S)))
        else:
            hd.arc([ex - 9 * S, by - 3 * S, ex + 9 * S, by + 5 * S], 190, 350, fill=outline, width=max(1, int(2.8 * S)))

    if variant == "ledger":
        mx, my, mr = hx + 16.5 * S, eye_y, 13.5 * S
        hd.ellipse([mx - mr, my - mr, mx + mr, my + mr], outline=gold, width=max(1, int(3.0 * S)))
        hd.arc([mx + mr - 2 * S, my + 2 * S, mx + mr + 12 * S, my + 34 * S], 70, 175, fill=gold_dark, width=max(1, int(2.0 * S)))
    elif variant == "fisher":
        for side in (-1, 1):
            gx, gy, gr = hx + side * 16.5 * S, eye_y, 13 * S
            hd.ellipse([gx - gr, gy - gr, gx + gr, gy + gr], outline=(210, 175, 70, 255), width=max(1, int(2.8 * S)))
        hd.line([hx - 3.5 * S, eye_y, hx + 3.5 * S, eye_y], fill=(210, 175, 70, 255), width=max(1, int(2.5 * S)))

    m_col = (180, 185, 198, 255) if variant in ("keynes", "fisher") else (42, 34, 32, 255)
    mwig = 1.5 * S * math.sin(wave_phase * 3.0)
    my = hy + 13 * S
    for sgn in (-1, 1):
        hd.polygon([
            (hx, my - 2 * S), (hx + sgn * 14 * S, my - 5 * S), (hx + sgn * 27 * S, my + 2 * S - sgn * mwig),
            (hx + sgn * 29 * S, my - 4 * S - sgn * mwig), (hx + sgn * 23 * S, my + 7 * S - sgn * mwig),
            (hx + sgn * 9 * S, my + 5 * S), (hx, my + 3 * S)
        ], fill=m_col, outline=outline)

    mouth_y = hy + 24 * S
    if mood == "shocked":
        hd.ellipse([hx - 8 * S, mouth_y - 7 * S, hx + 8 * S, mouth_y + 10 * S],
                   fill=(175, 34, 52, 255), outline=outline, width=max(1, int(2.6 * S)))
    elif mood == "cheer":
        hd.chord([hx - 13 * S, mouth_y - 6 * S, hx + 13 * S, mouth_y + 10 * S], 0, 180,
                 fill=(255, 255, 255, 255), outline=outline, width=max(1, int(2.6 * S)))
    elif mood == "shiver":
        pts = [(hx - 12 * S + i * 4 * S, mouth_y + (2.5 if i % 2 == 0 else -2.5) * S) for i in range(7)]
        hd.line(pts, fill=outline, width=max(1, int(2.5 * S)))
    else:
        hd.arc([hx - 10 * S, mouth_y - 5 * S, hx + 10 * S, mouth_y + 6 * S], 10, 170, fill=outline, width=max(1, int(2.6 * S)))

    hat_y = hy - R + 6 * S - hat_tip * S
    if variant == "keynes":
        hd.ellipse([hx - 38 * S, hat_y - 16 * S, hx + 36 * S, hat_y + 6 * S],
                   fill=(115, 92, 62, 255), outline=outline, width=max(1, int(3 * S)))
        hd.chord([hx - 42 * S, hat_y - 3 * S, hx + 10 * S, hat_y + 11 * S], 160, 360,
                 fill=(80, 62, 40, 255), outline=outline, width=max(1, int(2.5 * S)))
    elif variant == "fisher":
        hd.arc([hx - R - 2 * S, hy - 22 * S, hx - R + 16 * S, hy + 4 * S], 100, 260, fill=(195, 200, 210, 255), width=max(2, int(6 * S)))
        hd.arc([hx + R - 16 * S, hy - 22 * S, hx + R + 2 * S, hy + 4 * S], 280, 80, fill=(195, 200, 210, 255), width=max(2, int(6 * S)))
    else:
        dome_w, dome_h = 30 * S, 28 * S
        hd.chord([hx - dome_w, hat_y - dome_h, hx + dome_w, hat_y + 14 * S], 180, 360,
                 fill=hat_col, outline=outline, width=max(1, int(3.2 * S)))
        hd.rectangle([hx - dome_w + 1 * S, hat_y - 7 * S, hx + dome_w - 1 * S, hat_y + 1 * S],
                     fill=gold, outline=outline, width=max(1, int(2 * S)))
        hd.arc([hx - 20 * S, hat_y - 23 * S, hx + 6 * S, hat_y - 5 * S], 195, 285, fill=hat_hi, width=max(1, int(3.5 * S)))
        hd.rounded_rectangle([hx - 40 * S, hat_y - 1 * S, hx + 40 * S, hat_y + 7 * S],
                             radius=max(1, int(4 * S)), fill=hat_col, outline=outline, width=max(1, int(3.2 * S)))

    rot_head = head_img.rotate(bob_angle, resample=Image.BICUBIC, center=(hx, hy + R - 4 * S))
    patch.alpha_composite(rot_head, (int(ox + ntx * S - hx), int(oy + nty * S - (hy + R - 4 * S))))
    final_patch = patch.resize((max(1, pw // ss), max(1, ph // ss)), Image.Resampling.LANCZOS)
    fx, fy = int(cx - final_patch.width // 2), int(cy - int(final_patch.height * 0.62))

    if shadow:
        # Fast feathered contact shadow (zero full-frame blur!)
        sh_ov = alpha_layer(canvas)
        sd = ImageDraw.Draw(sh_ov)
        sw, sh = 54 * scale, 13 * scale
        gy = fy + int(final_patch.height * 0.62) + int(90 * scale)
        sd.ellipse([cx - sw, gy - sh, cx + sw, gy + sh], fill=(20, 35, 65, 36))
        sd.ellipse([cx - sw * 0.72, gy - sh * 0.72, cx + sw * 0.72, gy + sh * 0.72], fill=(20, 35, 65, 58))
        canvas.alpha_composite(sh_ov)
    canvas.alpha_composite(final_patch, (fx, fy))


# ==============================================================================
# 4. KINETIC SUBTITLE TIMELINE (2:30 / 150s STORYTELLING)
# ==============================================================================
CAPTIONS = [
    (0.4,   5.2,  "It is a freezing December evening in 2008...", "December evening", (255, 214, 72)),
    (5.5,  11.0,  "At the pump, gas just plunged from $4.11 to $1.61!", "$1.61!", (0, 245, 136)),
    (11.3, 15.8,  "A massive 61% crash! Surely everyone cheered...", "61% crash!", (255, 72, 98)),
    (16.2, 22.0,  "Zoom out onto the calendar, and panic spreads...", "panic spreads...", (255, 72, 98)),
    (22.3, 29.0,  "July $4.06... October $3.05... November $2.15...", "November $2.15...", (255, 214, 72)),
    (29.3, 35.6,  "Why do falling prices terrify central banks?", "terrify central banks?", (255, 72, 98)),
    (36.4, 44.0,  "Economists split price drops into TWO stories:", "TWO stories:", (0, 235, 130)),
    (44.3, 53.0,  "In 2014, U.S. shale oil flooded supply—a GOOD CRASH!", "GOOD CRASH!", (0, 240, 130)),
    (53.3, 63.5,  "In 2008, demand died—triggering Keynes's PARADOX OF THRIFT.", "PARADOX OF THRIFT.", (255, 72, 98)),
    (64.4, 74.0,  "In 1933, Irving Fisher warned of a deeper trap:", "deeper trap:", (255, 214, 72)),
    (74.3, 84.5,  "Wages and prices fall 25%... but your $100K DEBT stays fixed!", "$100K DEBT stays fixed!", (255, 72, 98)),
    (84.8, 95.5,  "Deflation swells real debt burdens to 133%!", "133%!", (255, 72, 98)),
    (96.4, 106.0, "Look at 100 years of data across three shocks...", "three shocks...", (255, 214, 72)),
    (106.3, 117.0,"1930s & 2008 crashes crushed demand and FROZE CREDIT.", "FROZE CREDIT.", (255, 72, 98)),
    (117.3, 127.5,"While 2014's cheap oil boosted real GDP GROWTH!", "GDP GROWTH!", (0, 240, 130)),
    (128.4, 137.5,"That is why central banks guard +2.0% INFLATION.", "+2.0% INFLATION.", (0, 240, 130)),
    (137.8, 144.5,"Cheap gas is a gift—unless DEMAND DIED.", "DEMAND DIED.", (255, 72, 98)),
    (144.8, 149.8,"Subscribe for more visual FINANCIAL HISTORY!", "FINANCIAL HISTORY!", (255, 214, 72)),
]


def draw_subtitle(base, fm, t, W, H):
    for t0, t1, full_txt, hi, col in CAPTIONS:
        if t0 <= t <= t1:
            hud = alpha_layer(base)
            hd = ImageDraw.Draw(hud)
            f_cap = fm.get("display", int(W * 0.0245))
            if hi in full_txt:
                idx = full_txt.index(hi)
                part1 = full_txt[:idx]
                part2 = hi
                part3 = full_txt[idx + len(hi):]
            else:
                part1, part2, part3 = full_txt, "", ""

            w1 = text_w(hd, part1, f_cap) if part1 else 0
            w2 = text_w(hd, part2, f_cap) if part2 else 0
            w3 = text_w(hd, part3, f_cap) if part3 else 0
            tot = w1 + w2 + w3
            cx0 = (W - tot) // 2
            cy0 = int(H * 0.892)
            pop = ease_out_back((t - t0) / 0.22) if t - t0 < 0.22 else 1.0
            pad_x = int(24 * (W / 1280.0) * pop)
            hd.rounded_rectangle(
                [cx0 - pad_x, cy0 - int(10 * H / 720), cx0 + tot + pad_x, cy0 + int(H * 0.062)],
                radius=max(6, int(14 * W / 1280)),
                fill=(16, 24, 44, 224), outline=(255, 255, 255, 75), width=max(1, int(2 * W / 1280)),
            )
            cur_x = cx0
            for txt, c_rgba, tw in [(part1, (255, 255, 255, 255), w1), (part2, (*col, 255), w2), (part3, (255, 255, 255, 255), w3)]:
                if txt:
                    hd.text((cur_x + 2, cy0 + 2), txt, font=f_cap, fill=(0, 0, 0, 190))
                    hd.text((cur_x, cy0), txt, font=f_cap, fill=c_rgba)
                    cur_x += tw
            return Image.alpha_composite(base, hud)
    return base


# ==============================================================================
# 5. PRE-BAKED TEXTURED STUDIO BACKGROUNDS & STATIC SCENE-1 SKY
# ==============================================================================
class SceneAssets:
    def __init__(self, W, H, fm):
        self.W, self.H, self.fm = W, H, fm
        self.bg_s1_sky = self._make_s1_static(W, H)
        self.bg_s2_oak = self._make_sunny_oak()
        self.bg_s3_cream = self._make_light_studio((252, 248, 238), (242, 234, 214), (150, 135, 105, 28))
        self.bg_s4_indigo = self._make_light_studio((241, 245, 255), (221, 230, 248), (70, 95, 155, 24))
        self.bg_s5_chart = self._make_light_studio((245, 248, 255), (228, 236, 248), (120, 140, 175, 24))
        self.bg_s6_emerald = self._make_light_studio((236, 250, 246), (214, 236, 242), (16, 145, 110, 20))
        self.s1_pol_cache = None  # Cached static Polaroid once zoomed out
        srng = np.random.default_rng(2025)
        self.snow_pts = [
            (srng.uniform(0, 1280), srng.uniform(0, 720), srng.uniform(55, 165),
             srng.uniform(-32, -10), srng.choice([1.8, 2.5, 3.2, 4.2]), int(srng.uniform(165, 250)))
            for _ in range(140)
        ]

    def _make_light_studio(self, top_rgb, bot_rgb, grid_rgba, grain=3.0):
        W, H = self.W, self.H
        y, x = np.linspace(0, 1, H)[:, None], np.linspace(0, 1, W)[None, :]
        img = np.zeros((H, W, 3), dtype=np.float32)
        for c in range(3):
            img[:, :, c] = top_rgb[c] * (1 - y) + bot_rgb[c] * y
        img *= np.clip(1.06 - np.sqrt((x - 0.5) ** 2 + (y - 0.35) ** 2) * 0.16, 0.88, 1.04)[:, :, None]
        img = np.clip(img + np.random.default_rng(77).normal(0, grain, (H, W, 1)), 0, 255).astype(np.uint8)
        pil = Image.fromarray(img, "RGB").convert("RGBA")
        ov = alpha_layer(pil)
        d = ImageDraw.Draw(ov)
        step = max(28, int(44 * W / 1280))
        for gx in range(0, W, step):
            d.line([(gx, 0), (gx, H)], fill=grid_rgba, width=1)
        for gy in range(0, H, step):
            d.line([(0, gy), (W, gy)], fill=grid_rgba, width=1)
        return Image.alpha_composite(pil, ov)

    def _make_sunny_oak(self):
        W, H = self.W, self.H
        y, x = np.linspace(0, 1, H)[:, None], np.linspace(0, 1, W)[None, :]
        grain = np.sin(y * 88.0 + 2.2 * np.sin(x * 6.5)) * 0.5 + 0.5
        grain2 = np.sin(y * 220.0 + 3.5 * np.cos(x * 12.0)) * 0.5 + 0.5
        col = np.zeros((H, W, 3), dtype=np.float32)
        col[:, :, 0] = 186 + grain * 24 + grain2 * 8
        col[:, :, 1] = 142 + grain * 18 + grain2 * 6
        col[:, :, 2] = 98 + grain * 13 + grain2 * 5
        sun = np.clip(1.18 - np.sqrt((x - 0.35) ** 2 + (y - 0.25) ** 2) * 0.42, 0.78, 1.15)
        col *= sun[:, :, None]
        col = np.clip(col + np.random.default_rng(19).normal(0, 2.8, (H, W, 1)), 0, 255).astype(np.uint8)
        pil = Image.fromarray(col, "RGB").convert("RGBA")
        d = ImageDraw.Draw(pil)
        for py in range(int(H * 0.16), H, max(20, int(H * 0.21))):
            d.line([(0, py), (W, py)], fill=(115, 82, 52, 110), width=max(1, int(2 * W / 1280)))
        return pil

    def _make_s1_static(self, out_w, out_h):
        rw, rh = 1280, 720
        y = np.linspace(0, 1, rh)[:, None]
        sky = np.zeros((rh, rw, 3), dtype=np.float32)
        c0 = np.array([28, 52, 128], dtype=np.float32)
        c1 = np.array([82, 68, 158], dtype=np.float32)
        c2 = np.array([242, 148, 138], dtype=np.float32)
        for c in range(3):
            t_up = np.clip(y / 0.40, 0, 1)
            t_dn = np.clip((y - 0.40) / 0.28, 0, 1)
            sky[:, :, c] = np.where(y < 0.40, c0[c] * (1 - t_up) + c1[c] * t_up, c1[c] * (1 - t_dn) + c2[c] * t_dn)
        sky = np.clip(sky + np.random.default_rng(9).normal(0, 2.8, (rh, rw, 1)), 0, 255).astype(np.uint8)
        base = Image.fromarray(sky, "RGB").convert("RGBA")
        glow = alpha_layer(base)
        d, gd = ImageDraw.Draw(base), ImageDraw.Draw(glow)

        # Crescent Moon (sampling exact sky pixel before drawing moon!)
        mx, my = int(rw * 0.14), int(rh * 0.16)
        sky_bg_px = base.getpixel((mx, my))
        gd.ellipse([mx - 42, my - 42, mx + 42, my + 42], fill=(255, 244, 195, 115))
        d.ellipse([mx - 22, my - 22, mx + 22, my + 22], fill=(255, 250, 220, 255))
        d.ellipse([mx - 10, my - 26, mx + 28, my + 16], fill=(sky_bg_px[0], sky_bg_px[1], sky_bg_px[2], 255))

        hor_y = int(rh * 0.63)
        far_ridge = [(0, hor_y)] + [(rx, hor_y - 46 - int(22 * math.sin(rx * 0.006))) for rx in range(0, rw + 40, 40)] + [(rw, hor_y + 40), (0, hor_y + 40)]
        d.polygon(far_ridge, fill=(92, 118, 178, 255))
        for px in range(18, rw, 38):
            th = 44 + (px * 17) % 42
            py = hor_y - 12
            for frac in [1.0, 0.7, 0.42]:
                ty = py - int(th * (1 - frac))
                tw = int(18 * frac + 6)
                t_top = py - int(th * (1 - frac + 0.36))
                d.polygon([(px, t_top), (px - tw, ty), (px + tw, ty)], fill=(38, 66, 108, 255))
                d.polygon([(px, t_top), (px - tw * 0.5, t_top + (ty - t_top) * 0.36), (px + tw * 0.5, t_top + (ty - t_top) * 0.36)],
                          fill=(232, 244, 255, 235))

        ground_y = hor_y - 4
        snow_grad = np.zeros((rh - ground_y, rw, 3), dtype=np.float32)
        gy = np.linspace(0, 1, rh - ground_y)[:, None]
        for c, (st, sb) in enumerate(zip([234, 244, 255], [188, 212, 244])):
            snow_grad[:, :, c] = st * (1 - gy) + sb * gy
        base.paste(Image.fromarray(snow_grad.astype(np.uint8)), (0, ground_y))
        d = ImageDraw.Draw(base)
        road_y0, road_y1 = int(rh * 0.78), int(rh * 0.93)
        d.polygon([(0, road_y0), (rw, road_y0 - 6), (rw, road_y1 + 10), (0, road_y1)], fill=(62, 76, 108, 255))
        d.polygon([(0, road_y1 - 8), (rw, road_y1 + 4), (rw, rh), (0, rh)], fill=(228, 240, 255, 255))

        # Station Kiosk
        kx, ky, kw, kh = int(rw * 0.04), hor_y - 135, 224, 145
        base = draw_shadow_box(base, (kx, ky, kx + kw, ky + kh), 8, fill=(35, 52, 95, 85), offset=(10, 12), blur=12)
        d = ImageDraw.Draw(base)
        d.rounded_rectangle([kx, ky, kx + kw, ky + kh], radius=8, fill=(248, 246, 240, 255), outline=(28, 36, 56, 255), width=3)
        d.rectangle([kx + 4, ky + 10, kx + kw - 4, ky + 26], fill=(235, 36, 66, 255))
        d.rounded_rectangle([kx + 18, ky + 38, kx + 140, ky + 118], radius=6, fill=(255, 222, 130, 255), outline=(28, 36, 56, 255), width=3)
        gd.rounded_rectangle([kx + 18, ky + 38, kx + 140, ky + 118], radius=6, fill=(255, 200, 95, 165))
        d.rectangle([kx + 26, ky + 84, kx + 132, ky + 115], fill=(215, 148, 72, 255))
        d.line([(kx + 79, ky + 38), (kx + 79, ky + 118)], fill=(28, 36, 56, 255), width=3)
        d.ellipse([kx + 42, ky + 44, kx + 58, ky + 54], fill=(255, 250, 220, 255))
        d.ellipse([kx + 100, ky + 44, kx + 116, ky + 54], fill=(255, 250, 220, 255))
        d.rounded_rectangle([kx + 152, ky + 48, kx + 204, ky + kh], radius=5, fill=(75, 95, 130, 255), outline=(28, 36, 56, 255), width=2)
        d.rounded_rectangle([kx + 144, ky - 50, kx + 214, ky - 14], radius=7, fill=(26, 32, 52, 255), outline=(255, 48, 82, 255), width=3)
        draw_centered_text(d, kx + 179, ky - 42, "24H", self.fm.get("display", 22), (255, 82, 112, 255))
        gd.rounded_rectangle([kx + 142, ky - 52, kx + 216, ky - 12], radius=7, outline=(255, 52, 86, 200), width=5)
        d.rounded_rectangle([kx - 10, ky - 12, kx + kw + 10, ky + 8], radius=9, fill=(255, 255, 255, 255), outline=(190, 212, 242, 255), width=2)

        pump_cx = int(rw * 0.64)
        can_y, can_h = int(rh * 0.09), 68
        can_x0, can_x1 = int(rw * 0.34), int(rw * 0.94)
        isl_y = int(rh * 0.80)
        for px in (int(rw * 0.44), int(rw * 0.87)):
            d.rectangle([px - 14, can_y + can_h, px + 14, isl_y + 10], fill=(224, 232, 245, 255), outline=(28, 36, 56, 255), width=3)

        beam_ov = alpha_layer(base)
        bd = ImageDraw.Draw(beam_ov)
        for lx in (int(rw * 0.51), pump_cx, int(rw * 0.77)):
            bd.polygon([(lx - 26, can_y + can_h), (lx + 26, can_y + can_h),
                        (lx + 150, isl_y + 35), (lx - 150, isl_y + 35)], fill=(255, 232, 155, 58))
        base = Image.alpha_composite(base, Image.fromarray(cv2.GaussianBlur(np.array(beam_ov), (51, 51), 18), "RGBA"))
        base = draw_shadow_box(base, (can_x0, can_y, can_x1, can_y + can_h), 10, fill=(25, 38, 72, 90), offset=(0, 12), blur=16)
        d = ImageDraw.Draw(base)
        d.rounded_rectangle([can_x0, can_y, can_x1, can_y + can_h], radius=10, fill=(248, 250, 255, 255), outline=(26, 34, 54, 255), width=3)
        d.rectangle([can_x0 + 6, can_y + can_h - 19, can_x1 - 6, can_y + can_h - 10], fill=(242, 36, 68, 255))
        d.rectangle([can_x0 + 6, can_y + can_h - 9, can_x1 - 6, can_y + can_h - 4], fill=(0, 215, 115, 255))
        draw_centered_text(d, (can_x0 + can_x1) // 2, can_y + 12, "MACRO PETRO  •  WINTER FUEL", self.fm.get("display", 27), (24, 34, 58, 255))
        d.rounded_rectangle([can_x0 - 6, can_y - 14, can_x1 + 6, can_y + 6], radius=10, fill=(255, 255, 255, 255), outline=(195, 218, 246, 255), width=2)
        for ix in range(can_x0 + 18, can_x1 - 18, 36):
            ih = 8 + (ix * 13) % 12
            d.polygon([(ix - 5, can_y + can_h), (ix + 5, can_y + can_h), (ix, can_y + can_h + ih)], fill=(225, 242, 255, 215))

        d.rounded_rectangle([pump_cx - 195, isl_y, pump_cx + 195, isl_y + 34], radius=10, fill=(205, 214, 228, 255), outline=(26, 34, 54, 255), width=3)
        d.rectangle([pump_cx - 182, isl_y + 20, pump_cx + 182, isl_y + 30], fill=(250, 192, 32, 255))

        # Static Pump Shell
        px0, py0, px1, py1 = pump_cx - 124, int(rh * 0.25), pump_cx + 124, isl_y + 2
        base = draw_shadow_box(base, (px0, py0, px1, py1), 18, fill=(22, 36, 72, 110), offset=(14, 16), blur=16)
        d = ImageDraw.Draw(base)
        d.rounded_rectangle([px0, py0, px1, py1], radius=18, fill=(238, 34, 62, 255), outline=(22, 28, 44, 255), width=4)
        d.rounded_rectangle([px0 + 22, py0 + 24, px1 - 22, py1 - 16], radius=12, fill=(248, 250, 255, 255), outline=(24, 32, 48, 255), width=3)
        d.rounded_rectangle([px0 - 6, py0 - 12, px1 + 6, py0 + 12], radius=12, fill=(255, 255, 255, 255), outline=(195, 218, 246, 255), width=2)
        dx0, dy0, dx1, dy1 = px0 + 32, py0 + 42, px1 - 32, py0 + 190
        d.rounded_rectangle([dx0, dy0, dx1, dy1], radius=10, fill=(14, 20, 34, 255), outline=(42, 52, 74, 255), width=4)
        draw_centered_text(d, (dx0 + dx1) // 2, dy0 + 8, "REGULAR UNLEADED ($/GAL)", self.fm.get("condensed", 14), (195, 210, 235, 255))
        d.line([(dx0 + 10, dy0 + 98), (dx1 - 10, dy0 + 98)], fill=(48, 60, 86, 255), width=2)
        d.text((dx0 + 14, dy0 + 104), "THIS SALE ($)", font=self.fm.get("condensed", 14), fill=(175, 190, 215, 235))
        for idx, (lbl, col) in enumerate([("87", (255, 198, 42, 255)), ("89", (0, 224, 120, 255)), ("93", (255, 48, 80, 255))]):
            bx, by = px0 + 40 + idx * 56, py0 + 206
            d.rounded_rectangle([bx, by, bx + 48, by + 46], radius=7, fill=col, outline=(22, 28, 42, 255), width=2)
            draw_centered_text(d, bx + 24, by + 11, lbl, self.fm.get("display", 18), (18, 22, 32, 255))
        d.rounded_rectangle([px0 + 36, py0 + 270, px1 - 36, py1 - 30], radius=8, fill=(28, 38, 60, 255), outline=(18, 24, 38, 255), width=2)
        draw_centered_text(d, (px0 + px1) // 2, py0 + 284, "REGULAR", self.fm.get("condensed", 21), (255, 255, 255, 255))
        draw_centered_text(d, (px0 + px1) // 2, py0 + 314, "-61% CRASH", self.fm.get("condensed", 21), (255, 86, 108, 255))
        hose_pts = [(px1 - 4, py0 + 120), (px1 + 40, py0 + 165), (px1 + 44, py0 + 285), (px1 + 14, py0 + 340), (px1 - 2, py0 + 225)]
        d.line(hose_pts, fill=(20, 24, 34, 255), width=12, joint="curve")
        d.line(hose_pts, fill=(65, 76, 98, 255), width=5, joint="curve")
        d.rounded_rectangle([px1 - 8, py0 + 195, px1 + 18, py0 + 235], radius=6, fill=(215, 224, 240, 255), outline=(22, 28, 42, 255), width=2)

        base = add_bloom(base, glow, radius=18, intensity=0.65)
        if (out_w, out_h) != (rw, rh):
            base = base.resize((out_w, out_h), Image.Resampling.LANCZOS)
        return base


# ==============================================================================
# 6. INDIVIDUAL SCENE RENDERERS (All coordinates normalized to 1280x720 * S!)
# ==============================================================================
def render_snow_overlay(base, assets, t):
    W, H = base.size
    sx_scale, sy_scale = W / 1280.0, H / 720.0
    snow_ov = alpha_layer(base)
    sd = ImageDraw.Draw(snow_ov)
    for idx, (x0, y0, spd, vx, r, al) in enumerate(assets.snow_pts):
        sx = ((x0 + t * vx + 18 * math.sin(t * 1.7 + idx)) % 1280.0) * sx_scale
        sy = ((y0 + t * spd) % 720.0) * sy_scale
        rr = r * sx_scale
        sd.ellipse([sx - rr, sy - rr, sx + rr, sy + rr], fill=(255, 255, 255, al))
    return Image.alpha_composite(base, snow_ov)


def render_scene1(assets, t, W=None, H=None, show_hud=True):
    W = W or assets.W
    H = H or assets.H
    S = W / 1280.0
    fm = assets.fm
    if (W, H) == (assets.W, assets.H):
        base = assets.bg_s1_sky.copy()
    else:
        base = assets.bg_s1_sky.resize((W, H), Image.Resampling.BILINEAR)

    glow = alpha_layer(base)
    d, gd = ImageDraw.Draw(base), ImageDraw.Draw(glow)

    pump_cx = 0.64 * 1280 * S
    px0, py0 = pump_cx - 124 * S, 0.25 * 720 * S
    dx0, dy0, dx1 = px0 + 32 * S, py0 + 42 * S, px0 + 216 * S

    prog = clamp((t - 2.2) / 9.5)
    ease_p = 1.0 - (1.0 - prog) ** 2.3
    price = 4.11 - ease_p * (4.11 - 1.61)
    led_col = (255, 52, 84, 255) if (int(t * 4) % 2 == 0 and 0.1 < prog < 0.96) else (0, 255, 145, 255)
    d.text((dx0 + 14 * S, dy0 + 36 * S), "$", font=fm.get("display", 38 * S), fill=led_col)
    draw_7seg_string(d, dx0 + 44 * S, dy0 + 34 * S, 23 * S, 48 * S, 9 * S, f"{price:0.2f}", led_col, glow_draw=gd)
    tx, ty = dx1 - 22 * S, dy0 + 50 * S
    if prog > 0.08:
        d.polygon([(tx, ty + 16 * S), (tx - 10 * S, ty), (tx + 10 * S, ty)], fill=(255, 58, 86, 255))
    draw_7seg_string(d, dx0 + 36 * S, dy0 + 122 * S, 13 * S, 21 * S, 6 * S, f"{price * 12.0:05.2f}", (255, 208, 62, 255), glow_draw=gd)

    if prog > 0.25:
        pop = ease_out_back(clamp((prog - 0.25) / 0.2))
        bx0, by0 = pump_cx + 146 * S, (0.24 * 720 + 7 * math.sin(t * 4)) * S
        bw, bh = 192 * S * pop, 86 * S * pop
        if bw > 20:
            base = draw_shadow_box(base, (bx0, by0, bx0 + bw, by0 + bh), int(14 * S), fill=(24, 36, 70, 95), offset=(6 * S, 8 * S), blur=max(2, int(10 * S)))
            d = ImageDraw.Draw(base)
            d.rounded_rectangle([bx0, by0, bx0 + bw, by0 + bh], radius=max(2, int(14 * S)), fill=(242, 34, 66, 255), outline=(255, 255, 255, 255), width=max(1, int(3 * S)))
            pct_now = int(round((price / 4.11 - 1.0) * 100))
            fit_text_centered(d, fm, bx0 + bw / 2, by0 + bh * 0.35, f"{pct_now}.0%", "display", int(34 * S * pop), bw - 16 * S, (255, 255, 255, 255))
            fit_text_centered(d, fm, bx0 + bw / 2, by0 + bh * 0.76, "VS JULY 2008 PEAK", "condensed", int(15 * S * pop), bw - 16 * S, (255, 232, 236, 255))

    bob = 11 * spring_bobble(t - 5.5, freq=10.0, decay=0.45) if t > 5.5 else 3 * math.sin(t * 3.0)
    mood = "shocked" if t > 5.5 else "shiver"
    blink = (t % 3.4) > 3.25
    draw_bobblehead(
        base, fm, 0.31 * W, 0.70 * H, scale=1.28 * S, bob_angle=7 + bob,
        mood=mood, look=(0.8, -0.35), wave_phase=t * 2.5, scarf=True, blink=blink,
    )
    if t > 5.5:
        d = ImageDraw.Draw(base)
        ex_x, ex_y = 0.31 * W + 78 * S, 0.42 * H + 4 * math.sin(t * 8) * S
        d.ellipse([ex_x - 22 * S, ex_y - 22 * S, ex_x + 22 * S, ex_y + 22 * S],
                  fill=(255, 214, 56, 255), outline=(18, 22, 34, 255), width=max(1, int(3 * S)))
        fit_text_centered(d, fm, ex_x, ex_y, "!!", "display", int(26 * S), 36 * S, (225, 24, 48, 255))

    base = add_bloom(base, glow, radius=max(3, int(16 * S)), intensity=0.75)
    base = render_snow_overlay(base, assets, t)

    if show_hud:
        hud = alpha_layer(base)
        hd = ImageDraw.Draw(hud)
        f_pill = fm.get("condensed", 20 * S)
        ptxt = "DECEMBER 2008  •  U.S. RETAIL"
        pw_txt = text_w(hd, ptxt, f_pill)
        hd.rounded_rectangle([32 * S, 26 * S, 82 * S + pw_txt, 62 * S], radius=int(18 * S),
                             fill=(255, 255, 255, 238), outline=(238, 36, 68, 255), width=max(2, int(3 * S)))
        hd.ellipse([46 * S, 38 * S, 58 * S, 50 * S], fill=(238, 36, 68, 255))
        hd.text((66 * S, 32 * S), ptxt, font=f_pill, fill=(22, 30, 52, 255))
        base = Image.alpha_composite(base, hud)
    return base


def render_scene2(assets, t):
    W, H = assets.W, assets.H
    S = W / 1280.0
    fm = assets.fm
    t_rel = t - 16.0  # [0..20]

    base = assets.bg_s2_oak.copy()
    cal_in = ease_out_cubic(clamp((t_rel - 0.5) / 2.4))
    cal_dx = (1.0 - cal_in) * 520 * S
    cal_x0, cal_y0, cal_x1, cal_y1 = 315 * S + cal_dx, 42 * S, 1222 * S + cal_dx, 608 * S
    base = draw_shadow_box(base, (cal_x0, cal_y0, cal_x1, cal_y1), int(18 * S), fill=(55, 32, 14, 115), offset=(14 * S, 18 * S), blur=int(18 * S))
    d2 = ImageDraw.Draw(base)
    d2.rounded_rectangle([cal_x0, cal_y0, cal_x1, cal_y1], radius=int(16 * S), fill=(255, 252, 246, 255), outline=(28, 34, 48, 255), width=max(2, int(4 * S)))
    d2.rounded_rectangle([cal_x0, cal_y0, cal_x1, cal_y0 + 88 * S], radius=int(16 * S), fill=(228, 32, 62, 255), outline=(28, 34, 48, 255), width=max(2, int(4 * S)))
    d2.rectangle([cal_x0, cal_y0 + 62 * S, cal_x1, cal_y0 + 88 * S], fill=(228, 32, 62, 255))
    d2.line([(cal_x0, cal_y0 + 88 * S), (cal_x1, cal_y0 + 88 * S)], fill=(28, 34, 48, 255), width=max(2, int(4 * S)))
    for rx in range(int(cal_x0 + 60 * S), int(cal_x1 - 40 * S), max(12, int(72 * S))):
        d2.ellipse([rx - 9 * S, cal_y0 + 10 * S, rx + 9 * S, cal_y0 + 28 * S], fill=(35, 25, 25, 255))
        d2.arc([rx - 11 * S, cal_y0 - 20 * S, rx + 11 * S, cal_y0 + 20 * S], 180, 360, fill=(220, 228, 240, 255), width=max(3, int(6 * S)))
    fit_text_centered(d2, fm, (cal_x0 + cal_x1) / 2, cal_y0 + 46 * S, "2008 U.S. GASOLINE COLLAPSE", "display", int(34 * S), 800 * S,
                      (255, 255, 255, 255), shadow_col=(120, 10, 24, 180))

    months = [
        ("JULY", "$4.06", "PEAK $4.11", (0, 195, 100)),
        ("AUGUST", "$3.78", "-6.9%", (245, 165, 25)),
        ("SEPTEMBER", "$3.70", "-8.9%", (245, 125, 30)),
        ("OCTOBER", "$3.05", "-24.9%", (240, 75, 55)),
        ("NOVEMBER", "$2.15", "-47.1%", (235, 38, 68)),
        ("DECEMBER", "$1.69", "LOW $1.61!", (215, 20, 50)),
    ]
    reveal_val = clamp((t_rel - 3.2) / 11.5) * 6.0
    pad_x, pad_y = 26 * S, 20 * S
    grid_x0, grid_y0 = cal_x0 + 28 * S, cal_y0 + 108 * S
    cw = (cal_x1 - cal_x0 - 56 * S - pad_x * 2) / 3.0
    ch = (cal_y1 - cal_y0 - 130 * S - pad_y) / 2.0
    f_tiny_day = fm.get("condensed", 12 * S)

    for idx, (m_name, price_txt, sub_txt, badge_rgb) in enumerate(months):
        r, c = idx // 3, idx % 3
        mx0, my0 = grid_x0 + c * (cw + pad_x), grid_y0 + r * (ch + pad_y)
        mx1, my1 = mx0 + cw, my0 + ch
        active = reveal_val >= idx
        is_latest = active and (int(reveal_val) == idx or (idx == 5 and reveal_val >= 5))
        base = draw_shadow_box(base, (mx0, my0, mx1, my1), int(12 * S), fill=(25, 35, 55, 45), offset=(4 * S, 6 * S), blur=int(8 * S))
        d2 = ImageDraw.Draw(base)
        d2.rounded_rectangle(
            [mx0, my0, mx1, my1], radius=int(12 * S),
            fill=(255, 255, 255, 255) if active else (245, 240, 232, 255),
            outline=(235, 32, 62, 255) if is_latest else (40, 48, 66, 255),
            width=max(2, int((4 if is_latest else 2) * S)),
        )
        for gr_r in range(3):
            for gr_c in range(7):
                d2.text((mx0 + (18 + gr_c * 36) * S, my0 + (48 + gr_r * 28) * S), f"{gr_r * 7 + gr_c + 1}", font=f_tiny_day, fill=(224, 229, 238, 255))
        d2.rounded_rectangle([mx0, my0, mx1, my0 + 38 * S], radius=int(12 * S), fill=(28, 38, 58, 255))
        d2.rectangle([mx0, my0 + 20 * S, mx1, my0 + 38 * S], fill=(28, 38, 58, 255))
        fit_text_centered(d2, fm, (mx0 + mx1) / 2, my0 + 19 * S, m_name, "condensed", int(20 * S), cw - 20 * S, (255, 255, 255, 255))
        if active:
            pop = ease_out_back(clamp(reveal_val - idx))
            if pop > 0.2:
                fit_text_centered(d2, fm, (mx0 + mx1) / 2, my0 + 88 * S, price_txt, "display", int(42 * S * min(1.05, pop)), cw - 20 * S,
                                  (0, 175, 85, 255) if idx == 0 else (225, 28, 54, 255))
                d2.rounded_rectangle([mx0 + 34 * S, my1 - 42 * S, mx1 - 34 * S, my1 - 11 * S], radius=int(16 * S), fill=(*badge_rgb, 255))
                fit_text_centered(d2, fm, (mx0 + mx1) / 2, my1 - 26 * S, sub_txt, "condensed", int(18 * S), cw - 82 * S, (255, 255, 255, 255))

    if reveal_val > 2.5 and cal_in > 0.9:
        ov_arr = alpha_layer(base)
        ad = ImageDraw.Draw(ov_arr)
        mid_gap_y = grid_y0 + ch + pad_y / 2.0
        pts_clean = [
            (grid_x0 + cw / 2.0, mid_gap_y), (grid_x0 + cw + pad_x + cw / 2.0, mid_gap_y),
            (grid_x0 + 2 * (cw + pad_x) + 12 * S, mid_gap_y),
            (grid_x0 + 2 * (cw + pad_x) + 12 * S, grid_y0 + ch + pad_y + 92 * S),
            (grid_x0 + 2 * (cw + pad_x) + 32 * S, grid_y0 + ch + pad_y + 92 * S),
        ]
        ad.line(pts_clean, fill=(238, 32, 64, 235), width=max(4, int(8 * S)), joint="curve")
        ex, ey = pts_clean[-1]
        ad.polygon([(ex + 12 * S, ey), (ex - 4 * S, ey - 12 * S), (ex - 4 * S, ey + 12 * S)], fill=(238, 32, 64, 245))
        base = Image.alpha_composite(base, ov_arr)

    if cal_in > 0.6:
        d2 = ImageDraw.Draw(base)
        d2.ellipse([72 * S, 580 * S, 145 * S, 653 * S], fill=(255, 250, 242, 255), outline=(35, 30, 25, 255), width=max(2, int(3 * S)))
        d2.ellipse([84 * S, 592 * S, 133 * S, 641 * S], fill=(112, 68, 36, 255))
        draw_bobblehead(base, fm, 175 * S, 485 * S, scale=1.18 * S,
                        bob_angle=-5 + 6 * spring_bobble((t_rel - 3.2) % 2.0, decay=1.8),
                        mood="shocked", look=(0.9, 0.0), point_dir="up_right", wave_phase=t * 2.5)

    # Adaptive-Resolution Zoom-Out Transition (16.0s -> 19.0s) + Cached Pinned Polaroid!
    zoom_p = ease_in_out_cubic(clamp(t_rel / 3.0))
    pol_w, pol_h = int(280 * S), int(205 * S)
    if zoom_p < 0.999:
        cur_w = max(64, int(W * (1.0 - zoom_p) + (pol_w - 22 * S) * zoom_p))
        cur_h = max(36, int(H * (1.0 - zoom_p) + (pol_h - 48 * S) * zoom_p))
        p_rw = max(int(480 * S), min(W, int(cur_w * 1.25)))
        p_rh = max(int(270 * S), int(p_rw * H / W))
        live_s1 = render_scene1(assets, 15.8 + (t - 16.0) * 0.25, W=p_rw, H=p_rh, show_hud=False)

        ang = 5.0 * zoom_p
        border_pad = int(11 * S * zoom_p)
        bot_pad = int(37 * S * zoom_p)
        frame_img = Image.new("RGBA", (cur_w + 2 * border_pad, cur_h + border_pad + bot_pad), (255, 253, 248, 255))
        frame_img.paste(live_s1.resize((cur_w, cur_h), Image.Resampling.BILINEAR), (border_pad, border_pad))
        if zoom_p > 0.3:
            pd = ImageDraw.Draw(frame_img)
            pd.rectangle([0, 0, frame_img.width - 1, frame_img.height - 1], outline=(40, 35, 30, 255), width=max(2, int(3 * S)))
        rot_pol = frame_img.rotate(ang, expand=True, resample=Image.BICUBIC)
        px_pos = int(0 * (1.0 - zoom_p) + 36 * S * zoom_p)
        py_pos = int(0 * (1.0 - zoom_p) + 44 * S * zoom_p)
        base.alpha_composite(rot_pol, (px_pos, py_pos))
    else:
        if assets.s1_pol_cache is None:
            snap = render_scene1(assets, 15.8, W=max(480, int(520 * S)), H=max(270, int(292 * S)), show_hud=False)
            pol = Image.new("RGBA", (pol_w, pol_h), (255, 253, 248, 255))
            pd = ImageDraw.Draw(pol)
            pd.rectangle([0, 0, pol_w - 1, pol_h - 1], outline=(40, 35, 30, 255), width=max(2, int(3 * S)))
            pol.paste(snap.resize((pol_w - int(22 * S), pol_h - int(48 * S)), Image.Resampling.LANCZOS), (int(11 * S), int(11 * S)))
            fit_text_centered(pd, fm, pol_w / 2.0, pol_h - 20 * S, "DEC 2008  •  $1.61!", "condensed", int(18 * S), pol_w - 20 * S, (218, 24, 52, 255))
            assets.s1_pol_cache = pol.rotate(5.0, expand=True, resample=Image.BICUBIC)
        rot_pol = assets.s1_pol_cache
        base = draw_shadow_box(base, (36 * S, 44 * S, 36 * S + rot_pol.width, 44 * S + rot_pol.height), 4, fill=(45, 25, 10, 120), offset=(10 * S, 14 * S), blur=int(14 * S))
        base.alpha_composite(rot_pol, (int(36 * S), int(44 * S)))
        d2 = ImageDraw.Draw(base)
        px, py = 180 * S, 48 * S
        d2.ellipse([px - 12 * S, py - 12 * S, px + 12 * S, py + 12 * S], fill=(238, 32, 58, 255), outline=(22, 18, 20, 255), width=max(2, int(3 * S)))
        d2.ellipse([px - 5 * S, py - 7 * S, px + 2 * S, py], fill=(255, 190, 200, 220))
    return base


def render_scene3(assets, t):
    W, H = assets.W, assets.H
    S = W / 1280.0
    fm = assets.fm
    t_rel = t - 36.0  # [0..28]

    base = assets.bg_s3_cream.copy()
    base = draw_shadow_box(base, (60 * S, 24 * S, 1220 * S, 88 * S), int(14 * S), fill=(30, 35, 50, 55), offset=(4 * S, 7 * S), blur=int(12 * S))
    d = ImageDraw.Draw(base)
    d.rounded_rectangle([60 * S, 24 * S, 1220 * S, 88 * S], radius=int(14 * S), fill=(24, 34, 56, 255), outline=(18, 22, 34, 255), width=max(2, int(3 * S)))
    fit_text_centered(d, fm, W / 2.0, 56 * S, "THE PARADOX: WHEN CHEAP GAS HURTS", "display", int(32 * S), 1100 * S, (255, 216, 72, 255))

    cards = [
        (68, 108, 612, 392, (0, 188, 96), "GOOD CRASH: SUPPLY BOOM (2014)",
         ["• U.S. Shale floods global oil supply", "• Gas drops $3.69 -> $1.76 (-52%)", "• Drivers pocket savings & SPEND MORE!"], "good", 1.0),
        (668, 108, 1212, 392, (232, 32, 64), "BAD CRASH: DEMAND COLLAPSE (2008)",
         ["• Credit freezes & factories cut hours", "• Gas falls $4.11 -> $1.61 (-61%)", "• Fear triggers Keynes's PARADOX OF THRIFT"], "bad", 11.0),
    ]
    for x0, y0, x1, y1, col, title, bullets, kind, t_on in cards:
        if t_rel < t_on - 0.5:
            continue
        pop = ease_out_back(clamp((t_rel - t_on + 0.5) / 0.7))
        dy_off = (1.0 - pop) * 40 * S
        rx0, ry0, rx1, ry1 = x0 * S, y0 * S + dy_off, x1 * S, y1 * S + dy_off
        base = draw_shadow_box(base, (rx0, ry0, rx1, ry1), int(16 * S), fill=(25, 35, 55, 55), offset=(6 * S, 9 * S), blur=int(14 * S))
        d = ImageDraw.Draw(base)
        d.rounded_rectangle([rx0, ry0, rx1, ry1], radius=int(16 * S), fill=(255, 255, 255, 255), outline=(26, 32, 46, 255), width=max(2, int(3 * S)))
        d.rounded_rectangle([rx0, ry0, rx1, ry0 + 54 * S], radius=int(16 * S), fill=(*col, 255))
        d.rectangle([rx0, ry0 + 34 * S, rx1, ry0 + 54 * S], fill=(*col, 255))
        fit_text_centered(d, fm, (rx0 + rx1) / 2.0, ry0 + 27 * S, title, "display", int(22 * S), (rx1 - rx0) - 28 * S, (255, 255, 255, 255))
        for bi, btxt in enumerate(bullets):
            d.text((rx0 + 26 * S, ry0 + (70 + bi * 42) * S), btxt, font=fm.get("condensed", 21 * S), fill=(26, 32, 46, 255))

        bx, by = rx0 + 64 * S, ry1 - 72 * S
        if kind == "good":
            d.rounded_rectangle([bx, by, bx + 44 * S, by + 56 * S], radius=int(6 * S), fill=(38, 52, 82, 255), outline=(18, 22, 32, 255), width=max(2, int(3 * S)))
            d.line([(bx, by + 18 * S), (bx + 44 * S, by + 18 * S)], fill=(18, 22, 32, 255), width=max(2, int(3 * S)))
            fit_text_centered(d, fm, bx + 22 * S, by + 32 * S, "OIL", "condensed", int(15 * S), 38 * S, (255, 212, 72, 255))
            d.line([(bx + 85 * S, by + 42 * S), (bx + 165 * S, by + 42 * S), (bx + 225 * S, by + 14 * S)], fill=(0, 195, 98, 255), width=max(4, int(8 * S)), joint="curve")
            d.polygon([(bx + 238 * S, by + 8 * S), (bx + 212 * S, by + 8 * S), (bx + 226 * S, by + 28 * S)], fill=(0, 195, 98, 255))
            d.rounded_rectangle([bx + 260 * S, by + 6 * S, bx + 408 * S, by + 48 * S], radius=int(12 * S), fill=(224, 250, 236, 255), outline=(0, 185, 94, 255), width=2)
            fit_text_centered(d, fm, bx + 334 * S, by + 27 * S, "+2.9% U.S. GDP", "condensed", int(19 * S), 134 * S, (0, 145, 70, 255))
        else:
            d.rounded_rectangle([bx, by + 6 * S, bx + 56 * S, by + 54 * S], radius=int(6 * S), fill=(225, 230, 240, 255), outline=(18, 22, 32, 255), width=max(2, int(3 * S)))
            fit_text_centered(d, fm, bx + 28 * S, by + 30 * S, "SHOP", "condensed", int(15 * S), 48 * S, (220, 32, 64, 255))
            d.line([(bx + 85 * S, by + 14 * S), (bx + 165 * S, by + 14 * S), (bx + 225 * S, by + 42 * S)], fill=(232, 32, 64, 255), width=max(4, int(8 * S)), joint="curve")
            d.polygon([(bx + 238 * S, by + 48 * S), (bx + 212 * S, by + 48 * S), (bx + 226 * S, by + 28 * S)], fill=(232, 32, 64, 255))
            d.rounded_rectangle([bx + 260 * S, by + 6 * S, bx + 412 * S, by + 48 * S], radius=int(12 * S), fill=(255, 232, 236, 255), outline=(232, 32, 64, 255), width=2)
            fit_text_centered(d, fm, bx + 336 * S, by + 27 * S, "SPENDING FREEZE", "condensed", int(18 * S), 138 * S, (195, 22, 52, 255))

    v_steps = [("1. PRICES FALL", (245, 165, 25)), ("2. BUYERS WAIT", (245, 95, 45)),
               ("3. SALES FREEZE", (232, 34, 64)), ("4. JOBS & PAY DROP", (185, 20, 48))]
    pill_w, gap_w = 176 * S, 22 * S
    start_vx = (W - (4 * pill_w + 3 * gap_w)) / 2.0
    pulse_idx = int(t_rel * 1.6) % 4
    for i, (stxt, scol) in enumerate(v_steps):
        if t_rel < 15.0 + i * 0.9:
            continue
        bx = start_vx + i * (pill_w + gap_w)
        by = (485 - (5 if i == pulse_idx else 0)) * S
        base = draw_shadow_box(base, (bx, by, bx + pill_w, by + 64 * S), int(12 * S), fill=(25, 32, 48, 55), offset=(4 * S, 5 * S), blur=int(8 * S))
        d = ImageDraw.Draw(base)
        d.rounded_rectangle([bx, by, bx + pill_w, by + 64 * S], radius=int(12 * S), fill=(*scol, 255),
                            outline=(255, 230, 80, 255) if i == pulse_idx else (22, 26, 36, 255), width=max(2, int(3 * S)))
        fit_text_centered(d, fm, bx + pill_w / 2.0, by + 32 * S, stxt, "condensed", int(18 * S), pill_w - 22 * S, (255, 255, 255, 255))
        if i < 3:
            d.line([(bx + pill_w + 2 * S, by + 32 * S), (bx + pill_w + gap_w - 6 * S, by + 32 * S)], fill=(24, 30, 46, 255), width=max(3, int(5 * S)))
            d.polygon([(bx + pill_w + gap_w - 1 * S, by + 32 * S), (bx + pill_w + gap_w - 11 * S, by + 24 * S), (bx + pill_w + gap_w - 11 * S, by + 40 * S)], fill=(24, 30, 46, 255))

    draw_bobblehead(base, fm, 102 * S, 518 * S, scale=0.92 * S, bob_angle=-5 + 5 * math.sin(t_rel * 4),
                    mood="serious", variant="keynes", point_dir="right", wave_phase=t_rel * 2.5)
    draw_bobblehead(base, fm, 1178 * S, 518 * S, scale=0.92 * S, bob_angle=6 + 5 * math.cos(t_rel * 5),
                    mood="shocked" if t_rel > 15 else "neutral", variant="ledger", prop="cash", wave_phase=t_rel * 3)
    return base


def render_scene4(assets, t):
    W, H = assets.W, assets.H
    S = W / 1280.0
    fm = assets.fm
    t_rel = t - 64.0  # [0..32]

    base = assets.bg_s4_indigo.copy()
    base = draw_shadow_box(base, (60 * S, 24 * S, 1220 * S, 88 * S), int(14 * S), fill=(30, 45, 85, 55), offset=(4 * S, 7 * S), blur=int(12 * S))
    d = ImageDraw.Draw(base)
    d.rounded_rectangle([60 * S, 24 * S, 1220 * S, 88 * S], radius=int(14 * S), fill=(24, 34, 58, 255), outline=(16, 20, 34, 255), width=max(2, int(3 * S)))
    fit_text_centered(d, fm, W / 2.0, 56 * S, "IRVING FISHER'S DEBT-DEFLATION TRAP (1933)", "display", int(32 * S), 1100 * S, (255, 214, 72, 255))

    # Left Card: Interlocking Gears
    base = draw_shadow_box(base, (68 * S, 106 * S, 420 * S, 396 * S), int(18 * S), fill=(30, 45, 85, 50), offset=(6 * S, 8 * S), blur=int(14 * S))
    d = ImageDraw.Draw(base)
    d.rounded_rectangle([68 * S, 106 * S, 420 * S, 396 * S], radius=int(18 * S), fill=(255, 255, 255, 255), outline=(30, 38, 58, 255), width=max(2, int(3 * S)))
    fit_text_centered(d, fm, 244 * S, 130 * S, "THE DOOM LOOP", "display", int(21 * S), 300 * S, (22, 30, 52, 255))
    ang1 = t_rel * 0.9
    draw_gear(d, 176 * S, 225 * S, 58 * S, 44 * S, 12, ang1, (238, 36, 68, 255), (22, 26, 38, 255), (255, 200, 208, 255), S=S)
    draw_gear(d, 286 * S, 268 * S, 45 * S, 34 * S, 10, -ang1 * 1.2 + 0.3, (245, 178, 35, 255), (22, 26, 38, 255), (255, 242, 195, 255), S=S)
    d.rounded_rectangle([88 * S, 338 * S, 234 * S, 376 * S], radius=int(10 * S), fill=(238, 36, 68, 255))
    fit_text_centered(d, fm, 161 * S, 357 * S, "1. PRICES FALL", "condensed", int(16 * S), 130 * S, (255, 255, 255, 255))
    d.rounded_rectangle([248 * S, 338 * S, 400 * S, 376 * S], radius=int(10 * S), fill=(245, 165, 25, 255))
    fit_text_centered(d, fm, 324 * S, 357 * S, "2. DEBT SWELLS", "condensed", int(16 * S), 134 * S, (22, 26, 38, 255))

    # Right Card: Dynamic Physics Balance Scale!
    base = draw_shadow_box(base, (446 * S, 106 * S, 1078 * S, 582 * S), int(18 * S), fill=(30, 45, 85, 55), offset=(8 * S, 10 * S), blur=int(16 * S))
    d = ImageDraw.Draw(base)
    d.rounded_rectangle([446 * S, 106 * S, 1078 * S, 582 * S], radius=int(18 * S), fill=(255, 255, 255, 255), outline=(30, 38, 58, 255), width=max(2, int(3 * S)))

    tilt_p = ease_out_back(clamp((t_rel - 8.5) / 3.5), s=1.2)
    beam_ang = 0.25 * tilt_p + 0.02 * math.sin(t_rel * 3.5) * tilt_p
    piv_x, piv_y = 762 * S, 215 * S
    arm_len = 186 * S
    lx, ly = piv_x - arm_len * math.cos(beam_ang), piv_y - arm_len * math.sin(beam_ang)
    rx, ry = piv_x + arm_len * math.cos(beam_ang), piv_y + arm_len * math.sin(beam_ang)

    d.rectangle([piv_x - 12 * S, piv_y, piv_x + 12 * S, 525 * S], fill=(224, 172, 42, 255), outline=(22, 28, 42, 255), width=max(2, int(3 * S)))
    d.rounded_rectangle([piv_x - 90 * S, 515 * S, piv_x + 90 * S, 545 * S], radius=int(10 * S), fill=(195, 145, 32, 255), outline=(22, 28, 42, 255), width=max(2, int(3 * S)))
    d.line([(lx, ly), (rx, ry)], fill=(235, 185, 48, 255), width=max(6, int(14 * S)))
    d.ellipse([piv_x - 18 * S, piv_y - 18 * S, piv_x + 18 * S, piv_y + 18 * S], fill=(255, 215, 68, 255), outline=(22, 28, 42, 255), width=max(2, int(3 * S)))

    # Left Pan: Shrinking Cash Coins
    d.line([(lx, ly), (lx - 55 * S, ly + 115 * S)], fill=(120, 135, 160, 255), width=max(2, int(3 * S)))
    d.line([(lx, ly), (lx + 55 * S, ly + 115 * S)], fill=(120, 135, 160, 255), width=max(2, int(3 * S)))
    d.chord([lx - 75 * S, ly + 104 * S, lx + 75 * S, ly + 138 * S], 0, 180, fill=(224, 172, 42, 255), outline=(22, 28, 42, 255), width=max(2, int(3 * S)))
    n_coins = max(2, int(round(5 - 2 * tilt_p)))
    for ci in range(n_coins):
        d.ellipse([lx - 36 * S, ly + (90 - ci * 13) * S, lx + 36 * S, ly + (110 - ci * 13) * S],
                  fill=(0, 210, 110, 255), outline=(22, 28, 42, 255), width=max(1, int(2 * S)))
    wage_drop = int(round(-25 * tilt_p))
    fit_text_centered(d, fm, lx, ly + 158 * S, f"PRICES & PAY ({wage_drop}%)", "condensed", int(19 * S), 200 * S, (0, 155, 78, 255))

    # Right Pan: Fixed $100K Debt swelling to 133% Real Burden!
    d.line([(rx, ry), (rx - 78 * S, ry + 125 * S)], fill=(120, 135, 160, 255), width=max(2, int(4 * S)))
    d.line([(rx, ry), (rx + 78 * S, ry + 125 * S)], fill=(120, 135, 160, 255), width=max(2, int(4 * S)))
    d.chord([rx - 100 * S, ry + 112 * S, rx + 100 * S, ry + 150 * S], 0, 180, fill=(224, 172, 42, 255), outline=(22, 28, 42, 255), width=max(2, int(3 * S)))
    bw_scale = 1.0 + 0.14 * tilt_p
    d.rounded_rectangle([rx - 92 * S * bw_scale, ry + 22 * S, rx + 92 * S * bw_scale, ry + 122 * S],
                        radius=int(12 * S), fill=(235, 32, 64, 255), outline=(22, 28, 42, 255), width=max(2, int(3 * S)))
    fit_text_centered(d, fm, rx, ry + 54 * S, "$100K DEBT", "display", int(24 * S), 160 * S, (255, 255, 255, 255))
    burden = int(round(100 + 33 * tilt_p))
    fit_text_centered(d, fm, rx, ry + 92 * S, f"{burden}% REAL BURDEN!", "condensed", int(18 * S), 165 * S, (255, 228, 95, 255))

    draw_bobblehead(base, fm, 148 * S, 522 * S, scale=0.94 * S, bob_angle=4 + 3 * math.sin(t_rel * 3),
                    mood="serious", variant="fisher", point_dir="right", wave_phase=t_rel * 2)
    draw_bobblehead(base, fm, 1175 * S, 522 * S, scale=0.96 * S, bob_angle=-10 + 7 * spring_bobble(t_rel - 8.5, decay=0.8),
                    mood="shocked" if tilt_p > 0.3 else "neutral", variant="ledger")
    return base


def render_scene5(assets, t):
    W, H = assets.W, assets.H
    S = W / 1280.0
    fm = assets.fm
    t_rel = t - 96.0  # [0..32]

    base = assets.bg_s5_chart.copy()
    base = draw_shadow_box(base, (60 * S, 22 * S, 1220 * S, 84 * S), int(14 * S), fill=(25, 38, 68, 50), offset=(4 * S, 6 * S), blur=int(10 * S))
    d = ImageDraw.Draw(base)
    d.rounded_rectangle([60 * S, 22 * S, 1220 * S, 84 * S], radius=int(14 * S), fill=(22, 32, 56, 255))
    fit_text_centered(d, fm, W / 2.0, 53 * S, "THREE CRASHES. TWO TOTALLY DIFFERENT ECONOMIES.", "display", int(30 * S), 1100 * S, (255, 255, 255, 255))

    cx0, cy0, cx1, cy1 = 210 * S, 108 * S, 1214 * S, 595 * S
    base = draw_shadow_box(base, (cx0, cy0, cx1, cy1), int(18 * S), fill=(25, 40, 75, 60), offset=(8 * S, 12 * S), blur=int(18 * S))
    d = ImageDraw.Draw(base)
    d.rounded_rectangle([cx0, cy0, cx1, cy1], radius=int(18 * S), fill=(255, 255, 255, 255), outline=(195, 208, 228, 255), width=max(2, int(3 * S)))

    gx0, gy0, gx1 = cx0 + 76 * S, cy0 + 44 * S, cx1 - 38 * S
    for pct, py_off in [("0%", 0), ("-20%", 104), ("-40%", 208), ("-60%", 312)]:
        yy = gy0 + py_off * S
        d.line([(gx0, yy), (gx1, yy)], fill=(224, 230, 242, 255) if pct != "0%" else (140, 155, 180, 255), width=max(1, int(2 * S)))
        d.text((cx0 + 24 * S, yy - 10 * S), pct, font=fm.get("condensed", 17 * S), fill=(80, 95, 120, 255))

    xs = np.linspace(gx0 + 10 * S, gx1 - 10 * S, 10)
    c_1930 = [0, -4, -9, -14, -19, -23, -25, -24, -21, -15]
    c_2008 = [0, -6, -12, -26, -48, -61, -54, -42, -36, -34]
    c_2014 = [0, -3, -8, -19, -31, -42, -38, -46, -52, -38]
    y_per_pct = 5.20

    def draw_prog_curve(series, col, prog, node_idx, callout_pos, callout_txt):
        if prog <= 0.01:
            return None
        max_f = prog * (len(series) - 1)
        k_full = int(max_f)
        frac = max_f - k_full
        pts = [(float(xs[i]), float(gy0 - series[i] * y_per_pct * S)) for i in range(k_full + 1)]
        if k_full + 1 < len(series):
            x_ip = xs[k_full] + frac * (xs[k_full + 1] - xs[k_full])
            v_ip = series[k_full] + frac * (series[k_full + 1] - series[k_full])
            pts.append((float(x_ip), float(gy0 - v_ip * y_per_pct * S)))
        if len(pts) >= 2:
            fill_ov = alpha_layer(base)
            ImageDraw.Draw(fill_ov).polygon([(pts[0][0], gy0)] + pts + [(pts[-1][0], gy0)], fill=(*col, 11))
            base.alpha_composite(fill_ov)
            dd = ImageDraw.Draw(base)
            dd.line(pts, fill=(*col, 255), width=max(3, int(6 * S)), joint="curve")
            lx_p, ly_p = pts[-1]
            dd.ellipse([lx_p - 6 * S, ly_p - 6 * S, lx_p + 6 * S, ly_p + 6 * S], fill=(*col, 255), outline=(255, 255, 255, 255), width=max(1, int(2 * S)))
            if k_full >= node_idx:
                nx, ny = float(xs[node_idx]), float(gy0 - series[node_idx] * y_per_pct * S)
                dd.ellipse([nx - 9 * S, ny - 9 * S, nx + 9 * S, ny + 9 * S], fill=(*col, 255), outline=(255, 255, 255, 255), width=max(2, int(3 * S)))
                bx, by = callout_pos[0] * S, callout_pos[1] * S
                dd.line([(nx, ny), (bx + 125 * S, by + 18 * S)], fill=(*col, 200), width=max(2, int(3 * S)))
                dd.rounded_rectangle([bx, by, bx + 250 * S, by + 38 * S], radius=int(10 * S), fill=(*col, 255), outline=(255, 255, 255, 255), width=max(1, int(2 * S)))
                fit_text_centered(dd, fm, bx + 125 * S, by + 19 * S, callout_txt, "condensed", int(17 * S), 232 * S, (255, 255, 255, 255))
        return pts[-1]

    p1 = ease_out_cubic(clamp((t_rel - 1.5) / 6.0))
    p2 = ease_out_cubic(clamp((t_rel - 8.0) / 7.0))
    p3 = ease_out_cubic(clamp((t_rel - 16.0) / 7.0))
    draw_prog_curve(c_1930, (235, 152, 18), p1, 6, (gx0 / S + 430, gy0 / S + 18), "1930-33 CPI: -25% DEFLATION")
    last_2008 = draw_prog_curve(c_2008, (235, 32, 64), p2, 5, (gx0 / S + 225, gy0 / S + 375), "2008 CRASH: -61% DEMAND!")
    draw_prog_curve(c_2014, (0, 178, 92), p3, 8, (gx1 / S - 265, gy0 / S + 375), "2014-16 SHALE: -52% (+GDP!)")

    draw_bobblehead(base, fm, 108 * S, 515 * S, scale=0.92 * S, bob_angle=5 + 4 * math.sin(t_rel * 3),
                    mood="cheer", variant="ledger", point_dir="right", prop="laser", wave_phase=t_rel * 2.5)
    if last_2008 is not None:
        ov_l = alpha_layer(base)
        ImageDraw.Draw(ov_l).line([(174 * S, 464 * S), last_2008], fill=(0, 225, 125, 115), width=max(2, int(3 * S)))
        base = Image.alpha_composite(base, ov_l)
    return base


def render_scene6(assets, t):
    W, H = assets.W, assets.H
    S = W / 1280.0
    fm = assets.fm
    t_rel = t - 128.0  # [0..22]

    base = assets.bg_s6_emerald.copy()
    base = draw_shadow_box(base, (60 * S, 24 * S, 1220 * S, 88 * S), int(14 * S), fill=(15, 65, 55, 45), offset=(4 * S, 6 * S), blur=int(10 * S))
    d = ImageDraw.Draw(base)
    d.rounded_rectangle([60 * S, 24 * S, 1220 * S, 88 * S], radius=int(14 * S), fill=(18, 36, 54, 255))
    fit_text_centered(d, fm, W / 2.0, 56 * S, "WHY CENTRAL BANKS TARGET +2.0% INFLATION", "display", int(32 * S), 1100 * S, (255, 255, 255, 255))

    # Left Card: Speedometer Gauge
    base = draw_shadow_box(base, (64 * S, 118 * S, 648 * S, 590 * S), int(18 * S), fill=(15, 65, 55, 55), offset=(8 * S, 10 * S), blur=int(16 * S))
    d = ImageDraw.Draw(base)
    d.rounded_rectangle([64 * S, 118 * S, 648 * S, 590 * S], radius=int(18 * S), fill=(255, 255, 255, 255), outline=(185, 215, 210, 255), width=max(2, int(3 * S)))
    gcx, gcy, gr = 356 * S, 395 * S, 185 * S
    d.arc([gcx - gr, gcy - gr, gcx + gr, gcy + gr], 180, 234, fill=(38, 172, 240, 255), width=max(12, int(32 * S)))
    d.arc([gcx - gr, gcy - gr, gcx + gr, gcy + gr], 238, 294, fill=(0, 200, 102, 255), width=max(12, int(32 * S)))
    d.arc([gcx - gr, gcy - gr, gcx + gr, gcy + gr], 298, 360, fill=(235, 36, 68, 255), width=max(12, int(32 * S)))

    sweep = ease_out_back(clamp((t_rel - 1.2) / 3.5), s=1.1)
    ang = math.radians(195 + sweep * 71 + 2.0 * math.sin(t_rel * 2.5) * sweep)
    nx, ny = gcx + (gr - 30 * S) * math.cos(ang), gcy + (gr - 30 * S) * math.sin(ang)
    d.line([(gcx, gcy), (nx, ny)], fill=(26, 36, 56, 255), width=max(4, int(10 * S)))
    d.ellipse([gcx - 17 * S, gcy - 17 * S, gcx + 17 * S, gcy + 17 * S], fill=(255, 205, 52, 255), outline=(22, 30, 48, 255), width=max(2, int(4 * S)))
    d.text((gcx - gr - 48 * S, gcy + 18 * S), "DEFLATION\n< 0%", font=fm.get("condensed", 16 * S), fill=(18, 130, 195, 255))
    d.text((gcx + gr - 22 * S, gcy + 18 * S), "OVERHEAT\n> 5%", font=fm.get("condensed", 16 * S), fill=(215, 26, 56, 255))
    fit_text_centered(d, fm, gcx, gcy + 58 * S, "+2.0% SWEET SPOT", "display", int(28 * S), 380 * S, (0, 160, 82, 255))

    # Right End Card (Crisp Ivory Card with Dark Navy Header + Sir Ledger in Spotlight!)
    base = draw_shadow_box(base, (682 * S, 118 * S, 1216 * S, 590 * S), int(18 * S), fill=(15, 65, 55, 60), offset=(8 * S, 10 * S), blur=int(16 * S))
    d = ImageDraw.Draw(base)
    d.rounded_rectangle([682 * S, 118 * S, 1216 * S, 590 * S], radius=int(18 * S), fill=(255, 255, 255, 255), outline=(0, 195, 105, 255), width=max(2, int(3 * S)))
    d.rounded_rectangle([682 * S, 118 * S, 1216 * S, 248 * S], radius=int(18 * S), fill=(22, 34, 58, 255))
    d.rectangle([682 * S, 224 * S, 1216 * S, 248 * S], fill=(22, 34, 58, 255))
    fit_text_centered(d, fm, 949 * S, 144 * S, "THE GOLDEN RULE:", "condensed", int(18 * S), 420 * S, (255, 216, 78, 255))
    fit_text_centered(d, fm, 949 * S, 178 * S, "Cheap oil is a gift...", "display", int(28 * S), 460 * S, (0, 238, 130, 255))
    fit_text_centered(d, fm, 949 * S, 218 * S, "...unless DEMAND died.", "display", int(28 * S), 460 * S, (255, 78, 104, 255))

    d.ellipse([869 * S, 268 * S, 1029 * S, 428 * S], fill=(236, 248, 244, 255), outline=(195, 228, 218, 255), width=max(1, int(2 * S)))
    hat_tip = 9.0 * max(0.0, math.sin((t_rel - 5.0) * 1.8)) if t_rel > 5.0 else 0.0
    draw_bobblehead(base, fm, 949 * S, 368 * S, scale=0.82 * S, bob_angle=-5 + 4 * math.sin(t_rel * 3),
                    mood="cheer", variant="ledger", hat_tip=hat_tip, wave_phase=t_rel * 2.5)

    pulse = 1.0 + 0.03 * math.sin(t_rel * 5.0)
    bw, bh = 378 * S * pulse, 64 * S * pulse
    bx0, by0 = 949 * S - bw / 2.0, 526 * S - bh / 2.0
    d = ImageDraw.Draw(base)
    d.rounded_rectangle([bx0, by0, bx0 + bw, by0 + bh], radius=int(32 * S), fill=(242, 34, 68, 255), outline=(22, 28, 44, 255), width=max(2, int(3 * S)))
    fit_text_centered(d, fm, 949 * S, 526 * S, "SUBSCRIBE  •  NEXT EPISODE", "display", int(21 * S * pulse), bw - 28 * S, (255, 255, 255, 255))

    if t_rel > 10.0:
        base = render_snow_overlay(base, assets, t)
    return base


# ==============================================================================
# 7. MASTER TIMELINE & PROCEDURAL STEREO SOUNDTRACK + SFX
# ==============================================================================
def render_frame(t, assets):
    W, H = assets.W, assets.H
    fm = assets.fm
    if t < 16.0:
        frame = render_scene1(assets, t)
    elif t < 36.0:
        frame = render_scene2(assets, t)
    elif t < 64.0:
        frame = render_scene3(assets, t)
        if t < 36.8:
            prev = render_scene2(assets, 35.9)
            frame = Image.blend(prev, frame, ease_in_out_cubic((t - 36.0) / 0.8))
    elif t < 96.0:
        frame = render_scene4(assets, t)
        if t < 64.8:
            prev = render_scene3(assets, 63.9)
            frame = Image.blend(prev, frame, ease_in_out_cubic((t - 64.0) / 0.8))
    elif t < 128.0:
        frame = render_scene5(assets, t)
        if t < 96.8:
            prev = render_scene4(assets, 95.9)
            frame = Image.blend(prev, frame, ease_in_out_cubic((t - 96.0) / 0.8))
    else:
        frame = render_scene6(assets, t)
        if t < 128.8:
            prev = render_scene5(assets, 127.9)
            frame = Image.blend(prev, frame, ease_in_out_cubic((t - 128.0) / 0.8))

    if t < 0.6:
        black = Image.new("RGBA", (W, H), (14, 20, 36, 255))
        frame = Image.blend(black, frame, ease_out_cubic(t / 0.6))
    elif t > TOTAL_DURATION - 1.0:
        black = Image.new("RGBA", (W, H), (14, 20, 36, 255))
        frame = Image.blend(frame, black, ease_in_out_cubic((t - (TOTAL_DURATION - 1.0)) / 1.0))

    frame = draw_subtitle(frame, fm, t, W, H)
    return frame.convert("RGB")


def build_audio_track(wav_path, duration=TOTAL_DURATION, sr=44100):
    """Synthesizes a 44.1 kHz stereo documentary soundtrack + bounds-safe SFX."""
    n = int(round(duration * sr))
    t = np.linspace(0, duration, n, endpoint=False, dtype=np.float32)

    chords = [
        (220.00, 261.63, 329.63),  # Am
        (174.61, 220.00, 261.63),  # F
        (130.81, 196.00, 261.63),  # C
        (196.00, 246.94, 293.66),  # G
    ]
    pad = np.zeros(n, dtype=np.float32)
    chord_len = 4.0
    for idx in range(int(duration / chord_len) + 1):
        i0 = int(idx * chord_len * sr)
        i1 = min(n, int((idx + 1) * chord_len * sr))
        if i0 >= n or i1 <= i0:
            break
        seg_t = t[i0:i1] - idx * chord_len
        env = np.maximum(0.0, np.sin(math.pi * np.clip(seg_t / chord_len, 0.0, 1.0))) ** 0.45
        freqs = chords[idx % 4]
        sig = sum(
            np.sin(2.0 * math.pi * f * seg_t) * 0.24 + np.sin(2.0 * math.pi * (f * 0.5) * seg_t) * 0.18
            for f in freqs
        )
        pad[i0:i1] += sig * env * 0.22

    # Soft documentary bass pulse (every 0.6s)
    pulse = np.zeros(n, dtype=np.float32)
    for beat_t in np.arange(0.5, max(0.5, duration - 1.0), 0.6):
        b0 = int(beat_t * sr)
        blen = min(int(0.18 * sr), n - b0)
        if blen > 0:
            bt = np.linspace(0, blen / sr, blen, endpoint=False, dtype=np.float32)
            kick = np.sin(2 * math.pi * (95.0 * np.exp(-bt * 18.0) + 42.0) * bt) * np.exp(-bt * 16.0)
            pulse[b0:b0 + blen] += kick * 0.24

    # Subtle winter wind ambience in Scene 1 (0..16s) & Outro snow (138..150s)
    white = np.random.default_rng(77).normal(0, 1, n).astype(np.float32)
    wind = np.convolve(white, np.ones(140, dtype=np.float32) / 140.0, mode="same")
    w_env = np.where(t < 16.5, 0.14 * np.clip(1.0 - np.maximum(0.0, t - 14.5) / 2.0, 0.0, 1.0), 0.0)
    w_env += np.where(t > 138.0, 0.10 * np.clip((t - 138.0) / 3.0, 0.0, 1.0), 0.0)

    sfx = np.zeros(n, dtype=np.float32)

    def add_blip(at_t, freq, dur=0.12, amp=0.18):
        i0 = int(at_t * sr)
        if i0 < 0 or i0 >= n:
            return
        bl = min(int(dur * sr), n - i0)
        if bl > 0:
            bt = np.linspace(0, bl / sr, bl, endpoint=False, dtype=np.float32)
            sfx[i0:i0 + bl] += np.sin(2 * math.pi * freq * bt) * np.exp(-bt * 24.0) * amp

    # LED drop ticks (Scene 1)
    for pt in np.arange(2.5, 12.0, 0.65):
        add_blip(pt, 980.0 - (pt - 2.5) * 45.0, 0.08, 0.12)

    # Zoom-out whoosh (t=16.0s, bounds-safe!)
    w0, wl = int(16.0 * sr), int(1.6 * sr)
    if w0 < n:
        m = min(wl, n - w0)
        wt = np.linspace(0, m / sr, m, endpoint=False, dtype=np.float32)
        noise = np.random.default_rng(5).normal(0, 1, m).astype(np.float32)
        whoosh_env = np.maximum(0.0, np.sin(math.pi * wt / 1.6)) ** 1.5
        sfx[w0:w0 + m] += np.convolve(noise, np.ones(64, dtype=np.float32) / 64.0, mode="same") * whoosh_env * 0.28

    # Calendar month thuds
    for mt in [19.2, 21.1, 23.0, 24.9, 26.8, 28.7]:
        add_blip(mt, 140.0, 0.22, 0.28)
        add_blip(mt, 520.0, 0.09, 0.14)

    # Scale slam & Chart chimes & Finale bell
    add_blip(72.5, 95.0, 0.35, 0.35)
    for ct in [98.0, 104.5, 112.5]:
        add_blip(ct, 660.0, 0.22, 0.18)
    add_blip(130.5, 880.0, 0.75, 0.25)
    add_blip(130.55, 1318.5, 0.85, 0.18)

    fade = np.clip(t / 0.6, 0.0, 1.0) * np.clip((duration - t) / 1.2, 0.0, 1.0)
    mix_l = np.tanh((pad + pulse + wind * w_env + sfx * 0.9) * fade * 0.95) * 0.90
    mix_r = np.tanh((pad * 0.96 + pulse + wind * w_env + np.roll(sfx, 220) * 0.9) * fade * 0.95) * 0.90
    stereo = np.stack([mix_l, mix_r], axis=1)
    pcm = (np.clip(stereo, -0.98, 0.98) * 32767.0).astype(np.int16)

    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


# ==============================================================================
# 8. MULTIPROCESSING RENDER DRIVER + DIRECT FFMPEG PIPING
# ==============================================================================
_WORKER_ASSETS = None


def _init_worker(w, h, font_cache):
    global _WORKER_ASSETS
    cv2.setNumThreads(1)
    fm = FontManager(cache_dir=font_cache, download=False)
    _WORKER_ASSETS = SceneAssets(w, h, fm)


def _render_job(args):
    idx, t = args
    rgb = render_frame(t, _WORKER_ASSETS)
    return idx, np.array(rgb, dtype=np.uint8).tobytes()


def render_video(
    out_path, width=1920, height=1080, fps=30,
    t_start=0.0, t_end=TOTAL_DURATION, workers=None, offline=False
):
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required on PATH to encode MP4 output.")
    t_wall = time.time()
    font_cache = "./fonts_cache"
    FontManager(cache_dir=font_cache, download=not offline)

    clip_dur = max(0.1, t_end - t_start)
    wav_path = out_path + ".tmp.wav"
    log_path = out_path + ".ffmpeg.log"
    print(f"[1/3] Synthesizing {clip_dur:.1f}s stereo score & SFX -> {wav_path}")
    build_audio_track(wav_path, duration=max(TOTAL_DURATION, t_end))

    total_frames = int(round(clip_dur * fps))
    n_workers = workers or min(8, max(1, cpu_count() or 4))
    print(f"[2/3] Rendering {total_frames} frames ({width}x{height} @ {fps}fps) across {n_workers} workers...")

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-ss", f"{t_start:.3f}", "-t", f"{clip_dur:.3f}", "-i", wav_path,
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out_path,
    ]
    log_f = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log_f)

    jobs = [(i, t_start + i / float(fps)) for i in range(total_frames)]
    with Pool(processes=n_workers, initializer=_init_worker, initargs=(width, height, font_cache)) as pool:
        for idx, raw_bytes in pool.imap(_render_job, jobs, chunksize=8):
            proc.stdin.write(raw_bytes)
            if (idx + 1) % max(1, fps * 5) == 0 or (idx + 1) == total_frames:
                elapsed = time.time() - t_wall
                print(f"   Progress: {idx + 1}/{total_frames} frames ({100*(idx+1)/total_frames:5.1f}%) in {elapsed:.1f}s")

    proc.stdin.close()
    ret = proc.wait()
    log_f.close()
    if ret != 0:
        with open(log_path, "r", errors="ignore") as lf:
            err = lf.read()
        raise RuntimeError(f"ffmpeg failed (exit {ret}):\n{err}")

    for tmpf in (wav_path, log_path):
        if os.path.exists(tmpf):
            os.remove(tmpf)
    print(f"[3/3] DONE! Video saved to {out_path} in {time.time() - t_wall:.1f}s")


def main():
    ap = argparse.ArgumentParser(description="Viral Financial History YouTube Video Generator (150s)")
    ap.add_argument("--out", default="why_cheap_gas_terrifies_economists.mp4", help="Output MP4 path")
    ap.add_argument("--res", default="1080p", choices=["720p", "1080p"], help="Resolution preset (default 1080p)")
    ap.add_argument("--fps", type=int, default=30, help="Frames per second (default 30)")
    ap.add_argument("--duration", type=float, default=TOTAL_DURATION, help="Total duration in seconds (default 150.0)")
    ap.add_argument("--clip", nargs=2, type=float, metavar=("START", "END"), help="Render partial clip [START END]")
    ap.add_argument("--keyframes", action="store_true", help="Export 7 PNG keyframes into ./preview_frames/")
    ap.add_argument("--workers", type=int, default=None, help="Number of worker processes")
    ap.add_argument("--offline", action="store_true", help="Skip downloading Google Fonts")
    args = ap.parse_args()

    W, H = (1920, 1080) if args.res == "1080p" else (1280, 720)

    if args.keyframes:
        os.makedirs("preview_frames", exist_ok=True)
        fm = FontManager(cache_dir="./fonts_cache", download=not args.offline)
        assets = SceneAssets(W, H, fm)
        for name, ts in [
            ("01_snow_gas_station", 8.5),
            ("02_mid_zoom_polaroid", 17.1),
            ("03_2008_calendar", 31.0),
            ("04_keynes_paradox", 56.0),
            ("05_fisher_debt_scale", 82.0),
            ("06_100yr_chart_theater", 120.0),
            ("07_sweet_spot_outro", 140.0),
        ]:
            im = render_frame(ts, assets)
            out_png = os.path.join("preview_frames", f"{name}.png")
            im.save(out_png)
            print("Saved", out_png)
    elif args.clip:
        render_video(args.out, width=W, height=H, fps=args.fps, t_start=args.clip[0], t_end=args.clip[1],
                     workers=args.workers, offline=args.offline)
    else:
        render_video(args.out, width=W, height=H, fps=args.fps, t_start=0.0, t_end=args.duration,
                     workers=args.workers, offline=args.offline)


if __name__ == "__main__":
    main()
