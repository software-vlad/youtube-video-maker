#!/usr/bin/env python3
"""
MINIMIZATION JAZZ: Why Jerry Garcia Was the Ultimate Soloist
=============================================================
Pro OpenCV + Pillow + NumPy Music Theory Motion-Graphics Generator.

Features:
  - Automatically downloads custom Google Fonts (Syne, Space Grotesk, JetBrains Mono)
    into ./fonts_cache/ when run on your machine (with GitHub + OS font fallbacks).
  - 4-layer compositing engine (cosmic/Giza backdrop, translucent UI cards,
    quarter-res multi-pass additive neon bloom, crisp anti-aliased OpenCV vectors,
    and auto-fitted Pillow typography).
  - Synthesizes a frame-locked 44.1 kHz stereo audio track demonstrating flat-scale
    noodling vs. 1-3-5 gravity vs. Jerry's "Deal" in Giza (9/16/78): 1 pitch (A5)
    struck 32 times while 8 shifting chords transform its harmonic role.
  - Auto-muxes video + audio into a YouTube-ready MP4 if ffmpeg is installed
    (otherwise saves MP4 + synced WAV cleanly).

Usage:
  python minimization_jazz_animator.py              # Full 1920x1080 @ 60fps MP4
  python minimization_jazz_animator.py --preview    # Fast 1280x720 @ 30fps test MP4
  python minimization_jazz_animator.py --keyframes  # Render PNG keyframes + storyboard only
"""

import argparse
import math
import os
import re
import shutil
import subprocess
import time
import urllib.request
import wave

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Canvas reference coordinates are authored at 1920x1080
W, H = 1920, 1080
TOTAL_DURATION = 62.0

# Color Palette (RGB)
BG_TOP    = np.array([8, 10, 22], dtype=np.float32)
BG_BOT    = np.array([17, 15, 38], dtype=np.float32)
GOLD      = (255, 209, 102)
AMBER     = (255, 159, 28)
CYAN      = (0, 245, 212)
MAGENTA   = (255, 77, 141)
VIOLET    = (178, 118, 255)
SKY       = (76, 201, 240)
CORAL     = (255, 89, 94)
MINT      = (110, 231, 183)
IVORY     = (248, 250, 252)
SLATE     = (156, 170, 194)
DIM_SLATE = (92, 106, 132)

# "Deal" (Giza, Egypt 9/16/78) — Exact 8-chord cycle & role of single held pitch A5
DEAL_CHORDS = [
    ("A",      ["A", "C#", "E"],        "1  (Root)",       "Home Base",        GOLD,    4),
    ("C#7",    ["C#", "F", "G#", "B"],  "b13 (Alt #5)",    "Jazz Friction",    MAGENTA, 4),
    ("F#m",    ["F#", "A", "C#"],       "b3 (Min 3rd)",    "Soulful Shadow",   CYAN,    4),
    ("F#m/E",  ["E", "F#", "A", "C#"],  "11 (Sus 4th)",    "Suspended Float",  SKY,     4),
    ("D7",     ["D", "F#", "A", "C"],   "5  (Perf 5th)",   "Blues Lift",       MINT,    4),
    ("D#dim7", ["D#", "F#", "A", "C"],  "b5 (Dim Pivot)",  "Gravity Twist!",   VIOLET,  4),
    ("F#7",    ["F#", "A#", "C#", "E"], "#9 (Blue Note)",  "Hendrix Crunch!",  CORAL,   4),
    ("B7",     ["B", "D#", "F#", "A"],  "b7 (Dom 7th)",    "Magnetic Pull",    AMBER,   4),
]

# ---------------------------------------------------------------------------
# GOOGLE FONTS DOWNLOADER (with GitHub + System Fallbacks)
# ---------------------------------------------------------------------------

GOOGLE_FONT_SPECS = {
    "display": {
        "css_url": "https://fonts.googleapis.com/css2?family=Syne:wght@800&display=swap",
        "filename": "Syne-ExtraBold.ttf",
        "gh_url": "https://raw.githubusercontent.com/google/fonts/main/ofl/syne/Syne%5Bwght%5D.ttf",
        "weight": 800,
    },
    "sans_bold": {
        "css_url": "https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@700&display=swap",
        "filename": "SpaceGrotesk-Bold.ttf",
        "gh_url": "https://raw.githubusercontent.com/google/fonts/main/ofl/spacegrotesk/SpaceGrotesk%5Bwght%5D.ttf",
        "weight": 700,
    },
    "sans_med": {
        "css_url": "https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500&display=swap",
        "filename": "SpaceGrotesk-Medium.ttf",
        "gh_url": "https://raw.githubusercontent.com/google/fonts/main/ofl/spacegrotesk/SpaceGrotesk%5Bwght%5D.ttf",
        "weight": 500,
    },
    "mono_bold": {
        "css_url": "https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@700&display=swap",
        "filename": "JetBrainsMono-Bold.ttf",
        "gh_url": "https://raw.githubusercontent.com/google/fonts/main/ofl/jetbrainsmono/JetBrainsMono%5Bwght%5D.ttf",
        "weight": 700,
    },
    "mono_reg": {
        "css_url": "https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400&display=swap",
        "filename": "JetBrainsMono-Regular.ttf",
        "gh_url": "https://raw.githubusercontent.com/google/fonts/main/ofl/jetbrainsmono/JetBrainsMono%5Bwght%5D.ttf",
        "weight": 400,
    },
}

FONT_PATHS = {}
FONT_WEIGHTS = {k: v["weight"] for k, v in GOOGLE_FONT_SPECS.items()}
_FONT_CACHE = {}

def _find_system_font(is_mono=False, is_bold=False):
    candidates = []
    if is_mono:
        candidates += [
            "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf" if is_bold else "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if is_bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/System/Library/Fonts/Menlo.ttc",
            "/Library/Fonts/Courier New Bold.ttf" if is_bold else "/Library/Fonts/Courier New.ttf",
            "C:\\Windows\\Fonts\\consolab.ttf" if is_bold else "C:\\Windows\\Fonts\\consola.ttf",
        ]
    else:
        candidates += [
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if is_bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if is_bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "C:\\Windows\\Fonts\\arialbd.ttf" if is_bold else "C:\\Windows\\Fonts\\arial.ttf",
        ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None

def _download_bytes(url, ua):
    req = urllib.request.Request(url, headers={"User-Agent": ua})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read()

def ensure_google_fonts(cache_dir="fonts_cache", allow_download=True):
    os.makedirs(cache_dir, exist_ok=True)
    # Non-WOFF2 User-Agent prompts Google Fonts CSS2 API to return direct .ttf URLs
    ttf_ua = "Mozilla/5.0 (Linux; U; Android 4.1.2; en-us; Build/JZO54K) AppleWebKit/534.30 (KHTML, like Gecko) Version/4.0 Mobile Safari/534.30"

    for role, spec in GOOGLE_FONT_SPECS.items():
        local_path = os.path.join(cache_dir, spec["filename"])
        if os.path.exists(local_path) and os.path.getsize(local_path) > 10_000:
            FONT_PATHS[role] = local_path
            continue

        downloaded = False
        if allow_download:
            # Tier 1: Google Fonts CSS2 -> static TTF
            try:
                css_text = _download_bytes(spec["css_url"], ttf_ua).decode("utf-8", errors="ignore")
                urls = re.findall(r"url\((https://fonts\.gstatic\.com/[^)]+\.ttf)\)", css_text)
                if urls:
                    ttf_bytes = _download_bytes(urls[-1], "Mozilla/5.0")
                    with open(local_path, "wb") as f:
                        f.write(ttf_bytes)
                    ImageFont.truetype(local_path, 24)
                    FONT_PATHS[role] = local_path
                    downloaded = True
                    print(f"[Font OK] Downloaded Google Font: {spec['filename']}")
            except Exception:
                pass

            # Tier 2: Direct google/fonts GitHub raw variable TTF
            if not downloaded:
                try:
                    ttf_bytes = _download_bytes(spec["gh_url"], "Mozilla/5.0")
                    with open(local_path, "wb") as f:
                        f.write(ttf_bytes)
                    ImageFont.truetype(local_path, 24)
                    FONT_PATHS[role] = local_path
                    downloaded = True
                    print(f"[Font OK] Downloaded GitHub Google Font: {spec['filename']}")
                except Exception:
                    if os.path.exists(local_path):
                        os.remove(local_path)

        if not downloaded:
            sys_path = _find_system_font(is_mono=("mono" in role), is_bold=("bold" in role or role == "display"))
            FONT_PATHS[role] = sys_path
            print(f"[Font Fallback] Using system font for '{role}': {sys_path}")

def get_font(role, size):
    size = max(10, int(size))
    key = (role, size)
    if key not in _FONT_CACHE:
        path = FONT_PATHS.get(role)
        if path and os.path.exists(path):
            f = ImageFont.truetype(path, size)
            try:
                f.set_variation_by_axes([FONT_WEIGHTS[role]])
            except Exception:
                pass
            _FONT_CACHE[key] = f
        else:
            _FONT_CACHE[key] = ImageFont.load_default()
    return _FONT_CACHE[key]

# ---------------------------------------------------------------------------
# MATH & BACKGROUNDS
# ---------------------------------------------------------------------------

def clamp01(x):
    return max(0.0, min(1.0, float(x)))

def ease_out_cubic(x):
    x = clamp01(x)
    return 1.0 - (1.0 - x) ** 3

def ease_in_out_cubic(x):
    x = clamp01(x)
    return 4 * x * x * x if x < 0.5 else 1 - ((-2 * x + 2) ** 3) / 2

def lerp_color(c1, c2, t):
    t = clamp01(t)
    return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))

def make_base_bg(w=W, h=H, warm_desert=0.0):
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    bg = np.broadcast_to(BG_TOP, (h, w, 3)) * (1 - y[:, :, None]) + np.broadcast_to(BG_BOT, (h, w, 3)) * y[:, :, None]
    bg = bg.copy()
    dx = (x - 0.5) * 1.4
    dy = (y - 0.45)
    dist = np.sqrt(dx * dx + dy * dy)
    spot = np.clip(1.0 - dist * 0.95, 0.0, 1.0)[:, :, None]
    bg += spot * np.array([18, 22, 52], dtype=np.float32)[None, None, :]
    if warm_desert > 0:
        hor = np.exp(-((y - 0.66) ** 2) / (2 * 0.16 ** 2))[:, :, None]
        bg += warm_desert * hor * np.array([76, 30, 52], dtype=np.float32)[None, None, :]
    bg_u8 = np.clip(bg, 0, 255).astype(np.uint8)
    rng = np.random.default_rng(19780916)
    n_stars = 160
    sx = rng.integers(0, w, n_stars)
    sy = rng.integers(0, int(h * 0.8), n_stars)
    sb = rng.uniform(60, 185, n_stars)
    for i in range(n_stars):
        c = int(sb[i])
        cv2.circle(bg_u8, (int(sx[i]), int(sy[i])), 1 if i % 4 else 2, (c, c, min(255, c + 30)), -1, cv2.LINE_AA)
    if warm_desert > 0:
        horizon_y = 775
        pyramids = [
            [(230, horizon_y), (500, 515), (770, horizon_y)],
            [(620, horizon_y), (960, 440), (1300, horizon_y)],
            [(1150, horizon_y), (1430, 540), (1710, horizon_y)],
        ]
        overlay = bg_u8.copy()
        for pts in pyramids:
            arr = np.array(pts, dtype=np.int32)
            cv2.fillPoly(overlay, [arr], (36, 25, 56))
            cv2.polylines(overlay, [arr], True, (180, 130, 78), 2, cv2.LINE_AA)
            apex = pts[1]
            ridge_end = (int(pts[1][0] + (pts[2][0] - pts[1][0]) * 0.25), horizon_y)
            cv2.line(overlay, apex, ridge_end, (115, 82, 70), 1, cv2.LINE_AA)
        cv2.line(overlay, (0, horizon_y), (w, horizon_y), (165, 114, 76), 2, cv2.LINE_AA)
        bg_u8 = cv2.addWeighted(bg_u8, 0.25, overlay, 0.75, 0)
    return bg_u8

# ---------------------------------------------------------------------------
# FAST 4-LAYER COMPOSITOR
# ---------------------------------------------------------------------------

class FrameCanvas:
    def __init__(self, base_bg):
        self.bg = base_bg.copy()
        self.card_overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        self.card_draw = ImageDraw.Draw(self.card_overlay)
        self.has_cards = False
        self.glow = np.zeros((H // 4, W // 4, 3), dtype=np.uint8)
        self.fg = np.zeros((H, W, 3), dtype=np.uint8)
        self.fg_mask = np.zeros((H, W), dtype=np.uint8)
        self.has_fg = False
        self.text_overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        self.text_draw = ImageDraw.Draw(self.text_overlay)

    def draw_card(self, xy, radius, fill=None, outline=None, width=2):
        self.has_cards = True
        self.card_draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)

    def draw_fg_pill(self, xy, radius, fill=None, outline=None, width=2):
        self.text_draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)

    def add_glow_circle(self, cx, cy, r, color, intensity=1.0):
        c = tuple(min(255, max(0, int(v * intensity))) for v in color)
        cv2.circle(self.glow, (int(cx // 4), int(cy // 4)), max(1, int(r // 4)), c, -1, cv2.LINE_AA)

    def add_glow_ring(self, cx, cy, r, color, thickness=4, intensity=1.0):
        c = tuple(min(255, max(0, int(v * intensity))) for v in color)
        cv2.circle(self.glow, (int(cx // 4), int(cy // 4)), max(1, int(r // 4)), c, max(1, int(thickness // 3)), cv2.LINE_AA)

    def add_glow_line(self, p1, p2, color, thickness=6, intensity=1.0):
        c = tuple(min(255, max(0, int(v * intensity))) for v in color)
        cv2.line(self.glow, (int(p1[0] // 4), int(p1[1] // 4)), (int(p2[0] // 4), int(p2[1] // 4)),
                 c, max(1, int(thickness // 3)), cv2.LINE_AA)

    def add_glow_poly(self, pts, color, thickness=6, intensity=1.0, closed=False):
        if len(pts) < 2:
            return
        c = tuple(min(255, max(0, int(v * intensity))) for v in color)
        p_q = (np.asarray(pts, dtype=np.int32) // 4).reshape((-1, 1, 2))
        cv2.polylines(self.glow, [p_q], closed, c, max(1, int(thickness // 3)), cv2.LINE_AA)

    def fg_circle(self, center, radius, color, thickness=-1):
        self.has_fg = True
        pt = (int(center[0]), int(center[1]))
        r = max(1, int(radius))
        cv2.circle(self.fg, pt, r, color, thickness, cv2.LINE_AA)
        cv2.circle(self.fg_mask, pt, r, 255, thickness, cv2.LINE_AA)

    def fg_line(self, p1, p2, color, thickness=2):
        self.has_fg = True
        pt1, pt2 = (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1]))
        cv2.line(self.fg, pt1, pt2, color, thickness, cv2.LINE_AA)
        cv2.line(self.fg_mask, pt1, pt2, 255, thickness, cv2.LINE_AA)

    def fg_poly(self, pts, color, thickness=2, closed=False, fill=False):
        if len(pts) < 2:
            return
        self.has_fg = True
        arr = np.asarray(pts, dtype=np.int32)
        if fill:
            cv2.fillPoly(self.fg, [arr], color)
            cv2.fillPoly(self.fg_mask, [arr], 255)
        else:
            cv2.polylines(self.fg, [arr], closed, color, thickness, cv2.LINE_AA)
            cv2.polylines(self.fg_mask, [arr], closed, 255, thickness, cv2.LINE_AA)

    def fg_rect(self, pt1, pt2, color, thickness=-1):
        self.has_fg = True
        cv2.rectangle(self.fg, pt1, pt2, color, thickness)
        cv2.rectangle(self.fg_mask, pt1, pt2, 255, thickness)

    def draw_text(self, text, pos, role, size, color=IVORY, anchor="lt", alpha=255, max_width=None):
        font = get_font(role, size)
        if max_width is not None:
            cur_sz = size
            while cur_sz > 12:
                bbox = self.text_draw.textbbox((0, 0), text, font=font)
                if (bbox[2] - bbox[0]) <= max_width:
                    break
                cur_sz = max(12, int(cur_sz * 0.92))
                font = get_font(role, cur_sz)
        rgba = (color[0], color[1], color[2], int(alpha))
        self.text_draw.text(pos, text, font=font, fill=rgba, anchor=anchor)

    def draw_hud(self, act_label, t_sec):
        self.draw_card([70, 28, 415, 68], radius=16, fill=(16, 20, 44, 210), outline=(78, 96, 145, 180), width=2)
        self.draw_text(act_label, (92, 48), "mono_bold", 19, CYAN, anchor="lm", max_width=300)
        prog = clamp01(t_sec / TOTAL_DURATION)
        self.draw_card([1420, 38, 1690, 58], radius=10, fill=(20, 24, 50, 210), outline=(65, 78, 118, 160), width=1)
        if prog > 0.01:
            fill_w = max(8, int(266 * prog))
            self.draw_card([1422, 40, 1422 + fill_w, 56], radius=8, fill=GOLD + (240,))
        self.draw_card([1710, 28, 1850, 68], radius=16, fill=(16, 20, 44, 210), outline=(78, 96, 145, 180), width=2)
        self.draw_text(f"{t_sec:05.2f}s", (1780, 48), "mono_bold", 19, IVORY, anchor="mm")

    def composite(self):
        if self.has_cards:
            pil_bg = Image.fromarray(self.bg, mode="RGB")
            pil_bg.paste(self.card_overlay, (0, 0), self.card_overlay)
            frame = np.asarray(pil_bg).copy()
        else:
            frame = self.bg
        if self.glow.max() > 0:
            g1 = cv2.GaussianBlur(self.glow, (0, 0), sigmaX=3.5, sigmaY=3.5)
            g2 = cv2.GaussianBlur(self.glow, (0, 0), sigmaX=10.5, sigmaY=10.5)
            g_sum = cv2.addWeighted(g1, 0.85, g2, 1.0, 0)
            g_full = cv2.resize(g_sum, (W, H), interpolation=cv2.INTER_LINEAR)
            frame = cv2.add(frame, g_full)
        if self.has_fg:
            mask = self.fg_mask > 0
            frame[mask] = self.fg[mask]
        pil_f = Image.fromarray(frame, mode="RGB")
        pil_f.paste(self.text_overlay, (0, 0), self.text_overlay)
        return np.asarray(pil_f)

# ---------------------------------------------------------------------------
# 5-ACT SCENE RENDERERS
# ---------------------------------------------------------------------------

def render_act1_hook(t, base_cosmos):
    c = FrameCanvas(base_cosmos)
    p = ease_out_cubic(t / 1.4)
    cx, cy = W // 2, H // 2
    for k, (rad, col) in enumerate([(230, GOLD), (320, CYAN), (410, MAGENTA), (495, VIOLET)]):
        r_now = rad * (0.35 + 0.65 * p) + 8 * math.sin(t * 2.5 + k)
        pts = []
        for a_deg in range(0, 361, 4):
            ang = math.radians(a_deg)
            harm = 16 * math.sin(ang * (3 + k * 2) + t * (2.2 - k * 0.3)) * p
            rr = r_now + harm
            pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
        c.add_glow_poly(pts, col, thickness=7, intensity=0.85, closed=True)
        c.fg_poly(pts, col, thickness=2, closed=True)

    alpha = int(255 * ease_out_cubic(t / 0.8))
    c.draw_fg_pill([400, 350, 1520, 730], radius=32, fill=(10, 13, 32, 246), outline=(255, 209, 102, 215), width=3)
    c.draw_text("A NEW GENRE OF IMPROVISATION", (cx, 405), "mono_bold", 22, CYAN, anchor="mm", alpha=alpha)
    c.draw_text("MINIMIZATION JAZZ", (cx, 488), "display", 82, GOLD, anchor="mm", alpha=alpha, max_width=1020)
    c.draw_text("Why Jerry Garcia Was the Ultimate Soloist", (cx, 576), "sans_bold", 36, IVORY, anchor="mm", alpha=alpha, max_width=980)
    c.draw_fg_pill([615, 624, 1305, 682], radius=24, fill=(38, 16, 44, 240), outline=MAGENTA + (235,), width=2)
    c.draw_text("FEWER NOTES   x   MAXIMUM HARMONICS", (cx, 653), "mono_bold", 22, MAGENTA, anchor="mm", alpha=alpha, max_width=640)
    c.draw_hud("ACT 01 // THE THESIS", t)
    return c.composite()

def render_act1_split(t, base_cosmos):
    c = FrameCanvas(base_cosmos)
    local_t = t - 3.8
    fade = ease_out_cubic(local_t / 0.6)
    c.draw_text("TWO OPPOSITE SOLOING PHILOSOPHIES", (W // 2, 106), "display", 46, IVORY, anchor="mm", alpha=int(255 * fade), max_width=1400)

    c.draw_card([80, 155, 930, 990], radius=24, fill=(18, 16, 36, 220), outline=(255, 89, 94, 175), width=2)
    c.draw_card([120, 285, 890, 775], radius=18, fill=(10, 12, 26, 230), outline=(75, 82, 115, 140), width=1)
    c.draw_card([990, 155, 1840, 990], radius=24, fill=(13, 21, 44, 220), outline=(0, 245, 212, 185), width=2)
    c.draw_card([1030, 285, 1800, 775], radius=18, fill=(9, 14, 32, 230), outline=(0, 245, 212, 140), width=1)

    c.draw_text("THE SHREDDER TRAP", (505, 205), "sans_bold", 34, CORAL, anchor="mm", max_width=760)
    c.draw_text("Treats all 1-2-3-4-5-6-7 notes equally", (505, 248), "sans_med", 23, SLATE, anchor="mm", max_width=760)
    c.fg_line((165, 530), (845, 530), (75, 84, 116), 3)
    active_idx = int(max(0.0, local_t) * 4.5) % 7
    pts_zig = []
    for i in range(7):
        nx = 190 + i * 105
        ny = 530 - int(85 * math.sin(local_t * 6.5 + i * 1.4))
        pts_zig.append((nx, ny))
        is_act = (i == active_idx)
        col = CORAL if is_act else (130, 140, 168)
        r = 28 if is_act else 22
        if is_act:
            c.add_glow_circle(nx, ny, 50, CORAL, 0.95)
        c.fg_circle((nx, ny), r, col, -1)
        c.fg_circle((nx, ny), r, IVORY, 2)
        c.draw_text(str(i + 1), (nx, ny), "mono_bold", 22, (12, 14, 24), anchor="mm")
        c.draw_text("14%", (nx, 735), "mono_reg", 17, SLATE, anchor="mm")
    c.fg_poly(pts_zig, (210, 96, 108), 2, closed=False)
    c.draw_text("FLAT WEIGHT: NO GRAVITATIONAL CENTER", (505, 325), "mono_bold", 18, CORAL, anchor="mm")
    c.draw_text("NOTES / BAR:  16", (295, 835), "mono_bold", 22, CORAL, anchor="mm")
    c.draw_text("GRAVITY:  0%", (690, 835), "mono_bold", 22, SLATE, anchor="mm")
    c.draw_text("Result: Fast motion, low harmonic tension", (505, 915), "sans_med", 22, SLATE, anchor="mm", max_width=760)

    c.draw_text("MINIMIZATION JAZZ (DEAD)", (1415, 205), "sans_bold", 34, CYAN, anchor="mm", max_width=760)
    c.draw_text("1 - 3 - 5 chord tones act as gravity wells", (1415, 248), "sans_med", 23, SLATE, anchor="mm", max_width=760)
    anchors = [(1155, 530, "1", "ROOT", GOLD, 44), (1415, 470, "3", "COLOR", CYAN, 38), (1675, 530, "5", "SPINE", MAGENTA, 38)]
    for ax, ay, deg, lbl, col, r in anchors:
        for rr in [r + 22, r + 48]:
            c.add_glow_ring(ax, ay, rr + 5 * math.sin(local_t * 3), col, 4, 0.55)
            c.fg_circle((ax, ay), int(rr), lerp_color(col, (16, 22, 46), 0.45), 1)
        c.add_glow_circle(ax, ay, r + 16, col, 1.0)
        c.fg_circle((ax, ay), r, col, -1)
        c.fg_circle((ax, ay), r, IVORY, 2)
        c.draw_text(deg, (ax, ay), "mono_bold", 30, (10, 12, 24), anchor="mm")
        c.draw_text(lbl, (ax, ay + r + 68), "mono_bold", 17, col, anchor="mm")
    orbiters = [(1285, 420, "2", 0), (1545, 420, "4", 2.1), (1415, 675, "6", 4.2)]
    for ox, oy, deg, ph in orbiters:
        px = int(ox + 26 * math.cos(local_t * 2.5 + ph))
        py = int(oy + 18 * math.sin(local_t * 2.5 + ph))
        c.fg_circle((px, py), 16, (72, 92, 138), -1)
        c.fg_circle((px, py), 16, IVORY, 1)
        c.draw_text(deg, (px, py), "mono_bold", 16, IVORY, anchor="mm")
    c.draw_text("MASSIVE GRAVITY ON 1 - 3 - 5", (1415, 325), "mono_bold", 18, GOLD, anchor="mm")
    c.draw_text("NOTES / BAR:  3", (1215, 835), "mono_bold", 22, GOLD, anchor="mm")
    c.draw_text("GRAVITY:  100%", (1605, 835), "mono_bold", 22, CYAN, anchor="mm")
    c.draw_text("Result: Minimal motion, maximum resonance", (1415, 915), "sans_med", 22, IVORY, anchor="mm", max_width=760)
    c.draw_hud("ACT 01 // CONTRAST", t)
    return c.composite()

def render_act2_gravity(t, base_cosmos):
    c = FrameCanvas(base_cosmos)
    local_t = t - 11.0
    gravity_strength = ease_in_out_cubic((local_t - 3.0) / 2.0)

    c.draw_text("THE PHYSICS OF 1 - 3 - 5 GRAVITY", (W // 2, 108), "display", 48, IVORY, anchor="mm", max_width=1300)
    sub = "1-3-5 WARPS HARMONIC SPACETIME — PASSING NOTES FALL INTO ORBIT" if gravity_strength > 0.4 else "FLAT SCALE: ALL 7 PITCHES HAVE ZERO GRAVITATIONAL PULL"
    c.draw_text(sub, (W // 2, 162), "mono_bold", 22, GOLD if gravity_strength > 0.4 else CORAL, anchor="mm", max_width=1450)

    c.draw_card([75, 205, 1330, 985], radius=24, fill=(10, 14, 32, 220), outline=(72, 94, 148, 160), width=2)
    c.draw_card([1365, 205, 1850, 985], radius=24, fill=(13, 18, 40, 225), outline=(100, 120, 180, 160), width=2)

    cols_well = {0: GOLD, 2: CYAN, 4: MAGENTA}
    nx_grid, nz_grid = 34, 18
    x0, x1 = 160, 1240
    z_near, z_far = 855, 355

    def project_grid(u, v):
        persp = 0.62 + 0.38 * v
        world_x = (u - 0.5) * (x1 - x0)
        sx = 702 + world_x * persp
        base_y = z_far + (z_near - z_far) * v
        well_drop = 0.0
        for idx, depth in [(0, 175), (2, 150), (4, 150)]:
            wu = idx / 6.0
            d2 = ((u - wu) * 6.0) ** 2 + ((v - 0.52) * 3.8) ** 2
            well_drop += depth * math.exp(-d2 * 1.45)
        sy = base_y + well_drop * gravity_strength * persp
        return int(sx), int(sy)

    for j in range(nz_grid):
        v = j / (nz_grid - 1)
        pts = [project_grid(i / (nx_grid - 1), v) for i in range(nx_grid)]
        col = lerp_color((48, 66, 118), (0, 185, 215), gravity_strength * 0.72)
        c.fg_poly(pts, col, 1)
    for i in range(nx_grid):
        u = i / (nx_grid - 1)
        pts = [project_grid(u, j / (nz_grid - 1)) for j in range(nz_grid)]
        col = lerp_color((54, 70, 124), (155, 95, 235), gravity_strength * 0.65)
        c.fg_poly(pts, col, 1)

    names = ["1 (A)", "2 (B)", "3 (C#)", "4 (D)", "5 (E)", "6 (F#)", "7 (G#)"]
    for idx in range(7):
        u = idx / 6.0
        gx, gy = project_grid(u, 0.52)
        is_anchor = idx in cols_well
        col = cols_well[idx] if (is_anchor and gravity_strength > 0.2) else SLATE
        top_y = 285 if idx % 2 == 0 else 318
        c.fg_line((gx, top_y), (gx, gy - 20), lerp_color(col, (40, 50, 88), 0.35), 2 if is_anchor else 1)
        if is_anchor and gravity_strength > 0.2:
            c.add_glow_circle(gx, gy, 44 * gravity_strength, col, 1.0)
            c.add_glow_ring(gx, gy, 70, col, 4, 0.6 * gravity_strength)
            c.fg_circle((gx, gy), 34, lerp_color(col, (20, 26, 52), 0.45), 1)
        c.fg_circle((gx, gy), 19 if is_anchor else 11, col, -1)
        c.fg_circle((gx, gy), 19 if is_anchor else 11, IVORY, 2)
        c.draw_text(names[idx], (gx, 265 if idx % 2 == 0 else 298), "mono_bold", 19, col if is_anchor else SLATE, anchor="mm")

    if gravity_strength > 0.3:
        trail_pts = []
        for k in range(18):
            tk = max(0.0, local_t - k * 0.06)
            ak = tk * 3.0
            uu = 2/6.0 + 0.14 * math.cos(ak) * math.exp(-0.15 * (tk % 3.5))
            vv = 0.52 + 0.22 * math.sin(ak) * math.exp(-0.15 * (tk % 3.5))
            trail_pts.append(project_grid(uu, vv))
        c.add_glow_poly(trail_pts, GOLD, 6, 0.85)
        c.fg_poly(trail_pts, GOLD, 2)
        ox, oy = trail_pts[0]
        c.add_glow_circle(ox, oy, 28, GOLD, 1.0)
        c.fg_circle((ox, oy), 12, GOLD, -1)
        c.fg_circle((ox, oy), 12, IVORY, 2)
        c.draw_fg_pill([ox - 135, oy - 54, ox + 135, oy - 22], radius=10, fill=(14, 18, 40, 235), outline=GOLD + (200,), width=1)
        c.draw_text("Passing tone -> 3", (ox, oy - 38), "mono_bold", 16, GOLD, anchor="mm")

    c.draw_text("HARMONIC TELEMETRY", (1607, 250), "mono_bold", 22, CYAN, anchor="mm")
    clarity = int(28 + 68 * gravity_strength)
    entropy = int(88 - 70 * gravity_strength)

    c.draw_text(f"HARMONIC CLARITY:  {clarity}%", (1395, 310), "mono_bold", 20, IVORY, anchor="lm")
    c.draw_card([1395, 338, 1820, 366], radius=10, fill=(24, 30, 58, 230))
    c.draw_card([1395, 338, 1395 + int(425 * clarity / 100), 366], radius=10, fill=CYAN + (245,))

    c.draw_text(f"WASTED MOTION:  {entropy}%", (1395, 420), "mono_bold", 20, IVORY, anchor="lm")
    c.draw_card([1395, 448, 1820, 476], radius=10, fill=(24, 30, 58, 230))
    c.draw_card([1395, 448, 1395 + int(425 * entropy / 100), 476], radius=10, fill=CORAL + (245,))

    c.draw_text("GRAVITY WELL HIERARCHY", (1395, 540), "mono_bold", 20, GOLD, anchor="lm")
    items = [("1  ROOT", "Unmovable Anchor", GOLD), ("3  THIRD", "Emotional Polarity", CYAN),
             ("5  FIFTH", "Harmonic Spine", MAGENTA), ("2,4,6,7", "Orbital Tension", SLATE)]
    for k, (k_txt, v_txt, col) in enumerate(items):
        yy = 595 + k * 56
        c.fg_circle((1412, yy), 10, col, -1)
        c.draw_text(k_txt, (1435, yy), "mono_bold", 20, col, anchor="lm")
        c.draw_text(v_txt, (1585, yy), "sans_med", 20, IVORY, anchor="lm")

    c.draw_card([1395, 835, 1820, 955], radius=16, fill=(255, 209, 102, 28), outline=GOLD + (180,), width=1)
    c.draw_text("Layman: Like planets orbiting", (1607, 876), "sans_bold", 20, GOLD, anchor="mm")
    c.draw_text("3 massive harmonic suns.", (1607, 914), "sans_bold", 20, GOLD, anchor="mm")
    c.draw_hud("ACT 02 // 1-3-5 GRAVITY", t)
    return c.composite()

def render_act3_computation(t, base_cosmos):
    c = FrameCanvas(base_cosmos)
    local_t = t - 22.0
    lock_p = ease_in_out_cubic((local_t - 2.5) / 3.0)

    c.draw_text("WHY FEWER NOTES IS HARDER", (W // 2, 108), "display", 48, IVORY, anchor="mm", max_width=1300)
    c.draw_text("Playing 100 fast notes hides mistakes. Holding 1 note demands real-time harmonic math.", (W // 2, 162), "sans_med", 25, SLATE, anchor="mm", max_width=1600)

    c.draw_card([80, 210, 900, 815], radius=24, fill=(18, 16, 36, 225), outline=(255, 89, 94, 175), width=2)
    c.draw_card([960, 210, 1840, 815], radius=24, fill=(13, 21, 45, 225), outline=(255, 209, 102, 205), width=2)

    c.draw_text("SCALE RUNNER (LOW COMPUTE)", (490, 255), "mono_bold", 24, CORAL, anchor="mm")
    c.draw_text("One static box scale ignores shifting chords", (490, 294), "sans_med", 21, SLATE, anchor="mm")
    c.draw_card([130, 330, 850, 385], radius=12, fill=(30, 26, 52, 220), outline=(120, 130, 165, 160), width=1)
    c.draw_text("STATIC BOX SCALE:  A  B  C#  D  E  F#  G#", (490, 357), "mono_bold", 19, IVORY, anchor="mm")
    for k, (ch_lbl, clash) in enumerate([("A", "OK"), ("C#7", "CLASH!"), ("D#dim7", "CLASH!"), ("B7", "CLASH!")]):
        bx = 130 + k * 185
        col = CYAN if clash == "OK" else CORAL
        c.draw_card([bx, 425, bx + 165, 575], radius=16, fill=(24, 20, 44, 235), outline=col + (215,), width=2)
        c.fg_line((bx + 82, 385), (bx + 82, 425), col, 3)
        if clash != "OK":
            c.add_glow_circle(bx + 82, 405, 18, CORAL, 0.85)
        c.draw_text(ch_lbl, (bx + 82, 480), "sans_bold", 30, IVORY, anchor="mm")
        c.draw_text(clash, (bx + 82, 535), "mono_bold", 19, col, anchor="mm")
    c.draw_text("Notes Played: 32 different pitches", (490, 628), "mono_bold", 22, SLATE, anchor="mm")
    c.draw_text("Brain Work: Pattern Muscle Memory", (490, 668), "sans_med", 22, SLATE, anchor="mm")
    c.draw_card([190, 712, 790, 778], radius=14, fill=(255, 89, 94, 34), outline=CORAL + (170,), width=1)
    c.draw_text("HARMONIC EFFICIENCY: LOW", (490, 745), "mono_bold", 22, CORAL, anchor="mm")

    c.draw_text("MINIMIZATION JAZZ (REAL-TIME SOLVER)", (1400, 255), "mono_bold", 24, GOLD, anchor="mm")
    c.draw_text("Scanning 8 chords for ONE shared high-impact node", (1400, 294), "sans_med", 21, SLATE, anchor="mm")

    rcx, rcy = 1400, 540
    for idx, (ch_name, _, role, _, col, _) in enumerate(DEAL_CHORDS):
        ang = math.radians(idx * 45 - 90 + (1 - lock_p) * 35)
        dist = 205 - 20 * lock_p
        nx = int(rcx + dist * math.cos(ang))
        ny = int(rcy + dist * math.sin(ang))
        beam_end_x = int(nx + (rcx - nx) * lock_p)
        beam_end_y = int(ny + (rcy - ny) * lock_p)
        c.add_glow_line((nx, ny), (beam_end_x, beam_end_y), col, thickness=7, intensity=0.85)
        c.fg_line((nx, ny), (beam_end_x, beam_end_y), col, 2)
        c.fg_circle((nx, ny), 34, (14, 18, 42), -1)
        c.fg_circle((nx, ny), 34, col, 2)
        c.draw_text(ch_name, (nx, ny), "mono_bold", 16, col, anchor="mm")

    c.add_glow_circle(rcx, rcy, 50 + 14 * lock_p, GOLD, 1.0)
    c.fg_circle((rcx, rcy), 40, GOLD, -1)
    c.fg_circle((rcx, rcy), 40, IVORY, 3)
    c.draw_text("A", (rcx, rcy), "display", 40, (12, 14, 24), anchor="mm")
    c.draw_text("LOCKED ONTO 1 SHARED NOTE", (1400, 782), "mono_bold", 20, GOLD, anchor="mm")

    c.draw_card([80, 845, 1840, 980], radius=20, fill=(16, 22, 48, 235), outline=(0, 245, 212, 200), width=2)
    c.draw_text("OPTIMAL SOLO  =  MINIMIZE ( PITCH JUMP )   x   MAXIMIZE ( HARMONIC ROLES )",
                (W // 2, 895), "mono_bold", 27, CYAN, anchor="mm", max_width=1660)
    c.draw_text("Next: Watch Jerry Garcia execute the impossible proof live in Egypt (Sept 16, 1978)...",
                (W // 2, 945), "sans_bold", 23, GOLD, anchor="mm", max_width=1660)
    c.draw_hud("ACT 03 // COMPUTATION", t)
    return c.composite()

def render_act4_deal(t, base_giza, hit_progress_override=None):
    c = FrameCanvas(base_giza)
    dur = 17.0
    frac = clamp01((t - 32.0) / dur) if hit_progress_override is None else hit_progress_override
    hit_float = frac * 32.0
    current_hit = min(32, max(1, int(hit_float) + 1))
    chord_idx = min(7, (current_hit - 1) // 4)
    hit_in_chord = (current_hit - 1) % 4
    pulse = math.exp(-((hit_float % 1.0) * 5.0))

    ch_name, ch_notes, role, vibe, ch_col, _ = DEAL_CHORDS[chord_idx]

    c.draw_text('"DEAL" AT THE PYRAMIDS (GIZA, EGYPT  9/16/78)', (W // 2, 102), "display", 42, GOLD, anchor="mm", max_width=1600)

    c.draw_card([70, 155, 455, 635], radius=22, fill=(13, 17, 38, 215), outline=(255, 209, 102, 175), width=2)
    c.draw_card([70, 660, 455, 985], radius=22, fill=(13, 17, 38, 225), outline=(0, 245, 212, 175), width=2)

    c.draw_text("JERRY'S FRETBOARD", (262, 190), "mono_bold", 20, GOLD, anchor="mm")
    c.draw_text("17th Fret · High E = A5", (262, 222), "sans_med", 19, SLATE, anchor="mm")

    fb_x0, fb_y0, fb_x1, fb_y1 = 135, 278, 390, 582
    c.fg_rect((fb_x0, fb_y0), (fb_x1, fb_y1), (36, 26, 28), -1)
    c.fg_rect((fb_x0, fb_y0), (fb_x1, fb_y1), (150, 118, 84), 2)
    for f in range(5):
        fy = fb_y0 + int(f * (fb_y1 - fb_y0) / 4)
        c.fg_line((fb_x0, fy), (fb_x1, fy), (195, 202, 218), 3 if f else 4)
        if f < 4:
            f_mid = fy + (fb_y1 - fb_y0) // 8
            c.draw_text(f"{15 + f}", (106, f_mid), "mono_bold", 18, SLATE, anchor="mm")
    str_names = ["E", "A", "D", "G", "B", "e"]
    for s in range(6):
        sx = fb_x0 + 18 + int(s * (fb_x1 - fb_x0 - 36) / 5)
        c.fg_line((sx, fb_y0), (sx, fb_y1), (218, 196, 145), max(1, 3 - s // 2))
        c.draw_text(str_names[s], (sx, fb_y0 - 16), "mono_bold", 15, CYAN if s == 5 else SLATE, anchor="mm")

    target_sx = fb_x0 + 18 + int(5 * (fb_x1 - fb_x0 - 36) / 5)
    target_fy = fb_y0 + int(2.5 * (fb_y1 - fb_y0) / 4)
    c.add_glow_circle(target_sx, target_fy, 34 + 22 * pulse, GOLD, 1.0)
    c.add_glow_ring(target_sx, target_fy, 30 + 26 * (1 - pulse), GOLD, 3, 0.8 * pulse)
    c.fg_circle((target_sx, target_fy), int(16 + 5 * pulse), GOLD, -1)
    c.fg_circle((target_sx, target_fy), int(16 + 5 * pulse), IVORY, 2)
    c.draw_text("A", (target_sx, target_fy), "mono_bold", 18, (12, 14, 24), anchor="mm")
    c.draw_text("FINGER NEVER MOVES!", (262, 610), "mono_bold", 17, CYAN, anchor="mm")

    stats = [
        ("PICK HITS", f"{current_hit:02d} / 32", GOLD),
        ("PITCH MOVED", "0 SEMITONES", CYAN),
        ("CHORDS SWITCHED", f"{chord_idx + 1} / 8", ch_col),
        ("HARMONIC ROLES", f"{chord_idx + 1}x MULTIPLIED", MAGENTA),
    ]
    for idx_s, (k, v, col) in enumerate(stats):
        yy = 702 + idx_s * 74
        if idx_s > 0:
            c.fg_line((98, yy - 37), (425, yy - 37), (45, 56, 92), 1)
        c.draw_text(k, (100, yy - 13), "mono_reg", 15, SLATE, anchor="lm")
        c.draw_text(v, (100, yy + 14), "mono_bold", 24, col, anchor="lm")

    c.draw_card([480, 155, 1850, 635], radius=22, fill=(11, 15, 34, 165), outline=ch_col + (220,), width=3)
    c.draw_text(f"ACTIVE CHORD:  {ch_name}", (525, 205), "mono_bold", 28, IVORY, anchor="lm")
    c.draw_text(f"ROLE OF 'A':  {role}", (1165, 205), "mono_bold", 28, ch_col, anchor="mm")
    c.draw_text(vibe, (1805, 205), "sans_bold", 24, ch_col, anchor="rm")
    c.draw_text(f"Chord Tones: {' · '.join(ch_notes)}", (525, 248), "mono_reg", 19, SLATE, anchor="lm")

    lx0, lx1, ly = 535, 1795, 415
    c.add_glow_line((lx0, ly), (lx1, ly), GOLD, thickness=8, intensity=0.75 + 0.25 * pulse)
    c.fg_line((lx0, ly), (lx1, ly), GOLD, 3)
    c.draw_text("NOTE: A5 (880 Hz) — 0% MOVEMENT", (540, 315), "mono_bold", 19, GOLD, anchor="lm")

    wave_pts = []
    n_harm = 2 + (chord_idx % 5)
    for wx in range(lx0, lx1 + 1, 6):
        u = (wx - lx0) / (lx1 - lx0)
        env = math.sin(math.pi * u) ** 0.7
        wy = ly + env * (48 + 26 * pulse) * math.sin(u * 18 + t * 5.0) * math.cos(u * n_harm * 3.14 - t * 2.5)
        wave_pts.append((wx, int(wy)))
    c.add_glow_poly(wave_pts, ch_col, thickness=7, intensity=0.9)
    c.fg_poly(wave_pts, ch_col, 2)

    for h_i in range(32):
        hx = lx0 + 25 + int(h_i * (lx1 - lx0 - 50) / 31)
        c_i = DEAL_CHORDS[h_i // 4][4]
        if h_i < current_hit:
            is_now = (h_i == current_hit - 1)
            sz = int(14 + 8 * pulse) if is_now else 9
            if is_now:
                c.add_glow_circle(hx, ly, 46, c_i, 1.0)
            pts_d = [(hx, ly - sz), (hx + sz, ly), (hx, ly + sz), (hx - sz, ly)]
            c.fg_poly(pts_d, IVORY if is_now else GOLD, fill=True)
            c.fg_poly(pts_d, c_i, thickness=2, closed=True)
        else:
            c.fg_circle((hx, ly), 4, (72, 84, 118), -1)

    c.draw_text("SAME PITCH STRUCK 32x  |  HARMONIC COLOR MUTATES ON EVERY CHORD", (1165, 588), "mono_bold", 20, IVORY, anchor="mm")

    c.draw_card([480, 660, 1850, 985], radius=22, fill=(11, 15, 34, 215), outline=(78, 96, 145, 160), width=2)
    c.draw_text("THE 8 SHIFTING CHORDS UNDERNEATH ONE MOTIONLESS NOTE (4 HITS EACH)", (1165, 695), "mono_bold", 19, SLATE, anchor="mm")

    card_w, gap, start_x = 156, 12, 505
    for idx, (cname, _, crole, _, ccol, _) in enumerate(DEAL_CHORDS):
        cx0 = start_x + idx * (card_w + gap)
        cx1 = cx0 + card_w
        cy0, cy1 = 725, 955
        is_active = (idx == chord_idx)
        is_done = (idx < chord_idx)
        fill_c = (28, 36, 74, 240) if is_active else ((18, 24, 50, 225) if is_done else (13, 16, 34, 195))
        out_c = ccol + (255,) if is_active else (ccol + (150,) if is_done else (65, 75, 105, 130))
        c.draw_card([cx0, cy0, cx1, cy1], radius=16, fill=fill_c, outline=out_c, width=3 if is_active else 1)
        if is_active:
            c.add_glow_line((cx0 + 12, cy0), (cx1 - 12, cy0), ccol, thickness=8, intensity=0.95)
        mid_x = (cx0 + cx1) // 2
        c.draw_text(cname, (mid_x, cy0 + 44), "sans_bold", 29, ccol if (is_active or is_done) else SLATE, anchor="mm")
        role_short = crole.split()[0]
        role_sub = " ".join(crole.split()[1:])
        c.draw_text(role_short, (mid_x, cy0 + 96), "mono_bold", 26, IVORY if is_active else (ccol if is_done else DIM_SLATE), anchor="mm")
        c.draw_text(role_sub, (mid_x, cy0 + 130), "mono_reg", 14, SLATE, anchor="mm")
        for b in range(4):
            bx = mid_x - 30 + b * 20
            by = cy1 - 36
            lit = is_done or (is_active and b <= hit_in_chord)
            c.fg_circle((bx, by), 6, ccol if lit else (50, 58, 86), -1)

    c.draw_hud("ACT 04 // DEAL IN EGYPT", t)
    return c.composite()

def render_act4_singularity(t, base_giza):
    c = FrameCanvas(base_giza)
    local_t = t - 49.0
    p = ease_out_cubic(local_t / 1.4)
    cx, cy = W // 2, 540

    c.draw_text("THE DEAL SINGULARITY", (cx, 105), "display", 50, GOLD, anchor="mm", max_width=1300)
    c.draw_text("He didn't move a millimeter — the entire harmonic universe rotated around ONE note.", (cx, 160), "sans_bold", 26, IVORY, anchor="mm", max_width=1550)

    for idx, (cname, _, crole, cvibe, ccol, _) in enumerate(DEAL_CHORDS):
        ang = math.radians(idx * 45 - 90)
        rx = int(cx + 430 * p * math.cos(ang))
        ry = int(cy + 258 * p * math.sin(ang))
        c.add_glow_line((cx, cy), (rx, ry), ccol, thickness=8, intensity=0.9)
        c.fg_line((cx, cy), (rx, ry), ccol, 3)

    for idx, (cname, _, crole, cvibe, ccol, _) in enumerate(DEAL_CHORDS):
        ang = math.radians(idx * 45 - 90)
        rx = int(cx + 430 * p * math.cos(ang))
        ry = int(cy + 258 * p * math.sin(ang))
        bw, bh = 284, 98
        c.draw_fg_pill([rx - bw // 2, ry - bh // 2, rx + bw // 2, ry + bh // 2], radius=18,
                       fill=(14, 18, 42, 245), outline=ccol + (245,), width=3)
        c.draw_text(f"{cname}  ->  {crole}", (rx, ry - 15), "mono_bold", 17, ccol, anchor="mm", max_width=255)
        c.draw_text(cvibe, (rx, ry + 18), "sans_bold", 18, IVORY, anchor="mm", max_width=255)

    for rr in [102, 140]:
        c.add_glow_ring(cx, cy, rr + 6 * math.sin(local_t * 4), GOLD, 4, 0.6)
    c.add_glow_circle(cx, cy, 92, GOLD, 1.0)
    c.fg_circle((cx, cy), 72, GOLD, -1)
    c.fg_circle((cx, cy), 72, IVORY, 4)
    c.draw_text("A", (cx, cy - 12), "display", 54, (12, 14, 24), anchor="mm")
    c.draw_text("32x HITS", (cx, cy + 32), "mono_bold", 18, (25, 22, 16), anchor="mm")

    c.draw_fg_pill([460, 920, 1460, 990], radius=20, fill=(14, 18, 42, 235), outline=CYAN + (200,), width=2)
    c.draw_text("1 PITCH  x  32 STRIKES  x  8 HARMONIC IDENTITIES", (cx, 955), "mono_bold", 25, CYAN, anchor="mm", max_width=940)
    c.draw_hud("ACT 04 // SINGULARITY", t)
    return c.composite()

def render_act5_finale(t, base_cosmos):
    c = FrameCanvas(base_cosmos)
    c.draw_text("THE MINIMIZATION JAZZ MANIFESTO", (W // 2, 115), "display", 48, IVORY, anchor="mm", max_width=1500)

    c.draw_card([120, 180, 1800, 680], radius=28, fill=(13, 18, 42, 225), outline=(110, 130, 190, 180), width=2)
    c.draw_text("APPROACH", (320, 235), "mono_bold", 21, SLATE, anchor="mm")
    c.draw_text("NOTE SELECTION", (750, 235), "mono_bold", 21, SLATE, anchor="mm")
    c.draw_text("HARMONIC STRATEGY", (1200, 235), "mono_bold", 21, SLATE, anchor="mm")
    c.draw_text("OUTCOME", (1590, 235), "mono_bold", 21, SLATE, anchor="mm")
    c.fg_line((160, 270), (1760, 270), (78, 92, 138), 2)

    c.draw_card([150, 295, 1770, 460], radius=18, fill=(255, 89, 94, 28), outline=CORAL + (160,), width=1)
    c.draw_text("Scale Noodling", (320, 378), "sans_bold", 28, CORAL, anchor="mm")
    c.draw_text("All 1-2-3-4-5-6-7 equally", (750, 378), "sans_med", 24, IVORY, anchor="mm")
    c.draw_text("High speed, flat gravity", (1200, 378), "sans_med", 24, SLATE, anchor="mm")
    c.draw_text("Low Harmonic ROI", (1590, 378), "mono_bold", 23, CORAL, anchor="mm")

    c.draw_card([150, 485, 1770, 650], radius=18, fill=(0, 245, 212, 34), outline=GOLD + (225,), width=2)
    c.draw_text("Minimization Jazz", (320, 568), "sans_bold", 28, GOLD, anchor="mm")
    c.draw_text("1-3-5 + Shared Pivots", (750, 568), "sans_bold", 24, CYAN, anchor="mm")
    c.draw_text("Min Motion, Max Harmonics", (1200, 568), "sans_bold", 24, IVORY, anchor="mm")
    c.draw_text("Pure Magic (Deal '78)", (1590, 568), "mono_bold", 23, GOLD, anchor="mm")

    c.add_glow_line((320, 790), (1600, 790), GOLD, 7, 0.4)
    c.draw_text("MINIMIZE THE NOTES.  MAXIMIZE THE UNIVERSE.", (W // 2, 790), "display", 54, GOLD, anchor="mm", max_width=1650)
    c.draw_text("Jerry Garcia & The Grateful Dead  ·  Minimization Jazz", (W // 2, 870), "sans_bold", 28, CYAN, anchor="mm")
    c.draw_hud("ACT 05 // MANIFESTO", t)

    img = c.composite()
    if t > TOTAL_DURATION - 1.5:
        fade = clamp01((TOTAL_DURATION - t) / 1.5)
        img = (img.astype(np.float32) * fade).astype(np.uint8)
    return img

def render_scene_at(t, base_cosmos, base_giza):
    scenes = [
        (0.0,  3.8,  lambda tt: render_act1_hook(tt, base_cosmos)),
        (3.8,  11.0, lambda tt: render_act1_split(tt, base_cosmos)),
        (11.0, 22.0, lambda tt: render_act2_gravity(tt, base_cosmos)),
        (22.0, 32.0, lambda tt: render_act3_computation(tt, base_cosmos)),
        (32.0, 49.0, lambda tt: render_act4_deal(tt, base_giza)),
        (49.0, 53.5, lambda tt: render_act4_singularity(tt, base_giza)),
        (53.5, 62.5, lambda tt: render_act5_finale(tt, base_cosmos)),
    ]
    xfade = 0.40
    for idx, (s0, s1, fn) in enumerate(scenes):
        if s0 <= t < s1:
            img = fn(t)
            if idx > 0 and (t - s0) < xfade:
                prev_img = scenes[idx - 1][2](t)
                alpha = clamp01((t - s0) / xfade)
                img = cv2.addWeighted(prev_img, 1.0 - alpha, img, alpha, 0)
            return img
    return scenes[-1][2](TOTAL_DURATION)

# ---------------------------------------------------------------------------
# SYNCHRONIZED STEREO AUDIO SYNTHESIS (Pure NumPy + wave)
# ---------------------------------------------------------------------------

def midi_to_hz(m):
    return 440.0 * (2.0 ** ((m - 69) / 12.0))

def _add_note(buf_l, buf_r, sr, t0, dur, freq, amp=0.18, pan=0.0, brightness=1.0, kind="rhodes"):
    i0 = max(0, int(t0 * sr))
    n = int(dur * sr)
    i1 = min(len(buf_l), i0 + n)
    if i1 <= i0:
        return
    m = i1 - i0
    t = np.arange(m, dtype=np.float32) / sr
    if kind == "rhodes":
        att = np.minimum(1.0, t / 0.015)
        dec = np.exp(-t * 2.2)
        env = att * dec * np.minimum(1.0, (dur - t) / 0.03)
        sig = (1.00 * np.sin(2 * np.pi * freq * t)
               + 0.28 * brightness * np.sin(2 * np.pi * 2 * freq * t) * np.exp(-t * 4.5)
               + 0.09 * brightness * np.sin(2 * np.pi * 3 * freq * t) * np.exp(-t * 7.0))
    elif kind == "guitar":
        att = np.minimum(1.0, t / 0.008)
        dec = np.exp(-t * 3.8)
        vib = 1.0 + 0.0022 * np.sin(2 * np.pi * 5.6 * t) * np.minimum(1.0, t / 0.12)
        phase = 2 * np.pi * freq * np.cumsum(vib) / sr
        env = att * dec * np.minimum(1.0, (dur - t) / 0.02)
        sig = (0.85 * np.sin(phase)
               + 0.42 * np.sin(2 * phase) * np.exp(-t * 4.0)
               + 0.18 * np.sin(3 * phase) * np.exp(-t * 6.5))
    elif kind == "bass":
        att = np.minimum(1.0, t / 0.02)
        dec = np.exp(-t * 1.4)
        env = att * dec * np.minimum(1.0, (dur - t) / 0.04)
        sig = 0.85 * np.sin(2 * np.pi * freq * t) + 0.25 * np.sin(2 * np.pi * 2 * freq * t)
    else:
        att = np.minimum(1.0, t / 0.35)
        rel = np.minimum(1.0, (dur - t) / 0.45)
        env = att * rel
        sig = 0.75 * np.sin(2 * np.pi * freq * t) + 0.25 * np.sin(2 * np.pi * 2 * freq * t)
    w = sig * env * amp
    gl = math.sqrt(max(0.0, 0.5 * (1.0 - pan)))
    gr = math.sqrt(max(0.0, 0.5 * (1.0 + pan)))
    buf_l[i0:i1] += w * gl
    buf_r[i0:i1] += w * gr

def synthesize_audio_wav(wav_path, sr=44100):
    n_samples = int(TOTAL_DURATION * sr)
    L = np.zeros(n_samples, dtype=np.float32)
    R = np.zeros(n_samples, dtype=np.float32)

    for m, pan in [(45, 0.0), (57, -0.3), (61, 0.25), (64, -0.15), (71, 0.35)]:
        _add_note(L, R, sr, 0.1, 3.8, midi_to_hz(m), amp=0.11, pan=pan, kind="pad")

    scale_m = [69, 71, 73, 74, 76, 78, 80, 81, 80, 78, 76, 74, 73, 71]
    for i, m in enumerate(scale_m):
        _add_note(L, R, sr, 4.0 + i * 0.22, 0.22, midi_to_hz(m), amp=0.13, pan=-0.45, brightness=0.8, kind="rhodes")
    for i, m in enumerate([57, 61, 64, 69, 64, 61, 57, 69]):
        _add_note(L, R, sr, 7.2 + i * 0.42, 1.1, midi_to_hz(m), amp=0.16, pan=0.45, brightness=1.1, kind="rhodes")

    for i in range(10):
        m = 69 + [0, 2, 4, 5, 7, 9, 11, 9, 7, 5][i]
        _add_note(L, R, sr, 11.2 + i * 0.28, 0.28, midi_to_hz(m), amp=0.12, pan=-0.2, kind="rhodes")
    _add_note(L, R, sr, 14.2, 7.5, midi_to_hz(45), amp=0.22, pan=0.0, kind="bass")
    for k, (pass_m, res_m) in enumerate([(71, 69), (74, 73), (78, 76), (71, 69)]):
        ts = 14.8 + k * 1.65
        _add_note(L, R, sr, ts, 0.45, midi_to_hz(pass_m), amp=0.14, pan=-0.2, kind="rhodes")
        _add_note(L, R, sr, ts + 0.35, 1.2, midi_to_hz(res_m), amp=0.19, pan=0.2, kind="rhodes")

    for i in range(20):
        ts = 22.2 + i * 0.48
        _add_note(L, R, sr, ts, 0.45, midi_to_hz(81), amp=0.10 + 0.004 * i, pan=0.15 * math.sin(i), kind="rhodes")
        if i % 4 == 0:
            _add_note(L, R, sr, ts, 1.6, midi_to_hz([45, 49, 42, 50, 47][(i // 4) % 5]), amp=0.18, pan=0.0, kind="bass")

    # Act 4 Deal in Giza: 8 chords x 4 hits of A5 (880 Hz) = 32 hits!
    deal_midi = [
        (45, [57, 61, 64]),       # A
        (49, [61, 65, 68, 71]),   # C#7
        (42, [54, 57, 61, 64]),   # F#m
        (40, [52, 54, 57, 61]),   # F#m/E
        (50, [62, 66, 69, 72]),   # D7
        (51, [63, 66, 69, 72]),   # D#dim7
        (42, [54, 58, 61, 64]),   # F#7
        (47, [59, 63, 66, 69]),   # B7
    ]
    hit_dt = 17.0 / 32.0
    for ch_i, (bass_m, tones) in enumerate(deal_midi):
        ch_t = 32.0 + ch_i * 4 * hit_dt
        _add_note(L, R, sr, ch_t, 4 * hit_dt * 0.96, midi_to_hz(bass_m), amp=0.25, pan=0.0, kind="bass")
        for idx_t, tm in enumerate(tones):
            _add_note(L, R, sr, ch_t, 4 * hit_dt * 0.94, midi_to_hz(tm), amp=0.11, pan=-0.35 + 0.22 * idx_t, kind="rhodes")
        for h in range(4):
            ht = ch_t + h * hit_dt
            _add_note(L, R, sr, ht, hit_dt * 0.85, 880.0, amp=0.22, pan=0.08 * math.sin(h), kind="guitar")

    _add_note(L, R, sr, 49.0, 1.4, midi_to_hz(50), amp=0.22, pan=0.0, kind="bass")
    for m, pan in [(62, -0.3), (66, 0.2), (69, 0.0), (81, 0.0)]:
        _add_note(L, R, sr, 49.0, 1.5, midi_to_hz(m), amp=0.12, pan=pan, kind="rhodes")
    _add_note(L, R, sr, 50.4, 11.0, midi_to_hz(45), amp=0.20, pan=0.0, kind="bass")
    for m, pan in [(57, -0.25), (61, 0.25), (64, -0.15), (71, 0.3), (81, 0.0)]:
        _add_note(L, R, sr, 50.4, 11.0, midi_to_hz(m), amp=0.11, pan=pan, kind="pad")

    peak = max(float(np.abs(L).max()), float(np.abs(R).max()), 1e-6)
    L = np.tanh(L / peak * 1.15) * 0.88
    R = np.tanh(R / peak * 1.15) * 0.88
    fade_n = int(1.8 * sr)
    L[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
    R[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)

    stereo = np.stack([L, R], axis=1)
    pcm = (np.clip(stereo, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

# ---------------------------------------------------------------------------
# MAIN CLI & EXPORT PIPELINE
# ---------------------------------------------------------------------------

def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None

def main():
    parser = argparse.ArgumentParser(description="Minimization Jazz YouTube Animator (OpenCV + Google Fonts)")
    parser.add_argument("--output", default="minimization_jazz.mp4", help="Output MP4 filename")
    parser.add_argument("--fps", type=int, default=60, help="Frame rate (default: 60)")
    parser.add_argument("--preview", action="store_true", help="Fast 1280x720 @ 30fps preview build")
    parser.add_argument("--keyframes", action="store_true", help="Render 8 PNG keyframes + storyboard sheet only")
    parser.add_argument("--no-download", action="store_true", help="Skip downloading Google Fonts (use cached/system fonts)")
    args = parser.parse_args()

    print("=== MINIMIZATION JAZZ ANIMATOR ===")
    ensure_google_fonts(cache_dir="fonts_cache", allow_download=not args.no_download)

    base_cosmos = make_base_bg(warm_desert=0.0)
    base_giza   = make_base_bg(warm_desert=1.0)

    if args.keyframes:
        os.makedirs("keyframes_out", exist_ok=True)
        times = [
            ("01_hook", 2.2),
            ("02_split", 7.5),
            ("03_gravity", 18.0),
            ("04_compute", 27.5),
            ("05_deal_start", 33.5),
            ("06_deal_mid", 43.2),
            ("07_singularity", 51.2),
            ("08_finale", 57.5),
        ]
        thumbs = []
        for label, ts in times:
            img = render_scene_at(ts, base_cosmos, base_giza)
            out_p = os.path.join("keyframes_out", f"{label}.png")
            cv2.imwrite(out_p, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            thumbs.append(cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA))
            print(f"  Saved {out_p}")
        sheet = np.vstack([np.hstack(thumbs[:4]), np.hstack(thumbs[4:])])
        cv2.imwrite("storyboard_sheet.png", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        print("Saved storyboard_sheet.png")
        return

    fps = 30 if args.preview else args.fps
    out_w, out_h = (1280, 720) if args.preview else (W, H)
    total_frames = int(round(TOTAL_DURATION * fps))

    wav_path = os.path.splitext(args.output)[0] + "_audio.wav"
    print(f"Synthesizing synced stereo audio track -> {wav_path} ...")
    synthesize_audio_wav(wav_path)

    ffmpeg_exe = find_ffmpeg()
    raw_video_path = os.path.splitext(args.output)[0] + "_video_only.mp4" if ffmpeg_exe else args.output

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(raw_video_path, fourcc, fps, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError("Failed to open cv2.VideoWriter for MP4 export.")

    print(f"Rendering {total_frames} frames ({out_w}x{out_h} @ {fps}fps) ...")
    t_start = time.time()
    for f_idx in range(total_frames):
        t_sec = f_idx / float(fps)
        rgb = render_scene_at(t_sec, base_cosmos, base_giza)
        if (out_w, out_h) != (W, H):
            rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
        writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        if (f_idx + 1) % max(1, fps * 2) == 0 or f_idx == total_frames - 1:
            elapsed = time.time() - t_start
            pct = 100.0 * (f_idx + 1) / total_frames
            eta = elapsed * (total_frames - f_idx - 1) / max(1, f_idx + 1)
            print(f"  [{pct:5.1f}%] Frame {f_idx + 1}/{total_frames} | elapsed={elapsed:.1f}s | ETA={eta:.1f}s")

    writer.release()

    if ffmpeg_exe:
        print(f"Muxing video + stereo audio with ffmpeg -> {args.output} ...")
        cmd = [
            ffmpeg_exe, "-y",
            "-i", raw_video_path,
            "-i", wav_path,
            "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            "-shortest",
            args.output,
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0 and os.path.exists(args.output):
            os.remove(raw_video_path)
            os.remove(wav_path)
            print(f"DONE! YouTube-ready video + audio saved to: {args.output}")
        else:
            print("ffmpeg mux failed, keeping separate video/audio files:")
            print(res.stderr[-400:])
    else:
        print(f"DONE! Video saved to: {raw_video_path}")
        print(f"Audio saved to: {wav_path}")
        print(f"Tip: Install ffmpeg to auto-mux, or run:\n  ffmpeg -i {raw_video_path} -i {wav_path} -c:v libx264 -pix_fmt yuv420p -c:a aac -shortest {args.output}")

if __name__ == "__main__":
    main()
