"""
===============================================================================
INVESTING STUDIO 2040 — All-In-One Python OpenCV YouTube Motion Graphics Suite
===============================================================================
24 Modular Animated Assets in ONE self-contained file:
  - Google Fonts Auto-Downloader (20 curated .ttf fonts across 16 families)
  - "Matisse on Steroids" Light Editorial Color Palette & Spring Physics Easing
  - 5 Animated Paper/Currency/Matisse Backgrounds + 1 Paper-Cut Wipe Transition
  - 6 Kinetic Titles, Definitions, Lower-Thirds, Hand-Drawn Callouts & Quotes
  - 6 Layman Investing Charts (Growth Area, Candlesticks, Donut, Snowball, PnL, Inflation)
  - 6 Interactive Cards (VS Fee Shock, Odometer, Light Code Card, Checklist, Meter, Buckets)
  - Exports: 16:9 Storyboard PNGs, 9:16 YouTube Shorts PNG, 4-channel Transparent BGRA PNG, & MP4
===============================================================================
"""
import os
import re
import math
import time
import urllib.request
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import CubicSpline
import matplotlib

# =============================================================================
# 1. GOOGLE FONTS DOWNLOADER & FONT CACHE
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
FONTS_DIR = os.path.join(BASE_DIR, 'fonts')
MPL_TTF = os.path.join(os.path.dirname(matplotlib.__file__), 'mpl-data', 'fonts', 'ttf')

GOOGLE_FONT_SPECS = [
    ("BricolageGrotesque-Bold.ttf",   "Bricolage+Grotesque:wght@700"),
    ("Outfit-ExtraBold.ttf",          "Outfit:wght@800"),
    ("Outfit-Bold.ttf",               "Outfit:wght@700"),
    ("Syne-Bold.ttf",                 "Syne:wght@700"),
    ("SpaceGrotesk-Bold.ttf",         "Space+Grotesk:wght@700"),
    ("PlusJakartaSans-Bold.ttf",      "Plus+Jakarta+Sans:wght@700"),
    ("PlusJakartaSans-Medium.ttf",    "Plus+Jakarta+Sans:wght@500"),
    ("PlusJakartaSans-Regular.ttf",   "Plus+Jakarta+Sans:wght@400"),
    ("DM_Sans-Bold.ttf",              "DM+Sans:wght@700"),
    ("Manrope-Bold.ttf",              "Manrope:wght@700"),
    ("Lexend-Regular.ttf",            "Lexend:wght@400"),
    ("Fraunces-Bold.ttf",             "Fraunces:opsz,wght@9..144,700"),
    ("InstrumentSerif-Italic.ttf",    "Instrument+Serif:ital@1"),
    ("PlayfairDisplay-Bold.ttf",      "Playfair+Display:wght@700"),
    ("Newsreader-Bold.ttf",           "Newsreader:opsz,wght@6..72,700"),
    ("Fredoka-Bold.ttf",              "Fredoka:wght@700"),
    ("Caveat-Bold.ttf",               "Caveat:wght@700"),
    ("JetBrainsMono-Bold.ttf",        "JetBrains+Mono:wght@700"),
    ("JetBrainsMono-Regular.ttf",     "JetBrains+Mono:wght@400"),
    ("SpaceMono-Bold.ttf",            "Space+Mono:wght@700"),
]

def download_google_fonts(target_dir=FONTS_DIR, verbose=True):
    """Download 20 Google Fonts (.ttf via Mozilla/4.0 CSS2 UA) with graceful offline fallback."""
    os.makedirs(target_dir, exist_ok=True)
    headers = {"User-Agent": "Mozilla/4.0 (compatible; MSIE 8.0; Windows NT 6.1)"}
    ok, fail = 0, 0
    for fname, query in GOOGLE_FONT_SPECS:
        dest = os.path.join(target_dir, fname)
        if os.path.exists(dest) and os.path.getsize(dest) > 5000:
            ok += 1
            continue
        try:
            req = urllib.request.Request(f"https://fonts.googleapis.com/css2?family={query}", headers=headers)
            css = urllib.request.urlopen(req, timeout=8).read().decode("utf-8", errors="ignore")
            m = re.search(r"url\((https://fonts\.gstatic\.com/[^)]+\.ttf)\)", css)
            if not m:
                raise RuntimeError("No .ttf URL in CSS2 response")
            urllib.request.urlretrieve(m.group(1), dest)
            if verbose:
                print(f"[FONT OK] {fname}")
            ok += 1
        except Exception:
            fail += 1
    if verbose:
        print(f"Fonts check: {ok} cached in ./fonts/, {fail} using system fallback.")
    return ok, fail

FONT_CANDIDATES = {
    'display': [
        'BricolageGrotesque-Bold.ttf', 'Outfit-ExtraBold.ttf', 'Syne-Bold.ttf',
        'SpaceGrotesk-Bold.ttf', '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
    ],
    'ui_bold': [
        'PlusJakartaSans-Bold.ttf', 'DM_Sans-Bold.ttf', 'Manrope-Bold.ttf',
        '/usr/share/fonts/truetype/freefont/FreeSansBold.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
    ],
    'ui_med': [
        'PlusJakartaSans-Medium.ttf', 'Lexend-Regular.ttf',
        '/usr/share/fonts/truetype/freefont/FreeSans.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'
    ],
    'ui_reg': [
        'PlusJakartaSans-Regular.ttf', 'Lexend-Regular.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'
    ],
    'serif_bold': [
        'Fraunces-Bold.ttf', 'PlayfairDisplay-Bold.ttf', 'Newsreader-Bold.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf'
    ],
    'serif_italic': [
        'InstrumentSerif-Italic.ttf', 'PlayfairDisplay-Bold.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf'
    ],
    'hand': [
        'Caveat-Bold.ttf', 'Fredoka-Bold.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf'
    ],
    'mono_bold': [
        'JetBrainsMono-Bold.ttf', 'SpaceMono-Bold.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf'
    ],
    'mono_reg': [
        'JetBrainsMono-Regular.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf'
    ],
    'dejavu_bold': [os.path.join(MPL_TTF, 'DejaVuSans-Bold.ttf')],
}

_FONT_CACHE = {}
def resolve_font_path(role):
    for cand in FONT_CANDIDATES.get(role, FONT_CANDIDATES['ui_bold']):
        if os.path.isabs(cand) and os.path.exists(cand):
            return cand
        p = os.path.join(FONTS_DIR, cand)
        if os.path.exists(p):
            return p
    return os.path.join(MPL_TTF, 'DejaVuSans-Bold.ttf')

def get_font(role='ui_bold', size=32):
    size = max(8, int(round(size)))
    key = (role, size)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(resolve_font_path(role), size)
    return _FONT_CACHE[key]

# =============================================================================
# 2. PALETTE ("Matisse on Steroids" Light Editorial) & EASING PHYSICS
# =============================================================================
PALETTE = {
    'cream':        (251, 247, 239),
    'butter':       (255, 248, 224),
    'mint_paper':   (238, 249, 242),
    'sky_paper':    (239, 246, 255),
    'peach_paper':  (254, 242, 235),
    'card_white':   (255, 255, 253),
    'card_soft':    (247, 243, 234),
    'border_warm':  (228, 220, 205),
    'border_soft':  (236, 231, 221),

    'ink':          (22, 25, 36),
    'ink_soft':     (50, 56, 72),
    'slate':        (98, 106, 124),
    'muted':        (148, 155, 170),

    'cobalt':       (28, 78, 255),
    'cobalt_soft':  (223, 233, 255),
    'coral':        (255, 76, 48),
    'coral_soft':   (255, 229, 223),
    'emerald':      (0, 178, 116),
    'emerald_soft': (217, 247, 235),
    'marigold':     (255, 184, 0),
    'marigold_soft':(255, 242, 199),
    'iris':         (122, 90, 255),
    'iris_soft':    (235, 229, 255),
    'sky':          (0, 166, 230),
    'sky_soft':     (218, 243, 255),
    'berry':        (236, 62, 138),
    'berry_soft':   (255, 226, 239),
    'teal':         (14, 148, 136),
    'teal_soft':    (216, 244, 241),
}

def clamp01(x):
    return max(0.0, min(1.0, float(x)))

def rgb_to_bgr(c):
    return (int(c[2]), int(c[1]), int(c[0]))

def with_alpha(c, a):
    return (int(c[0]), int(c[1]), int(c[2]), int(a))

def ease_out_cubic(t):
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 3

def ease_in_out_cubic(t):
    t = clamp01(t)
    return 4*t*t*t if t < 0.5 else 1.0 - ((-2*t + 2)**3) / 2.0

def ease_out_expo(t):
    t = clamp01(t)
    return 1.0 if t >= 1.0 else 1.0 - pow(2.0, -10.0 * t)

def ease_out_back(t, s=1.55):
    t = clamp01(t)
    c3 = s + 1.0
    return 1.0 + c3 * ((t - 1.0) ** 3) + s * ((t - 1.0) ** 2)

def spring_bounce(t, freq=2.0, decay=5.2):
    t = clamp01(t)
    if t <= 0.0: return 0.0
    if t >= 1.0: return 1.0
    return 1.0 - math.exp(-decay * t) * math.cos(freq * math.pi * 2.0 * t)

def sub_progress(t, start, end):
    if end <= start:
        return 1.0 if t >= end else 0.0
    return clamp01((t - start) / (end - start))

def stagger(t, idx, total, span=0.45):
    if total <= 1:
        return sub_progress(t, 0.0, span)
    start = idx * ((1.0 - span) / max(1, total - 1))
    return sub_progress(t, start, min(1.0, start + span))

def fmt_money(val):
    v = float(val)
    sign = "-" if v < 0 else ""
    av = abs(v)
    if av >= 1_000_000:
        return f"{sign}${av/1_000_000:.2f}M"
    elif av >= 1000:
        return f"{sign}${av:,.0f}"
    return f"{sign}${av:.0f}"

# =============================================================================
# 3. COMPOSITING, SHADOW CACHE & 2X SUPERSAMPLED VECTOR ENGINE
# =============================================================================
def alpha_blend_rgba_onto_bgr(dst_bgr, src_rgba, x=0, y=0):
    H, W = dst_bgr.shape[:2]
    sh, sw = src_rgba.shape[:2]
    x0, y0 = int(round(x)), int(round(y))
    x1, y1 = x0 + sw, y0 + sh
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(W, x1), min(H, y1)
    if cx0 >= cx1 or cy0 >= cy1:
        return dst_bgr

    sx0, sy0 = cx0 - x0, cy0 - y0
    sx1, sy1 = sx0 + (cx1 - cx0), sy0 + (cy1 - cy0)
    src_crop = src_rgba[sy0:sy1, sx0:sx1]
    alpha = src_crop[:, :, 3:4].astype(np.float32) / 255.0
    src_bgr = src_crop[:, :, 2::-1].astype(np.float32)

    if dst_bgr.shape[2] == 4:
        dst_crop = dst_bgr[cy0:cy1, cx0:cx1, :3].astype(np.float32)
        dst_a = dst_bgr[cy0:cy1, cx0:cx1, 3:4].astype(np.float32) / 255.0
        out_a = alpha + dst_a * (1.0 - alpha)
        safe_a = np.maximum(out_a, 1e-5)
        out_rgb = (src_bgr * alpha + dst_crop * dst_a * (1.0 - alpha)) / safe_a
        dst_bgr[cy0:cy1, cx0:cx1, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
        dst_bgr[cy0:cy1, cx0:cx1, 3:4] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)
        return dst_bgr

    dst_crop = dst_bgr[cy0:cy1, cx0:cx1].astype(np.float32)
    blended = dst_crop * (1.0 - alpha) + src_bgr * alpha
    dst_bgr[cy0:cy1, cx0:cx1] = np.clip(blended, 0, 255).astype(np.uint8)
    return dst_bgr

class SupersampledOverlay:
    def __init__(self, w, h, scale=2):
        self.w, self.h, self.s = int(w), int(h), int(scale)
        self.img = Image.new('RGBA', (self.w * self.s, self.h * self.s), (0, 0, 0, 0))
        self.draw = ImageDraw.Draw(self.img)

    def rounded_rect(self, xy, radius, fill=None, outline=None, width=1):
        x0, y0, x1, y1 = [v * self.s for v in xy]
        if x1 <= x0 or y1 <= y0:
            return
        r = min(radius * self.s, max(0, (x1 - x0) / 2), max(0, (y1 - y0) / 2))
        self.draw.rounded_rectangle(
            [x0, y0, x1, y1], radius=r, fill=fill, outline=outline,
            width=max(1, int(round(width * self.s))) if outline else 0
        )

    def circle(self, cx, cy, r, fill=None, outline=None, width=1):
        s = self.s
        self.draw.ellipse(
            [(cx - r)*s, (cy - r)*s, (cx + r)*s, (cy + r)*s],
            fill=fill, outline=outline,
            width=max(1, int(round(width * s))) if outline else 0
        )

    def line(self, pts, fill, width=2, joint='curve'):
        s = self.s
        self.draw.line([(p[0]*s, p[1]*s) for p in pts], fill=fill, width=max(1, int(round(width * s))), joint=joint)

    def polygon(self, pts, fill=None, outline=None, width=1):
        s = self.s
        self.draw.polygon([(p[0]*s, p[1]*s) for p in pts], fill=fill, outline=outline,
                          width=max(1, int(round(width * s))) if outline else 0)

    def text(self, xy, txt, role='ui_bold', size=24, fill=PALETTE['ink'], anchor='lt'):
        f = get_font(role, size * self.s)
        self.draw.text((xy[0]*self.s, xy[1]*self.s), txt, font=f, fill=fill, anchor=anchor)

    def text_bbox(self, txt, role='ui_bold', size=24):
        f = get_font(role, size)
        bb = f.getbbox(txt)
        return (bb[2] - bb[0], bb[3] - bb[1])

    def pill(self, x, y, txt, role='ui_bold', size=18, bg=PALETTE['cobalt_soft'], fg=PALETTE['cobalt'],
             pad_x=16, pad_y=8, border=None, center=False):
        tw, th = self.text_bbox(txt, role, size)
        pw, ph = tw + pad_x * 2, th + pad_y * 2 + 4
        x0 = x - pw / 2 if center else x
        y0 = y - ph / 2 if center else y
        self.rounded_rect((x0, y0, x0 + pw, y0 + ph), ph / 2, fill=bg, outline=border, width=1.6 if border else 0)
        self.text((x0 + pw / 2, y0 + ph / 2), txt, role=role, size=size, fill=fg, anchor='mm')
        return (x0, y0, pw, ph)

    def composite_onto(self, dst_bgr, x=0, y=0, opacity=1.0):
        arr = np.array(self.img)
        if self.s > 1:
            arr = cv2.resize(arr, (self.w, self.h), interpolation=cv2.INTER_AREA)
        if opacity < 0.999:
            arr[:, :, 3] = (arr[:, :, 3].astype(np.float32) * clamp01(opacity)).astype(np.uint8)
        return alpha_blend_rgba_onto_bgr(dst_bgr, arr, x, y)

_SHADOW_CACHE = {}

def draw_soft_card_shadow(dst_bgr, x, y, w, h, radius=24, shadow_alpha=0.14, y_offset=14, blur=24, tint=(28, 35, 65)):
    pad = blur * 2 + 12
    iw, ih, ir = int(round(w)), int(round(h)), int(round(radius))
    key = (iw, ih, ir, blur)
    if key not in _SHADOW_CACHE:
        mw, mh = iw + pad * 2, ih + pad * 2
        pm = Image.new('L', (mw, mh), 0)
        ImageDraw.Draw(pm).rounded_rectangle([pad, pad, pad + iw, pad + ih], radius=ir, fill=255)
        mask = np.array(pm)
        k = int(blur * 2) | 1
        b1 = cv2.GaussianBlur(mask, (k, k), sigmaX=blur * 0.55).astype(np.float32) / 255.0
        b2 = cv2.GaussianBlur(mask, (15, 15), sigmaX=4.0).astype(np.float32) / 255.0
        _SHADOW_CACHE[key] = np.clip(b1 + b2 * 0.45, 0.0, 1.0)
    base_alpha = _SHADOW_CACHE[key]
    mh, mw = base_alpha.shape
    rgba = np.empty((mh, mw, 4), dtype=np.uint8)
    rgba[:, :, 0], rgba[:, :, 1], rgba[:, :, 2] = tint
    rgba[:, :, 3] = np.clip(base_alpha * shadow_alpha * 255.0, 0, 255).astype(np.uint8)
    return alpha_blend_rgba_onto_bgr(dst_bgr, rgba, x - pad, y - pad + y_offset)

def draw_tactile_card(dst_bgr, x, y, w, h, radius=26, fill=PALETTE['card_white'],
                      border=PALETTE['border_warm'], border_w=1.8, shadow_alpha=0.13,
                      accent_top=None, accent_left=None, scale=1.0, opacity=1.0):
    if opacity <= 0.01 or scale <= 0.02:
        return dst_bgr
    cw, ch = w * scale, h * scale
    cx, cy = x + (w - cw) / 2.0, y + (h - ch) / 2.0
    draw_soft_card_shadow(dst_bgr, cx, cy, cw, ch, radius=radius*scale, shadow_alpha=shadow_alpha*opacity, y_offset=14*scale, blur=24)

    ov = SupersampledOverlay(int(math.ceil(cw + 8)), int(math.ceil(ch + 8)), scale=2)
    ov.rounded_rect((4, 4, 4 + cw, 4 + ch), radius * scale, fill=fill, outline=border, width=border_w)
    if accent_top is not None:
        ov.rounded_rect((4 + 26*scale, 4, 4 + cw - 26*scale, 4 + 7*scale), 3.5*scale, fill=accent_top)
    if accent_left is not None:
        ov.rounded_rect((4, 4 + 24*scale, 4 + 8*scale, 4 + ch - 24*scale), 4*scale, fill=accent_left)
    return ov.composite_onto(dst_bgr, cx - 4, cy - 4, opacity=opacity)

def matisse_blob_points(cx, cy, rx, ry, lobes=5, wobble=0.22, phase=0.0, n_pts=72):
    pts = []
    for i in range(n_pts):
        ang = (2 * math.pi * i) / n_pts
        r_mod = 1.0 + wobble * math.sin(lobes * ang + phase) + (wobble * 0.45) * math.cos((lobes - 2) * ang - phase * 0.7)
        pts.append((cx + math.cos(ang) * rx * r_mod, cy + math.sin(ang) * ry * r_mod))
    return pts

def draw_highlighter_stroke(ov, x0, y0, x1, y1, color=PALETTE['marigold'], alpha=145, progress=1.0, thickness=34):
    p = ease_out_cubic(progress)
    if p <= 0.01:
        return
    cur_x1 = x0 + (x1 - x0) * p
    n = 18
    top_pts, bot_pts = [], []
    for i in range(n + 1):
        u = i / n
        px = x0 + (cur_x1 - x0) * u
        py = y0 + (y1 - y0) * u + math.sin(u * math.pi * 1.4) * 3.0
        half_t = thickness * 0.5 * (0.85 + 0.25 * math.sin(u * math.pi))
        top_pts.append((px + 5.0, py - half_t))
        bot_pts.append((px - 5.0, py + half_t))
    ov.polygon(top_pts + list(reversed(bot_pts)), fill=with_alpha(color, alpha))

def draw_vector_icon(ov, kind, cx, cy, size, color=PALETTE['ink'], bg=None, progress=1.0):
    p = clamp01(progress)
    if bg is not None:
        ov.circle(cx, cy, size * 0.68, fill=bg)
    r = size * 0.45
    if kind == 'check':
        p1, p2, p3 = (cx - r*0.55, cy + r*0.05), (cx - r*0.12, cy + r*0.48), (cx + r*0.62, cy - r*0.42)
        if p <= 0.4:
            u = p / 0.4
            ov.line([p1, (p1[0] + (p2[0]-p1[0])*u, p1[1] + (p2[1]-p1[1])*u)], fill=color, width=max(2.5, size*0.14))
        else:
            u = (p - 0.4) / 0.6
            ov.line([p1, p2, (p2[0] + (p3[0]-p2[0])*u, p2[1] + (p3[1]-p2[1])*u)], fill=color, width=max(2.5, size*0.14))
    elif kind == 'dollar_bill':
        bw, bh = r * 1.9, r * 1.1
        ov.rounded_rect((cx - bw/2, cy - bh/2, cx + bw/2, cy + bh/2), 5, fill=PALETTE['emerald_soft'], outline=color, width=2.4)
        ov.circle(cx, cy, bh * 0.28, fill=PALETTE['emerald'])
        ov.text((cx, cy + 1), '$', role='ui_bold', size=int(max(10, bh*0.52)), fill=PALETTE['card_white'], anchor='mm')
    elif kind == 'lightbulb':
        ov.circle(cx, cy - r*0.12, r*0.52, fill=PALETTE['marigold'], outline=color, width=2.2)
        ov.rounded_rect((cx - r*0.24, cy + r*0.34, cx + r*0.24, cy + r*0.66), 3, fill=PALETTE['slate'], outline=color, width=1.6)
    elif kind == 'shield':
        pts = [(cx, cy - r*0.72), (cx + r*0.62, cy - r*0.45), (cx + r*0.52, cy + r*0.22),
               (cx, cy + r*0.75), (cx - r*0.52, cy + r*0.22), (cx - r*0.62, cy - r*0.45)]
        ov.polygon(pts, fill=PALETTE['cobalt_soft'], outline=color, width=2.2)
        draw_vector_icon(ov, 'check', cx, cy, size*0.55, color=color)
    elif kind == 'spark':
        pts = [(cx + math.cos(i*math.pi/4)*(r*0.78 if i%2==0 else r*0.20),
                cy + math.sin(i*math.pi/4)*(r*0.78 if i%2==0 else r*0.20)) for i in range(8)]
        ov.polygon(pts, fill=color)

def wrap_text_lines(text, role, size, max_width):
    f = get_font(role, size)
    lines, cur = [], ""
    for w in text.split():
        test = (cur + " " + w).strip()
        bb = f.getbbox(test)
        if (bb[2] - bb[0]) <= max_width or not cur:
            cur = test
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines

# =============================================================================
# 4. ANIMATED BACKGROUNDS & TRANSITIONS (6 ASSETS)
# =============================================================================
_GRAIN_CACHE = {}

def get_paper_grain(w, h, strength=2.2, seed=42):
    key = (w, h, strength, seed)
    if key not in _GRAIN_CACHE:
        rng = np.random.default_rng(seed)
        small = rng.normal(0, strength * 0.65, (max(8, h // 3), max(8, w // 3), 1)).astype(np.float32)
        coarse = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        fine = rng.normal(0, strength * 0.55, (h, w, 1)).astype(np.float32)
        if coarse.ndim == 2:
            coarse = coarse[:, :, None]
        _GRAIN_CACHE[key] = np.repeat(coarse + fine, 3, axis=2)
    return _GRAIN_CACHE[key]

def apply_soft_radial_glow(canvas_bgr, cx, cy, radius, rgb_color, intensity=0.22):
    h, w = canvas_bgr.shape[:2]
    lw, lh = max(32, w // 8), max(32, h // 8)
    ys, xs = np.mgrid[0:lh, 0:lw].astype(np.float32)
    xs *= (w / lw)
    ys *= (h / lh)
    d2 = ((xs - cx) ** 2 + (ys - cy) ** 2) / max(1.0, radius ** 2)
    glow = np.exp(-d2 * 2.2) * intensity
    glow_full = cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, None]
    col_bgr = np.array(rgb_to_bgr(rgb_color), dtype=np.float32).reshape(1, 1, 3)
    out = canvas_bgr.astype(np.float32) * (1.0 - glow_full) + col_bgr * glow_full
    return np.clip(out, 0, 255).astype(np.uint8)

def _draw_matisse_cutout_shape(ov, cx, cy, rx, ry, lobes, phase, fill_rgba, shadow_offset=(8, 12)):
    pts = matisse_blob_points(cx, cy, rx, ry, lobes=lobes, wobble=0.22, phase=phase, n_pts=72)
    ov.polygon([(p[0] + shadow_offset[0], p[1] + shadow_offset[1]) for p in pts], fill=(24, 30, 56, 20))
    ov.polygon(pts, fill=fill_rgba)

class PaperNotebookBg:
    def __init__(self, w=1920, h=1080, ruled=True, grid=True):
        self.w, self.h, self.ruled, self.grid = w, h, ruled, grid
        self._base = None

    def _build_base(self):
        sc = self.w / 1920.0
        base = np.full((self.h, self.w, 3), rgb_to_bgr(PALETTE['cream']), dtype=np.uint8)
        base = apply_soft_radial_glow(base, self.w * 0.22, self.h * 0.2, self.w * 0.65, PALETTE['butter'], 0.45)
        base = np.clip(base.astype(np.float32) + get_paper_grain(self.w, self.h, 2.2), 0, 255).astype(np.uint8)
        step = max(22, int(round(48 * sc)))
        if self.grid:
            for x in range(0, self.w, step):
                cv2.line(base, (x, 0), (x, self.h), rgb_to_bgr((238, 233, 222)), 1)
        if self.ruled:
            for y in range(0, self.h, step):
                cv2.line(base, (0, y), (self.w, y), rgb_to_bgr((228, 234, 245)), 1)
        mx = int(self.w * 0.068)
        cv2.line(base, (mx, 0), (mx, self.h), rgb_to_bgr((246, 190, 178)), max(1, int(2*sc)))
        cv2.line(base, (mx + max(3, int(6*sc)), 0), (mx + max(3, int(6*sc)), self.h), rgb_to_bgr((249, 212, 204)), 1)
        pr = max(7, int(round(16 * sc)))
        for py in [int(self.h * 0.2), int(self.h * 0.5), int(self.h * 0.8)]:
            cv2.circle(base, (int(mx * 0.48), py), pr + 2, rgb_to_bgr((218, 212, 198)), -1, cv2.LINE_AA)
            cv2.circle(base, (int(mx * 0.48), py), pr, rgb_to_bgr((244, 240, 231)), -1, cv2.LINE_AA)
        self._base = base

    def render(self, t=0.0):
        if self._base is None: self._build_base()
        sc = self.w / 1920.0
        frame = self._base.copy()
        drift, drift2 = math.sin(t * math.pi * 2.0), math.cos(t * math.pi * 2.0)
        ov = SupersampledOverlay(self.w, self.h, scale=1)
        _draw_matisse_cutout_shape(ov, self.w * 0.95 + drift * 18 * sc, self.h * 0.08 + drift2 * 14 * sc,
                                   240 * sc, 185 * sc, 5, 0.4 + t * 1.1, with_alpha(PALETTE['marigold'], 58))
        _draw_matisse_cutout_shape(ov, self.w * 0.93 - drift2 * 15 * sc, self.h * 0.92 + drift * 16 * sc,
                                   260 * sc, 170 * sc, 4, 1.8 - t * 0.9, with_alpha(PALETTE['cobalt'], 44))
        _draw_matisse_cutout_shape(ov, self.w * 0.04 + drift * 10 * sc, self.h * 0.94 - drift2 * 12 * sc,
                                   180 * sc, 150 * sc, 6, 2.2 + t * 0.8, with_alpha(PALETTE['emerald'], 46))
        return ov.composite_onto(frame)

class CurrencyWatermarkBg:
    def __init__(self, w=1920, h=1080):
        self.w, self.h, self._base = w, h, None

    def _build_base(self):
        sc = self.w / 1920.0
        base = np.full((self.h, self.w, 3), rgb_to_bgr(PALETTE['mint_paper']), dtype=np.uint8)
        base = apply_soft_radial_glow(base, self.w * 0.5, self.h * 0.45, self.w * 0.72, PALETTE['cream'], 0.65)
        base = apply_soft_radial_glow(base, self.w * 0.85, self.h * 0.15, self.w * 0.45, PALETTE['butter'], 0.38)
        base = np.clip(base.astype(np.float32) + get_paper_grain(self.w, self.h, 2.0, seed=99), 0, 255).astype(np.uint8)
        xs = np.linspace(0, self.w, 260)
        amp = 24 * sc
        for k in range(-2, 16):
            y_base = k * (82 * sc)
            ys1 = y_base + amp * np.sin(xs * (0.010 / max(0.3, sc)) + k * 0.55)
            ys2 = y_base + amp * np.sin(xs * (0.010 / max(0.3, sc)) + k * 0.55 + math.pi)
            cv2.polylines(base, [np.column_stack([xs, ys1]).astype(np.int32)], False, rgb_to_bgr((214, 236, 225)), 1, cv2.LINE_AA)
            cv2.polylines(base, [np.column_stack([xs, ys2]).astype(np.int32)], False, rgb_to_bgr((223, 241, 232)), 1, cv2.LINE_AA)
        m = int(34 * sc)
        cv2.rectangle(base, (m, m), (self.w - m, self.h - m), rgb_to_bgr((200, 227, 214)), max(1, int(2*sc)), cv2.LINE_AA)
        cv2.rectangle(base, (m+int(8*sc), m+int(8*sc)), (self.w - m - int(8*sc), self.h - m - int(8*sc)), rgb_to_bgr((214, 236, 225)), 1, cv2.LINE_AA)
        self._base = base

    def render(self, t=0.0):
        if self._base is None: self._build_base()
        sc = self.w / 1920.0
        frame = self._base.copy()
        ov = SupersampledOverlay(self.w, self.h, scale=1)
        cols, rows = 4, 3
        dx, dy = (t * 220 * sc) % (self.w / cols), (t * 140 * sc) % (self.h / rows)
        for r in range(-1, rows + 2):
            for c in range(-1, cols + 2):
                cx = c * (self.w / cols) + dx + (r % 2) * (200 * sc)
                cy = r * (self.h / rows) + dy + math.sin((c + r) * 1.7 + t * 4) * 12 * sc
                if (r + c) % 2 == 0:
                    bw, bh = 210 * sc, 102 * sc
                    ang = -0.18 + 0.06 * math.sin(c + r + t * 3)
                    ca, sa = math.cos(ang), math.sin(ang)
                    rot = lambda px, py: (cx + px*ca - py*sa, cy + px*sa + py*ca)
                    rect = [rot(-bw/2, -bh/2), rot(bw/2, -bh/2), rot(bw/2, bh/2), rot(-bw/2, bh/2)]
                    inner = [rot(-bw/2+10*sc, -bh/2+10*sc), rot(bw/2-10*sc, -bh/2+10*sc),
                             rot(bw/2-10*sc, bh/2-10*sc), rot(-bw/2+10*sc, bh/2-10*sc)]
                    ov.polygon(rect, fill=with_alpha(PALETTE['emerald'], 16), outline=with_alpha(PALETTE['teal'], 38), width=1.6*sc)
                    ov.polygon(inner, outline=with_alpha(PALETTE['teal'], 26), width=1.0*sc)
                    ov.circle(cx, cy, 26 * sc, fill=with_alpha(PALETTE['emerald'], 20), outline=with_alpha(PALETTE['teal'], 40), width=1.2*sc)
                    ov.text((cx, cy + 1), '$', role='serif_bold', size=int(max(12, 32*sc)), fill=with_alpha(PALETTE['teal'], 58), anchor='mm')
                else:
                    cr = 42 * sc
                    ov.circle(cx, cy, cr, fill=with_alpha(PALETTE['marigold'], 18), outline=with_alpha(PALETTE['marigold'], 48), width=1.6*sc)
                    ov.circle(cx, cy, cr * 0.74, outline=with_alpha(PALETTE['marigold'], 34), width=1.0*sc)
                    ov.text((cx, cy + 1), '%', role='ui_bold', size=int(max(11, 28*sc)), fill=with_alpha(PALETTE['marigold'], 70), anchor='mm')
        return ov.composite_onto(frame)

class MatisseCutoutStudioBg:
    def __init__(self, w=1920, h=1080):
        self.w, self.h, self._base = w, h, None

    def _build_base(self):
        base = np.full((self.h, self.w, 3), rgb_to_bgr(PALETTE['cream']), dtype=np.uint8)
        base = apply_soft_radial_glow(base, self.w * 0.18, self.h * 0.25, self.w * 0.55, PALETTE['peach_paper'], 0.52)
        base = apply_soft_radial_glow(base, self.w * 0.85, self.h * 0.78, self.w * 0.55, PALETTE['sky_paper'], 0.52)
        self._base = np.clip(base.astype(np.float32) + get_paper_grain(self.w, self.h, 2.2, seed=7), 0, 255).astype(np.uint8)

    def render(self, t=0.0):
        if self._base is None: self._build_base()
        sc = self.w / 1920.0
        frame = self._base.copy()
        s1, c1 = math.sin(t * math.pi * 2), math.cos(t * math.pi * 2)
        ov = SupersampledOverlay(self.w, self.h, scale=1)
        _draw_matisse_cutout_shape(ov, self.w * 0.02 + s1 * 18 * sc, self.h * 0.11 + c1 * 14 * sc,
                                   240 * sc, 185 * sc, 5, 0.2 + t * 0.9, with_alpha(PALETTE['coral'], 205))
        _draw_matisse_cutout_shape(ov, self.w * 0.10 - c1 * 14 * sc, self.h * 0.01 + s1 * 10 * sc,
                                   145 * sc, 105 * sc, 4, 1.4 - t * 0.8, with_alpha(PALETTE['marigold'], 215))
        _draw_matisse_cutout_shape(ov, self.w * 0.98 - s1 * 20 * sc, self.h * 0.15 - c1 * 16 * sc,
                                   220 * sc, 250 * sc, 5, 2.1 + t * 1.1, with_alpha(PALETTE['cobalt'], 195))
        _draw_matisse_cutout_shape(ov, self.w * 0.95 + c1 * 16 * sc, self.h * 0.92 + s1 * 18 * sc,
                                   280 * sc, 175 * sc, 6, 0.8 - t * 0.9, with_alpha(PALETTE['emerald'], 185))
        _draw_matisse_cutout_shape(ov, self.w * 0.04 + c1 * 15 * sc, self.h * 0.93 - s1 * 14 * sc,
                                   215 * sc, 150 * sc, 4, 1.9 + t * 1.0, with_alpha(PALETTE['iris'], 175))
        for idx, (bx, by, col, sz) in enumerate([
            (0.22, 0.07, PALETTE['sky'], 22 * sc), (0.81, 0.08, PALETTE['berry'], 20 * sc),
            (0.79, 0.93, PALETTE['marigold'], 24 * sc), (0.20, 0.93, PALETTE['coral'], 18 * sc),
        ]):
            px = self.w * bx + math.sin(t * math.pi * 2 + idx) * 16 * sc
            py = self.h * by + math.cos(t * math.pi * 2 + idx) * 12 * sc
            ov.circle(px, py, sz, fill=with_alpha(col, 200))
        return ov.composite_onto(frame)

class SunlitBlueprintDotBg:
    def __init__(self, w=1920, h=1080):
        self.w, self.h, self._base = w, h, None

    def _build_base(self):
        sc = self.w / 1920.0
        base = np.full((self.h, self.w, 3), rgb_to_bgr(PALETTE['sky_paper']), dtype=np.uint8)
        base = apply_soft_radial_glow(base, self.w * 0.5, self.h * 0.5, self.w * 0.78, PALETTE['card_white'], 0.78)
        base = np.clip(base.astype(np.float32) + get_paper_grain(self.w, self.h, 1.8, seed=17), 0, 255).astype(np.uint8)
        step = max(24, int(round(54 * sc)))
        r = max(1, int(round(2.2 * sc)))
        for yi, y in enumerate(range(step // 2, self.h, step)):
            for xi, x in enumerate(range(step // 2, self.w, step)):
                if xi % 4 == 0 and yi % 4 == 0:
                    d = max(4, int(6 * sc))
                    cv2.line(base, (x - d, y), (x + d, y), rgb_to_bgr((182, 198, 224)), 1, cv2.LINE_AA)
                    cv2.line(base, (x, y - d), (x, y + d), rgb_to_bgr((182, 198, 224)), 1, cv2.LINE_AA)
                else:
                    cv2.circle(base, (x, y), r, rgb_to_bgr((202, 214, 232)), -1, cv2.LINE_AA)
        self._base = base

    def render(self, t=0.0):
        if self._base is None: self._build_base()
        frame = self._base.copy()
        gx = self.w * (0.28 + 0.44 * (0.5 + 0.5 * math.sin(t * math.pi * 2)))
        gy = self.h * (0.28 + 0.30 * math.cos(t * math.pi * 2))
        frame = apply_soft_radial_glow(frame, gx, gy, self.w * 0.48, PALETTE['butter'], 0.32)
        return apply_soft_radial_glow(frame, self.w - gx, self.h - gy, self.w * 0.42, PALETTE['cobalt_soft'], 0.28)

class PeachBotanicalEditorialBg:
    def __init__(self, w=1920, h=1080):
        self.w, self.h, self._base = w, h, None

    def _build_base(self):
        base = np.full((self.h, self.w, 3), rgb_to_bgr(PALETTE['peach_paper']), dtype=np.uint8)
        base = apply_soft_radial_glow(base, self.w * 0.5, self.h * 0.48, self.w * 0.72, PALETTE['cream'], 0.72)
        self._base = np.clip(base.astype(np.float32) + get_paper_grain(self.w, self.h, 2.1, seed=33), 0, 255).astype(np.uint8)

    def render(self, t=0.0):
        if self._base is None: self._build_base()
        sc = self.w / 1920.0
        frame = self._base.copy()
        ov = SupersampledOverlay(self.w, self.h, scale=1)
        sway = math.sin(t * math.pi * 2) * 14 * sc
        ov.circle(self.w * 0.88 + sway, self.h * 0.16, 175 * sc, fill=with_alpha(PALETTE['marigold'], 55))
        ov.circle(self.w * 0.11 - sway, self.h * 0.84, 200 * sc, fill=with_alpha(PALETTE['coral'], 42))
        _draw_matisse_cutout_shape(ov, self.w * 0.90 - sway, self.h * 0.86, 220 * sc, 145 * sc,
                                   5, 0.6 + t, with_alpha(PALETTE['teal'], 48))
        return ov.composite_onto(frame)

class MatissePaperWipeTransition:
    def __init__(self, w=1920, h=1080):
        self.w, self.h = w, h

    def render(self, scene_a_bgr, scene_b_bgr, t=0.5):
        t = clamp01(t)
        out = scene_a_bgr.copy() if t < 0.5 else scene_b_bgr.copy()
        layers = [(0.0, 0.72, PALETTE['marigold']), (0.10, 0.86, PALETTE['cobalt']), (0.22, 1.00, PALETTE['emerald'])]
        ov = SupersampledOverlay(self.w, self.h, scale=1)
        for idx, (s, e, col) in enumerate(layers):
            u = ease_in_out_cubic((t - s) / (e - s))
            if 0.01 < u < 0.99:
                x_lead = -self.w*0.12 + (self.w * 1.32) * u
                x_tail = x_lead - (self.w * 0.48)
                pts, spts = [], []
                for k in range(19):
                    yy = self.h * (k / 18.0)
                    wave = (self.w * 0.025) * math.sin(k * 0.7 + idx * 1.5 + t * 4.0)
                    pts.append((x_lead + wave, yy))
                    spts.append((x_lead + wave + 16, yy + 6))
                for k in range(18, -1, -1):
                    yy = self.h * (k / 18.0)
                    wave = (self.w * 0.02) * math.cos(k * 0.6 + idx * 2.1)
                    pts.append((x_tail + wave, yy))
                    spts.append((x_tail + wave, yy))
                ov.polygon(spts, fill=(20, 25, 45, 36))
                ov.polygon(pts, fill=with_alpha(col, 248))
        return ov.composite_onto(out)

# =============================================================================
# 5. KINETIC TYPOGRAPHY, DEFINITIONS, CALLOUTS, CHAPTERS & QUOTES (6 ASSETS)
# =============================================================================
class KineticHeroTitle:
    def __init__(self, eyebrow="INVESTING 101", line1="How To Build", line2="Real Wealth",
                 highlight_phrase="Real Wealth", subtitle="No day-trading, no stress, no Wall Street jargon.",
                 highlight_color=PALETTE['marigold'], accent_color=PALETTE['cobalt']):
        self.eyebrow, self.line1, self.line2 = eyebrow, line1, line2
        self.highlight_phrase, self.subtitle = highlight_phrase, subtitle
        self.highlight_color, self.accent_color = highlight_color, accent_color

    def render(self, frame_bgr, cx, cy, w=1200, h=420, t=1.0):
        t = clamp01(t)
        p_eye = ease_out_back(sub_progress(t, 0.0, 0.35))
        p_l1 = ease_out_expo(sub_progress(t, 0.10, 0.55))
        p_l2 = ease_out_expo(sub_progress(t, 0.22, 0.68))
        p_hi = sub_progress(t, 0.42, 0.85)
        p_sub = ease_out_cubic(sub_progress(t, 0.55, 1.0))

        ov = SupersampledOverlay(int(w), int(h), scale=2)
        mid_x = w / 2.0
        if p_eye > 0.02:
            ov.pill(mid_x, 48 + (1.0 - p_eye) * 18, self.eyebrow, role='ui_bold', size=20,
                    bg=PALETTE['cobalt_soft'], fg=self.accent_color, pad_x=22, pad_y=10,
                    border=with_alpha(self.accent_color, 70), center=True)
        if p_l1 > 0.02:
            ov.text((mid_x, 134 + (1.0 - p_l1) * 42), self.line1, role='display', size=86,
                    fill=with_alpha(PALETTE['ink'], int(255 * clamp01(p_l1))), anchor='mm')
        y2 = 234 + (1.0 - p_l2) * 46
        if p_l2 > 0.02:
            tw2, _ = ov.text_bbox(self.line2, 'display', 88)
            if self.highlight_phrase and self.highlight_phrase in self.line2:
                idx = self.line2.find(self.highlight_phrase)
                pre = self.line2[:idx]
                pre_w, _ = ov.text_bbox(pre, 'display', 88) if pre else (0, 0)
                hi_w, _ = ov.text_bbox(self.highlight_phrase, 'display', 88)
                x_start = mid_x - tw2 / 2.0 + pre_w - 14
                draw_highlighter_stroke(ov, x_start, y2 + 12, x_start + hi_w + 28, y2 + 10,
                                        color=self.highlight_color, alpha=175, progress=p_hi, thickness=54)
            ov.text((mid_x, y2), self.line2, role='display', size=88,
                    fill=with_alpha(PALETTE['ink'], int(255 * clamp01(p_l2))), anchor='mm')
        if p_sub > 0.02:
            y_sub = 330 + (1.0 - p_sub) * 20
            ov.text((mid_x, y_sub), self.subtitle, role='serif_italic', size=34,
                    fill=with_alpha(PALETTE['ink_soft'], int(255 * p_sub)), anchor='mm')
            sub_w, _ = ov.text_bbox(self.subtitle, 'serif_italic', 34)
            b_r = 9 * spring_bounce(sub_progress(t, 0.65, 1.0))
            ov.circle(mid_x - sub_w/2 - 28, y_sub, b_r, fill=PALETTE['coral'])
            ov.circle(mid_x + sub_w/2 + 28, y_sub, b_r, fill=PALETTE['emerald'])
        return ov.composite_onto(frame_bgr, cx - w / 2.0, cy - h / 2.0)

class HighlighterDefinitionCard:
    def __init__(self, term="INDEX FUND", badge="PLAIN ENGLISH",
                 explanation="Like buying one giant fruit basket containing tiny pieces of America's 500 biggest companies.",
                 example="Instead of guessing 1 winner, you own ALL of them automatically.", accent=PALETTE['iris']):
        self.term, self.badge, self.explanation, self.example, self.accent = term, badge, explanation, example, accent

    def render(self, frame_bgr, x, y, w=640, h=320, t=1.0):
        t = clamp01(t)
        sc = 0.88 + 0.12 * ease_out_back(sub_progress(t, 0.0, 0.45))
        op = ease_out_cubic(sub_progress(t, 0.0, 0.30))
        if op <= 0.01: return frame_bgr
        out = draw_tactile_card(frame_bgr, x, y, w, h, radius=28, accent_left=self.accent, scale=sc, opacity=op)
        ov = SupersampledOverlay(int(w), int(h), scale=2)
        draw_vector_icon(ov, 'lightbulb', 58, 56, 36 * spring_bounce(sub_progress(t, 0.15, 0.65)), color=PALETTE['ink'], bg=PALETTE['marigold_soft'])
        ov.pill(98, 38, self.badge, role='ui_bold', size=15, bg=PALETTE['iris_soft'], fg=self.accent, pad_x=14, pad_y=6)
        if sub_progress(t, 0.15, 0.55) > 0.02:
            tw, _ = ov.text_bbox(self.term, 'display', 38)
            draw_highlighter_stroke(ov, 38, 128, 38 + tw + 16, 126, PALETTE['marigold'], 155, sub_progress(t, 0.3, 0.7), 28)
            ov.text((42, 120), self.term, role='display', size=38, fill=PALETTE['ink'], anchor='lm')
        p_txt = ease_out_cubic(sub_progress(t, 0.35, 0.8))
        if p_txt > 0.02:
            for i, ln in enumerate(wrap_text_lines(self.explanation, 'ui_med', 22, w - 84)[:3]):
                ov.text((42, 166 + i * 31), ln, role='ui_med', size=22, fill=with_alpha(PALETTE['ink_soft'], int(255 * p_txt)), anchor='lt')
        p_ex = ease_out_cubic(sub_progress(t, 0.55, 1.0))
        if p_ex > 0.02 and self.example:
            ov.rounded_rect((34, h - 62, w - 34, h - 22), 12, fill=PALETTE['emerald_soft'])
            draw_vector_icon(ov, 'check', 56, h - 42, 20, color=PALETTE['emerald'], progress=p_ex)
            ov.text((76, h - 42), self.example, role='ui_bold', size=16, fill=with_alpha(PALETTE['teal'], int(255 * p_ex)), anchor='lm')
        return ov.composite_onto(out, x, y, opacity=op)

class LowerThirdBadge:
    def __init__(self, title="THE 80-IQ GOLDEN RULE", subtitle="Time in the market beats timing the market.",
                 accent=PALETTE['emerald'], icon='shield'):
        self.title, self.subtitle, self.accent, self.icon = title, subtitle, accent, icon

    def render(self, frame_bgr, x, y, w=660, h=115, t=1.0):
        t = clamp01(t)
        p_slide = ease_out_expo(sub_progress(t, 0.0, 0.55))
        if p_slide <= 0.02: return frame_bgr
        dx = -60 * (1.0 - p_slide)
        out = draw_tactile_card(frame_bgr, x + dx, y, w, h, radius=22, accent_left=self.accent, shadow_alpha=0.14*p_slide, opacity=p_slide)
        ov = SupersampledOverlay(int(w), int(h), scale=2)
        draw_vector_icon(ov, self.icon, 58, h / 2, 42 * spring_bounce(sub_progress(t, 0.18, 0.72)), color=self.accent, bg=PALETTE['emerald_soft'])
        ov.text((104, 34), self.title, role='ui_bold', size=18, fill=self.accent, anchor='lm')
        p_sub = ease_out_cubic(sub_progress(t, 0.30, 0.90))
        ov.text((104, 68), self.subtitle, role='ui_bold', size=23, fill=with_alpha(PALETTE['ink'], int(255*p_sub)), anchor='lm')
        return ov.composite_onto(out, x + dx, y, opacity=p_slide)

class HandDrawnCalloutAnnotation:
    def __init__(self, label="FREE MONEY!", color=PALETTE['coral']):
        self.label, self.color = label, color

    def render(self, frame_bgr, target_x, target_y, offset_x=150, offset_y=-110, ring_radius=34, t=1.0):
        t = clamp01(t)
        p_ring = ease_out_cubic(sub_progress(t, 0.0, 0.45))
        p_arr = ease_out_cubic(sub_progress(t, 0.25, 0.72))
        p_pill = spring_bounce(sub_progress(t, 0.45, 0.95))
        pad = 220
        ox, oy = int(min(target_x, target_x + offset_x) - pad), int(min(target_y, target_y + offset_y) - pad)
        ow, oh = int(abs(offset_x) + pad * 2), int(abs(offset_y) + pad * 2)
        tx, ty, nx, ny = target_x - ox, target_y - oy, target_x - ox + offset_x, target_y - oy + offset_y
        ov = SupersampledOverlay(ow, oh, scale=2)

        if p_ring > 0.02:
            pts = [(tx + math.cos(-math.pi*0.6 + 2.15*math.pi*(i/41.0))*ring_radius*(1+0.08*math.sin((-math.pi*0.6 + 2.15*math.pi*(i/41.0))*3)),
                    ty + math.sin(-math.pi*0.6 + 2.15*math.pi*(i/41.0))*ring_radius*0.82*(1+0.08*math.sin((-math.pi*0.6 + 2.15*math.pi*(i/41.0))*3)))
                   for i in range(max(2, int(42 * p_ring)))]
            ov.line(pts, fill=with_alpha(self.color, 230), width=4.2)

        if p_arr > 0.02:
            p0 = (nx, ny + (22 if offset_y < 0 else -22))
            ang_to = math.atan2(ny - ty, nx - tx)
            p2 = (tx + math.cos(ang_to) * (ring_radius + 8), ty + math.sin(ang_to) * (ring_radius + 8))
            ctrl = ((p0[0] + p2[0]) * 0.5 + offset_y * 0.28, (p0[1] + p2[1]) * 0.5 - offset_x * 0.18)
            bpts = [((1-(i/24.0))**2*p0[0] + 2*(1-(i/24.0))*(i/24.0)*ctrl[0] + (i/24.0)**2*p2[0],
                     (1-(i/24.0))**2*p0[1] + 2*(1-(i/24.0))*(i/24.0)*ctrl[1] + (i/24.0)**2*p2[1])
                    for i in range(max(2, int(24 * p_arr)) + 1)]
            ov.line(bpts, fill=self.color, width=4.0)
            if p_arr > 0.85 and len(bpts) >= 2:
                tip, prev = bpts[-1], bpts[-3] if len(bpts) >= 3 else bpts[-2]
                a = math.atan2(tip[1] - prev[1], tip[0] - prev[0])
                ov.line([(tip[0] - 15*math.cos(a-0.55), tip[1] - 15*math.sin(a-0.55)), tip,
                         (tip[0] - 15*math.cos(a+0.55), tip[1] - 15*math.sin(a+0.55))], fill=self.color, width=4.0)

        if p_pill > 0.05:
            tw, th = ov.text_bbox(self.label, 'hand', 28)
            pw, ph = (tw + 38) * p_pill, (th + 20) * p_pill
            ov.rounded_rect((nx - pw/2 + 4, ny - ph/2 + 6, nx + pw/2 + 4, ny + ph/2 + 6), ph/2, fill=(24, 30, 50, 42))
            ov.rounded_rect((nx - pw/2, ny - ph/2, nx + pw/2, ny + ph/2), ph/2, fill=self.color, outline=PALETTE['card_white'], width=2.4)
            if p_pill > 0.5:
                ov.text((nx, ny), self.label, role='hand', size=int(28 * min(1.0, p_pill)), fill=PALETTE['card_white'], anchor='mm')
        return ov.composite_onto(frame_bgr, ox, oy)

class ChapterProgressRail:
    def __init__(self, steps=None, active_idx=1):
        self.steps = steps or ["1. Cash Trap", "2. Snowball Math", "3. Your Simple Plan"]
        self.active_idx = active_idx

    def render(self, frame_bgr, cx, y, w=920, h=64, t=1.0):
        t = clamp01(t)
        p = ease_out_cubic(sub_progress(t, 0.0, 0.45))
        if p <= 0.02: return frame_bgr
        x = cx - w / 2.0
        out = draw_tactile_card(frame_bgr, x, y, w, h, radius=32, fill=PALETTE['card_white'],
                                border=PALETTE['border_warm'], shadow_alpha=0.10*p, opacity=p)
        ov = SupersampledOverlay(int(w), int(h), scale=2)
        slot_w = (w - 24) / len(self.steps)
        for i, label in enumerate(self.steps):
            sx = 12 + i * slot_w
            if i == self.active_idx:
                bp = spring_bounce(sub_progress(t, 0.25, 0.85))
                ov.rounded_rect((sx + 4, 8, sx + slot_w - 4, h - 8), 24, fill=with_alpha(PALETTE['cobalt'], int(255*clamp01(bp))))
                ov.text((sx + slot_w / 2, h / 2), label, role='ui_bold', size=19, fill=PALETTE['card_white'], anchor='mm')
            elif i < self.active_idx:
                ov.rounded_rect((sx + 4, 8, sx + slot_w - 4, h - 8), 24, fill=PALETTE['emerald_soft'])
                ov.text((sx + slot_w / 2, h / 2), label, role='ui_bold', size=18, fill=PALETTE['teal'], anchor='mm')
            else:
                ov.text((sx + slot_w / 2, h / 2), label, role='ui_med', size=18, fill=PALETTE['muted'], anchor='mm')
        return ov.composite_onto(out, x, y, opacity=p)

class QuoteWisdomCard:
    def __init__(self, quote="The stock market is a device for transferring money from the impatient to the patient.",
                 author="Warren Buffett", role_txt="World's Most Famous Investor", initials="WB", accent=PALETTE['cobalt']):
        self.quote, self.author, self.role_txt, self.initials, self.accent = quote, author, role_txt, initials, accent

    def render(self, frame_bgr, x, y, w=740, h=300, t=1.0):
        t = clamp01(t)
        p_card = ease_out_back(sub_progress(t, 0.0, 0.42))
        op = ease_out_cubic(sub_progress(t, 0.0, 0.25))
        if op <= 0.01: return frame_bgr
        out = draw_tactile_card(frame_bgr, x, y, w, h, radius=28, fill=PALETTE['card_white'],
                                accent_top=self.accent, scale=0.9 + 0.1*p_card, opacity=op)
        ov = SupersampledOverlay(int(w), int(h), scale=2)
        for qx in (44, 66):
            ov.circle(qx + 8, 56, 9, fill=with_alpha(self.accent, 110))
            ov.polygon([(qx + 1, 56), (qx + 16, 48), (qx + 8, 30)], fill=with_alpha(self.accent, 110))
        p_q = ease_out_cubic(sub_progress(t, 0.2, 0.72))
        lines = wrap_text_lines(self.quote, 'serif_bold', 28, w - 130)
        if p_q > 0.02:
            for i, ln in enumerate(lines[:4]):
                ly = 68 + i * 38
                if i == len(lines) - 1:
                    tw, _ = ov.text_bbox(ln, 'serif_bold', 28)
                    draw_highlighter_stroke(ov, 94, ly + 22, 94 + tw + 12, ly + 21, PALETTE['marigold'], 145, sub_progress(t, 0.45, 0.90), 16)
                ov.text((96, ly), ln, role='serif_bold', size=28, fill=with_alpha(PALETTE['ink'], int(255 * p_q)), anchor='lt')
        p_auth = ease_out_cubic(sub_progress(t, 0.50, 1.0))
        if p_auth > 0.02:
            ay = h - 54
            ov.circle(116, ay, 24, fill=self.accent)
            ov.text((116, ay), self.initials, role='ui_bold', size=18, fill=PALETTE['card_white'], anchor='mm')
            ov.text((152, ay - 9), self.author, role='ui_bold', size=20, fill=with_alpha(PALETTE['ink'], int(255 * p_auth)), anchor='lm')
            ov.text((152, ay + 14), self.role_txt, role='ui_reg', size=16, fill=with_alpha(PALETTE['slate'], int(255 * p_auth)), anchor='lm')
        return ov.composite_onto(out, x, y, opacity=op)

# =============================================================================
# 6. LAYMAN INVESTING CHARTS (6 ASSETS)
# =============================================================================
class WealthGrowthAreaChart:
    def __init__(self, title="Your $10,000 Over 25 Years", badge="S&P 500 INDEX",
                 years=None, values=None, milestones=None, line_color=PALETTE['cobalt']):
        self.title, self.badge, self.line_color = title, badge, line_color
        self.years = years or [2000, 2004, 2008, 2012, 2016, 2020, 2022, 2025]
        self.values = values or [10000, 12800, 8900, 17400, 29500, 46200, 41800, 74500]
        self.milestones = milestones or [
            (2, "2008 Crash\n(Stay Calm!)", PALETTE['coral']),
            (5, "2020 Dip\n(On Sale!)", PALETTE['marigold']),
            (7, "$74,500\n7.4x Money!", PALETTE['emerald']),
        ]

    def render(self, frame_bgr, x, y, w=880, h=480, t=1.0):
        t = clamp01(t)
        p_card = ease_out_back(sub_progress(t, 0.0, 0.30))
        op = ease_out_cubic(sub_progress(t, 0.0, 0.22))
        if op <= 0.01: return frame_bgr
        out = draw_tactile_card(frame_bgr, x, y, w, h, radius=28, accent_top=self.line_color, scale=0.92 + 0.08*p_card, opacity=op)
        ov = SupersampledOverlay(int(w), int(h), scale=2)
        ov.pill(38, 32, self.badge, role='ui_bold', size=14, bg=PALETTE['cobalt_soft'], fg=self.line_color, pad_x=14, pad_y=6)
        ov.text((38, 82), self.title, role='display', size=28, fill=PALETTE['ink'], anchor='lt')

        px0, py0, px1, py1 = 96, 148, w - 54, h - 62
        pw, ph = px1 - px0, py1 - py0
        max_v = max(self.values) * 1.15

        for i in range(5):
            frac = i / 4.0
            gy, val = py1 - frac * ph, frac * max_v
            for dx in range(int(px0), int(px1), 16):
                ov.line([(dx, gy), (min(px1, dx + 8), gy)], fill=with_alpha(PALETTE['border_warm'], 200), width=1.4)
            ov.text((px0 - 14, gy), f"${int(round(val/1000))}k" if val >= 1000 else "$0", role='mono_bold', size=15, fill=PALETTE['slate'], anchor='rm')
        for idx, yr in enumerate(self.years):
            ov.text((px0 + (idx / (len(self.years) - 1)) * pw, py1 + 24), str(yr), role='ui_bold', size=15, fill=PALETTE['slate'], anchor='mm')

        cs = CubicSpline(np.linspace(0, len(self.values) - 1, len(self.values)), np.array(self.values, dtype=np.float64), bc_type='natural')
        n_dense = 220
        u_dense = np.linspace(0, len(self.values) - 1, n_dense)
        y_dense = np.clip(cs(u_dense), 0, max_v)
        pts_all = [(px0 + (u / (len(self.values) - 1)) * pw, py1 - (val / max_v) * ph) for u, val in zip(u_dense, y_dense)]
        p_draw = ease_out_cubic(sub_progress(t, 0.18, 0.85))
        n_vis = max(2, int(round(p_draw * (len(pts_all) - 1))) + 1)
        vis_pts = pts_all[:n_vis]

        if len(vis_pts) >= 2 and p_draw > 0.02:
            for band, alpha_val in [(1.0, 26), (0.65, 34), (0.32, 42)]:
                ov.polygon([(px, py1 - (py1 - py) * band) for px, py in vis_pts] + [(vis_pts[-1][0], py1), (vis_pts[0][0], py1)],
                           fill=with_alpha(self.line_color, alpha_val))
            ov.line(vis_pts, fill=with_alpha(self.line_color, 55), width=12)
            ov.line(vis_pts, fill=self.line_color, width=5.0)
            tip_x, tip_y = vis_pts[-1]
            cur_val = float(np.clip(cs((n_vis - 1) / (n_dense - 1) * (len(self.values) - 1)), 0, max_v))
            ov.circle(tip_x, tip_y, 14 * (1.0 + 0.18 * math.sin(t * math.pi * 6)), fill=with_alpha(self.line_color, 55))
            ov.circle(tip_x, tip_y, 7.5, fill=PALETTE['card_white'], outline=self.line_color, width=3.5)
            val_txt = fmt_money(cur_val)
            tw, _ = ov.text_bbox(val_txt, 'mono_bold', 24)
            bx0 = w - 38 - (tw + 38)
            ov.rounded_rect((bx0, 30, w - 38, 82), 26, fill=PALETTE['emerald_soft'], outline=with_alpha(PALETTE['emerald'], 80), width=1.6)
            ov.text(((bx0 + w - 38)/2, 56), val_txt, role='mono_bold', size=24, fill=PALETTE['teal'], anchor='mm')

        for m_idx, m_lbl, m_col in self.milestones:
            m_frac = m_idx / (len(self.values) - 1)
            mp = spring_bounce(sub_progress(p_draw, m_frac, min(1.0, m_frac + 0.18)))
            if mp > 0.05:
                mx, my = px0 + m_frac * pw, py1 - (self.values[m_idx] / max_v) * ph
                ov.circle(mx, my, 8 * mp, fill=m_col, outline=PALETTE['card_white'], width=2.5)
                lines = m_lbl.split('\n')
                bw = max(ov.text_bbox(ln, 'ui_bold', 14)[0] for ln in lines) + 24
                bh = len(lines) * 18 + 14
                bx = min(w - bw - 18, max(px0 + 6, mx - bw / 2))
                by = max(py0 - 10, my - bh - 22)
                if m_idx == len(self.values) - 1:
                    bx, by = mx - bw - 16, my - bh * 0.35
                ov.line([(mx, my - 8), (bx + bw/2, by + bh)], fill=with_alpha(m_col, 160), width=2.0)
                ov.rounded_rect((bx, by, bx + bw, by + bh), 12, fill=PALETTE['card_white'], outline=m_col, width=2.0)
                for li, ln in enumerate(lines):
                    ov.text((bx + bw/2, by + 15 + li*18), ln, role='ui_bold', size=14, fill=m_col if li == 0 else PALETTE['ink'], anchor='mm')
        return ov.composite_onto(out, x, y, opacity=op)

class FriendlyCandlestickChart:
    def __init__(self, title="Zoom Out: Red Months Don't Matter", badge="MONTHLY PRICE VIEW"):
        self.title, self.badge = title, badge
        self.candles = [
            (100, 108, 96, 112), (108, 103, 99, 111), (103, 114, 101, 117),
            (114, 121, 111, 124), (121, 112, 108, 123), (112, 119, 110, 122),
            (119, 128, 117, 132), (128, 124, 120, 131), (124, 136, 122, 140),
            (136, 145, 133, 148), (145, 138, 134, 147), (138, 152, 137, 156),
            (152, 164, 149, 167), (164, 174, 160, 178),
        ]

    def render(self, frame_bgr, x, y, w=880, h=480, t=1.0):
        t = clamp01(t)
        p_card = ease_out_back(sub_progress(t, 0.0, 0.30))
        op = ease_out_cubic(sub_progress(t, 0.0, 0.22))
        if op <= 0.01: return frame_bgr
        out = draw_tactile_card(frame_bgr, x, y, w, h, radius=28, accent_top=PALETTE['emerald'], scale=0.92 + 0.08*p_card, opacity=op)
        ov = SupersampledOverlay(int(w), int(h), scale=2)
        ov.pill(38, 32, self.badge, role='ui_bold', size=14, bg=PALETTE['emerald_soft'], fg=PALETTE['teal'], pad_x=14, pad_y=6)
        ov.text((38, 82), self.title, role='display', size=28, fill=PALETTE['ink'], anchor='lt')
        ov.pill(w - 295, 34, "UP MONTH", role='ui_bold', size=13, bg=PALETTE['emerald_soft'], fg=PALETTE['teal'], pad_x=12, pad_y=5)
        ov.pill(w - 165, 34, "DOWN MONTH", role='ui_bold', size=13, bg=PALETTE['coral_soft'], fg=PALETTE['coral'], pad_x=12, pad_y=5)

        px0, py0, px1, py1 = 84, 144, w - 44, h - 64
        pw, ph = px1 - px0, py1 - py0
        vmin, vmax = 88.0, 186.0
        vy = lambda val: py1 - ((val - vmin) / (vmax - vmin)) * ph

        for val in [100, 125, 150, 175]:
            gy = vy(val)
            for dx in range(int(px0), int(px1), 16):
                ov.line([(dx, gy), (min(px1, dx + 8), gy)], fill=with_alpha(PALETTE['border_warm'], 190), width=1.3)
            ov.text((px0 - 12, gy), f"${val}", role='mono_bold', size=15, fill=PALETTE['slate'], anchor='rm')

        n = len(self.candles)
        slot_w = pw / n
        body_w = min(28, slot_w * 0.56)
        centers_y = []
        for i, (opn, cls, lo, hi) in enumerate(self.candles):
            cp = ease_out_back(stagger(sub_progress(t, 0.12, 0.78), i, n, span=0.35))
            cx = px0 + (i + 0.5) * slot_w
            col = PALETTE['emerald'] if cls >= opn else PALETTE['coral']
            centers_y.append((cx, vy((opn + cls) * 0.5)))
            if cp > 0.05:
                mid_y = vy((opn + cls) * 0.5)
                y_hi, y_lo = mid_y + (vy(hi) - mid_y)*cp, mid_y + (vy(lo) - mid_y)*cp
                y_top, y_bot = mid_y + (vy(max(opn, cls)) - mid_y)*cp, mid_y + (vy(min(opn, cls)) - mid_y)*cp
                if abs(y_bot - y_top) < 6: y_top -= 3; y_bot += 3
                ov.line([(cx, y_hi), (cx, y_lo)], fill=with_alpha(col, 190), width=3.2)
                ov.rounded_rect((cx - body_w/2, y_top, cx + body_w/2, y_bot), 7, fill=col, outline=PALETTE['card_white'], width=1.6)

        p_trend = ease_out_cubic(sub_progress(t, 0.45, 0.95))
        if p_trend > 0.04:
            xs, ys = np.array([c[0] for c in centers_y]), np.array([c[1] for c in centers_y])
            t_xs = np.linspace(xs[0] - 10, xs[-1] + 10, 80)
            t_ys = np.polyval(np.polyfit(xs, ys, 2), t_xs)
            tpts = list(zip(t_xs[:max(2, int(len(t_xs) * p_trend))], t_ys[:max(2, int(len(t_xs) * p_trend))]))
            ov.line(tpts, fill=with_alpha(PALETTE['cobalt'], 45), width=13)
            ov.line(tpts, fill=PALETTE['cobalt'], width=4.8)
            if p_trend > 0.85:
                lx, ly = tpts[-1]
                bx0, by0, pw_b, ph_b = ov.pill(lx - 148, ly - 52, "BIG PICTURE: +74%    ", role='ui_bold', size=14,
                                               bg=PALETTE['cobalt'], fg=PALETTE['card_white'], pad_x=14, pad_y=6, center=True)
                tx, ty = bx0 + pw_b - 18, by0 + ph_b / 2 + 1
                ov.polygon([(tx, ty - 6), (tx - 6, ty + 5), (tx + 6, ty + 5)], fill=PALETTE['marigold'])

        for i in [0, 4, 8, 13]:
            ov.text((px0 + (i + 0.5) * slot_w, py1 + 24), f"Mo {i+1}", role='ui_bold', size=14, fill=PALETTE['slate'], anchor='mm')
        return ov.composite_onto(out, x, y, opacity=op)

class PortfolioDonutChart:
    def __init__(self, title="The Classic 3-Bucket Portfolio", badge="DIVERSIFICATION",
                 center_top="TOTAL", center_val="$100,000", slices=None, highlight_idx=0):
        self.title, self.badge, self.center_top, self.center_val = title, badge, center_top, center_val
        self.slices = slices or [
            ("US Big Companies (S&P 500)", 60, PALETTE['cobalt'], PALETTE['cobalt_soft']),
            ("Safe Bonds (Steady Income)", 25, PALETTE['emerald'], PALETTE['emerald_soft']),
            ("International Stocks", 10, PALETTE['iris'], PALETTE['iris_soft']),
            ("Emergency Cash", 5, PALETTE['marigold'], PALETTE['marigold_soft']),
        ]
        self.highlight_idx = highlight_idx

    def render(self, frame_bgr, x, y, w=880, h=480, t=1.0):
        t = clamp01(t)
        p_card = ease_out_back(sub_progress(t, 0.0, 0.30))
        op = ease_out_cubic(sub_progress(t, 0.0, 0.22))
        if op <= 0.01: return frame_bgr
        out = draw_tactile_card(frame_bgr, x, y, w, h, radius=28, accent_top=PALETTE['iris'], scale=0.92 + 0.08*p_card, opacity=op)
        ov = SupersampledOverlay(int(w), int(h), scale=2)
        ov.pill(38, 32, self.badge, role='ui_bold', size=14, bg=PALETTE['iris_soft'], fg=PALETTE['iris'], pad_x=14, pad_y=6)
        ov.text((38, 82), self.title, role='display', size=28, fill=PALETTE['ink'], anchor='lt')

        dcx, dcy, outer_r, inner_r = 232, 295, 136, 80
        p_sweep = ease_out_cubic(sub_progress(t, 0.15, 0.78))
        p_pop = spring_bounce(sub_progress(t, 0.65, 1.0))
        total = sum(s[1] for s in self.slices)
        cur_deg = -90.0
        for idx, (lbl, pct, col, soft_col) in enumerate(self.slices):
            span = (pct / total) * 360.0 * p_sweep
            if span > 1.2:
                gap = 2.2 if p_sweep > 0.7 else 0.5
                a0, a1 = cur_deg + gap / 2.0, cur_deg + span - gap / 2.0
                mid_rad = math.radians((a0 + a1) * 0.5)
                pop_off = (14.0 * p_pop) if idx == self.highlight_idx else 0.0
                scx, scy = dcx + math.cos(mid_rad) * pop_off, dcy + math.sin(mid_rad) * pop_off
                steps = max(8, int(span / 2.0))
                pts = [(scx + math.cos(math.radians(a0 + (a1-a0)*(k/steps)))*outer_r,
                        scy + math.sin(math.radians(a0 + (a1-a0)*(k/steps)))*outer_r) for k in range(steps + 1)]
                pts += [(scx + math.cos(math.radians(a0 + (a1-a0)*(k/steps)))*inner_r,
                         scy + math.sin(math.radians(a0 + (a1-a0)*(k/steps)))*inner_r) for k in range(steps, -1, -1)]
                if idx == self.highlight_idx and p_pop > 0.1:
                    ov.polygon([(p[0] + 4, p[1] + 8) for p in pts], fill=(24, 30, 56, 38))
                ov.polygon(pts, fill=col, outline=PALETTE['card_white'], width=2.2)
                if pct >= 10 and p_sweep > 0.75:
                    mr = (outer_r + inner_r) * 0.5
                    ov.text((scx + math.cos(mid_rad)*mr, scy + math.sin(mid_rad)*mr), f"{pct}%", role='ui_bold', size=16, fill=PALETTE['card_white'], anchor='mm')
            cur_deg += (pct / total) * 360.0 * p_sweep

        if sub_progress(t, 0.3, 0.8) > 0.05:
            ov.text((dcx, dcy - 18), self.center_top, role='ui_bold', size=13, fill=PALETTE['slate'], anchor='mm')
            ov.text((dcx, dcy + 12), self.center_val, role='mono_bold', size=26, fill=PALETTE['ink'], anchor='mm')

        lx0, lw = 434, w - 434 - 38
        for idx, (lbl, pct, col, soft_col) in enumerate(self.slices):
            lp = ease_out_back(stagger(sub_progress(t, 0.25, 0.92), idx, len(self.slices), span=0.4))
            if lp > 0.05:
                ly, is_hi = 148 + idx * 76, (idx == self.highlight_idx)
                dx = (1.0 - min(1.0, lp)) * 30
                ov.rounded_rect((lx0 + dx, ly, lx0 + lw + dx, ly + 62), 16,
                                fill=soft_col if is_hi else PALETTE['card_soft'],
                                outline=col if is_hi else PALETTE['border_soft'], width=2.0 if is_hi else 1.2)
                ov.circle(lx0 + dx + 30, ly + 31, 13, fill=col)
                ov.text((lx0 + dx + 56, ly + 31), lbl, role='ui_bold', size=17, fill=PALETTE['ink'], anchor='lm')
                ov.text((lx0 + lw + dx - 20, ly + 31), f"{pct}%", role='mono_bold', size=21, fill=col, anchor='rm')
        return ov.composite_onto(out, x, y, opacity=op)

class CompoundSnowballBars:
    def __init__(self, title="How $500/Month Becomes $745,000", badge="COMPOUND SNOWBALL",
                 horizons=None, saved=None, growth=None):
        self.title, self.badge = title, badge
        self.horizons = horizons or ["Year 5", "Year 10", "Year 20", "Year 30"]
        self.saved = saved or [30000, 60000, 120000, 180000]
        self.growth = growth or [6700, 31400, 174500, 565100]

    def render(self, frame_bgr, x, y, w=880, h=480, t=1.0):
        t = clamp01(t)
        p_card = ease_out_back(sub_progress(t, 0.0, 0.30))
        op = ease_out_cubic(sub_progress(t, 0.0, 0.22))
        if op <= 0.01: return frame_bgr
        out = draw_tactile_card(frame_bgr, x, y, w, h, radius=28, accent_top=PALETTE['emerald'], scale=0.92 + 0.08*p_card, opacity=op)
        ov = SupersampledOverlay(int(w), int(h), scale=2)
        ov.pill(38, 32, self.badge, role='ui_bold', size=14, bg=PALETTE['emerald_soft'], fg=PALETTE['teal'], pad_x=14, pad_y=6)
        ov.text((38, 82), self.title, role='display', size=28, fill=PALETTE['ink'], anchor='lt')
        ov.pill(w - 392, 34, "FREE GROWTH", role='ui_bold', size=13, bg=PALETTE['emerald_soft'], fg=PALETTE['teal'], pad_x=12, pad_y=5)
        ov.pill(w - 220, 34, "CASH YOU SAVED", role='ui_bold', size=13, bg=PALETTE['cobalt_soft'], fg=PALETTE['cobalt'], pad_x=12, pad_y=5)

        px0, py0, px1, py1 = 98, 160, w - 48, h - 98
        pw, ph = px1 - px0, py1 - py0
        totals = [s + g for s, g in zip(self.saved, self.growth)]
        max_tot = max(totals) * 1.26

        for val, lbl in [(0, "$0"), (250000, "$250K"), (500000, "$500K"), (750000, "$750K")]:
            gy = py1 - (val / max_tot) * ph
            if gy >= py0 - 12:
                for dx in range(int(px0), int(px1), 16):
                    ov.line([(dx, gy), (min(px1, dx + 8), gy)], fill=with_alpha(PALETTE['border_warm'], 190), width=1.3)
                ov.text((px0 - 14, gy), lbl, role='mono_bold', size=15, fill=PALETTE['slate'], anchor='rm')

        n = len(self.horizons)
        slot_w = pw / n
        bar_w = min(98, slot_w * 0.56)
        for i in range(n):
            bp = ease_out_cubic(stagger(sub_progress(t, 0.14, 0.84), i, n, span=0.62))
            bx = px0 + (i + 0.5) * slot_w - bar_w / 2
            s_h, g_h = (self.saved[i] / max_tot) * ph * bp, (self.growth[i] / max_tot) * ph * bp
            tot_h = s_h + g_h
            if tot_h > 4:
                ov.rounded_rect((bx, py1 - s_h, bx + bar_w, py1), 10, fill=PALETTE['cobalt'])
                if g_h > 8:
                    ov.rounded_rect((bx, py1 - tot_h, bx + bar_w, py1 - s_h + 6), 12, fill=PALETTE['emerald'])
                ov.text((bx + bar_w/2, py1 - tot_h - 18), fmt_money(int(round(totals[i] * bp))), role='mono_bold', size=20,
                        fill=PALETTE['teal'] if i == n - 1 else PALETTE['ink'], anchor='mm')
            ov.text((bx + bar_w/2, py1 + 24), self.horizons[i], role='ui_bold', size=16, fill=PALETTE['ink_soft'], anchor='mm')

        p_foot = ease_out_cubic(sub_progress(t, 0.65, 1.0))
        if p_foot > 0.05:
            ov.rounded_rect((38, h - 52, w - 38, h - 14), 12, fill=PALETTE['marigold_soft'])
            draw_vector_icon(ov, 'spark', 62, h - 33, 22, color=PALETTE['marigold'])
            ov.text((84, h - 33), "76% of your final $745K came from FREE compounding, NOT your paycheck!",
                    role='ui_bold', size=16, fill=with_alpha(PALETTE['ink'], int(255*p_foot)), anchor='lm')
        return ov.composite_onto(out, x, y, opacity=op)

class PnLEquityCurveCard:
    def __init__(self, title="Patience Pays Off: Net Profit", badge="5-YEAR PnL"):
        self.title, self.badge = title, badge
        self.points = [0, 1200, -1800, -2400, 900, 5600, 4200, 11800, 18400, 24650]
        self.labels = ["Start", "", "Yr 1", "", "Yr 2", "", "Yr 3", "", "Yr 4", "Yr 5"]

    def render(self, frame_bgr, x, y, w=880, h=480, t=1.0):
        t = clamp01(t)
        p_card = ease_out_back(sub_progress(t, 0.0, 0.30))
        op = ease_out_cubic(sub_progress(t, 0.0, 0.22))
        if op <= 0.01: return frame_bgr
        out = draw_tactile_card(frame_bgr, x, y, w, h, radius=28, accent_top=PALETTE['teal'], scale=0.92 + 0.08*p_card, opacity=op)
        ov = SupersampledOverlay(int(w), int(h), scale=2)
        ov.pill(38, 32, self.badge, role='ui_bold', size=14, bg=PALETTE['teal_soft'], fg=PALETTE['teal'], pad_x=14, pad_y=6)
        ov.text((38, 86), self.title, role='display', size=25, fill=PALETTE['ink'], anchor='lt')

        for ki, (kl, kv, kbg, kfg) in enumerate([
            ("NET PROFIT", "+$24,650", PALETTE['emerald_soft'], PALETTE['teal']),
            ("BEST YEAR", "+26%", PALETTE['cobalt_soft'], PALETTE['cobalt']),
            ("WORST DIP", "-$2,400", PALETTE['coral_soft'], PALETTE['coral']),
        ]):
            if ease_out_back(stagger(sub_progress(t, 0.35, 0.95), ki, 3, span=0.45)) > 0.05:
                kx = w - 394 + ki * 120
                ov.rounded_rect((kx, 28, kx + 112, 88), 14, fill=kbg)
                ov.text((kx + 56, 46), kl, role='ui_bold', size=11, fill=PALETTE['slate'], anchor='mm')
                ov.text((kx + 56, 70), kv, role='mono_bold', size=16, fill=kfg, anchor='mm')

        px0, py0, px1, py1 = 96, 148, w - 46, h - 60
        pw, ph = px1 - px0, py1 - py0
        vmin, vmax = -5000.0, 28000.0
        vy = lambda val: py1 - ((val - vmin) / (vmax - vmin)) * ph
        y_zero = vy(0.0)
        for dx in range(int(px0), int(px1), 16):
            ov.line([(dx, y_zero), (min(px1, dx + 9), y_zero)], fill=PALETTE['slate'], width=2.2)
        ov.text((px0 - 12, y_zero), "$0", role='mono_bold', size=16, fill=PALETTE['ink'], anchor='rm')
        ov.text((px1 - 6, y_zero - 14), "BREAK-EVEN LINE", role='ui_bold', size=12, fill=PALETTE['slate'], anchor='rb')

        for val, lbl in [(10000, "+$10k"), (20000, "+$20k"), (-5000, "-$5k")]:
            gy = vy(val)
            ov.text((px0 - 12, gy), lbl, role='mono_bold', size=14, fill=PALETTE['slate'], anchor='rm')
            if val > 0:
                for dx in range(int(px0), int(px1), 18):
                    ov.line([(dx, gy), (min(px1, dx + 7), gy)], fill=with_alpha(PALETTE['border_warm'], 170), width=1.2)

        cs = CubicSpline(np.arange(len(self.points), dtype=np.float64), np.array(self.points, dtype=np.float64), bc_type='natural')
        u_dense = np.linspace(0, len(self.points) - 1, 200)
        v_dense = cs(u_dense)
        p_draw = ease_out_cubic(sub_progress(t, 0.16, 0.85))
        n_vis = max(2, int(round(p_draw * (len(u_dense) - 1))) + 1)
        pts = [(px0 + (u / (len(self.points) - 1)) * pw, vy(v)) for u, v in zip(u_dense[:n_vis], v_dense[:n_vis])]
        vals = v_dense[:n_vis]

        if len(pts) >= 2:
            for i in range(len(pts) - 1):
                col = PALETTE['emerald'] if (vals[i] + vals[i+1]) >= 0 else PALETTE['coral']
                ov.polygon([(pts[i][0], y_zero), pts[i], pts[i+1], (pts[i+1][0], y_zero)], fill=with_alpha(col, 48))
                ov.line([pts[i], pts[i+1]], fill=col, width=4.8)
            tip_col = PALETTE['emerald'] if vals[-1] >= 0 else PALETTE['coral']
            ov.circle(pts[-1][0], pts[-1][1], 12, fill=with_alpha(tip_col, 65))
            ov.circle(pts[-1][0], pts[-1][1], 6.5, fill=PALETTE['card_white'], outline=tip_col, width=3.0)

        for idx, lbl in enumerate(self.labels):
            if lbl:
                ov.text((px0 + (idx / (len(self.labels) - 1)) * pw, py1 + 24), lbl, role='ui_bold', size=14, fill=PALETTE['slate'], anchor='mm')
        return ov.composite_onto(out, x, y, opacity=op)

class InflationErosionVisualizer:
    def __init__(self, title="What Happens To $100 Over 30 Years", badge="THE SILENT TAX"):
        self.title, self.badge = title, badge
        self.years = ["Today", "10 Years", "20 Years", "30 Years"]
        self.cash_power, self.inv_power = [100, 74, 55, 41], [100, 216, 466, 1006]

    def _draw_bill(self, ov, cx, cy, bw, bh, text_val, col, soft_col, alpha=255):
        ov.rounded_rect((cx - bw/2, cy - bh/2, cx + bw/2, cy + bh/2), 10,
                        fill=with_alpha(soft_col, alpha), outline=with_alpha(col, alpha), width=2.4)
        ov.rounded_rect((cx - bw/2 + 5, cy - bh/2 + 5, cx + bw/2 - 5, cy + bh/2 - 5), 6,
                        outline=with_alpha(col, int(alpha*0.42)), width=1.1)
        if text_val:
            pw, ph = bw * 0.78, bh * 0.58
            ov.rounded_rect((cx - pw/2, cy - ph/2, cx + pw/2, cy + ph/2), ph / 2, fill=with_alpha(col, alpha))
            ov.text((cx, cy), text_val, role='mono_bold', size=int(max(12, min(20, bh * 0.34))),
                    fill=with_alpha(PALETTE['card_white'], alpha), anchor='mm')

    def _draw_right_arrow(self, ov, cx, cy, col):
        ov.line([(cx - 12, cy), (cx + 12, cy)], fill=col, width=3.0)
        ov.line([(cx + 4, cy - 7), (cx + 12, cy), (cx + 4, cy + 7)], fill=col, width=3.0)

    def render(self, frame_bgr, x, y, w=880, h=480, t=1.0):
        t = clamp01(t)
        p_card = ease_out_back(sub_progress(t, 0.0, 0.30))
        op = ease_out_cubic(sub_progress(t, 0.0, 0.22))
        if op <= 0.01: return frame_bgr
        out = draw_tactile_card(frame_bgr, x, y, w, h, radius=28, accent_top=PALETTE['coral'], scale=0.92 + 0.08*p_card, opacity=op)
        ov = SupersampledOverlay(int(w), int(h), scale=2)
        ov.pill(38, 32, self.badge, role='ui_bold', size=14, bg=PALETTE['coral_soft'], fg=PALETTE['coral'], pad_x=14, pad_y=6)
        ov.text((38, 80), self.title, role='display', size=27, fill=PALETTE['ink'], anchor='lt')

        row1_y, row2_y = 226, 376
        ov.rounded_rect((38, row1_y - 60, w - 38, row1_y + 60), 20, fill=PALETTE['coral_soft'], outline=with_alpha(PALETTE['coral'], 70), width=1.4)
        ov.rounded_rect((38, row2_y - 60, w - 38, row2_y + 60), 20, fill=PALETTE['emerald_soft'], outline=with_alpha(PALETTE['emerald'], 70), width=1.4)
        ov.text((60, row1_y - 38), "BANK CASH (0.5% - INFLATION EATS IT)", role='ui_bold', size=13, fill=PALETTE['coral'], anchor='lm')
        ov.text((60, row2_y - 38), "INVESTED IN INDEX (8% REAL GROWTH)", role='ui_bold', size=13, fill=PALETTE['teal'], anchor='lm')

        xs = [int(w * f) for f in (0.18, 0.39, 0.61, 0.84)]
        for i, yr in enumerate(self.years):
            sp = ease_out_back(stagger(sub_progress(t, 0.15, 0.88), i, 4, span=0.42))
            cx = xs[i]
            ov.text((cx, 142), yr, role='ui_bold', size=16, fill=PALETTE['slate'], anchor='mm')
            if sp > 0.05:
                sc = (0.54 + 0.46 * (self.cash_power[i] / 100.0)) * min(1.0, sp)
                self._draw_bill(ov, cx, row1_y + 12, 132*sc, 62*sc, f"${self.cash_power[i]}", PALETTE['coral'], PALETTE['card_white'], alpha=int(255 - i*28))
                if i < 3:
                    self._draw_right_arrow(ov, (xs[i] + xs[i+1]) / 2, row1_y + 12, with_alpha(PALETTE['coral'], 170))
                stacks = min(4, i + 1)
                for st in range(stacks):
                    self._draw_bill(ov, cx + st*5, row2_y + 16 - st*7, 132*min(1.0, sp), 62*min(1.0, sp),
                                    f"${self.inv_power[i]:,}" if st == stacks - 1 else "", PALETTE['emerald'], PALETTE['card_white'])
                if i < 3:
                    self._draw_right_arrow(ov, (xs[i] + xs[i+1]) / 2, row2_y + 12, with_alpha(PALETTE['emerald'], 190))
        return ov.composite_onto(out, x, y, opacity=op)

# =============================================================================
# 7. INTERACTIVE DECISION, CODE SNIPPET & ACTION CARDS (6 ASSETS)
# =============================================================================
class VsComparisonSplitCard:
    def __init__(self, title="Tiny Fees Steal Massive Wealth", badge="FEE SHOCK",
                 left_title="1.50% Bank Mutual Fund", left_val=462000, left_sub="Lost -$283,000 to hidden fees",
                 right_title="0.03% Low-Cost Index ETF", right_val=745000, right_sub="You keep 99% of your growth!"):
        self.title, self.badge = title, badge
        self.left_title, self.left_val, self.left_sub = left_title, left_val, left_sub
        self.right_title, self.right_val, self.right_sub = right_title, right_val, right_sub

    def render(self, frame_bgr, x, y, w=880, h=480, t=1.0):
        t = clamp01(t)
        p_card = ease_out_back(sub_progress(t, 0.0, 0.30))
        op = ease_out_cubic(sub_progress(t, 0.0, 0.22))
        if op <= 0.01: return frame_bgr
        out = draw_tactile_card(frame_bgr, x, y, w, h, radius=28, accent_top=PALETTE['cobalt'], scale=0.92 + 0.08*p_card, opacity=op)
        ov = SupersampledOverlay(int(w), int(h), scale=2)
        ov.pill(38, 32, self.badge, role='ui_bold', size=14, bg=PALETTE['cobalt_soft'], fg=PALETTE['cobalt'], pad_x=14, pad_y=6)
        ov.text((38, 82), self.title, role='display', size=28, fill=PALETTE['ink'], anchor='lt')

        gap, sub_w = 26, (w - 76 - 26) / 2
        y0, y1, lx0 = 144, h - 34, 38
        bw = sub_w - 48

        ov.rounded_rect((lx0, y0, lx0 + sub_w, y1), 22, fill=PALETTE['coral_soft'], outline=with_alpha(PALETTE['coral'], 95), width=2.0)
        ov.text((lx0 + 24, y0 + 36), self.left_title, role='ui_bold', size=20, fill=PALETTE['coral'], anchor='lm')
        p_l = ease_out_cubic(sub_progress(t, 0.18, 0.72))
        ov.text((lx0 + 24, y0 + 96), f"${int(round(self.left_val * p_l)):,}", role='mono_bold', size=44, fill=PALETTE['ink'], anchor='lm')
        ov.rounded_rect((lx0 + 24, y0 + 150, lx0 + 24 + bw, y0 + 178), 14, fill=PALETTE['card_white'])
        fill_l = bw * (self.left_val / max(self.left_val, self.right_val)) * p_l
        if fill_l > 8: ov.rounded_rect((lx0 + 24, y0 + 150, lx0 + 24 + fill_l, y0 + 178), 14, fill=PALETTE['coral'])
        ov.text((lx0 + 24, y0 + 225), self.left_sub, role='ui_bold', size=16, fill=PALETTE['coral'], anchor='lm')

        rx0 = lx0 + sub_w + gap
        ov.rounded_rect((rx0, y0, rx0 + sub_w, y1), 22, fill=PALETTE['emerald_soft'], outline=PALETTE['emerald'], width=2.4)
        ov.text((rx0 + 24, y0 + 36), self.right_title, role='ui_bold', size=20, fill=PALETTE['teal'], anchor='lm')
        p_r = ease_out_cubic(sub_progress(t, 0.25, 0.80))
        ov.text((rx0 + 24, y0 + 96), f"${int(round(self.right_val * p_r)):,}", role='mono_bold', size=44, fill=PALETTE['ink'], anchor='lm')
        ov.rounded_rect((rx0 + 24, y0 + 150, rx0 + 24 + bw, y0 + 178), 14, fill=PALETTE['card_white'])
        fill_r = bw * (self.right_val / max(self.left_val, self.right_val)) * p_r
        if fill_r > 8: ov.rounded_rect((rx0 + 24, y0 + 150, rx0 + 24 + fill_r, y0 + 178), 14, fill=PALETTE['emerald'])
        ov.text((rx0 + 24, y0 + 225), self.right_sub, role='ui_bold', size=16, fill=PALETTE['teal'], anchor='lm')

        if spring_bounce(sub_progress(t, 0.65, 1.0)) > 0.05:
            ov.pill(rx0 + sub_w - 84, y0 + 266, "WINNER! +$283K", role='ui_bold', size=14,
                    bg=PALETTE['emerald'], fg=PALETTE['card_white'], pad_x=14, pad_y=6, center=True)
        p_vs = spring_bounce(sub_progress(t, 0.12, 0.55))
        if p_vs > 0.05:
            ov.circle(w / 2, (y0 + y1) / 2, 30 * min(1.1, p_vs), fill=PALETTE['marigold'], outline=PALETTE['card_white'], width=4)
            ov.text((w / 2, (y0 + y1) / 2), "VS", role='display', size=22, fill=PALETTE['ink'], anchor='mm')
        return ov.composite_onto(out, x, y, opacity=op)

class OdometerBigStatCard:
    def __init__(self, eyebrow="YOUR RETIREMENT NEST EGG", target_val=1248900,
                 subtitle="Just $650/month invested steadily for 35 years", delta_text="+8.4% AVG / YR", accent=PALETTE['cobalt']):
        self.eyebrow, self.target_val, self.subtitle, self.delta_text, self.accent = eyebrow, target_val, subtitle, delta_text, accent

    def render(self, frame_bgr, x, y, w=620, h=300, t=1.0):
        t = clamp01(t)
        sc = 0.90 + 0.10 * ease_out_back(sub_progress(t, 0.0, 0.35))
        op = ease_out_cubic(sub_progress(t, 0.0, 0.25))
        if op <= 0.01: return frame_bgr
        out = draw_tactile_card(frame_bgr, x, y, w, h, radius=28, accent_top=self.accent, scale=sc, opacity=op)
        ov = SupersampledOverlay(int(w), int(h), scale=2)
        ov.pill(34, 30, self.eyebrow, role='ui_bold', size=13, bg=PALETTE['cobalt_soft'], fg=self.accent, pad_x=14, pad_y=6)
        if spring_bounce(sub_progress(t, 0.45, 0.95)) > 0.05:
            ov.pill(w - 115, 48, self.delta_text, role='ui_bold', size=14, bg=PALETTE['emerald_soft'], fg=PALETTE['teal'], pad_x=14, pad_y=6, center=True)
        cur = int(round(self.target_val * ease_out_expo(sub_progress(t, 0.12, 0.85))))
        ov.text((36, 134), f"${cur:,}", role='mono_bold', size=64, fill=PALETTE['ink'], anchor='lm')

        sx0, sy0, sx1, sy1 = 38, 194, w - 38, max(248, h - 78)
        vals = [0.04, 0.07, 0.11, 0.16, 0.23, 0.32, 0.45, 0.62, 0.80, 1.0]
        vis = max(2, int(round(ease_out_cubic(sub_progress(t, 0.2, 0.9)) * (len(vals) - 1))) + 1)
        pts = [(sx0 + (i/(len(vals)-1))*(sx1-sx0), sy1 - vals[i]*(sy1-sy0)) for i in range(vis)]
        if len(pts) >= 2:
            ov.polygon(pts + [(pts[-1][0], sy1), (pts[0][0], sy1)], fill=with_alpha(PALETTE['emerald'], 36))
            ov.line(pts, fill=PALETTE['emerald'], width=4.2)
            ov.circle(pts[-1][0], pts[-1][1], 6, fill=PALETTE['emerald'], outline=PALETTE['card_white'], width=2)
        ov.text((38, h - 24), self.subtitle, role='ui_med', size=17, fill=PALETTE['slate'], anchor='lb')
        return ov.composite_onto(out, x, y, opacity=op)

class InvestingFormulaCodeCard:
    def __init__(self, title="lazy_investor_math.py", badge="THE SIMPLE FORMULA"):
        self.title, self.badge = title, badge
        self.lines = [
            [("# The 80-IQ Millionaire Formula", 'slate')],
            [("monthly_save", 'cobalt'), (" = ", 'ink'), ("500", 'berry'), ("       # every payday", 'muted')],
            [("years       ", 'cobalt'), (" = ", 'ink'), ("30", 'berry'), ("        # just wait patiently", 'muted')],
            [("avg_return  ", 'cobalt'), (" = ", 'ink'), ("0.08", 'berry'), ("      # S&P 500 historical avg", 'muted')],
            [],
            [("wealth", 'iris'), (" = ", 'ink'), ("compound", 'teal'), ("(monthly_save, years, avg_return)", 'ink')],
        ]

    def render(self, frame_bgr, x, y, w=880, h=420, t=1.0):
        t = clamp01(t)
        p_card = ease_out_back(sub_progress(t, 0.0, 0.30))
        op = ease_out_cubic(sub_progress(t, 0.0, 0.22))
        if op <= 0.01: return frame_bgr
        out = draw_tactile_card(frame_bgr, x, y, w, h, radius=26, fill=PALETTE['card_white'], accent_top=PALETTE['iris'], scale=0.92 + 0.08*p_card, opacity=op)
        ov = SupersampledOverlay(int(w), int(h), scale=2)
        ov.rounded_rect((24, 24, w - 24, 72), 14, fill=PALETTE['card_soft'])
        for di, dcol in enumerate([PALETTE['coral'], PALETTE['marigold'], PALETTE['emerald']]):
            ov.circle(48 + di * 24, 48, 8, fill=dcol)
        ov.text((134, 48), self.title, role='mono_bold', size=17, fill=PALETTE['ink_soft'], anchor='lm')
        ov.pill(w - 150, 48, self.badge, role='ui_bold', size=13, bg=PALETTE['iris_soft'], fg=PALETTE['iris'], pad_x=14, pad_y=5, center=True)

        code_y0, line_h = 96, 38
        if t > 0.15:
            sy = code_y0 + min(5, int(sub_progress(t, 0.15, 0.82) * 6)) * line_h
            ov.rounded_rect((30, sy - 6, w - 30, sy + 28), 10, fill=PALETTE['marigold_soft'])
        for li, tokens in enumerate(self.lines):
            lp = ease_out_cubic(stagger(sub_progress(t, 0.10, 0.72), li, len(self.lines), span=0.35))
            if lp <= 0.02: continue
            ly = code_y0 + li * line_h + 11
            ov.text((48, ly), str(li + 1), role='mono_reg', size=16, fill=PALETTE['muted'], anchor='lm')
            cx = 84
            for txt, ckey in tokens:
                ov.text((cx, ly), txt, role='mono_bold', size=19, fill=with_alpha(PALETTE.get(ckey, PALETTE['ink']), int(255*lp)), anchor='lm')
                cx += ov.text_bbox(txt, 'mono_bold', 19)[0]

        if spring_bounce(sub_progress(t, 0.62, 1.0)) > 0.05:
            oy0 = h - 92
            ov.rounded_rect((28, oy0, w - 28, h - 22), 18, fill=PALETTE['emerald_soft'], outline=PALETTE['emerald'], width=2.2)
            draw_vector_icon(ov, 'spark', 62, (oy0 + h - 22)/2, 26, color=PALETTE['emerald'])
            ov.text((92, (oy0 + h - 22)/2), "LIVE RESULT:   wealth  =>", role='mono_bold', size=20, fill=PALETTE['teal'], anchor='lm')
            ov.pill(w - 155, (oy0 + h - 22)/2, "$745,179!", role='mono_bold', size=26, bg=PALETTE['emerald'], fg=PALETTE['card_white'], pad_x=24, pad_y=10, center=True)
        return ov.composite_onto(out, x, y, opacity=op)

class ThreeStepActionChecklist:
    def __init__(self, title="Your 3-Step Weekend Plan", badge="ACTION CHECKLIST", items=None):
        self.title, self.badge = title, badge
        self.items = items or [
            ("Save 3 months emergency cash", "SAFE BASE", PALETTE['sky'], PALETTE['sky_soft']),
            ("Open a tax-free retirement account", "NO EXTRA TAX", PALETTE['iris'], PALETTE['iris_soft']),
            ("Auto-buy 1 broad index fund monthly", "SET & FORGET", PALETTE['emerald'], PALETTE['emerald_soft']),
        ]

    def render(self, frame_bgr, x, y, w=880, h=420, t=1.0):
        t = clamp01(t)
        p_card = ease_out_back(sub_progress(t, 0.0, 0.30))
        op = ease_out_cubic(sub_progress(t, 0.0, 0.22))
        if op <= 0.01: return frame_bgr
        out = draw_tactile_card(frame_bgr, x, y, w, h, radius=28, accent_top=PALETTE['emerald'], scale=0.92 + 0.08*p_card, opacity=op)
        ov = SupersampledOverlay(int(w), int(h), scale=2)
        ov.pill(38, 30, self.badge, role='ui_bold', size=14, bg=PALETTE['emerald_soft'], fg=PALETTE['teal'], pad_x=14, pad_y=6)
        ov.text((38, 80), self.title, role='display', size=28, fill=PALETTE['ink'], anchor='lt')

        p_bar = ease_out_cubic(sub_progress(t, 0.2, 0.92))
        ov.rounded_rect((w - 260, 42, w - 40, 62), 10, fill=PALETTE['card_soft'])
        if p_bar > 0.03: ov.rounded_rect((w - 260, 42, w - 260 + 220 * p_bar, 62), 10, fill=PALETTE['emerald'])
        ov.text((w - 275, 52), f"{int(round(p_bar*100))}%", role='mono_bold', size=16, fill=PALETTE['teal'], anchor='rm')

        for idx, (txt, tag, col, soft_col) in enumerate(self.items):
            ip = ease_out_back(stagger(sub_progress(t, 0.14, 0.78), idx, len(self.items), span=0.45))
            cp = sub_progress(t, 0.35 + idx * 0.18, 0.58 + idx * 0.18)
            if ip > 0.05:
                ry, dx = 142 + idx * 84, (1.0 - min(1.0, ip)) * 28
                ov.rounded_rect((38 + dx, ry, w - 38 + dx, ry + 68), 18,
                                fill=PALETTE['card_soft'] if cp < 0.5 else soft_col,
                                outline=col if cp >= 0.5 else PALETTE['border_soft'], width=2.0)
                ov.rounded_rect((58 + dx, ry + 16, 94 + dx, ry + 52), 10,
                                fill=col if cp > 0.1 else PALETTE['card_white'], outline=col, width=2.2)
                if cp > 0.15: draw_vector_icon(ov, 'check', 76 + dx, ry + 34, 24, color=PALETTE['card_white'], progress=cp)
                ov.text((114 + dx, ry + 34), txt, role='ui_bold', size=21, fill=PALETTE['ink'], anchor='lm')
                ov.pill(w - 140 + dx, ry + 34, tag, role='ui_bold', size=13, bg=PALETTE['card_white'], fg=col, pad_x=14, pad_y=6, center=True)
        return ov.composite_onto(out, x, y, opacity=op)

class RiskRewardSpectrumMeter:
    def __init__(self, title="Where Should Regular People Invest?", badge="RISK METER", active_zone=3):
        self.title, self.badge, self.active_zone = title, badge, active_zone
        self.zones = [("Mattress\nCash", PALETTE['slate']), ("Savings\nAcct", PALETTE['sky']),
                      ("Gov\nBonds", PALETTE['teal']), ("Index\nFunds", PALETTE['emerald']),
                      ("Single\nStocks", PALETTE['marigold']), ("Day\nTrading", PALETTE['coral'])]

    def render(self, frame_bgr, x, y, w=880, h=360, t=1.0):
        t = clamp01(t)
        p_card = ease_out_back(sub_progress(t, 0.0, 0.30))
        op = ease_out_cubic(sub_progress(t, 0.0, 0.22))
        if op <= 0.01: return frame_bgr
        out = draw_tactile_card(frame_bgr, x, y, w, h, radius=28, accent_top=PALETTE['marigold'], scale=0.92 + 0.08*p_card, opacity=op)
        ov = SupersampledOverlay(int(w), int(h), scale=2)
        ov.pill(38, 30, self.badge, role='ui_bold', size=14, bg=PALETTE['marigold_soft'], fg=PALETTE['ink'], pad_x=14, pad_y=6)
        ov.text((38, 78), self.title, role='display', size=28, fill=PALETTE['ink'], anchor='lt')

        bx0, bx1, by = 48, w - 48, 224
        zw = (bx1 - bx0) / len(self.zones)
        for i, (lbl, col) in enumerate(self.zones):
            zp = ease_out_cubic(stagger(sub_progress(t, 0.12, 0.7), i, len(self.zones), span=0.45))
            if zp > 0.05:
                zx0, zx1 = bx0 + i * zw + 4, bx0 + (i + 1) * zw - 4
                ov.rounded_rect((zx0, by, zx1, by + 32), 10, fill=with_alpha(col, int(255*zp)))
                for li, ln in enumerate(lbl.split('\n')):
                    ov.text(((zx0+zx1)/2, by + 56 + li*20), ln, role='ui_bold', size=15,
                            fill=PALETTE['ink'] if i == self.active_zone else PALETTE['slate'], anchor='mm')

        p_pin = ease_out_back(sub_progress(t, 0.35, 0.90))
        if p_pin > 0.05:
            px = bx0 + ((bx0 + (self.active_zone + 0.5) * zw) - bx0) * clamp01(p_pin)
            ov.polygon([(px, by - 6), (px - 14, by - 26), (px + 14, by - 26)], fill=PALETTE['emerald'])
            ov.pill(px, by - 52, "SWEET SPOT (8-10%/YR!)", role='ui_bold', size=15, bg=PALETTE['emerald'], fg=PALETTE['card_white'], pad_x=18, pad_y=8, center=True)
        return ov.composite_onto(out, x, y, opacity=op)

class ThreeMoneyBucketsCard:
    def __init__(self, title="The 3 Buckets Every Adult Needs", badge="SIMPLE SYSTEM"):
        self.title, self.badge = title, badge
        self.buckets = [
            ("1. SAFETY", "3-6 Mo Cash", "$15,000", 0.52, PALETTE['sky']),
            ("2. GROWTH", "Index Funds", "$180,000", 0.84, PALETTE['emerald']),
            ("3. FUN LIFE", "Travel & Joy", "$8,500", 0.38, PALETTE['marigold']),
        ]

    def render(self, frame_bgr, x, y, w=880, h=420, t=1.0):
        t = clamp01(t)
        p_card = ease_out_back(sub_progress(t, 0.0, 0.30))
        op = ease_out_cubic(sub_progress(t, 0.0, 0.22))
        if op <= 0.01: return frame_bgr
        out = draw_tactile_card(frame_bgr, x, y, w, h, radius=28, accent_top=PALETTE['sky'], scale=0.92 + 0.08*p_card, opacity=op)
        ov = SupersampledOverlay(int(w), int(h), scale=2)
        ov.pill(38, 30, self.badge, role='ui_bold', size=14, bg=PALETTE['sky_soft'], fg=PALETTE['sky'], pad_x=14, pad_y=6)
        ov.text((38, 80), self.title, role='display', size=28, fill=PALETTE['ink'], anchor='lt')

        slot_w, jar_w, jar_h, jy1 = (w - 96) / 3, 186, 185, h - 78
        jy0 = jy1 - jar_h
        for idx, (name, sub, val, fill_lvl, col) in enumerate(self.buckets):
            bp = ease_out_cubic(stagger(sub_progress(t, 0.16, 0.88), idx, 3, span=0.55))
            cx = 48 + (idx + 0.5) * slot_w
            jx0, jx1 = cx - jar_w/2, cx + jar_w/2
            ov.rounded_rect((jx0, jy0, jx1, jy1), 24, fill=PALETTE['card_soft'], outline=PALETTE['border_warm'], width=2.4)
            ov.rounded_rect((jx0 + 24, jy0 - 14, jx1 - 24, jy0 + 6), 8, fill=PALETTE['border_warm'])
            cur_h = (jar_h - 14) * fill_lvl * bp
            if cur_h > 8:
                ov.rounded_rect((jx0 + 7, jy1 - 7 - cur_h, jx1 - 7, jy1 - 7), 18, fill=col)
                if cur_h > 26:
                    ov.rounded_rect((jx0 + 18, jy1 - 7 - cur_h + 10, jx0 + 28, jy1 - 18), 5, fill=with_alpha(PALETTE['card_white'], 85))
            ov.pill(cx, jy0 + jar_h * 0.52, val, role='mono_bold', size=20, bg=PALETTE['card_white'], fg=PALETTE['ink'], pad_x=14, pad_y=6, border=col, center=True)
            ov.text((cx, jy1 + 24), name, role='ui_bold', size=18, fill=col, anchor='mm')
            ov.text((cx, jy1 + 48), sub, role='ui_med', size=15, fill=PALETTE['slate'], anchor='mm')
        return ov.composite_onto(out, x, y, opacity=op)

# =============================================================================
# 8. SCENE COMPOSER, STORYBOARD GENERATOR & MP4 EXPORTER
# =============================================================================
class EpisodeDemoBuilder:
    def __init__(self):
        self.bg_matisse = MatisseCutoutStudioBg(1920, 1080)
        self.bg_curr    = CurrencyWatermarkBg(1920, 1080)
        self.bg_blue    = SunlitBlueprintDotBg(1920, 1080)
        self.bg_note    = PaperNotebookBg(1920, 1080)
        self.bg_peach   = PeachBotanicalEditorialBg(1920, 1080)
        self.wipe       = MatissePaperWipeTransition(1920, 1080)

    def scene_1_hook(self, t=1.0):
        f = self.bg_matisse.render(t * 0.25)
        f = ChapterProgressRail(["1. Why Cash Shrinks", "2. The Snowball", "3. Simple Plan"], active_idx=0).render(f, 960, 44, w=940, h=64, t=t)
        f = KineticHeroTitle("INVESTING FOR NORMAL PEOPLE", "How Regular People", "Build Real Wealth", "Real Wealth",
                             "Zero day-trading. Zero spreadsheets. Just 3 simple rules.").render(f, 960, 320, w=1340, h=400, t=t)
        f = LowerThirdBadge("RULE #1 — WHY INVEST?", "Cash loses half its value every 25 years.", PALETTE['coral'], 'dollar_bill').render(f, 110, 620, w=690, h=125, t=t)
        f = QuoteWisdomCard("The biggest risk of all is never taking the simple step to invest.",
                            "Everyday Investor Rule", "Start small, stay steady", "!", PALETTE['coral']).render(f, 110, 775, w=690, h=235, t=t)
        f = InflationErosionVisualizer().render(f, 850, 525, w=940, h=485, t=t)
        return f

    def scene_2_growth_and_candlesticks(self, t=1.0):
        f = self.bg_blue.render(t * 0.35)
        f = ChapterProgressRail(["1. Why Cash Shrinks", "2. The Snowball", "3. Simple Plan"], active_idx=1).render(f, 960, 34, w=940, h=60, t=1.0)
        f = WealthGrowthAreaChart().render(f, 60, 125, w=880, h=480, t=t)
        f = FriendlyCandlestickChart().render(f, 980, 125, w=880, h=480, t=t)
        f = HighlighterDefinitionCard().render(f, 60, 640, w=880, h=380, t=t)
        f = OdometerBigStatCard().render(f, 980, 640, w=880, h=380, t=t)
        return f

    def scene_3_portfolio_and_fees(self, t=1.0):
        f = self.bg_curr.render(t * 0.3)
        f = PortfolioDonutChart().render(f, 60, 60, w=880, h=470, t=t)
        f = VsComparisonSplitCard().render(f, 980, 60, w=880, h=470, t=t)
        f = CompoundSnowballBars().render(f, 60, 560, w=880, h=470, t=t)
        f = PnLEquityCurveCard().render(f, 980, 560, w=880, h=470, t=t)
        return f

    def scene_4_formula_and_plan(self, t=1.0):
        f = self.bg_note.render(t * 0.3)
        f = ChapterProgressRail(["1. Why Cash Shrinks", "2. The Snowball", "3. Simple Plan"], active_idx=2).render(f, 960, 34, w=940, h=60, t=1.0)
        f = InvestingFormulaCodeCard().render(f, 60, 125, w=880, h=430, t=t)
        f = ThreeMoneyBucketsCard().render(f, 980, 125, w=880, h=430, t=t)
        f = RiskRewardSpectrumMeter().render(f, 60, 585, w=880, h=420, t=t)
        f = ThreeStepActionChecklist().render(f, 980, 585, w=880, h=420, t=t)
        return f

    def render_shorts_9x16(self, t=1.0):
        bg = MatisseCutoutStudioBg(1080, 1920).render(t * 0.25)
        bg = KineticHeroTitle("30-SECOND MONEY MATH", "$500 / Month", "Becomes $745K", "$745K",
                              "Here is the 80-IQ math anyone can copy:").render(bg, 540, 290, w=980, h=380, t=t)
        bg = CompoundSnowballBars().render(bg, 60, 540, w=960, h=520, t=t)
        bg = InvestingFormulaCodeCard().render(bg, 60, 1100, w=960, h=440, t=t)
        bg = LowerThirdBadge("START THIS WEEK", "Open a low-cost S&P 500 index fund.", PALETTE['emerald'], 'shield').render(bg, 60, 1620, w=960, h=120, t=t)
        return bg

def run_demo_suite(out_dir=None, make_video=True, fps=24, sec_per_scene=2.5):
    if out_dir is None:
        out_dir = os.path.join(BASE_DIR, 'output')
    sb_dir = os.path.join(out_dir, 'storyboards')
    os.makedirs(sb_dir, exist_ok=True)

    download_google_fonts(verbose=True)
    builder = EpisodeDemoBuilder()

    s1 = builder.scene_1_hook(1.0)
    s2 = builder.scene_2_growth_and_candlesticks(1.0)
    s3 = builder.scene_3_portfolio_and_fees(1.0)
    s4 = builder.scene_4_formula_and_plan(1.0)
    s4_ann = HandDrawnCalloutAnnotation("PICK THIS ONE!", PALETTE['coral']).render(
        s4.copy(), 565, 830, offset_x=185, offset_y=105, ring_radius=46, t=1.0)
    shorts = builder.render_shorts_9x16(1.0)
    wipe_mid = builder.wipe.render(s1, s2, t=0.45)

    cv2.imwrite(os.path.join(sb_dir, '01_scene_hook_inflation.png'), s1)
    cv2.imwrite(os.path.join(sb_dir, '02_scene_growth_candlesticks.png'), s2)
    cv2.imwrite(os.path.join(sb_dir, '03_scene_portfolio_pnl.png'), s3)
    cv2.imwrite(os.path.join(sb_dir, '04_scene_code_buckets_plan.png'), s4_ann)
    cv2.imwrite(os.path.join(sb_dir, '05_transition_wipe.png'), wipe_mid)
    cv2.imwrite(os.path.join(sb_dir, '06_youtube_shorts_9x16.png'), shorts)

    # Export a 4-channel transparent BGRA PNG overlay for Premiere / DaVinci / CapCut
    bgra = np.zeros((580, 980, 4), dtype=np.uint8)
    bgra = PortfolioDonutChart().render(bgra, 50, 50, w=880, h=480, t=1.0)
    cv2.imwrite(os.path.join(out_dir, 'transparent_overlay_donut.png'), bgra)

    sheet = np.vstack([
        np.hstack([cv2.resize(s1, (960, 540)), cv2.resize(s2, (960, 540))]),
        np.hstack([cv2.resize(s3, (960, 540)), cv2.resize(s4_ann, (960, 540))]),
    ])
    cv2.imwrite(os.path.join(out_dir, 'master_storyboard_sheet.png'), sheet)
    print(f"[STORYBOARDS OK] Saved to {sb_dir}")

    if make_video:
        mp4_path = os.path.join(out_dir, 'demo_investing.mp4')
        writer = cv2.VideoWriter(mp4_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (1920, 1080))
        scenes = [builder.scene_1_hook, builder.scene_2_growth_and_candlesticks,
                  builder.scene_3_portfolio_and_fees, builder.scene_4_formula_and_plan]
        n_frames = max(4, int(round(fps * sec_per_scene)))
        wipe_frames = max(3, int(round(fps * 0.45)))
        t0 = time.time()
        for si, fn in enumerate(scenes):
            for fi in range(n_frames):
                t = fi / max(1, n_frames - 1)
                frame = fn(t=t)
                if si < len(scenes) - 1 and fi >= n_frames - wipe_frames:
                    wt = (fi - (n_frames - wipe_frames)) / max(1, wipe_frames - 1)
                    frame = builder.wipe.render(frame, scenes[si + 1](t=0.05), t=wt)
                writer.write(frame)
        writer.release()
        print(f"[VIDEO OK] {mp4_path} rendered in {time.time() - t0:.2f}s")

if __name__ == "__main__":
    run_demo_suite(out_dir=os.path.join(BASE_DIR, 'output'), make_video=True, fps=24, sec_per_scene=2.5)
