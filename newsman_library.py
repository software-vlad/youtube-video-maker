"""
================================================================================
  SIR BARNABY STERLING — FACELESS BROADCAST PRODUCTION SUITE (ALL-IN-ONE)
================================================================================
  Synthesized Single-File Suite containing:
    1. Editorial Color System, Google Fonts Loader & Variable Axis Support
    2. Premultiplied Alpha Compositing & Fast Drop Shadow Caching
    3. 3D Procedural Raymarching Engine for Sir Barnaby Sterling (SDF + PBR)
       - 4 Outfits: Burgundy Suit, Savile Tweed, Relaxed Sweater, Trench Coat
       - 7 Poses: Welcome, Point Right, Point Left, Thinking, Shock, Tea, Inspect
       - Expressive Face: Closed Pixar Grin, Talking Visemes, Natural Eyelids,
         Handlebar Mustache, Voluminous Pompadour, Glasses & Studio Rim Lights
    4. 14-Sprite Mascot Pack Exporter & 6-Pose Contact Sheet
    5. Editorial Broadcast Templates:
       - Forbes / Daily Ledger Article (Animated Highlighter & Pull-Quote)
       - Reddit / Subreddit Forum Thread (Nested Lines, Animated Upvotes)
       - X / Twitter Social Feed (Custom Vector Mark, Verified Badges, Metrics)
       - Connect-the-Dots Corkboard (Animated Red Bezier Yarn, Pushpins, Camera)
       - Outage Severity Timeline Card (Multi-Row Chronology)
    6. High-CTR 1280x720 YouTube Thumbnail Factory
    7. 24fps H.264 Broadcast Video Builder & 4-Scene Storyboard Verification Strip
================================================================================
"""

import os
import sys
import time
import math
import argparse
import subprocess
import urllib.request
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

# ==============================================================================
# SECTION 1: EDITORIAL BROADCAST COLOR SYSTEM & TYPOGRAPHY
# ==============================================================================
PALETTE = {
    # Studio Dark Surfaces
    "studio_bg":          (14, 18, 26),       # Warm slate obsidian
    "studio_bg_elev":     (24, 31, 45),       # Elevated card slate
    "studio_panel":       (30, 39, 56),       # Subtle container panel
    "studio_border":      (52, 65, 88),       # Hairline editorial divider

    # Editorial Typography & Accents
    "ivory":              (250, 248, 242),    # Crisp ivory text
    "muted_slate":        (152, 166, 188),    # Secondary metadata text
    "gold":               (230, 182, 85),     # Broadcast studio gold
    "gold_bright":        (248, 210, 118),
    "crimson":            (220, 46, 56),      # Breaking accent red
    "crimson_glow":       (255, 82, 92),
    "cobalt":             (48, 118, 236),     # Verified / tech blue
    "emerald":            (34, 184, 122),     # Status green

    # Newspaper / Article Paper Surfaces (Forbes / WSJ Lookalike)
    "paper_bg":           (252, 250, 245),    # Newsprint ivory
    "paper_surface":      (244, 240, 232),    # Sidebar paper
    "paper_ink":          (18, 21, 28),       # Deep editorial ink
    "paper_sub":          (86, 94, 108),      # Bylines & captions
    "paper_rule":         (214, 208, 196),    # Hairline rule
    "highlighter":        (255, 228, 72),     # Yellow highlight

    # X (Twitter) Surfaces
    "x_bg":               (18, 22, 30),
    "x_card":             (26, 32, 44),
    "x_border":           (50, 60, 78),
    "x_blue":             (29, 155, 240),

    # Forum / Reddit Surfaces
    "forum_bg":           (16, 20, 27),
    "forum_card":         (25, 31, 42),
    "forum_orange":       (255, 92, 38),
    "forum_thread_line":  (62, 74, 96),

    # Investigation Red-String Board
    "board_bg":           (15, 20, 29),
    "board_grid":         (30, 40, 56),
    "yarn_red":           (228, 44, 54),
}

GOOGLE_FONT_SPECS = {
    "serif_bold":   ("PlayfairDisplay[wght].ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/playfairdisplay/PlayfairDisplay%5Bwght%5D.ttf", {"wght": 700}),
    "serif_italic": ("Lora-Italic[wght].ttf",     "https://raw.githubusercontent.com/google/fonts/main/ofl/lora/Lora-Italic%5Bwght%5D.ttf",               {"wght": 600}),
    "serif_reg":    ("Lora[wght].ttf",            "https://raw.githubusercontent.com/google/fonts/main/ofl/lora/Lora%5Bwght%5D.ttf",                      {"wght": 400}),
    "sans_bold":    ("Inter[opsz,wght].ttf",      "https://raw.githubusercontent.com/google/fonts/main/ofl/inter/Inter%5Bopsz%2Cwght%5D.ttf",            {"wght": 700, "opsz": 32}),
    "sans_reg":     ("Inter[opsz,wght].ttf",      "https://raw.githubusercontent.com/google/fonts/main/ofl/inter/Inter%5Bopsz%2Cwght%5D.ttf",            {"wght": 400, "opsz": 18}),
    "mono_bold":    ("JetBrainsMono[wght].ttf",   "https://raw.githubusercontent.com/google/fonts/main/ofl/jetbrainsmono/JetBrainsMono%5Bwght%5D.ttf",    {"wght": 700}),
    "mono_reg":     ("JetBrainsMono[wght].ttf",   "https://raw.githubusercontent.com/google/fonts/main/ofl/jetbrainsmono/JetBrainsMono%5Bwght%5D.ttf",    {"wght": 400}),
}

FALLBACK_FONTS = {
    "serif_bold":   "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
    "serif_italic": "/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf",
    "serif_reg":    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "sans_bold":    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "sans_reg":     "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "mono_bold":    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    "mono_reg":     "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
}

_FONT_CACHE = {}


def download_google_fonts(font_dir="./fonts"):
    """Download Google Fonts into font_dir if running with an active internet connection."""
    os.makedirs(font_dir, exist_ok=True)
    downloaded = {}
    seen_files = {}
    for role, (fname, url, _) in GOOGLE_FONT_SPECS.items():
        path = os.path.join(font_dir, fname)
        if fname in seen_files:
            downloaded[role] = seen_files[fname]
            continue
        if not os.path.exists(path):
            try:
                urllib.request.urlretrieve(url, path)
                downloaded[role] = path
                seen_files[fname] = path
            except Exception as e:
                print(f"[fonts] Offline or download skipped for {fname}: {e}")
        else:
            downloaded[role] = path
            seen_files[fname] = path
    return downloaded


def _apply_variable_axes(font_obj, axis_targets):
    """Instantiate variable font weight and optical-size axes in Pillow."""
    if not axis_targets or not hasattr(font_obj, "get_variation_axes"):
        return
    try:
        axes = font_obj.get_variation_axes()
        if not axes:
            return
        vals = []
        for ax in axes:
            name = ax.get("name", b"")
            if isinstance(name, bytes):
                name = name.decode("ascii", errors="ignore")
            name_low = name.lower()
            default_v = ax.get("default", 400)
            chosen = default_v
            if "weight" in name_low or "wght" in name_low:
                chosen = axis_targets.get("wght", default_v)
            elif "optical" in name_low or "opsz" in name_low:
                chosen = axis_targets.get("opsz", default_v)
            chosen = max(ax.get("minimum", chosen), min(ax.get("maximum", chosen), chosen))
            vals.append(chosen)
        font_obj.set_variation_by_axes(vals)
    except Exception:
        pass


def get_font(role="sans_bold", size=24, font_dir="./fonts"):
    key = (role, int(size), font_dir)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]

    path = None
    axis_targets = None
    if role in GOOGLE_FONT_SPECS:
        fname, _, axis_targets = GOOGLE_FONT_SPECS[role]
        cand = os.path.join(font_dir, fname)
        if os.path.exists(cand):
            path = cand

    if path is None:
        cand = FALLBACK_FONTS.get(role, FALLBACK_FONTS["sans_bold"])
        if os.path.exists(cand):
            path = cand
        else:
            for sys_cand in [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "C:\\Windows\\Fonts\\arial.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
            ]:
                if os.path.exists(sys_cand):
                    path = sys_cand
                    break
        axis_targets = None

    try:
        f = ImageFont.truetype(path, int(size))
        if axis_targets:
            _apply_variable_axes(f, axis_targets)
    except Exception:
        f = ImageFont.load_default()

    _FONT_CACHE[key] = f
    return f


# ==============================================================================
# SECTION 2: EASING, COMPOSITING & SHADOW UTILITIES
# ==============================================================================
def clamp01(t):
    return float(max(0.0, min(1.0, t)))


def ease_out_cubic(t):
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t):
    t = clamp01(t)
    return 4 * t * t * t if t < 0.5 else 1.0 - ((-2 * t + 2) ** 3) / 2.0


def ease_out_back(t, s=1.45):
    t = clamp01(t)
    return 1.0 + (s + 1.0) * ((t - 1.0) ** 3) + s * ((t - 1.0) ** 2)


def make_studio_backdrop(W, H, accent_glow=True):
    """High-contrast radial broadcast studio backdrop (BGR)."""
    y = np.linspace(-1.0, 1.0, H, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, :]
    r2 = (x * 0.85) ** 2 + (y * 1.05) ** 2
    c_center = np.array([38, 28, 22], dtype=np.float32)  # BGR navy slate
    c_edge = np.array([18, 13, 10], dtype=np.float32)
    w = np.exp(-r2 * 1.4)[..., None]
    bg = c_edge + (c_center - c_edge) * w
    if accent_glow:
        g_warm = np.exp(-(((x - 0.55) * 1.4) ** 2 + ((y - 0.1) * 1.4) ** 2))[..., None]
        bg += np.array([12, 22, 34], dtype=np.float32) * g_warm
    gx = (np.arange(W) % 48 == 0)[None, :]
    gy = (np.arange(H) % 48 == 0)[:, None]
    grid = (gx | gy).astype(np.float32)[..., None]
    bg += grid * 3.5
    return np.clip(bg, 0, 255).astype(np.uint8)


def scale_bgra_premultiplied(sprite_bgra, scale):
    """Resize BGRA sprite using premultiplied alpha to prevent 1px border halos."""
    if abs(scale - 1.0) <= 1e-3:
        return sprite_bgra
    nw = max(1, int(round(sprite_bgra.shape[1] * scale)))
    nh = max(1, int(round(sprite_bgra.shape[0] * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC

    f = sprite_bgra.astype(np.float32)
    a = f[..., 3:4] / 255.0
    premult = np.concatenate([f[..., :3] * a, f[..., 3:4]], axis=-1)
    resized = cv2.resize(premult, (nw, nh), interpolation=interp)

    ra = np.clip(resized[..., 3:4], 0.0, 255.0)
    rgb = np.where(ra > 1.0, resized[..., :3] / (ra / 255.0 + 1e-6), 0.0)
    out = np.concatenate([np.clip(rgb, 0, 255), ra], axis=-1)
    return out.astype(np.uint8)


def flush_anchor_y(sprite_bgra, target_bottom_y, min_alpha=20):
    """Return Y top-left coordinate so lowest opaque sprite pixel sits flush at target_bottom_y."""
    ys = np.where(sprite_bgra[..., 3] > min_alpha)[0]
    bottom_row = int(ys.max()) if len(ys) > 0 else sprite_bgra.shape[0] - 1
    return int(round(target_bottom_y - bottom_row))


def alpha_composite(bg_bgr, fg_bgra, x, y, scale=1.0, flip_x=False, opacity=1.0):
    """Subpixel-clean alpha composite of BGRA sprite onto BGR canvas."""
    if fg_bgra is None:
        return bg_bgr
    sprite = fg_bgra
    if flip_x:
        sprite = cv2.flip(sprite, 1)
    if abs(scale - 1.0) > 1e-3:
        sprite = scale_bgra_premultiplied(sprite, scale)

    sh, sw = sprite.shape[:2]
    H, W = bg_bgr.shape[:2]
    x0, y0 = int(round(x)), int(round(y))
    x1, y1 = x0 + sw, y0 + sh

    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(W, x1), min(H, y1)
    if cx0 >= cx1 or cy0 >= cy1:
        return bg_bgr

    sx0, sy0 = cx0 - x0, cy0 - y0
    sx1, sy1 = sx0 + (cx1 - cx0), sy0 + (cy1 - cy0)

    sub_fg = sprite[sy0:sy1, sx0:sx1, :3].astype(np.float32)
    sub_a = (sprite[sy0:sy1, sx0:sx1, 3:4].astype(np.float32) / 255.0) * opacity
    sub_bg = bg_bgr[cy0:cy1, cx0:cx1].astype(np.float32)

    out = bg_bgr.copy()
    out[cy0:cy1, cx0:cx1] = np.clip(sub_fg * sub_a + sub_bg * (1.0 - sub_a), 0, 255).astype(np.uint8)
    return out


def fast_paste_bgra(canvas, bgra, x, y):
    """Direct fast BGRA paste into BGR canvas for video rendering."""
    sh, sw = bgra.shape[:2]
    H, W = canvas.shape[:2]
    x0, y0 = int(x), int(y)
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(W, x0 + sw), min(H, y0 + sh)
    if cx0 >= cx1 or cy0 >= cy1:
        return canvas
    sx0, sy0 = cx0 - x0, cy0 - y0
    sx1, sy1 = sx0 + (cx1 - cx0), sy0 + (cy1 - cy0)
    fg = bgra[sy0:sy1, sx0:sx1, :3].astype(np.float32)
    a = bgra[sy0:sy1, sx0:sx1, 3:4].astype(np.float32) * (1.0 / 255.0)
    bg = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
    canvas[cy0:cy1, cx0:cx1] = (fg * a + bg * (1.0 - a)).astype(np.uint8)
    return canvas


class ShadowCardBaker:
    """Caches shadow and rounded clip masks per card dimensions to maintain 24fps."""
    def __init__(self):
        self._cache = {}

    def bake(self, card_bgr, radius=16, shadow_blur=25, shadow_dy=12, shadow_alpha=0.50):
        ch, cw = card_bgr.shape[:2]
        pad = shadow_blur + 16
        key = (cw, ch, radius, shadow_blur, shadow_dy, shadow_alpha)
        if key not in self._cache:
            W, H = cw + pad * 2, ch + pad * 2
            pil_m = Image.new("L", (W, H), 0)
            ImageDraw.Draw(pil_m).rounded_rectangle(
                [pad, pad + shadow_dy, pad + cw, pad + ch + shadow_dy], radius=radius, fill=255
            )
            k = shadow_blur | 1
            sh_a = cv2.GaussianBlur(np.array(pil_m, dtype=np.float32), (k, k), 0) * shadow_alpha

            pil_c = Image.new("L", (cw, ch), 0)
            ImageDraw.Draw(pil_c).rounded_rectangle([0, 0, cw - 1, ch - 1], radius=radius, fill=255)
            c_mask = np.array(pil_c, dtype=np.float32) / 255.0
            self._cache[key] = (W, H, sh_a, c_mask)

        W, H, sh_a, c_mask = self._cache[key]
        out = np.zeros((H, W, 4), dtype=np.float32)
        out[..., 3] = sh_a
        card_border = card_bgr.copy()
        cv2.rectangle(card_border, (0, 0), (cw - 1, ch - 1), (118, 90, 75), 2)
        roi = out[pad:pad + ch, pad:pad + cw]
        roi[..., :3] = card_border.astype(np.float32) * c_mask[..., None] + roi[..., :3] * (1.0 - c_mask[..., None])
        roi[..., 3] = np.clip(c_mask * 255.0 + roi[..., 3] * (1.0 - c_mask), 0, 255)
        return np.clip(out, 0, 255).astype(np.uint8), pad


def wrap_text(draw, text, font, max_w):
    words = text.split(" ")
    lines, cur = [], ""
    for w in words:
        cand = (cur + " " + w).strip()
        if draw.textlength(cand, font=font) <= max_w:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def draw_verified_badge(draw, cx, cy, r=10, color=(29, 155, 240)):
    pts = []
    for i in range(16):
        ang = i * math.pi / 8.0
        rad = r if i % 2 == 0 else r * 0.78
        pts.append((cx + math.cos(ang) * rad, cy + math.sin(ang) * rad))
    draw.polygon(pts, fill=color)
    draw.line(
        [(cx - r * 0.42, cy + r * 0.02), (cx - r * 0.10, cy + r * 0.34), (cx + r * 0.44, cy - r * 0.30)],
        fill=(255, 255, 255),
        width=max(2, int(r * 0.24)),
    )


def draw_pushpin(draw, cx, cy, color=(224, 44, 54)):
    draw.ellipse([cx - 9, cy - 5, cx + 11, cy + 13], fill=(10, 12, 18))
    draw.ellipse([cx - 10, cy - 10, cx + 10, cy + 10], fill=color, outline=(140, 20, 28), width=2)
    draw.ellipse([cx - 5, cy - 6, cx - 1, cy - 2], fill=(255, 195, 195))


# ==============================================================================
# SECTION 3: 3D PROCEDURAL RAYMARCHER ENGINE ("SIR BARNABY STERLING")
# ==============================================================================
def smin(a, b, k=0.06):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def smax(a, b, k=0.04):
    return -smin(-a, -b, k)


def sd_sphere(p, c, r):
    return np.linalg.norm(p - c, axis=-1) - r


def sd_ellipsoid(p, c, r):
    q = (p - c) / r
    k0 = np.linalg.norm(q, axis=-1)
    k1 = np.linalg.norm(q / r, axis=-1)
    return np.where(k1 > 1e-6, k0 * (k0 - 1.0) / k1, -np.min(r))


def sd_capsule(p, a, b, r):
    pa = p - a
    ba = b - a
    h = np.clip(np.sum(pa * ba, axis=-1) / (np.sum(ba * ba) + 1e-8), 0.0, 1.0)
    return np.linalg.norm(pa - ba * h[..., None], axis=-1) - r


def sd_tapered_capsule(p, a, b, ra, rb):
    pa = p - a
    ba = b - a
    h = np.clip(np.sum(pa * ba, axis=-1) / (np.sum(ba * ba) + 1e-8), 0.0, 1.0)
    r = ra * (1.0 - h) + rb * h
    return np.linalg.norm(pa - ba * h[..., None], axis=-1) - r


def sd_curved_strand(p, p0, p1, p2, r0, r1):
    mid = 0.25 * p0 + 0.5 * p1 + 0.25 * p2
    rm = 0.5 * (r0 + r1)
    d1 = sd_tapered_capsule(p, p0, mid, r0, rm)
    d2 = sd_tapered_capsule(p, mid, p2, rm, r1)
    return smin(d1, d2, 0.014)


def sd_torus_xy(p, c, R, r):
    q = p - c
    d_xy = np.sqrt(q[..., 0] ** 2 + q[..., 1] ** 2) - R
    return np.sqrt(d_xy ** 2 + q[..., 2] ** 2) - r


def sd_cylinder_y(p, c, h_half, r):
    q = p - c
    d_xz = np.sqrt(q[..., 0] ** 2 + q[..., 2] ** 2) - r
    d_y = np.abs(q[..., 1]) - h_half
    return np.minimum(np.maximum(d_xz, d_y), 0.0) + np.linalg.norm(
        np.stack([np.maximum(d_xz, 0.0), np.maximum(d_y, 0.0)], axis=-1), axis=-1
    )


def rot_matrix(yaw=0.0, pitch=0.0, roll=0.0):
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], dtype=np.float32)
    return Rz @ Rx @ Ry


def sd_hand_open(p, center, sign_x=1.0, tilt=0.0):
    palm = sd_ellipsoid(p, center, np.array([0.068, 0.075, 0.040], dtype=np.float32))
    d = palm
    th_a = center + np.array([-0.055 * sign_x, -0.01, 0.015], dtype=np.float32)
    th_b = center + np.array([-0.105 * sign_x, 0.075, 0.030], dtype=np.float32)
    d = smin(d, sd_tapered_capsule(p, th_a, th_b, 0.024, 0.016), 0.014)
    for fx, fh in [(-0.042, 0.125), (-0.014, 0.140), (0.016, 0.132), (0.044, 0.108)]:
        fa = center + np.array([fx * sign_x, 0.055, 0.005], dtype=np.float32)
        fb = center + np.array([(fx * 1.35 + tilt * 0.03) * sign_x, 0.055 + fh, 0.015], dtype=np.float32)
        d = smin(d, sd_tapered_capsule(p, fa, fb, 0.019, 0.013), 0.010)
    return d


def eval_character_scene(p_world, params):
    """
    Evaluates SDF scene for Sir Barnaby Sterling.
    Materials:
      0: skin, 1: hair/mustache, 2: eyeballs, 3: mouth_dark, 4: teeth,
      5: closed smile line, 6: gold metal, 7: suit/sweater, 8: shirt/cup,
      9: tie, 10: pocket/lens, 11: handle/dark
    """
    outfit = params.get("outfit", "burgundy_suit")
    pose = params.get("pose", "anchor_welcome")

    R_body_inv = params["R_body"].T
    pb = (p_world - params["body_center"]) @ R_body_inv.T

    R_head_inv = params["R_head"].T
    ph = (pb - np.array([0.0, 0.54, 0.02], dtype=np.float32)) @ R_head_inv.T

    # 1. Head Cranium & Face
    cranium = sd_ellipsoid(ph, np.array([0.0, 0.14, -0.02], dtype=np.float32), np.array([0.40, 0.43, 0.42], dtype=np.float32))
    jaw = sd_ellipsoid(ph, np.array([0.0, -0.14, 0.04], dtype=np.float32), np.array([0.32, 0.24, 0.34], dtype=np.float32))
    chin = sd_ellipsoid(ph, np.array([0.0, -0.30, 0.15], dtype=np.float32), np.array([0.145, 0.115, 0.165], dtype=np.float32))
    face = smin(cranium, jaw, 0.16)
    face = smin(face, chin, 0.09)

    cheek_l = sd_ellipsoid(ph, np.array([-0.165, -0.055, 0.255], dtype=np.float32), np.array([0.15, 0.125, 0.14], dtype=np.float32))
    cheek_r = sd_ellipsoid(ph, np.array([ 0.165, -0.055, 0.255], dtype=np.float32), np.array([0.15, 0.125, 0.14], dtype=np.float32))
    face = smin(face, np.minimum(cheek_l, cheek_r), 0.13)

    sock_l = sd_ellipsoid(ph, np.array([-0.145, 0.088, 0.39], dtype=np.float32), np.array([0.092, 0.072, 0.08], dtype=np.float32))
    sock_r = sd_ellipsoid(ph, np.array([ 0.145, 0.088, 0.39], dtype=np.float32), np.array([0.092, 0.072, 0.08], dtype=np.float32))
    face = smax(face, -np.minimum(sock_l, sock_r), 0.020)

    # 2. Eyelids (Raised Pixar Alert Look)
    blink = params.get("blink", 0.0)
    ul_y = 0.168 - 0.088 * blink
    lid_ul = sd_ellipsoid(ph, np.array([-0.145, ul_y, 0.365], dtype=np.float32), np.array([0.090, 0.035, 0.078], dtype=np.float32))
    lid_ur = sd_ellipsoid(ph, np.array([ 0.145, ul_y, 0.365], dtype=np.float32), np.array([0.090, 0.035, 0.078], dtype=np.float32))
    lid_ll = sd_ellipsoid(ph, np.array([-0.145, 0.016, 0.362], dtype=np.float32), np.array([0.085, 0.022, 0.072], dtype=np.float32))
    lid_lr = sd_ellipsoid(ph, np.array([ 0.145, 0.016, 0.362], dtype=np.float32), np.array([0.085, 0.022, 0.072], dtype=np.float32))
    face = smin(face, np.minimum(np.minimum(lid_ul, lid_ur), np.minimum(lid_ll, lid_lr)), 0.014)

    # 3. British Nose & Ears
    nose_bridge = sd_tapered_capsule(ph, np.array([0.0, 0.125, 0.39], dtype=np.float32), np.array([0.0, -0.015, 0.48], dtype=np.float32), 0.038, 0.052)
    nose_tip = sd_ellipsoid(ph, np.array([0.0, -0.028, 0.482], dtype=np.float32), np.array([0.064, 0.050, 0.064], dtype=np.float32))
    ala_l = sd_ellipsoid(ph, np.array([-0.047, -0.042, 0.44], dtype=np.float32), np.array([0.031, 0.027, 0.035], dtype=np.float32))
    ala_r = sd_ellipsoid(ph, np.array([ 0.047, -0.042, 0.44], dtype=np.float32), np.array([0.031, 0.027, 0.035], dtype=np.float32))
    nose = smin(smin(nose_bridge, nose_tip, 0.026), np.minimum(ala_l, ala_r), 0.022)
    face = smin(face, nose, 0.030)

    ear_l = sd_ellipsoid(ph, np.array([-0.405, 0.03, -0.04], dtype=np.float32), np.array([0.060, 0.108, 0.072], dtype=np.float32))
    ear_r = sd_ellipsoid(ph, np.array([ 0.405, 0.03, -0.04], dtype=np.float32), np.array([0.060, 0.108, 0.072], dtype=np.float32))
    ear_cut_l = sd_ellipsoid(ph, np.array([-0.425, 0.03, -0.01], dtype=np.float32), np.array([0.032, 0.058, 0.035], dtype=np.float32))
    ear_cut_r = sd_ellipsoid(ph, np.array([ 0.425, 0.03, -0.01], dtype=np.float32), np.array([0.032, 0.058, 0.035], dtype=np.float32))
    face = smin(face, smax(np.minimum(ear_l, ear_r), -np.minimum(ear_cut_l, ear_cut_r), 0.015), 0.025)

    # 4. Expressive Mouth & Handlebar Mustache
    m_open = params.get("mouth_open", 0.0)
    m_smile = params.get("mouth_smile", 0.85)
    mouth_y = -0.198
    teeth_d = np.full_like(face, 10.0)
    mouth_dark_d = np.full_like(face, 10.0)

    eff_open = m_open
    if eff_open > 0.04:
        mouth_cav = sd_ellipsoid(
            ph, np.array([0.0, mouth_y - 0.004, 0.348], dtype=np.float32),
            np.array([0.115 + 0.025 * m_smile, 0.018 + 0.052 * eff_open, 0.095], dtype=np.float32),
        )
        face = smax(face, -mouth_cav, 0.012)
        lower_lip = sd_curved_strand(
            ph,
            np.array([-0.105, mouth_y + 0.028 * m_smile, 0.335], dtype=np.float32),
            np.array([0.0, mouth_y - 0.034 - 0.044 * eff_open, 0.382], dtype=np.float32),
            np.array([0.105, mouth_y + 0.028 * m_smile, 0.335], dtype=np.float32),
            0.013, 0.013,
        )
        face = smin(face, lower_lip, 0.015)
        teeth_d = sd_curved_strand(
            ph,
            np.array([-0.088, mouth_y + 0.020 * m_smile, 0.340], dtype=np.float32),
            np.array([0.0, mouth_y + 0.010, 0.370], dtype=np.float32),
            np.array([0.088, mouth_y + 0.020 * m_smile, 0.340], dtype=np.float32),
            0.015, 0.015,
        )
        mouth_dark_d = sd_ellipsoid(
            ph, np.array([0.0, mouth_y - 0.012, 0.295], dtype=np.float32),
            np.array([0.105, 0.044 + 0.04 * eff_open, 0.075], dtype=np.float32),
        )
    else:
        smile_line = sd_curved_strand(
            ph,
            np.array([-0.105, mouth_y + 0.028 * m_smile, 0.330], dtype=np.float32),
            np.array([0.0, mouth_y - 0.006, 0.376], dtype=np.float32),
            np.array([0.105, mouth_y + 0.028 * m_smile, 0.330], dtype=np.float32),
            0.0045, 0.0045,
        )
        teeth_d = smile_line

    neck = sd_tapered_capsule(ph, np.array([0.0, -0.25, -0.04], dtype=np.float32), np.array([0.0, -0.60, -0.04], dtype=np.float32), 0.155, 0.180)
    face = smin(face, neck, 0.075)

    eye_l = sd_sphere(ph, np.array([-0.145, 0.084, 0.352], dtype=np.float32), 0.084)
    eye_r = sd_sphere(ph, np.array([ 0.145, 0.084, 0.352], dtype=np.float32), 0.084)
    eyes = np.minimum(eye_l, eye_r)

    # Hair & Mustache
    hair_main = sd_ellipsoid(ph, np.array([0.0, 0.28, -0.05], dtype=np.float32), np.array([0.425, 0.31, 0.43], dtype=np.float32))
    pomp_1 = sd_tapered_capsule(ph, np.array([-0.26, 0.39, 0.19], dtype=np.float32), np.array([0.12, 0.49, 0.23], dtype=np.float32), 0.13, 0.185)
    pomp_2 = sd_tapered_capsule(ph, np.array([0.08, 0.48, 0.22], dtype=np.float32), np.array([0.34, 0.34, 0.13], dtype=np.float32), 0.175, 0.11)
    pomp_curl = sd_ellipsoid(ph, np.array([-0.10, 0.44, 0.27], dtype=np.float32), np.array([0.21, 0.12, 0.14], dtype=np.float32))
    side_l = sd_tapered_capsule(ph, np.array([-0.36, 0.31, 0.02], dtype=np.float32), np.array([-0.38, 0.07, 0.08], dtype=np.float32), 0.105, 0.060)
    side_r = sd_tapered_capsule(ph, np.array([ 0.36, 0.31, 0.02], dtype=np.float32), np.array([ 0.38, 0.07, 0.08], dtype=np.float32), 0.105, 0.060)
    back_hair = sd_ellipsoid(ph, np.array([0.0, 0.06, -0.23], dtype=np.float32), np.array([0.38, 0.32, 0.24], dtype=np.float32))
    hair = smin(hair_main, pomp_1, 0.08)
    hair = smin(hair, pomp_2, 0.08)
    hair = smin(hair, pomp_curl, 0.07)
    hair = smin(hair, np.minimum(side_l, side_r), 0.06)
    hair = smin(hair, back_hair, 0.08)
    forehead_cut = sd_ellipsoid(ph, np.array([0.0, 0.16, 0.28], dtype=np.float32), np.array([0.30, 0.20, 0.24], dtype=np.float32))
    hair = smax(hair, -forehead_cut, 0.04)

    mb = 0.015 * eff_open
    ml = sd_curved_strand(
        ph,
        np.array([-0.008, -0.092 + mb, 0.435], dtype=np.float32),
        np.array([-0.125, -0.126 + mb, 0.385], dtype=np.float32),
        np.array([-0.220, -0.094 + mb, 0.305], dtype=np.float32),
        0.046, 0.013,
    )
    mr = sd_curved_strand(
        ph,
        np.array([0.008, -0.092 + mb, 0.435], dtype=np.float32),
        np.array([0.125, -0.126 + mb, 0.385], dtype=np.float32),
        np.array([0.220, -0.094 + mb, 0.305], dtype=np.float32),
        0.046, 0.013,
    )
    mustache = smin(ml, mr, 0.024)

    bl = params.get("brow_left", 0.015)
    br = params.get("brow_right", 0.045)
    brow_l = sd_curved_strand(
        ph,
        np.array([-0.068, 0.215 + bl, 0.425], dtype=np.float32),
        np.array([-0.145, 0.232 + bl * 1.15, 0.415], dtype=np.float32),
        np.array([-0.225, 0.198 + bl * 0.7, 0.370], dtype=np.float32),
        0.026, 0.015,
    )
    brow_r = sd_curved_strand(
        ph,
        np.array([0.068, 0.215 + br, 0.425], dtype=np.float32),
        np.array([0.145, 0.232 + br * 1.15, 0.415], dtype=np.float32),
        np.array([0.225, 0.198 + br * 0.7, 0.370], dtype=np.float32),
        0.026, 0.015,
    )
    hair_all = np.minimum(hair, np.minimum(mustache, np.minimum(brow_l, brow_r)))

    # 5. Tailored Torso & Outfits
    chest = sd_ellipsoid(pb, np.array([0.0, -0.46, -0.02], dtype=np.float32), np.array([0.56, 0.62, 0.34], dtype=np.float32))
    sh_l = sd_tapered_capsule(pb, np.array([0.0, -0.05, -0.02], dtype=np.float32), np.array([-0.48, -0.17, -0.02], dtype=np.float32), 0.18, 0.16)
    sh_r = sd_tapered_capsule(pb, np.array([0.0, -0.05, -0.02], dtype=np.float32), np.array([ 0.48, -0.17, -0.02], dtype=np.float32), 0.18, 0.16)
    torso = smin(chest, smin(sh_l, sh_r, 0.10), 0.14)

    shirt_d = np.full_like(torso, 10.0)
    tie_d = np.full_like(torso, 10.0)
    gold_d = np.full_like(torso, 10.0)
    pocket_d = np.full_like(torso, 10.0)

    if outfit in ("burgundy_suit", "savile_tweed", "detective_trench"):
        v_cut = sd_tapered_capsule(pb, np.array([0.0, 0.00, 0.26], dtype=np.float32), np.array([0.0, -0.56, 0.32], dtype=np.float32), 0.17, 0.05)
        jacket = smax(torso, -v_cut, 0.02)
        lapel_l = sd_tapered_capsule(pb, np.array([-0.20, -0.02, 0.20], dtype=np.float32), np.array([-0.05, -0.54, 0.31], dtype=np.float32), 0.070, 0.032)
        lapel_r = sd_tapered_capsule(pb, np.array([ 0.20, -0.02, 0.20], dtype=np.float32), np.array([ 0.05, -0.54, 0.31], dtype=np.float32), 0.070, 0.032)
        if outfit == "detective_trench":
            collar_pop_l = sd_tapered_capsule(pb, np.array([-0.19, 0.11, 0.06], dtype=np.float32), np.array([-0.24, -0.05, 0.20], dtype=np.float32), 0.050, 0.060)
            collar_pop_r = sd_tapered_capsule(pb, np.array([ 0.19, 0.11, 0.06], dtype=np.float32), np.array([ 0.24, -0.05, 0.20], dtype=np.float32), 0.050, 0.060)
            collar_back = sd_capsule(pb, np.array([-0.18, 0.10, -0.14], dtype=np.float32), np.array([0.18, 0.10, -0.14], dtype=np.float32), 0.055)
            jacket = smin(jacket, np.minimum(np.minimum(collar_pop_l, collar_pop_r), collar_back), 0.03)
        jacket = smin(jacket, np.minimum(lapel_l, lapel_r), 0.025)

        shirt_front = sd_ellipsoid(pb, np.array([0.0, -0.25, 0.10], dtype=np.float32), np.array([0.23, 0.33, 0.20], dtype=np.float32))
        col_l = sd_tapered_capsule(pb, np.array([-0.13, 0.05, 0.07], dtype=np.float32), np.array([-0.03, -0.04, 0.24], dtype=np.float32), 0.038, 0.030)
        col_r = sd_tapered_capsule(pb, np.array([ 0.13, 0.05, 0.07], dtype=np.float32), np.array([ 0.03, -0.04, 0.24], dtype=np.float32), 0.038, 0.030)
        shirt_d = smin(shirt_front, np.minimum(col_l, col_r), 0.02)

        knot = sd_ellipsoid(pb, np.array([0.0, -0.04, 0.245], dtype=np.float32), np.array([0.050, 0.046, 0.040], dtype=np.float32))
        blade = sd_tapered_capsule(pb, np.array([0.0, -0.07, 0.255], dtype=np.float32), np.array([0.0, -0.56, 0.320], dtype=np.float32), 0.030, 0.052)
        tie_d = smin(knot, blade, 0.015)

        tie_clip = sd_capsule(pb, np.array([-0.035, -0.31, 0.312], dtype=np.float32), np.array([0.045, -0.31, 0.312], dtype=np.float32), 0.009)
        lapel_pin = sd_sphere(pb, np.array([0.155, -0.22, 0.295], dtype=np.float32), 0.020)
        btn1 = sd_sphere(pb, np.array([0.0, -0.62, 0.335], dtype=np.float32), 0.021)
        btn2 = sd_sphere(pb, np.array([0.0, -0.78, 0.320], dtype=np.float32), 0.021)
        gold_d = np.minimum(np.minimum(tie_clip, lapel_pin), np.minimum(btn1, btn2))

        if outfit in ("burgundy_suit", "savile_tweed"):
            pk1 = sd_tapered_capsule(pb, np.array([0.26, -0.30, 0.272], dtype=np.float32), np.array([0.23, -0.23, 0.268], dtype=np.float32), 0.028, 0.008)
            pk2 = sd_tapered_capsule(pb, np.array([0.28, -0.30, 0.272], dtype=np.float32), np.array([0.29, -0.22, 0.268], dtype=np.float32), 0.030, 0.008)
            pk3 = sd_tapered_capsule(pb, np.array([0.30, -0.30, 0.270], dtype=np.float32), np.array([0.34, -0.24, 0.262], dtype=np.float32), 0.026, 0.008)
            pocket_d = smin(pk1, smin(pk2, pk3, 0.012), 0.012)
    else:
        q_sn = pb - np.array([0.0, 0.02, 0.01], dtype=np.float32)
        d_xz = np.sqrt(q_sn[..., 0] ** 2 + q_sn[..., 2] ** 2) - 0.190
        sweater_rib = np.sqrt(d_xz ** 2 + q_sn[..., 1] ** 2) - 0.044
        jacket = smin(torso, sweater_rib, 0.03)
        col_l = sd_tapered_capsule(pb, np.array([-0.13, 0.08, 0.07], dtype=np.float32), np.array([-0.06, 0.02, 0.20], dtype=np.float32), 0.030, 0.022)
        col_r = sd_tapered_capsule(pb, np.array([ 0.13, 0.08, 0.07], dtype=np.float32), np.array([ 0.06, 0.02, 0.20], dtype=np.float32), 0.030, 0.022)
        shirt_d = np.minimum(col_l, col_r)

    # 6. Articulated Arms, Hands & Props
    arms_jacket = np.full_like(torso, 10.0)
    arms_skin = np.full_like(torso, 10.0)
    prop_white = np.full_like(torso, 10.0)
    prop_gold = np.full_like(torso, 10.0)
    prop_dark = np.full_like(torso, 10.0)
    prop_lens = np.full_like(torso, 10.0)

    if pose == "anchor_welcome":
        ul = sd_tapered_capsule(pb, np.array([-0.46, -0.18, -0.02], dtype=np.float32), np.array([-0.54, -0.58, 0.06], dtype=np.float32), 0.145, 0.120)
        fl = sd_tapered_capsule(pb, np.array([-0.54, -0.58, 0.06], dtype=np.float32), np.array([-0.26, -0.78, 0.28], dtype=np.float32), 0.118, 0.095)
        ur = sd_tapered_capsule(pb, np.array([ 0.46, -0.18, -0.02], dtype=np.float32), np.array([ 0.54, -0.58, 0.06], dtype=np.float32), 0.145, 0.120)
        fr = sd_tapered_capsule(pb, np.array([ 0.54, -0.58, 0.06], dtype=np.float32), np.array([ 0.26, -0.78, 0.28], dtype=np.float32), 0.118, 0.095)
        arms_jacket = np.minimum(smin(ul, fl, 0.04), smin(ur, fr, 0.04))
        cuff_l = sd_capsule(pb, np.array([-0.30, -0.75, 0.25], dtype=np.float32), np.array([-0.23, -0.80, 0.30], dtype=np.float32), 0.082)
        cuff_r = sd_capsule(pb, np.array([ 0.30, -0.75, 0.25], dtype=np.float32), np.array([ 0.23, -0.80, 0.30], dtype=np.float32), 0.082)
        if outfit != "relaxed_sweater":
            shirt_d = np.minimum(shirt_d, np.minimum(cuff_l, cuff_r))
        hand_l = sd_ellipsoid(pb, np.array([-0.14, -0.82, 0.34], dtype=np.float32), np.array([0.085, 0.065, 0.065], dtype=np.float32))
        hand_r = sd_ellipsoid(pb, np.array([ 0.14, -0.82, 0.34], dtype=np.float32), np.array([0.085, 0.065, 0.065], dtype=np.float32))
        arms_skin = smin(hand_l, hand_r, 0.03)

    elif pose in ("point_side", "point_left"):
        sx = 1.0 if pose == "point_side" else -1.0
        ul = sd_tapered_capsule(pb, np.array([-0.46 * sx, -0.18, -0.02], dtype=np.float32), np.array([-0.45 * sx, -0.58, 0.01], dtype=np.float32), 0.145, 0.118)
        fl = sd_tapered_capsule(pb, np.array([-0.45 * sx, -0.58, 0.01], dtype=np.float32), np.array([-0.41 * sx, -1.02, 0.04], dtype=np.float32), 0.115, 0.095)
        ur = sd_tapered_capsule(pb, np.array([0.46 * sx, -0.18, -0.02], dtype=np.float32), np.array([0.65 * sx, -0.36, 0.18], dtype=np.float32), 0.145, 0.115)
        fr = sd_tapered_capsule(pb, np.array([0.65 * sx, -0.36, 0.18], dtype=np.float32), np.array([0.80 * sx, -0.04, 0.36], dtype=np.float32), 0.112, 0.088)
        arms_jacket = np.minimum(smin(ul, fl, 0.04), smin(ur, fr, 0.04))
        cuff_r = sd_capsule(pb, np.array([0.77 * sx, -0.09, 0.34], dtype=np.float32), np.array([0.82 * sx, -0.01, 0.37], dtype=np.float32), 0.078)
        if outfit != "relaxed_sweater":
            shirt_d = np.minimum(shirt_d, cuff_r)
        palm = sd_ellipsoid(pb, np.array([0.85 * sx, 0.05, 0.40], dtype=np.float32), np.array([0.072, 0.078, 0.062], dtype=np.float32))
        finger_pt = sd_tapered_capsule(pb, np.array([0.87 * sx, 0.10, 0.41], dtype=np.float32), np.array([0.99 * sx, 0.25, 0.44], dtype=np.float32), 0.028, 0.016)
        thumb = sd_tapered_capsule(pb, np.array([0.80 * sx, 0.08, 0.42], dtype=np.float32), np.array([0.78 * sx, 0.18, 0.44], dtype=np.float32), 0.024, 0.016)
        curled = sd_ellipsoid(pb, np.array([0.89 * sx, 0.01, 0.41], dtype=np.float32), np.array([0.045, 0.045, 0.045], dtype=np.float32))
        arms_skin = smin(smin(palm, curled, 0.02), np.minimum(finger_pt, thumb), 0.015)

    elif pose == "thinking_chin":
        ul = sd_tapered_capsule(pb, np.array([-0.46, -0.18, -0.02], dtype=np.float32), np.array([-0.45, -0.58, 0.01], dtype=np.float32), 0.145, 0.118)
        fl = sd_tapered_capsule(pb, np.array([-0.45, -0.58, 0.01], dtype=np.float32), np.array([-0.40, -1.02, 0.04], dtype=np.float32), 0.115, 0.092)
        ur = sd_tapered_capsule(pb, np.array([ 0.46, -0.18, -0.02], dtype=np.float32), np.array([ 0.56, -0.52, 0.24], dtype=np.float32), 0.145, 0.118)
        fr = sd_tapered_capsule(pb, np.array([ 0.56, -0.52, 0.24], dtype=np.float32), np.array([ 0.20,  0.10, 0.34], dtype=np.float32), 0.115, 0.086)
        arms_jacket = np.minimum(smin(ul, fl, 0.04), smin(ur, fr, 0.04))
        cuff_r = sd_capsule(pb, np.array([0.24, 0.04, 0.32], dtype=np.float32), np.array([0.19, 0.12, 0.34], dtype=np.float32), 0.076)
        if outfit != "relaxed_sweater":
            shirt_d = np.minimum(shirt_d, cuff_r)
        hand = sd_ellipsoid(pb, np.array([0.13, 0.18, 0.32], dtype=np.float32), np.array([0.075, 0.065, 0.060], dtype=np.float32))
        f1 = sd_tapered_capsule(pb, np.array([0.10, 0.21, 0.33], dtype=np.float32), np.array([0.03, 0.25, 0.30], dtype=np.float32), 0.024, 0.016)
        f2 = sd_tapered_capsule(pb, np.array([0.14, 0.20, 0.34], dtype=np.float32), np.array([0.16, 0.31, 0.30], dtype=np.float32), 0.022, 0.015)
        arms_skin = smin(hand, np.minimum(f1, f2), 0.016)

    elif pose == "shocked_breaking":
        ul = sd_tapered_capsule(pb, np.array([-0.46, -0.18, -0.02], dtype=np.float32), np.array([-0.64, -0.38, 0.18], dtype=np.float32), 0.145, 0.115)
        fl = sd_tapered_capsule(pb, np.array([-0.64, -0.38, 0.18], dtype=np.float32), np.array([-0.62, -0.02, 0.36], dtype=np.float32), 0.112, 0.086)
        ur = sd_tapered_capsule(pb, np.array([ 0.46, -0.18, -0.02], dtype=np.float32), np.array([ 0.64, -0.38, 0.18], dtype=np.float32), 0.145, 0.115)
        fr = sd_tapered_capsule(pb, np.array([ 0.64, -0.38, 0.18], dtype=np.float32), np.array([ 0.62, -0.02, 0.36], dtype=np.float32), 0.112, 0.086)
        arms_jacket = np.minimum(smin(ul, fl, 0.04), smin(ur, fr, 0.04))
        cuff_l = sd_capsule(pb, np.array([-0.62, -0.07, 0.34], dtype=np.float32), np.array([-0.62, 0.01, 0.37], dtype=np.float32), 0.076)
        cuff_r = sd_capsule(pb, np.array([ 0.62, -0.07, 0.34], dtype=np.float32), np.array([ 0.62, 0.01, 0.37], dtype=np.float32), 0.076)
        if outfit != "relaxed_sweater":
            shirt_d = np.minimum(shirt_d, np.minimum(cuff_l, cuff_r))
        hl = sd_hand_open(pb, np.array([-0.62, 0.09, 0.40], dtype=np.float32), sign_x=-1.0, tilt=0.4)
        hr = sd_hand_open(pb, np.array([ 0.62, 0.09, 0.40], dtype=np.float32), sign_x= 1.0, tilt=0.4)
        arms_skin = np.minimum(hl, hr)

    elif pose == "tea_relaxed":
        ul = sd_tapered_capsule(pb, np.array([-0.46, -0.18, -0.02], dtype=np.float32), np.array([-0.45, -0.58, 0.01], dtype=np.float32), 0.145, 0.118)
        fl = sd_tapered_capsule(pb, np.array([-0.45, -0.58, 0.01], dtype=np.float32), np.array([-0.40, -1.02, 0.04], dtype=np.float32), 0.115, 0.092)
        ur = sd_tapered_capsule(pb, np.array([ 0.46, -0.18, -0.02], dtype=np.float32), np.array([ 0.58, -0.50, 0.22], dtype=np.float32), 0.145, 0.118)
        fr = sd_tapered_capsule(pb, np.array([ 0.58, -0.50, 0.22], dtype=np.float32), np.array([ 0.34, -0.24, 0.42], dtype=np.float32), 0.115, 0.086)
        arms_jacket = np.minimum(smin(ul, fl, 0.04), smin(ur, fr, 0.04))
        hand = sd_ellipsoid(pb, np.array([0.30, -0.21, 0.46], dtype=np.float32), np.array([0.065, 0.055, 0.065], dtype=np.float32))
        f_curl = sd_capsule(pb, np.array([0.27, -0.18, 0.50], dtype=np.float32), np.array([0.21, -0.19, 0.52], dtype=np.float32), 0.022)
        arms_skin = smin(hand, f_curl, 0.015)

        cup_c = np.array([0.16, -0.17, 0.48], dtype=np.float32)
        cup_outer = sd_cylinder_y(pb, cup_c, 0.072, 0.092)
        cup_inner = sd_cylinder_y(pb, cup_c + np.array([0, 0.025, 0], dtype=np.float32), 0.065, 0.078)
        cup_handle = sd_torus_xy(pb, cup_c + np.array([0.095, -0.005, 0], dtype=np.float32), 0.042, 0.012)
        saucer = sd_cylinder_y(pb, cup_c + np.array([0, -0.082, 0], dtype=np.float32), 0.012, 0.145)
        prop_white = np.minimum(smax(smin(cup_outer, cup_handle, 0.008), -cup_inner, 0.004), saucer)
        q_rim = pb - (cup_c + np.array([0, 0.072, 0], dtype=np.float32))
        prop_gold = np.sqrt((np.sqrt(q_rim[..., 0] ** 2 + q_rim[..., 2] ** 2) - 0.086) ** 2 + q_rim[..., 1] ** 2) - 0.006
        prop_dark = sd_cylinder_y(pb, cup_c + np.array([0, 0.042, 0], dtype=np.float32), 0.008, 0.078)

    elif pose == "detective_inspect":
        ul = sd_tapered_capsule(pb, np.array([-0.46, -0.18, -0.02], dtype=np.float32), np.array([-0.45, -0.58, 0.01], dtype=np.float32), 0.145, 0.118)
        fl = sd_tapered_capsule(pb, np.array([-0.45, -0.58, 0.01], dtype=np.float32), np.array([-0.40, -1.02, 0.04], dtype=np.float32), 0.115, 0.092)
        ur = sd_tapered_capsule(pb, np.array([ 0.46, -0.18, -0.02], dtype=np.float32), np.array([ 0.60, -0.46, 0.25], dtype=np.float32), 0.145, 0.118)
        fr = sd_tapered_capsule(pb, np.array([ 0.60, -0.46, 0.25], dtype=np.float32), np.array([ 0.44, -0.08, 0.42], dtype=np.float32), 0.115, 0.086)
        arms_jacket = np.minimum(smin(ul, fl, 0.04), smin(ur, fr, 0.04))
        cuff_r = sd_capsule(pb, np.array([0.46, -0.13, 0.40], dtype=np.float32), np.array([0.43, -0.05, 0.43], dtype=np.float32), 0.075)
        if outfit != "relaxed_sweater":
            shirt_d = np.minimum(shirt_d, cuff_r)
        arms_skin = sd_ellipsoid(pb, np.array([0.42, -0.02, 0.46], dtype=np.float32), np.array([0.068, 0.065, 0.065], dtype=np.float32))
        mag_c = np.array([0.33, 0.25, 0.56], dtype=np.float32)
        prop_gold = sd_torus_xy(pb, mag_c, 0.148, 0.018)
        prop_dark = sd_capsule(pb, np.array([0.42, -0.07, 0.47], dtype=np.float32), np.array([0.38, 0.10, 0.53], dtype=np.float32), 0.024)
        prop_lens = sd_ellipsoid(pb, mag_c, np.array([0.138, 0.138, 0.014], dtype=np.float32))

    jacket_all = smin(jacket, arms_jacket, 0.03)
    bottom_plane = -(pb[..., 1] + 0.85)
    jacket_all = np.maximum(jacket_all, bottom_plane)

    skin_all = np.minimum(face, arms_skin)

    d_min = skin_all
    mat = np.zeros_like(d_min, dtype=np.int32)

    def combine(d_cand, mat_idx):
        nonlocal d_min, mat
        m = d_cand < d_min
        d_min = np.where(m, d_cand, d_min)
        mat = np.where(m, mat_idx, mat)

    combine(hair_all, 1)
    combine(eyes, 2)
    if eff_open > 0.04:
        combine(teeth_d, 4)
        combine(mouth_dark_d, 3)
    else:
        combine(teeth_d, 5)

    combine(jacket_all, 7)
    combine(shirt_d, 8)
    combine(tie_d, 9)
    combine(pocket_d, 10)
    combine(gold_d, 6)
    combine(prop_white, 8)
    combine(prop_gold, 6)
    combine(prop_dark, 11)
    combine(prop_lens, 10)

    if params.get("glasses", False):
        ring_l = sd_torus_xy(ph, np.array([-0.148, 0.084, 0.448], dtype=np.float32), 0.098, 0.011)
        ring_r = sd_torus_xy(ph, np.array([ 0.148, 0.084, 0.448], dtype=np.float32), 0.098, 0.011)
        bridge = sd_capsule(ph, np.array([-0.052, 0.100, 0.455], dtype=np.float32), np.array([0.052, 0.100, 0.455], dtype=np.float32), 0.010)
        arm_gl = sd_capsule(ph, np.array([-0.245, 0.090, 0.44], dtype=np.float32), np.array([-0.40, 0.088, 0.02], dtype=np.float32), 0.010)
        arm_gr = sd_capsule(ph, np.array([ 0.245, 0.090, 0.44], dtype=np.float32), np.array([ 0.40, 0.088, 0.02], dtype=np.float32), 0.010)
        glasses_d = np.minimum(np.minimum(ring_l, ring_r), np.minimum(bridge, np.minimum(arm_gl, arm_gr)))
        combine(glasses_d, 6)

    return d_min, mat, ph, pb


def render_character(
    W=420,
    H=500,
    outfit="burgundy_suit",
    pose="anchor_welcome",
    head_yaw=0.08,
    head_pitch=0.02,
    head_roll=-0.02,
    body_yaw=0.06,
    body_pitch=0.0,
    body_roll=0.0,
    mouth_open=0.0,
    mouth_smile=0.88,
    brow_left=0.015,
    brow_right=0.045,
    blink=0.0,
    glasses=True,
    look_x=0.02,
    look_y=0.02,
    bg_color=None,
):
    """
    Renders 3D character with PBR studio lighting.
    Returns OpenCV BGRA (uint8) if bg_color is None, or BGR (uint8) if bg_color=[r,g,b].
    """
    params = {
        "outfit": outfit,
        "pose": pose,
        "R_head": rot_matrix(head_yaw, head_pitch, head_roll),
        "R_body": rot_matrix(body_yaw, body_pitch, body_roll),
        "body_center": np.array([0.0, -0.02, 0.0], dtype=np.float32),
        "mouth_open": mouth_open,
        "mouth_smile": mouth_smile,
        "brow_left": brow_left,
        "brow_right": brow_right,
        "blink": blink,
        "glasses": glasses,
    }
    ro = np.array([0.0, 0.10, 3.85], dtype=np.float32)

    aspect = W / H
    vx_span = 1.32 * aspect
    vy_top, vy_bot = 1.28, -1.04

    # Coarse raymarching step
    Wc, Hc = max(44, W // 4), max(44, H // 4)
    uc = np.linspace(-vx_span, vx_span, Wc, dtype=np.float32)
    vc = np.linspace(vy_top, vy_bot, Hc, dtype=np.float32)
    uuc, vvc = np.meshgrid(uc, vc)
    rd_c = np.stack([uuc * 0.35, vvc * 0.35, -np.ones_like(uuc)], axis=-1)
    rd_c /= np.linalg.norm(rd_c, axis=-1, keepdims=True)

    oc = ro - np.array([0.04, 0.08, 0.0], dtype=np.float32)
    bc = np.sum(rd_c * oc, axis=-1)
    cc = np.sum(oc * oc) - 1.62 ** 2
    discc = bc * bc - cc
    act_c = discc > 0
    tc = np.full((Hc, Wc), 2.4, dtype=np.float32)
    tc[act_c] = np.maximum(2.0, -bc[act_c] - np.sqrt(np.maximum(0.0, discc[act_c])) - 0.06)

    for _ in range(22):
        if not np.any(act_c):
            break
        pc = ro + rd_c[act_c] * tc[act_c, None]
        dc, _, _, _ = eval_character_scene(pc, params)
        t_next = tc[act_c] + dc * 0.80
        hit = dc < 0.010
        far = t_next > 4.9
        tc[act_c] = t_next
        na = np.zeros_like(act_c)
        na[act_c] = (~hit) & (~far)
        act_c = na

    tc_min = cv2.erode(tc, np.ones((7, 7), np.float32))
    t_init = cv2.resize(tc_min, (W, H), interpolation=cv2.INTER_LINEAR) - 0.09
    t_init = np.maximum(2.0, t_init)

    # Full resolution raymarching
    u = np.linspace(-vx_span, vx_span, W, dtype=np.float32)
    v = np.linspace(vy_top, vy_bot, H, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    rd = np.stack([uu * 0.35, vv * 0.35, -np.ones_like(uu)], axis=-1)
    rd /= np.linalg.norm(rd, axis=-1, keepdims=True)

    b = np.sum(rd * oc, axis=-1)
    disc = b * b - cc
    active = (disc > 0) & (t_init < 4.75)
    t = t_init.copy()

    for _ in range(16):
        if not np.any(active):
            break
        p = ro + rd[active] * t[active, None]
        d, _, _, _ = eval_character_scene(p, params)
        t_next = t[active] + d * 0.78
        hit = d < 0.0018
        far = t_next > 4.9
        t[active] = t_next
        na = np.zeros_like(active)
        na[active] = (~hit) & (~far)
        active = na

    p_all = ro + rd * t[..., None]
    d_final, mat_final, ph_all, pb_all = eval_character_scene(p_all, params)
    mask = d_final < 0.013
    alpha = np.clip(1.0 - (d_final - 0.0014) / 0.0068, 0.0, 1.0)

    pm = p_all[mask]
    e = 0.0024
    k0 = np.array([ 1, -1, -1], dtype=np.float32)
    k1 = np.array([-1, -1,  1], dtype=np.float32)
    k2 = np.array([-1,  1, -1], dtype=np.float32)
    k3 = np.array([ 1,  1,  1], dtype=np.float32)
    n = (
        k0 * eval_character_scene(pm + k0 * e, params)[0][:, None]
        + k1 * eval_character_scene(pm + k1 * e, params)[0][:, None]
        + k2 * eval_character_scene(pm + k2 * e, params)[0][:, None]
        + k3 * eval_character_scene(pm + k3 * e, params)[0][:, None]
    )
    n /= (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-8)

    d_ao, _, _, _ = eval_character_scene(pm + n * 0.06, params)
    ao = np.clip(d_ao / 0.06, 0.30, 1.0)

    m_id = mat_final[mask]
    pl = ph_all[mask]
    pbm = pb_all[mask]
    view_dir = -rd[mask]

    key_dir = np.array([0.55, 0.65, 0.62], dtype=np.float32); key_dir /= np.linalg.norm(key_dir)
    fill_dir = np.array([-0.68, 0.25, 0.50], dtype=np.float32); fill_dir /= np.linalg.norm(fill_dir)
    rim_dir = np.array([-0.35, 0.60, -0.75], dtype=np.float32); rim_dir /= np.linalg.norm(rim_dir)

    ndotl_key = np.clip(np.sum(n * key_dir, axis=-1), 0, 1)
    ndotl_fill = np.clip(np.sum(n * fill_dir, axis=-1), 0, 1)
    fresnel = (1.0 - np.clip(np.sum(n * view_dir, axis=-1), 0.06, 1.0)) ** 2.6
    rim = fresnel * np.clip(np.sum(n * rim_dir, axis=-1) * 0.55 + 0.45, 0, 1)

    half_key = key_dir + view_dir; half_key /= (np.linalg.norm(half_key, axis=-1, keepdims=True) + 1e-8)
    half_fill = fill_dir + view_dir; half_fill /= (np.linalg.norm(half_fill, axis=-1, keepdims=True) + 1e-8)

    base_col = np.zeros((len(m_id), 3), dtype=np.float32)
    spec_pow = np.full(len(m_id), 24.0, dtype=np.float32)
    spec_str = np.full(len(m_id), 0.14, dtype=np.float32)
    sss_amt = np.zeros(len(m_id), dtype=np.float32)
    velvet_fres = np.zeros(len(m_id), dtype=np.float32)

    # Shading materials
    is_skin = m_id == 0
    skin_rgb = np.tile(np.array([0.96, 0.75, 0.62], dtype=np.float32), (len(m_id), 1))
    cheek_dist = np.minimum(
        np.linalg.norm(pl - np.array([-0.19, -0.05, 0.35]), axis=-1),
        np.linalg.norm(pl - np.array([ 0.19, -0.05, 0.35]), axis=-1),
    )
    blush = np.exp(-((cheek_dist / 0.11) ** 2)) * 0.22
    nose_dist = np.linalg.norm(pl - np.array([0.0, -0.03, 0.49]), axis=-1)
    blush += np.exp(-((nose_dist / 0.085) ** 2)) * 0.14
    skin_rgb[:, 0] = np.clip(skin_rgb[:, 0] + blush * 0.10, 0, 1)
    skin_rgb[:, 1] = np.clip(skin_rgb[:, 1] - blush * 0.15, 0, 1)
    skin_rgb[:, 2] = np.clip(skin_rgb[:, 2] - blush * 0.18, 0, 1)
    base_col[is_skin] = skin_rgb[is_skin]
    sss_amt[is_skin] = 0.24
    spec_pow[is_skin] = 30.0
    spec_str[is_skin] = 0.10

    is_hair = m_id == 1
    strand = np.sin(pl[:, 0] * 55.0 + pl[:, 1] * 25.0 + np.sin(pl[:, 2] * 18.0)) * 0.5 + 0.5
    hair_dark = np.array([0.23, 0.10, 0.07], dtype=np.float32)
    hair_light = np.array([0.46, 0.22, 0.14], dtype=np.float32)
    hair_col = hair_dark * (1.0 - 0.42 * strand[:, None]) + hair_light * (0.42 * strand[:, None])
    temple_w = np.exp(-(((np.abs(pl[:, 0]) - 0.38) / 0.055) ** 2)) * np.exp(-(((pl[:, 1] - 0.12) / 0.09) ** 2))
    temple_w *= 0.4 + 0.6 * strand
    hair_col = hair_col * (1.0 - 0.60 * temple_w[:, None]) + np.array([0.78, 0.77, 0.80]) * (0.60 * temple_w[:, None])
    base_col[is_hair] = hair_col[is_hair]
    spec_pow[is_hair] = 38.0
    spec_str[is_hair] = 0.34

    is_eye = m_id == 2
    if np.any(is_eye):
        pe = pl[is_eye]
        eye_cx = np.where(pe[:, 0] < 0, -0.145, 0.145)
        dx = pe[:, 0] - eye_cx - look_x * 0.028
        dy = pe[:, 1] - 0.084 - look_y * 0.028
        r_iris = np.sqrt(dx * dx + dy * dy)
        ang = np.arctan2(dy, dx)
        ecol = np.tile(np.array([0.98, 0.97, 0.96], dtype=np.float32), (len(pe), 1))
        in_iris = r_iris < 0.048
        iris_ring = np.clip((r_iris - 0.021) / 0.027, 0, 1)
        iris_fibers = 0.5 + 0.5 * np.sin(ang * 24.0 + r_iris * 80.0)
        iris_col = (
            np.array([0.14, 0.38, 0.32]) * (1.0 - iris_ring[:, None])
            + np.array([0.30, 0.54, 0.38]) * (iris_ring[:, None] * (0.6 + 0.4 * iris_fibers[:, None]))
        )
        limbal = np.exp(-(((r_iris - 0.046) / 0.005) ** 2))
        iris_col = iris_col * (1.0 - 0.70 * limbal[:, None])
        ecol[in_iris] = iris_col[in_iris]
        ecol[r_iris < 0.022] = np.array([0.03, 0.03, 0.04])
        base_col[is_eye] = ecol
        spec_pow[is_eye] = 150.0
        spec_str[is_eye] = 0.95

    base_col[m_id == 3] = np.array([0.18, 0.05, 0.06]); spec_str[m_id == 3] = 0.02
    base_col[m_id == 4] = np.array([0.98, 0.96, 0.92]); spec_pow[m_id == 4] = 70.0; spec_str[m_id == 4] = 0.45
    base_col[m_id == 5] = np.array([0.64, 0.34, 0.28]); spec_pow[m_id == 5] = 20.0; spec_str[m_id == 5] = 0.08
    base_col[m_id == 6] = np.array([0.92, 0.72, 0.28]); spec_pow[m_id == 6] = 95.0; spec_str[m_id == 6] = 0.92

    is_suit = m_id == 7
    if np.any(is_suit):
        ps = pbm[is_suit]
        if outfit == "burgundy_suit":
            sheen = 0.015 * np.sin((ps[:, 0] + ps[:, 1]) * 38.0)
            base_col[is_suit] = np.array([0.52, 0.09, 0.15]) + sheen[:, None] * np.array([0.4, 0.1, 0.1])
            velvet_fres[is_suit] = 0.48
            spec_str[is_suit] = 0.06
        elif outfit == "savile_tweed":
            pinstripe = (np.sin(ps[:, 0] * 78.0) > 0.88).astype(np.float32) * 0.11
            base_col[is_suit] = np.array([0.11, 0.17, 0.28]) + pinstripe[:, None] * np.array([0.55, 0.65, 0.85])
            spec_str[is_suit] = 0.10
        elif outfit == "relaxed_sweater":
            rib = np.sin(ps[:, 1] * 35.0) * 0.014 + np.sin(ps[:, 0] * 140.0) * 0.010
            base_col[is_suit] = np.array([0.23, 0.27, 0.34]) + rib[:, None]
            velvet_fres[is_suit] = 0.24
            spec_str[is_suit] = 0.04
        elif outfit == "detective_trench":
            twill = np.sin((ps[:, 0] + ps[:, 1]) * 120.0) * 0.010
            base_col[is_suit] = np.array([0.65, 0.51, 0.34]) + twill[:, None]
            spec_str[is_suit] = 0.10

    base_col[m_id == 8] = np.array([0.97, 0.96, 0.93]); spec_pow[m_id == 8] = 55.0; spec_str[m_id == 8] = 0.32

    is_tie = m_id == 9
    if np.any(is_tie):
        pt = pbm[is_tie]
        stripe = np.sin((pt[:, 0] + pt[:, 1]) * 52.0) > 0.45
        if outfit == "burgundy_suit":
            t_col = np.where(stripe[:, None], np.array([0.88, 0.68, 0.25]), np.array([0.14, 0.19, 0.34]))
        elif outfit == "savile_tweed":
            t_col = np.where(stripe[:, None], np.array([0.88, 0.72, 0.30]), np.array([0.58, 0.10, 0.15]))
        else:
            t_col = np.where(stripe[:, None], np.array([0.20, 0.24, 0.32]), np.array([0.56, 0.12, 0.16]))
        base_col[is_tie] = t_col
        spec_pow[is_tie] = 55.0
        spec_str[is_tie] = 0.38

    is_p10 = m_id == 10
    if pose == "detective_inspect":
        base_col[is_p10] = np.array([0.74, 0.89, 0.96]); spec_pow[is_p10] = 140.0; spec_str[is_p10] = 0.95
    else:
        base_col[is_p10] = np.array([0.94, 0.78, 0.34]); spec_pow[is_p10] = 40.0; spec_str[is_p10] = 0.28

    base_col[m_id == 11] = np.array([0.22, 0.10, 0.05]); spec_pow[m_id == 11] = 60.0; spec_str[m_id == 11] = 0.45

    sss = np.clip((np.sum(n * key_dir, axis=-1) + 0.45) / 1.45, 0, 1)
    spec_k = np.clip(np.sum(n * half_key, axis=-1), 0, 1) ** spec_pow
    spec_f = np.clip(np.sum(n * half_fill, axis=-1), 0, 1) ** (spec_pow * 0.6)

    lit = (
        base_col * (0.28 * ao[:, None] + 0.72 * ndotl_key[:, None] * (0.45 + 0.55 * ao[:, None]) + 0.26 * ndotl_fill[:, None])
        + np.array([0.99, 0.50, 0.38]) * (sss_amt[:, None] * sss[:, None] * (1.0 - 0.6 * ndotl_key[:, None]))
        + base_col * (velvet_fres[:, None] * fresnel[:, None] * 0.85)
        + np.array([1.0, 0.96, 0.90]) * (spec_str[:, None] * (spec_k[:, None] + 0.35 * spec_f[:, None]))
        + np.array([1.0, 0.80, 0.46]) * (0.38 * rim[:, None] * ao[:, None])
    )
    if np.any(is_eye):
        pe = pl[is_eye]
        eye_cx = np.where(pe[:, 0] < 0, -0.145, 0.145)
        dx = pe[:, 0] - eye_cx - look_x * 0.028
        dy = pe[:, 1] - 0.084 - look_y * 0.028
        c1 = np.exp(-(((dx - 0.015) / 0.008) ** 2 + ((dy - 0.017) / 0.008) ** 2))
        c2 = np.exp(-(((dx + 0.013) / 0.005) ** 2 + ((dy + 0.015) / 0.005) ** 2)) * 0.55
        lit[is_eye] += np.clip(c1 + c2, 0, 1)[:, None] * 1.0

    lit = np.power(np.clip(lit, 0, 1), 0.93)
    if bg_color is None:
        bgra = np.zeros((H, W, 4), dtype=np.uint8)
        fg = np.zeros((H, W, 3), dtype=np.float32)
        fg[mask] = lit
        bgra[..., :3] = (np.clip(fg[..., ::-1], 0, 1) * 255).astype(np.uint8)
        bgra[..., 3] = (np.where(mask, alpha, 0.0) * 255).astype(np.uint8)
        return bgra
    else:
        bg = np.zeros((H, W, 3), dtype=np.float32) + np.array(bg_color, dtype=np.float32)
        fg = np.zeros((H, W, 3), dtype=np.float32)
        fg[mask] = lit
        a = np.where(mask, alpha, 0.0)[..., None]
        out = fg * a + bg * (1.0 - a)
        return (np.clip(out[..., ::-1], 0, 1) * 255).astype(np.uint8)


# ==============================================================================
# SECTION 4: MASCOT PRESETS & PACK EXPORTER
# ==============================================================================
MASCOT_PRESETS = {
    # Burgundy Suit (Anchorman Look)
    "burgundy_welcome_closed":   dict(outfit="burgundy_suit", pose="anchor_welcome", head_yaw=0.06, body_yaw=0.06, mouth_open=0.0, mouth_smile=0.95, glasses=True),
    "burgundy_welcome_talk1":    dict(outfit="burgundy_suit", pose="anchor_welcome", head_yaw=0.06, body_yaw=0.06, mouth_open=0.25, mouth_smile=0.80, glasses=True),
    "burgundy_welcome_talk2":    dict(outfit="burgundy_suit", pose="anchor_welcome", head_yaw=0.06, body_yaw=0.06, mouth_open=0.52, mouth_smile=0.72, glasses=True),
    "burgundy_welcome_blink":    dict(outfit="burgundy_suit", pose="anchor_welcome", head_yaw=0.06, body_yaw=0.06, mouth_open=0.0, mouth_smile=0.95, blink=0.95, glasses=True),

    "burgundy_point_closed":     dict(outfit="burgundy_suit", pose="point_side", head_yaw=-0.10, body_yaw=0.10, mouth_open=0.0, mouth_smile=0.88, brow_left=0.03, brow_right=0.06, look_x=0.18, glasses=True),
    "burgundy_point_talk1":      dict(outfit="burgundy_suit", pose="point_side", head_yaw=-0.10, body_yaw=0.10, mouth_open=0.35, mouth_smile=0.75, brow_left=0.04, brow_right=0.07, look_x=0.18, glasses=True),

    "burgundy_shocked":          dict(outfit="burgundy_suit", pose="shocked_breaking", head_yaw=0.02, head_pitch=-0.05, mouth_open=0.68, mouth_smile=0.35, brow_left=0.085, brow_right=0.085, glasses=True),

    # Savile Row Pinstripe Suit (Commentary Look)
    "savile_thinking":           dict(outfit="savile_tweed", pose="thinking_chin", head_yaw=0.14, head_roll=-0.06, body_yaw=0.12, mouth_open=0.0, mouth_smile=0.60, brow_left=-0.005, brow_right=0.080, glasses=True),
    "savile_thinking_talk":      dict(outfit="savile_tweed", pose="thinking_chin", head_yaw=0.14, head_roll=-0.06, body_yaw=0.12, mouth_open=0.30, mouth_smile=0.55, brow_left=-0.005, brow_right=0.080, glasses=True),

    # Relaxed Cashmere Sweater (Tea / Casual Segment)
    "relaxed_tea":               dict(outfit="relaxed_sweater", pose="tea_relaxed", head_yaw=-0.08, head_roll=0.04, body_yaw=-0.08, mouth_open=0.0, mouth_smile=0.95, brow_left=0.02, brow_right=0.05, glasses=False),
    "relaxed_tea_talk":          dict(outfit="relaxed_sweater", pose="tea_relaxed", head_yaw=-0.08, head_roll=0.04, body_yaw=-0.08, mouth_open=0.32, mouth_smile=0.80, brow_left=0.02, brow_right=0.05, glasses=False),
    "relaxed_point":             dict(outfit="relaxed_sweater", pose="point_left", head_yaw=0.10, body_yaw=-0.08, mouth_open=0.32, mouth_smile=0.80, look_x=-0.16, glasses=False),

    # Detective Trench Coat (Investigation Board)
    "detective_inspect":         dict(outfit="detective_trench", pose="detective_inspect", head_yaw=0.14, body_yaw=0.10, mouth_open=0.0, mouth_smile=0.75, brow_left=0.02, brow_right=0.07, look_x=0.15, glasses=True),
    "detective_inspect_talk":    dict(outfit="detective_trench", pose="detective_inspect", head_yaw=0.14, body_yaw=0.10, mouth_open=0.36, mouth_smile=0.68, brow_left=0.02, brow_right=0.07, look_x=0.15, glasses=True),
}


def export_mascot_pack(out_dir="./assets/mascot", width=380, height=440, names=None, force=False):
    os.makedirs(out_dir, exist_ok=True)
    to_render = names if names is not None else list(MASCOT_PRESETS.keys())
    pack = {}
    t0 = time.time()
    for name in to_render:
        fpath = os.path.join(out_dir, f"{name}.png")
        if os.path.exists(fpath) and not force:
            pack[name] = cv2.imread(fpath, cv2.IMREAD_UNCHANGED)
            continue
        kw = MASCOT_PRESETS[name]
        bgra = render_character(width, height, bg_color=None, **kw)
        cv2.imwrite(fpath, bgra)
        pack[name] = bgra
    print(f"[mascot] Loaded/rendered {len(pack)} BGRA mascot sprites in {time.time() - t0:.2f}s")
    return pack


def render_mascot_contact_sheet(pack, out_path="./assets_preview_mascot_pack.png", font_dir="./fonts"):
    hero_keys = [
        ("burgundy_welcome_closed", "Anchor Welcome"),
        ("burgundy_point_talk1", "Point & Explain"),
        ("burgundy_shocked", "Breaking Shock"),
        ("savile_thinking", "Savile Analysis"),
        ("relaxed_tea", "Relaxed Tea & Feed"),
        ("detective_inspect", "Detective Dots"),
    ]
    cols, rows = 3, 2
    tw, th = 400, 460
    sheet = make_studio_backdrop(cols * tw, rows * th)
    f_lbl = get_font("sans_bold", 19, font_dir=font_dir)
    f_sub = get_font("mono_bold", 13, font_dir=font_dir)

    for idx, (k, title) in enumerate(hero_keys):
        r, c = divmod(idx, cols)
        x0, y0 = c * tw, r * th
        sheet = alpha_composite(sheet, pack[k], x0 + 18, y0 + 10, scale=0.82)
        pil = Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(pil)
        dr.rectangle([x0 + 14, y0 + th - 58, x0 + tw - 14, y0 + th - 12], fill=(20, 26, 38), outline=(60, 74, 98), width=1)
        dr.text((x0 + 28, y0 + th - 51), title, font=f_lbl, fill=PALETTE["gold_bright"])
        dr.text((x0 + 28, y0 + th - 28), f"sprite: {k}.png", font=f_sub, fill=PALETTE["muted_slate"])
        sheet = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    cv2.imwrite(out_path, sheet)
    print(f"[mascot] Saved contact sheet: {out_path}")
    return sheet


def export_turntable(out_gif="./assets_turntable.gif", outfit="burgundy_suit", pose="anchor_welcome", steps=16, w=320, h=380):
    frames = []
    for i in range(steps):
        ang = (i / steps) * 2.0 * math.pi
        bgr = render_character(
            w, h, outfit=outfit, pose=pose,
            head_yaw=ang, body_yaw=ang,
            mouth_open=0.0, mouth_smile=0.92,
            bg_color=[0.09, 0.11, 0.16],
        )
        frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=90, loop=0)
    print(f"[mascot] Saved 360° turntable GIF: {out_gif}")
    return out_gif


# ==============================================================================
# SECTION 5: EDITORIAL BROADCAST TEMPLATES
# ==============================================================================
def render_forbes_article_card(
    W=780,
    H=590,
    masthead="THE DAILY LEDGER",
    category="TECH & CYBERSECURITY  •  INVESTIGATION",
    headline="Tech Outages Are Piling Up. Is AI — Or Aging Code — Breaking The Internet?",
    subhead="From Microsoft 365 and a nationwide FAA ground stop to major U.S. banks and the NSA, a chaotic week exposes how fragile modern infrastructure has become.",
    author="By Jonathan Vance  •  Senior Infrastructure Editor",
    timestamp="Nov 19, 2026  •  08:15 AM EST",
    paragraphs=None,
    highlight_lines=None,
    highlight_progress=1.0,
    pull_quote="\"If it's a coincidence, it's one heck of a coincidence — every layer is interconnected.\"",
    quote_pop=1.0,
    font_dir="./fonts",
):
    if paragraphs is None:
        paragraphs = [
            "Between November 12 and November 17, critical digital pillars stumbled in rapid succession: Microsoft 365 locked out global inboxes, the FAA issued a rare nationwide ground stop, and banking delays rippled across JPMorgan Chase.",
            "While federal officials stressed there is zero evidence of a coordinated cyberattack, an urgent FBI advisory warned that hackers are deploying autonomous AI tools like ARTEX to probe unpatched systems in under three hours.",
            "Analysts now warn that legacy networks were never engineered to survive both hyperscale AI workloads and rapid-fire emergency patching cycles.",
        ]
    if highlight_lines is None:
        highlight_lines = [
            (1, "autonomous AI tools like ARTEX to probe unpatched systems in under three hours."),
            (2, "legacy networks were never engineered to survive both hyperscale AI workloads"),
        ]

    pil = Image.new("RGB", (W, H), PALETTE["paper_bg"])
    dr = ImageDraw.Draw(pil)

    # Masthead Bar
    dr.rectangle([0, 0, W, 56], fill=(16, 20, 28))
    dr.rectangle([0, 56, W, 60], fill=PALETTE["gold"])
    f_mast = get_font("serif_bold", 26, font_dir=font_dir)
    f_nav = get_font("sans_bold", 12, font_dir=font_dir)
    dr.text((28, 13), masthead, font=f_mast, fill=PALETTE["ivory"])
    nav_x = W - 260
    for lbl in ["TECH", "MARKETS", "CYBER", "LIVE"]:
        col = PALETTE["crimson_glow"] if lbl == "LIVE" else PALETTE["muted_slate"]
        dr.text((nav_x, 21), lbl, font=f_nav, fill=col)
        nav_x += 62

    # Category & Headline
    y = 70
    f_cat = get_font("sans_bold", 13, font_dir=font_dir)
    dr.rectangle([28, y, 28 + int(dr.textlength(category, font=f_cat)) + 18, y + 24], fill=(235, 228, 214))
    dr.text((37, y + 5), category, font=f_cat, fill=PALETTE["crimson"])

    y += 30
    f_head = get_font("serif_bold", 26, font_dir=font_dir)
    h_lines = wrap_text(dr, headline, f_head, W - 56)
    for ln in h_lines:
        dr.text((28, y), ln, font=f_head, fill=PALETTE["paper_ink"])
        y += 29

    y += 6
    f_sub = get_font("sans_reg", 15, font_dir=font_dir)
    s_lines = wrap_text(dr, subhead, f_sub, W - 56)
    for ln in s_lines:
        dr.text((28, y), ln, font=f_sub, fill=PALETTE["paper_sub"])
        y += 18

    # Byline
    y += 10
    dr.line([(28, y), (W - 28, y)], fill=PALETTE["paper_rule"], width=1)
    y += 10
    f_auth = get_font("sans_bold", 13, font_dir=font_dir)
    f_time = get_font("mono_reg", 12, font_dir=font_dir)
    dr.ellipse([28, y, 54, y + 26], fill=(32, 48, 76))
    dr.text((35, y + 5), "JV", font=get_font("sans_bold", 11, font_dir=font_dir), fill=PALETTE["ivory"])
    dr.text((64, y + 4), author, font=f_auth, fill=PALETTE["paper_ink"])
    tw = dr.textlength(timestamp, font=f_time)
    dr.text((W - 28 - tw, y + 5), timestamp, font=f_time, fill=PALETTE["paper_sub"])
    y += 34
    dr.line([(28, y), (W - 28, y)], fill=PALETTE["paper_rule"], width=1)
    y += 12

    # Body Paragraphs with Animated Highlighter
    f_body = get_font("serif_reg", 14, font_dir=font_dir)
    hl_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    hl_dr = ImageDraw.Draw(hl_layer)

    total_hl_chars = sum(len(sub) for _, sub in highlight_lines)
    chars_budget = int(clamp01(highlight_progress) * total_hl_chars)
    chars_used = 0
    max_body_y = (H - 96) if (pull_quote and H >= 340) else (H - 12)

    for p_idx, para in enumerate(paragraphs):
        p_lines = wrap_text(dr, para, f_body, W - 56)
        targets = [sub for idx, sub in highlight_lines if idx == p_idx]
        for ln in p_lines:
            if y + 18 > max_body_y:
                break
            for tgt in targets:
                words_tgt = tgt.split()
                for w_start in range(len(words_tgt)):
                    for w_end in range(len(words_tgt), w_start, -1):
                        frag = " ".join(words_tgt[w_start:w_end])
                        if len(frag) >= 6 and frag in ln:
                            pos = ln.find(frag)
                            pre = ln[:pos]
                            x0 = 28 + dr.textlength(pre, font=f_body)
                            w_frag = dr.textlength(frag, font=f_body)
                            rem = max(0, chars_budget - chars_used)
                            frac = clamp01(rem / max(1, len(frag)))
                            chars_used += len(frag)
                            if frac > 0.01:
                                hl_dr.rounded_rectangle(
                                    [x0 - 2, y - 1, x0 + w_frag * frac + 2, y + 18],
                                    radius=3,
                                    fill=(255, 228, 68, 175),
                                )
                            break
                    else:
                        continue
                    break
            dr.text((28, y), ln, font=f_body, fill=(28, 32, 40))
            y += 18
        y += 6

    pil_rgba = pil.convert("RGBA")
    arr_base = np.array(pil_rgba, dtype=np.float32)
    arr_hl = np.array(hl_layer, dtype=np.float32)
    a_hl = arr_hl[..., 3:4] / 255.0
    blended = arr_base[..., :3] * (1.0 - a_hl + a_hl * (arr_hl[..., :3] / 255.0))
    pil = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(pil)

    # Floating Pull-Quote Card
    if pull_quote and quote_pop > 0.02 and H >= 340:
        qp = ease_out_back(quote_pop)
        qy = int(min(max(y + 8, H - 88), H - 82) + (1.0 - qp) * 28)
        dr.rounded_rectangle([28, qy, W - 28, qy + 68], radius=10, fill=(241, 236, 224), outline=PALETTE["gold"], width=2)
        dr.rectangle([28, qy, 36, qy + 68], fill=PALETTE["crimson"])
        f_q = get_font("serif_italic", 15, font_dir=font_dir)
        qlines = wrap_text(dr, pull_quote, f_q, W - 90)
        ty = qy + 11
        for qln in qlines[:2]:
            dr.text((48, ty), qln, font=f_q, fill=PALETTE["paper_ink"])
            ty += 22

    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def render_forum_thread_card(
    W=680,
    H=600,
    subreddit="r/sysadmin",
    post_author="u/packet_witch",
    post_time="3h ago",
    flair="INFRASTRUCTURE MEGATHREAD",
    post_title="Anyone else watching Microsoft, FAA, Chase, and now the NSA go down in the same 5 days?!",
    upvotes=14820,
    upvote_active=True,
    comments=None,
    scroll_y=0.0,
    highlight_idx=0,
    font_dir="./fonts",
):
    if comments is None:
        comments = [
            dict(
                user="u/bgp_veteran", tag="Principal Cloud Arch", mins="2h ago", votes="4.2k", depth=0,
                color=(58, 128, 225),
                body="Everyone blames hackers first, but look at the timeline: M365 was a network gateway defect, FAA was a comms meltdown, and banks hit patch-day race conditions.",
            ),
            dict(
                user="u/secops_maya", tag="Incident Response", mins="1h ago", votes="2.9k", depth=1,
                color=(218, 78, 88),
                body="True, NOT a single coordinated attack — YET the FBI just warned hackers are using agentic AI like ARTEX to go from scan to root in under 3 hours.",
            ),
            dict(
                user="u/tarmac_ops", tag="Aviation IT", mins="58m ago", votes="1.7k", depth=0,
                color=(224, 165, 58),
                body="At JFK during the ground stop our backup boards stayed dark for 45 mins. Single-vendor concentration is the real ticking time bomb.",
            ),
            dict(
                user="u/kernel_tea", tag="SRE Lead", mins="34m ago", votes="940", depth=1,
                color=(46, 178, 130),
                body="Wait until every company rushes emergency AI-generated patches into 20-year-old legacy servers at the exact same time. Welcome to 2026.",
            ),
            dict(
                user="u/cloud_watcher", tag="DevOps", mins="19m ago", votes="615", depth=0,
                color=(148, 108, 224),
                body="My manager asked why Slack, Outlook, and my flight home all broke in one week. Sent him this thread.",
            ),
        ]

    pil = Image.new("RGB", (W, H), PALETTE["forum_bg"])
    dr = ImageDraw.Draw(pil)

    hdr_h = 152
    dr.rectangle([0, 0, W, hdr_h], fill=(23, 29, 40))
    dr.line([(0, hdr_h), (W, hdr_h)], fill=(50, 62, 82), width=2)

    dr.ellipse([20, 16, 48, 44], fill=PALETTE["forum_orange"])
    dr.text((27, 21), "r/", font=get_font("sans_bold", 14, font_dir=font_dir), fill=(255, 255, 255))
    dr.text((58, 17), subreddit, font=get_font("sans_bold", 15, font_dir=font_dir), fill=PALETTE["ivory"])
    dr.text((58, 35), f"Posted by {post_author}  •  {post_time}", font=get_font("sans_reg", 12, font_dir=font_dir), fill=PALETTE["muted_slate"])

    f_fl = get_font("mono_bold", 11, font_dir=font_dir)
    fw = int(dr.textlength(flair, font=f_fl)) + 16
    dr.rounded_rectangle([W - fw - 20, 18, W - 20, 40], radius=11, fill=(58, 32, 38), outline=PALETTE["crimson"], width=1)
    dr.text((W - fw - 12, 23), flair, font=f_fl, fill=PALETTE["crimson_glow"])

    f_pt = get_font("sans_bold", 18, font_dir=font_dir)
    t_lines = wrap_text(dr, post_title, f_pt, W - 44)
    ty = 56
    for ln in t_lines[:2]:
        dr.text((20, ty), ln, font=f_pt, fill=PALETTE["ivory"])
        ty += 24

    pill_y = 112
    up_bg = (52, 32, 24) if upvote_active else (34, 42, 56)
    up_col = PALETTE["forum_orange"] if upvote_active else PALETTE["ivory"]
    dr.rounded_rectangle([20, pill_y, 136, pill_y + 28], radius=14, fill=up_bg, outline=up_col if upvote_active else (60, 72, 92), width=1)
    dr.polygon([(34, pill_y + 18), (41, pill_y + 8), (48, pill_y + 18)], fill=up_col)
    dr.text((56, pill_y + 7), f"{upvotes:,}", font=get_font("mono_bold", 13, font_dir=font_dir), fill=up_col)
    dr.rounded_rectangle([148, pill_y, 290, pill_y + 28], radius=14, fill=(32, 40, 54))
    dr.text((162, pill_y + 7), "1,420 Comments", font=get_font("sans_bold", 12, font_dir=font_dir), fill=PALETTE["muted_slate"])
    dr.rounded_rectangle([302, pill_y, 412, pill_y + 28], radius=14, fill=(32, 40, 54))
    dr.text((318, pill_y + 7), "Sort: Top", font=get_font("sans_bold", 12, font_dir=font_dir), fill=PALETTE["gold"])

    vp_h = H - hdr_h
    scroll_img = Image.new("RGB", (W, vp_h), PALETTE["forum_bg"])
    sdr = ImageDraw.Draw(scroll_img)

    cy = int(16 - scroll_y)
    f_user = get_font("sans_bold", 13, font_dir=font_dir)
    f_tag = get_font("mono_bold", 11, font_dir=font_dir)
    f_body = get_font("sans_reg", 14, font_dir=font_dir)

    for idx, c in enumerate(comments):
        indent = 20 + c["depth"] * 38
        card_w = W - indent - 22
        b_lines = wrap_text(sdr, c["body"], f_body, card_w - 30)
        card_h = 54 + len(b_lines) * 20 + 18

        is_hl = idx == highlight_idx
        card_fill = (32, 42, 60) if is_hl else PALETTE["forum_card"]
        card_outline = PALETTE["gold"] if is_hl else (44, 54, 72)

        if c["depth"] > 0:
            sdr.line([(indent - 18, cy - 6), (indent - 18, cy + card_h)], fill=PALETTE["forum_thread_line"], width=2)

        sdr.rounded_rectangle(
            [indent, cy, indent + card_w, cy + card_h],
            radius=12, fill=card_fill, outline=card_outline, width=2 if is_hl else 1,
        )

        av_x, av_y = indent + 14, cy + 12
        sdr.ellipse([av_x, av_y, av_x + 26, av_y + 26], fill=c["color"])
        sdr.text((av_x + 8, av_y + 5), c["user"][2].upper(), font=get_font("sans_bold", 12, font_dir=font_dir), fill=(255, 255, 255))

        sdr.text((av_x + 34, av_y + 4), c["user"], font=f_user, fill=PALETTE["ivory"])
        ux_end = av_x + 34 + int(sdr.textlength(c["user"], font=f_user)) + 10
        tw_tag = int(sdr.textlength(c["tag"], font=f_tag)) + 12
        sdr.rounded_rectangle([ux_end, av_y + 2, ux_end + tw_tag, av_y + 20], radius=5, fill=(42, 54, 76))
        sdr.text((ux_end + 6, av_y + 5), c["tag"], font=f_tag, fill=PALETTE["gold_bright"])
        sdr.text((ux_end + tw_tag + 10, av_y + 5), f"• {c['mins']}", font=get_font("sans_reg", 11, font_dir=font_dir), fill=PALETTE["muted_slate"])

        vt_str = f"▲ {c['votes']}"
        vw = sdr.textlength(vt_str, font=get_font("mono_bold", 12, font_dir=font_dir))
        sdr.text((indent + card_w - vw - 14, av_y + 5), vt_str, font=get_font("mono_bold", 12, font_dir=font_dir), fill=PALETTE["forum_orange"])

        by = cy + 46
        for ln in b_lines:
            sdr.text((indent + 16, by), ln, font=f_body, fill=(230, 234, 242))
            by += 20

        cy += card_h + 12

    arr_vp = np.array(scroll_img, dtype=np.float32)
    fade_h = 34
    grad = np.linspace(1.0, 0.25, fade_h, dtype=np.float32)[:, None, None]
    arr_vp[-fade_h:] *= grad
    pil.paste(Image.fromarray(np.clip(arr_vp, 0, 255).astype(np.uint8)), (0, hdr_h))

    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def render_x_feed_card(
    W=640,
    H=600,
    posts=None,
    scroll_y=0.0,
    active_idx=0,
    font_dir="./fonts",
):
    if posts is None:
        posts = [
            dict(
                name="NetStatus Monitor", handle="@NetStatusLive", time="14m", badge="gold",
                avatar_col=(36, 98, 210), initials="NS",
                text="BREAKING: Multiple cascading disruptions logged across #Microsoft365, #FAA departure gates, and U.S. banking portals within 96 hours. Officials cite 'isolated defects' — engineers remain skeptical.",
                quote=dict(handle="@FAA_SystemOps • Official", text="Nationwide ground stop lifted after comms gateway reset. Residual delays expected across major hubs."),
                replies="2.4K", reposts="18.9K", likes="64.2K", views="3.1M",
            ),
            dict(
                name="Elena Rostova, CISSP", handle="@erostova_sec", time="41m", badge="blue",
                avatar_col=(188, 52, 74), initials="ER",
                text="Read the @FBI advisory carefully. Nobody is claiming #ARTEX caused the airline outage — the nightmare is that autonomous AI now finds unpatched flaws faster than humans can test emergency updates.",
                quote=None,
                replies="890", reposts="7.4K", likes="29.5K", views="1.4M",
            ),
            dict(
                name="Marcus Chen", handle="@mchen_infra", time="1h", badge="blue",
                avatar_col=(38, 156, 118), initials="MC",
                text="We put 80% of global email, cloud, and payments on 4 providers and then acted shocked when patch Tuesday ripples across the planet. #CloudFragility #Outage2026",
                quote=None,
                replies="412", reposts="3.8K", likes="15.1K", views="680K",
            ),
        ]

    pil = Image.new("RGB", (W, H), PALETTE["x_bg"])
    dr = ImageDraw.Draw(pil)

    hdr_h = 54
    dr.rectangle([0, 0, W, hdr_h], fill=(22, 27, 37))
    dr.line([(0, hdr_h), (W, hdr_h)], fill=PALETTE["x_border"], width=1)
    dr.line([(24, 16), (42, 38)], fill=PALETTE["ivory"], width=3)
    dr.line([(28, 16), (46, 38)], fill=PALETTE["ivory"], width=2)
    dr.line([(45, 16), (24, 38)], fill=PALETTE["ivory"], width=3)

    dr.text((66, 17), "For You", font=get_font("sans_bold", 15, font_dir=font_dir), fill=PALETTE["ivory"])
    dr.rectangle([66, hdr_h - 4, 124, hdr_h], fill=PALETTE["x_blue"])
    dr.text((156, 17), "Breaking Tech", font=get_font("sans_bold", 15, font_dir=font_dir), fill=PALETTE["muted_slate"])
    dr.text((W - 115, 19), "LIVE FEED", font=get_font("mono_bold", 12, font_dir=font_dir), fill=PALETTE["crimson_glow"])

    vp_h = H - hdr_h
    vp = Image.new("RGB", (W, vp_h), PALETTE["x_bg"])
    vdr = ImageDraw.Draw(vp)

    py = int(14 - scroll_y)
    f_name = get_font("sans_bold", 15, font_dir=font_dir)
    f_hdl = get_font("sans_reg", 13, font_dir=font_dir)
    f_body = get_font("sans_reg", 15, font_dir=font_dir)
    f_stat = get_font("mono_bold", 12, font_dir=font_dir)

    for idx, p in enumerate(posts):
        card_x, card_w = 16, W - 32
        lines = wrap_text(vdr, p["text"], f_body, card_w - 86)
        q_lines = wrap_text(vdr, p["quote"]["text"], get_font("sans_reg", 13, font_dir=font_dir), card_w - 112) if p["quote"] else []
        q_h = (36 + len(q_lines) * 18 + 10) if p["quote"] else 0
        card_h = 52 + len(lines) * 21 + (q_h + 10 if p["quote"] else 0) + 38

        is_act = idx == active_idx
        c_fill = (30, 38, 54) if is_act else PALETTE["x_card"]
        c_out = PALETTE["x_blue"] if is_act else PALETTE["x_border"]
        vdr.rounded_rectangle(
            [card_x, py, card_x + card_w, py + card_h],
            radius=16, fill=c_fill, outline=c_out, width=2 if is_act else 1,
        )

        ax, ay = card_x + 16, py + 16
        vdr.ellipse([ax, ay, ax + 42, ay + 42], fill=p["avatar_col"])
        vdr.text((ax + 11, ay + 12), p["initials"], font=get_font("sans_bold", 15, font_dir=font_dir), fill=(255, 255, 255))

        nx = ax + 54
        vdr.text((nx, ay + 2), p["name"], font=f_name, fill=PALETTE["ivory"])
        nw = int(vdr.textlength(p["name"], font=f_name))
        b_col = PALETTE["gold"] if p["badge"] == "gold" else PALETTE["x_blue"]
        draw_verified_badge(vdr, nx + nw + 12, ay + 10, r=8, color=b_col)
        vdr.text((nx + nw + 26, ay + 3), f"{p['handle']}  •  {p['time']}", font=f_hdl, fill=PALETTE["muted_slate"])

        by = ay + 32
        for ln in lines:
            wx = nx
            for word in ln.split(" "):
                wcol = PALETTE["x_blue"] if (word.startswith("#") or word.startswith("@")) else (236, 240, 246)
                vdr.text((wx, by), word, font=f_body, fill=wcol)
                wx += vdr.textlength(word + " ", font=f_body)
            by += 21

        if p["quote"]:
            by += 6
            qx, qw = nx, card_w - 86
            vdr.rounded_rectangle([qx, by, qx + qw, by + q_h], radius=12, fill=(20, 25, 34), outline=(58, 70, 92), width=1)
            vdr.text((qx + 12, by + 9), p["quote"]["handle"], font=get_font("sans_bold", 12, font_dir=font_dir), fill=PALETTE["gold_bright"])
            qty = by + 29
            for ql in q_lines:
                vdr.text((qx + 12, qty), ql, font=get_font("sans_reg", 13, font_dir=font_dir), fill=(210, 218, 230))
                qty += 18
            by += q_h + 6

        sy = py + card_h - 28
        stats = [
            (f"Reply {p['replies']}", PALETTE["muted_slate"]),
            (f"Repost {p['reposts']}", PALETTE["emerald"]),
            (f"Like {p['likes']}", PALETTE["crimson_glow"]),
            (f"Views {p['views']}", PALETTE["muted_slate"]),
        ]
        sx = nx
        for st_txt, st_col in stats:
            vdr.text((sx, sy), st_txt, font=f_stat, fill=st_col)
            sx += int(vdr.textlength(st_txt, font=f_stat)) + 24

        py += card_h + 12

    arr_vp = np.array(vp, dtype=np.float32)
    fade_h = 32
    arr_vp[-fade_h:] *= np.linspace(1.0, 0.25, fade_h, dtype=np.float32)[:, None, None]
    pil.paste(Image.fromarray(np.clip(arr_vp, 0, 255).astype(np.uint8)), (0, hdr_h))

    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def render_investigation_board(
    W=1280,
    H=720,
    nodes=None,
    edges=None,
    progress=1.0,
    cam_x=640.0,
    cam_y=360.0,
    cam_zoom=1.0,
    pulse_phase=0.0,
    title="INVESTIGATION BOARD: THE NOVEMBER 2026 OUTAGE CASCADE",
    font_dir="./fonts",
):
    if nodes is None:
        nodes = [
            dict(
                id="m365", x=220, y=205, tag="NODE 01 • NOV 12", title="Microsoft 365 Outage",
                sub="Gateway defect + capacity drop", status="CONFIRMED DEFECT", col=PALETTE["cobalt"],
            ),
            dict(
                id="faa", x=635, y=175, tag="NODE 02 • NOV 13", title="FAA Ground Stop",
                sub="Nationwide air travel halt", status="COMMS MELTDOWN", col=PALETTE["crimson"],
            ),
            dict(
                id="bank", x=1050, y=210, tag="NODE 03 • NOV 15-16", title="AWS, Chase & United",
                sub="Bank & airline patch cascade", status="PATCH CASCADE", col=PALETTE["gold"],
            ),
            dict(
                id="nsa", x=1010, y=520, tag="NODE 04 • NOV 17", title="NSA & Apple Hit",
                sub="Internal agency comms down", status="UNDER REVIEW", col=PALETTE["crimson"],
            ),
            dict(
                id="artex", x=610, y=535, tag="CRITICAL CLUE • FBI", title="FBI Alert: ARTEX AI",
                sub="AI exploits flaws in <3 hrs", status="AI THREAT VECTOR", col=PALETTE["crimson"],
            ),
            dict(
                id="root", x=210, y=515, tag="THE VERDICT", title="Legacy Fragility + AI",
                sub="Interconnected house of cards", status="PATTERN LINKED", col=PALETTE["gold"],
            ),
        ]
    if edges is None:
        edges = [
            ("m365", "faa", "48h window"),
            ("faa", "bank", "Ripple effect"),
            ("bank", "nsa", "Same week"),
            ("nsa", "artex", "FBI Warning?"),
            ("artex", "root", "Speed mismatch"),
            ("m365", "root", "Shared dependency"),
        ]

    world_w, world_h = 1280, 720
    y_g = np.linspace(-1.0, 1.0, H, dtype=np.float32)[:, None]
    x_g = np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, :]
    vign = np.exp(-((x_g * 0.8) ** 2 + (y_g * 0.9) ** 2) * 1.15)[..., None]
    bg = np.zeros((H, W, 3), dtype=np.float32)
    bg[:] = np.array([29, 20, 15], dtype=np.float32) * vign + np.array([14, 10, 8], dtype=np.float32) * (1.0 - vign)

    def w2s(wx, wy):
        sx = (wx - cam_x) * cam_zoom + W * 0.5
        sy = (wy - cam_y) * cam_zoom + H * 0.5
        return sx, sy

    step_g = 64
    for gx in range(0, world_w + 1, step_g):
        sx, _ = w2s(gx, 0)
        if 0 <= sx < W:
            cv2.line(bg, (int(sx), 0), (int(sx), H), (44, 34, 26), 1)
    for gy in range(0, world_h + 1, step_g):
        _, sy = w2s(0, gy)
        if 0 <= sy < H:
            cv2.line(bg, (0, int(sy)), (W, int(sy)), (44, 34, 26), 1)

    bg_u8 = np.clip(bg, 0, 255).astype(np.uint8)
    node_map = {n["id"]: n for n in nodes}

    yarn_glow = np.zeros((H, W, 3), dtype=np.float32)
    n_edges = len(edges)
    total_ep = clamp01(progress) * n_edges

    edge_labels = []
    for ei, (src_id, dst_id, elabel) in enumerate(edges):
        efrac = clamp01(total_ep - ei)
        if efrac <= 0.01:
            continue
        na, nb = node_map[src_id], node_map[dst_id]
        ax, ay = w2s(na["x"], na["y"] - 72)
        bx, by = w2s(nb["x"], nb["y"] - 72)
        dist = math.hypot(bx - ax, by - ay)
        cx_ctrl = 0.5 * (ax + bx)
        cy_ctrl = 0.5 * (ay + by) + min(55.0, dist * 0.14) * cam_zoom

        n_pts = 44
        max_k = max(2, int(round(efrac * n_pts)))
        pts = []
        for k in range(max_k + 1):
            t = k / n_pts
            px = (1 - t) ** 2 * ax + 2 * (1 - t) * t * cx_ctrl + t ** 2 * bx
            py = (1 - t) ** 2 * ay + 2 * (1 - t) * t * cy_ctrl + t ** 2 * by
            pts.append([int(round(px)), int(round(py))])
        pts_arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)

        cv2.polylines(yarn_glow, [pts_arr], False, (48, 52, 235), max(4, int(9 * cam_zoom)), cv2.LINE_AA)
        cv2.polylines(bg_u8, [pts_arr], False, (58, 56, 232), max(2, int(3.5 * cam_zoom)), cv2.LINE_AA)

        if 0.02 < efrac < 0.99:
            tip = pts[-1]
            cv2.circle(yarn_glow, tuple(tip), int(12 * cam_zoom), (80, 90, 255), -1)
            cv2.circle(bg_u8, tuple(tip), max(3, int(5 * cam_zoom)), (220, 235, 255), -1)
        elif efrac >= 0.99:
            mid_pt = pts[len(pts) // 2]
            edge_labels.append((mid_pt[0], mid_pt[1], elabel))

    yarn_blur = cv2.GaussianBlur(yarn_glow, (19, 19), 0) * 0.55
    bg_u8 = np.clip(bg_u8.astype(np.float32) + yarn_blur, 0, 255).astype(np.uint8)

    pil = Image.fromarray(cv2.cvtColor(bg_u8, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)

    cw_base, ch_base = 290, 162
    for ni, nd in enumerate(nodes):
        node_reveal = clamp01(progress * (len(nodes) + 1) - ni * 0.65)
        if node_reveal <= 0.02:
            continue
        pop = ease_out_back(node_reveal)
        sx, sy = w2s(nd["x"], nd["y"])
        cw = int(cw_base * cam_zoom * (0.85 + 0.15 * pop))
        ch = int(ch_base * cam_zoom * (0.85 + 0.15 * pop))
        x0, y0 = int(sx - cw * 0.5), int(sy - ch * 0.5)

        dr.rounded_rectangle([x0 + 6, y0 + 10, x0 + cw + 6, y0 + ch + 10], radius=int(12 * cam_zoom), fill=(8, 10, 14))
        dr.rounded_rectangle(
            [x0, y0, x0 + cw, y0 + ch],
            radius=int(12 * cam_zoom),
            fill=(24, 30, 44),
            outline=(72, 86, 114),
            width=max(1, int(2 * cam_zoom)),
        )
        dr.rectangle([x0 + 2, y0 + 2, x0 + cw - 2, y0 + int(8 * cam_zoom)], fill=nd["col"])

        px, py_pin = int(sx), int(y0 + 14 * cam_zoom)
        pulse_r = int((14 + 7 * math.sin(pulse_phase * 2 * math.pi + ni)) * cam_zoom)
        dr.ellipse([px - pulse_r, py_pin - pulse_r, px + pulse_r, py_pin + pulse_r], outline=(235, 60, 70), width=2)
        draw_pushpin(dr, px, py_pin, color=PALETTE["yarn_red"])

        f_tag = get_font("mono_bold", max(9, int(11 * cam_zoom)), font_dir=font_dir)
        f_ttl = get_font("sans_bold", max(11, int(15 * cam_zoom)), font_dir=font_dir)
        f_sub = get_font("sans_reg", max(10, int(12 * cam_zoom)), font_dir=font_dir)
        f_st = get_font("mono_bold", max(8, int(10 * cam_zoom)), font_dir=font_dir)

        dr.text((x0 + int(14 * cam_zoom), y0 + int(28 * cam_zoom)), nd["tag"], font=f_tag, fill=PALETTE["gold_bright"])
        ty = y0 + int(48 * cam_zoom)
        for ln in wrap_text(dr, nd["title"], f_ttl, cw - int(26 * cam_zoom))[:2]:
            dr.text((x0 + int(14 * cam_zoom), ty), ln, font=f_ttl, fill=PALETTE["ivory"])
            ty += int(19 * cam_zoom)
        ty += int(2 * cam_zoom)
        for ln in wrap_text(dr, nd["sub"], f_sub, cw - int(26 * cam_zoom))[:2]:
            dr.text((x0 + int(14 * cam_zoom), ty), ln, font=f_sub, fill=PALETTE["muted_slate"])
            ty += int(15 * cam_zoom)

        st_y = y0 + ch - int(26 * cam_zoom)
        st_w = int(dr.textlength(nd["status"], font=f_st)) + int(14 * cam_zoom)
        dr.rounded_rectangle(
            [x0 + int(14 * cam_zoom), st_y, x0 + int(14 * cam_zoom) + st_w, st_y + int(18 * cam_zoom)],
            radius=4, fill=(44, 24, 30), outline=PALETTE["crimson"], width=1,
        )
        dr.text((x0 + int(21 * cam_zoom), st_y + int(3 * cam_zoom)), nd["status"], font=f_st, fill=(255, 130, 135))

    f_el = get_font("mono_bold", max(9, int(11 * cam_zoom)), font_dir=font_dir)
    for mx, my, elabel in edge_labels:
        lw = int(dr.textlength(elabel, font=f_el)) + 16
        lh = int(20 * cam_zoom)
        dr.rounded_rectangle(
            [mx - lw // 2, my - lh // 2, mx + lw // 2, my + lh // 2],
            radius=6, fill=(20, 24, 34), outline=PALETTE["yarn_red"], width=1,
        )
        dr.text((mx - lw // 2 + 8, my - lh // 2 + int(4 * cam_zoom)), elabel, font=f_el, fill=PALETTE["ivory"])

    if title:
        f_title = get_font("mono_bold", 14, font_dir=font_dir)
        dr.rounded_rectangle(
            [24, 18, 24 + int(dr.textlength(title, font=f_title)) + 44, 52],
            radius=8, fill=(18, 24, 36), outline=PALETTE["crimson"], width=2,
        )
        dr.ellipse([36, 29, 48, 41], fill=PALETTE["crimson_glow"])
        dr.text((56, 27), title, font=f_title, fill=PALETTE["ivory"])

    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def render_outage_timeline_card(
    W=650,
    H=495,
    header="5-DAY OUTAGE CASCADE  •  NOV 12–17, 2026",
    rows=None,
    progress=1.0,
    font_dir="./fonts",
):
    if rows is None:
        rows = [
            ("NOV 12–13", "Microsoft 365 & Outlook", "Gateway defect & server capacity drop", 0.90, PALETTE["cobalt"]),
            ("NOV 13",    "FAA Nationwide Ground Stop", "Air traffic comms halt across U.S.", 0.96, PALETTE["crimson"]),
            ("NOV 15–16", "AWS, JPMorgan Chase & United", "Banking portals & flight systems stall", 0.82, PALETTE["gold"]),
            ("NOV 17",    "NSA Comms & Apple Services", "Agency network & consumer outage", 0.78, PALETTE["crimson"]),
            ("NOV 17–19", "FBI Warning: ARTEX AI Tool", "Autonomous AI exploits flaws in <3 hrs", 1.00, PALETTE["crimson_glow"]),
        ]

    pil = Image.new("RGB", (W, H), (22, 28, 40))
    dr = ImageDraw.Draw(pil)
    dr.rectangle([0, 0, W, 54], fill=(16, 20, 30))
    dr.rectangle([0, 54, W, 58], fill=PALETTE["crimson"])
    dr.text((24, 15), header, font=get_font("mono_bold", 16, font_dir=font_dir), fill=PALETTE["gold_bright"])

    y = 78
    for i, (dt, org, desc, sev, col) in enumerate(rows):
        p = ease_out_cubic(clamp01(progress * 5.5 - i * 0.75))
        if p <= 0.02:
            y += 82
            continue
        x_off = int((1.0 - p) * 60)
        dr.rounded_rectangle([24 + x_off, y, W - 24 + x_off, y + 70], radius=10, fill=(30, 38, 54), outline=(56, 68, 92), width=1)
        dr.rounded_rectangle([36 + x_off, y + 12, 138 + x_off, y + 36], radius=6, fill=(18, 22, 32))
        dr.text((44 + x_off, y + 17), dt, font=get_font("mono_bold", 12, font_dir=font_dir), fill=PALETTE["gold_bright"])
        dr.text((152 + x_off, y + 12), org, font=get_font("sans_bold", 17, font_dir=font_dir), fill=PALETTE["ivory"])
        dr.text((152 + x_off, y + 36), desc, font=get_font("sans_reg", 13, font_dir=font_dir), fill=PALETTE["muted_slate"])
        bar_w = int(130 * sev * p)
        dr.rounded_rectangle([W - 170 + x_off, y + 48, W - 40 + x_off, y + 57], radius=4, fill=(18, 22, 32))
        if bar_w > 4:
            dr.rounded_rectangle([W - 170 + x_off, y + 48, W - 170 + bar_w + x_off, y + 57], radius=4, fill=col)
        y += 82
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def render_templates_preview_sheet(out_path="./templates_preview_sheet.png", font_dir="./fonts"):
    art = render_forbes_article_card(720, 520, highlight_progress=0.92, quote_pop=1.0, font_dir=font_dir)
    frm = render_forum_thread_card(720, 520, scroll_y=35, highlight_idx=1, font_dir=font_dir)
    xfd = render_x_feed_card(720, 520, scroll_y=15, active_idx=0, font_dir=font_dir)
    brd = render_investigation_board(720, 520, cam_x=640, cam_y=360, cam_zoom=0.55, progress=1.0, pulse_phase=0.25, font_dir=font_dir)
    sheet = np.vstack([np.hstack([art, frm]), np.hstack([xfd, brd])])
    cv2.imwrite(out_path, sheet)
    print(f"[templates] Saved 2x2 templates preview sheet: {out_path}")
    return sheet


# ==============================================================================
# SECTION 6: HIGH-CTR YOUTUBE THUMBNAIL FACTORY
# ==============================================================================
def build_youtube_thumbnail(
    headline_top="IS AI BREAKING",
    headline_accent="THE INTERNET?",
    sub_pill="NOV 2026 OUTAGES EXPLAINED",
    subtitle="Microsoft • FAA • Banks • NSA • FBI ARTEX Alert",
    outfit="burgundy_suit",
    pose="shocked_breaking",
    article_kwargs=None,
    out_path="./youtube_thumbnail_demo.png",
    font_dir="./fonts",
):
    W, H = 1280, 720
    canvas = make_studio_backdrop(W, H, accent_glow=True)

    mini_board = render_investigation_board(
        W, H, progress=1.0, cam_x=640, cam_y=360, cam_zoom=0.98, title="", font_dir=font_dir
    )
    canvas = cv2.addWeighted(canvas, 0.78, mini_board, 0.22, 0)

    grad_x = np.linspace(0.95, 0.08, W, dtype=np.float32)[None, :, None]
    canvas = np.clip(canvas.astype(np.float32) * (1.0 - 0.62 * grad_x), 0, 255).astype(np.uint8)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    glow = np.exp(-(((xx - 980) / 240) ** 2 + ((yy - 390) / 280) ** 2))[..., None]
    canvas = np.clip(canvas.astype(np.float32) + glow * np.array([38, 86, 138], dtype=np.float32), 0, 255).astype(np.uint8)

    art_kw = dict(highlight_progress=1.0, pull_quote=None, font_dir=font_dir)
    if article_kwargs:
        art_kw.update(article_kwargs)
    mini_art = render_forbes_article_card(450, 260, **art_kw)
    cv2.rectangle(mini_art, (0, 0), (449, 259), (85, 182, 230), 6)
    mini_bgra = cv2.cvtColor(mini_art, cv2.COLOR_BGR2BGRA)
    mini_bgra[..., 3] = 255

    pad = 40
    padded = cv2.copyMakeBorder(mini_bgra, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
    M = cv2.getRotationMatrix2D((padded.shape[1] / 2, padded.shape[0] / 2), -4.2, 1.0)
    rot_card = cv2.warpAffine(
        padded, M, (padded.shape[1], padded.shape[0]),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
    )
    canvas = alpha_composite(canvas, rot_card, x=24, y=380)

    dot_x, dot_y = 485, 500
    cv2.line(canvas, (dot_x, dot_y), (795, 345), (54, 46, 232), 6, cv2.LINE_AA)
    cv2.circle(canvas, (dot_x, dot_y), 14, (54, 46, 232), -1, cv2.LINE_AA)
    cv2.circle(canvas, (dot_x, dot_y), 24, (95, 86, 255), 3, cv2.LINE_AA)
    cv2.circle(canvas, (dot_x, dot_y), 6, (235, 240, 255), -1, cv2.LINE_AA)

    char_bgra = render_character(
        560, 650,
        outfit=outfit, pose=pose,
        head_yaw=-0.06, head_pitch=-0.03,
        mouth_open=0.62, mouth_smile=0.40,
        brow_left=0.085, brow_right=0.085,
        look_x=-0.10, glasses=True, bg_color=None,
    )
    char_scaled = scale_bgra_premultiplied(char_bgra, 1.18)
    y_place = flush_anchor_y(char_scaled, H + 6)
    canvas = alpha_composite(canvas, char_scaled, x=645, y=y_place, scale=1.0)

    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)

    f_pill = get_font("mono_bold", 22, font_dir=font_dir)
    pw = int(dr.textlength(sub_pill, font=f_pill)) + 34
    dr.rounded_rectangle([54, 46, 54 + pw, 92], radius=8, fill=PALETTE["crimson"], outline=PALETTE["gold_bright"], width=2)
    dr.text((71, 57), sub_pill, font=f_pill, fill=PALETTE["ivory"])

    f_big1 = get_font("sans_bold", 82, font_dir=font_dir)
    f_big2 = get_font("sans_bold", 88, font_dir=font_dir)
    dr.text((58, 120), headline_top, font=f_big1, fill=(6, 8, 12))
    dr.text((52, 114), headline_top, font=f_big1, fill=PALETTE["ivory"])
    dr.text((58, 212), headline_accent, font=f_big2, fill=(6, 8, 12))
    dr.text((52, 206), headline_accent, font=f_big2, fill=PALETTE["gold_bright"])

    dr.text((56, 322), subtitle, font=get_font("sans_bold", 25, font_dir=font_dir), fill=(224, 232, 244))

    out = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    cv2.imwrite(out_path, out)
    print(f"[thumbnail] Saved YouTube thumbnail: {out_path}")
    return out


# ==============================================================================
# SECTION 7: 24FPS BROADCAST VIDEO BUILDER & STORYBOARD
# ==============================================================================
def make_badge_bgra(brand="THE STERLING BRIEF", tag="LIVE", font_dir="./fonts"):
    W, H = 266, 38
    pil = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(pil)
    dr.rounded_rectangle([0, 0, W - 1, H - 1], radius=8, fill=(18, 23, 34, 240), outline=PALETTE["gold"] + (255,), width=1)
    dr.rounded_rectangle([0, 0, 58, H - 1], radius=8, fill=PALETTE["crimson"] + (255,))
    dr.rectangle([48, 0, 58, H - 1], fill=PALETTE["crimson"] + (255,))
    dr.text((10, 10), tag, font=get_font("mono_bold", 14, font_dir=font_dir), fill=PALETTE["ivory"] + (255,))
    dr.text((68, 10), brand, font=get_font("sans_bold", 14, font_dir=font_dir), fill=PALETTE["gold_bright"] + (255,))
    return np.array(pil)[..., [2, 1, 0, 3]]


def make_lower_third_bgra(title, subtitle, font_dir="./fonts"):
    W, H = 430, 62
    pil = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(pil)
    dr.rounded_rectangle([0, 0, W - 1, H - 1], radius=8, fill=(16, 21, 32, 238), outline=PALETTE["gold"] + (255,), width=2)
    dr.rectangle([0, 0, 8, H - 1], fill=PALETTE["crimson"] + (255,))
    dr.text((20, 10), title, font=get_font("serif_bold", 19, font_dir=font_dir), fill=PALETTE["ivory"] + (255,))
    dr.text((20, 36), subtitle, font=get_font("mono_bold", 12, font_dir=font_dir), fill=PALETTE["gold_bright"] + (255,))
    return np.array(pil)[..., [2, 1, 0, 3]]


def make_ticker_tape(ticker_text, W=1280, tick_h=36, font_dir="./fonts"):
    f_tick = get_font("sans_bold", 14, font_dir=font_dir)
    tmp = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    tw_one = max(1, int(math.ceil(tmp.textlength(ticker_text, font=f_tick))))
    reps = max(3, int(math.ceil((W + tw_one * 2) / tw_one)))
    tape_w = tw_one * reps
    pil = Image.new("RGB", (tape_w, tick_h - 2), (14, 18, 26))
    dr = ImageDraw.Draw(pil)
    dr.text((0, 7), ticker_text * reps, font=f_tick, fill=PALETTE["ivory"])
    tape_bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    pb = Image.new("RGB", (152, tick_h), PALETTE["crimson"])
    pdr = ImageDraw.Draw(pb)
    pdr.line([(0, 0), (152, 0)], fill=PALETTE["gold"], width=2)
    pdr.text((16, 9), "DAILY BRIEF", font=get_font("mono_bold", 15, font_dir=font_dir), fill=PALETTE["ivory"])
    badge = cv2.cvtColor(np.array(pb), cv2.COLOR_RGB2BGR)
    return tape_bgr, tw_one, badge


def talk_sprite(scaled_pack, closed_key, talk_keys, frame_idx, fps=24, blink_key=None):
    t = frame_idx / fps
    if blink_key and (frame_idx % 82) in (77, 78, 79):
        return scaled_pack[blink_key]
    speech_env = math.sin(t * 9.5) + 0.5 * math.sin(t * 17.3)
    if (frame_idx % 72) > 60:
        return scaled_pack[closed_key]
    if speech_env > 0.35 and len(talk_keys) >= 2:
        return scaled_pack[talk_keys[1]]
    elif speech_env > -0.25:
        return scaled_pack[talk_keys[0]]
    return scaled_pack[closed_key]


def build_demo_video(
    out_mp4="./daily_news_demo.mp4",
    storyboard_path="./video_storyboard_preview.png",
    mascot_dir="./assets/mascot",
    font_dir="./fonts",
    fps=24,
    duration_s=16,
    story_config=None,
):
    W, H = 1280, 720
    total_frames = fps * duration_s
    pack = export_mascot_pack(out_dir=mascot_dir)
    cfg = story_config or {}

    # Pre-scale mascot sprites with premultiplied alpha
    sp_124 = {k: scale_bgra_premultiplied(pack[k], 1.24) for k in ["burgundy_welcome_closed", "burgundy_welcome_talk1", "burgundy_welcome_talk2", "burgundy_welcome_blink"]}
    sp_122 = {k: scale_bgra_premultiplied(pack[k], 1.22) for k in ["burgundy_point_closed", "burgundy_point_talk1"]}
    sp_120 = {k: scale_bgra_premultiplied(pack[k], 1.20) for k in ["relaxed_tea", "relaxed_tea_talk"]}
    sp_092 = {k: scale_bgra_premultiplied(pack[k], 0.92) for k in ["detective_inspect", "detective_inspect_talk"]}

    # Flush-anchor Y bases behind the 36px ticker bar (H - 28)
    y_base_s1 = flush_anchor_y(sp_124["burgundy_welcome_closed"], H - 28)
    y_base_s2 = flush_anchor_y(sp_122["burgundy_point_closed"], H - 28)
    y_base_s3 = flush_anchor_y(sp_120["relaxed_tea"], H - 28)
    y_base_s4 = flush_anchor_y(sp_092["detective_inspect"], H - 28)

    studio_bg = make_studio_backdrop(W, H, accent_glow=True)
    badge_bgra = make_badge_bgra(font_dir=font_dir)
    lt_s1 = make_lower_third_bgra("SIR BARNABY STERLING", "CHIEF TECH & CYBER CORRESPONDENT", font_dir=font_dir)
    lt_s2 = make_lower_third_bgra("THE DAILY LEDGER  •  SPECIAL REPORT", "ANALYZING THE NOV 2026 INFRASTRUCTURE WAVE", font_dir=font_dir)
    lt_s3a = make_lower_third_bgra("SIR BARNABY (OFF-AIR BRIEF)", "LIVE COMMUNITY REACTION  •  r/sysadmin", font_dir=font_dir)
    lt_s3b = make_lower_third_bgra("SIR BARNABY (OFF-AIR BRIEF)", "BREAKING SOCIAL PULSE  •  X FEED", font_dir=font_dir)
    lt_s4 = make_lower_third_bgra("CONNECTING THE DOTS", "WHY IT HAPPENED ALL AT ONCE", font_dir=font_dir)

    ticker_text = cfg.get(
        "ticker_text",
        "BREAKING BRIEFING  •  NOV 12–17 OUTAGE WAVE: MICROSOFT 365  •  FAA GROUND STOP  •  AWS & JPMORGAN CHASE  •  NSA INTERNAL COMMS  •  FBI WARNS ON AUTONOMOUS AI TOOL 'ARTEX'  •  LEGACY FRAGILITY EXPOSED  •  ",
    )
    tape_bgr, tw_one, tick_badge = make_ticker_tape(ticker_text, W, 36, font_dir=font_dir)

    shadow_baker = ShadowCardBaker()
    raw_mp4 = os.path.splitext(out_mp4)[0] + "_raw.mp4"
    vw = cv2.VideoWriter(raw_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    storyboard_frames = {}
    t0 = time.time()
    last_card_key = None
    last_card_bgra = None
    last_pad = 0

    def stamp_ticker(img, off):
        img[H - 36:H, 0:152] = tick_badge
        img[H - 36:H - 34, 152:W] = (85, 182, 230)
        img[H - 34:H, 152:W] = tape_bgr[:, off:off + (W - 152)]

    for f in range(total_frames):
        t_sec = f / fps
        tick_off = int(t_sec * 95.0) % tw_one
        bob_y = int(round((math.sin(t_sec * 2.8) - 1.0) * 3.5))

        # Scene 1 (0.0s .. 3.5s): Anchor Studio Cold Open + Timeline
        if t_sec < 3.5:
            frame = studio_bg.copy()
            step_p = clamp01((f // 2 * 2) / (2.2 * fps))
            ck = ("s1", round(step_p, 2))
            if ck != last_card_key:
                tl = render_outage_timeline_card(650, 495, progress=step_p, font_dir=font_dir, **cfg.get("timeline_kwargs", {}))
                last_card_bgra, last_pad = shadow_baker.bake(tl, radius=16)
                last_card_key = ck

            pop_x = int(565 + (1.0 - ease_out_cubic(clamp01(t_sec / 0.6))) * 160)
            frame = fast_paste_bgra(frame, last_card_bgra, pop_x - last_pad, 86 - last_pad)

            sprite = talk_sprite(sp_124, "burgundy_welcome_closed", ["burgundy_welcome_talk1", "burgundy_welcome_talk2"], f, fps, blink_key="burgundy_welcome_blink")
            frame = fast_paste_bgra(frame, sprite, 45, y_base_s1 + bob_y)
            frame = fast_paste_bgra(frame, badge_bgra, 24, 20)
            lt_p = ease_out_cubic(clamp01(t_sec / 0.55))
            frame = fast_paste_bgra(frame, lt_s1, int(28 - (1.0 - lt_p) * 340), H - 118)
            stamp_ticker(frame, tick_off)
            if f == int(2.0 * fps):
                storyboard_frames["Scene 1: Anchor Studio & Timeline"] = frame.copy()

        # Scene 2 (3.5s .. 7.5s): Daily Ledger Article + Highlighter
        elif t_sec < 7.5:
            dt = t_sec - 3.5
            frame = studio_bg.copy()
            hl_prog = clamp01((dt - 0.4) / 2.4)
            q_pop = clamp01((dt - 2.2) / 0.6)
            ck = ("s2", round(hl_prog, 2), round(q_pop, 2))
            if ck != last_card_key:
                art = render_forbes_article_card(
                    750, 540, highlight_progress=hl_prog, quote_pop=q_pop,
                    font_dir=font_dir, **cfg.get("article_kwargs", {})
                )
                last_card_bgra, last_pad = shadow_baker.bake(art, radius=14)
                last_card_key = ck

            card_x = int(475 + (1.0 - ease_out_cubic(clamp01(dt / 0.45))) * 120)
            frame = fast_paste_bgra(frame, last_card_bgra, card_x - last_pad, 66 - last_pad)

            sprite = talk_sprite(sp_122, "burgundy_point_closed", ["burgundy_point_talk1"], f, fps)
            frame = fast_paste_bgra(frame, sprite, 18, y_base_s2 + bob_y)
            frame = fast_paste_bgra(frame, badge_bgra, 24, 20)
            lt_p = ease_out_cubic(clamp01(dt / 0.45))
            frame = fast_paste_bgra(frame, lt_s2, int(28 - (1.0 - lt_p) * 340), H - 118)
            stamp_ticker(frame, tick_off)
            if f == int(6.3 * fps):
                storyboard_frames["Scene 2: Daily Ledger & Highlighter"] = frame.copy()

        # Scene 3 (7.5s .. 11.5s): Relaxed Tea + Forum & X Feed Scroll
        elif t_sec < 11.5:
            dt = t_sec - 7.5
            frame = studio_bg.copy()
            if dt < 2.1:
                scroll_px = int(ease_in_out_cubic(dt / 2.1) * 185.0)
                hl_i = 0 if dt < 0.8 else (1 if dt < 1.5 else 2)
                card = render_forum_thread_card(
                    710, 545, scroll_y=scroll_px, highlight_idx=hl_i,
                    upvotes=14820 + int(dt * 190), font_dir=font_dir, **cfg.get("forum_kwargs", {})
                )
                lt_cur = lt_s3a
            else:
                dt_x = dt - 2.1
                scroll_px = int(ease_in_out_cubic(dt_x / 1.9) * 195.0)
                act_i = 0 if dt_x < 0.95 else 1
                card = render_x_feed_card(
                    710, 545, scroll_y=scroll_px, active_idx=act_i,
                    font_dir=font_dir, **cfg.get("x_kwargs", {})
                )
                lt_cur = lt_s3b

            last_card_bgra, last_pad = shadow_baker.bake(card, radius=16)
            frame = fast_paste_bgra(frame, last_card_bgra, 48 - last_pad, 66 - last_pad)

            sprite = talk_sprite(sp_120, "relaxed_tea", ["relaxed_tea_talk"], f, fps)
            frame = fast_paste_bgra(frame, sprite, 785, y_base_s3 + bob_y)
            frame = fast_paste_bgra(frame, badge_bgra, 24, 20)
            lt_p = ease_out_cubic(clamp01(dt / 0.40))
            frame = fast_paste_bgra(frame, lt_cur, int(28 - (1.0 - lt_p) * 340), H - 118)
            stamp_ticker(frame, tick_off)
            if f == int(8.8 * fps):
                storyboard_frames["Scene 3A: Relaxed Tea & Forum Scroll"] = frame.copy()
            if f == int(10.8 * fps):
                storyboard_frames["Scene 3B: X Live Feed Scroll"] = frame.copy()

        # Scene 4 (11.5s .. 16.0s): Detective Trench & Red-String Board
        else:
            dt = t_sec - 11.5
            u = dt / max(0.1, duration_s - 11.5)
            if u < 0.55:
                p_cam = ease_in_out_cubic(u / 0.55)
                cam_x = 460.0 + p_cam * 340.0
                cam_y = 260.0 + p_cam * 170.0
                cam_z = 1.15 - p_cam * 0.12
            else:
                p_out = ease_in_out_cubic((u - 0.55) / 0.45)
                cam_x = 800.0 * (1.0 - p_out) + 640.0 * p_out
                cam_y = 430.0 * (1.0 - p_out) + 360.0 * p_out
                cam_z = 1.03 * (1.0 - p_out) + 0.90 * p_out

            board = render_investigation_board(
                W, H, progress=clamp01(dt / 3.4),
                cam_x=cam_x, cam_y=cam_y, cam_zoom=cam_z,
                pulse_phase=t_sec * 1.4, font_dir=font_dir, **cfg.get("board_kwargs", {})
            )
            sprite = talk_sprite(sp_092, "detective_inspect", ["detective_inspect_talk"], f, fps)
            frame = fast_paste_bgra(board, sprite, 885, y_base_s4 + bob_y)
            lt_p = ease_out_cubic(clamp01(dt / 0.5))
            frame = fast_paste_bgra(frame, lt_s4, int(28 - (1.0 - lt_p) * 340), H - 118)
            stamp_ticker(frame, tick_off)
            if f == int(14.8 * fps):
                storyboard_frames["Scene 4: Detective & Red-String Board"] = frame.copy()

        vw.write(frame)

    vw.release()
    print(f"[video] Rendered {total_frames} raw frames in {time.time() - t0:.2f}s")

    # Encode with FFmpeg (fallback to raw mp4 if ffmpeg is unavailable)
    try:
        cmd = [
            "ffmpeg", "-y", "-i", raw_mp4,
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-pix_fmt", "yuv420p", out_mp4,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.path.exists(raw_mp4):
            os.remove(raw_mp4)
        print(f"[video] Successfully encoded H.264 broadcast video: {out_mp4} ({os.path.getsize(out_mp4) // 1024} KB)")
    except Exception as e:
        print(f"[video] Notice: FFmpeg encoding skipped ({e}). Keeping raw video: {raw_mp4}")
        if not os.path.exists(out_mp4):
            os.rename(raw_mp4, out_mp4)

    # 4-Tile Storyboard Verification Strip
    keys = list(storyboard_frames.keys())[:4]
    if len(keys) >= 4:
        tiles = []
        for k in keys:
            im = cv2.resize(storyboard_frames[k], (640, 360), interpolation=cv2.INTER_AREA)
            pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            dr = ImageDraw.Draw(pil)
            f_lbl = get_font("mono_bold", 14, font_dir=font_dir)
            dr.rectangle([10, 10, 10 + int(dr.textlength(k, font=f_lbl)) + 18, 36], fill=(14, 18, 26))
            dr.text((19, 15), k, font=f_lbl, fill=PALETTE["gold_bright"])
            tiles.append(cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR))
        sb = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4])])
        cv2.imwrite(storyboard_path, sb)
        print(f"[video] Saved 4-scene storyboard verification strip: {storyboard_path}")

    return out_mp4


# ==============================================================================
# SECTION 8: CLI ORCHESTRATOR ENTRY POINT
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Sir Barnaby Sterling — All-in-One Faceless Production Suite")
    parser.add_argument("--out-dir", default="./output", help="Output directory for sprites, thumbnails, and video")
    parser.add_argument("--font-dir", default="./fonts", help="Directory to cache downloaded Google Fonts")
    parser.add_argument("--skip-fonts", action="store_true", help="Skip Google Fonts download (use local fallbacks)")
    parser.add_argument("--turntable", action="store_true", help="Also render a 360° 3D turntable GIF")
    parser.add_argument("--fps", type=int, default=24, help="Video frames per second")
    parser.add_argument("--duration", type=int, default=16, help="Demo broadcast video duration in seconds")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    mascot_dir = os.path.join(args.out_dir, "mascot_sprites")

    print("\n========================================================")
    print(" SIR BARNABY STERLING — EDITORIAL BROADCAST SUITE")
    print("========================================================\n")

    print("[1/5] Checking / Downloading Google Fonts...")
    if not args.skip_fonts:
        download_google_fonts(args.font_dir)

    print("\n[2/5] Exporting 3D Mascot Pack (14 transparent BGRA sprites)...")
    pack = export_mascot_pack(out_dir=mascot_dir)
    render_mascot_contact_sheet(
        pack,
        out_path=os.path.join(args.out_dir, "assets_preview_mascot_pack.png"),
        font_dir=args.font_dir,
    )
    if args.turntable:
        export_turntable(out_gif=os.path.join(args.out_dir, "sir_barnaby_turntable.gif"))

    print("\n[3/5] Rendering Editorial Templates 2x2 Verification Sheet...")
    render_templates_preview_sheet(
        out_path=os.path.join(args.out_dir, "templates_preview_sheet.png"),
        font_dir=args.font_dir,
    )

    print("\n[4/5] Generating High-CTR 1280x720 YouTube Thumbnail...")
    build_youtube_thumbnail(
        out_path=os.path.join(args.out_dir, "youtube_thumbnail_demo.png"),
        font_dir=args.font_dir,
    )

    print("\n[5/5] Rendering 24fps Broadcast Video (Scenes 1-4) & Storyboard Strip...")
    build_demo_video(
        out_mp4=os.path.join(args.out_dir, "daily_news_demo.mp4"),
        storyboard_path=os.path.join(args.out_dir, "video_storyboard_preview.png"),
        mascot_dir=mascot_dir,
        font_dir=args.font_dir,
        fps=args.fps,
        duration_s=args.duration,
    )

    print(f"\nSUCCESS: Production run completed! All deliverables saved in: {os.path.abspath(args.out_dir)}\n")


if __name__ == "__main__":
    main()

