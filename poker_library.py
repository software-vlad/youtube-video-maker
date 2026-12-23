"""
POKER STUDIO 2040 — Ultra-Premium Python + OpenCV Poker Education & Broadcast UI/UX Suite
=======================================================================================
Dependencies: numpy, opencv-python, pillow
Optional: Internet on first run auto-downloads Google Fonts into ./fonts_cache/
"""

import os
import re
import math
import urllib.request
import numpy as np
import cv2
from PIL import Image, ImageFont, ImageDraw, ImageFilter


# ==============================================================================
# 1. FONT VAULT (Google Fonts Auto-Downloader + Offline Fallback)
# ==============================================================================
class FontVault:
    GOOGLE_FONTS = {
        "display": ("Space Grotesk", "wght@700"),
        "headline": ("Outfit", "wght@800"),
        "ui": ("Plus Jakarta Sans", "wght@600"),
        "mono": ("JetBrains Mono", "wght@700"),
        "luxury": ("Cinzel", "wght@700"),
        "impact": ("Bebas Neue", "wght@400"),
    }

    FALLBACK_SYSTEM = {
        "display": [
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ],
        "headline": [
            "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ],
        "ui": [
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ],
        "mono": [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        ],
        "luxury": [
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        ],
        "impact": [
            "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ],
    }

    def __init__(self, cache_dir="./fonts_cache", allow_download=True):
        self.cache_dir = cache_dir
        self.allow_download = allow_download
        self.paths = {}
        self.cache = {}
        os.makedirs(self.cache_dir, exist_ok=True)
        self._resolve_all()

    def _download_google_font(self, family, axis):
        dest = os.path.join(self.cache_dir, family.replace(" ", "_") + ".ttf")
        if os.path.exists(dest) and os.path.getsize(dest) > 5000:
            return dest
        try:
            url = f"https://fonts.googleapis.com/css2?family={family.replace(' ', '+')}:{axis}&display=swap"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/4.0"})
            with urllib.request.urlopen(req, timeout=4) as resp:
                css = resp.read().decode("utf-8", errors="ignore")
            ttf_urls = re.findall(r"url\((https://fonts\.gstatic\.com/[^)]+\.ttf)\)", css)
            if ttf_urls:
                req_ttf = urllib.request.Request(ttf_urls[-1], headers={"User-Agent": "Mozilla/4.0"})
                with urllib.request.urlopen(req_ttf, timeout=6) as r2:
                    data = r2.read()
                if len(data) > 5000:
                    with open(dest, "wb") as f:
                        f.write(data)
                    return dest
        except Exception:
            pass
        return None

    def _resolve_all(self):
        for role, (fam, axis) in self.GOOGLE_FONTS.items():
            local_check = os.path.join(self.cache_dir, fam.replace(" ", "_") + ".ttf")
            p = local_check if os.path.exists(local_check) else None
            if p is None and self.allow_download:
                p = self._download_google_font(fam, axis)
            if p is None:
                for cand in self.FALLBACK_SYSTEM.get(role, []):
                    if os.path.exists(cand):
                        p = cand
                        break
            self.paths[role] = p

    def get(self, role="display", size=32):
        key = (role, int(size))
        if key not in self.cache:
            path = self.paths.get(role) or self.paths.get("display")
            if path and os.path.exists(path):
                self.cache[key] = ImageFont.truetype(path, int(size))
            else:
                self.cache[key] = ImageFont.load_default()
        return self.cache[key]


# ==============================================================================
# 2. EASING, VECTOR MATH & ALPHA-AWARE OPTICAL COMPOSITOR
# ==============================================================================
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))

def ease_out_cubic(t):
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3

def ease_out_back(t, s=1.70158):
    t = clamp(t)
    return 1.0 + (s + 1.0) * (t - 1.0)**3 + s * (t - 1.0)**2

def ease_spring(t, damping=6.5, freq=14.0):
    t = clamp(t)
    if t <= 0: return 0.0
    if t >= 1: return 1.0
    return 1.0 - math.exp(-damping * t) * math.cos(freq * t)

def alpha_composite(dst_bgra, src_bgra, x=0, y=0, opacity=1.0):
    dh, dw = dst_bgra.shape[:2]
    sh, sw = src_bgra.shape[:2]
    x0, y0 = int(round(x)), int(round(y))
    x1, y1 = x0 + sw, y0 + sh
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(dw, x1), min(dh, y1)
    if cx0 >= cx1 or cy0 >= cy1:
        return dst_bgra
    sx0, sy0 = cx0 - x0, cy0 - y0
    sx1, sy1 = sx0 + (cx1 - cx0), sy0 + (cy1 - cy0)

    src_crop = src_bgra[sy0:sy1, sx0:sx1].astype(np.float32) / 255.0
    dst_crop = dst_bgra[cy0:cy1, cx0:cx1].astype(np.float32) / 255.0
    sa = src_crop[:, :, 3:4] * opacity
    da = dst_crop[:, :, 3:4]
    out_a = sa + da * (1.0 - sa)
    safe_a = np.maximum(out_a, 1e-6)
    out_rgb = (src_crop[:, :, :3] * sa + dst_crop[:, :, :3] * da * (1.0 - sa)) / safe_a
    out_rgb = np.where(out_a > 1e-6, out_rgb, 0.0)

    dst_bgra[cy0:cy1, cx0:cx1, :3] = np.clip(out_rgb * 255.0, 0, 255).astype(np.uint8)
    dst_bgra[cy0:cy1, cx0:cx1, 3:4] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)
    return dst_bgra

def add_glow_layer(dst_bgra, mask_f32, color_bgr, intensity=0.85, sigmas=(6, 18, 40)):
    h, w = dst_bgra.shape[:2]
    bloom = np.zeros((h, w), dtype=np.float32)
    for idx, s in enumerate(sigmas):
        weight = 1.0 / (1.4 ** idx)
        if s >= 14 and w >= 400 and h >= 400:
            sm = cv2.resize(mask_f32, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            sm = cv2.GaussianBlur(sm, (0, 0), sigmaX=s * 0.5, sigmaY=s * 0.5)
            bloom += cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR) * weight
        else:
            bloom += cv2.GaussianBlur(mask_f32, (0, 0), sigmaX=s, sigmaY=s) * weight
    bloom = np.clip(bloom / (len(sigmas) * 0.6) * intensity, 0.0, 0.98)
    col = np.array(color_bgr, dtype=np.float32).reshape(1, 1, 3) / 255.0
    dst_rgb = dst_bgra[:, :, :3].astype(np.float32) / 255.0
    dst_a = dst_bgra[:, :, 3:4].astype(np.float32) / 255.0
    added = col * bloom[:, :, None]
    out_rgb = 1.0 - (1.0 - dst_rgb) * (1.0 - added)
    out_a = np.maximum(dst_a, bloom[:, :, None] * 0.85)
    dst_bgra[:, :, :3] = np.clip(out_rgb * 255.0, 0, 255).astype(np.uint8)
    dst_bgra[:, :, 3:4] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)
    return dst_bgra

def make_squircle_mask(w, h, radius, ss=2):
    W, H, R = int(w * ss), int(h * ss), int(radius * ss)
    R = min(R, W // 2 - 1, H // 2 - 1)
    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.rectangle(mask, (R, 0), (W - R, H), 255, -1)
    cv2.rectangle(mask, (0, R), (W, H - R), 255, -1)
    if R > 0:
        yy, xx = np.mgrid[0:R, 0:R]
        dx = (R - xx - 0.5) / R
        dy = (R - yy - 0.5) / R
        corner = ((np.power(np.maximum(dx, 0), 3.0) + np.power(np.maximum(dy, 0), 3.0)) <= 1.0).astype(np.uint8) * 255
        mask[0:R, 0:R] = corner
        mask[0:R, W-R:W] = np.fliplr(corner)
        mask[H-R:H, 0:R] = np.flipud(corner)
        mask[H-R:H, W-R:W] = np.flipud(np.fliplr(corner))
    if ss > 1:
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)
    return mask

def draw_squircle_outline_mask(w, h, radius, thickness=2, ss=2):
    outer = make_squircle_mask(w, h, radius, ss=ss).astype(np.float32)
    t = max(1, int(thickness))
    inner_w, inner_h = max(4, w - 2*t), max(4, h - 2*t)
    inner_r = max(2, radius - t)
    inner_small = make_squircle_mask(inner_w, inner_h, inner_r, ss=ss).astype(np.float32)
    inner = np.zeros((h, w), dtype=np.float32)
    inner[t:t+inner_h, t:t+inner_w] = inner_small
    return np.clip((outer - inner) / 255.0, 0.0, 1.0)

def draw_glass_panel(canvas, x, y, w, h, radius=24, bg_tint=(18, 22, 34), bg_alpha=0.78,
                     blur_sigma=24, border_color=(255, 255, 255), border_alpha=0.34,
                     accent_glow_bgr=None, shadow_alpha=0.55, noise_amt=3.5):
    H, W = canvas.shape[:2]
    x, y, w, h = int(x), int(y), int(w), int(h)
    pad = 40
    bx0, by0, bx1, by1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    if bx1 <= bx0 or by1 <= by0:
        return canvas

    mask_local = make_squircle_mask(w, h, radius, ss=2)
    if shadow_alpha > 0:
        sh_canvas = np.zeros((by1 - by0, bx1 - bx0), dtype=np.float32)
        ox, oy = x - bx0, y - by0 + 10
        cy0, cy1 = max(0, oy), min(sh_canvas.shape[0], oy + h)
        cx0, cx1 = max(0, ox), min(sh_canvas.shape[1], ox + w)
        if cy1 > cy0 and cx1 > cx0:
            sh_canvas[cy0:cy1, cx0:cx1] = mask_local[cy0-oy:cy1-oy, cx0-ox:cx1-ox] / 255.0
            sh_blur = cv2.GaussianBlur(sh_canvas, (0, 0), sigmaX=18, sigmaY=18)
            sh_layer = np.zeros((by1 - by0, bx1 - bx0, 4), dtype=np.uint8)
            sh_layer[:, :, 3] = np.clip(sh_blur * shadow_alpha * 255, 0, 255).astype(np.uint8)
            alpha_composite(canvas, sh_layer, bx0, by0)

    x0c, y0c, x1c, y1c = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1c <= x0c or y1c <= y0c:
        return canvas

    crop_rgba = canvas[y0c:y1c, x0c:x1c].copy()
    crop_bg = crop_rgba[:, :, :3]
    crop_a = crop_rgba[:, :, 3:4].astype(np.float32) / 255.0
    if blur_sigma > 0:
        small = cv2.resize(crop_bg, (max(4, (x1c-x0c)//3), max(4, (y1c-y0c)//3)), interpolation=cv2.INTER_LINEAR)
        small = cv2.GaussianBlur(small, (0, 0), sigmaX=blur_sigma / 3.0)
        crop_bg = cv2.resize(small, (x1c-x0c, y1c-y0c), interpolation=cv2.INTER_LINEAR)

    gy = np.linspace(1.12, 0.88, y1c - y0c, dtype=np.float32)[:, None, None]
    tint_bgr = np.array(bg_tint[::-1], dtype=np.float32).reshape(1, 1, 3) * gy
    opaque_mix = crop_bg.astype(np.float32) * (1.0 - bg_alpha) + tint_bgr * bg_alpha
    glass_rgb = opaque_mix * crop_a + tint_bgr * (1.0 - crop_a)

    yy, xx = np.mgrid[0:(y1c-y0c), 0:(x1c-x0c)]
    sheen = np.clip(1.0 - ((xx / max(1, w)) * 0.7 + (yy / max(1, h)) * 0.9), 0.0, 1.0) ** 2.4
    glass_rgb += sheen[:, :, None] * 26.0
    if noise_amt > 0:
        rng = np.random.default_rng(42)
        glass_rgb += rng.normal(0.0, noise_amt, (y1c - y0c, x1c - x0c, 1)).astype(np.float32)

    m_full = mask_local.astype(np.float32) / 255.0
    rim = draw_squircle_outline_mask(w, h, radius, thickness=2, ss=2)
    mx0, my0 = x0c - x, y0c - y
    rim_crop = rim[my0:my0+(y1c-y0c), mx0:mx0+(x1c-x0c)]
    m_crop = m_full[my0:my0+(y1c-y0c), mx0:mx0+(x1c-x0c)]

    rim_grad = np.clip(1.15 - 0.85 * ((xx / max(1, w)) * 0.6 + (yy / max(1, h)) * 0.6), 0.15, 1.0)
    bcol = np.array(border_color[::-1], dtype=np.float32).reshape(1, 1, 3)
    glass_rgb = glass_rgb * (1.0 - rim_crop[:, :, None] * border_alpha * rim_grad[:, :, None]) + \
                bcol * (rim_crop[:, :, None] * border_alpha * rim_grad[:, :, None])

    eff_alpha = m_crop * (crop_a[:, :, 0] + (1.0 - crop_a[:, :, 0]) * bg_alpha)
    eff_alpha = np.maximum(eff_alpha, rim_crop * min(1.0, border_alpha + 0.45))

    panel_bgra = np.zeros((y1c - y0c, x1c - x0c, 4), dtype=np.uint8)
    panel_bgra[:, :, :3] = np.clip(glass_rgb, 0, 255).astype(np.uint8)
    panel_bgra[:, :, 3] = np.clip(eff_alpha * 255.0, 0, 255).astype(np.uint8)
    alpha_composite(canvas, panel_bgra, x0c, y0c)

    if accent_glow_bgr is not None:
        glow_mask = np.zeros((H, W), dtype=np.float32)
        glow_mask[y0c:y1c, x0c:x1c] = rim_crop
        add_glow_layer(canvas, glow_mask, accent_glow_bgr, intensity=0.55, sigmas=(4, 12))
    return canvas

def pil_draw_text(canvas_bgra, text, xy, font, color_rgba=(255, 255, 255, 255),
                  anchor="lt", shadow=True, shadow_offset=(0, 3), shadow_blur=4,
                  glow_rgba=None, glow_radius=10):
    if not text:
        return canvas_bgra
    dummy = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    try:
        l, t, r, b = dummy.textbbox((0, 0), text, font=font, anchor=anchor)
    except Exception:
        l, t, r, b = 0, 0, len(text) * 14, 24
    pad = max(6, int(glow_radius * 2 + 4 if glow_rgba else 0),
              int(shadow_blur * 2 + max(abs(shadow_offset[0]), abs(shadow_offset[1])) + 4 if shadow else 4))
    pw, ph = max(4, int(math.ceil(r - l) + pad * 2)), max(4, int(math.ceil(b - t) + pad * 2))
    ox, oy = int(round(xy[0] + l - pad)), int(round(xy[1] + t - pad))
    lx, ly = xy[0] - ox, xy[1] - oy

    patch = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    if glow_rgba is not None:
        gl = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        ImageDraw.Draw(gl).text((lx, ly), text, font=font, fill=glow_rgba, anchor=anchor)
        patch = Image.alpha_composite(patch, gl.filter(ImageFilter.GaussianBlur(glow_radius)))
    if shadow:
        sh = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        ImageDraw.Draw(sh).text((lx + shadow_offset[0], ly + shadow_offset[1]), text, font=font,
                                fill=(0, 0, 0, int(color_rgba[3] * 0.65)), anchor=anchor)
        if shadow_blur > 0:
            sh = sh.filter(ImageFilter.GaussianBlur(shadow_blur))
        patch = Image.alpha_composite(patch, sh)

    fg = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    ImageDraw.Draw(fg).text((lx, ly), text, font=font, fill=color_rgba, anchor=anchor)
    patch = Image.alpha_composite(patch, fg)
    alpha_composite(canvas_bgra, cv2.cvtColor(np.array(patch), cv2.COLOR_RGBA2BGRA), ox, oy)
    return canvas_bgra


# ==============================================================================
# 3. SUPERSAMPLED VECTOR SUIT PIPS & PROCEDURAL TEXTURE FORGE
# ==============================================================================
def _bezier_cubic(p0, p1, p2, p3, n=28):
    t = np.linspace(0, 1, n)[:, None]
    return ((1-t)**3)*p0 + 3*((1-t)**2)*t*p1 + 3*(1-t)*(t**2)*p2 + (t**3)*p3

def draw_suit_mask(size, suit, ss=4):
    S = max(16, int(size * ss))
    mask = np.zeros((S, S), dtype=np.uint8)
    s = float(S)
    if suit == 'd':
        top, right, bot, left = np.array([0.50*s, 0.06*s]), np.array([0.87*s, 0.50*s]), np.array([0.50*s, 0.94*s]), np.array([0.13*s, 0.50*s])
        poly = np.vstack([
            _bezier_cubic(top, [0.59*s, 0.27*s], [0.69*s, 0.38*s], right, 24),
            _bezier_cubic(right, [0.69*s, 0.62*s], [0.59*s, 0.73*s], bot, 24),
            _bezier_cubic(bot, [0.41*s, 0.73*s], [0.31*s, 0.62*s], left, 24),
            _bezier_cubic(left, [0.31*s, 0.38*s], [0.41*s, 0.27*s], top, 24),
        ]).astype(np.int32)
        cv2.fillPoly(mask, [poly], 255)
    elif suit == 'h':
        top_dip, bot_tip = np.array([0.50*s, 0.27*s]), np.array([0.50*s, 0.92*s])
        poly = np.vstack([
            _bezier_cubic(top_dip, [0.55*s, 0.09*s], [0.92*s, 0.07*s], np.array([0.92*s, 0.35*s]), 30),
            _bezier_cubic(np.array([0.92*s, 0.35*s]), [0.92*s, 0.58*s], [0.66*s, 0.75*s], bot_tip, 30),
            _bezier_cubic(bot_tip, [0.34*s, 0.75*s], [0.08*s, 0.58*s], np.array([0.08*s, 0.35*s]), 30),
            _bezier_cubic(np.array([0.08*s, 0.35*s]), [0.08*s, 0.07*s], [0.45*s, 0.09*s], top_dip, 30),
        ]).astype(np.int32)
        cv2.fillPoly(mask, [poly], 255)
    elif suit == 's':
        top_tip, c_mid = np.array([0.50*s, 0.06*s]), np.array([0.50*s, 0.66*s])
        poly = np.vstack([
            _bezier_cubic(top_tip, [0.68*s, 0.28*s], [0.91*s, 0.43*s], np.array([0.90*s, 0.62*s]), 30),
            _bezier_cubic(np.array([0.90*s, 0.62*s]), [0.89*s, 0.80*s], [0.64*s, 0.83*s], c_mid, 24),
            _bezier_cubic(c_mid, [0.36*s, 0.83*s], [0.11*s, 0.80*s], np.array([0.10*s, 0.62*s]), 24),
            _bezier_cubic(np.array([0.10*s, 0.62*s]), [0.09*s, 0.43*s], [0.32*s, 0.28*s], top_tip, 30),
        ]).astype(np.int32)
        cv2.fillPoly(mask, [poly], 255)
        stem_poly = np.vstack([
            _bezier_cubic(np.array([0.50*s, 0.58*s]), [0.53*s, 0.78*s], [0.58*s, 0.88*s], np.array([0.67*s, 0.94*s]), 16),
            np.array([[0.67*s, 0.94*s], [0.33*s, 0.94*s]]),
            _bezier_cubic(np.array([0.33*s, 0.94*s]), [0.42*s, 0.88*s], [0.47*s, 0.78*s], np.array([0.50*s, 0.58*s]), 16),
        ]).astype(np.int32)
        cv2.fillPoly(mask, [stem_poly], 255)
    elif suit == 'c':
        r_lobe = int(0.195 * s)
        cv2.circle(mask, (int(0.50*s), int(0.27*s)), r_lobe, 255, -1)
        cv2.circle(mask, (int(0.275*s), int(0.56*s)), r_lobe, 255, -1)
        cv2.circle(mask, (int(0.725*s), int(0.56*s)), r_lobe, 255, -1)
        cv2.circle(mask, (int(0.50*s), int(0.47*s)), int(0.16*s), 255, -1)
        stem_poly = np.vstack([
            _bezier_cubic(np.array([0.50*s, 0.42*s]), [0.52*s, 0.73*s], [0.58*s, 0.87*s], np.array([0.66*s, 0.94*s]), 16),
            np.array([[0.66*s, 0.94*s], [0.34*s, 0.94*s]]),
            _bezier_cubic(np.array([0.34*s, 0.94*s]), [0.42*s, 0.87*s], [0.48*s, 0.73*s], np.array([0.50*s, 0.42*s]), 16),
        ]).astype(np.int32)
        cv2.fillPoly(mask, [stem_poly], 255)
    if ss > 1:
        mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_AREA)
    return mask


class TextureForge:
    _bg_cache = {}

    @staticmethod
    def carbon_weave(w, h, scale=8, base_rgb=(18, 21, 30), contrast=10):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        u, v = (xx + yy) / scale, (xx - yy) / scale
        twill = 0.5 * np.sin(u * math.pi) + 0.5 * np.cos(v * math.pi)
        cell = ((xx // scale + yy // scale) % 2) * 2.0 - 1.0
        pattern = (twill * 0.65 + cell * 0.35) * contrast
        base = np.zeros((h, w, 3), dtype=np.float32)
        base[:, :, 0], base[:, :, 1], base[:, :, 2] = base_rgb[2] + pattern, base_rgb[1] + pattern, base_rgb[0] + pattern
        return np.clip(base, 0, 255).astype(np.uint8)

    @staticmethod
    def brushed_metal(w, h, base_rgb=(215, 185, 115), angle_deg=22, streak=18):
        rng = np.random.default_rng(7)
        big = max(w, h) * 2
        band = cv2.GaussianBlur(np.repeat(rng.normal(0.0, streak, (big, 1)).astype(np.float32), big, axis=1), (15, 1), 3.0)
        rot = cv2.warpAffine(band, cv2.getRotationMatrix2D((big/2, big/2), angle_deg, 1.0), (big, big))
        sy, sx = (big - h)//2, (big - w)//2
        crop = rot[sy:sy+h, sx:sx+w]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        sheen = 28.0 * np.sin((xx / max(1, w) * 1.4 + yy / max(1, h) * 0.8) * math.pi)
        img = np.zeros((h, w, 3), dtype=np.float32)
        img[:, :, 0], img[:, :, 1], img[:, :, 2] = base_rgb[2] + crop + sheen, base_rgb[1] + crop + sheen, base_rgb[0] + crop + sheen
        return np.clip(img, 0, 255).astype(np.uint8)

    @staticmethod
    def linen_cotton(w, h, base_rgb=(246, 241, 232)):
        rng = np.random.default_rng(11)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        weave = np.sin(xx * 1.9) * 2.4 + np.sin(yy * 1.9) * 2.4 + rng.normal(0.0, 2.2, (h, w)).astype(np.float32)
        img = np.zeros((h, w, 3), dtype=np.float32)
        img[:, :, 0], img[:, :, 1], img[:, :, 2] = base_rgb[2] + weave, base_rgb[1] + weave, base_rgb[0] + weave
        return np.clip(img, 0, 255).astype(np.uint8)

    @staticmethod
    def poker_table_bg(w, h, theme="OBSIDIAN_EMERALD"):
        key = (w, h, theme)
        if key in TextureForge._bg_cache:
            return TextureForge._bg_cache[key].copy()
        themes = {
            "OBSIDIAN_EMERALD": {"felt": (11, 46, 38), "accent": (0, 235, 175), "rail": (22, 24, 30), "bg": (6, 9, 15)},
            "MIDNIGHT_SAPPHIRE": {"felt": (14, 28, 58), "accent": (56, 189, 248), "rail": (18, 21, 31), "bg": (5, 8, 16)},
            "TRITON_GOLD": {"felt": (20, 20, 26), "accent": (245, 196, 81), "rail": (34, 27, 20), "bg": (8, 8, 12)},
            "CRIMSON_VELVET": {"felt": (54, 14, 24), "accent": (251, 113, 133), "rail": (24, 16, 20), "bg": (9, 6, 10)},
        }
        t = themes.get(theme, themes["OBSIDIAN_EMERALD"])
        canvas = np.zeros((h, w, 4), dtype=np.uint8)
        canvas[:, :, 3] = 255
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx, ny = (xx - w * 0.5) / (w * 0.5), (yy - h * 0.45) / (h * 0.5)
        r2 = np.sqrt(nx*nx + ny*ny)
        bg = np.zeros((h, w, 3), dtype=np.float32)
        bg_base, bg_mid = np.array(t["bg"][::-1], dtype=np.float32), np.array(t["felt"][::-1], dtype=np.float32) * 0.38
        glow_f = np.exp(-r2 * r2 * 1.4)[:, :, None]
        bg[:] = bg_base * (1.0 - glow_f) + bg_mid * glow_f + np.random.default_rng(101).normal(0.0, 1.5, (h, w, 1)).astype(np.float32)

        cx, cy, rx, ry = int(w * 0.5), int(h * 0.54), int(w * 0.44), int(h * 0.36)
        felt_tex = TextureForge.carbon_weave(w, h, scale=5, base_rgb=t["felt"], contrast=4).astype(np.float32)
        spot = np.exp(-((xx - cx)/(rx*0.85))**2 - ((yy - cy*0.92)/(ry*0.9))**2)[:, :, None]
        felt_lit = felt_tex * (0.55 + 0.65 * spot)

        dist_outer = ((xx - cx) / rx)**2 + ((yy - cy) / ry)**2
        dist_inner = ((xx - cx) / (rx * 0.90))**2 + ((yy - cy) / (ry * 0.87))**2
        dist_track = ((xx - cx) / (rx * 0.84))**2 + ((yy - cy) / (ry * 0.80))**2
        outer_mask = np.clip((1.02 - dist_outer) * 28.0, 0.0, 1.0)
        inner_mask = np.clip((1.02 - dist_inner) * 28.0, 0.0, 1.0)
        rail_mask = np.clip(outer_mask - inner_mask, 0.0, 1.0)

        rail_col = np.array(t["rail"][::-1], dtype=np.float32)
        rail_grad = (0.75 + 0.45 * np.exp(-((yy - (cy - ry*0.6))/(ry*0.9))**2))[:, :, None]
        comp = bg * (1.0 - outer_mask[:, :, None]) + (rail_col * rail_grad) * rail_mask[:, :, None] + felt_lit * inner_mask[:, :, None]
        canvas[:, :, :3] = np.clip(comp, 0, 255).astype(np.uint8)

        led_ring = np.exp(-((dist_inner - 1.0) * 55.0)**2)
        track_line = np.exp(-((dist_track - 1.0) * 90.0)**2) * 0.28
        accent_bgr = t["accent"][::-1]
        add_glow_layer(canvas, (led_ring * 0.75 + track_line).astype(np.float32), accent_bgr, intensity=0.95, sigmas=(3, 12, 30))

        rng_p = np.random.default_rng(777)
        for _ in range(45):
            px, py, pr = int(rng_p.integers(0, w)), int(rng_p.integers(0, h)), int(rng_p.integers(1, 4))
            alpha_p = float(rng_p.uniform(0.06, 0.24))
            overlay = canvas.copy()
            cv2.circle(overlay, (px, py), pr, (*accent_bgr, 255), -1, cv2.LINE_AA)
            cv2.addWeighted(overlay, alpha_p, canvas, 1 - alpha_p, 0, canvas)
        TextureForge._bg_cache[key] = canvas.copy()
        return canvas


# ==============================================================================
# 4. CARD FORGE & CHIP FORGE
# ==============================================================================
class CardForge:
    SUITS_4C = {
        's': {"rgb": (226, 232, 240), "dark_rgb": (20, 24, 34),   "glow": (148, 163, 184)},
        'h': {"rgb": (251, 55, 92),   "dark_rgb": (215, 25, 65),  "glow": (255, 50, 95)},
        'd': {"rgb": (45, 165, 255),  "dark_rgb": (22, 108, 224), "glow": (56, 189, 248)},
        'c': {"rgb": (34, 218, 138),  "dark_rgb": (16, 158, 92),  "glow": (34, 225, 140)},
    }
    SUITS_2C = {
        's': SUITS_4C['s'], 'c': SUITS_4C['s'], 'h': SUITS_4C['h'], 'd': SUITS_4C['h'],
    }
    STYLES = ["OBSIDIAN_FOIL", "CYBER_PRISM", "IMPERIAL_IVORY", "NEON_MINIMAL", "SOLAR_GOLD"]

    @staticmethod
    def parse_card(code):
        code = code.strip()
        rank = code[:-1].upper()
        return ('10' if rank == 'T' else rank), code[-1].lower()

    @staticmethod
    def render_card(code, w=200, h=280, style="OBSIDIAN_FOIL", four_color=True,
                    fonts=None, glint_pos=None, highlight_glow=False, dim=False):
        rank, suit = CardForge.parse_card(code)
        palette = (CardForge.SUITS_4C if four_color else CardForge.SUITS_2C)[suit]
        radius = int(min(w, h) * 0.115)
        mask = make_squircle_mask(w, h, radius, ss=2)
        card = np.zeros((h, w, 4), dtype=np.uint8)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        if style == "OBSIDIAN_FOIL":
            tex = TextureForge.carbon_weave(w, h, scale=max(5, w//28), base_rgb=(17, 20, 29), contrast=7)
            spot = np.exp(-((xx - w*0.35)/(w*0.75))**2 - ((yy - h*0.28)/(h*0.75))**2)
            card[:, :, :3] = np.clip(tex.astype(np.float32) * (0.86 + 0.32 * spot[:, :, None]), 0, 255).astype(np.uint8)
            pip_rgb, rank_rgb, border_rgb, inner_a = palette["rgb"], (248, 250, 252), (235, 194, 98), 0.34
        elif style == "CYBER_PRISM":
            nx, ny = xx / max(1, w), yy / max(1, h)
            card[:, :, 0] = np.clip(40 + 44 * np.cos((nx + ny * 0.8) * 2.5)**2, 0, 255)
            card[:, :, 1] = np.clip(22 + 22 * np.sin((nx * 1.4 - ny) * 3.5 + 1.8)**2, 0, 255)
            card[:, :, 2] = np.clip(16 + 24 * np.sin((nx + ny) * 3.1 + 0.4)**2, 0, 255)
            pip_rgb, rank_rgb, border_rgb, inner_a = palette["rgb"], (240, 253, 255), (86, 224, 255), 0.40
        elif style == "IMPERIAL_IVORY":
            tex = TextureForge.linen_cotton(w, h, base_rgb=(247, 242, 232))
            edge = ((xx - w*0.5)/(w*0.65))**2 + ((yy - h*0.5)/(h*0.65))**2
            card[:, :, :3] = np.clip(tex.astype(np.float32) - edge[:, :, None] * 14.0, 0, 255).astype(np.uint8)
            pip_rgb, rank_rgb, border_rgb, inner_a = palette["dark_rgb"], palette["dark_rgb"], (185, 154, 94), 0.45
        elif style == "NEON_MINIMAL":
            card[:, :, :3] = np.array([15, 13, 18], dtype=np.uint8)
            pip_rgb, rank_rgb, border_rgb, inner_a = palette["rgb"], palette["rgb"], palette["rgb"], 0.0
        elif style == "SOLAR_GOLD":
            card[:, :, :3] = TextureForge.brushed_metal(w, h, base_rgb=(220, 182, 96), angle_deg=26, streak=13)
            pip_rgb = (18, 16, 22) if suit in ('s', 'c') else (165, 18, 45)
            if four_color and suit == 'd': pip_rgb = (16, 65, 165)
            elif four_color and suit == 'c': pip_rgb = (12, 108, 62)
            rank_rgb, border_rgb, inner_a = (18, 16, 22), (255, 242, 195), 0.48
        card[:, :, 3] = mask

        m_f = mask.astype(np.float32) / 255.0
        if glint_pos is not None:
            coord = (xx / max(1, w)) * 0.65 + (yy / max(1, h)) * 0.55
            band = np.exp(-((coord - glint_pos) / 0.085) ** 2) + 0.45 * np.exp(-((coord - (glint_pos - 0.16)) / 0.045) ** 2)
            gb, gg, gr = (band*105, band*85, band*125) if style == "CYBER_PRISM" else ((band*25, band*35, band*45) if style == "IMPERIAL_IVORY" else (band*65, band*105, band*130))
            card[:, :, 0] = np.clip(card[:, :, 0].astype(np.float32) + gb * m_f, 0, 255).astype(np.uint8)
            card[:, :, 1] = np.clip(card[:, :, 1].astype(np.float32) + gg * m_f, 0, 255).astype(np.uint8)
            card[:, :, 2] = np.clip(card[:, :, 2].astype(np.float32) + gr * m_f, 0, 255).astype(np.uint8)

        rim = draw_squircle_outline_mask(w, h, radius, thickness=max(2, w // 90), ss=2)
        b_bgr = np.array(border_rgb[::-1], dtype=np.float32).reshape(1, 1, 3)
        rim_light = np.clip(1.22 - 0.65 * (xx/w + yy/h)*0.5, 0.45, 1.18)[:, :, None]
        card[:, :, :3] = np.clip(card[:, :, :3].astype(np.float32) * (1.0 - rim[:, :, None]*0.90) + b_bgr * rim[:, :, None]*0.90 * rim_light, 0, 255).astype(np.uint8)

        if inner_a > 0:
            pad_in = max(6, int(w * 0.062))
            in_ring = draw_squircle_outline_mask(w - 2*pad_in, h - 2*pad_in, max(4, radius - pad_in//2), thickness=1, ss=2)
            roi = card[pad_in:h-pad_in, pad_in:w-pad_in, :3].astype(np.float32)
            card[pad_in:h-pad_in, pad_in:w-pad_in, :3] = np.clip(roi * (1.0 - in_ring[:, :, None]*inner_a) + b_bgr * (in_ring[:, :, None]*inner_a), 0, 255).astype(np.uint8)

        is_10 = (rank == '10')
        rank_font_size = int(h * (0.215 if style == "NEON_MINIMAL" else 0.175) * (0.78 if is_10 else 1.0))
        font_role = "luxury" if style == "IMPERIAL_IVORY" else ("headline" if style == "NEON_MINIMAL" else "display")
        font = fonts.get(font_role, rank_font_size) if fonts else ImageFont.load_default()
        cx_pad, cy_pad = int(w * (0.205 if is_10 else 0.178)), int(h * 0.142)
        pil_draw_text(card, rank, (cx_pad, cy_pad), font, color_rgba=(*rank_rgb, 255), anchor="mm",
                      shadow=(style != "IMPERIAL_IVORY"), shadow_offset=(0, 2), shadow_blur=2)

        mini_sz = max(12, int(w * 0.165))
        mini_mask = draw_suit_mask(mini_sz, suit, ss=4)
        mini_layer = np.zeros((mini_sz, mini_sz, 4), dtype=np.uint8)
        mini_layer[:, :, 0], mini_layer[:, :, 1], mini_layer[:, :, 2], mini_layer[:, :, 3] = pip_rgb[2], pip_rgb[1], pip_rgb[0], mini_mask
        alpha_composite(card, mini_layer, cx_pad - mini_sz // 2, cy_pad + int(h * 0.105))

        big_sz = max(24, int(w * (0.55 if style == "NEON_MINIMAL" else 0.47)))
        big_mask = draw_suit_mask(big_sz, suit, ss=4)
        big_layer = np.zeros((big_sz, big_sz, 4), dtype=np.uint8)
        py, px = np.mgrid[0:big_sz, 0:big_sz].astype(np.float32)
        pip_shade = 1.15 - 0.32 * ((px / big_sz) * 0.45 + (py / big_sz) * 0.75)
        big_layer[:, :, 0] = np.clip(pip_rgb[2] * pip_shade, 0, 255).astype(np.uint8)
        big_layer[:, :, 1] = np.clip(pip_rgb[1] * pip_shade, 0, 255).astype(np.uint8)
        big_layer[:, :, 2] = np.clip(pip_rgb[0] * pip_shade, 0, 255).astype(np.uint8)
        big_layer[:, :, 3] = big_mask

        cx_big, cy_big = w // 2 - big_sz // 2, int(h * (0.58 if style == "NEON_MINIMAL" else 0.55)) - big_sz // 2
        if style in ("CYBER_PRISM", "NEON_MINIMAL", "OBSIDIAN_FOIL"):
            gm = np.zeros((h, w), dtype=np.float32)
            gm[cy_big:cy_big+big_sz, cx_big:cx_big+big_sz] = big_mask.astype(np.float32) / 255.0
            add_glow_layer(card, gm, palette["glow"][::-1], intensity=(0.65 if style == "NEON_MINIMAL" else 0.35), sigmas=(6, 16))
        alpha_composite(card, big_layer, cx_big, cy_big)

        if style in ("IMPERIAL_IVORY", "OBSIDIAN_FOIL", "SOLAR_GOLD") and w >= 85:
            br_patch = np.zeros((int(h*0.32), int(w*0.36), 4), dtype=np.uint8)
            pil_draw_text(br_patch, rank, (cx_pad, int(h*0.115)), font, color_rgba=(*rank_rgb, 215), anchor="mm", shadow=False)
            alpha_composite(br_patch, mini_layer, cx_pad - mini_sz//2, int(h*0.215))
            br_rot = cv2.rotate(br_patch, cv2.ROTATE_180)
            alpha_composite(card, br_rot, w - br_rot.shape[1], h - br_rot.shape[0])

        if highlight_glow:
            add_glow_layer(card, rim, border_rgb[::-1], intensity=0.95, sigmas=(4, 12))
        if dim:
            card[:, :, :3] = (card[:, :, :3].astype(np.float32) * 0.40).astype(np.uint8)
        card[:, :, 3] = np.minimum(card[:, :, 3], mask)
        return card

    @staticmethod
    def render_card_back(w=200, h=280, theme_color=(245, 196, 81)):
        radius = int(min(w, h) * 0.115)
        mask = make_squircle_mask(w, h, radius, ss=2)
        back = np.zeros((h, w, 4), dtype=np.uint8)
        back[:, :, :3] = TextureForge.carbon_weave(w, h, scale=max(4, w//32), base_rgb=(14, 18, 28), contrast=6)
        back[:, :, 3] = mask
        pad = max(10, int(w * 0.075))
        b_bgr = theme_color[::-1]
        step = max(11, w // 11)
        lattice = np.zeros((h, w, 4), dtype=np.uint8)
        for y0 in range(-h, h*2, step):
            cv2.line(lattice, (pad, y0), (w - pad, y0 + (w - 2*pad)), (*b_bgr, 115), 1, cv2.LINE_AA)
            cv2.line(lattice, (w - pad, y0), (pad, y0 + (w - 2*pad)), (*b_bgr, 115), 1, cv2.LINE_AA)
        in_m = make_squircle_mask(w - 2*pad, h - 2*pad, max(4, radius - pad//2), ss=2)
        full_in = np.zeros((h, w), dtype=np.uint8)
        full_in[pad:h-pad, pad:w-pad] = in_m
        lattice[:, :, 3] = np.minimum(lattice[:, :, 3], full_in)
        alpha_composite(back, lattice, 0, 0)

        in_ring = draw_squircle_outline_mask(w - 2*pad, h - 2*pad, max(4, radius - pad//2), thickness=1, ss=2)
        roi = back[pad:h-pad, pad:w-pad, :3].astype(np.float32)
        back[pad:h-pad, pad:w-pad, :3] = np.clip(roi * (1 - in_ring[:, :, None]*0.65) + np.array(b_bgr) * (in_ring[:, :, None]*0.65), 0, 255).astype(np.uint8)

        cx, cy, r_med = w // 2, h // 2, int(w * 0.22)
        cv2.circle(back, (cx, cy), r_med, (15, 19, 29, 250), -1, cv2.LINE_AA)
        cv2.circle(back, (cx, cy), r_med, (*b_bgr, 235), 2, cv2.LINE_AA)
        cv2.circle(back, (cx, cy), int(r_med * 0.78), (*b_bgr, 130), 1, cv2.LINE_AA)
        crest = draw_suit_mask(int(r_med * 1.05), 's', ss=4)
        cl = np.zeros((crest.shape[0], crest.shape[1], 4), dtype=np.uint8)
        cl[:, :, :3], cl[:, :, 3] = b_bgr, crest
        alpha_composite(back, cl, cx - crest.shape[1]//2, cy - crest.shape[0]//2)

        rim = draw_squircle_outline_mask(w, h, radius, thickness=max(2, w // 90), ss=2)[:, :, None]
        back[:, :, :3] = np.clip(back[:, :, :3]*(1-rim*0.92) + np.array(b_bgr)*rim*0.92, 0, 255).astype(np.uint8)
        back[:, :, 3] = mask
        return back

    @staticmethod
    def warp_card_3d(front_bgra, back_bgra, yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, fov_scale=2.6):
        h, w = front_bgra.shape[:2]
        yaw = ((yaw_deg + 180) % 360) - 180
        src = back_bgra if abs(yaw) > 90 else front_bgra
        if abs(yaw) > 90:
            yaw = yaw - 180 if yaw > 0 else yaw + 180
            src = cv2.flip(src, 1)
        ax, ay, az = math.radians(pitch_deg), math.radians(yaw), math.radians(roll_deg)
        Rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
        Ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
        Rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
        R = Rz @ Ry @ Rx
        f = max(w, h) * fov_scale
        pts3d = np.array([[-w/2, -h/2, 0], [w/2, -h/2, 0], [w/2, h/2, 0], [-w/2, h/2, 0]], dtype=np.float32)
        rot3d = (R @ pts3d.T).T
        z = rot3d[:, 2] + f
        proj = np.column_stack([(rot3d[:, 0]*f)/z, (rot3d[:, 1]*f)/z]).astype(np.float32)
        pad = int(max(w, h) * 0.45)
        ow, oh = w + pad*2, h + pad*2
        M = cv2.getPerspectiveTransform(np.array([[0,0],[w,0],[w,h],[0,h]], dtype=np.float32), proj + np.array([ow/2, oh/2], dtype=np.float32))
        return cv2.warpPerspective(src, M, (ow, oh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0,0))


class ChipForge:
    DENOMS = {
        "100": {"base": (26, 30, 42), "stripe": (245, 196, 81), "text": (255, 235, 175)},
        "500": {"base": (108, 42, 168), "stripe": (233, 213, 255), "text": (250, 245, 255)},
        "1K":  {"base": (212, 148, 22), "stripe": (24, 24, 32), "text": (255, 250, 235)},
        "5K":  {"base": (196, 32, 62), "stripe": (248, 250, 252), "text": (255, 240, 244)},
        "25K": {"base": (16, 152, 98), "stripe": (245, 196, 81), "text": (236, 253, 245)},
        "BB":  {"base": (20, 118, 210), "stripe": (186, 230, 253), "text": (240, 249, 255)},
    }

    @staticmethod
    def render_chip_disc(diam=56, denom="5K", perspective_y=0.62, fonts=None):
        w, h_disc, thick = diam + 8, int(diam * perspective_y), max(6, int(diam * 0.17))
        h = h_disc + thick + 10
        cx, cy, rx, ry = w // 2, h_disc // 2 + 4, diam // 2, h_disc // 2
        d = ChipForge.DENOMS.get(denom, ChipForge.DENOMS["5K"])
        base_bgr, stripe_bgr = d["base"][::-1], d["stripe"][::-1]
        chip = np.zeros((h, w, 4), dtype=np.uint8)
        for dy in range(thick, 0, -1):
            shade = 0.45 + 0.35 * (1.0 - dy / thick)
            col = tuple(int(c * shade) for c in base_bgr) + (255,)
            cv2.ellipse(chip, (cx, cy + dy), (rx, ry), 0, 0, 360, col, -1, cv2.LINE_AA)
            for ang in [25, 90, 155]:
                px, py = int(cx + rx * math.cos(math.radians(ang))), int(cy + dy + ry * math.sin(math.radians(ang)))
                scol = tuple(int(c * (shade + 0.15)) for c in stripe_bgr) + (255,)
                cv2.circle(chip, (px, py), max(2, diam//14), scol, -1, cv2.LINE_AA)
        cv2.ellipse(chip, (cx, cy), (rx, ry), 0, 0, 360, (*base_bgr, 255), -1, cv2.LINE_AA)
        for k in range(6):
            cv2.ellipse(chip, (cx, cy), (rx, ry), 0, k*60 - 11, k*60 + 11, (*stripe_bgr, 245), -1, cv2.LINE_AA)
        cv2.ellipse(chip, (cx, cy), (int(rx*0.72), int(ry*0.72)), 0, 0, 360, (*base_bgr, 255), -1, cv2.LINE_AA)
        cv2.ellipse(chip, (cx, cy), (int(rx*0.68), int(ry*0.68)), 0, 0, 360, (*stripe_bgr, 190), 1, cv2.LINE_AA)
        cv2.ellipse(chip, (cx, cy), (int(rx*0.54), int(ry*0.54)), 0, 0, 360, (16, 20, 28, 245), -1, cv2.LINE_AA)
        cv2.ellipse(chip, (cx, cy), (rx, ry), 0, 195, 345, (255, 255, 255, 90), 1, cv2.LINE_AA)
        if fonts and denom:
            pil_draw_text(chip, denom, (cx, cy), fonts.get("mono", max(8, int(diam*0.21))),
                          color_rgba=(*d["text"], 255), anchor="mm", shadow=False)
        return chip

    @staticmethod
    def draw_chip_stack(canvas, x, y, count=7, denom="5K", diam=54, fonts=None, jitter_seed=3):
        rng = np.random.default_rng(jitter_seed)
        disc = ChipForge.render_chip_disc(diam=diam, denom=denom, fonts=fonts)
        step_y = max(5, int(diam * 0.135))
        sh = np.zeros((diam, diam + 20, 4), dtype=np.uint8)
        cv2.ellipse(sh, (sh.shape[1]//2, sh.shape[0]//2), (diam//2 + 2, int(diam*0.33)), 0, 0, 360, (0, 0, 0, 175), -1)
        sh[:, :, 3] = cv2.GaussianBlur(sh[:, :, 3], (0, 0), sigmaX=7)
        alpha_composite(canvas, sh, x - sh.shape[1]//2, y - sh.shape[0]//2 + 6)
        for i in range(count):
            jx = int(rng.integers(-2, 3)) if i > 0 else 0
            alpha_composite(canvas, disc, x - disc.shape[1]//2 + jx, y - disc.shape[0]//2 - i * step_y)
        return canvas


# ==============================================================================
# 5. POKER UI/UX 2040 SUITE (12+ MODULAR EDUCATIONAL & BROADCAST WIDGETS)
# ==============================================================================
class PokerUI2040:
    @staticmethod
    def draw_pill_badge(canvas, x, y, text, bg_rgb=(20, 26, 40), border_rgb=(56, 189, 248),
                        text_rgb=(248, 250, 252), font=None, pad_x=16, pad_y=7, glow=True, anchor="lt"):
        tmp = Image.new("RGBA", (10, 10))
        bbox = ImageDraw.Draw(tmp).textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pw, ph = int(tw + pad_x * 2), int(th + pad_y * 2 + 4)
        rad = ph // 2
        if anchor == "mm": x, y = int(x - pw // 2), int(y - ph // 2)
        elif anchor == "lm": y = int(y - ph // 2)
        elif anchor == "rm": x, y = int(x - pw), int(y - ph // 2)
        elif anchor == "rt": x = int(x - pw)

        pill = np.zeros((ph, pw, 4), dtype=np.uint8)
        mask = make_squircle_mask(pw, ph, rad, ss=2)
        rim = draw_squircle_outline_mask(pw, ph, rad, thickness=2, ss=2)
        pill[:, :, 0], pill[:, :, 1], pill[:, :, 2] = bg_rgb[2], bg_rgb[1], bg_rgb[0]
        pill[:, :, 3] = (mask.astype(np.float32) * 0.90).astype(np.uint8)
        b_bgr = np.array(border_rgb[::-1], dtype=np.float32).reshape(1, 1, 3)
        pill[:, :, :3] = np.clip(pill[:, :, :3]*(1-rim[:,:,None]*0.9) + b_bgr*rim[:,:,None]*0.9, 0, 255).astype(np.uint8)
        pill[:, :, 3] = np.maximum(pill[:, :, 3], (rim * 240).astype(np.uint8))
        pil_draw_text(pill, text, (pw // 2, ph // 2), font, color_rgba=(*text_rgb, 255), anchor="mm", shadow=False)
        if glow:
            gm = np.zeros(canvas.shape[:2], dtype=np.float32)
            cy0, cy1, cx0, cx1 = max(0, y), min(canvas.shape[0], y + ph), max(0, x), min(canvas.shape[1], x + pw)
            if cy1 > cy0 and cx1 > cx0:
                gm[cy0:cy1, cx0:cx1] = rim[cy0-y:cy1-y, cx0-x:cx1-x]
                add_glow_layer(canvas, gm, border_rgb[::-1], intensity=0.55, sigmas=(4, 10))
        alpha_composite(canvas, pill, x, y)
        return pw, ph

    @staticmethod
    def draw_hero_villain_pod(canvas, x, y, name="HERO", pos="BTN", stack_bb="104.5 BB",
                              cards=("As", "Kd"), equity=68.4, action_text="3-BET 9.5 BB",
                              action_color=(245, 196, 81), card_style="OBSIDIAN_FOIL",
                              is_hero=True, stats=None, fonts=None, anim_t=1.0):
        t = ease_out_back(anim_t)
        pod_w, pod_h = 356, (136 if stats is None else 178)
        accent = (0, 235, 175) if is_hero else (251, 55, 92)
        cw, ch = 92, 128
        back = CardForge.render_card_back(cw, ch, theme_color=accent)
        for code, ang, dx, dy in [(cards[0], -9*t, 14, -56*t), (cards[1], 7*t, 84, -48*t)]:
            c_img = CardForge.render_card(code, cw, ch, style=card_style, four_color=True,
                                          fonts=fonts, glint_pos=0.42 if is_hero else None, highlight_glow=is_hero)
            rot = CardForge.warp_card_3d(c_img, back, yaw_deg=(1.0 - ease_out_cubic(anim_t))*180.0, pitch_deg=4, roll_deg=ang)
            cx_pos, cy_pos = int(x + dx + cw//2 - rot.shape[1]//2), int(y + dy + ch//2 - rot.shape[0]//2)
            sh = np.zeros_like(rot)
            sh[:, :, 3] = cv2.GaussianBlur((rot[:, :, 3]*0.55).astype(np.uint8), (0, 0), sigmaX=8)
            alpha_composite(canvas, sh, cx_pos + 3, cy_pos + 8)
            alpha_composite(canvas, rot, cx_pos, cy_pos)

        draw_glass_panel(canvas, x, y, pod_w, pod_h, radius=20, bg_tint=(14, 18, 28),
                         bg_alpha=0.82, border_color=accent, border_alpha=0.48, accent_glow_bgr=accent[::-1])
        if action_text:
            PokerUI2040.draw_pill_badge(canvas, x + pod_w - 10, y - 16, action_text, bg_rgb=(20, 22, 28),
                                        border_rgb=action_color, text_rgb=action_color, font=fonts.get("mono", 13),
                                        pad_x=13, pad_y=5, glow=True, anchor="rt")
        PokerUI2040.draw_pill_badge(canvas, x + 206, y + 20, pos, bg_rgb=(26, 34, 52), border_rgb=accent,
                                    text_rgb=accent, font=fonts.get("mono", 13), pad_x=10, pad_y=4, glow=False)
        pil_draw_text(canvas, name, (x + 206, y + 54), fonts.get("headline", 21), color_rgba=(248, 250, 252, 255), anchor="lt")
        pil_draw_text(canvas, stack_bb, (x + 206, y + 83), fonts.get("mono", 14), color_rgba=(165, 185, 205, 230), anchor="lt")

        eq_color = (34, 225, 140) if equity >= 50 else (251, 90, 110)
        pil_draw_text(canvas, f"{equity:.1f}%", (x + 22, y + 86), fonts.get("headline", 28),
                      color_rgba=(*eq_color, 255), anchor="lt", glow_rgba=(*eq_color, 90), glow_radius=8)
        pil_draw_text(canvas, "EQUITY", (x + 24, y + 114), fonts.get("mono", 11), color_rgba=(140, 160, 185, 200), anchor="lt")
        if stats is not None:
            cv2.line(canvas, (x + 18, y + 135), (x + pod_w - 18, y + 135), (255, 255, 255, 38), 1)
            for i, (k, v) in enumerate([("VPIP", stats.get("vpip","26%")), ("PFR", stats.get("pfr","21%")),
                                        ("3BET", stats.get("3bet","9.4%")), ("TYPE", stats.get("tag","LAG"))]):
                sx = x + 22 + i * 82
                pil_draw_text(canvas, k, (sx, y + 143), fonts.get("mono", 10), color_rgba=(135, 155, 175, 200), anchor="lt", shadow=False)
                pil_draw_text(canvas, v, (sx, y + 157), fonts.get("mono", 13),
                              color_rgba=(*((245,196,81) if k=="TYPE" else (235,242,252)), 255), anchor="lt", shadow=False)

    @staticmethod
    def draw_broadcast_board(canvas, cx, y, board_cards=("Ks", "9h", "4d", "2c", "As"),
                             street="RIVER", pot_bb="44.5 BB", spr="1.85", pot_odds="29.4%",
                             mdf="65.2%", card_style="OBSIDIAN_FOIL", highlight_idx=(0, 4),
                             fonts=None, anim_t=1.0):
        w, h = 730, 232
        x = int(cx - w // 2)
        draw_glass_panel(canvas, x, y, w, h, radius=24, bg_tint=(13, 18, 30),
                         bg_alpha=0.78, border_color=(245, 196, 81), border_alpha=0.38)
        streets = ["PREFLOP", "FLOP", "TURN", "RIVER"]
        tx0 = cx - 240
        cv2.line(canvas, (tx0 + 18, y + 23), (tx0 + 420, y + 23), (70, 85, 110, 140), 2, cv2.LINE_AA)
        for i, st in enumerate(streets):
            sx = tx0 + i * 136
            active, passed = (st == street), (streets.index(street) >= i)
            col = (245, 196, 81) if active else ((0, 235, 175) if passed else (95, 110, 130))
            cv2.circle(canvas, (sx, y + 23), 6 if active else 4, (*col[::-1], 255), -1, cv2.LINE_AA)
            pil_draw_text(canvas, st, (sx + 13, y + 23), fonts.get("mono", 12), color_rgba=(*col, 255 if passed else 140), anchor="lm", shadow=False)

        cw, ch, gap = 104, 144, 18
        start_x, card_y = cx - (5*cw + 4*gap)//2, y + 44
        for idx in range(5):
            slot_x = int(start_x + idx * (cw + gap))
            slot_m = make_squircle_mask(cw, ch, int(cw * 0.115), ss=2)
            slot_bg = np.zeros((ch, cw, 4), dtype=np.uint8)
            slot_bg[:, :, :3], slot_bg[:, :, 3] = (20, 26, 38), (slot_m.astype(np.float32) * 0.45).astype(np.uint8)
            alpha_composite(canvas, slot_bg, slot_x, card_y)
            if idx < len(board_cards):
                st_t = clamp((anim_t - idx * 0.08) / 0.55)
                if st_t > 0:
                    sc = 0.72 + 0.28 * ease_out_back(st_t)
                    is_hi = idx in highlight_idx
                    c_img = CardForge.render_card(board_cards[idx], cw, ch, style=card_style, four_color=True, fonts=fonts,
                                                  glint_pos=0.40 + idx*0.08 if is_hi else None, highlight_glow=is_hi)
                    nw, nh = max(4, int(cw*sc)), max(4, int(ch*sc))
                    c_res = cv2.resize(c_img, (nw, nh), interpolation=cv2.INTER_AREA)
                    alpha_composite(canvas, c_res, slot_x + (cw-nw)//2, card_y + (ch-nh)//2 + int((1-ease_out_cubic(st_t))*-16),
                                    opacity=ease_out_cubic(st_t))

        cv2.line(canvas, (x + 28, y + 198), (x + w - 28, y + 198), (255, 255, 255, 28), 1)
        for i, (k, v, col) in enumerate([("POT", pot_bb, (245,196,81)), ("SPR", spr, (56,189,248)),
                                        ("POT ODDS", pot_odds, (0,235,175)), ("MDF", mdf, (248,250,252))]):
            mx = x + 65 + i * 172
            pil_draw_text(canvas, f"{k}:", (mx, y + 214), fonts.get("mono", 12), color_rgba=(140, 160, 185, 215), anchor="lm", shadow=False)
            pil_draw_text(canvas, v, (mx + len(k)*9 + 14, y + 214), fonts.get("mono", 13), color_rgba=(*col, 255), anchor="lm", shadow=False)

    @staticmethod
    def draw_gto_range_matrix(canvas, x, y, size=420, title="BTN 3-BET vs CO OPEN  (GTO MIX)",
                              highlight_cell=(0, 9), highlight_hand="A5s",
                              highlight_freqs=(0.68, 0.24, 0.08), fonts=None, anim_t=1.0):
        ranks = ["A", "K", "Q", "J", "T", "9", "8", "7", "6", "5", "4", "3", "2"]
        pad, top_h, bot_h = 20, 62, 98
        panel_w, panel_h = size + pad*2, size + top_h + bot_h + pad
        draw_glass_panel(canvas, x, y, panel_w, panel_h, radius=24, bg_tint=(12, 16, 26),
                         bg_alpha=0.84, border_color=(56, 189, 248), border_alpha=0.38)
        pil_draw_text(canvas, title, (x + pad, y + 20), fonts.get("headline", 18), color_rgba=(248, 250, 252, 255), anchor="lt")
        pil_draw_text(canvas, "MIXED FREQUENCIES  •  169 COMBOS", (x + pad, y + 43),
                      fonts.get("mono", 11), color_rgba=(135, 160, 185, 220), anchor="lt", shadow=False)

        gx, gy = x + pad, y + top_h
        cell_f = size / 13.0
        c_raise, c_call, c_fold = np.array([62, 42, 245], np.uint8), np.array([132, 208, 28], np.uint8), np.array([22, 27, 40], np.uint8)
        tot_r = tot_c = tot_f = 0.0
        grid_img = np.zeros((size, size, 4), dtype=np.uint8)
        cell_font = fonts.get("mono", max(9, int(cell_f * 0.34)))

        for r in range(13):
            for c in range(13):
                if anim_t < ((r + c) / 24.0) * 0.65:
                    continue
                is_pair, is_suited = (r == c), (c > r)
                strength, broadway = 1.0 - (r + c)/24.0, (r <= 4 and c <= 4)
                if (r, c) == highlight_cell: fr, fc, ff = highlight_freqs
                elif is_pair and r <= 3: fr, fc, ff = 0.92, 0.08, 0.0
                elif is_pair and r <= 8: fr, fc, ff = 0.28, 0.68, 0.04
                elif (r == 0 and c <= 2) or (r == 1 and c == 0): fr, fc, ff = 0.88, 0.12, 0.0
                elif r == 0 and c in (7, 8, 9, 10): fr, fc, ff = 0.68, 0.24, 0.08
                elif is_suited and abs(r - c) == 1 and r <= 8: fr, fc, ff = 0.42, 0.48, 0.10
                elif broadway and is_suited: fr, fc, ff = 0.55, 0.40, 0.05
                elif broadway: fr, fc, ff = 0.22, 0.45, 0.33
                elif strength > 0.58 and is_suited: fr, fc, ff = 0.18, 0.52, 0.30
                else: fr, fc, ff = 0.02, 0.08, 0.90
                tot_r += fr; tot_c += fc; tot_f += ff
                cx0, cy0, cx1, cy1 = int(round(c*cell_f))+1, int(round(r*cell_f))+1, int(round((c+1)*cell_f))-1, int(round((r+1)*cell_f))-1
                cw_i, ch_i = max(2, cx1 - cx0), max(2, cy1 - cy0)
                w_r, w_c = int(round(cw_i * fr)), int(round(cw_i * fc))
                patch = np.zeros((ch_i, cw_i, 4), dtype=np.uint8)
                patch[:, :, :3], patch[:, :, 3] = c_fold, 242
                if w_r > 0: patch[:, :w_r, :3] = c_raise
                if w_c > 0: patch[:, w_r:min(cw_i, w_r+w_c), :3] = c_call
                patch[0, :, :3] = np.clip(patch[0, :, :3].astype(np.int16) + 28, 0, 255).astype(np.uint8)
                grid_img[cy0:cy1, cx0:cx1] = patch
                lbl = ranks[r] + ranks[c] + ("" if is_pair else ("s" if is_suited else "o"))
                pil_draw_text(grid_img, lbl, ((cx0+cx1)//2, (cy0+cy1)//2), cell_font,
                              color_rgba=(255,255,255,238) if ff<0.7 else (130,145,165,185), anchor="mm", shadow=False)

        alpha_composite(canvas, grid_img, gx, gy)
        hr, hc = highlight_cell
        if anim_t >= ((hr + hc) / 24.0) * 0.65:
            cv2.rectangle(canvas, (int(gx + hc*cell_f)-2, int(gy + hr*cell_f)-2),
                          (int(gx + (hc+1)*cell_f)+2, int(gy + (hr+1)*cell_f)+2), (81, 196, 245, 255), 2, cv2.LINE_AA)

        total = max(1e-5, tot_r + tot_c + tot_f)
        pr, pc, pf = tot_r/total, tot_c/total, tot_f/total
        by, bh, bw = gy + size + 12, 14, size
        bar = np.zeros((bh, bw, 4), dtype=np.uint8)
        wr, wc = int(bw * pr), int(bw * pc)
        bar[:, :wr, :3], bar[:, wr:wr+wc, :3], bar[:, wr+wc:, :3] = c_raise, c_call, c_fold
        bar[:, :, 3] = make_squircle_mask(bw, bh, 7, ss=2)
        alpha_composite(canvas, bar, gx, by)
        pil_draw_text(canvas, f"3-BET {pr*100:.1f}%   |   CALL {pc*100:.1f}%   |   FOLD {pf*100:.1f}%",
                      (gx + bw//2, by + 26), fonts.get("mono", 11), color_rgba=(205, 220, 236, 235), anchor="mm", shadow=False)

        sp_y = by + 40
        draw_glass_panel(canvas, gx, sp_y, bw, 42, radius=12, bg_tint=(22, 28, 44),
                         bg_alpha=0.88, border_color=(245, 196, 81), border_alpha=0.65, shadow_alpha=0.25)
        pil_draw_text(canvas, f"SELECTED: {highlight_hand}", (gx + 14, sp_y + 21), fonts.get("headline", 15), color_rgba=(245, 196, 81, 255), anchor="lm", shadow=False)
        pil_draw_text(canvas, f"3B {int(highlight_freqs[0]*100)}%  •  CALL {int(highlight_freqs[1]*100)}%  •  FOLD {int(highlight_freqs[2]*100)}%",
                      (gx + bw - 14, sp_y + 21), fonts.get("mono", 12), color_rgba=(240, 248, 255, 245), anchor="rm", shadow=False)

    @staticmethod
    def draw_gto_action_ev_widget(canvas, x, y, w=450, h=255, title="SOLVER ACTION & EV BREAKDOWN", actions=None, fonts=None, anim_t=1.0):
        if actions is None:
            actions = [
                {"name": "OVERBET 125%", "freq": 0.54, "ev": "+4.82 BB", "delta": "BEST", "col": (245, 55, 92), "best": True},
                {"name": "BET 66% POT",  "freq": 0.31, "ev": "+4.68 BB", "delta": "-0.14 BB", "col": (245, 196, 81), "best": False},
                {"name": "CHECK",        "freq": 0.15, "ev": "+4.11 BB", "delta": "-0.71 BB", "col": (56, 189, 248), "best": False},
                {"name": "BET 25% POT",  "freq": 0.00, "ev": "+3.45 BB", "delta": "-1.37 BLUNDER", "col": (120, 130, 150), "best": False},
            ]
        draw_glass_panel(canvas, x, y, w, h, radius=22, bg_tint=(13, 18, 29), bg_alpha=0.82, border_color=(245, 196, 81), border_alpha=0.35)
        pil_draw_text(canvas, title, (x + 22, y + 24), fonts.get("headline", 18), color_rgba=(248, 250, 252, 255), anchor="lt")
        t = ease_out_cubic(anim_t)
        bar_x, bar_w = x + 22, w - 44
        for idx, act in enumerate(actions):
            ry, col = y + 66 + idx * 45, act["col"]
            pil_draw_text(canvas, act["name"], (bar_x, ry), fonts.get("mono", 13),
                          color_rgba=(245,250,255,255) if act["best"] else (185,200,220,230), anchor="lt", shadow=False)
            d_col = (0, 235, 175) if act["best"] else ((251, 80, 100) if "BLUNDER" in act["delta"] else (170, 185, 205))
            pil_draw_text(canvas, f"{int(act['freq']*100)}%   •   {act['ev']}  ({act['delta']})", (bar_x + bar_w, ry),
                          fonts.get("mono", 12), color_rgba=(*d_col, 255), anchor="rt", shadow=False)
            ty, th = ry + 20, 12
            track = np.zeros((th, bar_w, 4), dtype=np.uint8)
            track[:, :, :3], track[:, :, 3] = (24, 30, 44), make_squircle_mask(bar_w, th, 6, ss=2)
            alpha_composite(canvas, track, bar_x, ty)
            fw = max(0, int(bar_w * act["freq"] * t))
            if fw > 4:
                fill = np.zeros((th, fw, 4), dtype=np.uint8)
                gx = np.linspace(0.7, 1.15, fw, dtype=np.float32)[None, :, None]
                fill[:, :, :3] = np.clip(np.array(col[::-1], np.float32).reshape(1, 1, 3) * gx, 0, 255).astype(np.uint8)
                fill[:, :, 3] = make_squircle_mask(fw, th, 6, ss=2)
                if act["best"]:
                    gm = np.zeros(canvas.shape[:2], dtype=np.float32)
                    gy0, gy1 = max(0, ty), min(canvas.shape[0], ty + th)
                    gx0, gx1 = max(0, bar_x), min(canvas.shape[1], bar_x + fw)
                    if gy1 > gy0 and gx1 > gx0:
                        gm[gy0:gy1, gx0:gx1] = fill[gy0-ty:gy1-ty, gx0-bar_x:gx1-bar_x, 3].astype(np.float32) / 255.0
                        add_glow_layer(canvas, gm, col[::-1], intensity=0.5, sigmas=(4, 10))
                alpha_composite(canvas, fill, bar_x, ty)

    @staticmethod
    def draw_range_nut_advantage(canvas, x, y, w=450, h=235, title="RANGE & NUT ADVANTAGE  (FLOP)", fonts=None, anim_t=1.0):
        draw_glass_panel(canvas, x, y, w, h, radius=22, bg_tint=(13, 18, 29), bg_alpha=0.82, border_color=(0, 235, 175), border_alpha=0.35)
        pil_draw_text(canvas, title, (x + 22, y + 20), fonts.get("headline", 17), color_rgba=(248, 250, 252, 255), anchor="lt")
        PokerUI2040.draw_pill_badge(canvas, x + w - 96, y + 46, "HERO", bg_rgb=(12, 34, 30), border_rgb=(0, 235, 175), text_rgb=(0, 235, 175), font=fonts.get("mono", 10), pad_x=10, pad_y=3, glow=False, anchor="rt")
        PokerUI2040.draw_pill_badge(canvas, x + w - 20, y + 46, "VILLAIN", bg_rgb=(38, 16, 26), border_rgb=(251, 55, 92), text_rgb=(251, 55, 92), font=fonts.get("mono", 10), pad_x=10, pad_y=3, glow=False, anchor="rt")
        buckets = [("NUTS / SETS+", 18, 5), ("TWO PAIR+", 14, 9), ("TOP PAIR", 28, 22), ("MID / DRAW", 22, 31), ("AIR / HIGH", 18, 33)]
        t, bx0, max_bw = ease_out_cubic(anim_t), x + 135, w - 220
        for idx, (label, hv, vv) in enumerate(buckets):
            ry = y + 80 + idx * 30
            pil_draw_text(canvas, label, (x + 22, ry + 8), fonts.get("mono", 11), color_rgba=(195, 210, 225, 235), anchor="lm", shadow=False)
            hw, vw = max(4, int(max_bw * (hv / 40.0) * t)), max(4, int(max_bw * (vv / 40.0) * t))
            cv2.rectangle(canvas, (bx0, ry), (bx0 + hw, ry + 7), (175, 235, 0, 240), -1)
            cv2.rectangle(canvas, (bx0, ry + 9), (bx0 + vw, ry + 16), (92, 55, 251, 240), -1)
            pil_draw_text(canvas, f"{hv}% / {vv}%", (bx0 + max(hw, vw) + 10, ry + 8), fonts.get("mono", 11), color_rgba=(215, 228, 242, 220), anchor="lm", shadow=False)

    @staticmethod
    def draw_coach_insight(canvas, x, y, w=450, h=172, target_xy=None, badge="GTO PURE  •  +1.94 BB",
                           headline="POLARIZED RIVER OVERBET",
                           bullets=("Blocks Nut Flush", "Uncapped Range Advantage", "Maximizes Fold Equity"),
                           accent=(0, 235, 175), fonts=None, anim_t=1.0):
        if target_xy is not None:
            tx, ty = target_xy
            ax, ay = x + 30, y + h // 2
            pts = np.array([[tx, ty], [int(tx + (ax - tx)*0.45), ty], [ax, ay]], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, (*accent[::-1], 210), 2, cv2.LINE_AA)
            cv2.circle(canvas, (tx, ty), 7, (*accent[::-1], 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, (tx, ty), 13, (*accent[::-1], 140), 2, cv2.LINE_AA)
        draw_glass_panel(canvas, x, y, w, h, radius=20, bg_tint=(14, 20, 32), bg_alpha=0.86, border_color=accent, border_alpha=0.55, accent_glow_bgr=accent[::-1])
        PokerUI2040.draw_pill_badge(canvas, x + 20, y + 16, badge, bg_rgb=(18, 32, 34), border_rgb=accent, text_rgb=accent, font=fonts.get("mono", 12), pad_x=12, pad_y=4, glow=False)
        pil_draw_text(canvas, headline, (x + 20, y + 52), fonts.get("headline", 20), color_rgba=(248, 250, 252, 255), anchor="lt")
        for i, b in enumerate(bullets[:3]):
            by = y + 88 + i * 24
            cv2.circle(canvas, (x + 26, by + 7), 3, (*accent[::-1], 255), -1, cv2.LINE_AA)
            pil_draw_text(canvas, b, (x + 38, by), fonts.get("ui", 14), color_rgba=(205, 220, 236, 238), anchor="lt", shadow=False)

    @staticmethod
    def draw_bluff_vs_value_gauge(canvas, x, y, w=450, h=305, bluff_freq=38.0, mdf_req=29.4,
                                  value_combos=22, bluff_combos=14, catcher_combos=18,
                                  verdict="+EV HERO CALL (+14.2 BB)", fonts=None, anim_t=1.0):
        is_call = (bluff_freq >= mdf_req)
        accent = (0, 235, 175) if is_call else (251, 55, 92)
        draw_glass_panel(canvas, x, y, w, h, radius=22, bg_tint=(14, 17, 28), bg_alpha=0.84, border_color=accent, border_alpha=0.45, accent_glow_bgr=accent[::-1])
        s = min(w / 450.0, h / 305.0)
        pil_draw_text(canvas, "BLUFF-CATCHER & MDF METER", (x + int(22*s), y + int(22*s)),
                      fonts.get("headline", max(12, int(18*s))), color_rgba=(248, 250, 252, 255), anchor="lt")
        cx, cy, r_arc = x + int(w * 0.30), y + int(h * 0.59), int(min(w * 0.20, h * 0.29))
        for a in range(180, 360, 2):
            col = (92, 55, 251) if ((a-180)/180.0) < (mdf_req/65.0) else (175, 235, 0)
            cv2.line(canvas, (int(cx + r_arc*math.cos(math.radians(a))), int(cy + r_arc*math.sin(math.radians(a)))),
                     (int(cx + r_arc*math.cos(math.radians(a+2))), int(cy + r_arc*math.sin(math.radians(a+2)))), (*col, 225), max(6, int(11*s)), cv2.LINE_AA)
        req_ang = 180 + clamp(mdf_req / 65.0) * 180.0
        cv2.line(canvas, (int(cx + (r_arc-12*s)*math.cos(math.radians(req_ang))), int(cy + (r_arc-12*s)*math.sin(math.radians(req_ang)))),
                 (int(cx + (r_arc+12*s)*math.cos(math.radians(req_ang))), int(cy + (r_arc+12*s)*math.sin(math.radians(req_ang)))),
                 (81, 196, 245, 255), max(2, int(3*s)), cv2.LINE_AA)
        cur_freq = bluff_freq * ease_spring(anim_t)
        n_ang = math.radians(180 + clamp(cur_freq / 65.0) * 180.0)
        tip = [int(cx + (r_arc - 14*s) * math.cos(n_ang)), int(cy + (r_arc - 14*s) * math.sin(n_ang))]
        b1 = [int(cx + (r_arc + 12*s) * math.cos(n_ang - 0.09)), int(cy + (r_arc + 12*s) * math.sin(n_ang - 0.09))]
        b2 = [int(cx + (r_arc + 12*s) * math.cos(n_ang + 0.09)), int(cy + (r_arc + 12*s) * math.sin(n_ang + 0.09))]
        cv2.fillPoly(canvas, [np.array([tip, b1, b2], dtype=np.int32)], (255, 255, 255, 255), cv2.LINE_AA)
        pil_draw_text(canvas, f"{cur_freq:.1f}%", (cx, cy - int(22*s)), fonts.get("headline", max(14, int(26*s))), color_rgba=(*accent, 255), anchor="mm", glow_rgba=(*accent, 90), glow_radius=8)
        pil_draw_text(canvas, "BLUFF FREQ", (cx, cy + int(8*s)), fonts.get("mono", max(8, int(10*s))), color_rgba=(165, 185, 205, 215), anchor="mm", shadow=False)
        pil_draw_text(canvas, f"NEED {mdf_req:.1f}%", (cx, cy + int(28*s)), fonts.get("mono", max(8, int(11*s))), color_rgba=(245, 196, 81, 245), anchor="mm", shadow=False)

        rx = x + int(w * 0.57)
        for i, (lbl, val, col) in enumerate([("VALUE COMBOS", f"{value_combos} CMB", (56,189,248)), ("BLUFF / AIR", f"{bluff_combos} CMB", (251,55,92)), ("BLUFF CATCH", f"{catcher_combos} CMB", (245,196,81))]):
            iy = y + int((70 + i*48)*s)
            pil_draw_text(canvas, lbl, (rx, iy), fonts.get("mono", max(8, int(11*s))), color_rgba=(150, 170, 195, 220), anchor="lt", shadow=False)
            pil_draw_text(canvas, val, (rx, iy + int(15*s)), fonts.get("headline", max(11, int(18*s))), color_rgba=(*col, 255), anchor="lt", shadow=False)
        PokerUI2040.draw_pill_badge(canvas, x + w // 2, y + h - int(32*s), verdict, bg_rgb=(16,36,32) if is_call else (42,16,26),
                                    border_rgb=accent, text_rgb=accent, font=fonts.get("headline", max(11, int(15*s))),
                                    pad_x=int(18*s), pad_y=max(3, int(5*s)), glow=True, anchor="mm")

    @staticmethod
    def draw_equity_duel_and_outs(canvas, x, y, w=680, h=248, hero_eq=68.4,
                                  outs_cards=("As", "9s", "7s", "Jd", "Qc"), outs_count=14, outs_pct=31.1,
                                  ev_series=(52.0, 38.5, 68.4, 100.0), card_style="OBSIDIAN_FOIL", fonts=None, anim_t=1.0):
        draw_glass_panel(canvas, x, y, w, h, radius=22, bg_tint=(13, 18, 29), bg_alpha=0.84, border_color=(56, 189, 248), border_alpha=0.40)
        pil_draw_text(canvas, "LIVE EQUITY DUEL  •  CLEAN OUTS & STREET SWING", (x + 22, y + 20), fonts.get("headline", 17), color_rgba=(248, 250, 252, 255), anchor="lt")
        bx, by, bw, bh = x + 22, y + 58, w - 44, 24
        frac = clamp((hero_eq / 100.0) * ease_out_cubic(anim_t) + (1.0 - ease_out_cubic(anim_t)) * 0.5, 0.08, 0.92)
        split_x = int(bw * frac)
        bar = np.zeros((bh, bw, 4), dtype=np.uint8)
        bar[:, :split_x, :3], bar[:, split_x:, :3], bar[:, :, 3] = (175, 235, 0), (92, 55, 251), make_squircle_mask(bw, bh, 12, ss=2)
        alpha_composite(canvas, bar, bx, by)
        spark_m = np.zeros(canvas.shape[:2], dtype=np.float32)
        cv2.circle(spark_m, (bx + split_x, by + bh // 2), 6, 1.0, -1)
        add_glow_layer(canvas, spark_m, (255, 255, 255), intensity=1.1, sigmas=(4, 14))
        cv2.circle(canvas, (bx + split_x, by + bh // 2), 5, (255, 255, 255, 255), -1, cv2.LINE_AA)
        pil_draw_text(canvas, f"HERO {hero_eq:.1f}%", (bx + 12, by + bh // 2), fonts.get("mono", 13), color_rgba=(12, 22, 20, 255), anchor="lm", shadow=False)
        pil_draw_text(canvas, f"VILLAIN {100-hero_eq:.1f}%", (bx + bw - 12, by + bh // 2), fonts.get("mono", 13), color_rgba=(255, 245, 248, 255), anchor="rm", shadow=False)
        pil_draw_text(canvas, f"HERO OUTS: {outs_count} CARDS ({outs_pct:.1f}% TO HIT)", (x + 22, y + 104), fonts.get("mono", 12), color_rgba=(0, 235, 175, 245), anchor="lt", shadow=False)
        for idx, code in enumerate(outs_cards[:5]):
            alpha_composite(canvas, CardForge.render_card(code, 54, 76, style=card_style, four_color=True, fonts=fonts), x + 22 + idx * 62, y + 132)
        if outs_count > 5:
            PokerUI2040.draw_pill_badge(canvas, x + 22 + 5*62 + 8, y + 170, f"+{outs_count-5} MORE", bg_rgb=(20,30,42), border_rgb=(0,235,175), text_rgb=(0,235,175), font=fonts.get("mono", 11), pad_x=10, pad_y=4, glow=False, anchor="lm")

        sx0, sy0, sw, sh = x + w - 236, y + 124, 210, 92
        cv2.rectangle(canvas, (sx0, sy0), (sx0 + sw, sy0 + sh), (20, 28, 44, 170), -1)
        cv2.line(canvas, (sx0, sy0 + sh//2), (sx0 + sw, sy0 + sh//2), (255, 255, 255, 40), 1)
        pil_draw_text(canvas, "EQUITY BY STREET", (sx0, sy0 - 18), fonts.get("mono", 11), color_rgba=(180, 200, 220, 225), anchor="lt", shadow=False)
        pts = []
        for i, (val, sn) in enumerate(zip(ev_series, ["PRE", "FLOP", "TURN", "RIV"])):
            px, py = int(sx0 + 18 + i*((sw-36)/max(1, len(ev_series)-1))), int(sy0 + sh - 16 - (clamp(val/100.0)*(sh-28)))
            pts.append((px, py))
            pil_draw_text(canvas, sn, (px, sy0 + sh + 12), fonts.get("mono", 9), color_rgba=(150, 170, 195, 220), anchor="mm", shadow=False)
        if len(pts) >= 2:
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, (248, 189, 56, 255), 3, cv2.LINE_AA)
            for px, py in pts:
                cv2.circle(canvas, (px, py), 5, (175, 235, 0, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), 5, (255, 255, 255, 230), 1, cv2.LINE_AA)

    @staticmethod
    def draw_orbital_minimap(canvas, x, y, w=340, h=220, hero_seat=3, villain_seat=5, btn_seat=3, folded=(0, 1, 2, 4), fonts=None):
        draw_glass_panel(canvas, x, y, w, h, radius=20, bg_tint=(12, 16, 26), bg_alpha=0.84, border_color=(245, 196, 81), border_alpha=0.35)
        pil_draw_text(canvas, "6-MAX TABLE RADAR", (x + 18, y + 18), fonts.get("headline", 15), color_rgba=(248, 250, 252, 245), anchor="lt")
        cx, cy, rx, ry = x + w // 2, y + h // 2 + 14, int(w * 0.34), int(h * 0.27)
        cv2.ellipse(canvas, (cx, cy), (rx, ry), 0, 0, 360, (24, 54, 48, 220), -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (cx, cy), (rx, ry), 0, 0, 360, (175, 235, 0, 160), 2, cv2.LINE_AA)
        seats, angles = ["UTG", "HJ", "CO", "BTN", "SB", "BB"], [-140, -90, -40, 40, 90, 140]
        coords = [(int(cx + (rx+28)*math.cos(math.radians(a))), int(cy + (ry+24)*math.sin(math.radians(a)))) for a in angles]
        cv2.line(canvas, coords[hero_seat], coords[villain_seat], (81, 196, 245, 200), 2, cv2.LINE_AA)
        for i, ((sx, sy), lbl) in enumerate(zip(coords, seats)):
            is_h, is_v, is_f = (i == hero_seat), (i == villain_seat), (i in folded)
            col = (0, 235, 175) if is_h else ((251, 55, 92) if is_v else ((70, 82, 100) if is_f else (180, 195, 215)))
            cv2.circle(canvas, (sx, sy), 18 if (is_h or is_v) else 14, (16, 20, 30, 245), -1, cv2.LINE_AA)
            cv2.circle(canvas, (sx, sy), 18 if (is_h or is_v) else 14, (*col[::-1], 255), 2, cv2.LINE_AA)
            pil_draw_text(canvas, lbl, (sx, sy), fonts.get("mono", 10), color_rgba=(*col, 255 if not is_f else 130), anchor="mm", shadow=False)
            if i == btn_seat:
                bx, by = int(cx + (rx-14)*math.cos(math.radians(angles[i]))), int(cy + (ry-12)*math.sin(math.radians(angles[i])))
                cv2.circle(canvas, (bx, by), 9, (81, 196, 245, 255), -1, cv2.LINE_AA)
                pil_draw_text(canvas, "D", (bx, by), fonts.get("mono", 10), color_rgba=(15, 18, 25, 255), anchor="mm", shadow=False)

    @staticmethod
    def draw_action_timeline_ribbon(canvas, cx, y, w=840, steps=None, fonts=None):
        if steps is None:
            steps = [("PRE", "BTN 3B 9.5BB", (56,189,248)), ("FLOP", "BB x/c 33%", (165,185,205)), ("TURN", "BTN Barrel 75%", (245,196,81)), ("RIVER", "HERO ALL-IN!", (251,55,92))]
        x = int(cx - w // 2)
        draw_glass_panel(canvas, x, y, w, 50, radius=16, bg_tint=(12, 16, 26), bg_alpha=0.82, border_color=(255, 255, 255), border_alpha=0.22)
        step_w = w // len(steps)
        for i, (st, desc, col) in enumerate(steps):
            sx = x + 18 + i * step_w
            pw, _ = PokerUI2040.draw_pill_badge(canvas, sx, y + 25, st, bg_rgb=(20,26,40), border_rgb=col, text_rgb=col, font=fonts.get("mono", 10), pad_x=9, pad_y=3, glow=False, anchor="lm")
            pil_draw_text(canvas, desc, (sx + pw + 9, y + 25), fonts.get("mono", 12), color_rgba=(235, 242, 252, 245), anchor="lm", shadow=False)

    @staticmethod
    def draw_kinetic_banner_climax(canvas, cx, y, title="THE $148,000 RIVER BLUFF",
                                   subtitle="WORLD HIGH-ROLLER SERIES  •  HERO FACES ALL-IN",
                                   accent=(251, 55, 92), fonts=None, anim_t=1.0):
        t = ease_out_cubic(anim_t)
        w = int(860 * (0.4 + 0.6 * t))
        x = int(cx - w // 2)
        draw_glass_panel(canvas, x, y, w, 98, radius=20, bg_tint=(18, 12, 20), bg_alpha=0.88, border_color=accent, border_alpha=0.72, accent_glow_bgr=accent[::-1])
        if t > 0.3:
            op = int(255 * clamp((t - 0.3) / 0.5))
            pil_draw_text(canvas, title, (cx, y + 36), fonts.get("impact", 36), color_rgba=(255, 255, 255, op), anchor="mm",
                          glow_rgba=(accent[0], accent[1], accent[2], int(op*0.55)), glow_radius=12)
            pil_draw_text(canvas, subtitle, (cx, y + 72), fonts.get("mono", 13), color_rgba=(*accent, op), anchor="mm", shadow=False)

    @staticmethod
    def draw_blocker_strength_card(canvas, x, y, w=464, h=272, hand_rank="TOP PAIR • ACE KICKER", percentile=76,
                                   blockers=(("UNBLOCKS MISSED FLUSH", "No Diamonds in Hero Hand (+EV)", True),
                                             ("BLOCKS TOP VALUE", "Ah blocks AA / AKs combos", True),
                                             ("UNCAPS RIVER CALL", "Beats all Qx / 9x busted draws", True)),
                                   fonts=None, anim_t=1.0):
        draw_glass_panel(canvas, x, y, w, h, radius=22, bg_tint=(13, 18, 29), bg_alpha=0.84, border_color=(245, 196, 81), border_alpha=0.40)
        pil_draw_text(canvas, "HAND STRENGTH & BLOCKER MATRIX", (x + 22, y + 20), fonts.get("headline", 17), color_rgba=(248, 250, 252, 255), anchor="lt")
        pil_draw_text(canvas, hand_rank, (x + 22, y + 48), fonts.get("mono", 13), color_rgba=(245, 196, 81, 255), anchor="lt", shadow=False)
        bx, by, bw, bh = x + 22, y + 76, w - 44, 14
        track = np.zeros((bh, bw, 4), dtype=np.uint8)
        track[:, :, :3], track[:, :, 3] = (24, 30, 46), make_squircle_mask(bw, bh, 7, ss=2)
        alpha_composite(canvas, track, bx, by)
        fw = max(8, int(bw * (percentile / 100.0) * ease_out_cubic(anim_t)))
        fill = np.zeros((bh, fw, 4), dtype=np.uint8)
        fill[:, :, :3], fill[:, :, 3] = (81, 196, 245), make_squircle_mask(fw, bh, 7, ss=2)
        alpha_composite(canvas, fill, bx, by)
        pil_draw_text(canvas, f"TOP {100-percentile}% OF RANGE", (bx + bw, by - 20), fonts.get("mono", 11), color_rgba=(0, 235, 175, 245), anchor="rt", shadow=False)
        for idx, (title_b, desc_b, pos) in enumerate(blockers[:3]):
            ry, col = y + 108 + idx * 50, ((0, 235, 175) if pos else (251, 55, 92))
            PokerUI2040.draw_pill_badge(canvas, x + 22, ry + 14, "GOOD" if pos else "WARN", bg_rgb=(16,36,32) if pos else (42,16,24),
                                        border_rgb=col, text_rgb=col, font=fonts.get("mono", 10), pad_x=9, pad_y=3, glow=False, anchor="lm")
            pil_draw_text(canvas, title_b, (x + 86, ry + 4), fonts.get("mono", 12), color_rgba=(242, 248, 255, 255), anchor="lt", shadow=False)
            pil_draw_text(canvas, desc_b, (x + 86, ry + 22), fonts.get("ui", 13), color_rgba=(170, 190, 210, 225), anchor="lt", shadow=False)


# ==============================================================================
# 6. ANIMATION EXPORTER (MP4 VIDEO + TRANSPARENT RGBA PNG OVERLAY SEQUENCE)
# ==============================================================================
class PokerAnimator:
    @staticmethod
    def export_mp4(out_path, render_fn, width=1920, height=1080, fps=60, duration_sec=2.0):
        total_frames = max(2, int(fps * duration_sec))
        vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height))
        for i in range(total_frames):
            t = i / (total_frames - 1)
            bgra = render_fn(t, width, height)
            vw.write(cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR))
        vw.release()
        return out_path

    @staticmethod
    def export_transparent_png_sequence(out_dir, render_overlay_fn, width=1920, height=1080, fps=30, duration_sec=2.0):
        """Exports pure RGBA transparent PNG overlays ready for Premiere Pro / DaVinci Resolve / After Effects."""
        os.makedirs(out_dir, exist_ok=True)
        total_frames = max(2, int(fps * duration_sec))
        paths = []
        for i in range(total_frames):
            t = i / (total_frames - 1)
            bgra = render_overlay_fn(t, width, height)
            p = os.path.join(out_dir, f"frame_{i:04d}.png")
            cv2.imwrite(p, bgra)
            paths.append(p)
        return paths


def demo_scene_gto_masterclass(t=1.0, width=1920, height=1080, fonts=None, transparent=False):
    if fonts is None:
        fonts = FontVault(allow_download=True)
    rw, rh = 1920, 1080
    canvas = np.zeros((rh, rw, 4), dtype=np.uint8) if transparent else TextureForge.poker_table_bg(rw, rh, theme="OBSIDIAN_EMERALD")
    PokerUI2040.draw_pill_badge(canvas, 46, 26, "GTO SOLVER LAB  •  EP. 14", bg_rgb=(14,24,34), border_rgb=(0,235,175), text_rgb=(0,235,175), font=fonts.get("mono", 14), pad_x=16, pad_y=6)
    pil_draw_text(canvas, "100BB CASH  •  BTN vs BB 3-BET POT", (345, 44), fonts.get("headline", 22), color_rgba=(235, 244, 255, 245), anchor="lm")
    PokerUI2040.draw_gto_range_matrix(canvas, 46, 86, size=420, title="BTN 3-BET vs CO  (GTO MIX)", highlight_cell=(0, 9), highlight_hand="A5s", highlight_freqs=(0.68, 0.24, 0.08), fonts=fonts, anim_t=t)
    PokerUI2040.draw_hero_villain_pod(canvas, 46, 750, name="HERO (YOU)", pos="BTN", stack_bb="104.5 BB", cards=("As", "5s"), equity=71.8, action_text="OVERBET 125% • 55BB", action_color=(0,235,175), card_style="OBSIDIAN_FOIL", is_hero=True, stats={"vpip":"27%","pfr":"22%","3bet":"11%","tag":"SHARK"}, fonts=fonts, anim_t=t)
    PokerUI2040.draw_broadcast_board(canvas, cx=960, y=86, board_cards=("Ks","9s","4d","2c","Js"), street="RIVER", pot_bb="44.5 BB", spr="1.85", pot_odds="35.7%", mdf="44.4%", card_style="CYBER_PRISM", highlight_idx=(0,1,4), fonts=fonts, anim_t=t)
    PokerUI2040.draw_action_timeline_ribbon(canvas, cx=960, y=336, w=820, fonts=fonts)
    ChipForge.draw_chip_stack(canvas, 880, 520, count=7, denom="5K", diam=64, fonts=fonts, jitter_seed=1)
    ChipForge.draw_chip_stack(canvas, 960, 535, count=9, denom="25K", diam=64, fonts=fonts, jitter_seed=2)
    ChipForge.draw_chip_stack(canvas, 1040, 520, count=5, denom="1K", diam=64, fonts=fonts, jitter_seed=3)
    PokerUI2040.draw_pill_badge(canvas, 960, 600, "TOTAL POT: 44.5 BB  ($8,900)", bg_rgb=(16,22,32), border_rgb=(245,196,81), text_rgb=(245,196,81), font=fonts.get("mono", 15), pad_x=18, pad_y=6, anchor="mm")
    PokerUI2040.draw_coach_insight(canvas, 665, 750, w=590, h=184, target_xy=(165, 705), badge="GTO PURE  •  NUT FLUSH OVERBET", headline="WHY 125% OVERBET PRINTS +EV", bullets=("Hero holds [As 5s] — absolute Nuts on [Ks 9s 4d 2c Js]", "Hero enjoys 18% vs 5% Nut Advantage over BB capped range", "Polarized sizing forces max EV from Kx / Qx bluff catchers"), accent=(0,235,175), fonts=fonts, anim_t=t)
    PokerUI2040.draw_gto_action_ev_widget(canvas, 1410, 86, w=464, h=252, fonts=fonts, anim_t=t)
    PokerUI2040.draw_range_nut_advantage(canvas, 1410, 358, w=464, h=242, fonts=fonts, anim_t=t)
    PokerUI2040.draw_hero_villain_pod(canvas, 1518, 750, name="VILLAIN", pos="BB", stack_bb="98.0 BB", cards=("Kd","Qh"), equity=28.2, action_text="FACING 55BB BET", action_color=(251,55,92), card_style="SOLAR_GOLD", is_hero=False, stats={"vpip":"34%","pfr":"19%","3bet":"6.2%","tag":"CALLER"}, fonts=fonts, anim_t=t)
    if (width, height) != (rw, rh):
        interp = cv2.INTER_AREA if width < rw else cv2.INTER_CUBIC
        canvas = cv2.resize(canvas, (width, height), interpolation=interp)
    return canvas


if __name__ == "__main__":
    fonts = FontVault(allow_download=True)
    os.makedirs("./outputs", exist_ok=True)
    cv2.imwrite("./outputs/gto_masterclass_1080p.png", demo_scene_gto_masterclass(1.0, 1920, 1080, fonts=fonts, transparent=False))
    cv2.imwrite("./outputs/gto_overlay_rgba.png", demo_scene_gto_masterclass(1.0, 1920, 1080, fonts=fonts, transparent=True))
    PokerAnimator.export_mp4("./outputs/gto_masterclass_anim.mp4",
                             lambda t, w, h: demo_scene_gto_masterclass(t, w, h, fonts=fonts, transparent=False),
                             width=1920, height=1080, fps=60, duration_sec=2.0)
    print("Exported ./outputs/gto_masterclass_1080p.png, gto_overlay_rgba.png, and gto_masterclass_anim.mp4")
