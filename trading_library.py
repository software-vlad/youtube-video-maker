
"""
atelier_quant_suite.py — ATELIER QUANT (2040 Light Editorial "Matisse on Steroids")
Complete Single-File Trading Video UI/UX, Chart, Code Viz, Storytelling & MP4 Engine.

Requirements:
    pip install opencv-python numpy pillow scipy

Run full example (downloads Google Fonts if online + renders storyboards, alpha PNGs & MP4s):
    python atelier_quant_suite.py

Fast preview run (lower FPS / shorter clips):
    python atelier_quant_suite.py --quick
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import re
import textwrap
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.interpolate import make_interp_spline

RESAMPLE_LANCZOS = getattr(Image, "Resampling", Image).LANCZOS
RESAMPLE_BICUBIC = getattr(Image, "Resampling", Image).BICUBIC


# ==============================================================================
# 1. COLOR PALETTE — "MATISSE ON STEROIDS" LIGHT EDITORIAL
# ==============================================================================

PALETTE: Dict[str, str] = {
    # Tactile Paper Surfaces (Strict Light Mode — Zero Dark/Crypto Sludge)
    "cream":          "#FBF7F0",
    "ivory":          "#F5F0E6",
    "mint_paper":     "#F1F7F4",
    "sky_paper":      "#F3F7FD",
    "news_paper":     "#F7F4EB",
    "white":          "#FFFFFF",
    "card_warm":      "#FFFDF9",
    "surface_soft":   "#F6F4EF",

    # Editorial Ink Hierarchy
    "ink":            "#161922",
    "slate":          "#475066",
    "muted":          "#828DA3",
    "hairline":       "#E5E0D5",
    "hairline_cool":  "#DCE4F0",

    # Matisse Saturated Accents
    "cobalt":         "#1E5EFF",
    "coral":          "#FF4336",
    "emerald":        "#00B87C",
    "marigold":       "#FFB800",
    "violet":         "#8B3DFF",
    "tangerine":      "#FF7A1A",
    "cerulean":       "#00A8C6",
    "rose":           "#FF4F9A",

    # Soft Pastel Tints
    "tint_cobalt":    "#E7EEFF",
    "tint_coral":     "#FFE8E6",
    "tint_emerald":   "#E0F8EF",
    "tint_marigold":  "#FFF4D4",
    "tint_violet":    "#F1E8FF",
    "tint_tangerine": "#FFEDE0",
    "tint_cerulean":  "#E0F6FA",
    "tint_rose":      "#FFE8F3",
}


def col(name_or_hex: str) -> str:
    return PALETTE.get(name_or_hex, name_or_hex)


def hex_to_rgb(h: str) -> Tuple[int, int, int]:
    h = col(h).lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def hex_to_bgr(h: str) -> Tuple[int, int, int]:
    r, g, b = hex_to_rgb(h)
    return (b, g, r)


def hex_to_rgba(h: str, alpha: int = 255) -> Tuple[int, int, int, int]:
    r, g, b = hex_to_rgb(h)
    return (r, g, b, int(max(0, min(255, alpha))))


def hex_to_bgra(h: str, alpha: int = 255) -> Tuple[int, int, int, int]:
    b, g, r = hex_to_bgr(h)
    return (b, g, r, int(max(0, min(255, alpha))))


def lerp_rgb(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t = clamp01(t)
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


# ==============================================================================
# 2. MOTION PHYSICS & EASING ENGINE
# ==============================================================================

def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else float(x))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def ease_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 3


def ease_out_expo(t: float) -> float:
    t = clamp01(t)
    return 1.0 if t >= 1.0 else 1.0 - (2.0 ** (-10.0 * t))


def ease_in_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 4 * t * t * t if t < 0.5 else 1.0 - ((-2 * t + 2) ** 3) / 2.0


def ease_out_back(t: float, s: float = 1.70158) -> float:
    t = clamp01(t)
    t1 = t - 1.0
    return 1.0 + (s + 1.0) * (t1 ** 3) + s * (t1 ** 2)


def spring_overshoot(t: float, decay: float = 6.0, freq: float = 2.6) -> float:
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    val = 1.0 - math.exp(-decay * t) * math.cos(freq * math.pi * t)
    end_val = 1.0 - math.exp(-decay) * math.cos(freq * math.pi)
    return val / end_val if abs(end_val) > 1e-6 else val


def stagger(t: float, index: int, total: int, span: float = 0.42) -> float:
    if total <= 1:
        return clamp01(t / max(span, 1e-5))
    start = (1.0 - span) * (index / (total - 1))
    return clamp01((t - start) / max(span, 1e-5))


def idle_wave(t: float, speed: float = 1.0, phase: float = 0.0) -> float:
    return math.sin(2.0 * math.pi * (t * speed + phase))


# ==============================================================================
# 3. FONT SUITE — 18 CURATED GOOGLE FONTS + CSS2 API DOWNLOADER + FALLBACKS
# ==============================================================================

GOOGLE_FONTS_MANIFEST: Dict[str, Dict[str, str]] = {
    "display_sans":    {"family": "Plus Jakarta Sans",   "weights": "700;800",     "cat": "Geometric Display"},
    "editorial_syne":  {"family": "Syne",                "weights": "700;800",     "cat": "Avant-Garde Header"},
    "quant_display":   {"family": "Space Grotesk",       "weights": "600;700",     "cat": "Quant Tech Display"},
    "bricolage":       {"family": "Bricolage Grotesque", "weights": "700;800",     "cat": "Editorial Grotesque"},
    "serif_display":   {"family": "Fraunces",            "weights": "700;800",     "cat": "Expressive Serif"},
    "serif_editorial": {"family": "Playfair Display",    "weights": "700",         "cat": "Financial Press"},
    "serif_italic":    {"family": "Instrument Serif",    "weights": "400",         "cat": "Editorial Italic"},
    "condensed":       {"family": "Bebas Neue",          "weights": "400",         "cat": "Poster Condensed"},
    "anton_hook":      {"family": "Anton",               "weights": "400",         "cat": "Thumbnail Impact"},
    "ui_rounded":      {"family": "Outfit",              "weights": "600;700",     "cat": "Spatial UI"},
    "body":            {"family": "Inter",               "weights": "400;600;700", "cat": "Clean UI Body"},
    "body_warm":       {"family": "DM Sans",             "weights": "500;700",     "cat": "Warm Subtitles"},
    "mono_code":       {"family": "JetBrains Mono",      "weights": "500;700",     "cat": "Quant Code IDE"},
    "mono_lig":        {"family": "Fira Code",           "weights": "500;700",     "cat": "Code Ligature"},
    "mono_tabular":    {"family": "IBM Plex Mono",       "weights": "500;700",     "cat": "Tabular Numbers"},
    "mono_editorial":  {"family": "Space Mono",          "weights": "700",         "cat": "Editorial Mono"},
    "handwritten":     {"family": "Caveat",              "weights": "700",         "cat": "Chart Margin Note"},
    "marker":          {"family": "Architects Daughter", "weights": "400",         "cat": "Sticky Callout"},
}

SYSTEM_FALLBACKS: Dict[str, List[str]] = {
    "display_sans": [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ],
    "editorial_syne": [
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Futura.ttc",
        "C:/Windows/Fonts/arialbd.ttf",
    ],
    "quant_display": [
        "/usr/share/fonts/opentype/tlwg/Loma-Bold.otf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "C:/Windows/Fonts/segoeuib.ttf",
    ],
    "bricolage": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ],
    "serif_display": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
        "C:/Windows/Fonts/georgiab.ttf",
    ],
    "serif_editorial": [
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf",
        "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
        "C:/Windows/Fonts/georgiab.ttf",
    ],
    "serif_italic": [
        "/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSerifBoldItalic.ttf",
        "/System/Library/Fonts/Supplemental/Georgia Italic.ttf",
        "C:/Windows/Fonts/georgiai.ttf",
    ],
    "condensed": [
        "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Impact.ttf",
        "C:/Windows/Fonts/impact.ttf",
    ],
    "anton_hook": [
        "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/System/Library/Fonts/Supplemental/Impact.ttf",
        "C:/Windows/Fonts/impact.ttf",
    ],
    "ui_rounded": [
        "/usr/share/fonts/opentype/tlwg/Loma-Bold.otf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Trebuchet MS Bold.ttf",
        "C:/Windows/Fonts/trebucbd.ttf",
    ],
    "body": [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ],
    "body_bold": [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ],
    "body_warm": [
        "/usr/share/fonts/opentype/tlwg/Loma.otf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ],
    "mono_code": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "C:/Windows/Fonts/consolab.ttf",
    ],
    "mono_code_reg": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "C:/Windows/Fonts/consola.ttf",
    ],
    "mono_lig": [
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "C:/Windows/Fonts/consolab.ttf",
    ],
    "mono_tabular": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "C:/Windows/Fonts/consolab.ttf",
    ],
    "mono_editorial": [
        "/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "C:/Windows/Fonts/courbd.ttf",
    ],
    "handwritten": [
        "/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansOblique.ttf",
        "/System/Library/Fonts/Supplemental/ChalkboardSE.ttc",
        "C:/Windows/Fonts/segoeprb.ttf",
    ],
    "marker": [
        "/usr/share/fonts/truetype/freefont/FreeSansBoldOblique.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
        "C:/Windows/Fonts/comicbd.ttf",
    ],
}


class FontSuite:
    def __init__(self, font_dir: str = "./atelier_fonts", auto_download: bool = False):
        self.font_dir = font_dir
        self.resolved_paths: Dict[str, str] = {}
        self.is_google_font: Dict[str, bool] = {}
        if auto_download:
            self.download_google_fonts()
        self._scan_fonts()

    def download_google_fonts(self, timeout: float = 4.0) -> Dict[str, str]:
        """Fetch all 18 curated Google Fonts (.ttf) locally via Google Fonts CSS2 API."""
        os.makedirs(self.font_dir, exist_ok=True)
        downloaded: Dict[str, str] = {}
        headers = {"User-Agent": "Mozilla/4.0 (compatible; MSIE 8.0; Windows NT 6.1)"}
        consecutive_failures = 0

        for role, spec in GOOGLE_FONTS_MANIFEST.items():
            fam = spec["family"].replace(" ", "+")
            weights = spec["weights"]
            css_url = f"https://fonts.googleapis.com/css2?family={fam}:wght@{weights}&display=swap"
            out_path = os.path.join(self.font_dir, f"{role}_{spec['family'].replace(' ', '')}.ttf")
            if os.path.exists(out_path) and os.path.getsize(out_path) > 8000:
                downloaded[role] = out_path
                consecutive_failures = 0
                continue
            if consecutive_failures >= 2:
                # Offline or blocked network — fail fast and use system fallbacks
                continue
            try:
                req = urllib.request.Request(css_url, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    css = resp.read().decode("utf-8", errors="ignore")
                urls = re.findall(r"url\((https://[^)]+\.ttf)\)", css)
                if urls:
                    pick_url = (
                        urls[-1]
                        if any(k in role for k in ("display", "bold", "syne", "condensed", "hook", "bricolage"))
                        else urls[0]
                    )
                    font_req = urllib.request.Request(pick_url, headers=headers)
                    with urllib.request.urlopen(font_req, timeout=timeout) as fresp:
                        data = fresp.read()
                    if len(data) > 4000:
                        with open(out_path, "wb") as f:
                            f.write(data)
                        downloaded[role] = out_path
                        consecutive_failures = 0
            except Exception:
                consecutive_failures += 1

        self._scan_fonts()
        return downloaded

    def _scan_fonts(self):
        self.resolved_paths.clear()
        self.is_google_font.clear()
        if os.path.isdir(self.font_dir):
            for role in GOOGLE_FONTS_MANIFEST:
                matches = glob.glob(os.path.join(self.font_dir, f"{role}_*.ttf"))
                if matches:
                    self.resolved_paths[role] = matches[0]
                    self.is_google_font[role] = True

        all_roles = set(GOOGLE_FONTS_MANIFEST.keys()) | set(SYSTEM_FALLBACKS.keys())
        generic_cands = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/arial.ttf",
        ]
        for role in all_roles:
            if role not in self.resolved_paths:
                for cand in SYSTEM_FALLBACKS.get(role, []):
                    if os.path.exists(cand):
                        self.resolved_paths[role] = cand
                        self.is_google_font[role] = False
                        break
            if role not in self.resolved_paths:
                for cand in generic_cands:
                    if os.path.exists(cand):
                        self.resolved_paths[role] = cand
                        self.is_google_font[role] = False
                        break
        self.get.cache_clear()

    @lru_cache(maxsize=512)
    def get(self, role: str, size: int) -> ImageFont.FreeTypeFont:
        path = self.resolved_paths.get(role) or self.resolved_paths.get("body_bold")
        size = max(8, int(round(size)))
        if path and os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()


FONTS = FontSuite(auto_download=False)


# ==============================================================================
# 4. COMPOSITING, SHADOWS, TYPOGRAPHY & CRISP VECTOR PRIMITIVES
# ==============================================================================

def pil_rgba_to_bgra(img: Image.Image) -> np.ndarray:
    arr = np.array(img.convert("RGBA"), dtype=np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)


def bgra_to_pil_rgba(arr: np.ndarray) -> Image.Image:
    rgba = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA)
    return Image.fromarray(rgba, mode="RGBA")


def bgr_to_pil_rgb(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB), mode="RGB")


def alpha_composite_bgra(dst: np.ndarray, src_bgra: np.ndarray, x: int = 0, y: int = 0) -> np.ndarray:
    """Alpha-blend a BGRA overlay onto BGR or BGRA dst at integer offset (x, y)."""
    dh, dw = dst.shape[:2]
    sh, sw = src_bgra.shape[:2]

    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(dw, x + sw)
    y1 = min(dh, y + sh)
    if x1 <= x0 or y1 <= y0:
        return dst

    sx0 = x0 - x
    sy0 = y0 - y
    sx1 = sx0 + (x1 - x0)
    sy1 = sy0 + (y1 - y0)

    src_crop = src_bgra[sy0:sy1, sx0:sx1]
    alpha = (src_crop[:, :, 3:4].astype(np.float32)) / 255.0

    if dst.shape[2] == 3:
        dst_crop = dst[y0:y1, x0:x1].astype(np.float32)
        blended = src_crop[:, :, :3].astype(np.float32) * alpha + dst_crop * (1.0 - alpha)
        dst[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)
    else:
        dst_crop = dst[y0:y1, x0:x1].astype(np.float32)
        dst_a = dst_crop[:, :, 3:4] / 255.0
        out_a = alpha + dst_a * (1.0 - alpha)
        safe_a = np.maximum(out_a, 1e-6)
        out_rgb = (
            src_crop[:, :, :3].astype(np.float32) * alpha
            + dst_crop[:, :, :3] * dst_a * (1.0 - alpha)
        ) / safe_a
        dst[y0:y1, x0:x1, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
        dst[y0:y1, x0:x1, 3:4] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)
    return dst


def create_elevated_card_canvas(
    w: int,
    h: int,
    radius: int = 24,
    fill_hex: str = "white",
    fill_alpha: int = 250,
    border_hex: str = "hairline",
    border_width: int = 2,
    shadow_pad: int = 28,
    accent_bar_hex: Optional[str] = None,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    Create a BGRA buffer of size (w + 2*shadow_pad, h + 2*shadow_pad) with:
    - Dual-layer warm ambient Gaussian shadow
    - 2x supersampled crisp anti-aliased rounded card body
    - Subtle inner top specular highlight
    - Optional top saturated Matisse accent stripe
    """
    tw, th = w + 2 * shadow_pad, h + 2 * shadow_pad
    x0, y0, x1, y1 = shadow_pad, shadow_pad, shadow_pad + w, shadow_pad + h

    sh1 = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    d1 = ImageDraw.Draw(sh1)
    d1.rounded_rectangle([x0, y0 + 11, x1, y1 + 11], radius=radius, fill=(20, 26, 48, 32))
    sh1 = sh1.filter(ImageFilter.GaussianBlur(radius=15))

    sh2 = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    d2 = ImageDraw.Draw(sh2)
    d2.rounded_rectangle([x0, y0 + 3, x1, y1 + 3], radius=radius, fill=(20, 26, 48, 22))
    sh2 = sh2.filter(ImageFilter.GaussianBlur(radius=4))

    base = Image.alpha_composite(sh1, sh2)

    s = 2
    card_hi = Image.new("RGBA", (tw * s, th * s), (0, 0, 0, 0))
    dc = ImageDraw.Draw(card_hi)
    dc.rounded_rectangle(
        [x0 * s, y0 * s, x1 * s, y1 * s],
        radius=radius * s,
        fill=hex_to_rgba(fill_hex, fill_alpha),
        outline=hex_to_rgba(border_hex, 255),
        width=max(1, border_width * s),
    )
    dc.rounded_rectangle(
        [(x0 + 2) * s, (y0 + 2) * s, (x1 - 2) * s, (y1 - 2) * s],
        radius=max(4, (radius - 2) * s),
        outline=(255, 255, 255, 200),
        width=s,
    )
    if accent_bar_hex:
        bar_mask = Image.new("L", (tw * s, th * s), 0)
        dm = ImageDraw.Draw(bar_mask)
        dm.rounded_rectangle([x0 * s, y0 * s, x1 * s, y1 * s], radius=radius * s, fill=255)
        stripe = Image.new("RGBA", (tw * s, th * s), (0, 0, 0, 0))
        ds = ImageDraw.Draw(stripe)
        ds.rectangle([x0 * s, y0 * s, x1 * s, (y0 + 6) * s], fill=hex_to_rgba(accent_bar_hex, 255))
        stripe.putalpha(Image.composite(stripe.getchannel("A"), Image.new("L", (tw * s, th * s), 0), bar_mask))
        card_hi = Image.alpha_composite(card_hi, stripe)

    card_lo = card_hi.resize((tw, th), RESAMPLE_LANCZOS)
    final_pil = Image.alpha_composite(base, card_lo)
    bgra = pil_rgba_to_bgra(final_pil)
    return bgra, (x0, y0, w, h)


def text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> Tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return (bbox[2] - bbox[0], bbox[3] - bbox[1])


def text_advance(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> float:
    try:
        return float(draw.textlength(text, font=font))
    except AttributeError:
        bbox = draw.textbbox((0, 0), text, font=font)
        return float(bbox[2] - bbox[0])


def draw_text_optically_centered_y(
    draw: ImageDraw.ImageDraw,
    x: float,
    cy: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill_rgba: Tuple[int, int, int, int],
    align_right: bool = False,
    align_center: bool = False,
):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    if align_center:
        tx = x - tw * 0.5 - bbox[0]
    elif align_right:
        tx = x - tw - bbox[0]
    else:
        tx = x - bbox[0]
    ty = cy - th * 0.5 - bbox[1]
    draw.text((tx, ty), text, font=font, fill=fill_rgba)


def draw_vector_icon(
    draw: ImageDraw.ImageDraw,
    icon: str,
    cx: float,
    cy: float,
    size: float,
    color_rgba: Tuple[int, int, int, int],
):
    """Draw razor-sharp geometric vector icons (no missing Unicode glyphs ever)."""
    r = size * 0.5
    if icon == "up":
        pts = [(cx, cy - r * 0.85), (cx + r * 0.9, cy + r * 0.7), (cx - r * 0.9, cy + r * 0.7)]
        draw.polygon(pts, fill=color_rgba)
    elif icon == "down":
        pts = [(cx, cy + r * 0.85), (cx + r * 0.9, cy - r * 0.7), (cx - r * 0.9, cy - r * 0.7)]
        draw.polygon(pts, fill=color_rgba)
    elif icon == "dot":
        draw.ellipse([cx - r * 0.55, cy - r * 0.55, cx + r * 0.55, cy + r * 0.55], fill=color_rgba)
    elif icon == "check":
        w = max(2, int(round(size * 0.19)))
        pts = [(cx - r * 0.68, cy + r * 0.05), (cx - r * 0.12, cy + r * 0.58), (cx + r * 0.75, cy - r * 0.52)]
        draw.line(pts, fill=color_rgba, width=w, joint="curve")
    elif icon == "bolt":
        pts = [
            (cx + r * 0.15, cy - r * 0.95),
            (cx - r * 0.55, cy + r * 0.08),
            (cx + r * 0.02, cy + r * 0.08),
            (cx - r * 0.22, cy + r * 0.95),
            (cx + r * 0.62, cy - r * 0.15),
            (cx + r * 0.04, cy - r * 0.15),
        ]
        draw.polygon(pts, fill=color_rgba)
    elif icon == "star":
        pts = []
        for i in range(10):
            ang = -math.pi / 2 + i * math.pi / 5
            rad = r if i % 2 == 0 else r * 0.44
            pts.append((cx + math.cos(ang) * rad, cy + math.sin(ang) * rad))
        draw.polygon(pts, fill=color_rgba)
    elif icon == "arrow_r":
        w = max(2, int(round(size * 0.16)))
        draw.line([(cx - r * 0.75, cy), (cx + r * 0.52, cy)], fill=color_rgba, width=w)
        draw.polygon([(cx + r * 0.85, cy), (cx + r * 0.18, cy - r * 0.52), (cx + r * 0.18, cy + r * 0.52)], fill=color_rgba)
    elif icon == "target":
        w = max(2, int(round(size * 0.14)))
        draw.ellipse([cx - r * 0.85, cy - r * 0.85, cx + r * 0.85, cy + r * 0.85], outline=color_rgba, width=w)
        draw.ellipse([cx - r * 0.35, cy - r * 0.35, cx + r * 0.35, cy + r * 0.35], fill=color_rgba)
    elif icon == "code":
        w = max(2, int(round(size * 0.15)))
        draw.line([(cx - r * 0.28, cy - r * 0.55), (cx - r * 0.82, cy), (cx - r * 0.28, cy + r * 0.55)], fill=color_rgba, width=w)
        draw.line([(cx + r * 0.28, cy - r * 0.55), (cx + r * 0.82, cy), (cx + r * 0.28, cy + r * 0.55)], fill=color_rgba, width=w)
    elif icon == "play":
        pts = [(cx - r * 0.45, cy - r * 0.72), (cx + r * 0.75, cy), (cx - r * 0.45, cy + r * 0.72)]
        draw.polygon(pts, fill=color_rgba)


def draw_pill(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    label: str,
    font: ImageFont.FreeTypeFont,
    bg_hex: str,
    fg_hex: str,
    border_hex: Optional[str] = None,
    pad_x: int = 12,
    pad_y: int = 6,
    icon: Optional[str] = None,
    alpha: int = 255,
) -> Tuple[int, int]:
    """Draw an optically centered rounded capsule badge with optional vector icon."""
    bbox = draw.textbbox((0, 0), label, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    fsize = getattr(font, "size", 14)
    icon_w = int(fsize * 0.85) + 6 if icon else 0
    pw = int(round(tw + pad_x * 2 + icon_w))
    ph = int(round(max(th, fsize * 0.92) + pad_y * 2))
    draw.rounded_rectangle(
        [x, y, x + pw, y + ph],
        radius=ph // 2,
        fill=hex_to_rgba(bg_hex, alpha),
        outline=hex_to_rgba(border_hex, alpha) if border_hex else None,
        width=2 if border_hex else 0,
    )
    tx = x + pad_x
    cy = y + ph * 0.5
    if icon:
        draw_vector_icon(draw, icon, tx + fsize * 0.40, cy, fsize * 0.68, hex_to_rgba(fg_hex, alpha))
        tx += icon_w
    draw_text_optically_centered_y(draw, tx, cy, label, font, hex_to_rgba(fg_hex, alpha))
    return (pw, ph)


def smooth_spline_points(xs: np.ndarray, ys: np.ndarray, n_out: int = 240) -> Tuple[np.ndarray, np.ndarray]:
    if len(xs) < 4:
        return xs, ys
    x_new = np.linspace(xs[0], xs[-1], n_out)
    spl = make_interp_spline(xs, ys, k=min(3, len(xs) - 1))
    y_new = spl(x_new)
    return x_new, y_new


def draw_bezier_arrow_pil(
    draw: ImageDraw.ImageDraw,
    p0: Tuple[float, float],
    p1_ctrl: Tuple[float, float],
    p2: Tuple[float, float],
    progress: float,
    color_hex: str = "coral",
    width: int = 4,
    head_size: float = 14.0,
    alpha: int = 255,
):
    p = clamp01(progress)
    if p <= 0.02:
        return
    n = 64
    ts = np.linspace(0.0, p, max(6, int(n * p)))
    pts = []
    for t in ts:
        u = 1.0 - t
        x = u * u * p0[0] + 2 * u * t * p1_ctrl[0] + t * t * p2[0]
        y = u * u * p0[1] + 2 * u * t * p1_ctrl[1] + t * t * p2[1]
        pts.append((x, y))
    rgba = hex_to_rgba(color_hex, alpha)
    draw.line(pts, fill=rgba, width=width, joint="curve")
    if p > 0.25 and len(pts) >= 2:
        tip = pts[-1]
        prev = pts[-2]
        ang = math.atan2(tip[1] - prev[1], tip[0] - prev[0])
        hs = head_size * ease_out_back(clamp01((p - 0.25) / 0.35))
        left = (tip[0] - hs * math.cos(ang - 0.52), tip[1] - hs * math.sin(ang - 0.52))
        right = (tip[0] - hs * math.cos(ang + 0.52), tip[1] - hs * math.sin(ang + 0.52))
        draw.line([left, tip, right], fill=rgba, width=width, joint="curve")


# ==============================================================================
# 5. ALWAYS-ALIVE ANIMATED LIGHT BACKGROUNDS (6 TACTILE CANVASES)
# ==============================================================================

@lru_cache(maxsize=12)
def _paper_grain_field(w: int, h: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.normal(0.0, 2.3, (max(1, h // 2), max(1, w // 2))).astype(np.float32)
    grain = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return grain[:, :, None]


def render_background(style: str, w: int, h: int, t: float = 0.0) -> np.ndarray:
    """
    Generate an always-alive light editorial paper/texture background (BGR uint8).
    styles: "notebook", "banknote", "matisse", "architect", "halftone", "broadsheet"
    """
    style = style.lower()
    if style == "notebook":
        return _bg_notebook(w, h, t)
    elif style == "banknote":
        return _bg_banknote(w, h, t)
    elif style == "matisse":
        return _bg_matisse(w, h, t)
    elif style == "halftone":
        return _bg_halftone(w, h, t)
    elif style == "broadsheet":
        return _bg_broadsheet(w, h, t)
    else:
        return _bg_architect(w, h, t)


def _apply_sunbeam_and_grain(canvas_f: np.ndarray, t: float, beam_bgr: Tuple[float, float, float]) -> np.ndarray:
    h, w = canvas_f.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = w * (0.28 + 0.14 * math.sin(t * 1.1))
    cy = h * (0.22 + 0.08 * math.cos(t * 0.9))
    dist2 = ((xx - cx) / (w * 0.62)) ** 2 + ((yy - cy) / (h * 0.62)) ** 2
    glow = np.exp(-dist2 * 1.8)[:, :, None]
    canvas_f = canvas_f + glow * np.array(beam_bgr, dtype=np.float32)
    grain = _paper_grain_field(w, h)
    canvas_f = canvas_f + grain
    return np.clip(canvas_f, 0, 255).astype(np.uint8)


def _bg_notebook(w: int, h: int, t: float) -> np.ndarray:
    base_bgr = np.array(hex_to_bgr("ivory"), dtype=np.float32)
    canvas = np.tile(base_bgr, (h, w, 1))

    step = 36
    dx = (t * 28.0) % step
    dy = (t * 14.0) % step

    rule_col = hex_to_bgr("#DAE5F2")
    y_pos = dy
    while y_pos < h:
        iy = int(round(y_pos))
        cv2.line(canvas, (0, iy), (w, iy), rule_col, 1, cv2.LINE_AA)
        y_pos += step

    mx = int(w * 0.075)
    margin_col = hex_to_bgr("#F4C1BD")
    cv2.line(canvas, (mx, 0), (mx, h), margin_col, 2, cv2.LINE_AA)
    cv2.line(canvas, (mx + 6, 0), (mx + 6, h), margin_col, 1, cv2.LINE_AA)

    dot_col = hex_to_bgr("#C4D1E3")
    xs = np.arange(dx, w, step).astype(int)
    ys = np.arange(dy, h, step).astype(int)
    for y in ys:
        for x in xs:
            if abs(x - mx) > 16:
                canvas[max(0, y - 1):min(h, y + 2), max(0, x - 1):min(w, x + 2)] = dot_col

    hole_col = hex_to_bgr("#E4DFD5")
    for frac in (0.18, 0.50, 0.82):
        hy = int(h * frac)
        hx = int(mx * 0.48)
        cv2.circle(canvas, (hx, hy), 13, hole_col, -1, cv2.LINE_AA)
        cv2.circle(canvas, (hx, hy), 13, hex_to_bgr("#D4CEC2"), 2, cv2.LINE_AA)

    return _apply_sunbeam_and_grain(canvas, t, (6.0, 9.0, 12.0))


def _bg_banknote(w: int, h: int, t: float) -> np.ndarray:
    base_bgr = np.array(hex_to_bgr("mint_paper"), dtype=np.float32)
    canvas = np.tile(base_bgr, (h, w, 1))

    xs = np.linspace(0, w - 1, max(120, w // 2), dtype=np.float32)
    wave_col_a = hex_to_bgr("#CAE1D4")
    wave_col_b = hex_to_bgr("#DFDFC6")
    phase = t * 2.0 * math.pi
    for i in range(18):
        y_base = (i / 17.0) * h
        amp1 = 16.0 + 6.0 * math.sin(i * 0.6 + phase * 0.4)
        amp2 = 9.0
        ys = (
            y_base
            + amp1 * np.sin(xs * 0.011 + i * 0.45 + phase * 0.35)
            + amp2 * np.cos(xs * 0.029 - i * 0.8 - phase * 0.5)
        )
        pts = np.stack([xs * (w / xs[-1]), ys], axis=1).astype(np.int32).reshape(-1, 1, 2)
        c = wave_col_a if i % 2 == 0 else wave_col_b
        cv2.polylines(canvas, [pts], False, c, 1, cv2.LINE_AA)

    def draw_rosette(cx: int, cy: int, rad: float, rot: float, ring_col):
        thetas = np.linspace(0, 2 * np.pi, 360)
        for lobes, scale in [(12, 1.0), (8, 0.72), (16, 0.46)]:
            r_curve = rad * scale * (0.82 + 0.18 * np.cos(lobes * (thetas + rot)))
            px = cx + r_curve * np.cos(thetas)
            py = cy + r_curve * np.sin(thetas)
            pts = np.stack([px, py], axis=1).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], True, ring_col, 1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), int(rad * 0.28), ring_col, 1, cv2.LINE_AA)

    rosette_col = hex_to_bgr("#BED8CA")
    draw_rosette(int(w * 0.88), int(h * 0.18), min(w, h) * 0.21, t * 0.35, rosette_col)
    draw_rosette(int(w * 0.11), int(h * 0.84), min(w, h) * 0.17, -t * 0.28, rosette_col)

    pad = 18
    border_col = hex_to_bgr("#C4DCD0")
    cv2.rectangle(canvas, (pad, pad), (w - pad, h - pad), border_col, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (pad + 6, pad + 6), (w - pad - 6, h - pad - 6), border_col, 1, cv2.LINE_AA)
    for tx in range(pad + 18, w - pad - 18, 28):
        cv2.line(canvas, (tx, pad), (tx, pad + 6), border_col, 1, cv2.LINE_AA)
        cv2.line(canvas, (tx, h - pad - 6), (tx, h - pad), border_col, 1, cv2.LINE_AA)

    pil = bgr_to_pil_rgb(np.clip(canvas, 0, 255).astype(np.uint8)).convert("RGBA")
    d = ImageDraw.Draw(pil)
    f_wm = FONTS.get("mono_tabular", max(11, int(min(w, h) * 0.020)))
    d.text((pad + 18, pad + 14), "SERIES 2040  //  ATELIER RESERVE LEDGER  //  100",
           font=f_wm, fill=hex_to_rgba("#9EBEB0", 180))
    arr = cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR).astype(np.float32)
    return _apply_sunbeam_and_grain(arr, t, (8.0, 11.0, 7.0))


def _organic_blob_pts(cx: float, cy: float, rx: float, ry: float, rot: float, phase: float, n: int = 80) -> List[Tuple[float, float]]:
    pts = []
    cr, sr = math.cos(rot), math.sin(rot)
    for i in range(n):
        a = (i / n) * 2.0 * math.pi
        r_mod = 1.0 + 0.16 * math.sin(3 * a + phase) + 0.09 * math.cos(2 * a - phase * 0.7)
        lx = rx * r_mod * math.cos(a)
        ly = ry * r_mod * math.sin(a)
        pts.append((cx + lx * cr - ly * sr, cy + lx * sr + ly * cr))
    return pts


def _bg_matisse(w: int, h: int, t: float) -> np.ndarray:
    """Warm cream paper with smooth organic Matisse scissor-cut shapes & subtle paper shadow."""
    pil = Image.new("RGBA", (w, h), hex_to_rgba("cream", 255))
    dx = math.sin(t * 1.4) * w * 0.025
    dy = math.cos(t * 1.1) * h * 0.025

    cutouts = [
        (_organic_blob_pts(w * 0.08 + dx, h * 0.14 + dy, w * 0.18, h * 0.24, 0.35, t * 1.2), "#CFE0FF"),
        (_organic_blob_pts(w * 0.88 - dx * 0.8, h * 0.17 + dy * 0.7, min(w, h) * 0.20, min(w, h) * 0.19, -0.2, t * 0.9), "#FFEBB0"),
        (_organic_blob_pts(w * 0.82 + dx * 0.5, h * 0.88 - dy * 0.6, w * 0.23, h * 0.19, -0.15, t * 1.3 + 1.0), "#FFD7D3"),
        (_organic_blob_pts(w * 0.14 - dx * 0.4, h * 0.86 + dy * 0.5, w * 0.15, h * 0.17, 0.55, t * 1.1 + 2.2), "#C9F2E3"),
        (_organic_blob_pts(w * 0.48 + dx * 0.6, h * 0.05 + dy * 0.5, w * 0.05, h * 0.06, 0.1, t * 1.6), "#E7D7FF"),
    ]

    sh_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ds = ImageDraw.Draw(sh_layer)
    for pts, _ in cutouts:
        shifted = [(px + 4, py + 7) for px, py in pts]
        ds.polygon(shifted, fill=(30, 35, 55, 18))
    sh_layer = sh_layer.filter(ImageFilter.GaussianBlur(radius=9))
    pil = Image.alpha_composite(pil, sh_layer)

    shape_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(shape_layer)
    for pts, fill_h in cutouts:
        d.polygon(pts, fill=hex_to_rgba(fill_h, 255))
    pil = Image.alpha_composite(pil, shape_layer)

    arr = cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR).astype(np.float32)
    return _apply_sunbeam_and_grain(arr, t, (7.0, 9.0, 11.0))


def _bg_architect(w: int, h: int, t: float) -> np.ndarray:
    base_bgr = np.array(hex_to_bgr("sky_paper"), dtype=np.float32)
    canvas = np.tile(base_bgr, (h, w, 1))

    minor = 32
    major = minor * 4
    ox = (t * 20.0) % major
    oy = (t * 10.0) % major
    c_min = hex_to_bgr("#E5ECF6")
    c_maj = hex_to_bgr("#D0DCEF")

    x = ox % minor
    while x < w:
        ix = int(round(x))
        is_maj = abs((x - ox) % major) < 1.5
        cv2.line(canvas, (ix, 0), (ix, h), c_maj if is_maj else c_min, 1, cv2.LINE_AA)
        x += minor

    y = oy % minor
    while y < h:
        iy = int(round(y))
        is_maj = abs((y - oy) % major) < 1.5
        cv2.line(canvas, (0, iy), (w, iy), c_maj if is_maj else c_min, 1, cv2.LINE_AA)
        y += minor

    cross_col = hex_to_bgr("#A3B5D4")
    for fx, fy in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]:
        cx = int(w * fx + ox * 0.25)
        cy = int(h * fy + oy * 0.25)
        cv2.line(canvas, (cx - 8, cy), (cx + 8, cy), cross_col, 2, cv2.LINE_AA)
        cv2.line(canvas, (cx, cy - 8), (cx, cy + 8), cross_col, 2, cv2.LINE_AA)

    return _apply_sunbeam_and_grain(canvas, t, (11.0, 8.0, 5.0))


def _bg_halftone(w: int, h: int, t: float) -> np.ndarray:
    """Warm gallery canvas with gentle animated Matisse-colored halftone ripple dots."""
    base_bgr = np.array(hex_to_bgr("cream"), dtype=np.float32)
    canvas = np.tile(base_bgr, (h, w, 1))
    step = 42
    dot_colors = [hex_to_bgr("#CBD9F8"), hex_to_bgr("#FBE1AF"), hex_to_bgr("#C2ECDD"), hex_to_bgr("#FAD2CE")]
    for iy, y in enumerate(range(step // 2, h, step)):
        for ix, x in enumerate(range(step // 2, w, step)):
            wave = 0.5 + 0.5 * math.sin(x * 0.008 + y * 0.006 - t * 2.4)
            rad = int(round(2.0 + 3.2 * wave))
            c = dot_colors[(ix + iy) % len(dot_colors)]
            cv2.circle(canvas, (x, y), rad, c, -1, cv2.LINE_AA)
    return _apply_sunbeam_and_grain(canvas, t, (8.0, 9.0, 10.0))


def _bg_broadsheet(w: int, h: int, t: float) -> np.ndarray:
    """Financial broadsheet / editorial press paper with subtle drifting columns & peach tint."""
    base_bgr = np.array(hex_to_bgr("news_paper"), dtype=np.float32)
    canvas = np.tile(base_bgr, (h, w, 1))
    cols = 6
    col_w = w / cols
    rule_c = hex_to_bgr("#E4DEC9")
    for c in range(1, cols):
        cx = int(round(c * col_w))
        cv2.line(canvas, (cx, 36), (cx, h - 36), rule_c, 1, cv2.LINE_AA)
    cv2.line(canvas, (28, 28), (w - 28, 28), hex_to_bgr("#C9C0A6"), 2, cv2.LINE_AA)
    cv2.line(canvas, (28, 34), (w - 28, 34), rule_c, 1, cv2.LINE_AA)
    cv2.line(canvas, (28, h - 28), (w - 28, h - 28), hex_to_bgr("#C9C0A6"), 2, cv2.LINE_AA)
    xs = np.linspace(40, w - 40, 180, dtype=np.float32)
    ys = h * 0.78 + 26.0 * np.sin(xs * 0.015 - t * 2.6) - (xs - 40) * 0.04
    pts = np.stack([xs, ys], axis=1).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [pts], False, hex_to_bgr("#E3DCC7"), 2, cv2.LINE_AA)
    return _apply_sunbeam_and_grain(canvas, t, (7.0, 9.0, 13.0))


# ==============================================================================
# 6. CHART & MARKET VISUALIZATION COMPONENTS (9 ANIMATED CARDS)
# ==============================================================================

def generate_demo_ohlcv(n: int = 34, seed: int = 11) -> Dict[str, np.ndarray]:
    """Generate realistic trending/pullback OHLCV candles with textbook breakout & clean exit peak."""
    rng = np.random.default_rng(seed)
    closes = [118.0]
    for i in range(1, n):
        if i < 10:
            drift = 0.55
        elif i < 16:
            drift = -0.82
        elif i < 29:
            drift = 1.18
        elif i == 29:
            drift = 1.65
        else:
            drift = -0.55
        closes.append(closes[-1] + drift + rng.normal(0, 0.85))
    closes = np.array(closes, dtype=np.float32)
    opens = np.roll(closes, 1)
    opens[0] = closes[0] - 0.8
    bodies = np.abs(closes - opens)
    highs = np.maximum(opens, closes) + rng.uniform(0.35, 1.5, n) + bodies * 0.14
    lows = np.minimum(opens, closes) - rng.uniform(0.35, 1.5, n) - bodies * 0.14
    highs[29] = max(float(highs[29]), float(np.max(highs[20:32])) + 0.9)
    closes[29] = max(float(closes[29]), float(opens[29]) + 1.2)
    vols = 180 + bodies * 95 + rng.uniform(20, 140, n)
    ema_fast = np.copy(closes)
    ema_slow = np.copy(closes)
    for i in range(1, n):
        ema_fast[i] = 0.30 * closes[i] + 0.70 * ema_fast[i - 1]
        ema_slow[i] = 0.14 * closes[i] + 0.86 * ema_slow[i - 1]
    return {
        "open": opens, "high": highs, "low": lows, "close": closes,
        "volume": vols, "ema_fast": ema_fast, "ema_slow": ema_slow,
    }


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    fill_rgba: Tuple[int, int, int, int],
    dash: int = 8,
    gap: int = 6,
    width: int = 2,
):
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 1:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash)
        draw.line([(p0[0] + ux * pos, p0[1] + uy * pos), (p0[0] + ux * end, p0[1] + uy * end)],
                  fill=fill_rgba, width=width)
        pos += dash + gap


def render_candlestick_card(
    w: int = 840,
    h: int = 500,
    t: float = 1.0,
    symbol: str = "NVDA",
    timeframe: str = "15M • NASDAQ",
    ohlcv: Optional[Dict[str, np.ndarray]] = None,
    entry_idx: int = 16,
    exit_idx: int = 29,
) -> np.ndarray:
    """01. Animated Pro Candlestick Chart with Volume, Dual EMA Ribbons, Demand Zone & +3.4R TP/SL."""
    if ohlcv is None:
        ohlcv = generate_demo_ohlcv()

    card, (cx, cy, cw, ch) = create_elevated_card_canvas(
        w, h, radius=26, fill_hex="white", fill_alpha=248, border_hex="hairline", accent_bar_hex="cobalt"
    )
    pil = bgra_to_pil_rgba(card)
    d = ImageDraw.Draw(pil)

    opens, highs, lows, closes = ohlcv["open"], ohlcv["high"], ohlcv["low"], ohlcv["close"]
    vols, ema_f, ema_s = ohlcv["volume"], ohlcv["ema_fast"], ohlcv["ema_slow"]
    n = len(closes)

    hdr_y = cy + 22
    f_sym = FONTS.get("display_sans", 26)
    f_price = FONTS.get("mono_tabular", 24)

    d.text((cx + 28, hdr_y), symbol, font=f_sym, fill=hex_to_rgba("ink"))
    sym_w, _ = text_size(d, symbol, f_sym)
    draw_pill(d, cx + 40 + sym_w, hdr_y + 2, timeframe, FONTS.get("ui_rounded", 13),
              "tint_cobalt", "cobalt", pad_x=11, pad_y=4, icon="dot")

    vis_f = clamp01(t / 0.85)
    pos_f = vis_f * (n - 1)
    i0 = min(n - 1, max(0, int(math.floor(pos_f))))
    i1 = min(n - 1, i0 + 1)
    live_p = float(lerp(closes[i0], closes[i1], pos_f - i0))
    pct = ((live_p - float(opens[0])) / float(opens[0])) * 100.0
    is_up = pct >= 0
    price_str = f"${live_p:,.2f}"
    pw_px, _ = text_size(d, price_str, f_price)
    d.text((cx + cw - 28 - pw_px - 118, hdr_y + 2), price_str, font=f_price, fill=hex_to_rgba("ink"))
    draw_pill(
        d, cx + cw - 28 - 106, hdr_y + 2,
        f"{'+' if is_up else ''}{pct:.1f}%",
        FONTS.get("mono_tabular", 14),
        "tint_emerald" if is_up else "tint_coral",
        "emerald" if is_up else "coral",
        icon="up" if is_up else "down",
        pad_x=11, pad_y=5,
    )

    px0, py0 = cx + 28, cy + 80
    px1, py1 = cx + cw - 86, cy + ch - 34
    pw, ph = px1 - px0, py1 - py0

    p_min = float(np.min(lows)) - 2.2
    p_max = float(np.max(highs)) + 3.8

    def price_to_y(p: float) -> float:
        return py1 - ((p - p_min) / max(1e-5, p_max - p_min)) * (ph * 0.85) - ph * 0.08

    for k in range(5):
        frac = k / 4.0
        gy = py0 + frac * (ph * 0.85) + ph * 0.06
        p_val = p_max - frac * (p_max - p_min)
        d.line([(px0, gy), (px1, gy)], fill=hex_to_rgba("#ECE9E2", 255), width=1)
        draw_text_optically_centered_y(d, px1 + 10, gy, f"{p_val:.1f}", FONTS.get("mono_tabular", 12),
                                       hex_to_rgba("muted"))

    zone_p = ease_out_cubic(clamp01(t * 2.2))
    if zone_p > 0.05:
        sup_hi = price_to_y(float(lows[entry_idx]) + 1.1)
        sup_lo = price_to_y(float(lows[entry_idx]) - 1.1)
        d.rounded_rectangle([px0, sup_hi, px1, sup_lo], radius=6,
                            fill=hex_to_rgba("tint_emerald", int(145 * zone_p)))
        _draw_dashed_line(d, (px0, sup_hi), (px1, sup_hi), hex_to_rgba("emerald", int(140 * zone_p)), dash=7, gap=5, width=1)
        draw_pill(d, px1 - 108, sup_lo + 4, "DEMAND ZONE", FONTS.get("ui_rounded", 10),
                  "tint_emerald", "emerald", pad_x=8, pad_y=2, alpha=int(240 * zone_p))

    slot_w = pw / n
    ex_x = px0 + (entry_idx + 0.5) * slot_w
    xt_x = px0 + (exit_idx + 0.5) * slot_w
    rr_prog = ease_out_cubic(clamp01((t - 0.35) / 0.38))
    tp_p = float(highs[exit_idx]) + 0.2
    sl_p = float(lows[entry_idx]) - 0.9
    if rr_prog > 0.02:
        entry_p = float(closes[entry_idx])
        ey, tpy, sly = price_to_y(entry_p), price_to_y(tp_p), price_to_y(sl_p)
        box_x1 = lerp(ex_x, xt_x, rr_prog)
        d.rectangle([ex_x, tpy, box_x1, ey], fill=hex_to_rgba("emerald", int(30 * rr_prog)))
        d.rectangle([ex_x, ey, box_x1, sly], fill=hex_to_rgba("coral", int(28 * rr_prog)))
        _draw_dashed_line(d, (ex_x, tpy), (box_x1, tpy), hex_to_rgba("emerald", 195), dash=6, gap=4, width=2)
        _draw_dashed_line(d, (ex_x, sly), (box_x1, sly), hex_to_rgba("coral", 180), dash=6, gap=4, width=2)
        if rr_prog > 0.55:
            draw_pill(d, ex_x + 6, tpy - 12, "+3.4R TP", FONTS.get("mono_tabular", 11),
                      "emerald", "white", pad_x=8, pad_y=3)

    v_max = float(np.max(vols))
    for i in range(n):
        loc = stagger(t, i, n, span=0.35)
        if loc <= 0.01:
            continue
        sp = spring_overshoot(loc)
        bx = px0 + (i + 0.5) * slot_w
        bw = max(4.0, slot_w * 0.48)
        vh = (vols[i] / v_max) * (ph * 0.13) * sp
        is_bull = closes[i] >= opens[i]
        d.rounded_rectangle([bx - bw * 0.5, py1 - vh, bx + bw * 0.5, py1], radius=3,
                            fill=hex_to_rgba("emerald" if is_bull else "coral", 55))

    for i in range(n):
        loc = stagger(t, i, n, span=0.32)
        if loc <= 0.01:
            continue
        sp = spring_overshoot(loc, decay=6.5, freq=2.3)
        bx = px0 + (i + 0.5) * slot_w
        bw = max(5.0, slot_w * 0.58)
        is_bull = closes[i] >= opens[i]
        c_main = "emerald" if is_bull else "coral"
        yo, yc = price_to_y(float(opens[i])), price_to_y(float(closes[i]))
        yh, yl = price_to_y(float(highs[i])), price_to_y(float(lows[i]))
        ymid = 0.5 * (yo + yc)

        wy0 = lerp(ymid, yh, clamp01(sp))
        wy1 = lerp(ymid, yl, clamp01(sp))
        d.line([(bx, wy0), (bx, wy1)], fill=hex_to_rgba(c_main, 210), width=2)

        top, bot = min(yo, yc), max(yo, yc)
        half_h = max(2.5, (bot - top) * 0.5 * max(0.05, sp))
        d.rounded_rectangle(
            [bx - bw * 0.5, ymid - half_h, bx + bw * 0.5, ymid + half_h],
            radius=min(4, int(bw * 0.3)),
            fill=hex_to_rgba(c_main, 245),
        )

    ema_prog = clamp01(t / 0.88)
    if ema_prog > 0.06:
        xs_c = np.array([px0 + (i + 0.5) * slot_w for i in range(n)])
        ys_f = np.array([price_to_y(float(v)) for v in ema_f])
        ys_s = np.array([price_to_y(float(v)) for v in ema_s])
        xf_s, yf_s = smooth_spline_points(xs_c, ys_f, 220)
        xs_s, ys_s2 = smooth_spline_points(xs_c, ys_s, 220)
        k_max = max(2, int(len(xf_s) * ema_prog))
        d.line(list(zip(xs_s[:k_max], ys_s2[:k_max])), fill=hex_to_rgba("marigold", 230), width=3, joint="curve")
        d.line(list(zip(xf_s[:k_max], yf_s[:k_max])), fill=hex_to_rgba("cobalt", 245), width=3, joint="curve")

    buy_pop = spring_overshoot(clamp01((t - 0.36) / 0.25))
    if buy_pop > 0.05:
        by_y = price_to_y(float(lows[entry_idx])) + 16
        d.ellipse([ex_x - 5, by_y - 16, ex_x + 5, by_y - 6], fill=hex_to_rgba("cobalt"))
        draw_pill(d, ex_x - 30, by_y - 2, "BUY", FONTS.get("ui_rounded", 12),
                  "cobalt", "white", icon="up", pad_x=9, pad_y=4, alpha=int(255 * clamp01(buy_pop)))

    sell_pop = spring_overshoot(clamp01((t - 0.68) / 0.25))
    if sell_pop > 0.05:
        sy_y = price_to_y(tp_p) - 42
        d.ellipse([xt_x - 5, sy_y + 34, xt_x + 5, sy_y + 44], fill=hex_to_rgba("ink"))
        draw_pill(d, xt_x - 34, sy_y, "EXIT", FONTS.get("ui_rounded", 12),
                  "ink", "white", icon="check", pad_x=9, pad_y=4, alpha=int(255 * clamp01(sell_pop)))

    if vis_f > 0.12:
        live_y = price_to_y(live_p)
        live_x = px0 + (pos_f + 0.5) * slot_w
        _draw_dashed_line(d, (px0, live_y), (px1, live_y), hex_to_rgba("cobalt", 130), dash=5, gap=4, width=1)
        pulse = 0.5 + 0.5 * idle_wave(t, speed=1.8)
        d.ellipse([live_x - 10 - pulse * 4, live_y - 10 - pulse * 4,
                   live_x + 10 + pulse * 4, live_y + 10 + pulse * 4],
                  fill=hex_to_rgba("cobalt", 45))
        d.ellipse([live_x - 5, live_y - 5, live_x + 5, live_y + 5], fill=hex_to_rgba("cobalt"))
        draw_pill(d, px1 + 6, live_y - 13, f"{live_p:.1f}", FONTS.get("mono_tabular", 12),
                  "cobalt", "white", pad_x=8, pad_y=3)

    return pil_rgba_to_bgra(pil)


def render_price_area_card(
    w: int = 560,
    h: int = 340,
    t: float = 1.0,
    ticker: str = "BTC / USD",
    subtitle: str = "SPOT MOMENTUM INDEX",
    accent_hex: str = "cobalt",
    seed: int = 23,
) -> np.ndarray:
    """02. Animated Price Momentum Area Sparkline with Gradient Wash & Peak Tag."""
    rng = np.random.default_rng(seed)
    n = 28
    vals = 62000.0 + np.cumsum(rng.normal(920, 1450, n))
    vals[-6:] += np.linspace(1200, 8200, 6)

    card, (cx, cy, cw, ch) = create_elevated_card_canvas(
        w, h, radius=24, fill_hex="white", border_hex="hairline", accent_bar_hex=accent_hex
    )
    pil = bgra_to_pil_rgba(card)
    d = ImageDraw.Draw(pil)

    draw_pill(d, cx + 24, cy + 22, subtitle, FONTS.get("ui_rounded", 11),
              f"tint_{accent_hex}" if f"tint_{accent_hex}" in PALETTE else "tint_cobalt",
              accent_hex, icon="bolt", pad_x=10, pad_y=4)

    prog = ease_out_cubic(clamp01(t / 0.82))
    pos = prog * (n - 1)
    i0 = min(n - 1, max(0, int(math.floor(pos))))
    i1 = min(n - 1, i0 + 1)
    cur_v = float(lerp(vals[i0], vals[i1], pos - i0))
    pct = (cur_v - vals[0]) / vals[0] * 100.0

    d.text((cx + 24, cy + 56), ticker, font=FONTS.get("display_sans", 24), fill=hex_to_rgba("ink"))
    d.text((cx + 24, cy + 88), f"${cur_v:,.0f}", font=FONTS.get("mono_tabular", 30), fill=hex_to_rgba(accent_hex))
    draw_pill(d, cx + cw - 125, cy + 56, f"+{pct:.1f}%", FONTS.get("mono_tabular", 14),
              "tint_emerald", "emerald", icon="up", pad_x=12, pad_y=5)

    px0, py0, px1, py1 = cx + 24, cy + 140, cx + cw - 24, cy + ch - 26
    vmin, vmax = float(np.min(vals)) * 0.96, float(np.max(vals)) * 1.03
    xs = np.linspace(px0, px1, n)
    ys = py1 - ((vals - vmin) / max(1e-5, vmax - vmin)) * (py1 - py0)
    xs_s, ys_s = smooth_spline_points(xs, ys, 200)
    k = max(3, int(len(xs_s) * max(0.04, prog)))

    area_layer = Image.new("RGBA", pil.size, (0, 0, 0, 0))
    da = ImageDraw.Draw(area_layer)
    poly_pts = [(xs_s[0], py1)] + list(zip(xs_s[:k], ys_s[:k])) + [(xs_s[k - 1], py1)]
    da.polygon(poly_pts, fill=hex_to_rgba(accent_hex, 38))
    arr_a = np.array(area_layer)
    grad = np.linspace(1.0, 0.08, max(1, int(py1 - py0)))[:, None]
    y_start, y_end = max(0, int(py0)), min(arr_a.shape[0], int(py1))
    if y_end > y_start:
        g_slice = cv2.resize(grad.astype(np.float32), (1, y_end - y_start)).reshape(-1, 1)
        arr_a[y_start:y_end, :, 3] = (arr_a[y_start:y_end, :, 3].astype(np.float32) * g_slice).astype(np.uint8)
    pil = Image.alpha_composite(pil, Image.fromarray(arr_a, "RGBA"))
    d = ImageDraw.Draw(pil)

    d.line(list(zip(xs_s[:k], ys_s[:k])), fill=hex_to_rgba(accent_hex, 255), width=4, joint="curve")

    hx, hy = xs_s[k - 1], ys_s[k - 1]
    pulse = 0.5 + 0.5 * idle_wave(t, speed=1.6)
    d.ellipse([hx - 13 - pulse * 5, hy - 13 - pulse * 5, hx + 13 + pulse * 5, hy + 13 + pulse * 5],
              fill=hex_to_rgba(accent_hex, 50))
    d.ellipse([hx - 6, hy - 6, hx + 6, hy + 6], fill=hex_to_rgba("white"), outline=hex_to_rgba(accent_hex), width=3)

    if prog > 0.72:
        idx_hi = int(np.argmax(vals[:i1 + 1]))
        ax, ay = xs[idx_hi], ys[idx_hi]
        draw_pill(d, min(px1 - 66, max(px0, ax - 30)), max(py0 - 16, ay - 36),
                  "PEAK", FONTS.get("ui_rounded", 11), "marigold", "ink", pad_x=9, pad_y=3)

    return pil_rgba_to_bgra(pil)


def render_pnl_equity_card(
    w: int = 820,
    h: int = 440,
    t: float = 1.0,
    strategy_name: str = "MOMENTUM ALPHA v4",
) -> np.ndarray:
    """03. Animated Equity Curve vs Benchmark + Synchronized Underwater Drawdown Panel."""
    n = 48
    rng = np.random.default_rng(7)
    rets = rng.normal(0.032, 0.025, n)
    rets[14:18] = [-0.025, -0.018, -0.010, 0.015]
    rets[31:34] = [-0.021, -0.014, 0.022]
    rets[38:] = np.linspace(0.025, 0.045, n - 38)
    eq = 10000.0 * np.cumprod(1.0 + rets)
    bench = 10000.0 * np.cumprod(1.0 + rng.normal(0.011, 0.018, n))
    peaks = np.maximum.accumulate(eq)
    dd = (eq - peaks) / peaks * 100.0

    card, (cx, cy, cw, ch) = create_elevated_card_canvas(
        w, h, radius=26, fill_hex="white", border_hex="hairline", accent_bar_hex="emerald"
    )
    pil = bgra_to_pil_rgba(card)
    d = ImageDraw.Draw(pil)

    prog = ease_out_cubic(clamp01(t / 0.85))
    pos = prog * (n - 1)
    i0 = min(n - 1, max(0, int(math.floor(pos))))
    i1 = min(n - 1, i0 + 1)
    net_eq = float(lerp(eq[i0], eq[i1], pos - i0))
    roi = (net_eq - 10000.0) / 100.0

    draw_pill(d, cx + 26, cy + 20, "BACKTEST EQUITY CURVE", FONTS.get("ui_rounded", 12),
              "tint_emerald", "emerald", icon="star", pad_x=11, pad_y=4)
    d.text((cx + 26, cy + 52), strategy_name, font=FONTS.get("display_sans", 22), fill=hex_to_rgba("ink"))

    val_str = f"${net_eq:,.0f}"
    d.text((cx + cw - 245, cy + 26), val_str, font=FONTS.get("mono_tabular", 28), fill=hex_to_rgba("emerald"))
    draw_pill(d, cx + cw - 118, cy + 62, f"+{roi:.0f}%", FONTS.get("mono_tabular", 13),
              "emerald", "white", icon="up", pad_x=10, pad_y=4)
    d.text((cx + cw - 245, cy + 64), f"Max DD: {float(np.min(dd[:i1+1])):.1f}%",
           font=FONTS.get("mono_tabular", 13), fill=hex_to_rgba("coral"))

    px0, px1 = cx + 32, cx + cw - 32
    eq_y0, eq_y1 = cy + 106, cy + int(ch * 0.68)
    dd_y0, dd_y1 = eq_y1 + 22, cy + ch - 28

    xs = np.linspace(px0, px1, n)
    emin, emax = 8800.0, float(np.max(eq)) * 1.06
    ys_eq = eq_y1 - ((eq - emin) / (emax - emin)) * (eq_y1 - eq_y0)
    ys_bn = eq_y1 - ((bench - emin) / (emax - emin)) * (eq_y1 - eq_y0)

    xs_s, ys_eq_s = smooth_spline_points(xs, ys_eq, 220)
    _, ys_bn_s = smooth_spline_points(xs, ys_bn, 220)
    k = max(3, int(len(xs_s) * max(0.04, prog)))

    for frac in (0.0, 0.5, 1.0):
        gy = lerp(eq_y0, eq_y1, frac)
        d.line([(px0, gy), (px1, gy)], fill=hex_to_rgba("#ECE9E2"), width=1)

    for i in range(0, k - 3, 4):
        d.line([(xs_s[i], ys_bn_s[i]), (xs_s[min(k - 1, i + 2)], ys_bn_s[min(k - 1, i + 2)])],
               fill=hex_to_rgba("muted", 190), width=2)

    poly_eq = [(xs_s[0], eq_y1)] + list(zip(xs_s[:k], ys_eq_s[:k])) + [(xs_s[k - 1], eq_y1)]
    d.polygon(poly_eq, fill=hex_to_rgba("emerald", 28))
    d.line(list(zip(xs_s[:k], ys_eq_s[:k])), fill=hex_to_rgba("emerald"), width=4, joint="curve")

    draw_pill(d, px0 + 4, eq_y0 + 2, "Strategy", FONTS.get("body_bold", 11), "tint_emerald", "emerald", pad_x=8, pad_y=3)
    draw_pill(d, px0 + 82, eq_y0 + 2, "S&P 500", FONTS.get("body_bold", 11), "surface_soft", "slate", pad_x=8, pad_y=3)

    d.line([(px0, dd_y0), (px1, dd_y0)], fill=hex_to_rgba("hairline"), width=2)
    d.text((px0, dd_y0 + 4), "UNDERWATER DRAWDOWN", font=FONTS.get("ui_rounded", 10), fill=hex_to_rgba("muted"))
    dd_min = min(-8.0, float(np.min(dd)) * 1.15)
    ys_dd = dd_y0 + (dd / dd_min) * (dd_y1 - dd_y0)
    _, ys_dd_s = smooth_spline_points(xs, ys_dd, 220)
    poly_dd = [(xs_s[0], dd_y0)] + list(zip(xs_s[:k], ys_dd_s[:k])) + [(xs_s[k - 1], dd_y0)]
    d.polygon(poly_dd, fill=hex_to_rgba("coral", 52))
    d.line(list(zip(xs_s[:k], ys_dd_s[:k])), fill=hex_to_rgba("coral", 220), width=2, joint="curve")

    hx, hy = xs_s[k - 1], ys_eq_s[k - 1]
    d.ellipse([hx - 6, hy - 6, hx + 6, hy + 6], fill=hex_to_rgba("white"), outline=hex_to_rgba("emerald"), width=3)

    return pil_rgba_to_bgra(pil)


def render_orderbook_depth_card(
    w: int = 580,
    h: int = 410,
    t: float = 1.0,
    pair: str = "BTC-PERP ORDERFLOW",
) -> np.ndarray:
    """04. Animated Bid/Ask Liquidity Depth Mountain + Non-Overlapping Orderflow Ladder."""
    card, (cx, cy, cw, ch) = create_elevated_card_canvas(
        w, h, radius=24, fill_hex="white", border_hex="hairline", accent_bar_hex="cerulean"
    )
    pil = bgra_to_pil_rgba(card)
    d = ImageDraw.Draw(pil)

    d.text((cx + 24, cy + 20), pair, font=FONTS.get("display_sans", 20), fill=hex_to_rgba("ink"))
    draw_pill(d, cx + cw - 150, cy + 18, "SPREAD $1.20", FONTS.get("mono_tabular", 12),
              "tint_cerulean", "cerulean", icon="dot", pad_x=10, pad_y=4)

    px0, px1 = cx + 24, cx + cw - 24
    mid_x = 0.5 * (px0 + px1)
    dy0, dy1 = cy + 68, cy + 195

    p_in = ease_out_cubic(clamp01(t / 0.65))
    bids_x = np.linspace(px0, mid_x - 10, 16)
    asks_x = np.linspace(mid_x + 10, px1, 16)
    wobble = np.array([math.sin(t * 4.5 + i * 0.7) * 0.06 for i in range(16)])
    bids_h = np.linspace(0.92, 0.14, 16) + wobble * 0.5
    asks_h = np.linspace(0.15, 0.90, 16) - wobble * 0.5

    bid_pts = [(px0, dy1)]
    for bx, bh in zip(bids_x, bids_h):
        bid_pts.append((bx, dy1 - clamp01(bh) * (dy1 - dy0) * p_in))
    bid_pts.append((mid_x - 10, dy1))
    d.polygon(bid_pts, fill=hex_to_rgba("emerald", 45))
    d.line(bid_pts[1:-1], fill=hex_to_rgba("emerald"), width=3)

    ask_pts = [(mid_x + 10, dy1)]
    for ax, ah in zip(asks_x, asks_h):
        ask_pts.append((ax, dy1 - clamp01(ah) * (dy1 - dy0) * p_in))
    ask_pts.append((px1, dy1))
    d.polygon(ask_pts, fill=hex_to_rgba("coral", 45))
    d.line(ask_pts[1:-1], fill=hex_to_rgba("coral"), width=3)

    d.line([(mid_x, dy0), (mid_x, dy1)], fill=hex_to_rgba("hairline"), width=2)
    draw_pill(d, mid_x - 42, dy0 - 10, "$94,210", FONTS.get("mono_tabular", 12), "ink", "white", pad_x=10, pad_y=4)

    ly0 = dy1 + 18
    d.text((px0, ly0), "BID PRICE", font=FONTS.get("ui_rounded", 10), fill=hex_to_rgba("emerald"))
    draw_text_optically_centered_y(d, mid_x - 8, ly0 + 5, "DEPTH", FONTS.get("ui_rounded", 10),
                                   hex_to_rgba("muted"), align_right=True)
    d.text((mid_x + 8, ly0), "DEPTH", font=FONTS.get("ui_rounded", 10), fill=hex_to_rgba("muted"))
    draw_text_optically_centered_y(d, px1, ly0 + 5, "ASK PRICE", FONTS.get("ui_rounded", 10),
                                   hex_to_rgba("coral"), align_right=True)

    rows = [
        ("94,205", 0.58, "94,212", 0.42),
        ("94,195", 0.72, "94,225", 0.64),
        ("94,180", 0.96, "94,240", 0.51),
        ("94,165", 0.44, "94,258", 0.85),
    ]
    f_num = FONTS.get("mono_tabular", 13)
    row_y = ly0 + 22
    price_col_w = 72
    bar_max_w = (px1 - px0) * 0.47 - price_col_w
    for idx, (bp, bsz, ap, asz) in enumerate(rows):
        rp = spring_overshoot(stagger(t, idx, len(rows), 0.45))
        pulse = 1.0 + 0.04 * math.sin(t * 5.0 + idx * 1.4)
        bw = bar_max_w * clamp01(bsz * pulse) * rp
        aw = bar_max_w * clamp01(asz * pulse) * rp

        draw_text_optically_centered_y(d, px0, row_y + 13, bp, f_num, hex_to_rgba("ink"))
        d.rounded_rectangle([mid_x - 8 - bw, row_y, mid_x - 8, row_y + 26], radius=6,
                            fill=hex_to_rgba("emerald" if idx == 2 else "tint_emerald", 215 if idx == 2 else 255))
        if idx == 2 and rp > 0.7:
            draw_text_optically_centered_y(d, mid_x - 16, row_y + 13, "WALL $2.4M",
                                           FONTS.get("ui_rounded", 10), hex_to_rgba("white"), align_right=True)

        d.rounded_rectangle([mid_x + 8, row_y, mid_x + 8 + aw, row_y + 26], radius=6,
                            fill=hex_to_rgba("tint_coral", 255))
        draw_text_optically_centered_y(d, px1, row_y + 13, ap, f_num, hex_to_rgba("ink"), align_right=True)
        row_y += 34

    return pil_rgba_to_bgra(pil)


def render_risk_reward_donut_card(
    w: int = 540,
    h: int = 380,
    t: float = 1.0,
    win_rate: float = 0.664,
    profit_factor: float = 2.84,
) -> np.ndarray:
    """05. 2x Supersampled Concentric Risk/Edge Gauge + Staggered Stat Pills."""
    card, (cx, cy, cw, ch) = create_elevated_card_canvas(
        w, h, radius=24, fill_hex="white", border_hex="hairline", accent_bar_hex="violet"
    )
    pil = bgra_to_pil_rgba(card)
    d = ImageDraw.Draw(pil)

    d.text((cx + 26, cy + 22), "EDGE & RISK MATRIX", font=FONTS.get("display_sans", 20), fill=hex_to_rgba("ink"))
    draw_pill(d, cx + cw - 120, cy + 20, "KELLY 14%", FONTS.get("mono_tabular", 12),
              "tint_violet", "violet", icon="target", pad_x=10, pad_y=4)

    p_arc = ease_out_expo(clamp01(t / 0.85))
    ring_box = 250
    s = 2
    ring_hi = Image.new("RGBA", (ring_box * s, ring_box * s), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ring_hi)
    rc = ring_box * s * 0.5

    def draw_arc_hi(rad: float, thick: float, frac: float, track_hex: str, fill_hex: str):
        r, th = rad * s, int(round(thick * s))
        bbox = [rc - r, rc - r, rc + r, rc + r]
        dr.arc(bbox, start=0, end=360, fill=hex_to_rgba(track_hex, 255), width=th)
        deg = 360.0 * clamp01(frac)
        if deg > 2.0:
            dr.arc(bbox, start=-90, end=-90 + deg, fill=hex_to_rgba(fill_hex, 255), width=th)
            r_mid = r - th * 0.5
            cap_r = th * 0.49
            for a_deg in (-90.0, -90.0 + deg):
                ang = math.radians(a_deg)
                kx, ky = rc + r_mid * math.cos(ang), rc + r_mid * math.sin(ang)
                dr.ellipse([kx - cap_r, ky - cap_r, kx + cap_r, ky + cap_r], fill=hex_to_rgba(fill_hex, 255))

    draw_arc_hi(114, 18, win_rate * p_arc, "tint_emerald", "emerald")
    draw_arc_hi(88, 16, 0.78 * p_arc, "tint_cobalt", "cobalt")
    draw_arc_hi(64, 13, 0.54 * p_arc, "tint_marigold", "marigold")

    ring_lo = ring_hi.resize((ring_box, ring_box), RESAMPLE_LANCZOS)
    rcx, rcy = cx + 148, cy + 214
    pil.alpha_composite(ring_lo, (rcx - ring_box // 2, rcy - ring_box // 2))
    d = ImageDraw.Draw(pil)

    wr_txt = f"{win_rate * p_arc * 100:.0f}%"
    draw_text_optically_centered_y(d, rcx, rcy - 10, wr_txt, FONTS.get("display_sans", 24),
                                   hex_to_rgba("ink"), align_center=True)
    draw_text_optically_centered_y(d, rcx, rcy + 16, "WIN RATE", FONTS.get("ui_rounded", 10),
                                   hex_to_rgba("muted"), align_center=True)

    items = [
        ("Win Rate", f"{win_rate * 100:.1f}%", "emerald", "tint_emerald"),
        ("Profit Factor", f"{profit_factor:.2f}", "cobalt", "tint_cobalt"),
        ("Avg Expectancy", "+1.24 R", "marigold", "tint_marigold"),
        ("Sharpe Ratio", "2.84", "violet", "tint_violet"),
    ]
    rx = cx + 288
    ry = cy + 84
    rw = cw - 312
    for idx, (lbl, val, fg, bg) in enumerate(items):
        sp = spring_overshoot(stagger(t, idx, len(items), 0.45))
        if sp <= 0.05:
            ry += 68
            continue
        alpha = int(255 * clamp01(sp))
        d.rounded_rectangle([rx, ry, rx + rw, ry + 56], radius=14, fill=hex_to_rgba(bg, alpha))
        d.ellipse([rx + 14, ry + 22, rx + 24, ry + 32], fill=hex_to_rgba(fg, alpha))
        d.text((rx + 34, ry + 10), lbl, font=FONTS.get("body", 13), fill=hex_to_rgba("slate", alpha))
        d.text((rx + 34, ry + 28), val, font=FONTS.get("mono_tabular", 18), fill=hex_to_rgba("ink", alpha))
        ry += 68

    return pil_rgba_to_bgra(pil)


def render_strategy_scorecard_card(
    w: int = 820,
    h: int = 360,
    t: float = 1.0,
) -> np.ndarray:
    """06. Backtest Comparison Leaderboard with Animated Progress Bars & Winner Pill."""
    card, (cx, cy, cw, ch) = create_elevated_card_canvas(
        w, h, radius=24, fill_hex="white", border_hex="hairline", accent_bar_hex="marigold"
    )
    pil = bgra_to_pil_rgba(card)
    d = ImageDraw.Draw(pil)

    d.text((cx + 28, cy + 22), "BACKTEST LEADERBOARD (2019–2026)",
           font=FONTS.get("display_sans", 22), fill=hex_to_rgba("ink"))
    draw_pill(d, cx + cw - 175, cy + 18, "OUT-OF-SAMPLE", FONTS.get("ui_rounded", 12),
              "tint_marigold", "tangerine", icon="star", pad_x=10, pad_y=4)

    hy = cy + 70
    cols_x = [cx + 28, cx + 280, cx + 430, cx + 575, cx + 700]
    headers = ["STRATEGY", "CAGR", "SHARPE", "MAX DD", "VERDICT"]
    for hx, htxt in zip(cols_x, headers):
        d.text((hx, hy), htxt, font=FONTS.get("ui_rounded", 12), fill=hex_to_rgba("muted"))
    d.line([(cx + 28, hy + 22), (cx + cw - 28, hy + 22)], fill=hex_to_rgba("hairline"), width=2)

    rows = [
        ("Adaptive Breakout", 0.88, "+38.4%", "2.84", "-4.1%", "cobalt", True),
        ("Mean Reversion RSI", 0.64, "+24.1%", "1.92", "-7.6%", "cerulean", False),
        ("Buy & Hold SPY", 0.38, "+13.2%", "0.94", "-24.5%", "muted", False),
    ]
    ry = hy + 36
    for idx, (name, bar_frac, cagr, sharpe, dd, accent, is_win) in enumerate(rows):
        rp = spring_overshoot(stagger(t, idx, len(rows), 0.48))
        alpha = int(255 * clamp01(rp))
        if is_win:
            d.rounded_rectangle([cx + 20, ry - 8, cx + cw - 20, ry + 62], radius=16,
                                fill=hex_to_rgba("tint_cobalt", int(180 * clamp01(rp))),
                                outline=hex_to_rgba("cobalt", int(120 * clamp01(rp))), width=2)

        d.text((cols_x[0], ry + 4), name, font=FONTS.get("display_sans", 18), fill=hex_to_rgba("ink", alpha))
        bar_w = 210
        d.rounded_rectangle([cols_x[0], ry + 34, cols_x[0] + bar_w, ry + 44], radius=5,
                            fill=hex_to_rgba("#E8EBF2", alpha))
        fill_w = max(8, bar_w * bar_frac * clamp01(rp))
        d.rounded_rectangle([cols_x[0], ry + 34, cols_x[0] + fill_w, ry + 44], radius=5,
                            fill=hex_to_rgba(accent, alpha))

        d.text((cols_x[1], ry + 14), cagr, font=FONTS.get("mono_tabular", 18),
               fill=hex_to_rgba("emerald" if is_win else "ink", alpha))
        d.text((cols_x[2], ry + 14), sharpe, font=FONTS.get("mono_tabular", 18), fill=hex_to_rgba("ink", alpha))
        d.text((cols_x[3], ry + 14), dd, font=FONTS.get("mono_tabular", 18),
               fill=hex_to_rgba("coral" if "-" in dd else "ink", alpha))

        if is_win and rp > 0.65:
            draw_pill(d, cols_x[4] - 12, ry + 8, "WINNER", FONTS.get("ui_rounded", 12),
                      "emerald", "white", icon="check", pad_x=10, pad_y=5)
        elif not is_win:
            draw_pill(d, cols_x[4] - 6, ry + 8, f"#{idx+1}", FONTS.get("mono_tabular", 12),
                      "surface_soft", "slate", pad_x=12, pad_y=5)
        ry += 82

    return pil_rgba_to_bgra(pil)


def render_pnl_calendar_card(
    w: int = 820,
    h: int = 440,
    t: float = 1.0,
    month_title: str = "OCTOBER 2026 • LIVE P&L",
) -> np.ndarray:
    """07. Monthly 20-Day Trading P&L Calendar Heatmap for Trade Recap Episodes."""
    card, (cx, cy, cw, ch) = create_elevated_card_canvas(
        w, h, radius=24, fill_hex="white", border_hex="hairline", accent_bar_hex="emerald"
    )
    pil = bgra_to_pil_rgba(card)
    d = ImageDraw.Draw(pil)

    d.text((cx + 26, cy + 20), month_title, font=FONTS.get("display_sans", 21), fill=hex_to_rgba("ink"))
    draw_pill(d, cx + cw - 190, cy + 18, "+$28,450 NET", FONTS.get("mono_tabular", 13),
              "emerald", "white", icon="up", pad_x=12, pad_y=5)

    days_hdr = ["MON", "TUE", "WED", "THU", "FRI"]
    pnls = [
        1840, 920, -480, 2310, 1450,
        3120, -760, 1980, 2640, 890,
        1150, 4210, 1690, -620, 2870,
        -310, 1940, 3490, 2260, 2880,
    ]
    gx0, gy0 = cx + 26, cy + 72
    gap = 10
    cell_w = (cw - 52 - gap * 4) / 5
    cell_h = (ch - 102 - 26 - gap * 3) / 4

    for c_i, htxt in enumerate(days_hdr):
        hx = gx0 + c_i * (cell_w + gap) + cell_w * 0.5
        draw_text_optically_centered_y(d, hx, gy0 + 8, htxt, FONTS.get("ui_rounded", 11),
                                       hex_to_rgba("muted"), align_center=True)

    grid_y0 = gy0 + 26
    for idx, val in enumerate(pnls):
        r, c = divmod(idx, 5)
        sp = spring_overshoot(stagger(t, idx, len(pnls), 0.55))
        if sp <= 0.04:
            continue
        alpha = int(255 * clamp01(sp))
        bx = gx0 + c * (cell_w + gap)
        by = grid_y0 + r * (cell_h + gap)
        if val >= 2500:
            bg, bd, fg = "emerald", "emerald", "white"
        elif val > 0:
            bg, bd, fg = "tint_emerald", "emerald", "emerald"
        else:
            bg, bd, fg = "tint_coral", "coral", "coral"
        d.rounded_rectangle([bx, by, bx + cell_w, by + cell_h], radius=14,
                            fill=hex_to_rgba(bg, alpha), outline=hex_to_rgba(bd, int(130 * clamp01(sp))), width=2)
        d.text((bx + 10, by + 8), f"DAY {idx+1:02d}", font=FONTS.get("ui_rounded", 10),
               fill=hex_to_rgba("white" if val >= 2500 else "muted", alpha))
        v_txt = f"{'+' if val > 0 else '-'}${abs(val):,}"
        draw_text_optically_centered_y(d, bx + cell_w * 0.5, by + cell_h * 0.62, v_txt,
                                       FONTS.get("mono_tabular", 16), hex_to_rgba(fg, alpha), align_center=True)

    return pil_rgba_to_bgra(pil)


def render_monte_carlo_card(
    w: int = 820,
    h: int = 440,
    t: float = 1.0,
    simulations: int = 24,
) -> np.ndarray:
    """08. Animated Monte Carlo Robustness Fan with Confidence Cone & Median Callout."""
    card, (cx, cy, cw, ch) = create_elevated_card_canvas(
        w, h, radius=24, fill_hex="white", border_hex="hairline", accent_bar_hex="violet"
    )
    pil = bgra_to_pil_rgba(card)
    d = ImageDraw.Draw(pil)

    d.text((cx + 26, cy + 20), "MONTE CARLO STRESS TEST (1,000 RUNS)",
           font=FONTS.get("display_sans", 21), fill=hex_to_rgba("ink"))
    draw_pill(d, cx + cw - 170, cy + 18, "RUIN RISK 0.4%", FONTS.get("mono_tabular", 12),
              "tint_emerald", "emerald", icon="check", pad_x=10, pad_y=4)

    rng = np.random.default_rng(108)
    steps = 36
    paths = np.zeros((simulations, steps), dtype=np.float32)
    paths[:, 0] = 10000.0
    for s_i in range(simulations):
        r = rng.normal(0.028, 0.042, steps - 1)
        paths[s_i, 1:] = 10000.0 * np.cumprod(1.0 + r)

    p10 = np.percentile(paths, 15, axis=0)
    p50 = np.percentile(paths, 50, axis=0)
    p90 = np.percentile(paths, 85, axis=0)

    px0, py0, px1, py1 = cx + 32, cy + 78, cx + cw - 32, cy + ch - 52
    vmin, vmax = float(np.min(paths)) * 0.94, float(np.max(paths)) * 1.04
    xs = np.linspace(px0, px1, steps)

    def val_to_y(arr: np.ndarray) -> np.ndarray:
        return py1 - ((arr - vmin) / max(1e-5, vmax - vmin)) * (py1 - py0)

    prog = ease_out_cubic(clamp01(t / 0.85))
    k = max(2, int(round(steps * max(0.05, prog))))

    y10, y90 = val_to_y(p10[:k]), val_to_y(p90[:k])
    band_pts = list(zip(xs[:k], y90)) + list(zip(reversed(xs[:k]), reversed(y10)))
    if len(band_pts) >= 4:
        d.polygon(band_pts, fill=hex_to_rgba("tint_violet", 190))

    sim_cols = ["cobalt", "cerulean", "violet", "emerald", "rose"]
    for s_i in range(simulations):
        ys = val_to_y(paths[s_i, :k])
        c_key = sim_cols[s_i % len(sim_cols)]
        d.line(list(zip(xs[:k], ys)), fill=hex_to_rgba(c_key, 95), width=2, joint="curve")

    xs_m, ys_m = smooth_spline_points(xs, val_to_y(p50), 180)
    km = max(3, int(len(xs_m) * max(0.05, prog)))
    d.line(list(zip(xs_m[:km], ys_m[:km])), fill=hex_to_rgba("violet"), width=5, joint="curve")

    if prog > 0.65:
        ex_m, ey_m = xs_m[km - 1], ys_m[km - 1]
        d.ellipse([ex_m - 6, ey_m - 6, ex_m + 6, ey_m + 6], fill=hex_to_rgba("white"), outline=hex_to_rgba("violet"), width=3)
        draw_pill(d, px1 - 165, ey_m - 38, f"MEDIAN ${p50[-1]:,.0f}",
                  FONTS.get("mono_tabular", 12), "violet", "white", pad_x=10, pad_y=4)

    d.text((px0, py1 + 14), "TRADES: 0 -> 250   •   SHADED BAND: 15TH–85TH PERCENTILE   •   99.6% SURVIVAL",
           font=FONTS.get("mono_tabular", 11), fill=hex_to_rgba("muted"))
    return pil_rgba_to_bgra(pil)


def render_sector_heatmap_card(
    w: int = 820,
    h: int = 440,
    t: float = 1.0,
) -> np.ndarray:
    """09. Matisse-Colored Market Sector Rotation Bento Treemap."""
    card, (cx, cy, cw, ch) = create_elevated_card_canvas(
        w, h, radius=24, fill_hex="white", border_hex="hairline", accent_bar_hex="tangerine"
    )
    pil = bgra_to_pil_rgba(card)
    d = ImageDraw.Draw(pil)

    d.text((cx + 26, cy + 20), "MARKET ROTATION HEATMAP (TODAY)",
           font=FONTS.get("display_sans", 21), fill=hex_to_rgba("ink"))
    draw_pill(d, cx + cw - 150, cy + 18, "RISK-ON TAPE", FONTS.get("ui_rounded", 12),
              "tint_emerald", "emerald", icon="bolt", pad_x=10, pad_y=4)

    bx0, by0 = cx + 26, cy + 72
    bw, bh = cw - 52, ch - 98
    tiles = [
        (0.00, 0.00, 0.44, 0.56, "NVDA", "Semiconductors", "+4.8%", "emerald",       "white"),
        (0.45, 0.00, 0.74, 0.56, "MSFT", "Cloud AI",       "+2.3%", "tint_emerald",  "emerald"),
        (0.75, 0.00, 1.00, 0.56, "BTC",  "Digital Macro",  "+5.9%", "cobalt",        "white"),
        (0.00, 0.58, 0.31, 1.00, "XLF",  "Financials",     "+1.4%", "tint_cobalt",   "cobalt"),
        (0.32, 0.58, 0.64, 1.00, "GLD",  "Gold Spot",      "+0.9%", "tint_marigold", "tangerine"),
        (0.65, 0.58, 1.00, 1.00, "XLE",  "Energy",         "-1.7%", "coral",         "white"),
    ]
    for idx, (fx0, fy0, fx1, fy1, sym, sub, pct, bg_h, fg_h) in enumerate(tiles):
        sp = spring_overshoot(stagger(t, idx, len(tiles), 0.50))
        if sp <= 0.04:
            continue
        alpha = int(255 * clamp01(sp))
        x0, y0 = bx0 + fx0 * bw, by0 + fy0 * bh
        x1, y1 = bx0 + fx1 * bw, by0 + fy1 * bh
        d.rounded_rectangle([x0, y0, x1, y1], radius=18, fill=hex_to_rgba(bg_h, alpha))
        d.text((x0 + 16, y0 + 14), sym, font=FONTS.get("display_sans", 24), fill=hex_to_rgba(fg_h, alpha))
        d.text((x0 + 16, y0 + 44), sub, font=FONTS.get("body", 13),
               fill=hex_to_rgba("white" if fg_h == "white" else "slate", alpha))
        d.text((x0 + 16, y1 - 38), pct, font=FONTS.get("mono_tabular", 24), fill=hex_to_rgba(fg_h, alpha))

    return pil_rgba_to_bgra(pil)


# ==============================================================================
# 7. QUANT CODE SNIPPET IDE, SIGNAL PIPELINE & BACKTEST CONSOLE (3 COMPONENTS)
# ==============================================================================

DEFAULT_QUANT_CODE: List[str] = [
    "def generate_alpha(df, lookback=20):",
    "    ema_fast = df.close.ewm(span=9).mean()",
    "    ema_slow = df.close.ewm(span=21).mean()",
    "    z_score = (df.close - ema_slow) / df.std()",
    "    trend_ok = ema_fast > ema_slow",
    "    if trend_ok and z_score > 1.85:",
    "        size = clip(z_score * 0.65, 0.2, 2.0)",
    "        return Signal('LONG', weight=size)",
    "    return Signal('FLAT', weight=0.0)",
]

PY_KEYWORDS = {"def", "return", "if", "else", "elif", "and", "or", "not", "for", "in", "import", "from", "as", "True", "False"}
PY_FUNCS = {"generate_alpha", "ewm", "mean", "std", "clip", "Signal", "abs", "max", "min"}


def _tokenize_python_line(line: str) -> List[Tuple[str, str]]:
    """Simple crisp Python tokenizer returning [(token_text, color_key), ...]."""
    if "#" in line:
        idx = line.index("#")
        head, tail = line[:idx], line[idx:]
        tokens = _tokenize_python_line(head) if head else []
        tokens.append((tail, "muted"))
        return tokens

    pattern = r"('[^']*'|\"[^\"]*\"|\b\d+(?:\.\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*\b|[=<>!+\-*/(),.:]+|\s+)"
    out: List[Tuple[str, str]] = []
    for m in re.finditer(pattern, line):
        tok = m.group(0)
        if tok.isspace():
            out.append((tok, "ink"))
        elif tok.startswith("'") or tok.startswith('"'):
            out.append((tok, "emerald"))
        elif re.match(r"^\d", tok):
            out.append((tok, "tangerine"))
        elif tok in PY_KEYWORDS:
            out.append((tok, "violet"))
        elif tok in PY_FUNCS:
            out.append((tok, "cobalt"))
        elif re.match(r"^[=<>!+\-*/]+$", tok):
            out.append((tok, "rose"))
        else:
            out.append((tok, "ink"))
    return out


def render_quant_code_card(
    w: int = 860,
    h: int = 470,
    t: float = 1.0,
    filename: str = "alpha_momentum.py",
    lines: Optional[List[str]] = None,
    focus_line: int = 5,
    debug_pills: Optional[Dict[int, Tuple[str, str, str]]] = None,
) -> np.ndarray:
    """10. Light-Editorial Python IDE Card with Focus Band, Typewriter & Debug Value Pills."""
    if lines is None:
        lines = DEFAULT_QUANT_CODE
    if debug_pills is None:
        debug_pills = {
            3: ("z = +2.34", "tint_cobalt", "cobalt"),
            5: ("TRIGGER: TRUE", "tint_emerald", "emerald"),
            6: ("size = 1.52x", "tint_marigold", "tangerine"),
        }

    card, (cx, cy, cw, ch) = create_elevated_card_canvas(
        w, h, radius=24, fill_hex="card_warm", fill_alpha=250, border_hex="hairline", accent_bar_hex="violet"
    )
    pil = bgra_to_pil_rgba(card)
    d = ImageDraw.Draw(pil)

    tb_h = 54
    d.rounded_rectangle([cx + 12, cy + 12, cx + cw - 12, cy + tb_h], radius=14, fill=hex_to_rgba("surface_soft"))
    for i, cdot in enumerate(["coral", "marigold", "emerald"]):
        dx = cx + 30 + i * 18
        dy = cy + 33
        d.ellipse([dx - 5, dy - 5, dx + 5, dy + 5], fill=hex_to_rgba(cdot))

    draw_pill(d, cx + 96, cy + 19, filename, FONTS.get("mono_code", 13),
              "white", "ink", border_hex="hairline", icon="code", pad_x=12, pad_y=4)
    draw_pill(d, cx + cw - 148, cy + 19, "PYTHON 3.12", FONTS.get("ui_rounded", 11),
              "tint_violet", "violet", icon="bolt", pad_x=10, pad_y=4)

    n_lines = len(lines)
    code_y0 = cy + tb_h + 20
    avail_h = ch - (tb_h + 36)
    line_h = min(40, max(28, avail_h / max(1, n_lines)))
    f_code = FONTS.get("mono_code", max(13, int(line_h * 0.44)))
    f_lnum = FONTS.get("mono_code_reg", max(11, int(line_h * 0.37)))

    focus_t = ease_in_out_cubic(clamp01((t - 0.30) / 0.42))
    active_row_f = lerp(0.0, float(focus_line), focus_t)
    if t > 0.25:
        fy = code_y0 + active_row_f * line_h
        d.rounded_rectangle([cx + 18, fy - 2, cx + cw - 18, fy + line_h - 4], radius=10,
                            fill=hex_to_rgba("tint_cobalt", 205),
                            outline=hex_to_rgba("cobalt", 90), width=1)
        d.rounded_rectangle([cx + 18, fy + 2, cx + 23, fy + line_h - 8], radius=3,
                            fill=hex_to_rgba("cobalt", 255))

    for idx, raw_line in enumerate(lines):
        loc = stagger(t, idx, n_lines, span=0.45)
        if loc <= 0.01:
            continue
        ly = code_y0 + idx * line_h
        cy_line = ly + line_h * 0.44

        dist_focus = abs(idx - active_row_f)
        focus_dim = 1.0 if focus_t < 0.1 else lerp(1.0, 0.48 if dist_focus > 0.7 else 1.0, focus_t)
        alpha = int(255 * clamp01(loc * 1.4) * focus_dim)

        draw_text_optically_centered_y(d, cx + 48, cy_line, f"{idx + 1:02d}", f_lnum,
                                       hex_to_rgba("muted", alpha), align_right=True)

        char_budget = max(1, int(round(len(raw_line) * ease_out_cubic(loc))))
        shown = raw_line[:char_budget]
        tokens = _tokenize_python_line(shown)
        tx = cx + 68
        f_code_sz = getattr(f_code, "size", 16)
        for tok, ckey in tokens:
            d.text((tx, ly + (line_h - f_code_sz) * 0.30), tok, font=f_code, fill=hex_to_rgba(ckey, alpha))
            tx += text_advance(d, tok, f_code)

        if 0.05 < loc < 0.96:
            d.rectangle([tx + 2, ly + 4, tx + 4, ly + line_h - 8], fill=hex_to_rgba("cobalt", 230))

        if idx in debug_pills and focus_t > 0.35:
            lbl, bg_h, fg_h = debug_pills[idx]
            pill_p = spring_overshoot(clamp01((t - 0.55 - idx * 0.03) / 0.25))
            if pill_p > 0.05:
                pw_est = text_advance(d, lbl, FONTS.get("mono_tabular", 12)) + 26
                draw_pill(d, cx + cw - 28 - pw_est, ly + 3, lbl, FONTS.get("mono_tabular", 12),
                          bg_h, fg_h, pad_x=10, pad_y=4, alpha=int(255 * clamp01(pill_p)))

    return pil_rgba_to_bgra(pil)


def render_quant_pipeline_card(
    w: int = 860,
    h: int = 330,
    t: float = 1.0,
) -> np.ndarray:
    """11. Animated 5-Node Signal Execution Flow with Cubic Bezier Wires & Packet Beads."""
    card, (cx, cy, cw, ch) = create_elevated_card_canvas(
        w, h, radius=24, fill_hex="white", border_hex="hairline", accent_bar_hex="cerulean"
    )
    pil = bgra_to_pil_rgba(card)
    d = ImageDraw.Draw(pil)

    d.text((cx + 28, cy + 20), "REAL-TIME EXECUTION PIPELINE",
           font=FONTS.get("display_sans", 21), fill=hex_to_rgba("ink"))
    draw_pill(d, cx + cw - 165, cy + 18, "LATENCY 1.8 MS", FONTS.get("mono_tabular", 12),
              "tint_emerald", "emerald", icon="bolt", pad_x=10, pad_y=4)

    nodes = [
        ("01 FEED",    "OHLCV + Tick",  "cerulean",  "tint_cerulean", "dot"),
        ("02 FEATURE", "Z-Score / EMA", "cobalt",    "tint_cobalt",   "code"),
        ("03 FILTER",  "Vol Regime",    "violet",    "tint_violet",   "target"),
        ("04 SIZER",   "Kelly Risk",    "tangerine", "tint_marigold", "star"),
        ("05 ROUTE",   "Smart Order",   "emerald",   "tint_emerald",  "check"),
    ]
    n = len(nodes)
    margin_x = 34
    avail_w = cw - 2 * margin_x
    node_w = min(185, (avail_w - 4 * 26) / n)
    gap = (avail_w - n * node_w) / (n - 1)
    node_h = 114
    ny = cy + 96

    centers = []
    for i in range(n):
        nx = cx + margin_x + i * (node_w + gap)
        y_off = -10 if i % 2 == 1 else 10
        centers.append((nx, ny + y_off, nx + node_w, ny + y_off + node_h))

    for i in range(n - 1):
        conn_p = ease_out_cubic(clamp01((t - 0.12 * i) / 0.35))
        if conn_p <= 0.02:
            continue
        x0, y0 = centers[i][2], 0.5 * (centers[i][1] + centers[i][3])
        x3, y3 = centers[i + 1][0], 0.5 * (centers[i + 1][1] + centers[i + 1][3])
        mx = 0.5 * (x0 + x3)
        pts = []
        steps = max(4, int(36 * conn_p))
        for k in range(steps + 1):
            u = (k / steps) * conn_p
            inv = 1.0 - u
            px = (inv**3)*x0 + 3*(inv**2)*u*mx + 3*inv*(u**2)*mx + (u**3)*x3
            py = (inv**3)*y0 + 3*(inv**2)*u*y0 + 3*inv*(u**2)*y3 + (u**3)*y3
            pts.append((px, py))
        d.line(pts, fill=hex_to_rgba("hairline_cool", 255), width=4, joint="curve")
        d.line(pts, fill=hex_to_rgba("cobalt", 170), width=2, joint="curve")

        target_sp = spring_overshoot(stagger(t, i + 1, n, span=0.45))
        if conn_p > 0.85 and target_sp > 0.3:
            bt = (t * 1.45 - i * 0.22) % 1.0
            inv = 1.0 - bt
            bx = (inv**3)*x0 + 3*(inv**2)*bt*mx + 3*inv*(bt**2)*mx + (bt**3)*x3
            by = (inv**3)*y0 + 3*(inv**2)*bt*y0 + 3*inv*(bt**2)*y3 + (bt**3)*y3
            d.ellipse([bx - 9, by - 9, bx + 9, by + 9], fill=hex_to_rgba("cobalt", 55))
            d.ellipse([bx - 5, by - 5, bx + 5, by + 5], fill=hex_to_rgba("cobalt", 255))

    for i, (tag, desc, fg, bg, icon) in enumerate(nodes):
        sp = spring_overshoot(stagger(t, i, n, span=0.45))
        if sp <= 0.05:
            continue
        alpha = int(255 * clamp01(sp))
        nx0, ny0, nx1, ny1 = centers[i]
        d.rounded_rectangle([nx0, ny0, nx1, ny1], radius=18,
                            fill=hex_to_rgba("white", alpha),
                            outline=hex_to_rgba(fg, alpha), width=2)
        d.rounded_rectangle([nx0 + 8, ny0 + 8, nx1 - 8, ny0 + 44], radius=12,
                            fill=hex_to_rgba(bg, alpha))
        draw_vector_icon(d, icon, nx0 + 26, ny0 + 26, 15, hex_to_rgba(fg, alpha))
        d.text((nx0 + 40, ny0 + 19), tag, font=FONTS.get("ui_rounded", 12), fill=hex_to_rgba(fg, alpha))
        d.text((nx0 + 12, ny0 + 58), desc, font=FONTS.get("display_sans", 14), fill=hex_to_rgba("ink", alpha))
        d.ellipse([nx0 + 14, ny1 - 18, nx0 + 22, ny1 - 10], fill=hex_to_rgba("emerald", alpha))
        d.text((nx0 + 28, ny1 - 21), "ACTIVE", font=FONTS.get("mono_tabular", 10), fill=hex_to_rgba("muted", alpha))

    d.rounded_rectangle([cx + 28, cy + ch - 52, cx + cw - 28, cy + ch - 18], radius=12,
                        fill=hex_to_rgba("surface_soft"))
    d.text((cx + 44, cy + ch - 42),
           "STREAM: NASDAQ L2   •   SHARPE: 2.84   •   SLIPPAGE MODEL: 1.5 BPS   •   SIGNALS: 4 LIVE",
           font=FONTS.get("mono_tabular", 12), fill=hex_to_rgba("slate"))

    return pil_rgba_to_bgra(pil)


def render_terminal_backtest_card(
    w: int = 860,
    h: int = 330,
    t: float = 1.0,
) -> np.ndarray:
    """12. Light Editorial Quant CLI Console Showing Live Vectorized Backtest Progress."""
    card, (cx, cy, cw, ch) = create_elevated_card_canvas(
        w, h, radius=24, fill_hex="card_warm", border_hex="hairline", accent_bar_hex="emerald"
    )
    pil = bgra_to_pil_rgba(card)
    d = ImageDraw.Draw(pil)

    draw_pill(d, cx + 26, cy + 20, "$ python backtest_runner.py --bars 250000",
              FONTS.get("mono_code", 13), "surface_soft", "ink", icon="play", pad_x=12, pad_y=5)
    p_run = ease_out_cubic(clamp01(t / 0.78))
    draw_pill(d, cx + cw - 140, cy + 20,
              "COMPLETED" if p_run >= 0.99 else f"RUN {int(p_run*100)}%",
              FONTS.get("mono_tabular", 12),
              "emerald" if p_run >= 0.99 else "tint_cobalt",
              "white" if p_run >= 0.99 else "cobalt", pad_x=11, pad_y=5)

    bx0, bx1, by = cx + 26, cx + cw - 26, cy + 72
    d.rounded_rectangle([bx0, by, bx1, by + 12], radius=6, fill=hex_to_rgba("surface_soft"))
    d.rounded_rectangle([bx0, by, max(bx0 + 12, lerp(bx0, bx1, p_run)), by + 12], radius=6,
                        fill=hex_to_rgba("emerald" if p_run >= 0.99 else "cobalt"))

    logs = [
        ("[00.12s] Loaded 250,000 OHLCV bars (NVDA, AAPL, QQQ, BTC)", "slate"),
        ("[00.31s] Vectorized EMA + Volatility Z-Score feature matrix", "cobalt"),
        ("[00.54s] Applied 1.5 bps slippage + dynamic Kelly risk sizing", "violet"),
        ("[00.78s] RESULT: CAGR +38.4%  |  Sharpe 2.84  |  MaxDD -4.1%", "emerald"),
    ]
    ly = cy + 106
    f_log = FONTS.get("mono_code", 14)
    for idx, (msg, ckey) in enumerate(logs):
        loc = stagger(t, idx, len(logs), 0.35)
        if loc <= 0.05:
            continue
        alpha = int(255 * clamp01(loc * 1.5))
        d.rounded_rectangle([cx + 26, ly, cx + cw - 26, ly + 40], radius=10,
                            fill=hex_to_rgba("tint_emerald" if idx == 3 else "surface_soft", int(alpha * 0.85)))
        d.text((cx + 42, ly + 11), msg, font=f_log, fill=hex_to_rgba(ckey, alpha))
        ly += 50

    return pil_rgba_to_bgra(pil)


# ==============================================================================
# 8. STORYTELLING, KINETIC TYPOGRAPHY & PRODUCTION GLUE (14+ COMPONENTS)
# ==============================================================================

def render_kinetic_title_block(
    w: int = 880,
    h: int = 230,
    t: float = 1.0,
    tag: str = "QUANT DEEP DIVE • EP 04",
    line1: str = "WHY 92% OF BREAKOUT",
    highlight_word: str = "STRATEGIES",
    line2_suffix: str = "FAIL",
    accent_hex: str = "cobalt",
) -> np.ndarray:
    """13. Masked Slide-Up Headline + Animated Marigold Highlighter + Wavy Coral Underline."""
    pil = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(pil)

    p_tag = spring_overshoot(clamp01(t / 0.35))
    if p_tag > 0.05:
        draw_pill(d, 20, lerp(-16, 12, p_tag), tag, FONTS.get("ui_rounded", 13),
                  "tint_cobalt", accent_hex, icon="bolt", pad_x=13, pad_y=5,
                  alpha=int(255 * clamp01(p_tag)))

    f_big = FONTS.get("display_sans", 48)
    f_serif = FONTS.get("serif_italic", 52)

    p1 = ease_out_expo(clamp01((t - 0.10) / 0.42))
    if p1 > 0.02:
        layer1 = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d1 = ImageDraw.Draw(layer1)
        y1 = 56 + (1.0 - p1) * 44
        d1.text((20, y1), line1, font=f_big, fill=hex_to_rgba("ink", int(255 * p1)))
        mask1 = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask1).rectangle([0, 52, w, 120], fill=255)
        layer1.putalpha(Image.composite(layer1.getchannel("A"), Image.new("L", (w, h), 0), mask1))
        pil = Image.alpha_composite(pil, layer1)
        d = ImageDraw.Draw(pil)

    p2 = ease_out_expo(clamp01((t - 0.24) / 0.44))
    p_hi = ease_out_cubic(clamp01((t - 0.42) / 0.35))
    if p2 > 0.02:
        hw = text_advance(d, highlight_word, f_serif)
        y2 = 122 + (1.0 - p2) * 42

        if p_hi > 0.02:
            hx0, hx1 = 16, 16 + (hw + 22) * p_hi
            d.rounded_rectangle([hx0, y2 + 2, hx1, y2 + 52], radius=12,
                                fill=hex_to_rgba("marigold", 125))

        d.text((24, y2), highlight_word, font=f_serif, fill=hex_to_rgba(accent_hex, int(255 * p2)))
        d.text((24 + hw + 22, y2 + 2), line2_suffix, font=f_big, fill=hex_to_rgba("ink", int(255 * p2)))

        p_wave = clamp01((t - 0.55) / 0.35)
        if p_wave > 0.02:
            sw = text_advance(d, line2_suffix, f_big)
            wx0 = 24 + hw + 22
            pts = []
            steps = max(4, int(40 * p_wave))
            for i in range(steps + 1):
                u = (i / steps) * p_wave
                wx = wx0 + u * sw
                wy = y2 + 64 + 4.5 * math.sin(u * 6.0 * math.pi)
                pts.append((wx, wy))
            d.line(pts, fill=hex_to_rgba("coral", 240), width=5, joint="curve")

    return pil_rgba_to_bgra(pil)


def render_lower_third_badge(
    w: int = 540,
    h: int = 112,
    t: float = 1.0,
    name: str = "QUANT ATELIER",
    subtitle: str = "Algorithmic Market Breakdown • S02E08",
    monogram: str = "QA",
    accent_hex: str = "cobalt",
) -> np.ndarray:
    """14. Frosted Spatial Lower-Third Speaker / Episode Badge."""
    p = spring_overshoot(clamp01(t / 0.55))
    card, (cx, cy, cw, ch) = create_elevated_card_canvas(
        w, h, radius=24, fill_hex="white", fill_alpha=246, border_hex="hairline", shadow_pad=22
    )
    pil = bgra_to_pil_rgba(card)
    d = ImageDraw.Draw(pil)

    ax, ay, ar = cx + 50, cy + ch // 2, 30
    d.ellipse([ax - ar, ay - ar, ax + ar, ay + ar], fill=hex_to_rgba(accent_hex))
    draw_text_optically_centered_y(d, ax, ay, monogram, FONTS.get("display_sans", 22),
                                   hex_to_rgba("white"), align_center=True)

    pulse = 0.5 + 0.5 * idle_wave(t, speed=1.5)
    lx, ly = cx + 98, cy + 28
    d.ellipse([lx - 7 - pulse * 3, ly - 7 - pulse * 3, lx + 7 + pulse * 3, ly + 7 + pulse * 3],
              fill=hex_to_rgba("emerald", 60))
    d.ellipse([lx - 4, ly - 4, lx + 4, ly + 4], fill=hex_to_rgba("emerald"))
    d.text((lx + 14, cy + 19), "LIVE STRATEGY BRIEFING", font=FONTS.get("ui_rounded", 12),
           fill=hex_to_rgba("emerald"))

    d.text((cx + 94, cy + 40), name, font=FONTS.get("display_sans", 23), fill=hex_to_rgba("ink"))
    d.text((cx + 94, cy + 72), subtitle, font=FONTS.get("body", 14), fill=hex_to_rgba("slate"))

    bgra = pil_rgba_to_bgra(pil)
    if p < 0.99:
        bgra[:, :, 3] = (bgra[:, :, 3].astype(np.float32) * clamp01(p * 1.4)).astype(np.uint8)
    return bgra


def render_callout_annotation(
    w: int = 380,
    h: int = 190,
    t: float = 1.0,
    note: str = "Liquidity Sweep Here!",
    sub: str = "Institutions absorb stops",
    accent_hex: str = "coral",
    arrow_to: Tuple[float, float] = (340, 165),
) -> np.ndarray:
    """15. Sticky Margin Callout Note + Animated Curved Bezier Pointer Arrow."""
    pil = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(pil)

    pop = spring_overshoot(clamp01(t / 0.45))
    if pop > 0.05:
        alpha = int(255 * clamp01(pop))
        d.rounded_rectangle([14, 14, 268, 92], radius=16, fill=hex_to_rgba("tint_marigold", alpha),
                            outline=hex_to_rgba("marigold", alpha), width=2)
        draw_vector_icon(d, "bolt", 34, 38, 16, hex_to_rgba(accent_hex, alpha))
        d.text((50, 26), note, font=FONTS.get("display_sans", 17), fill=hex_to_rgba("ink", alpha))
        d.text((28, 56), sub, font=FONTS.get("handwritten", 16), fill=hex_to_rgba("slate", alpha))

    arr_p = clamp01((t - 0.22) / 0.50)
    draw_bezier_arrow_pil(d, (210, 92), (245, 155), arrow_to, arr_p, color_hex=accent_hex, width=4, head_size=14)
    return pil_rgba_to_bgra(pil)


def render_kpi_stat_grid(
    w: int = 1240,
    h: int = 148,
    t: float = 1.0,
) -> np.ndarray:
    """16. 4-Card Kinetic KPI Strip with Rolling Numbers & Sparklines."""
    pil = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    stats = [
        ("NET PROFIT",   42890.0, "${:,.0f}", "+28.4%",   "emerald",   "tint_emerald",  [12, 16, 15, 22, 27, 34, 42]),
        ("SHARPE RATIO", 2.84,    "{:.2f}",   "TOP 1%",   "cobalt",    "tint_cobalt",   [14, 18, 21, 20, 25, 28, 30]),
        ("WIN RATE",     67.4,    "{:.1f}%",  "+4.2%",    "violet",    "tint_violet",   [20, 22, 24, 21, 26, 29, 31]),
        ("MAX DRAWDOWN", -3.8,    "{:.1f}%",  "LOW RISK", "tangerine", "tint_marigold", [26, 22, 24, 18, 19, 15, 14]),
    ]
    n = len(stats)
    gap = 20
    cw = (w - gap * (n - 1)) // n
    for i, (label, target_val, fmt, badge, fg, bg, spark) in enumerate(stats):
        loc = spring_overshoot(stagger(t, i, n, span=0.45))
        if loc <= 0.04:
            continue
        card, (cx, cy, icw, ich) = create_elevated_card_canvas(
            cw - 16, h - 24, radius=20, fill_hex="white", border_hex="hairline", shadow_pad=8
        )
        cpil = bgra_to_pil_rgba(card)
        cd = ImageDraw.Draw(cpil)

        cd.text((cx + 18, cy + 16), label, font=FONTS.get("ui_rounded", 12), fill=hex_to_rgba("muted"))
        val_now = target_val * clamp01(ease_out_cubic(stagger(t, i, n, span=0.65)))
        cd.text((cx + 18, cy + 40), fmt.format(val_now), font=FONTS.get("mono_tabular", 27),
                fill=hex_to_rgba("ink"))
        draw_pill(cd, cx + 18, cy + 82, badge, FONTS.get("ui_rounded", 11), bg, fg, pad_x=9, pad_y=3)

        sx0, sx1 = cx + icw - 92, cx + icw - 18
        sy0, sy1 = cy + 66, cy + 104
        smin, smax = min(spark), max(spark)
        pts = []
        for j, sv in enumerate(spark):
            u = j / max(1, len(spark) - 1)
            px = lerp(sx0, sx1, u)
            py = sy1 - ((sv - smin) / max(1e-5, smax - smin)) * (sy1 - sy0)
            pts.append((px, py))
        k = max(2, int(len(pts) * clamp01(loc)))
        cd.line(pts[:k], fill=hex_to_rgba(fg), width=3, joint="curve")

        arr = pil_rgba_to_bgra(cpil)
        arr[:, :, 3] = (arr[:, :, 3].astype(np.float32) * clamp01(loc)).astype(np.uint8)
        pil.alpha_composite(bgra_to_pil_rgba(arr), (i * (cw + gap), 4))

    return pil_rgba_to_bgra(pil)


def render_trade_execution_toast(
    w: int = 440,
    h: int = 110,
    t: float = 1.0,
    title: str = "ORDER FILLED • LONG NVDA",
    detail: str = "500 Shares @ $126.40  |  Risk 0.75%",
    pnl_pill: str = "+$4,850",
) -> np.ndarray:
    """17. Spring-Pop Order Fill Notification Toast with Confetti Particle Burst."""
    p = spring_overshoot(clamp01(t / 0.50))
    card, (cx, cy, cw, ch) = create_elevated_card_canvas(
        w, h, radius=22, fill_hex="white", border_hex="emerald", border_width=2, shadow_pad=20
    )
    pil = bgra_to_pil_rgba(card)
    d = ImageDraw.Draw(pil)

    ix, iy = cx + 44, cy + ch // 2
    d.ellipse([ix - 22, iy - 22, ix + 22, iy + 22], fill=hex_to_rgba("tint_emerald"))
    if p > 0.35:
        draw_vector_icon(d, "check", ix, iy, 22, hex_to_rgba("emerald"))

    d.text((cx + 80, cy + 22), title, font=FONTS.get("display_sans", 16), fill=hex_to_rgba("ink"))
    d.text((cx + 80, cy + 48), detail, font=FONTS.get("mono_tabular", 12), fill=hex_to_rgba("slate"))
    draw_pill(d, cx + cw - 98, cy + 18, pnl_pill, FONTS.get("mono_tabular", 13),
              "emerald", "white", pad_x=10, pad_y=4)

    if 0.35 < t < 0.95:
        burst_p = (t - 0.35) / 0.60
        fade = int(255 * (1.0 - burst_p))
        for k, col_k in enumerate(["emerald", "marigold", "cobalt", "coral", "violet"]):
            ang = k * (2 * math.pi / 5) + 0.4
            dist = 24 + 26 * ease_out_cubic(burst_p)
            bx = ix + math.cos(ang) * dist
            by = iy + math.sin(ang) * dist
            d.ellipse([bx - 3, by - 3, bx + 3, by + 3], fill=hex_to_rgba(col_k, fade))

    bgra = pil_rgba_to_bgra(pil)
    if p < 0.99:
        bgra[:, :, 3] = (bgra[:, :, 3].astype(np.float32) * clamp01(p * 1.5)).astype(np.uint8)
    return bgra


def render_macro_catalyst_card(
    w: int = 560,
    h: int = 260,
    t: float = 1.0,
    source: str = "FEDERAL RESERVE • FOMC",
    headline: str = "25 BPS RATE CUT CONFIRMED",
    body: str = "Powell signals data-dependent easing path; volatility compresses across growth tech.",
    stamp: str = "BULLISH CATALYST",
) -> np.ndarray:
    """18. Broadsheet Macro News Card + Tilted Ink Stamp Slam."""
    card, (cx, cy, cw, ch) = create_elevated_card_canvas(
        w, h, radius=24, fill_hex="card_warm", border_hex="hairline", accent_bar_hex="coral"
    )
    pil = bgra_to_pil_rgba(card)
    d = ImageDraw.Draw(pil)

    draw_pill(d, cx + 24, cy + 22, source, FONTS.get("ui_rounded", 12),
              "tint_coral", "coral", icon="bolt", pad_x=11, pad_y=4)
    d.text((cx + 24, cy + 62), headline, font=FONTS.get("serif_editorial", 26), fill=hex_to_rgba("ink"))
    wrapped = textwrap.wrap(body, width=48)
    for wi, wline in enumerate(wrapped[:3]):
        d.text((cx + 24, cy + 104 + wi * 24), wline, font=FONTS.get("body", 15), fill=hex_to_rgba("slate"))

    st_p = spring_overshoot(clamp01((t - 0.35) / 0.32), decay=5.5, freq=2.8)
    if st_p > 0.05:
        scale = lerp(1.65, 1.0, clamp01(st_p))
        sw, sh = 240, 56
        stamp_img = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
        ds = ImageDraw.Draw(stamp_img)
        ds.rounded_rectangle([4, 4, sw - 4, sh - 4], radius=10,
                             fill=hex_to_rgba("tint_emerald", 230),
                             outline=hex_to_rgba("emerald", 255), width=4)
        draw_text_optically_centered_y(ds, sw // 2, sh // 2, stamp, FONTS.get("display_sans", 19),
                                       hex_to_rgba("emerald"), align_center=True)
        rot = stamp_img.rotate(-8, resample=RESAMPLE_BICUBIC, expand=True)
        rw = max(10, int(rot.width * scale))
        rh = max(10, int(rot.height * scale))
        rot_s = rot.resize((rw, rh), RESAMPLE_LANCZOS)
        pil.alpha_composite(rot_s, (cx + cw - rw - 24, cy + ch - rh - 20))

    return pil_rgba_to_bgra(pil)


def render_hook_poll_card(
    w: int = 520,
    h: int = 330,
    t: float = 1.0,
    question: str = "WHAT HAPPENS NEXT?",
    options: Optional[List[Tuple[str, str, bool]]] = None,
) -> np.ndarray:
    """19. Interactive Retention Quiz Card with Countdown Progress Bar & Answer Reveal."""
    if options is None:
        options = [
            ("A", "Immediate Breakout Long", False),
            ("B", "Stop Hunt Sweep -> Reversal", True),
            ("C", "Sideways Range Chop", False),
        ]
    card, (cx, cy, cw, ch) = create_elevated_card_canvas(
        w, h, radius=24, fill_hex="white", border_hex="hairline", accent_bar_hex="tangerine"
    )
    pil = bgra_to_pil_rgba(card)
    d = ImageDraw.Draw(pil)

    draw_pill(d, cx + 24, cy + 20, "READ THE TAPE", FONTS.get("ui_rounded", 11),
              "tint_marigold", "tangerine", icon="target", pad_x=10, pad_y=4)
    d.text((cx + 24, cy + 54), question, font=FONTS.get("display_sans", 24), fill=hex_to_rgba("ink"))

    cd = clamp01(t / 0.72)
    bar_x0, bar_x1, bar_y = cx + 24, cx + cw - 24, cy + 94
    d.rounded_rectangle([bar_x0, bar_y, bar_x1, bar_y + 8], radius=4, fill=hex_to_rgba("surface_soft"))
    if cd > 0.01:
        d.rounded_rectangle([bar_x0, bar_y, max(bar_x0 + 8, lerp(bar_x0, bar_x1, cd)), bar_y + 8], radius=4,
                            fill=hex_to_rgba("tangerine" if cd < 0.99 else "emerald"))

    reveal = clamp01((t - 0.72) / 0.22)
    oy = cy + 118
    for idx, (letter, label, is_ans) in enumerate(options):
        sp = spring_overshoot(stagger(t, idx, len(options), 0.40))
        if sp <= 0.05:
            oy += 62
            continue
        is_lit = is_ans and reveal > 0.25
        bg = "tint_emerald" if is_lit else "surface_soft"
        bd = "emerald" if is_lit else "hairline"
        d.rounded_rectangle([cx + 24, oy, cx + cw - 24, oy + 50], radius=14,
                            fill=hex_to_rgba(bg), outline=hex_to_rgba(bd), width=2 if is_lit else 1)
        draw_pill(d, cx + 34, oy + 10, letter, FONTS.get("mono_tabular", 14),
                  "emerald" if is_lit else "white", "white" if is_lit else "ink", pad_x=10, pad_y=4)
        d.text((cx + 80, oy + 15), label, font=FONTS.get("display_sans", 16), fill=hex_to_rgba("ink"))
        if is_lit:
            draw_pill(d, cx + cw - 118, oy + 11, "CORRECT", FONTS.get("ui_rounded", 11),
                      "emerald", "white", icon="check", pad_x=9, pad_y=4)
        oy += 62

    return pil_rgba_to_bgra(pil)


def render_bull_vs_bear_card(
    w: int = 840,
    h: int = 330,
    t: float = 1.0,
    topic: str = "NVDA EARNINGS SETUP: BULL vs BEAR",
) -> np.ndarray:
    """20. Split Bull vs. Bear Thesis Debate Card for Market Analysis Videos."""
    card, (cx, cy, cw, ch) = create_elevated_card_canvas(
        w, h, radius=24, fill_hex="white", border_hex="hairline"
    )
    pil = bgra_to_pil_rgba(card)
    d = ImageDraw.Draw(pil)

    d.text((cx + 26, cy + 20), topic, font=FONTS.get("display_sans", 21), fill=hex_to_rgba("ink"))
    draw_pill(d, cx + cw - 150, cy + 18, "THESIS MATRIX", FONTS.get("ui_rounded", 12),
              "tint_cobalt", "cobalt", pad_x=10, pad_y=4)

    half_w = (cw - 68) // 2
    by0, by1 = cy + 68, cy + ch - 26
    p_l = spring_overshoot(clamp01(t / 0.55))
    p_r = spring_overshoot(clamp01((t - 0.14) / 0.55))

    if p_l > 0.05:
        a = int(255 * clamp01(p_l))
        d.rounded_rectangle([cx + 24, by0, cx + 24 + half_w, by1], radius=18, fill=hex_to_rgba("tint_emerald", a))
        draw_pill(d, cx + 40, by0 + 16, "BULL CASE (+68%)", FONTS.get("ui_rounded", 12),
                  "emerald", "white", icon="up", pad_x=10, pad_y=4, alpha=a)
        bullets = ["AI Capex up +42% YoY", "Call skew surges above 1.8", "Clean demand bounce @ $120"]
        for k, bt in enumerate(bullets):
            draw_vector_icon(d, "check", cx + 48, by0 + 72 + k * 46, 14, hex_to_rgba("emerald", a))
            d.text((cx + 66, by0 + 63 + k * 46), bt, font=FONTS.get("body_bold", 15), fill=hex_to_rgba("ink", a))

    d.ellipse([cx + cw // 2 - 20, (by0 + by1) // 2 - 20, cx + cw // 2 + 20, (by0 + by1) // 2 + 20],
              fill=hex_to_rgba("ink"))
    draw_text_optically_centered_y(d, cx + cw // 2, (by0 + by1) // 2, "VS",
                                   FONTS.get("ui_rounded", 13), hex_to_rgba("white"), align_center=True)

    if p_r > 0.05:
        a = int(255 * clamp01(p_r))
        rx0 = cx + cw - 24 - half_w
        d.rounded_rectangle([rx0, by0, rx0 + half_w, by1], radius=18, fill=hex_to_rgba("tint_coral", a))
        draw_pill(d, rx0 + 16, by0 + 16, "BEAR CASE (-32%)", FONTS.get("ui_rounded", 12),
                  "coral", "white", icon="down", pad_x=10, pad_y=4, alpha=a)
        bullets = ["Priced at 38x fwd earnings", "Supply chain margin squeeze", "Gap fill risk down to $108"]
        for k, bt in enumerate(bullets):
            draw_vector_icon(d, "bolt", rx0 + 24, by0 + 72 + k * 46, 14, hex_to_rgba("coral", a))
            d.text((rx0 + 42, by0 + 63 + k * 46), bt, font=FONTS.get("body_bold", 15), fill=hex_to_rgba("ink", a))

    return pil_rgba_to_bgra(pil)


def render_flashcard_concept_card(
    w: int = 560,
    h: int = 310,
    t: float = 1.0,
    term: str = "SHARPE RATIO",
    formula: str = "S = (Rp - Rf) / σp",
    plain_english: str = "Measures how much extra return you earn per unit of portfolio volatility.",
    benchmark: str = "> 2.0 = INSTITUTIONAL GRADE",
) -> np.ndarray:
    """21. Educational Quant Concept Flashcard with Formula Pill & Benchmark Tag."""
    card, (cx, cy, cw, ch) = create_elevated_card_canvas(
        w, h, radius=26, fill_hex="card_warm", border_hex="hairline", accent_bar_hex="cobalt"
    )
    pil = bgra_to_pil_rgba(card)
    d = ImageDraw.Draw(pil)

    draw_pill(d, cx + 26, cy + 22, "QUANT CONCEPT CARD", FONTS.get("ui_rounded", 11),
              "tint_cobalt", "cobalt", icon="star", pad_x=10, pad_y=4)
    d.text((cx + 26, cy + 56), term, font=FONTS.get("serif_display", 30), fill=hex_to_rgba("ink"))

    p_f = spring_overshoot(clamp01((t - 0.15) / 0.45))
    if p_f > 0.05:
        d.rounded_rectangle([cx + 26, cy + 104, cx + cw - 26, cy + 162], radius=16,
                            fill=hex_to_rgba("tint_cobalt", int(230 * clamp01(p_f))))
        draw_text_optically_centered_y(d, cx + cw * 0.5, cy + 133, formula,
                                       FONTS.get("mono_tabular", 22), hex_to_rgba("cobalt"), align_center=True)

    wrapped = textwrap.wrap(plain_english, width=48)
    for wi, wline in enumerate(wrapped[:2]):
        d.text((cx + 26, cy + 180 + wi * 24), wline, font=FONTS.get("body", 15), fill=hex_to_rgba("slate"))

    draw_pill(d, cx + 26, cy + ch - 52, benchmark, FONTS.get("ui_rounded", 12),
              "tint_emerald", "emerald", icon="check", pad_x=12, pad_y=5)
    return pil_rgba_to_bgra(pil)


def render_live_ticker_tape(
    w: int = 1920,
    h: int = 52,
    t: float = 0.0,
) -> np.ndarray:
    """22. Seamless Always-Moving Bright Matisse Pill-Ribbon Market Ticker Bar."""
    pil = Image.new("RGBA", (w, h), hex_to_rgba("white", 242))
    d = ImageDraw.Draw(pil)
    d.line([(0, 0), (w, 0)], fill=hex_to_rgba("hairline"), width=2)
    d.line([(0, h - 1), (w, h - 1)], fill=hex_to_rgba("hairline"), width=2)

    items = [
        ("NVDA", "$134.80", "+4.8%", True),
        ("SPY",  "$592.10", "+1.2%", True),
        ("BTC",  "$94,210", "+5.9%", True),
        ("QQQ",  "$511.45", "+1.8%", True),
        ("VIX",  "13.42",   "-6.4%", False),
        ("XAU",  "$2,742",  "+0.9%", True),
        ("TSLA", "$318.20", "+3.1%", True),
    ]
    item_w = 290
    total_loop = len(items) * item_w
    offset = int((t * 360.0) % total_loop)
    f_sym = FONTS.get("display_sans", 15)
    f_num = FONTS.get("mono_tabular", 14)

    for rep in range(2):
        for i, (sym, pr, pct, is_up) in enumerate(items):
            x = i * item_w - offset + rep * total_loop
            if x < -item_w or x > w + 40:
                continue
            draw_text_optically_centered_y(d, x + 16, h * 0.5, sym, f_sym, hex_to_rgba("ink"))
            draw_text_optically_centered_y(d, x + 76, h * 0.5, pr, f_num, hex_to_rgba("slate"))
            draw_pill(d, x + 160, 10, pct, FONTS.get("mono_tabular", 12),
                      "tint_emerald" if is_up else "tint_coral",
                      "emerald" if is_up else "coral",
                      icon="up" if is_up else "down", pad_x=9, pad_y=4)
            d.ellipse([x + item_w - 14, h * 0.5 - 2, x + item_w - 10, h * 0.5 + 2], fill=hex_to_rgba("hairline"))

    return pil_rgba_to_bgra(pil)


def render_endscreen_cta_card(
    w: int = 620,
    h: int = 210,
    t: float = 1.0,
    next_title: str = "HOW I AUTOMATED KELLY SIZING IN PYTHON",
    cta_label: str = "WATCH NEXT EPISODE",
) -> np.ndarray:
    """23. Editorial 'Watch Next Episode + Subscribe' End-Screen Overlay Card."""
    card, (cx, cy, cw, ch) = create_elevated_card_canvas(
        w, h, radius=26, fill_hex="white", border_hex="cobalt", border_width=2, accent_bar_hex="cobalt"
    )
    pil = bgra_to_pil_rgba(card)
    d = ImageDraw.Draw(pil)

    d.rounded_rectangle([cx + 20, cy + 26, cx + 224, cy + ch - 26], radius=18, fill=hex_to_rgba("tint_cobalt"))
    d.ellipse([cx + 96, cy + ch // 2 - 26, cx + 148, cy + ch // 2 + 26], fill=hex_to_rgba("cobalt"))
    draw_vector_icon(d, "play", cx + 124, cy + ch // 2, 22, hex_to_rgba("white"))

    draw_pill(d, cx + 244, cy + 26, cta_label, FONTS.get("ui_rounded", 11),
              "tint_marigold", "tangerine", icon="star", pad_x=10, pad_y=4)
    wrapped = textwrap.wrap(next_title, width=26)
    for wi, wline in enumerate(wrapped[:2]):
        d.text((cx + 244, cy + 64 + wi * 28), wline, font=FONTS.get("display_sans", 21), fill=hex_to_rgba("ink"))

    draw_pill(d, cx + 244, cy + ch - 62, "SUBSCRIBE FOR FULL SERIES", FONTS.get("ui_rounded", 12),
              "ink", "white", icon="bolt", pad_x=14, pad_y=7)
    return pil_rgba_to_bgra(pil)


def render_cursor_overlay(
    w: int,
    h: int,
    t: float,
    p0: Tuple[float, float],
    p_ctrl: Tuple[float, float],
    p1: Tuple[float, float],
    click_t: float = 0.65,
    marquee_rect: Optional[Tuple[int, int, int, int]] = None,
) -> np.ndarray:
    """24. Animated Vector Cursor with Curved Glide, Optional Drag Marquee & Click Ripple."""
    pil = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(pil)

    u = ease_in_out_cubic(clamp01(t / max(1e-4, click_t)))
    inv = 1.0 - u
    cx = inv * inv * p0[0] + 2 * inv * u * p_ctrl[0] + u * u * p1[0]
    cy = inv * inv * p0[1] + 2 * inv * u * p_ctrl[1] + u * u * p1[1]

    if marquee_rect and t > 0.25:
        mx0, my0, mx1, my1 = marquee_rect
        mp = ease_out_cubic(clamp01((t - 0.25) / 0.55))
        bx1, by1 = lerp(mx0, mx1, mp), lerp(my0, my1, mp)
        d.rounded_rectangle([mx0, my0, bx1, by1], radius=10,
                            fill=hex_to_rgba("cobalt", 30), outline=hex_to_rgba("cobalt", 210), width=2)
        cx, cy = bx1, by1

    if t >= click_t:
        rp = clamp01((t - click_t) / 0.35)
        rad = 8 + 38 * ease_out_cubic(rp)
        fade = int(200 * (1.0 - rp))
        d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=hex_to_rgba("cobalt", fade), width=3)

    ptr = [(cx, cy), (cx, cy + 28), (cx + 8, cy + 21), (cx + 15, cy + 32),
           (cx + 20, cy + 29), (cx + 13, cy + 18), (cx + 22, cy + 17)]
    sh_ptr = [(px + 2, py + 4) for px, py in ptr]
    d.polygon(sh_ptr, fill=(20, 26, 48, 55))
    d.polygon(ptr, fill=hex_to_rgba("ink"), outline=hex_to_rgba("white"), width=2)
    return pil_rgba_to_bgra(pil)


def render_chapter_timeline_bar(
    w: int = 1760,
    h: int = 64,
    t: float = 0.62,
    chapters: Optional[List[str]] = None,
) -> np.ndarray:
    """25. YouTube Top Chapter Scrubber Progress Bar."""
    if chapters is None:
        chapters = ["01 THE HOOK", "02 EDGE LOGIC", "03 PYTHON CODE", "04 BACKTEST", "05 LIVE EXECUTION"]
    card, (cx, cy, cw, ch) = create_elevated_card_canvas(
        w, h, radius=20, fill_hex="white", fill_alpha=242, border_hex="hairline", shadow_pad=14
    )
    pil = bgra_to_pil_rgba(card)
    d = ImageDraw.Draw(pil)

    n = len(chapters)
    seg_w = (cw - 32) / n
    active_f = clamp01(t) * n
    for i, label in enumerate(chapters):
        sx = cx + 16 + i * seg_w
        fill_f = clamp01(active_f - i)
        is_cur = i <= active_f < i + 1
        d.rounded_rectangle([sx + 4, cy + 38, sx + seg_w - 4, cy + 46], radius=4,
                            fill=hex_to_rgba("surface_soft"))
        if fill_f > 0.01:
            fw = max(8.0, (seg_w - 8) * fill_f)
            d.rounded_rectangle([sx + 4, cy + 38, sx + 4 + fw, cy + 46], radius=4,
                                fill=hex_to_rgba("cobalt" if is_cur else "emerald"))
        d.text((sx + 6, cy + 14), label, font=FONTS.get("ui_rounded", 12),
               fill=hex_to_rgba("cobalt" if is_cur else ("ink" if fill_f >= 1.0 else "muted")))

    return pil_rgba_to_bgra(pil)


def render_video_pip_frame(
    w: int = 440,
    h: int = 290,
    t: float = 1.0,
    speaker_label: str = "HOST CAM • 4K",
    webcam_bgr: Optional[np.ndarray] = None,
) -> np.ndarray:
    """26. Picture-in-Picture Host Webcam / B-Roll Container Frame."""
    card, (cx, cy, cw, ch) = create_elevated_card_canvas(
        w, h, radius=26, fill_hex="white", border_hex="cobalt", border_width=3, shadow_pad=22
    )
    pil = bgra_to_pil_rgba(card)
    d = ImageDraw.Draw(pil)

    ix0, iy0, ix1, iy1 = cx + 10, cy + 10, cx + cw - 10, cy + ch - 10
    if webcam_bgr is not None:
        resized = cv2.resize(webcam_bgr, (ix1 - ix0, iy1 - iy0))
        rgb = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)).convert("RGBA")
        mask = Image.new("L", (ix1 - ix0, iy1 - iy0), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, ix1 - ix0, iy1 - iy0], radius=18, fill=255)
        pil.paste(rgb, (ix0, iy0), mask)
    else:
        d.rounded_rectangle([ix0, iy0, ix1, iy1], radius=18, fill=hex_to_rgba("tint_cobalt"))
        scx, scy = (ix0 + ix1) // 2, (iy0 + iy1) // 2 + 12
        d.ellipse([scx - 32, scy - 64, scx + 32, scy], fill=hex_to_rgba("cobalt", 65))
        d.pieslice([scx - 68, scy + 8, scx + 68, scy + 112], 180, 360, fill=hex_to_rgba("cobalt", 65))
        draw_text_optically_centered_y(d, scx, iy1 - 24, "DROP WEBCAM / B-ROLL HERE",
                                       FONTS.get("ui_rounded", 12), hex_to_rgba("cobalt"), align_center=True)

    draw_pill(d, ix0 + 12, iy0 + 12, speaker_label, FONTS.get("ui_rounded", 11),
              "white", "ink", icon="dot", pad_x=10, pad_y=4)
    return pil_rgba_to_bgra(pil)


def render_matisse_transition_wipe(
    w: int = 1920,
    h: int = 1080,
    t: float = 0.5,
) -> np.ndarray:
    """27. 4-Layer Slanted Matisse Paper-Cutout Wipe Scene Transition."""
    pil = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(pil)

    layers = [
        ("marigold", 0.00),
        ("cobalt",   0.08),
        ("coral",    0.16),
        ("cream",    0.24),
    ]
    skew = int(w * 0.15)
    for color_key, delay in layers:
        u = clamp01((t - delay) / 0.74)
        if u <= 0.0 or u >= 1.0:
            continue
        e = ease_in_out_cubic(u)
        left_x = lerp(-w * 1.10, w + skew, e)
        right_x = left_x + w * 1.15
        pts = [
            (left_x, 0),
            (right_x, 0),
            (right_x - skew, h),
            (left_x - skew, h),
        ]
        d.polygon(pts, fill=hex_to_rgba(color_key, 255))
    return pil_rgba_to_bgra(pil)


def render_typography_palette_showcase(w: int = 1480, h: int = 920) -> np.ndarray:
    """28. Reference Brand Sheet Displaying All 18 Curated Fonts & Matisse Color Swatches."""
    card, (cx, cy, cw, ch) = create_elevated_card_canvas(
        w - 60, h - 60, radius=28, fill_hex="white", border_hex="hairline", accent_bar_hex="coral"
    )
    pil = bgra_to_pil_rgba(card)
    d = ImageDraw.Draw(pil)

    d.text((cx + 32, cy + 26), "ATELIER QUANT • 18-FONT SUITE & MATISSE COLOR PALETTE",
           font=FONTS.get("display_sans", 26), fill=hex_to_rgba("ink"))
    draw_pill(d, cx + cw - 245, cy + 24, "2040 LIGHT EDITORIAL", FONTS.get("ui_rounded", 13),
              "tint_coral", "coral", icon="star", pad_x=12, pad_y=5)

    swatches = [
        ("COBALT", "cobalt"), ("EMERALD", "emerald"), ("CORAL", "coral"),
        ("MARIGOLD", "marigold"), ("VIOLET", "violet"), ("TANGERINE", "tangerine"),
        ("CERULEAN", "cerulean"), ("ROSE", "rose"),
    ]
    sx = cx + 32
    sy = cy + 78
    sw = (cw - 64 - 7 * 14) // 8
    for name, ckey in swatches:
        d.rounded_rectangle([sx, sy, sx + sw, sy + 50], radius=14, fill=hex_to_rgba(ckey))
        d.text((sx + 4, sy + 56), f"{name}  {PALETTE[ckey]}", font=FONTS.get("mono_tabular", 10),
               fill=hex_to_rgba("slate"))
        sx += sw + 14

    roles = list(GOOGLE_FONTS_MANIFEST.items())
    fy0 = cy + 162
    col_w = (cw - 84) // 2
    for idx, (role, spec) in enumerate(roles):
        c_idx = idx // 9
        r_idx = idx % 9
        rx = cx + 32 + c_idx * (col_w + 20)
        ry = fy0 + r_idx * 70
        d.rounded_rectangle([rx, ry, rx + col_w, ry + 60], radius=14, fill=hex_to_rgba("surface_soft"))
        tag_txt = f"{spec['family']} ({spec['cat']})"
        d.text((rx + 14, ry + 7), tag_txt, font=FONTS.get("ui_rounded", 11), fill=hex_to_rgba("cobalt"))
        sample = "+$42,890  NVDA Breakout Alpha 2.84"
        d.text((rx + 14, ry + 25), sample, font=FONTS.get(role, 20), fill=hex_to_rgba("ink"))

    return pil_rgba_to_bgra(pil)


# ==============================================================================
# 9. MULTI-SERIES BLUEPRINTS, SCENE COMPOSERS, SCENE DIRECTOR & EXPORTERS
# ==============================================================================

VIDEO_SERIES_PRESETS: Dict[str, Dict[str, Any]] = {
    "backtest_showdown": {
        "title": "I Backtested 5 Breakout Strategies Over 7 Years",
        "bg_style": "architect",
        "aspect": (1920, 1080),
        "chapters": ["01 HYPOTHESIS", "02 CHART SETUP", "03 EQUITY CURVE", "04 MONTE CARLO", "05 VERDICT"],
        "beats": ["candlestick + kpi", "equity_drawdown + donut", "monte_carlo + scorecard", "endscreen_cta"],
    },
    "quant_coding": {
        "title": "Build an Institutional Python Trading Bot From Scratch",
        "bg_style": "notebook",
        "aspect": (1920, 1080),
        "chapters": ["01 ARCHITECTURE", "02 PYTHON CODE", "03 PIPELINE", "04 VECTOR BACKTEST", "05 DEPLOY"],
        "beats": ["kinetic_hook + code_ide", "pipeline + terminal_runner", "candlestick + execution_toast"],
    },
    "live_trade_recap": {
        "title": "+$28,450 October Live Trading Recap (Every Entry)",
        "bg_style": "matisse",
        "aspect": (1920, 1080),
        "chapters": ["01 MONTHLY P&L", "02 ORDERFLOW", "03 EXECUTION", "04 LESSONS"],
        "beats": ["pnl_calendar + host_pip", "candlestick + callout + toast", "orderbook_depth + kpi"],
    },
    "macro_postmortem": {
        "title": "Fed Cut 25 bps: Why Tech Exploded Today",
        "bg_style": "broadsheet",
        "aspect": (1920, 1080),
        "chapters": ["01 CATALYST", "02 SECTOR FLOW", "03 BULL VS BEAR", "04 OUTLOOK"],
        "beats": ["macro_catalyst + ticker_tape", "sector_heatmap + area_spark", "bull_vs_bear + lower_third"],
    },
    "viral_shorts_9x16": {
        "title": "Why 92% of Breakout Traders Get Trapped (60s)",
        "bg_style": "banknote",
        "aspect": (1080, 1920),
        "chapters": ["HOOK", "CHART", "QUIZ", "TAKEAWAY"],
        "beats": ["kinetic_hook + candlestick + code_ide + hook_poll + host_pip"],
    },
}


def render_scene_quant_coding(w: int = 1920, h: int = 1080, t: float = 0.85, ohlcv=None) -> np.ndarray:
    """Episode Style B: Quant Python Coding + Live Chart + Execution Toast + KPI Strip."""
    frame = render_background("notebook", w, h, t=t * 0.7)
    alpha_composite_bgra(frame, render_chapter_timeline_bar(1820, 64, t=0.42 + t * 0.25), 36, 18)
    alpha_composite_bgra(frame, render_candlestick_card(960, 560, t=t, ohlcv=ohlcv), 32, 108)
    alpha_composite_bgra(frame, render_callout_annotation(
        360, 185, t=max(0.0, (t - 0.20) / 0.65),
        note="Smart Money Entry!", sub="Pullback into EMA + Demand",
        accent_hex="coral", arrow_to=(276, 132)
    ), 180, 415)
    alpha_composite_bgra(frame, render_quant_code_card(845, 440, t=t), 1020, 108)
    alpha_composite_bgra(frame, render_trade_execution_toast(445, 110, t=max(0.0, (t - 0.15) / 0.70)), 1020, 578)
    alpha_composite_bgra(frame, render_video_pip_frame(360, 235, t=t), 1500, 565)
    alpha_composite_bgra(frame, render_kpi_stat_grid(1340, 146, t=t), 48, 868)
    alpha_composite_bgra(frame, render_lower_third_badge(455, 110, t=t), 1410, 875)
    alpha_composite_bgra(frame, render_cursor_overlay(
        w, h, t=min(0.95, t), p0=(1140, 195), p_ctrl=(1275, 275), p1=(1365, 365), click_t=0.62
    ), 0, 0)
    return frame


def render_scene_backtest_showdown(w: int = 1920, h: int = 1080, t: float = 0.92) -> np.ndarray:
    """Episode Style A: Backtest Showdown — Equity Curve + Monte Carlo + Risk Donut + Leaderboard."""
    frame = render_background("architect", w, h, t=t * 0.6)
    alpha_composite_bgra(frame, render_chapter_timeline_bar(
        1820, 64, t=0.72, chapters=VIDEO_SERIES_PRESETS["backtest_showdown"]["chapters"]
    ), 36, 18)
    alpha_composite_bgra(frame, render_pnl_equity_card(900, 460, t=t), 34, 106)
    alpha_composite_bgra(frame, render_monte_carlo_card(900, 460, t=t), 972, 106)
    alpha_composite_bgra(frame, render_strategy_scorecard_card(1020, 390, t=t), 34, 600)
    alpha_composite_bgra(frame, render_risk_reward_donut_card(780, 390, t=t), 1092, 600)
    alpha_composite_bgra(frame, render_live_ticker_tape(1920, 50, t=t), 0, 1030)
    return frame


def render_scene_macro_postmortem(w: int = 1920, h: int = 1080, t: float = 0.92) -> np.ndarray:
    """Episode Style D: Market Post-Mortem — Broadsheet Paper + Stamp + Heatmap + Bull vs Bear + Concept."""
    frame = render_background("broadsheet", w, h, t=t * 0.5)
    alpha_composite_bgra(frame, render_kinetic_title_block(
        980, 225, t=t, tag="MARKET POST-MORTEM • TODAY",
        line1="WHY GROWTH EXPLODED", highlight_word="AFTER", line2_suffix="THE FOMC"
    ), 36, 46)
    alpha_composite_bgra(frame, render_macro_catalyst_card(620, 265, t=t), 1246, 42)
    alpha_composite_bgra(frame, render_sector_heatmap_card(900, 440, t=t), 34, 300)
    alpha_composite_bgra(frame, render_bull_vs_bear_card(900, 340, t=t), 972, 336)
    alpha_composite_bgra(frame, render_flashcard_concept_card(640, 232, t=t), 34, 756)
    alpha_composite_bgra(frame, render_endscreen_cta_card(620, 210, t=t), 710, 766)
    alpha_composite_bgra(frame, render_video_pip_frame(490, 232, t=t, speaker_label="MACRO DESK"), 1370, 756)
    alpha_composite_bgra(frame, render_live_ticker_tape(1920, 50, t=t), 0, 1030)
    return frame


def render_scene_live_trade_recap(w: int = 1920, h: int = 1080, t: float = 0.95) -> np.ndarray:
    """Episode Style C: Live Trade Recap — Monthly P&L Calendar + Orderflow + BTC Spot + Host Cam."""
    frame = render_background("matisse", w, h, t=t * 0.55)
    alpha_composite_bgra(frame, render_chapter_timeline_bar(
        1820, 64, t=0.52, chapters=VIDEO_SERIES_PRESETS["live_trade_recap"]["chapters"]
    ), 36, 18)
    alpha_composite_bgra(frame, render_pnl_calendar_card(920, 470, t=t), 34, 106)
    alpha_composite_bgra(frame, render_orderbook_depth_card(890, 470, t=t), 980, 106)
    alpha_composite_bgra(frame, render_price_area_card(920, 390, t=t), 34, 605)
    alpha_composite_bgra(frame, render_trade_execution_toast(500, 120, t=max(0.0, t - 0.15)), 980, 610)
    alpha_composite_bgra(frame, render_video_pip_frame(360, 260, t=t, speaker_label="TRADER DESK"), 1510, 600)
    alpha_composite_bgra(frame, render_lower_third_badge(
        500, 112, t=t, name="LIVE TRADE RECAP", subtitle="October +$28,450 Breakdown"
    ), 980, 765)
    alpha_composite_bgra(frame, render_live_ticker_tape(1920, 50, t=t), 0, 1030)
    return frame


def render_scene_shorts_9x16(w: int = 1080, h: int = 1920, t: float = 0.92) -> np.ndarray:
    """Episode Style E: Vertical 9:16 YouTube Shorts / Reels Composer."""
    frame = render_background("banknote", w, h, t=t * 0.7)
    alpha_composite_bgra(frame, render_kinetic_title_block(
        1020, 235, t=t, tag="60-SEC ALPHA BREAKDOWN", line1="THE 3.4R BREAKOUT",
        highlight_word="FORMULA", line2_suffix="EXPLAINED"
    ), 36, 68)
    alpha_composite_bgra(frame, render_candlestick_card(960, 560, t=t), 32, 325)
    alpha_composite_bgra(frame, render_trade_execution_toast(460, 108, t=t), 550, 845)
    alpha_composite_bgra(frame, render_quant_code_card(960, 440, t=t), 32, 975)
    alpha_composite_bgra(frame, render_hook_poll_card(540, 345, t=t), 28, 1460)
    alpha_composite_bgra(frame, render_video_pip_frame(415, 330, t=t, speaker_label="SHORTS HOST"), 605, 1470)
    return frame


@dataclass
class SceneBeat:
    name: str
    duration_sec: float
    renderer: Callable[[int, int, float], np.ndarray]
    wipe_in: bool = True


class SceneDirector:
    """Compose multi-beat trading episodes with seamless Matisse transitions."""

    def __init__(self, w: int = 1920, h: int = 1080, fps: int = 60):
        self.w = w
        self.h = h
        self.fps = fps
        self.beats: List[SceneBeat] = []

    def add_beat(
        self,
        name: str,
        duration_sec: float,
        renderer: Callable[[int, int, float], np.ndarray],
        wipe_in: bool = True,
    ):
        self.beats.append(SceneBeat(name, duration_sec, renderer, wipe_in))

    def render_mp4(self, out_path: str) -> str:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, float(self.fps), (self.w, self.h))
        for b_idx, beat in enumerate(self.beats):
            n_frames = max(2, int(round(self.fps * beat.duration_sec)))
            for f in range(n_frames):
                t = f / max(1, n_frames - 1)
                frame = beat.renderer(self.w, self.h, min(1.0, t * 1.2))
                if frame.shape[1] != self.w or frame.shape[0] != self.h:
                    frame = cv2.resize(frame, (self.w, self.h))
                if beat.wipe_in and b_idx > 0 and t < 0.20:
                    wipe = render_matisse_transition_wipe(self.w, self.h, t=0.50 + t * 2.5)
                    alpha_composite_bgra(frame, wipe, 0, 0)
                writer.write(frame)
        writer.release()
        return out_path


def export_component_png_sequence(
    render_fn: Callable[..., np.ndarray],
    out_dir: str,
    n_frames: int = 60,
    prefix: str = "asset",
    **kwargs,
):
    """Export true 4-channel transparent BGRA PNG sequence for Premiere / DaVinci / After Effects."""
    os.makedirs(out_dir, exist_ok=True)
    for f in range(n_frames):
        t = f / max(1, n_frames - 1)
        bgra = render_fn(t=t, **kwargs)
        cv2.imwrite(os.path.join(out_dir, f"{prefix}_{f:04d}.png"), bgra)


def render_demo_video_mp4(
    out_path: str = "atelier_demo_1080p.mp4",
    w: int = 1920,
    h: int = 1080,
    fps: int = 60,
    duration_sec: float = 4.0,
) -> str:
    ohlcv = generate_demo_ohlcv()
    director = SceneDirector(w=w, h=h, fps=fps)
    director.add_beat(
        "quant_coding",
        duration_sec,
        lambda ww, hh, tt: cv2.resize(render_scene_quant_coding(1920, 1080, tt, ohlcv=ohlcv), (ww, hh)),
        wipe_in=False,
    )
    return director.render_mp4(out_path)


# ==============================================================================
# 10. STORYBOARD SUITE & CLI EXAMPLE RUNNER
# ==============================================================================

def render_all_storyboards(out_dir: str) -> List[str]:
    """Generate all 7 verification storyboards (BGR PNGs at native resolution)."""
    os.makedirs(out_dir, exist_ok=True)
    saved: List[str] = []

    # 1. All 6 Animated Tactile Backgrounds (2x3)
    w_bg, h_bg = 880, 495
    bg_specs = [
        ("notebook",   "01 NOTEBOOK PAPER",     "cobalt"),
        ("banknote",   "02 BANKNOTE GUILLOCHE", "emerald"),
        ("matisse",    "03 MATISSE CUTOUTS",    "coral"),
        ("architect",  "04 ARCHITECT GRID",     "violet"),
        ("halftone",   "05 HALFTONE RIPPLE",    "tangerine"),
        ("broadsheet", "06 FINANCIAL PRESS",    "cerulean"),
    ]
    bg_tiles = []
    for st, lbl, acc in bg_specs:
        bg = render_background(st, w_bg, h_bg, t=0.48)
        card, (cx, cy, cw, ch) = create_elevated_card_canvas(
            480, 160, radius=22, fill_hex="white", fill_alpha=242,accent_bar_hex=acc,
        )
        pil = bgra_to_pil_rgba(card)
        d = ImageDraw.Draw(pil)
        draw_pill(
            d,
            cx + 22,
            cy + 22,
            "ALWAYS ANIMATED",
            FONTS.get("ui_rounded", 12),
            f"tint_{acc}" if f"tint_{acc}" in PALETTE else "tint_cobalt",
            acc,
            icon="star",
            pad_x=11,
            pad_y=4,
        )
        d.text((cx + 22, cy + 64), lbl, font=FONTS.get("display_sans", 22), fill=hex_to_rgba("ink"))
        d.text(
            (cx + 22, cy + 104),
            "Tactile Light Paper • Grain • Sunbeam",
            font=FONTS.get("body", 15),
            fill=hex_to_rgba("slate"),
        )
        alpha_composite_bgra(
            bg, pil_rgba_to_bgra(pil), (w_bg - card.shape[1]) // 2, (h_bg - card.shape[0]) // 2
        )
        bg_tiles.append(bg)

    grid1 = np.vstack([
        np.hstack(bg_tiles[0:3]),
        np.hstack(bg_tiles[3:6]),
    ])
    p1 = os.path.join(out_dir, "storyboard_01_backgrounds_6x.png")
    cv2.imwrite(p1, grid1)
    saved.append(p1)

    # 2. All 9 Trading & Market Chart Components (3x3 Grid)
    chart_items = [
        ("matisse",    render_candlestick_card(820, 460, t=0.98)),
        ("banknote",   render_pnl_equity_card(820, 460, t=0.98)),
        ("notebook",   render_price_area_card(820, 460, t=0.98, accent_hex="cobalt")),
        ("architect",  render_orderbook_depth_card(820, 460, t=0.98)),
        ("halftone",   render_risk_reward_donut_card(820, 460, t=0.98)),
        ("matisse",    render_strategy_scorecard_card(820, 460, t=0.98)),
        ("notebook",   render_pnl_calendar_card(820, 460, t=0.98)),
        ("architect",  render_monte_carlo_card(820, 460, t=0.98)),
        ("broadsheet", render_sector_heatmap_card(820, 460, t=0.98)),
    ]
    pw, ph = 900, 540
    c_panels = []
    for bgs, card in chart_items:
        bg = render_background(bgs, pw, ph, t=0.6)
        alpha_composite_bgra(bg, card, (pw - card.shape[1]) // 2, (ph - card.shape[0]) // 2)
        c_panels.append(bg)

    grid2 = np.vstack([
        np.hstack(c_panels[0:3]),
        np.hstack(c_panels[3:6]),
        np.hstack(c_panels[6:9]),
    ])
    p2 = os.path.join(out_dir, "storyboard_02_charts_9x.png")
    cv2.imwrite(p2, grid2)
    saved.append(p2)

    # 3. Quant Code IDE (3-Step Reveal) + Pipeline + Backtest Terminal Runner
    ts = [0.35, 0.68, 1.00]
    row_top = []
    for tv in ts:
        bg = render_background("notebook", 960, 560, t=tv)
        card = render_quant_code_card(860, 470, t=tv)
        alpha_composite_bgra(bg, card, (960 - card.shape[1]) // 2, (560 - card.shape[0]) // 2)
        row_top.append(bg)

    bg_pipe = render_background("architect", 1440, 430, t=0.85)
    pipe = render_quant_pipeline_card(1320, 330, t=0.95)
    alpha_composite_bgra(bg_pipe, pipe, (1440 - pipe.shape[1]) // 2, (430 - pipe.shape[0]) // 2)

    bg_term = render_background("banknote", 1440, 430, t=0.90)
    term = render_terminal_backtest_card(1320, 330, t=0.98)
    alpha_composite_bgra(bg_term, term, (1440 - term.shape[1]) // 2, (430 - term.shape[0]) // 2)

    sb3 = np.vstack([
        np.hstack(row_top),
        np.hstack([bg_pipe, bg_term]),
    ])
    p3 = os.path.join(out_dir, "storyboard_03_code_pipeline_terminal.png")
    cv2.imwrite(p3, sb3)
    saved.append(p3)

    # 4. Complete Storytelling, Interactive, Annotations & Ticker Kit (1920x1250)
    w4, h4 = 1920, 1250
    b4 = render_background("matisse", w4, h4, t=0.35)
    alpha_composite_bgra(b4, render_kinetic_title_block(860, 230, t=0.95), 36, 26)
    alpha_composite_bgra(b4, render_lower_third_badge(510, 112, t=0.95), 36, 265)
    alpha_composite_bgra(b4, render_trade_execution_toast(440, 110, t=0.72), 36, 404)
    alpha_composite_bgra(b4, render_callout_annotation(380, 190, t=0.95), 525, 378)
    alpha_composite_bgra(b4, render_macro_catalyst_card(540, 265, t=0.95), 915, 26)
    alpha_composite_bgra(b4, render_hook_poll_card(520, 330, t=0.96), 915, 326)
    alpha_composite_bgra(b4, render_video_pip_frame(350, 250, t=1.0), 1510, 26)

    # 4 Transition wipe preview keyframes
    for idx, tv in enumerate([0.22, 0.36, 0.52, 0.72]):
        fw, fh = 175, 100
        fbg = render_background("notebook", fw, fh, t=tv)
        wipe = render_matisse_transition_wipe(fw, fh, t=tv)
        alpha_composite_bgra(fbg, wipe, 0, 0)
        cv2.rectangle(fbg, (0, 0), (fw - 1, fh - 1), hex_to_bgr("hairline"), 2)
        tx = 1525 + (idx % 2) * 188
        ty = 340 + (idx // 2) * 116
        b4[ty : ty + fh, tx : tx + fw] = fbg

    # Middle Row: Bull vs Bear + Flashcard + End-Screen CTA
    alpha_composite_bgra(b4, render_bull_vs_bear_card(720, 285, t=0.96), 36, 682)
    alpha_composite_bgra(b4, render_flashcard_concept_card(510, 285, t=0.96), 790, 682)
    alpha_composite_bgra(b4, render_endscreen_cta_card(550, 220, t=0.96), 1330, 712)

    # Bottom Row: KPI Strip + Timeline Scrubber + Ticker + Vector Cursor
    alpha_composite_bgra(b4, render_kpi_stat_grid(1840, 144, t=0.96), 40, 995)
    alpha_composite_bgra(b4, render_chapter_timeline_bar(1840, 58, t=0.58), 40, 1138)
    alpha_composite_bgra(b4, render_live_ticker_tape(1920, 48, t=0.42), 0, 1202)
    alpha_composite_bgra(
        b4,
        render_cursor_overlay(
            w4, h4, t=0.72, p0=(820, 540), p_ctrl=(1050, 460), p1=(1285, 528), click_t=0.62
        ),
        0,
        0,
    )

    p4 = os.path.join(out_dir, "storyboard_04_storytelling_kit_v2.png")
    cv2.imwrite(p4, b4)
    saved.append(p4)

    # 5. Multi-Series Episode Blueprints (4 Full 1080p Scenes Scaled to 2x2)
    ep_quant = cv2.resize(render_scene_quant_coding(1920, 1080, t=0.92), (960, 540))
    ep_back = cv2.resize(render_scene_backtest_showdown(1920, 1080, t=0.95), (960, 540))
    ep_macro = cv2.resize(render_scene_macro_postmortem(1920, 1080, t=0.95), (960, 540))
    ep_recap = cv2.resize(render_scene_live_trade_recap(1920, 1080, t=0.95), (960, 540))

    series_grid = np.vstack([
        np.hstack([ep_quant, ep_back]),
        np.hstack([ep_macro, ep_recap]),
    ])
    p5 = os.path.join(out_dir, "storyboard_05_video_series_4x_v2.png")
    cv2.imwrite(p5, series_grid)
    saved.append(p5)

    # 6. YouTube Shorts / Reels Vertical 9:16 Scene (1080x1920)
    shorts_frame = render_scene_shorts_9x16(1080, 1920, t=0.95)
    p6 = os.path.join(out_dir, "storyboard_06_youtube_shorts_9x16.png")
    cv2.imwrite(p6, shorts_frame)
    saved.append(p6)

    # 7. 18-Font Typography Suite & Palette Reference Board
    bg_typo = render_background("architect", 1560, 960, t=0.2)
    typo_card = render_typography_palette_showcase(1480, 920)
    alpha_composite_bgra(
        bg_typo, typo_card, (1560 - typo_card.shape[1]) // 2, (960 - typo_card.shape[0]) // 2
    )
    p7 = os.path.join(out_dir, "storyboard_07_fonts_palette_18x.png")
    cv2.imwrite(p7, bg_typo)
    saved.append(p7)

    return saved


# ==============================================================================
# 11. MAIN ENTRYPOINT: TESTS, EXPORTS & BENCHMARKS
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="ATELIER QUANT — 2040 Light Editorial Trading Video UI/UX Suite"
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="./atelier_outputs",
        help="Directory for storyboards, alpha PNG exports and videos",
    )
    parser.add_argument(
        "--download-fonts",
        action="store_true",
        help="Attempt downloading all 18 Google Fonts via CSS2 API into ./atelier_fonts",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run fast smoke-test with lower FPS and fewer frames",
    )
    parser.add_argument(
        "--skip-video",
        action="store_true",
        help="Skip MP4 rendering (only export storyboards and alpha PNGs)",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print("=" * 78)
    print("  ATELIER QUANT — 2040 Light Editorial Trading & Quant UI/UX Suite")
    print("=" * 78)

    # 1. Fonts Initialization
    if args.download_fonts:
        print("[1/5] Fetching 18 Google Fonts via CSS2 API...")
        fetched = FONTS.download_google_fonts()
        print(f"      Downloaded {len(fetched)} fonts locally to {FONTS.font_dir}")
    else:
        print("[1/5] Checking font availability...")
        n_gf = sum(1 for v in FONTS.is_google_font.values() if v)
        print(f"      Resolved {len(FONTS.resolved_paths)} typography roles ({n_gf} Google Fonts, {len(FONTS.resolved_paths) - n_gf} system fallbacks)")

    # 2. Render Verification Storyboards
    print("\n[2/5] Rendering all 7 full-resolution inspection storyboards...")
    storyboard_paths = render_all_storyboards(args.out_dir)
    for p in storyboard_paths:
        size_kb = os.path.getsize(p) / 1024.0
        print(f"      ✓ {os.path.basename(p):<44s} ({size_kb:,.1f} KB)")

    # 3. Transparent 4-Channel BGRA PNG Sequence Export
    alpha_dir = os.path.join(args.out_dir, "alpha_exports_candlestick")
    n_alpha_frames = 12 if args.quick else 36
    print(f"\n[3/5] Exporting transparent 4-channel BGRA PNG sequence ({n_alpha_frames} frames)...")
    export_component_png_sequence(
        render_candlestick_card,
        out_dir=alpha_dir,
        n_frames=n_alpha_frames,
        prefix="candlestick_card",
        w=960,
        h=560,
    )
    sample_png = os.path.join(alpha_dir, "candlestick_card_0000.png")
    if os.path.exists(sample_png):
        sample_img = cv2.imread(sample_png, cv2.IMREAD_UNCHANGED)
        print(f"      ✓ Exported {n_alpha_frames} frames to {alpha_dir}")
        print(f"      ✓ Sample shape: {sample_img.shape} (BGRA channels) | Alpha bounds: [{sample_img[:, :, 3].min()}, {sample_img[:, :, 3].max()}]")

    # 4. Multi-Beat 1080p MP4 Episode Render with Matisse Transitions
    if not args.skip_video:
        fps = 15 if args.quick else 30
        dur = 1.0 if args.quick else 2.5
        w, h = (1280, 720) if args.quick else (1920, 1080)

        print(f"\n[4/5] Rendering multi-beat 1080p episode video ({w}x{h} @ {fps}fps)...")
        ohlcv = generate_demo_ohlcv()
        director = SceneDirector(w=w, h=h, fps=fps)
        director.add_beat(
            "quant_ide",
            dur,
            lambda ww, hh, tt: cv2.resize(render_scene_quant_coding(1920, 1080, tt, ohlcv=ohlcv), (ww, hh)),
            wipe_in=False,
        )
        director.add_beat(
            "backtest_showdown",
            dur,
            lambda ww, hh, tt: cv2.resize(render_scene_backtest_showdown(1920, 1080, tt), (ww, hh)),
            wipe_in=True,
        )
        director.add_beat(
            "macro_postmortem",
            dur,
            lambda ww, hh, tt: cv2.resize(render_scene_macro_postmortem(1920, 1080, tt), (ww, hh)),
            wipe_in=True,
        )
        mp4_hero = os.path.join(args.out_dir, "episode_hero_multibeat.mp4")
        director.render_mp4(mp4_hero)
        print(f"      ✓ Wrote {mp4_hero} ({os.path.getsize(mp4_hero) / 1024.0:,.1f} KB)")

        # 5. Vertical 9:16 YouTube Shorts / Reels MP4
        print(f"\n[5/5] Rendering vertical 9:16 YouTube Shorts MP4 (1080x1920 @ {fps}fps)...")
        sw, sh = (540, 960) if args.quick else (1080, 1920)
        shorts_director = SceneDirector(w=sw, h=sh, fps=fps)
        shorts_director.add_beat(
            "shorts_alpha",
            dur * 1.2,
            lambda ww, hh, tt: cv2.resize(render_scene_shorts_9x16(1080, 1920, tt), (ww, hh)),
            wipe_in=False,
        )
        mp4_shorts = os.path.join(args.out_dir, "youtube_shorts_9x16.mp4")
        shorts_director.render_mp4(mp4_shorts)
        print(f"      ✓ Wrote {mp4_shorts} ({os.path.getsize(mp4_shorts) / 1024.0:,.1f} KB)")
    else:
        print("\n[4/5] Skipping MP4 video render (--skip-video set).")

    print("\n" + "=" * 78)
    print("  ATELIER QUANT SUITE — EXECUTION COMPLETE")
    print(f"  All outputs saved to: {os.path.abspath(args.out_dir)}")
    print("=" * 78 + "\n")


if __name__ == "__main__":
    main()