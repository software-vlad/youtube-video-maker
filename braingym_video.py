#!/usr/bin/env python3
"""
Brain Gym Video Studio — Single-File High-Contrast YouTube Puzzle & Asset Engine
================================================================================
Generates senior- & family-friendly brain-training / dementia-prevention videos
(16:9 YouTube or 9:16 Shorts) in one self-contained Python file:
  - 10 curated Google Fonts auto-downloaded as static .ttf (with offline fallback)
  - 4 WCAG AAA (>= 7.3:1) high-contrast color palettes
  - Supersampled vector assets (3D dice, dominoes, clocks, matchsticks, 12 icons,
    shadow cards, radial timers, highlight rings, confetti)
  - 6 smooth scene transitions & easing curves
  - Procedural audio (marimba pad bed, wooden ticks, pops, whooshes, chimes)
  - 7 customizable puzzle scenes + 1-minute showcase video generator in main()

Requirements: pip install pillow numpy (+ ffmpeg on PATH)
"""

import argparse
from dataclasses import dataclass
import json
import math
import os
import random
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
import wave
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

RGB = Tuple[int, int, int]
RGBA = Tuple[int, int, int, int]


# =============================================================================
# 1. WCAG AAA HIGH-CONTRAST PALETTES
# =============================================================================

def _srgb_channel(c: int) -> float:
    x = c / 255.0
    return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4


def relative_luminance(rgb: RGB) -> float:
    r, g, b = (_srgb_channel(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def wcag_contrast_ratio(fg: RGB, bg: RGB) -> float:
    l1, l2 = relative_luminance(fg), relative_luminance(bg)
    return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)


@dataclass(frozen=True)
class ThemePalette:
    name: str
    description: str
    bg: RGB
    bg_alt: RGB
    card: RGB
    card_border: RGB
    text_primary: RGB
    text_secondary: RGB
    accent_primary: RGB
    accent_primary_text: RGB
    accent_secondary: RGB
    accent_secondary_text: RGB
    success: RGB
    success_text: RGB
    warning: RGB
    warning_text: RGB
    danger: RGB
    danger_text: RGB
    shadow: RGB
    die_face: RGB
    die_pip: RGB


PALETTES: Dict[str, ThemePalette] = {
    "WARM_CREAM": ThemePalette(
        "Warm Cream (Seniors Accessibility)",
        "Zero-glare warm ivory paper with crisp charcoal & royal cobalt accents.",
        (250, 245, 234), (241, 233, 218), (255, 253, 249), (192, 180, 158),
        (20, 24, 31), (64, 72, 86), (20, 62, 174), (255, 255, 255),
        (146, 56, 6), (255, 255, 255), (4, 96, 68), (255, 255, 255),
        (140, 64, 4), (255, 255, 255), (158, 22, 22), (255, 255, 255),
        (145, 132, 112), (255, 252, 244), (20, 24, 31),
    ),
    "MIDNIGHT_GOLD": ThemePalette(
        "Midnight Gold (High-Contrast Quiz)",
        "Deep slate navy backdrop with bright ivory text & gold highlights.",
        (15, 23, 42), (23, 34, 58), (30, 41, 66), (86, 107, 146),
        (248, 250, 252), (203, 213, 225), (250, 204, 21), (15, 23, 42),
        (56, 189, 248), (15, 23, 42), (52, 211, 153), (10, 25, 20),
        (251, 191, 36), (15, 23, 42), (252, 129, 129), (15, 23, 42),
        (5, 8, 18), (248, 250, 252), (15, 23, 42),
    ),
    "SAGE_DAYLIGHT": ThemePalette(
        "Sage Daylight (Calming Brain Gym)",
        "Gentle eucalyptus daylight paper with deep forest ink & royal teal.",
        (238, 246, 241), (224, 238, 229), (252, 255, 253), (156, 188, 170),
        (17, 36, 27), (52, 78, 65), (9, 92, 84), (255, 255, 255),
        (154, 48, 8), (255, 255, 255), (14, 98, 46), (255, 255, 255),
        (142, 62, 5), (255, 255, 255), (158, 22, 22), (255, 255, 255),
        (110, 138, 122), (255, 255, 252), (17, 36, 27),
    ),
    "SUNNY_FAMILY": ThemePalette(
        "Sunny Family (Kids & Grandparents)",
        "Warm butter backdrop with deep espresso ink & indigo/rust pops.",
        (255, 250, 232), (254, 240, 202), (255, 255, 255), (214, 184, 122),
        (28, 22, 18), (82, 68, 56), (55, 48, 163), (255, 255, 255),
        (158, 46, 8), (255, 255, 255), (4, 98, 68), (255, 255, 255),
        (142, 62, 5), (255, 255, 255), (158, 22, 22), (255, 255, 255),
        (168, 144, 102), (255, 253, 246), (28, 22, 18),
    ),
}


def get_palette(name: str = "WARM_CREAM") -> ThemePalette:
    key = name.upper()
    if key not in PALETTES:
        raise KeyError(f"Unknown palette {name!r}. Available: {list(PALETTES)}")
    return PALETTES[key]


def audit_palette(p: ThemePalette) -> Dict[str, float]:
    return {
        "text_primary_on_bg": wcag_contrast_ratio(p.text_primary, p.bg),
        "text_primary_on_card": wcag_contrast_ratio(p.text_primary, p.card),
        "text_secondary_on_card": wcag_contrast_ratio(p.text_secondary, p.card),
        "accent_primary_badge": wcag_contrast_ratio(p.accent_primary_text, p.accent_primary),
        "accent_secondary_badge": wcag_contrast_ratio(p.accent_secondary_text, p.accent_secondary),
        "success_badge": wcag_contrast_ratio(p.success_text, p.success),
        "danger_badge": wcag_contrast_ratio(p.danger_text, p.danger),
        "die_pip_on_face": wcag_contrast_ratio(p.die_pip, p.die_face),
    }


# =============================================================================
# 2. GOOGLE FONTS DOWNLOADER (10 CURATED FONTS) & TYPOGRAPHY HELPERS
# =============================================================================

@dataclass(frozen=True)
class GoogleFontSpec:
    family: str
    weights: Tuple[int, ...]
    role: str
    github_dir: str
    fallback_style: str


CURATED_GOOGLE_FONTS: Dict[str, GoogleFontSpec] = {
    "Atkinson Hyperlegible": GoogleFontSpec("Atkinson Hyperlegible", (400, 700), "Low-vision senior UI (1/I/l, slashed 0)", "atkinsonhyperlegible", "sans"),
    "Lexend": GoogleFontSpec("Lexend", (400, 700), "Wide-counter reading speed", "lexend", "sans"),
    "Fredoka": GoogleFontSpec("Fredoka", (500, 700), "Friendly rounded all-ages headers", "fredoka", "sans"),
    "Outfit": GoogleFontSpec("Outfit", (500, 700, 800), "Clean geometric titles & badges", "outfit", "sans"),
    "Poppins": GoogleFontSpec("Poppins", (600, 700, 800), "High-impact YouTube hook titles", "poppins", "sans"),
    "Nunito": GoogleFontSpec("Nunito", (600, 700, 800), "Warm rounded labels & clues", "nunito", "sans"),
    "Bitter": GoogleFontSpec("Bitter", (500, 700), "Sturdy slab-serif for trivia", "bitter", "serif"),
    "Space Mono": GoogleFontSpec("Space Mono", (400, 700), "Tabular monospace for grids & timers", "spacemono", "mono"),
    "Oswald": GoogleFontSpec("Oswald", (600, 700), "Bold condensed badge callouts", "oswald", "sans"),
    "Andika": GoogleFontSpec("Andika", (400, 700), "SIL literacy clarity (single-story a/g)", "andika", "sans"),
}

_SYSTEM_FALLBACKS = {
    "sans": ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/System/Library/Fonts/Helvetica.ttc", "C:/Windows/Fonts/arialbd.ttf"],
    "serif": ["/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", "/System/Library/Fonts/Times.ttc", "C:/Windows/Fonts/georgiab.ttf"],
    "mono": ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/System/Library/Fonts/Menlo.ttc", "C:/Windows/Fonts/consolab.ttf"],
}


def _find_system_font(style: str = "sans") -> Optional[str]:
    for path in _SYSTEM_FALLBACKS.get(style, []) + _SYSTEM_FALLBACKS["sans"]:
        if os.path.exists(path):
            return path
    return None


class FontManager:
    """Downloads, caches, and loads 10 Google Fonts with graceful offline fallback."""

    def __init__(self, cache_dir: str = "assets/fonts"):
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)
        self.manifest_path = os.path.join(self.cache_dir, "manifest.json")
        self._manifest: Dict[str, str] = {}
        if os.path.exists(self.manifest_path):
            try:
                with open(self.manifest_path, "r", encoding="utf-8") as f:
                    self._manifest = json.load(f)
            except Exception:
                self._manifest = {}
        self._font_cache: Dict[Tuple[str, int, int], ImageFont.FreeTypeFont] = {}

    @staticmethod
    def _slug(family: str, weight: int) -> str:
        return f"{re.sub(r'[^A-Za-z0-9]+', '_', family).strip('_')}-{weight}"

    def _fetch_css2_ttf_url(self, family: str, weight: int, timeout: int) -> Optional[str]:
        url = f"https://fonts.googleapis.com/css2?family={family.replace(' ', '+')}:wght@{weight}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            css = resp.read().decode("utf-8", errors="ignore")
        m = re.search(r"url\((https://fonts\.gstatic\.com/[^)]+\.ttf)\)", css)
        return m.group(1) if m else None

    def _fetch_github_fallback(self, spec: GoogleFontSpec, weight: int, out_path: str, timeout: int) -> bool:
        compact = spec.family.replace(" ", "")
        tag = {400: "Regular", 500: "Medium", 600: "SemiBold", 700: "Bold", 800: "ExtraBold"}.get(weight, "Bold")
        for url in [
            f"https://github.com/google/fonts/raw/main/ofl/{spec.github_dir}/{compact}-{tag}.ttf",
            f"https://github.com/google/fonts/raw/main/ofl/{spec.github_dir}/static/{compact}-{tag}.ttf",
            f"https://github.com/google/fonts/raw/main/ofl/{spec.github_dir}/{compact}%5Bwght%5D.ttf",
        ]:
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "BrainGym/1.0"}), timeout=timeout) as r, open(out_path, "wb") as o:
                    shutil.copyfileobj(r, o)
                if os.path.getsize(out_path) > 10_000:
                    return True
            except Exception:
                if os.path.exists(out_path):
                    os.remove(out_path)
        return False

    def download_google_fonts(self, families: Optional[List[str]] = None, timeout: int = 8, verbose: bool = True) -> Dict[str, str]:
        targets = families or list(CURATED_GOOGLE_FONTS.keys())
        report: Dict[str, str] = {}
        try:
            urllib.request.urlopen(urllib.request.Request("https://fonts.googleapis.com", method="HEAD", headers={"User-Agent": "Mozilla/5.0"}), timeout=min(2.5, timeout))
            online = True
        except Exception:
            online = False

        for fam in targets:
            spec = CURATED_GOOGLE_FONTS.get(fam) or GoogleFontSpec(fam, (400, 700), "Custom", fam.lower().replace(" ", ""), "sans")
            for w in spec.weights:
                key = self._slug(fam, w)
                dest = os.path.join(self.cache_dir, f"{key}.ttf")
                if os.path.exists(dest) and os.path.getsize(dest) > 10_000:
                    self._manifest[key] = dest
                    report[key] = "cached"
                    continue
                if not online:
                    report[key] = f"offline fallback ({spec.fallback_style})"
                    continue
                ok = False
                try:
                    ttf_url = self._fetch_css2_ttf_url(fam, w, timeout)
                    if ttf_url:
                        with urllib.request.urlopen(urllib.request.Request(ttf_url, headers={"User-Agent": "Mozilla/5.0"}), timeout=timeout) as r, open(dest, "wb") as o:
                            shutil.copyfileobj(r, o)
                        if os.path.getsize(dest) > 10_000:
                            ok, report[key] = True, "downloaded (Google CSS2)"
                except Exception:
                    if os.path.exists(dest):
                        os.remove(dest)
                if not ok and self._fetch_github_fallback(spec, w, dest, timeout):
                    ok, report[key] = True, "downloaded (GitHub OFL)"
                if ok:
                    self._manifest[key] = dest
                else:
                    report[key] = f"offline fallback ({spec.fallback_style})"

        with open(self.manifest_path, "w", encoding="utf-8") as f:
            json.dump(self._manifest, f, indent=2)
        if verbose:
            dl = sum(1 for v in report.values() if "downloaded" in v or v == "cached")
            print(f"[FontManager] {dl}/{len(report)} Google Font files ready.")
        return report

    def get_font(self, family: str, size: int, weight: int = 700) -> ImageFont.FreeTypeFont:
        size = max(8, int(size))
        ck = (family, size, weight)
        if ck in self._font_cache:
            return self._font_cache[ck]
        spec = CURATED_GOOGLE_FONTS.get(family)
        path = self._manifest.get(self._slug(family, weight))
        if (not path or not os.path.exists(path)) and spec:
            for alt_w in sorted(spec.weights, key=lambda x: abs(x - weight)):
                alt = self._manifest.get(self._slug(family, alt_w))
                if alt and os.path.exists(alt):
                    path = alt
                    break
        if not path or not os.path.exists(path):
            path = _find_system_font(spec.fallback_style if spec else "sans")
        if path and os.path.exists(path):
            font = ImageFont.truetype(path, size=size)
            try:
                font.set_variation_by_axes([weight])
            except Exception:
                pass
        else:
            font = ImageFont.load_default()
        self._font_cache[ck] = font
        return font


def measure_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, stroke_width: int = 0) -> Tuple[int, int]:
    b = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_width)
    return b[2] - b[0], b[3] - b[1]


def draw_centered_text(
    draw: ImageDraw.ImageDraw, xy: Tuple[float, float], text: str, font: ImageFont.FreeTypeFont,
    fill: Tuple[int, ...], stroke_width: int = 0, stroke_fill: Optional[Tuple[int, ...]] = None,
) -> Tuple[int, int, int, int]:
    cx, cy = xy
    b = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_width)
    x, y = cx - (b[0] + b[2]) / 2.0, cy - (b[1] + b[3]) / 2.0
    draw.text((x, y), text, font=font, fill=fill, stroke_width=stroke_width, stroke_fill=stroke_fill)
    return (int(x + b[0]), int(y + b[1]), int(x + b[2]), int(y + b[3]))


def draw_wrapped_centered_text(
    draw: ImageDraw.ImageDraw, cx: float, cy: float, text: str, font: ImageFont.FreeTypeFont,
    max_width: int, fill: Tuple[int, ...], line_spacing: float = 1.25,
) -> None:
    lines, cur = [], ""
    for word in text.split():
        cand = f"{cur} {word}".strip()
        if measure_text(draw, cand, font)[0] <= max_width or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    if not lines:
        return
    step = measure_text(draw, "Ay", font)[1] * line_spacing
    y0 = cy - (step * (len(lines) - 1)) / 2.0
    for idx, line in enumerate(lines):
        draw_centered_text(draw, (cx, y0 + idx * step), line, font, fill=fill)


def draw_pill_badge(
    draw: ImageDraw.ImageDraw, cx: float, cy: float, text: str, font: ImageFont.FreeTypeFont,
    bg_color: Tuple[int, ...], text_color: Tuple[int, ...], pad_x: int = 28, pad_y: int = 14,
    border_color: Optional[Tuple[int, ...]] = None, border_width: int = 0,
) -> Tuple[int, int, int, int]:
    tw, th = measure_text(draw, text, font)
    w, h = tw + pad_x * 2, th + pad_y * 2
    x0, y0, x1, y1 = int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)
    draw.rounded_rectangle([x0, y0, x1, y1], radius=h // 2, fill=bg_color, outline=border_color, width=border_width)
    draw_centered_text(draw, (cx, cy), text, font, fill=text_color)
    return (x0, y0, x1, y1)


# =============================================================================
# 3. EASING FUNCTIONS & SCENE TRANSITIONS
# =============================================================================

def clamp01(t: float) -> float:
    return 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_color(c1: RGB, c2: RGB, t: float) -> RGB:
    t = clamp01(t)
    return tuple(int(round(lerp(c1[i], c2[i], t))) for i in range(3))  # type: ignore


def ease_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 4.0 * t ** 3 if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def ease_out_back(t: float, overshoot: float = 1.55) -> float:
    t = clamp01(t)
    return 1.0 + (overshoot + 1.0) * ((t - 1.0) ** 3) + overshoot * ((t - 1.0) ** 2)


def ease_out_elastic(t: float) -> float:
    t = clamp01(t)
    return t if t in (0.0, 1.0) else (2.0 ** (-10.0 * t)) * math.sin((t * 10.0 - 0.75) * (2.0 * math.pi / 3.0)) + 1.0


def apply_transition(
    frame_a: Image.Image, frame_b: Image.Image, progress: float,
    kind: str = "slide_left", accent_color: RGB = (20, 62, 174),
) -> Image.Image:
    p = ease_in_out_cubic(clamp01(progress))
    w, h = frame_a.size
    if kind == "crossfade":
        return Image.blend(frame_a, frame_b, p)
    if kind == "slide_left":
        off = int(round(w * p))
        out = Image.new("RGB", (w, h))
        if off < w:
            out.paste(frame_a, (-off, 0))
        if off > 0:
            out.paste(frame_b, (w - off, 0))
        if 0 < off < w:
            ImageDraw.Draw(out).rectangle([w - off - 4, 0, w - off + 4, h], fill=accent_color)
        return out
    if kind == "slide_up":
        off = int(round(h * p))
        out = Image.new("RGB", (w, h))
        if off < h:
            out.paste(frame_a, (0, -off))
        if off > 0:
            out.paste(frame_b, (0, h - off))
        if 0 < off < h:
            ImageDraw.Draw(out).rectangle([0, h - off - 4, w, h - off + 4], fill=accent_color)
        return out
    if kind == "card_wipe":
        cut = int(round(w * p))
        out = frame_a.copy()
        if cut > 0:
            out.paste(frame_b.crop((0, 0, cut, h)), (0, 0))
        if 0 < cut < w:
            ImageDraw.Draw(out).rectangle([max(0, cut - 5), 0, min(w, cut + 5), h], fill=accent_color)
        return out
    if kind == "iris_circle":
        max_r = math.hypot(w / 2.0, h / 2.0) + 12
        r = int(round(max_r * p))
        mask = Image.new("L", (w, h), 0)
        cx, cy = w // 2, h // 2
        ImageDraw.Draw(mask).ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
        out = Image.composite(frame_b, frame_a, mask)
        if 8 < r < max_r - 8:
            ImageDraw.Draw(out).ellipse([cx - r, cy - r, cx + r, cy + r], outline=accent_color, width=6)
        return out
    if kind == "zoom_dissolve":
        sc = lerp(0.94, 1.0, p)
        nw, nh = max(2, int(w * sc)), max(2, int(h * sc))
        canvas = frame_a.copy()
        canvas.paste(frame_b.resize((nw, nh), Image.Resampling.BILINEAR), ((w - nw) // 2, (h - nh) // 2))
        return Image.blend(frame_a, canvas, p)
    return Image.blend(frame_a, frame_b, p)


# =============================================================================
# 4. SUPERSAMPLED HIGH-CONTRAST ASSET LIBRARY
# =============================================================================

DIE_PIP_COLORS: Dict[int, RGB] = {1: (185, 28, 28), 2: (20, 62, 174), 3: (4, 108, 78), 4: (158, 72, 6), 5: (109, 40, 217), 6: (20, 24, 31)}
_PIP_LAYOUTS: Dict[int, List[Tuple[float, float]]] = {
    1: [(0.5, 0.5)],
    2: [(0.28, 0.28), (0.72, 0.72)],
    3: [(0.28, 0.28), (0.5, 0.5), (0.72, 0.72)],
    4: [(0.28, 0.28), (0.72, 0.28), (0.28, 0.72), (0.72, 0.72)],
    5: [(0.28, 0.28), (0.72, 0.28), (0.5, 0.5), (0.28, 0.72), (0.72, 0.72)],
    6: [(0.28, 0.25), (0.72, 0.25), (0.28, 0.5), (0.72, 0.5), (0.28, 0.75), (0.72, 0.75)],
}
_MATCH_SEGS = {
    "0": (0, 1, 2, 4, 5, 6), "1": (2, 5), "2": (0, 2, 3, 4, 6), "3": (0, 2, 3, 5, 6), "4": (1, 2, 3, 5),
    "5": (0, 1, 3, 5, 6), "6": (0, 1, 3, 4, 5, 6), "7": (0, 2, 5), "8": (0, 1, 2, 3, 4, 5, 6), "9": (0, 1, 2, 3, 5, 6),
}
ICON_NAMES = ("apple", "star", "umbrella", "key", "cup", "house", "sun", "heart", "leaf", "crown", "bell", "glasses")


def _rgba(rgb: RGB, alpha: int = 255) -> RGBA:
    return (rgb[0], rgb[1], rgb[2], alpha)


def _shade(rgb: RGB, f: float) -> RGB:
    return tuple(max(0, min(255, int(round(c * f)))) for c in rgb)  # type: ignore


def _tint(rgb: RGB, w: float) -> RGB:
    return lerp_color(rgb, (255, 255, 255), w)


class AssetFactory:
    """Cached 2x-3x supersampled visual primitives for ultra-crisp rendering."""

    def __init__(self, palette: ThemePalette, font_manager: FontManager):
        self.palette, self.fm = palette, font_manager
        self._cache: Dict[Tuple, Image.Image] = {}

    def create_background(self, width: int, height: int) -> Image.Image:
        key = ("bg", width, height, self.palette.name)
        if key in self._cache:
            return self._cache[key].copy()
        yy, xx = np.mgrid[0:height, 0:width]
        dist = np.clip(np.sqrt(((xx - width * 0.5) / (width * 0.6)) ** 2 + ((yy - height * 0.42) / (height * 0.65)) ** 2), 0.0, 1.0)
        arr = (np.array(self.palette.bg, dtype=np.float32) * (1.0 - dist[..., None]) + np.array(self.palette.bg_alt, dtype=np.float32) * dist[..., None]).astype(np.uint8)
        bg = Image.fromarray(arr, mode="RGB")
        d = ImageDraw.Draw(bg)
        bh = max(8, height // 120)
        d.rectangle([0, 0, width, bh], fill=self.palette.accent_primary)
        d.rectangle([0, height - bh, width, height], fill=self.palette.accent_secondary)
        self._cache[key] = bg
        return bg.copy()

    def render_card(
        self, width: int, height: int, bg_color: Optional[RGB] = None, border_color: Optional[RGB] = None,
        radius: int = 32, border_width: int = 5, shadow_pad: int = 24,
        shadow_offset: Tuple[int, int] = (0, 10), shadow_alpha: int = 55,
    ) -> Image.Image:
        bg_c, bd_c = bg_color or self.palette.card, border_color or self.palette.card_border
        key = ("card", width, height, bg_c, bd_c, radius, border_width, shadow_pad, shadow_offset, shadow_alpha)
        if key in self._cache:
            return self._cache[key]
        cw, ch = width + shadow_pad * 2, height + shadow_pad * 2
        sh = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        sx0, sy0 = shadow_pad + shadow_offset[0], shadow_pad + shadow_offset[1]
        ImageDraw.Draw(sh).rounded_rectangle([sx0, sy0, sx0 + width, sy0 + height], radius=radius, fill=_rgba(self.palette.shadow, shadow_alpha))
        sh = sh.filter(ImageFilter.GaussianBlur(radius=max(4, shadow_pad // 2)))
        card = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        cd = ImageDraw.Draw(card)
        x0, y0, x1, y1 = shadow_pad, shadow_pad, shadow_pad + width, shadow_pad + height
        cd.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=_rgba(bg_c), outline=_rgba(bd_c), width=border_width)
        cd.line([(x0 + radius, y0 + border_width + 2), (x1 - radius, y0 + border_width + 2)], fill=_rgba(_tint(bg_c, 0.65), 140), width=2)
        out = Image.alpha_composite(sh, card)
        self._cache[key] = out
        return out

    def render_die(
        self, value: int, size: int = 150, is_mystery: bool = False, color_coded_pips: bool = True,
        face_color: Optional[RGB] = None, accent_border: Optional[RGB] = None, tilt_deg: float = 0.0,
    ) -> Image.Image:
        key = ("die", value, size, is_mystery, color_coded_pips, face_color, accent_border, round(tilt_deg, 1))
        if key in self._cache:
            return self._cache[key]
        ss, pad = 2, 22
        S = (size + pad * 2) * ss
        sh = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        x0, y0, x1, y1, r = pad * ss, pad * ss, (pad + size) * ss, (pad + size) * ss, int(size * ss * 0.20)
        ImageDraw.Draw(sh).rounded_rectangle([x0 + 4 * ss, y0 + 10 * ss, x1 + 4 * ss, y1 + 10 * ss], radius=r, fill=_rgba(self.palette.shadow, 75))
        sh = sh.filter(ImageFilter.GaussianBlur(radius=7 * ss))

        body = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        d = ImageDraw.Draw(body)
        if is_mystery:
            bf = face_color or self.palette.accent_primary
            rc, inf = accent_border or _shade(bf, 0.78), _tint(bf, 0.08)
        else:
            bf = face_color or self.palette.die_face
            rc = accent_border or self.palette.card_border
            inf = _shade(bf, 0.96) if sum(bf) > 400 else _tint(bf, 0.08)

        d.rounded_rectangle([x0, y0, x1, y1], radius=r, fill=_rgba(bf), outline=_rgba(rc), width=4 * ss)
        ins = int(size * ss * 0.09)
        d.rounded_rectangle([x0 + ins, y0 + ins, x1 - ins, y1 - ins], radius=int(r * 0.78), fill=_rgba(inf))
        d.line([(x0 + r, y0 + 5 * ss), (x1 - r, y0 + 5 * ss)], fill=_rgba(_tint(bf, 0.7), 190), width=3 * ss)

        if is_mystery:
            q_col = self.palette.accent_primary_text if face_color is None else self.palette.text_primary
            draw_centered_text(d, ((x0 + x1) / 2, (y0 + y1) / 2), "?", self.fm.get_font("Fredoka", int(size * ss * 0.56), 700), fill=_rgba(q_col))
        else:
            v = max(1, min(6, int(value)))
            pc = DIE_PIP_COLORS.get(v, self.palette.die_pip) if (color_coded_pips and sum(bf) > 400) else self.palette.die_pip
            pr = int(size * ss * (0.082 if v >= 5 else 0.092))
            for px, py in _PIP_LAYOUTS[v]:
                cx, cy = x0 + px * (size * ss), y0 + py * (size * ss)
                d.ellipse([cx - pr, cy - pr + 2 * ss, cx + pr, cy + pr + 2 * ss], fill=_rgba(_tint(bf, 0.8), 180))
                d.ellipse([cx - pr, cy - pr, cx + pr, cy + pr], fill=_rgba(pc))
                d.ellipse([cx - pr * 0.45, cy - pr * 0.45, cx - pr * 0.1, cy - pr * 0.1], fill=_rgba(_tint(pc, 0.45), 140))

        out = Image.alpha_composite(sh, body).resize((size + pad * 2, size + pad * 2), Image.Resampling.LANCZOS)
        if abs(tilt_deg) > 0.1:
            out = out.rotate(tilt_deg, resample=Image.Resampling.BICUBIC, expand=True)
        self._cache[key] = out
        return out

    def render_domino(self, top_val: int, bottom_val: int, width: int = 110) -> Image.Image:
        key = ("domino", top_val, bottom_val, width, self.palette.name)
        if key in self._cache:
            return self._cache[key]
        ss, pad, h = 2, 16, width * 2
        img = Image.new("RGBA", ((width + pad * 2) * ss, (h + pad * 2) * ss), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        x0, y0, x1, y1, r = pad * ss, pad * ss, (pad + width) * ss, (pad + h) * ss, int(width * ss * 0.16)
        d.rounded_rectangle([x0 + 4 * ss, y0 + 8 * ss, x1 + 4 * ss, y1 + 8 * ss], radius=r, fill=_rgba(self.palette.shadow, 65))
        d.rounded_rectangle([x0, y0, x1, y1], radius=r, fill=_rgba(self.palette.die_face), outline=_rgba(self.palette.card_border), width=4 * ss)
        mid_y = (y0 + y1) // 2
        d.line([(x0 + 14 * ss, mid_y), (x1 - 14 * ss, mid_y)], fill=_rgba(self.palette.card_border), width=4 * ss)
        pr = int(width * ss * 0.085)
        for half_idx, val in enumerate((top_val, bottom_val)):
            if val <= 0:
                continue
            v = min(6, val)
            hy0 = y0 if half_idx == 0 else mid_y
            pc = DIE_PIP_COLORS.get(v, self.palette.die_pip) if sum(self.palette.die_face) > 400 else self.palette.die_pip
            for px, py in _PIP_LAYOUTS[v]:
                cx, cy = x0 + px * (width * ss), hy0 + py * (width * ss)
                d.ellipse([cx - pr, cy - pr, cx + pr, cy + pr], fill=_rgba(pc))
        out = img.resize((width + pad * 2, h + pad * 2), Image.Resampling.LANCZOS)
        self._cache[key] = out
        return out

    def render_clock(self, hour: int, minute: int, size: int = 210, highlight_color: Optional[RGB] = None) -> Image.Image:
        key = ("clock", hour % 12, minute % 60, size, highlight_color, self.palette.name)
        if key in self._cache:
            return self._cache[key]
        ss, pad = 2, 16
        S = (size + pad * 2) * ss
        img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        cx = cy = S / 2.0
        R = (size * ss) / 2.0
        d.ellipse([cx - R + 3 * ss, cy - R + 7 * ss, cx + R + 3 * ss, cy + R + 7 * ss], fill=_rgba(self.palette.shadow, 55))
        d.ellipse([cx - R, cy - R, cx + R, cy + R], fill=_rgba(self.palette.card), outline=_rgba(highlight_color or self.palette.accent_primary), width=7 * ss)
        for i in range(12):
            ang = math.radians(i * 30 - 90)
            r_out, r_in = R * 0.86, R * (0.72 if i % 3 == 0 else 0.79)
            d.line([(cx + math.cos(ang) * r_in, cy + math.sin(ang) * r_in), (cx + math.cos(ang) * r_out, cy + math.sin(ang) * r_out)], fill=_rgba(self.palette.text_secondary), width=5 * ss if i % 3 == 0 else 3 * ss)
        nf = self.fm.get_font("Atkinson Hyperlegible", int(R * 0.27), 700)
        for lbl, deg in [("12", -90), ("3", 0), ("6", 90), ("9", 180)]:
            ang = math.radians(deg)
            draw_centered_text(d, (cx + math.cos(ang) * R * 0.56, cy + math.sin(ang) * R * 0.56), lbl, nf, fill=_rgba(self.palette.text_primary))
        ma, ha = math.radians(minute * 6 - 90), math.radians(((hour % 12) + minute / 60.0) * 30 - 90)
        d.line([(cx, cy), (cx + math.cos(ha) * R * 0.45, cy + math.sin(ha) * R * 0.45)], fill=_rgba(self.palette.text_primary), width=8 * ss)
        d.line([(cx, cy), (cx + math.cos(ma) * R * 0.68, cy + math.sin(ma) * R * 0.68)], fill=_rgba(self.palette.accent_secondary), width=6 * ss)
        d.ellipse([cx - 9 * ss, cy - 9 * ss, cx + 9 * ss, cy + 9 * ss], fill=_rgba(self.palette.accent_primary))
        out = img.resize((size + pad * 2, size + pad * 2), Image.Resampling.LANCZOS)
        self._cache[key] = out
        return out

    def render_matchstick_digit(self, ch: str, height: int = 120) -> Image.Image:
        key = ("match", ch, height, self.palette.name)
        if key in self._cache:
            return self._cache[key]
        ss, w, pad = 2, int(height * 0.72), 14
        W, H = (w + pad * 2) * ss, (height + pad * 2) * ss
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        thick = max(6, int(height * ss * 0.085))
        x0, y0, x1, y1 = pad * ss + thick, pad * ss + thick, W - pad * ss - thick, H - pad * ss - thick
        ym = (y0 + y1) // 2

        def stick(p1, p2):
            d.line([p1, p2], fill=(146, 102, 46, 255), width=thick + 4)
            d.line([p1, p2], fill=(218, 174, 108, 255), width=thick)
            hr = int(thick * 0.72)
            d.ellipse([p2[0] - hr, p2[1] - hr, p2[0] + hr, p2[1] + hr], fill=(195, 34, 34, 255))

        segs = {0: ((x0 + thick, y0), (x1 - thick, y0)), 1: ((x0, y0 + thick), (x0, ym - thick)), 2: ((x1, y0 + thick), (x1, ym - thick)), 3: ((x0 + thick, ym), (x1 - thick, ym)), 4: ((x0, ym + thick), (x0, y1 - thick)), 5: ((x1, ym + thick), (x1, y1 - thick)), 6: ((x0 + thick, y1), (x1 - thick, y1))}
        if ch in _MATCH_SEGS:
            for s in _MATCH_SEGS[ch]:
                stick(*segs[s])
        elif ch in ("+", "-", "="):
            xm, span = (x0 + x1) // 2, int((x1 - x0) * 0.38)
            if ch == "+":
                stick((xm - span, ym), (xm + span, ym))
                stick((xm, ym - span), (xm, ym + span))
            elif ch == "-":
                stick((xm - span, ym), (xm + span, ym))
            else:
                off = int(thick * 1.4)
                stick((xm - span, ym - off), (xm + span, ym - off))
                stick((xm - span, ym + off), (xm + span, ym + off))
        out = img.resize((w + pad * 2, height + pad * 2), Image.Resampling.LANCZOS)
        self._cache[key] = out
        return out

    def render_icon(self, name: str, size: int = 140, primary_color: Optional[RGB] = None, secondary_color: Optional[RGB] = None) -> Image.Image:
        key = ("icon", name, size, primary_color, secondary_color)
        if key in self._cache:
            return self._cache[key]
        ss = 3
        S = size * ss
        img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        cx = cy = S / 2.0
        u = S / 100.0

        if name == "apple":
            bc, lc = primary_color or (212, 36, 42), secondary_color or (22, 148, 68)
            d.ellipse([18 * u, 28 * u, 60 * u, 86 * u], fill=_rgba(bc))
            d.ellipse([40 * u, 28 * u, 82 * u, 86 * u], fill=_rgba(bc))
            d.polygon([(38 * u, 74 * u), (62 * u, 74 * u), (50 * u, 86 * u)], fill=_rgba(bc))
            d.ellipse([26 * u, 38 * u, 36 * u, 54 * u], fill=_rgba(_tint(bc, 0.55), 185))
            d.line([(50 * u, 32 * u), (54 * u, 16 * u)], fill=(104, 62, 24, 255), width=max(3, int(4.5 * u)))
            d.polygon([(53 * u, 23 * u), (74 * u, 14 * u), (70 * u, 28 * u)], fill=_rgba(lc))
        elif name == "star":
            col, rim = primary_color or (234, 164, 12), secondary_color or (164, 98, 4)
            pts = [(cx + math.cos(math.radians(i * 36 - 90)) * (42 if i % 2 == 0 else 18) * u, cy + 3 * u + math.sin(math.radians(i * 36 - 90)) * (42 if i % 2 == 0 else 18) * u) for i in range(10)]
            d.polygon(pts, fill=_rgba(col), outline=_rgba(rim), width=max(3, int(3.2 * u)))
            d.polygon([(cx + math.cos(math.radians(i * 36 - 90)) * (25 if i % 2 == 0 else 11) * u, cy + 3 * u + math.sin(math.radians(i * 36 - 90)) * (25 if i % 2 == 0 else 11) * u) for i in range(10)], fill=_rgba(_tint(col, 0.35)))
        elif name == "umbrella":
            dc, sc = primary_color or (24, 90, 204), secondary_color or (250, 204, 21)
            d.pieslice([12 * u, 16 * u, 88 * u, 76 * u], start=180, end=360, fill=_rgba(dc))
            d.pieslice([31 * u, 16 * u, 69 * u, 76 * u], start=180, end=360, fill=_rgba(sc))
            d.line([(50 * u, 12 * u), (50 * u, 76 * u)], fill=(96, 56, 24, 255), width=max(3, int(4.5 * u)))
            d.arc([50 * u, 67 * u, 68 * u, 85 * u], start=0, end=180, fill=(96, 56, 24, 255), width=max(3, int(4.5 * u)))
        elif name == "key":
            col, rim = primary_color or (214, 148, 12), secondary_color or (134, 82, 4)
            d.ellipse([12 * u, 30 * u, 48 * u, 66 * u], fill=_rgba(col), outline=_rgba(rim), width=max(3, int(3.5 * u)))
            d.ellipse([22 * u, 40 * u, 38 * u, 56 * u], fill=(0, 0, 0, 0), outline=_rgba(rim), width=max(2, int(2.8 * u)))
            d.rounded_rectangle([44 * u, 43 * u, 88 * u, 53 * u], radius=3 * u, fill=_rgba(col), outline=_rgba(rim), width=max(2, int(2.5 * u)))
            d.rectangle([66 * u, 52 * u, 73 * u, 67 * u], fill=_rgba(col), outline=_rgba(rim), width=max(2, int(2 * u)))
            d.rectangle([78 * u, 52 * u, 85 * u, 63 * u], fill=_rgba(col), outline=_rgba(rim), width=max(2, int(2 * u)))
        elif name == "cup":
            col, tea = primary_color or (24, 118, 110), secondary_color or (156, 78, 22)
            d.arc([62 * u, 36 * u, 86 * u, 68 * u], start=270, end=90, fill=_rgba(_shade(col, 0.85)), width=max(4, int(5.5 * u)))
            d.rounded_rectangle([20 * u, 32 * u, 72 * u, 76 * u], radius=14 * u, fill=_rgba(col))
            d.ellipse([20 * u, 26 * u, 72 * u, 40 * u], fill=_rgba(_tint(col, 0.45)))
            d.ellipse([25 * u, 28 * u, 67 * u, 38 * u], fill=_rgba(tea))
            d.rounded_rectangle([12 * u, 76 * u, 80 * u, 85 * u], radius=4 * u, fill=_rgba(_shade(col, 0.78)))
        elif name == "house":
            wc, rc = secondary_color or (248, 238, 214), primary_color or (194, 42, 42)
            d.rectangle([22 * u, 46 * u, 78 * u, 84 * u], fill=_rgba(wc), outline=(72, 56, 42, 255), width=max(2, int(3 * u)))
            d.polygon([(12 * u, 48 * u), (50 * u, 16 * u), (88 * u, 48 * u)], fill=_rgba(rc), outline=(120, 20, 20, 255), width=max(2, int(3 * u)))
            d.rounded_rectangle([43 * u, 58 * u, 57 * u, 84 * u], radius=3 * u, fill=(118, 64, 28, 255))
            d.rectangle([28 * u, 54 * u, 38 * u, 66 * u], fill=(56, 168, 232, 255), outline=(72, 56, 42, 255), width=max(2, int(2 * u)))
            d.rectangle([62 * u, 54 * u, 72 * u, 66 * u], fill=(56, 168, 232, 255), outline=(72, 56, 42, 255), width=max(2, int(2 * u)))
        elif name == "sun":
            col, core = primary_color or (245, 168, 12), secondary_color or (252, 212, 56)
            for i in range(12):
                ang = math.radians(i * 30)
                d.line([(cx + math.cos(ang) * 28 * u, cy + math.sin(ang) * 28 * u), (cx + math.cos(ang) * 43 * u, cy + math.sin(ang) * 43 * u)], fill=_rgba(col), width=max(3, int(5 * u)))
            d.ellipse([26 * u, 26 * u, 74 * u, 74 * u], fill=_rgba(core), outline=_rgba(col), width=max(3, int(4 * u)))
        elif name == "heart":
            col = primary_color or (210, 28, 62)
            d.ellipse([16 * u, 22 * u, 54 * u, 60 * u], fill=_rgba(col))
            d.ellipse([46 * u, 22 * u, 84 * u, 60 * u], fill=_rgba(col))
            d.polygon([(18 * u, 46 * u), (82 * u, 46 * u), (50 * u, 84 * u)], fill=_rgba(col))
            d.ellipse([25 * u, 30 * u, 35 * u, 40 * u], fill=_rgba(_tint(col, 0.55), 180))
        elif name == "leaf":
            col, vein = primary_color or (16, 138, 68), secondary_color or (184, 240, 198)
            d.polygon([(20 * u, 76 * u), (24 * u, 28 * u), (78 * u, 18 * u), (74 * u, 68 * u)], fill=_rgba(col))
            d.ellipse([20 * u, 22 * u, 80 * u, 76 * u], fill=_rgba(col))
            d.line([(16 * u, 84 * u), (70 * u, 30 * u)], fill=_rgba(vein), width=max(2, int(3.5 * u)))
        elif name == "crown":
            col, jewel = primary_color or (234, 174, 16), secondary_color or (196, 28, 48)
            d.polygon([(16 * u, 74 * u), (16 * u, 34 * u), (34 * u, 52 * u), (50 * u, 24 * u), (66 * u, 52 * u), (84 * u, 34 * u), (84 * u, 74 * u)], fill=_rgba(col), outline=(146, 92, 6, 255), width=max(2, int(3 * u)))
            for jx, jy in [(16, 32), (50, 22), (84, 32)]:
                d.ellipse([(jx - 5) * u, (jy - 5) * u, (jx + 5) * u, (jy + 5) * u], fill=_rgba(jewel))
            d.rectangle([16 * u, 68 * u, 84 * u, 78 * u], fill=(164, 102, 8, 255))
        elif name == "bell":
            col, rim = primary_color or (234, 168, 18), secondary_color or (146, 92, 6)
            d.ellipse([44 * u, 12 * u, 56 * u, 24 * u], fill=_rgba(rim))
            d.ellipse([42 * u, 72 * u, 58 * u, 88 * u], fill=_rgba(rim))
            d.chord([24 * u, 20 * u, 76 * u, 74 * u], start=180, end=360, fill=_rgba(col), outline=_rgba(rim), width=max(2, int(3 * u)))
            d.polygon([(24 * u, 46 * u), (76 * u, 46 * u), (86 * u, 74 * u), (14 * u, 74 * u)], fill=_rgba(col), outline=_rgba(rim), width=max(2, int(3 * u)))
        elif name == "glasses":
            fc, lc = primary_color or (24, 34, 58), secondary_color or (186, 226, 248)
            d.ellipse([10 * u, 32 * u, 44 * u, 66 * u], fill=_rgba(lc, 180), outline=_rgba(fc), width=max(4, int(5.5 * u)))
            d.ellipse([56 * u, 32 * u, 90 * u, 66 * u], fill=_rgba(lc, 180), outline=_rgba(fc), width=max(4, int(5.5 * u)))
            d.arc([42 * u, 40 * u, 58 * u, 54 * u], start=180, end=360, fill=_rgba(fc), width=max(3, int(4.5 * u)))

        out = img.resize((size, size), Image.Resampling.LANCZOS)
        self._cache[key] = out
        return out

    def render_brain_logo(self, size: int = 120) -> Image.Image:
        key = ("brain_logo", size, self.palette.name)
        if key in self._cache:
            return self._cache[key]
        ss = 3
        S = size * ss
        img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        u = S / 100.0
        d.ellipse([4 * u, 4 * u, 96 * u, 96 * u], fill=_rgba(self.palette.accent_primary))
        d.ellipse([9 * u, 9 * u, 91 * u, 91 * u], outline=_rgba(self.palette.accent_primary_text, 120), width=max(2, int(2.5 * u)))
        bc = _rgba(self.palette.accent_primary_text)
        for box in ([20 * u, 26 * u, 52 * u, 72 * u], [48 * u, 26 * u, 80 * u, 72 * u], [26 * u, 20 * u, 50 * u, 46 * u], [50 * u, 20 * u, 74 * u, 46 * u]):
            d.ellipse(box, fill=bc)
        d.line([(50 * u, 22 * u), (50 * u, 74 * u)], fill=_rgba(self.palette.accent_primary), width=max(3, int(4 * u)))
        d.polygon([(50 * u, 30 * u), (42 * u, 48 * u), (52 * u, 48 * u), (46 * u, 66 * u), (60 * u, 44 * u), (50 * u, 44 * u)], fill=_rgba(self.palette.accent_secondary))
        out = img.resize((size, size), Image.Resampling.LANCZOS)
        self._cache[key] = out
        return out

    def render_radial_timer(self, seconds_left: float, total_seconds: float, size: int = 136) -> Image.Image:
        step = int(round(clamp01(seconds_left / max(0.001, total_seconds)) * 120))
        disp = str(max(0, int(math.ceil(seconds_left))))
        key = ("timer", step, disp, size, self.palette.name)
        if key in self._cache:
            return self._cache[key]
        frac, ss = step / 120.0, 2
        S = size * ss
        img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        pad = 10 * ss
        rc = self.palette.accent_primary if frac > 0.45 else (self.palette.warning if frac > 0.2 else self.palette.danger)
        d.ellipse([pad, pad, S - pad, S - pad], fill=_rgba(self.palette.card), outline=_rgba(self.palette.card_border), width=6 * ss)
        if frac > 0.01:
            d.arc([pad + 4 * ss, pad + 4 * ss, S - pad - 4 * ss, S - pad - 4 * ss], start=-90, end=-90 + 360 * frac, fill=_rgba(rc), width=11 * ss)
        draw_centered_text(d, (S / 2.0, S / 2.0), disp, self.fm.get_font("Space Mono", int(size * ss * 0.40), 700), fill=_rgba(self.palette.text_primary))
        out = img.resize((size, size), Image.Resampling.LANCZOS)
        self._cache[key] = out
        return out

    def render_highlight_ring(self, size: int, color: RGB, thickness: int = 10, with_check: bool = True) -> Image.Image:
        key = ("ring", size, color, thickness, with_check)
        if key in self._cache:
            return self._cache[key]
        ss, pad = 2, 14
        S = (size + pad * 2) * ss
        img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        x0, y0, x1, y1 = pad * ss, pad * ss, S - pad * ss, S - pad * ss
        d.ellipse([x0, y0, x1, y1], outline=_rgba(color, 70), width=(thickness + 10) * ss)
        d.ellipse([x0, y0, x1, y1], outline=_rgba(color, 255), width=thickness * ss)
        if with_check:
            br = int(size * ss * 0.16)
            bx, by = x1 - br * 0.6, y0 + br * 0.6
            d.ellipse([bx - br, by - br, bx + br, by + br], fill=_rgba(color), outline=(255, 255, 255, 255), width=3 * ss)
            d.line([(bx - br * 0.42, by), (bx - br * 0.1, by + br * 0.36), (bx + br * 0.48, by - br * 0.34)], fill=(255, 255, 255, 255), width=max(4, int(br * 0.28)))
        out = img.resize((size + pad * 2, size + pad * 2), Image.Resampling.LANCZOS)
        self._cache[key] = out
        return out


def draw_confetti_burst(canvas: Image.Image, t_since_burst: float, origin: Tuple[float, float], palette: ThemePalette, count: int = 36, seed: int = 42) -> None:
    if t_since_burst < 0 or t_since_burst > 3.2:
        return
    rng = random.Random(seed)
    d = ImageDraw.Draw(canvas)
    colors = [palette.accent_primary, palette.accent_secondary, palette.success, palette.warning, (214, 48, 88)]
    ox, oy = origin
    w, h = canvas.size
    for i in range(count):
        ang, spd = rng.uniform(-math.pi * 0.92, -math.pi * 0.08), rng.uniform(260, 740)
        px = ox + math.cos(ang) * spd * t_since_burst
        py = oy + math.sin(ang) * spd * t_since_burst + 0.5 * 760.0 * (t_since_burst ** 2)
        if -20 <= px <= w + 20 and -20 <= py <= h + 20:
            sz, col = rng.randint(7, 13), colors[i % len(colors)]
            if i % 2 == 0:
                d.ellipse([px - sz, py - sz, px + sz, py + sz], fill=col)
            else:
                d.rounded_rectangle([px - sz, py - sz * 0.6, px + sz, py + sz * 0.6], radius=3, fill=col)


# =============================================================================
# 5. GENTLE PROCEDURAL AUDIO ENGINE
# =============================================================================

class SoundTimeline:
    """Stereo 44.1 kHz procedural synthesizer (pad bed, wooden ticks, chimes, whooshes)."""

    def __init__(self, duration_sec: float, sample_rate: int = 44100):
        self.duration_sec, self.sr = float(duration_sec), sample_rate
        self.n_samples = max(1, int(math.ceil(duration_sec * sample_rate)))
        self.buffer = np.zeros((self.n_samples, 2), dtype=np.float32)

    def _mix(self, t_sec: float, sig: np.ndarray, gain: float = 1.0, pan: float = 0.0) -> None:
        start = int(round(t_sec * self.sr))
        if start >= self.n_samples or len(sig) == 0:
            return
        src_start, start = max(0, -start), max(0, start)
        avail = min(len(sig) - src_start, self.n_samples - start)
        if avail <= 0:
            return
        seg = sig[src_start : src_start + avail] * gain
        self.buffer[start : start + avail, 0] += seg * math.cos((pan + 1.0) * math.pi / 4.0)
        self.buffer[start : start + avail, 1] += seg * math.sin((pan + 1.0) * math.pi / 4.0)

    def add_warm_pad_bed(self, gain: float = 0.09) -> None:
        chords = [(261.63, 329.63, 392.0, 493.88), (220.0, 261.63, 329.63, 392.0), (174.61, 220.0, 261.63, 329.63), (196.0, 246.94, 293.66, 329.63)]
        t_cur, idx = 0.0, 0
        while t_cur < self.duration_sec:
            chord = chords[idx % len(chords)]
            n = int(min(2.35, self.duration_sec - t_cur) * self.sr)
            if n <= 0:
                break
            t = np.arange(n, dtype=np.float32) / self.sr
            env = np.minimum(1.0, t / 0.25) * np.exp(-t * 1.15)
            pad = sum(0.25 * np.sin(2.0 * math.pi * f * t) + 0.06 * np.sin(4.0 * math.pi * f * t) for f in chord)
            self._mix(t_cur, pad * env, gain=gain)
            for b in range(4):
                bt = t_cur + b * 0.5
                if bt >= self.duration_sec:
                    break
                nf = chord[b % len(chord)] * 2.0
                mt = np.arange(int(0.28 * self.sr), dtype=np.float32) / self.sr
                m_env = np.minimum(1.0, mt / 0.008) * np.exp(-mt * 14.0)
                mar = np.sin(2.0 * math.pi * nf * mt) + 0.22 * np.sin(2.0 * math.pi * nf * 3.98 * mt) * np.exp(-mt * 30.0)
                self._mix(bt, mar * m_env, gain=gain * 0.65, pan=-0.2 if b % 2 == 0 else 0.2)
            t_cur += 2.0
            idx += 1

    def add_tick(self, t_sec: float, urgent: bool = False, gain: float = 0.16) -> None:
        t = np.arange(int(0.09 * self.sr), dtype=np.float32) / self.sr
        f = 920.0 if urgent else 680.0
        env = np.minimum(1.0, t / 0.002) * np.exp(-t * 52.0)
        self._mix(t_sec, (np.sin(2.0 * math.pi * f * t) + 0.35 * np.sin(2.0 * math.pi * f * 2.4 * t)) * env, gain=gain * (1.25 if urgent else 1.0), pan=0.1)

    def add_pop(self, t_sec: float, pitch: float = 520.0, gain: float = 0.15) -> None:
        t = np.arange(int(0.08 * self.sr), dtype=np.float32) / self.sr
        phase = 2.0 * math.pi * np.cumsum(pitch * (1.0 + 0.45 * np.exp(-t * 45.0))) / self.sr
        self._mix(t_sec, np.sin(phase) * np.minimum(1.0, t / 0.004) * np.exp(-t * 44.0), gain=gain)

    def add_reveal_chime(self, t_sec: float, gain: float = 0.24) -> None:
        for idx, f in enumerate([523.25, 659.25, 783.99, 1046.50, 1174.66]):
            t = np.arange(int(0.65 * self.sr), dtype=np.float32) / self.sr
            env = np.minimum(1.0, t / 0.006) * np.exp(-t * 5.2)
            bell = np.sin(2.0 * math.pi * f * t) + 0.3 * np.sin(4.0 * math.pi * f * t) * np.exp(-t * 10.0) + 0.12 * np.sin(6.0 * math.pi * f * t) * np.exp(-t * 16.0)
            self._mix(t_sec + idx * 0.065, bell * env, gain=gain * (0.85 if idx > 0 else 1.0), pan=(idx - 2) * 0.15)

    def add_whoosh(self, t_sec: float, duration: float = 0.45, gain: float = 0.12) -> None:
        n = int(duration * self.sr)
        if n < 10:
            return
        noise = np.random.default_rng(int(t_sec * 1000) + 17).normal(0.0, 1.0, n).astype(np.float32)
        win = max(16, int(0.004 * self.sr))
        out = np.convolve(noise, np.ones(win, dtype=np.float32) / win, mode="same")
        env = np.sin(math.pi * (np.arange(n, dtype=np.float32) / self.sr) / duration) ** 2
        self._mix(t_sec, (out / (np.max(np.abs(out)) + 1e-6)) * env, gain=gain)

    def export_wav(self, path: str) -> None:
        peak = float(np.max(np.abs(self.buffer)))
        buf = np.tanh(self.buffer * (0.92 / peak)) * 0.95 if peak > 0.92 else self.buffer
        pcm = np.clip(buf * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(path, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(self.sr)
            wf.writeframes(pcm.tobytes())


# =============================================================================
# 6. MODULAR HIGH-RETENTION PUZZLE SCENES
# =============================================================================

@dataclass
class SceneContext:
    width: int
    height: int
    fps: int
    palette: ThemePalette
    fonts: FontManager
    assets: AssetFactory

    @property
    def scale(self) -> float:
        return min(self.width / 1920.0, self.height / 1080.0)

    def px(self, v: float) -> int:
        return max(1, int(round(v * self.scale)))


class BaseScene:
    def __init__(self, duration: float):
        self.duration = float(duration)
        self._base_bg: Optional[Image.Image] = None
        self._phase_cache: Dict[str, Image.Image] = {}

    def prepare(self, ctx: SceneContext) -> None:
        self._base_bg = ctx.assets.create_background(ctx.width, ctx.height)
        self._phase_cache.clear()

    def schedule_audio(self, timeline: SoundTimeline, t_start: float) -> None:
        pass

    def render_frame(self, t: float, ctx: SceneContext) -> Image.Image:
        return self._base_bg.copy()  # type: ignore

    def _draw_header(self, canvas: Image.Image, ctx: SceneContext, badge: str, title: str) -> None:
        d = ImageDraw.Draw(canvas)
        draw_pill_badge(d, ctx.width * 0.5, ctx.px(74), badge, ctx.fonts.get_font("Oswald", ctx.px(32), 700), bg_color=ctx.palette.accent_primary, text_color=ctx.palette.accent_primary_text, pad_x=ctx.px(30), pad_y=ctx.px(12))
        draw_centered_text(d, (ctx.width * 0.5, ctx.px(154)), title, ctx.fonts.get_font("Fredoka", ctx.px(56), 700), fill=ctx.palette.text_primary)

    def _paste_timer(self, canvas: Image.Image, ctx: SceneContext, left: float, total: float) -> None:
        sz = ctx.px(134)
        dial = ctx.assets.render_radial_timer(left, total, size=sz)
        canvas.paste(dial, (ctx.width - sz - ctx.px(44), ctx.px(36)), dial)


class IntroHookScene(BaseScene):
    def __init__(self, duration: float = 5.0, title: str = "60-SECOND BRAIN CHECK", subtitle: str = "4 FUN VISUAL PUZZLES  •  ALL AGES", cta_pill: str = "CAN YOU SOLVE ALL 4?"):
        super().__init__(duration)
        self.title, self.subtitle, self.cta_pill = title, subtitle, cta_pill

    def prepare(self, ctx: SceneContext) -> None:
        super().prepare(ctx)
        W, H = ctx.width, ctx.height
        base = self._base_bg.copy()
        card = ctx.assets.render_card(ctx.px(1380), ctx.px(730), radius=ctx.px(42), border_width=ctx.px(6), shadow_pad=ctx.px(28))
        base.paste(card, ((W - card.width) // 2, (H - card.height) // 2), card)
        logo = ctx.assets.render_brain_logo(ctx.px(148))
        base.paste(logo, ((W - logo.width) // 2, int(H * 0.19)), logo)
        d = ImageDraw.Draw(base)
        draw_pill_badge(d, W * 0.5, H * 0.42, self.cta_pill, ctx.fonts.get_font("Oswald", ctx.px(36), 700), bg_color=ctx.palette.accent_secondary, text_color=ctx.palette.accent_secondary_text, pad_x=ctx.px(36), pad_y=ctx.px(14))
        draw_centered_text(d, (W * 0.5, H * 0.56), self.title, ctx.fonts.get_font("Poppins", ctx.px(82), 800), fill=ctx.palette.text_primary)
        draw_centered_text(d, (W * 0.5, H * 0.67), self.subtitle, ctx.fonts.get_font("Atkinson Hyperlegible", ctx.px(40), 700), fill=ctx.palette.text_secondary)
        draw_pill_badge(d, W * 0.5, H * 0.78, "HIGH CONTRAST  •  LARGE PRINT  •  GET READY!", ctx.fonts.get_font("Lexend", ctx.px(30), 700), bg_color=ctx.palette.bg_alt, text_color=ctx.palette.text_primary, border_color=ctx.palette.card_border, border_width=ctx.px(3), pad_x=ctx.px(32), pad_y=ctx.px(12))
        self._phase_cache["hero"] = base
        self._die_l = ctx.assets.render_die(5, size=ctx.px(160), tilt_deg=-12)
        self._die_r = ctx.assets.render_die(3, size=ctx.px(160), tilt_deg=11)

    def schedule_audio(self, timeline: SoundTimeline, t_start: float) -> None:
        for i, f in enumerate((440.0, 554.0, 659.0)):
            timeline.add_pop(t_start + 0.25 + i * 0.3, pitch=f)

    def render_frame(self, t: float, ctx: SceneContext) -> Image.Image:
        frame = self._phase_cache["hero"].copy()
        if ease_out_back(clamp01(t / 0.65)) > 0.05:
            frame.paste(self._die_l, (ctx.px(110), int(ctx.height * 0.36 + math.sin(t * 2.8) * ctx.px(14))), self._die_l)
            frame.paste(self._die_r, (ctx.width - self._die_r.width - ctx.px(110), int(ctx.height * 0.38 + math.cos(t * 2.5) * ctx.px(14))), self._die_r)
        return frame


class DiceMathPuzzleScene(BaseScene):
    def __init__(self, duration: float = 13.0, badge: str = "PUZZLE 1 OF 4  •  NUMBER LOGIC", title: str = "WHAT NUMBER IS ON THE MYSTERY DIE?", die_a: int = 5, die_b: int = 3, die_c: int = 6, mystery_val: int = 4, think_time: float = 8.5):
        super().__init__(duration)
        self.badge, self.title, self.a, self.b, self.c, self.ans, self.think_time = badge, title, die_a, die_b, die_c, mystery_val, think_time

    def prepare(self, ctx: SceneContext) -> None:
        super().prepare(ctx)
        base = self._base_bg.copy()
        self._draw_header(base, ctx, self.badge, self.title)
        card = ctx.assets.render_card(ctx.px(1420), ctx.px(740), radius=ctx.px(36), border_width=ctx.px(5), shadow_pad=ctx.px(24))
        base.paste(card, ((ctx.width - card.width) // 2, ctx.px(210)), card)
        self._phase_cache["empty"] = base
        self._phase_cache["think"] = self._build_board(ctx, solved=False)
        self._phase_cache["solved"] = self._build_board(ctx, solved=True)

    def _build_board(self, ctx: SceneContext, solved: bool) -> Image.Image:
        frame, W = self._phase_cache["empty"].copy(), ctx.width
        op_f, res_f, dsz = ctx.fonts.get_font("Fredoka", ctx.px(68), 700), ctx.fonts.get_font("Space Mono", ctx.px(74), 700), ctx.px(142)
        rows = [([self.a, self.a], self.a + self.a, False), ([self.a, self.b], self.a + self.b, False), ([self.b, self.c, self.ans], self.b + self.c + self.ans, True)]
        ys = [ctx.px(340), ctx.px(545), ctx.px(755)]
        for r_i, (vals, tot, has_m) in enumerate(rows):
            ry = ys[r_i]
            if r_i > 0:
                ImageDraw.Draw(frame).line([(W * 0.5 - ctx.px(600), ry - ctx.px(102)), (W * 0.5 + ctx.px(600), ry - ctx.px(102))], fill=ctx.palette.card_border, width=ctx.px(3))
            xs = [W * 0.30, W * 0.48] if len(vals) == 2 else [W * 0.24, W * 0.40, W * 0.56]
            eq_x, res_x = (W * 0.61, W * 0.72) if len(vals) == 2 else (W * 0.67, W * 0.77)
            for d_i, val in enumerate(vals):
                is_t = has_m and (d_i == len(vals) - 1)
                spr = ctx.assets.render_die(val, size=dsz, is_mystery=(is_t and not solved), accent_border=ctx.palette.success if (is_t and solved) else None)
                frame.paste(spr, (int(xs[d_i] - spr.width / 2), int(ry - spr.height / 2)), spr)
                if is_t and solved:
                    ring = ctx.assets.render_highlight_ring(dsz + ctx.px(24), ctx.palette.success, thickness=ctx.px(8))
                    frame.paste(ring, (int(xs[d_i] - ring.width / 2), int(ry - ring.height / 2)), ring)
                if d_i < len(vals) - 1:
                    draw_centered_text(ImageDraw.Draw(frame), ((xs[d_i] + xs[d_i + 1]) / 2.0, ry), "+", op_f, fill=ctx.palette.text_secondary)
            d = ImageDraw.Draw(frame)
            draw_centered_text(d, (eq_x, ry), "=", op_f, fill=ctx.palette.text_secondary)
            draw_centered_text(d, (res_x, ry), str(tot), res_f, fill=ctx.palette.accent_primary)
        if solved:
            draw_pill_badge(ImageDraw.Draw(frame), W * 0.5, ctx.px(945), f"ANSWER: {self.ans}   ({self.b} + {self.c} + {self.ans} = {self.b + self.c + self.ans})", ctx.fonts.get_font("Fredoka", ctx.px(38), 700), bg_color=ctx.palette.success, text_color=ctx.palette.success_text, pad_x=ctx.px(36), pad_y=ctx.px(14))
        return frame

    def schedule_audio(self, timeline: SoundTimeline, t_start: float) -> None:
        for i in range(3):
            timeline.add_pop(t_start + 0.2 + i * 0.35, pitch=460 + i * 70)
        for sec in range(2, int(self.think_time)):
            timeline.add_tick(t_start + sec, urgent=(self.think_time - sec) <= 3.0)
        timeline.add_reveal_chime(t_start + self.think_time)

    def render_frame(self, t: float, ctx: SceneContext) -> Image.Image:
        W = ctx.width
        if t < self.think_time and t >= 1.35:
            frame = self._phase_cache["think"].copy()
            self._paste_timer(frame, ctx, max(0.0, self.think_time - t), self.think_time)
            return frame
        if t >= self.think_time:
            frame = self._phase_cache["solved"].copy()
            draw_confetti_burst(frame, t - self.think_time, (W * 0.56, ctx.px(755)), ctx.palette, seed=11)
            return frame

        frame = self._phase_cache["empty"].copy()
        op_f, res_f, dsz = ctx.fonts.get_font("Fredoka", ctx.px(68), 700), ctx.fonts.get_font("Space Mono", ctx.px(74), 700), ctx.px(142)
        rows = [([self.a, self.a], self.a + self.a, 0.15, False), ([self.a, self.b], self.a + self.b, 0.50, False), ([self.b, self.c, self.ans], self.b + self.c + self.ans, 0.85, True)]
        ys = [ctx.px(340), ctx.px(545), ctx.px(755)]
        for r_i, (vals, tot, ent, has_m) in enumerate(rows):
            ry, p = ys[r_i], ease_out_back(clamp01((t - ent) / 0.45))
            if p <= 0.05:
                continue
            if r_i > 0:
                ImageDraw.Draw(frame).line([(W * 0.5 - ctx.px(600), ry - ctx.px(102)), (W * 0.5 + ctx.px(600), ry - ctx.px(102))], fill=ctx.palette.card_border, width=ctx.px(3))
            xs = [W * 0.30, W * 0.48] if len(vals) == 2 else [W * 0.24, W * 0.40, W * 0.56]
            eq_x, res_x = (W * 0.61, W * 0.72) if len(vals) == 2 else (W * 0.67, W * 0.77)
            for d_i, val in enumerate(vals):
                spr = ctx.assets.render_die(val, size=dsz, is_mystery=(has_m and d_i == len(vals) - 1))
                if abs(p - 1.0) > 0.02:
                    spr = spr.resize((max(4, int(spr.width * p)), max(4, int(spr.height * p))), Image.Resampling.BILINEAR)
                frame.paste(spr, (int(xs[d_i] - spr.width / 2), int(ry - spr.height / 2)), spr)
                if d_i < len(vals) - 1:
                    draw_centered_text(ImageDraw.Draw(frame), ((xs[d_i] + xs[d_i + 1]) / 2.0, ry), "+", op_f, fill=ctx.palette.text_secondary)
            d = ImageDraw.Draw(frame)
            draw_centered_text(d, (eq_x, ry), "=", op_f, fill=ctx.palette.text_secondary)
            draw_centered_text(d, (res_x, ry), str(tot), res_f, fill=ctx.palette.accent_primary)
        self._paste_timer(frame, ctx, max(0.0, self.think_time - t), self.think_time)
        return frame


class OddOneOutGridScene(BaseScene):
    def __init__(self, duration: float = 12.5, badge: str = "PUZZLE 2 OF 4  •  OBSERVATION TEST", title: str = "FIND THE ONE DIFFERENT NUMBER!", common_token: str = "68", odd_token: str = "69", cols: int = 6, rows: int = 4, odd_pos: Tuple[int, int] = (2, 4), think_time: float = 8.5):
        super().__init__(duration)
        self.badge, self.title, self.common, self.odd = badge, title, common_token, odd_token
        self.cols, self.rows, self.odd_pos, self.think_time = cols, rows, odd_pos, think_time

    def prepare(self, ctx: SceneContext) -> None:
        super().prepare(ctx)
        base = self._base_bg.copy()
        self._draw_header(base, ctx, self.badge, self.title)
        card = ctx.assets.render_card(ctx.px(1520), ctx.px(740), radius=ctx.px(36), border_width=ctx.px(5), shadow_pad=ctx.px(24))
        base.paste(card, ((ctx.width - card.width) // 2, ctx.px(210)), card)
        self._phase_cache["empty"] = base
        self._phase_cache["think"] = self._build_grid(ctx, solved=False)
        self._phase_cache["solved"] = self._build_grid(ctx, solved=True)

    def _build_grid(self, ctx: SceneContext, solved: bool) -> Image.Image:
        frame, W = self._phase_cache["empty"].copy(), ctx.width
        gw, gh = ctx.px(1380), ctx.px(620)
        x0, y0, cw, ch = (W - gw) / 2.0, ctx.px(270), gw / self.cols, gh / self.rows
        d, nf = ImageDraw.Draw(frame), ctx.fonts.get_font("Space Mono", ctx.px(66), 700)
        for r in range(self.rows):
            for c in range(self.cols):
                is_odd = (r, c) == self.odd_pos
                cx, cy, bw, bh = x0 + (c + 0.5) * cw, y0 + (r + 0.5) * ch, cw * 0.84, ch * 0.82
                fc = ctx.palette.success if (solved and is_odd) else (ctx.palette.bg_alt if solved else ctx.palette.bg)
                tc = ctx.palette.success_text if (solved and is_odd) else (ctx.palette.text_secondary if solved else ctx.palette.text_primary)
                bc = ctx.palette.accent_primary if (solved and is_odd) else ctx.palette.card_border
                d.rounded_rectangle([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], radius=ctx.px(22), fill=fc, outline=bc, width=ctx.px(4))
                draw_centered_text(d, (cx, cy), self.odd if is_odd else self.common, nf, fill=tc)
        if solved:
            ro, co = self.odd_pos
            cx, cy = x0 + (co + 0.5) * cw, y0 + (ro + 0.5) * ch
            ring = ctx.assets.render_highlight_ring(ctx.px(165), ctx.palette.success, thickness=ctx.px(9))
            frame.paste(ring, (int(cx - ring.width / 2), int(cy - ring.height / 2)), ring)
            draw_pill_badge(ImageDraw.Draw(frame), W * 0.5, ctx.px(960), f"FOUND '{self.odd}' AT ROW {ro + 1}, COLUMN {co + 1}!", ctx.fonts.get_font("Fredoka", ctx.px(38), 700), bg_color=ctx.palette.success, text_color=ctx.palette.success_text, pad_x=ctx.px(38), pad_y=ctx.px(14))
        return frame

    def schedule_audio(self, timeline: SoundTimeline, t_start: float) -> None:
        timeline.add_pop(t_start + 0.2, pitch=500.0)
        for sec in range(2, int(self.think_time)):
            timeline.add_tick(t_start + sec, urgent=(self.think_time - sec) <= 3.0)
        timeline.add_reveal_chime(t_start + self.think_time)

    def render_frame(self, t: float, ctx: SceneContext) -> Image.Image:
        W = ctx.width
        enter_done = 0.04 * (self.rows * self.cols) + 0.36
        if t < self.think_time and t >= enter_done:
            frame = self._phase_cache["think"].copy()
            self._paste_timer(frame, ctx, max(0.0, self.think_time - t), self.think_time)
            return frame
        if t >= self.think_time:
            frame = self._phase_cache["solved"].copy()
            gw, gh = ctx.px(1380), ctx.px(620)
            ro, co = self.odd_pos
            draw_confetti_burst(frame, t - self.think_time, ((W - gw) / 2.0 + (co + 0.5) * (gw / self.cols), ctx.px(270) + (ro + 0.5) * (gh / self.rows)), ctx.palette, seed=29)
            return frame
        frame = self._phase_cache["empty"].copy()
        d, gw, gh = ImageDraw.Draw(frame), ctx.px(1380), ctx.px(620)
        x0, y0, cw, ch = (W - gw) / 2.0, ctx.px(270), gw / self.cols, gh / self.rows
        nf = ctx.fonts.get_font("Space Mono", ctx.px(66), 700)
        for r in range(self.rows):
            for c in range(self.cols):
                pop = ease_out_back(clamp01((t - 0.04 * (r * self.cols + c)) / 0.35))
                if pop <= 0.08:
                    continue
                cx, cy, bw, bh = x0 + (c + 0.5) * cw, y0 + (r + 0.5) * ch, cw * 0.84 * pop, ch * 0.82 * pop
                d.rounded_rectangle([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], radius=ctx.px(22), fill=ctx.palette.bg, outline=ctx.palette.card_border, width=ctx.px(4))
                if pop > 0.65:
                    draw_centered_text(d, (cx, cy), self.odd if (r, c) == self.odd_pos else self.common, nf, fill=ctx.palette.text_primary)
        self._paste_timer(frame, ctx, max(0.0, self.think_time - t), self.think_time)
        return frame


class MemoryFlashScene(BaseScene):
    def __init__(self, duration: float = 15.0, badge: str = "PUZZLE 3 OF 4  •  WORKING MEMORY", items: Tuple[str, ...] = ("apple", "key", "umbrella", "crown", "house", "cup"), missing_index: int = 2, memorize_dur: float = 5.0, recall_dur: float = 6.5):
        super().__init__(duration)
        self.badge, self.items, self.missing_idx = badge, list(items), missing_index
        self.memorize_dur, self.recall_dur, self.reveal_t = memorize_dur, recall_dur, memorize_dur + recall_dur

    def prepare(self, ctx: SceneContext) -> None:
        super().prepare(ctx)
        for ph in ("mem", "recall", "reveal"):
            self._phase_cache[ph] = self._build_phase(ctx, ph)

    def _build_phase(self, ctx: SceneContext, phase: str) -> Image.Image:
        frame, W = self._base_bg.copy(), ctx.width
        title = "MEMORIZE ALL 6 ITEMS!" if phase == "mem" else ("WHICH ITEM DISAPPEARED?" if phase == "recall" else f"IT WAS THE {self.items[self.missing_idx].upper()}!")
        self._draw_header(frame, ctx, self.badge, title)
        cols, cw, ch, gx, gy = 3, ctx.px(420), ctx.px(320), ctx.px(56), ctx.px(42)
        sx, sy = (W - (cols * cw + (cols - 1) * gx)) / 2.0, ctx.px(240)
        lf, qf, isz = ctx.fonts.get_font("Nunito", ctx.px(38), 800), ctx.fonts.get_font("Fredoka", ctx.px(130), 700), ctx.px(164)
        for idx, name in enumerate(self.items):
            r, c = idx // cols, idx % cols
            cx, cy, is_m = sx + c * (cw + gx) + cw / 2.0, sy + r * (ch + gy) + ch / 2.0, idx == self.missing_idx
            bg_c = ctx.palette.accent_primary if (is_m and phase == "recall") else ctx.palette.card
            bd_c = ctx.palette.accent_primary if (is_m and phase == "recall") else (ctx.palette.success if (is_m and phase == "reveal") else ctx.palette.card_border)
            spr = ctx.assets.render_card(cw, ch, bg_color=bg_c, border_color=bd_c, radius=ctx.px(32), border_width=ctx.px(6 if (is_m and phase == "reveal") else 4), shadow_pad=ctx.px(20))
            frame.paste(spr, (int(cx - spr.width / 2), int(cy - spr.height / 2)), spr)
            if is_m and phase == "recall":
                draw_centered_text(ImageDraw.Draw(frame), (cx, cy - ctx.px(10)), "?", qf, fill=ctx.palette.accent_primary_text)
            else:
                ic = ctx.assets.render_icon(name, size=isz)
                frame.paste(ic, (int(cx - ic.width / 2), int(cy - ctx.px(32) - ic.height / 2)), ic)
                draw_centered_text(ImageDraw.Draw(frame), (cx, cy + ctx.px(96)), name.upper(), lf, fill=ctx.palette.text_primary)
            if is_m and phase == "reveal":
                ring = ctx.assets.render_highlight_ring(ctx.px(240), ctx.palette.success, thickness=ctx.px(9))
                frame.paste(ring, (int(cx - ring.width / 2), int(cy - ring.height / 2)), ring)
        return frame

    def schedule_audio(self, timeline: SoundTimeline, t_start: float) -> None:
        for i in range(len(self.items)):
            timeline.add_pop(t_start + 0.15 + i * 0.12, pitch=440 + i * 50)
        timeline.add_whoosh(t_start + self.memorize_dur - 0.15, duration=0.45)
        for sec in range(1, int(self.recall_dur)):
            timeline.add_tick(t_start + self.memorize_dur + sec, urgent=(self.recall_dur - sec) <= 3.0)
        timeline.add_reveal_chime(t_start + self.reveal_t)

    def render_frame(self, t: float, ctx: SceneContext) -> Image.Image:
        if t < self.memorize_dur:
            frame = self._phase_cache["mem"].copy()
            self._paste_timer(frame, ctx, self.memorize_dur - t, self.memorize_dur)
            return frame
        if t < self.reveal_t:
            frame = self._phase_cache["recall"].copy()
            self._paste_timer(frame, ctx, self.reveal_t - t, self.recall_dur)
            return frame
        frame = self._phase_cache["reveal"].copy()
        cols, cw, ch, gx, gy = 3, ctx.px(420), ctx.px(320), ctx.px(56), ctx.px(42)
        sx = (ctx.width - (cols * cw + (cols - 1) * gx)) / 2.0
        mr, mc = self.missing_idx // cols, self.missing_idx % cols
        draw_confetti_burst(frame, t - self.reveal_t, (sx + mc * (cw + gx) + cw / 2.0, ctx.px(240) + mr * (ch + gy) + ch / 2.0), ctx.palette, seed=77)
        return frame


class SpotDifferenceScene(BaseScene):
    def __init__(self, duration: float = 13.0, badge: str = "PUZZLE 4 OF 4  •  SPOT THE DIFFERENCE", title: str = "FIND ALL 3 DIFFERENCES!", think_time: float = 9.0):
        super().__init__(duration)
        self.badge, self.title, self.think_time = badge, title, think_time

    def _draw_room(self, ctx: SceneContext, variant: str) -> Image.Image:
        pw, ph = ctx.px(760), ctx.px(650)
        panel = Image.new("RGB", (pw, ph), ctx.palette.card)
        d = ImageDraw.Draw(panel)
        d.rectangle([0, 0, pw, int(ph * 0.72)], fill=(238, 244, 250))
        d.rectangle([0, int(ph * 0.72), pw, ph], fill=(224, 198, 158))
        d.line([(0, int(ph * 0.72)), (pw, int(ph * 0.72))], fill=(140, 108, 70), width=ctx.px(5))
        wx0, wy0, wx1, wy1 = int(pw * 0.09), int(ph * 0.14), int(pw * 0.36), int(ph * 0.48)
        d.rectangle([wx0, wy0, wx1, wy1], fill=(162, 212, 248), outline=(92, 62, 34), width=ctx.px(7))
        sky = ctx.assets.render_icon("sun" if variant == "A" else "star", size=ctx.px(110))
        panel.paste(sky, ((wx0 + wx1 - sky.width) // 2, (wy0 + wy1 - sky.height) // 2), sky)
        d = ImageDraw.Draw(panel)
        d.line([((wx0 + wx1) // 2, wy0), ((wx0 + wx1) // 2, wy1)], fill=(92, 62, 34), width=ctx.px(4))
        d.line([(wx0, (wy0 + wy1) // 2), (wx1, (wy0 + wy1) // 2)], fill=(92, 62, 34), width=ctx.px(4))
        clk = ctx.assets.render_clock(3 if variant == "A" else 9, 0, size=ctx.px(175))
        panel.paste(clk, (int(pw * 0.62), int(ph * 0.11)), clk)
        d = ImageDraw.Draw(panel)
        tx0, ty0, tx1, ty1 = int(pw * 0.18), int(ph * 0.63), int(pw * 0.82), int(ph * 0.69)
        d.rounded_rectangle([tx0, ty0, tx1, ty1], radius=ctx.px(8), fill=(154, 96, 46), outline=(92, 54, 22), width=ctx.px(3))
        d.rectangle([int(pw * 0.24), ty1, int(pw * 0.28), int(ph * 0.88)], fill=(122, 72, 30))
        d.rectangle([int(pw * 0.72), ty1, int(pw * 0.76), int(ph * 0.88)], fill=(122, 72, 30))
        cup, tbl = ctx.assets.render_icon("cup", size=ctx.px(110)), ctx.assets.render_icon("apple" if variant == "A" else "bell", size=ctx.px(115))
        panel.paste(cup, (int(pw * 0.25), int(ph * 0.48)), cup)
        panel.paste(tbl, (int(pw * 0.56), int(ph * 0.47)), tbl)
        d = ImageDraw.Draw(panel)
        d.polygon([(int(pw * 0.83), int(ph * 0.76)), (int(pw * 0.93), int(ph * 0.76)), (int(pw * 0.91), int(ph * 0.90)), (int(pw * 0.85), int(ph * 0.90))], fill=(182, 86, 48), outline=(110, 48, 22), width=ctx.px(3))
        leaf = ctx.assets.render_icon("leaf", size=ctx.px(98))
        panel.paste(leaf, (int(pw * 0.81), int(ph * 0.62)), leaf)
        d = ImageDraw.Draw(panel)
        d.rectangle([0, 0, pw - 1, ph - 1], outline=ctx.palette.card_border, width=ctx.px(6))
        draw_pill_badge(d, pw * 0.5, ph - ctx.px(36), f"PICTURE {variant}", ctx.fonts.get_font("Oswald", ctx.px(30), 700), bg_color=ctx.palette.accent_primary if variant == "A" else ctx.palette.accent_secondary, text_color=ctx.palette.accent_primary_text if variant == "A" else ctx.palette.accent_secondary_text, pad_x=ctx.px(26), pad_y=ctx.px(8))
        return panel

    def prepare(self, ctx: SceneContext) -> None:
        super().prepare(ctx)
        pa, pb = self._draw_room(ctx, "A"), self._draw_room(ctx, "B")
        pw, ph, gap = pa.width, pa.height, ctx.px(64)
        ax, bx, py = int(ctx.width * 0.5 - gap * 0.5 - pw), int(ctx.width * 0.5 + gap * 0.5), ctx.px(230)
        base = self._base_bg.copy()
        self._draw_header(base, ctx, self.badge, self.title)
        base.paste(pa, (ax, py))
        base.paste(pb, (bx, py))
        self._phase_cache["think"], self._geom = base, (bx, py, pw, ph)

    def schedule_audio(self, timeline: SoundTimeline, t_start: float) -> None:
        timeline.add_pop(t_start + 0.25, pitch=480.0)
        for sec in range(2, int(self.think_time)):
            timeline.add_tick(t_start + sec, urgent=(self.think_time - sec) <= 3.0)
        timeline.add_reveal_chime(t_start + self.think_time)

    def render_frame(self, t: float, ctx: SceneContext) -> Image.Image:
        frame = self._phase_cache["think"].copy()
        if t < self.think_time:
            self._paste_timer(frame, ctx, max(0.0, self.think_time - t), self.think_time)
            return frame
        bx, py, pw, ph = self._geom
        dt = t - self.think_time
        for idx, (dx, dy, r_sz) in enumerate([(bx + pw * 0.225, py + ph * 0.31, ctx.px(145)), (bx + pw * 0.735, py + ph * 0.25, ctx.px(185)), (bx + pw * 0.635, py + ph * 0.56, ctx.px(145))]):
            if dt >= idx * 0.3:
                ring = ctx.assets.render_highlight_ring(r_sz, ctx.palette.success, thickness=ctx.px(8))
                frame.paste(ring, (int(dx - ring.width / 2), int(dy - ring.height / 2)), ring)
        draw_pill_badge(ImageDraw.Draw(frame), ctx.width * 0.5, ctx.px(960), "1. WINDOW STAR   •   2. CLOCK 9:00   •   3. TABLE BELL", ctx.fonts.get_font("Fredoka", ctx.px(32), 700), bg_color=ctx.palette.success, text_color=ctx.palette.success_text, pad_x=ctx.px(34), pad_y=ctx.px(12))
        draw_confetti_burst(frame, dt, (bx + pw * 0.5, py + ph * 0.4), ctx.palette, seed=91)
        return frame


class StroopReflexScene(BaseScene):
    def __init__(self, duration: float = 10.0, word_text: str = "GREEN", ink_name: str = "RED", ink_rgb: RGB = (175, 29, 29), think_time: float = 6.5):
        super().__init__(duration)
        self.word_text, self.ink_name, self.ink_rgb, self.think_time = word_text, ink_name, ink_rgb, think_time

    def prepare(self, ctx: SceneContext) -> None:
        super().prepare(ctx)
        base = self._base_bg.copy()
        self._draw_header(base, ctx, "BONUS BRAIN FLEX  •  STROOP REFLEX", "SAY THE INK COLOR — NOT THE WORD!")
        card = ctx.assets.render_card(ctx.px(980), ctx.px(440), radius=ctx.px(38), border_width=ctx.px(6))
        base.paste(card, ((ctx.width - card.width) // 2, ctx.px(300)), card)
        draw_centered_text(ImageDraw.Draw(base), (ctx.width * 0.5, ctx.px(520)), self.word_text, ctx.fonts.get_font("Poppins", ctx.px(150), 800), fill=self.ink_rgb)
        self._phase_cache["think"] = base

    def schedule_audio(self, timeline: SoundTimeline, t_start: float) -> None:
        for sec in range(2, int(self.think_time)):
            timeline.add_tick(t_start + sec, urgent=(self.think_time - sec) <= 3.0)
        timeline.add_reveal_chime(t_start + self.think_time)

    def render_frame(self, t: float, ctx: SceneContext) -> Image.Image:
        frame = self._phase_cache["think"].copy()
        if t < self.think_time:
            self._paste_timer(frame, ctx, max(0.0, self.think_time - t), self.think_time)
            return frame
        draw_pill_badge(ImageDraw.Draw(frame), ctx.width * 0.5, ctx.px(840), f"INK COLOR IS: {self.ink_name}!", ctx.fonts.get_font("Fredoka", ctx.px(44), 700), bg_color=ctx.palette.success, text_color=ctx.palette.success_text)
        return frame


class OutroScorecardScene(BaseScene):
    def __init__(self, duration: float = 5.0, completed_labels: Tuple[str, ...] = ("1. DICE MATH", "2. NUMBER GRID", "3. MEMORY FLASH", "4. SPOT 3 DIFFS")):
        super().__init__(duration)
        self.labels = list(completed_labels)

    def prepare(self, ctx: SceneContext) -> None:
        super().prepare(ctx)
        W, H = ctx.width, ctx.height
        base = self._base_bg.copy()
        card = ctx.assets.render_card(ctx.px(1420), ctx.px(740), radius=ctx.px(42), border_width=ctx.px(6), shadow_pad=ctx.px(26))
        base.paste(card, ((W - card.width) // 2, (H - card.height) // 2), card)
        logo = ctx.assets.render_brain_logo(ctx.px(130))
        base.paste(logo, ((W - logo.width) // 2, ctx.px(195)), logo)
        d = ImageDraw.Draw(base)
        draw_centered_text(d, (W * 0.5, ctx.px(385)), "HOW MANY DID YOU SOLVE?", ctx.fonts.get_font("Poppins", ctx.px(66), 800), fill=ctx.palette.text_primary)
        draw_wrapped_centered_text(d, W * 0.5, ctx.px(745), "COMMENT YOUR SCORE (1-4) BELOW & SUBSCRIBE FOR DAILY BRAIN WORKOUTS!", ctx.fonts.get_font("Atkinson Hyperlegible", ctx.px(36), 700), max_width=ctx.px(1160), fill=ctx.palette.text_secondary)
        self._phase_cache["base"] = base

    def schedule_audio(self, timeline: SoundTimeline, t_start: float) -> None:
        timeline.add_reveal_chime(t_start + 0.25)

    def render_frame(self, t: float, ctx: SceneContext) -> Image.Image:
        frame, W = self._phase_cache["base"].copy(), ctx.width
        d, pf = ImageDraw.Draw(frame), ctx.fonts.get_font("Fredoka", ctx.px(32), 700)
        xs, ys = [W * 0.34, W * 0.66, W * 0.34, W * 0.66], [ctx.px(505), ctx.px(505), ctx.px(605), ctx.px(605)]
        for i, lbl in enumerate(self.labels[:4]):
            if t >= i * 0.18:
                draw_pill_badge(d, xs[i], ys[i], f"✓  {lbl}", pf, bg_color=ctx.palette.success, text_color=ctx.palette.success_text, pad_x=ctx.px(34), pad_y=ctx.px(14))
        draw_confetti_burst(frame, t - 0.15, (W * 0.5, ctx.px(420)), ctx.palette, count=28, seed=105)
        return frame


# =============================================================================
# 7. VIDEO PROJECT TIMELINE & FFMPEG MP4 RENDERER
# =============================================================================

@dataclass
class VideoConfig:
    width: int = 1920
    height: int = 1080
    fps: int = 30
    palette_name: str = "WARM_CREAM"
    output_path: str = "brain_gym_demo_60s.mp4"
    font_cache_dir: str = "assets/fonts"
    crf: int = 18
    preset: str = "veryfast"
    with_music_bed: bool = True


@dataclass
class _SceneSlot:
    scene: BaseScene
    transition: str
    transition_dur: float
    t_start: float = 0.0
    t_end: float = 0.0


class VideoProject:
    def __init__(self, config: VideoConfig):
        self.cfg = config
        self.palette = get_palette(config.palette_name)
        self.fonts = FontManager(cache_dir=config.font_cache_dir)
        self.assets = AssetFactory(self.palette, self.fonts)
        self.slots: List[_SceneSlot] = []

    def add_scene(self, scene: BaseScene, transition: str = "slide_left", transition_dur: float = 0.55) -> "VideoProject":
        self.slots.append(_SceneSlot(scene=scene, transition=transition, transition_dur=transition_dur))
        return self

    def _compute_timeline(self) -> float:
        cur = 0.0
        for idx, slot in enumerate(self.slots):
            slot.t_start = max(0.0, cur - (slot.transition_dur if idx > 0 else 0.0))
            slot.t_end = slot.t_start + slot.scene.duration
            cur = slot.t_end
        return cur

    def _compose_at_time(self, t_global: float, ctx: SceneContext) -> Image.Image:
        for idx in range(1, len(self.slots)):
            prev_s, curr_s = self.slots[idx - 1], self.slots[idx]
            if curr_s.t_start <= t_global < prev_s.t_end and curr_s.transition_dur > 0:
                return apply_transition(
                    prev_s.scene.render_frame(t_global - prev_s.t_start, ctx),
                    curr_s.scene.render_frame(t_global - curr_s.t_start, ctx),
                    (t_global - curr_s.t_start) / curr_s.transition_dur,
                    kind=curr_s.transition, accent_color=ctx.palette.accent_primary,
                )
        for slot in self.slots:
            if slot.t_start <= t_global <= slot.t_end:
                return slot.scene.render_frame(t_global - slot.t_start, ctx)
        return self.slots[-1].scene.render_frame(self.slots[-1].scene.duration, ctx)

    def render(self, verbose: bool = True) -> str:
        if not self.slots:
            raise ValueError("Cannot render an empty VideoProject.")
        total_dur = self._compute_timeline()
        total_frames = int(round(total_dur * self.cfg.fps))
        ctx = SceneContext(self.cfg.width, self.cfg.height, self.cfg.fps, self.palette, self.fonts, self.assets)

        audio = SoundTimeline(duration_sec=total_dur)
        if self.cfg.with_music_bed:
            audio.add_warm_pad_bed(gain=0.09)
        for idx, slot in enumerate(self.slots):
            slot.scene.prepare(ctx)
            slot.scene.schedule_audio(audio, slot.t_start)
            if idx > 0 and slot.transition_dur > 0:
                audio.add_whoosh(slot.t_start, duration=min(0.55, slot.transition_dur + 0.1))

        out_dir = os.path.dirname(os.path.abspath(self.cfg.output_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            wav_path = tf.name

        try:
            audio.export_wav(wav_path)
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{self.cfg.width}x{self.cfg.height}", "-r", str(self.cfg.fps), "-i", "-",
                "-i", wav_path, "-c:v", "libx264", "-preset", self.cfg.preset, "-crf", str(self.cfg.crf),
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest",
                self.cfg.output_path,
            ]
            t0 = time.time()
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            assert proc.stdin is not None
            for f_idx in range(total_frames):
                t_global = f_idx / self.cfg.fps
                proc.stdin.write(self._compose_at_time(t_global, ctx).tobytes())
                if verbose and (f_idx % (self.cfg.fps * 15) == 0 or f_idx == total_frames - 1):
                    print(f"[Render] {(f_idx + 1) / total_frames * 100:5.1f}% ({f_idx + 1}/{total_frames} frames, t={t_global:4.1f}s)")
            proc.stdin.close()
            stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
            if proc.wait() != 0:
                raise RuntimeError(f"FFmpeg failed:\n{stderr}")
            if verbose:
                size_mb = os.path.getsize(self.cfg.output_path) / (1024 * 1024)
                print(f"[Done] {total_dur:.2f}s MP4 ({self.cfg.width}x{self.cfg.height} @ {self.cfg.fps}fps) in {time.time() - t0:.1f}s -> {self.cfg.output_path} ({size_mb:.2f} MB)")
            return self.cfg.output_path
        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)


# =============================================================================
# 8. MAIN: GENERATE 1-MINUTE EXAMPLE BRAIN-GYM VIDEO
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a 1-minute high-contrast Brain Gym showcase video.")
    parser.add_argument("--out", default="brain_gym_demo_60s.mp4")
    parser.add_argument("--palette", default="WARM_CREAM", help="WARM_CREAM | MIDNIGHT_GOLD | SAGE_DAYLIGHT | SUNNY_FAMILY")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--fast", action="store_true", help="Quick 720p @ 24fps preview render")
    parser.add_argument("--no-download-fonts", action="store_true")
    args = parser.parse_args()
    if args.fast:
        args.width, args.height, args.fps = 1280, 720, 24

    palette = get_palette(args.palette)
    print(f"=== Brain Gym Studio | Theme: {palette.name} ===")
    for k, ratio in audit_palette(palette).items():
        print(f"  WCAG AAA [{k:24s}]: {ratio:5.2f}:1")

    project = VideoProject(VideoConfig(width=args.width, height=args.height, fps=args.fps, palette_name=args.palette, output_path=args.out))
    if not args.no_download_fonts:
        print(f"Fetching {len(CURATED_GOOGLE_FONTS)} curated Google Fonts...")
        project.fonts.download_google_fonts()

    # ~60.75s total across 6 high-retention scenes
    project.add_scene(IntroHookScene(duration=5.0, title="60-SECOND BRAIN CHECK", subtitle="4 FUN VISUAL PUZZLES  •  SENIORS & ALL AGES", cta_pill="CAN YOU SOLVE ALL 4?"))
    project.add_scene(DiceMathPuzzleScene(duration=13.0, badge="PUZZLE 1 OF 4  •  DICE LOGIC", title="WHAT NUMBER IS ON THE MYSTERY DIE?", die_a=5, die_b=3, die_c=6, mystery_val=4, think_time=8.5), transition="slide_left", transition_dur=0.55)
    project.add_scene(OddOneOutGridScene(duration=12.5, badge="PUZZLE 2 OF 4  •  VISUAL FOCUS", title="SPOT THE ONE DIFFERENT NUMBER!", common_token="68", odd_token="69", cols=6, rows=4, odd_pos=(2, 4), think_time=8.5), transition="iris_circle", transition_dur=0.55)
    project.add_scene(MemoryFlashScene(duration=15.0, badge="PUZZLE 3 OF 4  •  WORKING MEMORY", items=("apple", "key", "umbrella", "crown", "house", "cup"), missing_index=2, memorize_dur=5.0, recall_dur=6.5), transition="card_wipe", transition_dur=0.55)
    project.add_scene(SpotDifferenceScene(duration=13.0, badge="PUZZLE 4 OF 4  •  SPOT THE DIFFERENCE", title="FIND ALL 3 DIFFERENCES!", think_time=9.0), transition="zoom_dissolve", transition_dur=0.55)
    project.add_scene(OutroScorecardScene(duration=5.0), transition="crossfade", transition_dur=0.55)

    project.render(verbose=True)


if __name__ == "__main__":
    main()
