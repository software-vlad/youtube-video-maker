"""
youtube_music_studio.py
=======================
Pro YouTube Educational OpenCV + Custom DSP Video Library
---------------------------------------------------------
A modular, self-contained animation, music-notation, DAW piano-roll, math-viz,
and physical-modeling DSP synthesis library designed for high-retention, warm,
premium-editorial music & math explainer videos ("Bob Ross builds a song").

Aesthetic Philosophy:
  * Warm creamy breathing paper canvas (no harsh dark/crypto neon themes).
  * Sleek lowercase geometric sans labels (Plus Jakarta Sans / DM Sans),
    warm editorial serif headings (Instrument Serif), crisp technical math
    telemetry (JetBrains Mono) — auto-fetched from Google Fonts & cached locally.
  * Smooth physics & cubic-bezier motion, harmonic math visualizations, real
    music notation (Grand Staff + Drum Staff + Beamed Gallops + Syllables),
    FL Studio-inspired rounded bricks view, 360-degree binaural spatial stage,
    and real RBJ Biquad EQ + Master Bus processing.

Quick Start:
  # Fast 720p24 preview render (~15-25s render time):
  python youtube_music_studio.py --song the_cavalry --preview --out preview.mp4

  # Full 1080p30 (or 1080p60) master render:
  python youtube_music_studio.py --song the_cavalry --fps 30 --out the_cavalry_1080p.mp4

  # Switch genre preset seamlessly (e.g., Hip-Hop Boom-Bap):
  python youtube_music_studio.py --song golden_boom_bap --out boom_bap.mp4
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import signal


# ==============================================================================
# 1. COLOR & EDITORIAL THEME SYSTEM (SERIES-READY)
# ==============================================================================

def hex_to_bgr(hex_str: str) -> Tuple[int, int, int]:
    h = hex_str.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def blend_bgr(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t = max(0.0, min(1.0, float(t)))
    return (
        int(round(c1[0] * (1.0 - t) + c2[0] * t)),
        int(round(c1[1] * (1.0 - t) + c2[1] * t)),
        int(round(c1[2] * (1.0 - t) + c2[2] * t)),
    )


@dataclass(frozen=True)
class Theme:
    name: str
    bg_cream: Tuple[int, int, int]
    bg_cream_warm: Tuple[int, int, int]
    surface_card: Tuple[int, int, int]
    surface_alt: Tuple[int, int, int]
    border_subtle: Tuple[int, int, int]
    border_strong: Tuple[int, int, int]
    ink_primary: Tuple[int, int, int]
    ink_secondary: Tuple[int, int, int]
    ink_muted: Tuple[int, int, int]
    staff_line: Tuple[int, int, int]
    grid_line: Tuple[int, int, int]
    grid_subline: Tuple[int, int, int]
    playhead: Tuple[int, int, int]
    paper_grain: float
    # Semantic instrument & stage colors (warm organic editorial palette)
    drums: Tuple[int, int, int]
    bass: Tuple[int, int, int]
    guitars: Tuple[int, int, int]
    vocal_flute: Tuple[int, int, int]
    spatial: Tuple[int, int, int]
    master: Tuple[int, int, int]


THEMES: Dict[str, Theme] = {
    "cream_studio": Theme(
        name="cream_studio",
        bg_cream=hex_to_bgr("#FAF6EE"),
        bg_cream_warm=hex_to_bgr("#F3ECE0"),
        surface_card=hex_to_bgr("#FFFDF9"),
        surface_alt=hex_to_bgr("#F5F0E6"),
        border_subtle=hex_to_bgr("#E4DDD0"),
        border_strong=hex_to_bgr("#CFC6B4"),
        ink_primary=hex_to_bgr("#1E1D1A"),
        ink_secondary=hex_to_bgr("#4C4840"),
        ink_muted=hex_to_bgr("#8A8377"),
        staff_line=hex_to_bgr("#6E685E"),
        grid_line=hex_to_bgr("#DFD7C8"),
        grid_subline=hex_to_bgr("#EEE8DC"),
        playhead=hex_to_bgr("#D95D39"),
        paper_grain=2.1,
        drums=hex_to_bgr("#D95D39"),        # Terracotta Sienna
        bass=hex_to_bgr("#2B59C3"),         # Cobalt Ultramarine
        guitars=hex_to_bgr("#2A7B5C"),      # Forest Viridian
        vocal_flute=hex_to_bgr("#C97B14"),  # Warm Ochre Gold
        spatial=hex_to_bgr("#6F4A9E"),      # Royal Plum
        master=hex_to_bgr("#262420"),       # Charcoal Ink
    ),
    "editorial_white": Theme(
        name="editorial_white",
        bg_cream=hex_to_bgr("#FBFAF7"),
        bg_cream_warm=hex_to_bgr("#F3F2EE"),
        surface_card=hex_to_bgr("#FFFFFF"),
        surface_alt=hex_to_bgr("#F5F4F0"),
        border_subtle=hex_to_bgr("#E5E3DC"),
        border_strong=hex_to_bgr("#CBC7BC"),
        ink_primary=hex_to_bgr("#171717"),
        ink_secondary=hex_to_bgr("#454545"),
        ink_muted=hex_to_bgr("#858580"),
        staff_line=hex_to_bgr("#666660"),
        grid_line=hex_to_bgr("#E2E0D8"),
        grid_subline=hex_to_bgr("#F0EEE8"),
        playhead=hex_to_bgr("#E04F33"),
        paper_grain=1.4,
        drums=hex_to_bgr("#E04F33"),
        bass=hex_to_bgr("#2457D6"),
        guitars=hex_to_bgr("#1C855C"),
        vocal_flute=hex_to_bgr("#D4880F"),
        spatial=hex_to_bgr("#7A45B5"),
        master=hex_to_bgr("#1F1F1F"),
    ),
    "sage_notebook": Theme(
        name="sage_notebook",
        bg_cream=hex_to_bgr("#F4F6F1"),
        bg_cream_warm=hex_to_bgr("#EBF0E5"),
        surface_card=hex_to_bgr("#FCFDFB"),
        surface_alt=hex_to_bgr("#EDF1E8"),
        border_subtle=hex_to_bgr("#D8E0CE"),
        border_strong=hex_to_bgr("#BAC6AE"),
        ink_primary=hex_to_bgr("#1A221A"),
        ink_secondary=hex_to_bgr("#455244"),
        ink_muted=hex_to_bgr("#7D8A7B"),
        staff_line=hex_to_bgr("#5D6B5B"),
        grid_line=hex_to_bgr("#D4DDD0"),
        grid_subline=hex_to_bgr("#E6ECE2"),
        playhead=hex_to_bgr("#C85A32"),
        paper_grain=2.0,
        drums=hex_to_bgr("#C85A32"),
        bass=hex_to_bgr("#2D619E"),
        guitars=hex_to_bgr("#2D7D4F"),
        vocal_flute=hex_to_bgr("#C27E19"),
        spatial=hex_to_bgr("#685199"),
        master=hex_to_bgr("#202920"),
    ),
    "blueprint_cream": Theme(
        name="blueprint_cream",
        bg_cream=hex_to_bgr("#F7F5EE"),
        bg_cream_warm=hex_to_bgr("#ECEAE0"),
        surface_card=hex_to_bgr("#FFFDF8"),
        surface_alt=hex_to_bgr("#F0EDE2"),
        border_subtle=hex_to_bgr("#DCD8CA"),
        border_strong=hex_to_bgr("#C0BAA8"),
        ink_primary=hex_to_bgr("#18202C"),
        ink_secondary=hex_to_bgr("#3E4A5C"),
        ink_muted=hex_to_bgr("#7B8594"),
        staff_line=hex_to_bgr("#5A6578"),
        grid_line=hex_to_bgr("#D7D4C7"),
        grid_subline=hex_to_bgr("#EBE8DD"),
        playhead=hex_to_bgr("#D45435"),
        paper_grain=1.8,
        drums=hex_to_bgr("#D45435"),
        bass=hex_to_bgr("#2052B5"),
        guitars=hex_to_bgr("#227A66"),
        vocal_flute=hex_to_bgr("#C97C16"),
        spatial=hex_to_bgr("#6A479C"),
        master=hex_to_bgr("#1D2533"),
    ),
}


# ==============================================================================
# 2. GOOGLE FONTS AUTO-LOADER & TYPOGRAPHY SYSTEM
# ==============================================================================

class GoogleFontManager:
    """
    Downloads and caches real Google Fonts (.ttf) locally using Mozilla/4.0 UA
    so Google Fonts serves direct TrueType binaries. Falls back seamlessly to OS
    fonts if offline or restricted.
    """
    FONT_SPECS = {
        "sans": ("Plus Jakarta Sans", "wght@400"),
        "sans_med": ("Plus Jakarta Sans", "wght@600"),
        "sans_bold": ("Plus Jakarta Sans", "wght@700"),
        "ui_lower": ("DM Sans", "wght@500"),
        "ui_lower_bold": ("DM Sans", "wght@700"),
        "serif": ("Instrument Serif", "wght@400"),
        "serif_italic": ("Instrument Serif", "ital,wght@1,400"),
        "mono": ("JetBrains Mono", "wght@400"),
        "mono_bold": ("JetBrains Mono", "wght@600"),
    }

    SYSTEM_FALLBACKS = {
        "sans": ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/freefont/FreeSans.ttf"],
        "sans_med": ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf"],
        "sans_bold": ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf"],
        "ui_lower": ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/freefont/FreeSans.ttf"],
        "ui_lower_bold": ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf"],
        "serif": ["/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", "/usr/share/fonts/truetype/freefont/FreeSerif.ttf"],
        "serif_italic": ["/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"],
        "mono": ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/usr/share/fonts/truetype/freefont/FreeMono.ttf"],
        "mono_bold": ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", "/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf"],
    }

    def __init__(self, cache_dir: str = "_font_cache", allow_network: bool = True):
        self.cache_dir = cache_dir
        self.allow_network = allow_network
        os.makedirs(self.cache_dir, exist_ok=True)
        self._font_paths: Dict[str, str] = {}
        self._pil_cache: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}
        self._resolve_all()

    def _fetch_google_ttf(self, family: str, axis: str, out_path: str) -> bool:
        if os.path.exists(out_path) and os.path.getsize(out_path) > 4096:
            return True
        if not self.allow_network:
            return False
        fam_q = family.replace(" ", "+")
        css_url = f"https://fonts.googleapis.com/css2?family={fam_q}:{axis}"
        try:
            req = urllib.request.Request(css_url, headers={"User-Agent": "Mozilla/4.0"})
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                css_text = resp.read().decode("utf-8", errors="ignore")
            m = re.search(r"url\((https://[^)]+\.(?:ttf|otf))\)", css_text)
            if not m:
                m = re.search(r"url\((https://[^)]+)\)", css_text)
            if not m:
                return False
            ttf_url = m.group(1)
            req2 = urllib.request.Request(ttf_url, headers={"User-Agent": "Mozilla/4.0"})
            with urllib.request.urlopen(req2, timeout=6.0) as resp2:
                data = resp2.read()
            if len(data) > 4096:
                with open(out_path, "wb") as f:
                    f.write(data)
                return True
        except Exception:
            return False
        return False

    def _resolve_all(self) -> None:
        for role, (family, axis) in self.FONT_SPECS.items():
            safe_name = f"{family.replace(' ', '_')}_{re.sub(r'[^a-zA-Z0-9]', '', axis)}.ttf"
            local_path = os.path.join(self.cache_dir, safe_name)
            if self._fetch_google_ttf(family, axis, local_path):
                self._font_paths[role] = local_path
                continue
            found = None
            extra_os = []
            if sys.platform == "darwin":
                extra_os = ["/System/Library/Fonts/Helvetica.ttc", "/Library/Fonts/Arial.ttf"]
            elif sys.platform.startswith("win"):
                extra_os = ["C:\\Windows\\Fonts\\segoeui.ttf", "C:\\Windows\\Fonts\\arial.ttf"]
            for candidate in self.SYSTEM_FALLBACKS.get(role, []) + extra_os:
                if os.path.exists(candidate):
                    found = candidate
                    break
            self._font_paths[role] = found or ""

    def get(self, role: str, size: int) -> ImageFont.FreeTypeFont:
        size = max(8, int(round(size)))
        key = (role, size)
        if key not in self._pil_cache:
            path = self._font_paths.get(role, "")
            if path and os.path.exists(path):
                self._pil_cache[key] = ImageFont.truetype(path, size=size)
            else:
                self._pil_cache[key] = ImageFont.load_default()
        return self._pil_cache[key]


# ==============================================================================
# 3. MOTION, EASING & FAST CANVAS RENDERING PRIMITIVES
# ==============================================================================

class Motion:
    @staticmethod
    def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
        return max(lo, min(hi, float(x)))

    @staticmethod
    def lerp(a: float, b: float, t: float) -> float:
        return a + (b - a) * Motion.clamp(t)

    @staticmethod
    def smoothstep(t: float) -> float:
        t = Motion.clamp(t)
        return t * t * (3.0 - 2.0 * t)

    @staticmethod
    def ease_in_out_cubic(t: float) -> float:
        t = Motion.clamp(t)
        return 4 * t * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 3) / 2

    @staticmethod
    def ease_out_expo(t: float) -> float:
        t = Motion.clamp(t)
        return 1.0 if t >= 1.0 else 1.0 - (2.0 ** (-10.0 * t))

    @staticmethod
    def ease_out_back(t: float, s: float = 1.55) -> float:
        t = Motion.clamp(t) - 1.0
        return 1.0 + t * t * ((s + 1.0) * t + s)

    @staticmethod
    def spring_pop(t: float, freq: float = 10.0, decay: float = 7.0) -> float:
        if t <= 0.0:
            return 0.0
        if t >= 1.5:
            return 1.0
        return 1.0 - math.exp(-decay * t) * math.cos(freq * t)


class CanvasRenderer:
    """
    High-speed 1920x1080 (or scaled) OpenCV + PIL hybrid renderer with:
      * Pre-baked organic creamy paper background with gentle breathing motion
      * LRU-cached PIL text blitting for crisp Google Font typography
      * Anti-aliased rounded cards, subtle shadows, vector curves, pills & screenshot cards
    """

    def __init__(self, width: int, height: int, theme: Theme, fonts: GoogleFontManager):
        self.w = int(width)
        self.h = int(height)
        self.s = self.w / 1920.0
        self.theme = theme
        self.fonts = fonts
        self._text_cache: Dict[Tuple, Tuple[np.ndarray, np.ndarray, int, int]] = {}
        self._img_cache: Dict[str, np.ndarray] = {}
        self._bg_base, self._bg_warm_delta = self._build_paper_canvas()

    def sx(self, px: float) -> int:
        return int(round(px * self.s))

    def sf(self, px: float) -> float:
        return float(px * self.s)

    def _build_paper_canvas(self) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(1337)
        low_noise = rng.normal(0.0, self.theme.paper_grain, (max(2, self.h // 2), max(2, self.w // 2), 1)).astype(np.float32)
        noise = cv2.resize(low_noise, (self.w, self.h), interpolation=cv2.INTER_LINEAR)

        yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        nx = (xx - self.w * 0.5) / (self.w * 0.5)
        ny = (yy - self.h * 0.5) / (self.h * 0.5)
        radial = np.clip(nx * nx + ny * ny, 0.0, 2.0)

        c_center = np.array(self.theme.bg_cream, dtype=np.float32)
        c_edge = np.array(self.theme.bg_cream_warm, dtype=np.float32)
        mix = np.clip(radial * 0.48, 0.0, 1.0)[:, :, None]
        base = c_center[None, None, :] * (1.0 - mix) + c_edge[None, None, :] * mix
        base += noise[:, :, None]
        base_u8 = np.clip(base, 0, 255).astype(np.uint8)

        gx = (xx - self.w * 0.35) / (self.w * 0.45)
        gy = (yy - self.h * 0.30) / (self.h * 0.45)
        breath = np.exp(-(gx * gx + gy * gy) * 1.15)[:, :, None] * 6.0
        return base_u8, breath.astype(np.float32)

    def new_frame(self, t_sec: float) -> np.ndarray:
        """Creates a fresh creamy paper frame with subtle breathing studio light."""
        pulse = 0.5 + 0.5 * math.sin(t_sec * 0.85)
        frame = self._bg_base.copy()
        if pulse > 0.01:
            delta = (self._bg_warm_delta * (pulse - 0.5)).astype(np.int16)
            frame = np.clip(frame.astype(np.int16) + delta, 0, 255).astype(np.uint8)
        spacing = max(36, self.sx(64))
        dot_col = blend_bgr(self.theme.bg_cream, self.theme.border_subtle, 0.45 + 0.12 * pulse)
        offset_y = int(round(math.sin(t_sec * 0.4) * self.sx(4)))
        for y in range(self.sx(110) + offset_y, self.h - self.sx(60), spacing):
            for x in range(self.sx(56), self.w - self.sx(40), spacing):
                frame[y, x] = dot_col
        return frame

    def draw_text(
        self,
        canvas: np.ndarray,
        text: str,
        x: float,
        y: float,
        role: str = "sans",
        size: int = 24,
        color: Optional[Tuple[int, int, int]] = None,
        anchor: str = "tl",
        lowercase: bool = False,
        alpha_mul: float = 1.0,
    ) -> Tuple[int, int]:
        if not text:
            return (0, 0)
        if lowercase:
            text = text.lower()
        color = color if color is not None else self.theme.ink_primary
        scaled_size = max(9, int(round(size * self.s)))
        key = (text, role, scaled_size, color)

        if key not in self._text_cache:
            if len(self._text_cache) > 5000:
                self._text_cache.clear()
            font_obj = self.fonts.get(role, scaled_size)
            bbox = font_obj.getbbox(text)
            pad = 4
            tw = max(bbox[2] - bbox[0] + pad * 2, 2)
            th = max(bbox[3] - bbox[1] + pad * 2, 2)
            img = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            rgb = (int(color[2]), int(color[1]), int(color[0]), 255)
            d.text((pad - bbox[0], pad - bbox[1]), text, font=font_obj, fill=rgb)
            arr = np.array(img)
            bgr = arr[:, :, [2, 1, 0]].astype(np.float32)
            alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
            self._text_cache[key] = (bgr, alpha, tw, th)

        bgr, alpha, tw, th = self._text_cache[key]
        ix, iy = int(round(x)), int(round(y))
        if anchor == "center":
            x0, y0 = ix - tw // 2, iy - th // 2
        elif anchor == "tr":
            x0, y0 = ix - tw, iy
        elif anchor == "tc":
            x0, y0 = ix - tw // 2, iy
        elif anchor == "ml":
            x0, y0 = ix, iy - th // 2
        elif anchor == "mr":
            x0, y0 = ix - tw, iy - th // 2
        elif anchor == "bl":
            x0, y0 = ix, iy - th
        else:
            x0, y0 = ix, iy

        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(self.w, x0 + tw), min(self.h, y0 + th)
        if cx1 <= cx0 or cy1 <= cy0:
            return (tw, th)
        sx0, sy0 = cx0 - x0, cy0 - y0
        sx1, sy1 = sx0 + (cx1 - cx0), sy0 + (cy1 - cy0)
        a = alpha[sy0:sy1, sx0:sx1] * Motion.clamp(alpha_mul)
        roi = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
        blended = bgr[sy0:sy1, sx0:sx1] * a + roi * (1.0 - a)
        canvas[cy0:cy1, cx0:cx1] = np.clip(blended, 0, 255).astype(np.uint8)
        return (tw, th)

    def measure_text(self, text: str, role: str = "sans", size: int = 24, lowercase: bool = False) -> Tuple[int, int]:
        if lowercase:
            text = text.lower()
        scaled_size = max(9, int(round(size * self.s)))
        font_obj = self.fonts.get(role, scaled_size)
        bbox = font_obj.getbbox(text)
        return (max(bbox[2] - bbox[0] + 8, 2), max(bbox[3] - bbox[1] + 8, 2))

    def draw_wrapped_text(
        self,
        canvas: np.ndarray,
        text: str,
        x: float,
        y: float,
        max_width: int,
        line_height: int,
        role: str = "sans",
        size: int = 22,
        color: Optional[Tuple[int, int, int]] = None,
        lowercase: bool = False,
        alpha_mul: float = 1.0,
    ) -> int:
        if lowercase:
            text = text.lower()
        words = text.split()
        lines, cur = [], []
        for w in words:
            trial = " ".join(cur + [w])
            tw, _ = self.measure_text(trial, role=role, size=size, lowercase=False)
            if tw > max_width and cur:
                lines.append(" ".join(cur))
                cur = [w]
            else:
                cur.append(w)
        if cur:
            lines.append(" ".join(cur))
        cy = int(round(y))
        for ln in lines:
            self.draw_text(canvas, ln, x, cy, role=role, size=size, color=color, anchor="tl", lowercase=False, alpha_mul=alpha_mul)
            cy += line_height
        return cy

    def draw_round_rect(
        self,
        canvas: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        radius: int,
        fill_color: Optional[Tuple[int, int, int]] = None,
        border_color: Optional[Tuple[int, int, int]] = None,
        border_w: int = 1,
        alpha: float = 1.0,
    ) -> None:
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        if x2 <= x1 or y2 <= y1:
            return
        r = max(0, min(int(radius), (x2 - x1) // 2, (y2 - y1) // 2))

        def _make_mask_and_fill(target: np.ndarray, col: Tuple[int, int, int], thickness: int = -1):
            if r == 0:
                cv2.rectangle(target, (x1, y1), (x2, y2), col, thickness, cv2.LINE_AA)
                return
            if thickness < 0:
                cv2.rectangle(target, (x1 + r, y1), (x2 - r, y2), col, -1)
                cv2.rectangle(target, (x1, y1 + r), (x2, y2 - r), col, -1)
                cv2.circle(target, (x1 + r, y1 + r), r, col, -1, cv2.LINE_AA)
                cv2.circle(target, (x2 - r, y1 + r), r, col, -1, cv2.LINE_AA)
                cv2.circle(target, (x1 + r, y2 - r), r, col, -1, cv2.LINE_AA)
                cv2.circle(target, (x2 - r, y2 - r), r, col, -1, cv2.LINE_AA)
            else:
                cv2.line(target, (x1 + r, y1), (x2 - r, y1), col, thickness, cv2.LINE_AA)
                cv2.line(target, (x1 + r, y2), (x2 - r, y2), col, thickness, cv2.LINE_AA)
                cv2.line(target, (x1, y1 + r), (x1, y2 - r), col, thickness, cv2.LINE_AA)
                cv2.line(target, (x2, y1 + r), (x2, y2 - r), col, thickness, cv2.LINE_AA)
                cv2.ellipse(target, (x1 + r, y1 + r), (r, r), 180, 0, 90, col, thickness, cv2.LINE_AA)
                cv2.ellipse(target, (x2 - r, y1 + r), (r, r), 270, 0, 90, col, thickness, cv2.LINE_AA)
                cv2.ellipse(target, (x2 - r, y2 - r), (r, r), 0, 0, 90, col, thickness, cv2.LINE_AA)
                cv2.ellipse(target, (x1 + r, y2 - r), (r, r), 90, 0, 90, col, thickness, cv2.LINE_AA)

        if alpha >= 0.999:
            if fill_color is not None:
                _make_mask_and_fill(canvas, fill_color, -1)
            if border_color is not None and border_w > 0:
                _make_mask_and_fill(canvas, border_color, border_w)
        else:
            cx0, cy0 = max(0, x1 - 4), max(0, y1 - 4)
            cx1, cy1 = min(self.w, x2 + 4), min(self.h, y2 + 4)
            if cx1 <= cx0 or cy1 <= cy0:
                return
            roi = canvas[cy0:cy1, cx0:cx1].copy()
            lx1, ly1, lx2, ly2 = x1 - cx0, y1 - cy0, x2 - cx0, y2 - cy0
            tmp = roi.copy()
            if fill_color is not None:
                if r == 0:
                    cv2.rectangle(tmp, (lx1, ly1), (lx2, ly2), fill_color, -1)
                else:
                    cv2.rectangle(tmp, (lx1 + r, ly1), (lx2 - r, ly2), fill_color, -1)
                    cv2.rectangle(tmp, (lx1, ly1 + r), (lx2, ly2 - r), fill_color, -1)
                    for cx, cy in [(lx1 + r, ly1 + r), (lx2 - r, ly1 + r), (lx1 + r, ly2 - r), (lx2 - r, ly2 - r)]:
                        cv2.circle(tmp, (cx, cy), r, fill_color, -1, cv2.LINE_AA)
            cv2.addWeighted(tmp, alpha, roi, 1.0 - alpha, 0, dst=canvas[cy0:cy1, cx0:cx1])
            if border_color is not None and border_w > 0:
                _make_mask_and_fill(canvas, border_color, border_w)

    def draw_card(
        self,
        canvas: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        radius: Optional[int] = None,
        fill_color: Optional[Tuple[int, int, int]] = None,
        border_color: Optional[Tuple[int, int, int]] = None,
        shadow: bool = True,
    ) -> None:
        r = radius if radius is not None else self.sx(18)
        fill_color = fill_color or self.theme.surface_card
        border_color = border_color or self.theme.border_subtle
        if shadow:
            sh_col = blend_bgr(self.theme.bg_cream, (160, 150, 135), 0.35)
            self.draw_round_rect(canvas, x1 + self.sx(3), y1 + self.sx(6), x2 + self.sx(3), y2 + self.sx(6), r, fill_color=sh_col, alpha=0.28)
        self.draw_round_rect(canvas, x1, y1, x2, y2, r, fill_color=fill_color, border_color=border_color, border_w=max(1, self.sx(1.2)))

    def draw_pill(
        self,
        canvas: np.ndarray,
        text: str,
        x: int,
        y: int,
        accent_color: Tuple[int, int, int],
        role: str = "ui_lower_bold",
        size: int = 18,
        filled: bool = False,
        anchor: str = "tl",
        lowercase: bool = True,
    ) -> Tuple[int, int]:
        if lowercase:
            text = text.lower()
        tw, th = self.measure_text(text, role=role, size=size, lowercase=False)
        px_pad = self.sx(14)
        py_pad = self.sx(7)
        pw = tw + px_pad * 2
        ph = th + py_pad * 2
        if anchor == "center":
            x0, y0 = x - pw // 2, y - ph // 2
        elif anchor == "tr":
            x0, y0 = x - pw, y
        elif anchor == "mr":
            x0, y0 = x - pw, y - ph // 2
        elif anchor == "ml":
            x0, y0 = x, y - ph // 2
        else:
            x0, y0 = x, y

        bg = accent_color if filled else blend_bgr(self.theme.surface_card, accent_color, 0.14)
        bd = accent_color if filled else blend_bgr(self.theme.border_subtle, accent_color, 0.35)
        txt_c = (255, 255, 255) if filled else accent_color
        self.draw_round_rect(canvas, x0, y0, x0 + pw, y0 + ph, ph // 2, fill_color=bg, border_color=bd, border_w=max(1, self.sx(1)))
        self.draw_text(canvas, text, x0 + pw // 2, y0 + ph // 2, role=role, size=size, color=txt_c, anchor="center", lowercase=False)
        return (pw, ph)

    def draw_dashed_line(
        self,
        canvas: np.ndarray,
        p1: Tuple[int, int],
        p2: Tuple[int, int],
        color: Tuple[int, int, int],
        thickness: int = 1,
        dash: int = 8,
        gap: int = 6,
    ) -> None:
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        dist = math.hypot(dx, dy)
        if dist < 1:
            return
        step = max(2, dash + gap)
        n = int(dist // step) + 1
        ux, uy = dx / dist, dy / dist
        for i in range(n):
            s0 = i * step
            s1 = min(dist, s0 + dash)
            if s1 <= s0:
                break
            a = (int(round(p1[0] + ux * s0)), int(round(p1[1] + uy * s0)))
            b = (int(round(p1[0] + ux * s1)), int(round(p1[1] + uy * s1)))
            cv2.line(canvas, a, b, color, thickness, cv2.LINE_AA)

    def draw_reference_image(
        self,
        canvas: np.ndarray,
        img_or_path,
        rect: Tuple[int, int, int, int],
        caption: str = "",
        zoom: float = 1.0,
        radius: Optional[int] = None,
    ) -> None:
        """Composites a screenshot or reference image into an editorial card with drop shadow & caption."""
        x1, y1, x2, y2 = rect
        r = radius if radius is not None else self.sx(16)
        self.draw_card(canvas, x1, y1, x2, y2, radius=r, shadow=True)
        if isinstance(img_or_path, str):
            if img_or_path not in self._img_cache:
                loaded = cv2.imread(img_or_path, cv2.IMREAD_COLOR)
                if loaded is not None:
                    self._img_cache[img_or_path] = loaded
            img = self._img_cache.get(img_or_path)
        else:
            img = img_or_path
        if img is None or img.size == 0:
            return
        pad = self.sx(12)
        cap_h = self.sx(32) if caption else 0
        ix1, iy1, ix2, iy2 = x1 + pad, y1 + pad, x2 - pad, y2 - pad - cap_h
        tw, th = max(8, ix2 - ix1), max(8, iy2 - iy1)
        ih, iw = img.shape[:2]
        scale = max(tw / iw, th / ih) * max(1.0, float(zoom))
        nw, nh = max(tw, int(round(iw * scale))), max(th, int(round(ih * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(img, (nw, nh), interpolation=interp)
        cx0 = max(0, (nw - tw) // 2)
        cy0 = max(0, (nh - th) // 2)
        crop = resized[cy0:cy0 + th, cx0:cx0 + tw]
        canvas[iy1:iy1 + crop.shape[0], ix1:ix1 + crop.shape[1]] = crop
        cv2.rectangle(canvas, (ix1, iy1), (ix1 + crop.shape[1], iy1 + crop.shape[0]), self.theme.border_subtle, 1)
        if caption:
            self.draw_text(canvas, caption, (x1 + x2) // 2, y2 - self.sx(18), role="mono", size=13, color=self.theme.ink_muted, anchor="center", lowercase=True)


# ==============================================================================
# 4. MUSIC THEORY, NOTATION DATA STRUCTURES & MULTI-GENRE SONG PRESETS
# ==============================================================================

NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

NOTE_TO_STEP_IN_OCT = {
    0: (0, ""), 1: (0, "#"), 2: (1, ""), 3: (2, "b"), 4: (2, ""), 5: (3, ""),
    6: (3, "#"), 7: (4, ""), 8: (4, "#"), 9: (5, ""), 10: (6, "b"), 11: (6, ""),
}


def midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def midi_to_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{(midi // 12) - 1}"


def midi_to_diatonic(midi: int, key_fifths: int = 1) -> Tuple[int, str]:
    """Maps MIDI note to (diatonic_staff_step, accidental_symbol) respecting key signature."""
    octv = (midi // 12) - 1
    pc = midi % 12
    sharp_order = [5, 0, 7, 2, 9, 4, 11]  # F, C, G, D, A, E, B
    flat_order = [11, 4, 9, 2, 7, 0, 5]   # B, E, A, D, G, C, F
    step_in_oct, acc = NOTE_TO_STEP_IN_OCT[pc]

    if key_fifths > 0:
        sharped_pcs = {(p + 1) % 12 for p in sharp_order[:key_fifths]}
        base_naturals = set(sharp_order[:key_fifths])
        if pc in sharped_pcs:
            prev_pc = (pc - 1) % 12
            step_in_oct = NOTE_TO_STEP_IN_OCT[prev_pc][0]
            acc = ""
        elif pc in base_naturals:
            acc = "n"
    elif key_fifths < 0:
        flatted_pcs = {(p - 1) % 12 for p in flat_order[:-key_fifths]}
        base_naturals = set(flat_order[:-key_fifths])
        if pc in flatted_pcs:
            next_pc = (pc + 1) % 12
            step_in_oct = NOTE_TO_STEP_IN_OCT[next_pc][0]
            acc = ""
        elif pc in base_naturals:
            acc = "n"
    return octv * 7 + step_in_oct, acc


@dataclass
class EQBand:
    kind: str       # "highpass", "lowpass", "peaking", "lowshelf", "highshelf"
    freq: float
    q: float = 0.707
    gain_db: float = 0.0
    label: str = ""

    def __post_init__(self) -> None:
        if not self.label:
            f_txt = f"{self.freq/1000:.1f}khz" if self.freq >= 1000 else f"{int(round(self.freq))}hz"
            if self.kind == "highpass":
                self.label = f"hpf {f_txt}"
            elif self.kind == "lowpass":
                self.label = f"lpf {f_txt}"
            else:
                self.label = f"{self.gain_db:+.1f}db {f_txt}"


@dataclass
class NoteEvent:
    track: str
    start_beat: float
    duration_beats: float
    midi: int
    velocity: float = 0.85
    syllable: str = ""
    articulation: str = "normal"  # "normal", "palm_mute", "kick", "snare", "hat", "open_hat", "crash", "tom"
    pan_override: Optional[float] = None


@dataclass
class TrackConfig:
    id: str
    label: str
    role_tag: str
    color_key: str
    staff_kind: str   # "treble", "bass", "drums"
    az_deg: float     # Target 360 azimuth (-180..180)
    distance: float   # Spatial depth (1.0 = close, 2.5 = room)
    width_deg: float  # Stereo spread or dual-voice offset
    eq_bands: List[EQBand]
    bob_headline: str
    bob_thought: str
    math_concept: str
    math_mode: str    # "gallop_clock", "harmonic_waves", "vibrating_string", "formant_vowels"


@dataclass
class SongSpec:
    id: str
    title: str
    subtitle: str
    genre: str
    key_name: str
    key_fifths: int
    bpm: float
    bars: int
    beats_per_bar: int
    tracks: Dict[str, TrackConfig]
    events: List[NoteEvent]

    @property
    def beat_sec(self) -> float:
        return 60.0 / self.bpm

    @property
    def bar_sec(self) -> float:
        return self.beat_sec * self.beats_per_bar

    @property
    def total_beats(self) -> float:
        return float(self.bars * self.beats_per_bar)

    def track_events(self, track_ids: Sequence[str], bar_start: int = 0, bar_end: Optional[int] = None) -> List[NoteEvent]:
        b0 = bar_start * self.beats_per_bar
        b1 = (bar_end if bar_end is not None else self.bars) * self.beats_per_bar
        tset = set(track_ids)
        return [e for e in self.events if e.track in tset and b0 - 1e-6 <= e.start_beat < b1 - 1e-6]


def build_the_cavalry_song() -> SongSpec:
    """
    Original Trooper-inspired Heavy Metal / Cavalry Anthem in E Minor (158 BPM, 16 Bars).
    Captures the unmistakable galloping 1/8 + 1/16 + 1/16 rhythmic drive, E-D-C-D
    harmonic tension, twin harmonized diatonic 3rd guitars, and expressive syllable-
    articulated formant vocal-flute melody — legally distinct and original!
    """
    tracks = {
        "drums": TrackConfig(
            id="drums",
            label="drums · gallop pocket",
            role_tag="step 01 · the heartbeat",
            color_key="drums",
            staff_kind="drums",
            az_deg=0.0,
            distance=1.15,
            width_deg=44.0,
            eq_bands=[
                EQBand("highpass", 34.0, 0.707, 0.0, "hpf 34hz"),
                EQBand("peaking", 62.0, 1.4, 3.0, "+3db 62hz punch"),
                EQBand("peaking", 320.0, 1.6, -3.5, "-3.5db 320hz box"),
                EQBand("highshelf", 7500.0, 0.7, 2.8, "+2.8db air"),
            ],
            bob_headline="painting the cavalry gallop",
            bob_thought=(
                "before melody, every charge needs hooves on stone. instead of straight "
                "rock eighths, we group each beat as one eighth + two sixteenths (1/2 + 1/4 + 1/4). "
                "pair that kick gallop with a crisp snare crack on beats 2 & 4 and suddenly the room moves."
            ),
            math_concept="gallop subdivision: 1/2 + 1/4 + 1/4 = 1 beat · kick pitch f(t) = 48 + 108e^(-t/0.025)",
            math_mode="gallop_clock",
        ),
        "bass": TrackConfig(
            id="bass",
            label="bass · iron anchor",
            role_tag="step 02 · the foundation",
            color_key="bass",
            staff_kind="bass",
            az_deg=-6.0,
            distance=1.05,
            width_deg=6.0,
            eq_bands=[
                EQBand("highpass", 38.0, 0.707, 0.0, "hpf 38hz"),
                EQBand("peaking", 95.0, 1.2, 2.5, "+2.5db 95hz weight"),
                EQBand("peaking", 260.0, 1.8, -3.2, "-3.2db mud carve"),
                EQBand("peaking", 1150.0, 1.4, 3.2, "+3.2db pick clank"),
            ],
            bob_headline="locking bass to the hooves",
            bob_thought=(
                "a happy little bassline never fights the kick drum — it rides right on its back. "
                "we mirror the exact 1/8 + 1/16 + 1/16 gallop across E2 -> D2 -> C2 -> D2, adding "
                "a subtle pick transient around 1.1 kHz so you feel every string pluck even on laptop speakers."
            ),
            math_concept="harmonic wave locking: octave (2:1) & fifth (3:2) standing phase coherence",
            math_mode="harmonic_waves",
        ),
        "guitars": TrackConfig(
            id="guitars",
            label="twin guitars · harmonized 3rds",
            role_tag="step 03 · the battle cry",
            color_key="guitars",
            staff_kind="treble",
            az_deg=-52.0,
            distance=1.35,
            width_deg=104.0,
            eq_bands=[
                EQBand("highpass", 105.0, 0.8, 0.0, "hpf 105hz clear bass"),
                EQBand("peaking", 310.0, 1.5, -4.0, "-4db 310hz scoop"),
                EQBand("peaking", 2200.0, 1.2, 3.5, "+3.5db 2.2khz bite"),
                EQBand("lowpass", 6200.0, 0.8, 0.0, "lpf 6.2khz fizz cut"),
            ],
            bob_headline="twin guitars in natural thirds",
            bob_thought=(
                "here's the magic brush stroke: instead of one heavy chord block, we synthesize two "
                "Karplus-Strong plucked strings panned wide left & right, playing in diatonic minor thirds. "
                "we palm-mute the chugs, then open the strings wide on the turnaround."
            ),
            math_concept="karplus-strong delay string y[n] = d·(b0·y[n-N] + b1·y[n-N-1]) + diatonic 3rds (6:5)",
            math_mode="vibrating_string",
        ),
        "vocal_flute": TrackConfig(
            id="vocal_flute",
            label="vocal flute · human syllables",
            role_tag="step 04 · the storyteller",
            color_key="vocal_flute",
            staff_kind="treble",
            az_deg=10.0,
            distance=1.0,
            width_deg=14.0,
            eq_bands=[
                EQBand("highpass", 160.0, 0.75, 0.0, "hpf 160hz"),
                EQBand("peaking", 420.0, 1.5, -2.2, "-2.2db warmth trim"),
                EQBand("peaking", 2900.0, 1.1, 3.8, "+3.8db presence"),
                EQBand("highshelf", 8500.0, 0.7, 2.5, "+2.5db breath air"),
            ],
            bob_headline="teaching a synth flute to sing syllables",
            bob_thought=(
                "plain sine leads sound robotic because humans never jump cleanly between pitches. "
                "we add a 32 ms pitch scoop, delayed 5.4 hz vibrato, airy breath puff, and parallel "
                "vowel formant filters (F1, F2, F3) so every note sings real syllables like 'ta', 'eh', 'oh', 'ah'!"
            ),
            math_concept="vowel formants: F1(290-730hz) · F2(870-2290hz) + 32ms portamento + 5.4hz vibrato",
            math_mode="formant_vowels",
        ),
    }

    events: List[NoteEvent] = []
    bars = 16
    bar_roots = [
        40, 40, 38, 36,
        40, 40, 36, 35,
        43, 43, 38, 40,
        36, 36, 38, 40,
    ]

    for bar in range(bars):
        b0 = bar * 4.0
        if bar in (0, 4, 8, 12, 15):
            events.append(NoteEvent("drums", b0, 1.5, 49, 0.88, articulation="crash"))
        for beat in range(4):
            bt = b0 + beat
            if not (bar in (3, 7, 11, 15) and beat == 3):
                events.append(NoteEvent("drums", bt + 0.0, 0.25, 36, 0.92, articulation="kick"))
                events.append(NoteEvent("drums", bt + 0.5, 0.20, 36, 0.78, articulation="kick"))
                events.append(NoteEvent("drums", bt + 0.75, 0.20, 36, 0.84, articulation="kick"))
            if beat in (1, 3) and not (bar in (7, 15) and beat == 3):
                events.append(NoteEvent("drums", bt, 0.35, 38, 0.94, articulation="snare"))
            hat_art = "open_hat" if (bar >= 8 and beat % 2 == 0) else "hat"
            events.append(NoteEvent("drums", bt + 0.0, 0.25, 42, 0.72, articulation=hat_art))
            events.append(NoteEvent("drums", bt + 0.5, 0.20, 42, 0.58, articulation="hat"))
            events.append(NoteEvent("drums", bt + 0.75, 0.20, 42, 0.65, articulation="hat"))

        if bar in (3, 7, 11, 15):
            ft = b0 + 3.0
            events.append(NoteEvent("drums", ft + 0.0, 0.22, 38, 0.90, articulation="snare"))
            events.append(NoteEvent("drums", ft + 0.25, 0.22, 47, 0.86, articulation="tom"))
            events.append(NoteEvent("drums", ft + 0.50, 0.22, 45, 0.88, articulation="tom"))
            events.append(NoteEvent("drums", ft + 0.75, 0.22, 43, 0.92, articulation="tom"))

    for bar in range(bars):
        b0 = bar * 4.0
        root = bar_roots[bar]
        for beat in range(4):
            bt = b0 + beat
            note_r = root
            if bar == 3 and beat >= 2:
                note_r = 38
            elif bar == 7 and beat >= 2:
                note_r = 38
            elif bar == 11 and beat >= 2:
                note_r = 38
            if bar in (7, 15) and beat == 3:
                for idx, n_pick in enumerate([38, 40, 42, 43]):
                    events.append(NoteEvent("bass", bt + idx * 0.25, 0.23, n_pick, 0.88))
            else:
                events.append(NoteEvent("bass", bt + 0.0, 0.44, note_r, 0.92))
                events.append(NoteEvent("bass", bt + 0.5, 0.22, note_r, 0.78))
                last_n = note_r + 12 if (beat == 3 and bar % 2 == 1) else note_r
                events.append(NoteEvent("bass", bt + 0.75, 0.22, last_n, 0.85))

    e_minor_third_up = {
        64: 67, 66: 69, 67: 71, 69: 72, 71: 74, 72: 76, 74: 78, 76: 79,
        52: 55, 54: 57, 55: 59, 57: 60, 59: 62, 60: 64, 62: 66,
    }

    def add_twin_guitar(start_b: float, dur_b: float, lead_midi: int, vel: float = 0.85, palm: bool = False):
        harm_midi = e_minor_third_up.get(lead_midi, lead_midi + 3)
        events.append(NoteEvent("guitars", start_b, dur_b, lead_midi, vel, articulation=("palm_mute" if palm else "normal"), pan_override=-52.0))
        if not palm:
            events.append(NoteEvent("guitars", start_b, dur_b, harm_midi, vel * 0.88, articulation="normal", pan_override=52.0))
        else:
            events.append(NoteEvent("guitars", start_b, dur_b, lead_midi + 7, vel * 0.80, articulation="palm_mute", pan_override=52.0))

    riff_phrase_a = [
        (0.0, 0.45, 52, True), (0.5, 0.23, 52, True), (0.75, 0.23, 52, True),
        (1.0, 0.45, 52, True), (1.5, 0.23, 52, True), (1.75, 0.23, 52, True),
        (2.0, 0.46, 67, False), (2.5, 0.46, 66, False), (3.0, 0.46, 64, False), (3.5, 0.46, 66, False),
    ]
    riff_phrase_b = [
        (0.0, 0.46, 67, False), (0.5, 0.46, 69, False), (1.0, 0.90, 71, False),
        (2.0, 0.46, 69, False), (2.5, 0.46, 67, False), (3.0, 0.46, 66, False), (3.5, 0.46, 62, False),
    ]
    riff_phrase_c = [
        (0.0, 0.45, 50, True), (0.5, 0.23, 50, True), (0.75, 0.23, 50, True),
        (1.0, 0.46, 66, False), (1.5, 0.46, 67, False),
        (2.0, 0.45, 48, True), (2.5, 0.23, 48, True), (2.75, 0.23, 48, True),
        (3.0, 0.46, 64, False), (3.5, 0.46, 66, False),
    ]
    for bar in range(8):
        b0 = bar * 4.0
        motif = riff_phrase_a if bar % 4 == 0 else (riff_phrase_b if bar % 4 == 1 else riff_phrase_c)
        for off, dur, m, pm in motif:
            add_twin_guitar(b0 + off, dur, m, vel=0.86, palm=pm)

    chorus_melodies = [
        [(0.0, 0.92, 67), (1.0, 0.46, 69), (1.5, 0.46, 71), (2.0, 0.92, 74), (3.0, 0.92, 71)],
        [(0.0, 0.46, 69), (0.5, 0.46, 67), (1.0, 0.92, 66), (2.0, 0.46, 67), (2.5, 0.46, 69), (3.0, 0.92, 67)],
        [(0.0, 0.92, 66), (1.0, 0.46, 67), (1.5, 0.46, 69), (2.0, 0.92, 71), (3.0, 0.92, 69)],
        [(0.0, 0.46, 67), (0.5, 0.46, 66), (1.0, 1.40, 64), (2.5, 0.46, 66), (3.0, 0.46, 67), (3.5, 0.46, 69)],
        [(0.0, 0.92, 72), (1.0, 0.46, 71), (1.5, 0.46, 69), (2.0, 0.92, 67), (3.0, 0.92, 69)],
        [(0.0, 0.46, 71), (0.5, 0.46, 72), (1.0, 0.92, 74), (2.0, 0.92, 72), (3.0, 0.92, 71)],
        [(0.0, 0.46, 69), (0.5, 0.46, 71), (1.0, 0.92, 74), (2.0, 0.92, 72), (3.0, 0.92, 71)],
        [(0.0, 0.92, 71), (1.0, 0.92, 69), (2.0, 1.85, 64)],
    ]
    for idx, phrase in enumerate(chorus_melodies):
        b0 = (8 + idx) * 4.0
        for off, dur, m in phrase:
            add_twin_guitar(b0 + off, dur, m, vel=0.88, palm=False)

    vocal_phrases = [
        (1, [(2.5, 0.46, 71, "ra"), (3.0, 0.46, 74, "ta"), (3.5, 0.46, 76, "ah")]),
        (2, [(0.0, 0.46, 74, "eh"), (0.5, 0.46, 71, "oh"), (1.0, 0.92, 72, "ah"), (2.0, 0.46, 71, "ta"), (2.5, 0.46, 69, "la"), (3.0, 0.92, 71, "oh")]),
        (3, [(0.0, 0.46, 69, "ra"), (0.5, 0.46, 67, "ta"), (1.0, 0.92, 66, "eh"), (2.0, 0.92, 67, "oo"), (3.0, 0.92, 69, "ah")]),
        (4, [(0.0, 0.92, 71, "ta"), (1.0, 0.46, 71, "la"), (1.5, 0.46, 74, "eh"), (2.0, 0.92, 76, "oh"), (3.0, 0.92, 74, "ah")]),
        (5, [(0.0, 0.46, 72, "ra"), (0.5, 0.46, 71, "ta"), (1.0, 0.92, 69, "ee"), (2.0, 0.92, 67, "oh"), (3.0, 0.92, 71, "ah")]),
        (6, [(0.0, 0.46, 72, "ta"), (0.5, 0.46, 74, "la"), (1.0, 0.92, 76, "eh"), (2.0, 0.46, 74, "oh"), (2.5, 0.46, 72, "oo"), (3.0, 0.92, 71, "ah")]),
        (7, [(0.0, 0.92, 69, "oh"), (1.0, 0.92, 66, "eh"), (2.0, 1.40, 71, "ah")]),
        (8, [(0.0, 0.92, 79, "oh"), (1.0, 0.46, 78, "ta"), (1.5, 0.46, 76, "la"), (2.0, 0.92, 74, "ah"), (3.0, 0.92, 71, "eh")]),
        (9, [(0.0, 0.46, 72, "ra"), (0.5, 0.46, 74, "ta"), (1.0, 0.92, 76, "oh"), (2.0, 0.92, 74, "oo"), (3.0, 0.92, 71, "ah")]),
        (10, [(0.0, 0.92, 74, "ta"), (1.0, 0.46, 72, "la"), (1.5, 0.46, 71, "eh"), (2.0, 0.92, 69, "oh"), (3.0, 0.92, 74, "ah")]),
        (11, [(0.0, 0.46, 72, "ra"), (0.5, 0.46, 71, "ta"), (1.0, 1.40, 76, "eh"), (2.5, 0.46, 74, "oh"), (3.0, 0.92, 76, "ah")]),
        (12, [(0.0, 0.92, 79, "oo"), (1.0, 0.46, 76, "ta"), (1.5, 0.46, 74, "la"), (2.0, 0.92, 72, "ah"), (3.0, 0.92, 74, "eh")]),
        (13, [(0.0, 0.46, 76, "ra"), (0.5, 0.46, 79, "ta"), (1.0, 0.92, 78, "ee"), (2.0, 0.92, 76, "oh"), (3.0, 0.92, 74, "ah")]),
        (14, [(0.0, 0.46, 74, "ta"), (0.5, 0.46, 76, "la"), (1.0, 0.92, 78, "eh"), (2.0, 0.92, 79, "oh"), (3.0, 0.92, 78, "ah")]),
        (15, [(0.0, 0.92, 76, "oo"), (1.0, 0.92, 74, "eh"), (2.0, 1.85, 76, "ah")]),
    ]
    for bar_idx, items in vocal_phrases:
        b0 = bar_idx * 4.0
        for off, dur, m, syl in items:
            events.append(NoteEvent("vocal_flute", b0 + off, dur, m, 0.90, syllable=syl))

    return SongSpec(
        id="the_cavalry",
        title="the cavalry",
        subtitle="gallop study in e minor · trooper-inspired original",
        genre="heavy metal / gallop anthem",
        key_name="E minor",
        key_fifths=1,
        bpm=158.0,
        bars=bars,
        beats_per_bar=4,
        tracks=tracks,
        events=sorted(events, key=lambda e: e.start_beat),
    )


def build_golden_boom_bap_song() -> SongSpec:
    """
    92 BPM C Minor Classic Hip-Hop Arrangement (8 Bars) — demonstrating that
    the exact same library renders dusty boom-bap, 808 bass, Rhodes chords,
    and soulful human vocal-flute syllables seamlessly!
    """
    tracks = {
        "drums": TrackConfig(
            id="drums", label="drums · swung boom-bap", role_tag="step 01 · the head-nod",
            color_key="drums", staff_kind="drums", az_deg=0.0, distance=1.1, width_deg=38.0,
            eq_bands=[EQBand("highpass", 32.0), EQBand("peaking", 58.0, 1.3, 3.2), EQBand("peaking", 290.0, 1.6, -3.0), EQBand("highshelf", 8000.0, 0.7, 2.0)],
            bob_headline="giving the pocket human swing",
            bob_thought="pushing every second 16th hat slightly late (58% swing) transforms a stiff grid into a warm head-nod.",
            math_concept="swing ratio: t_off = 0.58 · beat · kick pitch envelope",
            math_mode="gallop_clock",
        ),
        "bass": TrackConfig(
            id="bass", label="bass · sub 808 glide", role_tag="step 02 · the low tide",
            color_key="bass", staff_kind="bass", az_deg=0.0, distance=1.0, width_deg=4.0,
            eq_bands=[EQBand("highpass", 35.0), EQBand("peaking", 65.0, 1.1, 2.8), EQBand("peaking", 220.0, 1.5, -3.5)],
            bob_headline="warm sub weight underneath",
            bob_thought="simple roots in C minor (C2 -> Ab1 -> F1 -> G1) leave plenty of breathing room for chords and vocals.",
            math_concept="fundamental sub harmonics (2:1) & soft tape saturation",
            math_mode="harmonic_waves",
        ),
        "guitars": TrackConfig(
            id="guitars", label="rhodes · minor 9th chords", role_tag="step 03 · the color bed",
            color_key="guitars", staff_kind="treble", az_deg=-35.0, distance=1.45, width_deg=70.0,
            eq_bands=[EQBand("highpass", 130.0), EQBand("peaking", 350.0, 1.4, -3.5), EQBand("highshelf", 5200.0, 0.7, 2.2)],
            bob_headline="lush minor ninth harmony",
            bob_thought="Cm9 -> Abmaj7 -> Fm9 -> G7 creates that smoky late-night vinyl glow without cluttering the melody.",
            math_concept="FM bell tine modulation + tertian 9th extension voicing",
            math_mode="vibrating_string",
        ),
        "vocal_flute": TrackConfig(
            id="vocal_flute", label="vocal flute · soulful hook", role_tag="step 04 · the storyteller",
            color_key="vocal_flute", staff_kind="treble", az_deg=8.0, distance=1.0, width_deg=12.0,
            eq_bands=[EQBand("highpass", 170.0), EQBand("peaking", 2800.0, 1.1, 3.5), EQBand("highshelf", 8800.0, 0.7, 2.8)],
            bob_headline="flute-voice phrasing with real syllables",
            bob_thought="soft breath attacks and vowel formants make the lead hook converse with the snare backbeat.",
            math_concept="formant resonance F1/F2 + breathy air jet + vibrato",
            math_mode="formant_vowels",
        ),
    }

    events: List[NoteEvent] = []
    bars = 8
    bass_roots = [36, 32, 29, 31, 36, 32, 29, 31]
    chords = [
        [60, 63, 67, 70, 74],
        [56, 60, 63, 67, 72],
        [53, 56, 60, 63, 67],
        [55, 59, 62, 65, 68],
    ]
    for bar in range(bars):
        b0 = bar * 4.0
        for beat in range(4):
            bt = b0 + beat
            events.append(NoteEvent("drums", bt, 0.25, 42, 0.70, articulation="hat"))
            events.append(NoteEvent("drums", bt + 0.56, 0.22, 42, 0.55, articulation="hat"))
        for k_off in [0.0, 0.78, 1.56, 2.50, 3.28]:
            events.append(NoteEvent("drums", b0 + k_off, 0.35, 36, 0.92, articulation="kick"))
        for s_off in [1.0, 3.0]:
            events.append(NoteEvent("drums", b0 + s_off, 0.35, 38, 0.90, articulation="snare"))

        r = bass_roots[bar]
        events.append(NoteEvent("bass", b0 + 0.0, 1.4, r, 0.90))
        events.append(NoteEvent("bass", b0 + 1.56, 0.85, r + 12, 0.82))
        events.append(NoteEvent("bass", b0 + 2.50, 1.3, r, 0.88))

        ch = chords[bar % 4]
        for idx, m in enumerate(ch):
            pan_v = -32.0 if idx % 2 == 0 else 32.0
            events.append(NoteEvent("guitars", b0 + 0.0 + idx * 0.02, 1.85, m, 0.72, articulation="rhodes", pan_override=pan_v))
            events.append(NoteEvent("guitars", b0 + 2.0 + idx * 0.02, 1.75, m, 0.68, articulation="rhodes", pan_override=pan_v))

        mel = [
            (0.28, 0.65, 72, "la"), (1.0, 0.45, 75, "oh"), (1.56, 0.65, 74, "eh"),
            (2.28, 0.65, 72, "ta"), (3.0, 0.85, 70, "ah"),
        ] if bar % 2 == 0 else [
            (0.28, 0.65, 75, "ra"), (1.0, 0.45, 79, "ee"), (1.56, 0.65, 77, "oh"),
            (2.28, 0.65, 74, "la"), (3.0, 0.85, 72, "oo"),
        ]
        for off, dur, m, syl in mel:
            events.append(NoteEvent("vocal_flute", b0 + off, dur, m, 0.88, syllable=syl))

    return SongSpec(
        id="golden_boom_bap",
        title="golden boom bap",
        subtitle="swung pocket study in c minor",
        genre="hip-hop / boom-bap",
        key_name="C minor",
        key_fifths=-3,
        bpm=92.0,
        bars=bars,
        beats_per_bar=4,
        tracks=tracks,
        events=sorted(events, key=lambda e: e.start_beat),
    )


PRESET_SONGS: Dict[str, Callable[[], SongSpec]] = {
    "the_cavalry": build_the_cavalry_song,
    "golden_boom_bap": build_golden_boom_bap_song,
}


# ==============================================================================
# 5. PRO DSP ENGINE: BIQUAD EQ, PHYSICAL SYNTHESIS & 360° SPATIALIZER
# ==============================================================================

class BiquadEQ:
    """Exact RBJ Audio EQ Cookbook second-order IIR filters + frequency curve math."""

    @staticmethod
    def design_sos_row(band: EQBand, fs: int = 44100) -> np.ndarray:
        w0 = 2.0 * np.pi * np.clip(band.freq, 12.0, fs * 0.48) / fs
        cw = np.cos(w0)
        sw = np.sin(w0)
        alpha = sw / (2.0 * max(band.q, 0.1))
        A = 10.0 ** (band.gain_db / 40.0)
        k = band.kind

        if k == "lowpass":
            b0, b1, b2 = (1 - cw) / 2, 1 - cw, (1 - cw) / 2
            a0, a1, a2 = 1 + alpha, -2 * cw, 1 - alpha
        elif k == "highpass":
            b0, b1, b2 = (1 + cw) / 2, -(1 + cw), (1 + cw) / 2
            a0, a1, a2 = 1 + alpha, -2 * cw, 1 - alpha
        elif k == "peaking":
            b0, b1, b2 = 1 + alpha * A, -2 * cw, 1 - alpha * A
            a0, a1, a2 = 1 + alpha / A, -2 * cw, 1 - alpha / A
        elif k == "lowshelf":
            sqA = np.sqrt(A)
            b0 = A * ((A + 1) - (A - 1) * cw + 2 * sqA * alpha)
            b1 = 2 * A * ((A - 1) - (A + 1) * cw)
            b2 = A * ((A + 1) - (A - 1) * cw - 2 * sqA * alpha)
            a0 = (A + 1) + (A - 1) * cw + 2 * sqA * alpha
            a1 = -2 * ((A - 1) + (A + 1) * cw)
            a2 = (A + 1) + (A - 1) * cw - 2 * sqA * alpha
        elif k == "highshelf":
            sqA = np.sqrt(A)
            b0 = A * ((A + 1) + (A - 1) * cw + 2 * sqA * alpha)
            b1 = -2 * A * ((A - 1) + (A + 1) * cw)
            b2 = A * ((A + 1) + (A - 1) * cw - 2 * sqA * alpha)
            a0 = (A + 1) - (A - 1) * cw + 2 * sqA * alpha
            a1 = 2 * ((A - 1) - (A + 1) * cw)
            a2 = (A + 1) - (A - 1) * cw - 2 * sqA * alpha
        else:
            return np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)

        return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0], dtype=np.float64)

    @staticmethod
    def apply_stereo(stereo: np.ndarray, bands: Sequence[EQBand], fs: int = 44100) -> np.ndarray:
        if not bands or len(stereo) == 0:
            return stereo.copy()
        sos = np.vstack([BiquadEQ.design_sos_row(b, fs) for b in bands])
        out = np.empty_like(stereo)
        out[:, 0] = signal.sosfilt(sos, stereo[:, 0])
        out[:, 1] = signal.sosfilt(sos, stereo[:, 1])
        return out

    @staticmethod
    def curve_db(bands: Sequence[EQBand], freqs_hz: np.ndarray, fs: int = 44100) -> np.ndarray:
        if not bands:
            return np.zeros_like(freqs_hz, dtype=np.float64)
        sos = np.vstack([BiquadEQ.design_sos_row(b, fs) for b in bands])
        _, h = signal.sosfreqz(sos, worN=2.0 * np.pi * freqs_hz / fs)
        return 20.0 * np.log10(np.maximum(np.abs(h), 1e-5))


class Spatial360Processor:
    """
    True 360-degree Binaural/Stereo Spatializer:
      * Woodworth Spherical Head Interaural Time Difference (ITD) via fractional delay
      * Interaural Level Difference (ILD) + Head-Shadow lowpass on the occluded far ear
      * Front/Back subtle pinna dip when azimuth |az| > 90 deg
      * Early-reflection multi-tap acoustic stage
    """

    @staticmethod
    def compute_itd_ild(az_deg: float) -> Tuple[float, float, float]:
        """Returns (itd_ms, left_gain, right_gain) for azimuth in [-180, 180]."""
        rad = math.radians(az_deg)
        lat = math.sin(rad)
        theta = abs(math.asin(max(-1.0, min(1.0, lat))))
        itd_sec = (0.0875 / 343.0) * (theta + abs(lat))
        itd_signed_ms = math.copysign(itd_sec * 1000.0, lat)
        pan = lat
        angle = (pan + 1.0) * (math.pi / 4.0)
        l_gain = math.cos(angle) * (1.0 - 0.14 * max(0.0, pan))
        r_gain = math.sin(angle) * (1.0 - 0.14 * max(0.0, -pan))
        return itd_signed_ms, l_gain, r_gain

    @staticmethod
    def spatialize(mono: np.ndarray, az_deg: float, distance: float = 1.2, fs: int = 44100) -> np.ndarray:
        n = len(mono)
        if n == 0:
            return np.zeros((0, 2), dtype=np.float64)

        itd_ms, l_gain, r_gain = Spatial360Processor.compute_itd_ild(az_deg)
        dist_atten = 1.0 / (1.0 + 0.18 * max(0.0, distance - 1.0))

        left = mono * l_gain * dist_atten
        right = mono * r_gain * dist_atten

        lat = abs(math.sin(math.radians(az_deg)))
        if lat > 0.15:
            cutoff = 14000.0 - 9500.0 * lat
            b_hs, a_hs = signal.butter(1, np.clip(cutoff / (fs * 0.5), 0.05, 0.92))
            if az_deg > 0:
                left = signal.lfilter(b_hs, a_hs, left)
            else:
                right = signal.lfilter(b_hs, a_hs, right)

        delay_samp = abs(itd_ms) * 0.001 * fs
        if delay_samp > 0.05:
            idx = np.arange(n, dtype=np.float64) - delay_samp
            i0 = np.floor(idx).astype(np.int64)
            frac = idx - i0
            valid = (i0 >= 0) & (i0 < n - 1)
            delayed = np.zeros(n, dtype=np.float64)
            target = left if az_deg > 0 else right
            delayed[valid] = (1.0 - frac[valid]) * target[i0[valid]] + frac[valid] * target[i0[valid] + 1]
            if az_deg > 0:
                left = delayed
            else:
                right = delayed

        if abs(az_deg) > 95.0:
            back_amt = min(1.0, (abs(az_deg) - 95.0) / 85.0)
            sos_pinna = BiquadEQ.design_sos_row(EQBand("peaking", 4200.0, 2.2, -3.5 * back_amt), fs)
            left = signal.sosfilt(sos_pinna[None, :], left)
            right = signal.sosfilt(sos_pinna[None, :], right)

        return np.column_stack([left, right])

    @staticmethod
    def add_room_reverb(stereo: np.ndarray, wet: float = 0.14, fs: int = 44100) -> np.ndarray:
        """Clean stereo early-reflection + decaying comb-diffused room ambience."""
        if len(stereo) == 0 or wet <= 0.0:
            return stereo
        taps_l = [(0.011, 0.36), (0.019, -0.28), (0.031, 0.21), (0.047, -0.15), (0.067, 0.10), (0.093, -0.06)]
        taps_r = [(0.013, -0.34), (0.023, 0.27), (0.037, -0.20), (0.053, 0.14), (0.073, -0.09), (0.101, 0.06)]
        rev = np.zeros_like(stereo)
        n = len(stereo)
        for dt, g in taps_l:
            d = int(dt * fs)
            if d < n:
                rev[d:, 0] += stereo[:n - d, 0] * g + stereo[:n - d, 1] * (g * 0.4)
        for dt, g in taps_r:
            d = int(dt * fs)
            if d < n:
                rev[d:, 1] += stereo[:n - d, 1] * g + stereo[:n - d, 0] * (g * 0.4)
        b_lp, a_lp = signal.butter(1, 4800.0 / (fs * 0.5))
        rev[:, 0] = signal.lfilter(b_lp, a_lp, rev[:, 0])
        rev[:, 1] = signal.lfilter(b_lp, a_lp, rev[:, 1])
        return stereo * (1.0 - wet * 0.35) + rev * wet


class SynthEngine:
    """
    Custom Physical-Modeling, Subtractive & Formant DSP Synthesizer (44.1 kHz).
    No cheap toy single-sine tones — punchy drums, plucked bass, Karplus-Strong
    overdriven guitars, FM Rhodes, and syllable-articulated human vocal flute.
    """

    VOWEL_FORMANTS = {
        "ah": [(730, 90, 1.0), (1090, 110, 0.55), (2440, 160, 0.25)],
        "eh": [(530, 80, 1.0), (1840, 115, 0.50), (2480, 165, 0.28)],
        "ee": [(290, 75, 1.0), (2290, 130, 0.45), (3010, 180, 0.22)],
        "oh": [(520, 85, 1.0), (880, 100, 0.55), (2410, 160, 0.20)],
        "oo": [(320, 75, 1.0), (870, 95, 0.45), (2240, 150, 0.18)],
    }

    def __init__(self, fs: int = 44100):
        self.fs = fs
        self._note_cache: Dict[Tuple, np.ndarray] = {}

    @staticmethod
    def _parse_syllable(syllable: str) -> Tuple[str, str]:
        s = (syllable or "oh").lower().strip()
        cons = s[0] if (len(s) >= 2 and s[0] in "tdrlnmhbsk") else ""
        vow_raw = s[1:] if cons else s
        for k in SynthEngine.VOWEL_FORMANTS:
            if vow_raw.startswith(k) or k in vow_raw:
                return cons, k
        if "a" in vow_raw:
            return cons, "ah"
        if "e" in vow_raw:
            return cons, "eh"
        if "i" in vow_raw:
            return cons, "ee"
        if "u" in vow_raw:
            return cons, "oo"
        return cons, "oh"

    def synth_drum(self, art: str, midi: int, vel: float) -> np.ndarray:
        fs = self.fs
        key = ("drum", art, midi, round(vel, 2))
        if key in self._note_cache:
            return self._note_cache[key]

        rng = np.random.default_rng(midi * 97 + len(art))
        if art == "kick":
            dur = 0.34
            t = np.arange(int(dur * fs)) / fs
            freq = 48.0 + 112.0 * np.exp(-t / 0.024)
            phase = 2.0 * np.pi * np.cumsum(freq) / fs
            body = np.sin(phase) * np.exp(-t / 0.11)
            click = rng.normal(0, 1, len(t)) * np.exp(-t / 0.0035)
            b_c, a_c = signal.butter(2, [900.0 / (fs * 0.5), 3600.0 / (fs * 0.5)], btype="bandpass")
            click = signal.lfilter(b_c, a_c, click) * 0.38
            sig = np.tanh((body * 1.45 + click) * 1.4) * 0.78
        elif art == "snare":
            dur = 0.28
            t = np.arange(int(dur * fs)) / fs
            tone = (0.65 * np.sin(2 * np.pi * (186.0 + 60.0 * np.exp(-t / 0.015)) * t)
                    + 0.35 * np.sin(2 * np.pi * 314.0 * t)) * np.exp(-t / 0.055)
            noise = rng.normal(0, 1, len(t))
            b_n, a_n = signal.butter(2, [1100.0 / (fs * 0.5), 7800.0 / (fs * 0.5)], btype="bandpass")
            snappy = signal.lfilter(b_n, a_n, noise) * np.exp(-t / 0.082)
            sig = np.tanh((tone * 0.75 + snappy * 1.25) * 1.2) * 0.72
        elif art in ("hat", "open_hat"):
            dur = 0.36 if art == "open_hat" else 0.085
            decay = 0.11 if art == "open_hat" else 0.022
            t = np.arange(int(dur * fs)) / fs
            ratios = [205.0, 304.0, 370.0, 523.0, 540.0, 800.0]
            metal = np.zeros_like(t)
            for f0 in ratios:
                metal += np.sign(np.sin(2 * np.pi * f0 * t))
            metal = metal / len(ratios) + 0.35 * rng.normal(0, 1, len(t))
            b_h, a_h = signal.butter(3, 6200.0 / (fs * 0.5), btype="highpass")
            sig = signal.lfilter(b_h, a_h, metal) * np.exp(-t / decay) * 0.55
        elif art == "crash":
            dur = 1.45
            t = np.arange(int(dur * fs)) / fs
            ratios = [225.0, 341.0, 412.0, 565.0, 688.0, 895.0]
            metal = sum(np.sin(2 * np.pi * f0 * t + 1.5 * np.sin(2 * np.pi * f0 * 0.71 * t)) for f0 in ratios) / 6.0
            noise = rng.normal(0, 1, len(t))
            b_c, a_c = signal.butter(2, 3800.0 / (fs * 0.5), btype="highpass")
            sig = signal.lfilter(b_c, a_c, metal * 0.55 + noise * 0.65) * np.exp(-t / 0.48) * 0.46
        else:
            dur = 0.32
            t = np.arange(int(dur * fs)) / fs
            f0 = midi_to_hz(midi) * 1.45
            freq = f0 + 55.0 * np.exp(-t / 0.02)
            phase = 2.0 * np.pi * np.cumsum(freq) / fs
            sig = np.sin(phase) * np.exp(-t / 0.11) * 0.72

        atk = min(int(0.0025 * fs), len(sig) // 4)
        if atk > 1:
            sig[:atk] *= np.linspace(0.0, 1.0, atk)
        sig = sig * vel
        self._note_cache[key] = sig
        return sig

    def synth_bass(self, midi: int, dur_s: float, vel: float) -> np.ndarray:
        key = ("bass", midi, round(dur_s, 3), round(vel, 2))
        if key in self._note_cache:
            return self._note_cache[key]
        fs = self.fs
        n = max(int((dur_s + 0.04) * fs), 256)
        t = np.arange(n, dtype=np.float64) / fs
        f0 = midi_to_hz(midi)
        p = 2.0 * np.pi * f0 * t
        body = (
            0.72 * np.sin(p)
            + 0.38 * np.sin(2 * p + 0.15) * np.exp(-t / 0.45)
            + 0.22 * np.sin(3 * p) * np.exp(-t / 0.22)
            + 0.14 * np.sin(4 * p) * np.exp(-t / 0.12)
            + 0.08 * np.sin(5 * p) * np.exp(-t / 0.07)
        )
        driven = np.tanh(body * 1.65)
        b_lp, a_lp = signal.butter(2, np.clip((1150.0 + 950.0 * vel) / (fs * 0.5), 0.02, 0.45))
        sig = signal.lfilter(b_lp, a_lp, driven)
        atk = min(int(0.006 * fs), n // 4)
        rel = min(int(0.032 * fs), n // 3)
        env = np.exp(-t / max(dur_s * 1.35, 0.25))
        if atk > 1:
            env[:atk] *= np.linspace(0, 1, atk)
        if rel > 1:
            env[-rel:] *= np.linspace(1, 0, rel)
        res = sig * env * vel * 0.68
        self._note_cache[key] = res
        return res

    def synth_guitar(self, midi: int, dur_s: float, vel: float, palm_mute: bool = False) -> np.ndarray:
        """Karplus-Strong physical string model + asymmetric tube amp + 4x12 cab shaping."""
        key = ("gtr", midi, round(dur_s, 3), round(vel, 2), palm_mute)
        if key in self._note_cache:
            return self._note_cache[key]
        fs = self.fs
        f0 = midi_to_hz(midi)
        n_samples = max(int((dur_s + 0.06) * fs), 256)
        b0, b1 = (0.36, 0.64) if palm_mute else (0.58, 0.42)
        eff_period = fs / max(f0, 40.0) - b1
        N = max(int(math.floor(eff_period)), 2)
        frac = eff_period - N

        rng = np.random.default_rng(midi * 131 + (7 if palm_mute else 0))
        exc = rng.uniform(-1.0, 1.0, N)
        exc += 0.45 * np.sin(2 * np.pi * np.arange(N) / N)
        exc -= np.mean(exc)

        out = np.zeros(n_samples + N + 4, dtype=np.float64)
        out[:N] = exc
        prev = exc.copy()
        idx = N
        decay = 0.945 if palm_mute else 0.9962
        while idx < n_samples:
            shifted = np.empty_like(prev)
            shifted[0] = prev[-1]
            shifted[1:] = prev[:-1]
            nxt = decay * (b0 * prev + b1 * shifted)
            if frac > 1e-4:
                nxt_s = np.empty_like(nxt)
                nxt_s[0] = nxt[-1]
                nxt_s[1:] = nxt[:-1]
                nxt = (1.0 - frac) * nxt + frac * nxt_s
            take = min(N, len(out) - idx)
            out[idx:idx + take] = nxt[:take]
            prev = nxt
            idx += N

        raw = out[:n_samples]
        drive = 3.4 if not palm_mute else 4.2
        amp = np.tanh(raw * drive + 0.14) - np.tanh(0.14)
        b_cab, a_cab = signal.butter(2, [105.0 / (fs * 0.5), 4800.0 / (fs * 0.5)], btype="bandpass")
        cab = signal.lfilter(b_cab, a_cab, amp)
        rel = min(int((0.025 if palm_mute else 0.045) * fs), n_samples // 3)
        if rel > 1:
            cab[-rel:] *= np.linspace(1.0, 0.0, rel)
        res = cab * vel * (0.42 if palm_mute else 0.46)
        self._note_cache[key] = res
        return res

    def synth_rhodes(self, midi: int, dur_s: float, vel: float) -> np.ndarray:
        """Warm FM Electric Piano with gentle bell tine attack."""
        fs = self.fs
        n = max(int((dur_s + 0.12) * fs), 256)
        t = np.arange(n, dtype=np.float64) / fs
        f0 = midi_to_hz(midi)
        mod = 1.6 * np.exp(-t / 0.08) * np.sin(2 * np.pi * f0 * 4.0 * t)
        sig = (
            0.75 * np.sin(2 * np.pi * f0 * t + mod * 0.45) * np.exp(-t / max(dur_s * 1.1, 0.5))
            + 0.25 * np.sin(2 * np.pi * f0 * 2.0 * t) * np.exp(-t / 0.28)
        )
        atk = min(int(0.005 * fs), n // 4)
        if atk > 1:
            sig[:atk] *= np.linspace(0, 1, atk)
        rel = min(int(0.08 * fs), n // 3)
        if rel > 1:
            sig[-rel:] *= np.linspace(1, 0, rel)
        return sig * vel * 0.34

    def synth_vocal_flute(self, midi: int, dur_s: float, vel: float, syllable: str = "oh", prev_midi: Optional[int] = None) -> np.ndarray:
        """
        Expressive Human-Sounding Formant Flute-Voice:
          * Pitch scoop / portamento glide (~32 ms)
          * Delayed organic 5.35 Hz vibrato
          * Airy breath jet puff + consonant attack transient
          * Parallel resonant vowel formant bank (F1, F2, F3) matched to syllable!
        """
        fs = self.fs
        n = max(int((dur_s + 0.05) * fs), 256)
        t = np.arange(n, dtype=np.float64) / fs
        freq = midi_to_hz(midi)
        if prev_midi is not None and abs(prev_midi - midi) <= 5:
            start_f = midi_to_hz(prev_midi)
        else:
            start_f = freq * (2.0 ** (-1.1 / 12.0))
        f_inst = freq + (start_f - freq) * np.exp(-t / 0.032)
        vib_env = np.clip((t - 0.09) / 0.14, 0.0, 1.0)
        f_inst = f_inst * (1.0 + 0.011 * vib_env * np.sin(2 * np.pi * 5.35 * t + 0.25))
        phase = 2.0 * np.pi * np.cumsum(f_inst) / fs

        src = (
            0.58 * np.sin(phase)
            + 0.24 * np.sin(2.0 * phase + 0.12)
            + 0.12 * np.sin(3.0 * phase + 0.28)
            + 0.06 * np.sin(4.0 * phase)
            + 0.025 * np.sin(5.0 * phase)
        )

        rng = np.random.default_rng(midi * 43 + sum(ord(c) for c in syllable))
        b_air, a_air = signal.butter(2, [1400.0 / (fs * 0.5), 4800.0 / (fs * 0.5)], btype="bandpass")
        breath = signal.lfilter(b_air, a_air, rng.normal(0, 1, n))
        breath_env = 0.22 * np.exp(-t / 0.036) + 0.055
        source = src + breath * breath_env

        cons, vow = self._parse_syllable(syllable)
        if cons in ("t", "k", "d", "r"):
            cd = min(int(0.018 * fs), n // 2)
            if cd > 8:
                b_c, a_c = signal.butter(2, [2000.0 / (fs * 0.5), 6400.0 / (fs * 0.5)], btype="bandpass")
                cb = signal.lfilter(b_c, a_c, rng.normal(0, 1, cd)) * np.hanning(cd)
                source[:cd] += cb * (0.42 if cons == "t" else 0.24)

        formant_sum = np.zeros_like(source)
        for fc, bw, amp in self.VOWEL_FORMANTS[vow]:
            q_val = max(fc / bw, 1.5)
            b_f, a_f = signal.iirpeak(np.clip(fc / (fs * 0.5), 0.02, 0.9), q_val)
            formant_sum += amp * signal.lfilter(b_f, a_f, source)

        f_max = max(np.max(np.abs(formant_sum)), 1e-4)
        out = 0.52 * src + 0.48 * (formant_sum / f_max * 0.8)

        atk = min(int(0.022 * fs), n // 3)
        rel = min(int(0.045 * fs), n // 3)
        env = np.ones(n, dtype=np.float64)
        if atk > 1:
            env[:atk] = np.sin(np.linspace(0, np.pi / 2, atk)) ** 2
        if rel > 1:
            env[-rel:] = np.cos(np.linspace(0, np.pi / 2, rel)) ** 2
        env *= (0.92 + 0.08 * np.sin(np.pi * np.linspace(0, 1, n)))
        return out * env * vel * 0.56

    def render_track_stems(
        self,
        song: SongSpec,
        track_ids: Optional[Sequence[str]] = None,
        bar_start: int = 0,
        bar_end: Optional[int] = None,
        spatialize_360: bool = True,
        apply_eq: bool = True,
        width_scale: float = 1.0,
    ) -> Dict[str, np.ndarray]:
        """Renders stereo stems per track for a given bar range, with optional 360° & EQ."""
        fs = self.fs
        bar_end = bar_end if bar_end is not None else song.bars
        n_bars = max(1, bar_end - bar_start)
        dur_sec = n_bars * song.bar_sec + 0.35
        n_total = int(math.ceil(dur_sec * fs))
        b_offset = bar_start * song.beats_per_bar
        tids = list(track_ids) if track_ids is not None else list(song.tracks.keys())
        stems: Dict[str, np.ndarray] = {tid: np.zeros((n_total, 2), dtype=np.float64) for tid in tids}

        prev_vf_midi = None
        for ev in song.track_events(tids, bar_start, bar_end):
            tr = song.tracks[ev.track]
            local_beat = ev.start_beat - b_offset
            s0 = int(round(local_beat * song.beat_sec * fs))
            if s0 < 0 or s0 >= n_total:
                continue
            note_dur = ev.duration_beats * song.beat_sec

            if ev.track == "drums":
                mono = self.synth_drum(ev.articulation or "kick", ev.midi, ev.velocity)
                az = 0.0 if ev.articulation in ("kick", "snare") else (
                    -36.0 if ev.articulation == "crash" else (32.0 if ev.articulation in ("hat", "open_hat") else -18.0)
                )
            elif ev.track == "bass":
                mono = self.synth_bass(ev.midi, note_dur, ev.velocity)
                az = tr.az_deg
            elif ev.track == "guitars":
                if ev.articulation == "rhodes":
                    mono = self.synth_rhodes(ev.midi, note_dur, ev.velocity)
                else:
                    mono = self.synth_guitar(ev.midi, note_dur, ev.velocity, palm_mute=(ev.articulation == "palm_mute"))
                az = ev.pan_override if ev.pan_override is not None else tr.az_deg
            elif ev.track == "vocal_flute":
                mono = self.synth_vocal_flute(ev.midi, note_dur, ev.velocity, syllable=ev.syllable or "oh", prev_midi=prev_vf_midi)
                prev_vf_midi = ev.midi
                az = tr.az_deg * math.sin(local_beat * 0.45)
            else:
                continue

            if spatialize_360:
                eff_az = az * width_scale
                stereo_note = Spatial360Processor.spatialize(mono, eff_az, tr.distance, fs)
            else:
                stereo_note = np.column_stack([mono * 0.707, mono * 0.707])

            take = min(len(stereo_note), n_total - s0)
            stems[ev.track][s0:s0 + take] += stereo_note[:take]

        for tid in tids:
            if apply_eq:
                stems[tid] = BiquadEQ.apply_stereo(stems[tid], song.tracks[tid].eq_bands, fs)
            if spatialize_360:
                wet = 0.06 if tid == "bass" else (0.16 if tid in ("guitars", "vocal_flute") else 0.11)
                stems[tid] = Spatial360Processor.add_room_reverb(stems[tid], wet=wet * width_scale, fs=fs)
        return stems

    @staticmethod
    def master_bus(stereo: np.ndarray, polish: bool = True, fs: int = 44100) -> np.ndarray:
        if len(stereo) == 0:
            return stereo
        out = stereo.copy()
        if polish:
            b_hp, a_hp = signal.butter(2, 28.0 / (fs * 0.5), btype="highpass")
            out[:, 0] = signal.lfilter(b_hp, a_hp, out[:, 0])
            out[:, 1] = signal.lfilter(b_hp, a_hp, out[:, 1])
            mid = 0.5 * (out[:, 0] + out[:, 1])
            side = 0.5 * (out[:, 0] - out[:, 1]) * 1.12
            out[:, 0] = mid + side
            out[:, 1] = mid - side
            rms = float(np.sqrt(np.mean(out ** 2))) + 1e-6
            gain = min(2.2, 0.22 / rms)
            out = np.tanh(out * gain * 0.92) / math.tanh(0.92)
        peak = float(np.max(np.abs(out)))
        if peak > 0.92:
            out = out * (0.90 / peak)
        return out


# ==============================================================================
# 6. MATHEMATICAL & MUSICAL VISUALIZATION COMPONENTS
# ==============================================================================

class HarmonicMathViz:
    """Reusable math animations for rhythm clocks, standing waves, strings, formants & transforms."""

    @staticmethod
    def draw_gallop_clock(
        cr: CanvasRenderer,
        canvas: np.ndarray,
        cx: int,
        cy: int,
        radius: int,
        beat_phase: float,
        accent: Tuple[int, int, int],
    ) -> None:
        theme = cr.theme
        cv2.circle(canvas, (cx, cy), radius, theme.border_strong, max(2, cr.sx(2)), cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), int(radius * 0.62), theme.grid_subline, 1, cv2.LINE_AA)

        subdivs = [(0.0, "1", True), (0.25, "e", False), (0.5, "&", True), (0.75, "a", True)]
        for frac, lbl, hit in subdivs:
            ang = -math.pi / 2 + frac * 2.0 * math.pi
            px = int(round(cx + radius * math.cos(ang)))
            py = int(round(cy + radius * math.sin(ang)))
            tx = int(round(cx + (radius + cr.sx(24)) * math.cos(ang)))
            ty = int(round(cy + (radius + cr.sx(24)) * math.sin(ang)))
            if hit:
                d_phase = (beat_phase - frac) % 1.0
                glow = max(0.0, 1.0 - d_phase * 4.0)
                r_dot = cr.sx(10 + 5 * glow)
                col = blend_bgr(accent, (255, 255, 255), glow * 0.25)
                cv2.line(canvas, (cx, cy), (px, py), blend_bgr(theme.border_subtle, accent, 0.55 + 0.45 * glow), max(2, cr.sx(2.5)), cv2.LINE_AA)
                cv2.circle(canvas, (px, py), r_dot, col, -1, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), r_dot, theme.ink_primary, max(1, cr.sx(1.5)), cv2.LINE_AA)
            else:
                cv2.circle(canvas, (px, py), cr.sx(5), theme.border_strong, -1, cv2.LINE_AA)
            cr.draw_text(canvas, lbl, tx, ty, role="mono_bold", size=17, color=accent if hit else theme.ink_muted, anchor="center")

        hand_ang = -math.pi / 2 + (beat_phase % 1.0) * 2.0 * math.pi
        hx = int(round(cx + (radius - cr.sx(14)) * math.cos(hand_ang)))
        hy = int(round(cy + (radius - cr.sx(14)) * math.sin(hand_ang)))
        cv2.line(canvas, (cx, cy), (hx, hy), theme.ink_primary, max(2, cr.sx(3)), cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), cr.sx(6), theme.ink_primary, -1, cv2.LINE_AA)

        tri_pts = np.array([
            [int(cx + radius * 0.86 * math.cos(-math.pi / 2 + f * 2 * math.pi)),
             int(cy + radius * 0.86 * math.sin(-math.pi / 2 + f * 2 * math.pi))]
            for f in (0.0, 0.5, 0.75)
        ], dtype=np.int32)
        cv2.polylines(canvas, [tri_pts], True, blend_bgr(accent, theme.ink_primary, 0.25), max(1, cr.sx(1.5)), cv2.LINE_AA)

    @staticmethod
    def draw_harmonic_waves(
        cr: CanvasRenderer,
        canvas: np.ndarray,
        x1: int, y1: int, x2: int, y2: int,
        t_sec: float,
        accent1: Tuple[int, int, int],
        accent2: Tuple[int, int, int],
    ) -> None:
        theme = cr.theme
        cy = (y1 + y2) // 2
        w = x2 - x1
        amp = (y2 - y1) * 0.30
        cv2.line(canvas, (x1, cy), (x2, cy), theme.grid_line, 1, cv2.LINE_AA)
        xs = np.linspace(x1, x2, 160)
        u = (xs - x1) / max(1, w)
        env = np.sin(np.pi * u)
        y_fund = cy - amp * env * np.sin(2 * np.pi * 2.0 * u) * math.cos(t_sec * 4.5)
        y_fifth = cy - amp * 0.62 * env * np.sin(2 * np.pi * 3.0 * u) * math.cos(t_sec * 6.75)
        y_sum = cy - amp * 0.58 * env * (np.sin(2 * np.pi * 2.0 * u) * math.cos(t_sec * 4.5) + 0.65 * np.sin(2 * np.pi * 3.0 * u) * math.cos(t_sec * 6.75))

        pts1 = np.column_stack([xs, y_fund]).astype(np.int32)
        pts2 = np.column_stack([xs, y_fifth]).astype(np.int32)
        pts3 = np.column_stack([xs, y_sum]).astype(np.int32)
        cv2.polylines(canvas, [pts1], False, blend_bgr(theme.bg_cream, accent1, 0.45), max(1, cr.sx(2)), cv2.LINE_AA)
        cv2.polylines(canvas, [pts2], False, blend_bgr(theme.bg_cream, accent2, 0.55), max(1, cr.sx(2)), cv2.LINE_AA)
        cv2.polylines(canvas, [pts3], False, theme.ink_primary, max(2, cr.sx(2.5)), cv2.LINE_AA)
        cr.draw_text(canvas, "2:1 octave  +  3:2 fifth  =  phase-locked foundation", (x1 + x2) // 2, y2 - cr.sx(10), role="mono", size=14, color=theme.ink_muted, anchor="center", lowercase=True)

    @staticmethod
    def draw_vibrating_string(
        cr: CanvasRenderer,
        canvas: np.ndarray,
        x1: int, y1: int, x2: int, y2: int,
        t_sec: float,
        accent: Tuple[int, int, int],
    ) -> None:
        theme = cr.theme
        cy_top = y1 + int((y2 - y1) * 0.34)
        cy_bot = y1 + int((y2 - y1) * 0.72)
        xs = np.linspace(x1 + cr.sx(14), x2 - cr.sx(14), 150)
        u = (xs - xs[0]) / max(1.0, xs[-1] - xs[0])
        env = np.sin(np.pi * u)
        amp = cr.sx(32)
        pluck = math.exp(-((t_sec * 1.4) % 1.0) * 2.2)
        y_a = cy_top - amp * pluck * env * (0.75 * np.sin(2 * np.pi * u) * math.cos(t_sec * 18.0) + 0.35 * np.sin(4 * np.pi * u) * math.cos(t_sec * 36.0))
        y_b = cy_bot - amp * pluck * env * (0.75 * np.sin(2 * np.pi * u * 1.2) * math.cos(t_sec * 21.6) + 0.35 * np.sin(4 * np.pi * u * 1.2) * math.cos(t_sec * 43.2))

        for cy_s in (cy_top, cy_bot):
            cv2.circle(canvas, (int(xs[0]), cy_s), cr.sx(5), theme.ink_primary, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(xs[-1]), cy_s), cr.sx(5), theme.ink_primary, -1, cv2.LINE_AA)
            cr.draw_dashed_line(canvas, (int(xs[0]), cy_s), (int(xs[-1]), cy_s), theme.grid_line, 1, 6, 6)

        cv2.polylines(canvas, [np.column_stack([xs, y_a]).astype(np.int32)], False, accent, max(2, cr.sx(3)), cv2.LINE_AA)
        cv2.polylines(canvas, [np.column_stack([xs, y_b]).astype(np.int32)], False, blend_bgr(accent, theme.bass, 0.55), max(2, cr.sx(3)), cv2.LINE_AA)
        cr.draw_text(canvas, "guitar L · root melody (e minor)", int(xs[0]), cy_top - cr.sx(36), role="mono", size=14, color=accent, lowercase=True)
        cr.draw_text(canvas, "guitar R · +3rd harmony (+6:5 ratio)", int(xs[0]), cy_bot - cr.sx(36), role="mono", size=14, color=blend_bgr(accent, theme.bass, 0.55), lowercase=True)

    @staticmethod
    def draw_formant_vowels(
        cr: CanvasRenderer,
        canvas: np.ndarray,
        x1: int, y1: int, x2: int, y2: int,
        t_sec: float,
        active_syllable: str,
        accent: Tuple[int, int, int],
    ) -> None:
        theme = cr.theme
        _, vow = SynthEngine._parse_syllable(active_syllable or "oh")
        formants = SynthEngine.VOWEL_FORMANTS[vow]
        freqs = np.logspace(np.log10(150), np.log10(4500), 180)
        resp = np.zeros_like(freqs)
        for fc, bw, amp in formants:
            resp += amp / (1.0 + ((freqs - fc) / (bw * 1.6)) ** 2)
        resp /= max(np.max(resp), 1e-4)

        pad_x = cr.sx(20)
        gx1, gx2 = x1 + pad_x, x2 - pad_x
        gy_bot = y2 - cr.sx(32)
        gy_top = y1 + cr.sx(38)
        cv2.line(canvas, (gx1, gy_bot), (gx2, gy_bot), theme.border_strong, 1, cv2.LINE_AA)

        xs = gx1 + (np.log10(freqs / 150.0) / np.log10(4500.0 / 150.0)) * (gx2 - gx1)
        ys = gy_bot - resp * (gy_bot - gy_top)
        pts = np.column_stack([xs, ys]).astype(np.int32)
        poly = np.vstack([pts, [[gx2, gy_bot]], [[gx1, gy_bot]]]).astype(np.int32)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [poly], blend_bgr(theme.surface_card, accent, 0.25))
        cv2.addWeighted(overlay, 0.65, canvas, 0.35, 0, canvas)
        cv2.polylines(canvas, [pts], False, accent, max(2, cr.sx(3)), cv2.LINE_AA)

        for idx, (fc, _, _) in enumerate(formants):
            fx = int(round(gx1 + (math.log10(fc / 150.0) / math.log10(4500.0 / 150.0)) * (gx2 - gx1)))
            fy = int(round(gy_bot - 0.85 * (gy_bot - gy_top) * (1.0 if idx == 0 else (0.55 if idx == 1 else 0.28))))
            cr.draw_dashed_line(canvas, (fx, gy_bot), (fx, fy), accent, 1, 4, 4)
            cr.draw_text(canvas, f"F{idx+1}", fx, fy - cr.sx(14), role="mono_bold", size=14, color=accent, anchor="center")

        cr.draw_pill(canvas, f"active vowel: '{vow}'  (syllable: '{active_syllable or 'oh'}')", gx1, y1 + cr.sx(6), accent, size=15, filled=True)

    @staticmethod
    def draw_linear_transform_grid(
        cr: CanvasRenderer,
        canvas: np.ndarray,
        rect: Tuple[int, int, int, int],
        matrix_2x2: Sequence[Sequence[float]],
        morph_t: float,
        accent: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        """Reusable 2D matrix linear transformation visualizer for math explainer episodes."""
        x1, y1, x2, y2 = rect
        theme = cr.theme
        accent = accent or theme.bass
        cr.draw_card(canvas, x1, y1, x2, y2)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        scale = min(x2 - x1, y2 - y1) * 0.085
        m = Motion.ease_in_out_cubic(morph_t)
        a = (1.0 - m) + m * matrix_2x2[0][0]
        b = m * matrix_2x2[0][1]
        c = m * matrix_2x2[1][0]
        d = (1.0 - m) + m * matrix_2x2[1][1]

        def xf(gx: float, gy: float) -> Tuple[int, int]:
            tx = a * gx + b * gy
            ty = c * gx + d * gy
            return (int(round(cx + tx * scale)), int(round(cy - ty * scale)))

        for g in range(-4, 5):
            col = theme.border_strong if g == 0 else theme.grid_subline
            w_ln = max(1, cr.sx(2 if g == 0 else 1))
            cv2.line(canvas, xf(g, -4), xf(g, 4), col, w_ln, cv2.LINE_AA)
            cv2.line(canvas, xf(-4, g), xf(4, g), col, w_ln, cv2.LINE_AA)
        cv2.arrowedLine(canvas, (cx, cy), xf(1.8, 0), theme.drums, max(2, cr.sx(2.5)), cv2.LINE_AA, tipLength=0.14)
        cv2.arrowedLine(canvas, (cx, cy), xf(0, 1.8), accent, max(2, cr.sx(2.5)), cv2.LINE_AA, tipLength=0.14)

    @staticmethod
    def draw_fourier_epicycles(
        cr: CanvasRenderer,
        canvas: np.ndarray,
        cx: int,
        cy: int,
        radius: int,
        t_sec: float,
        harmonics: int = 5,
        accent: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        """Reusable Fourier series rotating epicycle sum + live traced waveform."""
        theme = cr.theme
        accent = accent or theme.guitars
        px, py = float(cx), float(cy)
        for k in range(1, harmonics * 2, 2):
            rk = radius * (4.0 / (math.pi * k)) * 0.65
            ang = k * t_sec * 2.2
            nx = px + rk * math.cos(ang)
            ny = py - rk * math.sin(ang)
            cv2.circle(canvas, (int(px), int(py)), max(2, int(rk)), theme.grid_line, 1, cv2.LINE_AA)
            cv2.line(canvas, (int(px), int(py)), (int(nx), int(ny)), theme.ink_secondary, max(1, cr.sx(1.5)), cv2.LINE_AA)
            px, py = nx, ny
        cv2.circle(canvas, (int(px), int(py)), cr.sx(5), accent, -1, cv2.LINE_AA)
        wave_x0 = cx + radius + cr.sx(32)
        wave_w = cr.sx(220)
        cv2.line(canvas, (int(px), int(py)), (wave_x0, int(py)), blend_bgr(theme.surface_card, accent, 0.55), 1, cv2.LINE_AA)
        xs = np.linspace(wave_x0, wave_x0 + wave_w, 120)
        ys = np.zeros_like(xs)
        for i, xv in enumerate(xs):
            dt = (xv - wave_x0) / wave_w * 2.4
            val = sum((4.0 / (math.pi * k)) * math.sin(k * (t_sec * 2.2 - dt)) for k in range(1, harmonics * 2, 2))
            ys[i] = cy - val * radius * 0.65
        cv2.polylines(canvas, [np.column_stack([xs, ys]).astype(np.int32)], False, accent, max(2, cr.sx(2.5)), cv2.LINE_AA)


# ==============================================================================
# 7. SHEET MUSIC VIEW & FL STUDIO BRICKS VIEW (SYNCHRONIZED SPLIT-SCREEN)
# ==============================================================================

class SheetMusicView:
    """
    Engraves crisp multi-staff Sheet Music onto any bounding box:
      * Treble Staff (Vocal Flute + Twin Guitars)
      * Bass Staff (Bass Anchor)
      * Rhythm Percussion Staff (Kick, Snare, Hi-Hat, Crash)
      * True parametric vector G-Clef & F-Clef, key signature sharps/flats,
        beamed gallop groupings, ledger lines, and lyric syllables!
    """

    @staticmethod
    def _draw_treble_clef(canvas: np.ndarray, cx: int, bottom_line_y: int, step_h: float, color: Tuple[int, int, int], s: float) -> None:
        g4_y = bottom_line_y - 2.0 * step_h
        pts = []
        for i in range(42):
            th = -0.3 + (i / 41.0) * 1.85 * math.pi
            r = step_h * (0.45 + 0.95 * (i / 41.0))
            pts.append([cx + r * math.cos(th), g4_y - r * math.sin(th) * 0.92])
        pts.extend([
            [cx + step_h * 0.65, bottom_line_y - 7.8 * step_h],
            [cx + step_h * 0.10, bottom_line_y - 10.6 * step_h],
            [cx - step_h * 0.48, bottom_line_y - 8.2 * step_h],
            [cx - step_h * 0.12, bottom_line_y - 3.5 * step_h],
            [cx + step_h * 0.08, bottom_line_y + 2.4 * step_h],
            [cx - step_h * 0.55, bottom_line_y + 3.2 * step_h],
            [cx - step_h * 0.95, bottom_line_y + 2.1 * step_h],
        ])
        arr = np.round(np.array(pts)).astype(np.int32)
        cv2.polylines(canvas, [arr], False, color, max(2, int(round(2.4 * s))), cv2.LINE_AA)
        cv2.circle(canvas, (int(cx - step_h * 0.72), int(bottom_line_y + 2.0 * step_h)), max(2, int(round(3.0 * s))), color, -1, cv2.LINE_AA)

    @staticmethod
    def _draw_bass_clef(canvas: np.ndarray, cx: int, bottom_line_y: int, step_h: float, color: Tuple[int, int, int], s: float) -> None:
        f3_y = bottom_line_y - 6.0 * step_h
        pts = []
        for i in range(28):
            t = i / 27.0
            ang = math.pi * (1.05 - t * 1.45)
            rx = step_h * (1.2 + 1.3 * t)
            ry = step_h * (1.4 + 2.4 * t)
            pts.append([cx + rx * math.cos(ang) * 0.65, f3_y - ry * math.sin(ang) * 0.78])
        pts.append([cx - step_h * 1.15, bottom_line_y + 0.6 * step_h])
        arr = np.round(np.array(pts)).astype(np.int32)
        cv2.polylines(canvas, [arr], False, color, max(2, int(round(2.6 * s))), cv2.LINE_AA)
        cv2.circle(canvas, (int(cx - step_h * 0.72), int(f3_y)), max(2, int(round(3.6 * s))), color, -1, cv2.LINE_AA)
        cv2.circle(canvas, (int(cx + step_h * 1.45), int(f3_y - step_h * 0.9)), max(2, int(round(2.6 * s))), color, -1, cv2.LINE_AA)
        cv2.circle(canvas, (int(cx + step_h * 1.45), int(f3_y + step_h * 0.9)), max(2, int(round(2.6 * s))), color, -1, cv2.LINE_AA)

    @staticmethod
    def draw(
        cr: CanvasRenderer,
        canvas: np.ndarray,
        rect: Tuple[int, int, int, int],
        song: SongSpec,
        active_tracks: Sequence[str],
        playhead_beat: float,
        window_bars: int = 2,
        focus_track: Optional[str] = None,
    ) -> None:
        x1, y1, x2, y2 = rect
        theme = cr.theme
        cr.draw_card(canvas, x1, y1, x2, y2, radius=cr.sx(18))

        hdr_h = cr.sx(44)
        cr.draw_text(canvas, "sheet music · notation", x1 + cr.sx(20), y1 + cr.sx(13), role="ui_lower_bold", size=18, color=theme.ink_primary, lowercase=True)
        cr.draw_text(canvas, f"{song.key_name.lower()}  ·  4/4  ·  {int(song.bpm)} bpm", x2 - cr.sx(20), y1 + cr.sx(15), role="mono", size=14, color=theme.ink_muted, anchor="tr", lowercase=True)
        cv2.line(canvas, (x1 + cr.sx(16), y1 + hdr_h), (x2 - cr.sx(16), y1 + hdr_h), theme.border_subtle, 1, cv2.LINE_AA)

        cur_bar = max(0, min(song.bars - window_bars, int(playhead_beat // song.beats_per_bar) - (1 if window_bars >= 4 else 0)))
        if playhead_beat < 0:
            cur_bar = 0
        b_start = cur_bar * song.beats_per_bar
        b_end = b_start + window_bars * song.beats_per_bar

        pad_l = cr.sx(96)
        pad_r = cr.sx(22)
        mx1 = x1 + pad_l
        mx2 = x2 - pad_r
        mw = max(40, mx2 - mx1)

        body_y1 = y1 + hdr_h + cr.sx(22)
        body_y2 = y2 - cr.sx(20)
        body_h = body_y2 - body_y1

        step_h = max(4.2, min(body_h * 0.022, cr.sf(7.5)))
        treble_bot = int(body_y1 + body_h * 0.30)
        bass_bot = int(body_y1 + body_h * 0.62)
        drum_bot = int(body_y1 + body_h * 0.90)

        active_set = set(active_tracks)

        def _draw_5_lines(bot_y: int, enabled: bool):
            col = theme.staff_line if enabled else blend_bgr(theme.surface_card, theme.border_subtle, 0.55)
            for ln in range(5):
                ly = int(round(bot_y - ln * 2.0 * step_h))
                cv2.line(canvas, (x1 + cr.sx(24), ly), (mx2, ly), col, 1, cv2.LINE_AA)

        treble_on = ("vocal_flute" in active_set) or ("guitars" in active_set)
        bass_on = "bass" in active_set
        drums_on = "drums" in active_set

        _draw_5_lines(treble_bot, treble_on)
        _draw_5_lines(bass_bot, bass_on)
        _draw_5_lines(drum_bot, drums_on)

        cv2.line(canvas, (x1 + cr.sx(24), int(treble_bot - 8 * step_h)), (x1 + cr.sx(24), drum_bot), theme.ink_secondary, max(2, cr.sx(2)), cv2.LINE_AA)

        SheetMusicView._draw_treble_clef(canvas, x1 + cr.sx(44), treble_bot, step_h, theme.ink_primary if treble_on else theme.ink_muted, cr.s)
        SheetMusicView._draw_bass_clef(canvas, x1 + cr.sx(44), bass_bot, step_h, theme.ink_primary if bass_on else theme.ink_muted, cr.s)
        pcx = x1 + cr.sx(44)
        cv2.rectangle(canvas, (pcx - cr.sx(6), int(drum_bot - 6 * step_h)), (pcx - cr.sx(2), int(drum_bot - 2 * step_h)), theme.ink_primary if drums_on else theme.ink_muted, -1)
        cv2.rectangle(canvas, (pcx + cr.sx(2), int(drum_bot - 6 * step_h)), (pcx + cr.sx(6), int(drum_bot - 2 * step_h)), theme.ink_primary if drums_on else theme.ink_muted, -1)

        ks_x = x1 + cr.sx(68)
        if song.key_fifths > 0:
            cr.draw_text(canvas, "#", ks_x, int(treble_bot - 8 * step_h), role="mono_bold", size=16, color=theme.ink_secondary, anchor="center")
            cr.draw_text(canvas, "#", ks_x, int(bass_bot - 6 * step_h), role="mono_bold", size=16, color=theme.ink_secondary, anchor="center")
        elif song.key_fifths < 0:
            for k_i, d_off in enumerate([4, 7, 3][:abs(song.key_fifths)]):
                cr.draw_text(canvas, "b", ks_x + k_i * cr.sx(7), int(treble_bot - d_off * step_h), role="sans_bold", size=14, color=theme.ink_secondary, anchor="center")

        total_win_beats = window_bars * song.beats_per_bar
        for b_rel in range(total_win_beats + 1):
            bx = int(round(mx1 + (b_rel / total_win_beats) * mw))
            is_bar = (b_rel % song.beats_per_bar == 0)
            if is_bar:
                bar_num = cur_bar + b_rel // song.beats_per_bar + 1
                if b_rel < total_win_beats:
                    cr.draw_text(canvas, f"bar {bar_num}", bx + cr.sx(5), y1 + hdr_h + cr.sx(6), role="mono", size=13, color=theme.ink_muted)
                cv2.line(canvas, (bx, int(treble_bot - 8 * step_h)), (bx, drum_bot), theme.border_strong, max(1, cr.sx(1.5)), cv2.LINE_AA)
            else:
                cr.draw_dashed_line(canvas, (bx, int(treble_bot - 8 * step_h)), (bx, drum_bot), theme.grid_subline, 1, 4, 6)

        def beat_to_x(b: float) -> int:
            return int(round(mx1 + ((b - b_start) / total_win_beats) * mw))

        visible_events = song.track_events(active_tracks, cur_bar, cur_bar + window_bars)
        beam_groups: Dict[Tuple[str, int], List[Tuple[int, int, NoteEvent]]] = {}

        for ev in visible_events:
            nx = beat_to_x(ev.start_beat)
            tr = song.tracks[ev.track]
            base_col = getattr(theme, tr.color_key)
            if focus_track is not None and ev.track != focus_track:
                base_col = blend_bgr(theme.surface_card, base_col, 0.38)

            is_active = ev.start_beat <= playhead_beat <= (ev.start_beat + ev.duration_beats + 0.08)
            is_past = ev.start_beat + ev.duration_beats < playhead_beat
            col = blend_bgr(base_col, (255, 255, 255), 0.15) if is_active else (base_col if not is_past else blend_bgr(base_col, theme.ink_secondary, 0.2))

            if ev.track == "drums":
                art = ev.articulation
                step = 1 if art == "kick" else (5 if art == "snare" else (7 if art in ("hat", "open_hat") else 9))
                ny = int(round(drum_bot - step * step_h))
                r_x, r_y = max(3, int(round(step_h * 0.95))), max(2, int(round(step_h * 0.68)))
                if art in ("hat", "open_hat", "crash"):
                    cv2.line(canvas, (nx - r_x, ny - r_y), (nx + r_x, ny + r_y), col, max(2, cr.sx(2)), cv2.LINE_AA)
                    cv2.line(canvas, (nx - r_x, ny + r_y), (nx + r_x, ny - r_y), col, max(2, cr.sx(2)), cv2.LINE_AA)
                else:
                    cv2.ellipse(canvas, (nx, ny), (r_x, r_y), -18, 0, 360, col, -1, cv2.LINE_AA)
                if is_active:
                    cv2.circle(canvas, (nx, ny), r_x + cr.sx(5), col, max(1, cr.sx(1.5)), cv2.LINE_AA)
                beam_groups.setdefault(("drums", int(ev.start_beat)), []).append((nx, ny, ev))
                continue

            step, acc = midi_to_diatonic(ev.midi, song.key_fifths)
            if tr.staff_kind == "bass":
                rel_step = step - 18
                ny = int(round(bass_bot - rel_step * step_h))
                staff_bot = bass_bot
            else:
                rel_step = step - 30
                ny = int(round(treble_bot - rel_step * step_h))
                staff_bot = treble_bot

            if rel_step < 0:
                for ls in range(-2, rel_step - 1, -2):
                    ly = int(round(staff_bot - ls * step_h))
                    cv2.line(canvas, (nx - cr.sx(10), ly), (nx + cr.sx(10), ly), theme.staff_line, 1, cv2.LINE_AA)
            elif rel_step > 8:
                for ls in range(10, rel_step + 1, 2):
                    ly = int(round(staff_bot - ls * step_h))
                    cv2.line(canvas, (nx - cr.sx(10), ly), (nx + cr.sx(10), ly), theme.staff_line, 1, cv2.LINE_AA)

            if acc in ("#", "b", "n"):
                acc_txt = acc if acc != "n" else "♮"
                cr.draw_text(canvas, acc_txt, nx - cr.sx(12), ny, role="mono_bold", size=13, color=col, anchor="center")

            r_x, r_y = max(4, int(round(step_h * 1.05))), max(3, int(round(step_h * 0.76)))
            if is_active:
                cv2.circle(canvas, (nx, ny), r_x + cr.sx(6), blend_bgr(theme.surface_card, col, 0.35), -1, cv2.LINE_AA)
            if ev.duration_beats >= 1.75:
                cv2.ellipse(canvas, (nx, ny), (r_x, r_y), -18, 0, 360, col, max(2, cr.sx(2)), cv2.LINE_AA)
            else:
                cv2.ellipse(canvas, (nx, ny), (r_x, r_y), -18, 0, 360, col, -1, cv2.LINE_AA)

            if ev.syllable:
                syl_y = int(round(treble_bot - max(10.5, rel_step + 3.8) * step_h))
                cr.draw_text(
                    canvas,
                    ev.syllable,
                    nx,
                    syl_y,
                    role="serif_italic" if not is_active else "ui_lower_bold",
                    size=17 if is_active else 15,
                    color=col if is_active else theme.ink_secondary,
                    anchor="center",
                    lowercase=True,
                )

            if ev.duration_beats < 0.75:
                beam_groups.setdefault((ev.track, int(ev.start_beat)), []).append((nx, ny, ev))
            else:
                stem_x = nx + r_x - 1
                stem_top = ny - int(round(4.6 * step_h))
                cv2.line(canvas, (stem_x, ny), (stem_x, stem_top), col, max(1, cr.sx(1.5)), cv2.LINE_AA)

        for (tk_id, _bt), items in beam_groups.items():
            by_x: Dict[int, Tuple[int, NoteEvent]] = {}
            for nx, ny, ev in items:
                if nx not in by_x or ny < by_x[nx][0]:
                    by_x[nx] = (ny, ev)
            sorted_x = sorted(by_x.items())
            tr = song.tracks[tk_id]
            col = getattr(theme, tr.color_key)
            if focus_track is not None and tk_id != focus_track:
                col = blend_bgr(theme.surface_card, col, 0.38)
            r_x = max(3, int(round(step_h * 0.95)))
            top_y = min(ny for _, (ny, _) in sorted_x) - int(round(4.4 * step_h))
            for nx, (ny, _) in sorted_x:
                sx = nx + r_x - 1
                cv2.line(canvas, (sx, ny), (sx, top_y), col, max(1, cr.sx(1.5)), cv2.LINE_AA)
            if len(sorted_x) >= 2:
                x_first = sorted_x[0][0] + r_x - 1
                x_last = sorted_x[-1][0] + r_x - 1
                beam_t = max(2, cr.sx(3.2))
                cv2.line(canvas, (x_first, top_y), (x_last, top_y), col, beam_t, cv2.LINE_AA)
                for k in range(len(sorted_x) - 1):
                    nx0, (_, ev0) = sorted_x[k]
                    nx1, (_, ev1) = sorted_x[k + 1]
                    if ev0.duration_beats <= 0.30 and ev1.duration_beats <= 0.30:
                        cv2.line(canvas, (nx0 + r_x - 1, top_y + cr.sx(5)), (nx1 + r_x - 1, top_y + cr.sx(5)), col, beam_t, cv2.LINE_AA)

        if b_start <= playhead_beat <= b_end:
            px = beat_to_x(playhead_beat)
            cv2.line(canvas, (px, int(treble_bot - 9.5 * step_h)), (px, drum_bot + cr.sx(8)), theme.playhead, max(2, cr.sx(2.2)), cv2.LINE_AA)
            cv2.circle(canvas, (px, int(treble_bot - 9.5 * step_h)), cr.sx(5), theme.playhead, -1, cv2.LINE_AA)


class DAWBricksView:
    """
    FL Studio-inspired Warm Editorial Piano Roll & Drum Bricks View:
      * Synchronized bar window with SheetMusicView
      * Multi-lane pitch grid + drum step lane + velocity stems at the bottom
      * Rounded tactile bricks with trigger flash & syllable badges!
    """

    @staticmethod
    def draw(
        cr: CanvasRenderer,
        canvas: np.ndarray,
        rect: Tuple[int, int, int, int],
        song: SongSpec,
        active_tracks: Sequence[str],
        playhead_beat: float,
        window_bars: int = 2,
        focus_track: Optional[str] = None,
    ) -> None:
        x1, y1, x2, y2 = rect
        theme = cr.theme
        cr.draw_card(canvas, x1, y1, x2, y2, radius=cr.sx(18))

        hdr_h = cr.sx(44)
        cr.draw_text(canvas, "daw piano roll · fl bricks", x1 + cr.sx(20), y1 + cr.sx(13), role="ui_lower_bold", size=18, color=theme.ink_primary, lowercase=True)
        cr.draw_text(canvas, "pitch × time × velocity", x2 - cr.sx(20), y1 + cr.sx(15), role="mono", size=14, color=theme.ink_muted, anchor="tr", lowercase=True)
        cv2.line(canvas, (x1 + cr.sx(16), y1 + hdr_h), (x2 - cr.sx(16), y1 + hdr_h), theme.border_subtle, 1, cv2.LINE_AA)

        cur_bar = max(0, min(song.bars - window_bars, int(playhead_beat // song.beats_per_bar) - (1 if window_bars >= 4 else 0)))
        if playhead_beat < 0:
            cur_bar = 0
        b_start = cur_bar * song.beats_per_bar
        total_win_beats = window_bars * song.beats_per_bar
        b_end = b_start + total_win_beats

        gx1 = x1 + cr.sx(18)
        kx2 = x1 + cr.sx(76)
        px2 = x2 - cr.sx(20)
        pw = max(40, px2 - kx2)

        py1 = y1 + hdr_h + cr.sx(14)
        vel_h = cr.sx(58)
        drum_h = cr.sx(94)
        vel_y2 = y2 - cr.sx(14)
        vel_y1 = vel_y2 - vel_h
        drum_y2 = vel_y1 - cr.sx(10)
        drum_y1 = drum_y2 - drum_h
        roll_y1 = py1
        roll_y2 = drum_y1 - cr.sx(12)

        m_lo, m_hi = 35, 81
        m_span = m_hi - m_lo + 1
        row_h = (roll_y2 - roll_y1) / m_span

        for m in range(m_lo, m_hi + 1):
            ry_top = int(round(roll_y2 - (m - m_lo + 1) * row_h))
            ry_bot = int(round(roll_y2 - (m - m_lo) * row_h))
            is_black = (m % 12) in (1, 3, 6, 8, 10)
            row_col = theme.surface_alt if is_black else theme.surface_card
            cv2.rectangle(canvas, (kx2, ry_top), (px2, ry_bot), row_col, -1)
            cv2.line(canvas, (kx2, ry_bot), (px2, ry_bot), theme.grid_subline, 1)
            key_col = theme.ink_secondary if is_black else theme.surface_card
            cv2.rectangle(canvas, (gx1, ry_top), (kx2 - cr.sx(4), max(ry_top + 1, ry_bot - 1)), key_col, -1)
            if m % 12 == 0:
                cr.draw_text(canvas, midi_to_name(m), gx1 + cr.sx(6), (ry_top + ry_bot) // 2, role="mono", size=11, color=theme.ink_muted, anchor="ml")

        cv2.rectangle(canvas, (kx2, drum_y1), (px2, drum_y2), theme.surface_alt, -1)
        cv2.rectangle(canvas, (kx2, drum_y1), (px2, drum_y2), theme.border_subtle, 1)
        drum_lanes = [("crash", 0), ("hats", 1), ("snare/tom", 2), ("kick", 3)]
        lane_h = (drum_y2 - drum_y1) / 4.0
        for lbl, idx in drum_lanes:
            ly = int(round(drum_y1 + (idx + 0.5) * lane_h))
            cr.draw_text(canvas, lbl, kx2 - cr.sx(8), ly, role="mono", size=12, color=theme.ink_muted, anchor="mr", lowercase=True)
            if idx > 0:
                cv2.line(canvas, (kx2, int(drum_y1 + idx * lane_h)), (px2, int(drum_y1 + idx * lane_h)), theme.grid_subline, 1)

        cv2.rectangle(canvas, (kx2, vel_y1), (px2, vel_y2), theme.surface_card, -1)
        cv2.rectangle(canvas, (kx2, vel_y1), (px2, vel_y2), theme.border_subtle, 1)
        cr.draw_text(canvas, "vel", kx2 - cr.sx(8), (vel_y1 + vel_y2) // 2, role="mono", size=12, color=theme.ink_muted, anchor="mr", lowercase=True)

        for step_i in range(total_win_beats * 4 + 1):
            bx = int(round(kx2 + (step_i / (total_win_beats * 4)) * pw))
            if step_i % (song.beats_per_bar * 4) == 0:
                col_g, th_g = theme.border_strong, max(1, cr.sx(1.5))
            elif step_i % 4 == 0:
                col_g, th_g = theme.grid_line, 1
            else:
                col_g, th_g = theme.grid_subline, 1
            cv2.line(canvas, (bx, roll_y1), (bx, vel_y2), col_g, th_g)

        def beat_to_x(b: float) -> int:
            return int(round(kx2 + ((b - b_start) / total_win_beats) * pw))

        visible_events = song.track_events(active_tracks, cur_bar, cur_bar + window_bars)
        for ev in visible_events:
            tr = song.tracks[ev.track]
            col = getattr(theme, tr.color_key)
            if focus_track is not None and ev.track != focus_track:
                col = blend_bgr(theme.surface_card, col, 0.34)
            bx1 = beat_to_x(ev.start_beat)
            bx2 = max(bx1 + cr.sx(7), beat_to_x(ev.start_beat + ev.duration_beats))
            is_active = ev.start_beat <= playhead_beat <= (ev.start_beat + ev.duration_beats + 0.04)

            if ev.track == "drums":
                art = ev.articulation
                lane = 3 if art == "kick" else (2 if art in ("snare", "tom") else (1 if art in ("hat", "open_hat") else 0))
                by1 = int(round(drum_y1 + lane * lane_h + cr.sx(3)))
                by2 = int(round(drum_y1 + (lane + 1) * lane_h - cr.sx(3)))
            else:
                m_c = max(m_lo, min(m_hi, ev.midi))
                by1 = int(round(roll_y2 - (m_c - m_lo + 1) * row_h - cr.sx(1)))
                by2 = int(round(roll_y2 - (m_c - m_lo) * row_h + cr.sx(1)))
                if by2 - by1 < cr.sx(7):
                    mid_y = (by1 + by2) // 2
                    by1, by2 = mid_y - cr.sx(4), mid_y + cr.sx(4)

            fill_c = blend_bgr(col, (255, 255, 255), 0.25 if is_active else 0.06)
            bd_c = theme.ink_primary if is_active else blend_bgr(col, theme.ink_primary, 0.25)
            cr.draw_round_rect(canvas, bx1, by1, bx2, by2, cr.sx(4), fill_color=fill_c, border_color=bd_c, border_w=max(1, cr.sx(2 if is_active else 1)))
            if is_active and ev.syllable:
                sy_txt = max(roll_y1 + cr.sx(2), by1 - cr.sx(16))
                cr.draw_text(canvas, ev.syllable, bx1 + cr.sx(4), sy_txt, role="ui_lower_bold", size=13, color=col, lowercase=True)

            vh = int(round(ev.velocity * (vel_h - cr.sx(8))))
            vx = bx1 + cr.sx(2)
            cv2.line(canvas, (vx, vel_y2 - 2), (vx, vel_y2 - 2 - vh), col, max(2, cr.sx(2.5)), cv2.LINE_AA)
            cv2.circle(canvas, (vx, vel_y2 - 2 - vh), cr.sx(3), bd_c, -1, cv2.LINE_AA)

        if b_start <= playhead_beat <= b_end:
            px = beat_to_x(playhead_beat)
            cv2.line(canvas, (px, roll_y1 - cr.sx(4)), (px, vel_y2 + cr.sx(4)), theme.playhead, max(2, cr.sx(2.2)), cv2.LINE_AA)
            cv2.circle(canvas, (px, roll_y1 - cr.sx(4)), cr.sx(5), theme.playhead, -1, cv2.LINE_AA)


# ==============================================================================
# 8. SPATIAL 360° RADAR STAGE & REAL-TIME BIQUAD EQ VIEW
# ==============================================================================

class Spatial360View:
    """Visualizes 360-degree binaural azimuth positioning, ITD/ILD math & stereo bloom."""

    @staticmethod
    def draw(
        cr: CanvasRenderer,
        canvas: np.ndarray,
        song: SongSpec,
        stage_progress: float,
        t_sec: float,
        audio_rms: Dict[str, float],
    ) -> None:
        theme = cr.theme
        width_scale = Motion.ease_in_out_cubic(Motion.clamp(stage_progress * 1.45 - 0.12))

        left_card = (cr.sx(56), cr.sx(128), cr.sx(1080), cr.h - cr.sx(90))
        right_card = (cr.sx(1108), cr.sx(128), cr.w - cr.sx(56), cr.h - cr.sx(90))
        cr.draw_card(canvas, *left_card)
        cr.draw_card(canvas, *right_card)

        cx = (left_card[0] + left_card[2]) // 2
        cy = (left_card[1] + left_card[3]) // 2 + cr.sx(14)
        max_r = cr.sx(285)

        cr.draw_text(canvas, "360° binaural stage · moving sound out of flat mono", left_card[0] + cr.sx(28), left_card[1] + cr.sx(22), role="ui_lower_bold", size=22, color=theme.ink_primary, lowercase=True)
        mode_lbl = "flat mono center (width 0%)" if width_scale < 0.15 else ("blooming stereo..." if width_scale < 0.9 else "full 360° surround stage (100%)")
        cr.draw_pill(canvas, mode_lbl, left_card[2] - cr.sx(28), left_card[1] + cr.sx(18), theme.spatial, size=16, filled=(width_scale > 0.85), anchor="tr")

        for frac, d_lbl in [(0.38, "close"), (0.68, "mid"), (0.98, "room")]:
            r_ring = int(max_r * frac)
            cv2.circle(canvas, (cx, cy), r_ring, theme.grid_line, 1, cv2.LINE_AA)
            cr.draw_text(canvas, d_lbl, cx, cy - r_ring + cr.sx(6), role="mono", size=12, color=theme.ink_muted, anchor="tc", lowercase=True)

        for deg_lbl, ang_d in [("front 0°", 0), ("+90° R", 90), ("rear 180°", 180), ("-90° L", -90)]:
            rad = math.radians(ang_d)
            ex = int(cx + max_r * math.sin(rad))
            ey = int(cy - max_r * math.cos(rad))
            cr.draw_dashed_line(canvas, (cx, cy), (ex, ey), theme.grid_subline, 1, 6, 6)
            lx = int(cx + (max_r + cr.sx(26)) * math.sin(rad))
            ly = int(cy - (max_r + cr.sx(22)) * math.cos(rad))
            cr.draw_text(canvas, deg_lbl, lx, ly, role="mono", size=13, color=theme.ink_muted, anchor="center", lowercase=True)

        cv2.circle(canvas, (cx, cy), cr.sx(24), theme.surface_alt, -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), cr.sx(24), theme.ink_primary, max(2, cr.sx(2)), cv2.LINE_AA)
        cv2.line(canvas, (cx, cy - cr.sx(24)), (cx, cy - cr.sx(33)), theme.ink_primary, max(2, cr.sx(2)), cv2.LINE_AA)
        cr.draw_text(canvas, "you", cx, cy, role="mono_bold", size=13, color=theme.ink_primary, anchor="center", lowercase=True)

        nodes = [
            ("drums (kit)", "drums", -28.0 * width_scale, 1.15, getattr(theme, "drums")),
            ("drums (hats)", "drums", 34.0 * width_scale, 1.18, getattr(theme, "drums")),
            ("bass anchor", "bass", -6.0 * width_scale, 0.92, getattr(theme, "bass")),
            ("guitar L (lead)", "guitars", -56.0 * width_scale, 1.32, getattr(theme, "guitars")),
            ("guitar R (3rds)", "guitars", 56.0 * width_scale, 1.32, getattr(theme, "guitars")),
            ("vocal flute", "vocal_flute", (12.0 * math.sin(t_sec * 1.1) + 8.0) * width_scale, 0.85, getattr(theme, "vocal_flute")),
        ]
        amb_ang = (t_sec * 42.0) % 360.0 - 180.0
        if width_scale > 0.25:
            nodes.append(("early reflections", "drums", amb_ang, 1.85, theme.spatial))

        for lbl, tid, az, dist, col in nodes:
            rad = math.radians(az)
            rr = max_r * min(0.95, 0.28 + dist * 0.34)
            nx = int(round(cx + rr * math.sin(rad)))
            ny = int(round(cy - rr * math.cos(rad)))
            energy = audio_rms.get(tid, 0.25)
            pulse_r = int(cr.sx(15 + energy * 18))
            cr.draw_dashed_line(canvas, (cx, cy), (nx, ny), blend_bgr(theme.surface_card, col, 0.45), 1, 5, 5)
            cv2.circle(canvas, (nx, ny), pulse_r, blend_bgr(theme.surface_card, col, 0.28), -1, cv2.LINE_AA)
            cv2.circle(canvas, (nx, ny), cr.sx(11), col, -1, cv2.LINE_AA)
            cv2.circle(canvas, (nx, ny), cr.sx(11), theme.ink_primary, max(1, cr.sx(1.5)), cv2.LINE_AA)
            cr.draw_text(canvas, lbl, nx, ny + cr.sx(22), role="ui_lower_bold", size=14, color=theme.ink_primary, anchor="center", lowercase=True)

        rx1, ry1, rx2, ry2 = right_card
        cr.draw_text(canvas, "why flat mono feels claustrophobic", rx1 + cr.sx(28), ry1 + cr.sx(22), role="serif", size=34, color=theme.ink_primary, lowercase=True)
        cr.draw_wrapped_text(
            canvas,
            "our brains locate sound in 360° using microsecond arrival delays (ITD) & ear-shadow filtering (ILD).",
            rx1 + cr.sx(28), ry1 + cr.sx(68), max_width=(rx2 - rx1) - cr.sx(56), line_height=cr.sx(25),
            role="sans", size=18, color=theme.ink_secondary, lowercase=True
        )
        gx1, gy1, gx2, gy2 = rx1 + cr.sx(32), ry1 + cr.sx(145), rx2 - cr.sx(32), ry1 + cr.sx(385)
        cr.draw_round_rect(canvas, gx1, gy1, gx2, gy2, cr.sx(14), fill_color=theme.surface_alt, border_color=theme.border_subtle)
        cr.draw_text(canvas, "woodworth spherical head delay · ITD(θ)", gx1 + cr.sx(18), gy1 + cr.sx(14), role="mono_bold", size=15, color=theme.spatial, lowercase=True)
        az_grid = np.linspace(-180, 180, 160)
        itd_vals = [Spatial360Processor.compute_itd_ild(a)[0] for a in az_grid]
        xs = gx1 + cr.sx(24) + ((az_grid + 180.0) / 360.0) * (gx2 - gx1 - cr.sx(48))
        mid_gy = (gy1 + gy2) // 2 + cr.sx(12)
        ys = mid_gy - (np.array(itd_vals) / 0.72) * cr.sx(78)
        cv2.line(canvas, (gx1 + cr.sx(20), mid_gy), (gx2 - cr.sx(20), mid_gy), theme.border_strong, 1, cv2.LINE_AA)
        cv2.polylines(canvas, [np.column_stack([xs, ys]).astype(np.int32)], False, theme.spatial, max(2, cr.sx(3)), cv2.LINE_AA)
        for tag, az_t, c_t in [("L gtr", -56.0 * width_scale, theme.guitars), ("R gtr", 56.0 * width_scale, theme.guitars)]:
            itd_t, _, _ = Spatial360Processor.compute_itd_ild(az_t)
            px = int(gx1 + cr.sx(24) + ((az_t + 180.0) / 360.0) * (gx2 - gx1 - cr.sx(48)))
            py = int(mid_gy - (itd_t / 0.72) * cr.sx(78))
            cv2.circle(canvas, (px, py), cr.sx(7), c_t, -1, cv2.LINE_AA)
            cr.draw_text(canvas, f"{tag}: {itd_t:+.2f} ms", px, py - cr.sx(18), role="mono_bold", size=13, color=c_t, anchor="center")

        y_box = gy2 + cr.sx(26)
        rows = [
            ("twin guitars (±56°)", f"ITD ±{abs(Spatial360Processor.compute_itd_ild(56*width_scale)[0]):.2f} ms + far-ear head shadow", theme.guitars),
            ("bass & kick (0°)", "centered for maximum mono club & phone punch", theme.bass),
            ("vocal flute (center-sway)", "gentle ±12° organic motion + early room air", theme.vocal_flute),
        ]
        for idx, (ttl, desc, col) in enumerate(rows):
            by1 = y_box + idx * cr.sx(82)
            cr.draw_round_rect(canvas, rx1 + cr.sx(32), by1, rx2 - cr.sx(32), by1 + cr.sx(68), cr.sx(12), fill_color=theme.surface_alt, border_color=blend_bgr(theme.border_subtle, col, 0.35))
            cr.draw_text(canvas, ttl, rx1 + cr.sx(50), by1 + cr.sx(12), role="ui_lower_bold", size=17, color=col, lowercase=True)
            cr.draw_text(canvas, desc, rx1 + cr.sx(50), by1 + cr.sx(38), role="sans", size=15, color=theme.ink_secondary, lowercase=True)


class BiquadEQView:
    """Visualizes real 4-track Surgical Biquad EQ transfer curves + Master Bus Polish."""

    @staticmethod
    def draw(
        cr: CanvasRenderer,
        canvas: np.ndarray,
        song: SongSpec,
        stage_progress: float,
        raw_spectrum: np.ndarray,
        eq_spectrum: np.ndarray,
    ) -> None:
        theme = cr.theme
        morph = Motion.ease_in_out_cubic(Motion.clamp(stage_progress * 1.4 - 0.15))

        t_order = ["drums", "bass", "guitars", "vocal_flute"]
        gx0, gy0 = cr.sx(56), cr.sx(126)
        gap = cr.sx(22)
        card_w = (cr.w - cr.sx(112) - gap) // 2
        card_h = cr.sx(270)
        freqs = np.logspace(np.log10(25.0), np.log10(16000.0), 160)

        for idx, tid in enumerate(t_order):
            tr = song.tracks[tid]
            col = getattr(theme, tr.color_key)
            r_idx, c_idx = divmod(idx, 2)
            cx1 = gx0 + c_idx * (card_w + gap)
            cy1 = gy0 + r_idx * (card_h + gap)
            cx2, cy2 = cx1 + card_w, cy1 + card_h
            cr.draw_card(canvas, cx1, cy1, cx2, cy2)

            cr.draw_text(canvas, tr.label, cx1 + cr.sx(22), cy1 + cr.sx(16), role="ui_lower_bold", size=19, color=col, lowercase=True)
            px1, py1, px2, py2 = cx1 + cr.sx(22), cy1 + cr.sx(52), cx2 - cr.sx(22), cy2 - cr.sx(44)
            cr.draw_round_rect(canvas, px1, py1, px2, py2, cr.sx(10), fill_color=theme.surface_alt, border_color=theme.border_subtle)
            zero_y = (py1 + py2) // 2
            cv2.line(canvas, (px1 + cr.sx(6), zero_y), (px2 - cr.sx(6), zero_y), theme.border_strong, 1, cv2.LINE_AA)

            for f_mk in [50, 100, 250, 1000, 4000, 10000]:
                fx = int(round(px1 + cr.sx(12) + (math.log10(f_mk / 25.0) / math.log10(16000.0 / 25.0)) * (px2 - px1 - cr.sx(24))))
                cv2.line(canvas, (fx, py1 + 4), (fx, py2 - 4), theme.grid_subline, 1)
                lbl_f = f"{f_mk//1000}k" if f_mk >= 1000 else f"{f_mk}"
                cr.draw_text(canvas, lbl_f, fx, py2 + cr.sx(14), role="mono", size=11, color=theme.ink_muted, anchor="center")

            db_curve = BiquadEQ.curve_db(tr.eq_bands, freqs, 44100) * morph
            xs = px1 + cr.sx(12) + (np.log10(freqs / 25.0) / np.log10(16000.0 / 25.0)) * (px2 - px1 - cr.sx(24))
            ys = np.clip(zero_y - (db_curve / 10.0) * (py2 - py1) * 0.44, py1 + 4, py2 - 4)
            pts = np.column_stack([xs, ys]).astype(np.int32)
            poly = np.vstack([pts, [[int(xs[-1]), zero_y]], [[int(xs[0]), zero_y]]]).astype(np.int32)
            ov = canvas.copy()
            cv2.fillPoly(ov, [poly], blend_bgr(theme.surface_alt, col, 0.26))
            cv2.addWeighted(ov, 0.65, canvas, 0.35, 0, canvas)
            cv2.polylines(canvas, [pts], False, col, max(2, cr.sx(2.8)), cv2.LINE_AA)

            tags = "  ·  ".join(b.label for b in tr.eq_bands if b.label)
            cr.draw_text(canvas, tags, cx1 + cr.sx(24), cy1 + cr.sx(56), role="mono", size=12, color=theme.ink_secondary, lowercase=True)

        by1 = gy0 + 2 * (card_h + gap)
        by2 = cr.h - cr.sx(76)
        bx1, bx2 = gx0, cr.w - cr.sx(56)
        cr.draw_card(canvas, bx1, by1, bx2, by2)
        cr.draw_text(canvas, "master bus polish · sculpting room for every layer", bx1 + cr.sx(24), by1 + cr.sx(16), role="ui_lower_bold", size=20, color=theme.ink_primary, lowercase=True)
        pill_txt = "bypass (raw mud)" if morph < 0.3 else "master eq + m/s width + tape glue active"
        cr.draw_pill(canvas, pill_txt, bx2 - cr.sx(24), by1 + cr.sx(14), theme.master, size=15, filled=(morph >= 0.3), anchor="tr")

        sx1, sy1, sx2, sy2 = bx1 + cr.sx(24), by1 + cr.sx(56), bx2 - cr.sx(24), by2 - cr.sx(22)
        cr.draw_round_rect(canvas, sx1, sy1, sx2, sy2, cr.sx(12), fill_color=theme.surface_alt, border_color=theme.border_subtle)
        n_bins = len(raw_spectrum)
        xs_s = np.linspace(sx1 + cr.sx(16), sx2 - cr.sx(16), n_bins)
        blend_spec = raw_spectrum * (1.0 - morph) + eq_spectrum * morph
        ys_raw = sy2 - cr.sx(10) - raw_spectrum * (sy2 - sy1 - cr.sx(26))
        ys_cur = sy2 - cr.sx(10) - blend_spec * (sy2 - sy1 - cr.sx(26))
        cr.draw_dashed_line(canvas, (sx1 + cr.sx(14), sy2 - cr.sx(10)), (sx2 - cr.sx(14), sy2 - cr.sx(10)), theme.border_strong, 1, 6, 6)
        cv2.polylines(canvas, [np.column_stack([xs_s, ys_raw]).astype(np.int32)], False, theme.ink_muted, 1, cv2.LINE_AA)
        cv2.polylines(canvas, [np.column_stack([xs_s, ys_cur]).astype(np.int32)], False, theme.drums if morph > 0.3 else theme.ink_secondary, max(2, cr.sx(3)), cv2.LINE_AA)
        cr.draw_text(canvas, "dashed: un-eq'd raw clash  |  solid: sculpted master mix", sx1 + cr.sx(18), sy1 + cr.sx(10), role="mono", size=13, color=theme.ink_muted, lowercase=True)


# ==============================================================================
# 9. SPOTLIGHT EXPLAINER SLIDES ("BOB ROSS HUMAN THINKING")
# ==============================================================================

class SpotlightCardView:
    """
    Independent slide shown BEFORE adding each new piece to the main split-screen:
      * Explains WHAT the piece is and WHY we're adding it in warm human language
      * Animates a radical math/physics visualization live while previewing that stem!
      * Shows the musical DNA preview bar at the bottom before dropping into the song.
    """

    @staticmethod
    def draw(
        cr: CanvasRenderer,
        canvas: np.ndarray,
        song: SongSpec,
        track_id: str,
        step_num: int,
        local_t: float,
        playhead_beat: float,
        preview_wave: np.ndarray,
    ) -> None:
        theme = cr.theme
        tr = song.tracks[track_id]
        col = getattr(theme, tr.color_key)

        pop = Motion.ease_out_expo(Motion.clamp(local_t / 0.55))
        slide_dy = int(round((1.0 - pop) * cr.sx(26)))

        left_rect = (cr.sx(60), cr.sx(128) + slide_dy, cr.sx(990), cr.h - cr.sx(90) + slide_dy)
        right_rect = (cr.sx(1020), cr.sx(128) + slide_dy, cr.w - cr.sx(60), cr.h - cr.sx(90) + slide_dy)
        cr.draw_card(canvas, *left_rect)
        cr.draw_card(canvas, *right_rect)

        lx1, ly1, lx2, ly2 = left_rect
        cr.draw_pill(canvas, tr.role_tag, lx1 + cr.sx(34), ly1 + cr.sx(32), col, size=18, filled=True)
        max_w_left = (lx2 - lx1) - cr.sx(68)
        next_y = cr.draw_wrapped_text(
            canvas, tr.bob_headline, lx1 + cr.sx(34), ly1 + cr.sx(88),
            max_width=max_w_left, line_height=cr.sx(54), role="serif", size=48, color=theme.ink_primary, lowercase=True
        )
        cr.draw_wrapped_text(
            canvas, tr.bob_thought, lx1 + cr.sx(34), next_y + cr.sx(18),
            max_width=max_w_left, line_height=cr.sx(34), role="sans", size=22, color=theme.ink_secondary, lowercase=True
        )

        wy1, wy2 = ly2 - cr.sx(188), ly2 - cr.sx(44)
        wx1, wx2 = lx1 + cr.sx(34), lx2 - cr.sx(34)
        cr.draw_round_rect(canvas, wx1, wy1, wx2, wy2, cr.sx(14), fill_color=theme.surface_alt, border_color=blend_bgr(theme.border_subtle, col, 0.4))
        cr.draw_text(canvas, f"solo preview · {tr.label}", wx1 + cr.sx(16), wy1 + cr.sx(12), role="mono_bold", size=14, color=col, lowercase=True)
        w_mid = (wy1 + wy2) // 2 + cr.sx(10)
        cv2.line(canvas, (wx1 + cr.sx(14), w_mid), (wx2 - cr.sx(14), w_mid), theme.grid_line, 1)
        if len(preview_wave) > 4:
            xs = np.linspace(wx1 + cr.sx(16), wx2 - cr.sx(16), len(preview_wave))
            ys = w_mid - preview_wave * cr.sx(46)
            cv2.polylines(canvas, [np.column_stack([xs, ys]).astype(np.int32)], False, col, max(2, cr.sx(2.5)), cv2.LINE_AA)

        rx1, ry1, rx2, ry2 = right_rect
        cr.draw_text(canvas, "the math & physics under the hood", rx1 + cr.sx(30), ry1 + cr.sx(24), role="ui_lower_bold", size=21, color=theme.ink_primary, lowercase=True)
        mc_next = cr.draw_wrapped_text(
            canvas, tr.math_concept, rx1 + cr.sx(30), ry1 + cr.sx(56),
            max_width=(rx2 - rx1) - cr.sx(60), line_height=cr.sx(20), role="mono", size=14, color=theme.ink_muted, lowercase=True
        )
        viz_rect = (rx1 + cr.sx(28), max(ry1 + cr.sx(104), mc_next + cr.sx(8)), rx2 - cr.sx(28), ry2 - cr.sx(210))
        cr.draw_round_rect(canvas, *viz_rect, cr.sx(16), fill_color=theme.surface_alt, border_color=theme.border_subtle)

        if tr.math_mode == "gallop_clock":
            HarmonicMathViz.draw_gallop_clock(
                cr, canvas,
                (viz_rect[0] + viz_rect[2]) // 2,
                (viz_rect[1] + viz_rect[3]) // 2,
                cr.sx(142),
                playhead_beat % 1.0,
                col,
            )
        elif tr.math_mode == "harmonic_waves":
            HarmonicMathViz.draw_harmonic_waves(cr, canvas, *viz_rect, local_t, col, theme.drums)
        elif tr.math_mode == "vibrating_string":
            HarmonicMathViz.draw_vibrating_string(cr, canvas, *viz_rect, local_t, col)
        else:
            active_syl = "oh"
            for ev in song.track_events([track_id], 0, 4):
                if ev.start_beat <= (playhead_beat % 16.0) <= ev.start_beat + ev.duration_beats + 0.3:
                    active_syl = ev.syllable or "oh"
                    break
            HarmonicMathViz.draw_formant_vowels(cr, canvas, *viz_rect, local_t, active_syl, col)

        bx1, by1, bx2, by2 = rx1 + cr.sx(28), ry2 - cr.sx(186), rx2 - cr.sx(28), ry2 - cr.sx(34)
        cr.draw_round_rect(canvas, bx1, by1, bx2, by2, cr.sx(14), fill_color=theme.surface_card, border_color=theme.border_subtle)
        cr.draw_text(canvas, "placement & tone recipe", bx1 + cr.sx(18), by1 + cr.sx(14), role="ui_lower_bold", size=16, color=theme.ink_primary, lowercase=True)
        cr.draw_text(canvas, f"360° azimuth: {tr.az_deg:+.0f}°   ·   spread: {tr.width_deg:.0f}°", bx1 + cr.sx(18), by1 + cr.sx(46), role="mono", size=14, color=col, lowercase=True)
        eq_str = "  |  ".join(b.label for b in tr.eq_bands if b.label)[:68]
        cr.draw_text(canvas, f"eq: {eq_str}", bx1 + cr.sx(18), by1 + cr.sx(78), role="mono", size=13, color=theme.ink_secondary, lowercase=True)
        cr.draw_text(canvas, "next -> dropping into the split-screen canvas", bx1 + cr.sx(18), by1 + cr.sx(112), role="serif_italic", size=20, color=theme.ink_muted, lowercase=True)


# ==============================================================================
# 10. FULL VIDEO TIMELINE DIRECTOR (BOB ROSS SONG BUILDER)
# ==============================================================================

@dataclass
class TimelineSegment:
    kind: str               # "intro", "spotlight", "split_build", "spatial_360", "eq_master", "finale"
    title: str
    subtitle: str
    t_start: float
    t_end: float
    active_tracks: List[str]
    focus_track: Optional[str] = None
    bar_start: int = 0
    bar_end: int = 4
    audio_start_sample: int = 0
    audio_data: Optional[np.ndarray] = None
    stems_map: Optional[Dict[str, np.ndarray]] = None


class SongBuildDirector:
    """
    Orchestrates an entire engaging Bob-Ross-style song construction video:
      1. Editorial Intro Title Card (clean cream paper + song math DNA)
      2. For each layer (Drums -> Bass -> Twin Guitars -> Vocal Flute):
         a) Independent Spotlight Slide explaining WHAT & WHY + solo audio preview
         b) Vertical Split-Screen (Sheet Music | FL Bricks) adding the layer live!
      3. 360° Spatialization Stage (mono -> full 360 binaural bloom, audible & visual!)
      4. Surgical Biquad EQ + Master Polish Stage (raw vs sculpted mix, audible & visual!)
      5. Full Song Finale on Split-Screen playing every bar start-to-finish!
    """

    def __init__(self, song: SongSpec, theme: Theme, width: int = 1920, height: int = 1080, fps: int = 30, fs: int = 44100):
        self.song = song
        self.theme = theme
        self.width = width
        self.height = height
        self.fps = fps
        self.fs = fs
        self.fonts = GoogleFontManager()
        self.cr = CanvasRenderer(width, height, theme, self.fonts)
        self.synth = SynthEngine(fs=fs)
        self.segments: List[TimelineSegment] = []
        self.master_audio: np.ndarray = np.zeros((0, 2), dtype=np.float64)

    def _build_timeline_and_audio(self) -> None:
        song = self.song
        fs = self.fs
        layer_order = ["drums", "bass", "guitars", "vocal_flute"]

        stems_polished = self.synth.render_track_stems(song, layer_order, 0, song.bars, spatialize_360=True, apply_eq=True, width_scale=1.0)
        stems_mono_raw = self.synth.render_track_stems(song, layer_order, 0, song.bars, spatialize_360=False, apply_eq=False, width_scale=0.0)
        stems_spatial_only = self.synth.render_track_stems(song, layer_order, 0, song.bars, spatialize_360=True, apply_eq=False, width_scale=1.0)

        def slice_mix(stems: Dict[str, np.ndarray], tids: Sequence[str], b0: int, b1: int, polish: bool = True) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
            s0 = int(round(b0 * song.bar_sec * fs))
            s1 = int(round(b1 * song.bar_sec * fs))
            sub_stems = {}
            mix = np.zeros((s1 - s0, 2), dtype=np.float64)
            for tid in tids:
                st = stems[tid]
                chunk = st[s0:min(s1, len(st))]
                pad = np.zeros((s1 - s0, 2), dtype=np.float64)
                pad[:len(chunk)] = chunk
                sub_stems[tid] = pad
                mix += pad
            mix = SynthEngine.master_bus(mix, polish=polish, fs=fs)
            fade = min(int(0.018 * fs), len(mix) // 6)
            if fade > 2:
                mix[:fade] *= np.linspace(0.0, 1.0, fade)[:, None]
                mix[-fade:] *= np.linspace(1.0, 0.0, fade)[:, None]
            return mix, sub_stems

        segs: List[TimelineSegment] = []
        t_cur = 0.0

        intro_dur = 3.2
        intro_audio, _ = slice_mix(stems_polished, ["guitars"], 0, 1, polish=True)
        n_intro = int(round(intro_dur * fs))
        intro_bed = np.zeros((n_intro, 2), dtype=np.float64)
        take = min(n_intro, len(intro_audio))
        intro_bed[:take] = intro_audio[:take] * 0.25
        intro_bed *= np.linspace(0.0, 1.0, n_intro)[:, None] * np.linspace(1.0, 0.0, n_intro)[:, None]
        segs.append(TimelineSegment("intro", song.title, song.subtitle, t_cur, t_cur + intro_dur, [], None, 0, 2, 0, intro_bed))
        t_cur += intro_dur

        built: List[str] = []
        for idx, tid in enumerate(layer_order):
            tr = song.tracks[tid]
            built.append(tid)

            spot_b0, spot_b1 = (2, 4) if tid == "vocal_flute" else (0, 2)
            spot_audio, spot_stems = slice_mix(stems_polished, [tid], spot_b0, spot_b1, polish=True)
            spot_dur = len(spot_audio) / fs
            segs.append(TimelineSegment(
                "spotlight", tr.label, tr.role_tag, t_cur, t_cur + spot_dur,
                [tid], tid, spot_b0, spot_b1, 0, spot_audio, spot_stems
            ))
            t_cur += spot_dur

            bld_b0, bld_b1 = (0, 4)
            bld_audio, bld_stems = slice_mix(stems_polished, built, bld_b0, bld_b1, polish=True)
            bld_dur = len(bld_audio) / fs
            segs.append(TimelineSegment(
                "split_build",
                f"layer {idx+1}/4 added · {tr.label}",
                "sheet music  vs  daw bricks",
                t_cur, t_cur + bld_dur,
                list(built), tid, bld_b0, bld_b1, 0, bld_audio, bld_stems
            ))
            t_cur += bld_dur

        b_sp0 = min(8, max(0, song.bars - 4))
        b_sp1 = min(song.bars, b_sp0 + 4)
        mix_mono, _ = slice_mix(stems_mono_raw, layer_order, b_sp0, b_sp1, polish=False)
        mix_360, sp_stems = slice_mix(stems_spatial_only, layer_order, b_sp0, b_sp1, polish=False)
        n_sp = len(mix_mono)
        ramp = np.clip((np.linspace(0, 1, n_sp) - 0.15) / 0.55, 0.0, 1.0)[:, None]
        mix_sweep = mix_mono * (1.0 - ramp) + mix_360 * ramp
        mix_sweep = SynthEngine.master_bus(mix_sweep, polish=False, fs=fs)
        sp_dur = n_sp / fs
        segs.append(TimelineSegment(
            "spatial_360", "step 05 · 360° spatial stage", "flat mono -> binaural ITD / ILD surround",
            t_cur, t_cur + sp_dur, layer_order, None, b_sp0, b_sp1, 0, mix_sweep, sp_stems
        ))
        t_cur += sp_dur

        mix_un_eq, _ = slice_mix(stems_spatial_only, layer_order, b_sp0, b_sp1, polish=False)
        mix_eq, eq_stems = slice_mix(stems_polished, layer_order, b_sp0, b_sp1, polish=True)
        ramp_eq = np.clip((np.linspace(0, 1, len(mix_eq)) - 0.18) / 0.50, 0.0, 1.0)[:, None]
        mix_eq_morph = mix_un_eq * (1.0 - ramp_eq) + mix_eq * ramp_eq
        eq_dur = len(mix_eq_morph) / fs
        segs.append(TimelineSegment(
            "eq_master", "step 06 · surgical eq & master polish", "carving mud -> warm radio-ready clarity",
            t_cur, t_cur + eq_dur, layer_order, None, b_sp0, b_sp1, 0, mix_eq_morph, eq_stems
        ))
        t_cur += eq_dur

        fin_audio, fin_stems = slice_mix(stems_polished, layer_order, 0, song.bars, polish=True)
        tail = min(int(0.4 * fs), len(fin_audio) // 5)
        fin_audio[-tail:] *= np.linspace(1.0, 0.0, tail)[:, None]
        fin_dur = len(fin_audio) / fs
        segs.append(TimelineSegment(
            "finale", f"finale · '{song.title}' complete mix", "full arrangement playing end-to-end on split screen",
            t_cur, t_cur + fin_dur, layer_order, None, 0, song.bars, 0, fin_audio, fin_stems
        ))
        t_cur += fin_dur

        self.segments = segs
        self.master_audio = np.vstack([s.audio_data for s in segs if s.audio_data is not None])

        cur_samp = 0
        for s in segs:
            s.audio_start_sample = cur_samp
            cur_samp += len(s.audio_data) if s.audio_data is not None else 0

        self._raw_spec, self._eq_spec = self._compute_spectra(mix_un_eq, mix_eq)

    def _compute_spectra(self, raw: np.ndarray, eqd: np.ndarray, n_bins: int = 48) -> Tuple[np.ndarray, np.ndarray]:
        def _spec(arr: np.ndarray) -> np.ndarray:
            if len(arr) < 32:
                return np.zeros(n_bins)
            mono = 0.5 * (arr[:, 0] + arr[:, 1])
            n_fft = min(len(mono), 16384)
            win = np.hanning(n_fft)
            mag = np.abs(np.fft.rfft(mono[:n_fft] * win))
            freqs = np.fft.rfftfreq(n_fft, 1.0 / self.fs)
            edges = np.logspace(np.log10(40.0), np.log10(14000.0), n_bins + 1)
            bins = np.zeros(n_bins)
            for i in range(n_bins):
                mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
                bins[i] = float(np.mean(mag[mask])) if np.any(mask) else 1e-6
            db = 20.0 * np.log10(np.maximum(bins, 1e-6))
            db_norm = np.clip((db - np.min(db)) / max(np.max(db) - np.min(db), 1e-3), 0.0, 1.0)
            return np.convolve(db_norm, [0.25, 0.5, 0.25], mode="same")
        return _spec(raw), _spec(eqd)

    def _draw_top_bar(self, canvas: np.ndarray, seg: TimelineSegment, total_t: float, cur_t: float) -> None:
        cr = self.cr
        theme = self.theme
        title_w, _ = cr.draw_text(canvas, self.song.title, cr.sx(56), cr.sx(30), role="serif", size=34, color=theme.ink_primary, lowercase=True)
        pill_x = cr.sx(56) + title_w + cr.sx(20)
        cr.draw_pill(canvas, seg.title, pill_x, cr.sx(32), theme.drums if seg.kind != "spatial_360" else theme.spatial, size=16, filled=False)

        stages = [
            ("01 drums", "drums" in seg.active_tracks and seg.kind not in ("intro",)),
            ("02 bass", "bass" in seg.active_tracks and seg.kind not in ("intro",)),
            ("03 guitars", "guitars" in seg.active_tracks and seg.kind not in ("intro",)),
            ("04 vocal flute", "vocal_flute" in seg.active_tracks and seg.kind not in ("intro",)),
            ("05 360°", seg.kind in ("spatial_360", "eq_master", "finale")),
            ("06 eq", seg.kind in ("eq_master", "finale")),
            ("07 full song", seg.kind == "finale"),
        ]
        rx = cr.w - cr.sx(56)
        for lbl, active in reversed(stages):
            pw, _ = cr.draw_pill(
                canvas, lbl, rx, cr.sx(34),
                theme.ink_primary if active else theme.ink_muted,
                size=13,
                filled=(seg.kind == "finale" and lbl == "07 full song"),
                anchor="tr",
            )
            rx -= (pw + cr.sx(8))

        cv2.line(canvas, (cr.sx(56), cr.sx(96)), (cr.w - cr.sx(56), cr.sx(96)), theme.border_subtle, 1)
        prog_x = int(cr.sx(56) + (cur_t / max(total_t, 0.1)) * (cr.w - cr.sx(112)))
        cv2.line(canvas, (cr.sx(56), cr.sx(96)), (prog_x, cr.sx(96)), theme.playhead, max(2, cr.sx(2)))

    def _draw_footer(self, canvas: np.ndarray, seg: TimelineSegment, playhead_beat: float) -> None:
        cr = self.cr
        theme = self.theme
        y_f = cr.h - cr.sx(36)
        bar_cur = int(playhead_beat // self.song.beats_per_bar) + 1
        beat_cur = int(playhead_beat % self.song.beats_per_bar) + 1
        cr.draw_text(canvas, seg.subtitle, cr.sx(56), y_f, role="sans", size=16, color=theme.ink_secondary, anchor="ml", lowercase=True)
        cr.draw_text(
            canvas,
            f"bar {bar_cur:02d}/{self.song.bars:02d}  ·  beat {beat_cur}/4  ·  {int(self.song.bpm)} bpm  ·  {self.song.key_name.lower()}",
            cr.w - cr.sx(56), y_f, role="mono", size=15, color=theme.ink_muted, anchor="mr", lowercase=True
        )

    def _render_frame(self, t_sec: float, total_dur: float) -> np.ndarray:
        cr = self.cr
        theme = self.theme
        canvas = cr.new_frame(t_sec)

        seg = self.segments[-1]
        for s in self.segments:
            if s.t_start <= t_sec < s.t_end:
                seg = s
                break

        local_t = max(0.0, t_sec - seg.t_start)
        seg_dur = max(1e-4, seg.t_end - seg.t_start)
        seg_prog = local_t / seg_dur
        playhead_beat = seg.bar_start * self.song.beats_per_bar + (local_t / self.song.beat_sec)

        if seg.kind == "intro":
            pop = Motion.ease_out_expo(Motion.clamp(local_t / 0.7))
            cy = cr.h // 2 - cr.sx(36) + int((1.0 - pop) * cr.sx(30))
            cr.draw_pill(canvas, f"song anatomy · {self.song.genre}", cr.w // 2, cy - cr.sx(130), theme.drums, size=18, filled=True, anchor="center")
            cr.draw_text(canvas, f"building '{self.song.title}'", cr.w // 2, cy - cr.sx(44), role="serif", size=88, color=theme.ink_primary, anchor="center", lowercase=True)
            cr.draw_text(canvas, "from a single drumbeat to a full 360° mastered mix — sheet music & daw side by side", cr.w // 2, cy + cr.sx(36), role="sans", size=24, color=theme.ink_secondary, anchor="center", lowercase=True)
            chips = ["01 drums gallop", "02 bass anchor", "03 twin guitars", "04 vocal flute", "05 360° + eq"]
            chip_gap = cr.sx(16)
            chip_widths = [cr.measure_text(ch, role="ui_lower_bold", size=15, lowercase=True)[0] + cr.sx(28) for ch in chips]
            tot_w = sum(chip_widths) + chip_gap * (len(chips) - 1)
            cx_cur = cr.w // 2 - tot_w // 2
            for i, ch in enumerate(chips):
                d_pop = Motion.ease_out_back(Motion.clamp((local_t - 0.35 - i * 0.14) / 0.45))
                if d_pop > 0.05:
                    col = [theme.drums, theme.bass, theme.guitars, theme.vocal_flute, theme.spatial][i]
                    cr.draw_pill(canvas, ch, cx_cur, cy + cr.sx(112), col, size=15, filled=False, anchor="tl")
                cx_cur += chip_widths[i] + chip_gap
            return canvas

        self._draw_top_bar(canvas, seg, total_dur, t_sec)
        self._draw_footer(canvas, seg, playhead_beat)

        if seg.kind == "spotlight" and seg.focus_track:
            wave_slice = np.zeros(80)
            if seg.audio_data is not None and len(seg.audio_data) > 0:
                idx = int(local_t * self.fs)
                s0 = max(0, idx - 1200)
                s1 = min(len(seg.audio_data), s0 + 2400)
                if s1 > s0:
                    mono = 0.5 * (seg.audio_data[s0:s1, 0] + seg.audio_data[s0:s1, 1])
                    wave_slice = np.interp(np.linspace(0, len(mono) - 1, 80), np.arange(len(mono)), mono)
            SpotlightCardView.draw(cr, canvas, self.song, seg.focus_track, len(seg.active_tracks), local_t, playhead_beat, wave_slice)
            return canvas

        if seg.kind in ("split_build", "finale"):
            gap = cr.sx(24)
            margin_x = cr.sx(52)
            top_y = cr.sx(122)
            bot_y = cr.h - cr.sx(72)
            half_w = (cr.w - margin_x * 2 - gap) // 2
            left_rect = (margin_x, top_y, margin_x + half_w, bot_y)
            right_rect = (margin_x + half_w + gap, top_y, cr.w - margin_x, bot_y)

            SheetMusicView.draw(cr, canvas, left_rect, self.song, seg.active_tracks, playhead_beat, window_bars=2, focus_track=seg.focus_track)
            DAWBricksView.draw(cr, canvas, right_rect, self.song, seg.active_tracks, playhead_beat, window_bars=2, focus_track=seg.focus_track)

            mid_x = cr.w // 2
            cr.draw_pill(canvas, "live sync", mid_x, top_y + cr.sx(22), theme.playhead, size=13, filled=True, anchor="center")
            return canvas

        if seg.kind == "spatial_360":
            audio_rms = {}
            if seg.stems_map:
                idx = int(local_t * self.fs)
                n_aud = len(seg.audio_data) if seg.audio_data is not None else 0
                s0, s1 = max(0, idx - 1024), min(n_aud, idx + 1024)
                for tid, st in seg.stems_map.items():
                    if s1 > s0:
                        audio_rms[tid] = float(np.sqrt(np.mean(st[s0:s1] ** 2))) * 2.5
            Spatial360View.draw(cr, canvas, self.song, seg_prog, t_sec, audio_rms)
            return canvas

        if seg.kind == "eq_master":
            BiquadEQView.draw(cr, canvas, self.song, seg_prog, self._raw_spec, self._eq_spec)
            return canvas

        return canvas

    def render_video(self, out_mp4: str, max_seconds: Optional[float] = None, keep_temp: bool = False) -> Dict[str, float]:
        self._build_timeline_and_audio()
        total_dur = self.segments[-1].t_end
        if max_seconds is not None:
            total_dur = min(total_dur, float(max_seconds))
        total_frames = int(math.ceil(total_dur * self.fps))

        base_dir = os.path.dirname(os.path.abspath(out_mp4)) or "."
        os.makedirs(base_dir, exist_ok=True)
        tmp_vid = out_mp4 + ".silent.mp4"
        tmp_wav = out_mp4 + ".audio.wav"

        from scipy.io import wavfile
        n_audio = min(len(self.master_audio), int(round(total_dur * self.fs)))
        pcm16 = np.clip(self.master_audio[:n_audio] * 32767.0, -32768, 32767).astype(np.int16)
        wavfile.write(tmp_wav, self.fs, pcm16)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(tmp_vid, fourcc, float(self.fps), (self.width, self.height))
        if not writer.isOpened():
            raise RuntimeError(f"Could not open VideoWriter for {tmp_vid}")

        try:
            for f_idx in range(total_frames):
                t_sec = f_idx / float(self.fps)
                frame = self._render_frame(t_sec, total_dur)
                writer.write(frame)
                if f_idx % max(1, self.fps * 5) == 0 or f_idx == total_frames - 1:
                    pct = 100.0 * (f_idx + 1) / total_frames
                    print(f"  rendering frame {f_idx + 1}/{total_frames} ({pct:5.1f}%) ...", flush=True)
        finally:
            writer.release()

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            cmd = [
                ffmpeg_bin, "-y",
                "-i", tmp_vid,
                "-i", tmp_wav,
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
                "-c:a", "aac", "-b:a", "256k",
                "-shortest", out_mp4,
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if not keep_temp:
                for p in (tmp_vid, tmp_wav):
                    if os.path.exists(p):
                        os.remove(p)
        else:
            shutil.move(tmp_vid, out_mp4)
            print(f"[note] ffmpeg not found; silent video saved to {out_mp4} and audio saved to {tmp_wav}")

        rms = float(np.sqrt(np.mean(self.master_audio[:n_audio] ** 2)))
        peak = float(np.max(np.abs(self.master_audio[:n_audio])))
        return {
            "duration_sec": total_dur,
            "frames": float(total_frames),
            "audio_rms": rms,
            "audio_peak": peak,
            "segments": float(len(self.segments)),
        }


# ==============================================================================
# 11. CLI ENTRYPOINT
# ==============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Pro YouTube OpenCV Music & Math Video Studio")
    parser.add_argument("--song", choices=list(PRESET_SONGS.keys()), default="the_cavalry", help="Preset song to build")
    parser.add_argument("--theme", choices=list(THEMES.keys()), default="cream_studio", help="Warm paper editorial theme")
    parser.add_argument("--width", type=int, default=1920, help="Output video width")
    parser.add_argument("--height", type=int, default=1080, help="Output video height")
    parser.add_argument("--fps", type=int, default=30, help="Frames per second (30 or 60)")
    parser.add_argument("--preview", action="store_true", help="Fast 1280x720 @ 24fps preview render")
    parser.add_argument("--max-sec", type=float, default=None, help="Optional cap on render duration in seconds")
    parser.add_argument("--out", type=str, default="cavalry_song_build.mp4", help="Output MP4 file path")
    args = parser.parse_args()

    w, h, fps = (1280, 720, 24) if args.preview else (args.width, args.height, args.fps)
    song = PRESET_SONGS[args.song]()
    theme = THEMES[args.theme]
    print(f"[studio] building '{song.title}' ({song.genre}, {song.bpm} bpm) with theme='{theme.name}' at {w}x{h}@{fps}fps")
    director = SongBuildDirector(song, theme, width=w, height=h, fps=fps)
    stats = director.render_video(args.out, max_seconds=args.max_sec)
    print(f"[done] rendered {args.out} | duration={stats['duration_sec']:.2f}s | audio_rms={stats['audio_rms']:.4f} | audio_peak={stats['audio_peak']:.4f}")


if __name__ == "__main__":
    main()

