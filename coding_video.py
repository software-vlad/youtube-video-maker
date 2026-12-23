#!/usr/bin/env python3
"""
2040-Grade Coding YouTube UI/UX Asset & Animation Studio (Python + OpenCV)
==========================================================================
A complete, reusable library of futuristic 2040 glassmorphic UI components,
animated syntax-highlighted code editors, beginner-friendly callout cards,
Colorama-styled terminals, open GUI app windows (with red/yellow/green dots),
and a real-time 3D cel-shaded Cartoon Robot renderer.

Run directly to generate the complete 2-minute example tutorial video:
    python code_studio_2040.py
Or run a fast 24-second preview across all 7 scenes:
    python code_studio_2040.py --mode preview --res 720p
"""

import argparse
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Optional Pillow for ultra-crisp TrueType typography (graceful fallback to OpenCV)
try:
    from PIL import Image, ImageDraw, ImageFont
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

# Colorama always supported (with seamless ANSI fallback if not installed)
try:
    from colorama import Fore as _CF, Style as _CS, init as _colorama_init
    _colorama_init(autoreset=True)
    HAS_COLORAMA = True
except ImportError:
    HAS_COLORAMA = False
    class _CF:
        CYAN = "\033[96m"
        GREEN = "\033[92m"
        YELLOW = "\033[93m"
        MAGENTA = "\033[95m"
        RED = "\033[91m"
        WHITE = "\033[97m"
        BLUE = "\033[94m"
        RESET = "\033[0m"
    class _CS:
        BRIGHT = "\033[1m"
        DIM = "\033[2m"
        RESET_ALL = "\033[0m"

_HAS_BLEND_LINEAR = hasattr(cv2, "blendLinear")


# ==============================================================================
# 1. TERMINAL LOGGER (COLORAMA POWERED)
# ==============================================================================
class ConsoleLogger:
    @staticmethod
    def info(tag: str, msg: str):
        print(f"{_CF.CYAN}{_CS.BRIGHT}[{tag}]{_CS.RESET_ALL} {_CF.WHITE}{msg}{_CS.RESET_ALL}")

    @staticmethod
    def success(tag: str, msg: str):
        print(f"{_CF.GREEN}{_CS.BRIGHT}[{tag}]{_CS.RESET_ALL} {_CF.GREEN}{msg}{_CS.RESET_ALL}")

    @staticmethod
    def warn(tag: str, msg: str):
        print(f"{_CF.YELLOW}{_CS.BRIGHT}[{tag}]{_CS.RESET_ALL} {_CF.YELLOW}{msg}{_CS.RESET_ALL}")

    @staticmethod
    def accent(tag: str, msg: str):
        print(f"{_CF.MAGENTA}{_CS.BRIGHT}[{tag}]{_CS.RESET_ALL} {_CF.WHITE}{msg}{_CS.RESET_ALL}")

    @staticmethod
    def progress(done: int, total: int, elapsed: float, scene_label: str = ""):
        pct = min(1.0, done / max(1, total))
        bar_w = 26
        filled = int(round(pct * bar_w))
        bar = "█" * filled + "░" * (bar_w - filled)
        fps = done / max(1e-4, elapsed)
        eta = (total - done) / max(1e-4, fps)
        sys.stdout.write(
            f"\r{_CF.CYAN}[RENDER]{_CS.RESET_ALL} "
            f"{_CF.GREEN}{bar}{_CS.RESET_ALL} "
            f"{_CF.YELLOW}{pct*100:5.1f}%{_CS.RESET_ALL} "
            f"({done}/{total}) | "
            f"{_CF.MAGENTA}{fps:4.1f} it/s{_CS.RESET_ALL} | "
            f"ETA {eta:4.1f}s | {scene_label:<22}"
        )
        sys.stdout.flush()


# ==============================================================================
# 2. EASING, MATH & ANIMATION GEOMETRY
# ==============================================================================
class Easing:
    @staticmethod
    def clamp01(t: float) -> float:
        return 0.0 if t <= 0.0 else (1.0 if t >= 1.0 else float(t))

    @staticmethod
    def linear(t: float) -> float:
        return Easing.clamp01(t)

    @staticmethod
    def ease_out_cubic(t: float) -> float:
        t = Easing.clamp01(t)
        return 1.0 - (1.0 - t) ** 3

    @staticmethod
    def ease_in_cubic(t: float) -> float:
        t = Easing.clamp01(t)
        return t * t * t

    @staticmethod
    def ease_in_out_cubic(t: float) -> float:
        t = Easing.clamp01(t)
        if t < 0.5:
            return 4.0 * t * t * t
        return 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0

    @staticmethod
    def ease_out_expo(t: float) -> float:
        t = Easing.clamp01(t)
        return 1.0 if t >= 1.0 else 1.0 - (2.0 ** (-10.0 * t))

    @staticmethod
    def ease_out_back(t: float, s: float = 1.45) -> float:
        t = Easing.clamp01(t)
        t1 = t - 1.0
        return 1.0 + (s + 1.0) * (t1 ** 3) + s * (t1 ** 2)

    @staticmethod
    def spring_pop(t: float) -> float:
        t = Easing.clamp01(t)
        if t >= 1.0:
            return 1.0
        if t <= 0.0:
            return 0.0
        return 1.0 - math.exp(-7.5 * t) * math.cos(10.5 * t)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_color(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t = Easing.clamp01(t)
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def phase_progress(t: float, start: float, end: float) -> float:
    if end <= start:
        return 1.0 if t >= end else 0.0
    return Easing.clamp01((t - start) / (end - start))


@dataclass
class AnimRect:
    x: float
    y: float
    w: float
    h: float

    @classmethod
    def norm(cls, W: int, H: int, rx: float, ry: float, rw: float, rh: float) -> "AnimRect":
        return cls(rx * W, ry * H, rw * W, rh * H)

    def lerp(self, other: "AnimRect", t: float, ease_fn=Easing.ease_in_out_cubic) -> "AnimRect":
        e = ease_fn(t)
        return AnimRect(
            lerp(self.x, other.x, e),
            lerp(self.y, other.y, e),
            lerp(self.w, other.w, e),
            lerp(self.h, other.h, e),
        )

    def scaled(self, scale: float) -> "AnimRect":
        cx = self.x + self.w * 0.5
        cy = self.y + self.h * 0.5
        nw, nh = self.w * scale, self.h * scale
        return AnimRect(cx - nw * 0.5, cy - nh * 0.5, nw, nh)

    def offset(self, dx: float, dy: float) -> "AnimRect":
        return AnimRect(self.x + dx, self.y + dy, self.w, self.h)

    def as_int(self) -> Tuple[int, int, int, int]:
        return int(round(self.x)), int(round(self.y)), max(2, int(round(self.w))), max(2, int(round(self.h)))


# ==============================================================================
# 3. 2040 THEME PALETTE (ALL COLORS IN BGR FOR OPENCV)
# ==============================================================================
@dataclass
class ThemePalette:
    bg_deep: Tuple[int, int, int] = (20, 11, 8)          # #080B14 Deep Obsidian
    bg_mid: Tuple[int, int, int] = (34, 20, 15)          # #0F1422
    glass_tint: Tuple[int, int, int] = (38, 25, 20)      # #141926 Frosted Slate
    glass_dark: Tuple[int, int, int] = (26, 17, 14)      # #0E111A Deep Terminal
    border_soft: Tuple[int, int, int] = (115, 92, 82)
    text_primary: Tuple[int, int, int] = (250, 240, 232)
    text_muted: Tuple[int, int, int] = (178, 152, 140)

    # Neon Accents (BGR)
    cyan: Tuple[int, int, int] = (255, 229, 0)           # #00E5FF
    violet: Tuple[int, int, int] = (246, 92, 139)        # #8B5CF6
    magenta: Tuple[int, int, int] = (140, 61, 255)       # #FF3D8C
    emerald: Tuple[int, int, int] = (160, 245, 16)       # #10F5A0
    amber: Tuple[int, int, int] = (77, 184, 255)         # #FFB84D
    sky: Tuple[int, int, int] = (255, 198, 96)           # #60C6FF

    # Window traffic dots (BGR)
    dot_red: Tuple[int, int, int] = (86, 95, 255)        # #FF5F56
    dot_yellow: Tuple[int, int, int] = (46, 189, 255)    # #FFBD2E
    dot_green: Tuple[int, int, int] = (63, 201, 39)      # #27C93F

    # Syntax Highlighting (BGR)
    syn_kw: Tuple[int, int, int] = (234, 146, 199)       # #C792EA Orchid Violet
    syn_fn: Tuple[int, int, int] = (255, 216, 96)        # #60D8FF Cyan Sky
    syn_str: Tuple[int, int, int] = (183, 231, 110)      # #6EE7B7 Mint Green
    syn_num: Tuple[int, int, int] = (87, 166, 255)       # #FFA657 Warm Peach
    syn_cmt: Tuple[int, int, int] = (158, 128, 118)      # #76809E Slate
    syn_op: Tuple[int, int, int] = (255, 221, 137)       # #89DDFF Ice Blue
    syn_colorama: Tuple[int, int, int] = (178, 102, 255) # #FF66B2 Neon Pink

    # Colorama terminal colors (BGR)
    col_cyan: Tuple[int, int, int] = (255, 235, 64)
    col_green: Tuple[int, int, int] = (140, 245, 70)
    col_yellow: Tuple[int, int, int] = (80, 225, 255)
    col_magenta: Tuple[int, int, int] = (225, 110, 255)
    col_red: Tuple[int, int, int] = (95, 95, 255)
    col_white: Tuple[int, int, int] = (248, 244, 240)


OBSIDIAN_AURORA = ThemePalette()


# ==============================================================================
# 4. TYPOGRAPHY ENGINE (PIL TRUETYPE + CACHING + OPENCV FALLBACK)
# ==============================================================================
class FontEngine:
    def __init__(self):
        self.fonts_found = False
        self.paths = {"mono": None, "bold": None, "reg": None}
        self._pil_fonts: Dict[Tuple[str, int], object] = {}
        self._patch_cache: Dict[Tuple, Tuple[np.ndarray, np.ndarray]] = {}
        self._discover_fonts()

    def _discover_fonts(self):
        if not HAS_PIL:
            return
        mono_candidates = [
            "C:/Windows/Fonts/CascadiaCode.ttf",
            "C:/Windows/Fonts/consolab.ttf",
            "C:/Windows/Fonts/consola.ttf",
            "/System/Library/Fonts/Menlo.ttc",
            "/System/Library/Fonts/Monaco.ttf",
            "/usr/share/fonts/truetype/jetbrains/JetBrainsMono-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        ]
        bold_candidates = [
            "C:/Windows/Fonts/seguisb.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        reg_candidates = [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/System/Library/Fonts/SFNS.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
        for k, cands in [("mono", mono_candidates), ("bold", bold_candidates), ("reg", reg_candidates)]:
            for p in cands:
                if os.path.exists(p):
                    self.paths[k] = p
                    break
        if not self.paths["reg"]:
            self.paths["reg"] = self.paths["bold"] or self.paths["mono"]
        if not self.paths["bold"]:
            self.paths["bold"] = self.paths["reg"] or self.paths["mono"]
        if not self.paths["mono"]:
            self.paths["mono"] = self.paths["reg"]
        self.fonts_found = self.paths["mono"] is not None

    def get_font(self, kind: str, size: int):
        key = (kind, max(8, int(size)))
        if key not in self._pil_fonts:
            path = self.paths.get(kind) or self.paths.get("reg")
            try:
                self._pil_fonts[key] = ImageFont.truetype(path, key[1])
            except Exception:
                self._pil_fonts[key] = ImageFont.load_default()
        return self._pil_fonts[key]

    def measure(self, text: str, kind: str, size: int) -> Tuple[int, int]:
        if HAS_PIL and self.fonts_found:
            f = self.get_font(kind, size)
            if hasattr(f, "getlength"):
                w = int(math.ceil(f.getlength(text)))
                b = f.getbbox(text if text else " ")
                return max(1, w), max(1, b[3] - b[1])
            b = f.getbbox(text if text else " ")
            return max(1, b[2] - b[0]), max(1, b[3] - b[1])
        scale = size / 28.0
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, int(size / 14)))
        return max(1, w), max(1, h)

    def render_patch(self, text: str, kind: str, size: int, bgr: Tuple[int, int, int]) -> Tuple[np.ndarray, np.ndarray]:
        size = max(8, int(size))
        key = (text, kind, size, (int(bgr[0]), int(bgr[1]), int(bgr[2])))
        if key in self._patch_cache:
            return self._patch_cache[key]

        if HAS_PIL and self.fonts_found:
            f = self.get_font(kind, size)
            sample = text if text else " "
            b = f.getbbox(sample)
            pad = 2
            w = max(4, b[2] - b[0] + pad * 2)
            h = max(4, b[3] - b[1] + pad * 2)
            im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            dr = ImageDraw.Draw(im)
            rgb = (int(bgr[2]), int(bgr[1]), int(bgr[0]), 255)
            dr.text((pad - b[0], pad - b[1]), text, font=f, fill=rgb)
            arr = np.array(im)
            bgr_arr = np.ascontiguousarray(arr[:, :, [2, 1, 0]])
            alpha_f = (arr[:, :, 3].astype(np.float32) * (1.0 / 255.0))
        else:
            scale = size / 26.0
            thick = max(1, int(round(size / 13.0)))
            (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
            pad = 3
            w, h = max(4, tw + pad * 2), max(4, th + base + pad * 2)
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.putText(mask, text, (pad, pad + th), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, thick, cv2.LINE_AA)
            bgr_arr = np.empty((h, w, 3), dtype=np.uint8)
            bgr_arr[:] = bgr
            alpha_f = (mask.astype(np.float32) * (1.0 / 255.0))

        if len(self._patch_cache) > 4000:
            self._patch_cache.clear()
        self._patch_cache[key] = (bgr_arr, alpha_f)
        return bgr_arr, alpha_f

    def draw_text(
        self,
        canvas: np.ndarray,
        text: str,
        x: int,
        y: int,
        kind: str = "reg",
        size: int = 20,
        bgr: Tuple[int, int, int] = (245, 240, 235),
        opacity: float = 1.0,
        align: str = "left",
        shadow: bool = False,
    ) -> int:
        if not text or opacity <= 0.01:
            return 0
        bgr_arr, alpha_f = self.render_patch(text, kind, size, bgr)
        ph, pw = bgr_arr.shape[:2]
        dx = int(x)
        if align == "center":
            dx = int(x - pw * 0.5)
        elif align == "right":
            dx = int(x - pw)
        dy = int(y)
        if shadow:
            sh_bgr, sh_a = self.render_patch(text, kind, size, (5, 5, 10))
            GlassUI.blend_patch(canvas, sh_bgr, sh_a, dx + 1, dy + 2, opacity * 0.65)
        GlassUI.blend_patch(canvas, bgr_arr, alpha_f, dx, dy, opacity)
        return pw

    def wrap_text(self, text: str, max_width: int, kind: str, size: int) -> List[str]:
        words = text.split()
        if not words:
            return [""]
        lines = []
        cur = words[0]
        for w in words[1:]:
            test = cur + " " + w
            tw, _ = self.measure(test, kind, size)
            if tw <= max_width:
                cur = test
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
        return lines


# ==============================================================================
# 5. GLASSMORPHISM & SDF VECTOR PRIMITIVES (SIMD ACCELERATED)
# ==============================================================================
class GlassUI:
    _corner_cache: Dict[int, np.ndarray] = {}

    @classmethod
    def get_corner_mask(cls, r: int) -> np.ndarray:
        r = max(1, int(r))
        if r not in cls._corner_cache:
            yy, xx = np.mgrid[0:r, 0:r]
            dist = np.sqrt((r - 0.5 - xx) ** 2 + (r - 0.5 - yy) ** 2) - (r - 0.5)
            cls._corner_cache[r] = np.clip(1.0 - dist, 0.0, 1.0).astype(np.float32)
        return cls._corner_cache[r]

    @staticmethod
    def blend_patch(canvas: np.ndarray, bgr_arr: np.ndarray, alpha_f: np.ndarray, x: int, y: int, opacity: float = 1.0):
        if opacity <= 0.01:
            return
        H, W = canvas.shape[:2]
        ph, pw = bgr_arr.shape[:2]
        x0, y0 = max(0, int(x)), max(0, int(y))
        x1, y1 = min(W, int(x) + pw), min(H, int(y) + ph)
        if x0 >= x1 or y0 >= y1:
            return
        sx0, sy0 = x0 - int(x), y0 - int(y)
        sx1, sy1 = sx0 + (x1 - x0), sy0 + (y1 - y0)

        roi = canvas[y0:y1, x0:x1]
        sub_bgr = bgr_arr[sy0:sy1, sx0:sx1]
        sub_a = alpha_f[sy0:sy1, sx0:sx1]
        if opacity < 0.995:
            sub_a = sub_a * float(opacity)

        if _HAS_BLEND_LINEAR:
            if not sub_bgr.flags["C_CONTIGUOUS"]:
                sub_bgr = np.ascontiguousarray(sub_bgr)
            if not sub_a.flags["C_CONTIGUOUS"]:
                sub_a = np.ascontiguousarray(sub_a)
            cv2.blendLinear(sub_bgr, roi, sub_a, 1.0 - sub_a, dst=roi)
        else:
            a3 = sub_a[:, :, None]
            roi[:] = (roi.astype(np.float32) * (1.0 - a3) + sub_bgr.astype(np.float32) * a3).astype(np.uint8)

    @staticmethod
    def draw_rounded_outline(
        canvas: np.ndarray, x: int, y: int, w: int, h: int, r: int,
        color: Tuple[int, int, int], thickness: int = 1
    ):
        if w < 4 or h < 4:
            return
        r = min(r, w // 2 - 1, h // 2 - 1)
        pts = []
        for i in range(9):
            ang = math.pi + (math.pi * 0.5) * (i / 8.0)
            pts.append((x + r + r * math.cos(ang), y + r + r * math.sin(ang)))
        for i in range(9):
            ang = -math.pi * 0.5 + (math.pi * 0.5) * (i / 8.0)
            pts.append((x + w - r - 1 + r * math.cos(ang), y + r + r * math.sin(ang)))
        for i in range(9):
            ang = 0.0 + (math.pi * 0.5) * (i / 8.0)
            pts.append((x + w - r - 1 + r * math.cos(ang), y + h - r - 1 + r * math.sin(ang)))
        for i in range(9):
            ang = math.pi * 0.5 + (math.pi * 0.5) * (i / 8.0)
            pts.append((x + r + r * math.cos(ang), y + h - r - 1 + r * math.sin(ang)))
        arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [arr], True, color, thickness, cv2.LINE_AA)

    @classmethod
    def draw_glass_panel(
        cls,
        canvas: np.ndarray,
        rect: AnimRect,
        radius: int = 20,
        tint_bgr: Tuple[int, int, int] = OBSIDIAN_AURORA.glass_tint,
        opacity: float = 0.84,
        border_bgr: Tuple[int, int, int] = (140, 120, 115),
        glow_bgr: Optional[Tuple[int, int, int]] = None,
        glow_alpha: float = 0.24,
        blur_backdrop: bool = True,
        shadow: bool = True,
        specular_top: bool = True,
    ):
        x, y, w, h = rect.as_int()
        H, W = canvas.shape[:2]
        if opacity <= 0.01 or w < 6 or h < 6:
            return
        r = min(radius, w // 2 - 1, h // 2 - 1)

        # 1. Soft Outer Shadow / Colored Neon Aura (1/4-scale blurred mask)
        if shadow or (glow_bgr is not None and glow_alpha > 0.01):
            pad = 24
            sx0, sy0 = max(0, x - pad), max(0, y - pad)
            sx1, sy1 = min(W, x + w + pad), min(H, y + h + pad)
            if sx0 < sx1 and sy0 < sy1:
                sw, sh = sx1 - sx0, sy1 - sy0
                scale = 4
                dw, dh = max(4, sw // scale), max(4, sh // scale)
                mask_d = np.zeros((dh, dw), dtype=np.float32)
                bx0 = max(0, (x - sx0) // scale)
                by0 = max(0, (y - sy0) // scale)
                bx1 = min(dw, (x + w - sx0) // scale)
                by1 = min(dh, (y + h - sy0) // scale)
                if bx0 < bx1 and by0 < by1:
                    mask_d[by0:by1, bx0:bx1] = 1.0
                    mask_d = cv2.GaussianBlur(mask_d, (9, 9), 0)
                    roi_s = canvas[sy0:sy1, sx0:sx1]
                    if shadow:
                        sh_d = np.clip(mask_d * (55.0 * opacity), 0, 255).astype(np.uint8)
                        sh_full = cv2.resize(cv2.cvtColor(sh_d, cv2.COLOR_GRAY2BGR), (sw, sh), interpolation=cv2.INTER_LINEAR)
                        cv2.subtract(roi_s, sh_full, dst=roi_s)
                    if glow_bgr is not None and glow_alpha > 0.01:
                        gd = np.clip((mask_d * (glow_alpha * opacity))[:, :, None] * np.array(glow_bgr, dtype=np.float32).reshape(1, 1, 3), 0, 255).astype(np.uint8)
                        g_img = cv2.resize(gd, (sw, sh), interpolation=cv2.INTER_LINEAR)
                        cv2.add(roi_s, g_img, dst=roi_s)

        # 2. Clipped Glass Body with frosted backdrop blur & SDF rounded corners
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(W, x + w), min(H, y + h)
        if x0 >= x1 or y0 >= y1:
            return
        roi = canvas[y0:y1, x0:x1]
        rw, rh = x1 - x0, y1 - y0

        if blur_backdrop and rw >= 16 and rh >= 16:
            small = cv2.resize(roi, (max(4, rw // 4), max(4, rh // 4)), interpolation=cv2.INTER_LINEAR)
            blurred = cv2.GaussianBlur(small, (9, 9), 0)
            glass_bg = cv2.resize(blurred, (rw, rh), interpolation=cv2.INTER_LINEAR)
            tint_layer = np.empty_like(glass_bg)
            tint_layer[:] = tint_bgr
            cv2.addWeighted(glass_bg, 0.34, tint_layer, 0.66, 0, dst=glass_bg)
        else:
            glass_bg = np.empty_like(roi)
            glass_bg[:] = tint_bgr

        if specular_top and rh > 20:
            top_h = min(rh // 3, 76)
            grad = np.linspace(16, 0, top_h, dtype=np.uint8).reshape(-1, 1, 1)
            cv2.add(glass_bg[:top_h], np.broadcast_to(grad, (top_h, rw, 3)), dst=glass_bg[:top_h])

        if r >= 2 and x >= 0 and y >= 0 and (x + w) <= W and (y + h) <= H:
            cm = cls.get_corner_mask(r) * opacity
            corners_orig = [
                roi[0:r, 0:r].copy(),
                roi[0:r, rw - r:rw].copy(),
                roi[rh - r:rh, 0:r].copy(),
                roi[rh - r:rh, rw - r:rw].copy(),
            ]
            cv2.addWeighted(roi, 1.0 - opacity, glass_bg, opacity, 0, dst=roi)
            for (cy0, cy1, cx0, cx1), m, orig_c in zip(
                [(0, r, 0, r), (0, r, rw - r, rw), (rh - r, rh, 0, r), (rh - r, rh, rw - r, rw)],
                [cm, cm[:, ::-1], cm[::-1, :], cm[::-1, ::-1]],
                corners_orig,
            ):
                if _HAS_BLEND_LINEAR:
                    mc = np.ascontiguousarray(m)
                    cv2.blendLinear(np.ascontiguousarray(glass_bg[cy0:cy1, cx0:cx1]), orig_c, mc, 1.0 - mc, dst=roi[cy0:cy1, cx0:cx1])
                else:
                    m3 = m[:, :, None]
                    roi[cy0:cy1, cx0:cx1] = (orig_c.astype(np.float32) * (1.0 - m3) + glass_bg[cy0:cy1, cx0:cx1].astype(np.float32) * m3).astype(np.uint8)
        else:
            cv2.addWeighted(roi, 1.0 - opacity, glass_bg, opacity, 0, dst=roi)

        # 3. Crisp Anti-Aliased Glass Edge Rim
        edge_col = lerp_color(tint_bgr, border_bgr, 0.62 * opacity)
        cls.draw_rounded_outline(canvas, x, y, w, h, r, edge_col, thickness=1)
        if specular_top and w > 40:
            lx0, lx1, ly = max(0, x + r), min(W, x + w - r), y + 1
            if 0 <= ly < H and lx0 < lx1:
                line_roi = canvas[ly:ly + 1, lx0:lx1]
                cv2.addWeighted(line_roi, 1.0 - 0.30 * opacity, np.full_like(line_roi, (255, 250, 245)), 0.30 * opacity, 0, dst=line_roi)

    @staticmethod
    def draw_traffic_lights(
        canvas: np.ndarray, cx: int, cy: int, spacing: int = 22, radius: int = 7,
        opacity: float = 1.0, pulse_t: float = 0.0, theme: ThemePalette = OBSIDIAN_AURORA
    ):
        if opacity <= 0.05:
            return
        dots = [theme.dot_red, theme.dot_yellow, theme.dot_green]
        H, W = canvas.shape[:2]
        for idx, col in enumerate(dots):
            px, py = int(cx + idx * spacing), int(cy)
            if not (0 <= px < W and 0 <= py < H):
                continue
            pulse = 1.0 + 0.08 * math.sin(pulse_t * 3.2 - idx * 0.9)
            r = max(3, int(round(radius * pulse)))
            c_dim = tuple(int(v * opacity) for v in col)
            cv2.circle(canvas, (px, py), r + 2, tuple(int(v * 0.28) for v in c_dim), -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), r, c_dim, -1, cv2.LINE_AA)
            cv2.circle(canvas, (px - max(1, r // 3), py - max(1, r // 3)), max(1, r // 3), (245, 245, 255), -1, cv2.LINE_AA)

    @classmethod
    def draw_pill(
        cls,
        canvas: np.ndarray,
        fonts: FontEngine,
        x: int,
        y: int,
        text: str,
        accent_bgr: Tuple[int, int, int],
        font_size: int = 15,
        opacity: float = 1.0,
        dot: bool = True,
        bg_bgr: Tuple[int, int, int] = (46, 30, 24),
        align: str = "left",
    ) -> int:
        if opacity <= 0.02:
            return 0
        tw, th = fonts.measure(text, "bold", font_size)
        pad_x = 14
        dot_space = 16 if dot else 0
        pw = tw + pad_x * 2 + dot_space
        ph = th + 14
        px = int(x if align == "left" else (x - pw * 0.5 if align == "center" else x - pw))
        py = int(y)
        cls.draw_glass_panel(
            canvas, AnimRect(px, py, pw, ph), radius=ph // 2,
            tint_bgr=bg_bgr, opacity=0.88 * opacity, border_bgr=accent_bgr,
            glow_bgr=accent_bgr, glow_alpha=0.14, blur_backdrop=False, shadow=False, specular_top=True
        )
        tx = px + pad_x
        if dot:
            cv2.circle(canvas, (px + pad_x + 4, py + ph // 2), 4, accent_bgr, -1, cv2.LINE_AA)
            tx += dot_space
        fonts.draw_text(canvas, text, tx, py + (ph - th) // 2 - 1, "bold", font_size, (248, 244, 240), opacity)
        return pw

    @staticmethod
    def draw_bezier_beam(
        canvas: np.ndarray,
        p0: Tuple[float, float],
        p1: Tuple[float, float],
        color: Tuple[int, int, int],
        progress: float = 1.0,
        t: float = 0.0,
        opacity: float = 1.0,
    ):
        if progress <= 0.01 or opacity <= 0.01:
            return
        x0, y0 = p0
        x3, y3 = p1
        dx = x3 - x0
        ctrl1, ctrl2 = (x0 + dx * 0.45, y0), (x3 - dx * 0.45, y3)

        steps = 40
        max_i = max(2, int(steps * Easing.clamp01(progress)))
        pts = []
        for i in range(max_i + 1):
            u = i / steps
            iu = 1.0 - u
            px = (iu**3)*x0 + 3*(iu**2)*u*ctrl1[0] + 3*iu*(u**2)*ctrl2[0] + (u**3)*x3
            py = (iu**3)*y0 + 3*(iu**2)*u*ctrl1[1] + 3*iu*(u**2)*ctrl2[1] + (u**3)*y3
            pts.append((int(px), int(py)))
        arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        glow_col = tuple(int(c * 0.32 * opacity) for c in color)
        cv2.polylines(canvas, [arr], False, glow_col, 6, cv2.LINE_AA)
        cv2.polylines(canvas, [arr], False, tuple(int(c * opacity) for c in color), 2, cv2.LINE_AA)

        if progress > 0.2:
            pulse_u = ((t * 0.85) % 1.0) * Easing.clamp01(progress)
            iu = 1.0 - pulse_u
            qx = int((iu**3)*x0 + 3*(iu**2)*pulse_u*ctrl1[0] + 3*iu*(pulse_u**2)*ctrl2[0] + (pulse_u**3)*x3)
            qy = int((iu**3)*y0 + 3*(iu**2)*pulse_u*ctrl1[1] + 3*iu*(pulse_u**2)*ctrl2[1] + (pulse_u**3)*y3)
            cv2.circle(canvas, (qx, qy), 6, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, (qx, qy), 3, (255, 255, 255), -1, cv2.LINE_AA)

        if progress > 0.92:
            tx, ty = int(x3), int(y3)
            ring_r = int(8 + 6 * ((t * 1.6) % 1.0))
            cv2.circle(canvas, (tx, ty), 5, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, (tx, ty), 2, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, (tx, ty), ring_r, color, 1, cv2.LINE_AA)


# ==============================================================================
# 6. AURORA STUDIO BACKGROUND & AMBIENT PARTICLE SYSTEM
# ==============================================================================
class AuroraBackground:
    def __init__(self, width: int, height: int, theme: ThemePalette = OBSIDIAN_AURORA):
        self.W = width
        self.H = height
        self.theme = theme
        self.low_w, self.low_h = 240, 135
        yy, xx = np.mgrid[0:self.low_h, 0:self.low_w]
        self.nx = xx.astype(np.float32) / self.low_w
        self.ny = yy.astype(np.float32) / self.low_h

        dist_c = np.sqrt(((self.nx - 0.5) * 1.15) ** 2 + ((self.ny - 0.5) * 1.15) ** 2)
        self.vignette_low = np.clip(1.12 - 0.58 * (dist_c ** 1.6), 0.45, 1.0)[:, :, None].astype(np.float32)

        self.grid_mask = np.zeros((height, width, 3), dtype=np.uint8)
        step = max(28, int(width * 0.025))
        for gy in range(step // 2, height, step):
            for gx in range(step // 2, width, step):
                cv2.circle(self.grid_mask, (gx, gy), 1, (26, 22, 20), -1)

    def render(self, t: float) -> np.ndarray:
        base = np.zeros((self.low_h, self.low_w, 3), dtype=np.float32)
        base[:] = np.array(self.theme.bg_deep, dtype=np.float32)

        orbs = [
            (0.22 + 0.10 * math.sin(t * 0.25), 0.25 + 0.08 * math.cos(t * 0.31), 0.42, self.theme.cyan, 0.22),
            (0.78 + 0.09 * math.cos(t * 0.21), 0.32 + 0.11 * math.sin(t * 0.27), 0.48, self.theme.violet, 0.26),
            (0.50 + 0.14 * math.sin(t * 0.18 + 1.5), 0.82 + 0.07 * math.cos(t * 0.24), 0.45, self.theme.magenta, 0.16),
            (0.15 + 0.06 * math.cos(t * 0.29), 0.78 + 0.08 * math.sin(t * 0.22), 0.35, self.theme.emerald, 0.11),
        ]
        for ox, oy, rad, col, strength in orbs:
            d2 = ((self.nx - ox) ** 2 + (self.ny - oy) ** 2) / (rad ** 2)
            falloff = np.exp(-d2 * 2.2)[:, :, None] * strength
            base += np.array(col, dtype=np.float32).reshape(1, 1, 3) * falloff

        base *= self.vignette_low
        full = cv2.resize(np.clip(base, 0, 255).astype(np.uint8), (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        cv2.add(full, self.grid_mask, dst=full)
        return full


class ParticleSystem:
    def __init__(self, width: int, height: int, ambient_count: int = 36, seed: int = 42):
        self.W = width
        self.H = height
        rng = np.random.default_rng(seed)
        self.ambient = []
        colors = [OBSIDIAN_AURORA.cyan, OBSIDIAN_AURORA.violet, OBSIDIAN_AURORA.emerald, OBSIDIAN_AURORA.magenta]
        for i in range(ambient_count):
            self.ambient.append({
                "x": float(rng.uniform(0, width)),
                "y": float(rng.uniform(0, height)),
                "vx": float(rng.uniform(-12, 12)),
                "vy": float(rng.uniform(-22, -6)),
                "r": int(rng.integers(1, 4)),
                "phase": float(rng.uniform(0, 6.28)),
                "col": colors[i % len(colors)],
            })
        self.bursts = []

    def emit_burst(self, cx: float, cy: float, start_t: float, color: Tuple[int, int, int], count: int = 28):
        rng = np.random.default_rng(int(start_t * 1000) % 100000)
        for i in range(count):
            ang = (2 * math.pi * i / count) + float(rng.uniform(-0.18, 0.18))
            spd = float(rng.uniform(140, 480))
            self.bursts.append({
                "t0": start_t,
                "life": float(rng.uniform(0.7, 1.35)),
                "x0": cx,
                "y0": cy,
                "vx": math.cos(ang) * spd,
                "vy": math.sin(ang) * spd - 60.0,
                "r": int(rng.integers(2, 6)),
                "col": color if i % 3 != 0 else (255, 255, 255),
            })

    def draw(self, canvas: np.ndarray, t: float):
        for p in self.ambient:
            px = int((p["x"] + p["vx"] * t) % self.W)
            py = int((p["y"] + p["vy"] * t) % self.H)
            twinkle = 0.25 + 0.35 * (0.5 + 0.5 * math.sin(t * 2.2 + p["phase"]))
            c = tuple(int(v * twinkle) for v in p["col"])
            cv2.circle(canvas, (px, py), p["r"], c, -1, cv2.LINE_AA)

        for b in self.bursts:
            dt = t - b["t0"]
            if 0.0 <= dt <= b["life"]:
                u = dt / b["life"]
                fade = (1.0 - u) ** 1.5
                drag = 1.0 - 0.35 * u
                bx = int(b["x0"] + b["vx"] * dt * drag)
                by = int(b["y0"] + b["vy"] * dt * drag + 160.0 * dt * dt)
                if 0 <= bx < self.W and 0 <= by < self.H:
                    col = tuple(int(v * fade) for v in b["col"])
                    r = max(1, int(b["r"] * (1.0 - 0.4 * u)))
                    cv2.circle(canvas, (bx, by), r + 2, tuple(int(v * 0.35) for v in col), -1, cv2.LINE_AA)
                    cv2.circle(canvas, (bx, by), r, col, -1, cv2.LINE_AA)


# ==============================================================================
# 7. UI/UX ASSETS FOR "HOW TO CODE" YOUTUBE VIDEOS
# ==============================================================================

class ChapterTimelineHUD:
    """Top floating glass HUD bar displaying tutorial chapters & live progress."""
    def __init__(self, chapters: List[Tuple[str, float, float]], total_duration: float, theme=OBSIDIAN_AURORA):
        self.chapters = chapters
        self.total_duration = total_duration
        self.theme = theme

    def draw(self, canvas: np.ndarray, fonts: FontEngine, t: float, opacity: float = 1.0):
        if opacity <= 0.02:
            return
        H, W = canvas.shape[:2]
        bar_w = int(W * 0.84)
        bar_h = max(44, int(H * 0.048))
        bx = (W - bar_w) // 2
        by = max(12, int(H * 0.018))
        rect = AnimRect(bx, by, bar_w, bar_h)

        GlassUI.draw_glass_panel(
            canvas, rect, radius=bar_h // 2, tint_bgr=(30, 20, 16),
            opacity=0.82 * opacity, border_bgr=(110, 95, 90), shadow=True, blur_backdrop=True
        )

        prog = Easing.clamp01(t / max(1e-4, self.total_duration))
        pad = 24
        pw = int((bar_w - pad * 2) * prog)
        py = by + bar_h - 4
        if pw > 4:
            cv2.line(canvas, (bx + pad, py), (bx + pad + pw, py), self.theme.cyan, 2, cv2.LINE_AA)

        n = len(self.chapters)
        area_w = bar_w - int(W * 0.13)
        slot_w = area_w / max(1, n)
        f_sz = max(13, int(H * 0.0155))
        for idx, (label, s_t, e_t) in enumerate(self.chapters):
            cx = int(bx + 20 + idx * slot_w + slot_w * 0.48)
            active = s_t <= t < e_t or (idx == n - 1 and t >= s_t)
            done = t >= e_t
            if active:
                pill_w = int(slot_w * 0.88)
                pill_h = bar_h - 14
                pr = AnimRect(cx - pill_w * 0.5, by + 6, pill_w, pill_h)
                GlassUI.draw_glass_panel(
                    canvas, pr, radius=pill_h // 2, tint_bgr=(58, 38, 30),
                    opacity=0.92 * opacity, border_bgr=self.theme.cyan,
                    glow_bgr=self.theme.cyan, glow_alpha=0.18, blur_backdrop=False, shadow=False
                )
                col = self.theme.cyan
            elif done:
                col = self.theme.emerald
            else:
                col = self.theme.text_muted

            _, th = fonts.measure(label, "bold", f_sz)
            fonts.draw_text(canvas, label, cx, by + (bar_h - th) // 2 - 2, "bold", f_sz, col, opacity, align="center")

        mm, ss = int(t // 60), int(t % 60)
        tm, ts = int(self.total_duration // 60), int(self.total_duration % 60)
        tc = f"{mm:02d}:{ss:02d} / {tm:02d}:{ts:02d}"
        fonts.draw_text(
            canvas, tc, bx + bar_w - 22, by + (bar_h - f_sz) // 2 - 2,
            "mono", f_sz, self.theme.text_primary, opacity * 0.9, align="right"
        )


class HeroTitleSplash:
    """Kinetic 2040 Intro Title Card with glass badge, headline, and light sweep."""
    def __init__(self, badge: str, title: str, subtitle: str, tags: List[str], theme=OBSIDIAN_AURORA):
        self.badge = badge
        self.title = title
        self.subtitle = subtitle
        self.tags = tags
        self.theme = theme

    def draw(self, canvas: np.ndarray, fonts: FontEngine, rect: AnimRect, local_t: float, opacity: float = 1.0):
        if opacity <= 0.02:
            return
        x, y, w, h = rect.as_int()
        GlassUI.draw_glass_panel(
            canvas, rect, radius=26, tint_bgr=(34, 22, 18),
            opacity=0.84 * opacity, border_bgr=self.theme.cyan,
            glow_bgr=self.theme.violet, glow_alpha=0.22
        )

        sweep = ((local_t * 0.45) % 1.8) - 0.4
        sx = int(x + sweep * w)
        if x < sx < x + w - 40:
            H, W = canvas.shape[:2]
            sx0, sx1 = max(0, sx), min(W, sx + 50)
            sy0, sy1 = max(0, y + 6), min(H, y + h - 6)
            if sx0 < sx1 and sy0 < sy1:
                roi = canvas[sy0:sy1, sx0:sx1]
                cv2.addWeighted(roi, 1.0 - 0.06 * opacity, np.full_like(roi, (255, 245, 235)), 0.06 * opacity, 0, dst=roi)

        pad_x = int(w * 0.06)
        cur_y = y + int(h * 0.11)
        GlassUI.draw_pill(canvas, fonts, x + pad_x, cur_y, self.badge, self.theme.cyan, max(13, int(h * 0.036)), opacity)
        cur_y += int(h * 0.14)

        title_sz = max(26, int(h * 0.095))
        lines = fonts.wrap_text(self.title, int(w * 0.86), "bold", title_sz)
        for li, ln in enumerate(lines):
            col = self.theme.text_primary if li == 0 else self.theme.cyan
            fonts.draw_text(canvas, ln, x + pad_x, cur_y, "bold", title_sz, col, opacity, shadow=True)
            cur_y += int(title_sz * 1.24)

        cur_y += int(h * 0.03)
        sub_sz = max(16, int(h * 0.044))
        for ln in fonts.wrap_text(self.subtitle, int(w * 0.86), "reg", sub_sz):
            fonts.draw_text(canvas, ln, x + pad_x, cur_y, "reg", sub_sz, self.theme.text_muted, opacity)
            cur_y += int(sub_sz * 1.42)

        tag_x = x + pad_x
        tag_y = y + h - int(h * 0.16)
        tag_cols = [self.theme.emerald, self.theme.amber, self.theme.magenta]
        for idx, tg in enumerate(self.tags):
            pw = GlassUI.draw_pill(
                canvas, fonts, tag_x, tag_y, tg, tag_cols[idx % len(tag_cols)],
                max(12, int(h * 0.032)), opacity
            )
            tag_x += pw + 12


# --- Python Tokenizer for Syntax Highlighting ---
_PY_KEYWORDS = {
    "from", "import", "def", "class", "return", "if", "elif", "else",
    "for", "while", "in", "True", "False", "None", "and", "or", "not", "as"
}
_PY_BUILTINS = {"print", "len", "range", "int", "float", "str", "init", "cos", "sin"}
_PY_COLORAMA = {"Fore", "Style", "Back", "CYAN", "GREEN", "YELLOW", "MAGENTA", "RED", "BRIGHT", "RESET_ALL"}
_TOKEN_RE = re.compile(
    r'(#.*$)|'
    r'(f?"[^"]*"|f?\'[^\']*\')|'
    r'(\b\d+(?:\.\d+)?\b)|'
    r'(\b[A-Za-z_][A-Za-z0-9_]*\b)|'
    r'([()\[\]{}.,:+\-*/=<>!]+)|'
    r'(\s+)'
)


def tokenize_python_line(line: str, theme: ThemePalette = OBSIDIAN_AURORA) -> List[Tuple[str, Tuple[int, int, int]]]:
    tokens = []
    pos = 0
    for m in _TOKEN_RE.finditer(line):
        if m.start() > pos:
            tokens.append((line[pos:m.start()], theme.text_primary))
        txt = m.group(0)
        if m.group(1):
            col = theme.syn_cmt
        elif m.group(2):
            col = theme.syn_str
        elif m.group(3):
            col = theme.syn_num
        elif m.group(4):
            if txt in _PY_KEYWORDS:
                col = theme.syn_kw
            elif txt in _PY_COLORAMA:
                if txt == "CYAN": col = theme.col_cyan
                elif txt == "GREEN": col = theme.col_green
                elif txt == "YELLOW": col = theme.col_yellow
                elif txt == "MAGENTA": col = theme.col_magenta
                else: col = theme.syn_colorama
            elif txt in _PY_BUILTINS:
                col = theme.syn_fn
            else:
                col = theme.text_primary
        elif m.group(5):
            col = theme.syn_op
        else:
            col = theme.text_primary
        tokens.append((txt, col))
        pos = m.end()
    if pos < len(line):
        tokens.append((line[pos:], theme.text_primary))
    return tokens


class CodeEditorIDE:
    """
    2040 Futuristic IDE Editor Window with cached full-line syntax rendering:
    - 3 Red/Yellow/Green traffic-light dots
    - File tab, branch badge, and interactive 'Run' button
    - Full Python + Colorama syntax highlighting
    - Smooth typewriter reveal, scrolling, and Chunk Spotlight dimming!
    """
    def __init__(self, filename: str, code_lines: List[str], theme: ThemePalette = OBSIDIAN_AURORA):
        self.filename = filename
        self.lines = code_lines
        self.theme = theme
        self.tokenized = [tokenize_python_line(ln, theme) for ln in code_lines]
        self._line_cache: Dict[int, List[Tuple[np.ndarray, np.ndarray, List[int]]]] = {}
        self._last_run_btn_center = (0, 0)
        self._last_line_anchors: Dict[int, Tuple[int, int]] = {}

    def _get_cached_lines(self, fonts: FontEngine, fs: int) -> List[Tuple[np.ndarray, np.ndarray, List[int]]]:
        if fs in self._line_cache:
            return self._line_cache[fs]
        rendered = []
        for idx, line_str in enumerate(self.lines):
            if not line_str:
                rendered.append((np.zeros((4, 4, 3), dtype=np.uint8), np.zeros((4, 4), dtype=np.float32), [0]))
                continue
            char_x = [0]
            cur_x = 0
            tok_positions = []
            max_h = fs + 8
            for tok_txt, tok_col in self.tokenized[idx]:
                bgr_p, a_p = fonts.render_patch(tok_txt, "mono", fs, tok_col)
                adv_w, _ = fonts.measure(tok_txt, "mono", fs)
                tok_positions.append((cur_x, bgr_p, a_p))
                max_h = max(max_h, bgr_p.shape[0] + 2)
                for c_i in range(1, len(tok_txt) + 1):
                    sub_w, _ = fonts.measure(tok_txt[:c_i], "mono", fs)
                    char_x.append(cur_x + sub_w)
                cur_x += adv_w
            total_w = max(8, cur_x + 10)
            line_bgr = np.zeros((max_h, total_w, 3), dtype=np.uint8)
            line_a = np.zeros((max_h, total_w), dtype=np.float32)
            for tx, tbgr, ta in tok_positions:
                th, tw = tbgr.shape[:2]
                ex = min(total_w, tx + tw)
                ey = min(max_h, th)
                sub_tw = ex - tx
                if sub_tw > 0 and ey > 0:
                    m = ta[:ey, :sub_tw] > line_a[:ey, tx:ex]
                    line_bgr[:ey, tx:ex][m] = tbgr[:ey, :sub_tw][m]
                    line_a[:ey, tx:ex] = np.maximum(line_a[:ey, tx:ex], ta[:ey, :sub_tw])
            rendered.append((np.ascontiguousarray(line_bgr), np.ascontiguousarray(line_a), char_x))
        self._line_cache[fs] = rendered
        return rendered

    def get_run_button_pos(self) -> Tuple[int, int]:
        return self._last_run_btn_center

    def get_line_anchor(self, line_num_1based: int) -> Tuple[int, int]:
        return self._last_line_anchors.get(line_num_1based, (0, 0))

    def draw(
        self,
        canvas: np.ndarray,
        fonts: FontEngine,
        rect: AnimRect,
        t: float,
        typed_chars: int = 99999,
        scroll_lines: float = 0.0,
        highlight_range: Optional[Tuple[int, int]] = None,
        opacity: float = 1.0,
        run_hover: float = 0.0,
        run_click_pulse: float = 0.0,
        font_size: Optional[int] = None,
    ):
        if opacity <= 0.02:
            return
        x, y, w, h = rect.as_int()
        GlassUI.draw_glass_panel(
            canvas, rect, radius=20, tint_bgr=(30, 21, 17),
            opacity=0.88 * opacity, border_bgr=(125, 108, 100),
            glow_bgr=self.theme.cyan if run_click_pulse > 0.05 else self.theme.violet,
            glow_alpha=0.14 + 0.25 * run_click_pulse,
        )

        hdr_h = max(40, int(h * 0.078))
        GlassUI.draw_traffic_lights(canvas, x + 24, y + hdr_h // 2, spacing=20, radius=6, opacity=opacity, pulse_t=t)

        btn_w = max(84, int(w * 0.13))
        tab_x = x + 92
        tab_w = min(max(90, int(w * 0.28)), max(60, w - 120 - btn_w))
        tab_h = hdr_h - 12
        GlassUI.draw_glass_panel(
            canvas, AnimRect(tab_x, y + 6, tab_w, tab_h), radius=10, tint_bgr=(46, 33, 27),
            opacity=0.9 * opacity, border_bgr=self.theme.cyan,
            blur_backdrop=False, shadow=False, specular_top=False
        )
        cv2.circle(canvas, (tab_x + 16, y + hdr_h // 2 - 2), 4, self.theme.sky, -1, cv2.LINE_AA)
        cv2.circle(canvas, (tab_x + 20, y + hdr_h // 2 + 2), 4, self.theme.amber, -1, cv2.LINE_AA)
        tab_fs = max(13, int(hdr_h * 0.34))
        fonts.draw_text(canvas, self.filename, tab_x + 32, y + (hdr_h - tab_fs) // 2 - 2, "bold", tab_fs, self.theme.text_primary, opacity)

        btn_h = hdr_h - 14
        btn_x = x + w - btn_w - 16
        btn_y = y + 7
        self._last_run_btn_center = (btn_x + btn_w // 2, btn_y + btn_h // 2)
        btn_col = lerp_color((42, 165, 36), self.theme.emerald, 0.35 + 0.65 * max(run_hover, run_click_pulse))
        GlassUI.draw_glass_panel(
            canvas, AnimRect(btn_x, btn_y, btn_w, btn_h), radius=btn_h // 2,
            tint_bgr=(28, 70, 38), opacity=(0.88 + 0.12 * run_hover) * opacity,
            border_bgr=btn_col, glow_bgr=btn_col, glow_alpha=0.18 + 0.35 * max(run_hover, run_click_pulse),
            blur_backdrop=False, shadow=False
        )
        tri_x, tri_y = btn_x + 16, btn_y + btn_h // 2
        tri = np.array([[tri_x, tri_y - 5], [tri_x, tri_y + 5], [tri_x + 8, tri_y]], dtype=np.int32)
        cv2.fillPoly(canvas, [tri], btn_col, cv2.LINE_AA)
        fonts.draw_text(canvas, "Run", tri_x + 14, btn_y + (btn_h - tab_fs) // 2 - 2, "bold", tab_fs, (245, 255, 245), opacity)

        cv2.line(canvas, (x + 10, y + hdr_h), (x + w - 10, y + hdr_h), (65, 50, 45), 1)

        body_y = y + hdr_h + 12
        fs = font_size or max(13, min(22, int(w * 0.0205)))
        line_h = int(fs * 1.52)
        gutter_x = x + 22
        code_x = x + 64
        max_code_w = max(20, (x + w - 18) - code_x)

        cached_lines = self._get_cached_lines(fonts, fs)
        chars_left = max(0, int(typed_chars))
        caret_pos = None
        self._last_line_anchors.clear()
        H, W = canvas.shape[:2]

        for idx, line_str in enumerate(self.lines):
            ln_num = idx + 1
            if chars_left <= 0 and idx > 0:
                break
            draw_y = int(body_y + (idx - scroll_lines) * line_h)
            in_view = (body_y - line_h * 0.2) <= draw_y <= (y + h - line_h - 6)

            is_hl = True if highlight_range is None else (highlight_range[0] <= ln_num <= highlight_range[1])
            line_op = opacity * (1.0 if is_hl else 0.30)

            take_chars = min(len(line_str), chars_left)
            chars_left -= take_chars

            if in_view:
                self._last_line_anchors[ln_num] = (x + w - 8, draw_y + line_h // 2)
                if highlight_range is not None and is_hl:
                    hx0, hy0 = max(0, x + 8), max(0, draw_y - 2)
                    hx1, hy1 = min(W, x + w - 12), min(H, draw_y + line_h - 2)
                    if hx0 < hx1 and hy0 < hy1:
                        roi = canvas[hy0:hy1, hx0:hx1]
                        cv2.addWeighted(roi, 0.72, np.full_like(roi, (68, 42, 26)), 0.28, 0, dst=roi)
                    cv2.line(canvas, (x + 10, draw_y), (x + 10, draw_y + line_h - 4), self.theme.cyan, 3, cv2.LINE_AA)

                fonts.draw_text(
                    canvas, f"{ln_num:02d}", gutter_x, draw_y, "mono", max(11, fs - 2),
                    self.theme.cyan if (highlight_range and is_hl) else self.theme.text_muted,
                    line_op * 0.75
                )

                lbgr, la, char_x = cached_lines[idx]
                cut_px = min(max_code_w, char_x[min(take_chars, len(char_x) - 1)] + 4)
                if take_chars > 0 and cut_px > 2:
                    GlassUI.blend_patch(canvas, lbgr[:, :cut_px], la[:, :cut_px], code_x, draw_y, line_op)
                if chars_left == 0 and caret_pos is None:
                    cx_pos = code_x + char_x[min(take_chars, len(char_x) - 1)]
                    caret_pos = (min(x + w - 16, cx_pos + 2), draw_y)

            if take_chars == len(line_str) and chars_left > 0:
                chars_left -= 1

        if caret_pos is not None and typed_chars < 9999 and (math.sin(t * 7.0) > -0.2):
            cx, cy = caret_pos
            cv2.rectangle(canvas, (cx, cy + 2), (cx + 3, cy + fs + 2), self.theme.cyan, -1)


class LaymanCalloutCard:
    """Beginner-Friendly Plain-English Explanation Card with live Concept Mini-Visualizers."""
    def __init__(
        self,
        step_badge: str,
        title: str,
        bullets: List[str],
        accent_bgr: Tuple[int, int, int],
        target_line: int,
        widget_type: Optional[str] = None,
        theme: ThemePalette = OBSIDIAN_AURORA,
    ):
        self.step_badge = step_badge
        self.title = title
        self.bullets = bullets
        self.accent = accent_bgr
        self.target_line = target_line
        self.widget_type = widget_type
        self.theme = theme

    def _draw_mini_widget(self, canvas: np.ndarray, fonts: FontEngine, rect: AnimRect, t: float, opacity: float):
        x, y, w, h = rect.as_int()
        GlassUI.draw_glass_panel(
            canvas, rect, radius=14, tint_bgr=(24, 16, 14),
            opacity=0.85 * opacity, border_bgr=(90, 75, 70),
            blur_backdrop=False, shadow=False, specular_top=False
        )
        if self.widget_type == "colorama":
            swatches = [
                ("Fore.CYAN", self.theme.col_cyan),
                ("Fore.YELLOW", self.theme.col_yellow),
                ("Fore.MAGENTA", self.theme.col_magenta),
                ("Fore.GREEN", self.theme.col_green),
            ]
            cw = (w - 36) // 2
            ch = (h - 28) // 2
            for idx, (lbl, col) in enumerate(swatches):
                r, c = idx // 2, idx % 2
                px, py = x + 12 + c * (cw + 12), y + 10 + r * (ch + 8)
                pulse = 0.75 + 0.25 * math.sin(t * 3.5 - idx * 0.7)
                GlassUI.draw_glass_panel(
                    canvas, AnimRect(px, py, cw, ch), radius=10,
                    tint_bgr=(34, 24, 20), opacity=0.9 * opacity,
                    border_bgr=col, glow_bgr=col, glow_alpha=0.18 * pulse,
                    blur_backdrop=False, shadow=False, specular_top=False
                )
                cv2.circle(canvas, (px + 16, py + ch // 2), 6, col, -1, cv2.LINE_AA)
                fonts.draw_text(canvas, lbl, px + 30, py + ch // 2 - 9, "mono", max(12, int(ch * 0.36)), col, opacity)

        elif self.widget_type == "3d_cube":
            cx, cy = x + int(w * 0.24), y + h // 2
            rad = min(w * 0.16, h * 0.34)
            ang = t * 1.4
            ca, sa = math.cos(ang), math.sin(ang)
            cp, sp = math.cos(0.45), math.sin(0.45)
            pts2d = []
            for vx in (-1, 1):
                for vy in (-1, 1):
                    for vz in (-1, 1):
                        rx = vx * ca + vz * sa
                        rz = -vx * sa + vz * ca
                        ry = vy * cp - rz * sp
                        rz2 = vy * sp + rz * cp
                        sc = rad * 3.2 / (3.8 - rz2)
                        pts2d.append((int(cx + rx * sc), int(cy - ry * sc)))
            edges = [(0,1),(2,3),(4,5),(6,7),(0,2),(1,3),(4,6),(5,7),(0,4),(1,5),(2,6),(3,7)]
            for a, b in edges:
                cv2.line(canvas, pts2d[a], pts2d[b], self.theme.cyan, 2, cv2.LINE_AA)
            for p in pts2d:
                cv2.circle(canvas, p, 3, (255, 255, 255), -1, cv2.LINE_AA)
            fs = max(12, int(h * 0.14))
            steps_txt = ["1. Point (X, Y, Z)", "2. Rotate w/ cos & sin", "3. Project -> Screen"]
            for i, st in enumerate(steps_txt):
                col = self.theme.cyan if int(t * 1.2) % 3 == i else self.theme.text_primary
                fonts.draw_text(canvas, st, x + int(w * 0.46), y + 14 + i * int(h * 0.27), "bold", fs, col, opacity)

        elif self.widget_type == "toon_bands":
            fs = max(12, int(h * 0.15))
            fonts.draw_text(canvas, "Toon Lighting Snap:", x + 14, y + 10, "bold", fs, self.theme.text_primary, opacity)
            bands = [("Shadow", (130, 80, 70)), ("Midtone", (235, 190, 140)), ("Pop!", (255, 248, 235)), ("+ Ink", (255, 229, 0))]
            bw = (w - 40) // len(bands)
            bh = h - 46
            for i, (lbl, col) in enumerate(bands):
                bx, by = x + 14 + i * (bw + 4), y + 34
                cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), col, -1)
                cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (14, 12, 22), 2)
                tcol = (20, 20, 30) if i >= 1 else (245, 245, 255)
                fonts.draw_text(canvas, lbl, bx + bw // 2, by + bh // 2 - 8, "bold", max(11, fs - 1), tcol, opacity, align="center")

    def draw(self, canvas: np.ndarray, fonts: FontEngine, rect: AnimRect, target_xy: Tuple[int, int], local_t: float, global_t: float, opacity: float = 1.0):
        if opacity <= 0.02:
            return
        x, y, w, h = rect.as_int()
        beam_prog = Easing.ease_out_cubic(local_t / 0.7)
        if target_xy[0] > 0 and target_xy[1] > 0:
            GlassUI.draw_bezier_beam(
                canvas, (x + 2, y + int(h * 0.34)), target_xy,
                self.accent, progress=beam_prog, t=global_t, opacity=opacity
            )

        GlassUI.draw_glass_panel(
            canvas, rect, radius=22, tint_bgr=(34, 24, 20),
            opacity=0.90 * opacity, border_bgr=self.accent,
            glow_bgr=self.accent, glow_alpha=0.22
        )

        pad = int(w * 0.06)
        cur_y = y + int(h * 0.06)
        GlassUI.draw_pill(canvas, fonts, x + pad, cur_y, self.step_badge, self.accent, max(12, int(h * 0.036)), opacity)
        cur_y += int(h * 0.13)

        title_sz = max(20, int(h * 0.062))
        fonts.draw_text(canvas, self.title, x + pad, cur_y, "bold", title_sz, self.theme.text_primary, opacity, shadow=True)
        cur_y += int(title_sz * 1.45)

        bul_sz = max(13, int(h * 0.036))
        for b in self.bullets:
            lines = fonts.wrap_text(b, int(w - pad * 2 - 18), "reg", bul_sz)
            cv2.circle(canvas, (x + pad + 5, cur_y + bul_sz // 2 + 2), 4, self.accent, -1, cv2.LINE_AA)
            for ln in lines:
                fonts.draw_text(canvas, ln, x + pad + 18, cur_y, "reg", bul_sz, self.theme.text_primary, opacity * 0.92)
                cur_y += int(bul_sz * 1.35)
            cur_y += 6

        if self.widget_type:
            top_min = cur_y + 16
            bottom_pad = int(h * 0.045)
            avail_h = (y + h - bottom_pad) - top_min
            wh = min(int(h * 0.28), avail_h)
            if wh >= 64:
                wrect = AnimRect(x + pad, y + h - wh - bottom_pad, w - pad * 2, wh)
                self._draw_mini_widget(canvas, fonts, wrect, global_t, opacity)


class TerminalShellWindow:
    """2040 Terminal Shell Window with 3 dots & Colorama-colored log streaming."""
    def __init__(self, title: str, command: str, log_entries: List[dict], theme=OBSIDIAN_AURORA):
        self.title = title
        self.command = command
        self.log_entries = log_entries
        self.theme = theme

    def draw(self, canvas: np.ndarray, fonts: FontEngine, rect: AnimRect, term_t: float, global_t: float, opacity: float = 1.0):
        if opacity <= 0.02:
            return
        x, y, w, h = rect.as_int()
        GlassUI.draw_glass_panel(
            canvas, rect, radius=18, tint_bgr=self.theme.glass_dark,
            opacity=0.92 * opacity, border_bgr=(95, 85, 80),
            glow_bgr=self.theme.emerald, glow_alpha=0.14
        )
        hdr_h = max(36, int(h * 0.11))
        GlassUI.draw_traffic_lights(canvas, x + 22, y + hdr_h // 2, spacing=19, radius=6, opacity=opacity, pulse_t=global_t)
        t_sz = max(12, int(hdr_h * 0.34))
        fonts.draw_text(canvas, self.title, x + w // 2, y + (hdr_h - t_sz) // 2 - 2, "bold", t_sz, self.theme.text_muted, opacity, align="center")
        if w > 380:
            GlassUI.draw_pill(canvas, fonts, x + w - 12, y + 6, "colorama-tty", self.theme.col_magenta, max(11, t_sz - 2), opacity, align="right")
        cv2.line(canvas, (x + 10, y + hdr_h), (x + w - 10, y + hdr_h), (55, 45, 42), 1)

        fs = max(12, min(19, int(w * 0.021)))
        line_h = int(fs * 1.56)
        cur_x = x + 20
        cur_y = y + hdr_h + 14

        prompt = "➜  pybot3d "
        fonts.draw_text(canvas, prompt, cur_x, cur_y, "mono", fs, self.theme.col_cyan, opacity)
        adv_p, _ = fonts.measure(prompt, "mono", fs)
        cmd_chars = int(min(len(self.command), max(0.0, term_t) * 20.0))
        typed_cmd = self.command[:cmd_chars]
        fonts.draw_text(canvas, typed_cmd, cur_x + adv_p, cur_y, "mono", fs, self.theme.col_white, opacity)
        adv_c, _ = fonts.measure(typed_cmd, "mono", fs)
        caret_xy = (cur_x + adv_p + adv_c + 2, cur_y)
        cur_y += line_h + 4

        for entry in self.log_entries:
            if term_t < entry["t"]:
                continue
            if cur_y + line_h > y + h - 10:
                break
            lx = cur_x
            if "progress_dur" in entry:
                prog = Easing.clamp01((term_t - entry["t"]) / max(0.1, entry["progress_dur"]))
                segs = list(entry["segs"])
                bar_w = 12
                filled = int(round(prog * bar_w))
                bar_str = f"[{'█'*filled}{'░'*(bar_w-filled)}] {int(prog*100):3d}%"
                bar_col = self.theme.col_green if prog >= 0.99 else self.theme.col_yellow
                segs.append((bar_str, bar_col))
            else:
                segs = entry["segs"]

            for seg_txt, seg_col in segs:
                fonts.draw_text(canvas, seg_txt, lx, cur_y, "mono", fs, seg_col, opacity)
                aw, _ = fonts.measure(seg_txt, "mono", fs)
                lx += aw
            caret_xy = (lx + 4, cur_y)
            cur_y += line_h

        if math.sin(global_t * 6.5) > -0.2:
            cv2.rectangle(canvas, (caret_xy[0], caret_xy[1] + 2), (caret_xy[0] + 9, caret_xy[1] + fs + 2), self.theme.col_green, -1)


# ==============================================================================
# 8. REAL-TIME 3D CARTOON ROBOT RENDERER (CEL-SHADED + INK OUTLINE)
# ==============================================================================
def _make_rounded_box(sx: float, sy: float, sz: float, roundness: float = 0.42, subdiv: int = 3):
    verts, faces, vmap = [], [], {}
    def add_v(nx, ny, nz):
        key = (round(nx, 5), round(ny, 5), round(nz, 5))
        if key in vmap:
            return vmap[key]
        norm = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
        ux, uy, uz = nx / norm, ny / norm, nz / norm
        bx = (1.0 - roundness) * nx + roundness * ux
        by = (1.0 - roundness) * ny + roundness * uy
        bz = (1.0 - roundness) * nz + roundness * uz
        idx = len(verts)
        verts.append([bx * sx, by * sy, bz * sz])
        vmap[key] = idx
        return idx

    steps = np.linspace(-1.0, 1.0, subdiv + 1)
    face_defs = [
        (0, 1, 2,  1.0, False), (0, 1, 2, -1.0, True),
        (2, 1, 0,  1.0, True),  (2, 1, 0, -1.0, False),
        (0, 2, 1,  1.0, True),  (0, 2, 1, -1.0, False),
    ]
    for ua, va, fa, fv, flip in face_defs:
        grid = np.zeros((subdiv + 1, subdiv + 1), dtype=np.int32)
        for i, v in enumerate(steps):
            for j, u in enumerate(steps):
                p = [0.0, 0.0, 0.0]
                p[ua], p[va], p[fa] = u, v, fv
                grid[i, j] = add_v(p[0], p[1], p[2])
        for i in range(subdiv):
            for j in range(subdiv):
                v00, v10, v11, v01 = grid[i, j], grid[i, j + 1], grid[i + 1, j + 1], grid[i + 1, j]
                if not flip:
                    faces.append([v00, v10, v11]); faces.append([v00, v11, v01])
                else:
                    faces.append([v00, v11, v10]); faces.append([v00, v01, v11])
    return np.array(verts, dtype=np.float32), np.array(faces, dtype=np.int32)


def _make_sphere(radius: float, rings: int = 6, sectors: int = 10):
    verts, faces = [], []
    for r in range(rings + 1):
        phi = math.pi * r / rings
        y, rad = radius * math.cos(phi), radius * math.sin(phi)
        for s in range(sectors):
            theta = 2.0 * math.pi * s / sectors
            verts.append([rad * math.cos(theta), y, rad * math.sin(theta)])
    for r in range(rings):
        for s in range(sectors):
            ns = (s + 1) % sectors
            a, b, c, d = r * sectors + s, r * sectors + ns, (r + 1) * sectors + ns, (r + 1) * sectors + s
            if r != 0:
                faces.append([a, b, c])
            if r != rings - 1:
                faces.append([a, c, d])
    return np.array(verts, dtype=np.float32), np.array(faces, dtype=np.int32)


def _rot_ypr(yaw: float, pitch: float, roll: float = 0.0) -> np.ndarray:
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], dtype=np.float32)
    return Ry @ Rx @ Rz


class Cartoon3DBotRenderer:
    """Real-time software 3D Cel-Shaded Cartoon Robot rendered in NumPy + OpenCV."""
    def __init__(self):
        self.head_m = _make_rounded_box(0.84, 0.64, 0.64, 0.46, 3)
        self.visor_m = _make_rounded_box(0.68, 0.44, 0.14, 0.46, 2)
        self.ear_m = _make_rounded_box(0.15, 0.28, 0.22, 0.62, 2)
        self.stem_m = _make_rounded_box(0.05, 0.22, 0.05, 0.50, 1)
        self.bob_m = _make_sphere(0.15, 5, 10)
        self.body_m = _make_rounded_box(0.54, 0.48, 0.44, 0.52, 3)
        self.hand_m = _make_sphere(0.19, 5, 10)
        self.thruster_m = _make_rounded_box(0.24, 0.14, 0.24, 0.65, 2)

        self.light_dir = np.array([0.45, 0.72, 0.54], dtype=np.float32)
        self.light_dir /= np.linalg.norm(self.light_dir)
        self._morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self.last_tri_count = 0

    def render_into(
        self,
        canvas: np.ndarray,
        rect: AnimRect,
        t: float,
        mode: str = "toon",
        opacity: float = 1.0,
    ):
        x, y, w, h = rect.as_int()
        H, W = canvas.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(W, x + w), min(H, y + h)
        if x0 >= x1 or y0 >= y1 or opacity <= 0.02:
            return
        vw, vh = x1 - x0, y1 - y0
        view = canvas[y0:y1, x0:x1]

        cx, cy = vw * 0.5, vh * 0.47
        focal = min(vw, vh) * 0.92
        cam_dist = 4.6

        floor_y = -1.35
        grid_col = (95, 75, 45)
        for gx in np.linspace(-2.4, 2.4, 9):
            pts = []
            for gz in (-2.4, 2.4):
                zc = cam_dist - gz
                pts.append((int(cx + (gx / zc) * focal), int(cy - (floor_y / zc) * focal)))
            cv2.line(view, pts[0], pts[1], grid_col, 1, cv2.LINE_AA)
        for gz in np.linspace(-2.4, 2.4, 9):
            pts = []
            for gx in (-2.4, 2.4):
                zc = cam_dist - gz
                pts.append((int(cx + (gx / zc) * focal), int(cy - (floor_y / zc) * focal)))
            cv2.line(view, pts[0], pts[1], grid_col, 1, cv2.LINE_AA)

        bob = 0.09 * math.sin(t * 3.1)
        sh_y = int(cy - (floor_y / cam_dist) * focal)
        sh_rx = max(12, int(focal * (0.23 - 0.02 * bob)))
        sh_ry = max(5, int(sh_rx * 0.30))
        cv2.ellipse(view, (int(cx), sh_y), (sh_rx, sh_ry), 0, 0, 360, (12, 10, 16), -1, cv2.LINE_AA)
        ring_p = (t * 1.4) % 1.0
        cv2.ellipse(
            view, (int(cx), sh_y),
            (int(sh_rx * (0.4 + 0.85 * ring_p)), int(sh_ry * (0.4 + 0.85 * ring_p))),
            0, 0, 360, (int(255 * (1 - ring_p)), int(220 * (1 - ring_p)), 30), 2, cv2.LINE_AA
        )

        yaw = math.sin(t * 0.75) * 0.65 + t * 0.65
        pitch = 0.14 * math.sin(t * 1.6) - 0.08
        roll = 0.06 * math.sin(t * 2.1)
        R = _rot_ypr(yaw, pitch, roll)

        parts = [
            ("thruster", self.thruster_m, np.array([0.0, -0.92 + bob * 0.85, 0.0], np.float32), (110, 95, 90), (40, 30, 35)),
            ("body",     self.body_m,     np.array([0.0, -0.44 + bob * 0.85, 0.0], np.float32), (242, 226, 212), (85, 60, 95)),
            ("handL",    self.hand_m,     np.array([-0.82, -0.35 + 0.14 * math.sin(t * 4.2), 0.14], np.float32), (255, 215, 75), (90, 60, 120)),
            ("handR",    self.hand_m,     np.array([ 0.82, -0.35 + 0.14 * math.cos(t * 4.2), 0.14], np.float32), (255, 215, 75), (90, 60, 120)),
            ("head",     self.head_m,     np.array([0.0,  0.54 + bob, 0.0], np.float32), (252, 244, 236), (90, 65, 110)),
            ("earL",     self.ear_m,      np.array([-0.89, 0.54 + bob, 0.0], np.float32), (245, 95, 150), (90, 30, 80)),
            ("earR",     self.ear_m,      np.array([ 0.89, 0.54 + bob, 0.0], np.float32), (245, 95, 150), (90, 30, 80)),
            ("stem",     self.stem_m,     np.array([0.0,  1.24 + bob, 0.0], np.float32), (180, 170, 165), (70, 60, 75)),
            ("bobble",   self.bob_m,      np.array([0.0,  1.48 + bob, 0.0], np.float32), (255, 235, 35), (60, 120, 180)),
            ("visor",    self.visor_m,    np.array([0.0,  0.53 + bob, 0.56], np.float32), (48, 28, 24), (20, 10, 14)),
        ]

        transformed = []
        tri_total = 0
        for name, (verts, faces), offset, base_col, shad_col in parts:
            rv = (verts + offset) @ R.T
            center_z = float(np.mean(rv[:, 2]))
            transformed.append((center_z, name, rv, faces, base_col, shad_col))
        transformed.sort(key=lambda item: item[0])

        flame_p = (np.array([[0.0, -1.08 + bob * 0.85, 0.0]], np.float32) @ R.T)[0]
        fz = cam_dist - flame_p[2]
        fl_x, fl_y = int(cx + (flame_p[0] / fz) * focal), int(cy - (flame_p[1] / fz) * focal)
        fl_r = max(6, int(18 + 6 * math.sin(t * 18.0)))
        cv2.circle(view, (fl_x, fl_y + 6), fl_r + 6, (85, 55, 10), -1, cv2.LINE_AA)
        cv2.circle(view, (fl_x, fl_y + 4), fl_r, (255, 220, 40), -1, cv2.LINE_AA)
        cv2.circle(view, (fl_x, fl_y + 2), max(3, fl_r // 2), (255, 255, 240), -1, cv2.LINE_AA)

        for center_z, name, rv, faces, base_col, shad_col in transformed:
            p0, p1, p2 = rv[faces[:, 0]], rv[faces[:, 1]], rv[faces[:, 2]]
            normals = np.cross(p1 - p0, p2 - p0)
            nlen = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8
            nu = normals / nlen
            centroids = (p0 + p1 + p2) / 3.0
            view_vec = np.array([0.0, 0.0, cam_dist], dtype=np.float32) - centroids
            view_len = np.linalg.norm(view_vec, axis=1, keepdims=True) + 1e-8
            vu = view_vec / view_len
            front = np.sum(nu * vu, axis=1) > 0
            if not np.any(front):
                continue

            z_cam = cam_dist - rv[:, 2]
            px = cx + (rv[:, 0] / z_cam) * focal
            py = cy - (rv[:, 1] / z_cam) * focal
            proj = np.stack([px, py], axis=1).astype(np.int32)

            f_front = faces[front]
            n_front = nu[front]
            v_front = vu[front]
            order = np.argsort(centroids[front, 2])
            f_front, n_front, v_front = f_front[order], n_front[order], v_front[order]
            tri_total += len(f_front)

            if mode == "wireframe":
                for tri_idx in f_front:
                    cv2.polylines(view, [proj[tri_idx]], True, (255, 229, 0), 1, cv2.LINE_AA)
                continue

            used_pts = proj[f_front.reshape(-1)]
            bx0 = max(0, int(used_pts[:, 0].min()) - 6)
            by0 = max(0, int(used_pts[:, 1].min()) - 6)
            bx1 = min(vw, int(used_pts[:, 0].max()) + 7)
            by1 = min(vh, int(used_pts[:, 1].max()) + 7)
            if bx0 < bx1 and by0 < by1 and mode == "toon":
                sil = np.zeros((by1 - by0, bx1 - bx0), dtype=np.uint8)
                offset_xy = np.array([bx0, by0], dtype=np.int32)
                for tri_idx in f_front:
                    cv2.fillConvexPoly(sil, proj[tri_idx] - offset_xy, 255)
                sil_dil = cv2.dilate(sil, self._morph_kernel)
                out_mask = cv2.subtract(sil_dil, sil)
                view[by0:by1, bx0:bx1][out_mask > 0] = (18, 14, 28)

            ndotl = n_front @ self.light_dir
            ndotv = np.sum(n_front * v_front, axis=1)
            base_arr = np.array(base_col, dtype=np.float32)
            shad_arr = np.array(shad_col, dtype=np.float32)

            for i, tri_idx in enumerate(f_front):
                d = ndotl[i]
                if mode == "flat":
                    col = base_arr * (0.45 + 0.55 * max(0.0, d))
                else:
                    if d > 0.62:
                        col = np.clip(base_arr * 1.12 + 22, 0, 255)
                    elif d > 0.16:
                        col = base_arr
                    else:
                        col = base_arr * 0.52 + shad_arr * 0.48
                    if ndotv[i] < 0.34 and d > 0.05 and name != "visor":
                        col = col * 0.72 + np.array([255, 229, 80], dtype=np.float32) * 0.28
                cv2.fillConvexPoly(view, proj[tri_idx], tuple(int(c) for c in col), cv2.LINE_AA)

            if name == "visor":
                head_front_dir = (np.array([0.0, 0.0, 1.0], np.float32) @ R.T)
                if head_front_dir[2] > 0.18:
                    self._draw_visor_face(view, R, bob, cam_dist, focal, cx, cy, t)
            elif name == "body":
                chest_dir = (np.array([0.0, 0.0, 1.0], np.float32) @ R.T)
                if chest_dir[2] > 0.22:
                    cpts3 = np.array([
                        [0.0, -0.32 + bob * 0.85, 0.46],
                        [0.14, -0.44 + bob * 0.85, 0.46],
                        [0.0, -0.56 + bob * 0.85, 0.46],
                        [-0.14, -0.44 + bob * 0.85, 0.46],
                    ], np.float32) @ R.T
                    zc = cam_dist - cpts3[:, 2]
                    cpts2 = np.stack([cx + (cpts3[:, 0] / zc) * focal, cy - (cpts3[:, 1] / zc) * focal], axis=1).astype(np.int32)
                    cv2.fillConvexPoly(view, cpts2, (255, 230, 50), cv2.LINE_AA)
                    cv2.polylines(view, [cpts2], True, (255, 255, 255), 1, cv2.LINE_AA)

        self.last_tri_count = tri_total

    def _draw_visor_face(self, view, R, bob, cam_dist, focal, cx, cy, t):
        vz = 0.72
        blink = (t % 3.2) > 3.04
        happy = (int(t / 4.5) % 3) == 1

        def proj3(pts3):
            rp = pts3 @ R.T
            zc = cam_dist - rp[:, 2]
            return np.stack([cx + (rp[:, 0] / zc) * focal, cy - (rp[:, 1] / zc) * focal], axis=1).astype(np.int32)

        for ex in (-0.28, 0.28):
            if blink:
                ep = proj3(np.array([[ex - 0.10, 0.56 + bob, vz], [ex + 0.10, 0.56 + bob, vz]], np.float32))
                cv2.line(view, tuple(ep[0]), tuple(ep[1]), (255, 235, 60), 4, cv2.LINE_AA)
            elif happy:
                arc = np.array([[ex - 0.10, 0.53 + bob, vz], [ex, 0.62 + bob, vz], [ex + 0.10, 0.53 + bob, vz]], np.float32)
                ep = proj3(arc)
                cv2.polylines(view, [ep], False, (255, 235, 60), 4, cv2.LINE_AA)
            else:
                ec = proj3(np.array([[ex, 0.57 + bob, vz]], np.float32))[0]
                er = max(5, int(focal * 0.025))
                cv2.circle(view, tuple(ec), er + 3, (120, 95, 20), -1, cv2.LINE_AA)
                cv2.circle(view, tuple(ec), er, (255, 235, 60), -1, cv2.LINE_AA)
                cv2.circle(view, (ec[0] - 3, ec[1] - 3), max(2, er // 3), (255, 255, 255), -1, cv2.LINE_AA)

        if happy:
            for chx in (-0.42, 0.42):
                cp = proj3(np.array([[chx, 0.44 + bob, vz]], np.float32))[0]
                cv2.ellipse(view, tuple(cp), (max(4, int(focal * 0.015)), max(3, int(focal * 0.009))), 0, 0, 360, (165, 115, 255), -1, cv2.LINE_AA)

        smile3 = [[s, 0.39 + bob + (s * s) * 1.4, vz] for s in np.linspace(-0.18, 0.18, 7)]
        sp = proj3(np.array(smile3, np.float32))
        cv2.polylines(view, [sp], False, (180, 250, 120), 3, cv2.LINE_AA)


class OutputProgramWindow:
    """Open Application Window with 3 Red, Yellow, Green Dots + Live 3D Cartoon Viewport."""
    def __init__(self, app_title: str, bot_renderer: Cartoon3DBotRenderer, theme=OBSIDIAN_AURORA):
        self.app_title = app_title
        self.bot = bot_renderer
        self.theme = theme

    def draw(
        self,
        canvas: np.ndarray,
        fonts: FontEngine,
        rect: AnimRect,
        t: float,
        mode: str = "toon",
        opacity: float = 1.0,
        show_controls: bool = True,
    ):
        if opacity <= 0.02:
            return
        x, y, w, h = rect.as_int()
        GlassUI.draw_glass_panel(
            canvas, rect, radius=22, tint_bgr=(28, 19, 16),
            opacity=0.92 * opacity, border_bgr=self.theme.cyan,
            glow_bgr=self.theme.cyan, glow_alpha=0.20
        )

        hdr_h = max(38, int(h * 0.075))
        GlassUI.draw_traffic_lights(canvas, x + 24, y + hdr_h // 2, spacing=20, radius=6, opacity=opacity, pulse_t=t)
        t_sz = max(13, int(hdr_h * 0.35))
        fonts.draw_text(canvas, self.app_title, x + 94, y + (hdr_h - t_sz) // 2 - 2, "bold", t_sz, self.theme.text_primary, opacity)

        if w > 380:
            GlassUI.draw_pill(canvas, fonts, x + w - 16, y + 6, f"FPS: 60 | TRIS: {max(480, self.bot.last_tri_count)}", self.theme.emerald, max(11, t_sz - 2), opacity, align="right")

        cv2.line(canvas, (x + 10, y + hdr_h), (x + w - 10, y + hdr_h), (70, 58, 52), 1)

        foot_h = max(44, int(h * 0.09)) if (show_controls and h > 300) else 14
        vp_rect = AnimRect(x + 14, y + hdr_h + 10, w - 28, h - hdr_h - foot_h - 14)
        GlassUI.draw_glass_panel(
            canvas, vp_rect, radius=14, tint_bgr=(22, 14, 12),
            opacity=0.95 * opacity, border_bgr=(70, 58, 52),
            blur_backdrop=False, shadow=False, specular_top=False
        )
        self.bot.render_into(canvas, vp_rect, t, mode=mode, opacity=opacity)

        if show_controls and h > 300:
            by = y + h - foot_h + 4
            chips = [("Auto-Rotate: ON", self.theme.cyan), (f"Shader: {mode.upper()}", self.theme.magenta), ("Colorama Sync", self.theme.col_green)]
            cx = x + 18
            for lbl, col in chips:
                if cx + 140 > x + w - 16:
                    break
                pw = GlassUI.draw_pill(canvas, fonts, cx, by, lbl, col, max(11, int(foot_h * 0.28)), opacity)
                cx += pw + 10


# ==============================================================================
# 9. CURSOR OVERLAY, KEYSTROKE TOAST & OUTRO TEMPLATE
# ==============================================================================
class CursorOverlay:
    @staticmethod
    def draw(canvas: np.ndarray, x: float, y: float, click_t: Optional[float] = None, t: float = 0.0, opacity: float = 1.0):
        if opacity <= 0.05:
            return
        ix, iy = int(x), int(y)
        if click_t is not None and 0.0 <= (t - click_t) <= 0.65:
            u = (t - click_t) / 0.65
            rad = int(10 + 44 * Easing.ease_out_cubic(u))
            fade = 1.0 - u
            col = tuple(int(c * fade) for c in OBSIDIAN_AURORA.cyan)
            cv2.circle(canvas, (ix, iy), rad, col, 2, cv2.LINE_AA)
            cv2.circle(canvas, (ix, iy), max(3, rad // 2), (int(255 * fade), int(255 * fade), int(255 * fade)), 1, cv2.LINE_AA)

        pts = np.array([
            [ix, iy], [ix, iy + 22], [ix + 6, iy + 17],
            [ix + 11, iy + 26], [ix + 14, iy + 24],
            [ix + 9, iy + 15], [ix + 16, iy + 14]
        ], dtype=np.int32)
        cv2.fillPoly(canvas, [pts + 2], (10, 10, 18), cv2.LINE_AA)
        cv2.fillPoly(canvas, [pts], (255, 255, 255), cv2.LINE_AA)
        cv2.polylines(canvas, [pts], True, OBSIDIAN_AURORA.cyan, 1, cv2.LINE_AA)


class KeystrokeToast:
    @staticmethod
    def draw(canvas: np.ndarray, fonts: FontEngine, keys: str, action: str, x: int, y: int, opacity: float = 1.0):
        if opacity <= 0.02:
            return
        GlassUI.draw_pill(canvas, fonts, x, y, f"{keys}   •   {action}", OBSIDIAN_AURORA.amber, 16, opacity, dot=True)


class OutroEndCard:
    def __init__(self, headline: str, subtext: str, cta_text: str, theme=OBSIDIAN_AURORA):
        self.headline = headline
        self.subtext = subtext
        self.cta_text = cta_text
        self.theme = theme

    def draw(self, canvas: np.ndarray, fonts: FontEngine, bot_win: OutputProgramWindow, t: float, local_t: float, W: int, H: int):
        pop = Easing.ease_out_back(phase_progress(local_t, 0.0, 0.8))
        op = Easing.clamp01(local_t / 0.5)
        left_r = AnimRect.norm(W, H, 0.06, 0.18, 0.44, 0.64).scaled(0.88 + 0.12 * pop)
        right_r = AnimRect.norm(W, H, 0.53, 0.16, 0.41, 0.68).scaled(0.88 + 0.12 * pop)

        GlassUI.draw_glass_panel(
            canvas, left_r, radius=26, tint_bgr=(32, 22, 18),
            opacity=0.90 * op, border_bgr=self.theme.magenta,
            glow_bgr=self.theme.violet, glow_alpha=0.25
        )
        lx, ly, lw, lh = left_r.as_int()
        pad = int(lw * 0.08)
        GlassUI.draw_pill(canvas, fonts, lx + pad, ly + int(lh * 0.11), "END SCREEN • NEXT STEP", self.theme.emerald, max(13, int(lh * 0.036)), op)
        h_sz = max(26, int(lh * 0.09))
        fonts.draw_text(canvas, self.headline, lx + pad, ly + int(lh * 0.25), "bold", h_sz, self.theme.text_primary, op, shadow=True)
        s_sz = max(16, int(lh * 0.046))
        cy = ly + int(lh * 0.42)
        for ln in fonts.wrap_text(self.subtext, lw - pad * 2, "reg", s_sz):
            fonts.draw_text(canvas, ln, lx + pad, cy, "reg", s_sz, self.theme.text_muted, op)
            cy += int(s_sz * 1.45)

        pulse = 1.0 + 0.03 * math.sin(t * 5.0)
        cta_r = AnimRect(lx + pad, ly + int(lh * 0.68), lw - pad * 2, int(lh * 0.16)).scaled(pulse)
        GlassUI.draw_glass_panel(
            canvas, cta_r, radius=int(cta_r.h // 2), tint_bgr=(45, 22, 65),
            opacity=0.95 * op, border_bgr=self.theme.magenta,
            glow_bgr=self.theme.magenta, glow_alpha=0.35, blur_backdrop=False
        )
        cx, cy2, cw, ch = cta_r.as_int()
        c_sz = max(14, int(ch * 0.32))
        while c_sz > 11 and fonts.measure(self.cta_text, "bold", c_sz)[0] > cw * 0.88:
            c_sz -= 1
        _, c_th = fonts.measure(self.cta_text, "bold", c_sz)
        fonts.draw_text(canvas, self.cta_text, cx + cw // 2, cy2 + (ch - c_th) // 2 - 2, "bold", c_sz, (255, 250, 255), op, align="center")

        bot_win.draw(canvas, fonts, right_r, t, mode="toon", opacity=op, show_controls=True)


# ==============================================================================
# 10. REUSABLE HIGH-LEVEL SCENE TEMPLATES
# ==============================================================================
class SceneTemplates:
    @staticmethod
    def intro_hook(
        canvas: np.ndarray, fonts: FontEngine, splash: HeroTitleSplash,
        preview_win: OutputProgramWindow, t: float, local_t: float, dur: float, W: int, H: int
    ):
        enter = Easing.ease_out_back(phase_progress(local_t, 0.0, 0.85))
        exit_f = 1.0 - Easing.ease_in_cubic(phase_progress(local_t, dur - 0.65, dur))
        op = enter * exit_f
        slide_y = (1.0 - Easing.ease_out_cubic(phase_progress(local_t, 0.0, 0.8))) * 45.0

        left_r = AnimRect.norm(W, H, 0.055, 0.19, 0.49, 0.64).offset(0, slide_y).scaled(0.92 + 0.08 * enter)
        right_r = AnimRect.norm(W, H, 0.57, 0.16, 0.375, 0.70).offset(0, -slide_y * 0.6).scaled(0.92 + 0.08 * enter)
        splash.draw(canvas, fonts, left_r, local_t, opacity=op)
        preview_win.draw(canvas, fonts, right_r, t, mode="toon", opacity=op, show_controls=True)

    @staticmethod
    def explain_code_chunk(
        canvas: np.ndarray, fonts: FontEngine, ide: CodeEditorIDE, callout: LaymanCalloutCard,
        ide_rect: AnimRect, callout_rect: AnimRect, typed_chars: int, scroll_lines: float,
        highlight_range: Tuple[int, int], local_t: float, dur: float, global_t: float,
        ide_opacity: float = 1.0
    ):
        ide.draw(
            canvas, fonts, ide_rect, global_t,
            typed_chars=typed_chars, scroll_lines=scroll_lines,
            highlight_range=highlight_range, opacity=ide_opacity
        )
        c_in = Easing.ease_out_back(phase_progress(local_t, 0.35, 1.05))
        c_out = 1.0 - Easing.ease_in_cubic(phase_progress(local_t, dur - 0.55, dur))
        c_op = Easing.clamp01(phase_progress(local_t, 0.35, 0.8)) * c_out
        if c_op > 0.02:
            anim_cr = callout_rect.scaled(0.86 + 0.14 * c_in).offset((1.0 - c_in) * 35.0, 0)
            anchor = ide.get_line_anchor(callout.target_line)
            callout.draw(canvas, fonts, anim_cr, anchor, local_t - 0.35, global_t, opacity=c_op)


# ==============================================================================
# 11. EXAMPLE 2-MINUTE TUTORIAL VIDEO SCRIPT & MAIN GENERATOR
# ==============================================================================
TUTORIAL_CODE = [
    "import math, time",
    "from colorama import Fore, Style, init",
    "",
    "init(autoreset=True)",
    'print(Fore.CYAN + "[INIT] Booting PyBot 3D...")',
    "",
    "def log_step(tag, msg, color=Fore.GREEN):",
    '    print(f"{color}[{tag}] {Style.BRIGHT}{msg}")',
    "",
    "# --- Part 2: 3D Shape & Rotation Math ---",
    'BOT_PARTS = ["head", "visor", "ears", "body", "hands"]',
    "",
    "def rotate_3d(x, y, z, angle):",
    "    c, s = math.cos(angle), math.sin(angle)",
    "    nx = x * c + z * s",
    "    nz = -x * s + z * c",
    "    return nx, y, nz",
    "",
    "def project_2d(x, y, z, dist=4.6, scale=420):",
    "    px = (x / (dist - z)) * scale",
    "    py = -(y / (dist - z)) * scale",
    "    return int(px), int(py)",
    "",
    "# --- Part 3: Toon Shader & Main Loop ---",
    "def toon_shade(dot_light):",
    "    if dot_light > 0.60: return 1.15   # Pop Highlight",
    "    if dot_light > 0.15: return 1.00   # Base Cartoon",
    "    return 0.55                        # Cool Shadow",
    "",
    'log_step("MESH", f"Loaded {len(BOT_PARTS)} bot parts", Fore.YELLOW)',
    'log_step("DONE", "Opening 3D Cartoon Window!", Fore.MAGENTA)',
    "",
    "angle = 0.0",
    "while True:",
    "    draw_cartoon_bot(BOT_PARTS, angle, toon_shade)",
    "    angle += 0.04",
]


def _char_count_up_to_line(lines: List[str], line_1based: int) -> int:
    return sum(len(lines[i]) + 1 for i in range(min(len(lines), line_1based)))


def generate_tutorial_video(
    output_path: str = "pybot_tutorial_2040.mp4",
    mode: str = "full",
    res: str = "1080p",
    fps: int = 30,
    snapshot_dir: Optional[str] = None,
):
    W, H = (1920, 1080) if res == "1080p" else (1280, 720)
    time_scale = 1.0 if mode == "full" else 0.20
    total_dur = 120.0 * time_scale
    total_frames = int(round(total_dur * fps))

    ConsoleLogger.info("STUDIO", f"Initializing 2040 UI/UX Studio ({W}x{H} @ {fps}fps, {total_dur:.1f}s, mode={mode})")
    ConsoleLogger.info("COLORAMA", f"Colorama native={HAS_COLORAMA} | TrueType Pillow={HAS_PIL}")

    fonts = FontEngine()
    bg = AuroraBackground(W, H)
    particles = ParticleSystem(W, H, ambient_count=36)
    bot_renderer = Cartoon3DBotRenderer()
    bot_window = OutputProgramWindow("PyBot 3D Studio  •  Cartoon Engine", bot_renderer)

    chapters = [
        ("01 Intro", 0.0, 8.5),
        ("02 Colorama", 8.5, 28.0),
        ("03 3D Math", 28.0, 50.0),
        ("04 Toon Shader", 50.0, 70.0),
        ("05 Compile & 3D", 70.0, 120.0),
    ]
    hud = ChapterTimelineHUD(chapters, 120.0)

    splash = HeroTitleSplash(
        badge="PYTHON FOR BEGINNERS  •  0 TO 3D",
        title="Build a 3D Cartoon Bot in Python",
        subtitle="Learn step-by-step: colorful Colorama terminal logs, simple 3D spin math, and crisp cartoon shading!",
        tags=["Python 3", "Colorama Logs", "Live 3D Toon Bot"],
    )

    ide = CodeEditorIDE("cartoon_bot.py", TUTORIAL_CODE)

    callout_1 = LaymanCalloutCard(
        step_badge="PART 1  •  SETUP & COLORAMA",
        title="Make Your Terminal Pop!",
        bullets=[
            "Colorama lets Python print bright cyan, yellow, and green messages instead of boring plain text.",
            "Our log_step() helper gives instant color-coded feedback while your 3D app builds!",
        ],
        accent_bgr=OBSIDIAN_AURORA.cyan,
        target_line=2,
        widget_type="colorama",
    )
    callout_2 = LaymanCalloutCard(
        step_badge="PART 2  •  3D SHAPE & SPIN",
        title="Spinning Dots in 3D Space",
        bullets=[
            "Every 3D character is just (X, Y, Z) points! Cosine and Sine smoothly spin those points around Y.",
            "project_2d() divides by depth (dist - z) so closer parts look bigger!",
        ],
        accent_bgr=OBSIDIAN_AURORA.violet,
        target_line=13,
        widget_type="3d_cube",
    )
    callout_3 = LaymanCalloutCard(
        step_badge="PART 3  •  CARTOON SHADING",
        title="Snap Shadows Into Toon Bands",
        bullets=[
            "Instead of smooth blurry shading, toon_shade() snaps light into 3 crisp cartoon tones!",
            "Pair that with a thick dark ink outline and our robot immediately looks hand-drawn.",
        ],
        accent_bgr=OBSIDIAN_AURORA.magenta,
        target_line=25,
        widget_type="toon_bands",
    )

    term_logs = [
        {"t": 2.0, "segs": [("[INIT] ", OBSIDIAN_AURORA.col_cyan), ("Booting PyBot 3D Engine...", OBSIDIAN_AURORA.col_white)]},
        {"t": 3.4, "segs": [("[MESH] ", OBSIDIAN_AURORA.col_yellow), ("Loaded 5 bot parts (720 tris)", OBSIDIAN_AURORA.col_white)]},
        {"t": 4.8, "segs": [("[TOON] ", OBSIDIAN_AURORA.col_magenta), ("3-Band Cel Shader + Ink Outline active", OBSIDIAN_AURORA.col_white)]},
        {"t": 6.4, "segs": [("[BUILD] ", OBSIDIAN_AURORA.col_green), ("Compiling ", OBSIDIAN_AURORA.col_white)], "progress_dur": 3.8},
        {"t": 10.6, "segs": [("[DONE] ", OBSIDIAN_AURORA.col_green), ("Launching 3D Cartoon Window!", OBSIDIAN_AURORA.col_cyan)]},
    ]
    terminal = TerminalShellWindow("zsh  —  python3 cartoon_bot.py", "python3 cartoon_bot.py", term_logs)
    outro = OutroEndCard(
        headline="You Built a 3D Bot!",
        subtext="Grab the complete reusable 2040 UI/UX OpenCV library + Colorama 3D script in the description!",
        cta_text="SUBSCRIBE  •  MORE PYTHON VISUALS",
    )

    particles.emit_burst(W * 0.70, H * 0.50, 88.0, OBSIDIAN_AURORA.cyan, count=34)
    particles.emit_burst(W * 0.70, H * 0.50, 88.25, OBSIDIAN_AURORA.magenta, count=26)

    ide_explain_rect = AnimRect.norm(W, H, 0.045, 0.105, 0.505, 0.825)
    callout_rect = AnimRect.norm(W, H, 0.585, 0.165, 0.370, 0.695)
    ide_compile_rect = AnimRect.norm(W, H, 0.040, 0.105, 0.460, 0.825)
    term_compile_rect = AnimRect.norm(W, H, 0.520, 0.125, 0.440, 0.480)
    ide_dock_rect = AnimRect.norm(W, H, 0.035, 0.105, 0.390, 0.415)
    term_dock_rect = AnimRect.norm(W, H, 0.035, 0.540, 0.390, 0.390)
    program_hero_rect = AnimRect.norm(W, H, 0.445, 0.105, 0.520, 0.825)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {output_path}")

    if snapshot_dir:
        os.makedirs(snapshot_dir, exist_ok=True)
    snap_targets = {5.0: "01_intro", 18.0: "02_colorama", 39.0: "03_3d_math", 60.0: "04_toon_shader", 81.0: "05_terminal_compile", 98.0: "06_live_3d_program", 115.0: "07_outro"}
    snapped = set()

    t_start = time.time()
    c_end1 = _char_count_up_to_line(TUTORIAL_CODE, 9)
    c_end2 = _char_count_up_to_line(TUTORIAL_CODE, 22)
    c_end3 = _char_count_up_to_line(TUTORIAL_CODE, len(TUTORIAL_CODE))

    for f_idx in range(total_frames):
        real_t = f_idx / fps
        vt = real_t / time_scale
        frame = bg.render(vt)

        if vt < 8.5:
            scene_lbl = "01 Intro Hook"
            SceneTemplates.intro_hook(frame, fonts, splash, bot_window, vt, vt, 8.5, W, H)

        elif vt < 28.0:
            scene_lbl = "02 Part 1: Colorama"
            lt = vt - 8.5
            enter = Easing.ease_out_cubic(phase_progress(lt, 0.0, 0.75))
            r = ide_explain_rect.scaled(0.93 + 0.07 * enter).offset(0, (1.0 - enter) * 30.0)
            typed = int(lerp(40, c_end1, Easing.ease_out_cubic(phase_progress(lt, 0.2, 6.5))))
            SceneTemplates.explain_code_chunk(
                frame, fonts, ide, callout_1, r, callout_rect,
                typed, 0.0, (2, 9), lt, 19.5, vt, ide_opacity=enter
            )

        elif vt < 50.0:
            scene_lbl = "03 Part 2: 3D Math"
            lt = vt - 28.0
            scroll = lerp(0.0, 6.5, Easing.ease_in_out_cubic(phase_progress(lt, 0.0, 1.4)))
            typed = int(lerp(c_end1, c_end2, Easing.ease_out_cubic(phase_progress(lt, 0.4, 8.0))))
            SceneTemplates.explain_code_chunk(
                frame, fonts, ide, callout_2, ide_explain_rect, callout_rect,
                typed, scroll, (10, 22), lt, 22.0, vt, ide_opacity=1.0
            )

        elif vt < 70.0:
            scene_lbl = "04 Part 3: Toon Shader"
            lt = vt - 50.0
            scroll = lerp(6.5, 13.5, Easing.ease_in_out_cubic(phase_progress(lt, 0.0, 1.4)))
            typed = int(lerp(c_end2, c_end3, Easing.ease_out_cubic(phase_progress(lt, 0.4, 8.0))))
            SceneTemplates.explain_code_chunk(
                frame, fonts, ide, callout_3, ide_explain_rect, callout_rect,
                typed, scroll, (24, 36), lt, 20.0, vt, ide_opacity=1.0
            )

        elif vt < 88.0:
            scene_lbl = "05 Compile & Colorama"
            lt = vt - 70.0
            morph_u = phase_progress(lt, 3.2, 4.4)
            cur_ide_r = ide_explain_rect.lerp(ide_compile_rect, morph_u)
            scroll = lerp(13.5, 4.0, Easing.ease_in_out_cubic(phase_progress(lt, 0.0, 1.5)))

            hover = Easing.clamp01(phase_progress(lt, 1.4, 2.1)) * (1.0 - phase_progress(lt, 3.5, 4.2))
            click_pulse = 1.0 - phase_progress(lt, 2.3, 3.4) if lt >= 2.3 else 0.0
            ide.draw(
                frame, fonts, cur_ide_r, vt, typed_chars=c_end3,
                scroll_lines=scroll, highlight_range=None, opacity=1.0,
                run_hover=hover, run_click_pulse=click_pulse
            )

            if lt >= 3.4:
                t_pop = Easing.ease_out_back(phase_progress(lt, 3.4, 4.3))
                t_op = Easing.clamp01((lt - 3.4) / 0.45)
                tr = term_compile_rect.scaled(0.86 + 0.14 * t_pop).offset(0, (1.0 - t_pop) * 35)
                terminal.draw(frame, fonts, tr, lt - 3.8, vt, opacity=t_op)

                if lt >= 9.0:
                    pre_op = Easing.clamp01((lt - 9.0) / 0.7)
                    pre_r = AnimRect.norm(W, H, 0.520, 0.630, 0.440, 0.295)
                    GlassUI.draw_glass_panel(
                        frame, pre_r, radius=18, tint_bgr=(30, 20, 18), opacity=0.84 * pre_op,
                        border_bgr=OBSIDIAN_AURORA.violet, glow_bgr=OBSIDIAN_AURORA.cyan, glow_alpha=0.15
                    )
                    px, py, pw, ph = pre_r.as_int()
                    GlassUI.draw_pill(frame, fonts, px + 18, py + 18, "PREPARING 3D MESH...", OBSIDIAN_AURORA.cyan, max(11, int(ph * 0.044)), pre_op)
                    bot_renderer.render_into(frame, AnimRect(px + pw * 0.44, py + 10, pw * 0.52, ph - 18), vt, mode="wireframe", opacity=pre_op)

            if lt < 4.0:
                rx, ry = ide.get_run_button_pos()
                c_u = Easing.ease_in_out_cubic(phase_progress(lt, 0.2, 2.0))
                cx, cy = lerp(W * 0.25, rx, c_u), lerp(H * 0.72, ry, c_u)
                CursorOverlay.draw(frame, cx, cy, click_t=72.3, t=vt, opacity=1.0 - phase_progress(lt, 3.2, 4.0))

            if 2.3 <= lt <= 6.2:
                toast_op = min(Easing.clamp01((lt - 2.3) / 0.3), 1.0 - phase_progress(lt, 5.5, 6.2))
                KeystrokeToast.draw(frame, fonts, "Ctrl + Enter", "Run cartoon_bot.py", int(W * 0.04), int(H * 0.935), toast_op)

        elif vt < 110.0:
            scene_lbl = "06 Live 3D Cartoon Bot"
            lt = vt - 88.0
            dock_u = phase_progress(lt, 0.0, 1.1)
            cur_ide = ide_compile_rect.lerp(ide_dock_rect, dock_u)
            cur_term = term_compile_rect.lerp(term_dock_rect, dock_u)

            fade_out = 1.0 - Easing.ease_in_cubic(phase_progress(lt, 21.2, 22.0))
            ide.draw(frame, fonts, cur_ide, vt, typed_chars=c_end3, scroll_lines=22.0, highlight_range=(33, 36), opacity=fade_out, font_size=max(11, int(H * 0.0135)))
            terminal.draw(frame, fonts, cur_term, 18.0 + lt, vt, opacity=fade_out)

            w_pop = Easing.ease_out_back(phase_progress(lt, 0.1, 1.05))
            w_op = Easing.clamp01(lt / 0.45) * fade_out
            hero_r = program_hero_rect.scaled(0.85 + 0.15 * w_pop)
            render_mode = "wireframe" if lt < 1.8 else ("flat" if lt < 3.4 else "toon")
            bot_window.draw(frame, fonts, hero_r, vt, mode=render_mode, opacity=w_op, show_controls=True)

            if 0.6 <= lt <= 6.0:
                lbl = "STAGE 1: 3D WIREFRAME" if render_mode == "wireframe" else ("STAGE 2: FLAT SHADING" if render_mode == "flat" else "STAGE 3: TOON SHADER + INK!")
                col = OBSIDIAN_AURORA.amber if render_mode != "toon" else OBSIDIAN_AURORA.emerald
                GlassUI.draw_pill(frame, fonts, int(hero_r.x + 22), int(hero_r.y + hero_r.h - 92), lbl, col, 15, w_op)

        else:
            scene_lbl = "07 Outro CTA"
            lt = vt - 110.0
            outro.draw(frame, fonts, bot_window, vt, lt, W, H)

        particles.draw(frame, vt)
        hud_op = Easing.clamp01(vt / 0.8) * (1.0 - phase_progress(vt, 118.8, 120.0))
        hud.draw(frame, fonts, vt, opacity=hud_op)

        writer.write(frame)

        if snapshot_dir:
            for st_t, st_name in snap_targets.items():
                if st_name not in snapped and vt >= st_t:
                    snapped.add(st_name)
                    cv2.imwrite(os.path.join(snapshot_dir, f"{st_name}.png"), frame)

        if f_idx % max(1, fps // 2) == 0 or f_idx == total_frames - 1:
            ConsoleLogger.progress(f_idx + 1, total_frames, time.time() - t_start, scene_lbl)

    writer.release()
    print()
    elapsed = time.time() - t_start
    ConsoleLogger.success("DONE", f"Generated '{output_path}' ({total_frames} frames) in {elapsed:.2f}s ({total_frames/max(0.01, elapsed):.1f} fps render)")


def main():
    parser = argparse.ArgumentParser(description="2040 Coding YouTube UI/UX Asset Studio & Video Generator")
    parser.add_argument("--out", default="pybot_tutorial_2040.mp4", help="Output MP4 file path")
    parser.add_argument("--mode", choices=["full", "preview"], default="full", help="'full' = 2-min (120s) video, 'preview' = 24s showcase")
    parser.add_argument("--res", choices=["1080p", "720p"], default="1080p", help="Output video resolution")
    parser.add_argument("--fps", type=int, default=30, help="Frames per second")
    parser.add_argument("--snapshots", default=None, help="Optional directory to save PNG stills of each scene")
    args = parser.parse_args()

    generate_tutorial_video(
        output_path=args.out,
        mode=args.mode,
        res=args.res,
        fps=args.fps,
        snapshot_dir=args.snapshots,
    )


if __name__ == "__main__":
    main()

