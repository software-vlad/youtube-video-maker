"""
Pro OpenCV Graphic Design & Illustration YouTube Channel Suite
=============================================================
A complete single-file Python + OpenCV library and automated video studio for
creating high-retention, piece-by-piece graphic design & illustration tutorials
(16:9 YouTube, 9:16 Shorts/Reels, 1:1 Square).

Run directly (`python design_studio_suite.py`) to render the flagship 4-style
example video, 1280x720 YouTube thumbnail, and visual storyboard contact sheet,
or import the classes to build custom channel episodes.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import tempfile
import time
import wave
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


# =============================================================================
# 1. CONFIGURATION, FORMAT PRESETS & COLOR UTILITIES
# =============================================================================

class FormatPreset(Enum):
    YOUTUBE_1080P = (1920, 1080, "16:9")
    YOUTUBE_720P = (1280, 720, "16:9")
    SHORTS_1080P = (1080, 1920, "9:16")
    SHORTS_720P = (720, 1280, "9:16")
    SQUARE_1080 = (1080, 1080, "1:1")

    @property
    def width(self) -> int:
        return self.value[0]

    @property
    def height(self) -> int:
        return self.value[1]

    @property
    def aspect_name(self) -> str:
        return self.value[2]

    @property
    def is_vertical(self) -> bool:
        return self.height > self.width

    @property
    def is_square(self) -> bool:
        return self.width == self.height


@dataclass
class StudioConfig:
    format_preset: FormatPreset = FormatPreset.YOUTUBE_720P
    fps: int = 30
    pure_opencv: bool = False
    enable_audio: bool = True
    render_thumbnail: bool = True
    export_storyboard: bool = True
    output_video: str = "design_styles_masterclass.mp4"
    output_thumb: str = "design_styles_thumbnail.png"
    output_storyboard: str = "design_styles_storyboard.png"
    channel_name: str = "ATELIER LAB"
    channel_handle: str = "@ATELIER.DESIGN"
    seed: int = 42
    verbose: bool = True


def hex_bgr(hex_str: str) -> Tuple[int, int, int]:
    h = hex_str.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


def lerp_color(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t = max(0.0, min(1.0, float(t)))
    return tuple(int(round(c1[i] + (c2[i] - c1[i]) * t)) for i in range(3))  # type: ignore


# =============================================================================
# 2. MOTION & EASING ENGINE
# =============================================================================

class Ease:
    @staticmethod
    def clamp01(t: float) -> float:
        return 0.0 if t <= 0.0 else (1.0 if t >= 1.0 else float(t))

    @staticmethod
    def linear(t: float) -> float:
        return Ease.clamp01(t)

    @staticmethod
    def smoothstep(t: float) -> float:
        t = Ease.clamp01(t)
        return t * t * (3.0 - 2.0 * t)

    @staticmethod
    def in_out_cubic(t: float) -> float:
        t = Ease.clamp01(t)
        return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0

    @staticmethod
    def out_expo(t: float) -> float:
        t = Ease.clamp01(t)
        return 1.0 if t >= 1.0 else 1.0 - (2.0 ** (-10.0 * t))

    @staticmethod
    def out_back(t: float, s: float = 1.70158) -> float:
        t = Ease.clamp01(t)
        u = t - 1.0
        return 1.0 + (s + 1.0) * (u ** 3) + s * (u ** 2)

    @staticmethod
    def remap(val: float, a: float, b: float, ease_fn: Optional[Callable[[float], float]] = None) -> float:
        if b == a:
            return 1.0 if val >= b else 0.0
        t = Ease.clamp01((val - a) / (b - a))
        return ease_fn(t) if ease_fn else t


# =============================================================================
# 3. CACHED TYPOGRAPHY ENGINE (TTF + PURE OPENCV HERSHEY FALLBACK)
# =============================================================================

class TypographyEngine:
    FONT_CANDIDATES = {
        "bold": [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ],
        "regular": [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ],
        "mono": [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf",
            "C:/Windows/Fonts/consolab.ttf",
            "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
        ],
    }

    def __init__(self, pure_opencv: bool = False, max_cache: int = 2400):
        self.pure_opencv = pure_opencv or (not HAS_PIL)
        self.max_cache = max_cache
        self._font_paths: Dict[str, Optional[str]] = {}
        self._ttf_cache: Dict[Tuple[str, int], object] = {}
        self._mask_cache: Dict[Tuple, np.ndarray] = {}
        if not self.pure_opencv:
            for role, paths in self.FONT_CANDIDATES.items():
                self._font_paths[role] = next((p for p in paths if os.path.exists(p)), None)
            if not any(self._font_paths.values()):
                self.pure_opencv = True

    def _get_ttf(self, role: str, size: int):
        size = max(8, int(round(size)))
        key = (role, size)
        if key not in self._ttf_cache:
            path = self._font_paths.get(role) or self._font_paths.get("bold") or self._font_paths.get("regular")
            if path is None:
                return None
            self._ttf_cache[key] = ImageFont.truetype(path, size)
        return self._ttf_cache[key]

    def _render_mask_opencv(self, text: str, role: str, size: int, tracking: int) -> np.ndarray:
        ss = 2
        face = cv2.FONT_HERSHEY_DUPLEX if role == "mono" else cv2.FONT_HERSHEY_SIMPLEX
        fscale = max(0.25, (size / 30.0) * ss)
        thick = max(1, int(round((size / (14.0 if role == "bold" else 22.0)) * ss)))
        trk = int(round(tracking * ss))

        if trk == 0:
            (tw, th), base = cv2.getTextSize(text, face, fscale, thick)
            pad = 6 * ss
            canvas = np.zeros((max(4, th + base + pad * 2), max(4, tw + pad * 2)), dtype=np.uint8)
            cv2.putText(canvas, text, (pad, pad + th), face, fscale, 255, thick, cv2.LINE_AA)
        else:
            widths, max_h, max_b = [], 0, 0
            for ch in text:
                (cw_i, ch_i), b_i = cv2.getTextSize(ch, face, fscale, thick)
                widths.append((ch, max(cw_i, int(8 * fscale)) if ch == " " else cw_i))
                max_h, max_b = max(max_h, ch_i), max(max_b, b_i)
            pad = 6 * ss
            tot_w = sum(w for _, w in widths) + trk * max(0, len(widths) - 1)
            canvas = np.zeros((max(4, max_h + max_b + pad * 2), max(4, tot_w + pad * 2)), dtype=np.uint8)
            cx = pad
            for ch, cw_i in widths:
                cv2.putText(canvas, ch, (cx, pad + max_h), face, fscale, 255, thick, cv2.LINE_AA)
                cx += cw_i + trk

        ys, xs = np.where(canvas > 0)
        if len(xs) == 0:
            return np.zeros((max(2, size), max(2, len(text) * size // 2)), dtype=np.float32)
        crop = canvas[max(0, int(ys.min()) - 2):min(canvas.shape[0], int(ys.max()) + 3),
                      max(0, int(xs.min()) - 2):min(canvas.shape[1], int(xs.max()) + 3)]
        down = cv2.resize(crop, (max(1, crop.shape[1] // ss), max(1, crop.shape[0] // ss)), interpolation=cv2.INTER_AREA)
        return down.astype(np.float32) / 255.0

    def _render_mask_ttf(self, text: str, role: str, size: int, tracking: int) -> np.ndarray:
        font = self._get_ttf(role, size)
        if font is None:
            return self._render_mask_opencv(text, role, size, tracking)
        if tracking == 0:
            bb = font.getbbox(text)
            img = Image.new("L", (max(2, bb[2] - bb[0] + 6), max(2, bb[3] - bb[1] + 6)), 0)
            ImageDraw.Draw(img).text((-bb[0] + 3, -bb[1] + 3), text, fill=255, font=font)
        else:
            advs = [font.getlength(c) for c in text]
            bbs = [font.getbbox(c) for c in text]
            top = min((b[1] for b in bbs), default=0)
            bot = max((b[3] for b in bbs), default=size)
            img = Image.new("L", (max(2, int(math.ceil(sum(advs) + tracking * max(0, len(text) - 1))) + 8),
                                  max(2, int(math.ceil(bot - top)) + 8)), 0)
            draw, cx = ImageDraw.Draw(img), 3.0
            for ch, adv in zip(text, advs):
                draw.text((cx, -top + 3), ch, fill=255, font=font)
                cx += adv + tracking
        arr = np.array(img, dtype=np.float32) / 255.0
        ys, xs = np.where(arr > 0.01)
        if len(xs) == 0:
            return np.zeros((max(2, size // 2), max(2, len(text) * size // 3)), dtype=np.float32)
        return arr[max(0, int(ys.min()) - 1):min(arr.shape[0], int(ys.max()) + 2),
                   max(0, int(xs.min()) - 1):min(arr.shape[1], int(xs.max()) + 2)]

    def get_mask(self, text: str, role: str = "bold", size: int = 24, tracking: int = 0) -> np.ndarray:
        if not text:
            return np.zeros((2, 2), dtype=np.float32)
        sz = max(8, int(round(size)))
        key = (text, role, sz, int(round(tracking)), self.pure_opencv)
        if key not in self._mask_cache:
            if len(self._mask_cache) >= self.max_cache:
                for k in list(self._mask_cache.keys())[: self.max_cache // 4]:
                    self._mask_cache.pop(k, None)
            self._mask_cache[key] = (
                self._render_mask_opencv(text, role, sz, int(round(tracking)))
                if self.pure_opencv else
                self._render_mask_ttf(text, role, sz, int(round(tracking)))
            )
        return self._mask_cache[key]

    def measure(self, text: str, role: str = "bold", size: int = 24, tracking: int = 0) -> Tuple[int, int]:
        m = self.get_mask(text, role, size, tracking)
        return (m.shape[1], m.shape[0])

    def fit_size(self, text: str, max_width: int, role: str = "regular", size: int = 14, tracking: int = 0, min_size: int = 8) -> int:
        sz = max(min_size, int(round(size)))
        while sz > min_size and self.measure(text, role, sz, tracking)[0] > max_width:
            sz -= 1
        return sz

    def draw(
        self, canvas: np.ndarray, text: str, x: float, y: float, color: Tuple[int, int, int],
        role: str = "bold", size: int = 24, tracking: int = 0, align: str = "left",
        valign: str = "top", alpha: float = 1.0, reveal: float = 1.0, angle: float = 0.0,
    ) -> Tuple[int, int, int, int]:
        if not text or alpha <= 0.01 or reveal <= 0.01:
            return (int(x), int(y), 0, 0)
        mask = self.get_mask(text, role, size, tracking)
        if abs(angle) > 0.2:
            mh, mw = mask.shape
            M = cv2.getRotationMatrix2D((mw / 2.0, mh / 2.0), angle, 1.0)
            nw = int(math.ceil(mh * abs(M[0, 1]) + mw * abs(M[0, 0]))) + 2
            nh = int(math.ceil(mh * abs(M[0, 0]) + mw * abs(M[0, 1]))) + 2
            M[0, 2] += nw / 2.0 - mw / 2.0
            M[1, 2] += nh / 2.0 - mh / 2.0
            mask = cv2.warpAffine(mask, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0.0)
        mh, mw = mask.shape
        px = float(x) - (mw / 2.0 if align == "center" else (mw if align == "right" else 0.0))
        py = float(y) - (mh / 2.0 if valign == "middle" else (mh if valign == "bottom" else 0.0))
        if reveal < 0.999:
            mask = mask.copy()
            mask[:, max(1, int(round(mw * Ease.clamp01(reveal)))):] = 0.0
        ix, iy = int(round(px)), int(round(py))
        Gfx.blit_color_mask(canvas, mask, ix, iy, color, alpha)
        return (ix, iy, mw, mh)

    def wrap_lines(self, text: str, max_width: int, role: str = "regular", size: int = 18, tracking: int = 0) -> List[str]:
        words = text.split()
        if not words:
            return []
        lines, cur = [], words[0]
        for w in words[1:]:
            if self.measure(f"{cur} {w}", role, size, tracking)[0] <= max_width:
                cur = f"{cur} {w}"
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
        return lines


# =============================================================================
# 4. PRO OPENCV VECTOR, BLENDING & CACHED FX ENGINE
# =============================================================================

class Gfx:
    _MASK_CACHE: Dict[Tuple[int, int, int], np.ndarray] = {}
    _SHADOW_CACHE: Dict[Tuple[int, int, int, int], np.ndarray] = {}

    @staticmethod
    def blit_color_mask(dst: np.ndarray, mask: np.ndarray, x: int, y: int, color: Tuple[int, int, int], alpha: float = 1.0) -> None:
        alpha = Ease.clamp01(alpha)
        if alpha <= 0.005:
            return
        H, W = dst.shape[:2]
        mh, mw = mask.shape[:2]
        x1, y1, x2, y2 = max(0, x), max(0, y), min(W, x + mw), min(H, y + mh)
        if x1 >= x2 or y1 >= y2:
            return
        a = mask[y1 - y:y2 - y, x1 - x:x2 - x]
        if a.ndim == 2:
            a = a[:, :, None]
        if alpha < 0.999:
            a = a * alpha
        out = dst[y1:y2, x1:x2].astype(np.float32) * (1.0 - a)
        out += a * np.array(color, dtype=np.float32).reshape(1, 1, 3)
        dst[y1:y2, x1:x2] = np.clip(out, 0, 255).astype(np.uint8)

    @staticmethod
    def blit_image_alpha(dst: np.ndarray, src: np.ndarray, x: int, y: int, mask: Optional[np.ndarray] = None, alpha: float = 1.0) -> None:
        alpha = Ease.clamp01(alpha)
        if alpha <= 0.005:
            return
        H, W = dst.shape[:2]
        sh, sw = src.shape[:2]
        x1, y1, x2, y2 = max(0, x), max(0, y), min(W, x + sw), min(H, y + sh)
        if x1 >= x2 or y1 >= y2:
            return
        sx1, sy1, sx2, sy2 = x1 - x, y1 - y, x2 - x, y2 - y
        if mask is None:
            if alpha >= 0.999:
                dst[y1:y2, x1:x2] = src[sy1:sy2, sx1:sx2]
            else:
                cv2.addWeighted(src[sy1:sy2, sx1:sx2], alpha, dst[y1:y2, x1:x2], 1.0 - alpha, 0, dst[y1:y2, x1:x2])
        else:
            a = mask[sy1:sy2, sx1:sx2]
            if a.ndim == 2:
                a = a[:, :, None]
            if alpha < 0.999:
                a = a * alpha
            out = dst[y1:y2, x1:x2].astype(np.float32) * (1.0 - a) + src[sy1:sy2, sx1:sx2].astype(np.float32) * a
            dst[y1:y2, x1:x2] = np.clip(out, 0, 255).astype(np.uint8)

    @staticmethod
    def multiply_paint_mask(dst: np.ndarray, mask: np.ndarray, ink_bgr: Tuple[int, int, int], strength: float = 1.0) -> None:
        strength = Ease.clamp01(strength)
        if strength <= 0.005:
            return
        m2d = mask[:, :, 0] if mask.ndim == 3 else mask
        ys, xs = np.where(m2d > 0.004)
        if len(xs) == 0:
            return
        y1, y2, x1, x2 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
        a = m2d[y1:y2, x1:x2, None] * strength
        ink = np.array(ink_bgr, dtype=np.float32).reshape(1, 1, 3) / 255.0
        roi = dst[y1:y2, x1:x2].astype(np.float32) * (1.0 / 255.0)
        dst[y1:y2, x1:x2] = np.clip(roi * ((1.0 - a) + a * ink) * 255.0, 0, 255).astype(np.uint8)

    @staticmethod
    def blend_rect_alpha(dst: np.ndarray, x: int, y: int, w: int, h: int, color: Tuple[int, int, int], alpha: float) -> None:
        alpha = Ease.clamp01(alpha)
        if alpha <= 0.005 or w <= 0 or h <= 0:
            return
        H, W = dst.shape[:2]
        x1, y1, x2, y2 = max(0, int(x)), max(0, int(y)), min(W, int(x + w)), min(H, int(y + h))
        if x1 >= x2 or y1 >= y2:
            return
        roi = dst[y1:y2, x1:x2]
        ov = np.empty_like(roi)
        ov[:, :] = color
        cv2.addWeighted(ov, alpha, roi, 1.0 - alpha, 0, roi)

    @staticmethod
    def rounded_rect_mask(w: int, h: int, radius: int) -> np.ndarray:
        w, h = max(2, int(w)), max(2, int(h))
        r = max(0, min(int(radius), w // 2, h // 2))
        key = (w, h, r)
        if key in Gfx._MASK_CACHE:
            return Gfx._MASK_CACHE[key]
        if len(Gfx._MASK_CACHE) > 700:
            Gfx._MASK_CACHE.clear()
        if r == 0:
            m_f = np.ones((h, w), dtype=np.float32)
        else:
            ss = 2
            W2, H2, r2 = w * ss, h * ss, r * ss
            m = np.zeros((H2, W2), dtype=np.uint8)
            cv2.rectangle(m, (r2, 0), (W2 - r2, H2), 255, -1)
            cv2.rectangle(m, (0, r2), (W2, H2 - r2), 255, -1)
            for cx, cy in ((r2, r2), (W2 - r2, r2), (r2, H2 - r2), (W2 - r2, H2 - r2)):
                cv2.circle(m, (cx, cy), r2, 255, -1, cv2.LINE_AA)
            m_f = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        Gfx._MASK_CACHE[key] = m_f
        return m_f

    @staticmethod
    def draw_rounded_rect(
        dst: np.ndarray, x: int, y: int, w: int, h: int, radius: int,
        fill_color: Optional[Tuple[int, int, int]] = None, fill_alpha: float = 1.0,
        border_color: Optional[Tuple[int, int, int]] = None, border_thickness: int = 1, border_alpha: float = 1.0,
    ) -> None:
        if w <= 1 or h <= 1:
            return
        ix, iy, iw, ih = int(round(x)), int(round(y)), int(round(w)), int(round(h))
        if fill_color is not None and fill_alpha > 0.01:
            if radius <= 1 and fill_alpha >= 0.99:
                cv2.rectangle(dst, (ix, iy), (ix + iw - 1, iy + ih - 1), fill_color, -1)
            elif radius <= 1:
                Gfx.blend_rect_alpha(dst, ix, iy, iw, ih, fill_color, fill_alpha)
            else:
                Gfx.blit_color_mask(dst, Gfx.rounded_rect_mask(iw, ih, radius), ix, iy, fill_color, fill_alpha)

        if border_color is not None and border_thickness > 0 and border_alpha > 0.01:
            r = max(0, min(int(radius), iw // 2, ih // 2))
            t = int(border_thickness)
            if border_alpha >= 0.99 and r <= 1:
                cv2.rectangle(dst, (ix, iy), (ix + iw - 1, iy + ih - 1), border_color, t, cv2.LINE_AA)
            else:
                pad = t + 2
                bm = np.zeros((ih + pad * 2, iw + pad * 2), dtype=np.uint8)
                x0, y0, x1, y1 = pad, pad, pad + iw - 1, pad + ih - 1
                if r <= 1:
                    cv2.rectangle(bm, (x0, y0), (x1, y1), 255, t, cv2.LINE_AA)
                else:
                    cv2.line(bm, (x0 + r, y0), (x1 - r, y0), 255, t, cv2.LINE_AA)
                    cv2.line(bm, (x0 + r, y1), (x1 - r, y1), 255, t, cv2.LINE_AA)
                    cv2.line(bm, (x0, y0 + r), (x0, y1 - r), 255, t, cv2.LINE_AA)
                    cv2.line(bm, (x1, y0 + r), (x1, y1 - r), 255, t, cv2.LINE_AA)
                    for cx, cy, ang in ((x0 + r, y0 + r, 180), (x1 - r, y0 + r, 270), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90)):
                        cv2.ellipse(bm, (cx, cy), (r, r), ang, 0, 90, 255, t, cv2.LINE_AA)
                Gfx.blit_color_mask(dst, bm.astype(np.float32) / 255.0, ix - pad, iy - pad, border_color, border_alpha)

    @staticmethod
    def draw_soft_shadow(dst: np.ndarray, x: int, y: int, w: int, h: int, radius: int = 12,
                         offset_x: int = 0, offset_y: int = 14, blur: int = 24, opacity: float = 0.55) -> None:
        w, h, blur = max(4, int(w)), max(4, int(h)), max(4, int(blur))
        pad = blur * 2
        key = (w, h, int(radius), blur)
        m = Gfx._SHADOW_CACHE.get(key)
        if m is None:
            if len(Gfx._SHADOW_CACHE) > 200:
                Gfx._SHADOW_CACHE.clear()
            sw, sh = w + pad * 2, h + pad * 2
            ds_w, ds_h = max(8, sw // 4), max(8, sh // 4)
            small = np.zeros((ds_h, ds_w), dtype=np.float32)
            px0, py0, pw0, ph0 = max(1, pad // 4), max(1, pad // 4), max(2, w // 4), max(2, h // 4)
            small[py0:py0 + ph0, px0:px0 + pw0] = Gfx.rounded_rect_mask(pw0, ph0, max(0, radius // 4))
            kb = max(3, (blur // 4) | 1)
            small = cv2.GaussianBlur(small, (kb, kb), max(1.0, blur * 0.11))
            m = cv2.resize(small, (sw, sh), interpolation=cv2.INTER_LINEAR)
            Gfx._SHADOW_CACHE[key] = m
        Gfx.blit_color_mask(dst, m, int(x + offset_x - pad), int(y + offset_y - pad), (0, 0, 0), opacity)

    @staticmethod
    def draw_glass_panel(dst: np.ndarray, x: int, y: int, w: int, h: int, radius: int = 12,
                         tint_bgr: Tuple[int, int, int] = (24, 28, 36), tint_alpha: float = 0.78,
                         blur_ksize: int = 21, border_bgr: Tuple[int, int, int] = (255, 255, 255), border_alpha: float = 0.16) -> None:
        H, W = dst.shape[:2]
        ix, iy, iw, ih = int(round(x)), int(round(y)), int(round(w)), int(round(h))
        x1, y1, x2, y2 = max(0, ix), max(0, iy), min(W, ix + iw), min(H, iy + ih)
        if x1 >= x2 or y1 >= y2:
            return
        roi = dst[y1:y2, x1:x2]
        rh, rw = roi.shape[:2]
        k = max(3, (int(blur_ksize) // 4) | 1)
        bsm = cv2.GaussianBlur(cv2.resize(roi, (max(4, rw // 4), max(4, rh // 4)), interpolation=cv2.INTER_AREA), (k, k), 0)
        blurred = cv2.resize(bsm, (rw, rh), interpolation=cv2.INTER_LINEAR)
        tint = np.empty_like(blurred)
        tint[:, :] = tint_bgr
        glass = cv2.addWeighted(tint, tint_alpha, blurred, 1.0 - tint_alpha, 0)
        m = Gfx.rounded_rect_mask(iw, ih, radius)[y1 - iy:y1 - iy + rh, x1 - ix:x1 - ix + rw, None]
        dst[y1:y2, x1:x2] = np.clip(roi.astype(np.float32) * (1.0 - m) + glass.astype(np.float32) * m, 0, 255).astype(np.uint8)
        Gfx.draw_rounded_rect(dst, ix, iy, iw, ih, radius, border_color=border_bgr, border_thickness=1, border_alpha=border_alpha)

    @staticmethod
    def draw_dashed_line(dst: np.ndarray, p1: Tuple[int, int], p2: Tuple[int, int], color: Tuple[int, int, int],
                         thickness: int = 1, dash_len: int = 8, gap_len: int = 6) -> None:
        x1, y1, x2, y2 = float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1])
        dist = math.hypot(x2 - x1, y2 - y1)
        if dist < 1.0:
            return
        dx, dy, pos = (x2 - x1) / dist, (y2 - y1) / dist, 0.0
        while pos < dist:
            end = min(dist, pos + dash_len)
            cv2.line(dst, (int(round(x1 + dx * pos)), int(round(y1 + dy * pos))),
                     (int(round(x1 + dx * end)), int(round(y1 + dy * end))), color, thickness, cv2.LINE_AA)
            pos += dash_len + gap_len

    @staticmethod
    def draw_progressive_polyline(dst: np.ndarray, pts: Sequence[Tuple[float, float]], progress: float,
                                  color: Tuple[int, int, int], thickness: int = 2) -> Optional[Tuple[int, int]]:
        progress = Ease.clamp01(progress)
        if len(pts) < 2 or progress <= 0.0:
            return None
        segs = [math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1)]
        target = sum(segs) * progress
        acc, tip = 0.0, (int(round(pts[0][0])), int(round(pts[0][1])))
        for i, slen in enumerate(segs):
            p0, p1 = pts[i], pts[i + 1]
            if acc + slen <= target:
                tip = (int(round(p1[0])), int(round(p1[1])))
                cv2.line(dst, (int(round(p0[0])), int(round(p0[1]))), tip, color, thickness, cv2.LINE_AA)
                acc += slen
            else:
                f = (target - acc) / max(1e-5, slen)
                tip = (int(round(p0[0] + (p1[0] - p0[0]) * f)), int(round(p0[1] + (p1[1] - p0[1]) * f)))
                cv2.line(dst, (int(round(p0[0])), int(round(p0[1]))), tip, color, thickness, cv2.LINE_AA)
                break
        return tip

    @staticmethod
    def starburst_points(cx: float, cy: float, r_outer: float, r_inner: float, spikes: int = 12, rot_deg: float = 0.0) -> np.ndarray:
        rot = math.radians(rot_deg)
        return np.array([
            [int(round(cx + math.cos(rot + i * math.pi / spikes) * (r_outer if i % 2 == 0 else r_inner))),
             int(round(cy + math.sin(rot + i * math.pi / spikes) * (r_outer if i % 2 == 0 else r_inner)))]
            for i in range(spikes * 2)
        ], dtype=np.int32)

    @staticmethod
    def make_halftone_screen(w: int, h: int, spacing: int = 10, angle_deg: float = 45.0) -> np.ndarray:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        rad = math.radians(angle_deg)
        rx = xx * math.cos(rad) - yy * math.sin(rad)
        ry = xx * math.sin(rad) + yy * math.cos(rad)
        gx, gy = np.mod(rx, spacing) - spacing * 0.5, np.mod(ry, spacing) - spacing * 0.5
        dist = np.sqrt(gx * gx + gy * gy)
        radius = (1.0 - yy / max(1.0, h - 1.0)) * (spacing * 0.46)
        return np.clip((radius - dist) + 0.65, 0.0, 1.0)

    @staticmethod
    def make_paper_grain(w: int, h: int, seed: int = 42, intensity: float = 12.0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        fine = rng.normal(0.0, intensity, (h, w)).astype(np.float32)
        coarse = cv2.resize(rng.normal(0.0, intensity * 0.6, (max(4, h // 4), max(4, w // 4))).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        return (fine * 0.65 + coarse * 0.55)[:, :, None]

    @staticmethod
    def apply_paper_grain(canvas: np.ndarray, grain: np.ndarray, strength: float = 1.0) -> None:
        if strength > 0.01:
            canvas[:] = np.clip(canvas.astype(np.float32) + grain * strength, 0, 255).astype(np.uint8)

    @staticmethod
    def draw_registration_mark(dst: np.ndarray, cx: int, cy: int, size: int, color: Tuple[int, int, int], thickness: int = 1) -> None:
        cv2.circle(dst, (cx, cy), max(4, size // 2), color, thickness, cv2.LINE_AA)
        cv2.line(dst, (cx - size, cy), (cx + size, cy), color, thickness, cv2.LINE_AA)
        cv2.line(dst, (cx, cy - size), (cx, cy + size), color, thickness, cv2.LINE_AA)

    @staticmethod
    def draw_crop_marks(dst: np.ndarray, x: int, y: int, w: int, h: int, length: int = 14, offset: int = 8, color: Tuple[int, int, int] = (120, 128, 145)) -> None:
        for h1, h2, v1, v2 in [
            ((x - offset - length, y), (x - offset, y), (x, y - offset - length), (x, y - offset)),
            ((x + w + offset, y), (x + w + offset + length, y), (x + w, y - offset - length), (x + w, y - offset)),
            ((x - offset - length, y + h), (x - offset, y + h), (x, y + h + offset), (x, y + h + offset + length)),
            ((x + w + offset, y + h), (x + w + offset + length, y + h), (x + w, y + h + offset), (x + w, y + h + offset + length)),
        ]:
            cv2.line(dst, h1, h2, color, 1, cv2.LINE_AA)
            cv2.line(dst, v1, v2, color, 1, cv2.LINE_AA)


# =============================================================================
# 5. LESSON BLUEPRINT DATA MODEL
# =============================================================================

@dataclass
class PaletteColor:
    name: str
    hex_code: str
    role: str

    @property
    def bgr(self) -> Tuple[int, int, int]:
        return hex_bgr(self.hex_code)


@dataclass
class CalloutSpec:
    title: str
    subtitle: str
    anchor_norm: Tuple[float, float]
    side: str = "left"
    label_y_norm: float = 0.35
    accent_hex: str = "#00D4FF"


@dataclass
class DesignStep:
    id: str
    short_label: str
    layer_name: str
    layer_tag: str
    insight_title: str
    insight_body: str
    callouts: List[CalloutSpec] = field(default_factory=list)
    duration_sec: float = 1.40


@dataclass
class StyleBlueprint:
    index: int
    total_styles: int
    title: str
    era_badge: str
    summary: str
    accent_hex: str
    paper_hex: str
    palette: List[PaletteColor]
    steps: List[DesignStep]
    render_step_fn: Callable[["ArtboardContext", int, float, float], None]
    hold_sec: float = 1.15


@dataclass
class ArtboardContext:
    canvas: np.ndarray
    w: int
    h: int
    typo: TypographyEngine
    grain: np.ndarray
    halftone: np.ndarray
    global_t: float
    step_progresses: List[float]


# =============================================================================
# 6. ADAPTIVE LAYOUT & SMART-CACHED STUDIO HUD
# =============================================================================

class StageLayout:
    def __init__(self, W: int, H: int):
        self.W, self.H = W, H
        self.is_vertical = H > W
        self.is_square = W == H
        self.s = min(W / 1080.0, H / 1920.0) if self.is_vertical else (W / 1080.0 if self.is_square else min(W / 1280.0, H / 720.0))

        if not self.is_vertical and not self.is_square:
            self.top_bar = (0, 0, W, int(round(68 * self.s)))
            self.bottom_bar = (0, H - int(round(42 * self.s)), W, int(round(42 * self.s)))
            pad = int(round(24 * self.s))
            top_y, bot_y = self.top_bar[3] + int(round(14 * self.s)), self.bottom_bar[1] - int(round(14 * self.s))
            avail_h = bot_y - top_y
            sidebar_w = int(round(W * 0.305))
            self.sidebar = (W - pad - sidebar_w, top_y, sidebar_w, avail_h)
            self.stage = (pad, top_y, self.sidebar[0] - pad * 2, avail_h)
            ab_h = int(round(avail_h * 0.78))
            ab_w = int(round(ab_h * 0.75))
        elif self.is_vertical:
            self.top_bar = (0, 0, W, int(round(240 * self.s)))
            self.bottom_bar = (0, H - int(round(40 * self.s)), W, int(round(40 * self.s)))
            pad = int(round(28 * self.s))
            deck_h = int(round(516 * self.s))
            self.sidebar = (pad, self.bottom_bar[1] - deck_h - int(round(14 * self.s)), W - pad * 2, deck_h)
            stage_y = self.top_bar[3] + int(round(12 * self.s))
            self.stage = (pad, stage_y, W - pad * 2, self.sidebar[1] - stage_y - int(round(12 * self.s)))
            ab_h = int(round(self.stage[3] * 0.67))
            ab_w = int(round(ab_h * 0.75))
        else:
            self.top_bar = (0, 0, W, int(round(92 * self.s)))
            self.bottom_bar = (0, H - int(round(36 * self.s)), W, int(round(36 * self.s)))
            pad = int(round(20 * self.s))
            top_y, avail_h = self.top_bar[3] + int(round(10 * self.s)), self.bottom_bar[1] - self.top_bar[3] - int(round(20 * self.s))
            sidebar_w = int(round(W * 0.32))
            self.sidebar = (W - pad - sidebar_w, top_y, sidebar_w, avail_h)
            self.stage = (pad, top_y, self.sidebar[0] - pad * 2, avail_h)
            ab_w = int(round(self.stage[2] * 0.56))
            ab_h = int(round(ab_w / 0.75))
            if ab_h > avail_h * 0.78:
                ab_h = int(round(avail_h * 0.78))
                ab_w = int(round(ab_h * 0.75))

        ab_x = self.stage[0] + (self.stage[2] - ab_w) // 2
        ab_y = self.stage[1] + (self.stage[3] - ab_h) // 2
        self.artboard = (ab_x, ab_y, ab_w, ab_h)


class StudioHUD:
    BG_DARK = hex_bgr("#0D1017")
    BG_CARD = hex_bgr("#151A24")
    BORDER_SUBTLE = hex_bgr("#2B3345")
    TEXT_PRIMARY = hex_bgr("#F4F6FA")
    TEXT_MUTED = hex_bgr("#8C96AA")

    def __init__(self, layout: StageLayout, typo: TypographyEngine, config: StudioConfig):
        self.layout, self.typo, self.config = layout, typo, config
        self._base_desk = self._build_desk_backdrop()
        self._backdrop_cache: Dict[Tuple[int, int, int], np.ndarray] = {}
        self._sidebar_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
        self._header_cache: Dict[Tuple[int, int], np.ndarray] = {}

    def _build_desk_backdrop(self) -> np.ndarray:
        W, H, s = self.layout.W, self.layout.H, self.layout.s
        desk = np.full((H, W, 3), self.BG_DARK, dtype=np.uint8)
        sx, sy, sw, sh = self.layout.stage
        step = max(24, int(round(34 * s)))
        dot_col, tick_col = hex_bgr("#232A38"), hex_bgr("#313B50")
        for gx in range(sx + step // 2, sx + sw, step):
            for gy in range(sy + step // 2, sy + sh, step):
                cv2.circle(desk, (gx, gy), 1, dot_col, -1)
        for gx in range(sx, sx + sw, step):
            cv2.line(desk, (gx, sy), (gx, sy + int(6 * s)), tick_col, 1)
        for gy in range(sy, sy + sh, step):
            cv2.line(desk, (sx, gy), (sx + int(6 * s), gy), tick_col, 1)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        vig = np.clip(1.0 - 0.34 * (((xx - W * 0.42) / (W * 0.65)) ** 2 + ((yy - H * 0.50) / (H * 0.65)) ** 2), 0.55, 1.0)[:, :, None]
        return np.clip(desk.astype(np.float32) * vig, 0, 255).astype(np.uint8)

    def render_backdrop(self, accent_bgr: Tuple[int, int, int]) -> np.ndarray:
        if accent_bgr not in self._backdrop_cache:
            base = self._base_desk.copy()
            ax, ay, aw, ah = self.layout.artboard
            patch = np.zeros_like(base, dtype=np.uint8)
            glow_r = int(max(aw, ah) * 0.72)
            cv2.circle(patch, (ax + aw // 2, ay + ah // 2), glow_r, accent_bgr, -1)
            small = cv2.resize(patch, (max(8, base.shape[1] // 4), max(8, base.shape[0] // 4)), interpolation=cv2.INTER_AREA)
            ks = max(15, (int(glow_r * 0.16) | 1))
            halo = cv2.resize(cv2.GaussianBlur(small, (ks, ks), 0), (base.shape[1], base.shape[0]), interpolation=cv2.INTER_LINEAR)
            cv2.addWeighted(base, 1.0, halo, 0.17, 0, base)
            self._backdrop_cache[accent_bgr] = base
        return self._backdrop_cache[accent_bgr].copy()

    def draw_header_and_progress(self, frame: np.ndarray, bp: StyleBlueprint, active_idx: int, global_progress: float) -> None:
        s, W, H = self.layout.s, self.layout.W, self.layout.H
        accent = hex_bgr(bp.accent_hex)
        tbx, tby, tbw, tbh = self.layout.top_bar
        hkey = (bp.index, active_idx)
        if hkey not in self._header_cache:
            hdr = frame[tby:tby + tbh, tbx:tbx + tbw].copy()
            Gfx.blend_rect_alpha(hdr, 0, 0, tbw, tbh, hex_bgr("#0A0D13"), 0.86)
            cv2.line(hdr, (0, tbh - 1), (tbw, tbh - 1), self.BORDER_SUBTLE, 1)
            if not self.layout.is_vertical:
                pad, cy, pw, ph = int(round(24 * s)), tbh // 2, int(round(132 * s)), int(round(32 * s))
                Gfx.draw_rounded_rect(hdr, pad, cy - ph // 2, pw, ph, int(7 * s), fill_color=accent, fill_alpha=0.18, border_color=accent, border_thickness=1, border_alpha=0.7)
                self.typo.draw(hdr, self.config.channel_name, pad + pw // 2, cy, accent, "mono", int(13 * s), tracking=1, align="center", valign="middle")
                tx = pad + pw + int(round(16 * s))
                self.typo.draw(hdr, f"STYLE 0{bp.index + 1}/0{bp.total_styles}", tx, cy - int(10 * s), self.TEXT_MUTED, "mono", int(11 * s), tracking=1, valign="middle")
                t_sz = self.typo.fit_size(bp.title, int(round(260 * s)), "bold", int(18 * s), tracking=1)
                self.typo.draw(hdr, bp.title, tx, cy + int(9 * s), self.TEXT_PRIMARY, "bold", t_sz, tracking=1, valign="middle")
                spec_txt = f"{self.config.format_preset.aspect_name} // PIECE BY PIECE"
                spec_w, _ = self.typo.measure(spec_txt, "mono", int(11 * s), 1)
                self.typo.draw(hdr, spec_txt, W - pad, cy, self.TEXT_MUTED, "mono", int(11 * s), tracking=1, align="right", valign="middle")
                cw, ch, gap = int(round(98 * s)), int(round(30 * s)), int(round(8 * s))
                sx0 = max(tx + int(round(268 * s)), W - pad - spec_w - int(round(24 * s)) - (len(bp.steps) * cw + (len(bp.steps) - 1) * gap))
                for i, st in enumerate(bp.steps):
                    cx_c = sx0 + i * (cw + gap)
                    cur, done = (i == active_idx), (i < active_idx)
                    Gfx.draw_rounded_rect(hdr, cx_c, cy - ch // 2, cw, ch, int(6 * s),
                                          fill_color=accent if cur else (hex_bgr("#1D2535") if done else hex_bgr("#121722")),
                                          fill_alpha=0.24 if cur else 0.90, border_color=accent if (cur or done) else self.BORDER_SUBTLE,
                                          border_thickness=1, border_alpha=0.9 if cur else 0.5)
                    lsz = self.typo.fit_size(st.short_label, cw - int(10 * s), "mono", int(11 * s), 1)
                    self.typo.draw(hdr, st.short_label, cx_c + cw // 2, cy, self.TEXT_PRIMARY if (cur or done) else self.TEXT_MUTED, "mono", lsz, tracking=1, align="center", valign="middle")
            else:
                pad = int(round(28 * s))
                self.typo.draw(hdr, f"{self.config.channel_name}  •  STYLE 0{bp.index + 1}/0{bp.total_styles}", W // 2, int(round(42 * s)), accent, "mono", int(22 * s), tracking=2, align="center", valign="middle")
                self.typo.draw(hdr, bp.title, W // 2, int(round(100 * s)), self.TEXT_PRIMARY, "bold", int(46 * s), tracking=1, align="center", valign="middle")
                self.typo.draw(hdr, bp.era_badge, W // 2, int(round(148 * s)), self.TEXT_MUTED, "mono", int(20 * s), tracking=2, align="center", valign="middle")
                n, bh, by = len(bp.steps), int(round(38 * s)), int(round(182 * s))
                bw = int(round((W - pad * 2 - (n - 1) * 12 * s) / n))
                for i, st in enumerate(bp.steps):
                    bx = pad + i * (bw + int(round(12 * s)))
                    cur, done = (i == active_idx), (i < active_idx)
                    Gfx.draw_rounded_rect(hdr, bx, by, bw, bh, int(8 * s), fill_color=accent if cur else hex_bgr("#171D29"),
                                          fill_alpha=0.25 if cur else 0.9, border_color=accent if (cur or done) else self.BORDER_SUBTLE, border_thickness=2 if cur else 1)
                    lsz = self.typo.fit_size(st.short_label, bw - int(14 * s), "mono", int(18 * s))
                    self.typo.draw(hdr, st.short_label, bx + bw // 2, by + bh // 2, self.TEXT_PRIMARY if (cur or done) else self.TEXT_MUTED, "mono", lsz, align="center", valign="middle")
            self._header_cache[hkey] = hdr
        frame[tby:tby + tbh, tbx:tbx + tbw] = self._header_cache[hkey]

        bbx, bby, bbw, bbh = self.layout.bottom_bar
        Gfx.blend_rect_alpha(frame, bbx, bby, bbw, bbh, hex_bgr("#0A0D13"), 0.88)
        cv2.line(frame, (0, bby), (W, bby), self.BORDER_SUBTLE, 1)
        bpad, by = int(round(24 * s)), bby + bbh // 2
        bw = W - bpad * 2
        cv2.line(frame, (bpad, by), (bpad + bw, by), hex_bgr("#232B3B"), max(2, int(4 * s)), cv2.LINE_AA)
        fw = int(round(bw * Ease.clamp01(global_progress)))
        if fw > 2:
            cv2.line(frame, (bpad, by), (bpad + fw, by), accent, max(2, int(4 * s)), cv2.LINE_AA)
            cv2.circle(frame, (bpad + fw, by), max(3, int(6 * s)), self.TEXT_PRIMARY, -1, cv2.LINE_AA)

    def draw_sidebar_inspector(self, frame: np.ndarray, bp: StyleBlueprint, active_idx: int) -> None:
        sx, sy, sw, sh = self.layout.sidebar
        key = (bp.index, active_idx)
        if key not in self._sidebar_cache:
            patch = frame[sy:sy + sh, sx:sx + sw].copy()
            s, accent = self.layout.s, hex_bgr(bp.accent_hex)
            cur_step = bp.steps[min(active_idx, len(bp.steps) - 1)]
            rad = int((14 if not self.layout.is_vertical else 18) * s)
            Gfx.draw_glass_panel(patch, 0, 0, sw, sh, radius=rad, tint_bgr=self.BG_CARD, tint_alpha=0.89, border_alpha=0.14)

            if not self.layout.is_vertical:
                pad = int(round(18 * s))
                ix, iw, cy = pad, sw - pad * 2, pad
                self.typo.draw(patch, bp.era_badge, ix, cy, accent, "mono", int(12 * s), tracking=1)
                cy += int(round(20 * s))
                for ln in self.typo.wrap_lines(bp.summary, iw, "regular", int(14 * s))[:2]:
                    self.typo.draw(patch, ln, ix, cy, self.TEXT_MUTED, "regular", int(14 * s))
                    cy += int(round(20 * s))
                cy += int(round(8 * s))
                cv2.line(patch, (ix, cy), (ix + iw, cy), self.BORDER_SUBTLE, 1)
                cy += int(round(14 * s))
                self.typo.draw(patch, "LAYER STACK", ix, cy, self.TEXT_PRIMARY, "mono", int(12 * s), tracking=2)
                self.typo.draw(patch, f"{active_idx + 1}/{len(bp.steps)} ACTIVE", ix + iw, cy, accent, "mono", int(11 * s), align="right")
                cy += int(round(22 * s))

                row_h, row_gap = int(round(38 * s)), int(round(7 * s))
                for i, st in enumerate(bp.steps):
                    vis, cur = (i <= active_idx), (i == active_idx)
                    Gfx.draw_rounded_rect(patch, ix, cy, iw, row_h, int(8 * s),
                                          fill_color=hex_bgr("#202838") if cur else (hex_bgr("#181E2B") if vis else hex_bgr("#121620")),
                                          fill_alpha=0.95, border_color=accent if cur else self.BORDER_SUBTLE, border_thickness=1, border_alpha=0.85 if cur else 0.45)
                    ex, ey = ix + int(round(18 * s)), cy + row_h // 2
                    ecol = accent if vis else hex_bgr("#3E485E")
                    cv2.ellipse(patch, (ex, ey), (int(8 * s), int(5 * s)), 0, 0, 360, ecol, 2 if vis else 1, cv2.LINE_AA)
                    if vis:
                        cv2.circle(patch, (ex, ey), max(2, int(3 * s)), ecol, -1, cv2.LINE_AA)
                    self.typo.draw(patch, st.layer_name, ix + int(round(36 * s)), ey, self.TEXT_PRIMARY if vis else hex_bgr("#556078"), "bold" if cur else "regular", int(13 * s), valign="middle")
                    self.typo.draw(patch, st.layer_tag, ix + iw - int(round(12 * s)), ey, accent if cur else self.TEXT_MUTED, "mono", int(10 * s), align="right", valign="middle")
                    cy += row_h + row_gap

                cy += int(round(8 * s))
                cv2.line(patch, (ix, cy), (ix + iw, cy), self.BORDER_SUBTLE, 1)
                cy += int(round(14 * s))
                self.typo.draw(patch, "COLOR PALETTE", ix, cy, self.TEXT_PRIMARY, "mono", int(12 * s), tracking=2)
                cy += int(round(22 * s))
                n_pal, sw_gap, sw_h = len(bp.palette), int(round(8 * s)), int(round(56 * s))
                sw_w = (iw - sw_gap * (n_pal - 1)) // n_pal
                for idx, pc in enumerate(bp.palette):
                    px = ix + idx * (sw_w + sw_gap)
                    Gfx.draw_rounded_rect(patch, px, cy, sw_w, sw_h, int(8 * s), fill_color=hex_bgr("#1A202D"), border_color=self.BORDER_SUBTLE, border_thickness=1)
                    Gfx.draw_rounded_rect(patch, px + int(4 * s), cy + int(4 * s), sw_w - int(8 * s), int(24 * s), int(5 * s), fill_color=pc.bgr)
                    self.typo.draw(patch, pc.hex_code, px + sw_w // 2, cy + int(37 * s), self.TEXT_PRIMARY, "mono", int(10 * s), align="center", valign="middle")
                    self.typo.draw(patch, pc.role, px + sw_w // 2, cy + int(49 * s), self.TEXT_MUTED, "mono", int(9 * s), align="center", valign="middle")
                cy += sw_h + int(round(14 * s))
                rem_h = (sh - pad) - cy
                if rem_h > int(round(70 * s)):
                    Gfx.draw_rounded_rect(patch, ix, cy, iw, rem_h, int(10 * s), fill_color=accent, fill_alpha=0.10, border_color=accent, border_thickness=1, border_alpha=0.45)
                    Gfx.draw_rounded_rect(patch, ix, cy, int(4 * s), rem_h, int(2 * s), fill_color=accent)
                    self.typo.draw(patch, f"KEY PRINCIPLE // {cur_step.insight_title}", ix + int(14 * s), cy + int(14 * s), accent, "mono", int(11 * s), tracking=1)
                    iy_t = cy + int(36 * s)
                    for ln in self.typo.wrap_lines(cur_step.insight_body, iw - int(26 * s), "regular", int(14 * s))[:3]:
                        self.typo.draw(patch, ln, ix + int(14 * s), iy_t, self.TEXT_PRIMARY, "regular", int(14 * s))
                        iy_t += int(round(20 * s))
            else:
                pad, col_gap = int(round(22 * s)), int(round(18 * s))
                col_w = (sw - pad * 2 - col_gap) // 2
                lx, rx, cy = pad, pad + col_w + col_gap, pad
                self.typo.draw(patch, "LAYER STACK", lx, cy, accent, "mono", int(18 * s), tracking=2)
                ly, row_h, row_gap = cy + int(round(34 * s)), int(round(88 * s)), int(round(14 * s))
                for i, st in enumerate(bp.steps):
                    vis, cur = (i <= active_idx), (i == active_idx)
                    Gfx.draw_rounded_rect(patch, lx, ly, col_w, row_h, int(10 * s), fill_color=hex_bgr("#21293A") if cur else hex_bgr("#131823"), border_color=accent if cur else self.BORDER_SUBTLE, border_thickness=2 if cur else 1)
                    cv2.circle(patch, (lx + int(24 * s), ly + row_h // 2), int(8 * s), accent if vis else hex_bgr("#3E485E"), -1 if vis else 1, cv2.LINE_AA)
                    nm_sz = self.typo.fit_size(st.layer_name, col_w - int(58 * s), "bold" if cur else "regular", int(21 * s))
                    self.typo.draw(patch, st.layer_name, lx + int(44 * s), ly + row_h // 2 - int(11 * s), self.TEXT_PRIMARY if vis else self.TEXT_MUTED, "bold" if cur else "regular", nm_sz, valign="middle")
                    self.typo.draw(patch, st.layer_tag, lx + int(44 * s), ly + row_h // 2 + int(16 * s), accent if cur else self.TEXT_MUTED, "mono", int(15 * s), valign="middle")
                    ly += row_h + row_gap

                self.typo.draw(patch, "PALETTE", rx, cy, accent, "mono", int(18 * s), tracking=2)
                py, n_pal, sw_gap, sw_h = cy + int(round(34 * s)), len(bp.palette), int(round(10 * s)), int(round(98 * s))
                sw_w = (col_w - sw_gap * (n_pal - 1)) // n_pal
                for idx, pc in enumerate(bp.palette):
                    px = rx + idx * (sw_w + sw_gap)
                    Gfx.draw_rounded_rect(patch, px, py, sw_w, sw_h, int(10 * s), fill_color=hex_bgr("#171C28"), border_color=self.BORDER_SUBTLE)
                    Gfx.draw_rounded_rect(patch, px + int(6 * s), py + int(6 * s), sw_w - int(12 * s), int(44 * s), int(7 * s), fill_color=pc.bgr)
                    self.typo.draw(patch, pc.hex_code, px + sw_w // 2, py + int(67 * s), self.TEXT_PRIMARY, "mono", int(14 * s), align="center", valign="middle")
                    self.typo.draw(patch, pc.role, px + sw_w // 2, py + int(84 * s), self.TEXT_MUTED, "mono", int(12 * s), align="center", valign="middle")

                ky = py + sw_h + int(round(18 * s))
                kh = (sh - pad) - ky
                Gfx.draw_rounded_rect(patch, rx, ky, col_w, kh, int(12 * s), fill_color=accent, fill_alpha=0.11, border_color=accent, border_thickness=1)
                self.typo.draw(patch, cur_step.insight_title, rx + int(16 * s), ky + int(20 * s), accent, "mono", int(18 * s), tracking=1)
                iy_t = ky + int(round(56 * s))
                for ln in self.typo.wrap_lines(cur_step.insight_body, col_w - int(32 * s), "regular", int(23 * s))[:5]:
                    self.typo.draw(patch, ln, rx + int(16 * s), iy_t, self.TEXT_PRIMARY, "regular", int(23 * s))
                    iy_t += int(round(32 * s))

            self._sidebar_cache[key] = (patch, Gfx.rounded_rect_mask(sw, sh, rad))
        patch, mask = self._sidebar_cache[key]
        Gfx.blit_image_alpha(frame, patch, sx, sy, mask=mask)

    def draw_callouts(self, frame: np.ndarray, callouts: List[CalloutSpec], ab_rect: Tuple[int, int, int, int], progress: float) -> None:
        if progress <= 0.05 or not callouts:
            return
        s, (stx, sty, stw, sth), (abx, aby, abw, abh) = self.layout.s, self.layout.stage, ab_rect
        line_p = Ease.remap(progress, 0.08, 0.55, Ease.out_expo)
        card_p = Ease.remap(progress, 0.30, 0.78, Ease.out_back)

        for idx, c in enumerate(callouts):
            accent = hex_bgr(c.accent_hex)
            ax, ay = int(round(abx + c.anchor_norm[0] * abw)), int(round(aby + c.anchor_norm[1] * abh))
            if not self.layout.is_vertical:
                max_cw = max(120, (abx - stx - int(round(20 * s))) if c.side == "left" else ((stx + stw) - (abx + abw) - int(round(20 * s))))
                card_w, card_h = min(int(round(206 * s)), max_cw), int(round(56 * s))
                if c.side == "left":
                    card_x, elbow_x, attach_x = abx - int(round(16 * s)) - card_w, abx - int(round(8 * s)), abx - int(round(16 * s))
                else:
                    card_x, elbow_x, attach_x = abx + abw + int(round(16 * s)), abx + abw + int(round(8 * s)), abx + abw + int(round(16 * s))
                card_y = max(sty + int(6 * s), min(sty + sth - card_h - int(6 * s), int(round(aby + c.label_y_norm * abh)) - card_h // 2))
                attach_y = card_y + card_h // 2
                pts, t_sz, s_sz = [(ax, ay), (elbow_x, attach_y), (attach_x, attach_y)], int(round(12 * s)), int(round(11 * s))
            else:
                card_w, card_h = int(round(440 * s)), int(round(92 * s))
                place_top = (c.anchor_norm[1] < 0.45) and (idx == 0)
                if place_top:
                    card_y, attach_y, elbow_y = sty + int(round(18 * s)), sty + int(round(18 * s)) + card_h, aby - int(round(18 * s))
                else:
                    card_y, attach_y, elbow_y = sty + sth - card_h - int(round(18 * s)), sty + sth - card_h - int(round(18 * s)), aby + abh + int(round(18 * s))
                card_x = stx + int(round(16 * s)) if c.side == "left" else (stx + stw - card_w - int(round(16 * s)))
                pts, t_sz, s_sz = [(ax, ay), (ax, elbow_y), (card_x + card_w // 2, attach_y)], int(round(20 * s)), int(round(18 * s))

            ret_r = max(4, int(round((6 + 2.5 * math.sin(progress * 8.0)) * s)))
            cv2.circle(frame, (ax, ay), ret_r + int(3 * s), accent, 1, cv2.LINE_AA)
            cv2.circle(frame, (ax, ay), max(3, int(4 * s)), accent, -1, cv2.LINE_AA)
            cv2.circle(frame, (ax, ay), max(2, int(2 * s)), (255, 255, 255), -1, cv2.LINE_AA)
            Gfx.draw_progressive_polyline(frame, pts, line_p, accent, max(1, int(round(2 * s))))

            if card_p > 0.05:
                cx_d = card_x + int(round((1.0 - card_p) * (-14 * s if c.side == "left" else 14 * s)))
                alpha = Ease.clamp01(card_p)
                Gfx.draw_glass_panel(frame, cx_d, card_y, card_w, card_h, radius=int(8 * s), tint_bgr=hex_bgr("#10141D"), tint_alpha=0.91 * alpha, blur_ksize=13, border_bgr=accent, border_alpha=0.75 * alpha)
                bx = cx_d + (card_w - int(4 * s) if (c.side == "left" and not self.layout.is_vertical) else 0)
                Gfx.draw_rounded_rect(frame, bx, card_y + int(6 * s), int(4 * s), card_h - int(12 * s), int(2 * s), fill_color=accent, fill_alpha=alpha)
                tx, max_tw = cx_d + int(round(12 * s)), card_w - int(round(24 * s))
                self.typo.draw(frame, c.title, tx, card_y + int(round((11 if not self.layout.is_vertical else 18) * s)), accent, "mono", self.typo.fit_size(c.title, max_tw, "mono", t_sz, 1), tracking=1, alpha=alpha)
                self.typo.draw(frame, c.subtitle, tx, card_y + int(round((31 if not self.layout.is_vertical else 50) * s)), self.TEXT_PRIMARY, "regular", self.typo.fit_size(c.subtitle, max_tw, "regular", s_sz, 0), alpha=alpha)


# =============================================================================
# 7. BUILT-IN MASTERCLASS ARTWORK GENERATORS (4 ICONIC STYLES)
# =============================================================================

def render_swiss_style(ctx: ArtboardContext, active_step: int, local_p: float, global_t: float) -> None:
    c, w, h = ctx.canvas, ctx.w, ctx.h
    paper, red, ink, guide = hex_bgr("#F4EFE6"), hex_bgr("#E63228"), hex_bgr("#141414"), hex_bgr("#00A8E8")
    c[:] = paper
    p0, p1, p2, p3 = ctx.step_progresses[:4]
    m = int(round(w * 0.075))
    gw, gh = w - m * 2, h - m * 2

    if p0 > 0.01:
        gp, ga, ov = Ease.out_expo(p0), (0.65 if p2 < 0.5 else 0.18), c.copy()
        cv2.rectangle(ov, (m, m), (m + gw, m + gh), guide, 1, cv2.LINE_AA)
        for col in range(1, 6):
            gx = m + int(round(col * gw / 6))
            cv2.line(ov, (gx, m), (gx, m + int(round(gh * gp))), guide, 1, cv2.LINE_AA)
        for row in range(1, 8):
            gy = m + int(round(row * gh / 8))
            cv2.line(ov, (m, gy), (m + int(round(gw * gp)), gy), guide, 1, cv2.LINE_AA)
        Gfx.draw_dashed_line(ov, (m, m + int(gh * 0.72)), (m + int(gw * gp), m + int(gh * 0.72) - int(gw * gp)), guide, 1, 7, 5)
        cv2.addWeighted(ov, ga, c, 1.0 - ga, 0, c)
        if p2 < 0.8:
            for col in range(6):
                ctx.typo.draw(c, f"C{col+1}", m + int(round((col + 0.5) * gw / 6)), m - int(h * 0.022), guide, "mono", max(9, int(h * 0.018)), align="center", valign="middle", alpha=ga)

    if p1 > 0.01:
        s1, s2, s3 = Ease.out_back(Ease.remap(p1, 0.0, 0.55)), Ease.out_expo(Ease.remap(p1, 0.25, 0.80)), Ease.out_expo(Ease.remap(p1, 0.45, 1.0))
        cx, cy = int(round(w * 0.68)), int(round(h * 0.45))
        if s1 > 0.02:
            cv2.circle(c, (cx, cy), max(2, int(round(w * 0.34 * s1))), red, -1, cv2.LINE_AA)
        if s2 > 0.02:
            bx1, by1, bx2, by2 = m, int(round(h * 0.68)), w - m, int(round(h * 0.22))
            cv2.line(c, (bx1, by1), (int(round(bx1 + (bx2 - bx1) * s2)), int(round(by1 + (by2 - by1) * s2))), ink, max(14, int(round(w * 0.095))), cv2.LINE_AA)
        if s3 > 0.02:
            cv2.ellipse(c, (cx, cy), (int(w * 0.41), int(w * 0.41)), 135, 0, int(round(180 * s3)), ink, max(2, int(w * 0.012)), cv2.LINE_AA)
            rx2 = m + int(round(gw * s3))
            cv2.line(c, (m, int(h * 0.74)), (rx2, int(h * 0.74)), ink, max(3, int(h * 0.008)), cv2.LINE_AA)
            cv2.line(c, (m, int(h * 0.765)), (rx2, int(h * 0.765)), ink, max(1, int(h * 0.0025)), cv2.LINE_AA)

    if p2 > 0.01:
        t1, t2, t3 = Ease.out_expo(Ease.remap(p2, 0.0, 0.48)), Ease.out_expo(Ease.remap(p2, 0.22, 0.72)), Ease.out_expo(Ease.remap(p2, 0.48, 1.0))
        hsz, sy = int(round(h * 0.092)), int(round((1.0 - t1) * h * 0.03))
        ctx.typo.draw(c, "FORM", m, int(h * 0.095) + sy, ink, "bold", hsz, tracking=-2, alpha=t1)
        ctx.typo.draw(c, "FOLLOWS", m, int(h * 0.185) + sy, ink, "bold", hsz, tracking=-2, alpha=t2)
        ctx.typo.draw(c, "GRID.", m, int(h * 0.275) + sy, red, "bold", hsz, tracking=-2, alpha=t2)
        msz, ym = max(9, int(round(h * 0.022))), int(round(h * 0.80))
        c1, c2, c3 = m, m + int(round(gw * 0.38)), m + int(round(gw * 0.72))
        ctx.typo.draw(c, "ZURICH 1957", c1, ym, ink, "bold", msz, alpha=t3)
        ctx.typo.draw(c, "KUNSTHALLE", c1, ym + int(h * 0.032), ink, "regular", msz, alpha=t3)
        ctx.typo.draw(c, "MODULAR 6x8", c2, ym, ink, "bold", msz, alpha=t3)
        ctx.typo.draw(c, "AKZIDENZ TYPE", c2, ym + int(h * 0.032), ink, "regular", msz, alpha=t3)
        ctx.typo.draw(c, "NO. 01", c3, ym, red, "mono", int(msz * 1.1), alpha=t3)
        ctx.typo.draw(c, "ARCHIVE", c3, ym + int(h * 0.032), ink, "mono", msz, alpha=t3)

    if p3 > 0.01:
        Gfx.apply_paper_grain(c, ctx.grain, strength=0.75 * p3)
        ml, cm = max(8, int(w * 0.03)), lerp_color(paper, ink, 0.55 * p3)
        for y0 in (m, h - m):
            cv2.line(c, (0, y0), (ml, y0), cm, 1)
            cv2.line(c, (w - ml, y0), (w, y0), cm, 1)


def render_bauhaus_style(ctx: ArtboardContext, active_step: int, local_p: float, global_t: float) -> None:
    c, w, h = ctx.canvas, ctx.w, ctx.h
    paper, red, yellow, blue, ink, guide = hex_bgr("#EFE8D8"), hex_bgr("#D93829"), hex_bgr("#F2B705"), hex_bgr("#1E4D92"), hex_bgr("#1C1C1C"), hex_bgr("#3B6EB5")
    c[:] = paper
    p0, p1, p2, p3 = ctx.step_progresses[:4]
    cx, cy = int(w * 0.50), int(h * 0.44)

    if p0 > 0.01:
        gp, ga, ov = Ease.out_expo(p0), (0.55 if p2 < 0.5 else 0.14), c.copy()
        rm = int(w * 0.34)
        cv2.ellipse(ov, (cx, cy), (rm, rm), -90, 0, int(360 * gp), guide, 1, cv2.LINE_AA)
        cv2.ellipse(ov, (cx, cy), (int(rm * 0.62), int(rm * 0.62)), 0, 0, int(360 * gp), guide, 1, cv2.LINE_AA)
        Gfx.draw_dashed_line(ov, (cx, int(h * 0.06)), (cx, int(h * 0.06 + h * 0.88 * gp)), guide, 1, 6, 5)
        Gfx.draw_dashed_line(ov, (int(w * 0.08), cy), (int(w * 0.08 + w * 0.84 * gp), cy), guide, 1, 6, 5)
        if gp > 0.3:
            cv2.polylines(ov, [np.array([[cx, int(cy - rm * 0.92)], [int(cx - rm * 0.82), int(cy + rm * 0.70)], [int(cx + rm * 0.82), int(cy + rm * 0.70)]], np.int32)], True, guide, 1, cv2.LINE_AA)
        cv2.addWeighted(ov, ga, c, 1.0 - ga, 0, c)

    if p1 > 0.01:
        sb, sy, sr, se = Ease.out_back(Ease.remap(p1, 0, 0.40)), Ease.out_back(Ease.remap(p1, 0.20, 0.65)), Ease.out_back(Ease.remap(p1, 0.42, 0.85)), Ease.out_expo(Ease.remap(p1, 0.62, 1.0))
        if sb > 0.02:
            sr0 = int(round(w * 0.38 * sb))
            cv2.ellipse(c, (int(w * 0.16), int(h * 0.78)), (sr0, sr0), 270, 0, 90, blue, -1, cv2.LINE_AA)
            cv2.rectangle(c, (int(w * 0.56), int(h * 0.56)), (int(w * 0.56 + w * 0.26 * sb), int(h * 0.78)), blue, -1)
        if sy > 0.02:
            hr = int(round(w * 0.29 * sy))
            cv2.ellipse(c, (cx, cy), (hr, hr), 90, 0, 180, yellow, -1, cv2.LINE_AA)
            cv2.ellipse(c, (cx, cy), (int(hr * 0.72), int(hr * 0.72)), 270, 0, 180, yellow, -1, cv2.LINE_AA)
        if sr > 0.02:
            cv2.fillPoly(c, [np.array([[cx, int(cy - w * 0.14 * sr)], [cx, int(cy + w * 0.14 * sr)], [int(cx + w * 0.20 * sr), int(cy + w * 0.14 * sr)]], np.int32)], red, cv2.LINE_AA)
            cv2.circle(c, (int(w * 0.78), int(h * 0.20)), int(round(w * 0.085 * sr)), red, -1, cv2.LINE_AA)
        if se > 0.02:
            ex, ey = int(w * 0.40), int(h * 0.39)
            cv2.circle(c, (ex, ey), int(w * 0.075), paper, -1, cv2.LINE_AA)
            cv2.circle(c, (ex, ey), int(w * 0.075), ink, max(2, int(w * 0.008)), cv2.LINE_AA)
            cv2.circle(c, (ex, ey), int(w * 0.032), ink, -1, cv2.LINE_AA)
            cv2.ellipse(c, (cx, int(h * 0.56)), (int(w * 0.11 * se), int(w * 0.055 * se)), 0, 0, 180, ink, -1, cv2.LINE_AA)
            cv2.line(c, (cx, int(h * 0.12)), (cx, int(h * 0.12 + h * 0.66 * se)), ink, max(3, int(w * 0.015)), cv2.LINE_AA)

    if p2 > 0.01:
        tp = Ease.out_expo(p2)
        bw, bx, by, bh = int(round(w * 0.84 * tp)), int(w * 0.08), int(h * 0.81), int(h * 0.095)
        cv2.rectangle(c, (bx, by), (bx + bw, by + bh), ink, -1)
        if tp > 0.3:
            ctx.typo.draw(c, "BAUHAUS", bx + int(w * 0.035), by + bh // 2, paper, "bold", int(h * 0.052), tracking=4, valign="middle", alpha=tp)
            ctx.typo.draw(c, "1919", bx + bw - int(w * 0.03), by + bh // 2, yellow, "mono", int(h * 0.042), tracking=2, align="right", valign="middle", alpha=tp)
        ctx.typo.draw(c, "WEIMAR  •  DESSAU", int(w * 0.08), int(h * 0.08), ink, "mono", max(10, int(h * 0.022)), tracking=3, alpha=tp)
        for k in range(3):
            cv2.rectangle(c, (int(w * 0.08), int(h * 0.12 + k * h * 0.022)), (int(w * 0.08) + int(w * (0.14 - k * 0.035) * tp), int(h * 0.134 + k * h * 0.022)), [red, blue, yellow][k], -1)

    if p3 > 0.01:
        Gfx.apply_paper_grain(c, ctx.grain, strength=0.85 * p3)
        cv2.rectangle(c, (int(w * 0.035), int(h * 0.03)), (int(w * 0.965), int(h * 0.97)), ink, max(1, int(w * 0.004)))


def render_neobrutalism_style(ctx: ArtboardContext, active_step: int, local_p: float, global_t: float) -> None:
    c, w, h = ctx.canvas, ctx.w, ctx.h
    bg, lime, violet, coral, ink, grid_col = hex_bgr("#FAF9F5"), hex_bgr("#C8FF00"), hex_bgr("#7B61FF"), hex_bgr("#FF4D6D"), hex_bgr("#0D0D0D"), hex_bgr("#E2E0D8")
    c[:] = bg
    p0, p1, p2, p3 = ctx.step_progresses[:4]
    stroke, sh_off = max(3, int(round(w * 0.009))), max(6, int(round(w * 0.022)))

    if p0 > 0.01:
        gp, step = Ease.out_expo(p0), max(20, int(w * 0.07))
        for gx in range(0, w, step):
            cv2.line(c, (gx, 0), (gx, int(h * gp)), grid_col, 1)
        for gy in range(0, h, step):
            cv2.line(c, (0, gy), (int(w * gp), gy), grid_col, 1)
        pad = int(w * 0.06)
        fw, fh, bar_h = w - pad * 2, h - pad * 2, int(h * 0.065)
        cv2.rectangle(c, (pad, pad), (pad + int(fw * gp), pad + bar_h), lime, -1)
        cv2.rectangle(c, (pad, pad), (pad + fw, pad + fh), ink, stroke)
        cv2.line(c, (pad, pad + bar_h), (pad + fw, pad + bar_h), ink, stroke)
        if gp > 0.4:
            sq = int(bar_h * 0.42)
            for k, col in enumerate([coral, bg, violet]):
                bx, by = pad + int(w * 0.025) + k * int(sq * 1.45), pad + (bar_h - sq) // 2
                cv2.rectangle(c, (bx, by), (bx + sq, by + sq), col, -1)
                cv2.rectangle(c, (bx, by), (bx + sq, by + sq), ink, max(2, stroke // 2))
            ctx.typo.draw(c, "BRUTAL_POSTER.FIG", pad + fw - int(w * 0.025), pad + bar_h // 2, ink, "mono", max(9, int(h * 0.020)), align="right", valign="middle")

    if p1 > 0.01:
        s1, s2, s3 = Ease.out_back(Ease.remap(p1, 0, 0.52)), Ease.out_back(Ease.remap(p1, 0.30, 0.80)), Ease.out_back(Ease.remap(p1, 0.55, 1.0))
        cx0, cy0, cw, ch = int(w * 0.11), int(h * 0.18), int(round(w * 0.76 * s1)), int(round(h * 0.42 * s1))
        if cw > 10 and ch > 10:
            cv2.rectangle(c, (cx0 + sh_off, cy0 + sh_off), (cx0 + cw + sh_off, cy0 + ch + sh_off), ink, -1)
            cv2.rectangle(c, (cx0, cy0), (cx0 + cw, cy0 + ch), violet, -1)
            cv2.rectangle(c, (cx0, cy0), (cx0 + cw, cy0 + ch), ink, stroke)
        if s2 > 0.1:
            ex, ey, ew, eh = cx0 + int(w * 0.38), cy0 + int(h * 0.21), int(w * 0.25 * s2), int(h * 0.11 * s2)
            eye = np.array([[ex - ew, ey], [ex - ew // 2, ey - eh], [ex, ey - int(eh * 1.15)], [ex + ew // 2, ey - eh],
                            [ex + ew, ey], [ex + ew // 2, ey + eh], [ex, ey + int(eh * 1.15)], [ex - ew // 2, ey + eh]], np.int32)
            cv2.fillPoly(c, [eye + np.array([sh_off // 2, sh_off // 2])], ink, cv2.LINE_AA)
            cv2.fillPoly(c, [eye], bg, cv2.LINE_AA)
            cv2.polylines(c, [eye], True, ink, stroke, cv2.LINE_AA)
            ir = max(4, int(eh * 0.72))
            cv2.circle(c, (ex, ey), ir, lime, -1, cv2.LINE_AA)
            cv2.circle(c, (ex, ey), ir, ink, max(2, stroke - 1), cv2.LINE_AA)
            cv2.circle(c, (ex, ey), max(3, int(ir * 0.44)), ink, -1, cv2.LINE_AA)
            cv2.circle(c, (ex - ir // 4, ey - ir // 4), max(2, int(ir * 0.16)), bg, -1, cv2.LINE_AA)
        if s3 > 0.05:
            sx, sy, ro, ri = int(w * 0.80), int(h * 0.20), int(w * 0.13 * s3), int(w * 0.095 * s3)
            cv2.fillPoly(c, [Gfx.starburst_points(sx + sh_off // 2, sy + sh_off // 2, ro, ri, 12, 12)], ink, cv2.LINE_AA)
            star = Gfx.starburst_points(sx, sy, ro, ri, 12, 12)
            cv2.fillPoly(c, [star], lime, cv2.LINE_AA)
            cv2.polylines(c, [star], True, ink, max(2, stroke - 1), cv2.LINE_AA)
            if s3 > 0.6:
                ctx.typo.draw(c, "100%", sx, sy - int(h * 0.012), ink, "bold", max(9, int(h * 0.024)), align="center", valign="middle", angle=-10)
                ctx.typo.draw(c, "RAW", sx, sy + int(h * 0.015), ink, "mono", max(8, int(h * 0.018)), align="center", valign="middle", angle=-10)

    if p2 > 0.01:
        tp, tx = Ease.out_expo(p2), int(w * 0.11)
        px0, py0, pw0, ph0 = tx, int(h * 0.64), int(w * 0.48 * tp), int(h * 0.052)
        if pw0 > 20:
            Gfx.draw_rounded_rect(c, px0 + sh_off // 2, py0 + sh_off // 2, pw0, ph0, ph0 // 2, fill_color=ink)
            Gfx.draw_rounded_rect(c, px0, py0, pw0, ph0, ph0 // 2, fill_color=coral, border_color=ink, border_thickness=max(2, stroke - 1))
            if tp > 0.55:
                ctx.typo.draw(c, "ZERO BLUR  •  MAX CONTRAST", px0 + pw0 // 2, py0 + ph0 // 2, ink, "mono", max(8, int(h * 0.016)), align="center", valign="middle")
        ctx.typo.draw(c, "BREAK", tx, int(h * 0.715), ink, "bold", int(h * 0.088), tracking=-1, alpha=tp)
        ctx.typo.draw(c, "RULES.", tx, int(h * 0.798), ink, "bold", int(h * 0.088), tracking=-1, alpha=tp)

    if p3 > 0.01:
        pad, mh = int(w * 0.06), int(h * 0.048)
        my, mw = h - pad - mh, w - pad * 2
        scroll = int((global_t * 95) % max(1, w))
        marquee = "/// NEO-BRUTALISM /// HARD SHADOWS /// 4PX BORDERS /// RAW DESIGN /// "
        bar = np.full((mh, mw, 3), ink, dtype=np.uint8)
        ctx.typo.draw(bar, marquee + marquee, -scroll, mh // 2, lime, "mono", max(9, int(h * 0.020)), tracking=1, valign="middle")
        Gfx.blit_image_alpha(c, bar, pad, my, alpha=Ease.clamp01(p3 * 1.5))


def render_risograph_style(ctx: ArtboardContext, active_step: int, local_p: float, global_t: float) -> None:
    c, w, h = ctx.canvas, ctx.w, ctx.h
    paper, pink, teal, sun_yel, indigo = hex_bgr("#F5EBD6"), hex_bgr("#FF48B0"), hex_bgr("#00A99D"), hex_bgr("#FFB800"), hex_bgr("#1E1B4B")
    c[:] = paper
    p0, p1, p2, p3 = ctx.step_progresses[:4]
    sun_cx, sun_cy, sun_r = int(w * 0.50), int(h * 0.36), int(w * 0.25)
    mtn_b = np.array([[0, int(h * 0.58)], [int(w * 0.22), int(h * 0.38)], [int(w * 0.44), int(h * 0.53)], [int(w * 0.70), int(h * 0.35)], [w, int(h * 0.57)], [w, int(h * 0.72)], [0, int(h * 0.72)]], np.int32)
    mtn_f = np.array([[0, int(h * 0.64)], [int(w * 0.30), int(h * 0.48)], [int(w * 0.56), int(h * 0.62)], [int(w * 0.82), int(h * 0.46)], [w, int(h * 0.63)], [w, int(h * 0.74)], [0, int(h * 0.74)]], np.int32)

    def wave_poly(yb: float, amp: float, ph: float, ybot: float) -> np.ndarray:
        pts = [[int(round(x)), int(round(yb + math.sin((x / w) * math.pi * 4.0 + ph) * amp))] for x in np.linspace(0, w, 40)]
        pts.extend([[w, int(ybot)], [0, int(ybot)]])
        return np.array(pts, np.int32)

    if p0 > 0.01:
        gp, ga, ov, m = Ease.out_expo(p0), (0.65 if p1 < 0.4 else 0.16), c.copy(), int(w * 0.06)
        Gfx.draw_crop_marks(ov, m, m, w - 2 * m, h - 2 * m, length=int(w * 0.035), offset=int(w * 0.015), color=indigo)
        Gfx.draw_registration_mark(ov, w // 2, int(h * 0.04), int(w * 0.02), indigo, 1)
        Gfx.draw_registration_mark(ov, w // 2, int(h * 0.96), int(w * 0.02), indigo, 1)
        Gfx.draw_dashed_line(ov, (m, int(h * 0.58)), (m + int((w - 2 * m) * gp), int(h * 0.58)), pink, 1, 8, 6)
        Gfx.draw_dashed_line(ov, (m, int(h * 0.72)), (m + int((w - 2 * m) * gp), int(h * 0.72)), teal, 1, 8, 6)
        cv2.addWeighted(ov, ga, c, 1.0 - ga, 0, c)

    if p1 > 0.01:
        s_sun, s_mtn, s_wav = Ease.out_back(Ease.remap(p1, 0, 0.45)), Ease.out_expo(Ease.remap(p1, 0.25, 0.75)), Ease.out_expo(Ease.remap(p1, 0.50, 1.0))
        if s_sun > 0.02:
            sm = np.zeros((h, w), dtype=np.float32)
            cv2.circle(sm, (sun_cx, sun_cy), int(round(sun_r * s_sun)), 1.0, -1, cv2.LINE_AA)
            Gfx.multiply_paint_mask(c, sm, sun_yel, 0.96)
            rm = np.zeros((h, w), dtype=np.float32)
            cv2.circle(rm, (sun_cx, sun_cy), int(round(sun_r * 1.25 * s_sun)), 1.0, max(2, int(w * 0.012)), cv2.LINE_AA)
            Gfx.multiply_paint_mask(c, rm, pink, 0.85)
        if s_mtn > 0.02:
            for poly, col, st in ((mtn_b, pink, 0.90), (mtn_f, teal, 0.92)):
                pm = np.zeros((h, w), dtype=np.float32)
                cv2.fillPoly(pm, [poly], 1.0, cv2.LINE_AA)
                Gfx.multiply_paint_mask(c, pm, col, s_mtn * st)
        if s_wav > 0.02:
            for yb, ph, col, st in ((h * 0.69, global_t * 1.4, teal, 0.95), (h * 0.76, -global_t * 1.2 + 1.8, pink, 0.85)):
                wm = np.zeros((h, w), dtype=np.float32)
                cv2.fillPoly(wm, [wave_poly(yb, h * 0.023, ph, h * 0.88)], 1.0, cv2.LINE_AA)
                Gfx.multiply_paint_mask(c, wm, col, s_wav * st)

    if p2 > 0.01:
        hp, tp = Ease.out_expo(Ease.remap(p2, 0.0, 0.7)), Ease.out_expo(Ease.remap(p2, 0.35, 1.0))
        sky = np.zeros((h, w), dtype=np.float32)
        sky[: int(h * 0.52), :] = 1.0
        cv2.circle(sky, (sun_cx, sun_cy), int(sun_r * 0.92), 0.0, -1, cv2.LINE_AA)
        Gfx.multiply_paint_mask(c, ctx.halftone * sky * 0.78 * hp, pink, 1.0)
        if tp > 0.02:
            ctx.typo.draw(c, "RISO  EDITION  //  04", w // 2, int(h * 0.085), indigo, "mono", max(10, int(h * 0.024)), tracking=4, align="center", alpha=tp)
            bx0, by0, bh0 = int(w * 0.07), int(h * 0.85), int(h * 0.085)
            bw0 = w - bx0 * 2
            bm = np.zeros((h, w), dtype=np.float32)
            cv2.rectangle(bm, (bx0, by0), (bx0 + bw0, by0 + bh0), 1.0, -1)
            Gfx.multiply_paint_mask(c, bm, indigo, 0.92 * tp)
            ctx.typo.draw(c, "SOLARIS", bx0 + int(w * 0.03), by0 + bh0 // 2, paper, "bold", int(h * 0.048), tracking=4, valign="middle", alpha=tp)
            ctx.typo.draw(c, "2-INK OVERPRINT", bx0 + bw0 - int(w * 0.03), by0 + bh0 // 2, sun_yel, "mono", max(9, int(h * 0.020)), tracking=1, align="right", valign="middle", alpha=tp)

    if p3 > 0.01:
        clean_v, riso_v = c.copy(), c.copy()
        dx, dy = max(2, int(round(w * 0.008))), max(1, int(round(h * 0.004)))
        b, g, r = cv2.split(riso_v)
        riso_v = cv2.merge([
            cv2.warpAffine(b, np.float32([[1, 0, -dx], [0, 1, dy]]), (w, h), borderMode=cv2.BORDER_REPLICATE),
            g,
            cv2.warpAffine(r, np.float32([[1, 0, dx], [0, 1, -dy]]), (w, h), borderMode=cv2.BORDER_REPLICATE),
        ])
        Gfx.apply_paper_grain(riso_v, ctx.grain, strength=1.25)
        if p3 < 0.85:
            sx = max(1, min(w - 1, int(round(w * Ease.in_out_cubic(Ease.remap(p3, 0.0, 0.82))))))
            c[:, :sx], c[:, sx:] = riso_v[:, :sx], clean_v[:, sx:]
            cv2.line(c, (sx, 0), (sx, h), hex_bgr("#FFFFFF"), max(2, int(w * 0.005)), cv2.LINE_AA)
            pw, ph = int(w * 0.24), int(h * 0.04)
            px, py = max(8, min(w - pw - 8, sx - pw // 2)), int(h * 0.50) - ph // 2
            Gfx.draw_rounded_rect(c, px, py, pw, ph, ph // 2, fill_color=indigo, border_color=hex_bgr("#FFFFFF"), border_thickness=1)
            ctx.typo.draw(c, "RISO FINISH", px + pw // 2, py + ph // 2, sun_yel, "mono", max(8, int(h * 0.017)), align="center", valign="middle")
        else:
            c[:] = riso_v


def create_default_blueprints() -> List[StyleBlueprint]:
    total = 4
    return [
        StyleBlueprint(
            index=0, total_styles=total, title="SWISS INTERNATIONAL", era_badge="ZURICH 1957 // MODERNIST GRID",
            summary="Mathematical grids, asymmetric negative space, and bold sans-serif tension.",
            accent_hex="#E63228", paper_hex="#F4EFE6",
            palette=[PaletteColor("Paper", "#F4EFE6", "BASE"), PaletteColor("Vermilion", "#E63228", "ACCENT"),
                     PaletteColor("Carbon", "#141414", "INK"), PaletteColor("Cyan", "#00A8E8", "GRID")],
            steps=[
                DesignStep("grid", "01 GRID", "Modular_Grid_6x8", "GUIDE", "MATHEMATICAL STRUCTURE",
                           "A 6x8 modular grid aligns every element to strict proportions before adding color.",
                           [CalloutSpec("6x8 MODULE", "Strict vertical columns", (0.34, 0.22), "left", 0.26, "#00A8E8")], 1.35),
                DesignStep("form", "02 FORM", "Vermilion_Disc_&_Beam", "VECTOR", "DYNAMIC ASYMMETRY",
                           "Cropping the red circle off-edge creates instant tension against the diagonal beam.",
                           [CalloutSpec("ASYMMETRIC CROP", "Bleeds past right edge", (0.76, 0.45), "right", 0.44, "#E63228")], 1.45),
                DesignStep("type", "03 TYPE", "Akzidenz_Flush_Left", "TYPE", "TIGHT TRACKING HIERARCHY",
                           "Flush-left stacked capitals lock onto Column 1 while micro-metadata anchors the footer.",
                           [CalloutSpec("FLUSH-LEFT LOCK", "Zero centering, -2 track", (0.14, 0.20), "left", 0.22, "#F2B705")], 1.45),
                DesignStep("finish", "04 FINISH", "Archival_Paper_Tooth", "TEXTURE", "TACTILE PRINT REALISM",
                           "Subtle paper tooth and printer crop marks turn flat vectors into a collectible poster.",
                           [CalloutSpec("PRINT CROP MARKS", "Editorial press finish", (0.94, 0.08), "right", 0.16, "#00D4FF")], 1.25),
            ],
            render_step_fn=render_swiss_style, hold_sec=1.15,
        ),
        StyleBlueprint(
            index=1, total_styles=total, title="BAUHAUS GEOMETRIC", era_badge="WEIMAR 1919 // FORM & FUNCTION",
            summary="Reducing organic illustration into pure circles, triangles, and the primary triad.",
            accent_hex="#F2B705", paper_hex="#EFE8D8",
            palette=[PaletteColor("Parchment", "#EFE8D8", "CANVAS"), PaletteColor("Cadmium", "#F2B705", "PRIMARY"),
                     PaletteColor("Bauhaus Red", "#D93829", "PRIMARY"), PaletteColor("Cobalt", "#1E4D92", "PRIMARY")],
            steps=[
                DesignStep("grid", "01 COMPASS", "Compass_Axis_Rig", "GUIDE", "GEOMETRIC REDUCTION",
                           "Every facial curve snaps to concentric compass circles and an equilateral triangle.",
                           [CalloutSpec("COMPASS RIG", "Pure radial symmetry", (0.50, 0.25), "left", 0.26, "#3B6EB5")], 1.30),
                DesignStep("form", "02 SHAPES", "Triad_Portrait_Totem", "SHAPE", "PRIMARY COLOR BALANCE",
                           "Yellow, Red, and Cobalt balance warm vs. cool weight without any gradients.",
                           [CalloutSpec("PRIMARY TRIAD", "Yellow + Red + Cobalt", (0.62, 0.48), "right", 0.46, "#F2B705"),
                            CalloutSpec("NEGATIVE EYE", "High-contrast anchor", (0.40, 0.39), "left", 0.42, "#D93829")], 1.55),
                DesignStep("type", "03 TYPE", "Constructivist_Plate", "TYPE", "ARCHITECTURAL LOCKUP",
                           "A heavy black base beam grounds the portrait and frames bold spaced capitals.",
                           [CalloutSpec("FOUNDATION BAR", "Anchors shape weight", (0.28, 0.85), "left", 0.78, "#F2B705")], 1.35),
                DesignStep("finish", "04 FINISH", "Lithograph_Grain_Pass", "FX", "VINTAGE LITHOGRAPH",
                           "Warm parchment grain and hairline border unify the poster into a 1920s print.",
                           [CalloutSpec("LITHO TOOTH", "Organic print texture", (0.86, 0.82), "right", 0.76, "#00D4FF")], 1.20),
            ],
            render_step_fn=render_bauhaus_style, hold_sec=1.15,
        ),
        StyleBlueprint(
            index=2, total_styles=total, title="NEO-BRUTALISM", era_badge="DIGITAL 2020s // ANTI-POLISH POP",
            summary="Exposed UI chrome, 4px ink outlines, zero-blur hard shadows, and acid lime contrast.",
            accent_hex="#C8FF00", paper_hex="#FAF9F5",
            palette=[PaletteColor("Off-White", "#FAF9F5", "BG"), PaletteColor("Acid Lime", "#C8FF00", "POP"),
                     PaletteColor("Electric", "#7B61FF", "CARD"), PaletteColor("Coral", "#FF4D6D", "BADGE")],
            steps=[
                DesignStep("grid", "01 CHROME", "Exposed_Window_Frame", "UI", "EXPOSED STRUCTURE",
                           "Instead of hiding layout scaffolding, Neo-Brutalism celebrates raw browser chrome.",
                           [CalloutSpec("WINDOW CHROME", "Exposed OS title bar", (0.24, 0.09), "left", 0.16, "#C8FF00")], 1.30),
                DesignStep("form", "02 SHADOW", "Hard_Shadow_Eye_Sticker", "VECTOR", "ZERO-BLUR ELEVATION",
                           "Solid offset black shadows replace soft blurs so flat stickers pop off the page.",
                           [CalloutSpec("HARD SHADOW", "0px blur, solid ink offset", (0.84, 0.56), "right", 0.56, "#7B61FF"),
                            CalloutSpec("ACID STICKER", "12-pt starburst badge", (0.80, 0.20), "right", 0.24, "#C8FF00")], 1.55),
                DesignStep("type", "03 TYPE", "Oversized_Stack_&_Pill", "TYPE", "MAX CONTRAST TYPE",
                           "Tight black grotesque headlines paired with saturated coral status pills grab attention.",
                           [CalloutSpec("STATUS PILL", "Coral + thick ink stroke", (0.35, 0.66), "left", 0.64, "#FF4D6D")], 1.35),
                DesignStep("finish", "04 TICKER", "Kinetic_Marquee_Bar", "MOTION", "KINETIC ENERGY",
                           "A scrolling brutalist ticker bar injects continuous motion into static poster type.",
                           [CalloutSpec("LIVE MARQUEE", "Scrolling brutalist bar", (0.50, 0.91), "left", 0.85, "#C8FF00")], 1.30),
            ],
            render_step_fn=render_neobrutalism_style, hold_sec=1.15,
        ),
        StyleBlueprint(
            index=3, total_styles=total, title="RISOGRAPH HALFTONE", era_badge="ANALOG ZINE // SPOT INK OVERPRINT",
            summary="Translucent fluorescent spot inks, Ben-Day sky dots, and tactile plate misregistration.",
            accent_hex="#FF48B0", paper_hex="#F5EBD6",
            palette=[PaletteColor("Soy Cream", "#F5EBD6", "PAPER"), PaletteColor("Fluoro Pink", "#FF48B0", "INK 1"),
                     PaletteColor("Riso Teal", "#00A99D", "INK 2"), PaletteColor("Solar Gold", "#FFB800", "INK 3")],
            steps=[
                DesignStep("grid", "01 PLATES", "Registration_Marks", "PRESS", "SPOT COLOR SEPARATION",
                           "Risograph prints one ink drum at a time, aligned by press crop & crosshair targets.",
                           [CalloutSpec("PRESS TARGETS", "Drum alignment marks", (0.50, 0.05), "left", 0.14, "#FF48B0")], 1.25),
                DesignStep("form", "02 BLEND", "Multiply_Ink_Landscape", "BLEND", "MULTIPLY INK MAGIC",
                           "Fluorescent Pink over Yellow creates fiery orange; Pink over Teal creates deep violet.",
                           [CalloutSpec("INK OVERPRINT", "Pink x Teal = Violet!", (0.38, 0.56), "left", 0.54, "#00A99D")], 1.55),
                DesignStep("type", "03 DOTS", "BenDay_Dot_Sky_Screen", "SCREEN", "HALFTONE SHADING",
                           "Graduated 45-degree dot screens simulate atmospheric depth using one ink color.",
                           [CalloutSpec("45° BEN-DAY", "Dot gradient sky screen", (0.24, 0.22), "left", 0.24, "#FF48B0")], 1.45),
                DesignStep("finish", "04 RISO", "Misregistration_Wipe", "PRINT", "IMPERFECT CHARM",
                           "A 3px color plate shift plus heavy soy-paper grain gives digital art analog soul.",
                           [CalloutSpec("PLATE SHIFT", "3px ink misregistration", (0.76, 0.42), "right", 0.40, "#FFB800")], 1.60),
            ],
            render_step_fn=render_risograph_style, hold_sec=1.25,
        ),
    ]


# =============================================================================
# 8. SCENE DIRECTOR, STORYBOARD & AUDIO SYNTHESIZER
# =============================================================================

@dataclass
class AudioCue:
    time_sec: float
    kind: str


class TimelineDirector:
    def __init__(self, blueprints: List[StyleBlueprint], layout: StageLayout, typo: TypographyEngine, config: StudioConfig):
        self.blueprints, self.layout, self.typo, self.config = blueprints, layout, typo, config
        self.hud = StudioHUD(layout, typo, config)
        self.hook_dur, self.outro_dur = 2.4, 3.2
        self.style_segments: List[Tuple[float, float, StyleBlueprint]] = []
        self.audio_cues: List[AudioCue] = [AudioCue(0.05, "bass"), AudioCue(0.65, "whoosh")]

        t = self.hook_dur
        for bp in blueprints:
            s0 = t
            self.audio_cues.append(AudioCue(t + 0.02, "bass"))
            for st in bp.steps:
                self.audio_cues.append(AudioCue(t + 0.06, "pop"))
                if st.callouts:
                    self.audio_cues.append(AudioCue(t + st.duration_sec * 0.35, "whoosh"))
                t += st.duration_sec
            self.audio_cues.append(AudioCue(t + 0.02, "chime"))
            t += bp.hold_sec
            self.style_segments.append((s0, t, bp))

        self.audio_cues.extend([AudioCue(t + 0.05, "bass"), AudioCue(t + 0.45, "chime")])
        self.total_duration = t + self.outro_dur

        ab_w, ab_h = layout.artboard[2], layout.artboard[3]
        self._grains = {bp.index: Gfx.make_paper_grain(ab_w, ab_h, seed=config.seed + bp.index * 17, intensity=11.0) for bp in blueprints}
        self._halftones = {bp.index: Gfx.make_halftone_screen(ab_w, ab_h, spacing=max(7, int(ab_w * 0.017)), angle_deg=45.0) for bp in blueprints}
        self._completed_posters = self._render_completed_snapshots(ab_w, ab_h)

    def _render_completed_snapshots(self, ab_w: int, ab_h: int) -> Dict[int, np.ndarray]:
        snaps: Dict[int, np.ndarray] = {}
        for bp in self.blueprints:
            canvas = np.full((ab_h, ab_w, 3), hex_bgr(bp.paper_hex), dtype=np.uint8)
            ctx = ArtboardContext(canvas, ab_w, ab_h, self.typo, self._grains[bp.index], self._halftones[bp.index], 2.5, [1.0] * len(bp.steps))
            bp.render_step_fn(ctx, len(bp.steps) - 1, 1.0, 2.5)
            snaps[bp.index] = canvas
        return snaps

    def key_timestamps(self) -> List[Tuple[str, float]]:
        shots: List[Tuple[str, float]] = [("00_HOOK", 1.8)]
        for s0, s1, bp in self.style_segments:
            acc = s0
            for st in bp.steps:
                shots.append((f"S{bp.index+1}_{st.short_label.replace(' ', '_')}", acc + st.duration_sec * 0.85))
                acc += st.duration_sec
            shots.append((f"S{bp.index+1}_FINAL", s1 - bp.hold_sec * 0.3))
        shots.append(("99_OUTRO", self.total_duration - 0.8))
        return shots

    def render_frame(self, t: float) -> np.ndarray:
        if t < self.hook_dur:
            return self._render_hook(t)
        for s_start, s_end, bp in self.style_segments:
            if s_start <= t < s_end:
                return self._render_style_frame(bp, t - s_start, t)
        return self._render_outro(t - (self.total_duration - self.outro_dur))

    def _render_hook(self, t: float) -> np.ndarray:
        W, H, s = self.layout.W, self.layout.H, self.layout.s
        frame = self.hud.render_backdrop(hex_bgr("#E63228"))
        n = len(self.blueprints)
        if not self.layout.is_vertical:
            ch = int(round(280 * s))
            cw = int(round(ch * 0.75))
            sp = int(round(cw * 0.95))
            by = int(round(H * 0.65)) - ch // 2
            coords = [(W // 2 - ((n - 1) * sp) // 2 + idx * sp - cw // 2, by) for idx in range(n)]
        else:
            cw, ch = int(round(W * 0.37)), int(round(W * 0.37 / 0.75))
            gx, gy, sx0, sy0 = int(round(44 * s)), int(round(36 * s)), (W - (int(round(W * 0.37)) * 2 + int(round(44 * s)))) // 2, int(round(H * 0.39))
            coords = [(sx0 + (idx % 2) * (cw + gx), sy0 + (idx // 2) * (ch + gy)) for idx in range(n)]

        for idx, bp in enumerate(self.blueprints):
            ep = Ease.out_back(Ease.remap(t, 0.12 + idx * 0.12, 0.72 + idx * 0.12))
            if ep <= 0.02:
                continue
            snap = cv2.resize(self._completed_posters[bp.index], (cw, ch), interpolation=cv2.INTER_AREA)
            cx, cy = coords[idx][0], int(round(coords[idx][1] + (1.0 - ep) * 120 * s + math.sin(t * 2.5 + idx) * 5 * s))
            Gfx.draw_soft_shadow(frame, cx, cy, cw, ch, radius=int(8 * s), offset_y=int(12 * s), blur=int(20 * s), opacity=0.55)
            Gfx.blit_image_alpha(frame, snap, cx, cy, alpha=Ease.clamp01(ep))
            Gfx.draw_rounded_rect(frame, cx, cy, cw, ch, int(4 * s), border_color=hex_bgr(bp.accent_hex), border_thickness=max(1, int(2 * s)), border_alpha=0.85)
            self.typo.draw(frame, f"0{idx + 1}", cx + int(10 * s), cy + int(10 * s), hex_bgr("#FFFFFF"), "mono", int((14 if not self.layout.is_vertical else 22) * s))

        p_tag, p_h1, p_sub = Ease.out_expo(Ease.remap(t, 0.0, 0.45)), Ease.out_expo(Ease.remap(t, 0.15, 0.65)), Ease.out_expo(Ease.remap(t, 0.40, 0.90))
        top_y = int(round(H * (0.12 if not self.layout.is_vertical else 0.11)))
        pw, ph = int(round((290 if not self.layout.is_vertical else 460) * s)), int(round((34 if not self.layout.is_vertical else 52) * s))
        Gfx.draw_rounded_rect(frame, W // 2 - pw // 2, top_y, pw, ph, ph // 2, fill_color=hex_bgr("#E63228"), fill_alpha=0.22 * p_tag, border_color=hex_bgr("#E63228"), border_alpha=p_tag)
        self.typo.draw(frame, f"{self.config.channel_name} // MASTERCLASS", W // 2, top_y + ph // 2, hex_bgr("#FF6B6B"), "mono", int((13 if not self.layout.is_vertical else 22) * s), tracking=2, align="center", valign="middle", alpha=p_tag)
        h1_sz = int(round((62 if not self.layout.is_vertical else 82) * s))
        self.typo.draw(frame, "4 DESIGN STYLES", W // 2, top_y + int(round((72 if not self.layout.is_vertical else 108) * s)), hex_bgr("#F4F6FA"), "bold", h1_sz, tracking=1, align="center", alpha=p_h1)
        self.typo.draw(frame, "BUILT PIECE BY PIECE", W // 2, top_y + int(round((140 if not self.layout.is_vertical else 204) * s)), hex_bgr("#F2B705"), "bold", int(round(h1_sz * 0.62)), tracking=2, align="center", alpha=p_sub)
        return frame

    def _render_style_frame(self, bp: StyleBlueprint, local_t: float, global_t: float) -> np.ndarray:
        frame = self.hud.render_backdrop(hex_bgr(bp.accent_hex))
        step_progresses, active_idx, local_step_p, acc, found = [], 0, 1.0, 0.0, False
        for i, st in enumerate(bp.steps):
            end = acc + st.duration_sec
            if local_t <= acc:
                step_progresses.append(0.0)
            elif local_t >= end:
                step_progresses.append(1.0)
            else:
                p = (local_t - acc) / max(1e-4, st.duration_sec)
                step_progresses.append(p)
                active_idx, local_step_p, found = i, p, True
            acc = end
        if not found and local_t >= acc:
            active_idx, local_step_p = len(bp.steps) - 1, 1.0

        enter_p = Ease.out_expo(Ease.remap(local_t, 0.0, 0.35))
        abx, aby, abw, abh = self.layout.artboard
        s = self.layout.s
        hold_t = max(0.0, local_t - acc)
        hold_zoom = 1.0 + 0.025 * Ease.smoothstep(hold_t / max(0.1, bp.hold_sec)) if hold_t > 0.0 else 1.0
        zw, zh = int(round(abw * hold_zoom)), int(round(abh * hold_zoom))
        zx, zy = abx - (zw - abw) // 2, aby + int(round((1.0 - enter_p) * 24 * s)) - (zh - abh) // 2
        ab_rect = (zx, zy, zw, zh)

        ab_canvas = np.full((abh, abw, 3), hex_bgr(bp.paper_hex), dtype=np.uint8)
        bp.render_step_fn(ArtboardContext(ab_canvas, abw, abh, self.typo, self._grains[bp.index], self._halftones[bp.index], local_t, step_progresses), active_idx, local_step_p, local_t)
        ab_disp = cv2.resize(ab_canvas, (zw, zh), interpolation=cv2.INTER_LINEAR) if (zw != abw or zh != abh) else ab_canvas

        Gfx.draw_soft_shadow(frame, zx, zy, zw, zh, radius=int(4 * s), offset_y=int(16 * s), blur=int(28 * s), opacity=0.62 * enter_p)
        Gfx.draw_crop_marks(frame, zx, zy, zw, zh, length=int(12 * s), offset=int(6 * s), color=hex_bgr("#4C566E"))
        Gfx.blit_image_alpha(frame, ab_disp, zx, zy, alpha=enter_p)
        Gfx.draw_rounded_rect(frame, zx, zy, zw, zh, 2, border_color=hex_bgr("#FFFFFF"), border_thickness=1, border_alpha=0.18 * enter_p)

        self.hud.draw_header_and_progress(frame, bp, active_idx, global_t / max(1e-4, self.total_duration))
        self.hud.draw_sidebar_inspector(frame, bp, active_idx)
        self.hud.draw_callouts(frame, bp.steps[active_idx].callouts, ab_rect, local_step_p if local_t < acc else 1.0)
        return frame

    def _render_outro(self, local_t: float) -> np.ndarray:
        W, H, s = self.layout.W, self.layout.H, self.layout.s
        frame = self.hud.render_backdrop(hex_bgr("#7B61FF"))
        p_t = Ease.out_expo(Ease.remap(local_t, 0.0, 0.55))
        self.typo.draw(frame, "WHICH STYLE WINS?", W // 2, int(round(H * 0.10)), hex_bgr("#F4F6FA"), "bold", int((46 if not self.layout.is_vertical else 68) * s), tracking=2, align="center", alpha=p_t)
        self.typo.draw(frame, "COMMENT 1 - 4 BELOW  •  SUBSCRIBE FOR MORE", W // 2, int(round(H * 0.17)), hex_bgr("#C8FF00"), "mono", int((17 if not self.layout.is_vertical else 24) * s), tracking=2, align="center", alpha=p_t)

        n = len(self.blueprints)
        if not self.layout.is_vertical:
            ch = int(round(H * 0.54))
            cw = int(round(ch * 0.75))
            gap = int(round(26 * s))
            sx0, cy = (W - (n * cw + (n - 1) * gap)) // 2, int(round(H * 0.26))
            for i, bp in enumerate(self.blueprints):
                ep = Ease.out_back(Ease.remap(local_t, 0.10 + i * 0.12, 0.65 + i * 0.12))
                if ep <= 0.02:
                    continue
                cx, yo = sx0 + i * (cw + gap), int(round((1.0 - ep) * 60 * s))
                snap = cv2.resize(self._completed_posters[bp.index], (cw, ch), interpolation=cv2.INTER_AREA)
                Gfx.draw_soft_shadow(frame, cx, cy + yo, cw, ch, radius=int(6 * s), offset_y=int(14 * s), blur=int(24 * s), opacity=0.6)
                Gfx.blit_image_alpha(frame, snap, cx, cy + yo, alpha=Ease.clamp01(ep))
                Gfx.draw_rounded_rect(frame, cx, cy + yo, cw, ch, int(4 * s), border_color=hex_bgr(bp.accent_hex), border_thickness=2)
                self.typo.draw(frame, f"0{i + 1} // {bp.title.split()[0]}", cx + cw // 2, cy + yo + ch + int(22 * s), hex_bgr(bp.accent_hex), "mono", int(14 * s), align="center", alpha=Ease.clamp01(ep))
        else:
            cw, ch, gx, gy = int(round(W * 0.40)), int(round(W * 0.40 / 0.75)), int(round(W * 0.06)), int(round(38 * s))
            sx0, sy0 = (W - (cw * 2 + gx)) // 2, int(round(H * 0.25))
            for i, bp in enumerate(self.blueprints):
                ep = Ease.out_back(Ease.remap(local_t, 0.10 + i * 0.12, 0.65 + i * 0.12))
                if ep <= 0.02:
                    continue
                cx, cy = sx0 + (i % 2) * (cw + gx), sy0 + (i // 2) * (ch + gy + int(32 * s)) + int((1.0 - ep) * 50 * s)
                snap = cv2.resize(self._completed_posters[bp.index], (cw, ch), interpolation=cv2.INTER_AREA)
                Gfx.draw_soft_shadow(frame, cx, cy, cw, ch, radius=int(8 * s), offset_y=int(12 * s), blur=int(20 * s), opacity=0.6)
                Gfx.blit_image_alpha(frame, snap, cx, cy, alpha=Ease.clamp01(ep))
                Gfx.draw_rounded_rect(frame, cx, cy, cw, ch, int(6 * s), border_color=hex_bgr(bp.accent_hex), border_thickness=2)
                self.typo.draw(frame, f"0{i + 1} {bp.title.split()[0]}", cx + cw // 2, cy + ch + int(22 * s), hex_bgr(bp.accent_hex), "mono", int(22 * s), align="center")

        self.typo.draw(frame, f"{self.config.channel_name}  •  {self.config.channel_handle}", W // 2, int(round(H * 0.92)), hex_bgr("#8C96AA"), "mono", int((15 if not self.layout.is_vertical else 22) * s), tracking=2, align="center", alpha=p_t)
        return frame


class ProceduralAudioSynth:
    def __init__(self, sample_rate: int = 44100):
        self.sr = sample_rate

    def _add_clip(self, buf: np.ndarray, t_sec: float, mono: np.ndarray, pan: float = 0.0) -> None:
        start = int(round(t_sec * self.sr))
        if start >= len(buf) or start + len(mono) <= 0:
            return
        src_s, dst_s = max(0, -start), max(0, start)
        length = min(len(mono) - src_s, len(buf) - dst_s)
        if length <= 0:
            return
        seg = mono[src_s:src_s + length]
        buf[dst_s:dst_s + length, 0] += seg * math.sqrt(0.5 * (1.0 - pan))
        buf[dst_s:dst_s + length, 1] += seg * math.sqrt(0.5 * (1.0 + pan))

    def synthesize_to_wav(self, duration_sec: float, cues: List[AudioCue], wav_path: str, seed: int = 42) -> None:
        n_samples = int(math.ceil((duration_sec + 0.2) * self.sr))
        stereo, t_all = np.zeros((n_samples, 2), dtype=np.float32), np.arange(n_samples, dtype=np.float32) / self.sr
        chords = [[130.81, 196.0, 246.94, 293.66], [110.0, 164.81, 220.0, 246.94],
                  [87.31, 174.61, 220.0, 261.63], [98.0, 196.0, 246.94, 329.63]]
        pad = np.zeros(n_samples, dtype=np.float32)
        for idx in range(int(math.ceil(duration_sec / 3.5))):
            cs, ce = int(idx * 3.5 * self.sr), min(n_samples, int((idx + 1) * 3.5 * self.sr))
            if cs >= ce:
                break
            lt = t_all[cs:ce] - idx * 3.5
            env = np.minimum(1.0, lt / 0.45) * np.minimum(1.0, ((ce - cs) / self.sr - lt) / 0.45)
            pad[cs:ce] += sum(0.25 * np.sin(2.0 * np.pi * f * lt) + 0.05 * np.sin(4.0 * np.pi * f * lt) for f in chords[idx % 4]) * env * 0.085

        stereo[:, 0] += pad * (0.92 + 0.08 * np.sin(2 * np.pi * 0.18 * t_all))
        stereo[:, 1] += pad * (0.92 - 0.08 * np.sin(2 * np.pi * 0.18 * t_all))

        rng = np.random.default_rng(seed)
        for i, cue in enumerate(cues):
            pan = 0.15 * math.sin(i * 1.3)
            if cue.kind == "pop":
                tt = np.arange(int(0.055 * self.sr), dtype=np.float32) / self.sr
                self._add_clip(stereo, cue.time_sec, np.sin(2 * np.pi * (880.0 - 460.0 * tt / 0.055) * tt) * np.exp(-tt * 65.0) * 0.24, pan)
            elif cue.kind == "whoosh":
                tt = np.arange(int(0.18 * self.sr), dtype=np.float32) / self.sr
                filt = np.convolve(rng.normal(0.0, 1.0, len(tt)).astype(np.float32), np.ones(14, dtype=np.float32) / 14.0, mode="same")
                self._add_clip(stereo, cue.time_sec, filt * (np.sin(np.pi * tt / 0.18) ** 1.6) * 0.22, -pan)
            elif cue.kind == "bass":
                tt = np.arange(int(0.28 * self.sr), dtype=np.float32) / self.sr
                phase = 2 * np.pi * np.cumsum(95.0 * np.exp(-tt * 4.5) + 38.0) / self.sr
                self._add_clip(stereo, cue.time_sec, np.sin(phase) * np.exp(-tt * 9.0) * 0.34, 0.0)
            elif cue.kind == "chime":
                tt = np.arange(int(0.45 * self.sr), dtype=np.float32) / self.sr
                sig = (0.5 * np.sin(2 * np.pi * 523.25 * tt) + 0.35 * np.sin(2 * np.pi * 783.99 * tt) + 0.2 * np.sin(2 * np.pi * 1046.5 * tt)) * np.exp(-tt * 6.5) * 0.20
                self._add_clip(stereo, cue.time_sec, sig, 0.0)

        fade_n = int(0.15 * self.sr)
        if n_samples > fade_n * 2:
            stereo[:fade_n] *= np.linspace(0.0, 1.0, fade_n)[:, None]
            stereo[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)[:, None]
        pcm = np.clip(np.tanh(stereo * 1.1) * 0.92 * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(self.sr)
            wf.writeframes(pcm.tobytes())


# =============================================================================
# 9. YOUTUBE THUMBNAIL, STORYBOARD & SUITE ORCHESTRATOR
# =============================================================================

class DesignSuiteEngine:
    def __init__(self, config: StudioConfig, blueprints: Optional[List[StyleBlueprint]] = None):
        self.config = config
        self.blueprints = blueprints if blueprints is not None else create_default_blueprints()
        self.typo = TypographyEngine(pure_opencv=config.pure_opencv)
        self.layout = StageLayout(config.format_preset.width, config.format_preset.height)
        self.director = TimelineDirector(self.blueprints, self.layout, self.typo, config)

    def generate_thumbnail(self, out_path: Optional[str] = None) -> str:
        out_path = out_path or self.config.output_thumb
        W, H = 1280, 720
        thumb = np.full((H, W, 3), hex_bgr("#0B0E14"), dtype=np.uint8)
        glow = np.zeros((180, 320, 3), dtype=np.uint8)
        cv2.circle(glow, (230, 90), 105, hex_bgr("#E63228"), -1)
        cv2.circle(glow, (145, 120), 85, hex_bgr("#7B61FF"), -1)
        cv2.addWeighted(thumb, 1.0, cv2.resize(cv2.GaussianBlur(glow, (45, 45), 0), (W, H), interpolation=cv2.INTER_LINEAR), 0.24, 0, thumb)

        card_h, card_w = 340, 255
        cards_x, cards_y, angles = [560, 775, 635, 855], [60, 40, 340, 325], [-6.0, 4.5, -3.5, 6.0]
        for idx, bp in enumerate(self.blueprints):
            snap = cv2.resize(self.director._completed_posters[bp.index], (card_w, card_h), interpolation=cv2.INTER_AREA)
            cv2.rectangle(snap, (0, 0), (card_w - 1, card_h - 1), hex_bgr(bp.accent_hex), 4)
            pad = 40
            cp, mp = np.zeros((card_h + pad * 2, card_w + pad * 2, 3), dtype=np.uint8), np.zeros((card_h + pad * 2, card_w + pad * 2), dtype=np.float32)
            cp[pad:pad + card_h, pad:pad + card_w], mp[pad:pad + card_h, pad:pad + card_w] = snap, 1.0
            M = cv2.getRotationMatrix2D((card_w / 2 + pad, card_h / 2 + pad), angles[idx], 1.0)
            rot_i = cv2.warpAffine(cp, M, (card_w + pad * 2, card_h + pad * 2), flags=cv2.INTER_LINEAR)
            rot_m = cv2.warpAffine(mp, M, (card_w + pad * 2, card_h + pad * 2), flags=cv2.INTER_LINEAR)
            Gfx.blit_color_mask(thumb, cv2.GaussianBlur(rot_m, (25, 25), 0), cards_x[idx] - pad + 12, cards_y[idx] - pad + 16, (0, 0, 0), 0.65)
            Gfx.blit_image_alpha(thumb, rot_i, cards_x[idx] - pad, cards_y[idx] - pad, mask=rot_m)
            bx, by = cards_x[idx] + 10, cards_y[idx] + 10
            Gfx.draw_rounded_rect(thumb, bx, by, 46, 32, 8, fill_color=hex_bgr("#0D1017"), border_color=hex_bgr(bp.accent_hex), border_thickness=2)
            self.typo.draw(thumb, f"0{idx + 1}", bx + 23, by + 16, hex_bgr("#FFFFFF"), "mono", 16, align="center", valign="middle")

        Gfx.blend_rect_alpha(thumb, 0, 0, 560, H, hex_bgr("#0B0E14"), 0.55)
        Gfx.draw_rounded_rect(thumb, 48, 72, 270, 44, 10, fill_color=hex_bgr("#C8FF00"))
        self.typo.draw(thumb, "PIECE BY PIECE", 183, 94, hex_bgr("#0D0D0D"), "bold", 20, tracking=2, align="center", valign="middle")
        self.typo.draw(thumb, "4 DESIGN", 48, 150, hex_bgr("#FFFFFF"), "bold", 96, tracking=-2)
        self.typo.draw(thumb, "STYLES", 48, 256, hex_bgr("#F2B705"), "bold", 96, tracking=-2)
        self.typo.draw(thumb, "EXPLAINED.", 48, 362, hex_bgr("#FFFFFF"), "bold", 78, tracking=-1)

        ly = 490
        for idx, bp in enumerate(self.blueprints):
            col = hex_bgr(bp.accent_hex)
            Gfx.draw_rounded_rect(thumb, 48, ly, 420, 38, 8, fill_color=hex_bgr("#161B26"), border_color=col, border_thickness=1)
            cv2.circle(thumb, (70, ly + 19), 7, col, -1, cv2.LINE_AA)
            self.typo.draw(thumb, f"0{idx + 1}  {bp.title}", 90, ly + 19, hex_bgr("#F4F6FA"), "mono", 16, tracking=1, valign="middle")
            ly += 48
        cv2.polylines(thumb, [np.array([[420, 395], [485, 365], [545, 378]], np.int32)], False, hex_bgr("#C8FF00"), 5, cv2.LINE_AA)
        cv2.arrowedLine(thumb, (510, 370), (565, 385), hex_bgr("#C8FF00"), 5, cv2.LINE_AA, tipLength=0.45)
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        cv2.imwrite(out_path, thumb)
        return out_path

    def generate_storyboard(self, out_path: Optional[str] = None, screenshots_dir: Optional[str] = None, cols: int = 4) -> str:
        """Render labeled visual storyboard contact sheet (and optional individual frame PNGs)."""
        out_path = out_path or self.config.output_storyboard
        shots = self.director.key_timestamps()
        tile_w = 480 if not self.layout.is_vertical else 270
        tile_h = int(round(tile_w * self.layout.H / self.layout.W))
        pad, hdr_h = 16, 32
        rows = math.ceil(len(shots) / cols)
        sheet = np.full((rows * (tile_h + hdr_h + pad) + pad, cols * (tile_w + pad) + pad, 3), hex_bgr("#0A0C12"), dtype=np.uint8)

        if screenshots_dir:
            os.makedirs(screenshots_dir, exist_ok=True)

        for idx, (label, ts) in enumerate(shots):
            fr = self.director.render_frame(ts)
            if screenshots_dir:
                cv2.imwrite(os.path.join(screenshots_dir, f"{idx:02d}_{label}.png"), fr)
            r_i, c_i = divmod(idx, cols)
            x0, y0 = pad + c_i * (tile_w + pad), pad + r_i * (tile_h + hdr_h + pad)
            cv2.rectangle(sheet, (x0, y0), (x0 + tile_w, y0 + hdr_h), hex_bgr("#161B26"), -1)
            self.typo.draw(sheet, f"{label}  (t={ts:.2f}s)", x0 + 10, y0 + hdr_h // 2, hex_bgr("#E2E8F0"), "mono", 14, valign="middle")
            sheet[y0 + hdr_h:y0 + hdr_h + tile_h, x0:x0 + tile_w] = cv2.resize(fr, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            cv2.rectangle(sheet, (x0, y0), (x0 + tile_w, y0 + hdr_h + tile_h), hex_bgr("#2D3748"), 1)

        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        cv2.imwrite(out_path, sheet)
        return out_path

    def render_video(self) -> Tuple[str, Optional[str], Optional[str]]:
        t0 = time.perf_counter()
        W, H, fps = self.config.format_preset.width, self.config.format_preset.height, self.config.fps
        total_frames = int(round(self.director.total_duration * fps))
        out_video = self.config.output_video
        os.makedirs(os.path.dirname(os.path.abspath(out_video)), exist_ok=True)

        temp_dir = tempfile.mkdtemp(prefix="design_suite_") if self.config.enable_audio else None
        raw_mp4 = os.path.join(temp_dir, "silent.mp4") if temp_dir else out_video
        writer = cv2.VideoWriter(raw_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter for {raw_mp4}")

        if self.config.verbose:
            mode = "Pure OpenCV" if self.typo.pure_opencv else "OpenCV + TTF Type"
            print(f"[{self.config.channel_name}] Rendering {total_frames} frames ({self.director.total_duration:.1f}s @ {fps}fps, {W}x{H}, {mode})...")

        for f_idx in range(total_frames):
            writer.write(self.director.render_frame(f_idx / float(fps)))
            if self.config.verbose and ((f_idx + 1) % max(1, fps * 5) == 0 or f_idx + 1 == total_frames):
                print(f"  Frame {f_idx + 1}/{total_frames} ({100.0 * (f_idx + 1) / total_frames:5.1f}%) | elapsed {time.perf_counter() - t0:.1f}s")
        writer.release()

        if self.config.enable_audio and temp_dir is not None:
            wav_path = os.path.join(temp_dir, "studio_audio.wav")
            ProceduralAudioSynth().synthesize_to_wav(self.director.total_duration, self.director.audio_cues, wav_path, seed=self.config.seed)
            ffmpeg_bin = shutil.which("ffmpeg")
            if ffmpeg_bin:
                cmd = [ffmpeg_bin, "-y", "-i", raw_mp4, "-i", wav_path, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "veryfast", "-c:a", "aac", "-b:a", "192k", "-shortest", out_video]
                if subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE).returncode != 0:
                    shutil.copy2(raw_mp4, out_video)
                elif self.config.verbose:
                    print(f"  Muxed H.264 + Procedural Studio Audio -> {out_video}")
            else:
                shutil.copy2(raw_mp4, out_video)
                shutil.copy2(wav_path, os.path.splitext(out_video)[0] + "_audio.wav")
            shutil.rmtree(temp_dir, ignore_errors=True)

        thumb_path = self.generate_thumbnail(self.config.output_thumb) if self.config.render_thumbnail else None
        sb_path = self.generate_storyboard(self.config.output_storyboard) if self.config.export_storyboard else None
        if self.config.verbose:
            if thumb_path:
                print(f"  Thumbnail -> {thumb_path}")
            if sb_path:
                print(f"  Storyboard -> {sb_path}")
            print(f"Done in {time.perf_counter() - t0:.2f}s!")
        return out_video, thumb_path, sb_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pro OpenCV Graphic Design & Illustration YouTube Studio Suite")
    p.add_argument("--format", choices=[f.name.lower() for f in FormatPreset], default="youtube_720p")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--output", default="design_styles_masterclass.mp4")
    p.add_argument("--thumb", default="design_styles_thumbnail.png")
    p.add_argument("--storyboard", default="design_styles_storyboard.png")
    p.add_argument("--pure-opencv", action="store_true", help="Force 100%% pure-OpenCV text rendering without Pillow TTF")
    p.add_argument("--no-audio", action="store_true")
    p.add_argument("--no-thumb", action="store_true")
    p.add_argument("--no-storyboard", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    config = StudioConfig(
        format_preset=FormatPreset[args.format.upper()],
        fps=args.fps,
        pure_opencv=args.pure_opencv,
        enable_audio=not args.no_audio,
        render_thumbnail=not args.no_thumb,
        export_storyboard=not args.no_storyboard,
        output_video=args.output,
        output_thumb=args.thumb,
        output_storyboard=args.storyboard,
    )
    DesignSuiteEngine(config).render_video()


if __name__ == "__main__":
    main()

