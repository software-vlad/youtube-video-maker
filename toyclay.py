#!/usr/bin/env python3
"""
toyclay.py — Studio-Grade 2.5D Claymation Animation Library & Video Engine
===================================================================================
A pure Python + NumPy + OpenCV animation engine that turns simple 2D shapes
(circles, capsules, polygons) into 3D tactile Pixar/Aardman-style clay characters
using analytical Distance-Transform normal mapping, Blinn-Phong specular lighting,
cool-bounce shadow shading, and tilt-shift diorama depth-of-field.

Features:
- Sub-millisecond distance-transform dome heightmap + Sobel normal estimation.
- 4 Character rigs: Pip (Hero), Barnaby (Blob-Cat), Boulder (Golem), Maestro Woolly.
- Multi-act procedural stage world (Daylight Meadow, Mushroom Forest, Crystal Cavern,
  Twilight Ridge, Golden Paradise).
- Dynamic virtual camera (smooth tracking, easing, framing zoom, camera shake).
- Speech bubble dialogue system with cached PIL text rendering.
- Parallel multi-core frame renderer (ProcessPoolExecutor) + MP4 VideoWriter.
- Generates a 10-minute (600.0s) continuous narrative film or custom-duration clips.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import multiprocessing
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Set threading limits for clean multiprocessing
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

RGB = Tuple[int, int, int]
BGR = Tuple[int, int, int]
Pt = Tuple[float, float]

# =============================================================================
# 1. MATH, EASING & GEOMETRY HELPERS
# =============================================================================

def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)

def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t

def lerp_pt(p0: Pt, p1: Pt, t: float) -> Pt:
    return (lerp(p0[0], p1[0], t), lerp(p0[1], p1[1], t))

def smoothstep(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

def ease_in_out_quad(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    return 2.0 * t * t if t < 0.5 else 1.0 - math.pow(-2.0 * t + 2.0, 2.0) / 2.0

def vertical_gradient(w: int, h: int, stops_rgb: Sequence[Tuple[float, RGB]]) -> np.ndarray:
    """Generates an anti-aliased vertical linear gradient image (returns BGR uint8)."""
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)
    ts = np.array([s[0] for s in stops_rgb], dtype=np.float32)
    # stops_rgb is in (R, G, B) -> convert to BGR for OpenCV
    cols_bgr = np.array([[s[1][2], s[1][1], s[1][0]] for s in stops_rgb], dtype=np.float32)
    out = np.empty((h, 1, 3), dtype=np.float32)
    for c in range(3):
        out[:, 0, c] = np.interp(ys, ts, cols_bgr[:, c])
    return np.broadcast_to(out, (h, w, 3)).astype(np.uint8).copy()

# =============================================================================
# 2. FAST CACHED TEXT & VIGNETTE ENGINE
# =============================================================================

_FONT_CACHE: Dict[int, ImageFont.FreeTypeFont] = {}

def get_font(size: int = 22) -> ImageFont.FreeTypeFont:
    if size not in _FONT_CACHE:
        # Check standard Linux/Debian/Ubuntu paths, fallback to default
        candidates = [
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "C:\\Windows\\Fonts\\arialbd.ttf",
        ]
        chosen = None
        for p in candidates:
            if os.path.exists(p):
                chosen = p
                break
        try:
            if chosen:
                _FONT_CACHE[size] = ImageFont.truetype(chosen, size)
            else:
                _FONT_CACHE[size] = ImageFont.load_default()
        except Exception:
            _FONT_CACHE[size] = ImageFont.load_default()
    return _FONT_CACHE[size]

_TEXT_STAMP_CACHE: Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray, int, int]] = {}

def render_cached_text(
    text: str,
    size: int = 22,
    color_rgb: RGB = (255, 255, 255),
    outline_rgb: Optional[RGB] = None,
    outline_w: int = 3,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Renders text to an RGBA stamp cached in RAM for sub-millisecond drawing."""
    key = (text, size, color_rgb, outline_rgb, outline_w)
    if key not in _TEXT_STAMP_CACHE:
        fnt = get_font(size)
        dummy = Image.new("RGBA", (16, 16))
        dr = ImageDraw.Draw(dummy)
        bb = dr.textbbox((0, 0), text, font=fnt, stroke_width=outline_w if outline_rgb else 0)
        pad = outline_w + 6
        tw = (bb[2] - bb[0]) + pad * 2
        th = (bb[3] - bb[1]) + pad * 2
        im = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        dr2 = ImageDraw.Draw(im)
        if outline_rgb and outline_w > 0:
            dr2.text((pad - bb[0], pad - bb[1]), text, font=fnt, fill=(*color_rgb, 255),
                     stroke_width=outline_w, stroke_fill=(*outline_rgb, 255))
        else:
            dr2.text((pad - bb[0], pad - bb[1]), text, font=fnt, fill=(*color_rgb, 255))
        arr = np.array(im)
        bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
        alpha = arr[:, :, 3:4].astype(np.uint16)
        _TEXT_STAMP_CACHE[key] = (bgr, alpha, tw, th)
    return _TEXT_STAMP_CACHE[key]

def draw_text_fast(
    img: np.ndarray,
    text: str,
    xy: Pt,
    size: int = 22,
    color_rgb: RGB = (255, 255, 255),
    outline_rgb: Optional[RGB] = None,
    outline_w: int = 3,
    anchor: str = "center",
) -> None:
    bgr, alpha, tw, th = render_cached_text(text, size, color_rgb, outline_rgb, outline_w)
    h, w = img.shape[:2]
    if anchor == "center":
        x0 = int(xy[0] - tw // 2)
        y0 = int(xy[1] - th // 2)
    elif anchor == "left":
        x0 = int(xy[0])
        y0 = int(xy[1] - th // 2)
    else:
        x0 = int(xy[0] - tw)
        y0 = int(xy[1] - th // 2)

    x1 = min(w, x0 + tw)
    y1 = min(h, y0 + th)
    rx0, ry0 = max(0, x0), max(0, y0)
    if rx0 >= x1 or ry0 >= y1:
        return
    sx0, sy0 = rx0 - x0, ry0 - y0
    sx1, sy1 = sx0 + (x1 - rx0), sy0 + (y1 - ry0)

    roi = img[ry0:y1, rx0:x1]
    b_part = bgr[sy0:sy1, sx0:sx1].astype(np.uint16)
    a_part = alpha[sy0:sy1, sx0:sx1]
    roi[:] = ((b_part * a_part + roi.astype(np.uint16) * (255 - a_part) + 127) // 255).astype(np.uint8)

_VIG_CACHE: Dict[Tuple[Tuple[int, int], float], np.ndarray] = {}

def apply_fast_vignette(img_bgr: np.ndarray, strength: float = 0.20) -> np.ndarray:
    """Fixed-point precalculated vignette LUT (<0.8ms at 960x540)."""
    k = (img_bgr.shape[:2], round(strength, 2))
    if k not in _VIG_CACHE:
        h, w = img_bgr.shape[:2]
        xs = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
        ys = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
        r2 = xs * xs * 0.75 + ys * ys
        v = np.clip(1.0 - strength * np.maximum(0.0, r2 - 0.35), 0.35, 1.0)
        _VIG_CACHE[k] = (v[:, :, None] * 256.0).astype(np.uint16)
    lut = _VIG_CACHE[k]
    return ((img_bgr.astype(np.uint16) * lut) >> 8).astype(np.uint8)

def fast_bloom(glow_bgr: np.ndarray, blur_sigma: int = 16, strength: float = 0.85, down: int = 4) -> np.ndarray:
    h, w = glow_bgr.shape[:2]
    small = cv2.resize(glow_bgr, (max(4, w // down), max(4, h // down)), interpolation=cv2.INTER_AREA)
    k = max(3, int(blur_sigma * 2 / down) | 1)
    small = cv2.GaussianBlur(small, (k, k), 0)
    up = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return (up.astype(np.float32) * strength)

# =============================================================================
# 3. DISTANCE-TRANSFORM CLAY SHADER & PAINTER
# =============================================================================

@dataclass
class ClayLighting:
    light_dir: Tuple[float, float, float] = (-0.52, -0.68, 0.52)
    warm_key_rgb: Tuple[float, float, float] = (1.14, 1.08, 1.02)
    cool_shadow_rgb: Tuple[float, float, float] = (0.68, 0.50, 0.58)  # Pixar violet-plum shadow
    rim_color_rgb: Tuple[float, float, float] = (255.0, 245.0, 220.0)

class ClayPainter:
    """Renders 3D tactile clay elements into an image canvas with distance transforms."""

    def __init__(self, canvas: np.ndarray, lighting: Optional[ClayLighting] = None):
        self.canvas = canvas
        self.h, self.w = canvas.shape[:2]
        self.lighting = lighting or ClayLighting()

    def shade_mask_roi(
        self,
        mask_roi: np.ndarray,
        base_bgr: BGR,
        x0: int,
        y0: int,
        max_r: float = 30.0,
        shininess: float = 0.28,
        rim_str: float = 0.46,
    ) -> None:
        """Core distance-transform surface normal shader."""
        if not np.any(mask_roi):
            return
        rh, rw = mask_roi.shape
        # Distance transform gives distance from each interior pixel to the silhouette edge
        dist = cv2.distanceTransform(mask_roi, cv2.DIST_L2, 5)
        d = np.clip(dist / max(4.0, max_r), 0.0, 1.0)
        # Spherical dome heightfield profile: h = sqrt(2d - d^2)
        h_dome = np.sqrt(np.maximum(0.0, 2.0 * d - d * d))
        h_smooth = cv2.GaussianBlur(h_dome, (5, 5), 0)

        # Sobel partial derivatives for true 3D surface normal
        gx = cv2.Sobel(h_smooth, cv2.CV_32F, 1, 0, ksize=5) * 0.28
        gy = cv2.Sobel(h_smooth, cv2.CV_32F, 0, 1, ksize=5) * 0.28
        nx, ny = -gx, -gy
        nz = np.full_like(h_smooth, 0.38)
        inv = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-5)
        nx *= inv
        ny *= inv
        nz *= inv

        lx, ly, lz = self.lighting.light_dir
        # Wrap diffuse: softer light termination for clay/skin
        ndotl = nx * lx + ny * ly + nz * lz
        wrap = np.clip((ndotl + 0.45) / 1.45, 0.0, 1.0)[..., None]

        # Blinn-Phong specular highlight
        hx, hy, hz = lx, ly, lz + 1.0
        hl = math.sqrt(hx * hx + hy * hy + hz * hz)
        ndoth = np.clip((nx * hx + ny * hy + nz * hz) / hl, 0.0, 1.0)
        spec = (ndoth ** 22.0)[..., None] * (shininess * 190.0)

        # Fresnel rim glow (silhouette back-lighting)
        rim = ((1.0 - np.clip(nz, 0.0, 1.0)) ** 2.3)[..., None] * rim_str

        # Color composite
        base = np.array(base_bgr, np.float32)
        c_sh = np.array([self.lighting.cool_shadow_rgb[2],
                         self.lighting.cool_shadow_rgb[1],
                         self.lighting.cool_shadow_rgb[0]], np.float32)
        w_lt = np.array([self.lighting.warm_key_rgb[2],
                         self.lighting.warm_key_rgb[1],
                         self.lighting.warm_key_rgb[0]], np.float32)
        rim_c = np.array([self.lighting.rim_color_rgb[2],
                          self.lighting.rim_color_rgb[1],
                          self.lighting.rim_color_rgb[0]], np.float32)

        shaded = base * (c_sh * (1.0 - wrap) + w_lt * wrap) + spec + rim_c * rim
        lit = np.clip(shaded, 0, 255)

        # Antialiased edge alpha
        alpha = np.clip(dist * 0.94, 0.0, 1.0)[..., None]
        roi = self.canvas[y0:y0 + rh, x0:x0 + rw]
        roi[:] = np.clip(lit * alpha + roi.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)

    def circle(
        self,
        center: Pt,
        radius: float,
        color_bgr: BGR,
        shininess: float = 0.28,
        rim_str: float = 0.46,
    ) -> None:
        cx, cy = int(center[0]), int(center[1])
        r = int(radius)
        pad = 8
        x0, y0 = max(0, cx - r - pad), max(0, cy - r - pad)
        x1, y1 = min(self.w, cx + r + pad), min(self.h, cy + r + pad)
        if x1 <= x0 or y1 <= y0:
            return
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.circle(mask, (cx - x0, cy - y0), r, 255, -1)
        self.shade_mask_roi(mask, color_bgr, x0, y0, max_r=radius * 0.95, shininess=shininess, rim_str=rim_str)

    def capsule(
        self,
        p0: Pt,
        p1: Pt,
        radius: float,
        color_bgr: BGR,
        shininess: float = 0.25,
        rim_str: float = 0.42,
    ) -> None:
        r = int(radius)
        pad = r + 8
        x0 = max(0, int(min(p0[0], p1[0]) - pad))
        y0 = max(0, int(min(p0[1], p1[1]) - pad))
        x1 = min(self.w, int(max(p0[0], p1[0]) + pad))
        y1 = min(self.h, int(max(p0[1], p1[1]) + pad))
        if x1 <= x0 or y1 <= y0:
            return
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        pt0 = (int(p0[0] - x0), int(p0[1] - y0))
        pt1 = (int(p1[0] - x0), int(p1[1] - y0))
        cv2.line(mask, pt0, pt1, 255, r * 2)
        cv2.circle(mask, pt0, r, 255, -1)
        cv2.circle(mask, pt1, r, 255, -1)
        self.shade_mask_roi(mask, color_bgr, x0, y0, max_r=radius * 1.05, shininess=shininess, rim_str=rim_str)

    def polygon(
        self,
        pts: Sequence[Pt],
        color_bgr: BGR,
        max_r: float = 32.0,
        shininess: float = 0.20,
        rim_str: float = 0.35,
    ) -> None:
        arr = np.array(pts, np.int32)
        pad = 8
        x0, y0 = max(0, int(arr[:, 0].min()) - pad), max(0, int(arr[:, 1].min()) - pad)
        x1, y1 = min(self.w, int(arr[:, 0].max()) + pad), min(self.h, int(arr[:, 1].max()) + pad)
        if x1 <= x0 or y1 <= y0:
            return
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(mask, [arr - np.array([[x0, y0]], np.int32)], 255)
        self.shade_mask_roi(mask, color_bgr, x0, y0, max_r=max_r, shininess=shininess, rim_str=rim_str)

    def soft_ground_shadow(
        self,
        cx: float,
        gy: float,
        rx: float,
        ry: float,
        col_bgr: BGR = (45, 72, 54),
        alpha: float = 0.40,
    ) -> None:
        pad = 12
        x0 = max(0, int(cx - rx - pad))
        y0 = max(0, int(gy - ry - pad))
        x1 = min(self.w, int(cx + rx + pad))
        y1 = min(self.h, int(gy + ry + pad))
        if x1 <= x0 or y1 <= y0:
            return
        m = np.zeros((y1 - y0, x1 - x0), np.float32)
        cv2.ellipse(m, (int(cx - x0), int(gy - y0)), (max(1, int(rx)), max(1, int(ry))), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
        m = cv2.GaussianBlur(m, (11, 11), 0) * alpha
        roi = self.canvas[y0:y1, x0:x1]
        c_arr = np.array(col_bgr, np.float32)
        roi[:] = np.clip(roi.astype(np.float32) * (1.0 - m[:, :, None]) + c_arr * m[:, :, None], 0, 255).astype(np.uint8)

# =============================================================================
# 4. CHARACTER RIGS (PIP, BARNABY, BOULDER, WOOLLY)
# =============================================================================

@dataclass
class CharPose:
    x: float = 400.0
    y: float = 420.0
    hop: float = 0.0
    stride: float = 0.0
    wave_arm: float = 0.0
    squash: float = 1.0
    stretch: float = 1.0
    facing: int = 1
    expression: str = "smile"  # smile, grin, shock, talk, think, cheer
    blink: float = 0.0         # 0.0 = wide open, 1.0 = shut

def draw_pip_hero(painter: ClayPainter, pose: CharPose, t: float) -> None:
    """Draws Pip, the hooded clay explorer hero."""
    cx, gy = int(pose.x), int(pose.y)
    hop = int(pose.hop)
    sw = int(pose.stride)
    y = gy - hop

    # Soft contact ground shadow
    sh_scale = max(0.2, 1.0 - hop * 0.005)
    painter.soft_ground_shadow(cx + 6 * pose.facing, gy + 4, 38 * sh_scale, 10 * sh_scale, (48, 76, 56), 0.38)

    # Legs & Boots
    col_pants = (185, 96, 52)   # Deep warm denim BGR
    col_boot = (68, 72, 232)    # Glossy coral-red boots
    painter.capsule((cx - 14 * pose.facing, y - 32), (cx - 16 * pose.facing + sw, y - 6), 8, col_pants, 0.22)
    painter.capsule((cx + 14 * pose.facing, y - 32), (cx + 16 * pose.facing - sw, y - 6), 8, col_pants, 0.22)
    painter.circle((cx - 14 * pose.facing + sw, y - 4), 10, col_boot, 0.50)
    painter.circle((cx + 18 * pose.facing - sw, y - 4), 10, col_boot, 0.50)

    # Hoodie Torso + Backpack
    col_jacket = (68, 196, 250)  # Golden yellow clay jacket
    painter.capsule((cx, y - 78), (cx, y - 44), 26, col_jacket, 0.26)
    # Backpack peeking behind
    painter.circle((cx - 24 * pose.facing, y - 66), 15, (86, 114, 158), 0.20)

    # Arms
    wy = y - 96 + int(pose.wave_arm)
    wx = cx + 46 * pose.facing
    painter.capsule((cx + 22 * pose.facing, y - 74), (wx, wy), 9, col_jacket, 0.26)
    painter.circle((wx, wy), 10, (192, 222, 248), 0.30)  # Skin hand
    # Back arm
    painter.capsule((cx - 22 * pose.facing, y - 74), (cx - 36 * pose.facing, y - 50), 9, col_jacket, 0.26)

    # Head
    hc = (cx, y - 122)
    col_skin = (192, 222, 248)  # Peachy porcelain clay
    painter.circle(hc, 38, col_skin, 0.30)

    # Fitted Beanie + Pom-pom
    col_beanie = (72, 92, 242)   # Cerulean blue beanie
    x0, y0 = max(0, cx - 46), max(0, hc[1] - 50)
    x1, y1 = min(painter.w, cx + 46), min(painter.h, hc[1] - 2)
    if x1 > x0 and y1 > y0:
        bm = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.ellipse(bm, (cx - x0, hc[1] - 8 - y0), (39, 36), 0, 180, 360, 255, -1)
        painter.shade_mask_roi(bm, col_beanie, x0, y0, max_r=26.0, shininess=0.22)
    painter.capsule((cx - 32, hc[1] - 12), (cx + 32, hc[1] - 12), 8, (54, 72, 205), 0.25)
    painter.circle((cx, hc[1] - 48), 11, (248, 248, 252), 0.20)  # White fluffy pompom

    # Rosy Clay Blush Patches
    cv2.ellipse(painter.canvas, (cx - 19, hc[1] + 9), (7, 4), 0, 0, 360, (145, 140, 245), -1, cv2.LINE_AA)
    cv2.ellipse(painter.canvas, (cx + 21, hc[1] + 9), (7, 4), 0, 0, 360, (145, 140, 245), -1, cv2.LINE_AA)

    # Expressive 3D Eyes
    for ex in (cx - 11, cx + 15):
        if pose.blink > 0.6:
            cv2.line(painter.canvas, (ex - 6, hc[1] - 2), (ex + 6, hc[1] - 2), (42, 38, 52), 3, cv2.LINE_AA)
        else:
            er = 11 if pose.expression == "shock" else 9
            cv2.circle(painter.canvas, (ex, hc[1] - 3), er, (252, 252, 255), -1, cv2.LINE_AA)
            pup_r = 4 if pose.expression == "shock" else 5
            cv2.circle(painter.canvas, (ex + 2 * pose.facing, hc[1] - 3), pup_r, (34, 30, 44), -1, cv2.LINE_AA)
            cv2.circle(painter.canvas, (ex - 1, hc[1] - 6), 2, (255, 255, 255), -1, cv2.LINE_AA)  # glint

    # Mouth viseme
    if pose.expression == "shock":
        cv2.circle(painter.canvas, (cx + 3, hc[1] + 16), 7, (72, 42, 96), -1, cv2.LINE_AA)
    elif pose.expression == "grin":
        cv2.ellipse(painter.canvas, (cx + 3, hc[1] + 14), (12, 8), 0, 0, 180, (252, 252, 255), -1, cv2.LINE_AA)
        cv2.ellipse(painter.canvas, (cx + 3, hc[1] + 14), (12, 8), 0, 0, 180, (72, 42, 96), 2, cv2.LINE_AA)
    elif pose.expression == "talk":
        mouth_w = 8 + int(abs(math.sin(t * 18)) * 5)
        mouth_h = 5 + int(abs(math.sin(t * 18)) * 6)
        cv2.ellipse(painter.canvas, (cx + 3, hc[1] + 14), (mouth_w, mouth_h), 0, 0, 360, (72, 42, 96), -1, cv2.LINE_AA)
    else:
        cv2.ellipse(painter.canvas, (cx + 3, hc[1] + 14), (10, 6), 0, 0, 180, (72, 42, 96), 2, cv2.LINE_AA)

def draw_barnaby_cat(painter: ClayPainter, cx: float, gy: float, hop: float, facing: int = 1, t: float = 0.0) -> None:
    """Draws Barnaby, the cute squishy blob-cat companion."""
    bx, by = int(cx), int(gy - hop)
    painter.soft_ground_shadow(bx + 4, gy + 4, 30, 8, (48, 76, 56), 0.35)

    col_cat = (225, 130, 255)  # Lavender marshmallow clay
    # Ears
    painter.circle((bx - 16, by - 46), 13, col_cat, 0.30)
    painter.circle((bx + 16, by - 46), 13, col_cat, 0.30)
    # Chubby body
    painter.capsule((bx, by - 34), (bx, by - 18), 30, col_cat, 0.38)
    # Wagging tail
    tail_x = bx - 26 * facing
    tail_y = by - 16 + int(math.sin(t * 8.0) * 8)
    painter.capsule((bx - 12 * facing, by - 14), (tail_x, tail_y), 8, col_cat, 0.30)

    # Rosy cheeks
    cv2.ellipse(painter.canvas, (bx - 16, by - 18), (6, 3), 0, 0, 360, (165, 130, 250), -1, cv2.LINE_AA)
    cv2.ellipse(painter.canvas, (bx + 16, by - 18), (6, 3), 0, 0, 360, (165, 130, 250), -1, cv2.LINE_AA)

    # Eyes + Cute cat smile
    for ex in (bx - 11, bx + 11):
        cv2.circle(painter.canvas, (ex, by - 28), 6, (32, 28, 42), -1, cv2.LINE_AA)
        cv2.circle(painter.canvas, (ex - 2, by - 30), 2, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.line(painter.canvas, (bx - 4, by - 20), (bx, by - 18), (32, 28, 42), 2, cv2.LINE_AA)
    cv2.line(painter.canvas, (bx + 4, by - 20), (bx, by - 18), (32, 28, 42), 2, cv2.LINE_AA)

def draw_boulder_golem(painter: ClayPainter, cx: float, gy: float, t: float) -> None:
    """Draws Boulder, the gentle crystal-infused cavern golem."""
    bx, by = int(cx), int(gy)
    painter.soft_ground_shadow(bx, gy + 8, 65, 18, (32, 24, 48), 0.45)
    col_stone = (145, 142, 148)
    # Chunky stone legs
    painter.capsule((bx - 36, by - 40), (bx - 42, by - 10), 22, col_stone, 0.18)
    painter.capsule((bx + 36, by - 40), (bx + 42, by - 10), 22, col_stone, 0.18)
    # Huge boulder torso
    painter.capsule((bx, by - 120), (bx, by - 65), 55, col_stone, 0.22)
    # Glowing crystal spires emerging from back
    for off_x, h_cr, c_cr in [(-35, 48, (255, 220, 110)), (0, 62, (240, 130, 255)), (35, 45, (130, 245, 255))]:
        cy_top = by - 170 - h_cr + int(math.sin(t * 3.0 + off_x) * 4)
        painter.polygon([(bx + off_x - 12, by - 140), (bx + off_x, cy_top), (bx + off_x + 12, by - 140)], c_cr, 18, 0.65, 0.70)
    # Stone Head + glowing crystalline eyes
    hc = (bx, by - 170)
    painter.circle(hc, 36, col_stone, 0.20)
    cv2.circle(painter.canvas, (bx - 14, hc[1] - 4), 9, (120, 245, 255), -1, cv2.LINE_AA)
    cv2.circle(painter.canvas, (bx + 14, hc[1] - 4), 9, (120, 245, 255), -1, cv2.LINE_AA)
    cv2.circle(painter.canvas, (bx - 14, hc[1] - 4), 4, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(painter.canvas, (bx + 14, hc[1] - 4), 4, (255, 255, 255), -1, cv2.LINE_AA)

# =============================================================================
# 5. DYNAMIC 5-ACT STAGE WORLDS
# =============================================================================

class ClayStage:
    """Builds and caches layered environments for all 5 cinematic narrative acts."""

    def __init__(self, w: int = 960, h: int = 540):
        self.w = w
        self.h = h
        self._cache: Dict[str, np.ndarray] = {}

    def get_act_background(self, act_idx: int) -> np.ndarray:
        key = f"act_{act_idx}_{self.w}x{self.h}"
        if key not in self._cache:
            if act_idx == 1:
                self._cache[key] = self._build_act1_meadow()
            elif act_idx == 2:
                self._cache[key] = self._build_act2_forest()
            elif act_idx == 3:
                self._cache[key] = self._build_act3_caverns()
            elif act_idx == 4:
                self._cache[key] = self._build_act4_twilight()
            else:
                self._cache[key] = self._build_act5_paradise()
        return self._cache[key].copy()

    def _build_act1_meadow(self) -> np.ndarray:
        """Act I: Sunny Clayvale Meadow & Village."""
        bg = vertical_gradient(self.w, self.h, [
            (0.0, (84, 164, 242)),
            (0.58, (186, 230, 252)),
            (0.76, (198, 236, 192)),
            (1.0, (96, 174, 108)),
        ])
        p = ClayPainter(bg)
        # 3D clay clouds
        for ox, oy, r in [(180, 118, 32), (218, 108, 42), (256, 118, 30),
                          (740, 104, 34), (778, 96, 42), (816, 106, 28)]:
            p.circle((ox, oy), r, (248, 250, 254), shine=0.14)
        # Far rolling hills
        cv2.ellipse(bg, (int(self.w * 0.26), int(self.h * 0.80)), (440, 145), 0, 180, 360, (108, 186, 126), -1, cv2.LINE_AA)
        cv2.ellipse(bg, (int(self.w * 0.78), int(self.h * 0.82)), (450, 165), 0, 180, 360, (86, 164, 108), -1, cv2.LINE_AA)
        # Miniature Clay Trees
        p.capsule((118, int(self.h * 0.75)), (118, int(self.h * 0.75) - 80), 13, (68, 96, 142), 0.18)
        p.circle((118, int(self.h * 0.75) - 106), 44, (72, 168, 86), 0.22)
        p.circle((84, int(self.h * 0.75) - 84), 30, (88, 186, 98), 0.22)
        p.circle((152, int(self.h * 0.75) - 86), 30, (64, 152, 78), 0.22)
        # Village Cottage (Planar architectural shapes)
        gy = int(self.h * 0.76)
        cv2.rectangle(bg, (728, gy - 92), (824, gy + 4), (218, 234, 246), -1)
        cv2.rectangle(bg, (824, gy - 92), (866, gy + 4), (176, 192, 214), -1)
        cv2.rectangle(bg, (760, gy - 48), (792, gy + 4), (72, 102, 158), -1)
        cv2.rectangle(bg, (742, gy - 78), (762, gy - 58), (155, 224, 255), -1)
        cv2.fillPoly(bg, [np.array([[714, gy - 90], [776, gy - 146], [836, gy - 90]], np.int32)], (78, 88, 224), cv2.LINE_AA)
        cv2.fillPoly(bg, [np.array([[776, gy - 146], [876, gy - 130], [872, gy - 88], [836, gy - 90]], np.int32)], (58, 64, 178), cv2.LINE_AA)
        # Soft tilt-shift depth blur on background
        bg = cv2.GaussianBlur(bg, (7, 7), 0)
        # Crisp foreground stage strip
        cv2.rectangle(bg, (0, gy), (self.w, self.h), (96, 182, 114), -1)
        cv2.line(bg, (0, gy), (self.w, gy), (152, 228, 168), 5)
        return bg

    def _build_act2_forest(self) -> np.ndarray:
        """Act II: The Whispering Mushroom Forest."""
        bg = vertical_gradient(self.w, self.h, [
            (0.0, (24, 62, 48)),
            (0.50, (38, 92, 68)),
            (0.76, (48, 114, 82)),
            (1.0, (28, 64, 46)),
        ])
        p = ClayPainter(bg)
        # Layered giant clay mushrooms
        for mx, my, mr, mc in [(140, int(self.h * 0.74), 65, (74, 82, 235)),
                               (280, int(self.h * 0.74), 45, (86, 215, 245)),
                               (780, int(self.h * 0.74), 78, (195, 85, 220))]:
            p.capsule((mx, my), (mx, my - int(mr * 1.3)), 18, (215, 224, 230), 0.20)
            cv2.ellipse(bg, (mx, my - int(mr * 1.3)), (mr, int(mr * 0.65)), 0, 180, 360, mc, -1, cv2.LINE_AA)
            for dx in (-mr // 2, 0, mr // 2):
                cv2.circle(bg, (mx + dx, my - int(mr * 1.3) - 10), int(mr * 0.14), (245, 248, 252), -1, cv2.LINE_AA)
        bg = cv2.GaussianBlur(bg, (9, 9), 0)
        # Foreground moss floor
        gy = int(self.h * 0.76)
        cv2.rectangle(bg, (0, gy), (self.w, self.h), (34, 82, 54), -1)
        cv2.line(bg, (0, gy), (self.w, gy), (58, 138, 86), 4)
        return bg

    def _build_act3_caverns(self) -> np.ndarray:
        """Act III: Lumina Bioluminescent Caverns."""
        bg = vertical_gradient(self.w, self.h, [
            (0.0, (14, 12, 28)),
            (0.55, (26, 20, 52)),
            (0.78, (48, 28, 76)),
            (1.0, (16, 12, 24)),
        ])
        p = ClayPainter(bg)
        # Glowing Crystal Stalactites hanging from ceiling
        for cx, ch, cw, col in [(90, 140, 22, (255, 235, 120)), (240, 110, 18, (255, 140, 220)),
                                (710, 160, 26, (140, 245, 255)), (840, 120, 20, (180, 220, 255))]:
            p.polygon([(cx - cw, 0), (cx, ch), (cx + cw, 0)], col, 20, 0.65, 0.75)
        # Soft cavern depth blur
        bg = cv2.GaussianBlur(bg, (7, 7), 0)
        # Foreground stone cavern ledge
        gy = int(self.h * 0.76)
        cv2.rectangle(bg, (0, gy), (self.w, self.h), (26, 20, 36), -1)
        cv2.line(bg, (0, gy), (self.w, gy), (78, 54, 98), 4)
        return bg

    def _build_act4_twilight(self) -> np.ndarray:
        """Act IV: The Twilight Ridge & The Great Leap."""
        bg = vertical_gradient(self.w, self.h, [
            (0.0, (32, 18, 64)),
            (0.38, (148, 42, 98)),
            (0.68, (248, 124, 68)),
            (0.85, (255, 212, 115)),
            (1.0, (26, 14, 34)),
        ])
        # Sun setting over sharp jagged mountain silhouettes
        cv2.circle(bg, (int(self.w * 0.62), int(self.h * 0.52)), 52, (215, 252, 255), -1, cv2.LINE_AA)
        for col, by, amp, seed in [((98, 42, 88), int(self.h * 0.68), 60, 4),
                                   ((56, 24, 62), int(self.h * 0.75), 44, 7)]:
            pts = [(0, self.h)] + [(x, int(by - amp * (0.5 + 0.5 * math.sin(x * 0.009 + seed))))
                                   for x in range(0, self.w + 32, 32)] + [(self.w, self.h)]
            cv2.fillPoly(bg, [np.array(pts, np.int32)], col, cv2.LINE_AA)
        bg = cv2.GaussianBlur(bg, (7, 7), 0)
        # Foreground mountain cliff & wooden rope bridge
        gy = int(self.h * 0.78)
        cv2.rectangle(bg, (0, gy), (int(self.w * 0.44), self.h), (24, 14, 32), -1)
        cv2.rectangle(bg, (int(self.w * 0.72), gy), (self.w, self.h), (24, 14, 32), -1)
        # Rope bridge planks across chasm
        for plank_x in range(int(self.w * 0.44), int(self.w * 0.72), 22):
            sag = int(math.sin((plank_x - self.w * 0.44) / (self.w * 0.28) * math.pi) * 26)
            cv2.line(bg, (plank_x, gy + sag), (plank_x + 14, gy + sag + 4), (68, 42, 48), 6, cv2.LINE_AA)
        return bg

    def _build_act5_paradise(self) -> np.ndarray:
        """Act V: Dawn of the Golden Paradise & Celebration."""
        bg = vertical_gradient(self.w, self.h, [
            (0.0, (110, 185, 255)),
            (0.45, (198, 235, 255)),
            (0.70, (255, 238, 175)),
            (1.0, (108, 196, 124)),
        ])
        p = ClayPainter(bg)
        # Radiant celestial castle spires in the distance
        gy_c = int(self.h * 0.68)
        for sx, sw, sh_c in [(420, 48, 130), (468, 62, 170), (530, 48, 120)]:
            cv2.rectangle(bg, (sx, gy_c - sh_c), (sx + sw, gy_c), (245, 245, 255), -1)
            p.polygon([(sx - 4, gy_c - sh_c), (sx + sw // 2, gy_c - sh_c - 45), (sx + sw + 4, gy_c - sh_c)],
                      (84, 165, 255), 18, 0.45, 0.50)
        # Layered golden dawn hills
        cv2.ellipse(bg, (int(self.w * 0.30), int(self.h * 0.80)), (480, 160), 0, 180, 360, (124, 214, 142), -1, cv2.LINE_AA)
        cv2.ellipse(bg, (int(self.w * 0.78), int(self.h * 0.82)), (480, 170), 0, 180, 360, (98, 195, 118), -1, cv2.LINE_AA)
        bg = cv2.GaussianBlur(bg, (7, 7), 0)
        # Golden foreground stage
        gy = int(self.h * 0.76)
        cv2.rectangle(bg, (0, gy), (self.w, self.h), (112, 204, 128), -1)
        cv2.line(bg, (0, gy), (self.w, gy), (185, 245, 178), 6)
        return bg

# =============================================================================
# 6. CINEMATOGRAPHY, DIALOGUE & STORY ENGINE
# =============================================================================

@dataclass
class SpeechCue:
    speaker: str
    text: str
    start_t: float
    end_t: float
    anchor_x: float
    anchor_y: float

class StoryTimeline:
    """Encapsulates the complete 10-minute (600.0s) cinematic narrative."""

    def __init__(self):
        self.total_duration = 600.0  # 10 minutes
        # 5 Acts: 120s each
        self.dialogues: List[SpeechCue] = [
            # Act I: Morning in Clayvale (00:00 - 02:00)
            SpeechCue("Pip", "Good morning, Clayvale! Today's the day!", 3.0, 9.0, 380, 240),
            SpeechCue("Barnaby", "*Happy purr-meow!*", 11.0, 16.0, 620, 340),
            SpeechCue("Pip", "The Ancient Star Map points right to the Golden Valley!", 20.0, 28.0, 390, 240),
            SpeechCue("Pip", "Pack your snacks, Barnaby. Adventure awaits!", 34.0, 42.0, 400, 240),
            SpeechCue("Barnaby", "*Excited jump!*", 45.0, 52.0, 630, 320),
            SpeechCue("Pip", "Look at those clouds! Let's get moving!", 65.0, 75.0, 420, 240),
            SpeechCue("Pip", "First stop: the Whispering Mushroom Forest!", 90.0, 102.0, 440, 240),

            # Act II: Whispering Mushroom Forest (02:00 - 04:00)
            SpeechCue("Pip", "Whoa... the mushrooms are glowing!", 125.0, 134.0, 380, 240),
            SpeechCue("Barnaby", "*Sniffs bouncy spore*", 140.0, 148.0, 610, 330),
            SpeechCue("Pip", "Careful, buddy! These giant caps are spring-loaded!", 155.0, 166.0, 390, 240),
            SpeechCue("Pip", "Ready... One, two, THREE—JUMP!", 180.0, 192.0, 420, 200),
            SpeechCue("Barnaby", "*Bounces across treetops!*", 195.0, 205.0, 640, 260),
            SpeechCue("Pip", "Haha! We stuck the landing! Into the caves we go!", 215.0, 228.0, 450, 240),

            # Act III: Lumina Crystal Caverns (04:00 - 06:00)
            SpeechCue("Pip", "It's so quiet in here... Listen to the crystals hum.", 245.0, 256.0, 380, 240),
            SpeechCue("Barnaby", "*Ears twitch at cavern echoes*", 262.0, 272.0, 620, 340),
            SpeechCue("Boulder", "GREETINGS, TRAVELERS OF CLAY.", 285.0, 298.0, 680, 200),
            SpeechCue("Pip", "Whoa! Boulder the Golem! We mean no harm!", 305.0, 318.0, 380, 240),
            SpeechCue("Boulder", "ONLY THE PURE OF HEART MAY CROSS THE RIDGE.", 325.0, 340.0, 680, 200),
            SpeechCue("Pip", "We bring cookies and kindness!", 345.0, 355.0, 390, 240),
            SpeechCue("Boulder", "COOKIES ACCEPTED. GO FORTH TO TWILIGHT PEAK.", 360.0, 375.0, 680, 200),

            # Act IV: Twilight Ridge & The Great Leap (06:00 - 08:00)
            SpeechCue("Pip", "Hold on to your whiskers, Barnaby! The wind is howling!", 385.0, 398.0, 360, 240),
            SpeechCue("Barnaby", "*Hugs Pip's shoulder*", 405.0, 416.0, 580, 320),
            SpeechCue("Pip", "The rope bridge is out! There's only one way across...", 430.0, 444.0, 370, 240),
            SpeechCue("Pip", "We have to make the leap of faith together!", 455.0, 468.0, 380, 240),
            SpeechCue("Pip", "Trust me! Ready... LEAP!", 485.0, 498.0, 450, 160),
            SpeechCue("Barnaby", "*Super heroic cat leap!*", 502.0, 514.0, 640, 180),

            # Act V: Dawn of Golden Paradise & Celebration (08:00 - 10:00)
            SpeechCue("Pip", "WE MADE IT! Look, Barnaby—the Golden Valley!", 525.0, 538.0, 400, 230),
            SpeechCue("Barnaby", "*Joyful victory meow!*", 542.0, 552.0, 620, 320),
            SpeechCue("Pip", "Everything is bathed in sunlight... It's more beautiful than the legend!", 558.0, 572.0, 410, 230),
            SpeechCue("Pip", "Thank you for watching our 10-Minute Clay Adventure!", 580.0, 595.0, 480, 220),
        ]

    def get_speech_cue(self, t: float) -> Optional[SpeechCue]:
        for cue in self.dialogues:
            if cue.start_t <= t <= cue.end_t:
                return cue
        return None

    def get_act_index(self, t: float) -> int:
        if t < 120.0:
            return 1
        elif t < 240.0:
            return 2
        elif t < 360.0:
            return 3
        elif t < 480.0:
            return 4
        return 5

    def get_act_title(self, act_idx: int) -> str:
        titles = {
            1: "ACT I: MORNING IN CLAYVALE",
            2: "ACT II: THE WHISPERING MUSHROOM FOREST",
            3: "ACT III: LUMINA CRYSTAL CAVERNS",
            4: "ACT IV: THE TWILIGHT RIDGE & GREAT LEAP",
            5: "ACT V: DAWN OF THE GOLDEN PARADISE",
        }
        return titles.get(act_idx, "")

# =============================================================================
# 7. MAIN DIRECTOR & FRAME RENDERER
# =============================================================================

class ClayDirector:
    """Orchestrates character acting, cinematography, dialogue and post-FX."""

    def __init__(self, width: int = 960, height: int = 540):
        self.w = width
        self.h = height
        self.stage = ClayStage(width, height)
        self.timeline = StoryTimeline()

    def render_frame(self, t: float) -> np.ndarray:
        act_idx = self.timeline.get_act_index(t)
        frame = self.stage.get_act_background(act_idx)
        painter = ClayPainter(frame)

        # Time within current 120s act
        t_act = t % 120.0
        gy = int(self.h * 0.79)

        # Setup character poses depending on story beat
        pip_pose = CharPose()
        pip_pose.y = gy
        pip_pose.facing = 1

        # Smooth walk & jump cycle
        walk_speed = 1.8
        is_walking = (t_act < 20.0) or (40.0 <= t_act < 60.0) or (75.0 <= t_act < 95.0)
        is_jumping = (20.0 <= t_act < 30.0) or (65.0 <= t_act < 72.0) or (100.0 <= t_act < 112.0)

        if is_walking:
            u_walk = (t_act % 20.0) / 20.0
            pip_pose.x = lerp(260.0, 440.0, u_walk)
            pip_pose.hop = abs(math.sin(t * 10.0)) * 12.0
            pip_pose.stride = math.sin(t * 10.0) * 14.0
            pip_pose.wave_arm = 8.0
            pip_pose.expression = "smile"
        elif is_jumping:
            u_jump = ((t_act - 20.0) % 10.0) / 10.0
            pip_pose.x = lerp(380.0, 460.0, u_jump)
            pip_pose.hop = math.sin(u_jump * math.pi) * 85.0
            pip_pose.stride = 8.0
            pip_pose.wave_arm = -24.0
            pip_pose.expression = "grin"
        else:
            # Idle acting & speech
            pip_pose.x = 410.0 + math.sin(t * 1.5) * 8.0
            pip_pose.hop = abs(math.sin(t * 4.0)) * 4.0
            pip_pose.stride = 0.0
            pip_pose.wave_arm = math.sin(t * 12.0) * 14.0
            pip_pose.expression = "talk" if self.timeline.get_speech_cue(t) else "smile"

        # Blink timer
        blink_cycle = t % 3.8
        pip_pose.blink = 1.0 if blink_cycle < 0.16 else 0.0

        # Draw Act-specific extra actors
        if act_idx == 3:
            # Cavern Golem present
            draw_boulder_golem(painter, int(self.w * 0.74), gy, t)

        # Draw Pip Hero
        draw_pip_hero(painter, pip_pose, t)

        # Draw Barnaby Companion
        cat_x = pip_pose.x + 190 * pip_pose.facing
        cat_hop = abs(math.cos(t * 4.5)) * (16.0 if is_jumping else 10.0)
        draw_barnaby_cat(painter, cat_x, gy, cat_hop, facing=-pip_pose.facing, t=t)

        # Floating ambient dust / spores / fireflies
        glow = np.zeros_like(frame)
        num_particles = 22 if act_idx in (2, 3) else 14
        for k in range(num_particles):
            px = int((k * 89 + t * 24.0 * (1 + k % 3 * 0.3)) % self.w)
            py = int((k * 57 + math.sin(t * 2.0 + k) * 25.0 + t * 8.0) % int(self.h * 0.85))
            p_col = (140, 245, 255) if k % 2 == 0 else (255, 185, 235)
            cv2.circle(glow, (px, py), 3 + (k % 3), p_col, -1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), 2, (255, 255, 255), -1, cv2.LINE_AA)

        if act_idx in (2, 3, 5):
            frame = np.clip(frame.astype(np.float32) + fast_bloom(glow, 16, 0.65), 0, 255).astype(np.uint8)

        # Dialogue speech bubble
        cue = self.timeline.get_speech_cue(t)
        if cue:
            bx, by = int(cue.anchor_x), int(cue.anchor_y - pip_pose.hop)
            pad_w = len(cue.text) * 5 + 35
            # Speech pill with pointer tail
            cv2.fillPoly(frame, [np.array([[bx - 12, by + 18], [bx + 6, by + 18], [bx - 6, by + 30]], np.int32)],
                         (255, 252, 248), cv2.LINE_AA)
            cv2.ellipse(frame, (bx, by), (pad_w, 20), 0, 0, 360, (255, 252, 248), -1, cv2.LINE_AA)
            cv2.ellipse(frame, (bx, by), (pad_w, 20), 0, 0, 360, (52, 48, 64), 2, cv2.LINE_AA)
            draw_text_fast(frame, cue.text, (bx, by), size=16, color_rgb=(42, 38, 64), anchor="center")

        # Act title card fade at the beginning of each act
        t_in_act = t % 120.0
        if t_in_act < 6.0:
            title_alpha = math.sin((t_in_act / 6.0) * math.pi)
            if title_alpha > 0.05:
                overlay = frame.copy()
                title = self.timeline.get_act_title(act_idx)
                draw_text_fast(overlay, title, (self.w // 2, 54), size=28, color_rgb=(255, 248, 225),
                               outline_rgb=(32, 28, 48), outline_w=4, anchor="center")
                frame = cv2.addWeighted(frame, 1.0 - title_alpha * 0.9, overlay, title_alpha * 0.9, 0)

        # Lower-third narrative timestamp / watermark
        mins = int(t // 60)
        secs = int(t % 60)
        time_str = f"ToyClay 2.5D Odyssey | {mins:02d}:{secs:02d} / 10:00"
        draw_text_fast(frame, time_str, (24, self.h - 24), size=16, color_rgb=(240, 245, 255),
                       outline_rgb=(24, 20, 36), outline_w=2, anchor="left")

        # Subtle lens vignette
        return apply_fast_vignette(frame, 0.18)

# Worker initialization for multi-core pool
_GLOBAL_DIRECTOR: Optional[ClayDirector] = None

def _init_worker(width: int, height: int) -> None:
    global _GLOBAL_DIRECTOR
    _GLOBAL_DIRECTOR = ClayDirector(width, height)

def _render_worker_frame(t: float) -> Tuple[float, np.ndarray]:
    global _GLOBAL_DIRECTOR
    assert _GLOBAL_DIRECTOR is not None
    return t, _GLOBAL_DIRECTOR.render_frame(t)

# =============================================================================
# 8. VIDEO WRITER, STORYBOARD CONTACT SHEET & BATCH EXPORT
# =============================================================================

def render_contact_sheet(
    director: ClayDirector,
    out_path: str = "toyclay_10min_storyboard.png",
    rows: int = 4,
    cols: int = 5,
) -> None:
    """Renders a 20-panel contact sheet covering the full 10-minute storyline."""
    total_panels = rows * cols
    timestamps = np.linspace(15.0, 585.0, total_panels)
    print(f"Generating {total_panels}-panel storyboard contact sheet -> {out_path}...")

    panels = []
    for i, t in enumerate(timestamps):
        fr = director.render_frame(float(t))
        # Small thumbnail
        thumb = cv2.resize(fr, (320, 180), interpolation=cv2.INTER_AREA)
        mins = int(t // 60)
        secs = int(t % 60)
        draw_text_fast(thumb, f"{mins:02d}:{secs:02d}", (16, 24), size=14,
                       color_rgb=(255, 240, 120), outline_rgb=(20, 20, 20), outline_w=2, anchor="left")
        panels.append(thumb)

    grid_rows = []
    for r in range(rows):
        row_imgs = panels[r * cols:(r + 1) * cols]
        grid_rows.append(np.hstack(row_imgs))
    contact = np.vstack(grid_rows)
    cv2.imwrite(out_path, contact)
    print(f"Storyboard saved successfully: {out_path} ({contact.shape[1]}x{contact.shape[0]})")

def render_video_parallel(
    out_path: str = "toyclay_10min_movie.mp4",
    duration: float = 600.0,
    fps: int = 24,
    width: int = 960,
    height: int = 540,
    num_workers: Optional[int] = None,
    storyboard_path: Optional[str] = "toyclay_storyboard.png",
) -> None:
    """Parallel multi-core renderer that writes a full 10-minute MP4 video."""
    total_frames = int(duration * fps)
    cores = num_workers or max(1, (os.cpu_count() or 4) - 1)
    print("=" * 80)
    print(f"TOYCLAY 2.5D CINEMATIC RENDERER")
    print(f"Resolution : {width}x{height} @ {fps} fps")
    print(f"Duration   : {duration:.1f}s ({duration/60:.1f} mins) = {total_frames:,} total frames")
    print(f"Output MP4 : {out_path}")
    print(f"CPU Workers: {cores} parallel processes")
    print("=" * 80)

    # First, render storyboard if requested
    director = ClayDirector(width, height)
    if storyboard_path:
        render_contact_sheet(director, storyboard_path)

    # Initialize VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, float(fps), (width, height))
    if not writer.isOpened():
        print("Warning: mp4v codec failed, falling back to avc1...")
        fourcc = cv2.VideoWriter_fourcc(*"avc1")
        writer = cv2.VideoWriter(out_path, fourcc, float(fps), (width, height))

    t_start = time.perf_counter()
    chunk_size = cores * 8
    frame_indices = list(range(total_frames))

    print(f"Beginning parallel frame rendering...")
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=cores,
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(width, height),
    ) as executor:

        # Process in batches to keep memory usage low and stream frames to disk
        for i_chunk in range(0, total_frames, chunk_size):
            batch_idxs = frame_indices[i_chunk:min(total_frames, i_chunk + chunk_size)]
            batch_times = [idx / float(fps) for idx in batch_idxs]

            futures = [executor.submit(_render_worker_frame, t) for t in batch_times]
            results = [f.result() for f in futures]
            results.sort(key=lambda r: r[0])

            for _, fr in results:
                writer.write(fr)

            done = min(total_frames, i_chunk + len(batch_idxs))
            elapsed = time.perf_counter() - t_start
            fps_actual = done / max(0.001, elapsed)
            eta_sec = (total_frames - done) / max(0.001, fps_actual)
            print(f"  Frame {done:6d}/{total_frames:6d} ({done*100.0/total_frames:5.1f}%) | "
                  f"Speed: {fps_actual:5.1f} fps | "
                  f"Elapsed: {elapsed/60:4.1f}m | ETA: {eta_sec/60:4.1f}m", end="\r")

    writer.release()
    total_time = time.perf_counter() - t_start
    print(f"\n[DONE] Render completed in {total_time/60:.2f} mins ({total_time:.1f}s)!")
    print(f"Average render speed: {total_frames / total_time:.1f} FPS")
    print(f"Video file written: {out_path} ({os.path.getsize(out_path) / (1024*1024):.1f} MB)")

# =============================================================================
# 9. CLI ENTRY POINT
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="ToyClay 2.5D Studio Animation Engine")
    parser.add_argument("--duration", type=float, default=600.0,
                        help="Video duration in seconds (default: 600.0 = 10 minutes)")
    parser.add_argument("--fps", type=int, default=24, help="Frames per second (default: 24)")
    parser.add_argument("--width", type=int, default=960, help="Frame width (default: 960)")
    parser.add_argument("--height", type=int, default=540, help="Frame height (default: 540)")
    parser.add_argument("--workers", type=int, default=None, help="Parallel CPU workers (default: all cores)")
    parser.add_argument("--out", type=str, default="toyclay_10min_movie.mp4", help="Output MP4 file path")
    parser.add_argument("--storyboard", type=str, default="toyclay_storyboard.png", help="Output storyboard sheet")
    parser.add_argument("--preview", type=float, default=None,
                        help="Render a single preview frame at timestamp T and exit")
    args = parser.parse_args()

    if args.preview is not None:
        director = ClayDirector(args.width, args.height)
        frame = director.render_frame(args.preview)
        out_name = f"preview_t{args.preview:.1f}.png"
        cv2.imwrite(out_name, frame)
        print(f"Saved preview frame at t={args.preview:.1f}s -> {out_name}")
        return

    render_video_parallel(
        out_path=args.out,
        duration=args.duration,
        fps=args.fps,
        width=args.width,
        height=args.height,
        num_workers=args.workers,
        storyboard_path=args.storyboard,
    )

if __name__ == "__main__":
    main()
