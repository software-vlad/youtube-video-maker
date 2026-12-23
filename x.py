
#!/usr/bin/env python3
"""
psychedelic_coffee_story.py — 4-Minute Beatles × Grateful Dead Psychedelic Fairy-Tale Cartoon.

Features:
  - 6-Act, 240-second story: Normal morning coffee -> LSD sugar cube drop ->
    Beatles "Yellow Submarine" & Grateful Dead psychedelic fairy-tale adventure ->
    comedy twist back at the café.
  - Analytical 2-bone Inverse Kinematics + rubber-hose dance blending + cel-shaded capsules.
  - Real-time liquid plasma, rotating Steal-Your-Face mandalas, Dalí coffee-melt warp,
    Dancing Bears, Captain Bones skeleton, Terrapin, Decaf Meanie, Caterpillar, & Tea-Dragon.
  - Cross-platform PIL-stroked comic speech bubbles & pop-art callouts (macOS & Linux).
  - Studio post-processing (quarter-res highlight bloom, chromatic aberration, vignette).
  - 48 kHz stereo 6-movement synthesized soundtrack (Baroque Pop -> Dead Jam -> Sitar) + SFX.

Dependencies:
    pip install numpy opencv-python pillow
    (Requires `ffmpeg` on PATH for H.264/AAC muxing.)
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
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ==============================================================================
# 1. CONFIGURATION, CONSTANTS & PALETTE HELPERS
# ==============================================================================

DEFAULT_OUTPUT_MP4: str = "psychedelic_coffee_fairy_tale.mp4"
VIRTUAL_W: int = 1280
VIRTUAL_H: int = 720
DEFAULT_FPS: int = 24
DEFAULT_DURATION_SEC: float = 240.0
GROUND_Y: float = 582.0

AUDIO_SAMPLE_RATE: int = 48000
MUSIC_BPM: float = 118.0

Point2D = Tuple[float, float]
Px2D = Tuple[int, int]
ColorBGR = Tuple[int, int, int]


def rgb(r: int, g: int, b: int) -> ColorBGR:
    """Convert intuitive RGB into OpenCV BGR tuple."""
    return (int(b), int(g), int(r))


INK_BGR: ColorBGR = (22, 20, 28)
WHITE_BGR: ColorBGR = (255, 255, 255)

# Cross-platform bold comic/display font candidates (macOS + Linux)
FONT_CANDIDATES: Tuple[str, ...] = (
    "/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Trebuchet MS Bold.ttf",
    "/System/Library/Fonts/Supplemental/Comic Sans MS Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/freefont/FreeSansBoldOblique.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "DejaVuSans-Bold.ttf",
)

# Dancing Bear rainbow colors (Crimson, Tangerine, Sunny Gold, Emerald, Cobalt)
BEAR_COLORS: Tuple[Tuple[ColorBGR, ColorBGR], ...] = (
    (rgb(235, 52, 74), rgb(255, 215, 64)),
    (rgb(248, 134, 38), rgb(74, 218, 245)),
    (rgb(252, 208, 42), rgb(216, 68, 224)),
    (rgb(56, 198, 102), rgb(255, 118, 178)),
    (rgb(64, 152, 245), rgb(255, 226, 78)),
)


@dataclass(frozen=True)
class CharacterStyle:
    role: str
    scale: float
    head_r: float
    skin: ColorBGR
    skin_shadow: ColorBGR
    blush: ColorBGR
    iris: ColorBGR
    hair: ColorBGR
    coat_normal: ColorBGR
    coat_trip: ColorBGR
    shirt_trip: ColorBGR
    pants_normal: ColorBGR
    pants_trip: ColorBGR
    shoe_normal: ColorBGR
    shoe_trip: ColorBGR
    glasses_tint: Optional[ColorBGR] = None


HUMAN_STYLES: Dict[str, CharacterStyle] = {
    "jules": CharacterStyle(
        role="jules",
        scale=1.02,
        head_r=26.0,
        skin=rgb(254, 228, 208),
        skin_shadow=rgb(225, 188, 168),
        blush=rgb(248, 148, 152),
        iris=rgb(96, 66, 48),
        hair=rgb(82, 54, 38),
        coat_normal=rgb(112, 104, 86),      # Muted olive-beige café blazer
        coat_trip=rgb(38, 152, 232),        # Sgt. Pepper cerulean blue
        shirt_trip=rgb(252, 212, 58),       # Gold stripes/epaulets
        pants_normal=rgb(62, 64, 72),
        pants_trip=rgb(226, 56, 128),       # Vibrant magenta mod trousers
        shoe_normal=rgb(54, 48, 44),
        shoe_trip=rgb(252, 142, 34),        # Bright mod orange boots
        glasses_tint=rgb(192, 118, 238),    # Round purple Lennon glasses
    ),
    "barney": CharacterStyle(
        role="barney",
        scale=1.05,
        head_r=26.5,
        skin=rgb(252, 222, 198),
        skin_shadow=rgb(222, 182, 158),
        blush=rgb(245, 136, 132),
        iris=rgb(52, 128, 168),
        hair=rgb(46, 36, 34),
        coat_normal=rgb(86, 82, 88),        # Normal charcoal café sweater
        coat_trip=rgb(244, 114, 42),        # Mod tangerine velvet coat
        shirt_trip=rgb(174, 62, 218),       # Violet paisley collar
        pants_normal=rgb(52, 56, 68),
        pants_trip=rgb(46, 184, 122),       # Emerald slacks
        shoe_normal=rgb(42, 40, 44),
        shoe_trip=rgb(246, 208, 48),
    ),
    "ziggy": CharacterStyle(
        role="ziggy",
        scale=0.98,
        head_r=25.0,
        skin=rgb(248, 218, 192),
        skin_shadow=rgb(218, 178, 152),
        blush=rgb(242, 142, 142),
        iris=rgb(66, 156, 92),
        hair=rgb(148, 92, 48),
        coat_normal=rgb(78, 94, 82),        # Muted sage hoodie
        coat_trip=rgb(236, 64, 148),        # Tie-dye base poncho
        shirt_trip=rgb(72, 224, 242),
        pants_normal=rgb(68, 72, 82),
        pants_trip=rgb(92, 68, 218),
        shoe_normal=rgb(66, 56, 48),
        shoe_trip=rgb(250, 86, 82),
        glasses_tint=rgb(110, 218, 248),
    ),
    "skelly": CharacterStyle(
        role="skelly",
        scale=1.06,
        head_r=26.5,
        skin=rgb(246, 242, 228),            # Warm ivory bone
        skin_shadow=rgb(206, 198, 182),
        blush=rgb(185, 225, 255),
        iris=rgb(255, 196, 48),
        hair=rgb(246, 242, 228),
        coat_normal=rgb(94, 44, 148),
        coat_trip=rgb(112, 46, 172),        # Velvet skeleton bard coat
        shirt_trip=rgb(245, 58, 86),
        pants_normal=rgb(36, 34, 48),
        pants_trip=rgb(44, 38, 66),
        shoe_normal=rgb(30, 30, 38),
        shoe_trip=rgb(225, 188, 52),
    ),
}


# ==============================================================================
# 2. MATH, COLOR SHADERS & ANALYTICAL 2-BONE INVERSE KINEMATICS
# ==============================================================================

def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_pt(p1: Point2D, p2: Point2D, t: float) -> Point2D:
    return (p1[0] + (p2[0] - p1[0]) * t, p1[1] + (p2[1] - p1[1]) * t)


def lerp_bgr(c1: ColorBGR, c2: ColorBGR, t: float) -> ColorBGR:
    u = clamp(t, 0.0, 1.0)
    return (
        int(c1[0] + (c2[0] - c1[0]) * u),
        int(c1[1] + (c2[1] - c1[1]) * u),
        int(c1[2] + (c2[2] - c1[2]) * u),
    )


def smoothstep(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def seg_t(t: float, t0: float, t1: float) -> float:
    if t1 <= t0:
        return 1.0 if t >= t1 else 0.0
    return clamp((t - t0) / (t1 - t0), 0.0, 1.0)


def ease_out_cubic(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    return 1.0 - (1.0 - t) ** 3


def ease_in_cubic(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    return t ** 3


def ease_out_back(t: float, s: float = 1.70158) -> float:
    t = clamp(t, 0.0, 1.0) - 1.0
    return t * t * ((s + 1.0) * t + s) + 1.0


def cosine_rainbow_bgr(phase: float, sat: float = 0.95) -> ColorBGR:
    """Inigo Quilez cosine rainbow palette converted to BGR."""
    r = 0.52 + 0.48 * sat * math.cos(2.0 * math.pi * (phase + 0.00))
    g = 0.52 + 0.48 * sat * math.cos(2.0 * math.pi * (phase + 0.33))
    b = 0.52 + 0.48 * sat * math.cos(2.0 * math.pi * (phase + 0.67))
    return (int(clamp(b * 255, 0, 255)), int(clamp(g * 255, 0, 255)), int(clamp(r * 255, 0, 255)))


def shade_bgr(bgr: ColorBGR, factor: float = 0.75, cool_shift: int = 14) -> ColorBGR:
    b, g, r = bgr
    return (
        int(clamp(b * factor + cool_shift, 0, 255)),
        int(clamp(g * factor * 0.95 + cool_shift * 0.35, 0, 255)),
        int(clamp(r * factor * 0.90, 0, 255)),
    )


def warm_rim_bgr(bgr: ColorBGR, boost: float = 1.18) -> ColorBGR:
    b, g, r = bgr
    return (
        int(clamp(b * (boost * 0.94) + 12, 0, 255)),
        int(clamp(g * boost + 22, 0, 255)),
        int(clamp(r * (boost * 1.05) + 30, 0, 255)),
    )


def rot_offset(origin: Point2D, lx: float, ly: float, angle_rad: float) -> Point2D:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return (origin[0] + lx * c - ly * s, origin[1] + lx * s + ly * c)


def fk_point(origin: Point2D, angle_rad: float, length: float) -> Point2D:
    return (origin[0] + math.cos(angle_rad) * length, origin[1] + math.sin(angle_rad) * length)


def solve_ik_2bone(root: Point2D, target: Point2D, l1: float, l2: float, bend_dir: int = 1) -> Tuple[Point2D, Point2D]:
    """Analytical 2-bone 2D IK solver in y-down screen coordinates."""
    rx, ry = root
    tx, ty = target
    dx, dy = tx - rx, ty - ry
    dist = math.hypot(dx, dy)
    if dist < 1e-4:
        dx, dy, dist = 1.0, 0.0, 1.0

    d = clamp(dist, abs(l1 - l2) + 0.5, (l1 + l2) * 0.995)
    ux, uy = dx / dist, dy / dist
    end_pt = (rx + ux * d, ry + uy * d)

    cos_a = clamp((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d), -1.0, 1.0)
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    px, py = -uy * bend_dir, ux * bend_dir
    mid_pt = (rx + (ux * cos_a + px * sin_a) * l1, ry + (uy * cos_a + py * sin_a) * l1)
    return mid_pt, end_pt


def catmull_rom_chain(points: Sequence[Point2D], steps_per_seg: int = 5, closed: bool = False) -> List[Point2D]:
    pts = [np.array(p, dtype=np.float32) for p in points]
    if len(pts) < 3:
        return [(float(p[0]), float(p[1])) for p in pts]
    if closed:
        pts = [pts[-1]] + pts + [pts[0], pts[1]]
    else:
        pts = [pts[0] + (pts[0] - pts[1])] + pts + [pts[-1] + (pts[-1] - pts[-2])]
    out = []
    t = np.linspace(0.0, 1.0, steps_per_seg, endpoint=False)[:, None]
    t2, t3 = t * t, t * t * t
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        seg = 0.5 * ((2.0 * p1) + (-p0 + p2) * t + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
        out.append(seg)
    if not closed:
        out.append(pts[-2][None, :])
    arr = np.vstack(out)
    return [(float(p[0]), float(p[1])) for p in arr]


# ==============================================================================
# 3. VIRTUAL CAMERA & DRY VECTOR / CEL-SHADED DRAWING PRIMITIVES
# ==============================================================================

class Camera:
    """Projects 1280x720 virtual world coordinates to any target canvas resolution."""

    def __init__(self, canvas_w: int, canvas_h: int) -> None:
        self.cw = canvas_w
        self.ch = canvas_h
        self.ss = canvas_w / float(VIRTUAL_W)
        self.cx = VIRTUAL_W * 0.5
        self.cy = VIRTUAL_H * 0.5
        self.x = VIRTUAL_W * 0.5
        self.y = VIRTUAL_H * 0.5
        self.zoom = 1.0
        self.rot_deg = 0.0
        self.shake_x = 0.0
        self.shake_y = 0.0

    def configure(self, x: float, y: float, zoom: float, rot_deg: float, shake_amp: float, t_sec: float) -> None:
        self.x = x
        self.y = y
        self.zoom = max(0.3, zoom)
        self.rot_deg = rot_deg
        if shake_amp > 0.05:
            self.shake_x = math.sin(t_sec * 53.0) * shake_amp
            self.shake_y = math.cos(t_sec * 61.0) * shake_amp * 0.8
        else:
            self.shake_x = 0.0
            self.shake_y = 0.0

    def world_to_px(self, wx: float, wy: float, parallax: float = 1.0) -> Point2D:
        cam_x = self.x * parallax + (1.0 - parallax) * self.cx
        cam_y = self.y * parallax + (1.0 - parallax) * self.cy
        dx = (wx - cam_x) * self.zoom
        dy = (wy - cam_y) * self.zoom
        if abs(self.rot_deg) > 1e-3:
            r = math.radians(self.rot_deg)
            c, s = math.cos(r), math.sin(r)
            dx, dy = dx * c - dy * s, dx * s + dy * c
        return ((self.cx + dx + self.shake_x) * self.ss, (self.cy + dy + self.shake_y) * self.ss)

    def pt(self, wx: float, wy: float, parallax: float = 1.0) -> Px2D:
        sx, sy = self.world_to_px(wx, wy, parallax)
        return (int(round(sx)), int(round(sy)))

    def pts(self, points: Sequence[Point2D], parallax: float = 1.0) -> np.ndarray:
        return np.array([self.pt(x, y, parallax) for (x, y) in points], dtype=np.int32)

    def scale(self, val: float) -> int:
        return max(1, int(round(val * self.zoom * self.ss)))


class CanvasDraw:
    """Shared ROI alpha blending, seamless cel capsules, flowers, roses, & musical notes."""

    @staticmethod
    def blend_roi(
        canvas: np.ndarray, x1: int, y1: int, x2: int, y2: int,
        draw_fn: Callable[[np.ndarray, int, int], None], alpha: float,
    ) -> None:
        h_px, w_px = canvas.shape[:2]
        cx1, cy1 = max(0, x1), max(0, y1)
        cx2, cy2 = min(w_px, x2), min(h_px, y2)
        if cx2 <= cx1 or cy2 <= cy1 or alpha <= 0.01:
            return
        roi = canvas[cy1:cy2, cx1:cx2]
        overlay = roi.copy()
        draw_fn(overlay, cx1, cy1)
        cv2.addWeighted(overlay, clamp(alpha, 0.0, 1.0), roi, 1.0 - clamp(alpha, 0.0, 1.0), 0, roi)

    @classmethod
    def blend_poly(cls, canvas: np.ndarray, pts: np.ndarray, color_bgr: ColorBGR, alpha: float = 1.0) -> None:
        if len(pts) < 3:
            return
        if alpha >= 0.999:
            cv2.fillPoly(canvas, [pts], color_bgr, lineType=cv2.LINE_AA)
            return
        xs, ys = pts[:, 0], pts[:, 1]
        cls.blend_roi(
            canvas,
            int(xs.min()) - 4, int(ys.min()) - 4, int(xs.max()) + 4, int(ys.max()) + 4,
            lambda ov, ox, oy: cv2.fillPoly(ov, [pts - np.array([ox, oy], dtype=np.int32)], color_bgr, lineType=cv2.LINE_AA),
            alpha,
        )

    @classmethod
    def blend_ellipse(
        cls, canvas: np.ndarray, center: Px2D, axes: Px2D, angle: float, color_bgr: ColorBGR, alpha: float = 1.0
    ) -> None:
        ax = (max(1, axes[0]), max(1, axes[1]))
        if alpha >= 0.999:
            cv2.ellipse(canvas, center, ax, angle, 0, 360, color_bgr, -1, lineType=cv2.LINE_AA)
            return
        r_max = max(ax[0], ax[1]) + 6
        cls.blend_roi(
            canvas,
            center[0] - r_max, center[1] - r_max, center[0] + r_max, center[1] + r_max,
            lambda ov, ox, oy: cv2.ellipse(
                ov, (center[0] - ox, center[1] - oy), ax, angle, 0, 360, color_bgr, -1, lineType=cv2.LINE_AA
            ),
            alpha,
        )

    @staticmethod
    def capsule_world(
        canvas: np.ndarray, cam: Camera, p1: Point2D, p2: Point2D,
        radius_w: float, fill_bgr: ColorBGR, outline_bgr: ColorBGR = INK_BGR, outline_w: float = 2.8,
    ) -> None:
        q1, q2 = cam.pt(*p1), cam.pt(*p2)
        r_in = max(2, cam.scale(radius_w))
        if outline_w > 0:
            ow = max(1, cam.scale(outline_w))
            cv2.line(canvas, q1, q2, outline_bgr, (r_in + ow) * 2, lineType=cv2.LINE_AA)
        cv2.line(canvas, q1, q2, fill_bgr, r_in * 2, lineType=cv2.LINE_AA)

    @staticmethod
    def capsule_chain_cel(
        canvas: np.ndarray, cam: Camera, pts_w: Sequence[Point2D], radii_w: Sequence[float],
        fill_bgr: ColorBGR, outline_bgr: ColorBGR = INK_BGR, outline_w: float = 2.8,
    ) -> None:
        """Draws seamless multi-segment cel-shaded limbs without ugly knee/elbow overlap lines."""
        q_pts = [cam.pt(*p) for p in pts_w]
        r_ins = [max(2, cam.scale(r)) for r in radii_w]
        ow = max(1, cam.scale(outline_w)) if outline_w > 0 else 0
        if ow > 0:
            for i in range(len(q_pts) - 1):
                cv2.line(canvas, q_pts[i], q_pts[i + 1], outline_bgr, (r_ins[i] + ow) * 2, lineType=cv2.LINE_AA)
        for i in range(len(q_pts) - 1):
            cv2.line(canvas, q_pts[i], q_pts[i + 1], fill_bgr, r_ins[i] * 2, lineType=cv2.LINE_AA)
        shad = shade_bgr(fill_bgr, 0.77)
        for i in range(len(q_pts) - 1):
            r_in = r_ins[i]
            if r_in >= 5:
                sh_r = max(1, int(r_in * 0.48))
                off = max(1, int(r_in * 0.34))
                cv2.line(canvas, (q_pts[i][0] + off, q_pts[i][1] + off),
                         (q_pts[i + 1][0] + off, q_pts[i + 1][1] + off), shad, sh_r * 2, lineType=cv2.LINE_AA)

    @classmethod
    def capsule_cel(
        cls, canvas: np.ndarray, cam: Camera, p1: Point2D, p2: Point2D,
        radius_w: float, fill_bgr: ColorBGR, outline_bgr: ColorBGR = INK_BGR, outline_w: float = 2.8,
    ) -> None:
        cls.capsule_chain_cel(canvas, cam, [p1, p2], [radius_w], fill_bgr, outline_bgr=outline_bgr, outline_w=outline_w)

    @staticmethod
    def poly_outlined(
        canvas: np.ndarray, cam: Camera, world_pts: Sequence[Point2D],
        fill_bgr: ColorBGR, outline_bgr: ColorBGR = INK_BGR, outline_w: float = 2.8, parallax: float = 1.0,
    ) -> None:
        if len(world_pts) < 3:
            return
        pts = cam.pts(world_pts, parallax=parallax)
        cv2.fillPoly(canvas, [pts], fill_bgr, lineType=cv2.LINE_AA)
        if outline_w > 0:
            cv2.polylines(canvas, [pts], True, outline_bgr, max(1, cam.scale(outline_w)), lineType=cv2.LINE_AA)

    @staticmethod
    def poly_cel(
        canvas: np.ndarray, cam: Camera, world_pts: Sequence[Point2D], fill_bgr: ColorBGR,
        shadow_world_pts: Optional[Sequence[Point2D]] = None,
        rim_world_pts: Optional[Sequence[Point2D]] = None,
        outline_bgr: ColorBGR = INK_BGR, outline_w: float = 2.8,
    ) -> None:
        if len(world_pts) < 3:
            return
        pts = cam.pts(world_pts)
        cv2.fillPoly(canvas, [pts], fill_bgr, lineType=cv2.LINE_AA)
        if shadow_world_pts is not None and len(shadow_world_pts) >= 3:
            cv2.fillPoly(canvas, [cam.pts(shadow_world_pts)], shade_bgr(fill_bgr, 0.77), lineType=cv2.LINE_AA)
        if rim_world_pts is not None and len(rim_world_pts) >= 2:
            cv2.polylines(canvas, [cam.pts(rim_world_pts)], False, warm_rim_bgr(fill_bgr, 1.18), max(1, cam.scale(2.0)), lineType=cv2.LINE_AA)
        if outline_w > 0:
            cv2.polylines(canvas, [pts], True, outline_bgr, max(1, cam.scale(outline_w)), lineType=cv2.LINE_AA)

    @staticmethod
    def circle_outlined(
        canvas: np.ndarray, cam: Camera, center_w: Point2D, radius_w: float,
        fill_bgr: ColorBGR, outline_bgr: ColorBGR = INK_BGR, outline_w: float = 2.6, parallax: float = 1.0,
    ) -> None:
        c = cam.pt(*center_w, parallax=parallax)
        r = max(1, cam.scale(radius_w))
        cv2.circle(canvas, c, r, fill_bgr, -1, lineType=cv2.LINE_AA)
        if outline_w > 0:
            cv2.circle(canvas, c, r, outline_bgr, max(1, cam.scale(outline_w)), lineType=cv2.LINE_AA)

    @classmethod
    def draw_rose(cls, canvas: np.ndarray, cam: Camera, center_w: Point2D, scale: float = 1.0, color: ColorBGR = rgb(235, 42, 74)) -> None:
        """Classic Grateful Dead layered crimson rose."""
        for ang in (-0.8, 0.8):
            leaf = [rot_offset(center_w, 0, 4 * scale, ang), rot_offset(center_w, -10 * scale, 10 * scale, ang),
                    rot_offset(center_w, 0, 15 * scale, ang), rot_offset(center_w, 10 * scale, 10 * scale, ang)]
            cls.poly_outlined(canvas, cam, leaf, rgb(54, 178, 78), outline_w=1.8)
        for k in range(5):
            a = k * (2 * math.pi / 5)
            cls.circle_outlined(canvas, cam, (center_w[0] + math.cos(a) * 6.0 * scale, center_w[1] + math.sin(a) * 6.0 * scale),
                                6.8 * scale, shade_bgr(color, 0.82), outline_w=1.8)
        cls.circle_outlined(canvas, cam, center_w, 7.0 * scale, color, outline_w=1.8)
        cls.circle_outlined(canvas, cam, (center_w[0] - 1.5 * scale, center_w[1] - 1.5 * scale), 3.4 * scale, warm_rim_bgr(color, 1.25), outline_w=1.4)

    @classmethod
    def draw_music_note(cls, canvas: np.ndarray, cam: Camera, center_w: Point2D, scale: float = 1.0, color: ColorBGR = rgb(255, 224, 62)) -> None:
        cx, cy = center_w
        c = cam.pt(cx, cy)
        cv2.ellipse(canvas, c, (max(2, cam.scale(6.5 * scale)), max(2, cam.scale(4.5 * scale))), -20, 0, 360, INK_BGR, -1, lineType=cv2.LINE_AA)
        cv2.ellipse(canvas, c, (max(2, cam.scale(5.2 * scale)), max(1, cam.scale(3.4 * scale))), -20, 0, 360, color, -1, lineType=cv2.LINE_AA)
        top = (cx + 4.5 * scale, cy - 22 * scale)
        cv2.line(canvas, cam.pt(cx + 4.5 * scale, cy), cam.pt(*top), INK_BGR, max(2, cam.scale(3.5 * scale)), lineType=cv2.LINE_AA)
        cv2.line(canvas, cam.pt(cx + 4.5 * scale, cy), cam.pt(*top), color, max(1, cam.scale(2.0 * scale)), lineType=cv2.LINE_AA)
        flag = [top, (top[0] + 10 * scale, top[1] + 5 * scale), (top[0] + 6 * scale, top[1] + 10 * scale)]
        cv2.polylines(canvas, [cam.pts(flag)], False, color, max(2, cam.scale(2.6 * scale)), lineType=cv2.LINE_AA)


# ==============================================================================
# 4. PSYCHEDELIC SHADERS, CACHED SETS & BEATLES/DEAD WORLD RENDERER
# ==============================================================================

class PsychedelicWorldRenderer:
    """Renders cached café set, Pepperland, Yellow Submarine, Crystal Cave & Sugar Castle."""

    def __init__(self) -> None:
        self._cafe_cache: Dict[Tuple[int, int], np.ndarray] = {}
        self._plasma_grid: Optional[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None
        self._melt_grid: Optional[Tuple[int, int, np.ndarray, np.ndarray]] = None

    def _ensure_plasma_grid(self, sw: int = 320, sh: int = 180) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self._plasma_grid is None or self._plasma_grid[0] != sw or self._plasma_grid[1] != sh:
            x = np.linspace(-1.77, 1.77, sw, dtype=np.float32)
            y = np.linspace(-1.0, 1.0, sh, dtype=np.float32)
            xx, yy = np.meshgrid(x, y)
            rr = np.sqrt(xx * xx + yy * yy)
            tt = np.arctan2(yy, xx)
            self._plasma_grid = (sw, sh, xx, yy, rr, tt)
        return self._plasma_grid[2:]

    def draw_liquid_plasma(
        self, canvas: np.ndarray, t_sec: float, mode: str = "pepperland", intensity: float = 1.0
    ) -> None:
        """Fast vectorized 1960s oil-light-show & kaleidoscope plasma shader (<2ms per frame)."""
        h_px, w_px = canvas.shape[:2]
        xx, yy, rr, tt = self._ensure_plasma_grid(320, 180)

        if mode == "cave":
            # 12-fold symmetric psychedelic kaleidoscope liquid crystal shader
            fold = np.abs(((tt + t_sec * 0.22) % (math.pi / 3.0)) - (math.pi / 6.0)) * 3.2
            kx = rr * np.cos(fold)
            ky = rr * np.sin(fold)
            v = (
                np.sin(kx * 5.2 - t_sec * 2.1)
                + np.cos(ky * 6.4 + t_sec * 1.7)
                + np.sin(rr * 7.5 - t_sec * 3.0)
            ) * 0.32 + t_sec * 0.16
            r = 0.44 + 0.44 * np.cos(2.0 * math.pi * (v + 0.00))
            g = 0.36 + 0.42 * np.cos(2.0 * math.pi * (v + 0.34))
            b = 0.54 + 0.44 * np.cos(2.0 * math.pi * (v + 0.67))
        elif mode == "fireworks_sky":
            v = np.sin(xx * 3.0 + t_sec * 0.9) * 0.3 + np.cos(yy * 2.8 - t_sec * 0.7) * 0.3 + rr * 0.45 + t_sec * 0.12
            r = 0.48 + 0.38 * np.cos(2.0 * math.pi * (v + 0.05))
            g = 0.40 + 0.36 * np.cos(2.0 * math.pi * (v + 0.38))
            b = 0.62 + 0.34 * np.cos(2.0 * math.pi * (v + 0.68))
        else:
            # Sunny Beatles Pepperland liquid swirl
            v = (
                np.sin(xx * 2.4 + np.sin(yy * 2.2 + t_sec * 0.9))
                + np.cos(yy * 2.6 - t_sec * 0.75)
                + np.sin((xx + yy) * 1.9 + t_sec * 0.6)
            ) * 0.25 + t_sec * 0.08
            r = 0.68 + 0.28 * np.cos(2.0 * math.pi * (v + 0.02))
            g = 0.64 + 0.28 * np.cos(2.0 * math.pi * (v + 0.34))
            b = 0.72 + 0.26 * np.cos(2.0 * math.pi * (v + 0.66))

        bgr_small = np.stack([
            np.clip(b * 255.0 * intensity, 0, 255),
            np.clip(g * 255.0 * intensity, 0, 255),
            np.clip(r * 255.0 * intensity, 0, 255),
        ], axis=-1).astype(np.uint8)
        cv2.resize(bgr_small, (w_px, h_px), dst=canvas, interpolation=cv2.INTER_LINEAR)

    def apply_melt_warp(self, canvas: np.ndarray, amount: float, t_sec: float) -> None:
        """Dalí / Yellow Submarine coffee-melt distortion in real time."""
        if amount <= 0.01:
            return
        h_px, w_px = canvas.shape[:2]
        if self._melt_grid is None or self._melt_grid[0] != w_px or self._melt_grid[1] != h_px:
            mx, my = np.meshgrid(np.arange(w_px, dtype=np.float32), np.arange(h_px, dtype=np.float32))
            self._melt_grid = (w_px, h_px, mx, my)
        _, _, mx, my = self._melt_grid
        amp_px = amount * (w_px / 1280.0) * 38.0
        map_x = mx + np.sin(my * 0.025 + t_sec * 7.5) * amp_px
        map_y = my + np.cos(mx * 0.020 - t_sec * 6.0) * (amp_px * 0.75)
        warped = cv2.remap(canvas, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        np.copyto(canvas, warped)

    def _get_cafe_backdrop(self, w_px: int, h_px: int) -> np.ndarray:
        """Cached static structure of the neighborhood coffee shop ('The Daily Grind')."""
        key = (w_px, h_px)
        if key in self._cafe_cache:
            return self._cafe_cache[key]

        buf = np.zeros((h_px, w_px, 3), dtype=np.uint8)
        sx = w_px / float(VIRTUAL_W)
        sy = h_px / float(VIRTUAL_H)

        def P(x: float, y: float) -> Px2D:
            return (int(round(x * sx)), int(round(y * sy)))

        # Warm muted café walls & wood wainscoting
        cv2.rectangle(buf, (0, 0), (w_px, h_px), rgb(214, 198, 174), -1)
        cv2.rectangle(buf, (0, int(415 * sy)), (w_px, h_px), rgb(138, 102, 74), -1)
        cv2.rectangle(buf, (0, int(410 * sy)), (w_px, int(424 * sy)), rgb(98, 68, 46), -1)
        # Floor perspective wood planks
        cv2.rectangle(buf, (0, int(525 * sy)), (w_px, h_px), rgb(118, 86, 62), -1)
        for px in range(-200, 1500, 140):
            cv2.line(buf, P(px, 525), P(px - 140, 720), rgb(82, 58, 40), max(1, int(2 * sx)), cv2.LINE_AA)

        # Café storefront window (backdrop sky drawn dynamically behind it!)
        cv2.rectangle(buf, P(110, 75), P(480, 355), rgb(74, 56, 44), max(4, int(10 * sx)))
        cv2.rectangle(buf, P(122, 87), P(468, 343), rgb(164, 194, 212), -1)
        cv2.line(buf, P(295, 87), P(295, 343), rgb(74, 56, 44), max(3, int(6 * sx)))
        cv2.line(buf, P(122, 215), P(468, 215), rgb(74, 56, 44), max(3, int(6 * sx)))

        # Chalkboard café menu on the right
        cv2.rectangle(buf, P(810, 82), P(1170, 330), rgb(84, 58, 38), -1)
        cv2.rectangle(buf, P(824, 96), P(1156, 316), rgb(38, 46, 44), -1)
        cv2.putText(buf, "DAILY GRIND CAFE", P(852, 134), cv2.FONT_HERSHEY_DUPLEX, 0.72 * sx, rgb(242, 232, 196), max(1, int(2 * sx)), cv2.LINE_AA)
        cv2.line(buf, P(845, 148), P(1135, 148), rgb(212, 196, 145), max(1, int(2 * sx)))
        for idx_m, txt in enumerate(("DRIP COFFEE .... $2.00", "ESPRESSO ....... $3.50", "CROISSANT ...... $4.00", "COSMIC SUGAR ... ???")):
            col = rgb(232, 226, 206) if idx_m < 3 else rgb(252, 196, 98)
            cv2.putText(buf, txt, P(852, 186 + idx_m * 34), cv2.FONT_HERSHEY_SIMPLEX, 0.56 * sx, col, max(1, int(1.6 * sx)), cv2.LINE_AA)

        # Hanging brass café lamps
        for lx in (360, 640, 940):
            cv2.line(buf, P(lx, 0), P(lx, 70), rgb(44, 40, 38), max(2, int(3 * sx)))
            cv2.ellipse(buf, P(lx, 84), (max(6, int(36 * sx)), max(4, int(16 * sy))), 0, 180, 360, rgb(188, 142, 62), -1, cv2.LINE_AA)
            cv2.ellipse(buf, P(lx, 84), (max(6, int(36 * sx)), max(4, int(16 * sy))), 0, 180, 360, INK_BGR, max(1, int(2 * sx)), cv2.LINE_AA)

        self._cafe_cache[key] = buf
        return buf

    def draw_cafe_scene(
        self, canvas: np.ndarray, cam: Camera, t_sec: float, sunset: bool = False, clock_melt: float = 0.0
    ) -> None:
        h_px, w_px = canvas.shape[:2]
        np.copyto(canvas, self._get_cafe_backdrop(w_px, h_px))

        # Dynamic window sky (morning gray-blue vs warm sunset coral)
        sky_col = rgb(242, 166, 118) if sunset else rgb(176, 204, 218)
        cv2.rectangle(canvas, cam.pt(124, 89), cam.pt(466, 341), sky_col, -1)
        # City roof silhouettes outside window
        for bx, bh in ((135, 85), (205, 118), (275, 72), (335, 130), (405, 92)):
            cv2.rectangle(canvas, cam.pt(bx, 341 - bh), cam.pt(bx + 54, 341), rgb(118, 128, 146) if not sunset else rgb(118, 84, 108), -1)
        if sunset:
            cv2.circle(canvas, cam.pt(395, 165), cam.scale(34), rgb(255, 226, 120), -1, cv2.LINE_AA)
        # Re-draw window crossbars cleanly
        cv2.rectangle(canvas, cam.pt(114, 79), cam.pt(476, 351), rgb(74, 56, 44), max(3, cam.scale(9)))
        cv2.line(canvas, cam.pt(295, 84), cam.pt(295, 346), rgb(74, 56, 44), max(2, cam.scale(6)))
        cv2.line(canvas, cam.pt(120, 215), cam.pt(470, 215), rgb(74, 56, 44), max(2, cam.scale(6)))

        # Wall Clock (normal ticking -> melting Dalí clock at 0:26!)
        cx_c, cy_c = 640.0, 195.0
        if clock_melt > 0.05:
            droop = clock_melt * 36.0
            face = catmull_rom_chain([
                (cx_c - 44, cy_c - 20), (cx_c, cy_c - 46), (cx_c + 44, cy_c - 18),
                (cx_c + 52, cy_c + 30 + droop * 0.4), (cx_c + 18, cy_c + 56 + droop),
                (cx_c - 22, cy_c + 52 + droop * 0.7), (cx_c - 50, cy_c + 22),
            ], 4, True)
            CanvasDraw.poly_outlined(canvas, cam, face, rgb(248, 244, 228), outline_bgr=rgb(198, 126, 48), outline_w=4.0)
            # Winking eye inside the melting clock!
            cv2.circle(canvas, cam.pt(cx_c - 12, cy_c - 4), max(2, cam.scale(6)), INK_BGR, -1, cv2.LINE_AA)
            cv2.ellipse(canvas, cam.pt(cx_c + 14, cy_c - 2), (cam.scale(8), cam.scale(3)), 0, 0, 180, INK_BGR, max(2, cam.scale(2.5)), lineType=cv2.LINE_AA)
        else:
            CanvasDraw.circle_outlined(canvas, cam, (cx_c, cy_c), 44, rgb(248, 244, 228), outline_bgr=rgb(92, 66, 44), outline_w=4.0)
            ang_m = t_sec * 0.5
            ang_h = t_sec * 0.05
            cv2.line(canvas, cam.pt(cx_c, cy_c), cam.pt(cx_c + math.cos(ang_m) * 28, cy_c + math.sin(ang_m) * 28), INK_BGR, max(2, cam.scale(2.5)), lineType=cv2.LINE_AA)
            cv2.line(canvas, cam.pt(cx_c, cy_c), cam.pt(cx_c + math.cos(ang_h) * 18, cy_c + math.sin(ang_h) * 18), INK_BGR, max(2, cam.scale(3.5)), lineType=cv2.LINE_AA)

        # Café wooden booth backs (characters sit between this and the tabletop!)
        for bx in (385, 895):
            CanvasDraw.poly_cel(
                canvas, cam, [(bx - 95, 420), (bx + 95, 420), (bx + 102, 575), (bx - 102, 575)],
                rgb(162, 58, 52),
                shadow_world_pts=[(bx + 20, 420), (bx + 95, 420), (bx + 102, 575), (bx + 20, 575)],
                outline_w=3.0,
            )

    @staticmethod
    def draw_cafe_table_and_props(
        canvas: np.ndarray, cam: Camera, t_sec: float, cx: float = 640.0, top_y: float = 472.0,
        table_legs_dancing: bool = False, drop_sugar_prog: float = -1.0, show_tiny_bear_in_bowl: float = 0.0,
    ) -> None:
        """Draws the wooden café table, steaming coffee mugs, French press & Cosmic Sugar Tin."""
        if table_legs_dancing:
            # Crazy Beatles Pepperland hopping wooden legs!
            for lx_off, phase_off in ((-110, 0.0), (-35, 1.5), (35, 3.0), (110, 4.5)):
                kick = math.sin(t_sec * 11.0 + phase_off) * 26.0
                lift = max(0.0, -math.cos(t_sec * 11.0 + phase_off)) * 22.0
                CanvasDraw.capsule_chain_cel(
                    canvas, cam,
                    [(cx + lx_off, top_y + 20), (cx + lx_off + kick * 0.5, top_y + 68), (cx + lx_off + kick, top_y + 116 - lift)],
                    [7.0, 6.0], rgb(128, 82, 48), outline_w=2.4,
                )
        else:
            CanvasDraw.poly_cel(
                canvas, cam, [(cx - 22, top_y + 22), (cx + 22, top_y + 22), (cx + 28, 610), (cx - 28, 610)],
                rgb(86, 58, 38), shadow_world_pts=[(cx, top_y + 22), (cx + 22, top_y + 22), (cx + 28, 610), (cx, 610)], outline_w=2.6,
            )
            CanvasDraw.poly_outlined(canvas, cam, [(cx - 105, 608), (cx + 105, 608), (cx + 115, 625), (cx - 115, 625)], rgb(62, 44, 30), outline_w=2.6)

        # Tabletop slab
        CanvasDraw.poly_cel(
            canvas, cam, [(cx - 210, top_y), (cx + 210, top_y), (cx + 225, top_y + 24), (cx - 225, top_y + 24)],
            rgb(176, 118, 68),
            shadow_world_pts=[(cx - 225, top_y + 14), (cx + 225, top_y + 14), (cx + 225, top_y + 24), (cx - 225, top_y + 24)],
            rim_world_pts=[(cx - 206, top_y + 2), (cx + 206, top_y + 2)],
            outline_w=3.0,
        )

        # 3 Coffee Mugs on the table
        for mx in (cx - 145, cx - 72, cx + 145):
            CanvasDraw.poly_outlined(canvas, cam, [(mx - 14, top_y - 26), (mx + 14, top_y - 26), (mx + 12, top_y + 2), (mx - 12, top_y + 2)],
                                     rgb(245, 242, 234), outline_w=2.4)
            cv2.ellipse(canvas, cam.pt(mx + 14, top_y - 12), (cam.scale(7), cam.scale(9)), 0, -90, 90, INK_BGR, max(2, cam.scale(3.0)), lineType=cv2.LINE_AA)
            # Steam wisps
            for s_i in range(2):
                ph = (t_sec * 1.1 + s_i * 0.5 + mx * 0.01) % 1.0
                sx = mx + math.sin(ph * 6.0 + mx) * 5.0
                sy = top_y - 32 - ph * 28.0
                CanvasDraw.blend_ellipse(canvas, cam.pt(sx, sy), (cam.scale(4 + ph * 3), cam.scale(4 + ph * 3)), 0, WHITE_BGR, alpha=(1 - ph) * 0.55)

        # Porcelain Sugar Bowl (center-right) — holds Tiny Dancing Bear in Act VI!
        bx, by = cx + 10.0, top_y + 2.0
        if show_tiny_bear_in_bowl > 0.05:
            # Tiny 6-inch Rainbow Dancing Bear popping out of the sugar bowl!
            pop_y = by - 14.0 - ease_out_back(clamp(show_tiny_bear_in_bowl, 0.0, 1.0)) * 22.0
            bear_col = cosine_rainbow_bgr(t_sec * 0.4)
            CastRenderer.draw_dancing_bear(
                canvas, cam, (bx, pop_y + 22.0), t_sec, body_col=bear_col, collar_col=rgb(255, 224, 58),
                scale=0.34, facing=1, has_shades=True, waving=True,
            )
        CanvasDraw.poly_cel(
            canvas, cam, [(bx - 22, by - 22), (bx + 22, by - 22), (bx + 17, by + 2), (bx - 17, by + 2)],
            rgb(244, 248, 252), shadow_world_pts=[(bx + 4, by - 22), (bx + 22, by - 22), (bx + 17, by + 2), (bx + 2, by + 2)], outline_w=2.4,
        )

        # Mysterious "COSMIC FAIRY SUGAR" glowing rainbow tin (center-left)
        tx, ty = cx - 32.0, top_y + 2.0
        tin_col = rgb(218, 172, 68)
        CanvasDraw.poly_cel(
            canvas, cam, [(tx - 16, ty - 28), (tx + 16, ty - 28), (tx + 16, ty + 2), (tx - 16, ty + 2)],
            tin_col, shadow_world_pts=[(tx + 4, ty - 28), (tx + 16, ty - 28), (tx + 16, ty + 2), (tx + 4, ty + 2)], outline_w=2.4,
        )
        CanvasDraw.circle_outlined(canvas, cam, (tx, ty - 13), 6.5, cosine_rainbow_bgr(t_sec * 0.8), outline_w=1.6)

        # Parabolic LSD Rainbow Sugar Cube Drop!
        if 0.0 <= drop_sugar_prog <= 1.0:
            sx_c = lerp(tx, cx - 145.0, drop_sugar_prog)
            sy_c = lerp(ty - 36.0, top_y - 26.0, drop_sugar_prog) - math.sin(drop_sugar_prog * math.pi) * 65.0
            glow_c = cosine_rainbow_bgr(t_sec * 2.5)
            CanvasDraw.blend_ellipse(canvas, cam.pt(sx_c, sy_c), (cam.scale(14), cam.scale(14)), 0, glow_c, alpha=0.55)
            CanvasDraw.poly_outlined(
                canvas, cam, [(sx_c - 6, sy_c - 6), (sx_c + 6, sy_c - 6), (sx_c + 6, sy_c + 6), (sx_c - 6, sy_c + 6)],
                glow_c, outline_w=2.0,
            )

    @staticmethod
    def draw_stealie_sun(canvas: np.ndarray, cam: Camera, center_w: Point2D, radius_w: float, t_sec: float, parallax: float = 0.20) -> None:
        """Grateful Dead Steal-Your-Face Lightning Bolt Sun + Yellow Submarine rays."""
        cx, cy = center_w
        c = cam.pt(cx, cy, parallax=parallax)
        # Rotating pop-art sunbeams
        for i in range(12):
            a = t_sec * 0.45 + i * (math.pi / 6.0)
            p1 = (cx + math.cos(a) * radius_w * 1.1, cy + math.sin(a) * radius_w * 1.1)
            p2 = (cx + math.cos(a + 0.14) * radius_w * 1.65, cy + math.sin(a + 0.14) * radius_w * 1.65)
            p3 = (cx + math.cos(a - 0.14) * radius_w * 1.65, cy + math.sin(a - 0.14) * radius_w * 1.65)
            col = rgb(255, 224, 62) if i % 2 == 0 else rgb(255, 138, 48)
            CanvasDraw.blend_poly(canvas, cam.pts([p1, p2, p3], parallax=parallax), col, alpha=0.72)

        r = max(8, cam.scale(radius_w))
        cv2.circle(canvas, c, r, rgb(255, 232, 82), -1, lineType=cv2.LINE_AA)
        cv2.ellipse(canvas, c, (r, r), 0, 180, 360, rgb(238, 62, 74), -1, lineType=cv2.LINE_AA)
        cv2.ellipse(canvas, c, (r, r), 0, 0, 180, rgb(56, 124, 236), -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, c, int(r * 0.88), rgb(255, 246, 212), -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, c, r, INK_BGR, max(2, cam.scale(3.0)), lineType=cv2.LINE_AA)
        # Iconic 13-point style lightning bolt across the circle
        bolt = [
            (cx + radius_w * 0.08, cy - radius_w * 0.78), (cx - radius_w * 0.34, cy + radius_w * 0.04),
            (cx + radius_w * 0.04, cy + radius_w * 0.04), (cx - radius_w * 0.14, cy + radius_w * 0.78),
            (cx + radius_w * 0.36, cy - radius_w * 0.08), (cx - radius_w * 0.02, cy - radius_w * 0.08),
        ]
        CanvasDraw.poly_outlined(canvas, cam, bolt, rgb(255, 214, 42), outline_w=2.4, parallax=parallax)

    @staticmethod
    def draw_mandala_wheel(canvas: np.ndarray, cam: Camera, center_w: Point2D, radius_w: float, t_sec: float, alpha: float = 0.45) -> None:
        """Rotating 12-petal sacred geometry lotus mandala."""
        cx, cy = center_w
        for ring, n_petals, spd in ((1.0, 12, 0.35), (0.64, 8, -0.55)):
            for i in range(n_petals):
                a = t_sec * spd + i * (2 * math.pi / n_petals)
                px = cx + math.cos(a) * radius_w * ring
                py = cy + math.sin(a) * radius_w * ring
                col = cosine_rainbow_bgr(i / float(n_petals) + t_sec * 0.12)
                CanvasDraw.blend_ellipse(canvas, cam.pt(px, py), (cam.scale(radius_w * 0.24 * ring), cam.scale(radius_w * 0.13 * ring)),
                                         math.degrees(a), col, alpha=alpha)

    @staticmethod
    def draw_toadstool(canvas: np.ndarray, cam: Camera, wx: float, gy: float, scale: float = 1.0, cap_col: ColorBGR = rgb(235, 54, 72), sway: float = 0.0) -> None:
        top_x = wx + sway * 10.0 * scale
        stem = [(wx - 13 * scale, gy + 4), (top_x - 10 * scale, gy - 68 * scale),
                (top_x + 10 * scale, gy - 68 * scale), (wx + 13 * scale, gy + 4)]
        CanvasDraw.poly_cel(canvas, cam, stem, rgb(248, 238, 214),
                            shadow_world_pts=[(wx + 2 * scale, gy + 4), (top_x + 2 * scale, gy - 68 * scale),
                                              (top_x + 10 * scale, gy - 68 * scale), (wx + 13 * scale, gy + 4)],
                            outline_w=2.6)
        cap = catmull_rom_chain([
            (top_x - 48 * scale, gy - 62 * scale), (top_x - 36 * scale, gy - 102 * scale),
            (top_x, gy - 114 * scale), (top_x + 36 * scale, gy - 102 * scale), (top_x + 48 * scale, gy - 62 * scale),
        ], 4, True)
        CanvasDraw.poly_outlined(canvas, cam, cap, cap_col, outline_w=2.8)
        for sx, sy, sr in ((-22, -82, 8.5), (4, -96, 10.0), (24, -78, 7.5), (-6, -72, 6.0)):
            CanvasDraw.circle_outlined(canvas, cam, (top_x + sx * scale, gy + sy * scale), sr * scale, rgb(252, 248, 232), outline_w=1.8)

    @staticmethod
    def draw_singing_flower(canvas: np.ndarray, cam: Camera, wx: float, gy: float, t_sec: float, petal_col: ColorBGR, scale: float = 1.0) -> None:
        """Beatles Yellow Submarine swaying singing flower."""
        sway = math.sin(t_sec * 4.2 + wx * 0.02) * 10.0 * scale
        hx, hy = wx + sway, gy - 58.0 * scale
        cv2.line(canvas, cam.pt(wx, gy + 2), cam.pt(hx, hy), rgb(44, 152, 62), max(2, cam.scale(5.5 * scale)), lineType=cv2.LINE_AA)
        for i in range(6):
            a = i * (math.pi / 3.0) + math.sin(t_sec * 2.5) * 0.12
            CanvasDraw.circle_outlined(canvas, cam, (hx + math.cos(a) * 16 * scale, hy + math.sin(a) * 16 * scale),
                                       10.5 * scale, petal_col, outline_w=2.0)
        CanvasDraw.circle_outlined(canvas, cam, (hx, hy), 13.0 * scale, rgb(255, 224, 62), outline_w=2.2)
        # Cute singing face
        cv2.circle(canvas, cam.pt(hx - 4 * scale, hy - 3 * scale), max(1, cam.scale(1.8 * scale)), INK_BGR, -1)
        cv2.circle(canvas, cam.pt(hx + 4 * scale, hy - 3 * scale), max(1, cam.scale(1.8 * scale)), INK_BGR, -1)
        m_r = max(2, cam.scale((3.0 + abs(math.sin(t_sec * 7.0 + wx)) * 2.5) * scale))
        cv2.circle(canvas, cam.pt(hx, hy + 4 * scale), m_r, INK_BGR, -1)

    def draw_pepperland_meadow(self, canvas: np.ndarray, cam: Camera, t_sec: float) -> None:
        self.draw_liquid_plasma(canvas, t_sec, mode="pepperland", intensity=1.0)
        self.draw_stealie_sun(canvas, cam, (210, 128), 54.0, t_sec, parallax=0.15)
        self.draw_mandala_wheel(canvas, cam, (1040, 155), 110.0, t_sec, alpha=0.35)

        # Undulating Beatles checkered/striped Pepperland hills
        hill1 = [(-200, 760)] + [(hx, 430 + math.sin(hx * 0.008 + t_sec * 0.8) * 32) for hx in range(-200, 1520, 40)] + [(1520, 760)]
        CanvasDraw.poly_outlined(canvas, cam, hill1, rgb(138, 224, 108), outline_w=2.6, parallax=0.55)
        hill2 = [(-200, 760)] + [(hx, 495 + math.cos(hx * 0.011 - t_sec * 1.1) * 24) for hx in range(-200, 1520, 40)] + [(1520, 760)]
        CanvasDraw.poly_outlined(canvas, cam, hill2, rgb(76, 198, 126), outline_w=2.6, parallax=0.75)

        # Ground path with Beatles pop-art rainbow flagstones
        cv2.fillPoly(canvas, [cam.pts([(-200, 560), (1520, 560), (1520, 760), (-200, 760)])], rgb(104, 212, 118))
        for idx, sx in enumerate(range(-120, 1480, 130)):
            col = cosine_rainbow_bgr(idx * 0.14 + t_sec * 0.08, sat=0.55)
            CanvasDraw.poly_outlined(canvas, cam, [(sx, 575), (sx + 108, 575), (sx + 84, 650), (sx - 24, 650)], col, outline_w=2.0)

        # Giant Toadstools & Singing Flowers
        for tx, tsc, col in ((130, 1.15, rgb(242, 68, 92)), (1140, 1.25, rgb(192, 68, 232)), (880, 0.78, rgb(252, 142, 42))):
            self.draw_toadstool(canvas, cam, tx, 562, scale=tsc, cap_col=col, sway=math.sin(t_sec * 2.4 + tx))
        for fx, col in ((255, rgb(255, 110, 178)), (340, rgb(110, 218, 255)), (990, rgb(255, 174, 68))):
            self.draw_singing_flower(canvas, cam, fx, 566, t_sec, col, scale=0.95)

    def draw_yellow_submarine_sea(self, canvas: np.ndarray, cam: Camera, t_sec: float, sub_x: float = 340.0) -> None:
        self.draw_liquid_plasma(canvas, t_sec, mode="pepperland", intensity=0.98)
        self.draw_stealie_sun(canvas, cam, (1080, 118), 48.0, t_sec, parallax=0.14)

        # Back ocean wave crest
        wave_back = [(-200, 760)] + [(wx, 515 + math.sin(wx * 0.018 + t_sec * 3.0) * 14) for wx in range(-200, 1520, 35)] + [(1520, 760)]
        CanvasDraw.poly_outlined(canvas, cam, wave_back, rgb(64, 172, 236), outline_w=2.6, parallax=0.7)

        # Iconic Beatles YELLOW SUBMARINE floating on the sea!
        bob_y = 478.0 + math.sin(t_sec * 2.6) * 8.0
        tilt = math.sin(t_sec * 2.0) * 0.035

        def S(lx: float, ly: float) -> Point2D:
            return rot_offset((sub_x, bob_y), lx, ly, tilt)

        # Spinning rear propeller
        prop_h = 26.0 * abs(math.cos(t_sec * 16.0)) + 4.0
        CanvasDraw.poly_outlined(canvas, cam, [S(-184, -prop_h), S(-168, -4), S(-168, 4), S(-184, prop_h)], rgb(235, 86, 62), outline_w=2.4)
        # Conning tower + twin brass periscopes
        CanvasDraw.poly_cel(canvas, cam, [S(-42, -96), S(38, -96), S(48, -36), S(-54, -36)], rgb(252, 206, 38),
                            shadow_world_pts=[S(6, -96), S(38, -96), S(48, -36), S(4, -36)], outline_w=2.8)
        for px, ph in ((-16, 134), (16, 148)):
            p_rot = math.sin(t_sec * 2.2 + px) * 8.0
            CanvasDraw.capsule_cel(canvas, cam, S(px, -96), S(px, -ph), 5.0, rgb(246, 142, 42), outline_w=2.2)
            CanvasDraw.circle_outlined(canvas, cam, S(px + p_rot, -ph), 7.5, rgb(255, 234, 72), outline_w=2.2)

        # Yellow Submarine main hull + red-and-white Beatles stripe
        hull = catmull_rom_chain([
            S(-168, 0), S(-140, -44), S(-20, -54), S(128, -46), S(178, -12),
            S(172, 26), S(120, 48), S(-24, 52), S(-145, 36),
        ], 4, True)
        CanvasDraw.poly_outlined(canvas, cam, hull, rgb(255, 218, 42), outline_w=3.2)
        CanvasDraw.poly_outlined(canvas, cam, [S(-154, -2), S(166, -2), S(164, 14), S(-154, 14)], rgb(236, 64, 68), outline_w=2.2)
        # Glowing Portholes + Grateful Dead Lightning Bolt emblem!
        for wx_p in (-92, -32, 28, 88):
            CanvasDraw.circle_outlined(canvas, cam, S(wx_p, -22), 14.0, rgb(128, 224, 255), outline_bgr=rgb(232, 132, 34), outline_w=3.2)
        bolt = [S(122, -32), S(110, -14), S(122, -14), S(114, 4), S(132, -18), S(120, -18)]
        CanvasDraw.poly_outlined(canvas, cam, bolt, rgb(56, 128, 238), outline_w=1.8)

        # Promenade deck where our heroes stand!
        CanvasDraw.poly_outlined(canvas, cam, [(-200, 560), (1520, 560), (1520, 760), (-200, 760)], rgb(78, 196, 184), outline_w=3.0)
        wave_front = [(-200, 575)] + [(wx, 548 + math.cos(wx * 0.022 - t_sec * 4.0) * 11) for wx in range(-200, 1520, 35)] + [(1520, 575)]
        CanvasDraw.poly_outlined(canvas, cam, wave_front, rgb(135, 228, 248), outline_w=2.4)

    def draw_crystal_cave(self, canvas: np.ndarray, cam: Camera, t_sec: float) -> None:
        self.draw_liquid_plasma(canvas, t_sec, mode="cave", intensity=0.95)
        self.draw_mandala_wheel(canvas, cam, (640, 290), 210.0, t_sec, alpha=0.42)

        # Glowing Crystal Spires framing the cavern
        crystals = (
            (95, 585, 65, 240, rgb(92, 232, 255)), (185, 585, 48, 175, rgb(244, 96, 224)),
            (1165, 585, 72, 255, rgb(252, 194, 64)), (1070, 585, 50, 185, rgb(98, 246, 168)),
        )
        for cx, gy, w, h, col in crystals:
            pts = [(cx - w * 0.5, gy), (cx - w * 0.4, gy - h * 0.72), (cx, gy - h), (cx + w * 0.4, gy - h * 0.72), (cx + w * 0.5, gy)]
            shad = [(cx, gy), (cx, gy - h), (cx + w * 0.4, gy - h * 0.72), (cx + w * 0.5, gy)]
            CanvasDraw.poly_cel(canvas, cam, pts, col, shadow_world_pts=shad, outline_w=2.6)

        # Glowing iridescent crystal cave floor + giant mushroom podium for Puff the Caterpillar
        cv2.fillPoly(canvas, [cam.pts([(-200, 575), (1520, 575), (1520, 760), (-200, 760)])], rgb(48, 34, 88))
        cv2.line(canvas, cam.pt(-200, 575), cam.pt(1520, 575), rgb(138, 244, 255), max(2, cam.scale(3.4)), lineType=cv2.LINE_AA)
        self.draw_toadstool(canvas, cam, 945, 580, scale=1.65, cap_col=rgb(228, 56, 174), sway=math.sin(t_sec * 1.8) * 0.3)

    def draw_sugar_castle(self, canvas: np.ndarray, cam: Camera, t_sec: float) -> None:
        self.draw_liquid_plasma(canvas, t_sec, mode="fireworks_sky", intensity=0.95)
        self.draw_stealie_sun(canvas, cam, (640, 145), 62.0, t_sec, parallax=0.22)

        # Enchanted Sugar-Cube Castle silhouette with candy stripes & onion domes
        for tx, w, h, col, dome_c in (
            (230, 82, 230, rgb(252, 242, 224), rgb(244, 88, 148)),
            (410, 96, 285, rgb(246, 232, 248), rgb(72, 198, 244)),
            (870, 96, 285, rgb(246, 232, 248), rgb(252, 198, 58)),
            (1050, 82, 230, rgb(252, 242, 224), rgb(84, 212, 134)),
        ):
            gy = 562.0
            CanvasDraw.poly_cel(canvas, cam, [(tx - w * 0.5, gy), (tx - w * 0.5, gy - h), (tx + w * 0.5, gy - h), (tx + w * 0.5, gy)],
                                col, shadow_world_pts=[(tx + 6, gy), (tx + 6, gy - h), (tx + w * 0.5, gy - h), (tx + w * 0.5, gy)], outline_w=2.6)
            dome = catmull_rom_chain([(tx - w * 0.6, gy - h), (tx - w * 0.4, gy - h - 52), (tx, gy - h - 85), (tx + w * 0.4, gy - h - 52), (tx + w * 0.6, gy - h)], 4, True)
            CanvasDraw.poly_outlined(canvas, cam, dome, dome_c, outline_w=2.6)

        # Courtyard floor & blooming Grateful Dead Roses
        cv2.fillPoly(canvas, [cam.pts([(-200, 560), (1520, 560), (1520, 760), (-200, 760)])], rgb(198, 228, 244))
        cv2.line(canvas, cam.pt(-200, 560), cam.pt(1520, 560), INK_BGR, max(2, cam.scale(3.0)))
        for rx in (120, 215, 1065, 1160):
            CanvasDraw.draw_rose(canvas, cam, (rx, 550), scale=1.35)

        # Central Espresso Fountain shooting sparkling rainbow arcs!
        fx, fy = 640.0, 562.0
        CanvasDraw.poly_cel(canvas, cam, [(fx - 86, fy - 24), (fx + 86, fy - 24), (fx + 74, fy + 4), (fx - 74, fy + 4)],
                            rgb(245, 222, 168), shadow_world_pts=[(fx + 10, fy - 24), (fx + 86, fy - 24), (fx + 74, fy + 4), (fx + 10, fy + 4)], outline_w=2.6)
        CanvasDraw.poly_outlined(canvas, cam, [(fx - 18, fy - 90), (fx + 18, fy - 90), (fx + 22, fy - 24), (fx - 22, fy - 24)], rgb(232, 186, 86), outline_w=2.6)
        for k in range(6):
            ph = (t_sec * 1.4 + k * 0.16) % 1.0
            for sgn in (-1, 1):
                ax = fx + sgn * ph * 72.0
                ay = fy - 95.0 - math.sin(ph * math.pi) * 65.0 + ph * 68.0
                CanvasDraw.circle_outlined(canvas, cam, (ax, ay), 6.0 * (1.0 - ph * 0.4), cosine_rainbow_bgr(ph + t_sec * 0.4), outline_w=1.2)


# ==============================================================================
# 5. CAST RENDERER (2-BONE IK HUMANS, DANCING BEARS, SKELETON, DRAGON, ETC.)
# ==============================================================================

class CastRenderer:
    """Renders dressed Beatles-esque heroes, Grateful Dead companions & fairy creatures."""

    @staticmethod
    def compute_ik_rig(
        hip: Point2D, pose: Dict[str, Any], scale: float, head_r: float, facing: int = 1, dance_wave: float = 0.0, t_sec: float = 0.0
    ) -> Dict[str, Any]:
        sc = scale
        torso_len = 52.0 * sc
        neck_len = 11.0 * sc
        u_arm, f_arm = 32.0 * sc, 30.0 * sc
        thigh, shin = 38.0 * sc, 38.0 * sc

        lean = (pose.get("spine_lean", 0.0) + math.sin(t_sec * 6.5) * 0.16 * dance_wave) * facing
        spine_dir = -math.pi * 0.5 + lean
        chest = fk_point(hip, spine_dir, torso_len)
        neck = fk_point(chest, spine_dir, neck_len)
        head_tilt = pose.get("head_tilt", 0.0) * facing
        head_c = fk_point(neck, spine_dir + head_tilt * 0.5, head_r * sc * 0.80)

        sh_front = (chest[0] + facing * 4.5 * sc, chest[1] + 4.0 * sc)
        sh_back = (chest[0] - facing * 4.5 * sc, chest[1] + 3.0 * sc)
        hip_front = (hip[0] + facing * 3.5 * sc, hip[1])
        hip_back = (hip[0] - facing * 3.5 * sc, hip[1])

        def resolve_leg(h_pt: Point2D, key: str, default_off: Point2D) -> Tuple[Point2D, Point2D]:
            tgt = pose.get(key) or (h_pt[0] + default_off[0] * sc, h_pt[1] + 72.0 * sc)
            return solve_ik_2bone(h_pt, tgt, thigh, shin, bend_dir=-facing)

        b_knee, b_foot = resolve_leg(hip_back, "b_foot", (-14.0 * facing, 0.0))
        f_knee, f_foot = resolve_leg(hip_front, "f_foot", (14.0 * facing, 0.0))

        def resolve_arm(s_pt: Point2D, key: str, default_off: Point2D) -> Tuple[Point2D, Point2D]:
            tgt = pose.get(key) or (s_pt[0] + default_off[0] * sc, s_pt[1] + default_off[1] * sc)
            dx, dy = tgt[0] - s_pt[0], tgt[1] - s_pt[1]
            bend = (1 if dx >= 0 else -1) if abs(dx) > abs(dy) * 1.1 else facing
            elbow, hand = solve_ik_2bone(s_pt, tgt, u_arm, f_arm, bend_dir=bend)
            if dance_wave > 0.05:
                elbow = (elbow[0] + math.sin(t_sec * 12.0 + s_pt[0]) * 14.0 * dance_wave, elbow[1])
            return elbow, hand

        b_elbow, b_hand = resolve_arm(sh_back, "b_hand", (-16.0 * facing, 38.0))
        f_elbow, f_hand = resolve_arm(sh_front, "f_hand", (22.0 * facing, 32.0))

        return {
            "hip": hip, "chest": chest, "neck": neck, "head_c": head_c,
            "head_angle": spine_dir + math.pi * 0.5 + head_tilt,
            "spine_angle": spine_dir + math.pi * 0.5,
            "sh_back": sh_back, "b_elbow": b_elbow, "b_hand": b_hand,
            "sh_front": sh_front, "f_elbow": f_elbow, "f_hand": f_hand,
            "hip_back": hip_back, "b_knee": b_knee, "b_foot": b_foot,
            "hip_front": hip_front, "f_knee": f_knee, "f_foot": f_foot,
        }

    @classmethod
    def draw_human_or_skelly(
        cls, canvas: np.ndarray, cam: Camera, hip: Point2D, pose: Dict[str, Any], style: CharacterStyle,
        facing: int = 1, trip_mix: float = 0.0, emotion: str = "neutral", mouth_open: float = 0.0,
        blink: bool = False, seated: bool = False, dance_wave: float = 0.0, t_sec: float = 0.0,
        prop: Optional[str] = None, silhouette_tint: Optional[ColorBGR] = None, alpha: float = 1.0,
    ) -> Dict[str, Any]:
        j = cls.compute_ik_rig(hip, pose, style.scale, style.head_r, facing=facing, dance_wave=dance_wave, t_sec=t_sec)
        sc, role = style.scale, style.role

        if silhouette_tint is not None:
            CanvasDraw.capsule_world(canvas, cam, j["hip"], j["chest"], 14 * sc, silhouette_tint, outline_w=0)
            CanvasDraw.circle_outlined(canvas, cam, j["head_c"], style.head_r * sc, silhouette_tint, outline_w=0)
            for a_k, b_k in (("sh_front", "f_elbow"), ("f_elbow", "f_hand"), ("hip_front", "f_knee"), ("f_knee", "f_foot")):
                CanvasDraw.capsule_world(canvas, cam, j[a_k], j[b_k], 5.5 * sc, silhouette_tint, outline_w=0)
            return j

        coat_col = lerp_bgr(style.coat_normal, style.coat_trip, trip_mix)
        pants_col = lerp_bgr(style.pants_normal, style.pants_trip, trip_mix)
        shoe_col = lerp_bgr(style.shoe_normal, style.shoe_trip, trip_mix)

        # Cast ground shadow (unless seated at booth)
        if not seated:
            gy = pose.get("ground_y", GROUND_Y)
            CanvasDraw.blend_ellipse(canvas, cam.pt((j["f_foot"][0] + j["b_foot"][0]) * 0.5, gy + 5),
                                     (max(12, cam.scale(30 * sc)), max(4, cam.scale(7 * sc))), 0, (24, 28, 34), alpha=0.22)

        # 1. Back arm & back leg
        sleeve_col = shade_bgr(coat_col, 0.84) if role != "ziggy" or trip_mix < 0.3 else cosine_rainbow_bgr(t_sec * 0.5 + 0.3)
        CanvasDraw.capsule_chain_cel(canvas, cam, [j["sh_back"], j["b_elbow"], j["b_hand"]], [6.2 * sc, 5.4 * sc], sleeve_col)
        CanvasDraw.circle_outlined(canvas, cam, j["b_hand"], 6.0 * sc, shade_bgr(style.skin, 0.88), outline_w=2.2)

        if not seated:
            if role == "skelly":
                CanvasDraw.capsule_chain_cel(canvas, cam, [j["hip_back"], j["b_knee"], j["b_foot"]], [5.2 * sc, 4.4 * sc], shade_bgr(style.skin, 0.86))
            else:
                CanvasDraw.capsule_chain_cel(canvas, cam, [j["hip_back"], j["b_knee"], j["b_foot"]], [7.6 * sc, 6.6 * sc], shade_bgr(pants_col, 0.84))
            CanvasDraw.circle_outlined(canvas, cam, (j["b_foot"][0] + facing * 6 * sc, j["b_foot"][1] + 2 * sc), 7.5 * sc, shoe_col, outline_w=2.4)

        # 2. Torso (Sgt. Pepper Coat / Tie-Dye Poncho / Velvet Skeleton Coat)
        t_ang = j["spine_angle"]
        tw, bw = 19.5 * sc, 15.5 * sc
        t_off = lambda pt, lx, ly: rot_offset(pt, lx * facing, ly, t_ang)
        torso_poly = [t_off(j["chest"], -tw, -4 * sc), t_off(j["chest"], tw, -4 * sc),
                      t_off(j["hip"], bw, 8 * sc), t_off(j["hip"], -bw, 8 * sc)]
        torso_shad = [t_off(j["chest"], 3 * sc, -4 * sc), t_off(j["chest"], tw, -4 * sc),
                      t_off(j["hip"], bw, 8 * sc), t_off(j["hip"], 2 * sc, 8 * sc)]
        CanvasDraw.poly_cel(canvas, cam, torso_poly, coat_col, shadow_world_pts=torso_shad, outline_w=3.0)

        if trip_mix > 0.35:
            if role == "jules":
                # Beatles Sgt. Pepper gold frog braids & shoulder epaulets!
                for sy_b in (8, 22, 36):
                    p_b = lerp_pt(j["chest"], j["hip"], sy_b / 52.0)
                    cv2.line(canvas, cam.pt(p_b[0] - 8 * sc, p_b[1]), cam.pt(p_b[0] + 8 * sc, p_b[1]),
                             style.shirt_trip, max(2, cam.scale(3.2 * sc)), lineType=cv2.LINE_AA)
                CanvasDraw.circle_outlined(canvas, cam, j["sh_front"], 7.5 * sc, style.shirt_trip, outline_w=2.0)
            elif role == "ziggy":
                # Tie-dye rainbow stripes & peace medallion
                for k_s, frac in enumerate((0.28, 0.56, 0.80)):
                    p_s = lerp_pt(j["chest"], j["hip"], frac)
                    cv2.line(canvas, cam.pt(p_s[0] - 12 * sc, p_s[1]), cam.pt(p_s[0] + 12 * sc, p_s[1]),
                             cosine_rainbow_bgr(t_sec * 0.4 + k_s * 0.25), max(2, cam.scale(4.5 * sc)), lineType=cv2.LINE_AA)
                CanvasDraw.circle_outlined(canvas, cam, lerp_pt(j["chest"], j["hip"], 0.35), 6.2 * sc, rgb(255, 224, 58), outline_w=1.8)
            elif role == "skelly":
                # Ribcage lines + crimson velvet trim
                for ry_f in (0.25, 0.45, 0.65):
                    pr = lerp_pt(j["chest"], j["hip"], ry_f)
                    cv2.line(canvas, cam.pt(pr[0] - 9 * sc, pr[1]), cam.pt(pr[0] + 9 * sc, pr[1]),
                             style.skin, max(2, cam.scale(2.8 * sc)), lineType=cv2.LINE_AA)

        # 3. Head, Hair, Eyes, Glasses, Mustache & Hats
        CanvasDraw.capsule_world(canvas, cam, j["chest"], j["neck"], 3.8 * sc, style.skin_shadow, outline_w=2.2)
        hc = j["head_c"]
        hr = style.head_r * sc
        ha = j["head_angle"]
        wp = lambda lx, ly: rot_offset(hc, lx * facing, ly, ha)
        px = lambda lx, ly: cam.pt(*wp(lx, ly))

        # Back mop-top Beatles hair silhouette for Jules/Barney/Ziggy
        if role in ("jules", "barney", "ziggy"):
            hair_back = [wp(-hr * 1.15, hr * 0.42), wp(-hr * 1.12, -hr * 0.48), wp(-hr * 0.4, -hr * 1.18),
                         wp(hr * 0.55, -hr * 1.12), wp(hr * 1.05, -hr * 0.35), wp(hr * 0.7, hr * 0.25)]
            CanvasDraw.poly_outlined(canvas, cam, hair_back, style.hair, outline_w=2.8)

        # Head base sphere (or sculpted skull jaw for Captain Bones!)
        if role == "skelly":
            skull = catmull_rom_chain([wp(-hr * 0.88, 0), wp(-hr * 0.78, -hr * 0.92), wp(0, -hr * 1.05),
                                       wp(hr * 0.85, -hr * 0.82), wp(hr * 0.92, hr * 0.10), wp(hr * 0.58, hr * 0.95),
                                       wp(-hr * 0.42, hr * 0.95), wp(-hr * 0.65, hr * 0.45)], 4, True)
            CanvasDraw.poly_outlined(canvas, cam, skull, style.skin, outline_w=3.0)
        else:
            CanvasDraw.circle_outlined(canvas, cam, hc, hr, style.skin, outline_w=3.2)
            CanvasDraw.blend_ellipse(canvas, px(hr * 0.36, hr * 0.22), (cam.scale(5.5 * sc), cam.scale(3.2 * sc)), 0, style.blush, alpha=0.45)

        # Eyes (dilate huge & starry once tripping!)
        eye_l, eye_r = (hr * 0.04, -hr * 0.08), (hr * 0.54, -hr * 0.08)
        if blink:
            for ex, ey in (eye_l, eye_r):
                cv2.line(canvas, px(ex - 5, ey), px(ex + 5, ey), INK_BGR, max(2, cam.scale(2.8)), lineType=cv2.LINE_AA)
        elif role == "skelly":
            for ex, ey in (eye_l, eye_r):
                CanvasDraw.circle_outlined(canvas, cam, wp(ex, ey), 6.2 * sc, (24, 22, 34), outline_w=1.8)
                cv2.circle(canvas, px(ex + 1, ey), max(2, cam.scale(2.8 * sc)), rgb(255, 206, 54), -1, lineType=cv2.LINE_AA)
        else:
            pupil_scale = 1.0 + trip_mix * 0.65
            for ex, ey in (eye_l, eye_r):
                c_e = px(ex, ey)
                CanvasDraw.circle_outlined(canvas, cam, wp(ex, ey), 6.2 * sc, WHITE_BGR, outline_w=2.0)
                cv2.circle(canvas, c_e, max(2, cam.scale(3.5 * sc)), style.iris, -1, lineType=cv2.LINE_AA)
                cv2.circle(canvas, c_e, max(1, cam.scale(2.1 * pupil_scale * sc)), INK_BGR, -1, lineType=cv2.LINE_AA)
                cv2.circle(canvas, px(ex - 1.5, ey - 1.8), max(1, cam.scale(1.3 * sc)), WHITE_BGR, -1, lineType=cv2.LINE_AA)

        # Mouth
        mx, my = hr * 0.28, hr * 0.42
        if role == "skelly":
            CanvasDraw.poly_outlined(canvas, cam, [wp(mx - 10, my - 4), wp(mx + 12, my - 4), wp(mx + 10, my + 7), wp(mx - 8, my + 7)],
                                     WHITE_BGR, outline_w=2.0)
            for tx_k in (-4, 2, 8):
                cv2.line(canvas, px(mx + tx_k, my - 4), px(mx + tx_k, my + 7), INK_BGR, max(1, cam.scale(1.6)))
        elif mouth_open > 0.12:
            mr = max(2, cam.scale((3.5 + mouth_open * 5.0) * sc))
            cv2.ellipse(canvas, px(mx, my + 2), (mr, max(2, int(mr * 1.1))), 0, 0, 360, rgb(128, 32, 48), -1, lineType=cv2.LINE_AA)
            cv2.ellipse(canvas, px(mx, my + 2), (mr, max(2, int(mr * 1.1))), 0, 0, 360, INK_BGR, max(1, cam.scale(2.2)), lineType=cv2.LINE_AA)
        elif emotion in ("smug", "happy"):
            pts_m = np.array([px(mx - 8, my), px(mx, my + 4), px(mx + 10, my - 2)], dtype=np.int32)
            cv2.polylines(canvas, [pts_m], False, INK_BGR, max(2, cam.scale(2.6)), lineType=cv2.LINE_AA)
        elif emotion == "shocked":
            cv2.circle(canvas, px(mx, my + 3), max(3, cam.scale(6.2 * sc)), rgb(118, 28, 42), -1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, px(mx, my + 3), max(3, cam.scale(6.2 * sc)), INK_BGR, max(2, cam.scale(2.2)), lineType=cv2.LINE_AA)
        else:
            cv2.line(canvas, px(mx - 6, my + 1), px(mx + 6, my + 1), INK_BGR, max(2, cam.scale(2.4)), lineType=cv2.LINE_AA)

        # Barney's iconic Beatles walrus mustache!
        if role == "barney":
            stache = [wp(mx - 12, my - 1), wp(mx - 4, my - 7), wp(mx + 4, my - 7), wp(mx + 13, my - 1),
                      wp(mx + 9, my + 3), wp(mx, my - 1), wp(mx - 9, my + 3)]
            CanvasDraw.poly_outlined(canvas, cam, stache, style.hair, outline_w=2.0)

        # Front Beatles Mop-Top Fringe
        if role in ("jules", "barney"):
            bangs = [wp(-hr * 0.92, -hr * 0.36), wp(-hr * 0.4, -hr * 1.08), wp(hr * 0.65, -hr * 0.98),
                     wp(hr * 0.98, -hr * 0.36), wp(hr * 0.54, -hr * 0.48), wp(hr * 0.16, -hr * 0.34), wp(-hr * 0.3, -hr * 0.50)]
            CanvasDraw.poly_outlined(canvas, cam, bangs, style.hair, outline_w=2.4)

        # Round Lennon Wire-Frame Tinted Granny Glasses!
        if style.glasses_tint is not None:
            for ex, ey in (eye_l, eye_r):
                CanvasDraw.blend_ellipse(canvas, px(ex, ey), (cam.scale(8.8 * sc), cam.scale(8.8 * sc)), 0, style.glasses_tint, alpha=0.48)
                cv2.circle(canvas, px(ex, ey), max(3, cam.scale(8.8 * sc)), rgb(218, 178, 62), max(1, cam.scale(2.0)), lineType=cv2.LINE_AA)
            cv2.line(canvas, px(eye_l[0] + 8.5, eye_l[1]), px(eye_r[0] - 8.5, eye_r[1]), rgb(218, 178, 62), max(1, cam.scale(2.0)))

        # Ziggy's Beanie or Captain Bones' Rose-Crowned Uncle Sam Top Hat
        if role == "ziggy":
            beanie = [wp(-hr * 0.96, -hr * 0.3), wp(-hr * 0.8, -hr * 1.15), wp(0, -hr * 1.32), wp(hr * 0.8, -hr * 1.1), wp(hr * 0.92, -hr * 0.3)]
            b_col = rgb(138, 118, 86) if trip_mix < 0.3 else cosine_rainbow_bgr(t_sec * 0.5)
            CanvasDraw.poly_outlined(canvas, cam, beanie, b_col, outline_w=2.6)
            CanvasDraw.circle_outlined(canvas, cam, wp(0, -hr * 1.42), 6.2 * sc, rgb(255, 224, 58), outline_w=2.0)
        elif role == "skelly":
            # Starry Grateful Dead Top Hat + Blooming Roses!
            hat = [wp(-hr * 0.85, -hr * 0.72), wp(-hr * 0.75, -hr * 2.05), wp(hr * 0.75, -hr * 2.05), wp(hr * 0.85, -hr * 0.72)]
            CanvasDraw.poly_outlined(canvas, cam, hat, rgb(228, 48, 68), outline_w=2.6)
            CanvasDraw.poly_outlined(canvas, cam, [wp(-hr * 0.82, -hr * 1.15), wp(hr * 0.82, -hr * 1.15),
                                                   wp(hr * 0.85, -hr * 0.72), wp(-hr * 0.85, -hr * 0.72)], rgb(42, 86, 206), outline_w=2.2)
            CanvasDraw.poly_outlined(canvas, cam, [wp(-hr * 1.25, -hr * 0.76), wp(hr * 1.25, -hr * 0.76),
                                                   wp(hr * 1.25, -hr * 0.56), wp(-hr * 1.25, -hr * 0.56)], rgb(36, 38, 52), outline_w=2.4)
            CanvasDraw.draw_rose(canvas, cam, wp(hr * 0.48, -hr * 0.85), scale=0.68 * sc)

        # 4. Front leg
        if not seated:
            if role == "skelly":
                CanvasDraw.capsule_chain_cel(canvas, cam, [j["hip_front"], j["f_knee"], j["f_foot"]], [5.4 * sc, 4.6 * sc], style.skin)
            else:
                CanvasDraw.capsule_chain_cel(canvas, cam, [j["hip_front"], j["f_knee"], j["f_foot"]], [7.8 * sc, 6.8 * sc], pants_col)
            CanvasDraw.circle_outlined(canvas, cam, (j["f_foot"][0] + facing * 6 * sc, j["f_foot"][1] + 2 * sc), 7.8 * sc, shoe_col, outline_w=2.4)

        # 5. Front arm & held prop (Banjo / Sitar / Coffee Mug / Tambourine)
        CanvasDraw.capsule_chain_cel(canvas, cam, [j["sh_front"], j["f_elbow"], j["f_hand"]], [6.4 * sc, 5.6 * sc], coat_col)
        if prop == "banjo":
            bh = j["f_hand"]
            neck_end = (bh[0] + facing * 42 * sc, bh[1] - 28 * sc)
            CanvasDraw.capsule_cel(canvas, cam, bh, neck_end, 3.2 * sc, rgb(188, 128, 58), outline_w=2.0)
            CanvasDraw.circle_outlined(canvas, cam, (bh[0] - facing * 8 * sc, bh[1] + 4 * sc), 15.0 * sc, rgb(248, 224, 152), outline_w=2.6)
            CanvasDraw.circle_outlined(canvas, cam, (bh[0] - facing * 8 * sc, bh[1] + 4 * sc), 5.0 * sc, rgb(252, 82, 82), outline_w=1.6)
        elif prop == "coffee":
            hx, hy = j["f_hand"]
            CanvasDraw.poly_outlined(canvas, cam, [(hx - 8 * sc, hy - 12 * sc), (hx + 8 * sc, hy - 12 * sc),
                                                   (hx + 7 * sc, hy + 6 * sc), (hx - 7 * sc, hy + 6 * sc)], rgb(248, 242, 232), outline_w=2.2)
        CanvasDraw.circle_outlined(canvas, cam, j["f_hand"], 6.2 * sc, style.skin, outline_w=2.2)
        return j

    @staticmethod
    def draw_dancing_bear(
        canvas: np.ndarray, cam: Camera, center_w: Point2D, t_sec: float,
        body_col: ColorBGR, collar_col: ColorBGR, scale: float = 0.85, facing: int = 1,
        has_shades: bool = False, waving: bool = False, phase_off: float = 0.0,
    ) -> None:
        """Iconic Grateful Dead Dancing Bear with lively high-stepping march cycle!"""
        s = scale
        ph = t_sec * 7.8 + phase_off
        bounce = abs(math.sin(ph)) * 12.0 * s
        cx, cy = center_w[0], center_w[1] - bounce
        lean = math.sin(ph) * 0.14 * facing

        # Shadow
        CanvasDraw.blend_ellipse(canvas, cam.pt(center_w[0], center_w[1] + 48 * s),
                                 (max(6, cam.scale(24 * s)), max(3, cam.scale(6 * s))), 0, (24, 28, 34), alpha=0.22)

        # Marching IK-style bouncy legs (one kicked high, one planted!)
        leg_kick = math.sin(ph) * 26.0 * s
        leg_lift = max(0.0, math.sin(ph)) * 22.0 * s
        b_lift = max(0.0, -math.sin(ph)) * 22.0 * s
        CanvasDraw.capsule_cel(canvas, cam, (cx - 10 * s, cy + 20 * s), (cx - 16 * s - leg_kick * 0.5, cy + 44 * s - b_lift), 8.2 * s, shade_bgr(body_col, 0.82))
        CanvasDraw.capsule_cel(canvas, cam, (cx + 10 * s, cy + 20 * s), (cx + 16 * s + leg_kick * 0.6, cy + 44 * s - leg_lift), 8.4 * s, body_col)

        # Back paw
        CanvasDraw.capsule_cel(canvas, cam, (cx - 14 * s, cy - 6 * s), (cx - 30 * s, cy + 10 * s - math.sin(ph) * 14 * s), 7.0 * s, shade_bgr(body_col, 0.85))
        # Plump teddy torso
        CanvasDraw.circle_outlined(canvas, cam, (cx, cy + 6 * s), 23.0 * s, body_col, outline_w=2.8)
        # Jester-style fuzzy Grateful Dead collar
        for k in range(-2, 3):
            CanvasDraw.circle_outlined(canvas, cam, (cx + k * 7.2 * s, cy - 12 * s + abs(k) * 1.5 * s), 6.2 * s, collar_col, outline_w=1.8)

        # Bear head & big round ears
        hx, hy = rot_offset((cx, cy), 0, -26 * s, lean)
        for ex_s in (-16, 16):
            CanvasDraw.circle_outlined(canvas, cam, (hx + ex_s * s, hy - 14 * s), 8.2 * s, body_col, outline_w=2.4)
        CanvasDraw.circle_outlined(canvas, cam, (hx, hy), 19.5 * s, body_col, outline_w=2.8)

        # Joyful muzzle & big grin
        CanvasDraw.circle_outlined(canvas, cam, (hx + facing * 6 * s, hy + 4 * s), 8.2 * s, warm_rim_bgr(body_col, 1.22), outline_w=1.8)
        cv2.circle(canvas, cam.pt(hx + facing * 10 * s, hy + 1 * s), max(2, cam.scale(3.2 * s)), INK_BGR, -1)
        if has_shades:
            for sx_o in (-3, 8):
                CanvasDraw.circle_outlined(canvas, cam, (hx + facing * sx_o * s, hy - 5 * s), 5.2 * s, rgb(32, 26, 48), outline_bgr=rgb(245, 206, 58), outline_w=1.6)
        else:
            cv2.circle(canvas, cam.pt(hx - 2 * s * facing, hy - 4 * s), max(1, cam.scale(2.4 * s)), INK_BGR, -1)
            cv2.circle(canvas, cam.pt(hx + 8 * s * facing, hy - 4 * s), max(1, cam.scale(2.4 * s)), INK_BGR, -1)
        cv2.ellipse(canvas, cam.pt(hx + facing * 4 * s, hy + 6 * s), (max(3, cam.scale(7 * s)), max(2, cam.scale(5 * s))),
                    0, 10, 170, INK_BGR, max(1, cam.scale(2.2 * s)), lineType=cv2.LINE_AA)

        # Front paw (waving if tiny sugar-bowl cameo!)
        hand_y = cy - 26 * s + math.sin(t_sec * 16.0) * 6 * s if waving else cy + 8 * s + math.sin(ph) * 14 * s
        CanvasDraw.capsule_cel(canvas, cam, (cx + 12 * s, cy - 6 * s), (cx + 30 * s * facing, hand_y), 7.2 * s, body_col)

    @staticmethod
    def draw_decaf_meanie(
        canvas: np.ndarray, cam: Camera, center_w: Point2D, t_sec: float, reformed: float = 0.0, scale: float = 1.05
    ) -> None:
        """Beatles Blue Meanie homage -> turns tie-dye pink & gold and boogies when hit by Groove!"""
        s = scale
        cx, cy = center_w[0], center_w[1] - abs(math.sin(t_sec * 9.0)) * (18.0 if reformed > 0.5 else 6.0) * s
        body_col = lerp_bgr(rgb(36, 78, 212), cosine_rainbow_bgr(t_sec * 0.7), reformed)
        glove_col = rgb(252, 214, 48)

        CanvasDraw.blend_ellipse(canvas, cam.pt(center_w[0], center_w[1] + 54 * s), (cam.scale(34 * s), cam.scale(8 * s)), 0, (24, 28, 34), alpha=0.25)
        # Spiky furry ears
        for sgn in (-1, 1):
            ear = [(cx + sgn * 16 * s, cy - 28 * s), (cx + sgn * 36 * s, cy - 58 * s), (cx + sgn * 28 * s, cy - 18 * s)]
            CanvasDraw.poly_outlined(canvas, cam, ear, body_col, outline_w=2.8)
        # Round fluffy body + little striped spats legs
        for lx in (-14, 14):
            CanvasDraw.capsule_cel(canvas, cam, (cx + lx * s, cy + 28 * s), (cx + lx * s, cy + 50 * s), 7.5 * s, rgb(252, 206, 48))
        CanvasDraw.circle_outlined(canvas, cam, (cx, cy), 38.0 * s, body_col, outline_w=3.2)

        # Tiny purple bowler hat!
        CanvasDraw.poly_outlined(canvas, cam, [(cx - 22 * s, cy - 34 * s), (cx + 22 * s, cy - 34 * s),
                                               (cx + 16 * s, cy - 52 * s), (cx - 16 * s, cy - 52 * s)], rgb(124, 42, 168), outline_w=2.4)
        cv2.line(canvas, cam.pt(cx - 28 * s, cy - 34 * s), cam.pt(cx + 28 * s, cy - 34 * s), INK_BGR, max(2, cam.scale(4.2 * s)), lineType=cv2.LINE_AA)

        # Face (grumpy meanie vs blissed-out heart eyes!)
        for ex in (-12, 12):
            CanvasDraw.circle_outlined(canvas, cam, (cx + ex * s, cy - 10 * s), 7.5 * s, WHITE_BGR, outline_w=2.0)
            cv2.circle(canvas, cam.pt(cx + ex * s, cy - 10 * s), max(2, cam.scale(3.2 * s)), rgb(242, 42, 122) if reformed > 0.5 else INK_BGR, -1)
        if reformed > 0.5:
            cv2.ellipse(canvas, cam.pt(cx, cy + 8 * s), (cam.scale(14 * s), cam.scale(9 * s)), 0, 0, 180, rgb(255, 118, 186), -1, lineType=cv2.LINE_AA)
        else:
            CanvasDraw.poly_outlined(canvas, cam, [(cx - 18 * s, cy + 6 * s), (cx + 18 * s, cy + 6 * s),
                                                   (cx + 14 * s, cy + 18 * s), (cx - 14 * s, cy + 18 * s)], WHITE_BGR, outline_w=2.2)

        # Giant yellow Mickey-style Meanie gloves!
        for sgn in (-1, 1):
            wave_y = math.sin(t_sec * 11.0 + sgn) * (24.0 if reformed > 0.5 else 8.0) * s
            gx_p, gy_p = cx + sgn * 48 * s, cy - 6 * s + wave_y
            CanvasDraw.capsule_cel(canvas, cam, (cx + sgn * 28 * s, cy + 4 * s), (gx_p, gy_p), 5.5 * s, body_col)
            CanvasDraw.circle_outlined(canvas, cam, (gx_p, gy_p), 12.0 * s, glove_col, outline_w=2.6)

    @staticmethod
    def draw_terrapin(canvas: np.ndarray, cam: Camera, center_w: Point2D, t_sec: float, scale: float = 0.85) -> None:
        """Grateful Dead Terrapin Turtle with tiny sunglasses & tambourine!"""
        s = scale
        cx, cy = center_w[0], center_w[1] - abs(math.sin(t_sec * 6.5)) * 7.0 * s
        CanvasDraw.circle_outlined(canvas, cam, (cx - 10 * s, cy + 4 * s), 26.0 * s, rgb(64, 168, 78), outline_w=2.8)
        CanvasDraw.circle_outlined(canvas, cam, (cx - 10 * s, cy + 4 * s), 16.0 * s, rgb(238, 194, 58), outline_w=2.0)
        CanvasDraw.capsule_cel(canvas, cam, (cx + 8 * s, cy - 4 * s), (cx + 24 * s, cy - 22 * s), 8.0 * s, rgb(92, 198, 102))
        CanvasDraw.circle_outlined(canvas, cam, (cx + 28 * s, cy - 26 * s), 14.0 * s, rgb(104, 212, 114), outline_w=2.4)
        CanvasDraw.circle_outlined(canvas, cam, (cx + 32 * s, cy - 29 * s), 5.2 * s, rgb(32, 32, 44), outline_bgr=rgb(255, 224, 58), outline_w=1.8)
        # Tambourine!
        tb_x, tb_y = cx + 38 * s, cy + math.sin(t_sec * 18.0) * 8.0 * s
        CanvasDraw.circle_outlined(canvas, cam, (tb_x, tb_y), 11.0 * s, rgb(245, 198, 54), outline_w=2.4)
        CanvasDraw.circle_outlined(canvas, cam, (tb_x, tb_y), 7.5 * s, rgb(252, 242, 218), outline_w=1.6)

    @staticmethod
    def draw_flying_mug(canvas: np.ndarray, cam: Camera, center_w: Point2D, t_sec: float, scale: float = 1.0) -> None:
        """Living winged Coffee Mug ('Your Espresso Fairy!') buzzing around Pepperland."""
        cx, cy = center_w[0], center_w[1] + math.sin(t_sec * 6.0) * 12.0
        flap = math.sin(t_sec * 28.0) * 16.0 * scale
        for sgn in (-1, 1):
            wing = [(cx + sgn * 14 * scale, cy - 6 * scale), (cx + sgn * 42 * scale, cy - 22 * scale + flap),
                    (cx + sgn * 36 * scale, cy + 4 * scale + flap * 0.5)]
            CanvasDraw.poly_outlined(canvas, cam, wing, rgb(172, 238, 255), outline_w=2.0)
        CanvasDraw.poly_cel(
            canvas, cam, [(cx - 18 * scale, cy - 20 * scale), (cx + 18 * scale, cy - 20 * scale),
                          (cx + 15 * scale, cy + 20 * scale), (cx - 15 * scale, cy + 20 * scale)],
            rgb(252, 248, 238), shadow_world_pts=[(cx + 4 * scale, cy - 20 * scale), (cx + 18 * scale, cy - 20 * scale),
                                                  (cx + 15 * scale, cy + 20 * scale), (cx + 3 * scale, cy + 20 * scale)],
            outline_w=2.6,
        )
        # Tiny gold fairy crown + big cartoon eyes
        CanvasDraw.poly_outlined(canvas, cam, [(cx - 10 * scale, cy - 20 * scale), (cx - 12 * scale, cy - 32 * scale),
                                               (cx, cy - 24 * scale), (cx + 12 * scale, cy - 32 * scale), (cx + 10 * scale, cy - 20 * scale)],
                                 rgb(255, 214, 48), outline_w=2.0)
        for ex in (-6, 6):
            CanvasDraw.circle_outlined(canvas, cam, (cx + ex * scale, cy - 4 * scale), 4.8 * scale, WHITE_BGR, outline_w=1.8)
            cv2.circle(canvas, cam.pt(cx + ex * scale, cy - 4 * scale), max(1, cam.scale(2.0 * scale)), INK_BGR, -1)
        cv2.ellipse(canvas, cam.pt(cx, cy + 8 * scale), (cam.scale(6 * scale), cam.scale(4 * scale)), 0, 0, 180, INK_BGR, max(1, cam.scale(2.0)), lineType=cv2.LINE_AA)

    @staticmethod
    def draw_caterpillar(canvas: np.ndarray, cam: Camera, center_w: Point2D, t_sec: float, scale: float = 1.0) -> None:
        """Puff the Cosmic Caterpillar with 4 Lennon glasses & rainbow coffee-hookah smoke."""
        cx, cy = center_w
        for k in range(5):
            bx = cx + k * 24.0 * scale
            by = cy + math.sin(t_sec * 4.0 + k * 0.9) * 5.0 * scale
            col = cosine_rainbow_bgr(k * 0.18 + t_sec * 0.15)
            CanvasDraw.circle_outlined(canvas, cam, (bx, by), (20.0 - k * 1.5) * scale, col, outline_w=2.6)
        # Head + twin pairs of round Lennon glasses!
        hx, hy = cx - 18.0 * scale, cy - 18.0 * scale
        CanvasDraw.circle_outlined(canvas, cam, (hx, hy), 24.0 * scale, rgb(124, 218, 248), outline_w=2.8)
        for gy in (-6, 6):
            for gx in (-10, 4):
                CanvasDraw.circle_outlined(canvas, cam, (hx + gx * scale, hy + gy * scale), 5.8 * scale, rgb(252, 134, 224), outline_bgr=rgb(245, 206, 54), outline_w=1.8)
        # Golden teapot-hookah + rainbow smoke rings!
        CanvasDraw.circle_outlined(canvas, cam, (cx - 56 * scale, cy + 6 * scale), 14.0 * scale, rgb(245, 198, 52), outline_w=2.4)
        for r_i in range(3):
            ph = (t_sec * 0.8 + r_i * 0.33) % 1.0
            rx_s = cx - 58 * scale - ph * 34.0
            ry_s = cy - 18 * scale - ph * 68.0
            cv2.ellipse(canvas, cam.pt(rx_s, ry_s), (cam.scale(8 + ph * 16), cam.scale(4 + ph * 6)), 0, 0, 360,
                        cosine_rainbow_bgr(ph + r_i * 0.3), max(2, cam.scale(3.0)), lineType=cv2.LINE_AA)

    @staticmethod
    def draw_tea_dragon(
        canvas: np.ndarray, cam: Camera, center_w: Point2D, t_sec: float, cured: float = 0.0, scale: float = 1.0
    ) -> None:
        """Barnacle the Gentle Tea-Dragon: polka-dot dragon with butterfly wings & teapot snout!"""
        s = scale * lerp(1.0, 0.56, cured)
        cx, cy = center_w[0], center_w[1] + (1.0 - cured) * math.sin(t_sec * 3.0) * 6.0 - cured * abs(math.sin(t_sec * 9.0)) * 12.0
        wing_ang = math.sin(t_sec * (14.0 if cured > 0.5 else 4.0)) * 18.0
        # Butterfly wings
        for dy_w, col in ((-32, rgb(248, 128, 198)), (8, rgb(124, 232, 255))):
            CanvasDraw.blend_ellipse(canvas, cam.pt(cx + 42 * s, cy + dy_w * s + wing_ang * 0.3),
                                     (cam.scale(36 * s), cam.scale(20 * s)), 24, col, alpha=0.82)
            cv2.ellipse(canvas, cam.pt(cx + 42 * s, cy + dy_w * s + wing_ang * 0.3),
                        (cam.scale(36 * s), cam.scale(20 * s)), 24, 0, 360, INK_BGR, max(2, cam.scale(2.4)), lineType=cv2.LINE_AA)
        # Polka-dot dragon body & curling tail
        CanvasDraw.circle_outlined(canvas, cam, (cx, cy + 16 * s), 42.0 * s, rgb(66, 206, 124), outline_w=3.2)
        for dx, dy in ((-16, 10), (14, 22), (-4, 34)):
            CanvasDraw.circle_outlined(canvas, cam, (cx + dx * s, cy + dy * s), 7.5 * s, rgb(255, 224, 58), outline_w=1.8)
        # Head + brass teapot snout!
        hx, hy = cx - 28 * s, cy - 32 * s
        CanvasDraw.circle_outlined(canvas, cam, (hx, hy), 28.0 * s, rgb(84, 224, 138), outline_w=3.0)
        CanvasDraw.poly_outlined(canvas, cam, [(hx - 22 * s, hy - 2 * s), (hx - 48 * s, hy - 14 * s),
                                               (hx - 46 * s, hy - 2 * s), (hx - 20 * s, hy + 10 * s)], rgb(245, 198, 52), outline_w=2.4)
        # Expressive eyes (red sniffly vs joyful twinkling!)
        eye_col = rgb(248, 185, 185) if cured < 0.5 else WHITE_BGR
        CanvasDraw.circle_outlined(canvas, cam, (hx - 6 * s, hy - 8 * s), 7.5 * s, eye_col, outline_w=2.0)
        cv2.circle(canvas, cam.pt(hx - 8 * s, hy - 8 * s), max(2, cam.scale(3.2 * s)), INK_BGR, -1)


# ==============================================================================
# 6. PARTICLES, POP-ART SPEECH BUBBLES & STUDIO POST-PROCESSOR
# ==============================================================================

class ParticleSystem:
    """Manages musical notes, rainbow bubbles, fairy spores, roses, & fireworks."""

    def __init__(self) -> None:
        self.particles: List[Dict[str, Any]] = []
        self._last_spawn_t: float = -1.0

    def spawn_burst(self, kind: str, wx: float, wy: float, count: int = 14, speed: float = 180.0, t_sec: float = 0.0) -> None:
        for i in range(count):
            a = (i / max(1, count)) * 2.0 * math.pi + math.sin(t_sec + i) * 0.2
            spd = speed * (0.55 + 0.45 * ((i * 37) % 10) / 10.0)
            self.particles.append({
                "kind": kind, "x": wx, "y": wy,
                "vx": math.cos(a) * spd, "vy": math.sin(a) * spd - 45.0,
                "age": 0.0, "life": 1.1 + (i % 4) * 0.25,
                "col": cosine_rainbow_bgr(i / max(1, count) + t_sec * 0.3),
                "sz": 0.8 + (i % 3) * 0.25,
            })

    def update_ambient(self, t_sec: float, dt: float, mode: str) -> None:
        if mode in ("pepperland", "sea", "cave", "castle") and t_sec - self._last_spawn_t > 0.24:
            self._last_spawn_t = t_sec
            idx = int(t_sec * 4.1)
            kind = "note" if (idx % 3 == 0) else ("rose" if mode == "castle" and idx % 4 == 1 else "bubble")
            self.particles.append({
                "kind": kind,
                "x": 120.0 + ((idx * 173) % 1040),
                "y": 545.0 if kind == "bubble" else 480.0,
                "vx": math.sin(t_sec + idx) * 24.0,
                "vy": -65.0 - (idx % 4) * 18.0,
                "age": 0.0, "life": 3.4,
                "col": cosine_rainbow_bgr(idx * 0.17),
                "sz": 0.75 + (idx % 3) * 0.2,
            })

        alive = []
        for p in self.particles:
            p["age"] += dt
            if p["age"] < p["life"]:
                p["x"] += p["vx"] * dt
                p["y"] += p["vy"] * dt
                if p["kind"] == "firework":
                    p["vy"] += 150.0 * dt
                alive.append(p)
        self.particles = alive

    def draw(self, canvas: np.ndarray, cam: Camera) -> None:
        for p in self.particles:
            fade = clamp(1.0 - p["age"] / p["life"], 0.0, 1.0)
            k = p["kind"]
            if k == "note":
                CanvasDraw.draw_music_note(canvas, cam, (p["x"], p["y"]), scale=p["sz"], color=p["col"])
            elif k == "rose":
                CanvasDraw.draw_rose(canvas, cam, (p["x"], p["y"]), scale=p["sz"] * 0.75)
            elif k == "bubble":
                c = cam.pt(p["x"], p["y"])
                r = max(3, cam.scale(10 * p["sz"]))
                CanvasDraw.blend_ellipse(canvas, c, (r, r), 0, p["col"], alpha=0.38 * fade)
                cv2.circle(canvas, c, r, WHITE_BGR, max(1, cam.scale(1.6)), lineType=cv2.LINE_AA)
            else:
                c = cam.pt(p["x"], p["y"])
                r = max(2, cam.scale(6.5 * p["sz"] * fade + 2.0))
                CanvasDraw.blend_ellipse(canvas, c, (r, r), 0, p["col"], alpha=0.85 * fade)


class ComicOverlayRenderer:
    """PIL-stroked pop-art speech bubbles, comic callouts & Beatles/Dead wipes."""

    def __init__(self) -> None:
        self._font_cache: Dict[int, ImageFont.ImageFont] = {}

    def _get_font(self, size_px: int) -> ImageFont.ImageFont:
        size_px = max(12, int(size_px))
        if size_px not in self._font_cache:
            font: Optional[ImageFont.ImageFont] = None
            for path in FONT_CANDIDATES:
                if os.path.exists(path):
                    try:
                        font = ImageFont.truetype(path, size_px)
                        break
                    except Exception:
                        pass
            if font is None:
                try:
                    font = ImageFont.truetype("DejaVuSans-Bold.ttf", size_px)
                except Exception:
                    try:
                        font = ImageFont.load_default(size=size_px)
                    except TypeError:
                        font = ImageFont.load_default()
            self._font_cache[size_px] = font
        return self._font_cache[size_px]

    def _draw_pil_text(
        self, canvas: np.ndarray, cx_px: int, cy_px: int, lines: Sequence[str],
        font_px: int, text_bgr: ColorBGR, stroke_bgr: ColorBGR, stroke_w: int = 0, line_gap: int = 4,
    ) -> None:
        font = self._get_font(font_px)
        dummy = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
        sizes = []
        for ln in lines:
            bb = dummy.textbbox((0, 0), ln, font=font)
            sizes.append((bb[2] - bb[0], bb[3] - bb[1], bb[0], bb[1]))
        max_w = max(s[0] for s in sizes)
        line_h = max(s[1] for s in sizes) + line_gap
        total_h = line_h * len(lines) - line_gap
        pad = max(8, stroke_w + 6)
        bw, bh = max_w + pad * 2, total_h + pad * 2

        img = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
        drw = ImageDraw.Draw(img)
        fill_rgba = (text_bgr[2], text_bgr[1], text_bgr[0], 255)
        strk_rgba = (stroke_bgr[2], stroke_bgr[1], stroke_bgr[0], 255)
        cur_y = pad
        for idx, ln in enumerate(lines):
            w_l, _, ox, oy = sizes[idx]
            x_pos = pad + (max_w - w_l) // 2 - ox
            drw.text(
                (x_pos, cur_y - oy), ln, font=font, fill=fill_rgba,
                stroke_width=stroke_w, stroke_fill=strk_rgba if stroke_w > 0 else None,
            )
            cur_y += line_h

        arr = np.array(img)
        x0, y0 = cx_px - bw // 2, cy_px - bh // 2
        h_px, w_px = canvas.shape[:2]
        x1, y1 = max(0, x0), max(0, y0)
        x2, y2 = min(w_px, x0 + bw), min(h_px, y0 + bh)
        if x2 > x1 and y2 > y1:
            sub = arr[(y1 - y0):(y2 - y0), (x1 - x0):(x2 - x0)]
            a_m = sub[:, :, 3:4].astype(np.float32) / 255.0
            rgb_p = sub[:, :, :3][:, :, ::-1].astype(np.float32)
            dst = canvas[y1:y2, x1:x2].astype(np.float32)
            canvas[y1:y2, x1:x2] = np.clip(rgb_p * a_m + dst * (1.0 - a_m), 0, 255).astype(np.uint8)

    def draw_speech_bubble(
        self, canvas: np.ndarray, cam: Camera, text: str, speaker_w: Point2D, box_w: Point2D,
        style: str = "normal", max_chars: int = 32,
    ) -> None:
        if not text:
            return
        words = text.split(" ")
        lines, cur = [], ""
        for w in words:
            if len(cur) + len(w) + 1 <= max_chars:
                cur = (cur + " " + w).strip()
            else:
                if cur:
                    lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)

        font_px = max(14, int(round(20.0 * cam.ss * (1.08 if style == "shout" else 1.0))))
        font = self._get_font(font_px)
        dummy = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
        sizes = [dummy.textbbox((0, 0), ln, font=font) for ln in lines]
        tw = max(b[2] - b[0] for b in sizes)
        lh = max(b[3] - b[1] for b in sizes) + max(5, int(6 * cam.ss))
        bw_px = tw + int(42 * cam.ss)
        bh_px = lh * len(lines) + int(28 * cam.ss)

        # Anchor cleanly inside canvas bounds
        h_px, w_px = canvas.shape[:2]
        bc_px = cam.pt(*box_w)
        cx_px = int(clamp(bc_px[0], bw_px // 2 + 16, w_px - bw_px // 2 - 16))
        cy_px = int(clamp(bc_px[1], bh_px // 2 + 16, h_px - bh_px // 2 - 20))
        x0, y0 = cx_px - bw_px // 2, cy_px - bh_px // 2
        x1, y1 = cx_px + bw_px // 2, cy_px + bh_px // 2

        bg_col = rgb(255, 224, 62) if style == "shout" else (rgb(252, 232, 248) if style == "fairy" else rgb(252, 250, 244))
        tail_target = cam.pt(*speaker_w)
        tx = int(clamp(tail_target[0], 18, w_px - 18))
        ty = int(clamp(tail_target[1], 18, h_px - 18))
        bx_t = int(clamp(tx, x0 + int(24 * cam.ss), x1 - int(24 * cam.ss)))
        by_t = y1 - 2 if ty >= cy_px else y0 + 2
        tail_np = np.array([[bx_t - int(11 * cam.ss), by_t], [tx, ty], [bx_t + int(11 * cam.ss), by_t]], dtype=np.int32)

        if style == "shout":
            pts = []
            for i in range(18):
                a = i * (2 * math.pi / 18)
                rx = (bw_px * 0.54) * (1.14 if i % 2 == 0 else 0.94)
                ry = (bh_px * 0.58) * (1.18 if i % 2 == 0 else 0.94)
                pts.append([int(cx_px + math.cos(a) * rx), int(cy_px + math.sin(a) * ry)])
            box_np = np.array(pts, dtype=np.int32)
        else:
            r = int(14 * cam.ss)
            cr = catmull_rom_chain([
                (x0 + r, y0), (x1 - r, y0), (x1, y0 + r), (x1, y1 - r),
                (x1 - r, y1), (x0 + r, y1), (x0, y1 - r), (x0, y0 + r),
            ], 3, True)
            box_np = np.array([[int(px), int(py)] for px, py in cr], dtype=np.int32)

        off = max(3, int(4 * cam.ss))
        cv2.fillPoly(canvas, [box_np + off], (24, 22, 32), lineType=cv2.LINE_AA)
        cv2.fillPoly(canvas, [tail_np + off], (24, 22, 32), lineType=cv2.LINE_AA)
        cv2.fillPoly(canvas, [tail_np], bg_col, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [tail_np], True, INK_BGR, max(2, int(2.6 * cam.ss)), lineType=cv2.LINE_AA)
        cv2.fillPoly(canvas, [box_np], bg_col, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [box_np], True, INK_BGR, max(2, int(2.6 * cam.ss)), lineType=cv2.LINE_AA)
        cv2.fillPoly(canvas, [tail_np], bg_col, lineType=cv2.LINE_AA)

        self._draw_pil_text(canvas, cx_px, cy_px, lines, font_px, INK_BGR, WHITE_BGR, stroke_w=0, line_gap=max(4, int(5 * cam.ss)))

    def draw_comic_callout(
        self, canvas: np.ndarray, cam: Camera, world_pt: Point2D, text: str,
        bg_bgr: ColorBGR = rgb(255, 224, 62), scale: float = 1.0,
    ) -> None:
        px, py = cam.pt(*world_pt)
        spikes = 12
        r_ox, r_oy = cam.scale(78 * scale), cam.scale(44 * scale)
        r_ix, r_iy = cam.scale(52 * scale), cam.scale(28 * scale)
        pts_np = np.array([
            [int(px + math.cos(i * math.pi / spikes) * (r_ox if i % 2 == 0 else r_ix)),
             int(py + math.sin(i * math.pi / spikes) * (r_oy if i % 2 == 0 else r_iy))]
            for i in range(spikes * 2)
        ], dtype=np.int32)
        cv2.fillPoly(canvas, [pts_np + cam.scale(4)], (24, 22, 30), lineType=cv2.LINE_AA)
        cv2.fillPoly(canvas, [pts_np], bg_bgr, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [pts_np], True, INK_BGR, max(2, cam.scale(3.4)), lineType=cv2.LINE_AA)
        fsize = max(14, int(round(30 * scale * cam.zoom * cam.ss)))
        self._draw_pil_text(canvas, px, py, [text], fsize, INK_BGR, WHITE_BGR, stroke_w=max(2, int(fsize * 0.13)))

    def draw_act_banner(self, canvas: np.ndarray, cam: Camera, title: str, subtitle: str) -> None:
        h_px, w_px = canvas.shape[:2]
        bar_h = int(78 * cam.ss)
        CanvasDraw.blend_poly(canvas, np.array([[0, 0], [w_px, 0], [w_px, bar_h], [0, bar_h]], dtype=np.int32), (24, 20, 38), alpha=0.84)
        cv2.line(canvas, (0, bar_h), (w_px, bar_h), rgb(255, 214, 58), max(2, int(3 * cam.ss)))
        self._draw_pil_text(canvas, w_px // 2, int(26 * cam.ss), [title], max(14, int(24 * cam.ss)), rgb(255, 224, 62), INK_BGR, stroke_w=2)
        self._draw_pil_text(canvas, w_px // 2, int(56 * cam.ss), [subtitle], max(11, int(15 * cam.ss)), WHITE_BGR, INK_BGR, stroke_w=1)


class StudioPostProcessor:
    """Quarter-res warm bloom, RGB chromatic split & pre-baked vignette."""

    def __init__(self, width: int, height: int) -> None:
        self.w = width
        self.h = height
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        nx = (xx - width * 0.5) / (width * 0.5)
        ny = (yy - height * 0.5) / (height * 0.5)
        vig = np.clip(1.0 - 0.14 * (nx * nx + ny * ny), 0.80, 1.0)
        vw = np.dstack([vig * 0.98, vig * 1.01, vig * 1.04])
        self._vw_u8 = np.ascontiguousarray(np.clip(vw * 220.0, 0, 255).astype(np.uint8))

    def process(self, img_bgr: np.ndarray, chroma_shift: int = 0, bloom_gain: float = 0.52) -> np.ndarray:
        if chroma_shift >= 1:
            s = min(int(chroma_shift), self.w // 4)
            shifted = img_bgr.copy()
            shifted[:, s:, 2] = img_bgr[:, :-s, 2]
            shifted[:, :-s, 0] = img_bgr[:, s:, 0]
            img_bgr = shifted

        if bloom_gain > 0.01:
            small = cv2.resize(img_bgr, (max(16, self.w // 4), max(16, self.h // 4)), interpolation=cv2.INTER_LINEAR)
            bright = cv2.subtract(small, (200, 200, 200, 0))
            blur = cv2.GaussianBlur(bright, (13, 13), 4.5)
            blur = cv2.convertScaleAbs(blur, alpha=bloom_gain)
            glow = cv2.resize(blur, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            out = cv2.add(img_bgr, glow)
        else:
            out = img_bgr
        return cv2.multiply(out, self._vw_u8, scale=1.0 / 220.0)


# ==============================================================================
# 7. 48 KHZ STEREO 6-MOVEMENT PSYCHEDELIC SOUNDTRACK & FOLEY SYNTHESIZER
# ==============================================================================

class PsychedelicAudioSynth:
    """Synthesizes a 240s multi-movement Beatles/Grateful Dead stereo soundtrack & SFX."""

    def __init__(self, sr: int = AUDIO_SAMPLE_RATE, bpm: float = MUSIC_BPM) -> None:
        self.sr = sr
        self.bpm = bpm

    def _env_ad(self, n: int, att: float, dec: float) -> np.ndarray:
        t = np.arange(n, dtype=np.float32) / self.sr
        return np.clip(t / max(1e-4, att), 0.0, 1.0) * np.exp(-t / max(1e-4, dec))

    def _add(self, buf: np.ndarray, t0: float, sig_l: np.ndarray, sig_r: Optional[np.ndarray] = None) -> None:
        if sig_r is None:
            sig_r = sig_l
        i0 = int(round(t0 * self.sr))
        if i0 >= buf.shape[0] or i0 < 0:
            return
        i1 = min(buf.shape[0], i0 + len(sig_l))
        n = i1 - i0
        if n > 0:
            buf[i0:i1, 0] += sig_l[:n]
            buf[i0:i1, 1] += sig_r[:n]

    def _tone_note(self, freq: float, dur: float, mode: str = "organ", amp: float = 0.14) -> np.ndarray:
        n = int(dur * self.sr)
        t = np.arange(n, dtype=np.float32) / self.sr
        if mode == "sitar":
            # Buzzing sitar harmonics + subtle pitch bend!
            bend = 1.0 + 0.025 * np.sin(2.0 * math.pi * 5.0 * t) * np.exp(-t * 3.0)
            p = 2.0 * math.pi * np.cumsum(freq * bend) / self.sr
            sig = np.sin(p) * 0.45 + np.sin(2 * p) * 0.30 + np.sin(3 * p) * 0.20 + np.sin(5 * p) * 0.14
            return sig * self._env_ad(n, 0.008, dur * 0.55) * amp
        elif mode == "bass":
            sig = np.sin(2 * math.pi * freq * t) * 0.72 + np.sin(4 * math.pi * freq * t) * 0.24
            return sig * self._env_ad(n, 0.006, dur * 0.65) * amp
        elif mode == "clav":
            # Funky Dead Mu-Tron envelope-filtered synth pluck
            sig = np.tanh((np.sin(2 * math.pi * freq * t) + 0.5 * np.sin(4 * math.pi * freq * t) + 0.3 * np.sin(6 * math.pi * freq * t)) * 1.4)
            return sig * self._env_ad(n, 0.004, 0.11) * amp
        else:
            # Warm Beatles Hammond/Rhodes chord tone
            sig = np.sin(2 * math.pi * freq * t) * 0.65 + np.sin(4 * math.pi * freq * t) * 0.22 + np.sin(6 * math.pi * freq * t) * 0.09
            return sig * self._env_ad(n, 0.018, dur * 0.8) * amp

    def build_wav(self, duration_s: float, out_wav: str) -> str:
        total = int(round(duration_s * self.sr))
        buf = np.zeros((total, 2), dtype=np.float32)

        # Pre-render fast drum primitives
        n_kick = int(0.16 * self.sr)
        tk = np.arange(n_kick, dtype=np.float32) / self.sr
        kick = np.sin(2 * math.pi * np.cumsum(44.0 + 95.0 * np.exp(-tk * 34.0)) / self.sr) * self._env_ad(n_kick, 0.002, 0.07) * 0.24

        rng = np.random.RandomState(42)
        n_sn = int(0.12 * self.sr)
        snare = (rng.randn(n_sn).astype(np.float32) * 0.65 + np.sin(2 * math.pi * 190 * np.arange(n_sn) / self.sr) * 0.35) * self._env_ad(n_sn, 0.002, 0.04) * 0.13

        n_hat = int(0.045 * self.sr)
        hihat = rng.randn(n_hat).astype(np.float32) * self._env_ad(n_hat, 0.001, 0.012) * 0.045

        # Pre-cache common bass/melody notes so 240s renders in <0.4 seconds!
        note_cache: Dict[Tuple[float, str], np.ndarray] = {}
        def get_note(f: float, d: float, m: str, a: float) -> np.ndarray:
            key = (round(f, 1), m)
            if key not in note_cache:
                note_cache[key] = self._tone_note(f, d, m, a)
            return note_cache[key]

        eighth = (60.0 / self.bpm) * 0.5
        # Scale melodies (D Mixolydian / Grateful Dead jam scale & Beatles pop intervals!)
        scale_pop = (146.83, 164.81, 185.00, 196.00, 220.00, 246.94, 261.63, 293.66)
        bass_walk = (73.42, 92.50, 110.00, 130.81, 110.00, 98.00, 92.50, 82.41)

        t, step = 0.0, 0
        while t < duration_s - 0.15:
            sub = step % 8
            bar = step // 8

            # ACT I (0-32s): Quiet morning café waltz & clock ticks
            if t < 31.8:
                if sub % 4 == 0:
                    # Café wall clock tick-tock
                    clk = hihat * 0.8
                    self._add(buf, t, clk * (1.2 if sub == 0 else 0.7))
                if sub in (0, 3, 6) and t < 26.0:
                    bf = bass_walk[(bar + sub) % 4]
                    self._add(buf, t, get_note(bf, 0.35, "bass", 0.10))
                if sub == 0 and t < 26.0:
                    ch = get_note(scale_pop[(bar * 2) % 5] * 2.0, 0.65, "organ", 0.06)
                    self._add(buf, t, ch, ch * 0.85)

            # ACT II (32-72s): Sunny Beatles Pepperland Baroque Pop!
            elif t < 72.0:
                if sub % 2 == 0:
                    self._add(buf, t, kick if sub in (0, 4) else snare)
                self._add(buf, t, hihat)
                bf = bass_walk[step % len(bass_walk)]
                self._add(buf, t, get_note(bf, 0.25, "bass", 0.18))
                mel_idx = (step * 2 + bar) % len(scale_pop)
                pan = 0.3 * math.sin(step * 0.7)
                mel = get_note(scale_pop[mel_idx] * 2.0, 0.24, "organ", 0.10)
                self._add(buf, t, mel * (1.0 - pan * 0.3), mel * (1.0 + pan * 0.3))

            # ACT III (72-115s): Grateful Dead Envelope-Filter Jam!
            elif t < 115.0:
                if sub in (0, 3, 4):
                    self._add(buf, t, kick)
                if sub in (2, 6):
                    self._add(buf, t, snare)
                self._add(buf, t, hihat * 1.15)
                bf = bass_walk[(step + bar) % len(bass_walk)] * (1.0 if step % 16 < 8 else 1.122)
                self._add(buf, t, get_note(bf, 0.24, "bass", 0.19))
                if sub % 2 == 1:
                    cl = get_note(scale_pop[(step + 3) % len(scale_pop)] * 1.5, 0.18, "clav", 0.13)
                    self._add(buf, t, cl * 0.8, cl)

            # ACT IV (115-158s): Sitar Crystal Cave & Zero-G Boogie!
            elif t < 158.0:
                if sub in (0, 4):
                    self._add(buf, t, kick * 0.9)
                if sub in (1, 3, 5, 7):
                    self._add(buf, t, hihat * 1.3)
                if sub == 0:
                    dr = get_note(73.42, 0.95, "sitar", 0.13)
                    self._add(buf, t, dr, dr * 0.9)
                sit = get_note(scale_pop[(step * 3 + bar) % len(scale_pop)] * 2.0, 0.35, "sitar", 0.11)
                p = 0.5 * math.sin(t * 1.4)
                self._add(buf, t, sit * (1.0 - p * 0.4), sit * (1.0 + p * 0.4))

            # ACT V (158-202s): Grand Sugar-Castle Celebration Anthem!
            elif t < 202.0:
                if sub % 2 == 0:
                    self._add(buf, t, kick if sub in (0, 4) else snare * 1.15)
                self._add(buf, t, hihat)
                bf = bass_walk[step % len(bass_walk)] * 1.122
                self._add(buf, t, get_note(bf, 0.25, "bass", 0.20))
                if sub in (0, 2, 5):
                    org = get_note(scale_pop[(bar + sub) % len(scale_pop)] * 2.0, 0.38, "organ", 0.12)
                    self._add(buf, t, org, org)

            # ACT VI (202-240s): Return to Quiet Sunset Café + Playful Wink Outro!
            else:
                if t < 228.0:
                    if sub % 4 == 0:
                        self._add(buf, t, hihat * 0.75)
                    if sub == 0:
                        ch = get_note(scale_pop[bar % 4] * 1.5, 0.55, "organ", 0.05)
                        self._add(buf, t, ch, ch)
                elif t >= 230.5:
                    if sub % 2 == 0:
                        self._add(buf, t, kick * 0.85 if sub in (0, 4) else snare * 0.85)
                    mel = get_note(scale_pop[step % len(scale_pop)] * 2.0, 0.24, "organ", 0.10)
                    self._add(buf, t, mel, mel)

            t += eighth
            step += 1

        # 2. Frame-Synced Stereo Comedy & Fairy-Tale Foley SFX
        def sfx_plop(ts: float) -> None:
            n = int(0.16 * self.sr)
            tt = np.arange(n, dtype=np.float32) / self.sr
            s = np.sin(2 * math.pi * np.cumsum(210.0 + 420.0 * np.exp(-tt * 38.0)) / self.sr) * self._env_ad(n, 0.002, 0.04) * 0.42
            self._add(buf, ts, s, s)

        def sfx_shimmer_swell(ts: float, dur: float = 4.0) -> None:
            n = int(dur * self.sr)
            tt = np.arange(n, dtype=np.float32) / self.sr
            sweep = np.sin(2 * math.pi * np.cumsum(220.0 + 780.0 * (tt / dur) ** 2) / self.sr)
            sparkle = np.sin(2 * math.pi * 1320.0 * tt) * 0.35 + np.sin(2 * math.pi * 1760.0 * tt) * 0.25
            env = np.clip(tt / (dur * 0.75), 0.0, 1.0) * np.clip((dur - tt) / 0.25, 0.0, 1.0)
            sig = (sweep * 0.5 + sparkle * 0.4) * env * 0.26
            self._add(buf, ts, sig, sig * 0.85)

        def sfx_boing(ts: float) -> None:
            n = int(0.45 * self.sr)
            tt = np.arange(n, dtype=np.float32) / self.sr
            f = 240.0 + 360.0 * (1.0 - np.exp(-tt * 14.0)) + 48.0 * np.sin(2 * math.pi * 24.0 * tt) * np.exp(-tt * 4.0)
            s = np.sin(2 * math.pi * np.cumsum(f) / self.sr) * self._env_ad(n, 0.005, 0.16) * 0.34
            self._add(buf, ts, s, s)

        def sfx_sub_horn(ts: float) -> None:
            n = int(0.75 * self.sr)
            tt = np.arange(n, dtype=np.float32) / self.sr
            s = (np.sin(2 * math.pi * 146.8 * tt) * 0.6 + np.sin(2 * math.pi * 220.0 * tt) * 0.4) * self._env_ad(n, 0.04, 0.35) * 0.38
            self._add(buf, ts, s, s)

        def sfx_chord_blast(ts: float) -> None:
            n = int(0.85 * self.sr)
            tt = np.arange(n, dtype=np.float32) / self.sr
            s = sum(np.sin(2 * math.pi * f * tt) for f in (293.66, 369.99, 440.0, 587.33)) * 0.22 * self._env_ad(n, 0.006, 0.26)
            thump = np.sin(2 * math.pi * np.cumsum(160 * np.exp(-tt * 12) + 48) / self.sr) * self._env_ad(n, 0.002, 0.18) * 0.45
            self._add(buf, ts, np.tanh(s + thump) * 0.55)

        def sfx_chime_ding(ts: float) -> None:
            n = int(0.65 * self.sr)
            sig = np.zeros(n, dtype=np.float32)
            for idx, f in enumerate((1046.5, 1318.5, 1568.0, 2093.0)):
                off = int(idx * 0.04 * self.sr)
                m = n - off
                if m > 0:
                    tt = np.arange(m, dtype=np.float32) / self.sr
                    sig[off:] += np.sin(2 * math.pi * f * tt) * self._env_ad(m, 0.003, 0.22) * 0.32
            self._add(buf, ts, sig, sig)

        def sfx_firework(ts: float) -> None:
            n = int(0.45 * self.sr)
            tt = np.arange(n, dtype=np.float32) / self.sr
            pop = np.sin(2 * math.pi * np.cumsum(380 * np.exp(-tt * 28) + 60) / self.sr) * self._env_ad(n, 0.002, 0.08) * 0.38
            crackle = rng.randn(n).astype(np.float32) * self._env_ad(n, 0.005, 0.14) * 0.22
            self._add(buf, ts, pop + crackle, (pop + crackle) * 0.9)

        sfx_plop(20.6)
        sfx_shimmer_swell(27.5, 4.5)
        sfx_boing(32.2)
        sfx_boing(50.2)
        sfx_sub_horn(72.2)
        sfx_chord_blast(98.5)
        sfx_chime_ding(115.2)
        sfx_boing(145.5)
        sfx_firework(179.8)
        sfx_chime_ding(180.2)
        for ft in (186.0, 189.5, 193.0, 197.0):
            sfx_firework(ft)
        sfx_chime_ding(225.2)

        buf = np.tanh(np.nan_to_num(buf, nan=0.0, posinf=0.0, neginf=0.0) * 0.90) * 0.90
        pcm = np.clip(buf * 32767.0, -32767, 32767).astype(np.int16)
        with wave.open(out_wav, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(self.sr)
            wf.writeframes(pcm.tobytes())
        return out_wav


# ==============================================================================
# 8. 4-MINUTE CHOREOGRAPHY DIRECTOR (ACTS I – VI)
# ==============================================================================

class FairyTaleDirector:
    """Evaluates characters, backgrounds, particles, camera & comedy dialogue at time t."""

    def __init__(self, world: PsychedelicWorldRenderer, particles: ParticleSystem, overlay: ComicOverlayRenderer) -> None:
        self.world = world
        self.particles = particles
        self.overlay = overlay
        self._triggered_bursts: set[str] = set()

    @staticmethod
    def _walk_pose(hx: float, gy: float, phase: float, facing: int = 1, speed: float = 1.0, scale: float = 1.0) -> Dict[str, Any]:
        s = scale
        stride, lift = 42.0 * speed * s, 24.0 * speed * s

        def fp(p: float) -> Point2D:
            p = p % (2 * math.pi)
            if p < math.pi:
                u = p / math.pi
                return (hx + facing * lerp(stride * 0.8, -stride * 0.8, u), gy - 4 * s)
            u = (p - math.pi) / math.pi
            return (hx + facing * lerp(-stride * 0.8, stride * 0.8, smoothstep(u)), gy - 4 * s - math.sin(u * math.pi) * lift)

        arm = math.sin(phase) * 28.0 * speed * s
        return {
            "ground_y": gy, "spine_lean": 0.16 * speed, "head_tilt": math.sin(phase * 2) * 0.06,
            "f_foot": fp(phase), "b_foot": fp(phase + math.pi),
            "f_hand": (hx - facing * arm + facing * 10 * s, gy - 88 * s),
            "b_hand": (hx + facing * arm + facing * 10 * s, gy - 90 * s),
        }

    @staticmethod
    def _stand_pose(hx: float, gy: float, facing: int = 1, scale: float = 1.0, f_off: Point2D = (24, -22), b_off: Point2D = (-16, -20), bob: float = 0.0) -> Dict[str, Any]:
        s = scale
        hip_y = gy - 72.0 * s + bob
        return {
            "ground_y": gy, "spine_lean": 0.04 * math.sin(bob * 0.2), "head_tilt": 0.0,
            "f_foot": (hx + facing * 16 * s, gy - 4 * s), "b_foot": (hx - facing * 16 * s, gy - 4 * s),
            "f_hand": (hx + facing * f_off[0] * s, hip_y + f_off[1] * s),
            "b_hand": (hx + facing * b_off[0] * s, hip_y + b_off[1] * s),
        }

    def render_scene(self, canvas: np.ndarray, cam: Camera, t: float, dt: float, is_hitstop: bool = False) -> Dict[str, Any]:
        meta: Dict[str, Any] = {"chroma_shift": 0, "bloom_gain": 0.45}
        blink_j = (t % 3.7) < 0.13
        blink_b = ((t + 1.2) % 4.1) < 0.13
        blink_z = ((t + 2.5) % 3.3) < 0.13

        # ----------------------------------------------------------------------
        # ACT I (0s – 32s): NORMAL MORNING COFFEE SHOP -> DROP LSD -> WORLD MELTS!
        # ----------------------------------------------------------------------
        if t < 32.0:
            cam.configure(640.0, 360.0, 1.0 + 0.06 * smoothstep(seg_t(t, 24.0, 32.0)), math.sin(t * 2.5) * 2.5 * seg_t(t, 27.0, 32.0),
                          3.5 * seg_t(t, 28.5, 32.0), t)
            clock_melt = smoothstep(seg_t(t, 26.0, 31.0))
            self.world.draw_cafe_scene(canvas, cam, t, sunset=False, clock_melt=clock_melt)

            trip = smoothstep(seg_t(t, 25.0, 32.0))
            # Seated characters at the booth
            j_open = abs(math.sin(t * 10.5)) * 0.8 if (5.5 <= t <= 9.5 or 23.0 <= t <= 26.0) else 0.0
            b_open = abs(math.sin(t * 11.2)) * 0.8 if (1.0 <= t <= 5.0 or 15.5 <= t <= 19.5 or 26.5 <= t <= 31.5) else 0.0
            z_open = abs(math.sin(t * 9.8)) * 0.8 if (10.5 <= t <= 15.0) else 0.0

            em = "shocked" if t >= 26.5 else ("smug" if t >= 22.5 else "neutral")
            j_pose = self._stand_pose(385.0, 565.0, facing=1, f_off=(42, -16), b_off=(18, -10))
            b_pose = self._stand_pose(895.0, 565.0, facing=-1, f_off=(38, -18), b_off=(15, -10))
            z_pose = self._stand_pose(485.0, 565.0, facing=1, f_off=(36, -24 if 15.5 <= t <= 20.5 else -12), b_off=(-12, -10))

            CastRenderer.draw_human_or_skelly(canvas, cam, (385.0, 488.0), j_pose, HUMAN_STYLES["jules"], facing=1, trip_mix=trip * 0.35, emotion=em, mouth_open=j_open, blink=blink_j, seated=True, t_sec=t)
            CastRenderer.draw_human_or_skelly(canvas, cam, (485.0, 492.0), z_pose, HUMAN_STYLES["ziggy"], facing=1, trip_mix=trip * 0.35, emotion=em, mouth_open=z_open, blink=blink_z, seated=True, t_sec=t)
            CastRenderer.draw_human_or_skelly(canvas, cam, (895.0, 488.0), b_pose, HUMAN_STYLES["barney"], facing=-1, trip_mix=trip * 0.35, emotion=em, mouth_open=b_open, blink=blink_b, seated=True, t_sec=t)

            drop_p = (t - 20.0) / 0.85 if 20.0 <= t <= 20.85 else -1.0
            self.world.draw_cafe_table_and_props(canvas, cam, t, drop_sugar_prog=drop_p)

            if 20.6 <= t <= 22.4:
                self.overlay.draw_comic_callout(canvas, cam, (505.0, 415.0), "*PLOP!*", bg_bgr=rgb(112, 234, 255), scale=0.82)

            if t >= 27.2:
                melt_amt = smoothstep(seg_t(t, 27.2, 32.0))
                self.world.apply_melt_warp(canvas, melt_amt, t)
                meta["chroma_shift"] = int(melt_amt * 7)
                meta["bloom_gain"] = 0.4 + melt_amt * 0.5

            if t < 3.5:
                self.overlay.draw_act_banner(canvas, cam, "ACT I: A TOTALLY NORMAL TUESDAY COFFEE", "The Daily Grind Café — 9:00 AM")
            if 1.0 <= t <= 5.0:
                self.overlay.draw_speech_bubble(canvas, cam, "Nothing cures a grim Tuesday like lukewarm $2 drip coffee.", (875, 405), (840, 245))
            elif 5.5 <= t <= 9.5:
                self.overlay.draw_speech_bubble(canvas, cam, "Look at the clock, man. Nine AM and my soul already clocked out.", (395, 405), (360, 240))
            elif 10.5 <= t <= 15.0:
                self.overlay.draw_speech_bubble(canvas, cam, "Hey, the barista left this tin: 'Cosmic Fairy Sugar — 1 Drop Max'.", (495, 410), (580, 235))
            elif 15.5 <= t <= 19.5:
                self.overlay.draw_speech_bubble(canvas, cam, "Eh, how strong can one tiny rainbow sugar cube be? Drop it in!", (875, 405), (820, 245))
            elif 23.0 <= t <= 26.2:
                self.overlay.draw_speech_bubble(canvas, cam, "Hmm... tastes like cinnamon, sunshine, and... 1968?", (395, 405), (380, 245))
            elif 26.5 <= t <= 31.6:
                self.overlay.draw_speech_bubble(canvas, cam, "Uhh guys... did the wall clock just melt and wink at me?!", (875, 405), (810, 235), style="shout")

        # ----------------------------------------------------------------------
        # ACT II (32s – 72s): SUNNY PEPPERLAND MEADOWS + DANCING BEARS PARADE!
        # ----------------------------------------------------------------------
        elif t < 72.0:
            lt = t - 32.0
            cam.configure(640.0 + math.sin(lt * 0.4) * 28.0, 360.0, 1.02 + math.sin(lt * 1.2) * 0.03, math.sin(lt * 0.8) * 1.5, 0.0, t)
            self.world.draw_pepperland_meadow(canvas, cam, t)
            if not is_hitstop:
                self.particles.update_ambient(t, dt, "pepperland")

            # Hopping café table walks off after 48s!
            if lt < 18.0:
                tx = 640.0 if lt < 12.0 else lerp(640.0, 1520.0, ease_in_cubic((lt - 12.0) / 6.0))
                self.world.draw_cafe_table_and_props(canvas, cam, t, cx=tx, top_y=462.0 + math.sin(t * 11.0) * 6.0, table_legs_dancing=True)

            # Heroes transformed into Sgt. Pepper / Tie-Dye outfits!
            bob = math.sin(t * 8.0) * 5.0
            j_pose = self._stand_pose(290.0, GROUND_Y, facing=1, f_off=(28, -32 + bob), b_off=(-20, -24), bob=bob)
            z_pose = self._stand_pose(175.0, GROUND_Y, facing=1, f_off=(24, -26 - bob), b_off=(-18, -32), bob=-bob)
            b_pose = self._stand_pose(425.0, GROUND_Y, facing=1, f_off=(32, -28 + bob), b_off=(-18, -18), bob=bob * 0.8)

            CastRenderer.draw_human_or_skelly(canvas, cam, (175.0, GROUND_Y - 72.0), z_pose, HUMAN_STYLES["ziggy"], facing=1, trip_mix=1.0, emotion="happy",
                                              mouth_open=abs(math.sin(t * 10)) * 0.7 if 12.5 <= lt <= 17.0 else 0.0, blink=blink_z, t_sec=t)
            CastRenderer.draw_human_or_skelly(canvas, cam, (290.0, GROUND_Y - 72.0), j_pose, HUMAN_STYLES["jules"], facing=1, trip_mix=1.0, emotion="happy" if lt > 6 else "shocked",
                                              mouth_open=abs(math.sin(t * 10)) * 0.7 if (2.0 <= lt <= 6.5 or 24.0 <= lt <= 30.0) else 0.0, blink=blink_j, t_sec=t)
            CastRenderer.draw_human_or_skelly(canvas, cam, (425.0, GROUND_Y - 72.0), b_pose, HUMAN_STYLES["barney"], facing=1, trip_mix=1.0, emotion="shocked" if lt < 24 else "happy",
                                              mouth_open=abs(math.sin(t * 10)) * 0.7 if (18.0 <= lt <= 23.0 or 31.0 <= lt <= 39.0) else 0.0, blink=blink_b, t_sec=t)

            # Winged Flying Espresso Mug!
            mug_x = 595.0 + math.sin(t * 2.2) * 55.0
            mug_y = 335.0 + math.cos(t * 3.1) * 28.0
            CastRenderer.draw_flying_mug(canvas, cam, (mug_x, mug_y), t, scale=1.05)

            # 5 Grateful Dead Rainbow Dancing Bears marching across the meadow!
            if lt >= 22.0:
                march_base = lerp(1480.0, 740.0, ease_out_cubic(clamp((lt - 22.0) / 7.5, 0.0, 1.0)))
                for idx_b, (b_col, c_col) in enumerate(BEAR_COLORS):
                    CastRenderer.draw_dancing_bear(canvas, cam, (march_base + idx_b * 82.0, GROUND_Y - 46.0), t,
                                                   body_col=b_col, collar_col=c_col, scale=0.88, facing=-1, phase_off=idx_b * 0.7)

            self.particles.draw(canvas, cam)

            # Rainbow burst wipe-in from Act I
            if lt < 1.8:
                r_wipe = int((1.0 - ease_out_cubic(lt / 1.8)) * cam.cw)
                if r_wipe > 12:
                    cv2.circle(canvas, (cam.cw // 2, cam.ch // 2), r_wipe, cosine_rainbow_bgr(lt * 2.0), max(8, int(36 * cam.ss)))

            if lt < 3.5:
                self.overlay.draw_act_banner(canvas, cam, "ACT II: SUNNY PEPPERLAND MEADOWS", "Where Coffee Tables Dance & Bears Groove")
            if 2.0 <= lt <= 6.5:
                self.overlay.draw_speech_bubble(canvas, cam, "Whoa! Either the café got redecorated, or we're in Pepperland!", (290, 415), (320, 225))
            elif 7.5 <= lt <= 12.0:
                self.overlay.draw_speech_bubble(canvas, cam, "GOOD MORNING MORTALS! I AM YOUR ESPRESSO FAIRY!", (mug_x, mug_y - 25), (650, 195), style="fairy")
            elif 12.5 <= lt <= 17.0:
                self.overlay.draw_speech_bubble(canvas, cam, "Dude!! My tie-dye is glowing and the mushrooms are humming!", (175, 415), (255, 225))
            elif 18.0 <= lt <= 23.0:
                self.overlay.draw_speech_bubble(canvas, cam, "Hold on... why is our coffee table tapping its feet?!", (425, 415), (480, 225))
            elif 24.0 <= lt <= 30.0:
                self.overlay.draw_speech_bubble(canvas, cam, "Wait—are those Grateful Dead Dancing Bears?! Lead the way, fuzzy fellows!", (290, 415), (410, 220))
            elif 31.0 <= lt <= 39.0:
                self.overlay.draw_speech_bubble(canvas, cam, "Look ahead! A giant Yellow Submarine just parked in the river!", (425, 415), (465, 225))

        # ----------------------------------------------------------------------
        # ACT III (72s – 115s): YELLOW SUBMARINE, CAPTAIN BONES & THE DECAF MEANIE!
        # ----------------------------------------------------------------------
        elif t < 115.0:
            lt = t - 72.0
            sub_x = lerp(-240.0, 275.0, ease_out_cubic(clamp(lt / 4.2, 0.0, 1.0)))
            imp_shake = 12.0 * (1.0 - (lt - 26.5) / 0.45) if 26.5 <= lt <= 26.95 else 0.0
            cam.configure(640.0, 360.0, 1.0 + (0.08 if 25.0 <= lt <= 29.0 else 0.0), 0.0, imp_shake, t)
            self.world.draw_yellow_submarine_sea(canvas, cam, t, sub_x=sub_x)
            if not is_hitstop:
                self.particles.update_ambient(t, dt, "sea")

            # Heroes on the sea promenade
            j_pose = self._stand_pose(265.0, GROUND_Y, facing=1, f_off=(32, -32), b_off=(-16, -18), bob=math.sin(t * 6) * 3)
            b_pose = self._stand_pose(365.0, GROUND_Y, facing=1, f_off=(24, -22), b_off=(-18, -18), bob=math.cos(t * 6) * 3)
            sk_pose = self._stand_pose(545.0, GROUND_Y, facing=1 if lt > 12 else -1, f_off=(26, -20), b_off=(-18, -28), bob=math.sin(t * 8) * 5)

            CastRenderer.draw_human_or_skelly(canvas, cam, (265.0, GROUND_Y - 72.0), j_pose, HUMAN_STYLES["jules"], facing=1, trip_mix=1.0, emotion="happy" if lt < 12 or lt > 28 else "determined",
                                              mouth_open=abs(math.sin(t * 10)) * 0.7 if 23.5 <= lt <= 29.5 else 0.0, blink=blink_j, t_sec=t)
            CastRenderer.draw_human_or_skelly(canvas, cam, (365.0, GROUND_Y - 72.0), b_pose, HUMAN_STYLES["barney"], facing=1, trip_mix=1.0, emotion="shocked" if 12 <= lt <= 24 else "happy",
                                              mouth_open=abs(math.sin(t * 10)) * 0.7 if 18.0 <= lt <= 23.0 else 0.0, blink=blink_b, t_sec=t)
            CastRenderer.draw_human_or_skelly(canvas, cam, (545.0, GROUND_Y - 72.0), sk_pose, HUMAN_STYLES["skelly"], facing=1 if lt > 12 else -1, trip_mix=1.0, emotion="happy",
                                              prop="banjo", t_sec=t)
            CastRenderer.draw_terrapin(canvas, cam, (665.0, GROUND_Y - 34.0), t, scale=0.88)

            # Decaf Meanie enters from right at lt=11s -> blasted with Triple-Shot Rainbow Chord at lt=26.5s!
            if lt >= 11.0:
                reformed = smoothstep(seg_t(lt, 26.8, 28.5))
                if lt < 36.0:
                    mx = lerp(1380.0, 960.0, ease_out_cubic(clamp((lt - 11.0) / 2.2, 0.0, 1.0)))
                else:
                    mx = lerp(960.0, 1460.0, ease_in_cubic((lt - 36.0) / 5.5))
                CastRenderer.draw_decaf_meanie(canvas, cam, (mx, GROUND_Y - 56.0), t, reformed=reformed, scale=1.08)

                # Shooting gray decaf fog vs Rainbow Musical Chord Blast!
                if 24.5 <= lt <= 26.8:
                    u_b = clamp((lt - 24.5) / 2.0, 0.0, 1.0)
                    bx_m = lerp(550.0, mx - 25.0, u_b)
                    for k_n in range(5):
                        CanvasDraw.draw_music_note(canvas, cam, (bx_m - k_n * 28.0, 445.0 + math.sin(t * 14 + k_n) * 20.0),
                                                   scale=1.45, color=cosine_rainbow_bgr(k_n * 0.2 + t))

                if 26.5 <= lt <= 28.2:
                    if "decaf_hit" not in self._triggered_bursts:
                        self._triggered_bursts.add("decaf_hit")
                        self.particles.spawn_burst("note", mx, 470.0, count=18, speed=260.0, t_sec=t)
                    meta["chroma_shift"] = 6
                    if 26.5 <= lt <= 26.62:
                        # 1-frame stark graphic sakuga flash!
                        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
                        canvas[:] = rgb(255, 246, 212)
                        canvas[gray < 130] = (24, 22, 34)
                        meta["bloom_gain"] = 0.0
                    self.overlay.draw_comic_callout(canvas, cam, (mx - 30.0, 345.0), "GROOVE!!", bg_bgr=rgb(255, 224, 62), scale=1.12)

            # Ziggy grooving on the promenade deck
            z_pose = self._stand_pose(165.0, GROUND_Y, facing=1, f_off=(26, -28), b_off=(-18, -22), bob=math.sin(t * 7.0) * 4.0)
            CastRenderer.draw_human_or_skelly(
                canvas, cam, (165.0, GROUND_Y - 72.0), z_pose, HUMAN_STYLES["ziggy"], facing=1, trip_mix=1.0,
                emotion="happy", mouth_open=abs(math.sin(t * 10.0)) * 0.75 if 36.5 <= lt <= 42.5 else 0.0,
                blink=blink_z, t_sec=t,
            )

            self.particles.draw(canvas, cam)

            # Psychedelic wave wipe-in from Act II
            if lt < 1.4:
                r_wipe = int((1.0 - ease_out_cubic(lt / 1.4)) * cam.cw)
                if r_wipe > 12:
                    cv2.circle(canvas, (cam.cw // 2, cam.ch // 2), r_wipe, rgb(255, 218, 42), max(6, int(28 * cam.ss)))

            if lt < 3.5:
                self.overlay.draw_act_banner(canvas, cam, "ACT III: THE YELLOW SUBMARINE", "Captain Bones, Sir Terrapin & The Decaf Meanie")
            if 1.5 <= lt <= 6.5:
                self.overlay.draw_speech_bubble(canvas, cam, "Ahoy travelers! Hop aboard the Sugar Submarine! Next stop: The Crystal Cave!", (545, 405), (595, 225))
            elif 7.0 <= lt <= 11.5:
                self.overlay.draw_speech_bubble(canvas, cam, "Keep it groovy, lads! Everyone gets a tambourine and cosmic vibes!", (695, 510), (745, 250))
            elif 12.5 <= lt <= 17.5:
                self.overlay.draw_speech_bubble(canvas, cam, "HALT! I AM THE DECAF MEANIE! NO SUGAR! NO FUN! ONLY DECAF WATER!", (960, 445), (920, 225), style="shout")
            elif 18.0 <= lt <= 23.0:
                self.overlay.draw_speech_bubble(canvas, cam, "Decaf?! Truly the darkest fairy-tale villain in history!", (365, 415), (410, 225))
            elif 23.5 <= lt <= 28.0:
                self.overlay.draw_speech_bubble(canvas, cam, "Quick! Hit him with the Triple-Shot Rainbow Chord!", (265, 415), (340, 225), style="shout")
            elif 29.5 <= lt <= 35.5:
                self.overlay.draw_speech_bubble(canvas, cam, "Oh no... I feel... FABULOUS!! *boogies away*", (mx, 445), (890, 235), style="fairy")
            elif 36.5 <= lt <= 42.5:
                self.overlay.draw_speech_bubble(canvas, cam, "Haha! Even villains can't resist a solid 12-bar groove!", (165, 415), (275, 225))

        # ----------------------------------------------------------------------
        # ACT IV (115s – 158s): KALEIDOSCOPE CRYSTAL CAVE & ZERO-G BOOGIE
        # ----------------------------------------------------------------------
        elif t < 158.0:
            lt = t - 115.0
            zero_g = smoothstep(seg_t(lt, 30.0, 32.5))
            cam_rot = math.sin(lt * 1.4) * 5.2 * zero_g
            cam_z = 1.02 + 0.07 * math.sin(lt * 1.1) * zero_g
            cam.configure(640.0, 360.0, cam_z, cam_rot, 0.0, t)

            self.world.draw_crystal_cave(canvas, cam, t)
            if not is_hitstop:
                self.particles.update_ambient(t, dt, "cave")

            # Puff the Cosmic Caterpillar lounging atop the giant magenta toadstool!
            CastRenderer.draw_caterpillar(canvas, cam, (918.0, 396.0), t, scale=0.92)

            # Dancing Bears & Heroes (grounded -> floating Zero-Gravity rubber-hose boogie!)
            for idx_b, (bx_b, (b_col, c_col)) in enumerate(((635.0, BEAR_COLORS[1]), (730.0, BEAR_COLORS[3]))):
                by_b = GROUND_Y - 46.0 - zero_g * (68.0 + math.sin(t * 3.8 + idx_b * 1.9) * 32.0)
                bx_cur = bx_b + zero_g * math.cos(t * 2.4 + idx_b) * 28.0
                if zero_g > 0.25:
                    for k_tr in range(1, 3):
                        CanvasDraw.blend_ellipse(
                            canvas, cam.pt(bx_cur - k_tr * 16, by_b + k_tr * 12),
                            (cam.scale(26), cam.scale(26)), 0, cosine_rainbow_bgr(t * 0.6 + k_tr * 0.2), alpha=0.24 / k_tr,
                        )
                CastRenderer.draw_dancing_bear(canvas, cam, (bx_cur, by_b), t, body_col=b_col, collar_col=c_col,
                                               scale=0.84, facing=-1, phase_off=idx_b * 1.2)

            if zero_g >= 0.4 and "zero_g_burst" not in self._triggered_bursts:
                self._triggered_bursts.add("zero_g_burst")
                self.particles.spawn_burst("note", 380.0, 420.0, count=16, speed=220.0, t_sec=t)
                self.particles.spawn_burst("bubble", 640.0, 360.0, count=14, speed=190.0, t_sec=t)

            cast_specs = (
                ("ziggy", 130.0, 0.0, 31.0 <= lt <= 42.0),
                ("jules", 245.0, 1.3, 1.5 <= lt <= 6.5),
                ("barney", 365.0, 2.5, 20.0 <= lt <= 25.0),
                ("skelly", 505.0, 3.8, False),
            )
            for role, base_x, ph_o, is_talking in cast_specs:
                fx = base_x + zero_g * math.sin(t * 2.1 + ph_o) * 42.0
                fy_ground = GROUND_Y - 72.0
                fy = fy_ground - zero_g * (78.0 + math.cos(t * 2.8 + ph_o) * 36.0)
                if zero_g > 0.25:
                    # Beatles "Lucy in the Sky" rainbow afterimage trail halos
                    for tr in range(1, 4):
                        tx_t = fx - math.cos(t * 2.1 + ph_o) * tr * 18.0
                        ty_t = fy + math.sin(t * 2.8 + ph_o) * tr * 12.0 + tr * 8.0
                        CanvasDraw.blend_ellipse(
                            canvas, cam.pt(tx_t, ty_t - 20.0),
                            (cam.scale(32), cam.scale(52)), 0,
                            cosine_rainbow_bgr(t * 0.5 + tr * 0.22 + ph_o * 0.1), alpha=0.22 / tr,
                        )
                bob_v = math.sin(t * 8.5 + ph_o) * (8.0 if zero_g > 0.2 else 3.0)
                pose = self._stand_pose(
                    fx, fy + 72.0, facing=1,
                    f_off=(32 + math.sin(t * 7 + ph_o) * 14 * zero_g, -30 - 18 * zero_g),
                    b_off=(-24, -26 - 16 * zero_g), bob=bob_v,
                )
                pose["ground_y"] = GROUND_Y
                if zero_g > 0.3:
                    pose["f_foot"] = (fx + 18 + math.sin(t * 9 + ph_o) * 18, fy + 64 + math.cos(t * 6) * 10)
                    pose["b_foot"] = (fx - 18 - math.cos(t * 9 + ph_o) * 18, fy + 68 - math.sin(t * 6) * 10)
                CastRenderer.draw_human_or_skelly(
                    canvas, cam, (fx, fy), pose, HUMAN_STYLES[role], facing=1, trip_mix=1.0,
                    emotion="happy", mouth_open=abs(math.sin(t * 10.5)) * 0.8 if is_talking else 0.0,
                    blink=(role == "jules" and blink_j) or (role == "barney" and blink_b) or (role == "ziggy" and blink_z),
                    seated=(zero_g > 0.35), dance_wave=zero_g * 1.15, t_sec=t,
                    prop="banjo" if role == "skelly" else None,
                )

            self.particles.draw(canvas, cam)

            if lt < 1.3:
                r_wipe = int((1.0 - ease_out_cubic(lt / 1.3)) * cam.cw)
                if r_wipe > 12:
                    cv2.circle(canvas, (cam.cw // 2, cam.ch // 2), r_wipe, rgb(224, 68, 245), max(6, int(28 * cam.ss)))

            if lt < 3.5:
                self.overlay.draw_act_banner(canvas, cam, "ACT IV: THE KALEIDOSCOPE CRYSTAL CAVE", "Puff the Cosmic Caterpillar & Zero-G Boogie")
            if 1.5 <= lt <= 6.5:
                self.overlay.draw_speech_bubble(canvas, cam, "Far out... the walls are made of kaleidoscopes and lotus flowers!", (245, 415), (320, 220))
            elif 7.5 <= lt <= 13.0:
                self.overlay.draw_speech_bubble(canvas, cam, "Welcome, coffee sippers! Answer my riddle to enter the Sugar Castle!", (895, 350), (885, 200), style="fairy")
            elif 13.5 <= lt <= 19.5:
                self.overlay.draw_speech_bubble(canvas, cam, "What has eight fuzzy legs, plays a banjo solo, and smells like espresso?", (895, 350), (875, 200), style="fairy")
            elif 20.0 <= lt <= 25.0:
                self.overlay.draw_speech_bubble(canvas, cam, "Uh... a caffeinated spider jamming with Jerry Garcia?", (365, 415), (415, 220))
            elif 25.5 <= lt <= 30.2:
                self.overlay.draw_speech_bubble(canvas, cam, "CORRECT! Enjoy zero-gravity kaleidoscope boogie time!!", (895, 350), (875, 200), style="shout")
            elif 31.0 <= lt <= 41.5:
                self.overlay.draw_speech_bubble(canvas, cam, "I AM ONE WITH THE FRENCH PRESS!!", (175, 325), (330, 180), style="shout")
                if 33.0 <= lt <= 37.5:
                    self.overlay.draw_comic_callout(canvas, cam, (640.0, 215.0), "FAR OUT!", bg_bgr=rgb(112, 238, 255), scale=1.02)

        # ----------------------------------------------------------------------
        # ACT V (158s – 202s): SUGAR-CUBE CASTLE, TEA-DRAGON & ROYAL FEAST
        # ----------------------------------------------------------------------
        elif t < 202.0:
            lt = t - 158.0
            gy_v = 560.0
            cured = smoothstep(seg_t(lt, 21.5, 23.0))
            imp_sh = 10.0 * (1.0 - (lt - 21.8) / 0.45) if 21.8 <= lt <= 22.25 else 0.0
            cam.configure(640.0, 360.0, 1.0 + 0.05 * math.sin(lt * 0.7) * cured, 0.0, imp_sh, t)

            self.world.draw_sugar_castle(canvas, cam, t)
            if not is_hitstop:
                self.particles.update_ambient(t, dt, "castle")

            # Periodic Mandala Fireworks during the Royal Feast!
            for f_idx, ft in enumerate((28.0, 31.5, 35.0, 39.0)):
                if ft <= lt <= ft + 1.8:
                    age_f = lt - ft
                    fx_w = 240.0 + ((f_idx * 275) % 800)
                    fy_w = 135.0 + (f_idx % 2) * 55.0
                    key_f = f"castle_fw_{f_idx}"
                    if key_f not in self._triggered_bursts:
                        self._triggered_bursts.add(key_f)
                        self.particles.spawn_burst("firework", fx_w, fy_w, count=22, speed=230.0, t_sec=t)
                    self.world.draw_mandala_wheel(canvas, cam, (fx_w, fy_w), 40.0 + age_f * 70.0, t, alpha=clamp(1.0 - age_f / 1.8, 0.0, 0.75))

            # Barnacle the Gentle Tea-Dragon (sniffling -> cured by warm Cosmic Coffee!)
            dragon_pos = (885.0, 470.0) if cured < 0.5 else (875.0, 438.0)
            CastRenderer.draw_tea_dragon(canvas, cam, dragon_pos, t, cured=cured, scale=1.05)

            if 9.5 <= lt <= 11.2:
                self.overlay.draw_comic_callout(canvas, cam, (760.0, 410.0), "ACHOO!", bg_bgr=rgb(168, 234, 255), scale=0.85)
            if 21.8 <= lt <= 23.4:
                meta["chroma_shift"] = 6
                if "dragon_cure" not in self._triggered_bursts:
                    self._triggered_bursts.add("dragon_cure")
                    self.particles.spawn_burst("firework", 830.0, 440.0, count=24, speed=270.0, t_sec=t)
                    self.particles.spawn_burst("note", 830.0, 440.0, count=14, speed=210.0, t_sec=t)
                self.overlay.draw_comic_callout(canvas, cam, (790.0, 355.0), "SPARKLE!!", bg_bgr=rgb(255, 224, 62), scale=1.06)

            if cured < 0.5:
                # Heroes approach the drawbridge; Barney steps toward Barnacle with warm coffee
                b_x = 395.0 if lt < 13.0 else (lerp(395.0, 675.0, smoothstep(seg_t(lt, 13.0, 17.5))) if lt < 21.0 else lerp(675.0, 330.0, smoothstep(seg_t(lt, 21.0, 22.5))))
                j_pose = self._stand_pose(225.0, gy_v, facing=1, f_off=(26, -24), b_off=(-16, -20))
                z_pose = self._stand_pose(130.0, gy_v, facing=1, f_off=(24, -24), b_off=(-16, -20))
                b_pose = self._stand_pose(b_x, gy_v, facing=1, f_off=(34, -32), b_off=(-16, -18))
                CastRenderer.draw_human_or_skelly(canvas, cam, (130.0, gy_v - 72.0), z_pose, HUMAN_STYLES["ziggy"], facing=1, trip_mix=1.0, emotion="happy", blink=blink_z, t_sec=t)
                CastRenderer.draw_human_or_skelly(canvas, cam, (225.0, gy_v - 72.0), j_pose, HUMAN_STYLES["jules"], facing=1, trip_mix=1.0, emotion="happy",
                                                  mouth_open=abs(math.sin(t * 10)) * 0.7 if 1.5 <= lt <= 7.0 else 0.0, blink=blink_j, t_sec=t)
                CastRenderer.draw_human_or_skelly(canvas, cam, (b_x, gy_v - 72.0), b_pose, HUMAN_STYLES["barney"], facing=1, trip_mix=1.0, emotion="happy",
                                                  mouth_open=abs(math.sin(t * 10)) * 0.7 if 13.5 <= lt <= 19.0 else 0.0, blink=blink_b, prop="coffee", t_sec=t)
            else:
                # Grand Courtyard Feast with the FULL cast dancing!
                CastRenderer.draw_flying_mug(canvas, cam, (640.0, 315.0 + math.sin(t * 3.0) * 14.0), t, scale=0.95)
                CastRenderer.draw_decaf_meanie(canvas, cam, (1045.0, gy_v - 54.0), t, reformed=1.0, scale=0.92)
                CastRenderer.draw_terrapin(canvas, cam, (955.0, gy_v - 34.0), t, scale=0.80)
                for b_idx, bx_b in enumerate((115.0, 545.0, 1155.0)):
                    bc, cc = BEAR_COLORS[b_idx % len(BEAR_COLORS)]
                    CastRenderer.draw_dancing_bear(canvas, cam, (bx_b, gy_v - 44.0), t, body_col=bc, collar_col=cc,
                                                   scale=0.82, facing=1 if bx_b < 640 else -1, phase_off=b_idx * 0.9)

                for r_name, rx_pos, r_face, talk in (
                    ("ziggy", 445.0, 1, False),
                    ("barney", 330.0, 1, False),
                    ("jules", 220.0, 1, False),
                    ("skelly", 765.0, -1, 27.0 <= lt <= 34.5),
                ):
                    bob = math.sin(t * 8.5 + rx_pos * 0.02) * 6.0
                    p_d = self._stand_pose(rx_pos, gy_v, facing=r_face, f_off=(28, -32 + bob), b_off=(-20, -24 - bob), bob=bob)
                    CastRenderer.draw_human_or_skelly(
                        canvas, cam, (rx_pos, gy_v - 72.0), p_d, HUMAN_STYLES[r_name], facing=r_face, trip_mix=1.0,
                        emotion="happy", mouth_open=abs(math.sin(t * 10)) * 0.7 if talk else 0.0,
                        prop="banjo" if r_name == "skelly" else None, t_sec=t,
                    )

            self.particles.draw(canvas, cam)

            if lt < 3.5:
                self.overlay.draw_act_banner(canvas, cam, "ACT V: THE ENCHANTED SUGAR-CUBE CASTLE", "Barnacle the Tea-Dragon & The Royal Feast")
            if 1.5 <= lt <= 7.0:
                self.overlay.draw_speech_bubble(canvas, cam, "Behold! The Enchanted Sugar-Cube Castle! Wait... who's guarding the bridge?", (225, 395), (320, 215))
            elif 7.5 <= lt <= 13.0:
                self.overlay.draw_speech_bubble(canvas, cam, "*SNIFFLE* Sorry folks... I caught a cold from that Decaf Meanie... *ACHOO!*", (860, 395), (860, 215), style="fairy")
            elif 13.5 <= lt <= 19.0:
                self.overlay.draw_speech_bubble(canvas, cam, "Aw poor dragon! Here, drink this warm Cosmic Cinnamon Brew!", (b_x, 395), (560, 215))
            elif 22.0 <= lt <= 26.8:
                self.overlay.draw_speech_bubble(canvas, cam, "WHOA! Tastes like rainbows! Come join the Royal Feast!", (875, 385), (855, 205), style="fairy")
            elif 27.2 <= lt <= 34.5:
                self.overlay.draw_speech_bubble(canvas, cam, "May your mugs stay full and your trails stay colorful!", (765, 385), (765, 205))
            elif 35.0 <= lt <= 42.5:
                self.overlay.draw_speech_bubble(canvas, cam, "BEST TUESDAY MORNING EVER!!", (640, 285), (640, 170), style="shout")

        # ----------------------------------------------------------------------
        # ACT VI (202s – 240s): BACK TO THE SUNSET CAFÉ + SUGAR-BOWL TWIST + END CARD
        # ----------------------------------------------------------------------
        else:
            lt = t - 202.0
            if lt < 28.5:
                # Tight zoom onto the porcelain sugar bowl at lt=19.5..24.0!
                zoom_u = smoothstep(seg_t(lt, 19.5, 23.5))
                cam.configure(
                    lerp(640.0, 650.0, zoom_u), lerp(360.0, 442.0, zoom_u),
                    lerp(1.0, 2.35, zoom_u), 0.0, 0.0, t,
                )
                self.world.draw_cafe_scene(canvas, cam, t, sunset=True, clock_melt=0.0)

                b_talk = abs(math.sin(t * 10.5)) * 0.75 if 2.5 <= lt <= 7.5 else 0.0
                j_talk = abs(math.sin(t * 10.0)) * 0.75 if 8.0 <= lt <= 13.5 else 0.0
                z_talk = abs(math.sin(t * 10.2)) * 0.75 if 14.0 <= lt <= 19.5 else 0.0

                j_pose = self._stand_pose(385.0, 565.0, facing=1, f_off=(40, -16), b_off=(18, -10))
                z_pose = self._stand_pose(485.0, 565.0, facing=1, f_off=(34, -14), b_off=(-12, -10))
                b_pose = self._stand_pose(895.0, 565.0, facing=-1, f_off=(38, -18), b_off=(15, -10))

                CastRenderer.draw_human_or_skelly(canvas, cam, (385.0, 488.0), j_pose, HUMAN_STYLES["jules"], facing=1, trip_mix=0.0,
                                                  emotion="smug" if lt >= 8 else "shocked", mouth_open=j_talk, blink=blink_j, seated=True, t_sec=t)
                CastRenderer.draw_human_or_skelly(canvas, cam, (485.0, 492.0), z_pose, HUMAN_STYLES["ziggy"], facing=1, trip_mix=0.0,
                                                  emotion="shocked" if lt >= 13.5 else "neutral", mouth_open=z_talk, blink=blink_z, seated=True, t_sec=t)
                CastRenderer.draw_human_or_skelly(canvas, cam, (895.0, 488.0), b_pose, HUMAN_STYLES["barney"], facing=-1, trip_mix=0.0,
                                                  emotion="shocked", mouth_open=b_talk, blink=blink_b, seated=True, t_sec=t)

                bear_pop = smoothstep(seg_t(lt, 20.0, 22.0))
                self.world.draw_cafe_table_and_props(canvas, cam, t, show_tiny_bear_in_bowl=bear_pop)

                if lt >= 23.2:
                    self.overlay.draw_comic_callout(canvas, cam, (692.0, 405.0), "*WINK!*", bg_bgr=rgb(255, 224, 62), scale=0.48)
                    CanvasDraw.draw_rose(canvas, cam, (610.0, 438.0), scale=0.45)

                if lt < 1.2:
                    r_wipe = int((1.0 - ease_out_cubic(lt / 1.2)) * cam.cw)
                    if r_wipe > 12:
                        cv2.circle(canvas, (cam.cw // 2, cam.ch // 2), r_wipe, rgb(252, 208, 42), max(6, int(28 * cam.ss)))

                if lt < 3.5:
                    self.overlay.draw_act_banner(canvas, cam, "ACT VI: BACK IN THE NORMAL CAFÉ... OR ARE THEY?", "Golden Hour at The Daily Grind")
                if 2.5 <= lt <= 7.5:
                    self.overlay.draw_speech_bubble(canvas, cam, "*BLINK* ...Whoa. Was that entire 4-minute fairy tale just in our heads?", (875, 405), (825, 240))
                elif 8.0 <= lt <= 13.5:
                    self.overlay.draw_speech_bubble(canvas, cam, "Yep. Totally back to reality. Just three regular guys drinking normal coffee.", (395, 405), (380, 240))
                elif 14.0 <= lt <= 19.5:
                    self.overlay.draw_speech_bubble(canvas, cam, "Uh... guys? If it was a dream, why is a tiny Rainbow Bear sleeping in our sugar bowl?", (495, 410), (595, 235), style="shout")
                elif 22.5 <= lt <= 28.0:
                    self.overlay.draw_speech_bubble(canvas, cam, "Stay groovy!", (650, 425), (610, 355), style="fairy")

            else:
                # 230.5s – 240.0s: Beatles × Grateful Dead Pop-Art End Card!
                cam.configure(640.0, 360.0, 1.0, 0.0, 0.0, t)
                self.world.draw_liquid_plasma(canvas, t, mode="pepperland", intensity=0.95)
                self.world.draw_stealie_sun(canvas, cam, (190, 125), 48.0, t, parallax=0.1)
                self.world.draw_mandala_wheel(canvas, cam, (1085, 130), 85.0, t, alpha=0.45)

                if not is_hitstop:
                    self.particles.update_ambient(t, dt, "pepperland")
                self.particles.draw(canvas, cam)

                pop = ease_out_back(clamp((lt - 28.5) / 1.2, 0.0, 1.0))
                for idx_c, (role, cx_e, face_e, prop_e) in enumerate((
                    ("ziggy", 170.0, 1, None),
                    ("jules", 300.0, 1, None),
                    ("barney", 440.0, 1, "coffee"),
                    ("skelly", 830.0, -1, "banjo"),
                )):
                    bob = math.sin(t * 7.5 + idx_c) * 6.0
                    p_e = self._stand_pose(cx_e, 615.0, facing=face_e, scale=0.95 * pop, f_off=(28, -30 + bob), b_off=(-20, -24), bob=bob)
                    CastRenderer.draw_human_or_skelly(canvas, cam, (cx_e, 615.0 - 72.0 * pop), p_e, HUMAN_STYLES[role],
                                                      facing=face_e, trip_mix=1.0, emotion="happy", prop=prop_e, t_sec=t)

                CastRenderer.draw_dancing_bear(canvas, cam, (635.0, 568.0), t, body_col=BEAR_COLORS[0][0], collar_col=BEAR_COLORS[0][1],
                                               scale=0.88 * pop, facing=1, has_shades=True, waving=True)
                CastRenderer.draw_terrapin(canvas, cam, (975.0, 578.0), t, scale=0.82 * pop)
                CastRenderer.draw_tea_dragon(canvas, cam, (1120.0, 535.0), t, cured=1.0, scale=0.90 * pop)
                CastRenderer.draw_flying_mug(canvas, cam, (635.0, 365.0), t, scale=0.95 * pop)

                # Pop-art End Card Title Box
                box_pts = np.array([cam.pt(265, 58), cam.pt(1015, 58), cam.pt(1015, 238), cam.pt(265, 238)], dtype=np.int32)
                CanvasDraw.blend_poly(canvas, box_pts, (26, 20, 44), alpha=0.88)
                cv2.polylines(canvas, [box_pts], True, rgb(255, 218, 58), max(3, cam.scale(4.0)), lineType=cv2.LINE_AA)
                c_top = cam.pt(640, 118)
                c_sub = cam.pt(640, 188)
                self.overlay._draw_pil_text(canvas, c_top[0], c_top[1], ["STAY GROOVY!"], max(20, int(44 * cam.ss)), rgb(255, 224, 62), INK_BGR, stroke_w=3)
                self.overlay._draw_pil_text(canvas, c_sub[0], c_sub[1], ["Don't Forget to Tip Your Cosmic Barista — THE END"], max(14, int(20 * cam.ss)), WHITE_BGR, INK_BGR, stroke_w=2)

                # Smooth Iris Wipe Out on final 1.2 seconds
                if t > 238.8:
                    open_p = clamp((240.0 - t) / 1.2, 0.0, 1.0)
                    r_iris = max(0, int(math.hypot(cam.cw, cam.ch) * 0.65 * ease_out_cubic(open_p)))
                    mask = np.zeros((cam.ch, cam.cw), dtype=np.uint8)
                    if r_iris > 0:
                        cv2.circle(mask, (cam.cw // 2, cam.ch // 2), r_iris, 255, -1, lineType=cv2.LINE_AA)
                    canvas[mask == 0] = 14

        return meta


# ==============================================================================
# 9. RENDER PIPELINE, STORYBOARD GENERATOR & CLI ENTRYPOINT
# ==============================================================================

class RenderPipeline:
    """Orchestrates rendering, hitstop beats, optional SSAA, post-FX & FFmpeg audio mux."""

    def __init__(self, out_w: int = 1280, out_h: int = 720, fps: int = DEFAULT_FPS, ssaa: int = 1) -> None:
        self.out_w = out_w
        self.out_h = out_h
        self.fps = fps
        self.ssaa = max(1, ssaa)
        self.render_w = out_w * self.ssaa
        self.render_h = out_h * self.ssaa

        self.cam = Camera(self.render_w, self.render_h)
        self.world = PsychedelicWorldRenderer()
        self.particles = ParticleSystem()
        self.overlay = ComicOverlayRenderer()
        self.post_fx = StudioPostProcessor(out_w, out_h)
        self.audio = PsychedelicAudioSynth(AUDIO_SAMPLE_RATE, MUSIC_BPM)
        self.director = FairyTaleDirector(self.world, self.particles, self.overlay)

    def render_storyboards(self, out_dir: str = ".") -> None:
        """Saves 3 4x4 PNG contact sheets (48 key moments across all 240 seconds) in ~2 seconds."""
        os.makedirs(out_dir, exist_ok=True)
        canvas = np.zeros((self.render_h, self.render_w, 3), dtype=np.uint8)
        batches = [
            ("storyboard_acts_1_2.png", [2.5, 7.0, 12.5, 17.0, 20.5, 24.5, 29.0, 31.4, 34.0, 41.0, 46.0, 51.5, 57.5, 62.5, 67.0, 71.0]),
            ("storyboard_acts_3_4.png", [73.5, 76.0, 80.5, 86.0, 91.5, 96.5, 98.6, 103.5, 110.5, 117.5, 124.0, 130.5, 137.0, 142.5, 148.5, 155.0]),
            ("storyboard_acts_5_6.png", [160.5, 166.5, 168.2, 173.5, 180.0, 186.5, 192.0, 199.0, 204.5, 211.0, 217.5, 223.5, 226.5, 232.0, 236.0, 238.5]),
        ]
        tw, th = 400, 225
        dt = 1.0 / self.fps
        for fname, times in batches:
            sheet = np.full((th * 4, tw * 4, 3), 20, dtype=np.uint8)
            for idx, ts in enumerate(times):
                self.director._triggered_bursts.clear()
                self.particles.particles.clear()
                meta = self.director.render_scene(canvas, self.cam, ts, dt, is_hitstop=False)
                fr = cv2.resize(canvas, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA) if self.ssaa > 1 else canvas
                fr = self.post_fx.process(fr, chroma_shift=meta["chroma_shift"], bloom_gain=meta["bloom_gain"])
                thumb = cv2.resize(fr, (tw, th), interpolation=cv2.INTER_AREA)
                cv2.rectangle(thumb, (0, 0), (96, 22), (20, 18, 30), -1)
                cv2.putText(thumb, f"t={ts:05.1f}s", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (65, 225, 255), 1, cv2.LINE_AA)
                r, c = divmod(idx, 4)
                sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = thumb
            out_path = os.path.join(out_dir, fname)
            cv2.imwrite(out_path, sheet)
            print(f"Saved storyboard: {out_path}")

    def render_video(self, out_mp4: str, duration_s: float = DEFAULT_DURATION_SEC, with_audio: bool = True) -> None:
        t_start = time.time()
        total_frames = int(round(duration_s * self.fps))
        dt = 1.0 / self.fps
        canvas = np.zeros((self.render_h, self.render_w, 3), dtype=np.uint8)

        # Two climax comedy hitstop triggers (Chord blast & Dragon firework sneeze)
        hitstops = ((98.5, 2), (179.8, 2))
        triggered_hs = set()
        hs_rem = 0
        sim_t = 0.0

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_vid = os.path.join(tmp_dir, "silent.mp4")
                tmp_wav = os.path.join(tmp_dir, "soundtrack.wav")
                cmd = [
                    ffmpeg_bin, "-y", "-loglevel", "error",
                    "-f", "rawvideo", "-vcodec", "rawvideo",
                    "-s", f"{self.out_w}x{self.out_h}", "-pix_fmt", "bgr24", "-r", str(self.fps), "-i", "-",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "18",
                    tmp_vid,
                ]
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
                print(f"Rendering {total_frames} frames ({duration_s:.0f}s @ {self.fps}fps, {self.out_w}x{self.out_h}, SSAA={self.ssaa}x) via FFmpeg...")
                try:
                    for f in range(total_frames):
                        if hs_rem == 0:
                            for idx_h, (thresh, cnt) in enumerate(hitstops):
                                if idx_h not in triggered_hs and sim_t >= thresh:
                                    triggered_hs.add(idx_h)
                                    hs_rem = cnt
                                    break
                        is_hs = hs_rem > 0
                        if is_hs:
                            hs_rem -= 1
                        elif f > 0:
                            sim_t += dt

                        meta = self.director.render_scene(canvas, self.cam, sim_t, dt, is_hitstop=is_hs)
                        base_bgr = cv2.resize(canvas, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA) if self.ssaa > 1 else canvas
                        out_bgr = self.post_fx.process(base_bgr, chroma_shift=meta["chroma_shift"], bloom_gain=meta["bloom_gain"])
                        assert proc.stdin is not None
                        proc.stdin.write(out_bgr.tobytes())

                        if (f + 1) % (self.fps * 15) == 0 or f + 1 == total_frames:
                            el = time.time() - t_start
                            rfps = (f + 1) / max(1e-3, el)
                            eta = (total_frames - f - 1) / max(1e-3, rfps)
                            print(f"  [{f+1:4d}/{total_frames}] {100.0*(f+1)/total_frames:5.1f}% | {rfps:5.1f} render-fps | ETA {eta:5.1f}s")
                finally:
                    if proc.stdin is not None:
                        proc.stdin.close()
                ret = proc.wait()
                if ret != 0:
                    raise RuntimeError(f"FFmpeg video encoding failed with exit code {ret}")

                if with_audio:
                    print("Synthesizing 48 kHz stereo Beatles/Dead soundtrack & foley...")
                    self.audio.build_wav(total_frames / float(self.fps), tmp_wav)
                    mux_cmd = [
                        ffmpeg_bin, "-y", "-loglevel", "error",
                        "-i", tmp_vid, "-i", tmp_wav,
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                        "-movflags", "+faststart", out_mp4,
                    ]
                    res = subprocess.run(mux_cmd, capture_output=True, text=True)
                    if res.returncode != 0:
                        raise RuntimeError(f"FFmpeg audio mux failed: {res.stderr}")
                else:
                    shutil.move(tmp_vid, out_mp4)
        else:
            # OpenCV fallback if ffmpeg binary is not installed
            writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), float(self.fps), (self.out_w, self.out_h))
            if not writer.isOpened():
                raise RuntimeError(f"Could not open VideoWriter for {out_mp4}")
            print(f"ffmpeg not found; writing silent video via OpenCV ({total_frames} frames)...")
            for f in range(total_frames):
                sim_t = f * dt
                meta = self.director.render_scene(canvas, self.cam, sim_t, dt)
                base_bgr = cv2.resize(canvas, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA) if self.ssaa > 1 else canvas
                writer.write(self.post_fx.process(base_bgr, chroma_shift=meta["chroma_shift"], bloom_gain=meta["bloom_gain"]))
            writer.release()
            if with_audio:
                wav_sidecar = os.path.splitext(out_mp4)[0] + "_audio.wav"
                self.audio.build_wav(total_frames / float(self.fps), wav_sidecar)
                print(f"Saved stereo soundtrack separately -> {wav_sidecar} (install ffmpeg to mux automatically).")

        print(f"SUCCESS! Rendered {duration_s:.1f}s cartoon -> {out_mp4} in {time.time() - t_start:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a 4-minute Beatles x Grateful Dead Psychedelic Coffee Cartoon.")
    parser.add_argument("-o", "--output", default=DEFAULT_OUTPUT_MP4, help="Output MP4 file path")
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION_SEC, help="Duration in seconds (default 240.0)")
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help="Frames per second (default 24)")
    parser.add_argument("--1080p", dest="hd1080", action="store_true", help="Render at 1920x1080")
    parser.add_argument("--fast", action="store_true", help="Fast preview render (960x540 @ 20fps)")
    parser.add_argument("--ssaa", type=int, default=1, help="Supersampling factor (default 1; use 2 for ultra-crisp edges)")
    parser.add_argument("--no-audio", action="store_true", help="Skip 48 kHz soundtrack generation")
    parser.add_argument("--storyboard-only", action="store_true", help="Save 3 4x4 PNG storyboard sheets without rendering MP4")
    args = parser.parse_args()

    if args.hd1080:
        w, h, fps = 1920, 1080, args.fps
    elif args.fast:
        w, h, fps = 960, 540, 20
    else:
        w, h, fps = 1280, 720, args.fps

    pipe = RenderPipeline(out_w=w, out_h=h, fps=fps, ssaa=args.ssaa)
    if args.storyboard_only:
        pipe.render_storyboards(".")
    else:
        pipe.render_video(args.output, duration_s=args.duration, with_audio=not args.no_audio)


if __name__ == "__main__":
    main()