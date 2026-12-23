Below is the **complete, standalone, single-file Python script** (`park_chase_fight.py`) that consolidates the entire animation engine, character rig, parallax park environment, particle/sakuga effects, post-processing pipeline, procedural 48 kHz stereo soundtrack/foley synthesizer, and FFmpeg H.264/AAC encoding pipeline.

---

### How It Was Built (Architecture & Techniques)

1. **Top-Level Configuration & Constants**
   All shared dimensions, supersampling factor (`2× SSAA`), frame rate (`30 fps`), stage ground planes, hitstop timestamps, color palette, character style dataclasses, audio BPM/foley cues, and font candidates are centralized in uppercase at the top of the file for one-place tuning.

2. **Decoupled, Single-Responsibility Classes**
   - **`Camera`**: Pure 2D virtual camera supporting world-to-screen projection, per-layer parallax factors (`0.05` sun → `0.24` skyline → `0.78` trees → `1.0` ground → `1.32` foreground), zoom, Dutch tilt, and impact screen shake.
   - **`CanvasDraw` (DRY Vector & Cel-Shading Primitives)**: Shared ROI-cropped alpha blending (`_blend_roi`), seamless multi-segment cel-shaded capsules (`draw_capsule_chain_cel`—draws outer ink pass, lit fill pass, and cool-shifted shadow pass sequentially so knees and elbows never have ugly joint seams), and directional rim-lit polygons (`draw_poly_cel`).
   - **`CharacterRenderer`**: Computes an analytical **2-bone Inverse Kinematics** skeleton (`solve_ik_2bone`) so planted feet stay locked on the ground during run cycles and bend naturally during leaps, kicks, and crouches. Renders volumetric cel-shaded heads (ears, colored irises with twin catchlights, foreshortened far eyes, cheek blush, hair tufts/mustache, reflective aviator shades, 3D mouths), articulated hands (`fist`, `open`, `point`), clothing with secondary lag (hoodie strings, fluttering tie, popping hats), and true directional ground-cast shadows.
   - **`ParkWorldRenderer`**: Builds a multi-layer afternoon park with cached contiguous sky gradients, additive diagonal sunbeams (god-rays), drifting 3-tone clouds, batched distant city skyline with windows, wrought-iron fence, swaying unified-silhouette trees, alternating flagstone slabs with dappled canopy shadows, wind-reactive grass blades that flatten as Dash blasts past, fire hydrant, park sign, lamp posts, scattering birds, park bench, and drifting foreground leaves/pollen motes.
   - **`DustSystem` & `ActionFXRenderer`**: Handles physics-updated dust puffs and concrete debris chips, speed-afterimage silhouettes, curved motion smears, expanding shockwaves, crackling clash lightning, whistle sonic rings, 4-point lens star glints, dizzy stars, boiling anger steam, PIL-stroked comic starburst callouts (`WHOA?!`, `HOLD IT!!`, `CRACK!`, `TAK!`, `BAM!`, `WHACK!`, `CLASH!!`, `CYA!!`, `GRRR!!`), 1-frame stark graphic **sakuga impact flashes**, a diagonal gold-and-ink slash transition, widescreen cinema bars, and iris wipes.
   - **`StudioPostProcessor`**: Applies horizontal RGB chromatic aberration on heavy impacts, quarter-resolution Gaussian highlight bloom, and a pre-baked SIMD vignette + warm color-grade multiply.
   - **`SoundtrackSynthesizer`**: Procedurally synthesizes a 48 kHz stereo 136 BPM chase groove (bass, kick, snare, hi-hat) that pauses for comedic silence before the cap *PLOP!*, layered with 17 frame-synced stereo foley events (panned whooshes, boing, pea-whistle trill, impacts, thunder clash, camera shutter, sparkle chime, and kettle steam).
   - **`SceneChoreographer` & `AnimationPipeline`**: Separates simulation time (`sim_t`, which pauses during multi-frame impact **hitstops**) from continuous effect time (`fx_t`, keeping particles/steam/lightning alive during hitstops), downsamples `2560×1440` → `1280×720` via `INTER_AREA`, pipes raw frames to `ffmpeg` (`libx264`), and muxes the stereo AAC audio into the final `.mp4`.

---

### Complete Single-File Script (`park_chase_fight.py`)

**Requirements:** `numpy`, `opencv-python`, `pillow`, and `ffmpeg` on `PATH`.  
**Run:** `python3 park_chase_fight.py`

```python
#!/usr/bin/env python3
"""
park_chase_fight.py — Studio-grade procedural 2D cartoon animation & audio renderer.

Renders a 15.7-second, 1280x720 @ 30fps (2x SSAA) stick-figure action-comedy short
featuring analytical 2-bone IK, cel-shaded dressed characters, multi-layer parallax
park scenery, hitstop-driven combat choreography, sakuga impact frames, studio
bloom/vignette/chromatic post-processing, and a synchronized 48 kHz stereo soundtrack.

Dependencies:
    pip install numpy opencv-python pillow
    (Requires `ffmpeg` binary installed and available on PATH.)

Usage:
    python3 park_chase_fight.py
    python3 park_chase_fight.py --output my_render.mp4
"""

from __future__ import annotations

import argparse
import math
import os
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
# 1. SHARED CONFIGURATION & UPPERCASE CONSTANTS
# ==============================================================================

# --- Video & Encoding Settings ---
DEFAULT_OUTPUT_MP4: str = "park_chase_fight.mp4"
VIDEO_WIDTH: int = 1280
VIDEO_HEIGHT: int = 720
SUPERSAMPLE_FACTOR: int = 2
CANVAS_WIDTH: int = VIDEO_WIDTH * SUPERSAMPLE_FACTOR
CANVAS_HEIGHT: int = VIDEO_HEIGHT * SUPERSAMPLE_FACTOR
FPS: int = 30
TOTAL_DURATION_SEC: float = 15.7
TOTAL_FRAMES: int = int(TOTAL_DURATION_SEC * FPS)  # 471 frames

FFMPEG_BIN: str = "ffmpeg"
FFMPEG_PRESET: str = "fast"
FFMPEG_CRF: str = "17"
AUDIO_BITRATE: str = "192k"

# --- Stage & World Geometry (World Coordinates) ---
WORLD_CENTER_X: float = 640.0
WORLD_CENTER_Y: float = 360.0
GROUND_Y: float = 556.0
BENNY_GROUND_Y: float = 534.0
BENCH_X: float = 980.0
BENCH_Y: float = 536.0
BENCH_SEAT_SURFACE_Y: float = 504.0

# --- Combat Hitstop Schedule: (sim_time_sec, freeze_frame_count) ---
HITSTOP_TRIGGERS: Tuple[Tuple[float, int], ...] = (
    (6.17, 2),   # Dash Tornado Kick ("BAM!")
    (7.67, 2),   # Cop Baton Uppercut ("WHACK!")
    (9.17, 3),   # Mid-Air Dropkick vs. Baton ("CLASH!!")
)

# --- Color Helpers & Shared Palette (BGR for OpenCV) ---
def rgb(r: int, g: int, b: int) -> Tuple[int, int, int]:
    """Convert intuitive RGB tuple into OpenCV BGR order."""
    return (b, g, r)


INK_BGR: Tuple[int, int, int] = (20, 20, 26)
WHITE_BGR: Tuple[int, int, int] = (255, 255, 255)
SKY_TOP_BGR: Tuple[int, int, int] = rgb(74, 158, 236)
SKY_MID_BGR: Tuple[int, int, int] = rgb(142, 206, 248)
SKY_HORIZON_BGR: Tuple[int, int, int] = rgb(236, 244, 224)

CALLOUT_YELLOW_BGR: Tuple[int, int, int] = rgb(255, 224, 52)
CALLOUT_CREAM_BGR: Tuple[int, int, int] = rgb(255, 240, 120)
CALLOUT_RED_BGR: Tuple[int, int, int] = rgb(255, 88, 72)
CALLOUT_ANGER_BGR: Tuple[int, int, int] = rgb(255, 78, 64)
CALLOUT_ORANGE_BGR: Tuple[int, int, int] = rgb(255, 148, 48)
CALLOUT_CYAN_BGR: Tuple[int, int, int] = rgb(110, 225, 255)
CALLOUT_PINK_BGR: Tuple[int, int, int] = rgb(255, 118, 172)

# --- Post-Processing Constants ---
BLOOM_GAIN_DEFAULT: float = 0.56
BLOOM_THRESHOLD: Tuple[int, int, int, int] = (205, 205, 205, 0)
VIGNETTE_STRENGTH: float = 0.15
VIGNETTE_FLOOR: float = 0.78
WARM_GRADE_BGR: Tuple[float, float, float] = (0.97, 1.01, 1.04)

# --- Audio Constants ---
AUDIO_SAMPLE_RATE: int = 48000
MUSIC_BPM: float = 136.0
MASTER_AUDIO_DRIVE: float = 0.92
MUSIC_PAUSE_WINDOW: Tuple[float, float] = (12.35, 13.15)
MUSIC_CUTOFF_SEC: float = 14.90

# --- Font Search Paths ---
COMIC_FONT_CANDIDATES: Tuple[str, ...] = (
    "/usr/share/fonts/truetype/freefont/FreeSansBoldOblique.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
    "DejaVuSans-Bold.ttf",
)

# --- Character Style Definitions ---
@dataclass(frozen=True)
class CharacterStyle:
    role: str
    scale: float
    head_r: float
    head_fill: Tuple[int, int, int]
    head_shadow: Tuple[int, int, int]
    blush: Tuple[int, int, int]
    iris: Tuple[int, int, int]
    hair: Tuple[int, int, int]
    limb_color: Tuple[int, int, int]
    hand_color: Tuple[int, int, int]
    torso_top_w: float
    torso_bot_w: float
    primary_color: Tuple[int, int, int]
    secondary_color: Tuple[int, int, int]
    pants_color: Tuple[int, int, int]
    shoe_color: Tuple[int, int, int]
    shoe_accent: Tuple[int, int, int]
    shoe_sole: Tuple[int, int, int]
    hat_type: Optional[str]
    hat_color: Tuple[int, int, int]
    hat_brim: Tuple[int, int, int] = (24, 26, 32)


CHARACTER_STYLES: Dict[str, CharacterStyle] = {
    "dash": CharacterStyle(
        role="dash",
        scale=1.0,
        head_r=26.0,
        head_fill=rgb(255, 238, 224),
        head_shadow=rgb(232, 202, 188),
        blush=rgb(252, 165, 165),
        iris=rgb(225, 132, 34),
        hair=rgb(38, 28, 26),
        limb_color=rgb(24, 24, 30),
        hand_color=rgb(255, 236, 222),
        torso_top_w=18.0,
        torso_bot_w=14.0,
        primary_color=rgb(235, 48, 56),     # Red hoodie
        secondary_color=rgb(172, 28, 36),   # Shaded hood/pocket
        pants_color=rgb(42, 98, 202),       # Blue athletic shorts
        shoe_color=rgb(228, 42, 52),
        shoe_accent=rgb(252, 252, 255),
        shoe_sole=rgb(248, 248, 252),
        hat_type="cap_back",
        hat_color=rgb(222, 38, 46),
        hat_brim=rgb(32, 34, 42),
    ),
    "cop": CharacterStyle(
        role="cop",
        scale=1.09,
        head_r=26.5,
        head_fill=rgb(252, 230, 212),
        head_shadow=rgb(224, 192, 174),
        blush=rgb(242, 138, 128),
        iris=rgb(56, 118, 192),
        hair=rgb(64, 48, 38),
        limb_color=rgb(24, 24, 30),
        hand_color=rgb(250, 228, 210),
        torso_top_w=22.0,
        torso_bot_w=16.0,
        primary_color=rgb(38, 66, 132),     # Police navy shirt
        secondary_color=rgb(24, 42, 88),    # Shaded sleeve/back
        pants_color=rgb(28, 46, 92),
        shoe_color=rgb(32, 34, 40),
        shoe_accent=rgb(64, 68, 78),
        shoe_sole=rgb(58, 62, 70),
        hat_type="police",
        hat_color=rgb(36, 62, 122),
        hat_brim=rgb(20, 22, 28),
    ),
    "benny": CharacterStyle(
        role="benny",
        scale=0.98,
        head_r=24.5,
        head_fill=rgb(255, 236, 220),
        head_shadow=rgb(232, 200, 185),
        blush=rgb(250, 152, 152),
        iris=rgb(54, 162, 92),
        hair=rgb(118, 74, 42),
        limb_color=rgb(24, 24, 30),
        hand_color=rgb(252, 234, 218),
        torso_top_w=17.0,
        torso_bot_w=14.0,
        primary_color=rgb(42, 156, 92),     # Green varsity body
        secondary_color=rgb(242, 235, 214), # Cream varsity sleeves
        pants_color=rgb(184, 152, 100),     # Khakis
        shoe_color=rgb(244, 132, 36),
        shoe_accent=rgb(252, 246, 232),
        shoe_sole=rgb(248, 248, 250),
        hat_type="beanie",
        hat_color=rgb(246, 188, 42),
        hat_brim=rgb(216, 152, 28),
    ),
}

Point2D = Tuple[float, float]
Px2D = Tuple[int, int]
ColorBGR = Tuple[int, int, int]


# ==============================================================================
# 2. MATH, EASING & ANALYTICAL 2-BONE INVERSE KINEMATICS
# ==============================================================================

def clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_pt(p1: Point2D, p2: Point2D, t: float) -> Point2D:
    return (p1[0] + (p2[0] - p1[0]) * t, p1[1] + (p2[1] - p1[1]) * t)


def smoothstep(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ease_out_cubic(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    return 1.0 - (1.0 - t) ** 3


def ease_in_cubic(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    return t ** 3


def ease_out_expo(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    return 1.0 if t >= 1.0 else 1.0 - (2.0 ** (-10.0 * t))


def rot_offset(origin: Point2D, local_x: float, local_y: float, angle_rad: float) -> Point2D:
    """Rotate a local offset around an origin in y-down 2D space."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return (origin[0] + local_x * c - local_y * s, origin[1] + local_x * s + local_y * c)


def fk_point(origin: Point2D, angle_rad: float, length: float) -> Point2D:
    return (origin[0] + math.cos(angle_rad) * length, origin[1] + math.sin(angle_rad) * length)


def solve_ik_2bone(root: Point2D, target: Point2D, l1: float, l2: float, bend_dir: int = 1) -> Tuple[Point2D, Point2D]:
    """
    Analytical 2-bone 2D IK solver in y-down screen coordinates.
    `bend_dir` (+1 or -1) selects which side of root->target the mid joint bends toward.
    """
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


def shade_bgr(bgr: ColorBGR, factor: float = 0.76, cool_shift: int = 12) -> ColorBGR:
    """Derive a cool-tinted cel shadow color (avoids muddy gray darkening)."""
    b, g, r = bgr
    return (
        int(clamp(b * factor + cool_shift, 0, 255)),
        int(clamp(g * factor * 0.96 + cool_shift * 0.3, 0, 255)),
        int(clamp(r * factor * 0.90, 0, 255)),
    )


def warm_rim_bgr(bgr: ColorBGR, boost: float = 1.18) -> ColorBGR:
    """Derive a warm sunlit rim-highlight color."""
    b, g, r = bgr
    return (
        int(clamp(b * (boost * 0.95) + 10, 0, 255)),
        int(clamp(g * boost + 20, 0, 255)),
        int(clamp(r * (boost * 1.04) + 28, 0, 255)),
    )


# ==============================================================================
# 3. VIRTUAL 2D CAMERA (PAN, ZOOM, PARALLAX, DUTCH TILT, SHAKE)
# ==============================================================================

class Camera:
    """Projects world-space coordinates to supersampled pixel space with parallax & shake."""

    def __init__(self, width: int = VIDEO_WIDTH, height: int = VIDEO_HEIGHT, ss: int = SUPERSAMPLE_FACTOR) -> None:
        self.w = width
        self.h = height
        self.ss = ss
        self.cx = width * 0.5
        self.cy = height * 0.5
        self.x = WORLD_CENTER_X
        self.y = 380.0
        self.zoom = 1.0
        self.rot_deg = 0.0
        self.shake_x = 0.0
        self.shake_y = 0.0

    def configure(self, x: float, y: float, zoom: float, rot_deg: float, shake_amp: float, rng: np.random.RandomState) -> None:
        self.x = x
        self.y = y
        self.zoom = zoom
        self.rot_deg = rot_deg
        if shake_amp > 0.1:
            self.shake_x = float(rng.uniform(-1.0, 1.0) * shake_amp)
            self.shake_y = float(rng.uniform(-1.0, 1.0) * shake_amp)
        else:
            self.shake_x = 0.0
            self.shake_y = 0.0

    def world_to_px(self, wx: float, wy: float, parallax: float = 1.0) -> Point2D:
        cam_x = self.x * parallax + (1.0 - parallax) * WORLD_CENTER_X
        cam_y = self.y * parallax + (1.0 - parallax) * WORLD_CENTER_Y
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


# ==============================================================================
# 4. DRY VECTOR & CEL-SHADING PRIMITIVES
# ==============================================================================

class CanvasDraw:
    """Stateless vector & ROI-blending drawing primitives shared across all renderers."""

    @staticmethod
    def blend_roi(
        canvas: np.ndarray,
        x1: int, y1: int, x2: int, y2: int,
        draw_fn: Callable[[np.ndarray, int, int], None],
        alpha: float,
    ) -> None:
        """Crop to local bounding ROI, execute `draw_fn(overlay, ox, oy)`, and alpha-blend back."""
        h_px, w_px = canvas.shape[:2]
        cx1, cy1 = max(0, x1), max(0, y1)
        cx2, cy2 = min(w_px, x2), min(h_px, y2)
        if cx2 <= cx1 or cy2 <= cy1 or alpha <= 0.01:
            return
        roi = canvas[cy1:cy2, cx1:cx2]
        overlay = roi.copy()
        draw_fn(overlay, cx1, cy1)
        cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)

    @classmethod
    def blend_poly(cls, canvas: np.ndarray, pts: np.ndarray, color_bgr: ColorBGR, alpha: float = 1.0) -> None:
        if alpha >= 0.999:
            cv2.fillPoly(canvas, [pts], color_bgr, lineType=cv2.LINE_AA)
            return
        if len(pts) < 3:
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
        if alpha >= 0.999:
            cv2.ellipse(canvas, center, axes, angle, 0, 360, color_bgr, -1, lineType=cv2.LINE_AA)
            return
        r_max = max(axes[0], axes[1]) + 6
        cls.blend_roi(
            canvas,
            center[0] - r_max, center[1] - r_max, center[0] + r_max, center[1] + r_max,
            lambda ov, ox, oy: cv2.ellipse(
                ov, (center[0] - ox, center[1] - oy), axes, angle, 0, 360, color_bgr, -1, lineType=cv2.LINE_AA
            ),
            alpha,
        )

    @staticmethod
    def capsule_world(
        canvas: np.ndarray, cam: Camera, p1: Point2D, p2: Point2D,
        radius_w: float, fill_bgr: ColorBGR, outline_bgr: ColorBGR = INK_BGR, outline_w: float = 3.2,
    ) -> None:
        q1, q2 = cam.pt(*p1), cam.pt(*p2)
        r_in = max(2, cam.scale(radius_w))
        if outline_w > 0:
            ow = max(2, cam.scale(outline_w))
            cv2.line(canvas, q1, q2, outline_bgr, (r_in + ow) * 2, lineType=cv2.LINE_AA)
        cv2.line(canvas, q1, q2, fill_bgr, r_in * 2, lineType=cv2.LINE_AA)

    @staticmethod
    def capsule_chain_cel(
        canvas: np.ndarray, cam: Camera, pts_w: Sequence[Point2D], radii_w: Sequence[float],
        fill_bgr: ColorBGR, outline_bgr: ColorBGR = INK_BGR, outline_w: float = 3.2,
    ) -> None:
        """
        Draws a seamless multi-segment cel-shaded limb (e.g. thigh+shin) in 3 ordered passes
        (outlines -> lit fills -> inner shadow ridge) so joints never show internal overlap lines.
        """
        q_pts = [cam.pt(*p) for p in pts_w]
        r_ins = [max(2, cam.scale(r)) for r in radii_w]
        ow = max(2, cam.scale(outline_w)) if outline_w > 0 else 0

        if ow > 0:
            for i in range(len(q_pts) - 1):
                cv2.line(canvas, q_pts[i], q_pts[i + 1], outline_bgr, (r_ins[i] + ow) * 2, lineType=cv2.LINE_AA)
        for i in range(len(q_pts) - 1):
            cv2.line(canvas, q_pts[i], q_pts[i + 1], fill_bgr, r_ins[i] * 2, lineType=cv2.LINE_AA)

        shad_col = shade_bgr(fill_bgr, 0.76)
        for i in range(len(q_pts) - 1):
            r_in = r_ins[i]
            if r_in >= 6:
                sh_r = max(1, int(r_in * 0.52))
                off = max(1, int(r_in * 0.36))
                a = (q_pts[i][0] + off, q_pts[i][1] + off)
                b = (q_pts[i + 1][0] + off, q_pts[i + 1][1] + off)
                cv2.line(canvas, a, b, shad_col, sh_r * 2, lineType=cv2.LINE_AA)

    @classmethod
    def capsule_cel(
        cls, canvas: np.ndarray, cam: Camera, p1: Point2D, p2: Point2D,
        radius_w: float, fill_bgr: ColorBGR, outline_bgr: ColorBGR = INK_BGR, outline_w: float = 3.2,
    ) -> None:
        cls.capsule_chain_cel(canvas, cam, [p1, p2], [radius_w], fill_bgr, outline_bgr=outline_bgr, outline_w=outline_w)

    @staticmethod
    def poly_outlined(
        canvas: np.ndarray, cam: Camera, world_pts: Sequence[Point2D],
        fill_bgr: ColorBGR, outline_bgr: ColorBGR = INK_BGR, outline_w: float = 3.2, parallax: float = 1.0,
    ) -> None:
        pts = cam.pts(world_pts, parallax=parallax)
        cv2.fillPoly(canvas, [pts], fill_bgr, lineType=cv2.LINE_AA)
        if outline_w > 0:
            ow = max(1, cam.scale(outline_w))
            cv2.polylines(canvas, [pts], True, outline_bgr, ow, lineType=cv2.LINE_AA)

    @staticmethod
    def poly_cel(
        canvas: np.ndarray, cam: Camera, world_pts: Sequence[Point2D], fill_bgr: ColorBGR,
        shadow_world_pts: Optional[Sequence[Point2D]] = None,
        rim_world_pts: Optional[Sequence[Point2D]] = None,
        outline_bgr: ColorBGR = INK_BGR, outline_w: float = 3.2,
    ) -> None:
        pts = cam.pts(world_pts)
        cv2.fillPoly(canvas, [pts], fill_bgr, lineType=cv2.LINE_AA)
        if shadow_world_pts is not None:
            cv2.fillPoly(canvas, [cam.pts(shadow_world_pts)], shade_bgr(fill_bgr, 0.76), lineType=cv2.LINE_AA)
        if rim_world_pts is not None:
            cv2.polylines(canvas, [cam.pts(rim_world_pts)], False, warm_rim_bgr(fill_bgr, 1.18), max(2, cam.scale(2.2)), lineType=cv2.LINE_AA)
        if outline_w > 0:
            cv2.polylines(canvas, [pts], True, outline_bgr, max(1, cam.scale(outline_w)), lineType=cv2.LINE_AA)

    @staticmethod
    def circle_outlined(
        canvas: np.ndarray, cam: Camera, center_w: Point2D, radius_w: float,
        fill_bgr: ColorBGR, outline_bgr: ColorBGR = INK_BGR, outline_w: float = 3.2, parallax: float = 1.0,
    ) -> None:
        c = cam.pt(*center_w, parallax=parallax)
        r = max(1, cam.scale(radius_w))
        cv2.circle(canvas, c, r, fill_bgr, -1, lineType=cv2.LINE_AA)
        if outline_w > 0:
            cv2.circle(canvas, c, r, outline_bgr, max(1, cam.scale(outline_w)), lineType=cv2.LINE_AA)


# ==============================================================================
# 5. CHARACTER RIG, EXPRESSIVE FACES, COSTUMES & DIRECTIONAL SHADOWS
# ==============================================================================

class CharacterRenderer:
    """Computes 2-bone IK skeletons and renders dressed, expressive cartoon characters."""

    @staticmethod
    def compute_rig_joints(hip: Point2D, pose: Dict[str, Any], style: CharacterStyle, facing: int = 1) -> Dict[str, Any]:
        sc = style.scale
        torso_len = 52.0 * sc
        neck_len = 11.0 * sc
        upper_arm = 32.0 * sc
        forearm = 30.0 * sc
        thigh = 38.0 * sc
        shin = 38.0 * sc

        lean = pose.get("spine_lean", 0.0) * facing
        spine_dir = -math.pi * 0.5 + lean
        chest = fk_point(hip, spine_dir, torso_len)
        neck = fk_point(chest, spine_dir, neck_len)
        head_tilt = pose.get("head_tilt", 0.0) * facing
        head_c = fk_point(neck, spine_dir + head_tilt * 0.5, style.head_r * sc * 0.78)

        sh_front = (chest[0] + facing * 4.5 * sc, chest[1] + 4.0 * sc)
        sh_back = (chest[0] - facing * 4.5 * sc, chest[1] + 3.0 * sc)
        hip_front = (hip[0] + facing * 3.0 * sc, hip[1])
        hip_back = (hip[0] - facing * 3.0 * sc, hip[1])

        knee_bend = pose.get("knee_bend_sign", -facing)

        def resolve_leg(h_pt: Point2D, target_key: str, fk_key: str) -> Tuple[Point2D, Point2D]:
            tgt = pose.get(target_key)
            if tgt is not None:
                return solve_ik_2bone(h_pt, tgt, thigh, shin, bend_dir=knee_bend)
            ang1, ang2 = pose.get(fk_key, (math.pi * 0.5, math.pi * 0.5))
            if facing < 0:
                ang1, ang2 = math.pi - ang1, math.pi - ang2
            knee = fk_point(h_pt, ang1, thigh)
            return knee, fk_point(knee, ang2, shin)

        b_knee, b_foot = resolve_leg(hip_back, "b_foot", "b_leg_fk")
        f_knee, f_foot = resolve_leg(hip_front, "f_foot", "f_leg_fk")

        default_elbow_bend = pose.get("elbow_bend_sign", facing)

        def auto_elbow_bend(s_pt: Point2D, tgt: Optional[Point2D]) -> int:
            if tgt is None:
                return default_elbow_bend
            dx, dy = tgt[0] - s_pt[0], tgt[1] - s_pt[1]
            if abs(dx) > abs(dy) * 1.15:
                return 1 if dx >= 0 else -1
 [O           return default_elbow_bend

        def resolve_arm(s_pt: Point2D, target_key: str, fk_key: str, bend_key: str) -> Tuple[Point2D, Point2D]:
            tgt = pose.get(target_key)
            bend = pose.get(bend_key, auto_elbow_bend(s_pt, tgt))
            if tgt is not None:
                return solve_ik_2bone(s_pt, tgt, upper_arm, forearm, bend_dir=bend)
            ang1, ang2 = pose.get(fk_key, (math.pi * 0.55, math.pi * 0.35))
            if facing < 0:
                ang1, ang2 = math.pi - ang1, math.pi - ang2
            elbow = fk_point(s_pt, ang1, upper_arm)
            return elbow, fk_point(elbow, ang2, forearm)

        b_elbow, b_hand = resolve_arm(sh_back, "b_hand", "b_arm_fk", "b_elbow_bend")
        f_elbow, f_hand = resolve_arm(sh_front, "f_hand", "f_arm_fk", "f_elbow_bend")

        return {
            "hip": hip,
            "chest": chest,
            "neck": neck,
            "head_c": head_c,
            "head_angle": spine_dir + math.pi * 0.5 + head_tilt,
            "spine_angle": spine_dir + math.pi * 0.5,
            "sh_back": sh_back, "b_elbow": b_elbow, "b_hand": b_hand,
            "sh_front": sh_front, "f_elbow": f_elbow, "f_hand": f_hand,
            "hip_back": hip_back, "b_knee": b_knee, "b_foot": b_foot,
            "hip_front": hip_front, "f_knee": f_knee, "f_foot": f_foot,
        }

    @staticmethod
    def draw_donut(canvas: np.ndarray, cam: Camera, center_w: Point2D, angle_deg: float = 0.0, scale: float = 1.0) -> None:
        c = cam.pt(*center_w)
        r_outer = max(4, cam.scale(18 * scale))
        r_inner = max(2, cam.scale(5.5 * scale))
        ow = max(2, cam.scale(2.8))

        cv2.circle(canvas, c, r_outer, rgb(228, 174, 102), -1, lineType=cv2.LINE_AA)
        cv2.ellipse(canvas, c, (r_outer, r_outer), 0, 15, 155, rgb(188, 134, 72), max(2, int(r_outer * 0.25)), lineType=cv2.LINE_AA)
        r_fr = max(3, int(r_outer * 0.86))
        cv2.circle(canvas, c, r_fr, rgb(248, 114, 172), -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, c, r_outer, INK_BGR, ow, lineType=cv2.LINE_AA)
        cv2.ellipse(canvas, c, (int(r_fr * 0.72), int(r_fr * 0.72)), 0, 200, 290, (255, 226, 242), max(2, cam.scale(2.6)), lineType=cv2.LINE_AA)
        cv2.circle(canvas, c, r_inner, rgb(212, 234, 248), -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, c, r_inner, INK_BGR, max(1, int(ow * 0.8)), lineType=cv2.LINE_AA)

        sp_colors = (rgb(255, 234, 60), rgb(82, 224, 255), WHITE_BGR, rgb(130, 245, 110))
        for k in range(7):
            a = math.radians(angle_deg + k * 51.4)
            sx = center_w[0] + math.cos(a) * 10.8 * scale
            sy = center_w[1] + math.sin(a) * 10.8 * scale
            p1 = cam.pt(sx - math.sin(a) * 2.6 * scale, sy + math.cos(a) * 2.6 * scale)
            p2 = cam.pt(sx + math.sin(a) * 2.6 * scale, sy - math.cos(a) * 2.6 * scale)
            cv2.line(canvas, p1, p2, sp_colors[k % len(sp_colors)], max(2, cam.scale(2.3)), lineType=cv2.LINE_AA)

    @staticmethod
    def _draw_hand(
        canvas: np.ndarray, cam: Camera, hand_pt: Point2D, forearm_pt: Point2D,
        fill_bgr: ColorBGR, gesture: str = "fist", facing: int = 1, scale: float = 1.0,
    ) -> None:
        ang = math.atan2(hand_pt[1] - forearm_pt[1], hand_pt[0] - forearm_pt[0])
        s = scale
        if gesture == "point":
            palm = [
                rot_offset(hand_pt, -5 * s * facing, -5 * s, 0),
                rot_offset(hand_pt, 5 * s * facing, -6 * s, 0),
                rot_offset(hand_pt, 14 * s * facing, -5 * s, 0),
                rot_offset(hand_pt, 14 * s * facing, -1 * s, 0),
                rot_offset(hand_pt, 5 * s * facing, 0 * s, 0),
                rot_offset(hand_pt, 5 * s * facing, 6 * s, 0),
                rot_offset(hand_pt, -5 * s * facing, 6 * s, 0),
            ]
            thumb = [
                (hand_pt[0] - 2 * s * facing, hand_pt[1] - 4 * s),
                (hand_pt[0] + 1 * s * facing, hand_pt[1] - 12 * s),
                (hand_pt[0] + 4 * s * facing, hand_pt[1] - 11 * s),
                (hand_pt[0] + 4 * s * facing, hand_pt[1] - 4 * s),
            ]
            CanvasDraw.poly_outlined(canvas, cam, thumb, fill_bgr, outline_w=2.4)
            CanvasDraw.poly_outlined(canvas, cam, palm, fill_bgr, outline_w=2.6)
        elif gesture == "open":
            c = cam.pt(*hand_pt)
            r = max(3, cam.scale(6.0 * s))
            for da in (-0.85, -0.35, 0.15, 0.65):
                tip = fk_point(hand_pt, ang + da * facing, 9.5 * s)
                CanvasDraw.capsule_world(canvas, cam, hand_pt, tip, 1.9 * s, fill_bgr, outline_w=1.8)
            cv2.circle(canvas, c, r, fill_bgr, -1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, c, r, INK_BGR, max(1, cam.scale(2.4)), lineType=cv2.LINE_AA)
        else:
            c = cam.pt(*hand_pt)
            r = max(3, cam.scale(6.2 * s))
            cv2.circle(canvas, c, r, fill_bgr, -1, lineType=cv2.LINE_AA)
            cv2.ellipse(
                canvas, (c[0] + cam.scale(1.0), c[1] + cam.scale(1.0)),
                (max(2, int(r * 0.72)), max(2, int(r * 0.72))), 0, 15, 165,
                shade_bgr(fill_bgr, 0.84), -1, lineType=cv2.LINE_AA,
            )
            cv2.circle(canvas, c, r, INK_BGR, max(2, cam.scale(2.5)), lineType=cv2.LINE_AA)

    @staticmethod
    def _draw_shoe(
        canvas: np.ndarray, cam: Camera, foot_pt: Point2D, style: CharacterStyle,
        facing: int = 1, foot_angle: float = 0.0,
    ) -> None:
        s = style.scale
        pts_local = [(-7.5 * s, -4.5 * s), (8 * s, -3.5 * s), (19 * s, 2.5 * s), (19.5 * s, 8.5 * s), (-8.5 * s, 8.5 * s), (-9.5 * s, 2 * s)]
        shad_local = [(-8.5 * s, 2 * s), (18.5 * s, 2.5 * s), (19.5 * s, 6 * s), (-8.5 * s, 6 * s)]
        sole_local = [(-8.5 * s, 5.2 * s), (19.2 * s, 5.2 * s), (19.5 * s, 8.8 * s), (-8.5 * s, 8.8 * s)]
        stripe_local = [(2 * s, -2.5 * s), (6 * s, -2.0 * s), (10 * s, 5.0 * s), (6 * s, 5.0 * s)]

        tilt = foot_angle * facing
        ca, sa = math.cos(tilt), math.sin(tilt)

        def xform(pts: Sequence[Point2D]) -> List[Point2D]:
            return [
                (foot_pt[0] + (lx * facing) * ca - ly * sa, foot_pt[1] + (lx * facing) * sa + ly * ca)
                for lx, ly in pts
            ]

        CanvasDraw.poly_cel(canvas, cam, xform(pts_local), style.shoe_color, shadow_world_pts=xform(shad_local), outline_w=3.0)
        if style.role != "cop":
            CanvasDraw.poly_outlined(canvas, cam, xform(stripe_local), style.shoe_accent, outline_w=1.4)
        CanvasDraw.poly_outlined(canvas, cam, xform(sole_local), style.shoe_sole, outline_w=2.0)

    @staticmethod
    def _draw_hat(
        canvas: np.ndarray, cam: Camera, head_c: Point2D, head_r: float, head_angle: float,
        facing: int, style: CharacterStyle, hat_pop: float = 0.0, hat_tilt: float = 0.0,
    ) -> None:
        if style.hat_type is None:
            return
        ang = head_angle + hat_tilt * facing
        anchor = rot_offset(head_c, 0, -head_r * 0.65 - hat_pop, head_angle)

        def wp(lx: float, ly: float) -> Point2D:
            return rot_offset(anchor, lx * facing, ly, ang)

        if style.hat_type == "cap_back":
            crown = [wp(-head_r * 0.94, 6), wp(-head_r * 0.80, -14), wp(0, -18), wp(head_r * 0.78, -12), wp(head_r * 0.90, 6)]
            c_shad = [wp(0, -18), wp(head_r * 0.78, -12), wp(head_r * 0.90, 6), wp(head_r * 0.1, 6)]
            c_rim = [wp(-head_r * 0.85, 2), wp(-head_r * 0.75, -12), wp(-0.1 * head_r, -16)]
            brim = [wp(-head_r * 0.85, 2), wp(-head_r * 1.58, 6), wp(-head_r * 1.50, 11.5), wp(-head_r * 0.75, 7)]
            CanvasDraw.poly_cel(canvas, cam, crown, style.hat_color, shadow_world_pts=c_shad, rim_world_pts=c_rim, outline_w=3.2)
            CanvasDraw.poly_outlined(canvas, cam, brim, style.hat_brim, outline_w=2.8)
            CanvasDraw.circle_outlined(canvas, cam, wp(0, -18), 3.0, style.hat_brim, outline_w=1.8)

        elif style.hat_type == "police":
            crown = [wp(-head_r * 1.04, -4), wp(-head_r * 1.18, -21), wp(0, -26), wp(head_r * 1.18, -19), wp(head_r * 1.0, -2)]
            c_shad = [wp(head_r * 0.1, -24), wp(head_r * 1.18, -19), wp(head_r * 1.0, -2), wp(head_r * 0.1, -2)]
            c_rim = [wp(-head_r * 1.12, -19), wp(-head_r * 0.2, -24), wp(head_r * 0.6, -21)]
            band = [wp(-head_r * 0.98, -4), wp(head_r * 1.0, -2), wp(head_r * 0.96, 5), wp(-head_r * 0.96, 5)]
            visor = [wp(head_r * 0.55, 3), wp(head_r * 1.46, 7), wp(head_r * 1.28, 12), wp(head_r * 0.35, 6)]
            badge = [wp(head_r * 0.24, -18), wp(head_r * 0.56, -16), wp(head_r * 0.49, -6), wp(head_r * 0.22, -6)]
            CanvasDraw.poly_cel(canvas, cam, crown, style.hat_color, shadow_world_pts=c_shad, rim_world_pts=c_rim, outline_w=3.2)
            CanvasDraw.poly_outlined(canvas, cam, band, rgb(24, 28, 38), outline_w=2.4)
            CanvasDraw.poly_outlined(canvas, cam, visor, style.hat_brim, outline_w=2.6)
            cv2.line(canvas, cam.pt(*wp(head_r * 0.72, 5.5)), cam.pt(*wp(head_r * 1.18, 7.5)),
                     rgb(145, 165, 195), max(1, cam.scale(1.8)), lineType=cv2.LINE_AA)
            CanvasDraw.poly_outlined(canvas, cam, badge, rgb(252, 212, 52), outline_w=1.8)

        elif style.hat_type == "beanie":
            dome = [wp(-head_r * 0.96, 5), wp(-head_r * 0.86, -16), wp(0, -22), wp(head_r * 0.84, -16), wp(head_r * 0.95, 5)]
            d_shad = [wp(head_r * 0.1, -20), wp(head_r * 0.84, -16), wp(head_r * 0.95, 5), wp(head_r * 0.1, 5)]
            cuff = [wp(-head_r * 1.02, 2), wp(head_r * 1.0, 2), wp(head_r * 0.98, 10.5), wp(-head_r * 1.0, 10.5)]
            CanvasDraw.poly_cel(canvas, cam, dome, style.hat_color, shadow_world_pts=d_shad, outline_w=3.0)
            CanvasDraw.poly_outlined(canvas, cam, cuff, style.hat_brim, outline_w=2.6)
            for rx_k in (-0.6, -0.2, 0.2, 0.6):
                cv2.line(canvas, cam.pt(*wp(head_r * rx_k, 3)), cam.pt(*wp(head_r * rx_k, 9.5)),
                         rgb(175, 118, 18), max(1, cam.scale(1.8)), lineType=cv2.LINE_AA)
            CanvasDraw.circle_outlined(canvas, cam, wp(0, -24.5), 6.0, style.hat_color, outline_w=2.5)

    @classmethod
    def _draw_face_and_head(
        cls, canvas: np.ndarray, cam: Camera, head_c: Point2D, head_r: float, head_angle: float,
        facing: int, style: CharacterStyle, emotion: str = "neutral", look_offset: Point2D = (0.0, 0.0),
        blink: bool = False, has_shades: bool = False, shades_glint: float = 0.0,
        sweat: float = 0.0, flushed: float = 0.0, squash: Point2D = (1.0, 1.0),
        hat_pop: float = 0.0, hat_tilt: float = 0.0, hide_hat: bool = False,
    ) -> None:
        role = style.role
        ang_deg = math.degrees(head_angle) + cam.rot_deg
        ow = max(2, cam.scale(2.8))

        def wp(lx: float, ly: float) -> Point2D:
            return rot_offset(head_c, lx * facing, ly, head_angle)

        def px(lx: float, ly: float) -> Px2D:
            return cam.pt(*wp(lx, ly))

        # 1. Ear
        ear_px = cam.pt(*wp(-head_r * 0.88, head_r * 0.06))
        ear_rx, ear_ry = max(2, cam.scale(head_r * 0.19)), max(3, cam.scale(head_r * 0.26))
        cv2.ellipse(canvas, ear_px, (ear_rx, ear_ry), ang_deg, 0, 360, style.head_shadow, -1, lineType=cv2.LINE_AA)
        cv2.ellipse(canvas, ear_px, (ear_rx, ear_ry), ang_deg, 0, 360, INK_BGR, max(1, cam.scale(2.5)), lineType=cv2.LINE_AA)

        # 2. Clipped cel-shaded head sphere with warm highlight + anger flush
        hc_px = cam.pt(*head_c)
        rx = max(4, int(round(head_r * squash[0] * cam.zoom * cam.ss)))
        ry = max(4, int(round(head_r * squash[1] * cam.zoom * cam.ss)))

        head_base = style.head_fill
        if flushed > 0.05:
            b, g, r = head_base
            head_base = (int(lerp(b, 155, flushed * 0.65)), int(lerp(g, 138, flushed * 0.65)), int(lerp(r, 255, flushed * 0.65)))

        h_px, w_px = canvas.shape[:2]
        pad = max(rx, ry) + cam.scale(8)
        x1, y1 = max(0, hc_px[0] - pad), max(0, hc_px[1] - pad)
        x2, y2 = min(w_px, hc_px[0] + pad), min(h_px, hc_px[1] + pad)
        if x2 > x1 and y2 > y1:
            roi = canvas[y1:y2, x1:x2]
            lc = (hc_px[0] - x1, hc_px[1] - y1)
            mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
            cv2.ellipse(mask, lc, (rx, ry), ang_deg, 0, 360, 255, -1, lineType=cv2.LINE_AA)
            shad_col = style.head_shadow if flushed < 0.1 else shade_bgr(head_base, 0.80)
            head_layer = np.full_like(roi, shad_col)
            cv2.ellipse(
                head_layer, (lc[0] - int(rx * 0.20), lc[1] - int(ry * 0.18)),
                (int(rx * 0.92), int(ry * 0.92)), ang_deg, 0, 360, head_base, -1, lineType=cv2.LINE_AA,
            )
            cv2.ellipse(
                head_layer, (lc[0] - int(rx * 0.28), lc[1] - int(ry * 0.42)),
                (max(2, int(rx * 0.36)), max(2, int(ry * 0.18))), ang_deg - 25, 0, 360,
                (242, 249, 255), -1, lineType=cv2.LINE_AA,
            )
            m_f = mask.astype(np.float32)[:, :, None] / 255.0
            roi[:] = np.clip(head_layer.astype(np.float32) * m_f + roi.astype(np.float32) * (1.0 - m_f), 0, 255).astype(np.uint8)

        # 3. Unified curly hair crown for Benny (underneath head outline)
        if role == "benny":
            curls = ((-0.45, -0.54, 9.2), (-0.10, -0.76, 11.2), (0.32, -0.72, 10.4), (0.62, -0.50, 8.0), (0.42, -0.46, 7.0))
            ow_h = max(1, cam.scale(2.2))
            for cx_b, cy_b, br in curls:
                cv2.circle(canvas, px(head_r * cx_b, head_r * cy_b), max(2, cam.scale(br) + ow_h), INK_BGR, -1, lineType=cv2.LINE_AA)
            for cx_b, cy_b, br in curls:
                cv2.circle(canvas, px(head_r * cx_b, head_r * cy_b), max(2, cam.scale(br)), style.hair, -1, lineType=cv2.LINE_AA)

        cv2.ellipse(canvas, hc_px, (rx, ry), ang_deg, 0, 360, INK_BGR, max(2, cam.scale(3.6)), lineType=cv2.LINE_AA)

        if role == "dash":
            bangs = [
                wp(head_r * 0.12, -head_r * 0.56), wp(head_r * 0.68, -head_r * 0.60),
                wp(head_r * 0.94, -head_r * 0.34), wp(head_r * 0.60, -head_r * 0.40),
                wp(head_r * 0.74, -head_r * 0.22), wp(head_r * 0.40, -head_r * 0.38),
                wp(head_r * 0.18, -head_r * 0.46),
            ]
            CanvasDraw.poly_outlined(canvas, cam, bangs, style.hair, outline_w=2.2)
        elif role == "cop":
            sb = [wp(-head_r * 0.66, -head_r * 0.44), wp(-head_r * 0.48, -head_r * 0.44),
                  wp(-head_r * 0.52, -head_r * 0.04), wp(-head_r * 0.68, -head_r * 0.06)]
            CanvasDraw.poly_outlined(canvas, cam, sb, style.hair, outline_w=2.0)

        # 4. Cheek blush
        fx_off = head_r * 0.22
        CanvasDraw.blend_ellipse(
            canvas, px(fx_off + head_r * 0.20, head_r * 0.16),
            (max(2, cam.scale(5.2)), max(2, cam.scale(3.0))), ang_deg,
            style.blush, alpha=0.45 if flushed < 0.1 else 0.70,
        )

        # 5. Eyes (colored irises, twin catchlights, eyelid shadow, emotional states)
        eye_l = (fx_off - head_r * 0.22, -head_r * 0.12)
        eye_r = (fx_off + head_r * 0.34, -head_r * 0.12)

        if emotion == "dizzy":
            for ex, ey in (eye_l, eye_r):
                c = px(ex, ey)
                r1 = max(3, cam.scale(head_r * 0.22))
                cv2.circle(canvas, c, r1, WHITE_BGR, -1, lineType=cv2.LINE_AA)
                cv2.circle(canvas, c, r1, INK_BGR, ow, lineType=cv2.LINE_AA)
                cv2.circle(canvas, c, max(2, int(r1 * 0.58)), INK_BGR, max(1, ow - 1), lineType=cv2.LINE_AA)
                cv2.circle(canvas, c, max(1, int(r1 * 0.22)), INK_BGR, -1, lineType=cv2.LINE_AA)
        elif emotion == "hit":
            for idx, (ex, ey) in enumerate((eye_l, eye_r)):
                sgn = 1 if idx == 0 else -1
                cv2.line(canvas, px(ex - 4.5 * sgn, ey - 4.5), px(ex + 3.5 * sgn, ey), INK_BGR, ow + 1, lineType=cv2.LINE_AA)
                cv2.line(canvas, px(ex + 3.5 * sgn, ey), px(ex - 4.5 * sgn, ey + 4.5), INK_BGR, ow + 1, lineType=cv2.LINE_AA)
        elif blink:
            for ex, ey in (eye_l, eye_r):
                pts_b = np.array([px(ex - 5, ey - 1), px(ex, ey + 2.5), px(ex + 5, ey - 1)], dtype=np.int32)
                cv2.polylines(canvas, [pts_b], False, INK_BGR, ow, lineType=cv2.LINE_AA)
        else:
            eye_scale = 1.42 if emotion == "shocked" else (0.94 if emotion == "angry" else 1.04)
            for idx, (ex, ey) in enumerate((eye_l, eye_r)):
                c = px(ex, ey)
                w_mult = 0.88 if idx == 1 else 1.0
                er_x = max(3, cam.scale(5.2 * eye_scale * w_mult))
                er_y = max(3, cam.scale(6.8 * eye_scale))
                cv2.ellipse(canvas, c, (er_x, er_y), ang_deg, 0, 360, (252, 253, 255), -1, lineType=cv2.LINE_AA)
                cv2.ellipse(canvas, c, (er_x, er_y), ang_deg, 195, 345, rgb(210, 222, 236), max(1, cam.scale(2.2)), lineType=cv2.LINE_AA)
                if emotion == "shocked":
                    pc = px(ex + look_offset[0] * 1.5 + 0.8, ey + look_offset[1] * 1.5)
                    cv2.circle(canvas, pc, max(2, cam.scale(2.2)), INK_BGR, -1, lineType=cv2.LINE_AA)
                else:
                    ix = ex + look_offset[0] * 1.8 + 1.0
                    iy = ey + look_offset[1] * 1.6
                    ic = px(ix, iy)
                    cv2.ellipse(canvas, ic, (max(2, cam.scale(3.1 * w_mult)), max(2, cam.scale(4.0))),
                                ang_deg, 0, 360, style.iris, -1, lineType=cv2.LINE_AA)
                    cv2.circle(canvas, ic, max(1, cam.scale(1.9)), INK_BGR, -1, lineType=cv2.LINE_AA)
                    cv2.circle(canvas, px(ix - 0.8, iy - 1.6), max(1, cam.scale(1.25)), WHITE_BGR, -1, lineType=cv2.LINE_AA)
                    cv2.circle(canvas, px(ix + 1.0, iy + 1.2), max(1, cam.scale(0.65)), WHITE_BGR, -1, lineType=cv2.LINE_AA)
                cv2.ellipse(canvas, c, (er_x, er_y), ang_deg, 0, 360, INK_BGR, max(1, int(ow * 0.78)), lineType=cv2.LINE_AA)
                cv2.ellipse(canvas, c, (er_x, er_y), ang_deg, 195, 345, INK_BGR, max(2, int(ow * 1.15)), lineType=cv2.LINE_AA)
                if emotion == "angry":
                    lid = [wp(ex - 6 * w_mult, ey - 7.5), wp(ex + 6 * w_mult, ey - 4.0),
                           wp(ex + 6 * w_mult, ey - 9.5), wp(ex - 6 * w_mult, ey - 9.5)]
                    CanvasDraw.poly_outlined(canvas, cam, lid, head_base, outline_w=0)

        # 6. Nose
        nose_pts = np.array([
            px(fx_off + head_r * 0.08, -head_r * 0.01),
            px(fx_off + head_r * 0.24, head_r * 0.08),
            px(fx_off + head_r * 0.07, head_r * 0.13),
        ], dtype=np.int32)
        cv2.polylines(canvas, [nose_pts], False, INK_BGR, max(1, cam.scale(2.0)), lineType=cv2.LINE_AA)

        # 7. Eyebrows
        brow_y = -head_r * 0.50
        brow_thick = max(2, cam.scale(3.3 if role == "cop" else 2.5))
        if emotion == "angry":
            cv2.line(canvas, px(eye_l[0] - 5.5, brow_y - 2.0), px(eye_l[0] + 5.5, brow_y + 3.2), INK_BGR, brow_thick, lineType=cv2.LINE_AA)
            cv2.line(canvas, px(eye_r[0] - 4.5, brow_y + 3.2), px(eye_r[0] + 5.5, brow_y - 2.0), INK_BGR, brow_thick, lineType=cv2.LINE_AA)
        elif emotion == "shocked":
            cv2.line(canvas, px(eye_l[0] - 5, brow_y - 5), px(eye_l[0] + 4, brow_y - 8), INK_BGR, brow_thick, lineType=cv2.LINE_AA)
            cv2.line(canvas, px(eye_r[0] - 4, brow_y - 8), px(eye_r[0] + 5, brow_y - 5), INK_BGR, brow_thick, lineType=cv2.LINE_AA)
        elif emotion in ("smug", "cocky", "grin_teeth"):
            cv2.line(canvas, px(eye_l[0] - 5, brow_y + 0.5), px(eye_l[0] + 4.5, brow_y - 2.5), INK_BGR, brow_thick, lineType=cv2.LINE_AA)
            cv2.line(canvas, px(eye_r[0] - 4, brow_y - 4.0), px(eye_r[0] + 5, brow_y - 1.0), INK_BGR, brow_thick, lineType=cv2.LINE_AA)
        else:
            cv2.line(canvas, px(eye_l[0] - 4.5, brow_y), px(eye_l[0] + 4.5, brow_y - 1.5), INK_BGR, brow_thick, lineType=cv2.LINE_AA)
            cv2.line(canvas, px(eye_r[0] - 4.0, brow_y - 1.5), px(eye_r[0] + 4.5, brow_y), INK_BGR, brow_thick, lineType=cv2.LINE_AA)

        # 8. Officer Brick's mustache
        if role == "cop":
            my_m, mx_m = head_r * 0.24, fx_off + head_r * 0.08
            stache = [
                wp(mx_m - 10.5, my_m + 3.0), wp(mx_m - 5.0, my_m - 2.0),
                wp(mx_m + 1.5, my_m - 1.0), wp(mx_m + 7.5, my_m - 2.2),
                wp(mx_m + 12.0, my_m + 2.8), wp(mx_m + 4.0, my_m + 1.8), wp(mx_m - 3.5, my_m + 2.2),
            ]
            CanvasDraw.poly_outlined(canvas, cam, stache, style.hair, outline_w=2.0)

        # 9. Glossy aviator shades with sky reflection & moving glint
        if has_shades:
            for idx, (ex, ey) in enumerate((eye_l, eye_r)):
                w_m = 0.88 if idx == 1 else 1.0
                ey_s = ey - 1.2
                lens_pts = [
                    wp(ex - 7.8 * w_m, ey_s - 5.2), wp(ex + 8.0 * w_m, ey_s - 5.2),
                    wp(ex + 7.2 * w_m, ey_s + 3.4), wp(ex + 2.6 * w_m, ey_s + 6.6),
                    wp(ex - 4.2 * w_m, ey_s + 6.0), wp(ex - 7.4 * w_m, ey_s + 2.2),
                ]
                CanvasDraw.poly_outlined(canvas, cam, lens_pts, rgb(22, 32, 48), outline_bgr=rgb(212, 182, 82), outline_w=2.0)
                refl_pts = [
                    wp(ex - 6.0 * w_m, ey_s - 3.8), wp(ex + 6.2 * w_m, ey_s - 3.8),
                    wp(ex + 5.6 * w_m, ey_s - 0.5), wp(ex - 5.6 * w_m, ey_s - 0.5),
                ]
                CanvasDraw.blend_poly(canvas, cam.pts(refl_pts), rgb(118, 188, 240), alpha=0.38)
                if 0.01 < shades_glint < 0.99:
                    g_off = (shades_glint - 0.5) * 16.0
                    cv2.line(canvas, px(ex - 2.5 + g_off * 0.5, ey_s - 4.0), px(ex + 2.5 + g_off * 0.5, ey_s + 5.0),
                             WHITE_BGR, max(2, cam.scale(2.8)), lineType=cv2.LINE_AA)
            cv2.line(canvas, px(eye_l[0] + 6.5, eye_l[1] - 4.7), px(eye_r[0] - 6.0, eye_r[1] - 4.7),
                     rgb(225, 192, 88), max(2, cam.scale(2.4)), lineType=cv2.LINE_AA)

        # 10. Expressive mouths
        my = head_r * (0.47 if role == "cop" else 0.36)
        mx = fx_off + head_r * 0.06
        if emotion in ("smug", "cocky"):
            pts_m = np.array([px(mx - 6.0, my + 0.5), px(mx - 1.5, my + 3.2), px(mx + 3.5, my + 2.8), px(mx + 8.5, my - 2.2)], dtype=np.int32)
            cv2.polylines(canvas, [pts_m], False, INK_BGR, ow, lineType=cv2.LINE_AA)
        elif emotion == "grin_teeth":
            m_pts = [wp(mx - 8.5, my - 2.5), wp(mx + 9.5, my - 2.5), wp(mx + 7.5, my + 6.5), wp(mx - 6.0, my + 6.5)]
            CanvasDraw.poly_outlined(canvas, cam, m_pts, WHITE_BGR, outline_bgr=INK_BGR, outline_w=2.4)
            cv2.line(canvas, px(mx - 6, my + 2.0), px(mx + 7.5, my + 2.0), rgb(200, 208, 220), max(1, cam.scale(1.4)), lineType=cv2.LINE_AA)
        elif emotion == "shocked":
            mc = px(mx + 1, my + 2.5)
            mr_x, mr_y = max(3, cam.scale(5.6)), max(3, cam.scale(8.2))
            cv2.ellipse(canvas, mc, (mr_x, mr_y), ang_deg, 0, 360, rgb(120, 28, 42), -1, lineType=cv2.LINE_AA)
            cv2.ellipse(canvas, px(mx + 1, my + 5.5), (max(2, int(mr_x * 0.65)), max(2, int(mr_y * 0.42))),
                        ang_deg, 0, 360, rgb(238, 108, 122), -1, lineType=cv2.LINE_AA)
            cv2.ellipse(canvas, mc, (mr_x, mr_y), ang_deg, 0, 360, INK_BGR, ow, lineType=cv2.LINE_AA)
        elif emotion == "angry":
            m_pts = [wp(mx - 8.5, my + 5.5), wp(mx - 5.0, my - 3.5), wp(mx + 7.5, my - 3.5), wp(mx + 9.5, my + 5.5)]
            CanvasDraw.poly_outlined(canvas, cam, m_pts, rgb(118, 24, 36), outline_bgr=INK_BGR, outline_w=2.4)
            CanvasDraw.poly_outlined(canvas, cam, [wp(mx - 5, my + 5.0), wp(mx, my + 1.5), wp(mx + 6, my + 5.0)], rgb(235, 105, 118), outline_w=0)
            CanvasDraw.poly_outlined(canvas, cam, [wp(mx - 5.5, my - 3.0), wp(mx + 7.0, my - 3.0), wp(mx + 7.0, my + 0.5), wp(mx - 5.5, my + 0.5)],
                                     WHITE_BGR, outline_bgr=INK_BGR, outline_w=1.2)
        elif emotion in ("hit", "dizzy"):
            pts_z = np.array([px(mx - 7.5, my + 1.5), px(mx - 3.5, my - 3.0), px(mx + 0.5, my + 3.0),
                              px(mx + 4.5, my - 2.5), px(mx + 8.5, my + 2.0)], dtype=np.int32)
            cv2.polylines(canvas, [pts_z], False, INK_BGR, ow, lineType=cv2.LINE_AA)
        elif emotion == "sip":
            mc = px(mx + 2, my + 1)
            cv2.circle(canvas, mc, max(2, cam.scale(2.8)), rgb(140, 42, 52), -1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, mc, max(2, cam.scale(2.8)), INK_BGR, max(1, ow - 1), lineType=cv2.LINE_AA)
        else:
            pts_n = np.array([px(mx - 5.5, my), px(mx + 1, my + 2.2), px(mx + 6.5, my - 0.5)], dtype=np.int32)
            cv2.polylines(canvas, [pts_n], False, INK_BGR, ow, lineType=cv2.LINE_AA)

        # 11. Sweat drop
        if sweat > 0.1:
            sw_c = wp(-head_r * 0.75, -head_r * 0.52 + (sweat % 1.0) * 8.0)
            sw_pts = [(sw_c[0], sw_c[1] - 7), (sw_c[0] + 4.5, sw_c[1] + 2), (sw_c[0], sw_c[1] + 5.5), (sw_c[0] - 4.5, sw_c[1] + 2)]
            CanvasDraw.poly_outlined(canvas, cam, sw_pts, rgb(128, 224, 255), outline_bgr=INK_BGR, outline_w=1.8)

        # 12. Hat
        if not hide_hat:
            cls._draw_hat(canvas, cam, head_c, head_r, head_angle, facing, style, hat_pop=hat_pop, hat_tilt=hat_tilt)

    @staticmethod
    def _draw_cast_shadow(canvas: np.ndarray, cam: Camera, j: Dict[str, Any], ground_y: float, scale: float) -> None:
        def proj(pt: Point2D) -> Point2D:
            h = max(0.0, ground_y - pt[1])
            return (pt[0] + h * 0.44 + 8.0 * scale, ground_y + 4.0 + h * 0.08)

        sh_head = proj(j["head_c"])
        sh_ff, sh_bf = proj(j["f_foot"]), proj(j["b_foot"])
        h_above = max(0.0, ground_y - min(j["b_foot"][1], j["f_foot"][1]))
        alpha = clamp(0.22 - h_above * 0.0012, 0.06, 0.24)

        fx_min = min(sh_ff[0], sh_bf[0], j["f_foot"][0], j["b_foot"][0]) - 10 * scale
        fx_max = max(sh_ff[0], sh_bf[0], j["f_foot"][0], j["b_foot"][0]) + 10 * scale
        foot_mid = ((fx_min + fx_max) * 0.5, ground_y + 4.0)
        ang_deg = math.degrees(math.atan2(sh_head[1] - foot_mid[1], sh_head[0] - foot_mid[0])) + cam.rot_deg

        cx = (foot_mid[0] + sh_head[0]) * 0.5
        cy = (foot_mid[1] + sh_head[1]) * 0.5
        rx = max(14, cam.scale((math.hypot(sh_head[0] - foot_mid[0], sh_head[1] - foot_mid[1]) * 0.56 + 16.0) * scale))
        ry = max(5, cam.scale(10.5 * scale))
        CanvasDraw.blend_ellipse(canvas, cam.pt(cx, cy), (rx, ry), ang_deg, (34, 42, 48), alpha=alpha)
        CanvasDraw.blend_ellipse(
            canvas, cam.pt((j["f_foot"][0] + j["b_foot"][0]) * 0.5, ground_y + 4.0),
            (max(8, cam.scale(24 * scale)), max(3, cam.scale(5.5 * scale))),
            cam.rot_deg, (24, 30, 34), alpha=alpha * 1.2,
        )

    @classmethod
    def draw_character(
        cls, canvas: np.ndarray, cam: Camera, hip: Point2D, pose: Dict[str, Any], style: CharacterStyle,
        facing: int = 1, emotion: str = "neutral", look_offset: Point2D = (0.0, 0.0), blink: bool = False,
        hat_pop: float = 0.0, hat_tilt: float = 0.0, has_shades: bool = False, shades_glint: float = 0.0,
        sweat: float = 0.0, flushed: float = 0.0, string_lag: Point2D = (0.0, 0.0),
        prop_in_f_hand: Optional[Dict[str, Any]] = None, squash: Point2D = (1.0, 1.0),
        hide_hat: bool = False, f_hand_gesture: str = "fist", b_hand_gesture: str = "fist",
        silhouette_tint: Optional[ColorBGR] = None, alpha: float = 1.0,
    ) -> Dict[str, Any]:
        j = cls.compute_rig_joints(hip, pose, style, facing=facing)
        sc, role = style.scale, style.role

        # Speed-afterimage ghost path
        if silhouette_tint is not None:
            overlay = canvas.copy()
            CanvasDraw.capsule_world(overlay, cam, j["hip"], j["chest"], 14 * sc, silhouette_tint, outline_w=0)
            CanvasDraw.circle_outlined(overlay, cam, j["head_c"], style.head_r * sc, silhouette_tint, outline_w=0)
            for a_k, b_k, r_m in (
                ("sh_front", "f_elbow", 5), ("f_elbow", "f_hand", 4),
                ("hip_front", "f_knee", 6), ("f_knee", "f_foot", 4),
                ("hip_back", "b_knee", 6), ("b_knee", "b_foot", 4),
            ):
                CanvasDraw.capsule_world(overlay, cam, j[a_k], j[b_k], r_m * sc, silhouette_tint, outline_w=0)
            cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, canvas)
            return j

        shadow_y = pose.get("ground_y", hip[1] + 74 * sc)
        cls._draw_cast_shadow(canvas, cam, j, shadow_y, scale=sc)

        # 1. Back arm
        if role == "dash":
            CanvasDraw.capsule_world(canvas, cam, j["b_elbow"], j["b_hand"], 3.8 * sc, style.limb_color, outline_w=0)
            CanvasDraw.capsule_cel(canvas, cam, j["sh_back"], lerp_pt(j["sh_back"], j["b_elbow"], 0.90), 6.4 * sc, style.secondary_color)
        elif role == "cop":
            CanvasDraw.capsule_world(canvas, cam, j["b_elbow"], j["b_hand"], 4.2 * sc, style.limb_color, outline_w=0)
            CanvasDraw.capsule_cel(canvas, cam, j["sh_back"], lerp_pt(j["sh_back"], j["b_elbow"], 0.72), 7.0 * sc, style.secondary_color)
        else:
            CanvasDraw.capsule_world(canvas, cam, j["b_elbow"], j["b_hand"], 3.8 * sc, style.limb_color, outline_w=0)
            CanvasDraw.capsule_cel(canvas, cam, j["sh_back"], j["b_elbow"], 6.6 * sc, shade_bgr(style.secondary_color, 0.85))
        cls._draw_hand(canvas, cam, j["b_hand"], j["b_elbow"], shade_bgr(style.hand_color, 0.88), gesture=b_hand_gesture, facing=facing, scale=sc)

        # 2. Back leg
        if role == "dash":
            CanvasDraw.capsule_world(canvas, cam, j["b_knee"], j["b_foot"], 3.8 * sc, style.limb_color, outline_w=0)
            CanvasDraw.capsule_cel(canvas, cam, j["hip_back"], lerp_pt(j["hip_back"], j["b_knee"], 0.88), 8.6 * sc, shade_bgr(style.pants_color, 0.80))
        else:
            b_pant_end = lerp_pt(j["b_knee"], j["b_foot"], 0.85)
            CanvasDraw.capsule_chain_cel(canvas, cam, [j["hip_back"], j["b_knee"], b_pant_end], [7.6 * sc, 6.8 * sc], shade_bgr(style.pants_color, 0.82))
        cls._draw_shoe(canvas, cam, j["b_foot"], style, facing=facing, foot_angle=pose.get("b_foot_angle", 0.0))

        # 3. Torso clothing
        t_ang = j["spine_angle"]
        tw, bw = style.torso_top_w * sc * squash[0], style.torso_bot_w * sc * squash[0]
        hip_w, ch_w = j["hip"], j["chest"]

        def t_off(pt: Point2D, lx: float, ly: float) -> Point2D:
            return rot_offset(pt, lx * facing, ly, t_ang)

        torso_poly = [t_off(ch_w, -tw, -4 * sc), t_off(ch_w, tw, -4 * sc), t_off(hip_w, bw, 7 * sc), t_off(hip_w, -bw, 7 * sc)]
        torso_shad = [t_off(ch_w, 2 * sc, -4 * sc), t_off(ch_w, tw, -4 * sc), t_off(hip_w, bw, 7 * sc), t_off(hip_w, 1 * sc, 7 * sc)]
        torso_rim = [t_off(hip_w, -bw * 0.86, 5 * sc), t_off(ch_w, -tw * 0.86, -2 * sc)]

        if role == "dash":
            hood_lag = string_lag[0] * 0.45
            hood_tip = t_off(ch_w, -tw * 1.55, -14 * sc)
            hood_poly = [t_off(ch_w, -tw * 0.85, -4 * sc), (hood_tip[0] + hood_lag, hood_tip[1]), t_off(ch_w, -tw * 0.15, -12 * sc)]
            CanvasDraw.poly_outlined(canvas, cam, hood_poly, style.secondary_color, outline_w=3.0)
            CanvasDraw.poly_cel(canvas, cam, torso_poly, style.primary_color, shadow_world_pts=torso_shad, rim_world_pts=torso_rim, outline_w=3.4)
            pock = [t_off(hip_w, -bw * 0.55, -11 * sc), t_off(hip_w, bw * 0.85, -11 * sc), t_off(hip_w, bw * 0.92, 3 * sc), t_off(hip_w, -bw * 0.75, 3 * sc)]
            CanvasDraw.poly_outlined(canvas, cam, pock, style.secondary_color, outline_w=2.2)
            for s_x, l_mul, dy_l in ((4, 1.0, 13), (8, 1.1, 11)):
                s_orig = t_off(ch_w, s_x * sc, 1 * sc)
                s_end = (s_orig[0] + string_lag[0] * l_mul - (facing * 2 if s_x == 4 else 0), s_orig[1] + dy_l * sc + string_lag[1])
                cv2.line(canvas, cam.pt(*s_orig), cam.pt(*s_end), (242, 242, 248), max(1, cam.scale(1.6)), lineType=cv2.LINE_AA)

        elif role == "cop":
            CanvasDraw.poly_cel(canvas, cam, torso_poly, style.primary_color, shadow_world_pts=torso_shad, rim_world_pts=torso_rim, outline_w=3.4)
            tie_lag = string_lag[0] * 0.6
            tie = [
                t_off(ch_w, 3 * sc, -3 * sc), t_off(ch_w, 7 * sc, -3 * sc),
                (t_off(hip_w, 6 * sc, -10 * sc)[0] + tie_lag, t_off(hip_w, 6 * sc, -10 * sc)[1]),
                (t_off(hip_w, 4 * sc, -4 * sc)[0] + tie_lag, t_off(hip_w, 4 * sc, -4 * sc)[1]),
                (t_off(hip_w, 2 * sc, -10 * sc)[0] + tie_lag, t_off(hip_w, 2 * sc, -10 * sc)[1]),
            ]
            CanvasDraw.poly_outlined(canvas, cam, tie, rgb(22, 26, 36), outline_w=1.8)
            badge_c = t_off(ch_w, 10 * sc, 8 * sc)
            CanvasDraw.circle_outlined(canvas, cam, badge_c, 5.6 * sc, rgb(252, 214, 52), outline_w=2.0)
            cv2.circle(canvas, cam.pt(badge_c[0] - 1.5, badge_c[1] - 1.5), max(1, cam.scale(1.6)), (255, 252, 225), -1)
            belt = [t_off(hip_w, -bw * 1.05, -3 * sc), t_off(hip_w, bw * 1.05, -3 * sc), t_off(hip_w, bw * 1.05, 5 * sc), t_off(hip_w, -bw * 1.05, 5 * sc)]
            buckle = [t_off(hip_w, 2 * sc, -3 * sc), t_off(hip_w, 9 * sc, -3 * sc), t_off(hip_w, 9 * sc, 5 * sc), t_off(hip_w, 2 * sc, 5 * sc)]
            CanvasDraw.poly_outlined(canvas, cam, belt, rgb(24, 24, 28), outline_w=2.4)
            CanvasDraw.poly_outlined(canvas, cam, buckle, rgb(252, 208, 54), outline_w=1.8)

        elif role == "benny":
            CanvasDraw.poly_cel(canvas, cam, torso_poly, style.primary_color, shadow_world_pts=torso_shad, rim_world_pts=torso_rim, outline_w=3.4)
            cv2.line(canvas, cam.pt(*t_off(ch_w, 4 * sc, -3 * sc)), cam.pt(*t_off(hip_w, 4 * sc, 6 * sc)),
                     rgb(244, 238, 220), max(2, cam.scale(3.0)), lineType=cv2.LINE_AA)
            hem = [t_off(hip_w, -bw * 1.02, 2 * sc), t_off(hip_w, bw * 1.02, 2 * sc), t_off(hip_w, bw * 1.02, 7.5 * sc), t_off(hip_w, -bw * 1.02, 7.5 * sc)]
            CanvasDraw.poly_outlined(canvas, cam, hem, style.secondary_color, outline_w=2.0)

        # 4. Neck & Head
        CanvasDraw.capsule_world(canvas, cam, j["chest"], j["neck"], 3.6 * sc, style.head_shadow, outline_w=2.2)
        cls._draw_face_and_head(
            canvas, cam, j["head_c"], style.head_r * sc, j["head_angle"], facing, style,
            emotion=emotion, look_offset=look_offset, blink=blink, has_shades=has_shades,
            shades_glint=shades_glint, sweat=sweat, flushed=flushed, squash=squash,
            hat_pop=hat_pop, hat_tilt=hat_tilt, hide_hat=hide_hat,
        )

        # 5. Front leg
        if role == "dash":
            CanvasDraw.capsule_world(canvas, cam, j["f_knee"], j["f_foot"], 3.8 * sc, style.limb_color, outline_w=0)
            CanvasDraw.capsule_cel(canvas, cam, j["hip_front"], lerp_pt(j["hip_front"], j["f_knee"], 0.88), 8.8 * sc, style.pants_color)
        else:
            f_pant_end = lerp_pt(j["f_knee"], j["f_foot"], 0.85)
            CanvasDraw.capsule_chain_cel(canvas, cam, [j["hip_front"], j["f_knee"], f_pant_end], [7.8 * sc, 7.0 * sc], style.pants_color)
        cls._draw_shoe(canvas, cam, j["f_foot"], style, facing=facing, foot_angle=pose.get("f_foot_angle", 0.0))

        # 6. Front arm & held prop
        if role == "dash":
            CanvasDraw.capsule_world(canvas, cam, j["f_elbow"], j["f_hand"], 3.8 * sc, style.limb_color, outline_w=0)
            CanvasDraw.capsule_cel(canvas, cam, j["sh_front"], lerp_pt(j["sh_front"], j["f_elbow"], 0.92), 6.6 * sc, style.primary_color)
        elif role == "cop":
            CanvasDraw.capsule_world(canvas, cam, j["f_elbow"], j["f_hand"], 4.2 * sc, style.limb_color, outline_w=0)
            CanvasDraw.capsule_cel(canvas, cam, j["sh_front"], lerp_pt(j["sh_front"], j["f_elbow"], 0.72), 7.2 * sc, style.primary_color)
        else:
            CanvasDraw.capsule_world(canvas, cam, j["f_elbow"], j["f_hand"], 3.8 * sc, style.limb_color, outline_w=0)
            CanvasDraw.capsule_cel(canvas, cam, j["sh_front"], j["f_elbow"], 6.8 * sc, style.secondary_color)

        if prop_in_f_hand is not None and prop_in_f_hand.get("type") == "donut":
            dh = (j["f_hand"][0] + facing * 10 * sc, j["f_hand"][1] - 2 * sc)
            cls.draw_donut(canvas, cam, dh, angle_deg=prop_in_f_hand.get("angle", 0.0), scale=0.88)
            cls._draw_hand(canvas, cam, j["f_hand"], j["f_elbow"], style.hand_color, gesture="fist", facing=facing, scale=sc)
        else:
            if prop_in_f_hand is not None:
                ptype = prop_in_f_hand.get("type")
                if ptype == "baton":
                    ang = prop_in_f_hand.get("angle", -0.6)
                    CanvasDraw.capsule_cel(canvas, cam, fk_point(j["f_hand"], ang + math.pi, 8 * sc),
                                           fk_point(j["f_hand"], ang, 48 * sc), 3.8 * sc, rgb(52, 56, 68), outline_w=2.4)
                    CanvasDraw.capsule_cel(canvas, cam, j["f_hand"], fk_point(j["f_hand"], ang + math.pi * 0.5, 9 * sc),
                                           2.5 * sc, rgb(28, 30, 38), outline_w=2.0)
                elif ptype == "coffee":
                    hx, hy = j["f_hand"]
                    oy = prop_in_f_hand.get("float_y", 0.0)
                    cup = [(hx - 6, hy - 12 + oy), (hx + 6, hy - 12 + oy), (hx + 4.5, hy + 4 + oy), (hx - 4.5, hy + 4 + oy)]
                    shad = [(hx + 1, hy - 12 + oy), (hx + 6, hy - 12 + oy), (hx + 4.5, hy + 4 + oy), (hx + 0.5, hy + 4 + oy)]
                    slv = [(hx - 5.5, hy - 7 + oy), (hx + 5.5, hy - 7 + oy), (hx + 5.0, hy - 1 + oy), (hx - 5.0, hy - 1 + oy)]
                    lid = [(hx - 7, hy - 15 + oy), (hx + 7, hy - 15 + oy), (hx + 6, hy - 12 + oy), (hx - 6, hy - 12 + oy)]
                    CanvasDraw.poly_cel(canvas, cam, cup, (248, 244, 236), shadow_world_pts=shad, outline_w=2.2)
                    CanvasDraw.poly_outlined(canvas, cam, slv, rgb(186, 134, 82), outline_w=1.5)
                    CanvasDraw.poly_outlined(canvas, cam, lid, rgb(65, 50, 42), outline_w=2.0)
                elif ptype == "phone":
                    hx, hy = j["f_hand"]
                    CanvasDraw.poly_outlined(canvas, cam, [(hx - 5.5, hy - 15), (hx + 5.5, hy - 15), (hx + 5.5, hy + 2), (hx - 5.5, hy + 2)],
                                             rgb(32, 36, 46), outline_w=2.0)
                    CanvasDraw.poly_outlined(canvas, cam, [(hx - 3.8, hy - 13), (hx + 3.8, hy - 13), (hx + 3.8, hy - 0.5), (hx - 3.8, hy - 0.5)],
                                             rgb(140, 225, 255), outline_w=0)
                    cv2.circle(canvas, cam.pt(hx, hy - 7), max(1, cam.scale(1.8)), rgb(245, 50, 50), -1)

            cls._draw_hand(canvas, cam, j["f_hand"], j["f_elbow"], style.hand_color, gesture=f_hand_gesture, facing=facing, scale=sc)
        return j


# ==============================================================================
# 6. MULTI-LAYER PARALLAX GOLDEN-AFTERNOON PARK ENVIRONMENT
# ==============================================================================

class ParkWorldRenderer:
    """Renders cached parallax skies, god-rays, city skyline, swaying trees, props & foreground."""

    def __init__(self) -> None:
        self._sky_cache: Dict[Tuple[int, int], np.ndarray] = {}
        self._ray_cache: Dict[Tuple[int, int], np.ndarray] = {}

    def _get_sky_buffer(self, w_px: int, h_px: int) -> np.ndarray:
        key = (w_px, h_px)
        if key not in self._sky_cache:
            top = np.array(SKY_TOP_BGR, dtype=np.float32)
            mid = np.array(SKY_MID_BGR, dtype=np.float32)
            bot = np.array(SKY_HORIZON_BGR, dtype=np.float32)
            t = np.linspace(0.0, 1.0, h_px, dtype=np.float32)[:, None]
            strip = np.where(
                t < 0.52,
                top * (1.0 - t / 0.52) + mid * (t / 0.52),
                mid * (1.0 - (t - 0.52) / 0.48) + bot * ((t - 0.52) / 0.48),
            )
            strip_u8 = np.clip(strip, 0, 255).astype(np.uint8)
            self._sky_cache[key] = np.ascontiguousarray(np.broadcast_to(strip_u8[:, None, :], (h_px, w_px, 3)))
        return self._sky_cache[key]

    @staticmethod
    def _draw_cloud(canvas: np.ndarray, cam: Camera, wx: float, wy: float, scale: float = 1.0, parallax: float = 0.14) -> None:
        parts = ((0, 0, 36), (-30, 9, 25), (32, 9, 27), (-13, -14, 24), (17, -12, 23))
        for dx, dy, r in parts:
            cv2.circle(canvas, cam.pt(wx + (dx + 3) * scale, wy + (dy + 6) * scale, parallax=parallax),
                       max(2, cam.scale(r * scale)), rgb(208, 228, 244), -1, lineType=cv2.LINE_AA)
        for dx, dy, r in parts:
            cv2.circle(canvas, cam.pt(wx + (dx - 2) * scale, wy + (dy - 2) * scale, parallax=parallax),
                       max(2, cam.scale(r * scale)), rgb(255, 252, 240), -1, lineType=cv2.LINE_AA)
        for dx, dy, r in parts:
            cv2.circle(canvas, cam.pt(wx + dx * scale, wy + dy * scale, parallax=parallax),
                       max(2, cam.scale(r * scale * 0.94)), rgb(246, 250, 255), -1, lineType=cv2.LINE_AA)

    @staticmethod
    def _draw_tree(canvas: np.ndarray, cam: Camera, wx: float, ground_y: float, scale: float = 1.0, sway: float = 0.0, parallax: float = 0.78, shade: int = 0) -> None:
        trunk_lit = rgb(134, 90, 58) if shade == 0 else rgb(116, 80, 54)
        trunk_shad = rgb(94, 62, 42)
        leaf_dark = rgb(38, 118, 60) if shade == 0 else rgb(44, 128, 72)
        leaf_mid = rgb(66, 162, 82) if shade == 0 else rgb(74, 172, 96)
        leaf_hi = rgb(134, 214, 102)

        CanvasDraw.blend_ellipse(
            canvas, cam.pt(wx + 42 * scale, ground_y + 10 * scale, parallax=parallax),
            (max(8, cam.scale(56 * scale)), max(3, cam.scale(13 * scale))),
            cam.rot_deg + 4, (44, 78, 44), alpha=0.28,
        )

        tw, th, sx = 15 * scale, 132 * scale, sway * 8.0 * scale
        trunk = [(wx - tw * 0.95, ground_y + 4), (wx - tw * 0.5 + sx * 0.4, ground_y - th),
                 (wx + tw * 0.5 + sx * 0.4, ground_y - th), (wx + tw * 0.95, ground_y + 4)]
        t_shad = [(wx + tw * 0.05, ground_y + 4), (wx + tw * 0.05 + sx * 0.4, ground_y - th),
                  (wx + tw * 0.5 + sx * 0.4, ground_y - th), (wx + tw * 0.95, ground_y + 4)]
        CanvasDraw.poly_outlined(canvas, cam, trunk, trunk_lit, outline_w=0, parallax=parallax)
        CanvasDraw.poly_outlined(canvas, cam, t_shad, trunk_shad, outline_w=0, parallax=parallax)
        cv2.polylines(canvas, [cam.pts(trunk, parallax=parallax)], True, (26, 22, 20), max(2, cam.scale(2.6)), lineType=cv2.LINE_AA)

        for bx_d, by_d in ((-24, -40), (22, -34)):
            p1 = cam.pt(wx + sx * 0.3, ground_y - th * 0.72, parallax=parallax)
            p2 = cam.pt(wx + sx * 0.6 + bx_d * scale, ground_y - th * 0.72 + by_d * scale, parallax=parallax)
            cv2.line(canvas, p1, p2, trunk_shad, max(2, cam.scale(7 * scale)), lineType=cv2.LINE_AA)

        cy, cx = ground_y - th - 16 * scale, wx + sx
        ow = max(2, cam.scale(2.8))
        # Unified silhouette pass -> layered canopy fills (eliminates internal circle overlaps)
        for dx, dy, r in ((-44, 15, 39), (44, 16, 37), (0, -25, 47), (-28, -8, 39), (28, -4, 39)):
            cv2.circle(canvas, cam.pt(cx + dx * scale, cy + dy * scale, parallax=parallax),
                       max(3, cam.scale(r * scale) + ow), (20, 44, 24), -1, lineType=cv2.LINE_AA)
        for dx, dy, r, col in (
            (-44, 15, 39, leaf_dark), (44, 16, 37, leaf_dark), (0, -25, 47, leaf_dark),
            (-30, -9, 38, leaf_mid), (26, -6, 37, leaf_mid), (0, -18, 42, leaf_mid),
            (-18, -32, 28, leaf_hi), (-36, -4, 22, leaf_hi), (12, -26, 22, leaf_hi),
        ):
            cv2.circle(canvas, cam.pt(cx + dx * scale, cy + dy * scale, parallax=parallax),
                       max(3, cam.scale(r * scale)), col, -1, lineType=cv2.LINE_AA)

    @staticmethod
    def _draw_lamp_post(canvas: np.ndarray, cam: Camera, wx: float, ground_y: float) -> None:
        post_col = rgb(44, 52, 64)
        sh_pts = cam.pts([(wx - 4, ground_y + 2), (wx + 6, ground_y + 2), (wx + 96, ground_y + 34), (wx + 82, ground_y + 34)])
        CanvasDraw.blend_poly(canvas, sh_pts, (36, 44, 48), alpha=0.22)

        CanvasDraw.poly_outlined(canvas, cam, [(wx - 11, ground_y), (wx + 11, ground_y), (wx + 7, ground_y - 24), (wx - 7, ground_y - 24)], post_col, outline_w=2.4)
        CanvasDraw.poly_outlined(canvas, cam, [(wx - 4, ground_y - 24), (wx + 4, ground_y - 24), (wx + 3, ground_y - 210), (wx - 3, ground_y - 210)], post_col, outline_w=2.2)
        CanvasDraw.poly_outlined(canvas, cam, [(wx - 22, ground_y - 208), (wx + 22, ground_y - 208), (wx + 22, ground_y - 202), (wx - 22, ground_y - 202)], post_col, outline_w=2.0)
        cv2.line(canvas, cam.pt(wx - 2.5, ground_y - 26), cam.pt(wx - 2.0, ground_y - 208), rgb(112, 128, 148), max(1, cam.scale(1.6)), lineType=cv2.LINE_AA)

        CanvasDraw.blend_ellipse(canvas, cam.pt(wx, ground_y - 222), (cam.scale(30), cam.scale(30)), 0, rgb(255, 236, 156), alpha=0.22)
        CanvasDraw.poly_outlined(canvas, cam, [(wx - 12, ground_y - 210), (wx + 12, ground_y - 210), (wx + 16, ground_y - 234), (wx - 16, ground_y - 234)], rgb(255, 246, 192), outline_w=2.4)
        CanvasDraw.poly_outlined(canvas, cam, [(wx - 20, ground_y - 234), (wx + 20, ground_y - 234), (wx, ground_y - 248)], post_col, outline_w=2.4)

    @staticmethod
    def _draw_hydrant(canvas: np.ndarray, cam: Camera, wx: float, ground_y: float) -> None:
        CanvasDraw.blend_ellipse(canvas, cam.pt(wx + 18, ground_y + 4), (cam.scale(20), cam.scale(6)), 5, (34, 42, 48), alpha=0.24)
        body = [(wx - 9, ground_y), (wx + 9, ground_y), (wx + 8, ground_y - 32), (wx - 8, ground_y - 32)]
        shad = [(wx + 1, ground_y), (wx + 9, ground_y), (wx + 8, ground_y - 32), (wx + 1, ground_y - 32)]
        CanvasDraw.poly_cel(canvas, cam, body, rgb(224, 46, 46), shadow_world_pts=shad, outline_w=2.4)
        CanvasDraw.poly_outlined(canvas, cam, [(wx - 14, ground_y - 24), (wx - 8, ground_y - 24), (wx - 8, ground_y - 16), (wx - 14, ground_y - 16)], rgb(198, 204, 214), outline_w=2.0)
        CanvasDraw.poly_outlined(canvas, cam, [(wx + 8, ground_y - 24), (wx + 14, ground_y - 24), (wx + 14, ground_y - 16), (wx + 8, ground_y - 16)], rgb(162, 168, 178), outline_w=2.0)
        CanvasDraw.circle_outlined(canvas, cam, (wx, ground_y - 33), 8.5, rgb(235, 58, 58), outline_w=2.2)
        CanvasDraw.poly_outlined(canvas, cam, [(wx - 3, ground_y - 45), (wx + 3, ground_y - 45), (wx + 3, ground_y - 40), (wx - 3, ground_y - 40)], rgb(200, 206, 215), outline_w=1.8)

    @staticmethod
    def _draw_park_sign(canvas: np.ndarray, cam: Camera, wx: float, ground_y: float) -> None:
        CanvasDraw.blend_ellipse(canvas, cam.pt(wx + 24, ground_y + 4), (cam.scale(28), cam.scale(7)), 4, (34, 42, 48), alpha=0.22)
        CanvasDraw.poly_outlined(canvas, cam, [(wx - 4, ground_y), (wx + 4, ground_y), (wx + 4, ground_y - 78), (wx - 4, ground_y - 78)], rgb(104, 72, 48), outline_w=2.2)
        board = [(wx - 46, ground_y - 98), (wx + 46, ground_y - 98), (wx + 46, ground_y - 58), (wx - 46, ground_y - 58)]
        b_shad = [(wx + 12, ground_y - 98), (wx + 46, ground_y - 98), (wx + 46, ground_y - 58), (wx + 12, ground_y - 58)]
        CanvasDraw.poly_cel(canvas, cam, board, rgb(228, 184, 114), shadow_world_pts=b_shad, outline_w=2.6)
        cv2.line(canvas, cam.pt(wx - 34, ground_y - 84), cam.pt(wx + 34, ground_y - 84), rgb(64, 96, 52), max(2, cam.scale(4.0)), lineType=cv2.LINE_AA)
        cv2.line(canvas, cam.pt(wx - 24, ground_y - 70), cam.pt(wx + 24, ground_y - 70), rgb(118, 78, 48), max(2, cam.scale(3.0)), lineType=cv2.LINE_AA)

    @staticmethod
    def _draw_bush(canvas: np.ndarray, cam: Camera, wx: float, ground_y: float, scale: float = 1.0) -> None:
        CanvasDraw.blend_ellipse(canvas, cam.pt(wx + 16 * scale, ground_y + 4 * scale),
                                 (max(8, cam.scale(34 * scale)), max(3, cam.scale(7 * scale))), 0, (34, 48, 36), alpha=0.22)
        blobs = ((-22, -14, 22), (22, -13, 20), (0, -24, 26))
        ow = max(2, cam.scale(2.6))
        for dx, dy, r in blobs:
            cv2.circle(canvas, cam.pt(wx + dx * scale, ground_y + dy * scale), max(3, cam.scale(r * scale) + ow), (22, 48, 26), -1, lineType=cv2.LINE_AA)
        for dx, dy, r in blobs:
            cv2.circle(canvas, cam.pt(wx + dx * scale, ground_y + dy * scale), max(3, cam.scale(r * scale)), rgb(44, 138, 66), -1, lineType=cv2.LINE_AA)
        for dx, dy, r in ((-14, -18, 16), (14, -16, 15), (0, -26, 19)):
            cv2.circle(canvas, cam.pt(wx + dx * scale, ground_y + dy * scale), max(3, cam.scale(r * scale)), rgb(72, 182, 88), -1, lineType=cv2.LINE_AA)
        for dx, dy, r in ((-12, -23, 10), (-2, -31, 11)):
            cv2.circle(canvas, cam.pt(wx + dx * scale, ground_y + dy * scale), max(2, cam.scale(r * scale)), rgb(124, 214, 108), -1, lineType=cv2.LINE_AA)

    @staticmethod
    def _draw_birds(canvas: np.ndarray, cam: Camera, base_x: float, base_y: float, t_sec: float, scatter_t: float = 0.0) -> None:
        offsets = ((-14, -248), (6, -244), (24, -208))
        vels = ((-110, -180), (45, -220), (140, -160))
        for i, (ox, oy) in enumerate(offsets):
            bx = base_x + ox + vels[i][0] * scatter_t
            by = base_y + oy + vels[i][1] * scatter_t - 40 * (scatter_t ** 2)
            if scatter_t <= 0.01:
                by += math.sin(t_sec * 4.0 + i * 1.7) * 1.2
            c = cam.pt(bx, by)
            r = max(2, cam.scale(5.5))
            cv2.circle(canvas, c, r, rgb(65, 82, 118), -1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, c, r, INK_BGR, max(1, cam.scale(1.6)), lineType=cv2.LINE_AA)
            if scatter_t > 0.01:
                flap = math.sin(t_sec * 34.0 + i * 2.1) * 9.0
                cv2.line(canvas, c, cam.pt(bx - 11, by - 4 + flap), INK_BGR, max(2, cam.scale(2.2)), lineType=cv2.LINE_AA)
                cv2.line(canvas, c, cam.pt(bx + 11, by - 4 + flap), INK_BGR, max(2, cam.scale(2.2)), lineType=cv2.LINE_AA)

    def draw_background(self, canvas: np.ndarray, cam: Camera, t_sec: float, scatter_t: float = 0.0, gust_x: Optional[float] = None) -> None:
        h_px, w_px = canvas.shape[:2]
        np.copyto(canvas, self._get_sky_buffer(w_px, h_px))

        # 1. Sun & glow
        sun_c = cam.pt(185, 108, parallax=0.05)
        CanvasDraw.blend_ellipse(canvas, sun_c, (cam.scale(125), cam.scale(125)), 0, rgb(255, 246, 178), alpha=0.16)
        CanvasDraw.blend_ellipse(canvas, sun_c, (cam.scale(78), cam.scale(78)), 0, rgb(255, 244, 150), alpha=0.30)
        cv2.circle(canvas, sun_c, cam.scale(36), rgb(255, 242, 128), -1, lineType=cv2.LINE_AA)

        # 2. Additive diagonal god-rays
        key = (w_px, h_px)
        if key not in self._ray_cache:
            self._ray_cache[key] = np.zeros((h_px, w_px, 3), dtype=np.uint8)
        ray_buf = self._ray_cache[key]
        ray_h = min(h_px, int(h_px * 0.85))
        ray_buf[:ray_h] = 0
        for rx0, rw, val in ((140, 120, 16), (360, 165, 14), (680, 130, 12), (1040, 150, 10)):
            ray_pts = cam.pts([(rx0, -40), (rx0 + rw, -40), (rx0 + rw + 380, 650), (rx0 + 380, 650)], parallax=0.18)
            cv2.fillPoly(ray_buf, [ray_pts], (int(val * 0.55), int(val * 0.90), val))
        cv2.add(canvas[:ray_h], ray_buf[:ray_h], dst=canvas[:ray_h])

        # 3. Drifting clouds
        for cx, cy, sc in ((140, 118, 1.0), (540, 86, 1.25), (960, 136, 0.95), (1380, 98, 1.15), (1820, 128, 1.05)):
            self._draw_cloud(canvas, cam, cx + t_sec * 11.0, cy, scale=sc, parallax=0.14)

        # 4. Distant batched city skyline
        buildings = (
            (-250, 75, 130), (-165, 95, 175), (-60, 80, 145), (30, 110, 200),
            (150, 70, 135), (230, 120, 235), (360, 85, 160), (455, 95, 185),
            (560, 130, 215), (700, 80, 150), (790, 110, 195), (910, 90, 165),
            (1010, 125, 230), (1145, 85, 155), (1240, 100, 185), (1350, 115, 205),
        )
        base_city_y = 478
        b_polys, lit_polys, win_polys = [], [], []
        for bx, bw, bh in buildings:
            b_polys.append(cam.pts([(bx, base_city_y), (bx, base_city_y - bh), (bx + bw, base_city_y - bh), (bx + bw, base_city_y)], parallax=0.24))
            lit_polys.append(cam.pts([(bx, base_city_y), (bx, base_city_y - bh), (bx + 10, base_city_y - bh), (bx + 10, base_city_y)], parallax=0.24))
            for wy in range(base_city_y - bh + 18, base_city_y - 30, 26):
                for wx_i in range(bx + 18, bx + bw - 14, 24):
                    win_polys.append(cam.pts([(wx_i, wy), (wx_i + 8, wy), (wx_i + 8, wy + 10), (wx_i, wy + 10)], parallax=0.24))
        cv2.fillPoly(canvas, b_polys, rgb(162, 194, 218))
        cv2.fillPoly(canvas, lit_polys, rgb(192, 218, 236))
        if win_polys:
            cv2.fillPoly(canvas, win_polys, rgb(198, 224, 242))

        # 5. Rolling park hills & midground lawn
        hill_pts = [(-800, 620)] + [
            (hx, 442 + math.sin(hx * 0.0042) * 28 + math.cos(hx * 0.0085) * 14)
            for hx in range(-800, 2800, 80)
        ] + [(2800, 620)]
        cv2.fillPoly(canvas, [cam.pts(hill_pts, parallax=0.36)], rgb(124, 192, 120))
        cv2.fillPoly(canvas, [cam.pts([(-800, 468), (2800, 468), (2800, 750), (-800, 750)], parallax=0.78)], rgb(90, 168, 84))

        # 6. Wrought-iron fence & swaying trees
        fence_y = 468
        rail1 = cam.pts([(-700, fence_y - 36), (2600, fence_y - 36)], parallax=0.78)
        rail2 = cam.pts([(-700, fence_y - 10), (2600, fence_y - 10)], parallax=0.78)
        cv2.line(canvas, tuple(rail1[0]), tuple(rail1[1]), rgb(54, 62, 68), max(2, cam.scale(3.0)), lineType=cv2.LINE_AA)
        cv2.line(canvas, tuple(rail2[0]), tuple(rail2[1]), rgb(54, 62, 68), max(2, cam.scale(3.0)), lineType=cv2.LINE_AA)
        for px_w in range(-600, 2500, 26):
            cv2.line(canvas, cam.pt(px_w, fence_y + 2, parallax=0.78), cam.pt(px_w, fence_y - 44, parallax=0.78),
                     rgb(54, 62, 68), max(2, cam.scale(2.4)), lineType=cv2.LINE_AA)
        for pillar_x in range(-500, 2400, 260):
            CanvasDraw.poly_outlined(canvas, cam, [(pillar_x - 10, fence_y + 4), (pillar_x + 10, fence_y + 4),
                                                   (pillar_x + 10, fence_y - 54), (pillar_x - 10, fence_y - 54)],
                                     rgb(172, 168, 158), outline_w=2.0, parallax=0.78)
            CanvasDraw.poly_outlined(canvas, cam, [(pillar_x - 13, fence_y - 54), (pillar_x + 13, fence_y - 54),
                                                   (pillar_x + 11, fence_y - 61), (pillar_x - 11, fence_y - 61)],
                                     rgb(194, 190, 180), outline_w=1.8, parallax=0.78)

        sway = math.sin(t_sec * 1.9)
        for tx, tsc, sh in ((40, 1.05, 1), (340, 0.92, 0), (740, 1.15, 1), (1160, 0.98, 0), (1560, 1.1, 1), (1950, 1.0, 0)):
            self._draw_tree(canvas, cam, tx, 482, scale=tsc, sway=sway + tx * 0.001, parallax=0.78, shade=sh)

        # 7. Ground lawn, flagstone path & dappled canopy shadows
        cv2.fillPoly(canvas, [cam.pts([(-800, 488), (2800, 488), (2800, 526), (-800, 526)])], rgb(86, 170, 78))
        cv2.fillPoly(canvas, [cam.pts([(-800, 526), (2800, 526), (2800, 628), (-800, 628)])], rgb(218, 210, 194))
        for idx_s, sx in enumerate(range(-600, 2600, 140)):
            if idx_s % 2 == 0:
                cv2.fillPoly(canvas, [cam.pts([(sx, 530), (sx + 140, 530), (sx + 122, 625), (sx - 18, 625)])], rgb(212, 204, 188))
            cv2.line(canvas, cam.pt(sx, 530), cam.pt(sx - 18, 625), rgb(186, 178, 164), max(1, cam.scale(2.0)), lineType=cv2.LINE_AA)

        for dap_x, dap_y, rx_d in ((180, 575, 85), (490, 560, 70), (780, 588, 95), (1150, 572, 82), (1480, 580, 88)):
            CanvasDraw.blend_ellipse(canvas, cam.pt(dap_x + math.sin(t_sec * 1.2) * 4, dap_y),
                                     (cam.scale(rx_d), cam.scale(22)), 6, rgb(164, 162, 154), alpha=0.22)

        cv2.fillPoly(canvas, [cam.pts([(-800, 521), (2800, 521), (2800, 529), (-800, 529)])], rgb(186, 182, 170))
        cv2.line(canvas, cam.pt(-800, 521), cam.pt(2800, 521), (35, 45, 35), max(2, cam.scale(2.8)), lineType=cv2.LINE_AA)
        cv2.line(canvas, cam.pt(-800, 628), cam.pt(2800, 628), (40, 50, 40), max(2, cam.scale(2.8)), lineType=cv2.LINE_AA)
        cv2.fillPoly(canvas, [cam.pts([(-800, 628), (2800, 628), (2800, 900), (-800, 900)])], rgb(72, 154, 66))

        # 8. Wind-reactive grass blades & wildflowers
        for gx in range(-200, 1750, 55):
            gy = 520 if (gx % 110 == 0) else 638
            bend = math.sin(t_sec * 3.0 + gx * 0.05) * 3.5
            if gust_x is not None and abs(gx - gust_x) < 120:
                bend += (120 - abs(gx - gust_x)) * 0.14
            for blade_dx in (-5, 0, 5):
                cv2.line(canvas, cam.pt(gx + blade_dx, gy), cam.pt(gx + blade_dx + bend, gy - 11),
                         rgb(52, 126, 48), max(1, cam.scale(2.0)), lineType=cv2.LINE_AA)
            if gx % 165 == 0:
                fcol = rgb(255, 232, 92) if (gx % 330 == 0) else rgb(255, 195, 220)
                cv2.circle(canvas, cam.pt(gx + bend * 0.8, gy - 11), max(2, cam.scale(3.4)), fcol, -1, lineType=cv2.LINE_AA)

        # 9. Props & birds
        self._draw_park_sign(canvas, cam, 145, 524)
        self._draw_hydrant(canvas, cam, 430, 524)
        self._draw_lamp_post(canvas, cam, 520, 522)
        self._draw_lamp_post(canvas, cam, 1280, 522)
        self._draw_birds(canvas, cam, 1280, 522, t_sec, scatter_t=scatter_t)
        self._draw_bush(canvas, cam, 270, 530, scale=1.05)
        self._draw_bush(canvas, cam, 820, 524, scale=0.85)
        self._draw_bush(canvas, cam, 1140, 524, scale=0.92)

    @staticmethod
    def draw_bench(canvas: np.ndarray, cam: Camera, wx: float, ground_y: float, bounce_y: float = 0.0) -> None:
        gy = ground_y + bounce_y
        CanvasDraw.blend_poly(canvas, cam.pts([(wx - 68, ground_y + 2), (wx + 74, ground_y + 2), (wx + 104, ground_y + 24), (wx - 44, ground_y + 24)]),
                              (34, 42, 46), alpha=0.26)
        for lx in (-54, 54):
            CanvasDraw.poly_outlined(canvas, cam, [(wx + lx - 4, gy - 32), (wx + lx + 4, gy - 32), (wx + lx + 6, ground_y + 3), (wx + lx - 4, ground_y + 3)],
                                     rgb(42, 46, 54), outline_w=2.4)
        for py in (-62, -48):
            CanvasDraw.poly_cel(
                canvas, cam,
                [(wx - 66, gy + py), (wx + 66, gy + py), (wx + 66, gy + py + 11), (wx - 66, gy + py + 11)],
                rgb(186, 114, 58),
                shadow_world_pts=[(wx + 10, gy + py + 4), (wx + 66, gy + py + 4), (wx + 66, gy + py + 11), (wx + 10, gy + py + 11)],
                rim_world_pts=[(wx - 64, gy + py + 1.5), (wx + 64, gy + py + 1.5)],
                outline_w=2.4,
            )
        CanvasDraw.poly_cel(
            canvas, cam,
            [(wx - 70, gy - 34), (wx + 70, gy - 34), (wx + 70, gy - 23), (wx - 70, gy - 23)],
            rgb(208, 134, 72),
            shadow_world_pts=[(wx - 70, gy - 28), (wx + 70, gy - 28), (wx + 70, gy - 23), (wx - 70, gy - 23)],
            rim_world_pts=[(wx - 68, gy - 32.5), (wx + 68, gy - 32.5)],
            outline_w=2.6,
        )
        for lx in (-64, 64):
            CanvasDraw.poly_outlined(canvas, cam, [(wx + lx - 5, gy - 44), (wx + lx + 5, gy - 44), (wx + lx + 5, gy - 32), (wx + lx - 5, gy - 32)],
                                     rgb(42, 46, 54), outline_w=2.2)

    @staticmethod
    def draw_foreground(canvas: np.ndarray, cam: Camera, t_sec: float) -> None:
        fg_col = rgb(34, 88, 40)
        for fx in (120, 880, 1680):
            for dx, dy, r in ((-45, 10, 48), (15, -5, 55), (65, 15, 42)):
                cv2.circle(canvas, cam.pt(fx + dx, 735 + dy, parallax=1.32), max(4, cam.scale(r)), fg_col, -1, lineType=cv2.LINE_AA)
        for i in range(12):
            lx = ((i * 195 + t_sec * (32 + (i % 3) * 14)) % 1800) - 100
            ly = 160 + ((i * 137 + t_sec * 18) % 420) + math.sin(t_sec * 2.5 + i) * 14
            p1 = cam.pt(lx, ly, parallax=1.15)
            if i % 3 == 0:
                cv2.line(canvas, p1, cam.pt(lx + 7, ly + 3, parallax=1.15), rgb(212, 232, 112), max(2, cam.scale(3.0)), lineType=cv2.LINE_AA)
            else:
                r_m = max(2, cam.scale(2.8))
                CanvasDraw.blend_ellipse(canvas, p1, (r_m, r_m), 0, rgb(255, 248, 195), alpha=0.55)


# ==============================================================================
# 7. PARTICLES, ACTION FX, COMIC CALLOUTS & TRANSITIONS
# ==============================================================================

class DustSystem:
    """Manages expanding footstep/landing dust puffs and concrete impact chips."""

    def __init__(self) -> None:
        self.puffs: List[Dict[str, float]] = []
        self.chips: List[Dict[str, float]] = []

    def spawn_burst(self, wx: float, wy: float, count: int = 5, vx_bias: float = 0.0, scale: float = 1.0) -> None:
        for i in range(count):
            ang = math.pi * (0.1 + 0.8 * (i / max(1, count - 1)))
            spd = 35.0 + (i % 3) * 28.0
            self.puffs.append({
                "x": wx + (i - count * 0.5) * 6.0, "y": wy - 4.0,
                "vx": vx_bias - math.cos(ang) * spd, "vy": -math.sin(ang) * spd * 0.75 - 12.0,
                "r": (9.0 + (i % 3) * 4.5) * scale, "age": 0.0, "life": 0.36 + (i % 2) * 0.12,
            })

    def spawn_debris(self, wx: float, wy: float, count: int = 6) -> None:
        for i in range(count):
            ang = math.pi * (0.2 + 0.6 * (i / max(1, count - 1)))
            spd = 95.0 + (i % 3) * 45.0
            self.chips.append({
                "x": wx, "y": wy - 4.0,
                "vx": -math.cos(ang) * spd, "vy": -math.sin(ang) * spd - 40.0,
                "sz": 3.5 + (i % 2) * 2.0, "age": 0.0, "life": 0.45,
            })

    def update(self, dt: float) -> None:
        alive_p = []
        for p in self.puffs:
            p["age"] += dt
            if p["age"] < p["life"]:
                p["x"] += p["vx"] * dt
                p["y"] += p["vy"] * dt
                p["vx"] *= 0.90
                p["vy"] *= 0.92
                p["r"] += 18.0 * dt
                alive_p.append(p)
        self.puffs = alive_p

        alive_c = []
        for c in self.chips:
            c["age"] += dt
            if c["age"] < c["life"]:
                c["x"] += c["vx"] * dt
                c["y"] += c["vy"] * dt
                c["vy"] += 480.0 * dt
                alive_c.append(c)
        self.chips = alive_c

    def draw(self, canvas: np.ndarray, cam: Camera) -> None:
        for p in self.puffs:
            t = p["age"] / p["life"]
            r = max(2, cam.scale(p["r"]))
            col = rgb(248, 244, 234) if t < 0.5 else rgb(224, 218, 206)
            CanvasDraw.blend_ellipse(canvas, cam.pt(p["x"], p["y"]), (r, r), 0, col, alpha=clamp(0.68 * (1.0 - t * 0.65), 0.12, 0.70))
        for ch in self.chips:
            x, y, s = ch["x"], ch["y"], ch["sz"]
            CanvasDraw.poly_outlined(canvas, cam, [(x - s, y - s), (x + s, y - s * 0.6), (x + s * 0.5, y + s), (x - s * 0.8, y + s * 0.4)],
                                     rgb(164, 156, 142), outline_w=1.5)


class ActionFXRenderer:
    """Renders comic callouts, flying props, smears, shockwaves, lightning & screen wipes."""

    def __init__(self) -> None:
        self._font_cache: Dict[int, ImageFont.FreeTypeFont] = {}

    def _get_font(self, size_px: int) -> ImageFont.ImageFont:
        size_px = max(12, int(size_px))
        if size_px not in self._font_cache:
            font = None
            for path in COMIC_FONT_CANDIDATES:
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
                    font = ImageFont.load_default()
            self._font_cache[size_px] = font
        return self._font_cache[size_px]

    @staticmethod
    def draw_coffee_steam(canvas: np.ndarray, cam: Camera, hand_pt: Point2D, t_sec: float, wind_x: float = 0.0) -> None:
        for i in range(3):
            phase = (t_sec * 1.4 + i * 0.33) % 1.0
            sx = hand_pt[0] + math.sin(phase * 6.0 + i) * 4.0 + wind_x * phase * 22.0
            sy = hand_pt[1] - 18.0 - phase * 26.0
            r = max(2, cam.scale(3.5 + phase * 3.0))
            CanvasDraw.blend_ellipse(canvas, cam.pt(sx, sy), (r, r), 0, (252, 252, 255), alpha=(1.0 - phase) * 0.55)

    @staticmethod
    def draw_whistle_sonic_rings(canvas: np.ndarray, cam: Camera, origin_w: Point2D, prog: float) -> None:
        for i in range(3):
            u = prog * 2.5 - i * 0.25
            if 0.0 < u < 1.0:
                cx, cy = origin_w[0] + 18 + u * 85.0, origin_w[1] - u * 10.0
                r = max(3, cam.scale(8.0 + u * 28.0))
                cv2.ellipse(canvas, cam.pt(cx, cy), (max(2, int(r * 0.55)), r), 0, -65, 65,
                            rgb(255, 242, 120), max(2, cam.scale(2.6)), lineType=cv2.LINE_AA)

    @staticmethod
    def draw_lens_star_glint(canvas: np.ndarray, cam: Camera, center_w: Point2D, scale: float = 1.0, alpha: float = 1.0) -> None:
        if alpha <= 0.05:
            return
        c = cam.pt(*center_w)
        r_long, r_short = cam.scale(48 * scale), cam.scale(14 * scale)
        pts_h = np.array([[c[0] - r_long, c[1]], [c[0], c[1] - cam.scale(3.5 * scale)],
                          [c[0] + r_long, c[1]], [c[0], c[1] + cam.scale(3.5 * scale)]], dtype=np.int32)
        pts_v = np.array([[c[0], c[1] - r_short], [c[0] + cam.scale(3.0 * scale), c[1]],
                          [c[0], c[1] + r_short], [c[0] - cam.scale(3.0 * scale), c[1]]], dtype=np.int32)
        CanvasDraw.blend_poly(canvas, pts_h, WHITE_BGR, alpha=alpha)
        CanvasDraw.blend_poly(canvas, pts_v, WHITE_BGR, alpha=alpha)
        CanvasDraw.blend_ellipse(canvas, c, (cam.scale(8 * scale), cam.scale(8 * scale)), 0, (255, 252, 220), alpha=alpha * 0.85)

    @staticmethod
    def draw_clash_lightning(canvas: np.ndarray, cam: Camera, center_w: Point2D, t_sec: float, intensity: float = 1.0) -> None:
        rng = np.random.RandomState(int(t_sec * 60) % 1000 + 7)
        for k in range(6):
            ang = k * (math.pi / 3.0) + rng.uniform(-0.25, 0.25)
            pts = [cam.pt(*center_w)]
            for seg in range(1, 5):
                r = seg * 26.0 * intensity
                a_j = ang + rng.uniform(-0.35, 0.35)
                pts.append(cam.pt(center_w[0] + math.cos(a_j) * r, center_w[1] + math.sin(a_j) * r))
            arr = np.array(pts, dtype=np.int32)
            cv2.polylines(canvas, [arr], False, rgb(120, 235, 255), max(3, cam.scale(5.0)), lineType=cv2.LINE_AA)
            cv2.polylines(canvas, [arr], False, WHITE_BGR, max(1, cam.scale(2.2)), lineType=cv2.LINE_AA)

    @staticmethod
    def draw_flying_shades(canvas: np.ndarray, cam: Camera, center_w: Point2D, angle_deg: float = 0.0) -> None:
        a = math.radians(angle_deg)
        wp = lambda lx, ly: rot_offset(center_w, lx, ly, a)
        for ox in (-9.0, 9.0):
            lens = [wp(ox - 7.0, -4.8), wp(ox + 7.2, -4.8), wp(ox + 6.2, 3.0),
                    wp(ox + 2.0, 6.2), wp(ox - 3.8, 5.5), wp(ox - 6.6, 2.0)]
            CanvasDraw.poly_outlined(canvas, cam, lens, rgb(22, 32, 48), outline_bgr=rgb(212, 182, 82), outline_w=2.0)
        cv2.line(canvas, cam.pt(*wp(-3, -3)), cam.pt(*wp(3, -3)), rgb(212, 182, 82), max(2, cam.scale(2.2)), lineType=cv2.LINE_AA)

    @staticmethod
    def draw_flying_police_cap(canvas: np.ndarray, cam: Camera, center_w: Point2D, angle_deg: float = 0.0, facing: int = 1) -> None:
        a = math.radians(angle_deg)
        wp = lambda lx, ly: rot_offset(center_w, lx * facing, ly, a)
        CanvasDraw.poly_outlined(canvas, cam, [wp(-24, -2), wp(-28, -18), wp(0, -23), wp(28, -16), wp(24, 0)], rgb(36, 62, 122), outline_w=3.0)
        CanvasDraw.poly_outlined(canvas, cam, [wp(-23, -2), wp(24, 0), wp(23, 6), wp(-22, 6)], rgb(24, 28, 38), outline_w=2.2)
        CanvasDraw.poly_outlined(canvas, cam, [wp(12, 4), wp(34, 8), wp(30, 12), wp(8, 7)], rgb(20, 22, 28), outline_w=2.4)
        CanvasDraw.poly_outlined(canvas, cam, [wp(6, -15), wp(14, -13), wp(12, -4), wp(5, -4)], rgb(252, 212, 52), outline_w=1.6)

    @staticmethod
    def draw_dizzy_stars(canvas: np.ndarray, cam: Camera, head_c: Point2D, t_sec: float) -> None:
        for i in range(3):
            ang = t_sec * 6.5 + i * (2 * math.pi / 3)
            sx, sy = head_c[0] + math.cos(ang) * 28.0, head_c[1] - 36.0 + math.sin(ang) * 7.5
            pts = [
                (sx + math.cos(k * math.pi / 5 + t_sec * 4.0) * (7.0 if k % 2 == 0 else 3.0),
                 sy + math.sin(k * math.pi / 5 + t_sec * 4.0) * (7.0 if k % 2 == 0 else 3.0))
                for k in range(10)
            ]
            CanvasDraw.poly_outlined(canvas, cam, pts, rgb(255, 226, 62), outline_w=1.6)

    @staticmethod
    def draw_anger_steam(canvas: np.ndarray, cam: Camera, head_c: Point2D, t_sec: float) -> None:
        vx, vy = head_c[0] + 19, head_c[1] - 19
        ow = max(2, cam.scale(2.6))
        for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            cv2.line(canvas, cam.pt(vx + dx * 2, vy + dy * 6), cam.pt(vx + dx * 6, vy + dy * 2), rgb(238, 42, 48), ow, lineType=cv2.LINE_AA)
        for sgn in (-1, 1):
            for k in range(2):
                phase = (t_sec * 3.2 + k * 0.5 + (0.25 if sgn > 0 else 0.0)) % 1.0
                CanvasDraw.circle_outlined(
                    canvas, cam, (head_c[0] + sgn * (28 + phase * 26), head_c[1] - 12 - phase * 32),
                    5.5 + phase * 7.5, (248, 248, 252), outline_w=1.8,
                )

    @staticmethod
    def draw_phone_like_bubble(canvas: np.ndarray, cam: Camera, world_pt: Point2D, scale: float = 1.0) -> None:
        c = cam.pt(*world_pt)
        rx, ry = cam.scale(22 * scale), cam.scale(15 * scale)
        cv2.ellipse(canvas, c, (rx, ry), 0, 0, 360, WHITE_BGR, -1, lineType=cv2.LINE_AA)
        cv2.ellipse(canvas, c, (rx, ry), 0, 0, 360, (24, 24, 28), max(2, cam.scale(2.4)), lineType=cv2.LINE_AA)
        hx, hy = world_pt
        heart = [(hx, hy + 6 * scale), (hx - 8 * scale, hy - 1 * scale), (hx - 5 * scale, hy - 6 * scale),
                 (hx, hy - 2 * scale), (hx + 5 * scale, hy - 6 * scale), (hx + 8 * scale, hy - 1 * scale)]
        CanvasDraw.poly_outlined(canvas, cam, heart, rgb(248, 72, 118), outline_w=1.4)

    @staticmethod
    def draw_speed_lines(
        canvas: np.ndarray, w_px: int, h_px: int, intensity: float = 1.0, seed: int = 0,
        radial: bool = False, center_px: Optional[Px2D] = None,
    ) -> None:
        if intensity <= 0.02:
            return
        rng = np.random.RandomState(seed)
        if not radial:
            for _ in range(int(20 * intensity)):
                y = rng.randint(int(h_px * 0.08), int(h_px * 0.92))
                x1 = rng.randint(0, int(w_px * 0.75))
                length = rng.randint(int(w_px * 0.14), int(w_px * 0.44))
                col = WHITE_BGR if rng.rand() > 0.25 else rgb(180, 224, 255)
                cv2.line(canvas, (x1, y), (min(w_px, x1 + length), y), col, rng.randint(3, 8), lineType=cv2.LINE_AA)
        else:
            cx, cy = center_px if center_px else (w_px // 2, h_px // 2)
            for _ in range(int(42 * intensity)):
                ang = rng.uniform(0, 2 * math.pi)
                r_in = rng.uniform(w_px * 0.25, w_px * 0.39)
                r_out = w_px * 0.80
                p1 = (int(cx + math.cos(ang) * r_in), int(cy + math.sin(ang) * r_in))
                p2 = (int(cx + math.cos(ang) * r_out), int(cy + math.sin(ang) * r_out))
                col = WHITE_BGR if rng.rand() > 0.35 else (35, 38, 46)
                cv2.line(canvas, p1, p2, col, rng.randint(3, 8), lineType=cv2.LINE_AA)

    @staticmethod
    def draw_arc_smear(
        canvas: np.ndarray, cam: Camera, center_w: Point2D, radius_w: float,
        start_deg: float, end_deg: float, color_bgr: ColorBGR = WHITE_BGR, thickness_w: float = 14.0, alpha: float = 0.72,
    ) -> None:
        c = cam.pt(*center_w)
        r, th = max(4, cam.scale(radius_w)), max(2, cam.scale(thickness_w))
        pad = r + th + 6
        CanvasDraw.blend_roi(
            canvas, c[0] - pad, c[1] - pad, c[0] + pad, c[1] + pad,
            lambda ov, ox, oy: cv2.ellipse(ov, (c[0] - ox, c[1] - oy), (r, r), cam.rot_deg, start_deg, end_deg, color_bgr, th, lineType=cv2.LINE_AA),
            alpha,
        )

    @staticmethod
    def draw_shockwave(canvas: np.ndarray, cam: Camera, center_w: Point2D, radius_w: float, thickness_w: float = 6.0, alpha: float = 0.8) -> None:
        if alpha <= 0.02 or radius_w <= 2:
            return
        c = cam.pt(*center_w)
        r, th = max(2, cam.scale(radius_w)), max(2, cam.scale(thickness_w))
        pad = r + th + 6

        def _draw(ov: np.ndarray, ox: int, oy: int) -> None:
            lc = (c[0] - ox, c[1] - oy)
            cv2.circle(ov, lc, r, WHITE_BGR, th, lineType=cv2.LINE_AA)
            cv2.circle(ov, lc, max(2, int(r * 0.85)), rgb(255, 224, 96), max(1, th // 2), lineType=cv2.LINE_AA)

        CanvasDraw.blend_roi(canvas, c[0] - pad, c[1] - pad, c[0] + pad, c[1] + pad, _draw, alpha)

    def draw_comic_callout(
        self, canvas: np.ndarray, cam: Camera, world_pt: Point2D, text: str,
        bg_bgr: ColorBGR = CALLOUT_YELLOW_BGR, text_bgr: ColorBGR = (20, 20, 24),
        scale: float = 1.0, burst: bool = True, font_size_w: float = 28.0,
    ) -> None:
        px, py = cam.pt(*world_pt)
        if burst:
            spikes = 12
            r_ox, r_oy = cam.scale(68 * scale), cam.scale(40 * scale)
            r_ix, r_iy = cam.scale(46 * scale), cam.scale(26 * scale)
            pts_np = np.array([
                [int(px + math.cos(i * math.pi / spikes) * (r_ox if i % 2 == 0 else r_ix)),
                 int(py + math.sin(i * math.pi / spikes) * (r_oy if i % 2 == 0 else r_iy))]
                for i in range(spikes * 2)
            ], dtype=np.int32)
            cv2.fillPoly(canvas, [pts_np + cam.scale(4)], (24, 24, 30), lineType=cv2.LINE_AA)
            cv2.fillPoly(canvas, [pts_np], bg_bgr, lineType=cv2.LINE_AA)
            cv2.polylines(canvas, [pts_np], True, INK_BGR, max(2, cam.scale(3.6)), lineType=cv2.LINE_AA)

        fsize = max(14, int(font_size_w * scale * cam.zoom * cam.ss))
        font = self._get_font(fsize)
        dummy = Image.new("RGBA", (10, 10))
        bbox = ImageDraw.Draw(dummy).textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad = max(10, int(fsize * 0.35))
        box_w, box_h = tw + pad * 2, th + pad * 2
        txt_img = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
        text_rgb = (text_bgr[2], text_bgr[1], text_bgr[0], 255)
        ImageDraw.Draw(txt_img).text(
            (pad - bbox[0], pad - bbox[1]), text, font=font, fill=text_rgb,
            stroke_width=max(2, int(fsize * 0.13)), stroke_fill=(255, 255, 255, 255),
        )
        arr = np.array(txt_img)
        x0, y0 = px - box_w // 2, py - box_h // 2
        h_px, w_px = canvas.shape[:2]
        x1, y1 = max(0, x0), max(0, y0)
        x2, y2 = min(w_px, x0 + box_w), min(h_px, y0 + box_h)
        if x2 > x1 and y2 > y1:
            sub = arr[(y1 - y0):(y2 - y0), (x1 - x0):(x2 - x0)]
            alpha_m = sub[:, :, 3:4].astype(np.float32) / 255.0
            rgb_part = sub[:, :, :3][:, :, ::-1].astype(np.float32)
            dst = canvas[y1:y2, x1:x2].astype(np.float32)
            canvas[y1:y2, x1:x2] = np.clip(rgb_part * alpha_m + dst * (1.0 - alpha_m), 0, 255).astype(np.uint8)

    @staticmethod
    def apply_impact_flash(canvas: np.ndarray, mode: str = "white", strength: float = 0.65) -> None:
        if mode == "invert":
            if strength >= 0.65:
                # 1-frame stark graphic sakuga ink & sunlit paper silhouette flash
                gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
                ink_mask = gray < 142
                canvas[:] = rgb(252, 248, 232)
                canvas[ink_mask] = (22, 24, 34)
            else:
                cv2.convertScaleAbs(canvas, alpha=1.22, beta=18, dst=canvas)
        else:
            s = clamp(strength, 0.0, 0.45)
            cv2.convertScaleAbs(canvas, alpha=1.0 + s * 0.45, beta=75.0 * s, dst=canvas)

    @staticmethod
    def apply_diagonal_slash_transition(canvas: np.ndarray, progress: float) -> None:
        if progress <= 0.0 or progress >= 1.0:
            return
        h_px, w_px = canvas.shape[:2]
        cx = lerp(-w_px * 0.35, w_px * 1.35, ease_out_cubic(progress))
        band_w, slant = w_px * 0.42, w_px * 0.24
        pts_black = np.array([
            [int(cx - band_w * 0.5 + slant), 0], [int(cx + band_w * 0.5 + slant), 0],
            [int(cx + band_w * 0.5 - slant), h_px], [int(cx - band_w * 0.5 - slant), h_px],
        ], dtype=np.int32)
        pts_gold = np.array([
            [int(cx + band_w * 0.42 + slant), 0], [int(cx + band_w * 0.56 + slant), 0],
            [int(cx + band_w * 0.56 - slant), h_px], [int(cx + band_w * 0.42 - slant), h_px],
        ], dtype=np.int32)
        cv2.fillPoly(canvas, [pts_black], (18, 20, 26), lineType=cv2.LINE_AA)
        cv2.fillPoly(canvas, [pts_gold], rgb(255, 212, 54), lineType=cv2.LINE_AA)

    @staticmethod
    def apply_cinema_bars(canvas: np.ndarray, ratio: float = 0.0) -> None:
        if ratio <= 0.005:
            return
        h_px, w_px = canvas.shape[:2]
        bar_h = int(h_px * 0.105 * ratio)
        if bar_h > 0:
            cv2.rectangle(canvas, (0, 0), (w_px, bar_h), (12, 12, 16), -1)
            cv2.rectangle(canvas, (0, h_px - bar_h), (w_px, h_px), (12, 12, 16), -1)

    @staticmethod
    def apply_iris_wipe(canvas: np.ndarray, open_progress: float, center_px: Optional[Px2D] = None) -> None:
        if open_progress >= 0.999:
            return
        h_px, w_px = canvas.shape[:2]
        cx, cy = center_px if center_px else (w_px // 2, h_px // 2)
        r = max(0, int(math.hypot(w_px, h_px) * 0.65 * clamp(open_progress, 0.0, 1.0)))
        mask = np.zeros((h_px, w_px), dtype=np.uint8)
        if r > 0:
            cv2.circle(mask, (int(cx), int(cy)), r, 255, -1, lineType=cv2.LINE_AA)
        canvas[mask == 0] = 12


# ==============================================================================
# 8. STUDIO POST-PROCESSING PIPELINE (BLOOM, CHROMATIC ABERRATION, VIGNETTE)
# ==============================================================================

class StudioPostProcessor:
    """Applies impact RGB aberration, quarter-res warm bloom, vignette & color grading."""

    def __init__(self, width: int = VIDEO_WIDTH, height: int = VIDEO_HEIGHT) -> None:
        self.w = width
        self.h = height
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        nx = (xx - width * 0.5) / (width * 0.5)
        ny = (yy - height * 0.5) / (height * 0.5)
        vig = np.clip(1.0 - VIGNETTE_STRENGTH * (nx * nx + ny * ny), VIGNETTE_FLOOR, 1.0)
        vw = np.dstack([vig * WARM_GRADE_BGR[0], vig * WARM_GRADE_BGR[1], vig * WARM_GRADE_BGR[2]])
        self._vw_u8 = np.ascontiguousarray(np.clip(vw * 220.0, 0, 255).astype(np.uint8))

    def process(self, img_bgr: np.ndarray, chroma_shift: int = 0, bloom_gain: float = BLOOM_GAIN_DEFAULT) -> np.ndarray:
        if chroma_shift >= 1:
            s = int(chroma_shift)
            shifted = img_bgr.copy()
            shifted[:, s:, 2] = img_bgr[:, :-s, 2]
            shifted[:, :-s, 0] = img_bgr[:, s:, 0]
            img_bgr = shifted

        if bloom_gain > 0.01:
            small = cv2.resize(img_bgr, (self.w // 4, self.h // 4), interpolation=cv2.INTER_LINEAR)
            bright = cv2.subtract(small, BLOOM_THRESHOLD)
            blur = cv2.GaussianBlur(bright, (15, 15), 5.0)
            blur = cv2.convertScaleAbs(blur, alpha=bloom_gain)
            glow = cv2.resize(blur, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            out = cv2.add(img_bgr, glow)
        else:
            out = img_bgr

        return cv2.multiply(out, self._vw_u8, scale=1.0 / 220.0)


# ==============================================================================
# 9. PROCEDURAL 48 KHZ STEREO SOUNDTRACK & FOLEY SYNTHESIZER
# ==============================================================================

class SoundtrackSynthesizer:
    """Synthesizes a 136 BPM chase funk groove and 17 frame-synced stereo foley SFX."""

    def __init__(self, sample_rate: int = AUDIO_SAMPLE_RATE, bpm: float = MUSIC_BPM) -> None:
        self.sr = sample_rate
        self.bpm = bpm

    def _env_ad(self, n: int, attack_s: float = 0.005, decay_s: float = 0.15) -> np.ndarray:
        t = np.arange(n, dtype=np.float32) / self.sr
        return np.clip(t / max(1e-4, attack_s), 0.0, 1.0) * np.exp(-t / max(1e-4, decay_s))

    def _add_clip(self, buf: np.ndarray, start_s: float, sig_l: np.ndarray, sig_r: Optional[np.ndarray] = None) -> None:
        if sig_r is None:
            sig_r = sig_l
        i0 = int(round(start_s * self.sr))
        if i0 >= buf.shape[0]:
            return
        i1 = min(buf.shape[0], i0 + len(sig_l))
        n = i1 - i0
        if n > 0:
            buf[i0:i1, 0] += sig_l[:n]
            buf[i0:i1, 1] += sig_r[:n]

    def _synth_whoosh(self, dur: float, pitch_lo: float, pitch_hi: float, amp: float, pan: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        n = int(dur * self.sr)
        t = np.linspace(0.0, 1.0, n, dtype=np.float32)
        noise = np.random.RandomState(101).randn(n).astype(np.float32)
        freq = pitch_lo + (pitch_hi - pitch_lo) * np.sin(t * math.pi)
        tone = np.sin(2.0 * math.pi * np.cumsum(freq) / self.sr) * 0.35
        env = np.maximum(0.0, np.sin(t * math.pi)) ** 1.6
        wind = np.convolve(noise, np.ones(18, dtype=np.float32) / 18.0, mode="same")
        sig = (wind * 0.75 + tone) * env * amp
        return sig * math.sqrt(0.5 * (1.0 - pan)), sig * math.sqrt(0.5 * (1.0 + pan))

    def _synth_boing(self, dur: float = 0.42, amp: float = 0.34) -> np.ndarray:
        n = int(dur * self.sr)
        t = np.arange(n, dtype=np.float32) / self.sr
        f = 220.0 + 340.0 * (1.0 - np.exp(-t * 14.0)) + 45.0 * np.sin(2 * math.pi * 24.0 * t) * np.exp(-t * 4.0)
        return np.sin(2.0 * math.pi * np.cumsum(f) / self.sr) * self._env_ad(n, 0.006, 0.16) * amp

    def _synth_whistle(self, dur: float = 0.55, amp: float = 0.26) -> np.ndarray:
        n = int(dur * self.sr)
        t = np.arange(n, dtype=np.float32) / self.sr
        phase = 2.0 * math.pi * np.cumsum(2780.0 + 210.0 * np.sin(2 * math.pi * 38.0 * t)) / self.sr
        env = np.clip(t / 0.02, 0, 1) * np.clip((dur - t) / 0.05, 0, 1)
        hiss = np.random.RandomState(202).randn(n).astype(np.float32) * 0.08
        return (np.sin(phase) * 0.8 + np.sin(phase * 1.49) * 0.12 + hiss) * env * amp

    def _synth_slash_shing(self, dur: float = 0.34, amp: float = 0.32) -> np.ndarray:
        n = int(dur * self.sr)
        t = np.arange(n, dtype=np.float32) / self.sr
        sig = np.sin(2 * math.pi * 1950 * t) * 0.45 + np.sin(2 * math.pi * 3420 * t) * 0.35 + np.sin(2 * math.pi * 5180 * t) * 0.25
        return sig * self._env_ad(n, 0.004, 0.11) * amp

    def _synth_punch(self, dur: float, f_start: float, f_end: float, crack_amt: float, amp: float) -> np.ndarray:
        n = int(dur * self.sr)
        t = np.arange(n, dtype=np.float32) / self.sr
        freq = f_end + (f_start - f_end) * np.exp(-t * 36.0)
        body = np.sin(2.0 * math.pi * np.cumsum(freq) / self.sr) * self._env_ad(n, 0.002, 0.095)
        crack = np.random.RandomState(303).randn(n).astype(np.float32) * self._env_ad(n, 0.001, 0.028) * crack_amt
        return np.tanh((body + crack) * 1.6) * amp

    def _synth_clash_thunder(self, dur: float = 0.75, amp: float = 0.62) -> np.ndarray:
        n = int(dur * self.sr)
        t = np.arange(n, dtype=np.float32) / self.sr
        sub = np.sin(2 * math.pi * np.cumsum(140 * np.exp(-t * 8.0) + 42) / self.sr) * self._env_ad(n, 0.002, 0.22)
        clang = (np.sin(2 * math.pi * 880 * t) * 0.4 + np.sin(2 * math.pi * 1345 * t) * 0.35 +
                 np.sin(2 * math.pi * 2190 * t) * 0.25) * self._env_ad(n, 0.002, 0.16)
        crackle = np.random.RandomState(404).randn(n).astype(np.float32) * self._env_ad(n, 0.003, 0.18) * 0.55
        return np.tanh((sub * 0.9 + clang * 0.7 + crackle) * 1.4) * amp

    def _synth_shutter(self, amp: float = 0.38) -> np.ndarray:
        n = int(0.08 * self.sr)
        c1 = np.random.RandomState(505).randn(n).astype(np.float32) * self._env_ad(n, 0.001, 0.006)
        return (c1 + np.roll(c1, int(0.026 * self.sr)) * 0.7) * amp

    def _synth_chime(self, amp: float = 0.38) -> np.ndarray:
        dur = 0.55
        n = int(dur * self.sr)
        sig = np.zeros(n, dtype=np.float32)
        for idx, freq in enumerate((880.0, 1108.73, 1318.51, 1760.0)):
            off = int(idx * 0.045 * self.sr)
            m = n - off
            if m > 0:
                tt = np.arange(m, dtype=np.float32) / self.sr
                sig[off:] += np.sin(2 * math.pi * freq * tt) * self._env_ad(m, 0.004, 0.18) * 0.35
        return sig * amp

    def _synth_plop(self, amp: float = 0.42) -> np.ndarray:
        n = int(0.14 * self.sr)
        t = np.arange(n, dtype=np.float32) / self.sr
        return np.sin(2 * math.pi * np.cumsum(190.0 + 380.0 * np.exp(-t * 40.0)) / self.sr) * self._env_ad(n, 0.002, 0.032) * amp

    def _synth_kettle_steam(self, dur: float = 1.85, amp: float = 0.28) -> np.ndarray:
        n = int(dur * self.sr)
        t = np.arange(n, dtype=np.float32) / self.sr
        f = 1150.0 + 620.0 * np.clip(t / 0.8, 0.0, 1.0) + 18.0 * np.sin(2 * math.pi * 16.0 * t)
        phase = 2.0 * math.pi * np.cumsum(f) / self.sr
        steam = np.convolve(np.random.RandomState(606).randn(n).astype(np.float32), np.ones(8, dtype=np.float32) / 8, mode="same") * 0.38
        env = np.clip(t / 0.15, 0, 1) * np.clip((dur - t) / 0.25, 0, 1)
        return (np.sin(phase) * 0.55 + np.sin(phase * 1.503) * 0.20 + steam) * env * amp

    def build_wav(self, duration_s: float, out_wav_path: str) -> str:
        total_samples = int(round(duration_s * self.sr))
        buf = np.zeros((total_samples, 2), dtype=np.float32)

        # 1. Upbeat 136 BPM chase funk groove
        eighth = (60.0 / self.bpm) * 0.5
        bass_pattern = (82.41, 0, 82.41, 98.0, 110.0, 0, 123.47, 110.0,
                        82.41, 0, 98.0, 110.0, 146.83, 123.47, 110.0, 98.0)
        rng = np.random.RandomState(707)
        t, step = 0.0, 0
        while t < duration_s - 0.2:
            if (MUSIC_PAUSE_WINDOW[0] <= t <= MUSIC_PAUSE_WINDOW[1]) or t > MUSIC_CUTOFF_SEC:
                t += eighth
                step += 1
                continue
            vol = 0.55 if t < 2.4 else (0.95 if t < 11.8 else 0.70)
            note = bass_pattern[step % len(bass_pattern)]
            if note > 0:
                n_b = int(0.19 * self.sr)
                tt = np.arange(n_b, dtype=np.float32) / self.sr
                b_sig = (np.sin(2 * math.pi * note * tt) * 0.7 + np.sin(4 * math.pi * note * tt) * 0.25) * self._env_ad(n_b, 0.004, 0.09) * 0.20 * vol
                self._add_clip(buf, t, b_sig)

            sub = step % 4
            if sub == 0:
                self._add_clip(buf, t, self._synth_punch(0.14, 130, 45, 0.08, amp=0.22 * vol))
            elif sub == 2:
                n_sn = int(0.11 * self.sr)
                sn = (rng.randn(n_sn).astype(np.float32) * 0.65 + np.sin(2 * math.pi * 185 * np.arange(n_sn) / self.sr) * 0.35) * self._env_ad(n_sn, 0.002, 0.04) * 0.14 * vol
                self._add_clip(buf, t, sn)
            n_hh = int(0.04 * self.sr)
            self._add_clip(buf, t, rng.randn(n_hh).astype(np.float32) * self._env_ad(n_hh, 0.001, 0.012) * 0.05 * vol)
            t += eighth
            step += 1

        # 2. Frame-synced stereo foley SFX events
        self._add_clip(buf, 0.88, *self._synth_whoosh(0.45, 220, 1100, amp=0.38, pan=-0.2))
        self._add_clip(buf, 1.15, self._synth_boing(0.42, amp=0.34))
        self._add_clip(buf, 1.95, *self._synth_whoosh(0.32, 240, 750, amp=0.28, pan=-0.5))
        self._add_clip(buf, 2.52, self._synth_punch(0.22, 140, 44, 0.20, amp=0.40))
        self._add_clip(buf, 2.85, self._synth_whistle(0.55, amp=0.26))
        self._add_clip(buf, 3.65, self._synth_slash_shing(0.34, amp=0.32))
        self._add_clip(buf, 4.88, *self._synth_whoosh(0.26, 300, 950, amp=0.32, pan=0.0))
        self._add_clip(buf, 5.05, self._synth_punch(0.28, 175, 48, 0.55, amp=0.48))
        self._add_clip(buf, 5.72, self._synth_punch(0.14, 280, 90, 0.50, amp=0.34))
        self._add_clip(buf, 6.20, self._synth_punch(0.36, 230, 46, 0.60, amp=0.58))
        self._add_clip(buf, 7.68, self._synth_punch(0.32, 240, 52, 0.55, amp=0.52))
        self._add_clip(buf, 7.78, self._synth_shutter(amp=0.38))
        self._add_clip(buf, 9.32, self._synth_clash_thunder(0.75, amp=0.62))
        self._add_clip(buf, 10.62, self._synth_chime(amp=0.38))
        self._add_clip(buf, 11.55, *self._synth_whoosh(0.45, 320, 1450, amp=0.42, pan=0.4))
        self._add_clip(buf, 12.60, self._synth_plop(amp=0.42))
        self._add_clip(buf, 13.25, self._synth_kettle_steam(1.85, amp=0.28))

        # Soft limiter & 16-bit PCM WAV export
        buf = np.tanh(np.nan_to_num(buf, nan=0.0, posinf=0.0, neginf=0.0) * MASTER_AUDIO_DRIVE) * MASTER_AUDIO_DRIVE
        pcm = np.clip(buf * 32767.0, -32767, 32767).astype(np.int16)
        with wave.open(out_wav_path, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(self.sr)
            wf.writeframes(pcm.tobytes())
        return out_wav_path


# ==============================================================================
# 10. SCENE CHOREOGRAPHY & PROCEDURAL POSE TIMELINE
# ==============================================================================

class SceneChoreographer:
    """Computes character rigs, camera framing, props, and FX triggers for any `sim_t` / `fx_t`."""

    def __init__(self, dust_sys: DustSystem) -> None:
        self.dust_sys = dust_sys
        self.prev_events: Dict[str, Any] = {}

    @staticmethod
    def make_run_pose(hip_x: float, ground_y: float, phase: float, facing: int = 1, speed_norm: float = 1.0, scale: float = 1.0) -> Dict[str, Any]:
        s = scale
        stride, lift = 54.0 * speed_norm * s, 29.0 * speed_norm * s
        hip_y = ground_y - 71.0 * s + abs(math.sin(phase)) * (-9.5 * speed_norm * s)

        def foot_pos(p: float) -> Tuple[Point2D, float]:
            p = p % (2 * math.pi)
            if p < math.pi:
                u = p / math.pi
                return (hip_x + facing * lerp(stride * 0.85, -stride * 0.85, u), ground_y - 3.0 * s), lerp(-0.1, 0.35, u)
            u = (p - math.pi) / math.pi
            return (hip_x + facing * lerp(-stride * 0.85, stride * 0.85, smoothstep(u)), ground_y - 3.0 * s - math.sin(u * math.pi) * lift), lerp(0.35, -0.25, u)

        f_foot, f_ang = foot_pos(phase)
        b_foot, b_ang = foot_pos(phase + math.pi)
        arm_sw = math.sin(phase) * 34.0 * speed_norm * s
        return {
            "ground_y": ground_y,
            "spine_lean": 0.36 * speed_norm,
            "head_tilt": -0.14 * speed_norm,
            "f_foot": f_foot, "f_foot_angle": f_ang,
            "b_foot": b_foot, "b_foot_angle": b_ang,
            "f_hand": (hip_x - facing * arm_sw + facing * 14 * s, hip_y - 24 * s - abs(math.cos(phase)) * 6 * s),
            "b_hand": (hip_x + facing * arm_sw + facing * 10 * s, hip_y - 26 * s - abs(math.sin(phase)) * 6 * s),
        }

    @staticmethod
    def make_stand_pose(
        hip_x: float, ground_y: float, facing: int = 1, scale: float = 1.0, lean: float = 0.0,
        crouch: float = 0.0, f_hand_off: Point2D = (22, -22), b_hand_off: Point2D = (-16, -18), stance_w: float = 16.0,
    ) -> Dict[str, Any]:
        s = scale
        hip_y = ground_y - (74.0 - crouch) * s
        return {
            "ground_y": ground_y,
            "spine_lean": lean,
            "head_tilt": -lean * 0.35,
            "f_foot": (hip_x + facing * stance_w * s, ground_y - 4 * s),
            "b_foot": (hip_x - facing * stance_w * s, ground_y - 4 * s),
            "f_foot_angle": 0.0, "b_foot_angle": 0.0,
            "f_hand": (hip_x + facing * f_hand_off[0] * s, hip_y + f_hand_off[1] * s),
            "b_hand": (hip_x + facing * b_hand_off[0] * s, hip_y + b_hand_off[1] * s),
        }

    def evaluate(self, st: float, fx_t: float) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        state: Dict[str, Any] = {
            "cam_x": WORLD_CENTER_X, "cam_y": 395.0, "cam_zoom": 1.0, "cam_rot": 0.0,
            "shake_amp": 0.0, "chroma_shift": 0, "cinema_bars": 0.0,
            "iris_open": 1.0, "iris_center_w": None, "slash_prog": 0.0,
            "speed_lines": 0.0, "speed_radial": False, "speed_center_w": None,
            "impact_flash": None, "shockwaves": [], "smears": [], "callouts": [],
            "bench_bounce": 0.0, "scatter_t": 0.0, "camera_flash": 0.0,
            "flying_props": [], "dizzy_cop": False, "angry_steam_cop": False,
            "benny_behind_bench": False, "coffee_steam": None, "whistle_ring": None,
            "star_glints": [], "clash_lightning": None, "like_bubble": None,
            "afterimages": [], "gust_x": None,
        }

        # Global transitions & cinema letterbox
        if st < 0.45:
            state["iris_open"] = ease_out_cubic(st / 0.45)
        elif st > 15.05:
            state["iris_open"] = 1.0 - ease_in_cubic((st - 15.05) / 0.65)
            state["iris_center_w"] = (785.0, 425.0)

        if 2.45 <= st <= 12.15:
            if st < 2.80:
                state["cinema_bars"] = ease_out_cubic((st - 2.45) / 0.35)
            elif st > 11.75:
                state["cinema_bars"] = 1.0 - ease_out_cubic((st - 11.75) / 0.40)
            else:
                state["cinema_bars"] = 1.0

        if st > 3.95:
            state["scatter_t"] = (st - 3.95) * 1.15
        if 3.55 <= st <= 3.92:
            state["slash_prog"] = (st - 3.55) / 0.37

        # --- BENNY (BYSTANDER) ---
        benny: Dict[str, Any] = {
            "hip": (630.0, BENNY_GROUND_Y - 72.0), "facing": -1,
            "emotion": "sip" if (st < 0.92 and int(st * 1.8) % 2 == 0) else "neutral",
            "blink": (int(st * 2.1) % 6 == 0 and (st * 2.1 % 1.0) < 0.14),
            "hat_pop": 0.0, "hat_tilt": 0.0, "sweat": 0.0,
            "prop": {"type": "coffee", "float_y": 0.0},
            "pose": None, "squash": (1.0, 1.0), "look": (0.0, 0.0),
            "f_gest": "fist", "b_gest": "fist",
        }
        if st < 1.08:
            bx = 630.0 + math.sin(st * 1.6) * 7.0
            bob = math.sin(st * 3.2) * 1.8
            benny["hip"] = (bx, BENNY_GROUND_Y - 72.0 + bob)
            benny["look"] = (-0.5, 0.0) if st > 0.95 else (0.0, 0.0)
            benny["pose"] = self.make_stand_pose(bx, BENNY_GROUND_Y, facing=-1, scale=0.98, crouch=-bob * 0.3, f_hand_off=(22, -26), b_hand_off=(-12, -10))
            state["coffee_steam"] = ((bx - 22, BENNY_GROUND_Y - 94), 1.6 if st > 0.90 else 0.0)
        elif st < 2.18:
            u = clamp((st - 1.08) / 0.30, 0.0, 1.0)
            pop_u = clamp((st - 1.10) / 0.65, 0.0, 1.0)
            cup_u = clamp((st - 1.10) / 0.45, 0.0, 1.0)
            benny["facing"] = 1 if st < 2.0 else -1
            bx = 630.0 - ease_out_cubic(u) * 16.0
            benny["hip"] = (bx, BENNY_GROUND_Y - 72.0)
            benny["emotion"] = "shocked"
            benny["hat_pop"] = math.sin(pop_u * math.pi) * 28.0
            benny["hat_tilt"] = -math.sin(pop_u * math.pi) * 0.28
            benny["sweat"] = (st - 1.08) * 3.2
            benny["b_gest"] = "open"
            benny["prop"] = {"type": "coffee", "float_y": -math.sin(cup_u * math.pi) * 18.0}
            benny["pose"] = self.make_stand_pose(
                bx, BENNY_GROUND_Y, facing=benny["facing"], scale=0.98,
                lean=-0.22 * math.sin(clamp(u * 1.5, 0, 1) * math.pi / 2),
                crouch=4.0, f_hand_off=(26, -34), b_hand_off=(-24, -32),
            )
            if 1.18 <= st <= 2.08:
                state["callouts"].append(((bx - 12, BENNY_GROUND_Y - 178), "WHOA?!", CALLOUT_CREAM_BGR, 0.78, False))
        elif st < 2.95:
            u = smoothstep((st - 2.18) / 0.77)
            bx = lerp(614.0, 1044.0, u)
            benny["facing"], benny["emotion"], benny["sweat"], benny["prop"], benny["b_gest"] = 1, "shocked", st * 2.5, None, "open"
            benny["pose"] = self.make_run_pose(bx, BENNY_GROUND_Y, st * 15.0, facing=1, speed_norm=0.88, scale=0.98)
            benny["hip"] = (bx, BENNY_GROUND_Y - 70.0 + abs(math.sin(st * 15.0)) * -7.0)
        else:
            state["benny_behind_bench"] = True
            bx = 1044.0
            crouch = 12.0 if st < 10.7 else 2.0
            benny["hip"] = (bx, BENNY_GROUND_Y - 72.0 + crouch)
            benny["emotion"] = "shocked" if st < 10.3 else ("grin_teeth" if st < 12.8 else "smug")
            benny["prop"] = {"type": "phone"}
            benny["pose"] = self.make_stand_pose(bx, BENNY_GROUND_Y, facing=-1, scale=0.98, lean=0.12, crouch=crouch, f_hand_off=(32, -34), b_hand_off=(10, -8))
            if 7.72 <= st <= 7.82:
                state["camera_flash"] = 0.48 * (1.0 - (st - 7.72) / 0.10)
            if st >= 13.70:
                state["like_bubble"] = (bx - 22, BENNY_GROUND_Y - 148)

        # --- DASH (RED HOODIE RUNNER) ---
        dash: Dict[str, Any] = {
            "hip": (-360.0, GROUND_Y - 71.0), "facing": 1, "emotion": "smug", "blink": False,
            "hat_pop": 0.0, "hat_tilt": 0.0, "sweat": 0.0, "has_shades": False, "shades_glint": 0.0,
            "prop": {"type": "donut", "angle": st * 95.0},
            "pose": None, "squash": (1.0, 1.0), "string_lag": (-12.0, 3.0),
            "look": (0.6, 0.0), "f_gest": "fist", "b_gest": "open",
        }
        if st < 1.52:
            dx = lerp(-360.0, 918.0, clamp(st / 1.52, 0.0, 1.0))
            dash["hip"] = (dx, GROUND_Y - 71.0 + abs(math.sin(st * 21.0)) * -9.0)
            dash["pose"] = self.make_run_pose(dx, GROUND_Y, st * 21.0, facing=1, speed_norm=1.22, scale=1.0)
            dash["string_lag"] = (-16.0, 3.0)
            state["gust_x"] = dx
            state["speed_lines"] = 0.72 if 0.35 < st < 1.45 else 0.25
            if 0.35 < st < 1.48:
                for k_a, lag_x in enumerate((42.0, 82.0)):
                    p_g = self.make_run_pose(dx - lag_x, GROUND_Y, (st - k_a * 0.03) * 21.0, facing=1, speed_norm=1.22, scale=1.0)
                    tint = rgb(255, 110, 120) if k_a == 0 else rgb(140, 220, 255)
                    state["afterimages"].append(("dash", (dx - lag_x, GROUND_Y - 71.0), p_g, 1, tint, 0.15 - k_a * 0.06))
            step_idx = int(st * 7.0)
            if step_idx > self.prev_events.get("dash_step", -1) and dx > 0:
                self.prev_events["dash_step"] = step_idx
                self.dust_sys.spawn_burst(dx - 18, GROUND_Y, count=4, vx_bias=-60.0, scale=0.85)
        elif st < 3.60:
            u = ease_out_cubic(clamp((st - 1.52) / 0.45, 0.0, 1.0))
            dx = lerp(918.0, 924.0, u)
            dash["facing"] = -1 if st > 1.75 else 1
            dash["hip"] = (dx, GROUND_Y - 72.0)
            dash["emotion"] = "smug" if st < 2.85 else "shocked"
            dash["string_lag"], dash["b_gest"] = (0.0, 0.0), "fist"
            dash["pose"] = self.make_stand_pose(dx, GROUND_Y, facing=dash["facing"], lean=-0.12 * (1 - u), f_hand_off=(26, -24), b_hand_off=(-20, -18), stance_w=20.0)
            if not self.prev_events.get("skid_dust"):
                self.prev_events["skid_dust"] = True
                self.dust_sys.spawn_burst(dx + 10, GROUND_Y, count=7, vx_bias=80.0, scale=1.15)
        elif st < 4.55:
            dx = 924.0
            dash["facing"], dash["emotion"], dash["string_lag"], dash["b_gest"] = -1, "cocky", (2.0, 2.0), "point"
            dash["hip"] = (dx, GROUND_Y - 70.0)
            dash["pose"] = self.make_stand_pose(dx, GROUND_Y, facing=-1, crouch=6.0, lean=0.14, f_hand_off=(26, -26), b_hand_off=(-22, -22), stance_w=22.0)
        elif st < 5.35:
            u = clamp((st - 4.55) / 0.80, 0.0, 1.0)
            crouch_amt = math.sin(u * math.pi) * 32.0
            dx = 924.0 + math.sin(u * math.pi) * 14.0
            dash["facing"], dash["prop"], dash["emotion"], dash["b_gest"] = -1, None, "grin_teeth", "open"
            dash["hip"] = (dx, GROUND_Y - 72.0 + crouch_amt)
            dash["squash"] = (1.0 + 0.14 * math.sin(u * math.pi), 1.0 - 0.14 * math.sin(u * math.pi))
            dash["pose"] = self.make_stand_pose(dx, GROUND_Y, facing=-1, crouch=crouch_amt, lean=0.40 * math.sin(u * math.pi),
                                                f_hand_off=(22, -16), b_hand_off=(-26, -10), stance_w=26.0)
        elif st < 5.85:
            u = ease_out_cubic((st - 5.35) / 0.50)
            dx = lerp(924.0, 868.0, u)
            jab = math.sin(clamp((st - 5.42) / 0.34, 0, 1) * math.pi)
            dash["facing"], dash["prop"], dash["emotion"], dash["b_gest"] = -1, None, "angry", "fist"
            dash["hip"] = (dx, GROUND_Y - 70.0)
            dash["pose"] = {
                "ground_y": GROUND_Y, "spine_lean": 0.25, "head_tilt": -0.1,
                "f_foot": (dx - 28, GROUND_Y - 4), "b_foot": (dx + 22, GROUND_Y - 4),
                "f_hand": (dx - 28 - jab * 36, GROUND_Y - 102), "b_hand": (dx + 12, GROUND_Y - 92),
            }
            if 5.52 <= st <= 5.68:
                state["callouts"].append(((dx - 55, GROUND_Y - 145), "TAK!", WHITE_BGR, 0.72, True))
        elif st < 6.65:
            kick = math.sin(clamp((st - 5.88) / 0.56, 0.0, 1.0) * math.pi)
            dx = lerp(868.0, 855.0, kick)
            dash["facing"], dash["prop"], dash["emotion"] = -1, None, "grin_teeth"
            dash["hip"] = (dx, GROUND_Y - 74.0 - kick * 12.0)
            dash["pose"] = {
                "ground_y": GROUND_Y, "spine_lean": -0.40 * kick, "head_tilt": 0.22 * kick,
                "b_foot": (dx + 12, GROUND_Y - 4), "f_foot": (dx - 22.0 - kick * 70.0, GROUND_Y - 10.0 - kick * 108.0),
                "f_foot_angle": -0.45 * kick, "b_hand": (dx + 34, GROUND_Y - 102), "f_hand": (dx - 26, GROUND_Y - 98),
            }
            if 6.02 <= st <= 6.28:
                state["smears"].append(((dx - 22, GROUND_Y - 90), 80.0, 145, 235, rgb(180, 235, 255), 14.0, 0.72))
        elif st < 7.55:
            dx = 898.0
            dash["facing"], dash["prop"], dash["emotion"], dash["sweat"], dash["b_gest"] = -1, None, "shocked", st * 2.5, "open"
            dash["hip"] = (dx, GROUND_Y - 68.0)
            dash["pose"] = self.make_stand_pose(dx, GROUND_Y, facing=-1, crouch=8.0, lean=-0.12, f_hand_off=(24, -36), b_hand_off=(16, -26), stance_w=20.0)
        elif st < 8.40:
            u = clamp((st - 7.55) / 0.85, 0.0, 1.0)
            dx = lerp(898.0, 978.0, u)
            arc_y = -math.sin(u * math.pi) * 118.0
            base_y = lerp(GROUND_Y - 70.0, 442.0, ease_out_cubic(u))
            dash["facing"], dash["prop"], dash["emotion"] = -1, None, ("hit" if u < 0.7 else "grin_teeth")
            dash["hip"] = (dx, base_y + arc_y)
            dash["pose"] = {
                "ground_y": GROUND_Y if u < 0.75 else BENCH_SEAT_SURFACE_Y,
                "spine_lean": -0.35 * (1.0 - u), "head_tilt": -0.25 * (1.0 - u),
                "b_foot": (dx + 16, base_y + arc_y + 52), "f_foot": (dx - 18, base_y + arc_y + 46),
                "b_hand": (dx + 28, base_y + arc_y - 26), "f_hand": (dx - 24, base_y + arc_y - 32),
            }
        elif st < 8.75:
            u = clamp((st - 8.40) / 0.35, 0.0, 1.0)
            bounce = math.sin(u * math.pi) * 8.0
            state["bench_bounce"] = bounce
            dx = 978.0
            dash["facing"], dash["prop"], dash["emotion"], dash["squash"] = -1, None, "angry", (1.16, 0.84)
            dash["hip"] = (dx, 456.0 + bounce)
            dash["pose"] = self.make_stand_pose(dx, BENCH_SEAT_SURFACE_Y + bounce, facing=-1, crouch=24.0, lean=0.45, f_hand_off=(26, -10), b_hand_off=(-28, -8), stance_w=18.0)
        elif st < 9.45:
            u = clamp((st - 8.75) / 0.70, 0.0, 1.0)
            dx, dy = lerp(978.0, 888.0, ease_out_cubic(u)), lerp(452.0, 412.0, math.sin(u * math.pi * 0.85))
            dash["facing"], dash["prop"], dash["emotion"], dash["hip"] = -1, None, "grin_teeth", (dx, dy)
            dash["pose"] = {
                "ground_y": GROUND_Y, "spine_lean": -0.58, "head_tilt": 0.25,
                "f_foot": (dx - 66, dy + 22), "f_foot_angle": -0.35, "b_foot": (dx - 24, dy + 42), "b_foot_angle": 0.2,
                "f_hand": (dx + 26, dy - 18), "b_hand": (dx + 34, dy - 6),
            }
            if 8.85 <= st <= 9.18:
                p_g = dict(dash["pose"])
                p_g["f_foot"] = (dx - 40, dy + 26)
                state["afterimages"].append(("dash", (dx + 28, dy + 6), p_g, -1, rgb(255, 110, 120), 0.24))
        elif st < 10.45:
            u = clamp((st - 9.45) / 1.00, 0.0, 1.0)
            dx = lerp(888.0, 928.0, u)
            dy = lerp(412.0, GROUND_Y - 72.0, u) - math.sin(u * math.pi) * 112.0
            dash["facing"], dash["has_shades"], dash["emotion"], dash["hip"] = -1, (st >= 10.05), "cocky", (dx, dy)
            dash["prop"] = {"type": "donut", "angle": st * 60.0} if st >= 10.05 else None
            spin_ang = u * 2.0 * math.pi
            dash["pose"] = {
                "ground_y": GROUND_Y, "spine_lean": math.sin(spin_ang) * 0.65, "head_tilt": 0.15,
                "f_foot": (dx - math.cos(spin_ang) * 24, dy + 42 + math.sin(spin_ang) * 14),
                "b_foot": (dx + math.cos(spin_ang) * 24, dy + 48 - math.sin(spin_ang) * 14),
                "f_hand": (dx - 24, dy - 26), "b_hand": (dx + 24, dy - 18),
            }
        elif st < 11.45:
            u = clamp((st - 10.45) / 0.22, 0.0, 1.0)
            dx = 928.0
            sq = math.sin(u * math.pi) * 0.14
            dash.update({
                "facing": -1, "has_shades": True, "shades_glint": clamp((st - 10.55) / 0.45, 0.0, 1.0),
                "prop": {"type": "donut", "angle": 15.0}, "emotion": "cocky", "b_gest": "point",
                "squash": (1.0 + sq, 1.0 - sq), "hip": (dx, GROUND_Y - 72.0 + sq * 40.0),
                "pose": self.make_stand_pose(dx, GROUND_Y, facing=-1, crouch=sq * 20, lean=-0.06,
                                             f_hand_off=(-26, -34), b_hand_off=(36, -30), stance_w=18.0),
            })
            if 10.58 <= st <= 11.00:
                state["star_glints"].append(((dx - 8, GROUND_Y - 144), 0.72, math.sin((st - 10.58) / 0.42 * math.pi)))
            if 10.45 <= st <= 11.45:
                state["callouts"].append(((dx - 26, GROUND_Y - 216), "CYA!!", CALLOUT_PINK_BGR, 0.94, True))
            if not self.prev_events.get("land_cool"):
                self.prev_events["land_cool"] = True
                self.dust_sys.spawn_burst(dx, GROUND_Y, count=6, vx_bias=0.0, scale=1.0)
        else:
            u = clamp((st - 11.45) / 0.65, 0.0, 1.0)
            dx = lerp(928.0, 1900.0, ease_in_cubic(u))
            dash.update({
                "facing": 1, "has_shades": True, "prop": {"type": "donut", "angle": st * 120.0},
                "emotion": "cocky", "hip": (dx, GROUND_Y - 71.0),
                "pose": self.make_run_pose(dx, GROUND_Y, st * 22.0, facing=1, speed_norm=1.25, scale=1.0),
            })
            if u < 0.75:
                p_g = self.make_run_pose(dx - 44.0, GROUND_Y, st * 22.0 - 0.5, facing=1, speed_norm=1.25, scale=1.0)
                state["afterimages"].append(("dash", (dx - 44.0, GROUND_Y - 71.0), p_g, 1, rgb(255, 110, 120), 0.15))
            if not self.prev_events.get("dash_exit_dust"):
                self.prev_events["dash_exit_dust"] = True
                self.dust_sys.spawn_burst(928.0, GROUND_Y, count=8, vx_bias=-90.0, scale=1.35)

        # --- OFFICER BRICK (THE COP) ---
        cop: Dict[str, Any] = {
            "hip": (-520.0, GROUND_Y - 78.0), "facing": 1, "emotion": "angry", "blink": False,
            "hat_pop": 0.0, "hat_tilt": 0.0, "sweat": 0.0, "flushed": 0.0,
            "has_shades": (st < 6.18), "shades_glint": 0.0, "hide_hat": (6.18 <= st < 12.60),
            "prop": {"type": "baton", "angle": -0.6},
            "pose": None, "squash": (1.0, 1.0), "look": (0.6, 0.0),
            "f_gest": "fist", "b_gest": "fist",
        }
        if st < 1.65:
            cop["hip"] = (-520.0, GROUND_Y - 76.0)
            cop["pose"] = self.make_stand_pose(-520.0, GROUND_Y, facing=1, scale=1.09)
        elif st < 2.55:
            u = clamp((st - 1.65) / 0.90, 0.0, 1.0)
            cx = lerp(-120.0, 505.0, u)
            jump_u = clamp((cx - 165.0) / 215.0, 0.0, 1.0)
            if 0.0 < jump_u < 1.0:
                arc = math.sin(jump_u * math.pi) * 92.0
                cop["hip"], cop["b_gest"] = (cx, GROUND_Y - 76.0 - arc), "open"
                cop["pose"] = {
                    "ground_y": GROUND_Y, "spine_lean": 0.34, "head_tilt": -0.1,
                    "f_foot": (cx + 38, GROUND_Y - 38 - arc * 0.85),
                    "b_foot": (cx - 44, GROUND_Y - 26 - arc * 0.75),
                    "f_hand": (cx + 36, GROUND_Y - 96 - arc),
                    "b_hand": (cx - 32, GROUND_Y - 82 - arc),
                }
            else:
                cop["hip"] = (cx, GROUND_Y - 76.0)
                cop["pose"] = self.make_run_pose(cx, GROUND_Y, st * 15.5, facing=1, speed_norm=1.05, scale=1.09)
            cop["prop"] = {"type": "baton", "angle": -0.45}
        elif st < 3.65:
            cx = 515.0
            sq = math.sin(clamp((st - 2.55) / 0.28, 0.0, 1.0) * math.pi) * 0.12
            cop.update({
                "hip": (cx, GROUND_Y - 77.0 + sq * 35.0),
                "squash": (1.0 + sq, 1.0 - sq),
                "shades_glint": clamp((st - 2.75) / 0.50, 0.0, 1.0),
                "prop": {"type": "baton", "angle": -0.15},
                "pose": self.make_stand_pose(cx, GROUND_Y, facing=1, scale=1.09, lean=0.12, crouch=sq * 25,
                                             f_hand_off=(44, -36), b_hand_off=(-20, -18), stance_w=22.0),
            })
            if not self.prev_events.get("cop_land"):
                self.prev_events["cop_land"] = True
                self.dust_sys.spawn_burst(cx, GROUND_Y, count=7, vx_bias=20.0, scale=1.2)
                self.dust_sys.spawn_debris(cx + 12, GROUND_Y, count=5)
            if 2.82 <= st <= 3.40:
                state["whistle_ring"] = ((cx + 28, GROUND_Y - 134), (st - 2.82) / 0.58)
            if 2.88 <= st <= 3.25:
                state["star_glints"].append(((cx + 18, GROUND_Y - 150), 0.78, math.sin((st - 2.88) / 0.37 * math.pi)))
            if 2.75 <= st <= 3.55:
                state["callouts"].append(((cx + 135, GROUND_Y - 196), "HOLD IT!!", CALLOUT_RED_BGR, 1.02, True))
        elif st < 4.55:
            u = ease_out_cubic(clamp((st - 3.65) / 0.85, 0.0, 1.0))
            cx = lerp(580.0, 770.0, u)
            cop["hip"], cop["prop"] = (cx, GROUND_Y - 76.0), {"type": "baton", "angle": -0.75}
            if u < 0.92:
                cop["pose"] = self.make_run_pose(cx, GROUND_Y, st * 14.0, facing=1, speed_norm=0.95, scale=1.09)
            else:
                cop["pose"] = self.make_stand_pose(cx, GROUND_Y, facing=1, scale=1.09, lean=0.16,
                                                   f_hand_off=(30, -34), b_hand_off=(-20, -22), stance_w=22.0)
        elif st < 5.35:
            u = clamp((st - 4.55) / 0.80, 0.0, 1.0)
            cx = lerp(770.0, 795.0, ease_out_cubic(clamp(u * 1.4, 0, 1)))
            swing_ang = lerp(-2.35, 0.55, ease_out_expo(clamp((u - 0.15) / 0.65, 0, 1)))
            cop["hip"], cop["prop"] = (cx, GROUND_Y - 75.0), {"type": "baton", "angle": swing_ang}
            cop["pose"] = {
                "ground_y": GROUND_Y, "spine_lean": lerp(-0.1, 0.30, u), "head_tilt": 0.05,
                "f_foot": (cx + 28, GROUND_Y - 4), "b_foot": (cx - 26, GROUND_Y - 4),
                "f_hand": (cx + math.cos(swing_ang) * 44.0, GROUND_Y - 115.0 + math.sin(swing_ang) * 44.0),
                "b_hand": (cx - 18, GROUND_Y - 96),
            }
            if 0.25 <= u <= 0.65:
                state["smears"].append(((cx + 42, GROUND_Y - 108), 68.0, -75, 30, WHITE_BGR, 12.0, 0.58))
            if 5.02 <= st <= 5.32:
                state["bench_bounce"] = math.sin((st - 5.02) / 0.30 * math.pi) * 5.0
                state["callouts"].append(((cx + 75, GROUND_Y - 45), "CRACK!", rgb(255, 200, 72), 0.78, True))
                if not self.prev_events.get("crack_debris"):
                    self.prev_events["crack_debris"] = True
                    self.dust_sys.spawn_burst(cx + 60, GROUND_Y, count=5, vx_bias=40.0, scale=0.95)
                    self.dust_sys.spawn_debris(cx + 60, GROUND_Y, count=6)
        elif st < 6.18:
            cx = lerp(795.0, 790.0, clamp((st - 5.35) / 0.5, 0, 1))
            cop["hip"], cop["prop"] = (cx, GROUND_Y - 76.0), {"type": "baton", "angle": -1.2}
            cop["pose"] = self.make_stand_pose(cx, GROUND_Y, facing=1, scale=1.09, lean=-0.05,
                                               f_hand_off=(26, -38), b_hand_off=(14, -22), stance_w=20.0)
        elif st < 6.85:
            u = clamp((st - 6.18) / 0.67, 0.0, 1.0)
            cx = lerp(790.0, 730.0, ease_out_cubic(u))
            cop.update({
                "hip": (cx, GROUND_Y - 76.0), "emotion": "hit" if u < 0.65 else "angry",
                "sweat": st * 2.0, "prop": {"type": "baton", "angle": -2.2},
                "pose": self.make_stand_pose(cx, GROUND_Y, facing=1, scale=1.09, lean=-0.34 * (1 - u * 0.5),
                                             f_hand_off=(14, -36), b_hand_off=(-26, -24), stance_w=24.0),
            })
            if not self.prev_events.get("cop_stumble_dust"):
                self.prev_events["cop_stumble_dust"] = True
                self.dust_sys.spawn_burst(cx, GROUND_Y, count=6, vx_bias=-70.0, scale=1.05)
        elif st < 8.15:
            u = clamp((st - 6.85) / 0.85, 0.0, 1.0)
            cx = lerp(730.0, 812.0, ease_out_cubic(u))
            up_u = clamp((st - 7.38) / 0.45, 0.0, 1.0)
            cop["hip"], cop["emotion"] = (cx, GROUND_Y - 75.0), "angry"
            cop["prop"] = {"type": "baton", "angle": lerp(0.85, -1.35, ease_out_expo(up_u))}
            if up_u < 0.05:
                cop["pose"] = self.make_run_pose(cx, GROUND_Y, st * 15.0, facing=1, speed_norm=1.0, scale=1.09)
            else:
                cop["pose"] = {
                    "ground_y": GROUND_Y, "spine_lean": 0.25, "head_tilt": -0.1,
                    "f_foot": (cx + 28, GROUND_Y - 4), "b_foot": (cx - 24, GROUND_Y - 4),
                    "f_hand": (cx + 38.0, lerp(GROUND_Y - 68.0, GROUND_Y - 148.0, ease_out_expo(up_u))),
                    "b_hand": (cx - 18, GROUND_Y - 94),
                }
                if 0.15 <= up_u <= 0.75:
                    state["smears"].append(((cx + 28, GROUND_Y - 102), 68.0, -55, 55, rgb(255, 224, 140), 12.0, 0.65))
        elif st < 9.55:
            cx = lerp(812.0, 768.0, clamp((st - 8.75) / 0.38, 0.0, 1.0))
            jump = math.sin(clamp((st - 8.90) / 0.55, 0.0, 1.0) * math.pi) * 28.0
            cop.update({
                "hip": (cx, GROUND_Y - 77.0 - jump), "emotion": "angry",
                "prop": {"type": "baton", "angle": -0.68},
                "pose": self.make_stand_pose(cx, GROUND_Y - jump, facing=1, scale=1.09, lean=-0.10,
                                             f_hand_off=(38, -46), b_hand_off=(-20, -24), stance_w=24.0),
            })
        elif st < 12.60:
            cx = 775.0
            cop.update({
                "hip": (cx, GROUND_Y - 77.0),
                "emotion": "shocked" if st < 10.90 else "dizzy",
                "prop": {"type": "baton", "angle": 0.3},
                "pose": self.make_stand_pose(cx, GROUND_Y, facing=1, scale=1.09, lean=-0.08,
                                             f_hand_off=(22, -14), b_hand_off=(-18, -14), stance_w=16.0),
            })
            if st >= 10.90:
                state["dizzy_cop"] = True
        else:
            cx = 775.0
            cap_land_u = clamp((st - 12.60) / 0.25, 0.0, 1.0)
            cop["hat_pop"] = (1.0 - ease_out_cubic(cap_land_u)) * 18.0
            cop["hat_tilt"] = -0.26
            cop["prop"] = {"type": "baton", "angle": 0.4}
            if st < 13.18:
                cop["hip"], cop["emotion"], state["dizzy_cop"] = (cx, GROUND_Y - 77.0), "dizzy", True
                cop["pose"] = self.make_stand_pose(cx, GROUND_Y, facing=1, scale=1.09, lean=-0.05,
                                                   f_hand_off=(20, -12), b_hand_off=(-20, -12), stance_w=16.0)
            else:
                shake_body = math.sin(fx_t * 48.0) * 2.5
                cop.update({
                    "hip": (cx + shake_body, GROUND_Y - 77.0),
                    "emotion": "angry",
                    "flushed": clamp((st - 13.18) / 0.45, 0.0, 1.0),
                    "b_gest": "fist",
                    "pose": self.make_stand_pose(cx + shake_body, GROUND_Y, facing=1, scale=1.09, lean=0.18,
                                                 f_hand_off=(34, -42), b_hand_off=(-22, -26), stance_w=22.0),
                })
                state["angry_steam_cop"] = True
                state["callouts"].append(((cx + 86, GROUND_Y - 204), "GRRR!!", CALLOUT_ANGER_BGR, 0.92, True))

        # --- PARABOLIC FLYING PROPS (DONUT, SHADES, CAP) ---
        if 4.55 <= st < 10.05:
            u = (st - 4.55) / (10.05 - 4.55)
            state["flying_props"].append(("donut", (lerp(898.0, 968.0, u), lerp(455.0, 405.0, u) - math.sin(u * math.pi) * 245.0), st * 260.0))
        if 6.18 <= st < 10.05:
            u = (st - 6.18) / (10.05 - 6.18)
            state["flying_props"].append(("shades", (lerp(805.0, 965.0, u), lerp(420.0, 395.0, u) - math.sin(u * math.pi) * 195.0), u * 720.0))
        if 6.18 <= st < 12.60:
            u = (st - 6.18) / (12.60 - 6.18)
            state["flying_props"].append(("cap", (lerp(800.0, 775.0, u), lerp(395.0, 405.0, u) - math.sin(u * math.pi) * 320.0), u * 1080.0))

        # --- IMPACT FLASHES, LIGHTNING, CHROMA & SHOCKWAVES ---
        if 6.15 <= st <= 6.55:
            dt_imp = st - 6.15
            if dt_imp < 0.036:
                state["impact_flash"], state["shake_amp"], state["chroma_shift"] = ("invert", 0.85), 14.0, 5
            elif dt_imp < 0.22:
                state["impact_flash"] = ("invert", 0.40) if dt_imp < 0.09 else None
                state["shake_amp"] = 9.0 * (1.0 - dt_imp / 0.22)
                state["chroma_shift"] = 3
            state["shockwaves"].append(((812.0, 448.0), 18.0 + dt_imp * 220.0, 7.0, clamp(1.0 - dt_imp * 2.5, 0.0, 0.9)))
            state["callouts"].append(((818.0, 345.0), "BAM!", CALLOUT_YELLOW_BGR, 1.08, True))

        if 7.65 <= st <= 8.05:
            dt_imp = st - 7.65
            if dt_imp < 0.08:
                state["impact_flash"], state["shake_amp"], state["chroma_shift"] = ("white", 0.42), 13.0, 4
            elif dt_imp < 0.22:
                state["shake_amp"] = 7.0 * (1.0 - dt_imp / 0.22)
            state["shockwaves"].append(((865.0, 440.0), 16.0 + dt_imp * 200.0, 6.5, clamp(1.0 - dt_imp * 2.5, 0.0, 0.85)))
            state["callouts"].append(((875.0, 338.0), "WHACK!", CALLOUT_ORANGE_BGR, 1.0, True))

        if 9.15 <= st <= 9.65:
            dt_imp = st - 9.15
            if dt_imp < 0.036:
                state["impact_flash"], state["shake_amp"], state["chroma_shift"] = ("invert", 0.85), 16.0, 6
            elif dt_imp < 0.28:
                state["impact_flash"] = ("invert", 0.40) if dt_imp < 0.11 else None
                state["shake_amp"] = 10.0 * (1.0 - dt_imp / 0.28)
                state["chroma_shift"] = 4
            state["clash_lightning"] = ((825.0, 425.0), clamp(1.2 - dt_imp * 1.5, 0.4, 1.2))
            state["shockwaves"].append(((825.0, 425.0), 22.0 + dt_imp * 260.0, 8.0, clamp(1.0 - dt_imp * 2.2, 0.0, 0.95)))
            state["shockwaves"].append(((825.0, 425.0), 10.0 + dt_imp * 160.0, 5.0, clamp(0.85 - dt_imp * 2.0, 0.0, 0.8)))
            state["speed_lines"] = max(state["speed_lines"], 0.92)
            state["speed_radial"], state["speed_center_w"] = True, (825.0, 425.0)
            state["callouts"].append(((835.0, 315.0), "CLASH!!", CALLOUT_CYAN_BGR, 1.15, True))

        # --- VIRTUAL CAMERA CHOREOGRAPHY ---
        if st < 1.25:
            u = clamp(st / 1.25, 0.0, 1.0)
            state.update({"cam_x": lerp(380.0, 600.0, smoothstep(u)), "cam_y": 395.0,
                          "cam_zoom": lerp(1.02, 1.12, u), "cam_rot": lerp(0.0, -1.2, smoothstep(u))})
        elif st < 2.05:
            u = ease_out_cubic(clamp((st - 1.25) / 0.28, 0.0, 1.0))
            state.update({"cam_x": lerp(600.0, 620.0, u), "cam_y": lerp(395.0, 418.0, u),
                          "cam_zoom": lerp(1.12, 1.42, u), "cam_rot": lerp(-1.2, 1.8, u)})
        elif st < 2.65:
            u = clamp((st - 2.05) / 0.60, 0.0, 1.0)
            state.update({"cam_x": lerp(620.0, 430.0, smoothstep(u)), "cam_y": lerp(418.0, 396.0, u),
                          "cam_zoom": lerp(1.42, 1.06, smoothstep(u)), "cam_rot": lerp(1.8, -1.0, u)})
        elif st < 3.70:
            u = ease_out_expo(clamp((st - 2.65) / 0.42, 0.0, 1.0))
            state.update({
                "cam_x": lerp(480.0, 558.0, u), "cam_y": lerp(400.0, 418.0, u),
                "cam_zoom": lerp(1.06, 1.54, u), "cam_rot": lerp(-1.0, 4.5, u),
                "speed_lines": max(state["speed_lines"], 0.65 * u),
                "speed_radial": True, "speed_center_w": (515.0, 435.0),
            })
        elif st < 5.90:
            u = ease_out_cubic(clamp((st - 3.70) / 0.55, 0.0, 1.0))
            state.update({"cam_x": lerp(780.0, 860.0, u), "cam_y": lerp(405.0, 398.0, u),
                          "cam_zoom": lerp(1.10, 1.22, u), "cam_rot": -1.2})
        elif st < 8.85:
            imp_z = 0.0
            if 6.12 <= st <= 6.65:
                imp_z = math.sin(clamp((st - 6.12) / 0.53, 0, 1) * math.pi) * 0.16
            elif 7.62 <= st <= 8.15:
                imp_z = math.sin(clamp((st - 7.62) / 0.53, 0, 1) * math.pi) * 0.16
            state.update({"cam_x": lerp(860.0, 838.0, smoothstep((st - 5.90) / 2.95)), "cam_y": 402.0,
                          "cam_zoom": 1.26 + imp_z, "cam_rot": -2.4 + math.sin(st * 1.4) * 1.2})
        elif st < 10.50:
            u = clamp((st - 8.85) / 1.65, 0.0, 1.0)
            clash_z = math.sin(clamp((st - 9.08) / 0.65, 0, 1) * math.pi) * 0.20
            state.update({"cam_x": lerp(838.0, 910.0, smoothstep(u)), "cam_y": lerp(402.0, 388.0, smoothstep(u)),
                          "cam_zoom": 1.24 + clash_z, "cam_rot": lerp(-2.0, 3.8, math.sin(u * math.pi))})
        elif st < 11.75:
            u = ease_out_cubic(clamp((st - 10.50) / 0.45, 0.0, 1.0))
            state.update({"cam_x": lerp(910.0, 945.0, u), "cam_y": 404.0,
                          "cam_zoom": lerp(1.24, 1.32, u), "cam_rot": 0.0})
            if st >= 11.45:
                state["speed_lines"] = 0.80
        else:
            u = ease_out_cubic(clamp((st - 11.75) / 0.55, 0.0, 1.0))
            state.update({"cam_x": lerp(945.0, 895.0, u), "cam_y": lerp(404.0, 414.0, u),
                          "cam_zoom": lerp(1.32, 1.42, u), "cam_rot": lerp(0.0, -2.2, u)})

        return state, dash, cop, benny


# ==============================================================================
# 11. VIDEO RENDER & AUDIO MUXING PIPELINE + CLI ENTRYPOINT
# ==============================================================================

class AnimationPipeline:
    """Orchestrates frame rendering, hitstop clock splitting, post-FX & FFmpeg muxing."""

    def __init__(self) -> None:
        self.cam = Camera(VIDEO_WIDTH, VIDEO_HEIGHT, SUPERSAMPLE_FACTOR)
        self.world = ParkWorldRenderer()
        self.dust_sys = DustSystem()
        self.fx = ActionFXRenderer()
        self.post_fx = StudioPostProcessor(VIDEO_WIDTH, VIDEO_HEIGHT)
        self.audio = SoundtrackSynthesizer(AUDIO_SAMPLE_RATE, MUSIC_BPM)
        self.choreo = SceneChoreographer(self.dust_sys)

    def _draw_benny(self, canvas: np.ndarray, benny: Dict[str, Any]) -> None:
        CharacterRenderer.draw_character(
            canvas, self.cam, benny["hip"], benny["pose"], CHARACTER_STYLES["benny"],
            facing=benny["facing"], emotion=benny["emotion"], blink=benny["blink"],
            look_offset=benny["look"], hat_pop=benny["hat_pop"], hat_tilt=benny["hat_tilt"],
            sweat=benny["sweat"], prop_in_f_hand=benny["prop"], squash=benny["squash"],
            f_hand_gesture=benny["f_gest"], b_hand_gesture=benny["b_gest"],
        )

    def render(self, out_mp4: str = DEFAULT_OUTPUT_MP4) -> None:
        t_start = time.time()
        canvas = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 3), dtype=np.uint8)
        dt = 1.0 / FPS
        rng = np.random.RandomState(42)

        sim_t = 0.0
        triggered_hitstops = set()
        hitstop_rem = 0

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_vid = os.path.join(tmp_dir, "silent.mp4")
            tmp_wav = os.path.join(tmp_dir, "soundtrack.wav")

            vid_cmd = [
                FFMPEG_BIN, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", f"{VIDEO_WIDTH}x{VIDEO_HEIGHT}", "-pix_fmt", "bgr24", "-r", str(FPS), "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", FFMPEG_PRESET, "-crf", FFMPEG_CRF,
                tmp_vid,
            ]
            proc = subprocess.Popen(vid_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                for f in range(TOTAL_FRAMES):
                    fx_t = f * dt
                    # Pause simulation clock `sim_t` during hitstops while keeping `fx_t` running
                    if hitstop_rem == 0:
                        for idx, (thresh, count) in enumerate(HITSTOP_TRIGGERS):
                            if idx not in triggered_hitstops and sim_t >= thresh:
                                triggered_hitstops.add(idx)
                                hitstop_rem = count
                                break

                    is_hitstop = hitstop_rem > 0
                    if is_hitstop:
                        hitstop_rem -= 1
                    elif f > 0:
                        sim_t += dt

                    state, dash, cop, benny = self.choreo.evaluate(sim_t, fx_t)
                    if not is_hitstop:
                        self.dust_sys.update(dt)

                    self.cam.configure(state["cam_x"], state["cam_y"], state["cam_zoom"], state["cam_rot"], state["shake_amp"], rng)

                    # 1. Background sky, city, trees, path & props
                    self.world.draw_background(canvas, self.cam, fx_t, scatter_t=state["scatter_t"], gust_x=state["gust_x"])

                    # 2. Painter's depth sorting around park bench
                    if state["benny_behind_bench"]:
                        self._draw_benny(canvas, benny)
                    self.world.draw_bench(canvas, self.cam, BENCH_X, BENCH_Y, bounce_y=state["bench_bounce"])
                    if not state["benny_behind_bench"]:
                        self._draw_benny(canvas, benny)

                    if state["coffee_steam"] is not None:
                        self.fx.draw_coffee_steam(canvas, self.cam, state["coffee_steam"][0], fx_t, wind_x=state["coffee_steam"][1])

                    # 3. Motion-blur speed afterimages
                    for who, a_hip, a_pose, a_face, a_tint, a_alpha in state["afterimages"]:
                        CharacterRenderer.draw_character(
                            canvas, self.cam, a_hip, a_pose, CHARACTER_STYLES[who],
                            facing=a_face, silhouette_tint=a_tint, alpha=a_alpha,
                        )

                    # 4. Officer Brick & Dash
                    j_cop = CharacterRenderer.draw_character(
                        canvas, self.cam, cop["hip"], cop["pose"], CHARACTER_STYLES["cop"],
                        facing=cop["facing"], emotion=cop["emotion"], blink=cop["blink"],
                        look_offset=cop["look"], hat_pop=cop["hat_pop"], hat_tilt=cop["hat_tilt"],
                        has_shades=cop["has_shades"], shades_glint=cop["shades_glint"],
                        sweat=cop["sweat"], flushed=cop["flushed"],
                        prop_in_f_hand=cop["prop"], squash=cop["squash"], hide_hat=cop["hide_hat"],
                        f_hand_gesture=cop["f_gest"], b_hand_gesture=cop["b_gest"],
                    )
                    CharacterRenderer.draw_character(
                        canvas, self.cam, dash["hip"], dash["pose"], CHARACTER_STYLES["dash"],
                        facing=dash["facing"], emotion=dash["emotion"], blink=dash["blink"],
                        look_offset=dash["look"], hat_pop=dash["hat_pop"], hat_tilt=dash["hat_tilt"],
                        has_shades=dash["has_shades"], shades_glint=dash["shades_glint"],
                        sweat=dash["sweat"], string_lag=dash["string_lag"],
                        prop_in_f_hand=dash["prop"], squash=dash["squash"],
                        f_hand_gesture=dash["f_gest"], b_hand_gesture=dash["b_gest"],
                    )

                    # 5. Character reactions, flying props & combat VFX
                    if state["dizzy_cop"]:
                        self.fx.draw_dizzy_stars(canvas, self.cam, j_cop["head_c"], fx_t)
                    if state["angry_steam_cop"]:
                        self.fx.draw_anger_steam(canvas, self.cam, j_cop["head_c"], fx_t)
                    if state["whistle_ring"] is not None:
                        self.fx.draw_whistle_sonic_rings(canvas, self.cam, state["whistle_ring"][0], state["whistle_ring"][1])
                    if state["like_bubble"] is not None:
                        self.fx.draw_phone_like_bubble(canvas, self.cam, state["like_bubble"], scale=1.0)

                    for pkind, ppos, pang in state["flying_props"]:
                        if pkind == "donut":
                            CharacterRenderer.draw_donut(canvas, self.cam, ppos, angle_deg=pang, scale=0.98)
                        elif pkind == "shades":
                            self.fx.draw_flying_shades(canvas, self.cam, ppos, angle_deg=pang)
                        elif pkind == "cap":
                            self.fx.draw_flying_police_cap(canvas, self.cam, ppos, angle_deg=pang, facing=1)

                    self.dust_sys.draw(canvas, self.cam)
                    for cw, rw, sd, ed, col, th, al in state["smears"]:
                        self.fx.draw_arc_smear(canvas, self.cam, cw, rw, sd, ed, col, th, al)
                    for cw, rw, th, al in state["shockwaves"]:
                        self.fx.draw_shockwave(canvas, self.cam, cw, rw, th, al)
                    if state["clash_lightning"] is not None:
                        self.fx.draw_clash_lightning(canvas, self.cam, state["clash_lightning"][0], fx_t, intensity=state["clash_lightning"][1])
                    for g_pos, g_sc, g_al in state["star_glints"]:
                        self.fx.draw_lens_star_glint(canvas, self.cam, g_pos, scale=g_sc, alpha=g_al)

                    if state["speed_lines"] > 0.02:
                        sc_px = self.cam.pt(*state["speed_center_w"]) if state["speed_center_w"] else None
                        self.fx.draw_speed_lines(canvas, CANVAS_WIDTH, CANVAS_HEIGHT, intensity=state["speed_lines"],
                                                 seed=f, radial=state["speed_radial"], center_px=sc_px)

                    for pos_w, text, bg_col, sc_c, is_burst in state["callouts"]:
                        self.fx.draw_comic_callout(canvas, self.cam, pos_w, text, bg_bgr=bg_col, scale=sc_c, burst=is_burst)

                    # 6. Foreground foliage & screen-space overlays
                    self.world.draw_foreground(canvas, self.cam, fx_t)

                    if state["impact_flash"] is not None:
                        self.fx.apply_impact_flash(canvas, mode=state["impact_flash"][0], strength=state["impact_flash"][1])
                    if state["camera_flash"] > 0.01:
                        self.fx.apply_impact_flash(canvas, mode="white", strength=state["camera_flash"])
                    if state["slash_prog"] > 0.0:
                        self.fx.apply_diagonal_slash_transition(canvas, state["slash_prog"])

                    self.fx.apply_cinema_bars(canvas, ratio=state["cinema_bars"])
                    if state["iris_open"] < 0.999:
                        ic_px = self.cam.pt(*state["iris_center_w"]) if state["iris_center_w"] else None
                        self.fx.apply_iris_wipe(canvas, state["iris_open"], center_px=ic_px)

                    # 7. 2x SSAA downsample -> Studio post-processing -> FFmpeg pipe
                    small_bgr = cv2.resize(canvas, (VIDEO_WIDTH, VIDEO_HEIGHT), interpolation=cv2.INTER_AREA)
                    bloom = 0.0 if (state["impact_flash"] and state["impact_flash"][0] == "invert") else BLOOM_GAIN_DEFAULT
                    out_bgr = self.post_fx.process(small_bgr, chroma_shift=state["chroma_shift"], bloom_gain=bloom)
                    assert proc.stdin is not None
                    proc.stdin.write(out_bgr.tobytes())
            finally:
                if proc.stdin is not None:
                    proc.stdin.close()

            ret = proc.wait()
            if ret != 0:
                err_txt = proc.stderr.read().decode() if proc.stderr else ""
                raise RuntimeError(f"FFmpeg video encode failed ({ret}): {err_txt}")

            # 8. Synthesize 48 kHz stereo audio & mux into final H.264/AAC MP4
            self.audio.build_wav(duration_s=TOTAL_FRAMES / FPS, out_wav_path=tmp_wav)
            mux_cmd = [
                FFMPEG_BIN, "-y", "-i", tmp_vid, "-i", tmp_wav,
                "-c:v", "copy", "-c:a", "aac", "-b:a", AUDIO_BITRATE, "-shortest",
                "-movflags", "+faststart", out_mp4,
            ]
            mux_res = subprocess.run(mux_cmd, capture_output=True, text=True)
            if mux_res.returncode != 0:
                raise RuntimeError(f"FFmpeg audio mux failed: {mux_res.stderr}")

        elapsed = time.time() - t_start
        print(f"Rendered {TOTAL_FRAMES} frames ({TOTAL_FRAMES / FPS:.2f}s) -> {out_mp4} in {elapsed:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the 2D stick-figure park chase & fight cartoon.")
    parser.add_argument("-o", "--output", default=DEFAULT_OUTPUT_MP4, help="Output MP4 file path")
    args = parser.parse_args()
    AnimationPipeline().render(args.output)


if __name__ == "__main__":
    main()
