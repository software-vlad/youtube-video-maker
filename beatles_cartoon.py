#!/usr/bin/env python3
"""
make_beatles_youtube_video.py

Full 4-5 minute YouTube animated comedy documentary & Rooftop Concert skit about The Beatles!
Powered by:
  - beatle_animation_library.py (extended with 6 custom Beatles era outfits, drum kit,
    Vox amps, London Bobbies, Mal Evans, street crowd, 2D vector camera, and transitions)
  - synth.py (custom Beatles-era physical modeling & analog synths + cartoon SFX)
  - macOS `say` (default Mac voice narration + exact lip-sync & bottom YouTube captions)
  - OpenCV + FFmpeg (1280x720 / 1920x1080 H.264 + AAC MP4 export & PNG storyboards)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import inspect
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import wave
import zlib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import scipy.signal as sig


# =============================================================================
# 0. SMART MODULE DISCOVERY (works across zoot_video_maker & pedal_god folders)
# =============================================================================

def _preparse_cli_path(flag: str) -> Optional[Path]:
    for i, arg in enumerate(sys.argv):
        if arg == flag and i + 1 < len(sys.argv):
            return Path(sys.argv[i + 1])
        if arg.startswith(flag + "="):
            return Path(arg.split("=", 1)[1])
    return None


def _ensure_library_paths(beatles_lib: Optional[Path] = None, synth_lib: Optional[Path] = None) -> None:
    here = Path(__file__).resolve().parent
    candidates = [
        here,
        Path.cwd(),
        here.parent / "zoot_video_maker",
        here.parent / "pedal_god",
        Path.home() / "zoot_video_maker",
        Path.home() / "pedal_god",
    ]
    for base_dir in (here.parent, Path.home()):
        if base_dir.exists():
            for sub in base_dir.iterdir():
                if sub.is_dir() and ((sub / "beatle_animation_library.py").exists() or (sub / "synth.py").exists()):
                    candidates.append(sub)
    for lib in (beatles_lib, synth_lib, _preparse_cli_path("--beatles-lib"), _preparse_cli_path("--synth-lib")):
        if lib:
            p = lib.expanduser().resolve()
            candidates.insert(0, p.parent if p.is_file() else p)
    for p in candidates:
        if p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


_ensure_library_paths()

import beatle_animation_library as bal  # noqa: E402
import synth  # noqa: E402


# =============================================================================
# 1. EXTENDED BEATLES ERA OUTFITS, RIG FIXES & CUSTOM CARTOON CHARACTERS
# =============================================================================

def build_extended_outfits() -> Dict[Tuple[str, str], bal.OutfitSpec]:
    reg = dict(bal.OUTFIT_REGISTRY)

    # 1. hamburg_1961: Black leather jackets & dark jeans
    for name, hair_s in [("john", 1.08), ("paul", 1.06), ("george", 1.12), ("ringo", 1.05)]:
        reg[(name, "hamburg_1961")] = bal.OutfitSpec(
            style="hamburg_1961", outline=(18, 16, 20), outline_thick=2.3,
            cel_shadow=True, pop_eye_accent=False, hair_shag=hair_s,
            jacket=(36, 34, 42), jacket_style="open_blazer", jacket_trim=(68, 68, 78),
            shirt=(225, 225, 232) if name != "george" else (48, 48, 56),
            neck_style="open_collar" if name != "george" else "turtleneck",
            pants=(76, 58, 48), ankle_flare=9.0, boot_color=(24, 22, 26),
            facial_hair="none", default_glasses=False,
        )

    # 2. shea_1965: Tan military Shea Stadium jackets + black turtlenecks
    for name in bal.BEATLE_NAMES:
        reg[(name, "shea_1965")] = bal.OutfitSpec(
            style="shea_1965", outline=(22, 20, 22), outline_thick=2.2,
            cel_shadow=True, pop_eye_accent=False, hair_shag=1.06,
            jacket=(118, 158, 182), jacket_style="mod_suit", jacket_trim=(84, 118, 138),
            shirt=(34, 34, 40), neck_style="turtleneck",
            pants=(52, 48, 46), ankle_flare=9.5, boot_color=(28, 28, 32),
            facial_hair="none", default_glasses=False,
        )

    # 3. revolver_1966: Mod blazers + sunglasses
    rev_colors = {
        "john":   ((58, 54, 62), (225, 215, 195), "none", True),
        "paul":   ((95, 72, 58), (240, 240, 245), "none", False),
        "george": ((65, 92, 115), (42, 42, 48), "none", True),
        "ringo":  ((120, 72, 68), (235, 235, 242), "none", True),
    }
    for name, (jcol, scol, fh, gl) in rev_colors.items():
        reg[(name, "revolver_1966")] = bal.OutfitSpec(
            style="revolver_1966", outline=(22, 20, 24), outline_thick=2.3,
            cel_shadow=True, pop_eye_accent=False, hair_shag=1.14,
            jacket=jcol, jacket_style="mod_suit", jacket_trim=bal._shade_color(jcol, 0.72),
            shirt=scol, neck_style="turtleneck" if name == "george" else "tie",
            tie_color=(45, 120, 215), tie_stripe=(70, 210, 245),
            pants=(46, 44, 52), ankle_flare=10.0, boot_color=(26, 26, 30),
            facial_hair=fh, default_glasses=gl,
        )

    # 4. india_1968: Flowing cream/saffron Nehru kurtas + flower garlands (no military medals!)
    india_cols = {
        "john":   ((228, 236, 246), (60, 170, 245), "walrus", True),
        "paul":   ((215, 238, 245), (80, 195, 235), "neat", False),
        "george": ((135, 195, 245), (60, 130, 230), "beard", False),
        "ringo":  ((238, 222, 198), (90, 185, 245), "walrus", False),
    }
    for name, (jcol, trim, fh, gl) in india_cols.items():
        reg[(name, "india_1968")] = bal.OutfitSpec(
            style="india_1968", outline=(24, 22, 24), outline_thick=2.2,
            cel_shadow=True, pop_eye_accent=False, hair_shag=1.28,
            jacket=jcol, jacket_style="pea_coat", jacket_trim=trim,
            shirt=jcol, neck_style="mandarin", lapel_flower=(60, 195, 248),
            pants=(232, 234, 240), ankle_flare=11.0, boot_color=(98, 82, 64),
            facial_hair=fh, default_glasses=gl,
        )

    # 5. abbey_1969: Iconic Abbey Road crosswalk outfits (including barefoot Paul!)
    reg[("john", "abbey_1969")] = bal.OutfitSpec(
        style="abbey_1969", outline=(22, 20, 24), outline_thick=2.3,
        cel_shadow=True, pop_eye_accent=False, hair_shag=1.42,
        jacket=(238, 240, 244), jacket_style="open_blazer", jacket_trim=(210, 214, 222),
        shirt=(246, 248, 250), neck_style="open_collar",
        pants=(236, 238, 242), ankle_flare=11.5, boot_color=(232, 232, 236),
        facial_hair="beard", default_glasses=True,
    )
    reg[("paul", "abbey_1969")] = bal.OutfitSpec(
        style="abbey_1969", outline=(22, 20, 24), outline_thick=2.3,
        cel_shadow=True, pop_eye_accent=False, hair_shag=1.20,
        jacket=(68, 56, 52), jacket_style="mod_suit", jacket_trim=(48, 38, 36),
        shirt=(242, 244, 248), neck_style="open_collar",
        pants=(66, 54, 50), ankle_flare=11.0,
        boot_color=(200, 220, 246),  # Barefoot skin-tone!
        facial_hair="none", default_glasses=False,
    )
    reg[("george", "abbey_1969")] = bal.OutfitSpec(
        style="abbey_1969", outline=(22, 20, 24), outline_thick=2.3,
        cel_shadow=True, pop_eye_accent=False, hair_shag=1.38,
        jacket=(165, 118, 72), jacket_style="open_blazer", jacket_trim=(125, 86, 52),
        shirt=(148, 108, 68), neck_style="open_collar",
        pants=(152, 105, 62), ankle_flare=12.0, boot_color=(230, 230, 234),
        facial_hair="beard", default_glasses=False,
    )
    reg[("ringo", "abbey_1969")] = bal.OutfitSpec(
        style="abbey_1969", outline=(22, 20, 24), outline_thick=2.3,
        cel_shadow=True, pop_eye_accent=False, hair_shag=1.18,
        jacket=(34, 34, 38), jacket_style="mod_suit", jacket_trim=(22, 22, 26),
        shirt=(238, 240, 244), neck_style="tie", tie_color=(28, 28, 32),
        pants=(32, 32, 36), ankle_flare=11.0, boot_color=(24, 24, 28),
        facial_hair="walrus", default_glasses=False,
    )

    # 6. rooftop_1969: Authentic Jan 30 1969 Rooftop Concert clothes!
    reg[("john", "rooftop_1969")] = bal.OutfitSpec(
        style="rooftop_1969", outline=(20, 18, 22), outline_thick=2.4,
        cel_shadow=True, pop_eye_accent=False, hair_shag=1.44,
        jacket=(62, 82, 126), jacket_style="pea_coat", jacket_trim=(45, 62, 98),
        shirt=(222, 224, 228), neck_style="open_collar",
        pants=(60, 62, 72), ankle_flare=11.5, boot_color=(36, 32, 30),
        facial_hair="beard", default_glasses=True,
    )
    reg[("paul", "rooftop_1969")] = bal.OutfitSpec(
        style="rooftop_1969", outline=(20, 18, 22), outline_thick=2.4,
        cel_shadow=True, pop_eye_accent=False, hair_shag=1.22,
        jacket=(34, 34, 40), jacket_style="mod_suit", jacket_trim=(24, 24, 28),
        shirt=(238, 240, 244), neck_style="tie", tie_color=(45, 45, 55),
        pants=(32, 32, 38), ankle_flare=11.0, boot_color=(26, 26, 30),
        facial_hair="beard", default_glasses=False,
    )
    reg[("george", "rooftop_1969")] = bal.OutfitSpec(
        style="rooftop_1969", outline=(20, 18, 22), outline_thick=2.4,
        cel_shadow=True, pop_eye_accent=False, hair_shag=1.42,
        jacket=(48, 72, 54), jacket_style="pea_coat", jacket_trim=(68, 92, 74),
        shirt=(62, 86, 134), neck_style="turtleneck",
        pants=(68, 82, 118), ankle_flare=12.0, boot_color=(45, 40, 38),
        facial_hair="beard", default_glasses=False,
    )
    reg[("ringo", "rooftop_1969")] = bal.OutfitSpec(
        style="rooftop_1969", outline=(20, 18, 22), outline_thick=2.4,
        cel_shadow=True, pop_eye_accent=False, hair_shag=1.18,
        jacket=(42, 48, 228), jacket_style="open_blazer", jacket_trim=(30, 34, 178),
        shirt=(220, 224, 232), neck_style="turtleneck",
        pants=(48, 52, 62), ankle_flare=11.0, boot_color=(30, 30, 34),
        facial_hair="walrus", default_glasses=False,
    )

    # Soften yellow_sub heavy outline & remove dark raccoon rings on Paul & Ringo
    for n in bal.BEATLE_NAMES:
        sp = reg[(n, "yellow_sub")]
        reg[(n, "yellow_sub")] = replace(
            sp,
            outline_thick=2.35,
            pop_eye_accent=False if n in ("paul", "ringo") else True,
        )
    return reg


EXTENDED_OUTFITS = build_extended_outfits()
_RENDERER_CACHE: Dict[Tuple[str, str, bool], bal._BeatleRenderer] = {}


def get_beatle_renderer(name: str, style: str, disable_eye_ring: bool = False) -> bal._BeatleRenderer:
    key = (name, style, disable_eye_ring)
    if key not in _RENDERER_CACHE:
        prof = bal.BEATLE_PROFILES[name]
        outfit = EXTENDED_OUTFITS[(name, style)]
        if disable_eye_ring and outfit.pop_eye_accent:
            outfit = replace(outfit, pop_eye_accent=False)
        _RENDERER_CACHE[key] = bal._BeatleRenderer(prof, outfit)
    return _RENDERER_CACHE[key]


def fixed_abbey_walk(phase: float) -> bal.BeatlePose:
    """Natural scissoring Abbey Road walk stride without crossing arms inward."""
    s = math.sin(2.0 * math.pi * phase)
    c = math.cos(2.0 * math.pi * phase)
    return bal.BeatlePose(
        body_tilt=2.0,
        bounce_y=-abs(s) * 7.5,
        head_turn=0.52,
        left_hip_angle=25.0 * s,
        left_knee_angle=max(0.0, -c) * 18.0,
        right_hip_angle=25.0 * s,
        right_knee_angle=max(0.0, c) * 18.0,
        left_shoulder_angle=16.0 + 11.0 * s,
        left_elbow_angle=-14.0,
        right_shoulder_angle=16.0 - 11.0 * s,
        right_elbow_angle=-14.0,
    )


def render_beatle_roi(
    canvas: np.ndarray,
    name: str,
    style: str,
    x: float,
    y: float,
    scale: float,
    pose: bal.BeatlePose,
    expr: bal.FaceExpression,
    flip_x: bool = False,
    ss: Optional[int] = None,
) -> None:
    """Fast ROI-clipped Beatle renderer with automatic supersampling & wink fix."""
    H, W = canvas.shape[:2]
    half_w = int(math.ceil(230 * scale))
    top_h = int(math.ceil(470 * scale))
    bot_h = int(math.ceil(115 * scale))
    if x + half_w < 0 or x - half_w >= W or y + bot_h < 0 or y - top_h >= H:
        return

    disable_ring = (expr.eye_open_left < 0.25 or expr.eye_open_right < 0.25)
    rend = get_beatle_renderer(name, style, disable_eye_ring=disable_ring)
    if ss is None:
        ss = 2 if scale < 0.95 else 1

    x0, y0 = max(0, int(x) - half_w), max(0, int(y) - top_h)
    x1, y1 = min(W, int(x) + half_w), min(H, int(y) + bot_h)
    if x1 <= x0 or y1 <= y0:
        return
    roi = canvas[y0:y1, x0:x1]
    if ss > 1:
        up = cv2.resize(roi, ((x1 - x0) * ss, (y1 - y0) * ss), interpolation=cv2.INTER_LINEAR)
        rend._render_direct(up, (x - x0) * ss, (y - y0) * ss, scale * ss, pose, expr, flip_x, "bottom")
        roi[:] = cv2.resize(up, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    else:
        rend._render_direct(roi, x - x0, y - y0, scale, pose, expr, flip_x, "bottom")


# =============================================================================
# 2. 2D VECTOR CAMERA & CINEMATIC TRANSITIONS
# =============================================================================

@dataclass
class Camera:
    cx: float = 640.0
    cy: float = 360.0
    zoom: float = 1.0
    tilt_deg: float = 0.0
    shake_x: float = 0.0
    shake_y: float = 0.0

    def world_to_screen(self, wx: float, wy: float, wscale: float = 1.0, W: int = 1280, H: int = 720) -> Tuple[float, float, float]:
        res_s = W / 1280.0
        z = self.zoom * res_s
        sx = (wx - self.cx) * z + W * 0.5 + self.shake_x * res_s
        sy = (wy - self.cy) * z + H * 0.5 + self.shake_y * res_s
        return sx, sy, wscale * z

    def apply_tilt(self, frame: np.ndarray) -> np.ndarray:
        if abs(self.tilt_deg) < 0.15:
            return frame
        H, W = frame.shape[:2]
        M = cv2.getRotationMatrix2D((W * 0.5, H * 0.5), self.tilt_deg, 1.08)
        return cv2.warpAffine(frame, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def lerp_cam(a: Camera, b: Camera, u: float, easing: str = "ease_in_out") -> Camera:
    t = bal.apply_easing(u, easing)
    return Camera(
        cx=bal._lerp(a.cx, b.cx, t),
        cy=bal._lerp(a.cy, b.cy, t),
        zoom=bal._lerp(a.zoom, b.zoom, t),
        tilt_deg=bal._lerp(a.tilt_deg, b.tilt_deg, t),
        shake_x=bal._lerp(a.shake_x, b.shake_x, t),
        shake_y=bal._lerp(a.shake_y, b.shake_y, t),
    )


def apply_transition(prev_img: np.ndarray, next_img: np.ndarray, p: float, kind: str) -> np.ndarray:
    """Render smooth 0..1 cinematic transition between two frames."""
    p = bal._clamp(p, 0.0, 1.0)
    H, W = next_img.shape[:2]

    if kind == "iris":
        out = prev_img.copy() if p < 0.5 else next_img.copy()
        r = int(max(4, math.hypot(W, H) * 0.55 * (1.0 - 2.0 * p if p < 0.5 else (p - 0.5) * 2.0)))
        mask = np.zeros((H, W), dtype=np.uint8)
        cv2.circle(mask, (W // 2, H // 2), r, 255, -1, cv2.LINE_AA)
        out[mask == 0] = (18, 16, 22)
        return out

    if kind == "whip_pan":
        shift = int(round(W * p))
        out = np.empty_like(next_img)
        if shift < W:
            out[:, : W - shift] = prev_img[:, shift:]
        if shift > 0:
            out[:, W - shift :] = next_img[:, :shift]
        blur_k = max(1, int(35 * math.sin(math.pi * p)) | 1)
        if blur_k >= 3:
            out = cv2.blur(out, (blur_k, 1))
        return out

    if kind == "flash":
        base = prev_img if p < 0.45 else next_img
        flash_amt = math.sin(math.pi * p) ** 0.55
        white = np.full_like(base, 255)
        return cv2.addWeighted(base, 1.0 - flash_amt * 0.92, white, flash_amt * 0.92, 0.0)

    if kind == "tv_static":
        rng = np.random.default_rng(int(p * 1000) + 13)
        static = rng.integers(30, 235, size=(H // 4, W // 4, 1), dtype=np.uint8)
        static = cv2.resize(np.repeat(static, 3, axis=2), (W, H), interpolation=cv2.INTER_NEAREST)
        base = cv2.addWeighted(prev_img, 1.0 - p, next_img, p, 0.0)
        amt = math.sin(math.pi * p) * 0.72
        out = cv2.addWeighted(base, 1.0 - amt, static, amt, 0.0)
        for row in range(0, H, 18):
            if rng.random() < 0.35 * math.sin(math.pi * p):
                dx = int(rng.integers(-40, 40))
                out[row : row + 6] = np.roll(out[row : row + 6], dx, axis=1)
        return out

    if kind == "stripe_wipe":
        out = prev_img.copy()
        cols = 8
        cw = W // cols
        for c in range(cols):
            local_p = bal._clamp((p * 1.4) - c * 0.05, 0.0, 1.0)
            h_fill = int(H * local_p)
            x0, x1 = c * cw, (c + 1) * cw if c < cols - 1 else W
            if h_fill > 0:
                if c % 2 == 0:
                    out[:h_fill, x0:x1] = next_img[:h_fill, x0:x1]
                else:
                    out[H - h_fill :, x0:x1] = next_img[H - h_fill :, x0:x1]
        return out

    if kind == "police_flash":
        base = cv2.addWeighted(prev_img, 1.0 - p, next_img, p, 0.0)
        strobe = (220, 40, 40) if int(p * 10) % 2 == 0 else (40, 70, 235)
        ov = np.full_like(base, strobe)
        return cv2.addWeighted(base, 0.65, ov, 0.35 * math.sin(math.pi * p), 0.0)

    return cv2.addWeighted(prev_img, 1.0 - p, next_img, p, 0.0)


# =============================================================================
# 3. CUSTOM ANIMATED BACKDROPS, PROPS & SUPPORTING CHARACTERS
# =============================================================================

def draw_drum_kit(canvas: np.ndarray, cx: float, cy: float, scale: float, beat_pulse: float = 0.0, label: str = "THE BEATLES") -> None:
    s = scale
    outline = (22, 20, 24)
    kick_b = 1.0 + 0.06 * max(0.0, beat_pulse)
    r_bass = max(6, int(round(48 * s * kick_b)))
    bx, by = int(round(cx)), int(round(cy - 44 * s))
    cv2.line(canvas, (int(bx - 52 * s), int(by - 58 * s)), (int(bx - 52 * s), int(cy + 4 * s)), outline, max(2, int(round(3 * s))), cv2.LINE_AA)
    cv2.line(canvas, (int(bx + 58 * s), int(by - 62 * s)), (int(bx + 58 * s), int(cy + 4 * s)), outline, max(2, int(round(3 * s))), cv2.LINE_AA)
    cym_w = int(round(5 * s * math.sin(beat_pulse * 5.0)))
    cv2.ellipse(canvas, (int(bx - 52 * s), int(by - 58 * s + cym_w * 0.3)), (max(4, int(24 * s)), max(2, int(5 * s))), 4, 0, 360, (70, 205, 240), -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (int(bx - 52 * s), int(by - 58 * s + cym_w * 0.3)), (max(4, int(24 * s)), max(2, int(5 * s))), 4, 0, 360, outline, max(1, int(round(2 * s))), cv2.LINE_AA)
    cv2.ellipse(canvas, (int(bx + 58 * s), int(by - 62 * s + cym_w)), (max(5, int(30 * s)), max(2, int(6 * s))), -10, 0, 360, (75, 215, 248), -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (int(bx + 58 * s), int(by - 62 * s + cym_w)), (max(5, int(30 * s)), max(2, int(6 * s))), -10, 0, 360, outline, max(1, int(round(2 * s))), cv2.LINE_AA)
    sx, sy = int(bx - 34 * s), int(by - 18 * s)
    cv2.rectangle(canvas, (sx - int(18 * s), sy), (sx + int(18 * s), sy + int(16 * s)), (195, 200, 212), -1)
    cv2.rectangle(canvas, (sx - int(18 * s), sy), (sx + int(18 * s), sy + int(16 * s)), outline, max(1, int(round(2 * s))))
    cv2.ellipse(canvas, (sx, sy), (max(4, int(19 * s)), max(2, int(5 * s))), 0, 0, 360, (244, 244, 248), -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (sx, sy), (max(4, int(19 * s)), max(2, int(5 * s))), 0, 0, 360, outline, max(1, int(round(2 * s))), cv2.LINE_AA)
    cv2.circle(canvas, (bx, by), r_bass + max(3, int(round(5 * s))), (42, 40, 46), -1, cv2.LINE_AA)
    cv2.circle(canvas, (bx, by), r_bass + max(3, int(round(5 * s))), outline, max(2, int(round(2.5 * s))), cv2.LINE_AA)
    cv2.circle(canvas, (bx, by), r_bass, (242, 240, 234), -1, cv2.LINE_AA)
    cv2.circle(canvas, (bx, by), r_bass, outline, max(1, int(round(2 * s))), cv2.LINE_AA)
    if s > 0.42:
        fs = 0.44 * s
        th = max(1, int(round(1.5 * s)))
        (tw, th_px), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, fs, th)
        cv2.putText(canvas, label, (bx - tw // 2, by + th_px // 3), cv2.FONT_HERSHEY_DUPLEX, fs, (24, 22, 26), th, cv2.LINE_AA)


def draw_vox_amp(canvas: np.ndarray, cx: float, cy: float, scale: float, pulse: float = 0.0, unplugged: bool = False) -> None:
    s = scale
    w, h = int(round(56 * s)), int(round(78 * s))
    x0, y0 = int(round(cx - w // 2)), int(round(cy - h))
    x1, y1 = x0 + w, int(round(cy))
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (34, 34, 38), -1)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (18, 18, 22), max(1, int(round(2.5 * s))))
    cv2.rectangle(canvas, (x0 + int(6 * s), y0 + int(16 * s)), (x1 - int(6 * s), y1 - int(6 * s)), (62, 54, 48), -1)
    cone_r = max(3, int(round((14 + 2.2 * pulse) * s)))
    for sp_y in (y0 + int(32 * s), y0 + int(58 * s)):
        cv2.circle(canvas, (int(cx), sp_y), cone_r, (42, 38, 36), -1, cv2.LINE_AA)
        cv2.circle(canvas, (int(cx), sp_y), max(2, int(cone_r * 0.4)), (72, 68, 66), -1, cv2.LINE_AA)
    led_col = (80, 80, 90) if unplugged else (55, 65, 250)
    cv2.circle(canvas, (x1 - int(11 * s), y0 + int(8 * s)), max(2, int(3.5 * s)), led_col, -1, cv2.LINE_AA)
    if s > 0.5:
        cv2.putText(canvas, "VOX", (x0 + int(8 * s), y0 + int(12 * s)), cv2.FONT_HERSHEY_DUPLEX, 0.34 * s, (70, 210, 245), max(1, int(s)), cv2.LINE_AA)
    if not unplugged and pulse > 0.25:
        for r_off in (12, 24):
            rad = int((26 + r_off * pulse) * s)
            cv2.ellipse(canvas, (int(cx), y0 + int(42 * s)), (rad, int(rad * 0.7)), 0, -40, 40, (80, 220, 252), max(1, int(2 * s)), cv2.LINE_AA)


def draw_british_bobby(canvas: np.ndarray, x: float, y: float, scale: float, step_phase: float = 0.0, angry: bool = True, flip_x: bool = True) -> None:
    bobby_prof = bal.BeatleProfile(
        name="bobby", display_name="PC Bobby", height_scale=1.04,
        shoulder_half_w=38.0, waist_half_w=31.0, hip_half_w=17.0,
        skin=(188, 212, 244), hair=(55, 48, 42), iris=(40, 50, 75),
        chin_y=39.0, cheek_x=36.0, jaw_x=30.0, hollow_cheeks=False,
        nose_style="bulbous", eye_aspect=0.95, eye_droop=0.0,
        brow_thickness=4.8, hair_style="ringo",
        has_silver_streak=False, has_rings=False, handedness="right",
    )
    bobby_outfit = bal.OutfitSpec(
        style="bobby", outline=(18, 18, 24), outline_thick=2.4,
        cel_shadow=True, pop_eye_accent=False, hair_shag=0.72,
        jacket=(68, 40, 28), jacket_style="pea_coat", jacket_trim=(195, 200, 212),
        shirt=(235, 238, 244), neck_style="mandarin",
        pants=(60, 36, 26), ankle_flare=10.5, boot_color=(24, 24, 28),
        facial_hair="walrus", default_glasses=False,
    )
    s = math.sin(2.0 * math.pi * step_phase)
    pose = bal.BeatlePose(
        body_tilt=3.5, bounce_y=-abs(s) * 5.5, head_turn=0.18,
        left_hip_angle=19.0 * s, right_hip_angle=19.0 * s,
        left_shoulder_angle=102.0 + 18.0 * s, left_elbow_angle=18.0, left_hand_pose="point",
        right_shoulder_angle=22.0, right_elbow_angle=-55.0, right_hand_pose="fist",
    )
    expr = bal.FaceExpression(
        eye_open_left=1.15, eye_open_right=1.15,
        eyebrow_left=-0.75 if angry else 0.4, eyebrow_right=-0.75 if angry else 0.4,
        eyebrow_tilt_left=-18.0 if angry else 0.0, eyebrow_tilt_right=-18.0 if angry else 0.0,
        mouth_open=0.82 if angry else 0.12, mouth_smile=-0.7, mouth_shape="o_sing" if angry else "flat",
        cheek_blush=0.65 if angry else 0.1,
    )
    H, W = canvas.shape[:2]
    half_w, top_h, bot_h = int(math.ceil(230 * scale)), int(math.ceil(480 * scale)), int(math.ceil(115 * scale))
    if x + half_w < 0 or x - half_w >= W or y + bot_h < 0 or y - top_h >= H:
        return
    rend = bal._BeatleRenderer(bobby_prof, bobby_outfit)
    x0, y0 = max(0, int(x) - half_w), max(0, int(y) - top_h)
    x1, y1 = min(W, int(x) + half_w), min(H, int(y) + bot_h)
    if x1 > x0 and y1 > y0:
        roi = canvas[y0:y1, x0:x1]
        rend._render_direct(roi, x - x0, y - y0, scale, pose, expr, flip_x, "bottom")

    mir = -1.0 if flip_x else 1.0
    hx = int(round(x - mir * 2 * scale))
    hy = int(round(y - 294 * bobby_prof.height_scale * scale + pose.bounce_y * scale))
    hw_h, hh_h = int(round(36 * scale)), int(round(52 * scale))
    pts = np.array([
        [hx - hw_h, hy + int(8 * scale)],
        [hx - int(hw_h * 0.9), hy - int(hh_h * 0.65)],
        [hx, hy - hh_h],
        [hx + int(hw_h * 0.9), hy - int(hh_h * 0.65)],
        [hx + hw_h, hy + int(8 * scale)],
    ], dtype=np.float64)
    poly = bal._catmull_rom([tuple(p) for p in pts], closed=True, steps=5)
    bal._draw_cel_poly(canvas, poly, (64, 38, 28), (18, 18, 24), max(1.5, 2.4 * scale), shadow_color=(40, 22, 16), shadow_shift=(4 * scale, 2 * scale))
    cv2.ellipse(canvas, (hx, hy - int(22 * scale)), (max(2, int(9 * scale)), max(3, int(13 * scale))), 0, 0, 360, (212, 218, 226), -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (hx, hy - int(22 * scale)), (max(2, int(9 * scale)), max(3, int(13 * scale))), 0, 0, 360, (18, 18, 24), max(1, int(2 * scale)), cv2.LINE_AA)
    cv2.ellipse(canvas, (hx, hy + int(8 * scale)), (max(4, int(39 * scale)), max(2, int(8 * scale))), 0, 0, 180, (32, 30, 34), -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (hx, hy + int(8 * scale)), (max(4, int(39 * scale)), max(2, int(8 * scale))), 0, 0, 180, (18, 18, 24), max(1, int(2 * scale)), cv2.LINE_AA)


def draw_mal_evans(canvas: np.ndarray, x: float, y: float, scale: float, holding_plug: bool = True) -> None:
    """Draw loyal Beatles roadie Mal Evans (glasses, sweater, holding power cord/plug!)."""
    mal_prof = bal.BeatleProfile(
        name="mal", display_name="Mal Evans", height_scale=1.08,
        shoulder_half_w=38.0, waist_half_w=30.0, hip_half_w=17.0,
        skin=(192, 216, 246), hair=(52, 48, 44), iris=(42, 65, 95),
        chin_y=40.0, cheek_x=35.0, jaw_x=28.0, hollow_cheeks=False,
        nose_style="button", eye_aspect=1.0, eye_droop=0.04,
        brow_thickness=3.8, hair_style="paul",
        has_silver_streak=False, has_rings=False, handedness="right",
    )
    mal_outfit = bal.OutfitSpec(
        style="mal", outline=(20, 18, 24), outline_thick=2.3,
        cel_shadow=True, pop_eye_accent=False, hair_shag=0.82,
        jacket=(110, 125, 145), jacket_style="mod_suit", jacket_trim=(80, 92, 108),
        shirt=(240, 242, 246), neck_style="open_collar",
        pants=(55, 52, 58), ankle_flare=10.0, boot_color=(30, 28, 32),
        facial_hair="none", default_glasses=True,
    )
    pose = bal.BeatlePose(
        body_tilt=-4.0, left_shoulder_angle=48.0, left_elbow_angle=-68.0, left_hand_pose="hold",
        right_shoulder_angle=28.0, right_elbow_angle=-30.0, right_hand_pose="wave",
    )
    expr = bal.FaceExpression(eye_open_left=1.2, eye_open_right=1.2, mouth_open=0.55, mouth_smile=0.4, eyebrow_left=0.6, eyebrow_right=0.6)
    H, W = canvas.shape[:2]
    half_w, top_h, bot_h = int(math.ceil(230 * scale)), int(math.ceil(480 * scale)), int(math.ceil(115 * scale))
    if x + half_w < 0 or x - half_w >= W or y + bot_h < 0 or y - top_h >= H:
        return
    rend = bal._BeatleRenderer(mal_prof, mal_outfit)
    x0, y0 = max(0, int(x) - half_w), max(0, int(y) - top_h)
    x1, y1 = min(W, int(x) + half_w), min(H, int(y) + bot_h)
    if x1 > x0 and y1 > y0:
        rend._render_direct(canvas[y0:y1, x0:x1], x - x0, y - y0, scale, pose, expr, False, "bottom")
    if holding_plug:
        px, py = int(x + 48 * scale), int(y - 165 * scale)
        cv2.line(canvas, (px, py), (px - int(22 * scale), int(y - 30 * scale)), (24, 24, 28), max(2, int(3 * scale)), cv2.LINE_AA)
        cv2.rectangle(canvas, (px - int(10 * scale), py - int(10 * scale)), (px + int(10 * scale), py + int(10 * scale)), (35, 35, 42), -1)
        cv2.line(canvas, (px - int(4 * scale), py - int(10 * scale)), (px - int(4 * scale), py - int(20 * scale)), (185, 195, 210), max(2, int(3 * scale)))
        cv2.line(canvas, (px + int(4 * scale), py - int(10 * scale)), (px + int(4 * scale), py - int(20 * scale)), (185, 195, 210), max(2, int(3 * scale)))


def draw_backdrop(W: int, H: int, theme: str, t_local: float, cam: Camera) -> np.ndarray:
    """Render richly detailed, camera-aware custom Beatles scene backgrounds."""
    z = cam.zoom * (W / 1280.0)

    def w2s(wx: float, wy: float) -> Tuple[int, int]:
        sx, sy, _ = cam.world_to_screen(wx, wy, 1.0, W, H)
        return int(round(sx)), int(round(sy))

    if theme in ("ed_sullivan", "sgt_pepper", "pepperland", "abbey_road") and abs(cam.zoom - 1.0) < 0.05 and abs(cam.cx - 640) < 20:
        canvas = bal.draw_stage_background(W, H, theme=theme, phase=t_local * 0.22)
    else:
        canvas = np.zeros((H, W, 3), dtype=np.uint8)

    if theme == "title_kaleidoscope":
        canvas[:] = (42, 26, 66)
        cx, cy = w2s(640, 340)
        max_r = int(max(W, H) * 1.4)
        cols = [(55, 205, 248), (110, 95, 245), (185, 230, 95), (240, 155, 70), (225, 105, 185)]
        for i in range(18):
            a0 = math.radians(i * 20.0 + t_local * 26.0)
            a1 = math.radians((i + 1) * 20.0 + t_local * 26.0)
            pts = np.array([[cx, cy], [int(cx + math.cos(a0) * max_r), int(cy + math.sin(a0) * max_r)], [int(cx + math.cos(a1) * max_r), int(cy + math.sin(a1) * max_r)]])
            cv2.fillPoly(canvas, [pts], cols[i % len(cols)], cv2.LINE_AA)
        for vx, vy in ((160, 150), (1120, 160), (210, 560), (1080, 540)):
            px, py = w2s(vx, vy + 14 * math.sin(t_local * 2.5 + vx))
            r = max(12, int(42 * z))
            cv2.circle(canvas, (px, py), r, (24, 22, 26), -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), int(r * 0.68), (58, 56, 62), 1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), int(r * 0.34), (60, 195, 245), -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), max(2, int(r * 0.09)), (242, 242, 246), -1, cv2.LINE_AA)

    elif theme == "hamburg":
        canvas[:] = (36, 26, 44)
        fy = w2s(0, 610)[1]
        for row in range(0, max(1, fy), int(38 * max(0.5, z))):
            cv2.line(canvas, (0, row), (W, row), (52, 38, 58), 2)
        nx, ny = w2s(640, 175)
        nw, nh = int(280 * z), int(58 * z)
        cv2.rectangle(canvas, (nx - nw, ny - nh), (nx + nw, ny + nh), (24, 18, 28), -1)
        cv2.rectangle(canvas, (nx - nw, ny - nh), (nx + nw, ny + nh), (80, 165, 250), max(2, int(4 * z)))
        if z > 0.4:
            cv2.putText(canvas, "HAMBURG - KAISERKELLER", (nx - int(225 * z), ny + int(16 * z)), cv2.FONT_HERSHEY_DUPLEX, 0.92 * z, (95, 235, 255), max(1, int(2 * z)), cv2.LINE_AA)
        bx, by = w2s(640 + 55 * math.sin(t_local * 2.4), 220)
        ov = canvas.copy()
        cv2.fillPoly(ov, [np.array([[bx, by], [bx - int(340 * z), fy], [bx + int(340 * z), fy]])], (120, 215, 255), cv2.LINE_AA)
        cv2.addWeighted(ov, 0.14, canvas, 0.86, 0.0, canvas)
        cv2.line(canvas, (w2s(640, 0)[0], 0), (bx, by), (22, 20, 24), max(2, int(3 * z)))
        cv2.circle(canvas, (bx, by), max(4, int(14 * z)), (155, 242, 255), -1, cv2.LINE_AA)
        cv2.rectangle(canvas, (0, fy), (W, H), (58, 46, 42), -1)
        cv2.line(canvas, (0, fy), (W, fy), (20, 18, 22), 3)

    elif theme == "cavern":
        canvas[:] = (34, 38, 68)
        fy = w2s(0, 610)[1]
        for ax in (210, 640, 1070):
            cx_a, cy_a = w2s(ax, 340)
            rx, ry = max(20, int(185 * z)), max(20, int(280 * z))
            cv2.ellipse(canvas, (cx_a, cy_a), (rx, ry), 0, 180, 360, (48, 56, 108), -1, cv2.LINE_AA)
            cv2.ellipse(canvas, (cx_a, cy_a), (rx, ry), 0, 180, 360, (22, 20, 28), max(2, int(4 * z)), cv2.LINE_AA)
            cv2.rectangle(canvas, (cx_a - rx, cy_a), (cx_a + rx, fy), (48, 56, 108), -1)
        for sx, col in ((320, (185, 225, 250)), (960, (120, 195, 250))):
            px, _ = w2s(sx, 20)
            dx = int(160 * math.sin(t_local * 1.8 + sx) * z)
            ov = canvas.copy()
            cv2.fillPoly(ov, [np.array([[px, 0], [px - int(140 * z) + dx, fy], [px + int(140 * z) + dx, fy]])], col, cv2.LINE_AA)
            cv2.addWeighted(ov, 0.14, canvas, 0.86, 0.0, canvas)
        cv2.rectangle(canvas, (0, fy), (W, H), (62, 54, 52), -1)

    elif theme == "airport":
        y_norm = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
        top, bot = np.array([235, 182, 115]), np.array([248, 224, 185])
        canvas = np.repeat(np.clip((1.0 - y_norm) * top + y_norm * bot, 0, 255).astype(np.uint8)[:, None, :], W, axis=1)
        fy = w2s(0, 600)[1]
        for cx_w, cy_w in ((280, 110), (880, 130)):
            px, py = w2s(cx_w, cy_w)
            cv2.ellipse(canvas, (px, py), (max(20, int(110 * z)), max(10, int(35 * z))), 0, 0, 360, (250, 250, 252), -1, cv2.LINE_AA)
        t0, t1 = w2s(760, 230), w2s(1340, 600)
        cv2.rectangle(canvas, t0, t1, (195, 188, 178), -1)
        cv2.rectangle(canvas, t0, t1, (24, 22, 26), 2)
        cv2.rectangle(canvas, w2s(790, 265), w2s(1280, 355), (215, 235, 245), -1)
        pts_tail = np.array([w2s(-40, 340), w2s(55, 135), w2s(155, 135), w2s(125, 340)], dtype=np.int32)
        cv2.fillPoly(canvas, [pts_tail], (238, 240, 246), cv2.LINE_AA)
        cv2.polylines(canvas, [pts_tail], True, (24, 24, 30), max(2, int(2.5 * z)), cv2.LINE_AA)
        cv2.ellipse(canvas, w2s(340, 325), (max(20, int(340 * z)), max(10, int(68 * z))), 0, 0, 360, (242, 244, 248), -1, cv2.LINE_AA)
        cv2.ellipse(canvas, w2s(340, 325), (max(20, int(340 * z)), max(10, int(68 * z))), 0, 0, 360, (24, 24, 30), max(1, int(2 * z)), cv2.LINE_AA)
        cv2.line(canvas, w2s(45, 325), w2s(650, 325), (185, 115, 45), max(3, int(9 * z)))
        cv2.rectangle(canvas, (0, fy), (W, H), (108, 104, 108), -1)
        cv2.line(canvas, (0, fy), (W, fy), (24, 24, 28), 3)
        for fx_w in range(60, 1240, 62):
            bob = 12.0 * abs(math.sin(t_local * 8.0 + fx_w))
            fx, fy_c = w2s(fx_w, 585 - bob)
            cv2.circle(canvas, (fx, fy_c - int(22 * z)), max(4, int(13 * z)), (48, 46, 56), -1, cv2.LINE_AA)
            cv2.line(canvas, (fx, fy_c - int(10 * z)), (fx - int(16 * z), fy_c - int(32 * z)), (48, 46, 56), max(2, int(4 * z)), cv2.LINE_AA)
            cv2.line(canvas, (fx, fy_c - int(10 * z)), (fx + int(16 * z), fy_c - int(32 * z)), (48, 46, 56), max(2, int(4 * z)), cv2.LINE_AA)
        for k in range(5):
            if math.sin(t_local * 9.0 + k * 2.1) > 0.72:
                fx, fy_p = w2s(180 + k * 230, 515 + (k % 2) * 35)
                cv2.circle(canvas, (fx, fy_p), max(4, int(42 * z)), (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas, (fx, fy_p), max(6, int(68 * z)), (210, 248, 255), 3, cv2.LINE_AA)

    elif theme == "ed_sullivan":
        canvas[:] = (52, 42, 46)
        fy = w2s(0, 600)[1]
        for sx in range(80, 1250, 160):
            px = w2s(sx, 0)[0]
            cv2.line(canvas, (px, 0), (px, fy), (85, 72, 78), max(2, int(6 * z)))
        for sx in (320, 640, 960):
            px, _ = w2s(sx, 0)
            ov = canvas.copy()
            cv2.fillPoly(ov, [np.array([[px, 0], [px - int(180 * z), fy], [px + int(180 * z), fy]])], (215, 228, 248), cv2.LINE_AA)
            cv2.addWeighted(ov, 0.16, canvas, 0.84, 0.0, canvas)
        cv2.rectangle(canvas, (0, fy), (W, H), (78, 76, 86), -1)
        cv2.line(canvas, (0, fy), (W, fy), (22, 20, 24), 3)

    elif theme == "shea_stadium":
        canvas[:] = (56, 36, 32)
        fy = w2s(0, 600)[1]
        by = w2s(0, 390)[1]
        cv2.rectangle(canvas, (0, by), (W, fy), (54, 92, 62), -1)
        for row in range(by, fy, max(12, int(24 * z))):
            cv2.line(canvas, (0, row), (W, row), (42, 74, 48), 2)
        fan_cols = [(75, 205, 245), (225, 145, 235), (240, 185, 95), (95, 225, 145), (242, 242, 248)]
        for row_i, ry_w in enumerate(range(412, 585, 36)):
            for col_i, fx_w in enumerate(range(40, 1260, 42)):
                bob = 5.0 * abs(math.sin(t_local * 7.5 + fx_w + row_i))
                fx, fyp = w2s(fx_w + (row_i % 2) * 18, ry_w - bob)
                cv2.circle(canvas, (fx, fyp), max(2, int(7 * z)), fan_cols[(row_i + col_i) % len(fan_cols)], -1, cv2.LINE_AA)
                if ((row_i * 7 + col_i * 13) % 19 == 0) and math.sin(t_local * 11.0 + col_i) > 0.85:
                    cv2.circle(canvas, (fx, fyp - int(6 * z)), max(4, int(14 * z)), (255, 255, 255), -1, cv2.LINE_AA)
        for tx_w in (220, 1060):
            tx, ty = w2s(tx_w, 120)
            cv2.rectangle(canvas, (tx - int(48 * z), ty - int(28 * z)), (tx + int(48 * z), ty + int(28 * z)), (235, 245, 255), -1)
            cv2.line(canvas, (tx, ty + int(28 * z)), (tx, fy), (90, 90, 105), max(3, int(6 * z)))
        cv2.rectangle(canvas, (0, fy), (W, H), (48, 128, 56), -1)
        sx0, sy0 = w2s(140, 560)
        sx1, sy1 = w2s(1140, 635)
        cv2.rectangle(canvas, (sx0, sy0), (sx1, sy1), (78, 72, 82), -1)
        cv2.rectangle(canvas, (sx0, sy0), (sx1, sy1), (20, 18, 22), 3)

    elif theme == "studio_1966":
        canvas[:] = (212, 224, 232)
        fy = w2s(0, 600)[1]
        for xw in range(60, 1260, 90):
            px = w2s(xw, 0)[0]
            cv2.line(canvas, (px, 0), (px, fy), (185, 198, 208), 2)
        mx, my = w2s(640, 270)
        mw, mh = int(190 * z), int(125 * z)
        cv2.rectangle(canvas, (mx - mw, my - mh), (mx + mw, my + mh), (66, 70, 78), -1)
        cv2.rectangle(canvas, (mx - mw, my - mh), (mx + mw, my + mh), (22, 22, 28), 3)
        for rx_off in (-90, 90):
            rcx, rcy = mx + int(rx_off * z), my - int(28 * z)
            rr = max(12, int(62 * z))
            cv2.circle(canvas, (rcx, rcy), rr, (195, 202, 212), -1, cv2.LINE_AA)
            cv2.circle(canvas, (rcx, rcy), rr, (22, 22, 26), 2, cv2.LINE_AA)
            for spoke in range(3):
                ang = t_local * (-4.5 if rx_off < 0 else -4.2) + spoke * 2.094
                cv2.line(canvas, (rcx, rcy), (int(rcx + math.cos(ang) * rr * 0.85), int(rcy + math.sin(ang) * rr * 0.85)), (38, 38, 44), max(2, int(4 * z)))
        pts_wave = []
        for i in range(40):
            wx_l = 470 + i * 8.5
            wy_l = 355 + 16 * math.sin(t_local * 11.0 + i * 0.55) * math.cos(t_local * 3.5 + i * 0.2)
            pts_wave.append(w2s(wx_l, wy_l))
        cv2.polylines(canvas, [np.array(pts_wave, dtype=np.int32)], False, (75, 235, 130), max(2, int(3 * z)), cv2.LINE_AA)
        cv2.rectangle(canvas, (0, fy), (W, H), (112, 92, 74), -1)

    elif theme == "sgt_pepper":
        canvas[:] = (195, 232, 248)
        cx, cy = w2s(640, 380)
        max_r = int(max(W, H) * 1.4)
        ray_colors = [(70, 215, 250), (120, 145, 248), (190, 235, 165), (235, 195, 125)]
        for i in range(16):
            a0 = math.radians(i * 22.5 + t_local * 14.0)
            a1 = math.radians((i + 1) * 22.5 + t_local * 14.0)
            pts = np.array([[cx, cy], [int(cx + math.cos(a0) * max_r), int(cy + math.sin(a0) * max_r)], [int(cx + math.cos(a1) * max_r), int(cy + math.sin(a1) * max_r)]])
            cv2.fillPoly(canvas, [pts], ray_colors[i % len(ray_colors)], cv2.LINE_AA)
        fy = w2s(0, 600)[1]
        cv2.rectangle(canvas, (0, fy), (W, H), (55, 165, 105), -1)
        cv2.line(canvas, (0, fy), (W, fy), (24, 22, 24), 3)

    elif theme == "walrus":
        canvas[:] = (155, 72, 165)
        cx, cy = w2s(640, 360)
        for r in range(18, 0, -1):
            col = (int(125 + 115 * math.sin(r * 0.6 + t_local * 3.0)), int(105 + 115 * math.cos(r * 0.5 - t_local * 2.5)), 235)
            cv2.circle(canvas, (cx, cy), max(8, int(r * 52 * z)), col, max(3, int(14 * z)), cv2.LINE_AA)
        ex, ey = w2s(240, 190 + 18 * math.sin(t_local * 2.1))
        cv2.ellipse(canvas, (ex, ey), (int(64 * z), int(46 * z)), 15, 0, 360, (248, 248, 252), -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (ex, ey), (int(64 * z), int(46 * z)), 15, 0, 360, (20, 20, 24), 2, cv2.LINE_AA)
        cv2.circle(canvas, (ex, ey), max(6, int(22 * z)), (45, 205, 250), -1, cv2.LINE_AA)
        fy = w2s(0, 610)[1]
        cv2.rectangle(canvas, (0, fy), (W, H), (75, 58, 125), -1)

    elif theme == "india":
        y_norm = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
        top, bot = np.array([185, 115, 85]), np.array([150, 215, 252])
        canvas = np.repeat(np.clip((1.0 - y_norm) * top + y_norm * bot, 0, 255).astype(np.uint8)[:, None, :], W, axis=1)
        sx, sy = w2s(640, 290)
        cv2.circle(canvas, (sx, sy), max(20, int(105 * z)), (95, 215, 255), -1, cv2.LINE_AA)
        fy = w2s(0, 600)[1]
        peaks = [w2s(-100, 600), w2s(180, 320), w2s(420, 520), w2s(660, 260), w2s(920, 510), w2s(1140, 330), w2s(1420, 600)]
        cv2.fillPoly(canvas, [np.array(peaks, dtype=np.int32)], (145, 112, 98), cv2.LINE_AA)
        cv2.polylines(canvas, [np.array(peaks, dtype=np.int32)], True, (24, 22, 26), 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (0, fy), (W, H), (88, 155, 108), -1)
        for dt_p in (0.08, 0.16, 0.24):
            tx_f, ty_f = w2s(965 + 42 * math.cos((t_local - dt_p) * 7.5), 305 + 26 * math.sin((t_local - dt_p) * 11.0))
            cv2.circle(canvas, (tx_f, ty_f), max(1, int(2.5 * z)), (40, 38, 44), -1, cv2.LINE_AA)
        fl_x, fl_y = w2s(965 + 42 * math.cos(t_local * 7.5), 305 + 26 * math.sin(t_local * 11.0))
        cv2.circle(canvas, (fl_x, fl_y), max(3, int(6 * z)), (24, 24, 28), -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (fl_x - int(6 * z), fl_y - int(5 * z)), (max(2, int(6 * z)), max(1, int(3 * z))), -30, 0, 360, (245, 245, 252), -1)

    elif theme == "pepperland":
        y_norm = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
        top, bot = np.array([250, 205, 130]), np.array([245, 238, 195])
        canvas = np.repeat(np.clip((1.0 - y_norm) * top + y_norm * bot, 0, 255).astype(np.uint8)[:, None, :], W, axis=1)
        for hx, hy, rx, ry, col in ((256, 610, 570, 180, (145, 215, 115)), (1000, 630, 640, 200, (95, 195, 165)), (640, 690, 900, 160, (70, 175, 85))):
            px, py = w2s(hx, hy)
            cv2.ellipse(canvas, (px, py), (max(20, int(rx * z)), max(15, int(ry * z))), 0, 0, 360, col, -1, cv2.LINE_AA)
            cv2.ellipse(canvas, (px, py), (max(20, int(rx * z)), max(15, int(ry * z))), 0, 180, 360, (24, 22, 24), 2, cv2.LINE_AA)
        sub_wx = ((t_local * 75.0) % 1560.0) - 140.0
        sub_wy = 195.0 + 14.0 * math.sin(t_local * 2.2)
        sx, sy = w2s(sub_wx, sub_wy)
        cv2.ellipse(canvas, (sx, sy), (max(10, int(92 * z)), max(6, int(38 * z))), 0, 0, 360, (48, 218, 252), -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (sx, sy), (max(10, int(92 * z)), max(6, int(38 * z))), 0, 0, 360, (20, 20, 24), max(1, int(2.5 * z)), cv2.LINE_AA)
        cv2.rectangle(canvas, (sx - int(22 * z), sy - int(66 * z)), (sx + int(22 * z), sy - int(32 * z)), (48, 218, 252), -1)
        cv2.rectangle(canvas, (sx - int(22 * z), sy - int(66 * z)), (sx + int(22 * z), sy - int(32 * z)), (20, 20, 24), max(1, int(2 * z)))
        cv2.line(canvas, (sx, sy - int(66 * z)), (sx, sy - int(92 * z)), (20, 20, 24), max(2, int(4 * z)))
        cv2.line(canvas, (sx, sy - int(92 * z)), (sx + int(16 * z), sy - int(92 * z)), (20, 20, 24), max(2, int(4 * z)))
        for px_o in (-42, 0, 42):
            cv2.circle(canvas, (sx + int(px_o * z), sy), max(3, int(11 * z)), (240, 215, 125), -1, cv2.LINE_AA)
            cv2.circle(canvas, (sx + int(px_o * z), sy), max(3, int(11 * z)), (20, 20, 24), max(1, int(2 * z)), cv2.LINE_AA)

    elif theme == "abbey_road":
        canvas[:] = (228, 216, 198)
        fy = w2s(0, 490)[1]
        for tx_w in (160, 420, 880, 1140):
            tx, ty = w2s(tx_w, 360)
            cv2.rectangle(canvas, (tx - int(14 * z), ty), (tx + int(14 * z), fy), (65, 78, 102), -1)
            cv2.circle(canvas, (tx, ty - int(35 * z)), max(12, int(78 * z)), (68, 145, 74), -1, cv2.LINE_AA)
            cv2.circle(canvas, (tx, ty - int(35 * z)), max(12, int(78 * z)), (24, 24, 26), 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (0, fy), (W, H), (96, 92, 90), -1)
        cv2.line(canvas, (0, fy), (W, fy), (28, 28, 30), 3)
        vx, vy = w2s(105, 488)
        cv2.ellipse(canvas, (vx, vy - int(22 * z)), (max(12, int(62 * z)), max(8, int(34 * z))), 0, 180, 360, (240, 242, 244), -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (vx, vy - int(22 * z)), (max(12, int(62 * z)), max(8, int(34 * z))), 0, 180, 360, (24, 24, 28), max(1, int(2 * z)), cv2.LINE_AA)
        cv2.rectangle(canvas, (vx - int(66 * z), vy - int(24 * z)), (vx + int(66 * z), vy), (235, 238, 240), -1)
        cv2.rectangle(canvas, (vx - int(66 * z), vy - int(24 * z)), (vx + int(66 * z), vy), (24, 24, 28), max(1, int(2 * z)))
        for wx_c in (-42, 42):
            cv2.circle(canvas, (vx + int(wx_c * z), vy), max(4, int(13 * z)), (28, 28, 32), -1, cv2.LINE_AA)
        for i in range(6):
            wx0 = 150 + i * 185
            pts = np.array([
                w2s(wx0, 505), w2s(wx0 + 110, 505),
                w2s(wx0 + 75, 700), w2s(wx0 - 50, 700),
            ], dtype=np.int32)
            cv2.fillPoly(canvas, [pts], (242, 244, 246), cv2.LINE_AA)

    elif theme == "rooftop":
        y_norm = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
        top, bot = np.array([185, 182, 182]), np.array([224, 218, 214])
        canvas = np.repeat(np.clip((1.0 - y_norm) * top + y_norm * bot, 0, 255).astype(np.uint8)[:, None, :], W, axis=1)
        for cx_w, cy_w in ((240, 120), (720, 95), (1100, 145)):
            px, py = w2s(((cx_w + t_local * 14.0) % 1480.0) - 100.0, cy_w)
            cv2.ellipse(canvas, (px, py), (max(20, int(115 * z)), max(10, int(38 * z))), 0, 0, 360, (238, 236, 236), -1, cv2.LINE_AA)
        bx, by = w2s(1090, 440)
        cv2.rectangle(canvas, (bx - int(28 * z), by - int(250 * z)), (bx + int(28 * z), by), (145, 142, 146), -1)
        cv2.fillPoly(canvas, [np.array([[bx - int(30 * z), by - int(250 * z)], [bx, by - int(325 * z)], [bx + int(30 * z), by - int(250 * z)]])], (125, 122, 128), cv2.LINE_AA)
        cv2.circle(canvas, (bx, by - int(210 * z)), max(4, int(18 * z)), (238, 234, 210), -1, cv2.LINE_AA)
        par_y = w2s(0, 510)[1]
        fy = w2s(0, 610)[1]
        for ch_x in (140, 310, 930):
            cx_c, cy_c = w2s(ch_x, 510)
            cv2.rectangle(canvas, (cx_c - int(32 * z), cy_c - int(72 * z)), (cx_c + int(32 * z), cy_c), (92, 92, 118), -1)
            cv2.rectangle(canvas, (cx_c - int(32 * z), cy_c - int(72 * z)), (cx_c + int(32 * z), cy_c), (24, 22, 26), 2)
            for pot in (-14, 14):
                cv2.rectangle(canvas, (cx_c + int((pot - 7) * z), cy_c - int(96 * z)), (cx_c + int((pot + 7) * z), cy_c - int(72 * z)), (86, 98, 132), -1)
        cv2.rectangle(canvas, (0, par_y), (W, fy), (86, 84, 108), -1)
        cv2.line(canvas, (0, par_y), (W, par_y), (22, 20, 24), 3)
        cv2.rectangle(canvas, (0, fy), (W, H), (104, 102, 106), -1)
        cv2.line(canvas, (0, fy), (W, fy), (22, 20, 24), 3)
        for w_idx in range(4):
            wy = 190 + w_idx * 85
            wx = ((t_local * 380.0 + w_idx * 340.0) % 1500.0) - 100.0
            p0, p1 = w2s(wx, wy), w2s(wx + 95, wy - 6)
            cv2.line(canvas, p0, p1, (242, 244, 248), max(1, int(2 * z)), cv2.LINE_AA)

    elif theme == "savile_street":
        canvas[:] = (196, 194, 198)
        fy = w2s(0, 615)[1]
        for bx_w, col in ((160, (110, 108, 138)), (500, (128, 126, 132)), (880, (98, 104, 132)), (1180, (132, 126, 122))):
            p0 = w2s(bx_w - 170, 90)
            p1 = w2s(bx_w + 170, 615)
            cv2.rectangle(canvas, p0, p1, col, -1)
            cv2.rectangle(canvas, p0, p1, (22, 22, 26), 2)
        bus_wx = ((t_local * 110.0) % 1650.0) - 220.0
        bx, by = w2s(bus_wx, 560)
        cv2.rectangle(canvas, (bx - int(110 * z), by - int(125 * z)), (bx + int(110 * z), by), (44, 48, 212), -1)
        cv2.rectangle(canvas, (bx - int(110 * z), by - int(125 * z)), (bx + int(110 * z), by), (20, 20, 24), 2)
        for wy_r in (-105, -58):
            for wx_c in range(-85, 95, 42):
                cv2.rectangle(canvas, (bx + int(wx_c * z), by + int(wy_r * z)), (bx + int((wx_c + 28) * z), by + int((wy_r + 32) * z)), (225, 236, 245), -1)
        for wheel_x in (-68, 68):
            cv2.circle(canvas, (bx + int(wheel_x * z), by), max(4, int(20 * z)), (28, 28, 32), -1, cv2.LINE_AA)
        cv2.rectangle(canvas, (0, fy), (W, H), (88, 86, 90), -1)
        for ni in range(6):
            nx_w = 180 + ni * 195 + 22 * math.sin(t_local * 3.0 + ni)
            ny_w = ((t_local * 140.0 + ni * 110.0) % 520.0) + 20.0
            npx, npy = w2s(nx_w, ny_w)
            cv2.circle(canvas, (npx, npy), max(3, int(8 * z)), (45, 205, 248), -1, cv2.LINE_AA)
            cv2.line(canvas, (npx + int(6 * z), npy), (npx + int(6 * z), npy - int(22 * z)), (22, 22, 26), max(2, int(3 * z)))

    else:
        canvas = bal.draw_stage_background(W, H, theme="ed_sullivan", phase=t_local * 0.2)

    return canvas


def draw_pedestrian_crowd(canvas: np.ndarray, t_local: float, cam: Camera, W: int, H: int) -> None:
    """Draw animated cartoon London office workers & fans down on Savile Row looking up!"""
    folks = [
        (230, (68, 66, 76), True),
        (460, (195, 115, 235), False),
        (740, (75, 145, 95), False),
        (980, (55, 58, 68), True),
    ]
    for wx, coat, grumpy in folks:
        bob = 8.0 * abs(math.sin(t_local * 6.0 + wx)) if not grumpy else 2.0 * math.sin(t_local * 10.0 + wx)
        sx, sy, sc = cam.world_to_screen(wx, 618 - bob, 0.78, W, H)
        if sx < -120 or sx > W + 120:
            continue
        prof = bal.BEATLE_PROFILES["paul" if not grumpy else "ringo"]
        out = bal.OutfitSpec(
            style="ped", outline=(20, 18, 24), outline_thick=2.2,
            cel_shadow=True, pop_eye_accent=False, hair_shag=0.85,
            jacket=coat, jacket_style="mod_suit", jacket_trim=bal._shade_color(coat, 0.75),
            shirt=(235, 238, 244), neck_style="tie", pants=(44, 44, 52),
            facial_hair="neat" if grumpy else "none",
        )
        pose = bal.BeatlePose(
            head_tilt=-12.0,
            left_shoulder_angle=125.0 if not grumpy else 45.0, left_elbow_angle=25.0 if not grumpy else -85.0,
            left_hand_pose="wave" if not grumpy else "fist",
            right_shoulder_angle=125.0 if not grumpy else 45.0, right_elbow_angle=25.0 if not grumpy else -85.0,
            right_hand_pose="peace" if not grumpy else "fist",
        )
        expr = bal.FaceExpression(
            eye_open_left=1.1, eye_open_right=1.1, gaze_y=-0.9,
            eyebrow_left=-0.7 if grumpy else 0.7, eyebrow_right=-0.7 if grumpy else 0.7,
            mouth_open=0.75, mouth_smile=-0.6 if grumpy else 0.85,
            mouth_shape="o_sing" if grumpy else "wide_sing",
        )
        rend = bal._BeatleRenderer(prof, out)
        x0, y0 = max(0, int(sx - 180 * sc)), max(0, int(sy - 360 * sc))
        x1, y1 = min(W, int(sx + 180 * sc)), min(H, int(sy + 90 * sc))
        if x1 > x0 and y1 > y0:
            rend._render_direct(canvas[y0:y1, x0:x1], sx - x0, sy - y0, sc, pose, expr, False, "bottom")


# =============================================================================
# 4. OVERLAYS: ERA BADGE, YOUTUBE BOTTOM CAPTIONS & COMIC GRAPHICS
# =============================================================================

SPEAKER_COLORS = {
    "NARRATOR": (60, 210, 250),
    "JOHN":     (115, 225, 130),
    "PAUL":     (250, 195, 95),
    "GEORGE":   (125, 165, 250),
    "RINGO":    (240, 145, 235),
    "BOBBY":    (95, 115, 252),
    "MAL":      (220, 220, 230),
}


def draw_era_badge(canvas: np.ndarray, label: str) -> None:
    H, W = canvas.shape[:2]
    s = W / 1280.0
    font = cv2.FONT_HERSHEY_DUPLEX
    fscale = 0.62 * s
    thick = max(1, int(round(1.6 * s)))
    (tw, th), _ = cv2.getTextSize(label, font, fscale, thick)
    x0, y0 = int(22 * s), int(18 * s)
    x1, y1 = x0 + tw + int(28 * s), y0 + th + int(18 * s)
    ov = canvas.copy()
    cv2.rectangle(ov, (x0, y0), (x1, y1), (18, 18, 24), -1)
    cv2.addWeighted(ov, 0.76, canvas, 0.24, 0.0, canvas)
    cv2.rectangle(canvas, (x0, y0), (x0 + int(6 * s), y1), (55, 205, 250), -1)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (55, 205, 250), max(1, int(1.5 * s)))
    cv2.putText(canvas, label, (x0 + int(16 * s), y1 - int(9 * s)), font, fscale, (248, 248, 250), thick, cv2.LINE_AA)


def _wrap_text(text: str, font: int, fscale: float, thick: int, max_w: int) -> List[str]:
    words = text.split()
    lines: List[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if cv2.getTextSize(cand, font, fscale, thick)[0][0] <= max_w or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def draw_bottom_caption(canvas: np.ndarray, speaker: str, text: str, progress: float = 1.0) -> None:
    """Draw YouTube-ready rounded translucent bottom subtitle pill with speaker badge."""
    if not text.strip():
        return
    H, W = canvas.shape[:2]
    s = W / 1280.0
    font = cv2.FONT_HERSHEY_DUPLEX
    fscale = 0.72 * s
    thick = max(1, int(round(1.8 * s)))
    max_text_w = int(W * 0.78)
    lines = _wrap_text(text, font, fscale, thick, max_text_w)
    line_h = int(32 * s)

    badge_txt = f"[{speaker}]"
    bfscale = 0.56 * s
    (btw, _), _ = cv2.getTextSize(badge_txt, font, bfscale, thick)
    text_widths = [cv2.getTextSize(ln, font, fscale, thick)[0][0] for ln in lines]
    box_w = max(max(text_widths) + int(44 * s), btw + int(60 * s))
    box_h = len(lines) * line_h + int(38 * s)

    bx0 = (W - box_w) // 2
    by1 = H - int(18 * s)
    by0 = by1 - box_h
    bx1 = bx0 + box_w

    ov = canvas.copy()
    cv2.rectangle(ov, (bx0, by0), (bx1, by1), (14, 14, 20), -1)
    cv2.addWeighted(ov, 0.80, canvas, 0.20, 0.0, canvas)
    sp_col = SPEAKER_COLORS.get(speaker, (60, 210, 250))
    cv2.rectangle(canvas, (bx0, by0), (bx1, by1), sp_col, max(1, int(2 * s)))

    px0, py0 = bx0 + int(14 * s), by0 - int(12 * s)
    px1, py1 = px0 + btw + int(16 * s), by0 + int(14 * s)
    cv2.rectangle(canvas, (px0, py0), (px1, py1), sp_col, -1)
    cv2.rectangle(canvas, (px0, py0), (px1, py1), (16, 16, 20), max(1, int(1.5 * s)))
    cv2.putText(canvas, badge_txt, (px0 + int(8 * s), py1 - int(6 * s)), font, bfscale, (18, 18, 22), max(1, int(round(1.4 * s))), cv2.LINE_AA)

    prog_w = int((box_w - 8) * bal._clamp(progress, 0.0, 1.0))
    if prog_w > 2:
        cv2.line(canvas, (bx0 + 4, by1 - 3), (bx0 + 4 + prog_w, by1 - 3), sp_col, max(2, int(2.5 * s)))

    y_cur = by0 + int(34 * s)
    for ln in lines:
        tw = cv2.getTextSize(ln, font, fscale, thick)[0][0]
        tx = (W - tw) // 2
        cv2.putText(canvas, ln, (tx + 2, y_cur + 2), font, fscale, (10, 10, 14), thick + 2, cv2.LINE_AA)
        cv2.putText(canvas, ln, (tx, y_cur), font, fscale, (250, 250, 252), thick, cv2.LINE_AA)
        y_cur += line_h


def draw_big_title_overlay(canvas: np.ndarray, title: str, subtitle: str, alpha: float = 1.0) -> None:
    if alpha <= 0.02:
        return
    H, W = canvas.shape[:2]
    s = W / 1280.0
    ov = canvas.copy()
    cv2.rectangle(ov, (int(90 * s), int(85 * s)), (int(1190 * s), int(255 * s)), (18, 16, 26), -1)
    cv2.addWeighted(ov, 0.82 * alpha, canvas, 1.0 - 0.82 * alpha, 0.0, canvas)
    cv2.rectangle(canvas, (int(90 * s), int(85 * s)), (int(1190 * s), int(255 * s)), (60, 215, 252), max(2, int(4 * s)))
    font = cv2.FONT_HERSHEY_DUPLEX
    for txt, fy, fs, col in [
        (title, int(162 * s), 1.38 * s, (60, 218, 252)),
        (subtitle, int(222 * s), 0.72 * s, (245, 245, 250)),
    ]:
        tw = cv2.getTextSize(txt, font, fs, max(1, int(2.5 * s)))[0][0]
        tx = (W - tw) // 2
        cv2.putText(canvas, txt, (tx + 3, fy + 3), font, fs, (10, 10, 14), max(2, int(4 * s)), cv2.LINE_AA)
        cv2.putText(canvas, txt, (tx, fy), font, fs, col, max(1, int(2.2 * s)), cv2.LINE_AA)


# =============================================================================
# 5. CUSTOM BEATLES-ERA SYNTHESIZER & SFX ENGINE (BUILT ON `synth.py`)
# =============================================================================

def build_beatles_synths() -> Dict[str, synth.Voice]:
    base = synth.build_instruments()

    ric_12 = synth.Voice(
        name="rickenbacker_12",
        pipeline=(
            (
                synth.WaveguideString(pluck_pos=0.20, brightness=1.18, t60_base=2.8, dispersion=-0.03, pick_transient=0.055, octave=0) * 0.72
                + synth.WaveguideString(pluck_pos=0.18, brightness=1.25, t60_base=2.2, dispersion=0.02, pick_transient=0.02, octave=1) * 0.44
            )
            >> synth.ModalResonatorBank(modes=[(140.0, 4.5, 0.35), (420.0, 5.5, 0.30), (1650.0, 4.0, 0.25)], dry_gain=0.70)
            >> synth.SvfFilter(cutoff=5200.0, q=1.1, mode="lp")
            >> synth.Saturator(drive=1.45, bias=0.04)
            >> synth.StereoChorus(rate=0.45, depth_ms=1.8, mix=0.22)
        ),
        tail_sec=1.05,
        bus_fx=synth.FdnReverb(rt60=1.20, damp_hz=4800.0, mix=0.22, predelay_ms=10.0),
        target_rms=0.15,
    )

    hofner_bass = synth.Voice(
        name="hofner_bass",
        pipeline=(
            synth.WaveguideString(pluck_pos=0.28, brightness=0.68, t60_base=2.5, dispersion=-0.03, pick_transient=0.04, octave=-2)
            >> synth.ModalResonatorBank(modes=[(88.0, 3.8, 0.50), (195.0, 4.2, 0.34), (580.0, 3.0, 0.14)], dry_gain=0.76)
            >> synth.SvfFilter(cutoff=1350.0, q=0.95, mode="lp")
            >> synth.Saturator(drive=1.65, bias=0.06)
            >> synth.StereoSpread(delay_ms=4.0, width=0.15)
        ),
        tail_sec=0.38,
        bus_fx=synth.FdnReverb(rt60=0.80, damp_hz=2400.0, mix=0.10, predelay_ms=8.0),
        target_rms=0.19,
    )

    org_vib = synth.lfo(rate=5.8, depth=5.5, delay=0.08, fade=0.15)
    vox_organ = synth.Voice(
        name="vox_organ",
        pipeline=(
            (
                synth.PolyBlepOsc("pulse", pw=0.38, pitch_mod_cents=org_vib, gain=0.48, salt=31)
                + synth.PolyBlepOsc("saw", octave=1, detune_cents=2.5, pitch_mod_cents=org_vib, gain=0.28, salt=32)
                + synth.PolyBlepOsc("tri", octave=-1, pitch_mod_cents=org_vib, gain=0.36, salt=33)
            )
            >> synth.ZdfLadderFilter(cutoff=2800.0, resonance=0.35, drive=1.4, passband_comp=0.4)
            >> synth.Saturator(drive=1.5, bias=0.05)
            >> synth.AmpEnv(synth.adsr(a=0.008, d=0.06, s=0.88, r=0.09))
            >> synth.StereoChorus(rate=5.6, depth_ms=2.2, mix=0.38)
        ),
        tail_sec=0.14,
        bus_fx=synth.FdnReverb(rt60=1.35, damp_hz=4200.0, mix=0.22, predelay_ms=10.0),
        target_rms=0.14,
    )

    sitar_twang = synth.Voice(
        name="sitar_twang",
        pipeline=(
            synth.WaveguideString(pluck_pos=0.11, brightness=1.32, t60_base=3.2, dispersion=0.16, loop_fold=0.055, pick_transient=0.05)
            >> synth.Wavefolder(drive=1.35, stages=1, symmetry=0.14)
            >> synth.ModalResonatorBank(modes=[(260.0, 8.5, 0.38), (640.0, 12.0, 0.34), (1520.0, 14.0, 0.24)], dry_gain=0.68)
            >> synth.BiquadEQ(6200.0, kind="low", order=2)
            >> synth.StereoChorus(rate=0.6, depth_ms=2.2, mix=0.28)
        ),
        tail_sec=1.30,
        bus_fx=synth.FdnReverb(rt60=2.1, damp_hz=5200.0, mix=0.30, predelay_ms=16.0),
        target_rms=0.15,
    )

    return {
        "rickenbacker_12": ric_12,
        "hofner_bass": hofner_bass,
        "vox_organ": vox_organ,
        "sitar_twang": sitar_twang,
        "od_guitar": base["13_od_guitar"],
        "piano": base["12_piano"],
        "flute": base["02_flute"],
        "trumpet": base["03_trumpet"],
        "horn": base["15_horn"],
        "violin": base["11_violin"],
        "moog": base["04_moog"],
        "bell_glass": base["05_bell_glass"],
        "acid_fold": base["06_acid_fold"],
        "alien_choir": base["07_alien_choir"],
    }


def _make_drum_groove(style: str, beats: float = 16.0) -> synth.DrumGroove:
    hits: List[synth.DrumHit] = []
    n_bars = max(1, int(beats // 4))
    for bar in range(n_bars):
        b0 = bar * 4.0
        for step in range(8):
            sb = b0 + step * 0.5
            is_open = (bar % 2 == 1 and step == 7) or (style == "rooftop" and step in (3, 7))
            hits.append(synth.DrumHit("hat_op" if is_open else "hat_cl", sb, 0.72 if step % 2 == 0 else 0.52, pan=0.25))
        if style == "march":
            for kb in (0.0, 2.0):
                hits.append(synth.DrumHit("kick", b0 + kb, 0.94, pitch_hz=52.0))
            for sb in (0.5, 1.0, 1.5, 2.5, 3.0, 3.5):
                hits.append(synth.DrumHit("snare", b0 + sb, 0.70 if sb % 1 else 0.92, pitch_hz=190.0, pan=-0.08))
        elif style == "india":
            for kb in (0.0, 1.5, 3.0):
                hits.append(synth.DrumHit("tom", b0 + kb, 0.85, pitch_hz=96.0 if kb == 0 else 135.0, pan=-0.15))
            hits.append(synth.DrumHit("tom", b0 + 2.5, 0.72, pitch_hz=165.0, pan=0.22))
        else:
            kicks = (0.0, 1.5, 2.0, 3.25) if style == "rooftop" else (0.0, 1.5, 2.0)
            for kb in kicks:
                hits.append(synth.DrumHit("kick", b0 + kb, 0.95, pitch_hz=54.0))
            for sb in (1.0, 3.0):
                hits.append(synth.DrumHit("snare", b0 + sb, 0.92, pitch_hz=186.0, pan=-0.10))
            if bar == n_bars - 1:
                for tb, pf, pn in ((3.25, 142.0, -0.25), (3.50, 114.0, 0.08), (3.75, 88.0, 0.32)):
                    hits.append(synth.DrumHit("tom", b0 + tb, 0.90, pitch_hz=pf, pan=pn))
    return synth.DrumGroove(
        name=f"drums_{style}", pattern=hits, total_beats=beats, tail_sec=0.8,
        bus_fx=synth.FdnReverb(rt60=0.90, damp_hz=5200.0, mix=0.16, predelay_ms=10.0),
        target_rms=0.16,
    )


def _notes_from_chords(chords: Sequence[Tuple[float, float, Sequence[int]]], arp: bool = False) -> List[synth.NoteEvent]:
    evs: List[synth.NoteEvent] = []
    for sb, dur, midis in chords:
        for i, m in enumerate(midis):
            off = i * 0.25 if (arp and dur >= 1.0) else 0.0
            evs.append(synth.NoteEvent(m, sb + off, max(0.22, dur - off), 0.76))
    return evs


def _save_wav_stereo(path: Path, stereo: np.ndarray, sr: int = 44100) -> None:
    arr = np.asarray(stereo, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    elif arr.shape[0] != 2 and arr.shape[1] == 2:
        arr = arr.T
    pcm = np.clip(arr.T, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm16.tobytes())


def _render_voice_safe(voice, mel, bpm: float, sr: int, reverb_tail: float = 0.6) -> np.ndarray:
    params = inspect.signature(voice.render_melody).parameters
    kwargs = {"bpm": bpm, "sr": sr}
    if "reverb_tail" in params:
        kwargs["reverb_tail"] = reverb_tail
    elif "tail_sec" in params:
        kwargs["tail_sec"] = reverb_tail
    return voice.render_melody(mel, **kwargs)


def _render_drums_safe(style: str, beats: float, bpm: float, sr: int) -> np.ndarray:
    try:
        dg = _make_drum_groove(style, beats=beats)
        if hasattr(dg, "render_melody"):
            sig_m = inspect.signature(dg.render_melody)
            if len(sig_m.parameters) >= 1 and next(iter(sig_m.parameters)) not in ("bpm", "sr"):
                return dg.render_melody((), bpm=bpm, sr=sr)
            return dg.render_melody(bpm=bpm, sr=sr)
        if hasattr(dg, "render"):
            return dg.render(bpm=bpm, sr=sr)
    except Exception:
        pass
    base = synth.build_instruments()
    if "16_drums_groove" in base:
        return base["16_drums_groove"].render_melody((), bpm=bpm, sr=sr)
    n = int(round(beats * (60.0 / bpm) * sr))
    return np.zeros((2, n), dtype=np.float64)


def _master_limit_safe(audio: np.ndarray, sr: int, target_rms: float, ceiling: float) -> np.ndarray:
    try:
        ctx = synth.RenderCtx(sr=sr, duration=audio.shape[1] / float(sr))
        return (synth.DcBlocker() >> synth.PeakLimiter(target_rms=target_rms, ceiling=ceiling)).process(audio, ctx)
    except Exception:
        out = audio - np.mean(audio, axis=1, keepdims=True)
        rms = float(np.sqrt(np.mean(out * out)) + 1e-12)
        out = out * (target_rms / rms)
        pk = float(np.max(np.abs(out)) + 1e-12)
        if pk > ceiling:
            out = np.tanh(out * (ceiling / pk) * 1.15) * ceiling
        return out


def _render_cue_loop(synths: Dict[str, synth.Voice], cue_name: str, sr: int = 44100) -> np.ndarray:
    """Render a multi-track 16-beat era-authentic original Beatles-style musical cue."""
    NE = synth.NoteEvent

    if cue_name == "fanfare":
        bpm = 132.0
        chords = [(0, 2, [67, 71, 74]), (2, 2, [65, 69, 72]), (4, 2, [60, 64, 67]), (6, 2, [62, 66, 69]),
                  (8, 2, [67, 71, 74]), (10, 2, [64, 67, 71]), (12, 2, [60, 64, 67]), (14, 2, [62, 66, 69])]
        lead = [NE(79, 0.0, 0.7, 0.9), NE(78, 0.75, 0.7, 0.85), NE(79, 1.5, 0.9, 0.92), NE(76, 2.5, 0.7, 0.88),
                NE(74, 3.25, 0.7, 0.85), NE(72, 4.0, 1.2, 0.9), NE(74, 5.5, 0.7, 0.88), NE(76, 6.25, 1.5, 0.95),
                NE(79, 8.0, 0.7, 0.92), NE(81, 8.75, 0.7, 0.9), NE(83, 9.5, 1.0, 0.95), NE(79, 10.75, 0.8, 0.88),
                NE(76, 12.0, 0.9, 0.88), NE(74, 13.0, 0.9, 0.86), NE(79, 14.0, 1.8, 0.96)]
        bass = [NE(43 + (b % 4 == 2) * 5, b * 0.5, 0.45, 0.88) for b in range(32)]
        tracks = [("rickenbacker_12", _notes_from_chords(chords, arp=True), 0.75),
                  ("trumpet", lead, 0.72), ("hofner_bass", bass, 0.82), ("bell_glass", lead[::2], 0.40)]
        drum = "mersey"

    elif cue_name == "hamburg":
        bpm = 148.0
        riff = [NE(57, b * 0.5, 0.42, 0.90) if b % 4 in (0, 2) else NE(60 if b % 4 == 1 else 64, b * 0.5, 0.42, 0.86) for b in range(32)]
        lead = [NE(69, 0.0, 0.45, 0.92), NE(72, 0.5, 0.45, 0.90), NE(74, 1.0, 0.8, 0.95), NE(72, 2.0, 0.45, 0.88),
                NE(69, 2.5, 1.2, 0.92), NE(76, 4.0, 0.45, 0.94), NE(74, 4.5, 0.45, 0.90), NE(72, 5.0, 0.9, 0.92),
                NE(74, 6.0, 0.45, 0.88), NE(72, 6.5, 0.45, 0.86), NE(69, 7.0, 0.9, 0.90)] * 2
        lead = [NE(e.midi, e.start_beat + (8.0 if i >= 11 else 0.0), e.dur_beats, e.velocity) for i, e in enumerate(lead)]
        bass = [NE(45 if (b // 8) % 2 == 0 else 50, b * 0.5, 0.42, 0.90) for b in range(32)]
        tracks = [("od_guitar", riff, 0.68), ("vox_organ", lead, 0.55), ("hofner_bass", bass, 0.85)]
        drum = "rooftop"

    elif cue_name == "merseybeat":
        bpm = 132.0
        chords = [(0, 2, [60, 64, 67]), (2, 2, [69, 72, 76]), (4, 2, [65, 69, 72]), (6, 2, [67, 71, 74]),
                  (8, 2, [60, 64, 67]), (10, 2, [64, 67, 71]), (12, 2, [65, 69, 72]), (14, 2, [67, 71, 74])]
        lead = [NE(72, 0.0, 0.5, 0.88), NE(76, 0.5, 0.5, 0.90), NE(79, 1.0, 0.9, 0.94), NE(76, 2.0, 0.5, 0.85),
                NE(74, 2.5, 0.5, 0.85), NE(72, 3.0, 0.9, 0.88), NE(77, 4.0, 0.7, 0.90), NE(76, 4.75, 0.7, 0.88),
                NE(74, 5.5, 0.9, 0.90), NE(71, 6.5, 1.2, 0.88)]
        lead2 = [NE(e.midi + (2 if i % 3 == 0 else 0), e.start_beat + 8.0, e.dur_beats, e.velocity) for i, e in enumerate(lead)]
        bass = [NE(48 if b < 8 else (45 if b < 16 else (41 if b < 24 else 43)), b * 0.5, 0.44, 0.86) for b in range(32)]
        tracks = [("rickenbacker_12", _notes_from_chords(chords, arp=True), 0.82),
                  ("vox_organ", lead + lead2, 0.58), ("hofner_bass", bass, 0.84)]
        drum = "mersey"

    elif cue_name == "revolver":
        bpm = 112.0
        drone = [NE(62, 0.0, 3.8, 0.82), NE(69, 0.0, 3.8, 0.78), NE(60, 4.0, 3.8, 0.80), NE(67, 4.0, 3.8, 0.76),
                 NE(62, 8.0, 3.8, 0.84), NE(65, 12.0, 3.8, 0.82)]
        trippy = [NE(74, 0.5, 0.45, 0.86), NE(77, 1.25, 0.45, 0.88), NE(81, 2.0, 0.7, 0.92), NE(79, 3.0, 0.6, 0.84),
                  NE(74, 4.5, 0.45, 0.88), NE(72, 5.5, 0.6, 0.85), NE(76, 6.5, 0.9, 0.90),
                  NE(81, 8.5, 0.5, 0.92), NE(84, 9.5, 0.7, 0.94), NE(79, 10.5, 0.7, 0.86), NE(77, 11.5, 0.9, 0.88),
                  NE(74, 13.0, 1.5, 0.90)]
        bass = [NE(50 if (b // 4) % 2 == 0 else 48, b * 1.0, 0.85, 0.88) for b in range(16)]
        tracks = [("acid_fold", trippy, 0.72), ("flute", drone, 0.65), ("moog", trippy[::2], 0.50), ("hofner_bass", bass, 0.82)]
        drum = "mersey"

    elif cue_name == "sgt_pepper":
        bpm = 118.0
        chords = [(0, 2, [67, 71, 74]), (2, 2, [65, 69, 72]), (4, 2, [60, 64, 67]), (6, 2, [62, 66, 69]),
                  (8, 2, [67, 71, 74]), (10, 2, [62, 66, 69]), (12, 2, [64, 67, 71]), (14, 2, [62, 66, 69])]
        brass = [NE(74, 0.0, 0.45, 0.90), NE(76, 0.5, 0.45, 0.90), NE(79, 1.0, 0.9, 0.96), NE(77, 2.0, 0.7, 0.88),
                 NE(76, 3.0, 0.7, 0.86), NE(72, 4.0, 0.9, 0.90), NE(74, 5.0, 0.9, 0.88), NE(78, 6.0, 1.6, 0.94),
                 NE(79, 8.0, 0.45, 0.92), NE(81, 8.5, 0.45, 0.92), NE(83, 9.0, 1.0, 0.98), NE(81, 10.5, 0.7, 0.90),
                 NE(79, 11.5, 0.5, 0.88), NE(76, 12.0, 1.2, 0.92), NE(74, 13.5, 1.8, 0.94)]
        horns = [NE(e.midi - 12, e.start_beat, e.dur_beats, e.velocity * 0.9) for e in brass[::2]]
        bass = [NE(43 if b % 4 == 0 else 50, b * 0.5, 0.44, 0.88) for b in range(32)]
        tracks = [("trumpet", brass, 0.72), ("horn", horns, 0.65), ("piano", _notes_from_chords(chords), 0.72), ("hofner_bass", bass, 0.82)]
        drum = "march"

    elif cue_name == "walrus":
        bpm = 104.0
        chords = [(b * 2.0, 1.8, [57, 64, 69] if b % 2 == 0 else [60, 67, 72]) for b in range(8)]
        strings = [NE(69, 0.0, 1.8, 0.86), NE(71, 2.0, 1.8, 0.88), NE(72, 4.0, 1.8, 0.92), NE(74, 6.0, 1.8, 0.90),
                   NE(76, 8.0, 1.8, 0.94), NE(74, 10.0, 1.8, 0.88), NE(72, 12.0, 1.8, 0.88), NE(69, 14.0, 1.8, 0.90)]
        choir = [NE(57, 0.0, 3.6, 0.85), NE(60, 4.0, 3.6, 0.88), NE(64, 8.0, 3.6, 0.90), NE(62, 12.0, 3.6, 0.86)]
        tracks = [("piano", _notes_from_chords(chords), 0.76), ("violin", strings, 0.72), ("alien_choir", choir, 0.62), ("acid_fold", strings[::2], 0.42)]
        drum = "mersey"

    elif cue_name == "india":
        bpm = 96.0
        raga_scale = [62, 64, 66, 69, 71, 74, 73, 71, 69, 66, 64, 62, 69, 66, 64, 62]
        sitar_mel = [NE(m, i * 0.95, 0.88, 0.88) for i, m in enumerate(raga_scale)]
        drone = [NE(50, 0.0, 7.6, 0.84), NE(57, 0.0, 7.6, 0.76), NE(50, 8.0, 7.6, 0.84), NE(57, 8.0, 7.6, 0.76)]
        flute_m = [NE(74, 1.0, 2.4, 0.82), NE(78, 4.5, 2.4, 0.86), NE(81, 9.0, 2.6, 0.90), NE(74, 12.5, 2.8, 0.84)]
        tracks = [("sitar_twang", sitar_mel, 0.88), ("flute", flute_m, 0.62), ("alien_choir", drone, 0.48), ("bell_glass", sitar_mel[::4], 0.42)]
        drum = "india"

    elif cue_name == "pepperland":
        bpm = 124.0
        chords = [(0, 2, [65, 69, 72]), (2, 2, [60, 64, 67]), (4, 2, [62, 65, 69]), (6, 2, [67, 70, 74]),
                  (8, 2, [65, 69, 72]), (10, 2, [64, 67, 72]), (12, 2, [67, 70, 74]), (14, 2, [60, 64, 67])]
        bell_mel = [NE(77, 0.0, 0.6, 0.9), NE(76, 0.75, 0.6, 0.88), NE(77, 1.5, 0.9, 0.92), NE(72, 2.5, 1.1, 0.88),
                    NE(74, 4.0, 0.8, 0.9), NE(77, 5.0, 0.8, 0.9), NE(79, 6.0, 1.5, 0.94),
                    NE(81, 8.0, 0.7, 0.92), NE(79, 8.75, 0.7, 0.88), NE(77, 9.5, 1.0, 0.9), NE(76, 10.75, 0.9, 0.86),
                    NE(74, 12.0, 0.8, 0.88), NE(76, 13.0, 0.8, 0.88), NE(77, 14.0, 1.8, 0.94)]
        tracks = [("bell_glass", bell_mel, 0.65), ("moog", _notes_from_chords(chords), 0.56),
                  ("trumpet", bell_mel[::2], 0.58), ("hofner_bass", [NE(41 if b < 8 else 48, b * 0.5, 0.45, 0.85) for b in range(32)], 0.78)]
        drum = "mersey"

    elif cue_name == "abbey_groove":
        bpm = 106.0
        chords = [(0, 4, [69, 73, 76]), (4, 4, [62, 66, 69]), (8, 4, [64, 68, 71]), (12, 4, [69, 73, 76])]
        lead = [NE(76, 0.0, 0.7, 0.86), NE(73, 0.75, 0.7, 0.84), NE(74, 1.5, 1.1, 0.88), NE(76, 3.0, 0.7, 0.86),
                NE(78, 4.0, 1.4, 0.92), NE(74, 6.0, 1.4, 0.86), NE(76, 8.0, 0.9, 0.90), NE(75, 9.0, 0.9, 0.88),
                NE(76, 10.0, 1.4, 0.90), NE(73, 12.0, 1.8, 0.88), NE(69, 14.0, 1.8, 0.90)]
        bass = [NE(45 if b < 8 else (50 if b < 16 else (52 if b < 24 else 45)), b * 0.5, 0.44, 0.90) for b in range(32)]
        tracks = [("piano", _notes_from_chords(chords), 0.78), ("moog", lead, 0.68),
                  ("rickenbacker_12", _notes_from_chords(chords, arp=True), 0.54), ("hofner_bass", bass, 0.88)]
        drum = "mersey"

    else:  # "rooftop" - Driving 1969 Savile Row electric rock jam!
        bpm = 128.0
        riff = [NE(57, 0.0, 0.42, 0.92), NE(60, 0.5, 0.42, 0.88), NE(62, 1.0, 0.42, 0.94), NE(64, 1.5, 0.9, 0.96),
                NE(62, 2.5, 0.42, 0.88), NE(60, 3.0, 0.42, 0.86), NE(57, 3.5, 0.45, 0.90)] * 4
        riff = [NE(e.midi + (5 if 14 <= i < 21 else 0), e.start_beat + (i // 7) * 4.0, e.dur_beats, e.velocity) for i, e in enumerate(riff)]
        chords = [(b * 2.0, 1.8, [69, 73, 76] if b not in (4, 5) else [62, 66, 69]) for b in range(8)]
        organ_stabs = [NE(76, b * 2.0 + 0.5, 0.6, 0.86) for b in range(8)]
        bass = [NE(45 if b // 8 != 2 else 50, b * 0.5, 0.42, 0.94) for b in range(32)]
        tracks = [("od_guitar", riff, 0.78), ("piano", _notes_from_chords(chords), 0.72),
                  ("vox_organ", organ_stabs, 0.48), ("hofner_bass", bass, 0.92)]
        drum = "rooftop"

    spb = 60.0 / bpm
    loop_n = int(round(16.0 * spb * sr))
    mix = np.zeros((2, loop_n), dtype=np.float64)

    for vname, mel, gain in tracks:
        rendered = _render_voice_safe(synths[vname], mel, bpm=bpm, sr=sr, reverb_tail=0.6)
        n_copy = min(loop_n, rendered.shape[1])
        mix[:, :n_copy] += gain * rendered[:, :n_copy]

    drums_audio = _render_drums_safe(drum, beats=16.0, bpm=bpm, sr=sr)
    n_copy = min(loop_n, drums_audio.shape[1])
    mix[:, :n_copy] += 0.82 * drums_audio[:, :n_copy]

    xf = min(int(0.015 * sr), loop_n // 10)
    mix[:, :xf] *= np.linspace(0.0, 1.0, xf)
    mix[:, -xf:] *= np.linspace(1.0, 0.0, xf)
    return _master_limit_safe(mix, sr=sr, target_rms=0.16, ceiling=0.88)


def _synth_sfx(kind: str, sr: int = 44100) -> np.ndarray:
    """Synthesize punchy cartoon SFX using scipy/numpy primitives."""
    rng = np.random.default_rng(zlib.crc32(kind.encode("utf-8")) & 0xFFFF)

    if kind == "crowd_cheer":
        dur = 2.6
        n = int(dur * sr)
        t = np.arange(n) / sr
        noise = rng.standard_normal(n)
        sos = sig.butter(3, [420.0 / (0.5 * sr), 4200.0 / (0.5 * sr)], btype="bandpass", output="sos")
        roar = sig.sosfilt(sos, noise)
        env = np.sin(math.pi * np.clip(t / dur, 0.0, 1.0)) ** 0.65
        out = 0.28 * roar * env
        return np.stack([out, np.roll(out, int(0.012 * sr))], axis=0)

    if kind == "pop_flash":
        dur = 0.18
        n = int(dur * sr)
        t = np.arange(n) / sr
        mono = (np.sin(2.0 * math.pi * (950.0 * np.exp(-t / 0.03)) * t) + 0.4 * rng.standard_normal(n)) * np.exp(-t / 0.035)
        return np.stack([0.38 * mono, 0.38 * mono], axis=0)

    if kind == "tv_zap":
        dur = 0.45
        n = int(dur * sr)
        t = np.arange(n) / sr
        mono = 0.25 * rng.standard_normal(n) * np.exp(-t / 0.14) + 0.3 * np.sin(2.0 * math.pi * (1400 - 1100 * t) * t) * np.exp(-t / 0.18)
        return np.stack([mono, -mono * 0.8], axis=0)

    if kind == "uk_siren":
        dur = 1.9
        n = int(dur * sr)
        t = np.arange(n) / sr
        f = np.where((t * 2.4).astype(int) % 2 == 0, 680.0, 510.0)
        ph = 2.0 * math.pi * np.cumsum(f) / sr
        sig_s = np.tanh(1.8 * np.sin(ph)) * np.sin(math.pi * t / dur) ** 0.35
        return np.stack([0.30 * sig_s, 0.30 * sig_s], axis=0)

    if kind == "police_whistle":
        dur = 0.75
        n = int(dur * sr)
        t = np.arange(n) / sr
        pea_fm = 2850.0 + 210.0 * np.sin(2.0 * math.pi * 38.0 * t)
        ph = 2.0 * math.pi * np.cumsum(pea_fm) / sr
        sig_w = (np.sin(ph) + 0.25 * rng.standard_normal(n)) * np.sin(math.pi * t / dur) ** 0.35
        return np.stack([0.32 * sig_w, 0.32 * sig_w], axis=0)

    if kind == "amp_unplug":
        dur = 0.65
        n = int(dur * sr)
        t = np.arange(n) / sr
        f = 440.0 * np.exp(-t / 0.18) + 55.0
        ph = 2.0 * math.pi * np.cumsum(f) / sr
        sig_p = 0.45 * np.tanh(2.0 * np.sin(ph)) * np.exp(-t / 0.24)
        sig_p[: int(0.015 * sr)] += 0.35 * rng.standard_normal(int(0.015 * sr))
        return np.stack([sig_p, sig_p], axis=0)

    if kind == "amp_plug":
        dur = 0.35
        n = int(dur * sr)
        t = np.arange(n) / sr
        f = 90.0 + 360.0 * (1.0 - np.exp(-t / 0.08))
        sig_p = 0.42 * np.sin(2.0 * math.pi * np.cumsum(f) / sr) * np.exp(-t / 0.12)
        return np.stack([sig_p, sig_p], axis=0)

    if kind == "winter_wind":
        dur = 2.2
        n = int(dur * sr)
        t = np.arange(n) / sr
        noise = rng.standard_normal(n)
        sos = sig.butter(2, [280.0 / (0.5 * sr), 1200.0 / (0.5 * sr)], btype="bandpass", output="sos")
        wind = sig.sosfilt(sos, noise) * (0.6 + 0.4 * np.sin(2.0 * math.pi * 1.1 * t)) * np.sin(math.pi * t / dur)
        return np.stack([0.35 * wind, np.roll(0.35 * wind, int(0.02 * sr))], axis=0)

    if kind == "buzz_fly":
        dur = 1.0
        n = int(dur * sr)
        t = np.arange(n) / sr
        f = 185.0 + 45.0 * np.sin(2.0 * math.pi * 7.0 * t)
        sig_b = 0.24 * np.tanh(2.5 * np.sin(2.0 * math.pi * np.cumsum(f) / sr)) * np.sin(math.pi * t / dur)
        return np.stack([sig_b, sig_b * 0.7], axis=0)

    dur = 0.65
    n = int(dur * sr)
    t = np.arange(n) / sr
    f = 320.0 + 680.0 * np.sin(2.0 * math.pi * 3.5 * t)
    sig_t = 0.28 * np.sin(2.0 * math.pi * np.cumsum(f) / sr) * np.sin(math.pi * t / dur)
    return np.stack([sig_t, sig_t], axis=0)


# =============================================================================
# 6. MAC DEFAULT VOICE (`say`) NARRATION + LINUX/TEST SYNTH FALLBACK
# =============================================================================

@dataclass
class SpeechLine:
    speaker: str
    text: str
    target: Optional[str] = None
    pause_after: float = 0.45


@dataclass
class TimedCue:
    speaker: str
    text: str
    target: Optional[str]
    t_start: float
    t_end: float
    audio: np.ndarray


def _read_wav_stereo(path: Path, target_sr: int = 44100) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        ch, sw, sr, nf = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
        raw = wf.readframes(nf)
    dtype = np.int16 if sw == 2 else np.int32
    arr = np.frombuffer(raw, dtype=dtype).astype(np.float64) / (32768.0 if sw == 2 else 2147483648.0)
    if ch == 2:
        st = np.stack([arr[0::2], arr[1::2]], axis=0)
    else:
        st = np.stack([arr, arr], axis=0)
    if sr != target_sr and st.shape[1] > 4:
        n_new = int(round(st.shape[1] * target_sr / sr))
        st = sig.resample(st, n_new, axis=1)
    return st


def synthesize_speech_clip(
    line: SpeechLine,
    cache_dir: Path,
    sr: int = 44100,
    use_mac_say: bool = True,
    use_pitch_shift: bool = True,
) -> np.ndarray:
    """Render narration using macOS `say` (default Mac voice!) or clean formant synth fallback."""
    key = hashlib.sha1(f"{line.speaker}|{int(use_pitch_shift)}|{line.text}".encode("utf-8")).hexdigest()[:12]
    wav_path = cache_dir / f"say_{key}.wav"
    if wav_path.exists():
        return _read_wav_stereo(wav_path, target_sr=sr)

    say_bin = shutil.which("say") if use_mac_say else None
    ffmpeg_bin = shutil.which("ffmpeg")
    if say_bin and ffmpeg_bin:
        aiff_path = cache_dir / f"say_{key}.aiff"
        rate_map = {"NARRATOR": 182, "BOBBY": 198, "RINGO": 195, "JOHN": 176, "PAUL": 186, "GEORGE": 172, "MAL": 194}
        rate = rate_map.get(line.speaker, 184)
        subprocess.run([say_bin, "-r", str(rate), "-o", str(aiff_path), line.text], check=True)
        pitch_mult = 1.0 if not use_pitch_shift else {"BOBBY": 0.90, "RINGO": 1.06, "JOHN": 0.96, "PAUL": 1.04, "GEORGE": 0.93, "MAL": 0.96}.get(line.speaker, 1.0)
        af = f"aresample={sr},asetrate={sr}*{pitch_mult:.3f},aresample={sr},atempo={1.0/pitch_mult:.3f}" if abs(pitch_mult - 1.0) > 0.01 else f"aresample={sr}"
        subprocess.run(
            [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(aiff_path), "-af", af, "-ac", "2", "-ar", str(sr), str(wav_path)],
            check=True,
        )
        return _read_wav_stereo(wav_path, target_sr=sr)

    dur = max(1.6, len(line.text) / 14.5)
    n = int(dur * sr)
    t = np.arange(n) / sr
    f0 = {"NARRATOR": 122.0, "BOBBY": 102.0, "RINGO": 148.0, "JOHN": 130.0, "PAUL": 142.0, "GEORGE": 115.0}.get(line.speaker, 125.0)
    syllables = 0.5 + 0.5 * np.sin(2.0 * math.pi * 4.2 * t)
    pulse = np.sin(2.0 * math.pi * f0 * t) + 0.5 * np.sin(4.0 * math.pi * f0 * t)
    mono = 0.16 * pulse * syllables * np.sin(math.pi * t / dur) ** 0.25
    st = np.stack([mono, mono], axis=0)
    _save_wav_stereo(wav_path, st, sr=sr)
    return st


# =============================================================================
# 7. 18 ACTION-PACKED BEATLES SCENES (4.5-MINUTE STORY & ROOFTOP SKIT!)
# =============================================================================

@dataclass
class SceneSpec:
    id: int
    slug: str
    era_badge: str
    theme: str
    outfit_style: str
    cue_name: str
    transition_in: str
    min_duration: float
    lines: List[SpeechLine]
    sfx: List[Tuple[float, str]] = field(default_factory=list)
    render_world: Optional[Callable[["SceneRuntime", np.ndarray, float, float, Camera, int, int], None]] = None


@dataclass
class SceneRuntime:
    spec: SceneSpec
    t_start: float
    duration: float
    cues: List[TimedCue]


def _speaking_state(rt: SceneRuntime, t_local: float) -> Tuple[Optional[TimedCue], float]:
    for cue in rt.cues:
        if cue.t_start <= t_local <= cue.t_end:
            prog = (t_local - cue.t_start) / max(0.05, cue.t_end - cue.t_start)
            return cue, prog
    return None, 0.0


def _talk_or_sing_expr(name: str, t_local: float, cue: Optional[TimedCue], default_expr: bal.FaceExpression) -> bal.FaceExpression:
    if cue and cue.target == name:
        salt = zlib.crc32(name.encode("utf-8")) % 7
        mouth = 0.25 + 0.72 * abs(math.sin(t_local * 19.0 + salt))
        return replace(default_expr, mouth_open=mouth, mouth_shape="wide_sing" if mouth > 0.6 else "o_sing", eyebrow_left=0.45, eyebrow_right=0.45)
    return default_expr


def _render_standard_band(
    canvas: np.ndarray,
    style: str,
    t_local: float,
    bpm: float,
    cam: Camera,
    cue: Optional[TimedCue],
    xs: Sequence[float] = (240.0, 500.0, 770.0, 1030.0),
    ys: Sequence[float] = (595.0, 600.0, 600.0, 595.0),
    scale: float = 0.92,
    order: Sequence[str] = ("john", "paul", "george", "ringo"),
    override_poses: Optional[Dict[str, bal.BeatlePose]] = None,
    override_exprs: Optional[Dict[str, bal.FaceExpression]] = None,
    with_drum_kit: bool = True,
    with_amps: bool = False,
    unplugged: bool = False,
) -> None:
    H, W = canvas.shape[:2]
    band = bal.animate_band_performance(t_local, bpm=bpm)
    beat_pulse = abs(math.sin(math.pi * t_local * bpm / 60.0))

    if with_amps:
        for ax in (135.0, 1145.0):
            sx, sy, sc = cam.world_to_screen(ax, 596.0, scale * 1.1, W, H)
            draw_vox_amp(canvas, sx, sy, sc, pulse=0.0 if unplugged else beat_pulse, unplugged=unplugged)

    if with_drum_kit and "ringo" in order:
        r_idx = list(order).index("ringo")
        dx, dy, dsc = cam.world_to_screen(xs[r_idx], ys[r_idx] + 6.0, scale * 0.95, W, H)
        draw_drum_kit(canvas, dx, dy, dsc, beat_pulse=beat_pulse)

    for idx, name in enumerate(order):
        pose, expr = band[name]
        if override_poses and name in override_poses:
            pose = override_poses[name]
        if override_exprs and name in override_exprs:
            expr = override_exprs[name]
        expr = _talk_or_sing_expr(name, t_local, cue, expr)
        sx, sy, sc = cam.world_to_screen(xs[idx], ys[idx], scale, W, H)
        render_beatle_roi(canvas, name, style, sx, sy, sc, pose, expr)


def _scene01_title(rt: SceneRuntime, canvas: np.ndarray, t_local: float, p: float, cam: Camera, W: int, H: int) -> None:
    cue, _ = _speaking_state(rt, t_local)
    if t_local < 5.2:
        hw, hh = W // 2, H // 2
        quads = [("john", "classic_cartoon", 0, 0, (70, 190, 248), 0.36), ("paul", "sgt_pepper", hw, 0, (130, 115, 245), 0.64),
                 ("george", "yellow_sub", 0, hh, (105, 215, 130), 0.36), ("ringo", "rooftop_1969", hw, hh, (230, 155, 75), 0.64)]
        for idx, (name, st, qx, qy, bg, cx_frac) in enumerate(quads):
            q = canvas[qy : qy + hh, qx : qx + hw]
            q[:] = bg
            q_scale = 1.48 * (W / 1280.0) * (1.0 + 0.06 * math.sin(t_local * 3.5 + idx))
            pose = bal.PosePresets.peace("right" if idx % 2 == 0 else "left")
            expr = _talk_or_sing_expr(name, t_local, cue, bal.ExpressionPresets.happy() if idx != 2 else bal.ExpressionPresets.cool_smirk())
            target_head_y = hh * (0.44 if qy == 0 else 0.34)
            foot_y = target_head_y + 280.0 * bal.BEATLE_PROFILES[name].height_scale * q_scale
            render_beatle_roi(q, name, st, hw * cx_frac, foot_y, q_scale, pose, expr, ss=1)
            cv2.rectangle(canvas, (qx, qy), (qx + hw, qy + hh), (20, 18, 24), 4)
        s = W / 1280.0
        ov = canvas.copy()
        cv2.rectangle(ov, (int(220 * s), int(300 * s)), (int(1060 * s), int(420 * s)), (18, 16, 26), -1)
        cv2.addWeighted(ov, 0.88, canvas, 0.12, 0.0, canvas)
        cv2.rectangle(canvas, (int(220 * s), int(300 * s)), (int(1060 * s), int(420 * s)), (60, 215, 252), max(2, int(4 * s)))
        font = cv2.FONT_HERSHEY_DUPLEX
        for txt, fy, fs, col in [
            ("THE FAB FOUR IN 4 MINUTES", int(356 * s), 1.15 * s, (60, 218, 252)),
            ("LIVERPOOL TO THE SAVILE ROW ROOFTOP", int(400 * s), 0.62 * s, (245, 245, 250)),
        ]:
            tw = cv2.getTextSize(txt, font, fs, max(1, int(2.2 * s)))[0][0]
            cv2.putText(canvas, txt, ((W - tw) // 2, fy), font, fs, col, max(1, int(2.0 * s)), cv2.LINE_AA)
    else:
        _render_standard_band(canvas, "sgt_pepper", t_local, 132.0, cam, cue, with_amps=True)
        if t_local < 7.2:
            draw_big_title_overlay(canvas, "THE FAB FOUR IN 4 MINUTES", "STARRING JOHN, PAUL, GEORGE & RINGO!", alpha=max(0.0, 1.0 - (t_local - 5.2) * 0.5))


def _scene02_hamburg(rt: SceneRuntime, canvas: np.ndarray, t_local: float, p: float, cam: Camera, W: int, H: int) -> None:
    cue, _ = _speaking_state(rt, t_local)
    if p < 0.35:
        c = lerp_cam(Camera(640, 360, 1.0), Camera(640, 370, 1.18), p / 0.35)
    elif p < 0.68:
        c = lerp_cam(Camera(640, 370, 1.18), Camera(240, 345, 2.35, tilt_deg=-3.5), (p - 0.35) / 0.33)
    else:
        c = lerp_cam(Camera(240, 345, 2.35, tilt_deg=-3.5), Camera(1010, 360, 1.85, tilt_deg=2.5), (p - 0.68) / 0.32)
    canvas[:] = draw_backdrop(W, H, "hamburg", t_local, c)
    _render_standard_band(canvas, "hamburg_1961", t_local, 148.0, c, cue, with_amps=True)
    canvas[:] = c.apply_tilt(canvas)


def _scene03_cavern(rt: SceneRuntime, canvas: np.ndarray, t_local: float, p: float, cam: Camera, W: int, H: int) -> None:
    cue, _ = _speaking_state(rt, t_local)
    c = lerp_cam(Camera(640, 360, 0.96), Camera(515, 340, 2.05), p)
    canvas[:] = draw_backdrop(W, H, "cavern", t_local, c)
    _render_standard_band(canvas, "classic_cartoon", t_local, 132.0, c, cue, with_amps=True)


def _scene04_beatlemania(rt: SceneRuntime, canvas: np.ndarray, t_local: float, p: float, cam: Camera, W: int, H: int) -> None:
    cue, _ = _speaking_state(rt, t_local)
    c = lerp_cam(Camera(420, 340, 1.45), Camera(880, 340, 1.45), p)
    canvas[:] = draw_backdrop(W, H, "airport", t_local, c)
    poses = {
        "john": bal.PosePresets.wave("right", "peace"),
        "paul": bal.PosePresets.wave("left", "wave"),
        "george": bal.PosePresets.wave("right", "wave"),
        "ringo": bal.PosePresets.wave("right", "peace"),
    }
    exprs = {
        "john": bal.ExpressionPresets.cool_smirk(),
        "paul": bal.ExpressionPresets.wink("right"),
        "george": bal.ExpressionPresets.happy(),
        "ringo": bal.ExpressionPresets.happy(),
    }
    _render_standard_band(canvas, "classic_cartoon", t_local, 132.0, c, cue, override_poses=poses, override_exprs=exprs, with_drum_kit=False)


def _scene05_ed_sullivan(rt: SceneRuntime, canvas: np.ndarray, t_local: float, p: float, cam: Camera, W: int, H: int) -> None:
    cue, _ = _speaking_state(rt, t_local)
    c = lerp_cam(Camera(640, 360, 1.05), Camera(640, 340, 1.38), p)
    canvas[:] = draw_backdrop(W, H, "ed_sullivan", t_local, c)
    _render_standard_band(canvas, "classic_cartoon", t_local, 132.0, c, cue, with_amps=True)
    bw_end = rt.cues[1].t_start + 0.9 if len(rt.cues) > 1 else 4.5
    if t_local < bw_end:
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        canvas[:] = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        canvas[::4] = (canvas[::4].astype(np.int32) * 85 // 100).astype(np.uint8)


def _scene06_shea(rt: SceneRuntime, canvas: np.ndarray, t_local: float, p: float, cam: Camera, W: int, H: int) -> None:
    cue, _ = _speaking_state(rt, t_local)
    if p < 0.45:
        c = lerp_cam(Camera(640, 370, 0.92), Camera(640, 360, 1.15), p / 0.45)
    else:
        c = lerp_cam(Camera(640, 360, 1.15), Camera(1015, 325, 2.55, tilt_deg=4.0), (p - 0.45) / 0.55)
    canvas[:] = draw_backdrop(W, H, "shea_stadium", t_local, c)
    _render_standard_band(canvas, "shea_1965", t_local, 136.0, c, cue, with_amps=True)
    canvas[:] = c.apply_tilt(canvas)


def _scene07_revolver(rt: SceneRuntime, canvas: np.ndarray, t_local: float, p: float, cam: Camera, W: int, H: int) -> None:
    cue, _ = _speaking_state(rt, t_local)
    c = lerp_cam(Camera(640, 340, 1.05), Camera(350, 330, 1.85), math.sin(math.pi * p))
    canvas[:] = draw_backdrop(W, H, "studio_1966", t_local, c)
    exprs = {"john": bal.ExpressionPresets.cool_smirk(), "paul": bal.ExpressionPresets.surprised(), "george": bal.ExpressionPresets.cool_smirk()}
    _render_standard_band(canvas, "revolver_1966", t_local, 112.0, c, cue, override_exprs=exprs, with_amps=True)


def _scene08_sgt_pepper(rt: SceneRuntime, canvas: np.ndarray, t_local: float, p: float, cam: Camera, W: int, H: int) -> None:
    cue, _ = _speaking_state(rt, t_local)
    c = lerp_cam(Camera(640, 360, 0.95), Camera(640, 335, 1.48), p)
    canvas[:] = draw_backdrop(W, H, "sgt_pepper", t_local, c)
    poses = {n: replace(bal.PosePresets.wave("right" if i % 2 == 0 else "left", "peace"), wear_hat=(i != 2)) for i, n in enumerate(bal.BEATLE_NAMES)}
    _render_standard_band(canvas, "sgt_pepper", t_local, 118.0, c, cue, xs=(195.0, 430.0, 850.0, 1085.0), override_poses=poses, with_drum_kit=False)
    dx, dy, dsc = c.world_to_screen(640.0, 558.0, 1.08, W, H)
    draw_drum_kit(canvas, dx, dy, dsc, beat_pulse=abs(math.sin(t_local * 6.0)), label="SGT. PEPPER")


def _scene09_walrus(rt: SceneRuntime, canvas: np.ndarray, t_local: float, p: float, cam: Camera, W: int, H: int) -> None:
    cue, _ = _speaking_state(rt, t_local)
    c = lerp_cam(Camera(640, 360, 1.1, tilt_deg=-4.0), Camera(255, 315, 2.85, tilt_deg=6.0), math.sin(math.pi * p))
    canvas[:] = draw_backdrop(W, H, "walrus", t_local, c)
    exprs = {"john": bal.ExpressionPresets.singing(0.95, "o_sing"), "paul": bal.ExpressionPresets.surprised(),
             "george": bal.ExpressionPresets.cool_smirk(), "ringo": bal.ExpressionPresets.wink("left")}
    _render_standard_band(canvas, "sgt_pepper", t_local, 104.0, c, cue, override_exprs=exprs)
    canvas[:] = c.apply_tilt(canvas)


def _scene10_india(rt: SceneRuntime, canvas: np.ndarray, t_local: float, p: float, cam: Camera, W: int, H: int) -> None:
    cue, _ = _speaking_state(rt, t_local)
    if p < 0.50:
        c = lerp_cam(Camera(640, 360, 1.0), Camera(820, 340, 1.55), p / 0.50)
    else:
        c = lerp_cam(Camera(820, 340, 1.55), Camera(1025, 330, 2.65), (p - 0.50) / 0.50)
    canvas[:] = draw_backdrop(W, H, "india", t_local, c)
    poses = {
        "john": bal.BeatlePose(left_shoulder_angle=25, left_elbow_angle=-90, right_shoulder_angle=25, right_elbow_angle=-90, head_tilt=2),
        "paul": bal.BeatlePose(left_shoulder_angle=25, left_elbow_angle=-90, right_shoulder_angle=25, right_elbow_angle=-90),
        "george": bal.PosePresets.playing_guitar("george"),
        "ringo": bal.BeatlePose(body_tilt=4 * math.sin(t_local * 14), left_shoulder_angle=45, left_elbow_angle=-60, right_shoulder_angle=45, right_elbow_angle=-60),
    }
    exprs = {
        "john": bal.ExpressionPresets.blink(),
        "paul": bal.ExpressionPresets.blink(),
        "george": bal.ExpressionPresets.happy(),
        "ringo": bal.FaceExpression(eye_open_left=1.25, eye_open_right=1.25, gaze_x=math.sin(t_local * 7.5), gaze_y=-0.35, mouth_open=0.45, mouth_shape="o_sing"),
    }
    _render_standard_band(canvas, "india_1968", t_local, 96.0, c, cue, override_poses=poses, override_exprs=exprs, with_drum_kit=False)


def _scene11_yellow_sub(rt: SceneRuntime, canvas: np.ndarray, t_local: float, p: float, cam: Camera, W: int, H: int) -> None:
    cue, _ = _speaking_state(rt, t_local)
    c = lerp_cam(Camera(640, 340, 1.02), Camera(590, 295, 1.38), math.sin(math.pi * p))
    canvas[:] = draw_backdrop(W, H, "pepperland", t_local, c)
    poses = {n: bal.PosePresets.peace("left" if i % 2 == 0 else "right") for i, n in enumerate(bal.BEATLE_NAMES)}
    exprs = {"john": bal.ExpressionPresets.cool_smirk(), "paul": bal.ExpressionPresets.wink("right"),
             "george": bal.ExpressionPresets.happy(), "ringo": bal.ExpressionPresets.wink("left")}
    _render_standard_band(canvas, "yellow_sub", t_local, 124.0, c, cue, xs=(225.0, 475.0, 735.0, 975.0), override_poses=poses, override_exprs=exprs, with_drum_kit=False)


def _scene12_abbey_road(rt: SceneRuntime, canvas: np.ndarray, t_local: float, p: float, cam: Camera, W: int, H: int) -> None:
    cue, _ = _speaking_state(rt, t_local)
    if p < 0.60:
        c = lerp_cam(Camera(480, 390, 1.05), Camera(780, 390, 1.15), p / 0.60)
    else:
        c = lerp_cam(Camera(780, 390, 1.15), Camera(535 + p * 180, 560, 2.35), (p - 0.60) / 0.40)
    canvas[:] = draw_backdrop(W, H, "abbey_road", t_local, c)
    stride = (t_local * 1.15) % 1.0
    walk_order = ("george", "paul", "ringo", "john")
    walk_xs = [220.0 + i * 165.0 + t_local * 26.0 for i in range(4)]
    poses = {n: fixed_abbey_walk((stride + i * 0.25) % 1.0) for i, n in enumerate(walk_order)}
    exprs = {n: bal.ExpressionPresets.cool_smirk() if n in ("john", "george") else bal.ExpressionPresets.happy() for n in walk_order}
    _render_standard_band(canvas, "abbey_1969", t_local, 106.0, c, cue, xs=walk_xs, ys=(615, 615, 615, 615), scale=0.88, order=walk_order, override_poses=poses, override_exprs=exprs, with_drum_kit=False)
    if p > 0.65:
        px, py = c.world_to_screen(walk_xs[1] + 78.0, 565.0, 1.0, W, H)[:2]
        fx_t, fy_t = c.world_to_screen(walk_xs[1] + 34.0, 604.0, 1.0, W, H)[:2]
        z_s = c.zoom * (W / 1280.0)
        cv2.arrowedLine(canvas, (int(px), int(py)), (int(fx_t), int(fy_t)), (55, 215, 252), max(2, int(3 * z_s)), cv2.LINE_AA, tipLength=0.25)
        cv2.putText(canvas, "BAREFOOT?!", (int(px - 20 * z_s), int(py - 8 * z_s)), cv2.FONT_HERSHEY_DUPLEX, 0.55 * z_s, (18, 18, 22), 4, cv2.LINE_AA)
        cv2.putText(canvas, "BAREFOOT?!", (int(px - 20 * z_s), int(py - 8 * z_s)), cv2.FONT_HERSHEY_DUPLEX, 0.55 * z_s, (60, 220, 252), 2, cv2.LINE_AA)


def _scene13_rooftop_cold(rt: SceneRuntime, canvas: np.ndarray, t_local: float, p: float, cam: Camera, W: int, H: int) -> None:
    cue, _ = _speaking_state(rt, t_local)
    if p < 0.50:
        c = lerp_cam(Camera(640, 360, 1.0), Camera(255, 325, 2.15), p / 0.50)
    else:
        c = lerp_cam(Camera(255, 325, 2.15), Camera(1025, 330, 2.25), (p - 0.50) / 0.50)
    canvas[:] = draw_backdrop(W, H, "rooftop", t_local, c)
    shiv = 4.0 * math.sin(t_local * 26.0)
    poses = {
        "john": bal.BeatlePose(body_tilt=shiv * 0.4, bounce_y=abs(shiv), left_shoulder_angle=10, left_elbow_angle=-95, right_shoulder_angle=10, right_elbow_angle=-95, prop="guitar"),
        "paul": bal.PosePresets.playing_guitar("paul"),
        "george": bal.PosePresets.playing_guitar("george"),
        "ringo": bal.BeatlePose(body_tilt=-shiv * 0.5, bounce_y=abs(shiv), left_shoulder_angle=20, left_elbow_angle=-100, right_shoulder_angle=20, right_elbow_angle=-100, prop="drumsticks"),
    }
    _render_standard_band(canvas, "rooftop_1969", t_local, 128.0, c, cue, override_poses=poses, with_amps=True)
    for b_wx in (265.0, 1045.0):
        puff_p = (t_local * 1.4 + b_wx * 0.01) % 1.0
        px, py, psc = c.world_to_screen(b_wx + puff_p * 55.0, 345.0 - puff_p * 28.0, 1.0, W, H)
        ov = canvas.copy()
        cv2.circle(ov, (int(px), int(py)), max(4, int((10 + 18 * puff_p) * psc)), (248, 250, 255), -1, cv2.LINE_AA)
        cv2.addWeighted(ov, 0.45 * (1.0 - puff_p), canvas, 1.0 - 0.45 * (1.0 - puff_p), 0.0, canvas)


def _scene14_rooftop_jam(rt: SceneRuntime, canvas: np.ndarray, t_local: float, p: float, cam: Camera, W: int, H: int) -> None:
    cue, _ = _speaking_state(rt, t_local)
    shake = 3.5 * math.sin(t_local * 28.0)
    if p < 0.35:
        c = Camera(640, 360, 1.04 + 0.1 * p, shake_y=shake)
    elif p < 0.68:
        c = lerp_cam(Camera(515, 365, 1.65, tilt_deg=-3.0), Camera(515, 365, 1.92, tilt_deg=2.0), (p - 0.35) / 0.33)
    else:
        c = lerp_cam(Camera(755, 365, 1.65, tilt_deg=3.0), Camera(755, 365, 1.92, tilt_deg=-2.0), (p - 0.68) / 0.32)
    canvas[:] = draw_backdrop(W, H, "rooftop", t_local, c)
    _render_standard_band(canvas, "rooftop_1969", t_local, 128.0, c, cue, with_amps=True)
    canvas[:] = c.apply_tilt(canvas)


def _scene15_street_below(rt: SceneRuntime, canvas: np.ndarray, t_local: float, p: float, cam: Camera, W: int, H: int) -> None:
    cue, _ = _speaking_state(rt, t_local)
    hh = H // 2
    top_cam = Camera(640, 480, 0.74)
    top_img = draw_backdrop(W, hh, "rooftop", t_local, top_cam)
    _render_standard_band(top_img, "rooftop_1969", t_local, 128.0, top_cam, cue, ys=(615, 620, 620, 615), scale=0.88, with_amps=True)

    bot_c = lerp_cam(Camera(640, 520, 0.92), Camera(640, 535, 1.06), p)
    bot_img = draw_backdrop(W, H - hh, "savile_street", t_local, bot_c)
    draw_pedestrian_crowd(bot_img, t_local, bot_c, W, H - hh)
    bx = 1220.0 - p * 360.0
    sx, sy, sc = bot_c.world_to_screen(bx, 600.0, 0.88, W, H - hh)
    draw_british_bobby(bot_img, sx, sy, sc, step_phase=(t_local * 2.0) % 1.0, angry=True, flip_x=True)

    canvas[:hh] = top_img
    canvas[hh:] = bot_img
    cv2.line(canvas, (0, hh), (W, hh), (55, 205, 250), 5)


def _scene16_bobbies_burst(rt: SceneRuntime, canvas: np.ndarray, t_local: float, p: float, cam: Camera, W: int, H: int) -> None:
    cue, _ = _speaking_state(rt, t_local)
    if p < 0.55:
        c = lerp_cam(Camera(740, 360, 1.0), Camera(960, 340, 1.55), p / 0.55)
    else:
        c = lerp_cam(Camera(960, 340, 1.55), Camera(505, 325, 2.35, tilt_deg=-4.0), (p - 0.55) / 0.45)
    canvas[:] = draw_backdrop(W, H, "rooftop", t_local, c)
    _render_standard_band(canvas, "rooftop_1969", t_local, 128.0, c, cue, xs=(200, 440, 670, 880), with_amps=True)

    bx1 = 1260.0 - min(1.0, p * 1.4) * 245.0
    bx2 = 1390.0 - min(1.0, p * 1.4) * 205.0
    for bx in (bx1, bx2):
        sx, sy, sc = c.world_to_screen(bx, 608.0, 0.92, W, H)
        draw_british_bobby(canvas, sx, sy, sc, step_phase=(t_local * 2.2) % 1.0, angry=True, flip_x=True)
    canvas[:] = c.apply_tilt(canvas)


def _scene17_amp_unplug(rt: SceneRuntime, canvas: np.ndarray, t_local: float, p: float, cam: Camera, W: int, H: int) -> None:
    cue, _ = _speaking_state(rt, t_local)
    c = lerp_cam(Camera(540, 360, 1.05), Camera(440, 365, 1.32), math.sin(math.pi * p))
    canvas[:] = draw_backdrop(W, H, "rooftop", t_local, c)
    u_start = max(2.2, (rt.cues[0].t_end - 1.2) if len(rt.cues) >= 1 else 3.2)
    u_end = (rt.cues[2].t_start + 0.8) if len(rt.cues) >= 3 else 9.2
    is_unplugged = (u_start <= t_local < u_end)
    exprs = {
        "john": bal.ExpressionPresets.surprised() if is_unplugged else bal.ExpressionPresets.happy(),
        "george": bal.ExpressionPresets.cool_smirk(),
        "paul": bal.ExpressionPresets.wink("right"),
    }
    _render_standard_band(canvas, "rooftop_1969", t_local, 128.0, c, cue, xs=(310, 520, 750, 975), override_exprs=exprs, with_amps=True, unplugged=is_unplugged)

    mx, my, msc = c.world_to_screen(195.0, 605.0, 0.92, W, H)
    draw_mal_evans(canvas, mx, my, msc, holding_plug=is_unplugged)
    if u_start <= t_local < (u_end + 2.2):
        msg = "POWER OFF!" if is_unplugged else "BACK IN BUSINESS!"
        col = (65, 85, 252) if is_unplugged else (85, 225, 115)
        tx, ty = c.world_to_screen(145.0, 410.0, 1.0, W, H)[:2]
        z_s = c.zoom * (W / 1280.0)
        cv2.putText(canvas, msg, (int(tx - 60 * z_s), int(ty)), cv2.FONT_HERSHEY_DUPLEX, 0.85 * z_s, (18, 18, 22), 5, cv2.LINE_AA)
        cv2.putText(canvas, msg, (int(tx - 60 * z_s), int(ty)), cv2.FONT_HERSHEY_DUPLEX, 0.85 * z_s, col, 2, cv2.LINE_AA)


def _scene18_finale(rt: SceneRuntime, canvas: np.ndarray, t_local: float, p: float, cam: Camera, W: int, H: int) -> None:
    cue, _ = _speaking_state(rt, t_local)
    if p < 0.52:
        c = lerp_cam(Camera(640, 360, 1.05), Camera(255, 320, 2.75), p / 0.52)
        poses = None
    else:
        c = lerp_cam(Camera(255, 320, 2.75), Camera(640, 360, 0.96), (p - 0.52) / 0.25 if p < 0.77 else 1.0)
        bow_amt = bal._clamp((p - 0.65) / 0.22, 0.0, 1.0)
        poses = {n: bal.PosePresets.bow(bow_amt) for n in bal.BEATLE_NAMES}
    canvas[:] = draw_backdrop(W, H, "rooftop", t_local, c)
    exprs = {n: bal.ExpressionPresets.happy() for n in bal.BEATLE_NAMES}
    exprs["john"] = bal.ExpressionPresets.cool_smirk()
    _render_standard_band(canvas, "rooftop_1969", t_local, 128.0, c, cue, override_poses=poses, override_exprs=exprs, with_amps=True)

    if p > 0.68:
        for ci in range(18):
            cx_c = int((ci * 77 + t_local * 90) % W)
            cy_c = int((ci * 49 + t_local * 210) % H)
            cols = [(60, 215, 252), (105, 225, 130), (245, 165, 95), (225, 115, 240)]
            cv2.circle(canvas, (cx_c, cy_c), 7, cols[ci % len(cols)], -1, cv2.LINE_AA)
    if p > 0.90:
        ip = (p - 0.90) / 0.10
        r = int(max(0, math.hypot(W, H) * 0.55 * (1.0 - ip)))
        mask = np.zeros((H, W), dtype=np.uint8)
        cv2.circle(mask, (W // 2, H // 2), r, 255, -1, cv2.LINE_AA)
        canvas[mask == 0] = (14, 14, 18)


def build_scenes() -> List[SceneSpec]:
    return [
        SceneSpec(
            1, "intro_split", "1960-1970 | THE FAB FOUR", "title_kaleidoscope", "sgt_pepper", "fanfare", "iris", 12.5,
            [
                SpeechLine("NARRATOR", "Meet John, Paul, George, and Ringo: four scruffy lads from Liverpool who somehow conquered planet Earth!", None, 0.50),
                SpeechLine("NARRATOR", "In the next four minutes: hairspray, screaming crowds, weird sitars, and a rooftop concert that stopped London traffic!", None, 0.55),
            ],
            sfx=[(0.3, "crowd_cheer")], render_world=_scene01_title,
        ),
        SceneSpec(
            2, "hamburg_cellars", "1960 | HAMBURG, GERMANY", "hamburg", "hamburg_1961", "hamburg", "whip_pan", 12.5,
            [
                SpeechLine("NARRATOR", "Before world fame, the boys played eight hours a night in Hamburg clubs fueled by leather jackets and pure chaos.", None, 0.45),
                SpeechLine("JOHN", "Oi! Wake up back there! Someone wake up Ringo before we finish this twelfth encore!", "john", 0.45),
                SpeechLine("RINGO", "I am awake! My drumsticks are just on fire!", "ringo", 0.50),
            ],
            render_world=_scene02_hamburg,
        ),
        SceneSpec(
            3, "cavern_club", "1962 | THE CAVERN CLUB", "cavern", "classic_cartoon", "merseybeat", "stripe_wipe", 12.0,
            [
                SpeechLine("NARRATOR", "Back in Liverpool inside the sweaty brick arches of the Cavern Club, Brian Epstein put them in matching suits.", None, 0.45),
                SpeechLine("PAUL", "Wait for it lads... one, two, three, SHAKE THAT HAIR! Yeah yeah yeah!", "paul", 0.50),
            ],
            sfx=[(6.0, "crowd_cheer")], render_world=_scene03_cavern,
        ),
        SceneSpec(
            4, "beatlemania", "1963 | BEATLEMANIA EXPLODES", "airport", "classic_cartoon", "merseybeat", "flash", 12.5,
            [
                SpeechLine("NARRATOR", "By nineteen sixty-three, stepping off an airplane meant five thousand screaming teenagers and blinding camera flashes.", None, 0.45),
                SpeechLine("PAUL", "Quick, look handsome! Smile and wave, lads!", "paul", 0.40),
                SpeechLine("GEORGE", "Blink once and I am blind for a fortnight.", "george", 0.45),
            ],
            sfx=[(1.0, "pop_flash"), (2.6, "pop_flash"), (4.5, "crowd_cheer"), (7.2, "pop_flash")], render_world=_scene04_beatlemania,
        ),
        SceneSpec(
            5, "ed_sullivan", "1964 | ED SULLIVAN SHOW", "ed_sullivan", "classic_cartoon", "fanfare", "tv_static", 13.0,
            [
                SpeechLine("NARRATOR", "Seventy-three million Americans tuned in on a Sunday night, watching on fuzzy black-and-white televisions!", None, 0.45),
                SpeechLine("NARRATOR", "Three... two... one... BOOM! Full technicolor Beatlemania!", None, 0.45),
                SpeechLine("RINGO", "Mum! Look, we are on the telly in color!", "ringo", 0.45),
            ],
            sfx=[(4.5, "tv_zap"), (5.0, "crowd_cheer")], render_world=_scene05_ed_sullivan,
        ),
        SceneSpec(
            6, "shea_stadium", "1965 | SHEA STADIUM", "shea_stadium", "shea_1965", "hamburg", "whip_pan", 12.5,
            [
                SpeechLine("NARRATOR", "Fifty-five thousand fans screamed so loudly at Shea Stadium that nobody on stage could hear a single note.", None, 0.45),
                SpeechLine("RINGO", "ARE WE PLAYING A BALLAD OR A ROCK SONG?! I JUST WATCH JOHN'S BACKSIDE TO STAY ON BEAT!", "ringo", 0.50),
            ],
            sfx=[(0.5, "crowd_cheer")], render_world=_scene06_shea,
        ),
        SceneSpec(
            7, "revolver_studio", "1966 | ABBEY ROAD STUDIO", "studio_1966", "revolver_1966", "revolver", "tv_static", 13.0,
            [
                SpeechLine("NARRATOR", "Sick of screaming crowds, the Beatles quit touring forever and locked themselves inside Abbey Road Studios.", None, 0.45),
                SpeechLine("JOHN", "Hey George, what happens if we play Ringo's drum solo backwards through a toaster?", "john", 0.45),
                SpeechLine("GEORGE", "Sounds cosmic. Let us add a sitar too!", "george", 0.45),
            ],
            sfx=[(5.0, "tape_spin")], render_world=_scene07_revolver,
        ),
        SceneSpec(
            8, "sgt_pepper", "1967 | SGT. PEPPER'S BAND", "sgt_pepper", "sgt_pepper", "sgt_pepper", "stripe_wipe", 12.5,
            [
                SpeechLine("NARRATOR", "In nineteen sixty-seven they ditched the mop-top suits for neon satin uniforms, French horns, and glorious mustaches!", None, 0.45),
                SpeechLine("PAUL", "Ladies and gentlemen, introducing the one and only Billy Shears!", "paul", 0.50),
            ],
            sfx=[(0.8, "crowd_cheer")], render_world=_scene08_sgt_pepper,
        ),
        SceneSpec(
            9, "walrus_chaos", "1967 | MAGICAL MYSTERY", "walrus", "sgt_pepper", "walrus", "whip_pan", 11.5,
            [
                SpeechLine("NARRATOR", "Meanwhile, John's songwriting entered peak surreal nonsense poetry mode.", None, 0.45),
                SpeechLine("JOHN", "I am the eggman! They are the eggmen! I am the walrus! Goo goo g'joob!", "john", 0.50),
            ],
            sfx=[(5.0, "tape_spin")], render_world=_scene09_walrus,
        ),
        SceneSpec(
            10, "india_retreat", "1968 | HIMALAYAS RETREAT", "india", "india_1968", "india", "cross", 13.5,
            [
                SpeechLine("NARRATOR", "In sixty-eight the band traveled to India for peaceful meditation and forty acoustic songs... mostly peaceful.", None, 0.45),
                SpeechLine("RINGO", "Excuse me, lads... does anybody else hear a giant mosquito, and also I brought a suitcase full of baked beans!", "ringo", 0.50),
            ],
            sfx=[(4.2, "buzz_fly")], render_world=_scene10_india,
        ),
        SceneSpec(
            11, "yellow_submarine", "1968 | PEPPERLAND", "pepperland", "yellow_sub", "pepperland", "iris", 12.0,
            [
                SpeechLine("NARRATOR", "Even as cartoons inside a flying Yellow Submarine, nothing could stop their melodies from rescuing Pepperland.", None, 0.45),
                SpeechLine("GEORGE", "Everything is groovy in bright magenta bell-bottoms!", "george", 0.50),
            ],
            render_world=_scene11_yellow_sub,
        ),
        SceneSpec(
            12, "abbey_crosswalk", "1969 | ABBEY ROAD", "abbey_road", "abbey_1969", "abbey_groove", "stripe_wipe", 13.0,
            [
                SpeechLine("NARRATOR", "Outside Studio Two, they crossed a simple zebra street in ten minutes and created the most famous album cover ever.", None, 0.45),
                SpeechLine("PAUL", "Wait... why am I barefoot on hot London asphalt? Actually, it feels pretty cool!", "paul", 0.50),
            ],
            render_world=_scene12_abbey_road,
        ),
        SceneSpec(
            13, "rooftop_cold", "JAN 30, 1969 | SAVILE ROW ROOFTOP", "rooftop", "rooftop_1969", "rooftop", "tv_static", 13.5,
            [
                SpeechLine("NARRATOR", "Now, the grand finale: January thirtieth, nineteen sixty-nine. Freezing forty-degree wind high above London.", None, 0.45),
                SpeechLine("JOHN", "Brrr! Thank goodness I borrowed Yoko's fur coat!", "john", 0.40),
                SpeechLine("RINGO", "And I borrowed Maureen's red raincoat! My knuckles are frozen to the drumsticks!", "ringo", 0.45),
            ],
            sfx=[(0.2, "winter_wind")], render_world=_scene13_rooftop_cold,
        ),
        SceneSpec(
            14, "rooftop_jam", "1969 | ROOFTOP CONCERT!", "rooftop", "rooftop_1969", "rooftop", "flash", 12.5,
            [
                SpeechLine("NARRATOR", "No tickets, no warning, no stage barriers - just twin Vox amplifiers cranked to eleven across central London!", None, 0.45),
                SpeechLine("PAUL", "ONE, TWO, THREE, FOUR! LET US WAKE UP THE NEIGHBORS!", "paul", 0.50),
            ],
            render_world=_scene14_rooftop_jam,
        ),
        SceneSpec(
            15, "savile_row_street", "1969 | LONDON STREET BELOW", "savile_street", "rooftop_1969", "rooftop", "whip_pan", 13.0,
            [
                SpeechLine("NARRATOR", "Down on Savile Row, shoppers froze in awe, double-decker buses stopped, and grumpy bankers lost their tea.", None, 0.45),
                SpeechLine("BOBBY", "Wait a minute! Who on earth is playing rock and roll on the roof?! Send in the Constables!", "bobby", 0.50),
            ],
            sfx=[(6.0, "uk_siren")], render_world=_scene15_street_below,
        ),
        SceneSpec(
            16, "bobbies_arrive", "1969 | THE POLICE ARRIVE!", "rooftop", "rooftop_1969", "rooftop", "police_flash", 13.0,
            [
                SpeechLine("BOBBY", "HOLD EVERYTHING! WE HAVE THIRTY NOISE COMPLAINTS FROM THE BANK OF ENGLAND! TURN THAT RACKET DOWN!", "bobby", 0.45),
                SpeechLine("PAUL", "Oh look, lads - the fuzz showed up! Play louder!!", "paul", 0.45),
            ],
            sfx=[(0.3, "police_whistle")], render_world=_scene16_bobbies_burst,
        ),
        SceneSpec(
            17, "amp_unplug_skit", "1969 | THE AMP PLUG GAG!", "rooftop", "rooftop_1969", "rooftop", "whip_pan", 14.0,
            [
                SpeechLine("NARRATOR", "Under orders from the police, loyal roadie Mal Evans nervously pulled the plug on George's amplifier...", None, 0.35),
                SpeechLine("MAL", "Sorry boys, the officer says I have to pull the plug!", "mal", 0.40),
                SpeechLine("GEORGE", "Nice try, copper! Plug that beauty right back in! Let us shred!", "george", 0.45),
            ],
            sfx=[(2.8, "amp_unplug"), (7.8, "amp_plug")], render_world=_scene17_amp_unplug,
        ),
        SceneSpec(
            18, "finale_audition", "1969 | PASSED THE AUDITION!", "rooftop", "rooftop_1969", "fanfare", "flash", 13.5,
            [
                SpeechLine("NARRATOR", "Forty-two glorious minutes later, the Beatles played their final live public performance together in history.", None, 0.40),
                SpeechLine("JOHN", "I would like to say thank you on behalf of the group and ourselves, and I hope we passed the audition!", "john", 0.55),
            ],
            sfx=[(9.5, "crowd_cheer")], render_world=_scene18_finale,
        ),
    ]


# =============================================================================
# 8. TIMELINE BUILDER, AUDIO MASTERING & FRAME RENDERER
# =============================================================================

def build_timeline(
    scenes: Sequence[SceneSpec],
    cache_dir: Path,
    sr: int = 44100,
    use_mac_say: bool = True,
    use_pitch_shift: bool = True,
) -> List[SceneRuntime]:
    runtimes: List[SceneRuntime] = []
    t_cursor = 0.0
    for sc in scenes:
        cues: List[TimedCue] = []
        loc_t = 0.65
        for line in sc.lines:
            clip = synthesize_speech_clip(line, cache_dir, sr=sr, use_mac_say=use_mac_say, use_pitch_shift=use_pitch_shift)
            dur = clip.shape[1] / float(sr)
            cues.append(TimedCue(line.speaker, line.text, line.target, loc_t, loc_t + dur, clip))
            loc_t += dur + line.pause_after
        sc_dur = max(sc.min_duration, loc_t + 0.85)
        runtimes.append(SceneRuntime(sc, t_cursor, sc_dur, cues))
        t_cursor += sc_dur
    return runtimes


def build_master_audio(
    runtimes: Sequence[SceneRuntime],
    synths: Dict[str, synth.Voice],
    sr: int = 44100,
) -> np.ndarray:
    total_dur = runtimes[-1].t_start + runtimes[-1].duration
    total_n = int(math.ceil(total_dur * sr)) + sr
    music_bus = np.zeros((2, total_n), dtype=np.float64)
    speech_bus = np.zeros((2, total_n), dtype=np.float64)
    sfx_bus = np.zeros((2, total_n), dtype=np.float64)

    unique_cues = sorted({rt.spec.cue_name for rt in runtimes})
    cue_loops = {cname: _render_cue_loop(synths, cname, sr=sr) for cname in unique_cues}
    sfx_cache: Dict[str, np.ndarray] = {}

    xf_n = int(0.45 * sr)
    for rt in runtimes:
        loop = cue_loops[rt.spec.cue_name]
        s0 = int(round(rt.t_start * sr))
        s1 = min(total_n, int(round((rt.t_start + rt.duration) * sr)) + xf_n)
        seg_len = s1 - s0
        reps = (seg_len // loop.shape[1]) + 2
        tiled = np.tile(loop, (1, reps))[:, :seg_len].copy()

        if rt.spec.slug == "amp_unplug_skit":
            u_start = max(2.2, (rt.cues[0].t_end - 1.2) if len(rt.cues) >= 1 else 3.2)
            u_end = (rt.cues[2].t_start + 0.8) if len(rt.cues) >= 3 else 9.2
            u0 = min(seg_len, int(u_start * sr))
            u1 = min(seg_len, int(u_end * sr))
            if u1 > u0:
                tiled[:, u0:u1] *= 0.22

        sfx_list = list(rt.spec.sfx)
        if rt.spec.slug == "amp_unplug_skit":
            u_start = max(2.2, (rt.cues[0].t_end - 1.2) if len(rt.cues) >= 1 else 3.2)
            u_end = (rt.cues[2].t_start + 0.8) if len(rt.cues) >= 3 else 9.2
            sfx_list = [(u_start, "amp_unplug"), (u_end, "amp_plug")]
        elif rt.spec.slug == "ed_sullivan":
            bw_end = rt.cues[1].t_start + 0.9 if len(rt.cues) > 1 else 4.5
            sfx_list = [(bw_end, "tv_zap"), (bw_end + 0.4, "crowd_cheer")]

        fade_in = min(xf_n, seg_len // 3)
        tiled[:, :fade_in] *= np.linspace(0.0, 1.0, fade_in)
        tiled[:, -fade_in:] *= np.linspace(1.0, 0.0, fade_in)
        music_bus[:, s0:s1] += tiled

        for cue in rt.cues:
            cs0 = int(round((rt.t_start + cue.t_start) * sr))
            cs1 = min(total_n, cs0 + cue.audio.shape[1])
            speech_bus[:, cs0:cs1] += cue.audio[:, : cs1 - cs0]

        for sfx_t, sfx_kind in sfx_list:
            if sfx_kind not in sfx_cache:
                sfx_cache[sfx_kind] = _synth_sfx(sfx_kind, sr=sr)
            sfx_arr = sfx_cache[sfx_kind]
            xs0 = int(round((rt.t_start + sfx_t) * sr))
            xs1 = min(total_n, xs0 + sfx_arr.shape[1])
            sfx_bus[:, xs0:xs1] += sfx_arr[:, : xs1 - xs0]

    speech_env = np.abs(speech_bus[0]) + np.abs(speech_bus[1])
    b_env, a_env = sig.butter(1, 7.0 / (0.5 * sr), btype="low")
    smooth_sp = sig.lfilter(b_env, a_env, speech_env)
    duck_gain = np.where(smooth_sp > 0.012, 0.36, 1.0)
    duck_gain = sig.lfilter(b_env, a_env, duck_gain)
    duck_gain = np.clip(duck_gain, 0.35, 1.0)

    sp_peak = float(np.max(np.abs(speech_bus)) + 1e-12)
    if sp_peak > 0.05:
        speech_bus *= 0.56 / sp_peak

    master = music_bus * duck_gain[None, :] * 0.72 + speech_bus * 1.15 + sfx_bus * 0.85
    master = master[:, : int(round(total_dur * sr))]
    return _master_limit_safe(master, sr=sr, target_rms=0.18, ceiling=0.92)


def render_scene_frame(rt: SceneRuntime, t_local: float, W: int = 1280, H: int = 720, show_caption: bool = True) -> np.ndarray:
    p = bal._clamp(t_local / max(0.05, rt.duration), 0.0, 1.0)
    canvas = draw_backdrop(W, H, rt.spec.theme, t_local, Camera(640.0, 360.0, 1.0))
    if rt.spec.render_world is not None:
        rt.spec.render_world(rt, canvas, t_local, p, Camera(640.0, 360.0, 1.0), W, H)

    bw_end = rt.cues[1].t_start + 0.9 if len(rt.cues) > 1 else 4.5
    badge_txt = "1964 | LIVE B&W TV BROADCAST" if (rt.spec.slug == "ed_sullivan" and t_local < bw_end) else rt.spec.era_badge
    draw_era_badge(canvas, badge_txt)

    if show_caption:
        cue, prog = _speaking_state(rt, t_local)
        if cue is not None:
            draw_bottom_caption(canvas, cue.speaker, cue.text, progress=prog)

    return canvas


def render_storyboards(runtimes: Sequence[SceneRuntime], out_dir: Path, cols: int = 3, rows: int = 2) -> List[Path]:
    """Generate PNG storyboard sheets covering ALL 18 scenes + Sheet 4 highlights."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pw, ph = 640, 360
    margin, header_h, bar_h = 20, 62, 28
    per_page = cols * rows
    saved: List[Path] = []

    for page_idx in range(0, len(runtimes), per_page):
        chunk = runtimes[page_idx : page_idx + per_page]
        tw = margin * (cols + 1) + cols * pw
        th = header_h + margin * (rows + 1) + rows * (ph + bar_h)
        board = np.full((th, tw, 3), (236, 230, 218), dtype=np.uint8)
        cv2.rectangle(board, (0, 0), (tw, header_h), (24, 22, 28), -1)
        p_num = (page_idx // per_page) + 1
        title = f"THE BEATLES YOUTUBE DOCUMENTARY - STORYBOARD SHEET {p_num} (SCENES {page_idx+1}-{page_idx+len(chunk)})"
        cv2.putText(board, title, (margin, int(header_h * 0.65)), cv2.FONT_HERSHEY_DUPLEX, 0.85, (60, 215, 250), 2, cv2.LINE_AA)

        for idx, rt in enumerate(chunk):
            r, c = divmod(idx, cols)
            x0, y0 = margin + c * (pw + margin), header_h + margin + r * (ph + bar_h + margin)
            sample_t = rt.duration * (0.72 if rt.spec.slug == "ed_sullivan" else 0.56)
            full = render_scene_frame(rt, sample_t, W=1280, H=720, show_caption=True)
            panel = cv2.resize(full, (pw, ph), interpolation=cv2.INTER_AREA)
            cv2.rectangle(board, (x0, y0), (x0 + pw, y0 + bar_h), (20, 18, 24), -1)
            cv2.putText(board, f"#{rt.spec.id:02d} {rt.spec.slug.upper()} ({rt.duration:.1f}s)", (x0 + 10, y0 + 20), cv2.FONT_HERSHEY_DUPLEX, 0.50, (85, 220, 252), 1, cv2.LINE_AA)
            board[y0 + bar_h : y0 + bar_h + ph, x0 : x0 + pw] = panel
            cv2.rectangle(board, (x0, y0), (x0 + pw, y0 + bar_h + ph), (22, 20, 24), 3)

        out_p = out_dir / f"beatles_storyboard_sheet_{p_num}.png"
        cv2.imwrite(str(out_p), board)
        saved.append(out_p)

    highlights = [
        (0, 2.2, "01B 4-WAY POP-ART INTRO"),
        (4, 2.2, "05B 1964 B&W CRT TELEVISION"),
        (11, 13.8, "12B ABBEY ROAD BAREFOOT ZOOM"),
        (12, 3.6, "13B WINTER BREATH ON ROOFTOP"),
        (16, 6.2, "17B MAL EVANS UNPLUGS AMP!"),
        (17, 13.5, "18B CONFETTI & FINAL BOW!"),
    ]
    tw = margin * (cols + 1) + cols * pw
    th = header_h + margin * (rows + 1) + rows * (ph + bar_h)
    b4 = np.full((th, tw, 3), (236, 230, 218), dtype=np.uint8)
    cv2.rectangle(b4, (0, 0), (tw, header_h), (24, 22, 28), -1)
    cv2.putText(b4, "THE BEATLES YOUTUBE DOCUMENTARY - STORYBOARD SHEET 4 (KEY ZOOM & COMEDY HIGHLIGHTS)", (margin, int(header_h * 0.65)), cv2.FONT_HERSHEY_DUPLEX, 0.80, (60, 215, 250), 2, cv2.LINE_AA)
    for idx, (s_i, st_loc, label) in enumerate(highlights):
        r, c = divmod(idx, cols)
        x0, y0 = margin + c * (pw + margin), header_h + margin + r * (ph + bar_h + margin)
        rt = runtimes[s_i]
        full = render_scene_frame(rt, min(rt.duration - 0.1, st_loc), W=1280, H=720, show_caption=True)
        panel = cv2.resize(full, (pw, ph), interpolation=cv2.INTER_AREA)
        cv2.rectangle(b4, (x0, y0), (x0 + pw, y0 + bar_h), (20, 18, 24), -1)
        cv2.putText(b4, label, (x0 + 10, y0 + 20), cv2.FONT_HERSHEY_DUPLEX, 0.50, (85, 220, 252), 1, cv2.LINE_AA)
        b4[y0 + bar_h : y0 + bar_h + ph, x0 : x0 + pw] = panel
        cv2.rectangle(b4, (x0, y0), (x0 + pw, y0 + bar_h + ph), (22, 20, 24), 3)
    p4 = out_dir / "beatles_storyboard_sheet_4_highlights.png"
    cv2.imwrite(str(p4), b4)
    saved.append(p4)
    return saved


_WORKER_RUNTIMES: List[SceneRuntime] = []


def _strip_audio_for_video(runtimes: Sequence[SceneRuntime]) -> List[SceneRuntime]:
    empty = np.empty((2, 0), dtype=np.float64)
    return [
        SceneRuntime(
            spec=rt.spec,
            t_start=rt.t_start,
            duration=rt.duration,
            cues=[TimedCue(c.speaker, c.text, c.target, c.t_start, c.t_end, empty) for c in rt.cues],
        )
        for rt in runtimes
    ]


def _init_video_worker(v_runtimes: List[SceneRuntime]) -> None:
    global _WORKER_RUNTIMES
    _WORKER_RUNTIMES = v_runtimes


def _render_frame_chunk(args: Tuple[int, int, float, int, int]) -> Tuple[int, List[bytes]]:
    i0, i1, fps, W, H = args
    runtimes = _WORKER_RUNTIMES
    trans_dur = 0.42
    out_bytes: List[bytes] = []

    def find_scene(t_global: float) -> Tuple[int, SceneRuntime, float]:
        for idx, rt in enumerate(runtimes):
            if t_global < rt.t_start + rt.duration or idx == len(runtimes) - 1:
                return idx, rt, max(0.0, t_global - rt.t_start)
        return len(runtimes) - 1, runtimes[-1], runtimes[-1].duration

    for fi in range(i0, i1):
        tg = fi / float(fps)
        s_idx, rt, t_loc = find_scene(tg)
        frame = render_scene_frame(rt, t_loc, W=W, H=H, show_caption=True)
        if s_idx > 0 and t_loc < trans_dur:
            prev_rt = runtimes[s_idx - 1]
            prev_frame = render_scene_frame(prev_rt, prev_rt.duration - 0.05, W=W, H=H, show_caption=False)
            frame = apply_transition(prev_frame, frame, t_loc / trans_dur, rt.spec.transition_in)
        out_bytes.append(frame.tobytes())
    return i0, out_bytes


def export_full_video(
    runtimes: Sequence[SceneRuntime],
    audio_wav: Path,
    output_mp4: Path,
    fps: int = 24,
    size: Tuple[int, int] = (1280, 720),
    workers: int = 0,
    max_seconds: Optional[float] = None,
) -> None:
    W, H = size
    total_dur = runtimes[-1].t_start + runtimes[-1].duration
    if max_seconds is not None:
        total_dur = min(total_dur, max_seconds)
    n_frames = max(1, int(round(total_dur * fps)))

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("FFmpeg not found on PATH - install via `brew install ffmpeg` to mux audio + H.264 video.")

    cmd = [
        ffmpeg_bin, "-y", "-loglevel", "warning",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
        "-i", str(audio_wav),
        "-t", f"{total_dur:.3f}",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
        str(output_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    v_runtimes = _strip_audio_for_video(runtimes)
    n_workers = workers if workers > 0 else max(1, (os.cpu_count() or 2) - 1)
    chunk_sz = max(16, min(48, n_frames // max(1, n_workers)))
    tasks = [(i, min(n_frames, i + chunk_sz), fps, W, H) for i in range(0, n_frames, chunk_sz)]

    t0 = time.perf_counter()
    if n_workers <= 1 or len(tasks) <= 1:
        _init_video_worker(v_runtimes)
        done = 0
        for tsk in tasks:
            _, frames = _render_frame_chunk(tsk)
            for fb in frames:
                proc.stdin.write(fb)
            done += len(frames)
            print(f"\rEncoding {done}/{n_frames} frames ({100.0 * done / n_frames:.1f}%)...", end="", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, initializer=_init_video_worker, initargs=(v_runtimes,)) as ex:
            results = ex.map(_render_frame_chunk, tasks)
            done = 0
            for _, frames in results:
                for fb in frames:
                    proc.stdin.write(fb)
                done += len(frames)
                print(f"\rEncoding {done}/{n_frames} frames ({100.0 * done / n_frames:.1f}%)...", end="", flush=True)

    proc.stdin.close()
    ret = proc.wait()
    print(f"\nFinished {output_mp4} ({total_dur:.1f}s, {n_frames} frames) in {time.perf_counter() - t0:.1f}s!")
    if ret != 0:
        raise RuntimeError(f"FFmpeg exited with code {ret}")


# =============================================================================
# 9. CLI ENTRYPOINT
# =============================================================================

def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Render full 4-5 minute YouTube Beatles cartoon documentary + Rooftop Concert skit.")
    parser.add_argument("--out", type=Path, default=Path("beatles_youtube_4min.mp4"), help="Output MP4 path.")
    parser.add_argument("--storyboards-dir", type=Path, default=Path("storyboards"), help="Directory for PNG storyboard sheets.")
    parser.add_argument("--fps", type=int, default=24, help="Frame rate (default: 24).")
    parser.add_argument("--width", type=int, default=1280, help="Video width (1280 or 1920).")
    parser.add_argument("--height", type=int, default=720, help="Video height (720 or 1080).")
    parser.add_argument("--workers", type=int, default=0, help="Multiprocessing workers (0=auto).")
    parser.add_argument("--storyboards-only", action="store_true", help="Only generate storyboard PNGs (fast preview).")
    parser.add_argument("--max-seconds", type=float, default=None, help="Optional preview render duration cap.")
    parser.add_argument("--no-mac-say", action="store_true", help="Disable macOS `say` even if available.")
    parser.add_argument("--no-pitch-shift", action="store_true", help="Keep 100%% dry default Mac voice pitch for all speakers.")
    parser.add_argument("--beatles-lib", type=Path, default=None, help="Path to beatle_animation_library.py.")
    parser.add_argument("--synth-lib", type=Path, default=None, help="Path to synth.py.")
    args = parser.parse_args(argv)
    if args.beatles_lib or args.synth_lib:
        _ensure_library_paths(args.beatles_lib, args.synth_lib)

    t_start = time.perf_counter()
    scenes = build_scenes()
    cache_dir = Path(tempfile.gettempdir()) / "beatles_youtube_audio_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    use_say = (platform.system() == "Darwin") and (not args.no_mac_say)
    print(f"Building timeline for {len(scenes)} scenes (macOS say={'ON' if use_say else 'OFF'})...")
    runtimes = build_timeline(scenes, cache_dir=cache_dir, sr=44100, use_mac_say=use_say, use_pitch_shift=(not args.no_pitch_shift))
    total_dur = runtimes[-1].t_start + runtimes[-1].duration
    print(f"Total documentary runtime: {total_dur:.1f}s ({total_dur / 60.0:.2f} min)")

    print("Rendering PNG storyboards for visual QA...")
    sb_paths = render_storyboards(runtimes, args.storyboards_dir)
    for sp in sb_paths:
        print(f"  Saved {sp}")

    if args.storyboards_only:
        return

    print("Synthesizing multi-track Beatles era soundtrack & SFX via synth.py...")
    synths = build_beatles_synths()
    audio_rts = [rt for rt in runtimes if args.max_seconds is None or rt.t_start < args.max_seconds + 0.5]
    master = build_master_audio(audio_rts, synths, sr=44100)
    master_wav = cache_dir / "master_beatles_4min.wav"
    _save_wav_stereo(master_wav, master, sr=44100)
    print(f"Saved mastered stereo audio ({master.shape[1] / 44100:.1f}s) -> {master_wav}")

    export_full_video(
        runtimes,
        master_wav,
        args.out,
        fps=args.fps,
        size=(args.width, args.height),
        workers=args.workers,
        max_seconds=args.max_seconds,
    )
    print(f"All done in {time.perf_counter() - t_start:.1f}s! Video ready at: {args.out.resolve()}")


if __name__ == "__main__":
    main()

