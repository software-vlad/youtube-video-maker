"""
beatles_cv.py - Pure Python + OpenCV Cartoon Character & Animation Library for The Beatles.

Features:
    - All 4 Beatles ("john", "paul", "george", "ringo") with distinct caricatures
    - 3 iconic visual styles: "classic_cartoon" (1965), "sgt_pepper" (1967), "yellow_sub" (1968)
    - Full 2D skeletal & facial rig (arms, elbows, hands, legs, boots, torso, head tilt,
      2.5D head turn, eyes/blinking/gaze, eyebrows, singing mouth w/ teeth & tongue, props & hats)
    - Smooth keyframe interpolation (lerp_pose / lerp_expression) & procedural beat animations
    - Built-in Storyboard builder, speech bubbles, backdrops, and OpenCV video exporter

Dependencies: Python 3.9+, numpy, opencv-python (cv2). Zero external dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ColorBGR = Tuple[int, int, int]
Point2D = Tuple[float, float]


# =============================================================================
# 1. MATH, EASING, CURVES & LOW-LEVEL OPENCV PRIMITIVES
# =============================================================================

def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def apply_easing(t: float, mode: str = "ease_in_out") -> float:
    """Apply standard animation easing curve to normalized progress t in [0, 1]."""
    t = _clamp(t, 0.0, 1.0)
    if mode == "linear":
        return t
    if mode == "ease_in":
        return t * t
    if mode == "ease_out":
        return 1.0 - (1.0 - t) ** 2
    if mode == "ease_in_out":
        return 3.0 * t * t - 2.0 * t * t * t
    if mode == "bounce":
        return 0.5 - 0.5 * math.cos(math.pi * t)
    if mode == "overshoot":
        c1 = 1.70158
        c3 = c1 + 1.0
        return 1.0 + c3 * ((t - 1.0) ** 3) + c1 * ((t - 1.0) ** 2)
    raise ValueError(f"Unknown easing mode: {mode!r}")


def _rot2d(pts: np.ndarray, angle_deg: float, origin: Point2D = (0.0, 0.0)) -> np.ndarray:
    """Rotate an (N, 2) array around `origin` by `angle_deg` in screen coords (y-down)."""
    if abs(angle_deg) < 1e-6:
        return pts.copy()
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    ox, oy = origin
    rel = pts - np.array([ox, oy], dtype=np.float64)
    out = np.empty_like(rel)
    out[:, 0] = rel[:, 0] * c - rel[:, 1] * s
    out[:, 1] = rel[:, 0] * s + rel[:, 1] * c
    return out + np.array([ox, oy], dtype=np.float64)


def _catmull_rom(points: Sequence[Point2D], closed: bool = True, steps: int = 8) -> np.ndarray:
    """Sample a smooth Catmull-Rom spline through 2D control points."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 3:
        return pts
    out: List[np.ndarray] = []
    seg_count = n if closed else n - 1
    t_vals = np.linspace(0.0, 1.0, steps, endpoint=False)
    for i in range(seg_count):
        p0 = pts[(i - 1) % n] if closed else pts[max(0, i - 1)]
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        p3 = pts[(i + 2) % n] if closed else pts[min(n - 1, i + 2)]
        for t in t_vals:
            t2 = t * t
            t3 = t2 * t
            val = 0.5 * (
                2.0 * p1
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(val)
    if not closed:
        out.append(pts[-1])
    return np.asarray(out, dtype=np.float64)


def _shade_color(bgr: ColorBGR, factor: float) -> ColorBGR:
    return tuple(int(_clamp(c * factor, 0, 255)) for c in bgr)  # type: ignore[return-value]


def _blend_color(c1: ColorBGR, c2: ColorBGR, t: float) -> ColorBGR:
    return tuple(int(_clamp(_lerp(a, b, t), 0, 255)) for a, b in zip(c1, c2))  # type: ignore[return-value]


def _to_cv_pts(pts: np.ndarray) -> np.ndarray:
    return np.round(pts).astype(np.int32).reshape((-1, 1, 2))


def _draw_poly(
    img: np.ndarray,
    pts: np.ndarray,
    fill: Optional[ColorBGR] = None,
    outline: Optional[ColorBGR] = (24, 22, 24),
    thickness: float = 2.0,
    closed: bool = True,
) -> None:
    if len(pts) < 2:
        return
    cv_pts = _to_cv_pts(pts)
    if fill is not None and closed and len(pts) >= 3:
        cv2.fillPoly(img, [cv_pts], fill, lineType=cv2.LINE_AA)
    if outline is not None and thickness > 0:
        cv2.polylines(
            img, [cv_pts], isClosed=closed, color=outline,
            thickness=max(1, int(round(thickness))), lineType=cv2.LINE_AA,
        )


def _draw_cel_poly(
    img: np.ndarray,
    pts: np.ndarray,
    fill: ColorBGR,
    outline: Optional[ColorBGR] = (24, 22, 24),
    thickness: float = 2.0,
    shadow_color: Optional[ColorBGR] = None,
    shadow_shift: Point2D = (5.0, 4.0),
    highlight_color: Optional[ColorBGR] = None,
    highlight_shift: Point2D = (-4.0, -4.0),
) -> None:
    """Draw a filled polygon with ROI-clipped two-tone cel shading and optional rim highlight."""
    if len(pts) < 3:
        return
    if shadow_color is None and highlight_color is None:
        _draw_poly(img, pts, fill=fill, outline=outline, thickness=thickness)
        return

    h, w = img.shape[:2]
    x_min = max(0, int(math.floor(np.min(pts[:, 0]))) - 3)
    y_min = max(0, int(math.floor(np.min(pts[:, 1]))) - 3)
    x_max = min(w, int(math.ceil(np.max(pts[:, 0]))) + 3)
    y_max = min(h, int(math.ceil(np.max(pts[:, 1]))) + 3)
    if x_max <= x_min or y_max <= y_min:
        return

    rw, rh = x_max - x_min, y_max - y_min
    local_pts = pts - np.array([x_min, y_min], dtype=np.float64)

    mask = np.zeros((rh, rw), dtype=np.uint8)
    cv2.fillPoly(mask, [_to_cv_pts(local_pts)], 255, lineType=cv2.LINE_AA)

    patch = np.empty((rh, rw, 3), dtype=np.uint8)
    patch[:, :] = fill

    if shadow_color is not None:
        lit_mask = np.zeros((rh, rw), dtype=np.uint8)
        cv2.fillPoly(lit_mask, [_to_cv_pts(local_pts - np.array(shadow_shift))], 255, lineType=cv2.LINE_AA)
        patch[(mask > 127) & (lit_mask < 128)] = shadow_color

    if highlight_color is not None:
        core_mask = np.zeros((rh, rw), dtype=np.uint8)
        cv2.fillPoly(core_mask, [_to_cv_pts(local_pts - np.array(highlight_shift))], 255, lineType=cv2.LINE_AA)
        patch[(mask > 127) & (core_mask < 128)] = highlight_color

    roi = img[y_min:y_max, x_min:x_max]
    alpha = (mask.astype(np.float32) / 255.0)[..., None]
    roi[:] = np.clip(roi.astype(np.float32) * (1.0 - alpha) + patch.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

    if outline is not None and thickness > 0:
        cv2.polylines(
            img, [_to_cv_pts(pts)], isClosed=True, color=outline,
            thickness=max(1, int(round(thickness))), lineType=cv2.LINE_AA,
        )


def _build_limb_poly(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    r0: float,
    r1: float,
    r2: float,
    cap_start: bool = True,
    cap_end: bool = False,
) -> np.ndarray:
    """Build a continuous non-twisting bent 2-segment tube polygon (p0 -> p1 -> p2)."""
    d1 = p1 - p0
    u1 = d1 / max(float(np.linalg.norm(d1)), 1e-6)
    n1 = np.array([-u1[1], u1[0]])

    d2 = p2 - p1
    u2 = d2 / max(float(np.linalg.norm(d2)), 1e-6)
    n2 = np.array([-u2[1], u2[0]])

    def side_joint_pts(sign: float) -> List[np.ndarray]:
        sn1, sn2 = sign * n1, sign * n2
        dot_in = float(np.dot(sn1, u2))
        if abs(dot_in) < 1e-4 and float(np.dot(u1, u2)) > 0:
            return [p1 + r1 * sn1]
        if dot_in > 0:
            b = sn1 + sn2
            bn = float(np.linalg.norm(b))
            if bn < 1e-4:
                return [p1 + r1 * sn1]
            b = b / bn
            cos_half = max(0.35, float(np.dot(b, sn1)))
            miter = min(r1 / cos_half, r1 * 1.55)
            return [p1 + miter * b]
        a1 = math.atan2(sn1[1], sn1[0])
        a2 = math.atan2(sn2[1], sn2[0])
        diff = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi
        return [p1 + r1 * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(a1, a1 + diff, 5)]

    pts: List[np.ndarray] = [p0 + r0 * n1]
    pts.extend(side_joint_pts(+1.0))
    pts.append(p2 + r2 * n2)
    if cap_end:
        a_start = math.atan2(n2[1], n2[0])
        for a in np.linspace(a_start, a_start - math.pi, 6)[1:-1]:
            pts.append(p2 + r2 * np.array([math.cos(a), math.sin(a)]))
    pts.append(p2 - r2 * n2)
    pts.extend(reversed(side_joint_pts(-1.0)))
    pts.append(p0 - r0 * n1)
    if cap_start:
        a_start = math.atan2(-n1[1], -n1[0])
        a_mid = math.atan2(-u1[1], -u1[0])
        diff1 = (a_mid - a_start + math.pi) % (2 * math.pi) - math.pi
        for a in np.linspace(a_start, a_start + 2 * diff1, 6)[1:-1]:
            pts.append(p0 + r0 * np.array([math.cos(a), math.sin(a)]))
    return np.asarray(pts, dtype=np.float64)


# =============================================================================
# 2. RIG DATACLASSES: EXPRESSION & POSE + INTERPOLATION
# =============================================================================

@dataclass
class FaceExpression:
    """Animatable facial controls for eyes, gaze, brows, mouth, and blush."""
    eye_open_left: float = 1.0         # 0.0 (closed blink) .. 1.0 (normal) .. 1.3 (wide)
    eye_open_right: float = 1.0
    gaze_x: float = 0.0                # -1.0 (left) .. +1.0 (right)
    gaze_y: float = 0.0                # -1.0 (up) .. +1.0 (down)
    eyebrow_left: float = 0.0          # -1.0 (furrowed) .. +1.0 (raised)
    eyebrow_right: float = 0.0
    eyebrow_tilt_left: float = 0.0     # degrees tilt
    eyebrow_tilt_right: float = 0.0
    mouth_open: float = 0.0            # 0.0 (closed) .. 1.0 (wide singing)
    mouth_smile: float = 0.5           # -1.0 (frown) .. +1.0 (big grin)
    mouth_shape: str = "auto"          # "auto", "smile", "smirk", "o_sing", "wide_sing", "flat"
    cheek_blush: float = 0.0           # 0.0 .. 1.0


@dataclass
class BeatlePose:
    """
    Full-body hierarchical 2D skeletal rig.
    Angle conventions:
      - body_tilt / torso_bend / head_tilt: degrees (+ leans viewer-right, - leans viewer-left)
      - shoulder_angle: 0 = arm down at side, +90 = horizontal out, +150 = raised high, -25 = across chest
      - elbow_angle: + bends forearm outward/upward, - bends forearm inward toward chest
      - hip_angle / knee_angle: 0 = straight down, + swings leg outward, - swings leg inward
    """
    body_tilt: float = 0.0
    bounce_y: float = 0.0
    hip_shift_x: float = 0.0
    torso_bend: float = 0.0

    head_tilt: float = 0.0
    head_turn: float = 0.0             # -1.0 (viewer left) .. +1.0 (viewer right)
    head_bob: float = 0.0

    left_shoulder_angle: float = 14.0
    left_elbow_angle: float = -8.0
    left_wrist_angle: float = 0.0
    left_hand_pose: str = "relaxed"    # "relaxed", "wave", "peace", "point", "fist", "hold"

    right_shoulder_angle: float = 14.0
    right_elbow_angle: float = -8.0
    right_wrist_angle: float = 0.0
    right_hand_pose: str = "relaxed"

    left_hip_angle: float = 5.0
    left_knee_angle: float = -3.0
    left_ankle_angle: float = 0.0

    right_hip_angle: float = 5.0
    right_knee_angle: float = -3.0
    right_ankle_angle: float = 0.0

    prop: Optional[str] = None         # None, "guitar", "bass", "drumsticks", "mic"
    wear_hat: bool = False
    glasses: Optional[bool] = None     # None = use style default; True/False overrides


def _lerp_dataclass(a, b, t: float, easing: str = "ease_in_out"):
    u = apply_easing(t, easing)
    kwargs = {}
    for f in fields(a):
        va, vb = getattr(a, f.name), getattr(b, f.name)
        if isinstance(va, (int, float)) and not isinstance(va, bool) and isinstance(vb, (int, float)):
            kwargs[f.name] = _lerp(float(va), float(vb), u)
        else:
            kwargs[f.name] = va if u < 0.5 else vb
    return type(a)(**kwargs)


def lerp_pose(pose_a: BeatlePose, pose_b: BeatlePose, t: float, easing: str = "ease_in_out") -> BeatlePose:
    """Smoothly interpolate between two BeatlePose instances."""
    return _lerp_dataclass(pose_a, pose_b, t, easing)


def lerp_expression(expr_a: FaceExpression, expr_b: FaceExpression, t: float, easing: str = "ease_in_out") -> FaceExpression:
    """Smoothly interpolate between two FaceExpression instances."""
    return _lerp_dataclass(expr_a, expr_b, t, easing)


# =============================================================================
# 3. CHARACTER PROFILES & 3 STYLE REGISTRIES (DRY DATA-DRIVEN DESIGN)
# =============================================================================

@dataclass(frozen=True)
class BeatleProfile:
    name: str
    display_name: str
    height_scale: float
    shoulder_half_w: float
    waist_half_w: float
    hip_half_w: float
    skin: ColorBGR
    hair: ColorBGR
    iris: ColorBGR
    chin_y: float
    cheek_x: float
    jaw_x: float
    hollow_cheeks: bool
    nose_style: str
    eye_aspect: float
    eye_droop: float
    brow_thickness: float
    hair_style: str
    has_silver_streak: bool
    has_rings: bool
    handedness: str


BEATLE_PROFILES: Dict[str, BeatleProfile] = {
    "john": BeatleProfile(
        name="john", display_name="John Lennon", height_scale=1.01,
        shoulder_half_w=35.0, waist_half_w=25.0, hip_half_w=15.0,
        skin=(196, 218, 246), hair=(42, 62, 102), iris=(42, 68, 108),
        chin_y=43.0, cheek_x=34.0, jaw_x=23.0, hollow_cheeks=False,
        nose_style="aquiline", eye_aspect=0.78, eye_droop=-0.08,
        brow_thickness=3.5, hair_style="john",
        has_silver_streak=False, has_rings=False, handedness="right",
    ),
    "paul": BeatleProfile(
        name="paul", display_name="Paul McCartney", height_scale=1.00,
        shoulder_half_w=34.0, waist_half_w=24.0, hip_half_w=14.5,
        skin=(202, 223, 249), hair=(32, 40, 56), iris=(45, 72, 110),
        chin_y=40.0, cheek_x=34.5, jaw_x=25.5, hollow_cheeks=False,
        nose_style="button", eye_aspect=1.18, eye_droop=0.05,
        brow_thickness=3.2, hair_style="paul",
        has_silver_streak=False, has_rings=False, handedness="left",
    ),
    "george": BeatleProfile(
        name="george", display_name="George Harrison", height_scale=1.03,
        shoulder_half_w=34.5, waist_half_w=22.5, hip_half_w=14.0,
        skin=(184, 208, 238), hair=(26, 32, 44), iris=(35, 50, 75),
        chin_y=43.0, cheek_x=35.5, jaw_x=21.0, hollow_cheeks=True,
        nose_style="angular", eye_aspect=0.80, eye_droop=-0.05,
        brow_thickness=4.4, hair_style="george",
        has_silver_streak=False, has_rings=False, handedness="right",
    ),
    "ringo": BeatleProfile(
        name="ringo", display_name="Ringo Starr", height_scale=0.92,
        shoulder_half_w=34.5, waist_half_w=26.5, hip_half_w=15.5,
        skin=(192, 214, 244), hair=(36, 44, 58), iris=(205, 138, 52),
        chin_y=38.0, cheek_x=35.5, jaw_x=29.0, hollow_cheeks=False,
        nose_style="bulbous", eye_aspect=1.08, eye_droop=0.14,
        brow_thickness=4.0, hair_style="ringo",
        has_silver_streak=True, has_rings=True, handedness="right",
    ),
}


@dataclass(frozen=True)
class OutfitSpec:
    style: str
    outline: ColorBGR
    outline_thick: float
    cel_shadow: bool
    pop_eye_accent: bool
    hair_shag: float
    jacket: ColorBGR
    jacket_style: str          # "mod_suit", "sgt_pepper", "open_blazer", "pea_coat", "striped_blazer"
    jacket_trim: ColorBGR
    jacket_stripe: Optional[ColorBGR] = None
    shirt: ColorBGR = (242, 244, 248)
    shirt_flower: Optional[ColorBGR] = None
    neck_style: str = "tie"    # "tie", "turtleneck", "mandarin", "open_collar"
    tie_color: ColorBGR = (30, 30, 34)
    tie_stripe: Optional[ColorBGR] = None
    lapel_flower: Optional[ColorBGR] = None
    sgt_rope: Optional[ColorBGR] = None
    pants: ColorBGR = (78, 54, 42)
    pants_stripes: Tuple[ColorBGR, ...] = ()
    ankle_flare: float = 9.5
    boot_color: ColorBGR = (32, 32, 36)
    boot_scale: float = 1.0
    facial_hair: str = "none"  # "none", "walrus", "neat", "fu_manchu", "beard", "goatee"
    default_glasses: bool = False
    hat_color: ColorBGR = (70, 180, 140)
    hat_trim: ColorBGR = (45, 200, 245)


STYLE_NAMES: Tuple[str, ...] = ("classic_cartoon", "sgt_pepper", "yellow_sub")
BEATLE_NAMES: Tuple[str, ...] = ("john", "paul", "george", "ringo")

OUTFIT_REGISTRY: Dict[Tuple[str, str], OutfitSpec] = {
    # Style 1: 1965 Classic Beatles Cartoon / Ed Sullivan Mod Suits
    ("john", "classic_cartoon"): OutfitSpec(
        style="classic_cartoon", outline=(26, 22, 24), outline_thick=2.2,
        cel_shadow=True, pop_eye_accent=False, hair_shag=1.0,
        jacket=(92, 62, 46), jacket_style="mod_suit", jacket_trim=(64, 42, 30),
        shirt=(242, 244, 248), neck_style="tie", tie_color=(28, 28, 32),
        pants=(76, 50, 38), ankle_flare=9.5,
    ),
    ("paul", "classic_cartoon"): OutfitSpec(
        style="classic_cartoon", outline=(26, 22, 24), outline_thick=2.2,
        cel_shadow=True, pop_eye_accent=False, hair_shag=1.0,
        jacket=(92, 62, 46), jacket_style="mod_suit", jacket_trim=(64, 42, 30),
        shirt=(242, 244, 248), neck_style="tie", tie_color=(28, 28, 32),
        pants=(76, 50, 38), ankle_flare=9.5,
    ),
    ("george", "classic_cartoon"): OutfitSpec(
        style="classic_cartoon", outline=(26, 22, 24), outline_thick=2.2,
        cel_shadow=True, pop_eye_accent=False, hair_shag=1.04,
        jacket=(185, 138, 86), jacket_style="mod_suit", jacket_trim=(135, 98, 56),
        shirt=(74, 42, 30), neck_style="turtleneck",
        pants=(74, 48, 36), ankle_flare=9.5,
    ),
    ("ringo", "classic_cartoon"): OutfitSpec(
        style="classic_cartoon", outline=(26, 22, 24), outline_thick=2.2,
        cel_shadow=True, pop_eye_accent=False, hair_shag=1.02,
        jacket=(185, 138, 86), jacket_style="mod_suit", jacket_trim=(135, 98, 56),
        shirt=(74, 42, 30), neck_style="turtleneck",
        pants=(74, 48, 36), ankle_flare=9.5,
    ),

    # Style 2: 1967 Sgt. Pepper's Lonely Hearts Club Band
    ("john", "sgt_pepper"): OutfitSpec(
        style="sgt_pepper", outline=(24, 20, 22), outline_thick=2.3,
        cel_shadow=True, pop_eye_accent=False, hair_shag=1.18,
        jacket=(55, 220, 175), jacket_style="sgt_pepper", jacket_trim=(40, 185, 245),
        shirt=(40, 180, 140), neck_style="mandarin",
        sgt_rope=(35, 135, 248), pants=(50, 205, 162),
        pants_stripes=((35, 135, 248),), ankle_flare=10.5,
        facial_hair="walrus", default_glasses=True,
        hat_color=(55, 210, 170), hat_trim=(35, 135, 248),
    ),
    ("paul", "sgt_pepper"): OutfitSpec(
        style="sgt_pepper", outline=(24, 20, 22), outline_thick=2.3,
        cel_shadow=True, pop_eye_accent=False, hair_shag=1.16,
        jacket=(232, 182, 95), jacket_style="sgt_pepper", jacket_trim=(45, 45, 52),
        shirt=(210, 160, 80), neck_style="mandarin",
        sgt_rope=(165, 95, 245), pants=(222, 172, 88),
        pants_stripes=((165, 95, 245),), ankle_flare=10.5,
        facial_hair="neat",
        hat_color=(225, 175, 90), hat_trim=(165, 95, 245),
    ),
    ("george", "sgt_pepper"): OutfitSpec(
        style="sgt_pepper", outline=(24, 20, 22), outline_thick=2.3,
        cel_shadow=True, pop_eye_accent=False, hair_shag=1.22,
        jacket=(38, 138, 245), jacket_style="sgt_pepper", jacket_trim=(55, 205, 245),
        shirt=(35, 115, 220), neck_style="mandarin",
        sgt_rope=(60, 218, 145), pants=(36, 128, 232),
        pants_stripes=((60, 218, 145),), ankle_flare=10.5,
        facial_hair="walrus",
        hat_color=(38, 135, 238), hat_trim=(60, 218, 145),
    ),
    ("ringo", "sgt_pepper"): OutfitSpec(
        style="sgt_pepper", outline=(24, 20, 22), outline_thick=2.3,
        cel_shadow=True, pop_eye_accent=False, hair_shag=1.16,
        jacket=(145, 78, 238), jacket_style="sgt_pepper", jacket_trim=(235, 185, 100),
        shirt=(125, 65, 215), neck_style="mandarin",
        sgt_rope=(235, 180, 95), pants=(138, 72, 225),
        pants_stripes=((235, 180, 95),), ankle_flare=10.5,
        facial_hair="walrus",
        hat_color=(145, 78, 235), hat_trim=(235, 180, 95),
    ),

    # Style 3: 1968 Yellow Submarine Pop-Art
    ("john", "yellow_sub"): OutfitSpec(
        style="yellow_sub", outline=(18, 16, 20), outline_thick=2.8,
        cel_shadow=True, pop_eye_accent=True, hair_shag=1.35,
        jacket=(38, 36, 42), jacket_style="open_blazer", jacket_trim=(55, 55, 65),
        shirt=(72, 188, 65), shirt_flower=(185, 115, 248), neck_style="open_collar",
        pants=(152, 65, 125), pants_stripes=((55, 55, 235), (60, 220, 245)),
        ankle_flare=14.5, boot_scale=1.15,
        facial_hair="fu_manchu", default_glasses=True,
        hat_color=(152, 65, 125), hat_trim=(60, 220, 245),
    ),
    ("paul", "yellow_sub"): OutfitSpec(
        style="yellow_sub", outline=(18, 16, 20), outline_thick=2.8,
        cel_shadow=True, pop_eye_accent=True, hair_shag=1.28,
        jacket=(138, 56, 108), jacket_style="mod_suit", jacket_trim=(95, 36, 76),
        shirt=(115, 52, 34), neck_style="tie",
        tie_color=(45, 55, 228), tie_stripe=(55, 218, 245),
        lapel_flower=(160, 105, 245),
        pants=(145, 192, 218), ankle_flare=14.0, boot_scale=1.15,
        facial_hair="none",
        hat_color=(138, 56, 108), hat_trim=(55, 218, 245),
    ),
    ("george", "yellow_sub"): OutfitSpec(
        style="yellow_sub", outline=(18, 16, 20), outline_thick=2.8,
        cel_shadow=True, pop_eye_accent=True, hair_shag=1.36,
        jacket=(48, 74, 116), jacket_style="pea_coat", jacket_trim=(72, 175, 60),
        shirt=(152, 152, 42), neck_style="turtleneck",
        pants=(34, 34, 38), ankle_flare=14.0, boot_scale=1.15,
        facial_hair="beard",
        hat_color=(48, 74, 116), hat_trim=(72, 175, 60),
    ),
    ("ringo", "yellow_sub"): OutfitSpec(
        style="yellow_sub", outline=(18, 16, 20), outline_thick=2.8,
        cel_shadow=True, pop_eye_accent=True, hair_shag=1.26,
        jacket=(52, 54, 218), jacket_style="striped_blazer", jacket_trim=(108, 42, 32),
        jacket_stripe=(108, 42, 32),
        shirt=(45, 142, 245), neck_style="tie",
        tie_color=(145, 55, 155), tie_stripe=(55, 55, 235),
        pants=(152, 152, 158), pants_stripes=((55, 220, 245), (50, 50, 225)),
        ankle_flare=14.0, boot_scale=1.15,
        facial_hair="goatee",
        hat_color=(52, 54, 218), hat_trim=(55, 220, 245),
    ),
}


# =============================================================================
# 4. CHARACTER RENDERER
# =============================================================================

class _BeatleRenderer:
    """Stateless OpenCV renderer taking (Profile, OutfitSpec, Pose, Expression)."""

    def __init__(self, profile: BeatleProfile, outfit: OutfitSpec):
        self.p = profile
        self.o = outfit

    def render(
        self,
        canvas: np.ndarray,
        x: float,
        y: float,
        scale: float = 1.0,
        pose: Optional[BeatlePose] = None,
        expr: Optional[FaceExpression] = None,
        flip_x: bool = False,
        anchor: str = "bottom",
        supersample: int = 1,
    ) -> None:
        pose = pose or BeatlePose()
        expr = expr or FaceExpression()
        if supersample > 1:
            self._render_supersampled(canvas, x, y, scale, pose, expr, flip_x, anchor, supersample)
        else:
            self._render_direct(canvas, x, y, scale, pose, expr, flip_x, anchor)

    def _render_supersampled(
        self, canvas: np.ndarray, x: float, y: float, scale: float,
        pose: BeatlePose, expr: FaceExpression, flip_x: bool, anchor: str, ss: int,
    ) -> None:
        half_w = int(math.ceil(220 * scale))
        top_h = int(math.ceil((450 if anchor == "bottom" else 240) * scale))
        bot_h = int(math.ceil((100 if anchor == "bottom" else 240) * scale))
        H, W = canvas.shape[:2]
        x0, y0 = max(0, int(x) - half_w), max(0, int(y) - top_h)
        x1, y1 = min(W, int(x) + half_w), min(H, int(y) + bot_h)
        if x1 <= x0 or y1 <= y0:
            return
        roi = canvas[y0:y1, x0:x1]
        bg_up = cv2.resize(roi, ((x1 - x0) * ss, (y1 - y0) * ss), interpolation=cv2.INTER_LINEAR)
        self._render_direct(bg_up, (x - x0) * ss, (y - y0) * ss, scale * ss, pose, expr, flip_x, anchor)
        roi[:] = cv2.resize(bg_up, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)

    def _render_direct(
        self, canvas: np.ndarray, x: float, y: float, scale: float,
        pose: BeatlePose, expr: FaceExpression, flip_x: bool, anchor: str,
    ) -> None:
        hs = self.p.height_scale
        mir = -1.0 if flip_x else 1.0
        thick = max(1.0, self.o.outline_thick * scale)
        base_y = y + (175.0 * hs * scale if anchor == "center" else 0.0)
        base_x = x

        def pts_to_world(pts: np.ndarray) -> np.ndarray:
            out = np.empty_like(pts, dtype=np.float64)
            out[:, 0] = base_x + mir * pts[:, 0] * scale
            out[:, 1] = base_y + pts[:, 1] * scale
            return out

        leg_h = 138.0 * hs
        hip_center = np.array([pose.hip_shift_x * mir, -leg_h + pose.bounce_y], dtype=np.float64)
        body_tilt = pose.body_tilt * mir
        torso_angle = body_tilt + pose.torso_bend * mir

        def rot_torso(p: np.ndarray) -> np.ndarray:
            return _rot2d(p.reshape(1, 2), torso_angle, tuple(hip_center))[0]

        def rot_body(p: np.ndarray) -> np.ndarray:
            return _rot2d(p.reshape(1, 2), body_tilt, tuple(hip_center))[0]

        torso_len = 96.0 * hs
        neck_base = rot_torso(hip_center + np.array([0.0, -torso_len - 4.0]))
        head_pivot = rot_torso(hip_center + np.array([0.0, -torso_len - 16.0]))
        head_angle = torso_angle + pose.head_tilt * mir
        head_center_local = head_pivot + _rot2d(
            np.array([[0.0, -37.0 + pose.head_bob * 6.0]]), head_angle, (0.0, 0.0)
        )[0]

        sw, hw = self.p.shoulder_half_w, self.p.hip_half_w
        sh_right = rot_torso(hip_center + np.array([-sw, -torso_len + 8.0]))
        sh_left = rot_torso(hip_center + np.array([+sw, -torso_len + 8.0]))
        hip_right = rot_body(hip_center + np.array([-hw, 4.0]))
        hip_left = rot_body(hip_center + np.array([+hw, 4.0]))

        def solve_arm(side: float, sh_pos: np.ndarray, sh_ang: float, el_ang: float, wr_ang: float):
            upper_len, fore_len = 50.0 * hs, 46.0 * hs
            a1 = math.radians(sh_ang)
            dir1 = _rot2d(np.array([[side * math.sin(a1), math.cos(a1)]]), torso_angle, (0.0, 0.0))[0]
            el_pos = sh_pos + dir1 * upper_len
            a2 = math.radians(sh_ang + el_ang)
            dir2 = _rot2d(np.array([[side * math.sin(a2), math.cos(a2)]]), torso_angle, (0.0, 0.0))[0]
            wr_pos = el_pos + dir2 * fore_len
            hand_ang = math.degrees(math.atan2(dir2[1], dir2[0])) + side * wr_ang
            return sh_pos, el_pos, wr_pos, dir2, hand_ang

        def solve_leg(side: float, hip_pos: np.ndarray, hip_ang: float, knee_ang: float, ankle_ang: float):
            thigh_len, shin_len = 62.0 * hs, 60.0 * hs
            a1 = math.radians(hip_ang)
            dir1 = _rot2d(np.array([[side * math.sin(a1), math.cos(a1)]]), body_tilt, (0.0, 0.0))[0]
            knee_pos = hip_pos + dir1 * thigh_len
            a2 = math.radians(hip_ang + knee_ang)
            dir2 = _rot2d(np.array([[side * math.sin(a2), math.cos(a2)]]), body_tilt, (0.0, 0.0))[0]
            ankle_pos = knee_pos + dir2 * shin_len
            foot_ang = body_tilt + side * (hip_ang + knee_ang + ankle_ang) * 0.4
            return hip_pos, knee_pos, ankle_pos, foot_ang

        r_arm = solve_arm(-1.0, sh_right, pose.right_shoulder_angle, pose.right_elbow_angle, pose.right_wrist_angle)
        l_arm = solve_arm(+1.0, sh_left, pose.left_shoulder_angle, pose.left_elbow_angle, pose.left_wrist_angle)
        r_leg = solve_leg(-1.0, hip_right, pose.right_hip_angle, pose.right_knee_angle, pose.right_ankle_angle)
        l_leg = solve_leg(+1.0, hip_left, pose.left_hip_angle, pose.left_knee_angle, pose.left_ankle_angle)

        # 1. Ground shadow
        jump_factor = _clamp(1.0 + pose.bounce_y / 120.0, 0.4, 1.15)
        sh_cx = int(round(base_x + mir * pose.hip_shift_x * scale))
        sh_cy = int(round(base_y + 4 * scale))
        ax_x, ax_y = max(4, int(round(46 * jump_factor * scale))), max(2, int(round(10 * jump_factor * scale)))
        if 0 <= sh_cy < canvas.shape[0] and 0 <= sh_cx < canvas.shape[1]:
            ov = canvas.copy()
            cv2.ellipse(ov, (sh_cx, sh_cy), (ax_x, ax_y), 0, 0, 360, (25, 25, 32), -1, cv2.LINE_AA)
            cv2.addWeighted(ov, 0.22, canvas, 0.78, 0.0, canvas)

        # 2. Legs & Boots
        self._draw_leg_and_boot(canvas, l_leg, +1.0, pts_to_world, scale, thick)
        self._draw_leg_and_boot(canvas, r_leg, -1.0, pts_to_world, scale, thick)

        # 3. Torso
        self._draw_torso(canvas, hip_center, torso_angle, torso_len, pts_to_world, scale, thick)

        # 4. Neck & Head
        self._draw_neck_and_head(canvas, neck_base, head_center_local, head_angle, pose, expr, mir, pts_to_world, scale, thick)

        # 5. Arms & Optional Instrument/Props
        prop = pose.prop
        if prop in ("guitar", "bass"):
            is_lefty = (self.p.handedness == "left")
            if is_lefty:
                self._draw_arm(canvas, r_arm, -1.0, pose.right_hand_pose, pts_to_world, scale, thick)
                self._draw_instrument(canvas, hip_center, torso_angle, torso_len, prop, is_lefty, pts_to_world, scale, thick)
                self._draw_arm(canvas, l_arm, +1.0, pose.left_hand_pose, pts_to_world, scale, thick)
            else:
                self._draw_arm(canvas, l_arm, +1.0, pose.left_hand_pose, pts_to_world, scale, thick)
                self._draw_instrument(canvas, hip_center, torso_angle, torso_len, prop, is_lefty, pts_to_world, scale, thick)
                self._draw_arm(canvas, r_arm, -1.0, pose.right_hand_pose, pts_to_world, scale, thick)
        else:
            self._draw_arm(canvas, r_arm, -1.0, pose.right_hand_pose, pts_to_world, scale, thick, prop=prop)
            self._draw_arm(canvas, l_arm, +1.0, pose.left_hand_pose, pts_to_world, scale, thick, prop=prop)
            if prop == "mic":
                self._draw_mic_stand(canvas, hip_center, pts_to_world, scale, thick)

    def _draw_leg_and_boot(self, canvas, leg_kin, side: float, pts_to_world, scale: float, thick: float) -> None:
        hip_p, knee_p, ankle_p, foot_ang = leg_kin
        r_hip, r_knee, r_ank = 14.0, 10.8, self.o.ankle_flare
        pant_poly = _build_limb_poly(hip_p, knee_p, ankle_p, r_hip, r_knee, r_ank, cap_start=True, cap_end=False)
        sh_col = _shade_color(self.o.pants, 0.72) if self.o.cel_shadow else None
        _draw_cel_poly(canvas, pts_to_world(pant_poly), self.o.pants, self.o.outline, thick, shadow_color=sh_col, shadow_shift=(4 * scale, 2 * scale))

        if self.o.pants_stripes:
            d1 = knee_p - hip_p
            n1 = np.array([-d1[1], d1[0]]) / max(float(np.linalg.norm(d1)), 1e-6)
            d2 = ankle_p - knee_p
            n2 = np.array([-d2[1], d2[0]]) / max(float(np.linalg.norm(d2)), 1e-6)
            for idx, stripe_col in enumerate(self.o.pants_stripes):
                frac = 0.72 - idx * 0.24
                s_pts = np.array([
                    hip_p + side * n1 * (r_hip * frac),
                    knee_p + side * ((n1 + n2) * 0.5) * (r_knee * frac),
                    ankle_p + side * n2 * (r_ank * frac),
                ])
                _draw_poly(canvas, pts_to_world(s_pts), fill=None, outline=stripe_col, thickness=max(1.5, 2.8 * scale), closed=False)

        bs = self.o.boot_scale
        boot_ctrl = np.array([
            [-side * 8.0 * bs, -4.0], [-side * 10.0 * bs, 12.0 * bs],
            [-side * 2.0 * bs, 14.5 * bs], [side * 1.0 * bs, 10.5 * bs],
            [side * 14.0 * bs, 13.5 * bs], [side * 28.0 * bs, 11.5 * bs],
            [side * 25.0 * bs, 4.0 * bs], [side * 8.0 * bs, -3.5],
        ], dtype=np.float64)
        boot_pts = _rot2d(_catmull_rom(boot_ctrl, closed=True, steps=5), foot_ang, (0.0, 0.0)) + ankle_p
        _draw_cel_poly(
            canvas, pts_to_world(boot_pts), self.o.boot_color, self.o.outline, thick,
            shadow_color=_shade_color(self.o.boot_color, 0.65), shadow_shift=(3 * scale, 2 * scale),
            highlight_color=(115, 115, 125), highlight_shift=(-3 * scale, -3 * scale),
        )

    def _draw_torso(self, canvas, hip_c: np.ndarray, angle: float, tlen: float, pts_to_world, scale: float, thick: float) -> None:
        sw, ww, hw = self.p.shoulder_half_w, self.p.waist_half_w, self.p.hip_half_w + 13.0

        def xf(pts: np.ndarray) -> np.ndarray:
            return pts_to_world(_rot2d(pts + hip_c, angle, tuple(hip_c)))

        hem_drop = 22.0 if self.o.jacket_style in ("sgt_pepper", "pea_coat") else 17.0
        torso_ctrl = [
            (-sw - 2, -tlen + 4), (-14.0, -tlen - 3), (14.0, -tlen - 3), (sw + 2, -tlen + 4),
            (ww + 3, -tlen * 0.45), (hw + 2, hem_drop), (0.0, hem_drop + 4), (-hw - 2, hem_drop), (-ww - 3, -tlen * 0.45),
        ]
        torso_poly = _catmull_rom(torso_ctrl, closed=True, steps=6)
        sh_col = _shade_color(self.o.jacket, 0.74) if self.o.cel_shadow else None
        _draw_cel_poly(canvas, xf(torso_poly), self.o.jacket, self.o.outline, thick, shadow_color=sh_col, shadow_shift=(6 * scale, 3 * scale))

        if self.o.jacket_stripe is not None:
            for sx in (-20, -10, 10, 20):
                _draw_poly(canvas, xf(np.array([[sx, -tlen + 6], [sx * 0.92, hem_drop - 2]], dtype=np.float64)), fill=None, outline=self.o.jacket_stripe, thickness=max(1.5, 3.0 * scale), closed=False)

        if self.o.neck_style in ("tie", "open_collar"):
            v_depth = -tlen + (48.0 if self.o.jacket_style == "open_blazer" else 42.0)
            if self.o.jacket_style == "open_blazer":
                shirt_v = np.array([[-15.0, -tlen - 2], [15.0, -tlen - 2], [13.0, hem_drop], [-13.0, hem_drop]], dtype=np.float64)
            else:
                shirt_v = np.array([[-13.0, -tlen - 2], [13.0, -tlen - 2], [2.5, v_depth], [-2.5, v_depth]], dtype=np.float64)
            _draw_poly(canvas, xf(shirt_v), fill=self.o.shirt, outline=self.o.outline, thickness=thick * 0.85)

            if self.o.shirt_flower is not None:
                for fx, fy, fr in ((-3.0, -tlen + 32, 6.2), (4.5, -tlen + 62, 5.5), (-4.0, -tlen + 88, 5.8)):
                    for a in range(0, 360, 72):
                        p_arr = xf(np.array([[fx + math.cos(math.radians(a)) * fr * 0.65, fy + math.sin(math.radians(a)) * fr * 0.65]]))[0]
                        cv2.circle(canvas, (int(p_arr[0]), int(p_arr[1])), max(2, int(round(fr * 0.48 * scale))), self.o.shirt_flower, -1, cv2.LINE_AA)
                    c_arr = xf(np.array([[fx, fy]]))[0]
                    cv2.circle(canvas, (int(c_arr[0]), int(c_arr[1])), max(1, int(round(fr * 0.35 * scale))), (55, 225, 250), -1, cv2.LINE_AA)
                belt = np.array([[-hw, hem_drop - 18], [hw, hem_drop - 18], [hw, hem_drop - 10], [-hw, hem_drop - 10]], dtype=np.float64)
                _draw_poly(canvas, xf(belt), fill=(45, 50, 225), outline=self.o.outline, thickness=thick * 0.8)

            if self.o.neck_style == "tie":
                tie_poly = np.array([
                    [-4.0, -tlen + 4], [4.0, -tlen + 4], [2.5, -tlen + 12], [5.5, -tlen + 46],
                    [0.0, -tlen + 55], [-5.5, -tlen + 46], [-2.5, -tlen + 12],
                ], dtype=np.float64)
                _draw_poly(canvas, xf(tie_poly), fill=self.o.tie_color, outline=self.o.outline, thickness=thick * 0.75)
                if self.o.tie_stripe is not None:
                    for ty in (-tlen + 20, -tlen + 32, -tlen + 42):
                        _draw_poly(canvas, xf(np.array([[-3.5, ty], [3.5, ty - 4]])), fill=None, outline=self.o.tie_stripe, thickness=max(1.0, 2.0 * scale), closed=False)

            for s in (-1.0, 1.0):
                lapel = np.array([[s * 13.0, -tlen - 1], [s * 24.0, -tlen + 12], [s * 16.0, -tlen + 22], [s * 20.0, -tlen + 27], [s * 4.0, v_depth + 4]], dtype=np.float64)
                _draw_poly(canvas, xf(lapel), fill=_shade_color(self.o.jacket, 0.90), outline=self.o.outline, thickness=thick * 0.8)

        elif self.o.neck_style == "turtleneck":
            tn = np.array([[-14.0, -tlen - 8], [14.0, -tlen - 8], [15.0, -tlen + 22], [0.0, -tlen + 32], [-15.0, -tlen + 22]], dtype=np.float64)
            _draw_poly(canvas, xf(tn), fill=self.o.shirt, outline=self.o.outline, thickness=thick * 0.85)
            if self.o.jacket_style == "pea_coat":
                collar = np.array([[-16.0, -tlen - 2], [16.0, -tlen - 2], [18.0, -tlen + 10], [-18.0, -tlen + 10]], dtype=np.float64)
                _draw_poly(canvas, xf(collar), fill=self.o.jacket_trim, outline=self.o.outline, thickness=thick * 0.85)
            else:
                for s in (-1.0, 1.0):
                    lapel = np.array([[s * 14.0, -tlen - 1], [s * 23.0, -tlen + 14], [s * 4.0, -tlen + 34]], dtype=np.float64)
                    _draw_poly(canvas, xf(lapel), fill=self.o.jacket_trim, outline=self.o.outline, thickness=thick * 0.8)

        elif self.o.neck_style == "mandarin":
            m_col = np.array([[-15.0, -tlen - 9], [15.0, -tlen - 9], [17.0, -tlen + 6], [-17.0, -tlen + 6]], dtype=np.float64)
            _draw_poly(canvas, xf(m_col), fill=self.o.jacket_trim, outline=self.o.outline, thickness=thick * 0.85)

        if self.o.jacket_style in ("mod_suit", "striped_blazer", "pea_coat"):
            btn_col = (60, 200, 235) if self.o.jacket_style == "pea_coat" else (30, 28, 30)
            btn_r = max(2, int(round((4.0 if self.o.jacket_style == "pea_coat" else 2.6) * scale)))
            for by in (-tlen + 46, -tlen + 64, -tlen + 82):
                bp = xf(np.array([[0.0, by]]))[0]
                cv2.circle(canvas, (int(bp[0]), int(bp[1])), btn_r, btn_col, -1, cv2.LINE_AA)
                cv2.circle(canvas, (int(bp[0]), int(bp[1])), btn_r, self.o.outline, max(1, int(round(thick * 0.5))), cv2.LINE_AA)

        if self.o.lapel_flower is not None:
            fl_c = xf(np.array([[-17.0, -tlen + 22]]))[0]
            fr = 5.5 * scale
            for a in range(0, 360, 60):
                px = fl_c[0] + math.cos(math.radians(a)) * fr * 0.7
                py = fl_c[1] + math.sin(math.radians(a)) * fr * 0.7
                cv2.circle(canvas, (int(px), int(py)), max(2, int(round(fr * 0.45))), self.o.lapel_flower, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(fl_c[0]), int(fl_c[1])), max(2, int(round(fr * 0.35))), (55, 225, 245), -1, cv2.LINE_AA)

        if self.o.jacket_style == "sgt_pepper":
            _draw_poly(canvas, xf(np.array([[0.0, -tlen + 6], [0.0, hem_drop + 2]])), fill=None, outline=self.o.outline, thickness=thick * 0.7, closed=False)
            for by in (-tlen + 18, -tlen + 33, -tlen + 48, -tlen + 63):
                _draw_poly(canvas, xf(np.array([[-16.0, by], [16.0, by]])), fill=None, outline=self.o.jacket_trim, thickness=max(2, 3.2 * scale), closed=False)
                for bx in (-16.0, 0.0, 16.0):
                    bp = xf(np.array([[bx, by]]))[0]
                    cv2.circle(canvas, (int(bp[0]), int(bp[1])), max(2, int(round(2.8 * scale))), (55, 210, 248), -1, cv2.LINE_AA)
            _draw_poly(canvas, xf(np.array([[-hw, hem_drop - 1], [0.0, hem_drop + 3], [hw, hem_drop - 1]])), fill=None, outline=self.o.jacket_trim, thickness=max(2, 3.5 * scale), closed=False)
            if self.o.sgt_rope is not None:
                rope1 = _catmull_rom([(-sw + 2, -tlen + 6), (-22, -tlen + 34), (-6, -tlen + 26), (-14, -tlen + 6)], closed=False, steps=6)
                rope2 = _catmull_rom([(-sw + 4, -tlen + 10), (-26, -tlen + 48), (-2, -tlen + 36), (-10, -tlen + 8)], closed=False, steps=6)
                for r_pts, w_r in ((rope1, 2.8), (rope2, 2.5)):
                    _draw_poly(canvas, xf(r_pts), fill=None, outline=self.o.outline, thickness=max(2, (w_r + 1.8) * scale), closed=False)
                    _draw_poly(canvas, xf(r_pts), fill=None, outline=self.o.sgt_rope, thickness=max(1.5, w_r * scale), closed=False)
            for mx, rc in ((11.0, (40, 60, 230)), (18.0, (220, 140, 40)), (25.0, (60, 190, 90))):
                rib = np.array([[mx - 2.5, -tlen + 22], [mx + 2.5, -tlen + 22], [mx + 2.5, -tlen + 31], [mx - 2.5, -tlen + 31]], dtype=np.float64)
                _draw_poly(canvas, xf(rib), fill=rc, outline=self.o.outline, thickness=max(1, thick * 0.5))
                mp = xf(np.array([[mx, -tlen + 34]]))[0]
                cv2.circle(canvas, (int(mp[0]), int(mp[1])), max(2, int(round(3.2 * scale))), (65, 215, 250), -1, cv2.LINE_AA)
                cv2.circle(canvas, (int(mp[0]), int(mp[1])), max(2, int(round(3.2 * scale))), self.o.outline, 1, cv2.LINE_AA)

    def _draw_arm(self, canvas, arm_kin, side: float, hand_pose: str, pts_to_world, scale: float, thick: float, prop: Optional[str] = None) -> None:
        sh_p, el_p, wr_p, dir2, _ = arm_kin
        sleeve_poly = _build_limb_poly(sh_p, el_p, wr_p, 11.2, 9.2, 8.2, cap_start=True, cap_end=False)
        sh_col = _shade_color(self.o.jacket, 0.74) if self.o.cel_shadow else None
        _draw_cel_poly(canvas, pts_to_world(sleeve_poly), self.o.jacket, self.o.outline, thick, shadow_color=sh_col, shadow_shift=(3 * scale, 3 * scale))

        n2 = np.array([-dir2[1], dir2[0]])
        cuff_col = self.o.jacket_trim if self.o.jacket_style in ("sgt_pepper", "pea_coat") else self.o.shirt
        cuff_back = wr_p - dir2 * 8.0
        cuff_poly = np.array([cuff_back + n2 * 8.6, wr_p + n2 * 8.2, wr_p - n2 * 8.2, cuff_back - n2 * 8.6], dtype=np.float64)
        _draw_poly(canvas, pts_to_world(cuff_poly), fill=cuff_col, outline=self.o.outline, thickness=thick * 0.8)

        if prop == "drumsticks":
            u = dir2 / max(float(np.linalg.norm(dir2)), 1e-6)
            n = np.array([-u[1], u[0]]) * side
            s_base = wr_p + u * 9.0 - n * 6.0
            s_tip = wr_p + u * 16.0 + n * 34.0 + np.array([0.0, -18.0])
            _draw_poly(canvas, pts_to_world(np.array([s_base, s_tip])), fill=None, outline=self.o.outline, thickness=max(2, 4.5 * scale), closed=False)
            _draw_poly(canvas, pts_to_world(np.array([s_base, s_tip])), fill=None, outline=(135, 195, 235), thickness=max(1.5, 2.8 * scale), closed=False)
            tip_w = pts_to_world(np.array([s_tip]))[0]
            cv2.circle(canvas, (int(tip_w[0]), int(tip_w[1])), max(2, int(round(3.2 * scale))), (155, 215, 248), -1, cv2.LINE_AA)

        self._draw_hand(canvas, wr_p, dir2, side, hand_pose, pts_to_world, scale, thick)

    def _draw_hand(self, canvas, wrist_p, dir_vec, side: float, hand_pose: str, pts_to_world, scale: float, thick: float) -> None:
        u = dir_vec / max(float(np.linalg.norm(dir_vec)), 1e-6)
        n = np.array([-u[1], u[0]]) * side

        def h2c(pts_local: np.ndarray) -> np.ndarray:
            return pts_to_world(wrist_p + pts_local[:, 0:1] * n + pts_local[:, 1:2] * u)

        if hand_pose in ("fist", "hold"):
            palm = _catmull_rom([(-6.5, 0.0), (-8.5, 7.0), (-6.5, 14.5), (0.0, 16.0), (7.5, 14.0), (8.5, 6.0), (6.0, 0.0)], closed=True, steps=4)
            _draw_cel_poly(canvas, h2c(palm), self.p.skin, self.o.outline, thick * 0.85, shadow_color=_shade_color(self.p.skin, 0.85), shadow_shift=(2 * scale, 2 * scale))
            for fx in (-3.0, 0.5, 4.0):
                _draw_poly(canvas, h2c(np.array([[fx, 8.0], [fx, 13.5]])), fill=None, outline=self.o.outline, thickness=max(1.0, thick * 0.55), closed=False)
            if self.p.has_rings:
                for rx, ry, rc in ((-3.0, 10.5, (45, 205, 250)), (3.5, 10.0, (70, 80, 235))):
                    rp = h2c(np.array([[rx, ry]]))[0]
                    cv2.circle(canvas, (int(rp[0]), int(rp[1])), max(2, int(round(2.3 * scale))), rc, -1, cv2.LINE_AA)
            return

        palm = _catmull_rom([(-6.0, 0.0), (-8.5, 8.0), (-6.5, 14.0), (6.5, 14.0), (8.0, 8.0), (5.5, 0.0)], closed=True, steps=4)
        _draw_cel_poly(canvas, h2c(palm), self.p.skin, self.o.outline, thick * 0.82, shadow_color=_shade_color(self.p.skin, 0.86), shadow_shift=(2 * scale, 2 * scale))
        thumb = np.array([[-6.5, 4.0], [-12.0, 9.0], [-10.5, 13.5], [-5.5, 10.0]], dtype=np.float64)
        _draw_poly(canvas, h2c(thumb), fill=self.p.skin, outline=self.o.outline, thickness=thick * 0.78)

        if hand_pose == "wave":
            fingers = [(-5.5, 13.0, -8.5, 25.0), (-1.8, 13.5, -2.5, 27.5), (2.0, 13.5, 3.2, 26.5), (5.5, 12.5, 8.5, 22.5)]
        elif hand_pose == "peace":
            fingers = [(-4.0, 13.0, -7.5, 27.5), (1.5, 13.5, 5.5, 27.5), (4.0, 11.5, 4.0, 15.5), (6.5, 10.5, 6.5, 14.0)]
        elif hand_pose == "point":
            fingers = [(-3.5, 13.0, -4.5, 27.5), (0.5, 12.0, 0.5, 15.5), (3.5, 11.5, 3.5, 15.0), (6.0, 10.5, 6.0, 13.5)]
        else:
            fingers = [(-5.0, 13.0, -6.0, 22.0), (-1.5, 13.5, -1.8, 23.5), (2.0, 13.5, 2.2, 22.5), (5.2, 12.5, 5.8, 19.5)]

        for x0, y0, x1, y1 in fingers:
            d = np.array([x1 - x0, y1 - y0])
            ln = max(float(np.linalg.norm(d)), 1e-6)
            nv = np.array([-d[1], d[0]]) / ln * 2.1
            fpoly = np.array([
                [x0 - nv[0], y0 - nv[1]], [x1 - nv[0] * 0.8, y1 - nv[1] * 0.8],
                [x1 + d[0] / ln * 1.6, y1 + d[1] / ln * 1.6], [x1 + nv[0] * 0.8, y1 + nv[1] * 0.8], [x0 + nv[0], y0 + nv[1]],
            ], dtype=np.float64)
            _draw_poly(canvas, h2c(fpoly), fill=self.p.skin, outline=self.o.outline, thickness=thick * 0.72)

        if self.p.has_rings:
            for rx, ry, rc in ((-5.2, 16.5, (45, 205, 250)), (2.0, 17.5, (75, 75, 235)), (5.5, 15.5, (235, 195, 55))):
                rp = h2c(np.array([[rx, ry]]))[0]
                cv2.circle(canvas, (int(rp[0]), int(rp[1])), max(2, int(round(2.1 * scale))), rc, -1, cv2.LINE_AA)

    def _draw_neck_and_head(self, canvas, neck_base, head_c, head_angle, pose, expr, mir, pts_to_world, scale, thick) -> None:
        n_dir = head_c - neck_base
        nu = n_dir / max(float(np.linalg.norm(n_dir)), 1e-6)
        nn = np.array([-nu[1], nu[0]])
        neck_top = head_c + nu * 14.0
        neck_poly = np.array([neck_base - nn * 11.0, neck_top - nn * 10.0, neck_top + nn * 10.0, neck_base + nn * 11.0], dtype=np.float64)
        _draw_cel_poly(canvas, pts_to_world(neck_poly), self.p.skin, self.o.outline, thick * 0.9, shadow_color=_shade_color(self.p.skin, 0.84), shadow_shift=(0, 6 * scale))

        turn = _clamp(pose.head_turn * mir, -1.0, 1.0)

        def hx(pts: np.ndarray) -> np.ndarray:
            return pts_to_world(_rot2d(pts, head_angle, (0.0, 0.0)) + head_c)

        shag = self.o.hair_shag
        back_w = 39.0 + 4.0 * (shag - 1.0)
        nape_w = 24.0 + 18.0 * (shag - 1.0)
        back_drop = 20.0 + 34.0 * (shag - 1.0)
        back_hair = _catmull_rom([
            (-back_w * 0.85, -36.0), (0.0, -56.0 - 5.0 * (shag - 1.0)), (back_w * 0.85, -36.0),
            (back_w, -2.0), (nape_w + 5.0, 16.0), (nape_w, back_drop),
            (0.0, back_drop - 5.0), (-nape_w, back_drop), (-nape_w - 5.0, 16.0), (-back_w, -2.0),
        ], closed=True, steps=5)
        _draw_cel_poly(canvas, hx(back_hair), self.p.hair, self.o.outline, thick, shadow_color=_shade_color(self.p.hair, 0.68), shadow_shift=(5 * scale, 4 * scale))

        for es in (-1.0, 1.0):
            ear_x = es * (34.0 - max(0.0, es * turn) * 6.0 - max(0.0, -es * turn) * 2.0)
            ear_scale_x = 1.0 - max(0.0, es * turn) * 0.45
            ear_pts = np.array([
                [ear_x, -9.0], [ear_x + es * 8.5 * ear_scale_x, -6.0],
                [ear_x + es * 9.0 * ear_scale_x, 5.0], [ear_x + es * 4.5 * ear_scale_x, 12.0], [ear_x - es * 1.0, 9.0],
            ], dtype=np.float64)
            _draw_poly(canvas, hx(_catmull_rom(ear_pts, closed=True, steps=4)), fill=_shade_color(self.p.skin, 0.94), outline=self.o.outline, thickness=thick * 0.85)

        cx, jx, cy = self.p.cheek_x, self.p.jaw_x, self.p.chin_y
        jaw_shift = turn * 4.0
        if self.p.hollow_cheeks:
            face_ctrl = [
                (-33.0, -34.0), (0.0, -45.0), (33.0, -34.0), (cx + jaw_shift * 0.3, -4.0),
                (jx + 4.0 + jaw_shift * 0.5, 14.0), (jx + jaw_shift * 0.7, 27.0), (jaw_shift, cy),
                (-jx + jaw_shift * 0.7, 27.0), (-jx - 4.0 + jaw_shift * 0.5, 14.0), (-cx + jaw_shift * 0.3, -4.0),
            ]
        else:
            face_ctrl = [
                (-33.0, -34.0), (0.0, -45.0), (33.0, -34.0), (cx + jaw_shift * 0.3, -2.0),
                (jx + 3.0 + jaw_shift * 0.5, 19.0), (jx * 0.62 + jaw_shift * 0.8, cy - 5.0), (jaw_shift, cy),
                (-jx * 0.62 + jaw_shift * 0.8, cy - 5.0), (-jx - 3.0 + jaw_shift * 0.5, 19.0), (-cx + jaw_shift * 0.3, -2.0),
            ]
        _draw_cel_poly(canvas, hx(_catmull_rom(face_ctrl, closed=True, steps=5)), self.p.skin, self.o.outline, thick, shadow_color=_shade_color(self.p.skin, 0.88), shadow_shift=(6 * scale, 5 * scale))

        if self.p.hollow_cheeks:
            for cs in (-1.0, 1.0):
                cb = np.array([[cs * 27.0 + jaw_shift * 0.4, 9.0], [cs * 19.0 + jaw_shift * 0.5, 17.0]], dtype=np.float64)
                _draw_poly(canvas, hx(cb), fill=None, outline=_shade_color(self.p.skin, 0.72), thickness=max(1.0, 1.6 * scale), closed=False)

        fx_shift = turn * 10.5
        if expr.cheek_blush > 0.05:
            blush_col = _blend_color(self.p.skin, (130, 130, 245), _clamp(expr.cheek_blush, 0.0, 1.0) * 0.55)
            for bs in (-1.0, 1.0):
                bp = hx(np.array([[fx_shift + bs * 20.0, 10.0]]))[0]
                cv2.ellipse(canvas, (int(bp[0]), int(bp[1])), (max(2, int(round(7 * scale))), max(2, int(round(4 * scale)))), head_angle, 0, 360, blush_col, -1, cv2.LINE_AA)

        self._draw_mouth(canvas, fx_shift, expr, hx, scale, thick)
        self._draw_eyes(canvas, fx_shift, turn, head_angle, expr, hx, scale, thick)
        self._draw_eyebrows(canvas, fx_shift, turn, expr, hx, scale, thick)
        self._draw_nose(canvas, turn, hx, scale, thick)
        self._draw_facial_hair(canvas, fx_shift, turn, expr, hx, scale, thick)
        self._draw_front_hair(canvas, turn, shag, hx, scale, thick)

        use_glasses = self.o.default_glasses if pose.glasses is None else pose.glasses
        if use_glasses:
            self._draw_glasses(canvas, fx_shift, turn, head_angle, hx, scale, thick)
        if pose.wear_hat:
            self._draw_hat(canvas, turn, hx, scale, thick)

    def _draw_eyes(self, canvas, fx_shift, turn, head_angle, expr, hx, scale, thick) -> None:
        eye_y = -4.0
        eye_sep = 14.0 * (1.0 - 0.16 * abs(turn))
        for es in (-1.0, 1.0):
            open_amt = _clamp(expr.eye_open_right if es < 0 else expr.eye_open_left, 0.0, 1.4)
            ex = fx_shift + es * eye_sep
            persp_w = 1.0 - max(0.0, es * turn) * 0.22
            ew = 8.4 * persp_w
            eh = 7.2 * self.p.eye_aspect * open_amt

            if self.o.pop_eye_accent:
                ring_col = (55, 48, 56) if self.p.name in ("paul", "ringo") else _shade_color(self.p.skin, 0.74)
                rc = hx(np.array([[ex, eye_y]]))[0]
                cv2.ellipse(
                    canvas, (int(rc[0]), int(rc[1])),
                    (max(2, int(round((ew + 3.2) * scale))), max(2, int(round((max(3.5, 7.2 * self.p.eye_aspect) + 2.8) * scale)))),
                    head_angle, 0, 360, ring_col, -1, cv2.LINE_AA,
                )

            if open_amt < 0.18:
                lid = _catmull_rom([(ex - ew, eye_y + 1.0), (ex, eye_y + 4.5), (ex + ew, eye_y + 1.0)], closed=False, steps=5)
                _draw_poly(canvas, hx(lid), fill=None, outline=self.o.outline, thickness=max(1.5, thick * 1.1), closed=False)
                continue

            droop_y = self.p.eye_droop * 6.0 * es
            sclera_poly = _catmull_rom([
                (ex - ew, eye_y - droop_y * 0.4), (ex, eye_y - eh),
                (ex + ew, eye_y + droop_y * 0.4), (ex, eye_y + eh * 0.92),
            ], closed=True, steps=5)
            _draw_poly(canvas, hx(sclera_poly), fill=(250, 250, 252), outline=None, thickness=0)

            gx = _clamp(expr.gaze_x, -1.0, 1.0) * ew * 0.36
            gy = _clamp(expr.gaze_y, -1.0, 1.0) * min(eh, 5.0) * 0.35
            ic = hx(np.array([[ex + gx, eye_y + gy]]))[0]
            ir_r = max(2, int(round(min(4.6, eh * 0.78) * scale)))
            pu_r = max(1, int(round(ir_r * 0.56)))
            cv2.circle(canvas, (int(ic[0]), int(ic[1])), ir_r, self.p.iris, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(ic[0]), int(ic[1])), pu_r, (18, 16, 18), -1, cv2.LINE_AA)
            glint = hx(np.array([[ex + gx - 1.8, eye_y + gy - 1.8]]))[0]
            cv2.circle(canvas, (int(glint[0]), int(glint[1])), max(1, int(round(1.5 * scale))), (255, 255, 255), -1, cv2.LINE_AA)

            _draw_poly(canvas, hx(sclera_poly), fill=None, outline=self.o.outline, thickness=thick * 0.75)
            upper_lid = _catmull_rom([(ex - ew - 1.0, eye_y - droop_y * 0.4), (ex, eye_y - eh - 0.5), (ex + ew + 1.0, eye_y + droop_y * 0.4)], closed=False, steps=5)
            _draw_poly(canvas, hx(upper_lid), fill=None, outline=self.o.outline, thickness=max(1.5, thick * 1.15), closed=False)

    def _draw_eyebrows(self, canvas, fx_shift, turn, expr, hx, scale, thick) -> None:
        for es in (-1.0, 1.0):
            raise_amt = expr.eyebrow_right if es < 0 else expr.eyebrow_left
            tilt_deg = expr.eyebrow_tilt_right if es < 0 else expr.eyebrow_tilt_left
            bx = fx_shift + es * 14.5 * (1.0 - 0.16 * abs(turn))
            by = -15.5 - _clamp(raise_amt, -1.0, 1.5) * 5.0
            bw = 9.5 * (1.0 - max(0.0, es * turn) * 0.2)
            bt = self.p.brow_thickness * 0.5
            arch = 2.0 if self.p.name == "paul" else (-0.8 if self.p.name == "george" else 0.8)
            brow_pts = np.array([
                [-bw, -bt * 0.7], [0.0, -bt - arch], [bw, -bt * 0.5],
                [bw, bt * 0.5], [0.0, bt * 0.7 - arch * 0.6], [-bw, bt * 0.7],
            ], dtype=np.float64)
            brow_pts = _rot2d(brow_pts, es * tilt_deg, (0.0, 0.0)) + np.array([bx, by])
            _draw_poly(canvas, hx(brow_pts), fill=_shade_color(self.p.hair, 0.75), outline=self.o.outline, thickness=thick * 0.55)

    def _draw_nose(self, canvas, turn, hx, scale, thick) -> None:
        nx = turn * 14.5
        d = 1.0 if turn >= 0 else -1.0
        ns = self.p.nose_style
        if ns == "bulbous":
            npoly = _catmull_rom([
                (nx - 4.0, -3.0), (nx + 4.5, -3.0), (nx + 9.5 + turn * 2.5, 6.0), (nx + 8.5 + turn * 2.5, 14.0),
                (nx + turn * 1.5, 16.5), (nx - 8.0 + turn * 2.0, 13.5), (nx - 9.0 + turn * 2.0, 6.0),
            ], closed=True, steps=5)
            _draw_cel_poly(
                canvas, hx(npoly), _blend_color(self.p.skin, (170, 175, 240), 0.22),
                self.o.outline, thick * 0.9,
                shadow_color=_shade_color(self.p.skin, 0.82), shadow_shift=(3 * scale, 4 * scale),
                highlight_color=(225, 236, 252), highlight_shift=(-3 * scale, -3 * scale),
            )
            hp = hx(np.array([[nx - 2.5 + turn * 1.5, 6.5]]))[0]
            cv2.circle(canvas, (int(hp[0]), int(hp[1])), max(1, int(round(2.2 * scale))), (235, 242, 255), -1, cv2.LINE_AA)
        elif ns == "aquiline":
            bridge = _catmull_rom([(nx - 1.5 * d, -6.0), (nx + 2.0 * d, 3.0), (nx + 4.5 * d, 11.5), (nx - 1.5 * d, 13.5), (nx - 4.5 * d, 11.0)], closed=False, steps=5)
            _draw_poly(canvas, hx(bridge), fill=_shade_color(self.p.skin, 0.92), outline=None, thickness=0)
            _draw_poly(canvas, hx(bridge), fill=None, outline=self.o.outline, thickness=thick * 0.85, closed=False)
        elif ns == "angular":
            bridge = np.array([[nx - 1.0 * d, -6.0], [nx + 2.5 * d, 10.5], [nx - 2.5 * d, 12.5], [nx - 4.0 * d, 10.0]], dtype=np.float64)
            _draw_poly(canvas, hx(bridge), fill=_shade_color(self.p.skin, 0.92), outline=None, thickness=0)
            _draw_poly(canvas, hx(bridge[:-1]), fill=None, outline=self.o.outline, thickness=thick * 0.85, closed=False)
        else:
            tip = _catmull_rom([(nx - 4.0, 9.0), (nx + turn * 2.0, 5.5), (nx + 4.5, 9.5), (nx + turn * 1.5, 11.8), (nx - 4.0, 10.5)], closed=False, steps=4)
            _draw_poly(canvas, hx(tip), fill=None, outline=self.o.outline, thickness=thick * 0.82, closed=False)
            _draw_poly(canvas, hx(np.array([[nx - 0.5, -3.5], [nx + turn * 1.5, 4.5]])), fill=None, outline=_shade_color(self.p.skin, 0.78), thickness=max(1.0, thick * 0.6), closed=False)

    def _draw_mouth(self, canvas, fx_shift, expr, hx, scale, thick) -> None:
        mx, my = fx_shift, 23.5
        open_amt = _clamp(expr.mouth_open, 0.0, 1.2)
        smile = _clamp(expr.mouth_smile, -1.0, 1.0)
        shape = expr.mouth_shape

        if open_amt <= 0.08:
            w = 11.5
            if shape == "smirk":
                pts = _catmull_rom([(mx - w * 0.8, my + 1.0), (mx, my + 2.0), (mx + w, my - 3.5)], closed=False, steps=5)
            elif shape == "flat":
                pts = np.array([[mx - w * 0.8, my], [mx + w * 0.8, my]], dtype=np.float64)
            else:
                curve = smile * 5.5
                pts = _catmull_rom([(mx - w, my - curve * 0.6), (mx, my + curve), (mx + w, my - curve * 0.6)], closed=False, steps=6)
            _draw_poly(canvas, hx(pts), fill=None, outline=self.o.outline, thickness=max(1.5, thick * 0.95), closed=False)
            return

        if shape == "o_sing":
            rx, ry = 6.5, 6.5 + open_amt * 4.5
            top_dip, bot_drop = ry * 0.45, ry * 0.95
            m_ctrl = [(mx, my - ry * 0.55), (mx + rx, my + ry * 0.15), (mx, my + bot_drop), (mx - rx, my + ry * 0.15)]
        else:
            rx = 11.5 + smile * 2.5
            top_dip = smile * 2.0
            bot_drop = 4.0 + open_amt * 10.5
            m_ctrl = [
                (mx - rx, my - top_dip), (mx, my - top_dip * 0.3), (mx + rx, my - top_dip),
                (mx + rx * 0.75, my + bot_drop * 0.7), (mx, my + bot_drop), (mx - rx * 0.75, my + bot_drop * 0.7),
            ]

        w_mpoly = hx(_catmull_rom(m_ctrl, closed=True, steps=5))
        h_img, w_img = canvas.shape[:2]
        x0 = max(0, int(math.floor(np.min(w_mpoly[:, 0]))) - 2)
        y0 = max(0, int(math.floor(np.min(w_mpoly[:, 1]))) - 2)
        x1 = min(w_img, int(math.ceil(np.max(w_mpoly[:, 0]))) + 2)
        y1 = min(h_img, int(math.ceil(np.max(w_mpoly[:, 1]))) + 2)
        if x1 > x0 and y1 > y0:
            loc = w_mpoly - np.array([x0, y0])
            mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            cv2.fillPoly(mask, [_to_cv_pts(loc)], 255, lineType=cv2.LINE_AA)
            patch = np.empty((y1 - y0, x1 - x0, 3), dtype=np.uint8)
            patch[:, :] = (36, 26, 98)
            if shape != "o_sing":
                teeth = hx(np.array([[mx - rx, my - top_dip - 1.0], [mx + rx, my - top_dip - 1.0], [mx + rx, my + 2.8], [mx - rx, my + 2.8]])) - np.array([x0, y0])
                cv2.fillPoly(patch, [_to_cv_pts(teeth)], (246, 248, 252), lineType=cv2.LINE_AA)
            tongue = hx(_catmull_rom([
                (mx - rx * 0.65, my + bot_drop + 2.0), (mx - rx * 0.45, my + bot_drop * 0.42),
                (mx + rx * 0.45, my + bot_drop * 0.42), (mx + rx * 0.65, my + bot_drop + 2.0),
            ], closed=True, steps=4)) - np.array([x0, y0])
            cv2.fillPoly(patch, [_to_cv_pts(tongue)], (118, 108, 228), lineType=cv2.LINE_AA)
            roi = canvas[y0:y1, x0:x1]
            a = (mask.astype(np.float32) / 255.0)[..., None]
            roi[:] = np.clip(roi.astype(np.float32) * (1.0 - a) + patch.astype(np.float32) * a, 0, 255).astype(np.uint8)
            _draw_poly(canvas, w_mpoly, fill=None, outline=self.o.outline, thickness=thick * 0.85)

    def _draw_facial_hair(self, canvas, fx_shift, turn, expr, hx, scale, thick) -> None:
        fh = self.o.facial_hair
        if fh == "none":
            return
        hair_col = _shade_color(self.p.hair, 0.9)
        mx, uy = fx_shift, 17.5
        if fh == "beard":
            chin_beard = _catmull_rom([
                (-29.0 + turn * 4.0, 4.0), (-24.0 + turn * 6.0, 31.0), (turn * 4.0, self.p.chin_y + 6.0),
                (24.0 + turn * 6.0, 31.0), (29.0 + turn * 4.0, 4.0), (20.0 + turn * 8.0, 24.0),
                (mx + 10.0, 28.0 + expr.mouth_open * 7.0), (mx, 29.0 + expr.mouth_open * 8.0),
                (mx - 10.0, 28.0 + expr.mouth_open * 7.0), (-20.0 + turn * 8.0, 24.0),
            ], closed=True, steps=4)
            _draw_cel_poly(canvas, hx(chin_beard), hair_col, self.o.outline, thick * 0.85, shadow_color=_shade_color(hair_col, 0.72), shadow_shift=(3 * scale, 3 * scale))

        if fh in ("walrus", "beard"):
            stache = _catmull_rom([(mx - 16.0, uy + 5.0), (mx - 11.0, uy - 2.5), (mx, uy - 3.0), (mx + 11.0, uy - 2.5), (mx + 16.0, uy + 5.0), (mx + 8.0, uy + 3.0), (mx, uy + 1.5), (mx - 8.0, uy + 3.0)], closed=True, steps=4)
            _draw_poly(canvas, hx(stache), fill=hair_col, outline=self.o.outline, thickness=thick * 0.7)
        elif fh == "neat":
            stache = _catmull_rom([(mx - 13.0, uy + 3.0), (mx - 7.0, uy - 1.8), (mx, uy - 2.0), (mx + 7.0, uy - 1.8), (mx + 13.0, uy + 3.0), (mx + 6.0, uy + 1.5), (mx, uy + 0.8), (mx - 6.0, uy + 1.5)], closed=True, steps=4)
            _draw_poly(canvas, hx(stache), fill=hair_col, outline=self.o.outline, thickness=thick * 0.65)
        elif fh == "fu_manchu":
            stache = _catmull_rom([
                (mx - 16.0, uy + 13.0), (mx - 13.0, uy + 1.0), (mx, uy - 2.5), (mx + 13.0, uy + 1.0),
                (mx + 16.0, uy + 13.0), (mx + 11.5, uy + 11.0), (mx + 9.0, uy + 2.5), (mx, uy + 1.5),
                (mx - 9.0, uy + 2.5), (mx - 11.5, uy + 11.0),
            ], closed=True, steps=4)
            _draw_poly(canvas, hx(stache), fill=hair_col, outline=self.o.outline, thickness=thick * 0.7)
        elif fh == "goatee":
            stache = _catmull_rom([(mx - 14.0, uy + 4.0), (mx - 8.0, uy - 2.0), (mx, uy - 2.2), (mx + 8.0, uy - 2.0), (mx + 14.0, uy + 4.0), (mx + 6.0, uy + 2.0), (mx, uy + 1.0), (mx - 6.0, uy + 2.0)], closed=True, steps=4)
            _draw_poly(canvas, hx(stache), fill=hair_col, outline=self.o.outline, thickness=thick * 0.65)
            goatee = _catmull_rom([(mx - 5.5, 31.0 + expr.mouth_open * 5.0), (mx + 5.5, 31.0 + expr.mouth_open * 5.0), (mx + 3.5, self.p.chin_y + 1.0), (mx - 3.5, self.p.chin_y + 1.0)], closed=True, steps=4)
            _draw_poly(canvas, hx(goatee), fill=hair_col, outline=self.o.outline, thickness=thick * 0.65)

    def _draw_front_hair(self, canvas, turn, shag, hx, scale, thick) -> None:
        hs = self.p.hair_style
        sb_drop = 15.0 + 18.0 * (shag - 1.0)
        crown_h = -56.0 - 5.0 * (shag - 1.0)
        tx = turn * 4.0
        if hs == "john":
            ctrl = [
                (-38.0, -14.0), (-39.0, -35.0), (-22.0, crown_h + 3.0), (0.0, crown_h),
                (23.0, crown_h + 2.0), (39.0, -35.0), (38.0, -12.0),
                (35.0, sb_drop), (30.5, 2.0), (31.0, -21.0),
                (16.0 + tx, -19.0), (6.0 + tx, -26.0), (-6.0 + tx, -19.0), (-28.0 + tx * 0.4, -20.0),
                (-31.0, 2.0), (-35.0, sb_drop),
            ]
        elif hs == "paul":
            ctrl = [
                (-39.0, -10.0), (-39.0, -36.0), (-20.0, crown_h + 1.0), (0.0, crown_h - 1.0),
                (20.0, crown_h + 1.0), (39.0, -36.0), (39.0, -10.0),
                (35.0, sb_drop * 0.8), (31.0, -2.0), (31.0, -21.0),
                (15.0 + tx, -20.0), (0.0 + tx, -17.5), (-15.0 + tx, -20.0),
                (-31.0, -21.0), (-31.0, -2.0), (-35.0, sb_drop * 0.8),
            ]
        elif hs == "george":
            ctrl = [
                (-40.0, -10.0), (-41.0, -38.0), (-24.0, crown_h - 2.0), (0.0, crown_h - 5.0),
                (24.0, crown_h - 2.0), (41.0, -38.0), (40.0, -10.0),
                (36.0, sb_drop + 7.0), (30.0, 5.0), (31.5, -21.0),
                (16.0 + tx, -17.0), (5.0 + tx, -23.0), (-4.0 + tx, -16.5), (-17.0 + tx, -21.0),
                (-31.5, -21.0), (-30.0, 5.0), (-36.0, sb_drop + 7.0),
            ]
        else:
            ctrl = [
                (-40.0, -8.0), (-39.0, -34.0), (-20.0, crown_h + 4.0), (0.0, crown_h + 3.0),
                (20.0, crown_h + 4.0), (39.0, -34.0), (40.0, -8.0),
                (35.5, sb_drop * 0.9), (31.0, 0.0), (31.0, -20.0),
                (15.0 + tx, -17.0), (2.0 + tx, -19.5), (-11.0 + tx, -16.5), (-23.0 + tx, -19.5),
                (-31.0, -20.0), (-31.0, 0.0), (-35.5, sb_drop * 0.9),
            ]
        _draw_cel_poly(canvas, hx(_catmull_rom(ctrl, closed=True, steps=5)), self.p.hair, self.o.outline, thick, highlight_color=_shade_color(self.p.hair, 1.38), highlight_shift=(-5 * scale, -6 * scale))
        if self.p.has_silver_streak:
            streak = _catmull_rom([(-16.0 + tx, -34.0), (-11.0 + tx, -28.0), (-9.0 + tx, -18.5), (-15.0 + tx, -20.0)], closed=True, steps=4)
            _draw_poly(canvas, hx(streak), fill=(175, 178, 184), outline=None, thickness=0)
        sheen = _catmull_rom([(-22.0, -40.0), (-8.0, -45.0), (8.0, -44.0)], closed=False, steps=5)
        _draw_poly(canvas, hx(sheen), fill=None, outline=_shade_color(self.p.hair, 1.65), thickness=max(1.2, 2.0 * scale), closed=False)

    def _draw_glasses(self, canvas, fx_shift, turn, head_angle, hx, scale, thick) -> None:
        rim_col = (55, 195, 238)
        eye_y = -4.0
        eye_sep = 14.0 * (1.0 - 0.16 * abs(turn))
        lenses = []
        for es in (-1.0, 1.0):
            ex = fx_shift + es * eye_sep
            rx = 11.2 * (1.0 - max(0.0, es * turn) * 0.22)
            ry = 11.2
            lenses.append((ex, eye_y, rx, ry))
            c = hx(np.array([[ex, eye_y]]))[0]
            ov = canvas.copy()
            cv2.ellipse(ov, (int(c[0]), int(c[1])), (max(2, int(round(rx * scale))), max(2, int(round(ry * scale)))), head_angle, 0, 360, (240, 225, 165), -1, cv2.LINE_AA)
            cv2.addWeighted(ov, 0.16, canvas, 0.84, 0.0, canvas)
            g_pts = hx(np.array([[ex - rx * 0.45, eye_y - ry * 0.45], [ex - rx * 0.1, eye_y - ry * 0.7]]))
            _draw_poly(canvas, g_pts, fill=None, outline=(255, 255, 255), thickness=max(1.0, 1.6 * scale), closed=False)
            cv2.ellipse(canvas, (int(c[0]), int(c[1])), (max(2, int(round(rx * scale))), max(2, int(round(ry * scale)))), head_angle, 0, 360, rim_col, max(1, int(round(1.9 * scale))), cv2.LINE_AA)
        l0, l1 = lenses[0], lenses[1]
        _draw_poly(canvas, hx(np.array([[l0[0] + l0[2], eye_y - 1.0], [fx_shift, eye_y - 3.5], [l1[0] - l1[2], eye_y - 1.0]])), fill=None, outline=rim_col, thickness=max(1.0, 1.9 * scale), closed=False)
        for (ex, _, rx, _), es in zip(lenses, (-1.0, 1.0)):
            ear_x = es * (34.0 - max(0.0, es * turn) * 6.0)
            _draw_poly(canvas, hx(np.array([[ex + es * rx, eye_y], [ear_x, -6.0]])), fill=None, outline=rim_col, thickness=max(1.0, 1.6 * scale), closed=False)

    def _draw_hat(self, canvas, turn, hx, scale, thick) -> None:
        tx = turn * 3.0
        shako = _catmull_rom([(-32.0, -40.0), (-36.0 + tx, -78.0), (tx, -82.0), (36.0 + tx, -78.0), (32.0, -40.0), (0.0, -37.0)], closed=True, steps=4)
        _draw_cel_poly(canvas, hx(shako), self.o.hat_color, self.o.outline, thick, shadow_color=_shade_color(self.o.hat_color, 0.72), shadow_shift=(4 * scale, 3 * scale))
        band = np.array([[-33.0, -44.0], [33.0, -44.0], [32.0, -37.5], [-32.0, -37.5]], dtype=np.float64)
        _draw_poly(canvas, hx(band), fill=self.o.hat_trim, outline=self.o.outline, thickness=thick * 0.8)
        badge = hx(np.array([[tx, -60.0]]))[0]
        cv2.circle(canvas, (int(badge[0]), int(badge[1])), max(3, int(round(7.0 * scale))), (65, 215, 250), -1, cv2.LINE_AA)
        cv2.circle(canvas, (int(badge[0]), int(badge[1])), max(3, int(round(7.0 * scale))), self.o.outline, max(1, int(round(thick * 0.7))), cv2.LINE_AA)
        plume = _catmull_rom([(tx, -80.0), (tx - 6.0, -96.0), (tx + 2.0, -104.0), (tx + 9.0, -94.0)], closed=True, steps=4)
        _draw_poly(canvas, hx(plume), fill=self.o.hat_trim, outline=self.o.outline, thickness=thick * 0.75)

    def _draw_instrument(self, canvas, hip_c, torso_angle, tlen, prop, is_lefty, pts_to_world, scale, thick) -> None:
        s = -1.0 if is_lefty else 1.0
        g_center = np.array([s * 4.0, -tlen * 0.36], dtype=np.float64)
        tilt = +s * 26.0

        def gx(pts: np.ndarray) -> np.ndarray:
            p = _rot2d(pts, tilt, (0.0, 0.0)) + g_center
            return pts_to_world(_rot2d(p + hip_c, torso_angle, tuple(hip_c)))

        strap = np.array([[-s * 24.0, -tlen * 0.64], [-s * 16.0, -tlen * 0.62], [s * 28.0, 26.0], [s * 22.0, 28.0]], dtype=np.float64)
        _draw_poly(canvas, pts_to_world(_rot2d(strap + hip_c, torso_angle, tuple(hip_c))), fill=(32, 30, 34), outline=self.o.outline, thickness=thick * 0.65)

        if prop == "bass":
            body = _catmull_rom([
                (s * 8, -28), (s * 26, -24), (s * 24, -6), (s * 18, 0),
                (s * 30, 14), (s * 28, 34), (0, 40), (-s * 28, 34), (-s * 30, 14),
                (-s * 18, 0), (-s * 24, -6), (-s * 26, -24), (-s * 8, -28),
            ], closed=True, steps=4)
            _draw_cel_poly(canvas, gx(body), (38, 72, 138), self.o.outline, thick * 0.9, shadow_color=(24, 44, 88), shadow_shift=(4 * scale, 3 * scale))
            pg = np.array([[s * 4, -22], [s * 17, -18], [s * 15, 6], [s * 4, 4]], dtype=np.float64)
            _draw_poly(canvas, gx(pg), fill=(230, 234, 240), outline=self.o.outline, thickness=thick * 0.6)
        else:
            body = _catmull_rom([
                (s * 12, -22), (s * 30, -18), (s * 34, 6), (s * 26, 28),
                (0, 34), (-s * 26, 28), (-s * 34, 4), (-s * 26, -18), (-s * 12, -22),
            ], closed=True, steps=4)
            b_col = (28, 28, 32) if self.p.name == "john" else (42, 46, 175)
            _draw_cel_poly(canvas, gx(body), b_col, self.o.outline, thick * 0.9, shadow_color=_shade_color(b_col, 0.7), shadow_shift=(4 * scale, 3 * scale))
            pg = _catmull_rom([(s * 3, -18), (s * 24, -14), (s * 24, 18), (s * 4, 20)], closed=True, steps=3)
            _draw_poly(canvas, gx(pg), fill=(242, 244, 248), outline=self.o.outline, thickness=thick * 0.65)
            for py in (-4, 8):
                _draw_poly(canvas, gx(np.array([[-11, py - 2], [11, py - 2], [11, py + 2], [-11, py + 2]])), fill=(195, 200, 210), outline=self.o.outline, thickness=thick * 0.5)

        neck = np.array([[-4.2, -20.0], [4.2, -20.0], [3.5, -96.0], [-3.5, -96.0]], dtype=np.float64)
        _draw_poly(canvas, gx(neck), fill=(62, 48, 42), outline=self.o.outline, thickness=thick * 0.8)
        for fy in range(-32, -92, 12):
            _draw_poly(canvas, gx(np.array([[-3.6, fy], [3.6, fy]])), fill=None, outline=(210, 215, 222), thickness=max(1.0, 1.2 * scale), closed=False)
        headstock = np.array([[-5.0, -96.0], [5.0, -96.0], [7.5, -118.0], [-7.5, -118.0]], dtype=np.float64)
        _draw_poly(canvas, gx(headstock), fill=(36, 34, 38), outline=self.o.outline, thickness=thick * 0.8)
        for px in (-2.0, 2.0):
            _draw_poly(canvas, gx(np.array([[px, 24.0], [px, -96.0]])), fill=None, outline=(228, 230, 235), thickness=max(1.0, 1.0 * scale), closed=False)

    def _draw_mic_stand(self, canvas, hip_c, pts_to_world, scale, thick) -> None:
        mx = hip_c[0] + 24.0
        base_y = 0.0
        top_y = hip_c[1] - 122.0
        _draw_poly(canvas, pts_to_world(np.array([[mx, base_y], [mx, top_y]])), fill=None, outline=self.o.outline, thickness=max(2, 5.0 * scale), closed=False)
        _draw_poly(canvas, pts_to_world(np.array([[mx, base_y], [mx, top_y]])), fill=None, outline=(195, 200, 210), thickness=max(1, 2.5 * scale), closed=False)
        base = np.array([[mx - 24.0, base_y + 3.0], [mx + 24.0, base_y + 3.0], [mx + 14.0, base_y - 4.0], [mx - 14.0, base_y - 4.0]], dtype=np.float64)
        _draw_poly(canvas, pts_to_world(base), fill=(48, 48, 54), outline=self.o.outline, thickness=thick * 0.8)
        mc = pts_to_world(np.array([[mx - 4.0, top_y - 2.0]]))[0]
        cv2.ellipse(canvas, (int(mc[0]), int(mc[1])), (max(3, int(round(8 * scale))), max(4, int(round(12 * scale)))), 18, 0, 360, (175, 182, 192), -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (int(mc[0]), int(mc[1])), (max(3, int(round(8 * scale))), max(4, int(round(12 * scale)))), 18, 0, 360, self.o.outline, max(1, int(round(thick * 0.8))), cv2.LINE_AA)


# =============================================================================
# 5. HIGH-LEVEL PUBLIC API, PRESETS & PROCEDURAL ANIMATION
# =============================================================================

class BeatleCharacter:
    """High-level animated cartoon Beatle character."""

    def __init__(self, name: str, style: str = "classic_cartoon", scale: float = 1.0):
        name_l = name.lower().strip()
        style_l = style.lower().strip()
        if name_l not in BEATLE_PROFILES:
            raise ValueError(f"Unknown Beatle {name!r}. Choose from {BEATLE_NAMES}.")
        if style_l not in STYLE_NAMES:
            raise ValueError(f"Unknown style {style!r}. Choose from {STYLE_NAMES}.")
        self.name = name_l
        self.style = style_l
        self.scale = scale
        self.profile = BEATLE_PROFILES[name_l]
        self.outfit = OUTFIT_REGISTRY[(name_l, style_l)]
        self._renderer = _BeatleRenderer(self.profile, self.outfit)

    def draw(
        self,
        canvas: np.ndarray,
        x: float,
        y: float,
        pose: Optional[BeatlePose] = None,
        expr: Optional[FaceExpression] = None,
        scale: Optional[float] = None,
        flip_x: bool = False,
        anchor: str = "bottom",
        supersample: int = 1,
    ) -> np.ndarray:
        """Render the character onto `canvas` (mutates and returns canvas)."""
        self._renderer.render(
            canvas, x, y,
            scale=self.scale if scale is None else scale,
            pose=pose, expr=expr, flip_x=flip_x, anchor=anchor, supersample=supersample,
        )
        return canvas


def draw_beatle(
    canvas: np.ndarray,
    name: str,
    style: str = "classic_cartoon",
    x: float = 250.0,
    y: float = 420.0,
    scale: float = 1.0,
    pose: Optional[BeatlePose] = None,
    expr: Optional[FaceExpression] = None,
    flip_x: bool = False,
    anchor: str = "bottom",
    supersample: int = 1,
) -> np.ndarray:
    """One-liner helper to draw any Beatle in any style onto an OpenCV canvas."""
    return BeatleCharacter(name, style, scale).draw(
        canvas, x=x, y=y, pose=pose, expr=expr,
        flip_x=flip_x, anchor=anchor, supersample=supersample,
    )


class PosePresets:
    """Ready-to-use iconic Beatles skeletal poses."""

    @staticmethod
    def idle() -> BeatlePose:
        return BeatlePose()

    @staticmethod
    def wave(side: str = "right", hand_pose: str = "wave") -> BeatlePose:
        if side == "left":
            return BeatlePose(
                body_tilt=4.0, head_tilt=-6.0,
                left_shoulder_angle=128.0, left_elbow_angle=34.0, left_hand_pose=hand_pose,
                right_shoulder_angle=16.0, right_elbow_angle=-10.0,
            )
        return BeatlePose(
            body_tilt=-4.0, head_tilt=6.0,
            right_shoulder_angle=128.0, right_elbow_angle=34.0, right_hand_pose=hand_pose,
            left_shoulder_angle=16.0, left_elbow_angle=-10.0,
        )

    @staticmethod
    def peace(side: str = "right") -> BeatlePose:
        return PosePresets.wave(side=side, hand_pose="peace")

    @staticmethod
    def playing_guitar(beatle: str = "john") -> BeatlePose:
        prop = "bass" if beatle.lower() == "paul" else "guitar"
        if beatle.lower() == "paul":
            return BeatlePose(
                body_tilt=-3.0, head_tilt=4.0, head_turn=-0.12,
                left_shoulder_angle=22.0, left_elbow_angle=-108.0, left_hand_pose="hold",
                right_shoulder_angle=52.0, right_elbow_angle=-135.0, right_hand_pose="hold",
                left_hip_angle=7.0, right_hip_angle=7.0, prop=prop,
            )
        return BeatlePose(
            body_tilt=3.0, head_tilt=-4.0, head_turn=0.12,
            left_shoulder_angle=52.0, left_elbow_angle=-135.0, left_hand_pose="hold",
            right_shoulder_angle=22.0, right_elbow_angle=-108.0, right_hand_pose="hold",
            left_hip_angle=7.0, right_hip_angle=7.0, prop=prop,
        )

    @staticmethod
    def drumming(beat: float = 0.0) -> BeatlePose:
        s = math.sin(beat)
        return BeatlePose(
            head_tilt=4.0 * s, bounce_y=4.0 * abs(s),
            right_shoulder_angle=44.0 + 18.0 * s, right_elbow_angle=-68.0 - 25.0 * s, right_hand_pose="hold",
            left_shoulder_angle=44.0 - 18.0 * s, left_elbow_angle=-68.0 + 25.0 * s, left_hand_pose="hold",
            left_hip_angle=10.0, right_hip_angle=10.0, prop="drumsticks",
        )

    @staticmethod
    def singing_mic() -> BeatlePose:
        return BeatlePose(
            torso_bend=4.0, head_tilt=-6.0,
            left_shoulder_angle=32.0, left_elbow_angle=-75.0, left_hand_pose="hold",
            right_shoulder_angle=24.0, right_elbow_angle=-20.0, right_hand_pose="relaxed",
            prop="mic",
        )

    @staticmethod
    def abbey_walk(phase: float = 0.0) -> BeatlePose:
        """Continuous Abbey Road walking stride for phase in [0, 1]."""
        s = math.sin(2.0 * math.pi * phase)
        c = math.cos(2.0 * math.pi * phase)
        return BeatlePose(
            body_tilt=5.0, bounce_y=-abs(s) * 9.0, head_turn=0.45,
            left_hip_angle=28.0 * s, left_knee_angle=max(0.0, -c) * 26.0,
            right_hip_angle=-28.0 * s, right_knee_angle=max(0.0, c) * 26.0,
            left_shoulder_angle=-22.0 * s + 10.0, left_elbow_angle=-18.0,
            right_shoulder_angle=22.0 * s + 10.0, right_elbow_angle=-18.0,
        )

    @staticmethod
    def dance_groove(phase: float = 0.0, prop: Optional[str] = None) -> BeatlePose:
        """Iconic 'Yeah Yeah Yeah' knee bounce and head-shake groove."""
        w = 2.0 * math.pi * phase
        s = math.sin(w)
        b = abs(math.sin(w))
        if prop in ("guitar", "bass"):
            base = PosePresets.playing_guitar("paul" if prop == "bass" else "john")
            return replace(
                base,
                body_tilt=base.body_tilt + 6.0 * s,
                bounce_y=12.0 * b,
                head_tilt=-10.0 * s,
                head_bob=0.6 * b,
                right_elbow_angle=base.right_elbow_angle + 18.0 * math.sin(2.0 * w),
            )
        return BeatlePose(
            body_tilt=7.0 * s, bounce_y=13.0 * b,
            head_tilt=-11.0 * s, head_turn=0.22 * s, head_bob=0.7 * b,
            left_shoulder_angle=26.0 + 18.0 * s, left_elbow_angle=-42.0 + 15.0 * s, left_hand_pose="wave",
            right_shoulder_angle=26.0 - 18.0 * s, right_elbow_angle=-42.0 - 15.0 * s, right_hand_pose="wave",
            left_hip_angle=9.0 + 4.0 * b, left_knee_angle=-14.0 * b,
            right_hip_angle=9.0 + 4.0 * b, right_knee_angle=-14.0 * b,
            prop=prop,
        )

    @staticmethod
    def bow(amount: float = 1.0) -> BeatlePose:
        a = _clamp(amount, 0.0, 1.0)
        return BeatlePose(
            torso_bend=26.0 * a, head_tilt=12.0 * a, bounce_y=12.0 * a,
            left_shoulder_angle=16.0 - 20.0 * a, right_shoulder_angle=16.0 - 20.0 * a,
            left_elbow_angle=-12.0, right_elbow_angle=-12.0,
        )


class ExpressionPresets:
    """Ready-to-use facial expression presets."""

    @staticmethod
    def happy() -> FaceExpression:
        return FaceExpression(mouth_smile=0.75, eyebrow_left=0.2, eyebrow_right=0.2)

    @staticmethod
    def singing(mouth_open: float = 0.85, shape: str = "wide_sing") -> FaceExpression:
        return FaceExpression(
            mouth_open=mouth_open, mouth_smile=0.45, mouth_shape=shape,
            eyebrow_left=0.45, eyebrow_right=0.45, cheek_blush=0.25,
        )

    @staticmethod
    def cool_smirk() -> FaceExpression:
        return FaceExpression(
            eye_open_left=0.78, eye_open_right=0.78,
            eyebrow_left=0.4, eyebrow_right=-0.1,
            mouth_shape="smirk", gaze_x=0.25,
        )

    @staticmethod
    def wink(side: str = "right") -> FaceExpression:
        return FaceExpression(
            eye_open_right=0.05 if side == "right" else 1.05,
            eye_open_left=0.05 if side == "left" else 1.05,
            mouth_smile=0.85, cheek_blush=0.35,
            eyebrow_left=0.4 if side == "left" else 0.1,
            eyebrow_right=0.4 if side == "right" else 0.1,
        )

    @staticmethod
    def surprised() -> FaceExpression:
        return FaceExpression(
            eye_open_left=1.25, eye_open_right=1.25,
            eyebrow_left=0.95, eyebrow_right=0.95,
            mouth_open=0.95, mouth_shape="o_sing",
        )

    @staticmethod
    def blink() -> FaceExpression:
        return FaceExpression(eye_open_left=0.05, eye_open_right=0.05, mouth_smile=0.5)


def animate_beatle_dance(
    t: float,
    beatle: str = "john",
    bpm: float = 124.0,
    phase_offset: float = 0.0,
    prop: Optional[str] = "auto",
) -> Tuple[BeatlePose, FaceExpression]:
    """Generate procedural `(BeatlePose, FaceExpression)` at time `t` seconds."""
    beats = t * (bpm / 60.0) + phase_offset
    phase = (beats * 0.5) % 1.0
    if prop == "auto":
        prop = {"john": "guitar", "paul": "bass", "george": "guitar", "ringo": "drumsticks"}.get(beatle.lower())

    if prop == "drumsticks":
        pose = PosePresets.drumming(beat=2.0 * math.pi * beats)
    else:
        pose = PosePresets.dance_groove(phase=phase, prop=prop)

    blink_cycle = (t + phase_offset * 0.7) % 3.4
    eye_open = 0.06 if blink_cycle > 3.28 else 1.02
    sing_pulse = 0.25 + 0.65 * abs(math.sin(math.pi * beats))
    expr = FaceExpression(
        eye_open_left=eye_open, eye_open_right=eye_open,
        gaze_x=0.3 * math.sin(math.pi * beats * 0.5),
        eyebrow_left=0.35 * abs(math.sin(math.pi * beats)),
        eyebrow_right=0.35 * abs(math.sin(math.pi * beats)),
        mouth_open=sing_pulse,
        mouth_smile=0.5,
        mouth_shape="o_sing" if beatle.lower() == "paul" and sing_pulse > 0.72 else "wide_sing",
        cheek_blush=0.22,
    )
    return pose, expr


def animate_band_performance(t: float, bpm: float = 124.0) -> Dict[str, Tuple[BeatlePose, FaceExpression]]:
    """Return synchronized `(pose, expr)` dictionary for all 4 Beatles at time `t`."""
    return {
        name: animate_beatle_dance(t, beatle=name, bpm=bpm, phase_offset=i * 0.18)
        for i, name in enumerate(BEATLE_NAMES)
    }


# =============================================================================
# 6. STORYBOARD, BACKDROPS, SPEECH BUBBLES & VIDEO EXPORT
# =============================================================================

def draw_stage_background(
    width: int, height: int, theme: str = "ed_sullivan", phase: float = 0.0
) -> np.ndarray:
    """Generate stylized Beatles scene backgrounds: 'ed_sullivan', 'sgt_pepper', 'pepperland', 'abbey_road'."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    y_norm = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]

    if theme == "ed_sullivan":
        top, bot = np.array([62, 42, 32]), np.array([150, 128, 118])
        canvas = np.repeat(np.clip((1.0 - y_norm) * top + y_norm * bot, 0, 255).astype(np.uint8)[:, None, :], width, axis=1)
        floor_y = int(height * 0.76)
        cv2.rectangle(canvas, (0, floor_y), (width, height), (72, 74, 88), -1)
        cv2.line(canvas, (0, floor_y), (width, floor_y), (30, 28, 34), 3, cv2.LINE_AA)
        for sx in (0.22, 0.5, 0.78):
            ov = canvas.copy()
            pts = np.array([[int(width * sx), 0], [int(width * sx - width * 0.14), floor_y + 20], [int(width * sx + width * 0.14), floor_y + 20]])
            cv2.fillPoly(ov, [pts], (210, 225, 245), cv2.LINE_AA)
            cv2.addWeighted(ov, 0.16, canvas, 0.84, 0.0, canvas)
        for ay in (0.20, 0.36):
            cy = int(height * ay)
            cv2.line(canvas, (int(width * 0.08), cy), (int(width * 0.92), cy), (225, 225, 235), 4, cv2.LINE_AA)

    elif theme == "sgt_pepper":
        canvas[:] = (195, 232, 248)
        cx, cy = width // 2, int(height * 0.56)
        max_r = max(width, height)
        ray_colors = [(70, 215, 250), (120, 145, 248), (190, 235, 165), (235, 195, 125)]
        for i in range(16):
            a0 = math.radians(i * 22.5 + phase * 36.0)
            a1 = math.radians((i + 1) * 22.5 + phase * 36.0)
            pts = np.array([[cx, cy], [int(cx + math.cos(a0) * max_r), int(cy + math.sin(a0) * max_r)], [int(cx + math.cos(a1) * max_r), int(cy + math.sin(a1) * max_r)]])
            cv2.fillPoly(canvas, [pts], ray_colors[i % len(ray_colors)], cv2.LINE_AA)
        cv2.rectangle(canvas, (0, int(height * 0.82)), (width, height), (55, 165, 105), -1)
        cv2.line(canvas, (0, int(height * 0.82)), (width, int(height * 0.82)), (24, 22, 24), 3, cv2.LINE_AA)

    elif theme == "pepperland":
        top, bot = np.array([250, 205, 130]), np.array([245, 238, 195])
        canvas = np.repeat(np.clip((1.0 - y_norm) * top + y_norm * bot, 0, 255).astype(np.uint8)[:, None, :], width, axis=1)
        for hx, hy, rx, ry, col in ((0.2, 0.85, 0.45, 0.25, (145, 215, 115)), (0.78, 0.88, 0.5, 0.28, (95, 195, 165)), (0.5, 0.96, 0.7, 0.22, (70, 175, 85))):
            cv2.ellipse(canvas, (int(width * hx), int(height * hy)), (int(width * rx), int(height * ry)), 0, 0, 360, col, -1, cv2.LINE_AA)
            cv2.ellipse(canvas, (int(width * hx), int(height * hy)), (int(width * rx), int(height * ry)), 0, 180, 360, (24, 22, 24), 2, cv2.LINE_AA)
        for fx, fy, fc in ((0.18, 0.22, (80, 215, 252)), (0.82, 0.20, (195, 125, 245))):
            cv2.circle(canvas, (int(width * fx), int(height * fy)), max(12, width // 28), fc, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(width * fx), int(height * fy)), max(12, width // 28), (24, 22, 24), 2, cv2.LINE_AA)

    elif theme == "abbey_road":
        canvas[:] = (225, 212, 192)
        road_y = int(height * 0.68)
        cv2.rectangle(canvas, (0, road_y), (width, height), (95, 92, 90), -1)
        cv2.line(canvas, (0, road_y), (width, road_y), (30, 30, 30), 2, cv2.LINE_AA)
        for i in range(6):
            x0 = int(width * (0.14 + i * 0.13))
            pts = np.array([[x0, road_y + 10], [x0 + int(width * 0.08), road_y + 10], [x0 + int(width * 0.05), height - 10], [x0 - int(width * 0.04), height - 10]])
            cv2.fillPoly(canvas, [pts], (242, 244, 246), cv2.LINE_AA)
    else:
        canvas[:] = (242, 240, 232)

    return canvas


def draw_speech_bubble(
    canvas: np.ndarray,
    text: str,
    anchor_xy: Point2D,
    tail_xy: Point2D,
    bg_color: ColorBGR = (252, 252, 250),
    border_color: ColorBGR = (22, 20, 24),
    font_scale: float = 0.65,
) -> np.ndarray:
    """Draw a comic speech bubble with multi-line text and tail pointer."""
    lines = text.split("\n")
    font = cv2.FONT_HERSHEY_DUPLEX
    thick = max(1, int(round(font_scale * 2.1)))
    sizes = [cv2.getTextSize(ln, font, font_scale, thick)[0] for ln in lines]
    max_w = max((w for w, _ in sizes), default=40)
    line_h = max((h for _, h in sizes), default=16) + 8
    pad_x, pad_y = int(18 * max(0.8, font_scale / 0.65)), int(14 * max(0.8, font_scale / 0.65))
    bw = max_w + 2 * pad_x
    bh = len(lines) * line_h + 2 * pad_y

    cx, cy = int(anchor_xy[0]), int(anchor_xy[1])
    rx, ry = max(24, bw // 2), max(18, bh // 2)

    dx, dy = tail_xy[0] - cx, tail_xy[1] - cy
    ln = max(math.hypot(dx, dy), 1.0)
    nx, ny = -dy / ln * 10.0, dx / ln * 10.0
    tail_pts = np.array([[cx + nx, cy + ny], [tail_xy[0], tail_xy[1]], [cx - nx, cy - ny]], dtype=np.int32)

    cv2.fillPoly(canvas, [tail_pts], border_color, cv2.LINE_AA)
    cv2.ellipse(canvas, (cx, cy), (rx + 3, ry + 3), 0, 0, 360, border_color, -1, cv2.LINE_AA)
    cv2.fillPoly(canvas, [tail_pts], bg_color, cv2.LINE_AA)
    cv2.ellipse(canvas, (cx, cy), (rx, ry), 0, 0, 360, bg_color, -1, cv2.LINE_AA)

    y_cursor = cy - (len(lines) * line_h) // 2 + line_h - 4
    for ln_str, (tw, _) in zip(lines, sizes):
        cv2.putText(canvas, ln_str, (cx - tw // 2, y_cursor), font, font_scale, border_color, thick, cv2.LINE_AA)
        y_cursor += line_h
    return canvas


@dataclass
class StoryboardPanel:
    """Single comic/animation storyboard panel specification."""
    title: str
    theme: str = "ed_sullivan"
    draw_fn: Optional[Callable[[np.ndarray], None]] = None
    caption: str = ""


class Storyboard:
    """Multi-panel comic/animation storyboard layout builder."""

    def __init__(
        self,
        cols: int = 2,
        rows: int = 2,
        panel_size: Tuple[int, int] = (640, 440),
        margin: int = 24,
        header_h: int = 64,
        title: str = "THE BEATLES - ANIMATION STORYBOARD",
        bg_color: ColorBGR = (242, 236, 224),
    ):
        self.cols = cols
        self.rows = rows
        self.pw, self.ph = panel_size
        self.margin = margin
        self.header_h = header_h
        self.title = title
        self.bg_color = bg_color
        self.panels: List[StoryboardPanel] = []

    def add_panel(self, panel: StoryboardPanel) -> "Storyboard":
        self.panels.append(panel)
        return self

    def render(self) -> np.ndarray:
        total_w = self.margin * (self.cols + 1) + self.cols * self.pw
        total_h = self.header_h + self.margin * (self.rows + 1) + self.rows * self.ph
        board = np.full((total_h, total_w, 3), self.bg_color, dtype=np.uint8)

        cv2.rectangle(board, (0, 0), (total_w, self.header_h), (28, 26, 32), -1)
        cv2.putText(board, self.title, (self.margin, int(self.header_h * 0.66)), cv2.FONT_HERSHEY_DUPLEX, 0.95, (248, 240, 215), 2, cv2.LINE_AA)

        for idx, panel in enumerate(self.panels[: self.cols * self.rows]):
            r, c = divmod(idx, self.cols)
            x0 = self.margin + c * (self.pw + self.margin)
            y0 = self.header_h + self.margin + r * (self.ph + self.margin)
            p_img = draw_stage_background(self.pw, self.ph, theme=panel.theme)
            if panel.draw_fn is not None:
                panel.draw_fn(p_img)

            badge = f"SCENE {idx + 1}: {panel.title}"
            cv2.rectangle(p_img, (0, 0), (self.pw, 32), (24, 22, 28), -1)
            cv2.putText(p_img, badge, (12, 22), cv2.FONT_HERSHEY_DUPLEX, 0.54, (245, 225, 130), 1, cv2.LINE_AA)
            if panel.caption:
                cv2.rectangle(p_img, (0, self.ph - 34), (self.pw, self.ph), (24, 22, 28), -1)
                cv2.putText(p_img, panel.caption, (12, self.ph - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (244, 244, 246), 1, cv2.LINE_AA)

            cv2.rectangle(board, (x0 + 5, y0 + 5), (x0 + self.pw + 5, y0 + self.ph + 5), (160, 152, 142), -1)
            board[y0 : y0 + self.ph, x0 : x0 + self.pw] = p_img
            cv2.rectangle(board, (x0, y0), (x0 + self.pw, y0 + self.ph), (22, 20, 24), 3, cv2.LINE_AA)

        return board


def export_animation_video(
    output_path: str,
    frame_fn: Callable[[float, int], np.ndarray],
    duration_sec: float = 4.0,
    fps: int = 24,
    size: Tuple[int, int] = (1280, 720),
    fourcc: str = "mp4v",
) -> int:
    """Render frames from `frame_fn(t_sec, frame_idx)` and save as an OpenCV video."""
    n_frames = max(1, int(round(duration_sec * fps)))
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*fourcc), float(fps), size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not open OpenCV VideoWriter for {output_path!r} with fourcc={fourcc!r}")
    try:
        for i in range(n_frames):
            frame = frame_fn(i / float(fps), i)
            if frame.shape[1] != size[0] or frame.shape[0] != size[1]:
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            writer.write(frame)
    finally:
        writer.release()
    return n_frames


# =============================================================================
# 7. READY-TO-RUN DEMO (STORYBOARD + ANIMATION VIDEO)
# =============================================================================

def build_demo_storyboard() -> np.ndarray:
    """Build a 4-panel Beatles storyboard showcasing all 3 styles, poses, and scenes."""
    sb = Storyboard(
        cols=2, rows=2, panel_size=(640, 440),
        title="THE BEATLES - OPENCV ANIMATED STORYBOARD",
    )

    def scene_1965(canvas: np.ndarray) -> None:
        band = animate_band_performance(0.28, bpm=124.0)
        for i, name in enumerate(BEATLE_NAMES):
            pose, expr = band[name]
            draw_beatle(canvas, name, "classic_cartoon", x=110 + i * 140, y=388, scale=0.80, pose=pose, expr=expr, supersample=2)
        draw_speech_bubble(canvas, "YEAH! YEAH! YEAH!", (205, 84), (138, 138))

    def scene_pepper(canvas: np.ndarray) -> None:
        for i, name in enumerate(BEATLE_NAMES):
            pose = PosePresets.wave("right" if i % 2 == 0 else "left", hand_pose="peace")
            pose.wear_hat = (i % 2 == 0)
            expr = ExpressionPresets.singing(0.7) if i == 1 else ExpressionPresets.happy()
            draw_beatle(canvas, name, "sgt_pepper", x=110 + i * 140, y=388, scale=0.78, pose=pose, expr=expr, supersample=2)
        draw_speech_bubble(canvas, "WELCOME TO THE SHOW!", (455, 84), (398, 140))

    def scene_yellow_sub(canvas: np.ndarray) -> None:
        for i, name in enumerate(BEATLE_NAMES):
            pose = PosePresets.peace("left" if i != 2 else "right")
            expr = ExpressionPresets.cool_smirk() if i in (0, 2) else ExpressionPresets.wink("right")
            draw_beatle(canvas, name, "yellow_sub", x=110 + i * 140, y=388, scale=0.80, pose=pose, expr=expr, supersample=2)
        draw_speech_bubble(canvas, "ALL YOU NEED\nIS LOVE!", (320, 82), (255, 138))

    def scene_abbey_walk(canvas: np.ndarray) -> None:
        for i, name in enumerate(("ringo", "george", "paul", "john")):
            pose = PosePresets.abbey_walk((i * 0.25) % 1.0)
            draw_beatle(canvas, name, "yellow_sub", x=125 + i * 128, y=388, scale=0.78, pose=pose, expr=ExpressionPresets.happy(), supersample=2)

    sb.add_panel(StoryboardPanel("1965 TV BROADCAST", "ed_sullivan", scene_1965, "Classic cartoon style with guitars, bass, and drumsticks."))
    sb.add_panel(StoryboardPanel("1967 SGT. PEPPER", "sgt_pepper", scene_pepper, "Colorful marching tunics, gold braid, and optional shako hats."))
    sb.add_panel(StoryboardPanel("1968 PEPPERLAND", "pepperland", scene_yellow_sub, "Yellow Submarine pop-art outfits, wink & smirk expressions."))
    sb.add_panel(StoryboardPanel("ABBEY ROAD STRIDE", "abbey_road", scene_abbey_walk, "Continuous walking stride cycle with 2.5D turned heads."))
    return sb.render()


if __name__ == "__main__":
    storyboard_img = build_demo_storyboard()
    cv2.imwrite("beatles_storyboard.png", storyboard_img)

    def render_frame(t_sec: float, _idx: int) -> np.ndarray:
        frame = draw_stage_background(960, 540, theme="sgt_pepper", phase=t_sec * 0.15)
        band = animate_band_performance(t_sec, bpm=124.0)
        for i, name in enumerate(BEATLE_NAMES):
            pose, expr = band[name]
            draw_beatle(frame, name, "sgt_pepper", x=165 + i * 210, y=500, scale=0.95, pose=pose, expr=expr, supersample=2)
        return frame

    frames_written = export_animation_video(
        "beatles_animation.avi", render_frame,
        duration_sec=2.0, fps=24, size=(960, 540), fourcc="MJPG",
    )
    print(f"Saved beatles_storyboard.png {storyboard_img.shape} and {frames_written} frames to beatles_animation.avi")

