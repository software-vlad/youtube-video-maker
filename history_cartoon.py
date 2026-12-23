"""
history_toon.py (ChronoToon v1.0)
================================================================================
Pro OpenCV 2x-SSAA Big-Head Stick Figure, Waddling Head & Countryball Animation
Library for YouTube-style historical & educational animations.

Features:
  - 4 body modes via 1 unified kinematics solver:
      stick_doodle, waddling_head, countryball, countryball_limbs
  - 6 switchable aesthetics:
      oversimplified, countryball, cel_shaded, sketch_doodle, papercut, poster
  - 25+ built-in historical presets across WW2, Ancient Egypt, Victorian
    Britain & classical eras (fully customizable via CharacterBuilder or .equip)
  - True 2.5D volume-preserving turnarounds, 2-bone analytical IK/FK limbs,
    distance-locked gaits (walk, march, waddle, run, sneak, bounce)
  - 28 emotions, eye FX, phoneme lip-sync, Google Fonts / TTF bubbles, layered
    historical backgrounds, particle/comic FX, MP4/GIF/storyboard export.

Requires: opencv-python (cv2), numpy.
Optional: Pillow (PIL) for crisp TTF typography, imageio for GIF export.
"""

from __future__ import annotations

import copy
import math
import os
import random
import re
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generic, List, Optional, Sequence, Tuple, TypeVar, Union

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import imageio
    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False

ColorBGR = Tuple[int, int, int]
Pt = Tuple[float, float]
T = TypeVar("T")


# =============================================================================
# 1. MATH, EASING, COLOR, GEOMETRY & GENERIC REGISTRY
# =============================================================================

def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_pt(a: Pt, b: Pt, t: float) -> Pt:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def smoothstep(t: float) -> float:
    u = clamp(t, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


class Easing:
    @staticmethod
    def linear(t: float) -> float:
        return clamp(t, 0.0, 1.0)

    @staticmethod
    def ease_in(t: float) -> float:
        u = clamp(t, 0.0, 1.0)
        return u * u * u

    @staticmethod
    def ease_out(t: float) -> float:
        u = 1.0 - clamp(t, 0.0, 1.0)
        return 1.0 - u * u * u

    @staticmethod
    def ease_in_out(t: float) -> float:
        u = clamp(t, 0.0, 1.0)
        return 4.0 * u * u * u if u < 0.5 else 1.0 - pow(-2.0 * u + 2.0, 3) / 2.0

    @staticmethod
    def overshoot(t: float, s: float = 1.70158) -> float:
        u = clamp(t, 0.0, 1.0) - 1.0
        return u * u * ((s + 1.0) * u + s) + 1.0

    @staticmethod
    def bounce_out(t: float) -> float:
        u = clamp(t, 0.0, 1.0)
        if u < 1.0 / 2.75:
            return 7.5625 * u * u
        if u < 2.0 / 2.75:
            u -= 1.5 / 2.75
            return 7.5625 * u * u + 0.75
        if u < 2.5 / 2.75:
            u -= 2.25 / 2.75
            return 7.5625 * u * u + 0.9375
        u -= 2.625 / 2.75
        return 7.5625 * u * u + 0.984375


def hex_bgr(h: str) -> ColorBGR:
    s = h.lstrip("#")
    return (int(s[4:6], 16), int(s[2:4], 16), int(s[0:2], 16))


def bgr_rgb(c: ColorBGR) -> Tuple[int, int, int]:
    return (int(c[2]), int(c[1]), int(c[0]))


def shade_bgr(c: ColorBGR, factor: float) -> ColorBGR:
    b, g, r = c
    if factor >= 0.0:
        f = clamp(factor, 0.0, 1.0)
        return (int(b + (255 - b) * f), int(g + (255 - g) * f), int(r + (255 - r) * f))
    f = clamp(1.0 + factor, 0.0, 1.0)
    return (int(b * f), int(g * f), int(r * f))


def mix_bgr(c1: ColorBGR, c2: ColorBGR, t: float) -> ColorBGR:
    u = clamp(t, 0.0, 1.0)
    return (
        int(round(lerp(c1[0], c2[0], u))),
        int(round(lerp(c1[1], c2[1], u))),
        int(round(lerp(c1[2], c2[2], u))),
    )


def rot_pt(pt: Pt, origin: Pt, deg: float) -> Pt:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    dx, dy = pt[0] - origin[0], pt[1] - origin[1]
    return (origin[0] + dx * c - dy * s, origin[1] + dx * s + dy * c)


def solve_2bone_ik(root: Pt, target: Pt, l1: float, l2: float, bend_dir: int = 1) -> Tuple[Pt, Pt]:
    """Analytical Law-of-Cosines 2-Bone IK with smooth reach clamping."""
    dx, dy = target[0] - root[0], target[1] - root[1]
    d = math.hypot(dx, dy)
    min_d = max(2.0, abs(l1 - l2) + 1.2)
    max_d = max(min_d + 1.0, (l1 + l2) * 0.996)
    if d < 1e-5:
        dx, dy, d = 0.0, min_d, min_d
    elif d > max_d:
        sc = max_d / d
        dx, dy, d = dx * sc, dy * sc, max_d
    elif d < min_d:
        sc = min_d / d
        dx, dy, d = dx * sc, dy * sc, min_d
    base_ang = math.atan2(dy, dx)
    cos_a = clamp((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d), -1.0, 1.0)
    joint_ang = base_ang + bend_dir * math.acos(cos_a)
    return (root[0] + math.cos(joint_ang) * l1, root[1] + math.sin(joint_ang) * l1), (root[0] + dx, root[1] + dy)


def bezier_quad_pts(p0: Pt, p1: Pt, p2: Pt, steps: int = 12) -> List[Pt]:
    pts: List[Pt] = []
    for i in range(steps + 1):
        t = i / steps
        u = 1.0 - t
        pts.append((
            u * u * p0[0] + 2.0 * u * t * p1[0] + t * t * p2[0],
            u * u * p0[1] + 2.0 * u * t * p1[1] + t * t * p2[1],
        ))
    return pts


def build_limb_ribbon(
    p0: Pt, p1: Pt, p2: Pt, r0: float, r1: float, r2: float,
    curve_blend: float = 0.30, steps_seg: int = 8, cap_steps: int = 5,
) -> List[Pt]:
    """Seamless closed capsule polygon for a 2-segment limb (zero elbow/knee seams)."""
    if curve_blend <= 0.02:
        cl = [(lerp(p0[0], p1[0], i / steps_seg), lerp(p0[1], p1[1], i / steps_seg)) for i in range(steps_seg)] + \
             [(lerp(p1[0], p2[0], i / steps_seg), lerp(p1[1], p2[1], i / steps_seg)) for i in range(steps_seg + 1)]
        rads = [lerp(r0, r1, i / steps_seg) for i in range(steps_seg)] + \
               [lerp(r1, r2, i / steps_seg) for i in range(steps_seg + 1)]
    else:
        ce = (2.0 * p1[0] - 0.5 * (p0[0] + p2[0]), 2.0 * p1[1] - 0.5 * (p0[1] + p2[1]))
        ctrl = (lerp(p1[0], ce[0], curve_blend), lerp(p1[1], ce[1], curve_blend))
        tot = steps_seg * 2
        cl = bezier_quad_pts(p0, ctrl, p2, steps=tot)
        rads = [lerp(r0, r1, (i / tot) * 2.0) if i <= steps_seg else lerp(r1, r2, ((i / tot) - 0.5) * 2.0)
                for i in range(tot + 1)]

    n = len(cl)
    left, right, norms = [], [], []
    for i in range(n):
        dx = (cl[1][0] - cl[0][0]) if i == 0 else ((cl[-1][0] - cl[-2][0]) if i == n - 1 else (cl[i + 1][0] - cl[i - 1][0]))
        dy = (cl[1][1] - cl[0][1]) if i == 0 else ((cl[-1][1] - cl[-2][1]) if i == n - 1 else (cl[i + 1][1] - cl[i - 1][1]))
        ln = math.hypot(dx, dy)
        nx, ny = (1.0, 0.0) if ln < 1e-6 else (-dy / ln, dx / ln)
        norms.append((nx, ny))
        r = rads[i]
        left.append((cl[i][0] + nx * r, cl[i][1] + ny * r))
        right.append((cl[i][0] - nx * r, cl[i][1] - ny * r))

    ae = math.atan2(norms[-1][1], norms[-1][0])
    ecap = [(cl[-1][0] + math.cos(ae - math.pi * k / cap_steps) * rads[-1],
             cl[-1][1] + math.sin(ae - math.pi * k / cap_steps) * rads[-1]) for k in range(1, cap_steps)]
    as_ = math.atan2(-norms[0][1], -norms[0][0])
    scap = [(cl[0][0] + math.cos(as_ - math.pi * k / cap_steps) * rads[0],
             cl[0][1] + math.sin(as_ - math.pi * k / cap_steps) * rads[0]) for k in range(1, cap_steps)]
    return left + ecap + list(reversed(right)) + scap


class Registry(Generic[T]):
    """Clean, extensible strategy registry replacing monolithic if/elif chains."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: Dict[str, T] = {}

    def register(self, name: str) -> Callable[[T], T]:
        def _deco(obj: T) -> T:
            self._items[name] = obj
            return obj
        return _deco

    def add(self, name: str, obj: T) -> None:
        self._items[name] = obj

    def get(self, name: str, default: Optional[str] = None) -> T:
        if name in self._items:
            return self._items[name]
        if default is not None and default in self._items:
            return self._items[default]
        raise KeyError(f"Unknown {self.kind} '{name}'. Available: {sorted(self._items.keys())}")

    def has(self, name: str) -> bool:
        return name in self._items

    def names(self) -> List[str]:
        return sorted(self._items.keys())


# =============================================================================
# 2. TYPOGRAPHY, GOOGLE FONTS & SPEECH / NARRATOR BUBBLES
# =============================================================================

@dataclass
class TextStyle:
    font: str = "comic"
    size: int = 22
    color: ColorBGR = (22, 22, 26)
    bg_color: ColorBGR = (252, 252, 254)
    border_color: ColorBGR = (24, 24, 28)
    border_w: int = 3
    outline_color: Optional[ColorBGR] = None
    outline_w: int = 0
    shadow: bool = True
    bubble_style: str = "speech"     # "speech","thought","shout","whisper","caption","banner"
    padding: int = 16
    line_spacing: float = 1.24
    align: str = "left"


class FontManager:
    """Automatic system & Google Fonts resolver with local disk caching."""

    CACHE_DIR = os.path.expanduser("~/.cache/chronotoon/fonts")
    _font_cache: Dict[Tuple[str, int], Any] = {}
    _path_cache: Dict[str, Optional[str]] = {}
    _failed_downloads: set = set()

    GOOGLE_ALIASES: Dict[str, str] = {
        "bangers": "Bangers",
        "comic": "Comic Neue",
        "fredoka": "Fredoka",
        "luckiest": "Luckiest Guy",
        "bungee": "Bungee",
        "marker": "Permanent Marker",
        "hand": "Patrick Hand",
        "oswald": "Oswald",
        "montserrat": "Montserrat",
        "roboto": "Roboto",
        "playfair": "Playfair Display",
        "cinzel": "Cinzel",
    }

    LOCAL_FALLBACKS: Dict[str, Tuple[str, ...]] = {
        "comic": (
            "/usr/share/fonts/opentype/tlwg/Loma-Bold.otf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/System/Library/Fonts/Supplemental/Comic Sans MS Bold.ttf",
            "C:/Windows/Fonts/comicbd.ttf",
        ),
        "display": (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "C:/Windows/Fonts/impact.ttf",
        ),
        "serif": (
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf",
            "C:/Windows/Fonts/georgiab.ttf",
        ),
        "sans": (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "C:/Windows/Fonts/arialbd.ttf",
        ),
    }

    @classmethod
    def _cached_file(cls, family: str) -> Optional[str]:
        slug = re.sub(r"[^a-z0-9]+", "_", family.lower()).strip("_")
        for ext in (".ttf", ".otf"):
            p = os.path.join(cls.CACHE_DIR, slug + ext)
            if os.path.exists(p) and os.path.getsize(p) > 2048:
                return p
        return None

    @classmethod
    def download_google_font(cls, family: str, timeout: float = 2.0) -> Optional[str]:
        fam = cls.GOOGLE_ALIASES.get(family.lower().strip(), family.strip())
        cached = cls._cached_file(fam)
        if cached:
            return cached
        if fam in cls._failed_downloads:
            return None
        try:
            os.makedirs(cls.CACHE_DIR, exist_ok=True)
            q = fam.replace(" ", "+")
            for suffix in (":wght@700", ""):
                url = f"https://fonts.googleapis.com/css2?family={q}{suffix}"
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/4.0"})
                try:
                    with urllib.request.urlopen(req, timeout=timeout) as resp:
                        css = resp.read().decode("utf-8", errors="ignore")
                    m = re.search(r"url\((https://[^)]+\.(?:ttf|otf))\)", css)
                    if m:
                        ttf_url = m.group(1)
                        ext = ".otf" if ttf_url.lower().endswith(".otf") else ".ttf"
                        slug = re.sub(r"[^a-z0-9]+", "_", fam.lower()).strip("_")
                        dst = os.path.join(cls.CACHE_DIR, slug + ext)
                        with urllib.request.urlopen(urllib.request.Request(ttf_url, headers={"User-Agent": "Mozilla/4.0"}), timeout=timeout) as fr:
                            data = fr.read()
                        if len(data) > 2048:
                            with open(dst, "wb") as out:
                                out.write(data)
                            cls._path_cache[family.lower()] = dst
                            return dst
                except Exception:
                    continue
        except Exception:
            pass
        cls._failed_downloads.add(fam)
        return None

    @classmethod
    def resolve_path(cls, font_spec: str = "comic", allow_download: bool = False) -> Optional[str]:
        key = (font_spec or "sans").strip()
        if os.path.exists(key):
            return key
        kl = key.lower()
        if kl in cls._path_cache:
            return cls._path_cache[kl]
        fam = cls.GOOGLE_ALIASES.get(kl, key)
        cached = cls._cached_file(fam)
        if cached:
            cls._path_cache[kl] = cached
            return cached
        if allow_download and (kl in cls.GOOGLE_ALIASES or " " in key):
            dl = cls.download_google_font(fam)
            if dl:
                return dl
        cat = "comic" if kl in ("comic", "hand", "fredoka") else (
            "display" if kl in ("bangers", "luckiest", "bungee", "marker", "display") else (
                "serif" if kl in ("serif", "playfair", "cinzel") else "sans"))
        for p in cls.LOCAL_FALLBACKS.get(cat, ()) + cls.LOCAL_FALLBACKS["sans"]:
            if os.path.exists(p):
                cls._path_cache[kl] = p
                return p
        try:
            import matplotlib
            mp = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans-Bold.ttf")
            if os.path.exists(mp):
                cls._path_cache[kl] = mp
                return mp
        except Exception:
            pass
        cls._path_cache[kl] = None
        return None

    @classmethod
    def get_font(cls, font_spec: str = "sans", size: int = 22):
        if not HAS_PIL:
            return None
        sz = max(8, int(size))
        key = (font_spec.lower(), sz)
        if key not in cls._font_cache:
            path = cls.resolve_path(font_spec)
            if path:
                try:
                    cls._font_cache[key] = ImageFont.truetype(path, sz)
                    return cls._font_cache[key]
                except Exception:
                    pass
            cls._font_cache[key] = ImageFont.load_default()
        return cls._font_cache[key]

    @classmethod
    def measure_lines(cls, text: str, font_spec: str, size: int, max_width_px: int = 380, line_spacing: float = 1.24) -> Tuple[List[str], int, int, int]:
        fnt = cls.get_font(font_spec, size)
        dr = ImageDraw.Draw(Image.new("RGB", (8, 8))) if HAS_PIL else None

        def tw_fn(s: str) -> int:
            if not s:
                return 0
            if dr and fnt:
                bb = dr.textbbox((0, 0), s, font=fnt)
                return int(bb[2] - bb[0])
            return int(len(s) * size * 0.62)

        lines: List[str] = []
        for para in text.splitlines() or [""]:
            cur = ""
            for w in para.split():
                cand = f"{cur} {w}".strip()
                if not cur or tw_fn(cand) <= max_width_px:
                    cur = cand
                else:
                    lines.append(cur)
                    cur = w
            if cur:
                lines.append(cur)
        if not lines:
            lines = [text]
        line_h = int(math.ceil(size * line_spacing))
        if dr and fnt:
            bb0 = dr.textbbox((0, 0), "Ag", font=fnt)
            line_h = max(line_h, int((bb0[3] - bb0[1]) * line_spacing) + 2)
        return lines, max(tw_fn(ln) for ln in lines), line_h * len(lines), line_h


def _draw_pil_lines(frame_bgr: np.ndarray, x0: int, y0: int, x1: int, y1: int, lines: List[str], line_h: int, st: TextStyle) -> None:
    if x1 <= x0 or y1 <= y0:
        return
    if not HAS_PIL:
        for i, line in enumerate(lines):
            cv2.putText(frame_bgr, line, (x0 + st.padding, y0 + st.padding + int(st.size * 0.85) + i * line_h),
                        cv2.FONT_HERSHEY_SIMPLEX, st.size / 28.0, st.color, max(2, st.size // 12), cv2.LINE_AA)
        return
    fnt = FontManager.get_font(st.font, st.size)
    roi = frame_bgr[y0:y1, x0:x1]
    pil_im = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil_im)
    fill_rgb = bgr_rgb(st.color)
    stroke_rgb = bgr_rgb(st.outline_color) if st.outline_color else None
    inner_w = max(1, (x1 - x0) - 2 * st.padding)
    bb0 = dr.textbbox((0, 0), "Ag", font=fnt)
    y_cur = st.padding - int(bb0[1] * 0.45)
    for line in lines:
        bb = dr.textbbox((0, 0), line, font=fnt)
        lw = bb[2] - bb[0]
        lx = st.padding - bb[0] + ((inner_w - lw) // 2 if st.align == "center" else ((inner_w - lw) if st.align == "right" else 0))
        if st.outline_w > 0 and stroke_rgb:
            dr.text((lx, y_cur), line, font=fnt, fill=fill_rgb, stroke_width=st.outline_w, stroke_fill=stroke_rgb)
        else:
            dr.text((lx, y_cur), line, font=fnt, fill=fill_rgb)
        y_cur += line_h
    frame_bgr[y0:y1, x0:x1] = cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR)


def _draw_rounded_rect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, r: int,
                       fill: ColorBGR, border: Optional[ColorBGR], bw: int, dashed: bool = False) -> None:
    r = max(2, min(r, (x1 - x0) // 2, (y1 - y0) // 2))
    pts = []
    for cx, cy, a0, a1 in [(x0 + r, y0 + r, 180, 270), (x1 - r, y0 + r, 270, 360), (x1 - r, y1 - r, 0, 90), (x0 + r, y1 - r, 90, 180)]:
        for k in range(7):
            ang = math.radians(lerp(a0, a1, k / 6.0))
            pts.append([int(round(cx + math.cos(ang) * r)), int(round(cy + math.sin(ang) * r))])
    arr = np.array(pts, np.int32)
    cv2.fillPoly(img, [arr], fill, cv2.LINE_AA)
    if border and bw > 0:
        if not dashed:
            cv2.polylines(img, [arr], True, border, bw, cv2.LINE_AA)
        else:
            for i in range(0, len(pts), 2):
                cv2.line(img, tuple(pts[i]), tuple(pts[(i + 1) % len(pts)]), border, bw, cv2.LINE_AA)


def draw_speech_bubble(
    frame_bgr: np.ndarray, text: str, target_xy: Pt, offset_xy: Pt = (0.0, -72.0),
    style: Optional[TextStyle] = None, max_chars_line: int = 24,
    occupied_rects: Optional[List[Tuple[int, int, int, int]]] = None,
) -> Optional[Tuple[int, int, int, int]]:
    if not text.strip():
        return None
    st = style or TextStyle()
    max_w_px = max(180, int(max_chars_line * st.size * 0.72))
    lines, tw, th, line_h = FontManager.measure_lines(text, st.font, st.size, max_width_px=max_w_px, line_spacing=st.line_spacing)
    bw, bh = max(96, tw + st.padding * 2 + 8), max(44, th + st.padding * 2)
    H, W = frame_bgr.shape[:2]
    bx = clamp(target_xy[0] + offset_xy[0], bw * 0.5 + 14, W - bw * 0.5 - 14)
    by = clamp(target_xy[1] + offset_xy[1], bh * 0.5 + 14, H - bh * 0.5 - 24)
    if occupied_rects:
        for _ in range(6):
            x0, y0, x1, y1 = int(bx - bw * 0.5), int(by - bh * 0.5), int(bx + bw * 0.5), int(by + bh * 0.5)
            hit = False
            for ox0, oy0, ox1, oy1 in occupied_rects:
                if x0 < ox1 + 8 and x1 + 8 > ox0 and y0 < oy1 + 8 and y1 + 8 > oy0:
                    by = max(bh * 0.5 + 12, oy0 - bh * 0.5 - 12)
                    hit = True
                    break
            if not hit:
                break
    x0, y0 = max(4, int(bx - bw * 0.5)), max(4, int(by - bh * 0.5))
    x1, y1 = min(W - 4, x0 + bw), min(H - 4, y0 + bh)
    x0, y0 = max(4, x1 - bw), max(4, y1 - bh)
    bx, by = (x0 + x1) * 0.5, (y0 + y1) * 0.5

    if st.shadow:
        sx0, sy0, sx1, sy1 = max(0, x0 + 5), max(0, y0 + 5), min(W, x1 + 5), min(H, y1 + 5)
        if sx1 > sx0 and sy1 > sy0:
            sh = frame_bgr[sy0:sy1, sx0:sx1]
            sh[:] = (sh.astype(np.uint16) * 3 // 4).astype(np.uint8)

    bstyle = st.bubble_style
    if bstyle == "thought":
        for tu, rad in ((0.35, 8), (0.58, 5)):
            cx_t, cy_t = int(lerp(bx, target_xy[0], tu)), y1 + (14 if rad == 8 else 28)
            cv2.circle(frame_bgr, (cx_t, cy_t), rad, st.bg_color, -1, cv2.LINE_AA)
            cv2.circle(frame_bgr, (cx_t, cy_t), rad, st.border_color, 2, cv2.LINE_AA)
        _draw_rounded_rect(frame_bgr, x0, y0, x1, y1, 22, st.bg_color, st.border_color, st.border_w)
    elif bstyle == "shout":
        rx, ry = (x1 - x0) * 0.5 + 14, (y1 - y0) * 0.5 + 14
        spikes = [[int(round(bx + math.cos(i * 2 * math.pi / 24) * rx * (1.16 if i % 2 == 0 else 0.90))),
                   int(round(by + math.sin(i * 2 * math.pi / 24) * ry * (1.16 if i % 2 == 0 else 0.90)))] for i in range(24)]
        sarr = np.array(spikes, np.int32)
        cv2.fillPoly(frame_bgr, [sarr], st.bg_color, cv2.LINE_AA)
        cv2.polylines(frame_bgr, [sarr], True, st.border_color, st.border_w, cv2.LINE_AA)
        tail = np.array([[int(bx - 10), y1], [int(bx + 10), y1],
                         [int(clamp(target_xy[0], x0 + 10, x1 - 10)), int(clamp(target_xy[1], y1 + 14, H - 6))]], np.int32)
        cv2.fillPoly(frame_bgr, [tail], st.bg_color, cv2.LINE_AA)
        cv2.polylines(frame_bgr, [tail], True, st.border_color, st.border_w, cv2.LINE_AA)
    elif bstyle in ("caption", "banner"):
        _draw_rounded_rect(frame_bgr, x0, y0, x1, y1, 8, st.bg_color, st.border_color, 2)
    else:
        tail = np.array([[int(bx - 10), y1 - 3], [int(bx + 10), y1 - 3],
                         [int(clamp(target_xy[0], x0 + 16, x1 - 16)), int(clamp(target_xy[1], y1 + 12, H - 6))]], np.int32)
        cv2.fillPoly(frame_bgr, [tail], st.bg_color, cv2.LINE_AA)
        cv2.polylines(frame_bgr, [tail], True, st.border_color, st.border_w, cv2.LINE_AA)
        _draw_rounded_rect(frame_bgr, x0, y0, x1, y1, 16, st.bg_color, st.border_color, st.border_w, dashed=(bstyle == "whisper"))

    _draw_pil_lines(frame_bgr, x0, y0, x1, y1, lines, line_h, st)
    rect = (x0, y0, x1, y1)
    if occupied_rects is not None:
        occupied_rects.append(rect)
    return rect


def draw_text_overlay(
    frame_bgr: np.ndarray, text: str, xy: Pt, font: str = "bangers", size: int = 44,
    color: ColorBGR = (255, 255, 255), outline_color: ColorBGR = (18, 18, 24),
    outline_w: int = 4, align: str = "center", bg_box: Optional[ColorBGR] = None, max_width_px: int = 1100,
) -> None:
    if not text.strip():
        return
    lines, tw, th, line_h = FontManager.measure_lines(text, font, size, max_width_px=max_width_px)
    H, W = frame_bgr.shape[:2]
    pad = 12
    bw, bh = tw + pad * 2 + 8, th + pad * 2
    x0 = int(clamp(xy[0] - (bw * 0.5 if align == "center" else (bw if align == "right" else 0)), 4, max(4, W - bw - 4)))
    y0 = int(clamp(xy[1] - bh * 0.5, 4, max(4, H - bh - 4)))
    x1, y1 = min(W - 4, x0 + bw), min(H - 4, y0 + bh)
    if bg_box is not None and x1 > x0 and y1 > y0:
        ov = frame_bgr[y0:y1, x0:x1].copy()
        _draw_rounded_rect(ov, 0, 0, x1 - x0, y1 - y0, 10, bg_box, None, 0)
        cv2.addWeighted(ov, 0.78, frame_bgr[y0:y1, x0:x1], 0.22, 0, frame_bgr[y0:y1, x0:x1])
    st = TextStyle(font=font, size=size, color=color, outline_color=outline_color, outline_w=outline_w, padding=pad, align=align)
    _draw_pil_lines(frame_bgr, x0, y0, x1, y1, lines, line_h, st)


# =============================================================================
# 3. AESTHETIC PROFILES & UNIFIED 2X SSAA VECTOR/CEL PAINTER
# =============================================================================

@dataclass
class AestheticProfile:
    name: str = "oversimplified"
    outline_w: float = 2.6
    ink_color: ColorBGR = (26, 24, 28)
    shade_strength: float = 0.04
    rim_strength: float = 0.0
    shadow_depth: float = 6.0
    rim_depth: float = 2.2
    light_dir: Pt = (-0.62, -0.78)
    paper_shadow: bool = False
    sketch_jitter: float = 0.0
    sketch_double_ink: bool = False
    auto_ink_tint: bool = False
    eye_mode: str = "dot"                 # "dot","countryball","expressive","kohl"
    limb_style: str = "uniform_stick"     # "uniform_stick","pure_stick","capsule","none"
    body_mode_override: Optional[str] = None
    allow_mouth: bool = True
    allow_nose: bool = False
    palette_soften: float = 0.12
    poster_contrast: float = 0.0


AESTHETIC_REGISTRY: Registry[AestheticProfile] = Registry("aesthetic")

AESTHETIC_REGISTRY.add("oversimplified", AestheticProfile(
    name="oversimplified", outline_w=2.6, ink_color=(24, 24, 28),
    shade_strength=0.05, rim_strength=0.0, eye_mode="dot",
    limb_style="uniform_stick", allow_mouth=True, allow_nose=False, palette_soften=0.14,
))

AESTHETIC_REGISTRY.add("countryball", AestheticProfile(
    name="countryball", outline_w=2.8, ink_color=(20, 20, 24),
    shade_strength=0.16, rim_strength=0.14, eye_mode="countryball",
    limb_style="none", body_mode_override="countryball",
    allow_mouth=False, allow_nose=False, palette_soften=0.05,
))

AESTHETIC_REGISTRY.add("cel_shaded", AestheticProfile(
    name="cel_shaded", outline_w=2.3, ink_color=(28, 24, 26),
    shade_strength=0.25, rim_strength=0.18, auto_ink_tint=True,
    eye_mode="expressive", limb_style="capsule", allow_mouth=True, allow_nose=True, palette_soften=0.04,
))

AESTHETIC_REGISTRY.add("sketch_doodle", AestheticProfile(
    name="sketch_doodle", outline_w=2.1, ink_color=(30, 28, 34),
    shade_strength=0.0, rim_strength=0.0, sketch_jitter=0.55, sketch_double_ink=True,
    eye_mode="dot", limb_style="pure_stick", allow_mouth=True, allow_nose=True, palette_soften=0.38,
))

AESTHETIC_REGISTRY.add("papercut", AestheticProfile(
    name="papercut", outline_w=1.6, ink_color=(42, 38, 36),
    shade_strength=0.08, rim_strength=0.10, paper_shadow=True,
    eye_mode="dot", limb_style="uniform_stick", allow_mouth=True, allow_nose=False, palette_soften=0.18,
))

AESTHETIC_REGISTRY.add("poster", AestheticProfile(
    name="poster", outline_w=3.2, ink_color=(18, 16, 20),
    shade_strength=0.38, rim_strength=0.12, shadow_depth=9.0,
    eye_mode="expressive", limb_style="capsule", allow_mouth=True, allow_nose=True,
    palette_soften=0.18, poster_contrast=0.24,
))


class Painter:
    """2x SSAA RGBA Vector/Cel Painter with unified DRY ROI shading & clipped pattern support."""

    def __init__(
        self, width: int, height: int, origin_x: float, origin_y: float,
        scale: float = 1.0, ssaa: int = 2, aesthetic: Optional[AestheticProfile] = None,
        anchor_bottom_px: Optional[float] = None, light_dir: Optional[Pt] = None,
    ):
        self.out_w, self.out_h = max(4, int(width)), max(4, int(height))
        self.ssaa = max(1, int(ssaa))
        self.w, self.h = self.out_w * self.ssaa, self.out_h * self.ssaa
        self.anchor_bottom_px = (self.out_h * 0.14) if anchor_bottom_px is None else float(anchor_bottom_px)
        self.origin_x, self.origin_y = float(origin_x), float(origin_y)
        self.scale = float(scale) * self.ssaa
        self.aesthetic = copy.copy(aesthetic) if aesthetic else copy.copy(AESTHETIC_REGISTRY.get("oversimplified"))
        if light_dir is not None:
            ln = math.hypot(*light_dir)
            if ln > 1e-5:
                self.aesthetic.light_dir = (light_dir[0] / ln, light_dir[1] / ln)
        self.buf = np.zeros((self.h, self.w, 4), dtype=np.uint8)
        self._px_offset = (0.0, 0.0)

    def _spawn_subpainter(self, local_buf: np.ndarray, x0: int, y0: int) -> "Painter":
        sub = object.__new__(Painter)
        sub.out_w, sub.out_h = local_buf.shape[1], local_buf.shape[0]
        sub.ssaa = self.ssaa
        sub.w, sub.h = local_buf.shape[1], local_buf.shape[0]
        sub.anchor_bottom_px = self.anchor_bottom_px
        sub.origin_x, sub.origin_y = self.origin_x, self.origin_y
        sub.scale = self.scale
        sub.aesthetic = copy.copy(self.aesthetic)
        sub.aesthetic.paper_shadow = False
        sub.aesthetic.shade_strength = 0.0
        sub.aesthetic.rim_strength = 0.0
        sub.aesthetic.sketch_double_ink = False
        sub.buf = local_buf
        sub._px_offset = (self._px_offset[0] - x0, self._px_offset[1] - y0)
        sub._full_cx = getattr(self, "_full_cx", self.w * 0.5)
        sub._full_cy = getattr(self, "_full_cy", self.h - self.anchor_bottom_px * self.ssaa)
        return sub

    def to_px_f(self, pt: Pt) -> Pt:
        fcx = getattr(self, "_full_cx", self.w * 0.5)
        fcy = getattr(self, "_full_cy", self.h - self.anchor_bottom_px * self.ssaa)
        return (
            (pt[0] - self.origin_x) * self.scale + fcx + self._px_offset[0],
            (pt[1] - self.origin_y) * self.scale + fcy + self._px_offset[1],
        )

    def to_arr(self, pts: Sequence[Pt]) -> np.ndarray:
        arr = np.empty((len(pts), 2), dtype=np.int32)
        fcx = getattr(self, "_full_cx", self.w * 0.5)
        fcy = getattr(self, "_full_cy", self.h - self.anchor_bottom_px * self.ssaa)
        ox, oy, sc = self.origin_x, self.origin_y, self.scale
        px_ox, px_oy = self._px_offset
        for i, (px, py) in enumerate(pts):
            arr[i, 0] = int(round((px - ox) * sc + fcx + px_ox))
            arr[i, 1] = int(round((py - oy) * sc + fcy + px_oy))
        return arr

    def grade_color(self, col: ColorBGR) -> ColorBGR:
        ae = self.aesthetic
        c = col
        if ae.palette_soften > 0.01:
            c = mix_bgr(c, (226, 228, 232), ae.palette_soften * 0.35)
        if ae.poster_contrast > 0.01:
            c = tuple(int(clamp(lerp(ch, 240 if ch > 128 else 28, ae.poster_contrast), 0, 255)) for ch in c)  # type: ignore
        return c

    def _ow(self, ow: Optional[float]) -> int:
        v = self.aesthetic.outline_w if ow is None else ow
        return 0 if v <= 0.01 else max(1, int(round(v * self.scale)))

    def _ink(self, fill: ColorBGR, oc: Optional[ColorBGR]) -> ColorBGR:
        if oc is not None:
            return oc
        if self.aesthetic.auto_ink_tint:
            return mix_bgr(self.aesthetic.ink_color, shade_bgr(fill, -0.78), 0.30)
        return self.aesthetic.ink_color

    @staticmethod
    def _blend_mask(roi: np.ndarray, mask: np.ndarray, rgb: ColorBGR, alpha: int) -> None:
        a = (mask.astype(np.float32) / 255.0) * (alpha / 255.0)
        da = roi[:, :, 3].astype(np.float32) / 255.0
        oa = a + da * (1.0 - a)
        safe = np.maximum(oa, 1e-5)
        out_rgb = (np.array(rgb, np.float32)[None, None, :] * a[:, :, None] +
                   roi[:, :, :3].astype(np.float32) * (da * (1.0 - a))[:, :, None]) / safe[:, :, None]
        roi[:, :, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
        roi[:, :, 3] = np.clip(oa * 255.0, 0, 255).astype(np.uint8)

    @staticmethod
    def _composite_local(dst_roi: np.ndarray, src_rgba: np.ndarray) -> None:
        sa = src_rgba[:, :, 3].astype(np.float32) / 255.0
        da = dst_roi[:, :, 3].astype(np.float32) / 255.0
        oa = sa + da * (1.0 - sa)
        safe = np.maximum(oa, 1e-5)
        out_rgb = (src_rgba[:, :, :3].astype(np.float32) * sa[:, :, None] +
                   dst_roi[:, :, :3].astype(np.float32) * (da * (1.0 - sa))[:, :, None]) / safe[:, :, None]
        dst_roi[:, :, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
        dst_roi[:, :, 3] = np.clip(oa * 255.0, 0, 255).astype(np.uint8)

    # def _paper_shadow(self, arr: np.ndarray, offset: Pt = (3.5, 4.5), alpha: int = 56) -> None:
    #     sh = ar[Or + np.array([[int(round(offset[0] * self.scale)), int(round(offset[1] * self.scale))]], dtype=np.int32)
    #     x0, y0 = max(0, int(sh[:, 0].min()) - 4), max(0, int(sh[:, 1].min()) - 4)
    #     x1, y1 = min(self.w, int(sh[:, 0].max()) + 5), min(self.h, int(sh[:, 1].max()) + 5)
    #     if x1 <= x0 or y1 <= y0:
    #         return
    #     m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    #     cv2.fillPoly(m, [sh - np.array([[x0, y0]], dtype=np.int32)], 255, cv2.LINE_AA)
    #     k = max(3, int(round(3 * self.scale)) | 1)
    #     self._blend_mask(self.buf[y0:y1, x0:x1], cv2.GaussianBlur(m, (k, k), 0), (0, 0, 0), alpha)

    def _paper_shadow(self, arr: np.ndarray, offset: Pt = (3.5, 4.5), alpha: int = 56) -> None:
        if arr.shape[0] == 0:
            return
        dx = int(round(offset[0] * self.scale))
        dy = int(round(offset[1] * self.scale))
        sh = arr + np.array([[dx, dy]], dtype=np.int32)

        x0, y0 = max(0, int(sh[:, 0].min()) - 4), max(0, int(sh[:, 1].min()) - 4)
        x1, y1 = min(self.w, int(sh[:, 0].max()) + 5), min(self.h, int(sh[:, 1].max()) + 5)
        if x1 <= x0 or y1 <= y0:
            return

        m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.fillPoly(m, [sh - np.array([[x0, y0]], dtype=np.int32)], 255, cv2.LINE_AA)
        k = max(3, int(round(3 * self.scale)) | 1)
        self._blend_mask(self.buf[y0:y1, x0:x1], cv2.GaussianBlur(m, (k, k), 0), (0, 0, 0), alpha)
        
    @staticmethod
    def _shift_edge(mask: np.ndarray, sx: int, sy: int) -> Optional[np.ndarray]:
        h, w = mask.shape
        if abs(sx) >= w or abs(sy) >= h or (sx == 0 and sy == 0):
            return None
        shf = np.zeros_like(mask)
        cw, ch = w - abs(sx), h - abs(sy)
        if cw <= 0 or ch <= 0:
            return None
        shf[max(0, sy):max(0, sy) + ch, max(0, sx):max(0, sx) + cw] = \
            mask[max(0, -sy):max(0, -sy) + ch, max(0, -sx):max(0, -sx) + cw]
        return (mask > 205) & (shf < 128)

    def _cel_shade_roi(
        self, roi: np.ndarray, mask: np.ndarray,
        sh_str: float, rm_str: float, sd: float, rd: float,
    ) -> None:
        lx, ly = self.aesthetic.light_dir
        sh_m = None
        if sh_str > 0.005 and sd > 0.1:
            sh_m = self._shift_edge(mask, int(round(lx * sd * self.scale)), int(round(ly * sd * self.scale)))
            if sh_m is not None:
                roi[sh_m, :3] = np.clip(roi[sh_m, :3].astype(np.float32) * (1.0 - sh_str), 0, 255).astype(np.uint8)
        if rm_str > 0.005 and rd > 0.1:
            rm_m = self._shift_edge(mask, int(round(-lx * rd * self.scale)), int(round(-ly * rd * self.scale)))
            if rm_m is not None:
                if sh_m is not None:
                    rm_m = rm_m & (~sh_m)
                roi[rm_m, :3] = np.clip(
                    roi[rm_m, :3].astype(np.float32) + (255.0 - roi[rm_m, :3].astype(np.float32)) * rm_str, 0, 255
                ).astype(np.uint8)

    def _paint_shape_roi(
        self, x0: int, y0: int, x1: int, y1: int,
        draw_fn: Callable[[np.ndarray, Any], None],
        fill: ColorBGR, outline_color: Optional[ColorBGR], outline_w: Optional[float],
        shade: Optional[float], rim: Optional[float],
        shadow_depth: Optional[float], rim_depth: Optional[float],
        alpha: int,
    ) -> None:
        if x1 <= x0 or y1 <= y0:
            return
        roi = self.buf[y0:y1, x0:x1]
        ow = self._ow(outline_w)
        col = self.grade_color(fill)
        sh = self.aesthetic.shade_strength if shade is None else shade
        rm = self.aesthetic.rim_strength if rim is None else rim
        sd = self.aesthetic.shadow_depth if shadow_depth is None else shadow_depth
        rd = self.aesthetic.rim_depth if rim_depth is None else rim_depth
        if alpha >= 254:
            draw_fn(roi, ((*col, 255), -1, cv2.LINE_AA))
            if sh > 0.005 or rm > 0.005:
                m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
                draw_fn(m, (255, -1, cv2.LINE_AA))
                self._cel_shade_roi(roi, m, sh, rm, sd, rd)
        else:
            m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            draw_fn(m, (255, -1, cv2.LINE_AA))
            self._blend_mask(roi, m, col, alpha)
        if ow > 0:
            ink = self._ink(col, outline_color)
            draw_fn(roi, ((*ink, 255), ow, cv2.LINE_AA))

    def fill_shaded_poly(
        self, pts: Sequence[Pt], fill: ColorBGR, outline_color: Optional[ColorBGR] = None,
        outline_w: Optional[float] = None, shade: Optional[float] = None, rim: Optional[float] = None,
        shadow_depth: Optional[float] = None, rim_depth: Optional[float] = None,
        paper_shadow: Optional[bool] = None, alpha: int = 255, seed: int = 11,
    ) -> None:
        if len(pts) < 3:
            return
        if self.aesthetic.sketch_jitter > 0.01:
            rng = random.Random(seed)
            j = self.aesthetic.sketch_jitter
            pts = [(p[0] + rng.uniform(-j, j), p[1] + rng.uniform(-j, j)) for p in pts]
        arr = self.to_arr(pts)
        pad = self._ow(outline_w) + 6
        x0, y0 = max(0, int(arr[:, 0].min()) - pad), max(0, int(arr[:, 1].min()) - pad)
        x1, y1 = min(self.w, int(arr[:, 0].max()) + pad + 1), min(self.h, int(arr[:, 1].max()) + pad + 1)
        if x1 <= x0 or y1 <= y0:
            return
        use_ps = (self.aesthetic.paper_shadow if paper_shadow is None else paper_shadow) and alpha >= 200
        if use_ps and (x1 - x0) >= 12 * self.ssaa and (y1 - y0) >= 12 * self.ssaa:
            self._paper_shadow(arr)
        larr = arr - np.array([[x0, y0]], dtype=np.int32)

        def _draw(dst: np.ndarray, spec: Tuple[Any, int, int]) -> None:
            col, thick, lt = spec
            if thick < 0:
                cv2.fillPoly(dst, [larr], col, lt)
            else:
                cv2.polylines(dst, [larr], True, col, thick, lt)

        self._paint_shape_roi(x0, y0, x1, y1, _draw, fill, outline_color, outline_w, shade, rim, shadow_depth, rim_depth, alpha)
        if self.aesthetic.sketch_double_ink and self._ow(outline_w) > 0 and alpha >= 200:
            ow_s = max(1.0, (self.aesthetic.outline_w if outline_w is None else outline_w) * 0.48)
            self.draw_stroke([(p[0] + 1.4, p[1] - 1.1) for p in pts], self.aesthetic.ink_color, ow_s, closed=True, alpha=115)

    def fill_shaded_ellipse(
        self, center: Pt, axes: Tuple[float, float], angle_deg: float, fill: ColorBGR,
        outline_color: Optional[ColorBGR] = None, outline_w: Optional[float] = None,
        shade: Optional[float] = None, rim: Optional[float] = None,
        paper_shadow: Optional[bool] = None, alpha: int = 255,
    ) -> None:
        if self.aesthetic.sketch_jitter > 0.01 and self._ow(outline_w) > 0 and min(axes) >= 8.0 and alpha >= 250:
            ra = math.radians(angle_deg)
            ca, sa = math.cos(ra), math.sin(ra)
            poly = [
                (center[0] + math.cos(k * math.pi / 9) * axes[0] * ca - math.sin(k * math.pi / 9) * axes[1] * sa,
                 center[1] + math.cos(k * math.pi / 9) * axes[0] * sa + math.sin(k * math.pi / 9) * axes[1] * ca)
                for k in range(18)
            ]
            self.fill_shaded_poly(poly, fill, outline_color=outline_color, outline_w=outline_w,
                                  shade=shade, rim=rim, paper_shadow=paper_shadow, alpha=alpha, seed=int(abs(center[0] + center[1])))
            return

        rx, ry = max(0.5, axes[0] * self.scale), max(0.5, axes[1] * self.scale)
        cx_f, cy_f = self.to_px_f(center)
        cx, cy = int(round(cx_f)), int(round(cy_f))
        ax, ay = max(1, int(round(rx))), max(1, int(round(ry)))
        pad = max(ax, ay) + self._ow(outline_w) + 6
        x0, y0, x1, y1 = max(0, cx - pad), max(0, cy - pad), min(self.w, cx + pad + 1), min(self.h, cy + pad + 1)
        if x1 <= x0 or y1 <= y0:
            return
        use_ps = (self.aesthetic.paper_shadow if paper_shadow is None else paper_shadow) and alpha >= 200 and max(axes) >= 8.0
        if use_ps:
            ra = math.radians(angle_deg)
            ca, sa = math.cos(ra), math.sin(ra)
            self._paper_shadow(self.to_arr([
                (center[0] + math.cos(k * math.pi / 9) * axes[0] * ca - math.sin(k * math.pi / 9) * axes[1] * sa,
                 center[1] + math.cos(k * math.pi / 9) * axes[0] * sa + math.sin(k * math.pi / 9) * axes[1] * ca)
                for k in range(18)
            ]))
        lcx, lcy = cx - x0, cy - y0

        def _draw(dst: np.ndarray, spec: Tuple[Any, int, int]) -> None:
            col, thick, lt = spec
            cv2.ellipse(dst, (lcx, lcy), (ax, ay), angle_deg, 0, 360, col, thick, lt)

        self._paint_shape_roi(x0, y0, x1, y1, _draw, fill, outline_color, outline_w, shade, rim, None, None, alpha)

    def fill_shaded_circle(self, center: Pt, radius: float, fill: ColorBGR, **kw) -> None:
        self.fill_shaded_ellipse(center, (radius, radius), 0.0, fill, **kw)

    def fill_clipped_ellipse(
        self, center: Pt, axes: Tuple[float, float], angle_deg: float, base_fill: ColorBGR,
        layers_fn: Callable[["Painter"], None], outline_color: Optional[ColorBGR] = None,
        outline_w: Optional[float] = None, shade: Optional[float] = None, rim: Optional[float] = None,
        paper_shadow: Optional[bool] = None,
    ) -> None:
        """Draws multi-layer vector patterns (flags, collars) cleanly masked to an AA ellipse."""
        rx, ry = max(1.0, axes[0] * self.scale), max(1.0, axes[1] * self.scale)
        cx_f, cy_f = self.to_px_f(center)
        cx, cy = int(round(cx_f)), int(round(cy_f))
        ax, ay = max(1, int(round(rx))), max(1, int(round(ry)))
        ow = self._ow(outline_w)
        pad = max(ax, ay) + ow + 6
        x0, y0, x1, y1 = max(0, cx - pad), max(0, cy - pad), min(self.w, cx + pad + 1), min(self.h, cy + pad + 1)
        if x1 <= x0 or y1 <= y0:
            return
        if self.aesthetic.paper_shadow if paper_shadow is None else paper_shadow:
            ra = math.radians(angle_deg)
            ca, sa = math.cos(ra), math.sin(ra)
            self._paper_shadow(self.to_arr([
                (center[0] + math.cos(k * math.pi / 9) * axes[0] * ca - math.sin(k * math.pi / 9) * axes[1] * sa,
                 center[1] + math.cos(k * math.pi / 9) * axes[0] * sa + math.sin(k * math.pi / 9) * axes[1] * ca)
                for k in range(18)
            ]))
        lh, lw = y1 - y0, x1 - x0
        lcx, lcy = cx - x0, cy - y0
        mask = np.zeros((lh, lw), dtype=np.uint8)
        cv2.ellipse(mask, (lcx, lcy), (ax, ay), angle_deg, 0, 360, 255, -1, cv2.LINE_AA)
        local = np.zeros((lh, lw, 4), dtype=np.uint8)
        bf = self.grade_color(base_fill)
        cv2.ellipse(local, (lcx, lcy), (ax, ay), angle_deg, 0, 360, (*bf, 255), -1, cv2.LINE_AA)
        sub_p = self._spawn_subpainter(local, x0, y0)
        layers_fn(sub_p)
        local[:, :, 3] = np.minimum(local[:, :, 3], mask)
        sh = self.aesthetic.shade_strength if shade is None else shade
        rm = self.aesthetic.rim_strength if rim is None else rim
        if sh > 0.005 or rm > 0.005:
            self._cel_shade_roi(local, mask, sh, rm, self.aesthetic.shadow_depth, self.aesthetic.rim_depth)
        roi = self.buf[y0:y1, x0:x1]
        self._composite_local(roi, local)
        if ow > 0:
            ink = self._ink(bf, outline_color)
            cv2.ellipse(roi, (lcx, lcy), (ax, ay), angle_deg, 0, 360, (*ink, 255), ow, cv2.LINE_AA)
            if self.aesthetic.sketch_double_ink:
                cv2.ellipse(roi, (lcx + int(round(1.4 * self.scale)), lcy - int(round(1.1 * self.scale))),
                            (ax, ay), angle_deg, 0, 360, (*ink, 115), max(1, ow // 2), cv2.LINE_AA)

    def fill_clipped_rect(
        self, x0_w: float, y0_w: float, x1_w: float, y1_w: float, base_fill: ColorBGR,
        layers_fn: Callable[["Painter"], None], outline_color: Optional[ColorBGR] = None, outline_w: float = 1.8,
    ) -> None:
        p0 = self.to_px_f((min(x0_w, x1_w), min(y0_w, y1_w)))
        p1 = self.to_px_f((max(x0_w, x1_w), max(y0_w, y1_w)))
        ix0, iy0 = max(0, int(math.floor(p0[0]))), max(0, int(math.floor(p0[1])))
        ix1, iy1 = min(self.w, int(math.ceil(p1[0]))), min(self.h, int(math.ceil(p1[1])))
        if ix1 <= ix0 or iy1 <= iy0:
            return
        local = np.zeros((iy1 - iy0, ix1 - ix0, 4), dtype=np.uint8)
        bf = self.grade_color(base_fill)
        local[:, :] = (*bf, 255)
        sub_p = self._spawn_subpainter(local, ix0, iy0)
        layers_fn(sub_p)
        roi = self.buf[iy0:iy1, ix0:ix1]
        self._composite_local(roi, local)
        ow = self._ow(outline_w)
        if ow > 0:
            ink = self._ink(bf, outline_color)
            cv2.rectangle(roi, (0, 0), (ix1 - ix0 - 1, iy1 - iy0 - 1), (*ink, 255), ow, cv2.LINE_AA)

    def draw_stroke(
        self, pts: Sequence[Pt], color: Optional[ColorBGR] = None,
        thickness: float = 2.4, closed: bool = False, alpha: int = 255,
    ) -> None:
        if len(pts) < 2:
            return
        c = self.aesthetic.ink_color if color is None else self.grade_color(color)
        th = max(1, int(round(thickness * self.scale)))
        arr = self.to_arr(pts)
        if alpha >= 254:
            cv2.polylines(self.buf, [arr], closed, (*c, 255), th, cv2.LINE_AA)
        else:
            pad = th + 4
            x0, y0 = max(0, int(arr[:, 0].min()) - pad), max(0, int(arr[:, 1].min()) - pad)
            x1, y1 = min(self.w, int(arr[:, 0].max()) + pad + 1), min(self.h, int(arr[:, 1].max()) + pad + 1)
            if x1 <= x0 or y1 <= y0:
                return
            m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            cv2.polylines(m, [arr - np.array([[x0, y0]], dtype=np.int32)], closed, 255, th, cv2.LINE_AA)
            self._blend_mask(self.buf[y0:y1, x0:x1], m, c, alpha)

    def draw_limb_chain(
        self, p0: Pt, p1: Pt, p2: Pt, r0: float, r1: float, r2: float, fill: ColorBGR,
        pure_stick: bool = False, curve_blend: float = 0.25, outline_w: Optional[float] = None,
        outline_color: Optional[ColorBGR] = None,
    ) -> None:
        if pure_stick or max(r0, r1, r2) <= 2.4:
            ink = self._ink(fill, outline_color)
            self.draw_stroke([p0, p1, p2], ink, max(2.2, r1 * 1.45))
            if self.aesthetic.sketch_double_ink:
                self.draw_stroke([(p0[0] + 1.2, p0[1] - 0.9), (p1[0] + 1.2, p1[1] - 0.9), (p2[0] + 1.2, p2[1] - 0.9)],
                                 ink, max(1.2, r1 * 0.75), alpha=110)
            return
        poly = build_limb_ribbon(p0, p1, p2, r0, r1, r2, curve_blend=curve_blend)
        self.fill_shaded_poly(poly, fill, outline_color=outline_color, outline_w=outline_w, shadow_depth=3.5, rim_depth=1.5)

    def draw_ground_shadow(self, cx: float, cy: float, rx: float, ry: float, alpha: int = 75) -> None:
        px, py = self.to_px_f((cx, cy))
        cv2.ellipse(
            self.buf, (int(round(px)), int(round(py))),
            (max(1, int(round(rx * self.scale))), max(1, int(round(ry * self.scale)))),
            0.0, 0, 360, (20, 18, 22, alpha), -1, cv2.LINE_AA,
        )

    def downsample(self) -> np.ndarray:
        return self.buf if self.ssaa == 1 else cv2.resize(self.buf, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA)


def composite_rgba_onto_bgr(dst_bgr: np.ndarray, sprite_rgba: np.ndarray, dst_x: int, dst_y: int) -> None:
    """Fast tight-cropped uint16 Porter-Duff alpha compositing."""
    H, W = dst_bgr.shape[:2]
    sh, sw = sprite_rgba.shape[:2]
    x0, y0 = max(0, dst_x), max(0, dst_y)
    x1, y1 = min(W, dst_x + sw), min(H, dst_y + sh)
    if x1 <= x0 or y1 <= y0:
        return
    src = sprite_rgba[y0 - dst_y:y1 - dst_y, x0 - dst_x:x1 - dst_x]
    a_ch = src[:, :, 3]
    nz_y = np.any(a_ch > 0, axis=1)
    if not nz_y.any():
        return
    nz_x = np.any(a_ch > 0, axis=0)
    ry0, ry1 = int(np.argmax(nz_y)), len(nz_y) - int(np.argmax(nz_y[::-1]))
    rx0, rx1 = int(np.argmax(nz_x)), len(nz_x) - int(np.argmax(nz_x[::-1]))
    sc = src[ry0:ry1, rx0:rx1]
    sa = sc[:, :, 3]
    roi = dst_bgr[y0 + ry0:y0 + ry1, x0 + rx0:x0 + rx1]
    op = (sa == 255)
    if op.any():
        roi[op] = sc[op, :3]
    semi = (sa > 0) & (~op)
    if semi.any():
        a = sa[semi, None].astype(np.uint16)
        roi[semi] = ((sc[semi, :3].astype(np.uint16) * a + roi[semi].astype(np.uint16) * (255 - a) + 127) // 255).astype(np.uint8)


# =============================================================================
# 4. UNIFIED POSE, COSTUME, BODY PROFILES & 2.5D SKELETON SOLVER
# =============================================================================

@dataclass
class LimbPose:
    upper_angle: float = 0.0
    lower_angle: float = 0.0
    end_angle: float = 0.0
    hand_pose: str = "open"          # "open","fist","point","peace","thumbs_up","wave","grip","salute"
    ik_target: Optional[Pt] = None

    def copy(self) -> "LimbPose":
        return LimbPose(self.upper_angle, self.lower_angle, self.end_angle, self.hand_pose, self.ik_target)

    def lerp(self, o: "LimbPose", t: float) -> "LimbPose":
        ik = o.ik_target if t >= 0.5 else self.ik_target
        if self.ik_target is not None and o.ik_target is not None:
            ik = (lerp(self.ik_target[0], o.ik_target[0], t), lerp(self.ik_target[1], o.ik_target[1], t))
        return LimbPose(
            lerp(self.upper_angle, o.upper_angle, t),
            lerp(self.lower_angle, o.lower_angle, t),
            lerp(self.end_angle, o.end_angle, t),
            o.hand_pose if t >= 0.5 else self.hand_pose,
            ik,
        )


@dataclass
class FaceState:
    eye_open_L: float = 1.0
    eye_open_R: float = 1.0
    squint_L: float = 0.0
    squint_R: float = 0.0
    brow_L: float = 0.0
    brow_R: float = 0.0
    brow_tilt_L: float = 0.0
    brow_tilt_R: float = 0.0
    look_x: float = 0.0
    look_y: float = 0.0
    pupil_scale: float = 1.0
    eye_fx: str = "normal"           # "normal","happy_arc","dead_x","stars","hearts","dollar","spiral","fire"
    mouth_preset: str = "neutral"
    mouth_open: float = 0.0
    mouth_smile: float = 0.12
    mouth_width: float = 1.0
    mouth_skew: float = 0.0
    blush: float = 0.0
    tears: float = 0.0
    sweat_drop: float = 0.0
    anger_vein: float = 0.0
    red_face: float = 0.0
    mustache_wiggle: float = 0.0

    def copy(self) -> "FaceState":
        return copy.copy(self)

    def lerp(self, o: "FaceState", t: float) -> "FaceState":
        return FaceState(
            lerp(self.eye_open_L, o.eye_open_L, t), lerp(self.eye_open_R, o.eye_open_R, t),
            lerp(self.squint_L, o.squint_L, t), lerp(self.squint_R, o.squint_R, t),
            lerp(self.brow_L, o.brow_L, t), lerp(self.brow_R, o.brow_R, t),
            lerp(self.brow_tilt_L, o.brow_tilt_L, t), lerp(self.brow_tilt_R, o.brow_tilt_R, t),
            lerp(self.look_x, o.look_x, t), lerp(self.look_y, o.look_y, t),
            lerp(self.pupil_scale, o.pupil_scale, t),
            o.eye_fx if t >= 0.5 else self.eye_fx,
            o.mouth_preset if t >= 0.5 else self.mouth_preset,
            lerp(self.mouth_open, o.mouth_open, t), lerp(self.mouth_smile, o.mouth_smile, t),
            lerp(self.mouth_width, o.mouth_width, t), lerp(self.mouth_skew, o.mouth_skew, t),
            lerp(self.blush, o.blush, t), lerp(self.tears, o.tears, t),
            lerp(self.sweat_drop, o.sweat_drop, t), lerp(self.anger_vein, o.anger_vein, t),
            lerp(self.red_face, o.red_face, t), lerp(self.mustache_wiggle, o.mustache_wiggle, t),
        )


@dataclass
class RigPose:
    x: float = 0.0
    y: float = 0.0
    elevation: float = 0.0
    scale: float = 1.0
    facing: int = 1
    turn_pan: Optional[float] = None  # 2.5D head/body pan in [-1..+1] (0 = straight front)
    lean: float = 0.0
    torso_squash: float = 0.0
    crouch: float = 0.0
    hip_bob_y: float = 0.0
    shoulder_shrug: float = 0.0
    head_tilt: float = 0.0
    head_nod: float = 0.0
    head_squash: float = 0.0
    head_shake_x: float = 0.0
    arm_L: LimbPose = field(default_factory=lambda: LimbPose(12.0, 12.0))
    arm_R: LimbPose = field(default_factory=lambda: LimbPose(-12.0, 12.0))
    leg_L: LimbPose = field(default_factory=lambda: LimbPose(4.0, -2.0))
    leg_R: LimbPose = field(default_factory=lambda: LimbPose(-4.0, -2.0))
    face: FaceState = field(default_factory=FaceState)
    cape_flow: float = 0.0

    def effective_pan(self) -> float:
        if self.turn_pan is not None:
            return clamp(self.turn_pan, -1.0, 1.0)
        return 0.72 if self.facing >= 0 else -0.72

    def copy(self) -> "RigPose":
        return RigPose(
            self.x, self.y, self.elevation, self.scale, self.facing, self.turn_pan,
            self.lean, self.torso_squash, self.crouch, self.hip_bob_y, self.shoulder_shrug,
            self.head_tilt, self.head_nod, self.head_squash, self.head_shake_x,
            self.arm_L.copy(), self.arm_R.copy(), self.leg_L.copy(), self.leg_R.copy(),
            self.face.copy(), self.cape_flow,
        )

    def lerp(self, o: "RigPose", t: float) -> "RigPose":
        pan = lerp(self.effective_pan(), o.effective_pan(), t)
        tp = pan if (self.turn_pan is not None or o.turn_pan is not None or (self.facing != o.facing)) else None
        return RigPose(
            lerp(self.x, o.x, t), lerp(self.y, o.y, t), lerp(self.elevation, o.elevation, t),
            lerp(self.scale, o.scale, t), 1 if pan >= 0 else -1, tp,
            lerp(self.lean, o.lean, t), lerp(self.torso_squash, o.torso_squash, t),
            lerp(self.crouch, o.crouch, t), lerp(self.hip_bob_y, o.hip_bob_y, t),
            lerp(self.shoulder_shrug, o.shoulder_shrug, t),
            lerp(self.head_tilt, o.head_tilt, t), lerp(self.head_nod, o.head_nod, t),
            lerp(self.head_squash, o.head_squash, t), lerp(self.head_shake_x, o.head_shake_x, t),
            self.arm_L.lerp(o.arm_L, t), self.arm_R.lerp(o.arm_R, t),
            self.leg_L.lerp(o.leg_L, t), self.leg_R.lerp(o.leg_R, t),
            self.face.lerp(o.face, t), lerp(self.cape_flow, o.cape_flow, t),
        )


@dataclass
class Costume:
    uniform: str = "stick_plain"
    primary_color: ColorBGR = (78, 92, 108)
    secondary_color: ColorBGR = (225, 215, 195)
    accent_color: ColorBGR = (52, 185, 225)
    pants_color: ColorBGR = (48, 52, 62)
    shoe_color: ColorBGR = (32, 30, 34)
    hat: Optional[str] = None
    hat_color: ColorBGR = (52, 62, 72)
    hair: str = "none"
    hair_color: ColorBGR = (44, 30, 22)
    glasses: Optional[str] = None
    glasses_color: ColorBGR = (45, 185, 225)
    facial_hair: str = "none"
    facial_hair_color: ColorBGR = (32, 24, 20)
    face_detail: str = "none"         # "none","kohl","wrinkles","scar","freckles"
    ears: str = "none"                # "none","human"
    flag: Optional[str] = None        # Always render head as Countryball flag
    nation_flag: Optional[str] = None # Auto-applied when rendered in countryball aesthetic
    emblem: str = "none"              # "iron_cross","crown","star","ankh","winged_sun","eagle","union","none"
    cape_color: Optional[ColorBGR] = None
    prop_L: Optional[str] = None
    prop_R: Optional[str] = None
    prop_flag: Optional[str] = None

    def copy(self) -> "Costume":
        return copy.copy(self)


@dataclass
class BodyProfile:
    body_mode: str = "stick_doodle"   # "stick_doodle","waddling_head","countryball","countryball_limbs"
    head_rx: float = 44.0
    head_ry: float = 42.0
    neck_len: float = 4.0
    torso_h: float = 48.0
    shoulder_w: float = 18.0
    waist_w: float = 16.0
    hip_w: float = 17.0
    arm_upper_len: float = 24.0
    arm_fore_len: float = 22.0
    arm_r: float = 4.2
    leg_thigh_len: float = 24.0
    leg_shin_len: float = 24.0
    leg_r: float = 4.6
    foot_len: float = 17.0
    foot_h: float = 8.0
    hand_radius: float = 5.5
    eye_y_ratio: float = -0.04
    eye_sep_ratio: float = 0.31
    mouth_y_ratio: float = 0.36
    draw_head_collar: bool = True

    @property
    def has_torso(self) -> bool:
        return self.body_mode == "stick_doodle"

    @property
    def has_arms(self) -> bool:
        return self.body_mode in ("stick_doodle", "waddling_head", "countryball_limbs")

    @property
    def has_legs(self) -> bool:
        return self.body_mode in ("stick_doodle", "waddling_head", "countryball_limbs")


BODY_PRESETS: Dict[str, BodyProfile] = {
    "stick_doodle": BodyProfile(body_mode="stick_doodle"),
    "tall_doodle": BodyProfile(
        body_mode="stick_doodle", head_rx=42, head_ry=40, torso_h=58,
        shoulder_w=20, waist_w=17, hip_w=19, arm_upper_len=27, arm_fore_len=25,
        leg_thigh_len=28, leg_shin_len=28,
    ),
    "chubby_doodle": BodyProfile(
        body_mode="stick_doodle", head_rx=46, head_ry=44, torso_h=50,
        shoulder_w=23, waist_w=26, hip_w=25, arm_upper_len=23, arm_fore_len=21,
        leg_thigh_len=22, leg_shin_len=22, arm_r=4.8, leg_r=5.2,
    ),
    "waddling_head": BodyProfile(
        body_mode="waddling_head", head_rx=48, head_ry=46, neck_len=0, torso_h=0,
        arm_upper_len=20, arm_fore_len=19, arm_r=2.8,
        leg_thigh_len=19, leg_shin_len=19, leg_r=3.0, foot_len=15, foot_h=7,
        hand_radius=4.8, eye_y_ratio=-0.08, mouth_y_ratio=0.34,
    ),
    "countryball": BodyProfile(
        body_mode="countryball", head_rx=54, head_ry=50, neck_len=0, torso_h=0,
        eye_y_ratio=-0.06, eye_sep_ratio=0.34, draw_head_collar=False,
    ),
    "countryball_limbs": BodyProfile(
        body_mode="countryball_limbs", head_rx=50, head_ry=47, neck_len=0, torso_h=0,
        arm_upper_len=21, arm_fore_len=19, arm_r=3.2,
        leg_thigh_len=19, leg_shin_len=19, leg_r=3.4, foot_len=15, foot_h=7,
        eye_y_ratio=-0.08, eye_sep_ratio=0.33, draw_head_collar=False,
    ),
}


@dataclass
class CharacterSpec:
    name: str
    skin_color: ColorBGR = (182, 212, 245)
    aesthetic: str = "oversimplified"
    body: BodyProfile = field(default_factory=BodyProfile)
    costume: Costume = field(default_factory=Costume)
    glove_color: Optional[ColorBGR] = None


@dataclass
class HeadSpace:
    """Volume-preserving 2.5D head coordinate frame supporting smooth turnarounds & squash."""
    pivot: Pt
    center: Pt
    rx: float
    ry: float
    tilt_deg: float
    pan: float
    squash: float

    @property
    def dir_sign(self) -> float:
        return 1.0 if self.pan >= 0.0 else -1.0

    @property
    def abs_pan(self) -> float:
        return abs(self.pan)

    @property
    def eff_rx(self) -> float:
        return self.rx * (1.0 + self.squash * 0.45)

    @property
    def eff_ry(self) -> float:
        return self.ry * (1.0 - self.squash * 0.45)

    def _rot(self, lx: float, ly: float) -> Pt:
        return rot_pt((self.center[0] + lx, self.center[1] + ly), self.pivot, self.tilt_deg * self.dir_sign)

    def face_cx(self, parallax: float = 0.75) -> float:
        return self.rx * 0.22 * self.pan * parallax

    def skull_pt(self, hx: float, hy: float) -> Pt:
        lx = hx * (1.0 + self.squash * 0.45) * self.dir_sign
        ly = hy * (1.0 - self.squash * 0.45)
        return self._rot(lx, ly)

    def poly_skull(self, pts: Sequence[Pt]) -> List[Pt]:
        return [self.skull_pt(x, y) for x, y in pts]

    def pt_face(self, dx: float, hy: float, parallax: float = 0.78) -> Pt:
        lx = self.face_cx(parallax) + dx * (1.0 + self.squash * 0.45) * (0.94 + 0.06 * self.abs_pan)
        ly = hy * (1.0 - self.squash * 0.45)
        return self._rot(lx, ly)

    def poly_face(self, pts: Sequence[Pt], parallax: float = 0.78) -> List[Pt]:
        return [self.pt_face(x, y, parallax) for x, y in pts]

    def pt_dir(self, dx_fwd: float, hy: float, parallax: float = 0.88) -> Pt:
        lx = self.face_cx(parallax) + dx_fwd * (1.0 + self.squash * 0.45) * self.pan
        ly = hy * (1.0 - self.squash * 0.45)
        return self._rot(lx, ly)

    def vec_angle(self, deg: float) -> float:
        return (deg + self.tilt_deg) * self.dir_sign


@dataclass
class SkeletonFrame:
    pan: float
    facing_sign: int
    pelvis: Pt
    chest: Pt
    neck_top: Pt
    head: HeadSpace
    shoulder_L: Pt; elbow_L: Pt; wrist_L: Pt; arm_ang_L: float
    shoulder_R: Pt; elbow_R: Pt; wrist_R: Pt; arm_ang_R: float
    hip_L: Pt; knee_L: Pt; ankle_L: Pt; foot_ang_L: float
    hip_R: Pt; knee_R: Pt; ankle_R: Pt; foot_ang_R: float
    torso_poly: List[Pt]
    torso_left_edge: List[Pt]
    torso_right_edge: List[Pt]


def solve_skeleton(spec: CharacterSpec, pose: RigPose, ae: AestheticProfile) -> SkeletonFrame:
    b = copy.copy(spec.body)
    if ae.body_mode_override == "countryball" and b.body_mode not in ("countryball", "countryball_limbs"):
        b = copy.copy(BODY_PRESETS["countryball"])
    pan = pose.effective_pan()
    fsign = 1 if pan >= 0 else -1
    tp = abs(pan)

    sole_off = b.foot_h * 0.88 if b.has_legs else 0.0
    base_leg_h = (b.leg_thigh_len + b.leg_shin_len) * 0.992 + sole_off + 1.5 if b.has_legs else 0.0
    crouch_drop = clamp(pose.crouch, 0.0, 0.85) * (base_leg_h * 0.42)
    sq_t = 1.0 - clamp(pose.torso_squash, -0.35, 0.35) * 0.50
    w_sq = 1.0 + clamp(pose.torso_squash, -0.35, 0.35) * 0.35

    lr = math.radians(pose.lean) * pan
    up_x, up_y = math.sin(lr), -math.cos(lr)
    lat_dir = fsign * (0.86 + 0.14 * tp)
    fwd_x, fwd_y = math.cos(lr) * lat_dir, math.sin(lr) * lat_dir

    if not b.has_legs:
        eff_ry = b.head_ry * (1.0 - clamp(pose.head_squash, -0.35, 0.35) * 0.45)
        pelvis = (0.0, -pose.elevation + pose.hip_bob_y)
        chest = (pelvis[0] + up_x * eff_ry * 0.6, pelvis[1] + up_y * eff_ry * 0.6)
        neck_top = pelvis
        head_c = (pose.head_shake_x + up_x * eff_ry * 0.96, pelvis[1] - eff_ry + pose.head_nod * 2.0)
        head = HeadSpace(pelvis, head_c, b.head_rx, b.head_ry, pose.head_tilt, pan, pose.head_squash)
        sh_L = (head_c[0] - b.head_rx * 1.12 * fsign, head_c[1] + b.head_ry * 0.25)
        sh_R = (head_c[0] + b.head_rx * 1.12 * fsign, head_c[1] + b.head_ry * 0.25)
        hip_L = hip_R = pelvis
        empty_t: List[Pt] = []
        torso_l = torso_r = empty_t
    elif not b.has_torso:
        hip_y = -(base_leg_h - crouch_drop) - pose.elevation + pose.hip_bob_y
        pelvis = (0.0, hip_y)
        hc_y = hip_y - b.head_ry * 0.78 + pose.head_nod * 2.0
        head_c = (pose.head_shake_x + up_x * b.head_ry * 0.2, hc_y)
        chest = head_c
        neck_top = (head_c[0], head_c[1] + b.head_ry * 0.5)
        head = HeadSpace(pelvis, head_c, b.head_rx, b.head_ry, pose.head_tilt, pan, pose.head_squash)
        shrug = clamp(pose.shoulder_shrug, 0.0, 1.0) * 6.0
        sh_L = (head_c[0] + fwd_x * b.head_rx * lerp(0.95, 0.78, tp), head_c[1] + b.head_ry * 0.30 - shrug)
        sh_R = (head_c[0] - fwd_x * b.head_rx * lerp(0.95, 0.72, tp), head_c[1] + b.head_ry * 0.30 - shrug)
        hip_L = (pelvis[0] + fwd_x * b.head_rx * lerp(0.40, 0.30, tp), pelvis[1])
        hip_R = (pelvis[0] - fwd_x * b.head_rx * lerp(0.40, 0.26, tp), pelvis[1])
        empty_t = []
        torso_l = torso_r = empty_t
    else:
        pelvis = (0.0, -(base_leg_h - crouch_drop) - pose.elevation + pose.hip_bob_y)
        th = b.torso_h * sq_t
        tpt = lambda along, lat: (
            pelvis[0] + up_x * along + fwd_x * lat * w_sq,
            pelvis[1] + up_y * along + fwd_y * lat * w_sq,
        )
        chest = tpt(th * 0.65, 0.0)
        neck_top = tpt(th + b.neck_len, 0.0)
        eff_ry = b.head_ry * (1.0 - clamp(pose.head_squash, -0.35, 0.35) * 0.45)
        head_c = (
            pose.head_shake_x + neck_top[0] + up_x * (eff_ry * 0.82) + fwd_x * (pose.head_nod * 2.5 * tp),
            neck_top[1] + up_y * (eff_ry * 0.82) + pose.head_nod * 2.5,
        )
        head = HeadSpace(neck_top, head_c, b.head_rx, b.head_ry, pose.head_tilt, pan, pose.head_squash)

        sw, ww, hw = b.shoulder_w, b.waist_w, b.hip_w
        l_hip, l_waist, l_sh = tpt(0.0, -hw), tpt(th * 0.45, -ww), tpt(th, -sw)
        r_hip, r_waist, r_sh = tpt(0.0, hw), tpt(th * 0.45, ww), tpt(th, sw)
        empty_t = [l_hip, l_waist, l_sh, r_sh, r_waist, r_hip]
        torso_l = [l_hip, l_waist, l_sh]
        torso_r = [r_hip, r_waist, r_sh]
        shrug = clamp(pose.shoulder_shrug, 0.0, 1.0) * 6.0
        if spec.costume.uniform == "stick_plain":
            sh_L = tpt(th * 0.88 + shrug, sw * 0.14)
            sh_R = tpt(th * 0.88 + shrug, -sw * 0.14)
            hip_L = tpt(2.0, hw * 0.14)
            hip_R = tpt(2.0, -hw * 0.14)
        else:
            sh_L = tpt(th * 0.88 + shrug, sw * lerp(0.95, 0.65, tp))
            sh_R = tpt(th * 0.88 + shrug, -sw * lerp(0.95, 0.45, tp))
            hip_L = tpt(2.0, hw * lerp(0.65, 0.48, tp))
            hip_R = tpt(2.0, -hw * lerp(0.65, 0.40, tp))

    def solve_arm(root: Pt, lp: LimbPose) -> Tuple[Pt, Pt, float]:
        if not b.has_arms:
            if lp.ik_target is not None:
                tgt = (lp.ik_target[0] * fsign, lp.ik_target[1] - pose.elevation)
                return root, tgt, lp.end_angle * fsign
            return root, (root[0] + math.sin(math.radians(lp.upper_angle) * fsign) * 10.0,
                          root[1] - abs(lp.upper_angle) * 0.25), lp.end_angle * fsign
        if lp.ik_target is not None:
            mid, end = solve_2bone_ik(root, (lp.ik_target[0] * fsign, lp.ik_target[1] - pose.elevation),
                                      b.arm_upper_len, b.arm_fore_len, -fsign)
            return mid, end, math.degrees(math.atan2(end[1] - mid[1], end[0] - mid[0])) + lp.end_angle * fsign
        a1 = math.radians(lp.upper_angle) * fsign
        a2 = math.radians(lp.upper_angle + lp.lower_angle) * fsign
        mid = (root[0] + math.sin(a1) * b.arm_upper_len, root[1] + math.cos(a1) * b.arm_upper_len)
        end = (mid[0] + math.sin(a2) * b.arm_fore_len, mid[1] + math.cos(a2) * b.arm_fore_len)
        return mid, end, math.degrees(math.atan2(end[1] - mid[1], end[0] - mid[0])) + lp.end_angle * fsign

    def solve_leg(root: Pt, lp: LimbPose) -> Tuple[Pt, Pt, float]:
        if not b.has_legs:
            return root, root, 0.0
        if lp.ik_target is not None:
            mid, end = solve_2bone_ik(root, (lp.ik_target[0] * fsign, lp.ik_target[1] - pose.elevation),
                                      b.leg_thigh_len, b.leg_shin_len, fsign)
            return mid, end, lp.end_angle
        ua, la = lp.upper_angle + pose.crouch * 46.0, lp.lower_angle - pose.crouch * 84.0
        a1 = math.radians(ua) * fsign
        a2 = math.radians(ua + la) * fsign
        mid = (root[0] + math.sin(a1) * b.leg_thigh_len, root[1] + math.cos(a1) * b.leg_thigh_len)
        return mid, (mid[0] + math.sin(a2) * b.leg_shin_len, mid[1] + math.cos(a2) * b.leg_shin_len), lp.end_angle

    el_L, wr_L, aa_L = solve_arm(sh_L, pose.arm_L)
    el_R, wr_R, aa_R = solve_arm(sh_R, pose.arm_R)
    kn_L, an_L, fa_L = solve_leg(hip_L, pose.leg_L)
    kn_R, an_R, fa_R = solve_leg(hip_R, pose.leg_R)
    return SkeletonFrame(
        pan, fsign, pelvis, chest, neck_top, head,
        sh_L, el_L, wr_L, aa_L, sh_R, el_R, wr_R, aa_R,
        hip_L, kn_L, an_L, fa_L, hip_R, kn_R, an_R, fa_R,
        empty_t, torso_l, torso_r,
    )


# =============================================================================
# 5. MODULAR REGISTRIES: FLAGS, EMBLEMS, HATS, HAIR, FACIAL HAIR, UNIFORMS, PROPS
# =============================================================================

FlagFn = Callable[["Painter", "HeadSpace"], None]
EmblemFn = Callable[["Painter", Pt, float, ColorBGR], None]
HatFn = Callable[["Painter", "CharacterSpec", "SkeletonFrame", "RigPose"], None]
HairFn = Callable[["Painter", "CharacterSpec", "SkeletonFrame", "RigPose"], None]
FacialHairFn = Callable[["Painter", "CharacterSpec", "SkeletonFrame", "RigPose"], None]
GlassesFn = Callable[["Painter", "CharacterSpec", "SkeletonFrame"], None]
UniformFn = Callable[["TorsoCtx"], None]
PropFn = Callable[["PropCtx"], None]

FLAG_REGISTRY: Registry[FlagFn] = Registry("flag")
EMBLEM_REGISTRY: Registry[EmblemFn] = Registry("emblem")
HAT_REGISTRY: Registry[HatFn] = Registry("hat")
HAIR_REGISTRY: Registry[HairFn] = Registry("hair")
FACIAL_HAIR_REGISTRY: Registry[FacialHairFn] = Registry("facial_hair")
GLASSES_REGISTRY: Registry[GlassesFn] = Registry("glasses")
UNIFORM_REGISTRY: Registry[UniformFn] = Registry("uniform")
PROP_REGISTRY: Registry[PropFn] = Registry("prop")


def _rect_pts(x0: float, y0: float, x1: float, y1: float) -> List[Pt]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _star_pts(cx: float, cy: float, r_out: float, r_in: float, n: int = 5) -> List[Pt]:
    pts = []
    for k in range(n * 2):
        ang = math.radians(k * (180.0 / n) - 90.0)
        rr = r_out if k % 2 == 0 else r_in
        pts.append((cx + math.cos(ang) * rr, cy + math.sin(ang) * rr))
    return pts


def _draw_flag_box(p: Painter, flag_name: str, x0: float, y0: float, x1: float, y1: float) -> None:
    """Renders any registered flag cleanly clipped inside a rectangle."""
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    fake_h = HeadSpace((cx, cy), (cx, cy), w * 0.48, h * 0.48, 0.0, 0.0, 0.0)
    p.fill_clipped_rect(x0, y0, x1, y1, (240, 240, 244), lambda sub: FLAG_REGISTRY.get(flag_name, "uk")(sub, fake_h), outline_w=1.8)


# --- 5A. EMBLEMS ---

@EMBLEM_REGISTRY.register("none")
def _emb_none(p: Painter, c: Pt, r: float, col: ColorBGR) -> None:
    pass


@EMBLEM_REGISTRY.register("star")
def _emb_star(p: Painter, c: Pt, r: float, col: ColorBGR) -> None:
    p.fill_shaded_poly(_star_pts(c[0], c[1], r, r * 0.42, 5), col, outline_w=1.0, shade=0.0, rim=0.0, paper_shadow=False)


@EMBLEM_REGISTRY.register("iron_cross")
def _emb_iron_cross(p: Painter, c: Pt, r: float, col: ColorBGR) -> None:
    t, f = r * 0.32, r * 0.96
    pts = [
        (c[0] - t, c[1] - t), (c[0] - t * 1.4, c[1] - f), (c[0] + t * 1.4, c[1] - f), (c[0] + t, c[1] - t),
        (c[0] + f, c[1] - t * 1.4), (c[0] + f, c[1] + t * 1.4), (c[0] + t, c[1] + t),
        (c[0] + t * 1.4, c[1] + f), (c[0] - t * 1.4, c[1] + f), (c[0] - t, c[1] + t),
        (c[0] - f, c[1] + t * 1.4), (c[0] - f, c[1] - t * 1.4),
    ]
    p.fill_shaded_poly(pts, (32, 32, 36), outline_color=(238, 240, 244), outline_w=1.2, shade=0.0, rim=0.0, paper_shadow=False)


@EMBLEM_REGISTRY.register("crown")
def _emb_crown(p: Painter, c: Pt, r: float, col: ColorBGR) -> None:
    pts = [(c[0] - r, c[1] + r * 0.6), (c[0] - r * 1.1, c[1] - r * 0.5), (c[0] - r * 0.45, c[1]),
           (c[0], c[1] - r * 0.8), (c[0] + r * 0.45, c[1]), (c[0] + r * 1.1, c[1] - r * 0.5), (c[0] + r, c[1] + r * 0.6)]
    p.fill_shaded_poly(pts, col, outline_w=1.0, shade=0.0, rim=0.0, paper_shadow=False)


@EMBLEM_REGISTRY.register("ankh")
def _emb_ankh(p: Painter, c: Pt, r: float, col: ColorBGR) -> None:
    p.draw_stroke([(c[0], c[1] - r * 0.1), (c[0], c[1] + r)], col, max(1.8, r * 0.28))
    p.draw_stroke([(c[0] - r * 0.65, c[1] + r * 0.2), (c[0] + r * 0.65, c[1] + r * 0.2)], col, max(1.8, r * 0.26))
    p.fill_shaded_circle((c[0], c[1] - r * 0.45), r * 0.36, col, outline_w=1.0, shade=0.0, rim=0.0, paper_shadow=False)


@EMBLEM_REGISTRY.register("winged_sun")
def _emb_winged_sun(p: Painter, c: Pt, r: float, col: ColorBGR) -> None:
    for sgn in (-1.0, 1.0):
        p.fill_shaded_poly([(c[0], c[1]), (c[0] + sgn * r * 1.9, c[1] - r * 0.45),
                            (c[0] + sgn * r * 1.5, c[1] + r * 0.28), (c[0] + sgn * r * 0.4, c[1] + r * 0.25)],
                           col, outline_w=1.0, shade=0.0, rim=0.0, paper_shadow=False)
    p.fill_shaded_circle(c, r * 0.48, (48, 82, 225), outline_color=col, outline_w=1.4, shade=0.0, rim=0.0, paper_shadow=False)


@EMBLEM_REGISTRY.register("eagle")
def _emb_eagle(p: Painter, c: Pt, r: float, col: ColorBGR) -> None:
    p.fill_shaded_poly([
        (c[0] - r * 1.6, c[1] - r * 0.3), (c[0] + r * 1.6, c[1] - r * 0.3),
        (c[0] + r * 1.1, c[1] + r * 0.25), (c[0] + r * 0.2, c[1] + r * 0.2),
        (c[0], c[1] + r * 0.8), (c[0] - r * 0.2, c[1] + r * 0.2), (c[0] - r * 1.1, c[1] + r * 0.25),
    ], col, outline_w=0.9, shade=0.0, rim=0.0, paper_shadow=False)


@EMBLEM_REGISTRY.register("union")
def _emb_union(p: Painter, c: Pt, r: float, col: ColorBGR) -> None:
    p.fill_shaded_poly(_rect_pts(c[0] - r, c[1] - r * 0.65, c[0] + r, c[1] + r * 0.65),
                       (140, 52, 32), outline_w=1.0, shade=0.0, rim=0.0, paper_shadow=False)
    p.draw_stroke([(c[0] - r, c[1]), (c[0] + r, c[1])], (248, 248, 250), 2.5)
    p.draw_stroke([(c[0], c[1] - r * 0.65), (c[0], c[1] + r * 0.65)], (248, 248, 250), 2.5)
    p.draw_stroke([(c[0] - r, c[1]), (c[0] + r, c[1])], (42, 42, 212), 1.4)
    p.draw_stroke([(c[0], c[1] - r * 0.65), (c[0], c[1] + r * 0.65)], (42, 42, 212), 1.4)


# --- 5B. COUNTRYBALL FLAGS ---

def _draw_stripes(p: Painter, h: HeadSpace, colors: Sequence[ColorBGR], horizontal: bool = True) -> None:
    rx, ry = h.eff_rx * 1.06, h.eff_ry * 1.06
    n = len(colors)
    for i, col in enumerate(colors):
        if horizontal:
            y0, y1 = lerp(-ry, ry, i / n), lerp(-ry, ry, (i + 1) / n)
            pts = h.poly_skull(_rect_pts(-rx, y0, rx, y1 + 1.0))
        else:
            x0, x1 = lerp(-rx, rx, i / n), lerp(-rx, rx, (i + 1) / n)
            pts = h.poly_skull(_rect_pts(x0, -ry, x1 + 1.0, ry))
        p.fill_shaded_poly(pts, col, outline_w=0.0, shade=0.0, rim=0.0, paper_shadow=False)


def register_tricolor(name: str, colors: Sequence[ColorBGR], horizontal: bool = True) -> None:
    def _fn(p: Painter, h: HeadSpace) -> None:
        _draw_stripes(p, h, colors, horizontal=horizontal)
    FLAG_REGISTRY.add(name, _fn)


register_tricolor("germany_modern", [(26, 26, 30), (38, 38, 210), (35, 205, 245)], True)
register_tricolor("germany_imperial", [(26, 26, 30), (245, 245, 248), (38, 38, 205)], True)
register_tricolor("weimar", [(26, 26, 30), (38, 38, 210), (35, 205, 245)], True)
register_tricolor("france", [(172, 68, 34), (246, 246, 248), (44, 52, 212)], False)
register_tricolor("italy", [(72, 162, 52), (246, 246, 248), (48, 52, 212)], False)
register_tricolor("poland", [(44, 52, 215), (246, 246, 248)], True)


@FLAG_REGISTRY.register("uk")
def _flag_uk(p: Painter, h: HeadSpace) -> None:
    rx, ry = h.eff_rx * 1.06, h.eff_ry * 1.06
    m = min(rx, ry)
    p.fill_shaded_poly(h.poly_skull(_rect_pts(-rx, -ry, rx, ry)), (132, 48, 28), outline_w=0.0, shade=0.0, rim=0.0)
    for sx in (-1.0, 1.0):
        p.draw_stroke([h.skull_pt(-rx, -sx * ry), h.skull_pt(rx, sx * ry)], (248, 248, 250), max(2.0, m * 0.22))
    for sx in (-1.0, 1.0):
        p.draw_stroke([h.skull_pt(-rx, -sx * ry), h.skull_pt(rx, sx * ry)], (42, 44, 212), max(1.0, m * 0.10))
    p.draw_stroke([h.skull_pt(-rx, 0), h.skull_pt(rx, 0)], (248, 248, 250), max(2.6, m * 0.28))
    p.draw_stroke([h.skull_pt(0, -ry), h.skull_pt(0, ry)], (248, 248, 250), max(2.6, m * 0.28))
    p.draw_stroke([h.skull_pt(-rx, 0), h.skull_pt(rx, 0)], (42, 44, 212), max(1.5, m * 0.17))
    p.draw_stroke([h.skull_pt(0, -ry), h.skull_pt(0, ry)], (42, 44, 212), max(1.5, m * 0.17))


FLAG_REGISTRY.add("victorian_uk", _flag_uk)
FLAG_REGISTRY.add("british_empire", _flag_uk)


@FLAG_REGISTRY.register("germany_ww2")
def _flag_ger_ww2(p: Painter, h: HeadSpace) -> None:
    rx, ry = h.eff_rx * 1.06, h.eff_ry * 1.06
    m = min(rx, ry)
    p.fill_shaded_poly(h.poly_skull(_rect_pts(-rx, -ry, rx, ry)), (42, 40, 198), outline_w=0.0, shade=0.0, rim=0.0)
    c = h.pt_face(0.0, 0.0, 0.45)
    p.draw_stroke([h.skull_pt(-rx, 0), h.skull_pt(rx, 0)], (24, 24, 28), max(1.8, m * 0.16))
    p.draw_stroke([h.skull_pt(0, -ry), h.skull_pt(0, ry)], (24, 24, 28), max(1.8, m * 0.16))
    p.fill_shaded_circle(c, m * 0.42, (246, 246, 248), outline_color=(24, 24, 28), outline_w=1.8, shade=0.0, rim=0.0, paper_shadow=False)
    _emb_iron_cross(p, c, m * 0.30, (24, 24, 28))


@FLAG_REGISTRY.register("ussr")
def _flag_ussr(p: Painter, h: HeadSpace) -> None:
    rx, ry = h.eff_rx * 1.06, h.eff_ry * 1.06
    m = min(rx, ry)
    p.fill_shaded_poly(h.poly_skull(_rect_pts(-rx, -ry, rx, ry)), (36, 38, 198), outline_w=0.0, shade=0.0, rim=0.0)
    c = h.pt_face(-rx * 0.25, -ry * 0.22, 0.45)
    p.fill_shaded_poly(_star_pts(c[0], c[1], m * 0.22, m * 0.10, 5), (45, 212, 248), outline_w=0.0, shade=0.0, rim=0.0, paper_shadow=False)
    p.draw_stroke([(c[0] - m * 0.10, c[1] + m * 0.34), (c[0] + m * 0.14, c[1] + m * 0.12)], (45, 212, 248), max(1.2, m * 0.05))


@FLAG_REGISTRY.register("usa")
def _flag_usa(p: Painter, h: HeadSpace) -> None:
    rx, ry = h.eff_rx * 1.06, h.eff_ry * 1.06
    _draw_stripes(p, h, [(44, 48, 206), (246, 246, 248)] * 4, horizontal=True)
    p.fill_shaded_poly(h.poly_skull(_rect_pts(-rx, -ry, 0.0, ry * 0.08)), (128, 52, 32), outline_w=0.0, shade=0.0, rim=0.0)
    for sy in (-0.55, -0.22):
        for sx in (-0.65, -0.32):
            p.fill_shaded_circle(h.skull_pt(rx * sx, ry * sy), max(1.2, min(rx, ry) * 0.05),
                                 (248, 248, 250), outline_w=0.0, shade=0.0, rim=0.0, paper_shadow=False)


@FLAG_REGISTRY.register("japan")
def _flag_japan(p: Painter, h: HeadSpace) -> None:
    rx, ry = h.eff_rx * 1.06, h.eff_ry * 1.06
    p.fill_shaded_poly(h.poly_skull(_rect_pts(-rx, -ry, rx, ry)), (248, 248, 250), outline_w=0.0, shade=0.0, rim=0.0)
    p.fill_shaded_circle(h.pt_face(0.0, 0.0, 0.45), min(rx, ry) * 0.42, (42, 42, 198), outline_w=0.0, shade=0.0, rim=0.0, paper_shadow=False)


@FLAG_REGISTRY.register("egypt_ancient")
def _flag_egypt_ancient(p: Painter, h: HeadSpace) -> None:
    _draw_stripes(p, h, [(172, 198, 232), (168, 92, 38), (58, 184, 232), (172, 198, 232)], horizontal=True)
    _emb_winged_sun(p, h.pt_face(0.0, h.ry * 0.34, 0.45), min(h.rx, h.ry) * 0.24, (52, 205, 245))


@FLAG_REGISTRY.register("egypt_modern")
def _flag_egypt_modern(p: Painter, h: HeadSpace) -> None:
    _draw_stripes(p, h, [(42, 42, 204), (246, 246, 248), (26, 26, 30)], True)
    _emb_eagle(p, h.pt_face(0.0, 0.0, 0.45), min(h.rx, h.ry) * 0.16, (48, 188, 232))


@FLAG_REGISTRY.register("rome")
def _flag_rome(p: Painter, h: HeadSpace) -> None:
    rx, ry = h.eff_rx * 1.06, h.eff_ry * 1.06
    p.fill_shaded_poly(h.poly_skull(_rect_pts(-rx, -ry, rx, ry)), (42, 36, 172), outline_w=0.0, shade=0.0, rim=0.0)
    c = h.pt_face(0.0, 0.0, 0.45)
    r = min(rx, ry) * 0.42
    p.draw_stroke([(c[0] + math.cos(a) * r, c[1] + math.sin(a) * r)
                   for a in [math.radians(d) for d in range(135, 405, 20)]], (52, 212, 245), max(1.8, r * 0.14))


# --- 5C. HATS & HEADWEAR ---

@HAT_REGISTRY.register("none")
def _hat_none(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    pass


@HAT_REGISTRY.register("stahlhelm")
def _hat_stahlhelm(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry, col = sk.head, sk.head.rx, sk.head.ry, spec.costume.hat_color
    bk = 0.22 * h.abs_pan
    pts = h.poly_skull([
        (-rx * (1.06 + bk), -ry * 0.20), (-rx * (0.98 + bk * 0.6), -ry * 0.44), (-rx * 0.96, -ry * 1.02),
        (0.0, -ry * 1.24), (rx * 0.96, -ry * 1.02), (rx * 1.02, -ry * 0.56),
        (rx * (1.10 + 0.08 * h.abs_pan), -ry * 0.44), (rx * 0.96, -ry * 0.34), (-rx * 0.98, -ry * 0.18),
    ])
    p.fill_shaded_poly(pts, col)
    p.fill_shaded_circle(h.skull_pt(-rx * 0.38, -ry * 0.60), 2.8, shade_bgr(col, 0.35), outline_w=1.0, paper_shadow=False)


@HAT_REGISTRY.register("german_officer_cap")
def _hat_ger_cap(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry, col = sk.head, sk.head.rx, sk.head.ry, spec.costume.hat_color
    p.fill_shaded_poly(h.poly_skull([
        (-rx * 1.02, -ry * 0.64), (-rx * 1.18, -ry * 1.38), (0.0, -ry * 1.28), (rx * 1.18, -ry * 1.38), (rx * 1.02, -ry * 0.64)
    ]), col)
    p.fill_shaded_poly(h.poly_skull([(-rx * 1.00, -ry * 0.72), (rx * 1.00, -ry * 0.72), (rx * 1.00, -ry * 0.48), (-rx * 1.00, -ry * 0.48)]), (28, 30, 34))
    vf = rx * (0.85 + 0.38 * h.abs_pan)
    p.fill_shaded_poly(h.poly_skull([(0.0, -ry * 0.54), (vf, -ry * 0.42), (vf * 0.95, -ry * 0.30), (0.0, -ry * 0.44)]), (24, 24, 28))
    EMBLEM_REGISTRY.get("eagle")(p, h.pt_face(0.0, -ry * 1.02, 0.55), rx * 0.16, (230, 234, 238))


@HAT_REGISTRY.register("brodie_helmet")
def _hat_brodie(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry, col = sk.head, sk.head.rx, sk.head.ry, spec.costume.hat_color
    p.fill_shaded_poly(h.poly_skull([
        (-rx * 0.94, -ry * 0.52), (-rx * 0.76, -ry * 1.06), (0.0, -ry * 1.18), (rx * 0.76, -ry * 1.06), (rx * 0.94, -ry * 0.52)
    ]), col)
    p.fill_shaded_poly(h.poly_skull([
        (-rx * 1.34, -ry * 0.52), (rx * 1.34, -ry * 0.52), (rx * 1.26, -ry * 0.38), (-rx * 1.26, -ry * 0.38)
    ]), shade_bgr(col, -0.10))
    p.draw_stroke([h.skull_pt(-rx * 0.78, -ry * 0.36), h.skull_pt(-rx * 0.48, ry * 0.85), h.skull_pt(rx * 0.48, ry * 0.85), h.skull_pt(rx * 0.78, -ry * 0.36)], (52, 74, 102), 1.8)


@HAT_REGISTRY.register("bowler")
def _hat_bowler(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry, col = sk.head, sk.head.rx, sk.head.ry, spec.costume.hat_color
    p.fill_shaded_poly(h.poly_skull([
        (-rx * 0.82, -ry * 0.62), (-rx * 0.72, -ry * 1.18), (0.0, -ry * 1.32), (rx * 0.72, -ry * 1.18), (rx * 0.82, -ry * 0.62)
    ]), col)
    p.fill_shaded_poly(h.poly_skull([(-rx * 1.15, -ry * 0.62), (rx * 1.15, -ry * 0.62), (rx * 1.10, -ry * 0.50), (-rx * 1.10, -ry * 0.50)]), col)
    p.draw_stroke([h.skull_pt(-rx * 0.80, -ry * 0.64), h.skull_pt(rx * 0.80, -ry * 0.64)], (45, 45, 55), 3.0)


@HAT_REGISTRY.register("top_hat")
def _hat_top_hat(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry, col = sk.head, sk.head.rx, sk.head.ry, spec.costume.hat_color
    p.fill_shaded_poly(h.poly_skull([(-rx * 0.72, -ry * 0.66), (-rx * 0.78, -ry * 1.72), (rx * 0.78, -ry * 1.72), (rx * 0.72, -ry * 0.66)]), col)
    p.fill_shaded_poly(h.poly_skull([(-rx * 0.74, -ry * 0.84), (rx * 0.74, -ry * 0.84), (rx * 0.72, -ry * 0.66), (-rx * 0.72, -ry * 0.66)]), spec.costume.accent_color, outline_w=1.2)
    p.fill_shaded_poly(h.poly_skull([(-rx * 1.16, -ry * 0.66), (rx * 1.16, -ry * 0.66), (rx * 1.10, -ry * 0.52), (-rx * 1.10, -ry * 0.52)]), col)


@HAT_REGISTRY.register("pith_helmet")
def _hat_pith(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry, col = sk.head, sk.head.rx, sk.head.ry, spec.costume.hat_color
    p.fill_shaded_poly(h.poly_skull([
        (-rx * 0.94, -ry * 0.54), (-rx * 0.72, -ry * 1.24), (0.0, -ry * 1.36), (rx * 0.72, -ry * 1.24), (rx * 0.94, -ry * 0.54)
    ]), col)
    p.fill_shaded_circle(h.skull_pt(0.0, -ry * 1.40), 4.5, (52, 185, 225), paper_shadow=False)
    fr = rx * (1.14 + 0.16 * h.abs_pan)
    p.fill_shaded_poly(h.poly_skull([(-rx * 1.16, -ry * 0.54), (fr, -ry * 0.44), (fr * 0.94, -ry * 0.30), (-rx * 1.10, -ry * 0.40)]), shade_bgr(col, -0.06))
    p.draw_stroke([h.skull_pt(-rx * 0.92, -ry * 0.58), h.skull_pt(rx * 0.92, -ry * 0.58)], (68, 92, 128), 3.0)


@HAT_REGISTRY.register("bearskin")
def _hat_bearskin(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry = sk.head, sk.head.rx, sk.head.ry
    pts = h.poly_skull([(-rx * 0.94, -ry * 0.48), (-rx * 0.96, -ry * 1.68), (-rx * 0.52, -ry * 2.02),
                        (0.0, -ry * 2.10), (rx * 0.52, -ry * 2.02), (rx * 0.96, -ry * 1.68), (rx * 0.94, -ry * 0.48)])
    p.fill_shaded_poly(pts, (28, 28, 32))
    p.draw_stroke([h.skull_pt(-rx * 0.72, -ry * 0.46), h.skull_pt(0.0, -ry * 0.16), h.skull_pt(rx * 0.72, -ry * 0.46)], (52, 205, 240), 2.4)


@HAT_REGISTRY.register("deerstalker")
def _hat_deerstalker(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry, col = sk.head, sk.head.rx, sk.head.ry, spec.costume.hat_color
    p.fill_shaded_poly(h.poly_skull([(-rx * 0.94, -ry * 0.52), (-rx * 0.65, -ry * 1.16), (0.0, -ry * 1.24), (rx * 0.65, -ry * 1.16), (rx * 0.94, -ry * 0.52)]), col)
    p.fill_shaded_poly(h.poly_skull([(-rx * 1.24, -ry * 0.48), (-rx * 0.84, -ry * 0.58), (-rx * 0.84, -ry * 0.42)]), shade_bgr(col, -0.15))
    p.fill_shaded_poly(h.poly_skull([(rx * 0.84, -ry * 0.58), (rx * 1.24, -ry * 0.48), (rx * 0.84, -ry * 0.42)]), shade_bgr(col, -0.15))
    p.fill_shaded_poly(h.poly_skull([(-rx * 0.25, -ry * 1.12), (rx * 0.25, -ry * 1.12), (rx * 0.38, -ry * 0.52), (-rx * 0.38, -ry * 0.52)]), shade_bgr(col, -0.12))


@HAT_REGISTRY.register("bobby_helmet")
def _hat_bobby(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry = sk.head, sk.head.rx, sk.head.ry
    p.fill_shaded_poly(h.poly_skull([(-rx * 0.96, -ry * 0.48), (-rx * 0.82, -ry * 1.38), (-rx * 0.38, -ry * 1.66),
                                     (0.0, -ry * 1.72), (rx * 0.38, -ry * 1.66), (rx * 0.82, -ry * 1.38), (rx * 0.96, -ry * 0.48)]), (42, 42, 54))
    p.fill_shaded_circle(h.pt_face(0.0, -ry * 0.98, 0.55), 5.5, (210, 215, 224), outline_w=1.2, paper_shadow=False)


@HAT_REGISTRY.register("victorian_crown")
def _hat_vic_crown(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry = sk.head, sk.head.rx, sk.head.ry
    p.fill_shaded_poly(h.poly_skull([(-rx * 0.46, -ry * 0.86), (-rx * 0.54, -ry * 1.38), (-rx * 0.22, -ry * 1.14),
                                     (0.0, -ry * 1.46), (rx * 0.22, -ry * 1.14), (rx * 0.54, -ry * 1.38), (rx * 0.46, -ry * 0.86)]), (52, 205, 245))
    p.fill_shaded_poly(h.poly_skull([(-rx * 0.82, -ry * 0.86), (-rx * 1.18, ry * 0.10), (-rx * 0.90, ry * 0.16), (-rx * 0.42, -ry * 0.82)]), (244, 244, 248), alpha=185)


@HAT_REGISTRY.register("ushanka")
def _hat_ushanka(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry, col = sk.head, sk.head.rx, sk.head.ry, spec.costume.hat_color
    p.fill_shaded_poly(h.poly_skull([(-rx * 0.98, -ry * 0.42), (-rx * 0.90, -ry * 1.24), (rx * 0.90, -ry * 1.24), (rx * 0.98, -ry * 0.42)]), col)
    p.fill_shaded_poly(h.poly_skull([(-rx * 0.72, -ry * 0.54), (-rx * 0.72, -ry * 1.12), (rx * 0.72, -ry * 1.12), (rx * 0.72, -ry * 0.54)]), shade_bgr(col, 0.14))
    for sgn in (-1.0, 1.0):
        p.fill_shaded_poly(h.poly_skull([(sgn * rx * 0.78, -ry * 0.52), (sgn * rx * 1.18, -ry * 0.42),
                                         (sgn * rx * 1.16, ry * 0.28), (sgn * rx * 0.82, ry * 0.24)]), col)
    EMBLEM_REGISTRY.get("star")(p, h.pt_face(0.0, -ry * 0.84, 0.55), rx * 0.15, (42, 46, 212))


@HAT_REGISTRY.register("m1_helmet")
def _hat_m1(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry, col = sk.head, sk.head.rx, sk.head.ry, spec.costume.hat_color
    p.fill_shaded_poly(h.poly_skull([(-rx * 1.04, -ry * 0.42), (-rx * 0.96, -ry * 0.98), (0.0, -ry * 1.26), (rx * 0.96, -ry * 0.98), (rx * 1.04, -ry * 0.42)]), col)
    p.draw_stroke([h.skull_pt(-rx * 0.98, -ry * 0.46), h.skull_pt(rx * 0.98, -ry * 0.46)], shade_bgr(col, -0.35), 2.5)


@HAT_REGISTRY.register("pickelhaube")
def _hat_pickel(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry, col = sk.head, sk.head.rx, sk.head.ry, spec.costume.hat_color
    p.fill_shaded_poly(h.poly_skull([(-rx * 0.98, -ry * 0.48), (-rx * 0.86, -ry * 1.12), (0.0, -ry * 1.26), (rx * 0.86, -ry * 1.12), (rx * 0.98, -ry * 0.48)]), col)
    p.fill_shaded_poly(h.poly_skull([(-rx * 0.16, -ry * 1.22), (0.0, -ry * 1.92), (rx * 0.16, -ry * 1.22)]), (52, 205, 245))
    EMBLEM_REGISTRY.get("eagle")(p, h.pt_face(0.0, -ry * 0.84, 0.55), rx * 0.18, (52, 205, 245))


@HAT_REGISTRY.register("beret")
def _hat_beret(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry, col = sk.head, sk.head.rx, sk.head.ry, spec.costume.hat_color
    p.fill_shaded_poly(h.poly_skull([(-rx * 0.98, -ry * 0.56), (-rx * 1.24, -ry * 0.98), (-rx * 0.45, -ry * 1.24),
                                     (rx * 0.72, -ry * 1.12), (rx * 0.98, -ry * 0.56)]), col)
    p.draw_stroke([h.skull_pt(-rx * 0.96, -ry * 0.56), h.skull_pt(rx * 0.96, -ry * 0.56)], (24, 24, 28), 3.0)


@HAT_REGISTRY.register("nemes")
def _hat_nemes(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry = sk.head, sk.head.rx, sk.head.ry
    gold, lapis = (52, 198, 242), (156, 78, 28)
    pts = h.poly_skull([
        (-rx * 1.38, ry * 0.92), (-rx * 1.48, -ry * 0.25), (-rx * 1.06, -ry * 1.18),
        (0.0, -ry * 1.38), (rx * 1.06, -ry * 1.18), (rx * 1.48, -ry * 0.25), (rx * 1.38, ry * 0.92),
        (rx * 0.96, ry * 0.92), (rx * 0.96, -ry * 0.45), (-rx * 0.96, -ry * 0.45), (-rx * 0.96, ry * 0.92),
    ])
    p.fill_shaded_poly(pts, gold)
    for k in range(-3, 4):
        yf = k * 0.24
        if k % 2 == 0:
            p.draw_stroke([h.skull_pt(-rx * 1.32, ry * (0.25 + yf)), h.skull_pt(-rx * 0.98, ry * (0.25 + yf))], lapis, 3.0)
            p.draw_stroke([h.skull_pt(rx * 0.98, ry * (0.25 + yf)), h.skull_pt(rx * 1.32, ry * (0.25 + yf))], lapis, 3.0)
    for sx in (-0.52, -0.18, 0.18, 0.52):
        p.draw_stroke([h.skull_pt(rx * sx, -ry * 1.24), h.skull_pt(rx * sx * 1.15, -ry * 0.48)], lapis, 3.0)
    cb = h.pt_face(0.0, -ry * 0.56, 0.55)
    p.fill_shaded_poly([(cb[0] - 4, cb[1]), (cb[0] - 6, cb[1] - 14), (cb[0], cb[1] - 20), (cb[0] + 6, cb[1] - 14), (cb[0] + 4, cb[1])],
                       (55, 220, 252), outline_w=1.4, paper_shadow=False)


@HAT_REGISTRY.register("pschent")
def _hat_pschent(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry = sk.head, sk.head.rx, sk.head.ry
    p.fill_shaded_poly(h.poly_skull([(-rx * 0.44, -ry * 0.90), (-rx * 0.34, -ry * 2.02), (0.0, -ry * 2.18),
                                     (rx * 0.34, -ry * 2.02), (rx * 0.44, -ry * 0.90)]), (246, 246, 250))
    p.fill_shaded_poly(h.poly_skull([(-rx * 0.92, -ry * 0.56), (-rx * 0.86, -ry * 1.38), (-rx * 0.62, -ry * 1.38),
                                     (-rx * 0.56, -ry * 0.95), (rx * 0.88, -ry * 0.95), (rx * 0.92, -ry * 0.56)]), (44, 46, 205))


@HAT_REGISTRY.register("egyptian_wig")
def _hat_egypt_wig(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry = sk.head, sk.head.rx, sk.head.ry
    p.fill_shaded_poly(h.poly_skull([
        (-rx * 1.24, ry * 0.98), (-rx * 1.18, -ry * 0.35), (-rx * 0.88, -ry * 1.12), (0.0, -ry * 1.24),
        (rx * 0.88, -ry * 1.12), (rx * 1.18, -ry * 0.35), (rx * 1.24, ry * 0.98), (rx * 0.92, ry * 0.98),
        (rx * 0.88, -ry * 0.48), (-rx * 0.88, -ry * 0.48), (-rx * 0.92, ry * 0.98),
    ]), (24, 24, 30))
    p.draw_stroke([h.skull_pt(-rx * 0.98, -ry * 0.54), h.skull_pt(rx * 0.98, -ry * 0.54)], (52, 205, 245), 3.6)
    p.fill_shaded_circle(h.pt_face(0.0, -ry * 0.56, 0.55), 5.0, (52, 205, 245), outline_w=1.2, paper_shadow=False)


@HAT_REGISTRY.register("anubis_mask")
def _hat_anubis(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry = sk.head, sk.head.rx, sk.head.ry
    for sgn in (-1.0, 1.0):
        p.fill_shaded_poly(h.poly_skull([(sgn * rx * 0.35, -ry * 0.85), (sgn * rx * 0.65, -ry * 2.10), (sgn * rx * 0.85, -ry * 0.65)]), (28, 28, 34))
    p.fill_shaded_poly(h.poly_skull([(-rx * 0.95, -ry * 0.45), (-rx * 0.72, -ry * 1.08), (rx * 0.72, -ry * 1.08), (rx * 0.95, -ry * 0.45)]), (28, 28, 34))
    p.draw_stroke([h.skull_pt(-rx * 0.92, -ry * 0.48), h.skull_pt(rx * 0.92, -ry * 0.48)], (52, 205, 245), 3.0)


@HAT_REGISTRY.register("crown")
def _hat_crown(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry = sk.head, sk.head.rx, sk.head.ry
    p.fill_shaded_poly(h.poly_skull([(-rx * 0.65, -ry * 0.82), (-rx * 0.75, -ry * 1.48), (-rx * 0.32, -ry * 1.12),
                                     (0.0, -ry * 1.56), (rx * 0.32, -ry * 1.12), (rx * 0.75, -ry * 1.48), (rx * 0.65, -ry * 0.82)]), (52, 208, 248))


@HAT_REGISTRY.register("laurel_wreath")
def _hat_laurel(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry = sk.head, sk.head.rx, sk.head.ry
    for sgn in (-1.0, 1.0):
        for k in range(4):
            ang = math.radians(-125 + k * 25) if sgn < 0 else math.radians(-55 - k * 25)
            p.fill_shaded_ellipse(h.skull_pt(math.cos(ang) * rx * 0.95, math.sin(ang) * ry * 0.96),
                                  (6.5, 3.2), ang * 57.3, (68, 172, 74), paper_shadow=False)


@HAT_REGISTRY.register("napoleon_bicorne")
def _hat_bicorne(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry = sk.head, sk.head.rx, sk.head.ry
    p.fill_shaded_poly(h.poly_skull([(-rx * 1.48, -ry * 0.42), (-rx * 0.78, -ry * 1.38), (0.0, -ry * 1.56),
                                     (rx * 0.78, -ry * 1.38), (rx * 1.48, -ry * 0.42), (rx * 0.92, -ry * 0.56), (-rx * 0.92, -ry * 0.56)]), (32, 34, 42))
    p.fill_shaded_circle(h.pt_face(0.0, -ry * 1.02, 0.55), 6.0, (44, 52, 212), paper_shadow=False)


@HAT_REGISTRY.register("roman_galea")
def _hat_galea(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry = sk.head, sk.head.rx, sk.head.ry
    p.fill_shaded_poly(h.poly_skull([(-rx * 0.34, -ry * 1.15), (-rx * 0.54, -ry * 1.74), (0.0, -ry * 1.84), (rx * 0.54, -ry * 1.74), (rx * 0.34, -ry * 1.15)]), (44, 48, 212))
    p.fill_shaded_poly(h.poly_skull([(-rx * 0.98, -ry * 0.46), (-rx * 0.88, -ry * 1.16), (0.0, -ry * 1.24), (rx * 0.88, -ry * 1.16), (rx * 0.98, -ry * 0.46)]), (182, 188, 196))


# --- 5D. HAIR ---

@HAIR_REGISTRY.register("none")
def _hair_none(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    pass


@HAIR_REGISTRY.register("side_part_dictator")
def _hair_dictator(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry, hc = sk.head, sk.head.rx, sk.head.ry, spec.costume.hair_color
    pts = h.poly_skull([
        (-rx * 0.96, -ry * 0.22), (-rx * 0.98, -ry * 0.68), (-rx * 0.62, -ry * 1.06),
        (0.0, -ry * 1.12), (rx * 0.72, -ry * 0.98), (rx * 0.96, -ry * 0.52),
        (rx * 0.42, -ry * 0.42), (-rx * 0.14, -ry * 0.24), (-rx * 0.68, -ry * 0.48), (-rx * 0.84, -ry * 0.05),
    ])
    p.fill_shaded_poly(pts, hc)


@HAIR_REGISTRY.register("balding_fringe")
def _hair_balding(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry, hc = sk.head, sk.head.rx, sk.head.ry, spec.costume.hair_color
    for sgn in (-1.0, 1.0):
        p.fill_shaded_ellipse(h.skull_pt(sgn * rx * 0.90, -ry * 0.28), (rx * 0.18, ry * 0.22), 0.0, hc)


@HAIR_REGISTRY.register("short_neat")
def _hair_short(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry, hc = sk.head, sk.head.rx, sk.head.ry, spec.costume.hair_color
    p.fill_shaded_poly(h.poly_skull([
        (-rx * 0.96, -ry * 0.22), (-rx * 0.94, -ry * 0.74), (-rx * 0.56, -ry * 1.08),
        (0.0, -ry * 1.14), (rx * 0.56, -ry * 1.08), (rx * 0.94, -ry * 0.74), (rx * 0.96, -ry * 0.26),
        (rx * 0.65, -ry * 0.48), (0.0, -ry * 0.54), (-rx * 0.65, -ry * 0.48),
    ]), hc)


@HAIR_REGISTRY.register("victorian_curls")
def _hair_vic_curls(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry, hc = sk.head, sk.head.rx, sk.head.ry, spec.costume.hair_color
    for x, y, r in [(-0.88, -0.35, 0.26), (-0.72, -0.78, 0.28), (-0.28, -0.98, 0.30), (0.28, -0.98, 0.30), (0.72, -0.78, 0.28), (0.88, -0.35, 0.26)]:
        p.fill_shaded_circle(h.skull_pt(rx * x, ry * y), rx * r, hc)


# --- 5E. FACIAL HAIR ---

@FACIAL_HAIR_REGISTRY.register("none")
def _fh_none(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    pass


@FACIAL_HAIR_REGISTRY.register("toothbrush")
def _fh_toothbrush(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry, col = sk.head, sk.head.rx, sk.head.ry, spec.costume.facial_hair_color
    my = ry * (spec.body.mouth_y_ratio - 0.16) + pose.face.mustache_wiggle * 1.8
    p.fill_shaded_poly(h.poly_face([(-rx * 0.11, my - 3.5), (rx * 0.11, my - 3.5), (rx * 0.12, my + 4.5), (-rx * 0.12, my + 4.5)], 0.85),
                       col, outline_w=1.0, shade=0.0, rim=0.0, paper_shadow=False)


@FACIAL_HAIR_REGISTRY.register("handlebar")
def _fh_handlebar(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry, col = sk.head, sk.head.rx, sk.head.ry, spec.costume.facial_hair_color
    my = ry * (spec.body.mouth_y_ratio - 0.14) + pose.face.mustache_wiggle * 2.0
    p.fill_shaded_poly(h.poly_face([
        (-rx * 0.56, my - 4.0), (-rx * 0.42, my + 6.0), (0.0, my + 2.5), (rx * 0.42, my + 6.0), (rx * 0.56, my - 4.0),
        (rx * 0.44, my + 0.5), (0.0, my - 4.5), (-rx * 0.44, my + 0.5),
    ], 0.88), col, paper_shadow=False)


@FACIAL_HAIR_REGISTRY.register("walrus")
def _fh_walrus(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry, col = sk.head, sk.head.rx, sk.head.ry, spec.costume.facial_hair_color
    my = ry * (spec.body.mouth_y_ratio - 0.12) + pose.face.mustache_wiggle * 2.0
    p.fill_shaded_poly(h.poly_face([
        (-rx * 0.46, my + 8.0), (-rx * 0.34, my - 5.0), (0.0, my - 7.0), (rx * 0.34, my - 5.0), (rx * 0.46, my + 8.0),
        (rx * 0.24, my + 12.0), (0.0, my + 6.0), (-rx * 0.24, my + 12.0),
    ], 0.88), col, paper_shadow=False)


@FACIAL_HAIR_REGISTRY.register("stalin")
def _fh_stalin(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry, col = sk.head, sk.head.rx, sk.head.ry, spec.costume.facial_hair_color
    my = ry * (spec.body.mouth_y_ratio - 0.14) + pose.face.mustache_wiggle * 2.0
    p.fill_shaded_poly(h.poly_face([
        (-rx * 0.58, my + 4.0), (-rx * 0.40, my - 7.0), (0.0, my - 8.5), (rx * 0.40, my - 7.0), (rx * 0.58, my + 4.0),
        (rx * 0.42, my + 9.0), (0.0, my + 3.0), (-rx * 0.42, my + 9.0),
    ], 0.88), col, paper_shadow=False)


@FACIAL_HAIR_REGISTRY.register("pharaoh_beard")
def _fh_pharaoh(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry = sk.head, sk.head.rx, sk.head.ry
    p.fill_shaded_poly(h.poly_face([
        (-rx * 0.12, ry * 0.86), (rx * 0.12, ry * 0.86), (rx * 0.15, ry * 1.44),
        (rx * 0.24, ry * 1.54), (-rx * 0.06, ry * 1.54), (-rx * 0.10, ry * 1.42),
    ], 0.82), (48, 192, 238), paper_shadow=False)
    for k in range(3):
        yy = ry * (1.02 + k * 0.15)
        p.draw_stroke([h.pt_face(-rx * 0.11, yy, 0.82), h.pt_face(rx * 0.11, yy, 0.82)], (152, 76, 28), 2.0)


@FACIAL_HAIR_REGISTRY.register("mutton_chops")
def _fh_mutton(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry, col = sk.head, sk.head.rx, sk.head.ry, spec.costume.facial_hair_color
    for sgn in (-1.0, 1.0):
        p.fill_shaded_poly(h.poly_face([(sgn * rx * 0.82, ry * 0.05), (sgn * rx * 0.94, ry * 0.58),
                                        (sgn * rx * 0.52, ry * 0.68), (sgn * rx * 0.60, ry * 0.28)], 0.65),
                           col, paper_shadow=False)


@FACIAL_HAIR_REGISTRY.register("full_beard")
def _fh_beard(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry, col = sk.head, sk.head.rx, sk.head.ry, spec.costume.facial_hair_color
    p.fill_shaded_poly(h.poly_face([
        (-rx * 0.82, ry * 0.16), (-rx * 0.36, ry * 0.22), (0.0, ry * 0.18), (rx * 0.36, ry * 0.22), (rx * 0.82, ry * 0.16),
        (rx * 0.72, ry * 0.74), (0.0, ry * 1.08), (-rx * 0.72, ry * 0.74),
    ], 0.75), col, paper_shadow=False)


# --- 5F. EYEWEAR / GLASSES ---

@GLASSES_REGISTRY.register("none")
def _gl_none(p: Painter, spec: CharacterSpec, sk: SkeletonFrame) -> None:
    pass


@GLASSES_REGISTRY.register("monocle")
def _gl_monocle(p: Painter, spec: CharacterSpec, sk: SkeletonFrame) -> None:
    h, rx, ry = sk.head, sk.head.rx, sk.head.ry
    ey, sep = ry * spec.body.eye_y_ratio, rx * spec.body.eye_sep_ratio
    side = 1.0 if h.pan >= 0 else -1.0
    mc = h.pt_face(side * sep, ey, 0.80)
    r = max(10.0, rx * 0.26)
    col = spec.costume.glasses_color
    p.fill_shaded_circle(mc, r, (242, 238, 195), outline_w=0.0, shade=0.0, rim=0.0, paper_shadow=False, alpha=68)
    p.draw_stroke([(mc[0] + math.cos(k * math.pi / 9) * r, mc[1] + math.sin(k * math.pi / 9) * r) for k in range(19)], col, 2.4)
    p.draw_stroke([(mc[0] + side * r * 0.85, mc[1] + r * 0.4), (mc[0] + side * r * 1.25, mc[1] + r * 1.8),
                   (mc[0] + side * r * 1.05, mc[1] + r * 2.9)], col, 1.5)


@GLASSES_REGISTRY.register("round_wire")
def _gl_round(p: Painter, spec: CharacterSpec, sk: SkeletonFrame) -> None:
    h, rx, ry, col = sk.head, sk.head.rx, sk.head.ry, spec.costume.glasses_color
    ey, sep = ry * spec.body.eye_y_ratio, rx * spec.body.eye_sep_ratio
    cL, cR = h.pt_face(-sep, ey, 0.80), h.pt_face(sep, ey, 0.80)
    r = max(9.0, rx * 0.23)
    for c in (cL, cR):
        p.draw_stroke([(c[0] + math.cos(k * math.pi / 9) * r, c[1] + math.sin(k * math.pi / 9) * r) for k in range(19)], col, 2.0)
    p.draw_stroke([(cL[0] + r * 0.9, cL[1]), (cR[0] - r * 0.9, cR[1])], col, 2.0)


@GLASSES_REGISTRY.register("aviators")
def _gl_aviators(p: Painter, spec: CharacterSpec, sk: SkeletonFrame) -> None:
    h, rx, ry = sk.head, sk.head.rx, sk.head.ry
    ey, sep = ry * spec.body.eye_y_ratio, rx * spec.body.eye_sep_ratio
    cL, cR = h.pt_face(-sep, ey, 0.80), h.pt_face(sep, ey, 0.80)
    w, hh = rx * 0.28, ry * 0.22
    for c in (cL, cR):
        p.fill_shaded_poly([(c[0] - w, c[1] - hh * 0.7), (c[0] + w, c[1] - hh * 0.7),
                            (c[0] + w * 0.8, c[1] + hh), (c[0] - w * 0.8, c[1] + hh)],
                           (28, 28, 34), outline_color=(180, 185, 195), outline_w=1.8, shade=0.0, rim=0.2, paper_shadow=False)
        p.draw_stroke([(c[0] - w * 0.45, c[1] - hh * 0.3), (c[0] + w * 0.1, c[1] + hh * 0.4)], (240, 244, 250), 2.0, alpha=165)
    p.draw_stroke([cL, cR], (180, 185, 195), 2.4)


# --- 5G. UNIFORMS & TORSO CONTEXT ---

@dataclass
class TorsoCtx:
    p: Painter
    spec: CharacterSpec
    sk: SkeletonFrame
    pose: RigPose

    @property
    def c(self) -> Costume:
        return self.spec.costume

    @property
    def m(self) -> float:
        return self.sk.pan

    def lr(self, u: float, pad: float = 0.0) -> Tuple[Pt, Pt]:
        if not self.sk.torso_left_edge:
            return self.sk.pelvis, self.sk.pelvis
        uu = clamp(u, 0.0, 1.0) * 2.0
        i = min(1, int(uu))
        f = uu - i
        pl = lerp_pt(self.sk.torso_left_edge[i], self.sk.torso_left_edge[i + 1], f)
        pr = lerp_pt(self.sk.torso_right_edge[i], self.sk.torso_right_edge[i + 1], f)
        dx, dy = pr[0] - pl[0], pr[1] - pl[1]
        ln = max(1.0, math.hypot(dx, dy))
        ux, uy = dx / ln, dy / ln
        return (pl[0] - ux * pad, pl[1] - uy * pad), (pr[0] + ux * pad, pr[1] + uy * pad)

    def fill_band(self, u0: float, u1: float, col: ColorBGR, pad0: float = 1.0, pad1: float = 1.0, ow: Optional[float] = None) -> None:
        l0, r0 = self.lr(u0, pad0)
        l1, r1 = self.lr(u1, pad1)
        self.p.fill_shaded_poly([l0, r0, r1, l1], col, outline_w=ow)


@UNIFORM_REGISTRY.register("none")
@UNIFORM_REGISTRY.register("stick_plain")
def _uni_stick(tc: TorsoCtx) -> None:
    if tc.c.uniform == "stick_plain":
        tc.p.draw_stroke([tc.sk.pelvis, tc.sk.neck_top], tc.p.aesthetic.ink_color, 4.2)
    else:
        tc.p.fill_shaded_poly(tc.sk.torso_poly, tc.spec.skin_color)


@UNIFORM_REGISTRY.register("german_officer")
@UNIFORM_REGISTRY.register("dictator_brown")
def _uni_ww2_ger(tc: TorsoCtx) -> None:
    tc.fill_band(0.0, 1.0, tc.c.primary_color)
    tc.fill_band(0.18, 0.30, (34, 34, 38), 1.4, 1.4, ow=1.2)
    bl, br = tc.lr(0.24)
    tc.p.fill_shaded_poly(_rect_pts(lerp(bl[0], br[0], 0.50) - 3.5, bl[1] - 3.0, lerp(bl[0], br[0], 0.50) + 3.5, bl[1] + 3.0),
                          (210, 215, 224), outline_w=1.0, shade=0.0, rim=0.0, paper_shadow=False)
    tl, tr = tc.lr(0.95)
    tc.p.draw_stroke([lerp_pt(tl, tr, 0.25), lerp_pt(bl, br, 0.78)], (34, 34, 38), 3.4)
    if tc.c.uniform == "dictator_brown":
        tc.p.draw_stroke([lerp_pt(tl, tr, 0.52), lerp_pt(bl, br, 0.52)], (38, 42, 195), 4.0)
        EMBLEM_REGISTRY.get(tc.c.emblem, "iron_cross")(tc.p, lerp_pt(tl, tr, 0.75), 5.0, (240, 240, 245))
    else:
        for ub in (0.48, 0.66, 0.84):
            l, r = tc.lr(ub)
            tc.p.fill_shaded_circle(lerp_pt(l, r, 0.52), 2.0, (220, 224, 232), outline_w=0.8, paper_shadow=False)
        EMBLEM_REGISTRY.get(tc.c.emblem, "iron_cross")(tc.p, lerp_pt(tl, tr, 0.28), 5.5, (230, 234, 240))


@UNIFORM_REGISTRY.register("british_tommy")
def _uni_brit_tommy(tc: TorsoCtx) -> None:
    tc.fill_band(0.0, 1.0, tc.c.primary_color)
    tc.fill_band(0.18, 0.28, tc.c.secondary_color, 1.3, 1.3, ow=1.1)
    tl, tr = tc.lr(0.94)
    bl, br = tc.lr(0.24)
    for u0, u1 in ((0.22, 0.28), (0.78, 0.72)):
        tc.p.draw_stroke([lerp_pt(tl, tr, u0), lerp_pt(bl, br, u1)], tc.c.secondary_color, 3.6)


@UNIFORM_REGISTRY.register("churchill_suit")
@UNIFORM_REGISTRY.register("suit")
def _uni_suit(tc: TorsoCtx) -> None:
    tc.fill_band(0.0, 1.0, tc.c.primary_color)
    tl, tr = tc.lr(0.98)
    bl, br = tc.lr(0.42)
    v_mid = lerp_pt(bl, br, 0.54)
    tc.p.fill_shaded_poly([lerp_pt(tl, tr, 0.30), lerp_pt(tl, tr, 0.74), v_mid], (246, 246, 250), outline_w=1.2)
    neck = lerp_pt(tl, tr, 0.52)
    if tc.c.uniform == "churchill_suit":
        tc.p.fill_shaded_poly([neck, (neck[0] - 8, neck[1] - 4), (neck[0] - 8, neck[1] + 5)], tc.c.accent_color, outline_w=1.0, paper_shadow=False)
        tc.p.fill_shaded_poly([neck, (neck[0] + 8, neck[1] - 4), (neck[0] + 8, neck[1] + 5)], tc.c.accent_color, outline_w=1.0, paper_shadow=False)
        tc.p.fill_shaded_circle(neck, 2.5, tc.c.accent_color, outline_w=0.8, paper_shadow=False)
    else:
        tc.p.draw_stroke([neck, (v_mid[0], v_mid[1] + 6)], tc.c.accent_color, 4.0)


@UNIFORM_REGISTRY.register("soviet_tunic")
def _uni_soviet(tc: TorsoCtx) -> None:
    tc.fill_band(0.0, 1.0, tc.c.primary_color)
    tc.fill_band(0.20, 0.30, (42, 46, 54), 1.3, 1.3, ow=1.2)
    tl, tr = tc.lr(0.95)
    tc.p.draw_stroke([lerp_pt(tl, tr, 0.20), lerp_pt(tl, tr, 0.35)], (42, 46, 212), 4.0)
    tc.p.draw_stroke([lerp_pt(tl, tr, 0.65), lerp_pt(tl, tr, 0.80)], (42, 46, 212), 4.0)


@UNIFORM_REGISTRY.register("usa_gi")
def _uni_usa(tc: TorsoCtx) -> None:
    tc.fill_band(0.0, 1.0, tc.c.primary_color)
    tc.fill_band(0.18, 0.28, (56, 72, 92), 1.2, 1.2)
    tl, tr = tc.lr(0.94)
    EMBLEM_REGISTRY.get("star")(tc.p, lerp_pt(tl, tr, 0.26), 4.5, (238, 242, 246))


@UNIFORM_REGISTRY.register("pharaoh")
@UNIFORM_REGISTRY.register("egyptian_guard")
def _uni_pharaoh(tc: TorsoCtx) -> None:
    tc.p.fill_shaded_poly(tc.sk.torso_poly, tc.spec.skin_color)
    tc.fill_band(-0.08, 0.42, (246, 244, 238), 2.5, 1.5)
    tc.fill_band(0.36, 0.46, (52, 202, 242), 1.6, 1.6)
    bl, br = tc.lr(0.0)
    tc.p.fill_shaded_poly([lerp_pt(bl, br, 0.38), lerp_pt(bl, br, 0.64),
                           (lerp(bl[0], br[0], 0.58), bl[1] + 10), (lerp(bl[0], br[0], 0.44), bl[1] + 10)],
                          (52, 202, 242), outline_w=1.2)
    tl, tr = tc.lr(0.95)
    nc = lerp_pt(tl, tr, 0.50)
    tc.p.fill_shaded_ellipse((nc[0], nc[1] + 6), (tc.spec.body.shoulder_w * 0.92, 10.0), 0.0, (52, 202, 242), outline_w=1.4)
    tc.p.fill_shaded_ellipse((nc[0], nc[1] + 5), (tc.spec.body.shoulder_w * 0.64, 6.5), 0.0, (162, 82, 32), outline_w=1.0, paper_shadow=False)


@UNIFORM_REGISTRY.register("egyptian_queen")
def _uni_egypt_queen(tc: TorsoCtx) -> None:
    tc.fill_band(-0.18, 0.94, (248, 246, 240), 4.0, 0.8)
    tc.fill_band(0.38, 0.48, tc.c.accent_color, 1.4, 1.4)
    tl, tr = tc.lr(0.94)
    nc = lerp_pt(tl, tr, 0.50)
    tc.p.fill_shaded_ellipse((nc[0], nc[1] + 6), (tc.spec.body.shoulder_w * 0.90, 9.5), 0.0, (52, 202, 242), outline_w=1.4)


@UNIFORM_REGISTRY.register("egyptian_priest")
def _uni_egypt_priest(tc: TorsoCtx) -> None:
    tc.p.fill_shaded_poly(tc.sk.torso_poly, tc.spec.skin_color)
    tc.fill_band(-0.08, 0.44, (246, 244, 238), 2.5, 1.4)
    tl, tr = tc.lr(0.96)
    bl, br = tc.lr(0.32)
    tc.p.fill_shaded_poly([lerp_pt(tl, tr, 0.12), lerp_pt(tl, tr, 0.48), lerp_pt(bl, br, 0.88), lerp_pt(bl, br, 0.48)],
                          (68, 178, 224), outline_w=1.2)


@UNIFORM_REGISTRY.register("victorian_gent")
@UNIFORM_REGISTRY.register("victorian_detective")
@UNIFORM_REGISTRY.register("victorian_bobby")
def _uni_vic_gent(tc: TorsoCtx) -> None:
    tc.fill_band(0.0, 1.0, tc.c.primary_color)
    tl, tr = tc.lr(0.98)
    bl, br = tc.lr(0.24)
    tc.p.fill_shaded_poly([lerp_pt(tl, tr, 0.30), lerp_pt(tl, tr, 0.72), lerp_pt(bl, br, 0.66), lerp_pt(bl, br, 0.36)],
                          tc.c.secondary_color, outline_w=1.2)
    neck = lerp_pt(tl, tr, 0.51)
    tc.p.fill_shaded_poly([(neck[0] - 5, neck[1]), (neck[0] + 5, neck[1]),
                           (neck[0] + 4, neck[1] + 12), (neck[0] - 4, neck[1] + 12)], (246, 246, 250), outline_w=1.0)
    if tc.c.uniform == "victorian_gent":
        tc.p.draw_stroke([lerp_pt(bl, br, 0.32), (lerp(bl[0], br[0], 0.52), bl[1] + 4), lerp_pt(bl, br, 0.72)], (52, 205, 245), 1.8)


@UNIFORM_REGISTRY.register("victorian_redcoat")
def _uni_redcoat(tc: TorsoCtx) -> None:
    tc.fill_band(0.0, 1.0, (44, 46, 198))
    tl, tr = tc.lr(0.94)
    bl, br = tc.lr(0.22)
    tc.p.draw_stroke([lerp_pt(tl, tr, 0.22), lerp_pt(bl, br, 0.78)], (248, 248, 250), 4.0)
    tc.p.draw_stroke([lerp_pt(tl, tr, 0.78), lerp_pt(bl, br, 0.22)], (248, 248, 250), 4.0)
    tc.fill_band(0.16, 0.26, (248, 248, 250), 1.4, 1.4, ow=1.1)
    bc = lerp_pt(bl, br, 0.50)
    tc.p.fill_shaded_poly(_rect_pts(bc[0] - 4, bc[1] - 3.5, bc[0] + 4, bc[1] + 3.5), (52, 205, 245), outline_w=1.0, paper_shadow=False)


@UNIFORM_REGISTRY.register("victorian_lady")
def _uni_vic_lady(tc: TorsoCtx) -> None:
    tc.fill_band(0.32, 1.0, tc.c.primary_color)
    tc.fill_band(-0.22, 0.38, shade_bgr(tc.c.primary_color, -0.06), 12.0, 1.5)
    tl, tr = tc.lr(0.96)
    tc.p.fill_shaded_circle(lerp_pt(tl, tr, 0.50), 5.0, (244, 240, 232), outline_w=1.2, paper_shadow=False)


@UNIFORM_REGISTRY.register("roman_tunic")
def _uni_roman(tc: TorsoCtx) -> None:
    tc.fill_band(0.0, 1.0, (44, 48, 196))
    tc.fill_band(0.28, 0.92, (186, 192, 202), 1.2, 1.2)


# --- 5H. PROPS ---

@dataclass
class PropCtx:
    p: Painter
    wrist: Pt
    ang: float
    pan: float
    spec: CharacterSpec

    @property
    def m(self) -> float:
        return 1.0 if self.pan >= 0 else -1.0

    def pt(self, fwd: float, up: float) -> Pt:
        return rot_pt((self.wrist[0] + fwd, self.wrist[1] - up * self.m), self.wrist, self.ang)

    def carry_pt(self, fwd: float, up: float, rest_deg: float = -34.0) -> Pt:
        """Follows arm angle when raised, or holds heroically forward-up when arm hangs at rest."""
        a = self.ang
        if 55.0 <= (a % 360.0) <= 125.0:
            a = rest_deg if self.m > 0 else (180.0 - rest_deg)
        return rot_pt((self.wrist[0] + fwd, self.wrist[1] - up * self.m), self.wrist, a)

    def upright(self, fwd: float, up: float) -> Pt:
        """Gravity-aligned prop coordinate (stays upright regardless of arm hang angle)."""
        return (self.wrist[0] + fwd * self.m, self.wrist[1] - up)


@PROP_REGISTRY.register("none")
def _prop_none(pc: PropCtx) -> None:
    pass


@PROP_REGISTRY.register("teacup")
def _prop_teacup(pc: PropCtx) -> None:
    pc.p.fill_shaded_ellipse(pc.upright(9, 1), (10.0, 2.8), 0.0, (246, 246, 250), paper_shadow=False)
    pc.p.fill_shaded_poly([pc.upright(4, 2), pc.upright(14, 2), pc.upright(16, 11), pc.upright(2, 11)],
                          (246, 246, 250), paper_shadow=False)
    pc.p.draw_stroke([pc.upright(7, 14), pc.upright(8, 21)], (215, 220, 228), 1.6, alpha=175)


@PROP_REGISTRY.register("cane")
def _prop_cane(pc: PropCtx) -> None:
    pc.p.draw_stroke([pc.upright(4, 4), pc.upright(4, -36)], (34, 30, 32), 3.4)
    pc.p.fill_shaded_circle(pc.upright(4, 6), 4.0, (52, 205, 245), paper_shadow=False)


@PROP_REGISTRY.register("cigar")
def _prop_cigar(pc: PropCtx) -> None:
    pc.p.draw_stroke([pc.upright(3, 1), pc.upright(16, 8)], (56, 78, 128), 3.6)
    pc.p.fill_shaded_circle(pc.upright(17, 9), 2.3, (52, 110, 245), outline_w=0.0, paper_shadow=False)
    pc.p.draw_stroke([pc.upright(17, 12), pc.upright(19, 19), pc.upright(16, 25)], (215, 220, 228), 1.6, alpha=150)


@PROP_REGISTRY.register("magnifying_glass")
def _prop_mag(pc: PropCtx) -> None:
    pc.p.draw_stroke([pc.carry_pt(2, 0, -45), pc.carry_pt(14, 0, -45)], (54, 74, 118), 3.2)
    c = pc.carry_pt(22, 0, -45)
    pc.p.fill_shaded_circle(c, 8.5, (244, 236, 200), outline_color=(52, 54, 62), outline_w=2.4, alpha=145, paper_shadow=False)


@PROP_REGISTRY.register("rifle")
@PROP_REGISTRY.register("bayonet_rifle")
def _prop_rifle(pc: PropCtx) -> None:
    pc.p.draw_stroke([pc.carry_pt(-10, -2, -48), pc.carry_pt(20, 4, -48)], (56, 82, 126), 4.6)
    pc.p.draw_stroke([pc.carry_pt(14, 3, -48), pc.carry_pt(34, 7, -48)], (68, 72, 80), 2.6)
    if pc.spec.costume.prop_R == "bayonet_rifle" or pc.spec.costume.prop_L == "bayonet_rifle":
        pc.p.draw_stroke([pc.carry_pt(32, 7, -48), pc.carry_pt(44, 9, -48)], (215, 220, 228), 2.0)


@PROP_REGISTRY.register("pistol")
def _prop_pistol(pc: PropCtx) -> None:
    pc.p.draw_stroke([pc.carry_pt(2, -1, -12), pc.carry_pt(4, 6, -12), pc.carry_pt(16, 6, -12)], (42, 44, 52), 3.8)


@PROP_REGISTRY.register("crook_flail")
def _prop_crook(pc: PropCtx) -> None:
    pc.p.draw_stroke([pc.upright(4, -22), pc.upright(4, 26), pc.upright(10, 32), pc.upright(14, 26), pc.upright(10, 21)], (52, 202, 242), 3.4)


@PROP_REGISTRY.register("ankh_staff")
def _prop_ankh(pc: PropCtx) -> None:
    pc.p.draw_stroke([pc.upright(4, -26), pc.upright(4, 28)], (52, 202, 242), 3.2)
    EMBLEM_REGISTRY.get("ankh")(pc.p, pc.upright(4, 33), 8.0, (52, 202, 242))


@PROP_REGISTRY.register("khopesh")
def _prop_khopesh(pc: PropCtx) -> None:
    pc.p.draw_stroke([pc.carry_pt(0, -4, -52), pc.carry_pt(10, 0, -52)], (64, 82, 124), 3.4)
    pc.p.draw_stroke([pc.carry_pt(10, 0, -52), pc.carry_pt(22, 0, -52), pc.carry_pt(30, 8, -52), pc.carry_pt(38, 4, -52)], (68, 185, 228), 4.0)


@PROP_REGISTRY.register("papyrus_scroll")
def _prop_papyrus(pc: PropCtx) -> None:
    pc.p.fill_shaded_poly([pc.upright(-2, -2), pc.upright(16, -2), pc.upright(18, 15), pc.upright(0, 15)], (188, 222, 244))
    pc.p.draw_stroke([pc.upright(3, 5), pc.upright(13, 5)], (92, 92, 98), 1.4)
    pc.p.draw_stroke([pc.upright(3, 10), pc.upright(11, 10)], (92, 92, 98), 1.4)


@PROP_REGISTRY.register("megaphone")
def _prop_mega(pc: PropCtx) -> None:
    pc.p.fill_shaded_poly([pc.carry_pt(2, 2, -10), pc.carry_pt(22, 12, -10), pc.carry_pt(22, -8, -10), pc.carry_pt(2, -2, -10)], (72, 78, 212))


@PROP_REGISTRY.register("sword")
def _prop_sword(pc: PropCtx) -> None:
    pc.p.draw_stroke([pc.carry_pt(-4, 0, -52), pc.carry_pt(8, 0, -52)], (68, 62, 58), 3.5)
    pc.p.draw_stroke([pc.carry_pt(8, -7, -52), pc.carry_pt(8, 7, -52)], (52, 202, 242), 3.5)
    pc.p.fill_shaded_poly([pc.carry_pt(9, -2, -52), pc.carry_pt(9, 2, -52), pc.carry_pt(40, 0, -52)], (220, 224, 232))


@PROP_REGISTRY.register("flag_pole")
def _prop_flagpole(pc: PropCtx) -> None:
    pc.p.draw_stroke([pc.upright(4, -22), pc.upright(4, 60)], (162, 168, 178), 3.0)
    fg = pc.spec.costume.prop_flag or pc.spec.costume.flag or pc.spec.costume.nation_flag or "uk"
    p0, p1 = pc.upright(4, 34), pc.upright(-36, 58)
    _draw_flag_box(pc.p, fg, min(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[0], p1[0]), max(p0[1], p1[1]))


@PROP_REGISTRY.register("pointer_stick")
def _prop_pointer(pc: PropCtx) -> None:
    pc.p.draw_stroke([pc.carry_pt(2, 0, -35), pc.carry_pt(38, 0, -35)], (64, 92, 144), 2.4)


@PROP_REGISTRY.register("briefcase")
def _prop_briefcase(pc: PropCtx) -> None:
    pc.p.fill_shaded_poly([pc.upright(-7, -2), pc.upright(11, -2), pc.upright(11, -16), pc.upright(-7, -16)], (52, 72, 114))


@PROP_REGISTRY.register("umbrella")
def _prop_umbrella(pc: PropCtx) -> None:
    pc.p.draw_stroke([pc.upright(4, 6), pc.upright(4, -36)], (34, 34, 38), 3.0)


# =============================================================================
# 6. UNIFIED HEAD, FACE, BODY & CHARACTER RENDERER
# =============================================================================

PHONEME_PARAMS: Dict[str, Tuple[float, float, float, bool]] = {
    "rest": (0.00, 0.95, 0.10, False),
    "neutral": (0.00, 0.95, 0.12, False),
    "smile": (0.02, 1.10, 0.65, False),
    "grin": (0.45, 1.24, 0.85, False),
    "smug": (0.00, 1.02, 0.48, False),
    "sad": (0.02, 0.90, -0.75, False),
    "cry": (0.62, 1.05, -0.85, False),
    "shock": (0.85, 0.72, -0.10, True),
    "o_pog": (0.72, 0.58, 0.00, True),
    "angry": (0.42, 1.15, -0.65, False),
    "scream": (0.98, 1.20, -0.45, False),
    "pout": (0.02, 0.65, -0.42, False),
    "A": (0.76, 1.06, 0.20, False),
    "E": (0.40, 1.22, 0.35, False),
    "I": (0.28, 1.12, 0.40, False),
    "O": (0.68, 0.55, 0.00, True),
    "U": (0.38, 0.42, 0.00, True),
    "M": (0.00, 0.90, 0.02, False),
    "F": (0.16, 1.04, 0.05, False),
    "L": (0.42, 0.94, 0.15, False),
    "S": (0.18, 1.10, 0.20, False),
}


def _draw_eye_fx(p: Painter, h: HeadSpace, dx: float, ey: float, ew: float, eh: float, fx: str) -> bool:
    pos = h.pt_face(dx, ey, 0.78)
    if fx == "happy_arc":
        p.draw_stroke([h.pt_face(dx - ew * 0.78, ey + 2.5, 0.78),
                       h.pt_face(dx, ey - eh * 0.55, 0.78),
                       h.pt_face(dx + ew * 0.78, ey + 2.5, 0.78)], p.aesthetic.ink_color, 3.0)
        return True
    if fx == "dead_x":
        d = max(4.5, ew * 0.65)
        p.draw_stroke([h.pt_face(dx - d, ey - d, 0.78), h.pt_face(dx + d, ey + d, 0.78)], p.aesthetic.ink_color, 2.8)
        p.draw_stroke([h.pt_face(dx - d, ey + d, 0.78), h.pt_face(dx + d, ey - d, 0.78)], p.aesthetic.ink_color, 2.8)
        return True
    if fx == "stars":
        p.fill_shaded_poly(_star_pts(pos[0], pos[1], max(6.0, ew * 0.9), max(2.5, ew * 0.36), 5),
                           (55, 225, 250), outline_w=1.4, shade=0.0, paper_shadow=False)
        return True
    if fx == "hearts":
        r = max(5.5, ew * 0.85)
        p.fill_shaded_poly([(pos[0], pos[1] + r * 0.72), (pos[0] - r * 0.9, pos[1] - r * 0.1),
                            (pos[0] - r * 0.45, pos[1] - r * 0.65), (pos[0], pos[1] - r * 0.22),
                            (pos[0] + r * 0.45, pos[1] - r * 0.65), (pos[0] + r * 0.9, pos[1] - r * 0.1)],
                           (82, 58, 232), outline_w=1.3, shade=0.0, paper_shadow=False)
        return True
    if fx == "dollar":
        r = max(6.0, ew * 0.82)
        p.fill_shaded_circle(pos, r, (82, 192, 92), outline_w=1.6, paper_shadow=False)
        p.draw_stroke([(pos[0], pos[1] - r * 0.6), (pos[0], pos[1] + r * 0.6)], (24, 72, 26), 2.0)
        return True
    if fx == "spiral":
        r = max(6.5, ew * 0.9)
        p.fill_shaded_circle(pos, r, (248, 248, 252), outline_w=1.6, shade=0.0, paper_shadow=False)
        p.draw_stroke([(pos[0] + math.cos(k * 0.58) * r * (k / 16.0) * 0.85,
                        pos[1] + math.sin(k * 0.58) * r * (k / 16.0) * 0.85) for k in range(16)],
                      p.aesthetic.ink_color, 1.7)
        return True
    if fx == "fire":
        r = max(6.0, ew * 0.88)
        p.fill_shaded_poly([(pos[0], pos[1] - r * 1.1), (pos[0] + r * 0.65, pos[1] + r * 0.25),
                            (pos[0], pos[1] + r * 0.65), (pos[0] - r * 0.65, pos[1] + r * 0.25)],
                           (42, 95, 245), outline_w=1.4, shade=0.0, paper_shadow=False)
        return True
    return False


def _draw_countryball_eye(p: Painter, h: HeadSpace, dx: float, ey: float, erx: float, ery: float,
                          eo: float, sq: float, tilt: float) -> None:
    if eo <= 0.15:
        p.draw_stroke([h.pt_face(dx - erx * 0.8, ey, 0.78), h.pt_face(dx + erx * 0.8, ey, 0.78)], p.aesthetic.ink_color, 2.8)
        return
    is_left = (dx < 0.0)
    eh = ery * clamp(eo, 0.35, 1.32)
    pts: List[Pt] = []
    top_inner = clamp(tilt * 0.55 + sq * 0.50, -0.45, 0.82)
    top_outer = clamp(-tilt * 0.35 + sq * 0.50, -0.45, 0.82)
    bot_clip = clamp(sq * 0.45, 0.0, 0.55)
    for k in range(18):
        ang = k * 2.0 * math.pi / 18.0
        ux, uy = math.cos(ang), math.sin(ang)
        if uy < 0.0:
            t_side = (ux * (1.0 if is_left else -1.0) + 1.0) * 0.5
            cut_y = -1.0 + lerp(top_outer, top_inner, t_side) * 1.35
            uy = max(uy, cut_y)
        else:
            uy = min(uy, 1.0 - bot_clip * 0.8)
        pts.append(h.pt_face(dx + ux * erx, ey + uy * eh, 0.78))
    p.fill_shaded_poly(pts, (248, 248, 252), outline_w=2.4, shade=0.06, rim=0.0, paper_shadow=False)


def draw_eyes(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry = sk.head, sk.head.rx, sk.head.ry
    face = pose.face
    ey = ry * spec.body.eye_y_ratio
    sep = rx * spec.body.eye_sep_ratio
    pan = h.pan
    sep_sc = 1.0 - 0.08 * h.abs_pan
    dx_L = -sep * (0.96 + 0.04 * pan) * sep_sc
    dx_R = sep * (0.96 - 0.04 * pan) * sep_sc
    eye_mode = p.aesthetic.eye_mode
    has_kohl = (spec.costume.face_detail == "kohl" or eye_mode == "kohl")

    specs = [
        ("L", dx_L, face.eye_open_L, face.squint_L, face.brow_L, face.brow_tilt_L),
        ("R", dx_R, face.eye_open_R, face.squint_R, face.brow_R, face.brow_tilt_R),
    ]

    for side, dx, eo, sq, br_lift, br_tilt in specs:
        ew_fx = 9.5 if eye_mode == "countryball" else 6.5
        if _draw_eye_fx(p, h, dx, ey, ew_fx, ew_fx, face.eye_fx):
            pass
        elif eye_mode == "countryball":
            _draw_countryball_eye(p, h, dx, ey, rx * 0.21, ry * 0.23, eo, sq, br_tilt)
        elif eye_mode == "expressive" or (eye_mode == "dot" and eo > 1.15):
            ew = rx * 0.15
            eh = ry * 0.17 * clamp(eo, 0.25, 1.32)
            ep = h.pt_face(dx, ey, 0.78)
            if eo <= 0.15:
                p.draw_stroke([h.pt_face(dx - ew, ey, 0.78), h.pt_face(dx + ew, ey, 0.78)], p.aesthetic.ink_color, 2.6)
            else:
                if has_kohl:
                    sgn = -1.0 if dx < 0 else 1.0
                    p.draw_stroke([h.pt_face(dx - ew * sgn, ey - 2, 0.78), h.pt_face(dx + ew * sgn * 1.65, ey - 3, 0.78)], p.aesthetic.ink_color, 2.8)
                p.fill_shaded_ellipse(ep, (ew, eh), 0.0, (248, 249, 252), outline_w=1.8, shade=0.06, rim=0.0, paper_shadow=False)
                pup = h.pt_face(dx + clamp(face.look_x * pan, -1, 1) * ew * 0.34,
                                ey + clamp(face.look_y, -1, 1) * eh * 0.28, 0.80)
                pr = min(ew, eh) * (0.34 if eye_mode == "dot" else 0.50) * clamp(face.pupil_scale, 0.45, 1.3)
                p.fill_shaded_circle(pup, pr, p.aesthetic.ink_color, outline_w=0.0, shade=0.0, rim=0.0, paper_shadow=False)
                if eye_mode == "expressive":
                    p.fill_shaded_circle((pup[0] - pr * 0.3, pup[1] - pr * 0.3), max(1.2, pr * 0.28), (255, 255, 255), outline_w=0.0, shade=0.0, rim=0.0, paper_shadow=False)
        else:
            ep = h.pt_face(dx + face.look_x * 3.8 * pan, ey + face.look_y * 2.8, 0.78)
            if eo <= 0.16:
                p.draw_stroke([h.pt_face(dx - 4.5, ey, 0.78), h.pt_face(dx + 4.5, ey, 0.78)], p.aesthetic.ink_color, 2.4)
            else:
                if has_kohl:
                    sgn = -1.0 if dx < 0 else 1.0
                    p.draw_stroke([h.pt_face(dx - 4.0 * sgn, ey - 3.0, 0.78), h.pt_face(dx + 11.5 * sgn, ey - 3.5, 0.78)], p.aesthetic.ink_color, 2.4)
                r_dot = 3.7 * clamp(eo, 0.55, 1.15) * clamp(face.pupil_scale, 0.75, 1.25)
                p.fill_shaded_ellipse(ep, (r_dot * 0.92, r_dot * 1.12), 0.0, p.aesthetic.ink_color, outline_w=0.0, shade=0.0, rim=0.0, paper_shadow=False)
                if sq > 0.25:
                    p.draw_stroke([h.pt_face(dx - 5.5, ey - 2.0, 0.78), h.pt_face(dx + 5.5, ey - 2.0, 0.78)], p.aesthetic.ink_color, 2.2)

        if eye_mode != "countryball" and face.eye_fx == "normal":
            by = ey - 10.5 - br_lift * 6.0
            hw = 7.5
            is_left = (dx < 0.0)
            dy_in, dy_out = br_tilt * 4.5, -br_tilt * 3.5
            dy_l = dy_out if is_left else dy_in
            dy_r = dy_in if is_left else dy_out
            p.draw_stroke([h.pt_face(dx - hw, by + dy_l, 0.78), h.pt_face(dx + hw, by + dy_r, 0.78)],
                          p.aesthetic.ink_color, 2.4)


def draw_mouth(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    if not p.aesthetic.allow_mouth:
        return
    h, rx, ry = sk.head, sk.head.rx, sk.head.ry
    face = pose.face
    my = ry * spec.body.mouth_y_ratio
    po, pw, ps, ro = PHONEME_PARAMS.get(face.mouth_preset, PHONEME_PARAMS["neutral"])
    open_amt = clamp(max(po, face.mouth_open) if face.mouth_preset in ("neutral", "rest") else lerp(po, face.mouth_open, 0.4 if face.mouth_open > 0 else 0.0), 0.0, 1.0)
    smile_amt = clamp(face.mouth_smile if face.mouth_preset in ("neutral", "rest") else lerp(ps, face.mouth_smile, 0.25), -1.0, 1.0)
    mw = rx * 0.26 * clamp(pw * face.mouth_width, 0.35, 1.45)
    skw = face.mouth_skew * 3.5

    if ro and open_amt > 0.16:
        p.fill_shaded_ellipse(h.pt_face(0.0, my + 1.0, 0.82), (max(4.0, mw * 0.55), max(4.5, open_amt * ry * 0.22)),
                              0.0, (44, 28, 86), outline_w=2.2, shade=0.0, rim=0.0, paper_shadow=False)
        return
    if open_amt <= 0.08:
        cdy = -smile_amt * 5.8
        p.draw_stroke([h.pt_face(-mw, my + cdy - skw * 0.4, 0.82),
                       h.pt_face(0.0, my + smile_amt * 2.5, 0.82),
                       h.pt_face(mw, my + cdy + skw * 0.4, 0.82)], p.aesthetic.ink_color, 2.4)
    else:
        mh = max(4.5, open_amt * ry * 0.28)
        tdy = -smile_amt * 4.0
        cav = h.poly_face([
            (-mw, my + tdy - skw * 0.3), (0.0, my + smile_amt * 1.5), (mw, my + tdy + skw * 0.3),
            (mw * 0.72, my + mh + smile_amt * 2.0), (0.0, my + mh * 1.1 + smile_amt * 2.0), (-mw * 0.72, my + mh + smile_amt * 2.0),
        ], 0.82)
        p.fill_shaded_poly(cav, (44, 26, 84), outline_w=2.2, shade=0.0, rim=0.0, paper_shadow=False)
        if mh > 7.5:
            p.fill_shaded_ellipse(h.pt_face(0.0, my + mh * 0.70, 0.82), (mw * 0.44, mh * 0.25), 0.0,
                                  (132, 118, 224), outline_w=0.0, shade=0.0, rim=0.0, paper_shadow=False)


def draw_face_details(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose) -> None:
    h, rx, ry = sk.head, sk.head.rx, sk.head.ry
    face = pose.face
    ey = ry * spec.body.eye_y_ratio
    sep = rx * spec.body.eye_sep_ratio
    if face.red_face > 0.05:
        p.fill_shaded_ellipse(h.pt_face(0.0, -ry * 0.15, 0.6), (rx * 0.72, ry * 0.58), 0.0,
                              (75, 75, 235), outline_w=0.0, shade=0.0, rim=0.0, paper_shadow=False,
                              alpha=int(clamp(face.red_face, 0, 1) * 110))
    if face.blush > 0.05:
        a = int(clamp(face.blush, 0.0, 1.0) * 145)
        for sgn in (-1.0, 1.0):
            p.fill_shaded_ellipse(h.pt_face(sgn * sep * 1.1, ey + 9.0, 0.7), (rx * 0.14, ry * 0.07), 0.0,
                                  (135, 115, 240), outline_w=0.0, shade=0.0, rim=0.0, paper_shadow=False, alpha=a)
    if spec.costume.face_detail == "wrinkles":
        for dy in (-0.54, -0.44):
            p.draw_stroke([h.pt_face(-rx * 0.22, ry * dy, 0.72), h.pt_face(rx * 0.22, ry * dy, 0.72)],
                          shade_bgr(spec.skin_color, -0.45), 1.4)
    elif spec.costume.face_detail == "scar":
        p.draw_stroke([h.pt_face(-sep * 1.15, ey - 6, 0.76), h.pt_face(-sep * 0.85, ey + 14, 0.76)], (75, 65, 175), 2.0)
    elif spec.costume.face_detail == "freckles":
        for sgn in (-1.0, 1.0):
            for ox, oy in ((-3, 0), (1, 2), (4, -1)):
                p.fill_shaded_circle(h.pt_face(sgn * sep * 1.08 + ox, ey + 9.0 + oy, 0.72), 1.2,
                                     shade_bgr(spec.skin_color, -0.45), outline_w=0.0, shade=0.0, rim=0.0, paper_shadow=False)
    if face.tears > 0.05:
        for sgn in (-1.0, 1.0):
            t1, t2 = h.pt_face(sgn * sep * 0.92, ey + 6.0, 0.78), h.pt_face(sgn * sep * 0.92, ey + 26.0 * face.tears, 0.78)
            p.draw_stroke([t1, t2], (245, 200, 95), 4.2)
    if face.sweat_drop > 0.05:
        sp, sz = h.pt_dir(-rx * 0.72, -ry * 0.35, 0.45), 5.0 + face.sweat_drop * 3.5
        p.fill_shaded_poly([(sp[0], sp[1] - sz), (sp[0] + sz * 0.55, sp[1] + sz * 0.35),
                            (sp[0], sp[1] + sz * 0.85), (sp[0] - sz * 0.55, sp[1] + sz * 0.35)],
                           (252, 224, 125), outline_color=(165, 115, 45), outline_w=1.2, shade=0.0, paper_shadow=False)
    if face.anger_vein > 0.05:
        vp, d = h.pt_dir(-rx * 0.42, -ry * 0.54, 0.5), 5.0
        for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            p.draw_stroke([(vp[0] + sx * d, vp[1] + sy * 2), (vp[0] + sx * 2, vp[1] + sy * 2), (vp[0] + sx * 2, vp[1] + sy * d)],
                          (45, 45, 215), 2.0)


def draw_head_base(p: Painter, spec: CharacterSpec, sk: SkeletonFrame) -> None:
    h = sk.head
    axes = (h.eff_rx, h.eff_ry)
    ang = h.vec_angle(0.0)
    fg = spec.costume.flag or (spec.costume.nation_flag if (p.aesthetic.eye_mode == "countryball" or spec.body.body_mode in ("countryball", "countryball_limbs")) else None)

    if fg and FLAG_REGISTRY.has(fg):
        p.fill_clipped_ellipse(h.center, axes, ang, (240, 240, 244), lambda sub: FLAG_REGISTRY.get(fg)(sub, h))
        return

    if not spec.body.has_torso and spec.body.draw_head_collar and spec.costume.uniform not in ("none", "stick_plain"):
        def _collar(sub: Painter) -> None:
            uni = spec.costume.uniform
            col = spec.costume.primary_color
            rx, ry = h.eff_rx * 1.05, h.eff_ry * 1.05
            if uni in ("pharaoh", "egyptian_queen", "egyptian_priest"):
                sub.fill_shaded_poly(h.poly_skull(_rect_pts(-rx, ry * 0.62, rx, ry)), (52, 202, 242), outline_w=1.2)
            else:
                sub.fill_shaded_poly(h.poly_skull(_rect_pts(-rx, ry * 0.60, rx, ry)), col, outline_w=1.4)
                if spec.costume.emblem != "none":
                    EMBLEM_REGISTRY.get(spec.costume.emblem, "none")(sub, h.pt_face(rx * 0.42, ry * 0.78, 0.5), 5.0, spec.costume.accent_color)
        p.fill_clipped_ellipse(h.center, axes, ang, spec.skin_color, _collar)
    else:
        p.fill_shaded_ellipse(h.center, axes, ang, spec.skin_color)


def draw_limb_and_shoe(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, is_near: bool) -> None:
    b, ae, c = spec.body, p.aesthetic, spec.costume
    hip, knee, ankle, fang = (sk.hip_R, sk.knee_R, sk.ankle_R, sk.foot_ang_R) if is_near else (sk.hip_L, sk.knee_L, sk.ankle_L, sk.foot_ang_L)
    pure = (ae.limb_style == "pure_stick")
    pcol = c.pants_color if c.uniform not in ("pharaoh", "egyptian_priest") else spec.skin_color
    if not is_near:
        pcol = shade_bgr(pcol, -0.08)
    r_leg = b.leg_r * (1.15 if ae.limb_style == "capsule" else 1.0)
    p.draw_limb_chain(hip, knee, ankle, r_leg, r_leg * 0.92, r_leg * 0.85, pcol, pure_stick=pure)
    m = 1.0 if sk.pan >= 0 else -1.0
    scol = spec.skin_color if c.uniform in ("pharaoh", "egyptian_queen", "egyptian_priest") else (c.shoe_color if is_near else shade_bgr(c.shoe_color, -0.08))
    fpt = lambda fwd, dy: rot_pt((ankle[0] + fwd * m, ankle[1] + dy), ankle, fang * m)
    p.fill_shaded_ellipse(fpt(b.foot_len * 0.26, b.foot_h * 0.36), (b.foot_len * 0.52, b.foot_h * 0.48), fang * m, scol)


def draw_arm_and_prop(p: Painter, spec: CharacterSpec, sk: SkeletonFrame, pose: RigPose, is_near: bool) -> None:
    b, ae, c = spec.body, p.aesthetic, spec.costume
    sh, el, wr, ang = (sk.shoulder_R, sk.elbow_R, sk.wrist_R, sk.arm_ang_R) if is_near else (sk.shoulder_L, sk.elbow_L, sk.wrist_L, sk.arm_ang_L)
    lp = pose.arm_R if is_near else pose.arm_L
    prop = c.prop_R if is_near else c.prop_L
    pure = (ae.limb_style == "pure_stick")
    scol = spec.skin_color if c.uniform in ("pharaoh", "egyptian_priest", "stick_plain") or not b.has_torso else c.primary_color
    if not is_near:
        scol = shade_bgr(scol, -0.08)
    r_arm = b.arm_r * (1.15 if ae.limb_style == "capsule" else 1.0)
    if b.has_arms:
        p.draw_limb_chain(sh, el, wr, r_arm, r_arm * 0.92, r_arm * 0.85, scol, pure_stick=pure)
    if prop and PROP_REGISTRY.has(prop):
        PROP_REGISTRY.get(prop)(PropCtx(p, wr, ang, sk.pan, spec))
    if b.has_arms or prop:
        hcol = spec.glove_color if spec.glove_color else (spec.skin_color if not c.flag else (246, 246, 250))
        if lp.hand_pose == "point":
            p.fill_shaded_circle(wr, b.hand_radius * 0.9, hcol, paper_shadow=False)
            tip = rot_pt((wr[0] + 10.0, wr[1]), wr, ang)
            p.draw_stroke([wr, tip], p.aesthetic.ink_color, 2.4)
        elif lp.hand_pose == "salute":
            p.fill_shaded_ellipse(wr, (b.hand_radius * 1.25, b.hand_radius * 0.72), ang, hcol, paper_shadow=False)
        else:
            p.fill_shaded_circle(wr, b.hand_radius, hcol, paper_shadow=False)


def draw_character_sprite(
    spec: CharacterSpec, pose: RigPose, ssaa: int = 2, sprite_w: int = 300,
    sprite_h: Optional[int] = None, world_light_dir: Optional[Pt] = None,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    ae = copy.copy(AESTHETIC_REGISTRY.get(spec.aesthetic, "oversimplified"))
    eff_spec = copy.copy(spec)
    if ae.body_mode_override == "countryball" and spec.body.body_mode != "countryball":
        eff_spec.body = copy.copy(BODY_PRESETS["countryball"])
    anchor_bot = 50.0 * pose.scale
    if sprite_h is None:
        sprite_h = max(310, int(round((340.0 + max(0.0, pose.elevation) * 1.15) * pose.scale)))
    p = Painter(sprite_w, sprite_h, 0.0, 0.0, scale=pose.scale, ssaa=ssaa, aesthetic=ae,
                anchor_bottom_px=anchor_bot, light_dir=world_light_dir)
    sk = solve_skeleton(eff_spec, pose, ae)
    b, c = eff_spec.body, eff_spec.costume

    elev = max(0.0, pose.elevation)
    sh_sc = clamp(1.0 - elev / 200.0, 0.28, 1.0)
    p.draw_ground_shadow(0.0, 3.0, 34.0 * sh_sc, 8.5 * sh_sc, alpha=int(clamp(78 * sh_sc, 16, 82)))

    if c.cape_color and b.has_torso:
        flow = pose.cape_flow * 15.0
        sb, pl = sk.neck_top, sk.pelvis
        p.fill_shaded_poly([
            (sb[0] - 6 * sk.pan, sb[1] + 4), (sb[0] + 6 * sk.pan, sb[1] + 4),
            (pl[0] - 14 * sk.pan - flow * sk.pan, pl[1] + 24),
            (pl[0] - 32 * sk.pan - flow * 1.3 * sk.pan, pl[1] + 18),
        ], c.cape_color)

    if b.has_legs:
        draw_limb_and_shoe(p, eff_spec, sk, False)
    if b.has_arms or c.prop_L:
        draw_arm_and_prop(p, eff_spec, sk, pose, False)
    if b.has_torso:
        UNIFORM_REGISTRY.get(c.uniform, "stick_plain")(TorsoCtx(p, eff_spec, sk, pose))
    if b.has_legs:
        draw_limb_and_shoe(p, eff_spec, sk, True)

    if c.ears == "human":
        p.fill_shaded_circle(sk.head.skull_pt(-sk.head.rx * 0.94, 4.0), 6.5, shade_bgr(eff_spec.skin_color, -0.06), paper_shadow=False)
    draw_head_base(p, eff_spec, sk)
    draw_face_details(p, eff_spec, sk, pose)
    draw_eyes(p, eff_spec, sk, pose)
    if p.aesthetic.allow_nose and not c.flag:
        p.draw_stroke([sk.head.pt_dir(sk.head.rx * 0.04, 2.0, 0.85), sk.head.pt_dir(sk.head.rx * 0.14, 7.0, 0.85)],
                      shade_bgr(eff_spec.skin_color, -0.45), 1.8)
    draw_mouth(p, eff_spec, sk, pose)
    FACIAL_HAIR_REGISTRY.get(c.facial_hair, "none")(p, eff_spec, sk, pose)
    if c.ears == "human":
        p.fill_shaded_circle(sk.head.skull_pt(sk.head.rx * 0.94, 4.0), 6.5, eff_spec.skin_color, paper_shadow=False)
    HAIR_REGISTRY.get(c.hair, "none")(p, eff_spec, sk, pose)
    GLASSES_REGISTRY.get(c.glasses or "none", "none")(p, eff_spec, sk)
    HAT_REGISTRY.get(c.hat or "none", "none")(p, eff_spec, sk, pose)

    if b.has_arms or c.prop_R:
        draw_arm_and_prop(p, eff_spec, sk, pose, True)
    return p.downsample(), (int(round(sprite_w * 0.5)), int(round(sprite_h - anchor_bot)))


# =============================================================================
# 7. CHARACTER CLASS, FLUENT BUILDER & HISTORICAL PRESET REGISTRY
# =============================================================================

class Character:
    """Unified character instance supporting dynamic outfit/aesthetic/body-mode control."""

    def __init__(self, spec: CharacterSpec):
        self.spec = spec

    def copy(self) -> "Character":
        return Character(copy.deepcopy(self.spec))

    def set_aesthetic(self, aesthetic: str) -> "Character":
        AESTHETIC_REGISTRY.get(aesthetic)
        self.spec.aesthetic = aesthetic
        return self

    def set_body_mode(self, body_mode: str) -> "Character":
        self.spec.body = copy.copy(BODY_PRESETS[body_mode])
        return self

    def equip(self, **kwargs) -> "Character":
        for k, v in kwargs.items():
            if k.endswith("_color") and isinstance(v, str) and v.startswith("#"):
                v = hex_bgr(v)
            if hasattr(self.spec.costume, k):
                setattr(self.spec.costume, k, v)
            elif hasattr(self.spec, k):
                setattr(self.spec, k, v)
            else:
                raise ValueError(f"Unknown Costume/CharacterSpec field: '{k}'")
        return self

    def render_sprite(self, pose: RigPose, ssaa: int = 2, sprite_w: int = 300,
                      sprite_h: Optional[int] = None, world_light_dir: Optional[Pt] = None) -> Tuple[np.ndarray, Tuple[int, int]]:
        return draw_character_sprite(self.spec, pose, ssaa=ssaa, sprite_w=sprite_w, sprite_h=sprite_h, world_light_dir=world_light_dir)

    def draw_onto(self, frame_bgr: np.ndarray, pose: RigPose, ssaa: int = 2, world_light_dir: Optional[Pt] = None) -> None:
        sw = max(240, int(round(280 * pose.scale)))
        sprite, (ax, ay) = self.render_sprite(pose, ssaa=ssaa, sprite_w=sw, world_light_dir=world_light_dir)
        composite_rgba_onto_bgr(frame_bgr, sprite, int(round(pose.x)) - ax, int(round(pose.y)) - ay)


PresetFn = Callable[[str], CharacterSpec]
PRESET_REGISTRY: Registry[PresetFn] = Registry("character_preset")


def _make_preset_fn(
    default_name: str, skin: str = "#F5D4B6", body: str = "stick_doodle", aesthetic: str = "oversimplified",
    glove: Optional[str] = None, **costume_kw,
) -> PresetFn:
    def _fn(name: str = default_name) -> CharacterSpec:
        ck = {}
        for k, v in costume_kw.items():
            ck[k] = hex_bgr(v) if (k.endswith("_color") and isinstance(v, str) and v.startswith("#")) else v
        return CharacterSpec(
            name=name or default_name,
            skin_color=hex_bgr(skin),
            aesthetic=aesthetic,
            body=copy.copy(BODY_PRESETS[body]),
            costume=Costume(**ck),
            glove_color=hex_bgr(glove) if glove else None,
        )
    return _fn


# --- WW2 ERA PRESETS ---
PRESET_REGISTRY.add("ww2_german_officer", _make_preset_fn(
    "WW2 German Officer", body="stick_doodle", uniform="german_officer",
    primary_color="#5B665D", hat="german_officer_cap", hat_color="#535D55",
    emblem="iron_cross", hair="short_neat", hair_color="#3B2B22", pants_color="#3D4440",
    shoe_color="#1D1D22", nation_flag="germany_ww2",
))
PRESET_REGISTRY.add("ww2_german_soldier", _make_preset_fn(
    "WW2 German Soldier", body="stick_doodle", uniform="german_officer",
    primary_color="#5E6A61", hat="stahlhelm", hat_color="#48524A",
    emblem="iron_cross", pants_color="#4E5850", shoe_color="#202024", prop_R="rifle", nation_flag="germany_ww2",
))
PRESET_REGISTRY.add("ww2_dictator_ball", _make_preset_fn(
    "WW2 Dictator (Waddling Head)", body="waddling_head", uniform="dictator_brown",
    primary_color="#8C6E4B", hair="side_part_dictator", hair_color="#281E1A",
    facial_hair="toothbrush", facial_hair_color="#241C18", emblem="iron_cross", nation_flag="germany_ww2",
))
PRESET_REGISTRY.add("ww2_germany_countryball", _make_preset_fn(
    "Germany WW2 Ball", body="countryball", aesthetic="countryball",
    flag="germany_ww2", hat="stahlhelm", hat_color="#464E48",
))
PRESET_REGISTRY.add("ww2_british_tommy", _make_preset_fn(
    "WW2 British Tommy", body="stick_doodle", uniform="british_tommy",
    primary_color="#8A7D56", secondary_color="#C2B58A", hat="brodie_helmet", hat_color="#6E6648",
    pants_color="#7B6F4C", shoe_color="#2D231B", prop_R="rifle", nation_flag="uk",
))
PRESET_REGISTRY.add("ww2_churchill", _make_preset_fn(
    "Winston Churchill", body="chubby_doodle", uniform="churchill_suit",
    primary_color="#2D323E", accent_color="#C23A3A", hat="bowler", hat_color="#222228",
    hair="balding_fringe", hair_color="#C8C4BE", face_detail="wrinkles", prop_R="cigar", nation_flag="uk",
))
PRESET_REGISTRY.add("ww2_uk_countryball", _make_preset_fn(
    "UK Countryball", body="countryball", aesthetic="countryball",
    flag="uk", hat="top_hat", hat_color="#1E1E24", glasses="monocle", prop_R="teacup",
))
PRESET_REGISTRY.add("ww2_soviet_stalin", _make_preset_fn(
    "Soviet Leader / Soldier", body="stick_doodle", uniform="soviet_tunic",
    primary_color="#78724B", hat="ushanka", hat_color="#5A4A3E",
    facial_hair="stalin", facial_hair_color="#2E241E", emblem="star", prop_L="flag_pole", prop_flag="ussr", nation_flag="ussr",
))
PRESET_REGISTRY.add("ww2_ussr_countryball", _make_preset_fn(
    "USSR Countryball", body="countryball", aesthetic="countryball",
    flag="ussr", hat="ushanka", hat_color="#5C4C40",
))
PRESET_REGISTRY.add("ww2_usa_gi", _make_preset_fn(
    "WW2 US Soldier / General", body="stick_doodle", uniform="usa_gi",
    primary_color="#5E6846", hat="m1_helmet", hat_color="#535D3E",
    glasses="aviators", emblem="star", prop_R="pistol", nation_flag="usa",
))
PRESET_REGISTRY.add("ww2_usa_countryball", _make_preset_fn(
    "USA Countryball", body="countryball", aesthetic="countryball",
    flag="usa", glasses="aviators",
))

# --- ANCIENT EGYPT ERA PRESETS ---
PRESET_REGISTRY.add("egypt_pharaoh", _make_preset_fn(
    "Ancient Pharaoh", skin="#D49B6A", body="stick_doodle", uniform="pharaoh",
    hat="nemes", facial_hair="pharaoh_beard", face_detail="kohl", prop_R="crook_flail", prop_L="ankh_staff", nation_flag="egypt_ancient",
))
PRESET_REGISTRY.add("egypt_cleopatra", _make_preset_fn(
    "Cleopatra", skin="#DDA87A", body="stick_doodle", uniform="egyptian_queen",
    accent_color="#2C9AB8", hat="egyptian_wig", face_detail="kohl", prop_R="ankh_staff", nation_flag="egypt_ancient",
))
PRESET_REGISTRY.add("egypt_anubis_priest", _make_preset_fn(
    "Egyptian Anubis Priest", skin="#C98F5F", body="stick_doodle", uniform="egyptian_priest",
    hat="anubis_mask", face_detail="kohl", prop_R="ankh_staff", nation_flag="egypt_ancient",
))
PRESET_REGISTRY.add("egypt_warrior", _make_preset_fn(
    "Egyptian Chariot Warrior", skin="#CF9564", body="stick_doodle", uniform="egyptian_guard",
    hat="pschent", face_detail="kohl", prop_R="khopesh", nation_flag="egypt_ancient",
))
PRESET_REGISTRY.add("egypt_countryball", _make_preset_fn(
    "Ancient Egypt Ball", body="countryball", aesthetic="countryball",
    flag="egypt_ancient", hat="nemes",
))

# --- VICTORIAN BRITISH ERA PRESETS ---
PRESET_REGISTRY.add("victorian_gentleman", _make_preset_fn(
    "Victorian Gentleman", skin="#F6D5BE", body="tall_doodle", uniform="victorian_gent",
    primary_color="#262830", secondary_color="#8C2832", hat="top_hat", hat_color="#1D1E24",
    glasses="monocle", facial_hair="handlebar", facial_hair_color="#4E3524", prop_R="cane", prop_L="teacup", nation_flag="victorian_uk",
))
PRESET_REGISTRY.add("victorian_redcoat", _make_preset_fn(
    "Victorian British Redcoat", skin="#F4CFB4", body="stick_doodle", uniform="victorian_redcoat",
    primary_color="#C62C2E", hat="pith_helmet", hat_color="#EFEAE0",
    facial_hair="walrus", facial_hair_color="#523624", pants_color="#232B42", prop_R="bayonet_rifle", nation_flag="victorian_uk",
))
PRESET_REGISTRY.add("victorian_queen", _make_preset_fn(
    "Victorian Queen", skin="#F7D9C6", body="chubby_doodle", uniform="victorian_lady",
    primary_color="#2B2732", hat="victorian_crown", hair="victorian_curls", hair_color="#787274",
    face_detail="wrinkles", prop_R="teacup", nation_flag="victorian_uk",
))
PRESET_REGISTRY.add("victorian_detective", _make_preset_fn(
    "Victorian Detective", skin="#F5D2BA", body="tall_doodle", uniform="victorian_detective",
    primary_color="#6E5A46", secondary_color="#4E3F30", hat="deerstalker", hat_color="#7D6852",
    prop_R="magnifying_glass", nation_flag="victorian_uk",
))
PRESET_REGISTRY.add("victorian_bobby", _make_preset_fn(
    "Victorian London Bobby", skin="#F4CEB2", body="stick_doodle", uniform="victorian_bobby",
    primary_color="#242C44", secondary_color="#1D2234", hat="bobby_helmet",
    facial_hair="mutton_chops", facial_hair_color="#4A3222", nation_flag="victorian_uk",
))
PRESET_REGISTRY.add("victorian_uk_ball", _make_preset_fn(
    "Victorian Britain Ball", body="countryball", aesthetic="countryball",
    flag="victorian_uk", hat="top_hat", hat_color="#1A1A20", glasses="monocle",
    facial_hair="handlebar", facial_hair_color="#5C3B24", prop_R="teacup",
))

# --- GENERAL / BONUS HISTORY PRESETS ---
PRESET_REGISTRY.add("stick_narrator", _make_preset_fn(
    "Narrator Stickman", skin="#FAF8F4", body="stick_doodle", uniform="stick_plain", prop_R="pointer_stick",
))
PRESET_REGISTRY.add("napoleon", _make_preset_fn(
    "Napoleon Bonaparte", body="waddling_head", uniform="german_officer",
    primary_color="#2B3D74", hat="napoleon_bicorne", emblem="star", nation_flag="france",
))
PRESET_REGISTRY.add("roman_centurion", _make_preset_fn(
    "Roman Centurion", skin="#EAC09E", body="stick_doodle", uniform="roman_tunic",
    hat="roman_galea", cape_color="#B82C2E", prop_R="sword", nation_flag="rome",
))


class CharacterBuilder:
    """Fluent 1-to-3 line builder for custom big-head stick figures, waddling heads, or countryballs."""

    def __init__(self, name: str = "HistoryCharacter", preset: Optional[str] = None):
        if preset:
            self._spec = copy.deepcopy(PRESET_REGISTRY.get(preset)(name))
        else:
            self._spec = CharacterSpec(name=name)

    def body(self, mode: str = "stick_doodle") -> "CharacterBuilder":
        self._spec.body = copy.copy(BODY_PRESETS[mode])
        return self

    def aesthetic(self, style: str = "oversimplified") -> "CharacterBuilder":
        AESTHETIC_REGISTRY.get(style)
        self._spec.aesthetic = style
        return self

    def skin(self, color: Union[str, ColorBGR]) -> "CharacterBuilder":
        self._spec.skin_color = hex_bgr(color) if isinstance(color, str) else color
        return self

    def costume(self, **kwargs) -> "CharacterBuilder":
        for k, v in kwargs.items():
            if k.endswith("_color") and isinstance(v, str) and v.startswith("#"):
                v = hex_bgr(v)
            if hasattr(self._spec.costume, k):
                setattr(self._spec.costume, k, v)
            else:
                raise ValueError(f"Unknown Costume field '{k}'")
        return self

    def build(self) -> Character:
        return Character(copy.deepcopy(self._spec))


def create_character(preset: str, aesthetic: Optional[str] = None, body_mode: Optional[str] = None,
                     name: Optional[str] = None, **costume_overrides) -> Character:
    spec = PRESET_REGISTRY.get(preset)(name or preset)
    if aesthetic:
        AESTHETIC_REGISTRY.get(aesthetic)
        spec.aesthetic = aesthetic
    if body_mode:
        spec.body = copy.copy(BODY_PRESETS[body_mode])
    ch = Character(spec)
    if costume_overrides:
        ch.equip(**costume_overrides)
    return ch


# =============================================================================
# 8. EXPRESSIONS, MOTION ENGINE, KEYFRAMES & PARTICLE FX
# =============================================================================

EMOTION_PRESETS: Dict[str, Dict[str, Any]] = {
    "neutral": {"mouth": "neutral"},
    "happy": {"mouth": "smile", "smile": 0.72, "brow": 0.25, "squint": 0.15},
    "smile": {"mouth": "smile", "smile": 0.78, "brow": 0.22},
    "grin": {"mouth": "grin", "smile": 0.90, "brow": 0.38},
    "laugh": {"mouth": "grin", "eye_fx": "happy_arc", "head_tilt": -7.0, "arms": (35, 62)},
    "excited": {"mouth": "grin", "eye_fx": "stars", "brow": 0.80, "head_tilt": -5.0, "arms": (118, 22)},
    "proud": {"mouth": "smug", "squint": 0.28, "brow": 0.42, "head_tilt": -6.0, "lean": -5.0},
    "smug": {"mouth": "smug", "skew": 0.65, "squint": 0.42, "brow_L": 0.48, "brow_R": -0.2, "look_x": 0.42, "head_tilt": -5.0},
    "wink": {"mouth": "smile", "smile": 0.75, "eye_open_R": 0.08, "squint_L": 0.20, "head_tilt": -4.0},
    "cool": {"mouth": "smug", "squint": 0.32, "head_tilt": -5.0, "arm_R": (46, 48)},
    "sad": {"mouth": "sad", "brow_tilt": -0.82, "brow": -0.2, "look_y": 0.35, "head_tilt": 10.0, "lean": 5.0},
    "cry": {"mouth": "cry", "brow_tilt": -1.0, "tears": 0.95, "eye_open": 0.35, "head_tilt": 9.0, "shrug": 0.45},
    "crying_laughing": {"mouth": "grin", "eye_fx": "happy_arc", "tears": 0.85, "head_tilt": -8.0},
    "angry": {"mouth": "angry", "brow_tilt": 1.0, "brow": -0.35, "anger_vein": 0.85, "lean": 7.0, "arm_R": (35, 72)},
    "determined": {"mouth": "angry", "brow_tilt": 0.72, "squint": 0.30, "lean": 6.0},
    "furious": {"mouth": "scream", "eye_fx": "fire", "brow_tilt": 1.0, "anger_vein": 1.0, "red_face": 0.85, "lean": 11.0, "arms": (70, 75)},
    "rage_rant": {"mouth": "scream", "brow_tilt": 1.0, "anger_vein": 1.0, "red_face": 0.95, "lean": 10.0, "arms": (122, 24)},
    "evil_scheme": {"mouth": "grin", "brow_tilt": 0.85, "squint": 0.45, "lean": 12.0, "arms": (40, 72)},
    "shocked": {"mouth": "shock", "eye_open": 1.32, "pupil": 0.45, "brow": 0.92, "sweat": 0.7, "lean": -9.0, "shrug": 0.6, "arms": (98, 34)},
    "surprised": {"mouth": "o_pog", "eye_open": 1.25, "pupil": 0.62, "brow": 0.88, "head_tilt": -4.0},
    "terrified": {"mouth": "scream", "eye_open": 1.34, "pupil": 0.38, "brow_tilt": -0.85, "sweat": 1.0, "shrug": 0.85, "lean": -8.0},
    "nervous": {"mouth": "pout", "sweat": 0.95, "look_x": -0.42, "brow_tilt": -0.58, "shrug": 0.80},
    "shy": {"mouth": "smile", "smile": 0.35, "blush": 0.95, "look_x": -0.35, "look_y": 0.25, "head_tilt": 7.0},
    "confused": {"mouth": "pout", "brow_L": 0.70, "brow_R": -0.30, "brow_tilt_R": 0.45, "head_tilt": 8.0, "shrug": 0.55, "arms": (48, 42)},
    "skeptical": {"mouth": "pout", "brow_L": 0.65, "brow_R": -0.25, "squint_R": 0.42, "look_x": 0.35},
    "tired": {"mouth": "o_pog", "eye_open": 0.42, "squint": 0.30, "lean": 9.0, "head_tilt": 12.0},
    "bored": {"mouth": "rest", "eye_open": 0.52, "squint": 0.25, "look_y": -0.2, "head_tilt": 5.0},
    "dizzy": {"mouth": "pout", "eye_fx": "spiral", "head_tilt": 11.0, "lean": -5.0},
    "love": {"mouth": "smile", "eye_fx": "hearts", "blush": 0.95, "head_tilt": -4.0},
    "dead": {"mouth": "pout", "eye_fx": "dead_x", "head_tilt": 14.0, "lean": -12.0},
}


class Motion:
    """Procedural animation toolkit for big-head stick figures, waddling heads, and countryballs."""

    @staticmethod
    def apply_blink(pose: RigPose, t: float, period: float = 3.2, offset: float = 0.0) -> RigPose:
        phase = (t + offset) % period
        if phase < 0.14:
            eo = smoothstep(abs((phase / 0.14) * 2.0 - 1.0))
            pose.face.eye_open_L = min(pose.face.eye_open_L, eo)
            pose.face.eye_open_R = min(pose.face.eye_open_R, eo)
        return pose

    @staticmethod
    def idle(t: float, seed: float = 0.0, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = base.copy() if base else RigPose(facing=facing)
        p.facing = facing
        br, sw = math.sin(t * 2.2 + seed), math.sin(t * 1.1 + seed * 1.7)
        p.hip_bob_y += br * 1.2
        p.head_nod += br * 0.3
        p.head_tilt += sw * 1.4
        p.arm_L.upper_angle += sw * 2.0
        p.arm_R.upper_angle -= sw * 2.0
        gaze = math.sin(t * 0.7 + seed * 2.1)
        if abs(gaze) > 0.85:
            p.face.look_x = clamp((gaze - (0.85 if gaze > 0 else -0.85)) * 2.4, -0.42, 0.42)
        return Motion.apply_blink(p, t, 3.3, seed)

    @staticmethod
    def stride_phase_for_distance(distance_px: float, stride_len_px: float = 64.0) -> float:
        return (abs(distance_px) / max(10.0, stride_len_px)) * math.pi

    @staticmethod
    def _gait(t: float, speed: float, stride: float, facing: int, base: Optional[RigPose],
              swing_deg: float, knee_bend: float, lean_deg: float, arm_deg: float,
              arm_bend: float, bounce_elev: float, waddle_tilt: float = 0.0,
              phase_override: Optional[float] = None) -> RigPose:
        p = base.copy() if base else RigPose(facing=facing)
        p.facing = facing
        ph = phase_override if phase_override is not None else (t * speed * 2.0 * math.pi)
        s, c = math.sin(ph), math.cos(ph)
        p.lean = lean_deg * stride
        ua_L, la_L = s * swing_deg * stride, -max(0.0, c) * knee_bend - 3.0
        ua_R, la_R = -s * swing_deg * stride, -max(0.0, -c) * knee_bend - 3.0
        leg_drop = (1.0 - math.cos(math.radians(abs(s) * swing_deg * stride))) * 44.0
        p.hip_bob_y = leg_drop - (1.0 - abs(s)) * 2.0
        p.elevation = max(0.0, abs(s) - 0.30) * bounce_elev
        p.head_squash = (abs(s) - 0.5) * 0.05
        p.head_tilt = c * 2.5 + s * waddle_tilt
        p.leg_L.upper_angle, p.leg_L.lower_angle, p.leg_L.end_angle = ua_L, la_L, -s * 10.0
        p.leg_R.upper_angle, p.leg_R.lower_angle, p.leg_R.end_angle = ua_R, la_R, s * 10.0
        p.arm_L.upper_angle, p.arm_L.lower_angle = -s * arm_deg * stride, arm_bend + max(0.0, -s) * 14.0
        p.arm_R.upper_angle, p.arm_R.lower_angle = s * arm_deg * stride, arm_bend + max(0.0, s) * 14.0
        p.cape_flow = clamp(0.35 + bounce_elev * 0.02 + 0.15 * abs(s), 0.0, 1.2)
        return Motion.apply_blink(p, t, 3.4)

    @staticmethod
    def walk(t: float, speed: float = 1.0, stride: float = 1.0, facing: int = 1,
             base: Optional[RigPose] = None, phase: Optional[float] = None) -> RigPose:
        return Motion._gait(t, speed, stride, facing, base, 28.0, 42.0, 4.5, 24.0, 16.0, 2.0, 0.0, phase)

    @staticmethod
    def waddle(t: float, speed: float = 1.35, facing: int = 1,
               base: Optional[RigPose] = None, phase: Optional[float] = None) -> RigPose:
        """Comedic OverSimplified waddling-head walk with jaunty side-to-side rock."""
        return Motion._gait(t, speed, 1.0, facing, base, 30.0, 32.0, 3.0, 28.0, 14.0, 6.0, 7.5, phase)

    @staticmethod
    def march(t: float, speed: float = 1.25, facing: int = 1,
              base: Optional[RigPose] = None, phase: Optional[float] = None) -> RigPose:
        """Crisp straight-legged military parade march."""
        return Motion._gait(t, speed, 1.1, facing, base, 36.0, 14.0, 0.0, 42.0, 12.0, 4.0, 0.0, phase)

    @staticmethod
    def run(t: float, speed: float = 1.75, stride: float = 1.15, facing: int = 1,
            base: Optional[RigPose] = None, phase: Optional[float] = None) -> RigPose:
        p = Motion._gait(t, speed, stride, facing, base, 44.0, 70.0, 15.0, 44.0, 68.0, 22.0, 0.0, phase)
        p.arm_L.hand_pose = p.arm_R.hand_pose = "fist"
        return p

    @staticmethod
    def sneak(t: float, speed: float = 0.85, facing: int = 1,
              base: Optional[RigPose] = None, phase: Optional[float] = None) -> RigPose:
        p = Motion._gait(t, speed, 0.88, facing, base, 24.0, 52.0, 16.0, 18.0, 56.0, 0.0, 0.0, phase)
        p.crouch = 0.25
        p.face.squint_L = p.face.squint_R = 0.25
        p.face.look_x = 0.35
        return p

    @staticmethod
    def bounce(t: float, freq: float = 2.2, height: float = 42.0, facing: int = 1,
               base: Optional[RigPose] = None) -> RigPose:
        """Squash-and-stretch Countryball locomotion bounce."""
        p = base.copy() if base else RigPose(facing=facing)
        p.facing = facing
        u = (t * freq) % 1.0
        if u < 0.20:
            k = math.sin((u / 0.20) * math.pi)
            p.head_squash = 0.24 * k
            p.elevation = 0.0
        else:
            k = (u - 0.20) / 0.80
            p.elevation = height * math.sin(k * math.pi)
            p.head_squash = -0.14 * math.sin(k * math.pi)
        return Motion.apply_blink(p, t, 3.2)

    @staticmethod
    def jump(progress: float, height: float = 105.0, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = base.copy() if base else RigPose(facing=facing)
        p.facing = facing
        u = clamp(progress, 0.0, 1.0)
        if u < 0.16:
            k = smoothstep(u / 0.16)
            p.crouch, p.head_squash, p.lean = 0.42 * k, 0.20 * k, 8.0 * k
            p.arm_L.upper_angle = p.arm_R.upper_angle = -28.0 * k
        elif u < 0.84:
            k = (u - 0.16) / 0.68
            p.elevation = height * math.sin(k * math.pi)
            p.head_squash = -0.14 * math.sin(k * math.pi)
            p.arm_L.upper_angle, p.arm_R.upper_angle = 130.0, -110.0
            p.leg_L.upper_angle, p.leg_L.lower_angle = 22.0, -36.0
            p.leg_R.upper_angle, p.leg_R.lower_angle = -18.0, -30.0
        else:
            imp = math.sin(((u - 0.84) / 0.16) * math.pi)
            p.crouch, p.head_squash = 0.35 * imp, 0.22 * imp
        return p

    @staticmethod
    def wave(t: float, hand: str = "L", facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = Motion.idle(t, facing=facing, base=base)
        wag = math.sin(t * 11.0) * 18.0
        arm = p.arm_L if hand.upper() == "L" else p.arm_R
        sgn = 1.0 if hand.upper() == "L" else -1.0
        arm.upper_angle, arm.lower_angle, arm.hand_pose = 82.0 * sgn, 64.0 * sgn + wag * sgn, "wave"
        p.head_tilt = -4.5 + math.sin(t * 4.0) * 2.5
        p.face.mouth_preset = "smile"
        return p

    @staticmethod
    def salute(t: float, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = Motion.idle(t, facing=facing, base=base)
        p.lean = 0.0
        p.arm_R.ik_target = (18.0, -148.0)
        p.arm_R.hand_pose = "salute"
        p.arm_L.upper_angle, p.arm_L.lower_angle = 6.0, 4.0
        p.face.brow_tilt_L = p.face.brow_tilt_R = 0.25
        return p

    @staticmethod
    def rage_rant(t: float, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        """Classic OverSimplified vibrating furious rant pose."""
        p = Motion.react("rage_rant", 1.0, facing, base)
        p.head_shake_x = math.sin(t * 46.0) * 3.8
        p.head_nod = math.cos(t * 28.0) * 2.0
        p.head_squash = math.sin(t * 24.0) * 0.08
        p.arm_L.upper_angle = 112.0 + math.sin(t * 18.0) * 26.0
        p.arm_L.lower_angle = 35.0
        p.arm_R.upper_angle = -105.0 - math.cos(t * 18.0) * 24.0
        p.arm_R.lower_angle = -35.0
        p.face.mouth_open = 0.65 + 0.35 * abs(math.sin(t * 14.0))
        return p

    @staticmethod
    def dance(t: float, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = base.copy() if base else RigPose(facing=facing)
        p.facing = facing
        b, b2 = math.sin(t * 8.5), math.sin(t * 17.0)
        p.crouch, p.head_squash = 0.14 * (0.5 + 0.5 * b2), 0.08 * b2
        p.lean, p.head_tilt = b * 8.0, -b * 8.0
        p.arm_L.upper_angle, p.arm_L.lower_angle = 55.0 + b * 40.0, 52.0 - b * 20.0
        p.arm_R.upper_angle, p.arm_R.lower_angle = -50.0 - b * 35.0, -48.0 + b * 20.0
        p.leg_L.upper_angle, p.leg_R.upper_angle = 10.0 + b * 8.0, -10.0 - b * 8.0
        p.face.mouth_preset = "grin"
        return p

    @staticmethod
    def cheer(t: float, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = Motion.idle(t, facing=facing, base=base)
        p.elevation = abs(math.sin(t * 9.0)) * 18.0
        p.arm_L.upper_angle, p.arm_L.lower_angle = 136.0, 18.0 + math.sin(t * 14.0) * 12.0
        p.arm_R.upper_angle, p.arm_R.lower_angle = -132.0, -18.0 - math.sin(t * 14.0) * 12.0
        p.face.mouth_preset, p.face.eye_fx = "grin", "stars"
        return p

    @staticmethod
    def facepalm(t: float, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = Motion.idle(t, facing=facing, base=base)
        p.head_tilt, p.lean = 12.0, 5.0
        p.arm_R.ik_target = (14.0, -124.0)
        p.face.eye_open_L = p.face.eye_open_R = 0.10
        p.face.mouth_preset = "pout"
        return p

    @staticmethod
    def shrug(t: float, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = Motion.idle(t, facing=facing, base=base)
        p.shoulder_shrug, p.head_tilt = 0.9, 8.0
        p.arm_L.upper_angle, p.arm_L.lower_angle = 45.0, 62.0
        p.arm_R.upper_angle, p.arm_R.lower_angle = -52.0, -62.0
        p.face.mouth_preset = "pout"
        return p

    @staticmethod
    def point_at(pose: RigPose, world_target: Pt, hand: str = "L") -> RigPose:
        p = pose.copy()
        fsign = 1.0 if p.effective_pan() >= 0 else -1.0
        arm = p.arm_L if hand.upper() == "L" else p.arm_R
        arm.ik_target = ((world_target[0] - p.x) / max(0.1, p.scale) * fsign, (world_target[1] - p.y) / max(0.1, p.scale))
        arm.hand_pose = "point"
        return p

    @staticmethod
    def turn_2_5d(base: RigPose, progress: float, target_facing: int) -> RigPose:
        p = base.copy()
        u = smoothstep(progress)
        pan = lerp(base.effective_pan(), 0.72 if target_facing >= 0 else -0.72, u)
        p.turn_pan = pan
        p.facing = 1 if pan >= 0 else -1
        return p

    @staticmethod
    def react(emotion: str, intensity: float = 1.0, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = base.copy() if base else RigPose(facing=facing)
        p.facing = facing
        f, k = p.face, clamp(intensity, 0.0, 1.5)
        spec = EMOTION_PRESETS.get(emotion.lower().strip(), EMOTION_PRESETS["neutral"])
        f.mouth_preset = spec.get("mouth", "neutral")
        if "smile" in spec: f.mouth_smile = spec["smile"] * k
        if "skew" in spec: f.mouth_skew = spec["skew"] * k
        if "brow" in spec: f.brow_L = f.brow_R = spec["brow"] * k
        if "brow_L" in spec: f.brow_L = spec["brow_L"] * k
        if "brow_R" in spec: f.brow_R = spec["brow_R"] * k
        if "brow_tilt" in spec: f.brow_tilt_L = f.brow_tilt_R = spec["brow_tilt"] * k
        if "brow_tilt_R" in spec: f.brow_tilt_R = spec["brow_tilt_R"] * k
        if "squint" in spec: f.squint_L = f.squint_R = spec["squint"] * k
        if "squint_R" in spec: f.squint_R = spec["squint_R"] * k
        if "eye_open" in spec: f.eye_open_L = f.eye_open_R = spec["eye_open"]
        if "eye_open_R" in spec: f.eye_open_R = spec["eye_open_R"]
        if "pupil" in spec: f.pupil_scale = spec["pupil"]
        if "look_x" in spec: f.look_x = spec["look_x"]
        if "look_y" in spec: f.look_y = spec["look_y"]
        if "eye_fx" in spec: f.eye_fx = spec["eye_fx"]
        if "blush" in spec: f.blush = spec["blush"] * k
        if "tears" in spec: f.tears = spec["tears"] * k
        if "sweat" in spec: f.sweat_drop = spec["sweat"] * k
        if "anger_vein" in spec: f.anger_vein = spec["anger_vein"] * k
        if "red_face" in spec: f.red_face = spec["red_face"] * k
        if "head_tilt" in spec: p.head_tilt = spec["head_tilt"] * k
        if "lean" in spec: p.lean = spec["lean"] * k
        if "shrug" in spec: p.shoulder_shrug = spec["shrug"] * k
        if "arms" in spec:
            ua, la = spec["arms"]
            p.arm_L.upper_angle, p.arm_L.lower_angle = ua, la
            p.arm_R.upper_angle, p.arm_R.lower_angle = -ua * 0.85, -la * 0.85
        if "arm_R" in spec:
            p.arm_R.upper_angle, p.arm_R.lower_angle = spec["arm_R"]
        return p

    @staticmethod
    def lipsync_text(pose: RigPose, text: str, elapsed: float, duration: float,
                     talk_gesture: bool = True, preserve_expression: bool = True) -> RigPose:
        p = pose.copy()
        if duration <= 0.01 or elapsed < 0.0 or elapsed > duration:
            return p
        clean = [c.upper() for c in text if c.isalpha() or c in " .,!?"]
        if not clean:
            return p
        ch = clean[min(len(clean) - 1, int(clamp(elapsed / duration, 0.0, 0.999) * len(clean)))]
        cmap = {"A": "A", "H": "A", "K": "A", "G": "A", "E": "E", "Y": "E", "I": "I", "O": "O", "W": "O",
                "U": "U", "Q": "U", "M": "M", "B": "M", "P": "M", "F": "F", "V": "F", "L": "L", "T": "L",
                "D": "L", "N": "L", "R": "L", "S": "S", "Z": "S", "C": "S", "X": "S", "J": "E"}
        viseme = cmap.get(ch, "rest")
        if not (preserve_expression and viseme == "rest" and p.face.mouth_preset not in ("neutral", "rest")):
            p.face.mouth_preset = viseme
        syll = 0.5 + 0.5 * math.sin(elapsed * 18.0)
        if viseme != "rest":
            p.face.mustache_wiggle = syll * 0.9
            p.head_nod += (syll - 0.5) * 1.4
            if talk_gesture:
                p.arm_L.upper_angle += math.sin(elapsed * 8.0) * 11.0
                p.arm_L.lower_angle += math.cos(elapsed * 9.5) * 12.0
        return p


class KeyframeTrack:
    def __init__(self) -> None:
        self.keys: List[Tuple[float, RigPose, Callable[[float], float]]] = []

    def add(self, time_s: float, pose: RigPose, easing: Callable[[float], float] = Easing.ease_in_out) -> "KeyframeTrack":
        self.keys.append((float(time_s), pose.copy(), easing))
        self.keys.sort(key=lambda k: k[0])
        return self

    def eval(self, t: float) -> RigPose:
        if not self.keys:
            return RigPose()
        if t <= self.keys[0][0]:
            return self.keys[0][1].copy()
        if t >= self.keys[-1][0]:
            return self.keys[-1][1].copy()
        for i in range(len(self.keys) - 1):
            t0, p0, _ = self.keys[i]
            t1, p1, ease = self.keys[i + 1]
            if t0 <= t <= t1:
                return p0.lerp(p1, ease((t - t0) / max(1e-6, t1 - t0)))
        return self.keys[-1][1].copy()


@dataclass
class FXEvent:
    kind: str        # "dust","hearts","burst","steam"
    t0: float
    duration: float
    x: float
    y: float
    text: str = ""
    color: ColorBGR = (240, 240, 245)


class FXSystem:
    @staticmethod
    def render_events(frame_bgr: np.ndarray, events: Sequence[FXEvent], cam: "Camera2D", t: float) -> None:
        H, W = frame_bgr.shape[:2]
        for ev in events:
            if not (ev.t0 <= t <= ev.t0 + ev.duration):
                continue
            u = clamp((t - ev.t0) / max(0.05, ev.duration), 0.0, 1.0)
            sx, sy, sc = cam.world_to_screen(ev.x, ev.y, W, H, t)
            if ev.kind == "dust":
                for k in range(3):
                    ox = (k - 1) * 14.0 * sc * (0.5 + u)
                    oy = -u * 18.0 * sc - (k % 2) * 5.0 * sc
                    rad = max(2, int((9.0 - 5.0 * u) * sc))
                    ov = frame_bgr.copy()
                    cv2.circle(ov, (int(sx + ox), int(sy + oy)), rad, (226, 224, 218), -1, cv2.LINE_AA)
                    cv2.addWeighted(ov, 0.55 * (1.0 - u), frame_bgr, 1.0 - 0.55 * (1.0 - u), 0, frame_bgr)
            elif ev.kind == "steam":
                for sgn in (-1.0, 1.0):
                    cx, cy = int(sx + sgn * (22 + u * 28) * sc), int(sy - (14 + u * 26) * sc)
                    rad = max(3, int((11 - 4 * u) * sc))
                    cv2.circle(frame_bgr, (cx, cy), rad, (242, 242, 248), -1, cv2.LINE_AA)
                    cv2.circle(frame_bgr, (cx, cy), rad, (30, 30, 36), 2, cv2.LINE_AA)
            elif ev.kind == "hearts":
                for k in range(3):
                    hx = sx + math.sin(u * 5.0 + k * 2.1) * 18.0 * sc
                    hy = sy - u * 62.0 * sc - k * 14.0 * sc
                    r = int((7.0 - 2.0 * u) * sc)
                    cv2.circle(frame_bgr, (int(hx - r * 0.45), int(hy)), max(2, int(r * 0.65)), (90, 65, 240), -1, cv2.LINE_AA)
                    cv2.circle(frame_bgr, (int(hx + r * 0.45), int(hy)), max(2, int(r * 0.65)), (90, 65, 240), -1, cv2.LINE_AA)
            elif ev.kind == "burst":
                rad = (30.0 + 26.0 * Easing.ease_out(u)) * sc
                pts = [[int(sx + math.cos(k * math.pi / 8) * rad * (1.25 if k % 2 == 0 else 0.65)),
                        int(sy + math.sin(k * math.pi / 8) * rad * (1.25 if k % 2 == 0 else 0.65))] for k in range(16)]
                arr = np.array(pts, np.int32)
                cv2.fillPoly(frame_bgr, [arr], (55, 225, 252), cv2.LINE_AA)
                cv2.polylines(frame_bgr, [arr], True, (24, 24, 28), 2, cv2.LINE_AA)
                if ev.text:
                    draw_text_overlay(frame_bgr, ev.text, (sx, sy), font="bangers", size=max(18, int(24 * sc)),
                                      color=(25, 35, 225), outline_color=(255, 255, 255), outline_w=3)


# =============================================================================
# 9. HISTORICAL STAGE BACKGROUNDS, CAMERA, FLUENT SCENE DSL & VIDEO DIRECTOR
# =============================================================================

@dataclass
class Camera2D:
    cx: float = 0.0
    cy: float = 0.0
    zoom: float = 1.0
    shake: float = 0.0

    def world_to_screen(self, wx: float, wy: float, w: int, h: int, t: float = 0.0) -> Tuple[float, float, float]:
        sc = max(0.2, self.zoom)
        sx = (wx - self.cx) * sc + w * 0.5 + (math.sin(t * 53.0) * self.shake if self.shake > 0.01 else 0.0)
        sy = (wy - self.cy) * sc + h * 0.5 + (math.cos(t * 47.0) * self.shake if self.shake > 0.01 else 0.0)
        return sx, sy, sc


BgBuilderFn = Callable[[int, int, float], np.ndarray]
BACKGROUND_REGISTRY: Registry[BgBuilderFn] = Registry("background")


def _sky_grad(img: np.ndarray, fy: int, top_bgr: ColorBGR, bot_bgr: ColorBGR) -> None:
    t_arr = np.linspace(0.0, 1.0, max(1, fy))[:, None, None]
    img[:fy, :] = np.clip(
        np.array(top_bgr, np.float32)[None, None, :] * (1.0 - t_arr) +
        np.array(bot_bgr, np.float32)[None, None, :] * t_arr, 0, 255
    ).astype(np.uint8)


@BACKGROUND_REGISTRY.register("studio_clean")
def _bg_studio(w: int, h: int, t: float) -> np.ndarray:
    img = np.full((h, w, 3), (238, 240, 244), dtype=np.uint8)
    fy = int(h * 0.78)
    _sky_grad(img, fy, (248, 248, 250), (224, 228, 236))
    cv2.rectangle(img, (0, fy), (w, h), (208, 212, 220), -1)
    cv2.line(img, (0, fy), (w, fy), (165, 170, 180), 2, cv2.LINE_AA)
    return img


@BACKGROUND_REGISTRY.register("oversimplified_map")
def _bg_map(w: int, h: int, t: float) -> np.ndarray:
    img = np.full((h, w, 3), (218, 176, 118), dtype=np.uint8)
    fy = int(h * 0.78)
    for gx in range(0, w, 80):
        cv2.line(img, (gx, 0), (gx, fy), (206, 166, 108), 1)
    for gy in range(0, fy, 80):
        cv2.line(img, (0, gy), (w, gy), (206, 166, 108), 1)
    land1 = np.array([[int(w * 0.04), int(h * 0.14)], [int(w * 0.36), int(h * 0.10)], [int(w * 0.44), int(h * 0.38)],
                      [int(w * 0.28), int(h * 0.55)], [int(w * 0.08), int(h * 0.48)]], np.int32)
    land2 = np.array([[int(w * 0.56), int(h * 0.12)], [int(w * 0.94), int(h * 0.16)], [int(w * 0.90), int(h * 0.54)],
                      [int(w * 0.62), int(h * 0.50)], [int(w * 0.52), int(h * 0.28)]], np.int32)
    for lp in (land1, land2):
        cv2.fillPoly(img, [lp], (156, 206, 176), cv2.LINE_AA)
        cv2.polylines(img, [lp], True, (68, 96, 82), 3, cv2.LINE_AA)
    cv2.rectangle(img, (0, fy), (w, h), (176, 208, 188), -1)
    cv2.line(img, (0, fy), (w, fy), (64, 88, 76), 3, cv2.LINE_AA)
    return img


@BACKGROUND_REGISTRY.register("ww2_war_room")
def _bg_war_room(w: int, h: int, t: float) -> np.ndarray:
    img = np.full((h, w, 3), (48, 52, 62), dtype=np.uint8)
    fy = int(h * 0.78)
    _sky_grad(img, fy, (36, 40, 48), (64, 68, 78))
    mx0, my0, mx1, my1 = int(w * 0.22), int(h * 0.10), int(w * 0.78), int(h * 0.54)
    cv2.rectangle(img, (mx0, my0), (mx1, my1), (186, 204, 218), -1)
    cv2.rectangle(img, (mx0, my0), (mx1, my1), (32, 30, 34), 4)
    cv2.line(img, (mx0 + 40, my0 + 90), (mx1 - 70, my0 + 60), (48, 52, 208), 3, cv2.LINE_AA)
    cv2.line(img, (mx0 + 60, my0 + 40), (mx1 - 50, my1 - 40), (168, 86, 42), 3, cv2.LINE_AA)
    for px, py in ((mx0 + 120, my0 + 70), (mx1 - 140, my0 + 120), (w // 2, (my0 + my1) // 2)):
        cv2.circle(img, (px, py), 6, (42, 42, 215), -1, cv2.LINE_AA)
    cv2.rectangle(img, (0, fy), (w, h), (58, 74, 96), -1)
    cv2.line(img, (0, fy), (w, fy), (32, 36, 46), 3, cv2.LINE_AA)
    return img


@BACKGROUND_REGISTRY.register("ww2_battlefield")
def _bg_battlefield(w: int, h: int, t: float) -> np.ndarray:
    img = np.full((h, w, 3), (125, 134, 146), dtype=np.uint8)
    fy = int(h * 0.78)
    _sky_grad(img, fy, (92, 102, 118), (156, 164, 174))
    for bx in range(0, w, 140):
        bh = 55 + ((bx * 37) % 65)
        cv2.rectangle(img, (bx, fy - bh), (bx + 90, fy), (72, 76, 84), -1)
    for sx in range(40, w - 40, 48):
        cv2.ellipse(img, (sx, fy - 12), (24, 11), 0, 0, 360, (108, 128, 148), -1, cv2.LINE_AA)
        cv2.ellipse(img, (sx, fy - 12), (24, 11), 0, 0, 360, (54, 64, 74), 2, cv2.LINE_AA)
    cv2.rectangle(img, (0, fy), (w, h), (78, 92, 112), -1)
    cv2.line(img, (0, fy), (w, fy), (42, 48, 56), 3, cv2.LINE_AA)
    return img


@BACKGROUND_REGISTRY.register("ww2_london_blitz")
def _bg_blitz(w: int, h: int, t: float) -> np.ndarray:
    img = np.full((h, w, 3), (38, 28, 26), dtype=np.uint8)
    fy = int(h * 0.78)
    _sky_grad(img, fy, (24, 18, 22), (62, 42, 48))
    ov = img.copy()
    for sx, phase in ((w * 0.25, 0.0), (w * 0.72, 1.8)):
        ang = math.sin(t * 1.1 + phase) * 0.45
        tip_x = int(sx + math.sin(ang) * h * 0.85)
        pts = np.array([[int(sx - 12), fy], [int(sx + 12), fy], [tip_x + 75, 0], [tip_x - 75, 0]], np.int32)
        cv2.fillPoly(ov, [pts], (145, 205, 225), cv2.LINE_AA)
    cv2.addWeighted(ov, 0.22, img, 0.78, 0, img)
    cv2.circle(img, (int(w * 0.50), fy - 90), 56, (34, 28, 36), -1, cv2.LINE_AA)
    for bx in range(0, w, 90):
        cv2.rectangle(img, (bx, fy - (60 + (bx % 55))), (bx + 76, fy), (32, 26, 34), -1)
    cv2.rectangle(img, (0, fy), (w, h), (52, 48, 56), -1)
    return img


@BACKGROUND_REGISTRY.register("ancient_egypt")
def _bg_egypt(w: int, h: int, t: float) -> np.ndarray:
    img = np.full((h, w, 3), (180, 220, 250), dtype=np.uint8)
    fy = int(h * 0.78)
    _sky_grad(img, fy, (226, 174, 102), (176, 222, 248))
    cv2.circle(img, (int(w * 0.80), int(h * 0.20)), 44, (112, 226, 255), -1, cv2.LINE_AA)
    for px, pw, ph, sh_s in ((int(w * 0.30), 280, 175, -1), (int(w * 0.62), 210, 130, -1), (int(w * 0.84), 150, 92, -1)):
        p_light = np.array([[px, fy - ph], [px - pw // 2, fy], [px + 12, fy]], np.int32)
        p_dark = np.array([[px, fy - ph], [px + 12, fy], [px + pw // 2, fy]], np.int32)
        cv2.fillPoly(img, [p_light], (112, 186, 224), cv2.LINE_AA)
        cv2.fillPoly(img, [p_dark], (82, 146, 188), cv2.LINE_AA)
        cv2.polylines(img, [np.array([[px, fy - ph], [px - pw // 2, fy], [px + pw // 2, fy]], np.int32)], True, (52, 92, 124), 2, cv2.LINE_AA)
    cv2.ellipse(img, (int(w * 0.2), fy + 8), (int(w * 0.5), 42), 0, 180, 360, (124, 194, 228), -1, cv2.LINE_AA)
    cv2.rectangle(img, (0, fy), (w, h), (132, 198, 232), -1)
    cv2.line(img, (0, fy), (w, fy), (76, 134, 172), 3, cv2.LINE_AA)
    return img


@BACKGROUND_REGISTRY.register("egypt_temple")
def _bg_egypt_temple(w: int, h: int, t: float) -> np.ndarray:
    img = np.full((h, w, 3), (118, 172, 206), dtype=np.uint8)
    fy = int(h * 0.78)
    _sky_grad(img, fy, (132, 182, 212), (98, 148, 182))
    for cx in (int(w * 0.14), int(w * 0.38), int(w * 0.62), int(w * 0.86)):
        cv2.rectangle(img, (cx - 28, 40), (cx + 28, fy), (136, 192, 224), -1)
        cv2.rectangle(img, (cx - 28, 40), (cx + 28, fy), (72, 112, 142), 3)
        cv2.rectangle(img, (cx - 38, 22), (cx + 38, 52), (56, 178, 224), -1)
        cv2.rectangle(img, (cx - 28, int(h * 0.34)), (cx + 28, int(h * 0.42)), (158, 92, 38), -1)
    cv2.rectangle(img, (0, fy), (w, h), (112, 166, 202), -1)
    cv2.line(img, (0, fy), (w, fy), (64, 102, 132), 3, cv2.LINE_AA)
    return img


@BACKGROUND_REGISTRY.register("victorian_london")
def _bg_vic_london(w: int, h: int, t: float) -> np.ndarray:
    img = np.full((h, w, 3), (128, 134, 142), dtype=np.uint8)
    fy = int(h * 0.78)
    _sky_grad(img, fy, (112, 118, 132), (168, 174, 184))
    tx = int(w * 0.78)
    cv2.rectangle(img, (tx - 32, int(h * 0.22)), (tx + 32, fy), (74, 78, 92), -1)
    cv2.fillPoly(img, [np.array([[tx - 34, int(h * 0.22)], [tx, int(h * 0.06)], [tx + 34, int(h * 0.22)]], np.int32)], (58, 62, 76), cv2.LINE_AA)
    cv2.circle(img, (tx, int(h * 0.30)), 18, (186, 228, 246), -1, cv2.LINE_AA)
    cv2.circle(img, (tx, int(h * 0.30)), 18, (42, 46, 56), 2, cv2.LINE_AA)
    lx = int(w * 0.16)
    cv2.line(img, (lx, fy), (lx, fy - 165), (36, 38, 46), 6, cv2.LINE_AA)
    cv2.circle(img, (lx, fy - 172), 14, (132, 224, 250), -1, cv2.LINE_AA)
    cv2.rectangle(img, (0, fy), (w, h), (88, 92, 102), -1)
    cv2.line(img, (0, fy), (w, fy), (42, 46, 54), 3, cv2.LINE_AA)
    return img


@BACKGROUND_REGISTRY.register("victorian_parlor")
def _bg_vic_parlor(w: int, h: int, t: float) -> np.ndarray:
    img = np.full((h, w, 3), (58, 52, 118), dtype=np.uint8)
    fy = int(h * 0.78)
    for sx in range(0, w, 46):
        cv2.line(img, (sx, 0), (sx, fy), (48, 42, 98), 2)
    cv2.rectangle(img, (0, fy - 42), (w, fy), (46, 68, 104), -1)
    cv2.rectangle(img, (int(w * 0.38), int(h * 0.16)), (int(w * 0.62), int(h * 0.44)), (142, 186, 212), -1)
    cv2.rectangle(img, (int(w * 0.38), int(h * 0.16)), (int(w * 0.62), int(h * 0.44)), (48, 174, 216), 6)
    cv2.rectangle(img, (0, fy), (w, h), (56, 82, 124), -1)
    cv2.line(img, (0, fy), (w, fy), (32, 48, 76), 3, cv2.LINE_AA)
    return img


@BACKGROUND_REGISTRY.register("parchment_sketch")
def _bg_parchment(w: int, h: int, t: float) -> np.ndarray:
    img = np.full((h, w, 3), (218, 236, 246), dtype=np.uint8)
    fy = int(h * 0.78)
    cv2.line(img, (0, fy), (w, fy), (42, 40, 44), 3, cv2.LINE_AA)
    return img


class StageBackgrounds:
    _static_cache: Dict[Tuple[str, int, int], np.ndarray] = {}

    @staticmethod
    def ground_y(theme: str, h: int) -> float:
        return round(h * 0.78)

    @classmethod
    def register(cls, name: str, builder_fn: BgBuilderFn) -> None:
        BACKGROUND_REGISTRY.add(name, builder_fn)

    @classmethod
    def from_image(cls, name: str, image_path: str) -> None:
        cache: Dict[Tuple[int, int], np.ndarray] = {}

        def _fn(w: int, h: int, t: float = 0.0) -> np.ndarray:
            if (w, h) not in cache:
                im = cv2.imread(image_path)
                if im is None:
                    raise FileNotFoundError(f"Background image not found: {image_path}")
                cache[(w, h)] = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
            return cache[(w, h)].copy()
        BACKGROUND_REGISTRY.add(name, _fn)

    @classmethod
    def get(cls, theme: str, w: int, h: int, t: float = 0.0) -> np.ndarray:
        if theme == "ww2_london_blitz":
            return BACKGROUND_REGISTRY.get(theme)(w, h, t)
        key = (theme, w, h)
        if key not in cls._static_cache:
            cls._static_cache[key] = BACKGROUND_REGISTRY.get(theme, "studio_clean")(w, h, 0.0)
        return cls._static_cache[key].copy()


@dataclass
class SpeechCue:
    text: str
    t0: float
    t1: float
    style: Optional[TextStyle] = None


@dataclass
class _ActionSeg:
    t0: float
    t1: float
    eval_fn: Callable[[float, float, RigPose], RigPose]
    blend_in: float = 0.14


class ActorHandle:
    """Fluent Timeline DSL controlling movement, posture, expressions, outfits & speech."""

    def __init__(self, scene: "Scene", character: Character, x: float = 400.0, y: Optional[float] = None,
                 facing: int = 1, scale: float = 1.0, name: Optional[str] = None):
        self.scene = scene
        self.character = character
        self.name = name or character.spec.name
        self.cur_t = 0.0
        self.cur_x = float(x)
        self.cur_y = float(y if y is not None else StageBackgrounds.ground_y(scene.background, scene.height))
        self.cur_facing = 1 if facing >= 0 else -1
        self.cur_scale = float(scale)
        self.cur_emotion: Optional[str] = None
        self.segments: List[_ActionSeg] = []
        self.speech_cues: List[SpeechCue] = []
        self.spec_events: List[Tuple[float, Callable[[Character], None]]] = []
        self._base_spec = copy.deepcopy(character.spec)
        self._last_pose = Motion.idle(0.0, facing=self.cur_facing)
        self._last_pose.x, self._last_pose.y, self._last_pose.scale = self.cur_x, self.cur_y, self.cur_scale

    def at(self, t: float) -> "ActorHandle":
        self.cur_t = float(t)
        return self

    def wait(self, dur: float) -> "ActorHandle":
        return self.idle(dur)

    def equip(self, **kwargs) -> "ActorHandle":
        t_snap = self.cur_t
        self.spec_events.append((t_snap, lambda ch, kw=dict(kwargs): ch.equip(**kw)))
        return self

    def set_aesthetic(self, aesthetic: str) -> "ActorHandle":
        t_snap = self.cur_t
        self.spec_events.append((t_snap, lambda ch, ae=aesthetic: ch.set_aesthetic(ae)))
        return self

    def _push(self, dur: float, fn: Callable[[float, float, RigPose], RigPose], blend: float = 0.14) -> "ActorHandle":
        t0, t1 = self.cur_t, self.cur_t + max(0.01, dur)
        self.segments.append(_ActionSeg(t0, t1, fn, blend_in=blend))
        self.cur_t = t1
        return self

    def idle(self, dur: float = 1.0, emotion: Optional[str] = None) -> "ActorHandle":
        emo, x0, y0, sc, fc = emotion or self.cur_emotion, self.cur_x, self.cur_y, self.cur_scale, self.cur_facing

        def _fn(t: float, u: float, prev: RigPose) -> RigPose:
            p = Motion.idle(t, facing=fc)
            if emo:
                p = Motion.react(emo, 1.0, fc, p)
            p.x, p.y, p.scale = x0, y0, sc
            return p
        return self._push(dur, _fn)

    def move_to(self, target_x: float, target_y: Optional[float] = None, dur: Optional[float] = None,
                speed: float = 155.0, gait: str = "walk", dust: bool = True) -> "ActorHandle":
        sx, sy = self.cur_x, self.cur_y
        tx, ty = float(target_x), float(target_y if target_y is not None else sy)
        dist = math.hypot(tx - sx, ty - sy)
        d = dur if dur is not None else max(0.25, dist / max(20.0, speed))
        fc = (1 if tx >= sx else -1) if abs(tx - sx) > 2.0 else self.cur_facing
        sc0, emo = self.cur_scale, self.cur_emotion
        stride_px = 95.0 if gait in ("run",) else 62.0
        if dust and dist > 20.0:
            n_puffs = max(2, int(dist / stride_px))
            for i in range(n_puffs):
                frac = (i + 0.3) / n_puffs
                self.scene.fx_events.append(FXEvent("dust", self.cur_t + d * frac, 0.40, lerp(sx, tx, frac), lerp(sy, ty, frac)))

        gfn = {"run": Motion.run, "march": Motion.march, "waddle": Motion.waddle,
               "sneak": Motion.sneak, "bounce": Motion.bounce}.get(gait, Motion.walk)

        def _fn(t: float, u: float, prev: RigPose) -> RigPose:
            cx, cy = lerp(sx, tx, u), lerp(sy, ty, u)
            if gait == "bounce":
                p = Motion.bounce(t, facing=fc)
            else:
                ph = Motion.stride_phase_for_distance(math.hypot(cx - sx, cy - sy), stride_px)
                p = gfn(t, facing=fc, phase=ph)
            if emo:
                p = Motion.react(emo, 1.0, fc, p)
            p.x, p.y, p.scale = cx, cy, sc0
            return p

        self.cur_x, self.cur_y, self.cur_facing = tx, ty, fc
        return self._push(d, _fn)

    def walk_to(self, target_x: float, target_y: Optional[float] = None, speed: float = 140.0, dur: Optional[float] = None) -> "ActorHandle":
        return self.move_to(target_x, target_y, dur=dur, speed=speed, gait="walk")

    def march_to(self, target_x: float, target_y: Optional[float] = None, speed: float = 145.0, dur: Optional[float] = None) -> "ActorHandle":
        return self.move_to(target_x, target_y, dur=dur, speed=speed, gait="march")

    def waddle_to(self, target_x: float, target_y: Optional[float] = None, speed: float = 125.0, dur: Optional[float] = None) -> "ActorHandle":
        return self.move_to(target_x, target_y, dur=dur, speed=speed, gait="waddle")

    def bounce_to(self, target_x: float, target_y: Optional[float] = None, speed: float = 150.0, dur: Optional[float] = None) -> "ActorHandle":
        return self.move_to(target_x, target_y, dur=dur, speed=speed, gait="bounce")

    def run_to(self, target_x: float, target_y: Optional[float] = None, speed: float = 260.0, dur: Optional[float] = None) -> "ActorHandle":
        return self.move_to(target_x, target_y, dur=dur, speed=speed, gait="run")

    def turn(self, target_facing: int, dur: float = 0.50) -> "ActorHandle":
        fc0, fc1, x0, y0, sc0 = self.cur_facing, (1 if target_facing >= 0 else -1), self.cur_x, self.cur_y, self.cur_scale

        def _fn(t: float, u: float, prev: RigPose) -> RigPose:
            p = Motion.turn_2_5d(RigPose(facing=fc0), u, fc1)
            p.x, p.y, p.scale = x0, y0, sc0
            return p
        self.cur_facing = fc1
        return self._push(dur, _fn, blend=0.08)

    def look_at(self, other: Union["ActorHandle", float], dur: float = 0.42) -> "ActorHandle":
        ox = other.cur_x if isinstance(other, ActorHandle) else float(other)
        return self.turn(1 if ox >= self.cur_x else -1, dur=dur)

    def jump(self, dur: float = 0.80, height: float = 105.0, to_x: Optional[float] = None) -> "ActorHandle":
        sx, tx, y0, sc0, fc = self.cur_x, (self.cur_x if to_x is None else float(to_x)), self.cur_y, self.cur_scale, self.cur_facing
        self.scene.fx_events.append(FXEvent("dust", self.cur_t + dur * 0.84, 0.42, tx, y0))

        def _fn(t: float, u: float, prev: RigPose) -> RigPose:
            p = Motion.jump(u, height=height, facing=fc)
            p.x, p.y, p.scale = lerp(sx, tx, u), y0, sc0
            return p
        self.cur_x = tx
        return self._push(dur, _fn, blend=0.08)

    def _action(self, dur: float, fn: Callable[[float, int], RigPose], emotion: Optional[str] = None) -> "ActorHandle":
        x0, y0, sc0, fc, emo = self.cur_x, self.cur_y, self.cur_scale, self.cur_facing, emotion or self.cur_emotion

        def _fn(t: float, u: float, prev: RigPose) -> RigPose:
            p = fn(t, fc)
            if emo:
                p = Motion.react(emo, 1.0, fc, p)
            p.x, p.y, p.scale = x0, y0, sc0
            return p
        return self._push(dur, _fn)

    def wave(self, dur: float = 1.1, hand: str = "L") -> "ActorHandle":
        return self._action(dur, lambda t, fc: Motion.wave(t, hand=hand, facing=fc))

    def salute(self, dur: float = 1.1) -> "ActorHandle":
        return self._action(dur, lambda t, fc: Motion.salute(t, facing=fc))

    def rage(self, dur: float = 1.3, text: Optional[str] = None) -> "ActorHandle":
        self.cur_emotion = "rage_rant"
        self.scene.fx_events.append(FXEvent("steam", self.cur_t, dur, self.cur_x, self.cur_y - 165 * self.cur_scale))
        if text:
            self.scene.fx_events.append(FXEvent("burst", self.cur_t, min(0.6, dur), self.cur_x + 55 * self.cur_facing, self.cur_y - 145 * self.cur_scale, text=text))
        return self._action(dur, lambda t, fc: Motion.rage_rant(t, facing=fc))

    def dance(self, dur: float = 1.5) -> "ActorHandle":
        return self._action(dur, lambda t, fc: Motion.dance(t, facing=fc))

    def cheer(self, dur: float = 1.2) -> "ActorHandle":
        return self._action(dur, lambda t, fc: Motion.cheer(t, facing=fc))

    def facepalm(self, dur: float = 1.2) -> "ActorHandle":
        return self._action(dur, lambda t, fc: Motion.facepalm(t, facing=fc))

    def shrug(self, dur: float = 1.1) -> "ActorHandle":
        return self._action(dur, lambda t, fc: Motion.shrug(t, facing=fc))

    def react(self, emotion: str, dur: float = 1.0, intensity: float = 1.0) -> "ActorHandle":
        self.cur_emotion = emotion
        if emotion == "love":
            self.scene.fx_events.append(FXEvent("hearts", self.cur_t, min(dur, 1.4), self.cur_x, self.cur_y - 155 * self.cur_scale))
        return self._action(dur, lambda t, fc: Motion.react(emotion, intensity, fc, Motion.idle(t, facing=fc)))

    def point_at(self, target: Union["ActorHandle", Pt], dur: float = 1.0, hand: str = "L") -> "ActorHandle":
        tx_y = (target.cur_x, target.cur_y - 95 * target.cur_scale) if isinstance(target, ActorHandle) else target
        x0, y0, sc0, fc, emo = self.cur_x, self.cur_y, self.cur_scale, self.cur_facing, self.cur_emotion

        def _fn(t: float, u: float, prev: RigPose) -> RigPose:
            p = Motion.idle(t, facing=fc)
            if emo:
                p = Motion.react(emo, 1.0, fc, p)
            p.x, p.y, p.scale = x0, y0, sc0
            return Motion.point_at(p, tx_y, hand=hand)
        return self._push(dur, _fn)

    def pose(self, custom_fn: Callable[[float, float], RigPose], dur: float = 1.0) -> "ActorHandle":
        x0, y0, sc0, fc = self.cur_x, self.cur_y, self.cur_scale, self.cur_facing

        def _fn(t: float, u: float, prev: RigPose) -> RigPose:
            p = custom_fn(t, u).copy()
            if p.x == 0.0 and p.y == 0.0:
                p.x, p.y, p.scale, p.facing = x0, y0, sc0, fc
            return p
        return self._push(dur, _fn)

    def say(self, text: str, dur: Optional[float] = None, emotion: Optional[str] = None,
            bubble_style: str = "speech", font: str = "comic", font_size: int = 22,
            text_color: Optional[ColorBGR] = None, bg_color: Optional[ColorBGR] = None) -> "ActorHandle":
        d = dur if dur is not None else clamp(0.8 + len(text) * 0.055, 1.0, 4.5)
        t0, t1 = self.cur_t, self.cur_t + d
        x0, y0, sc0, fc, emo = self.cur_x, self.cur_y, self.cur_scale, self.cur_facing, emotion or self.cur_emotion
        st = TextStyle(
            font=font, size=font_size,
            color=text_color or ((248, 250, 255) if bubble_style in ("caption", "banner") else (22, 22, 26)),
            bg_color=bg_color or ((30, 32, 42) if bubble_style in ("caption", "banner") else ((195, 245, 255) if bubble_style == "shout" else (252, 252, 254))),
            bubble_style=bubble_style,
        )
        self.speech_cues.append(SpeechCue(text, t0, t1, st))
        if bubble_style == "shout":
            self.scene.fx_events.append(FXEvent("burst", t0, 0.45, x0 + 48 * fc, y0 - 138 * sc0))

        def _fn(t: float, u: float, prev: RigPose) -> RigPose:
            p = Motion.rage_rant(t, fc) if emo == "rage_rant" else Motion.idle(t, facing=fc)
            if emo and emo != "rage_rant":
                p = Motion.react(emo, 1.0, fc, p)
            p = Motion.lipsync_text(p, text, t - t0, d, talk_gesture=True, preserve_expression=True)
            p.x, p.y, p.scale = x0, y0, sc0
            return p
        return self._push(d, _fn)

    def apply_spec_at(self, t: float) -> None:
        self.character.spec = copy.deepcopy(self._base_spec)
        for et, fn in sorted(self.spec_events, key=lambda x: x[0]):
            if et <= t + 1e-5:
                fn(self.character)

    def pose_at(self, t: float) -> RigPose:
        if not self.segments:
            return self._last_pose.copy()
        prev_pose = self._last_pose.copy()
        for seg in self.segments:
            if seg.t0 <= t <= seg.t1:
                u = clamp((t - seg.t0) / max(1e-5, seg.t1 - seg.t0), 0.0, 1.0)
                cur = seg.eval_fn(t, u, prev_pose)
                if seg.blend_in > 0.005 and (t - seg.t0) < seg.blend_in:
                    cur = prev_pose.lerp(cur, smoothstep((t - seg.t0) / seg.blend_in))
                return cur
            if t > seg.t1:
                prev_pose = seg.eval_fn(seg.t1, 1.0, prev_pose)
        return prev_pose

    def speech_at(self, t: float) -> Optional[SpeechCue]:
        for cue in self.speech_cues:
            if cue.t0 <= t <= cue.t1:
                return cue
        return None


@dataclass
class _ActorSlot:
    character: Character
    pose_fn: Callable[[float], RigPose]
    speech_fn: Optional[Callable[[float], Optional[Union[str, SpeechCue]]]] = None
    pre_eval: Optional[Callable[[float], None]] = None


@dataclass
class _TitleItem:
    text: str
    t0: float
    t1: float
    xy: Pt
    font: str
    size: int
    color: ColorBGR
    outline_color: ColorBGR
    outline_w: int
    bg_box: Optional[ColorBGR]


class Scene:
    def __init__(self, width: int = 1280, height: int = 720, background: str = "oversimplified_map",
                 world_light_dir: Pt = (-0.62, -0.78), ssaa: int = 2, duration: float = 5.0):
        self.width, self.height = width, height
        self.background, self.world_light_dir, self.ssaa = background, world_light_dir, ssaa
        self.duration = float(duration)
        self.actors: List[_ActorSlot] = []
        self.fx_events: List[FXEvent] = []
        self.titles: List[_TitleItem] = []
        self.camera = Camera2D(cx=width * 0.5, cy=height * 0.5, zoom=1.0)
        self.camera_fn: Optional[Callable[[float], Camera2D]] = None

    @classmethod
    def quick(cls, background: str = "oversimplified_map", duration: float = 5.0, width: int = 1280, height: int = 720, ssaa: int = 2) -> "Scene":
        return cls(width=width, height=height, background=background, ssaa=ssaa, duration=duration)

    def ground_y(self) -> float:
        return StageBackgrounds.ground_y(self.background, self.height)

    def actor(self, preset_or_char: Union[str, Character], x: float = 400.0, y: Optional[float] = None,
              facing: int = 1, scale: float = 1.0, aesthetic: Optional[str] = None,
              body_mode: Optional[str] = None, **costume_overrides) -> ActorHandle:
        if isinstance(preset_or_char, Character):
            ch = preset_or_char.copy()
            if aesthetic: ch.set_aesthetic(aesthetic)
            if body_mode: ch.set_body_mode(body_mode)
            if costume_overrides: ch.equip(**costume_overrides)
        else:
            ch = create_character(preset_or_char, aesthetic=aesthetic, body_mode=body_mode, **costume_overrides)
        ah = ActorHandle(self, ch, x=x, y=y, facing=facing, scale=scale)
        self.actors.append(_ActorSlot(ch, ah.pose_at, ah.speech_at, ah.apply_spec_at))
        return ah

    def add_actor(self, character: Character, pose_fn: Callable[[float], RigPose],
                  speech_fn: Optional[Callable[[float], Optional[str]]] = None) -> _ActorSlot:
        slot = _ActorSlot(character, pose_fn, speech_fn)
        self.actors.append(slot)
        return slot

    def add_title(self, text: str, t0: float = 0.0, t1: Optional[float] = None, xy: Optional[Pt] = None,
                  font: str = "bangers", size: int = 50, color: ColorBGR = (80, 232, 255),
                  outline_color: ColorBGR = (20, 20, 26), outline_w: int = 4, bg_box: Optional[ColorBGR] = None) -> "Scene":
        self.titles.append(_TitleItem(text, t0, t1 or self.duration, xy or (self.width * 0.5, 58.0),
                                      font, size, color, outline_color, outline_w, bg_box))
        return self

    def add_subtitle(self, text: str, t0: float, t1: float, font: str = "sans", size: int = 24) -> "Scene":
        self.titles.append(_TitleItem(text, t0, t1, (self.width * 0.5, self.height - 42.0),
                                      font, size, (250, 250, 252), (16, 16, 20), 2, (24, 24, 30)))
        return self

    def cam_follow(self, ah: ActorHandle, zoom: float = 1.20, offset_y: float = -70.0) -> "Scene":
        self.camera_fn = lambda t: Camera2D(ah.pose_at(t).x, ah.pose_at(t).y + offset_y, zoom)
        return self

    def cam_pan(self, x0: float, x1: float, t0: float = 0.0, t1: Optional[float] = None,
                zoom0: float = 1.0, zoom1: float = 1.0) -> "Scene":
        end = t1 or self.duration
        self.camera_fn = lambda t: Camera2D(
            lerp(x0, x1, Easing.ease_in_out(clamp((t - t0) / max(0.05, end - t0), 0.0, 1.0))),
            self.height * 0.5,
            lerp(zoom0, zoom1, Easing.ease_in_out(clamp((t - t0) / max(0.05, end - t0), 0.0, 1.0))),
        )
        return self

    def render_frame(self, t: float) -> np.ndarray:
        cam = self.camera_fn(t) if self.camera_fn else self.camera
        frame = StageBackgrounds.get(self.background, self.width, self.height, t)
        evaluated = []
        for slot in self.actors:
            if slot.pre_eval:
                slot.pre_eval(t)
            p = slot.pose_fn(t).copy()
            sx, sy, sc = cam.world_to_screen(p.x, p.y, self.width, self.height, t)
            sp = p.copy()
            sp.x, sp.y, sp.scale = sx, sy, p.scale * sc
            evaluated.append((p.y, slot, sp))
        evaluated.sort(key=lambda item: item[0])
        for _, slot, sp in evaluated:
            slot.character.draw_onto(frame, sp, ssaa=self.ssaa, world_light_dir=self.world_light_dir)
        if self.fx_events:
            FXSystem.render_events(frame, self.fx_events, cam, t)
        occupied: List[Tuple[int, int, int, int]] = []
        for _, slot, sp in evaluated:
            if slot.speech_fn:
                val = slot.speech_fn(t)
                if isinstance(val, SpeechCue):
                    draw_speech_bubble(frame, val.text, (sp.x, sp.y - 160.0 * sp.scale),
                                       offset_xy=(0.0, -82.0 * sp.scale), style=val.style, occupied_rects=occupied)
                elif isinstance(val, str) and val:
                    draw_speech_bubble(frame, val, (sp.x, sp.y - 160.0 * sp.scale),
                                       offset_xy=(0.0, -82.0 * sp.scale), occupied_rects=occupied)
        for ti in self.titles:
            if ti.t0 <= t <= ti.t1:
                draw_text_overlay(frame, ti.text, ti.xy, font=ti.font, size=ti.size,
                                  color=ti.color, outline_color=ti.outline_color, outline_w=ti.outline_w, bg_box=ti.bg_box)
        return frame


class VideoDirector:
    @staticmethod
    def render_mp4(scene: Scene, out_path: str, duration: Optional[float] = None, fps: int = 24) -> int:
        dur = duration if duration is not None else scene.duration
        n_frames = max(1, int(round(dur * fps)))
        vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (scene.width, scene.height))
        if not vw.isOpened():
            raise RuntimeError(f"Could not open VideoWriter for {out_path}")
        for i in range(n_frames):
            vw.write(scene.render_frame(i / fps))
        vw.release()
        return n_frames

    @staticmethod
    def render_gif(scene: Scene, out_path: str, duration: Optional[float] = None, fps: int = 16, scale: float = 0.5) -> int:
        if not HAS_IMAGEIO:
            raise RuntimeError("imageio required for GIF export")
        dur = duration if duration is not None else scene.duration
        n_frames = max(1, int(round(dur * fps)))
        w, h = max(16, int(scene.width * scale)), max(16, int(scene.height * scale))
        with imageio.get_writer(out_path, fps=fps, loop=0) as wtr:
            for i in range(n_frames):
                bgr = scene.render_frame(i / fps)
                if scale != 1.0:
                    bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
                wtr.append_data(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return n_frames

    @staticmethod
    def render_storyboard(scene: Scene, out_path: str, times: Sequence[float] = (0.4, 1.4, 2.4, 3.6), cols: int = 2) -> np.ndarray:
        panels = []
        for t in times:
            fr = cv2.resize(scene.render_frame(t), (640, 360), interpolation=cv2.INTER_AREA)
            cv2.putText(fr, f"t={t:.1f}s", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 4, cv2.LINE_AA)
            cv2.putText(fr, f"t={t:.1f}s", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
            panels.append(fr)
        rows = [np.hstack(panels[i:i + cols]) for i in range(0, len(panels), cols)]
        grid = np.vstack(rows)
        cv2.imwrite(out_path, grid)
        return grid


# =============================================================================
# 10. BUILT-IN HISTORICAL DEMO SUITE & VISUAL SHEETS
# =============================================================================

def _at(p: RigPose, x: float, y: float) -> RigPose:
    p.x, p.y = x, y
    return p


def render_era_lineup_sheet(out_path: str = "era_lineup.png", presets: Optional[Sequence[str]] = None) -> np.ndarray:
    plist = list(presets or PRESET_REGISTRY.names())
    cols = 5
    rows = math.ceil(len(plist) / cols)
    cw, ch = 260, 290
    sheet = np.full((rows * ch, cols * cw, 3), (242, 240, 236), dtype=np.uint8)
    for idx, pname in enumerate(plist):
        r, c = divmod(idx, cols)
        char = create_character(pname)
        pose = Motion.wave(0.15, facing=1) if char.spec.body.has_arms else Motion.bounce(0.15, facing=1)
        char.draw_onto(sheet, _at(pose, c * cw + cw * 0.5, r * ch + ch * 0.86), ssaa=2)
        cv2.putText(sheet, f"{idx+1}. {pname}", (c * cw + 10, r * ch + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (32, 32, 38), 2, cv2.LINE_AA)
    cv2.imwrite(out_path, sheet)
    return sheet


def render_aesthetics_matrix(out_path: str = "aesthetics_matrix.png") -> np.ndarray:
    """Renders WW2, Ancient Egypt, and Victorian Britain across all 6 aesthetics side-by-side."""
    chars = ["ww2_german_officer", "ww2_churchill", "ww2_dictator_ball", "egypt_pharaoh", "victorian_gentleman", "victorian_redcoat"]
    aesthetics = ["oversimplified", "cel_shaded", "sketch_doodle", "papercut", "poster", "countryball"]
    cw, ch = 230, 260
    sheet = np.full((len(chars) * ch, len(aesthetics) * cw, 3), (244, 242, 238), dtype=np.uint8)
    for ri, p_name in enumerate(chars):
        for ci, ae_name in enumerate(aesthetics):
            char = create_character(p_name, aesthetic=ae_name)
            pose = Motion.react("angry" if "dictator" in p_name else "smug", 1.0, 1, Motion.idle(0.2))
            char.draw_onto(sheet, _at(pose, ci * cw + cw * 0.5, ri * ch + ch * 0.86), ssaa=2)
            if ri == 0:
                cv2.putText(sheet, ae_name.upper(), (ci * cw + 18, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (28, 28, 34), 2, cv2.LINE_AA)
            cv2.putText(sheet, p_name, (ci * cw + 10, ri * ch + ch - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (70, 70, 78), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, sheet)
    return sheet


def build_skit_ww2() -> Scene:
    sc = Scene.quick("ww2_war_room", duration=4.4)
    sc.add_title("WW2: THE BRIEFING", 0.0, 2.0, font="bangers", size=48)
    hitler_ball = sc.actor("ww2_dictator_ball", x=220, facing=1)
    hitler_ball.waddle_to(380, speed=130).rage(1.2, text="NEIN!").say("MY GENERALS DID WHAT?!", dur=1.4, emotion="rage_rant", bubble_style="shout")

    ger_off = sc.actor("ww2_german_officer", x=560, facing=-1)
    ger_off.idle(1.2, emotion="nervous").say("Sir... winter is coming.", dur=1.4, emotion="nervous").facepalm(1.4)

    churchill = sc.actor("ww2_churchill", x=920, facing=-1)
    churchill.idle(1.6, emotion="smug").say("We shall fight on the beaches!", dur=1.6, emotion="proud").cheer(1.0)

    uk_ball = sc.actor("ww2_uk_countryball", x=1120, facing=-1)
    uk_ball.bounce_to(1040, speed=110).say("Jolly good show, old chap.", dur=1.6, emotion="smug")
    return sc


def build_skit_ancient_egypt() -> Scene:
    sc = Scene.quick("ancient_egypt", duration=4.2)
    sc.add_title("ANCIENT EGYPT", 0.0, 2.0, font="cinzel", size=48, color=(70, 225, 255))
    pharaoh = sc.actor("egypt_pharaoh", x=280, facing=1, aesthetic="cel_shaded")
    pharaoh.march_to(430, speed=120).say("Build me a giant triangle!", dur=1.5, emotion="proud", bubble_style="shout").point_at((820, 420), dur=1.2)

    cleopatra = sc.actor("egypt_cleopatra", x=760, facing=-1, aesthetic="oversimplified")
    cleopatra.idle(1.0, emotion="confused").say("A triangle? You mean a Pyramid?", dur=1.6, emotion="skeptical").wave(1.2)

    priest = sc.actor("egypt_anubis_priest", x=1040, facing=-1, aesthetic="papercut")
    priest.idle(1.8, emotion="shocked").say("The budget is ruined!", dur=1.5, emotion="terrified")
    return sc


def build_skit_victorian_british() -> Scene:
    sc = Scene.quick("victorian_london", duration=4.2)
    sc.add_title("VICTORIAN BRITAIN", 0.0, 2.0, font="playfair", size=46, color=(240, 244, 250))
    gent = sc.actor("victorian_gentleman", x=240, facing=1)
    gent.walk_to(420, speed=125).say("I say, is it 4 o'clock already?", dur=1.6, emotion="proud").turn(-1, 0.5).idle(1.0)

    redcoat = sc.actor("victorian_redcoat", x=680, facing=-1)
    redcoat.march_to(580, speed=130).salute(1.0).say("For Queen and Empire, sir!", dur=1.5, emotion="determined")

    uk_ball = sc.actor("victorian_uk_ball", x=980, facing=-1)
    uk_ball.bounce_to(860, speed=120).say("Splendid! Fetch the tea!", dur=1.6, emotion="happy")
    return sc


if __name__ == "__main__":
    out_dir = "chronotoon_outputs"
    os.makedirs(out_dir, exist_ok=True)
    print("Rendering Era Lineup Sheet...")
    render_era_lineup_sheet(os.path.join(out_dir, "era_lineup.png"))

    print("Rendering Aesthetics Matrix...")
    render_aesthetics_matrix(os.path.join(out_dir, "aesthetics_matrix.png"))

    for name, scn in [
        ("ww2", build_skit_ww2()),
        ("egypt", build_skit_ancient_egypt()),
        ("victorian", build_skit_victorian_british()),
    ]:
        print(f"Rendering Storyboard & MP4 for '{name}'...")
        VideoDirector.render_storyboard(scn, os.path.join(out_dir, f"storyboard_{name}.png"))
        VideoDirector.render_mp4(scn, os.path.join(out_dir, f"skit_{name}.mp4"))

    print(f"All ChronoToon outputs successfully generated in {out_dir}/")