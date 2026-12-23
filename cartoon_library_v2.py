"""
cartoon_library.py (ToonForge v3.0) - Pro OpenCV Vector/Cel 2D Character Animation Library
===========================================================================================
Studio-grade, DRY, decoupled 2D character rigging, 2x SSAA cel-shading with default
cast & contact shadows, true 2.5D volume-preserving turnarounds, lovable big-headed
proportions, continuous morphable facial expressions, co-articulated lip-sync, 25+ styles,
fluent CharacterBuilder, FontManager (Google Fonts + custom outlines), StageBackgrounds,
Particle/Comic FX, and a Layered Fluent Timeline DSL.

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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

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


# =============================================================================
# 1. MATH, EASING, COLOR & GEOMETRY HELPERS
# =============================================================================

def clamp(v: float, lo: float, hi: float) -> float: return lo if v < lo else (hi if v > hi else v)
def lerp(a: float, b: float, t: float) -> float: return a + (b - a) * t
def lerp_pt(a: Pt, b: Pt, t: float) -> Pt: return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
def smoothstep(t: float) -> float: t = clamp(t, 0.0, 1.0); return t * t * (3.0 - 2.0 * t)


class Easing:
    @staticmethod
    def linear(t: float) -> float: return clamp(t, 0.0, 1.0)
    @staticmethod
    def ease_in(t: float) -> float: t = clamp(t, 0.0, 1.0); return t * t * t
    @staticmethod
    def ease_out(t: float) -> float: u = 1.0 - clamp(t, 0.0, 1.0); return 1.0 - u * u * u
    @staticmethod
    def ease_in_out(t: float) -> float:
        t = clamp(t, 0.0, 1.0)
        return 4.0 * t * t * t if t < 0.5 else 1.0 - pow(-2.0 * t + 2.0, 3) / 2.0
    @staticmethod
    def overshoot(t: float, s: float = 1.70158) -> float:
        t = clamp(t, 0.0, 1.0) - 1.0; return t * t * ((s + 1.0) * t + s) + 1.0
    @staticmethod
    def bounce_out(t: float) -> float:
        t = clamp(t, 0.0, 1.0)
        if t < 1.0 / 2.75: return 7.5625 * t * t
        if t < 2.0 / 2.75: t -= 1.5 / 2.75; return 7.5625 * t * t + 0.75
        if t < 2.5 / 2.75: t -= 2.25 / 2.75; return 7.5625 * t * t + 0.9375
        t -= 2.625 / 2.75; return 7.5625 * t * t + 0.984375


def hex_bgr(h: str) -> ColorBGR:
    s = h.lstrip("#"); return (int(s[4:6], 16), int(s[2:4], 16), int(s[0:2], 16))


def bgr_rgb(c: ColorBGR) -> Tuple[int, int, int]: return (int(c[2]), int(c[1]), int(c[0]))


def shade_bgr(c: ColorBGR, factor: float) -> ColorBGR:
    b, g, r = c
    if factor >= 0:
        f = clamp(factor, 0.0, 1.0); return (int(b + (255 - b) * f), int(g + (255 - g) * f), int(r + (255 - r) * f))
    f = clamp(1.0 + factor, 0.0, 1.0); return (int(b * f), int(g * f), int(r * f))


def mix_bgr(c1: ColorBGR, c2: ColorBGR, t: float) -> ColorBGR:
    t = clamp(t, 0.0, 1.0)
    return (int(round(lerp(c1[0], c2[0], t))), int(round(lerp(c1[1], c2[1], t))), int(round(lerp(c1[2], c2[2], t))))


def cel_shadow_bgr(c: ColorBGR, strength: float = 0.24) -> ColorBGR:
    """Hue-shifted studio cel shadow (rich cool plum-indigo tint instead of muddy gray)."""
    b, g, r = c; s = clamp(strength, 0.0, 0.85); f = 1.0 - s
    return (int(clamp(b * (f + 0.08 * s) + 18.0 * s, 0, 255)), int(clamp(g * (f - 0.04 * s), 0, 255)), int(clamp(r * (f - 0.01 * s), 0, 255)))


def cel_highlight_bgr(c: ColorBGR, strength: float = 0.18) -> ColorBGR:
    return mix_bgr(c, (236, 248, 255), clamp(strength, 0.0, 0.85))


def rot_pt(pt: Pt, origin: Pt, deg: float) -> Pt:
    rad = math.radians(deg); c, s = math.cos(rad), math.sin(rad)
    dx, dy = pt[0] - origin[0], pt[1] - origin[1]
    return (origin[0] + dx * c - dy * s, origin[1] + dx * s + dy * c)


def dist_pt(a: Pt, b: Pt) -> float: return math.hypot(b[0] - a[0], b[1] - a[1])


def subdivide_chaikin(pts: Sequence[Pt], closed: bool = True, iterations: int = 1) -> List[Pt]:
    cur = list(pts)
    if len(cur) < 3 or iterations <= 0: return cur
    for _ in range(iterations):
        nxt: List[Pt] = [] if closed else [cur[0]]; n = len(cur)
        for i in range(n if closed else n - 1):
            a, b = cur[i], cur[(i + 1) % n]
            nxt.append((lerp(a[0], b[0], 0.25), lerp(a[1], b[1], 0.25)))
            nxt.append((lerp(a[0], b[0], 0.75), lerp(a[1], b[1], 0.75)))
        if not closed: nxt.append(cur[-1])
        cur = nxt
    return cur


def bezier_quad_pts(p0: Pt, p1: Pt, p2: Pt, steps: int = 14) -> List[Pt]:
    return [(u * u * p0[0] + 2.0 * u * t * p1[0] + t * t * p2[0], u * u * p0[1] + 2.0 * u * t * p1[1] + t * t * p2[1])
            for i in range(steps + 1) for t in (i / steps,) for u in (1.0 - t,)]


def solve_2bone_ik(root: Pt, target: Pt, l1: float, l2: float, bend_dir: int = 1) -> Tuple[Pt, Pt]:
    dx, dy = target[0] - root[0], target[1] - root[1]; d = math.hypot(dx, dy)
    min_d, max_d = max(2.0, abs(l1 - l2) + 1.5), max(4.0, (l1 + l2) * 0.996)
    if d < 1e-5: dx, dy, d = 0.0, min_d, min_d
    elif d > max_d or d < min_d:
        sc = (max_d if d > max_d else min_d) / d; dx, dy, d = dx * sc, dy * sc, d * sc
    ja = math.atan2(dy, dx) + bend_dir * math.acos(clamp((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d), -1.0, 1.0))
    return (root[0] + math.cos(ja) * l1, root[1] + math.sin(ja) * l1), (root[0] + dx, root[1] + dy)


def build_limb_ribbon(p0: Pt, p1: Pt, p2: Pt, r0: float, r1: float, r2: float,
                      curve_blend: float = 0.45, steps_seg: int = 9, cap_steps: int = 5) -> List[Pt]:
    if curve_blend <= 0.02:
        cl = [(lerp(p0[0], p1[0], i / steps_seg), lerp(p0[1], p1[1], i / steps_seg)) for i in range(steps_seg)] + \
             [(lerp(p1[0], p2[0], i / steps_seg), lerp(p1[1], p2[1], i / steps_seg)) for i in range(steps_seg + 1)]
        rads = [lerp(r0, r1, i / steps_seg) for i in range(steps_seg)] + [lerp(r1, r2, i / steps_seg) for i in range(steps_seg + 1)]
    else:
        ce = (2.0 * p1[0] - 0.5 * (p0[0] + p2[0]), 2.0 * p1[1] - 0.5 * (p0[1] + p2[1])); tot = steps_seg * 2
        cl = bezier_quad_pts(p0, (lerp(p1[0], ce[0], curve_blend), lerp(p1[1], ce[1], curve_blend)), p2, steps=tot)
        rads = [lerp(r0, r1, (i / tot) * 2.0) if i <= steps_seg else lerp(r1, r2, ((i / tot) - 0.5) * 2.0) for i in range(tot + 1)]
    n = len(cl); left, right, norms = [], [], []
    for i in range(n):
        dx = (cl[1][0] - cl[0][0]) if i == 0 else ((cl[-1][0] - cl[-2][0]) if i == n - 1 else (cl[i + 1][0] - cl[i - 1][0]))
        dy = (cl[1][1] - cl[0][1]) if i == 0 else ((cl[-1][1] - cl[-2][1]) if i == n - 1 else (cl[i + 1][1] - cl[i - 1][1]))
        ln = math.hypot(dx, dy); nx, ny = (1.0, 0.0) if ln < 1e-6 else (-dy / ln, dx / ln)
        norms.append((nx, ny)); r = rads[i]
        left.append((cl[i][0] + nx * r, cl[i][1] + ny * r)); right.append((cl[i][0] - nx * r, cl[i][1] - ny * r))
    ae, as_ = math.atan2(norms[-1][1], norms[-1][0]), math.atan2(-norms[0][1], -norms[0][0])
    ecap = [(cl[-1][0] + math.cos(ae - math.pi * k / cap_steps) * rads[-1], cl[-1][1] + math.sin(ae - math.pi * k / cap_steps) * rads[-1]) for k in range(1, cap_steps)]
    scap = [(cl[0][0] + math.cos(as_ - math.pi * k / cap_steps) * rads[0], cl[0][1] + math.sin(as_ - math.pi * k / cap_steps) * rads[0]) for k in range(1, cap_steps)]
    return left + ecap + list(reversed(right)) + scap


# =============================================================================
# 2. TYPOGRAPHY, GOOGLE FONTS DOWNLOADER & RICH TEXT / BUBBLE ENGINE
# =============================================================================

@dataclass
class TextStyle:
    font: str = "comic"; size: int = 22; color: ColorBGR = (22, 22, 26); bg_color: ColorBGR = (252, 252, 254)
    border_color: ColorBGR = (24, 24, 28); border_w: int = 3; outline_color: Optional[ColorBGR] = None
    outline_w: int = 0; shadow: bool = True; bubble_style: str = "speech"; padding: int = 16
    line_spacing: float = 1.24; align: str = "left"


class FontManager:
    CACHE_DIR = os.path.expanduser("~/.cache/toonforge/fonts")
    _font_cache: Dict[Tuple[str, int], Any] = {}; _path_cache: Dict[str, Optional[str]] = {}; _failed_downloads: set = set()
    GOOGLE_ALIASES = {"bangers": "Bangers", "comic": "Comic Neue", "comic_neue": "Comic Neue", "fredoka": "Fredoka",
                      "luckiest": "Luckiest Guy", "luckiest_guy": "Luckiest Guy", "bungee": "Bungee", "marker": "Permanent Marker",
                      "permanent_marker": "Permanent Marker", "pixel": "Press Start 2P", "press_start": "Press Start 2P",
                      "hand": "Patrick Hand", "patrick_hand": "Patrick Hand", "oswald": "Oswald", "montserrat": "Montserrat",
                      "roboto": "Roboto", "nunito": "Nunito", "playfair": "Playfair Display"}
    LOCAL_FALLBACKS = {
        "comic": ("/usr/share/fonts/opentype/tlwg/Loma-Bold.otf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                  "/System/Library/Fonts/Supplemental/Comic Sans MS Bold.ttf", "C:/Windows/Fonts/comicbd.ttf"),
        "display": ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf", "/System/Library/Fonts/Helvetica.ttc", "C:/Windows/Fonts/impact.ttf"),
        "serif": ("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf", "C:/Windows/Fonts/georgiab.ttf"),
        "mono": ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf", "C:/Windows/Fonts/courbd.ttf"),
        "sans": ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                 "/System/Library/Fonts/Helvetica.ttc", "C:/Windows/Fonts/arialbd.ttf"),
    }

    @classmethod
    def _cached_file(cls, family: str) -> Optional[str]:
        slug = re.sub(r"[^a-z0-9]+", "_", family.lower()).strip("_")
        for ext in (".ttf", ".otf"):
            p = os.path.join(cls.CACHE_DIR, slug + ext)
            if os.path.exists(p) and os.path.getsize(p) > 2048: return p
        return None

    @classmethod
    def download_google_font(cls, family: str, timeout: float = 3.0) -> Optional[str]:
        fam = cls.GOOGLE_ALIASES.get(family.lower().strip(), family.strip())
        cached = cls._cached_file(fam)
        if cached: return cached
        if fam in cls._failed_downloads: return None
        try:
            os.makedirs(cls.CACHE_DIR, exist_ok=True); q = fam.replace(" ", "+")
            for suffix in (":wght@700", ""):
                try:
                    with urllib.request.urlopen(urllib.request.Request(f"https://fonts.googleapis.com/css2?family={q}{suffix}", headers={"User-Agent": "Mozilla/4.0"}), timeout=timeout) as resp:
                        m = re.search(r"url\((https://[^)]+\.(?:ttf|otf))\)", resp.read().decode("utf-8", errors="ignore"))
                    if m:
                        u = m.group(1); dst = os.path.join(cls.CACHE_DIR, re.sub(r"[^a-z0-9]+", "_", fam.lower()).strip("_") + (".otf" if u.lower().endswith(".otf") else ".ttf"))
                        with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/4.0"}), timeout=timeout) as fr: data = fr.read()
                        if len(data) > 2048:
                            with open(dst, "wb") as out: out.write(data)
                            cls._path_cache[family.lower()] = dst; return dst
                except Exception: continue
        except Exception: pass
        cls._failed_downloads.add(fam); return None

    @classmethod
    def resolve_path(cls, font_spec: str = "comic", allow_download: bool = True) -> Optional[str]:
        key = (font_spec or "sans").strip()
        if os.path.exists(key): return key
        kl = key.lower()
        if kl in cls._path_cache: return cls._path_cache[kl]
        fam = cls.GOOGLE_ALIASES.get(kl, key)
        cached = cls._cached_file(fam)
        if cached: cls._path_cache[kl] = cached; return cached
        if allow_download and (kl in cls.GOOGLE_ALIASES or (" " in key and not key.endswith((".ttf", ".otf")))):
            dl = cls.download_google_font(fam)
            if dl: cls._path_cache[kl] = dl; return dl
        cat = "comic" if kl in ("comic", "comic_neue", "hand", "patrick_hand", "fredoka", "loma") else (
            "display" if kl in ("bangers", "luckiest", "luckiest_guy", "bungee", "marker", "permanent_marker", "display", "impact") else (
                "serif" if kl in ("serif", "playfair") else ("mono" if kl in ("mono", "pixel", "press_start") else "sans")))
        for p in cls.LOCAL_FALLBACKS.get(cat, ()) + cls.LOCAL_FALLBACKS["sans"]:
            if os.path.exists(p): cls._path_cache[kl] = p; return p
        try:
            import matplotlib; mp = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans-Bold.ttf")
            if os.path.exists(mp): cls._path_cache[kl] = mp; return mp
        except Exception: pass
        cls._path_cache[kl] = None; return None

    @classmethod
    def get_font(cls, font_spec: str = "sans", size: int = 22, allow_download: bool = True):
        if not HAS_PIL: return None
        sz = max(8, int(size)); key = (font_spec.lower(), sz)
        if key in cls._font_cache: return cls._font_cache[key]
        path = cls.resolve_path(font_spec, allow_download=allow_download)
        if path:
            try: fnt = ImageFont.truetype(path, sz); cls._font_cache[key] = fnt; return fnt
            except Exception: pass
        fnt = ImageFont.load_default(); cls._font_cache[key] = fnt; return fnt

    @classmethod
    def measure_lines(cls, text: str, font_spec: str, size: int, max_width_px: int = 380, line_spacing: float = 1.24) -> Tuple[List[str], int, int, int]:
        fnt = cls.get_font(font_spec, size); dr = ImageDraw.Draw(Image.new("RGB", (8, 8))) if HAS_PIL else None
        def tw(s: str) -> int:
            if not s: return 0
            if dr and fnt: bb = dr.textbbox((0, 0), s, font=fnt); return int(bb[2] - bb[0])
            return int(len(s) * size * 0.62)
        lines: List[str] = []
        for para in text.splitlines() or [""]:
            cur = ""
            for w in para.split():
                cand = f"{cur} {w}".strip()
                if not cur or tw(cand) <= max_width_px: cur = cand
                else: lines.append(cur); cur = w
            if cur: lines.append(cur)
        if not lines: lines = [text]
        lh = int(math.ceil(size * line_spacing))
        if dr and fnt: bb0 = dr.textbbox((0, 0), "Ag", font=fnt); lh = max(lh, int((bb0[3] - bb0[1]) * line_spacing) + 2)
        return lines, max(tw(ln) for ln in lines), lh * len(lines), lh


def _get_pil_font(size: int, font: str = "sans"): return FontManager.get_font(font, size)


def _draw_pil_lines(frame_bgr: np.ndarray, x0: int, y0: int, x1: int, y1: int, lines: List[str], line_h: int, st: TextStyle) -> None:
    if not HAS_PIL:
        for i, line in enumerate(lines):
            cv2.putText(frame_bgr, line, (x0 + st.padding, y0 + st.padding + int(st.size * 0.85) + i * line_h),
                        cv2.FONT_HERSHEY_SIMPLEX, st.size / 28.0, st.color, max(2, st.size // 12), cv2.LINE_AA)
        return
    fnt = FontManager.get_font(st.font, st.size)
    pil_im = Image.fromarray(cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil_im); frgb = bgr_rgb(st.color); srgb = bgr_rgb(st.outline_color) if st.outline_color else None
    iw = max(1, (x1 - x0) - 2 * st.padding); yc = st.padding
    for line in lines:
        bb = dr.textbbox((0, 0), line, font=fnt); lw = bb[2] - bb[0]
        lx = st.padding + ((iw - lw) // 2 if st.align == "center" else ((iw - lw) if st.align == "right" else 0)) - bb[0]
        if st.outline_w > 0 and srgb: dr.text((lx, yc), line, font=fnt, fill=frgb, stroke_width=st.outline_w, stroke_fill=srgb)
        else: dr.text((lx, yc), line, font=fnt, fill=frgb)
        yc += line_h
    frame_bgr[y0:y1, x0:x1] = cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR)


def _draw_rounded_rect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, r: int,
                       fill: ColorBGR, border: Optional[ColorBGR], bw: int, dashed: bool = False) -> None:
    r = max(2, min(r, (x1 - x0) // 2, (y1 - y0) // 2))
    pts = [[int(round(cx + math.cos(math.radians(lerp(a0, a1, k / 6.0))) * r)),
            int(round(cy + math.sin(math.radians(lerp(a0, a1, k / 6.0))) * r))]
           for cx, cy, a0, a1 in [(x0 + r, y0 + r, 180, 270), (x1 - r, y0 + r, 270, 360), (x1 - r, y1 - r, 0, 90), (x0 + r, y1 - r, 90, 180)]
           for k in range(7)]
    arr = np.array(pts, np.int32); cv2.fillPoly(img, [arr], fill, cv2.LINE_AA)
    if border and bw > 0:
        if not dashed: cv2.polylines(img, [arr], True, border, bw, cv2.LINE_AA)
        else:
            for i in range(0, len(pts), 2): cv2.line(img, tuple(pts[i]), tuple(pts[(i + 1) % len(pts)]), border, bw, cv2.LINE_AA)


def compute_bubble_rect(frame_shape: Tuple[int, ...], text: str, target_xy: Pt, offset_xy: Pt = (0.0, -95.0),
                        font_size: int = 22, font: str = "comic", max_width_px: int = 380, padding: int = 16,
                        occupied_rects: Optional[List[Tuple[int, int, int, int]]] = None) -> Tuple[int, int, int, int, List[str], int]:
    lines, tw, th, lh = FontManager.measure_lines(text, font, font_size, max_width_px=max_width_px)
    bw, bh = max(96, tw + padding * 2 + 8), max(46, th + padding * 2); H, W = frame_shape[:2]
    bx = clamp(target_xy[0] + offset_xy[0], bw * 0.5 + 14, W - bw * 0.5 - 14)
    by = clamp(target_xy[1] + offset_xy[1], bh * 0.5 + 14, H - bh * 0.5 - 24)
    if occupied_rects:
        for _ in range(6):
            x0, y0, x1, y1 = int(bx - bw * 0.5), int(by - bh * 0.5), int(bx + bw * 0.5), int(by + bh * 0.5)
            hit = False
            for ox0, oy0, ox1, oy1 in occupied_rects:
                if x0 < ox1 + 8 and x1 + 8 > ox0 and y0 < oy1 + 8 and y1 + 8 > oy0:
                    by = max(bh * 0.5 + 12, oy0 - bh * 0.5 - 12); hit = True; break
            if not hit: break
    x0, y0 = max(4, int(bx - bw * 0.5)), max(4, int(by - bh * 0.5))
    x1, y1 = min(W - 4, x0 + bw), min(H - 4, y0 + bh)
    return max(4, x1 - bw), max(4, y1 - bh), x1, y1, lines, lh


def draw_speech_bubble(
    frame_bgr: np.ndarray, text: str, target_xy: Pt, offset_xy: Pt = (0.0, -95.0),
    font_size: int = 22, max_chars_line: int = 24, thought: bool = False, font: str = "comic",
    style: Optional[TextStyle] = None, bubble_style: Optional[str] = None,
    text_color: Optional[ColorBGR] = None, bg_color: Optional[ColorBGR] = None,
    border_color: Optional[ColorBGR] = None, outline_color: Optional[ColorBGR] = None,
    outline_w: int = 0, occupied_rects: Optional[List[Tuple[int, int, int, int]]] = None,
) -> Optional[Tuple[int, int, int, int]]:
    if not text.strip(): return None
    bs = bubble_style or (style.bubble_style if style else ("thought" if thought else "speech"))
    st = copy.copy(style) if style else TextStyle(
        font=font, size=font_size,
        color=text_color or ((248, 250, 255) if bs in ("caption", "neon") else (22, 22, 26)),
        bg_color=bg_color or ((28, 26, 36) if bs in ("caption", "neon") else ((195, 245, 255) if bs == "shout" else (252, 252, 254))),
        border_color=border_color or ((255, 215, 70) if bs == "neon" else (24, 24, 28)),
        outline_color=outline_color, outline_w=outline_w, bubble_style=bs)
    x0, y0, x1, y1, lines, lh = compute_bubble_rect(frame_bgr.shape, text, target_xy, offset_xy, st.size, st.font,
                                                    max(180, int(max_chars_line * st.size * 0.72)), st.padding, occupied_rects)
    H, W = frame_bgr.shape[:2]; bx, by = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    if st.shadow:
        sx0, sy0, sx1, sy1 = max(0, x0 + 5), max(0, y0 + 5), min(W, x1 + 5), min(H, y1 + 5)
        if sx1 > sx0 and sy1 > sy0:
            sh = frame_bgr[sy0:sy1, sx0:sx1]; sh[:] = (sh.astype(np.uint16) * 3 // 4).astype(np.uint8)
    if bs == "thought":
        for tu, rad in ((0.35, 8), (0.58, 5)):
            ct = (int(lerp(bx, target_xy[0], tu)), y1 + (14 if rad == 8 else 28))
            cv2.circle(frame_bgr, ct, rad, st.bg_color, -1, cv2.LINE_AA); cv2.circle(frame_bgr, ct, rad, st.border_color, 2, cv2.LINE_AA)
        _draw_rounded_rect(frame_bgr, x0, y0, x1, y1, 22, st.bg_color, st.border_color, st.border_w)
    elif bs == "shout":
        rx, ry = (x1 - x0) * 0.5 + 14, (y1 - y0) * 0.5 + 14
        sarr = np.array([[int(round(bx + math.cos(i * math.pi / 12) * rx * (1.16 if i % 2 == 0 else 0.90))),
                          int(round(by + math.sin(i * math.pi / 12) * ry * (1.16 if i % 2 == 0 else 0.90)))] for i in range(24)], np.int32)
        cv2.fillPoly(frame_bgr, [sarr], st.bg_color, cv2.LINE_AA); cv2.polylines(frame_bgr, [sarr], True, st.border_color, st.border_w, cv2.LINE_AA)
        tail = np.array([[int(bx - 10), y1], [int(bx + 10), y1], [int(clamp(target_xy[0], x0 + 10, x1 - 10)), int(clamp(target_xy[1], y1 + 14, H - 6))]], np.int32)
        cv2.fillPoly(frame_bgr, [tail], st.bg_color, cv2.LINE_AA); cv2.polylines(frame_bgr, [tail], True, st.border_color, st.border_w, cv2.LINE_AA)
    elif bs == "caption":
        _draw_rounded_rect(frame_bgr, x0, y0, x1, y1, 8, st.bg_color, st.border_color, 2)
    else:
        tail = np.array([[int(bx - 11), y1 - 3], [int(bx + 11), y1 - 3], [int(clamp(target_xy[0], x0 + 16, x1 - 16)), int(clamp(target_xy[1], y1 + 12, H - 6))]], np.int32)
        cv2.fillPoly(frame_bgr, [tail], st.bg_color, cv2.LINE_AA); cv2.polylines(frame_bgr, [tail], True, st.border_color, st.border_w, cv2.LINE_AA)
        _draw_rounded_rect(frame_bgr, x0, y0, x1, y1, 16, st.bg_color, st.border_color, st.border_w, dashed=(bs == "whisper"))
    _draw_pil_lines(frame_bgr, x0, y0, x1, y1, lines, lh, st)
    rect = (x0, y0, x1, y1)
    if occupied_rects is not None: occupied_rects.append(rect)
    return rect


def draw_text_overlay(frame_bgr: np.ndarray, text: str, xy: Pt, font: str = "bangers", size: int = 44,
                      color: ColorBGR = (255, 255, 255), outline_color: ColorBGR = (18, 18, 24),
                      outline_w: int = 4, align: str = "center", bg_box: Optional[ColorBGR] = None, max_width_px: int = 1100) -> None:
    if not text.strip(): return
    lines, tw, th, lh = FontManager.measure_lines(text, font, size, max_width_px=max_width_px)
    H, W = frame_bgr.shape[:2]; pad = 12; bw, bh = tw + pad * 2 + 8, th + pad * 2
    x0 = int(clamp(xy[0] - (bw * 0.5 if align == "center" else (bw if align == "right" else 0)), 4, max(4, W - bw - 4)))
    y0 = int(clamp(xy[1] - bh * 0.5, 4, max(4, H - bh - 4))); x1, y1 = min(W - 4, x0 + bw), min(H - 4, y0 + bh)
    if bg_box is not None:
        ov = frame_bgr[y0:y1, x0:x1].copy(); _draw_rounded_rect(ov, 0, 0, x1 - x0, y1 - y0, 10, bg_box, None, 0)
        cv2.addWeighted(ov, 0.72, frame_bgr[y0:y1, x0:x1], 0.28, 0, frame_bgr[y0:y1, x0:x1])
    _draw_pil_lines(frame_bgr, x0, y0, x1, y1, lines, lh, TextStyle(font=font, size=size, color=color, outline_color=outline_color, outline_w=outline_w, padding=pad, align=align))


# =============================================================================
# 3. PARENT-CLASS DEFAULT STUDIO SHADOWS & UNIFIED 2X SSAA CEL PAINTER
# =============================================================================

@dataclass
class ShadingStyle:
    """Studio cel-shading defaults inherited by every CharacterConfig & CharacterBuilder."""
    outline_mode: str = "tapered"    # "clean","tapered","sketch","pixel","cutout","inkblot"
    outline_w: float = 2.4
    ink_color: ColorBGR = (32, 24, 28)
    shade_strength: float = 0.24
    rim_strength: float = 0.18
    shadow_depth: float = 11.5
    rim_depth: float = 2.8
    light_dir: Pt = (-0.62, -0.78)
    paper_shadow: bool = False
    sketch_jitter: float = 0.0
    auto_ink_tint: bool = True
    cast_shadows: bool = True        # Chin-to-neck, hat-to-forehead, back-limb & eyelid shadows
    ground_shadow: bool = True       # Two-layer ambient + tight contact ground shadow
    eye_gloss: bool = True           # Upper-sclera cast shadow, limbal ring, dual specular sparkles
    ambient_blush: float = 0.22      # Subtle warm cheek vitality


class Painter:
    """2x SSAA RGBA Studio Cel Painter with tapered ink, AA cel shadows, and pixel-clipped eyes/mouths."""

    def __init__(self, width: int, height: int, origin_x: float, origin_y: float, scale: float = 1.0,
                 ssaa: int = 2, shading: Optional[ShadingStyle] = None, anchor_bottom_px: Optional[float] = None):
        self.out_w, self.out_h = max(4, int(width)), max(4, int(height))
        self.ssaa = max(1, int(ssaa)); self.w, self.h = self.out_w * self.ssaa, self.out_h * self.ssaa
        self.anchor_bottom_px = (self.out_h * 0.14) if anchor_bottom_px is None else float(anchor_bottom_px)
        self.origin_x, self.origin_y, self.scale = float(origin_x), float(origin_y), float(scale) * self.ssaa
        self.shading = shading or ShadingStyle()
        self.buf = np.zeros((self.h, self.w, 4), dtype=np.uint8)

    def to_px_f(self, pt: Pt) -> Pt:
        return ((pt[0] - self.origin_x) * self.scale + self.w * 0.5,
                (pt[1] - self.origin_y) * self.scale + self.h - self.anchor_bottom_px * self.ssaa)

    def to_arr(self, pts: Sequence[Pt]) -> np.ndarray:
        arr = np.empty((len(pts), 2), dtype=np.int32)
        cx, cy = self.w * 0.5, self.h - self.anchor_bottom_px * self.ssaa; ox, oy, sc = self.origin_x, self.origin_y, self.scale
        for i, (px, py) in enumerate(pts):
            arr[i, 0] = int(round((px - ox) * sc + cx)); arr[i, 1] = int(round((py - oy) * sc + cy))
        return arr

    def _ow(self, ow: Optional[float]) -> int:
        v = self.shading.outline_w if ow is None else ow
        return 0 if v <= 0.01 else max(1, int(round(v * self.scale)))

    def _ink(self, fill: ColorBGR, oc: Optional[ColorBGR]) -> ColorBGR:
        if oc is not None: return oc
        return mix_bgr(self.shading.ink_color, shade_bgr(fill, -0.78), 0.36) if self.shading.auto_ink_tint else self.shading.ink_color

    @staticmethod
    def _blend_mask(roi: np.ndarray, mask: np.ndarray, rgb: ColorBGR, alpha: int) -> None:
        a = (mask.astype(np.float32) / 255.0) * (alpha / 255.0); da = roi[:, :, 3].astype(np.float32) / 255.0
        oa = a + da * (1.0 - a); safe = np.maximum(oa, 1e-5)
        out = (np.array(rgb, np.float32)[None, None, :] * a[:, :, None] + roi[:, :, :3].astype(np.float32) * (da * (1.0 - a))[:, :, None]) / safe[:, :, None]
        roi[:, :, :3] = np.clip(out, 0, 255).astype(np.uint8); roi[:, :, 3] = np.clip(oa * 255.0, 0, 255).astype(np.uint8)

    @staticmethod
    def _composite_rgba(dst_roi: np.ndarray, src_rgba: np.ndarray) -> None:
        sa, da = src_rgba[:, :, 3].astype(np.float32) / 255.0, dst_roi[:, :, 3].astype(np.float32) / 255.0
        oa = sa + da * (1.0 - sa); safe = np.maximum(oa, 1e-5)
        out = (src_rgba[:, :, :3].astype(np.float32) * sa[:, :, None] + dst_roi[:, :, :3].astype(np.float32) * (da * (1.0 - sa))[:, :, None]) / safe[:, :, None]
        dst_roi[:, :, :3] = np.clip(out, 0, 255).astype(np.uint8); dst_roi[:, :, 3] = np.clip(oa * 255.0, 0, 255).astype(np.uint8)

    def _paper_shadow(self, arr: np.ndarray, offset: Pt = (3.0, 4.0), alpha: int = 58) -> None:
        sh = arr + np.array([[int(round(offset[0] * self.scale)), int(round(offset[1] * self.scale))]], dtype=np.int32)
        x0, y0 = max(0, int(sh[:, 0].min()) - 4), max(0, int(sh[:, 1].min()) - 4)
        x1, y1 = min(self.w, int(sh[:, 0].max()) + 5), min(self.h, int(sh[:, 1].max()) + 5)
        if x1 <= x0 or y1 <= y0: return
        m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.fillPoly(m, [sh - np.array([[x0, y0]], dtype=np.int32)], 255, cv2.LINE_AA)
        k = max(3, int(round(3 * self.scale)) | 1)
        self._blend_mask(self.buf[y0:y1, x0:x1], cv2.GaussianBlur(m, (k, k), 0), (16, 12, 22), alpha)

    @staticmethod
    def _shift_edge_alpha(mask: np.ndarray, sx: int, sy: int) -> Optional[np.ndarray]:
        h, w = mask.shape
        if abs(sx) >= w or abs(sy) >= h or (sx == 0 and sy == 0): return None
        shf = np.zeros_like(mask); cw, ch = w - abs(sx), h - abs(sy)
        if cw <= 0 or ch <= 0: return None
        shf[max(0, sy):max(0, sy) + ch, max(0, sx):max(0, sx) + cw] = mask[max(0, -sy):max(0, -sy) + ch, max(0, -sx):max(0, -sx) + cw]
        return (mask.astype(np.float32) / 255.0) * (1.0 - shf.astype(np.float32) / 255.0)

    def _cel_shade_roi(self, roi: np.ndarray, mask: np.ndarray, fill: ColorBGR, sh_str: float, rm_str: float, sd: float, rd: float) -> None:
        lx, ly = self.shading.light_dir; sh_a = None
        if sh_str > 0.005 and sd > 0.1:
            sh_a = self._shift_edge_alpha(mask, int(round(lx * sd * self.scale)), int(round(ly * sd * self.scale)))
            if sh_a is not None:
                sb = cel_shadow_bgr(fill, sh_str); nz = sh_a > 0.02
                if nz.any():
                    a = sh_a[nz, None]; roi[nz, :3] = np.clip(roi[nz, :3].astype(np.float32) * (1.0 - a) + np.array(sb, np.float32)[None, :] * a, 0, 255).astype(np.uint8)
        if rm_str > 0.005 and rd > 0.1:
            rm_a = self._shift_edge_alpha(mask, int(round(-lx * rd * self.scale)), int(round(-ly * rd * self.scale)))
            if rm_a is not None:
                if sh_a is not None: rm_a = rm_a * np.clip(1.0 - sh_a * 2.0, 0.0, 1.0)
                rb = cel_highlight_bgr(fill, rm_str); nz = rm_a > 0.02
                if nz.any():
                    a = rm_a[nz, None]; roi[nz, :3] = np.clip(roi[nz, :3].astype(np.float32) * (1.0 - a) + np.array(rb, np.float32)[None, :] * a, 0, 255).astype(np.uint8)

    def _paint_shape_roi(self, x0: int, y0: int, x1: int, y1: int, draw_fn: Callable[[np.ndarray, Any, Tuple[int, int]], None],
                         fill: ColorBGR, outline_color: Optional[ColorBGR], outline_w: Optional[float],
                         shade: Optional[float], rim: Optional[float], shadow_depth: Optional[float], rim_depth: Optional[float], alpha: int) -> None:
        if x1 <= x0 or y1 <= y0: return
        mode = self.shading.outline_mode; lt = cv2.LINE_8 if mode == "pixel" else cv2.LINE_AA
        roi = self.buf[y0:y1, x0:x1]; ow = self._ow(outline_w); ink = self._ink(fill, outline_color)
        sh = self.shading.shade_strength if shade is None else shade; rm = self.shading.rim_strength if rim is None else rim
        sd = self.shading.shadow_depth if shadow_depth is None else shadow_depth; rd = self.shading.rim_depth if rim_depth is None else rim_depth
        if alpha >= 254:
            if ow > 0 and mode == "tapered":
                lx, ly = self.shading.light_dir
                draw_fn(roi, ((*ink, 255), max(1, int(round(ow * 1.15))), lt), (int(round(-lx * max(1.0, ow * 0.28))), int(round(-ly * max(1.0, ow * 0.28)))))
            draw_fn(roi, ((*fill, 255), -1, lt), (0, 0))
            if sh > 0.005 or rm > 0.005:
                m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8); draw_fn(m, (255, -1, lt), (0, 0))
                self._cel_shade_roi(roi, m, fill, sh, rm, sd, rd)
        else:
            m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8); draw_fn(m, (255, -1, lt), (0, 0)); self._blend_mask(roi, m, fill, alpha)
        if ow > 0:
            draw_fn(roi, ((*ink, 255), max(1, int(round(ow * (0.90 if mode == "tapered" else (1.14 if mode == "inkblot" else 1.0))))), lt), (0, 0))

    def fill_shaded_poly(self, pts: Sequence[Pt], fill: ColorBGR, outline_color: Optional[ColorBGR] = None, outline_w: Optional[float] = None,
                         shade: Optional[float] = None, rim: Optional[float] = None, shadow_depth: Optional[float] = None,
                         rim_depth: Optional[float] = None, paper_shadow: Optional[bool] = None, alpha: int = 255, seed: int = 11) -> None:
        if len(pts) < 3: return
        if self.shading.sketch_jitter > 0.01:
            rng = random.Random(seed); j = self.shading.sketch_jitter
            pts = [(p[0] + rng.uniform(-j, j), p[1] + rng.uniform(-j, j)) for p in pts]
        arr = self.to_arr(pts); pad = self._ow(outline_w) + 8
        x0, y0 = max(0, int(arr[:, 0].min()) - pad), max(0, int(arr[:, 1].min()) - pad)
        x1, y1 = min(self.w, int(arr[:, 0].max()) + pad + 1), min(self.h, int(arr[:, 1].max()) + pad + 1)
        if x1 <= x0 or y1 <= y0: return
        if self.shading.paper_shadow if paper_shadow is None else paper_shadow: self._paper_shadow(arr)
        larr = arr - np.array([[x0, y0]], dtype=np.int32)
        def _draw(dst: np.ndarray, spec: Tuple[Any, int, int], off: Tuple[int, int]) -> None:
            col, thick, lt = spec; p_arr = larr if off == (0, 0) else (larr + np.array([[off[0], off[1]]], dtype=np.int32))
            cv2.fillPoly(dst, [p_arr], col, lt) if thick < 0 else cv2.polylines(dst, [p_arr], True, col, thick, lt)
        self._paint_shape_roi(x0, y0, x1, y1, _draw, fill, outline_color, outline_w, shade, rim, shadow_depth, rim_depth, alpha)

    def fill_shaded_ellipse(self, center: Pt, axes: Tuple[float, float], angle_deg: float, fill: ColorBGR,
                            outline_color: Optional[ColorBGR] = None, outline_w: Optional[float] = None,
                            shade: Optional[float] = None, rim: Optional[float] = None, shadow_depth: Optional[float] = None,
                            rim_depth: Optional[float] = None, paper_shadow: Optional[bool] = None, alpha: int = 255) -> None:
        rx, ry = max(0.5, axes[0] * self.scale), max(0.5, axes[1] * self.scale); cx_f, cy_f = self.to_px_f(center)
        cx, cy = int(round(cx_f)), int(round(cy_f)); ax, ay = max(1, int(round(rx))), max(1, int(round(ry)))
        pad = max(ax, ay) + self._ow(outline_w) + 8
        x0, y0, x1, y1 = max(0, cx - pad), max(0, cy - pad), min(self.w, cx + pad + 1), min(self.h, cy + pad + 1)
        if x1 <= x0 or y1 <= y0: return
        if self.shading.paper_shadow if paper_shadow is None else paper_shadow:
            ra = math.radians(angle_deg); ca, sa = math.cos(ra), math.sin(ra)
            self._paper_shadow(self.to_arr([(center[0] + math.cos(k * math.pi / 9) * axes[0] * ca - math.sin(k * math.pi / 9) * axes[1] * sa,
                                             center[1] + math.cos(k * math.pi / 9) * axes[0] * sa + math.sin(k * math.pi / 9) * axes[1] * ca) for k in range(18)]))
        lcx, lcy = cx - x0, cy - y0
        def _draw(dst: np.ndarray, spec: Tuple[Any, int, int], off: Tuple[int, int]) -> None:
            cv2.ellipse(dst, (lcx + off[0], lcy + off[1]), (ax, ay), angle_deg, 0, 360, spec[0], spec[1], spec[2])
        self._paint_shape_roi(x0, y0, x1, y1, _draw, fill, outline_color, outline_w, shade, rim, shadow_depth, rim_depth, alpha)

    def fill_shaded_circle(self, center: Pt, radius: float, fill: ColorBGR, **kw) -> None:
        self.fill_shaded_ellipse(center, (radius, radius), 0.0, fill, **kw)

    def draw_stroke(self, pts: Sequence[Pt], color: Optional[ColorBGR] = None, thickness: float = 2.2, closed: bool = False, alpha: int = 255) -> None:
        if len(pts) < 2: return
        c = self.shading.ink_color if color is None else color; th = max(1, int(round(thickness * self.scale))); arr = self.to_arr(pts)
        lt = cv2.LINE_8 if self.shading.outline_mode == "pixel" else cv2.LINE_AA
        if alpha >= 254: cv2.polylines(self.buf, [arr], closed, (*c, 255), th, lt)
        else:
            pad = th + 4; x0, y0 = max(0, int(arr[:, 0].min()) - pad), max(0, int(arr[:, 1].min()) - pad)
            x1, y1 = min(self.w, int(arr[:, 0].max()) + pad + 1), min(self.h, int(arr[:, 1].max()) + pad + 1)
            if x1 <= x0 or y1 <= y0: return
            m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8); cv2.polylines(m, [arr - np.array([[x0, y0]], dtype=np.int32)], closed, 255, th, lt)
            self._blend_mask(self.buf[y0:y1, x0:x1], m, c, alpha)

    def draw_limb_ribbon(self, p0: Pt, p1: Pt, p2: Pt, r0: float, r1: float, r2: float, fill: ColorBGR,
                         curve_blend: float = 0.45, outline_w: Optional[float] = None, outline_color: Optional[ColorBGR] = None,
                         shade: Optional[float] = None, rim: Optional[float] = None, joint_crease: bool = True) -> None:
        self.fill_shaded_poly(build_limb_ribbon(p0, p1, p2, r0, r1, r2, curve_blend=curve_blend), fill,
                              outline_color=outline_color, outline_w=outline_w, shade=shade, rim=rim, shadow_depth=5.5, rim_depth=2.0)
        if joint_crease and r1 >= 4.0 and self.shading.outline_mode != "pixel":
            v1, v2 = (p0[0] - p1[0], p0[1] - p1[1]), (p2[0] - p1[0], p2[1] - p1[1]); l1, l2 = math.hypot(*v1), math.hypot(*v2)
            if l1 > 2 and l2 > 2 and (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2) > -0.82:
                bis = (v1[0] / l1 + v2[0] / l2, v1[1] / l1 + v2[1] / l2); bl = math.hypot(*bis)
                if bl > 0.1:
                    bx, by = bis[0] / bl, bis[1] / bl
                    self.draw_stroke([(p1[0] + bx * r1 * 0.85, p1[1] + by * r1 * 0.85), (p1[0] + bx * r1 * 0.25, p1[1] + by * r1 * 0.25)],
                                     self._ink(fill, outline_color), 1.3, alpha=165)

    def draw_voxel_prism(self, front_quad: Sequence[Pt], side_offset: Pt, front_color: ColorBGR, outline_w: float = 1.6, pixel_grid: int = 4) -> None:
        tl, tr, br, bl = front_quad; dx, dy = side_offset; ink = self._ink(front_color, None)
        flat = dict(outline_color=ink, outline_w=outline_w, shade=0.0, rim=0.0, paper_shadow=False)
        if abs(dx) > 0.8:
            sq = [tl, (tl[0] + dx, tl[1] + dy), (bl[0] + dx, bl[1] + dy), bl] if dx < 0 else [tr, (tr[0] + dx, tr[1] + dy), (br[0] + dx, br[1] + dy), br]
            tq = [(tl[0] + dx, tl[1] + dy), (tr[0] + dx, tr[1] + dy), tr, tl]
            self.fill_shaded_poly(sq, shade_bgr(front_color, -0.26), **flat)
            if abs(dy) > 0.8: self.fill_shaded_poly(tq, shade_bgr(front_color, 0.14), **flat)
        self.fill_shaded_poly(front_quad, front_color, **flat)
        if pixel_grid >= 2:
            rng = random.Random(int(front_color[0] * 7 + front_color[1] * 13 + front_color[2]))
            for ri in range(pixel_grid):
                for ci in range(pixel_grid):
                    if rng.random() < 0.36:
                        u0, u1, v0, v1 = ci / pixel_grid, (ci + 1) / pixel_grid, ri / pixel_grid, (ri + 1) / pixel_grid
                        blp = lambda u, v: (lerp(lerp(tl[0], tr[0], u), lerp(bl[0], br[0], u), v), lerp(lerp(tl[1], tr[1], u), lerp(bl[1], br[1], u), v))
                        self.fill_shaded_poly([blp(u0, v0), blp(u1, v0), blp(u1, v1), blp(u0, v1)],
                                              shade_bgr(front_color, rng.choice([-0.08, -0.05, 0.06])), outline_w=0.0, shade=0.0, rim=0.0, paper_shadow=False)
            if outline_w > 0: self.draw_stroke(list(front_quad) + [front_quad[0]], ink, outline_w)

    def draw_ground_shadow(self, cx: float, cy: float, rx: float, ry: float, alpha: int = 86) -> None:
        if not self.shading.ground_shadow: return
        px, py = self.to_px_f((cx, cy)); irx, iry = max(2, int(round(rx * self.scale))), max(1, int(round(ry * self.scale)))
        pad = 10; x0, y0 = max(0, int(round(px)) - irx - pad), max(0, int(round(py)) - iry - pad)
        x1, y1 = min(self.w, int(round(px)) + irx + pad + 1), min(self.h, int(round(py)) + iry + pad + 1)
        if x1 <= x0 or y1 <= y0: return
        lcx, lcy = int(round(px)) - x0, int(round(py)) - y0
        m_out = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8); cv2.ellipse(m_out, (lcx, lcy), (irx, iry), 0.0, 0, 360, 255, -1, cv2.LINE_AA)
        k = max(3, int(round(4.5 * self.scale)) | 1)
        self._blend_mask(self.buf[y0:y1, x0:x1], cv2.GaussianBlur(m_out, (k, k), 0), (18, 16, 26), int(alpha * 0.62))
        m_core = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8); cv2.ellipse(m_core, (lcx, lcy), (max(1, int(irx * 0.66)), max(1, int(iry * 0.56))), 0.0, 0, 360, 255, -1, cv2.LINE_AA)
        self._blend_mask(self.buf[y0:y1, x0:x1], m_core, (16, 14, 24), int(alpha * 0.65))

    def draw_eye_unit(self, center: Pt, ew: float, eh: float, angle_deg: float, look_off: Pt, iris_col: ColorBGR,
                      iris_ratio: float, pupil_ratio: float, top_lid_frac: float, bot_lid_frac: float, lid_col: ColorBGR,
                      ink_col: ColorBGR, brow_tilt: float = 0.0, outline_w: float = 1.8, heavy_lash: bool = False,
                      dual_gloss: bool = True, flat_sclera: bool = False) -> None:
        sc = self.scale; cx_f, cy_f = self.to_px_f(center); cx, cy = int(round(cx_f)), int(round(cy_f))
        ax, ay = max(2, int(round(ew * sc))), max(2, int(round(eh * sc)))
        pad = max(ax, ay) + max(4, int(round(outline_w * sc))) + 6
        x0, y0, x1, y1 = max(0, cx - pad), max(0, cy - pad), min(self.w, cx + pad + 1), min(self.h, cy + pad + 1)
        if x1 <= x0 or y1 <= y0: return
        rw, rh = x1 - x0, y1 - y0; lcx, lcy = cx - x0, cy - y0
        scl_m = np.zeros((rh, rw), dtype=np.uint8); cv2.ellipse(scl_m, (lcx, lcy), (ax, ay), angle_deg, 0, 360, 255, -1, cv2.LINE_AA)
        rgb = np.full((rh, rw, 3), (249, 250, 253), dtype=np.uint8)
        if self.shading.eye_gloss and not flat_sclera:
            cv2.ellipse(rgb, (lcx, lcy - int(round(ay * 0.72))), (int(ax * 1.15), int(ay * 0.44)), angle_deg, 0, 360, (226, 224, 232), -1, cv2.LINE_AA)
        px, py = int(round(lcx + look_off[0] * sc)), int(round(lcy + look_off[1] * sc)); mr = min(ew, eh) * sc
        if iris_ratio > 0.05:
            ir = max(2, int(round(mr * iris_ratio)))
            irx, iry = max(2, int(round(ir * (0.90 if heavy_lash else 0.96)))), max(2, int(round(ir * (1.08 if heavy_lash else 1.00))))
            cv2.ellipse(rgb, (px, py), (irx, iry), 0, 0, 360, shade_bgr(iris_col, -0.42), -1, cv2.LINE_AA)
            cv2.ellipse(rgb, (px, py), (max(1, int(irx * 0.88)), max(1, int(iry * 0.88))), 0, 0, 360, iris_col, -1, cv2.LINE_AA)
            if self.shading.eye_gloss and not flat_sclera:
                cv2.ellipse(rgb, (px, py + int(iry * 0.36)), (max(1, int(irx * 0.62)), max(1, int(iry * 0.32))), 0, 0, 360, cel_highlight_bgr(iris_col, 0.48), -1, cv2.LINE_AA)
            pr = max(1, int(round(ir * pupil_ratio)))
        else: pr = max(2, int(round(mr * pupil_ratio)))
        cv2.circle(rgb, (px, py), pr, (22, 18, 24), -1, cv2.LINE_AA)
        if dual_gloss and not flat_sclera:
            g1 = max(1, int(round(max(1.4 * sc, pr * 0.40))))
            cv2.circle(rgb, (px - int(round(pr * 0.36)), py - int(round(pr * 0.38))), g1, (255, 255, 255), -1, cv2.LINE_AA)
            if pr >= 4 * sc:
                cv2.circle(rgb, (px + int(round(pr * 0.34)), py + int(round(pr * 0.30))), max(1, int(round(max(1.0 * sc, pr * 0.18)))), (255, 255, 255), -1, cv2.LINE_AA)
        ow_px = max(1, int(round(outline_w * sc)))
        if top_lid_frac > 0.02:
            ly_t = lcy - ay + top_lid_frac * (2.0 * ay); tp_ = brow_tilt * ay * 0.22
            seam = np.array([[0, int(round(ly_t - tp_))], [lcx, int(round(ly_t - ay * 0.06))], [rw, int(round(ly_t + tp_))]], np.int32)
            cv2.fillPoly(rgb, [np.vstack([[[0, 0], [rw, 0]], seam[::-1]])], lid_col, cv2.LINE_AA)
            cv2.polylines(rgb, [seam], False, ink_col, max(1, int(round(ow_px * 1.05))), cv2.LINE_AA)
        if bot_lid_frac > 0.02:
            ly_b = lcy + ay - bot_lid_frac * (1.25 * ay); arch = max(1.0, bot_lid_frac * ay * 0.28)
            seam_b = np.array([[0, int(round(ly_b + arch * 0.5))], [lcx, int(round(ly_b - arch))], [rw, int(round(ly_b + arch * 0.5))]], np.int32)
            cv2.fillPoly(rgb, [np.vstack([seam_b, [[rw, rh], [0, rh]]])], lid_col, cv2.LINE_AA)
            cv2.polylines(rgb, [seam_b], False, ink_col, max(1, int(round(ow_px * 0.85))), cv2.LINE_AA)
        loc = np.dstack([rgb, scl_m]); self._composite_rgba(self.buf[y0:y1, x0:x1], loc)
        if outline_w > 0.05: cv2.ellipse(self.buf[y0:y1, x0:x1], (lcx, lcy), (ax, ay), angle_deg, 0, 360, (*ink_col, 255), ow_px, cv2.LINE_AA)
        if heavy_lash:
            lash = np.array([[lcx - int(ax * 1.04), lcy - int(ay * 0.28)], [lcx, lcy - int(ay * 1.02)], [lcx + int(ax * 1.04), lcy - int(ay * 0.32)]], np.int32)
            cv2.polylines(self.buf[y0:y1, x0:x1], [lash], False, (*ink_col, 255), max(2, int(round(ow_px * 1.85))), cv2.LINE_AA)

    def draw_mouth_cavity(self, cav_pts: Sequence[Pt], teeth_top: float, teeth_bot: float, tongue: float,
                          ink_col: ColorBGR, outline_w: float = 2.1, buck_tooth: bool = False,
                          cavity_col: ColorBGR = (42, 22, 66), tongue_col: ColorBGR = (138, 122, 238)) -> None:
        arr = self.to_arr(cav_pts); pad = self._ow(outline_w) + 6
        x0, y0 = max(0, int(arr[:, 0].min()) - pad), max(0, int(arr[:, 1].min()) - pad)
        x1, y1 = min(self.w, int(arr[:, 0].max()) + pad + 1), min(self.h, int(arr[:, 1].max()) + pad + 1)
        if x1 <= x0 or y1 <= y0: return
        rw, rh = x1 - x0, y1 - y0; larr = arr - np.array([[x0, y0]], dtype=np.int32)
        mask = np.zeros((rh, rw), dtype=np.uint8); cv2.fillPoly(mask, [larr], 255, cv2.LINE_AA)
        rgb = np.full((rh, rw, 3), cavity_col, dtype=np.uint8)
        mx0, my0, mx1, my1 = int(larr[:, 0].min()), int(larr[:, 1].min()), int(larr[:, 0].max()), int(larr[:, 1].max())
        mw, mh, mcx = max(4, mx1 - mx0), max(4, my1 - my0), (mx0 + mx1) // 2
        if buck_tooth:
            btw, bth = max(3, int(mw * 0.22)), max(3, int(mh * 0.34))
            cv2.rectangle(rgb, (mcx - btw, my0 - 1), (mcx + btw, my0 + bth), (248, 249, 253), -1)
            cv2.line(rgb, (mcx, my0), (mcx, my0 + bth), ink_col, max(1, int(round(self.scale))), cv2.LINE_AA)
            cv2.rectangle(rgb, (mcx - btw, my0 - 1), (mcx + btw, my0 + bth), ink_col, max(1, int(round(self.scale))))
        elif teeth_top > 0.12:
            th = max(2, int(round(mh * 0.30 * clamp(teeth_top, 0.0, 1.0))))
            cv2.ellipse(rgb, (mcx, my0 + th // 3), (max(2, int(mw * 0.46)), max(2, th)), 0, 0, 180, (248, 249, 253), -1, cv2.LINE_AA)
            cv2.ellipse(rgb, (mcx, my0 + th // 3), (max(2, int(mw * 0.46)), max(2, th)), 0, 0, 180, (210, 212, 224), max(1, int(self.scale)), cv2.LINE_AA)
        if teeth_bot > 0.15 and mh > 10:
            bh = max(2, int(round(mh * 0.24 * clamp(teeth_bot, 0.0, 1.0))))
            cv2.ellipse(rgb, (mcx, my1 - bh // 4), (max(2, int(mw * 0.40)), max(2, bh)), 0, 180, 360, (244, 245, 250), -1, cv2.LINE_AA)
        if tongue > 0.12 and mh > 7:
            th_, tw_ = max(2, int(round(mh * 0.36 * clamp(tongue, 0.0, 1.0)))), max(2, int(round(mw * 0.30))); ty = my1 - max(1, th_ // 4)
            cv2.ellipse(rgb, (mcx - tw_ // 3, ty), (tw_, th_), 0, 0, 360, tongue_col, -1, cv2.LINE_AA)
            cv2.ellipse(rgb, (mcx + tw_ // 3, ty), (tw_, th_), 0, 0, 360, tongue_col, -1, cv2.LINE_AA)
            cv2.ellipse(rgb, (mcx, ty - th_ // 3), (max(1, tw_ // 2), max(1, th_ // 3)), 0, 0, 360, cel_highlight_bgr(tongue_col, 0.30), -1, cv2.LINE_AA)
        loc = np.dstack([rgb, mask]); self._composite_rgba(self.buf[y0:y1, x0:x1], loc)
        cv2.polylines(self.buf[y0:y1, x0:x1], [larr], True, (*ink_col, 255), self._ow(outline_w), cv2.LINE_AA)

    def downsample(self) -> np.ndarray:
        return self.buf if self.ssaa == 1 else cv2.resize(self.buf, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA)


def composite_rgba_onto_bgr(dst_bgr: np.ndarray, sprite_rgba: np.ndarray, dst_x: int, dst_y: int) -> None:
    H, W = dst_bgr.shape[:2]; sh, sw = sprite_rgba.shape[:2]
    x0, y0, x1, y1 = max(0, dst_x), max(0, dst_y), min(W, dst_x + sw), min(H, dst_y + sh)
    if x1 <= x0 or y1 <= y0: return
    src = sprite_rgba[y0 - dst_y:y1 - dst_y, x0 - dst_x:x1 - dst_x]; a_ch = src[:, :, 3]; nz_y = np.any(a_ch > 0, axis=1)
    if not nz_y.any(): return
    nz_x = np.any(a_ch > 0, axis=0)
    ry0, ry1 = int(np.argmax(nz_y)), len(nz_y) - int(np.argmax(nz_y[::-1]))
    rx0, rx1 = int(np.argmax(nz_x)), len(nz_x) - int(np.argmax(nz_x[::-1]))
    sc = src[ry0:ry1, rx0:rx1]; sa = sc[:, :, 3]; roi = dst_bgr[y0 + ry0:y0 + ry1, x0 + rx0:x0 + rx1]
    op = (sa == 255)
    if op.any(): roi[op] = sc[op, :3]
    semi = (sa > 0) & (~op)
    if semi.any():
        a = sa[semi, None].astype(np.uint16)
        roi[semi] = ((sc[semi, :3].astype(np.uint16) * a + roi[semi].astype(np.uint16) * (255 - a) + 127) // 255).astype(np.uint8)


# =============================================================================
# 4. UNIFIED RIG POSE, MORPHABLE FACE, LOVABLE PROPORTIONS & 2.5D SKELETON
# =============================================================================

PHONEME_PARAMS: Dict[str, Tuple[float, float, float, bool, bool, bool, bool]] = {
    "rest": (0.00, 0.95, 0.12, False, False, False, False),
    "neutral": (0.00, 0.95, 0.14, False, False, False, False),
    "smile": (0.04, 1.14, 0.68, False, False, False, False),
    "grin": (0.46, 1.26, 0.88, True, True, False, False),
    "smug": (0.02, 1.05, 0.50, False, False, False, False),
    "sad": (0.04, 0.90, -0.78, False, False, False, False),
    "cry": (0.62, 1.05, -0.85, True, False, True, False),
    "shock": (0.86, 0.72, -0.08, False, False, True, True),
    "o_pog": (0.76, 0.62, 0.00, False, False, False, True),
    "angry": (0.40, 1.12, -0.60, True, True, False, False),
    "scream": (0.98, 1.18, -0.45, True, True, True, False),
    "pout": (0.04, 0.66, -0.44, False, False, False, False),
    "tongue": (0.56, 1.05, 0.58, True, False, True, False),
    "blep": (0.28, 0.85, 0.45, False, False, True, False),
    "whistle": (0.30, 0.36, 0.00, False, False, False, True),
    "A": (0.78, 1.08, 0.20, True, False, True, False),
    "E": (0.42, 1.24, 0.35, True, True, False, False),
    "I": (0.30, 1.16, 0.40, True, True, False, False),
    "O": (0.68, 0.56, 0.00, False, False, True, True),
    "U": (0.38, 0.42, 0.00, False, False, False, True),
    "M": (0.00, 0.92, 0.02, False, False, False, False),
    "F": (0.18, 1.05, 0.05, True, False, False, False),
    "L": (0.45, 0.95, 0.15, True, False, True, False),
    "S": (0.20, 1.12, 0.20, True, True, False, False),
}


@dataclass
class LimbPose:
    upper_angle: float = 0.0; lower_angle: float = 0.0; end_angle: float = 0.0
    hand_pose: str = "open"; ik_target: Optional[Pt] = None

    def copy(self) -> "LimbPose": return LimbPose(self.upper_angle, self.lower_angle, self.end_angle, self.hand_pose, self.ik_target)
    def lerp(self, o: "LimbPose", t: float) -> "LimbPose":
        ik = o.ik_target if t >= 0.5 else self.ik_target
        if self.ik_target is not None and o.ik_target is not None:
            ik = (lerp(self.ik_target[0], o.ik_target[0], t), lerp(self.ik_target[1], o.ik_target[1], t))
        return LimbPose(lerp(self.upper_angle, o.upper_angle, t), lerp(self.lower_angle, o.lower_angle, t),
                        lerp(self.end_angle, o.end_angle, t), o.hand_pose if t >= 0.5 else self.hand_pose, ik)


@dataclass
class FaceState:
    eye_open_L: float = 1.0; eye_open_R: float = 1.0; squint_L: float = 0.0; squint_R: float = 0.0
    brow_L: float = 0.0; brow_R: float = 0.0; brow_tilt_L: float = 0.0; brow_tilt_R: float = 0.0
    look_x: float = 0.0; look_y: float = 0.0; pupil_scale: float = 1.0; eye_fx: str = "normal"
    mouth_preset: str = "neutral"; mouth_open: float = 0.0; mouth_smile: float = 0.15
    mouth_width: float = 1.0; mouth_skew: float = 0.0; blush: float = 0.0; tears: float = 0.0
    sweat_drop: float = 0.0; anger_vein: float = 0.0; mustache_wiggle: float = 0.0; fangs: bool = False
    mouth_round: float = 0.0; teeth_top: float = 0.0; teeth_bot: float = 0.0; tongue: float = 0.0

    def copy(self) -> "FaceState": return copy.copy(self)

    def reset(self, preserve_blink: bool = False) -> "FaceState":
        fresh = FaceState()
        if preserve_blink:
            if self.eye_open_L < 0.95: fresh.eye_open_L = self.eye_open_L
            if self.eye_open_R < 0.95: fresh.eye_open_R = self.eye_open_R
        return fresh

    @classmethod
    def with_emotion(cls, emotion: str, intensity: float = 1.0) -> "FaceState":
        return ProceduralMotion.react(emotion, intensity=intensity).face

    def resolve_mouth(self) -> Tuple[float, float, float, float, float, float, float]:
        if self.mouth_preset == "__morph__":
            return (clamp(self.mouth_open, 0.0, 1.0), clamp(self.mouth_width, 0.30, 1.60),
                    clamp(self.mouth_smile, -1.0, 1.0), clamp(self.teeth_top, 0.0, 1.0),
                    clamp(self.teeth_bot, 0.0, 1.0), clamp(self.tongue, 0.0, 1.0), clamp(self.mouth_round, 0.0, 1.0))
        po, pw, ps, tt, bt, stng, ro = PHONEME_PARAMS.get(self.mouth_preset, PHONEME_PARAMS["neutral"])
        op = clamp(max(po, self.mouth_open) if self.mouth_preset in ("neutral", "rest")
                   else lerp(po, self.mouth_open, 0.45 if self.mouth_open > 0.0 else 0.0), 0.0, 1.0)
        sm = clamp(self.mouth_smile if self.mouth_preset in ("neutral", "rest") else lerp(ps, self.mouth_smile, 0.32), -1.0, 1.0)
        return (op, clamp(pw * self.mouth_width, 0.30, 1.60), sm, max(float(tt), self.teeth_top),
                max(float(bt), self.teeth_bot), max(float(stng), self.tongue), max(float(ro), self.mouth_round))

    def lerp(self, o: "FaceState", t: float) -> "FaceState":
        if t <= 0.001: return self.copy()
        if t >= 0.999: return o.copy()
        am, bm, same_p = self.resolve_mouth(), o.resolve_mouth(), (self.mouth_preset == o.mouth_preset)
        eoL, eoR = lerp(self.eye_open_L, o.eye_open_L, t), lerp(self.eye_open_R, o.eye_open_R, t)
        if self.eye_fx != o.eye_fx:
            gate = clamp(abs(t - 0.5) * 4.4, 0.06, 1.0); eoL, eoR = min(eoL, gate), min(eoR, gate)
        return FaceState(
            eoL, eoR, lerp(self.squint_L, o.squint_L, t), lerp(self.squint_R, o.squint_R, t),
            lerp(self.brow_L, o.brow_L, t), lerp(self.brow_R, o.brow_R, t),
            lerp(self.brow_tilt_L, o.brow_tilt_L, t), lerp(self.brow_tilt_R, o.brow_tilt_R, t),
            lerp(self.look_x, o.look_x, t), lerp(self.look_y, o.look_y, t), lerp(self.pupil_scale, o.pupil_scale, t),
            o.eye_fx if t >= 0.5 else self.eye_fx, self.mouth_preset if same_p else "__morph__",
            lerp(self.mouth_open, o.mouth_open, t) if same_p else lerp(am[0], bm[0], t),
            lerp(self.mouth_smile, o.mouth_smile, t) if same_p else lerp(am[2], bm[2], t),
            lerp(self.mouth_width, o.mouth_width, t) if same_p else lerp(am[1], bm[1], t),
            lerp(self.mouth_skew, o.mouth_skew, t), lerp(self.blush, o.blush, t), lerp(self.tears, o.tears, t),
            lerp(self.sweat_drop, o.sweat_drop, t), lerp(self.anger_vein, o.anger_vein, t),
            lerp(self.mustache_wiggle, o.mustache_wiggle, t), o.fangs if t >= 0.5 else self.fangs,
            lerp(am[6], bm[6], t), lerp(am[3], bm[3], t), lerp(am[4], bm[4], t), lerp(am[5], bm[5], t),
        )


@dataclass
class RigPose:
    x: float = 0.0; y: float = 0.0; elevation: float = 0.0; scale: float = 1.0
    facing: int = 1; mirror_t: Optional[float] = None; turn_pan: Optional[float] = None
    lean: float = 0.0; torso_squash: float = 0.0; crouch: float = 0.0; hip_bob_y: float = 0.0
    shoulder_shrug: float = 0.0; body_twist: float = 0.0
    head_tilt: float = 0.0; head_nod: float = 0.0; head_turn: float = 0.0; head_squash: float = 0.0
    arm_L: LimbPose = field(default_factory=lambda: LimbPose(10.0, 14.0))
    arm_R: LimbPose = field(default_factory=lambda: LimbPose(-10.0, 14.0))
    leg_L: LimbPose = field(default_factory=lambda: LimbPose(4.0, -3.0))
    leg_R: LimbPose = field(default_factory=lambda: LimbPose(-4.0, -3.0))
    face: FaceState = field(default_factory=FaceState)
    tail_wag: float = 0.0; ear_perk: float = 0.0; cape_flow: float = 0.0; hair_bounce: float = 0.0

    @property
    def arm_back(self) -> LimbPose: return self.arm_L
    @property
    def arm_front(self) -> LimbPose: return self.arm_R
    @property
    def leg_back(self) -> LimbPose: return self.leg_L
    @property
    def leg_front(self) -> LimbPose: return self.leg_R

    def effective_mirror(self) -> float:
        if self.turn_pan is not None: return clamp(self.turn_pan, -1.0, 1.0)
        if self.mirror_t is not None: return clamp(self.mirror_t, -1.0, 1.0)
        return 1.0 if self.facing >= 0 else -1.0

    def copy(self) -> "RigPose":
        return RigPose(self.x, self.y, self.elevation, self.scale, self.facing, self.mirror_t, self.turn_pan,
                       self.lean, self.torso_squash, self.crouch, self.hip_bob_y, self.shoulder_shrug, self.body_twist,
                       self.head_tilt, self.head_nod, self.head_turn, self.head_squash,
                       self.arm_L.copy(), self.arm_R.copy(), self.leg_L.copy(), self.leg_R.copy(),
                       self.face.copy(), self.tail_wag, self.ear_perk, self.cape_flow, self.hair_bounce)

    def lerp(self, o: "RigPose", t: float) -> "RigPose":
        mt = lerp(self.effective_mirror(), o.effective_mirror(), t)
        tp = lerp(self.turn_pan if self.turn_pan is not None else self.effective_mirror(),
                  o.turn_pan if o.turn_pan is not None else o.effective_mirror(), t) \
             if (self.turn_pan is not None or o.turn_pan is not None) else None
        return RigPose(
            lerp(self.x, o.x, t), lerp(self.y, o.y, t), lerp(self.elevation, o.elevation, t),
            lerp(self.scale, o.scale, t), 1 if mt >= 0 else -1, mt, tp,
            lerp(self.lean, o.lean, t), lerp(self.torso_squash, o.torso_squash, t), lerp(self.crouch, o.crouch, t),
            lerp(self.hip_bob_y, o.hip_bob_y, t), lerp(self.shoulder_shrug, o.shoulder_shrug, t), lerp(self.body_twist, o.body_twist, t),
            lerp(self.head_tilt, o.head_tilt, t), lerp(self.head_nod, o.head_nod, t), lerp(self.head_turn, o.head_turn, t), lerp(self.head_squash, o.head_squash, t),
            self.arm_L.lerp(o.arm_L, t), self.arm_R.lerp(o.arm_R, t), self.leg_L.lerp(o.leg_L, t), self.leg_R.lerp(o.leg_R, t),
            self.face.lerp(o.face, t), lerp(self.tail_wag, o.tail_wag, t), lerp(self.ear_perk, o.ear_perk, t), lerp(self.cape_flow, o.cape_flow, t), lerp(self.hair_bounce, o.hair_bounce, t),
        )


@dataclass
class Outfit:
    hat: Optional[str] = None; hat_color: ColorBGR = (40, 165, 55); hat_emblem: str = "L"
    glasses: Optional[str] = None; glasses_color: ColorBGR = (30, 30, 35); glasses_tint: ColorBGR = (210, 175, 110)
    top: str = "tshirt"; top_color: ColorBGR = (200, 75, 65); top_accent: ColorBGR = (235, 220, 180)
    bottom: str = "jeans"; bottom_color: ColorBGR = (165, 92, 42); shoes: str = "sneakers"; shoe_color: ColorBGR = (45, 55, 130)
    accessory: Optional[str] = None; acc_color: ColorBGR = (45, 45, 200); belt: bool = False; belt_color: ColorBGR = (32, 30, 36)
    prop_L: Optional[str] = None; prop_R: Optional[str] = None; prop_text: str = "WOW!"
    def copy(self) -> "Outfit": return copy.copy(self)


@dataclass
class BodyProfile:
    """Lovable comical big-headed YouTube animation proportions (~42-50% head-to-height ratio)."""
    head_rx: float = 44.0; head_ry: float = 46.0; head_shape: str = "oval"; neck_len: float = 7.0; neck_w: float = 13.0
    torso_h: float = 54.0; shoulder_w: float = 24.0; chest_w: float = 25.0; waist_w: float = 23.0; hip_w: float = 25.0; belly_bulge: float = 0.0
    arm_upper_len: float = 25.0; arm_fore_len: float = 24.0; arm_r_upper: float = 7.6; arm_r_mid: float = 6.9; arm_r_wrist: float = 5.8; arm_curve: float = 0.45
    hand_scale: float = 1.18; hand_style: str = "cartoon_4"
    leg_thigh_len: float = 27.0; leg_shin_len: float = 27.0; leg_r_top: float = 9.5; leg_r_mid: float = 8.4; leg_r_ankle: float = 6.8; leg_curve: float = 0.25
    foot_len: float = 22.0; foot_h: float = 11.0; eye_y_ratio: float = -0.06; eye_sep_ratio: float = 0.35; eye_rx: float = 10.6; eye_ry: float = 12.6
    nose_y_ratio: float = 0.16; mouth_y_ratio: float = 0.46


BODY_ARCHETYPES: Dict[str, BodyProfile] = {
    "cartoon": BodyProfile(),
    "kid": BodyProfile(44, 45, "oval", 5, 11, 46, 20, 21, 20, 22, 0, 22, 21, 6.8, 6.2, 5.2, 0.45, 1.15, "cartoon_4", 23, 23, 8.2, 7.2, 5.8, 0.25, 20, 10, -0.04, 0.35, 11.4, 13.2, 0.16, 0.46),
    "heroic": BodyProfile(40, 44, "oval", 8, 14, 62, 29, 30, 22, 24, 0, 29, 27, 8.5, 7.4, 6.0, 0.45, 1.18, "cartoon_4", 31, 31, 9.8, 8.4, 6.6, 0.25, 24, 11, -0.08, 0.35, 9.8, 11.6, 0.16, 0.48),
    "chibi": BodyProfile(48, 47, "chibi", 4, 11, 42, 21, 21, 19, 21, 0, 20, 19, 6.6, 6.0, 5.2, 0.45, 1.18, "cartoon_4", 21, 21, 8.2, 7.2, 6.0, 0.25, 20, 10, 0.02, 0.38, 12.2, 14.2, 0.24, 0.54),
    "chunky": BodyProfile(45, 46, "pear", 4, 18, 56, 29, 33, 37, 35, 12, 24, 23, 8.6, 7.8, 6.4, 0.45, 1.18, "cartoon_4", 24, 24, 11.0, 9.6, 7.6, 0.25, 23, 11, -0.10, 0.35, 10.6, 11.2, 0.16, 0.46),
    "lanky": BodyProfile(38, 48, "mod_long", 9, 11, 60, 22, 22, 19, 22, 0, 29, 27, 6.6, 6.0, 5.2, 0.45, 1.14, "cartoon_4", 33, 33, 8.0, 7.0, 5.8, 0.25, 24, 10, -0.04, 0.36, 9.6, 9.2, 0.18, 0.50),
    "voxel": BodyProfile(42, 42, "block", 2, 15, 56, 26, 26, 26, 26, 0, 27, 27, 9.0, 9.0, 9.0, 0.0, 1.12, "block", 27, 27, 10.0, 10.0, 10.0, 0.0, 20, 9, -0.04, 0.38, 9.8, 9.6, 0.16, 0.44),
    "stick": BodyProfile(44, 44, "stick_circle", 6, 4, 46, 14, 14, 13, 14, 0, 25, 23, 2.8, 2.6, 2.4, 0.55, 1.10, "stick", 27, 27, 3.0, 2.8, 2.6, 0.25, 20, 9, -0.08, 0.34, 5.8, 6.4, 0.08, 0.44),
}


@dataclass
class CharacterConfig:
    style: str; name: str; skin_color: ColorBGR; hair_color: ColorBGR = (45, 32, 24); hair_style: str = "none"
    eye_iris_color: ColorBGR = (180, 105, 40); lip_color: ColorBGR = (110, 120, 195)
    body: BodyProfile = field(default_factory=BodyProfile); outfit: Outfit = field(default_factory=Outfit)
    shading: ShadingStyle = field(default_factory=ShadingStyle)
    eye_style: str = "cartoon_oval"; mouth_style: str = "cartoon"; has_ears: str = "human"; has_tail: str = "none"
    has_mustache: bool = False; facial_hair: str = "none"; mustache_color: ColorBGR = (35, 25, 20)
    secondary_fur_color: ColorBGR = (218, 236, 248); face_detail: str = "none"


@dataclass
class HeadSpace:
    pivot: Pt; center: Pt; rx: float; ry: float; tilt_deg: float; mirror_t: float
    squash: float; turn: float; face_cx_base: float = 0.0
    @property
    def dir_sign(self) -> float: return 1.0 if self.mirror_t >= 0.0 else -1.0
    @property
    def abs_pan(self) -> float: return abs(self.mirror_t)
    def _rot(self, lx: float, ly: float) -> Pt:
        return rot_pt((self.center[0] + lx, self.center[1] + ly), self.pivot, self.tilt_deg * clamp(self.mirror_t * 2.5, -1.0, 1.0))
    def face_cx_world(self, parallax: float = 0.65) -> float:
        return self.face_cx_base * clamp(self.mirror_t + self.turn * 0.35 * parallax, -1.2, 1.2)
    def skull_pt(self, hx: float, hy: float) -> Pt:
        return self._rot(hx * (1.0 + self.squash * 0.55) * (0.92 + 0.08 * self.abs_pan) * self.dir_sign, hy * (1.0 - self.squash * 0.55))
    def poly_skull(self, pts: Sequence[Pt]) -> List[Pt]: return [self.skull_pt(x, y) for x, y in pts]
    def pt_centered(self, dx_from_face: float, hy: float, parallax: float = 0.72) -> Pt:
        return self._rot(self.face_cx_world(parallax) + dx_from_face * (1.0 + self.squash * 0.55) * (0.96 + 0.04 * self.abs_pan), hy * (1.0 - self.squash * 0.55))
    def poly_centered(self, pts: Sequence[Pt], parallax: float = 0.72) -> List[Pt]: return [self.pt_centered(x, y, parallax) for x, y in pts]
    def pt_dir(self, dx_facing: float, hy: float, parallax: float = 0.85) -> Pt:
        return self._rot(self.face_cx_world(parallax) + dx_facing * (1.0 + self.squash * 0.55) * self.mirror_t, hy * (1.0 - self.squash * 0.55))
    def poly_dir(self, pts: Sequence[Pt], parallax: float = 0.85) -> List[Pt]: return [self.pt_dir(x, y, parallax) for x, y in pts]
    def pt(self, hx: float, hy: float, parallax: float = 0.0) -> Pt:
        return self.pt_centered(hx - self.face_cx_base, hy, parallax) if parallax > 0.05 else self.skull_pt(hx, hy)
    def poly(self, pts: Sequence[Pt], parallax: float = 0.0) -> List[Pt]: return [self.pt(x, y, parallax) for x, y in pts]
    def vec_angle(self, deg: float) -> float: return deg * self.dir_sign + self.tilt_deg * clamp(self.mirror_t * 2.5, -1.0, 1.0)


@dataclass
class SkeletonFrame:
    mirror_t: float; facing_sign: int; ground: Pt; pelvis: Pt; waist: Pt; chest: Pt
    neck_base: Pt; neck_top: Pt; head: HeadSpace
    shoulder_L: Pt; elbow_L: Pt; wrist_L: Pt; arm_ang_L: float
    shoulder_R: Pt; elbow_R: Pt; wrist_R: Pt; arm_ang_R: float
    hip_L: Pt; knee_L: Pt; ankle_L: Pt; foot_ang_L: float
    hip_R: Pt; knee_R: Pt; ankle_R: Pt; foot_ang_R: float
    torso_poly: List[Pt]; torso_left_edge: List[Pt]; torso_right_edge: List[Pt]


def _face_cx(cfg: CharacterConfig) -> float:
    if cfg.style in ("pepe_meme", "shiba_meme", "cutout_paper", "minecraft_voxel", "robo_mech", "anime_chibi"):
        return cfg.body.head_rx * 0.09
    return cfg.body.head_rx * (0.20 if cfg.style in ("wimpy_stick", "beatles_cartoon") else 0.16)


def solve_skeleton(cfg: CharacterConfig, pose: RigPose) -> SkeletonFrame:
    b = cfg.body; m = pose.effective_mirror(); fsign, tp = (1 if m >= 0 else -1), abs(m)
    sole_off = b.foot_h * (0.82 if cfg.outfit.shoes == "barefoot" else 0.90)
    base_leg_h = (b.leg_thigh_len + b.leg_shin_len) * 0.992 + sole_off + 2.0
    crouch_drop = clamp(pose.crouch, 0.0, 0.85) * (base_leg_h * 0.38)
    sq_t, w_sq = 1.0 - clamp(pose.torso_squash, -0.35, 0.35) * 0.55, 1.0 + clamp(pose.torso_squash, -0.35, 0.35) * 0.40
    pelvis = (0.0, -(base_leg_h - crouch_drop) - pose.elevation + pose.hip_bob_y)
    th = b.torso_h * sq_t; lr = math.radians(pose.lean) * m; up_x, up_y = math.sin(lr), -math.cos(lr)
    lat_dir = fsign * (0.88 + 0.12 * tp); fwd_x, fwd_y = math.cos(lr) * lat_dir, math.sin(lr) * lat_dir; bulge_s = b.belly_bulge * tp
    tpt = lambda along, lat: (pelvis[0] + up_x * along + fwd_x * lat * w_sq, pelvis[1] + up_y * along + fwd_y * lat * w_sq)
    waist, chest = tpt(th * 0.34, bulge_s * 0.35), tpt(th * 0.72, bulge_s * 0.15)
    shrug = clamp(pose.shoulder_shrug, 0.0, 1.0) * 6.0; neck_base, neck_top = tpt(th, 0.0), tpt(th + b.neck_len, 0.0)
    head_c = (neck_top[0] + up_x * (b.head_ry * 0.78) + fwd_x * (pose.head_nod * 3.0 * tp), neck_top[1] + up_y * (b.head_ry * 0.78) + pose.head_nod * 3.0)
    head = HeadSpace(neck_top, head_c, b.head_rx, b.head_ry, pose.head_tilt, m, pose.head_squash, pose.head_turn, _face_cx(cfg))
    sw = b.shoulder_w * (1.0 - abs(clamp(pose.body_twist, -1.0, 1.0)) * 0.03); cw, ww, hw = b.chest_w, b.waist_w, b.hip_w
    r_hip, r_waist, r_chest, r_sh = tpt(0.0, -hw * 0.85), tpt(th * 0.35, -ww * 0.90), tpt(th * 0.72, -cw * 0.95), tpt(th * 0.96, -sw * 0.88)
    f_sh, f_chest, f_waist, f_hip = tpt(th * 0.96, sw * 0.88), tpt(th * 0.72, cw * 0.95 + bulge_s * 0.6), tpt(th * 0.35, ww * 0.90 + bulge_s), tpt(0.0, hw * 0.85 + bulge_s * 0.5)
    torso_poly = [r_hip, r_waist, r_chest, r_sh, tpt(th + 2.0, -b.neck_w * 0.65), tpt(th + 2.0, b.neck_w * 0.65),
                  f_sh, f_chest, f_waist, f_hip, tpt(-2.0, hw * 0.35), tpt(-2.0, -hw * 0.35)]
    sh_L, sh_R = tpt(th * 0.88 + shrug, sw * lerp(0.94, 0.54, tp)), tpt(th * 0.88 + shrug, -sw * lerp(0.94, 0.36, tp))
    hip_L, hip_R = tpt(2.0, hw * lerp(0.56, 0.44, tp)), tpt(2.0, -hw * lerp(0.56, 0.36, tp))

    def solve_arm(root: Pt, lp: LimbPose) -> Tuple[Pt, Pt, float]:
        if lp.ik_target is not None:
            mid, end = solve_2bone_ik(root, (lp.ik_target[0] * fsign, lp.ik_target[1] - pose.elevation), b.arm_upper_len, b.arm_fore_len, -fsign)
            return mid, end, math.degrees(math.atan2(end[1] - mid[1], end[0] - mid[0])) + lp.end_angle * fsign
        a1, a2 = math.radians(lp.upper_angle) * fsign, math.radians(lp.upper_angle + lp.lower_angle) * fsign
        mid = (root[0] + math.sin(a1) * b.arm_upper_len, root[1] + math.cos(a1) * b.arm_upper_len)
        end = (mid[0] + math.sin(a2) * b.arm_fore_len, mid[1] + math.cos(a2) * b.arm_fore_len)
        return mid, end, math.degrees(math.atan2(end[1] - mid[1], end[0] - mid[0])) + lp.end_angle * fsign

    def solve_leg(root: Pt, lp: LimbPose) -> Tuple[Pt, Pt, float]:
        if lp.ik_target is not None:
            mid, end = solve_2bone_ik(root, (lp.ik_target[0] * fsign, lp.ik_target[1] - pose.elevation), b.leg_thigh_len, b.leg_shin_len, fsign)
            return mid, end, lp.end_angle
        ua, la = lp.upper_angle + pose.crouch * 46.0, lp.lower_angle - pose.crouch * 84.0
        a1, a2 = math.radians(ua) * fsign, math.radians(ua + la) * fsign
        mid = (root[0] + math.sin(a1) * b.leg_thigh_len, root[1] + math.cos(a1) * b.leg_thigh_len)
        return mid, (mid[0] + math.sin(a2) * b.leg_shin_len, mid[1] + math.cos(a2) * b.leg_shin_len), lp.end_angle

    el_L, wr_L, aa_L = solve_arm(sh_L, pose.arm_L); el_R, wr_R, aa_R = solve_arm(sh_R, pose.arm_R)
    kn_L, an_L, fa_L = solve_leg(hip_L, pose.leg_L); kn_R, an_R, fa_R = solve_leg(hip_R, pose.leg_R)
    return SkeletonFrame(m, fsign, (0.0, 0.0), pelvis, waist, chest, neck_base, neck_top, head,
                         sh_L, el_L, wr_L, aa_L, sh_R, el_R, wr_R, aa_R,
                         hip_L, kn_L, an_L, fa_L, hip_R, kn_R, an_R, fa_R,
                         torso_poly, [r_hip, r_waist, r_chest, r_sh], [f_hip, f_waist, f_chest, f_sh])


# =============================================================================
# 5. MODULAR PART RENDERERS (HEADS, CLIPPED EYES & MOUTHS, 2-PASS HAIR, HANDS)
# =============================================================================

def draw_ears(p: Painter, cfg: CharacterConfig, sk: SkeletonFrame, pose: RigPose, back_only: bool) -> None:
    et, h, rx, ry, skin = cfg.has_ears, sk.head, cfg.body.head_rx, cfg.body.head_ry, cfg.skin_color
    if et == "none": return
    m, ap = h.mirror_t, h.abs_pan
    def _one(s: float, is_back: bool) -> None:
        if is_back and ap > 0.88 and et == "human": return
        ex = s * rx * lerp(0.96, 0.80 if is_back else 0.94, ap)
        col = cel_shadow_bgr(skin, 0.08) if is_back else skin
        if et == "human":
            ep = h.skull_pt(ex, ry * 0.04)
            p.fill_shaded_ellipse(ep, (rx * 0.16, ry * 0.21), h.vec_angle(-8.0 * s), col, shade=0.18)
            p.draw_stroke([(ep[0] - rx * 0.04 * s, ep[1] - ry * 0.07), (ep[0] + rx * 0.04 * s, ep[1] + ry * 0.04)], shade_bgr(col, -0.45), 1.4)
        elif et == "bunny_long":
            exr = s * lerp(0.45, 0.16 if is_back else 0.44, ap); tilt = (16.0 if is_back else -8.0) * s + pose.ear_perk * 10.0 * s
            bp, tp = h.skull_pt(rx * exr, -ry * 0.82), h.skull_pt(rx * (exr + 0.10 * s) + tilt * 0.35, -ry * 2.08 + pose.hair_bounce * 5.0)
            p.draw_limb_ribbon(bp, ((bp[0] + tp[0]) * 0.5 + 6.0 * s, (bp[1] + tp[1]) * 0.5), tp, 8.2, 10.2, 6.0, col, 0.7, joint_crease=False)
            ib, it = h.skull_pt(rx * exr, -ry * 0.90), h.skull_pt(rx * (exr + 0.08 * s) + tilt * 0.32, -ry * 1.88 + pose.hair_bounce * 5.0)
            p.draw_limb_ribbon(ib, ((ib[0] + it[0]) * 0.5 + 4.0 * s, (ib[1] + it[1]) * 0.5), it, 4.0, 5.2, 2.8, (172, 154, 238), 0.7, outline_w=0.0, shade=0.0, rim=0.0, joint_crease=False)
        elif et in ("shiba", "cat"):
            perk = pose.ear_perk * 5.0
            pts = h.poly_skull([(s * rx * 0.24, -ry * 0.72), (s * rx * 0.76, -ry * (1.44 if et == "shiba" else 1.50) - perk), (s * rx * 0.86, -ry * 0.36)])
            in_pts = h.poly_skull([(s * rx * 0.34, -ry * 0.68), (s * rx * 0.68, -ry * 1.22 - perk), (s * rx * 0.72, -ry * 0.48)])
            p.fill_shaded_poly(pts, col)
            p.fill_shaded_poly(in_pts, (158, 166, 228) if et == "shiba" else (182, 165, 236), outline_w=0.0, shade=0.0, rim=0.0)
        elif et == "bear":
            p.fill_shaded_circle(h.skull_pt(s * rx * 0.70, -ry * 0.84), rx * 0.36, col)
    _one(1.0 if m >= 0 else -1.0, True) if back_only else _one(-1.0 if m >= 0 else 1.0, False)


def _head_pepe(p: Painter, cfg: CharacterConfig, sk: SkeletonFrame) -> None:
    h, rx, ry, skin = sk.head, cfg.body.head_rx, cfg.body.head_ry, cfg.skin_color; fcx = h.face_cx_world(0.45)
    raw = [(fcx - rx * 0.68, -ry * 0.58), (fcx - rx * 0.46, -ry * 1.05), (fcx - rx * 0.10, -ry * 1.02), (fcx, -ry * 0.76),
           (fcx + rx * 0.10, -ry * 1.02), (fcx + rx * 0.46, -ry * 1.05), (fcx + rx * 0.68, -ry * 0.58),
           (rx * 0.98, -ry * 0.15), (rx * 1.04, ry * 0.28), (rx * 0.84, ry * 0.70), (rx * 0.34, ry * 0.88),
           (-rx * 0.34, ry * 0.88), (-rx * 0.84, ry * 0.70), (-rx * 1.04, ry * 0.28), (-rx * 0.98, -ry * 0.15)]
    p.fill_shaded_poly(h.poly_skull(subdivide_chaikin(raw, True, 2)), skin)
    p.fill_shaded_poly(h.poly_centered([(-rx * 0.55, ry * 0.56), (rx * 0.55, ry * 0.56), (rx * 0.32, ry * 0.82), (-rx * 0.32, ry * 0.82)], 0.5),
                       shade_bgr(skin, 0.16), outline_w=0.0, shade=0.0, rim=0.0, paper_shadow=False, alpha=125)

def _head_shiba(p: Painter, cfg: CharacterConfig, sk: SkeletonFrame) -> None:
    h, rx, ry, skin = sk.head, cfg.body.head_rx, cfg.body.head_ry, cfg.skin_color
    pts = h.poly_skull(subdivide_chaikin([(-rx * 0.88, -ry * 0.38), (-rx * 0.66, -ry * 0.90), (0, -ry), (rx * 0.66, -ry * 0.90),
                                          (rx * 0.88, -ry * 0.38), (rx * 1.12, ry * 0.22), (rx * 1.02, ry * 0.50), (rx * 0.68, ry * 0.86),
                                          (0, ry * 0.96), (-rx * 0.68, ry * 0.86), (-rx * 1.02, ry * 0.50), (-rx * 1.12, ry * 0.22)], True, 1))
    p.fill_shaded_poly(pts, skin); fcx = h.face_cx_world(0.35)
    m_pts = h.poly_skull([(-rx * 0.96, ry * 0.18), (-rx * 0.48, ry * 0.08), (fcx - rx * 0.10, -ry * 0.12),
                          (fcx + rx * 0.10, -ry * 0.12), (rx * 0.48, ry * 0.08), (rx * 0.96, ry * 0.18),
                          (rx * 0.98, ry * 0.48), (rx * 0.64, ry * 0.84), (0, ry * 0.94), (-rx * 0.64, ry * 0.84), (-rx * 0.98, ry * 0.48)])
    p.fill_shaded_poly(m_pts, cfg.secondary_fur_color, outline_w=0.0, shade=0.14, rim=0.0, paper_shadow=False)
    p.draw_stroke(pts + [pts[0]], p.shading.ink_color, p.shading.outline_w)

def _head_simpson(p: Painter, cfg: CharacterConfig, sk: SkeletonFrame) -> None:
    h, rx, ry, skin = sk.head, cfg.body.head_rx, cfg.body.head_ry, cfg.skin_color; ob = rx * 0.10 * h.mirror_t
    p.fill_shaded_poly(h.poly_skull([(-rx * 0.84, -ry * 0.45), (-rx * 0.72, -ry * 0.98), (0, -ry * 1.10), (rx * 0.72, -ry * 0.98),
                                     (rx * 0.84, -ry * 0.45), (rx * 0.88 + max(0.0, ob), ry * 0.18), (rx * 0.92 + ob, ry * 0.42),
                                     (rx * 0.70 + ob * 0.5, ry * 0.68), (rx * 0.50, ry * 0.94), (-rx * 0.50, ry * 0.94),
                                     (-rx * 0.70 + ob * 0.5, ry * 0.68), (-rx * 0.92 + ob, ry * 0.42), (-rx * 0.88 + min(0.0, ob), ry * 0.18)]), skin)

def _head_pear(p: Painter, cfg: CharacterConfig, sk: SkeletonFrame) -> None:
    h, rx, ry, skin = sk.head, cfg.body.head_rx, cfg.body.head_ry, cfg.skin_color
    pts = subdivide_chaikin([(-rx * 0.80, -ry * 0.52), (-rx * 0.58, -ry * 0.94), (0, -ry * 1.02), (rx * 0.58, -ry * 0.94),
                             (rx * 0.80, -ry * 0.52), (rx * 0.96, ry * 0.08), (rx * 1.02, ry * 0.54), (rx * 0.64, ry * 0.94),
                             (0, ry * 1.02), (-rx * 0.64, ry * 0.94), (-rx * 1.02, ry * 0.54), (-rx * 0.96, ry * 0.08)], True, 1)
    p.fill_shaded_poly(h.poly_skull(pts), skin)
    p.fill_shaded_ellipse(h.pt_centered(rx * 0.04 * h.mirror_t, ry * 0.82, 0.7), (rx * 0.21, ry * 0.13), 0.0,
                          shade_bgr(skin, -0.05), outline_w=1.8, shade=0.0, rim=0.0)

def _head_mod_long(p: Painter, cfg: CharacterConfig, sk: SkeletonFrame) -> None:
    h, rx, ry, skin = sk.head, cfg.body.head_rx, cfg.body.head_ry, cfg.skin_color
    p.fill_shaded_poly(h.poly_skull(subdivide_chaikin([(-rx * 0.86, -ry * 0.55), (-rx * 0.60, -ry * 0.98), (0, -ry * 1.04), (rx * 0.60, -ry * 0.98),
                                                       (rx * 0.86, -ry * 0.55), (rx * 0.92, ry * 0.14), (rx * 0.68, ry * 0.74), (0, ry * 1.02),
                                                       (-rx * 0.68, ry * 0.74), (-rx * 0.92, ry * 0.14)], True, 1)), skin)

def _head_chibi(p: Painter, cfg: CharacterConfig, sk: SkeletonFrame) -> None:
    h, rx, ry, skin = sk.head, cfg.body.head_rx, cfg.body.head_ry, cfg.skin_color
    p.fill_shaded_poly(h.poly_skull(subdivide_chaikin([(-rx * 0.92, -ry * 0.35), (-rx * 0.74, -ry * 0.88), (0, -ry * 1.02), (rx * 0.74, -ry * 0.88),
                                                       (rx * 0.92, -ry * 0.35), (rx * 0.90, ry * 0.28), (rx * 0.54, ry * 0.78), (0, ry * 0.98),
                                                       (-rx * 0.54, ry * 0.78), (-rx * 0.90, ry * 0.28)], True, 2)), skin)

def _head_block(p: Painter, cfg: CharacterConfig, sk: SkeletonFrame) -> None:
    h, rx, ry = sk.head, cfg.body.head_rx, cfg.body.head_ry
    p.draw_voxel_prism(h.poly_skull([(-rx, -ry), (rx, -ry), (rx, ry), (-rx, ry)]), (-rx * 0.38 * h.dir_sign, -ry * 0.22), cfg.skin_color, 1.8, 4)

def _head_robo(p: Painter, cfg: CharacterConfig, sk: SkeletonFrame) -> None:
    h, rx, ry = sk.head, cfg.body.head_rx, cfg.body.head_ry
    p.fill_shaded_poly(h.poly_skull([(-rx * 0.92, -ry * 0.62), (-rx * 0.68, -ry * 0.96), (rx * 0.68, -ry * 0.96), (rx * 0.92, -ry * 0.62),
                                     (rx * 0.94, ry * 0.58), (rx * 0.66, ry * 0.94), (-rx * 0.66, ry * 0.94), (-rx * 0.94, ry * 0.58)]), cfg.skin_color)
    ab, at = h.skull_pt(0.0, -ry * 0.96), h.skull_pt(0.0, -ry * 1.34)
    p.draw_stroke([ab, at], p.shading.ink_color, 3.0); p.fill_shaded_circle(at, 5.2, (70, 225, 255))
    p.fill_shaded_poly(h.poly_centered([(-rx * 0.74, -ry * 0.56), (rx * 0.74, -ry * 0.56), (rx * 0.78, ry * 0.58), (-rx * 0.78, ry * 0.58)], 0.45),
                       (34, 26, 22), shade=0.1, rim=0.25)

def _head_rubber(p: Painter, cfg: CharacterConfig, sk: SkeletonFrame) -> None:
    h, rx, ry, skin = sk.head, cfg.body.head_rx, cfg.body.head_ry, cfg.skin_color
    p.fill_shaded_ellipse(h.skull_pt(0, 0), (rx * (0.94 + 0.06 * h.abs_pan), ry), h.vec_angle(0.0), skin); cm = cfg.secondary_fur_color
    p.fill_shaded_ellipse(h.pt_centered(-rx * 0.25, -ry * 0.12, 0.55), (rx * 0.35, ry * 0.48), 0.0, cm, outline_w=0.0, shade=0.0, rim=0.0)
    p.fill_shaded_ellipse(h.pt_centered(rx * 0.25, -ry * 0.12, 0.55), (rx * 0.35, ry * 0.48), 0.0, cm, outline_w=0.0, shade=0.0, rim=0.0)
    p.fill_shaded_ellipse(h.pt_centered(0.0, ry * 0.30, 0.55), (rx * 0.54, ry * 0.38), 0.0, cm, outline_w=0.0, shade=0.0, rim=0.0)
    p.draw_stroke([h.skull_pt(math.cos(k * math.pi / 14) * rx, math.sin(k * math.pi / 14) * ry) for k in range(29)], p.shading.ink_color, p.shading.outline_w)

def _head_looney(p: Painter, cfg: CharacterConfig, sk: SkeletonFrame) -> None:
    h, rx, ry = sk.head, cfg.body.head_rx, cfg.body.head_ry
    p.fill_shaded_ellipse(h.skull_pt(0, 0), (rx * (0.94 + 0.06 * h.abs_pan), ry), h.vec_angle(0.0), cfg.skin_color); cm = cfg.secondary_fur_color
    for sgn in (1, -1):
        fluff = subdivide_chaikin([(sgn * rx * 0.80, ry * 0.06), (sgn * rx * 1.15, ry * 0.20),
                                   (sgn * rx * 0.94, ry * 0.34), (sgn * rx * 1.08, ry * 0.48), (sgn * rx * 0.68, ry * 0.58)], True, 1)
        p.fill_shaded_poly(h.poly_skull(fluff), cm)
    p.fill_shaded_ellipse(h.pt_centered(0.0, ry * 0.38, 0.55), (rx * 0.72, ry * 0.44), 0.0, cm, outline_w=1.8, shade=0.14)

def _head_oval(p: Painter, cfg: CharacterConfig, sk: SkeletonFrame) -> None:
    h, rx, ry = sk.head, cfg.body.head_rx, cfg.body.head_ry
    p.fill_shaded_ellipse(h.skull_pt(0, 0), (rx * (0.94 + 0.06 * h.abs_pan), ry), h.vec_angle(0.0), cfg.skin_color)


HEAD_SHAPES: Dict[str, Callable[[Painter, CharacterConfig, SkeletonFrame], None]] = {
    "pepe_frog": _head_pepe, "shiba": _head_shiba, "simpson_cyl": _head_simpson, "pear": _head_pear,
    "mod_long": _head_mod_long, "chibi": _head_chibi, "block": _head_block, "robo_visor": _head_robo,
    "rubber_mask": _head_rubber, "looney_cheek": _head_looney, "oval": _head_oval, "stick_circle": _head_oval, "cutout_round": _head_oval,
}


def draw_head_base(p: Painter, cfg: CharacterConfig, sk: SkeletonFrame) -> None:
    HEAD_SHAPES.get(cfg.body.head_shape, _head_oval)(p, cfg, sk)
    if p.shading.cast_shadows and cfg.body.head_shape not in ("block", "robo_visor", "stick_circle"):
        if cfg.outfit.hat and cfg.outfit.hat not in ("crown", "halo"):
            h, rx, ry = sk.head, cfg.body.head_rx, cfg.body.head_ry
            p.fill_shaded_ellipse(h.skull_pt(0.0, -ry * 0.42), (rx * 0.82, ry * 0.16), h.vec_angle(0.0),
                                  (28, 18, 36), outline_w=0.0, shade=0.0, rim=0.0, paper_shadow=False, alpha=42)


def _eye_layout(cfg: CharacterConfig, sk: SkeletonFrame, face: FaceState):
    h, rx, ry = sk.head, cfg.body.head_rx, cfg.body.head_ry
    ey, sep, pan = ry * cfg.body.eye_y_ratio, rx * cfg.body.eye_sep_ratio, h.mirror_t; sep_sc = 1.0 - 0.08 * h.abs_pan
    dx_SL, dx_SR = -sep * (0.98 + 0.04 * pan) * sep_sc, sep * (0.98 - 0.04 * pan) * sep_sc
    sc_SL, sc_SR = 0.95 + 0.06 * pan, 0.95 - 0.06 * pan
    pair = [("L", dx_SR, sc_SR, face.eye_open_L, face.squint_L, face.brow_L, face.brow_tilt_L),
            ("R", dx_SL, sc_SL, face.eye_open_R, face.squint_R, face.brow_R, face.brow_tilt_R)]
    return (pair if pan >= 0 else list(reversed(pair))), ey


def draw_brows(p: Painter, cfg: CharacterConfig, sk: SkeletonFrame, face: FaceState) -> None:
    est = cfg.eye_style
    if est in ("robo_led", "cutout_oval", "rubberhose_pie") and face.eye_fx == "normal": return
    eyes, ey = _eye_layout(cfg, sk, face); h, erx, ery = sk.head, cfg.body.eye_rx, cfg.body.eye_ry
    col = cfg.secondary_fur_color if est == "shiba_almond" else (
        shade_bgr(cfg.skin_color, -0.45) if cfg.style == "pepe_meme" else (
            p.shading.ink_color if cfg.style in ("simpsons_cartoon", "wimpy_stick", "cat_character") else cfg.hair_color))
    bw = 3.8 if cfg.style in ("luigi_cartoon", "family_guy_cartoon", "pepe_meme") else 2.5
    for side, dx_e, scx, eo, sq, lf, tl in eyes:
        if est == "shiba_almond" and face.eye_fx == "normal":
            p.fill_shaded_ellipse(h.pt_centered(dx_e, ey - ery * 1.42 - lf * 5.0, 0.68), (erx * 0.56, ery * 0.34),
                                  h.vec_angle(tl * 18.0), cfg.secondary_fur_color, outline_w=1.0, shade=0.0, rim=0.0)
            continue
        by = (ey - ery * 1.14 - clamp(lf, -0.5, 0.65) * 3.5) if cfg.style == "pepe_meme" else (ey - ery * 1.24 - lf * 5.8)
        hw = erx * 1.05 * scx; is_sl = (dx_e < 0); idy, ody = tl * 4.5, -tl * 3.5
        p.draw_stroke(bezier_quad_pts(h.pt_centered(dx_e - hw, by + (ody if is_sl else idy), 0.72),
                                      h.pt_centered(dx_e, by - 2.6 - max(0.0, lf) * 1.5, 0.72),
                                      h.pt_centered(dx_e + hw, by + (idy if is_sl else ody), 0.72), 8), col, bw)


def _draw_eye_fx_pair(p: Painter, cfg: CharacterConfig, sk: SkeletonFrame, face: FaceState, eyes, ey: float) -> bool:
    fx = face.eye_fx
    if fx not in ("hearts", "stars", "dead_x", "dollar", "happy_arc", "spiral", "sparkle", "fire", "angry_glow"): return False
    h, erx, ery = sk.head, cfg.body.eye_rx, cfg.body.eye_ry
    for side, dx, scx, eo, sq, lf, tl in eyes:
        pos = h.pt_centered(dx, ey, 0.72); ew = erx * scx
        if eo <= 0.18:
            p.draw_stroke([h.pt_centered(dx - ew, ey, 0.72), h.pt_centered(dx, ey + 2.0, 0.72), h.pt_centered(dx + ew, ey, 0.72)], p.shading.ink_color, 2.6)
            continue
        if fx == "happy_arc":
            p.draw_stroke(bezier_quad_pts(h.pt_centered(dx - ew * 0.85, ey + 2, 0.72), h.pt_centered(dx, ey - ery * 0.75, 0.72), h.pt_centered(dx + ew * 0.85, ey + 2, 0.72), 8), p.shading.ink_color, 3.1)
        elif fx == "dead_x":
            d = ew * 0.74
            p.draw_stroke([h.pt_centered(dx - d, ey - d, 0.72), h.pt_centered(dx + d, ey + d, 0.72)], p.shading.ink_color, 3.0)
            p.draw_stroke([h.pt_centered(dx - d, ey + d, 0.72), h.pt_centered(dx + d, ey - d, 0.72)], p.shading.ink_color, 3.0)
        elif fx == "hearts":
            p.fill_shaded_poly([(pos[0], pos[1] + ery * 0.72), (pos[0] - ew * 0.92, pos[1] - ery * 0.10), (pos[0] - ew * 0.46, pos[1] - ery * 0.68),
                                (pos[0], pos[1] - ery * 0.25), (pos[0] + ew * 0.46, pos[1] - ery * 0.68), (pos[0] + ew * 0.92, pos[1] - ery * 0.10)],
                               (85, 60, 235), outline_w=1.4, shade=0.1)
        elif fx in ("stars", "sparkle"):
            np_, col = (8, (240, 248, 255)) if fx == "sparkle" else (10, (55, 225, 250))
            p.fill_shaded_poly([(pos[0] + math.cos(math.radians(k * (360 / np_) - 90)) * ew * (1.0 if k % 2 == 0 else 0.34),
                                 pos[1] + math.sin(math.radians(k * (360 / np_) - 90)) * ew * (1.0 if k % 2 == 0 else 0.34)) for k in range(np_)],
                               col, outline_w=1.4, shade=0.05)
        elif fx == "dollar":
            p.fill_shaded_circle(pos, ew * 0.88, (85, 195, 95), outline_w=1.8)
            p.draw_stroke([(pos[0], pos[1] - ery * 0.62), (pos[0], pos[1] + ery * 0.62)], (20, 75, 25), 2.2)
            p.draw_stroke([(pos[0] + ew * 0.32, pos[1] - ery * 0.35), (pos[0] - ew * 0.32, pos[1] - ery * 0.20),
                           (pos[0] + ew * 0.32, pos[1] + ery * 0.20), (pos[0] - ew * 0.32, pos[1] + ery * 0.35)], (20, 75, 25), 1.8)
        elif fx == "spiral":
            p.fill_shaded_ellipse(pos, (ew, ery), 0.0, (248, 248, 252), outline_w=1.8, shade=0.05)
            p.draw_stroke([(pos[0] + math.cos(k * 0.55) * ew * (k / 18.0) * 0.85, pos[1] + math.sin(k * 0.55) * ery * (k / 18.0) * 0.85) for k in range(18)], p.shading.ink_color, 1.8)
        elif fx in ("fire", "angry_glow"):
            p.fill_shaded_ellipse(pos, (ew, ery * 0.85), 0.0, (35, 95, 245) if fx == "fire" else (50, 50, 235), outline_w=1.5, shade=0.0, rim=0.2)
            p.fill_shaded_poly([(pos[0], pos[1] - ery * 1.15), (pos[0] + ew * 0.55, pos[1] + ery * 0.2), (pos[0], pos[1] + ery * 0.55), (pos[0] - ew * 0.55, pos[1] + ery * 0.2)],
                               (65, 220, 255) if fx == "fire" else (110, 165, 255), outline_w=0.0, shade=0.0, rim=0.0)
    return True


def draw_eyes(p: Painter, cfg: CharacterConfig, sk: SkeletonFrame, face: FaceState) -> None:
    eyes, ey = _eye_layout(cfg, sk, face)
    if _draw_eye_fx_pair(p, cfg, sk, face, eyes, ey): return
    h, erx, ery, est, pan = sk.head, cfg.body.eye_rx, cfg.body.eye_ry, cfg.eye_style, sk.head.mirror_t

    if est == "robo_led":
        glow = (255, 225, 65)
        for side, dx_e, scx, eo, sq, lf, tl in eyes:
            pos = h.pt_centered(dx_e, ey, 0.72); ew = erx * scx * 0.88
            if eo <= 0.14: p.draw_stroke([(pos[0] - ew, pos[1]), (pos[0] + ew, pos[1])], glow, 3.0)
            elif sq > 0.5: p.draw_stroke([(pos[0] - ew * 0.8, pos[1] + 2), (pos[0], pos[1] - 5), (pos[0] + ew * 0.8, pos[1] + 2)], glow, 3.2)
            else: p.fill_shaded_ellipse((pos[0] + face.look_x * 3.5 * pan, pos[1] + face.look_y * 2.5), (ew, ery * 0.78 * clamp(eo, 0.2, 1.3)), 0.0, glow, outline_w=0.0, shade=0.0, rim=0.2)
        return

    if est == "wimpy_dot":
        for side, dx_e, scx, eo, sq, lf, tl in eyes:
            pos = h.pt_centered(dx_e, ey, 0.72); gx, gy = pos[0] + face.look_x * 2.4 * pan, pos[1] + face.look_y * 2.0
            if eo <= 0.15: p.draw_stroke([(gx - 4.5, gy), (gx + 4.5, gy)], p.shading.ink_color, 2.2)
            else: p.fill_shaded_circle((gx, gy), 3.4 * clamp(eo, 0.5, 1.3) * clamp(face.pupil_scale, 0.7, 1.3), p.shading.ink_color, outline_w=0.0, shade=0.0, rim=0.0)
        return

    if est == "minecraft_pixel":
        for side, dx_e, scx, eo, sq, lf, tl in eyes:
            pos = h.pt_centered(dx_e, ey, 0.72); pw, ph = erx * 0.92 * scx, ery * 0.62
            if eo <= 0.18:
                p.fill_shaded_poly([(pos[0] - pw, pos[1] - 1.5), (pos[0] + pw, pos[1] - 1.5), (pos[0] + pw, pos[1] + 1.5), (pos[0] - pw, pos[1] + 1.5)],
                                   shade_bgr(cfg.skin_color, -0.35), outline_w=0.8, shade=0.0, rim=0.0)
            else:
                ho, ls = ph * clamp(eo, 0.3, 1.25), clamp(face.look_x * pan, -0.5, 0.5) * pw * 0.55
                p.fill_shaded_poly([(pos[0] - pw, pos[1] - ho), (pos[0] + pw, pos[1] - ho), (pos[0] + pw, pos[1] + ho), (pos[0] - pw, pos[1] + ho)], (248, 248, 250), outline_w=1.0, shade=0.0, rim=0.0)
                p.fill_shaded_poly([(pos[0] + ls - pw * 0.25, pos[1] - ho), (pos[0] + ls + pw * 0.55, pos[1] - ho), (pos[0] + ls + pw * 0.55, pos[1] + ho), (pos[0] + ls - pw * 0.25, pos[1] + ho)],
                                   cfg.eye_iris_color, outline_w=0.0, shade=0.0, rim=0.0)
        return

    for side, dx_e, scx, eo, sq, lf, tl in eyes:
        ew, eh = erx * scx, ery * clamp(1.0 + max(0.0, eo - 1.0) * 0.85, 0.92, 1.32)
        ep = h.pt_centered(dx_e, ey, 0.70 if est != "pepe_heavy" else 0.62)
        if eo <= 0.14:
            p.draw_stroke(bezier_quad_pts(h.pt_centered(dx_e - ew, ey, 0.70), h.pt_centered(dx_e, ey + 2.8, 0.70), h.pt_centered(dx_e + ew, ey, 0.70), 8), p.shading.ink_color, 2.7)
            continue
        if est == "rubberhose_pie":
            p.fill_shaded_ellipse(ep, (ew * 0.90, eh * clamp(eo, 0.25, 1.25)), h.vec_angle(0.0), (22, 18, 20), outline_w=0.0, shade=0.0, rim=0.0)
            aw = math.radians(-35.0 + face.look_y * 20.0) * h.dir_sign
            p.fill_shaded_poly([ep, (ep[0] + math.cos(aw - 0.38) * ew * 0.96, ep[1] + math.sin(aw - 0.38) * eh * 1.02),
                                (ep[0] + math.cos(aw + 0.38) * ew * 0.96, ep[1] + math.sin(aw + 0.38) * eh * 1.02)], (244, 240, 232), outline_w=0.0, shade=0.0, rim=0.0)
            continue
        lid_close = clamp(1.0 - min(1.0, eo), 0.0, 0.90)
        lx_off, ly_off = clamp(face.look_x * pan, -1.0, 1.0) * ew * 0.32, clamp(face.look_y, -1.0, 1.0) * eh * 0.26
        if est == "pepe_heavy":
            p.draw_eye_unit(ep, ew, eh, h.vec_angle(0.0), (lx_off, ly_off), (48, 68, 52), 0.50, 0.74 * clamp(face.pupil_scale, 0.45, 1.35),
                            clamp(0.32 + sq * 0.38 + lid_close * 0.65 - max(0.0, eo - 1.0) * 0.85, 0.04, 0.88),
                            clamp(0.16 + sq * 0.34, 0.08, 0.55), shade_bgr(cfg.skin_color, -0.10), p.shading.ink_color, brow_tilt=tl, outline_w=2.0)
        elif est == "shiba_almond":
            if sq > 0.62:
                p.draw_stroke(bezier_quad_pts(h.pt_centered(dx_e - ew * 0.9, ey + 2, 0.68), h.pt_centered(dx_e, ey - eh * 0.75, 0.68), h.pt_centered(dx_e + ew * 0.9, ey + 2, 0.68), 8), p.shading.ink_color, 2.8)
            else:
                p.draw_eye_unit(ep, ew, eh, h.vec_angle(0.0), (lx_off, ly_off), (28, 22, 20), 0.0, 0.68 * clamp(face.pupil_scale, 0.5, 1.25),
                                lid_close, clamp(sq * 0.48, 0.0, 0.55), cfg.secondary_fur_color, p.shading.ink_color, brow_tilt=tl, outline_w=1.8)
        elif est == "anime_glossy":
            p.draw_eye_unit(ep, ew, eh, h.vec_angle(0.0), (lx_off, ly_off), cfg.eye_iris_color, 0.72, 0.48 * clamp(face.pupil_scale, 0.4, 1.3),
                            lid_close, clamp(sq * 0.45, 0.0, 0.50), cfg.skin_color, p.shading.ink_color, brow_tilt=tl, outline_w=1.3, heavy_lash=True)
        elif est in ("simpsons_touch", "cutout_oval", "beatles_mod"):
            p.draw_eye_unit(ep, ew, eh, h.vec_angle((-8.0 if dx_e < 0 else 8.0) if est == "cutout_oval" else 0.0), (lx_off, ly_off), (18, 18, 22), 0.0,
                            (0.28 if est == "simpsons_touch" else 0.34) * clamp(face.pupil_scale, 0.4, 1.4),
                            lid_close, clamp(sq * 0.45, 0.0, 0.50), cfg.skin_color, p.shading.ink_color,
                            brow_tilt=tl, outline_w=1.8, dual_gloss=(est == "beatles_mod"), flat_sclera=(est == "cutout_oval"))
        else:
            p.draw_eye_unit(ep, ew, eh, h.vec_angle(0.0), (lx_off, ly_off), cfg.eye_iris_color,
                            0.42 if est == "family_guy_lidded" else 0.60,
                            (0.76 if est == "family_guy_lidded" else 0.58) * clamp(face.pupil_scale, 0.45, 1.35),
                            clamp((0.24 if est == "family_guy_lidded" else 0.0) + lid_close * 0.85, 0.0, 0.88),
                            clamp(max(sq * 0.52, 0.14 if est == "family_guy_lidded" else 0.0), 0.0, 0.56),
                            cfg.skin_color, p.shading.ink_color, brow_tilt=tl, outline_w=1.8)


def draw_nose_and_mustache(p: Painter, cfg: CharacterConfig, sk: SkeletonFrame, face: FaceState) -> None:
    h, rx, ry, st = sk.head, cfg.body.head_rx, cfg.body.head_ry, cfg.style; ny = ry * cfg.body.nose_y_ratio
    if st not in ("cutout_paper", "robo_mech"):
        if st == "pepe_meme":
            for dx in (0.04, 0.18): p.fill_shaded_circle(h.pt_dir(rx * dx, ny, 0.85), 1.7, shade_bgr(cfg.skin_color, -0.55), outline_w=0.0, shade=0.0, rim=0.0)
        elif st == "luigi_cartoon":
            p.fill_shaded_ellipse(h.pt_dir(rx * 0.18, ny - ry * 0.03, 1.05), (rx * 0.30, ry * 0.20), h.vec_angle(-4.0), shade_bgr(cfg.skin_color, -0.04))
        elif st == "shiba_meme":
            nc = h.pt_dir(rx * 0.12, ny + 2.0, 0.95); p.fill_shaded_ellipse(nc, (rx * 0.19, ry * 0.13), 0.0, (24, 20, 22), shade=0.1, rim=0.25)
            p.fill_shaded_circle((nc[0] - 2.0, nc[1] - 1.5), 1.6, (220, 220, 230), outline_w=0.0, shade=0.0, rim=0.0)
        elif st in ("looney_cartoon", "rubberhose_1930", "cat_character"):
            p.fill_shaded_ellipse(h.pt_dir(rx * 0.18, ny, 0.95), (rx * 0.17, ry * 0.12), 0.0,
                                  (155, 130, 235) if st in ("looney_cartoon", "cat_character") else (20, 18, 20), shade=0.1, rim=0.25)
            if st == "cat_character":
                for sgn in (-1.0, 1.0):
                    for wy in (-3.0, 2.0, 7.0):
                        p.draw_stroke([h.pt_centered(sgn * rx * 0.42, ny + wy, 0.72), h.pt_centered(sgn * rx * 0.92, ny + wy * 1.4 - 2.0, 0.65)], p.shading.ink_color, 1.5, alpha=190)
        elif st in ("simpsons_cartoon", "family_guy_cartoon"):
            ox, rrx, rry = (0.28, 0.24, 0.16) if st == "simpsons_cartoon" else (0.16, 0.21, 0.17)
            p.fill_shaded_ellipse(h.pt_dir(rx * ox, ny + 1.0, 0.95), (rx * rrx, ry * rry), h.vec_angle(0.0), cfg.skin_color, shade=0.12)
        elif st == "wimpy_stick":
            p.draw_stroke(bezier_quad_pts(h.pt_dir(rx * 0.10, ny - 2.0, 0.88), h.pt_dir(rx * 0.42, ny + 2.0, 0.95), h.pt_dir(rx * 0.10, ny + 5.5, 0.88), 8), p.shading.ink_color, 2.2)
        elif st == "beatles_cartoon":
            p.fill_shaded_poly(h.poly_dir([(rx * 0.02, ny - ry * 0.18), (rx * 0.34, ny + ry * 0.12), (rx * 0.04, ny + ry * 0.20)], 0.95), shade_bgr(cfg.skin_color, -0.05), shade=0.12)
        elif st == "minecraft_voxel":
            nc = h.pt_dir(rx * 0.04, ny + 2.0, 0.85)
            p.fill_shaded_poly([(nc[0] - 5, nc[1] - 3), (nc[0] + 5, nc[1] - 3), (nc[0] + 5, nc[1] + 3), (nc[0] - 5, nc[1] + 3)], shade_bgr(cfg.skin_color, -0.22), outline_w=0.0, shade=0.0, rim=0.0)
        else:
            p.draw_stroke(bezier_quad_pts(h.pt_dir(rx * 0.04, ny - 2.5, 0.85), h.pt_dir(rx * 0.14, ny + 1.5, 0.88), h.pt_dir(rx * 0.05, ny + 3.5, 0.85), 6), shade_bgr(cfg.skin_color, -0.42), 1.8)

    fh = cfg.facial_hair if cfg.facial_hair != "none" else ("mustache" if cfg.has_mustache else "none")
    if fh == "none": return
    mcol, wig = cfg.mustache_color, face.mustache_wiggle * 2.2 - face.resolve_mouth()[0] * 2.5
    if fh == "mustache":
        my = ny + ry * 0.13 + wig
        p.fill_shaded_poly(h.poly_centered([(-rx * 0.42, my + 1.5), (-rx * 0.28, my - 4.0), (0.0, my - 5.0), (rx * 0.28, my - 4.0), (rx * 0.42, my + 1.5),
                                            (rx * 0.34, my + 5.5), (rx * 0.16, my + 3.0), (0.0, my + 5.5), (-rx * 0.16, my + 3.0), (-rx * 0.34, my + 5.5)], 0.95), mcol, shade=0.18, rim=0.12)
    elif fh == "handlebar":
        my = ny + ry * 0.14 + wig
        p.fill_shaded_poly(h.poly_centered([(-rx * 0.58, my - 2.0), (-rx * 0.44, my + 5.0), (0.0, my + 2.0), (rx * 0.44, my + 5.0), (rx * 0.58, my - 2.0),
                                            (rx * 0.46, my + 1.0), (0.0, my - 4.5), (-rx * 0.46, my + 1.0)], 0.95), mcol, shade=0.16)
    elif fh == "goatee":
        gy = ry * (cfg.body.mouth_y_ratio + 0.16)
        p.fill_shaded_poly(h.poly_centered([(-rx * 0.24, gy), (rx * 0.24, gy), (rx * 0.14, ry * 0.96), (0.0, ry * 1.04), (-rx * 0.14, ry * 0.96)], 0.85), mcol)
    elif fh == "full_beard":
        p.fill_shaded_poly(h.poly_centered([(-rx * 0.80, ry * 0.20), (-rx * 0.40, ry * 0.26), (0.0, ry * 0.22), (rx * 0.40, ry * 0.26), (rx * 0.80, ry * 0.20),
                                            (rx * 0.74, ry * 0.72), (rx * 0.32, ry * 1.02), (0.0, ry * 1.10), (-rx * 0.32, ry * 1.02), (-rx * 0.74, ry * 0.72)], 0.75), mcol, shade=0.18)
    elif fh == "stubble":
        p.fill_shaded_ellipse(h.pt_centered(0.0, ry * 0.56, 0.72), (rx * 0.66, ry * 0.32), 0.0, shade_bgr(cfg.skin_color, -0.35), outline_w=0.0, shade=0.0, rim=0.0, alpha=70)


def draw_mouth(p: Painter, cfg: CharacterConfig, sk: SkeletonFrame, face: FaceState) -> None:
    h, rx, ry, mst = sk.head, cfg.body.head_rx, cfg.body.head_ry, cfg.mouth_style; my = ry * cfg.body.mouth_y_ratio
    open_amt, width_amt, smile_amt, tt, bt, stng, ro = face.resolve_mouth()
    if mst == "robo_wave":
        mw = rx * 0.48 * width_amt
        pts = [h.pt_centered(((i / 7.0) * 2.0 - 1.0) * mw, my + math.sin(i * 1.9 + open_amt * 7.0) * (0.06 + open_amt * 0.90) * ry * 0.16 * (1.0 - abs((i / 7.0) * 2.0 - 1.0) * 0.4) - smile_amt * 4.0 * (((i / 7.0) * 2.0 - 1.0) ** 2 - 0.5), 0.75) for i in range(8)]
        p.draw_stroke(pts, (255, 225, 65), 2.6); return
    if mst == "pixel":
        mw, mh = rx * 0.28 * width_amt, max(2.2, open_amt * ry * 0.18)
        p.fill_shaded_poly(h.poly_centered([(-mw, my - mh * 0.5), (mw, my - mh * 0.5), (mw, my + mh * 0.8), (-mw, my + mh * 0.8)], 0.78),
                           (36, 26, 52) if open_amt > 0.15 else shade_bgr(cfg.skin_color, -0.45), outline_w=1.0, shade=0.0, rim=0.0); return
    if mst == "pepe_lips":
        mw, skw, cdy = rx * 0.54 * width_amt, face.mouth_skew * 4.5, -smile_amt * 7.5
        cL, cR, lc, ld = (-mw, my + cdy - skw * 0.5), (mw, my + cdy + skw * 0.5), cfg.lip_color, shade_bgr(cfg.lip_color, -0.42)
        if open_amt <= 0.08:
            p.fill_shaded_poly(h.poly_centered([cL, (-mw * 0.35, my - 4.5), (mw * 0.35, my - 4.5), cR, (0.0, my + 0.5)], 0.80), lc, outline_color=ld, outline_w=1.4, shade=0.10, rim=0.12)
            p.fill_shaded_poly(h.poly_centered([cL, (0.0, my + 0.5), cR, (mw * 0.35, my + 5.2), (-mw * 0.35, my + 5.2)], 0.80), shade_bgr(lc, 0.08), outline_color=ld, outline_w=1.4, shade=0.12, rim=0.0)
            p.draw_stroke(bezier_quad_pts(h.pt_centered(*cL, 0.80), h.pt_centered(0.0, my + 0.8, 0.80), h.pt_centered(*cR, 0.80), 10), ld, 2.0)
        else:
            ch = open_amt * ry * 0.28
            cav = subdivide_chaikin(h.poly_centered([cL, (0.0, my - ch * 0.45), cR, (mw * 0.4, my + ch * 0.85), (-mw * 0.4, my + ch * 0.85)], 0.80), True, 1)
            p.draw_mouth_cavity(cav, tt, bt, stng, ld, 1.6)
            p.fill_shaded_poly(h.poly_centered([cL, (-mw * 0.35, my - ch * 0.55 - 4.0), (mw * 0.35, my - ch * 0.55 - 4.0), cR, (0.0, my - ch * 0.35)], 0.80), lc, outline_color=ld, outline_w=1.4, shade=0.08, rim=0.1)
            p.fill_shaded_poly(h.poly_centered([cL, (0.0, my + ch * 0.85), cR, (mw * 0.35, my + ch * 0.85 + 4.8), (-mw * 0.35, my + ch * 0.85 + 4.8)], 0.80), shade_bgr(lc, 0.06), outline_color=ld, outline_w=1.4, shade=0.10, rim=0.0)
        return
    if mst == "shiba_muzzle":
        mw = rx * 0.35 * width_amt; p.draw_stroke([h.pt_centered(0.0, my - 7.5, 0.85), h.pt_centered(0.0, my - 1.0, 0.85)], p.shading.ink_color, 2.0)
        if open_amt <= 0.10:
            yd, eo = (4.5 if smile_amt >= 0 else -4.0), (0.0 if smile_amt >= 0 else 5.0)
            p.draw_stroke(bezier_quad_pts(h.pt_centered(-mw, my + eo, 0.85), h.pt_centered(-mw * 0.5, my + yd, 0.85), h.pt_centered(0.0, my - 1.0, 0.85), 8), p.shading.ink_color, 2.2)
            p.draw_stroke(bezier_quad_pts(h.pt_centered(0.0, my - 1.0, 0.85), h.pt_centered(mw * 0.5, my + yd, 0.85), h.pt_centered(mw, my + eo, 0.85), 8), p.shading.ink_color, 2.2)
        else:
            mh = open_amt * ry * 0.28
            p.draw_mouth_cavity(subdivide_chaikin(h.poly_centered([(-mw, my - 2), (0.0, my - 1), (mw, my - 2), (mw * 0.6, my + mh), (-mw * 0.5, my + mh)], 0.85), True, 1), 0.0, 0.0, max(0.8, stng), p.shading.ink_color, 1.9)
        return

    mw, skw = rx * 0.36 * width_amt * (1.0 - ro * 0.42), face.mouth_skew * 4.0
    if open_amt <= 0.09:
        cdy = -smile_amt * 7.0
        p0, p1, p2 = h.pt_centered(-mw, my + cdy - skw * 0.5, 0.82), h.pt_centered(0.0, my + smile_amt * 5.2, 0.82), h.pt_centered(mw, my + cdy + skw * 0.5, 0.82)
        p.draw_stroke(bezier_quad_pts(p0, p1, p2, 12), p.shading.ink_color, 2.4)
        if smile_amt > 0.48:
            p.draw_stroke([(p0[0] - 1.5, p0[1] - 2.0), (p0[0] + 1.5, p0[1] + 2.5)], p.shading.ink_color, 1.5)
            p.draw_stroke([(p2[0] + 1.5, p2[1] - 2.0), (p2[0] - 1.5, p2[1] + 2.5)], p.shading.ink_color, 1.5)
        if smile_amt > 0.20:
            p.draw_stroke([h.pt_centered(-mw * 0.26, my + 4.8 + smile_amt * 1.5, 0.82), h.pt_centered(mw * 0.26, my + 4.8 + smile_amt * 1.5, 0.82)], shade_bgr(cfg.skin_color, -0.35), 1.4, alpha=140)
        if face.fangs:
            for fsgn in (-0.55, 0.55):
                fx = mw * fsgn
                p.fill_shaded_poly(h.poly_centered([(fx - 2.5, my), (fx + 2.5, my), (fx, my + 6.0)], 0.82), (248, 248, 252), outline_w=1.0, shade=0.0, rim=0.0)
    else:
        mh, tdy = max(5.0, open_amt * ry * (0.34 - ro * 0.06)), -smile_amt * 4.5 * (1.0 - ro * 0.75)
        top_arc = bezier_quad_pts((-mw, my + tdy - skw * 0.4), (0.0, my + smile_amt * 2.2 - mh * 0.25 * ro), (mw, my + tdy + skw * 0.4), 7)
        bot_arc = bezier_quad_pts((mw, my + tdy + skw * 0.4), (0.0, my + mh * 1.25 + smile_amt * 2.0), (-mw, my + tdy - skw * 0.4), 7)
        p.draw_mouth_cavity(h.poly_centered(top_arc + bot_arc[1:-1], 0.82), max(tt, 0.75 if cfg.style in ("simpsons_cartoon", "family_guy_cartoon", "luigi_cartoon") else 0.0),
                            bt, stng, p.shading.ink_color, 2.2, buck_tooth=(cfg.style == "looney_cartoon"))


def draw_face_fx(p: Painter, cfg: CharacterConfig, sk: SkeletonFrame, face: FaceState) -> None:
    h, rx, ry = sk.head, cfg.body.head_rx, cfg.body.head_ry; ey, sep = ry * cfg.body.eye_y_ratio, rx * cfg.body.eye_sep_ratio
    if cfg.face_detail == "freckles":
        for s in (-1.0, 1.0):
            for ox, oy in ((-4, 0), (0, 2), (4, -1)): p.fill_shaded_circle(h.pt_centered(s * sep * 1.12 + ox, ey + ry * 0.28 + oy, 0.68), 1.4, shade_bgr(cfg.skin_color, -0.45), outline_w=0.0, shade=0.0, rim=0.0)
    elif cfg.face_detail == "bandaid":
        bp = h.pt_centered(-sep * 1.05, ey + ry * 0.28, 0.70)
        p.fill_shaded_poly([(bp[0] - 8, bp[1] - 3), (bp[0] + 8, bp[1] - 5), (bp[0] + 9, bp[1] + 2), (bp[0] - 7, bp[1] + 4)], (205, 225, 245), outline_w=1.2, shade=0.0)
    elif cfg.face_detail == "cheek_scar":
        p.draw_stroke([h.pt_centered(-sep * 1.15, ey + ry * 0.18, 0.70), h.pt_centered(-sep * 0.85, ey + ry * 0.42, 0.70)], (90, 75, 165), 2.0)

    bv = face.blush
    if bv < 0.05 and p.shading.ambient_blush > 0.02 and cfg.style not in ("robo_mech", "minecraft_voxel", "wimpy_stick", "rubberhose_1930", "pepe_meme"):
        bv = p.shading.ambient_blush
    if bv > 0.04:
        a = int(clamp(bv, 0.0, 1.0) * 145)
        for cb in (-sep * 1.08, sep * 1.08):
            p.fill_shaded_ellipse(h.pt_centered(cb, ey + ry * 0.30, 0.65), (rx * 0.17, ry * 0.095), 0.0, (132, 118, 244), outline_w=0.0, shade=0.0, rim=0.0, paper_shadow=False, alpha=a)
    if face.tears > 0.05:
        sz = 4.0 + face.tears * 4.5
        for ct in (-sep * 0.92, sep * 0.92):
            t1, t2 = h.pt_centered(ct, ey + ry * 0.22, 0.72), h.pt_centered(ct, ey + ry * 0.50, 0.72)
            p.fill_shaded_poly([(t1[0], t1[1] - sz * 0.5), (t1[0] + sz * 0.45, t1[1] + sz * 0.6), (t1[0], t1[1] + sz), (t1[0] - sz * 0.45, t1[1] + sz * 0.6)], (245, 200, 95), outline_color=(180, 120, 45), outline_w=1.2, shade=0.0, rim=0.25)
            if face.tears > 0.45: p.fill_shaded_circle(t2, sz * 0.35, (245, 200, 95), outline_color=(180, 120, 45), outline_w=1.0, shade=0.0, rim=0.2)
    if face.sweat_drop > 0.05:
        sp, sz = h.pt_dir(-rx * 0.72, -ry * 0.42, 0.4), 5.5 + face.sweat_drop * 4.0
        p.fill_shaded_poly([(sp[0], sp[1] - sz), (sp[0] + sz * 0.55, sp[1] + sz * 0.35), (sp[0], sp[1] + sz * 0.85), (sp[0] - sz * 0.55, sp[1] + sz * 0.35)], (252, 224, 125), outline_color=(165, 115, 45), outline_w=1.3, shade=0.0, rim=0.25)
    if face.anger_vein > 0.05:
        vp, d = h.pt_dir(-rx * 0.45, -ry * 0.58, 0.5), 5.5
        for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)): p.draw_stroke([(vp[0] + sx * d, vp[1] + sy * 2), (vp[0] + sx * 2, vp[1] + sy * 2), (vp[0] + sx * 2, vp[1] + sy * d)], (45, 45, 215), 2.0)


def draw_hair(p: Painter, cfg: CharacterConfig, sk: SkeletonFrame, pose: RigPose, layer: str = "all") -> None:
    hs = cfg.hair_style
    if hs in ("none", "bald"): return
    h, rx, ry, hc, hb = sk.head, cfg.body.head_rx, cfg.body.head_ry, cfg.hair_color, pose.hair_bounce * 2.8
    if layer in ("back", "all"):
        if hs == "afro":
            p.fill_shaded_circle(h.skull_pt(0, -ry * 0.28), rx * 1.32, hc)
            for ang in (-145, -90, -35):
                p.fill_shaded_circle(h.skull_pt(math.cos(math.radians(ang)) * rx * 0.92, math.sin(math.radians(ang)) * ry * 0.96 - ry * 0.28), rx * 0.55, hc, outline_w=0.0, shade=0.14, rim=0.12)
            if layer == "back": return
        elif hs == "long_wavy":
            p.fill_shaded_poly(h.poly_skull(subdivide_chaikin([(-rx * 1.18, ry * 1.08 + hb * 0.5), (-rx * 1.16, -ry * 0.25), (-rx * 0.78, -ry * 1.06), (0.0, -ry * 1.14),
                                                               (rx * 0.78, -ry * 1.02), (rx * 1.10, -ry * 0.25), (rx * 1.08, ry * 1.04 + hb * 0.5), (rx * 0.50, ry * 0.96), (-rx * 0.50, ry * 0.96)], True, 1)), cel_shadow_bgr(hc, 0.14))
            if layer == "back": return
        elif hs == "bob":
            p.fill_shaded_poly(h.poly_skull([(-rx * 1.10, ry * 0.65), (-rx * 1.06, -ry * 0.40), (-rx * 0.72, -ry * 1.08), (rx * 0.74, -ry * 1.04), (rx * 1.02, -ry * 0.35), (rx * 0.96, ry * 0.62)]), cel_shadow_bgr(hc, 0.12))
            if layer == "back": return
        elif hs == "ponytail":
            tx = -rx * 1.12 * h.mirror_t
            p.fill_shaded_poly(h.poly_skull([(tx * 0.65, -ry * 0.45), (tx * 1.38, -ry * 0.10 + hb), (tx * 1.22, ry * 0.58 + hb), (tx * 0.80, ry * 0.28)]), hc)
            if layer == "back": return
        elif hs == "curly":
            for k in range(7):
                ang = math.radians(-165 + k * 27); p.fill_shaded_circle(h.skull_pt(math.cos(ang) * rx * 0.94, math.sin(ang) * ry * 0.92 - 5.0 + hb * 0.4), rx * 0.35, hc)
            if layer == "back": return
        if layer == "back": return

    if hs in ("afro", "curly"):
        for ox, cr in ((-0.46, 0.36 if hs == "afro" else 0.28), (0.0, 0.38 if hs == "afro" else 0.32), (0.46, 0.36 if hs == "afro" else 0.28)):
            p.fill_shaded_circle(h.skull_pt(rx * ox, -ry * (0.88 if hs == "afro" else 0.82)), rx * cr, hc, outline_w=1.5, shade=0.14)
        return
    if hs == "wimpy_3hairs":
        for dx, dy in [(-rx * 0.34, -ry * 0.94), (-rx * 0.14, -ry * 1.02), (rx * 0.06, -ry * 0.96)]:
            p.draw_stroke([h.skull_pt(dx, dy + 4.0), h.skull_pt(dx - 5.0 * h.dir_sign, dy - 8.0 + hb), h.skull_pt(dx - 11.0 * h.dir_sign, dy - 13.0 + hb)], p.shading.ink_color, 2.2)
        return
    if hs == "spiky_crown":
        pts = h.poly_skull([(-rx * 0.78, -ry * 0.55), (-rx * 0.84, -ry * 0.88), (-rx * 0.62, -ry * 1.32 + hb), (-rx * 0.38, -ry * 0.98), (-rx * 0.14, -ry * 1.38 + hb),
                            (rx * 0.12, -ry * 0.98), (rx * 0.38, -ry * 1.35 + hb), (rx * 0.62, -ry * 0.95), (rx * 0.82, -ry * 1.18 + hb), (rx * 0.78, -ry * 0.55)])
        p.fill_shaded_poly(pts, hc, outline_w=0.0, shade=0.14, rim=0.10); p.draw_stroke(pts, p.shading.ink_color, p.shading.outline_w); return

    polys: Dict[str, List[Pt]] = {
        "moptop": [(-rx * 1.04, ry * 0.16 + hb), (-rx * 1.06, -ry * 0.45), (-rx * 0.80, -ry * 1.02), (-rx * 0.10, -ry * 1.18 + hb * 0.3), (rx * 0.55, -ry * 1.08),
                   (rx * 0.92, -ry * 0.65), (rx * 0.94, -ry * 0.36 + hb), (rx * 0.56, -ry * 0.42), (rx * 0.32, -ry * 0.30 + hb), (rx * 0.05, -ry * 0.44), (-rx * 0.22, -ry * 0.30 + hb), (-rx * 0.52, -ry * 0.44), (-rx * 0.68, ry * 0.04)],
        "family_swoop": [(-rx * 0.88, -ry * 0.22), (-rx * 0.88, -ry * 0.78), (-rx * 0.42, -ry * 1.10), (rx * 0.32, -ry * 1.08), (rx * 0.78, -ry * 0.72), (rx * 0.64, -ry * 0.56), (0, -ry * 0.72), (-rx * 0.58, -ry * 0.52), (-rx * 0.68, -ry * 0.08)],
        "plumber_side": [(-rx * 0.96, ry * 0.06), (-rx * 0.96, -ry * 0.52), (-rx * 0.45, -ry * 0.98), (rx * 0.52, -ry * 0.95), (rx * 0.74, -ry * 0.58), (-rx * 0.45, -ry * 0.46), (-rx * 0.70, ry * 0.08)],
        "anime_spiky": [(-rx * 0.98, ry * 0.05), (-rx * 1.12, -ry * 0.35), (-rx * 0.94, -ry * 0.76), (-rx * 1.10, -ry * 1.16 + hb), (-rx * 0.48, -ry * 1.04), (-rx * 0.24, -ry * 1.42 + hb),
                        (rx * 0.16, -ry * 1.08), (rx * 0.58, -ry * 1.36 + hb), (rx * 0.78, -ry * 0.92), (rx * 1.10, -ry * 0.68 + hb), (rx * 0.88, -ry * 0.40), (rx * 0.45, -ry * 0.46),
                        (rx * 0.12, -ry * 0.34 + hb), (-rx * 0.22, -ry * 0.50), (-rx * 0.54, -ry * 0.34 + hb), (-rx * 0.74, -ry * 0.46)],
        "pixel_hair": [(-rx * 1.04, -ry * 0.25), (-rx * 1.04, -ry * 1.05), (rx * 1.04, -ry * 1.05), (rx * 1.04, -ry * 0.46), (rx * 0.55, -ry * 0.46), (rx * 0.55, -ry * 0.60), (-rx * 0.55, -ry * 0.60), (-rx * 0.55, -ry * 0.25)],
        "bob": [(-rx * 1.02, -ry * 0.38), (-rx * 0.72, -ry * 1.08), (0.0, -ry * 1.15), (rx * 0.74, -ry * 1.04), (rx * 1.00, -ry * 0.38), (rx * 0.68, -ry * 0.50), (0.0, -ry * 0.56), (-rx * 0.68, -ry * 0.48)],
        "ponytail": [(-rx * 0.96, -ry * 0.25), (-rx * 0.86, -ry * 0.94), (0.0, -ry * 1.12), (rx * 0.86, -ry * 0.92), (rx * 0.96, -ry * 0.36), (0.0, -ry * 0.58), (-rx * 0.75, -ry * 0.46)],
        "mohawk": [(-rx * 0.22, -ry * 0.56), (-rx * 0.28, -ry * 1.54 + hb), (0.0, -ry * 1.66 + hb), (rx * 0.28, -ry * 1.54 + hb), (rx * 0.22, -ry * 0.56)],
        "long_wavy": [(-rx * 1.08, -ry * 0.25), (-rx * 0.76, -ry * 1.08), (0.0, -ry * 1.16), (rx * 0.78, -ry * 1.05), (rx * 1.06, -ry * 0.32), (rx * 0.74, -ry * 0.50), (0.0, -ry * 0.58), (-rx * 0.74, -ry * 0.48), (-rx * 0.92, -ry * 0.05)],
    }
    if hs in polys:
        p.fill_shaded_poly(h.poly_skull(polys[hs]) if hs in ("bob", "ponytail", "mohawk", "long_wavy", "pixel_hair") else h.poly(polys[hs]),
                           hc, outline_w=1.4 if hs == "pixel_hair" else None,
                           shade=0.22 if hs in ("moptop", "anime_spiky", "long_wavy") else None, rim=0.0 if hs == "pixel_hair" else None)
    if hs == "anime_spiky": p.draw_stroke([h.skull_pt(-rx * 0.52, -ry * 0.68), h.skull_pt(0.0, -ry * 0.78), h.skull_pt(rx * 0.48, -ry * 0.62)], shade_bgr(hc, 0.55), 3.0)


def draw_hand(p: Painter, cfg: CharacterConfig, wrist: Pt, ang_deg: float, hand_pose: str, mirror_t: float) -> None:
    hs, sc, m = cfg.body.hand_style, cfg.body.hand_scale, (1.0 if mirror_t >= 0 else -1.0)
    col = (245, 245, 248) if hs in ("gloved_4", "rubberhose") else (cfg.outfit.top_accent if hs == "mitten" else cfg.skin_color)
    hpt = lambda fwd, up: rot_pt((wrist[0] + fwd * sc, wrist[1] - up * sc * m), wrist, ang_deg)
    if hs == "block": p.fill_shaded_poly([hpt(-1, 4.2), hpt(7.5, 4.2), hpt(7.5, -4.2), hpt(-1, -4.2)], col, outline_w=1.5, shade=0.18, rim=0.0); return
    if hs == "stick": p.fill_shaded_circle(hpt(3.5, 0), 4.2 * sc, col, shade=0.0, rim=0.0); return
    if hs == "mitten": p.fill_shaded_ellipse(hpt(5, 0), (7.5 * sc, 6.2 * sc), ang_deg, col); p.fill_shaded_ellipse(hpt(3.5, 5.2), (3.5 * sc, 2.5 * sc), ang_deg - 30 * m, col); return
    if hs == "robo_claw":
        p.fill_shaded_circle(wrist, 5.2 * sc, shade_bgr(col, -0.35))
        p.draw_stroke([hpt(2, 4), hpt(9.5, 5.5), hpt(12, 2)], col, 3.0); p.draw_stroke([hpt(2, -4), hpt(9.5, -5.5), hpt(12, -2)], col, 3.0); return
    if hs == "gloved_4": p.fill_shaded_poly([hpt(-2.5, 6.5), hpt(2.5, 6.8), hpt(2.5, -6.8), hpt(-2.5, -6.5)], (236, 236, 242), outline_w=1.8, shade=0.14)
    pc = hpt(5.2, 0.0)
    if hand_pose in ("fist", "grip", "clap"):
        p.fill_shaded_ellipse(pc, (6.2 * sc, 5.8 * sc), ang_deg, col); p.fill_shaded_ellipse(hpt(4.2, 5.0), (3.6 * sc, 2.3 * sc), ang_deg, col)
    elif hand_pose == "point":
        p.fill_shaded_ellipse(pc, (5.8 * sc, 5.4 * sc), ang_deg, col); p.fill_shaded_ellipse(hpt(12.2, 2.4), (5.2 * sc, 2.2 * sc), ang_deg, col)
        p.fill_shaded_ellipse(hpt(4.5, 5.2), (3.4 * sc, 2.1 * sc), ang_deg - 25 * m, col)
    elif hand_pose == "thumbs_up":
        p.fill_shaded_ellipse(pc, (5.8 * sc, 5.5 * sc), ang_deg, col); p.fill_shaded_ellipse(hpt(4.5, 8.0), (2.7 * sc, 5.0 * sc), ang_deg, col)
    elif hand_pose == "peace":
        p.fill_shaded_ellipse(pc, (5.6 * sc, 5.4 * sc), ang_deg, col)
        p.fill_shaded_ellipse(hpt(11.4, 3.0), (5.0 * sc, 2.0 * sc), ang_deg - 14 * m, col); p.fill_shaded_ellipse(hpt(11.2, -2.0), (5.0 * sc, 2.0 * sc), ang_deg + 14 * m, col)
    else:
        p.fill_shaded_ellipse(pc, (6.0 * sc, 5.4 * sc), ang_deg, col)
        for fa in ([26, 5, -18] if hs != "frog_web" else [30, 4, -22]):
            p.fill_shaded_ellipse(hpt(9.8 * math.cos(math.radians(fa)), 9.8 * math.sin(math.radians(fa))), (3.7 * sc, 1.9 * sc), ang_deg - fa * m, col, outline_w=1.4)
        p.fill_shaded_ellipse(hpt(4.0, 6.2), (3.6 * sc, 2.0 * sc), ang_deg - 40 * m, col, outline_w=1.4)
    if hs == "gloved_4" and hand_pose in ("open", "wave", "fist"):
        for dy in (-2.0, 0.0, 2.0): p.draw_stroke([hpt(2.8, dy), hpt(6.8, dy)], (35, 35, 42), 1.2)


def draw_tail(p: Painter, cfg: CharacterConfig, sk: SkeletonFrame, pose: RigPose) -> None:
    if cfg.has_tail == "none": return
    m, wag = sk.mirror_t, math.sin(pose.tail_wag * 6.0) * 8.0
    if cfg.has_tail == "shiba_curl":
        tip = (sk.pelvis[0] - 20 * m, sk.pelvis[1] - 38 + wag * 1.2)
        p.draw_limb_ribbon((sk.pelvis[0] - 18 * m, sk.pelvis[1] - 4), (sk.pelvis[0] - 34 * m, sk.pelvis[1] - 24 + wag), tip, 7.0, 10.5, 7.5, cfg.skin_color, 0.85, joint_crease=False)
        p.fill_shaded_circle(tip, 6.8, cfg.secondary_fur_color, outline_w=1.5, shade=0.1)
    elif cfg.has_tail == "bunny_puff":
        p.fill_shaded_circle((sk.pelvis[0] - 20 * m, sk.pelvis[1] - 4), 8.5, (246, 246, 248))
    elif cfg.has_tail == "cat_swish":
        p.draw_limb_ribbon((sk.pelvis[0] - 14 * m, sk.pelvis[1] - 2), (sk.pelvis[0] - 32 * m, sk.pelvis[1] - 8 + wag * 0.5),
                           (sk.pelvis[0] - 38 * m, sk.pelvis[1] - 34 + wag * 1.5), 4.5, 4.2, 3.8, cfg.skin_color, 0.90, joint_crease=False)


# =============================================================================
# 6. PARAMETRIC WARDROBE, ZERO-GAP PELVIS, SHOES, HATS, GLASSES & PROPS
# =============================================================================

def draw_shoe(p: Painter, cfg: CharacterConfig, ankle: Pt, foot_ang: float, mirror_t: float, is_near: bool) -> None:
    st = cfg.outfit.shoes; col = cfg.outfit.shoe_color if is_near else cel_shadow_bgr(cfg.outfit.shoe_color, 0.12)
    m, fl, fh = (1.0 if mirror_t >= 0 else -1.0), cfg.body.foot_len, cfg.body.foot_h
    fpt = lambda fwd, dy: rot_pt((ankle[0] + fwd * m, ankle[1] + dy), ankle, foot_ang * m)
    if st == "barefoot": p.fill_shaded_ellipse(fpt(fl * 0.24, fh * 0.35), (fl * 0.52, fh * 0.46), foot_ang * m, cfg.skin_color); return
    if cfg.style == "minecraft_voxel": p.fill_shaded_poly([fpt(-fl * 0.3, -2), fpt(fl * 0.72, -2), fpt(fl * 0.72, fh), fpt(-fl * 0.3, fh)], col, outline_w=1.5, shade=0.18, rim=0.0); return
    if cfg.style == "wimpy_stick": p.fill_shaded_ellipse(fpt(fl * 0.28, fh * 0.35), (fl * 0.52, fh * 0.45), foot_ang * m, col, shade=0.0, rim=0.0); return
    if st == "cartoon_big":
        p.fill_shaded_poly([fpt(-fl * 0.25, -fh * 0.1), fpt(fl * 0.35, -fh * 0.25), fpt(fl * 0.92, 0), fpt(fl * 1.02, fh * 0.65), fpt(fl * 0.75, fh), fpt(-fl * 0.32, fh * 0.95)], col, shade=0.22, rim=0.18)
        p.fill_shaded_ellipse(fpt(fl * 0.65, fh * 0.30), (fl * 0.18, fh * 0.16), foot_ang * m, shade_bgr(col, 0.45), outline_w=0.0, shade=0.0, rim=0.0, paper_shadow=False)
    elif st == "boots":
        p.fill_shaded_poly([fpt(-fl * 0.28, -fh * 0.45), fpt(fl * 0.22, -fh * 0.45), fpt(fl * 0.42, 0), fpt(fl * 0.90, fh * 0.15), fpt(fl * 0.95, fh * 0.90), fpt(-fl * 0.30, fh * 0.90)], col)
        p.fill_shaded_poly([fpt(-fl * 0.30, fh * 0.72), fpt(fl * 0.95, fh * 0.72), fpt(fl * 0.95, fh * 0.98), fpt(-fl * 0.30, fh * 0.98)], shade_bgr(col, -0.55), outline_w=1.4, shade=0.0, rim=0.0)
    elif st == "loafers":
        p.fill_shaded_poly([fpt(-fl * 0.25, -fh * 0.05), fpt(fl * 0.30, -fh * 0.10), fpt(fl * 0.88, fh * 0.22), fpt(fl * 0.85, fh * 0.88), fpt(-fl * 0.28, fh * 0.88)], col)
    else:
        p.fill_shaded_poly([fpt(-fl * 0.26, -fh * 0.12), fpt(fl * 0.26, -fh * 0.18), fpt(fl * 0.86, fh * 0.18), fpt(fl * 0.92, fh * 0.88), fpt(-fl * 0.28, fh * 0.88)], col)
        p.fill_shaded_poly([fpt(-fl * 0.28, fh * 0.65), fpt(fl * 0.92, fh * 0.65), fpt(fl * 0.90, fh * 0.95), fpt(-fl * 0.28, fh * 0.95)], (242, 244, 246), outline_w=1.4, shade=0.05, rim=0.0)
        p.draw_stroke([fpt(fl * 0.20, fh * 0.22), fpt(fl * 0.45, fh * 0.55)], (242, 244, 246), 2.0)


def _voxel_seg(p: Painter, a: Pt, b_pt: Pt, r: float, sx: float, sy: float, col: ColorBGR) -> None:
    dx, dy = b_pt[0] - a[0], b_pt[1] - a[1]; ln = max(1.0, math.hypot(dx, dy)); nx, ny = -dy / ln * r, dx / ln * r
    p.draw_voxel_prism([(a[0] - nx, a[1] - ny), (a[0] + nx, a[1] + ny), (b_pt[0] + nx, b_pt[1] + ny), (b_pt[0] - nx, b_pt[1] - ny)], (sx, sy), col, 1.5, 3)


def draw_leg_and_pants(p: Painter, cfg: CharacterConfig, hip: Pt, knee: Pt, ankle: Pt, foot_ang: float, mirror_t: float, is_near: bool) -> None:
    b, bot = cfg.body, cfg.outfit.bottom; dim = 0.0 if is_near else (0.12 if p.shading.cast_shadows else 0.08)
    pcol = cfg.outfit.bottom_color if is_near else cel_shadow_bgr(cfg.outfit.bottom_color, dim)
    skin = cfg.skin_color if is_near else cel_shadow_bgr(cfg.skin_color, dim)
    if cfg.style == "minecraft_voxel" and bot in ("jeans", "slacks", "sweatpants", "overalls_legs", "none"):
        col, sx = (pcol if bot != "none" else skin), (-6.0 if mirror_t >= 0 else 6.0)
        _voxel_seg(p, hip, knee, b.leg_r_top, sx, -3.0, col); _voxel_seg(p, knee, ankle, b.leg_r_ankle, sx, -3.0, col)
        p.draw_voxel_prism([(knee[0] - b.leg_r_mid, knee[1] - 4), (knee[0] + b.leg_r_mid, knee[1] - 4), (knee[0] + b.leg_r_mid, knee[1] + 4), (knee[0] - b.leg_r_mid, knee[1] + 4)], (sx, -3.0), col, 1.2, 2)
    elif bot in ("jeans", "slacks", "sweatpants", "overalls_legs"):
        p.draw_limb_ribbon(hip, knee, ankle, b.leg_r_top * 1.15, b.leg_r_mid * 1.10, b.leg_r_ankle * 1.10, pcol, b.leg_curve)
        if bot == "jeans":
            v = (ankle[0] - knee[0], ankle[1] - knee[1]); ln = max(1.0, math.hypot(*v))
            nx, ny = -v[1] / ln * b.leg_r_ankle * 1.05, v[0] / ln * b.leg_r_ankle * 1.05
            cp = (lerp(knee[0], ankle[0], 0.85), lerp(knee[1], ankle[1], 0.85))
            p.draw_stroke([(cp[0] - nx, cp[1] - ny), (cp[0] + nx, cp[1] + ny)], shade_bgr(pcol, -0.45), 1.8)
    elif bot == "shorts":
        p.draw_limb_ribbon(hip, knee, ankle, b.leg_r_top, b.leg_r_mid, b.leg_r_ankle, skin, b.leg_curve)
        se = (lerp(hip[0], knee[0], 0.82), lerp(hip[1], knee[1], 0.82))
        p.draw_limb_ribbon(hip, ((hip[0] + se[0]) * 0.5, (hip[1] + se[1]) * 0.5), se, b.leg_r_top * 1.26, b.leg_r_top * 1.22, b.leg_r_top * 1.18, pcol, 0.1, joint_crease=False)
    else:
        p.draw_limb_ribbon(hip, knee, ankle, b.leg_r_top, b.leg_r_mid, b.leg_r_ankle, skin, b.leg_curve)
    draw_shoe(p, cfg, ankle, foot_ang, mirror_t, is_near)


def draw_arm_and_sleeve(p: Painter, cfg: CharacterConfig, sh: Pt, el: Pt, wr: Pt, hand_ang: float,
                        hand_pose: str, prop_name: Optional[str], mirror_t: float, is_near: bool) -> None:
    b, top = cfg.body, cfg.outfit.top; dim = 0.0 if is_near else (0.12 if p.shading.cast_shadows else 0.08)
    tcol = cfg.outfit.top_color if is_near else cel_shadow_bgr(cfg.outfit.top_color, dim)
    skin = cfg.skin_color if is_near else cel_shadow_bgr(cfg.skin_color, dim)
    long_sl = top in ("hoodie", "suit", "mod_coat", "lab_coat", "tuxedo", "parka", "sweater", "overalls", "jacket")
    short_sl = top in ("tshirt", "superhero", "jersey", "dress")
    if cfg.style == "minecraft_voxel":
        col, sx = (tcol if long_sl else skin), (-5.0 if mirror_t >= 0 else 5.0)
        uc = tcol if top not in ("none", "tank_top", "vest") else skin
        lc = skin if (short_sl or top in ("none", "tank_top", "vest")) else col
        _voxel_seg(p, sh, el, b.arm_r_upper, sx, -2.5, uc); _voxel_seg(p, el, wr, b.arm_r_wrist, sx, -2.5, lc)
        p.draw_voxel_prism([(el[0] - b.arm_r_mid, el[1] - 3.5), (el[0] + b.arm_r_mid, el[1] - 3.5), (el[0] + b.arm_r_mid, el[1] + 3.5), (el[0] - b.arm_r_mid, el[1] + 3.5)], (sx, -2.5), lc, 1.2, 2)
    elif long_sl:
        p.draw_limb_ribbon(sh, el, wr, b.arm_r_upper * 1.18, b.arm_r_mid * 1.15, b.arm_r_wrist * 1.15, tcol, b.arm_curve)
        if top in ("mod_coat", "suit", "tuxedo", "sweater", "jacket"):
            v = (wr[0] - el[0], wr[1] - el[1]); ln = max(1.0, math.hypot(*v))
            nx, ny = -v[1] / ln * b.arm_r_wrist * 1.18, v[0] / ln * b.arm_r_wrist * 1.18
            cp = (lerp(el[0], wr[0], 0.88), lerp(el[1], wr[1], 0.88))
            p.draw_stroke([(cp[0] - nx, cp[1] - ny), (cp[0] + nx, cp[1] + ny)], cfg.outfit.top_accent, 2.6)
    elif short_sl:
        p.draw_limb_ribbon(sh, el, wr, b.arm_r_upper, b.arm_r_mid, b.arm_r_wrist, skin, b.arm_curve)
        se = (lerp(sh[0], el[0], 0.72), lerp(sh[1], el[1], 0.72))
        p.draw_limb_ribbon(sh, ((sh[0] + se[0]) * 0.5, (sh[1] + se[1]) * 0.5), se, b.arm_r_upper * 1.28, b.arm_r_upper * 1.24, b.arm_r_upper * 1.20, tcol, 0.1, joint_crease=False)
    else:
        p.draw_limb_ribbon(sh, el, wr, b.arm_r_upper, b.arm_r_mid, b.arm_r_wrist, skin, b.arm_curve)
    if prop_name: draw_prop(p, wr, hand_ang, prop_name, mirror_t)
    draw_hand(p, cfg, wr, hand_ang, hand_pose, mirror_t)


def draw_torso_and_top(p: Painter, cfg: CharacterConfig, sk: SkeletonFrame, pose: RigPose) -> None:
    b, out, m = cfg.body, cfg.outfit, sk.mirror_t

    def t_lr(u: float, pad: float = 0.0) -> Tuple[Pt, Pt]:
        if u < 0.0:
            p0l, p1l, p0r, p1r, f = sk.torso_left_edge[0], sk.torso_left_edge[1], sk.torso_right_edge[0], sk.torso_right_edge[1], u * 3.0
            pl, pr = (lerp(p0l[0], p1l[0], f), lerp(p0l[1], p1l[1], f)), (lerp(p0r[0], p1r[0], f), lerp(p0r[1], p1r[1], f))
        else:
            uu = clamp(u, 0.0, 1.0) * 3.0; i = min(2, int(uu)); f = uu - i
            pl = (lerp(sk.torso_left_edge[i][0], sk.torso_left_edge[i + 1][0], f), lerp(sk.torso_left_edge[i][1], sk.torso_left_edge[i + 1][1], f))
            pr = (lerp(sk.torso_right_edge[i][0], sk.torso_right_edge[i + 1][0], f), lerp(sk.torso_right_edge[i][1], sk.torso_right_edge[i + 1][1], f))
        dx, dy = pr[0] - pl[0], pr[1] - pl[1]; ln = max(1.0, math.hypot(dx, dy)); ux, uy = dx / ln, dy / ln
        return (pl[0] - ux * pad, pl[1] - uy * pad), (pr[0] + ux * pad, pr[1] + uy * pad)

    if cfg.style == "minecraft_voxel":
        l0, r0 = t_lr(0.0, 1.0); l1, r1 = t_lr(1.0, 1.0)
        p.draw_voxel_prism([l1, r1, r0, l0], (-8.0 * sk.facing_sign, -4.0), out.top_color if out.top != "none" else cfg.skin_color, 1.8, 4)
        if out.bottom != "none":
            bl0, br0 = t_lr(-0.08, 1.0); bl1, br1 = t_lr(0.08, 1.0); p.draw_voxel_prism([bl1, br1, br0, bl0], (-8.0 * sk.facing_sign, -4.0), out.bottom_color, 1.5, 2)
        nl, nr = t_lr(0.95, -b.chest_w * 0.55); p.fill_shaded_poly([nl, nr, ((nl[0] + nr[0]) * 0.5, nl[1] + 5.0)], cfg.skin_color, outline_w=1.2, shade=0.0, rim=0.0)
    else:
        p.fill_shaded_poly(sk.torso_poly, cfg.skin_color)
        if cfg.style == "shiba_meme" and out.top == "none":
            bl0, br0 = t_lr(0.10, -4.0); bl1, br1 = t_lr(0.88, -6.0); p.fill_shaded_poly([bl0, br0, br1, bl1], cfg.secondary_fur_color, outline_w=0.0, shade=0.12)
        if out.bottom in ("jeans", "slacks", "sweatpants", "shorts", "overalls_legs"):
            bl0, br0 = t_lr(-0.10, 2.0); bl1, br1 = t_lr(0.24, 1.2); p.fill_shaded_poly([bl0, br0, br1, bl1], out.bottom_color)
            if cfg.style == "rubberhose_1930" and out.bottom == "shorts":
                bl2, br2 = t_lr(0.28, 1.5); p.fill_shaded_poly([bl0, br0, br2, bl2], out.bottom_color)
                for bu in (0.34, 0.72): p.fill_shaded_ellipse((lerp(bl2[0], br2[0], bu), lerp(bl2[1], br2[1], bu) + 7.5), (3.4, 4.6), 0.0, (248, 248, 250), outline_w=1.3, shade=0.05)
        elif out.bottom == "skirt":
            bl0, br0 = t_lr(-0.36, 12.0); bl1, br1 = t_lr(0.24, 1.2); p.fill_shaded_poly([bl0, br0, br1, bl1], out.bottom_color)

        top = out.top
        if top != "none":
            bottom_u = 0.04 if top in ("parka", "overalls", "dress") else (0.14 if out.bottom != "none" else -0.06)
            tl0, tr0 = t_lr(bottom_u, 1.8); tl1, tr1 = t_lr(0.99, 1.6 if top not in ("tank_top", "vest") else -2.5)
            p.fill_shaded_poly([tl0, tr0, tr1, tl1], out.top_color)
            if top == "dress":
                dl0, dr0 = t_lr(-0.38, 13.0); dl1, dr1 = t_lr(0.26, 1.6); p.fill_shaded_poly([dl0, dr0, dr1, dl1], out.top_color)
                sl0, sr0 = t_lr(0.22, 1.8); sl1, sr1 = t_lr(0.30, 1.8); p.fill_shaded_poly([sl0, sr0, sr1, sl1], out.top_accent, outline_w=1.4)
            elif top == "tank_top":
                nl, nr = t_lr(0.98, -b.shoulder_w * 0.42); p.fill_shaded_poly([nl, nr, ((nl[0] + nr[0]) * 0.5, nl[1] + 12.0)], cfg.skin_color, outline_w=1.4, shade=0.0, rim=0.0)
            elif top == "overalls":
                ol0, or0 = t_lr(-0.08, 2.2); ol1, or1 = t_lr(0.66, -2.5); p.fill_shaded_poly([ol0, or0, or1, ol1], out.bottom_color)
                slb, srb = t_lr(0.64, -3.0); slt, srt = t_lr(0.97, -4.0)
                for su in (0.20, 0.80):
                    tu = 0.24 if su < 0.5 else 0.76
                    p.draw_stroke([lerp_pt(slb, srb, su), lerp_pt(slt, srt, tu)], out.bottom_color, 5.8)
                    p.draw_stroke([lerp_pt(slb, srb, su), lerp_pt(slt, srt, tu)], p.shading.ink_color, 1.4)
                    p.fill_shaded_circle((lerp(slb[0], srb[0], su), lerp(slb[1], srb[1], su) + 3.0), 3.6, (45, 215, 248), outline_w=1.4, shade=0.1, rim=0.3)
            elif top in ("suit", "tuxedo", "lab_coat", "jacket", "vest"):
                vl, vr = t_lr(0.98, -b.shoulder_w * 0.36); vm = (lerp(vl[0], vr[0], 0.56), lerp(sk.chest[1], sk.waist[1], 0.35))
                p.fill_shaded_poly([vl, vr, vm], out.top_accent if top in ("jacket", "vest") else (244, 246, 250), outline_w=1.6, shade=0.08)
                p.fill_shaded_poly([vl, (vl[0] - 7 * m, vl[1] + 12), vm], shade_bgr(out.top_color, 0.12), outline_w=1.4)
                p.fill_shaded_poly([vr, (vr[0] + 6 * m, vr[1] + 12), vm], shade_bgr(out.top_color, 0.12), outline_w=1.4)
                if top in ("suit", "tuxedo", "lab_coat"):
                    for ub in (0.36, 0.22): bl, br = t_lr(ub); p.fill_shaded_circle((lerp(bl[0], br[0], 0.56), lerp(bl[1], br[1], 0.56)), 2.2, (40, 40, 48), outline_w=0.8)
            elif top == "mod_coat":
                for ur in (0.42, 0.62, 0.80):
                    rl, rr = t_lr(ur, -5.0); p.draw_stroke([rl, rr], out.top_accent, 3.0)
                    p.fill_shaded_circle(rl, 2.5, out.top_accent, outline_w=1.0); p.fill_shaded_circle(rr, 2.5, out.top_accent, outline_w=1.0)
                el, er = t_lr(0.98, 2.5); p.fill_shaded_ellipse(el, (7.0, 3.2), 15.0, out.top_accent); p.fill_shaded_ellipse(er, (7.0, 3.2), -15.0, out.top_accent)
            elif top in ("hoodie", "parka"):
                nl, nr = t_lr(0.95, -b.neck_w * 0.4); p.draw_stroke([nl, (nl[0], nl[1] + 14)], out.top_accent, 2.0); p.draw_stroke([nr, (nr[0], nr[1] + 14)], out.top_accent, 2.0)
                pl, pr = t_lr(0.22, -4.0); pl2, pr2 = t_lr(0.40, -7.0); p.fill_shaded_poly([pl, pr, pr2, pl2], cel_shadow_bgr(out.top_color, 0.12), outline_w=1.6)
                if top == "parka":
                    cl, cr = t_lr(0.98, 0.0); cbl, cbr = t_lr(0.04, 0.0); p.draw_stroke([((cl[0] + cr[0]) * 0.5, cl[1]), (lerp(cbl[0], cbr[0], 0.54), cbl[1])], p.shading.ink_color, 1.8)
            elif top == "superhero":
                ec = (sk.chest[0] + 4.0 * m, sk.chest[1]); p.fill_shaded_poly([(ec[0], ec[1] - 8), (ec[0] + 9, ec[1] - 1), (ec[0], ec[1] + 8), (ec[0] - 9, ec[1] - 1)], out.top_accent, outline_w=1.6)
            elif top == "jersey":
                sl0, sr0 = t_lr(0.44, 1.6); sl1, sr1 = t_lr(0.62, 1.6); p.fill_shaded_poly([sl0, sr0, sr1, sl1], out.top_accent, outline_w=1.4, shade=0.05)
            elif top == "sweater":
                hl0, hr0 = t_lr(0.14, 1.5); hl1, hr1 = t_lr(0.22, 1.5); p.fill_shaded_poly([hl0, hr0, hr1, hl1], out.top_accent, outline_w=1.4)
            if top in ("tshirt", "overalls") and cfg.style in ("pepe_meme", "family_guy_cartoon", "simpsons_cartoon"):
                cl, cr = t_lr(0.98, -b.neck_w * 0.55); cm = (lerp(cl[0], cr[0], 0.58), cl[1] + 7.5); cc = shade_bgr(out.top_color, 0.14)
                p.fill_shaded_poly([cl, (cl[0] - 4 * m, cl[1] + 8), cm], cc, outline_w=1.5); p.fill_shaded_poly([cr, (cr[0] + 4 * m, cr[1] + 8), cm], cc, outline_w=1.5)

        if out.belt and out.bottom in ("slacks", "jeans", "shorts") and out.top not in ("parka", "overalls", "dress", "none"):
            btl, btr = t_lr(0.14, 1.8); btu, btu_r = t_lr(0.22, 1.5); p.fill_shaded_poly([btl, btr, btu_r, btu], out.belt_color, outline_w=1.5, shade=0.1)
            bkx, bky = lerp(btl[0], btr[0], 0.5 + 0.14 * m), (lerp(btl[1], btr[1], 0.5) + lerp(btu[1], btu_r[1], 0.5)) * 0.5
            p.fill_shaded_poly([(bkx - 4.5, bky - 4.0), (bkx + 4.5, bky - 4.0), (bkx + 4.5, bky + 4.0), (bkx - 4.5, bky + 4.0)], (45, 205, 245), outline_w=1.4, shade=0.1)

    acc = out.accessory
    if acc == "tie":
        nl, nr = t_lr(0.96, 0.0); tc = ((nl[0] + nr[0]) * 0.5 + 3 * m, nl[1] + 4)
        p.fill_shaded_poly([(tc[0] - 4, tc[1]), (tc[0] + 4, tc[1]), (tc[0] + 5.5, tc[1] + 22), (tc[0] + m, tc[1] + 29), (tc[0] - 5.5, tc[1] + 22)], out.acc_color, outline_w=1.6)
        p.fill_shaded_poly([(tc[0] - 4.5, tc[1] - 2), (tc[0] + 4.5, tc[1] - 2), (tc[0] + 3, tc[1] + 5), (tc[0] - 3, tc[1] + 5)], out.acc_color, outline_w=1.6)
    elif acc == "bowtie":
        tc = (sk.neck_base[0] + 3 * m, sk.neck_base[1] + 5)
        p.fill_shaded_poly([tc, (tc[0] - 11, tc[1] - 6), (tc[0] - 11, tc[1] + 6)], out.acc_color)
        p.fill_shaded_poly([tc, (tc[0] + 11, tc[1] - 6), (tc[0] + 11, tc[1] + 6)], out.acc_color); p.fill_shaded_circle(tc, 3.2, shade_bgr(out.acc_color, -0.15))
    elif acc == "scarf":
        nl, nr = t_lr(0.95, 2.0); p.fill_shaded_poly([nl, nr, (nr[0], nr[1] + 10), (nl[0], nl[1] + 10)], out.acc_color)
        tx = sk.neck_base[0] - 6 * m + pose.cape_flow * 8.0
        p.fill_shaded_poly([(sk.neck_base[0] - 2 * m, sk.neck_base[1] + 6), (sk.neck_base[0] + 8 * m, sk.neck_base[1] + 6), (tx + 8 * m, sk.neck_base[1] + 26), (tx - 4 * m, sk.neck_base[1] + 24)], shade_bgr(out.acc_color, -0.10))
    elif acc == "gold_chain":
        nl, nr = t_lr(0.90, -4.0); mid = (lerp(nl[0], nr[0], 0.55), nl[1] + 14.0)
        p.draw_stroke([nl, mid, nr], (45, 212, 246), 3.5); p.fill_shaded_circle((mid[0], mid[1] + 3.0), 5.0, (45, 212, 246), outline_w=1.4)
    elif acc == "stethoscope":
        nl, nr = t_lr(0.95, -2.0); mid = (lerp(nl[0], nr[0], 0.55), nl[1] + 16.0)
        p.draw_stroke([nl, mid, nr], (65, 65, 72), 3.2); p.fill_shaded_circle((mid[0], mid[1] + 5.0), 5.5, (195, 200, 210), outline_w=1.6)

    if cfg.style != "cutout_paper" and b.neck_len > 0.5:
        p.fill_shaded_ellipse((sk.neck_top[0], sk.neck_top[1] + b.neck_len * 0.45), (b.neck_w * 0.65, b.neck_len * 0.65 + 4.0),
                              0.0, cel_shadow_bgr(cfg.skin_color, 0.16), outline_w=1.6, shade=0.0, rim=0.0)
    if p.shading.cast_shadows and cfg.style not in ("minecraft_voxel", "wimpy_stick"):
        p.fill_shaded_ellipse((sk.neck_base[0] + 2 * m, sk.neck_base[1] + 1.5), (b.neck_w * 0.95, 5.5),
                              0.0, (24, 16, 36), outline_w=0.0, shade=0.0, rim=0.0, paper_shadow=False, alpha=58)


def draw_back_accessories(p: Painter, cfg: CharacterConfig, sk: SkeletonFrame, pose: RigPose) -> None:
    acc, m = cfg.outfit.accessory, sk.mirror_t
    if acc == "cape":
        flow, sb = pose.cape_flow * 16.0, sk.neck_base
        p.fill_shaded_poly([(sb[0] - 4 * m, sb[1] - 2), (sb[0] + 6 * m, sb[1] + 2),
                            (sk.pelvis[0] - 12 * m - flow * m, sk.pelvis[1] + 24), (sk.pelvis[0] - 32 * m - flow * 1.4 * m, sk.pelvis[1] + 18 - abs(flow) * 0.3)], cfg.outfit.acc_color)
    elif acc == "backpack":
        bx, by = sk.chest[0] - 16 * m, sk.chest[1] + 6
        p.fill_shaded_ellipse((bx, by), (12.0, 18.0), pose.lean * m, cfg.outfit.acc_color)
        p.fill_shaded_ellipse((bx - 3 * m, by + 5), (7.5, 8.0), pose.lean * m, shade_bgr(cfg.outfit.acc_color, -0.15))
    elif acc == "angel_wings":
        for dy, ang, sc in [(-10, -18, 1.0), (4, 8, 0.78)]:
            p.fill_shaded_ellipse((sk.chest[0] - 12 * m - 22 * m * sc, sk.chest[1] + dy - 6), (24 * sc, 10 * sc), ang * m, (248, 250, 255))
    elif acc == "jetpack":
        bx, by = sk.chest[0] - 15 * m, sk.chest[1] + 4
        p.fill_shaded_poly([(bx - 8, by - 14), (bx + 8, by - 14), (bx + 8, by + 15), (bx - 8, by + 15)], (145, 152, 165))
        if pose.elevation > 4.0:
            p.fill_shaded_poly([(bx - 6, by + 15), (bx + 6, by + 15), (bx, by + 32 + (pose.elevation % 8.0))], (65, 195, 255), outline_w=0.0, shade=0.0, rim=0.0)


def draw_glasses(p: Painter, cfg: CharacterConfig, sk: SkeletonFrame) -> None:
    gl = cfg.outfit.glasses
    if not gl: return
    h, rx, ry = sk.head, cfg.body.head_rx, cfg.body.head_ry
    ey, sep, pan = ry * cfg.body.eye_y_ratio, rx * cfg.body.eye_sep_ratio, h.mirror_t; sep_sc = 1.0 - 0.08 * h.abs_pan
    cSL = h.pt_centered(-sep * (0.98 + 0.04 * pan) * sep_sc, ey, 0.70)
    cSR = h.pt_centered(sep * (0.98 - 0.04 * pan) * sep_sc, ey, 0.70)
    sc_SL, sc_SR = 0.95 + 0.06 * pan, 0.95 - 0.06 * pan
    gcol, lr = cfg.outfit.glasses_color, max(cfg.body.eye_rx, cfg.body.eye_ry) * 0.98
    ear_side = -1.0 if pan >= 0 else 1.0; near_c = cSL if pan >= 0 else cSR
    p.draw_stroke([h.skull_pt(ear_side * rx * 0.90, ey - 2.0), (near_c[0] + ear_side * lr * 0.8, near_c[1])], gcol, 2.0)
    if gl in ("round_wire", "round_tinted"):
        for c, sc in ((cSL, sc_SL), (cSR, sc_SR)):
            if gl == "round_tinted":
                p.fill_shaded_ellipse(c, (lr * sc, lr), 0.0, cfg.outfit.glasses_tint, outline_w=0.0, shade=0.0, rim=0.0, alpha=110)
                p.draw_stroke([(c[0] - lr * 0.42, c[1] - lr * 0.42), (c[0] - lr * 0.05, c[1] + lr * 0.18)], (255, 255, 255), 1.5, alpha=155)
            p.draw_stroke([(c[0] + math.cos(k * math.pi / 9) * lr * sc, c[1] + math.sin(k * math.pi / 9) * lr) for k in range(19)], gcol, 2.2)
        p.draw_stroke([(cSL[0] + lr * sc_SL * 0.95, cSL[1]), (cSR[0] - lr * sc_SR * 0.95, cSR[1])], gcol, 2.0)
    elif gl in ("cool_shades", "aviators", "heart_shades"):
        for c, sc in ((cSL, sc_SL), (cSR, sc_SR)):
            w, hh = lr * 1.12 * sc, lr * (0.72 if gl == "cool_shades" else 0.92)
            if gl == "heart_shades":
                p.fill_shaded_poly([(c[0], c[1] + hh * 0.9), (c[0] - w, c[1] - hh * 0.2), (c[0] - w * 0.5, c[1] - hh * 0.85), (c[0], c[1] - hh * 0.35), (c[0] + w * 0.5, c[1] - hh * 0.85), (c[0] + w, c[1] - hh * 0.2)],
                                   (95, 70, 235), outline_color=(245, 245, 250), outline_w=2.0, shade=0.0, rim=0.2)
            else:
                p.fill_shaded_poly([(c[0] - w, c[1] - hh * 0.7), (c[0] + w, c[1] - hh * 0.7), (c[0] + w * 0.85, c[1] + hh), (c[0] - w * 0.85, c[1] + hh)],
                                   (28, 28, 34), outline_color=gcol, outline_w=2.0, shade=0.0, rim=0.2)
                p.draw_stroke([(c[0] - w * 0.45, c[1] - hh * 0.35), (c[0] + w * 0.1, c[1] + hh * 0.45)], (235, 240, 248), 2.2, alpha=160)
        p.draw_stroke([cSL, cSR], gcol, 2.6)
    elif gl in ("nerd_thick", "safety_goggles"):
        for c, sc in ((cSL, sc_SL), (cSR, sc_SR)):
            w, hh = lr * 1.04 * sc, lr * 0.84
            pts = [(c[0] - w, c[1] - hh), (c[0] + w, c[1] - hh), (c[0] + w, c[1] + hh), (c[0] - w, c[1] + hh)]
            if gl == "safety_goggles": p.fill_shaded_poly(pts, (240, 225, 165), outline_color=(220, 225, 230), outline_w=2.8, shade=0.0, rim=0.0, alpha=105)
            p.draw_stroke(pts + [pts[0]], gcol, 3.6)
        p.draw_stroke([(cSL[0] + lr * sc_SL, cSL[1]), (cSR[0] - lr * sc_SR, cSR[1])], gcol, 3.4)
    elif gl == "monocle":
        p.fill_shaded_ellipse(near_c, (lr, lr), 0.0, (240, 235, 200), outline_w=0.0, shade=0.0, rim=0.0, alpha=70)
        p.draw_stroke([(near_c[0] + math.cos(k * math.pi / 9) * lr, near_c[1] + math.sin(k * math.pi / 9) * lr) for k in range(19)], (45, 195, 235), 2.2)
        p.draw_stroke([(near_c[0] + ear_side * lr * 0.8, near_c[1] + lr * 0.5), (near_c[0] + ear_side * lr * 1.1, near_c[1] + lr * 2.3)], (45, 195, 235), 1.5)
    elif gl == "visor":
        p.fill_shaded_poly([(cSL[0] - lr * 1.1, cSL[1] - lr * 0.55), (cSR[0] + lr * 1.1, cSR[1] - lr * 0.55),
                            (cSR[0] + lr * 1.0, cSR[1] + lr * 0.55), (cSL[0] - lr * 1.0, cSL[1] + lr * 0.55)],
                           (255, 195, 55), outline_color=gcol, outline_w=2.0, shade=0.0, rim=0.25, alpha=175)


def draw_hat(p: Painter, cfg: CharacterConfig, sk: SkeletonFrame, pose: RigPose) -> None:
    hat = cfg.outfit.hat
    if not hat: return
    h, rx, ry, hc, hb = sk.head, cfg.body.head_rx, cfg.body.head_ry, cfg.outfit.hat_color, pose.hair_bounce * 2.5
    hy_off = min(0.0, (cfg.body.eye_y_ratio + 0.16) * ry * 0.85) - ry * 0.06
    hp = lambda x, y, par=0.0: h.pt_dir(x, y + hy_off, par)
    hpoly = lambda pts, par=0.0: h.poly_dir([(x, y + hy_off) for x, y in pts], par)
    hsk = lambda pts: h.poly_skull([(x, y + hy_off) for x, y in pts])

    if hat == "plumber_cap":
        p.fill_shaded_poly(hsk([(-rx * 0.96, -ry * 0.50), (-rx * 0.92, -ry * 1.04), (-rx * 0.25, -ry * 1.32 + hb), (rx * 0.62, -ry * 1.20 + hb), (rx * 0.94, -ry * 0.58)]), hc)
        p.fill_shaded_poly(hpoly([(rx * 0.08, -ry * 0.58), (rx * 1.22, -ry * 0.48), (rx * 1.18, -ry * 0.34), (rx * 0.12, -ry * 0.42)], 0.45), cel_shadow_bgr(hc, 0.25))
        ec = hp(rx * 0.32, -ry * 0.92 + hb * 0.5, 0.55); p.fill_shaded_circle(ec, rx * 0.22, (248, 248, 250), outline_w=1.6, shade=0.06)
        em = (cfg.outfit.hat_emblem or "L")[0]
        p.draw_stroke([(ec[0] - 2.5, ec[1] - 4.5), (ec[0] - 2.5, ec[1] + 4.0), (ec[0] + 3.2, ec[1] + 4.0)] if em == "L" else
                      [(ec[0] - 4, ec[1] + 4), (ec[0] - 3, ec[1] - 4), (ec[0], ec[1] + 1), (ec[0] + 3, ec[1] - 4), (ec[0] + 4, ec[1] + 4)], hc, 2.3)
    elif hat == "beanie":
        p.fill_shaded_poly(hsk([(-rx * 0.96, -ry * 0.46), (-rx * 0.84, -ry * 1.04), (0, -ry * 1.26 + hb), (rx * 0.84, -ry * 1.02), (rx * 0.94, -ry * 0.44)]), hc)
        p.fill_shaded_poly(hsk([(-rx * 1.02, -ry * 0.54), (rx * 1.00, -ry * 0.54), (rx * 0.98, -ry * 0.34), (-rx * 1.00, -ry * 0.34)]), shade_bgr(hc, 0.18))
        p.fill_shaded_circle(h.skull_pt(0, -ry * 1.32 + hy_off + hb), rx * 0.20, shade_bgr(hc, 0.22))
    elif hat == "top_hat":
        p.fill_shaded_poly(hsk([(-rx * 0.70, -ry * 0.68), (-rx * 0.78, -ry * 1.48), (rx * 0.78, -ry * 1.48), (rx * 0.70, -ry * 0.68)]), hc)
        p.fill_shaded_poly(hsk([(-rx * 0.71, -ry * 0.86), (rx * 0.71, -ry * 0.86), (rx * 0.70, -ry * 0.68), (-rx * 0.70, -ry * 0.68)]), (48, 48, 210), outline_w=1.4)
        p.fill_shaded_poly(hsk([(-rx * 1.16, -ry * 0.68), (rx * 1.16, -ry * 0.68), (rx * 1.10, -ry * 0.52), (-rx * 1.10, -ry * 0.52)]), hc)
    elif hat == "crown":
        p.fill_shaded_poly(hsk([(-rx * 0.58, -ry * 0.86), (-rx * 0.66, -ry * 1.38), (-rx * 0.30, -ry * 1.08), (0, -ry * 1.46), (rx * 0.30, -ry * 1.08), (rx * 0.66, -ry * 1.38), (rx * 0.58, -ry * 0.86)]), (45, 210, 248))
        p.fill_shaded_circle(h.skull_pt(0, -ry * 1.00 + hy_off), 3.6, (50, 50, 225))
    elif hat == "wizard_hat":
        p.fill_shaded_poly(hpoly([(-rx * 0.78, -ry * 0.58), (-rx * 0.30, -ry * 1.62 + hb), (-rx * 0.68, -ry * 1.50 + hb), (rx * 0.14, -ry * 1.44), (rx * 0.78, -ry * 0.58)]), hc)
        p.fill_shaded_poly(hsk([(-rx * 1.24, -ry * 0.60), (rx * 1.24, -ry * 0.60), (rx * 1.16, -ry * 0.44), (-rx * 1.16, -ry * 0.44)]), hc)
        p.fill_shaded_circle(hp(rx * 0.10, -ry * 0.96), 3.6, (55, 225, 248), outline_w=1.0)
    elif hat == "propeller_cap":
        p.fill_shaded_poly(hsk([(-rx * 0.90, -ry * 0.54), (-rx * 0.72, -ry * 1.04), (0, -ry * 1.18), (rx * 0.72, -ry * 1.04), (rx * 0.90, -ry * 0.54)]), hc)
        p.fill_shaded_poly(hpoly([(rx * 0.1, -ry * 0.56), (rx * 1.18, -ry * 0.46), (rx * 1.12, -ry * 0.34), (rx * 0.1, -ry * 0.42)]), (45, 200, 245))
        hub = h.skull_pt(0, -ry * 1.28 + hy_off); p.draw_stroke([h.skull_pt(0, -ry * 1.18 + hy_off), hub], p.shading.ink_color, 2.4)
        p.fill_shaded_ellipse((hub[0] - 11, hub[1]), (11, 3), 0, (50, 210, 248)); p.fill_shaded_ellipse((hub[0] + 11, hub[1]), (11, 3), 0, (55, 65, 235)); p.fill_shaded_circle(hub, 3.2, (235, 235, 240))
    elif hat == "fedora":
        p.fill_shaded_poly(hsk([(-rx * 0.76, -ry * 0.64), (-rx * 0.60, -ry * 1.16), (0, -ry * 1.10), (rx * 0.60, -ry * 1.16), (rx * 0.76, -ry * 0.62)]), hc)
        p.fill_shaded_poly(hsk([(-rx * 1.18, -ry * 0.62), (rx * 1.18, -ry * 0.62), (rx * 1.12, -ry * 0.48), (-rx * 1.12, -ry * 0.48)]), hc)
    elif hat == "headband":
        p.fill_shaded_poly(hsk([(-rx * 0.94, -ry * 0.58), (rx * 0.94, -ry * 0.58), (rx * 0.90, -ry * 0.40), (-rx * 0.90, -ry * 0.40)]), hc)
    elif hat == "headphones":
        p.draw_stroke([h.skull_pt(math.cos(math.radians(d)) * rx * 1.04, math.sin(math.radians(d)) * ry * 1.04) for d in range(180, 361, 15)], (48, 48, 56), 4.8)
        p.fill_shaded_ellipse(h.skull_pt(-h.dir_sign * rx * 0.96, ry * 0.02), (rx * 0.24, ry * 0.32), 0, hc)
    elif hat == "halo":
        c = h.skull_pt(0, -ry * 1.32 + hy_off + hb)
        p.draw_stroke([(c[0] + math.cos(k * math.pi / 10) * rx * 0.65, c[1] + math.sin(k * math.pi / 10) * ry * 0.18) for k in range(21)], (60, 232, 255), 4.5)
    elif hat == "cowboy_hat":
        p.fill_shaded_poly(hsk([(-rx * 0.72, -ry * 0.60), (-rx * 0.55, -ry * 1.24), (0, -ry * 1.10), (rx * 0.55, -ry * 1.24), (rx * 0.72, -ry * 0.60)]), hc)
        p.fill_shaded_poly(hsk([(-rx * 1.38, -ry * 0.70), (-rx * 1.08, -ry * 0.56), (rx * 1.08, -ry * 0.56), (rx * 1.38, -ry * 0.70), (rx * 1.20, -ry * 0.44), (-rx * 1.20, -ry * 0.44)]), hc)
    elif hat == "pirate_hat":
        p.fill_shaded_poly(hsk([(-rx * 1.22, -ry * 0.54), (-rx * 0.58, -ry * 1.22), (0, -ry * 1.28), (rx * 0.58, -ry * 1.22), (rx * 1.22, -ry * 0.54), (rx * 0.92, -ry * 0.44), (-rx * 0.92, -ry * 0.44)]), hc)
        p.fill_shaded_circle(h.skull_pt(0, -ry * 0.88 + hy_off), 6.0, (244, 244, 248))
    elif hat == "chef_hat":
        p.fill_shaded_poly(hsk([(-rx * 0.76, -ry * 0.58), (-rx * 0.76, -ry * 0.94), (rx * 0.76, -ry * 0.94), (rx * 0.76, -ry * 0.58)]), (248, 248, 252))
        for ox, oy, cr in [(-0.42, -1.14, 0.40), (0.0, -1.28, 0.48), (0.42, -1.14, 0.40)]: p.fill_shaded_circle(h.skull_pt(rx * ox, ry * oy + hy_off), rx * cr, (248, 248, 252))
    elif hat == "santa_hat":
        p.fill_shaded_poly(hpoly([(-rx * 0.92, -ry * 0.54), (-rx * 0.30, -ry * 1.36), (rx * 0.82, -ry * 1.14 + hb), (rx * 0.92, -ry * 0.54)]), (48, 48, 215))
        p.fill_shaded_poly(hsk([(-rx * 1.00, -ry * 0.62), (rx * 1.00, -ry * 0.62), (rx * 0.96, -ry * 0.42), (-rx * 0.96, -ry * 0.42)]), (248, 248, 252))
        p.fill_shaded_circle(hp(rx * 0.88, -ry * 1.10 + hb), rx * 0.20, (248, 248, 252))
    elif hat == "party_hat":
        p.fill_shaded_poly(hsk([(-rx * 0.62, -ry * 0.58), (0.0, -ry * 1.54 + hb), (rx * 0.62, -ry * 0.58)]), hc)
        p.fill_shaded_circle(h.skull_pt(0.0, -ry * 1.58 + hy_off + hb), 6.0, (55, 225, 250))
    elif hat == "baseball_cap":
        p.fill_shaded_poly(hsk([(-rx * 0.94, -ry * 0.52), (-rx * 0.76, -ry * 1.12), (0, -ry * 1.22), (rx * 0.76, -ry * 1.12), (rx * 0.94, -ry * 0.52)]), hc)
        p.fill_shaded_poly(hpoly([(rx * 0.10, -ry * 0.56), (rx * 1.26, -ry * 0.46), (rx * 1.20, -ry * 0.34), (rx * 0.14, -ry * 0.42)], 0.45), cel_shadow_bgr(hc, 0.22))
    elif hat == "helmet":
        p.fill_shaded_poly(hsk([(-rx * 0.26, -ry * 1.18), (-rx * 0.05, -ry * 1.54), (rx * 0.36, -ry * 1.46), (rx * 0.22, -ry * 1.12)]), (48, 48, 215))
        p.fill_shaded_poly(hsk([(-rx * 1.06, ry * 0.10), (-rx * 1.02, -ry * 0.68), (-rx * 0.54, -ry * 1.14), (0, -ry * 1.20),
                                (rx * 0.54, -ry * 1.14), (rx * 1.02, -ry * 0.68), (rx * 1.06, ry * 0.10), (rx * 0.84, -ry * 0.46), (0.0, -ry * 0.52), (-rx * 0.84, -ry * 0.46)]), hc)


def draw_prop(p: Painter, wrist: Pt, ang_deg: float, prop_name: str, mirror_t: float) -> None:
    m = 1.0 if mirror_t >= 0 else -1.0
    ppt = lambda fwd, up: rot_pt((wrist[0] + fwd, wrist[1] - up * m), wrist, ang_deg)
    up_ang = (ang_deg - 90.0) * 0.35 + (18.0 * m if prop_name in ("sword", "wand", "hammer") else 0.0)
    upt = lambda fwd, up: rot_pt((wrist[0] + fwd * m, wrist[1] - up), wrist, up_ang)
    if prop_name == "mic": p.draw_stroke([upt(4, -4), upt(8, 18)], (45, 45, 52), 4.5); p.fill_shaded_circle(upt(9, 24), 7.5, (145, 145, 155))
    elif prop_name == "coffee_mug": p.fill_shaded_poly([upt(2, -4), upt(18, -4), upt(18, 12), upt(2, 12)], (242, 244, 248)); p.draw_stroke([upt(2, 12), upt(18, 12)], (52, 76, 120), 3.0)
    elif prop_name == "wand":
        p.draw_stroke([upt(2, -4), upt(6, 36)], (48, 72, 145), 3.4); tip = upt(6, 42)
        p.fill_shaded_poly([(tip[0] + math.cos(math.radians(k * 36 - 90)) * (9 if k % 2 == 0 else 4), tip[1] + math.sin(math.radians(k * 36 - 90)) * (9 if k % 2 == 0 else 4)) for k in range(10)], (55, 228, 252))
    elif prop_name == "sword":
        p.draw_stroke([upt(3, -8), upt(3, 10)], (72, 62, 55), 4.0); p.draw_stroke([upt(-5, 10), upt(11, 10)], (45, 205, 240), 4.0)
        p.fill_shaded_poly([upt(0, 12), upt(6, 12), upt(5, 48), upt(3, 56), upt(1, 48)], (220, 226, 234))
    elif prop_name == "phone":
        p.fill_shaded_poly([upt(2, -2), upt(15, -2), upt(15, 22), upt(2, 22)], (32, 32, 38))
        p.fill_shaded_poly([upt(4, 1), upt(13, 1), upt(13, 19), upt(4, 19)], (235, 205, 130), outline_w=0.0, shade=0.0, rim=0.0)
    elif prop_name == "hammer":
        p.draw_stroke([upt(3, -6), upt(5, 32)], (55, 102, 162), 4.2); p.fill_shaded_poly([upt(-6, 30), upt(18, 30), upt(18, 42), upt(-6, 42)], (148, 152, 160))
    elif prop_name == "guitar":
        p.fill_shaded_ellipse(ppt(-12, -10), (18.0, 14.0), ang_deg, (42, 118, 222)); p.fill_shaded_ellipse(ppt(6, -6), (13.0, 11.0), ang_deg, (42, 118, 222))
        p.fill_shaded_circle(ppt(-4, -8), 5.2, (36, 26, 24), outline_w=1.3); p.draw_stroke([ppt(8, -4), ppt(44, 16)], (52, 82, 135), 5.5)
        p.fill_shaded_poly([ppt(42, 13), ppt(52, 18), ppt(49, 24), ppt(39, 19)], (38, 32, 30)); p.draw_stroke([ppt(-18, -12), ppt(44, 16)], (220, 224, 230), 1.1)
    elif prop_name == "sign":
        p.draw_stroke([upt(5, -6), upt(5, 24)], (70, 105, 155), 4.0); p.fill_shaded_poly([upt(-22, 22), upt(32, 22), upt(32, 54), upt(-22, 54)], (232, 244, 250))
    elif prop_name == "book":
        p.fill_shaded_poly([ppt(-2, -6), ppt(22, -6), ppt(24, 16), ppt(0, 16)], (55, 95, 205)); p.fill_shaded_poly([ppt(1, -4), ppt(20, -4), ppt(21, 13), ppt(2, 13)], (245, 244, 238), outline_w=1.0)
    elif prop_name == "laptop":
        p.fill_shaded_poly([upt(0, -2), upt(24, -2), upt(28, 3), upt(4, 3)], (175, 180, 190))
        p.fill_shaded_poly([upt(2, -2), upt(18, -2), upt(15, 20), upt(-1, 20)], (145, 150, 162))
        p.fill_shaded_poly([upt(3, 1), upt(16, 1), upt(14, 18), upt(1, 18)], (235, 210, 120), outline_w=0.0, shade=0.0, rim=0.0)
    elif prop_name == "balloon":
        top = (wrist[0] + 6 * m, wrist[1] - 58); p.draw_stroke([wrist, (wrist[0] + 3 * m, wrist[1] - 28), top], (95, 95, 105), 1.6); p.fill_shaded_ellipse(top, (15.0, 19.0), 0.0, (75, 85, 240))
    elif prop_name == "pizza":
        p.fill_shaded_poly([upt(2, 0), upt(26, 8), upt(16, 22)], (75, 205, 245)); p.draw_stroke([upt(26, 8), upt(16, 22)], (65, 120, 195), 4.0); p.fill_shaded_circle(upt(14, 10), 2.8, (48, 48, 210), outline_w=0.8)
    elif prop_name == "umbrella":
        top = upt(4, 48); p.draw_stroke([upt(4, -6), top], (45, 45, 52), 3.2)
        p.fill_shaded_poly([(top[0] - 28, top[1] + 6), (top[0] - 14, top[1] - 14), top, (top[0] + 14, top[1] - 14), (top[0] + 28, top[1] + 6)], (52, 72, 225))
    elif prop_name == "flag":
        p.draw_stroke([upt(4, -6), upt(4, 48)], (165, 170, 180), 3.2); p.fill_shaded_poly([upt(4, 48), upt(34, 43), upt(34, 24), upt(4, 28)], (55, 75, 235))


# =============================================================================
# 7. CHARACTER RENDERER, 25 LOVABLE STYLES, CHARACTER BUILDER & RANDOMIZER
# =============================================================================

class Character:
    """Unified DRY Studio Character Rig & Renderer across 25+ built-in & custom visual styles."""

    def __init__(self, config: CharacterConfig):
        self.config = config

    def copy(self) -> "Character": return Character(copy.deepcopy(self.config))

    def set_outfit(self, **kwargs) -> "Character":
        for k, v in kwargs.items():
            if hasattr(self.config.outfit, k): setattr(self.config.outfit, k, v)
            else: raise ValueError(f"Unknown Outfit field: {k}")
        return self

    def head_top_y(self, pose: Optional[RigPose] = None) -> float:
        p = pose or RigPose(); sk = solve_skeleton(self.config, p); b = self.config.body
        extra = b.head_ry * (1.28 if self.config.has_ears == "bunny_long" else (0.90 if self.config.outfit.hat in ("wizard_hat", "party_hat", "top_hat", "chef_hat", "santa_hat") else (0.62 if self.config.outfit.hat or self.config.hair_style != "none" else 0.25)))
        return sk.head.center[1] - b.head_ry - extra

    def bubble_anchor(self, pose: RigPose) -> Pt:
        return (pose.x, pose.y + self.head_top_y(pose) * pose.scale - 14.0 * pose.scale)

    def render_sprite(self, pose: RigPose, ssaa: int = 2, sprite_w: int = 300,
                      sprite_h: Optional[int] = None, world_light_dir: Optional[Pt] = None) -> Tuple[np.ndarray, Tuple[int, int]]:
        sh = copy.copy(self.config.shading)
        if world_light_dir is not None:
            ln = math.hypot(*world_light_dir)
            if ln > 1e-5: sh.light_dir = (world_light_dir[0] / ln, world_light_dir[1] / ln)
        anchor_bot = 46.0 * pose.scale; sk = solve_skeleton(self.config, pose); m = sk.mirror_t
        if sprite_h is None:
            sprite_h = max(310, int(round((-sk.head.center[1] + self.config.body.head_ry * 2.45 + max(0.0, pose.elevation) + 60.0) * pose.scale)))
        painter = Painter(sprite_w, sprite_h, 0.0, 0.0, scale=pose.scale, ssaa=ssaa, shading=sh, anchor_bottom_px=anchor_bot)
        elev = max(0.0, pose.elevation); sh_sc = clamp(1.0 - elev / 220.0, 0.25, 1.0)
        painter.draw_ground_shadow(0.0, 3.0, max(28.0, self.config.body.hip_w * 1.15) * sh_sc, 9.0 * sh_sc, alpha=int(clamp(96 * sh_sc, 18, 98)))
        draw_back_accessories(painter, self.config, sk, pose)
        draw_tail(painter, self.config, sk, pose)
        draw_leg_and_pants(painter, self.config, sk.hip_L, sk.knee_L, sk.ankle_L, sk.foot_ang_L, m, False)
        draw_arm_and_sleeve(painter, self.config, sk.shoulder_L, sk.elbow_L, sk.wrist_L, sk.arm_ang_L, pose.arm_L.hand_pose, self.config.outfit.prop_L, m, False)
        draw_torso_and_top(painter, self.config, sk, pose)
        draw_leg_and_pants(painter, self.config, sk.hip_R, sk.knee_R, sk.ankle_R, sk.foot_ang_R, m, True)
        draw_hair(painter, self.config, sk, pose, layer="back")
        draw_ears(painter, self.config, sk, pose, True)
        draw_head_base(painter, self.config, sk)
        draw_face_fx(painter, self.config, sk, pose.face)
        draw_eyes(painter, self.config, sk, pose.face)
        draw_nose_and_mustache(painter, self.config, sk, pose.face)
        draw_mouth(painter, self.config, sk, pose.face)
        draw_ears(painter, self.config, sk, pose, False)
        draw_hair(painter, self.config, sk, pose, layer="front")
        draw_brows(painter, self.config, sk, pose.face)
        draw_glasses(painter, self.config, sk)
        draw_hat(painter, self.config, sk, pose)
        draw_arm_and_sleeve(painter, self.config, sk.shoulder_R, sk.elbow_R, sk.wrist_R, sk.arm_ang_R, pose.arm_R.hand_pose, self.config.outfit.prop_R, m, True)
        return painter.downsample(), (int(round(sprite_w * 0.5)), int(round(sprite_h - anchor_bot)))

    def draw_onto(self, frame_bgr: np.ndarray, pose: RigPose, ssaa: int = 2, world_light_dir: Optional[Pt] = None) -> None:
        sw = max(240, int(round(300 * pose.scale)))
        sprite, (ax, ay) = self.render_sprite(pose, ssaa=ssaa, sprite_w=sw, sprite_h=None, world_light_dir=world_light_dir)
        composite_rgba_onto_bgr(frame_bgr, sprite, int(round(pose.x)) - ax, int(round(pose.y)) - ay)


def _body(arch: str = "cartoon", **kw) -> BodyProfile:
    b = copy.copy(BODY_ARCHETYPES[arch])
    for k, v in kw.items(): setattr(b, k, v)
    return b


def _out(**kw) -> Outfit:
    o = Outfit()
    for k, v in kw.items(): setattr(o, k, hex_bgr(v) if isinstance(v, str) and v.startswith("#") else v)
    return o


def _mk_style(st: str, n: str, skin: str, hair_c: str = "#2D2018", hair: str = "none", iris: str = "#2869B4",
              arch: str = "cartoon", body_kw: Optional[Dict[str, Any]] = None, out_kw: Optional[Dict[str, Any]] = None,
              sh_kw: Optional[Dict[str, Any]] = None, **cfg_kw) -> CharacterConfig:
    kw = {k: (hex_bgr(v) if isinstance(v, str) and v.startswith("#") else v) for k, v in cfg_kw.items()}
    return CharacterConfig(st, n, hex_bgr(skin), hex_bgr(hair_c), hair, hex_bgr(iris), body=_body(arch, **(body_kw or {})),
                           outfit=_out(**(out_kw or {})), shading=ShadingStyle(**(sh_kw or {})), **kw)


CHARACTER_STYLES: Dict[str, Callable[[str], CharacterConfig]] = {
    "luigi_cartoon": lambda n="Luigi-Style Plumber": _mk_style(
        "luigi_cartoon", n, "#F7C7A3", "#5A341C", "plumber_side", "#3688D8",
        body_kw=dict(head_rx=42, head_ry=46, torso_h=58, leg_thigh_len=30, leg_shin_len=30, foot_len=24, foot_h=12,
                     hand_style="gloved_4", belly_bulge=4, eye_y_ratio=-0.12, eye_sep_ratio=0.33, eye_rx=9.6, eye_ry=12.8, nose_y_ratio=0.14, mouth_y_ratio=0.56),
        out_kw=dict(hat="plumber_cap", hat_color="#269E3B", hat_emblem="L", top="overalls", top_color="#2AA840", top_accent="#F5D33B",
                    bottom="overalls_legs", bottom_color="#285BB8", shoes="boots", shoe_color="#6E3E22"),
        eye_style="luigi_oval", has_mustache=True, facial_hair="mustache", mustache_color="#3B2112"),
    "simpsons_cartoon": lambda n="Springfield Sitcom": _mk_style(
        "simpsons_cartoon", n, "#FED41D", "#FED41D", "spiky_crown", "#1A1A1A",
        body_kw=dict(head_rx=39, head_ry=47, head_shape="simpson_cyl", torso_h=54, leg_thigh_len=27, leg_shin_len=27,
                     belly_bulge=7, eye_y_ratio=-0.06, eye_sep_ratio=0.35, eye_rx=12.2, eye_ry=12.6, nose_y_ratio=0.14, mouth_y_ratio=0.50),
        out_kw=dict(top="tshirt", top_color="#EC5333", bottom="shorts", bottom_color="#2F64B8", shoes="sneakers", shoe_color="#3060C0"),
        sh_kw=dict(outline_mode="clean", shade_strength=0.18, rim_strength=0.12), eye_style="simpsons_touch"),
    "family_guy_cartoon": lambda n="Quahog Sitcom Dad": _mk_style(
        "family_guy_cartoon", n, "#F4C8AE", "#5D3B24", "family_swoop", "#222226", "chunky",
        body_kw=dict(head_rx=46, head_ry=47, neck_len=4, neck_w=19, torso_h=56, shoulder_w=30, chest_w=34, waist_w=38, hip_w=36,
                     belly_bulge=14, eye_y_ratio=-0.14, eye_sep_ratio=0.33, eye_rx=11.0, eye_ry=11.0, nose_y_ratio=0.06, mouth_y_ratio=0.42),
        out_kw=dict(glasses="round_wire", glasses_color="#26262A", top="tshirt", top_color="#F5F6F8", bottom="slacks", bottom_color="#2E7D3E",
                    shoes="loafers", shoe_color="#5A3A24", belt=True),
        sh_kw=dict(outline_mode="clean", outline_w=2.7, shade_strength=0.16, rim_strength=0.10), eye_style="family_guy_lidded"),
    "beatles_cartoon": lambda n="60s Mod Musician": _mk_style(
        "beatles_cartoon", n, "#F5D0B5", "#3A2418", "moptop", "#322620", "lanky",
        out_kw=dict(glasses="round_tinted", glasses_color="#36302C", glasses_tint="#9CE2F8", top="mod_coat", top_color="#E84A4A",
                    top_accent="#F5D142", bottom="slacks", bottom_color="#2D6B8E", shoes="boots", shoe_color="#2B2220"),
        eye_style="beatles_mod"),
    "looney_cartoon": lambda n="Golden Age Hare": _mk_style(
        "looney_cartoon", n, "#A7ACB4", "#444852", "none", "#3B84C8",
        body_kw=dict(head_rx=42, head_ry=43, head_shape="looney_cheek", torso_h=52, leg_thigh_len=27, leg_shin_len=27, arm_curve=0.65,
                     leg_curve=0.45, hand_scale=1.24, hand_style="gloved_4", foot_len=28, foot_h=12, eye_y_ratio=-0.12, eye_rx=10.6, eye_ry=13.4),
        out_kw=dict(top="none", bottom="none", shoes="barefoot"),
        eye_style="looney_glossy", has_ears="bunny_long", has_tail="bunny_puff", secondary_fur_color="#F2F2F4"),
    "minecraft_voxel": lambda n="Voxel Crafter": _mk_style(
        "minecraft_voxel", n, "#C89474", "#4A2F1D", "pixel_hair", "#5A49B8", "voxel",
        out_kw=dict(top="tshirt", top_color="#1BA5B8", bottom="jeans", bottom_color="#3B479C", shoes="boots", shoe_color="#6E6E74"),
        sh_kw=dict(outline_mode="pixel", outline_w=1.8, shade_strength=0.0, rim_strength=0.0, ambient_blush=0.0, eye_gloss=False),
        eye_style="minecraft_pixel", mouth_style="pixel", has_ears="none"),
    "pepe_meme": lambda n="Pepe the Frog": _mk_style(
        "pepe_meme", n, "#62A84D", "#366628", "none", "#222620",
        body_kw=dict(head_rx=48, head_ry=44, head_shape="pepe_frog", torso_h=52, leg_thigh_len=26, leg_shin_len=26,
                     hand_style="frog_web", eye_y_ratio=-0.42, eye_sep_ratio=0.35, eye_rx=12.0, eye_ry=9.6, nose_y_ratio=-0.02, mouth_y_ratio=0.36),
        out_kw=dict(top="tshirt", top_color="#386CC8", bottom="jeans", bottom_color="#2C3548", shoes="sneakers", shoe_color="#445478", belt=True),
        sh_kw=dict(ambient_blush=0.0), lip_color="#B87462", eye_style="pepe_heavy", mouth_style="pepe_lips", has_ears="none"),
    "shiba_meme": lambda n="Doge Shiba": _mk_style(
        "shiba_meme", n, "#DE9A42", "#A86824", "none", "#201814",
        body_kw=dict(head_rx=46, head_ry=43, head_shape="shiba", torso_h=50, leg_thigh_len=24, leg_shin_len=24,
                     hand_style="paw", eye_y_ratio=-0.14, eye_sep_ratio=0.36, eye_rx=9.8, eye_ry=8.6, nose_y_ratio=0.14, mouth_y_ratio=0.42),
        out_kw=dict(top="hoodie", top_color="#D95B38", top_accent="#FAF0DF", bottom="jeans", bottom_color="#485C8A", shoes="sneakers", shoe_color="#D95B38"),
        eye_style="shiba_almond", mouth_style="shiba_muzzle", has_ears="shiba", has_tail="shiba_curl", secondary_fur_color="#FAF0DF"),
    "wimpy_stick": lambda n="Notebook Sketch Kid": _mk_style(
        "wimpy_stick", n, "#FBF9F4", "#1A1A1E", "wimpy_3hairs", "#1A1A1E", "stick",
        out_kw=dict(top="tshirt", top_color="#F5F4EE", bottom="shorts", bottom_color="#26262C", shoes="sneakers", shoe_color="#26262C",
                    accessory="backpack", acc_color="#28282E"),
        sh_kw=dict(outline_mode="sketch", outline_w=2.4, ink_color=(22, 22, 26), shade_strength=0.06, rim_strength=0.0, sketch_jitter=0.14, ambient_blush=0.0),
        eye_style="wimpy_dot"),
    "rubberhose_1930": lambda n="1930s Inkblot": _mk_style(
        "rubberhose_1930", n, "#1D1B1A", "#1D1B1A", "none", "#1D1B1A",
        body_kw=dict(head_rx=44, head_ry=42, head_shape="rubber_mask", torso_h=48, leg_thigh_len=26, leg_shin_len=26,
                     arm_r_upper=5.4, arm_r_mid=5.4, arm_r_wrist=5.4, arm_curve=0.98, leg_r_top=5.8, leg_r_mid=5.8, leg_r_ankle=5.8, leg_curve=0.85,
                     hand_scale=1.24, hand_style="gloved_4", foot_len=26, foot_h=12, eye_y_ratio=-0.14, eye_sep_ratio=0.30, eye_rx=9.6, eye_ry=12.8, nose_y_ratio=0.10),
        out_kw=dict(top="none", bottom="shorts", bottom_color="#B8322E", shoes="cartoon_big", shoe_color="#D9A83B"),
        sh_kw=dict(outline_mode="inkblot", shade_strength=0.16, rim_strength=0.14, ambient_blush=0.0),
        eye_style="rubberhose_pie", has_ears="bear", secondary_fur_color="#F3ECE0"),
    "cutout_paper": lambda n="Paper Cutout Kid": _mk_style(
        "cutout_paper", n, "#FAD4B8", "#3E281C", "none", "#18181C",
        body_kw=dict(head_rx=49, head_ry=47, head_shape="cutout_round", neck_len=0, torso_h=44, shoulder_w=27, chest_w=29, waist_w=31, hip_w=30,
                     arm_upper_len=20, arm_fore_len=19, arm_curve=0.20, hand_style="mitten", leg_thigh_len=16, leg_shin_len=16,
                     leg_r_top=9.5, leg_r_mid=9.0, leg_r_ankle=8.5, leg_curve=0.10, foot_len=18, foot_h=8,
                     eye_y_ratio=-0.04, eye_sep_ratio=0.27, eye_rx=11.6, eye_ry=14.4, mouth_y_ratio=0.46),
        out_kw=dict(hat="beanie", hat_color="#356AC8", top="parka", top_color="#D94238", top_accent="#E5D53B", bottom="slacks", bottom_color="#2D3B55", shoes="boots", shoe_color="#242428"),
        sh_kw=dict(outline_mode="cutout", outline_w=1.8, shade_strength=0.08, rim_strength=0.0, paper_shadow=True, eye_gloss=False),
        eye_style="cutout_oval", has_ears="none"),
    "anime_chibi": lambda n="Shonen Chibi Hero": _mk_style(
        "anime_chibi", n, "#FCE0CD", "#26356A", "anime_spiky", "#E05A2B", "chibi",
        out_kw=dict(top="hoodie", top_color="#2F4892", top_accent="#F5A623", bottom="jeans", bottom_color="#262A38", shoes="sneakers", shoe_color="#E0483E",
                    accessory="scarf", acc_color="#E64238"),
        sh_kw=dict(outline_w=2.1, shade_strength=0.26, rim_strength=0.22), eye_style="anime_glossy"),
    "robo_mech": lambda n="OLED Mech Bot": _mk_style(
        "robo_mech", n, "#C4CED8", "#42C2FF", "none", "#42C2FF",
        body_kw=dict(head_rx=44, head_ry=40, head_shape="robo_visor", torso_h=54, arm_curve=0.10, leg_curve=0.08,
                     hand_style="robo_claw", eye_y_ratio=-0.08, eye_rx=9.6, eye_ry=9.0, mouth_y_ratio=0.34),
        out_kw=dict(top="superhero", top_color="#4478A8", top_accent="#42E2FF", bottom="slacks", bottom_color="#526070", shoes="boots", shoe_color="#35404E"),
        sh_kw=dict(outline_mode="clean", shade_strength=0.28, rim_strength=0.26, ambient_blush=0.0), eye_style="robo_led", mouth_style="robo_wave", has_ears="none"),
    "scientist": lambda n="Mad Scientist": _mk_style(
        "scientist", n, "#F8D4BA", "#E4E6EC", "afro", "#3A7AC8",
        body_kw=dict(mouth_y_ratio=0.54, nose_y_ratio=0.15),
        out_kw=dict(glasses="safety_goggles", top="lab_coat", top_color="#F2F4F8", bottom="slacks", bottom_color="#3C4A5E", shoes="loafers", shoe_color="#2C2C32", belt=True),
        facial_hair="mustache", mustache_color="#D2D4DC"),
    "pirate": lambda n="Captain Pirate": _mk_style(
        "pirate", n, "#E6B08A", "#2C1C16", "long_wavy", "#2C221E", "heroic",
        out_kw=dict(hat="pirate_hat", hat_color="#28242C", top="vest", top_color="#B83238", top_accent="#F5EFE6", bottom="slacks", bottom_color="#2A2D38",
                    shoes="boots", shoe_color="#4A2E1E", belt=True, prop_R="sword"),
        facial_hair="goatee", mustache_color="#2C1C16", face_detail="cheek_scar"),
    "ninja": lambda n="Shadow Ninja": _mk_style(
        "ninja", n, "#F4C8AE", "#1E202A", "anime_spiky", "#C83232", "heroic",
        out_kw=dict(hat="headband", hat_color="#D43434", top="tshirt", top_color="#242632", bottom="sweatpants", bottom_color="#20222C",
                    shoes="boots", shoe_color="#181820", accessory="scarf", acc_color="#D43434", prop_R="sword"),
        eye_style="anime_glossy"),
    "cat_character": lambda n="Cool Cat": _mk_style(
        "cat_character", n, "#F49F4E", "#C87228", "none", "#44A852", "kid",
        out_kw=dict(top="hoodie", top_color="#3B82F6", top_accent="#F8FAFC", bottom="shorts", bottom_color="#334155", shoes="sneakers", shoe_color="#EF4444"),
        has_ears="cat", has_tail="cat_swish", mouth_style="shiba_muzzle"),
    "alien": lambda n="Cosmic Alien": _mk_style(
        "alien", n, "#8FE67A", "#329848", "none", "#1E1832", "lanky", body_kw=dict(head_rx=43, head_ry=48),
        out_kw=dict(glasses="visor", glasses_color="#263248", top="superhero", top_color="#7C3AED", top_accent="#38BDF8",
                    bottom="slacks", bottom_color="#312E81", shoes="boots", shoe_color="#38BDF8", accessory="jetpack"),
        sh_kw=dict(rim_strength=0.25, ambient_blush=0.14), has_ears="none"),
    "princess": lambda n="Royal Princess": _mk_style(
        "princess", n, "#FCE0CD", "#F2C14E", "long_wavy", "#3B82F6", "kid",
        out_kw=dict(hat="crown", top="dress", top_color="#EC4899", top_accent="#FBBF24", bottom="none", shoes="loafers", shoe_color="#F472B6", prop_R="wand"),
        eye_style="anime_glossy", face_detail="freckles"),
    "businessman": lambda n="Executive Suit": _mk_style(
        "businessman", n, "#D99B78", "#24201E", "family_swoop", "#3B2F2F",
        out_kw=dict(glasses="nerd_thick", top="suit", top_color="#334155", bottom="slacks", bottom_color="#1E293B", shoes="loafers", shoe_color="#1C1917",
                    accessory="tie", acc_color="#DC2626", belt=True, prop_L="phone"),
        facial_hair="stubble"),
    "gamer": lambda n="Pro Gamer": _mk_style(
        "gamer", n, "#F5C8A8", "#7C3AED", "curly", "#22C55E", "kid",
        out_kw=dict(hat="headphones", hat_color="#EF4444", top="hoodie", top_color="#1E1B4B", top_accent="#22D3EE", bottom="jeans", bottom_color="#334155",
                    shoes="sneakers", shoe_color="#8B5CF6", prop_L="coffee_mug"),
        face_detail="bandaid"),
    "chef": lambda n="Master Chef": _mk_style(
        "chef", n, "#F2C2A2", "#3A281E", "none", "#3E2B22", "chunky", body_kw=dict(mouth_y_ratio=0.52),
        out_kw=dict(hat="chef_hat", top="jacket", top_color="#F8FAFC", top_accent="#DC2626", bottom="slacks", bottom_color="#1F2937",
                    shoes="loafers", shoe_color="#111827", prop_R="pizza"),
        facial_hair="handlebar", mustache_color="#3A281E"),
    "superhero": lambda n="Captain Hero": _mk_style(
        "superhero", n, "#F6C4A4", "#1D4ED8", "family_swoop", "#2563EB", "heroic",
        out_kw=dict(top="superhero", top_color="#2563EB", top_accent="#FACC15", bottom="slacks", bottom_color="#1D4ED8", shoes="boots", shoe_color="#DC2626",
                    accessory="cape", acc_color="#DC2626", belt=True, belt_color="#FACC15")),
    "wizard": lambda n="Arcane Wizard": _mk_style(
        "wizard", n, "#F2C8B0", "#E2E8F0", "long_wavy", "#6366F1", "lanky",
        out_kw=dict(hat="wizard_hat", hat_color="#4338CA", top="sweater", top_color="#3730A3", top_accent="#FACC15",
                    bottom="slacks", bottom_color="#312E81", shoes="boots", shoe_color="#4C1D95", prop_R="wand"),
        facial_hair="full_beard", mustache_color="#E2E8F0"),
    "knight": lambda n="Iron Knight": _mk_style(
        "knight", n, "#F4C8A8", "#64748B", "none", "#38BDF8", "heroic",
        out_kw=dict(hat="helmet", hat_color="#94A3B8", top="jacket", top_color="#94A3B8", top_accent="#DC2626",
                    bottom="slacks", bottom_color="#64748B", shoes="boots", shoe_color="#475569", accessory="cape", acc_color="#B91C1C", prop_R="sword")),
}


def register_character_style(name: str, factory: Callable[[str], CharacterConfig]) -> None:
    CHARACTER_STYLES[name] = factory


class CharacterBuilder:
    def __init__(self, name: str = "CustomHero", base_style: Optional[str] = None):
        self._cfg = CHARACTER_STYLES[base_style](name) if (base_style and base_style in CHARACTER_STYLES) else \
                    CharacterConfig(style=name.lower().replace(" ", "_"), name=name, skin_color=hex_bgr("#F5C7A3"))

    def archetype(self, kind: str = "cartoon") -> "CharacterBuilder":
        if kind not in BODY_ARCHETYPES: raise ValueError(f"Unknown archetype '{kind}'")
        self._cfg.body = copy.copy(BODY_ARCHETYPES[kind]); return self

    def appearance(self, skin: Union[str, ColorBGR] = None, hair_style: Optional[str] = None, hair_color: Union[str, ColorBGR, None] = None,
                   iris: Union[str, ColorBGR, None] = None, ears: Optional[str] = None, tail: Optional[str] = None,
                   facial_hair: Optional[str] = None, face_detail: Optional[str] = None,
                   eye_style: Optional[str] = None, mouth_style: Optional[str] = None) -> "CharacterBuilder":
        c = self._cfg
        if skin is not None: c.skin_color = hex_bgr(skin) if isinstance(skin, str) else skin
        if hair_style is not None: c.hair_style = hair_style
        if hair_color is not None: c.hair_color = hex_bgr(hair_color) if isinstance(hair_color, str) else hair_color; c.mustache_color = c.hair_color
        if iris is not None: c.eye_iris_color = hex_bgr(iris) if isinstance(iris, str) else iris
        if ears is not None: c.has_ears = ears
        if tail is not None: c.has_tail = tail
        if facial_hair is not None: c.facial_hair = facial_hair
        if face_detail is not None: c.face_detail = face_detail
        if eye_style is not None: c.eye_style = eye_style
        if mouth_style is not None: c.mouth_style = mouth_style
        return self

    def outfit(self, **kwargs) -> "CharacterBuilder":
        for k, v in kwargs.items():
            if (k.endswith("_color") or k.endswith("_tint") or k.endswith("_accent")) and isinstance(v, str) and v.startswith("#"): v = hex_bgr(v)
            if hasattr(self._cfg.outfit, k): setattr(self._cfg.outfit, k, v)
            else: raise ValueError(f"Unknown Outfit field '{k}'")
        return self

    def shading(self, **kwargs) -> "CharacterBuilder":
        for k, v in kwargs.items():
            if hasattr(self._cfg.shading, k): setattr(self._cfg.shading, k, v)
        return self

    def build(self) -> Character: return Character(copy.deepcopy(self._cfg))


def make_character(name: str = "Hero", archetype: str = "cartoon", **kwargs) -> Character:
    b = CharacterBuilder(name).archetype(archetype)
    app_keys = {"skin", "hair_style", "hair_color", "iris", "ears", "tail", "facial_hair", "face_detail", "eye_style", "mouth_style"}
    b.appearance(**{k: kwargs[k] for k in kwargs if k in app_keys})
    out_kw = {k: v for k, v in kwargs.items() if k not in app_keys}
    if out_kw: b.outfit(**out_kw)
    return b.build()


def random_character(seed: Optional[int] = None, name: str = "RandomToon") -> Character:
    rng = random.Random(seed)
    return make_character(
        name=name, archetype=rng.choice(["cartoon", "kid", "heroic", "chibi", "chunky", "lanky"]),
        skin=rng.choice(["#FCE0CD", "#F7C7A3", "#E6B08A", "#C88A65", "#8D5524", "#8FE67A"]),
        hair_style=rng.choice(["none", "moptop", "spiky_crown", "family_swoop", "anime_spiky", "bob", "ponytail", "afro", "curly", "mohawk"]),
        hair_color=rng.choice(["#241812", "#5A341C", "#D9A43B", "#C83832", "#26356A", "#7C3AED", "#E2E8F0"]),
        hat=rng.choice([None, None, "beanie", "baseball_cap", "fedora", "crown", "wizard_hat", "headphones", "headband", "party_hat"]),
        hat_color=rng.choice(["#E63946", "#2A9D8F", "#3B82F6", "#F59E0B", "#8B5CF6", "#EC4899"]),
        glasses=rng.choice([None, None, "round_wire", "cool_shades", "nerd_thick", "aviators", "heart_shades"]),
        top=rng.choice(["tshirt", "hoodie", "suit", "jacket", "jersey", "sweater", "superhero", "dress"]),
        top_color=rng.choice(["#E63946", "#2A9D8F", "#3B82F6", "#F59E0B", "#8B5CF6", "#EC4899", "#10B981", "#334155"]),
        bottom=rng.choice(["jeans", "slacks", "shorts", "sweatpants"]),
        bottom_color=rng.choice(["#1E293B", "#334155", "#285BB8", "#4B5563"]),
        belt=rng.choice([True, False]), face_detail=rng.choice(["none", "none", "freckles", "bandaid"]),
    )


def create_character(style: str, name: Optional[str] = None, **overrides) -> Character:
    if style not in CHARACTER_STYLES:
        raise ValueError(f"Unknown style '{style}'. Available: {list(CHARACTER_STYLES.keys())}")
    cfg = CHARACTER_STYLES[style](name or style)
    for k, v in overrides.items():
        if isinstance(v, str) and v.startswith("#"): v = hex_bgr(v)
        if hasattr(cfg, k): setattr(cfg, k, v)
        elif hasattr(cfg.outfit, k): setattr(cfg.outfit, k, v)
        else: raise ValueError(f"Unknown override '{k}'")
    return Character(cfg)


# =============================================================================
# 8. PRO ANIMATOR MOTION, 32 EMOTIONS, CO-ARTICULATED LIP-SYNC & PARTICLE FX
# =============================================================================

EMOTION_PRESETS: Dict[str, Dict[str, Any]] = {
    "neutral": {"mouth": "neutral"},
    "happy": {"mouth": "smile", "smile": 0.72, "brow": 0.30, "squint": 0.25},
    "smile": {"mouth": "smile", "smile": 0.78, "brow": 0.25},
    "laugh": {"mouth": "grin", "eye_fx": "happy_arc", "squint": 0.75, "head_tilt": -8.0, "arms": (35, 65)},
    "excited": {"mouth": "grin", "eye_fx": "stars", "brow": 0.85, "head_tilt": -6.0, "arms": (118, 25)},
    "proud": {"mouth": "smug", "squint": 0.35, "brow": 0.45, "head_tilt": -7.0, "lean": -6.0},
    "sad": {"mouth": "sad", "brow_tilt": -0.85, "brow": -0.20, "look_y": 0.40, "head_tilt": 12.0, "lean": 6.0},
    "cry": {"mouth": "cry", "brow_tilt": -1.0, "tears": 0.95, "eye_open": 0.45, "head_tilt": 10.0, "shrug": 0.5},
    "crying_laughing": {"mouth": "grin", "eye_fx": "happy_arc", "tears": 0.85, "head_tilt": -10.0, "lean": -6.0},
    "angry": {"mouth": "angry", "brow_tilt": 1.0, "brow": -0.35, "anger_vein": 0.90, "lean": 8.0, "hand": "fist", "arm_R": (35, 75)},
    "furious": {"mouth": "scream", "eye_fx": "fire", "brow_tilt": 1.0, "anger_vein": 1.0, "lean": 12.0, "arms": (60, 85)},
    "shock": {"mouth": "shock", "eye_open": 1.32, "pupil": 0.46, "brow": 0.95, "sweat": 0.70, "lean": -10.0, "shrug": 0.7, "arms": (98, 35)},
    "shocked": {"mouth": "shock", "eye_open": 1.32, "pupil": 0.46, "brow": 0.95, "sweat": 0.70, "lean": -10.0, "shrug": 0.7, "arms": (98, 35)},
    "surprised": {"mouth": "o_pog", "eye_open": 1.25, "pupil": 0.65, "brow": 0.90, "head_tilt": -4.0},
    "scared": {"mouth": "scream", "eye_open": 1.30, "pupil": 0.40, "brow_tilt": -0.80, "sweat": 0.90, "shrug": 0.85, "lean": -8.0},
    "smug": {"mouth": "smug", "skew": 0.65, "squint": 0.42, "brow_L": 0.45, "brow_R": -0.20, "look_x": 0.45, "head_tilt": -5.0, "lean": -5.0},
    "wink": {"mouth": "smile", "smile": 0.78, "eye_open_R": 0.08, "squint_L": 0.25, "head_tilt": -5.0},
    "nervous": {"mouth": "pout", "sweat": 0.95, "pupil": 0.68, "look_x": -0.45, "brow_tilt": -0.60, "shrug": 0.85},
    "shy": {"mouth": "smile", "smile": 0.38, "blush": 0.95, "look_x": -0.35, "look_y": 0.25, "head_tilt": 7.0, "shrug": 0.4},
    "cool": {"mouth": "smug", "squint": 0.35, "head_tilt": -6.0, "arm_R": (48, 52), "hand_R": "thumbs_up"},
    "love": {"mouth": "smile", "eye_fx": "hearts", "blush": 0.95, "head_tilt": -4.0},
    "confused": {"mouth": "pout", "brow_L": 0.70, "brow_R": -0.30, "brow_tilt_R": 0.50, "head_tilt": 8.0, "shrug": 0.6, "arms": (48, 45)},
    "tired": {"mouth": "o_pog", "eye_open": 0.42, "squint": 0.30, "lean": 10.0, "head_tilt": 14.0},
    "bored": {"mouth": "rest", "eye_open": 0.55, "squint": 0.25, "look_y": -0.20, "head_tilt": 6.0},
    "dizzy": {"mouth": "pout", "eye_fx": "spiral", "head_tilt": 12.0, "lean": -6.0},
    "determined": {"mouth": "angry", "brow_tilt": 0.75, "squint": 0.35, "lean": 8.0, "hand": "fist"},
    "skeptical": {"mouth": "pout", "brow_L": 0.65, "brow_R": -0.25, "squint_R": 0.45, "look_x": 0.35},
    "awe": {"mouth": "o_pog", "eye_fx": "sparkle", "brow": 0.85, "blush": 0.45, "head_tilt": -6.0},
    "starry": {"mouth": "grin", "eye_fx": "sparkle", "brow": 0.70, "blush": 0.50, "head_tilt": -5.0},
    "dead": {"mouth": "tongue", "eye_fx": "dead_x", "head_tilt": 16.0, "lean": -12.0},
    "rich": {"mouth": "grin", "eye_fx": "dollar", "brow": 0.60, "head_tilt": -5.0},
    "silly": {"mouth": "blep", "eye_open_R": 0.10, "squint_L": 0.35, "blush": 0.55, "head_tilt": 9.0},
}


class ProceduralMotion:
    @staticmethod
    def apply_blink(pose: RigPose, t: float, period: float = 3.2, offset: float = 0.0) -> RigPose:
        phase = (t + offset) % period
        if phase < 0.14:
            eo = smoothstep(abs((phase / 0.14) * 2.0 - 1.0))
            pose.face.eye_open_L = min(pose.face.eye_open_L, eo); pose.face.eye_open_R = min(pose.face.eye_open_R, eo)
        return pose

    @staticmethod
    def idle(t: float, seed: float = 0.0, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = base.copy() if base else RigPose(facing=facing); p.facing = facing
        br, sw = math.sin(t * 2.2 + seed), math.sin(t * 1.1 + seed * 1.7)
        p.hip_bob_y += br * 1.4; p.shoulder_shrug += (br * 0.5 + 0.5) * 0.10
        p.head_nod += br * 0.35; p.head_tilt += sw * 1.5; p.arm_L.upper_angle += sw * 2.2; p.arm_R.upper_angle -= sw * 2.2
        p.tail_wag = t + seed; p.ear_perk = math.sin(t * 1.8 + seed) * 0.18; gaze = math.sin(t * 0.7 + seed * 2.3)
        if abs(gaze) > 0.85: p.face.look_x = clamp((gaze - (0.85 if gaze > 0 else -0.85)) * 2.5, -0.45, 0.45)
        return ProceduralMotion.apply_blink(p, t, 3.3, seed)

    @staticmethod
    def stride_phase_for_distance(distance_px: float, stride_len_px: float = 76.0) -> float:
        return (abs(distance_px) / max(10.0, stride_len_px)) * math.pi

    @staticmethod
    def _gait(t: float, speed: float, stride: float, facing: int, base: Optional[RigPose],
              swing_deg: float, knee_bend: float, lean_deg: float, arm_deg: float,
              arm_bend: float, bounce_elev: float, phase_override: Optional[float] = None) -> RigPose:
        p = base.copy() if base else RigPose(facing=facing); p.facing = facing
        ph = phase_override if phase_override is not None else (t * speed * 2.0 * math.pi); s, c = math.sin(ph), math.cos(ph)
        p.lean = lean_deg * stride
        ua_L, la_L = s * swing_deg * stride, -max(0.0, c) * knee_bend - 4.0
        ua_R, la_R = -s * swing_deg * stride, -max(0.0, -c) * knee_bend - 4.0
        p.hip_bob_y = (1.0 - math.cos(math.radians(abs(s) * swing_deg * stride))) * 50.0 - (1.0 - abs(s)) * 2.5
        p.elevation = max(0.0, abs(s) - 0.35) * bounce_elev; p.torso_squash = (abs(s) - 0.5) * 0.04; p.head_tilt = -2.0 + c * 2.2
        p.leg_L.upper_angle, p.leg_L.lower_angle, p.leg_L.end_angle = ua_L, la_L, -s * 12.0
        p.leg_R.upper_angle, p.leg_R.lower_angle, p.leg_R.end_angle = ua_R, la_R, s * 12.0
        p.arm_L.upper_angle, p.arm_L.lower_angle = -s * arm_deg * stride, arm_bend + max(0.0, -s) * 16.0
        p.arm_R.upper_angle, p.arm_R.lower_angle = s * arm_deg * stride, arm_bend + max(0.0, s) * 16.0
        p.cape_flow = clamp(0.35 + bounce_elev * 0.02 + 0.14 * abs(s), 0.0, 1.2)
        p.hair_bounce = abs(s) * (0.65 + bounce_elev * 0.015); p.tail_wag = t * (1.4 + speed * 0.4)
        return ProceduralMotion.apply_blink(p, t, 3.4)

    @staticmethod
    def walk(t: float, speed: float = 1.0, stride: float = 1.0, facing: int = 1, base: Optional[RigPose] = None, phase: Optional[float] = None) -> RigPose:
        return ProceduralMotion._gait(t, speed, stride, facing, base, 28.0, 48.0, 5.5, 24.0, 18.0, 0.0, phase)
    @staticmethod
    def run(t: float, speed: float = 1.65, stride: float = 1.15, facing: int = 1, base: Optional[RigPose] = None, phase: Optional[float] = None) -> RigPose:
        p = ProceduralMotion._gait(t, speed, stride, facing, base, 44.0, 78.0, 16.5, 42.0, 76.0, 26.0, phase); p.arm_L.hand_pose = p.arm_R.hand_pose = "fist"; return p
    @staticmethod
    def sprint(t: float, facing: int = 1, base: Optional[RigPose] = None, phase: Optional[float] = None) -> RigPose:
        p = ProceduralMotion._gait(t, 2.2, 1.25, facing, base, 52.0, 92.0, 24.0, 52.0, 92.0, 34.0, phase); p.arm_L.hand_pose = p.arm_R.hand_pose = "fist"; return p
    @staticmethod
    def sneak(t: float, speed: float = 0.85, facing: int = 1, base: Optional[RigPose] = None, phase: Optional[float] = None) -> RigPose:
        p = ProceduralMotion._gait(t, speed, 0.9, facing, base, 24.0, 55.0, 18.0, 16.0, 62.0, 0.0, phase); p.crouch = 0.28; p.face.squint_L = p.face.squint_R = 0.25; p.face.look_x = 0.35; return p
    @staticmethod
    def skip(t: float, speed: float = 1.3, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = ProceduralMotion._gait(t, speed, 1.1, facing, base, 36.0, 62.0, 6.0, 38.0, 30.0, 40.0); p.face.mouth_preset = "grin"; return p
    @staticmethod
    def hop(t: float, freq: float = 2.0, height: float = 65.0, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        return ProceduralMotion.jump((t * freq) % 1.0, height=height, facing=facing, base=base)

    @staticmethod
    def jump(progress: float, height: float = 115.0, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = base.copy() if base else RigPose(facing=facing); p.facing = facing; u = clamp(progress, 0.0, 1.0)
        if u < 0.16:
            k = smoothstep(u / 0.16); p.crouch, p.torso_squash, p.head_squash, p.lean = 0.46 * k, 0.18 * k, 0.10 * k, 10.0 * k
            p.arm_L.upper_angle, p.arm_L.lower_angle = -32.0 * k, 20.0; p.arm_R.upper_angle, p.arm_R.lower_angle = -32.0 * k, 20.0
        elif u < 0.50:
            k = (u - 0.16) / 0.34; p.elevation = height * (1.0 - (1.0 - k) ** 2)
            p.torso_squash, p.head_squash, p.lean = -0.15 * (1.0 - k), -0.08 * (1.0 - k), 6.0 * (1.0 - k)
            p.arm_L.upper_angle, p.arm_L.lower_angle = 135.0 * smoothstep(k), 25.0; p.arm_R.upper_angle, p.arm_R.lower_angle = -115.0 * smoothstep(k), -22.0
            p.leg_L.upper_angle, p.leg_L.lower_angle = 26.0 * k, -42.0 * k; p.leg_R.upper_angle, p.leg_R.lower_angle = -18.0 * k, -34.0 * k; p.cape_flow, p.hair_bounce = 0.55, 0.8
        elif u < 0.82:
            k = (u - 0.50) / 0.32; p.elevation = height * (1.0 - k * k); p.lean = -5.0 * k
            p.arm_L.upper_angle, p.arm_L.lower_angle = lerp(135.0, 72.0, k), 18.0; p.arm_R.upper_angle, p.arm_R.lower_angle = lerp(-115.0, -55.0, k), -18.0
            p.leg_L.upper_angle, p.leg_L.lower_angle = lerp(26.0, 14.0, k), lerp(-42.0, -14.0, k)
            p.leg_R.upper_angle, p.leg_R.lower_angle = lerp(-18.0, -8.0, k), lerp(-34.0, -12.0, k); p.cape_flow, p.hair_bounce = -0.65, -0.7
        else:
            imp = math.sin(((u - 0.82) / 0.18) * math.pi); p.crouch, p.torso_squash, p.head_squash, p.lean = 0.40 * imp, 0.22 * imp, 0.12 * imp, 8.0 * imp
            p.arm_L.upper_angle, p.arm_R.upper_angle = 35.0 * imp, -30.0 * imp
        return p

    @staticmethod
    def wave(t: float, hand: str = "L", facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = ProceduralMotion.idle(t, facing=facing, base=base); wag = math.sin(t * 11.0) * 18.0
        if hand.upper() == "L": p.arm_L.upper_angle, p.arm_L.lower_angle, p.arm_L.hand_pose = 82.0, 68.0 + wag, "wave"
        else: p.arm_R.upper_angle, p.arm_R.lower_angle, p.arm_R.hand_pose = -92.0, -58.0 - wag, "wave"
        p.head_tilt = -5.0 + math.sin(t * 4.0) * 2.5; p.face.mouth_preset = "smile"; p.face.squint_L = p.face.squint_R = 0.22; return p

    @staticmethod
    def dance(t: float, style: str = "groove", facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = base.copy() if base else RigPose(facing=facing); p.facing = facing
        b, b2 = math.sin(t * 8.5), math.sin(t * 17.0)
        p.crouch, p.torso_squash, p.lean, p.head_tilt, p.head_nod = 0.14 * (0.5 + 0.5 * b2), 0.08 * b2, b * 8.0, -b * 8.0, abs(b2) * 1.4
        if style == "disco":
            p.arm_L.upper_angle, p.arm_L.lower_angle, p.arm_L.hand_pose = (122.0 if b > 0 else 28.0), (14.0 if b > 0 else 55.0), "point"
            p.arm_R.upper_angle, p.arm_R.lower_angle = -32.0, -42.0
        elif style == "robot":
            step = math.floor(t * 4.0) % 4
            p.arm_L.upper_angle, p.arm_L.lower_angle = (85.0 if step in (0, 1) else 25.0), 85.0
            p.arm_R.upper_angle, p.arm_R.lower_angle = (-85.0 if step in (1, 2) else -25.0), -85.0
        else:
            p.arm_L.upper_angle, p.arm_L.lower_angle = 55.0 + b * 40.0, 58.0 - b * 22.0; p.arm_R.upper_angle, p.arm_R.lower_angle = -48.0 - b * 35.0, -52.0 + b * 20.0
        p.leg_L.upper_angle, p.leg_R.upper_angle = 10.0 + b * 8.0, -10.0 - b * 8.0
        p.face.mouth_preset = "grin"; p.face.squint_L = p.face.squint_R = 0.35; p.tail_wag = t * 2.5; p.hair_bounce = abs(b2) * 0.9; return p

    @staticmethod
    def cheer(t: float, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = ProceduralMotion.idle(t, facing=facing, base=base); p.elevation = abs(math.sin(t * 9.0)) * 18.0
        p.arm_L.upper_angle, p.arm_L.lower_angle, p.arm_L.hand_pose = 138.0, 16.0 + math.sin(t * 14.0) * 12.0, "fist"
        p.arm_R.upper_angle, p.arm_R.lower_angle, p.arm_R.hand_pose = -132.0, -16.0 - math.sin(t * 14.0) * 12.0, "fist"
        p.face.mouth_preset = "grin"; p.face.eye_fx = "stars"; return p

    @staticmethod
    def clap(t: float, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = ProceduralMotion.idle(t, facing=facing, base=base); c = 0.5 + 0.5 * math.sin(t * 16.0)
        p.arm_L.upper_angle, p.arm_L.lower_angle, p.arm_L.hand_pose = 38.0, 72.0 - c * 18.0, "clap"
        p.arm_R.upper_angle, p.arm_R.lower_angle, p.arm_R.hand_pose = 52.0, 68.0 + c * 18.0, "clap"; p.face.mouth_preset = "smile"; return p

    @staticmethod
    def shrug(t: float, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = ProceduralMotion.idle(t, facing=facing, base=base); p.shoulder_shrug, p.head_tilt = 0.9, 9.0
        p.arm_L.upper_angle, p.arm_L.lower_angle, p.arm_L.hand_pose = 42.0, 68.0, "open"
        p.arm_R.upper_angle, p.arm_R.lower_angle, p.arm_R.hand_pose = -52.0, -68.0, "open"; p.face.mouth_preset = "pout"; p.face.brow_L = p.face.brow_R = 0.5; return p

    @staticmethod
    def facepalm(t: float, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = ProceduralMotion.idle(t, facing=facing, base=base); p.head_tilt, p.lean = 14.0, 6.0
        p.arm_R.ik_target = (14.0, -148.0); p.arm_R.hand_pose = "open"; p.face.eye_open_L = p.face.eye_open_R = 0.1; p.face.mouth_preset = "pout"; return p

    @staticmethod
    def think(t: float, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = ProceduralMotion.idle(t, facing=facing, base=base); p.head_tilt = -6.0; p.arm_R.ik_target = (10.0, -128.0); p.arm_R.hand_pose = "fist"
        p.face.look_x, p.face.look_y, p.face.brow_L, p.face.squint_R, p.face.mouth_preset = 0.4, -0.35, 0.55, 0.35, "pout"; return p

    @staticmethod
    def nod(t: float, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = ProceduralMotion.idle(t, facing=facing, base=base); p.head_nod, p.head_tilt, p.face.mouth_preset = math.sin(t * 11.0) * 3.5, math.sin(t * 11.0) * 6.0, "smile"; return p

    @staticmethod
    def shake_head(t: float, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = ProceduralMotion.idle(t, facing=facing, base=base)
        p.turn_pan = math.sin(t * 13.0) * 0.35 + (0.75 * (1 if facing >= 0 else -1)); p.head_turn = math.sin(t * 13.0) * 0.65; p.face.mouth_preset = "pout"; return p

    @staticmethod
    def bow(progress: float, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = base.copy() if base else RigPose(facing=facing); p.facing = facing; k = math.sin(clamp(progress, 0.0, 1.0) * math.pi)
        p.lean, p.head_tilt, p.arm_L.upper_angle, p.arm_R.upper_angle = 34.0 * k, 14.0 * k, 12.0 * k, -18.0 * k; return p

    @staticmethod
    def sit(t: float, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = ProceduralMotion.idle(t, facing=facing, base=base); p.crouch = 0.52
        p.leg_L.upper_angle, p.leg_L.lower_angle = 72.0, -76.0; p.leg_R.upper_angle, p.leg_R.lower_angle = 68.0, -74.0; return p

    @staticmethod
    def fall(progress: float, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = base.copy() if base else RigPose(facing=facing); p.facing = facing; u = clamp(progress, 0.0, 1.0)
        p.lean = lerp(-15.0, -76.0, Easing.ease_in(u)); p.elevation = max(0.0, math.sin(u * math.pi) * 28.0 - u * 18.0)
        p.arm_L.upper_angle, p.arm_R.upper_angle, p.leg_L.upper_angle, p.leg_R.upper_angle = 120.0 * u, -110.0 * u, 45.0 * u, 25.0 * u
        p.face.mouth_preset = "scream"; p.face.eye_open_L = p.face.eye_open_R = 1.25; return p

    @staticmethod
    def dizzy(t: float, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = ProceduralMotion.idle(t, facing=facing, base=base); p.lean, p.head_tilt = math.sin(t * 4.5) * 12.0, math.cos(t * 5.0) * 14.0
        p.face.eye_fx = "spiral"; p.face.mouth_preset = "pout"; return p

    @staticmethod
    def fly(t: float, facing: int = 1, height: float = 95.0, base: Optional[RigPose] = None) -> RigPose:
        p = base.copy() if base else RigPose(facing=facing); p.facing = facing
        p.elevation, p.lean, p.head_tilt, p.cape_flow = height + math.sin(t * 4.2) * 10.0, 32.0, -16.0, 1.15
        p.arm_L.upper_angle, p.arm_L.lower_angle, p.arm_L.hand_pose = 148.0, 8.0, "fist"; p.arm_R.upper_angle, p.arm_R.lower_angle = -22.0, 15.0
        p.leg_L.upper_angle, p.leg_L.lower_angle = -24.0, -14.0; p.leg_R.upper_angle, p.leg_R.lower_angle = -14.0, -28.0; return p

    @staticmethod
    def punch(progress: float, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = base.copy() if base else RigPose(facing=facing); p.facing = facing; k = math.sin(clamp(progress, 0.0, 1.0) * math.pi); p.lean = 18.0 * k
        p.arm_R.upper_angle, p.arm_R.lower_angle, p.arm_R.hand_pose = lerp(-15.0, 88.0, k), lerp(45.0, 4.0, k), "fist"
        p.arm_L.upper_angle, p.arm_L.lower_angle, p.arm_L.hand_pose = -25.0 * k, 80.0, "fist"
        p.face.mouth_preset = "angry"; p.face.brow_tilt_L = p.face.brow_tilt_R = 0.9 * k; return p

    @staticmethod
    def kick(progress: float, facing: int = 1, base: Optional[RigPose] = None) -> RigPose:
        p = base.copy() if base else RigPose(facing=facing); p.facing = facing; k = math.sin(clamp(progress, 0.0, 1.0) * math.pi)
        p.lean, p.leg_R.upper_angle, p.leg_R.lower_angle = -16.0 * k, 88.0 * k, -6.0
        p.arm_L.upper_angle, p.arm_R.upper_angle, p.face.mouth_preset = 55.0 * k, -65.0 * k, "angry"; return p

    @staticmethod
    def mirror_flip(base: RigPose, progress: float, target_facing: int) -> RigPose:
        p = base.copy(); u = smoothstep(progress); mt = lerp(base.effective_mirror(), 1.0 if target_facing >= 0 else -1.0, u)
        p.turn_pan = mt; p.mirror_t = mt; p.facing = 1 if mt >= 0 else -1
        p.elevation = base.elevation; p.head_turn = math.sin(u * math.pi) * 0.25; return p

    @staticmethod
    def react(emotion: str, intensity: float = 1.0, facing: int = 1, base: Optional[RigPose] = None,
              face_only: bool = False, preserve_blink: bool = True) -> RigPose:
        """Idempotent facial/body expression applier: resets old expression fields cleanly so emotions never leak."""
        p = base.copy() if base else RigPose(facing=facing); p.facing = facing
        p.face = p.face.reset(preserve_blink=preserve_blink)
        f, k, spec = p.face, clamp(intensity, 0.0, 1.5), EMOTION_PRESETS.get(emotion.lower().strip(), EMOTION_PRESETS["neutral"])
        f.mouth_preset = spec.get("mouth", "neutral")
        if "smile" in spec: f.mouth_smile = spec["smile"] * k
        if "skew" in spec: f.mouth_skew = spec["skew"] * k
        if "brow" in spec: f.brow_L = f.brow_R = spec["brow"] * k
        if "brow_L" in spec: f.brow_L = spec["brow_L"] * k
        if "brow_R" in spec: f.brow_R = spec["brow_R"] * k
        if "brow_tilt" in spec: f.brow_tilt_L = f.brow_tilt_R = spec["brow_tilt"] * k
        if "brow_tilt_R" in spec: f.brow_tilt_R = spec["brow_tilt_R"] * k
        if "squint" in spec: f.squint_L = f.squint_R = spec["squint"] * k
        if "squint_L" in spec: f.squint_L = spec["squint_L"] * k
        if "squint_R" in spec: f.squint_R = spec["squint_R"] * k
        if "eye_open" in spec:
            f.eye_open_L = min(f.eye_open_L, spec["eye_open"]) if spec["eye_open"] < 1.0 else spec["eye_open"]
            f.eye_open_R = min(f.eye_open_R, spec["eye_open"]) if spec["eye_open"] < 1.0 else spec["eye_open"]
        if "eye_open_R" in spec: f.eye_open_R = min(f.eye_open_R, spec["eye_open_R"])
        if "pupil" in spec: f.pupil_scale = spec["pupil"]
        if "look_x" in spec: f.look_x = spec["look_x"]
        if "look_y" in spec: f.look_y = spec["look_y"]
        if "eye_fx" in spec: f.eye_fx = spec["eye_fx"]
        if "blush" in spec: f.blush = spec["blush"] * k
        if "tears" in spec: f.tears = spec["tears"] * k
        if "sweat" in spec: f.sweat_drop = spec["sweat"] * k
        if "anger_vein" in spec: f.anger_vein = spec["anger_vein"] * k
        if not face_only:
            if "head_tilt" in spec: p.head_tilt = spec["head_tilt"] * k
            if "lean" in spec: p.lean = spec["lean"] * k
            if "shrug" in spec: p.shoulder_shrug = spec["shrug"] * k
            if "hand" in spec: p.arm_L.hand_pose = p.arm_R.hand_pose = spec["hand"]
            if "hand_R" in spec: p.arm_R.hand_pose = spec["hand_R"]
            if "arms" in spec:
                ua, la = spec["arms"]; p.arm_L.upper_angle, p.arm_L.lower_angle = ua, la; p.arm_R.upper_angle, p.arm_R.lower_angle = -ua * 0.85, -la * 0.85
            if "arm_R" in spec: p.arm_R.upper_angle, p.arm_R.lower_angle = spec["arm_R"]
        return p

    @staticmethod
    def lipsync_text(pose: RigPose, text: str, elapsed: float, duration: float,
                     talk_gesture: bool = True, preserve_expression: bool = True) -> RigPose:
        p = pose.copy()
        if duration <= 0.01 or elapsed < 0.0 or elapsed > duration: return p
        clean = [c.upper() for c in text if c.isalpha() or c in " .,!?"]
        if not clean: return p
        cmap = {"A": "A", "H": "A", "K": "A", "G": "A", "E": "E", "Y": "E", "I": "I", "O": "O", "W": "O",
                "U": "U", "Q": "U", "M": "M", "B": "M", "P": "M", "F": "F", "V": "F", "L": "L", "T": "L",
                "D": "L", "N": "L", "R": "L", "S": "S", "Z": "S", "C": "S", "X": "S", "J": "E"}
        pos = clamp(elapsed / duration, 0.0, 0.999) * len(clean)
        i0 = min(len(clean) - 1, int(pos)); i1 = min(len(clean) - 1, i0 + 1); frac = smoothstep(pos - i0)
        v0, v1 = cmap.get(clean[i0], "rest"), cmap.get(clean[i1], "rest")
        base_preset = p.face.mouth_preset if (preserve_expression and p.face.mouth_preset not in ("neutral", "rest")) else "rest"
        f0 = p.face.copy(); f0.mouth_preset = base_preset if v0 == "rest" else v0
        f1 = p.face.copy(); f1.mouth_preset = base_preset if v1 == "rest" else v1
        m0, m1 = f0.resolve_mouth(), f1.resolve_mouth()
        p.face.mouth_preset = "__morph__"
        p.face.mouth_open, p.face.mouth_width, p.face.mouth_smile = lerp(m0[0], m1[0], frac), lerp(m0[1], m1[1], frac), lerp(m0[2], m1[2], frac)
        p.face.teeth_top, p.face.teeth_bot, p.face.tongue, p.face.mouth_round = lerp(m0[3], m1[3], frac), lerp(m0[4], m1[4], frac), lerp(m0[5], m1[5], frac), lerp(m0[6], m1[6], frac)
        if v0 != "rest" or v1 != "rest":
            syll = 0.5 + 0.5 * math.sin(elapsed * 18.0); p.face.mustache_wiggle = syll * 0.85; p.head_nod += (syll - 0.5) * 1.4
            if talk_gesture: p.arm_L.upper_angle += math.sin(elapsed * 7.5) * 9.0; p.arm_L.lower_angle += math.cos(elapsed * 9.0) * 12.0
        return p

    @staticmethod
    def point_at(pose: RigPose, world_target: Pt, hand: str = "L") -> RigPose:
        p = pose.copy(); fsign = 1.0 if p.effective_mirror() >= 0 else -1.0; arm = p.arm_L if hand.upper() == "L" else p.arm_R
        arm.ik_target = ((world_target[0] - p.x) / max(0.1, p.scale) * fsign, (world_target[1] - p.y) / max(0.1, p.scale)); arm.hand_pose = "point"; return p


class KeyframeTrack:
    def __init__(self) -> None: self.keys: List[Tuple[float, RigPose, Callable[[float], float]]] = []
    def add(self, time_s: float, pose: RigPose, easing: Callable[[float], float] = Easing.ease_in_out) -> "KeyframeTrack":
        self.keys.append((float(time_s), pose.copy(), easing)); self.keys.sort(key=lambda k: k[0]); return self
    def eval(self, t: float) -> RigPose:
        if not self.keys: return RigPose()
        if t <= self.keys[0][0]: return self.keys[0][1].copy()
        if t >= self.keys[-1][0]: return self.keys[-1][1].copy()
        for i in range(len(self.keys) - 1):
            t0, p0, _ = self.keys[i]; t1, p1, ease = self.keys[i + 1]
            if t0 <= t <= t1: return p0.lerp(p1, ease((t - t0) / max(1e-6, t1 - t0)))
        return self.keys[-1][1].copy()


@dataclass
class FXEvent:
    kind: str; t0: float; duration: float; x: float; y: float; text: str = ""; color: ColorBGR = (240, 240, 245)


class FXSystem:
    @staticmethod
    def render_events(frame_bgr: np.ndarray, events: Sequence[FXEvent], cam: "Camera2D", t: float) -> None:
        H, W = frame_bgr.shape[:2]
        for ev in events:
            if not (ev.t0 <= t <= ev.t0 + ev.duration): continue
            u = clamp((t - ev.t0) / max(0.05, ev.duration), 0.0, 1.0); sx, sy, sc = cam.world_to_screen(ev.x, ev.y, W, H, t)
            if ev.kind == "dust":
                for k in range(3):
                    ox, oy, rad = (k - 1) * 14.0 * sc * (0.5 + u), -u * 18.0 * sc - (k % 2) * 5.0 * sc, max(2, int((10.0 - 6.0 * u) * sc))
                    ov = frame_bgr.copy(); cv2.circle(ov, (int(sx + ox), int(sy + oy)), rad, (226, 224, 218), -1, cv2.LINE_AA)
                    cv2.addWeighted(ov, 0.55 * (1.0 - u), frame_bgr, 1.0 - 0.55 * (1.0 - u), 0, frame_bgr)
            elif ev.kind == "hearts":
                for k in range(3):
                    hx, hy, r = sx + math.sin(u * 5.0 + k * 2.1) * 18.0 * sc, sy - u * 65.0 * sc - k * 14.0 * sc, int((7.0 - 2.0 * u) * sc)
                    cv2.circle(frame_bgr, (int(hx - r * 0.45), int(hy)), max(2, int(r * 0.65)), (90, 65, 240), -1, cv2.LINE_AA)
                    cv2.circle(frame_bgr, (int(hx + r * 0.45), int(hy)), max(2, int(r * 0.65)), (90, 65, 240), -1, cv2.LINE_AA)
                    cv2.fillPoly(frame_bgr, [np.array([[int(hx - r), int(hy)], [int(hx + r), int(hy)], [int(hx), int(hy + r * 1.2)]], np.int32)], (90, 65, 240), cv2.LINE_AA)
            elif ev.kind == "sparkles":
                for k in range(4):
                    ang = k * math.pi * 0.5 + u * 1.5; spx, spy = sx + math.cos(ang) * 28 * sc, sy + math.sin(ang) * 22 * sc - u * 24 * sc; r = (8.0 * math.sin(u * math.pi)) * sc
                    if r > 1.5:
                        cv2.fillPoly(frame_bgr, [np.array([[int(spx), int(spy - r)], [int(spx + r * 0.35), int(spy)], [int(spx), int(spy + r)], [int(spx - r * 0.35), int(spy)]], np.int32)], (80, 238, 255), cv2.LINE_AA)
            elif ev.kind == "burst":
                rad = (28.0 + 26.0 * Easing.ease_out(u)) * sc
                arr = np.array([[int(sx + math.cos(k * math.pi / 8.0) * rad * (1.25 if k % 2 == 0 else 0.65)),
                                 int(sy + math.sin(k * math.pi / 8.0) * rad * (1.25 if k % 2 == 0 else 0.65))] for k in range(16)], np.int32)
                cv2.fillPoly(frame_bgr, [arr], (55, 225, 252), cv2.LINE_AA); cv2.polylines(frame_bgr, [arr], True, (24, 24, 28), 2, cv2.LINE_AA)
                if ev.text: draw_text_overlay(frame_bgr, ev.text, (sx, sy), font="bangers", size=max(18, int(24 * sc)), color=(25, 35, 225), outline_color=(255, 255, 255), outline_w=3)


# =============================================================================
# 9. LAYERED BACKGROUNDS, CAMERA, DECOUPLED FACE/ACTION TIMELINE DSL & SCENE
# =============================================================================

@dataclass
class Camera2D:
    cx: float = 0.0; cy: float = 0.0; zoom: float = 1.0; shake: float = 0.0
    def world_to_screen(self, wx: float, wy: float, w: int, h: int, t: float = 0.0) -> Tuple[float, float, float]:
        sc = max(0.2, self.zoom)
        return ((wx - self.cx) * sc + w * 0.5 + (math.sin(t * 53.0) * self.shake if self.shake > 0.01 else 0.0),
                (wy - self.cy) * sc + h * 0.5 + (math.cos(t * 47.0) * self.shake if self.shake > 0.01 else 0.0), sc)


class StageBackgrounds:
    _cache: Dict[Tuple[str, int, int], np.ndarray] = {}; _custom_builders: Dict[str, Callable[[int, int, float], np.ndarray]] = {}; _image_cache: Dict[Tuple[str, int, int], np.ndarray] = {}
    ALIASES = {"sky_green": "outside_green", "meadow": "outside_green", "park": "outside_park", "street": "outside_street",
               "rooftop": "outside_night", "night": "outside_night", "beach": "outside_beach", "living_room": "indoors_living_room",
               "office": "indoors_office", "cafe": "indoors_cafe", "bedroom": "indoors_bedroom", "classroom": "indoors_classroom"}

    @staticmethod
    def ground_y(theme: str, h: int) -> float: return round(h * 0.78)
    @classmethod
    def register(cls, name: str, builder_fn: Callable[[int, int, float], np.ndarray]) -> None: cls._custom_builders[name] = builder_fn
    @classmethod
    def from_image(cls, name: str, image_path: str) -> None:
        def _fn(w: int, h: int, t: float = 0.0) -> np.ndarray:
            key = (image_path, w, h)
            if key not in cls._image_cache:
                im = cv2.imread(image_path)
                if im is None: raise FileNotFoundError(f"Background image not found: {image_path}")
                cls._image_cache[key] = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
            return cls._image_cache[key].copy()
        cls._custom_builders[name] = _fn

    @classmethod
    def get(cls, theme: str, w: int, h: int, t: float = 0.0, cam_x: float = 0.0) -> np.ndarray:
        th = cls.ALIASES.get(theme, theme)
        if th in cls._custom_builders: return cls._custom_builders[th](w, h, t)
        if th == "psychedelic": return cls._render_psychedelic(w, h, t)
        key = (th, w, h)
        if key not in cls._cache: cls._cache[key] = cls._build_static(th, w, h)
        img = cls._cache[key].copy()
        if th in ("outside_green", "outside_park", "outside_street", "outside_beach") and t > 0.0:
            drift = (t * 14.0 - cam_x * 0.12) % (w + 220) - 110
            cls._draw_cloud(img, int(drift), int(h * 0.16), 30); cls._draw_cloud(img, int((drift + w * 0.52) % (w + 220) - 110), int(h * 0.12), 24)
        elif th == "outside_night" and t > 0.0:
            for i in range(14):
                if math.sin(t * 3.5 + i * 1.7) > 0.35: cv2.circle(img, ((i * 97 + 41) % w, (i * 53 + 23) % int(h * 0.42)), 3, (235, 248, 255), -1, cv2.LINE_AA)
        return img

    @staticmethod
    def _sky_grad(img: np.ndarray, fy: int, top_bgr: ColorBGR, bot_bgr: ColorBGR) -> None:
        t_arr = np.linspace(0.0, 1.0, max(1, fy))[:, None, None]
        img[:fy, :] = np.clip(np.array(top_bgr, np.float32)[None, None, :] * (1.0 - t_arr) + np.array(bot_bgr, np.float32)[None, None, :] * t_arr, 0, 255).astype(np.uint8)

    @staticmethod
    def _draw_cloud(img: np.ndarray, cx: int, cy: int, r: int) -> None:
        for ox, oy, sc in ((0, 0, 1.0), (int(r * 0.85), int(r * 0.18), 0.78), (-int(r * 0.82), int(r * 0.22), 0.74)):
            cv2.circle(img, (cx + ox, cy + oy), int(r * sc), (250, 252, 255), -1, cv2.LINE_AA)

    @staticmethod
    def _draw_tree(img: np.ndarray, tx: int, gy: int, scale: float = 1.0) -> None:
        tw, th = int(16 * scale), int(64 * scale)
        cv2.rectangle(img, (tx - tw // 2, gy - th), (tx + tw // 2, gy), (52, 74, 110), -1); cv2.rectangle(img, (tx - tw // 2, gy - th), (tx + tw // 2, gy), (32, 46, 70), 2)
        for ox, oy, r, col in [(0, -th - int(24 * scale), int(38 * scale), (56, 148, 62)), (-int(26 * scale), -th - int(6 * scale), int(30 * scale), (66, 166, 74)),
                               (int(26 * scale), -th - int(6 * scale), int(30 * scale), (48, 134, 54)), (0, -th - int(34 * scale), int(26 * scale), (84, 188, 92))]:
            cv2.circle(img, (tx + ox, gy + oy), r, col, -1, cv2.LINE_AA); cv2.circle(img, (tx + ox, gy + oy), r, (34, 88, 38), 2, cv2.LINE_AA)

    @staticmethod
    def _render_psychedelic(w: int, h: int, t: float) -> np.ndarray:
        yy, xx = np.mgrid[0:h, 0:w]; cx, cy = w * 0.5, h * 0.45; dist = np.hypot(xx - cx, yy - cy)
        wave = np.sin(np.arctan2(yy - cy, xx - cx) * 8.0 + t * 2.5 + dist * 0.015) * 0.5 + 0.5
        img = np.empty((h, w, 3), dtype=np.uint8)
        img[:, :, 0] = np.clip(90 + wave * 140, 0, 255).astype(np.uint8); img[:, :, 1] = np.clip(70 + (1.0 - wave) * 165, 0, 255).astype(np.uint8)
        img[:, :, 2] = np.clip(140 + np.sin(dist * 0.02 - t * 3.0) * 95, 0, 255).astype(np.uint8); fy = int(h * 0.78)
        cv2.rectangle(img, (0, fy), (w, h), (68, 42, 92), -1); cv2.line(img, (0, fy), (w, fy), (235, 220, 255), 3, cv2.LINE_AA); return img

    @classmethod
    def _build_static(cls, theme: str, w: int, h: int) -> np.ndarray:
        img = np.full((h, w, 3), (240, 240, 242), dtype=np.uint8); fy = int(h * 0.78)
        rect = lambda x0, y0, x1, y1, c, t=-1: cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), c, t)
        if theme == "greenscreen": img[:, :] = (65, 215, 65); return img
        if theme == "studio_white":
            cls._sky_grad(img, fy, (250, 248, 246), (226, 228, 234)); rect(0, fy, w, h, (210, 212, 218)); cv2.line(img, (0, fy), (w, fy), (175, 178, 186), 2, cv2.LINE_AA); return img
        if theme == "notebook_paper":
            img[:, :] = (242, 248, 252)
            for y in range(44, h, 36): cv2.line(img, (0, y), (w, y), (232, 196, 162), 2)
            cv2.line(img, (int(w * 0.09), 0), (int(w * 0.09), h), (135, 130, 235), 2)
            for y in range(40, h, 72):
                cv2.circle(img, (int(w * 0.045), y), 10, (195, 195, 200), -1, cv2.LINE_AA)
                cv2.circle(img, (int(w * 0.045), y), 10, (130, 130, 138), 2, cv2.LINE_AA)
            cv2.line(img, (0, fy), (w, fy), (40, 40, 46), 3, cv2.LINE_AA); return img
        if theme == "pixel_meadow":
            img[:fy, :] = (242, 198, 135); rect(0, fy, w, h, (58, 92, 138)); rect(0, fy, w, fy + 26, (72, 172, 82))
            for bx in range(0, w, 96): rect(bx, fy + 18, bx + 32, fy + 34, (72, 172, 82))
            for tx in (int(w * 0.12), int(w * 0.88)):
                rect(tx - 12, fy - 76, tx + 12, fy, (54, 78, 118)); rect(tx - 44, fy - 134, tx + 44, fy - 76, (62, 152, 68)); rect(tx - 26, fy - 166, tx + 26, fy - 134, (78, 174, 84))
            for cx, cy, cw in [(w * 0.24, h * 0.18, 110), (w * 0.58, h * 0.14, 140)]:
                rect(cx - cw / 2, cy, cx + cw / 2, cy + 28, (250, 252, 255)); rect(cx - cw * 0.3, cy - 18, cx + cw * 0.3, cy, (250, 252, 255))
            return img
        if theme == "outside_green":
            cls._sky_grad(img, fy, (242, 178, 92), (250, 232, 198)); cv2.circle(img, (int(w * 0.84), int(h * 0.18)), 42, (145, 238, 255), -1, cv2.LINE_AA)
            cv2.ellipse(img, (int(w * 0.28), fy + 15), (int(w * 0.42), 115), 0, 180, 360, (98, 186, 102), -1, cv2.LINE_AA)
            cv2.ellipse(img, (int(w * 0.78), fy + 15), (int(w * 0.44), 135), 0, 180, 360, (78, 162, 84), -1, cv2.LINE_AA)
            for fx in range(40, w - 40, 38): rect(fx, fy - 42, fx + 14, fy, (242, 244, 248)); rect(fx, fy - 42, fx + 14, fy, (165, 170, 180), 1)
            rect(20, fy - 28, w - 20, fy - 20, (242, 244, 248)); cls._draw_tree(img, int(w * 0.11), fy, 1.15); cls._draw_tree(img, int(w * 0.90), fy, 0.95)
            rect(0, fy, w, h, (76, 172, 84))
            cv2.fillPoly(img, [np.array([[int(w * 0.44), fy], [int(w * 0.56), fy], [int(w * 0.68), h], [int(w * 0.34), h]], np.int32)], (138, 178, 212), cv2.LINE_AA)
            cv2.line(img, (0, fy), (w, fy), (54, 128, 60), 3, cv2.LINE_AA); return img
        if theme == "outside_park":
            cls._sky_grad(img, fy, (240, 182, 108), (250, 232, 204)); cv2.ellipse(img, (int(w * 0.50), fy + 10), (int(w * 0.62), 110), 0, 180, 360, (92, 176, 98), -1, cv2.LINE_AA)
            cls._draw_tree(img, int(w * 0.14), fy, 1.2); cls._draw_tree(img, int(w * 0.84), fy, 1.1); bx = int(w * 0.30)
            rect(bx, fy - 42, bx + 120, fy - 24, (72, 108, 156)); rect(bx, fy - 42, bx + 120, fy - 24, (35, 42, 52), 2); rect(bx + 8, fy - 24, bx + 16, fy, (42, 42, 48)); rect(bx + 104, fy - 24, bx + 112, fy, (42, 42, 48))
            lx = int(w * 0.68); cv2.line(img, (lx, fy), (lx, fy - 165), (48, 50, 58), 6, cv2.LINE_AA); cv2.circle(img, (lx, fy - 172), 14, (145, 235, 255), -1, cv2.LINE_AA)
            rect(0, fy, w, h, (156, 162, 170)); cv2.line(img, (0, fy), (w, fy), (68, 72, 82), 3, cv2.LINE_AA); return img
        if theme == "outside_night":
            cls._sky_grad(img, fy, (46, 26, 24), (92, 54, 48)); cv2.circle(img, (int(w * 0.82), int(h * 0.18)), 34, (195, 238, 252), -1, cv2.LINE_AA); cv2.circle(img, (int(w * 0.82) + 12, int(h * 0.18) - 8), 30, (56, 32, 30), -1, cv2.LINE_AA)
            for i in range(28): cv2.circle(img, ((i * 113 + 30) % w, (i * 61 + 18) % int(fy * 0.65)), 2, (230, 242, 255), -1)
            rng = random.Random(42)
            for bx in range(0, w, 86):
                bh = rng.randint(110, 240); rect(bx, fy - bh, bx + 78, fy, (62, 42, 42))
                for wy in range(fy - bh + 18, fy - 20, 28):
                    for wx in range(bx + 14, bx + 68, 22):
                        if rng.random() > 0.35: rect(wx, wy, wx + 10, wy + 14, (110, 215, 248))
            rect(0, fy, w, h, (78, 72, 82)); cv2.line(img, (0, fy), (w, fy), (130, 124, 140), 4, cv2.LINE_AA); return img
        if theme == "outside_beach":
            sy = int(h * 0.56); cls._sky_grad(img, sy, (242, 185, 110), (248, 234, 205)); cv2.circle(img, (int(w * 0.78), int(h * 0.18)), 38, (115, 225, 255), -1, cv2.LINE_AA)
            rect(0, sy, w, fy, (218, 152, 48))
            for wx in range(20, w, 120): cv2.ellipse(img, (wx, sy + 28), (44, 6), 0, 0, 180, (245, 238, 225), 2, cv2.LINE_AA)
            rect(0, fy, w, h, (158, 218, 242)); cv2.line(img, (0, fy), (w, fy), (240, 246, 250), 5, cv2.LINE_AA); return img
        if theme == "indoors_living_room":
            cls._sky_grad(img, fy, (175, 214, 236), (158, 198, 222)); rect(0, fy - 16, w, fy, (138, 174, 200)); rect(0, fy, w, h, (82, 118, 164))
            for x in range(0, w, 120): cv2.line(img, (x, fy), (x - 40, h), (64, 94, 132), 2)
            cv2.ellipse(img, (w // 2, fy + 58), (int(w * 0.34), 34), 0, 0, 360, (115, 130, 185), -1, cv2.LINE_AA)
            sx0, sx1 = int(w * 0.25), int(w * 0.75); rect(sx0, fy - 112, sx1, fy - 12, (62, 96, 188)); rect(sx0 - 18, fy - 76, sx0 + 16, fy - 8, (52, 82, 165)); rect(sx1 - 16, fy - 76, sx1 + 18, fy - 8, (52, 82, 165)); rect(sx0, fy - 112, sx1, fy - 12, (32, 32, 38), 3)
            rect(w * 0.42, h * 0.12, w * 0.58, h * 0.34, (242, 224, 182)); rect(w * 0.42, h * 0.12, w * 0.58, h * 0.34, (58, 78, 112), 4); return img
        if theme == "indoors_office":
            img[:fy, :] = (224, 228, 234); rect(w * 0.14, h * 0.10, w * 0.62, h * 0.52, (238, 210, 168)); rect(w * 0.14, h * 0.10, w * 0.62, h * 0.52, (72, 78, 92), 5)
            rect(w * 0.66, fy - 72, w * 0.90, fy - 58, (92, 128, 168)); rect(w * 0.72, fy - 122, w * 0.84, fy - 78, (48, 52, 62))
            rect(0, fy, w, h, (138, 142, 152)); cv2.line(img, (0, fy), (w, fy), (82, 86, 98), 3, cv2.LINE_AA); return img
        if theme == "indoors_cafe":
            img[:fy, :] = (118, 138, 178)
            for by in range(20, fy, 36):
                for bx in range(32 if (by // 36) % 2 else 0, w, 64): rect(bx, by, bx + 60, by + 32, (96, 114, 156), 2)
            for lx in (int(w * 0.28), int(w * 0.72)): cv2.line(img, (lx, 0), (lx, 95), (36, 36, 42), 3); cv2.ellipse(img, (lx, 105), (26, 14), 0, 180, 360, (58, 182, 232), -1, cv2.LINE_AA)
            rect(w * 0.38, h * 0.16, w * 0.62, h * 0.44, (54, 68, 48)); rect(w * 0.38, h * 0.16, w * 0.62, h * 0.44, (78, 112, 152), 5); rect(0, fy, w, h, (78, 104, 142)); return img
        if theme in ("indoors_bedroom", "indoors_classroom"):
            img[:fy, :] = (206, 224, 232) if theme == "indoors_bedroom" else (218, 228, 212)
            if theme == "indoors_classroom": rect(w * 0.24, h * 0.14, w * 0.76, h * 0.50, (56, 94, 58)); rect(w * 0.24, h * 0.14, w * 0.76, h * 0.50, (84, 118, 162), 6)
            else: rect(w * 0.08, fy - 92, w * 0.36, fy, (185, 115, 145)); rect(w * 0.08, fy - 115, w * 0.14, fy, (78, 112, 156))
            rect(0, fy, w, h, (110, 145, 178)); return img
        if theme == "stage_spotlight":
            img[:, :] = (34, 24, 38); rect(0, 0, w * 0.12, fy, (48, 36, 138)); rect(w * 0.88, 0, w, fy, (48, 36, 138))
            ov = img.copy(); cv2.fillPoly(ov, [np.array([[int(w * 0.42), 0], [int(w * 0.58), 0], [int(w * 0.86), fy + 20], [int(w * 0.14), fy + 20]], np.int32)], (110, 98, 125), cv2.LINE_AA)
            cv2.addWeighted(ov, 0.35, img, 0.65, 0, img); rect(0, fy, w, h, (52, 42, 62)); cv2.ellipse(img, (w // 2, fy + 20), (int(w * 0.35), 26), 0, 0, 360, (145, 132, 165), -1, cv2.LINE_AA); return img
        cls._sky_grad(img, fy, (238, 178, 110), (250, 224, 188))
        cv2.ellipse(img, (int(w * 0.25), fy + 10), (int(w * 0.35), 95), 0, 180, 360, (92, 178, 98), -1, cv2.LINE_AA)
        cv2.ellipse(img, (int(w * 0.78), fy + 10), (int(w * 0.38), 115), 0, 180, 360, (78, 158, 84), -1, cv2.LINE_AA)
        cls._draw_cloud(img, int(w * 0.20), int(h * 0.18), 32); cls._draw_cloud(img, int(w * 0.72), int(h * 0.14), 38)
        rect(0, fy, w, h, (156, 154, 162)); cv2.line(img, (0, fy), (w, fy), (75, 72, 82), 3, cv2.LINE_AA); return img


@dataclass
class SpeechCue:
    text: str; t0: float; t1: float; style: Optional[TextStyle] = None


@dataclass
class _ActionSeg:
    t0: float; t1: float; eval_fn: Callable[[float, float, RigPose], RigPose]; blend_in: float = 0.16


@dataclass
class _FaceCue:
    t0: float; t1: float; emotion: Optional[str] = None; intensity: float = 1.0
    overrides: Dict[str, Any] = field(default_factory=dict); fade: float = 0.14


class ActorTimeline:
    """Layered Fluent Timeline DSL: body locomotion, gestures & face cues never conflict."""

    def __init__(self, scene: "Scene", character: Character, x: float = 400.0, y: Optional[float] = None,
                 facing: int = 1, scale: float = 1.0, name: Optional[str] = None):
        self.scene, self.character = scene, character
        self.name = name or character.config.name
        self.cur_t, self.cur_x = 0.0, float(x)
        self.cur_y = float(y if y is not None else StageBackgrounds.ground_y(scene.background, scene.height))
        self.cur_facing = 1 if facing >= 0 else -1; self.cur_scale = float(scale); self.cur_emotion: Optional[str] = None
        self.segments: List[_ActionSeg] = []; self.face_cues: List[_FaceCue] = []; self.speech_cues: List[SpeechCue] = []
        self._last_pose = ProceduralMotion.idle(0.0, facing=self.cur_facing)
        self._last_pose.x, self._last_pose.y, self._last_pose.scale = self.cur_x, self.cur_y, self.cur_scale

    def at(self, t: float) -> "ActorTimeline": self.cur_t = float(t); return self
    def wait(self, dur: float) -> "ActorTimeline": return self.idle(dur)

    def emotion(self, emotion: Optional[str], dur: Optional[float] = None, intensity: float = 1.0,
                t0: Optional[float] = None, fade: float = 0.16, **face_overrides) -> "ActorTimeline":
        """Non-blocking facial cue track: omit dur for persistent mood, or specify dur for a timed reaction."""
        st = self.cur_t if t0 is None else float(t0)
        if dur is None:
            self.cur_emotion = emotion
            self.face_cues.append(_FaceCue(st, 1e9, emotion, intensity, dict(face_overrides), fade))
        else:
            self.face_cues.append(_FaceCue(st, st + max(0.02, dur), emotion, intensity, dict(face_overrides), min(fade, dur * 0.4)))
        return self

    def emote(self, emotion: str, dur: Optional[float] = None, intensity: float = 1.0, **face_overrides) -> "ActorTimeline":
        return self.emotion(emotion, dur=dur, intensity=intensity, **face_overrides)

    def clear_emotion(self, t: Optional[float] = None) -> "ActorTimeline":
        ct = self.cur_t if t is None else float(t)
        for fc in self.face_cues:
            if fc.t1 > 1e8: fc.t1 = ct
        self.cur_emotion = None; return self

    def face_cue(self, t0: float, t1: float, emotion: Optional[str] = None, intensity: float = 1.0, fade: float = 0.12, **face_overrides) -> "ActorTimeline":
        self.face_cues.append(_FaceCue(t0, t1, emotion, intensity, dict(face_overrides), fade)); return self

    def wink(self, dur: float = 0.45, eye: str = "R") -> "ActorTimeline":
        k = "eye_open_R" if eye.upper() == "R" else "eye_open_L"
        return self.emotion("happy", dur=dur, **{k: 0.08})

    def look(self, x: float = 0.0, y: float = 0.0, dur: float = 0.6) -> "ActorTimeline":
        return self.emotion(None, dur=dur, look_x=x, look_y=y)

    def blush(self, amount: float = 0.85, dur: float = 1.0) -> "ActorTimeline":
        return self.emotion(None, dur=dur, blush=amount)

    def _push(self, dur: float, fn: Callable[[float, float, RigPose], RigPose], blend: float = 0.16) -> "ActorTimeline":
        t0, t1 = self.cur_t, self.cur_t + max(0.01, dur)
        self.segments.append(_ActionSeg(t0, t1, fn, blend_in=blend)); self.cur_t = t1; return self

    def idle(self, dur: float = 1.0, emotion: Optional[str] = None) -> "ActorTimeline":
        emo, x0, y0, sc, fc = emotion, self.cur_x, self.cur_y, self.cur_scale, self.cur_facing
        if emotion: self.emotion(emotion, dur=dur)
        def _fn(t: float, u: float, prev: RigPose) -> RigPose:
            p = ProceduralMotion.idle(t, facing=fc)
            if emo: p = ProceduralMotion.react(emo, 1.0, fc, p)
            p.x, p.y, p.scale = x0, y0, sc; return p
        return self._push(dur, _fn)

    def move_to(self, target_x: float, target_y: Optional[float] = None, dur: Optional[float] = None,
                speed: float = 155.0, gait: str = "walk", dust: bool = True) -> "ActorTimeline":
        sx, sy, tx, ty = self.cur_x, self.cur_y, float(target_x), float(target_y if target_y is not None else self.cur_y)
        dist = math.hypot(tx - sx, ty - sy); d = dur if dur is not None else max(0.25, dist / max(20.0, speed))
        fc = (1 if tx >= sx else -1) if abs(tx - sx) > 2.0 else self.cur_facing
        sc0 = self.cur_scale; stride_px = 105.0 if gait in ("run", "sprint") else 72.0
        if dust and dist > 20.0:
            npf = max(2, int(dist / stride_px))
            for i in range(npf):
                f = (i + 0.3) / npf
                self.scene.fx_events.append(FXEvent("dust", self.cur_t + d * f, 0.42, lerp(sx, tx, f), lerp(sy, ty, f)))
        gfn = {"run": ProceduralMotion.run, "sprint": ProceduralMotion.sprint, "sneak": ProceduralMotion.sneak}.get(gait, ProceduralMotion.walk)
        def _fn(t: float, u: float, prev: RigPose) -> RigPose:
            cx, cy = lerp(sx, tx, u), lerp(sy, ty, u)
            p = gfn(t, facing=fc, phase=ProceduralMotion.stride_phase_for_distance(math.hypot(cx - sx, cy - sy), stride_px))
            p.x, p.y, p.scale = cx, cy, sc0; return p
        self.cur_x, self.cur_y, self.cur_facing = tx, ty, fc
        return self._push(d, _fn)

    def walk_to(self, target_x: float, target_y: Optional[float] = None, speed: float = 140.0, dur: Optional[float] = None) -> "ActorTimeline":
        return self.move_to(target_x, target_y, dur=dur, speed=speed, gait="walk")
    def run_to(self, target_x: float, target_y: Optional[float] = None, speed: float = 280.0, dur: Optional[float] = None) -> "ActorTimeline":
        return self.move_to(target_x, target_y, dur=dur, speed=speed, gait="run")
    def sneak_to(self, target_x: float, target_y: Optional[float] = None, speed: float = 95.0, dur: Optional[float] = None) -> "ActorTimeline":
        return self.move_to(target_x, target_y, dur=dur, speed=speed, gait="sneak", dust=False)

    def turn(self, target_facing: int, dur: float = 0.55) -> "ActorTimeline":
        fc0, fc1, x0, y0, sc0 = self.cur_facing, (1 if target_facing >= 0 else -1), self.cur_x, self.cur_y, self.cur_scale
        def _fn(t: float, u: float, prev: RigPose) -> RigPose:
            p = ProceduralMotion.mirror_flip(RigPose(facing=fc0), u, fc1); p.x, p.y, p.scale = x0, y0, sc0; return p
        self.cur_facing = fc1; return self._push(dur, _fn, blend=0.10)

    def look_at(self, other: Union["ActorTimeline", float], dur: float = 0.45) -> "ActorTimeline":
        return self.turn(1 if (other.cur_x if isinstance(other, ActorTimeline) else float(other)) >= self.cur_x else -1, dur=dur)

    def jump(self, dur: float = 0.85, height: float = 120.0, to_x: Optional[float] = None) -> "ActorTimeline":
        sx, tx, y0, sc0, fc = self.cur_x, (self.cur_x if to_x is None else float(to_x)), self.cur_y, self.cur_scale, self.cur_facing
        self.scene.fx_events.append(FXEvent("dust", self.cur_t + dur * 0.84, 0.45, tx, y0))
        def _fn(t: float, u: float, prev: RigPose) -> RigPose:
            p = ProceduralMotion.jump(u, height=height, facing=fc); p.x, p.y, p.scale = lerp(sx, tx, u), y0, sc0; return p
        self.cur_x = tx; return self._push(dur, _fn, blend=0.10)

    def _simple_action(self, dur: float, motion_fn: Callable[[float, int], RigPose], emotion: Optional[str] = None) -> "ActorTimeline":
        x0, y0, sc0, fc = self.cur_x, self.cur_y, self.cur_scale, self.cur_facing
        if emotion: self.emotion(emotion, dur=dur)
        def _fn(t: float, u: float, prev: RigPose) -> RigPose:
            p = motion_fn(t, fc); p.x, p.y, p.scale = x0, y0, sc0; return p
        return self._push(dur, _fn)

    def wave(self, dur: float = 1.2, hand: str = "L", emotion: Optional[str] = None) -> "ActorTimeline":
        return self._simple_action(dur, lambda t, fc: ProceduralMotion.wave(t, hand=hand, facing=fc), emotion)
    def dance(self, dur: float = 1.8, style: str = "groove", emotion: Optional[str] = None) -> "ActorTimeline":
        return self._simple_action(dur, lambda t, fc: ProceduralMotion.dance(t, style=style, facing=fc), emotion)
    def cheer(self, dur: float = 1.2, emotion: Optional[str] = None) -> "ActorTimeline":
        return self._simple_action(dur, lambda t, fc: ProceduralMotion.cheer(t, facing=fc), emotion)
    def clap(self, dur: float = 1.2, emotion: Optional[str] = None) -> "ActorTimeline":
        return self._simple_action(dur, lambda t, fc: ProceduralMotion.clap(t, facing=fc), emotion)
    def shrug(self, dur: float = 1.0, emotion: Optional[str] = None) -> "ActorTimeline":
        return self._simple_action(dur, lambda t, fc: ProceduralMotion.shrug(t, facing=fc), emotion)
    def think(self, dur: float = 1.2, emotion: Optional[str] = None) -> "ActorTimeline":
        return self._simple_action(dur, lambda t, fc: ProceduralMotion.think(t, facing=fc), emotion)
    def facepalm(self, dur: float = 1.0, emotion: Optional[str] = None) -> "ActorTimeline":
        return self._simple_action(dur, lambda t, fc: ProceduralMotion.facepalm(t, facing=fc), emotion)
    def nod(self, dur: float = 0.9, emotion: Optional[str] = None) -> "ActorTimeline":
        return self._simple_action(dur, lambda t, fc: ProceduralMotion.nod(t, facing=fc), emotion)
    def shake_head(self, dur: float = 0.9, emotion: Optional[str] = None) -> "ActorTimeline":
        return self._simple_action(dur, lambda t, fc: ProceduralMotion.shake_head(t, facing=fc), emotion)

    def react(self, emotion: str, dur: float = 1.0, intensity: float = 1.0) -> "ActorTimeline":
        self.emotion(emotion, dur=dur, intensity=intensity)
        if emotion == "love":
            self.scene.fx_events.append(FXEvent("hearts", self.cur_t, min(dur, 1.4), self.cur_x, self.cur_y - 165 * self.cur_scale))
        elif emotion in ("awe", "starry"):
            self.scene.fx_events.append(FXEvent("sparkles", self.cur_t, min(dur, 1.2), self.cur_x, self.cur_y - 150 * self.cur_scale))
        return self._simple_action(dur, lambda t, fc: ProceduralMotion.react(emotion, intensity, fc, ProceduralMotion.idle(t, facing=fc)))

    def say(self, text: str, dur: Optional[float] = None, emotion: Optional[str] = None,
            bubble_style: str = "speech", font: str = "comic", font_size: int = 22,
            text_color: Optional[ColorBGR] = None, bg_color: Optional[ColorBGR] = None,
            border_color: Optional[ColorBGR] = None, outline_color: Optional[ColorBGR] = None, outline_w: int = 0) -> "ActorTimeline":
        d = dur if dur is not None else clamp(0.8 + len(text) * 0.055, 1.1, 4.5)
        t0, t1 = self.cur_t, self.cur_t + d; x0, y0, sc0, fc = self.cur_x, self.cur_y, self.cur_scale, self.cur_facing
        if emotion: self.emotion(emotion, dur=d)
        st = TextStyle(font=font, size=font_size, color=text_color or ((248, 250, 255) if bubble_style in ("caption", "neon") else (22, 22, 26)),
                       bg_color=bg_color or ((28, 26, 36) if bubble_style in ("caption", "neon") else ((195, 245, 255) if bubble_style == "shout" else (252, 252, 254))),
                       border_color=border_color or ((255, 215, 70) if bubble_style == "neon" else (24, 24, 28)),
                       outline_color=outline_color, outline_w=outline_w, bubble_style=bubble_style)
        self.speech_cues.append(SpeechCue(text, t0, t1, st))
        if bubble_style == "shout": self.scene.fx_events.append(FXEvent("burst", t0, 0.45, x0 + 48 * fc, y0 - 150 * sc0))
        def _fn(t: float, u: float, prev: RigPose) -> RigPose:
            p = ProceduralMotion.idle(t, facing=fc)
            p = self._apply_face_layer(p, t)
            p = ProceduralMotion.lipsync_text(p, text, t - t0, d, talk_gesture=True, preserve_expression=True)
            p.x, p.y, p.scale = x0, y0, sc0; return p
        return self._push(d, _fn)

    def _apply_face_layer(self, p: RigPose, t: float) -> RigPose:
        active = [fc for fc in self.face_cues if fc.t0 <= t <= fc.t1]
        if not active: return p
        for fc in active:
            if fc.emotion:
                target = ProceduralMotion.react(fc.emotion, fc.intensity, p.facing, p, face_only=True, preserve_blink=True).face
                for k, v in fc.overrides.items():
                    if hasattr(target, k): setattr(target, k, v)
                w = 1.0
                if fc.fade > 0.005:
                    if t - fc.t0 < fc.fade: w = smoothstep((t - fc.t0) / fc.fade)
                    elif fc.t1 < 1e8 and fc.t1 - t < fc.fade: w = min(w, smoothstep((fc.t1 - t) / fc.fade))
                p.face = p.face.lerp(target, w) if w < 0.999 else target
            elif fc.overrides:
                target = p.face.copy()
                for k, v in fc.overrides.items():
                    if hasattr(target, k): setattr(target, k, v)
                w = smoothstep((t - fc.t0) / fc.fade) if (fc.fade > 0.005 and t - fc.t0 < fc.fade) else (
                    smoothstep((fc.t1 - t) / fc.fade) if (fc.fade > 0.005 and fc.t1 < 1e8 and fc.t1 - t < fc.fade) else 1.0)
                p.face = p.face.lerp(target, w) if w < 0.999 else target
        return p

    def pose_at(self, t: float) -> RigPose:
        if not self.segments:
            return self._apply_face_layer(self._last_pose.copy(), t)
        prev_pose = self._last_pose.copy()
        for seg in self.segments:
            if seg.t0 <= t <= seg.t1:
                u = clamp((t - seg.t0) / max(1e-5, seg.t1 - seg.t0), 0.0, 1.0)
                cur = self._apply_face_layer(seg.eval_fn(t, u, prev_pose), t)
                if seg.blend_in > 0.005 and (t - seg.t0) < seg.blend_in:
                    cur = prev_pose.lerp(cur, smoothstep((t - seg.t0) / seg.blend_in))
                return cur
            if t > seg.t1:
                prev_pose = self._apply_face_layer(seg.eval_fn(seg.t1, 1.0, prev_pose), seg.t1)
        return self._apply_face_layer(prev_pose, t)

    def speech_at(self, t: float) -> Optional[SpeechCue]:
        for cue in self.speech_cues:
            if cue.t0 <= t <= cue.t1: return cue
        return None


@dataclass
class Actor:
    character: Character; pose_fn: Callable[[float], RigPose]; speech_fn: Optional[Callable[[float], Optional[Union[str, SpeechCue]]]] = None


@dataclass
class _TitleItem:
    text: str; t0: float; t1: float; xy: Pt; font: str; size: int; color: ColorBGR; outline_color: ColorBGR; outline_w: int; bg_box: Optional[ColorBGR]


class Scene:
    def __init__(self, width: int = 1280, height: int = 720, background: str = "outside_green",
                 world_light_dir: Pt = (-0.62, -0.78), ssaa: int = 2, duration: float = 5.0):
        self.width, self.height, self.background, self.world_light_dir, self.ssaa = width, height, background, world_light_dir, ssaa
        self.duration = float(duration); self.actors: List[Actor] = []; self.timelines: List[ActorTimeline] = []
        self.fx_events: List[FXEvent] = []; self.titles: List[_TitleItem] = []
        self.camera = Camera2D(cx=width * 0.5, cy=height * 0.5, zoom=1.0); self.camera_fn: Optional[Callable[[float], Camera2D]] = None

    @classmethod
    def quick(cls, background: str = "outside_green", duration: float = 5.0, width: int = 1280, height: int = 720, ssaa: int = 2) -> "Scene":
        return cls(width=width, height=height, background=background, ssaa=ssaa, duration=duration)

    def ground_y(self) -> float: return StageBackgrounds.ground_y(self.background, self.height)

    def actor(self, style_or_char: Union[str, Character], x: float = 400.0, y: Optional[float] = None,
              facing: int = 1, scale: float = 1.0, **overrides) -> ActorTimeline:
        ch = style_or_char if isinstance(style_or_char, Character) else create_character(style_or_char, **overrides)
        tl = ActorTimeline(self, ch, x=x, y=y, facing=facing, scale=scale)
        self.timelines.append(tl); self.actors.append(Actor(ch, tl.pose_at, tl.speech_at)); return tl

    def add_actor(self, character: Character, pose_fn: Callable[[float], RigPose], speech_fn: Optional[Callable[[float], Optional[str]]] = None) -> Actor:
        a = Actor(character, pose_fn, speech_fn); self.actors.append(a); return a

    def add_title(self, text: str, t0: float = 0.0, t1: Optional[float] = None, xy: Optional[Pt] = None, font: str = "bangers",
                  size: int = 52, color: ColorBGR = (80, 235, 255), outline_color: ColorBGR = (20, 20, 26), outline_w: int = 4) -> "Scene":
        self.titles.append(_TitleItem(text, t0, t1 or self.duration, xy or (self.width * 0.5, 62.0), font, size, color, outline_color, outline_w, None)); return self

    def add_subtitle(self, text: str, t0: float, t1: float, font: str = "sans", size: int = 26) -> "Scene":
        self.titles.append(_TitleItem(text, t0, t1, (self.width * 0.5, self.height - 42.0), font, size, (250, 250, 252), (16, 16, 20), 2, (24, 24, 30))); return self

    def cam_follow(self, tl: ActorTimeline, zoom: float = 1.15, offset_y: float = -80.0) -> "Scene":
        self.camera_fn = lambda t: Camera2D(tl.pose_at(t).x, tl.pose_at(t).y + offset_y, zoom); return self

    def cam_pan(self, x0: float, x1: float, t0: float = 0.0, t1: Optional[float] = None, zoom0: float = 1.0, zoom1: float = 1.0) -> "Scene":
        end = t1 or self.duration
        self.camera_fn = lambda t: Camera2D(lerp(x0, x1, Easing.ease_in_out(clamp((t - t0) / max(0.05, end - t0), 0.0, 1.0))),
                                            self.height * 0.5, lerp(zoom0, zoom1, Easing.ease_in_out(clamp((t - t0) / max(0.05, end - t0), 0.0, 1.0))))
        return self

    def render_frame(self, t: float) -> np.ndarray:
        cam = self.camera_fn(t) if self.camera_fn else self.camera
        frame = StageBackgrounds.get(self.background, self.width, self.height, t, cam_x=cam.cx - self.width * 0.5)
        evaluated = []
        for actor in self.actors:
            p = actor.pose_fn(t).copy(); sx, sy, sc = cam.world_to_screen(p.x, p.y, self.width, self.height, t)
            sp = p.copy(); sp.x, sp.y, sp.scale = sx, sy, p.scale * sc; evaluated.append((p.y, actor, sp))
        evaluated.sort(key=lambda item: item[0])
        for _, actor, sp in evaluated:
            actor.character.draw_onto(frame, sp, ssaa=self.ssaa, world_light_dir=self.world_light_dir)
        if self.fx_events: FXSystem.render_events(frame, self.fx_events, cam, t)
        occupied: List[Tuple[int, int, int, int]] = []
        for _, actor, sp in evaluated:
            if actor.speech_fn:
                val = actor.speech_fn(t)
                anchor = actor.character.bubble_anchor(sp)
                if isinstance(val, SpeechCue):
                    draw_speech_bubble(frame, val.text, anchor, offset_xy=(0.0, -76.0 * sp.scale), style=val.style, occupied_rects=occupied)
                elif isinstance(val, str) and val:
                    draw_speech_bubble(frame, val, anchor, offset_xy=(0.0, -76.0 * sp.scale), occupied_rects=occupied)
        for ti in self.titles:
            if ti.t0 <= t <= ti.t1:
                draw_text_overlay(frame, ti.text, ti.xy, font=ti.font, size=ti.size, color=ti.color, outline_color=ti.outline_color, outline_w=ti.outline_w, bg_box=ti.bg_box)
        return frame


class VideoDirector:
    @staticmethod
    def render_mp4(scene: Scene, out_path: str, duration: Optional[float] = None, fps: int = 24) -> int:
        dur = duration if duration is not None else scene.duration; nf = max(1, int(round(dur * fps)))
        vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (scene.width, scene.height))
        if not vw.isOpened(): raise RuntimeError(f"Could not open VideoWriter for {out_path}")
        for i in range(nf): vw.write(scene.render_frame(i / fps))
        vw.release(); return nf

    @staticmethod
    def render_gif(scene: Scene, out_path: str, duration: Optional[float] = None, fps: int = 16, scale: float = 0.5) -> int:
        if not HAS_IMAGEIO: raise RuntimeError("imageio required for GIF export")
        dur = duration if duration is not None else scene.duration; nf = max(1, int(round(dur * fps)))
        w, h = max(16, int(scene.width * scale)), max(16, int(scene.height * scale))
        with imageio.get_writer(out_path, fps=fps, loop=0) as wtr:
            for i in range(nf):
                bgr = scene.render_frame(i / fps)
                wtr.append_data(cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA) if scale != 1.0 else bgr, cv2.COLOR_BGR2RGB))
        return nf

    @staticmethod
    def render_storyboard(scene: Scene, out_path: str, times: Sequence[float] = (0.4, 1.4, 2.4, 3.6), cols: int = 2) -> np.ndarray:
        panels = []
        for t in times:
            fr = cv2.resize(scene.render_frame(t), (640, 360), interpolation=cv2.INTER_AREA)
            cv2.putText(fr, f"t={t:.1f}s", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 4, cv2.LINE_AA)
            cv2.putText(fr, f"t={t:.1f}s", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
            panels.append(fr)
        grid = np.vstack([np.hstack(panels[i:i + cols]) for i in range(0, len(panels), cols)])
        cv2.imwrite(out_path, grid); return grid


# =============================================================================
# 10. BUILT-IN DEMO SUITE (ALL 25 CHARACTERS, LAYERED TIMELINE SKITS & BACKGROUNDS)
# =============================================================================

def _at(p: RigPose, x: float, y: float) -> RigPose: p.x, p.y = x, y; return p


def render_all_characters_sheet(out_path: str = "lineup_all_25.png", styles: Optional[Sequence[str]] = None) -> np.ndarray:
    st_list = list(styles or CHARACTER_STYLES.keys()); cols = 5; rows = math.ceil(len(st_list) / cols); cw, ch = 290, 340
    sheet = np.full((rows * ch, cols * cw, 3), (242, 240, 236), dtype=np.uint8)
    for idx, st in enumerate(st_list):
        r, c = divmod(idx, cols)
        create_character(st).draw_onto(sheet, _at(ProceduralMotion.wave(0.15, facing=1), c * cw + cw * 0.5, r * ch + ch * 0.86), ssaa=2)
        cv2.putText(sheet, f"{idx+1}. {st}", (c * cw + 12, r * ch + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (35, 35, 42), 2, cv2.LINE_AA)
    cv2.imwrite(out_path, sheet); return sheet


def build_skit_outdoor_adventure() -> Scene:
    sc = Scene.quick("outside_green", duration=4.5)
    sc.add_title("TOONFORGE V3 STUDIO!", 0.0, 2.2, font="bangers", size=54)
    luigi = sc.actor("luigi_cartoon", x=180, facing=1)
    luigi.wave(0.8).say("Let's-a go!", dur=1.1, emotion="excited", bubble_style="shout", font="bangers", font_size=28).walk_to(480, speed=150).jump(height=120)
    shiba = sc.actor("shiba_meme", x=920, facing=-1, hat="crown")
    shiba.idle(0.9, emotion="happy").say("Such smooth! Very 2.5D!", dur=1.4, font="comic", font_size=22).turn(1, 0.6).dance(1.5)
    wizard = sc.actor("wizard", x=1120, facing=-1)
    wizard.idle(1.8).say("Behold the Google Font magic!", dur=1.6, emotion="proud", bubble_style="thought", font="comic", font_size=22).cheer(1.1)
    return sc


def build_skit_meme_cafe() -> Scene:
    sc = Scene.quick("indoors_cafe", duration=4.2)
    pepe = sc.actor("pepe_meme", x=250, facing=1, glasses="cool_shades")
    pepe.say("Feels bad man...", dur=1.4, emotion="sad").turn(-1, 0.7).say("Jk, very smug!", dur=1.2, emotion="smug", bubble_style="shout", font="bangers", font_size=26).dance(0.9)
    shiba = sc.actor("shiba_meme", x=620, facing=-1, hat="crown", top="suit", top_color="#3B486B", accessory="tie")
    shiba.walk_to(500, speed=120).say("Such rig! Much zero-gap!", dur=1.5, emotion="happy").idle(1.5)
    luigi = sc.actor("luigi_cartoon", x=820, facing=-1)
    luigi.idle(1.8).jump(0.9, 115.0).say("Wahoo! Mamma mia!", dur=1.4, emotion="laugh", font="bangers", font_size=26)
    peter = sc.actor("family_guy_cartoon", x=1060, facing=-1)
    peter.idle(1.8).react("shocked", 1.1).react("laugh", 1.3)
    return sc


def build_skit_band_jam() -> Scene:
    sc = Scene.quick("stage_spotlight", duration=4.0)
    sc.add_actor(create_character("beatles_cartoon", prop_R="guitar"), lambda t: _at(ProceduralMotion.dance(t, "groove", 1), 240, 562))
    sc.add_actor(create_character("rubberhose_1930", prop_R="mic"),
                 lambda t: _at(ProceduralMotion.lipsync_text(ProceduralMotion.dance(t, "disco", 1), "HELLO EVERYBODY ROCK AND ROLL!", t, 4.0), 460, 562),
                 lambda t: "Yeah! Yeah! Yeah!" if t < 2.2 else None)
    sc.add_actor(create_character("anime_chibi", hat="headphones"),
                 lambda t: _at(ProceduralMotion.react("love" if (t % 2) > 1 else "happy", 1.0, 1, ProceduralMotion.dance(t)), 680, 562))
    sc.add_actor(create_character("cutout_paper"), lambda t: _at(ProceduralMotion.dance(t + 0.4, "groove", -1), 900, 562))
    sc.add_actor(create_character("robo_mech"),
                 lambda t: _at(ProceduralMotion.lipsync_text(ProceduralMotion.dance(t + 0.2, "disco", -1), "BEEP BOOP SYNTH WAVE", t, 4.0), 1100, 562))
    sc.camera_fn = lambda t: Camera2D(640.0 + math.sin(t * 1.4) * 35.0, 360.0, 1.0 + math.sin(t * 2.0) * 0.05)
    return sc


def run_demo_suite(out_dir: str = "toonforge_v3_outputs") -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True); outs: Dict[str, str] = {}
    outs["lineup_25"] = os.path.join(out_dir, "lineup_all_25.png"); render_all_characters_sheet(outs["lineup_25"])
    for fn, sc in [("skit_outdoor_adventure.mp4", build_skit_outdoor_adventure()),
                   ("skit_meme_cafe.mp4", build_skit_meme_cafe()),
                   ("skit_band_jam.mp4", build_skit_band_jam())]:
        p = os.path.join(out_dir, fn); VideoDirector.render_mp4(sc, p, duration=sc.duration, fps=24); outs[fn] = p
    return outs


if __name__ == "__main__":
    print("Generated v3 outputs:", run_demo_suite("toonforge_v3_outputs"))

