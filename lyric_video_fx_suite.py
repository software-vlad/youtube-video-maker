#!/usr/bin/env python3
"""
lyric_video_fx_suite.py - Pythonic Kinetic Lyric Video Engine
OpenCV + Pillow + NumPy + FFmpeg + On-Demand Google Fonts
"""

from __future__ import annotations
import argparse, concurrent.futures, json, math, os, re, subprocess, sys
import tempfile, time, urllib.parse, urllib.request, wave
from dataclasses import dataclass, field
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ==============================================================================
# 1. CORE MATH, EASING & PIXEL COMPOSITING
# ==============================================================================

def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))

def ease_out_back(t: float, s: float = 1.70158) -> float:
    t = clamp01(t) - 1.0
    return 1.0 + (s + 1.0) * (t ** 3) + s * (t ** 2)

def ease_out_cubic(t: float) -> float:
    return 1.0 - (1.0 - clamp01(t)) ** 3

def parse_color(c: Any, default: Tuple[int, int, int] = (255, 255, 255)) -> Tuple[int, int, int]:
    if isinstance(c, (tuple, list)) and len(c) >= 3:
        return int(c[0]), int(c[1]), int(c[2])
    if isinstance(c, str):
        c = c.strip().lower()
        palette = {
            "white": (255, 255, 255), "black": (12, 12, 16), "hot_pink": (255, 35, 145),
            "cyber_cyan": (0, 240, 255), "acid_lime": (150, 255, 30), "gold": (255, 210, 35),
            "crimson": (245, 25, 65), "violet": (185, 55, 255), "tangerine": (255, 115, 20),
            "ice_blue": (140, 220, 255), "toxic_green": (45, 255, 85), "neon_yellow": (255, 242, 35)
        }
        if c in palette: return palette[c]
        if c.startswith("#") and len(c) in (4, 7):
            s = c[1:]
            if len(s) == 3: s = "".join(ch * 2 for ch in s)
            return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    return default

def blend_rgba(bg: np.ndarray, fg: np.ndarray, x: int, y: int, opacity: float = 1.0) -> np.ndarray:
    """Tight bounding-box integer uint16 alpha blender."""
    if opacity <= 0.002: return bg
    bh, bw = bg.shape[:2]
    fh, fw = fg.shape[:2]

    a_ch = fg[..., 3]
    ys, xs = np.where(a_ch > 0)
    if len(xs) == 0: return bg
    y0, y1, x0, x1 = int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1
    fg, x, y, fh, fw = fg[y0:y1, x0:x1], x + x0, y + y0, y1 - y0, x1 - x0

    x1_c, y1_c = max(0, x), max(0, y)
    x2_c, y2_c = min(bw, x + fw), min(bh, y + fh)
    if x2_c <= x1_c or y2_c <= y1_c: return bg

    fx1, fy1 = x1_c - x, y1_c - y
    fx2, fy2 = fx1 + (x2_c - x1_c), fy1 + (y2_c - y1_c)

    a = fg[fy1:fy2, fx1:fx2, 3:4].astype(np.uint16)
    if opacity < 0.995: a = (a * int(round(opacity * 256.0))) >> 8
    a_adj = a + (a >> 7)
    inv_a = 256 - a_adj

    roi = bg[y1_c:y2_c, x1_c:x2_c].astype(np.uint16)
    fg_rgb = fg[fy1:fy2, fx1:fx2, :3].astype(np.uint16)
    bg[y1_c:y2_c, x1_c:x2_c] = ((roi * inv_a + fg_rgb * a_adj) >> 8).astype(np.uint8)
    return bg


# ==============================================================================
# 2. DYNAMIC GOOGLE FONTS DOWNLOADER & RESOLVER
# ==============================================================================

POPULAR_GOOGLE_FONTS = [
    "Bebas Neue", "Anton", "Righteous", "Rubik Glitch", "Press Start 2P",
    "Creepster", "Monoton", "Black Ops One", "Permanent Marker", "Cinzel",
    "Pacifico", "Orbitron", "Russo One", "Faster One", "Alfa Slab One",
    "Silkscreen", "Syne", "Modak", "Dela Gothic One", "Bungee Shade"
]

class FontManager:
    """Dynamically fetches and caches any Google Font .ttf on the fly."""

    def __init__(self, cache_dir: str = "./fonts"):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.fonts: Dict[str, str] = {}
        self.pil_cache: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}
        self._index_local()

    def _index_local(self):
        for p in list(self.dir.glob("*.ttf")) + list(self.dir.glob("*.otf")):
            slug = re.sub(r'[^a-z0-9]', '', p.stem.lower())
            self.fonts[slug] = str(p)

    def fetch(self, family: str, weight: int = 900) -> Optional[str]:
        slug = re.sub(r'[^a-z0-9]', '', family.lower())
        if slug in self.fonts: return self.fonts[slug]

        headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}
        encoded = urllib.parse.quote(family)

        for w in (weight, 700, 400, ""):
            spec = f":wght@{w}" if w else ""
            url = f"https://fonts.googleapis.com/css2?family={encoded}{spec}&display=swap"
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=5) as resp:
                    css = resp.read().decode("utf-8")
                links = re.findall(r'url\((https://fonts\.gstatic\.com/[^)]+\.(?:ttf|otf))\)', css)
                if links:
                    dest = self.dir / f"{slug}.ttf"
                    with urllib.request.urlopen(links[-1], timeout=10) as font_resp:
                        dest.write_bytes(font_resp.read())
                    self.fonts[slug] = str(dest)
                    print(f"[Fonts] Downloaded Google Font: {family} -> {dest}")
                    return str(dest)
            except Exception:
                continue
        return None

    def get_font_path(self, font_name: str = "Bebas Neue") -> str:
        slug = re.sub(r'[^a-z0-9]', '', (font_name or "Bebas Neue").lower())
        if slug in self.fonts: return self.fonts[slug]

        path = self.fetch(font_name)
        if path: return path

        if self.fonts: return next(iter(self.fonts.values()))

        # System fallback
        for sys_path in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                         "/System/Library/Fonts/HelveticaNeue.ttc", "C:\\Windows\\Fonts\\arial.ttf"]:
            if os.path.exists(sys_path): return sys_path

        raise FileNotFoundError("No local fonts or network access to download Google Fonts.")

    def get_pil(self, font_name: str, size: int) -> ImageFont.FreeTypeFont:
        path = self.get_font_path(font_name)
        key = (path, size)
        if key not in self.pil_cache:
            self.pil_cache[key] = ImageFont.truetype(path, size)
        return self.pil_cache[key]

    def download_pack(self, families: Sequence[str] = POPULAR_GOOGLE_FONTS):
        print(f"[Fonts] Downloading pack of {len(families)} Google Fonts...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            ex.map(self.fetch, families)


# ==============================================================================
# 3. VECTORIZED PROCEDURAL TEXTURE & SHADER ENGINE
# ==============================================================================

class TextureEngine:
    """Numpy shader engine generating animated fills for glyph interiors."""

    @staticmethod
    def render(style: str, h: int, w: int, t: float = 0.0, color: Any = "white") -> np.ndarray:
        style = (style or "solid").lower()
        base_rgb = parse_color(color)
        if style == "solid":
            out = np.empty((h, w, 3), dtype=np.uint8)
            out[...] = base_rgb
            return out

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ny = yy / max(1.0, float(h - 1))
        nx = xx / max(1.0, float(w - 1))

        if style == "chrome":
            horizon = 0.52 + 0.03 * np.sin(nx * 6.0 + t * 2.0)
            above = ny < horizon
            rgb = np.zeros((h, w, 3), dtype=np.float32)
            t_sky = np.clip(ny / np.maximum(0.01, horizon), 0, 1)
            rgb[above] = np.stack([70 + 185 * t_sky[above], 175 + 80 * t_sky[above], np.full_like(t_sky[above], 255)], axis=-1)
            t_gnd = np.clip((ny - horizon) / np.maximum(0.01, 1.0 - horizon), 0, 1)
            rgb[~above] = np.stack([35 + 195 * t_gnd[~above], 18 + 140 * t_gnd[~above], 65 + 185 * t_gnd[~above]], axis=-1)
            glare = np.exp(-((ny - horizon) ** 2) / 0.0015) * 200.0
            sweep = np.exp(-((nx * 0.7 + ny * 0.4 - ((t * 0.6) % 1.3)) ** 2) / 0.007) * 150.0
            return np.clip(rgb + (glare + sweep)[..., None], 0, 255).astype(np.uint8)

        if style == "gold":
            horizon = 0.50
            rgb = np.where(
                ny[..., None] < horizon,
                np.stack([np.full_like(ny, 255.0), 180 + 75 * ny, 40 + 150 * ny], axis=-1),
                np.stack([220 - 40 * ny, 110 + 100 * ny, 20 + 40 * ny], axis=-1)
            )
            glare = np.exp(-((ny - horizon) ** 2) / 0.0018) * 180.0
            return np.clip(rgb + glare[..., None], 0, 255).astype(np.uint8)

        if style == "zebra":
            wave = np.sin(xx * 0.12 + yy * 0.08 + np.sin(yy * 0.05 + t * 2.0) * 10.0)
            stripe = np.clip((wave + 0.1) * 6.0, 0.0, 1.0)
            dark, light = np.array([16, 12, 24]), np.array([250, 245, 255])
            return (dark * (1.0 - stripe[..., None]) + light * stripe[..., None]).astype(np.uint8)

        if style == "rainbow":
            hue = (nx * 1.2 + ny * 0.4 - t * 0.6) % 1.0
            r = np.clip(np.abs(hue * 6.0 - 3.0) - 1.0, 0.0, 1.0)
            g = np.clip(2.0 - np.abs(hue * 6.0 - 2.0), 0.0, 1.0)
            b = np.clip(2.0 - np.abs(hue * 6.0 - 4.0), 0.0, 1.0)
            return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)

        if style == "fire":
            v = (np.sin(xx * 0.05 + t * 3.0) + np.sin(yy * 0.06 + t * 5.0) + np.sin((xx + yy) * 0.04 + t * 4.0)) / 3.0
            heat = np.clip(0.55 + 0.45 * v + (ny - 0.45) * 0.8, 0.0, 1.0)
            return np.stack([
                np.clip(heat * 3.0, 0, 1) * 255,
                np.clip((heat - 0.3) * 2.4, 0, 1) * 255,
                np.clip((heat - 0.7) * 3.5, 0, 1) * 255
            ], axis=-1).astype(np.uint8)

        # Default fallback: solid
        out = np.empty((h, w, 3), dtype=np.uint8)
        out[...] = base_rgb
        return out


# ==============================================================================
# 4. GLYPH STYLING, EXTRUSIONS & OUTLINES
# ==============================================================================

class GlyphRenderer:
    """Renders text into styled RGBA layers (outlines, 3D blocks, bevels, drips)."""

    def __init__(self, font_manager: FontManager):
        self.fm = font_manager
        self.cache: Dict[Tuple[Any, ...], np.ndarray] = {}

    def get_mask(self, text: str, font_name: str, size: int) -> np.ndarray:
        font = self.fm.get_pil(font_name, size)
        lines = text.splitlines() or [text]
        d = ImageDraw.Draw(Image.new("L", (8, 8)))
        line_boxes = [d.textbbox((0, 0), ln, font=font) for ln in lines]
        max_w = max(b[2] - b[0] for b in line_boxes) if line_boxes else 20
        ascent, descent = font.getmetrics()
        line_h = ascent + descent + int(size * 0.2)
        pad = int(size * 0.4)

        w, h = max_w + pad * 2, line_h * len(lines) + pad * 2
        img = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(img)
        cy = pad
        for ln in lines:
            b = draw.textbbox((0, 0), ln, font=font)
            cx = pad + (max_w - (b[2] - b[0])) // 2 - b[0]
            draw.text((cx, cy - b[1]), ln, font=font, fill=255)
            cy += line_h

        arr = np.array(img, dtype=np.uint8)
        ys, xs = np.where(arr > 0)
        if len(xs) == 0: return arr
        x0, x1 = max(0, int(xs.min()) - 10), min(w, int(xs.max()) + 11)
        y0, y1 = max(0, int(ys.min()) - 10), min(h, int(ys.max()) + 11)
        return arr[y0:y1, x0:x1]

    def render_glyph(
        self,
        text: str,
        font_name: str = "Bebas Neue",
        size: int = 90,
        fill_style: str = "solid",
        color: Any = "white",
        outline_w: int = 4,
        outline_color: Any = "black",
        depth_3d: int = 0,
        color_3d: Any = "hot_pink",
        t: float = 0.0,
        bevel: bool = False,
    ) -> np.ndarray:
        mask = self.get_mask(text, font_name, size)
        h, w = mask.shape
        pad = max(outline_w + depth_3d + 6, 10)
        canvas = np.zeros((h + pad * 2, w + pad * 2, 4), dtype=np.uint8)
        cx, cy = pad, pad

        # 1. 3D Extrusion
        if depth_3d > 0:
            c3d = parse_color(color_3d)
            for d in range(depth_3d, 0, -1):
                m_layer = cv2.dilate(mask, np.ones((outline_w * 2 + 1, outline_w * 2 + 1), np.uint8)) if outline_w else mask
                blend_rgba(canvas, np.dstack([np.full((h, w, 3), c3d, dtype=np.uint8), m_layer]), cx + d, cy + d)

        # 2. Outer Outline
        if outline_w > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (outline_w * 2 + 1, outline_w * 2 + 1))
            out_mask = cv2.dilate(mask, k)
            oc = parse_color(outline_color)
            blend_rgba(canvas, np.dstack([np.full((h, w, 3), oc, dtype=np.uint8), out_mask]), cx, cy)

        # 3. Interior Fill Texture
        fill = TextureEngine.render(fill_style, h, w, t, color=color)
        if bevel:
            er = cv2.erode(mask, np.ones((3, 3), np.uint8))
            diff = np.clip(mask.astype(np.float32) - np.roll(er, (2, 2), (0, 1)), 0, 255)
            fill = np.clip(fill.astype(np.float32) + diff[..., None] * 0.5, 0, 255).astype(np.uint8)

        blend_rgba(canvas, np.dstack([fill, mask]), cx, cy)
        return canvas


# ==============================================================================
# 5. POST-FX SHADERS & AUDIO ANALYZER
# ==============================================================================

class PostFX:
    """High-speed vector effects: neon glow, chromatic aberration, glints, bursts."""

    @staticmethod
    def chromatic(rgba: np.ndarray, shift: int = 5) -> np.ndarray:
        if shift <= 0: return rgba
        out = rgba.copy()
        s = min(rgba.shape[1] // 4, shift)
        out[:, s:, 0] = np.maximum(out[:, s:, 0], rgba[:, :-s, 0])
        out[:, :-s, 2] = np.maximum(out[:, :-s, 2], rgba[:, s:, 2])
        return out

    @staticmethod
    def glow(bg: np.ndarray, mask: np.ndarray, x: int, y: int, color: Any = "cyber_cyan", radius: int = 25) -> np.ndarray:
        col = np.array(parse_color(color), dtype=np.float32)
        k = radius | 1
        blurred = cv2.GaussianBlur(mask, (k, k), 0).astype(np.float32) / 255.0
        glow_rgb = np.clip(blurred[..., None] * col, 0, 255).astype(np.uint8)
        return blend_rgba(bg, np.dstack([glow_rgb, (blurred * 255).astype(np.uint8)]), x, y)

    @staticmethod
    def shockwave(bg: np.ndarray, cx: int, cy: int, progress: float, max_r: int = 260) -> np.ndarray:
        if not (0.0 <= progress <= 1.0): return bg
        r = int(max_r * ease_out_cubic(progress))
        alpha = (1.0 - progress) ** 1.5
        thick = max(2, int(8 * (1.0 - progress)))
        col = (int(0 * alpha), int(240 * alpha), int(255 * alpha))
        cv2.circle(bg, (cx, cy), r, col, thick, cv2.LINE_AA)
        return bg

    @staticmethod
    def glints(bg: np.ndarray, pts: Sequence[Tuple[int, int]], t: float) -> np.ndarray:
        for idx, (px, py) in enumerate(pts):
            pulse = max(0.0, math.sin(t * 8.0 + idx * 1.5)) ** 3
            if pulse < 0.2: continue
            sz = int(8 + 14 * pulse)
            c = (255, 255, int(200 + 55 * pulse))
            cv2.line(bg, (px - sz, py), (px + sz, py), c, 2, cv2.LINE_AA)
            cv2.line(bg, (px, py - sz), (px, py + sz), c, 2, cv2.LINE_AA)
            cv2.circle(bg, (px, py), 2, (255, 255, 255), -1)
        return bg


class AudioEnvelope:
    """Extracts per-frame beat reactivity and spectrum via FFT."""

    def __init__(self, audio_path: Optional[str] = None, fps: float = 30.0):
        self.fps = fps
        self.energy = np.zeros(1, dtype=np.float32)
        if audio_path and os.path.exists(audio_path):
            self._load(audio_path)

    def _load(self, path: str):
        tmp = None
        if not path.lower().endswith(".wav"):
            tmp = tempfile.mktemp(suffix=".wav")
            subprocess.run(["ffmpeg", "-y", "-i", path, "-ac", "1", "-ar", "22050", tmp],
                           capture_output=True, check=True)
            path = tmp
        try:
            with wave.open(path, "rb") as wf:
                sr, n_frames = wf.getframerate(), wf.getnframes()
                raw = wf.readframes(n_frames)
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            hop = int(sr / self.fps)
            n_steps = max(1, len(samples) // hop)
            energy = np.zeros(n_steps, dtype=np.float32)
            for i in range(n_steps):
                seg = samples[i * hop:i * hop + 1024]
                if len(seg) > 0:
                    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
                    energy[i] = np.mean(spec[:12]) # Bass energy
            top = np.percentile(energy, 95) or 1.0
            self.energy = np.clip(energy / top, 0.0, 1.0)
        finally:
            if tmp and os.path.exists(tmp): os.remove(tmp)

    def pulse(self, t: float) -> float:
        idx = min(len(self.energy) - 1, max(0, int(t * self.fps)))
        return float(self.energy[idx])


# ==============================================================================
# 6. AUDIO-REACTIVE PROCEDURAL BACKGROUNDS
# ==============================================================================

class BackgroundRenderer:
    """High-speed vectorized canvas generator with beat-reactive shaders."""

    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.sw, self.sh = w // 4, h // 4
        yy, xx = np.mgrid[0:self.sh, 0:self.sw].astype(np.float32)
        self.ny = yy / max(1.0, float(self.sh))
        self.nx = xx / max(1.0, float(self.sw))

    def render(self, style: str, t: float, beat: float = 0.0) -> np.ndarray:
        style = (style or "cyber_grid").lower()

        if style == "cyber_grid":
            horizon = 0.52
            frame = np.zeros((self.sh, self.sw, 3), dtype=np.float32)
            # Sky
            sky = self.ny < horizon
            frame[sky] = np.stack([10 + 40 * self.ny[sky], 6 + 12 * self.ny[sky], 30 + 80 * self.ny[sky]], axis=-1)
            # Ground grid
            gnd = ~sky
            depth = np.maximum(0.015, self.ny[gnd] - horizon)
            px = np.abs(np.sin(((self.nx[gnd] - 0.5) / depth) * math.pi * 1.5))
            pz = np.abs(np.sin((0.2 / depth + t * 2.5) * math.pi * 1.2))
            grid = np.maximum(np.exp(-px * 16.0), np.exp(-pz * 14.0)) * (0.8 + 0.4 * beat)
            frame[gnd] = np.stack([grid * 240, grid * 60, grid * 255], axis=-1)
            # Horizon glow
            h_glow = np.exp(-((self.ny - horizon) ** 2) / 0.001) * 220.0 * (0.7 + 0.3 * beat)
            frame += h_glow[..., None] * np.array([1.0, 0.2, 0.8], dtype=np.float32)
            return cv2.resize(np.clip(frame, 0, 255).astype(np.uint8), (self.w, self.h))

        if style == "y2k_vortex":
            cx, cy = self.nx - 0.5, self.ny - 0.5
            rad = np.sqrt(cx * cx + cy * cy) + 1e-4
            ang = np.arctan2(cy, cx)
            beams = (np.sin(ang * 12.0 + t * 3.0 + rad * 3.0) * 0.5 + 0.5) ** 2
            ring = np.exp(-(((rad - ((t * 0.8) % 1.2)) ** 2) / 0.008)) * (0.5 + 0.5 * beat)
            rgb = np.stack([40 + beams * 180, 10 + ring * 220, 70 + beams * 140], axis=-1)
            return cv2.resize(np.clip(rgb, 0, 255).astype(np.uint8), (self.w, self.h))

        # Default void / gradient
        rgb = np.stack([
            np.full_like(self.ny, 12 + 20 * beat),
            14 + 40 * self.ny,
            24 + 60 * self.ny
        ], axis=-1)
        return cv2.resize(np.clip(rgb, 0, 255).astype(np.uint8), (self.w, self.h))


# ==============================================================================
# 7. LYRIC PROJECT BUILDER & CHOREOGRAPHY SPEC
# ==============================================================================

@dataclass
class LyricEvent:
    word: str
    start: float
    end: float
    pos: Tuple[float, float] = (0.5, 0.5)
    font: str = "Bebas Neue"
    size: int = 90
    fill: str = "solid"
    color: Any = "white"
    outline_w: int = 5
    outline_color: Any = "black"
    depth_3d: int = 0
    color_3d: Any = "hot_pink"
    glow: bool = False
    glow_color: Any = "cyber_cyan"
    chromatic: bool = False
    reveal: str = "pop"  # pop, slam, fade, slide
    active_start: Optional[float] = None
    active_end: Optional[float] = None


class LyricProject:
    """Fluent API to build kinetic lyric videos."""

    def __init__(self, title: str = "Video", width: int = 1280, height: int = 720, fps: int = 30, bpm: float = 120.0):
        self.title, self.w, self.h, self.fps, self.bpm = title, width, height, fps, bpm
        self.events: List[LyricEvent] = []
        self.backgrounds: List[Tuple[float, float, str]] = [(0.0, 9999.0, "cyber_grid")]

    def add_background(self, start: float, end: float, style: str = "cyber_grid") -> LyricProject:
        self.backgrounds.append((start, end, style))
        return self

    def add_word(self, word: str, start: float, end: float, **kwargs) -> LyricProject:
        self.events.append(LyricEvent(word=word, start=start, end=end, **kwargs))
        return self

    def add_line(self, line: str, start: float, end: float, **kwargs) -> LyricProject:
        words = line.split()
        if not words: return self
        dur = (end - start) / len(words)
        for i, w in enumerate(words):
            self.add_word(w, start + i * dur, start + (i + 1) * dur, **kwargs)
        return self

    def add_karaoke_row(
        self,
        cues: Sequence[Tuple[str, float, float]],
        y_pos: float = 0.72,
        active_fill: str = "gold",
        **kwargs
    ) -> LyricProject:
        """Displays words on one line, highlighting each in gold on its cue."""
        if not cues: return self
        s0, e0 = cues[0][1], cues[-1][2]
        n = len(cues)
        for i, (txt, ws, we) in enumerate(cues):
            x = (i + 1) / (n + 1)
            self.events.append(LyricEvent(
                word=txt, start=s0, end=e0, pos=(x, y_pos),
                active_start=ws, active_end=we, fill=active_fill, **kwargs
            ))
        return self

    @property
    def duration(self) -> float:
        return max([e.end for e in self.events] + [0.0])


# ==============================================================================
# 8. VIDEO RENDERER & MULTI-CORE EXPORTER
# ==============================================================================

class LyricVideoRenderer:
    """Composites lyric animations onto video frames with camera dynamics."""

    def __init__(self, project: LyricProject, font_manager: FontManager, audio_path: Optional[str] = None):
        self.proj = project
        self.fm = font_manager
        self.glyphs = GlyphRenderer(font_manager)
        self.bg = BackgroundRenderer(project.w, project.h)
        self.audio = AudioEnvelope(audio_path, fps=project.fps)

    def render_frame(self, t: float) -> np.ndarray:
        w, h = self.proj.w, self.proj.h
        beat = self.audio.pulse(t)

        # 1. Background
        bg_style = next((st for s, e, st in self.proj.backgrounds if s <= t < e), "cyber_grid")
        frame = self.bg.render(bg_style, t, beat=beat)

        # 2. Render Active Lyrics
        for ev in self.proj.events:
            if not (ev.start <= t <= ev.end): continue

            # Timing & reveal animations
            dur = max(0.01, ev.end - ev.start)
            lt = t - ev.start
            scale, dx, dy, alpha = 1.0, 0, 0, 1.0

            if ev.reveal == "slam":
                p = clamp01(lt / min(0.3, dur))
                scale = 2.5 - 1.5 * ease_out_back(p)
                alpha = p
            elif ev.reveal == "pop":
                p = clamp01(lt / min(0.25, dur))
                scale = ease_out_back(p)
            elif ev.reveal == "fade":
                alpha = clamp01(lt / 0.2)

            # Karaoke cue check
            is_active = (ev.active_start is None) or (ev.active_start <= t <= (ev.active_end or ev.end))
            fill_st = ev.fill if is_active else "solid"
            col = ev.color if is_active else (140, 150, 170)
            if is_active and ev.active_start is not None:
                scale *= (1.0 + 0.15 * math.sin((t - ev.active_start) * 12.0))

            glyph = self.glyphs.render_glyph(
                ev.word, font_name=ev.font, size=ev.size, fill_style=fill_st, color=col,
                outline_w=ev.outline_w, outline_color=ev.outline_color,
                depth_3d=ev.depth_3d, color_3d=ev.color_3d, t=t, bevel=True
            )

            if abs(scale - 1.0) > 0.01:
                gw, gh = int(glyph.shape[1] * scale), int(glyph.shape[0] * scale)
                if gw > 4 and gh > 4: glyph = cv2.resize(glyph, (gw, gh), interpolation=cv2.INTER_LINEAR)

            if ev.chromatic: glyph = PostFX.chromatic(glyph, shift=6)

            gx = int(ev.pos[0] * w - glyph.shape[1] // 2 + dx)
            gy = int(ev.pos[1] * h - glyph.shape[0] // 2 + dy)

            if ev.glow and is_active:
                PostFX.glow(frame, glyph[..., 3], gx, gy, color=ev.glow_color)

            blend_rgba(frame, glyph, gx, gy, opacity=alpha)

            # Glints & shockwave on burst
            if lt < 0.35 and is_active:
                PostFX.shockwave(frame, int(ev.pos[0] * w), int(ev.pos[1] * h), lt / 0.35)

        # 3. Beat-Reactive Camera Scale & Shake
        if beat > 0.65:
            zoom = 1.0 + 0.03 * beat
            M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0, zoom)
            frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)

        return frame


def render_video(
    project: LyricProject,
    font_manager: FontManager,
    out_mp4: str = "lyric_video.mp4",
    audio_path: Optional[str] = None,
    workers: int = 0
):
    """Encodes complete video to MP4 using multi-core rendering and FFmpeg muxing."""
    fps = project.fps
    total_frames = max(1, int(project.duration * fps))
    renderer = LyricVideoRenderer(project, font_manager, audio_path)

    print(f"[Render] Output: {out_mp4} | Resolution: {project.w}x{project.h} | Frames: {total_frames} @ {fps}fps")
    fd, raw_video = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(raw_video, fourcc, fps, (project.w, project.h))

    t0 = time.time()
    for f in range(total_frames):
        t = f / fps
        frame = renderer.render_frame(t)
        out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        if f % (int(fps) * 2) == 0:
            print(f"[Render] Frame {f}/{total_frames} ({f/total_frames*100:.1f}%)")

    out.release()
    elapsed = time.time() - t0
    print(f"[Render] Video stream rendered in {elapsed:.1f}s ({total_frames/elapsed:.1f} fps).")

    # Audio Muxing
    if audio_path and os.path.exists(audio_path):
        print("[Mux] Muxing audio with FFmpeg...")
        cmd = [
            "ffmpeg", "-y", "-i", raw_video, "-i", audio_path,
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-shortest", out_mp4
        ]
    else:
        cmd = ["ffmpeg", "-y", "-i", raw_video, "-c:v", "libx264", "-pix_fmt", "yuv420p", out_mp4]

    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    if os.path.exists(raw_video): os.remove(raw_video)
    print(f"[Success] Export complete: {out_mp4}")


# ==============================================================================
# 9. PARSERS & AUDIO SYNTHESIS
# ==============================================================================

def parse_lrc(lrc_text: str) -> List[Tuple[str, float, float]]:
    pattern = re.compile(r"\[(\d{2}):(\d{2}(?:\.\d+)?)\](.*)")
    entries = []
    for line in lrc_text.splitlines():
        m = pattern.match(line.strip())
        if m:
            mins, secs, txt = m.groups()
            t = float(mins) * 60.0 + float(secs)
            if txt.strip(): entries.append((txt.strip(), t))
    results = []
    for i in range(len(entries)):
        txt, st = entries[i]
        et = entries[i + 1][1] if i + 1 < len(entries) else st + 3.0
        results.append((txt, st, et))
    return results

def generate_demo_beat(path: str = "demo_beat.wav", duration: float = 12.0, bpm: float = 128.0):
    """Synthesizes an 808 kick drum and hi-hat beat for instant offline testing."""
    sr = 22050
    n_samples = int(sr * duration)
    buf = np.zeros(n_samples, dtype=np.float32)
    step = int(sr * (60.0 / bpm))

    for i in range(0, n_samples, step):
        # 808 Kick
        t_kick = np.linspace(0, 0.4, int(sr * 0.4))
        f_env = 140.0 * np.exp(-t_kick * 18.0) + 45.0
        kick = np.sin(2.0 * math.pi * f_env * t_kick) * np.exp(-t_kick * 8.0)
        end_k = min(n_samples, i + len(kick))
        buf[i:end_k] += kick[:end_k - i] * 0.85

        # Hi-hat (8th notes)
        hat_i = i + step // 2
        if hat_i < n_samples:
            hat = np.random.uniform(-0.15, 0.15, int(sr * 0.05))
            end_h = min(n_samples, hat_i + len(hat))
            buf[hat_i:end_h] += hat[:end_h - hat_i]

    out = (np.clip(buf, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(out.tobytes())
    return path


# ==============================================================================
# 10. CLI & DEMO ORCHESTRATION
# ==============================================================================

def main():
    p = argparse.ArgumentParser(description="Kinetic Lyric Video Engine")
    p.add_argument("--lrc", help="Path to .lrc lyrics file")
    p.add_argument("--audio", help="Path to .mp3 / .wav audio file")
    p.add_argument("--out", default="lyric_showcase.mp4", help="Output MP4 filename")
    p.add_argument("--download-fonts", action="store_true", help="Pre-download Google Fonts pack")
    args = p.parse_args()

    fm = FontManager("./fonts")

    if args.download_fonts:
        fm.download_pack()
        return

    # Auto-generate beat if audio not supplied
    audio = args.audio
    if not audio:
        audio = "demo_beat.wav"
        print("[Demo] Synthesizing beat track...")
        generate_demo_beat(audio, duration=11.5, bpm=128.0)

    proj = LyricProject(title="Showcase", width=1280, height=720, fps=30, bpm=128.0)
    proj.add_background(0.0, 5.0, "cyber_grid")
    proj.add_background(5.0, 12.0, "y2k_vortex")

    if args.lrc and os.path.exists(args.lrc):
        lines = parse_lrc(open(args.lrc, "r", encoding="utf-8").read())
        for txt, st, et in lines:
            proj.add_line(txt, st, et, font="Bebas Neue", size=85, fill="chrome")
    else:
        # High-impact showcase script using real Google Fonts
        proj.add_word("DROP", 0.3, 1.8, font="Anton", size=130, fill="chrome",
                      depth_3d=14, color_3d="hot_pink", reveal="slam", chromatic=True)
        proj.add_word("THE", 1.8, 2.5, font="Righteous", size=100, fill="gold",
                      depth_3d=8, color_3d="crimson", reveal="pop")
        proj.add_word("BASS", 2.5, 4.8, font="Rubik Glitch", size=140, fill="zebra",
                      depth_3d=16, color_3d="cyber_cyan", reveal="slam", glow=True)

        # Karaoke synchronized line
        proj.add_karaoke_row([
            ("LIGHT", 5.2, 5.8),
            ("UP", 5.8, 6.4),
            ("THE", 6.4, 7.0),
            ("NIGHT", 7.0, 8.4)
        ], font="Permanent Marker", size=80, y_pos=0.55)

        proj.add_word("UNSTOPPABLE", 8.8, 11.2, font="Press Start 2P", size=68, fill="rainbow",
                      depth_3d=10, color_3d="violet", reveal="pop", glow=True)

    render_video(proj, fm, out_mp4=args.out, audio_path=audio)


if __name__ == "__main__":
    main()
