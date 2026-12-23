
#!/usr/bin/env python3
"""
StoryForge Book Engine — Single-File Pro YouTube OpenCV Audiobook & Illustrated Book Video Generator.

Features:
  - Parses Markdown (.md) stories with frontmatter, chapters, quotes, **bold**, *italic*, `mono`, & ```svg``` art
  - Auto-downloads & caches Google Fonts (Cinzel, EB Garamond, Cormorant Garamond, Orbitron, Lora, etc.)
  - Procedural physical book textures: walnut/obsidian desk, beveled leather cover with brass corner mounts,
    3D page-stack edges, curved center spine shadows, silk ribbon bookmark, fibrous parchment/astral sheets
  - Built-in zero-dependency 2x supersampled SVG rasterizer (plus optional resvg_py/cairosvg) & auto SVG artist
  - Edge-TTS narration with WordBoundary alignment, soft paper-turn foley, & procedural ambient soundbed
  - Real-time two-layer glowing spoken word + Drop Cap illumination + inline rune pills + smooth scroll +
    cylindrical 3D curved page turns
  - Supports both 16:9 YouTube Landscape Open Book Spreads & 9:16 Vertical Shorts

Dependencies:
  pip install opencv-python numpy pillow edge-tts
  (plus ffmpeg binary on PATH)
"""
from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import difflib
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import textwrap
from urllib.parse import quote_plus
from urllib.request import Request, urlopen
import wave
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


DEFAULT_SAMPLE_STORY_MD = r"""---
title: The Clockwork Astronomer
author: Aria Vance
theme: fantasy_parchment
voice: en-US-AndrewNeural
rate: -4%
font_heading: Cinzel
font_body: EB Garamond
font_dropcap: Cinzel Decorative
font_mono: JetBrains Mono
---

# Chapter I — The Brass Observatory

<!-- caption: Astrolabe of the Seven Rings -->
```svg
<svg viewBox="0 0 240 240" xmlns="http://www.w3.org/2000/svg">
  <circle cx="120" cy="120" r="90" fill="none" stroke="#2B2016" stroke-width="2.4"/>
  <circle cx="120" cy="120" r="76" fill="none" stroke="#B47228" stroke-width="1.2" opacity="0.75"/>
  <circle cx="120" cy="120" r="62" fill="none" stroke="#2B2016" stroke-width="1.8"/>
  <ellipse cx="120" cy="120" rx="90" ry="26" transform="rotate(-26 120 120)" fill="none" stroke="#2B2016" stroke-width="1.8"/>
  <ellipse cx="120" cy="120" rx="90" ry="26" transform="rotate(26 120 120)" fill="none" stroke="#B47228" stroke-width="1.7"/>
  <path d="M 120 22 L 126 114 L 218 120 L 126 126 L 120 218 L 114 126 L 22 120 L 114 114 Z" fill="#2B2016" opacity="0.88"/>
  <circle cx="120" cy="120" r="12" fill="#B47228" stroke="#2B2016" stroke-width="2"/>
</svg>
```

High above the clouds of **Aurelia**, where frost clung to copper domes, old Julian tuned his `chronometric astrolabe`. Below him lay a kingdom that had forgotten the names of its constellations—yet Julian still wound the sky every dusk.

> Stars do not vanish when forgotten; they merely wait for someone patient enough to measure their silence.

Each brass gear carried an engraved longitude, humming softly whenever a distant nebula drifted across the meridian glass.

---

# Chapter II — The Silver Anomaly

<!-- caption: Crescent Moon Over Mount Glass -->
```svg
<svg viewBox="0 0 240 240" xmlns="http://www.w3.org/2000/svg">
  <circle cx="120" cy="120" r="92" fill="none" stroke="#2B2016" stroke-width="2"/>
  <circle cx="158" cy="74" r="23" fill="#B47228" opacity="0.28" stroke="#B47228" stroke-width="2"/>
  <path d="M 36 176 L 84 104 L 114 146 L 148 86 L 204 176 Z" fill="none" stroke="#2B2016" stroke-width="2.6"/>
  <line x1="26" y1="176" x2="214" y2="176" stroke="#2B2016" stroke-width="2"/>
  <path d="M 76 64 L 79 73 L 88 76 L 79 79 L 76 88 L 73 79 L 64 76 L 73 73 Z" fill="#B47228"/>
  <circle cx="54" cy="108" r="2.5" fill="#2B2016"/>
  <circle cx="186" cy="116" r="2.5" fill="#2B2016"/>
</svg>
```

At the third stroke of midnight, the pendulum froze mid-arc. Through the frosted eyepiece, a *thirteenth moon* drifted between the twin ridges of Mount Glass—trailing ribbons of liquid sapphire light across the valley.

Julian adjusted the silver vernier scale. The moon was no rock at all, but an ancient **arc-ship** returning home after three thousand silent orbits, answering a beacon no mortal remembered lighting.

---

# Chapter III — The Harmonic Key

<!-- caption: Threshold of the Sky Vault -->
```svg
<svg viewBox="0 0 240 240" xmlns="http://www.w3.org/2000/svg">
  <path d="M 62 204 L 62 114 Q 62 44 120 44 Q 178 44 178 114 L 178 204" fill="none" stroke="#2B2016" stroke-width="2.8"/>
  <path d="M 82 204 L 82 118 Q 82 68 120 68 Q 158 68 158 118 L 158 204" fill="none" stroke="#B47228" stroke-width="1.8"/>
  <polygon points="120,84 140,118 120,152 100,118" fill="#B47228" opacity="0.28" stroke="#2B2016" stroke-width="2"/>
  <circle cx="120" cy="118" r="8" fill="#2B2016"/>
  <line x1="40" y1="204" x2="200" y2="204" stroke="#2B2016" stroke-width="2.4"/>
</svg>
```

Beneath the observatory floorboards, a stone arch began to glow with `resonant glyphs`. Julian knelt, lifted the crystal counterweight from his desk, and pressed it into the diamond socket.

The dome parted toward the frost-bright heavens. As the sky-ship descended like a lantern upon calm water, the gears of the world turned once more—and Aurelia remembered how to dream.
"""


@dataclass
class ThemePalette:
    name: str
    desk_dark_bgr: tuple[int, int, int]
    desk_light_bgr: tuple[int, int, int]
    lamp_tint_bgr: tuple[float, float, float]
    cover_bgr: tuple[int, int, int]
    cover_trim_bgr: tuple[int, int, int]
    corner_metal_bgr: tuple[int, int, int]
    ribbon_bgr: tuple[int, int, int]
    paper_base_rgb: tuple[int, int, int]
    paper_tint_rgb: tuple[int, int, int]
    paper_is_dark: bool
    ink_rgb: tuple[int, int, int]
    ink_unread_alpha: float
    ink_quote_rgb: tuple[int, int, int]
    ink_accent_rgb: tuple[int, int, int]
    glow_bgr: tuple[int, int, int]
    glow_text_rgb: tuple[int, int, int]
    underline_bgr: tuple[int, int, int]
    svg_ink_hex: str
    svg_accent_hex: str
    ambient_mode: str
    default_fonts: dict[str, str] = field(default_factory=dict)


THEMES: dict[str, ThemePalette] = {
    "fantasy_parchment": ThemePalette(
        name="fantasy_parchment",
        desk_dark_bgr=(14, 19, 29),
        desk_light_bgr=(30, 42, 66),
        lamp_tint_bgr=(0.94, 1.00, 1.08),
        cover_bgr=(26, 30, 58),
        cover_trim_bgr=(76, 168, 212),
        corner_metal_bgr=(74, 164, 214),
        ribbon_bgr=(36, 32, 152),
        paper_base_rgb=(242, 232, 209),
        paper_tint_rgb=(220, 203, 170),
        paper_is_dark=False,
        ink_rgb=(36, 26, 19),
        ink_unread_alpha=0.55,
        ink_quote_rgb=(96, 62, 36),
        ink_accent_rgb=(158, 82, 26),
        glow_bgr=(78, 202, 255),
        glow_text_rgb=(124, 38, 6),
        underline_bgr=(46, 162, 236),
        svg_ink_hex="#2B2016",
        svg_accent_hex="#B47228",
        ambient_mode="hearth_warmth",
        default_fonts={
            "heading": "Cinzel",
            "body": "EB Garamond",
            "dropcap": "Cinzel Decorative",
            "mono": "JetBrains Mono",
        },
    ),
    "scifi_obsidian": ThemePalette(
        name="scifi_obsidian",
        desk_dark_bgr=(17, 15, 13),
        desk_light_bgr=(38, 33, 28),
        lamp_tint_bgr=(1.06, 1.01, 0.94),
        cover_bgr=(32, 28, 24),
        cover_trim_bgr=(196, 170, 88),
        corner_metal_bgr=(190, 178, 156),
        ribbon_bgr=(162, 94, 26),
        paper_base_rgb=(235, 238, 244),
        paper_tint_rgb=(210, 217, 228),
        paper_is_dark=False,
        ink_rgb=(22, 29, 42),
        ink_unread_alpha=0.54,
        ink_quote_rgb=(42, 84, 128),
        ink_accent_rgb=(14, 114, 172),
        glow_bgr=(255, 214, 86),
        glow_text_rgb=(8, 78, 138),
        underline_bgr=(238, 184, 48),
        svg_ink_hex="#182030",
        svg_accent_hex="#1878B0",
        ambient_mode="cosmic_drone",
        default_fonts={
            "heading": "Orbitron",
            "body": "Lora",
            "dropcap": "Cinzel",
            "mono": "JetBrains Mono",
        },
    ),
    "astral_grimoire": ThemePalette(
        name="astral_grimoire",
        desk_dark_bgr=(13, 10, 9),
        desk_light_bgr=(30, 23, 19),
        lamp_tint_bgr=(1.04, 1.00, 0.96),
        cover_bgr=(22, 17, 15),
        cover_trim_bgr=(92, 182, 216),
        corner_metal_bgr=(102, 184, 224),
        ribbon_bgr=(72, 172, 214),
        paper_base_rgb=(21, 28, 47),
        paper_tint_rgb=(14, 19, 34),
        paper_is_dark=True,
        ink_rgb=(234, 238, 248),
        ink_unread_alpha=0.52,
        ink_quote_rgb=(154, 210, 238),
        ink_accent_rgb=(242, 196, 94),
        glow_bgr=(120, 216, 255),
        glow_text_rgb=(255, 236, 168),
        underline_bgr=(96, 212, 255),
        svg_ink_hex="#DCE4F6",
        svg_accent_hex="#E8BA54",
        ambient_mode="cosmic_drone",
        default_fonts={
            "heading": "Cinzel",
            "body": "Cormorant Garamond",
            "dropcap": "Cinzel Decorative",
            "mono": "Fira Code",
        },
    ),
    "cozy_storybook": ThemePalette(
        name="cozy_storybook",
        desk_dark_bgr=(20, 26, 38),
        desk_light_bgr=(36, 48, 70),
        lamp_tint_bgr=(0.95, 1.00, 1.06),
        cover_bgr=(34, 54, 32),
        cover_trim_bgr=(96, 184, 216),
        corner_metal_bgr=(84, 170, 208),
        ribbon_bgr=(44, 132, 76),
        paper_base_rgb=(247, 240, 224),
        paper_tint_rgb=(230, 219, 196),
        paper_is_dark=False,
        ink_rgb=(42, 34, 28),
        ink_unread_alpha=0.58,
        ink_quote_rgb=(64, 102, 76),
        ink_accent_rgb=(162, 92, 42),
        glow_bgr=(92, 206, 255),
        glow_text_rgb=(134, 58, 16),
        underline_bgr=(72, 184, 236),
        svg_ink_hex="#2E251D",
        svg_accent_hex="#5A8F69",
        ambient_mode="arcane_wind",
        default_fonts={
            "heading": "Playfair Display",
            "body": "Crimson Pro",
            "dropcap": "Playfair Display",
            "mono": "Fira Code",
        },
    ),
}


def get_theme(name: str) -> ThemePalette:
    return THEMES.get((name or "fantasy_parchment").strip().lower(), THEMES["fantasy_parchment"])


@dataclass
class VideoConfig:
    width: int = 1920
    height: int = 1080
    fps: int = 30
    voice: str = "en-US-AndrewNeural"
    rate: str = "-4%"
    pitch: str = "+0Hz"
    pagination_mode: str = "spread"
    max_words_per_page: int = 155
    page_turn_duration: float = 0.65
    page_lead_in: float = 0.55
    page_tail_out: float = 0.65
    ambient_volume: float = 0.08
    bgm_path: str | None = None
    enable_particles: bool = True
    dim_unread_words: bool = True
    crf: int = 18
    preset: str = "medium"
    export_srt: bool = True
    export_chapters: bool = True
    offline_tts: bool = False
    cache_dir: str = ".storyforge_cache"

    def normalized_dimensions(self) -> tuple[int, int]:
        return self.width - (self.width % 2), self.height - (self.height % 2)


class GoogleFontManager:
    _LEGACY_UA = "Mozilla/4.0 (compatible; MSIE 8.0; Windows NT 6.1; Trident/4.0)"

    def __init__(self, cache_dir: str | Path = "assets/fonts", allow_network: bool = True) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.allow_network = allow_network
        self._font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
        self._path_cache: dict[tuple[str, int, bool], Path | None] = {}

    @staticmethod
    def _slug(family: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", family.strip().lower()).strip("_")

    def ensure_ttf(self, family: str, weight: int = 400, italic: bool = False) -> Path | None:
        key = (family.strip().lower(), weight, italic)
        if key in self._path_cache:
            return self._path_cache[key]

        slug = self._slug(family)
        suffix = f"_{weight}{'_italic' if italic else ''}.ttf"
        local_path = self.cache_dir / f"{slug}{suffix}"
        if local_path.exists() and local_path.stat().st_size > 4096:
            self._path_cache[key] = local_path
            return local_path

        if not self.allow_network:
            self._path_cache[key] = None
            return None

        variant = f"{weight}{'i' if italic else ''}"
        css_urls = [
            f"https://fonts.googleapis.com/css?family={quote_plus(family)}:{variant}",
            f"https://fonts.googleapis.com/css?family={quote_plus(family)}:400",
        ]
        for css_url in css_urls:
            try:
                req = Request(css_url, headers={"User-Agent": self._LEGACY_UA})
                with urlopen(req, timeout=4) as resp:
                    css_text = resp.read().decode("utf-8", errors="ignore")
                ttf_matches = re.findall(r"url\((https://fonts\.gstatic\.com/[^)]+\.ttf)\)", css_text)
                if not ttf_matches:
                    continue
                with urlopen(Request(ttf_matches[-1], headers={"User-Agent": self._LEGACY_UA}), timeout=8) as fresp:
                    content = fresp.read()
                if len(content) > 4096:
                    local_path.write_bytes(content)
                    self._path_cache[key] = local_path
                    return local_path
            except Exception:
                continue

        if (weight != 400 or italic) and family.strip():
            reg = self.ensure_ttf(family, weight=400, italic=False)
            self._path_cache[key] = reg
            return reg

        self._path_cache[key] = None
        return None

    @staticmethod
    def _find_system_font(kind: str = "serif", bold: bool = False, italic: bool = False) -> str | None:
        search_roots = [
            "/usr/share/fonts", "/usr/local/share/fonts", os.path.expanduser("~/.fonts"),
            "/Library/Fonts", "/System/Library/Fonts", os.path.expanduser("~/Library/Fonts"), "C:\\Windows\\Fonts",
        ]
        candidates = (
            ["JetBrainsMono", "FiraCode", "LiberationMono", "DejaVuSansMono", "FreeMono", "Consolas", "Courier"]
            if kind == "mono"
            else ["Georgia", "EBGaramond", "LiberationSerif", "FreeSerif", "DejaVuSerif", "Times", "FreeSans", "Arial"]
        )
        found: list[str] = []
        for root in search_roots:
            if not os.path.isdir(root):
                continue
            for dirpath, _, filenames in os.walk(root):
                for fn in filenames:
                    if fn.lower().endswith((".ttf", ".otf")):
                        found.append(os.path.join(dirpath, fn))

        def score(p: str) -> int:
            name = os.path.basename(p).lower()
            s = 0
            for idx, c in enumerate(candidates):
                if c.lower() in name:
                    s += 120 - idx * 8
                    break
            if bool(re.search(r"(bold|[-_]bd)", name)) == bold:
                s += 30
            if bool(re.search(r"(italic|oblique|[-_]it\.)", name)) == italic:
                s += 30
            return s

        return max(found, key=score) if found else None

    def get_font(self, family: str, size: int, weight: int = 400, italic: bool = False, fallback_kind: str = "serif") -> ImageFont.FreeTypeFont:
        ttf_path = self.ensure_ttf(family, weight=weight, italic=italic)
        path_str = str(ttf_path) if ttf_path is not None else (self._find_system_font(kind=fallback_kind, bold=weight >= 600, italic=italic) or "")
        cache_key = (path_str, size)
        if cache_key in self._font_cache:
            return self._font_cache[cache_key]
        try:
            if path_str:
                font = ImageFont.truetype(path_str, size=size)
                self._font_cache[cache_key] = font
                return font
        except Exception:
            pass
        try:
            font = ImageFont.load_default(size=size)
        except TypeError:
            font = ImageFont.load_default()
        self._font_cache[cache_key] = font
        return font

    def load_theme_fonts(self, font_names: dict[str, str], sizes: dict[str, int] | None = None) -> dict[str, ImageFont.FreeTypeFont]:
        sz = {"heading": 22, "chapter": 30, "body": 32, "quote": 30, "dropcap": 88, "mono": 26, "caption": 22, "folio": 18}
        if sizes:
            sz.update(sizes)
        h_fam = font_names.get("heading", "Cinzel")
        b_fam = font_names.get("body", "EB Garamond")
        d_fam = font_names.get("dropcap", h_fam)
        m_fam = font_names.get("mono", "JetBrains Mono")
        return {
            "heading": self.get_font(h_fam, sz["heading"], weight=700, fallback_kind="serif"),
            "chapter": self.get_font(h_fam, sz["chapter"], weight=700, fallback_kind="serif"),
            "body": self.get_font(b_fam, sz["body"], weight=400, fallback_kind="serif"),
            "bold": self.get_font(b_fam, sz["body"], weight=700, fallback_kind="serif"),
            "italic": self.get_font(b_fam, sz["body"], weight=400, italic=True, fallback_kind="serif"),
            "quote": self.get_font(b_fam, sz["quote"], weight=400, italic=True, fallback_kind="serif"),
            "dropcap": self.get_font(d_fam, sz["dropcap"], weight=700, fallback_kind="serif"),
            "mono": self.get_font(m_fam, sz["mono"], weight=400, fallback_kind="mono"),
            "caption": self.get_font(b_fam, sz["caption"], weight=400, italic=True, fallback_kind="serif"),
            "folio": self.get_font(h_fam, sz["folio"], weight=400, fallback_kind="serif"),
        }


@dataclass
class BookGeometry:
    width: int
    height: int
    is_portrait: bool
    spine_x: int
    cover_x0: int
    cover_y0: int
    cover_x1: int
    cover_y1: int
    left_x: int
    right_x: int
    top_y: int
    bot_y: int
    left_box: tuple[int, int, int, int]
    right_box: tuple[int, int, int, int]


class TextureEngine:
    @staticmethod
    def fbm_noise(h: int, w: int, octaves: int = 4, seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        acc = np.zeros((h, w), dtype=np.float32)
        amp, total_amp = 1.0, 0.0
        for i in range(octaves):
            scale = 2 ** (i + 2)
            gh, gw = max(2, h // scale), max(2, w // scale)
            up = cv2.resize(rng.random((gh, gw), dtype=np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
            acc += up * amp
            total_amp += amp
            amp *= 0.5
        return np.clip(acc / max(total_amp, 1e-6), 0.0, 1.0)

    @classmethod
    def compute_geometry(cls, width: int = 1920, height: int = 1080) -> BookGeometry:
        is_portrait = height > width
        if not is_portrait:
            sx, sy = width / 1920.0, height / 1080.0
            spine_x = width // 2
            cover_x0, cover_y0 = int(round(120 * sx)), int(round(58 * sy))
            cover_x1, cover_y1 = width - cover_x0, height - cover_y0
            left_x, right_x = int(round(170 * sx)), width - int(round(170 * sx))
            top_y, bot_y = int(round(86 * sy)), height - int(round(86 * sy))
            pad_outer, pad_spine, pad_v = int(round(56 * sx)), int(round(58 * sx)), int(round(46 * sy))
            left_box = (left_x + pad_outer, top_y + pad_v, spine_x - pad_spine, bot_y - pad_v)
            right_box = (spine_x + pad_spine, top_y + pad_v, right_x - pad_outer, bot_y - pad_v)
        else:
            sx, sy = width / 1080.0, height / 1920.0
            spine_x = int(round(88 * sx))
            cover_x0, cover_y0 = int(round(46 * sx)), int(round(78 * sy))
            cover_x1, cover_y1 = width - cover_x0, height - cover_y0
            left_x, right_x = int(round(88 * sx)), width - int(round(78 * sx))
            top_y, bot_y = int(round(112 * sy)), height - int(round(112 * sy))
            pad_x, pad_y = int(round(46 * sx)), int(round(48 * sy))
            mid_y = top_y + int(round((bot_y - top_y) * 0.40))
            left_box = (left_x + pad_x, top_y + pad_y, right_x - pad_x, mid_y)
            right_box = (left_x + pad_x, mid_y + int(round(20 * sy)), right_x - pad_x, bot_y - pad_y)
        return BookGeometry(width, height, is_portrait, spine_x, cover_x0, cover_y0, cover_x1, cover_y1, left_x, right_x, top_y, bot_y, left_box, right_box)

    @classmethod
    def generate_desk_background(cls, width: int, height: int, theme: ThemePalette, seed: int = 7) -> np.ndarray:
        n1 = cls.fbm_noise(height, width, octaves=4, seed=seed)
        n2_full = cv2.resize(cls.fbm_noise(max(16, height // 4), width, octaves=3, seed=seed + 13), (width, height), interpolation=cv2.INTER_LINEAR)
        y_coords = np.linspace(0, 18.0 * np.pi, height, dtype=np.float32)[:, None]
        grain = 0.5 + 0.5 * np.sin(y_coords + n1 * 7.5 + n2_full * 2.5)
        fine_full = cv2.resize(cls.fbm_noise(max(16, height // 2), width, octaves=2, seed=seed + 29), (width, height), interpolation=cv2.INTER_LINEAR)
        pattern = 0.52 * grain + 0.32 * n1 + 0.16 * fine_full
        d_dark, d_light = np.array(theme.desk_dark_bgr, dtype=np.float32), np.array(theme.desk_light_bgr, dtype=np.float32)
        desk = d_dark[None, None, :] + pattern[:, :, None] * (d_light - d_dark)[None, None, :]
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        lamp = np.exp(-(((xx - width * 0.5) / (width * 0.54)) ** 2 + ((yy - height * 0.45) / (height * 0.58)) ** 2) * 0.92)
        desk *= (0.34 + 0.75 * lamp[:, :, None]) * np.array(theme.lamp_tint_bgr, dtype=np.float32)[None, None, :]
        return np.clip(desk, 0, 255).astype(np.uint8)

    @classmethod
    def generate_paper_sheet(cls, h: int, w: int, theme: ThemePalette, seed: int = 101) -> np.ndarray:
        n_low = cls.fbm_noise(h, w, octaves=4, seed=seed)
        n_fine = cls.fbm_noise(h, w, octaves=2, seed=seed + 37)
        rng = np.random.default_rng(seed + 71)
        blend = np.clip(0.65 * n_low + 0.35 * n_fine + rng.normal(0.0, 0.015, (h, w)).astype(np.float32), 0.0, 1.0)
        base_bgr, tint_bgr = np.array(theme.paper_base_rgb[::-1], dtype=np.float32), np.array(theme.paper_tint_rgb[::-1], dtype=np.float32)
        paper = base_bgr[None, None, :] * (1.0 - 0.55 * blend[:, :, None]) + tint_bgr[None, None, :] * (0.55 * blend[:, :, None])
        fiber_layer = np.zeros((h, w), dtype=np.float32)
        for _ in range(160):
            x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
            ang, length = float(rng.uniform(0, np.pi * 2)), float(rng.uniform(8, 28))
            cv2.line(fiber_layer, (x0, y0), (int(x0 + np.cos(ang) * length), int(y0 + np.sin(ang) * length)), float(rng.uniform(-0.04, 0.03)), 1, lineType=cv2.LINE_AA)
        paper += fiber_layer[:, :, None] * 255.0
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        edge = np.clip(np.maximum((np.abs(xx / max(w - 1, 1) - 0.5) * 2.0) ** 4, (np.abs(yy / max(h - 1, 1) - 0.5) * 2.0) ** 4), 0.0, 1.0)
        return np.clip(paper * (1.0 - 0.14 * edge[:, :, None]), 0, 255).astype(np.uint8)

    @staticmethod
    def _draw_brass_corners(canvas: np.ndarray, geom: BookGeometry, theme: ThemePalette) -> None:
        m_col = np.array(theme.corner_metal_bgr, dtype=np.float32)
        hi_col, lo_col, base_col = tuple(int(min(255, c * 1.32)) for c in m_col), tuple(int(max(0, c * 0.52)) for c in m_col), tuple(int(c) for c in m_col)
        arm = max(24, int(round(46 * (min(geom.width, geom.height) / 1080.0))))
        th = max(8, int(round(12 * (min(geom.width, geom.height) / 1080.0))))
        x0, y0, x1, y1 = geom.cover_x0, geom.cover_y0, geom.cover_x1, geom.cover_y1
        corners = [
            ((x0, y0), (x0 + arm, y0), (x0 + arm, y0 + th), (x0 + th, y0 + th), (x0 + th, y0 + arm), (x0, y0 + arm), (x0 + th // 2 + 2, y0 + th // 2 + 2)),
            ((x1, y0), (x1 - arm, y0), (x1 - arm, y0 + th), (x1 - th, y0 + th), (x1 - th, y0 + arm), (x1, y0 + arm), (x1 - th // 2 - 2, y0 + th // 2 + 2)),
            ((x0, y1), (x0 + arm, y1), (x0 + arm, y1 - th), (x0 + th, y1 - th), (x0 + th, y1 - arm), (x0, y1 - arm), (x0 + th // 2 + 2, y1 - th // 2 - 2)),
            ((x1, y1), (x1 - arm, y1), (x1 - arm, y1 - th), (x1 - th, y1 - th), (x1 - th, y1 - arm), (x1, y1 - arm), (x1 - th // 2 - 2, y1 - th // 2 - 2)),
        ]
        for *poly_pts, rivet_pt in corners:
            pts = np.array(poly_pts, dtype=np.int32)
            cv2.fillPoly(canvas, [pts], base_col, lineType=cv2.LINE_AA)
            cv2.polylines(canvas, [pts], True, hi_col, 1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, rivet_pt, max(2, th // 5), lo_col, -1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, (rivet_pt[0] - 1, rivet_pt[1] - 1), max(1, th // 8), hi_col, -1, lineType=cv2.LINE_AA)

    @classmethod
    def build_open_book_shell(cls, geom: BookGeometry, theme: ThemePalette, seed: int = 202) -> np.ndarray:
        canvas = cls.generate_desk_background(geom.width, geom.height, theme, seed=seed)
        shadow = np.zeros((geom.height, geom.width), dtype=np.float32)
        cv2.rectangle(shadow, (geom.cover_x0 + 10, geom.cover_y0 + 18), (geom.cover_x1 + 22, geom.cover_y1 + 28), 1.0, -1)
        shadow = cv2.GaussianBlur(shadow, (0, 0), sigmaX=30, sigmaY=30)
        canvas = np.clip(canvas.astype(np.float32) * (1.0 - 0.72 * shadow[:, :, None]), 0, 255).astype(np.uint8)

        leather_n = cls.fbm_noise(geom.cover_y1 - geom.cover_y0, geom.cover_x1 - geom.cover_x0, octaves=3, seed=seed + 5)
        leather = np.clip(np.array(theme.cover_bgr, dtype=np.float32)[None, None, :] * (0.80 + 0.40 * leather_n[:, :, None]), 0, 255).astype(np.uint8)
        canvas[geom.cover_y0:geom.cover_y1, geom.cover_x0:geom.cover_x1] = leather

        hi_rim = tuple(min(255, int(c * 1.45 + 14)) for c in theme.cover_bgr)
        lo_rim = tuple(max(0, int(c * 0.45)) for c in theme.cover_bgr)
        cv2.line(canvas, (geom.cover_x0, geom.cover_y0), (geom.cover_x1, geom.cover_y0), hi_rim, 2)
        cv2.line(canvas, (geom.cover_x0, geom.cover_y0), (geom.cover_x0, geom.cover_y1), hi_rim, 2)
        cv2.line(canvas, (geom.cover_x0, geom.cover_y1), (geom.cover_x1, geom.cover_y1), lo_rim, 3)
        cv2.line(canvas, (geom.cover_x1, geom.cover_y0), (geom.cover_x1, geom.cover_y1), lo_rim, 3)
        cv2.rectangle(canvas, (geom.cover_x0 + 12, geom.cover_y0 + 12), (geom.cover_x1 - 12, geom.cover_y1 - 12), theme.cover_trim_bgr, 1, lineType=cv2.LINE_AA)
        cv2.rectangle(canvas, (geom.cover_x0 + 17, geom.cover_y0 + 17), (geom.cover_x1 - 17, geom.cover_y1 - 17), lo_rim, 1, lineType=cv2.LINE_AA)
        cls._draw_brass_corners(canvas, geom, theme)

        page_edge_col = np.array(theme.paper_tint_rgb[::-1], dtype=np.float32) * 0.86
        if not geom.is_portrait:
            stack_w = max(14, geom.left_x - geom.cover_x0 - 20)
            for side in ("left", "right"):
                for i in range(7):
                    offset = int(round((i + 1) * (stack_w / 8.0)))
                    col = tuple(int(c) for c in np.clip(page_edge_col * (0.70 + 0.04 * i), 0, 255))
                    x = (geom.left_x - offset) if side == "left" else (geom.right_x + offset)
                    cv2.line(canvas, (x, geom.top_y + 4 + i), (x, geom.bot_y - 4 - i), col, 2)

            hb_w = max(16, int(round(24 * (geom.width / 1920.0))))
            cv2.rectangle(canvas, (geom.spine_x - hb_w // 2, geom.top_y - 6), (geom.spine_x + hb_w // 2, geom.top_y + 3), theme.ribbon_bgr, -1)
            cv2.rectangle(canvas, (geom.spine_x - hb_w // 2, geom.bot_y - 3), (geom.spine_x + hb_w // 2, geom.bot_y + 6), theme.ribbon_bgr, -1)

            page_h = geom.bot_y - geom.top_y
            canvas[geom.top_y:geom.bot_y, geom.left_x:geom.spine_x] = cls.generate_paper_sheet(page_h, geom.spine_x - geom.left_x, theme, seed=seed + 101)
            canvas[geom.top_y:geom.bot_y, geom.spine_x:geom.right_x] = cls.generate_paper_sheet(page_h, geom.right_x - geom.spine_x, theme, seed=seed + 202)

            edge_w = max(20, int(round(34 * (geom.width / 1920.0))))
            curve_dark = (1.0 - 0.11 * (np.linspace(1.0, 0.0, edge_w, dtype=np.float32) ** 2.0))[None, :, None]
            canvas[geom.top_y:geom.bot_y, geom.left_x : geom.left_x + edge_w] = np.clip(canvas[geom.top_y:geom.bot_y, geom.left_x : geom.left_x + edge_w].astype(np.float32) * curve_dark, 0, 255).astype(np.uint8)
            canvas[geom.top_y:geom.bot_y, geom.right_x - edge_w : geom.right_x] = np.clip(canvas[geom.top_y:geom.bot_y, geom.right_x - edge_w : geom.right_x].astype(np.float32) * curve_dark[:, ::-1, :], 0, 255).astype(np.uint8)

            gutter_half = max(56, int(round(108 * (geom.width / 1920.0))))
            gx0, gx1 = max(geom.left_x, geom.spine_x - gutter_half), min(geom.right_x, geom.spine_x + gutter_half)
            dx = np.abs(np.arange(gx0, gx1, dtype=np.float32) - geom.spine_x) / float(gutter_half)
            crease = 1.0 - 0.58 * np.exp(-((dx * 3.8) ** 2)) + 0.05 * np.exp(-(((dx - 0.36) * 4.2) ** 2))
            canvas[geom.top_y:geom.bot_y, gx0:gx1] = np.clip(canvas[geom.top_y:geom.bot_y, gx0:gx1].astype(np.float32) * crease[None, :, None], 0, 255).astype(np.uint8)
            cv2.line(canvas, (geom.spine_x, geom.top_y), (geom.spine_x, geom.bot_y), tuple(int(c * 0.38) for c in theme.paper_tint_rgb[::-1]), 1)
        else:
            page_h, page_w = geom.bot_y - geom.top_y, geom.right_x - geom.left_x
            canvas[geom.top_y:geom.bot_y, geom.left_x:geom.right_x] = cls.generate_paper_sheet(page_h, page_w, theme, seed=seed + 101)
            for i in range(6):
                x = geom.right_x + 4 + i * 4
                if x < geom.cover_x1 - 12:
                    cv2.line(canvas, (x, geom.top_y + 4 + i), (x, geom.bot_y - 4 - i), tuple(int(c) for c in np.clip(page_edge_col * (0.72 + 0.04 * i), 0, 255)), 2)
            sw = max(24, int(round(44 * (geom.width / 1080.0))))
            grad = (1.0 - 0.36 * np.exp(-(np.linspace(0.0, 3.0, sw, dtype=np.float32) ** 2)))[None, :, None]
            canvas[geom.top_y:geom.bot_y, geom.left_x : geom.left_x + sw] = np.clip(canvas[geom.top_y:geom.bot_y, geom.left_x : geom.left_x + sw].astype(np.float32) * grad, 0, 255).astype(np.uint8)

        ink_frame = tuple(int(0.74 * p + 0.26 * i) for p, i in zip(theme.paper_base_rgb[::-1], theme.ink_rgb[::-1]))
        if not geom.is_portrait:
            for bx0, by0, bx1, by1 in (geom.left_box, geom.right_box):
                cv2.rectangle(canvas, (bx0 - 16, by0 - 14), (bx1 + 16, by1 + 14), ink_frame, 1, lineType=cv2.LINE_AA)
        else:
            bx0, by0, _, _ = geom.left_box
            _, _, bx1, by1 = geom.right_box
            cv2.rectangle(canvas, (bx0 - 14, by0 - 14), (bx1 + 14, by1 + 14), ink_frame, 1, lineType=cv2.LINE_AA)

        rib_x = geom.spine_x if not geom.is_portrait else (geom.left_x + geom.right_x) // 2
        rib_w = max(14, int(round(22 * (min(geom.width, geom.height) / 1080.0))))
        rib_top, rib_bot = geom.bot_y - 10, min(geom.height - 8, geom.cover_y1 + int(round(44 * (geom.height / 1080.0))))
        notch = max(12, rib_w // 2 + 4)
        pts = np.array([[rib_x - rib_w // 2, rib_top], [rib_x + rib_w // 2, rib_top], [rib_x + rib_w // 2, rib_bot], [rib_x, rib_bot - notch], [rib_x - rib_w // 2, rib_bot]], dtype=np.int32)
        cv2.fillPoly(canvas, [pts + np.array([4, 5])], (8, 8, 10), lineType=cv2.LINE_AA)
        cv2.fillPoly(canvas, [pts], theme.ribbon_bgr, lineType=cv2.LINE_AA)
        cv2.line(canvas, (rib_x - rib_w // 4, rib_top + 2), (rib_x - rib_w // 4, rib_bot - notch // 2), tuple(min(255, int(c * 1.32)) for c in theme.ribbon_bgr), 2, lineType=cv2.LINE_AA)
        return canvas


class MinimalSVGRasterizer:
    _CMD_RE = re.compile(r"([MmLlHhVvCcSsQqTtAaZz])|([-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?)")

    @staticmethod
    def _parse_color(val: str | None, default: tuple[int, int, int, int] | None = None):
        if not val or val.strip().lower() == "none":
            return None
        v = val.strip().lower()
        named = {"black": (15, 15, 15, 255), "white": (250, 250, 250, 255), "gold": (212, 175, 55, 255), "amber": (245, 158, 11, 255), "crimson": (180, 35, 45, 255), "cyan": (56, 189, 248, 255), "silver": (192, 198, 206, 255), "currentcolor": (42, 34, 28, 255)}
        if v in named:
            return named[v]
        if v.startswith("#"):
            h = v[1:]
            if len(h) == 3:
                return (int(h[0] * 2, 16), int(h[1] * 2, 16), int(h[2] * 2, 16), 255)
            if len(h) == 6:
                return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255)
            if len(h) == 8:
                return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), int(h[6:8], 16))
        m = re.match(r"rgba?\(([^)]+)\)", v)
        if m:
            parts = [float(p.strip()) for p in m.group(1).split(",")]
            if len(parts) == 3:
                return (int(parts[0]), int(parts[1]), int(parts[2]), 255)
            if len(parts) == 4:
                return (int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3] * 255) if parts[3] <= 1.0 else int(parts[3]))
        return default

    @staticmethod
    def _parse_style(el: ET.Element) -> dict[str, str]:
        attrs = dict(el.attrib)
        for item in attrs.get("style", "").split(";"):
            if ":" in item:
                k, v = item.split(":", 1)
                attrs[k.strip()] = v.strip()
        return attrs

    @staticmethod
    def _parse_transform(t_str: str | None) -> np.ndarray:
        mat = np.eye(3, dtype=np.float64)
        if not t_str:
            return mat
        for m in re.finditer(r"(\w+)\s*\(([^)]+)\)", t_str):
            fn = m.group(1).lower()
            nums = [float(x) for x in re.split(r"[\s,]+", m.group(2).strip()) if x]
            op = np.eye(3, dtype=np.float64)
            if fn == "translate" and nums:
                op[0, 2], op[1, 2] = nums[0], (nums[1] if len(nums) > 1 else 0.0)
            elif fn == "scale" and nums:
                op[0, 0], op[1, 1] = nums[0], (nums[1] if len(nums) > 1 else nums[0])
            elif fn == "rotate" and nums:
                ang = math.radians(nums[0])
                c, s = math.cos(ang), math.sin(ang)
                cx, cy = (nums[1], nums[2]) if len(nums) > 2 else (0.0, 0.0)
                op = np.array([[c, -s, cx - c * cx + s * cy], [s, c, cy - s * cx - c * cy], [0, 0, 1.0]], dtype=np.float64)
            mat = mat @ op
        return mat

    @staticmethod
    def _sample_cubic(p0, p1, p2, p3, steps: int = 18):
        return [
            (float((1 - t)**3 * p0[0] + 3 * (1 - t)**2 * t * p1[0] + 3 * (1 - t) * t**2 * p2[0] + t**3 * p3[0]),
             float((1 - t)**3 * p0[1] + 3 * (1 - t)**2 * t * p1[1] + 3 * (1 - t) * t**2 * p2[1] + t**3 * p3[1]))
            for t in np.linspace(0.0, 1.0, steps + 1)[1:]
        ]

    @staticmethod
    def _sample_quad(p0, p1, p2, steps: int = 14):
        return [
            (float((1 - t)**2 * p0[0] + 2 * (1 - t) * t * p1[0] + t**2 * p2[0]),
             float((1 - t)**2 * p0[1] + 2 * (1 - t) * t * p1[1] + t**2 * p2[1]))
            for t in np.linspace(0.0, 1.0, steps + 1)[1:]
        ]

    @classmethod
    def _parse_path_d(cls, d: str) -> list[tuple[list[tuple[float, float]], bool]]:
        tokens = [m.group(0) for m in cls._CMD_RE.finditer(d)]
        subpaths, cur_pts = [], []
        cx = cy = sx = sy = 0.0
        last_ctrl, last_cmd, i, cmd = None, "", 0, ""

        def next_f() -> float:
            nonlocal i
            val = float(tokens[i])
            i += 1
            return val

        while i < len(tokens):
            if tokens[i].isalpha():
                cmd = tokens[i]
                i += 1
            elif cmd in ("M", "m"):
                cmd = "L" if cmd == "M" else "l"
            if cmd in ("Z", "z"):
                if cur_pts:
                    subpaths.append((cur_pts, True))
                    cur_pts = []
                cx, cy, last_ctrl, last_cmd = sx, sy, None, cmd
                continue
            if i >= len(tokens) or tokens[i].isalpha():
                continue
            if cmd in ("M", "m"):
                if cur_pts:
                    subpaths.append((cur_pts, False))
                    cur_pts = []
                nx, ny = next_f(), next_f()
                if cmd == "m":
                    nx, ny = nx + cx, ny + cy
                cx, cy = sx, sy = nx, ny
                cur_pts.append((cx, cy))
                last_ctrl, last_cmd, cmd = None, cmd, ("L" if cmd == "M" else "l")
            elif cmd in ("L", "l"):
                nx, ny = next_f(), next_f()
                cx, cy = (nx + cx, ny + cy) if cmd == "l" else (nx, ny)
                cur_pts.append((cx, cy))
                last_ctrl, last_cmd = None, cmd
            elif cmd in ("H", "h"):
                cx = next_f() + (cx if cmd == "h" else 0.0)
                cur_pts.append((cx, cy))
                last_ctrl, last_cmd = None, cmd
            elif cmd in ("V", "v"):
                cy = next_f() + (cy if cmd == "v" else 0.0)
                cur_pts.append((cx, cy))
                last_ctrl, last_cmd = None, cmd
            elif cmd in ("C", "c"):
                x1, y1, x2, y2, x3, y3 = [next_f() for _ in range(6)]
                if cmd == "c":
                    x1, y1, x2, y2, x3, y3 = x1 + cx, y1 + cy, x2 + cx, y2 + cy, x3 + cx, y3 + cy
                cur_pts.extend(cls._sample_cubic((cx, cy), (x1, y1), (x2, y2), (x3, y3)))
                last_ctrl, cx, cy, last_cmd = (x2, y2), x3, y3, cmd
            elif cmd in ("S", "s"):
                x2, y2, x3, y3 = [next_f() for _ in range(4)]
                if cmd == "s":
                    x2, y2, x3, y3 = x2 + cx, y2 + cy, x3 + cx, y3 + cy
                x1, y1 = (2 * cx - last_ctrl[0], 2 * cy - last_ctrl[1]) if (last_cmd in ("C", "c", "S", "s") and last_ctrl) else (cx, cy)
                cur_pts.extend(cls._sample_cubic((cx, cy), (x1, y1), (x2, y2), (x3, y3)))
                last_ctrl, cx, cy, last_cmd = (x2, y2), x3, y3, cmd
            elif cmd in ("Q", "q"):
                x1, y1, x2, y2 = [next_f() for _ in range(4)]
                if cmd == "q":
                    x1, y1, x2, y2 = x1 + cx, y1 + cy, x2 + cx, y2 + cy
                cur_pts.extend(cls._sample_quad((cx, cy), (x1, y1), (x2, y2)))
                last_ctrl, cx, cy, last_cmd = (x1, y1), x2, y2, cmd
            elif cmd in ("T", "t"):
                x2, y2 = next_f(), next_f()
                if cmd == "t":
                    x2, y2 = x2 + cx, y2 + cy
                x1, y1 = (2 * cx - last_ctrl[0], 2 * cy - last_ctrl[1]) if (last_cmd in ("Q", "q", "T", "t") and last_ctrl) else (cx, cy)
                cur_pts.extend(cls._sample_quad((cx, cy), (x1, y1), (x2, y2)))
                last_ctrl, cx, cy, last_cmd = (x1, y1), x2, y2, cmd
            elif cmd in ("A", "a"):
                rx, _ry, _rot, _large, sweep, x2, y2 = [next_f() for _ in range(7)]
                if cmd == "a":
                    x2, y2 = x2 + cx, y2 + cy
                mx, my, dx, dy = 0.5 * (cx + x2), 0.5 * (cy + y2), x2 - cx, y2 - cy
                dist = math.hypot(dx, dy)
                if dist > 1e-6 and rx > 0:
                    h = min(rx, dist * 0.5) * (1 if sweep else -1)
                    cur_pts.extend(cls._sample_quad((cx, cy), (mx - dy / dist * h, my + dx / dist * h), (x2, y2)))
                else:
                    cur_pts.append((x2, y2))
                cx, cy, last_ctrl, last_cmd = x2, y2, None, cmd
            else:
                i += 1
        if cur_pts:
            subpaths.append((cur_pts, False))
        return subpaths

    @classmethod
    def render(cls, svg_str: str, width: int, height: int) -> np.ndarray:
        root = ET.fromstring(svg_str.strip())
        vb = root.attrib.get("viewBox")
        vx, vy, vw, vh = [float(x) for x in re.split(r"[\s,]+", vb.strip())] if vb else (
            0.0, 0.0,
            float(re.sub(r"[^0-9.]", "", root.attrib.get("width", "240")) or 240),
            float(re.sub(r"[^0-9.]", "", root.attrib.get("height", "240")) or 240),
        )
        ss = 2
        cw, ch = width * ss, height * ss
        scale = min(cw / max(vw, 1e-6), ch / max(vh, 1e-6))
        ox, oy = (cw - vw * scale) * 0.5 - vx * scale, (ch - vh * scale) * 0.5 - vy * scale
        canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        draw = ImageDraw.Draw(canvas, "RGBA")

        def xform_pts(pts, mat):
            return [(float((mat @ np.array([x, y, 1.0]))[0] * scale + ox), float((mat @ np.array([x, y, 1.0]))[1] * scale + oy)) for x, y in pts]

        def apply_op(col, op: float):
            return None if col is None else (col[0], col[1], col[2], int(max(0, min(255, col[3] * op))))

        def walk(el: ET.Element, parent_mat: np.ndarray, inherited: dict[str, str]):
            tag = el.tag.split("}")[-1].lower()
            attrs = cls._parse_style(el)
            mat = parent_mat @ cls._parse_transform(attrs.get("transform"))
            cur = dict(inherited)
            for k in ("stroke", "fill", "stroke-width", "opacity", "stroke-opacity", "fill-opacity"):
                if k in attrs:
                    cur[k] = attrs[k]
            if tag in ("svg", "g"):
                for child in el:
                    walk(child, mat, cur)
                return
            op = float(cur.get("opacity", "1.0"))
            fill_col = apply_op(cls._parse_color(cur.get("fill", "none")), op * float(cur.get("fill-opacity", "1.0")))
            stroke_col = apply_op(cls._parse_color(cur.get("stroke", "none")), op * float(cur.get("stroke-opacity", "1.0")))
            sw = max(1, int(round(float(re.sub(r"[^0-9.]", "", cur.get("stroke-width", "2")) or 2) * scale)))

            if tag == "rect":
                x, y, rw, rh = float(attrs.get("x", 0)), float(attrs.get("y", 0)), float(attrs.get("width", 0)), float(attrs.get("height", 0))
                pts = xform_pts([(x, y), (x + rw, y), (x + rw, y + rh), (x, y + rh)], mat)
                if fill_col:
                    draw.polygon(pts, fill=fill_col)
                if stroke_col:
                    draw.line(pts + [pts[0]], fill=stroke_col, width=sw, joint="curve")
            elif tag == "circle":
                cx, cy, r = float(attrs.get("cx", 0)), float(attrs.get("cy", 0)), float(attrs.get("r", 0))
                tpts = xform_pts([(cx + r * math.cos(a), cy + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 65)[:-1]], mat)
                if fill_col:
                    draw.polygon(tpts, fill=fill_col)
                if stroke_col:
                    draw.line(tpts + [tpts[0]], fill=stroke_col, width=sw, joint="curve")
            elif tag == "ellipse":
                cx, cy, rx, ry = float(attrs.get("cx", 0)), float(attrs.get("cy", 0)), float(attrs.get("rx", 0)), float(attrs.get("ry", 0))
                tpts = xform_pts([(cx + rx * math.cos(a), cy + ry * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 65)[:-1]], mat)
                if fill_col:
                    draw.polygon(tpts, fill=fill_col)
                if stroke_col:
                    draw.line(tpts + [tpts[0]], fill=stroke_col, width=sw, joint="curve")
            elif tag == "line":
                tpts = xform_pts([(float(attrs.get("x1", 0)), float(attrs.get("y1", 0))), (float(attrs.get("x2", 0)), float(attrs.get("y2", 0)))], mat)
                if stroke_col:
                    draw.line(tpts, fill=stroke_col, width=sw)
            elif tag in ("polyline", "polygon"):
                nums = [float(x) for x in re.split(r"[\s,]+", attrs.get("points", "").strip()) if x]
                tpts = xform_pts([(nums[j], nums[j + 1]) for j in range(0, len(nums) - 1, 2)], mat)
                if len(tpts) >= 2:
                    if tag == "polygon" and fill_col:
                        draw.polygon(tpts, fill=fill_col)
                    if stroke_col:
                        draw.line(tpts + [tpts[0]] if tag == "polygon" else tpts, fill=stroke_col, width=sw, joint="curve")
            elif tag == "path":
                for pts, closed in cls._parse_path_d(attrs.get("d", "")):
                    tpts = xform_pts(pts, mat)
                    if len(tpts) < 2:
                        continue
                    if closed and fill_col:
                        draw.polygon(tpts, fill=fill_col)
                    if stroke_col:
                        draw.line(tpts + [tpts[0]] if closed else tpts, fill=stroke_col, width=sw, joint="curve")

        walk(root, np.eye(3, dtype=np.float64), {"fill": "none", "stroke": "none", "stroke-width": "2"})
        down = cv2.resize(np.array(canvas), (width, height), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(down, cv2.COLOR_RGBA2BGRA)


class SVGRenderer:
    @staticmethod
    def render_bgra(svg_str: str, width: int, height: int) -> np.ndarray:
        try:
            import resvg_py
            png_bytes = resvg_py.svg_to_bytes(svg_string=svg_str, width=width, height=height)
            img = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if img is not None and img.shape[2] == 4:
                return img
        except Exception:
            pass
        try:
            import cairosvg
            png_bytes = cairosvg.svg2png(bytestring=svg_str.encode("utf-8"), output_width=width, output_height=height)
            img = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if img is not None and img.shape[2] == 4:
                return img
        except Exception:
            pass
        return MinimalSVGRasterizer.render(svg_str, width, height)


class ProceduralSVGArtist:
    @staticmethod
    def generate(text: str, page_index: int, ink_hex: str = "#2B2016", accent_hex: str = "#B47228") -> tuple[str, str]:
        low = text.lower()
        motifs = [
            (("clock", "gear", "brass", "pendulum", "astrolabe", "chrono", "tick"), "Chronometric Astrolabe",
             f"""<svg viewBox="0 0 240 240" xmlns="http://www.w3.org/2000/svg">
  <circle cx="120" cy="120" r="88" fill="none" stroke="{ink_hex}" stroke-width="2.4"/>
  <circle cx="120" cy="120" r="66" fill="none" stroke="{accent_hex}" stroke-width="1.6"/>
  <ellipse cx="120" cy="120" rx="88" ry="28" transform="rotate(-28 120 120)" fill="none" stroke="{ink_hex}" stroke-width="1.8"/>
  <ellipse cx="120" cy="120" rx="88" ry="28" transform="rotate(28 120 120)" fill="none" stroke="{accent_hex}" stroke-width="1.6"/>
  <path d="M 120 20 L 126 114 L 220 120 L 126 126 L 120 220 L 114 126 L 20 120 L 114 114 Z" fill="{ink_hex}" opacity="0.88"/>
  <circle cx="120" cy="120" r="12" fill="{accent_hex}" stroke="{ink_hex}" stroke-width="2"/>
</svg>"""),
            (("moon", "mountain", "peak", "summit", "ridge", "observatory", "snow"), "Observatory Above the Peaks",
             f"""<svg viewBox="0 0 240 240" xmlns="http://www.w3.org/2000/svg">
  <circle cx="120" cy="120" r="92" fill="none" stroke="{ink_hex}" stroke-width="2"/>
  <circle cx="154" cy="76" r="22" fill="none" stroke="{accent_hex}" stroke-width="2.2"/>
  <circle cx="162" cy="72" r="16" fill="{accent_hex}" opacity="0.32"/>
  <path d="M 38 174 L 84 108 L 112 146 L 146 92 L 202 174 Z" fill="none" stroke="{ink_hex}" stroke-width="2.6"/>
  <line x1="28" y1="174" x2="212" y2="174" stroke="{ink_hex}" stroke-width="2"/>
  <path d="M 78 68 L 81 76 L 89 79 L 81 82 L 78 90 L 75 82 L 67 79 L 75 76 Z" fill="{accent_hex}"/>
</svg>"""),
            (("ship", "vessel", "fleet", "nebula", "void", "orbit", "star", "sail"), "Orbital Crossing",
             f"""<svg viewBox="0 0 240 240" xmlns="http://www.w3.org/2000/svg">
  <circle cx="120" cy="120" r="34" fill="none" stroke="{ink_hex}" stroke-width="2.4"/>
  <circle cx="120" cy="120" r="16" fill="{accent_hex}" opacity="0.72"/>
  <ellipse cx="120" cy="120" rx="96" ry="34" transform="rotate(-18 120 120)" fill="none" stroke="{ink_hex}" stroke-width="2"/>
  <ellipse cx="120" cy="120" rx="76" ry="76" fill="none" stroke="{accent_hex}" stroke-width="1.4" opacity="0.6"/>
  <polygon points="184,78 206,86 190,98" fill="{ink_hex}"/>
  <circle cx="56" cy="156" r="5" fill="{accent_hex}"/>
</svg>"""),
            (("portal", "gate", "arch", "door", "key", "vault", "temple", "sigil"), "Threshold of the Archive",
             f"""<svg viewBox="0 0 240 240" xmlns="http://www.w3.org/2000/svg">
  <path d="M 64 202 L 64 112 Q 64 44 120 44 Q 176 44 176 112 L 176 202" fill="none" stroke="{ink_hex}" stroke-width="2.8"/>
  <path d="M 84 202 L 84 118 Q 84 68 120 68 Q 156 68 156 118 L 156 202" fill="none" stroke="{accent_hex}" stroke-width="1.8"/>
  <circle cx="120" cy="116" r="18" fill="none" stroke="{ink_hex}" stroke-width="2.2"/>
  <polygon points="120,88 134,116 120,144 106,116" fill="none" stroke="{accent_hex}" stroke-width="1.8"/>
  <line x1="44" y1="202" x2="196" y2="202" stroke="{ink_hex}" stroke-width="2.4"/>
</svg>"""),
            (("beacon", "signal", "pulse", "prism", "crystal", "light", "beam"), "Harmonic Beacon",
             f"""<svg viewBox="0 0 240 240" xmlns="http://www.w3.org/2000/svg">
  <polygon points="120,30 166,118 120,206 74,118" fill="none" stroke="{ink_hex}" stroke-width="2.5"/>
  <polygon points="120,56 148,118 120,180 92,118" fill="{accent_hex}" opacity="0.28" stroke="{accent_hex}" stroke-width="1.8"/>
  <circle cx="120" cy="118" r="54" fill="none" stroke="{ink_hex}" stroke-width="1.4" opacity="0.55"/>
  <circle cx="120" cy="118" r="82" fill="none" stroke="{accent_hex}" stroke-width="1.2" opacity="0.45"/>
  <line x1="36" y1="118" x2="204" y2="118" stroke="{ink_hex}" stroke-width="1.6"/>
</svg>"""),
        ]
        for keywords, caption, svg in motifs:
            if any(kw in low for kw in keywords):
                return svg, caption
        _, caption, svg = motifs[page_index % len(motifs)]
        return svg, caption


@dataclass
class InlineSpan:
    text: str
    style: str = "normal"


@dataclass
class ParagraphSpec:
    spans: list[InlineSpan]
    kind: str = "body"
    dropcap: bool = False

    @property
    def plain_text(self) -> str:
        return "".join(s.text for s in self.spans).strip()


@dataclass
class StoryPage:
    page_number: int
    chapter_title: str
    paragraphs: list[ParagraphSpec]
    svg_code: str | None = None
    art_caption: str = ""
    is_chapter_start: bool = False

    @property
    def spoken_text(self) -> str:
        return " ".join(p.plain_text for p in self.paragraphs if p.plain_text)


@dataclass
class StoryBook:
    title: str = "Untitled Chronicle"
    author: str = "Anonymous Scribe"
    subtitle: str = ""
    theme: str = "fantasy_parchment"
    voice: str | None = None
    rate: str | None = None
    custom_fonts: dict[str, str] = field(default_factory=dict)
    pages: list[StoryPage] = field(default_factory=list)


class MarkdownStoryParser:
    _INLINE_RE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")

    @classmethod
    def parse_inline_spans(cls, text: str) -> list[InlineSpan]:
        spans: list[InlineSpan] = []
        pos = 0
        for m in cls._INLINE_RE.finditer(text):
            if m.start() > pos:
                spans.append(InlineSpan(text[pos:m.start()], "normal"))
            tok = m.group(0)
            if tok.startswith("**"):
                spans.append(InlineSpan(tok[2:-2], "bold"))
            elif tok.startswith("*"):
                spans.append(InlineSpan(tok[1:-1], "italic"))
            elif tok.startswith("`"):
                spans.append(InlineSpan(tok[1:-1], "mono"))
            pos = m.end()
        if pos < len(text):
            spans.append(InlineSpan(text[pos:], "normal"))
        return spans

    @staticmethod
    def _parse_frontmatter(raw: str) -> tuple[dict[str, str], str]:
        stripped = raw.lstrip()
        if not stripped.startswith("---"):
            return {}, raw
        lines = stripped.splitlines()
        end_idx = next((idx for idx in range(1, len(lines)) if lines[idx].strip() == "---"), None)
        if end_idx is None:
            return {}, raw
        meta: dict[str, str] = {}
        for ln in lines[1:end_idx]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                meta[k.strip().lower()] = v.strip().strip('"').strip("'")
        return meta, "\n".join(lines[end_idx + 1 :])

    @classmethod
    def parse_file(cls, md_path: str | Path, **kwargs) -> StoryBook:
        return cls.parse_text(Path(md_path).read_text(encoding="utf-8"), **kwargs)

    @classmethod
    def parse_text(cls, raw: str, pagination_mode: str = "spread", max_words_per_page: int = 155, ink_hex: str = "#2B2016", accent_hex: str = "#B47228") -> StoryBook:
        meta, body = cls._parse_frontmatter(raw)
        custom_fonts = {k: meta[f"font_{k}"] for k in ("heading", "body", "dropcap", "mono") if meta.get(f"font_{k}")}
        raw_sections = re.split(r"(?m)^\s*(?:---+|\<\!--\s*page\s*--\>\s*)\s*$", body)
        pages, current_chapter, page_num = [], meta.get("title", "Prologue"), 1

        for sec in raw_sections:
            sec = sec.strip()
            if not sec:
                continue
            caption_m = re.search(r"<!--\s*caption:\s*(.+?)\s*-->", sec, flags=re.IGNORECASE)
            sec_caption = caption_m.group(1).strip() if caption_m else ""
            sec = re.sub(r"<!--.*?-->", "", sec, flags=re.DOTALL).strip()

            svg_code = None
            svg_m = re.search(r"```svg\s*\n(.*?)\n```", sec, flags=re.DOTALL | re.IGNORECASE)
            if svg_m:
                svg_code = svg_m.group(1).strip()
                sec = (sec[: svg_m.start()] + sec[svg_m.end() :]).strip()

            is_chap_start, paragraphs, buf, buf_kind = False, [], [], "body"

            def flush_buf():
                nonlocal buf
                if not buf:
                    return
                joined = " ".join(x.strip() for x in buf if x.strip())
                if joined:
                    paragraphs.append(ParagraphSpec(spans=cls.parse_inline_spans(joined), kind=buf_kind, dropcap=(buf_kind == "body" and not any(p.kind == "body" for p in paragraphs))))
                buf = []

            for ln in sec.splitlines():
                s = ln.strip()
                if not s:
                    flush_buf()
                    continue
                if s.startswith("# ") or s.startswith("## "):
                    flush_buf()
                    current_chapter = s.lstrip("#").strip()
                    is_chap_start = True
                    continue
                if s.startswith(">"):
                    if buf_kind != "quote":
                        flush_buf()
                        buf_kind = "quote"
                    buf.append(s.lstrip(">").strip())
                    continue
                if buf_kind != "body":
                    flush_buf()
                    buf_kind = "body"
                buf.append(s)
            flush_buf()
            if not paragraphs and svg_code is None:
                continue

            if pagination_mode == "spread" and paragraphs and sum(len(p.plain_text.split()) for p in paragraphs) > max_words_per_page:
                for c_idx, chunk in enumerate(cls._split_paragraphs_to_pages(paragraphs, max_words_per_page)):
                    chunk_svg = svg_code if c_idx == 0 else None
                    chunk_cap = sec_caption if c_idx == 0 else ""
                    if chunk_svg is None:
                        chunk_svg, gen_cap = ProceduralSVGArtist.generate(" ".join(p.plain_text for p in chunk), page_num, ink_hex=ink_hex, accent_hex=accent_hex)
                        chunk_cap = chunk_cap or gen_cap
                    pages.append(StoryPage(page_num, current_chapter, chunk, chunk_svg, chunk_cap, is_chap_start and c_idx == 0))
                    page_num += 1
                continue

            if svg_code is None:
                svg_code, gen_cap = ProceduralSVGArtist.generate(" ".join(p.plain_text for p in paragraphs), page_num, ink_hex=ink_hex, accent_hex=accent_hex)
                sec_caption = sec_caption or gen_cap
            pages.append(StoryPage(page_num, current_chapter, paragraphs, svg_code, sec_caption, is_chap_start))
            page_num += 1

        return StoryBook(meta.get("title", "Untitled Chronicle"), meta.get("author", "Anonymous Scribe"), meta.get("subtitle", ""), meta.get("theme", "fantasy_parchment"), meta.get("voice"), meta.get("rate"), custom_fonts, pages)

    @classmethod
    def _split_paragraphs_to_pages(cls, paragraphs: list[ParagraphSpec], max_words: int) -> list[list[ParagraphSpec]]:
        pages, cur, cur_w = [], [], 0
        for p in paragraphs:
            pw = len(p.plain_text.split())
            if cur and cur_w + pw > max_words:
                pages.append(cur)
                cur, cur_w = [], 0
            if pw <= max_words:
                cur.append(ParagraphSpec(spans=p.spans, kind=p.kind, dropcap=(p.dropcap and not pages and not cur)))
                cur_w += pw
            else:
                s_buf, s_w = [], 0
                for sent in re.split(r"(?<=[.!?])\s+", p.plain_text):
                    sw = len(sent.split())
                    if s_buf and cur_w + s_w + sw > max_words:
                        cur.append(ParagraphSpec(spans=cls.parse_inline_spans(" ".join(s_buf)), kind=p.kind, dropcap=(p.dropcap and not pages and not cur)))
                        pages.append(cur)
                        cur, cur_w, s_buf, s_w = [], 0, [sent], sw
                    else:
                        s_buf.append(sent)
                        s_w += sw
                if s_buf:
                    cur.append(ParagraphSpec(spans=cls.parse_inline_spans(" ".join(s_buf)), kind=p.kind, dropcap=(p.dropcap and not pages and not cur)))
                    cur_w += s_w
        if cur:
            pages.append(cur)
        return pages


@dataclass
class WordTiming:
    start_s: float
    end_s: float


@dataclass
class PageAudioSegment:
    page_number: int
    chapter_title: str
    lead_in_s: float
    speech_duration_s: float
    tail_out_s: float
    total_segment_s: float
    global_start_s: float
    word_timings: list[WordTiming]
    pcm: np.ndarray


@dataclass
class SynthesizedBookAudio:
    sample_rate: int
    segments: list[PageAudioSegment]
    mixed_wav_path: Path
    total_duration_s: float


class NarratorEngine:
    SAMPLE_RATE = 44100

    def __init__(self, cache_dir: str | Path = ".storyforge_cache/tts") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _norm_tok(s: str) -> str:
        return re.sub(r"[^\w']", "", s.lower()).strip("'")

    @staticmethod
    def _run_coro(coro):
        try:
            asyncio.get_running_loop()
            with ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(lambda: asyncio.run(coro)).result()
        except RuntimeError:
            return asyncio.run(coro)

    @classmethod
    def align_words(cls, display_words: list[str], wb_events: list[tuple[str, float, float]]) -> list[WordTiming]:
        if not display_words:
            return []
        if not wb_events:
            t, out = 0.0, []
            for w in display_words:
                dur = max(0.16, 0.052 * len(w) + 0.06)
                out.append(WordTiming(t, t + dur))
                t += dur + (0.20 if w.endswith((".", "!", "?")) else (0.10 if w.endswith((",", ";", "—")) else 0.04))
            return out

        disp_parts: list[tuple[int, str]] = []
        for idx, w in enumerate(display_words):
            added = False
            for c in re.split(r"[-—–/]+", w):
                nt = cls._norm_tok(c)
                if nt:
                    disp_parts.append((idx, nt))
                    added = True
            if not added:
                disp_parts.append((idx, ""))

        wb_norm, disp_norm = [cls._norm_tok(t) for t, _, _ in wb_events], [p[1] for p in disp_parts]
        sm = difflib.SequenceMatcher(None, disp_norm, wb_norm, autojunk=False)
        word_ranges: list[list[float] | None] = [None] * len(display_words)

        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for di, wi in zip(range(i1, i2), range(j1, j2)):
                    d_idx, (_, s, e) = disp_parts[di][0], wb_events[wi]
                    word_ranges[d_idx] = [s, e] if word_ranges[d_idx] is None else [min(word_ranges[d_idx][0], s), max(word_ranges[d_idx][1], e)]
            elif tag == "replace" and (i2 - i1) > 0 and (j2 - j1) > 0:
                s_span, e_span, n = wb_events[j1][1], wb_events[j2 - 1][2], i2 - i1
                for k, di in enumerate(range(i1, i2)):
                    d_idx = disp_parts[di][0]
                    s, e = s_span + (e_span - s_span) * (k / n), s_span + (e_span - s_span) * ((k + 1) / n)
                    word_ranges[d_idx] = [s, e] if word_ranges[d_idx] is None else [min(word_ranges[d_idx][0], s), max(word_ranges[d_idx][1], e)]

        total_end, n_words, i = wb_events[-1][2], len(display_words), 0
        while i < n_words:
            if word_ranges[i] is None:
                prev_end = word_ranges[i - 1][1] if i > 0 and word_ranges[i - 1] is not None else 0.0
                j = i + 1
                while j < n_words and word_ranges[j] is None:
                    j += 1
                next_start = word_ranges[j][0] if j < n_words and word_ranges[j] is not None else total_end
                span = max(0.06 * (j - i), next_start - prev_end)
                for k in range(i, j):
                    word_ranges[k] = [prev_end + span * ((k - i) / (j - i)), prev_end + span * ((k - i + 1) / (j - i))]
                i = j
            else:
                i += 1

        out_timings, last_s = [], 0.0
        for r in word_ranges:
            assert r is not None
            s = max(last_s, r[0])
            out_timings.append(WordTiming(s, max(s + 0.06, r[1])))
            last_s = s
        return out_timings

    @classmethod
    def _decode_audio_ffmpeg(cls, audio_path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg binary not found on PATH.")
        res = subprocess.run(["ffmpeg", "-v", "error", "-i", str(audio_path), "-f", "f32le", "-ac", "1", "-ar", str(sample_rate), "pipe:1"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        return np.frombuffer(res.stdout, dtype=np.float32).copy()

    async def _edge_tts_synth_async(self, text: str, voice: str, rate: str, pitch: str, mp3_path: Path) -> list[tuple[str, float, float]]:
        import edge_tts
        comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch, boundary="WordBoundary")
        audio_chunks, wbs = [], []
        async for chunk in comm.stream():
            if chunk.get("type") == "audio":
                audio_chunks.append(chunk["data"])
            elif chunk.get("type") == "WordBoundary":
                s, d = float(chunk["offset"]) / 1e7, float(chunk["duration"]) / 1e7
                wbs.append((str(chunk["text"]), s, s + max(0.04, d)))
        mp3_path.write_bytes(b"".join(audio_chunks))
        return wbs

    def _synth_page(self, spoken_text: str, display_words: list[str], voice: str, rate: str, pitch: str, offline_tts: bool) -> tuple[np.ndarray, list[WordTiming]]:
        if not spoken_text.strip():
            return np.zeros(int(self.SAMPLE_RATE * 2.5), dtype=np.float32), []
        if offline_tts:
            timings = self.align_words(display_words, [])
            return np.zeros(int(self.SAMPLE_RATE * (timings[-1].end_s if timings else 2.0)), dtype=np.float32), timings

        key = hashlib.sha256(f"{voice}|{rate}|{pitch}|{spoken_text}".encode("utf-8")).hexdigest()[:16]
        mp3_path, meta_path = self.cache_dir / f"{key}.mp3", self.cache_dir / f"{key}.json"
        if mp3_path.exists() and meta_path.exists():
            wbs = [(str(a), float(b), float(c)) for a, b, c in json.loads(meta_path.read_text(encoding="utf-8"))]
        else:
            wbs = self._run_coro(self._edge_tts_synth_async(spoken_text, voice, rate, pitch, mp3_path))
            meta_path.write_text(json.dumps(wbs), encoding="utf-8")
        return self._decode_audio_ffmpeg(mp3_path, self.SAMPLE_RATE), self.align_words(display_words, wbs)

    @staticmethod
    def synth_page_turn_sfx(sr: int = SAMPLE_RATE, duration: float = 0.42, seed: int = 1) -> np.ndarray:
        noise = np.random.default_rng(seed).normal(0.0, 1.0, int(sr * duration)).astype(np.float32)
        t = np.linspace(0.0, 1.0, len(noise), dtype=np.float32)
        band = noise * 0.35 - np.convolve(noise, np.ones(18, dtype=np.float32) / 18.0, mode="same") * 0.25
        sfx = band * (np.maximum(0.0, np.sin(np.pi * t)) ** 1.6) * (0.7 + 0.3 * np.sin(2.0 * np.pi * 3.5 * t))
        return (sfx / (float(np.max(np.abs(sfx))) + 1e-6) * 0.14).astype(np.float32)

    @staticmethod
    def synth_ambient_bed(total_samples: int, sr: int = SAMPLE_RATE, mode: str = "hearth_warmth") -> np.ndarray:
        t = np.arange(total_samples, dtype=np.float32) / sr
        if mode == "cosmic_drone":
            lfo1, lfo2 = 0.5 + 0.5 * np.sin(2 * np.pi * 0.07 * t), 0.5 + 0.5 * np.sin(2 * np.pi * 0.043 * t + 1.1)
            pad = 0.45 * np.sin(2 * np.pi * 73.42 * t) + 0.30 * np.sin(2 * np.pi * 110.0 * t) * (0.65 + 0.35 * lfo1) + 0.18 * np.sin(2 * np.pi * 164.81 * t) * (0.55 + 0.45 * lfo2)
            pad = pad / (float(np.max(np.abs(pad))) + 1e-6) * 0.55
        elif mode == "arcane_wind":
            white = np.random.default_rng(77).normal(0.0, 1.0, total_samples).astype(np.float32)
            pad = np.convolve(white, np.ones(72, dtype=np.float32) / 72.0, mode="same")
            pad = (pad / (float(np.max(np.abs(pad))) + 1e-6)) * 0.42 * (0.65 + 0.35 * np.sin(2 * np.pi * 0.11 * t))
        else:
            white = np.random.default_rng(99).normal(0.0, 1.0, total_samples).astype(np.float32)
            warm = np.convolve(white, np.ones(64, dtype=np.float32) / 64.0, mode="same")
            pad = (warm / (float(np.max(np.abs(warm))) + 1e-6) * 0.35) + (0.25 * np.sin(2 * np.pi * 98.0 * t) + 0.15 * np.sin(2 * np.pi * 146.83 * t)) * 0.35
        fade = min(total_samples // 4, int(sr * 1.5))
        if fade > 0:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            pad[:fade] *= ramp
            pad[-fade:] *= ramp[::-1]
        return pad.astype(np.float32)

    @staticmethod
    def write_wav_mono(path: Path, pcm: np.ndarray, sr: int = SAMPLE_RATE) -> None:
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes((np.clip(pcm, -0.99, 0.99) * 32767.0).astype(np.int16).tobytes())

    def synthesize_book(
        self, book: StoryBook, page_display_words: list[list[str]], voice: str, rate: str, pitch: str,
        lead_in_s: float, tail_out_s: float, page_turn_s: float, ambient_mode: str,
        ambient_volume: float, bgm_path: str | None, out_wav_path: Path, offline_tts: bool = False,
    ) -> SynthesizedBookAudio:
        sr, segments, audio_parts, cursor_s = self.SAMPLE_RATE, [], [], 0.0
        for idx, (page, disp_words) in enumerate(zip(book.pages, page_display_words)):
            pcm_speech, local_timings = self._synth_page(page.spoken_text, disp_words, voice, rate, pitch, offline_tts)
            seg_pcm = np.concatenate([np.zeros(int(round(lead_in_s * sr)), dtype=np.float32), pcm_speech, np.zeros(int(round(tail_out_s * sr)), dtype=np.float32)])
            seg_dur = len(seg_pcm) / float(sr)
            segments.append(PageAudioSegment(page.page_number, page.chapter_title, lead_in_s, len(pcm_speech) / float(sr), tail_out_s, seg_dur, cursor_s, [WordTiming(cursor_s + lead_in_s + wt.start_s, cursor_s + lead_in_s + wt.end_s) for wt in local_timings], seg_pcm))
            audio_parts.append(seg_pcm)
            cursor_s += seg_dur
            if idx < len(book.pages) - 1 and page_turn_s > 0.05:
                turn_n = int(round(page_turn_s * sr))
                turn_buf = np.zeros(turn_n, dtype=np.float32)
                sfx = self.synth_page_turn_sfx(sr=sr, duration=min(0.42, page_turn_s), seed=idx + 1)
                s_off = max(0, (turn_n - len(sfx)) // 2)
                turn_buf[s_off : min(turn_n, s_off + len(sfx))] += sfx[: min(turn_n, s_off + len(sfx)) - s_off]
                audio_parts.append(turn_buf)
                cursor_s += turn_n / float(sr)

        full_voice = np.concatenate(audio_parts) if audio_parts else np.zeros(sr, dtype=np.float32)
        total_samples = len(full_voice)
        if ambient_volume > 0.0:
            if bgm_path and Path(bgm_path).exists():
                bgm_pcm = self._decode_audio_ffmpeg(Path(bgm_path), sr)
                bed = np.tile(bgm_pcm, int(np.ceil(total_samples / max(1, len(bgm_pcm)))))[:total_samples]
            else:
                bed = self.synth_ambient_bed(total_samples, sr=sr, mode=ambient_mode)
            mixed = full_voice + bed * float(ambient_volume)
        else:
            mixed = full_voice
        peak = float(np.max(np.abs(mixed)))
        if peak > 0.96:
            mixed = np.tanh(mixed / peak * 1.2) * 0.94
        out_wav_path.parent.mkdir(parents=True, exist_ok=True)
        self.write_wav_mono(out_wav_path, mixed, sr=sr)
        return SynthesizedBookAudio(sr, segments, out_wav_path, total_samples / float(sr))


@dataclass
class WordBox:
    idx: int
    spoken_text: str
    disp_text: str
    style: str
    kind: str
    line_idx: int
    x_origin: float
    x0: float
    y0: float
    x1: float
    y1: float
    baseline_y: float
    font: ImageFont.FreeTypeFont
    start_s: float = 0.0
    end_s: float = 0.0


@dataclass
class DropCapSpec:
    char: str
    x: int
    y: int
    w: int
    h: int
    linked_word_idx: int


@dataclass
class RenderedPageAssets:
    page: StoryPage
    spread_static_bgr: np.ndarray
    text_col_x: int
    text_col_y: int
    text_col_w: int
    viewport_h: int
    total_text_h: int
    read_rgba: np.ndarray
    unread_rgba: np.ndarray
    read_bgr_static: np.ndarray | None
    unread_bgr_static: np.ndarray | None
    words: list[WordBox]
    line_y_bounds: list[tuple[int, int]]
    dropcap: DropCapSpec | None = None


class ParticleOverlay:
    def __init__(self, width: int, height: int, count: int = 26, seed: int = 33) -> None:
        rng = np.random.default_rng(seed)
        self.w, self.h = width, height
        self.x, self.y = rng.uniform(0, width, count), rng.uniform(0, height, count)
        self.vx, self.vy = rng.uniform(-9.0, 9.0, count), rng.uniform(-14.0, -4.0, count)
        self.r, self.phase = rng.uniform(0.7, 1.35, count), rng.uniform(0, 2 * np.pi, count)
        sz = 13
        yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
        self._stamp = np.exp(-((xx - sz // 2) ** 2 + (yy - sz // 2) ** 2) / (2.0 * (2.2 ** 2))).astype(np.float32)
        self._sz = sz

    def apply(self, frame_bgr: np.ndarray, t: float, glow_bgr: tuple[int, int, int]) -> None:
        sz, half, col = self._sz, self._sz // 2, np.array(glow_bgr, dtype=np.float32)
        for i in range(len(self.x)):
            px, py = int((self.x[i] + self.vx[i] * t) % self.w), int((self.y[i] + self.vy[i] * t) % self.h)
            x0, y0 = px - half, py - half
            if x0 < 0 or y0 < 0 or x0 + sz > self.w or y0 + sz > self.h:
                continue
            alpha = (0.20 + 0.22 * math.sin(t * 1.4 + self.phase[i])) * float(self.r[i])
            patch = (self._stamp[:, :, None] * (col * alpha)[None, None, :]).astype(np.uint8)
            cv2.add(frame_bgr[y0 : y0 + sz, x0 : x0 + sz], patch, dst=frame_bgr[y0 : y0 + sz, x0 : x0 + sz])


class BookRenderer:
    def __init__(self, book: StoryBook, theme: ThemePalette, config: VideoConfig) -> None:
        self.book, self.theme, self.config = book, theme, config
        self.w, self.h = config.normalized_dimensions()
        self.geom = TextureEngine.compute_geometry(self.w, self.h)
        self.font_mgr = GoogleFontManager(allow_network=not config.offline_tts)
        merged_fonts = dict(theme.default_fonts)
        merged_fonts.update(book.custom_fonts)

        scale = min(self.w / 1920.0, self.h / 1080.0) if not self.geom.is_portrait else (self.w / 1080.0)
        sizes = {
            "heading": max(14, int(round(21 * scale))), "chapter": max(18, int(round(29 * scale))),
            "body": max(18, int(round(32 * scale))), "quote": max(17, int(round(30 * scale))),
            "dropcap": max(48, int(round(88 * scale))), "mono": max(16, int(round(27 * scale))),
            "caption": max(13, int(round(22 * scale))), "folio": max(12, int(round(18 * scale))),
        }
        self.fonts = self.font_mgr.load_theme_fonts(merged_fonts, sizes=sizes)
        self.book_shell = TextureEngine.build_open_book_shell(self.geom, self.theme)
        self.particles = ParticleOverlay(self.w, self.h) if config.enable_particles else None

    @staticmethod
    def _alpha_blend_rgba_onto_bgr(target_bgr: np.ndarray, rgba: np.ndarray, x: int, y: int, mask_multiplier: np.ndarray | None = None) -> None:
        h, w = rgba.shape[:2]
        bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
        alpha = bgra[:, :, 3:4].astype(np.float32) / 255.0
        if mask_multiplier is not None:
            alpha = alpha * mask_multiplier[:, :, None]
        roi = target_bgr[y : y + h, x : x + w].astype(np.float32)
        target_bgr[y : y + h, x : x + w] = np.clip(roi * (1.0 - alpha) + bgra[:, :, :3].astype(np.float32) * alpha, 0, 255).astype(np.uint8)

    @staticmethod
    def _draw_vector_star(draw: ImageDraw.ImageDraw, cx: int, cy: int, r: int, fill: tuple[int, int, int, int]) -> None:
        ir = max(2, int(round(r * 0.34)))
        draw.polygon([(cx, cy - r), (cx + ir, cy - ir), (cx + r, cy), (cx + ir, cy + ir), (cx, cy + r), (cx - ir, cy + ir), (cx - r, cy), (cx - ir, cy - ir)], fill=fill)

    @classmethod
    def _draw_ornament_divider(cls, draw: ImageDraw.ImageDraw, cx: int, cy: int, half_span: int, line_col: tuple[int, int, int, int], star_col: tuple[int, int, int, int], star_r: int = 7) -> None:
        gap = star_r + 10
        draw.line([(cx - half_span, cy), (cx - gap, cy)], fill=line_col, width=1)
        draw.line([(cx + gap, cy), (cx + half_span, cy)], fill=line_col, width=1)
        cls._draw_vector_star(draw, cx, cy, star_r, star_col)
        for dx in (-gap - 6, gap + 6):
            draw.ellipse([cx + dx - 2, cy - 2, cx + dx + 2, cy + 2], fill=star_col)

    def _draw_plate_artwork(self, spread: np.ndarray, page: StoryPage, total_pages: int) -> None:
        lx0, ly0, lx1, ly1 = self.geom.left_box
        lw, lh = lx1 - lx0, ly1 - ly0
        pil = Image.new("RGBA", (lw, lh), (0, 0, 0, 0))
        draw = ImageDraw.Draw(pil)
        ink, muted_ink, accent = self.theme.ink_rgb + (255,), self.theme.ink_rgb + (165,), self.theme.ink_accent_rgb + (255,)
        scale = min(self.w / 1920.0, self.h / 1080.0) if not self.geom.is_portrait else (self.w / 1080.0)

        draw.text((lw // 2, 16), self.book.title.upper(), font=self.fonts["folio"], fill=muted_ink, anchor="mm")
        draw.line([(44, 36), (lw - 44, 36)], fill=self.theme.ink_rgb + (90,), width=1)
        if page.page_number == 1 and self.book.author:
            draw.text((lw // 2, 56), f"by {self.book.author}", font=self.fonts["caption"], fill=muted_ink, anchor="mm")

        chap_y = int(lh * (0.145 if not self.geom.is_portrait else 0.125))
        wrapped_chap = textwrap.wrap(page.chapter_title.upper(), width=26)
        line_step = max(22, int(round(35 * scale)))
        for ci, c_line in enumerate(wrapped_chap[:2]):
            draw.text((lw // 2, chap_y + ci * line_step), c_line, font=self.fonts["chapter"], fill=ink, anchor="mm")

        div_y = chap_y + len(wrapped_chap[:2]) * line_step + int(round(10 * scale))
        self._draw_ornament_divider(draw, lw // 2, div_y, max(60, int(lw * 0.22)), self.theme.ink_rgb + (100,), accent, max(5, int(round(7 * scale))))

        art_size = min(int(lw * (0.68 if not self.geom.is_portrait else 0.62)), int(lh * (0.45 if not self.geom.is_portrait else 0.52)))
        art_x, art_y = (lw - art_size) // 2, max(div_y + 22, int(lh * 0.275))
        frame_pad = max(8, int(round(14 * scale)))
        fx0, fy0, fx1, fy1 = art_x - frame_pad, art_y - frame_pad, art_x + art_size + frame_pad, art_y + art_size + frame_pad
        draw.rectangle([fx0, fy0, fx1, fy1], fill=self.theme.ink_accent_rgb + (18 if not self.theme.paper_is_dark else 26,), outline=self.theme.ink_rgb + (85,), width=1)
        draw.rectangle([fx0 + 5, fy0 + 5, fx1 - 5, fy1 - 5], outline=self.theme.ink_rgb + (45,), width=1)

        c_len = max(10, int(round(16 * scale)))
        for (px, py, dx, dy) in [(fx0, fy0, 1, 1), (fx1, fy0, -1, 1), (fx0, fy1, 1, -1), (fx1, fy1, -1, -1)]:
            draw.line([(px, py), (px + dx * c_len, py)], fill=accent, width=2)
            draw.line([(px, py), (px, py + dy * c_len)], fill=accent, width=2)
            self._draw_vector_star(draw, px + dx * 4, py + dy * 4, max(3, int(round(4 * scale))), accent)

        if page.art_caption:
            draw.text((lw // 2, fy1 + max(22, int(round(34 * scale)))), f"— {page.art_caption} —", font=self.fonts["caption"], fill=muted_ink, anchor="mm")
        if not self.geom.is_portrait:
            draw.line([(lw // 2 - 42, lh - 38), (lw // 2 + 42, lh - 38)], fill=self.theme.ink_rgb + (90,), width=1)
            draw.text((lw // 2, lh - 14), f"{page.page_number:02d}  /  {total_pages:02d}", font=self.fonts["folio"], fill=muted_ink, anchor="mm")

        self._alpha_blend_rgba_onto_bgr(spread, np.array(pil), lx0, ly0)

        if page.svg_code:
            svg_bgra = SVGRenderer.render_bgra(page.svg_code, art_size, art_size)
            svg_alpha = (svg_bgra[:, :, 3:4].astype(np.float32) / 255.0) * 0.94
            gx, gy = lx0 + art_x, ly0 + art_y
            roi = spread[gy : gy + art_size, gx : gx + art_size].astype(np.float32)
            fg = svg_bgra[:, :, :3].astype(np.float32)
            inked = (0.84 * fg + 0.16 * ((roi * fg) / 255.0)) if not self.theme.paper_is_dark else fg
            spread[gy : gy + art_size, gx : gx + art_size] = np.clip(roi * (1.0 - svg_alpha) + inked * svg_alpha, 0, 255).astype(np.uint8)

    def _draw_text_page_chrome(self, spread: np.ndarray, page: StoryPage) -> tuple[int, int, int, int]:
        rx0, ry0, rx1, ry1 = self.geom.right_box
        rw, rh = rx1 - rx0, ry1 - ry0
        pil = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
        draw = ImageDraw.Draw(pil)
        muted_ink = self.theme.ink_rgb + (155,)
        scale = min(self.w / 1920.0, self.h / 1080.0) if not self.geom.is_portrait else (self.w / 1080.0)

        if not self.geom.is_portrait:
            draw.text((rw // 2, 16), page.chapter_title.upper(), font=self.fonts["folio"], fill=muted_ink, anchor="mm")
            draw.line([(36, 36), (rw - 36, 36)], fill=self.theme.ink_rgb + (85,), width=1)
        else:
            draw.line([(24, 10), (rw - 24, 10)], fill=self.theme.ink_rgb + (85,), width=1)

        draw.line([(rw // 2 - 42, rh - 26), (rw // 2 + 42, rh - 26)], fill=self.theme.ink_rgb + (75,), width=1)
        self._draw_vector_star(draw, rw // 2, rh - 10, max(5, int(round(8 * scale))), self.theme.ink_accent_rgb + (210,))
        self._alpha_blend_rgba_onto_bgr(spread, np.array(pil), rx0, ry0)
        top_pad = 54 if not self.geom.is_portrait else 28
        return rx0 + 18, ry0 + top_pad, rw - 36, rh - (top_pad + 42)

    def _typeset_page_text(self, page: StoryPage, col_w: int, viewport_h: int):
        dummy = Image.new("RGBA", (16, 16))
        d_draw = ImageDraw.Draw(dummy)
        scale = min(self.w / 1920.0, self.h / 1080.0) if not self.geom.is_portrait else (self.w / 1080.0)
        line_h, para_gap = max(26, int(round(48 * scale))), max(14, int(round(26 * scale)))
        words, line_y_bounds, quote_bars, dropcap_spec = [], [], [], None
        cursor_y, line_idx, word_counter = max(26, int(round(36 * scale))), 0, 0

        def font_for(style: str, kind: str) -> ImageFont.FreeTypeFont:
            return self.fonts["quote"] if kind == "quote" else self.fonts.get(style, self.fonts["body"])

        def advance(txt: str, fnt: ImageFont.FreeTypeFont) -> float:
            try:
                return float(d_draw.textlength(txt, font=fnt))
            except Exception:
                bb = d_draw.textbbox((0, 0), txt, font=fnt)
                return float(bb[2] - bb[0])

        for p_idx, para in enumerate(page.paragraphs):
            raw_tokens = [(tok, sp.style) for sp in para.spans for tok in sp.text.split()]
            if not raw_tokens:
                continue
            is_quote = para.kind == "quote"
            indent_x = max(18, int(round(28 * scale))) if is_quote else 0
            quote_start_y = cursor_y - int(line_h * 0.72)
            dropcap_box_w = dropcap_lines = 0

            if para.dropcap and dropcap_spec is None and raw_tokens[0][0][0].isalpha():
                dc_sz = max(56, int(round(88 * scale)))
                dropcap_spec = DropCapSpec(raw_tokens[0][0][0].upper(), indent_x, cursor_y - int(line_h * 0.66), dc_sz, dc_sz, word_counter)
                dropcap_box_w, dropcap_lines = dc_sz + max(10, int(round(16 * scale))), 2

            lines_tokens, cur_line, cur_w, cur_line_local = [], [], 0.0, 0

            def line_x_bounds(l_local: int) -> tuple[int, int]:
                left = indent_x + (dropcap_box_w if l_local < dropcap_lines else 0)
                return left, max(left + 40, col_w - (8 if is_quote else 0) - left)

            _, avail_w = line_x_bounds(0)
            space_w = advance(" ", font_for("normal", para.kind))
            for t_idx, (tok, style) in enumerate(raw_tokens):
                disp_tok = tok[1:] if (para.dropcap and p_idx == 0 and t_idx == 0 and dropcap_spec is not None) else tok
                fnt = font_for(style, para.kind)
                w_adv = advance(disp_tok, fnt) if disp_tok else 0.0
                needed = w_adv + (space_w if cur_line else 0.0)
                if cur_line and (cur_w + needed > avail_w):
                    lines_tokens.append(cur_line)
                    cur_line = [(tok, disp_tok, style)]
                    cur_line_local += 1
                    _, avail_w = line_x_bounds(cur_line_local)
                    cur_w = w_adv
                else:
                    cur_line.append((tok, disp_tok, style))
                    cur_w += needed
            if cur_line:
                lines_tokens.append(cur_line)

            for l_local, line_toks in enumerate(lines_tokens):
                left_x, avail_w = line_x_bounds(l_local)
                fnts = [font_for(st, para.kind) for _, _, st in line_toks]
                advs = [advance(d_t, fn) if d_t else 0.0 for (_, d_t, _), fn in zip(line_toks, fnts)]
                n_gaps = max(0, len(line_toks) - 1)
                extra = avail_w - sum(advs)
                gap_w = (extra / n_gaps) if (l_local < len(lines_tokens) - 1 and n_gaps > 0 and space_w * 0.65 <= extra / n_gaps <= space_w * 2.1) else space_w
                bx = float(left_x)
                line_y_bounds.append((int(cursor_y - line_h * 0.78), int(cursor_y + line_h * 0.34)))

                for (spoken_t, disp_t, style), fnt, w_adv in zip(line_toks, fnts, advs):
                    if disp_t:
                        try:
                            bb = d_draw.textbbox((bx, cursor_y), disp_t, font=fnt, anchor="ls")
                        except Exception:
                            bb = d_draw.textbbox((bx, cursor_y - int(line_h * 0.7)), disp_t, font=fnt)
                        x0, y0, x1, y1 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
                    else:
                        assert dropcap_spec is not None
                        x0, y0, x1, y1 = float(dropcap_spec.x), float(dropcap_spec.y), float(dropcap_spec.x + dropcap_spec.w), float(dropcap_spec.y + dropcap_spec.h)
                    words.append(WordBox(word_counter, spoken_t, disp_t, style, para.kind, line_idx, bx, x0, y0, x1, y1, float(cursor_y), fnt))
                    word_counter += 1
                    if disp_t:
                        bx += w_adv + gap_w
                cursor_y += line_h
                line_idx += 1

            if is_quote:
                quote_bars.append((10, quote_start_y, cursor_y - int(line_h * 0.55)))
            cursor_y += para_gap

        content_end_y = cursor_y
        total_text_h = max(viewport_h, cursor_y + 24)
        read_img, unread_img = Image.new("RGBA", (col_w, total_text_h), (0, 0, 0, 0)), Image.new("RGBA", (col_w, total_text_h), (0, 0, 0, 0))
        r_draw, u_draw = ImageDraw.Draw(read_img), ImageDraw.Draw(unread_img)
        unread_alpha = int(round(255 * self.theme.ink_unread_alpha)) if self.config.dim_unread_words else 255

        for qx, qy0, qy1 in quote_bars:
            r_draw.line([(qx, qy0), (qx, qy1)], fill=self.theme.ink_accent_rgb + (215,), width=3)
            u_draw.line([(qx, qy0), (qx, qy1)], fill=self.theme.ink_accent_rgb + (135,), width=3)

        if dropcap_spec is not None:
            dx, dy, dw, dh = dropcap_spec.x, dropcap_spec.y, dropcap_spec.w, dropcap_spec.h
            for dr, a_mul in ((r_draw, 1.0), (u_draw, max(0.62, self.theme.ink_unread_alpha))):
                dr.rectangle([dx, dy, dx + dw, dy + dh], fill=self.theme.ink_accent_rgb + (int(28 * a_mul),), outline=self.theme.ink_accent_rgb + (int(180 * a_mul),), width=2)
                dr.rectangle([dx + 5, dy + 5, dx + dw - 5, dy + dh - 5], outline=self.theme.ink_rgb + (int(85 * a_mul),), width=1)
                for cx_d, cy_d in ((dx + 3, dy + 3), (dx + dw - 3, dy + 3), (dx + 3, dy + dh - 3), (dx + dw - 3, dy + dh - 3)):
                    dr.ellipse([cx_d - 2, cy_d - 2, cx_d + 2, cy_d + 2], fill=self.theme.ink_accent_rgb + (int(200 * a_mul),))
                dr.text((dx + dw / 2, dy + dh / 2), dropcap_spec.char, font=self.fonts["dropcap"], fill=self.theme.ink_accent_rgb + (int(255 * a_mul),), anchor="mm")

        for wb in words:
            if not wb.disp_text:
                continue
            if wb.style == "mono":
                for dr, a_pill in ((r_draw, 38), (u_draw, 22)):
                    dr.rounded_rectangle([wb.x0 - 4, wb.y0 - 2, wb.x1 + 4, wb.y1 + 3], radius=5, fill=self.theme.ink_accent_rgb + (a_pill,), outline=self.theme.ink_accent_rgb + (a_pill * 2,), width=1)
            base_col = self.theme.ink_quote_rgb if wb.kind == "quote" else (self.theme.ink_accent_rgb if wb.style == "mono" else self.theme.ink_rgb)
            r_col, u_col = base_col + (255,), base_col + (unread_alpha,)
            try:
                r_draw.text((wb.x_origin, wb.baseline_y), wb.disp_text, font=wb.font, fill=r_col, anchor="ls")
                u_draw.text((wb.x_origin, wb.baseline_y), wb.disp_text, font=wb.font, fill=u_col, anchor="ls")
            except Exception:
                r_draw.text((wb.x_origin, wb.y0), wb.disp_text, font=wb.font, fill=r_col)
                u_draw.text((wb.x_origin, wb.y0), wb.disp_text, font=wb.font, fill=u_col)

        if content_end_y < viewport_h - 60:
            col_cy = min(viewport_h - 32, content_end_y + 24)
            for dr, a_mul in ((r_draw, 1.0), (u_draw, 0.7)):
                self._draw_ornament_divider(dr, col_w // 2, col_cy, 54, self.theme.ink_rgb + (int(75 * a_mul),), self.theme.ink_accent_rgb + (int(180 * a_mul),), max(4, int(round(6 * scale))))

        return words, total_text_h, np.array(read_img), np.array(unread_img), line_y_bounds, dropcap_spec

    def build_page_assets(self, page: StoryPage, total_pages: int) -> RenderedPageAssets:
        spread = self.book_shell.copy()
        self._draw_plate_artwork(spread, page, total_pages=total_pages)
        col_x, col_y, col_w, viewport_h = self._draw_text_page_chrome(spread, page)
        words, total_h, read_rgba, unread_rgba, line_bounds, dropcap = self._typeset_page_text(page, col_w, viewport_h)
        read_bgr_static = unread_bgr_static = None
        if total_h == viewport_h:
            base_roi = spread[col_y : col_y + viewport_h, col_x : col_x + col_w]
            read_bgr_static, unread_bgr_static = base_roi.copy(), base_roi.copy()
            self._alpha_blend_rgba_onto_bgr(read_bgr_static, read_rgba, 0, 0)
            self._alpha_blend_rgba_onto_bgr(unread_bgr_static, unread_rgba, 0, 0)
        return RenderedPageAssets(page, spread, col_x, col_y, col_w, viewport_h, total_h, read_rgba, unread_rgba, read_bgr_static, unread_bgr_static, words, line_bounds, dropcap)

    @staticmethod
    def attach_timings(assets: RenderedPageAssets, timings: list[WordTiming]) -> None:
        for wb, wt in zip(assets.words, timings):
            wb.start_s, wb.end_s = wt.start_s, wt.end_s

    def compute_scroll_y(self, assets: RenderedPageAssets, active_word: WordBox | None, last_idx: int) -> int:
        max_scroll = max(0, assets.total_text_h - assets.viewport_h)
        if max_scroll == 0 or not assets.words:
            return 0
        ref_word = active_word if active_word is not None else assets.words[max(0, min(last_idx, len(assets.words) - 1))]
        return int(max(0, min(max_scroll, round(ref_word.baseline_y - assets.viewport_h * 0.44))))

    def _illuminate_word(self, frame: np.ndarray, assets: RenderedPageAssets, wb: WordBox, intensity: float, prog: float, scroll_y: int, draw_underline: bool) -> None:
        cx, cy = assets.text_col_x, assets.text_col_y
        gx0, gy0, gx1, gy1 = cx + int(wb.x0), cy + int(wb.y0) - scroll_y, cx + int(wb.x1), cy + int(wb.y1) - scroll_y
        pad = 26
        rx0, ry0, rx1, ry1 = max(0, gx0 - pad), max(0, gy0 - pad), min(self.w, gx1 + pad), min(self.h, gy1 + pad)
        if rx1 <= rx0 or ry1 <= ry0:
            return

        glow_mask = np.zeros((ry1 - ry0, rx1 - rx0), dtype=np.float32)
        cv2.rectangle(glow_mask, (max(0, gx0 - rx0 - 4), max(0, gy0 - ry0 - 3)), (min(rx1 - rx0, gx1 - rx0 + 4), min(ry1 - ry0, gy1 - ry0 + 3)), 1.0, -1)
        bloom = np.clip((0.55 * cv2.GaussianBlur(glow_mask, (0, 0), sigmaX=13.5, sigmaY=9.5) + 0.65 * cv2.GaussianBlur(glow_mask, (0, 0), sigmaX=5.2, sigmaY=4.2)) * intensity, 0.0, 1.0)[:, :, None]

        roi = frame[ry0:ry1, rx0:rx1].astype(np.float32)
        gold_bgr = np.array(self.theme.glow_bgr, dtype=np.float32)[None, None, :]
        lit = np.clip(roi + gold_bgr * (0.68 * bloom), 0, 255) if self.theme.paper_is_dark else np.clip(roi * (1.0 - 0.36 * bloom) + gold_bgr * (0.36 * bloom), 0, 255)
        frame[ry0:ry1, rx0:rx1] = lit.astype(np.uint8)

        g_w, g_h = max(1, (gx1 - gx0) + 12), max(1, (gy1 - gy0) + 16)
        t_pil = Image.new("RGBA", (g_w, g_h), (0, 0, 0, 0))
        t_draw = ImageDraw.Draw(t_pil)
        glow_ink = self.theme.glow_text_rgb + (int(round(255 * min(1.0, 0.4 + 0.6 * intensity))),)
        if wb.disp_text:
            try:
                t_draw.text(((cx + wb.x_origin) - (gx0 - 6), (cy + wb.baseline_y - scroll_y) - (gy0 - 8)), wb.disp_text, font=wb.font, fill=glow_ink, anchor="ls")
            except Exception:
                t_draw.text((6, 8), wb.disp_text, font=wb.font, fill=glow_ink)

        px0, py0 = gx0 - 6, gy0 - 8
        sx_off, sy_off, dx0, dy0 = max(0, -px0), max(0, -py0), max(0, px0), max(0, py0)
        cw, ch = min(g_w - sx_off, self.w - dx0), min(g_h - sy_off, self.h - dy0)
        if cw > 0 and ch > 0:
            self._alpha_blend_rgba_onto_bgr(frame, np.array(t_pil)[sy_off : sy_off + ch, sx_off : sx_off + cw], dx0, dy0)

        if assets.dropcap is not None and wb.idx == assets.dropcap.linked_word_idx:
            dc = assets.dropcap
            dc_x, dc_y = cx + dc.x, cy + dc.y - scroll_y
            if 0 <= dc_x and dc_x + dc.w < self.w and 0 <= dc_y and dc_y + dc.h < self.h:
                dc_pil = Image.new("RGBA", (dc.w, dc.h), (0, 0, 0, 0))
                ImageDraw.Draw(dc_pil).text((dc.w / 2, dc.h / 2), dc.char, font=self.fonts["dropcap"], fill=glow_ink, anchor="mm")
                self._alpha_blend_rgba_onto_bgr(frame, np.array(dc_pil), dc_x, dc_y)

        if draw_underline:
            uy, ux0 = min(self.h - 3, gy1 + 4), max(0, gx0)
            ux1 = min(self.w - 2, max(ux0 + 2, int(gx0 + (gx1 - gx0) * prog)))
            if ux1 > ux0 and 0 <= uy < self.h:
                cv2.line(frame, (ux0, uy), (ux1, uy), self.theme.underline_bgr, 2, lineType=cv2.LINE_AA)
                cv2.circle(frame, (ux1, uy), 3, self.theme.glow_bgr, -1, lineType=cv2.LINE_AA)

    def render_page_frame(self, assets: RenderedPageAssets, global_t: float, smooth_scroll_state: list[float] | None = None, out_buf: np.ndarray | None = None, all_read_override: bool = False, all_unread_override: bool = False) -> np.ndarray:
        frame = out_buf if out_buf is not None else assets.spread_static_bgr.copy()
        if out_buf is not None:
            np.copyto(frame, assets.spread_static_bgr)

        words, active_word, trailing_word, last_spoken_idx = assets.words, None, None, -1
        if all_read_override:
            last_spoken_idx = len(words) - 1
        elif all_unread_override:
            last_spoken_idx = -1
        elif words:
            for wb in words:
                if wb.start_s <= global_t <= wb.end_s:
                    active_word, last_spoken_idx = wb, wb.idx
                    break
                if wb.end_s < global_t:
                    last_spoken_idx = wb.idx
                elif wb.start_s > global_t:
                    break
            if last_spoken_idx >= 0:
                prev_idx = last_spoken_idx - 1 if active_word is not None else last_spoken_idx
                if prev_idx >= 0 and (global_t - words[prev_idx].end_s) < 0.14:
                    trailing_word = words[prev_idx]

        vh, vw, cx, cy, scroll_y = assets.viewport_h, assets.text_col_w, assets.text_col_x, assets.text_col_y, 0
        if assets.read_bgr_static is not None and assets.unread_bgr_static is not None:
            dest_roi = frame[cy : cy + vh, cx : cx + vw]
            if all_read_override:
                np.copyto(dest_roi, assets.read_bgr_static)
            elif all_unread_override or last_spoken_idx < 0:
                np.copyto(dest_roi, assets.unread_bgr_static)
            else:
                np.copyto(dest_roi, assets.unread_bgr_static)
                ref_wb = active_word if active_word is not None else words[last_spoken_idx]
                ref_line = ref_wb.line_idx
                if ref_line > 0 and ref_line - 1 < len(assets.line_y_bounds):
                    prev_bot = max(0, min(vh, assets.line_y_bounds[ref_line - 1][1]))
                    if prev_bot > 0:
                        dest_roi[:prev_bot] = assets.read_bgr_static[:prev_bot]
                if ref_line < len(assets.line_y_bounds):
                    sy0, sy1 = max(0, assets.line_y_bounds[ref_line][0]), min(vh, assets.line_y_bounds[ref_line][1])
                    if sy1 > sy0:
                        split_x = max(0, min(vw, int(active_word.x0 - 2 if active_word is not None else ref_wb.x1 + 2)))
                        if split_x > 0:
                            dest_roi[sy0:sy1, :split_x] = assets.read_bgr_static[sy0:sy1, :split_x]
                if assets.dropcap is not None and last_spoken_idx >= assets.dropcap.linked_word_idx:
                    dc = assets.dropcap
                    dy0, dy1, dx0, dx1 = max(0, dc.y - 2), min(vh, dc.y + dc.h + 4), max(0, dc.x - 2), min(vw, dc.x + dc.w + 4)
                    if dy1 > dy0 and dx1 > dx0:
                        dest_roi[dy0:dy1, dx0:dx1] = assets.read_bgr_static[dy0:dy1, dx0:dx1]
        else:
            target_scroll = self.compute_scroll_y(assets, active_word, last_spoken_idx)
            if smooth_scroll_state is not None:
                smooth_scroll_state[0] += (target_scroll - smooth_scroll_state[0]) * 0.14
                scroll_y = int(round(smooth_scroll_state[0]))
            else:
                scroll_y = target_scroll
            max_scroll = max(0, assets.total_text_h - vh)
            scroll_y = max(0, min(max_scroll, scroll_y))
            if all_read_override:
                vis_rgba = assets.read_rgba[scroll_y : scroll_y + vh].copy()
            elif all_unread_override or last_spoken_idx < 0:
                vis_rgba = assets.unread_rgba[scroll_y : scroll_y + vh].copy()
            else:
                vis_rgba = assets.unread_rgba[scroll_y : scroll_y + vh].copy()
                read_slice = assets.read_rgba[scroll_y : scroll_y + vh]
                ref_wb = active_word if active_word is not None else words[last_spoken_idx]
                ref_line = ref_wb.line_idx
                if ref_line > 0 and ref_line - 1 < len(assets.line_y_bounds):
                    prev_bot = assets.line_y_bounds[ref_line - 1][1] - scroll_y
                    if prev_bot > 0:
                        vis_rgba[: min(vh, prev_bot)] = read_slice[: min(vh, prev_bot)]
                if ref_line < len(assets.line_y_bounds):
                    sy0, sy1 = max(0, assets.line_y_bounds[ref_line][0] - scroll_y), min(vh, assets.line_y_bounds[ref_line][1] - scroll_y)
                    if sy1 > sy0:
                        split_x = max(0, min(vw, int(active_word.x0 - 2 if active_word is not None else ref_wb.x1 + 2)))
                        if split_x > 0:
                            vis_rgba[sy0:sy1, :split_x] = read_slice[sy0:sy1, :split_x]
                if assets.dropcap is not None and last_spoken_idx >= assets.dropcap.linked_word_idx:
                    dc = assets.dropcap
                    dy0, dy1, dx0, dx1 = max(0, dc.y - 2 - scroll_y), min(vh, dc.y + dc.h + 4 - scroll_y), max(0, dc.x - 2), min(vw, dc.x + dc.w + 4)
                    if dy1 > dy0 and dx1 > dx0:
                        vis_rgba[dy0:dy1, dx0:dx1] = read_slice[dy0:dy1, dx0:dx1]

            fade_mask, f_px = np.ones((vh, vw), dtype=np.float32), min(28, vh // 8)
            if scroll_y > 2:
                fade_mask[:f_px, :] *= np.linspace(0.0, 1.0, f_px, dtype=np.float32)[:, None]
            if scroll_y < max_scroll - 2:
                fade_mask[-f_px:, :] *= np.linspace(1.0, 0.0, f_px, dtype=np.float32)[:, None]
            self._alpha_blend_rgba_onto_bgr(frame, vis_rgba, cx, cy, mask_multiplier=fade_mask)

        if trailing_word is not None:
            fade_tail = max(0.0, 1.0 - (global_t - trailing_word.end_s) / 0.14)
            if fade_tail > 0.05:
                self._illuminate_word(frame, assets, trailing_word, intensity=0.45 * fade_tail, prog=1.0, scroll_y=scroll_y, draw_underline=False)

        if active_word is not None:
            dur = max(0.05, active_word.end_s - active_word.start_s)
            prog = max(0.0, min(1.0, (global_t - active_word.start_s) / dur))
            intensity = (0.85 + 0.15 * math.sin(prog * math.pi)) * (0.55 + 0.45 * min(1.0, prog / 0.18))
            self._illuminate_word(frame, assets, active_word, intensity=intensity, prog=prog, scroll_y=scroll_y, draw_underline=True)

        if self.particles is not None:
            self.particles.apply(frame, global_t, self.theme.glow_bgr)
        return frame

    def render_page_turn_frame(self, from_frame_bgr: np.ndarray, to_frame_bgr: np.ndarray, progress: float, global_t: float) -> np.ndarray:
        p = max(0.0, min(1.0, progress))
        p_ease = p * p * (3.0 - 2.0 * p)
        g = self.geom
        out = from_frame_bgr.copy()

        if g.is_portrait:
            top, bot, lx, rx = g.top_y, g.bot_y, g.left_x, g.right_x
            split_x = lx + int(round((rx - lx) * (1.0 - p_ease)))
            if split_x < rx:
                out[top:bot, split_x:rx] = to_frame_bgr[top:bot, split_x:rx]
            if lx < split_x < rx:
                s_w = min(28, rx - split_x)
                out[top:bot, split_x : split_x + s_w] = np.clip(out[top:bot, split_x : split_x + s_w].astype(np.float32) * np.linspace(0.55, 1.0, s_w, dtype=np.float32)[None, :, None], 0, 255).astype(np.uint8)
                cv2.line(out, (split_x, top), (split_x, bot), tuple(int(c * 0.72) for c in self.theme.paper_tint_rgb[::-1]), 2)
            if self.particles is not None:
                self.particles.apply(out, global_t, self.theme.glow_bgr)
            return out

        sx, top, bot, lx, rx = g.spine_x, g.top_y, g.bot_y, g.left_x, g.right_x
        pw, lw, ph = rx - sx, sx - lx, bot - top
        out[top:bot, sx:rx] = to_frame_bgr[top:bot, sx:rx]

        angle = p_ease * math.pi
        sin_a, cos_a = math.sin(angle), math.cos(angle)
        arch_amp = 42.0 * (self.h / 1080.0) * sin_a
        pad = int(round(arch_amp)) + 10
        y0, y1 = max(0, top - pad), min(self.h, bot + 10)
        out_h, t_off = y1 - y0, top - y0

        if p_ease < 0.5:
            proj_w = max(8, int(round(max(0.02, cos_a) * pw)))
            roi_w = proj_w + 4
            u = np.linspace(0.0, 1.0, roi_w, dtype=np.float32)
            arch = (np.sin(u * math.pi * 0.68) ** 1.15) * arch_amp
            persp = 1.0 - 0.05 * sin_a * u
            yy_out = np.arange(out_h, dtype=np.float32)[:, None]
            map_x = np.broadcast_to((u * (pw - 1))[None, :], (out_h, roi_w)).astype(np.float32)
            y_top_u, y_bot_u = t_off - arch, t_off + ph * persp - arch * 0.55
            map_y = ((yy_out - y_top_u[None, :]) / np.maximum(1.0, (y_bot_u - y_top_u)[None, :])) * (ph - 1)
            warped = cv2.remap(from_frame_bgr[top:bot, sx:rx], map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            valid = (map_y >= 0.0) & (map_y <= ph - 1.0)
            shade_u = 0.72 + 0.28 * cos_a + 0.10 * sin_a * np.sin(u * math.pi)
            warped_sh = np.clip(warped.astype(np.float32) * shade_u[None, :, None], 0, 255).astype(np.uint8)
            shadow_w = min(pw, proj_w + 56)
            if shadow_w > 4:
                out[top:bot, sx : sx + shadow_w] = np.clip(out[top:bot, sx : sx + shadow_w].astype(np.float32) * np.linspace(0.50, 1.0, shadow_w, dtype=np.float32)[None, :, None], 0, 255).astype(np.uint8)
            out[y0:y1, sx : sx + roi_w][valid] = warped_sh[valid]
            edge_col = tuple(int(c * 0.72) for c in self.theme.paper_tint_rgb[::-1])
            cv2.polylines(out, [np.column_stack([sx + np.arange(roi_w), np.round(y0 + y_top_u).astype(np.int32)])], False, edge_col, 2, lineType=cv2.LINE_AA)
            cv2.line(out, (sx + roi_w - 1, int(round(y0 + y_top_u[-1]))), (sx + roi_w - 1, int(round(y0 + y_bot_u[-1]))), edge_col, 2, lineType=cv2.LINE_AA)
        else:
            proj_w = max(8, int(round(max(0.02, -cos_a) * lw)))
            roi_w = proj_w + 4
            u = np.linspace(0.0, 1.0, roi_w, dtype=np.float32)
            arch = (np.sin((1.0 - u) * math.pi * 0.68) ** 1.15) * arch_amp
            persp = 1.0 - 0.05 * sin_a * (1.0 - u)
            yy_out = np.arange(out_h, dtype=np.float32)[:, None]
            map_x = np.broadcast_to((u * (lw - 1))[None, :], (out_h, roi_w)).astype(np.float32)
            y_top_u, y_bot_u = t_off - arch, t_off + ph * persp - arch * 0.55
            map_y = ((yy_out - y_top_u[None, :]) / np.maximum(1.0, (y_bot_u - y_top_u)[None, :])) * (ph - 1)
            warped = cv2.remap(to_frame_bgr[top:bot, lx:sx], map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            valid = (map_y >= 0.0) & (map_y <= ph - 1.0)
            shade_u = 0.72 + 0.28 * (-cos_a) + 0.10 * sin_a * np.sin((1.0 - u) * math.pi)
            warped_sh = np.clip(warped.astype(np.float32) * shade_u[None, :, None], 0, 255).astype(np.uint8)
            s_x0, s_x1 = max(lx, sx - roi_w - 50), sx - roi_w
            if s_x1 > s_x0:
                out[top:bot, s_x0:s_x1] = np.clip(out[top:bot, s_x0:s_x1].astype(np.float32) * np.linspace(1.0, 0.50, s_x1 - s_x0, dtype=np.float32)[None, :, None], 0, 255).astype(np.uint8)
            out[y0:y1, sx - roi_w : sx][valid] = warped_sh[valid]
            edge_col = tuple(int(c * 0.72) for c in self.theme.paper_tint_rgb[::-1])
            cv2.polylines(out, [np.column_stack([(sx - roi_w) + np.arange(roi_w), np.round(y0 + y_top_u).astype(np.int32)])], False, edge_col, 2, lineType=cv2.LINE_AA)
            cv2.line(out, (sx - roi_w, int(round(y0 + y_top_u[0]))), (sx - roi_w, int(round(y0 + y_bot_u[0]))), edge_col, 2, lineType=cv2.LINE_AA)

        if self.particles is not None:
            self.particles.apply(out, global_t, self.theme.glow_bgr)
        return out


class VideoEncoder:
    def __init__(self, out_mp4: Path, audio_wav: Path, width: int, height: int, fps: int, crf: int = 18, preset: str = "medium") -> None:
        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg binary not found on PATH.")
        self.out_mp4 = out_mp4
        self.out_mp4.parent.mkdir(parents=True, exist_ok=True)
        self.width, self.height, self.fps = width, height, fps
        cmd = [
            "ffmpeg", "-y", "-v", "warning", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0", "-i", str(audio_wav),
            "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", str(out_mp4),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write_frame(self, frame_bgr: np.ndarray) -> None:
        assert self._proc.stdin is not None
        try:
            self._proc.stdin.write(np.ascontiguousarray(frame_bgr).tobytes())
        except BrokenPipeError as exc:
            err = self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else ""
            raise RuntimeError(f"ffmpeg pipe closed unexpectedly:\n{err}") from exc

    def close(self) -> None:
        if self._proc.stdin:
            self._proc.stdin.close()
        ret = self._proc.wait()
        if ret != 0:
            err = self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else ""
            raise RuntimeError(f"ffmpeg exited with status {ret}:\n{err}")

    @staticmethod
    def _fmt_srt_time(s: float) -> str:
        ms = int(round(max(0.0, s) * 1000))
        hrs, rem = divmod(ms, 3_600_000)
        mins, rem = divmod(rem, 60_000)
        secs, ms = divmod(rem, 1000)
        return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"

    @staticmethod
    def _fmt_yt_time(s: float) -> str:
        total = int(max(0.0, s))
        hrs, rem = divmod(total, 3600)
        mins, secs = divmod(rem, 60)
        return f"{hrs}:{mins:02d}:{secs:02d}" if hrs > 0 else f"{mins:02d}:{secs:02d}"

    @classmethod
    def write_srt(cls, out_srt: Path, page_words_list: list[list[str]], segments: list[PageAudioSegment], max_words_per_cue: int = 8) -> None:
        lines, cue_idx = [], 1
        for words, seg in zip(page_words_list, segments):
            for i in range(0, min(len(words), len(seg.word_timings)), max_words_per_cue):
                cw, ct = words[i : i + max_words_per_cue], seg.word_timings[i : i + max_words_per_cue]
                if cw and ct:
                    lines.append(f"{cue_idx}\n{cls._fmt_srt_time(ct[0].start_s)} --> {cls._fmt_srt_time(ct[-1].end_s)}\n{' '.join(cw)}\n")
                    cue_idx += 1
        out_srt.write_text("\n".join(lines), encoding="utf-8")

    @classmethod
    def write_youtube_chapters(cls, out_txt: Path, segments: list[PageAudioSegment]) -> None:
        lines, seen = [], set()
        for seg in segments:
            title = seg.chapter_title.strip() or f"Page {seg.page_number}"
            if title not in seen:
                seen.add(title)
                lines.append(f"{cls._fmt_yt_time(seg.global_start_s)} {title}")
        out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_full_video(
    story_md_path: str | Path | None = None,
    output_mp4_path: str | Path = "output/story.mp4",
    *,
    story_md_text: str | None = None,
    theme_name: str | None = None,
    voice: str | None = None,
    rate: str | None = None,
    config: VideoConfig | None = None,
    preview_dir: str | Path | None = None,
) -> Path:
    cfg = config or VideoConfig()
    w, h = cfg.normalized_dimensions()
    if story_md_text is not None:
        raw_md, story_stem = story_md_text, "custom_story"
    elif story_md_path is not None:
        raw_md, story_stem = Path(story_md_path).read_text(encoding="utf-8"), Path(story_md_path).stem
    else:
        raw_md, story_stem = DEFAULT_SAMPLE_STORY_MD, "the_clockwork_astronomer"

    pre_book = MarkdownStoryParser.parse_text(raw_md, pagination_mode=cfg.pagination_mode, max_words_per_page=cfg.max_words_per_page)
    resolved_theme = get_theme(theme_name or pre_book.theme)
    book = MarkdownStoryParser.parse_text(raw_md, pagination_mode=cfg.pagination_mode, max_words_per_page=cfg.max_words_per_page, ink_hex=resolved_theme.svg_ink_hex, accent_hex=resolved_theme.svg_accent_hex)
    if not book.pages:
        raise ValueError("No readable pages found in story Markdown.")

    resolved_voice, resolved_rate = voice or book.voice or cfg.voice, rate or book.rate or cfg.rate
    print(f"[1/4] Building book textures & fonts ({resolved_theme.name}, {w}x{h})...")
    renderer = BookRenderer(book, resolved_theme, cfg)
    page_assets = [renderer.build_page_assets(p, total_pages=len(book.pages)) for p in book.pages]

    if preview_dir is not None:
        p_dir = Path(preview_dir)
        p_dir.mkdir(parents=True, exist_ok=True)
        for idx, assets in enumerate(page_assets):
            cv2.imwrite(str(p_dir / f"page_{idx + 1:03d}.png"), renderer.render_page_frame(assets, global_t=0.0, all_read_override=True))
        print(f"Saved {len(page_assets)} preview spreads to: {p_dir.resolve()}")
        return p_dir

    print(f"[2/4] Synthesizing narration ({resolved_voice}, {len(page_assets)} pages)...")
    cache_root = Path(cfg.cache_dir)
    audio_bundle = NarratorEngine(cache_dir=cache_root / "tts").synthesize_book(
        book=book, page_display_words=[[wb.spoken_text for wb in pa.words] for pa in page_assets],
        voice=resolved_voice, rate=resolved_rate, pitch=cfg.pitch,
        lead_in_s=cfg.page_lead_in, tail_out_s=cfg.page_tail_out, page_turn_s=cfg.page_turn_duration,
        ambient_mode=resolved_theme.ambient_mode, ambient_volume=cfg.ambient_volume,
        bgm_path=cfg.bgm_path, out_wav_path=cache_root / f"{story_stem}_mix.wav", offline_tts=cfg.offline_tts,
    )
    for pa, seg in zip(page_assets, audio_bundle.segments):
        renderer.attach_timings(pa, seg.word_timings)

    out_mp4 = Path(output_mp4_path)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if cfg.export_srt:
        VideoEncoder.write_srt(out_mp4.with_suffix(".srt"), [[wb.spoken_text for wb in pa.words] for pa in page_assets], audio_bundle.segments)
    if cfg.export_chapters:
        VideoEncoder.write_youtube_chapters(out_mp4.with_suffix(".chapters.txt"), audio_bundle.segments)

    print(f"[3/4] Rendering {w}x{h} @ {cfg.fps}fps ({audio_bundle.total_duration_s:.1f}s total)...")
    encoder = VideoEncoder(out_mp4, audio_bundle.mixed_wav_path, w, h, cfg.fps, cfg.crf, cfg.preset)
    frame_buf, n_pages = np.empty((h, w, 3), dtype=np.uint8), len(page_assets)
    turn_frames = max(2, int(round(cfg.page_turn_duration * cfg.fps))) if cfg.page_turn_duration > 0.05 else 0
    global_frame_idx = 0

    try:
        for p_idx, (assets, seg) in enumerate(zip(page_assets, audio_bundle.segments)):
            n_frames_seg, scroll_state = max(1, int(round(seg.total_segment_s * cfg.fps))), [0.0]
            for f_i in range(n_frames_seg):
                frame = renderer.render_page_frame(assets, global_t=global_frame_idx / float(cfg.fps), smooth_scroll_state=scroll_state, out_buf=frame_buf)
                if p_idx == 0 and f_i < int(0.45 * cfg.fps):
                    frame = np.clip(frame.astype(np.float32) * (f_i / max(1.0, 0.45 * cfg.fps)), 0, 255).astype(np.uint8)
                elif p_idx == n_pages - 1 and f_i >= n_frames_seg - int(0.55 * cfg.fps):
                    frame = np.clip(frame.astype(np.float32) * ((n_frames_seg - 1 - f_i) / max(1.0, 0.55 * cfg.fps)), 0, 255).astype(np.uint8)
                encoder.write_frame(frame)
                global_frame_idx += 1

            if p_idx < n_pages - 1 and turn_frames > 0:
                from_snap = renderer.render_page_frame(assets, global_t=seg.global_start_s + seg.total_segment_s, all_read_override=True)
                to_snap = renderer.render_page_frame(page_assets[p_idx + 1], global_t=0.0, all_unread_override=True)
                for tf in range(turn_frames):
                    encoder.write_frame(renderer.render_page_turn_frame(from_snap, to_snap, progress=(tf + 0.5) / float(turn_frames), global_t=global_frame_idx / float(cfg.fps)))
                    global_frame_idx += 1
            print(f"      Rendered page {p_idx + 1}/{n_pages}: {assets.page.chapter_title}")
    finally:
        encoder.close()

    print(f"[4/4] Done! Video saved to: {out_mp4.resolve()}")
    return out_mp4


def main() -> None:
    parser = argparse.ArgumentParser(description="StoryForge Single-File YouTube OpenCV Book Video Engine")
    parser.add_argument("--story", default=None, help="Path to Markdown story (.md). Uses built-in sample story if omitted.")
    parser.add_argument("--out", default="output/story.mp4", help="Output MP4 path")
    parser.add_argument("--theme", default=None, help="fantasy_parchment | scifi_obsidian | astral_grimoire | cozy_storybook")
    parser.add_argument("--voice", default=None, help="Edge-TTS voice (e.g. en-US-AndrewNeural, en-GB-RyanNeural)")
    parser.add_argument("--rate", default=None, help="TTS rate (e.g. -4%%)")
    parser.add_argument("--mode", choices=("spread", "scroll"), default="spread", help="Pagination mode")
    parser.add_argument("--fps", type=int, default=30, help="Frames per second")
    parser.add_argument("--width", type=int, default=1920, help="Video width (use 1080 with --height 1920 for Shorts)")
    parser.add_argument("--height", type=int, default=1080, help="Video height")
    parser.add_argument("--bgm", default=None, help="Optional background music audio file")
    parser.add_argument("--preview-pages", default=None, help="Export PNG previews of every spread and exit")
    parser.add_argument("--offline-tts", action="store_true", help="Test rendering without network TTS")
    args = parser.parse_args()

    cfg = VideoConfig(width=args.width, height=args.height, fps=args.fps, pagination_mode=args.mode, bgm_path=args.bgm, offline_tts=args.offline_tts)
    generate_full_video(
        story_md_path=args.story, output_mp4_path=args.out, theme_name=args.theme,
        voice=args.voice, rate=args.rate, config=cfg, preview_dir=args.preview_pages,
    )


if __name__ == "__main__":
    main()
