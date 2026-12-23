"""
muse_studio_ui.py — Complete Single-File 2040 Bright Editorial Music Education UI & Animation Suite
====================================================================================================
Synthesized single-file edition containing:
  1. Theme, Daylight "Matisse-on-Steroids" Palette, Interval Colors, Tunings, Scales & Drum Registry
  2. Curated 20-Font Google Fonts Manager + Auto-Downloader + Crisp PIL-to-OpenCV Renderer (BGR & BGRA)
  3. Motion Easings & Beat-Locked Physics
  4. Vector Primitives (Tactile Cards, Pills, Washi Tape, Matisse Blobs, Arrows, Supersampled Clefs)
  5. 5 Animated Paper & Gouache Studio Backgrounds (Cached + Cellulose Grain)
  6. Kinetic Typography, Chord Hero Cards, Sticky Note Annotations & Beat-Synced Karaoke Lyrics
  7. Guitar & Bass Engine (Standing-Wave Strings, Fretboard, Chord Box Diagrams, Scrolling TAB)
  8. Piano Keyboard & Synthesia Falling Vertical Bars (3D Key Press, LH/RH Split, Interval Arches)
  9. Interactive Overhead Drum Kit + Bright FL-Style Step Sequencer + Live Signal Wires
 10. Animated Sheet Music Staff (Treble / Bass / Drum + Beaming), Chord Timeline, Circle of 5ths, Interval Ruler
 11. YouTube Video Chrome (Metronome Pendulum, Audio Spectrum Ribbon, Practice Loop Bar, PiP Frame)
 12. Series Retention Toolkit (Rhythm Bounce Strip, Ear-Training Quiz, A/B Comparison, Song Map, Count-In, Intro/End Screen)
 13. SceneComposer (16:9, 9:16 Shorts, Transparent BGRA PNG Sequences, MP4 Export)
 14. 7 One-Call Video Presets + Full 8-Storyboard Demo Runner

Dependencies:
  pip install opencv-python numpy pillow
"""

from __future__ import annotations

import math
import os
import re
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ==============================================================================
# 1. THEME, PALETTE & MUSIC THEORY REGISTRY
# ==============================================================================

def hex_to_bgr(hex_str: str) -> Tuple[int, int, int]:
    h = hex_str.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def hex_to_rgb(hex_str: str) -> Tuple[int, int, int]:
    h = hex_str.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _clamp_u8(v: float) -> int:
    return max(0, min(255, int(round(v))))


def lighten(bgr: Tuple[int, int, int], amount: float = 0.5) -> Tuple[int, int, int]:
    a = max(0.0, min(1.0, float(amount)))
    return (
        _clamp_u8(bgr[0] + (255 - bgr[0]) * a),
        _clamp_u8(bgr[1] + (255 - bgr[1]) * a),
        _clamp_u8(bgr[2] + (255 - bgr[2]) * a),
    )


def darken(bgr: Tuple[int, int, int], amount: float = 0.25) -> Tuple[int, int, int]:
    a = max(0.0, min(1.0, float(amount)))
    return (
        _clamp_u8(bgr[0] * (1.0 - a)),
        _clamp_u8(bgr[1] * (1.0 - a)),
        _clamp_u8(bgr[2] * (1.0 - a)),
    )


def lerp_color(
    c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float
) -> Tuple[int, int, int]:
    u = max(0.0, min(1.0, float(t)))
    return (
        _clamp_u8(c1[0] + (c2[0] - c1[0]) * u),
        _clamp_u8(c1[1] + (c2[1] - c1[1]) * u),
        _clamp_u8(c1[2] + (c2[2] - c1[2]) * u),
    )


PALETTE_HEX: Dict[str, str] = {
    # Daylight Paper Surfaces & Inks
    "cream":       "#FFFDF7",
    "alabaster":   "#F6F2EA",
    "vellum":      "#EFE9DC",
    "chalk":       "#FFFFFF",
    "warm_sand":   "#E6DDD0",
    "silver_line": "#D2C9BA",
    "ink":         "#1C1917",
    "charcoal":    "#3F3A36",
    "graphite":    "#78716C",
    # Matisse-on-Steroids Gouache Pigments
    "cobalt":      "#1D4ED8",
    "coral":       "#FF4D4D",
    "marigold":    "#FFB703",
    "sunburst":    "#FFD166",
    "emerald":     "#059669",
    "magenta":     "#EC4899",
    "tangerine":   "#F97316",
    "cerulean":    "#0284C7",
    "violet":      "#7C3AED",
    "teal":        "#0D9488",
    "chartreuse":  "#65A30D",
}

PALETTE: Dict[str, Tuple[int, int, int]] = {
    k: hex_to_bgr(v) for k, v in PALETTE_HEX.items()
}

# Canonical Semitone -> Interval Color Key & Label
INTERVAL_SPECS: Dict[int, Tuple[str, str]] = {
    0:  ("cobalt",     "R"),
    1:  ("magenta",    "b2"),
    2:  ("magenta",    "9"),
    3:  ("violet",     "b3"),
    4:  ("coral",      "3"),
    5:  ("cerulean",   "4"),
    6:  ("tangerine",  "b5"),
    7:  ("marigold",   "5"),
    8:  ("teal",       "#5"),
    9:  ("teal",       "13"),
    10: ("chartreuse", "b7"),
    11: ("emerald",    "7"),
}

INTERVAL_COLORS_HEX: Dict[int, str] = {
    semi: PALETTE_HEX[ckey] for semi, (ckey, _) in INTERVAL_SPECS.items()
}


def interval_color(semitone_diff: int) -> Tuple[int, int, int]:
    ckey, _ = INTERVAL_SPECS[semitone_diff % 12]
    return PALETTE[ckey]


def interval_label(semitone_diff: int) -> str:
    return INTERVAL_SPECS[semitone_diff % 12][1]


def interval_from_root(midi: int, root_pc: int) -> Tuple[int, str]:
    diff = (midi - root_pc) % 12
    return diff, INTERVAL_SPECS[diff][1]


NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
_NOTE_PC_MAP = {
    "C": 0, "B#": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3,
    "E": 4, "FB": 4, "E#": 5, "F": 5, "F#": 6, "GB": 6, "G": 7,
    "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11, "CB": 11,
}


def parse_note_midi(note_str: str) -> int:
    """Parse 'C3' -> 48, 'C4' -> 60, 'F#5' -> 78, 'Bb2' -> 46."""
    s = note_str.strip()
    m = re.match(r"^([A-Ga-g][#bB]?)(-?\d+)$", s)
    if not m:
        raise ValueError(f"Invalid note string: {note_str!r}")
    pitch = m.group(1).upper()
    octave = int(m.group(2))
    return (octave + 1) * 12 + _NOTE_PC_MAP[pitch]


def midi_to_name(midi: int, use_flats: bool = False, with_octave: bool = False) -> str:
    pc = int(midi) % 12
    name = NOTE_NAMES_FLAT[pc] if use_flats else NOTE_NAMES_SHARP[pc]
    if with_octave:
        oct_num = int(midi) // 12 - 1
        return f"{name}{oct_num}"
    return name


TUNINGS: Dict[str, List[int]] = {
    "guitar_std":   [40, 45, 50, 55, 59, 64],  # E2 A2 D3 G3 B3 E4
    "guitar_dropd": [38, 45, 50, 55, 59, 64],  # D2 A2 D3 G3 B3 E4
    "bass_4":       [28, 33, 38, 43],          # E1 A1 D2 G2
    "bass_5":       [23, 28, 33, 38, 43],      # B0 E1 A1 D2 G2
    "ukulele":      [67, 60, 64, 69],          # G4 C4 E4 A4
}

SCALES: Dict[str, List[int]] = {
    "Major":            [0, 2, 4, 5, 7, 9, 11],
    "Minor":            [0, 2, 3, 5, 7, 8, 10],
    "Dorian":           [0, 2, 3, 5, 7, 9, 10],
    "Mixolydian":       [0, 2, 4, 5, 7, 9, 10],
    "Pentatonic Major": [0, 2, 4, 7, 9],
    "Pentatonic Minor": [0, 3, 5, 7, 10],
    "Blues":            [0, 3, 5, 6, 7, 10],
    "Harmonic Minor":   [0, 2, 3, 5, 7, 8, 11],
}

# 1:1 Canonical Drum Pieces Registry shared across Drum Kit, FL Sequencer & Drum Staff
DRUM_PIECES: Dict[str, Dict[str, Any]] = {
    "CRASH":     {"code": "CR", "label": "Crash",     "color": PALETTE["marigold"],   "staff_step": 10, "is_cymbal": True},
    "RIDE":      {"code": "RD", "label": "Ride",      "color": PALETTE["tangerine"],  "staff_step": 9,  "is_cymbal": True},
    "OPEN_HH":   {"code": "OH", "label": "Open HH",   "color": PALETTE["emerald"],    "staff_step": 8,  "is_cymbal": True},
    "CLOSED_HH": {"code": "CH", "label": "Closed HH", "color": PALETTE["teal"],       "staff_step": 8,  "is_cymbal": True},
    "HI_TOM":    {"code": "T1", "label": "Hi Tom",    "color": PALETTE["cerulean"],   "staff_step": 6,  "is_cymbal": False},
    "MID_TOM":   {"code": "T2", "label": "Mid Tom",   "color": PALETTE["violet"],     "staff_step": 5,  "is_cymbal": False},
    "FLOOR_TOM": {"code": "FT", "label": "Floor Tom", "color": PALETTE["magenta"],    "staff_step": 2,  "is_cymbal": False},
    "SNARE":     {"code": "S",  "label": "Snare",     "color": PALETTE["cobalt"],     "staff_step": 4,  "is_cymbal": False},
    "KICK":      {"code": "K",  "label": "Kick",      "color": PALETTE["coral"],      "staff_step": 1,  "is_cymbal": False},
    "CLAP":      {"code": "CP", "label": "Clap/Rim",  "color": PALETTE["chartreuse"], "staff_step": 4,  "is_cymbal": True},
}


# ==============================================================================
# 2. CURATED 20-FONT GOOGLE FONTS MANAGER + PIL-TO-OPENCV TYPOGRAPHY RENDERER
# ==============================================================================

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "downloaded_fonts")

GOOGLE_FONTS_CATALOG: Dict[str, Dict[str, Any]] = {
    "Syne-ExtraBold":           {"family": "Syne",                "wght": 800, "role": "display"},
    "BricolageGrotesque-Bold":  {"family": "Bricolage Grotesque", "wght": 800, "role": "headline"},
    "Fraunces-BlackItalic":     {"family": "Fraunces",            "wght": 900, "ital": 1, "role": "editorial_serif"},
    "Fraunces-Bold":            {"family": "Fraunces",            "wght": 700, "role": "editorial_serif"},
    "Outfit-ExtraBold":         {"family": "Outfit",              "wght": 800, "role": "display"},
    "SpaceGrotesk-Bold":        {"family": "Space Grotesk",       "wght": 700, "role": "ui_bold"},
    "PlusJakartaSans-Bold":     {"family": "Plus Jakarta Sans",   "wght": 700, "role": "ui_bold"},
    "Fredoka-Bold":             {"family": "Fredoka",             "wght": 700, "role": "badge"},
    "DMSans-Bold":              {"family": "DM Sans",             "wght": 700, "role": "ui_bold"},
    "DMSans-Medium":            {"family": "DM Sans",             "wght": 500, "role": "ui_body"},
    "Inter-Regular":            {"family": "Inter",               "wght": 400, "role": "ui_body"},
    "Rubik-Bold":               {"family": "Rubik",               "wght": 700, "role": "badge"},
    "JetBrainsMono-Bold":       {"family": "JetBrains Mono",      "wght": 700, "role": "mono_bold"},
    "SpaceMono-Bold":           {"family": "Space Mono",          "wght": 700, "role": "mono_bold"},
    "IBMPlexMono-SemiBold":     {"family": "IBM Plex Mono",       "wght": 600, "role": "mono_reg"},
    "Caveat-Bold":              {"family": "Caveat",              "wght": 700, "role": "handwritten"},
    "PatrickHand-Regular":      {"family": "Patrick Hand",        "wght": 400, "role": "handwritten"},
    "PermanentMarker-Regular":  {"family": "Permanent Marker",    "wght": 400, "role": "marker"},
    "PlayfairDisplay-Italic":   {"family": "Playfair Display",    "wght": 800, "ital": 1, "role": "editorial_serif"},
    "Manrope-ExtraBold":        {"family": "Manrope",             "wght": 800, "role": "headline"},
}

ROLE_DEFAULTS: Dict[str, List[str]] = {
    "display":         ["Syne-ExtraBold", "Outfit-ExtraBold", "BricolageGrotesque-Bold"],
    "headline":        ["BricolageGrotesque-Bold", "Manrope-ExtraBold", "SpaceGrotesk-Bold"],
    "editorial_serif": ["Fraunces-BlackItalic", "Fraunces-Bold", "PlayfairDisplay-Italic"],
    "ui_bold":         ["PlusJakartaSans-Bold", "SpaceGrotesk-Bold", "DMSans-Bold"],
    "ui_body":         ["DMSans-Medium", "Inter-Regular"],
    "badge":           ["Fredoka-Bold", "Rubik-Bold"],
    "mono_bold":       ["JetBrainsMono-Bold", "SpaceMono-Bold"],
    "mono_reg":        ["IBMPlexMono-SemiBold", "JetBrainsMono-Bold"],
    "handwritten":     ["Caveat-Bold", "PatrickHand-Regular"],
    "marker":          ["PermanentMarker-Regular", "Caveat-Bold"],
    "symbol":          ["DejaVuSans-Bold"],
}

SYSTEM_FALLBACKS: Dict[str, List[str]] = {
    "display": [
        "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ],
    "headline": [
        "/usr/share/fonts/opentype/tlwg/Loma-Bold.otf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "C:/Windows/Fonts/segoeuib.ttf",
    ],
    "editorial_serif": [
        "/usr/share/fonts/truetype/freefont/FreeSerifBoldItalic.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Georgia Bold Italic.ttf",
        "C:/Windows/Fonts/georgiabi.ttf",
    ],
    "ui_bold": [
        "/usr/share/fonts/opentype/tlwg/Loma-Bold.otf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
    ],
    "ui_body": [
        "/usr/share/fonts/opentype/tlwg/Loma.otf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ],
    "badge": [
        "/usr/share/fonts/opentype/tlwg/Loma-Bold.otf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ],
    "mono_bold": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "C:/Windows/Fonts/consolab.ttf",
    ],
    "mono_reg": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ],
    "handwritten": [
        "/usr/share/fonts/opentype/tlwg/Loma-BoldOblique.otf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
        "C:/Windows/Fonts/segoesc.ttf",
    ],
    "marker": [
        "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-BoldItalic.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/impact.ttf",
    ],
    "symbol": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "C:/Windows/Fonts/seguisym.ttf",
    ],
}


def download_google_fonts(dest_dir: str = FONT_DIR, verbose: bool = True) -> Dict[str, str]:
    """
    Download all 20 curated Google Fonts (.ttf) via Google Fonts CSS2 API.
    Uses legacy User-Agent ('Mozilla/4.0') so Google returns direct static .ttf URLs.
    Safe to call repeatedly; skips already-downloaded files.
    """
    os.makedirs(dest_dir, exist_ok=True)
    downloaded: Dict[str, str] = {}
    headers = {"User-Agent": "Mozilla/4.0 (compatible; MSIE 6.0; Windows NT 5.1)"}
    for key, spec in GOOGLE_FONTS_CATALOG.items():
        out_path = os.path.join(dest_dir, f"{key}.ttf")
        if os.path.exists(out_path) and os.path.getsize(out_path) > 4096:
            downloaded[key] = out_path
            continue
        fam = spec["family"].replace(" ", "+")
        wght = spec.get("wght", 700)
        ital = spec.get("ital", 0)
        if ital:
            css_url = f"https://fonts.googleapis.com/css2?family={fam}:ital,wght@1,{wght}"
        else:
            css_url = f"https://fonts.googleapis.com/css2?family={fam}:wght@{wght}"
        try:
            req = urllib.request.Request(css_url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as resp:
                css_text = resp.read().decode("utf-8", errors="ignore")
            urls = re.findall(r"url\((https://[^)]+\.ttf)\)", css_text)
            if not urls:
                urls = re.findall(r"url\((https://[^)]+)\)", css_text)
            if urls:
                font_req = urllib.request.Request(urls[-1], headers=headers)
                with urllib.request.urlopen(font_req, timeout=15) as fresp:
                    data = fresp.read()
                with open(out_path, "wb") as f:
                    f.write(data)
                downloaded[key] = out_path
                if verbose:
                    print(f"[FontManager] Downloaded {key} -> {out_path}")
        except Exception as exc:
            if verbose:
                print(f"[FontManager] Skipped {key} ({exc})")
    return downloaded


class FontManager:
    """Resolves Google Fonts or system fallbacks and caches PIL FreeTypeFont instances."""

    def __init__(self, font_dir: str = FONT_DIR) -> None:
        self.font_dir = font_dir
        self._cache: Dict[Tuple[str, int], ImageFont.ImageFont] = {}
        self._path_cache: Dict[str, Optional[str]] = {}

    def resolve_path(self, role_or_name: str) -> Optional[str]:
        if role_or_name in self._path_cache:
            return self._path_cache[role_or_name]

        # Direct downloaded font key match
        direct = os.path.join(self.font_dir, f"{role_or_name}.ttf")
        if os.path.exists(direct) and os.path.getsize(direct) > 2048:
            self._path_cache[role_or_name] = direct
            return direct

        # Role lookup in downloaded Google Fonts
        for key in ROLE_DEFAULTS.get(role_or_name, []):
            cand = os.path.join(self.font_dir, f"{key}.ttf")
            if os.path.exists(cand) and os.path.getsize(cand) > 2048:
                self._path_cache[role_or_name] = cand
                return cand

        # System fallbacks
        for p in SYSTEM_FALLBACKS.get(role_or_name, []) + SYSTEM_FALLBACKS["ui_bold"]:
            if os.path.exists(p):
                self._path_cache[role_or_name] = p
                return p

        self._path_cache[role_or_name] = None
        return None

    def get_font(self, role: str = "ui_bold", size: int = 20) -> ImageFont.ImageFont:
        sz = max(8, int(round(size)))
        key = (role, sz)
        if key in self._cache:
            return self._cache[key]
        path = self.resolve_path(role)
        if path:
            try:
                fnt = ImageFont.truetype(path, sz)
                self._cache[key] = fnt
                return fnt
            except Exception:
                pass
        fnt = ImageFont.load_default()
        self._cache[key] = fnt
        return fnt

    def measure(self, text: str, role: str = "ui_bold", size: int = 20) -> Tuple[int, int]:
        if not text:
            return (0, 0)
        fnt = self.get_font(role, size)
        try:
            x0, y0, x1, y1 = fnt.getbbox(text)
            return max(1, int(x1 - x0)), max(1, int(y1 - y0))
        except Exception:
            return (max(1, len(text) * int(size * 0.6)), max(1, int(size)))


FONTS = FontManager()


def _composite_rgba_roi(
    canvas: np.ndarray, rgba: np.ndarray, x1: int, y1: int
) -> None:
    """Alpha-composite an RGBA uint8 patch onto BGR or BGRA canvas at (x1, y1)."""
    ch, cw = canvas.shape[:2]
    ph, pw = rgba.shape[:2]
    x2, y2 = x1 + cw, y1 + ch  # unused, clip accurately:
    cx1 = max(0, x1)
    cy1 = max(0, y1)
    cx2 = min(cw, x1 + pw)
    cy2 = min(ch, y1 + ph)
    if cx1 >= cx2 or cy1 >= cy2:
        return
    px1 = cx1 - x1
    py1 = cy1 - y1
    px2 = px1 + (cx2 - cx1)
    py2 = py1 + (cy2 - cy1)

    patch = rgba[py1:py2, px1:px2]
    alpha = patch[:, :, 3:4].astype(np.float32) / 255.0
    rgb_to_bgr = patch[:, :, :3][:, :, ::-1].astype(np.float32)

    if canvas.shape[2] == 4:
        dst = canvas[cy1:cy2, cx1:cx2].astype(np.float32)
        dst_a = dst[:, :, 3:4] / 255.0
        out_a = alpha + dst_a * (1.0 - alpha)
        safe_a = np.maximum(out_a, 1e-5)
        out_rgb = (rgb_to_bgr * alpha + dst[:, :, :3] * dst_a * (1.0 - alpha)) / safe_a
        canvas[cy1:cy2, cx1:cx2, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
        canvas[cy1:cy2, cx1:cx2, 3:4] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)
    else:
        dst = canvas[cy1:cy2, cx1:cx2].astype(np.float32)
        out = rgb_to_bgr * alpha + dst * (1.0 - alpha)
        canvas[cy1:cy2, cx1:cx2] = np.clip(out, 0, 255).astype(np.uint8)


def draw_text(
    canvas: np.ndarray,
    text: str,
    pos: Tuple[int, int],
    role: str = "ui_bold",
    size: int = 20,
    color_bgr: Tuple[int, int, int] = (23, 25, 28),
    anchor: str = "tl",
    shadow_bgr: Optional[Tuple[int, int, int]] = None,
    shadow_offset: Tuple[int, int] = (2, 2),
) -> Tuple[int, int]:
    """
    Crisp PIL anti-aliased text rendered onto an OpenCV BGR or BGRA canvas.
    anchor: vertical ('t'|'c'|'b') + horizontal ('l'|'c'|'r'), e.g. 'tl', 'cc', 'cr'.
    Returns (width, height) of rendered text.
    """
    if not text or canvas is None or canvas.size == 0:
        return (0, 0)
    fnt = FONTS.get_font(role, size)
    try:
        bx0, by0, bx1, by1 = fnt.getbbox(text)
    except Exception:
        bx0, by0, bx1, by1 = (0, 0, len(text) * size // 2, size)
    tw = max(1, int(bx1 - bx0))
    th = max(1, int(by1 - by0))

    px, py = int(round(pos[0])), int(round(pos[1]))
    va = anchor[0] if len(anchor) >= 1 else "t"
    ha = anchor[1] if len(anchor) >= 2 else "l"

    if ha == "l":
        tx = px
    elif ha == "c":
        tx = px - tw // 2
    else:
        tx = px - tw

    if va == "t":
        ty = py
    elif va == "c":
        ty = py - th // 2
    else:
        ty = py - th

    pad = 4 + (max(abs(shadow_offset[0]), abs(shadow_offset[1])) if shadow_bgr else 0)
    pw = tw + pad * 2
    ph = th + pad * 2

    img = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    drw = ImageDraw.Draw(img)
    ox = pad - bx0
    oy = pad - by0

    if shadow_bgr is not None:
        sr, sg, sb = int(shadow_bgr[2]), int(shadow_bgr[1]), int(shadow_bgr[0])
        drw.text((ox + shadow_offset[0], oy + shadow_offset[1]), text, font=fnt, fill=(sr, sg, sb, 180))

    r, g, b = int(color_bgr[2]), int(color_bgr[1]), int(color_bgr[0])
    drw.text((ox, oy), text, font=fnt, fill=(r, g, b, 255))

    _composite_rgba_roi(canvas, np.asarray(img, dtype=np.uint8), tx - pad, ty - pad)
    return (tw, th)


def draw_chord_symbol(
    canvas: np.ndarray,
    chord_name: str,
    pos: Tuple[int, int],
    size: int = 44,
    color_bgr: Tuple[int, int, int] = (23, 25, 28),
    anchor: str = "tl",
) -> Tuple[int, int]:
    """
    Editorial chord symbol renderer with raised superscript extensions ('maj9', '7sus4', 'm11')
    and optional slash bass ('Fmaj9/C').
    """
    m = re.match(r"^([A-G][#b♯♭]?)(.*)$", chord_name.strip())
    if not m:
        return draw_text(canvas, chord_name, pos, role="display", size=size, color_bgr=color_bgr, anchor=anchor)

    root_part = m.group(1)
    rest = m.group(2)
    slash_part = ""
    if "/" in rest:
        idx = rest.index("/")
        slash_part = rest[idx:]
        ext_part = rest[:idx]
    else:
        ext_part = rest

    rw, rh = FONTS.measure(root_part, "display", size)
    ew, _ = FONTS.measure(ext_part, "ui_bold", max(12, int(size * 0.56))) if ext_part else (0, 0)
    sw, _ = FONTS.measure(slash_part, "headline", max(14, int(size * 0.72))) if slash_part else (0, 0)
    total_w = rw + (ew + 2 if ext_part else 0) + (sw + 2 if slash_part else 0)

    px, py = int(pos[0]), int(pos[1])
    va = anchor[0] if len(anchor) >= 1 else "t"
    ha = anchor[1] if len(anchor) >= 2 else "l"
    sx = px if ha == "l" else (px - total_w // 2 if ha == "c" else px - total_w)
    sy = py if va == "t" else (py - rh // 2 if va == "c" else py - rh)

    draw_text(canvas, root_part, (sx, sy), role="display", size=size, color_bgr=color_bgr, anchor="tl")
    cur_x = sx + rw + 2
    if ext_part:
        draw_text(canvas, ext_part, (cur_x, sy + int(size * 0.04)), role="ui_bold", size=max(12, int(size * 0.56)), color_bgr=color_bgr, anchor="tl")
        cur_x += ew + 2
    if slash_part:
        draw_text(canvas, slash_part, (cur_x, sy + int(size * 0.16)), role="headline", size=max(14, int(size * 0.72)), color_bgr=PALETTE["graphite"], anchor="tl")
    return (total_w, rh)


# ==============================================================================
# 3. EASINGS & BEAT-LOCKED ANIMATION PHYSICS
# ==============================================================================

def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def ease_out_cubic(t: float) -> float:
    u = clamp01(t)
    return 1.0 - (1.0 - u) ** 3


def ease_in_out_cubic(t: float) -> float:
    u = clamp01(t)
    return 4.0 * u * u * u if u < 0.5 else 1.0 - ((-2.0 * u + 2.0) ** 3) / 2.0


def ease_out_back(t: float, s: float = 1.70158) -> float:
    u = clamp01(t) - 1.0
    return 1.0 + (s + 1.0) * (u ** 3) + s * (u ** 2)


def ease_out_elastic(t: float) -> float:
    u = clamp01(t)
    if u == 0.0 or u == 1.0:
        return u
    return (2.0 ** (-10.0 * u)) * math.sin((u * 10.0 - 0.75) * (2.0 * math.pi / 3.0)) + 1.0


def stagger(time_s: float, idx: int, delay: float = 0.06, duration: float = 0.38) -> float:
    return clamp01((time_s - idx * delay) / max(1e-4, duration))


def beat_pulse(time_s: float, bpm: float = 120.0, decay: float = 6.0) -> float:
    beat_len = 60.0 / max(1.0, float(bpm))
    phase = (time_s % beat_len) / beat_len
    return math.exp(-decay * phase)


def impact_decay(dt: float, tau: float = 0.28) -> float:
    if dt < 0.0:
        return 0.0
    return math.exp(-dt / max(1e-4, tau))


# ==============================================================================
# 4. VECTOR PRIMITIVES & SUPERSAMPLED MUSICAL CLEFS (BGR & BGRA SAFE)
# ==============================================================================

def _blend_overlay(
    canvas: np.ndarray, overlay: np.ndarray, box: Tuple[int, int, int, int], alpha: float
) -> None:
    x1, y1, x2, y2 = box
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(canvas.shape[1], x2)
    y2 = min(canvas.shape[0], y2)
    if x1 >= x2 or y1 >= y2:
        return
    a = clamp01(alpha)
    if a >= 0.999:
        canvas[y1:y2, x1:x2] = overlay[y1:y2, x1:x2]
    else:
        dst = canvas[y1:y2, x1:x2].astype(np.float32)
        src = overlay[y1:y2, x1:x2].astype(np.float32)
        canvas[y1:y2, x1:x2] = np.clip(src * a + dst * (1.0 - a), 0, 255).astype(np.uint8)


def _color_for_canvas(
    canvas: np.ndarray, bgr: Tuple[int, int, int], alpha: float = 1.0
) -> Tuple[int, ...]:
    if canvas.shape[2] == 4:
        return (int(bgr[0]), int(bgr[1]), int(bgr[2]), int(round(clamp01(alpha) * 255)))
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))


def draw_rounded_rect(
    canvas: np.ndarray,
    box: Tuple[int, int, int, int],
    radius: int = 16,
    fill_bgr: Optional[Tuple[int, int, int]] = None,
    fill_alpha: float = 1.0,
    border_bgr: Optional[Tuple[int, int, int]] = None,
    border_width: int = 2,
    specular_lip: bool = False,
) -> None:
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    if x2 <= x1 or y2 <= y1:
        return
    r = max(0, min(int(radius), (x2 - x1) // 2, (y2 - y1) // 2))

    def _fill_rr(img: np.ndarray, col: Tuple[int, ...]) -> None:
        if r <= 1:
            cv2.rectangle(img, (x1, y1), (x2, y2), col, -1)
            return
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), col, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), col, -1)
        for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
            cv2.circle(img, (cx, cy), r, col, -1, cv2.LINE_AA)

    if fill_bgr is not None and fill_alpha > 0.0:
        if fill_alpha >= 0.999:
            _fill_rr(canvas, _color_for_canvas(canvas, fill_bgr, 1.0))
        else:
            pad = 2
            bx1, by1 = max(0, x1 - pad), max(0, y1 - pad)
            bx2, by2 = min(canvas.shape[1], x2 + pad), min(canvas.shape[0], y2 + pad)
            if bx1 < bx2 and by1 < by2:
                roi = canvas[by1:by2, bx1:bx2].copy()
                # Shift coords into ROI
                lx1, ly1, lx2, ly2 = x1 - bx1, y1 - by1, x2 - bx1, y2 - by1
                col = _color_for_canvas(canvas, fill_bgr, 1.0)
                if r <= 1:
                    cv2.rectangle(roi, (lx1, ly1), (lx2, ly2), col, -1)
                else:
                    cv2.rectangle(roi, (lx1 + r, ly1), (lx2 - r, ly2), col, -1)
                    cv2.rectangle(roi, (lx1, ly1 + r), (lx2, ly2 - r), col, -1)
                    for cx, cy in ((lx1 + r, ly1 + r), (lx2 - r, ly1 + r), (lx1 + r, ly2 - r), (lx2 - r, ly2 - r)):
                        cv2.circle(roi, (cx, cy), r, col, -1, cv2.LINE_AA)
                if canvas.shape[2] == 4:
                    a = clamp01(fill_alpha)
                    dst = canvas[by1:by2, bx1:bx2].astype(np.float32)
                    src = roi.astype(np.float32)
                    # Blend only inside mask
                    mask = (src[:, :, 3:4] > 0) | (dst[:, :, 3:4] >= 0)
                    _ = mask
                    canvas[by1:by2, bx1:bx2, :3] = np.clip(src[:, :, :3] * a + dst[:, :, :3] * (1.0 - a), 0, 255).astype(np.uint8)
                    canvas[by1:by2, bx1:bx2, 3:4] = np.maximum(dst[:, :, 3:4], src[:, :, 3:4] * a).astype(np.uint8)
                else:
                    a = clamp01(fill_alpha)
                    dst = canvas[by1:by2, bx1:bx2].astype(np.float32)
                    src = roi.astype(np.float32)
                    canvas[by1:by2, bx1:bx2] = np.clip(src * a + dst * (1.0 - a), 0, 255).astype(np.uint8)

    if specular_lip and (x2 - x1) > r * 2 + 12 and (y2 - y1) > 10:
        lip_col = _color_for_canvas(canvas, lighten(fill_bgr or PALETTE["chalk"], 0.72), 0.75)
        cv2.line(canvas, (x1 + r + 4, y1 + 2), (x2 - r - 4, y1 + 2), lip_col, 2, cv2.LINE_AA)

    if border_bgr is not None and border_width > 0:
        bcol = _color_for_canvas(canvas, border_bgr, 1.0)
        bw = int(border_width)
        if r <= 1:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), bcol, bw, cv2.LINE_AA)
        else:
            cv2.line(canvas, (x1 + r, y1), (x2 - r, y1), bcol, bw, cv2.LINE_AA)
            cv2.line(canvas, (x1 + r, y2), (x2 - r, y2), bcol, bw, cv2.LINE_AA)
            cv2.line(canvas, (x1, y1 + r), (x1, y2 - r), bcol, bw, cv2.LINE_AA)
            cv2.line(canvas, (x2, y1 + r), (x2, y2 - r), bcol, bw, cv2.LINE_AA)
            cv2.ellipse(canvas, (x1 + r, y1 + r), (r, r), 0, 180, 270, bcol, bw, cv2.LINE_AA)
            cv2.ellipse(canvas, (x2 - r, y1 + r), (r, r), 0, 270, 360, bcol, bw, cv2.LINE_AA)
            cv2.ellipse(canvas, (x2 - r, y2 - r), (r, r), 0, 0, 90, bcol, bw, cv2.LINE_AA)
            cv2.ellipse(canvas, (x1 + r, y2 - r), (r, r), 0, 90, 180, bcol, bw, cv2.LINE_AA)


def draw_pill(
    canvas: np.ndarray,
    box: Tuple[int, int, int, int],
    fill_bgr: Optional[Tuple[int, int, int]] = None,
    border_bgr: Optional[Tuple[int, int, int]] = None,
    border_width: int = 0,
    fill_alpha: float = 1.0,
) -> None:
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    r = max(1, min(x2 - x1, y2 - y1) // 2)
    draw_rounded_rect(
        canvas, (x1, y1, x2, y2), radius=r,
        fill_bgr=fill_bgr, fill_alpha=fill_alpha,
        border_bgr=border_bgr, border_width=border_width,
    )


def draw_tactile_card(
    canvas: np.ndarray,
    box: Tuple[int, int, int, int],
    fill_bgr: Optional[Tuple[int, int, int]] = None,
    accent_bgr: Optional[Tuple[int, int, int]] = None,
    radius: int = 22,
    hard_offset_shadow: bool = True,
    shadow_offset: Tuple[int, int] = (6, 6),
) -> None:
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    fill = fill_bgr if fill_bgr is not None else PALETTE["chalk"]
    sx, sy = shadow_offset
    if hard_offset_shadow:
        if canvas.shape[2] == 4:
            draw_rounded_rect(
                canvas, (x1 + sx, y1 + sy, x2 + sx, y2 + sy),
                radius=radius, fill_bgr=PALETTE["ink"], fill_alpha=0.20,
            )
        else:
            draw_rounded_rect(
                canvas, (x1 + sx, y1 + sy, x2 + sx, y2 + sy),
                radius=radius, fill_bgr=PALETTE["warm_sand"], fill_alpha=0.92,
            )
    draw_rounded_rect(
        canvas, (x1, y1, x2, y2), radius=radius,
        fill_bgr=fill, border_bgr=PALETTE["ink"], border_width=2, specular_lip=True,
    )
    if accent_bgr is not None:
        bar_w = 8
        draw_rounded_rect(
            canvas, (x1 + 10, y1 + 16, x1 + 10 + bar_w, y2 - 16),
            radius=4, fill_bgr=accent_bgr,
        )


def draw_washi_tape(
    canvas: np.ndarray,
    center: Tuple[int, int],
    width: int = 120,
    height: int = 26,
    angle_deg: float = -4.0,
    color_bgr: Optional[Tuple[int, int, int]] = None,
) -> None:
    col = color_bgr if color_bgr is not None else PALETTE["marigold"]
    cx, cy = int(center[0]), int(center[1])
    hw, hh = width / 2.0, height / 2.0
    ang = math.radians(angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)

    pts: List[List[int]] = []
    # Top edge
    pts.append([-hw, -hh])
    pts.append([hw, -hh])
    # Right serrated edge
    teeth = 4
    for i in range(teeth + 1):
        u = i / teeth
        yy = -hh + u * height
        xx = hw + (4.0 if i % 2 == 0 else -2.0)
        pts.append([xx, yy])
    pts.append([hw, hh])
    pts.append([-hw, hh])
    # Left serrated edge
    for i in range(teeth, -1, -1):
        u = i / teeth
        yy = -hh + u * height
        xx = -hw + (-4.0 if i % 2 == 0 else 2.0)
        pts.append([xx, yy])

    rot = np.array(
        [[int(round(cx + x * ca - y * sa)), int(round(cy + x * sa + y * ca))] for x, y in pts],
        dtype=np.int32,
    )
    x1, y1 = max(0, int(rot[:, 0].min()) - 4), max(0, int(rot[:, 1].min()) - 4)
    x2, y2 = min(canvas.shape[1], int(rot[:, 0].max()) + 4), min(canvas.shape[0], int(rot[:, 1].max()) + 4)
    if x1 >= x2 or y1 >= y2:
        return
    roi = canvas[y1:y2, x1:x2].copy()
    local_pts = rot - np.array([[x1, y1]], dtype=np.int32)
    cv2.fillPoly(roi, [local_pts], _color_for_canvas(canvas, col, 1.0), cv2.LINE_AA)
    cv2.polylines(roi, [local_pts], True, _color_for_canvas(canvas, darken(col, 0.25), 1.0), 1, cv2.LINE_AA)
    _blend_overlay(canvas, np.pad(roi, ((y1, canvas.shape[0] - y2), (x1, canvas.shape[1] - x2), (0, 0))) if False else canvas, (0, 0, 0, 0), 0.0)
    # Direct ROI alpha blend
    a = 0.72
    dst = canvas[y1:y2, x1:x2].astype(np.float32)
    src = roi.astype(np.float32)
    if canvas.shape[2] == 4:
        canvas[y1:y2, x1:x2, :3] = np.clip(src[:, :, :3] * a + dst[:, :, :3] * (1.0 - a), 0, 255).astype(np.uint8)
        canvas[y1:y2, x1:x2, 3:4] = np.maximum(dst[:, :, 3:4], src[:, :, 3:4] * a).astype(np.uint8)
    else:
        canvas[y1:y2, x1:x2] = np.clip(src * a + dst * (1.0 - a), 0, 255).astype(np.uint8)


def draw_matisse_blob(
    canvas: np.ndarray,
    center: Tuple[int, int],
    rx: int,
    ry: int,
    color_bgr: Tuple[int, int, int],
    alpha: float = 0.65,
    seed: int = 1,
    phase: float = 0.0,
) -> None:
    cx, cy = int(center[0]), int(center[1])
    n_pts = 28
    pts = []
    for i in range(n_pts):
        ang = (2.0 * math.pi * i) / n_pts
        wobble = (
            1.0
            + 0.14 * math.sin(3 * ang + seed * 1.7 + phase)
            + 0.08 * math.cos(5 * ang - seed * 0.9 - phase * 0.6)
        )
        pts.append([int(round(cx + math.cos(ang) * rx * wobble)), int(round(cy + math.sin(ang) * ry * wobble))])
    poly = np.array(pts, dtype=np.int32)
    x1, y1 = max(0, int(poly[:, 0].min()) - 2), max(0, int(poly[:, 1].min()) - 2)
    x2, y2 = min(canvas.shape[1], int(poly[:, 0].max()) + 2), min(canvas.shape[0], int(poly[:, 1].max()) + 2)
    if x1 >= x2 or y1 >= y2:
        return
    roi = canvas[y1:y2, x1:x2].copy()
    local_poly = poly - np.array([[x1, y1]], dtype=np.int32)
    cv2.fillPoly(roi, [local_poly], _color_for_canvas(canvas, color_bgr, 1.0), cv2.LINE_AA)
    a = clamp01(alpha)
    dst = canvas[y1:y2, x1:x2].astype(np.float32)
    src = roi.astype(np.float32)
    if canvas.shape[2] == 4:
        canvas[y1:y2, x1:x2, :3] = np.clip(src[:, :, :3] * a + dst[:, :, :3] * (1.0 - a), 0, 255).astype(np.uint8)
        canvas[y1:y2, x1:x2, 3:4] = np.maximum(dst[:, :, 3:4], src[:, :, 3:4] * a).astype(np.uint8)
    else:
        canvas[y1:y2, x1:x2] = np.clip(src * a + dst * (1.0 - a), 0, 255).astype(np.uint8)


def draw_curved_arrow(
    canvas: np.ndarray,
    p_start: Tuple[int, int],
    p_end: Tuple[int, int],
    color_bgr: Tuple[int, int, int],
    thickness: int = 3,
    ctrl: Optional[Tuple[int, int]] = None,
    head_len: int = 13,
) -> None:
    p0 = np.array([float(p_start[0]), float(p_start[1])])
    p2 = np.array([float(p_end[0]), float(p_end[1])])
    if ctrl is None:
        mid = 0.5 * (p0 + p2)
        diff = p2 - p0
        perp = np.array([-diff[1], diff[0]])
        norm = np.linalg.norm(perp) + 1e-5
        p1 = mid + (perp / norm) * min(65.0, 0.25 * np.linalg.norm(diff))
    else:
        p1 = np.array([float(ctrl[0]), float(ctrl[1])])

    pts = []
    for i in range(25):
        t = i / 24.0
        pt = ((1 - t) ** 2) * p0 + 2 * (1 - t) * t * p1 + (t ** 2) * p2
        pts.append([int(round(pt[0])), int(round(pt[1]))])
    col = _color_for_canvas(canvas, color_bgr, 1.0)
    cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, col, int(thickness), cv2.LINE_AA)

    tang = p2 - p1
    if np.linalg.norm(tang) < 1e-3:
        tang = p2 - p0
    ang = math.atan2(tang[1], tang[0])
    a1 = ang + math.radians(150)
    a2 = ang - math.radians(150)
    h1 = (int(round(p2[0] + head_len * math.cos(a1))), int(round(p2[1] + head_len * math.sin(a1))))
    h2 = (int(round(p2[0] + head_len * math.cos(a2))), int(round(p2[1] + head_len * math.sin(a2))))
    cv2.fillPoly(
        canvas,
        [np.array([[int(round(p2[0])), int(round(p2[1]))], h1, h2], dtype=np.int32)],
        col,
        cv2.LINE_AA,
    )


def draw_treble_clef(
    canvas: np.ndarray, center: Tuple[int, int], height: int, color_bgr: Tuple[int, int, int]
) -> None:
    """2x supersampled vector Treble (G) Clef."""
    cx, cy = int(center[0]), int(center[1])
    h = max(24, int(height))
    col = _color_for_canvas(canvas, color_bgr, 1.0)
    thick = max(2, int(round(h * 0.055)))

    # Vertical spine with bottom curl
    top_y = cy - int(h * 0.46)
    bot_y = cy + int(h * 0.44)
    cv2.line(canvas, (cx + int(h * 0.02), top_y), (cx - int(h * 0.03), bot_y - int(h * 0.06)), col, thick, cv2.LINE_AA)
    cv2.circle(canvas, (cx - int(h * 0.08), bot_y - int(h * 0.06)), max(2, int(h * 0.055)), col, -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (cx - int(h * 0.05), bot_y - int(h * 0.07)), (int(h * 0.07), int(h * 0.07)), 0, 0, 180, col, thick, cv2.LINE_AA)

    # Top teardrop loop
    cv2.ellipse(canvas, (cx + int(h * 0.05), cy - int(h * 0.30)), (int(h * 0.08), int(h * 0.16)), 12, -90, 130, col, thick, cv2.LINE_AA)
    # Lower belly spiral around G4 line
    cv2.ellipse(canvas, (cx + int(h * 0.02), cy + int(h * 0.10)), (int(h * 0.16), int(h * 0.15)), 0, 120, 415, col, thick, cv2.LINE_AA)
    cv2.ellipse(canvas, (cx + int(h * 0.03), cy + int(h * 0.11)), (int(h * 0.08), int(h * 0.08)), 0, -20, 220, col, thick, cv2.LINE_AA)


def draw_bass_clef(
    canvas: np.ndarray, center: Tuple[int, int], height: int, color_bgr: Tuple[int, int, int]
) -> None:
    """Crisp vector Bass (F) Clef with twin F3 dots."""
    cx, cy = int(center[0]), int(center[1])
    h = max(20, int(height))
    col = _color_for_canvas(canvas, color_bgr, 1.0)
    thick = max(2, int(round(h * 0.08)))
    cv2.circle(canvas, (cx - int(h * 0.16), cy - int(h * 0.12)), max(3, int(h * 0.09)), col, -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (cx - int(h * 0.02), cy - int(h * 0.02)), (int(h * 0.22), int(h * 0.28)), 0, -145, 75, col, thick, cv2.LINE_AA)
    dot_r = max(2, int(h * 0.065))
    cv2.circle(canvas, (cx + int(h * 0.30), cy - int(h * 0.14)), dot_r, col, -1, cv2.LINE_AA)
    cv2.circle(canvas, (cx + int(h * 0.30), cy + int(h * 0.06)), dot_r, col, -1, cv2.LINE_AA)


def draw_drum_clef(
    canvas: np.ndarray, center: Tuple[int, int], height: int, color_bgr: Tuple[int, int, int]
) -> None:
    """Twin-bar neutral percussion clef."""
    cx, cy = int(center[0]), int(center[1])
    hh = max(8, int(height * 0.26))
    bw = max(4, int(height * 0.11))
    gap = max(4, int(height * 0.10))
    col = _color_for_canvas(canvas, color_bgr, 1.0)
    cv2.rectangle(canvas, (cx - gap // 2 - bw, cy - hh), (cx - gap // 2, cy + hh), col, -1)
    cv2.rectangle(canvas, (cx + gap // 2, cy - hh), (cx + gap // 2 + bw, cy + hh), col, -1)


def _draw_vector_check(
    canvas: np.ndarray, center: Tuple[int, int], size: int, color_bgr: Tuple[int, int, int], thickness: int = 4
) -> None:
    cx, cy = int(center[0]), int(center[1])
    s = max(6, int(size))
    pts = np.array(
        [
            [cx - int(s * 0.45), cy + int(s * 0.05)],
            [cx - int(s * 0.12), cy + int(s * 0.38)],
            [cx + int(s * 0.48), cy - int(s * 0.35)],
        ],
        dtype=np.int32,
    )
    cv2.polylines(canvas, [pts], False, _color_for_canvas(canvas, color_bgr, 1.0), int(thickness), cv2.LINE_AA)


def _draw_vector_x(
    canvas: np.ndarray, center: Tuple[int, int], r: int, color_bgr: Tuple[int, int, int], thickness: int = 2
) -> None:
    cx, cy = int(center[0]), int(center[1])
    d = max(3, int(r))
    col = _color_for_canvas(canvas, color_bgr, 1.0)
    cv2.line(canvas, (cx - d, cy - d), (cx + d, cy + d), col, int(thickness), cv2.LINE_AA)
    cv2.line(canvas, (cx - d, cy + d), (cx + d, cy - d), col, int(thickness), cv2.LINE_AA)


def _draw_strum_arrow(
    canvas: np.ndarray, center: Tuple[int, int], direction: str, size: int, color_bgr: Tuple[int, int, int]
) -> None:
    """Crisp vector ↓ / ↑ / × glyph immune to missing-font tofu boxes."""
    cx, cy = int(center[0]), int(center[1])
    s = max(6, int(size))
    col = _color_for_canvas(canvas, color_bgr, 1.0)
    if direction == "×":
        _draw_vector_x(canvas, (cx, cy), int(s * 0.48), color_bgr, thickness=max(2, s // 5))
        return
    up = direction == "↑"
    y_top, y_bot = cy - int(s * 0.60), cy + int(s * 0.60)
    cv2.line(canvas, (cx, y_top), (cx, y_bot), col, max(2, s // 5), cv2.LINE_AA)
    tip_y = y_top if up else y_bot
    wing_y = y_top + int(s * 0.42) if up else y_bot - int(s * 0.42)
    wing_w = int(s * 0.42)
    cv2.polylines(
        canvas,
        [np.array([[cx - wing_w, wing_y], [cx, tip_y], [cx + wing_w, wing_y]], dtype=np.int32)],
        False,
        col,
        max(2, s // 5),
        cv2.LINE_AA,
    )


# ==============================================================================
# 5. 5 ANIMATED PAPER & GOUACHE BACKGROUNDS (WITH CACHING)
# ==============================================================================

_BG_BASE_CACHE: Dict[Tuple[int, int, str], np.ndarray] = {}


def _build_static_paper_base(width: int, height: int, style: str) -> np.ndarray:
    rng = np.random.default_rng(42)
    if style == "dot_notebook":
        base = np.full((height, width, 3), PALETTE["cream"], dtype=np.uint8)
        step = 36
        for y in range(step // 2, height, step):
            for x in range(step // 2, width, step):
                cv2.circle(base, (x, y), 1, PALETTE["silver_line"], -1)
        # Coral vertical margin rule
        mx = int(width * 0.055)
        cv2.line(base, (mx, 0), (mx, height), lighten(PALETTE["coral"], 0.45), 2)
        # Spiral notebook binder holes on left edge
        for hy in range(60, height - 40, 88):
            cv2.circle(base, (22, hy), 9, PALETTE["warm_sand"], -1, cv2.LINE_AA)
            cv2.circle(base, (22, hy), 9, PALETTE["silver_line"], 1, cv2.LINE_AA)

    elif style == "music_manuscript":
        base = np.full((height, width, 3), PALETTE["alabaster"], dtype=np.uint8)
        staff_gap = 12
        for sy in range(70, height - 70, 150):
            for ln in range(5):
                yy = sy + ln * staff_gap
                cv2.line(base, (36, yy), (width - 36, yy), PALETTE["warm_sand"], 1)

    elif style == "drafting_grid":
        base = np.full((height, width, 3), PALETTE["chalk"], dtype=np.uint8)
        minor = 28
        major = minor * 4
        for x in range(0, width, minor):
            col = PALETTE["silver_line"] if (x % major == 0) else PALETTE["alabaster"]
            cv2.line(base, (x, 0), (x, height), col, 1)
        for y in range(0, height, minor):
            col = PALETTE["silver_line"] if (y % major == 0) else PALETTE["alabaster"]
            cv2.line(base, (0, y), (width, y), col, 1)

    elif style == "matisse_gouache":
        base = np.full((height, width, 3), PALETTE["cream"], dtype=np.uint8)

    elif style == "cork_desk":
        base = np.full((height, width, 3), lighten(PALETTE["warm_sand"], 0.15), dtype=np.uint8)
        speck = rng.integers(-10, 11, size=(height, width, 1), dtype=np.int16)
        base = np.clip(base.astype(np.int16) + speck, 0, 255).astype(np.uint8)
        draw_rounded_rect(base, (18, 18, width - 18, height - 18), radius=28, border_bgr=PALETTE["silver_line"], border_width=3)
    else:
        base = np.full((height, width, 3), PALETTE["cream"], dtype=np.uint8)

    # Subtle cellulose paper grain
    grain = rng.integers(-4, 5, size=(height, width, 1), dtype=np.int16)
    return np.clip(base.astype(np.int16) + grain, 0, 255).astype(np.uint8)


def render_background(
    width: int,
    height: int,
    style: str = "dot_notebook",
    time_s: float = 0.0,
    transparent: bool = False,
) -> np.ndarray:
    if transparent:
        return np.zeros((height, width, 4), dtype=np.uint8)

    key = (width, height, style)
    if key not in _BG_BASE_CACHE:
        _BG_BASE_CACHE[key] = _build_static_paper_base(width, height, style)
    canvas = _BG_BASE_CACHE[key].copy()

    if style == "matisse_gouache":
        # Animated harmonic ribbon waves
        xs = np.linspace(0, width, 64)
        for idx, (amp, freq, col, y_frac) in enumerate([
            (32, 2.2, lighten(PALETTE["marigold"], 0.45), 0.22),
            (26, 1.8, lighten(PALETTE["cerulean"], 0.55), 0.54),
            (28, 2.5, lighten(PALETTE["coral"], 0.60),    0.82),
        ]):
            pts = np.array(
                [[int(x), int(height * y_frac + amp * math.sin(freq * (x / width) * 2 * math.pi + time_s * 0.7 + idx))] for x in xs],
                dtype=np.int32,
            )
            cv2.polylines(canvas, [pts], False, col, 28, cv2.LINE_AA)

    # Gentle animated Matisse corner paper-cutouts
    ph = time_s * 0.55
    draw_matisse_blob(canvas, (int(width * 0.96), int(height * 0.08)), 95, 75, lighten(PALETTE["sunburst"], 0.35), alpha=0.42, seed=1, phase=ph)
    draw_matisse_blob(canvas, (int(width * 0.03), int(height * 0.94)), 85, 65, lighten(PALETTE["cerulean"], 0.48), alpha=0.35, seed=3, phase=-ph * 0.8)
    return canvas


# ==============================================================================
# 6. KINETIC TYPOGRAPHY, CHORD HERO CARDS, STICKY NOTES & KARAOKE LYRICS
# ==============================================================================

class KineticTitleBanner:
    """Editorial animated title banner with tag pill, highlighter swipe, and Matisse backing blob."""

    def __init__(
        self,
        title: str,
        subtitle: str = "",
        tag: Optional[str] = None,
        accent_bgr: Optional[Tuple[int, int, int]] = None,
        highlight_bgr: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        self.title = title
        self.subtitle = subtitle
        self.tag = tag
        self.accent_bgr = accent_bgr if accent_bgr is not None else PALETTE["cobalt"]
        self.highlight_bgr = highlight_bgr if highlight_bgr is not None else PALETTE["sunburst"]

    def render(
        self, canvas: np.ndarray, pos: Tuple[int, int], time_s: float = 1.0, scale: float = 1.0
    ) -> None:
        x, y = int(pos[0]), int(pos[1])
        p_tag = ease_out_back(clamp01(time_s / 0.35))
        p_title = ease_out_cubic(clamp01((time_s - 0.08) / 0.40))
        p_hl = ease_out_cubic(clamp01((time_s - 0.20) / 0.45))

        t_sz = max(20, int(round(46 * scale)))
        s_sz = max(12, int(round(19 * scale)))
        tag_sz = max(11, int(round(14 * scale)))

        draw_matisse_blob(
            canvas, (x + int(36 * scale), y + int(40 * scale)),
            int(54 * scale * p_tag), int(34 * scale * p_tag),
            lighten(self.accent_bgr, 0.55), alpha=0.45, seed=7, phase=time_s * 0.6,
        )

        cur_y = y
        if self.tag:
            tw, _ = FONTS.measure(self.tag, "mono_bold", tag_sz)
            pw = int((tw + 28) * max(0.2, min(1.05, p_tag)))
            draw_pill(canvas, (x, cur_y, x + pw, cur_y + int(30 * scale)), fill_bgr=self.accent_bgr, border_bgr=PALETTE["ink"], border_width=2)
            if p_tag > 0.35:
                draw_text(canvas, self.tag, (x + 14, cur_y + int(15 * scale)), role="mono_bold", size=tag_sz, color_bgr=PALETTE["chalk"], anchor="cl")
            cur_y += int(38 * scale)

        # Marker highlighter swipe behind title
        tw_full, th_full = FONTS.measure(self.title, "display", t_sz)
        hl_w = int((tw_full + 18) * p_hl)
        if hl_w > 8:
            draw_rounded_rect(
                canvas,
                (x - 6, cur_y + int(th_full * 0.42), x - 6 + hl_w, cur_y + th_full + 6),
                radius=8,
                fill_bgr=self.highlight_bgr,
                fill_alpha=0.72,
            )

        y_off = int((1.0 - p_title) * 18)
        draw_text(canvas, self.title, (x, cur_y + y_off), role="display", size=t_sz, color_bgr=PALETTE["ink"], anchor="tl")
        cur_y += th_full + int(12 * scale)

        if self.subtitle:
            sw, _ = FONTS.measure(self.subtitle, "ui_bold", s_sz)
            draw_pill(
                canvas, (x, cur_y, x + sw + 28, cur_y + int(32 * scale)),
                fill_bgr=PALETTE["chalk"], border_bgr=PALETTE["silver_line"], border_width=2,
            )
            draw_text(canvas, self.subtitle, (x + 14, cur_y + int(16 * scale)), role="ui_bold", size=s_sz, color_bgr=PALETTE["charcoal"], anchor="cl")


class ChordHeroCard:
    """Floating Chord Anatomy Hero Card with superscript chord symbol + interval recipe pills."""

    def __init__(
        self,
        chord_name: str,
        intervals: List[Tuple[str, str]],
        roman: str = "",
        subtitle: str = "",
        accent_bgr: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        self.chord_name = chord_name
        self.intervals = intervals
        self.roman = roman
        self.subtitle = subtitle
        self.accent_bgr = accent_bgr if accent_bgr is not None else PALETTE["cobalt"]

    @staticmethod
    def _interval_color_from_label(lbl: str) -> Tuple[int, int, int]:
        mapping = {
            "R": "cobalt", "1": "cobalt", "b2": "magenta", "b9": "magenta", "2": "magenta", "9": "magenta",
            "b3": "violet", "3": "coral", "4": "cerulean", "11": "cerulean",
            "b5": "tangerine", "#11": "tangerine", "5": "marigold",
            "#5": "teal", "b13": "teal", "6": "teal", "13": "teal",
            "b7": "chartreuse", "7": "emerald", "maj7": "emerald",
        }
        return PALETTE[mapping.get(lbl.strip(), "cobalt")]

    def render(self, canvas: np.ndarray, box: Tuple[int, int, int, int], time_s: float = 1.0) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        draw_tactile_card(canvas, (x1, y1, x2, y2), fill_bgr=PALETTE["chalk"], accent_bgr=self.accent_bgr, radius=24, hard_offset_shadow=True)

        cw, ch = x2 - x1, y2 - y1
        sz = max(32, min(58, int(ch * 0.28)))
        draw_chord_symbol(canvas, self.chord_name, (x1 + 26, y1 + 18), size=sz, color_bgr=PALETTE["ink"], anchor="tl")

        if self.roman:
            rw, _ = FONTS.measure(self.roman, "editorial_serif", 20)
            draw_pill(
                canvas, (x2 - rw - 42, y1 + 20, x2 - 20, y1 + 54),
                fill_bgr=lighten(self.accent_bgr, 0.78), border_bgr=self.accent_bgr, border_width=2,
            )
            draw_text(canvas, self.roman, (x2 - 31 - rw // 2, y1 + 37), role="editorial_serif", size=20, color_bgr=darken(self.accent_bgr, 0.25), anchor="cc")

        if self.subtitle:
            draw_text(canvas, self.subtitle, (x1 + 26, y1 + 24 + sz + 6), role="ui_body", size=15, color_bgr=PALETTE["charcoal"], anchor="tl")

        # Staggered color-coded interval pills along bottom
        n = max(1, len(self.intervals))
        px1, px2 = x1 + 26, x2 - 20
        py2 = y2 - 18
        py1 = max(y1 + 24 + sz + 30, py2 - 58)
        gap = 8
        pill_w = max(42, (px2 - px1 - gap * (n - 1)) // n)

        for idx, (iv_lbl, note_lbl) in enumerate(self.intervals):
            pop = ease_out_back(stagger(time_s, idx, delay=0.05, duration=0.30))
            if pop <= 0.05:
                continue
            bx1 = px1 + idx * (pill_w + gap)
            bx2 = min(px2, bx1 + pill_w)
            col = self._interval_color_from_label(iv_lbl)
            h_cur = int((py2 - py1) * min(1.0, pop))
            cy_mid = (py1 + py2) // 2
            draw_rounded_rect(
                canvas, (bx1, cy_mid - h_cur // 2, bx2, cy_mid + h_cur // 2),
                radius=12, fill_bgr=lighten(col, 0.76), border_bgr=col, border_width=2, specular_lip=True,
            )
            if pop > 0.45:
                draw_text(canvas, iv_lbl, ((bx1 + bx2) // 2, cy_mid - 11), role="mono_bold", size=14, color_bgr=darken(col, 0.25), anchor="cc")
                draw_text(canvas, note_lbl, ((bx1 + bx2) // 2, cy_mid + 10), role="ui_bold", size=18, color_bgr=PALETTE["ink"], anchor="cc")


class StickyNoteAnnotation:
    """Warm Studio Sticky Note with serrated Washi Tape & curved Bezier pointer arrow."""

    def __init__(
        self,
        title: str,
        lines: List[str],
        pointer_target: Optional[Tuple[int, int]] = None,
        tape_bgr: Optional[Tuple[int, int, int]] = None,
        note_bgr: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        self.title = title
        self.lines = lines
        self.pointer_target = pointer_target
        self.tape_bgr = tape_bgr if tape_bgr is not None else PALETTE["coral"]
        self.note_bgr = note_bgr if note_bgr is not None else lighten(PALETTE["sunburst"], 0.48)

    def render(self, canvas: np.ndarray, box: Tuple[int, int, int, int], time_s: float = 1.0) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        draw_tactile_card(canvas, (x1, y1, x2, y2), fill_bgr=self.note_bgr, radius=16, hard_offset_shadow=True, shadow_offset=(5, 5))
        draw_washi_tape(canvas, ((x1 + x2) // 2, y1 + 2), width=110, height=22, angle_deg=-3.5, color_bgr=self.tape_bgr)

        draw_text(canvas, self.title, (x1 + 18, y1 + 22), role="marker", size=20, color_bgr=PALETTE["ink"], anchor="tl")
        for i, ln in enumerate(self.lines):
            draw_text(canvas, ln, (x1 + 18, y1 + 52 + i * 24), role="handwritten", size=20, color_bgr=PALETTE["charcoal"], anchor="tl")

        if self.pointer_target is not None:
            tx, ty = int(self.pointer_target[0]), int(self.pointer_target[1])
            sx = x1 if tx < x1 else (x2 if tx > x2 else (x1 + x2) // 2)
            sy = y2 if ty > y2 else (y1 if ty < y1 else (y1 + y2) // 2)
            p_arr = ease_out_cubic(clamp01((time_s - 0.15) / 0.45))
            ex = int(round(sx + (tx - sx) * p_arr))
            ey = int(round(sy + (ty - sy) * p_arr))
            if abs(ex - sx) + abs(ey - sy) > 10:
                draw_curved_arrow(canvas, (sx, sy), (ex, ey), color_bgr=PALETTE["coral"], thickness=3)


class BeatSyncedKaraokeLyrics:
    """Beat-synced lyric strip with pixel-split wipe highlight & chord badges above active words."""

    def __init__(
        self,
        words: List[Dict[str, Any]],
        title: str = "LYRICS & CHORD CUES",
        accent_bgr: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        self.words = words
        self.title = title
        self.accent_bgr = accent_bgr if accent_bgr is not None else PALETTE["magenta"]

    def render(self, canvas: np.ndarray, box: Tuple[int, int, int, int], time_s: float = 0.0) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        draw_tactile_card(canvas, (x1, y1, x2, y2), fill_bgr=PALETTE["chalk"], accent_bgr=self.accent_bgr, radius=22, hard_offset_shadow=True)
        draw_text(canvas, self.title, (x1 + 24, y1 + 18), role="mono_bold", size=14, color_bgr=PALETTE["graphite"], anchor="tl")

        n = max(1, len(self.words))
        wx1, wx2 = x1 + 28, x2 - 24
        word_cy = (y1 + y2) // 2 + 18

        # Measure widths to center line cleanly
        font_sz = 34 if (wx2 - wx1) > 700 else 26
        widths = [FONTS.measure(w["text"], "headline", font_sz)[0] + 28 for w in self.words]
        gap = 14
        total_w = sum(widths) + gap * max(0, n - 1)
        scale = min(1.0, (wx2 - wx1) / max(1, total_w))
        if scale < 0.99:
            font_sz = max(16, int(font_sz * scale))
            widths = [FONTS.measure(w["text"], "headline", font_sz)[0] + 22 for w in self.words]
            total_w = sum(widths) + gap * max(0, n - 1)

        cur_x = (wx1 + wx2) // 2 - total_w // 2
        pill_h = font_sz + 18
        for i, w in enumerate(self.words):
            ww = widths[i]
            px1, px2 = cur_x, cur_x + ww
            py1, py2 = word_cy - pill_h // 2, word_cy + pill_h // 2
            st, en = float(w.get("start", 0.0)), float(w.get("end", 1.0))
            is_past = time_s >= en
            is_cur = st <= time_s < en
            frac = clamp01((time_s - st) / max(0.05, en - st)) if is_cur else (1.0 if is_past else 0.0)

            # Base pill
            draw_rounded_rect(
                canvas, (px1, py1, px2, py2), radius=14,
                fill_bgr=lighten(PALETTE["cobalt"], 0.85) if is_past else PALETTE["alabaster"],
                border_bgr=self.accent_bgr if is_cur else PALETTE["silver_line"],
                border_width=3 if is_cur else 1,
            )
            # Pixel-split progress wipe inside active word
            if is_cur and frac > 0.02:
                wipe_x = int(px1 + ww * frac)
                draw_rounded_rect(canvas, (px1 + 2, py1 + 2, max(px1 + 6, wipe_x), py2 - 2), radius=12, fill_bgr=lighten(self.accent_bgr, 0.55))

            tcol = PALETTE["ink"] if (is_cur or is_past) else PALETTE["graphite"]
            draw_text(canvas, w["text"], ((px1 + px2) // 2, word_cy), role="headline", size=font_sz, color_bgr=tcol, anchor="cc")

            # Floating chord pill above word
            chord = w.get("chord")
            if chord:
                cw_txt, _ = FONTS.measure(chord, "mono_bold", 15)
                cpw = max(56, cw_txt + 20)
                cpx = (px1 + px2) // 2
                cpy1, cpy2 = py1 - 32, py1 - 6
                ccol = PALETTE["coral"] if is_cur else PALETTE["cobalt"]
                draw_pill(canvas, (cpx - cpw // 2, cpy1, cpx + cpw // 2, cpy2), fill_bgr=ccol, border_bgr=PALETTE["ink"], border_width=1)
                draw_text(canvas, chord, (cpx, (cpy1 + cpy2) // 2), role="mono_bold", size=14, color_bgr=PALETTE["chalk"], anchor="cc")

            cur_x = px2 + gap


# ==============================================================================
# 7. GUITAR & BASS VISUALIZERS (STANDING-WAVE STRINGS, CHORD BOXES, TAB)
# ==============================================================================

class GuitarFretboard:
    """
    6-String Guitar / 4- or 5-String Bass / Ukulele Interactive Fretboard:
      - Wood textures: 'maple', 'rosewood', 'studio_alabaster'
      - Standing-wave string vibration physics + expanding impact halos
      - Interval-color or note-name tokens, scale maps, barre capsules & H/P/slide technique arcs
    """

    def __init__(
        self,
        tuning: Union[str, List[int]] = "guitar_std",
        start_fret: int = 0,
        end_fret: int = 15,
        wood: str = "maple",
        root_pc: int = 0,
        title: str = "GUITAR FRETBOARD",
        label_mode: str = "interval",  # 'interval' | 'note'
    ) -> None:
        self.open_midis = TUNINGS[tuning] if isinstance(tuning, str) else list(tuning)
        self.tuning_name = tuning if isinstance(tuning, str) else "custom"
        self.start_fret = max(0, int(start_fret))
        self.end_fret = max(self.start_fret + 4, int(end_fret))
        self.wood = wood
        self.root_pc = root_pc % 12
        self.title = title
        self.label_mode = label_mode

    def render(
        self,
        canvas: np.ndarray,
        box: Tuple[int, int, int, int],
        time_s: float = 0.0,
        active_notes: Optional[List[Dict[str, Any]]] = None,
        scale_notes: Optional[List[Tuple[int, int]]] = None,
        muted_strings: Optional[List[int]] = None,
        barres: Optional[List[Dict[str, Any]]] = None,
        techniques: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        active_notes = active_notes or []
        scale_notes = scale_notes or []
        muted_strings = set(muted_strings or [])
        barres = barres or []
        techniques = techniques or []

        draw_tactile_card(canvas, (x1, y1, x2, y2), fill_bgr=PALETTE["chalk"], accent_bgr=PALETTE["coral"], radius=22, hard_offset_shadow=True)
        draw_text(canvas, self.title, (x1 + 22, y1 + 16), role="mono_bold", size=14, color_bgr=PALETTE["graphite"], anchor="tl")

        # Tuning pill top-right
        tun_str = " ".join(midi_to_name(m) for m in self.open_midis)
        tw, _ = FONTS.measure(tun_str, "mono_bold", 13)
        draw_pill(canvas, (x2 - tw - 40, y1 + 12, x2 - 18, y1 + 36), fill_bgr=PALETTE["alabaster"], border_bgr=PALETTE["silver_line"], border_width=1)
        draw_text(canvas, tun_str, (x2 - 29 - tw // 2, y1 + 24), role="mono_bold", size=13, color_bgr=PALETTE["charcoal"], anchor="cc")

        # Wood neck surface
        open_pad = 38 if self.start_fret == 0 else 18
        nx1, ny1 = x1 + 34 + open_pad, y1 + 48
        nx2, ny2 = x2 - 22, y2 - 28
        wood_col = {
            "maple":            (196, 224, 242),
            "rosewood":         (72, 86, 118),
            "studio_alabaster": PALETTE["alabaster"],
        }.get(self.wood, (196, 224, 242))
        wire_col = PALETTE["silver_line"] if self.wood == "rosewood" else PALETTE["graphite"]
        fret_txt_col = PALETTE["charcoal"]

        draw_rounded_rect(canvas, (nx1, ny1, nx2, ny2), radius=10, fill_bgr=wood_col, border_bgr=PALETTE["ink"], border_width=2)

        # Fret wire positions (slightly progressive 12-TET feel)
        first_f = max(1, self.start_fret)
        n_frets = max(1, self.end_fret - first_f + 1)
        weights = [0.965 ** i for i in range(n_frets)]
        tot_w = sum(weights)
        fret_wires: Dict[int, int] = {first_f - 1: nx1}
        acc = 0.0
        for idx, wt in enumerate(weights):
            acc += wt
            fret_wires[first_f + idx] = int(round(nx1 + (nx2 - nx1) * (acc / tot_w)))

        def _fret_cx(f: int) -> int:
            if f <= 0:
                return nx1 - 20
            if f < first_f:
                return nx1 - 16
            f_c = min(self.end_fret, f)
            return int(round(0.5 * (fret_wires[f_c - 1] + fret_wires[f_c])))

        n_str = len(self.open_midis)
        pad_y = max(14, int((ny2 - ny1) * 0.14))

        def _str_y(s_idx: int) -> int:
            # High string on top (index n_str-1), low string on bottom (index 0)
            frac = (n_str - 1 - s_idx) / max(1, n_str - 1)
            return int(round(ny1 + pad_y + frac * (ny2 - ny1 - 2 * pad_y)))

        # Inlay dots (3, 5, 7, 9, 12, 15, 17)
        inlay_col = lighten(PALETTE["cream"], 0.6) if self.wood == "rosewood" else PALETTE["chalk"]
        mid_y = (ny1 + ny2) // 2
        for f in range(first_f, self.end_fret + 1):
            fx = fret_wires[f]
            cv2.line(canvas, (fx, ny1 + 2), (fx, ny2 - 2), wire_col, 2)
            fcx = _fret_cx(f)
            if f in (3, 5, 7, 9, 15, 17):
                cv2.circle(canvas, (fcx, mid_y), 6, inlay_col, -1, cv2.LINE_AA)
            elif f == 12:
                cv2.circle(canvas, (fcx, ny1 + int((ny2 - ny1) * 0.30)), 6, inlay_col, -1, cv2.LINE_AA)
                cv2.circle(canvas, (fcx, ny1 + int((ny2 - ny1) * 0.70)), 6, inlay_col, -1, cv2.LINE_AA)
            if f in (1, 3, 5, 7, 9, 12, 15, 17, 19) or (f == self.end_fret):
                draw_text(canvas, str(f), (fcx, ny2 + 13), role="mono_bold", size=12, color_bgr=fret_txt_col, anchor="cc")

        # Nut at fret 0
        if self.start_fret == 0:
            cv2.rectangle(canvas, (nx1 - 5, ny1), (nx1 + 3, ny2), PALETTE["cream"], -1)
            cv2.rectangle(canvas, (nx1 - 5, ny1), (nx1 + 3, ny2), PALETTE["ink"], 2)

        # Scale map translucent dots
        for s_idx, f_idx in scale_notes:
            if not (0 <= s_idx < n_str) or f_idx < self.start_fret or f_idx > self.end_fret:
                continue
            sx, sy = _fret_cx(f_idx), _str_y(s_idx)
            midi = self.open_midis[s_idx] + f_idx
            semi, lbl = interval_from_root(midi, self.root_pc)
            scol = interval_color(semi)
            cv2.circle(canvas, (sx, sy), 10, lighten(scol, 0.55), -1, cv2.LINE_AA)
            cv2.circle(canvas, (sx, sy), 10, scol, 1, cv2.LINE_AA)

        # Strings with live standing-wave vibration physics!
        max_amp_by_str: Dict[int, Tuple[float, int]] = {}
        for note in active_notes:
            s_i = int(note["string"])
            dt = time_s - float(note.get("triggered_at", time_s - 0.1))
            if 0.0 <= dt < 1.25:
                amp = 5.2 * math.exp(-3.0 * dt)
                f_i = int(note.get("fret", 0))
                if s_i not in max_amp_by_str or amp > max_amp_by_str[s_i][0]:
                    max_amp_by_str[s_i] = (amp, f_i)

        for s_idx in range(n_str):
            sy = _str_y(s_idx)
            gauge = max(1, int(round(3.6 - 2.2 * (s_idx / max(1, n_str - 1)))))
            s_col = PALETTE["warm_sand"] if self.wood == "rosewood" else PALETTE["charcoal"]
            if s_idx in max_amp_by_str and max_amp_by_str[s_idx][0] > 0.35:
                amp, f_pos = max_amp_by_str[s_idx]
                vx1 = nx1 if f_pos <= 0 else _fret_cx(f_pos)
                if vx1 > nx1:
                    cv2.line(canvas, (nx1, sy), (vx1, sy), s_col, gauge, cv2.LINE_AA)
                xs = np.linspace(vx1, nx2, 28)
                pts = []
                for x_val in xs:
                    u = (x_val - vx1) / max(1.0, nx2 - vx1)
                    dy = amp * math.sin(math.pi * u) * math.sin(2.0 * math.pi * 26.0 * time_s + s_idx * 1.1)
                    pts.append([int(round(x_val)), int(round(sy + dy))])
                cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, PALETTE["coral"], gauge + 1, cv2.LINE_AA)
            else:
                cv2.line(canvas, (nx1, sy), (nx2, sy), s_col, gauge, cv2.LINE_AA)

            # Muted string X marker left of nut
            if s_idx in muted_strings:
                _draw_vector_x(canvas, (nx1 - 20, sy), 6, PALETTE["coral"], thickness=2)

        # Barre capsules
        for br in barres:
            bf = int(br["fret"])
            s_a, s_b = int(br["from_str"]), int(br["to_str"])
            bx = _fret_cx(bf)
            ya, yb = min(_str_y(s_a), _str_y(s_b)), max(_str_y(s_a), _str_y(s_b))
            bcol = br.get("color_bgr", PALETTE["cobalt"])
            draw_pill(canvas, (bx - 12, ya - 12, bx + 12, yb + 12), fill_bgr=lighten(bcol, 0.35), border_bgr=bcol, border_width=2, fill_alpha=0.72)

        # Technique arcs (Hammer-on, Pull-off, Slide)
        for tech in techniques:
            (s1, f1) = tech["from"]
            (s2, f2) = tech["to"]
            p1 = (_fret_cx(f1), _str_y(s1) - 14)
            p2 = (_fret_cx(f2), _str_y(s2) - 14)
            mid_pt = ((p1[0] + p2[0]) // 2, min(p1[1], p2[1]) - 18)
            draw_curved_arrow(canvas, p1, p2, color_bgr=PALETTE["magenta"], thickness=2, ctrl=mid_pt, head_len=9)
            ttype = tech.get("type", "H")
            draw_pill(canvas, (mid_pt[0] - 11, mid_pt[1] - 10, mid_pt[0] + 11, mid_pt[1] + 10), fill_bgr=PALETTE["magenta"])
            draw_text(canvas, ttype, mid_pt, role="mono_bold", size=12, color_bgr=PALETTE["chalk"], anchor="cc")

        # Active fretted / open note tokens + ripple halos
        for note in active_notes:
            s_idx = int(note["string"])
            f_idx = int(note["fret"])
            if not (0 <= s_idx < n_str) or f_idx < self.start_fret or f_idx > self.end_fret:
                continue
            cx, cy = _fret_cx(f_idx), _str_y(s_idx)
            midi = self.open_midis[s_idx] + f_idx
            semi, iv_lbl = interval_from_root(midi, self.root_pc)
            col = PALETTE["cobalt"] if note.get("is_root") else interval_color(semi)
            dt = time_s - float(note.get("triggered_at", time_s - 0.1))
            imp = impact_decay(dt, tau=0.32)
            if imp > 0.05:
                hr = int(15 + (1.0 - imp) * 16)
                cv2.circle(canvas, (cx, cy), hr, lighten(col, 0.35), 2, cv2.LINE_AA)
            r = 14 + int(imp * 3)
            cv2.circle(canvas, (cx, cy + 2), r, PALETTE["ink"], -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), r, col, -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), r, PALETTE["chalk"], 2, cv2.LINE_AA)
            lbl = midi_to_name(midi) if self.label_mode == "note" else iv_lbl
            draw_text(canvas, lbl, (cx, cy), role="mono_bold", size=12, color_bgr=PALETTE["chalk"], anchor="cc")


class ChordBoxDiagram:
    """Vertical Chord Chart with barre/finger dots, base-fret badge & animated strum sweep."""

    def __init__(
        self,
        chord_name: str,
        frets: List[Optional[int]],
        fingers: Optional[List[int]] = None,
        root_pc: int = 0,
        base_fret: int = 1,
        strum_pattern: str = "",
        accent_bgr: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        self.chord_name = chord_name
        self.frets = frets
        self.fingers = fingers or [0] * len(frets)
        self.root_pc = root_pc % 12
        self.base_fret = max(1, int(base_fret))
        self.strum_pattern = strum_pattern
        self.accent_bgr = accent_bgr if accent_bgr is not None else PALETTE["cobalt"]

    def render(
        self, canvas: np.ndarray, box: Tuple[int, int, int, int], time_s: float = 0.0, strum_at: Optional[float] = None
    ) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        draw_tactile_card(canvas, (x1, y1, x2, y2), fill_bgr=PALETTE["chalk"], accent_bgr=self.accent_bgr, radius=20, hard_offset_shadow=True)
        draw_chord_symbol(canvas, self.chord_name, ((x1 + x2) // 2, y1 + 14), size=28, color_bgr=PALETTE["ink"], anchor="tc")

        n_str = max(4, len(self.frets))
        gx1 = x1 + (60 if self.base_fret > 1 else 42)
        gy1 = y1 + 80
        gx2 = x2 - 24
        gy2 = y2 - (44 if self.strum_pattern else 22)
        n_frets = 4
        fh = gy2 - gy1
        fw = gx2 - gx1

        # Nut if base_fret == 1
        if self.base_fret == 1:
            cv2.rectangle(canvas, (gx1, gy1 - 5), (gx2, gy1 + 2), PALETTE["ink"], -1)
        else:
            draw_text(canvas, f"{self.base_fret}fr", (gx1 - 22, gy1 + int(fh * 0.5)), role="mono_bold", size=13, color_bgr=PALETTE["charcoal"], anchor="cr")

        for f in range(n_frets + 1):
            fy = int(round(gy1 + (f / n_frets) * fh))
            cv2.line(canvas, (gx1, fy), (gx2, fy), PALETTE["silver_line"], 2)

        # Animated strum highlight sweep across strings
        strum_s = -1.0
        if strum_at is not None and 0.0 <= (time_s - strum_at) < 0.36:
            strum_s = ((time_s - strum_at) / 0.36) * (n_str - 1)

        tuning = TUNINGS["guitar_std"] if n_str == 6 else TUNINGS["bass_4"]
        for s in range(n_str):
            sx = int(round(gx1 + (s / max(1, n_str - 1)) * fw))
            is_swept = strum_s >= 0.0 and abs(strum_s - s) < 0.9
            cv2.line(canvas, (sx, gy1), (sx, gy2), PALETTE["coral"] if is_swept else PALETTE["charcoal"], 3 if is_swept else 2)

            fv = self.frets[s]
            if fv is None:
                _draw_vector_x(canvas, (sx, gy1 - 15), 5, PALETTE["coral"], thickness=2)
            elif fv == 0:
                cv2.circle(canvas, (sx, gy1 - 15), 6, PALETTE["emerald"], 2, cv2.LINE_AA)
            else:
                rel = fv - self.base_fret + 1
                if 1 <= rel <= n_frets:
                    cy = int(round(gy1 + ((rel - 0.5) / n_frets) * fh))
                    midi = tuning[s] + fv
                    semi, _ = interval_from_root(midi, self.root_pc)
                    col = PALETTE["cobalt"] if semi == 0 else interval_color(semi)
                    cv2.circle(canvas, (sx, cy), 11, col, -1, cv2.LINE_AA)
                    cv2.circle(canvas, (sx, cy), 11, PALETTE["ink"], 1, cv2.LINE_AA)
                    f_num = self.fingers[s] if s < len(self.fingers) else 0
                    if f_num > 0:
                        draw_text(canvas, str(f_num), (sx, cy), role="mono_bold", size=12, color_bgr=PALETTE["chalk"], anchor="cc")

        if self.strum_pattern:
            draw_text(canvas, self.strum_pattern, ((x1 + x2) // 2, y2 - 20), role="mono_bold", size=14, color_bgr=PALETTE["charcoal"], anchor="cc")


class AnimatedTablatureRail:
    """Scrolling 4- or 6-string Guitar/Bass TAB rail with vertical playhead bar & tuning labels."""

    def __init__(
        self,
        num_strings: int = 6,
        events: Optional[List[Dict[str, Any]]] = None,
        window_s: float = 3.4,
        title: str = "ANIMATED TABLATURE RAIL",
        accent_bgr: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        self.num_strings = num_strings
        self.events = events or []
        self.window_s = max(1.0, float(window_s))
        self.title = title
        self.accent_bgr = accent_bgr if accent_bgr is not None else PALETTE["emerald"]

    def render(
        self, canvas: np.ndarray, box: Tuple[int, int, int, int], time_s: float = 0.0, bpm: float = 120.0
    ) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        draw_tactile_card(canvas, (x1, y1, x2, y2), fill_bgr=PALETTE["chalk"], accent_bgr=self.accent_bgr, radius=22, hard_offset_shadow=True)
        draw_text(canvas, self.title, (x1 + 24, y1 + 16), role="mono_bold", size=14, color_bgr=PALETTE["graphite"], anchor="tl")

        rx1, ry1 = x1 + 52, y1 + 48
        rx2, ry2 = x2 - 24, y2 - 20
        playhead_x = rx1 + int((rx2 - rx1) * 0.22)

        def _sy(s_idx: int) -> int:
            frac = (self.num_strings - 1 - s_idx) / max(1, self.num_strings - 1)
            return int(round(ry1 + 12 + frac * (ry2 - ry1 - 24)))

        std_names = (
            ["E", "A", "D", "G", "B", "e"]
            if self.num_strings == 6
            else (["E", "A", "D", "G"] if self.num_strings == 4 else [f"S{i+1}" for i in range(self.num_strings)])
        )
        for s in range(self.num_strings):
            sy = _sy(s)
            cv2.line(canvas, (rx1, sy), (rx2, sy), PALETTE["silver_line"], 2, cv2.LINE_AA)
            draw_text(canvas, std_names[s], (rx1 - 14, sy), role="mono_bold", size=12, color_bgr=PALETTE["graphite"], anchor="cc")

        # Beat barlines scrolling left
        beat_len = 60.0 / max(1.0, bpm)
        px_per_s = (rx2 - playhead_x) / (self.window_s * 0.78)
        t_min = time_s - (playhead_x - rx1) / px_per_s
        t_max = time_s + (rx2 - playhead_x) / px_per_s
        b_idx = int(math.floor(t_min / beat_len))
        while b_idx * beat_len <= t_max:
            bt = b_idx * beat_len
            bx = int(round(playhead_x + (bt - time_s) * px_per_s))
            if rx1 <= bx <= rx2:
                is_bar = (b_idx % 4) == 0
                cv2.line(canvas, (bx, ry1), (bx, ry2), PALETTE["charcoal"] if is_bar else PALETTE["alabaster"], 2 if is_bar else 1)
            b_idx += 1

        # Vertical Playhead Bar
        cv2.line(canvas, (playhead_x, ry1 - 6), (playhead_x, ry2 + 6), PALETTE["coral"], 4, cv2.LINE_AA)
        cv2.circle(canvas, (playhead_x, ry1 - 6), 6, PALETTE["coral"], -1, cv2.LINE_AA)

        # TAB fret pills
        for ev in self.events:
            et = float(ev["time"])
            ex = int(round(playhead_x + (et - time_s) * px_per_s))
            if not (rx1 <= ex <= rx2):
                continue
            s_idx = int(ev["string"])
            sy = _sy(s_idx)
            lbl = f"{ev['fret']}{ev.get('tech', '')}"
            is_hit = abs(et - time_s) < 0.14
            col = PALETTE["cobalt"] if ev.get("is_root") else (PALETTE["coral"] if is_hit else PALETTE["emerald"])
            tw, _ = FONTS.measure(lbl, "mono_bold", 14)
            pw = max(26, tw + 12)
            draw_pill(
                canvas, (ex - pw // 2, sy - 12, ex + pw // 2, sy + 12),
                fill_bgr=col if is_hit else lighten(col, 0.76),
                border_bgr=PALETTE["ink"] if is_hit else col,
                border_width=2,
            )
            draw_text(canvas, lbl, (ex, sy), role="mono_bold", size=13, color_bgr=PALETTE["chalk"] if is_hit else PALETTE["ink"], anchor="cc")


# ==============================================================================
# 8. PIANO KEYBOARD & VERTICAL FALLING BARS (SYNTHESIA + INTERVAL ARCHES)
# ==============================================================================

class StudioPianoKeyboard:
    """
    3D Tactile Daylight Piano Keybed:
      - Physical key depression & drop-shadow lip
      - LH / RH hand split tags & interval color flood
      - Optional curved interval arches above keys (P4, M3, P5, m3)
    """

    def __init__(
        self,
        start_midi: int = 48,
        end_midi: int = 84,
        root_pc: int = 0,
        show_octave_labels: bool = True,
        title: Optional[str] = None,
    ) -> None:
        self.start_midi = int(start_midi)
        self.end_midi = int(end_midi)
        self.root_pc = root_pc % 12
        self.show_octave_labels = show_octave_labels
        self.title = title

    @staticmethod
    def _is_black(midi: int) -> bool:
        return (midi % 12) in (1, 3, 6, 8, 10)

    def key_rects(self, box: Tuple[int, int, int, int]) -> Dict[int, Tuple[int, int, int, int, bool]]:
        x1, y1, x2, y2 = [int(v) for v in box]
        white_midis = [m for m in range(self.start_midi, self.end_midi + 1) if not self._is_black(m)]
        nw = max(1, len(white_midis))
        kw = (x2 - x1) / nw
        kh = max(40, y2 - y1)
        black_h = int(round(kh * 0.49))
        bw = max(8, int(round(kw * 0.58)))

        rects: Dict[int, Tuple[int, int, int, int, bool]] = {}
        white_x_map: Dict[int, Tuple[int, int]] = {}
        for idx, m in enumerate(white_midis):
            kx1 = int(round(x1 + idx * kw))
            kx2 = int(round(x1 + (idx + 1) * kw))
            rects[m] = (kx1, y1, kx2, y2, False)
            white_x_map[m] = (kx1, kx2)

        offsets = {1: -0.08, 3: 0.08, 6: -0.08, 8: 0.0, 10: 0.08}
        for m in range(self.start_midi, self.end_midi + 1):
            if self._is_black(m):
                left_w = m - 1
                if left_w in white_x_map:
                    bx_center = white_x_map[left_w][1] + int(round(kw * offsets.get(m % 12, 0.0)))
                elif (m + 1) in white_x_map:
                    bx_center = white_x_map[m + 1][0]
                else:
                    continue
                bx1 = max(x1, bx_center - bw // 2)
                bx2 = min(x2, bx1 + bw)
                rects[m] = (bx1, y1, bx2, y1 + black_h, True)
        return rects

    def render(
        self,
        canvas: np.ndarray,
        box: Tuple[int, int, int, int],
        time_s: float = 0.0,
        active_notes: Optional[List[Dict[str, Any]]] = None,
        show_interval_arches: bool = False,
        draw_card_chrome: bool = True,
    ) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        active_notes = active_notes or []
        active_map: Dict[int, Dict[str, Any]] = {int(n["midi"]): n for n in active_notes}

        if draw_card_chrome:
            draw_tactile_card(canvas, (x1, y1, x2, y2), fill_bgr=PALETTE["chalk"], accent_bgr=PALETTE["cobalt"], radius=22, hard_offset_shadow=True)
            if self.title:
                draw_text(canvas, self.title, (x1 + 22, y1 + 16), role="mono_bold", size=14, color_bgr=PALETTE["graphite"], anchor="tl")
            kb_top = y1 + (78 if show_interval_arches else (44 if self.title else 22))
            kb_box = (x1 + 20, kb_top, x2 - 20, y2 - 18)
        else:
            kb_box = (x1, y1, x2, y2)

        rects = self.key_rects(kb_box)
        white_midis = [m for m, r in rects.items() if not r[4]]
        kw = (kb_box[2] - kb_box[0]) / max(1, len(white_midis))

        # 1. White keys
        for m in sorted(white_midis):
            kx1, ky1, kx2, ky2, _ = rects[m]
            is_act = m in active_map
            semi, iv_lbl = interval_from_root(m, self.root_pc)
            col = interval_color(semi)
            depress = 6 if is_act else 0
            fill = lighten(col, 0.58) if is_act else PALETTE["cream"]
            draw_rounded_rect(
                canvas, (kx1 + 1, ky1 + depress, kx2 - 1, ky2),
                radius=7, fill_bgr=fill, border_bgr=PALETTE["ink"] if is_act else PALETTE["silver_line"],
                border_width=2 if is_act else 1,
            )
            # Bottom key lip
            if not is_act:
                cv2.rectangle(canvas, (kx1 + 2, ky2 - 8), (kx2 - 2, ky2 - 1), PALETTE["warm_sand"], -1)
            if self.show_octave_labels and (m % 12 == 0) and not is_act and kw >= 20:
                draw_text(canvas, midi_to_name(m, with_octave=True), ((kx1 + kx2) // 2, ky2 - 16), role="mono_bold", size=11, color_bgr=PALETTE["graphite"], anchor="cc")

            if is_act:
                cx = (kx1 + kx2) // 2
                r = max(9, min(15, int(kw * 0.31)))
                cy = ky2 - 33
                cv2.circle(canvas, (cx, cy), r, col, -1, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), r, PALETTE["ink"], 2, cv2.LINE_AA)
                draw_text(canvas, iv_lbl, (cx, cy), role="mono_bold", size=11, color_bgr=PALETTE["chalk"], anchor="cc")
                nname = midi_to_name(m)
                draw_text(canvas, nname, (cx, cy - r - 12), role="ui_bold", size=12, color_bgr=PALETTE["ink"], anchor="cc")
                hand = active_map[m].get("hand")
                if hand and kw >= 22:
                    hcol = PALETTE["cobalt"] if hand == "LH" else PALETTE["coral"]
                    draw_pill(canvas, (cx - 14, ky2 - 14, cx + 14, ky2 - 2), fill_bgr=hcol)
                    draw_text(canvas, hand, (cx, ky2 - 8), role="mono_bold", size=9, color_bgr=PALETTE["chalk"], anchor="cc")

        # 2. Black keys
        black_midis = [m for m, r in rects.items() if r[4]]
        for m in sorted(black_midis):
            kx1, ky1, kx2, ky2, _ = rects[m]
            is_act = m in active_map
            semi, iv_lbl = interval_from_root(m, self.root_pc)
            col = interval_color(semi)
            depress = 4 if is_act else 0
            fill = col if is_act else PALETTE["ink"]
            draw_rounded_rect(
                canvas, (kx1, ky1 + depress, kx2, ky2),
                radius=5, fill_bgr=fill, border_bgr=PALETTE["ink"], border_width=2, specular_lip=not is_act,
            )
            if is_act:
                cx = (kx1 + kx2) // 2
                draw_text(canvas, iv_lbl, (cx, ky2 - 16), role="mono_bold", size=10, color_bgr=PALETTE["chalk"], anchor="cc")

        # 3. Curved Interval Arches above keyboard
        if show_interval_arches and len(active_map) >= 2:
            sorted_m = sorted(active_map.keys())
            arch_names = {1: "m2", 2: "M2", 3: "m3", 4: "M3", 5: "P4", 6: "TT", 7: "P5", 8: "m6", 9: "M6", 10: "m7", 11: "M7", 12: "P8"}
            for i in range(len(sorted_m) - 1):
                ma, mb = sorted_m[i], sorted_m[i + 1]
                if ma not in rects or mb not in rects:
                    continue
                xa = (rects[ma][0] + rects[ma][2]) // 2
                xb = (rects[mb][0] + rects[mb][2]) // 2
                yb = kb_box[1] - 4
                diff = mb - ma
                ilbl = arch_names.get(diff, f"+{diff}st")
                acol = interval_color(diff % 12)
                mid_x = (xa + xb) // 2
                arch_h = min(38, 16 + abs(xb - xa) // 10)
                pts = []
                for k in range(15):
                    u = k / 14.0
                    pts.append([int(round(xa + (xb - xa) * u)), int(round(yb - arch_h * 4.0 * u * (1.0 - u)))])
                cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, acol, 3, cv2.LINE_AA)
                draw_pill(canvas, (mid_x - 18, yb - arch_h - 11, mid_x + 18, yb - arch_h + 11), fill_bgr=acol, border_bgr=PALETTE["ink"], border_width=1)
                draw_text(canvas, ilbl, (mid_x, yb - arch_h), role="mono_bold", size=11, color_bgr=PALETTE["chalk"], anchor="cc")


class PianoRollFallingNotes:
    """Synthesia-style Falling Vertical Bars synced cleanly onto a docked StudioPianoKeyboard."""

    def __init__(
        self,
        keyboard: StudioPianoKeyboard,
        events: List[Dict[str, Any]],
        lookahead_s: float = 2.4,
        color_mode: str = "interval",  # 'interval' | 'hand'
        title: str = "FALLING VERTICAL BARS • SYNTHESIA PLAYTHROUGH",
    ) -> None:
        self.keyboard = keyboard
        self.events = events
        self.lookahead_s = max(0.5, float(lookahead_s))
        self.color_mode = color_mode
        self.title = title

    def render(
        self, canvas: np.ndarray, box: Tuple[int, int, int, int], time_s: float = 0.0, bpm: float = 120.0
    ) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        draw_tactile_card(canvas, (x1, y1, x2, y2), fill_bgr=PALETTE["chalk"], accent_bgr=PALETTE["magenta"], radius=22, hard_offset_shadow=True)
        draw_text(canvas, self.title, (x1 + 22, y1 + 16), role="mono_bold", size=14, color_bgr=PALETTE["graphite"], anchor="tl")

        in_x1, in_x2 = x1 + 20, x2 - 20
        roll_y1 = y1 + 42
        kb_h = max(84, int((y2 - y1) * 0.34))
        hit_y = y2 - 16 - kb_h
        kb_box = (in_x1, hit_y, in_x2, y2 - 16)

        # Roll lane background
        draw_rounded_rect(canvas, (in_x1, roll_y1, in_x2, hit_y), radius=12, fill_bgr=PALETTE["alabaster"], border_bgr=PALETTE["silver_line"], border_width=1)

        rects = self.keyboard.key_rects(kb_box)
        px_per_s = (hit_y - roll_y1) / self.lookahead_s

        # Horizontal Beat & Bar Gridlines
        beat_len = 60.0 / max(1.0, bpm)
        b_idx = int(math.floor(time_s / beat_len))
        while b_idx * beat_len <= time_s + self.lookahead_s:
            bt = b_idx * beat_len
            by = int(round(hit_y - (bt - time_s) * px_per_s))
            if roll_y1 <= by <= hit_y:
                is_bar = (b_idx % 4) == 0
                cv2.line(canvas, (in_x1 + 4, by), (in_x2 - 4, by), PALETTE["silver_line"] if is_bar else PALETTE["warm_sand"], 2 if is_bar else 1)
            b_idx += 1

        # Falling candy-pill bars + collect active keys at hit_y
        active_now: List[Dict[str, Any]] = []
        for ev in self.events:
            midi = int(ev["midi"])
            if midi not in rects:
                continue
            kx1, _, kx2, _, is_blk = rects[midi]
            st = float(ev["start"])
            dur = float(ev.get("duration", 0.5))
            en = st + dur
            hand = ev.get("hand", "RH")

            if st <= time_s <= en:
                active_now.append({"midi": midi, "hand": hand, "triggered_at": st})

            by_bot = int(round(hit_y - (st - time_s) * px_per_s))
            by_top = int(round(hit_y - (en - time_s) * px_per_s))
            cy_top = max(roll_y1 + 2, by_top)
            cy_bot = min(hit_y - 1, by_bot)
            if cy_bot <= roll_y1 or cy_top >= hit_y or cy_bot - cy_top < 4:
                continue

            if self.color_mode == "hand":
                col = PALETTE["cobalt"] if hand == "LH" else PALETTE["coral"]
            else:
                semi, _ = interval_from_root(midi, self.keyboard.root_pc)
                col = interval_color(semi)

            pad = 2 if not is_blk else 1
            draw_rounded_rect(
                canvas, (kx1 + pad, cy_top, kx2 - pad, cy_bot),
                radius=7, fill_bgr=col, border_bgr=PALETTE["ink"], border_width=2 if (st <= time_s <= en) else 1, specular_lip=True,
            )
            if (cy_bot - cy_top) >= 24 and (kx2 - kx1) >= 18:
                draw_text(canvas, midi_to_name(midi), ((kx1 + kx2) // 2, cy_bot - 12), role="mono_bold", size=11, color_bgr=PALETTE["chalk"], anchor="cc")

            # Impact splash halo when bar touches hit_y
            if abs(time_s - st) < 0.20:
                imp = impact_decay(abs(time_s - st), tau=0.14)
                cv2.circle(canvas, ((kx1 + kx2) // 2, hit_y), int(10 + (1.0 - imp) * 14), lighten(col, 0.35), 2, cv2.LINE_AA)

        # Hit line accent
        cv2.line(canvas, (in_x1, hit_y), (in_x2, hit_y), PALETTE["coral"], 3)
        # Render docked keyboard below roll
        self.keyboard.render(canvas, kb_box, time_s=time_s, active_notes=active_now, show_interval_arches=False, draw_card_chrome=False)


# ==============================================================================
# 9. INTERACTIVE DRUM KIT + FL-STYLE STEP SEQUENCER + LIVE SIGNAL WIRES
# ==============================================================================

class InteractiveDrumKit:
    """Overhead studio drum kit with brushed cymbals, shockwave rings & piece code badges."""

    def __init__(self, title: str = "INTERACTIVE OVERHEAD DRUM KIT") -> None:
        self.title = title

    def render(
        self, canvas: np.ndarray, box: Tuple[int, int, int, int], time_s: float = 0.0, hits: Optional[Dict[str, float]] = None
    ) -> Dict[str, Tuple[int, int]]:
        x1, y1, x2, y2 = [int(v) for v in box]
        hits = hits or {}
        draw_tactile_card(canvas, (x1, y1, x2, y2), fill_bgr=PALETTE["chalk"], accent_bgr=PALETTE["coral"], radius=22, hard_offset_shadow=True)
        draw_text(canvas, self.title, (x1 + 22, y1 + 16), role="mono_bold", size=14, color_bgr=PALETTE["graphite"], anchor="tl")

        # Studio drum rug
        rx1, ry1, rx2, ry2 = x1 + 24, y1 + 46, x2 - 24, y2 - 20
        draw_rounded_rect(canvas, (rx1, ry1, rx2, ry2), radius=18, fill_bgr=PALETTE["alabaster"], border_bgr=PALETTE["silver_line"], border_width=2)

        cx = (rx1 + rx2) // 2
        cy = (ry1 + ry2) // 2 + 10
        s = min(rx2 - rx1, ry2 - ry1)

        layout: Dict[str, Tuple[int, int, int]] = {
            "KICK":      (cx,               cy - int(s * 0.25), int(s * 0.145)),
            "SNARE":     (cx - int(s * 0.15), cy + int(s * 0.15), int(s * 0.108)),
            "HI_TOM":    (cx - int(s * 0.09), cy - int(s * 0.10), int(s * 0.088)),
            "MID_TOM":   (cx + int(s * 0.12), cy - int(s * 0.10), int(s * 0.096)),
            "FLOOR_TOM": (cx + int(s * 0.25), cy + int(s * 0.14), int(s * 0.114)),
            "CLOSED_HH": (cx - int(s * 0.38), cy + int(s * 0.06), int(s * 0.092)),
            "OPEN_HH":   (cx - int(s * 0.38), cy + int(s * 0.06), int(s * 0.092)),
            "CRASH":     (cx - int(s * 0.31), cy - int(s * 0.23), int(s * 0.128)),
            "RIDE":      (cx + int(s * 0.32), cy - int(s * 0.20), int(s * 0.140)),
        }

        centers: Dict[str, Tuple[int, int]] = {k: (v[0], v[1]) for k, v in layout.items()}

        # Draw order: kick -> toms/snare -> cymbals
        draw_order = ["KICK", "FLOOR_TOM", "MID_TOM", "HI_TOM", "SNARE", "CLOSED_HH", "CRASH", "RIDE"]
        for key in draw_order:
            px, py, rad = layout[key]
            spec = DRUM_PIECES[key]
            col = spec["color"]
            # Check hit glow (also mirror OPEN_HH onto CLOSED_HH position)
            hit_t = hits.get(key)
            if key == "CLOSED_HH" and "OPEN_HH" in hits:
                oh_t = hits["OPEN_HH"]
                if hit_t is None or oh_t > hit_t:
                    hit_t = oh_t
                    spec = DRUM_PIECES["OPEN_HH"]
                    col = spec["color"]

            dt = (time_s - hit_t) if hit_t is not None else 99.0
            glow = impact_decay(dt, tau=0.22) if 0.0 <= dt < 0.8 else 0.0
            r_draw = rad + int(glow * 5)

            if glow > 0.06:
                cv2.circle(canvas, (px, py), r_draw + int((1.0 - glow) * 26), lighten(col, 0.30), 3, cv2.LINE_AA)

            if key == "KICK":
                # Overhead kick drum shell + pedal footboard
                draw_rounded_rect(canvas, (px - r_draw, py - int(r_draw * 0.65), px + r_draw, py + int(r_draw * 0.65)), radius=14, fill_bgr=lighten(col, 0.72 - 0.45 * glow), border_bgr=PALETTE["ink"], border_width=3)
                draw_rounded_rect(canvas, (px - 14, py + int(r_draw * 0.65), px + 14, py + int(r_draw * 1.15)), radius=6, fill_bgr=PALETTE["charcoal"], border_bgr=PALETTE["ink"], border_width=2)
            elif spec["is_cymbal"]:
                # Brushed brass lathe-grooved cymbal
                brass = lerp_color((118, 198, 232), col, 0.35 + 0.55 * glow)
                cv2.circle(canvas, (px, py), r_draw, brass, -1, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), r_draw, PALETTE["ink"], 2, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), int(r_draw * 0.65), darken(brass, 0.15), 1, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), max(5, int(r_draw * 0.18)), PALETTE["warm_sand"], -1, cv2.LINE_AA)
            else:
                # Drumhead with tension rim
                head_col = lerp_color(PALETTE["cream"], col, 0.15 + 0.65 * glow)
                cv2.circle(canvas, (px, py), r_draw, PALETTE["charcoal"], -1, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), max(4, r_draw - 5), head_col, -1, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), r_draw, PALETTE["ink"], 2, cv2.LINE_AA)

            # Code Pill
            draw_pill(canvas, (px - 18, py - 12, px + 18, py + 12), fill_bgr=col, border_bgr=PALETTE["ink"], border_width=1)
            draw_text(canvas, spec["code"], (px, py), role="mono_bold", size=12, color_bgr=PALETTE["chalk"], anchor="cc")

        return centers


class FLStudioStepSequencer:
    """
    Bright Daylight FL-Style Step Sequencer with 4-beat alternating clusters,
    velocity bars, 1 e & a playhead, and curved signal wires to InteractiveDrumKit!
    """

    def __init__(
        self,
        pattern: Dict[str, List[float]],
        steps: int = 16,
        title: str = "FL-STYLE STEP SEQUENCER (16 STEPS)",
    ) -> None:
        self.pattern = pattern
        self.steps = max(4, int(steps))
        self.title = title

    def render(
        self,
        canvas: np.ndarray,
        box: Tuple[int, int, int, int],
        current_step_float: float = 0.0,
        kit_centers: Optional[Dict[str, Tuple[int, int]]] = None,
    ) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        draw_tactile_card(canvas, (x1, y1, x2, y2), fill_bgr=PALETTE["chalk"], accent_bgr=PALETTE["emerald"], radius=22, hard_offset_shadow=True)
        draw_text(canvas, self.title, (x1 + 22, y1 + 16), role="mono_bold", size=14, color_bgr=PALETTE["graphite"], anchor="tl")

        rows = list(self.pattern.keys())
        n_rows = max(1, len(rows))
        lbl_w = 132
        gx1, gx2 = x1 + 22 + lbl_w, x2 - 22
        gy1, gy2 = y1 + 66, y2 - 18
        step_w = (gx2 - gx1) / self.steps
        row_h = (gy2 - gy1) / n_rows

        cur_step = int(math.floor(current_step_float % self.steps))
        sub_lbls = ["1", "e", "&", "a"]

        # Header subdivision pills
        for s in range(self.steps):
            scx = int(round(gx1 + (s + 0.5) * step_w))
            lbl = str(s // 4 + 1) if (s % 4 == 0) else sub_lbls[s % 4]
            is_cur = (s == cur_step)
            if is_cur:
                draw_pill(canvas, (scx - 13, gy1 - 24, scx + 13, gy1 - 4), fill_bgr=PALETTE["coral"])
            draw_text(canvas, lbl, (scx, gy1 - 14), role="mono_bold" if (s % 4 == 0 or is_cur) else "mono_reg", size=12,
                      color_bgr=PALETTE["chalk"] if is_cur else (PALETTE["ink"] if s % 4 == 0 else PALETTE["graphite"]), anchor="cc")

        active_wires: List[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int, int]]] = []

        for r_idx, key in enumerate(rows):
            spec = DRUM_PIECES.get(key, {"code": key[:2], "label": key, "color": PALETTE["cobalt"]})
            col = spec["color"]
            ry1 = int(round(gy1 + r_idx * row_h)) + 2
            ry2 = int(round(gy1 + (r_idx + 1) * row_h)) - 2
            rcy = (ry1 + ry2) // 2

            steps_arr = self.pattern[key]
            cur_vel = steps_arr[cur_step] if cur_step < len(steps_arr) else 0.0
            step_now_hit = cur_vel > 0.05

            # Row Track Label
            lbl_x1, lbl_x2 = x1 + 20, gx1 - 10
            draw_rounded_rect(
                canvas, (lbl_x1, ry1, lbl_x2, ry2), radius=10,
                fill_bgr=lighten(col, 0.72) if step_now_hit else PALETTE["alabaster"],
                border_bgr=col if step_now_hit else PALETTE["silver_line"], border_width=2 if step_now_hit else 1,
            )
            draw_pill(canvas, (lbl_x1 + 5, rcy - 10, lbl_x1 + 35, rcy + 10), fill_bgr=col)
            draw_text(canvas, spec["code"], (lbl_x1 + 20, rcy), role="mono_bold", size=11, color_bgr=PALETTE["chalk"], anchor="cc")
            draw_text(canvas, spec["label"], (lbl_x1 + 42, rcy), role="ui_bold", size=12, color_bgr=PALETTE["ink"], anchor="cl")

            # Step cells (4-beat alternating Cream / Warm Sand clusters)
            for s in range(self.steps):
                sx1 = int(round(gx1 + s * step_w)) + 2
                sx2 = int(round(gx1 + (s + 1) * step_w)) - 2
                vel = float(steps_arr[s]) if s < len(steps_arr) else 0.0
                is_cur = (s == cur_step)
                cluster_even = ((s // 4) % 2) == 0

                if vel > 0.05:
                    fill = col if is_cur else lighten(col, 0.35 + (1.0 - min(1.0, vel)) * 0.45)
                    draw_rounded_rect(canvas, (sx1, ry1, sx2, ry2), radius=7, fill_bgr=fill, border_bgr=PALETTE["ink"] if is_cur else col, border_width=2 if is_cur else 1, specular_lip=True)
                    # Velocity inner meter at bottom
                    vh = max(3, int((ry2 - ry1 - 6) * min(1.0, vel)))
                    draw_rounded_rect(canvas, (sx1 + 4, ry2 - 3 - vh, sx2 - 4, ry2 - 3), radius=3, fill_bgr=darken(col, 0.15) if not is_cur else PALETTE["chalk"], fill_alpha=0.35)
                else:
                    base_bg = PALETTE["cream"] if cluster_even else PALETTE["warm_sand"]
                    draw_rounded_rect(canvas, (sx1, ry1, sx2, ry2), radius=7, fill_bgr=base_bg, border_bgr=PALETTE["coral"] if is_cur else PALETTE["silver_line"], border_width=2 if is_cur else 1)

            if step_now_hit and kit_centers and key in kit_centers:
                kpt = kit_centers[key]
                wx = (x2 - 8) if kpt[0] > x2 else (x1 + 8 if kpt[0] < x1 else int(gx1 + (cur_step + 0.5) * step_w))
                active_wires.append(((wx, rcy), kpt, col))

        # Playhead column frame
        ph_x1 = int(round(gx1 + cur_step * step_w))
        ph_x2 = int(round(gx1 + (cur_step + 1) * step_w))
        draw_rounded_rect(canvas, (ph_x1, gy1 - 2, ph_x2, gy2 + 2), radius=8, border_bgr=PALETTE["coral"], border_width=2)

        # Curved live signal wires linking active rows to drum kit pieces
        for p_seq, p_kit, col in active_wires:
            draw_curved_arrow(
                canvas, p_seq, p_kit, color_bgr=col, thickness=3,
                ctrl=((p_seq[0] + p_kit[0]) // 2, min(p_seq[1], p_kit[1]) - 45), head_len=12,
            )


# ==============================================================================
# 10. SHEET MUSIC STAFF, CHORD TIMELINE, CIRCLE OF FIFTHS & INTERVAL RULER
# ==============================================================================

class AnimatedSheetMusicStaff:
    """Engraved 5-line Treble / Bass / Drum Notation Staff with beaming, ledger lines & playhead."""

    def __init__(
        self,
        clef: str = "treble",  # 'treble' | 'bass' | 'drum'
        time_sig: Tuple[int, int] = (4, 4),
        bars: int = 2,
        bpm: float = 120.0,
        title: str = "ANIMATED SHEET MUSIC STAFF",
        accent_bgr: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        self.clef = clef
        self.time_sig = time_sig
        self.bars = max(1, int(bars))
        self.bpm = bpm
        self.title = title
        self.accent_bgr = accent_bgr if accent_bgr is not None else PALETTE["cobalt"]

    @staticmethod
    def _midi_to_diatonic_step(midi: int) -> Tuple[int, str]:
        pc = midi % 12
        oct_n = midi // 12 - 1
        # C=0, D=1, E=2, F=3, G=4, A=5, B=6
        step_map = {0: (0, ""), 1: (0, "#"), 2: (1, ""), 3: (1, "#"), 4: (2, ""), 5: (3, ""), 6: (3, "#"), 7: (4, ""), 8: (4, "#"), 9: (5, ""), 10: (5, "#"), 11: (6, "")}
        st, acc = step_map[pc]
        return (oct_n - 4) * 7 + st, acc

    def render(
        self, canvas: np.ndarray, box: Tuple[int, int, int, int], events: Optional[List[Dict[str, Any]]] = None, time_s: float = 0.0
    ) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        events = events or []
        draw_tactile_card(canvas, (x1, y1, x2, y2), fill_bgr=PALETTE["chalk"], accent_bgr=self.accent_bgr, radius=22, hard_offset_shadow=True)
        draw_text(canvas, self.title, (x1 + 22, y1 + 16), role="mono_bold", size=14, color_bgr=PALETTE["graphite"], anchor="tl")

        h = y2 - y1
        line_gap = max(10, min(18, int(h * 0.075)))
        staff_cy = y1 + int(h * 0.57)
        top_line_y = staff_cy - 2 * line_gap
        bot_line_y = staff_cy + 2 * line_gap
        sx1, sx2 = x1 + 30, x2 - 26

        for i in range(5):
            yy = top_line_y + i * line_gap
            cv2.line(canvas, (sx1, yy), (sx2, yy), PALETTE["charcoal"], 2)

        # Clef + Time Signature
        clef_x = sx1 + 26
        if self.clef == "treble":
            draw_treble_clef(canvas, (clef_x, staff_cy), height=int(line_gap * 6.2), color_bgr=PALETTE["ink"])
        elif self.clef == "bass":
            draw_bass_clef(canvas, (clef_x, staff_cy), height=int(line_gap * 4.5), color_bgr=PALETTE["ink"])
        else:
            draw_drum_clef(canvas, (clef_x, staff_cy), height=int(line_gap * 4.2), color_bgr=PALETTE["ink"])

        ts_x = clef_x + 36
        draw_text(canvas, str(self.time_sig[0]), (ts_x, top_line_y + line_gap), role="display", size=int(line_gap * 1.9), color_bgr=PALETTE["ink"], anchor="cc")
        draw_text(canvas, str(self.time_sig[1]), (ts_x, top_line_y + 3 * line_gap), role="display", size=int(line_gap * 1.9), color_bgr=PALETTE["ink"], anchor="cc")

        notes_x1 = ts_x + 32
        notes_x2 = sx2 - 12
        beat_len = 60.0 / max(1.0, self.bpm)
        total_beats = self.bars * self.time_sig[0]
        total_dur = total_beats * beat_len

        # Barlines + measure numbers
        for b in range(self.bars + 1):
            bx = int(round(notes_x1 + (b / self.bars) * (notes_x2 - notes_x1)))
            cv2.line(canvas, (bx, top_line_y), (bx, bot_line_y), PALETTE["ink"], 3 if b == self.bars else 2)
            if b < self.bars:
                draw_text(canvas, f"m.{b+1}", (bx + 8, top_line_y - 24), role="mono_bold", size=12, color_bgr=PALETTE["graphite"], anchor="bl")

        def _y_for_step(step_val: int, base_bot_step: int) -> int:
            return int(round(bot_line_y - (step_val - base_bot_step) * (line_gap * 0.5)))

        base_step = 2 if self.clef == "treble" else (-10 if self.clef == "bass" else 0)
        mid_step = 6 if self.clef == "treble" else (-6 if self.clef == "bass" else 4)

        beam_groups: Dict[Any, List[Tuple[int, int, Tuple[int, int, int]]]] = {}
        stem_h = int(line_gap * 2.8)
        rx = max(6, int(line_gap * 0.55))
        ry = max(4, int(line_gap * 0.38))

        for ev in events:
            et = float(ev["time"])
            nx = int(round(notes_x1 + clamp01(et / max(0.01, total_dur)) * (notes_x2 - notes_x1)))
            is_active = abs(et - time_s) < 0.20

            # Collect vertical noteheads for this event
            heads: List[Tuple[int, str, bool, Tuple[int, int, int]]] = []
            if self.clef == "drum":
                for dk in ev.get("drums", []):
                    spec = DRUM_PIECES.get(dk, {"staff_step": 4, "is_cymbal": False, "color": PALETTE["cobalt"]})
                    heads.append((int(spec["staff_step"]), "", bool(spec["is_cymbal"]), spec["color"]))
            else:
                for m in ev.get("midis", []):
                    st, acc = self._midi_to_diatonic_step(int(m))
                    col = PALETTE["coral"] if is_active else PALETTE["ink"]
                    heads.append((st, acc, False, col))

            if not heads:
                continue

            avg_st = sum(h[0] for h in heads) / len(heads)
            stem_up = avg_st < mid_step
            ys = [_y_for_step(h[0], base_step) for h in heads]
            tip_y = (min(ys) - stem_h) if stem_up else (max(ys) + stem_h)
            stem_x = (nx + rx - 1) if stem_up else (nx - rx + 1)

            # Chord/lyric label above
            if ev.get("lyric"):
                draw_text(canvas, ev["lyric"], (nx, top_line_y - 24), role="ui_bold", size=14, color_bgr=PALETTE["cobalt"] if is_active else PALETTE["charcoal"], anchor="bc")

            # Draw noteheads + ledger lines
            main_col = PALETTE["coral"] if is_active else heads[0][3]
            for (st, acc, is_cym, col), ny in zip(heads, ys):
                ncol = PALETTE["coral"] if is_active else col
                # Ledger lines if outside 5-line staff
                if st < base_step:
                    for ls in range(base_step - 2, st - 1, -2):
                        ly = _y_for_step(ls, base_step)
                        cv2.line(canvas, (nx - rx - 5, ly), (nx + rx + 5, ly), PALETTE["charcoal"], 2)
                elif st > base_step + 8:
                    for ls in range(base_step + 10, st + 1, 2):
                        ly = _y_for_step(ls, base_step)
                        cv2.line(canvas, (nx - rx - 5, ly), (nx + rx + 5, ly), PALETTE["charcoal"], 2)

                if acc:
                    draw_text(canvas, acc, (nx - rx - 11, ny), role="symbol", size=int(line_gap * 1.65), color_bgr=ncol, anchor="cc")

                if is_cym:
                    _draw_vector_x(canvas, (nx, ny), rx, ncol, thickness=3)
                else:
                    cv2.ellipse(canvas, (nx, ny), (rx, ry), -18, 0, 360, ncol, -1, cv2.LINE_AA)

            # Stem
            if float(ev.get("duration", 1.0)) < 3.5:
                stem_start_y = max(ys) if stem_up else min(ys)
                cv2.line(canvas, (stem_x, stem_start_y), (stem_x, tip_y), main_col, 2, cv2.LINE_AA)

            bg = ev.get("beam_group")
            if bg is not None:
                beam_groups.setdefault(bg, []).append((stem_x, tip_y, main_col))

        # Automatic Beamed 8th/16th Groups
        for _, pts in beam_groups.items():
            if len(pts) >= 2:
                pts_sorted = sorted(pts, key=lambda p: p[0])
                p0, p1 = pts_sorted[0], pts_sorted[-1]
                cv2.line(canvas, (p0[0], p0[1]), (p1[0], p1[1]), p0[2], 5, cv2.LINE_AA)

        # Glowing vertical playhead bar
        ph_x = int(round(notes_x1 + clamp01(time_s / max(0.01, total_dur)) * (notes_x2 - notes_x1)))
        cv2.line(canvas, (ph_x, top_line_y - 14), (ph_x, bot_line_y + 14), PALETTE["coral"], 4, cv2.LINE_AA)
        cv2.circle(canvas, (ph_x, top_line_y - 14), 5, PALETTE["coral"], -1, cv2.LINE_AA)


class ChordProgressionTimeline:
    """Horizontal Playthrough Chord Progression Bar with beat ticks & Roman numerals."""

    def __init__(
        self,
        chords: List[Dict[str, Any]],
        bpm: float = 120.0,
        title: str = "CHORD PROGRESSION PLAYTHROUGH",
    ) -> None:
        self.chords = chords
        self.bpm = bpm
        self.title = title

    def render(self, canvas: np.ndarray, box: Tuple[int, int, int, int], time_s: float = 0.0) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        draw_tactile_card(canvas, (x1, y1, x2, y2), fill_bgr=PALETTE["chalk"], accent_bgr=PALETTE["cobalt"], radius=22, hard_offset_shadow=True)
        draw_text(canvas, self.title, (x1 + 22, y1 + 16), role="mono_bold", size=14, color_bgr=PALETTE["graphite"], anchor="tl")

        bx1, by1 = x1 + 22, y1 + 44
        bx2, by2 = x2 - 22, y2 - 18
        total_bars = max(1.0, sum(float(c.get("bars", 1.0)) for c in self.chords))
        bar_len_s = (60.0 / max(1.0, self.bpm)) * 4.0
        total_dur = total_bars * bar_len_s
        prog = clamp01(time_s / max(0.01, total_dur))

        gap = 8
        avail_w = (bx2 - bx1) - gap * max(0, len(self.chords) - 1)
        cx = bx1
        acc_b = 0.0
        for ch in self.chords:
            cb = float(ch.get("bars", 1.0))
            cw = max(56, int(round(avail_w * (cb / total_bars))))
            cx1, cx2 = cx, min(bx2, cx + cw)
            c_start = acc_b / total_bars
            c_end = (acc_b + cb) / total_bars
            is_cur = c_start <= prog < c_end
            col = PALETTE.get(ch.get("accent_key", "cobalt"), PALETTE["cobalt"])

            draw_rounded_rect(
                canvas, (cx1, by1, cx2, by2), radius=14,
                fill_bgr=lighten(col, 0.70 if is_cur else 0.88),
                border_bgr=col if is_cur else PALETTE["silver_line"],
                border_width=3 if is_cur else 2, specular_lip=True,
            )
            # Subtle beat tick marks along top
            n_ticks = max(1, int(round(cb * 4)))
            for t_i in range(1, n_ticks):
                tx = int(round(cx1 + (t_i / n_ticks) * (cx2 - cx1)))
                cv2.line(canvas, (tx, by1 + 4), (tx, by1 + 12), PALETTE["silver_line"], 2)

            if ch.get("roman"):
                draw_text(canvas, ch["roman"], (cx1 + 14, by1 + 22), role="editorial_serif", size=17, color_bgr=darken(col, 0.25), anchor="tl")
            draw_chord_symbol(canvas, ch["chord"], ((cx1 + cx2) // 2, (by1 + by2) // 2 + 10), size=28 if (by2 - by1) > 95 else 22, color_bgr=PALETTE["ink"], anchor="cc")

            cx = cx2 + gap
            acc_b += cb

        ph_x = int(round(bx1 + prog * (bx2 - bx1)))
        cv2.line(canvas, (ph_x, by1 - 6), (ph_x, by2 + 6), PALETTE["coral"], 4, cv2.LINE_AA)
        cv2.circle(canvas, (ph_x, by1 - 6), 6, PALETTE["coral"], -1, cv2.LINE_AA)


class CircleOfFifthsWheel:
    """Interactive Circle of Fifths with outer Major wedges, inner relative Minors & progression arrows."""

    MAJ_NAMES = ["C", "G", "D", "A", "E", "B", "F#", "Db", "Ab", "Eb", "Bb", "F"]
    MIN_NAMES = ["Am", "Em", "Bm", "F#m", "C#m", "G#m", "Ebm", "Bbm", "Fm", "Cm", "Gm", "Dm"]

    def __init__(
        self,
        key_index: int = 0,
        progression_indices: Optional[List[Tuple[int, str]]] = None,
        title: str = "CIRCLE OF FIFTHS",
    ) -> None:
        self.key_index = key_index % 12
        self.progression_indices = progression_indices or []
        self.title = title

    def render(self, canvas: np.ndarray, box: Tuple[int, int, int, int], time_s: float = 0.0) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        draw_tactile_card(canvas, (x1, y1, x2, y2), fill_bgr=PALETTE["chalk"], accent_bgr=PALETTE["violet"], radius=22, hard_offset_shadow=True)
        draw_text(canvas, self.title, (x1 + 22, y1 + 16), role="mono_bold", size=14, color_bgr=PALETTE["graphite"], anchor="tl")

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2 + 16
        r_out = max(48, min(x2 - x1, y2 - y1 - 36) // 2 - 14)
        r_mid = int(r_out * 0.66)
        r_in = int(r_out * 0.36)

        diatonic = {(self.key_index + d) % 12 for d in (-1, 0, 1)}
        wedge_centers: Dict[Tuple[int, str], Tuple[int, int]] = {}

        for i in range(12):
            ang_c = -90.0 + i * 30.0
            a1 = math.radians(ang_c - 15.0)
            a2 = math.radians(ang_c + 15.0)
            is_root = (i == self.key_index)
            is_dia = (i in diatonic)

            # Outer Major wedge polygon
            pts_out = []
            for k in range(7):
                a = a1 + (a2 - a1) * (k / 6.0)
                pts_out.append([int(round(cx + math.cos(a) * r_out)), int(round(cy + math.sin(a) * r_out))])
            for k in range(6, -1, -1):
                a = a1 + (a2 - a1) * (k / 6.0)
                pts_out.append([int(round(cx + math.cos(a) * r_mid)), int(round(cy + math.sin(a) * r_mid))])
            fill_m = PALETTE["cobalt"] if is_root else (lighten(PALETTE["emerald"], 0.72) if is_dia else PALETTE["alabaster"])
            cv2.fillPoly(canvas, [np.array(pts_out, dtype=np.int32)], fill_m, cv2.LINE_AA)
            cv2.polylines(canvas, [np.array(pts_out, dtype=np.int32)], True, PALETTE["ink"] if is_root else PALETTE["silver_line"], 2 if is_root else 1, cv2.LINE_AA)

            # Inner Minor wedge polygon
            pts_in = []
            for k in range(7):
                a = a1 + (a2 - a1) * (k / 6.0)
                pts_in.append([int(round(cx + math.cos(a) * r_mid)), int(round(cy + math.sin(a) * r_mid))])
            for k in range(6, -1, -1):
                a = a1 + (a2 - a1) * (k / 6.0)
                pts_in.append([int(round(cx + math.cos(a) * r_in)), int(round(cy + math.sin(a) * r_in))])
            fill_min = lighten(PALETTE["violet"], 0.72) if is_dia else PALETTE["cream"]
            cv2.fillPoly(canvas, [np.array(pts_in, dtype=np.int32)], fill_min, cv2.LINE_AA)
            cv2.polylines(canvas, [np.array(pts_in, dtype=np.int32)], True, PALETTE["silver_line"], 1, cv2.LINE_AA)

            rc_maj = int(round((r_out + r_mid) * 0.5))
            rc_min = int(round((r_mid + r_in) * 0.5))
            rad_c = math.radians(ang_c)
            pmaj = (int(round(cx + math.cos(rad_c) * rc_maj)), int(round(cy + math.sin(rad_c) * rc_maj)))
            pmin = (int(round(cx + math.cos(rad_c) * rc_min)), int(round(cy + math.sin(rad_c) * rc_min)))
            wedge_centers[(i, "maj")] = pmaj
            wedge_centers[(i, "min")] = pmin

            draw_text(canvas, self.MAJ_NAMES[i], pmaj, role="ui_bold", size=max(12, int(r_out * 0.12)), color_bgr=PALETTE["chalk"] if is_root else PALETTE["ink"], anchor="cc")
            draw_text(canvas, self.MIN_NAMES[i], pmin, role="mono_bold", size=max(10, int(r_out * 0.085)), color_bgr=PALETTE["charcoal"], anchor="cc")

        # Progression trajectory arrows
        if len(self.progression_indices) >= 2:
            for j in range(len(self.progression_indices) - 1):
                p0 = wedge_centers.get(self.progression_indices[j])
                p1 = wedge_centers.get(self.progression_indices[j + 1])
                if p0 and p1:
                    draw_curved_arrow(canvas, p0, p1, color_bgr=PALETTE["coral"], thickness=3, head_len=10)

        # Center Key Hub
        cv2.circle(canvas, (cx, cy), r_in, PALETTE["chalk"], -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), r_in, PALETTE["ink"], 2, cv2.LINE_AA)
        draw_text(canvas, self.MAJ_NAMES[self.key_index], (cx, cy - 8), role="display", size=max(18, int(r_in * 0.55)), color_bgr=PALETTE["cobalt"], anchor="cc")
        draw_text(canvas, "KEY", (cx, cy + int(r_in * 0.36)), role="mono_bold", size=11, color_bgr=PALETTE["graphite"], anchor="cc")


class IntervalRuler:
    """12-Semitone Chromatic Interval Bridge with W / H step arches."""

    def __init__(
        self,
        root_pc: int = 0,
        scale_intervals: Optional[List[int]] = None,
        title: str = "SCALE INTERVAL FORMULA",
    ) -> None:
        self.root_pc = root_pc % 12
        self.scale_intervals = set(scale_intervals if scale_intervals is not None else SCALES["Major"])
        self.title = title

    def render(self, canvas: np.ndarray, box: Tuple[int, int, int, int], time_s: float = 0.0) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        draw_tactile_card(canvas, (x1, y1, x2, y2), fill_bgr=PALETTE["chalk"], accent_bgr=PALETTE["marigold"], radius=22, hard_offset_shadow=True)
        draw_text(canvas, self.title, (x1 + 22, y1 + 16), role="mono_bold", size=14, color_bgr=PALETTE["graphite"], anchor="tl")

        gx1, gx2 = x1 + 26, x2 - 26
        cy = (y1 + y2) // 2 + 18
        step_w = (gx2 - gx1) / 13.0
        active_xs: List[Tuple[int, int]] = []

        for semi in range(13):
            cx = int(round(gx1 + (semi + 0.5) * step_w))
            s_mod = semi % 12
            in_scale = s_mod in self.scale_intervals
            col = interval_color(s_mod)
            nname = midi_to_name(self.root_pc + semi)
            iv_lbl = "8ve" if semi == 12 else interval_label(s_mod)

            if in_scale:
                active_xs.append((semi, cx))
                draw_rounded_rect(canvas, (cx - 22, cy - 22, cx + 22, cy + 26), radius=12, fill_bgr=lighten(col, 0.72), border_bgr=col, border_width=2, specular_lip=True)
                draw_text(canvas, nname, (cx, cy - 4), role="ui_bold", size=16, color_bgr=PALETTE["ink"], anchor="cc")
                draw_text(canvas, iv_lbl, (cx, cy + 15), role="mono_bold", size=11, color_bgr=darken(col, 0.25), anchor="cc")
            else:
                draw_rounded_rect(canvas, (cx - 17, cy - 14, cx + 17, cy + 18), radius=9, fill_bgr=PALETTE["alabaster"], border_bgr=PALETTE["silver_line"], border_width=1)
                draw_text(canvas, nname, (cx, cy + 2), role="mono_reg", size=12, color_bgr=PALETTE["graphite"], anchor="cc")

        # Draw W / H step arches above active scale degrees
        for i in range(len(active_xs) - 1):
            s0, x0 = active_xs[i]
            s1, x1_a = active_xs[i + 1]
            diff = s1 - s0
            slbl = "W" if diff == 2 else ("H" if diff == 1 else f"{diff}st")
            scol = PALETTE["cobalt"] if diff == 2 else (PALETTE["coral"] if diff == 1 else PALETTE["violet"])
            pts = []
            for k in range(11):
                u = k / 10.0
                pts.append([int(round(x0 + (x1_a - x0) * u)), int(round((cy - 24) - 22 * 4.0 * u * (1.0 - u)))])
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, scol, 2, cv2.LINE_AA)
            draw_text(canvas, slbl, ((x0 + x1_a) // 2, cy - 48), role="mono_bold", size=11, color_bgr=scol, anchor="cc")


# ==============================================================================
# 11. YOUTUBE VIDEO CHROME & HUD WIDGETS
# ==============================================================================

class MetronomePendulumHUD:
    """Animated swinging metronome pendulum, BPM readout & glowing 1-2-3-4 beat dots."""

    def __init__(
        self, bpm: float = 120.0, beats_per_bar: int = 4, accent_bgr: Optional[Tuple[int, int, int]] = None
    ) -> None:
        self.bpm = max(20.0, float(bpm))
        self.beats_per_bar = max(1, int(beats_per_bar))
        self.accent_bgr = accent_bgr if accent_bgr is not None else PALETTE["cobalt"]

    def render(self, canvas: np.ndarray, box: Tuple[int, int, int, int], time_s: float = 0.0) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        draw_tactile_card(canvas, (x1, y1, x2, y2), fill_bgr=PALETTE["chalk"], accent_bgr=self.accent_bgr, radius=20, hard_offset_shadow=True)

        beat_len = 60.0 / self.bpm
        beat_f = time_s / beat_len
        cur_beat = int(math.floor(beat_f)) % self.beats_per_bar
        pulse = beat_pulse(time_s, self.bpm, decay=5.5)

        # BPM Readout left
        draw_text(canvas, f"{int(round(self.bpm))}", (x1 + 32, (y1 + y2) // 2 - 8), role="display", size=34, color_bgr=PALETTE["ink"], anchor="cl")
        draw_text(canvas, "BPM", (x1 + 32, (y1 + y2) // 2 + 22), role="mono_bold", size=13, color_bgr=PALETTE["graphite"], anchor="cl")

        # Pendulum arm center
        px = (x1 + x2) // 2 - 10
        py_base = y2 - 20
        arm_len = max(36, (y2 - y1) - 38)
        ang = 0.48 * math.sin(math.pi * beat_f)
        tip_x = int(round(px + math.sin(ang) * arm_len))
        tip_y = int(round(py_base - math.cos(ang) * arm_len))
        cv2.line(canvas, (px, py_base), (tip_x, tip_y), PALETTE["charcoal"], 4, cv2.LINE_AA)
        cv2.circle(canvas, (px, py_base), 6, PALETTE["ink"], -1, cv2.LINE_AA)
        cv2.circle(canvas, (tip_x, tip_y), int(10 + pulse * 4), PALETTE["coral"] if cur_beat == 0 else self.accent_bgr, -1, cv2.LINE_AA)
        cv2.circle(canvas, (tip_x, tip_y), int(10 + pulse * 4), PALETTE["ink"], 2, cv2.LINE_AA)

        # Beat indicator pills right
        bx_start = x2 - 26 - self.beats_per_bar * 34
        by = (y1 + y2) // 2
        for b in range(self.beats_per_bar):
            bcx = bx_start + b * 34 + 14
            is_cur = (b == cur_beat)
            col = PALETTE["coral"] if (b == 0 and is_cur) else (self.accent_bgr if is_cur else PALETTE["alabaster"])
            r = 13 + (int(pulse * 3) if is_cur else 0)
            cv2.circle(canvas, (bcx, by), r, col, -1, cv2.LINE_AA)
            cv2.circle(canvas, (bcx, by), r, PALETTE["ink"] if is_cur else PALETTE["silver_line"], 2, cv2.LINE_AA)
            draw_text(canvas, str(b + 1), (bcx, by), role="mono_bold", size=13, color_bgr=PALETTE["chalk"] if is_cur else PALETTE["graphite"], anchor="cc")


class AudioWaveformRibbon:
    """Colorful beat-reactive audio spectrum bars + smooth waveform ribbon."""

    def __init__(self, title: str = "LIVE AUDIO SPECTRUM", accent_bgr: Optional[Tuple[int, int, int]] = None) -> None:
        self.title = title
        self.accent_bgr = accent_bgr if accent_bgr is not None else PALETTE["teal"]

    def render(
        self,
        canvas: np.ndarray,
        box: Tuple[int, int, int, int],
        time_s: float = 0.0,
        bpm: float = 120.0,
        samples: Optional[Sequence[float]] = None,
    ) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        draw_tactile_card(canvas, (x1, y1, x2, y2), fill_bgr=PALETTE["chalk"], accent_bgr=self.accent_bgr, radius=20, hard_offset_shadow=True)
        draw_text(canvas, self.title, (x1 + 22, y1 + 14), role="mono_bold", size=14, color_bgr=PALETTE["graphite"], anchor="tl")

        gx1, gy1 = x1 + 22, y1 + 42
        gx2, gy2 = x2 - 22, y2 - 18
        n_bars = 28
        bw = (gx2 - gx1) / n_bars
        pulse = beat_pulse(time_s, bpm, decay=4.5)
        cols = [PALETTE["cobalt"], PALETTE["cerulean"], PALETTE["emerald"], PALETTE["marigold"], PALETTE["coral"], PALETTE["magenta"]]

        mid_y = (gy1 + gy2) // 2
        max_h = max(12, (gy2 - gy1) // 2 - 4)
        for i in range(n_bars):
            if samples is not None and len(samples) > 0:
                idx = int((i / n_bars) * len(samples))
                amp = clamp01(abs(float(samples[idx])))
            else:
                env = math.exp(-((i / n_bars - 0.38) ** 2) / 0.18)
                amp = clamp01(0.22 + 0.65 * env * (0.45 + 0.55 * pulse) * (0.65 + 0.35 * math.sin(time_s * 9.0 + i * 0.7)))
            bh = max(4, int(max_h * amp))
            bx1 = int(round(gx1 + i * bw)) + 2
            bx2 = int(round(gx1 + (i + 1) * bw)) - 2
            col = cols[i % len(cols)]
            draw_rounded_rect(canvas, (bx1, mid_y - bh, max(bx1 + 3, bx2), mid_y + bh), radius=4, fill_bgr=col)


class PracticeLoopBar:
    """YouTube chapter progress bar + playback speed + loop counter pill."""

    def __init__(
        self,
        chapters: List[str],
        active_chapter: int = 0,
        speed: str = "1.0x",
        loop_label: str = "LOOP: 4 BARS",
    ) -> None:
        self.chapters = chapters
        self.active_chapter = active_chapter
        self.speed = speed
        self.loop_label = loop_label

    def render(self, canvas: np.ndarray, box: Tuple[int, int, int, int], time_s: float = 0.0) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        draw_tactile_card(canvas, (x1, y1, x2, y2), fill_bgr=PALETTE["chalk"], radius=18, hard_offset_shadow=False)

        # Speed & Loop pills on right
        lw, _ = FONTS.measure(self.loop_label, "mono_bold", 13)
        lp_w = lw + 26
        draw_pill(canvas, (x2 - lp_w - 14, y1 + 10, x2 - 14, y2 - 10), fill_bgr=lighten(PALETTE["emerald"], 0.78), border_bgr=PALETTE["emerald"], border_width=2)
        draw_text(canvas, self.loop_label, (x2 - 14 - lp_w // 2, (y1 + y2) // 2), role="mono_bold", size=13, color_bgr=darken(PALETTE["emerald"], 0.25), anchor="cc")

        sp_x2 = x2 - lp_w - 24
        draw_pill(canvas, (sp_x2 - 76, y1 + 10, sp_x2, y2 - 10), fill_bgr=PALETTE["cobalt"])
        draw_text(canvas, self.speed, (sp_x2 - 38, (y1 + y2) // 2), role="mono_bold", size=14, color_bgr=PALETTE["chalk"], anchor="cc")

        # Chapter pills left
        cx = x1 + 14
        max_cx = sp_x2 - 88
        n = max(1, len(self.chapters))
        cw = max(90, (max_cx - cx - 8 * (n - 1)) // n)
        for i, ch in enumerate(self.chapters):
            is_act = (i == self.active_chapter)
            bx1 = cx + i * (cw + 8)
            bx2 = min(max_cx, bx1 + cw)
            if bx2 <= bx1 + 20:
                break
            draw_pill(
                canvas, (bx1, y1 + 10, bx2, y2 - 10),
                fill_bgr=PALETTE["coral"] if is_act else PALETTE["alabaster"],
                border_bgr=PALETTE["ink"] if is_act else PALETTE["silver_line"],
                border_width=2 if is_act else 1,
            )
            draw_text(canvas, ch, ((bx1 + bx2) // 2, (y1 + y2) // 2), role="mono_bold", size=13, color_bgr=PALETTE["chalk"] if is_act else PALETTE["charcoal"], anchor="cc")


class PiPCameraFrame:
    """Picture-in-Picture Camera Drop Zone (renders real webcam BGR frame or live REC studio card)."""

    def __init__(self, label: str = "OVERHEAD HAND CAM • 4K", accent_bgr: Optional[Tuple[int, int, int]] = None) -> None:
        self.label = label
        self.accent_bgr = accent_bgr if accent_bgr is not None else PALETTE["coral"]

    def render(
        self,
        canvas: np.ndarray,
        box: Tuple[int, int, int, int],
        time_s: float = 0.0,
        bpm: float = 120.0,
        frame: Optional[np.ndarray] = None,
    ) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        draw_tactile_card(canvas, (x1, y1, x2, y2), fill_bgr=PALETTE["chalk"], accent_bgr=self.accent_bgr, radius=20, hard_offset_shadow=True)
        ix1, iy1, ix2, iy2 = x1 + 16, y1 + 16, x2 - 16, y2 - 42

        if frame is not None and frame.size > 0 and ix2 > ix1 and iy2 > iy1:
            resized = cv2.resize(frame, (ix2 - ix1, iy2 - iy1), interpolation=cv2.INTER_AREA)
            canvas[iy1:iy2, ix1:ix2] = resized[:, :, :3]
        else:
            draw_rounded_rect(canvas, (ix1, iy1, ix2, iy2), radius=14, fill_bgr=PALETTE["alabaster"], border_bgr=PALETTE["silver_line"], border_width=2)
            # Stylized camera viewfinder crosshairs
            mcx, mcy = (ix1 + ix2) // 2, (iy1 + iy2) // 2
            cv2.circle(canvas, (mcx, mcy), 26, PALETTE["warm_sand"], 2, cv2.LINE_AA)
            cv2.line(canvas, (mcx - 36, mcy), (mcx + 36, mcy), PALETTE["silver_line"], 1)
            cv2.line(canvas, (mcx, mcy - 36), (mcx, mcy + 36), PALETTE["silver_line"], 1)
            draw_text(canvas, "CAM FEED SLOT", (mcx, mcy + 42), role="mono_bold", size=12, color_bgr=PALETTE["graphite"], anchor="cc")

        # Live REC pill
        blink = (int(time_s * 2) % 2) == 0
        draw_pill(canvas, (ix1 + 10, iy1 + 10, ix1 + 78, iy1 + 32), fill_bgr=PALETTE["ink"])
        cv2.circle(canvas, (ix1 + 24, iy1 + 21), 5, PALETTE["coral"] if blink else PALETTE["graphite"], -1, cv2.LINE_AA)
        draw_text(canvas, "REC", (ix1 + 52, iy1 + 21), role="mono_bold", size=11, color_bgr=PALETTE["chalk"], anchor="cc")
        draw_text(canvas, self.label, ((x1 + x2) // 2, y2 - 21), role="mono_bold", size=13, color_bgr=PALETTE["charcoal"], anchor="cc")


# ==============================================================================
# 12. VIDEO-SERIES RETENTION, RHYTHM BOUNCE, QUIZ, A/B COMPARISON & SONG MAP
# ==============================================================================

class RhythmBounceStrip:
    """
    16th/8th-note Rhythm, Guitar Strumming & Drum Rudiment Sticking Visualizer
    with an animated Bouncing Rhythm Ball tracing parabolic arcs across active beats!
    """

    def __init__(
        self,
        steps: List[Dict[str, Any]],
        mode: str = "strum",  # 'strum' | 'sticking' | 'rhythm'
        swing_pct: int = 50,
        title: str = "RHYTHM & STRUMMING BOUNCE STRIP",
        accent_bgr: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        self.steps = steps
        self.mode = mode
        self.swing_pct = swing_pct
        self.title = title
        self.accent_bgr = accent_bgr if accent_bgr is not None else PALETTE["tangerine"]

    def render(
        self, canvas: np.ndarray, box: Tuple[int, int, int, int], current_step_float: float = 0.0
    ) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        draw_tactile_card(canvas, (x1, y1, x2, y2), fill_bgr=PALETTE["chalk"], accent_bgr=self.accent_bgr, radius=22, hard_offset_shadow=True)
        draw_text(canvas, self.title, (x1 + 22, y1 + 20), role="mono_bold", size=15, color_bgr=PALETTE["graphite"], anchor="tl")

        feel_txt = f"FEEL: {self.swing_pct}% {'SWING' if self.swing_pct > 54 else 'STRAIGHT'}"
        fw, _ = FONTS.measure(feel_txt, "mono_bold", 13)
        fcol = PALETTE["violet"] if self.swing_pct > 54 else PALETTE["cerulean"]
        draw_pill(canvas, (x2 - fw - 44, y1 + 14, x2 - 20, y1 + 40), fill_bgr=lighten(fcol, 0.78), border_bgr=fcol, border_width=2)
        draw_text(canvas, feel_txt, (x2 - 32 - fw // 2, y1 + 27), role="mono_bold", size=13, color_bgr=PALETTE["ink"], anchor="cc")

        n = max(1, len(self.steps))
        gx1, gx2 = x1 + 26, x2 - 26
        lane_top = y1 + 88
        lane_bot = y2 - 22
        step_w = (gx2 - gx1) / n
        sub_labels = ["1", "e", "&", "a"] if n == 16 else ["1", "&"]

        cur_f = current_step_float % n
        cur_idx = int(math.floor(cur_f))
        hit_indices = [i for i, st in enumerate(self.steps) if st.get("active", True) and st.get("symbol", "-") != "-"]
        step_centers = [int(round(gx1 + (i + 0.5) * step_w)) for i in range(n)]

        for i, st in enumerate(self.steps):
            sx1 = int(round(gx1 + i * step_w)) + 3
            sx2 = int(round(gx1 + (i + 1) * step_w)) - 3
            cx = (sx1 + sx2) // 2
            sym = st.get("symbol", "-")
            is_act = st.get("active", True) and sym != "-"
            is_acc = st.get("accent", False)
            is_cur = (i == cur_idx)
            beat_div = 4 if n == 16 else 2
            lbl = str(i // beat_div + 1) if (i % beat_div == 0) else sub_labels[i % beat_div]

            draw_text(
                canvas, lbl, (cx, lane_top + 6),
                role="mono_bold" if (i % beat_div == 0 or is_cur) else "mono_reg",
                size=14, color_bgr=PALETTE["coral"] if is_cur else (PALETTE["ink"] if i % beat_div == 0 else PALETTE["graphite"]), anchor="cc",
            )
            if is_acc:
                draw_text(canvas, ">", (cx, lane_top + 24), role="display", size=16, color_bgr=PALETTE["coral"], anchor="cc")

            cy1, cy2 = lane_top + 36, lane_bot
            if is_act:
                ckey = st.get("color_key")
                if ckey and ckey in PALETTE:
                    col = PALETTE[ckey]
                elif sym in ("↓", "R", "K"):
                    col = PALETTE["cobalt"]
                elif sym in ("↑", "L"):
                    col = PALETTE["emerald"]
                elif sym == "×":
                    col = PALETTE["coral"]
                else:
                    col = PALETTE["marigold"]

                draw_rounded_rect(
                    canvas, (sx1, cy1, sx2, cy2), radius=12,
                    fill_bgr=col if is_cur else lighten(col, 0.72),
                    border_bgr=PALETTE["ink"] if is_cur else col, border_width=3 if is_cur else 2, specular_lip=True,
                )
                sym_col = PALETTE["chalk"] if is_cur else darken(col, 0.25)
                if sym in ("↓", "↑", "×"):
                    _draw_strum_arrow(canvas, (cx, (cy1 + cy2) // 2), sym, size=min(22, (cy2 - cy1) // 2), color_bgr=sym_col)
                else:
                    draw_text(canvas, sym, (cx, (cy1 + cy2) // 2), role="ui_bold", size=24 if len(sym) == 1 else 17, color_bgr=sym_col, anchor="cc")
            else:
                draw_rounded_rect(
                    canvas, (sx1, cy1, sx2, cy2), radius=12,
                    fill_bgr=PALETTE["alabaster"] if ((i // beat_div) % 2 == 0) else PALETTE["vellum"],
                    border_bgr=PALETTE["coral"] if is_cur else PALETTE["silver_line"], border_width=2 if is_cur else 1,
                )
                cv2.circle(canvas, (cx, (cy1 + cy2) // 2), 3, PALETTE["graphite"], -1, cv2.LINE_AA)

        # Parabolic Arc Trails + Bouncing Rhythm Ball
        arc_base_y = lane_top - 4
        if hit_indices:
            prev_hits = [h for h in hit_indices if h <= cur_f]
            if prev_hits:
                h0 = prev_hits[-1]
                next_candidates = [h for h in hit_indices if h > cur_f]
                h1 = next_candidates[0] if next_candidates else (hit_indices[0] + n)
            else:
                h0 = hit_indices[-1] - n
                h1 = hit_indices[0]

            span = max(1.0, float(h1 - h0))
            u = clamp01((cur_f - h0) / span)
            x0 = gx1 + (h0 + 0.5) * step_w
            x1_b = gx1 + (h1 + 0.5) * step_w
            bx = x0 + (x1_b - x0) * u
            if bx < gx1:
                bx += (gx2 - gx1)
            elif bx > gx2:
                bx -= (gx2 - gx1)

            arc_h = min(38.0, 16.0 + span * 5.0)
            by = arc_base_y - arc_h * 4.0 * u * (1.0 - u)

            for k in range(len(hit_indices) - 1):
                a, b = hit_indices[k], hit_indices[k + 1]
                xa, xb = step_centers[a], step_centers[b]
                ah = min(38.0, 16.0 + (b - a) * 5.0)
                pts = [[int(round(xa + (xb - xa) * (s / 12.0))), int(round(arc_base_y - ah * 4.0 * (s / 12.0) * (1.0 - s / 12.0)))] for s in range(13)]
                cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, PALETTE["silver_line"], 2, cv2.LINE_AA)

            if u < 0.16 or u > 0.88:
                cv2.circle(canvas, (int(round(bx)), int(round(arc_base_y))), 18, lighten(PALETTE["coral"], 0.4), 3, cv2.LINE_AA)

            cv2.circle(canvas, (int(round(bx)), int(round(by)) + 3), 11, PALETTE["warm_sand"], -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(bx)), int(round(by))), 11, PALETTE["coral"], -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(bx)), int(round(by))), 11, PALETTE["ink"], 2, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(bx)) - 3, int(round(by)) - 3), 3, PALETTE["chalk"], -1, cv2.LINE_AA)


class EarTrainingQuizCard:
    """Interactive Ear-Training Quiz with circular countdown timer & emerald vector-check reveal."""

    def __init__(
        self,
        question: str,
        choices: List[str],
        correct_idx: int = 3,
        explanation: str = "Notice the bright Major 7th (B) + sparkling 9th (D) on top!",
        reveal_at: float = 3.0,
        title: str = "EAR TRAINING QUIZ • LISTEN & GUESS",
    ) -> None:
        self.question = question
        self.choices = choices[:4]
        self.correct_idx = correct_idx
        self.explanation = explanation
        self.reveal_at = reveal_at
        self.title = title

    def render(self, canvas: np.ndarray, box: Tuple[int, int, int, int], time_s: float = 0.0) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        revealed = time_s >= self.reveal_at
        accent = PALETTE["emerald"] if revealed else PALETTE["magenta"]
        draw_tactile_card(canvas, (x1, y1, x2, y2), fill_bgr=PALETTE["chalk"], accent_bgr=accent, radius=24, hard_offset_shadow=True)
        draw_text(canvas, self.title, (x1 + 22, y1 + 20), role="mono_bold", size=15, color_bgr=PALETTE["graphite"], anchor="tl")

        rcx, rcy = x2 - 60, y1 + 60
        rad = 34
        if not revealed:
            rem = max(0.0, self.reveal_at - time_s)
            frac = clamp01(rem / max(0.1, self.reveal_at))
            cv2.circle(canvas, (rcx, rcy), rad, PALETTE["alabaster"], -1, cv2.LINE_AA)
            cv2.circle(canvas, (rcx, rcy), rad, PALETTE["silver_line"], 4, cv2.LINE_AA)
            cv2.ellipse(canvas, (rcx, rcy), (rad, rad), 0, -90, int(-90 + 360 * frac), PALETTE["magenta"], 6, cv2.LINE_AA)
            draw_text(canvas, f"{int(math.ceil(rem))}", (rcx, rcy), role="display", size=28, color_bgr=PALETTE["ink"], anchor="cc")
        else:
            rev_p = ease_out_back(clamp01((time_s - self.reveal_at) / 0.35))
            r_pop = max(8, int(rad * min(1.08, rev_p)))
            cv2.circle(canvas, (rcx, rcy), r_pop, PALETTE["emerald"], -1, cv2.LINE_AA)
            cv2.circle(canvas, (rcx, rcy), r_pop, PALETTE["ink"], 2, cv2.LINE_AA)
            _draw_vector_check(canvas, (rcx, rcy), int(r_pop * 0.85), PALETTE["chalk"], thickness=5)

        draw_text(canvas, self.question, (x1 + 22, y1 + 54), role="headline", size=26, color_bgr=PALETTE["ink"], anchor="tl")

        letters = ["A", "B", "C", "D"]
        gx1, gy1 = x1 + 22, y1 + 106
        gx2, gy2 = x2 - 22, y2 - 54
        cw = (gx2 - gx1 - 14) // 2
        ch = (gy2 - gy1 - 12) // 2
        for i, ch_txt in enumerate(self.choices):
            col_i, row_i = i % 2, i // 2
            bx1 = gx1 + col_i * (cw + 14)
            by1 = gy1 + row_i * (ch + 12)
            bx2, by2 = bx1 + cw, by1 + ch
            is_right = (i == self.correct_idx)

            if revealed:
                fill = PALETTE["emerald"] if is_right else PALETTE["alabaster"]
                bcol = PALETTE["ink"] if is_right else PALETTE["silver_line"]
                tcol = PALETTE["chalk"] if is_right else PALETTE["graphite"]
                badge_col = PALETTE["ink"] if is_right else PALETTE["silver_line"]
            else:
                c_cycle = [PALETTE["cobalt"], PALETTE["coral"], PALETTE["marigold"], PALETTE["violet"]][i % 4]
                fill, bcol, tcol, badge_col = lighten(c_cycle, 0.84), c_cycle, PALETTE["ink"], c_cycle

            draw_rounded_rect(canvas, (bx1, by1, bx2, by2), radius=14, fill_bgr=fill, border_bgr=bcol, border_width=3 if (revealed and is_right) else 2, specular_lip=True)
            draw_pill(canvas, (bx1 + 10, by1 + 10, bx1 + 42, by2 - 10), fill_bgr=badge_col, border_bgr=PALETTE["ink"] if not revealed or is_right else None, border_width=1)
            draw_text(canvas, letters[i], (bx1 + 26, (by1 + by2) // 2), role="mono_bold", size=16, color_bgr=PALETTE["chalk"], anchor="cc")
            draw_text(canvas, ch_txt, (bx1 + 56, (by1 + by2) // 2), role="ui_bold", size=20, color_bgr=tcol, anchor="cl")

        if revealed:
            draw_pill(canvas, (x1 + 22, y2 - 42, x2 - 22, y2 - 14), fill_bgr=lighten(PALETTE["emerald"], 0.78), border_bgr=PALETTE["emerald"], border_width=2)
            draw_text(canvas, self.explanation, ((x1 + x2) // 2, y2 - 28), role="ui_bold", size=14, color_bgr=darken(PALETTE["emerald"], 0.35), anchor="cc")
        else:
            draw_pill(canvas, (x1 + 22, y2 - 42, x2 - 22, y2 - 14), fill_bgr=PALETTE["alabaster"], border_bgr=PALETTE["silver_line"], border_width=1)
            draw_text(canvas, "LISTEN CAREFULLY — ANSWER REVEALS SOON...", ((x1 + x2) // 2, y2 - 28), role="mono_bold", size=13, color_bgr=PALETTE["graphite"], anchor="cc")


class BeforeAfterComparisonCard:
    """Side-by-Side A/B Musical Comparison Card ('BEFORE vs PRO UPGRADE') with VS medallion."""

    def __init__(
        self,
        left_title: str,
        left_formula: str,
        left_points: List[str],
        right_title: str,
        right_formula: str,
        right_points: List[str],
        title: str = "VOICING UPGRADE • A/B COMPARISON",
    ) -> None:
        self.left_title = left_title
        self.left_formula = left_formula
        self.left_points = left_points
        self.right_title = right_title
        self.right_formula = right_formula
        self.right_points = right_points
        self.title = title

    def render(
        self, canvas: np.ndarray, box: Tuple[int, int, int, int], active_side: str = "right", time_s: float = 1.0
    ) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        draw_tactile_card(canvas, (x1, y1, x2, y2), fill_bgr=PALETTE["chalk"], accent_bgr=PALETTE["cobalt"], radius=24, hard_offset_shadow=True)
        draw_text(canvas, self.title, (x1 + 22, y1 + 20), role="mono_bold", size=15, color_bgr=PALETTE["graphite"], anchor="tl")

        mid_x = (x1 + x2) // 2
        py1, py2 = y1 + 50, y2 - 18
        lx1, lx2 = x1 + 20, mid_x - 16
        rx1, rx2 = mid_x + 16, x2 - 20
        l_act, r_act = (active_side == "left"), (active_side == "right")

        l_col = PALETTE["graphite"] if not l_act else PALETTE["coral"]
        draw_rounded_rect(
            canvas, (lx1, py1, lx2, py2), radius=18,
            fill_bgr=lighten(PALETTE["warm_sand"], 0.45) if not l_act else lighten(PALETTE["coral"], 0.85),
            border_bgr=l_col, border_width=3 if l_act else 2, specular_lip=True,
        )
        draw_pill(canvas, (lx1 + 14, py1 + 14, lx1 + 114, py1 + 40), fill_bgr=PALETTE["graphite"] if not l_act else PALETTE["coral"])
        draw_text(canvas, "BEFORE", (lx1 + 64, py1 + 27), role="mono_bold", size=13, color_bgr=PALETTE["chalk"], anchor="cc")
        draw_text(canvas, self.left_title, (lx1 + 14, py1 + 52), role="headline", size=22, color_bgr=PALETTE["ink"], anchor="tl")
        draw_text(canvas, self.left_formula, (lx1 + 14, py1 + 80), role="mono_bold", size=16, color_bgr=PALETTE["charcoal"], anchor="tl")
        for idx, pt in enumerate(self.left_points[:3]):
            cv2.circle(canvas, (lx1 + 20, py1 + 121 + idx * 24), 3, PALETTE["graphite"], -1, cv2.LINE_AA)
            draw_text(canvas, pt, (lx1 + 32, py1 + 113 + idx * 24), role="ui_body", size=15, color_bgr=PALETTE["charcoal"], anchor="tl")

        r_col = PALETTE["cobalt"]
        draw_rounded_rect(
            canvas, (rx1, py1, rx2, py2), radius=18,
            fill_bgr=lighten(r_col, 0.84) if r_act else PALETTE["alabaster"],
            border_bgr=r_col if r_act else PALETTE["silver_line"], border_width=3 if r_act else 2, specular_lip=True,
        )
        draw_pill(canvas, (rx1 + 14, py1 + 14, rx1 + 132, py1 + 40), fill_bgr=PALETTE["emerald"])
        draw_text(canvas, "PRO UPGRADE", (rx1 + 73, py1 + 27), role="mono_bold", size=13, color_bgr=PALETTE["chalk"], anchor="cc")
        draw_text(canvas, self.right_title, (rx1 + 14, py1 + 52), role="headline", size=22, color_bgr=PALETTE["ink"], anchor="tl")
        draw_text(canvas, self.right_formula, (rx1 + 14, py1 + 80), role="mono_bold", size=16, color_bgr=darken(r_col, 0.15), anchor="tl")
        for idx, pt in enumerate(self.right_points[:3]):
            _draw_vector_check(canvas, (rx1 + 22, py1 + 121 + idx * 24), 12, PALETTE["emerald"], thickness=3)
            draw_text(canvas, pt, (rx1 + 36, py1 + 113 + idx * 24), role="ui_bold", size=15, color_bgr=PALETTE["ink"], anchor="tl")

        vcy = (py1 + py2) // 2
        cv2.circle(canvas, (mid_x, vcy + 3), 24, PALETTE["warm_sand"], -1, cv2.LINE_AA)
        cv2.circle(canvas, (mid_x, vcy), 24, PALETTE["marigold"], -1, cv2.LINE_AA)
        cv2.circle(canvas, (mid_x, vcy), 24, PALETTE["ink"], 3, cv2.LINE_AA)
        draw_text(canvas, "VS", (mid_x, vcy), role="display", size=18, color_bgr=PALETTE["ink"], anchor="cc")


class SongStructureMap:
    """Full Song Form / Arrangement Timeline with Dynamic Energy Curve & Vertical Playhead."""

    def __init__(self, sections: List[Dict[str, Any]], title: str = "SONG ARRANGEMENT & ENERGY MAP") -> None:
        self.sections = sections
        self.title = title

    def render(self, canvas: np.ndarray, box: Tuple[int, int, int, int], progress: float = 0.35) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        draw_tactile_card(canvas, (x1, y1, x2, y2), fill_bgr=PALETTE["chalk"], accent_bgr=PALETTE["teal"], radius=22, hard_offset_shadow=True)
        draw_text(canvas, self.title, (x1 + 22, y1 + 20), role="mono_bold", size=15, color_bgr=PALETTE["graphite"], anchor="tl")

        bx1, by1 = x1 + 22, y1 + 52
        bx2, by2 = x2 - 22, y2 - 18
        total_bars = max(1, sum(s.get("bars", 4) for s in self.sections))
        gap = 8
        avail_w = (bx2 - bx1) - gap * max(0, len(self.sections) - 1)

        cx = bx1
        acc_bars = 0.0
        energy_pts: List[List[int]] = []

        for sec in self.sections:
            sb = sec.get("bars", 4)
            sw = max(60, int(avail_w * (sb / total_bars)))
            sx1, sx2 = cx, min(bx2, cx + sw)
            s_start = acc_bars / total_bars
            s_end = (acc_bars + sb) / total_bars
            is_cur = s_start <= progress < s_end
            col = PALETTE.get(sec.get("color_key", "cobalt"), PALETTE["cobalt"])
            en = clamp01(sec.get("energy", 0.5))

            draw_rounded_rect(
                canvas, (sx1, by1, sx2, by2), radius=14,
                fill_bgr=lighten(col, 0.65 if is_cur else 0.86),
                border_bgr=col if is_cur else PALETTE["silver_line"], border_width=3 if is_cur else 2,
            )
            eh = int((by2 - by1 - 44) * en)
            draw_rounded_rect(canvas, (sx1 + 6, by2 - 6 - eh, sx2 - 6, by2 - 6), radius=10, fill_bgr=col, fill_alpha=0.22 if not is_cur else 0.35
            )
            energy_pts.append([(sx1 + sx2) // 2, by2 - 8 - eh])

            draw_text(
                canvas, sec["name"], ((sx1 + sx2) // 2, by1 + 20),
                role="ui_bold", size=15, color_bgr=PALETTE["ink"], anchor="cc"
            )
            draw_text(
                canvas, f"{sb} bars", ((sx1 + sx2) // 2, by1 + 40),
                role="mono_bold", size=12, color_bgr=PALETTE["graphite"], anchor="cc"
            )

            # Mini instrument dots
            insts = sec.get("instruments", [])
            if insts and sw > 95:
                inst_txt = " · ".join(insts)
                draw_text(
                    canvas, inst_txt, ((sx1 + sx2) // 2, by2 - 18),
                    role="mono_bold", size=11, color_bgr=darken(col, 0.25), anchor="cc"
                )

            cx = sx2 + gap
            acc_bars += sb

        if len(energy_pts) >= 2:
            cv2.polylines(canvas, [np.array(energy_pts, dtype=np.int32)], False, PALETTE["ink"], 2, cv2.LINE_AA)
            for pt in energy_pts:
                cv2.circle(canvas, tuple(pt), 4, PALETTE["coral"], -1, cv2.LINE_AA)

        ph_x = int(bx1 + (bx2 - bx1) * clamp01(progress))
        cv2.line(canvas, (ph_x, by1 - 6), (ph_x, by2 + 6), PALETTE["coral"], 4, cv2.LINE_AA)
        cv2.circle(canvas, (ph_x, by1 - 6), 6, PALETTE["coral"], -1, cv2.LINE_AA)


class CountInOverlay:
    """Big Kinetic Rhythmic Count-In Badge ('1', '2', '3', '4!') with concentric beat shockwaves."""

    def __init__(
        self,
        bpm: float = 120.0,
        beats: int = 4,
        labels: Optional[List[str]] = None,
        radius: int = 58,
    ) -> None:
        self.bpm = max(1.0, float(bpm))
        self.beats = max(1, int(beats))
        self.labels = labels or [str(i + 1) for i in range(self.beats)]
        self.radius = int(radius)

    def render(self, canvas: np.ndarray, center: Tuple[int, int], time_s: float = 0.0) -> None:
        beat_len = 60.0 / self.bpm
        idx = int(math.floor(time_s / beat_len))
        if idx < 0 or idx >= self.beats:
            return
        local_t = (time_s % beat_len) / beat_len
        pop = ease_out_back(clamp01(local_t / 0.28))
        imp = math.exp(-5.0 * local_t)
        cx, cy = int(center[0]), int(center[1])
        col = [PALETTE["cobalt"], PALETTE["emerald"], PALETTE["marigold"], PALETTE["coral"]][idx % 4]
        r = int(self.radius * (0.7 + 0.35 * pop))

        # Expanding shockwave ring
        ring_r = int(r + (1.0 - imp) * (self.radius * 0.85))
        cv2.circle(canvas, (cx, cy), ring_r, col, 4, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy + 5), r, PALETTE["ink"], -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), r, col, -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), r, PALETTE["ink"], 3, cv2.LINE_AA)
        lbl = self.labels[idx] if idx < len(self.labels) else str(idx + 1)
        draw_text(
            canvas, lbl, (cx, cy),
            role="display", size=max(18, int(self.radius * 0.9)),
            color_bgr=PALETTE["chalk"], anchor="cc"
        )


class EpisodeIntroCard:
    """Series Episode Opener Card with Level Meter & Instrument Lineup Pills."""

    def __init__(
        self,
        series_name: str = "MODERN HARMONY SERIES",
        episode_num: int = 4,
        title: str = "Neo-Soul Chords Across Guitar, Keys & Bass",
        level: int = 3,
        instruments: Optional[List[str]] = None,
    ) -> None:
        self.series_name = series_name
        self.episode_num = episode_num
        self.title = title
        self.level = max(1, min(5, level))
        self.instruments = instruments or ["GUITAR", "BASS", "PIANO", "DRUMS"]

    def render(self, canvas: np.ndarray, box: Tuple[int, int, int, int], time_s: float = 1.0) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        draw_tactile_card(canvas, (x1, y1, x2, y2), fill_bgr=PALETTE["chalk"], accent_bgr=PALETTE["magenta"], radius=28, hard_offset_shadow=True)
        draw_matisse_blob(canvas, (x2 - 90, y1 + 85), 75, 55, lighten(PALETTE["marigold"], 0.45), alpha=0.65, seed=9, phase=time_s * 0.7)
        draw_washi_tape(canvas, (x1 + 120, y1 + 4), width=130, height=24, angle_deg=-4.0, color_bgr=PALETTE["emerald"])

        ep_txt = f"EP. {self.episode_num:02d} • {self.series_name}"
        ew, _ = FONTS.measure(ep_txt, "badge", 16)
        draw_pill(canvas, (x1 + 28, y1 + 28, x1 + 56 + ew, y1 + 62), fill_bgr=PALETTE["cobalt"], border_bgr=PALETTE["ink"], border_width=2)
        draw_text(canvas, ep_txt, (x1 + 42 + ew // 2, y1 + 45), role="badge", size=16, color_bgr=PALETTE["chalk"], anchor="cc")

        draw_text(canvas, self.title, (x1 + 28, y1 + 82), role="display", size=34, color_bgr=PALETTE["ink"], anchor="tl")

        iy = y2 - 58
        ix = x1 + 28
        inst_cols = {"GUITAR": PALETTE["coral"], "BASS": PALETTE["tangerine"], "PIANO": PALETTE["cobalt"], "DRUMS": PALETTE["emerald"]}
        for inst in self.instruments:
            ic = inst_cols.get(inst.upper(), PALETTE["violet"])
            tw, _ = FONTS.measure(inst, "mono_bold", 14)
            pw = tw + 26
            draw_pill(canvas, (ix, iy, ix + pw, iy + 34), fill_bgr=lighten(ic, 0.76), border_bgr=ic, border_width=2)
            draw_text(canvas, inst, (ix + pw // 2, iy + 17), role="mono_bold", size=14, color_bgr=darken(ic, 0.25), anchor="cc")
            ix += pw + 10

        mx = x2 - 190
        draw_text(canvas, "LEVEL", (mx - 12, iy + 17), role="mono_bold", size=14, color_bgr=PALETTE["graphite"], anchor="cr")
        for li in range(5):
            bx = mx + li * 30
            col = PALETTE["coral"] if li < self.level else PALETTE["alabaster"]
            draw_rounded_rect(
                canvas, (bx, iy + 5, bx + 22, iy + 29), radius=6,
                fill_bgr=col, border_bgr=PALETTE["ink"] if li < self.level else PALETTE["silver_line"], border_width=2
            )


class YouTubeEndScreenCard:
    """Bright Daylight YouTube End-Screen Template with 2 Video Slots & Subscribe Medallion."""

    def __init__(
        self,
        channel_name: str = "MUSE STUDIO LAB",
        takeaway: str = "Practice at 0.75x speed first, lock Kick & Bass, then add 9ths!",
        next_title: str = "EP. 05 • Dominant 13th Turnarounds",
        playalong_title: str = "10-Min Jam Track (108 BPM)",
    ) -> None:
        self.channel_name = channel_name
        self.takeaway = takeaway
        self.next_title = next_title
        self.playalong_title = playalong_title

    def render(self, canvas: np.ndarray, box: Tuple[int, int, int, int], time_s: float = 1.0) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        draw_tactile_card(canvas, (x1, y1, x2, y2), fill_bgr=PALETTE["chalk"], accent_bgr=PALETTE["coral"], radius=26, hard_offset_shadow=True)
        draw_text(canvas, "END SCREEN • NEXT IN SERIES", (x1 + 24, y1 + 22), role="mono_bold", size=15, color_bgr=PALETTE["graphite"], anchor="tl")

        # Takeaway banner
        draw_pill(canvas, (x1 + 24, y1 + 52, x2 - 24, y1 + 92), fill_bgr=lighten(PALETTE["marigold"], 0.65), border_bgr=PALETTE["ink"], border_width=2)
        draw_text(canvas, f"KEY TAKEAWAY:  {self.takeaway}", ((x1 + x2) // 2, y1 + 72), role="ui_bold", size=17, color_bgr=PALETTE["ink"], anchor="cc")

        slot_y1, slot_y2 = y1 + 112, y2 - 24
        slot_w = int((x2 - x1 - 240) / 2)
        cx = (x1 + x2) // 2

        # Left slot
        draw_rounded_rect(
            canvas, (x1 + 24, slot_y1, x1 + 24 + slot_w, slot_y2), radius=18,
            fill_bgr=lighten(PALETTE["cobalt"], 0.85), border_bgr=PALETTE["cobalt"], border_width=3
        )
        draw_pill(canvas, (x1 + 40, slot_y1 + 16, x1 + 168, slot_y1 + 44), fill_bgr=PALETTE["cobalt"])
        draw_text(canvas, "UP NEXT", (x1 + 104, slot_y1 + 30), role="mono_bold", size=13, color_bgr=PALETTE["chalk"], anchor="cc")
        draw_text(canvas, self.next_title, (x1 + 24 + slot_w // 2, (slot_y1 + slot_y2) // 2 + 12), role="headline", size=20, color_bgr=PALETTE["ink"], anchor="cc")

        # Right slot
        rx1 = x2 - 24 - slot_w
        draw_rounded_rect(
            canvas, (rx1, slot_y1, x2 - 24, slot_y2), radius=18,
            fill_bgr=lighten(PALETTE["emerald"], 0.85), border_bgr=PALETTE["emerald"], border_width=3
        )
        draw_pill(canvas, (rx1 + 16, slot_y1 + 16, rx1 + 178, slot_y1 + 44), fill_bgr=PALETTE["emerald"])
        draw_text(canvas, "PLAY-ALONG JAM", (rx1 + 97, slot_y1 + 30), role="mono_bold", size=13, color_bgr=PALETTE["chalk"], anchor="cc")
        draw_text(canvas, self.playalong_title, (rx1 + slot_w // 2, (slot_y1 + slot_y2) // 2 + 12), role="headline", size=20, color_bgr=PALETTE["ink"], anchor="cc")

        # Center Subscribe Circle
        pulse = beat_pulse(time_s, 110.0, decay=5.0)
        sc_y = (slot_y1 + slot_y2) // 2
        sr = int(64 + pulse * 5)
        cv2.circle(canvas, (cx, sc_y + 4), sr, PALETTE["warm_sand"], -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, sc_y), sr, PALETTE["coral"], -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, sc_y), sr, PALETTE["ink"], 3, cv2.LINE_AA)
        draw_text(canvas, "SUB", (cx, sc_y - 10), role="display", size=28, color_bgr=PALETTE["chalk"], anchor="cc")
        draw_text(canvas, self.channel_name[:12], (cx, sc_y + 22), role="mono_bold", size=11, color_bgr=PALETTE["chalk"], anchor="cc")


# ==============================================================================
# 13. SCENE COMPOSER (16:9, 9:16 SHORTS, BGRA OVERLAYS & MP4 EXPORT)
# ==============================================================================

class SceneComposer:
    """
    Video Production Scene Manager:
      - Standard 16:9 (1920x1080) and 9:16 Shorts/Reels (1080x1920)
      - Transparent BGRA overlay rendering for direct premiere/after-effects compositing
      - Direct MP4 H.264/mp4v video encoding
    """

    def __init__(
        self,
        width: int = 1920,
        height: int = 1080,
        bg_style: str = "dot_notebook",
        transparent: bool = False,
    ) -> None:
        self.width = width
        self.height = height
        self.bg_style = bg_style
        self.transparent = transparent

    def new_canvas(self, time_s: float = 0.0) -> np.ndarray:
        return render_background(
            self.width, self.height, style=self.bg_style, time_s=time_s, transparent=self.transparent
        )

    def render_video(
        self,
        output_mp4_path: str,
        duration_s: float = 3.0,
        fps: int = 30,
        draw_fn: Optional[Callable[[np.ndarray, float], None]] = None,
    ) -> str:
        """Render and encode an MP4 video clip."""
        os.makedirs(os.path.dirname(os.path.abspath(output_mp4_path)) or ".", exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_mp4_path, fourcc, float(fps), (self.width, self.height))
        if not writer.isOpened():
            raise RuntimeError(f"Could not open VideoWriter for {output_mp4_path}")

        total_frames = int(round(duration_s * fps))
        for i in range(total_frames):
            t = i / float(fps)
            canvas = self.new_canvas(time_s=t)
            if draw_fn is not None:
                draw_fn(canvas, t)
            bgr = canvas[:, :, :3] if canvas.shape[2] == 4 else canvas
            writer.write(bgr)

        writer.release()
        return output_mp4_path

    def export_transparent_pngs(
        self,
        output_dir: str,
        duration_s: float = 1.0,
        fps: int = 10,
        draw_fn: Optional[Callable[[np.ndarray, float], None]] = None,
        prefix: str = "overlay_",
    ) -> int:
        """Export a frame sequence of transparent 32-bit BGRA PNGs."""
        os.makedirs(output_dir, exist_ok=True)
        total_frames = int(round(duration_s * fps))
        for i in range(total_frames):
            t = i / float(fps)
            canvas = np.zeros((self.height, self.width, 4), dtype=np.uint8)
            if draw_fn is not None:
                draw_fn(canvas, t)
            p = os.path.join(output_dir, f"{prefix}{i:05d}.png")
            cv2.imwrite(p, canvas)
        return total_frames


# ==============================================================================
# 14. 7 ONE-CALL MULTI-INSTRUMENT VIDEO PRESETS
# ==============================================================================

def render_full_band_scene(time_s: float = 1.05, bpm: float = 108.0, bg_style: str = "dot_notebook") -> np.ndarray:
    """1920x1080 Full-Band Ensemble Sync: Guitar + Bass + Falling Piano + FL Drums + Lyrics + Timeline."""
    sc = SceneComposer(1920, 1080, bg_style=bg_style)
    c = sc.new_canvas(time_s=time_s)

    KineticTitleBanner(
        title="Full-Band Groove Sync • Episode 04",
        subtitle="Guitar + Bass + Keys + Drums + Lyrics Locked Together",
        tag="FULL BAND PLAYTHROUGH",
        accent_bgr=PALETTE["cobalt"], highlight_bgr=PALETTE["marigold"],
    ).render(c, (54, 24), time_s=time_s + 0.8, scale=0.76)

    MetronomePendulumHUD(bpm=bpm).render(c, (1350, 28, 1866, 146), time_s=time_s)

    GuitarFretboard(
        tuning="guitar_std", start_fret=0, end_fret=9, wood="maple", root_pc=0,
        title="GUITAR • Cmaj9 VOICING"
    ).render(c, (54, 174, 940, 444), time_s=time_s, active_notes=[
        {"string": 1, "fret": 3, "triggered_at": 0.90, "is_root": True},
        {"string": 2, "fret": 2, "triggered_at": 0.94},
        {"string": 3, "fret": 4, "triggered_at": 0.98},
        {"string": 4, "fret": 3, "triggered_at": 1.02},
    ])

    GuitarFretboard(
        tuning="bass_4", start_fret=0, end_fret=9, wood="rosewood", root_pc=0,
        title="BASS • ROOT-5TH-OCTAVE LOCK", label_mode="note"
    ).render(c, (54, 462, 940, 690), time_s=time_s, active_notes=[
        {"string": 1, "fret": 3, "triggered_at": 0.96, "is_root": True},
        {"string": 2, "fret": 5, "triggered_at": 0.72},
    ])

    kb = StudioPianoKeyboard(start_midi=48, end_midi=76, root_pc=0)
    roll_ev = [
        {"midi": parse_note_midi("C3"), "start": 0.2, "duration": 1.4, "hand": "LH"},
        {"midi": parse_note_midi("G3"), "start": 0.4, "duration": 1.2, "hand": "LH"},
        {"midi": parse_note_midi("E4"), "start": 0.6, "duration": 1.0, "hand": "RH"},
        {"midi": parse_note_midi("B4"), "start": 0.8, "duration": 0.9, "hand": "RH"},
        {"midi": parse_note_midi("D5"), "start": 1.0, "duration": 0.8, "hand": "RH"},
        {"midi": parse_note_midi("A3"), "start": 1.8, "duration": 1.1, "hand": "LH"},
        {"midi": parse_note_midi("C5"), "start": 2.1, "duration": 0.9, "hand": "RH"},
    ]
    PianoRollFallingNotes(kb, roll_ev, lookahead_s=2.0, title="KEYS • FALLING VERTICAL BARS").render(
        c, (966, 174, 1866, 560), time_s=time_s, bpm=bpm
    )

    pat = {
        "CLOSED_HH": [0.9, 0.4, 0.8, 0.4, 0.9, 0.4, 0.8, 0.4, 0.9, 0.4, 0.8, 0.4, 0.9, 0.4, 0.9, 0.5],
        "SNARE":     [0, 0, 0, 0, 1.0, 0, 0, 0.35, 0, 0, 0, 0, 1.0, 0, 0, 0.4],
        "KICK":      [1.0, 0, 0, 0.75, 0, 0, 0.85, 0, 0.9, 0, 0.75, 0, 0, 0, 0, 0],
    }
    step_f = (time_s / (60.0 / bpm / 4.0)) % 16.0
    FLStudioStepSequencer(pat, steps=16, title="DRUMS • 16-STEP GROOVE").render(
        c, (966, 578, 1866, 828), current_step_float=step_f
    )

    BeatSyncedKaraokeLyrics([
        {"text": "Lock",      "start": 0.0, "end": 0.5, "chord": "Cmaj9"},
        {"text": "the",       "start": 0.5, "end": 0.9, "chord": None},
        {"text": "band",      "start": 0.9, "end": 1.4, "chord": "Am11"},
        {"text": "together!", "start": 1.4, "end": 2.2, "chord": "G13"},
    ]).render(c, (54, 710, 940, 886), time_s=time_s)

    ChordProgressionTimeline([
        {"chord": "Cmaj9", "roman": "Imaj9", "bars": 1.0, "accent_key": "cobalt"},
        {"chord": "Am11",  "roman": "vi11",  "bars": 1.0, "accent_key": "violet"},
        {"chord": "Dm9",   "roman": "ii9",   "bars": 1.0, "accent_key": "emerald"},
        {"chord": "G13",   "roman": "V13",   "bars": 1.0, "accent_key": "coral"},
    ], bpm=bpm).render(c, (54, 904, 1866, 1052), time_s=time_s)
    return c


def render_guitar_lesson_scene(time_s: float = 1.1, bpm: float = 104.0, bg_style: str = "music_manuscript") -> np.ndarray:
    """1920x1080 Guitar Playthrough & Strumming Lesson Layout."""
    sc = SceneComposer(1920, 1080, bg_style=bg_style)
    c = sc.new_canvas(time_s=time_s)
    KineticTitleBanner("Guitar Neo-Soul Lesson", "Fretboard + Chord Charts + Strum Bounce + Scrolling TAB", tag="GUITAR LESSON", accent_bgr=PALETTE["coral"]).render(c, (60, 28), time_s=time_s + 0.8, scale=0.80)
    MetronomePendulumHUD(bpm=bpm).render(c, (1340, 32, 1860, 152), time_s=time_s)
    GuitarFretboard(
        tuning="guitar_std", start_fret=0, end_fret=12, wood="maple", root_pc=9, title="GUITAR NECK • Am9 VOICING"
    ).render(
        c, (60, 186, 1340, 490), time_s=time_s,
        active_notes=[
            {"string": 0, "fret": 5, "is_root": True, "triggered_at": time_s - 0.1},
            {"string": 2, "fret": 5}, {"string": 3, "fret": 5}, {"string": 4, "fret": 5}, {"string": 5, "fret": 7}
        ],
        barres=[{"fret": 5, "from_str": 0, "to_str": 4, "color_bgr": PALETTE["cobalt"]}],
    )
    ChordBoxDiagram("Am9", [5, None, 5, 5, 5, 7], [1, 0, 1, 1, 1, 3], root_pc=9, base_fret=5).render(c, (1368, 186, 1604, 490), time_s=time_s, strum_at=time_s - 0.12)
    ChordBoxDiagram("D9", [None, 5, 4, 5, 5, None], [0, 2, 1, 3, 4, 0], root_pc=2, base_fret=4, accent_bgr=PALETTE["emerald"]).render(c, (1624, 186, 1860, 490), time_s=time_s)
    strum = [{"symbol": s, "active": s != "-", "accent": i % 4 == 0} for i, s in enumerate(["↓", "-", "↓", "↑", "×", "-", "↑", "↓", "↓", "-", "↑", "↑", "×", "↑", "↓", "↑"])]
    step_f = (time_s / (60.0 / bpm / 4.0)) % 16.0
    RhythmBounceStrip(strum, mode="strum", swing_pct=60).render(c, (60, 512, 1860, 742), current_step_float=step_f)
    AnimatedTablatureRail(
        num_strings=6,
        events=[
            {"time": 0.5, "string": 0, "fret": 5, "is_root": True},
            {"time": 1.0, "string": 3, "fret": 7, "tech": "h"},
            {"time": 1.5, "string": 5, "fret": 7}
        ]
    ).render(c, (60, 764, 1860, 1034), time_s=time_s, bpm=bpm)
    return c


def render_piano_playthrough(time_s: float = 1.25, bpm: float = 116.0, bg_style: str = "drafting_grid") -> np.ndarray:
    """1920x1080 Piano Falling Bars Playthrough + Chord Hero + Lyrics."""
    sc = SceneComposer(1920, 1080, bg_style=bg_style)
    c = sc.new_canvas(time_s=time_s)
    KineticTitleBanner("Piano Falling Bars Playthrough", "Interval-Coded Keys • LH/RH Split • Active Chord Recipe", tag="PIANO PLAYTHROUGH").render(c, (60, 28), time_s=time_s + 0.8, scale=0.80)
    ChordHeroCard("Cmaj9", [("R", "C"), ("3", "E"), ("5", "G"), ("7", "B"), ("9", "D")], roman="Imaj9", subtitle="Open Neo-Soul Spread").render(c, (1300, 30, 1860, 260), time_s=time_s + 0.8)
    kb = StudioPianoKeyboard(start_midi=48, end_midi=84, root_pc=0)
    evs = [
        {"midi": parse_note_midi("C3"), "start": 0.3, "duration": 1.5, "hand": "LH"},
        {"midi": parse_note_midi("G3"), "start": 0.5, "duration": 1.3, "hand": "LH"},
        {"midi": parse_note_midi("E4"), "start": 0.7, "duration": 1.1, "hand": "RH"},
        {"midi": parse_note_midi("B4"), "start": 0.9, "duration": 1.0, "hand": "RH"},
        {"midi": parse_note_midi("D5"), "start": 1.1, "duration": 0.9, "hand": "RH"},
    ]
    PianoRollFallingNotes(kb, evs, lookahead_s=2.2).render(c, (60, 280, 1860, 820), time_s=time_s, bpm=bpm)
    BeatSyncedKaraokeLyrics([
        {"text": "Watch", "start": 0.2, "end": 0.7, "chord": "Cmaj9"},
        {"text": "the",   "start": 0.7, "end": 1.1, "chord": None},
        {"text": "notes", "start": 1.1, "end": 1.6, "chord": "Am11"},
        {"text": "land!", "start": 1.6, "end": 2.2, "chord": "G13"},
    ]).render(c, (60, 842, 1860, 1040), time_s=time_s)
    return c


def render_drums_breakdown(time_s: float = 0.62, bpm: float = 112.0, bg_style: str = "cork_desk") -> np.ndarray:
    """1920x1080 Drums Breakdown: FL Step Sequencer + Live Kit + Drum Staff + Loop Bar."""
    sc = SceneComposer(1920, 1080, bg_style=bg_style)
    c = sc.new_canvas(time_s=time_s)
    KineticTitleBanner("Drums Groove Breakdown", "FL Step Grid + Live Drum Kit + Synced Notation", tag="DRUMS LESSON", accent_bgr=PALETTE["coral"]).render(c, (60, 36), time_s=time_s + 0.8, scale=0.80)
    MetronomePendulumHUD(bpm=bpm).render(c, (1320, 40, 1860, 168), time_s=time_s)
    pat = {
        "CRASH": [1.0] + [0] * 15, "OPEN_HH": [0, 0, 0, 0, 0, 0, 0.9, 0] * 2,
        "CLOSED_HH": [0.9, 0.5, 0.8, 0.4] * 4, "SNARE": [0, 0, 0, 0, 1.0, 0, 0, 0.35] * 2, "KICK": [1.0, 0, 0, 0.75, 0, 0, 0.85, 0] * 2,
    }
    step_f = (time_s / (60.0 / bpm / 4.0)) % 16.0
    kit_c = InteractiveDrumKit().render(c, (1120, 196, 1860, 735), time_s=time_s, hits={"SNARE": time_s - 0.04, "CLOSED_HH": time_s - 0.04})
    FLStudioStepSequencer(pat, steps=16).render(c, (60, 196, 1094, 735), current_step_float=step_f, kit_centers=kit_c)
    AnimatedSheetMusicStaff(clef="drum", bars=1, bpm=bpm).render(
        c, (60, 756, 1860, 974),
        events=[
            {"time": 0.00, "duration": 0.25, "drums": ["KICK", "CRASH"], "beam_group": 1},
            {"time": 0.54, "duration": 0.25, "drums": ["SNARE", "CLOSED_HH"], "beam_group": 1},
        ],
        time_s=time_s
    )
    PracticeLoopBar(["01 Kit", "02 Groove", "03 Fills"], active_chapter=1, speed="0.75x").render(c, (60, 992, 1860, 1052), time_s=time_s)
    return c


def render_ear_training_quiz(time_s: float = 1.4, bpm: float = 100.0, bg_style: str = "matisse_gouache") -> np.ndarray:
    """1920x1080 Ear-Training Quiz Show Layout."""
    sc = SceneComposer(1920, 1080, bg_style=bg_style)
    c = sc.new_canvas(time_s=time_s)
    KineticTitleBanner("Ear-Training Chord Challenge", "Listen to the Audio Spectrum & Guess Before Time Runs Out!", tag="EAR TRAINING QUIZ", accent_bgr=PALETTE["magenta"]).render(c, (60, 32), time_s=time_s + 0.8, scale=0.80)
    MetronomePendulumHUD(bpm=bpm).render(c, (1340, 36, 1860, 160), time_s=time_s)
    EarTrainingQuizCard("Identify the chord quality:", ["Cmaj7", "Cm7", "C7sus4", "Cmaj9"], 3, reveal_at=3.0).render(c, (60, 200, 1000, 560), time_s=time_s)
    AudioWaveformRibbon(title="MYSTERY AUDIO SPECTRUM").render(c, (1030, 200, 1860, 560), time_s=time_s, bpm=bpm)
    active = [{"midi": parse_note_midi(n), "triggered_at": 0.5} for n in ["C3", "G3", "E4", "B4", "D5"]] if time_s >= 3.0 else []
    StudioPianoKeyboard(start_midi=48, end_midi=79, root_pc=0, title="REVEAL KEYBOARD (LIGHTS UP AT ANSWER)").render(c, (60, 590, 1860, 1030), time_s=time_s, active_notes=active)
    return c


def render_theory_comparison(time_s: float = 1.1, bpm: float = 110.0, bg_style: str = "dot_notebook") -> np.ndarray:
    """1920x1080 Music Theory & A/B Comparison Deep Dive Layout."""
    sc = SceneComposer(1920, 1080, bg_style=bg_style)
    c = sc.new_canvas(time_s=time_s)
    KineticTitleBanner("Harmony Upgrade: Triads vs Neo-Soul 9ths", "Before/After Comparison + Circle of Fifths + Interval Formula", tag="THEORY DEEP DIVE").render(c, (60, 28), time_s=time_s + 0.8, scale=0.80)
    BeforeAfterComparisonCard(
        "Basic Triad", "R - 3 - 5", ["Closed block voicing", "Limited upper color", "Standard pop sound"],
        "Neo-Soul 9th", "R - 5 | 3 - 7 - 9", ["Open shell left hand", "Rich 3-7-9 cluster", "Lush modern shimmer"],
    ).render(c, (60, 196, 1140, 520), active_side="right", time_s=time_s)
    CircleOfFifthsWheel(key_index=0).render(c, (1170, 196, 1860, 680), time_s=time_s)
    IntervalRuler(root_pc=0, scale_intervals=SCALES["Major"]).render(c, (60, 546, 1140, 740), time_s=time_s)
    SongStructureMap([
        {"name": "INTRO",  "bars": 4, "energy": 0.35, "color_key": "cerulean", "instruments": ["KEYS"]},
        {"name": "VERSE",  "bars": 8, "energy": 0.60, "color_key": "cobalt",   "instruments": ["KEYS", "BASS"]},
        {"name": "CHORUS", "bars": 8, "energy": 0.92, "color_key": "coral",    "instruments": ["FULL BAND"]},
    ]).render(c, (60, 764, 1860, 1034), progress=0.45)
    return c


def render_shorts_vertical_scene(time_s: float = 0.95, bpm: float = 108.0) -> np.ndarray:
    """1080x1920 Vertical YouTube Shorts / Reels Multi-Instrument Lesson Frame."""
    sc = SceneComposer(1080, 1920, bg_style="dot_notebook")
    c = sc.new_canvas(time_s=time_s)
    KineticTitleBanner(
        title="Neo-Soul Cmaj9 Groove",
        subtitle="Piano + Guitar + Drums Playthrough",
        tag="SHORTS LESSON • 9:16",
        accent_bgr=PALETTE["magenta"], highlight_bgr=PALETTE["marigold"]
    ).render(c, (52, 54), time_s=time_s + 0.8, scale=0.88)
    MetronomePendulumHUD(bpm=bpm).render(c, (52, 248, 1028, 368), time_s=time_s)
    GuitarFretboard(
        tuning="guitar_std", start_fret=0, end_fret=8, wood="maple", root_pc=0,
        title="GUITAR • Cmaj9 OPEN VOICING"
    ).render(c, (52, 392, 1028, 690), time_s=time_s, active_notes=[
        {"string": 1, "fret": 3, "triggered_at": 0.4, "is_root": True},
        {"string": 2, "fret": 2, "triggered_at": 0.4},
        {"string": 3, "fret": 4, "triggered_at": 0.7},
        {"string": 4, "fret": 3, "triggered_at": 1.0},
    ])
    kb = StudioPianoKeyboard(start_midi=48, end_midi=72, root_pc=0)
    roll_ev = [
        {"midi": parse_note_midi("C3"), "start": 0.2, "duration": 1.2, "hand": "LH"},
        {"midi": parse_note_midi("G3"), "start": 0.4, "duration": 1.0, "hand": "LH"},
        {"midi": parse_note_midi("E4"), "start": 0.6, "duration": 0.9, "hand": "RH"},
        {"midi": parse_note_midi("B4"), "start": 0.8, "duration": 0.8, "hand": "RH"},
        {"midi": parse_note_midi("D5"), "start": 1.1, "duration": 0.7, "hand": "RH"},
        {"midi": parse_note_midi("A3"), "start": 1.7, "duration": 1.0, "hand": "LH"},
        {"midi": parse_note_midi("C4"), "start": 1.9, "duration": 0.8, "hand": "RH"},
    ]
    PianoRollFallingNotes(kb, roll_ev, lookahead_s=2.0, title="PIANO FALLING BARS").render(
        c, (52, 714, 1028, 1210), time_s=time_s, bpm=bpm
    )
    mini_pat = {
        "CLOSED_HH": [0.9, 0.4, 0.8, 0.4, 0.9, 0.4, 0.8, 0.4, 0.9, 0.4, 0.8, 0.4, 0.9, 0.4, 0.9, 0.5],
        "SNARE":     [0, 0, 0, 0, 1.0, 0, 0, 0.3, 0, 0, 0, 0, 1.0, 0, 0, 0],
        "KICK":      [1.0, 0, 0, 0.8, 0, 0, 0.75, 0, 0.9, 0, 0, 0, 0, 0, 0.6, 0],
    }
    FLStudioStepSequencer(mini_pat, steps=16, title="DRUM GROOVE (16 STEPS)").render(
        c, (52, 1234, 1028, 1525), current_step_float=(time_s * 7.2) % 16
    )
    BeatSyncedKaraokeLyrics([
        {"text": "Feel",   "start": 0.0, "end": 0.5, "chord": "Cmaj9"},
        {"text": "the",    "start": 0.5, "end": 0.9, "chord": None},
        {"text": "bright", "start": 0.9, "end": 1.4, "chord": "Am11"},
        {"text": "groove", "start": 1.4, "end": 2.0, "chord": "Dm9"},
    ]).render(c, (52, 1550, 1028, 1735), time_s=time_s)
    ChordProgressionTimeline([
        {"chord": "Cmaj9", "roman": "Imaj9", "bars": 1.0, "accent_key": "cobalt"},
        {"chord": "Am11",  "roman": "vi11",  "bars": 1.0, "accent_key": "violet"},
    ], bpm=bpm, title="CHORD PLAYTHROUGH").render(c, (52, 1756, 1028, 1894), time_s=time_s)
    return c


# ==============================================================================
# 15. MAIN ENTRY POINT & STORYBOARD GENERATION RUNNER
# ==============================================================================

def generate_all_storyboards(dest_dir: str = ".") -> List[str]:
    """Renders the full suite of 8 Storyboards + 9:16 Shorts frame + MP4 clip."""
    os.makedirs(dest_dir, exist_ok=True)
    generated: List[str] = []

    # ---------------- STORYBOARD 01: PALETTE, PAPER, TYPOGRAPHY ----------------
    s1 = SceneComposer(1920, 1080, bg_style="dot_notebook").new_canvas(time_s=1.0)
    KineticTitleBanner(
        title="Matisse Editorial Aesthetic & Foundations",
        subtitle="Daylight Color Grammar • Paper Textures • Curated Typography • Geometric Accents",
        tag="DESIGN SYSTEM • STORYBOARD 01",
        accent_bgr=PALETTE["cobalt"], highlight_bgr=PALETTE["marigold"],
    ).render(s1, (64, 40), time_s=1.2, scale=0.85)

    draw_tactile_card(s1, (64, 210, 860, 480), fill_bgr=PALETTE["chalk"], accent_bgr=PALETTE["cobalt"], radius=22)
    draw_text(s1, "HARMONIC INTERVAL COLOR PALETTE", (90, 230), role="mono_bold", size=14, color_bgr=PALETTE["graphite"])
    cols = ["cobalt", "coral", "marigold", "emerald", "magenta", "tangerine", "cerulean", "violet", "teal", "chartreuse"]
    for idx, ckey in enumerate(cols):
        cx = 95 + (idx % 5) * 145
        cy = 295 + (idx // 5) * 85
        draw_pill(s1, (cx, cy, cx + 125, cy + 50), fill_bgr=PALETTE[ckey], border_bgr=PALETTE["ink"], border_width=2)
        draw_text(s1, ckey.upper(), (cx + 62, cy + 25), role="mono_bold", size=13, color_bgr=PALETTE["chalk"], anchor="cc")

    draw_tactile_card(s1, (900, 210, 1856, 480), fill_bgr=PALETTE["chalk"], accent_bgr=PALETTE["emerald"], radius=22)
    draw_text(s1, "EDITORIAL TYPOGRAPHY HIERARCHY", (926, 230), role="mono_bold", size=14, color_bgr=PALETTE["graphite"])
    draw_text(s1, "Syne ExtraBold 42 — Display Title", (926, 275), role="display", size=32, color_bgr=PALETTE["ink"])
    draw_text(s1, "Bricolage Grotesque 30 — Modern Headline", (926, 325), role="headline", size=26, color_bgr=PALETTE["ink"])
    draw_text(s1, "Fraunces Black Italic 26 — Editorial Voicing Roman", (926, 370), role="editorial_serif", size=24, color_bgr=PALETTE["cobalt"])
    draw_text(s1, "JetBrains Mono / Space Mono 18 — Frequency, Hertz & Fret Numbers", (926, 415), role="mono_bold", size=18, color_bgr=PALETTE["charcoal"])

    ChordHeroCard("Cmaj9", [("R", "C"), ("3", "E"), ("5", "G"), ("7", "B"), ("9", "D")], roman="Imaj9", subtitle="Open Neo-Soul Spread").render(s1, (64, 510, 860, 780), time_s=1.2)
    StickyNoteAnnotation("VOICING NOTE", ["Left hand drops shell (1+5)", "Right hand clusters (3+7+9)", "Leaves room for melody!"], pointer_target=(680, 680)).render(s1, (900, 510, 1340, 780), time_s=1.2)

    # Clef Showcase Card
    draw_tactile_card(s1, (1370, 510, 1856, 780), fill_bgr=PALETTE["chalk"], accent_bgr=PALETTE["magenta"], radius=22)
    draw_text(s1, "SUPERSAMPLED VECTOR CLEFS", (1396, 530), role="mono_bold", size=14, color_bgr=PALETTE["graphite"])
    draw_treble_clef(s1, (1460, 660), height=130, color_bgr=PALETTE["ink"])
    draw_text(s1, "TREBLE (G)", (1460, 745), role="mono_bold", size=12, color_bgr=PALETTE["graphite"], anchor="cc")
    draw_bass_clef(s1, (1610, 660), height=100, color_bgr=PALETTE["ink"])
    draw_text(s1, "BASS (F)", (1610, 745), role="mono_bold", size=12, color_bgr=PALETTE["graphite"], anchor="cc")
    draw_drum_clef(s1, (1760, 660), height=95, color_bgr=PALETTE["ink"])
    draw_text(s1, "PERCUSSION", (1760, 745), role="mono_bold", size=12, color_bgr=PALETTE["graphite"], anchor="cc")

    BeatSyncedKaraokeLyrics([
        {"text": "Crafting", "start": 0.0, "end": 0.6, "chord": "Cmaj9"},
        {"text": "modern",   "start": 0.6, "end": 1.2, "chord": "Am11"},
        {"text": "musical",  "start": 1.2, "end": 1.8, "chord": "Dm9"},
        {"text": "stories!", "start": 1.8, "end": 2.5, "chord": "G13"},
    ]).render(s1, (64, 810, 1856, 1020), time_s=1.4)
    p1 = os.path.join(dest_dir, "storyboard_01_palette_bg_typography.png")
    cv2.imwrite(p1, s1)
    generated.append(p1)

    # ---------------- STORYBOARD 02: GUITAR & BASS SUITE ----------------
    s2 = SceneComposer(1920, 1080, bg_style="music_manuscript").new_canvas(time_s=0.8)
    KineticTitleBanner(
        title="Guitar & Bass Interactive Engine",
        subtitle="Standing-Wave Plucked Strings • Interval Tokens • Barre & Technique Arcs • Scrolling TAB",
        tag="STRINGS SUITE • STORYBOARD 02", accent_bgr=PALETTE["coral"], highlight_bgr=PALETTE["sunburst"],
    ).render(s2, (64, 28), time_s=1.2, scale=0.82)
    guitar_scale = [(s, f) for s, om in enumerate(TUNINGS["guitar_std"]) for f in range(3, 13) if ((om + f) - 9) % 12 in set(SCALES["Blues"])]
    GuitarFretboard(tuning="guitar_std", start_fret=0, end_fret=15, wood="maple", root_pc=9, title="6-STRING GUITAR • Am9 VOICING + A BLUES SCALE").render(
        s2, (64, 198, 1340, 505), time_s=1.20,
        active_notes=[
            {"string": 0, "fret": 5, "finger": 1, "triggered_at": 0.90, "is_root": True},
            {"string": 2, "fret": 5, "finger": 1, "triggered_at": 0.95},
            {"string": 3, "fret": 5, "finger": 1, "triggered_at": 1.00},
            {"string": 4, "fret": 5, "finger": 1, "triggered_at": 1.05},
            {"string": 5, "fret": 7, "finger": 3, "triggered_at": 1.12},
        ],
        scale_notes=guitar_scale, muted_strings=[1],
        barres=[{"fret": 5, "from_str": 0, "to_str": 4, "color_bgr": PALETTE["cobalt"]}],
        techniques=[{"from": (3, 5), "to": (3, 7), "type": "H"}, {"from": (4, 7), "to": (4, 9), "type": "/"}],
    )
    ChordBoxDiagram("Am9", [5, None, 5, 5, 5, 7], [1, 0, 1, 1, 1, 3], root_pc=9, base_fret=5, strum_pattern="↓  ↓ ↑  ↑ ↓ ↑", accent_bgr=PALETTE["cobalt"]).render(
        s2, (1368, 198, 1600, 505), time_s=1.20, strum_at=1.02
    )
    ChordBoxDiagram("Cmaj7", [None, 3, 2, 0, 0, 0], [0, 3, 2, 0, 0, 0], root_pc=0, base_fret=1, strum_pattern="↓  -  ↓ ↑  ↓ ↑", accent_bgr=PALETTE["emerald"]).render(
        s2, (1624, 198, 1856, 505), time_s=1.20, strum_at=0.2
    )
    GuitarFretboard(tuning="bass_4", start_fret=0, end_fret=12, wood="rosewood", root_pc=9, title="4-STRING BASS • ROOT-5TH-OCTAVE POCKET GROOVE", label_mode="note").render(
        s2, (64, 532, 1180, 795), time_s=1.20,
        active_notes=[{"string": 0, "fret": 5, "triggered_at": 1.10, "is_root": True}, {"string": 1, "fret": 7, "triggered_at": 0.85}, {"string": 2, "fret": 7, "triggered_at": 1.05}],
        scale_notes=[(0, 5), (0, 8), (1, 5), (1, 7), (2, 5), (2, 7)],
        techniques=[{"from": (0, 3), "to": (0, 5), "type": "/"}],
    )
    StickyNoteAnnotation(
        title="STRING VIBRATION!",
        lines=["Plucked strings render", "live standing-wave physics", "+ expanding interval rings!"],
        pointer_target=(1030, 325), tape_bgr=PALETTE["emerald"],
    ).render(s2, (1480, 34, 1856, 174), time_s=1.2)
    ChordHeroCard("A7sus4", [("R", "A"), ("4", "D"), ("5", "E"), ("b7", "G")], roman="i7", subtitle="Bass Lock • Syncopated 16ths", accent_bgr=PALETTE["tangerine"]).render(
        s2, (1208, 532, 1856, 795), time_s=1.2
    )
    AnimatedTablatureRail(num_strings=6, events=[
        {"time": 0.4, "string": 0, "fret": 5, "is_root": True},
        {"time": 0.8, "string": 2, "fret": 5},
        {"time": 1.2, "string": 3, "fret": 7, "tech": "h"},
        {"time": 1.6, "string": 4, "fret": 5},
        {"time": 2.0, "string": 5, "fret": 7},
        {"time": 2.4, "string": 4, "fret": 8, "tech": "/"},
        {"time": 2.8, "string": 3, "fret": 7},
        {"time": 3.2, "string": 0, "fret": 5, "is_root": True},
    ], window_s=3.4, title="ANIMATED GUITAR TAB • VERTICAL PLAYHEAD BAR").render(s2, (64, 822, 1856, 1044), time_s=1.20, bpm=120.0)
    p2 = os.path.join(dest_dir, "storyboard_02_guitar_bass_suite.png")
    cv2.imwrite(p2, s2)
    generated.append(p2)

    # ---------------- STORYBOARD 03: PIANO & SYNTHESIA FALLING BARS ----------------
    s3 = SceneComposer(1920, 1080, bg_style="drafting_grid").new_canvas(time_s=1.0)
    KineticTitleBanner(
        title="Piano Keyboard & Vertical Falling Bars",
        subtitle="3D Tactile Keys • Curved Interval Arches • LH/RH Split Voicings • Synthesia Playthrough",
        tag="KEYS SUITE • STORYBOARD 03", accent_bgr=PALETTE["cobalt"], highlight_bgr=PALETTE["emerald"],
    ).render(s3, (64, 28), time_s=1.2, scale=0.82)
    ChordHeroCard("Fmaj9/C", [("5", "C"), ("R", "F"), ("3", "A"), ("7", "E"), ("9", "G")], roman="IVmaj9", subtitle="Open Neo-Soul Spread • C3 + F3 Shell -> A4 E5 G5", accent_bgr=PALETTE["emerald"]).render(
        s3, (1320, 34, 1856, 260), time_s=1.2
    )
    StudioPianoKeyboard(start_midi=48, end_midi=79, root_pc=5, title="VOICING ANATOMY • CURVED INTERVAL ARCHES + HAND SPLIT").render(
        s3, (64, 210, 1292, 535), time_s=1.2,
        active_notes=[
            {"midi": parse_note_midi("C3"), "hand": "LH", "triggered_at": 1.05},
            {"midi": parse_note_midi("F3"), "hand": "LH", "triggered_at": 1.05},
            {"midi": parse_note_midi("A4"), "hand": "RH", "triggered_at": 1.10},
            {"midi": parse_note_midi("E5"), "hand": "RH", "triggered_at": 1.12},
            {"midi": parse_note_midi("G5"), "hand": "RH", "triggered_at": 1.15},
        ], show_interval_arches=True
    )
    draw_tactile_card(s3, (1320, 284, 1856, 535), accent_bgr=PALETTE["coral"], hard_offset_shadow=True)
    draw_text(s3, "PIANO VISUALIZATION FEATURES", (1346, 310), role="mono_bold", size=15, color_bgr=PALETTE["graphite"])
    bullets = [
        ("3D Key Press", "Keys sink physically & shed shadow", PALETTE["cobalt"]),
        ("Interval Arches", "Live semitone spans (P4, M3, P5)", PALETTE["emerald"]),
        ("Falling Bars", "Candy pills drop with impact halos", PALETTE["magenta"]),
        ("Hand Split", "Explicit LH / RH tags on keybed", PALETTE["coral"]),
    ]
    for i, (bt, desc, bcol) in enumerate(bullets):
        by = 352 + i * 44
        draw_pill(s3, (1346, by - 12, 1362, by + 4), fill_bgr=bcol)
        draw_text(s3, bt + ":", (1374, by - 4), role="ui_bold", size=16, color_bgr=PALETTE["ink"], anchor="cl")
        draw_text(s3, desc, (1522, by - 4), role="ui_body", size=15, color_bgr=PALETTE["charcoal"], anchor="cl")

    kb_roll = StudioPianoKeyboard(start_midi=48, end_midi=84, root_pc=0, show_octave_labels=True)
    events3 = [
        {"midi": parse_note_midi("C3"), "start": 0.4, "duration": 1.2, "hand": "LH"},
        {"midi": parse_note_midi("G3"), "start": 0.6, "duration": 1.0, "hand": "LH"},
        {"midi": parse_note_midi("E4"), "start": 0.8, "duration": 0.9, "hand": "RH"},
        {"midi": parse_note_midi("B4"), "start": 1.0, "duration": 0.8, "hand": "RH"},
        {"midi": parse_note_midi("D5"), "start": 1.1, "duration": 0.7, "hand": "RH"},
        {"midi": parse_note_midi("A3"), "start": 1.8, "duration": 1.1, "hand": "LH"},
        {"midi": parse_note_midi("E4"), "start": 1.8, "duration": 1.1, "hand": "LH"},
        {"midi": parse_note_midi("G4"), "start": 2.1, "duration": 0.8, "hand": "RH"},
        {"midi": parse_note_midi("C5"), "start": 2.3, "duration": 0.7, "hand": "RH"},
        {"midi": parse_note_midi("D5"), "start": 2.5, "duration": 0.6, "hand": "RH"},
        {"midi": parse_note_midi("F3"), "start": 3.0, "duration": 1.0, "hand": "LH"},
        {"midi": parse_note_midi("A4"), "start": 3.1, "duration": 0.9, "hand": "RH"},
        {"midi": parse_note_midi("C5"), "start": 3.2, "duration": 0.8, "hand": "RH"},
        {"midi": parse_note_midi("E5"), "start": 3.3, "duration": 0.7, "hand": "RH"},
    ]
    PianoRollFallingNotes(kb_roll, events=events3, lookahead_s=2.4, color_mode="interval").render(
        s3, (64, 562, 1856, 1046), time_s=1.28, bpm=120.0
    )
    p3 = os.path.join(dest_dir, "storyboard_03_piano_falling_bars.png")
    cv2.imwrite(p3, s3)
    generated.append(p3)

    # ---------------- STORYBOARD 04: DRUMS & FL STEP SEQUENCER ----------------
    s4 = SceneComposer(1920, 1080, bg_style="cork_desk").new_canvas(time_s=0.62)
    KineticTitleBanner(
        title="Drums Kit, FL Step Grid & Drum Notation",
        subtitle="1:1 Color & Symbol Mapping • Live Signal Wires • Synced Percussion Staff",
        tag="DRUMS SUITE • STORYBOARD 04", accent_bgr=PALETTE["coral"], highlight_bgr=PALETTE["marigold"],
    ).render(s4, (64, 42), time_s=1.2, scale=0.80)
    MetronomePendulumHUD(bpm=112.0, beats_per_bar=4).render(s4, (1320, 46, 1856, 174), time_s=0.62)
    pattern = {
        "CRASH":     [1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        "RIDE":      [0, 0, 0, 0, 0, 0, 0, 0, 0.8, 0, 0.6, 0, 0.8, 0, 0.6, 0],
        "OPEN_HH":   [0, 0, 0, 0, 0, 0, 0.9, 0, 0, 0, 0, 0, 0, 0, 0.85, 0],
        "CLOSED_HH": [0.9, 0.5, 0.8, 0.4, 0.9, 0.4, 0, 0.5, 0.8, 0.4, 0.7, 0.4, 0.9, 0.4, 0, 0.6],
        "HI_TOM":    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.8, 0, 0],
        "MID_TOM":   [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.85, 0],
        "FLOOR_TOM": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.75, 0, 0, 0, 0.9],
        "SNARE":     [0, 0, 0, 0, 1.0, 0, 0, 0.35, 0, 0.3, 0, 0, 1.0, 0, 0, 0.4],
        "KICK":      [1.0, 0, 0, 0.75, 0, 0, 0.85, 0, 0.9, 0, 0.8, 0, 0, 0, 0, 0],
    }
    kit_c = InteractiveDrumKit().render(s4, (1120, 200, 1856, 735), time_s=0.62, hits={"KICK": 0.05, "SNARE": 0.58, "CLOSED_HH": 0.58, "CRASH": 0.05})
    FLStudioStepSequencer(pattern=pattern, steps=16).render(s4, (64, 200, 1090, 735), current_step_float=4.25, kit_centers=kit_c)
    drum_events = [
        {"time": 0.00, "duration": 0.25, "drums": ["KICK", "CRASH"], "beam_group": 1},
        {"time": 0.27, "duration": 0.25, "drums": ["CLOSED_HH"], "beam_group": 1},
        {"time": 0.54, "duration": 0.25, "drums": ["SNARE", "CLOSED_HH"], "beam_group": 2},
        {"time": 0.81, "duration": 0.25, "drums": ["KICK", "OPEN_HH"], "beam_group": 2},
        {"time": 1.08, "duration": 0.25, "drums": ["KICK", "RIDE"], "beam_group": 3},
        {"time": 1.35, "duration": 0.25, "drums": ["RIDE"], "beam_group": 3},
        {"time": 1.62, "duration": 0.25, "drums": ["SNARE", "CLOSED_HH"], "beam_group": 4},
        {"time": 1.89, "duration": 0.25, "drums": ["FLOOR_TOM", "OPEN_HH"], "beam_group": 4},
    ]
    AnimatedSheetMusicStaff(clef="drum", time_sig=(4, 4), bars=1, bpm=112.0, title="DRUM NOTATION STAFF • × CYMBALS + SOLID DRUMHEADS (SYNCED)", accent_bgr=PALETTE["cobalt"]).render(
        s4, (64, 758, 1856, 974), events=drum_events, time_s=0.55
    )
    PracticeLoopBar(["01 Kit Map", "02 Pocket Groove", "03 Ghost Notes", "04 Full Playthrough"], active_chapter=1, speed="0.75x", loop_label="LOOP: BAR 1 (16 STEPS)").render(
        s4, (64, 992, 1856, 1052), time_s=0.62
    )
    p4 = os.path.join(dest_dir, "storyboard_04_drums_fl_sequencer.png")
    cv2.imwrite(p4, s4)
    generated.append(p4)

    # ---------------- STORYBOARD 05: SHEET MUSIC, THEORY & HUD ----------------
    s5 = SceneComposer(1920, 1080, bg_style="matisse_gouache").new_canvas(time_s=1.2)
    KineticTitleBanner(
        title="Sheet Music, Circle of Fifths & YouTube Chrome",
        subtitle="Grand Staff Engraving • Progression Playthrough Bar • Theory Wheel • Audio Spectrum",
        tag="THEORY & HUD SUITE • STORYBOARD 05", accent_bgr=PALETTE["violet"], highlight_bgr=PALETTE["marigold"],
    ).render(s5, (64, 34), time_s=1.2, scale=0.80)
    MetronomePendulumHUD(bpm=120.0, beats_per_bar=4, accent_bgr=PALETTE["magenta"]).render(s5, (1340, 38, 1856, 166), time_s=1.18)
    treble_events = [
        {"time": 0.0, "duration": 0.5, "midis": [parse_note_midi("E4"), parse_note_midi("G4"), parse_note_midi("B4"), parse_note_midi("D5")], "beam_group": 1, "lyric": "Cmaj9"},
        {"time": 0.5, "duration": 0.5, "midis": [parse_note_midi("F#5")], "beam_group": 1},
        {"time": 1.0, "duration": 0.5, "midis": [parse_note_midi("E5")], "beam_group": 2},
        {"time": 1.5, "duration": 0.5, "midis": [parse_note_midi("D5")], "beam_group": 2},
        {"time": 2.0, "duration": 1.0, "midis": [parse_note_midi("C5"), parse_note_midi("E5"), parse_note_midi("G5")], "lyric": "Am7"},
        {"time": 3.0, "duration": 1.0, "midis": [parse_note_midi("B4"), parse_note_midi("D5"), parse_note_midi("G5")], "lyric": "G13"},
    ]
    bass_events = [
        {"time": 0.0, "duration": 1.0, "midis": [parse_note_midi("C3"), parse_note_midi("G3")]},
        {"time": 1.0, "duration": 1.0, "midis": [parse_note_midi("C3")]},
        {"time": 2.0, "duration": 1.0, "midis": [parse_note_midi("A2"), parse_note_midi("E3")]},
        {"time": 3.0, "duration": 1.0, "midis": [parse_note_midi("G2"), parse_note_midi("F3")]},
    ]
    AnimatedSheetMusicStaff(clef="treble", bars=2, bpm=120.0, title="TREBLE STAFF • MELODY + EXTENSIONS", accent_bgr=PALETTE["cobalt"]).render(
        s5, (64, 194, 1020, 444), events=treble_events, time_s=1.02
    )
    AnimatedSheetMusicStaff(clef="bass", bars=2, bpm=120.0, title="BASS STAFF • LEFT HAND SHELLS", accent_bgr=PALETTE["emerald"]).render(
        s5, (64, 464, 1020, 694), events=bass_events, time_s=1.02
    )
    CircleOfFifthsWheel(key_index=0, progression_indices=[(0, "maj"), (3, "min"), (10, "maj"), (1, "maj"), (0, "maj")], title="CIRCLE OF FIFTHS • I-vi-ii-V-I").render(
        s5, (1046, 194, 1468, 608), time_s=1.2
    )
    PiPCameraFrame(label="OVERHEAD HAND CAM • 4K", accent_bgr=PALETTE["coral"]).render(
        s5, (1492, 194, 1856, 404), time_s=1.18, bpm=120.0
    )
    AudioWaveformRibbon(title="LIVE AUDIO SPECTRUM").render(
        s5, (1492, 420, 1856, 608), time_s=1.18, bpm=120.0
    )
    IntervalRuler(root_pc=0, scale_intervals=[0, 2, 4, 5, 7, 9, 11], title="C MAJOR SCALE FORMULA (W-W-H-W-W-W-H)").render(
        s5, (64, 714, 1020, 868), time_s=1.2
    )
    ChordProgressionTimeline([
        {"chord": "Cmaj9", "roman": "Imaj9", "bars": 1.0, "accent_key": "cobalt"},
        {"chord": "Am11",  "roman": "vi11",  "bars": 1.0, "accent_key": "violet"},
        {"chord": "Dm9",   "roman": "ii9",   "bars": 1.0, "accent_key": "emerald"},
        {"chord": "G13",   "roman": "V13",   "bars": 1.0, "accent_key": "coral"},
    ], bpm=120.0).render(s5, (1046, 628, 1856, 868), time_s=2.45)
    PracticeLoopBar(["01 Sheet Reading", "02 Circle of 5ths", "03 Harmony Map", "04 Playthrough"], active_chapter=2, speed="1.0x", loop_label="LOOP: 4 BARS").render(
        s5, (64, 892, 1856, 956), time_s=1.18
    )
    draw_text(s5, "ALL COMPONENTS SUPPORT TRANSPARENT BGRA OVERLAYS + 1920x1080 + 1080x1920 SHORTS + MP4 EXPORT",
              (960, 1015), role="mono_bold", size=17, color_bgr=PALETTE["charcoal"], anchor="cc")
    p5 = os.path.join(dest_dir, "storyboard_05_sheet_theory_hud.png")
    cv2.imwrite(p5, s5)
    generated.append(p5)

    # ---------------- STORYBOARD 06: TEMPORAL ANIMATION STRIP & SHORTS ----------------
    s6 = SceneComposer(1920, 1080, bg_style="dot_notebook").new_canvas(time_s=0.5)
    KineticTitleBanner(
        title="Animation Keyframes & 9:16 Shorts Layout",
        subtitle="4-Frame Temporal Motion Proof (t=0.2s..1.4s) + Full Vertical Mobile Lesson",
        tag="MOTION & FORMATS • STORYBOARD 06", accent_bgr=PALETTE["emerald"], highlight_bgr=PALETTE["sunburst"],
    ).render(s6, (60, 26), time_s=1.2, scale=0.80)

    def render_mini_anim_scene(t: float) -> np.ndarray:
        fm = SceneComposer(960, 540, bg_style="music_manuscript").new_canvas(time_s=t)
        kb_m = StudioPianoKeyboard(start_midi=48, end_midi=72, root_pc=0, show_octave_labels=False)
        evs = [
            {"midi": parse_note_midi("C3"), "start": 0.2, "duration": 1.0, "hand": "LH"},
            {"midi": parse_note_midi("E4"), "start": 0.5, "duration": 0.8, "hand": "RH"},
            {"midi": parse_note_midi("G4"), "start": 0.8, "duration": 0.7, "hand": "RH"},
            {"midi": parse_note_midi("B4"), "start": 1.1, "duration": 0.7, "hand": "RH"},
        ]
        PianoRollFallingNotes(kb_m, evs, lookahead_s=1.6, title=f"KEYFRAME t={t:.2f}s • FALLING BARS").render(fm, (20, 20, 940, 310), time_s=t, bpm=120.0)
        BeatSyncedKaraokeLyrics([
            {"text": "Watch", "start": 0.1, "end": 0.5, "chord": "Cmaj7"},
            {"text": "each",  "start": 0.5, "end": 0.9, "chord": None},
            {"text": "beat",  "start": 0.9, "end": 1.3, "chord": "G13"},
            {"text": "move!", "start": 1.3, "end": 1.8, "chord": "C"},
        ]).render(fm, (20, 328, 940, 518), time_s=t)
        return fm

    for idx, tval in enumerate([0.22, 0.58, 0.98, 1.38]):
        col_i = idx % 2
        row_i = idx // 2
        kf = render_mini_anim_scene(tval)
        thumb = cv2.resize(kf, (590, 332), interpolation=cv2.INTER_AREA)
        tx1 = 60 + col_i * 615
        ty1 = 196 + row_i * 380
        draw_tactile_card(s6, (tx1 - 8, ty1 - 8, tx1 + 598, ty1 + 368), radius=18)
        s6[ty1:ty1 + 332, tx1:tx1 + 590] = thumb
        draw_text(s6, f"FRAME {idx+1}  (t = {tval:.2f}s)", (tx1 + 295, ty1 + 350), role="mono_bold", size=16, color_bgr=PALETTE["ink"], anchor="cc")

    shorts_frame = render_shorts_vertical_scene(time_s=0.95, bpm=108.0)
    sh_h = 980
    sh_w = int(sh_h * (1080 / 1920))
    sh_thumb = cv2.resize(shorts_frame, (sh_w, sh_h), interpolation=cv2.INTER_AREA)
    sx1, sy1 = 1320, 52
    draw_tactile_card(s6, (sx1 - 10, sy1 - 10, sx1 + sh_w + 10, sy1 + sh_h + 10), accent_bgr=PALETTE["magenta"], radius=24, hard_offset_shadow=True)
    s6[sy1:sy1 + sh_h, sx1:sx1 + sh_w] = sh_thumb
    p6 = os.path.join(dest_dir, "storyboard_06_animation_keyframes_and_shorts.png")
    cv2.imwrite(p6, s6)
    generated.append(p6)

    # Standalone Shorts PNG
    p_shorts = os.path.join(dest_dir, "shorts_9x16_demo.png")
    cv2.imwrite(p_shorts, shorts_frame)
    generated.append(p_shorts)

    # ---------------- STORYBOARD 07: SERIES RETENTION TOOLKIT ----------------
    s7 = SceneComposer(1920, 1080, bg_style="dot_notebook").new_canvas(time_s=0.9)
    KineticTitleBanner(
        title="Video Series Toolkit: Rhythm, Quiz & Arrangement",
        subtitle="Bouncing Rhythm Ball • Ear-Training Countdown • A/B Comparison • Song Form • Intro/Outro",
        tag="SERIES ENGINE • STORYBOARD 07", accent_bgr=PALETTE["magenta"], highlight_bgr=PALETTE["sunburst"],
    ).render(s7, (56, 26), time_s=1.2, scale=0.78)
    EpisodeIntroCard("NEO-SOUL LAB", 4, "Coloring Triads with 9ths & 13ths", 3, ["GUITAR", "BASS", "PIANO", "DRUMS"]).render(s7, (1120, 28, 1864, 240), time_s=0.9)
    strum_steps = [
        {"symbol": "↓", "active": True, "accent": True}, {"symbol": "-", "active": False}, {"symbol": "↓", "active": True}, {"symbol": "↑", "active": True},
        {"symbol": "×", "active": True, "accent": True}, {"symbol": "-", "active": False}, {"symbol": "↑", "active": True}, {"symbol": "↓", "active": True},
        {"symbol": "↓", "active": True, "accent": True}, {"symbol": "-", "active": False}, {"symbol": "↑", "active": True}, {"symbol": "↑", "active": True},
        {"symbol": "×", "active": True, "accent": True}, {"symbol": "↑", "active": True}, {"symbol": "↓", "active": True}, {"symbol": "↑", "active": True},
    ]
    RhythmBounceStrip(strum_steps, mode="strum", swing_pct=62, title="GUITAR STRUM BOUNCE STRIP • 16TH FUNK SHUFFLE").render(s7, (56, 200, 1090, 412), current_step_float=6.55)
    rudiment_steps = [
        {"symbol": "R", "active": True, "accent": True}, {"symbol": "l", "active": True}, {"symbol": "r", "active": True}, {"symbol": "r", "active": True},
        {"symbol": "L", "active": True, "accent": True}, {"symbol": "r", "active": True}, {"symbol": "l", "active": True}, {"symbol": "l", "active": True},
    ]
    RhythmBounceStrip(rudiment_steps, mode="sticking", swing_pct=50, title="DRUM RUDIMENT • SINGLE PARADIDDLE (R l r r L r l l)", accent_bgr=PALETTE["emerald"]).render(s7, (1120, 260, 1864, 464), current_step_float=4.45)
    EarTrainingQuizCard("Which chord is ringing out?", ["Cmaj7", "Cm7", "C7sus4", "Cmaj9"], 3, reveal_at=3.0, title="QUIZ MODE • COUNTDOWN (t=1.3s)").render(s7, (56, 434, 626, 718), time_s=1.35)
    EarTrainingQuizCard("Which chord is ringing out?", ["Cmaj7", "Cm7", "C7sus4", "Cmaj9"], 3, reveal_at=3.0, explanation="Answer: Cmaj9 (Maj7 'B' + sparkling 9th 'D' on top!)", title="QUIZ MODE • ANSWER REVEALED (t=3.4s)").render(s7, (650, 434, 1220, 718), time_s=3.40)
    BeforeAfterComparisonCard(
        "Basic Triad", "R - 3 - 5  (C-E-G)", ["Closed root-position block", "Predictable pop voice leading", "Muddy below middle C"],
        "Neo-Soul Spread", "R - 5 | 3 - 7 - 9", ["Open 5th shell in left hand", "Warm 3-7-9 color cluster", "Airy top melody space"],
    ).render(s7, (1244, 480, 1864, 738), active_side="right")
    SongStructureMap([
        {"name": "INTRO",   "bars": 4, "energy": 0.35, "color_key": "cerulean", "instruments": ["KEYS"]},
        {"name": "VERSE 1", "bars": 8, "energy": 0.58, "color_key": "cobalt",   "instruments": ["KEYS", "BASS", "HH"]},
        {"name": "CHORUS",  "bars": 8, "energy": 0.94, "color_key": "coral",    "instruments": ["FULL BAND"]},
        {"name": "BRIDGE",  "bars": 4, "energy": 0.48, "color_key": "violet",   "instruments": ["GTR", "VOX"]},
        {"name": "OUTRO",   "bars": 4, "energy": 0.72, "color_key": "emerald",  "instruments": ["SOLO"]},
    ]).render(s7, (56, 740, 1020, 916), progress=0.48)
    draw_tactile_card(s7, (56, 932, 1020, 1048), accent_bgr=PALETTE["marigold"], radius=20)
    draw_text(s7, "RHYTHMIC COUNT-IN OVERLAY (TRANSPARENT OR FULL SCENE)", (82, 990), role="mono_bold", size=14, color_bgr=PALETTE["charcoal"], anchor="cl")
    for ci_idx, cx_off in enumerate([640, 746, 852, 958]):
        CountInOverlay(bpm=120.0, beats=4, radius=30).render(s7, (cx_off, 990), time_s=ci_idx * 0.5 + 0.08)
    YouTubeEndScreenCard("MUSE STUDIO", "Practice at 0.75x speed, lock Kick & Bass, then add 9ths!", "EP. 05 • Dominant 13ths", "Jam Track (108 BPM)").render(s7, (1046, 756, 1864, 1048), time_s=1.0)
    p7 = os.path.join(dest_dir, "storyboard_07_series_rhythm_quiz_comparison.png")
    cv2.imwrite(p7, s7)
    generated.append(p7)

    # ---------------- STORYBOARD 08: FULL BAND ENSEMBLE PRESET ----------------
    s8 = render_full_band_scene(time_s=1.05, bpm=108.0, bg_style="dot_notebook")
    p8 = os.path.join(dest_dir, "storyboard_08_full_band_ensemble.png")
    cv2.imwrite(p8, s8)
    generated.append(p8)

    # ---------------- MP4 CLIP EXPORT ----------------
    mp4_out = os.path.join(dest_dir, "demo_full_band_playthrough.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(mp4_out, fourcc, 20.0, (1280, 720))
    for fi in range(30):
        t = 0.4 + fi / 20.0
        frame_hd = render_full_band_scene(time_s=t, bpm=108.0, bg_style="dot_notebook")
        writer.write(cv2.resize(frame_hd, (1280, 720), interpolation=cv2.INTER_AREA))
    writer.release()
    generated.append(mp4_out)

    return generated


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Muse Studio UI — 2040 Music Education UI & Motion Engine")
    parser.add_argument("--demo", action="store_true", help="Generate all 8 Storyboards + Shorts + MP4 demo")
    parser.add_argument("--download-fonts", action="store_true", help="Download all 20 Google Fonts (.ttf) locally")
    parser.add_argument("--output-dir", type=str, default=".", help="Directory to save generated visual assets")
    parser.add_argument("--video", action="store_true", help="Render a 1080p MP4 clip of the Full-Band Ensemble preset")
    args = parser.parse_args()

    if args.download_fonts:
        print("[MuseStudioUI] Downloading 20 Google Fonts via CSS2 endpoint...")
        download_google_fonts(verbose=True)

    if args.demo or len(sys.argv) == 1:
        print(f"[MuseStudioUI] Rendering complete 8-storyboard showcase to '{args.output_dir}'...")
        outputs = generate_all_storyboards(args.output_dir)
        print(f"[MuseStudioUI] Successfully generated {len(outputs)} assets:")
        for o in outputs:
            sz = os.path.getsize(o) if os.path.exists(o) else 0
            print(f"  • {o} ({sz:,} bytes)")

    if args.video:
        vid_path = os.path.join(args.output_dir, "full_band_1080p.mp4")
        print(f"[MuseStudioUI] Rendering 1080p 30fps video to {vid_path}...")
        SceneComposer(1920, 1080, bg_style="dot_notebook").render_video(
            vid_path, duration_s=3.0, fps=30,
            draw_fn=lambda canvas, t: canvas.__setitem__(slice(None), render_full_band_scene(time_s=t, bpm=108.0))
        )
        print(f"[MuseStudioUI] Video rendered: {vid_path} ({os.path.getsize(vid_path):,} bytes)")

