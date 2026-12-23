
#!/usr/bin/env python3
"""
dickey_betts_playalong_video.py
-------------------------------
Complete standalone Python script that embeds the daylight-theme `guitar_viz`
library, composes a 176-bar (6 min 22 sec @ 112 BPM) Dickey Betts-style Southern
Rock guitar solo ("Sunburst & Elizabeth"), synthesizes a loud, punchy, warm
multi-track Southern Rock backing band + expressive PAF Les Paul lead guitar,
and renders a synchronized 1920x1080 Full-HD Playalong MP4 video with Standard
Sheet Music directly above 6-String Color-Coded TAB, Live Chord Cards,
Maple Fretboard Visualizer, and Section Scrubber.

Usage:
    python3 dickey_betts_playalong_video.py
    python3 dickey_betts_playalong_video.py --preview   # quick 8s test clip
"""

from __future__ import annotations

import argparse
import colorsys
import math
import os
import re
import shutil
import subprocess
import time
import urllib.request
import wave
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

try:
    from PIL import Image, ImageDraw, ImageFont
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


# =============================================================================
# PART 1: EMBEDDED `guitar_viz` MUSIC THEORY & COLOR SYSTEMS
# =============================================================================

NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

STANDARD_TUNING = [64, 59, 55, 50, 45, 40]
TUNING_LABELS_STD = ["1 e", "2 B", "3 G", "4 D", "5 A", "6 E"]

SHARP_ORDER_LETTERS = ["F", "C", "G", "D", "A", "E", "B"]
FLAT_ORDER_LETTERS = ["B", "E", "A", "D", "G", "C", "F"]

TREBLE_SHARP_STEPS = [10, 7, 11, 8, 5, 9, 6]
TREBLE_FLAT_STEPS = [6, 9, 5, 8, 4, 7, 3]

KEY_SIGNATURES: Dict[str, int] = {
    "C": 0, "Am": 0,
    "G": 1, "Em": 1,
    "D": 2, "Bm": 2,
    "A": 3, "F#m": 3,
    "E": 4, "C#m": 4,
    "B": 5, "G#m": 5,
    "F#": 6, "D#m": 6,
    "C#": 7, "A#m": 7,
    "F": -1, "Dm": -1,
    "Bb": -2, "Gm": -2,
    "Eb": -3, "Cm": -3,
    "Ab": -4, "Fm": -4,
    "Db": -5, "Bbm": -5,
    "Gb": -6, "Ebm": -6,
}

PC_TO_DIATONIC_SHARP = [
    (0, ""), (0, "#"), (1, ""), (1, "#"), (2, ""),
    (3, ""), (3, "#"), (4, ""), (4, "#"), (5, ""), (5, "#"), (6, ""),
]
PC_TO_DIATONIC_FLAT = [
    (0, ""), (1, "b"), (1, ""), (2, "b"), (2, ""),
    (3, ""), (4, "b"), (4, ""), (5, "b"), (5, ""), (6, "b"), (6, ""),
]


def _rgb_to_bgr(rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return (int(rgb[2]), int(rgb[1]), int(rgb[0]))


def _ryb_deg_to_hsv_deg(ryb_deg: float) -> float:
    anchors = [
        (0.0, 0.0), (30.0, 14.0), (60.0, 28.0), (90.0, 42.0),
        (120.0, 56.0), (150.0, 88.0), (180.0, 138.0), (210.0, 176.0),
        (240.0, 204.0), (270.0, 228.0), (300.0, 268.0), (330.0, 322.0), (360.0, 360.0),
    ]
    d = ryb_deg % 360.0
    for i in range(len(anchors) - 1):
        x0, y0 = anchors[i]
        x1, y1 = anchors[i + 1]
        if x0 <= d <= x1:
            return y0 + ((d - x0) / (x1 - x0)) * (y1 - y0)
    return 0.0


def _rel_luminance(rgb: Tuple[int, int, int]) -> float:
    def f(c: int) -> float:
        x = c / 255.0
        return x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(rgb[0]) + 0.7152 * f(rgb[1]) + 0.0722 * f(rgb[2])


def contrast_ratio_with_black(rgb: Tuple[int, int, int], ink_rgb=(17, 17, 17)) -> float:
    l1 = _rel_luminance(rgb)
    l2 = _rel_luminance(ink_rgb)
    return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)


@dataclass(frozen=True)
class ColorSwatch:
    name: str
    fill_bgr: Tuple[int, int, int]
    border_bgr: Tuple[int, int, int]
    soft_bgr: Tuple[int, int, int]
    hue_deg: float


def build_note_color_wheel() -> List[ColorSwatch]:
    swatches: List[ColorSwatch] = []
    for pc in range(12):
        ryb_deg = pc * 30.0
        hsv_h = _ryb_deg_to_hsv_deg(ryb_deg) / 360.0
        s, v = 0.56, 0.99
        rgb_fill = (255, 255, 255)
        while s >= 0.20:
            r, g, b = [int(round(c * 255)) for c in colorsys.hsv_to_rgb(hsv_h, s, v)]
            rgb_fill = (r, g, b)
            if contrast_ratio_with_black(rgb_fill) >= 8.0:
                break
            s -= 0.02
        br, bg, bb = [int(round(c * 255)) for c in colorsys.hsv_to_rgb(hsv_h, 0.86, 0.74)]
        sr, sg, sb = [int(round(c * 255)) for c in colorsys.hsv_to_rgb(hsv_h, 0.22, 0.99)]
        swatches.append(ColorSwatch(
            name=NOTE_NAMES_SHARP[pc],
            fill_bgr=_rgb_to_bgr(rgb_fill),
            border_bgr=_rgb_to_bgr((br, bg, bb)),
            soft_bgr=_rgb_to_bgr((sr, sg, sb)),
            hue_deg=ryb_deg,
        ))
    return swatches


NOTE_COLOR_WHEEL: List[ColorSwatch] = build_note_color_wheel()

STRING_COLORS: List[ColorSwatch] = [
    ColorSwatch("1 e", _rgb_to_bgr((212, 168, 255)), _rgb_to_bgr((122, 54, 202)), _rgb_to_bgr((242, 232, 255)), 270.0),
    ColorSwatch("2 B", _rgb_to_bgr((132, 244, 168)), _rgb_to_bgr((28, 152, 76)), _rgb_to_bgr((226, 252, 235)), 140.0),
    ColorSwatch("3 G", _rgb_to_bgr((255, 178, 108)), _rgb_to_bgr((202, 84, 16)), _rgb_to_bgr((255, 238, 220)), 28.0),
    ColorSwatch("4 D", _rgb_to_bgr((126, 206, 255)), _rgb_to_bgr((24, 114, 204)), _rgb_to_bgr((224, 243, 255)), 204.0),
    ColorSwatch("5 A", _rgb_to_bgr((252, 224, 104)), _rgb_to_bgr((178, 124, 10)), _rgb_to_bgr((255, 248, 214)), 48.0),
    ColorSwatch("6 E", _rgb_to_bgr((255, 138, 138)), _rgb_to_bgr((192, 34, 34)), _rgb_to_bgr((255, 228, 228)), 0.0),
]


def get_note_swatch(midi_or_pc: int) -> ColorSwatch:
    return NOTE_COLOR_WHEEL[midi_or_pc % 12]


def get_string_swatch(string_idx: int) -> ColorSwatch:
    return STRING_COLORS[max(0, min(5, string_idx))]


def fret_to_midi(string_idx: int, fret: int, tuning: List[int] = STANDARD_TUNING) -> int:
    return tuning[string_idx] + fret


def midi_to_note_name(midi: int, prefer_flats: bool = False, with_octave: bool = False) -> str:
    pc = midi % 12
    name = NOTE_NAMES_FLAT[pc] if prefer_flats else NOTE_NAMES_SHARP[pc]
    if with_octave:
        return f"{name}{(midi // 12) - 1}"
    return name


def key_accidental_map(key_sig: str) -> Dict[str, str]:
    count = KEY_SIGNATURES.get(key_sig, 0)
    res = {ch: "" for ch in "CDEFGAB"}
    if count > 0:
        for ch in SHARP_ORDER_LETTERS[:count]:
            res[ch] = "#"
    elif count < 0:
        for ch in FLAT_ORDER_LETTERS[:-count]:
            res[ch] = "b"
    return res


def midi_to_written_staff_info(
    sounding_midi: int,
    prefer_flats: bool = False,
) -> Tuple[int, str, str]:
    """Return (diatonic_step_from_C4, letter_name, note_accidental) for guitar 8vb."""
    written_midi = sounding_midi + 12
    octave = (written_midi // 12) - 1
    pc = written_midi % 12
    letter_idx, note_acc = (PC_TO_DIATONIC_FLAT[pc] if prefer_flats else PC_TO_DIATONIC_SHARP[pc])
    letter_name = "CDEFGAB"[letter_idx]
    step = (octave - 4) * 7 + letter_idx
    return step, letter_name, note_acc


def find_fretboard_positions(
    target_pcs: List[int],
    tuning: List[int] = STANDARD_TUNING,
    fret_min: int = 0,
    fret_max: int = 19,
) -> List[Tuple[int, int, int]]:
    pc_set = {pc % 12 for pc in target_pcs}
    out: List[Tuple[int, int, int]] = []
    for s_idx, open_midi in enumerate(tuning):
        for f in range(fret_min, fret_max + 1):
            m = open_midi + f
            if (m % 12) in pc_set:
                out.append((s_idx, f, m))
    return out


SCALES: Dict[str, Tuple[List[int], List[str]]] = {
    "Minor Pentatonic": ([0, 3, 5, 7, 10], ["R", "b3", "4", "5", "b7"]),
    "Blues Scale": ([0, 3, 5, 6, 7, 10], ["R", "b3", "4", "b5", "5", "b7"]),
    "Major Scale": ([0, 2, 4, 5, 7, 9, 11], ["R", "2", "3", "4", "5", "6", "7"]),
    "Natural Minor": ([0, 2, 3, 5, 7, 8, 10], ["R", "2", "b3", "4", "5", "b6", "b7"]),
    "Dorian": ([0, 2, 3, 5, 7, 9, 10], ["R", "2", "b3", "4", "5", "6", "b7"]),
    "Mixolydian": ([0, 2, 4, 5, 7, 9, 10], ["R", "2", "3", "4", "5", "6", "b7"]),
    "Major Pentatonic": ([0, 2, 4, 7, 9], ["R", "2", "3", "5", "6"]),
}


@dataclass
class ChordVoicing:
    name: str
    frets_6_to_1: List[Optional[int]]
    fingers_6_to_1: List[int]
    root_pc: int
    intervals: str = ""
    base_fret: int = 1
    barre: Optional[Tuple[int, int, int]] = None
    strum_pattern: str = ""


CHORD_LIBRARY: Dict[str, ChordVoicing] = {
    "A":     ChordVoicing("A Major",     [None, 0, 2, 2, 2, 0], [0, 0, 1, 2, 3, 0], 9, "R - 3 - 5", 1, None),
    "A6":    ChordVoicing("A6",          [None, 0, 2, 2, 2, 2], [0, 0, 1, 1, 1, 1], 9, "R - 3 - 5 - 6", 1, (2, 2, 5)),
    "A7":    ChordVoicing("A7",          [None, 0, 2, 0, 2, 0], [0, 0, 2, 0, 3, 0], 9, "R - 3 - 5 - b7", 1, None),
    "D":     ChordVoicing("D Major",     [None, None, 0, 2, 3, 2], [0, 0, 0, 1, 3, 2], 2, "R - 3 - 5", 1, None),
    "D9":    ChordVoicing("D9",          [None, 5, 4, 5, 5, 5], [0, 2, 1, 3, 3, 3], 2, "R - 3 - b7 - 9", 4, None),
    "E7":    ChordVoicing("E7",          [0, 2, 0, 1, 0, 0], [0, 2, 0, 1, 0, 0], 4, "R - 3 - 5 - b7", 1, None),
    "E7#9":  ChordVoicing("E7#9",        [None, 7, 6, 7, 8, None], [0, 2, 1, 3, 4, 0], 4, "R - 3 - b7 - #9", 6, None),
    "F#m":   ChordVoicing("F#m",         [2, 4, 4, 2, 2, 2], [1, 3, 4, 1, 1, 1], 6, "R - b3 - 5", 2, (2, 0, 5)),
    "G":     ChordVoicing("G Major",     [3, 2, 0, 0, 3, 3], [2, 1, 0, 0, 3, 4], 7, "R - 3 - 5", 1, None),
    "Am7":   ChordVoicing("Am7",         [None, 0, 2, 0, 1, 0], [0, 0, 2, 0, 1, 0], 9, "R - b3 - 5 - b7", 1, None),
    "Bm7":   ChordVoicing("Bm7",         [None, 2, 4, 2, 3, 2], [0, 1, 3, 1, 2, 1], 11, "R - b3 - 5 - b7", 2, (2, 1, 5)),
    "Cmaj7": ChordVoicing("Cmaj7",       [None, 3, 2, 0, 0, 0], [0, 3, 2, 0, 0, 0], 0, "R - 3 - 5 - 7", 1, None),
}


@dataclass
class GuitarNoteEvent:
    start_beat: float
    duration_beats: float
    string_idx: int
    fret: int
    technique: str = ""
    target_fret: Optional[int] = None
    finger: Optional[int] = None
    chord_label: str = ""
    cue: str = ""

    def sounding_midi(self, tuning: List[int] = STANDARD_TUNING) -> int:
        return fret_to_midi(self.string_idx, max(0, self.fret), tuning)


@dataclass
class GuitarPhrase:
    title: str
    subtitle: str = ""
    tempo_bpm: int = 112
    time_sig: Tuple[int, int] = (4, 4)
    key_sig: str = "A"
    prefer_flats: Optional[bool] = None
    tuning: List[int] = field(default_factory=lambda: list(STANDARD_TUNING))
    tuning_name: str = "Standard (EADGBE)"
    events: List[GuitarNoteEvent] = field(default_factory=list)

    @property
    def beats_per_bar(self) -> float:
        num, den = self.time_sig
        return num * (4.0 / den)

    @property
    def total_beats(self) -> float:
        if not self.events:
            return self.beats_per_bar
        end = max(e.start_beat + e.duration_beats for e in self.events)
        bpb = self.beats_per_bar
        return max(1, int(math.ceil((end - 1e-6) / bpb))) * bpb


# =============================================================================
# PART 2: DAYLIGHT THEME, GOOGLE FONTS & SMOOTH DRAWING PRIMITIVES
# =============================================================================

@dataclass(frozen=True)
class Theme:
    bg_white: Tuple[int, int, int] = (255, 255, 255)
    card_bg: Tuple[int, int, int] = (252, 253, 255)
    panel_subtle: Tuple[int, int, int] = (245, 247, 250)
    header_tint: Tuple[int, int, int] = (248, 250, 253)

    ink_black: Tuple[int, int, int] = (18, 18, 22)
    ink_dark: Tuple[int, int, int] = (34, 38, 46)
    ink_muted: Tuple[int, int, int] = (92, 100, 114)
    ink_faint: Tuple[int, int, int] = (145, 152, 166)

    border_light: Tuple[int, int, int] = (218, 224, 234)
    border_medium: Tuple[int, int, int] = (176, 184, 198)
    border_dark: Tuple[int, int, int] = (32, 36, 44)

    staff_line: Tuple[int, int, int] = (46, 50, 58)
    beat_grid: Tuple[int, int, int] = (228, 232, 240)
    bar_line: Tuple[int, int, int] = (24, 26, 32)

    playhead_bgr: Tuple[int, int, int] = (224, 88, 24)
    playhead_band_bgr: Tuple[int, int, int] = (252, 238, 220)
    playhead_badge_fill: Tuple[int, int, int] = (255, 232, 185)

    fretboard_wood: Tuple[int, int, int] = (234, 247, 252)
    fretboard_wood_alt: Tuple[int, int, int] = (226, 241, 248)
    fretboard_border: Tuple[int, int, int] = (165, 186, 202)
    fretboard_nut: Tuple[int, int, int] = (44, 48, 56)
    fretboard_wire: Tuple[int, int, int] = (166, 174, 186)
    fretboard_inlay: Tuple[int, int, int] = (194, 208, 218)


THEME = Theme()

GOOGLE_FONT_SPECS = {
    "display": ("Space Grotesk", "700", "SpaceGrotesk-Bold.ttf"),
    "display_med": ("Space Grotesk", "500", "SpaceGrotesk-Medium.ttf"),
    "sans": ("Inter", "400", "Inter-Regular.ttf"),
    "sans_semi": ("Inter", "600", "Inter-SemiBold.ttf"),
    "sans_bold": ("Inter", "700", "Inter-Bold.ttf"),
    "mono": ("JetBrains Mono", "500", "JetBrainsMono-Medium.ttf"),
    "mono_bold": ("JetBrains Mono", "700", "JetBrainsMono-Bold.ttf"),
    "serif": ("Merriweather", "700", "Merriweather-Bold.ttf"),
}

SYSTEM_FONT_CANDIDATES = {
    "display": [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ],
    "display_med": [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ],
    "sans": [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ],
    "sans_semi": [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ],
    "sans_bold": [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ],
    "mono": [
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/System/Library/Fonts/Supplemental/Courier New.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ],
    "mono_bold": [
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
        "C:/Windows/Fonts/consolab.ttf",
    ],
    "serif": [
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
        "C:/Windows/Fonts/timesbd.ttf",
    ],
}


class GoogleFontManager:
    def __init__(self, cache_dir: Optional[str] = None, allow_download: bool = True):
        if cache_dir is None:
            cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "guitar_viz_fonts")
        self.cache_dir = cache_dir
        self.allow_download = allow_download
        self._resolved_paths: Dict[str, Optional[str]] = {}
        self._pil_cache: Dict[Tuple[str, int], object] = {}
        self._measure_cache: Dict[Tuple[str, str, int], Tuple[int, int]] = {}

    def _fetch_google_font_ttf(self, family: str, weight: str, filename: str) -> Optional[str]:
        os.makedirs(self.cache_dir, exist_ok=True)
        out_path = os.path.join(self.cache_dir, filename)
        if os.path.isfile(out_path) and os.path.getsize(out_path) > 4000:
            return out_path
        if not self.allow_download:
            return None
        try:
            q_family = family.replace(" ", "+")
            css_url = f"https://fonts.googleapis.com/css2?family={q_family}:wght@{weight}"
            req = urllib.request.Request(css_url, headers={"User-Agent": "Mozilla/4.0 (compatible; MSIE 6.0; Windows NT 5.1)"})
            with urllib.request.urlopen(req, timeout=2.5) as resp:
                css_text = resp.read().decode("utf-8", errors="ignore")
            m = re.search(r"url\((https://fonts\.gstatic\.com/[^)]+\.ttf)\)", css_text)
            if not m:
                return None
            req2 = urllib.request.Request(m.group(1), headers={"User-Agent": "Mozilla/4.0"})
            with urllib.request.urlopen(req2, timeout=4.0) as resp2:
                data = resp2.read()
            if len(data) > 4000:
                with open(out_path, "wb") as fh:
                    fh.write(data)
                return out_path
        except Exception:
            return None
        return None

    def resolve_font_path(self, role: str) -> Optional[str]:
        if role in self._resolved_paths:
            return self._resolved_paths[role]
        spec = GOOGLE_FONT_SPECS.get(role)
        if spec:
            family, weight, fname = spec
            cached = os.path.join(self.cache_dir, fname)
            if os.path.isfile(cached) and os.path.getsize(cached) > 4000:
                self._resolved_paths[role] = cached
                return cached
            if self.allow_download:
                fetched = self._fetch_google_font_ttf(family, weight, fname)
                if fetched:
                    self._resolved_paths[role] = fetched
                    return fetched
                self.allow_download = False
        for cand in SYSTEM_FONT_CANDIDATES.get(role, []):
            if os.path.isfile(cand):
                self._resolved_paths[role] = cand
                return cand
        self._resolved_paths[role] = None
        return None

    def get_pil_font(self, role: str, size: int):
        if not HAS_PIL:
            return None
        key = (role, int(size))
        if key not in self._pil_cache:
            path = self.resolve_font_path(role)
            self._pil_cache[key] = ImageFont.truetype(path, int(size)) if path else ImageFont.load_default()
        return self._pil_cache[key]

    def measure_text(self, text: str, role: str = "sans", size: int = 20) -> Tuple[int, int]:
        if not text:
            return (0, 0)
        ck = (text, role, int(size))
        if ck in self._measure_cache:
            return self._measure_cache[ck]
        if HAS_PIL:
            font = self.get_pil_font(role, size)
            dummy = Image.new("L", (4, 4))
            bbox = ImageDraw.Draw(dummy).textbbox((0, 0), text, font=font)
            res = (max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1]))
        else:
            scale = size / 24.0
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, max(1, int(round(scale * 1.5))))
            res = (w, h)
        if len(self._measure_cache) < 4096:
            self._measure_cache[ck] = res
        return res

    def draw_text(
        self,
        canvas: np.ndarray,
        text: str,
        pos: Tuple[float, float],
        role: str = "sans",
        size: int = 20,
        color_bgr: Tuple[int, int, int] = THEME.ink_black,
        anchor: str = "tl",
    ) -> Tuple[int, int, int, int]:
        if not text:
            x, y = int(round(pos[0])), int(round(pos[1]))
            return (x, y, x, y)
        x, y = float(pos[0]), float(pos[1])
        if HAS_PIL:
            font = self.get_pil_font(role, size)
            dummy = Image.new("L", (4, 4))
            bbox = ImageDraw.Draw(dummy).textbbox((0, 0), text, font=font)
            tw = max(1, bbox[2] - bbox[0])
            th = max(1, bbox[3] - bbox[1])
            v_char = anchor[0] if len(anchor) >= 2 else "t"
            h_char = anchor[1] if len(anchor) >= 2 else "l"
            ox = x if h_char == "l" else (x - tw / 2.0 if h_char == "c" else x - tw)
            oy = y if v_char == "t" else (y - th / 2.0 if v_char == "m" else y - th)

            pad = 4
            ix0 = int(np.floor(ox)) - pad
            iy0 = int(np.floor(oy)) - pad
            ix1 = ix0 + tw + 2 * pad
            iy1 = iy0 + th + 2 * pad

            H, W = canvas.shape[:2]
            cx0, cy0 = max(0, ix0), max(0, iy0)
            cx1, cy1 = min(W, ix1), min(H, iy1)
            if cx1 <= cx0 or cy1 <= cy0:
                return (ix0, iy0, ix1, iy1)

            mask_img = Image.new("L", (ix1 - ix0, iy1 - iy0), 0)
            ImageDraw.Draw(mask_img).text(
                (pad - bbox[0] + (ox - int(np.floor(ox))), pad - bbox[1] + (oy - int(np.floor(oy)))),
                text, font=font, fill=255,
            )
            alpha = np.array(mask_img, dtype=np.float32) * (1.0 / 255.0)
            sub_alpha = alpha[(cy0 - iy0):(cy1 - iy0), (cx0 - ix0):(cx1 - ix0)][..., None]
            roi = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
            col = np.array(color_bgr, dtype=np.float32).reshape(1, 1, 3)
            canvas[cy0:cy1, cx0:cx1] = np.clip(roi * (1.0 - sub_alpha) + col * sub_alpha, 0, 255).astype(np.uint8)
            return (int(round(ox)), int(round(oy)), int(round(ox + tw)), int(round(oy + th)))

        scale = size / 24.0
        thick = max(1, int(round(scale * 1.6)))
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
        v_char = anchor[0] if len(anchor) >= 2 else "t"
        h_char = anchor[1] if len(anchor) >= 2 else "l"
        ox = x if h_char == "l" else (x - tw / 2.0 if h_char == "c" else x - tw)
        oy = y + th if v_char == "t" else (y + th / 2.0 if v_char == "m" else y)
        cv2.putText(canvas, text, (int(round(ox)), int(round(oy))), cv2.FONT_HERSHEY_DUPLEX, scale, color_bgr, thick, cv2.LINE_AA)
        return (int(round(ox)), int(round(oy - th)), int(round(ox + tw)), int(round(oy)))


FONTS = GoogleFontManager()


def draw_rounded_rect(
    canvas: np.ndarray,
    rect: Tuple[int, int, int, int],
    radius: int,
    fill_bgr: Optional[Tuple[int, int, int]] = None,
    border_bgr: Optional[Tuple[int, int, int]] = None,
    thickness: int = 2,
    alpha: float = 1.0,
) -> None:
    x, y, w, h = [int(round(v)) for v in rect]
    if w <= 0 or h <= 0:
        return
    r = max(0, min(int(radius), w // 2, h // 2))
    if r == 0:
        pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    else:
        pts = []
        for cx, cy, a0, a1 in [
            (x + w - r, y + r, -90, 0),
            (x + w - r, y + h - r, 0, 90),
            (x + r, y + h - r, 90, 180),
            (x + r, y + r, 180, 270),
        ]:
            for deg in np.linspace(a0, a1, 14):
                rad = np.deg2rad(deg)
                pts.append((int(round(cx + r * np.cos(rad))), int(round(cy + r * np.sin(rad)))))
    poly = np.array(pts, dtype=np.int32)

    if fill_bgr is not None:
        if alpha >= 0.999:
            cv2.fillPoly(canvas, [poly], fill_bgr, cv2.LINE_AA)
        else:
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(canvas.shape[1], x + w + 1), min(canvas.shape[0], y + h + 1)
            if x1 > x0 and y1 > y0:
                overlay = canvas[y0:y1, x0:x1].copy()
                shifted = poly - np.array([[x0, y0]], dtype=np.int32)
                cv2.fillPoly(overlay, [shifted], fill_bgr, cv2.LINE_AA)
                canvas[y0:y1, x0:x1] = cv2.addWeighted(overlay, alpha, canvas[y0:y1, x0:x1], 1.0 - alpha, 0)

    if border_bgr is not None and thickness > 0:
        cv2.polylines(canvas, [poly], True, border_bgr, thickness, cv2.LINE_AA)


def draw_pill_badge(
    canvas: np.ndarray,
    center: Tuple[float, float],
    text: str,
    fill_bgr: Tuple[int, int, int],
    border_bgr: Tuple[int, int, int],
    text_bgr: Tuple[int, int, int] = THEME.ink_black,
    role: str = "sans_bold",
    font_size: int = 16,
    pad_x: int = 10,
    pad_y: int = 5,
    border_thickness: int = 2,
    min_width: int = 0,
    radius: Optional[int] = None,
) -> Tuple[int, int, int, int]:
    tw, th = FONTS.measure_text(text, role=role, size=font_size)
    w = max(min_width, tw + 2 * pad_x)
    h = th + 2 * pad_y
    x = int(round(center[0] - w / 2.0))
    y = int(round(center[1] - h / 2.0))
    r = h // 2 if radius is None else radius
    draw_rounded_rect(canvas, (x, y, w, h), r, fill_bgr=fill_bgr, border_bgr=border_bgr, thickness=border_thickness)
    FONTS.draw_text(canvas, text, (center[0], center[1]), role=role, size=font_size, color_bgr=text_bgr, anchor="mc")
    return (x, y, w, h)


# =============================================================================
# PART 3: VECTOR MUSIC ENGRAVING SYMBOLS
# =============================================================================

def _eval_cubic_bezier(p0, p1, p2, p3, n: int = 20) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n)[:, None]
    pts = (
        ((1 - t) ** 3) * np.array(p0, dtype=np.float32)
        + 3 * ((1 - t) ** 2) * t * np.array(p1, dtype=np.float32)
        + 3 * (1 - t) * (t ** 2) * np.array(p2, dtype=np.float32)
        + (t ** 3) * np.array(p3, dtype=np.float32)
    )
    return np.round(pts).astype(np.int32)


def draw_treble_clef(
    canvas: np.ndarray,
    cx: float,
    staff_bottom_y: float,
    staff_sp: float,
    color_bgr: Tuple[int, int, int] = THEME.ink_black,
    show_8vb: bool = True,
) -> None:
    s = float(staff_sp)
    y_g4 = staff_bottom_y - s
    y_b4 = staff_bottom_y - 2.0 * s
    y_d5 = staff_bottom_y - 3.0 * s
    y_f5 = staff_bottom_y - 4.0 * s
    segs = [
        _eval_cubic_bezier((cx - 0.10 * s, y_g4 + 0.15 * s), (cx - 0.10 * s, y_g4 - 0.55 * s), (cx + 0.72 * s, y_g4 - 0.55 * s), (cx + 0.75 * s, y_g4 + 0.08 * s), 18),
        _eval_cubic_bezier((cx + 0.75 * s, y_g4 + 0.08 * s), (cx + 0.78 * s, y_g4 + 0.95 * s), (cx - 0.88 * s, y_g4 + 0.95 * s), (cx - 0.92 * s, y_g4 - 0.05 * s), 20),
        _eval_cubic_bezier((cx - 0.92 * s, y_g4 - 0.05 * s), (cx - 0.96 * s, y_b4 - 0.55 * s), (cx + 0.72 * s, y_d5 - 0.75 * s), (cx + 0.58 * s, y_f5 - 0.85 * s), 22),
        _eval_cubic_bezier((cx + 0.58 * s, y_f5 - 0.85 * s), (cx + 0.45 * s, y_f5 - 1.65 * s), (cx - 0.20 * s, y_f5 - 1.60 * s), (cx - 0.22 * s, y_f5 - 0.75 * s), 16),
        _eval_cubic_bezier((cx - 0.22 * s, y_f5 - 0.75 * s), (cx - 0.20 * s, y_d5 + 0.2 * s), (cx + 0.14 * s, y_g4 + 0.6 * s), (cx + 0.20 * s, staff_bottom_y + 1.15 * s), 22),
        _eval_cubic_bezier((cx + 0.20 * s, staff_bottom_y + 1.15 * s), (cx + 0.24 * s, staff_bottom_y + 1.80 * s), (cx - 0.58 * s, staff_bottom_y + 1.75 * s), (cx - 0.62 * s, staff_bottom_y + 1.25 * s), 14),
    ]
    thick_main = max(2, int(round(s * 0.16)))
    thick_spine = max(2, int(round(s * 0.13)))
    for i, pts in enumerate(segs):
        cv2.polylines(canvas, [pts], False, color_bgr, thick_main if i <= 3 else thick_spine, cv2.LINE_AA)
    cv2.circle(canvas, (int(round(cx - 0.56 * s)), int(round(staff_bottom_y + 1.22 * s))), max(2, int(round(s * 0.22))), color_bgr, -1, cv2.LINE_AA)
    if show_8vb:
        FONTS.draw_text(canvas, "8", (cx - 0.05 * s, staff_bottom_y + 2.05 * s), role="serif", size=max(11, int(round(s * 0.85))), color_bgr=color_bgr, anchor="mc")


def draw_accidental(canvas: np.ndarray, kind: str, cx: float, cy: float, staff_sp: float, color_bgr: Tuple[int, int, int] = THEME.ink_black) -> None:
    if not kind:
        return
    s = float(staff_sp)
    lw = max(1, int(round(s * 0.10)))
    bar_lw = max(2, int(round(s * 0.20)))
    if kind == "#":
        dx, dy = 0.22 * s, 0.72 * s
        cv2.line(canvas, (int(cx - dx), int(cy - dy)), (int(cx - dx), int(cy + dy)), color_bgr, lw, cv2.LINE_AA)
        cv2.line(canvas, (int(cx + dx), int(cy - dy - 0.1 * s)), (int(cx + dx), int(cy + dy - 0.1 * s)), color_bgr, lw, cv2.LINE_AA)
        cv2.line(canvas, (int(cx - 0.44 * s), int(cy - 0.15 * s)), (int(cx + 0.44 * s), int(cy - 0.34 * s)), color_bgr, bar_lw, cv2.LINE_AA)
        cv2.line(canvas, (int(cx - 0.44 * s), int(cy + 0.32 * s)), (int(cx + 0.44 * s), int(cy + 0.13 * s)), color_bgr, bar_lw, cv2.LINE_AA)
    elif kind == "b":
        sx = int(round(cx - 0.20 * s))
        cv2.line(canvas, (sx, int(round(cy - 1.15 * s))), (sx, int(round(cy + 0.45 * s))), color_bgr, lw + 1, cv2.LINE_AA)
        pts1 = _eval_cubic_bezier((sx, cy - 0.10 * s), (sx + 0.55 * s, cy - 0.55 * s), (sx + 0.65 * s, cy + 0.18 * s), (sx, cy + 0.45 * s), 14)
        cv2.polylines(canvas, [pts1], False, color_bgr, bar_lw, cv2.LINE_AA)
    elif kind == "n":
        dx = 0.22 * s
        cv2.line(canvas, (int(cx - dx), int(cy - 0.82 * s)), (int(cx - dx), int(cy + 0.32 * s)), color_bgr, lw, cv2.LINE_AA)
        cv2.line(canvas, (int(cx + dx), int(cy - 0.32 * s)), (int(cx + dx), int(cy + 0.82 * s)), color_bgr, lw, cv2.LINE_AA)
        cv2.line(canvas, (int(cx - dx), int(cy - 0.20 * s)), (int(cx + dx), int(cy - 0.35 * s)), color_bgr, bar_lw, cv2.LINE_AA)
        cv2.line(canvas, (int(cx - dx), int(cy + 0.35 * s)), (int(cx + dx), int(cy + 0.20 * s)), color_bgr, bar_lw, cv2.LINE_AA)


def draw_notehead(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    staff_sp: float,
    fill_bgr: Tuple[int, int, int],
    border_bgr: Tuple[int, int, int],
    duration_beats: float,
    is_harmonic: bool = False,
    is_muted: bool = False,
    active: bool = False,
    note_label: str = "",
) -> Tuple[float, float]:
    s = float(staff_sp)
    rx, ry = 0.72 * s, 0.50 * s
    ix, iy = int(round(cx)), int(round(cy))
    if active:
        cv2.ellipse(canvas, (ix, iy), (int(round(rx + 5)), int(round(ry + 5))), -20.0, 0, 360, THEME.playhead_bgr, 3, cv2.LINE_AA)
    if is_muted:
        d = int(round(0.48 * s))
        cv2.line(canvas, (ix - d, iy - d), (ix + d, iy + d), THEME.ink_black, 3, cv2.LINE_AA)
        cv2.line(canvas, (ix - d, iy + d), (ix + d, iy - d), THEME.ink_black, 3, cv2.LINE_AA)
        return (rx, ry)
    if is_harmonic:
        pts = np.array([[ix, int(round(cy - ry * 1.1))], [int(round(cx + rx * 1.05)), iy], [ix, int(round(cy + ry * 1.1))], [int(round(cx - rx * 1.05)), iy]], dtype=np.int32)
        cv2.fillPoly(canvas, [pts], fill_bgr, cv2.LINE_AA)
        cv2.polylines(canvas, [pts], True, THEME.ink_black, 2, cv2.LINE_AA)
        return (rx, ry)
    is_hollow = duration_beats >= 1.99
    if is_hollow:
        cv2.ellipse(canvas, (ix, iy), (int(round(rx)), int(round(ry))), -20.0, 0, 360, fill_bgr, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (ix, iy), (int(round(rx * 0.56)), int(round(ry * 0.42))), -20.0, 0, 360, THEME.bg_white, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (ix, iy), (int(round(rx)), int(round(ry))), -20.0, 0, 360, THEME.ink_black, 2, cv2.LINE_AA)
    else:
        cv2.ellipse(canvas, (ix, iy), (int(round(rx)), int(round(ry))), -20.0, 0, 360, fill_bgr, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (ix, iy), (int(round(rx)), int(round(ry))), -20.0, 0, 360, THEME.ink_black, 2, cv2.LINE_AA)
    if note_label and not is_hollow:
        FONTS.draw_text(canvas, note_label, (cx, cy), role="sans_bold", size=max(9, int(round(s * 0.66))), color_bgr=THEME.ink_black, anchor="mc")
    return (rx, ry)


def draw_eighth_flag(canvas: np.ndarray, stem_x: float, stem_tip_y: float, stem_up: bool, num_flags: int, staff_sp: float, color_bgr: Tuple[int, int, int] = THEME.ink_black) -> None:
    s = float(staff_sp)
    thick = max(2, int(round(s * 0.18)))
    for i in range(num_flags):
        dy = i * 0.55 * s * (1 if stem_up else -1)
        y0 = stem_tip_y + dy
        if stem_up:
            pts = _eval_cubic_bezier((stem_x, y0), (stem_x + 0.55 * s, y0 + 0.55 * s), (stem_x + 0.88 * s, y0 + 1.05 * s), (stem_x + 0.42 * s, y0 + 1.65 * s), 14)
        else:
            pts = _eval_cubic_bezier((stem_x, y0), (stem_x + 0.55 * s, y0 - 0.55 * s), (stem_x + 0.88 * s, y0 - 1.05 * s), (stem_x + 0.42 * s, y0 - 1.65 * s), 14)
        cv2.polylines(canvas, [pts], False, color_bgr, thick, cv2.LINE_AA)


def draw_slur_arc(canvas: np.ndarray, x0: float, y0: float, x1: float, y1: float, above: bool = True, label: str = "", color_bgr: Tuple[int, int, int] = THEME.ink_dark, thickness: int = 2) -> None:
    dx = max(10.0, abs(x1 - x0))
    arch = min(22.0, max(10.0, dx * 0.24)) * (-1.0 if above else 1.0)
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0 + arch
    pts = _eval_cubic_bezier((x0, y0), (x0 + (x1 - x0) * 0.28, y0 + arch), (x0 + (x1 - x0) * 0.72, y1 + arch), (x1, y1), 16)
    cv2.polylines(canvas, [pts], False, color_bgr, thickness, cv2.LINE_AA)
    if label:
        ly = cy - 8 if above else cy + 10
        FONTS.draw_text(canvas, label, (cx, ly), role="sans_bold", size=12, color_bgr=color_bgr, anchor="mc")


def draw_vibrato_wave(canvas: np.ndarray, x0: float, x1: float, y: float, amplitude: float = 3.5, period: float = 10.0, color_bgr: Tuple[int, int, int] = THEME.ink_dark) -> None:
    if x1 <= x0 + 8:
        return
    xs = np.linspace(x0, x1, max(14, int((x1 - x0) / 2.0)))
    ys = y + amplitude * np.sin((xs - x0) * (2.0 * np.pi / period))
    pts = np.stack([np.round(xs), np.round(ys)], axis=1).astype(np.int32)
    cv2.polylines(canvas, [pts], False, color_bgr, 2, cv2.LINE_AA)


def draw_bend_arrow(canvas: np.ndarray, x: float, y_note: float, y_top: float, label: str = "full", color_bgr: Tuple[int, int, int] = THEME.ink_dark) -> None:
    pts = _eval_cubic_bezier((x + 12, y_note), (x + 24, y_note), (x + 28, (y_note + y_top) * 0.5), (x + 28, y_top + 6), 16)
    cv2.polylines(canvas, [pts], False, color_bgr, 2, cv2.LINE_AA)
    tx, ty = int(round(x + 28)), int(round(y_top + 2))
    tri = np.array([[tx, ty], [tx - 5, ty + 8], [tx + 5, ty + 8]], dtype=np.int32)
    cv2.fillPoly(canvas, [tri], color_bgr, cv2.LINE_AA)
    if label:
        FONTS.draw_text(canvas, label, (tx, ty - 2), role="sans_bold", size=12, color_bgr=color_bgr, anchor="bc")


# =============================================================================
# PART 4: 1080P HIGH-SPEED PAGE & OVERLAY COMPONENTS
# =============================================================================

LAYOUT_W = 1920
LAYOUT_H = 1080
MARGIN = 10
INNER_W = LAYOUT_W - 2 * MARGIN  # 1900

RECT_HEADER = (MARGIN, MARGIN, INNER_W, 78)                          # y = 10..88
RECT_CHORDS = (MARGIN, 95, INNER_W, 172)                             # y = 95..267
RECT_SHEET_TAB = (MARGIN, 274, INNER_W, 442)                         # y = 274..716
RECT_FRETBOARD = (MARGIN, 723, INNER_W, 248)                         # y = 723..971
RECT_SCRUBBER = (MARGIN, 978, INNER_W, 44)                           # y = 978..1022
RECT_LEGEND = (MARGIN, 1029, INNER_W, 40)                            # y = 1029..1069


def draw_chord_diagram_card_1080(
    canvas: np.ndarray,
    rect: Tuple[int, int, int, int],
    voicing: ChordVoicing,
    tuning: List[int] = STANDARD_TUNING,
    active: bool = False,
) -> None:
    x, y, w, h = rect
    border_col = THEME.playhead_bgr if active else THEME.border_light
    border_th = 4 if active else 2
    fill_col = (255, 250, 240) if active else THEME.card_bg
    draw_rounded_rect(canvas, (x, y, w, h), 12, fill_bgr=fill_col, border_bgr=border_col, thickness=border_th)

    FONTS.draw_text(canvas, voicing.name, (x + w / 2.0, y + 7), role="display", size=18, color_bgr=THEME.ink_black, anchor="tc")

    num_frets = 5
    grid_top = y + 52
    grid_bottom = y + h - 24
    grid_h = grid_bottom - grid_top
    grid_w = min(w - 76, 108)
    gx0 = int(round(x + (w - grid_w) / 2.0 + 8))
    gx1 = gx0 + grid_w
    str_dx = grid_w / 5.0
    fret_dy = grid_h / float(num_frets)

    dot_r = 8
    if voicing.base_fret > 1:
        # Clear of the 6th-string dot radius + border
        FONTS.draw_text(canvas, f"{voicing.base_fret}fr", (gx0 - dot_r - 7, grid_top + fret_dy * 0.5), role="mono_bold", size=13, color_bgr=THEME.ink_black, anchor="mr")

    for f_i in range(num_frets + 1):
        fy = int(round(grid_top + f_i * fret_dy))
        if f_i == 0 and voicing.base_fret == 1:
            cv2.line(canvas, (gx0 - 2, fy), (gx1 + 2, fy), THEME.ink_black, 5, cv2.LINE_AA)
        else:
            cv2.line(canvas, (gx0, fy), (gx1, fy), THEME.border_medium, 2, cv2.LINE_AA)

    for idx_low in range(6):
        s_idx = 5 - idx_low
        sw = get_string_swatch(s_idx)
        sx = int(round(gx0 + idx_low * str_dx))
        thick = max(1, int(round(3.2 - idx_low * 0.35)))
        cv2.line(canvas, (sx, grid_top), (sx, grid_bottom), sw.border_bgr, thick, cv2.LINE_AA)

    if voicing.barre is not None:
        b_fret, i_from, i_to = voicing.barre
        rel_f = b_fret - voicing.base_fret + 1
        if 1 <= rel_f <= num_frets:
            by = int(round(grid_top + (rel_f - 0.5) * fret_dy))
            cv2.line(canvas, (int(round(gx0 + i_from * str_dx)), by), (int(round(gx0 + i_to * str_dx)), by), (210, 215, 224), 12, cv2.LINE_AA)
            cv2.line(canvas, (int(round(gx0 + i_from * str_dx)), by), (int(round(gx0 + i_to * str_dx)), by), THEME.ink_dark, 2, cv2.LINE_AA)

    top_sym_y = grid_top - 13
    for idx_low in range(6):
        s_idx = 5 - idx_low
        fret = voicing.frets_6_to_1[idx_low]
        sx = gx0 + idx_low * str_dx
        if fret is None:
            FONTS.draw_text(canvas, "X", (sx, top_sym_y), role="sans_bold", size=13, color_bgr=THEME.ink_muted, anchor="mc")
            continue
        midi = fret_to_midi(s_idx, fret, tuning)
        note_sw = get_note_swatch(midi)
        note_name = midi_to_note_name(midi)
        if fret == 0:
            cv2.circle(canvas, (int(round(sx)), int(round(top_sym_y))), 7, note_sw.fill_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(sx)), int(round(top_sym_y))), 7, THEME.ink_black, 2, cv2.LINE_AA)
            FONTS.draw_text(canvas, note_name, (sx, top_sym_y), role="sans_bold", size=9, color_bgr=THEME.ink_black, anchor="mc")
        else:
            rel_f = fret - voicing.base_fret + 1
            if 1 <= rel_f <= num_frets:
                dy = grid_top + (rel_f - 0.5) * fret_dy
                cv2.circle(canvas, (int(round(sx)), int(round(dy))), dot_r, note_sw.fill_bgr, -1, cv2.LINE_AA)
                cv2.circle(canvas, (int(round(sx)), int(round(dy))), dot_r, THEME.ink_black, 2, cv2.LINE_AA)
                FONTS.draw_text(canvas, note_name, (sx, dy), role="sans_bold", size=9, color_bgr=THEME.ink_black, anchor="mc")

    for idx_low, sn in enumerate(["E", "A", "D", "G", "B", "e"]):
        FONTS.draw_text(canvas, sn, (gx0 + idx_low * str_dx, grid_bottom + 6), role="mono_bold", size=12, color_bgr=THEME.ink_muted, anchor="tc")


def draw_legend_strip_1080(canvas: np.ndarray, rect: Tuple[int, int, int, int]) -> None:
    x, y, w, h = rect
    draw_rounded_rect(canvas, (x, y, w, h), 8, fill_bgr=THEME.panel_subtle, border_bgr=THEME.border_light, thickness=1)
    cy = y + h // 2
    cx = x + 16
    FONTS.draw_text(canvas, "NOTES:", (cx, cy), role="sans_bold", size=13, color_bgr=THEME.ink_black, anchor="ml")
    cx += 66
    for sw in NOTE_COLOR_WHEEL:
        _, _, bw, _ = draw_pill_badge(
            canvas, (cx + 21, cy), sw.name, fill_bgr=sw.fill_bgr, border_bgr=sw.border_bgr,
            text_bgr=THEME.ink_black, role="sans_bold", font_size=13, pad_x=7, pad_y=3, min_width=38, radius=6,
        )
        cx += bw + 6
    cx += 14
    cv2.line(canvas, (cx, y + 7), (cx, y + h - 7), THEME.border_medium, 2)
    cx += 16
    FONTS.draw_text(canvas, "STRINGS:", (cx, cy), role="sans_bold", size=13, color_bgr=THEME.ink_black, anchor="ml")
    cx += 78
    for idx, sw in enumerate(STRING_COLORS):
        _, _, bw, _ = draw_pill_badge(
            canvas, (cx + 25, cy), TUNING_LABELS_STD[idx], fill_bgr=sw.fill_bgr, border_bgr=sw.border_bgr,
            text_bgr=THEME.ink_black, role="sans_bold", font_size=13, pad_x=8, pad_y=3, min_width=48, radius=6,
        )
        cx += bw + 7


class SheetTabGeometry:
    def __init__(self, rect: Tuple[int, int, int, int], beat_start: float, beat_end: float, beats_per_bar: float = 4.0):
        self.rect = rect
        x, y, w, h = rect
        self.x, self.y, self.w, self.h = x, y, w, h
        self.beat_start = beat_start
        self.beat_end = beat_end
        self.total_beats = max(1.0, beat_end - beat_start)
        self.beats_per_bar = beats_per_bar

        self.header_w = 175
        self.lead_in_px = 34
        self.tail_pad_px = 32
        self.x_clef_area = x + 14
        self.x_bar_start = x + self.header_w
        self.x_music_start = self.x_bar_start + self.lead_in_px
        self.x_music_end = x + w - 22 - self.tail_pad_px
        self.usable_w = max(200.0, self.x_music_end - self.x_music_start)
        self.x_end_bar = x + w - 20

        self.ruler_h = 30
        self.sheet_top_pad = 102
        self.staff_sp = 13.0
        self.y_f5 = y + self.ruler_h + self.sheet_top_pad
        self.y_e4 = self.y_f5 + 4.0 * self.staff_sp

        self.tab_sp = 21.5
        self.y_tab_top = y + 258
        self.y_tab_bottom = self.y_tab_top + 5.0 * self.tab_sp

        self.band_top = y + self.ruler_h + 26
        self.band_bot = int(round(self.y_tab_bottom + 38))

    def beat_to_x(self, b: float) -> float:
        return self.x_music_start + ((b - self.beat_start) / self.total_beats) * self.usable_w

    def step_to_y(self, step: int) -> float:
        return self.y_e4 - (step - 2) * (self.staff_sp * 0.5)

    def string_to_y(self, s_idx: int) -> float:
        return self.y_tab_top + s_idx * self.tab_sp


def draw_synced_sheet_and_tab_static(
    canvas: np.ndarray,
    geom: SheetTabGeometry,
    phrase: GuitarPhrase,
    section_key_sig: str,
) -> List[Dict]:
    x, y, w, h = geom.rect
    draw_rounded_rect(canvas, (x, y, w, h), 12, fill_bgr=THEME.bg_white, border_bgr=THEME.border_light, thickness=2)

    bpb = geom.beats_per_bar
    b = math.floor(geom.beat_start)
    while b <= geom.beat_end + 1e-4:
        bx = int(round(geom.beat_to_x(b)))
        is_bar = abs(b % bpb) < 1e-4 or abs((b % bpb) - bpb) < 1e-4
        if is_bar:
            bar_idx = int(round(b / bpb)) + 1
            if b < geom.beat_end - 1e-4:
                FONTS.draw_text(canvas, f"M{bar_idx}", (bx, y + 15), role="sans_bold", size=14, color_bgr=THEME.ink_black, anchor="mc")
            if geom.beat_start + 1e-4 < b < geom.beat_end - 1e-4:
                cv2.line(canvas, (bx, int(round(geom.y_f5))), (bx, int(round(geom.y_e4))), THEME.bar_line, 2, cv2.LINE_AA)
                cv2.line(canvas, (bx, int(round(geom.y_tab_top))), (bx, int(round(geom.y_tab_bottom))), THEME.bar_line, 2, cv2.LINE_AA)
        else:
            beat_num = int(round(b % bpb)) + 1
            FONTS.draw_text(canvas, str(beat_num), (bx, y + 15), role="mono", size=12, color_bgr=THEME.ink_faint, anchor="mc")
            cv2.line(canvas, (bx, int(round(geom.y_f5 - 10))), (bx, int(round(geom.y_tab_bottom + 12))), THEME.beat_grid, 1, cv2.LINE_AA)
        b += 1.0

    for i in range(5):
        sy = int(round(geom.y_f5 + i * geom.staff_sp))
        cv2.line(canvas, (geom.x_clef_area, sy), (geom.x_end_bar, sy), THEME.staff_line, 2, cv2.LINE_AA)

    cv2.line(canvas, (geom.x_clef_area, int(round(geom.y_f5))), (geom.x_clef_area, int(round(geom.y_tab_bottom))), THEME.bar_line, 3, cv2.LINE_AA)
    cv2.line(canvas, (geom.x_bar_start, int(round(geom.y_f5))), (geom.x_bar_start, int(round(geom.y_e4))), THEME.bar_line, 2, cv2.LINE_AA)
    cv2.line(canvas, (geom.x_bar_start, int(round(geom.y_tab_top))), (geom.x_bar_start, int(round(geom.y_tab_bottom))), THEME.bar_line, 2, cv2.LINE_AA)
    cv2.line(canvas, (geom.x_end_bar - 5, int(round(geom.y_f5))), (geom.x_end_bar - 5, int(round(geom.y_e4))), THEME.bar_line, 2, cv2.LINE_AA)
    cv2.line(canvas, (geom.x_end_bar, int(round(geom.y_f5))), (geom.x_end_bar, int(round(geom.y_e4))), THEME.bar_line, 3, cv2.LINE_AA)
    cv2.line(canvas, (geom.x_end_bar - 5, int(round(geom.y_tab_top))), (geom.x_end_bar - 5, int(round(geom.y_tab_bottom))), THEME.bar_line, 2, cv2.LINE_AA)
    cv2.line(canvas, (geom.x_end_bar, int(round(geom.y_tab_top))), (geom.x_end_bar, int(round(geom.y_tab_bottom))), THEME.bar_line, 3, cv2.LINE_AA)

    draw_treble_clef(canvas, geom.x_clef_area + 30, geom.y_e4, geom.staff_sp, THEME.ink_black, show_8vb=True)

    ks_count = KEY_SIGNATURES.get(section_key_sig, 0)
    ks_x = geom.x_clef_area + 64
    if ks_count > 0:
        for k_i in range(ks_count):
            draw_accidental(canvas, "#", ks_x + k_i * 10, geom.step_to_y(TREBLE_SHARP_STEPS[k_i]), geom.staff_sp, THEME.ink_black)
        ks_x += ks_count * 10 + 6
    elif ks_count < 0:
        for k_i in range(-ks_count):
            draw_accidental(canvas, "b", ks_x + k_i * 10, geom.step_to_y(TREBLE_FLAT_STEPS[k_i]), geom.staff_sp, THEME.ink_black)
        ks_x += (-ks_count) * 10 + 6

    ts_x = max(ks_x + 12, geom.x_bar_start - 30)
    FONTS.draw_text(canvas, str(phrase.time_sig[0]), (ts_x, geom.y_f5 + geom.staff_sp * 1.0), role="serif", size=22, color_bgr=THEME.ink_black, anchor="mc")
    FONTS.draw_text(canvas, str(phrase.time_sig[1]), (ts_x, geom.y_f5 + geom.staff_sp * 3.0), role="serif", size=22, color_bgr=THEME.ink_black, anchor="mc")

    FONTS.draw_text(canvas, "T", (geom.x_clef_area + 22, geom.y_tab_top + 1.1 * geom.tab_sp), role="display", size=20, color_bgr=THEME.ink_black, anchor="mc")
    FONTS.draw_text(canvas, "A", (geom.x_clef_area + 22, geom.y_tab_top + 2.5 * geom.tab_sp), role="display", size=20, color_bgr=THEME.ink_black, anchor="mc")
    FONTS.draw_text(canvas, "B", (geom.x_clef_area + 22, geom.y_tab_top + 3.9 * geom.tab_sp), role="display", size=20, color_bgr=THEME.ink_black, anchor="mc")

    for s_idx in range(6):
        sy = int(round(geom.string_to_y(s_idx)))
        sw = get_string_swatch(s_idx)
        cv2.line(canvas, (geom.x_clef_area + 48, sy), (geom.x_end_bar, sy), sw.border_bgr, max(2, int(round(1.5 + s_idx * 0.35))), cv2.LINE_AA)
        s_label = midi_to_note_name(phrase.tuning[s_idx])
        if s_idx == 0 and s_label == "E":
            s_label = "e"
        draw_pill_badge(
            canvas, (geom.x_bar_start - 34, sy), f"{s_idx + 1} {s_label}", fill_bgr=sw.fill_bgr,
            border_bgr=sw.border_bgr, text_bgr=THEME.ink_black, role="mono_bold", font_size=13, pad_x=8, pad_y=3, min_width=46, radius=6,
        )

    vis_events = [ev for ev in phrase.events if geom.beat_start - 1e-4 <= ev.start_beat < geom.beat_end - 1e-4]
    vis_events.sort(key=lambda e: (e.start_beat, -e.string_idx))

    groups: List[Tuple[float, List[GuitarNoteEvent]]] = []
    for ev in vis_events:
        if groups and abs(groups[-1][0] - ev.start_beat) < 1e-4:
            groups[-1][1].append(ev)
        else:
            groups.append((ev.start_beat, [ev]))

    prefer_flats = KEY_SIGNATURES.get(section_key_sig, 0) < 0
    key_map = key_accidental_map(section_key_sig)
    bar_acc_mem: Dict[Tuple[int, int], str] = {}

    last_chord_x = -999.0
    for b_pos, grp in groups:
        clabels = [e.chord_label for e in grp if e.chord_label]
        if clabels:
            gx = geom.beat_to_x(b_pos)
            if gx - last_chord_x > 46:
                draw_pill_badge(
                    canvas, (gx, y + geom.ruler_h + 14), clabels[0], fill_bgr=(238, 244, 255),
                    border_bgr=(110, 145, 210), text_bgr=THEME.ink_black, role="sans_bold", font_size=13,
                    pad_x=9, pad_y=3, radius=6,
                )
                last_chord_x = gx

    stem_infos = []
    for b_pos, grp in groups:
        bar_idx = int(math.floor((b_pos + 1e-5) / bpb))
        gx = geom.beat_to_x(b_pos)
        dur = min(e.duration_beats for e in grp)
        steps_and_accs = []
        for e in grp:
            step, letter_name, note_acc = midi_to_written_staff_info(e.sounding_midi(phrase.tuning), prefer_flats=prefer_flats)
            cur_state = bar_acc_mem.get((bar_idx, step), key_map[letter_name])
            if note_acc != cur_state:
                shown_acc = "n" if note_acc == "" else note_acc
                bar_acc_mem[(bar_idx, step)] = note_acc
            else:
                shown_acc = ""
            steps_and_accs.append((step, shown_acc))

        steps = [sa[0] for sa in steps_and_accs]
        stem_up = (sum(steps) / len(steps)) < 6.0
        min_step, max_step = min(steps), max(steps)
        rx = 0.72 * geom.staff_sp
        stem_len = 3.1 * geom.staff_sp
        if dur >= 3.99:
            stem_x, stem_tip_y = gx, geom.step_to_y(max_step)
        elif stem_up:
            stem_x = gx + rx - 1.5
            stem_tip_y = geom.step_to_y(max_step) - stem_len
        else:
            stem_x = gx - rx + 1.5
            stem_tip_y = geom.step_to_y(min_step) + stem_len

        stem_infos.append({
            "beat": b_pos, "gx": gx, "grp": grp, "dur": dur, "steps_accs": steps_and_accs,
            "stem_up": stem_up, "stem_x": stem_x, "stem_tip_y": stem_tip_y,
            "min_step": min_step, "max_step": max_step,
        })

    beam_runs: List[List[int]] = []
    cur_run: List[int] = []
    for idx, info in enumerate(stem_infos):
        if info["dur"] <= 0.55 and len(info["grp"]) <= 3:
            if not cur_run:
                cur_run = [idx]
            else:
                prev = stem_infos[cur_run[-1]]
                if int(prev["beat"] // 1.0) == int(info["beat"] // 1.0) and (info["beat"] - prev["beat"]) <= 0.55:
                    cur_run.append(idx)
                else:
                    if len(cur_run) >= 2:
                        beam_runs.append(cur_run)
                    cur_run = [idx]
        else:
            if len(cur_run) >= 2:
                beam_runs.append(cur_run)
            cur_run = []
    if len(cur_run) >= 2:
        beam_runs.append(cur_run)
    beamed_indices = {i for run in beam_runs for i in run}

    for run in beam_runs:
        unified_up = sum(1 if stem_infos[i]["stem_up"] else -1 for i in run) >= 0
        rx = 0.72 * geom.staff_sp
        for i in run:
            inf = stem_infos[i]
            inf["stem_up"] = unified_up
            if unified_up:
                inf["stem_x"] = inf["gx"] + rx - 1.5
                inf["stem_tip_y"] = geom.step_to_y(inf["max_step"]) - 3.0 * geom.staff_sp
            else:
                inf["stem_x"] = inf["gx"] - rx + 1.5
                inf["stem_tip_y"] = geom.step_to_y(inf["min_step"]) + 3.0 * geom.staff_sp
        target_y = (min if unified_up else max)(stem_infos[i]["stem_tip_y"] for i in run)
        for i in run:
            stem_infos[i]["stem_tip_y"] = target_y

        x0, x1 = stem_infos[run[0]]["stem_x"], stem_infos[run[-1]]["stem_x"]
        cv2.line(canvas, (int(round(x0)), int(round(target_y))), (int(round(x1)), int(round(target_y))), THEME.ink_black, 5, cv2.LINE_AA)
        if any(stem_infos[i]["dur"] <= 0.30 for i in run):
            yb2 = target_y + (7 if unified_up else -7)
            for k in range(len(run) - 1):
                if stem_infos[run[k]]["dur"] <= 0.30 or stem_infos[run[k + 1]]["dur"] <= 0.30:
                    cv2.line(canvas, (int(round(stem_infos[run[k]]["stem_x"])), int(round(yb2))), (int(round(stem_infos[run[k + 1]]["stem_x"])), int(round(yb2))), THEME.ink_black, 4, cv2.LINE_AA)

        tx0, tx1 = stem_infos[run[0]]["gx"], stem_infos[run[-1]]["gx"]
        yt_r = geom.y_tab_bottom + 27
        cv2.line(canvas, (int(round(tx0)), int(round(yt_r))), (int(round(tx1)), int(round(yt_r))), THEME.ink_black, 4, cv2.LINE_AA)
        if any(stem_infos[i]["dur"] <= 0.30 for i in run):
            cv2.line(canvas, (int(round(tx0)), int(round(yt_r - 5))), (int(round(tx1)), int(round(yt_r - 5))), THEME.ink_black, 3, cv2.LINE_AA)

    note_meta: List[Dict] = []
    prev_note_xy_by_string: Dict[int, Tuple[float, float, int]] = {}
    last_cue_right_x = -999.0

    for idx, inf in enumerate(stem_infos):
        gx, grp, dur = inf["gx"], inf["grp"], inf["dur"]
        stem_up, stem_x, stem_tip_y = inf["stem_up"], inf["stem_x"], inf["stem_tip_y"]

        led_half = 0.96 * geom.staff_sp
        if inf["min_step"] <= 0:
            sc = 0
            while sc >= inf["min_step"]:
                if sc % 2 == 0:
                    ly = int(round(geom.step_to_y(sc)))
                    cv2.line(canvas, (int(round(gx - led_half)), ly), (int(round(gx + led_half)), ly), THEME.staff_line, 2, cv2.LINE_AA)
                sc -= 2
        if inf["max_step"] >= 12:
            sc = 12
            while sc <= inf["max_step"]:
                ly = int(round(geom.step_to_y(sc)))
                cv2.line(canvas, (int(round(gx - led_half)), ly), (int(round(gx + led_half)), ly), THEME.staff_line, 2, cv2.LINE_AA)
                sc += 2

        if dur < 3.99:
            base_step = inf["min_step"] if stem_up else inf["max_step"]
            cv2.line(canvas, (int(round(stem_x)), int(round(geom.step_to_y(base_step)))), (int(round(stem_x)), int(round(stem_tip_y))), THEME.ink_black, 2, cv2.LINE_AA)
            if idx not in beamed_indices and dur <= 0.55:
                draw_eighth_flag(canvas, stem_x, stem_tip_y, stem_up, 2 if dur <= 0.30 else 1, geom.staff_sp, THEME.ink_black)

        y_tr_top = geom.y_tab_bottom + (16 if dur >= 1.99 else 11)
        y_tr_bot = geom.y_tab_bottom + 27
        if dur < 3.99:
            cv2.line(canvas, (int(round(gx)), int(round(y_tr_top))), (int(round(gx)), int(round(y_tr_bot))), THEME.ink_dark, 2, cv2.LINE_AA)
            if idx not in beamed_indices and dur <= 0.55:
                draw_eighth_flag(canvas, gx, y_tr_bot, False, 2 if dur <= 0.30 else 1, 8.0, THEME.ink_dark)

        sorted_pairs = sorted(zip(grp, inf["steps_accs"]), key=lambda p: p[1][0])
        prev_step = None
        acc_offset_count = 0
        for ev, (step, shown_acc) in sorted_pairs:
            midi = ev.sounding_midi(phrase.tuning)
            sw = get_note_swatch(midi)
            note_name = midi_to_note_name(midi, prefer_flats=prefer_flats)

            nx = gx
            if prev_step is not None and abs(step - prev_step) == 1:
                nx = gx + 1.22 * 0.72 * geom.staff_sp * (1 if stem_up else -1)
            prev_step = step
            ny = geom.step_to_y(step)

            if shown_acc:
                ax = gx - 1.35 * geom.staff_sp - acc_offset_count * 10
                draw_accidental(canvas, shown_acc, ax, ny, geom.staff_sp, THEME.ink_black)
                acc_offset_count += 1

            rx, ry = draw_notehead(
                canvas, nx, ny, geom.staff_sp, fill_bgr=sw.fill_bgr, border_bgr=sw.border_bgr,
                duration_beats=ev.duration_beats, is_harmonic=(ev.technique == "harmonic"),
                is_muted=(ev.fret < 0), active=False, note_label=note_name,
            )

            if abs(ev.duration_beats - 1.5) < 0.05 or abs(ev.duration_beats - 0.75) < 0.05 or abs(ev.duration_beats - 3.0) < 0.05:
                dot_y = ny - (0.3 * geom.staff_sp if step % 2 == 0 else 0.0)
                cv2.circle(canvas, (int(round(nx + 0.98 * geom.staff_sp)), int(round(dot_y))), 3, THEME.ink_black, -1, cv2.LINE_AA)

            ty = geom.string_to_y(ev.string_idx)
            fret_str = "X" if ev.fret < 0 else (f"<{ev.fret}>" if ev.technique == "harmonic" else str(ev.fret))
            draw_pill_badge(
                canvas, (gx, ty), fret_str, fill_bgr=sw.fill_bgr, border_bgr=sw.border_bgr,
                text_bgr=THEME.ink_black, role="mono_bold", font_size=14, pad_x=7, pad_y=2, border_thickness=2, min_width=26, radius=6,
            )

            if ev.technique in ("bend_full", "bend_half"):
                lbl = "full" if ev.technique == "bend_full" else "1/2"
                draw_bend_arrow(canvas, gx + 4, ty, geom.y_tab_top - 14, label=lbl, color_bgr=THEME.ink_black)
            elif ev.technique == "vibrato":
                vx1 = min(geom.x_end_bar - 10, geom.beat_to_x(ev.start_beat + ev.duration_beats) - 8)
                draw_vibrato_wave(canvas, gx + 18, vx1, geom.y_tab_top - 14, amplitude=3.2, period=10.0, color_bgr=THEME.ink_black)
            elif ev.technique in ("slide_up", "slide_down") and ev.target_fret is not None:
                dy = -7 if ev.technique == "slide_up" else 7
                cv2.line(canvas, (int(round(gx + 15)), int(round(ty - dy * 0.4))), (int(round(gx + 28)), int(round(ty + dy))), THEME.ink_black, 3, cv2.LINE_AA)
            elif ev.technique in ("hammer", "pull"):
                prev_info = prev_note_xy_by_string.get(ev.string_idx)
                if prev_info is not None:
                    px0, py0, p_step = prev_info
                    lbl = "H" if ev.technique == "hammer" else "P"
                    draw_slur_arc(canvas, px0 + 6, py0 - 11, gx - 6, ty - 11, above=True, label=lbl, color_bgr=THEME.ink_black, thickness=2)
                    draw_slur_arc(canvas, px0 + 4, geom.step_to_y(p_step) - 12, nx - 4, ny - 12, above=True, label="", color_bgr=THEME.ink_dark, thickness=2)

            if ev.cue:
                tw_c, _ = FONTS.measure_text(ev.cue, role="sans_bold", size=12)
                if (gx - tw_c * 0.5) > (last_cue_right_x + 12):
                    FONTS.draw_text(canvas, ev.cue, (gx, geom.y_tab_bottom + 42), role="sans_bold", size=12, color_bgr=THEME.ink_dark, anchor="tc")
                    last_cue_right_x = gx + tw_c * 0.5

            prev_note_xy_by_string[ev.string_idx] = (gx, ty, step)
            note_meta.append({
                "ev": ev, "nx": nx, "ny": ny, "rx": rx, "ry": ry, "gx": gx, "ty": ty,
            })

    return note_meta


class FretboardGeometry:
    def __init__(self, rect: Tuple[int, int, int, int], fret_min: int = 0, fret_max: int = 19):
        self.rect = rect
        x, y, w, h = rect
        self.x, self.y, self.w, self.h = x, y, w, h
        self.fret_min, self.fret_max = fret_min, fret_max
        self.neck_x0 = x + 105
        self.neck_x1 = x + w - 24
        self.neck_y0 = y + 46
        self.neck_y1 = y + h - 34
        self.neck_w = self.neck_x1 - self.neck_x0
        self.neck_h = self.neck_y1 - self.neck_y0

        nut_w = 42 if fret_min == 0 else 0
        weights = [1.0 / (1.0 + 0.032 * (f - 1)) for f in range(max(1, fret_min), fret_max + 1)]
        tot_w = sum(weights)
        avail_w = self.neck_w - nut_w
        self.fret_left_x: Dict[int, float] = {}
        self.fret_right_x: Dict[int, float] = {}
        cur_fx = float(self.neck_x0)
        if fret_min == 0:
            self.fret_left_x[0] = cur_fx
            cur_fx += nut_w
            self.fret_right_x[0] = cur_fx
        for idx_f, f in enumerate(range(max(1, fret_min), fret_max + 1)):
            fw = (weights[idx_f] / tot_w) * avail_w
            self.fret_left_x[f] = cur_fx
            cur_fx += fw
            self.fret_right_x[f] = cur_fx

        pad_str = 18
        self.pad_str = pad_str
        self.str_span = self.neck_h - 2 * pad_str

    def fret_center_x(self, f: int) -> float:
        fc = max(self.fret_min, min(self.fret_max, f))
        return 0.5 * (self.fret_left_x[fc] + self.fret_right_x[fc])

    def s_to_y(self, s_idx: int) -> float:
        return self.neck_y0 + self.pad_str + (s_idx / 5.0) * self.str_span


def draw_fretboard_static(
    canvas: np.ndarray,
    fg: FretboardGeometry,
    tuning: List[int],
    scale_root_pc: int,
    scale_name: str,
    context_events: Sequence[GuitarNoteEvent],
    prefer_flats: bool = False,
) -> None:
    x, y, w, h = fg.rect
    draw_rounded_rect(canvas, (x, y, w, h), 12, fill_bgr=THEME.card_bg, border_bgr=THEME.border_light, thickness=2)
    r_name = (NOTE_NAMES_FLAT if prefer_flats else NOTE_NAMES_SHARP)[scale_root_pc % 12]
    title = f"FRETBOARD POSITION MAP  •  {r_name} {scale_name} Scale Box  +  Page Note Trail"
    FONTS.draw_text(canvas, title, (x + 20, y + 12), role="sans_bold", size=15, color_bgr=THEME.ink_black, anchor="tl")

    nut_w = 42 if fg.fret_min == 0 else 0
    fretted_x0 = int(round(fg.neck_x0 + nut_w))
    draw_rounded_rect(canvas, (fretted_x0, fg.neck_y0, fg.neck_x1 - fretted_x0, fg.neck_h), 8, fill_bgr=THEME.fretboard_wood, border_bgr=THEME.fretboard_border, thickness=2)

    for f in range(max(1, fg.fret_min), fg.fret_max + 1):
        if f in (3, 5, 7, 9, 12, 15, 17, 19):
            cv2.rectangle(canvas, (int(round(fg.fret_left_x[f])) + 2, fg.neck_y0 + 2), (int(round(fg.fret_right_x[f])) - 2, fg.neck_y1 - 2), THEME.fretboard_wood_alt, -1)

    mid_y = (fg.neck_y0 + fg.neck_y1) / 2.0
    for f in range(max(1, fg.fret_min), fg.fret_max + 1):
        cx_f = int(round(fg.fret_center_x(f)))
        if f in (3, 5, 7, 9, 15, 17, 19):
            cv2.circle(canvas, (cx_f, int(round(mid_y))), 8, THEME.fretboard_inlay, -1, cv2.LINE_AA)
        elif f == 12:
            cv2.circle(canvas, (cx_f, int(round(fg.neck_y0 + fg.neck_h * 0.28))), 8, THEME.fretboard_inlay, -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx_f, int(round(fg.neck_y0 + fg.neck_h * 0.72))), 8, THEME.fretboard_inlay, -1, cv2.LINE_AA)

    if fg.fret_min == 0:
        cv2.rectangle(canvas, (int(round(fg.fret_right_x[0] - 4)), fg.neck_y0 - 2), (int(round(fg.fret_right_x[0] + 4)), fg.neck_y1 + 2), THEME.fretboard_nut, -1)
        FONTS.draw_text(canvas, "0", (fg.fret_center_x(0), fg.neck_y1 + 16), role="mono_bold", size=14, color_bgr=THEME.ink_black, anchor="mc")

    for f in range(max(1, fg.fret_min), fg.fret_max + 1):
        wx = int(round(fg.fret_right_x[f]))
        cv2.line(canvas, (wx, fg.neck_y0), (wx, fg.neck_y1), THEME.fretboard_wire, 2, cv2.LINE_AA)
        is_m = f in (3, 5, 7, 9, 12, 15, 17, 19)
        FONTS.draw_text(canvas, str(f), (fg.fret_center_x(f), fg.neck_y1 + 16), role="mono_bold" if is_m else "mono", size=14 if is_m else 12, color_bgr=THEME.ink_black if is_m else THEME.ink_muted, anchor="mc")

    for s_idx in range(6):
        sy = int(round(fg.s_to_y(s_idx)))
        sw = get_string_swatch(s_idx)
        cv2.line(canvas, (fg.neck_x0, sy), (fg.neck_x1, sy), sw.border_bgr, max(2, int(round(1.5 + s_idx * 0.45))), cv2.LINE_AA)
        s_note = midi_to_note_name(tuning[s_idx], prefer_flats=prefer_flats)
        if s_idx == 0 and s_note == "E":
            s_note = "e"
        draw_pill_badge(canvas, (x + 52, sy), f"{s_idx + 1} {s_note}", fill_bgr=sw.fill_bgr, border_bgr=sw.border_bgr, text_bgr=THEME.ink_black, role="mono_bold", font_size=13, pad_x=8, pad_y=3, min_width=56, radius=7)

    intervals, degs = SCALES[scale_name]
    target_pcs = [(scale_root_pc + iv) % 12 for iv in intervals]
    scale_positions = find_fretboard_positions(target_pcs, tuning, fg.fret_min, fg.fret_max)
    deg_map = {(scale_root_pc + iv) % 12: deg for iv, deg in zip(intervals, degs)}

    drawn = set()
    for s_idx, f, m in scale_positions:
        drawn.add((s_idx, f))
        cx, cy = fg.fret_center_x(f), fg.s_to_y(s_idx)
        sw = get_note_swatch(m)
        is_root = deg_map.get(m % 12) == "R"
        r = 12 if is_root else 10
        cv2.circle(canvas, (int(round(cx)), int(round(cy))), r, sw.fill_bgr if is_root else sw.soft_bgr, -1, cv2.LINE_AA)
        cv2.circle(canvas, (int(round(cx)), int(round(cy))), r, THEME.ink_black if is_root else sw.border_bgr, 2, cv2.LINE_AA)
        FONTS.draw_text(canvas, midi_to_note_name(m, prefer_flats=prefer_flats), (cx, cy), role="sans_bold", size=10, color_bgr=THEME.ink_black, anchor="mc")

    for ev in context_events:
        if (ev.string_idx, ev.fret) in drawn or not (fg.fret_min <= ev.fret <= fg.fret_max):
            continue
        drawn.add((ev.string_idx, ev.fret))
        cx, cy = fg.fret_center_x(ev.fret), fg.s_to_y(ev.string_idx)
        m = ev.sounding_midi(tuning)
        sw = get_note_swatch(m)
        cv2.circle(canvas, (int(round(cx)), int(round(cy))), 10, sw.soft_bgr, -1, cv2.LINE_AA)
        cv2.circle(canvas, (int(round(cx)), int(round(cy))), 10, sw.border_bgr, 2, cv2.LINE_AA)
        FONTS.draw_text(canvas, midi_to_note_name(m, prefer_flats=prefer_flats), (cx, cy), role="sans_bold", size=10, color_bgr=THEME.ink_black, anchor="mc")


def draw_scrubber_static(canvas: np.ndarray, rect: Tuple[int, int, int, int], total_bars: int = 176) -> Tuple[int, int, int]:
    x, y, w, h = rect
    draw_rounded_rect(canvas, (x, y, w, h), 8, fill_bgr=THEME.panel_subtle, border_bgr=THEME.border_light, thickness=1)
    pad_l = 24
    pad_r = 215  # Cleanly reserved on the right for the live MM:SS / MM:SS readout pill
    bar_x0 = x + pad_l
    bar_x1 = x + w - pad_r
    bar_y = y + h // 2 + 6
    bar_w = bar_x1 - bar_x0
    cv2.line(canvas, (bar_x0, bar_y), (bar_x1, bar_y), THEME.border_medium, 5, cv2.LINE_AA)

    sections = [
        (0, "A: Head (M1)"),
        (24, "B: Betts Box (M25)"),
        (56, "C: Dorian Jam (M57)"),
        (96, "D: Twin 3rds (M97)"),
        (128, "E: High Peak (M129)"),
        (156, "F: Finale (M157)"),
        (176, "End (M176)"),
    ]
    for bar_i, lbl in sections:
        bx = int(round(bar_x0 + (bar_i / float(total_bars)) * bar_w))
        cv2.line(canvas, (bx, bar_y - 8), (bx, bar_y + 8), THEME.ink_dark, 2, cv2.LINE_AA)
        anchor = "bl" if bar_i < 170 else "br"
        lx = bx + 4 if bar_i < 170 else bx - 4
        FONTS.draw_text(canvas, lbl, (lx, bar_y - 10), role="sans_bold", size=11, color_bgr=THEME.ink_dark, anchor=anchor)

    # Static container box for the right-hand time readout
    draw_rounded_rect(canvas, (x + w - 196, y + 6, 184, h - 12), 7, fill_bgr=(238, 244, 255), border_bgr=(120, 150, 210), thickness=1)
    return bar_x0, bar_x1, bar_y


# =============================================================================
# PART 5: 176-BAR DICKEY BETTS STYLE SOLO COMPOSER ("SUNBURST & ELIZABETH")
# =============================================================================

def compose_dickey_betts_solo():
    """
    176 bars (704 beats @ 112 BPM = 6m 17s solo + 4-beat count-in + 2.8s sustain = 6m 22s).
    Sections:
      A (M1..24):   Sunburst Morning Head (A Major Pentatonic)
      B (M25..56):  Betts Box & Mixolydian Groove (A Mixolydian)
      C (M57..96):  Elizabeth Twilight Modal Jam (A Dorian, Key Am)
      D (M97..128): Twin Les Paul Harmony Duet (Diatonic 3rds & 6ths, Key A)
      E (M129..156):High-Register Soaring Climax (Frets 12-19, Key A)
      F (M157..176):Out-Chorus Head Reprise & Big Southern Finale (Key A)
    """
    events: List[GuitarNoteEvent] = []
    bar_chords: List[str] = []

    def add_bar(bar_idx: int, chord: str, items: Sequence[tuple]):
        b0 = bar_idx * 4.0
        labeled = False
        for it in items:
            off, dur, s_idx, fret = it[0], it[1], it[2], it[3]
            tech = it[4] if len(it) > 4 else ""
            tfret = it[5] if len(it) > 5 else None
            finger = it[6] if len(it) > 6 else None
            cue = it[7] if len(it) > 7 else ""
            cl = ""
            if not labeled and chord:
                cl = chord
                labeled = True
            events.append(GuitarNoteEvent(
                start_beat=round(b0 + off, 4),
                duration_beats=round(dur, 4),
                string_idx=s_idx,
                fret=fret,
                technique=tech,
                target_fret=tfret,
                finger=finger,
                chord_label=cl,
                cue=cue,
            ))

    # --- SECTION A (Bars 0..23) ---
    bar_chords.extend([
        "A", "D", "A", "E7", "A", "D", "E7", "A",
        "A", "D", "F#m", "E7", "A", "D", "E7", "A",
        "A", "F#m", "D", "E7", "A", "D", "E7", "A",
    ])
    add_bar(0, "A", [
        (0.0, 0.5, 3, 7, "", None, 3),
        (0.5, 0.5, 2, 5, "slide_up", 6, 1, "b3->3 Slide"),
        (1.0, 0.5, 2, 6, "", None, 2),
        (1.5, 0.5, 1, 5, "", None, 1),
        (2.0, 1.0, 1, 7, "bend_full", 9, 3, "Full Bend"),
        (3.0, 0.5, 0, 5, "", None, 1),
        (3.5, 0.5, 1, 5, "", None, 1),
    ])
    add_bar(1, "D", [
        (0.0, 0.5, 2, 7, "", None, 3),
        (0.5, 0.5, 1, 7, "", None, 3),
        (1.0, 1.0, 1, 10, "vibrato", None, 4, "D Sweet 5th"),
        (2.0, 0.5, 1, 7, "", None, 2),
        (2.5, 0.5, 2, 7, "", None, 3),
        (3.0, 1.0, 2, 6, "pull", None, 2),
    ])
    add_bar(2, "A", [
        (0.0, 0.5, 3, 7, "", None, 3),
        (0.5, 0.5, 2, 6, "", None, 2),
        (1.0, 0.5, 1, 5, "", None, 1),
        (1.5, 0.5, 1, 7, "hammer", None, 3),
        (2.0, 0.5, 0, 5, "", None, 1),
        (2.5, 0.5, 0, 9, "slide_up", 12, 4, "Slide 12"),
        (3.0, 1.0, 0, 12, "vibrato", None, 4),
    ])
    add_bar(3, "E7", [
        (0.0, 0.5, 0, 9, "", None, 1),
        (0.5, 0.5, 1, 10, "", None, 2),
        (1.0, 0.5, 1, 9, "vibrato", None, 1),
        (1.5, 0.5, 2, 9, "", None, 2),
        (2.0, 2.0, 2, 9, "vibrato", None, 2, "E7 Hold"),
    ])
    add_bar(4, "A", [
        (0.0, 0.5, 2, 9, "", None, 1),
        (0.5, 0.5, 1, 10, "", None, 2),
        (1.0, 0.5, 1, 12, "bend_full", 14, 3, "Full Bend"),
        (1.5, 0.5, 0, 9, "", None, 1),
        (2.0, 0.5, 0, 12, "", None, 4),
        (2.5, 0.5, 0, 9, "pull", None, 1),
        (3.0, 0.5, 1, 10, "", None, 2),
        (3.5, 0.5, 2, 9, "", None, 1),
    ])
    add_bar(5, "D", [
        (0.0, 0.5, 2, 11, "slide_down", 9, 3, "Slide"),
        (0.5, 0.5, 2, 7, "", None, 1),
        (1.0, 1.5, 1, 10, "vibrato", None, 4),
        (2.5, 0.5, 1, 7, "", None, 1),
        (3.0, 0.25, 0, 9, "", None, 3), (3.25, 0.25, 0, 7, "pull", None, 2),
        (3.5, 0.25, 0, 5, "pull", None, 1), (3.75, 0.25, 1, 7, "", None, 3),
    ])
    add_bar(6, "E7", [
        (0.0, 0.5, 1, 5, "", None, 1),
        (0.5, 0.5, 2, 6, "", None, 2),
        (1.0, 0.5, 2, 4, "slide_up", 6, 1),
        (1.5, 0.5, 3, 7, "", None, 3),
        (2.0, 1.0, 3, 6, "vibrato", None, 2, "G# Guide"),
        (3.0, 0.5, 3, 7, "", None, 3),
        (3.5, 0.5, 2, 6, "", None, 2),
    ])
    add_bar(7, "A", [
        (0.0, 2.0, 2, 2, "vibrato", None, 1, "Resolve A3"),
        (2.5, 0.5, 3, 7, "", None, 3),
        (3.0, 0.5, 2, 6, "", None, 2),
        (3.5, 0.5, 1, 5, "", None, 1),
    ])
    add_bar(8, "A", [
        (0.0, 0.5, 2, 6, "", None, 2, "Country 6ths"), (0.0, 0.5, 0, 5, "", None, 1),
        (0.5, 0.5, 2, 7, "", None, 2), (0.5, 0.5, 0, 7, "", None, 3),
        (1.0, 1.0, 2, 9, "vibrato", None, 2), (1.0, 1.0, 0, 9, "", None, 3),
        (2.0, 0.5, 2, 11, "", None, 3), (2.0, 0.5, 0, 10, "", None, 2),
        (2.5, 0.5, 2, 9, "", None, 2), (2.5, 0.5, 0, 9, "", None, 1),
        (3.0, 1.0, 2, 6, "vibrato", None, 2), (3.0, 1.0, 0, 5, "", None, 1),
    ])
    add_bar(9, "D", [
        (0.0, 0.5, 2, 7, "", None, 2), (0.0, 0.5, 0, 7, "", None, 3),
        (0.5, 0.5, 2, 11, "slide_up", 14, 2), (0.5, 0.5, 0, 10, "", None, 1),
        (1.0, 1.5, 2, 14, "vibrato", None, 2, "High 6th"), (1.0, 1.5, 0, 14, "", None, 3),
        (2.5, 0.5, 1, 12, "", None, 2),
        (3.0, 0.5, 1, 10, "", None, 1),
        (3.5, 0.5, 2, 11, "", None, 2),
    ])
    add_bar(10, "F#m", [
        (0.0, 1.0, 2, 11, "vibrato", None, 2, "F#m Target"),
        (1.0, 0.5, 1, 10, "", None, 1),
        (1.5, 0.5, 1, 12, "hammer", None, 3),
        (2.0, 1.0, 1, 14, "vibrato", None, 4),
        (3.0, 0.5, 0, 12, "", None, 2),
        (3.5, 0.5, 0, 14, "", None, 4),
    ])
    add_bar(11, "E7", [
        (0.0, 1.0, 0, 12, "bend_full", 14, 2, "Full Bend"),
        (1.0, 0.5, 0, 12, "", None, 2),
        (1.5, 0.5, 1, 12, "", None, 2),
        (2.0, 1.5, 1, 9, "vibrato", None, 1),
        (3.5, 0.5, 2, 9, "", None, 1),
    ])
    add_bar(12, "A", [
        (0.0, 0.5, 2, 6, "", None, 2),
        (0.5, 0.5, 1, 5, "", None, 1),
        (1.0, 0.5, 1, 7, "bend_full", 9, 3, "Full Bend"),
        (1.5, 0.5, 1, 7, "", None, 3),
        (2.0, 0.5, 1, 5, "pull", None, 1),
        (2.5, 0.5, 2, 6, "", None, 2),
        (3.0, 1.0, 3, 7, "vibrato", None, 3),
    ])
    add_bar(13, "D", [
        (0.0, 0.25, 3, 7, "", None, 1), (0.25, 0.25, 3, 9, "hammer", None, 3),
        (0.5, 0.5, 2, 7, "", None, 1),
        (1.0, 1.0, 1, 10, "bend_full", 12, 3, "Full Bend"),
        (2.0, 0.5, 0, 10, "", None, 3),
        (2.5, 0.5, 0, 9, "pull", None, 2),
        (3.0, 0.5, 0, 5, "pull", None, 1),
        (3.5, 0.5, 1, 7, "", None, 3),
    ])
    add_bar(14, "E7", [
        (0.0, 0.5, 1, 5, "", None, 1),
        (0.5, 0.5, 2, 7, "bend_half", 8, 3, "1/2 Bend"),
        (1.0, 0.5, 2, 6, "", None, 2),
        (1.5, 0.5, 3, 7, "", None, 3),
        (2.0, 0.25, 3, 9, "", None, 4), (2.25, 0.25, 3, 7, "pull", None, 2),
        (2.5, 0.25, 3, 6, "pull", None, 1), (2.75, 0.25, 4, 7, "", None, 2),
        (3.0, 1.0, 4, 7, "vibrato", None, 2),
    ])
    add_bar(15, "A", [
        (0.0, 2.0, 3, 7, "vibrato", None, 3, "Phrase End"),
        (2.5, 0.5, 2, 6, "", None, 1),
        (3.0, 0.5, 2, 9, "", None, 3),
        (3.5, 0.5, 1, 10, "", None, 4),
    ])
    add_bar(16, "A", [
        (0.0, 1.0, 0, 9, "vibrato", None, 1),
        (1.0, 0.5, 0, 12, "", None, 4),
        (1.5, 0.5, 0, 9, "pull", None, 1),
        (2.0, 0.5, 1, 10, "", None, 2),
        (2.5, 0.5, 1, 12, "hammer", None, 4),
        (3.0, 1.0, 0, 9, "vibrato", None, 1),
    ])
    add_bar(17, "F#m", [
        (0.0, 1.0, 0, 14, "vibrato", None, 3, "F#m High"),
        (1.0, 0.5, 0, 12, "", None, 1),
        (1.5, 0.5, 1, 14, "", None, 3),
        (2.0, 1.0, 1, 12, "bend_full", 14, 2, "Full Bend"),
        (3.0, 1.0, 1, 10, "vibrato", None, 1),
    ])
    add_bar(18, "D", [
        (0.0, 0.5, 1, 10, "", None, 1),
        (0.5, 0.5, 0, 10, "", None, 1),
        (1.0, 0.5, 0, 14, "hammer", None, 4),
        (1.5, 0.5, 0, 10, "pull", None, 1),
        (2.0, 0.5, 1, 12, "", None, 3),
        (2.5, 0.5, 1, 10, "pull", None, 1),
        (3.0, 1.0, 2, 11, "vibrato", None, 2),
    ])
    add_bar(19, "E7", [
        (0.0, 0.5, 2, 9, "", None, 1),
        (0.5, 0.5, 1, 9, "", None, 1),
        (1.0, 1.0, 1, 12, "bend_full", 14, 3, "Bend->C#"),
        (2.0, 0.5, 0, 12, "", None, 4),
        (2.5, 0.5, 1, 12, "", None, 3),
        (3.0, 1.0, 1, 9, "vibrato", None, 1),
    ])
    add_bar(20, "A", [
        (0.0, 0.5, 2, 9, "slide_up", 11, 2),
        (0.5, 0.5, 1, 10, "", None, 1),
        (1.0, 0.5, 0, 9, "", None, 1),
        (1.5, 0.5, 0, 12, "hammer", None, 4),
        (2.0, 1.0, 0, 14, "bend_full", 16, 3, "Full Bend"),
        (3.0, 1.0, 0, 12, "vibrato", None, 1),
    ])
    add_bar(21, "D", [
        (0.0, 0.5, 0, 14, "", None, 3),
        (0.5, 0.5, 0, 17, "hammer", None, 4),
        (1.0, 1.5, 0, 14, "vibrato", None, 1),
        (2.5, 0.5, 1, 15, "", None, 2),
        (3.0, 0.5, 1, 14, "pull", None, 1),
        (3.5, 0.5, 2, 14, "", None, 1),
    ])
    add_bar(22, "E7", [
        (0.0, 0.5, 2, 13, "", None, 2, "E Major 3rd"),
        (0.5, 0.5, 1, 12, "", None, 1),
        (1.0, 0.5, 0, 12, "", None, 1),
        (1.5, 0.5, 0, 16, "", None, 4),
        (2.0, 0.5, 0, 14, "pull", None, 2),
        (2.5, 0.5, 0, 12, "pull", None, 1),
        (3.0, 1.0, 1, 12, "vibrato", None, 2),
    ])
    add_bar(23, "A", [
        (0.0, 3.0, 1, 10, "vibrato", None, 1, "Into Betts Box"),
        (3.0, 0.5, 2, 9, "", None, 1),
        (3.5, 0.5, 2, 11, "", None, 3),
    ])

    # --- SECTION B (Bars 24..55) ---
    secB_cycle = ["A", "G", "D", "A", "A7", "D9", "E7", "A7"]
    for i in range(32):
        bar_chords.append(secB_cycle[i % 8])

    add_bar(24, "A", [
        (0.0, 0.5, 2, 12, "slide_up", 14, 3, "b7->A Slide"),
        (0.5, 0.5, 1, 10, "", None, 1),
        (1.0, 0.5, 2, 12, "", None, 3),
        (1.5, 0.5, 2, 9, "pull", None, 1),
        (2.0, 1.0, 2, 11, "bend_full", 13, 2, "Full Bend"),
        (3.0, 0.5, 1, 10, "", None, 1),
        (3.5, 0.5, 0, 12, "", None, 3),
    ])
    add_bar(25, "G", [
        (0.0, 0.5, 0, 10, "", None, 1, "Mixolydian b7"),
        (0.5, 0.5, 1, 12, "", None, 3),
        (1.0, 1.0, 1, 8, "vibrato", None, 1, "G4 Sweet"),
        (2.0, 0.5, 2, 7, "", None, 1),
        (2.5, 0.5, 2, 9, "hammer", None, 3),
        (3.0, 1.0, 2, 7, "vibrato", None, 1),
    ])
    add_bar(26, "D", [
        (0.0, 0.5, 3, 7, "", None, 1),
        (0.5, 0.5, 2, 7, "", None, 1),
        (1.0, 0.5, 1, 7, "", None, 1),
        (1.5, 0.5, 1, 10, "hammer", None, 4),
        (2.0, 1.0, 1, 8, "bend_half", 9, 2, "1/2 Bend"),
        (3.0, 1.0, 2, 7, "vibrato", None, 1),
    ])
    add_bar(27, "A", [
        (0.0, 0.5, 2, 5, "slide_up", 6, 1),
        (0.5, 0.5, 1, 5, "", None, 1),
        (1.0, 0.5, 0, 5, "", None, 1),
        (1.5, 0.5, 1, 8, "", None, 4),
        (2.0, 2.0, 3, 7, "vibrato", None, 3),
    ])
    add_bar(28, "A7", [
        (0.0, 0.5, 1, 10, "bend_full", 12, 3, "Oblique Bend"), (0.0, 0.5, 0, 12, "", None, 4),
        (0.5, 0.5, 1, 10, "", None, 3), (0.5, 0.5, 0, 12, "", None, 4),
        (1.0, 1.0, 1, 8, "vibrato", None, 1),
        (2.0, 0.5, 2, 9, "", None, 2),
        (2.5, 0.5, 2, 12, "hammer", None, 4),
        (3.0, 0.5, 1, 10, "", None, 2),
        (3.5, 0.5, 0, 9, "", None, 1),
    ])
    add_bar(29, "D9", [
        (0.0, 0.5, 0, 10, "", None, 2, "D9 Tone"),
        (0.5, 0.5, 0, 8, "pull", None, 1),
        (1.0, 1.0, 1, 10, "vibrato", None, 3),
        (2.0, 0.25, 0, 10, "", None, 3), (2.25, 0.25, 0, 8, "pull", None, 1),
        (2.5, 0.25, 1, 10, "", None, 3), (2.75, 0.25, 1, 7, "pull", None, 1),
        (3.0, 1.0, 2, 7, "vibrato", None, 1),
    ])
    add_bar(30, "E7", [
        (0.0, 0.5, 2, 9, "", None, 1),
        (0.5, 0.5, 1, 9, "", None, 1),
        (1.0, 0.5, 0, 10, "", None, 2),
        (1.5, 0.5, 0, 12, "hammer", None, 4),
        (2.0, 1.0, 0, 15, "bend_full", 17, 3, "Full Bend"),
        (3.0, 1.0, 0, 12, "vibrato", None, 1),
    ])
    add_bar(31, "A7", [
        (0.0, 0.5, 0, 15, "", None, 4),
        (0.5, 0.5, 0, 12, "pull", None, 1),
        (1.0, 0.5, 1, 13, "slide_up", 14, 2, "b3->3 Slide"),
        (1.5, 0.5, 0, 12, "", None, 1),
        (2.0, 2.0, 1, 10, "vibrato", None, 1),
    ])
    add_bar(32, "A", [
        (0.0, 0.5, 3, 5, "slide_up", 7, 1),
        (0.5, 0.5, 2, 6, "", None, 2),
        (1.0, 0.25, 1, 5, "", None, 1), (1.25, 0.25, 1, 7, "hammer", None, 3),
        (1.5, 0.25, 1, 5, "pull", None, 1), (1.75, 0.25, 2, 6, "", None, 2),
        (2.0, 0.5, 3, 7, "", None, 3),
        (2.5, 0.5, 3, 5, "pull", None, 1),
        (3.0, 1.0, 4, 7, "vibrato", None, 3),
    ])
    add_bar(33, "G", [
        (0.0, 0.5, 4, 5, "", None, 1),
        (0.5, 0.5, 3, 5, "", None, 1),
        (1.0, 0.5, 2, 7, "", None, 3),
        (1.5, 0.5, 1, 8, "", None, 4),
        (2.0, 1.0, 1, 8, "bend_full", 10, 3, "G->A Bend"),
        (3.0, 0.5, 0, 7, "", None, 2),
        (3.5, 0.5, 0, 5, "pull", None, 1),
    ])
    add_bar(34, "D", [
        (0.0, 0.5, 1, 7, "", None, 3),
        (0.5, 0.5, 1, 5, "pull", None, 1),
        (1.0, 0.5, 2, 7, "bend_full", 9, 3, "Full Bend"),
        (1.5, 0.5, 2, 5, "", None, 1),
        (2.0, 0.5, 3, 7, "", None, 3),
        (2.5, 0.5, 3, 4, "pull", None, 1),
        (3.0, 1.0, 4, 5, "vibrato", None, 2, "D3 Root"),
    ])
    add_bar(35, "A", [
        (0.0, 0.5, 4, 7, "", None, 3),
        (0.5, 0.5, 3, 5, "", None, 1),
        (1.0, 0.5, 3, 7, "hammer", None, 3),
        (1.5, 0.5, 2, 6, "", None, 2),
        (2.0, 2.0, 3, 7, "vibrato", None, 3),
    ])
    add_bar(36, "A7", [
        (0.0, 0.25, 1, 10, "", None, 1, "Betts Flurry"), (0.25, 0.25, 1, 12, "hammer", None, 3),
        (0.5, 0.25, 1, 10, "pull", None, 1), (0.75, 0.25, 2, 12, "", None, 3),
        (1.0, 0.25, 2, 9, "", None, 1), (1.25, 0.25, 2, 11, "hammer", None, 3),
        (1.5, 0.25, 2, 9, "pull", None, 1), (1.75, 0.25, 3, 11, "", None, 3),
        (2.0, 1.0, 3, 10, "slide_up", 11, 2),
        (3.0, 1.0, 2, 9, "vibrato", None, 1),
    ])
    add_bar(37, "D9", [
        (0.0, 0.5, 1, 10, "", None, 1),
        (0.5, 0.5, 0, 10, "", None, 1),
        (1.0, 0.5, 0, 12, "bend_full", 14, 3, "Full Bend"),
        (1.5, 0.5, 0, 10, "", None, 1),
        (2.0, 0.5, 1, 10, "", None, 1),
        (2.5, 0.5, 1, 12, "hammer", None, 3),
        (3.0, 1.0, 1, 10, "vibrato", None, 1),
    ])
    add_bar(38, "E7", [
        (0.0, 0.5, 1, 12, "", None, 3),
        (0.5, 0.5, 0, 12, "", None, 3),
        (1.0, 0.5, 0, 15, "hammer", None, 4),
        (1.5, 0.5, 0, 14, "", None, 3),
        (2.0, 1.0, 0, 12, "vibrato", None, 1),
        (3.0, 0.5, 1, 12, "", None, 2),
        (3.5, 0.5, 1, 10, "pull", None, 1),
    ])
    add_bar(39, "A7", [
        (0.0, 0.5, 2, 12, "", None, 3),
        (0.5, 0.5, 2, 9, "pull", None, 1),
        (1.0, 1.5, 3, 11, "vibrato", None, 2),
        (2.5, 0.5, 2, 9, "", None, 1),
        (3.0, 0.5, 1, 10, "", None, 2),
        (3.5, 0.5, 0, 9, "", None, 1),
    ])
    for rep in range(2):
        base_b = 40 + rep * 8
        shift = 2 if rep == 1 else 0
        add_bar(base_b + 0, "A", [
            (0.0, 0.25, 2, 9, "", None, 1), (0.25, 0.25, 2, 11, "hammer", None, 3),
            (0.5, 0.25, 1, 10, "", None, 2), (0.75, 0.25, 1, 12, "hammer", None, 4),
            (1.0, 0.5, 0, 9 + shift, "", None, 1), (1.5, 0.5, 0, 12 + shift, "hammer", None, 4),
            (2.0, 1.0, 0, 14, "bend_full", 16, 3, "Soar Bend"),
            (3.0, 1.0, 0, 12, "vibrato", None, 1),
        ])
        add_bar(base_b + 1, "G", [
            (0.0, 0.5, 0, 15, "", None, 4), (0.5, 0.5, 0, 12, "pull", None, 1),
            (1.0, 0.5, 1, 15, "", None, 4), (1.5, 0.5, 1, 12, "pull", None, 1),
            (2.0, 1.5, 2, 12, "vibrato", None, 2), (3.5, 0.5, 2, 14, "", None, 4),
        ])
        add_bar(base_b + 2, "D", [
            (0.0, 0.5, 1, 15, "", None, 3), (0.5, 0.5, 1, 14, "pull", None, 2),
            (1.0, 0.5, 1, 12, "pull", None, 1), (1.5, 0.5, 2, 14, "", None, 3),
            (2.0, 1.0, 2, 11, "vibrato", None, 1), (3.0, 0.5, 3, 12, "", None, 2), (3.5, 0.5, 3, 14, "hammer", None, 4),
        ])
        add_bar(base_b + 3, "A", [
            (0.0, 0.5, 2, 12, "slide_up", 14, 3), (0.5, 0.5, 1, 14, "", None, 3),
            (1.0, 2.0, 0, 12, "vibrato", None, 1), (3.0, 0.5, 1, 12, "", None, 2), (3.5, 0.5, 1, 10, "pull", None, 1),
        ])
        add_bar(base_b + 4, "A7", [
            (0.0, 0.5, 1, 10, "", None, 1), (0.5, 0.5, 1, 13, "slide_up", 14, 3),
            (1.0, 0.5, 0, 12, "", None, 1), (1.5, 0.5, 0, 15, "hammer", None, 4),
            (2.0, 0.25, 0, 17, "", None, 4), (2.25, 0.25, 0, 15, "pull", None, 2),
            (2.5, 0.25, 0, 14, "pull", None, 1), (2.75, 0.25, 0, 12, "pull", None, 1),
            (3.0, 1.0, 1, 14, "vibrato", None, 3),
        ])
        add_bar(base_b + 5, "D9", [
            (0.0, 0.5, 1, 15, "", None, 4), (0.5, 0.5, 0, 14, "", None, 2),
            (1.0, 1.0, 0, 17, "bend_full", 19, 3, "Peak Bend"),
            (2.0, 0.5, 0, 15, "", None, 2), (2.5, 0.5, 0, 14, "pull", None, 1),
            (3.0, 1.0, 1, 15, "vibrato", None, 2),
        ])
        add_bar(base_b + 6, "E7", [
            (0.0, 0.5, 1, 12, "", None, 1), (0.5, 0.5, 0, 12, "", None, 1),
            (1.0, 0.5, 0, 16, "hammer", None, 4), (1.5, 0.5, 0, 14, "pull", None, 2),
            (2.0, 1.5, 0, 12, "vibrato", None, 1), (3.5, 0.5, 1, 12, "", None, 1),
        ])
        add_bar(base_b + 7, "A7", [
            (0.0, 1.0, 1, 10, "vibrato", None, 1),
            (1.0, 0.5, 2, 12, "", None, 3), (1.5, 0.5, 2, 9, "pull", None, 1),
            (2.0, 2.0, 3, 7, "vibrato", None, 1, "Into Dorian" if rep == 1 else ""),
        ])

    # --- SECTION C (Bars 56..95): Elizabeth Twilight (A Dorian, Key Am) ---
    secC_cycle = ["Am7", "D9", "Am7", "D9", "Bm7", "Cmaj7", "Bm7", "E7#9"]
    for i in range(40):
        bar_chords.append(secC_cycle[i % 8])

    add_bar(56, "Am7", [
        (0.0, 1.5, 3, 7, "vibrato", None, 2, "Dorian Theme"),
        (1.5, 0.5, 2, 5, "", None, 1),
        (2.0, 0.5, 2, 7, "hammer", None, 3),
        (2.5, 0.5, 2, 9, "", None, 4),
        (3.0, 1.0, 1, 7, "vibrato", None, 2, "Dorian 6th"),
    ])
    add_bar(57, "D9", [
        (0.0, 1.5, 1, 7, "vibrato", None, 2),
        (1.5, 0.5, 1, 8, "hammer", None, 3),
        (2.0, 0.5, 1, 7, "pull", None, 2),
        (2.5, 0.5, 2, 9, "", None, 4),
        (3.0, 1.0, 2, 7, "vibrato", None, 2),
    ])
    add_bar(58, "Am7", [
        (0.0, 0.5, 3, 7, "", None, 2), (0.5, 0.5, 2, 5, "", None, 1),
        (1.0, 1.0, 2, 9, "vibrato", None, 4),
        (2.0, 0.5, 1, 8, "", None, 3), (2.5, 0.5, 1, 7, "pull", None, 2),
        (3.0, 1.0, 1, 5, "vibrato", None, 1),
    ])
    add_bar(59, "D9", [
        (0.0, 1.0, 2, 7, "bend_full", 9, 3, "Sweet Bend"),
        (1.0, 0.5, 1, 7, "", None, 2), (1.5, 0.5, 0, 5, "", None, 1),
        (2.0, 2.0, 0, 7, "vibrato", None, 3, "B4 Ring"),
    ])
    add_bar(60, "Bm7", [
        (0.0, 1.0, 0, 7, "", None, 1),
        (1.0, 0.5, 0, 10, "", None, 4), (1.5, 0.5, 0, 7, "pull", None, 1),
        (2.0, 1.0, 1, 7, "vibrato", None, 1), (3.0, 1.0, 1, 10, "vibrato", None, 4),
    ])
    add_bar(61, "Cmaj7", [
        (0.0, 1.0, 0, 8, "vibrato", None, 2, "C5 Glow"),
        (1.0, 0.5, 0, 7, "", None, 1), (1.5, 0.5, 1, 8, "", None, 2),
        (2.0, 1.5, 1, 5, "vibrato", None, 1), (3.5, 0.5, 2, 7, "", None, 3),
    ])
    add_bar(62, "Bm7", [
        (0.0, 0.5, 1, 7, "", None, 2), (0.5, 0.5, 0, 7, "", None, 2),
        (1.0, 1.0, 0, 10, "bend_full", 12, 3, "Full Bend"),
        (2.0, 1.0, 0, 10, "vibrato", None, 3),
        (3.0, 0.5, 0, 8, "", None, 2), (3.5, 0.5, 0, 7, "pull", None, 1),
    ])
    add_bar(63, "E7#9", [
        (0.0, 1.5, 1, 8, "vibrato", None, 2, "#9 Bite!"),
        (1.5, 0.5, 1, 5, "pull", None, 1),
        (2.0, 1.0, 2, 7, "bend_half", 8, 3, "1/2 Bend"),
        (3.0, 1.0, 2, 5, "vibrato", None, 1),
    ])
    add_bar(64, "Am7", [
        (0.0, 0.5, 3, 10, "", None, 1), (0.5, 0.5, 2, 9, "", None, 1),
        (1.0, 0.5, 1, 10, "", None, 2), (1.5, 0.5, 0, 8, "", None, 1),
        (2.0, 1.5, 0, 12, "vibrato", None, 4), (3.5, 0.5, 0, 10, "", None, 2),
    ])
    add_bar(65, "D9", [
        (0.0, 0.5, 0, 14, "vibrato", None, 4, "F#5!"), (0.5, 0.5, 0, 12, "pull", None, 2),
        (1.0, 0.5, 1, 13, "", None, 3), (1.5, 0.5, 1, 10, "pull", None, 1),
        (2.0, 1.5, 2, 11, "vibrato", None, 2), (3.5, 0.5, 2, 12, "", None, 3),
    ])
    add_bar(66, "Am7", [
        (0.0, 0.5, 2, 14, "", None, 4), (0.5, 0.5, 1, 13, "", None, 3),
        (1.0, 0.5, 1, 12, "pull", None, 2), (1.5, 0.5, 1, 10, "pull", None, 1),
        (2.0, 1.0, 2, 12, "bend_full", 14, 3, "Full Bend"), (3.0, 1.0, 2, 9, "vibrato", None, 1),
    ])
    add_bar(67, "D9", [
        (0.0, 0.5, 2, 11, "", None, 2), (0.5, 0.5, 1, 10, "", None, 1),
        (1.0, 0.5, 1, 12, "hammer", None, 2), (1.5, 0.5, 1, 15, "", None, 4),
        (2.0, 1.0, 0, 14, "vibrato", None, 3), (3.0, 1.0, 0, 12, "vibrato", None, 1),
    ])
    add_bar(68, "Bm7", [
        (0.0, 0.5, 0, 14, "", None, 3), (0.5, 0.5, 0, 10, "pull", None, 1),
        (1.0, 1.0, 1, 12, "vibrato", None, 2),
        (2.0, 0.5, 1, 15, "", None, 4), (2.5, 0.5, 1, 12, "pull", None, 1),
        (3.0, 1.0, 2, 11, "vibrato", None, 1),
    ])
    add_bar(69, "Cmaj7", [
        (0.0, 0.5, 2, 12, "", None, 2), (0.5, 0.5, 1, 12, "", None, 2),
        (1.0, 0.5, 0, 12, "", None, 2), (1.5, 0.5, 0, 15, "hammer", None, 4),
        (2.0, 1.5, 0, 14, "vibrato", None, 3, "Maj7 Glow"), (3.5, 0.5, 0, 12, "", None, 1),
    ])
    add_bar(70, "Bm7", [
        (0.0, 0.5, 0, 10, "", None, 1), (0.5, 0.5, 1, 12, "", None, 3),
        (1.0, 0.5, 1, 10, "pull", None, 1), (1.5, 0.5, 2, 11, "", None, 2),
        (2.0, 1.0, 2, 9, "vibrato", None, 1),
        (3.0, 0.5, 3, 9, "", None, 1), (3.5, 0.5, 3, 12, "hammer", None, 4),
    ])
    add_bar(71, "E7#9", [
        (0.0, 1.0, 2, 12, "bend_half", 13, 3, "Blue Note"),
        (1.0, 0.5, 2, 11, "", None, 2), (1.5, 0.5, 2, 9, "pull", None, 1),
        (2.0, 2.0, 3, 9, "vibrato", None, 1),
    ])
    for blk in range(2):
        bb = 72 + blk * 8
        add_bar(bb + 0, "Am7", [
            (0.0, 0.25, 3, 7, "", None, 1), (0.25, 0.25, 3, 9, "hammer", None, 3),
            (0.5, 0.25, 3, 10, "hammer", None, 4), (0.75, 0.25, 2, 7, "", None, 1),
            (1.0, 0.5, 2, 9, "", None, 3), (1.5, 0.5, 1, 8, "", None, 2),
            (2.0, 1.0, 1, 10, "vibrato", None, 4), (3.0, 1.0, 0, 8, "vibrato", None, 2),
        ])
        add_bar(bb + 1, "D9", [
            (0.0, 0.5, 0, 10, "", None, 3), (0.5, 0.5, 0, 12, "hammer", None, 4),
            (1.0, 1.0, 0, 14, "bend_full", 16, 3, "D9 Cry"),
            (2.0, 0.5, 0, 12, "", None, 2), (2.5, 0.5, 1, 13, "", None, 3),
            (3.0, 1.0, 1, 10, "vibrato", None, 1),
        ])
        add_bar(bb + 2, "Am7", [
            (0.0, 0.5, 2, 9, "", None, 2), (0.0, 0.5, 1, 8, "", None, 1, "Dorian 3rds"),
            (0.5, 0.5, 2, 11, "", None, 2), (0.5, 0.5, 1, 10, "", None, 1),
            (1.0, 0.5, 2, 12, "", None, 2), (1.0, 0.5, 1, 12, "", None, 3),
            (1.5, 0.5, 2, 14, "", None, 3), (1.5, 0.5, 1, 13, "", None, 2),
            (2.0, 2.0, 2, 12, "vibrato", None, 2), (2.0, 2.0, 1, 12, "", None, 3),
        ])
        add_bar(bb + 3, "D9", [
            (0.0, 0.5, 2, 11, "", None, 2), (0.0, 0.5, 1, 10, "", None, 1),
            (0.5, 0.5, 2, 7, "", None, 1), (0.5, 0.5, 1, 7, "", None, 1),
            (1.0, 1.5, 2, 5, "vibrato", None, 1), (1.0, 1.5, 1, 5, "", None, 1),
            (2.5, 0.5, 2, 7, "", None, 2), (3.0, 0.5, 2, 9, "", None, 3), (3.5, 0.5, 1, 7, "", None, 1),
        ])
        add_bar(bb + 4, "Bm7", [
            (0.0, 0.5, 1, 12, "", None, 3), (0.5, 0.5, 0, 10, "", None, 1),
            (1.0, 0.5, 0, 14, "hammer", None, 4), (1.5, 0.5, 0, 12, "pull", None, 2),
            (2.0, 0.25, 0, 14, "", None, 4), (2.25, 0.25, 0, 12, "pull", None, 2),
            (2.5, 0.25, 0, 10, "pull", None, 1), (2.75, 0.25, 1, 12, "", None, 3),
            (3.0, 1.0, 1, 10, "vibrato", None, 1),
        ])
        add_bar(bb + 5, "Cmaj7", [
            (0.0, 0.5, 1, 12, "", None, 2), (0.5, 0.5, 1, 13, "hammer", None, 3),
            (1.0, 1.0, 0, 12, "bend_half", 13, 1, "1/2 Bend"),
            (2.0, 0.5, 0, 15, "", None, 4), (2.5, 0.5, 0, 14, "pull", None, 3),
            (3.0, 1.0, 0, 12, "vibrato", None, 1),
        ])
        add_bar(bb + 6, "Bm7", [
            (0.0, 0.5, 0, 10, "", None, 1), (0.5, 0.5, 1, 12, "", None, 3),
            (1.0, 1.0, 1, 15, "bend_full", 17, 3, "Full Bend"),
            (2.0, 0.5, 0, 14, "", None, 2), (2.5, 0.5, 0, 12, "pull", None, 1),
            (3.0, 1.0, 1, 12, "vibrato", None, 2),
        ])
        add_bar(bb + 7, "E7#9", [
            (0.0, 1.0, 0, 15, "bend_full", 17, 3, "E7#9 Scream" if blk == 1 else "Tension"),
            (1.0, 0.25, 0, 15, "", None, 4), (1.25, 0.25, 0, 12, "pull", None, 1),
            (1.5, 0.25, 1, 15, "", None, 4), (1.75, 0.25, 1, 12, "pull", None, 1),
            (2.0, 0.5, 2, 14, "", None, 3), (2.5, 0.5, 2, 12, "pull", None, 1),
            (3.0, 1.0, 2, 13, "vibrato", None, 2, "G# Pivot!"),
        ])
    add_bar(88, "Am7", [
        (0.0, 0.5, 1, 13, "", None, 2), (0.5, 0.5, 0, 12, "", None, 1),
        (1.0, 0.5, 0, 15, "hammer", None, 4), (1.5, 0.5, 0, 17, "", None, 4),
        (2.0, 2.0, 0, 17, "vibrato", None, 4, "High A5!"),
    ])
    add_bar(89, "D9", [
        (0.0, 1.0, 0, 17, "bend_full", 19, 3, "High Bend"),
        (1.0, 0.5, 0, 15, "", None, 2), (1.5, 0.5, 0, 14, "pull", None, 1),
        (2.0, 0.5, 1, 15, "", None, 2), (2.5, 0.5, 1, 13, "pull", None, 1),
        (3.0, 1.0, 2, 14, "vibrato", None, 2),
    ])
    add_bar(90, "Am7", [
        (0.0, 0.25, 0, 17, "", None, 4), (0.25, 0.25, 0, 15, "pull", None, 2),
        (0.5, 0.25, 0, 14, "pull", None, 1), (0.75, 0.25, 0, 12, "pull", None, 1),
        (1.0, 0.25, 1, 15, "", None, 4), (1.25, 0.25, 1, 13, "pull", None, 2),
        (1.5, 0.25, 1, 12, "pull", None, 1), (1.75, 0.25, 1, 10, "pull", None, 1),
        (2.0, 1.0, 2, 12, "vibrato", None, 3), (3.0, 1.0, 2, 9, "vibrato", None, 1),
    ])
    add_bar(91, "D9", [
        (0.0, 0.5, 2, 11, "", None, 2), (0.5, 0.5, 1, 10, "", None, 1),
        (1.0, 1.5, 1, 15, "bend_full", 17, 3, "Full Bend"),
        (2.5, 0.5, 0, 14, "", None, 2), (3.0, 1.0, 0, 12, "vibrato", None, 1),
    ])
    add_bar(92, "Bm7", [
        (0.0, 1.0, 1, 12, "vibrato", None, 2), (1.0, 0.5, 0, 10, "", None, 1),
        (1.5, 0.5, 0, 14, "hammer", None, 4), (2.0, 1.0, 0, 12, "vibrato", None, 2), (3.0, 1.0, 1, 12, "", None, 2),
    ])
    add_bar(93, "Cmaj7", [
        (0.0, 1.0, 0, 15, "vibrato", None, 4), (1.0, 0.5, 0, 12, "", None, 1),
        (1.5, 0.5, 1, 13, "", None, 2), (2.0, 1.5, 1, 12, "vibrato", None, 1), (3.5, 0.5, 1, 10, "", None, 1),
    ])
    add_bar(94, "Bm7", [
        (0.0, 0.5, 2, 11, "", None, 2), (0.5, 0.5, 1, 10, "", None, 1),
        (1.0, 0.5, 1, 12, "hammer", None, 3), (1.5, 0.5, 0, 10, "", None, 1),
        (2.0, 1.0, 0, 14, "vibrato", None, 3), (3.0, 1.0, 0, 12, "", None, 1),
    ])
    add_bar(95, "E7#9", [
        (0.0, 1.5, 1, 12, "bend_full", 14, 2, "Into Twin 3rds!"),
        (1.5, 0.5, 1, 12, "", None, 2), (2.0, 1.0, 2, 13, "vibrato", None, 3),
        (3.0, 0.5, 2, 9, "", None, 1), (3.5, 0.5, 2, 11, "", None, 3),
    ])

    # --- SECTION D (Bars 96..127): Twin Les Paul Harmony Duet ---
    secD_cycle = ["A", "F#m", "D", "E7", "A", "D", "Bm7", "E7"]
    for i in range(32):
        bar_chords.append(secD_cycle[i % 8])

    add_bar(96, "A", [
        (0.0, 0.5, 2, 6, "", None, 2, "Twin 3rds"), (0.0, 0.5, 1, 5, "", None, 1),
        (0.5, 0.5, 2, 7, "", None, 2), (0.5, 0.5, 1, 7, "", None, 3),
        (1.0, 1.0, 2, 9, "vibrato", None, 2), (1.0, 1.0, 1, 9, "", None, 3),
        (2.0, 0.5, 2, 11, "", None, 2), (2.0, 0.5, 1, 10, "", None, 1),
        (2.5, 0.5, 2, 9, "", None, 1), (2.5, 0.5, 1, 9, "", None, 2),
        (3.0, 1.0, 2, 7, "vibrato", None, 2), (3.0, 1.0, 1, 7, "", None, 3),
    ])
    add_bar(97, "F#m", [
        (0.0, 1.0, 2, 6, "vibrato", None, 2), (0.0, 1.0, 1, 5, "", None, 1),
        (1.0, 0.5, 2, 7, "", None, 2), (1.0, 0.5, 1, 7, "", None, 3),
        (1.5, 0.5, 2, 9, "", None, 2), (1.5, 0.5, 1, 9, "", None, 3),
        (2.0, 1.5, 2, 11, "vibrato", None, 2), (2.0, 1.5, 1, 10, "", None, 1),
        (3.5, 0.5, 2, 9, "", None, 1), (3.5, 0.5, 1, 9, "", None, 2),
    ])
    add_bar(98, "D", [
        (0.0, 0.5, 2, 11, "", None, 2), (0.0, 0.5, 1, 10, "", None, 1),
        (0.5, 0.5, 2, 13, "", None, 2), (0.5, 0.5, 1, 12, "", None, 1),
        (1.0, 1.5, 2, 14, "vibrato", None, 2, "Twin Peak"), (1.0, 1.5, 1, 14, "", None, 3),
        (2.5, 0.5, 2, 13, "", None, 2), (2.5, 0.5, 1, 12, "", None, 1),
        (3.0, 1.0, 2, 11, "vibrato", None, 2), (3.0, 1.0, 1, 10, "", None, 1),
    ])
    add_bar(99, "E7", [
        (0.0, 0.5, 2, 9, "", None, 1), (0.0, 0.5, 1, 9, "", None, 2),
        (0.5, 0.5, 2, 7, "", None, 1), (0.5, 0.5, 1, 7, "", None, 2),
        (1.0, 2.0, 2, 9, "vibrato", None, 1, "Twin E7 Hold"), (1.0, 2.0, 1, 9, "", None, 2),
        (3.0, 0.5, 2, 7, "", None, 1), (3.0, 0.5, 1, 7, "", None, 2),
        (3.5, 0.5, 2, 6, "", None, 2), (3.5, 0.5, 1, 5, "", None, 1),
    ])
    add_bar(100, "A", [
        (0.0, 0.5, 1, 5, "", None, 2, "Upper 3rds"), (0.0, 0.5, 0, 4, "", None, 1),
        (0.5, 0.5, 1, 7, "", None, 3), (0.5, 0.5, 0, 5, "", None, 1),
        (1.0, 1.0, 1, 10, "vibrato", None, 2), (1.0, 1.0, 0, 9, "", None, 1),
        (2.0, 0.5, 1, 12, "", None, 3), (2.0, 0.5, 0, 10, "", None, 1),
        (2.5, 0.5, 1, 10, "", None, 2), (2.5, 0.5, 0, 9, "", None, 1),
        (3.0, 1.0, 1, 7, "vibrato", None, 3), (3.0, 1.0, 0, 5, "", None, 1),
    ])
    add_bar(101, "D", [
        (0.0, 0.5, 1, 12, "", None, 3), (0.0, 0.5, 0, 10, "", None, 1),
        (0.5, 0.5, 1, 14, "", None, 3), (0.5, 0.5, 0, 12, "", None, 1),
        (1.0, 1.5, 1, 15, "vibrato", None, 2, "D Harmony"), (1.0, 1.5, 0, 14, "", None, 1),
        (2.5, 0.5, 1, 14, "", None, 3), (2.5, 0.5, 0, 12, "", None, 1),
        (3.0, 1.0, 1, 12, "vibrato", None, 3), (3.0, 1.0, 0, 10, "", None, 1),
    ])
    add_bar(102, "Bm7", [
        (0.0, 0.5, 1, 12, "", None, 3), (0.0, 0.5, 0, 10, "", None, 1),
        (0.5, 0.5, 1, 10, "", None, 2), (0.5, 0.5, 0, 9, "", None, 1),
        (1.0, 1.0, 1, 7, "vibrato", None, 3), (1.0, 1.0, 0, 5, "", None, 1),
        (2.0, 0.5, 1, 9, "", None, 3), (2.0, 0.5, 0, 7, "", None, 1),
        (2.5, 0.5, 1, 10, "", None, 2), (2.5, 0.5, 0, 9, "", None, 1),
        (3.0, 1.0, 1, 12, "vibrato", None, 3), (3.0, 1.0, 0, 10, "", None, 1),
    ])
    add_bar(103, "E7", [
        (0.0, 1.0, 1, 9, "vibrato", None, 3), (0.0, 1.0, 0, 7, "", None, 1),
        (1.0, 0.5, 1, 12, "", None, 3), (1.0, 0.5, 0, 10, "", None, 1),
        (1.5, 0.5, 1, 14, "", None, 3), (1.5, 0.5, 0, 12, "", None, 1),
        (2.0, 2.0, 1, 10, "vibrato", None, 2, "Resolve!"), (2.0, 2.0, 0, 9, "", None, 1),
    ])
    for rep in range(3):
        bb = 104 + rep * 8
        add_bar(bb + 0, "A", [
            (0.0, 0.5, 2, 14, "", None, 2, "Twin Call"), (0.0, 0.5, 1, 14, "", None, 3),
            (0.5, 0.5, 2, 13, "", None, 2), (0.5, 0.5, 1, 12, "", None, 1),
            (1.0, 0.5, 2, 11, "", None, 2), (1.0, 0.5, 1, 10, "", None, 1),
            (1.5, 0.5, 2, 9, "", None, 1), (1.5, 0.5, 1, 9, "", None, 2),
            (2.0, 2.0, 2, 6, "vibrato", None, 2), (2.0, 2.0, 1, 5, "", None, 1),
        ])
        add_bar(bb + 1, "F#m", [
            (0.0, 0.5, 2, 6, "", None, 2), (0.0, 0.5, 0, 5, "", None, 1, "6ths!"),
            (0.5, 0.5, 2, 7, "", None, 2), (0.5, 0.5, 0, 7, "", None, 3),
            (1.0, 0.5, 2, 9, "", None, 2), (1.0, 0.5, 0, 9, "", None, 3),
            (1.5, 0.5, 2, 11, "", None, 2), (1.5, 0.5, 0, 10, "", None, 1),
            (2.0, 2.0, 2, 11, "vibrato", None, 2), (2.0, 2.0, 0, 10, "", None, 1),
        ])
        add_bar(bb + 2, "D", [
            (0.0, 0.5, 2, 13, "", None, 2), (0.0, 0.5, 0, 12, "", None, 1),
            (0.5, 0.5, 2, 14, "", None, 2), (0.5, 0.5, 0, 14, "", None, 3),
            (1.0, 1.0, 1, 15, "vibrato", None, 2), (1.0, 1.0, 0, 14, "", None, 1),
            (2.0, 0.5, 1, 14, "", None, 3), (2.0, 0.5, 0, 12, "", None, 1),
            (2.5, 0.5, 1, 12, "", None, 3), (2.5, 0.5, 0, 10, "", None, 1),
            (3.0, 1.0, 1, 10, "vibrato", None, 2), (3.0, 1.0, 0, 9, "", None, 1),
        ])
        add_bar(bb + 3, "E7", [
            (0.0, 0.5, 1, 9, "", None, 3), (0.0, 0.5, 0, 7, "", None, 1),
            (0.5, 0.5, 1, 10, "", None, 2), (0.5, 0.5, 0, 9, "", None, 1),
            (1.0, 0.5, 1, 12, "", None, 3), (1.0, 0.5, 0, 10, "", None, 1),
            (1.5, 0.5, 1, 14, "", None, 3), (1.5, 0.5, 0, 12, "", None, 1),
            (2.0, 2.0, 1, 12, "vibrato", None, 3), (2.0, 2.0, 0, 10, "", None, 1),
        ])
        add_bar(bb + 4, "A", [
            (0.0, 0.5, 1, 10, "", None, 2), (0.0, 0.5, 0, 9, "", None, 1),
            (0.5, 0.5, 1, 14, "", None, 3), (0.5, 0.5, 0, 12, "", None, 1),
            (1.0, 0.5, 1, 17, "", None, 2, "High 3rds"), (1.0, 0.5, 0, 16, "", None, 1),
            (1.5, 0.5, 1, 19, "", None, 3), (1.5, 0.5, 0, 17, "", None, 1),
            (2.0, 2.0, 1, 14, "vibrato", None, 3), (2.0, 2.0, 0, 12, "", None, 1),
        ])
        add_bar(bb + 5, "D", [
            (0.0, 0.5, 1, 15, "", None, 2), (0.0, 0.5, 0, 14, "", None, 1),
            (0.5, 0.5, 1, 14, "", None, 3), (0.5, 0.5, 0, 12, "", None, 1),
            (1.0, 0.5, 1, 12, "", None, 3), (1.0, 0.5, 0, 10, "", None, 1),
            (1.5, 0.5, 1, 10, "", None, 2), (1.5, 0.5, 0, 9, "", None, 1),
            (2.0, 1.5, 2, 11, "vibrato", None, 2), (2.0, 1.5, 1, 10, "", None, 1),
            (3.5, 0.5, 2, 9, "", None, 1), (3.5, 0.5, 1, 9, "", None, 2),
        ])
        add_bar(bb + 6, "Bm7", [
            (0.0, 0.5, 2, 7, "", None, 1), (0.0, 0.5, 1, 7, "", None, 2),
            (0.5, 0.5, 2, 9, "", None, 1), (0.5, 0.5, 1, 9, "", None, 2),
            (1.0, 0.5, 2, 11, "", None, 2), (1.0, 0.5, 1, 10, "", None, 1),
            (1.5, 0.5, 2, 13, "", None, 2), (1.5, 0.5, 1, 12, "", None, 1),
            (2.0, 1.5, 2, 14, "vibrato", None, 2), (2.0, 1.5, 1, 14, "", None, 3),
            (3.5, 0.5, 2, 13, "", None, 2), (3.5, 0.5, 1, 12, "", None, 1),
        ])
        add_bar(bb + 7, "E7", [
            (0.0, 1.0, 1, 17, "vibrato", None, 2, "Sky High!"), (0.0, 1.0, 0, 16, "", None, 1),
            (1.0, 0.5, 1, 15, "", None, 2), (1.0, 0.5, 0, 14, "", None, 1),
            (1.5, 0.5, 1, 14, "", None, 3), (1.5, 0.5, 0, 12, "", None, 1),
            (2.0, 2.0, 1, 14, "vibrato", None, 3), (2.0, 2.0, 0, 12, "", None, 1),
        ])

    # --- SECTION E (Bars 128..155): High-Register Soaring Climax ---
    secE_cycle = ["A", "D", "A", "E7", "F#m", "D", "E7", "E7"]
    for i in range(28):
        bar_chords.append(secE_cycle[i % 8])

    add_bar(128, "A", [
        (0.0, 0.5, 2, 14, "", None, 1, "High Box!"), (0.5, 0.5, 1, 14, "", None, 1),
        (1.0, 1.0, 1, 17, "bend_full", 19, 3, "Full Bend"),
        (2.0, 0.5, 0, 14, "", None, 1), (2.5, 0.5, 0, 17, "hammer", None, 4), (3.0, 1.0, 0, 17, "vibrato", None, 4),
    ])
    add_bar(129, "D", [
        (0.0, 0.25, 0, 17, "", None, 4), (0.25, 0.25, 0, 14, "pull", None, 1),
        (0.5, 0.25, 1, 17, "", None, 4), (0.75, 0.25, 1, 14, "pull", None, 1),
        (1.0, 1.0, 1, 15, "vibrato", None, 2, "D5 Target"),
        (2.0, 0.5, 0, 14, "", None, 1), (2.5, 0.5, 0, 17, "hammer", None, 4), (3.0, 1.0, 0, 14, "vibrato", None, 1),
    ])
    add_bar(130, "A", [
        (0.0, 0.5, 1, 17, "bend_full", 19, 3, "Oblique Bend"), (0.0, 0.5, 0, 17, "", None, 4),
        (0.5, 0.5, 1, 17, "", None, 3), (0.5, 0.5, 0, 17, "", None, 4),
        (1.0, 1.5, 0, 17, "vibrato", None, 4),
        (2.5, 0.5, 0, 14, "", None, 1), (3.0, 0.5, 1, 17, "", None, 4), (3.5, 0.5, 1, 14, "pull", None, 1),
    ])
    add_bar(131, "E7", [
        (0.0, 1.0, 1, 17, "bend_full", 19, 3, "Bend->F#"),
        (1.0, 0.5, 0, 16, "", None, 2), (1.5, 0.5, 0, 14, "pull", None, 1), (2.0, 2.0, 0, 12, "vibrato", None, 1),
    ])
    add_bar(132, "F#m", [
        (0.0, 0.5, 2, 13, "slide_up", 14, 2), (0.5, 0.5, 1, 14, "", None, 2),
        (1.0, 0.5, 0, 14, "", None, 2), (1.5, 0.5, 0, 17, "hammer", None, 4),
        (2.0, 1.0, 0, 17, "bend_full", 19, 3, "Full Bend"), (3.0, 1.0, 0, 14, "vibrato", None, 1),
    ])
    add_bar(133, "D", [
        (0.0, 0.25, 0, 19, "", None, 4), (0.25, 0.25, 0, 17, "pull", None, 2),
        (0.5, 0.25, 0, 14, "pull", None, 1), (0.75, 0.25, 1, 17, "", None, 4),
        (1.0, 0.25, 1, 15, "pull", None, 2), (1.25, 0.25, 1, 14, "pull", None, 1),
        (1.5, 0.5, 2, 14, "", None, 1), (2.0, 1.5, 2, 11, "vibrato", None, 1), (3.5, 0.5, 2, 14, "", None, 3),
    ])
    add_bar(134, "E7", [
        (0.0, 1.0, 1, 15, "bend_full", 17, 3, "Bend->E5"),
        (1.0, 0.5, 0, 16, "", None, 4), (1.5, 0.5, 0, 12, "pull", None, 1),
        (2.0, 1.5, 1, 12, "vibrato", None, 1), (3.5, 0.5, 1, 14, "", None, 3),
    ])
    add_bar(135, "E7", [
        (0.0, 0.5, 0, 12, "", None, 1), (0.5, 0.5, 0, 14, "hammer", None, 2),
        (1.0, 0.5, 0, 16, "", None, 3), (1.5, 0.5, 0, 17, "hammer", None, 4),
        (2.0, 2.0, 0, 17, "bend_full", 19, 3, "Scream Bend!"),
    ])
    for k in range(2):
        bb = 136 + k * 8
        add_bar(bb + 0, "A", [
            (0.0, 0.25, 0, 17, "", None, 4), (0.25, 0.25, 0, 14, "pull", None, 1),
            (0.5, 0.25, 1, 17, "", None, 4), (0.75, 0.25, 1, 14, "pull", None, 1),
            (1.0, 0.25, 0, 17, "", None, 4), (1.25, 0.25, 0, 14, "pull", None, 1),
            (1.5, 0.25, 1, 17, "", None, 4), (1.75, 0.25, 1, 14, "pull", None, 1),
            (2.0, 1.0, 2, 16, "bend_full", 18, 3, "Full Bend"), (3.0, 1.0, 1, 14, "vibrato", None, 1),
        ])
        add_bar(bb + 1, "D", [
            (0.0, 0.5, 1, 15, "", None, 2), (0.5, 0.5, 0, 14, "", None, 1),
            (1.0, 0.5, 0, 17, "hammer", None, 4), (1.5, 0.5, 0, 19, "", None, 4),
            (2.0, 1.5, 0, 17, "vibrato", None, 2), (3.5, 0.5, 0, 14, "", None, 1),
        ])
        add_bar(bb + 2, "A", [
            (0.0, 0.5, 1, 14, "", None, 2), (0.0, 0.5, 0, 12, "", None, 1),
            (0.5, 0.5, 1, 17, "", None, 2), (0.5, 0.5, 0, 16, "", None, 1),
            (1.0, 1.5, 1, 19, "vibrato", None, 3, "Sky Peak"), (1.0, 1.5, 0, 17, "", None, 1),
            (2.5, 0.5, 1, 17, "", None, 2), (2.5, 0.5, 0, 16, "", None, 1),
            (3.0, 1.0, 1, 14, "vibrato", None, 2), (3.0, 1.0, 0, 12, "", None, 1),
        ])
        add_bar(bb + 3, "E7", [
            (0.0, 0.5, 0, 16, "", None, 3), (0.5, 0.5, 0, 14, "pull", None, 1),
            (1.0, 1.0, 1, 17, "bend_full", 19, 3, "Full Bend"), (2.0, 2.0, 0, 12, "vibrato", None, 1),
        ])
        add_bar(bb + 4, "F#m", [
            (0.0, 0.5, 2, 14, "", None, 2), (0.5, 0.5, 1, 14, "", None, 2),
            (1.0, 0.5, 0, 14, "", None, 2), (1.5, 0.5, 0, 17, "hammer", None, 4),
            (2.0, 0.5, 0, 14, "pull", None, 1), (2.5, 0.5, 1, 14, "", None, 1), (3.0, 1.0, 2, 11, "vibrato", None, 1),
        ])
        add_bar(bb + 5, "D", [
            (0.0, 0.25, 2, 11, "", None, 1), (0.25, 0.25, 2, 14, "hammer", None, 4),
            (0.5, 0.25, 1, 10, "", None, 1), (0.75, 0.25, 1, 12, "hammer", None, 3),
            (1.0, 0.25, 1, 15, "", None, 4), (1.25, 0.25, 0, 14, "", None, 2),
            (1.5, 0.5, 0, 17, "hammer", None, 4), (2.0, 2.0, 0, 14, "vibrato", None, 1),
        ])
        add_bar(bb + 6, "E7", [
            (0.0, 0.5, 0, 16, "", None, 3), (0.5, 0.5, 0, 17, "hammer", None, 4),
            (1.0, 1.0, 0, 17, "bend_full", 19, 3, "Climax Bend"),
            (2.0, 1.5, 0, 17, "vibrato", None, 3), (3.5, 0.5, 0, 16, "", None, 2),
        ])
        add_bar(bb + 7, "E7", [
            (0.0, 0.5, 0, 14, "", None, 1), (0.5, 0.5, 1, 17, "", None, 4),
            (1.0, 0.5, 1, 15, "pull", None, 2), (1.5, 0.5, 1, 14, "pull", None, 1),
            (2.0, 1.5, 2, 13, "vibrato", None, 2, "G# Hold"), (3.5, 0.5, 2, 14, "", None, 3),
        ])
    add_bar(152, "F#m", [
        (0.0, 1.0, 0, 17, "vibrato", None, 4), (1.0, 0.5, 0, 14, "", None, 1), (1.5, 0.5, 1, 14, "", None, 1),
        (2.0, 1.0, 1, 17, "bend_full", 19, 3, "Full Bend"), (3.0, 1.0, 0, 17, "vibrato", None, 4),
    ])
    add_bar(153, "D", [
        (0.0, 0.25, 0, 17, "", None, 4), (0.25, 0.25, 0, 14, "pull", None, 1),
        (0.5, 0.25, 1, 17, "", None, 4), (0.75, 0.25, 1, 15, "pull", None, 2),
        (1.0, 0.25, 1, 14, "pull", None, 1), (1.25, 0.25, 2, 14, "", None, 2),
        (1.5, 0.5, 2, 11, "", None, 1), (2.0, 1.5, 3, 12, "vibrato", None, 2), (3.5, 0.5, 2, 11, "", None, 1),
    ])
    add_bar(154, "E7", [
        (0.0, 0.5, 2, 9, "", None, 1), (0.5, 0.5, 1, 9, "", None, 1),
        (1.0, 1.0, 1, 12, "bend_full", 14, 3, "Bend->C#"),
        (2.0, 1.5, 1, 9, "vibrato", None, 1), (3.5, 0.5, 2, 9, "", None, 1),
    ])
    add_bar(155, "E7", [
        (0.0, 1.0, 2, 7, "slide_up", 9, 2), (1.0, 1.0, 3, 9, "vibrato", None, 3),
        (2.0, 1.0, 3, 7, "", None, 1), (3.0, 0.5, 3, 6, "", None, 1), (3.5, 0.5, 4, 7, "", None, 2),
    ])

    # --- SECTION F (Bars 156..175): Out-Chorus Reprise & Big Southern Finale ---
    bar_chords.extend([
        "A", "D", "A", "E7", "A", "D", "E7", "A",
        "A", "D", "A", "E7", "A", "D", "E7", "A",
        "A", "E7", "A6", "A6",
    ])
    add_bar(156, "A", [
        (0.0, 0.5, 2, 14, "", None, 1, "Out-Chorus!"),
        (0.5, 0.5, 1, 13, "slide_up", 14, 1, "b3->3 Slide"),
        (1.0, 0.5, 1, 14, "", None, 2), (1.5, 0.5, 0, 12, "", None, 1),
        (2.0, 1.0, 0, 14, "bend_full", 16, 3, "Full Bend"),
        (3.0, 0.5, 0, 17, "", None, 4), (3.5, 0.5, 0, 14, "pull", None, 1),
    ])
    add_bar(157, "D", [
        (0.0, 0.5, 1, 15, "", None, 2), (0.5, 0.5, 0, 14, "", None, 1),
        (1.0, 1.0, 0, 17, "vibrato", None, 4),
        (2.0, 0.5, 0, 14, "", None, 1), (2.5, 0.5, 1, 15, "", None, 2), (3.0, 1.0, 1, 14, "vibrato", None, 1),
    ])
    add_bar(158, "A", [
        (0.0, 0.5, 2, 14, "", None, 2), (0.5, 0.5, 1, 14, "", None, 2),
        (1.0, 0.5, 0, 12, "", None, 1), (1.5, 0.5, 0, 14, "hammer", None, 2),
        (2.0, 0.5, 0, 17, "", None, 4), (2.5, 0.5, 0, 16, "pull", None, 3), (3.0, 1.0, 0, 14, "vibrato", None, 1),
    ])
    add_bar(159, "E7", [
        (0.0, 0.5, 0, 12, "", None, 1), (0.5, 0.5, 1, 14, "", None, 3),
        (1.0, 1.0, 1, 12, "vibrato", None, 1), (2.0, 2.0, 2, 13, "vibrato", None, 2),
    ])
    add_bar(160, "A", [
        (0.0, 0.5, 1, 10, "", None, 1), (0.5, 0.5, 1, 12, "bend_full", 14, 3, "Full Bend"),
        (1.0, 0.5, 0, 9, "", None, 1), (1.5, 0.5, 0, 12, "hammer", None, 4),
        (2.0, 0.5, 0, 9, "pull", None, 1), (2.5, 0.5, 1, 10, "", None, 2), (3.0, 1.0, 2, 9, "vibrato", None, 1),
    ])
    add_bar(161, "D", [
        (0.0, 0.5, 2, 11, "", None, 2), (0.5, 0.5, 1, 10, "", None, 1),
        (1.0, 1.5, 1, 15, "vibrato", None, 4),
        (2.5, 0.5, 1, 14, "", None, 3), (3.0, 0.5, 1, 12, "pull", None, 2), (3.5, 0.5, 1, 10, "pull", None, 1),
    ])
    add_bar(162, "E7", [
        (0.0, 0.5, 1, 9, "", None, 1), (0.5, 0.5, 2, 9, "", None, 1),
        (1.0, 0.5, 1, 12, "", None, 3), (1.5, 0.5, 0, 12, "", None, 4),
        (2.0, 1.5, 0, 16, "vibrato", None, 4), (3.5, 0.5, 0, 14, "", None, 2),
    ])
    add_bar(163, "A", [
        (0.0, 2.0, 0, 17, "vibrato", None, 4),
        (2.0, 0.5, 0, 14, "", None, 1), (2.5, 0.5, 1, 14, "", None, 1), (3.0, 1.0, 2, 14, "vibrato", None, 1),
    ])
    add_bar(164, "A", [
        (0.0, 0.5, 2, 6, "", None, 2, "Grand Twin 3rds"), (0.0, 0.5, 1, 5, "", None, 1),
        (0.5, 0.5, 2, 7, "", None, 2), (0.5, 0.5, 1, 7, "", None, 3),
        (1.0, 0.5, 2, 9, "", None, 2), (1.0, 0.5, 1, 9, "", None, 3),
        (1.5, 0.5, 2, 11, "", None, 2), (1.5, 0.5, 1, 10, "", None, 1),
        (2.0, 2.0, 2, 14, "vibrato", None, 2), (2.0, 2.0, 1, 14, "", None, 3),
    ])
    add_bar(165, "D", [
        (0.0, 0.5, 1, 15, "", None, 2), (0.0, 0.5, 0, 14, "", None, 1),
        (0.5, 0.5, 1, 14, "", None, 3), (0.5, 0.5, 0, 12, "", None, 1),
        (1.0, 1.5, 1, 12, "vibrato", None, 3), (1.0, 1.5, 0, 10, "", None, 1),
        (2.5, 0.5, 1, 10, "", None, 2), (2.5, 0.5, 0, 9, "", None, 1),
        (3.0, 1.0, 1, 7, "vibrato", None, 3), (3.0, 1.0, 0, 5, "", None, 1),
    ])
    add_bar(166, "A", [
        (0.0, 0.5, 1, 5, "", None, 2), (0.0, 0.5, 0, 4, "", None, 1),
        (0.5, 0.5, 1, 7, "", None, 3), (0.5, 0.5, 0, 5, "", None, 1),
        (1.0, 1.0, 1, 10, "vibrato", None, 2), (1.0, 1.0, 0, 9, "", None, 1),
        (2.0, 0.5, 1, 12, "", None, 3), (2.0, 0.5, 0, 10, "", None, 1),
        (2.5, 0.5, 1, 14, "", None, 3), (2.5, 0.5, 0, 12, "", None, 1),
        (3.0, 1.0, 1, 15, "vibrato", None, 2), (3.0, 1.0, 0, 14, "", None, 1),
    ])
    add_bar(167, "E7", [
        (0.0, 1.0, 1, 17, "vibrato", None, 2), (0.0, 1.0, 0, 16, "", None, 1),
        (1.0, 0.5, 1, 15, "", None, 2), (1.0, 0.5, 0, 14, "", None, 1),
        (1.5, 0.5, 1, 14, "", None, 3), (1.5, 0.5, 0, 12, "", None, 1),
        (2.0, 2.0, 1, 12, "vibrato", None, 3), (2.0, 2.0, 0, 10, "", None, 1),
    ])
    add_bar(168, "A", [
        (0.0, 0.5, 1, 10, "", None, 2), (0.0, 0.5, 0, 9, "", None, 1),
        (0.5, 0.5, 1, 14, "", None, 3), (0.5, 0.5, 0, 12, "", None, 1),
        (1.0, 1.0, 1, 19, "vibrato", None, 3), (1.0, 1.0, 0, 17, "", None, 1),
        (2.0, 0.5, 1, 17, "", None, 2), (2.0, 0.5, 0, 16, "", None, 1),
        (2.5, 0.5, 1, 15, "", None, 2), (2.5, 0.5, 0, 14, "", None, 1),
        (3.0, 1.0, 1, 14, "vibrato", None, 3), (3.0, 1.0, 0, 12, "", None, 1),
    ])
    add_bar(169, "D", [
        (0.0, 0.5, 1, 12, "", None, 3), (0.0, 0.5, 0, 10, "", None, 1),
        (0.5, 0.5, 1, 10, "", None, 2), (0.5, 0.5, 0, 9, "", None, 1),
        (1.0, 1.5, 2, 11, "vibrato", None, 2), (1.0, 1.5, 1, 10, "", None, 1),
        (2.5, 0.5, 2, 9, "", None, 1), (2.5, 0.5, 1, 9, "", None, 2),
        (3.0, 1.0, 2, 7, "vibrato", None, 2), (3.0, 1.0, 1, 7, "", None, 3),
    ])
    add_bar(170, "E7", [
        (0.0, 0.5, 2, 6, "", None, 2), (0.0, 0.5, 1, 5, "", None, 1),
        (0.5, 0.5, 2, 7, "", None, 2), (0.5, 0.5, 1, 7, "", None, 3),
        (1.0, 1.0, 2, 9, "vibrato", None, 2), (1.0, 1.0, 1, 9, "", None, 3),
        (2.0, 2.0, 2, 11, "vibrato", None, 2), (2.0, 2.0, 1, 10, "", None, 1),
    ])
    add_bar(171, "A", [
        (0.0, 2.0, 2, 14, "vibrato", None, 2), (0.0, 2.0, 1, 14, "", None, 3),
        (2.0, 1.0, 1, 10, "vibrato", None, 2), (2.0, 1.0, 0, 9, "", None, 1),
        (3.0, 1.0, 2, 9, "", None, 1),
    ])
    add_bar(172, "A", [
        (0.0, 0.5, 3, 7, "", None, 1, "Allman Walk-Up"),
        (0.5, 0.5, 3, 8, "", None, 2), (1.0, 0.5, 3, 9, "", None, 3), (1.5, 0.5, 3, 10, "", None, 4),
        (2.0, 0.5, 2, 7, "", None, 1), (2.5, 0.5, 2, 8, "", None, 2), (3.0, 0.5, 2, 9, "", None, 3), (3.5, 0.5, 2, 10, "", None, 4),
    ])
    add_bar(173, "E7", [
        (0.0, 0.5, 2, 11, "", None, 1), (0.5, 0.5, 2, 12, "", None, 2),
        (1.0, 0.5, 2, 13, "", None, 3), (1.5, 0.5, 2, 14, "", None, 4),
        (2.0, 1.0, 0, 17, "bend_full", 19, 3, "Final Bend!"), (3.0, 1.0, 0, 17, "vibrato", None, 3),
    ])
    add_bar(174, "A6", [
        (0.0, 4.0, 3, 7, "let_ring", None, 1, "Big Southern A6!"),
        (0.0, 4.0, 2, 6, "let_ring", None, 1),
        (0.0, 4.0, 1, 7, "let_ring", None, 2),
        (0.0, 4.0, 0, 5, "let_ring", None, 1),
    ])
    add_bar(175, "A6", [
        (0.0, 4.0, 0, 17, "vibrato", None, 4, "Sustain Finale"),
        (0.0, 4.0, 1, 14, "let_ring", None, 2),
        (0.0, 4.0, 2, 14, "let_ring", None, 1),
    ])

    assert len(bar_chords) == 176
    seen = set()
    for ev in events:
        k = (round(ev.start_beat, 3), ev.string_idx)
        assert k not in seen, f"Duplicate note at {k}"
        seen.add(k)
        assert 0 <= ev.fret <= 19
        assert 0.0 <= ev.start_beat < 704.0

    def section_info(bar0: int):
        if bar0 < 24:
            return ("SECTION A  •  Sunburst Morning Head (A Major Pentatonic)", "A", 9, "Major Pentatonic", ["A", "D", "F#m", "E7"])
        elif bar0 < 56:
            return ("SECTION B  •  The Betts Box & Mixolydian Groove (A Mixolydian)", "A", 9, "Mixolydian", ["A", "G", "D", "A7", "D9", "E7"])
        elif bar0 < 96:
            return ("SECTION C  •  Elizabeth Twilight Modal Jam (A Dorian)", "Am", 9, "Dorian", ["Am7", "D9", "Bm7", "Cmaj7", "E7#9"])
        elif bar0 < 128:
            return ("SECTION D  •  Twin Les Paul Harmony Duet (3rds & 6ths)", "A", 9, "Major Scale", ["A", "F#m", "D", "Bm7", "E7"])
        elif bar0 < 156:
            return ("SECTION E  •  High-Register Soaring Climax (Frets 12-19)", "A", 9, "Major Pentatonic", ["A", "D", "F#m", "E7"])
        else:
            return ("SECTION F  •  Out-Chorus Head Reprise & Big Southern Finale", "A", 9, "Major Pentatonic", ["A", "D", "E7", "A6"])

    phrase = GuitarPhrase(
        title="Sunburst & Elizabeth — Dickey Betts Style Playalong",
        subtitle="176-Bar Southern Rock Solo",
        tempo_bpm=112,
        time_sig=(4, 4),
        key_sig="A",
        tuning=list(STANDARD_TUNING),
        tuning_name="Standard (EADGBE)",
        events=events,
    )
    return phrase, bar_chords, section_info


# =============================================================================
# PART 6: MULTI-TRACK SOUTHERN ROCK BACKING BAND + EXPRESSIVE LES PAUL LEAD
# =============================================================================

FS = 44100

BAND_CHORDS = {
    "A":     {"bass": 45, "gtr": [45, 52, 57, 61, 64], "org": [57, 61, 64, 69]},
    "A6":    {"bass": 45, "gtr": [45, 52, 57, 61, 66, 69], "org": [57, 61, 64, 66, 69]},
    "A7":    {"bass": 45, "gtr": [45, 52, 55, 61, 64], "org": [55, 57, 61, 64]},
    "D":     {"bass": 38, "gtr": [50, 57, 62, 66], "org": [57, 62, 66, 69]},
    "D9":    {"bass": 38, "gtr": [50, 54, 60, 64, 69], "org": [54, 60, 62, 64]},
    "E7":    {"bass": 40, "gtr": [40, 47, 50, 56, 59, 64], "org": [56, 59, 62, 64]},
    "E7#9":  {"bass": 40, "gtr": [40, 52, 56, 62, 67], "org": [56, 62, 64, 67]},
    "F#m":   {"bass": 42, "gtr": [42, 49, 54, 57, 61], "org": [54, 57, 61, 66]},
    "G":     {"bass": 43, "gtr": [43, 50, 55, 59, 62], "org": [55, 59, 62, 67]},
    "Am7":   {"bass": 45, "gtr": [45, 52, 55, 60, 64], "org": [55, 57, 60, 64]},
    "Bm7":   {"bass": 47, "gtr": [47, 54, 57, 62, 66], "org": [54, 57, 59, 62]},
    "Cmaj7": {"bass": 48, "gtr": [48, 55, 59, 64, 67], "org": [55, 59, 60, 64]},
}


def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def _stamp_mono(buf: np.ndarray, samp: np.ndarray, idx: int, gain: float = 1.0) -> None:
    if idx >= len(buf) or idx + len(samp) <= 0:
        return
    s0 = max(0, -idx)
    b0 = max(0, idx)
    n = min(len(samp) - s0, len(buf) - b0)
    if n > 0:
        buf[b0:b0 + n] += samp[s0:s0 + n] * gain


def _stamp_stereo(buf_l: np.ndarray, buf_r: np.ndarray, samp: np.ndarray, idx: int, gain: float = 1.0, pan: float = 0.0) -> None:
    ang = (pan + 1.0) * 0.25 * np.pi
    gl, gr = gain * math.cos(ang), gain * math.sin(ang)
    if idx >= len(buf_l) or idx + len(samp) <= 0:
        return
    s0 = max(0, -idx)
    b0 = max(0, idx)
    n = min(len(samp) - s0, len(buf_l) - b0)
    if n > 0:
        seg = samp[s0:s0 + n]
        buf_l[b0:b0 + n] += seg * gl
        buf_r[b0:b0 + n] += seg * gr


def _make_drum_samples():
    rng = np.random.default_rng(1971)

    n_k = int(0.24 * FS)
    tk = np.arange(n_k) / FS
    fk = 46.0 + 125.0 * np.exp(-tk * 38.0)
    phk = 2.0 * np.pi * np.cumsum(fk) / FS
    envk = np.exp(-tk * 11.5) * (1.0 - np.exp(-tk * 900.0))
    beater = np.exp(-tk * 240.0) * np.sin(2.0 * np.pi * 2400.0 * tk) * 0.28
    kick = np.tanh((np.sin(phk) * envk * 1.15 + beater) * 1.45).astype(np.float32)

    n_s = int(0.28 * FS)
    ts = np.arange(n_s) / FS
    sos_bp = butter(2, [950.0, 6500.0], btype="bandpass", fs=FS, output="sos")
    wires = sosfilt(sos_bp, rng.standard_normal(n_s)) * np.exp(-ts * 14.5)
    body = (np.sin(2.0 * np.pi * 182.0 * ts) + 0.55 * np.sin(2.0 * np.pi * 295.0 * ts)) * np.exp(-ts * 21.0)
    snare = np.tanh((0.68 * wires + 0.58 * body) * (1.0 - np.exp(-ts * 1400.0)) * 1.4).astype(np.float32)

    def _cym(length_s, decay, hp=5500.0, bell_amp=0.14):
        nc = int(length_s * FS)
        tc = np.arange(nc) / FS
        sos_h = butter(3, hp, btype="highpass", fs=FS, output="sos")
        sizzle = sosfilt(sos_h, rng.standard_normal(nc))
        metal = sum(np.sin(2.0 * np.pi * f * tc) for f in [485, 690, 935, 1280, 1740, 2410]) * bell_amp
        sig = (sizzle * 0.85 + metal) * np.exp(-tc * decay) * (1.0 - np.exp(-tc * 1200.0))
        return sig.astype(np.float32)

    hat = _cym(0.11, 44.0, hp=6400.0, bell_amp=0.10) * 0.55
    ride = _cym(0.45, 7.5, hp=4200.0, bell_amp=0.20) * 0.48
    crash = _cym(1.85, 2.3, hp=3400.0, bell_amp=0.16) * 0.68

    n_st = int(0.06 * FS)
    tst = np.arange(n_st) / FS
    stick = ((np.sin(2 * np.pi * 1350 * tst) * 0.65 + np.sin(2 * np.pi * 2420 * tst) * 0.45 + rng.standard_normal(n_st) * 0.15) * np.exp(-tst * 85.0)).astype(np.float32)

    n_cg = int(0.20 * FS)
    tcg = np.arange(n_cg) / FS
    fcg = 215.0 + 75.0 * np.exp(-tcg * 40.0)
    conga = (np.sin(2 * np.pi * np.cumsum(fcg) / FS) * np.exp(-tcg * 16.0) * 0.55).astype(np.float32)

    return {"kick": kick, "snare": snare, "hat": hat, "ride": ride, "crash": crash, "stick": stick, "conga": conga}


def _build_bass_cache():
    cache = {}
    dur = 1.25
    n = int(dur * FS)
    t = np.arange(n) / FS
    sos_lp = butter(3, 620.0, btype="lowpass", fs=FS, output="sos")
    for m in range(36, 60):
        f0 = midi_to_hz(m)
        sig = (
            1.00 * np.sin(2 * np.pi * f0 * t) * np.exp(-t * 1.4)
            + 0.62 * np.sin(2 * np.pi * 2 * f0 * t) * np.exp(-t * 2.2)
            + 0.26 * np.sin(2 * np.pi * 3 * f0 * t) * np.exp(-t * 3.5)
            + 0.12 * np.sin(2 * np.pi * 4 * f0 * t) * np.exp(-t * 5.0)
        )
        env = (1.0 - np.exp(-t * 180.0)) * np.minimum(1.0, (dur - t) / 0.04)
        cache[m] = (np.tanh(sosfilt(sos_lp, sig * env) * 1.35) * 0.65).astype(np.float32)
    return cache


def _build_rhythm_cache():
    cache = {}
    dur = 1.65
    n = int(dur * FS)
    t = np.arange(n) / FS
    sos_cab = butter(3, 3300.0, btype="lowpass", fs=FS, output="sos")
    sos_hp = butter(2, 130.0, btype="highpass", fs=FS, output="sos")
    for cname, info in BAND_CHORDS.items():
        for direction in ("down", "up", "short"):
            notes = info["gtr"] if direction != "up" else list(reversed(info["gtr"][-4:]))
            acc = np.zeros(n, dtype=np.float64)
            strum_dt = 0.011 if direction != "short" else 0.007
            decay = 2.5 if direction != "short" else 7.5
            for si, m in enumerate(notes):
                f0 = midi_to_hz(m)
                ds = int(si * strum_dt * FS)
                if ds >= n:
                    continue
                tt = np.arange(n - ds) / FS
                tone = (
                    1.0 * np.sin(2 * np.pi * f0 * tt) * np.exp(-tt * decay)
                    + 0.55 * np.sin(2 * np.pi * 2 * f0 * tt) * np.exp(-tt * (decay + 1.2))
                    + 0.30 * np.sin(2 * np.pi * 3 * f0 * tt) * np.exp(-tt * (decay + 2.4))
                    + 0.16 * np.sin(2 * np.pi * 4 * f0 * tt) * np.exp(-tt * (decay + 3.6))
                )
                tone *= (1.0 - np.exp(-tt * 220.0))
                acc[ds:] += tone * 0.28
            acc = np.tanh(acc * 1.8)
            acc = sosfilt(sos_cab, sosfilt(sos_hp, acc)) * np.minimum(1.0, (dur - t) / 0.05)
            cache[(cname, direction)] = acc.astype(np.float32)
    return cache


def _build_organ_cache():
    cache = {}
    dur = 2.65
    n = int(dur * FS)
    t = np.arange(n) / FS
    for cname, info in BAND_CHORDS.items():
        acc = np.zeros(n, dtype=np.float64)
        for m in info["org"]:
            f0 = midi_to_hz(m)
            acc += (
                0.35 * np.sin(2 * np.pi * 0.5 * f0 * t)
                + 0.85 * np.sin(2 * np.pi * 1.0 * f0 * t)
                + 0.25 * np.sin(2 * np.pi * 1.5 * f0 * t)
                + 0.45 * np.sin(2 * np.pi * 2.0 * f0 * t)
                + 0.14 * np.sin(2 * np.pi * 3.0 * f0 * t)
            )
        perc = np.sin(2 * np.pi * 2.5 * midi_to_hz(info["org"][-1]) * t) * np.exp(-t * 28.0) * 0.22
        leslie = 1.0 + 0.14 * np.sin(2 * np.pi * 5.8 * t)
        env = (1.0 - np.exp(-t * 45.0)) * np.minimum(1.0, (dur - t) / 0.12)
        cache[cname] = np.tanh((acc * 0.16 * leslie + perc) * env * 1.1).astype(np.float32)
    return cache


def _synth_les_paul_voice(ev: GuitarNoteEvent, count_in_beats: float, spb: float, ring_tail_s: float = 0.09) -> Tuple[int, np.ndarray]:
    """Synthesize a single expressive singing Les Paul note (pre-amp clean string signal with bends/slides/vibrato)."""
    t_start = (count_in_beats + ev.start_beat) * spb
    dur_note = ev.duration_beats * spb
    dur_total = dur_note + (0.65 if ev.technique in ("let_ring", "vibrato") and ev.start_beat >= 696.0 else ring_tail_s)
    n = max(64, int(round(dur_total * FS)))
    t = np.arange(n, dtype=np.float64) / FS
    idx0 = int(round(t_start * FS))

    m0 = ev.sounding_midi(STANDARD_TUNING)
    f0 = midi_to_hz(m0)
    f_curve = np.full(n, f0, dtype=np.float64)

    # Pitch curve for bends and slides
    n_note = min(n, max(16, int(round(dur_note * FS))))
    if ev.technique in ("bend_full", "bend_half"):
        semi_target = 2.0 if ev.technique == "bend_full" else 1.0
        b_s = int(n_note * 0.10)
        b_e = max(b_s + 8, int(n_note * 0.45))
        u = np.linspace(0.0, 1.0, b_e - b_s)
        semis = np.zeros(n, dtype=np.float64)
        semis[b_s:b_e] = semi_target * (0.5 - 0.5 * np.cos(np.pi * u))
        semis[b_e:] = semi_target
        f_curve *= (2.0 ** (semis / 12.0))
    elif ev.technique in ("slide_up", "slide_down") and ev.target_fret is not None:
        m_tgt = fret_to_midi(ev.string_idx, ev.target_fret, STANDARD_TUNING)
        semi_diff = float(m_tgt - m0)
        s_s = int(n_note * 0.12)
        s_e = max(s_s + 8, int(n_note * 0.55))
        u = np.linspace(0.0, 1.0, s_e - s_s)
        semis = np.zeros(n, dtype=np.float64)
        semis[s_s:s_e] = semi_diff * (0.5 - 0.5 * np.cos(np.pi * u))
        semis[s_e:] = semi_diff
        f_curve *= (2.0 ** (semis / 12.0))

    # Fingertip vibrato (for vibrato notes or sustained bends/long notes)
    if ev.technique == "vibrato" or (ev.technique in ("bend_full", "bend_half") and dur_note >= 0.40) or dur_note >= 0.70:
        vib_delay = min(0.18, dur_note * 0.30)
        vib_depth = 0.17 if ev.technique == "vibrato" else 0.13
        vib_mask = np.clip((t - vib_delay) / 0.16, 0.0, 1.0)
        f_curve *= (2.0 ** ((vib_depth * vib_mask * np.sin(2.0 * np.pi * 5.4 * t)) / 12.0))

    phase = 2.0 * np.pi * np.cumsum(f_curve) / FS

    # Harmonic richness + string overtone decay (PAF humbucker warmth)
    if ev.technique == "palm_mute":
        harms = [(1, 1.0, 6.0), (2, 0.45, 9.5), (3, 0.18, 14.0)]
    else:
        harms = [(1, 1.00, 0.45), (2, 0.74, 0.85), (3, 0.48, 1.45), (4, 0.30, 2.2), (5, 0.18, 3.1), (6, 0.10, 4.2)]

    sig = np.zeros(n, dtype=np.float64)
    for k, w, dk in harms:
        sig += w * np.exp(-dk * t) * np.sin(k * phase)

    # Pick transient (soft for hammer/pull legato, crisp wooden plectrum chirp for picked notes)
    is_legato = ev.technique in ("hammer", "pull")
    att_rate = 140.0 if is_legato else 420.0
    if not is_legato:
        chirp_f = min(3200.0, f0 * 3.8)
        sig += 0.22 * np.sin(2.0 * np.pi * chirp_f * t) * np.exp(-t * 140.0)

    # Smooth amplitude envelope (prevent clicks at start and release)
    att = 1.0 - np.exp(-t * att_rate)
    rel_len = max(0.035, dur_total - dur_note)
    rel = np.where(t <= dur_note, 1.0, np.exp(-(t - dur_note) * (3.8 / rel_len)))
    tail_fade = np.minimum(1.0, (dur_total - t) / 0.018)
    sustain_decay = np.exp(-t * (0.28 if ev.duration_beats >= 2.0 else 0.65))
    sig *= att * rel * tail_fade * sustain_decay

    return idx0, sig.astype(np.float32)


def synthesize_full_track(phrase: GuitarPhrase, bar_chords: List[str], out_wav_path: str) -> Tuple[float, Dict[str, float]]:
    """
    Synthesize the complete 6m 22s stereo audio track (Drums + Congas + Bass +
    Wide Stereo Rhythm Guitar + Hammond B3 Organ + Expressive Les Paul Lead + Twin Harmony).
    Returns (total_duration_sec, loudness_stats_dict).
    """
    t0 = time.time()
    spb = 60.0 / float(phrase.tempo_bpm)
    count_in_beats = 4.0
    tail_sec = 2.8
    total_sec = (count_in_beats + len(bar_chords) * 4.0) * spb + tail_sec
    n_total = int(round(total_sec * FS))

    drums = _make_drum_samples()
    bass_cache = _build_bass_cache()
    rhythm_cache = _build_rhythm_cache()
    organ_cache = _build_organ_cache()

    drums_l = np.zeros(n_total, dtype=np.float32)
    drums_r = np.zeros(n_total, dtype=np.float32)
    bass_m = np.zeros(n_total, dtype=np.float32)
    rhy_l = np.zeros(n_total, dtype=np.float32)
    rhy_r = np.zeros(n_total, dtype=np.float32)
    org_l = np.zeros(n_total, dtype=np.float32)
    org_r = np.zeros(n_total, dtype=np.float32)

    # 1. Crisp 4-beat drumstick count-in
    for cb in range(4):
        _stamp_stereo(drums_l, drums_r, drums["stick"], int(cb * spb * FS), gain=0.95 if cb == 0 else 0.72, pan=0.05)

    def chord_bass_seq(cname: str, bi: int):
        root = BAND_CHORDS[cname]["bass"]
        third = 3 if cname in ("Am7", "Bm7", "F#m") else 4
        if 56 <= bi < 96:
            return [(0.0, root), (1.5, root + 7), (2.0, root + 7), (3.0, root + 10), (3.5, root + 12)]
        elif bi >= 174:
            return [(0.0, root)]
        elif bi % 4 == 3:
            return [(0.0, root), (1.0, root + third), (2.0, root + 5), (3.0, root + 7), (3.5, root + 9)]
        else:
            return [(0.0, root), (0.75, root + 7), (1.5, root + 12), (2.0, root), (3.0, root + 7), (3.5, root + third)]

    # 2. Backing Band across all 176 bars
    for bi, cname in enumerate(bar_chords):
        b0_beat = count_in_beats + bi * 4.0
        is_dorian = (56 <= bi < 96)
        is_finale = (bi >= 174)

        if bi in (0, 24, 56, 96, 128, 156, 174) or (bi % 8 == 0 and bi < 174):
            _stamp_stereo(drums_l, drums_r, drums["crash"], int(b0_beat * spb * FS), gain=0.78, pan=-0.25 if bi % 16 == 0 else 0.25)

        if is_finale:
            if bi == 174:
                idx0 = int(b0_beat * spb * FS)
                _stamp_stereo(drums_l, drums_r, drums["kick"], idx0, gain=1.10, pan=0.0)
                _stamp_stereo(drums_l, drums_r, drums["snare"], idx0, gain=0.85, pan=0.0)
                _stamp_mono(bass_m, bass_cache[BAND_CHORDS[cname]["bass"]], idx0, gain=1.05)
                _stamp_stereo(rhy_l, rhy_r, rhythm_cache[(cname, "down")], idx0, gain=0.90, pan=-0.42)
                _stamp_stereo(rhy_l, rhy_r, rhythm_cache[(cname, "down")], idx0 + int(0.011 * FS), gain=0.90, pan=0.42)
                _stamp_stereo(org_l, org_r, organ_cache[cname], idx0, gain=0.90, pan=-0.20)
                _stamp_stereo(org_l, org_r, organ_cache[cname], idx0 + int(0.008 * FS), gain=0.90, pan=0.20)
            continue

        for step8 in range(8):
            b_cur = b0_beat + step8 * 0.5
            sw = 0.010 if (step8 % 2 == 1 and not is_dorian) else 0.0
            idx = int((b_cur * spb + sw) * FS)
            if is_dorian:
                _stamp_stereo(drums_l, drums_r, drums["ride"], idx, gain=0.66 if step8 % 2 == 0 else 0.38, pan=0.32)
                if step8 in (0, 3, 6):
                    _stamp_stereo(drums_l, drums_r, drums["kick"], idx, gain=0.98 if step8 == 0 else 0.76, pan=0.0)
                if step8 in (2, 6):
                    _stamp_stereo(drums_l, drums_r, drums["snare"], idx, gain=0.84 if step8 == 2 else 0.74, pan=-0.05)
                if step8 in (1, 4, 7):
                    _stamp_stereo(drums_l, drums_r, drums["conga"], idx, gain=0.52, pan=-0.38)
            else:
                cym_key = "ride" if (96 <= bi < 156) else "hat"
                _stamp_stereo(drums_l, drums_r, drums[cym_key], idx, gain=0.72 if step8 % 2 == 0 else 0.44, pan=0.28)
                if step8 in (0, 4) or (step8 == 3 and bi % 2 == 1):
                    _stamp_stereo(drums_l, drums_r, drums["kick"], idx, gain=1.02 if step8 in (0, 4) else 0.68, pan=0.0)
                if step8 in (2, 6):
                    _stamp_stereo(drums_l, drums_r, drums["snare"], idx, gain=0.94, pan=-0.05)
            if (bi % 8 == 7) and step8 in (6, 7):
                _stamp_stereo(drums_l, drums_r, drums["snare"], idx + int(0.13 * FS), gain=0.66, pan=0.10)

        for boff, bm in chord_bass_seq(cname, bi):
            _stamp_mono(bass_m, bass_cache[max(36, min(58, bm))], int((b0_beat + boff) * spb * FS), gain=0.92)

        strum_pat = (
            [(0.0, "down", 0.72), (1.5, "short", 0.52), (2.0, "down", 0.65), (3.0, "up", 0.56), (3.5, "short", 0.48)]
            if is_dorian else
            [(0.0, "down", 0.78), (1.0, "short", 0.50), (1.5, "up", 0.54), (2.0, "down", 0.72), (3.0, "down", 0.62), (3.5, "up", 0.52)]
        )
        for roff, rdir, rg in strum_pat:
            idx_r = int((b0_beat + roff) * spb * FS)
            _stamp_stereo(rhy_l, rhy_r, rhythm_cache[(cname, rdir)], idx_r, gain=rg, pan=-0.52)
            _stamp_stereo(rhy_l, rhy_r, rhythm_cache[(cname, rdir)], idx_r + int(0.012 * FS), gain=rg * 0.94, pan=0.52)

        org_gain = 0.42 if is_dorian else 0.28
        for ooff in (0.0, 2.0):
            idx_o = int((b0_beat + ooff) * spb * FS)
            _stamp_stereo(org_l, org_r, organ_cache[cname], idx_o, gain=org_gain, pan=-0.22)
            _stamp_stereo(org_l, org_r, organ_cache[cname], idx_o + int(0.009 * FS), gain=org_gain, pan=0.22)

    # 3. Expressive Lead Guitar + Twin Harmony Guitar (clean string sum -> Tube Amp -> Celestion Cab -> Reverb/Delay)
    lead_l = np.zeros(n_total, dtype=np.float32)
    lead_r = np.zeros(n_total, dtype=np.float32)

    by_beat: Dict[float, List[GuitarNoteEvent]] = {}
    for ev in phrase.events:
        by_beat.setdefault(ev.start_beat, []).append(ev)

    for b_pos, grp in by_beat.items():
        if len(grp) == 1:
            idx0, samp = _synth_les_paul_voice(grp[0], count_in_beats, spb)
            _stamp_stereo(lead_l, lead_r, samp, idx0, gain=0.88, pan=0.0)
        elif len(grp) == 2:
            # Twin Les Paul stereo spread!
            grp_sorted = sorted(grp, key=lambda e: e.string_idx)
            idx0_hi, samp_hi = _synth_les_paul_voice(grp_sorted[0], count_in_beats, spb)
            idx0_lo, samp_lo = _synth_les_paul_voice(grp_sorted[1], count_in_beats, spb)
            _stamp_stereo(lead_l, lead_r, samp_hi, idx0_hi, gain=0.82, pan=-0.20)
            _stamp_stereo(lead_l, lead_r, samp_lo, idx0_lo, gain=0.82, pan=+0.20)
        else:
            for j, ev in enumerate(grp):
                idx0, samp = _synth_les_paul_voice(ev, count_in_beats, spb)
                _stamp_stereo(lead_l, lead_r, samp, idx0 + j * int(0.014 * FS), gain=0.58, pan=-0.12 + j * 0.08)

    # Tube Amp Overdrive + Presence Mid-Boost (800-1800 Hz Dickey Betts bite) + Celestion 4x12 LPF (3.85 kHz)
    sos_cab = butter(4, 3850.0, btype="lowpass", fs=FS, output="sos")
    sos_hp_lead = butter(2, 120.0, btype="highpass", fs=FS, output="sos")
    for arr in (lead_l, lead_r):
        arr[:] = sosfilt(sos_hp_lead, arr)
        driven = np.tanh(arr * 2.15 + 0.08 * (arr ** 2))
        arr[:] = sosfilt(sos_cab, driven).astype(np.float32)

    # 315 ms warm tape echo + lush spring/room reverb IR on Lead Guitar & Backing Snare/Guitars
    dly_samp = int(0.315 * FS)
    sos_dly_lp = butter(2, 2200.0, btype="lowpass", fs=FS, output="sos")
    dly_l = sosfilt(sos_dly_lp, lead_r) * 0.22
    dly_r = sosfilt(sos_dly_lp, lead_l) * 0.20
    lead_l[dly_samp:] += dly_l[:-dly_samp]
    lead_r[dly_samp:] += dly_r[:-dly_samp]

    # Stereo studio room impulse response via fast FFT convolution
    rng_ir = np.random.default_rng(77)
    n_ir = int(0.65 * FS)
    t_ir = np.arange(n_ir) / FS
    sos_ir_lp = butter(2, 2800.0, btype="lowpass", fs=FS, output="sos")
    ir_l = sosfilt(sos_ir_lp, rng_ir.standard_normal(n_ir) * np.exp(-t_ir * 6.8))
    ir_r = sosfilt(sos_ir_lp, rng_ir.standard_normal(n_ir) * np.exp(-t_ir * 6.8))
    ir_l /= (np.sqrt(np.sum(ir_l ** 2)) + 1e-9)
    ir_r /= (np.sqrt(np.sum(ir_r ** 2)) + 1e-9)

    wet_lead_l = fftconvolve(lead_l, ir_l, mode="full")[:n_total].astype(np.float32)
    wet_lead_r = fftconvolve(lead_r, ir_r, mode="full")[:n_total].astype(np.float32)
    lead_l = lead_l + 0.20 * wet_lead_l
    lead_r = lead_r + 0.20 * wet_lead_r

    wet_band_l = fftconvolve(rhy_l + 0.55 * drums_l, ir_l, mode="full")[:n_total].astype(np.float32)
    wet_band_r = fftconvolve(rhy_r + 0.55 * drums_r, ir_l, mode="full")[:n_total].astype(np.float32)

    # 4. Loud, Punchy Stereo Master Bus Mix
    band_l = 0.72 * drums_l + 0.68 * bass_m + 0.62 * rhy_l + 0.44 * org_l + 0.14 * wet_band_l
    band_r = 0.72 * drums_r + 0.68 * bass_m + 0.62 * rhy_r + 0.44 * org_r + 0.14 * wet_band_r

    mix_l = band_l + 0.88 * lead_l
    mix_r = band_r + 0.88 * lead_r

    # Analog tape master bus soft limiter
    mix_l = np.tanh(mix_l * 1.18)
    mix_r = np.tanh(mix_r * 1.18)
    peak = max(float(np.max(np.abs(mix_l))), float(np.max(np.abs(mix_r))), 1e-6)
    norm_gain = min(0.95 / peak, 1.35)
    mix_l *= norm_gain
    mix_r *= norm_gain

    # Smooth fade-out on final 1.2s
    n_fade = int(1.2 * FS)
    fade_curve = np.linspace(1.0, 0.0, n_fade, dtype=np.float32)
    mix_l[-n_fade:] *= fade_curve
    mix_r[-n_fade:] *= fade_curve

    # Write 16-bit PCM Stereo WAV
    stereo = np.stack([mix_l, mix_r], axis=1)
    pcm16 = np.clip(stereo * 32767.0, -32768.0, 32767.0).astype(np.int16)
    with wave.open(out_wav_path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(FS)
        wf.writeframes(pcm16.tobytes())

    def rms_db(arr):
        r = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
        return 20.0 * math.log10(max(r, 1e-9))

    stats = {
        "duration_s": total_sec,
        "synth_time_s": time.time() - t0,
        "band_rms_db": rms_db(band_l * norm_gain),
        "lead_rms_db": rms_db(lead_l * 0.88 * norm_gain),
        "master_rms_db": rms_db(mix_l),
        "master_peak": float(np.max(np.abs(pcm16)) / 32767.0),
    }
    return total_sec, stats


# =============================================================================
# PART 7: PAGE CACHE + REAL-TIME 24 FPS 1080P VIDEO GENERATOR
# =============================================================================

def _format_mmss(sec: float) -> str:
    sec = max(0.0, sec)
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:04.1f}"


def _build_callout(phrase: GuitarPhrase, active_events: Sequence[GuitarNoteEvent]) -> str:
    if not active_events:
        return "Rest / Sustain"
    parts = []
    for ev in active_events[:2]:
        m = ev.sounding_midi(phrase.tuning)
        n = midi_to_note_name(m, with_octave=True)
        s_lbl = midi_to_note_name(phrase.tuning[ev.string_idx])
        if ev.string_idx == 0 and s_lbl == "E":
            s_lbl = "e"
        tech = f" ({ev.technique.replace('_', ' ')})" if ev.technique else ""
        parts.append(f"{n} [Str {ev.string_idx + 1} {s_lbl}, f{ev.fret}]{tech}")
    if len(active_events) > 2:
        parts.append(f"+{len(active_events) - 2}")
    return "  •  ".join(parts)


def render_page_base(
    phrase: GuitarPhrase,
    bar_chords: List[str],
    section_info_fn,
    page_idx: int,
    total_dur_s: float,
) -> Dict:
    """
    Pre-render the complete static 1920x1080 base canvas for a 2-bar page (8 beats).
    Returns page data dict containing base canvas, geometry, chord card rects, and note metadata.
    """
    b0 = page_idx * 8.0
    b1 = b0 + 8.0
    bar0 = page_idx * 2
    sec_sub, sec_key, root_pc, scale_name, sec_chord_keys = section_info_fn(bar0)
    prefer_flats = KEY_SIGNATURES.get(sec_key, 0) < 0

    canvas = np.full((LAYOUT_H, LAYOUT_W, 3), THEME.bg_white, dtype=np.uint8)

    # 1. Header Banner
    hx, hy, hw, hh = RECT_HEADER
    draw_rounded_rect(canvas, RECT_HEADER, 12, fill_bgr=THEME.header_tint, border_bgr=THEME.border_light, thickness=2)
    FONTS.draw_text(canvas, phrase.title, (hx + 20, hy + 10), role="display", size=26, color_bgr=THEME.ink_black, anchor="tl")
    sub_line = f"{sec_sub}   •   Bars {bar0 + 1}–{bar0 + 2} of 176"
    FONTS.draw_text(canvas, sub_line, (hx + 20, hy + 44), role="sans_semi", size=15, color_bgr=THEME.ink_muted, anchor="tl")

    meta_items = [
        (f"TEMPO {phrase.tempo_bpm} BPM", (222, 240, 255), (42, 120, 200)),
        (f"KEY {sec_key}", (252, 238, 194), (186, 134, 18)),
        ("TIME 4/4", (226, 250, 232), (38, 152, 76)),
        (phrase.tuning_name, (242, 234, 255), (124, 64, 198)),
    ]
    cur_rx = hx + hw - 16
    for text, fill_rgb, border_rgb in reversed(meta_items):
        tw, _ = FONTS.measure_text(text, role="sans_bold", size=13)
        bw = tw + 20
        draw_pill_badge(
            canvas, (cur_rx - bw / 2.0, hy + 22), text,
            fill_bgr=(fill_rgb[2], fill_rgb[1], fill_rgb[0]),
            border_bgr=(border_rgb[2], border_rgb[1], border_rgb[0]),
            text_bgr=THEME.ink_black, role="sans_bold", font_size=13, pad_x=10, pad_y=4, border_thickness=2,
        )
        cur_rx -= bw + 8

    # 2. Chord Strip
    cx_0, cy_0, cw_0, ch_0 = RECT_CHORDS
    n_c = len(sec_chord_keys)
    c_gap = 14
    card_w = (cw_0 - c_gap * (n_c - 1)) // n_c
    chord_rects: Dict[str, Tuple[int, int, int, int]] = {}
    for i, ck in enumerate(sec_chord_keys):
        cr = (cx_0 + i * (card_w + c_gap), cy_0, card_w, ch_0)
        chord_rects[ck] = cr
        draw_chord_diagram_card_1080(canvas, cr, CHORD_LIBRARY[ck], tuning=phrase.tuning, active=False)

    # 3. Synced Sheet Music + 6-String TAB
    sheet_geom = SheetTabGeometry(RECT_SHEET_TAB, beat_start=b0, beat_end=b1, beats_per_bar=4.0)
    note_meta = draw_synced_sheet_and_tab_static(canvas, sheet_geom, phrase, section_key_sig=sec_key)

    # 4. Fretboard Static Map
    fb_geom = FretboardGeometry(RECT_FRETBOARD, fret_min=0, fret_max=19)
    page_events = [ev for ev in phrase.events if b0 - 1e-4 <= ev.start_beat < b1 - 1e-4]
    draw_fretboard_static(canvas, fb_geom, phrase.tuning, root_pc, scale_name, page_events, prefer_flats=prefer_flats)

    # 5. Beat Scrubber Static Track
    scrub_x0, scrub_x1, scrub_y = draw_scrubber_static(canvas, RECT_SCRUBBER, total_bars=176)

    # 6. Bottom Legend Strip
    draw_legend_strip_1080(canvas, RECT_LEGEND)

    return {
        "page_idx": page_idx,
        "b0": b0,
        "b1": b1,
        "bar0": bar0,
        "sec_key": sec_key,
        "prefer_flats": prefer_flats,
        "base_canvas": canvas,
        "chord_rects": chord_rects,
        "sheet_geom": sheet_geom,
        "note_meta": note_meta,
        "fb_geom": fb_geom,
        "scrub": (scrub_x0, scrub_x1, scrub_y),
        "total_dur_s": total_dur_s,
    }


def apply_event_state_layer(
    page_data: Dict,
    phrase: GuitarPhrase,
    bar_chords: List[str],
    cur_bar: int,
    active_events: Sequence[GuitarNoteEvent],
    is_count_in: bool = False,
    count_in_beat: int = 0,
) -> np.ndarray:
    """
    Create a cached page snapshot for the current (active_chord, active_events) state:
      - Highlights active Chord Card in RECT_CHORDS
      - Highlights active Noteheads + TAB pills in RECT_SHEET_TAB
      - Highlights active glowing Fretboard circles + bend/slide arrows in RECT_FRETBOARD
      - Draws active Fretboard header callout pill
    """
    canvas = page_data["base_canvas"].copy()
    chord_rects = page_data["chord_rects"]
    fb_geom: FretboardGeometry = page_data["fb_geom"]
    prefer_flats: bool = page_data["prefer_flats"]

    # 1. Highlight active chord card
    if not is_count_in and 0 <= cur_bar < len(bar_chords):
        act_chord = bar_chords[cur_bar]
        if act_chord in chord_rects:
            draw_chord_diagram_card_1080(canvas, chord_rects[act_chord], CHORD_LIBRARY[act_chord], tuning=phrase.tuning, active=True)

    # 2. Highlight active Noteheads & TAB pills
    active_ids = {id(ev) for ev in active_events}
    for nm in page_data["note_meta"]:
        ev = nm["ev"]
        if id(ev) not in active_ids:
            continue
        nx, ny = nm["nx"], nm["ny"]
        gx, ty = nm["gx"], nm["ty"]
        rx, ry = nm["rx"], nm["ry"]
        cv2.ellipse(canvas, (int(round(nx)), int(round(ny))), (int(round(rx + 5)), int(round(ry + 5))), -20.0, 0, 360, THEME.playhead_bgr, 3, cv2.LINE_AA)
        draw_rounded_rect(canvas, (int(round(gx - 18)), int(round(ty - 14)), 36, 28), 8, fill_bgr=None, border_bgr=THEME.playhead_bgr, thickness=3)

    # 3. Highlight active Fretboard notes + header badge
    if is_count_in:
        badge_txt = f"COUNT-IN  •  BEAT {count_in_beat} OF 4  —  GET READY!"
        tw_h, _ = FONTS.measure_text(badge_txt, role="mono_bold", size=13)
        fx, fy, fw, _ = RECT_FRETBOARD
        draw_pill_badge(
            canvas, (fx + fw - 20 - (tw_h + 22) / 2.0, fy + 21), badge_txt,
            fill_bgr=THEME.playhead_badge_fill, border_bgr=THEME.playhead_bgr, text_bgr=THEME.ink_black,
            role="mono_bold", font_size=13, pad_x=11, pad_y=4, border_thickness=2, radius=7,
        )
    elif active_events:
        act_parts = []
        for ev in active_events[:2]:
            m_a = ev.sounding_midi(phrase.tuning)
            n_a = midi_to_note_name(m_a, prefer_flats=prefer_flats, with_octave=True)
            f_part = f"Fret {ev.fret}" + (f" (Fng {ev.finger})" if ev.finger else "")
            act_parts.append(f"{n_a}: Str {ev.string_idx + 1}, {f_part}")
        hdr_badge = "ACTIVE  •  " + "   |   ".join(act_parts)
        tw_h, _ = FONTS.measure_text(hdr_badge, role="mono_bold", size=13)
        fx, fy, fw, _ = RECT_FRETBOARD
        draw_pill_badge(
            canvas, (fx + fw - 20 - (tw_h + 22) / 2.0, fy + 21), hdr_badge,
            fill_bgr=THEME.playhead_badge_fill, border_bgr=THEME.playhead_bgr, text_bgr=THEME.ink_black,
            role="mono_bold", font_size=13, pad_x=11, pad_y=4, border_thickness=2, radius=7,
        )

        for ev in active_events:
            cx = fb_geom.fret_center_x(ev.fret)
            cy = fb_geom.s_to_y(ev.string_idx)
            m = ev.sounding_midi(phrase.tuning)
            sw = get_note_swatch(m)
            note_txt = midi_to_note_name(m, prefer_flats=prefer_flats, with_octave=True)

            if ev.technique in ("slide_up", "slide_down") and ev.target_fret is not None:
                tx = fb_geom.fret_center_x(ev.target_fret)
                cv2.arrowedLine(canvas, (int(round(cx)), int(round(cy))), (int(round(tx)), int(round(cy))), THEME.playhead_bgr, 3, cv2.LINE_AA, tipLength=0.22)
            elif ev.technique in ("bend_full", "bend_half"):
                arrow_dy = -24 if ev.string_idx >= 2 else 24
                cv2.arrowedLine(canvas, (int(round(cx)), int(round(cy))), (int(round(cx)), int(round(cy + arrow_dy))), THEME.playhead_bgr, 3, cv2.LINE_AA, tipLength=0.35)

            cv2.circle(canvas, (int(round(cx)), int(round(cy))), 19, THEME.playhead_bgr, 3, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), 15, sw.fill_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), 15, THEME.ink_black, 2, cv2.LINE_AA)
            FONTS.draw_text(canvas, note_txt, (cx, cy), role="sans_bold", size=11, color_bgr=THEME.ink_black, anchor="mc")

            if ev.finger and ev.finger > 0:
                fxb, fyb = int(round(cx + 15)), int(round(cy - 13))
                cv2.circle(canvas, (fxb, fyb), 8, THEME.playhead_badge_fill, -1, cv2.LINE_AA)
                cv2.circle(canvas, (fxb, fyb), 8, THEME.playhead_bgr, 2, cv2.LINE_AA)
                FONTS.draw_text(canvas, str(ev.finger), (fxb, fyb), role="mono_bold", size=10, color_bgr=THEME.ink_black, anchor="mc")

    # 4. Header Live Status Pill
    hx, hy, hw, hh = RECT_HEADER
    if is_count_in:
        status_text = f"COUNT-IN  •  BEAT {count_in_beat}/4   |   GET READY (BAR 1 STARTS SOON)"
    else:
        callout = _build_callout(phrase, active_events)
        status_text = f"BAR {cur_bar + 1:03d}/176   |   {callout}"
    tw, _ = FONTS.measure_text(status_text, role="mono_bold", size=14)
    bw = min(hw - 40, tw + 26)
    draw_pill_badge(
        canvas, (hx + hw - 16 - bw / 2.0, hy + 57), status_text,
        fill_bgr=THEME.playhead_badge_fill, border_bgr=THEME.playhead_bgr, text_bgr=THEME.ink_black,
        role="mono_bold", font_size=14, pad_x=13, pad_y=4, border_thickness=2,
    )
    return canvas


def draw_playhead_and_scrubber(
    state_canvas: np.ndarray,
    page_data: Dict,
    playhead_beat: float,
    t_sec: float,
    is_count_in: bool = False,
    count_in_beat: int = 0,
) -> np.ndarray:
    """Fast per-frame overlay: blends vertical playhead band + cursor + scrubber knob + MM:SS readout."""
    frame = state_canvas.copy()
    sg: SheetTabGeometry = page_data["sheet_geom"]

    # 1. Playhead Cursor on Sheet Music + TAB
    if not is_count_in and (sg.beat_start - 1e-4 <= playhead_beat <= sg.beat_end + 1e-4):
        px = int(round(sg.beat_to_x(playhead_beat)))
        x0 = max(0, px - 15)
        x1 = min(LAYOUT_W, px + 15)
        y0, y1 = sg.band_top, sg.band_bot
        band = np.array(THEME.playhead_band_bgr, dtype=np.float32).reshape(1, 1, 3)
        roi = frame[y0:y1, x0:x1].astype(np.float32)
        frame[y0:y1, x0:x1] = np.clip(roi * 0.65 + band * 0.35, 0, 255).astype(np.uint8)
        cv2.line(frame, (px, y0), (px, y1), THEME.playhead_bgr, 3, cv2.LINE_AA)
        tri_top = np.array([[px, y0 + 8], [px - 8, y0 - 3], [px + 8, y0 - 3]], dtype=np.int32)
        tri_bot = np.array([[px, y1 - 8], [px - 8, y1 + 3], [px + 8, y1 + 3]], dtype=np.int32)
        cv2.fillPoly(frame, [tri_top], THEME.playhead_bgr, cv2.LINE_AA)
        cv2.fillPoly(frame, [tri_bot], THEME.playhead_bgr, cv2.LINE_AA)
    elif is_count_in:
        px = int(round(sg.beat_to_x(0.0)))
        cv2.line(frame, (px, sg.band_top), (px, sg.band_bot), THEME.playhead_bgr, 3, cv2.LINE_AA)
        draw_pill_badge(
            frame, (px + 75, sg.y_tab_top - 26), f"COUNT {count_in_beat}",
            fill_bgr=THEME.playhead_badge_fill, border_bgr=THEME.playhead_bgr, text_bgr=THEME.ink_black,
            role="display", font_size=16, pad_x=12, pad_y=4,
        )

    # 2. Scrubber Progress & Time Readout
    sx0, sx1, sy = page_data["scrub"]
    frac = 0.0 if is_count_in else max(0.0, min(1.0, playhead_beat / 704.0))
    px_s = int(round(sx0 + frac * (sx1 - sx0)))
    cv2.line(frame, (sx0, sy), (px_s, sy), THEME.playhead_bgr, 5, cv2.LINE_AA)
    cv2.circle(frame, (px_s, sy), 9, THEME.playhead_badge_fill, -1, cv2.LINE_AA)
    cv2.circle(frame, (px_s, sy), 9, THEME.playhead_bgr, 3, cv2.LINE_AA)

    time_lbl = f"{_format_mmss(t_sec)} / {_format_mmss(page_data['total_dur_s'])}"
    FONTS.draw_text(
        frame, time_lbl,
        (RECT_SCRUBBER[0] + RECT_SCRUBBER[2] - 104, RECT_SCRUBBER[1] + RECT_SCRUBBER[3] // 2),
        role="mono_bold", size=13, color_bgr=THEME.ink_black, anchor="mc",
    )
    return frame


def generate_video(
    out_mp4_path: str = "dickey_betts_playalong_solo.mp4",
    fps: int = 24,
    preview_only: bool = False,
) -> Dict:
    t_all = time.time()
    phrase, bar_chords, section_info_fn = compose_dickey_betts_solo()

    # Verify ffmpeg
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg executable not found on system PATH. Please install ffmpeg.")

    # 1. Synthesize Audio Master Track
    wav_path = os.path.splitext(out_mp4_path)[0] + "_master.wav"
    print(f"[1/3] Synthesizing 176-bar Southern Rock backing band + Les Paul solo audio -> {wav_path} ...")
    total_dur_s, audio_stats = synthesize_full_track(phrase, bar_chords, wav_path)
    print(f"      Audio done in {audio_stats['synth_time_s']:.2f}s | Duration={total_dur_s:.2f}s "
          f"| Band RMS={audio_stats['band_rms_db']:.1f} dBFS | Lead RMS={audio_stats['lead_rms_db']:.1f} dBFS "
          f"| Master RMS={audio_stats['master_rms_db']:.1f} dBFS | Peak={audio_stats['master_peak']:.3f}")

    # 2. Index events by bar for O(1) lookup
    events_by_bar: Dict[int, List[GuitarNoteEvent]] = {b: [] for b in range(176)}
    for ev in phrase.events:
        b_idx = int(ev.start_beat // 4.0)
        if 0 <= b_idx < 176:
            events_by_bar[b_idx].append(ev)

    spb = 60.0 / float(phrase.tempo_bpm)
    count_in_beats = 4.0
    total_frames = int(round(total_dur_s * fps)) if not preview_only else fps * 8

    # 3. Stream rendered 1920x1080 frames directly into FFmpeg
    print(f"[2/3] Streaming {total_frames} frames ({total_frames / fps:.1f}s @ {fps} fps, 1920x1080) to FFmpeg -> {out_mp4_path} ...")
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{LAYOUT_W}x{LAYOUT_H}", "-pix_fmt", "bgr24", "-r", str(fps), "-i", "-",
        "-i", wav_path,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "256k", "-ar", str(FS),
        "-shortest", "-movflags", "+faststart",
        out_mp4_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    cur_page_idx = -1
    cur_page_data: Optional[Dict] = None
    cur_state_key = None
    cur_state_canvas: Optional[np.ndarray] = None

    t_render_start = time.time()
    for fi in range(total_frames):
        t_sec = fi / float(fps)
        beat_raw = t_sec / spb
        is_count_in = beat_raw < count_in_beats
        if is_count_in:
            play_beat = 0.0
            ci_beat = min(4, int(beat_raw) + 1)
            page_idx = 0
            cur_bar = 0
            active_evs: List[GuitarNoteEvent] = []
            state_key = ("ci", page_idx, ci_beat)
        else:
            play_beat = min(703.999, beat_raw - count_in_beats)
            cur_bar = min(175, int(play_beat // 4.0))
            page_idx = cur_bar // 2
            ci_beat = 0
            active_evs = [
                ev for ev in events_by_bar[cur_bar]
                if ev.start_beat - 1e-4 <= play_beat < ev.start_beat + ev.duration_beats - 1e-4
            ]
            state_key = ("play", page_idx, cur_bar, tuple(id(e) for e in active_evs))

        if page_idx != cur_page_idx:
            cur_page_idx = page_idx
            cur_page_data = render_page_base(phrase, bar_chords, section_info_fn, page_idx, total_dur_s)
            cur_state_key = None

        if state_key != cur_state_key:
            cur_state_key = state_key
            cur_state_canvas = apply_event_state_layer(
                cur_page_data, phrase, bar_chords, cur_bar, active_evs,
                is_count_in=is_count_in, count_in_beat=ci_beat,
            )

        frame = draw_playhead_and_scrubber(
            cur_state_canvas, cur_page_data, play_beat, t_sec,
            is_count_in=is_count_in, count_in_beat=ci_beat,
        )
        proc.stdin.write(frame.tobytes())

        if (fi + 1) % (fps * 30) == 0 or fi + 1 == total_frames:
            elapsed = time.time() - t_render_start
            pct = 100.0 * (fi + 1) / total_frames
            print(f"      Progress: {fi + 1}/{total_frames} frames ({pct:.1f}%) in {elapsed:.1f}s")

    proc.stdin.close()
    stderr_txt = proc.stderr.read().decode("utf-8", errors="ignore")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg failed with exit code {rc}:\n{stderr_txt[-1500:]}")

    # Remove intermediate WAV so only final MP4 remains
    if os.path.isfile(wav_path):
        try:
            os.remove(wav_path)
        except OSError:
            pass

    file_mb = os.path.getsize(out_mp4_path) / (1024.0 * 1024.0)
    total_elapsed = time.time() - t_all
    print(f"[3/3] COMPLETE! Saved {out_mp4_path} ({file_mb:.2f} MB, {total_dur_s:.1f}s) in {total_elapsed:.1f}s.")
    return {
        "mp4_path": out_mp4_path,
        "duration_s": total_dur_s,
        "file_mb": file_mb,
        "elapsed_s": total_elapsed,
        "audio_stats": audio_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 1080p Dickey Betts Playalong Video")
    parser.add_argument("--output", "-o", default="dickey_betts_playalong_solo.mp4", help="Path to output MP4 file")
    parser.add_argument("--fps", type=int, default=24, help="Video framerate (default: 24)")
    parser.add_argument("--preview", action="store_true", help="Render only first 8 seconds for rapid verification")
    args = parser.parse_args()

    generate_video(out_mp4_path=args.output, fps=args.fps, preview_only=args.preview)


if __name__ == "__main__":
    main()
