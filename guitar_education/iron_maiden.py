#!/usr/bin/env python3
"""
iron_maiden_playalong.py
------------------------
Complete standalone Iron Maiden-style Heavy Metal Guitar Solo & Riff Playalong
Video Generator built on the `guitar_viz` daylight-theme (pure white & jet-black)
OpenCV component library.

Generates a ~5m54s (224 bars @ 152 BPM) Full-HD 1080p MP4 video featuring:
  - Synchronized Standard Sheet Music (Treble 8vb) ABOVE 6-String Color-Coded TAB
  - Live moving vertical playhead cursor & active note/fretboard/chord highlights
  - Synced Chord Progression Diagram Strip (E5, C5, D5, G5, A5, B5, B7, Em, Am...)
  - Live Synced Maple Fretboard Map (frets 0-22) with E Minor scale & finger badges
  - Loud, punchy stereo backing track (Drums + Steve Harris Galloping Bass +
    Double-Tracked Stereo Rhythm Guitars) + Expressive Lead & Twin-Harmony Guitars.

Usage:
    python3 iron_maiden_playalong.py
"""

from __future__ import annotations

import colorsys
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
import wave
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.signal import butter, lfilter

try:
    from PIL import Image, ImageDraw, ImageFont
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


# ==============================================================================
# 1. MUSIC THEORY, COLOR WHEEL, TUNINGS, SCALES & CHORD LIBRARY
# ==============================================================================

NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

# Standard guitar tuning from string 1 (top / thinnest) to string 6 (bottom / thickest)
STANDARD_TUNING = [64, 59, 55, 50, 45, 40]
TUNING_LABELS_STD = ["1 e", "2 B", "3 G", "4 D", "5 A", "6 E"]

TUNINGS: Dict[str, List[int]] = {
    "Standard (EADGBE)": [64, 59, 55, 50, 45, 40],
    "Drop D (DADGBE)": [64, 59, 55, 50, 45, 38],
    "Half-Step Down (Eb)": [63, 58, 54, 49, 44, 39],
    "DADGAD": [62, 57, 55, 50, 45, 38],
    "Open G (DGDGBD)": [62, 59, 55, 50, 43, 38],
}

SHARP_ORDER_LETTERS = ["F", "C", "G", "D", "A", "E", "B"]
FLAT_ORDER_LETTERS = ["B", "E", "A", "D", "G", "C", "F"]

TREBLE_SHARP_STEPS = [10, 7, 11, 8, 5, 9, 6]   # F5, C5, G5, D5, A4, E5, B4
TREBLE_FLAT_STEPS = [6, 9, 5, 8, 4, 7, 3]     # B4, E5, A4, D5, G4, C5, F4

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
        (240.0, 204.0), (270.0, 228.0), (300.0, 268.0), (330.0, 322.0),
        (360.0, 360.0),
    ]
    d = ryb_deg % 360.0
    for i in range(len(anchors) - 1):
        x0, y0 = anchors[i]
        x1, y1 = anchors[i + 1]
        if x0 <= d <= x1:
            t = (d - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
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
        s = 0.56
        v = 0.99
        rgb_fill = (255, 255, 255)
        while s >= 0.20:
            r, g, b = [int(round(c * 255)) for c in colorsys.hsv_to_rgb(hsv_h, s, v)]
            rgb_fill = (r, g, b)
            if contrast_ratio_with_black(rgb_fill) >= 8.0:
                break
            s -= 0.02
        br, bg, bb = [int(round(c * 255)) for c in colorsys.hsv_to_rgb(hsv_h, 0.86, 0.74)]
        sr, sg, sb = [int(round(c * 255)) for c in colorsys.hsv_to_rgb(hsv_h, 0.22, 0.99)]
        swatches.append(
            ColorSwatch(
                name=NOTE_NAMES_SHARP[pc],
                fill_bgr=_rgb_to_bgr(rgb_fill),
                border_bgr=_rgb_to_bgr((br, bg, bb)),
                soft_bgr=_rgb_to_bgr((sr, sg, sb)),
                hue_deg=ryb_deg,
            )
        )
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
        octave = (midi // 12) - 1
        return f"{name}{octave}"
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


def midi_to_treble_staff_position(
    sounding_midi: int,
    key_sig: str = "C",
    prefer_flats: Optional[bool] = None,
) -> Tuple[int, str]:
    written_midi = sounding_midi + 12
    if prefer_flats is None:
        prefer_flats = KEY_SIGNATURES.get(key_sig, 0) < 0

    octave = (written_midi // 12) - 1
    pc = written_midi % 12
    letter_idx, note_acc = (PC_TO_DIATONIC_FLAT[pc] if prefer_flats else PC_TO_DIATONIC_SHARP[pc])
    letter_name = "CDEFGAB"[letter_idx]
    step = (octave - 4) * 7 + letter_idx

    key_map = key_accidental_map(key_sig)
    key_acc = key_map[letter_name]

    if note_acc == key_acc:
        shown_acc = ""
    elif note_acc == "" and key_acc != "":
        shown_acc = "n"
    else:
        shown_acc = note_acc
    return step, shown_acc


def find_fretboard_positions(
    target_pcs: List[int],
    tuning: List[int] = STANDARD_TUNING,
    fret_min: int = 0,
    fret_max: int = 22,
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
    "C": ChordVoicing("C Major", [None, 3, 2, 0, 1, 0], [0, 3, 2, 0, 1, 0], 0, "R - 3 - 5", 1, None, "D - D U - U D U"),
    "G": ChordVoicing("G Major", [3, 2, 0, 0, 3, 3], [2, 1, 0, 0, 3, 4], 7, "R - 3 - 5", 1, None, "D - D U - U D U"),
    "D": ChordVoicing("D Major", [None, None, 0, 2, 3, 2], [0, 0, 0, 1, 3, 2], 2, "R - 3 - 5", 1, None, "D D U U D U"),
    "A": ChordVoicing("A Major", [None, 0, 2, 2, 2, 0], [0, 0, 1, 2, 3, 0], 9, "R - 3 - 5", 1, None, "D - D U - U D U"),
    "E": ChordVoicing("E Major", [0, 2, 2, 1, 0, 0], [0, 2, 3, 1, 0, 0], 4, "R - 3 - 5", 1, None, "D - D U D U"),
    "F": ChordVoicing("F Major", [1, 3, 3, 2, 1, 1], [1, 3, 4, 2, 1, 1], 5, "R - 3 - 5", 1, (1, 0, 5), "D - D U - U D U"),
    "Am": ChordVoicing("A Minor", [None, 0, 2, 2, 1, 0], [0, 0, 2, 3, 1, 0], 9, "R - b3 - 5", 1, None, "D - D U - U D U"),
    "Em": ChordVoicing("E Minor", [0, 2, 2, 0, 0, 0], [0, 2, 3, 0, 0, 0], 4, "R - b3 - 5", 1, None, "D - D U - U D U"),
    "Dm": ChordVoicing("D Minor", [None, None, 0, 2, 3, 1], [0, 0, 0, 2, 3, 1], 2, "R - b3 - 5", 1, None, "D D U U D U"),
    "Bm": ChordVoicing("B Minor", [None, 2, 4, 4, 3, 2], [0, 1, 3, 4, 2, 1], 11, "R - b3 - 5", 2, (2, 1, 5), "D - D U D U"),
    "B5": ChordVoicing("B5 Power", [None, 2, 4, 4, None, None], [0, 1, 3, 4, 0, 0], 11, "R - 5", 1, None, "D D D D (P.M.)"),
    "B7": ChordVoicing("B7", [None, 2, 1, 2, 0, 2], [0, 2, 1, 3, 0, 4], 11, "R - 3 - 5 - b7", 1, None, "D - D U - U D U"),
    "A5": ChordVoicing("A5 Power", [None, 0, 2, 2, None, None], [0, 0, 1, 3, 0, 0], 9, "R - 5", 1, None, "D D D D (P.M.)"),
    "E5": ChordVoicing("E5 Power", [0, 2, 2, None, None, None], [0, 1, 3, 0, 0, 0], 4, "R - 5", 1, None, "D D D D (P.M.)"),
    "D5": ChordVoicing("D5 Power", [None, None, 0, 2, 3, None], [0, 0, 0, 1, 3, 0], 2, "R - 5", 1, None, "D D D D (P.M.)"),
    "C5": ChordVoicing("C5 Power", [None, 3, 5, 5, None, None], [0, 1, 3, 4, 0, 0], 0, "R - 5", 3, None, "D D D D (P.M.)"),
    "G5": ChordVoicing("G5 Power", [3, 5, 5, None, None, None], [1, 3, 4, 0, 0, 0], 7, "R - 5", 3, None, "D D D D (P.M.)"),
}


@dataclass
class GuitarNoteEvent:
    start_beat: float
    duration_beats: float
    string_idx: int          # 0 = high e (string 1), 5 = low E (string 6)
    fret: int                # 0..24 (-1 = muted percussive X)
    technique: str = ""
    target_fret: Optional[int] = None
    finger: Optional[int] = None
    chord_label: str = ""
    cue: str = ""

    def sounding_midi(self, tuning: List[int] = STANDARD_TUNING) -> int:
        f = max(0, self.fret)
        return fret_to_midi(self.string_idx, f, tuning)


@dataclass
class GuitarPhrase:
    title: str
    subtitle: str = ""
    tempo_bpm: int = 152
    time_sig: Tuple[int, int] = (4, 4)
    key_sig: str = "Em"
    prefer_flats: Optional[bool] = None
    tuning: List[int] = field(default_factory=lambda: list(STANDARD_TUNING))
    tuning_name: str = "Standard (EADGBE)"
    events: List[GuitarNoteEvent] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)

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
        bars = max(1, int(math.ceil((end - 1e-6) / bpb)))
        return bars * bpb


# ==============================================================================
# 2. DAYLIGHT THEME, CROSS-PLATFORM FONT MANAGER & DRAWING PRIMITIVES
# ==============================================================================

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
        # macOS
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        # Linux
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        # Windows
        "C:/Windows/Fonts/arialbd.ttf",
    ],
    "display_med": [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ],
    "sans": [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ],
    "sans_semi": [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ],
    "sans_bold": [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ],
    "mono": [
        "/System/Library/Fonts/Supplemental/Courier New.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "C:/Windows/Fonts/cour.ttf",
    ],
    "mono_bold": [
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "C:/Windows/Fonts/courbd.ttf",
    ],
    "serif": [
        "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
        "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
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
            req = urllib.request.Request(
                css_url, headers={"User-Agent": "Mozilla/4.0 (compatible; MSIE 6.0; Windows NT 5.1)"}
            )
            with urllib.request.urlopen(req, timeout=2.5) as resp:
                css_text = resp.read().decode("utf-8", errors="ignore")
            m = re.search(r"url\((https://fonts\.gstatic\.com/[^)]+\.ttf)\)", css_text)
            if not m:
                return None
            ttf_url = m.group(1)
            req2 = urllib.request.Request(ttf_url, headers={"User-Agent": "Mozilla/4.0"})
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
        if key in self._pil_cache:
            return self._pil_cache[key]
        path = self.resolve_font_path(role)
        if path:
            font = ImageFont.truetype(path, int(size))
        else:
            try:
                font = ImageFont.load_default(size=int(size))
            except TypeError:
                font = ImageFont.load_default()
        self._pil_cache[key] = font
        return font

    def measure_text(self, text: str, role: str = "sans", size: int = 20) -> Tuple[int, int]:
        if not text:
            return (0, 0)
        if HAS_PIL:
            font = self.get_pil_font(role, size)
            dummy = Image.new("L", (10, 10))
            draw = ImageDraw.Draw(dummy)
            bbox = draw.textbbox((0, 0), text, font=font)
            return max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
        scale = size / 24.0
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, max(1, int(round(scale * 1.5))))
        return w, h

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
            d_draw = ImageDraw.Draw(dummy)
            bbox = d_draw.textbbox((0, 0), text, font=font)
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

            patch_w = ix1 - ix0
            patch_h = iy1 - iy0
            mask_img = Image.new("L", (patch_w, patch_h), 0)
            m_draw = ImageDraw.Draw(mask_img)
            m_draw.text(
                (pad - bbox[0] + (ox - int(np.floor(ox))), pad - bbox[1] + (oy - int(np.floor(oy)))),
                text, font=font, fill=255,
            )
            alpha = np.array(mask_img, dtype=np.float32) / 255.0

            sub_alpha = alpha[(cy0 - iy0):(cy1 - iy0), (cx0 - ix0):(cx1 - ix0)][..., None]
            roi = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
            col = np.array(color_bgr, dtype=np.float32).reshape(1, 1, 3)
            blended = roi * (1.0 - sub_alpha) + col * sub_alpha
            canvas[cy0:cy1, cx0:cx1] = np.clip(blended, 0, 255).astype(np.uint8)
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


FONTS = GoogleFontManager(allow_download=True)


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

    pts = []
    if r == 0:
        pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    else:
        corners = [
            (x + w - r, y + r, -90, 0),
            (x + w - r, y + h - r, 0, 90),
            (x + r, y + h - r, 90, 180),
            (x + r, y + r, 180, 270),
        ]
        for cx, cy, a0, a1 in corners:
            for deg in np.linspace(a0, a1, 16):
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
    font_size: int = 18,
    pad_x: int = 12,
    pad_y: int = 6,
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


# ==============================================================================
# 3. VECTOR MUSIC ENGRAVING SYMBOLS
# ==============================================================================

def _eval_cubic_bezier(p0, p1, p2, p3, n: int = 24) -> np.ndarray:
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
        _eval_cubic_bezier((cx - 0.10 * s, y_g4 + 0.15 * s), (cx - 0.10 * s, y_g4 - 0.55 * s), (cx + 0.72 * s, y_g4 - 0.55 * s), (cx + 0.75 * s, y_g4 + 0.08 * s), 20),
        _eval_cubic_bezier((cx + 0.75 * s, y_g4 + 0.08 * s), (cx + 0.78 * s, y_g4 + 0.95 * s), (cx - 0.88 * s, y_g4 + 0.95 * s), (cx - 0.92 * s, y_g4 - 0.05 * s), 22),
        _eval_cubic_bezier((cx - 0.92 * s, y_g4 - 0.05 * s), (cx - 0.96 * s, y_b4 - 0.55 * s), (cx + 0.72 * s, y_d5 - 0.75 * s), (cx + 0.58 * s, y_f5 - 0.85 * s), 24),
        _eval_cubic_bezier((cx + 0.58 * s, y_f5 - 0.85 * s), (cx + 0.45 * s, y_f5 - 1.65 * s), (cx - 0.20 * s, y_f5 - 1.60 * s), (cx - 0.22 * s, y_f5 - 0.75 * s), 18),
        _eval_cubic_bezier((cx - 0.22 * s, y_f5 - 0.75 * s), (cx - 0.20 * s, y_d5 + 0.2 * s), (cx + 0.14 * s, y_g4 + 0.6 * s), (cx + 0.20 * s, staff_bottom_y + 1.15 * s), 26),
        _eval_cubic_bezier((cx + 0.20 * s, staff_bottom_y + 1.15 * s), (cx + 0.24 * s, staff_bottom_y + 1.80 * s), (cx - 0.58 * s, staff_bottom_y + 1.75 * s), (cx - 0.62 * s, staff_bottom_y + 1.25 * s), 16),
    ]

    thick_main = max(2, int(round(s * 0.16)))
    thick_spine = max(2, int(round(s * 0.13)))
    for i, pts in enumerate(segs):
        th = thick_main if i in (0, 1, 2, 3) else thick_spine
        cv2.polylines(canvas, [pts], False, color_bgr, th, cv2.LINE_AA)

    dot_r = max(3, int(round(s * 0.22)))
    cv2.circle(canvas, (int(round(cx - 0.56 * s)), int(round(staff_bottom_y + 1.22 * s))), dot_r, color_bgr, -1, cv2.LINE_AA)

    if show_8vb:
        FONTS.draw_text(
            canvas, "8", (cx - 0.05 * s, staff_bottom_y + 2.05 * s), role="serif",
            size=max(12, int(round(s * 0.85))), color_bgr=color_bgr, anchor="mc",
        )


def draw_accidental(
    canvas: np.ndarray,
    kind: str,
    cx: float,
    cy: float,
    staff_sp: float,
    color_bgr: Tuple[int, int, int] = THEME.ink_black,
) -> None:
    if not kind:
        return
    s = float(staff_sp)
    lw = max(1, int(round(s * 0.10)))
    bar_lw = max(2, int(round(s * 0.20)))

    if kind == "#":
        dx = 0.22 * s
        dy = 0.72 * s
        cv2.line(canvas, (int(cx - dx), int(cy - dy)), (int(cx - dx), int(cy + dy)), color_bgr, lw, cv2.LINE_AA)
        cv2.line(canvas, (int(cx + dx), int(cy - dy - 0.1 * s)), (int(cx + dx), int(cy + dy - 0.1 * s)), color_bgr, lw, cv2.LINE_AA)
        cv2.line(canvas, (int(cx - 0.44 * s), int(cy - 0.15 * s)), (int(cx + 0.44 * s), int(cy - 0.34 * s)), color_bgr, bar_lw, cv2.LINE_AA)
        cv2.line(canvas, (int(cx - 0.44 * s), int(cy + 0.32 * s)), (int(cx + 0.44 * s), int(cy + 0.13 * s)), color_bgr, bar_lw, cv2.LINE_AA)
    elif kind == "b":
        sx = int(round(cx - 0.20 * s))
        cv2.line(canvas, (sx, int(round(cy - 1.15 * s))), (sx, int(round(cy + 0.45 * s))), color_bgr, lw + 1, cv2.LINE_AA)
        pts1 = _eval_cubic_bezier((sx, cy - 0.10 * s), (sx + 0.55 * s, cy - 0.55 * s), (sx + 0.65 * s, cy + 0.18 * s), (sx, cy + 0.45 * s), 16)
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
    rx = 0.66 * s
    ry = 0.46 * s
    ix, iy = int(round(cx)), int(round(cy))

    if active:
        cv2.ellipse(canvas, (ix, iy), (int(round(rx + 6)), int(round(ry + 6))), -20.0, 0, 360, THEME.playhead_bgr, 3, cv2.LINE_AA)

    if is_muted:
        d = int(round(0.48 * s))
        cv2.line(canvas, (ix - d, iy - d), (ix + d, iy + d), THEME.ink_black, 3, cv2.LINE_AA)
        cv2.line(canvas, (ix - d, iy + d), (ix + d, iy - d), THEME.ink_black, 3, cv2.LINE_AA)
        return (rx, ry)

    if is_harmonic:
        pts = np.array([
            [ix, int(round(cy - ry * 1.1))],
            [int(round(cx + rx * 1.05)), iy],
            [ix, int(round(cy + ry * 1.1))],
            [int(round(cx - rx * 1.05)), iy],
        ], dtype=np.int32)
        cv2.fillPoly(canvas, [pts], fill_bgr, cv2.LINE_AA)
        cv2.polylines(canvas, [pts], True, THEME.ink_black, 2, cv2.LINE_AA)
        return (rx, ry)

    is_hollow = duration_beats >= 1.99
    if is_hollow:
        cv2.ellipse(canvas, (ix, iy), (int(round(rx)), int(round(ry))), -20.0, 0, 360, fill_bgr, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (ix, iy), (int(round(rx * 0.58)), int(round(ry * 0.44))), -20.0, 0, 360, THEME.bg_white, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (ix, iy), (int(round(rx)), int(round(ry))), -20.0, 0, 360, THEME.ink_black, 2, cv2.LINE_AA)
    else:
        cv2.ellipse(canvas, (ix, iy), (int(round(rx)), int(round(ry))), -20.0, 0, 360, fill_bgr, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (ix, iy), (int(round(rx)), int(round(ry))), -20.0, 0, 360, THEME.ink_black, 2, cv2.LINE_AA)

    if note_label and not is_hollow:
        FONTS.draw_text(
            canvas, note_label, (cx, cy), role="sans_bold", size=max(10, int(round(s * 0.56))),
            color_bgr=THEME.ink_black, anchor="mc",
        )

    return (rx, ry)


def draw_eighth_flag(
    canvas: np.ndarray,
    stem_x: float,
    stem_tip_y: float,
    stem_up: bool,
    num_flags: int,
    staff_sp: float,
    color_bgr: Tuple[int, int, int] = THEME.ink_black,
) -> None:
    s = float(staff_sp)
    thick = max(2, int(round(s * 0.18)))
    for i in range(num_flags):
        dy = i * 0.55 * s * (1 if stem_up else -1)
        y0 = stem_tip_y + dy
        if stem_up:
            pts = _eval_cubic_bezier(
                (stem_x, y0), (stem_x + 0.55 * s, y0 + 0.55 * s),
                (stem_x + 0.88 * s, y0 + 1.05 * s), (stem_x + 0.42 * s, y0 + 1.65 * s), 16,
            )
        else:
            pts = _eval_cubic_bezier(
                (stem_x, y0), (stem_x + 0.55 * s, y0 - 0.55 * s),
                (stem_x + 0.88 * s, y0 - 1.05 * s), (stem_x + 0.42 * s, y0 - 1.65 * s), 16,
            )
        cv2.polylines(canvas, [pts], False, color_bgr, thick, cv2.LINE_AA)


def draw_slur_arc(
    canvas: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    above: bool = True,
    label: str = "",
    color_bgr: Tuple[int, int, int] = THEME.ink_dark,
    thickness: int = 2,
) -> None:
    dx = max(12.0, abs(x1 - x0))
    arch = min(28.0, max(12.0, dx * 0.25)) * (-1.0 if above else 1.0)
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0 + arch
    pts = _eval_cubic_bezier((x0, y0), (x0 + (x1 - x0) * 0.28, y0 + arch), (x0 + (x1 - x0) * 0.72, y1 + arch), (x1, y1), 20)
    cv2.polylines(canvas, [pts], False, color_bgr, thickness, cv2.LINE_AA)
    if label:
        ly = cy - 10 if above else cy + 12
        FONTS.draw_text(canvas, label, (cx, ly), role="sans_bold", size=14, color_bgr=color_bgr, anchor="mc")


def draw_vibrato_wave(
    canvas: np.ndarray,
    x0: float,
    x1: float,
    y: float,
    amplitude: float = 4.0,
    period: float = 10.0,
    color_bgr: Tuple[int, int, int] = THEME.ink_dark,
) -> None:
    if x1 <= x0 + 6:
        return
    xs = np.linspace(x0, x1, max(16, int((x1 - x0) / 2.0)))
    ys = y + amplitude * np.sin((xs - x0) * (2.0 * np.pi / period))
    pts = np.stack([np.round(xs), np.round(ys)], axis=1).astype(np.int32)
    cv2.polylines(canvas, [pts], False, color_bgr, 2, cv2.LINE_AA)


def draw_bend_arrow(
    canvas: np.ndarray,
    x: float,
    y_note: float,
    y_top: float,
    label: str = "full",
    color_bgr: Tuple[int, int, int] = THEME.ink_dark,
) -> None:
    pts = _eval_cubic_bezier((x + 14, y_note), (x + 28, y_note), (x + 32, (y_note + y_top) * 0.5), (x + 32, y_top + 6), 18)
    cv2.polylines(canvas, [pts], False, color_bgr, 2, cv2.LINE_AA)
    tx, ty = int(round(x + 32)), int(round(y_top + 2))
    tri = np.array([[tx, ty], [tx - 6, ty + 10], [tx + 6, ty + 10]], dtype=np.int32)
    cv2.fillPoly(canvas, [tri], color_bgr, cv2.LINE_AA)
    if label:
        FONTS.draw_text(canvas, label, (tx, ty - 4), role="sans_bold", size=13, color_bgr=color_bgr, anchor="bc")


# ==============================================================================
# 4. UI COMPONENTS (HEADER, LEGEND, CHORDS, SHEET+TAB, FRETBOARD)
# ==============================================================================

def _active_events_at_beat(
    events: Sequence[GuitarNoteEvent], playhead_beat: Optional[float]
) -> List[GuitarNoteEvent]:
    if playhead_beat is None:
        return []
    return [
        ev for ev in events
        if ev.start_beat - 1e-4 <= playhead_beat < ev.start_beat + ev.duration_beats - 1e-4
    ]


def draw_header_banner(
    canvas: np.ndarray,
    rect: Tuple[int, int, int, int],
    phrase: GuitarPhrase,
    playhead_beat: Optional[float] = None,
    active_callout: str = "",
) -> None:
    x, y, w, h = rect
    draw_rounded_rect(canvas, (x, y, w, h), 14, fill_bgr=THEME.header_tint, border_bgr=THEME.border_light, thickness=2)

    pad_x = 24
    FONTS.draw_text(canvas, phrase.title, (x + pad_x, y + 14), role="display", size=32, color_bgr=THEME.ink_black, anchor="tl")
    if phrase.subtitle:
        FONTS.draw_text(canvas, phrase.subtitle, (x + pad_x, y + 54), role="sans", size=17, color_bgr=THEME.ink_muted, anchor="tl")

    meta_items = [
        (f"TEMPO  {phrase.tempo_bpm} BPM", (222, 240, 255), (42, 120, 200)),
        (f"KEY  {phrase.key_sig}", (252, 238, 194), (186, 134, 18)),
        (f"TIME  {phrase.time_sig[0]}/{phrase.time_sig[1]}", (226, 250, 232), (38, 152, 76)),
        (phrase.tuning_name, (242, 234, 255), (124, 64, 198)),
    ]
    cur_rx = x + w - 20
    badge_y = y + 28
    for text, fill_rgb, border_rgb in reversed(meta_items):
        tw, _ = FONTS.measure_text(text, role="sans_bold", size=15)
        bw = tw + 24
        draw_pill_badge(
            canvas, (cur_rx - bw / 2.0, badge_y), text,
            fill_bgr=(fill_rgb[2], fill_rgb[1], fill_rgb[0]),
            border_bgr=(border_rgb[2], border_rgb[1], border_rgb[0]),
            text_bgr=THEME.ink_black, role="sans_bold", font_size=15, pad_x=12, pad_y=5, border_thickness=2,
        )
        cur_rx -= bw + 10

    if playhead_beat is not None:
        bpb = phrase.beats_per_bar
        bar_num = int(playhead_beat // bpb) + 1
        beat_in_bar = (playhead_beat % bpb) + 1.0
        sec = (playhead_beat / max(1, phrase.tempo_bpm)) * 60.0
        status_text = f"BAR {bar_num}  •  BEAT {beat_in_bar:.2f}  ({sec:.2f}s)"
        if active_callout:
            status_text += f"   |   {active_callout}"
        tw, _ = FONTS.measure_text(status_text, role="mono_bold", size=15)
        bw = min(w - 40, tw + 28)
        draw_pill_badge(
            canvas, (x + w - 20 - bw / 2.0, y + h - 22), status_text,
            fill_bgr=THEME.playhead_badge_fill, border_bgr=THEME.playhead_bgr,
            text_bgr=THEME.ink_black, role="mono_bold", font_size=15, pad_x=14, pad_y=5, border_thickness=2,
        )


def draw_legend_strip(canvas: np.ndarray, rect: Tuple[int, int, int, int]) -> None:
    x, y, w, h = rect
    draw_rounded_rect(canvas, (x, y, w, h), 10, fill_bgr=THEME.panel_subtle, border_bgr=THEME.border_light, thickness=1)
    cy = y + h // 2
    cx = x + 18
    FONTS.draw_text(canvas, "NOTES:", (cx, cy), role="sans_bold", size=14, color_bgr=THEME.ink_black, anchor="ml")
    cx += 74
    for sw in NOTE_COLOR_WHEEL:
        _, _, bw, _ = draw_pill_badge(
            canvas, (cx + 22, cy), sw.name, fill_bgr=sw.fill_bgr, border_bgr=sw.border_bgr,
            text_bgr=THEME.ink_black, role="sans_bold", font_size=14, pad_x=8, pad_y=4, min_width=40, radius=7,
        )
        cx += bw + 7

    cx += 20
    cv2.line(canvas, (cx, y + 8), (cx, y + h - 8), THEME.border_medium, 2)
    cx += 20
    FONTS.draw_text(canvas, "STRINGS:", (cx, cy), role="sans_bold", size=14, color_bgr=THEME.ink_black, anchor="ml")
    cx += 86
    for idx, sw in enumerate(STRING_COLORS):
        label = TUNING_LABELS_STD[idx]
        _, _, bw, _ = draw_pill_badge(
            canvas, (cx + 28, cy), label, fill_bgr=sw.fill_bgr, border_bgr=sw.border_bgr,
            text_bgr=THEME.ink_black, role="sans_bold", font_size=14, pad_x=9, pad_y=4, min_width=52, radius=7,
        )
        cx += bw + 8

    cx += 18
    if cx + 260 < x + w:
        cv2.line(canvas, (cx, y + 8), (cx, y + h - 8), THEME.border_medium, 2)
        FONTS.draw_text(
            canvas, "H=Hammer  P=Pull  ^=Bend  /=Slide  ~~~=Vibrato  P.M.=Palm Mute",
            (cx + 16, cy), role="sans_semi", size=13, color_bgr=THEME.ink_dark, anchor="ml",
        )


def draw_chord_diagram_card(
    canvas: np.ndarray,
    rect: Tuple[int, int, int, int],
    voicing: ChordVoicing,
    tuning: List[int] = STANDARD_TUNING,
    active: bool = False,
    show_notes: bool = True,
    show_fingers: bool = True,
    show_strum: bool = True,
    compact: bool = False,
) -> None:
    x, y, w, h = rect
    border_col = THEME.playhead_bgr if active else THEME.border_light
    border_th = 4 if active else 2
    fill_col = (255, 250, 240) if active else THEME.card_bg
    draw_rounded_rect(canvas, (x, y, w, h), 14, fill_bgr=fill_col, border_bgr=border_col, thickness=border_th)

    title_sz = 20 if compact else 24
    FONTS.draw_text(
        canvas, voicing.name, (x + w / 2.0, y + (12 if compact else 18)), role="display", size=title_sz,
        color_bgr=THEME.ink_black, anchor="tc",
    )

    num_frets = 5
    grid_top = y + (62 if compact else 108)
    grid_bottom = y + h - (58 if (show_strum and voicing.strum_pattern and not compact) else 28)
    grid_h = max(86, grid_bottom - grid_top)
    grid_w = min(w - 64, int(grid_h * 0.96))
    gx0 = int(round(x + (w - grid_w) / 2.0 + 6))
    gx1 = gx0 + grid_w
    str_dx = grid_w / 5.0
    fret_dy = grid_h / float(num_frets)

    if voicing.base_fret > 1:
        FONTS.draw_text(
            canvas, f"{voicing.base_fret}fr", (gx0 - 12, grid_top + fret_dy * 0.5), role="mono_bold",
            size=15 if compact else 17, color_bgr=THEME.ink_black, anchor="mr",
        )

    for f_i in range(num_frets + 1):
        fy = int(round(grid_top + f_i * fret_dy))
        if f_i == 0 and voicing.base_fret == 1:
            cv2.line(canvas, (gx0 - 2, fy), (gx1 + 2, fy), THEME.ink_black, 6, cv2.LINE_AA)
        else:
            cv2.line(canvas, (gx0, fy), (gx1, fy), THEME.border_medium, 2, cv2.LINE_AA)

    for idx_low in range(6):
        s_idx = 5 - idx_low
        sw = get_string_swatch(s_idx)
        sx = int(round(gx0 + idx_low * str_dx))
        thick = max(1, int(round(3.5 - idx_low * 0.4)))
        cv2.line(canvas, (sx, grid_top), (sx, grid_top + int(round(grid_h))), sw.border_bgr, thick, cv2.LINE_AA)

    if voicing.barre is not None:
        b_fret, i_from, i_to = voicing.barre
        rel_f = b_fret - voicing.base_fret + 1
        if 1 <= rel_f <= num_frets:
            by = int(round(grid_top + (rel_f - 0.5) * fret_dy))
            bx0 = int(round(gx0 + i_from * str_dx))
            bx1 = int(round(gx0 + i_to * str_dx))
            cv2.line(canvas, (bx0, by), (bx1, by), (210, 215, 224), 16, cv2.LINE_AA)
            cv2.line(canvas, (bx0, by), (bx1, by), THEME.ink_dark, 2, cv2.LINE_AA)

    dot_r = max(9, min(15, int(min(str_dx, fret_dy) * 0.37)))
    for idx_low in range(6):
        s_idx = 5 - idx_low
        fret = voicing.frets_6_to_1[idx_low]
        finger = voicing.fingers_6_to_1[idx_low]
        sx = gx0 + idx_low * str_dx
        top_sym_y = grid_top - (14 if compact else 20)

        if fret is None:
            FONTS.draw_text(canvas, "X", (sx, top_sym_y), role="sans_bold", size=15 if compact else 18, color_bgr=THEME.ink_muted, anchor="mc")
            continue

        midi = fret_to_midi(s_idx, fret, tuning)
        note_sw = get_note_swatch(midi)
        note_name = midi_to_note_name(midi)

        if fret == 0:
            ring_r = max(7, dot_r - 3)
            cv2.circle(canvas, (int(round(sx)), int(round(top_sym_y))), ring_r, note_sw.fill_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(sx)), int(round(top_sym_y))), ring_r, THEME.ink_black, 2, cv2.LINE_AA)
            FONTS.draw_text(
                canvas, note_name if show_notes else "O", (sx, top_sym_y), role="sans_bold",
                size=11 if compact else 13, color_bgr=THEME.ink_black, anchor="mc",
            )
        else:
            rel_f = fret - voicing.base_fret + 1
            if 1 <= rel_f <= num_frets:
                dy = grid_top + (rel_f - 0.5) * fret_dy
                cv2.circle(canvas, (int(round(sx)), int(round(dy))), dot_r, note_sw.fill_bgr, -1, cv2.LINE_AA)
                cv2.circle(canvas, (int(round(sx)), int(round(dy))), dot_r, THEME.ink_black, 2, cv2.LINE_AA)
                label = note_name if show_notes else (str(finger) if finger > 0 else "")
                FONTS.draw_text(
                    canvas, label, (sx, dy), role="sans_bold", size=11 if compact else 14,
                    color_bgr=THEME.ink_black, anchor="mc",
                )

    str_names = ["E", "A", "D", "G", "B", "e"]
    for idx_low, sn in enumerate(str_names):
        sx = gx0 + idx_low * str_dx
        FONTS.draw_text(canvas, sn, (sx, grid_top + grid_h + 7), role="mono_bold", size=12, color_bgr=THEME.ink_muted, anchor="tc")


def draw_chord_progression_strip(
    canvas: np.ndarray,
    rect: Tuple[int, int, int, int],
    chord_slots: Sequence[Tuple[Sequence[Tuple[float, float]], str]],
    playhead_beat: Optional[float] = None,
    tuning: List[int] = STANDARD_TUNING,
) -> None:
    x, y, w, h = rect
    n = max(1, len(chord_slots))
    gap = 16
    card_w = (w - gap * (n - 1)) // n
    for i, slot in enumerate(chord_slots):
        cx = x + i * (card_w + gap)
        ranges, key = slot
        voicing = CHORD_LIBRARY.get(key)
        if voicing is None:
            continue
        is_active = (playhead_beat is not None) and any(
            b0 - 1e-4 <= playhead_beat < b1 - 1e-4 for (b0, b1) in ranges
        )
        draw_chord_diagram_card(
            canvas, (cx, y, card_w, h), voicing, tuning=tuning, active=is_active, show_notes=True,
            show_fingers=False, show_strum=False, compact=True,
        )


def draw_synced_sheet_and_tab(
    canvas: np.ndarray,
    rect: Tuple[int, int, int, int],
    phrase: GuitarPhrase,
    beat_start: float = 0.0,
    beat_end: Optional[float] = None,
    playhead_beat: Optional[float] = None,
    show_note_names_on_sheet: bool = True,
) -> None:
    x, y, w, h = rect
    if beat_end is None:
        beat_end = phrase.total_beats
    total_beats = max(1.0, beat_end - beat_start)

    draw_rounded_rect(canvas, (x, y, w, h), 14, fill_bgr=THEME.bg_white, border_bgr=THEME.border_light, thickness=2)

    header_w = 185
    lead_in_px = 36
    tail_pad_px = 34
    x_clef_area = x + 16
    x_bar_start = x + header_w
    x_music_start = x_bar_start + lead_in_px
    x_music_end = x + w - 26 - tail_pad_px
    usable_w = max(200.0, x_music_end - x_music_start)
    x_end_bar = x + w - 24

    def beat_to_x(b: float) -> float:
        return x_music_start + ((b - beat_start) / total_beats) * usable_w

    ruler_h = 34
    sheet_top_pad = 128
    staff_sp = 19.0
    y_f5 = y + ruler_h + sheet_top_pad
    y_e4 = y_f5 + 4.0 * staff_sp

    tab_sp = 29.0
    y_tab_top = y_e4 + 102
    y_tab_bottom = y_tab_top + 5.0 * tab_sp

    def step_to_y(step: int) -> float:
        return y_e4 - (step - 2) * (staff_sp * 0.5)

    def string_to_y(s_idx: int) -> float:
        return y_tab_top + s_idx * tab_sp

    px_play = None
    if playhead_beat is not None and (beat_start - 1e-4 <= playhead_beat <= beat_end + 1e-4):
        px_play = beat_to_x(playhead_beat)
        band_w = 42
        band_top = y + ruler_h + 42
        band_bot = int(round(y_tab_bottom + 42))
        draw_rounded_rect(
            canvas, (int(round(px_play - band_w / 2.0)), band_top, band_w, band_bot - band_top), 8,
            fill_bgr=THEME.playhead_band_bgr, border_bgr=None, alpha=0.58,
        )

    bpb = phrase.beats_per_bar
    b = math.floor(beat_start)
    while b <= beat_end + 1e-4:
        bx = int(round(beat_to_x(b)))
        is_bar = abs((b % bpb)) < 1e-4 or abs((b % bpb) - bpb) < 1e-4
        if is_bar:
            bar_idx = int(round(b / bpb)) + 1
            if b < beat_end - 1e-4:
                FONTS.draw_text(canvas, f"M{bar_idx}", (bx, y + 18), role="sans_bold", size=15, color_bgr=THEME.ink_black, anchor="mc")
            if b > beat_start + 1e-4 and b < beat_end - 1e-4:
                cv2.line(canvas, (bx, int(round(y_f5))), (bx, int(round(y_e4))), THEME.bar_line, 2, cv2.LINE_AA)
                cv2.line(canvas, (bx, int(round(y_tab_top))), (bx, int(round(y_tab_bottom))), THEME.bar_line, 2, cv2.LINE_AA)
        else:
            beat_num = int(round(b % bpb)) + 1
            FONTS.draw_text(canvas, str(beat_num), (bx, y + 18), role="mono", size=13, color_bgr=THEME.ink_faint, anchor="mc")
            cv2.line(canvas, (bx, int(round(y_f5 - 12))), (bx, int(round(y_tab_bottom + 14))), THEME.beat_grid, 1, cv2.LINE_AA)
        b += 1.0

    for i in range(5):
        sy = int(round(y_f5 + i * staff_sp))
        cv2.line(canvas, (x_clef_area, sy), (x_end_bar, sy), THEME.staff_line, 2, cv2.LINE_AA)

    cv2.line(canvas, (x_clef_area, int(round(y_f5))), (x_clef_area, int(round(y_tab_bottom))), THEME.bar_line, 3, cv2.LINE_AA)
    cv2.line(canvas, (x_bar_start, int(round(y_f5))), (x_bar_start, int(round(y_e4))), THEME.bar_line, 2, cv2.LINE_AA)
    cv2.line(canvas, (x_bar_start, int(round(y_tab_top))), (x_bar_start, int(round(y_tab_bottom))), THEME.bar_line, 2, cv2.LINE_AA)
    cv2.line(canvas, (x_end_bar - 6, int(round(y_f5))), (x_end_bar - 6, int(round(y_e4))), THEME.bar_line, 2, cv2.LINE_AA)
    cv2.line(canvas, (x_end_bar, int(round(y_f5))), (x_end_bar, int(round(y_e4))), THEME.bar_line, 4, cv2.LINE_AA)
    cv2.line(canvas, (x_end_bar - 6, int(round(y_tab_top))), (x_end_bar - 6, int(round(y_tab_bottom))), THEME.bar_line, 2, cv2.LINE_AA)
    cv2.line(canvas, (x_end_bar, int(round(y_tab_top))), (x_end_bar, int(round(y_tab_bottom))), THEME.bar_line, 4, cv2.LINE_AA)

    draw_treble_clef(canvas, x_clef_area + 34, y_e4, staff_sp, color_bgr=THEME.ink_black, show_8vb=True)

    ks_count = KEY_SIGNATURES.get(phrase.key_sig, 0)
    ks_x = x_clef_area + 70
    if ks_count > 0:
        for k_i in range(ks_count):
            draw_accidental(canvas, "#", ks_x + k_i * 12, step_to_y(TREBLE_SHARP_STEPS[k_i]), staff_sp, THEME.ink_black)
        ks_x += ks_count * 12 + 8
    elif ks_count < 0:
        for k_i in range(-ks_count):
            draw_accidental(canvas, "b", ks_x + k_i * 12, step_to_y(TREBLE_FLAT_STEPS[k_i]), staff_sp, THEME.ink_black)
        ks_x += (-ks_count) * 12 + 8

    ts_x = max(ks_x + 12, x_bar_start - 34)
    FONTS.draw_text(canvas, str(phrase.time_sig[0]), (ts_x, y_f5 + staff_sp * 1.0), role="serif", size=30, color_bgr=THEME.ink_black, anchor="mc")
    FONTS.draw_text(canvas, str(phrase.time_sig[1]), (ts_x, y_f5 + staff_sp * 3.0), role="serif", size=30, color_bgr=THEME.ink_black, anchor="mc")

    FONTS.draw_text(canvas, "T", (x_clef_area + 24, y_tab_top + 1.1 * tab_sp), role="display", size=24, color_bgr=THEME.ink_black, anchor="mc")
    FONTS.draw_text(canvas, "A", (x_clef_area + 24, y_tab_top + 2.5 * tab_sp), role="display", size=24, color_bgr=THEME.ink_black, anchor="mc")
    FONTS.draw_text(canvas, "B", (x_clef_area + 24, y_tab_top + 3.9 * tab_sp), role="display", size=24, color_bgr=THEME.ink_black, anchor="mc")

    for s_idx in range(6):
        sy = int(round(string_to_y(s_idx)))
        sw = get_string_swatch(s_idx)
        rail_thick = max(2, int(round(1.6 + s_idx * 0.38)))
        cv2.line(canvas, (x_clef_area + 54, sy), (x_end_bar, sy), sw.border_bgr, rail_thick, cv2.LINE_AA)
        s_label = midi_to_note_name(phrase.tuning[s_idx])
        if s_idx == 0 and s_label == "E":
            s_label = "e"
        draw_pill_badge(
            canvas, (x_bar_start - 36, sy), f"{s_idx + 1} {s_label}", fill_bgr=sw.fill_bgr,
            border_bgr=sw.border_bgr, text_bgr=THEME.ink_black, role="mono_bold", font_size=14,
            pad_x=9, pad_y=4, min_width=52, radius=7,
        )

    vis_events = [
        ev for ev in phrase.events
        if beat_start - 1e-4 <= ev.start_beat < beat_end - 1e-4
    ]
    vis_events.sort(key=lambda e: (e.start_beat, -e.string_idx))

    groups: List[Tuple[float, List[GuitarNoteEvent]]] = []
    for ev in vis_events:
        if groups and abs(groups[-1][0] - ev.start_beat) < 1e-4:
            groups[-1][1].append(ev)
        else:
            groups.append((ev.start_beat, [ev]))

    prefer_flats = phrase.prefer_flats
    if prefer_flats is None:
        prefer_flats = KEY_SIGNATURES.get(phrase.key_sig, 0) < 0

    active_set = set(id(e) for e in _active_events_at_beat(phrase.events, playhead_beat))

    last_chord_x = -999.0
    for b_pos, grp in groups:
        clabels = [e.chord_label for e in grp if e.chord_label]
        if clabels:
            gx = beat_to_x(b_pos)
            if gx - last_chord_x > 46:
                draw_pill_badge(
                    canvas, (gx, y + ruler_h + 20), clabels[0], fill_bgr=(238, 244, 255),
                    border_bgr=(110, 145, 210), text_bgr=THEME.ink_black, role="sans_bold",
                    font_size=15, pad_x=10, pad_y=4, radius=7,
                )
                last_chord_x = gx

    stem_infos = []
    for b_pos, grp in groups:
        gx = beat_to_x(b_pos)
        dur = min(e.duration_beats for e in grp)
        steps_and_accs = [
            midi_to_treble_staff_position(e.sounding_midi(phrase.tuning), phrase.key_sig, prefer_flats)
            for e in grp
        ]
        steps = [sa[0] for sa in steps_and_accs]
        avg_step = sum(steps) / len(steps)
        stem_up = avg_step < 6.0
        min_step, max_step = min(steps), max(steps)

        rx = 0.66 * staff_sp
        stem_len = 3.2 * staff_sp
        if dur >= 3.99:
            stem_x = gx
            stem_tip_y = step_to_y(max_step)
        elif stem_up:
            stem_x = gx + rx - 1.5
            stem_tip_y = step_to_y(max_step) - stem_len
        else:
            stem_x = gx - rx + 1.5
            stem_tip_y = step_to_y(min_step) + stem_len

        stem_infos.append({
            "beat": b_pos, "gx": gx, "grp": grp, "dur": dur, "steps_accs": steps_and_accs,
            "stem_up": stem_up, "stem_x": stem_x, "stem_tip_y": stem_tip_y,
            "min_step": min_step, "max_step": max_step,
        })

    beam_runs: List[List[int]] = []
    cur_run: List[int] = []
    for idx, info in enumerate(stem_infos):
        is_beamable = info["dur"] <= 0.55 and len(info["grp"]) <= 3
        if is_beamable:
            if not cur_run:
                cur_run = [idx]
            else:
                prev = stem_infos[cur_run[-1]]
                same_beat = int(prev["beat"] // 1.0) == int(info["beat"] // 1.0)
                close_in_time = (info["beat"] - prev["beat"]) <= 0.55
                if same_beat and close_in_time:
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

    beamed_indices = set(i for run in beam_runs for i in run)

    for run in beam_runs:
        avg_dir = sum(1 if stem_infos[i]["stem_up"] else -1 for i in run)
        unified_up = avg_dir >= 0
        for i in run:
            inf = stem_infos[i]
            inf["stem_up"] = unified_up
            rx = 0.66 * staff_sp
            if unified_up:
                inf["stem_x"] = inf["gx"] + rx - 1.5
                inf["stem_tip_y"] = step_to_y(inf["max_step"]) - 3.1 * staff_sp
            else:
                inf["stem_x"] = inf["gx"] - rx + 1.5
                inf["stem_tip_y"] = step_to_y(inf["min_step"]) + 3.1 * staff_sp

        if unified_up:
            target_y = min(stem_infos[i]["stem_tip_y"] for i in run)
            for i in run:
                stem_infos[i]["stem_tip_y"] = target_y
        else:
            target_y = max(stem_infos[i]["stem_tip_y"] for i in run)
            for i in run:
                stem_infos[i]["stem_tip_y"] = target_y

        x0 = stem_infos[run[0]]["stem_x"]
        x1 = stem_infos[run[-1]]["stem_x"]
        y_b = stem_infos[run[0]]["stem_tip_y"]
        cv2.line(canvas, (int(round(x0)), int(round(y_b))), (int(round(x1)), int(round(y_b))), THEME.ink_black, 6, cv2.LINE_AA)
        if any(stem_infos[i]["dur"] <= 0.30 for i in run):
            y_b2 = y_b + (9 if unified_up else -9)
            for k in range(len(run) - 1):
                if stem_infos[run[k]]["dur"] <= 0.30 or stem_infos[run[k + 1]]["dur"] <= 0.30:
                    sx0 = stem_infos[run[k]]["stem_x"]
                    sx1 = stem_infos[run[k + 1]]["stem_x"]
                    cv2.line(canvas, (int(round(sx0)), int(round(y_b2))), (int(round(sx1)), int(round(y_b2))), THEME.ink_black, 5, cv2.LINE_AA)

        tx0 = stem_infos[run[0]]["gx"]
        tx1 = stem_infos[run[-1]]["gx"]
        y_tab_rhythm = y_tab_bottom + 34
        cv2.line(canvas, (int(round(tx0)), int(round(y_tab_rhythm))), (int(round(tx1)), int(round(y_tab_rhythm))), THEME.ink_black, 5, cv2.LINE_AA)
        if any(stem_infos[i]["dur"] <= 0.30 for i in run):
            cv2.line(canvas, (int(round(tx0)), int(round(y_tab_rhythm - 7))), (int(round(tx1)), int(round(y_tab_rhythm - 7))), THEME.ink_black, 4, cv2.LINE_AA)

    if px_play is not None:
        ix = int(round(px_play))
        top_cursor_y = y + ruler_h + 42
        bot_cursor_y = int(round(y_tab_bottom + 42))
        cv2.line(canvas, (ix, top_cursor_y), (ix, bot_cursor_y), THEME.playhead_bgr, 3, cv2.LINE_AA)
        tri_top = np.array([[ix, top_cursor_y + 10], [ix - 9, top_cursor_y - 4], [ix + 9, top_cursor_y - 4]], dtype=np.int32)
        cv2.fillPoly(canvas, [tri_top], THEME.playhead_bgr, cv2.LINE_AA)
        tri_bot = np.array([[ix, bot_cursor_y - 10], [ix - 9, bot_cursor_y + 4], [ix + 9, bot_cursor_y + 4]], dtype=np.int32)
        cv2.fillPoly(canvas, [tri_bot], THEME.playhead_bgr, cv2.LINE_AA)

    prev_note_xy_by_string: Dict[int, Tuple[float, float, GuitarNoteEvent]] = {}
    for idx, inf in enumerate(stem_infos):
        gx = inf["gx"]
        grp = inf["grp"]
        dur = inf["dur"]
        stem_up = inf["stem_up"]
        stem_x = inf["stem_x"]
        stem_tip_y = inf["stem_tip_y"]

        min_s = inf["min_step"]
        max_s = inf["max_step"]
        led_half = 0.96 * staff_sp
        if min_s <= 0:
            s_cur = 0
            while s_cur >= min_s:
                if s_cur % 2 == 0:
                    ly = int(round(step_to_y(s_cur)))
                    cv2.line(canvas, (int(round(gx - led_half)), ly), (int(round(gx + led_half)), ly), THEME.staff_line, 2, cv2.LINE_AA)
                s_cur -= 2
        if max_s >= 12:
            s_cur = 12
            while s_cur <= max_s:
                ly = int(round(step_to_y(s_cur)))
                cv2.line(canvas, (int(round(gx - led_half)), ly), (int(round(gx + led_half)), ly), THEME.staff_line, 2, cv2.LINE_AA)
                s_cur += 2

        if dur < 3.99:
            base_step = inf["min_step"] if stem_up else inf["max_step"]
            base_y = step_to_y(base_step)
            cv2.line(
                canvas, (int(round(stem_x)), int(round(base_y))), (int(round(stem_x)), int(round(stem_tip_y))),
                THEME.ink_black, 2, cv2.LINE_AA,
            )
            if idx not in beamed_indices and dur <= 0.55:
                n_flags = 2 if dur <= 0.30 else 1
                draw_eighth_flag(canvas, stem_x, stem_tip_y, stem_up, n_flags, staff_sp, THEME.ink_black)

        y_tab_r_top = y_tab_bottom + 14
        y_tab_r_bot = y_tab_bottom + 34
        if dur < 3.99:
            if dur >= 1.99:
                y_tab_r_top = y_tab_bottom + 20
            cv2.line(canvas, (int(round(gx)), int(round(y_tab_r_top))), (int(round(gx)), int(round(y_tab_r_bot))), THEME.ink_dark, 2, cv2.LINE_AA)
            if idx not in beamed_indices and dur <= 0.55:
                n_flags = 2 if dur <= 0.30 else 1
                draw_eighth_flag(canvas, gx, y_tab_r_bot, False, n_flags, 10.0, THEME.ink_dark)

        sorted_pairs = sorted(zip(grp, inf["steps_accs"]), key=lambda p: p[1][0])
        prev_step = None
        acc_offset_count = 0
        for ev, (step, shown_acc) in sorted_pairs:
            midi = ev.sounding_midi(phrase.tuning)
            sw = get_note_swatch(midi)
            is_act = id(ev) in active_set
            note_name = midi_to_note_name(midi, prefer_flats=prefer_flats)

            nx = gx
            if prev_step is not None and abs(step - prev_step) == 1:
                nx = gx + 1.25 * 0.66 * staff_sp * (1 if stem_up else -1)
            prev_step = step
            ny = step_to_y(step)

            if shown_acc:
                ax = gx - 1.35 * staff_sp - acc_offset_count * 12
                draw_accidental(canvas, shown_acc, ax, ny, staff_sp, THEME.ink_black)
                acc_offset_count += 1

            draw_notehead(
                canvas, nx, ny, staff_sp, fill_bgr=sw.fill_bgr, border_bgr=sw.border_bgr,
                duration_beats=ev.duration_beats, is_harmonic=(ev.technique == "harmonic"),
                is_muted=(ev.fret < 0), active=is_act,
                note_label=(note_name if show_note_names_on_sheet else ""),
            )

            if abs(ev.duration_beats - 1.5) < 0.05 or abs(ev.duration_beats - 0.75) < 0.05 or abs(ev.duration_beats - 3.0) < 0.05:
                dot_y = ny - (0.3 * staff_sp if step % 2 == 0 else 0.0)
                cv2.circle(canvas, (int(round(nx + 0.98 * staff_sp)), int(round(dot_y))), 4, THEME.ink_black, -1, cv2.LINE_AA)

            ty = string_to_y(ev.string_idx)
            fret_str = "X" if ev.fret < 0 else str(ev.fret)
            if ev.technique == "harmonic":
                fret_str = f"<{fret_str}>"

            if is_act:
                draw_rounded_rect(
                    canvas, (int(round(gx - 22)), int(round(ty - 17)), 44, 34), 10, fill_bgr=None,
                    border_bgr=THEME.playhead_bgr, thickness=3,
                )

            draw_pill_badge(
                canvas, (gx, ty), fret_str, fill_bgr=sw.fill_bgr,
                border_bgr=THEME.ink_black if is_act else sw.border_bgr, text_bgr=THEME.ink_black,
                role="mono_bold", font_size=18, pad_x=9, pad_y=4,
                border_thickness=3 if is_act else 2, min_width=32, radius=8,
            )

            if ev.technique in ("bend_full", "bend_half"):
                lbl = "full" if ev.technique == "bend_full" else "1/2"
                draw_bend_arrow(canvas, gx + 4, ty, y_tab_top - 16, label=lbl, color_bgr=THEME.ink_black)
            elif ev.technique == "vibrato":
                vx1 = min(x_end_bar - 10, beat_to_x(ev.start_beat + ev.duration_beats) - 8)
                draw_vibrato_wave(canvas, gx + 20, vx1, y_tab_top - 18, amplitude=4.0, period=11.0, color_bgr=THEME.ink_black)
            elif ev.technique in ("slide_up", "slide_down") and ev.target_fret is not None:
                sx_end = gx + 34
                dy = -9 if ev.technique == "slide_up" else 9
                cv2.line(canvas, (int(round(gx + 18)), int(round(ty - dy * 0.4))), (int(round(sx_end)), int(round(ty + dy))), THEME.ink_black, 3, cv2.LINE_AA)
            elif ev.technique in ("hammer", "pull"):
                prev_info = prev_note_xy_by_string.get(ev.string_idx)
                if prev_info is not None:
                    px0, py0, _ = prev_info
                    lbl = "H" if ev.technique == "hammer" else "P"
                    draw_slur_arc(canvas, px0 + 8, py0 - 14, gx - 8, ty - 14, above=True, label=lbl, color_bgr=THEME.ink_black, thickness=2)
                    prev_step_s, _ = midi_to_treble_staff_position(prev_info[2].sounding_midi(phrase.tuning), phrase.key_sig, prefer_flats)
                    draw_slur_arc(canvas, px0 + 4, step_to_y(prev_step_s) - 16, nx - 4, ny - 16, above=True, label="", color_bgr=THEME.ink_dark, thickness=2)
            elif ev.technique == "palm_mute":
                FONTS.draw_text(canvas, "P.M.", (gx, y_tab_top - 18), role="sans_bold", size=12, color_bgr=THEME.ink_black, anchor="mc")

            if ev.cue:
                FONTS.draw_text(canvas, ev.cue, (gx, y_tab_bottom + 46), role="sans_bold", size=14, color_bgr=THEME.ink_dark, anchor="tc")

            prev_note_xy_by_string[ev.string_idx] = (gx, ty, ev)


def draw_fretboard_visualizer(
    canvas: np.ndarray,
    rect: Tuple[int, int, int, int],
    tuning: List[int] = STANDARD_TUNING,
    fret_min: int = 0,
    fret_max: int = 22,
    active_events: Optional[Sequence[GuitarNoteEvent]] = None,
    context_events: Optional[Sequence[GuitarNoteEvent]] = None,
    scale_positions: Optional[Sequence[Tuple[int, int, int]]] = None,
    scale_degree_map: Optional[Dict[int, str]] = None,
    title: str = "GUITAR FRETBOARD POSITION MAP",
    show_note_names: bool = True,
    prefer_flats: bool = False,
) -> None:
    x, y, w, h = rect
    draw_rounded_rect(canvas, (x, y, w, h), 14, fill_bgr=THEME.card_bg, border_bgr=THEME.border_light, thickness=2)

    FONTS.draw_text(canvas, title, (x + 22, y + 14), role="sans_bold", size=16, color_bgr=THEME.ink_black, anchor="tl")
    if active_events:
        act_parts = []
        for ev in active_events[:3]:
            if ev.fret >= 0:
                m_a = ev.sounding_midi(tuning)
                n_a = midi_to_note_name(m_a, prefer_flats=prefer_flats, with_octave=True)
                f_part = f"Fret {ev.fret}" + (f" (Finger {ev.finger})" if ev.finger else "")
                act_parts.append(f"{n_a}: Str {ev.string_idx + 1}, {f_part}")
        if act_parts:
            hdr_badge = "ACTIVE  •  " + "   |   ".join(act_parts)
            tw_h, _ = FONTS.measure_text(hdr_badge, role="mono_bold", size=14)
            draw_pill_badge(
                canvas, (x + w - 24 - (tw_h + 24) / 2.0, y + 23), hdr_badge,
                fill_bgr=THEME.playhead_badge_fill, border_bgr=THEME.playhead_bgr,
                text_bgr=THEME.ink_black, role="mono_bold", font_size=14, pad_x=12, pad_y=5, border_thickness=2, radius=8,
            )

    neck_x0 = x + 115
    neck_x1 = x + w - 28
    neck_y0 = y + 54
    neck_y1 = y + h - 42
    neck_w = max(200, neck_x1 - neck_x0)
    neck_h = max(120, neck_y1 - neck_y0)

    nut_w = 46 if fret_min == 0 else 0
    fret_weights = [1.0 / (1.0 + 0.035 * (f - 1)) for f in range(max(1, fret_min), fret_max + 1)]
    tot_w = sum(fret_weights)
    avail_w = neck_w - nut_w

    fret_left_x: Dict[int, float] = {}
    fret_right_x: Dict[int, float] = {}
    cur_fx = float(neck_x0)
    if fret_min == 0:
        fret_left_x[0] = cur_fx
        cur_fx += nut_w
        fret_right_x[0] = cur_fx
    for idx_f, f in enumerate(range(max(1, fret_min), fret_max + 1)):
        fw = (fret_weights[idx_f] / tot_w) * avail_w
        fret_left_x[f] = cur_fx
        cur_fx += fw
        fret_right_x[f] = cur_fx

    def fret_center_x(f: int) -> float:
        f_clamped = max(fret_min, min(fret_max, f))
        return 0.5 * (fret_left_x[f_clamped] + fret_right_x[f_clamped])

    fretted_x0 = int(round(neck_x0 + nut_w))
    draw_rounded_rect(
        canvas, (fretted_x0, neck_y0, neck_x1 - fretted_x0, neck_h), 8, fill_bgr=THEME.fretboard_wood,
        border_bgr=THEME.fretboard_border, thickness=2,
    )

    for f in range(max(1, fret_min), fret_max + 1):
        if f in (3, 5, 7, 9, 12, 15, 17, 19, 21):
            fx0 = int(round(fret_left_x[f])) + 2
            fx1 = int(round(fret_right_x[f])) - 2
            cv2.rectangle(canvas, (fx0, neck_y0 + 2), (fx1, neck_y1 - 2), THEME.fretboard_wood_alt, -1)

    mid_y = (neck_y0 + neck_y1) / 2.0
    inlay_r = max(7, min(11, int(neck_h * 0.045)))
    for f in range(max(1, fret_min), fret_max + 1):
        cx_f = int(round(fret_center_x(f)))
        if f in (3, 5, 7, 9, 15, 17, 19, 21):
            cv2.circle(canvas, (cx_f, int(round(mid_y))), inlay_r, THEME.fretboard_inlay, -1, cv2.LINE_AA)
        elif f == 12:
            cv2.circle(canvas, (cx_f, int(round(neck_y0 + neck_h * 0.28))), inlay_r, THEME.fretboard_inlay, -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx_f, int(round(neck_y0 + neck_h * 0.72))), inlay_r, THEME.fretboard_inlay, -1, cv2.LINE_AA)

    if fret_min == 0:
        cv2.rectangle(canvas, (int(round(fret_right_x[0] - 4)), neck_y0 - 2), (int(round(fret_right_x[0] + 4)), neck_y1 + 2), THEME.fretboard_nut, -1)
        FONTS.draw_text(canvas, "0", (fret_center_x(0), neck_y1 + 18), role="mono_bold", size=16, color_bgr=THEME.ink_black, anchor="mc")

    for f in range(max(1, fret_min), fret_max + 1):
        wx = int(round(fret_right_x[f]))
        cv2.line(canvas, (wx, neck_y0), (wx, neck_y1), THEME.fretboard_wire, 3, cv2.LINE_AA)
        is_marker = f in (3, 5, 7, 9, 12, 15, 17, 19, 21)
        FONTS.draw_text(
            canvas, str(f), (fret_center_x(f), neck_y1 + 18),
            role="mono_bold" if is_marker else "mono",
            size=16 if is_marker else 14,
            color_bgr=THEME.ink_black if is_marker else THEME.ink_muted,
            anchor="mc",
        )

    pad_str = max(18, int(neck_h * 0.095))
    str_span = neck_h - 2 * pad_str

    def s_to_y(s_idx: int) -> float:
        return neck_y0 + pad_str + (s_idx / 5.0) * str_span

    for s_idx in range(6):
        sy = int(round(s_to_y(s_idx)))
        sw = get_string_swatch(s_idx)
        thick = max(2, int(round(1.6 + s_idx * 0.55)))
        cv2.line(canvas, (neck_x0, sy), (neck_x1, sy), sw.border_bgr, thick, cv2.LINE_AA)
        s_note = midi_to_note_name(tuning[s_idx], prefer_flats=prefer_flats)
        if s_idx == 0 and s_note == "E":
            s_note = "e"
        draw_pill_badge(
            canvas, (x + 56, sy), f"{s_idx + 1} {s_note}", fill_bgr=sw.fill_bgr, border_bgr=sw.border_bgr,
            text_bgr=THEME.ink_black, role="mono_bold", font_size=15, pad_x=10, pad_y=4, min_width=64, radius=8,
        )

    drawn_context = set()
    if scale_positions:
        for s_idx, f, m in scale_positions:
            if not (fret_min <= f <= fret_max):
                continue
            drawn_context.add((s_idx, f))
            cx = fret_center_x(f)
            cy = s_to_y(s_idx)
            sw = get_note_swatch(m)
            is_root = (scale_degree_map is not None and scale_degree_map.get(m % 12) == "R")
            r = 15 if is_root else 13
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), r, sw.fill_bgr if is_root else sw.soft_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), r, THEME.ink_black if is_root else sw.border_bgr, 3 if is_root else 2, cv2.LINE_AA)
            lbl = midi_to_note_name(m, prefer_flats=prefer_flats)
            if scale_degree_map and not show_note_names:
                lbl = scale_degree_map.get(m % 12, lbl)
            FONTS.draw_text(canvas, lbl, (cx, cy), role="sans_bold", size=12, color_bgr=THEME.ink_black, anchor="mc")

    if context_events:
        for ev in context_events:
            if ev.fret < fret_min or ev.fret > fret_max:
                continue
            if (ev.string_idx, ev.fret) in drawn_context:
                continue
            drawn_context.add((ev.string_idx, ev.fret))
            cx = fret_center_x(ev.fret)
            cy = s_to_y(ev.string_idx)
            m = ev.sounding_midi(tuning)
            sw = get_note_swatch(m)
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), 12, sw.soft_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), 12, sw.border_bgr, 2, cv2.LINE_AA)
            lbl = midi_to_note_name(m, prefer_flats=prefer_flats)
            FONTS.draw_text(canvas, lbl, (cx, cy), role="sans_bold", size=11, color_bgr=THEME.ink_black, anchor="mc")

    if active_events:
        for ev in active_events:
            if ev.fret < 0:
                continue
            f = max(fret_min, min(fret_max, ev.fret))
            cx = fret_center_x(f)
            cy = s_to_y(ev.string_idx)
            m = ev.sounding_midi(tuning)
            sw = get_note_swatch(m)
            note_txt = midi_to_note_name(m, prefer_flats=prefer_flats, with_octave=True)

            if ev.technique in ("slide_up", "slide_down") and ev.target_fret is not None:
                tx = fret_center_x(ev.target_fret)
                cv2.arrowedLine(
                    canvas, (int(round(cx)), int(round(cy))), (int(round(tx)), int(round(cy))),
                    THEME.playhead_bgr, 4, cv2.LINE_AA, tipLength=0.22
                )
            elif ev.technique in ("bend_full", "bend_half"):
                arrow_dy = -26 if ev.string_idx >= 2 else 26
                cv2.arrowedLine(
                    canvas, (int(round(cx)), int(round(cy))), (int(round(cx)), int(round(cy + arrow_dy))),
                    THEME.playhead_bgr, 4, cv2.LINE_AA, tipLength=0.35
                )

            cv2.circle(canvas, (int(round(cx)), int(round(cy))), 22, THEME.playhead_bgr, 3, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), 17, sw.fill_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), 17, THEME.ink_black, 3, cv2.LINE_AA)
            FONTS.draw_text(canvas, note_txt, (cx, cy), role="sans_bold", size=13, color_bgr=THEME.ink_black, anchor="mc")

            if ev.finger and ev.finger > 0:
                fx_b = int(round(cx + 16))
                fy_b = int(round(cy - 14))
                cv2.circle(canvas, (fx_b, fy_b), 9, THEME.playhead_badge_fill, -1, cv2.LINE_AA)
                cv2.circle(canvas, (fx_b, fy_b), 9, THEME.playhead_bgr, 2, cv2.LINE_AA)
                FONTS.draw_text(canvas, str(ev.finger), (fx_b, fy_b), role="mono_bold", size=11, color_bgr=THEME.ink_black, anchor="mc")


# ==============================================================================
# 5. IRON MAIDEN-STYLE 224-BAR EPIC COMPOSITION (E MINOR @ 152 BPM = 5m 54s)
# ==============================================================================

def build_iron_maiden_epic() -> Tuple[GuitarPhrase, List[str]]:
    """
    Build a 224-bar (896-beat, ~5m54s @ 152 BPM) Iron Maiden-style Heavy Metal epic
    in E Minor with 8 distinct musical sections:
      1. Bars   1-16 : The Trooper's Charge (Gallop Intro & Main Theme)
      2. Bars  17-32 : Hallowed Harmony (Twin-Lead Motif)
      3. Bars  33-64 : Powerslave Riffing (Driving Verse & Pre-Chorus)
      4. Bars  65-96 : Solo I - Adrian Smith Melodic Cry
      5. Bars  97-128: Solo II - Dave Murray Legato Storm
      6. Bars 129-160: Solo III - Neoclassical Harmonic Minor Duel
      7. Bars 161-192: The Phantom Breakdown & Gallop Build-Up
      8. Bars 193-224: Grand Finale Solo & Twin-Lead Outro
    """
    events: List[GuitarNoteEvent] = []
    bar_chords: List[str] = ["Em"] * 224

    def add(b: float, dur: float, s: int, f: int, tech: str = "", target: Optional[int] = None,
            finger: Optional[int] = None, chord: str = "", cue: str = "") -> None:
        events.append(GuitarNoteEvent(
            start_beat=round(b, 4), duration_beats=round(dur, 4),
            string_idx=s, fret=f, technique=tech, target_fret=target,
            finger=finger, chord_label=chord, cue=cue,
        ))

    def gallop_bar(bar_idx: int, s: int, root_f: int, chord_lbl: str, accent_s: int = 4, accent_f: int = 2,
                   cue: str = "") -> None:
        b0 = bar_idx * 4.0
        bar_chords[bar_idx] = chord_lbl
        fg_root = 1 if root_f > 0 else 0
        add(b0 + 0.0, 0.5, s, root_f, finger=fg_root, chord=chord_lbl, cue=cue)
        add(b0 + 0.5, 0.25, s, root_f, tech="palm_mute", finger=fg_root)
        add(b0 + 0.75, 0.25, s, root_f, tech="palm_mute", finger=fg_root)

        add(b0 + 1.0, 0.5, s, root_f, tech="palm_mute", finger=fg_root)
        add(b0 + 1.5, 0.25, s, root_f, tech="palm_mute", finger=fg_root)
        add(b0 + 1.75, 0.25, s, root_f, tech="palm_mute", finger=fg_root)

        add(b0 + 2.0, 0.5, s, root_f, finger=fg_root)
        add(b0 + 2.0, 0.5, accent_s, accent_f, finger=3)
        add(b0 + 2.5, 0.25, s, root_f, tech="palm_mute", finger=fg_root)
        add(b0 + 2.75, 0.25, s, root_f, tech="palm_mute", finger=fg_root)

        add(b0 + 3.0, 0.5, s, root_f, tech="palm_mute", finger=fg_root)
        add(b0 + 3.5, 0.5, accent_s, accent_f, finger=3)

    # --------------------------------------------------------------------------
    # SECTION 1 (Bars 0..15): THE TROOPER'S CHARGE - Gallop Intro & Main Theme
    # --------------------------------------------------------------------------
    intro_prog = [
        "E5", "E5", "C5", "D5", "E5", "E5", "C5", "B5",
        "E5", "E5", "C5", "D5", "G5", "D5", "C5", "B5",
    ]
    for i in range(16):
        ch = intro_prog[i]
        b0 = i * 4.0
        bar_chords[i] = ch
        cue = "Gallop Intro" if i == 0 else ("Main Theme" if i == 8 else "")
        if i < 8:
            if ch == "E5":
                gallop_bar(i, 5, 0, "E5", 4, 2, cue=cue)
            elif ch == "C5":
                gallop_bar(i, 4, 3, "C5", 3, 5, cue=cue)
            elif ch == "D5":
                gallop_bar(i, 4, 5, "D5", 3, 7, cue=cue)
            else:
                gallop_bar(i, 4, 2, "B5", 3, 4, cue=cue)
        else:
            mel = [
                [(0.0, 1.0, 1, 5, "vibrato", 1), (1.0, 0.5, 1, 7, "hammer", 3), (1.5, 0.5, 1, 8, "", 4),
                 (2.0, 1.0, 0, 7, "vibrato", 1), (3.0, 0.5, 0, 8, "", 2), (3.5, 0.5, 0, 7, "pull", 1)],
                [(0.0, 1.0, 1, 8, "vibrato", 4), (1.0, 0.5, 1, 7, "", 3), (1.5, 0.5, 1, 5, "pull", 1),
                 (2.0, 2.0, 2, 7, "vibrato", 3)],
                [(0.0, 1.0, 1, 8, "", 4), (1.0, 0.5, 1, 10, "slide_up", 3), (1.5, 0.5, 0, 7, "", 1),
                 (2.0, 1.0, 0, 10, "vibrato", 4), (3.0, 0.5, 0, 8, "", 2), (3.5, 0.5, 0, 7, "pull", 1)],
                [(0.0, 1.0, 1, 10, "bend_full", 3), (1.0, 1.0, 1, 8, "", 1),
                 (2.0, 2.0, 1, 7, "vibrato", 1)],
            ]
            pat = mel[i % 4]
            for idx_n, (off, dur, st, fr, tc, fg) in enumerate(pat):
                add(b0 + off, dur, st, fr, tech=tc,
                    target=(fr + 2 if "bend" in tc or "slide" in tc else None),
                    finger=fg, chord=ch if idx_n == 0 else "", cue=cue if idx_n == 0 else "")

    # --------------------------------------------------------------------------
    # SECTION 2 (Bars 16..31): HALLOWED HARMONY - Twin-Lead Motif
    # --------------------------------------------------------------------------
    harm_prog = [
        "Em", "G5", "D5", "C5", "Em", "G5", "Am", "B7",
        "Em", "D5", "C5", "G5", "Am", "C5", "D5", "B7",
    ]
    for i in range(16):
        bi = 16 + i
        b0 = bi * 4.0
        ch = harm_prog[i]
        bar_chords[bi] = ch
        cue = "Twin Harmony" if i == 0 else ""
        if i % 4 == 0:
            add(b0 + 0.0, 1.0, 2, 9, finger=1, chord=ch, cue=cue)
            add(b0 + 1.0, 0.5, 2, 11, tech="hammer", finger=3)
            add(b0 + 1.5, 0.5, 1, 8, finger=1)
            add(b0 + 2.0, 1.0, 1, 10, tech="vibrato", finger=3)
            add(b0 + 3.0, 0.5, 1, 8, finger=1)
            add(b0 + 3.5, 0.5, 2, 11, finger=3)
        elif i % 4 == 1:
            add(b0 + 0.0, 1.5, 1, 12, tech="vibrato", finger=4, chord=ch)
            add(b0 + 1.5, 0.5, 1, 10, finger=2)
            add(b0 + 2.0, 0.5, 1, 8, tech="pull", finger=1)
            add(b0 + 2.5, 0.5, 2, 11, finger=3)
            add(b0 + 3.0, 1.0, 2, 9, tech="vibrato", finger=1)
        elif i % 4 == 2:
            add(b0 + 0.0, 0.5, 0, 7, finger=1, chord=ch)
            add(b0 + 0.5, 0.5, 0, 8, tech="hammer", finger=2)
            add(b0 + 1.0, 0.5, 0, 10, finger=4)
            add(b0 + 1.5, 0.5, 0, 8, tech="pull", finger=2)
            add(b0 + 2.0, 1.0, 0, 12, tech="vibrato", finger=4)
            add(b0 + 3.0, 0.5, 0, 10, finger=2)
            add(b0 + 3.5, 0.5, 0, 8, finger=1)
        else:
            add(b0 + 0.0, 1.0, 1, 12, tech="bend_full", target=14, finger=3, chord=ch)
            add(b0 + 1.0, 0.5, 1, 10, finger=1)
            add(b0 + 1.5, 0.5, 2, 12, finger=3)
            add(b0 + 2.0, 1.0, 2, 11, finger=2)
            add(b0 + 3.0, 1.0, 2, 8, tech="vibrato", finger=1)

    # --------------------------------------------------------------------------
    # SECTION 3 (Bars 32..63): POWERSLAVE RIFFING - Driving Verse & Pre-Chorus
    # --------------------------------------------------------------------------
    verse_prog = ["E5", "E5", "G5", "D5", "C5", "D5", "E5", "B5"] * 4
    for i in range(32):
        bi = 32 + i
        b0 = bi * 4.0
        ch = verse_prog[i]
        bar_chords[bi] = ch
        cue = "Verse Riff" if i == 0 else ("Pre-Chorus" if i == 16 else "")
        if i % 8 in (0, 1):
            add(b0 + 0.0, 0.5, 5, 0, finger=0, chord=ch, cue=cue)
            add(b0 + 0.0, 0.5, 4, 2, finger=1)
            add(b0 + 0.5, 0.25, 5, 0, tech="palm_mute", finger=0)
            add(b0 + 0.75, 0.25, 5, 0, tech="palm_mute", finger=0)
            add(b0 + 1.0, 0.5, 4, 7, finger=3)
            add(b0 + 1.5, 0.5, 4, 5, finger=1)
            add(b0 + 2.0, 0.5, 5, 0, tech="palm_mute", finger=0)
            add(b0 + 2.5, 0.25, 5, 0, tech="palm_mute", finger=0)
            add(b0 + 2.75, 0.25, 5, 0, tech="palm_mute", finger=0)
            add(b0 + 3.0, 0.5, 4, 4, finger=1)
            add(b0 + 3.5, 0.5, 4, 5, finger=2)
        elif i % 8 == 2:
            gallop_bar(bi, 5, 3, "G5", 4, 5)
        elif i % 8 == 3:
            gallop_bar(bi, 4, 5, "D5", 3, 7)
        elif i % 8 == 4:
            gallop_bar(bi, 4, 3, "C5", 3, 5)
        elif i % 8 == 5:
            gallop_bar(bi, 4, 5, "D5", 3, 7)
        elif i % 8 == 6:
            add(b0 + 0.0, 0.5, 3, 9, finger=3, chord=ch)
            add(b0 + 0.5, 0.5, 3, 7, finger=1)
            add(b0 + 1.0, 0.5, 4, 10, finger=4)
            add(b0 + 1.5, 0.5, 4, 9, finger=3)
            add(b0 + 2.0, 0.5, 4, 7, finger=1)
            add(b0 + 2.5, 0.5, 4, 9, tech="hammer", finger=3)
            add(b0 + 3.0, 1.0, 3, 9, tech="vibrato", finger=3)
        else:
            add(b0 + 0.0, 1.0, 4, 2, finger=1, chord="B5")
            add(b0 + 0.0, 1.0, 3, 4, finger=3)
            add(b0 + 1.0, 0.5, 3, 4, finger=1)
            add(b0 + 1.5, 0.5, 2, 4, finger=1)
            add(b0 + 2.0, 0.5, 2, 5, finger=2)
            add(b0 + 2.5, 0.5, 2, 8, finger=4)
            add(b0 + 3.0, 1.0, 1, 7, tech="vibrato", finger=3)

    # --------------------------------------------------------------------------
    # SECTION 4 (Bars 64..95): SOLO I - ADRIAN SMITH MELODIC CRY
    # --------------------------------------------------------------------------
    solo1_prog = ["Em", "Em", "C5", "D5", "G5", "D5", "Am", "B7"] * 4
    for i in range(32):
        bi = 64 + i
        b0 = bi * 4.0
        ch = solo1_prog[i]
        bar_chords[bi] = ch
        cue = "Solo I: Melodic" if i == 0 else ("Peak Bend!" if i == 16 else "")
        phrase_idx = i % 8
        if phrase_idx == 0:
            add(b0 + 0.0, 1.5, 2, 14, tech="bend_full", target=16, finger=3, chord=ch, cue=cue)
            add(b0 + 1.5, 0.5, 2, 12, finger=1)
            add(b0 + 2.0, 1.0, 3, 14, tech="vibrato", finger=3)
            add(b0 + 3.0, 0.5, 2, 12, finger=1)
            add(b0 + 3.5, 0.5, 2, 14, tech="hammer", finger=3)
        elif phrase_idx == 1:
            add(b0 + 0.0, 1.0, 1, 15, tech="bend_full", target=17, finger=3, chord=ch)
            add(b0 + 1.0, 1.0, 1, 15, finger=3)
            add(b0 + 2.0, 0.5, 1, 12, finger=1)
            add(b0 + 2.5, 0.5, 2, 14, finger=3)
            add(b0 + 3.0, 1.0, 2, 12, tech="vibrato", finger=1)
        elif phrase_idx == 2:
            add(b0 + 0.0, 0.5, 1, 13, finger=2, chord=ch)
            add(b0 + 0.5, 0.5, 1, 12, tech="pull", finger=1)
            add(b0 + 1.0, 0.5, 2, 14, finger=3)
            add(b0 + 1.5, 0.5, 2, 12, finger=1)
            add(b0 + 2.0, 2.0, 1, 13, tech="vibrato", finger=2)
        elif phrase_idx == 3:
            add(b0 + 0.0, 0.5, 1, 15, tech="slide_up", target=17, finger=3, chord=ch)
            add(b0 + 0.5, 0.5, 1, 17, finger=3)
            add(b0 + 1.0, 0.5, 0, 15, finger=1)
            add(b0 + 1.5, 0.5, 0, 17, finger=3)
            add(b0 + 2.0, 2.0, 0, 19, tech="vibrato", finger=4)
        elif phrase_idx == 4:
            add(b0 + 0.0, 0.5, 0, 17, finger=3, chord=ch)
            add(b0 + 0.5, 0.5, 0, 15, tech="pull", finger=1)
            add(b0 + 1.0, 0.5, 1, 17, finger=3)
            add(b0 + 1.5, 0.5, 1, 15, tech="pull", finger=1)
            add(b0 + 2.0, 1.0, 0, 15, tech="vibrato", finger=1)
            add(b0 + 3.0, 0.5, 1, 17, finger=3)
            add(b0 + 3.5, 0.5, 1, 15, finger=1)
        elif phrase_idx == 5:
            add(b0 + 0.0, 1.5, 0, 17, tech="bend_full", target=19, finger=3, chord=ch)
            add(b0 + 1.5, 0.5, 0, 15, finger=1)
            add(b0 + 2.0, 1.0, 1, 15, tech="vibrato", finger=1)
            add(b0 + 3.0, 0.5, 2, 14, finger=2)
            add(b0 + 3.5, 0.5, 2, 12, finger=1)
        elif phrase_idx == 6:
            add(b0 + 0.0, 0.5, 3, 14, finger=3, chord=ch)
            add(b0 + 0.5, 0.5, 2, 12, finger=1)
            add(b0 + 1.0, 0.5, 2, 14, tech="hammer", finger=3)
            add(b0 + 1.5, 0.5, 1, 13, finger=2)
            add(b0 + 2.0, 1.0, 1, 15, tech="bend_full", target=17, finger=3)
            add(b0 + 3.0, 1.0, 1, 13, tech="vibrato", finger=2)
        else:
            add(b0 + 0.0, 1.0, 1, 12, finger=1, chord=ch)
            add(b0 + 1.0, 1.0, 2, 14, tech="bend_half", target=15, finger=3)
            add(b0 + 2.0, 1.0, 2, 11, finger=1)
            add(b0 + 3.0, 1.0, 2, 8, tech="vibrato", finger=1)

    # --------------------------------------------------------------------------
    # SECTION 5 (Bars 96..127): SOLO II - DAVE MURRAY LEGATO STORM
    # --------------------------------------------------------------------------
    solo2_prog = ["E5", "C5", "Am", "B7"] * 8
    for i in range(32):
        bi = 96 + i
        b0 = bi * 4.0
        ch = solo2_prog[i]
        bar_chords[bi] = ch
        cue = "Solo II: Legato" if i == 0 else ("High Shred!" if i == 16 else "")
        p = i % 4
        if p == 0:
            for k in range(4):
                bk = b0 + k * 1.0
                if k % 2 == 0:
                    add(bk + 0.0, 0.25, 0, 15, finger=4, chord=ch if k == 0 else "", cue=cue if k == 0 else "")
                    add(bk + 0.25, 0.25, 0, 12, tech="pull", finger=1)
                    add(bk + 0.5, 0.25, 1, 15, finger=4)
                    add(bk + 0.75, 0.25, 1, 12, tech="pull", finger=1)
                else:
                    add(bk + 0.0, 0.25, 1, 15, finger=4)
                    add(bk + 0.25, 0.25, 1, 12, tech="pull", finger=1)
                    add(bk + 0.5, 0.25, 2, 14, finger=3)
                    add(bk + 0.75, 0.25, 2, 12, tech="pull", finger=1)
        elif p == 1:
            notes_asc = [
                (0.0, 2, 12, 1, ""), (0.25, 2, 14, 3, "hammer"), (0.5, 1, 12, 1, ""), (0.75, 1, 13, 2, "hammer"),
                (1.0, 1, 15, 4, "hammer"), (1.25, 0, 12, 1, ""), (1.5, 0, 14, 2, "hammer"), (1.75, 0, 15, 3, "hammer"),
                (2.0, 0, 17, 3, "slide_up"), (2.5, 0, 19, 4, ""), (3.0, 0, 17, 2, ""), (3.5, 0, 15, 1, "pull"),
            ]
            for idx_n, (off, st, fr, fg, tc) in enumerate(notes_asc):
                dur = 0.25 if off < 2.0 else 0.5
                add(b0 + off, dur, st, fr, tech=tc, target=(19 if tc == "slide_up" else None),
                    finger=fg, chord=ch if idx_n == 0 else "")
        elif p == 2:
            add(b0 + 0.0, 0.25, 0, 19, finger=4, chord=ch)
            add(b0 + 0.25, 0.25, 0, 17, tech="pull", finger=2)
            add(b0 + 0.5, 0.25, 0, 15, tech="pull", finger=1)
            add(b0 + 0.75, 0.25, 0, 17, tech="hammer", finger=2)
            add(b0 + 1.0, 0.25, 0, 20, finger=4)
            add(b0 + 1.25, 0.25, 0, 19, tech="pull", finger=3)
            add(b0 + 1.5, 0.25, 0, 17, tech="pull", finger=1)
            add(b0 + 1.75, 0.25, 1, 20, finger=4)
            add(b0 + 2.0, 1.0, 1, 17, tech="vibrato", finger=2)
            add(b0 + 3.0, 0.5, 1, 15, finger=1)
            add(b0 + 3.5, 0.5, 1, 17, tech="hammer", finger=3)
        else:
            add(b0 + 0.0, 1.5, 0, 19, tech="bend_full", target=21, finger=3, chord=ch)
            add(b0 + 1.5, 0.5, 0, 17, finger=1)
            add(b0 + 2.0, 2.0, 0, 19, tech="vibrato", finger=3)

    # --------------------------------------------------------------------------
    # SECTION 6 (Bars 128..159): SOLO III - NEOCLASSICAL HARMONIC MINOR DUEL
    # --------------------------------------------------------------------------
    hm_prog = ["Em", "Am", "B7", "Em"] * 8
    for i in range(32):
        bi = 128 + i
        b0 = bi * 4.0
        ch = hm_prog[i]
        bar_chords[bi] = ch
        cue = "Harmonic Minor" if i == 0 else ("Pedal Duel!" if i == 16 else "")
        p = i % 4
        if p == 0:
            seq = [
                (0.0, 12, 1), (0.25, 15, 4), (0.5, 12, 1), (0.75, 14, 3),
                (1.0, 12, 1), (1.25, 11, 1), (1.5, 12, 2), (1.75, 14, 4),
                (2.0, 12, 1), (2.25, 15, 4), (2.5, 12, 1), (2.75, 17, 4),
                (3.0, 12, 1), (3.25, 19, 4), (3.5, 17, 2), (3.75, 15, 1),
            ]
            for idx_n, (off, fr, fg) in enumerate(seq):
                add(b0 + off, 0.25, 0, fr, finger=fg, chord=ch if idx_n == 0 else "", cue=cue if idx_n == 0 else "")
        elif p == 1:
            add(b0 + 0.0, 0.5, 2, 14, finger=3, chord=ch)
            add(b0 + 0.5, 0.5, 1, 13, finger=2)
            add(b0 + 1.0, 0.5, 0, 12, finger=1)
            add(b0 + 1.5, 0.5, 0, 17, tech="hammer", finger=4)
            add(b0 + 2.0, 0.5, 0, 12, tech="pull", finger=1)
            add(b0 + 2.5, 0.5, 1, 13, finger=2)
            add(b0 + 3.0, 1.0, 2, 14, tech="vibrato", finger=3)
        elif p == 2:
            seq_b7 = [
                (0.0, 1, 16, 4), (0.25, 1, 13, 1), (0.5, 2, 14, 2), (0.75, 2, 11, 1),
                (1.0, 3, 13, 3), (1.25, 3, 10, 1), (1.5, 2, 11, 2), (1.75, 2, 14, 4),
                (2.0, 1, 13, 1), (2.5, 1, 16, 4), (3.0, 0, 14, 2), (3.5, 0, 15, 3),
            ]
            for idx_n, (off, st, fr, fg) in enumerate(seq_b7):
                dur = 0.25 if off < 2.0 else 0.5
                add(b0 + off, dur, st, fr, finger=fg, chord=ch if idx_n == 0 else "")
        else:
            add(b0 + 0.0, 1.0, 0, 19, tech="vibrato", finger=4, chord=ch)
            add(b0 + 1.0, 0.5, 0, 17, finger=2)
            add(b0 + 1.5, 0.5, 0, 15, tech="pull", finger=1)
            add(b0 + 2.0, 2.0, 0, 12, tech="vibrato", finger=1)

    # --------------------------------------------------------------------------
    # SECTION 7 (Bars 160..191): THE PHANTOM BREAKDOWN & GALLOP BUILD-UP
    # --------------------------------------------------------------------------
    bd_prog = ["Em", "C", "D", "B7"] * 8
    for i in range(32):
        bi = 160 + i
        b0 = bi * 4.0
        ch = bd_prog[i]
        bar_chords[bi] = ch
        if i < 16:
            cue = "Breakdown" if i == 0 else ""
            if ch == "Em":
                arp = [(0.0, 5, 0, 0), (0.5, 4, 2, 1), (1.0, 3, 2, 2), (1.5, 2, 0, 0),
                       (2.0, 1, 0, 0), (2.5, 0, 0, 0), (3.0, 1, 0, 0), (3.5, 2, 0, 0)]
            elif ch == "C":
                arp = [(0.0, 4, 3, 3), (0.5, 3, 2, 2), (1.0, 2, 0, 0), (1.5, 1, 1, 1),
                       (2.0, 0, 0, 0), (2.5, 1, 1, 1), (3.0, 2, 0, 0), (3.5, 3, 2, 2)]
            elif ch == "D":
                arp = [(0.0, 3, 0, 0), (0.5, 2, 2, 1), (1.0, 1, 3, 3), (1.5, 0, 2, 2),
                       (2.0, 0, 3, 4), (2.5, 0, 2, 2), (3.0, 1, 3, 3), (3.5, 2, 2, 1)]
            else:
                arp = [(0.0, 4, 2, 2), (0.5, 3, 1, 1), (1.0, 2, 2, 3), (1.5, 1, 0, 0),
                       (2.0, 0, 2, 4), (2.5, 1, 0, 0), (3.0, 2, 2, 3), (3.5, 3, 1, 1)]
            for idx_n, (off, st, fr, fg) in enumerate(arp):
                add(b0 + off, 0.5, st, fr, finger=fg, chord=ch if idx_n == 0 else "", cue=cue if idx_n == 0 else "")
        else:
            cue = "Build-Up!" if i == 16 else ""
            if ch == "Em":
                gallop_bar(bi, 5, 0, "E5", 4, 2, cue=cue)
            elif ch == "C":
                gallop_bar(bi, 4, 3, "C5", 3, 5, cue=cue)
            elif ch == "D":
                gallop_bar(bi, 4, 5, "D5", 3, 7, cue=cue)
            else:
                gallop_bar(bi, 4, 2, "B5", 3, 4, cue=cue)

    # --------------------------------------------------------------------------
    # SECTION 8 (Bars 192..223): GRAND FINALE SOLO & TWIN-LEAD OUTRO
    # --------------------------------------------------------------------------
    fin_prog = ["E5", "C5", "D5", "G5", "Am", "C5", "D5", "E5"] * 4
    for i in range(32):
        bi = 192 + i
        b0 = bi * 4.0
        ch = fin_prog[i]
        bar_chords[bi] = ch
        cue = "Grand Finale!" if i == 0 else ("Final Climax!" if i == 24 else "")
        if i == 31:
            add(b0 + 0.0, 4.0, 5, 0, finger=0, chord="E5", cue="FINALE!")
            add(b0 + 0.0, 4.0, 4, 2, finger=1)
            add(b0 + 0.0, 4.0, 3, 2, finger=2)
            add(b0 + 0.0, 4.0, 0, 12, tech="vibrato", finger=4)
        elif i % 4 == 0:
            add(b0 + 0.0, 1.0, 0, 12, tech="slide_up", target=15, finger=1, chord=ch, cue=cue)
            add(b0 + 1.0, 0.5, 0, 15, finger=1)
            add(b0 + 1.5, 0.5, 0, 17, tech="hammer", finger=3)
            add(b0 + 2.0, 1.0, 0, 19, tech="bend_full", target=21, finger=4)
            add(b0 + 3.0, 1.0, 0, 19, tech="vibrato", finger=4)
        elif i % 4 == 1:
            add(b0 + 0.0, 0.25, 0, 19, finger=4, chord=ch)
            add(b0 + 0.25, 0.25, 0, 17, tech="pull", finger=2)
            add(b0 + 0.5, 0.25, 0, 15, tech="pull", finger=1)
            add(b0 + 0.75, 0.25, 1, 17, finger=3)
            add(b0 + 1.0, 0.25, 1, 15, tech="pull", finger=1)
            add(b0 + 1.25, 0.25, 2, 16, finger=2)
            add(b0 + 1.5, 0.25, 2, 14, tech="pull", finger=1)
            add(b0 + 1.75, 0.25, 3, 14, finger=1)
            add(b0 + 2.0, 2.0, 2, 12, tech="vibrato", finger=1)
        elif i % 4 == 2:
            add(b0 + 0.0, 0.5, 1, 15, finger=1, chord=ch)
            add(b0 + 0.5, 0.5, 1, 17, tech="hammer", finger=3)
            add(b0 + 1.0, 0.5, 0, 15, finger=1)
            add(b0 + 1.5, 0.5, 0, 17, tech="hammer", finger=3)
            add(b0 + 2.0, 1.0, 0, 20, tech="bend_full", target=22, finger=4)
            add(b0 + 3.0, 1.0, 0, 19, tech="vibrato", finger=3)
        else:
            add(b0 + 0.0, 1.0, 0, 17, tech="vibrato", finger=3, chord=ch)
            add(b0 + 1.0, 0.5, 0, 15, finger=1)
            add(b0 + 1.5, 0.5, 1, 17, finger=3)
            add(b0 + 2.0, 2.0, 1, 15, tech="vibrato", finger=1)

    phrase = GuitarPhrase(
        title="IRON MAIDEN STYLE EPIC — E MINOR GALLOP & SOLO",
        subtitle="Twin-Lead Harmony, Steve Harris Gallops, Adrian/Dave Solos & Harmonic Minor Duel",
        tempo_bpm=152,
        time_sig=(4, 4),
        key_sig="Em",
        tuning=list(STANDARD_TUNING),
        tuning_name="Standard (EADGBE)",
        events=events,
    )
    return phrase, bar_chords


# ==============================================================================
# 6. LOUD STEREO METAL BACKING TRACK + TWIN-LEAD GUITAR SYNTHESIZER (44.1 kHz)
# ==============================================================================

CHORD_ROOT_MIDI: Dict[str, int] = {
    "E5": 40, "Em": 40,
    "G5": 43, "G": 43,
    "A5": 45, "Am": 45,
    "B5": 47, "B7": 47,
    "C5": 48, "C": 48,
    "D5": 50, "D": 50,
}


def _lowpass(sig: np.ndarray, cutoff_hz: float, sr: int = 44100, order: int = 3) -> np.ndarray:
    b, a = butter(order, min(0.95, cutoff_hz / (0.5 * sr)), btype="low")
    return lfilter(b, a, sig).astype(np.float32)


def _bandpass(sig: np.ndarray, lo_hz: float, hi_hz: float, sr: int = 44100, order: int = 2) -> np.ndarray:
    b, a = butter(order, [max(0.001, lo_hz / (0.5 * sr)), min(0.95, hi_hz / (0.5 * sr))], btype="band")
    return lfilter(b, a, sig).astype(np.float32)


def _highpass(sig: np.ndarray, cutoff_hz: float, sr: int = 44100, order: int = 2) -> np.ndarray:
    b, a = butter(order, max(0.001, cutoff_hz / (0.5 * sr)), btype="high")
    return lfilter(b, a, sig).astype(np.float32)


def _synth_drum_samples(sr: int = 44100) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(42)

    # Punchy Metal Kick: sub sweep + beater click
    n_k = int(0.22 * sr)
    tk = np.arange(n_k, dtype=np.float32) / sr
    freq_k = 50.0 + 100.0 * np.exp(-tk / 0.026)
    phase_k = 2.0 * np.pi * np.cumsum(freq_k) / sr
    kick = np.sin(phase_k) * np.exp(-tk / 0.075)
    click = _bandpass(rng.standard_normal(n_k).astype(np.float32), 1800, 4800, sr) * np.exp(-tk / 0.006)
    kick = np.tanh((kick * 1.45 + click * 0.70) * 1.3).astype(np.float32)

    # Cracking Metal Snare
    n_s = int(0.28 * sr)
    ts = np.arange(n_s, dtype=np.float32) / sr
    body_s = np.sin(2.0 * np.pi * np.cumsum(150.0 + 65.0 * np.exp(-ts / 0.018)) / sr) * np.exp(-ts / 0.068)
    noise_s = _bandpass(rng.standard_normal(n_s).astype(np.float32), 950, 8200, sr) * np.exp(-ts / 0.092)
    snare = np.tanh((body_s * 0.92 + noise_s * 1.15) * 1.35).astype(np.float32)

    # Crisp Hi-Hat / Ride Cymbal
    n_h = int(0.11 * sr)
    th = np.arange(n_h, dtype=np.float32) / sr
    hat = _highpass(rng.standard_normal(n_h).astype(np.float32), 6800, sr) * np.exp(-th / 0.030) * 0.58

    # Big Crash Cymbal
    n_c = int(1.6 * sr)
    tc = np.arange(n_c, dtype=np.float32) / sr
    crash = _bandpass(rng.standard_normal(n_c).astype(np.float32), 2600, 11500, sr) * np.exp(-tc / 0.52) * 0.70

    return {"kick": kick, "snare": snare, "hat": hat, "crash": crash}


def _place_mono(buf: np.ndarray, sample: np.ndarray, idx: int, gain: float = 1.0) -> None:
    if idx < 0 or idx >= len(buf):
        return
    end = min(len(buf), idx + len(sample))
    buf[idx:end] += sample[: end - idx] * gain


def _synth_bass_note(midi: int, dur_sec: float, sr: int = 44100) -> np.ndarray:
    n = max(64, int(dur_sec * sr))
    t = np.arange(n, dtype=np.float32) / sr
    f0 = 440.0 * (2.0 ** ((midi - 69) / 12.0))
    ph = 2.0 * np.pi * f0 * t
    # Steve Harris clanky bass: strong fundamental + 2nd/3rd/5th clank harmonics
    wave = (
        0.62 * np.sin(ph)
        + 0.35 * np.sin(2.0 * ph) * np.exp(-t / 0.25)
        + 0.22 * np.sin(3.0 * ph) * np.exp(-t / 0.14)
        + 0.16 * np.sin(5.0 * ph) * np.exp(-t / 0.055)
    )
    env = np.minimum(1.0, t / 0.004) * np.exp(-t / max(0.08, dur_sec * 0.88))
    fade_out = min(n, int(0.012 * sr))
    env[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
    return np.tanh(wave * env * 1.9).astype(np.float32)


def _synth_power_chord(root_midi: int, dur_sec: float, palm_mute: bool, detune_cents: float, sr: int = 44100) -> np.ndarray:
    n = max(64, int(dur_sec * sr))
    t = np.arange(n, dtype=np.float32) / sr
    freqs = [
        440.0 * (2.0 ** ((root_midi - 69 + detune_cents / 100.0) / 12.0)),
        440.0 * (2.0 ** ((root_midi + 7 - 69 + detune_cents / 100.0) / 12.0)),
        440.0 * (2.0 ** ((root_midi + 12 - 69 + detune_cents / 100.0) / 12.0)),
    ]
    sig = np.zeros(n, dtype=np.float32)
    for k, f in enumerate(freqs):
        w = 0.45 if k == 0 else (0.35 if k == 1 else 0.22)
        ph = 2.0 * np.pi * f * t
        s = np.zeros(n, dtype=np.float32)
        for h in range(1, 8):
            s += (1.0 / h) * np.sin(h * ph)
        sig += w * s

    decay = 0.09 if palm_mute else max(0.28, dur_sec * 1.15)
    env = np.minimum(1.0, t / 0.005) * np.exp(-t / decay)
    fade_out = min(n, int(0.012 * sr))
    env[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
    driven = np.tanh(sig * env * (3.2 if not palm_mute else 4.1))
    return _lowpass(driven, 2400.0 if palm_mute else 3500.0, sr)


def _diatonic_e_minor_harmony(midi: int) -> int:
    """Return a diatonic upper 3rd in E Minor / Harmonic Minor for Maiden twin-lead harmonies."""
    e_minor_pcs = [4, 6, 7, 9, 11, 0, 2]  # E F# G A B C D
    pc = midi % 12
    if pc == 3:  # D# harmonic minor leading tone -> F#
        return midi + 3
    if pc in e_minor_pcs:
        idx = e_minor_pcs.index(pc)
        target_pc = e_minor_pcs[(idx + 2) % 7]
        delta = (target_pc - pc) % 12
        if delta == 0:
            delta = 4
        return midi + delta
    return midi + 3


def _synth_lead_note(
    ev: GuitarNoteEvent,
    tempo_bpm: int,
    tuning: List[int],
    sr: int = 44100,
    midi_override: Optional[int] = None,
) -> np.ndarray:
    dur_sec = (ev.duration_beats / tempo_bpm) * 60.0
    n = max(64, int((dur_sec + 0.05) * sr))
    t = np.arange(n, dtype=np.float32) / sr
    base_midi = float(ev.sounding_midi(tuning) if midi_override is None else midi_override)

    midi_curve = np.full(n, base_midi, dtype=np.float32)
    if ev.technique == "bend_full":
        bend_ramp = np.clip(t / min(0.22, dur_sec * 0.55), 0.0, 1.0)
        midi_curve += 2.0 * bend_ramp
    elif ev.technique == "bend_half":
        bend_ramp = np.clip(t / min(0.18, dur_sec * 0.5), 0.0, 1.0)
        midi_curve += 1.0 * bend_ramp
    elif ev.technique in ("slide_up", "slide_down") and ev.target_fret is not None:
        delta = float(ev.target_fret - ev.fret)
        slide_ramp = np.clip((t - 0.04) / max(0.08, dur_sec * 0.65), 0.0, 1.0)
        midi_curve += delta * slide_ramp

    if ev.technique == "vibrato" or ("bend" in ev.technique and dur_sec >= 0.6):
        vib_onset = np.clip((t - 0.12) / 0.15, 0.0, 1.0)
        midi_curve += 0.24 * vib_onset * np.sin(2.0 * np.pi * 5.8 * t)

    freqs = 440.0 * (2.0 ** ((midi_curve - 69.0) / 12.0))
    phase = 2.0 * np.pi * np.cumsum(freqs) / sr

    wave_sig = np.zeros(n, dtype=np.float32)
    for h, amp in [(1, 1.0), (2, 0.58), (3, 0.36), (4, 0.22), (5, 0.14), (6, 0.08)]:
        wave_sig += amp * np.exp(-t * (0.32 * h)) * np.sin(h * phase)

    is_pm = (ev.technique == "palm_mute")
    attack = 0.012 if ev.technique in ("hammer", "pull") else 0.004
    decay = 0.10 if is_pm else max(0.38, dur_sec * 1.45)
    env = np.minimum(1.0, t / attack) * np.exp(-t / decay)
    fade_out = min(n, int(0.025 * sr))
    env[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)

    driven = np.tanh(wave_sig * env * (2.9 if not is_pm else 3.4))
    return _lowpass(driven, 2100.0 if is_pm else 4400.0, sr)


def synthesize_iron_maiden_audio(
    phrase: GuitarPhrase,
    bar_chords: List[str],
    out_wav_path: str,
    sr: int = 44100,
) -> None:
    """
    Synthesize a loud, punchy stereo Iron Maiden-style mix:
      - Metal Drums (Kick, Snare, Hats, Crash, Fills)
      - Steve Harris Clanky Galloping Bass
      - Double-Tracked Stereo Rhythm Guitars (L/R)
      - Tube-Driven Lead Guitar + Twin-Lead Harmony Guitar + Stereo Delay
    """
    total_sec = (phrase.total_beats / phrase.tempo_bpm) * 60.0 + 1.8
    total_samples = int(total_sec * sr)
    spb = 60.0 / phrase.tempo_bpm

    drums_l = np.zeros(total_samples, dtype=np.float32)
    drums_r = np.zeros(total_samples, dtype=np.float32)
    bass = np.zeros(total_samples, dtype=np.float32)
    rhy_l = np.zeros(total_samples, dtype=np.float32)
    rhy_r = np.zeros(total_samples, dtype=np.float32)
    lead = np.zeros(total_samples, dtype=np.float32)
    twin = np.zeros(total_samples, dtype=np.float32)

    kit = _synth_drum_samples(sr)
    num_bars = len(bar_chords)

    # 1. Drums + Bass + Double-Tracked Stereo Rhythm Guitars
    for b_idx in range(num_bars):
        b0 = b_idx * 4.0
        chord = bar_chords[b_idx]
        root_midi = CHORD_ROOT_MIDI.get(chord, 40)
        is_breakdown = (160 <= b_idx < 176)
        is_finale_end = (b_idx == num_bars - 1)

        if b_idx % 8 == 0:
            idx_c = int(b0 * spb * sr)
            _place_mono(drums_l, kit["crash"], idx_c, 0.78)
            _place_mono(drums_r, kit["crash"], idx_c, 0.72)

        if is_finale_end:
            idx_c = int(b0 * spb * sr)
            _place_mono(drums_l, kit["crash"], idx_c, 0.95)
            _place_mono(drums_r, kit["crash"], idx_c, 0.95)
            _place_mono(drums_l, kit["kick"], idx_c, 1.0)
            _place_mono(drums_r, kit["kick"], idx_c, 1.0)
            _place_mono(bass, _synth_bass_note(root_midi - 12, 4.0 * spb, sr), idx_c, 0.92)
            _place_mono(rhy_l, _synth_power_chord(root_midi, 4.0 * spb, False, -6.0, sr), idx_c, 0.88)
            _place_mono(rhy_r, _synth_power_chord(root_midi, 4.0 * spb, False, +6.0, sr), idx_c, 0.88)
            continue

        if is_breakdown:
            for k_b in (0.0, 1.5, 2.0):
                idx = int((b0 + k_b) * spb * sr)
                _place_mono(drums_l, kit["kick"], idx, 0.86)
                _place_mono(drums_r, kit["kick"], idx, 0.86)
            idx_sn = int((b0 + 2.0) * spb * sr)
            _place_mono(drums_l, kit["snare"], idx_sn, 0.76)
            _place_mono(drums_r, kit["snare"], idx_sn, 0.76)
            for h_b in np.arange(0.0, 4.0, 0.5):
                idx_h = int((b0 + h_b) * spb * sr)
                _place_mono(drums_l, kit["hat"], idx_h, 0.48)
                _place_mono(drums_r, kit["hat"], idx_h, 0.52)
        else:
            kick_beats = [0.0, 0.75, 1.0, 2.0, 2.75, 3.0]
            if 96 <= b_idx < 128 or b_idx >= 192:
                kick_beats = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
            for k_b in kick_beats:
                idx = int((b0 + k_b) * spb * sr)
                _place_mono(drums_l, kit["kick"], idx, 0.98)
                _place_mono(drums_r, kit["kick"], idx, 0.98)

            for s_b in (1.0, 3.0):
                idx = int((b0 + s_b) * spb * sr)
                _place_mono(drums_l, kit["snare"], idx, 1.0)
                _place_mono(drums_r, kit["snare"], idx, 0.96)

            if b_idx % 16 == 15:
                for f_b in (3.25, 3.5, 3.75):
                    idx = int((b0 + f_b) * spb * sr)
                    _place_mono(drums_l, kit["snare"], idx, 0.88)
                    _place_mono(drums_r, kit["snare"], idx, 0.90)

            for h_b in np.arange(0.0, 4.0, 0.5):
                idx_h = int((b0 + h_b) * spb * sr)
                g_h = 0.68 if (h_b % 1.0 == 0) else 0.46
                _place_mono(drums_l, kit["hat"], idx_h, g_h)
                _place_mono(drums_r, kit["hat"], idx_h, g_h * 1.05)

        if is_breakdown:
            idx0 = int(b0 * spb * sr)
            _place_mono(bass, _synth_bass_note(root_midi - 12, 3.8 * spb, sr), idx0, 0.74)
        else:
            for beat_i in range(4):
                bt = b0 + beat_i
                is_accent = (beat_i in (0, 2))
                for sub_off, sub_dur, pm in [(0.0, 0.48, not is_accent), (0.5, 0.24, True), (0.75, 0.24, True)]:
                    idx = int((bt + sub_off) * spb * sr)
                    _place_mono(bass, _synth_bass_note(root_midi - 12, sub_dur * spb, sr), idx, 0.82 if not pm else 0.68)
                    _place_mono(rhy_l, _synth_power_chord(root_midi, sub_dur * spb, pm, -6.5, sr), idx, 0.68 if not pm else 0.54)
                    _place_mono(rhy_r, _synth_power_chord(root_midi, sub_dur * spb, pm, +6.5, sr), idx, 0.68 if not pm else 0.54)

    # 2. Lead Guitar + Twin-Lead Harmony in Harmony / Duel / Finale Sections
    for ev in phrase.events:
        if ev.fret < 0:
            continue
        idx = int(ev.start_beat * spb * sr)
        note_sig = _synth_lead_note(ev, phrase.tempo_bpm, phrase.tuning, sr)
        _place_mono(lead, note_sig, idx, 0.94)

        bar_num = int(ev.start_beat // 4.0)
        is_twin_section = (16 <= bar_num < 32) or (144 <= bar_num < 160) or (208 <= bar_num < 223)
        if is_twin_section and ev.string_idx <= 2:
            harm_midi = _diatonic_e_minor_harmony(ev.sounding_midi(phrase.tuning))
            twin_sig = _synth_lead_note(ev, phrase.tempo_bpm, phrase.tuning, sr, midi_override=harm_midi)
            _place_mono(twin, twin_sig, idx, 0.72)

    # Stereo Ping-Pong Delay on Lead Guitar
    delay_s = int(spb * sr)
    lead_l = lead * 0.92 + twin * 0.35
    lead_r = lead * 0.85 + twin * 0.92
    if delay_s < total_samples:
        lead_l[delay_s:] += lead[:-delay_s] * 0.26
        d2 = int(delay_s * 1.5)
        if d2 < total_samples:
            lead_r[d2:] += lead[:-d2] * 0.20

    # 3. Loud Stereo Master Mix
    mix_l = drums_l * 0.96 + bass * 0.88 + rhy_l * 0.92 + rhy_r * 0.26 + lead_l * 1.05
    mix_r = drums_r * 0.96 + bass * 0.88 + rhy_r * 0.92 + rhy_l * 0.26 + lead_r * 1.05

    stereo = np.stack([mix_l, mix_r], axis=1)
    stereo = np.tanh(stereo * 0.85)
    peak = float(np.max(np.abs(stereo))) + 1e-6
    stereo = (stereo / peak) * 0.91

    pcm16 = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)

    with wave.open(out_wav_path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


# ==============================================================================
# 7. FAST 2-LAYER 1080p VIDEO RENDERER (STATIC 4-BAR CACHE + LIVE OVERLAY)
# ==============================================================================

def _build_page_chords(bar_chords: List[str], page_idx: int) -> List[Tuple[List[Tuple[float, float]], str]]:
    b_start = page_idx * 16.0
    slots = []
    for k in range(4):
        bi = page_idx * 4 + k
        ch = bar_chords[bi] if bi < len(bar_chords) else "Em"
        if ch not in CHORD_LIBRARY:
            ch = "Em"
        slots.append(([(b_start + k * 4.0, b_start + (k + 1) * 4.0)], ch))
    return slots


def render_playalong_video(
    phrase: GuitarPhrase,
    bar_chords: List[str],
    out_mp4_path: str,
    fps: int = 24,
    width: int = 2280,
) -> None:
    """
    Render the complete synchronized Sheet Music + TAB + Fretboard + Chord Strip
    1080p MP4 video with loud stereo audio using 4-bar static page caching + ffmpeg pipe.
    Uses 2280x1282 (~16:9 exact aspect ratio) downscaled smoothly to 1920x1080.
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            "ffmpeg not found in PATH! Install it first (macOS: `brew install ffmpeg`, "
            "Ubuntu/Debian: `sudo apt install ffmpeg`)."
        )

    margin = 20
    gap = 12
    header_h = 92
    chord_h = 192
    sheet_tab_h = 552
    fretboard_h = 250
    scrubber_h = 48
    legend_h = 52
    canvas_h = (
        margin + header_h + gap + chord_h + gap + sheet_tab_h
        + gap + fretboard_h + gap + scrubber_h + gap + legend_h + margin
    )
    if canvas_h % 2 != 0:
        canvas_h += 1

    inner_w = width - 2 * margin
    y_header = margin
    y_chords = y_header + header_h + gap
    y_sheet = y_chords + chord_h + gap
    y_fret = y_sheet + sheet_tab_h + gap
    y_scrub = y_fret + fretboard_h + gap
    y_legend = y_scrub + scrubber_h + gap

    scale_name = "Natural Minor"
    root_pc = 4  # E
    intervals, degs = SCALES[scale_name]
    scale_positions = find_fretboard_positions([(root_pc + iv) % 12 for iv in intervals], phrase.tuning, 0, 22)
    scale_deg_map = {(root_pc + iv) % 12: d for iv, d in zip(intervals, degs)}

    # Sheet+TAB X coordinate geometry (matches draw_synced_sheet_and_tab)
    header_w = 185
    lead_in_px = 36
    tail_pad_px = 34
    x_music_start = margin + header_w + lead_in_px
    x_music_end = margin + inner_w - 26 - tail_pad_px
    usable_w = max(200.0, x_music_end - x_music_start)

    # Fretboard X/Y geometry (matches draw_fretboard_visualizer)
    fret_max = 22
    neck_x0 = margin + 115
    neck_x1 = margin + inner_w - 28
    neck_y0 = y_fret + 54
    neck_y1 = y_fret + fretboard_h - 42
    neck_h = max(120, neck_y1 - neck_y0)
    nut_w = 46
    fret_weights = [1.0 / (1.0 + 0.035 * (f - 1)) for f in range(1, fret_max + 1)]
    tot_w = sum(fret_weights)
    avail_w = (neck_x1 - neck_x0) - nut_w
    fret_cx: Dict[int, float] = {0: neck_x0 + nut_w * 0.5}
    cur_fx = float(neck_x0 + nut_w)
    for idx_f, f in enumerate(range(1, fret_max + 1)):
        fw = (fret_weights[idx_f] / tot_w) * avail_w
        fret_cx[f] = cur_fx + fw * 0.5
        cur_fx += fw
    pad_str = max(18, int(neck_h * 0.095))
    str_span = neck_h - 2 * pad_str

    def s_to_y_fb(s_idx: int) -> float:
        return neck_y0 + pad_str + (s_idx / 5.0) * str_span

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = os.path.join(tmpdir, "backing_and_lead.wav")
        print("[1/3] Synthesizing loud stereo Iron Maiden backing track + twin-lead guitar...")
        t_a0 = time.time()
        synthesize_iron_maiden_audio(phrase, bar_chords, wav_path, sr=44100)
        print(f"      Audio synthesized in {time.time() - t_a0:.1f}s")

        total_sec = (phrase.total_beats / phrase.tempo_bpm) * 60.0 + 1.2
        total_frames = int(math.ceil(total_sec * fps))

        cmd = [
            ffmpeg_bin, "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{canvas_h}", "-r", str(fps), "-i", "-",
            "-i", wav_path,
            "-vf", "scale=1920:1080:flags=bilinear",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "256k",
            "-shortest",
            out_mp4_path,
        ]
        print(f"[2/3] Rendering {total_frames} frames ({total_sec:.1f}s @ {fps} fps) -> {out_mp4_path}...")
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        cached_page_idx = -1
        static_page: Optional[np.ndarray] = None
        page_chords: List[Tuple[List[Tuple[float, float]], str]] = []
        beats_per_page = 16.0  # 4 bars per page

        t_v0 = time.time()
        for f_idx in range(total_frames):
            t_sec = f_idx / float(fps)
            playhead_beat = min(phrase.total_beats - 1e-4, (t_sec * phrase.tempo_bpm) / 60.0)
            page_idx = int(playhead_beat // beats_per_page)
            b_start = page_idx * beats_per_page
            b_end = min(phrase.total_beats, b_start + beats_per_page)

            if page_idx != cached_page_idx:
                cached_page_idx = page_idx
                static_page = np.full((canvas_h, width, 3), THEME.bg_white, dtype=np.uint8)
                page_chords = _build_page_chords(bar_chords, page_idx)

                draw_header_banner(static_page, (margin, y_header, inner_w, header_h), phrase, playhead_beat=None)
                draw_chord_progression_strip(
                    static_page, (margin, y_chords, inner_w, chord_h), page_chords,
                    playhead_beat=None, tuning=phrase.tuning,
                )
                draw_synced_sheet_and_tab(
                    static_page, (margin, y_sheet, inner_w, sheet_tab_h), phrase,
                    beat_start=b_start, beat_end=b_end, playhead_beat=None, show_note_names_on_sheet=True,
                )
                draw_fretboard_visualizer(
                    static_page, (margin, y_fret, inner_w, fretboard_h), tuning=phrase.tuning,
                    fret_min=0, fret_max=22, active_events=None, context_events=None,
                    scale_positions=scale_positions, scale_degree_map=scale_deg_map,
                    title="FRETBOARD POSITION MAP  •  E Natural Minor (Aeolian)  +  Synced Active Note",
                    show_note_names=True, prefer_flats=False,
                )
                draw_legend_strip(static_page, (margin, y_legend, inner_w, legend_h))

                # Bake static timeline scrubber track + section ticks
                draw_rounded_rect(
                    static_page, (margin, y_scrub, inner_w, scrubber_h), 10,
                    fill_bgr=THEME.panel_subtle, border_bgr=THEME.border_light, thickness=1,
                )
                sb_x0, sb_x1, sb_y = margin + 24, margin + inner_w - 24, y_scrub + scrubber_h // 2 + 4
                sb_w = max(50, sb_x1 - sb_x0)
                cv2.line(static_page, (sb_x0, sb_y), (sb_x1, sb_y), THEME.border_medium, 6, cv2.LINE_AA)
                for b_tick in range(0, int(phrase.total_beats) + 1, 64):
                    bx_t = int(round(sb_x0 + (b_tick / max(1e-4, phrase.total_beats)) * sb_w))
                    cv2.line(static_page, (bx_t, sb_y - 9), (bx_t, sb_y + 9), THEME.ink_dark, 2, cv2.LINE_AA)
                    if b_tick < phrase.total_beats - 1e-4:
                        FONTS.draw_text(
                            static_page, f"Bar {b_tick // 4 + 1}", (bx_t + 5, sb_y - 12),
                            role="sans_bold", size=12, color_bgr=THEME.ink_dark, anchor="bl",
                        )

            frame = static_page.copy()
            active_events = _active_events_at_beat(phrase.events, playhead_beat)

            # 1. Active chord card border highlight
            n_ch = len(page_chords)
            gap_ch = 16
            card_w = (inner_w - gap_ch * (n_ch - 1)) // n_ch
            for c_i, (ranges, _) in enumerate(page_chords):
                if any(r0 - 1e-4 <= playhead_beat < r1 - 1e-4 for (r0, r1) in ranges):
                    cx = margin + c_i * (card_w + gap_ch)
                    draw_rounded_rect(
                        frame, (cx, y_chords, card_w, chord_h), 14,
                        fill_bgr=None, border_bgr=THEME.playhead_bgr, thickness=5,
                    )

            # 2. Live Header Beat / Bar / Note Pill
            bar_num = int(playhead_beat // 4.0) + 1
            beat_in_bar = (playhead_beat % 4.0) + 1.0
            callout = ""
            if active_events:
                ev0 = active_events[0]
                if ev0.fret >= 0:
                    m0 = ev0.sounding_midi(phrase.tuning)
                    callout = f"{midi_to_note_name(m0, with_octave=True)} [Str {ev0.string_idx + 1}, f{ev0.fret}]"
            status_txt = f"BAR {bar_num:03d}/224  •  BEAT {beat_in_bar:.1f}  ({t_sec:.1f}s)" + (f"  |  {callout}" if callout else "")
            tw_st, _ = FONTS.measure_text(status_txt, role="mono_bold", size=15)
            bw_st = min(inner_w - 40, tw_st + 28)
            draw_pill_badge(
                frame, (margin + inner_w - 20 - bw_st / 2.0, y_header + header_h - 22), status_txt,
                fill_bgr=THEME.playhead_badge_fill, border_bgr=THEME.playhead_bgr,
                text_bgr=THEME.ink_black, role="mono_bold", font_size=15, pad_x=14, pad_y=5, border_thickness=2,
            )

            # 3. Playhead Cursor across Sheet Music & TAB
            frac_p = (playhead_beat - b_start) / max(1.0, b_end - b_start)
            px_play = int(round(x_music_start + frac_p * usable_w))
            top_cur = y_sheet + 76
            bot_cur = y_sheet + sheet_tab_h - 32
            bx0, bx1 = max(0, px_play - 16), min(width, px_play + 16)
            if bx1 > bx0:
                roi_b = frame[top_cur:bot_cur, bx0:bx1]
                band_color = np.empty_like(roi_b)
                band_color[:] = THEME.playhead_band_bgr
                frame[top_cur:bot_cur, bx0:bx1] = cv2.addWeighted(band_color, 0.28, roi_b, 0.72, 0)
            cv2.line(frame, (px_play, top_cur), (px_play, bot_cur), THEME.playhead_bgr, 3, cv2.LINE_AA)
            cv2.fillPoly(frame, [np.array([[px_play, top_cur + 10], [px_play - 9, top_cur - 4], [px_play + 9, top_cur - 4]], dtype=np.int32)], THEME.playhead_bgr, cv2.LINE_AA)
            cv2.fillPoly(frame, [np.array([[px_play, bot_cur - 10], [px_play - 9, bot_cur + 4], [px_play + 9, bot_cur + 4]], dtype=np.int32)], THEME.playhead_bgr, cv2.LINE_AA)

            # 4. Active Fretboard Note Circles & Bend/Slide Arrows
            for ev in active_events:
                if ev.fret < 0:
                    continue
                f_cl = max(0, min(22, ev.fret))
                cx_fb = fret_cx[f_cl]
                cy_fb = s_to_y_fb(ev.string_idx)
                m = ev.sounding_midi(phrase.tuning)
                sw = get_note_swatch(m)
                note_txt = midi_to_note_name(m, with_octave=True)

                if ev.technique in ("slide_up", "slide_down") and ev.target_fret is not None:
                    tx = fret_cx[max(0, min(22, ev.target_fret))]
                    cv2.arrowedLine(
                        frame, (int(round(cx_fb)), int(round(cy_fb))), (int(round(tx)), int(round(cy_fb))),
                        THEME.playhead_bgr, 4, cv2.LINE_AA, tipLength=0.22,
                    )
                elif ev.technique in ("bend_full", "bend_half"):
                    ady = -26 if ev.string_idx >= 2 else 26
                    cv2.arrowedLine(
                        frame, (int(round(cx_fb)), int(round(cy_fb))), (int(round(cx_fb)), int(round(cy_fb + ady))),
                        THEME.playhead_bgr, 4, cv2.LINE_AA, tipLength=0.35,
                    )

                cv2.circle(frame, (int(round(cx_fb)), int(round(cy_fb))), 22, THEME.playhead_bgr, 3, cv2.LINE_AA)
                cv2.circle(frame, (int(round(cx_fb)), int(round(cy_fb))), 17, sw.fill_bgr, -1, cv2.LINE_AA)
                cv2.circle(frame, (int(round(cx_fb)), int(round(cy_fb))), 17, THEME.ink_black, 3, cv2.LINE_AA)
                FONTS.draw_text(frame, note_txt, (cx_fb, cy_fb), role="sans_bold", size=13, color_bgr=THEME.ink_black, anchor="mc")

                if ev.finger and ev.finger > 0:
                    fx_b, fy_b = int(round(cx_fb + 16)), int(round(cy_fb - 14))
                    cv2.circle(frame, (fx_b, fy_b), 9, THEME.playhead_badge_fill, -1, cv2.LINE_AA)
                    cv2.circle(frame, (fx_b, fy_b), 9, THEME.playhead_bgr, 2, cv2.LINE_AA)
                    FONTS.draw_text(frame, str(ev.finger), (fx_b, fy_b), role="mono_bold", size=11, color_bgr=THEME.ink_black, anchor="mc")

            # 5. Live Timeline Scrubber Progress + Dot
            sb_x0, sb_x1, sb_y = margin + 24, margin + inner_w - 24, y_scrub + scrubber_h // 2 + 4
            sb_w = max(50, sb_x1 - sb_x0)
            frac_sb = max(0.0, min(1.0, playhead_beat / max(1e-4, phrase.total_beats)))
            px_sb = int(round(sb_x0 + frac_sb * sb_w))
            cv2.line(frame, (sb_x0, sb_y), (px_sb, sb_y), THEME.playhead_bgr, 6, cv2.LINE_AA)
            cv2.circle(frame, (px_sb, sb_y), 11, THEME.playhead_badge_fill, -1, cv2.LINE_AA)
            cv2.circle(frame, (px_sb, sb_y), 11, THEME.playhead_bgr, 3, cv2.LINE_AA)

            proc.stdin.write(frame.tobytes())
            if f_idx > 0 and f_idx % 1000 == 0:
                elapsed = time.time() - t_v0
                pct = 100.0 * f_idx / total_frames
                print(f"      Encoded {f_idx}/{total_frames} frames ({pct:.0f}%) in {elapsed:.1f}s")

        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="ignore")
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed (code {ret}):\n{stderr_out[-1200:]}")
        print(f"[3/3] Done! Video saved to {out_mp4_path} in {time.time() - t_v0:.1f}s")


# ==============================================================================
# 8. MAIN ENTRYPOINT
# ==============================================================================

def main() -> None:
    out_video = "iron_maiden_solo_playalong.mp4"
    phrase, bar_chords = build_iron_maiden_epic()
    dur_s = (phrase.total_beats / phrase.tempo_bpm) * 60.0
    print(
        f"Built Iron Maiden Epic: {len(bar_chords)} bars, {len(phrase.events)} note events, "
        f"duration ~{dur_s:.1f}s ({dur_s / 60.0:.2f} min) @ {phrase.tempo_bpm} BPM"
    )
    render_playalong_video(phrase, bar_chords, out_mp4_path=out_video, fps=24, width=2280)


if __name__ == "__main__":
    main()

