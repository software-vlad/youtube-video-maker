
#!/usr/bin/env python3
"""
van_halen_playalong_video.py
----------------------------
Complete Standalone 1920x1080 Daylight-Theme Guitar Solo Playalong & Practice
Video Generator built on the `guitar_viz` OpenCV component library.

Features:
  - Embedded `guitar_viz` Daylight Theme (white canvas, jet-black ink,
    equidistant 12-note Color Wheel, 6 color-coded strings, Google Fonts + TTF fallback)
  - Synchronized Standard Sheet Music (8vb) + 6-String TAB + Tuplets (3/6) +
    Van Halen techniques (T tap, H/P legato, full/1/2 bends, slides, vibrato,
    <12> harmonics, P.H. pinch harmonics, P.M. palm mutes, w/bar whammy dives)
  - Live NOW / NEXT Chord Diagram Cards + 22-Fret Position Map + Timeline Scrubber
  - Loud 44.1 kHz Full-Band Stereo Audio (count-in sticks, kick/gated snare/cymbals/toms,
    picked bass, double-tracked Marshall rhythm guitars, 80s synth pad, Variac Brown-Sound
    lead guitar with 295 ms EVH stereo tape echo)
  - Practice options: --speed (e.g. 0.75), --movement (1..9), --preview-seconds

Requirements:
  pip install opencv-python numpy scipy pillow
  ffmpeg installed on PATH
"""

from __future__ import annotations

import argparse
import bisect
import colorsys
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import wave
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy import signal

try:
    from PIL import Image, ImageDraw, ImageFont
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


# ==============================================================================
# PART 1: guitar_viz.music_theory
# ==============================================================================

NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

# Standard guitar tuning from string 1 (top / high e) to string 6 (bottom / low E)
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
        (0.0, 0.0),      # C: Red
        (30.0, 14.0),    # C#: Red-Orange
        (60.0, 28.0),    # D: Orange
        (90.0, 42.0),    # D#: Amber
        (120.0, 56.0),   # E: Yellow
        (150.0, 88.0),   # F: Lime
        (180.0, 138.0),  # F#: Emerald Green
        (210.0, 176.0),  # G: Teal
        (240.0, 204.0),  # G#: Sky Blue
        (270.0, 228.0),  # A: Cobalt Blue
        (300.0, 268.0),  # A#: Violet
        (330.0, 322.0),  # B: Magenta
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
    "Harmonic Minor": ([0, 2, 3, 5, 7, 8, 11], ["R", "2", "b3", "4", "5", "b6", "7"]),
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
    "Am7": ChordVoicing("A Minor 7", [None, 0, 2, 0, 1, 0], [0, 0, 2, 0, 1, 0], 9, "R - b3 - 5 - b7", 1, None, "D - D U - U D U"),
    "G7": ChordVoicing("G Dominant 7", [3, 2, 0, 0, 0, 1], [3, 2, 0, 0, 0, 1], 7, "R - 3 - 5 - b7", 1, None, "D - D U D U"),
    "D7": ChordVoicing("D Dominant 7", [None, None, 0, 2, 1, 2], [0, 0, 0, 2, 1, 3], 2, "R - 3 - 5 - b7", 1, None, "D D U U D U"),
    "E7": ChordVoicing("E Dominant 7", [0, 2, 0, 1, 0, 0], [0, 2, 0, 1, 0, 0], 4, "R - 3 - 5 - b7", 1, None, "D - D U D U"),
    "E7#9": ChordVoicing("E7#9 (Hendrix)", [None, 7, 6, 7, 8, None], [0, 2, 1, 3, 4, 0], 4, "R - 3 - b7 - #9", 6, None, "D x D U x D"),
    "Cadd9": ChordVoicing("Cadd9", [None, 3, 2, 0, 3, 0], [0, 2, 1, 0, 3, 0], 0, "R - 3 - 5 - 9", 1, None, "D - D U - U D U"),
    "A5": ChordVoicing("A5 Power", [None, 0, 2, 2, None, None], [0, 0, 1, 3, 0, 0], 9, "R - 5", 1, None, "D D D D (P.M.)"),
    "E5": ChordVoicing("E5 Power", [0, 2, 2, None, None, None], [0, 1, 3, 0, 0, 0], 4, "R - 5", 1, None, "D D D D (P.M.)"),
    "D5": ChordVoicing("D5 Power", [None, None, 0, 2, 3, None], [0, 0, 0, 1, 3, 0], 2, "R - 5", 1, None, "D D D D (P.M.)"),
    "C5": ChordVoicing("C5 Power", [None, 3, 5, 5, None, None], [0, 1, 3, 4, 0, 0], 0, "R - 5", 3, None, "D D D D (P.M.)"),
    "F5": ChordVoicing("F5 Power", [1, 3, 3, None, None, None], [1, 3, 4, 0, 0, 0], 5, "R - 5", 1, None, "D D D D"),
    "G5": ChordVoicing("G5 Power", [3, 5, 5, None, None, None], [1, 3, 4, 0, 0, 0], 7, "R - 5", 3, None, "D D D D"),
    "Em7": ChordVoicing("E Minor 7", [0, 2, 2, 0, 3, 0], [0, 1, 2, 0, 3, 0], 4, "R - b3 - 5 - b7", 1, None, "D - D U - U D U"),
    "Cmaj7": ChordVoicing("C Major 7", [None, 3, 2, 0, 0, 0], [0, 3, 2, 0, 0, 0], 0, "R - 3 - 5 - 7", 1, None, "D - D U - U D U"),
    "Fmaj7": ChordVoicing("F Major 7", [None, None, 3, 2, 1, 0], [0, 0, 3, 2, 1, 0], 5, "R - 3 - 5 - 7", 1, None, "D - D U - U D U"),
}


@dataclass
class GuitarNoteEvent:
    start_beat: float
    duration_beats: float
    string_idx: int          # 0 = high e (string 1), 5 = low E (string 6)
    fret: int                # 0..24 (-1 = muted percussive X)
    technique: str = ""      # "", "bend_full", "bend_half", "vibrato", "slide_up", "slide_down", "hammer", "pull", "palm_mute", "harmonic", "tap", "pinch", "whammy", "let_ring"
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
    tempo_bpm: int = 132
    time_sig: Tuple[int, int] = (4, 4)
    key_sig: str = "Am"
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
# PART 2: guitar_viz.theme_fonts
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
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ],
    "display_med": [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ],
    "sans": [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ],
    "sans_semi": [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ],
    "sans_bold": [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ],
    "mono": [
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/freefont/FreeMono.ttf",
        "/System/Library/Fonts/Supplemental/Courier New.ttf",
    ],
    "mono_bold": [
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf",
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
    ],
    "serif": [
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf",
        "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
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
            req = urllib.request.Request(
                css_url,
                headers={"User-Agent": "Mozilla/4.0 (compatible; MSIE 6.0; Windows NT 5.1)"},
            )
            with urllib.request.urlopen(req, timeout=2.0) as resp:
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
        font = ImageFont.truetype(path, int(size)) if path else ImageFont.load_default()
        self._pil_cache[key] = font
        return font

    def measure_text(self, text: str, role: str = "sans", size: int = 20) -> Tuple[int, int]:
        if not text:
            return (0, 0)
        k = (text, role, int(size))
        if k in self._measure_cache:
            return self._measure_cache[k]
        if HAS_PIL:
            font = self.get_pil_font(role, size)
            dummy = Image.new("L", (4, 4))
            draw = ImageDraw.Draw(dummy)
            bbox = draw.textbbox((0, 0), text, font=font)
            res = (max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1]))
            if len(self._measure_cache) < 4096:
                self._measure_cache[k] = res
            return res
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
            cx0 = max(0, ix0)
            cy0 = max(0, iy0)
            cx1 = min(W, ix1)
            cy1 = min(H, iy1)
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
        corners = [
            (x + w - r, y + r, -90, 0),
            (x + w - r, y + h - r, 0, 90),
            (x + r, y + h - r, 90, 180),
            (x + r, y + r, 180, 270),
        ]
        for cx, cy, a0, a1 in corners:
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
# PART 3: guitar_viz.music_symbols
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
            canvas, "8", (cx - 0.05 * s, staff_bottom_y + 2.05 * s),
            role="serif", size=max(11, int(round(s * 0.85))), color_bgr=color_bgr, anchor="mc",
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
    rx = 0.72 * s
    ry = 0.48 * s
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
            [ix, int(round(cy - ry * 1.15))],
            [int(round(cx + rx * 1.05)), iy],
            [ix, int(round(cy + ry * 1.15))],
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
            canvas, note_label, (cx, cy), role="sans_bold", size=max(9, int(round(s * 0.60))),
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
    dx = max(10.0, abs(x1 - x0))
    arch = min(22.0, max(9.0, dx * 0.25)) * (-1.0 if above else 1.0)
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0 + arch
    pts = _eval_cubic_bezier((x0, y0), (x0 + (x1 - x0) * 0.28, y0 + arch), (x0 + (x1 - x0) * 0.72, y1 + arch), (x1, y1), 18)
    cv2.polylines(canvas, [pts], False, color_bgr, thickness, cv2.LINE_AA)
    if label:
        ly = cy - 8 if above else cy + 10
        FONTS.draw_text(canvas, label, (cx, ly), role="sans_bold", size=12, color_bgr=color_bgr, anchor="mc")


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
    pts = _eval_cubic_bezier((x + 13, y_note), (x + 25, y_note), (x + 29, (y_note + y_top) * 0.5), (x + 29, y_top + 6), 16)
    cv2.polylines(canvas, [pts], False, color_bgr, 2, cv2.LINE_AA)
    tx, ty = int(round(x + 29)), int(round(y_top + 2))
    tri = np.array([[tx, ty], [tx - 5, ty + 9], [tx + 5, ty + 9]], dtype=np.int32)
    cv2.fillPoly(canvas, [tri], color_bgr, cv2.LINE_AA)
    if label:
        FONTS.draw_text(canvas, label, (tx, ty - 3), role="sans_bold", size=12, color_bgr=color_bgr, anchor="bc")


def draw_whammy_dive(
    canvas: np.ndarray,
    x: float,
    y_note: float,
    y_bot: float,
    label: str = "w/bar",
    color_bgr: Tuple[int, int, int] = THEME.ink_dark,
) -> None:
    x1 = x + 46
    y1 = min(y_bot, y_note + 26)
    cv2.arrowedLine(
        canvas, (int(round(x + 14)), int(round(y_note))), (int(round(x1)), int(round(y1))),
        color_bgr, 2, cv2.LINE_AA, tipLength=0.25,
    )
    if label:
        FONTS.draw_text(canvas, label, (x + 28, y_note - 12), role="sans_bold", size=12, color_bgr=color_bgr, anchor="mc")


# ==============================================================================
# PART 4: guitar_viz.components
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
    effective_bpm: Optional[float] = None,
) -> None:
    x, y, w, h = rect
    draw_rounded_rect(canvas, (x, y, w, h), 14, fill_bgr=THEME.header_tint, border_bgr=THEME.border_light, thickness=2)

    pad_x = 22
    FONTS.draw_text(
        canvas, phrase.title, (x + pad_x, y + 12), role="display", size=29 if h < 105 else 34,
        color_bgr=THEME.ink_black, anchor="tl",
    )
    if phrase.subtitle:
        FONTS.draw_text(
            canvas, phrase.subtitle, (x + pad_x, y + (48 if h < 105 else 58)), role="sans_semi",
            size=16 if h < 105 else 18, color_bgr=THEME.ink_dark, anchor="tl",
        )

    bpm_val = effective_bpm if effective_bpm is not None else float(phrase.tempo_bpm)
    bpm_str = f"TEMPO  {bpm_val:.0f} BPM" if abs(bpm_val - round(bpm_val)) < 1e-3 else f"TEMPO  {bpm_val:.1f} BPM"
    meta_items = [
        (bpm_str, (222, 240, 255), (42, 120, 200)),
        (f"KEY  {phrase.key_sig}", (252, 238, 194), (186, 134, 18)),
        (f"TIME  {phrase.time_sig[0]}/{phrase.time_sig[1]}", (226, 250, 232), (38, 152, 76)),
        (phrase.tuning_name, (242, 234, 255), (124, 64, 198)),
    ]
    cur_rx = x + w - 18
    badge_y = y + (25 if h < 105 else 32)
    for text, fill_rgb, border_rgb in reversed(meta_items):
        tw, _ = FONTS.measure_text(text, role="sans_bold", size=14)
        bw = tw + 22
        draw_pill_badge(
            canvas, (cur_rx - bw / 2.0, badge_y), text,
            fill_bgr=(fill_rgb[2], fill_rgb[1], fill_rgb[0]),
            border_bgr=(border_rgb[2], border_rgb[1], border_rgb[0]),
            text_bgr=THEME.ink_black, role="sans_bold", font_size=14, pad_x=11, pad_y=5, border_thickness=2,
        )
        cur_rx -= bw + 8

    if playhead_beat is not None:
        bpb = phrase.beats_per_bar
        if playhead_beat < 0.0:
            beat_cnt = int(math.floor(playhead_beat + 4.0)) + 1
            status_text = f"COUNT-IN  •  STICK {max(1, min(4, beat_cnt))} / 4"
        else:
            bar_num = int(max(0.0, playhead_beat) // bpb) + 1
            beat_in_bar = (max(0.0, playhead_beat) % bpb) + 1.0
            sec = (max(0.0, playhead_beat) / max(1.0, bpm_val)) * 60.0
            status_text = f"BAR {bar_num:03d}  •  BEAT {beat_in_bar:.2f}  ({sec:.2f}s)"
        if active_callout:
            status_text += f"   |   {active_callout}"
        tw, _ = FONTS.measure_text(status_text, role="mono_bold", size=15)
        bw = min(w - 40, tw + 28)
        draw_pill_badge(
            canvas, (x + w - 18 - bw / 2.0, y + h - 22), status_text,
            fill_bgr=THEME.playhead_badge_fill, border_bgr=THEME.playhead_bgr,
            text_bgr=THEME.ink_black, role="mono_bold", font_size=15, pad_x=14, pad_y=5, border_thickness=2,
        )


def draw_legend_strip(
    canvas: np.ndarray,
    rect: Tuple[int, int, int, int],
) -> None:
    x, y, w, h = rect
    draw_rounded_rect(canvas, (x, y, w, h), 10, fill_bgr=THEME.panel_subtle, border_bgr=THEME.border_light, thickness=1)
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

    cx += 16
    cv2.line(canvas, (cx, cy - 12), (cx, cy + 12), THEME.border_medium, 2)
    cx += 16
    FONTS.draw_text(canvas, "STRINGS:", (cx, cy), role="sans_bold", size=13, color_bgr=THEME.ink_black, anchor="ml")
    cx += 78
    for idx, sw in enumerate(STRING_COLORS):
        label = TUNING_LABELS_STD[idx]
        _, _, bw, _ = draw_pill_badge(
            canvas, (cx + 26, cy), label, fill_bgr=sw.fill_bgr, border_bgr=sw.border_bgr,
            text_bgr=THEME.ink_black, role="sans_bold", font_size=13, pad_x=8, pad_y=3, min_width=48, radius=6,
        )
        cx += bw + 7

    cx += 16
    if cx + 260 < x + w:
        cv2.line(canvas, (cx, cy - 12), (cx, cy + 12), THEME.border_medium, 2)
        FONTS.draw_text(
            canvas, "T = Tap   H/P = Legato   full/1/2 = Bend   <12> = Harmonic   P.M. = Mute",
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
    badge_label: str = "",
) -> None:
    x, y, w, h = rect
    border_col = THEME.playhead_bgr if active else THEME.border_light
    border_th = 4 if active else 2
    fill_col = (255, 250, 240) if active else THEME.card_bg
    draw_rounded_rect(canvas, (x, y, w, h), 14, fill_bgr=fill_col, border_bgr=border_col, thickness=border_th)

    top_off = 10
    if badge_label:
        FONTS.draw_text(
            canvas, badge_label, (x + w / 2.0, y + 9), role="sans_bold", size=12,
            color_bgr=THEME.playhead_bgr if active else THEME.ink_muted, anchor="tc",
        )
        top_off = 26

    title_sz = 18 if compact else 21
    FONTS.draw_text(canvas, voicing.name, (x + w / 2.0, y + top_off), role="display", size=title_sz, color_bgr=THEME.ink_black, anchor="tc")
    if voicing.intervals and not compact:
        FONTS.draw_text(canvas, voicing.intervals, (x + w / 2.0, y + top_off + 24), role="sans_semi", size=12, color_bgr=THEME.ink_muted, anchor="tc")

    num_frets = 5
    grid_top = y + (top_off + 42 if compact else top_off + 64)
    grid_bottom = y + h - (36 if (show_strum and voicing.strum_pattern and not compact) else 24)
    grid_h = max(72, grid_bottom - grid_top)
    grid_w = min(w - 54, int(grid_h * 0.96))
    gx0 = int(round(x + (w - grid_w) / 2.0 + 4))
    gx1 = gx0 + grid_w
    str_dx = grid_w / 5.0
    fret_dy = grid_h / float(num_frets)

    if voicing.base_fret > 1:
        FONTS.draw_text(
            canvas, f"{voicing.base_fret}fr", (gx0 - 8, grid_top + fret_dy * 0.5),
            role="mono_bold", size=12 if compact else 14, color_bgr=THEME.ink_black, anchor="mr",
        )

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
        thick = max(1, int(round(3.5 - idx_low * 0.4)))
        cv2.line(canvas, (sx, grid_top), (sx, grid_top + int(round(grid_h))), sw.border_bgr, thick, cv2.LINE_AA)

    if voicing.barre is not None:
        b_fret, i_from, i_to = voicing.barre
        rel_f = b_fret - voicing.base_fret + 1
        if 1 <= rel_f <= num_frets:
            by = int(round(grid_top + (rel_f - 0.5) * fret_dy))
            bx0 = int(round(gx0 + i_from * str_dx))
            bx1 = int(round(gx0 + i_to * str_dx))
            cv2.line(canvas, (bx0, by), (bx1, by), (210, 215, 224), 14, cv2.LINE_AA)
            cv2.line(canvas, (bx0, by), (bx1, by), THEME.ink_dark, 2, cv2.LINE_AA)

    dot_r = max(7, min(12, int(min(str_dx, fret_dy) * 0.36)))
    for idx_low in range(6):
        s_idx = 5 - idx_low
        fret = voicing.frets_6_to_1[idx_low]
        finger = voicing.fingers_6_to_1[idx_low]
        sx = gx0 + idx_low * str_dx
        top_sym_y = grid_top - 12

        if fret is None:
            FONTS.draw_text(canvas, "X", (sx, top_sym_y), role="sans_bold", size=13, color_bgr=THEME.ink_muted, anchor="mc")
            continue

        midi = fret_to_midi(s_idx, fret, tuning)
        note_sw = get_note_swatch(midi)
        note_name = midi_to_note_name(midi)

        if fret == 0:
            ring_r = max(6, dot_r - 2)
            cv2.circle(canvas, (int(round(sx)), int(round(top_sym_y))), ring_r, note_sw.fill_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(sx)), int(round(top_sym_y))), ring_r, THEME.ink_black, 2, cv2.LINE_AA)
            FONTS.draw_text(canvas, note_name if show_notes else "O", (sx, top_sym_y), role="sans_bold", size=9, color_bgr=THEME.ink_black, anchor="mc")
        else:
            rel_f = fret - voicing.base_fret + 1
            if 1 <= rel_f <= num_frets:
                dy = grid_top + (rel_f - 0.5) * fret_dy
                cv2.circle(canvas, (int(round(sx)), int(round(dy))), dot_r, note_sw.fill_bgr, -1, cv2.LINE_AA)
                cv2.circle(canvas, (int(round(sx)), int(round(dy))), dot_r, THEME.ink_black, 2, cv2.LINE_AA)
                label = note_name if show_notes else (str(finger) if finger > 0 else "")
                FONTS.draw_text(canvas, label, (sx, dy), role="sans_bold", size=10, color_bgr=THEME.ink_black, anchor="mc")
                if show_fingers and finger > 0 and not compact:
                    FONTS.draw_text(canvas, str(finger), (sx + dot_r + 5, dy + dot_r - 1), role="mono_bold", size=10, color_bgr=THEME.ink_black, anchor="mc")

    for idx_low, sn in enumerate(["E", "A", "D", "G", "B", "e"]):
        sx = gx0 + idx_low * str_dx
        FONTS.draw_text(canvas, sn, (sx, grid_top + grid_h + 6), role="mono_bold", size=11, color_bgr=THEME.ink_muted, anchor="tc")

    if show_strum and voicing.strum_pattern and not compact:
        pretty_strum = voicing.strum_pattern.replace("D", "↓").replace("U", "↑")
        FONTS.draw_text(canvas, f"Strum: {pretty_strum}", (x + w / 2.0, y + h - 7), role="sans_bold", size=11, color_bgr=THEME.ink_black, anchor="bc")


def _draw_sheet_and_tab_impl(
    canvas_bg: np.ndarray,
    fg_b: Optional[np.ndarray],
    fg_w: Optional[np.ndarray],
    rect: Tuple[int, int, int, int],
    phrase: GuitarPhrase,
    beat_start: float = 0.0,
    beat_end: Optional[float] = None,
    playhead_beat: Optional[float] = None,
    show_note_names_on_sheet: bool = True,
) -> dict:
    x, y, w, h = rect
    if beat_end is None:
        beat_end = phrase.total_beats
    total_beats = max(1.0, beat_end - beat_start)

    draw_rounded_rect(canvas_bg, (x, y, w, h), 14, fill_bgr=THEME.bg_white, border_bgr=THEME.border_light, thickness=2)

    header_w = 180
    lead_in_px = 34
    tail_pad_px = 32
    x_clef_area = x + 16
    x_bar_start = x + header_w
    x_music_start = x_bar_start + lead_in_px
    x_music_end = x + w - 26 - tail_pad_px
    usable_w = max(200.0, x_music_end - x_music_start)
    x_end_bar = x + w - 24

    def beat_to_x(b: float) -> float:
        return x_music_start + ((b - beat_start) / total_beats) * usable_w

    ruler_h = 28
    staff_sp = 13.5 if h <= 500 else 17.5
    y_f5 = y + (132 if h <= 500 else 156)
    y_e4 = y_f5 + 4.0 * staff_sp
    tab_sp = 23.0 if h <= 500 else 28.0
    y_tab_top = y_e4 + (78 if h <= 500 else 98)
    y_tab_bottom = y_tab_top + 5.0 * tab_sp

    def step_to_y(step: int) -> float:
        return y_e4 - (step - 2) * (staff_sp * 0.5)

    def string_to_y(s_idx: int) -> float:
        return y_tab_top + s_idx * tab_sp

    top_cursor_y = y + ruler_h + 32
    bot_cursor_y = int(round(y_tab_bottom + 34))

    px_play = None
    if playhead_beat is not None and (beat_start - 1e-4 <= playhead_beat <= beat_end + 1e-4):
        px_play = beat_to_x(playhead_beat)
        band_w = 42
        draw_rounded_rect(
            canvas_bg, (int(round(px_play - band_w / 2.0)), top_cursor_y, band_w, bot_cursor_y - top_cursor_y),
            8, fill_bgr=THEME.playhead_band_bgr, border_bgr=None, alpha=0.58,
        )

    bpb = phrase.beats_per_bar
    b = math.floor(beat_start)
    while b <= beat_end + 1e-4:
        bx = int(round(beat_to_x(b)))
        is_bar = abs((b % bpb)) < 1e-4 or abs((b % bpb) - bpb) < 1e-4
        if is_bar:
            bar_idx = int(round(b / bpb)) + 1
            if b < beat_end - 1e-4:
                FONTS.draw_text(canvas_bg, f"M{bar_idx}", (bx, y + 15), role="sans_bold", size=14, color_bgr=THEME.ink_black, anchor="mc")
            if b > beat_start + 1e-4 and b < beat_end - 1e-4:
                cv2.line(canvas_bg, (bx, int(round(y_f5))), (bx, int(round(y_e4))), THEME.bar_line, 2, cv2.LINE_AA)
                cv2.line(canvas_bg, (bx, int(round(y_tab_top))), (bx, int(round(y_tab_bottom))), THEME.bar_line, 2, cv2.LINE_AA)
        else:
            beat_num = int(round(b % bpb)) + 1
            FONTS.draw_text(canvas_bg, str(beat_num), (bx, y + 15), role="mono", size=13, color_bgr=THEME.ink_faint, anchor="mc")
            cv2.line(canvas_bg, (bx, int(round(y_f5 - 10))), (bx, int(round(y_tab_bottom + 12))), THEME.beat_grid, 1, cv2.LINE_AA)
        b += 1.0

    for i in range(5):
        sy = int(round(y_f5 + i * staff_sp))
        cv2.line(canvas_bg, (x_clef_area, sy), (x_end_bar, sy), THEME.staff_line, 2, cv2.LINE_AA)

    cv2.line(canvas_bg, (x_clef_area, int(round(y_f5))), (x_clef_area, int(round(y_tab_bottom))), THEME.bar_line, 3, cv2.LINE_AA)
    cv2.line(canvas_bg, (x_bar_start, int(round(y_f5))), (x_bar_start, int(round(y_e4))), THEME.bar_line, 2, cv2.LINE_AA)
    cv2.line(canvas_bg, (x_bar_start, int(round(y_tab_top))), (x_bar_start, int(round(y_tab_bottom))), THEME.bar_line, 2, cv2.LINE_AA)
    cv2.line(canvas_bg, (x_end_bar - 6, int(round(y_f5))), (x_end_bar - 6, int(round(y_e4))), THEME.bar_line, 2, cv2.LINE_AA)
    cv2.line(canvas_bg, (x_end_bar, int(round(y_f5))), (x_end_bar, int(round(y_e4))), THEME.bar_line, 4, cv2.LINE_AA)
    cv2.line(canvas_bg, (x_end_bar - 6, int(round(y_tab_top))), (x_end_bar - 6, int(round(y_tab_bottom))), THEME.bar_line, 2, cv2.LINE_AA)
    cv2.line(canvas_bg, (x_end_bar, int(round(y_tab_top))), (x_end_bar, int(round(y_tab_bottom))), THEME.bar_line, 4, cv2.LINE_AA)

    draw_treble_clef(canvas_bg, x_clef_area + 34, y_e4, staff_sp, color_bgr=THEME.ink_black, show_8vb=True)

    ks_count = KEY_SIGNATURES.get(phrase.key_sig, 0)
    ks_x = x_clef_area + 68
    if ks_count > 0:
        for k_i in range(ks_count):
            draw_accidental(canvas_bg, "#", ks_x + k_i * 11, step_to_y(TREBLE_SHARP_STEPS[k_i]), staff_sp, THEME.ink_black)
        ks_x += ks_count * 11 + 8
    elif ks_count < 0:
        for k_i in range(-ks_count):
            draw_accidental(canvas_bg, "b", ks_x + k_i * 11, step_to_y(TREBLE_FLAT_STEPS[k_i]), staff_sp, THEME.ink_black)
        ks_x += (-ks_count) * 11 + 8

    ts_x = max(ks_x + 12, x_bar_start - 34)
    ts_sz = max(22, int(round(staff_sp * 1.65)))
    FONTS.draw_text(canvas_bg, str(phrase.time_sig[0]), (ts_x, y_f5 + staff_sp * 1.0), role="serif", size=ts_sz, color_bgr=THEME.ink_black, anchor="mc")
    FONTS.draw_text(canvas_bg, str(phrase.time_sig[1]), (ts_x, y_f5 + staff_sp * 3.0), role="serif", size=ts_sz, color_bgr=THEME.ink_black, anchor="mc")

    FONTS.draw_text(canvas_bg, "T", (x_clef_area + 24, y_tab_top + 1.1 * tab_sp), role="display", size=22, color_bgr=THEME.ink_black, anchor="mc")
    FONTS.draw_text(canvas_bg, "A", (x_clef_area + 24, y_tab_top + 2.5 * tab_sp), role="display", size=22, color_bgr=THEME.ink_black, anchor="mc")
    FONTS.draw_text(canvas_bg, "B", (x_clef_area + 24, y_tab_top + 3.9 * tab_sp), role="display", size=22, color_bgr=THEME.ink_black, anchor="mc")

    for s_idx in range(6):
        sy = int(round(string_to_y(s_idx)))
        sw = get_string_swatch(s_idx)
        rail_thick = max(2, int(round(1.6 + s_idx * 0.35)))
        cv2.line(canvas_bg, (x_clef_area + 54, sy), (x_end_bar, sy), sw.border_bgr, rail_thick, cv2.LINE_AA)
        s_label = midi_to_note_name(phrase.tuning[s_idx])
        if s_idx == 0 and s_label == "E":
            s_label = "e"
        draw_pill_badge(
            canvas_bg, (x_bar_start - 36, sy), f"{s_idx + 1} {s_label}", fill_bgr=sw.fill_bgr,
            border_bgr=sw.border_bgr, text_bgr=THEME.ink_black, role="mono_bold", font_size=13, pad_x=8,
            pad_y=3, min_width=48, radius=7,
        )

    vis_events = [ev for ev in phrase.events if beat_start - 1e-4 <= ev.start_beat < beat_end - 1e-4]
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
                    canvas_bg, (gx, y + ruler_h + 18), clabels[0], fill_bgr=(238, 244, 255),
                    border_bgr=(110, 145, 210), text_bgr=THEME.ink_black, role="sans_bold", font_size=14,
                    pad_x=9, pad_y=3, radius=7,
                )
                last_chord_x = gx

    if px_play is not None:
        ix = int(round(px_play))
        cv2.line(canvas_bg, (ix, top_cursor_y), (ix, bot_cursor_y), THEME.playhead_bgr, 3, cv2.LINE_AA)
        tri_top = np.array([[ix, top_cursor_y + 10], [ix - 9, top_cursor_y - 4], [ix + 9, top_cursor_y - 4]], dtype=np.int32)
        cv2.fillPoly(canvas_bg, [tri_top], THEME.playhead_bgr, cv2.LINE_AA)
        tri_bot = np.array([[ix, bot_cursor_y - 10], [ix - 9, bot_cursor_y + 4], [ix + 9, bot_cursor_y + 4]], dtype=np.int32)
        cv2.fillPoly(canvas_bg, [tri_bot], THEME.playhead_bgr, cv2.LINE_AA)

    fg_targets = [canvas_bg] if (fg_b is None or fg_w is None) else [fg_b, fg_w]

    min_dt = 1.0
    for k in range(len(groups) - 1):
        dt = groups[k + 1][0] - groups[k][0]
        if dt > 1e-4:
            min_dt = min(min_dt, dt)
    is_dense_sextuplet = min_dt <= 0.21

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
        rx = 0.72 * staff_sp
        stem_len = 2.8 * staff_sp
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
                same_beat = int(math.floor(prev["beat"] + 1e-5)) == int(math.floor(info["beat"] + 1e-5))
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
        rx = 0.72 * staff_sp
        for i in run:
            inf = stem_infos[i]
            inf["stem_up"] = unified_up
            if unified_up:
                inf["stem_x"] = inf["gx"] + rx - 1.5
                inf["stem_tip_y"] = step_to_y(inf["max_step"]) - 2.75 * staff_sp
            else:
                inf["stem_x"] = inf["gx"] - rx + 1.5
                inf["stem_tip_y"] = step_to_y(inf["min_step"]) + 2.75 * staff_sp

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
        tx0 = stem_infos[run[0]]["gx"]
        tx1 = stem_infos[run[-1]]["gx"]
        y_tab_rhythm = y_tab_bottom + 28

        has_16 = any(stem_infos[i]["dur"] <= 0.30 for i in run)
        tuplet_lbl = ""
        if len(run) == 3 and abs(stem_infos[run[0]]["dur"] - 1.0 / 3.0) < 0.03:
            tuplet_lbl = "3"
        elif len(run) == 6 and abs(stem_infos[run[0]]["dur"] - 1.0 / 6.0) < 0.03:
            tuplet_lbl = "6"

        for tgt in fg_targets:
            cv2.line(tgt, (int(round(x0)), int(round(y_b))), (int(round(x1)), int(round(y_b))), THEME.ink_black, 5, cv2.LINE_AA)
            if has_16:
                y_b2 = y_b + (7 if unified_up else -7)
                for k in range(len(run) - 1):
                    if stem_infos[run[k]]["dur"] <= 0.30 or stem_infos[run[k + 1]]["dur"] <= 0.30:
                        sx0 = stem_infos[run[k]]["stem_x"]
                        sx1 = stem_infos[run[k + 1]]["stem_x"]
                        cv2.line(tgt, (int(round(sx0)), int(round(y_b2))), (int(round(sx1)), int(round(y_b2))), THEME.ink_black, 4, cv2.LINE_AA)
            if tuplet_lbl:
                ty_tup = y_b - 11 if unified_up else y_b + 13
                FONTS.draw_text(tgt, tuplet_lbl, ((x0 + x1) * 0.5, ty_tup), role="sans_bold", size=12, color_bgr=THEME.ink_dark, anchor="mc")

            cv2.line(tgt, (int(round(tx0)), int(round(y_tab_rhythm))), (int(round(tx1)), int(round(y_tab_rhythm))), THEME.ink_black, 4, cv2.LINE_AA)
            if has_16:
                cv2.line(tgt, (int(round(tx0)), int(round(y_tab_rhythm - 6))), (int(round(tx1)), int(round(y_tab_rhythm - 6))), THEME.ink_black, 3, cv2.LINE_AA)

    prev_note_xy_by_string: Dict[int, Tuple[float, float, GuitarNoteEvent]] = {}
    last_cue_x = -999.0
    note_boxes: List[Tuple[float, float, List[Tuple[float, float]]]] = []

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

        for tgt in fg_targets:
            if min_s <= 0:
                s_cur = 0
                while s_cur >= min_s:
                    if s_cur % 2 == 0:
                        ly = int(round(step_to_y(s_cur)))
                        cv2.line(tgt, (int(round(gx - led_half)), ly), (int(round(gx + led_half)), ly), THEME.staff_line, 2, cv2.LINE_AA)
                    s_cur -= 2
            if max_s >= 12:
                s_cur = 12
                while s_cur <= max_s:
                    ly = int(round(step_to_y(s_cur)))
                    cv2.line(tgt, (int(round(gx - led_half)), ly), (int(round(gx + led_half)), ly), THEME.staff_line, 2, cv2.LINE_AA)
                    s_cur += 2

            if dur < 3.99:
                base_step = inf["min_step"] if stem_up else inf["max_step"]
                base_y = step_to_y(base_step)
                cv2.line(tgt, (int(round(stem_x)), int(round(base_y))), (int(round(stem_x)), int(round(stem_tip_y))), THEME.ink_black, 2, cv2.LINE_AA)
                if idx not in beamed_indices and dur <= 0.55:
                    n_flags = 2 if dur <= 0.30 else 1
                    draw_eighth_flag(tgt, stem_x, stem_tip_y, stem_up, n_flags, staff_sp, THEME.ink_black)

                y_tab_r_top = y_tab_bottom + (17 if dur >= 1.99 else 12)
                y_tab_r_bot = y_tab_bottom + 28
                cv2.line(tgt, (int(round(gx)), int(round(y_tab_r_top))), (int(round(gx)), int(round(y_tab_r_bot))), THEME.ink_dark, 2, cv2.LINE_AA)
                if idx not in beamed_indices and dur <= 0.55:
                    n_flags = 2 if dur <= 0.30 else 1
                    draw_eighth_flag(tgt, gx, y_tab_r_bot, False, n_flags, 9.0, THEME.ink_dark)

        sorted_pairs = sorted(zip(grp, inf["steps_accs"]), key=lambda p: p[1][0])
        prev_step = None
        acc_offset_count = 0
        grp_coords: List[Tuple[float, float]] = []
        grp_end = max(e.start_beat + e.duration_beats for e in grp)

        for ev, (step, shown_acc) in sorted_pairs:
            midi = ev.sounding_midi(phrase.tuning)
            sw = get_note_swatch(midi)
            is_act = id(ev) in active_set
            note_name = midi_to_note_name(midi, prefer_flats=prefer_flats)

            nx = gx
            if prev_step is not None and abs(step - prev_step) == 1:
                nx = gx + 1.25 * 0.72 * staff_sp * (1 if stem_up else -1)
            prev_step = step
            ny = step_to_y(step)
            ty = string_to_y(ev.string_idx)
            grp_coords.append((gx, ty))

            fret_str = "X" if ev.fret < 0 else str(ev.fret)
            if ev.technique == "harmonic":
                fret_str = f"<{fret_str}>"

            tab_fs = 13 if is_dense_sextuplet else 16
            tab_px = 4 if is_dense_sextuplet else 8
            tab_mw = 20 if is_dense_sextuplet else 28

            for tgt in fg_targets:
                if shown_acc:
                    ax = gx - 1.35 * staff_sp - acc_offset_count * 10
                    draw_accidental(tgt, shown_acc, ax, ny, staff_sp, THEME.ink_black)

                draw_notehead(
                    tgt, nx, ny, staff_sp, fill_bgr=sw.fill_bgr, border_bgr=sw.border_bgr,
                    duration_beats=ev.duration_beats, is_harmonic=(ev.technique in ("harmonic", "pinch")),
                    is_muted=(ev.fret < 0), active=is_act,
                    note_label=("" if is_dense_sextuplet and len(note_name) > 1 else (note_name if show_note_names_on_sheet else "")),
                )

                if abs(ev.duration_beats - 1.5) < 0.05 or abs(ev.duration_beats - 0.75) < 0.05 or abs(ev.duration_beats - 3.0) < 0.05:
                    dot_y = ny - (0.3 * staff_sp if step % 2 == 0 else 0.0)
                    cv2.circle(tgt, (int(round(nx + 0.98 * staff_sp)), int(round(dot_y))), 4, THEME.ink_black, -1, cv2.LINE_AA)

                if is_act:
                    draw_rounded_rect(tgt, (int(round(gx - 18)), int(round(ty - 15)), 36, 30), 8, fill_bgr=None, border_bgr=THEME.playhead_bgr, thickness=3)

                draw_pill_badge(
                    tgt, (gx, ty), fret_str, fill_bgr=sw.fill_bgr,
                    border_bgr=THEME.ink_black if is_act else sw.border_bgr, text_bgr=THEME.ink_black,
                    role="mono_bold", font_size=tab_fs, pad_x=tab_px, pad_y=3,
                    border_thickness=3 if is_act else 2, min_width=tab_mw, radius=7,
                )

                if ev.technique in ("bend_full", "bend_half"):
                    lbl = "full" if ev.technique == "bend_full" else "1/2"
                    draw_bend_arrow(tgt, gx + 4, ty, y_tab_top - 13, label=lbl, color_bgr=THEME.ink_black)
                elif ev.technique == "vibrato":
                    vx1 = min(x_end_bar - 10, beat_to_x(ev.start_beat + ev.duration_beats) - 8)
                    draw_vibrato_wave(tgt, gx + 16, vx1, y_tab_top - 14, amplitude=3.6, period=11.0, color_bgr=THEME.ink_black)
                elif ev.technique in ("slide_up", "slide_down") and ev.target_fret is not None:
                    sx_end = gx + 28
                    dy = -8 if ev.technique == "slide_up" else 8
                    cv2.line(tgt, (int(round(gx + 14)), int(round(ty - dy * 0.4))), (int(round(sx_end)), int(round(ty + dy))), THEME.ink_black, 3, cv2.LINE_AA)
                elif ev.technique == "tap":
                    FONTS.draw_text(tgt, "T", (gx, y_tab_top - 13), role="sans_bold", size=12, color_bgr=THEME.playhead_bgr, anchor="mc")
                    prev_info = prev_note_xy_by_string.get(ev.string_idx)
                    if prev_info is not None and (gx - prev_info[0]) < 120:
                        draw_slur_arc(tgt, prev_info[0] + 6, prev_info[1] - 11, gx - 6, ty - 11, above=True, label="", color_bgr=THEME.ink_dark, thickness=2)
                elif ev.technique in ("hammer", "pull"):
                    prev_info = prev_note_xy_by_string.get(ev.string_idx)
                    if prev_info is not None:
                        px0, py0, _ = prev_info
                        lbl = "H" if ev.technique == "hammer" else "P"
                        if (gx - px0) >= 24:
                            draw_slur_arc(tgt, px0 + 6, py0 - 11, gx - 6, ty - 11, above=True, label="" if is_dense_sextuplet else lbl, color_bgr=THEME.ink_black, thickness=2)
                        if is_dense_sextuplet:
                            FONTS.draw_text(tgt, lbl, (gx, y_tab_top - 13), role="sans_bold", size=10, color_bgr=THEME.ink_dark, anchor="mc")
                        prev_step_s, _ = midi_to_treble_staff_position(prev_info[2].sounding_midi(phrase.tuning), phrase.key_sig, prefer_flats)
                        draw_slur_arc(tgt, px0 + 4, step_to_y(prev_step_s) - 13, nx - 4, ny - 13, above=True, label="", color_bgr=THEME.ink_dark, thickness=2)
                elif ev.technique == "palm_mute":
                    FONTS.draw_text(tgt, "P.M.", (gx, y_tab_top - 13), role="sans_bold", size=11, color_bgr=THEME.ink_black, anchor="mc")
                elif ev.technique == "pinch":
                    FONTS.draw_text(tgt, "P.H.", (gx, y_tab_top - 13), role="sans_bold", size=11, color_bgr=THEME.playhead_bgr, anchor="mc")
                elif ev.technique == "whammy":
                    draw_whammy_dive(tgt, gx, ty, y_tab_bottom - 4, label="w/bar", color_bgr=THEME.ink_black)

                if ev.cue and (gx - last_cue_x > 75):
                    FONTS.draw_text(tgt, ev.cue, (gx, y_tab_bottom + 40), role="sans_bold", size=13, color_bgr=THEME.ink_dark, anchor="tc")

            if shown_acc:
                acc_offset_count += 1
            if ev.cue and (gx - last_cue_x > 75):
                last_cue_x = gx

            prev_note_xy_by_string[ev.string_idx] = (gx, ty, ev)

        note_boxes.append((inf["beat"], grp_end, grp_coords))

    return {
        "b0": beat_start, "b1": beat_end, "x_music_start": x_music_start, "usable_w": usable_w,
        "y_e4": y_e4, "staff_sp": staff_sp, "y_tab_top": y_tab_top, "tab_sp": tab_sp,
        "top_cursor_y": top_cursor_y, "bot_cursor_y": bot_cursor_y, "note_boxes": note_boxes,
    }


def prepare_synced_sheet_and_tab_layers(
    rect_wh: Tuple[int, int],
    phrase: GuitarPhrase,
    beat_start: float,
    beat_end: float,
    show_note_names_on_sheet: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """ROI-sized difference-matted staff background + foreground notes for fast playhead slicing."""
    w, h = rect_wh
    bg = np.full((h, w, 3), THEME.bg_white, dtype=np.uint8)
    fg_b = np.zeros((h, w, 3), dtype=np.uint8)
    fg_w = np.full((h, w, 3), 255, dtype=np.uint8)
    geom = _draw_sheet_and_tab_impl(
        bg, fg_b, fg_w, (0, 0, w, h), phrase,
        beat_start=beat_start, beat_end=beat_end, playhead_beat=None,
        show_note_names_on_sheet=show_note_names_on_sheet,
    )
    diff = (fg_w.astype(np.float32) - fg_b.astype(np.float32)) / 255.0
    alpha = np.clip(1.0 - np.mean(diff, axis=2, keepdims=True), 0.0, 1.0).astype(np.float32)
    return bg, fg_b, alpha, geom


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
) -> dict:
    x, y, w, h = rect
    draw_rounded_rect(canvas, (x, y, w, h), 14, fill_bgr=THEME.card_bg, border_bgr=THEME.border_light, thickness=2)
    FONTS.draw_text(canvas, title, (x + 22, y + 14), role="sans_bold", size=16, color_bgr=THEME.ink_black, anchor="tl")

    neck_x0 = x + 112
    neck_x1 = x + w - 24
    neck_y0 = y + 48
    neck_y1 = y + h - 36
    neck_w = max(200, neck_x1 - neck_x0)
    neck_h = max(110, neck_y1 - neck_y0)

    nut_w = 44 if fret_min == 0 else 0
    fret_weights = [1.0 / (1.0 + 0.032 * (f - 1)) for f in range(max(1, fret_min), fret_max + 1)]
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

    fret_centers = {f: 0.5 * (fret_left_x[f] + fret_right_x[f]) for f in range(fret_min, fret_max + 1)}

    fretted_x0 = int(round(neck_x0 + nut_w))
    draw_rounded_rect(
        canvas, (fretted_x0, neck_y0, neck_x1 - fretted_x0, neck_h), 8,
        fill_bgr=THEME.fretboard_wood, border_bgr=THEME.fretboard_border, thickness=2,
    )

    for f in range(max(1, fret_min), fret_max + 1):
        if f in (3, 5, 7, 9, 12, 15, 17, 19, 21):
            fx0 = int(round(fret_left_x[f])) + 2
            fx1 = int(round(fret_right_x[f])) - 2
            cv2.rectangle(canvas, (fx0, neck_y0 + 2), (fx1, neck_y1 - 2), THEME.fretboard_wood_alt, -1)

    mid_y = (neck_y0 + neck_y1) / 2.0
    inlay_r = max(6, min(10, int(neck_h * 0.045)))
    for f in range(max(1, fret_min), fret_max + 1):
        cx_f = int(round(fret_centers[f]))
        if f in (3, 5, 7, 9, 15, 17, 19, 21):
            cv2.circle(canvas, (cx_f, int(round(mid_y))), inlay_r, THEME.fretboard_inlay, -1, cv2.LINE_AA)
        elif f == 12:
            cv2.circle(canvas, (cx_f, int(round(neck_y0 + neck_h * 0.28))), inlay_r, THEME.fretboard_inlay, -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx_f, int(round(neck_y0 + neck_h * 0.72))), inlay_r, THEME.fretboard_inlay, -1, cv2.LINE_AA)

    if fret_min == 0:
        cv2.rectangle(canvas, (int(round(fret_right_x[0] - 4)), neck_y0 - 2), (int(round(fret_right_x[0] + 4)), neck_y1 + 2), THEME.fretboard_nut, -1)
        FONTS.draw_text(canvas, "0", (fret_centers[0], neck_y1 + 17), role="mono_bold", size=15, color_bgr=THEME.ink_black, anchor="mc")

    for f in range(max(1, fret_min), fret_max + 1):
        wx = int(round(fret_right_x[f]))
        cv2.line(canvas, (wx, neck_y0), (wx, neck_y1), THEME.fretboard_wire, 2, cv2.LINE_AA)
        is_marker = f in (3, 5, 7, 9, 12, 15, 17, 19, 21)
        FONTS.draw_text(
            canvas, str(f), (fret_centers[f], neck_y1 + 17),
            role="mono_bold" if is_marker else "mono",
            size=15 if is_marker else 13,
            color_bgr=THEME.ink_black if is_marker else THEME.ink_muted,
            anchor="mc",
        )

    pad_str = max(16, int(neck_h * 0.095))
    str_span = neck_h - 2 * pad_str
    str_ys = [neck_y0 + pad_str + (s_idx / 5.0) * str_span for s_idx in range(6)]

    for s_idx in range(6):
        sy = int(round(str_ys[s_idx]))
        sw = get_string_swatch(s_idx)
        thick = max(2, int(round(1.5 + s_idx * 0.52)))
        cv2.line(canvas, (neck_x0, sy), (neck_x1, sy), sw.border_bgr, thick, cv2.LINE_AA)
        s_note = midi_to_note_name(tuning[s_idx], prefer_flats=prefer_flats)
        if s_idx == 0 and s_note == "E":
            s_note = "e"
        draw_pill_badge(
            canvas, (x + 54, sy), f"{s_idx + 1} {s_note}", fill_bgr=sw.fill_bgr, border_bgr=sw.border_bgr,
            text_bgr=THEME.ink_black, role="mono_bold", font_size=14, pad_x=9, pad_y=3, min_width=60, radius=7,
        )

    drawn_context = set()
    if scale_positions:
        for s_idx, f, m in scale_positions:
            if not (fret_min <= f <= fret_max):
                continue
            drawn_context.add((s_idx, f))
            cx = fret_centers[f]
            cy = str_ys[s_idx]
            sw = get_note_swatch(m)
            is_root = (scale_degree_map is not None and scale_degree_map.get(m % 12) == "R")
            r = 14 if is_root else 12
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), r, sw.fill_bgr if is_root else sw.soft_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), r, THEME.ink_black if is_root else sw.border_bgr, 2, cv2.LINE_AA)
            lbl = midi_to_note_name(m, prefer_flats=prefer_flats)
            if scale_degree_map and not show_note_names:
                lbl = scale_degree_map.get(m % 12, lbl)
            FONTS.draw_text(canvas, lbl, (cx, cy), role="sans_bold", size=11, color_bgr=THEME.ink_black, anchor="mc")

    if context_events:
        for ev in context_events:
            if ev.fret < fret_min or ev.fret > fret_max or (ev.string_idx, ev.fret) in drawn_context:
                continue
            drawn_context.add((ev.string_idx, ev.fret))
            cx = fret_centers[ev.fret]
            cy = str_ys[ev.string_idx]
            m = ev.sounding_midi(tuning)
            sw = get_note_swatch(m)
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), 12, sw.soft_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), 12, sw.border_bgr, 2, cv2.LINE_AA)
            FONTS.draw_text(canvas, midi_to_note_name(m, prefer_flats=prefer_flats), (cx, cy), role="sans_bold", size=11, color_bgr=THEME.ink_black, anchor="mc")

    geom = {
        "rect": rect, "fret_min": fret_min, "fret_max": fret_max,
        "fret_centers": fret_centers, "str_ys": str_ys,
    }
    if active_events:
        draw_active_fretboard_overlay(canvas, (0, 0), geom, tuning, active_events, prefer_flats=prefer_flats)
    return geom


def draw_active_fretboard_overlay(
    target_canvas: np.ndarray,
    origin_xy: Tuple[int, int],
    fb_geom: dict,
    tuning: List[int],
    active_events: Sequence[GuitarNoteEvent],
    prefer_flats: bool = False,
) -> None:
    ox, oy = origin_xy
    rx, ry, rw, _ = fb_geom["rect"]
    lx = rx - ox
    ly = ry - oy
    fmin = fb_geom["fret_min"]
    fmax = fb_geom["fret_max"]
    fcenters = fb_geom["fret_centers"]
    str_ys = fb_geom["str_ys"]

    act_parts = []
    for ev in active_events[:3]:
        if ev.fret >= 0:
            m_a = ev.sounding_midi(tuning)
            n_a = midi_to_note_name(m_a, prefer_flats=prefer_flats, with_octave=True)
            f_part = f"Fret {ev.fret}" + (f" (F{ev.finger})" if ev.finger else "")
            act_parts.append(f"{n_a}: Str {ev.string_idx + 1}, {f_part}")
    if act_parts:
        hdr_badge = "ACTIVE  •  " + "   |   ".join(act_parts)
        tw_h, _ = FONTS.measure_text(hdr_badge, role="mono_bold", size=13)
        draw_pill_badge(
            target_canvas, (lx + rw - 22 - (tw_h + 22) / 2.0, ly + 22), hdr_badge,
            fill_bgr=THEME.playhead_badge_fill, border_bgr=THEME.playhead_bgr, text_bgr=THEME.ink_black,
            role="mono_bold", font_size=13, pad_x=11, pad_y=4, border_thickness=2, radius=8,
        )

    for ev in active_events:
        if ev.fret < 0:
            continue
        f = max(fmin, min(fmax, ev.fret))
        cx = fcenters[f] - ox
        cy = str_ys[ev.string_idx] - oy
        m = ev.sounding_midi(tuning)
        sw = get_note_swatch(m)
        note_txt = midi_to_note_name(m, prefer_flats=prefer_flats, with_octave=True)

        if ev.technique in ("slide_up", "slide_down") and ev.target_fret is not None:
            tf = max(fmin, min(fmax, ev.target_fret))
            tx = fcenters[tf] - ox
            cv2.arrowedLine(target_canvas, (int(round(cx)), int(round(cy))), (int(round(tx)), int(round(cy))), THEME.playhead_bgr, 4, cv2.LINE_AA, tipLength=0.22)
        elif ev.technique in ("bend_full", "bend_half"):
            arrow_dy = -26 if ev.string_idx >= 2 else 26
            cv2.arrowedLine(target_canvas, (int(round(cx)), int(round(cy))), (int(round(cx)), int(round(cy + arrow_dy))), THEME.playhead_bgr, 4, cv2.LINE_AA, tipLength=0.35)

        cv2.circle(target_canvas, (int(round(cx)), int(round(cy))), 22, THEME.playhead_bgr, 3, cv2.LINE_AA)
        cv2.circle(target_canvas, (int(round(cx)), int(round(cy))), 17, sw.fill_bgr, -1, cv2.LINE_AA)
        cv2.circle(target_canvas, (int(round(cx)), int(round(cy))), 17, THEME.ink_black, 3, cv2.LINE_AA)
        FONTS.draw_text(target_canvas, note_txt, (cx, cy), role="sans_bold", size=13, color_bgr=THEME.ink_black, anchor="mc")

        if ev.finger and ev.finger > 0:
            fx_b = int(round(cx + 16))
            fy_b = int(round(cy - 14))
            cv2.circle(target_canvas, (fx_b, fy_b), 9, THEME.playhead_badge_fill, -1, cv2.LINE_AA)
            cv2.circle(target_canvas, (fx_b, fy_b), 9, THEME.playhead_bgr, 2, cv2.LINE_AA)
            FONTS.draw_text(target_canvas, str(ev.finger), (fx_b, fy_b), role="mono_bold", size=11, color_bgr=THEME.ink_black, anchor="mc")


def draw_beat_timeline_scrubber(
    canvas: np.ndarray,
    rect: Tuple[int, int, int, int],
    total_beats: float,
    beats_per_bar: float,
    playhead_beat: float,
    section_markers: Optional[Sequence[Tuple[float, str]]] = None,
    beat_offset: float = 0.0,
) -> None:
    x, y, w, h = rect
    draw_rounded_rect(canvas, (x, y, w, h), 10, fill_bgr=THEME.panel_subtle, border_bgr=THEME.border_light, thickness=1)
    pad = 24
    bar_x0 = x + pad
    bar_x1 = x + w - pad
    bar_y = y + h // 2 + 8
    bar_w = max(50, bar_x1 - bar_x0)

    cv2.line(canvas, (bar_x0, bar_y), (bar_x1, bar_y), THEME.border_medium, 6, cv2.LINE_AA)
    frac = max(0.0, min(1.0, (playhead_beat - beat_offset) / max(1e-4, total_beats)))
    px = int(round(bar_x0 + frac * bar_w))
    cv2.line(canvas, (bar_x0, bar_y), (px, bar_y), THEME.playhead_bgr, 6, cv2.LINE_AA)

    if section_markers:
        for mb, mlbl in section_markers:
            rel_b = mb - beat_offset
            if -1e-4 <= rel_b <= total_beats + 1e-4:
                mx = int(round(bar_x0 + (rel_b / max(1e-4, total_beats)) * bar_w))
                cv2.line(canvas, (mx, bar_y - 10), (mx, bar_y + 10), THEME.ink_dark, 2, cv2.LINE_AA)
                FONTS.draw_text(canvas, mlbl, (mx + 4, bar_y - 11), role="sans_bold", size=12, color_bgr=THEME.ink_dark, anchor="bl")
    else:
        total_bars = max(1, int(round(total_beats / max(1.0, beats_per_bar))))
        bar_stride = max(1, total_bars // 12)
        b = 0.0
        while b <= total_beats + 1e-4:
            bx = int(round(bar_x0 + (b / max(1e-4, total_beats)) * bar_w))
            is_bar = abs(b % beats_per_bar) < 1e-4 or abs((b % beats_per_bar) - beats_per_bar) < 1e-4
            if is_bar:
                bar_i = int(round((b + beat_offset) / beats_per_bar))
                if int(round(b / beats_per_bar)) % bar_stride == 0 and b < total_beats - 1e-4:
                    cv2.line(canvas, (bx, bar_y - 10), (bx, bar_y + 10), THEME.ink_dark, 2, cv2.LINE_AA)
                    FONTS.draw_text(canvas, f"Bar {bar_i + 1}", (bx + 6, bar_y - 11), role="sans_bold", size=12, color_bgr=THEME.ink_dark, anchor="bl")
            b += 1.0

    cv2.circle(canvas, (px, bar_y), 11, THEME.playhead_badge_fill, -1, cv2.LINE_AA)
    cv2.circle(canvas, (px, bar_y), 11, THEME.playhead_bgr, 3, cv2.LINE_AA)


# ==============================================================================
# PART 5: VAN HALEN 216-BAR (6m 36s) 9-MOVEMENT SOLO COMPOSER
# ==============================================================================

def _emit_bar(
    events: List[GuitarNoteEvent],
    bar_idx: int,
    items: Sequence[tuple],
    chord_on_beat0: str = "",
    cue_on_beat0: str = "",
) -> None:
    b0 = bar_idx * 4.0
    for idx, it in enumerate(items):
        rb = float(it[0])
        dur = float(it[1])
        s_idx = int(it[2])
        fret = int(it[3])
        tech = str(it[4]) if len(it) > 4 else ""
        tf = it[5] if len(it) > 5 else None
        fin = it[6] if len(it) > 6 else None
        cue = str(it[7]) if len(it) > 7 else ""
        ch = chord_on_beat0 if (idx == 0 and abs(rb) < 1e-4) else ""
        if idx == 0 and cue_on_beat0 and not cue:
            cue = cue_on_beat0
        events.append(
            GuitarNoteEvent(
                start_beat=b0 + rb,
                duration_beats=dur,
                string_idx=s_idx,
                fret=fret,
                technique=tech,
                target_fret=tf,
                finger=fin,
                chord_label=ch,
                cue=cue,
            )
        )


def _tap_beat(
    b_start: float,
    s_idx: int,
    f_tap: int,
    f_pull: int,
    f_ham: int,
    fin_pull: int = 1,
    fin_ham: int = 3,
    sextuplet: bool = True,
    cue_first: str = "",
) -> List[tuple]:
    """1 beat of classic EVH two-hand tapping (triplets or sextuplets)."""
    if sextuplet:
        d = 1.0 / 6.0
        return [
            (b_start + 0 * d, d, s_idx, f_tap, "tap", None, 2, cue_first),
            (b_start + 1 * d, d, s_idx, f_pull, "pull", None, fin_pull),
            (b_start + 2 * d, d, s_idx, f_ham, "hammer", None, fin_ham),
            (b_start + 3 * d, d, s_idx, f_tap, "tap", None, 2),
            (b_start + 4 * d, d, s_idx, f_pull, "pull", None, fin_pull),
            (b_start + 5 * d, d, s_idx, f_ham, "hammer", None, fin_ham),
        ]
    d = 1.0 / 3.0
    return [
        (b_start + 0 * d, d, s_idx, f_tap, "tap", None, 2, cue_first),
        (b_start + 1 * d, d, s_idx, f_pull, "pull", None, fin_pull),
        (b_start + 2 * d, d, s_idx, f_ham, "hammer", None, fin_ham),
    ]


def build_van_halen_odyssey() -> Tuple[GuitarPhrase, List[dict], List[str], List[Tuple[float, str]]]:
    events: List[GuitarNoteEvent] = []
    bar_chords: List[str] = ["A5"] * 216

    movements = [
        {"bar_start": 0,   "bar_end": 16,  "name": "I. Intro Power Grooves & Unchained Pickup",     "short": "I. Intro",    "scale_root": 9, "scale_name": "Minor Pentatonic", "style": "intro"},
        {"bar_start": 16,  "bar_end": 40,  "name": "II. Blues-Rock Shuffle & Unison Bends",         "short": "II. Blues",   "scale_root": 9, "scale_name": "Blues Scale",      "style": "blues"},
        {"bar_start": 40,  "bar_end": 64,  "name": "III. Legato Machine-Gun & 3-Note Streaks",      "short": "III. Legato", "scale_root": 9, "scale_name": "Natural Minor",    "style": "drive"},
        {"bar_start": 64,  "bar_end": 88,  "name": "IV. Two-Hand Tapping — Eruption Cascades",      "short": "IV. Tap",     "scale_root": 9, "scale_name": "Natural Minor",    "style": "tap"},
        {"bar_start": 88,  "bar_end": 112, "name": "V. Arena Power Ballad & Melodic Hooks",         "short": "V. Ballad",   "scale_root": 9, "scale_name": "Natural Minor",    "style": "ballad"},
        {"bar_start": 112, "bar_end": 136, "name": "VI. Panama / Jump Mixolydian Rock Boogie",      "short": "VI. Boogie",  "scale_root": 9, "scale_name": "Mixolydian",       "style": "boogie"},
        {"bar_start": 136, "bar_end": 160, "name": "VII. Neoclassical Harmonic Minor & Diminished", "short": "VII. Shred",  "scale_root": 9, "scale_name": "Harmonic Minor",   "style": "shred"},
        {"bar_start": 160, "bar_end": 192, "name": "VIII. Peak Two-Hand Tapping & High-Neck Fury",  "short": "VIII. Peak",  "scale_root": 9, "scale_name": "Blues Scale",      "style": "climax"},
        {"bar_start": 192, "bar_end": 216, "name": "IX. Grand Finale Anthem & Harmonic Cadenza",    "short": "IX. Finale",  "scale_root": 9, "scale_name": "Minor Pentatonic", "style": "finale"},
    ]

    # MOVEMENT I (Bars 0..15)
    chords_m1 = ["A5", "A5", "G5", "D5", "A5", "A5", "G5", "E5",
                 "A5", "F5", "G5", "D5", "A5", "G5", "F5", "E5"]
    for b in range(16):
        c = chords_m1[b]
        bar_chords[b] = c
        if b % 4 == 0:
            _emit_bar(events, b, [
                (0.0, 0.5, 4, 0, "", None, 0), (0.0, 0.5, 3, 2, "", None, 1),
                (0.5, 0.5, 4, 0, "palm_mute", None, 0),
                (1.0, 0.5, 4, 0, "palm_mute", None, 0),
                (1.5, 0.5, 3, 7, "", None, 3), (1.5, 0.5, 2, 7, "", None, 3),
                (2.0, 0.5, 4, 0, "palm_mute", None, 0),
                (2.5, 0.5, 3, 5, "", None, 1), (2.5, 0.5, 2, 5, "", None, 1),
                (3.0, 0.5, 4, 0, "palm_mute", None, 0),
                (3.5, 0.5, 2, 7, "harmonic", None, 0, "Harm"),
            ], c)
        elif b % 4 == 1:
            if b < 8:
                _emit_bar(events, b, [
                    (0.0, 0.5, 4, 0, "", None, 0), (0.0, 0.5, 3, 2, "", None, 1),
                    (0.5, 0.5, 4, 0, "palm_mute", None, 0),
                    (1.0, 0.5, 1, 5, "harmonic", None, 0),
                    (1.5, 0.5, 2, 5, "harmonic", None, 0),
                    (2.0, 0.5, 3, 7, "slide_up", 9, 3, "Slide"),
                    (2.5, 0.5, 2, 7, "", None, 1),
                    (3.0, 0.5, 2, 9, "", None, 3),
                    (3.5, 0.5, 1, 8, "", None, 2),
                ], c)
            else:
                _emit_bar(events, b, [
                    (0.0, 0.5, 3, 7, "", None, 3),
                    (0.5, 0.5, 2, 5, "", None, 1),
                    (1.0, 0.5, 2, 7, "hammer", None, 3),
                    (1.5, 0.5, 1, 5, "", None, 1),
                    (2.0, 1.0, 1, 8, "bend_full", 10, 3, "Full Bend"),
                    (3.0, 0.5, 0, 5, "", None, 1),
                    (3.5, 0.5, 0, 8, "", None, 4),
                ], c)
        elif b % 4 == 2:
            _emit_bar(events, b, [
                (0.0, 0.5, 5, 3, "", None, 1), (0.0, 0.5, 4, 5, "", None, 3),
                (0.5, 0.5, 2, 7, "", None, 2),
                (1.0, 0.5, 2, 5, "pull", None, 1),
                (1.5, 0.5, 3, 7, "", None, 3),
                (2.0, 0.5, 2, 5, "", None, 1),
                (2.5, 0.5, 2, 7, "bend_full", 9, 3, "Bend"),
                (3.0, 0.5, 1, 8, "", None, 4),
                (3.5, 0.5, 0, 8, "", None, 4),
            ], c)
        else:
            if b == 15:
                _emit_bar(events, b, [
                    (0.0, 0.25, 0, 12, "", None, 1),
                    (0.25, 0.25, 0, 15, "hammer", None, 4),
                    (0.5, 0.25, 0, 12, "pull", None, 1),
                    (0.75, 0.25, 1, 15, "", None, 4),
                    (1.0, 1.0, 0, 15, "bend_full", 17, 3, "Screamer"),
                    (2.0, 2.0, 0, 17, "vibrato", None, 4, "Vibrato"),
                ], c)
            else:
                _emit_bar(events, b, [
                    (0.0, 0.5, 2, 7, "", None, 3),
                    (0.5, 0.5, 2, 5, "pull", None, 1),
                    (1.0, 0.5, 3, 7, "", None, 3),
                    (1.5, 0.5, 3, 5, "pull", None, 1),
                    (2.0, 1.0, 4, 7, "vibrato", None, 3),
                    (3.0, 0.5, 3, 5, "slide_up", 7, 1),
                    (3.5, 0.5, 2, 5, "", None, 1),
                ], c)

    # MOVEMENT II (Bars 16..39)
    chords_m2_8 = ["Am7", "Am7", "D7", "D7", "Am7", "F", "G", "E7"]
    for i in range(24):
        b = 16 + i
        c = chords_m2_8[i % 8]
        bar_chords[b] = c
        cycle = i // 8
        ph = i % 8

        if ph == 0:
            if cycle == 0:
                _emit_bar(events, b, [
                    (0.0, 1.0, 2, 7, "bend_full", 9, 3, "Full Bend"),
                    (1.0, 0.5, 1, 5, "", None, 1),
                    (1.5, 0.5, 0, 5, "", None, 1),
                    (2.0, 0.5, 0, 8, "", None, 4),
                    (2.5, 0.5, 0, 5, "pull", None, 1),
                    (3.0, 1.0, 1, 8, "bend_full", 10, 3),
                ], c)
            elif cycle == 1:
                _emit_bar(events, b, [
                    (0.0, 0.5, 1, 8, "slide_up", 10, 3, "Slide"),
                    (0.5, 0.5, 1, 10, "", None, 3),
                    (1.0, 1.0, 0, 10, "bend_full", 12, 3, "Full Bend"),
                    (2.0, 0.5, 0, 8, "", None, 1),
                    (2.5, 0.5, 1, 10, "", None, 3),
                    (3.0, 1.0, 1, 8, "vibrato", None, 1),
                ], c)
            else:
                _emit_bar(events, b, [
                    (0.0, 1.5, 1, 13, "bend_full", 15, 3, "Big Bend"),
                    (1.5, 0.5, 0, 12, "", None, 1),
                    (2.0, 0.25, 0, 15, "", None, 4),
                    (2.25, 0.25, 0, 12, "pull", None, 1),
                    (2.5, 0.25, 1, 15, "", None, 4),
                    (2.75, 0.25, 1, 13, "pull", None, 2),
                    (3.0, 1.0, 2, 14, "vibrato", None, 3),
                ], c)
        elif ph == 1:
            _emit_bar(events, b, [
                (0.0, 1.0, 1, 8, "bend_full", 10, 3, "Unison"), (0.0, 1.0, 0, 5, "", None, 1),
                (1.0, 0.5, 1, 8, "bend_full", 10, 3), (1.0, 0.5, 0, 5, "", None, 1),
                (1.5, 0.5, 0, 8, "", None, 4),
                (2.0, 1/3, 0, 8, "", None, 4), (2.0 + 1/3, 1/3, 0, 5, "pull", None, 1), (2.0 + 2/3, 1/3, 1, 8, "", None, 4),
                (3.0, 1/3, 1, 5, "", None, 1), (3.0 + 1/3, 1/3, 2, 8, "", None, 4), (3.0 + 2/3, 1/3, 2, 7, "pull", None, 3),
            ], c)
        elif ph == 2:
            _emit_bar(events, b, [
                (0.0, 0.5, 2, 5, "", None, 1),
                (0.5, 0.5, 2, 6, "hammer", None, 2),
                (1.0, 1.0, 1, 7, "vibrato", None, 3),
                (2.0, 0.5, 1, 5, "", None, 1),
                (2.5, 0.5, 2, 7, "bend_half", 8, 3, "Blue Note"),
                (3.0, 0.5, 2, 5, "", None, 1),
                (3.5, 0.5, 3, 7, "", None, 3),
            ], c)
        elif ph == 3:
            _emit_bar(events, b, [
                (0.0, 0.25, 0, 8, "", None, 4), (0.25, 0.25, 0, 5, "pull", None, 1),
                (0.5, 0.25, 1, 8, "", None, 4), (0.75, 0.25, 1, 5, "pull", None, 1),
                (1.0, 0.25, 2, 8, "", None, 4), (1.25, 0.25, 2, 7, "pull", None, 3),
                (1.5, 0.25, 2, 5, "pull", None, 1), (1.75, 0.25, 3, 7, "", None, 3),
                (2.0, 1.5, 3, 7, "vibrato", None, 3, "Vibrato"),
                (3.5, 0.5, 2, 5, "hammer", None, 1),
            ], c)
        elif ph == 4:
            _emit_bar(events, b, [
                (0.0, 0.5, 2, 9, "slide_up", 11, 3), (0.0, 0.5, 1, 8, "", None, 2),
                (0.5, 0.5, 2, 7, "", None, 1), (0.5, 0.5, 1, 7, "", None, 1),
                (1.0, 0.5, 2, 5, "", None, 1), (1.0, 0.5, 1, 5, "", None, 1),
                (1.5, 0.5, 3, 7, "", None, 3),
                (2.0, 1.0, 1, 10, "bend_full", 12, 3, "Full Bend"),
                (3.0, 0.5, 0, 8, "", None, 1),
                (3.5, 0.5, 0, 10, "", None, 3),
            ], c)
        elif ph == 5:
            _emit_bar(events, b, [
                (0.0, 1.0, 0, 12, "vibrato", None, 4),
                (1.0, 0.5, 0, 10, "", None, 2),
                (1.5, 0.5, 0, 8, "pull", None, 1),
                (2.0, 0.5, 1, 10, "", None, 3),
                (2.5, 0.5, 1, 8, "pull", None, 1),
                (3.0, 1.0, 2, 10, "bend_half", 11, 3),
            ], c)
        elif ph == 6:
            _emit_bar(events, b, [
                (0.0, 0.5, 2, 9, "", None, 2),
                (0.5, 0.5, 1, 8, "", None, 1),
                (1.0, 0.5, 1, 10, "slide_up", 12, 3),
                (1.5, 0.5, 0, 10, "", None, 1),
                (2.0, 1.0, 0, 12, "bend_full", 14, 3, "Full Bend"),
                (3.0, 0.5, 0, 15, "", None, 4),
                (3.5, 0.5, 0, 12, "pull", None, 1),
            ], c)
        else:
            _emit_bar(events, b, [
                (0.0, 1.0, 1, 12, "bend_half", 13, 3, "E7 Pull"),
                (1.0, 0.5, 2, 13, "", None, 2),
                (1.5, 0.5, 2, 9, "pull", None, 1),
                (2.0, 0.5, 3, 9, "", None, 2),
                (2.5, 0.5, 3, 7, "slide_down", 5, 1),
                (3.0, 1.0, 4, 7, "vibrato", None, 3),
            ], c)

    # MOVEMENT III (Bars 40..63)
    chords_m3_4 = ["Am", "F", "G", "Em"]
    for i in range(24):
        b = 40 + i
        c = chords_m3_4[i % 4]
        bar_chords[b] = c
        blk = i // 4

        if i % 4 == 0:
            pos = 5 if blk % 2 == 0 else 7
            f1, f2, f3 = (pos, pos + 2, pos + 3) if pos == 5 else (7, 9, 10)
            _emit_bar(events, b, [
                (0.0, 0.25, 3, f1, "", None, 1, "Legato"), (0.25, 0.25, 3, f2, "hammer", None, 3), (0.5, 0.25, 3, f3, "hammer", None, 4),
                (0.75, 0.25, 2, f1, "", None, 1), (1.0, 0.25, 2, f2, "hammer", None, 3), (1.25, 0.25, 2, f3, "hammer", None, 4),
                (1.5, 0.25, 1, f1, "", None, 1), (1.75, 0.25, 1, f2 + 1, "hammer", None, 3), (2.0, 0.25, 1, f3 + 2, "hammer", None, 4),
                (2.25, 0.25, 0, f1, "", None, 1), (2.5, 0.25, 0, f2 + 1, "hammer", None, 3), (2.75, 0.25, 0, f3 + 2, "hammer", None, 4),
                (3.0, 1.0, 0, f3 + 2, "vibrato", None, 4),
            ], c)
        elif i % 4 == 1:
            _emit_bar(events, b, [
                (0.0, 1/6, 0, 12, "", None, 4), (1/6, 1/6, 0, 10, "pull", None, 2), (2/6, 1/6, 0, 8, "pull", None, 1),
                (3/6, 1/6, 0, 10, "hammer", None, 2), (4/6, 1/6, 0, 12, "hammer", None, 4), (5/6, 1/6, 0, 8, "pull", None, 1),
                (1.0, 1/6, 1, 13, "", None, 4), (1 + 1/6, 1/6, 1, 12, "pull", None, 3), (1 + 2/6, 1/6, 1, 10, "pull", None, 1),
                (1 + 3/6, 1/6, 1, 12, "hammer", None, 3), (1 + 4/6, 1/6, 1, 13, "hammer", None, 4), (1 + 5/6, 1/6, 1, 10, "pull", None, 1),
                (2.0, 1.0, 2, 12, "bend_full", 14, 3, "Bend"),
                (3.0, 1.0, 2, 10, "vibrato", None, 1),
            ], c)
        elif i % 4 == 2:
            _emit_bar(events, b, [
                (0.0, 0.25, 0, 10, "", None, 1), (0.25, 0.25, 0, 12, "hammer", None, 2),
                (0.5, 0.25, 0, 13, "hammer", None, 3), (0.75, 0.25, 0, 15, "slide_up", 17, 4),
                (1.0, 0.25, 0, 17, "", None, 4), (1.25, 0.25, 0, 15, "pull", None, 2),
                (1.5, 0.25, 0, 13, "pull", None, 1), (1.75, 0.25, 0, 15, "hammer", None, 3),
                (2.0, 0.5, 0, 17, "bend_full", 19, 3, "Peak"),
                (2.5, 0.5, 0, 15, "", None, 1),
                (3.0, 0.5, 1, 17, "", None, 3),
                (3.5, 0.5, 0, 15, "", None, 1),
            ], c)
        else:
            if b == 63:
                _emit_bar(events, b, [
                    (0.0, 0.5, 0, 15, "", None, 3),
                    (0.5, 0.5, 0, 12, "pull", None, 1),
                    (1.0, 1.0, 1, 15, "bend_full", 17, 3, "Scream"),
                    (2.0, 2.0, 2, 12, "whammy", None, 1, "Whammy Dive"),
                ], c)
            else:
                _emit_bar(events, b, [
                    (0.0, 0.5, 0, 12, "", None, 1),
                    (0.5, 0.5, 1, 15, "", None, 4),
                    (1.0, 0.5, 1, 12, "pull", None, 1),
                    (1.5, 0.5, 2, 14, "", None, 3),
                    (2.0, 1.0, 2, 12, "vibrato", None, 1),
                    (3.0, 0.5, 2, 9, "slide_down", 7, 1),
                    (3.5, 0.5, 3, 9, "", None, 3),
                ], c)

    # MOVEMENT IV (Bars 64..87)
    chords_m4_4 = ["Am", "G", "F", "E7"]
    for i in range(24):
        b = 64 + i
        c = chords_m4_4[i % 4]
        bar_chords[b] = c
        blk = i // 4

        if blk < 2:
            s_cur = 1 if blk == 0 else 0
            if c == "Am":
                items = (
                    _tap_beat(0.0, s_cur, 12, 5, 8, 1, 4, True, "Tap Am")
                    + _tap_beat(1.0, s_cur, 12, 5, 8, 1, 4, True)
                    + _tap_beat(2.0, s_cur, 15, 5, 8, 1, 4, True)
                    + _tap_beat(3.0, s_cur, 13, 5, 8, 1, 4, True)
                )
            elif c == "G":
                items = (
                    _tap_beat(0.0, s_cur, 12, 3, 7, 1, 4, True, "Tap G")
                    + _tap_beat(1.0, s_cur, 12, 3, 7, 1, 4, True)
                    + _tap_beat(2.0, s_cur, 14, 5, 7, 1, 3, True)
                    + _tap_beat(3.0, s_cur, 12, 5, 7, 1, 3, True)
                )
            elif c == "F":
                items = (
                    _tap_beat(0.0, s_cur, 13, 5, 8, 1, 4, True, "Tap F")
                    + _tap_beat(1.0, s_cur, 13, 5, 8, 1, 4, True)
                    + _tap_beat(2.0, s_cur, 12, 5, 8, 1, 4, True)
                    + _tap_beat(3.0, s_cur, 10, 5, 8, 1, 4, True)
                )
            else:
                items = (
                    _tap_beat(0.0, s_cur, 12, 4, 7, 1, 4, True, "Tap E7")
                    + _tap_beat(1.0, s_cur, 13, 4, 7, 1, 4, True)
                    + _tap_beat(2.0, s_cur, 16, 7, 10, 1, 4, True)
                    + _tap_beat(3.0, s_cur, 17, 8, 12, 1, 4, True)
                )
            _emit_bar(events, b, items, c)
        elif blk < 4:
            if c == "Am":
                items = (
                    _tap_beat(0.0, 1, 15, 8, 12, 1, 4, True, "Climb")
                    + _tap_beat(1.0, 1, 17, 10, 13, 1, 4, True)
                    + _tap_beat(2.0, 0, 17, 10, 12, 1, 3, True)
                    + _tap_beat(3.0, 0, 19, 12, 15, 1, 4, True)
                )
            elif c == "G":
                items = (
                    _tap_beat(0.0, 0, 19, 10, 14, 1, 4, True)
                    + _tap_beat(1.0, 0, 17, 10, 14, 1, 4, True)
                    + _tap_beat(2.0, 1, 17, 8, 12, 1, 4, True)
                    + _tap_beat(3.0, 1, 15, 8, 12, 1, 4, True)
                )
            elif c == "F":
                items = (
                    _tap_beat(0.0, 0, 20, 12, 15, 1, 4, True, "Fret 20")
                    + _tap_beat(1.0, 0, 20, 12, 15, 1, 4, True)
                    + _tap_beat(2.0, 0, 19, 12, 15, 1, 4, True)
                    + _tap_beat(3.0, 0, 17, 10, 13, 1, 4, True)
                )
            else:
                items = (
                    _tap_beat(0.0, 0, 21, 12, 16, 1, 4, True, "Fret 21 Peak")
                    + _tap_beat(1.0, 0, 21, 12, 16, 1, 4, True)
                    + _tap_beat(2.0, 0, 19, 12, 16, 1, 4, True)
                    + [(3.0, 1.0, 0, 17, "vibrato", None, 1, "Release")]
                )
            _emit_bar(events, b, items, c)
        else:
            if i % 4 != 3:
                items = (
                    _tap_beat(0.0, 0, 17, 12, 15, 1, 4, True, "Cross Tap")
                    + _tap_beat(1.0, 1, 17, 12, 15, 1, 4, True)
                    + _tap_beat(2.0, 0, 19, 12, 15, 1, 4, True)
                    + _tap_beat(3.0, 1, 18, 12, 15, 1, 4, True)
                )
                _emit_bar(events, b, items, c)
            else:
                _emit_bar(events, b, [
                    (0.0, 1/3, 0, 19, "tap", None, 2, "Trill Climax"),
                    (1/3, 1/3, 0, 12, "pull", None, 1),
                    (2/3, 1/3, 0, 16, "hammer", None, 4),
                    (1.0, 1.0, 0, 17, "bend_full", 19, 3, "Full Bend"),
                    (2.0, 2.0, 0, 17, "vibrato", None, 3),
                ], c)

    # MOVEMENT V (Bars 88..111)
    chords_m5_8 = ["Fmaj7", "G", "Am", "C", "Fmaj7", "G", "D", "E7"]
    for i in range(24):
        b = 88 + i
        c = chords_m5_8[i % 8]
        bar_chords[b] = c
        ph = i % 8

        if ph == 0:
            _emit_bar(events, b, [
                (0.0, 1.5, 1, 10, "bend_full", 12, 3, "Sing"),
                (1.5, 0.5, 1, 10, "", None, 3),
                (2.0, 1.0, 1, 8, "", None, 1),
                (3.0, 1.0, 2, 9, "vibrato", None, 2),
            ], c)
        elif ph == 1:
            _emit_bar(events, b, [
                (0.0, 1.0, 2, 7, "slide_up", 9, 1),
                (1.0, 1.0, 1, 8, "vibrato", None, 2),
                (2.0, 0.5, 0, 7, "", None, 1),
                (2.5, 0.5, 0, 8, "hammer", None, 2),
                (3.0, 1.0, 0, 10, "bend_full", 12, 3),
            ], c)
        elif ph == 2:
            _emit_bar(events, b, [
                (0.0, 2.0, 0, 12, "vibrato", None, 4, "Vibrato"),
                (2.0, 0.5, 0, 10, "", None, 2),
                (2.5, 0.5, 0, 8, "pull", None, 1),
                (3.0, 1.0, 1, 10, "vibrato", None, 3),
            ], c)
        elif ph == 3:
            _emit_bar(events, b, [
                (0.0, 0.5, 2, 9, "", None, 2), (0.0, 0.5, 0, 8, "", None, 1),
                (0.5, 0.5, 2, 10, "", None, 2), (0.5, 0.5, 0, 10, "", None, 3),
                (1.0, 1.0, 2, 12, "", None, 2), (1.0, 1.0, 0, 12, "", None, 4),
                (2.0, 1.0, 1, 12, "harmonic", None, 0, "Harmonic"),
                (3.0, 1.0, 0, 12, "harmonic", None, 0),
            ], c)
        elif ph == 4:
            _emit_bar(events, b, [
                (0.0, 1.0, 1, 13, "bend_full", 15, 3, "Soar"),
                (1.0, 0.5, 0, 12, "", None, 1),
                (1.5, 0.5, 0, 13, "hammer", None, 2),
                (2.0, 1.0, 0, 15, "bend_full", 17, 3),
                (3.0, 0.5, 0, 17, "", None, 4),
                (3.5, 0.5, 0, 15, "pull", None, 2),
            ], c)
        elif ph == 5:
            _emit_bar(events, b, [
                (0.0, 0.25, 0, 15, "", None, 4), (0.25, 0.25, 0, 13, "pull", None, 2),
                (0.5, 0.25, 0, 12, "pull", None, 1), (0.75, 0.25, 1, 15, "", None, 4),
                (1.0, 1.0, 1, 13, "vibrato", None, 2),
                (2.0, 0.5, 1, 12, "slide_down", 10, 1),
                (2.5, 0.5, 1, 10, "", None, 1),
                (3.0, 1.0, 2, 12, "vibrato", None, 3),
            ], c)
        elif ph == 6:
            _emit_bar(events, b, [
                (0.0, 1.5, 1, 10, "bend_half", 11, 2, "D Major Lift"),
                (1.5, 0.5, 0, 10, "", None, 1),
                (2.0, 0.5, 0, 14, "", None, 4),
                (2.5, 0.5, 0, 12, "pull", None, 2),
                (3.0, 1.0, 1, 15, "vibrato", None, 4),
            ], c)
        else:
            _emit_bar(events, b, [
                (0.0, 1.0, 2, 13, "vibrato", None, 3),
                (1.0, 0.5, 1, 12, "", None, 1),
                (1.5, 0.5, 0, 12, "", None, 1),
                (2.0, 1.0, 0, 16, "slide_up", 17, 3),
                (3.0, 1.0, 0, 17, "vibrato", None, 4),
            ], c)

    # MOVEMENT VI (Bars 112..135)
    chords_m6_8 = ["A5", "D", "A5", "G", "A5", "D", "E", "D"]
    for i in range(24):
        b = 112 + i
        c = chords_m6_8[i % 8]
        bar_chords[b] = c
        ph = i % 4

        if ph == 0:
            _emit_bar(events, b, [
                (0.0, 0.5, 2, 5, "bend_half", 6, 1, "Maj3 Bend"),
                (0.5, 0.5, 1, 5, "", None, 1), (0.5, 0.5, 0, 5, "", None, 1),
                (1.0, 0.5, 4, 0, "palm_mute", None, 0),
                (1.5, 0.5, 2, 7, "bend_full", 9, 3),
                (2.0, 0.5, 1, 5, "", None, 1),
                (2.5, 0.5, 2, 6, "", None, 2),
                (3.0, 1.0, 3, 7, "vibrato", None, 3),
            ], c)
        elif ph == 1:
            _emit_bar(events, b, [
                (0.0, 0.5, 2, 6, "slide_up", 7, 2, "Double Stops"), (0.0, 0.5, 1, 5, "", None, 1),
                (0.5, 0.5, 2, 7, "", None, 2), (0.5, 0.5, 1, 7, "", None, 3),
                (1.0, 0.5, 2, 9, "", None, 3), (1.0, 0.5, 1, 8, "", None, 2),
                (1.5, 0.5, 2, 11, "", None, 3), (1.5, 0.5, 1, 10, "", None, 2),
                (2.0, 1.0, 1, 10, "vibrato", None, 2),
                (3.0, 0.5, 0, 9, "", None, 1),
                (3.5, 0.5, 0, 12, "", None, 4),
            ], c)
        elif ph == 2:
            _emit_bar(events, b, [
                (0.0, 0.25, 0, 12, "", None, 4), (0.25, 0.25, 0, 9, "pull", None, 1),
                (0.5, 0.25, 1, 10, "", None, 2), (0.75, 0.25, 1, 8, "pull", None, 1),
                (1.0, 0.25, 2, 9, "", None, 3), (1.25, 0.25, 2, 7, "pull", None, 1),
                (1.5, 0.5, 2, 5, "bend_half", 6, 1),
                (2.0, 0.5, 3, 7, "", None, 3),
                (2.5, 0.5, 1, 10, "", None, 4),
                (3.0, 1.0, 2, 9, "pinch", None, 3, "Pinch!"),
            ], c)
        else:
            _emit_bar(events, b, [
                (0.0, 0.5, 0, 14, "", None, 3),
                (0.5, 0.5, 0, 12, "pull", None, 1),
                (1.0, 0.5, 1, 15, "bend_full", 17, 3, "Full Bend"),
                (1.5, 0.5, 0, 15, "", None, 4),
                (2.0, 1.0, 0, 17, "vibrato", None, 4),
                (3.0, 0.5, 2, 7, "slide_down", 5, 1),
                (3.5, 0.5, 3, 7, "", None, 3),
            ], c)

    # MOVEMENT VII (Bars 136..159)
    chords_m7_4 = ["Am", "Dm", "E7", "Am"]
    for i in range(24):
        b = 136 + i
        c = chords_m7_4[i % 4]
        bar_chords[b] = c
        ph = i % 4
        blk = i // 4

        if ph == 0:
            _emit_bar(events, b, [
                (0.0, 0.25, 0, 12, "", None, 1, "Pedal Run"), (0.25, 0.25, 0, 17, "", None, 4),
                (0.5, 0.25, 0, 12, "", None, 1), (0.75, 0.25, 0, 16, "", None, 3),
                (1.0, 0.25, 0, 12, "", None, 1), (1.25, 0.25, 0, 15, "", None, 2),
                (1.5, 0.25, 0, 12, "", None, 1), (1.75, 0.25, 0, 13, "", None, 2),
                (2.0, 0.25, 0, 12, "", None, 1), (2.25, 0.25, 1, 15, "", None, 4),
                (2.5, 0.25, 1, 13, "pull", None, 2), (2.75, 0.25, 1, 12, "pull", None, 1),
                (3.0, 1.0, 2, 14, "vibrato", None, 3),
            ], c)
        elif ph == 1:
            _emit_bar(events, b, [
                (0.0, 0.25, 3, 12, "", None, 2, "Dm Arp"), (0.25, 0.25, 2, 10, "", None, 1),
                (0.5, 0.25, 1, 10, "", None, 1), (0.75, 0.25, 0, 10, "", None, 1),
                (1.0, 0.25, 0, 13, "hammer", None, 4), (1.25, 0.25, 0, 10, "pull", None, 1),
                (1.5, 0.25, 1, 13, "", None, 4), (1.75, 0.25, 1, 10, "pull", None, 1),
                (2.0, 1.0, 0, 13, "bend_full", 15, 3, "Full Bend"),
                (3.0, 1.0, 0, 12, "vibrato", None, 1),
            ], c)
        elif ph == 2:
            dim_sets = [
                [(0.0, 0.25, 0, 4, "", None, 1, "Dim7 Climb"), (0.25, 0.25, 0, 7, "hammer", None, 4),
                 (0.5, 0.25, 0, 7, "", None, 1), (0.75, 0.25, 0, 10, "hammer", None, 4),
                 (1.0, 0.25, 0, 10, "", None, 1), (1.25, 0.25, 0, 13, "hammer", None, 4),
                 (1.5, 0.25, 0, 13, "", None, 1), (1.75, 0.25, 0, 16, "hammer", None, 4),
                 (2.0, 0.25, 0, 16, "", None, 1), (2.25, 0.25, 0, 19, "hammer", None, 4),
                 (2.5, 0.5, 0, 17, "", None, 2), (3.0, 1.0, 0, 16, "vibrato", None, 1)],
                [(0.0, 0.25, 1, 5, "", None, 1, "Dim7 Climb"), (0.25, 0.25, 1, 8, "hammer", None, 4),
                 (0.5, 0.25, 1, 8, "", None, 1), (0.75, 0.25, 1, 11, "hammer", None, 4),
                 (1.0, 0.25, 1, 11, "", None, 1), (1.25, 0.25, 1, 14, "hammer", None, 4),
                 (1.5, 0.25, 1, 14, "", None, 1), (1.75, 0.25, 1, 17, "hammer", None, 4),
                 (2.0, 1.0, 0, 16, "bend_half", 17, 2),
                 (3.0, 1.0, 0, 17, "vibrato", None, 3)],
            ]
            _emit_bar(events, b, dim_sets[blk % 2], c)
        else:
            _emit_bar(events, b, [
                (0.0, 1/3, 0, 17, "", None, 4), (1/3, 1/3, 0, 16, "pull", None, 3), (2/3, 1/3, 0, 13, "pull", None, 1),
                (1.0, 1/3, 1, 17, "", None, 4), (1 + 1/3, 1/3, 1, 15, "pull", None, 2), (1 + 2/3, 1/3, 1, 13, "pull", None, 1),
                (2.0, 1.0, 2, 14, "vibrato", None, 2),
                (3.0, 0.5, 2, 13, "", None, 1),
                (3.5, 0.5, 2, 14, "hammer", None, 2),
            ], c)

    # MOVEMENT VIII (Bars 160..191 — Peak Tapping & Fret 22 Fury)
    chords_m8_8 = ["Am", "F", "G", "C", "Dm", "F", "G", "E7"]
    for i in range(32):
        b = 160 + i
        c = chords_m8_8[i % 8]
        bar_chords[b] = c
        ph = i % 8

        if ph in (0, 1):
            f_tap = 20 if ph == 0 else 22
            items = (
                _tap_beat(0.0, 0, f_tap, 12, 17, 1, 3, True, f"Tap f{f_tap}!")
                + _tap_beat(1.0, 0, 19, 12, 15, 1, 3, True)
                + _tap_beat(2.0, 1, 20, 13, 17, 1, 3, True)
                + _tap_beat(3.0, 0, f_tap, 12, 17, 1, 3, True)
            )
            _emit_bar(events, b, items, c)
        elif ph == 2:
            _emit_bar(events, b, [
                (0.0, 0.25, 0, 15, "", None, 1), (0.25, 0.25, 0, 17, "hammer", None, 2),
                (0.5, 0.25, 0, 19, "hammer", None, 3), (0.75, 0.25, 0, 20, "hammer", None, 4),
                (1.0, 1.0, 0, 20, "bend_full", 22, 3, "Fret 20 Bend!"),
                (2.0, 1.0, 0, 22, "vibrato", None, 4, "High D6"),
                (3.0, 0.5, 0, 20, "", None, 3),
                (3.5, 0.5, 0, 19, "pull", None, 2),
            ], c)
        elif ph == 3:
            _emit_bar(events, b, [
                (0.0, 0.25, 0, 20, "", None, 4), (0.25, 0.25, 0, 17, "pull", None, 1),
                (0.5, 0.25, 1, 20, "", None, 4), (0.75, 0.25, 1, 17, "pull", None, 1),
                (1.0, 0.25, 0, 19, "", None, 3), (1.25, 0.25, 0, 15, "pull", None, 1),
                (1.5, 0.25, 1, 18, "", None, 3), (1.75, 0.25, 1, 15, "pull", None, 1),
                (2.0, 1.0, 1, 20, "bend_full", 22, 3, "Screamer"),
                (3.0, 1.0, 0, 17, "vibrato", None, 1),
            ], c)
        elif ph == 4:
            _emit_bar(events, b, [
                (0.0, 1/6, 0, 17, "", None, 4, "Blazing 6s"), (1/6, 1/6, 0, 15, "pull", None, 2), (2/6, 1/6, 0, 13, "pull", None, 1),
                (3/6, 1/6, 1, 17, "", None, 4), (4/6, 1/6, 1, 15, "pull", None, 2), (5/6, 1/6, 1, 13, "pull", None, 1),
                (1.0, 1/6, 2, 16, "", None, 3), (1 + 1/6, 1/6, 2, 14, "pull", None, 1), (1 + 2/6, 1/6, 3, 15, "", None, 3),
                (1 + 3/6, 1/6, 3, 14, "pull", None, 2), (1 + 4/6, 1/6, 3, 12, "pull", None, 1), (1 + 5/6, 1/6, 4, 15, "", None, 4),
                (2.0, 1.0, 3, 12, "vibrato", None, 1),
                (3.0, 0.5, 2, 14, "slide_up", 17, 3),
                (3.5, 0.5, 1, 15, "", None, 2),
            ], c)
        elif ph == 5:
            items = (
                _tap_beat(0.0, 0, 17, 12, 15, 1, 3, True, "Cross Shred")
                + _tap_beat(1.0, 0, 19, 12, 15, 1, 3, True)
                + _tap_beat(2.0, 0, 20, 12, 17, 1, 3, True)
                + _tap_beat(3.0, 0, 22, 13, 17, 1, 3, True)
            )
            _emit_bar(events, b, items, c)
        elif ph == 6:
            _emit_bar(events, b, [
                (0.0, 1.0, 0, 22, "bend_full", 24, 3, "Summit!"),
                (1.0, 0.5, 0, 20, "", None, 2),
                (1.5, 0.5, 0, 19, "pull", None, 1),
                (2.0, 0.5, 1, 20, "", None, 3),
                (2.5, 0.5, 0, 19, "", None, 2),
                (3.0, 1.0, 0, 20, "vibrato", None, 3),
            ], c)
        else:
            if b == 191:
                _emit_bar(events, b, [
                    (0.0, 0.5, 0, 19, "", None, 3),
                    (0.5, 0.5, 0, 16, "pull", None, 1),
                    (1.0, 1.0, 1, 17, "bend_full", 19, 3),
                    (2.0, 2.0, 2, 9, "whammy", None, 1, "Whammy Dive!"),
                ], c)
            else:
                _emit_bar(events, b, [
                    (0.0, 0.5, 0, 19, "", None, 3),
                    (0.5, 0.5, 0, 16, "pull", None, 1),
                    (1.0, 0.5, 1, 17, "", None, 2),
                    (1.5, 0.5, 0, 16, "", None, 1),
                    (2.0, 2.0, 0, 17, "vibrato", None, 2),
                ], c)

    # MOVEMENT IX (Bars 192..215)
    chords_m9 = [
        "F", "G", "Am", "C",
        "F", "G", "Am", "Am",
        "F", "G", "C", "Am",
        "A5", "G5", "F5", "E5",
        "Am", "F", "G", "Em",
        "D", "E5", "A5", "A5",
    ]
    for i in range(24):
        b = 192 + i
        c = chords_m9[i]
        bar_chords[b] = c

        if i < 8:
            if i % 4 == 0:
                _emit_bar(events, b, [
                    (0.0, 1.0, 1, 13, "", None, 2, "Anthem"), (0.0, 1.0, 0, 12, "", None, 1),
                    (1.0, 1.0, 1, 15, "", None, 3), (1.0, 1.0, 0, 13, "", None, 1),
                    (2.0, 1.0, 1, 17, "", None, 3), (2.0, 1.0, 0, 15, "", None, 1),
                    (3.0, 1.0, 1, 15, "", None, 2), (3.0, 1.0, 0, 13, "", None, 1),
                ], c)
            elif i % 4 == 1:
                _emit_bar(events, b, [
                    (0.0, 1.5, 0, 15, "bend_full", 17, 3, "Soaring"),
                    (1.5, 0.5, 0, 15, "", None, 3),
                    (2.0, 1.0, 0, 17, "vibrato", None, 4),
                    (3.0, 0.5, 0, 15, "", None, 2),
                    (3.5, 0.5, 0, 12, "pull", None, 1),
                ], c)
            elif i % 4 == 2:
                _emit_bar(events, b, [
                    (0.0, 2.0, 1, 13, "vibrato", None, 2),
                    (2.0, 0.5, 0, 12, "", None, 1),
                    (2.5, 0.5, 0, 15, "", None, 4),
                    (3.0, 1.0, 0, 17, "vibrato", None, 4),
                ], c)
            else:
                _emit_bar(events, b, [
                    (0.0, 0.5, 0, 17, "", None, 4),
                    (0.5, 0.5, 0, 15, "pull", None, 2),
                    (1.0, 0.5, 0, 12, "pull", None, 1),
                    (1.5, 0.5, 1, 15, "", None, 4),
                    (2.0, 2.0, 1, 13, "vibrato", None, 2),
                ], c)
        elif i < 12:
            if i % 2 == 0:
                _emit_bar(events, b, [
                    (0.0, 0.5, 2, 12, "harmonic", None, 0, "Harmonic"),
                    (0.5, 0.5, 1, 12, "harmonic", None, 0),
                    (1.0, 1.0, 0, 12, "harmonic", None, 0),
                    (2.0, 0.5, 2, 7, "harmonic", None, 0),
                    (2.5, 0.5, 1, 7, "harmonic", None, 0),
                    (3.0, 1.0, 0, 7, "harmonic", None, 0),
                ], c)
            else:
                _emit_bar(events, b, [
                    (0.0, 0.5, 2, 5, "harmonic", None, 0),
                    (0.5, 0.5, 1, 5, "harmonic", None, 0),
                    (1.0, 1.0, 0, 5, "harmonic", None, 0),
                    (2.0, 1.0, 1, 10, "bend_full", 12, 3, "Full Bend"),
                    (3.0, 1.0, 0, 12, "vibrato", None, 4),
                ], c)
        elif i < 16:
            _emit_bar(events, b, [
                (0.0, 1.0, 4, 0 if c == "A5" else 3, "", None, 1, "Band Hit"),
                (0.0, 1.0, 3, 2 if c == "A5" else 5, "", None, 3),
                (1.0, 1/3, 0, 17, "", None, 4), (1 + 1/3, 1/3, 0, 15, "pull", None, 2), (1 + 2/3, 1/3, 0, 12, "pull", None, 1),
                (2.0, 1/3, 1, 15, "", None, 4), (2 + 1/3, 1/3, 1, 13, "pull", None, 2), (2 + 2/3, 1/3, 1, 10, "pull", None, 1),
                (3.0, 1.0, 2, 14, "vibrato", None, 3),
            ], c)
        elif i < 20:
            items = (
                _tap_beat(0.0, 0, 17, 12, 15, 1, 3, True, "Victory Tap")
                + _tap_beat(1.0, 0, 19, 12, 15, 1, 3, True)
                + _tap_beat(2.0, 0, 20, 12, 17, 1, 3, True)
                + _tap_beat(3.0, 0, 19, 12, 15, 1, 3, True)
            )
            _emit_bar(events, b, items, c)
        elif i == 20:
            _emit_bar(events, b, [
                (0.0, 0.25, 3, 7, "", None, 1, "Final Ascent"), (0.25, 0.25, 3, 9, "hammer", None, 3),
                (0.5, 0.25, 2, 7, "", None, 1), (0.75, 0.25, 2, 9, "hammer", None, 3),
                (1.0, 0.25, 1, 8, "", None, 1), (1.25, 0.25, 1, 10, "hammer", None, 3),
                (1.5, 0.25, 0, 8, "", None, 1), (1.75, 0.25, 0, 12, "slide_up", 15, 4),
                (2.0, 1.0, 0, 15, "", None, 2),
                (3.0, 1.0, 0, 17, "vibrato", None, 4),
            ], c)
        elif i == 21:
            _emit_bar(events, b, [
                (0.0, 1.5, 1, 20, "bend_full", 22, 3, "Final Bend!"),
                (1.5, 0.5, 0, 17, "", None, 1),
                (2.0, 2.0, 0, 17, "vibrato", None, 1, "Hold!"),
            ], c)
        elif i == 22:
            _emit_bar(events, b, [
                (0.0, 4.0, 4, 0, "let_ring", None, 0, "BIG A5 FINALE!"),
                (0.0, 4.0, 3, 2, "let_ring", None, 1),
                (0.0, 4.0, 2, 2, "let_ring", None, 2),
                (0.0, 4.0, 1, 5, "let_ring", None, 3),
                (0.0, 4.0, 0, 5, "let_ring", None, 4),
            ], c)
        else:
            _emit_bar(events, b, [
                (0.0, 2.0, 0, 17, "vibrato", None, 4, "Final Ring"),
                (2.0, 2.0, 4, 0, "let_ring", None, 0),
                (2.0, 2.0, 3, 2, "let_ring", None, 1),
                (2.0, 2.0, 0, 5, "let_ring", None, 4),
            ], c)

    phrase = GuitarPhrase(
        title="ERUPTION OF LIGHTNING  —  Van Halen Style Solo Practice",
        subtitle="I. Intro Power Grooves & Unchained Pickup",
        tempo_bpm=132,
        time_sig=(4, 4),
        key_sig="Am",
        prefer_flats=False,
        tuning=list(STANDARD_TUNING),
        tuning_name="Standard (EADGBE)",
        events=events,
    )
    section_markers = [(m["bar_start"] * 4.0, m["short"]) for m in movements]
    return phrase, movements, bar_chords, section_markers


def slice_phrase_bars(
    phrase: GuitarPhrase,
    movements: List[dict],
    bar_chords: List[str],
    bar_start: int,
    bar_end: int,
) -> Tuple[GuitarPhrase, List[dict], List[str], List[Tuple[float, str]]]:
    """Slice a sub-range of bars (re-zeroed to beat 0) for focused movement practice."""
    beat_off = bar_start * 4.0
    beat_lim = bar_end * 4.0
    sub_events: List[GuitarNoteEvent] = []
    for ev in phrase.events:
        if beat_off - 1e-4 <= ev.start_beat < beat_lim - 1e-4:
            sub_events.append(
                GuitarNoteEvent(
                    start_beat=ev.start_beat - beat_off,
                    duration_beats=min(ev.duration_beats, beat_lim - ev.start_beat),
                    string_idx=ev.string_idx,
                    fret=ev.fret,
                    technique=ev.technique,
                    target_fret=ev.target_fret,
                    finger=ev.finger,
                    chord_label=ev.chord_label,
                    cue=ev.cue,
                )
            )
    sub_mvs: List[dict] = []
    for m in movements:
        s0 = max(m["bar_start"], bar_start)
        s1 = min(m["bar_end"], bar_end)
        if s0 < s1:
            nm = dict(m)
            nm["bar_start"] = s0 - bar_start
            nm["bar_end"] = s1 - bar_start
            sub_mvs.append(nm)
    sub_chords = bar_chords[bar_start:bar_end]
    sub_markers = [(m["bar_start"] * 4.0, m["short"]) for m in sub_mvs]
    sub_phrase = GuitarPhrase(
        title=phrase.title,
        subtitle=sub_mvs[0]["name"] if sub_mvs else phrase.subtitle,
        tempo_bpm=phrase.tempo_bpm,
        time_sig=phrase.time_sig,
        key_sig=phrase.key_sig,
        prefer_flats=phrase.prefer_flats,
        tuning=list(phrase.tuning),
        tuning_name=phrase.tuning_name,
        events=sub_events,
    )
    return sub_phrase, sub_mvs, sub_chords, sub_markers


# ==============================================================================
# PART 6: LOUD FULL-BAND 44.1 kHz STEREO DSP AUDIO ENGINE
# ==============================================================================

CHORD_ROOT_MIDI = {
    "A5": 45, "Am": 45, "Am7": 45, "A": 45,
    "G5": 43, "G": 43, "G7": 43,
    "F5": 41, "F": 41, "Fmaj7": 41,
    "E5": 40, "E": 40, "Em": 40, "E7": 40,
    "D5": 38, "D": 38, "Dm": 38, "D7": 38,
    "C5": 48, "C": 48, "Cmaj7": 48,
}

CHORD_TONES_MIDI = {
    "A5":    [45, 52, 57],
    "Am":    [45, 52, 57, 60, 64],
    "Am7":   [45, 52, 55, 60, 64],
    "G5":    [43, 50, 55],
    "G":     [43, 50, 55, 59, 62],
    "F5":    [41, 48, 53],
    "F":     [41, 48, 53, 57, 60],
    "Fmaj7": [41, 48, 52, 57, 60],
    "E5":    [40, 47, 52],
    "Em":    [40, 47, 52, 55, 59],
    "E":     [40, 47, 52, 56, 59],
    "E7":    [40, 47, 50, 56, 59],
    "D5":    [38, 45, 50],
    "D":     [50, 57, 62, 66],
    "Dm":    [50, 57, 62, 65],
    "D7":    [50, 57, 60, 66],
    "C":     [48, 55, 60, 64],
    "C5":    [48, 55, 60],
}


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _biquad_peaking(f0: float, q: float, gain_db: float, sr: int = 44100) -> np.ndarray:
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * f0 / sr
    alpha = math.sin(w0) / (2.0 * q)
    b0 = 1.0 + alpha * A
    b1 = -2.0 * math.cos(w0)
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * math.cos(w0)
    a2 = 1.0 - alpha / A
    return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0], dtype=np.float64)


def _synth_drums(sr: int = 44100) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(1984)

    nk = int(0.36 * sr)
    tk = np.arange(nk) / sr
    fk = 48.0 + 120.0 * np.exp(-tk / 0.026)
    body = np.sin(2.0 * np.pi * np.cumsum(fk) / sr) * np.exp(-tk / 0.115)
    b_c, a_c = signal.butter(2, [850 / (sr / 2), 4500 / (sr / 2)], btype="band")
    click = signal.lfilter(b_c, a_c, rng.normal(0, 1, nk) * np.exp(-tk / 0.005))
    kick = np.tanh(1.7 * (body * 0.95 + click * 0.55))
    kick = (kick / (np.max(np.abs(kick)) + 1e-6) * 0.92).astype(np.float32)

    ns = int(0.42 * sr)
    ts = np.arange(ns) / sr
    sf1 = 186.0 + 98.0 * np.exp(-ts / 0.014)
    sf2 = 312.0 + 135.0 * np.exp(-ts / 0.010)
    shell = (
        0.65 * np.sin(2.0 * np.pi * np.cumsum(sf1) / sr)
        + 0.35 * np.sin(2.0 * np.pi * np.cumsum(sf2) / sr)
    ) * np.exp(-ts / 0.075)
    b_sn, a_sn = signal.butter(2, [1050 / (sr / 2), 8800 / (sr / 2)], btype="band")
    w_l = signal.lfilter(b_sn, a_sn, rng.normal(0, 1, ns))
    w_r = signal.lfilter(b_sn, a_sn, rng.normal(0, 1, ns))
    gate_env = np.where(ts < 0.16, np.exp(-ts / 0.14), np.exp(-0.16 / 0.14) * np.exp(-(ts - 0.16) / 0.025))
    sn_l = np.tanh(1.5 * (shell * 0.85 + w_l * gate_env * 0.80))
    sn_r = np.tanh(1.5 * (shell * 0.85 + w_r * gate_env * 0.80))
    snare = np.stack([sn_l, sn_r], axis=1)
    snare = (snare / (np.max(np.abs(snare)) + 1e-6) * 0.88).astype(np.float32)

    def _hat(dur: float, decay: float, cutoff: float, level: float) -> np.ndarray:
        nh = int(dur * sr)
        th = np.arange(nh) / sr
        ratios = [205.3, 304.1, 369.6, 522.7, 540.0, 800.4]
        met = sum(np.sin(2.0 * np.pi * f * th) for f in ratios) / len(ratios)
        b_h, a_h = signal.butter(2, cutoff / (sr / 2), btype="high")
        raw = signal.lfilter(b_h, a_h, met * 0.38 + rng.normal(0, 1, nh) * 0.82)
        out = raw * np.exp(-th / decay)
        return (out / (np.max(np.abs(out)) + 1e-6) * level).astype(np.float32)

    hat_c = _hat(0.11, 0.026, 6500.0, 0.48)
    hat_o = _hat(0.42, 0.15, 5800.0, 0.52)
    ride = _hat(0.65, 0.24, 3800.0, 0.48)

    nc = int(1.9 * sr)
    tc = np.arange(nc) / sr
    ratios_c = [245.0, 361.0, 487.0, 619.0, 773.0, 991.0, 1340.0]
    met_c = sum(np.sin(2.0 * np.pi * f * tc) for f in ratios_c) / len(ratios_c)
    b_cr, a_cr = signal.butter(2, 3100.0 / (sr / 2), btype="high")
    cr_l = signal.lfilter(b_cr, a_cr, met_c * 0.28 + rng.normal(0, 1, nc) * 0.90) * np.exp(-tc / 0.62)
    cr_r = signal.lfilter(b_cr, a_cr, met_c * 0.28 + rng.normal(0, 1, nc) * 0.90) * np.exp(-tc / 0.64)
    crash = np.stack([cr_l, cr_r], axis=1)
    crash = (crash / (np.max(np.abs(crash)) + 1e-6) * 0.62).astype(np.float32)

    def _tom(f0: float, f1: float) -> np.ndarray:
        nt = int(0.45 * sr)
        tt = np.arange(nt) / sr
        fe = f1 + (f0 - f1) * np.exp(-tt / 0.045)
        sig = np.sin(2.0 * np.pi * np.cumsum(fe) / sr) * np.exp(-tt / 0.16)
        atk = rng.normal(0, 1, nt) * np.exp(-tt / 0.006) * 0.25
        out = np.tanh(1.35 * (sig + atk))
        return (out / (np.max(np.abs(out)) + 1e-6) * 0.78).astype(np.float32)

    nclk = int(0.05 * sr)
    tclk = np.arange(nclk) / sr
    stick = (np.sin(2 * np.pi * 1680.0 * tclk) + 0.5 * np.sin(2 * np.pi * 2450.0 * tclk)) * np.exp(-tclk / 0.008)
    stick = (stick / (np.max(np.abs(stick)) + 1e-6) * 0.75).astype(np.float32)

    return {
        "kick": kick, "snare": snare, "hat_c": hat_c, "hat_o": hat_o,
        "ride": ride, "crash": crash,
        "tom_h": _tom(196.0, 128.0), "tom_m": _tom(148.0, 96.0), "tom_l": _tom(108.0, 68.0),
        "stick": stick,
    }


def _place_mono_pan(buf: np.ndarray, pos: int, sample: np.ndarray, gain: float = 1.0, pan: float = 0.0) -> None:
    if pos < 0 or pos >= buf.shape[0]:
        return
    n = min(len(sample), buf.shape[0] - pos)
    if n <= 0:
        return
    gl = gain * math.sqrt(0.5 * (1.0 - pan))
    gr = gain * math.sqrt(0.5 * (1.0 + pan))
    s = sample[:n]
    buf[pos:pos + n, 0] += s * gl
    buf[pos:pos + n, 1] += s * gr


def _place_stereo(buf: np.ndarray, pos: int, sample: np.ndarray, gain: float = 1.0) -> None:
    if pos < 0 or pos >= buf.shape[0]:
        return
    n = min(sample.shape[0], buf.shape[0] - pos)
    if n <= 0:
        return
    buf[pos:pos + n] += sample[:n] * gain


def _synth_guitar_amp_chain(mono_sig: np.ndarray, sr: int = 44100, gain1: float = 3.6, gain2: float = 2.3) -> np.ndarray:
    sos_hp = signal.butter(2, 125.0 / (sr / 2), btype="high", output="sos")
    sos_mid = _biquad_peaking(1150.0, 1.1, 7.0, sr)[None, :]
    y = signal.sosfilt(sos_hp, mono_sig)
    y = signal.sosfilt(sos_mid, y)

    y = np.tanh(gain1 * y + 0.16) - np.tanh(0.16)
    y = np.tanh(gain2 * y - 0.10) + np.tanh(0.10)

    sos_cab_hp = signal.butter(2, 95.0 / (sr / 2), btype="high", output="sos")
    sos_cab_lp = signal.butter(4, 4250.0 / (sr / 2), btype="low", output="sos")
    sos_bite = _biquad_peaking(2150.0, 1.25, 4.5, sr)[None, :]
    sos_warm = _biquad_peaking(155.0, 1.0, 2.8, sr)[None, :]
    y = signal.sosfilt(sos_cab_hp, y)
    y = signal.sosfilt(sos_cab_lp, y)
    y = signal.sosfilt(sos_bite, y)
    y = signal.sosfilt(sos_warm, y)
    return y.astype(np.float32)


def _synth_picked_string_note(
    n_samples: int,
    freq_curve: np.ndarray,
    sr: int = 44100,
    attack_sec: float = 0.008,
    decay_rate: float = 1.6,
    harmonic_mode: str = "",
    palm_mute: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float64) / sr
    phase = 2.0 * np.pi * np.cumsum(freq_curve) / sr

    if harmonic_mode == "harmonic":
        sig = (
            0.35 * np.sin(phase)
            + 0.70 * np.sin(2.0 * phase) * np.exp(-t * 0.9)
            + 0.35 * np.sin(3.0 * phase) * np.exp(-t * 1.4)
        )
    elif harmonic_mode == "pinch":
        sig = (
            0.25 * np.sin(phase)
            + 0.75 * np.sin(3.0 * phase)
            + 0.45 * np.sin(4.0 * phase) * np.exp(-t * 1.5)
        )
    else:
        max_f = float(np.max(freq_curve))
        max_k = min(9, max(2, int(0.40 * sr / max(40.0, max_f))))
        if palm_mute:
            max_k = min(4, max_k)
        sig = np.zeros(n_samples, dtype=np.float64)
        for k in range(1, max_k + 1):
            amp = (1.0 / (k ** 0.78)) * np.exp(-t * (0.28 * (k - 1)))
            sig += amp * np.sin(k * phase)
        sig *= 0.62

    atk_n = max(8, int(attack_sec * sr))
    env = np.exp(-t * (5.5 if palm_mute else decay_rate))
    if atk_n < n_samples:
        env[:atk_n] *= np.linspace(0.0, 1.0, atk_n)
    rel_n = min(int(0.015 * sr), n_samples // 4)
    if rel_n > 2:
        env[-rel_n:] *= np.linspace(1.0, 0.0, rel_n)

    out = sig * env
    if attack_sec <= 0.010 and rng is not None and n_samples > int(0.02 * sr):
        pn = min(n_samples, int(0.018 * sr))
        pt = np.arange(pn) / sr
        click = rng.normal(0, 0.14, pn) * np.exp(-pt / 0.004)
        out[:pn] += click
    return out.astype(np.float32)


def synthesize_full_band_audio(
    phrase: GuitarPhrase,
    movements: List[dict],
    bar_chords: List[str],
    out_wav_path: str,
    effective_bpm: float,
    count_in_beats: float = 4.0,
    tail_beats: float = 4.0,
    sr: int = 44100,
    lead_gain: float = 1.0,
    backing_gain: float = 1.0,
) -> float:
    t0 = time.time()
    sec_per_beat = 60.0 / float(effective_bpm)
    total_song_beats = float(len(bar_chords) * 4)
    total_beats = count_in_beats + total_song_beats + tail_beats
    total_sec = total_beats * sec_per_beat
    n_tot = int(math.ceil(total_sec * sr))

    def beat_to_samp(b: float) -> int:
        return int(round((b + count_in_beats) * sec_per_beat * sr))

    rng = np.random.default_rng(1981)
    drums = _synth_drums(sr)

    drums_bus = np.zeros((n_tot, 2), dtype=np.float32)
    bass_bus = np.zeros(n_tot, dtype=np.float32)
    rhy_l_bus = np.zeros(n_tot, dtype=np.float32)
    rhy_r_bus = np.zeros(n_tot, dtype=np.float32)
    pad_bus = np.zeros((n_tot, 2), dtype=np.float32)
    lead_raw = np.zeros(n_tot, dtype=np.float32)

    for cb in range(-int(count_in_beats), 0):
        _place_mono_pan(drums_bus, beat_to_samp(float(cb)), drums["stick"], gain=0.88, pan=0.0)

    bar_style = ["drive"] * len(bar_chords)
    for m in movements:
        for b in range(m["bar_start"], min(len(bar_chords), m["bar_end"])):
            bar_style[b] = m["style"]

    for b_idx, chord_name in enumerate(bar_chords):
        b0 = b_idx * 4.0
        st = bar_style[b_idx]
        is_section_start = any(m["bar_start"] == b_idx for m in movements)
        is_section_end = any(m["bar_end"] - 1 == b_idx for m in movements)
        root_m = CHORD_ROOT_MIDI.get(chord_name, 45)
        chord_midis = CHORD_TONES_MIDI.get(chord_name, [45, 52, 57])

        # --- DRUMS ---
        if is_section_start or (b_idx % 8 == 0):
            _place_stereo(drums_bus, beat_to_samp(b0), drums["crash"], gain=0.92)

        if st == "ballad":
            _place_mono_pan(drums_bus, beat_to_samp(b0 + 0.0), drums["kick"], gain=1.05, pan=0.0)
            _place_mono_pan(drums_bus, beat_to_samp(b0 + 1.5), drums["kick"], gain=0.88, pan=0.0)
            _place_stereo(drums_bus, beat_to_samp(b0 + 2.0), drums["snare"], gain=1.05)
            for sub in range(8):
                _place_mono_pan(drums_bus, beat_to_samp(b0 + sub * 0.5), drums["ride"], gain=0.65 if sub % 2 == 0 else 0.45, pan=0.28)
        elif st == "boogie":
            for bt in range(4):
                _place_mono_pan(drums_bus, beat_to_samp(b0 + bt), drums["kick"], gain=0.98 if bt in (0, 2) else 0.72, pan=0.0)
                if bt in (1, 3):
                    _place_stereo(drums_bus, beat_to_samp(b0 + bt), drums["snare"], gain=0.98)
                _place_mono_pan(drums_bus, beat_to_samp(b0 + bt), drums["hat_c"], gain=0.65, pan=-0.25)
                _place_mono_pan(drums_bus, beat_to_samp(b0 + bt + 0.5), drums["hat_o" if bt == 3 else "hat_c"], gain=0.58, pan=-0.25)
        else:
            _place_mono_pan(drums_bus, beat_to_samp(b0 + 0.0), drums["kick"], gain=1.08, pan=0.0)
            _place_mono_pan(drums_bus, beat_to_samp(b0 + 2.0), drums["kick"], gain=1.02, pan=0.0)
            _place_mono_pan(drums_bus, beat_to_samp(b0 + 2.5), drums["kick"], gain=0.90, pan=0.0)
            if st in ("climax", "shred", "finale"):
                _place_mono_pan(drums_bus, beat_to_samp(b0 + 1.5), drums["kick"], gain=0.82, pan=0.0)
                _place_mono_pan(drums_bus, beat_to_samp(b0 + 3.5), drums["kick"], gain=0.84, pan=0.0)
            _place_stereo(drums_bus, beat_to_samp(b0 + 1.0), drums["snare"], gain=1.02)
            _place_stereo(drums_bus, beat_to_samp(b0 + 3.0), drums["snare"], gain=1.05)

            cym = drums["ride"] if st in ("tap", "climax", "finale") else drums["hat_c"]
            for sub in range(8):
                _place_mono_pan(drums_bus, beat_to_samp(b0 + sub * 0.5), cym, gain=0.72 if sub % 2 == 0 else 0.50, pan=0.25 if st in ("tap", "climax") else -0.22)

        if (is_section_end or b_idx % 8 == 7) and b_idx < len(bar_chords) - 2:
            _place_stereo(drums_bus, beat_to_samp(b0 + 2.0), drums["snare"], gain=0.95)
            _place_mono_pan(drums_bus, beat_to_samp(b0 + 2.5), drums["tom_h"], gain=0.92, pan=-0.35)
            _place_mono_pan(drums_bus, beat_to_samp(b0 + 3.0), drums["tom_m"], gain=0.95, pan=0.0)
            _place_mono_pan(drums_bus, beat_to_samp(b0 + 3.5), drums["tom_l"], gain=1.00, pan=0.38)
            _place_mono_pan(drums_bus, beat_to_samp(b0 + 3.75), drums["tom_l"], gain=0.85, pan=0.38)

        # --- BASS ---
        if b_idx == len(bar_chords) - 1:
            pos_b = beat_to_samp(b0)
            nb_len = max(64, min(n_tot - pos_b, beat_to_samp(b0 + 7.5) - pos_b))
            f0 = _midi_to_hz(root_m - 12 if root_m >= 48 else root_m)
            t_b = np.arange(nb_len, dtype=np.float64) / sr
            bw = (np.sin(2 * np.pi * f0 * t_b) + 0.45 * np.sin(4 * np.pi * f0 * t_b) * np.exp(-t_b * 1.5)) * np.exp(-t_b * 0.65)
            bass_bus[pos_b:pos_b + nb_len] += bw.astype(np.float32) * 0.85
        elif st == "ballad":
            for half_i in range(2):
                pos = beat_to_samp(b0 + half_i * 2.0)
                n_b = max(64, int(2.0 * sec_per_beat * sr))
                f0 = _midi_to_hz((root_m - 12 if root_m >= 48 else root_m) + (7 if half_i == 1 and b_idx % 2 == 1 else 0))
                t_b = np.arange(n_b, dtype=np.float64) / sr
                bw = (np.sin(2 * np.pi * f0 * t_b) + 0.50 * np.sin(4 * np.pi * f0 * t_b) * np.exp(-t_b * 2.0) + 0.18 * np.sin(6 * np.pi * f0 * t_b) * np.exp(-t_b * 4.0)) * np.exp(-t_b * 0.9)
                atk = min(int(0.008 * sr), n_b)
                bw[:atk] *= np.linspace(0, 1, atk)
                end_p = min(n_tot, pos + n_b)
                if end_p > pos:
                    bass_bus[pos:end_p] += bw[:end_p - pos].astype(np.float32) * 0.95
        else:
            base_m = root_m - 12 if root_m >= 48 else root_m
            for sub in range(8):
                pos = beat_to_samp(b0 + sub * 0.5)
                n_b = max(64, int(0.52 * sec_per_beat * sr))
                m_note = base_m + (12 if sub == 7 else (7 if sub == 5 and b_idx % 4 == 3 else 0))
                f0 = _midi_to_hz(m_note)
                t_b = np.arange(n_b, dtype=np.float64) / sr
                bw = (
                    np.sin(2 * np.pi * f0 * t_b)
                    + 0.52 * np.sin(4 * np.pi * f0 * t_b) * np.exp(-t_b * 2.5)
                    + 0.22 * np.sin(6 * np.pi * f0 * t_b) * np.exp(-t_b * 4.5)
                ) * np.exp(-t_b * 2.2)
                atk = min(int(0.006 * sr), n_b)
                bw[:atk] *= np.linspace(0, 1, atk)
                rel = min(int(0.015 * sr), n_b)
                bw[-rel:] *= np.linspace(1, 0, rel)
                end_p = min(n_tot, pos + n_b)
                if end_p > pos:
                    bass_bus[pos:end_p] += bw[:end_p - pos].astype(np.float32) * (0.95 if sub % 2 == 0 else 0.78)

        # --- STEREO RHYTHM GUITARS ---
        if b_idx == len(bar_chords) - 1:
            pos = beat_to_samp(b0)
            n_r = max(64, int(7.5 * sec_per_beat * sr))
            t_r = np.arange(n_r, dtype=np.float64) / sr
            ch_sig_l = np.zeros(n_r, dtype=np.float64)
            ch_sig_r = np.zeros(n_r, dtype=np.float64)
            for m_n in chord_midis[:4]:
                f_l = _midi_to_hz(m_n)
                f_r = f_l * 1.0018
                for k in range(1, 6):
                    ch_sig_l += (1.0 / k) * np.sin(k * 2 * np.pi * f_l * t_r)
                    ch_sig_r += (1.0 / k) * np.sin(k * 2 * np.pi * f_r * t_r)
            env_r = np.exp(-t_r * 0.6)
            atk = min(int(0.01 * sr), n_r)
            env_r[:atk] *= np.linspace(0, 1, atk)
            end_p = min(n_tot, pos + n_r)
            if end_p > pos:
                rhy_l_bus[pos:end_p] += (ch_sig_l[:end_p - pos] * env_r[:end_p - pos]).astype(np.float32) * 0.35
                rhy_r_bus[pos:end_p] += (ch_sig_r[:end_p - pos] * env_r[:end_p - pos]).astype(np.float32) * 0.35
        elif st == "ballad":
            for half_i in range(2):
                pos = beat_to_samp(b0 + half_i * 2.0)
                n_r = max(64, int(2.05 * sec_per_beat * sr))
                t_r = np.arange(n_r, dtype=np.float64) / sr
                ch_l = np.zeros(n_r, dtype=np.float64)
                ch_r = np.zeros(n_r, dtype=np.float64)
                for m_n in chord_midis[:3]:
                    fl = _midi_to_hz(m_n)
                    fr = fl * 1.0016
                    for k in range(1, 5):
                        ch_l += (1.0 / k) * np.sin(k * 2 * np.pi * fl * t_r)
                        ch_r += (1.0 / k) * np.sin(k * 2 * np.pi * fr * t_r)
                env_r = np.exp(-t_r * 1.1)
                atk = min(int(0.012 * sr), n_r)
                env_r[:atk] *= np.linspace(0, 1, atk)
                end_p = min(n_tot, pos + n_r)
                if end_p > pos:
                    rhy_l_bus[pos:end_p] += (ch_l[:end_p - pos] * env_r[:end_p - pos]).astype(np.float32) * 0.28
                    rhy_r_bus[pos:end_p] += (ch_r[:end_p - pos] * env_r[:end_p - pos]).astype(np.float32) * 0.28
        else:
            for sub in range(8):
                is_accent = sub in (0, 3, 4) if st in ("intro", "boogie") else sub in (0, 4)
                dur_b = 0.95 if is_accent else 0.44
                pos = beat_to_samp(b0 + sub * 0.5)
                n_r = max(64, int(dur_b * sec_per_beat * sr))
                t_r = np.arange(n_r, dtype=np.float64) / sr
                ch_l = np.zeros(n_r, dtype=np.float64)
                ch_r = np.zeros(n_r, dtype=np.float64)
                notes_use = chord_midis[:3] if is_accent else chord_midis[:2]
                max_k = 5 if is_accent else 3
                for m_n in notes_use:
                    fl = _midi_to_hz(m_n)
                    fr = fl * 1.0017
                    for k in range(1, max_k + 1):
                        ch_l += (1.0 / (k ** 0.9)) * np.sin(k * 2 * np.pi * fl * t_r)
                        ch_r += (1.0 / (k ** 0.9)) * np.sin(k * 2 * np.pi * fr * t_r)
                env_r = np.exp(-t_r * (2.2 if is_accent else 7.0))
                atk = min(int(0.006 * sr), n_r)
                env_r[:atk] *= np.linspace(0, 1, atk)
                gain_ch = 0.34 if is_accent else 0.22
                end_p = min(n_tot, pos + n_r)
                if end_p >pos:
                    rhy_l_bus[pos:end_p] += (ch_l[:end_p - pos] * env_r[:end_p - pos]).astype(np.float32) * gain_ch
                pos_r = min(n_tot - 1, pos + int(0.009 * sr))
                end_pr = min(n_tot, pos_r + n_r)
                if end_pr > pos_r:
                    rhy_r_bus[pos_r:end_pr] += (ch_r[:end_pr - pos_r] * env_r[:end_pr - pos_r]).astype(np.float32) * gain_ch

        # --- 80s ARENA SYNTH PAD ---
        if st in ("ballad", "boogie", "finale"):
            pos = beat_to_samp(b0)
            n_p = max(64, int(4.1 * sec_per_beat * sr))
            t_p = np.arange(n_p, dtype=np.float64) / sr
            p_l = np.zeros(n_p, dtype=np.float64)
            p_r = np.zeros(n_p, dtype=np.float64)
            for m_n in chord_midis[:3]:
                f1 = _midi_to_hz(m_n + 12)
                p_l += np.sin(2 * np.pi * f1 * 0.9985 * t_p) + 0.3 * np.sin(4 * np.pi * f1 * 0.9985 * t_p)
                p_r += np.sin(2 * np.pi * f1 * 1.0015 * t_p) + 0.3 * np.sin(4 * np.pi * f1 * 1.0015 * t_p)
            env_p = np.ones(n_p, dtype=np.float64)
            atk_p = min(int(0.08 * sr), n_p // 4)
            rel_p = min(int(0.10 * sr), n_p // 4)
            if atk_p > 0:
                env_p[:atk_p] = np.linspace(0, 1, atk_p)
            if rel_p > 0:
                env_p[-rel_p:] = np.linspace(1, 0, rel_p)
            end_p = min(n_tot, pos + n_p)
            if end_p > pos:
                pad_bus[pos:end_p, 0] += (p_l[:end_p - pos] * env_p[:end_p - pos]).astype(np.float32) * 0.14
                pad_bus[pos:end_p, 1] += (p_r[:end_p - pos] * env_p[:end_p - pos]).astype(np.float32) * 0.14

    bass_bus = np.tanh(1.55 * bass_bus)
    sos_b_lp = signal.butter(2, 1600.0 / (sr / 2), btype="low", output="sos")
    bass_bus = signal.sosfilt(sos_b_lp, bass_bus).astype(np.float32)

    rhy_l_amp = _synth_guitar_amp_chain(rhy_l_bus, sr, gain1=3.1, gain2=2.0)
    rhy_r_amp = _synth_guitar_amp_chain(rhy_r_bus, sr, gain1=3.1, gain2=2.0)

    # --- LEAD GUITAR ("BROWN SOUND") ---
    for ev in phrase.events:
        if ev.fret < 0:
            continue
        pos = beat_to_samp(ev.start_beat)
        dur_b = ev.duration_beats + (0.12 if ev.technique in ("vibrato", "let_ring") else 0.03)
        n_s = max(64, int(round(dur_b * sec_per_beat * sr)))
        if pos >= n_tot:
            continue

        m0 = ev.sounding_midi(phrase.tuning)
        f0 = _midi_to_hz(m0)
        t_ev = np.arange(n_s, dtype=np.float64) / sr
        freq_curve = np.full(n_s, f0, dtype=np.float64)

        if ev.technique == "bend_full":
            rise_t = min(0.18, dur_b * sec_per_beat * 0.45)
            bend_semi = 2.0 * (1.0 - np.exp(-t_ev / max(0.03, rise_t * 0.45)))
            vib = 0.25 * np.sin(2.0 * np.pi * 5.8 * t_ev) * np.clip((t_ev - rise_t) / 0.12, 0.0, 1.0)
            freq_curve = f0 * (2.0 ** ((bend_semi + vib) / 12.0))
        elif ev.technique == "bend_half":
            rise_t = min(0.14, dur_b * sec_per_beat * 0.40)
            bend_semi = 1.0 * (1.0 - np.exp(-t_ev / max(0.03, rise_t * 0.45)))
            freq_curve = f0 * (2.0 ** (bend_semi / 12.0))
        elif ev.technique in ("slide_up", "slide_down") and ev.target_fret is not None:
            m1 = fret_to_midi(ev.string_idx, ev.target_fret, phrase.tuning)
            semi_diff = float(m1 - m0)
            glide = semi_diff * np.clip((t_ev / max(0.05, dur_b * sec_per_beat * 0.7)) ** 1.3, 0.0, 1.0)
            freq_curve = f0 * (2.0 ** (glide / 12.0))
        elif ev.technique == "whammy":
            dive_semi = -8.5 * np.clip(t_ev / max(0.25, dur_b * sec_per_beat * 0.85), 0.0, 1.0) ** 1.4
            freq_curve = f0 * (2.0 ** (dive_semi / 12.0))
        elif ev.technique == "vibrato" or ev.duration_beats >= 0.99:
            vib_amp = 0.34 if ev.technique == "vibrato" else 0.20
            vib_ramp = np.clip((t_ev - 0.10) / 0.18, 0.0, 1.0)
            freq_curve = f0 * (2.0 ** ((vib_amp * vib_ramp * np.sin(2.0 * np.pi * 5.8 * t_ev)) / 12.0))

        is_legato = ev.technique in ("hammer", "pull", "tap")
        note_sig = _synth_picked_string_note(
            n_s, freq_curve, sr=sr,
            attack_sec=0.012 if is_legato else 0.005,
            decay_rate=1.1 if ev.duration_beats >= 1.0 else 2.0,
            harmonic_mode=ev.technique if ev.technique in ("harmonic", "pinch") else "",
            palm_mute=(ev.technique == "palm_mute"),
            rng=rng,
        )

        end_p = min(n_tot, pos + n_s)
        if end_p > pos:
            lead_raw[pos:end_p] += note_sig[:end_p - pos] * 0.48

    lead_amp = _synth_guitar_amp_chain(lead_raw, sr, gain1=3.8, gain2=2.5)
    sos_pres = _biquad_peaking(2450.0, 1.4, 3.0, sr)[None, :]
    lead_amp = signal.sosfilt(sos_pres, lead_amp).astype(np.float32)

    # EVH Stereo Tape Echo (~295 ms + ~590 ms)
    d1 = int(0.295 * sr)
    d2 = int(0.590 * sr)
    sos_echo_lp = signal.butter(2, 2300.0 / (sr / 2), btype="low", output="sos")
    echo_src = signal.sosfilt(sos_echo_lp, lead_amp).astype(np.float32)

    lead_stereo = np.zeros((n_tot, 2), dtype=np.float32)
    lead_stereo[:, 0] = lead_amp * 0.88
    lead_stereo[:, 1] = lead_amp * 0.72
    if d1 < n_tot:
        lead_stereo[d1:, 1] += echo_src[:-d1] * 0.42
        lead_stereo[d1:, 0] += echo_src[:-d1] * 0.14
    if d2 < n_tot:
        lead_stereo[d2:, 0] += echo_src[:-d2] * 0.16
        lead_stereo[d2:, 1] += echo_src[:-d2] * 0.18

    def _rms_norm(arr: np.ndarray, target_rms: float) -> np.ndarray:
        r = float(np.sqrt(np.mean(arr ** 2))) + 1e-8
        return arr * (target_rms / r)

    drums_bus = _rms_norm(drums_bus, 0.22) * backing_gain
    bass_st = _rms_norm(np.stack([bass_bus, bass_bus], axis=1), 0.16) * backing_gain
    rhy_st = _rms_norm(
        np.stack([0.82 * rhy_l_amp + 0.28 * rhy_r_amp, 0.28 * rhy_l_amp + 0.82 * rhy_r_amp], axis=1),
        0.19,
    ) * backing_gain
    pad_st = _rms_norm(pad_bus, 0.08) * backing_gain

    backing_mix = drums_bus + bass_st + rhy_st + pad_st
    lead_norm = _rms_norm(lead_stereo, 0.27) * lead_gain

    master = np.tanh((backing_mix + lead_norm) * 1.15)
    peak = float(np.max(np.abs(master))) + 1e-8
    master = master * (0.92 / max(0.92, peak))

    # Write 16-bit PCM Stereo WAV
    master_16 = np.clip(master * 32767.0, -32768.0, 32767.0).astype(np.int16)
    with wave.open(out_wav_path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(master_16.tobytes())

    elapsed = time.time() - t0
    print(f"[AUDIO] Synthesized {total_sec:.1f}s full-band audio in {elapsed:.2f}s -> {out_wav_path}")
    return total_sec


# ==============================================================================
# PART 7: 1920x1080 HIGH-PERFORMANCE VIDEO RENDERER & FFMPEG MUXER
# ==============================================================================

def render_playalong_video(
    phrase: GuitarPhrase,
    movements: List[dict],
    bar_chords: List[str],
    section_markers: List[Tuple[float, str]],
    audio_wav_path: str,
    output_mp4_path: str,
    effective_bpm: float,
    fps: int = 30,
    count_in_beats: float = 4.0,
    tail_beats: float = 4.0,
    bars_per_page: int = 4,
    preview_seconds: Optional[float] = None,
    fret_max: int = 22,
) -> None:
    """
    Renders the synchronized 1920x1080 playalong MP4 video via direct rawvideo pipe to ffmpeg.
    Uses pre-rendered difference-matted staff layers for ultra-fast rendering.
    """
    W, H = 1920, 1080
    sec_per_beat = 60.0 / float(effective_bpm)
    total_song_beats = float(len(bar_chords) * 4)
    total_beats = count_in_beats + total_song_beats + tail_beats
    total_sec = total_beats * sec_per_beat

    if preview_seconds is not None and preview_seconds > 0.0:
        total_sec = min(total_sec, preview_seconds)
        total_frames = int(round(total_sec * fps))
        print(f"[PREVIEW] Rendering preview clip: {total_sec:.1f}s ({total_frames} frames @ {fps} fps)")
    else:
        total_frames = int(round(total_sec * fps))
        print(f"[VIDEO] Rendering full {total_sec:.1f}s playalong ({total_frames} frames @ {fps} fps)")

    # Layout Coordinates (1920x1080 Daylight Canvas)
    r_header = (24, 20, 1872, 100)
    r_chord_now = (24, 134, 306, 236)
    r_chord_next = (24, 382, 306, 236)
    r_sheet_tab = (344, 134, 1552, 484)
    r_fretboard = (24, 630, 1872, 290)
    r_scrubber = (24, 932, 1872, 54)
    r_legend = (24, 998, 1872, 56)

    # Pre-render 4-bar page layers for the Sheet & TAB view
    beats_per_page = bars_per_page * 4.0
    num_pages = int(math.ceil(total_song_beats / beats_per_page))
    print(f"[CACHE] Pre-rendering {num_pages} Sheet+TAB pages ({bars_per_page} bars/page)...")
    t_cache_0 = time.time()

    page_cache: List[dict] = []
    for p_idx in range(num_pages):
        b0 = p_idx * beats_per_page
        b1 = min(total_song_beats, (p_idx + 1) * beats_per_page)
        bg, fg_b, alpha, geom = prepare_synced_sheet_and_tab_layers(
            (r_sheet_tab[2], r_sheet_tab[3]),
            phrase, beat_start=b0, beat_end=b1,
            show_note_names_on_sheet=True,
        )
        page_cache.append({
            "b0": b0, "b1": b1,
            "bg": bg, "fg_b": fg_b, "alpha": alpha, "geom": geom,
        })
    print(f"[CACHE] Cached {num_pages} pages in {time.time() - t_cache_0:.2f}s")

    # Precompute Chord Voicings & Fretboard Scale Maps per Movement
    movement_scale_cache: List[dict] = []
    for m in movements:
        s_name = m.get("scale_name", "Minor Pentatonic")
        s_root = m.get("scale_root", 9)
        ivs, degs = SCALES.get(s_name, SCALES["Minor Pentatonic"])
        target_pcs = [(s_root + iv) % 12 for iv in ivs]
        scale_pos = find_fretboard_positions(target_pcs, phrase.tuning, fret_min=0, fret_max=fret_max)
        deg_map = {(s_root + iv) % 12: d for iv, d in zip(ivs, degs)}
        movement_scale_cache.append({
            "scale_name": s_name, "scale_root": s_root,
            "positions": scale_pos, "deg_map": deg_map,
        })

    # Prepare static Fretboard background image
    fb_bg_base = np.full((H, W, 3), THEME.bg_white, dtype=np.uint8)
    fb_geom = draw_fretboard_visualizer(
        fb_bg_base, r_fretboard, tuning=phrase.tuning, fret_min=0, fret_max=fret_max,
        title="22-FRET POSITION MAP  •  VAN HALEN LEAD MATRIX",
    )
    fb_rect = fb_geom["rect"]
    fb_clean_roi = fb_bg_base[fb_rect[1]:fb_rect[1] + fb_rect[3], fb_rect[0]:fb_rect[0] + fb_rect[2]].copy()

    # Verify ffmpeg
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH! Please install ffmpeg to render MP4 video.")

    ffmpeg_cmd = [
        ffmpeg_bin, "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{W}x{H}",
        "-pix_fmt", "bgr24",
        "-r", str(fps),
        "-i", "-",                       # stdin pipe
        "-i", audio_wav_path,            # synthesized audio
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "fast",
        "-crf", "18",
        "-c:a", "aac",
        "-b:a", "256k",
        "-shortest",
        output_mp4_path,
    ]

    print(f"[FFMPEG] Spawning encoder: {' '.join(ffmpeg_cmd)}")
    pipe = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    # Frame buffer
    frame = np.full((H, W, 3), THEME.bg_white, dtype=np.uint8)
    draw_legend_strip(frame, r_legend)

    t_render_start = time.time()
    last_print_time = t_render_start
    cached_movement_idx = -1
    active_m_info = movements[0]
    cached_scale_info = movement_scale_cache[0]

    for frame_idx in range(total_frames):
        current_time_sec = frame_idx / float(fps)
        playhead_beat = (current_time_sec / sec_per_beat) - count_in_beats

        # Movement tracking
        if playhead_beat >= 0.0:
            cur_bar = int(playhead_beat // 4.0)
            cur_m_idx = 0
            for idx_m, m in enumerate(movements):
                if m["bar_start"] <= cur_bar < m["bar_end"]:
                    cur_m_idx = idx_m
                    break
            if cur_m_idx != cached_movement_idx:
                cached_movement_idx = cur_m_idx
                active_m_info = movements[cur_m_idx]
                cached_scale_info = movement_scale_cache[cur_m_idx]

        # Active note events
        act_events = _active_events_at_beat(phrase.events, playhead_beat) if playhead_beat >= 0.0 else []
        callout_parts = []
        for ev in act_events:
            m_a = ev.sounding_midi(phrase.tuning)
            n_a = midi_to_note_name(m_a)
            t_str = f" ({ev.technique.replace('_', ' ')})" if ev.technique else ""
            callout_parts.append(f"{n_a} [Str {ev.string_idx + 1}, f{ev.fret}]{t_str}")
        callout_str = "  •  ".join(callout_parts) if callout_parts else ("COUNT-IN" if playhead_beat < 0 else "Sustain / Rest")

        # 1. Header Banner
        draw_header_banner(
            frame, r_header, phrase, playhead_beat=playhead_beat,
            active_callout=f"{active_m_info['short']}  |  {callout_str}",
            effective_bpm=effective_bpm,
        )

        # 2. Chord Cards (NOW / NEXT)
        cur_bar_clamped = max(0, min(len(bar_chords) - 1, int(max(0.0, playhead_beat) // 4.0)))
        now_chord_name = bar_chords[cur_bar_clamped]
        next_chord_name = bar_chords[min(len(bar_chords) - 1, cur_bar_clamped + 1)]

        now_voicing = CHORD_LIBRARY.get(now_chord_name, CHORD_LIBRARY["A5"])
        next_voicing = CHORD_LIBRARY.get(next_chord_name, CHORD_LIBRARY["A5"])

        draw_chord_diagram_card(
            frame, r_chord_now, now_voicing, tuning=phrase.tuning, active=True,
            show_notes=True, show_fingers=True, show_strum=True, compact=True,
            badge_label=f"NOW • BAR {cur_bar_clamped + 1}",
        )
        draw_chord_diagram_card(
            frame, r_chord_next, next_voicing, tuning=phrase.tuning, active=False,
            show_notes=True, show_fingers=False, show_strum=False, compact=True,
            badge_label=f"NEXT • BAR {cur_bar_clamped + 2}",
        )

        # 3. Synchronized Sheet Music + 6-String TAB Panel
        page_idx = max(0, min(num_pages - 1, int(max(0.0, playhead_beat) // beats_per_page)))
        p_data = page_cache[page_idx]
        b0_p, b1_p = p_data["b0"], p_data["b1"]
        geom_p = p_data["geom"]

        rx, ry, rw, rh = r_sheet_tab
        # Start from base background
        roi_target = p_data["bg"].copy()

        # Draw royal-blue playhead highlight band & cursor on base background BEFORE blitting notes
        if b0_p - 1e-4 <= playhead_beat <= b1_p + 1e-4:
            px = geom_p["x_music_start"] + ((playhead_beat - b0_p) / max(1e-4, b1_p - b0_p)) * geom_p["usable_w"]
            top_y = geom_p["top_cursor_y"]
            bot_y = geom_p["bot_cursor_y"]

            band_w = 38
            draw_rounded_rect(
                roi_target, (int(round(px - band_w / 2.0)), top_y, band_w, bot_y - top_y),
                8, fill_bgr=THEME.playhead_band_bgr, border_bgr=None, alpha=0.55,
            )
            cv2.line(roi_target, (int(round(px)), top_y), (int(round(px)), bot_y), THEME.playhead_bgr, 3, cv2.LINE_AA)
            tri_top = np.array([[int(round(px)), top_y + 10], [int(round(px)) - 8, top_y - 4], [int(round(px)) + 8, top_y - 4]], dtype=np.int32)
            cv2.fillPoly(roi_target, [tri_top], THEME.playhead_bgr, cv2.LINE_AA)
            tri_bot = np.array([[int(round(px)), bot_y - 10], [int(round(px)) - 8, bot_y + 4], [int(round(px)) + 8, bot_y + 4]], dtype=np.int32)
            cv2.fillPoly(roi_target, [tri_bot], THEME.playhead_bgr, cv2.LINE_AA)

        # Blit foreground notes over background + playhead using precomputed alpha matte
        alpha_p = p_data["alpha"]
        fg_p = p_data["fg_b"]
        blended_roi = roi_target.astype(np.float32) * (1.0 - alpha_p) + fg_p.astype(np.float32) * alpha_p
        np.clip(blended_roi, 0, 255, out=blended_roi)
        frame[ry:ry + rh, rx:rx + rw] = blended_roi.astype(np.uint8)

        # Active note callout pulse over TAB pill
        if act_events and b0_p - 1e-4 <= playhead_beat <= b1_p + 1e-4:
            for ev in act_events:
                if ev.fret >= 0:
                    ev_x = geom_p["x_music_start"] + ((ev.start_beat - b0_p) / max(1e-4, b1_p - b0_p)) * geom_p["usable_w"]
                    ev_y = geom_p["y_tab_top"] + ev.string_idx * geom_p["tab_sp"]
                    draw_rounded_rect(
                        frame, (int(round(rx + ev_x - 18)), int(round(ry + ev_y - 15)), 36, 30),
                        8, fill_bgr=None, border_bgr=THEME.playhead_bgr, thickness=3,
                    )

        # 4. Fretboard Visualizer
        frame[fb_rect[1]:fb_rect[1] + fb_rect[3], fb_rect[0]:fb_rect[0] + fb_rect[2]] = fb_clean_roi.copy()
        draw_fretboard_visualizer(
            frame, r_fretboard, tuning=phrase.tuning, fret_min=0, fret_max=fret_max,
            scale_positions=cached_scale_info["positions"],
            scale_degree_map=cached_scale_info["deg_map"],
            title=f"22-FRET POSITION MAP  •  {active_m_info['name']} ({cached_scale_info['scale_name']})",
            show_note_names=True,
        )
        if act_events:
            draw_active_fretboard_overlay(frame, (0, 0), fb_geom, phrase.tuning, act_events)

        # 5. Beat Timeline Scrubber
        draw_beat_timeline_scrubber(
            frame, r_scrubber, total_beats=total_song_beats, beats_per_bar=4.0,
            playhead_beat=max(0.0, playhead_beat), section_markers=section_markers,
        )

        # Write frame to ffmpeg stdin pipe
        try:
            pipe.stdin.write(frame.tobytes())
        except (BrokenPipeError, IOError):
            print("\n[FFMPEG] Pipe broken or closed unexpectedly!")
            break

        # Progress reporting
        now_time = time.time()
        if now_time - last_print_time >= 1.5 or frame_idx == total_frames - 1:
            pct = ((frame_idx + 1) / total_frames) * 100.0
            fps_render = (frame_idx + 1) / max(1e-3, now_time - t_render_start)
            eta_sec = (total_frames - (frame_idx + 1)) / max(1e-3, fps_render)
            sys.stdout.write(f"\r[RENDER] {pct:5.1f}% | Frame {frame_idx + 1}/{total_frames} | {fps_render:.1f} fps | ETA: {eta_sec:.1f}s")
            sys.stdout.flush()
            last_print_time = now_time

    pipe.stdin.close()
    pipe.wait()
    total_render_sec = time.time() - t_render_start
    print(f"\n[DONE] Successfully generated MP4 video in {total_render_sec:.1f}s -> {output_mp4_path}")


# ==============================================================================
# PART 8: CLI ARGUMENT PARSER & MAIN WORKFLOW
# ==============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Van Halen Style Guitar Solo Playalong 1080p Video Generator (guitar_viz)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--output", "-o", type=str, default="van_halen_playalong.mp4", help="Path to output MP4 video")
    parser.add_argument("--fps", type=int, default=30, help="Frames per second for output video")
    parser.add_argument("--speed", "-s", type=float, default=1.0, help="Practice tempo speed factor (e.g. 0.75 = 75%% speed, 1.0 = normal 132 BPM)")
    parser.add_argument("--movement", "-m", type=int, default=0, choices=range(0, 10), help="Practice specific movement (1..9), or 0 for entire 216-bar solo")
    parser.add_argument("--preview-seconds", "-p", type=float, default=None, help="Render only first N seconds as a quick preview clip")
    parser.add_argument("--lead-volume", type=float, default=1.0, help="Lead guitar volume multiplier")
    parser.add_argument("--backing-volume", type=float, default=1.0, help="Backing track volume multiplier")
    parser.add_argument("--keep-audio", action="store_true", help="Keep the intermediate synthesized 44.1 kHz WAV file")
    parser.add_argument("--fret-max", type=int, default=22, help="Highest fret shown on fretboard visualizer (e.g. 21, 22, 24)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 80)
    print("  VAN HALEN STYLE 1080p PLAYALONG & PRACTICE VIDEO GENERATOR  ")
    print("  Powered by guitar_viz Daylight Theme & Loud Stereo DSP Engine  ")
    print("=" * 80)

    # 1. Compose the 216-bar 9-Movement Solo Odyssey
    full_phrase, movements, bar_chords, section_markers = build_van_halen_odyssey()

    # 2. Slice movement if specified for focused practice
    if args.movement > 0:
        target_m = movements[args.movement - 1]
        print(f"[PRACTICE] Selecting Movement {args.movement}: {target_m['name']}")
        phrase, movements, bar_chords, section_markers = slice_phrase_bars(
            full_phrase, movements, bar_chords,
            bar_start=target_m["bar_start"],
            bar_end=target_m["bar_end"],
        )
    else:
        phrase = full_phrase

    # 3. Apply practice speed multiplier
    effective_bpm = phrase.tempo_bpm * max(0.25, min(2.0, args.speed))
    print(f"[TEMPO] Target Tempo: {effective_bpm:.1f} BPM (Base {phrase.tempo_bpm} BPM x {args.speed:.2f})")
    print(f"[STRUCTURE] Total bars: {len(bar_chords)}  |  Total events: {len(phrase.events)}")

    # 4. Synthesize Full-Band Loud Stereo Audio
    base_name = os.path.splitext(args.output)[0]
    wav_path = f"{base_name}_backing_lead.wav"

    count_in_beats = 4.0
    tail_beats = 4.0

    synthesize_full_band_audio(
        phrase=phrase,
        movements=movements,
        bar_chords=bar_chords,
        out_wav_path=wav_path,
        effective_bpm=effective_bpm,
        count_in_beats=count_in_beats,
        tail_beats=tail_beats,
        lead_gain=args.lead_volume,
        backing_gain=args.backing_volume,
    )

    # 5. Render Synchronized 1920x1080 Video & Mux to MP4
    try:
        render_playalong_video(
            phrase=phrase,
            movements=movements,
            bar_chords=bar_chords,
            section_markers=section_markers,
            audio_wav_path=wav_path,
            output_mp4_path=args.output,
            effective_bpm=effective_bpm,
            fps=args.fps,
            count_in_beats=count_in_beats,
            tail_beats=tail_beats,
            bars_per_page=4,
            preview_seconds=args.preview_seconds,
            fret_max=args.fret_max,
        )
    finally:
        if not args.keep_audio and os.path.exists(wav_path):
            try:
                os.remove(wav_path)
            except OSError:
                pass

    print("=" * 80)
    print(f"COMPLETE! Video ready: {os.path.abspath(args.output)}")
    print("=" * 80)


if __name__ == "__main__":
    main()
