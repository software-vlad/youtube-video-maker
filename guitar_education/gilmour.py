"""
gilmour.py
----------
100% standalone script (no external `guitar_viz` import needed) that generates
a ~7-minute (120 bars @ 68 BPM) 1920x1080 daylight-theme David Gilmour-style
guitar solo playalong MP4 video (`gilmour_solo_playalong.mp4`):

  - Standard Sheet Music ABOVE 6-String TAB (automatic 8va brackets for high notes)
  - Synchronized Royal-Blue Vertical Playhead across Sheet + TAB
  - Live Chord Progression Diagram Strip (Bm, Bm7, Gmaj7, G, D, A, Em7, Em, E, F#m, F#7)
  - Live 22-Fret Guitar Neck Map (B Minor Pentatonic / B Dorian / B Blues Scale)
  - 5-Movement Stereo Backing Track (Drums, Bass, Analog Pads/Organ, Rhythm Guitars)
  - Multi-stage Lead Guitar DSP (Clean / Tube Overdrive / Big Muff Pi + 4x12 Cab EQ +
    Stereo Chorus + Dotted-8th Ping-Pong Tape Delay + Hall Reverb)

Dependencies: numpy, scipy, opencv-python, pillow, ffmpeg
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
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy import signal
from scipy.io import wavfile

try:
    from PIL import Image, ImageDraw, ImageFont
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


# =============================================================================
# 1. EMBEDDED MUSIC THEORY & COLOR WHEEL (FROM guitar_viz.music_theory)
# =============================================================================

NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_NAMES_FLAT  = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

STANDARD_TUNING = [64, 59, 55, 50, 45, 40]  # 1 e .. 6 E
TUNING_LABELS_STD = ["1 e", "2 B", "3 G", "4 D", "5 A", "6 E"]

SHARP_ORDER_LETTERS = ["F", "C", "G", "D", "A", "E", "B"]
FLAT_ORDER_LETTERS  = ["B", "E", "A", "D", "G", "C", "F"]
TREBLE_SHARP_STEPS = [10, 7, 11, 8, 5, 9, 6]
TREBLE_FLAT_STEPS  = [6, 9, 5, 8, 4, 7, 3]

KEY_SIGNATURES: Dict[str, int] = {
    "C": 0, "Am": 0,
    "G": 1, "Em": 1,
    "D": 2, "Bm": 2,
    "A": 3, "F#m": 3,
    "E": 4, "C#m": 4,
    "B": 5, "G#m": 5,
    "F#": 6, "D#m": 6,
    "F": -1, "Dm": -1,
    "Bb": -2, "Gm": -2,
    "Eb": -3, "Cm": -3,
    "Ab": -4, "Fm": -4,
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
    key_acc = key_accidental_map(key_sig)[letter_name]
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
    "Blues Scale":      ([0, 3, 5, 6, 7, 10], ["R", "b3", "4", "b5", "5", "b7"]),
    "Dorian":           ([0, 2, 3, 5, 7, 9, 10], ["R", "2", "b3", "4", "5", "6", "b7"]),
    "Natural Minor":    ([0, 2, 3, 5, 7, 8, 10], ["R", "2", "b3", "4", "5", "b6", "b7"]),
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
    "G":     ChordVoicing("G Major",     [3, 2, 0, 0, 3, 3],       [2, 1, 0, 0, 3, 4], 7,  "R - 3 - 5",        1, None,        "D - D U - U D U"),
    "D":     ChordVoicing("D Major",     [None, None, 0, 2, 3, 2], [0, 0, 0, 1, 3, 2], 2,  "R - 3 - 5",        1, None,        "D D U U D U"),
    "A":     ChordVoicing("A Major",     [None, 0, 2, 2, 2, 0],    [0, 0, 1, 2, 3, 0], 9,  "R - 3 - 5",        1, None,        "D - D U - U D U"),
    "E":     ChordVoicing("E Major",     [0, 2, 2, 1, 0, 0],       [0, 2, 3, 1, 0, 0], 4,  "R - 3 - 5",        1, None,        "D - D U D U"),
    "Em":    ChordVoicing("E Minor",     [0, 2, 2, 0, 0, 0],       [0, 2, 3, 0, 0, 0], 4,  "R - b3 - 5",       1, None,        "D - D U - U D U"),
    "Em7":   ChordVoicing("E Minor 7",   [0, 2, 2, 0, 3, 0],       [0, 1, 2, 0, 3, 0], 4,  "R - b3 - 5 - b7",  1, None,        "D - D U - U D U"),
    "Bm":    ChordVoicing("B Minor",     [None, 2, 4, 4, 3, 2],    [0, 1, 3, 4, 2, 1], 11, "R - b3 - 5",       2, (2, 1, 5),   "D - D U D U"),
    "Bm7":   ChordVoicing("B Minor 7",   [None, 2, 4, 2, 3, 2],    [0, 1, 3, 1, 2, 1], 11, "R - b3 - 5 - b7",  2, (2, 1, 5),   "D - D U D U"),
    "Gmaj7": ChordVoicing("G Major 7",   [3, 2, 0, 0, 0, 2],       [2, 1, 0, 0, 0, 3], 7,  "R - 3 - 5 - 7",    1, None,        "D - D U - U D U"),
    "F#m":   ChordVoicing("F# Minor",    [2, 4, 4, 2, 2, 2],       [1, 3, 4, 1, 1, 1], 6,  "R - b3 - 5",       2, (2, 0, 5),   "D - D U D U"),
    "F#7":   ChordVoicing("F# Dom 7",    [2, 4, 2, 3, 2, 2],       [1, 3, 1, 2, 1, 1], 6,  "R - 3 - 5 - b7",   2, (2, 0, 5),   "D - D U D U"),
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
    tempo_bpm: int = 68
    time_sig: Tuple[int, int] = (4, 4)
    key_sig: str = "Bm"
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
# 2. EMBEDDED THEME, GOOGLE FONT LOADER (WITH MACOS FALLBACK) & PRIMITIVES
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
    "display":    ("Space Grotesk", "700", "SpaceGrotesk-Bold.ttf"),
    "display_med":("Space Grotesk", "500", "SpaceGrotesk-Medium.ttf"),
    "sans":       ("Inter", "400", "Inter-Regular.ttf"),
    "sans_semi":  ("Inter", "600", "Inter-SemiBold.ttf"),
    "sans_bold":  ("Inter", "700", "Inter-Bold.ttf"),
    "mono":       ("JetBrains Mono", "500", "JetBrainsMono-Medium.ttf"),
    "mono_bold":  ("JetBrains Mono", "700", "JetBrainsMono-Bold.ttf"),
    "serif":      ("Merriweather", "700", "Merriweather-Bold.ttf"),
}

SYSTEM_FONT_CANDIDATES = {
    "display": [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
    "sans": [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
    "sans_semi": [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
    "sans_bold": [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
    "mono": [
        "/System/Library/Fonts/Supplemental/Courier New.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ],
    "mono_bold": [
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ],
    "serif": [
        "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
        "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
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
            req = urllib.request.Request(css_url, headers={"User-Agent": "Mozilla/4.0 (compatible; MSIE 6.0; Windows NT 5.1)"})
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                css_text = resp.read().decode("utf-8", errors="ignore")
            m = re.search(r"url\((https://fonts\.gstatic\.com/[^)]+\.ttf)\)", css_text)
            if not m:
                return None
            req2 = urllib.request.Request(m.group(1), headers={"User-Agent": "Mozilla/4.0"})
            with urllib.request.urlopen(req2, timeout=6.0) as resp2:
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
        for cand in SYSTEM_FONT_CANDIDATES.get(role, SYSTEM_FONT_CANDIDATES["sans"]):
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
        if HAS_PIL:
            font = self.get_pil_font(role, size)
            dummy = Image.new("L", (10, 10))
            bbox = ImageDraw.Draw(dummy).textbbox((0, 0), text, font=font)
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
            bbox = ImageDraw.Draw(dummy).textbbox((0, 0), text, font=font)
            tw = max(1, bbox[2] - bbox[0])
            th = max(1, bbox[3] - bbox[1])
            v_char = anchor[0] if len(anchor) >= 2 else "t"
            h_char = anchor[1] if len(anchor) >= 2 else "l"
            ox = x if h_char == "l" else (x - tw / 2.0 if h_char == "c" else x - tw)
            oy = y if v_char == "t" else (y - th / 2.0 if v_char == "m" else y - th)
            pad = 4
            ix0, iy0 = int(np.floor(ox)) - pad, int(np.floor(oy)) - pad
            ix1, iy1 = ix0 + tw + 2 * pad, iy0 + th + 2 * pad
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
            alpha = np.array(mask_img, dtype=np.float32) / 255.0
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
    pts = []
    if r == 0:
        pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    else:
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
                cv2.fillPoly(overlay, [poly - np.array([[x0, y0]], dtype=np.int32)], fill_bgr, cv2.LINE_AA)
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


# =============================================================================
# 3. EMBEDDED VECTOR MUSIC SYMBOLS (FROM guitar_viz.music_symbols)
# =============================================================================

def _eval_cubic_bezier(p0, p1, p2, p3, n: int = 22) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n)[:, None]
    pts = (
        ((1 - t) ** 3) * np.array(p0, dtype=np.float32)
        + 3 * ((1 - t) ** 2) * t * np.array(p1, dtype=np.float32)
        + 3 * (1 - t) * (t ** 2) * np.array(p2, dtype=np.float32)
        + (t ** 3) * np.array(p3, dtype=np.float32)
    )
    return np.round(pts).astype(np.int32)


def draw_treble_clef(canvas: np.ndarray, cx: float, staff_bottom_y: float, staff_sp: float,
                     color_bgr: Tuple[int, int, int] = THEME.ink_black, show_8vb: bool = True) -> None:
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
        _eval_cubic_bezier((cx - 0.22 * s, y_f5 - 0.75 * s), (cx - 0.20 * s, y_d5 + 0.20 * s), (cx + 0.14 * s, y_g4 + 0.60 * s), (cx + 0.20 * s, staff_bottom_y + 1.15 * s), 24),
        _eval_cubic_bezier((cx + 0.20 * s, staff_bottom_y + 1.15 * s), (cx + 0.24 * s, staff_bottom_y + 1.80 * s), (cx - 0.58 * s, staff_bottom_y + 1.75 * s), (cx - 0.62 * s, staff_bottom_y + 1.25 * s), 16),
    ]
    thick_main = max(2, int(round(s * 0.16)))
    thick_spine = max(2, int(round(s * 0.13)))
    for i, pts in enumerate(segs):
        cv2.polylines(canvas, [pts], False, color_bgr, thick_main if i <= 3 else thick_spine, cv2.LINE_AA)
    cv2.circle(canvas, (int(round(cx - 0.56 * s)), int(round(staff_bottom_y + 1.22 * s))), max(3, int(round(s * 0.22))), color_bgr, -1, cv2.LINE_AA)
    if show_8vb:
        FONTS.draw_text(canvas, "8", (cx - 0.05 * s, staff_bottom_y + 2.05 * s), role="serif", size=max(12, int(round(s * 0.85))), color_bgr=color_bgr, anchor="mc")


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
        pts1 = _eval_cubic_bezier((sx, cy - 0.10 * s), (sx + 0.55 * s, cy - 0.55 * s), (sx + 0.65 * s, cy + 0.18 * s), (sx, cy + 0.45 * s), 16)
        cv2.polylines(canvas, [pts1], False, color_bgr, bar_lw, cv2.LINE_AA)
    elif kind == "n":
        dx = 0.22 * s
        cv2.line(canvas, (int(cx - dx), int(cy - 0.82 * s)), (int(cx - dx), int(cy + 0.32 * s)), color_bgr, lw, cv2.LINE_AA)
        cv2.line(canvas, (int(cx + dx), int(cy - 0.32 * s)), (int(cx + dx), int(cy + 0.82 * s)), color_bgr, lw, cv2.LINE_AA)
        cv2.line(canvas, (int(cx - dx), int(cy - 0.20 * s)), (int(cx + dx), int(cy - 0.35 * s)), color_bgr, bar_lw, cv2.LINE_AA)
        cv2.line(canvas, (int(cx - dx), int(cy + 0.35 * s)), (int(cx + dx), int(cy + 0.20 * s)), color_bgr, bar_lw, cv2.LINE_AA)


def draw_notehead(
    canvas: np.ndarray, cx: float, cy: float, staff_sp: float,
    fill_bgr: Tuple[int, int, int], border_bgr: Tuple[int, int, int],
    duration_beats: float, is_harmonic: bool = False, is_muted: bool = False,
    active: bool = False, note_label: str = "",
) -> Tuple[float, float]:
    s = float(staff_sp)
    rx, ry = 0.66 * s, 0.46 * s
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
        FONTS.draw_text(canvas, note_label, (cx, cy), role="sans_bold", size=max(10, int(round(s * 0.56))), color_bgr=THEME.ink_black, anchor="mc")
    return (rx, ry)


def draw_eighth_flag(canvas: np.ndarray, stem_x: float, stem_tip_y: float, stem_up: bool,
                     num_flags: int, staff_sp: float, color_bgr: Tuple[int, int, int] = THEME.ink_black) -> None:
    s = float(staff_sp)
    thick = max(2, int(round(s * 0.18)))
    for i in range(num_flags):
        dy = i * 0.55 * s * (1 if stem_up else -1)
        y0 = stem_tip_y + dy
        if stem_up:
            pts = _eval_cubic_bezier((stem_x, y0), (stem_x + 0.55 * s, y0 + 0.55 * s), (stem_x + 0.88 * s, y0 + 1.05 * s), (stem_x + 0.42 * s, y0 + 1.65 * s), 16)
        else:
            pts = _eval_cubic_bezier((stem_x, y0), (stem_x + 0.55 * s, y0 - 0.55 * s), (stem_x + 0.88 * s, y0 - 1.05 * s), (stem_x + 0.42 * s, y0 - 1.65 * s), 16)
        cv2.polylines(canvas, [pts], False, color_bgr, thick, cv2.LINE_AA)


def draw_slur_arc(canvas: np.ndarray, x0: float, y0: float, x1: float, y1: float,
                  above: bool = True, label: str = "", color_bgr: Tuple[int, int, int] = THEME.ink_dark, thickness: int = 2) -> None:
    dx = max(12.0, abs(x1 - x0))
    arch = min(28.0, max(12.0, dx * 0.25)) * (-1.0 if above else 1.0)
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0 + arch
    pts = _eval_cubic_bezier((x0, y0), (x0 + (x1 - x0) * 0.28, y0 + arch), (x0 + (x1 - x0) * 0.72, y1 + arch), (x1, y1), 18)
    cv2.polylines(canvas, [pts], False, color_bgr, thickness, cv2.LINE_AA)
    if label:
        ly = cy - 10 if above else cy + 12
        FONTS.draw_text(canvas, label, (cx, ly), role="sans_bold", size=14, color_bgr=color_bgr, anchor="mc")


def draw_vibrato_wave(canvas: np.ndarray, x0: float, x1: float, y: float, amplitude: float = 4.0,
                      period: float = 10.0, color_bgr: Tuple[int, int, int] = THEME.ink_dark) -> None:
    if x1 <= x0 + 6:
        return
    xs = np.linspace(x0, x1, max(16, int((x1 - x0) / 2.0)))
    ys = y + amplitude * np.sin((xs - x0) * (2.0 * np.pi / period))
    pts = np.stack([np.round(xs), np.round(ys)], axis=1).astype(np.int32)
    cv2.polylines(canvas, [pts], False, color_bgr, 2, cv2.LINE_AA)


def draw_bend_arrow(canvas: np.ndarray, x: float, y_note: float, y_top: float,
                    label: str = "full", color_bgr: Tuple[int, int, int] = THEME.ink_dark) -> None:
    pts = _eval_cubic_bezier((x + 14, y_note), (x + 28, y_note), (x + 32, (y_note + y_top) * 0.5), (x + 32, y_top + 6), 16)
    cv2.polylines(canvas, [pts], False, color_bgr, 2, cv2.LINE_AA)
    tx, ty = int(round(x + 32)), int(round(y_top + 2))
    tri = np.array([[tx, ty], [tx - 6, ty + 10], [tx + 6, ty + 10]], dtype=np.int32)
    cv2.fillPoly(canvas, [tri], color_bgr, cv2.LINE_AA)
    if label:
        FONTS.draw_text(canvas, label, (tx, ty - 4), role="sans_bold", size=13, color_bgr=color_bgr, anchor="bc")


# =============================================================================
# 4. EMBEDDED FRETBOARD & LEGEND COMPONENTS (FROM guitar_viz.components)
# =============================================================================

def draw_legend_strip(canvas: np.ndarray, rect: Tuple[int, int, int, int]) -> None:
    x, y, w, h = rect
    draw_rounded_rect(canvas, (x, y, w, h), 10, fill_bgr=THEME.panel_subtle, border_bgr=THEME.border_light, thickness=1)
    cy = y + h // 2
    cx = x + 16
    FONTS.draw_text(canvas, "NOTES:", (cx, cy), role="sans_bold", size=14, color_bgr=THEME.ink_black, anchor="ml")
    cx += 72
    for sw in NOTE_COLOR_WHEEL:
        _, _, bw, _ = draw_pill_badge(
            canvas, (cx + 22, cy), sw.name, fill_bgr=sw.fill_bgr, border_bgr=sw.border_bgr,
            text_bgr=THEME.ink_black, role="sans_bold", font_size=14, pad_x=8, pad_y=4, min_width=40, radius=7,
        )
        cx += bw + 6
    cx += 18
    cv2.line(canvas, (cx, y + 8), (cx, y + h - 8), THEME.border_medium, 2)
    cx += 18
    FONTS.draw_text(canvas, "STRINGS:", (cx, cy), role="sans_bold", size=14, color_bgr=THEME.ink_black, anchor="ml")
    cx += 84
    for idx, sw in enumerate(STRING_COLORS):
        _, _, bw, _ = draw_pill_badge(
            canvas, (cx + 28, cy), TUNING_LABELS_STD[idx], fill_bgr=sw.fill_bgr, border_bgr=sw.border_bgr,
            text_bgr=THEME.ink_black, role="sans_bold", font_size=14, pad_x=9, pad_y=4, min_width=52, radius=7,
        )
        cx += bw + 8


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
                fill_bgr=THEME.playhead_badge_fill, border_bgr=THEME.playhead_bgr, text_bgr=THEME.ink_black,
                role="mono_bold", font_size=14, pad_x=12, pad_y=5, border_thickness=2, radius=8,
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
        fc = max(fret_min, min(fret_max, f))
        return 0.5 * (fret_left_x[fc] + fret_right_x[fc])

    fretted_x0 = int(round(neck_x0 + nut_w))
    draw_rounded_rect(canvas, (fretted_x0, neck_y0, neck_x1 - fretted_x0, neck_h), 8,
                      fill_bgr=THEME.fretboard_wood, border_bgr=THEME.fretboard_border, thickness=2)

    for f in range(max(1, fret_min), fret_max + 1):
        if f in (3, 5, 7, 9, 12, 15, 17, 19, 21):
            cv2.rectangle(canvas, (int(round(fret_left_x[f])) + 2, neck_y0 + 2),
                          (int(round(fret_right_x[f])) - 2, neck_y1 - 2), THEME.fretboard_wood_alt, -1)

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
        cv2.rectangle(canvas, (int(round(fret_right_x[0] - 4)), neck_y0 - 2),
                      (int(round(fret_right_x[0] + 4)), neck_y1 + 2), THEME.fretboard_nut, -1)
        FONTS.draw_text(canvas, "0", (fret_center_x(0), neck_y1 + 18), role="mono_bold", size=16, color_bgr=THEME.ink_black, anchor="mc")

    for f in range(max(1, fret_min), fret_max + 1):
        wx = int(round(fret_right_x[f]))
        cv2.line(canvas, (wx, neck_y0), (wx, neck_y1), THEME.fretboard_wire, 3, cv2.LINE_AA)
        is_marker = f in (3, 5, 7, 9, 12, 15, 17, 19, 21)
        FONTS.draw_text(canvas, str(f), (fret_center_x(f), neck_y1 + 18),
                        role="mono_bold" if is_marker else "mono",
                        size=16 if is_marker else 14,
                        color_bgr=THEME.ink_black if is_marker else THEME.ink_muted, anchor="mc")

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
            cx, cy = fret_center_x(f), s_to_y(s_idx)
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
            if ev.fret < fret_min or ev.fret > fret_max or (ev.string_idx, ev.fret) in drawn_context:
                continue
            drawn_context.add((ev.string_idx, ev.fret))
            cx, cy = fret_center_x(ev.fret), s_to_y(ev.string_idx)
            m = ev.sounding_midi(tuning)
            sw = get_note_swatch(m)
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), 12, sw.soft_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), 12, sw.border_bgr, 2, cv2.LINE_AA)
            FONTS.draw_text(canvas, midi_to_note_name(m, prefer_flats=prefer_flats), (cx, cy), role="sans_bold", size=11, color_bgr=THEME.ink_black, anchor="mc")

    if active_events:
        for ev in active_events:
            if ev.fret < 0:
                continue
            f = max(fret_min, min(fret_max, ev.fret))
            cx, cy = fret_center_x(f), s_to_y(ev.string_idx)
            m = ev.sounding_midi(tuning)
            sw = get_note_swatch(m)
            note_txt = midi_to_note_name(m, prefer_flats=prefer_flats, with_octave=True)

            if ev.technique in ("slide_up", "slide_down") and ev.target_fret is not None:
                tx = fret_center_x(ev.target_fret)
                cv2.arrowedLine(canvas, (int(round(cx)), int(round(cy))), (int(round(tx)), int(round(cy))),
                                THEME.playhead_bgr, 4, cv2.LINE_AA, tipLength=0.22)
            elif ev.technique in ("bend_full", "bend_half", "bend_1_5", "bend_release"):
                arrow_dy = -30 if ev.string_idx >= 2 else 30
                cv2.arrowedLine(canvas, (int(round(cx)), int(round(cy))), (int(round(cx)), int(round(cy + arrow_dy))),
                                THEME.playhead_bgr, 4, cv2.LINE_AA, tipLength=0.35)

            cv2.circle(canvas, (int(round(cx)), int(round(cy))), 23, THEME.playhead_bgr, 3, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), 18, sw.fill_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), 18, THEME.ink_black, 3, cv2.LINE_AA)
            FONTS.draw_text(canvas, note_txt, (cx, cy), role="sans_bold", size=13, color_bgr=THEME.ink_black, anchor="mc")

            if ev.finger and ev.finger > 0:
                fx_b, fy_b = int(round(cx + 18)), int(round(cy - 16))
                cv2.circle(canvas, (fx_b, fy_b), 10, THEME.playhead_badge_fill, -1, cv2.LINE_AA)
                cv2.circle(canvas, (fx_b, fy_b), 10, THEME.playhead_bgr, 2, cv2.LINE_AA)
                FONTS.draw_text(canvas, str(ev.finger), (fx_b, fy_b), role="mono_bold", size=12, color_bgr=THEME.ink_black, anchor="mc")


# =============================================================================
# 5. CONFIGURATION & 120-BAR DAVID GILMOUR SOLO COMPOSITION
# =============================================================================

SR = 44100
BPM = 68.0
BEAT_SEC = 60.0 / BPM
TOTAL_BARS = 120
BEATS_PER_BAR = 4.0
BEATS_PER_PAGE = 8.0
TOTAL_BEATS = TOTAL_BARS * BEATS_PER_BAR
TOTAL_SEC = TOTAL_BEATS * BEAT_SEC  # 423.53 s
TAIL_SEC = 3.0
VIDEO_SEC = TOTAL_SEC + TAIL_SEC
AUDIO_SAMPLES = int(np.ceil((VIDEO_SEC + 0.5) * SR))

WIDTH = 1920
HEIGHT = 1080
FPS = 24
OUT_MP4 = "gilmour_solo_playalong.mp4"

CHORD_AUDIO_DATA: Dict[str, Tuple[List[int], int]] = {
    "Bm":    ([47, 54, 59, 62, 66], 35),
    "Bm7":   ([47, 54, 57, 62, 66], 35),
    "G":     ([43, 47, 50, 55, 59, 67], 31),
    "Gmaj7": ([43, 47, 50, 55, 59, 66], 31),
    "D":     ([50, 57, 62, 66, 69], 38),
    "A":     ([45, 52, 57, 61, 64], 33),
    "Em":    ([40, 47, 52, 55, 59, 64], 40),
    "Em7":   ([40, 47, 50, 55, 59, 64], 40),
    "E":     ([40, 47, 52, 56, 59, 64], 40),
    "F#m":   ([42, 49, 54, 57, 61, 66], 30),
    "F#7":   ([42, 49, 52, 58, 61, 66], 30),
}

MOVEMENTS = [
    (1, 0.0,   96.0,  "I. Echoing Dawn",          "Clean Neck Strat • Dotted-8th Tape Delay", "Minor Pentatonic"),
    (2, 96.0,  208.0, "II. Cry of the Horizon",   "Singing Tube Overdrive • Unison Bends",   "Minor Pentatonic"),
    (3, 208.0, 304.0, "III. Dorian Lift",         "B Dorian (G# Color) • Soaring Sustain",   "Dorian"),
    (4, 304.0, 416.0, "IV. Comfortably Numb Storm","Big Muff Pi • Bridge Pickup • Climax",   "Blues Scale"),
    (5, 416.0, 480.0, "V. Fade Into Starlight",   "Clean Neck Strat • Harmonic Finale",      "Minor Pentatonic"),
]


def get_movement_info(beat: float) -> Tuple[int, float, float, str, str, str]:
    for m in MOVEMENTS:
        if m[1] <= beat < m[2]:
            return m
    return MOVEMENTS[-1]


def build_progression() -> List[Tuple[float, float, str, int]]:
    slots: List[Tuple[float, float, str, int]] = []
    # Movement I: Bars 1-24 (beats 0..96)
    for cyc in range(3):
        b0 = cyc * 32.0
        slots.extend([
            (b0 + 0.0,  b0 + 8.0,  "Bm",    1),
            (b0 + 8.0,  b0 + 16.0, "Gmaj7", 1),
            (b0 + 16.0, b0 + 24.0, "Em7",   1),
            (b0 + 24.0, b0 + 28.0, "F#m",   1),
            (b0 + 28.0, b0 + 32.0, "F#7",   1),
        ])
    # Movement II: Bars 25-52 (beats 96..208)
    for cyc in range(7):
        b0 = 96.0 + cyc * 16.0
        if cyc % 2 == 0:
            slots.extend([
                (b0 + 0.0,  b0 + 4.0,  "Bm",  2),
                (b0 + 4.0,  b0 + 8.0,  "A",   2),
                (b0 + 8.0,  b0 + 12.0, "G",   2),
                (b0 + 12.0, b0 + 14.0, "Em7", 2),
                (b0 + 14.0, b0 + 16.0, "F#7", 2),
            ])
        else:
            slots.extend([
                (b0 + 0.0,  b0 + 4.0,  "Bm",  2),
                (b0 + 4.0,  b0 + 8.0,  "A",   2),
                (b0 + 8.0,  b0 + 12.0, "D",   2),
                (b0 + 12.0, b0 + 16.0, "F#7", 2),
            ])
    # Movement III: Bars 53-76 (beats 208..304)
    for cyc in range(6):
        b0 = 208.0 + cyc * 16.0
        if cyc < 5:
            slots.extend([
                (b0 + 0.0,  b0 + 4.0,  "Bm7",   3),
                (b0 + 4.0,  b0 + 8.0,  "E",     3),
                (b0 + 8.0,  b0 + 12.0, "Gmaj7", 3),
                (b0 + 12.0, b0 + 16.0, "A",     3),
            ])
        else:
            slots.extend([
                (b0 + 0.0,  b0 + 4.0,  "Gmaj7", 3),
                (b0 + 4.0,  b0 + 8.0,  "A",     3),
                (b0 + 8.0,  b0 + 12.0, "Bm",    3),
                (b0 + 12.0, b0 + 16.0, "F#7",   3),
            ])
    # Movement IV: Bars 77-104 (beats 304..416)
    for cyc in range(7):
        b0 = 304.0 + cyc * 16.0
        if cyc % 2 == 0:
            slots.extend([
                (b0 + 0.0,  b0 + 4.0,  "Bm",  4),
                (b0 + 4.0,  b0 + 8.0,  "A",   4),
                (b0 + 8.0,  b0 + 12.0, "G",   4),
                (b0 + 12.0, b0 + 14.0, "Em",  4),
                (b0 + 14.0, b0 + 16.0, "F#7", 4),
            ])
        else:
            slots.extend([
                (b0 + 0.0,  b0 + 4.0,  "G",   4),
                (b0 + 4.0,  b0 + 8.0,  "A",   4),
                (b0 + 8.0,  b0 + 12.0, "Bm",  4),
                (b0 + 12.0, b0 + 16.0, "F#7", 4),
            ])
    # Movement V: Bars 105-120 (beats 416..480)
    slots.extend([
        (416.0, 424.0, "Bm",    5),
        (424.0, 432.0, "Gmaj7", 5),
        (432.0, 440.0, "Em7",   5),
        (440.0, 444.0, "F#m",   5),
        (444.0, 448.0, "F#7",   5),
        (448.0, 464.0, "Bm",    5),
        (464.0, 480.0, "Bm",    5),
    ])
    return slots


def build_gilmour_solo() -> GuitarPhrase:
    ev: List[GuitarNoteEvent] = []

    def add(b: float, dur: float, s: int, f: int,
            tech: str = "", tf: Optional[int] = None,
            fin: Optional[int] = None, ch: str = "", cue: str = "") -> None:
        ev.append(GuitarNoteEvent(
            start_beat=float(b), duration_beats=float(dur),
            string_idx=int(s), fret=int(f), technique=tech,
            target_fret=tf, finger=fin, chord_label=ch, cue=cue,
        ))

    # MOVEMENT I (Bars 1-24 | Beats 0..96): ECHOING DAWN
    add(0.0, 1.5, 3, 9,  "vibrato", None, 3, "Bm", "Echoing Dawn")
    add(1.5, 0.5, 2, 7,  "", None, 1)
    add(2.0, 2.0, 1, 7,  "vibrato", None, 1, "", "Chime")
    add(4.0, 1.5, 0, 12, "harmonic", None, 4, "", "Harmonic")
    add(6.0, 2.0, 1, 10, "bend_full", 12, 2, "", "Cry Bend")

    add(8.0,  2.0, 1, 12, "vibrato", None, 3, "Gmaj7", "Gmaj7 Glow")
    add(10.5, 0.5, 1, 10, "", None, 1)
    add(11.0, 1.0, 2, 11, "slide_down", 9, 2, "", "Slide")
    add(12.0, 1.5, 2, 9,  "vibrato", None, 1)
    add(14.0, 0.5, 2, 7,  "", None, 1)
    add(14.5, 1.5, 3, 9,  "vibrato", None, 3)

    add(16.0, 1.0, 3, 7,  "slide_up", 9, 1, "Em7", "Slide")
    add(17.0, 1.0, 3, 9,  "", None, 3)
    add(18.0, 2.0, 2, 9,  "bend_full", 11, 2, "", "Full Bend")
    add(20.5, 0.5, 2, 9,  "", None, 2)
    add(21.0, 0.5, 2, 7,  "pull", None, 1)
    add(21.5, 2.5, 3, 9,  "vibrato", None, 3)

    add(24.0, 1.5, 2, 11, "vibrato", None, 3, "F#m")
    add(25.5, 0.5, 2, 9,  "", None, 1)
    add(26.0, 2.0, 1, 10, "vibrato", None, 2)
    add(28.0, 1.5, 2, 10, "bend_half", 11, 2, "F#7", "1/2 Bend A#")
    add(30.0, 2.0, 1, 11, "vibrato", None, 3)

    add(32.0, 1.5, 1, 12, "vibrato", None, 3, "Bm", "Theme II")
    add(33.5, 0.5, 0, 10, "", None, 1)
    add(34.0, 2.0, 0, 14, "vibrato", None, 4, "", "F#5 Peak")
    add(36.0, 1.0, 0, 12, "slide_down", 10, 3)
    add(37.0, 1.0, 0, 10, "", None, 1)
    add(38.0, 2.0, 1, 10, "bend_full", 12, 2, "", "Full Bend")

    add(40.0, 1.5, 1, 12, "vibrato", None, 3, "Gmaj7")
    add(41.5, 0.5, 0, 10, "", None, 1)
    add(42.0, 1.0, 0, 12, "hammer", None, 3)
    add(43.0, 1.0, 0, 14, "vibrato", None, 4)
    add(44.5, 0.5, 0, 12, "", None, 3)
    add(45.0, 0.5, 0, 10, "pull", None, 1)
    add(45.5, 2.5, 1, 12, "vibrato", None, 3)

    add(48.0, 1.0, 2, 9,  "", None, 1, "Em7")
    add(49.0, 1.0, 1, 12, "", None, 4)
    add(50.0, 2.0, 0, 15, "bend_full", 17, 3, "", "G5->A5")
    add(52.0, 1.5, 0, 14, "vibrato", None, 2)
    add(53.5, 0.5, 0, 12, "", None, 1)
    add(54.0, 2.0, 1, 12, "vibrato", None, 1)

    add(56.0, 1.0, 1, 10, "", None, 1, "F#m")
    add(57.0, 1.0, 2, 11, "", None, 2)
    add(58.0, 2.0, 1, 10, "bend_half", 11, 1, "", "1/2 Bend")
    add(60.0, 1.5, 2, 10, "vibrato", None, 2, "F#7", "Tension")
    add(61.5, 0.5, 2, 11, "hammer", None, 3)
    add(62.0, 2.0, 1, 11, "vibrato", None, 3)

    add(64.0, 1.0, 3, 16, "vibrato", None, 3, "Bm", "4-Note Motif")
    add(65.0, 1.0, 2, 16, "vibrato", None, 3)
    add(66.0, 1.0, 1, 15, "vibrato", None, 2)
    add(67.0, 1.0, 0, 12, "vibrato", None, 1)
    add(68.0, 2.0, 1, 15, "bend_full", 17, 3, "", "Full Bend")
    add(70.0, 2.0, 0, 14, "vibrato", None, 2)

    add(72.0, 2.0, 0, 15, "vibrato", None, 3, "Gmaj7")
    add(74.0, 1.0, 0, 14, "", None, 2)
    add(75.0, 1.0, 0, 12, "slide_down", 10, 1)
    add(76.0, 2.0, 1, 12, "vibrato", None, 3)
    add(78.0, 2.0, 1, 10, "bend_full", 12, 1, "", "Full Bend")

    add(80.0, 0.5, 0, 12, "", None, 3, "Em7")
    add(80.5, 0.5, 0, 10, "pull", None, 1)
    add(81.0, 0.5, 1, 12, "", None, 3)
    add(81.5, 0.5, 1, 10, "pull", None, 1)
    add(82.0, 2.0, 2, 9,  "bend_release", 11, 2, "", "Bend+Rel")
    add(84.0, 1.5, 2, 9,  "vibrato", None, 2)
    add(85.5, 0.5, 2, 7,  "", None, 1)
    add(86.0, 2.0, 3, 9,  "vibrato", None, 3)

    add(88.0, 1.5, 2, 11, "vibrato", None, 3, "F#m")
    add(89.5, 0.5, 1, 10, "", None, 1)
    add(90.0, 2.0, 1, 14, "vibrato", None, 4, "", "Swell")
    add(92.0, 1.0, 1, 14, "bend_half", 15, 3, "F#7", "Lead-In")
    add(93.0, 1.0, 0, 14, "vibrato", None, 3)
    add(94.0, 2.0, 1, 15, "bend_full", 17, 3, "", "Lift to II!")

    # MOVEMENT II (Bars 25-52 | Beats 96..208): CRY OF THE HORIZON
    add(96.0,  2.0, 1, 15, "bend_full", 17, 3, "Bm", "Band Enters!")
    add(98.0,  1.0, 1, 15, "vibrato", None, 3)
    add(99.0,  0.5, 1, 12, "", None, 1)
    add(99.5,  0.5, 2, 14, "", None, 3)
    add(100.0, 1.5, 2, 14, "bend_full", 16, 3, "A", "Full Bend")
    add(101.5, 0.5, 2, 14, "", None, 3)
    add(102.0, 0.5, 2, 11, "pull", None, 1)
    add(102.5, 1.5, 3, 12, "vibrato", None, 2)

    add(104.0, 1.5, 2, 11, "vibrato", None, 1, "G")
    add(105.5, 0.5, 2, 14, "", None, 3)
    add(106.0, 1.0, 1, 12, "", None, 1)
    add(107.0, 1.0, 1, 15, "bend_full", 17, 3, "", "Full Bend")
    add(108.0, 1.0, 0, 14, "vibrato", None, 2, "Em7")
    add(109.0, 0.5, 0, 12, "", None, 1)
    add(109.5, 0.5, 1, 15, "", None, 4)
    add(110.0, 2.0, 1, 14, "bend_half", 15, 3, "F#7", "1/2 Bend")

    add(112.0, 1.5, 0, 14, "let_ring", None, 1, "Bm", "Unison Bend")
    add(112.0, 1.5, 1, 17, "bend_full", 19, 3)
    add(113.5, 0.5, 0, 12, "", None, 1)
    add(114.0, 1.0, 0, 14, "", None, 3)
    add(115.0, 1.0, 0, 17, "bend_full", 19, 4, "", "A5->B5")
    add(116.0, 2.0, 0, 17, "vibrato", None, 4, "A")
    add(118.0, 0.5, 0, 15, "", None, 2)
    add(118.5, 0.5, 0, 14, "pull", None, 1)
    add(119.0, 1.0, 1, 15, "vibrato", None, 2)

    add(120.0, 1.5, 1, 15, "bend_full", 17, 3, "D", "D Major")
    add(121.5, 0.5, 0, 14, "", None, 2)
    add(122.0, 1.0, 0, 17, "vibrato", None, 4)
    add(123.0, 1.0, 0, 14, "", None, 1)
    add(124.0, 2.0, 0, 14, "bend_1_5", 17, 3, "F#7", "1.5 Cry!")
    add(126.0, 2.0, 1, 14, "vibrato", None, 2)

    add(128.0, 0.5, 2, 11, "slide_up", 14, 1, "Bm", "Slide")
    add(128.5, 0.5, 1, 12, "", None, 1)
    add(129.0, 0.5, 1, 15, "hammer", None, 4)
    add(129.5, 0.5, 1, 12, "pull", None, 1)
    add(130.0, 2.0, 2, 14, "bend_full", 16, 3, "", "Cry Bend")
    add(132.0, 1.0, 2, 14, "", None, 3, "A")
    add(133.0, 0.5, 2, 11, "", None, 1)
    add(133.5, 0.5, 3, 12, "", None, 2)
    add(134.0, 2.0, 3, 11, "vibrato", None, 1)

    add(136.0, 1.5, 3, 12, "vibrato", None, 2, "G")
    add(137.5, 0.5, 2, 11, "", None, 1)
    add(138.0, 1.0, 2, 12, "slide_up", 14, 2)
    add(139.0, 1.0, 1, 12, "vibrato", None, 1)
    add(140.0, 1.0, 1, 15, "bend_full", 17, 3, "Em7")
    add(141.0, 1.0, 0, 15, "vibrato", None, 4)
    add(142.0, 2.0, 0, 14, "vibrato", None, 2, "F#7")

    add(144.0, 1.0, 1, 12, "", None, 2, "Bm", "Dbl-Stops")
    add(144.0, 1.0, 2, 11, "", None, 1)
    add(145.0, 1.0, 1, 15, "", None, 3)
    add(145.0, 1.0, 2, 14, "", None, 2)
    add(146.0, 2.0, 1, 15, "bend_full", 17, 3, "", "Soaring")
    add(148.0, 1.5, 1, 14, "vibrato", None, 2, "A")
    add(149.5, 0.5, 1, 12, "", None, 1)
    add(150.0, 2.0, 2, 14, "vibrato", None, 3)

    add(152.0, 1.0, 1, 15, "", None, 2, "D")
    add(153.0, 1.0, 0, 14, "", None, 1)
    add(154.0, 2.0, 0, 17, "bend_full", 19, 3, "", "Full Bend")
    add(156.0, 1.5, 0, 14, "vibrato", None, 1, "F#7")
    add(157.5, 0.5, 1, 15, "", None, 3)
    add(158.0, 2.0, 1, 14, "vibrato", None, 2)

    add(160.0, 1.5, 1, 10, "bend_full", 12, 2, "Bm")
    add(161.5, 0.5, 1, 10, "", None, 2)
    add(162.0, 1.0, 2, 11, "pull", None, 3)
    add(163.0, 1.0, 2, 9,  "vibrato", None, 1)
    add(164.0, 1.0, 2, 11, "slide_up", 14, 3, "A")
    add(165.0, 1.0, 1, 14, "vibrato", None, 3)
    add(166.0, 2.0, 1, 12, "vibrato", None, 1)

    add(168.0, 2.0, 1, 12, "bend_half", 13, 2, "G", "1/2 Cry")
    add(170.0, 1.0, 1, 10, "", None, 1)
    add(171.0, 1.0, 2, 11, "vibrato", None, 2)
    add(172.0, 1.0, 2, 9,  "", None, 1, "Em7")
    add(173.0, 1.0, 3, 9,  "", None, 2)
    add(174.0, 2.0, 3, 8,  "vibrato", None, 1, "F#7")

    add(176.0, 0.5, 2, 11, "", None, 1, "Bm")
    add(176.5, 0.5, 1, 12, "", None, 2)
    add(177.0, 0.5, 1, 15, "", None, 4)
    add(177.5, 0.5, 0, 14, "", None, 3)
    add(178.0, 2.0, 0, 17, "bend_full", 19, 3, "", "Climb B5")
    add(180.0, 1.5, 0, 19, "vibrato", None, 4, "A", "High B5")
    add(181.5, 0.5, 0, 17, "", None, 3)
    add(182.0, 2.0, 0, 14, "vibrato", None, 1)

    add(184.0, 1.0, 0, 17, "vibrato", None, 4, "D")
    add(185.0, 1.0, 0, 14, "", None, 1)
    add(186.0, 2.0, 1, 15, "bend_full", 17, 3, "", "Full Bend")
    add(188.0, 1.5, 1, 14, "vibrato", None, 2, "F#7")
    add(189.5, 0.5, 2, 15, "", None, 3)
    add(190.0, 2.0, 2, 14, "bend_full", 16, 2)

    add(192.0, 0.25, 0, 14, "", None, 3, "Bm")
    add(192.25,0.25, 0, 12, "pull", None, 1)
    add(192.5, 0.25, 1, 15, "", None, 4)
    add(192.75,0.25, 1, 12, "pull", None, 1)
    add(193.0, 1.0,  2, 14, "bend_full", 16, 3, "", "Bend")
    add(194.0, 2.0,  2, 11, "vibrato", None, 1)
    add(196.0, 1.5,  1, 14, "vibrato", None, 3, "A")
    add(197.5, 0.5,  1, 12, "", None, 1)
    add(198.0, 2.0,  1, 10, "bend_full", 12, 1)

    add(200.0, 2.0, 1, 12, "vibrato", None, 3, "G")
    add(202.0, 1.0, 1, 10, "", None, 1)
    add(203.0, 1.0, 2, 11, "", None, 2)
    add(204.0, 1.0, 2, 9,  "", None, 1, "Em7")
    add(205.0, 1.0, 3, 9,  "", None, 2)
    add(206.0, 2.0, 3, 11, "vibrato", None, 3, "F#7", "Dorian Next")

    # MOVEMENT III (Bars 53-76 | Beats 208..304): DORIAN LIFT
    add(208.0, 1.5, 1, 12, "vibrato", None, 3, "Bm7", "Dorian Lift")
    add(209.5, 0.5, 0, 10, "", None, 1)
    add(210.0, 2.0, 0, 14, "vibrato", None, 4)
    add(212.0, 2.0, 0, 16, "vibrato", None, 4, "E", "Dorian G#!")
    add(214.0, 1.0, 0, 14, "", None, 2)
    add(215.0, 1.0, 1, 15, "bend_full", 17, 3)

    add(216.0, 2.0, 1, 12, "vibrato", None, 1, "Gmaj7")
    add(218.0, 1.0, 1, 14, "slide_up", 15, 2)
    add(219.0, 1.0, 0, 14, "vibrato", None, 2)
    add(220.0, 1.5, 0, 17, "bend_full", 19, 3, "A", "Full Bend")
    add(221.5, 0.5, 0, 17, "", None, 3)
    add(222.0, 2.0, 0, 14, "vibrato", None, 1)

    add(224.0, 1.0, 2, 14, "bend_full", 16, 3, "Bm7")
    add(225.0, 1.0, 1, 15, "", None, 4)
    add(226.0, 2.0, 1, 12, "vibrato", None, 1)
    add(228.0, 1.5, 2, 13, "vibrato", None, 2, "E", "G# Color")
    add(229.5, 0.5, 1, 12, "", None, 1)
    add(230.0, 2.0, 1, 14, "bend_full", 16, 3)

    add(232.0, 1.5, 1, 15, "vibrato", None, 3, "Gmaj7")
    add(233.5, 0.5, 0, 14, "", None, 2)
    add(234.0, 1.0, 0, 15, "hammer", None, 3)
    add(235.0, 1.0, 0, 17, "", None, 4)
    add(236.0, 2.0, 0, 17, "bend_full", 19, 3, "A", "Soar!")
    add(238.0, 2.0, 0, 19, "vibrato", None, 4)

    add(240.0, 1.0, 1, 10, "", None, 1, "Bm7", "Dbl-Stop")
    add(240.0, 1.0, 2, 11, "", None, 2)
    add(241.0, 1.0, 1, 12, "", None, 1)
    add(241.0, 1.0, 2, 14, "", None, 3)
    add(242.0, 2.0, 1, 15, "vibrato", None, 3)
    add(244.0, 2.0, 1, 14, "bend_full", 16, 2, "E", "Dorian Cry")
    add(246.0, 1.0, 1, 12, "", None, 1)
    add(247.0, 1.0, 2, 13, "vibrato", None, 2)

    add(248.0, 1.5, 2, 11, "vibrato", None, 1, "Gmaj7")
    add(249.5, 0.5, 2, 14, "", None, 3)
    add(250.0, 1.0, 1, 15, "bend_full", 17, 3)
    add(251.0, 1.0, 0, 14, "", None, 2)
    add(252.0, 0.5, 0, 17, "", None, 4, "A")
    add(252.5, 0.5, 0, 14, "pull", None, 1)
    add(253.0, 0.5, 1, 17, "", None, 4)
    add(253.5, 0.5, 1, 14, "pull", None, 1)
    add(254.0, 2.0, 1, 15, "vibrato", None, 2)

    add(256.0, 0.5, 1, 12, "", None, 1, "Bm7")
    add(256.5, 0.5, 1, 15, "hammer", None, 4)
    add(257.0, 1.0, 0, 14, "", None, 3)
    add(258.0, 2.0, 0, 17, "bend_full", 19, 3, "", "Full Bend")
    add(260.0, 2.0, 0, 16, "vibrato", None, 2, "E", "G#5 Ring")
    add(262.0, 1.0, 0, 14, "", None, 1)
    add(263.0, 1.0, 1, 15, "", None, 2)

    add(264.0, 2.0, 1, 12, "vibrato", None, 1, "Gmaj7")
    add(266.0, 1.0, 2, 14, "bend_full", 16, 3)
    add(267.0, 1.0, 2, 11, "", None, 1)
    add(268.0, 1.5, 1, 14, "vibrato", None, 3, "A")
    add(269.5, 0.5, 1, 15, "", None, 4)
    add(270.0, 2.0, 0, 17, "vibrato", None, 4)

    add(272.0, 2.0, 0, 19, "vibrato", None, 4, "Bm7", "High B5")
    add(274.0, 1.0, 0, 17, "", None, 2)
    add(275.0, 1.0, 0, 14, "", None, 1)
    add(276.0, 2.5, 1, 16, "bend_1_5", 19, 3, "E", "1.5 Cry Bend")
    add(278.5, 0.5, 1, 14, "", None, 1)
    add(279.0, 1.0, 2, 13, "vibrato", None, 1)

    add(280.0, 1.5, 2, 11, "vibrato", None, 1, "Gmaj7")
    add(281.5, 0.5, 1, 12, "", None, 2)
    add(282.0, 2.0, 1, 15, "bend_full", 17, 3)
    add(284.0, 2.0, 0, 17, "vibrato", None, 4, "A")
    add(286.0, 1.0, 0, 15, "", None, 2)
    add(287.0, 1.0, 0, 14, "", None, 1)

    add(288.0, 1.5, 1, 12, "vibrato", None, 1, "Gmaj7", "Building...")
    add(289.5, 0.5, 1, 14, "hammer", None, 2)
    add(290.0, 2.0, 1, 15, "vibrato", None, 3)
    add(292.0, 1.0, 0, 14, "", None, 1, "A")
    add(293.0, 1.0, 0, 17, "", None, 4)
    add(294.0, 2.0, 0, 17, "bend_full", 19, 3, "", "Push Up!")

    add(296.0, 2.0, 0, 19, "vibrato", None, 4, "Bm", "Launch!")
    add(298.0, 1.0, 0, 17, "pull", None, 2)
    add(299.0, 1.0, 0, 14, "", None, 1)
    add(300.0, 2.0, 1, 15, "bend_full", 17, 3, "F#7")
    add(302.0, 2.0, 1, 14, "vibrato", None, 2, "", "Big Muff In!")

    # MOVEMENT IV (Bars 77-104 | Beats 304..416): COMFORTABLY NUMB STORM
    add(304.0, 2.0, 1, 15, "bend_full", 17, 3, "Bm", "BIG MUFF!")
    add(306.0, 1.0, 0, 14, "vibrato", None, 1)
    add(307.0, 0.5, 0, 17, "", None, 4)
    add(307.5, 0.5, 0, 14, "pull", None, 1)
    add(308.0, 1.5, 1, 15, "bend_full", 17, 3, "A")
    add(309.5, 0.5, 1, 12, "", None, 1)
    add(310.0, 2.0, 2, 14, "bend_full", 16, 3)

    add(312.0, 0.25, 0, 14, "", None, 3, "G", "Cascade!")
    add(312.25,0.25, 0, 10, "pull", None, 1)
    add(312.5, 0.25, 1, 12, "", None, 3)
    add(312.75,0.25, 1, 10, "pull", None, 1)
    add(313.0, 0.25, 2, 11, "", None, 2)
    add(313.25,0.25, 2, 9,  "pull", None, 1)
    add(313.5, 0.5,  3, 12, "", None, 3)
    add(314.0, 2.0,  3, 9,  "vibrato", None, 1)
    add(316.0, 1.0,  2, 9,  "slide_up", 11, 1, "Em")
    add(317.0, 1.0,  1, 12, "vibrato", None, 2)
    add(318.0, 2.0,  1, 14, "bend_half", 15, 3, "F#7", "1/2 Scream")

    add(320.0, 1.5, 1, 15, "vibrato", None, 2, "G")
    add(321.5, 0.5, 0, 14, "", None, 1)
    add(322.0, 1.0, 0, 17, "hammer", None, 3)
    add(323.0, 1.0, 0, 19, "vibrato", None, 4, "", "B5!")
    add(324.0, 2.0, 0, 19, "bend_full", 21, 3, "A", "B5->C#6!")
    add(326.0, 2.0, 0, 19, "vibrato", None, 3)

    add(328.0, 1.5, 0, 14, "let_ring", None, 1, "Bm", "Unison Roar")
    add(328.0, 1.5, 1, 17, "bend_full", 19, 3)
    add(329.5, 0.5, 0, 12, "", None, 1)
    add(330.0, 2.0, 0, 14, "vibrato", None, 2)
    add(332.0, 0.5, 1, 15, "", None, 3, "F#7")
    add(332.5, 0.5, 1, 14, "pull", None, 2)
    add(333.0, 0.5, 1, 12, "pull", None, 1)
    add(333.5, 0.5, 2, 14, "", None, 3)
    add(334.0, 2.0, 2, 11, "vibrato", None, 1)

    add(336.0, 0.5, 2, 11, "", None, 1, "Bm")
    add(336.5, 0.5, 2, 14, "hammer", None, 3)
    add(337.0, 0.25,1, 12, "", None, 1)
    add(337.25,0.25,1, 15, "hammer", None, 4)
    add(337.5, 0.5, 1, 12, "pull", None, 1)
    add(338.0, 2.0, 2, 14, "bend_full", 16, 3, "", "Wail Bend")
    add(340.0, 1.5, 1, 14, "vibrato", None, 3, "A")
    add(341.5, 0.5, 1, 12, "", None, 1)
    add(342.0, 2.0, 2, 14, "vibrato", None, 3)

    add(344.0, 0.5, 4, 14, "slide_up", 17, 3, "G", "Low Sweep")
    add(344.5, 0.5, 3, 14, "", None, 1)
    add(345.0, 0.5, 2, 14, "", None, 1)
    add(345.5, 0.5, 1, 15, "", None, 2)
    add(346.0, 2.0, 0, 17, "bend_full", 19, 3, "", "Full Bend")
    add(348.0, 1.5, 0, 15, "vibrato", None, 2, "Em")
    add(349.5, 0.5, 0, 14, "", None, 1)
    add(350.0, 2.0, 1, 14, "vibrato", None, 2, "F#7")

    add(352.0, 2.0, 1, 15, "bend_release", 17, 3, "G", "Bend+Rel")
    add(354.0, 1.0, 0, 14, "", None, 1)
    add(355.0, 1.0, 0, 15, "vibrato", None, 2)
    add(356.0, 1.5, 0, 17, "vibrato", None, 4, "A")
    add(357.5, 0.5, 0, 15, "", None, 2)
    add(358.0, 2.0, 0, 14, "vibrato", None, 1)

    add(360.0, 1.0, 1, 15, "", None, 3, "Bm", "Dbl-Stops")
    add(360.0, 1.0, 2, 14, "", None, 2)
    add(361.0, 1.0, 1, 12, "", None, 1)
    add(361.0, 1.0, 2, 11, "", None, 1)
    add(362.0, 2.0, 1, 15, "bend_full", 17, 3, "", "Peak Bend")
    add(364.0, 1.0, 1, 14, "vibrato", None, 2, "F#7")
    add(365.0, 1.0, 2, 15, "", None, 3)
    add(366.0, 2.0, 2, 14, "bend_full", 16, 2)

    add(368.0, 1.5, 0, 17, "bend_full", 19, 3, "Bm", "Climax!")
    add(369.5, 0.5, 0, 19, "", None, 4)
    add(370.0, 2.0, 0, 19, "bend_full", 21, 3, "", "C#6 Peak!")
    add(372.0, 1.0, 0, 19, "vibrato", None, 3, "A")
    add(373.0, 0.5, 0, 17, "pull", None, 1)
    add(373.5, 0.5, 1, 19, "", None, 3)
    add(374.0, 2.0, 1, 17, "vibrato", None, 1)

    add(376.0, 0.5, 0, 15, "", None, 2, "G")
    add(376.5, 0.5, 0, 14, "pull", None, 1)
    add(377.0, 0.5, 1, 15, "", None, 2)
    add(377.5, 0.5, 1, 12, "pull", None, 1)
    add(378.0, 2.0, 2, 14, "bend_full", 16, 3, "", "Full Bend")
    add(380.0, 1.0, 2, 11, "vibrato", None, 1, "Em")
    add(381.0, 1.0, 3, 12, "", None, 2)
    add(382.0, 2.0, 3, 11, "vibrato", None, 1, "F#7")

    add(384.0, 0.5, 2, 9,  "slide_up", 11, 1, "G")
    add(384.5, 0.5, 1, 10, "", None, 1)
    add(385.0, 0.5, 1, 12, "hammer", None, 3)
    add(385.5, 0.5, 0, 10, "", None, 1)
    add(386.0, 2.0, 0, 14, "vibrato", None, 3)
    add(388.0, 2.0, 0, 17, "bend_1_5", 20, 3, "A", "1.5 Scream!")
    add(390.0, 2.0, 0, 17, "vibrato", None, 3)

    add(392.0, 2.0, 0, 19, "vibrato", None, 4, "Bm", "B5 Hold")
    add(394.0, 1.0, 0, 17, "", None, 2)
    add(395.0, 1.0, 0, 14, "", None, 1)
    add(396.0, 2.0, 1, 15, "bend_full", 17, 3, "F#7")
    add(398.0, 2.0, 1, 14, "vibrato", None, 2)

    add(400.0, 1.5, 1, 15, "bend_full", 17, 3, "Bm", "Final Cry")
    add(401.5, 0.5, 0, 14, "", None, 1)
    add(402.0, 1.0, 0, 17, "", None, 3)
    add(403.0, 1.0, 0, 19, "vibrato", None, 4)
    add(404.0, 2.0, 0, 17, "vibrato", None, 3, "A")
    add(406.0, 1.0, 0, 15, "", None, 2)
    add(407.0, 1.0, 0, 14, "", None, 1)

    add(408.0, 2.0, 1, 15, "bend_full", 17, 3, "G")
    add(410.0, 1.0, 1, 12, "", None, 1)
    add(411.0, 1.0, 2, 14, "", None, 3)
    add(412.0, 1.0, 2, 11, "vibrato", None, 1, "Em")
    add(413.0, 1.0, 2, 9,  "", None, 1)
    add(414.0, 2.0, 3, 11, "vibrato", None, 3, "F#7", "Starlight")

    # MOVEMENT V (Bars 105-120 | Beats 416..480): FADE INTO STARLIGHT
    add(416.0, 2.0, 1, 12, "vibrato", None, 3, "Bm", "Reprise")
    add(418.0, 2.0, 0, 10, "vibrato", None, 1)
    add(420.0, 2.0, 0, 14, "vibrato", None, 4)
    add(422.0, 2.0, 0, 12, "harmonic", None, 4, "", "Harmonic")

    add(424.0, 2.0, 1, 12, "vibrato", None, 3, "Gmaj7")
    add(426.0, 1.0, 1, 10, "", None, 1)
    add(427.0, 1.0, 2, 11, "vibrato", None, 2)
    add(428.0, 2.0, 2, 9,  "vibrato", None, 1)
    add(430.0, 2.0, 3, 9,  "vibrato", None, 3)

    add(432.0, 2.0, 2, 7,  "slide_up", 9, 1, "Em7", "Slide")
    add(434.0, 2.0, 2, 9,  "vibrato", None, 3)
    add(436.0, 2.0, 1, 10, "bend_release", 12, 2, "", "Bend+Rel")
    add(438.0, 2.0, 1, 7,  "vibrato", None, 1)

    add(440.0, 2.0, 2, 11, "vibrato", None, 3, "F#m")
    add(442.0, 2.0, 1, 10, "vibrato", None, 1)
    add(444.0, 2.0, 2, 10, "bend_half", 11, 2, "F#7", "1/2 Bend")
    add(446.0, 2.0, 1, 11, "vibrato", None, 3)

    add(448.0, 2.0, 3, 9,  "vibrato", None, 3, "Bm", "Warm Reprise")
    add(450.0, 2.0, 2, 7,  "vibrato", None, 1)
    add(452.0, 2.0, 1, 7,  "vibrato", None, 1)
    add(454.0, 2.0, 0, 7,  "vibrato", None, 1)

    add(456.0, 2.0, 1, 10, "bend_full", 12, 2, "Bm", "Final Bend")
    add(458.0, 2.0, 1, 12, "vibrato", None, 3)
    add(460.0, 2.0, 2, 11, "vibrato", None, 2)
    add(462.0, 2.0, 3, 9,  "vibrato", None, 1)

    add(464.0, 4.0, 1, 12, "harmonic", None, 4, "Bm", "<12> Chime")
    add(468.0, 4.0, 2, 7,  "harmonic", None, 1, "", "<7> Chime")

    add(472.0, 4.0, 1, 12, "vibrato", None, 3, "Bm", "Peace")
    add(476.0, 4.0, 2, 4,  "let_ring", None, 1, "", "Starlight End")
    add(476.0, 4.0, 0, 7,  "vibrato", None, 4)

    seen = set()
    for e in ev:
        assert 0.0 <= e.start_beat < TOTAL_BEATS, f"Out of range: {e}"
        assert e.start_beat + e.duration_beats <= TOTAL_BEATS + 1e-6, f"Past end: {e}"
        assert 0 <= e.string_idx <= 5 and 0 <= e.fret <= 22, f"Invalid string/fret: {e}"
        key = (round(e.start_beat, 4), e.string_idx)
        assert key not in seen, f"Duplicate string attack at {key}: {e}"
        seen.add(key)
        p0 = int(e.start_beat // BEATS_PER_PAGE)
        p1 = int((e.start_beat + e.duration_beats - 1e-5) // BEATS_PER_PAGE)
        assert p0 == p1, f"Event crosses 2-bar page boundary: {e}"

    return GuitarPhrase(
        title="Echoes of B Minor — Gilmour Tribute Solo",
        subtitle="120 Bars • 5 Movements • Standard Sheet Music + 6-String TAB + Live Fretboard",
        tempo_bpm=int(BPM),
        time_sig=(4, 4),
        key_sig="Bm",
        prefer_flats=False,
        tuning=list(STANDARD_TUNING),
        tuning_name="Standard (EADGBE)",
        events=ev,
    )


# =============================================================================
# 6. STEREO AUDIO SYNTHESIS (float32 BACKING TRACK + GILMOUR LEAD DSP)
# =============================================================================

def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def add_stereo_f32(buf: np.ndarray, start_idx: int, sig_l: np.ndarray, sig_r: Optional[np.ndarray] = None) -> None:
    if sig_r is None:
        sig_r = sig_l
    if start_idx < 0 or start_idx >= buf.shape[0]:
        return
    n = min(len(sig_l), buf.shape[0] - start_idx)
    if n > 0:
        buf[start_idx:start_idx + n, 0] += sig_l[:n]
        buf[start_idx:start_idx + n, 1] += sig_r[:n]


def build_drum_kit() -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(42)
    n_k = int(0.45 * SR)
    t = np.arange(n_k, dtype=np.float32) / SR
    f_k = 44.0 + 96.0 * np.exp(-t / 0.028)
    kick = np.sin(2.0 * np.pi * np.cumsum(f_k) / SR) * np.exp(-t / 0.16) * 1.15
    n_c = int(0.014 * SR)
    b_kc, a_kc = signal.butter(2, [1200, 4200], btype="bandpass", fs=SR)
    click = signal.lfilter(b_kc, a_kc, rng.normal(0, 1, n_c)).astype(np.float32) * np.exp(-np.arange(n_c, dtype=np.float32) / (0.004 * SR))
    kick[:n_c] += 0.35 * click
    kick = np.tanh(kick * 1.4).astype(np.float32) * 0.95

    n_s = int(0.85 * SR)
    t_s = np.arange(n_s, dtype=np.float32) / SR
    f_sn = 178.0 + 48.0 * np.exp(-t_s / 0.018)
    body = np.sin(2.0 * np.pi * np.cumsum(f_sn) / SR) * np.exp(-t_s / 0.095)
    b_sn, a_sn = signal.butter(2, [1100, 7500], btype="bandpass", fs=SR)
    wires = signal.lfilter(b_sn, a_sn, rng.normal(0, 1, n_s)).astype(np.float32) * np.exp(-t_s / 0.14)
    b_rv, a_rv = signal.butter(2, [450, 4500], btype="bandpass", fs=SR)
    rev_l = signal.lfilter(b_rv, a_rv, rng.normal(0, 1, n_s)).astype(np.float32)
    rev_r = signal.lfilter(b_rv, a_rv, rng.normal(0, 1, n_s)).astype(np.float32)
    gate_env = np.clip((t_s - 0.015) / 0.02, 0.0, 1.0) * np.exp(-np.maximum(0.0, t_s - 0.03) / 0.24)
    snare_l = (np.tanh((0.85 * body + 0.72 * wires + 0.34 * rev_l * gate_env) * 1.35) * 0.85).astype(np.float32)
    snare_r = (np.tanh((0.85 * body + 0.72 * wires + 0.34 * rev_r * gate_env) * 1.35) * 0.85).astype(np.float32)

    def make_cymbal(dur: float, decay: float, hp_hz: float, amp: float) -> Tuple[np.ndarray, np.ndarray]:
        nc = int(dur * SR)
        tc = np.arange(nc, dtype=np.float32) / SR
        metallic = (
            np.sin(2 * np.pi * 3120 * tc) * 0.20 +
            np.sin(2 * np.pi * 4580 * tc) * 0.25 +
            np.sin(2 * np.pi * 6340 * tc) * 0.25 +
            rng.normal(0, 0.7, nc).astype(np.float32)
        )
        bh, ah = signal.butter(2, hp_hz, btype="highpass", fs=SR)
        cym_l = (signal.lfilter(bh, ah, metallic + rng.normal(0, 0.25, nc)).astype(np.float32) * np.exp(-tc / decay) * amp)
        cym_r = (signal.lfilter(bh, ah, metallic + rng.normal(0, 0.25, nc)).astype(np.float32) * np.exp(-tc / decay) * amp)
        return cym_l, cym_r

    def make_tom(f_low: float) -> np.ndarray:
        nt = int(0.55 * SR)
        tt = np.arange(nt, dtype=np.float32) / SR
        ft = f_low + 42.0 * np.exp(-tt / 0.035)
        tom = np.sin(2 * np.pi * np.cumsum(ft) / SR) * np.exp(-tt / 0.22) * 0.85
        return np.tanh(tom * 1.2).astype(np.float32)

    return {
        "kick": (kick, kick),
        "snare": (snare_l, snare_r),
        "hh_c": make_cymbal(0.14, 0.035, 6200, 0.36),
        "hh_o": make_cymbal(0.55, 0.16,  5600, 0.42),
        "ride": make_cymbal(1.40, 0.42,  3800, 0.38),
        "crash": make_cymbal(2.60, 0.85, 2800, 0.56),
        "tom_hi": (make_tom(130.0), make_tom(130.0)),
        "tom_md": (make_tom(105.0), make_tom(105.0)),
        "tom_lo": (make_tom(82.0),  make_tom(82.0)),
    }


def synth_backing_track(progression: Sequence[Tuple[float, float, str, int]], total_samples: int) -> np.ndarray:
    t0 = time.time()
    drums_buf = np.zeros((total_samples, 2), dtype=np.float32)
    bass_buf  = np.zeros((total_samples, 2), dtype=np.float32)
    pad_buf   = np.zeros((total_samples, 2), dtype=np.float32)
    rhy_buf   = np.zeros((total_samples, 2), dtype=np.float32)
    kit = build_drum_kit()

    for b0, b1, ch, mov in progression:
        midis, bass_midi = CHORD_AUDIO_DATA[ch]
        i0 = int(round(b0 * BEAT_SEC * SR))
        dur_s = (b1 - b0) * BEAT_SEC
        n = int(round((dur_s + 0.65) * SR))
        t = np.arange(n, dtype=np.float32) / SR
        att = min(0.35, dur_s * 0.2)
        env = np.clip(t / att, 0.0, 1.0) * np.clip((dur_s + 0.65 - t) / 0.65, 0.0, 1.0)

        pad_gain = {1: 0.36, 2: 0.40, 3: 0.45, 4: 0.50, 5: 0.38}[mov]
        sig_l = np.zeros(n, dtype=np.float32)
        sig_r = np.zeros(n, dtype=np.float32)
        for idx_m, m in enumerate(midis):
            fc = midi_to_hz(m)
            d1, d2 = fc * 0.9972, fc * 1.0028
            v_l = 0.75 * np.sin(2 * np.pi * d1 * t) + 0.24 * np.sin(4 * np.pi * d1 * t) + 0.10 * np.sin(6 * np.pi * d1 * t)
            v_r = 0.75 * np.sin(2 * np.pi * d2 * t) + 0.24 * np.sin(4 * np.pi * d2 * t) + 0.10 * np.sin(6 * np.pi * d2 * t)
            if mov in (2, 3, 4):
                v_l += 0.15 * np.sin(2 * np.pi * (fc * 2.0) * t) + 0.08 * np.sin(2 * np.pi * (fc * 3.0) * t)
                v_r += 0.15 * np.sin(2 * np.pi * (fc * 2.0) * t) + 0.08 * np.sin(2 * np.pi * (fc * 3.0) * t)
            pan = 0.35 + 0.30 * (idx_m / max(1, len(midis) - 1))
            sig_l += v_l * (1.0 - pan) * 0.25
            sig_r += v_r * pan * 0.25

        shimmer = 1.0 + 0.07 * np.sin(2 * np.pi * 0.45 * t)
        add_stereo_f32(pad_buf, i0, sig_l * env * pad_gain * shimmer, sig_r * env * pad_gain / shimmer)

        bass_notes = []
        cur = b0
        while cur < b1 - 1e-4:
            if mov in (1, 5):
                if mov == 1 and cur < 32.0:
                    cur += 4.0
                    continue
                step = min(4.0, b1 - cur)
                bass_notes.append((cur, step, bass_midi))
            elif mov in (2, 3):
                for off, d in [(0.0, 1.5), (1.5, 0.5), (2.0, 1.0), (3.0, 1.0)]:
                    if cur + off < b1 - 1e-4:
                        nm = bass_midi if off != 3.0 else bass_midi + 7
                        bass_notes.append((cur + off, min(d, b1 - (cur + off)), nm))
                step = 4.0
            else:
                for off in np.arange(0.0, min(4.0, b1 - cur), 0.5):
                    nm = bass_midi if int(off * 2) % 4 != 3 else bass_midi + 7
                    bass_notes.append((cur + off, 0.48, nm))
                step = 4.0
            cur += step

        for nb, nd, nm in bass_notes:
            ib = int(round(nb * BEAT_SEC * SR))
            ns = int(round((nd * BEAT_SEC + 0.08) * SR))
            tb = np.arange(ns, dtype=np.float32) / SR
            fb = midi_to_hz(nm)
            bw = (
                1.0 * np.sin(2 * np.pi * fb * tb) +
                0.48 * np.exp(-tb * 4.5) * np.sin(4 * np.pi * fb * tb) +
                0.22 * np.exp(-tb * 9.0) * np.sin(6 * np.pi * fb * tb)
            )
            b_env = np.clip(tb / 0.008, 0.0, 1.0) * np.exp(-tb / max(0.35, nd * BEAT_SEC * 0.9))
            b_env *= np.clip((ns / SR - tb) / 0.025, 0.0, 1.0)
            b_sig = (np.tanh(bw * b_env * 1.45) * 0.58).astype(np.float32)
            add_stereo_f32(bass_buf, ib, b_sig, b_sig)

        cur_bar = int(b0 // 4.0)
        end_bar = int(math.ceil(b1 / 4.0))
        for bar_i in range(cur_bar, end_bar):
            bar_b0 = max(b0, bar_i * 4.0)
            bar_b1 = min(b1, (bar_i + 1) * 4.0)
            if mov in (1, 3, 5):
                for step_i in range(8):
                    sb = bar_b0 + step_i * 0.5
                    if sb >= bar_b1 - 1e-4:
                        break
                    gm = midis[step_i % len(midis)]
                    is0 = int(round(sb * BEAT_SEC * SR))
                    ns0 = int(round(1.35 * SR))
                    tr = np.arange(ns0, dtype=np.float32) / SR
                    fg = midi_to_hz(gm)
                    gw = np.sin(2 * np.pi * fg * tr) + 0.45 * np.exp(-tr * 2.2) * np.sin(4 * np.pi * fg * tr) + 0.20 * np.exp(-tr * 4.5) * np.sin(6 * np.pi * fg * tr)
                    g_env = np.clip(tr / 0.006, 0.0, 1.0) * np.exp(-tr / 0.42)
                    pan = 0.28 if step_i % 2 == 0 else 0.72
                    amp = 0.21 if mov != 3 else 0.16
                    add_stereo_f32(rhy_buf, is0, (gw * g_env * amp * (1.0 - pan)).astype(np.float32), (gw * g_env * amp * pan).astype(np.float32))
            if mov in (2, 4):
                strums = [(bar_b0, 1.0), (bar_b0 + 1.5, 0.55), (bar_b0 + 2.0, 0.90)]
                if mov == 4:
                    strums.append((bar_b0 + 3.5, 0.70))
                for sb, amp_s in strums:
                    if sb >= bar_b1 - 1e-4:
                        break
                    for idx_m, gm in enumerate(midis[:4]):
                        is0 = int(round((sb + idx_m * 0.014) * BEAT_SEC * SR))
                        ns0 = int(round(0.95 * SR))
                        tr = np.arange(ns0, dtype=np.float32) / SR
                        fg = midi_to_hz(gm)
                        gw = np.sin(2 * np.pi * fg * tr) + 0.52 * np.sin(4 * np.pi * fg * tr) + 0.25 * np.sin(6 * np.pi * fg * tr)
                        g_env = np.clip(tr / 0.005, 0.0, 1.0) * np.exp(-tr / 0.34)
                        drive = 2.4 if mov == 4 else 1.55
                        gsig = (np.tanh(gw * g_env * drive) * 0.13 * amp_s).astype(np.float32)
                        add_stereo_f32(rhy_buf, is0, gsig * 0.72, gsig * 0.68)

    for bar_i in range(TOTAL_BARS):
        bb = bar_i * 4.0
        mov = 1 if bar_i < 24 else (2 if bar_i < 52 else (3 if bar_i < 76 else (4 if bar_i < 104 else 5)))
        if mov == 1:
            if bar_i in (0, 8, 16):
                add_stereo_f32(drums_buf, int(round(bb * BEAT_SEC * SR)), kit["crash"][0] * 0.60, kit["crash"][1] * 0.60)
            if bar_i >= 12:
                add_stereo_f32(drums_buf, int(round(bb * BEAT_SEC * SR)), kit["kick"][0] * 0.68, kit["kick"][1] * 0.68)
                add_stereo_f32(drums_buf, int(round((bb + 2.0) * BEAT_SEC * SR)), kit["ride"][0] * 0.55, kit["ride"][1] * 0.55)
            if bar_i == 23:
                for off, tm in [(2.5, "tom_hi"), (3.0, "tom_md"), (3.5, "tom_lo")]:
                    add_stereo_f32(drums_buf, int(round((bb + off) * BEAT_SEC * SR)), kit[tm][0] * 0.80, kit[tm][1] * 0.80)
        elif mov in (2, 3, 4):
            if bar_i in (24, 32, 40, 52, 60, 68, 76, 84, 92, 100):
                add_stereo_f32(drums_buf, int(round(bb * BEAT_SEC * SR)), kit["crash"][0], kit["crash"][1])
            kicks = [0.0, 1.5, 2.0] if mov < 4 else [0.0, 1.5, 2.0, 3.5]
            for ko in kicks:
                add_stereo_f32(drums_buf, int(round((bb + ko) * BEAT_SEC * SR)), kit["kick"][0], kit["kick"][1])
            for so in (1.0, 3.0):
                add_stereo_f32(drums_buf, int(round((bb + so) * BEAT_SEC * SR)), kit["snare"][0], kit["snare"][1])
            cym_key = "hh_c" if mov == 2 else ("ride" if mov == 3 else "hh_o")
            cym_g = 0.68 if mov < 4 else 0.62
            for ho in np.arange(0.0, 4.0, 0.5):
                g = cym_g * (1.0 if int(ho * 2) % 2 == 0 else 0.62)
                add_stereo_f32(drums_buf, int(round((bb + ho) * BEAT_SEC * SR)), kit[cym_key][0] * g, kit[cym_key][1] * g)
            if (bar_i + 1) % 4 == 0:
                for off, tm in [(3.25, "snare"), (3.5, "tom_hi"), (3.75, "tom_lo")]:
                    add_stereo_f32(drums_buf, int(round((bb + off) * BEAT_SEC * SR)), kit[tm][0] * 0.72, kit[tm][1] * 0.72)
        else:
            if bar_i == 104:
                add_stereo_f32(drums_buf, int(round(bb * BEAT_SEC * SR)), kit["crash"][0] * 0.70, kit["crash"][1] * 0.70)
            if bar_i < 116:
                fade_w = max(0.2, 1.0 - (bar_i - 104) / 14.0)
                add_stereo_f32(drums_buf, int(round(bb * BEAT_SEC * SR)), kit["kick"][0] * 0.65 * fade_w, kit["kick"][1] * 0.65 * fade_w)
                add_stereo_f32(drums_buf, int(round((bb + 2.0) * BEAT_SEC * SR)), kit["snare"][0] * 0.42 * fade_w, kit["snare"][1] * 0.42 * fade_w)
                for ho in (0.0, 1.0, 2.0, 3.0):
                    add_stereo_f32(drums_buf, int(round((bb + ho) * BEAT_SEC * SR)), kit["ride"][0] * 0.50 * fade_w, kit["ride"][1] * 0.50 * fade_w)

    sos_pad_lp = signal.butter(2, 2800.0, btype="lowpass", fs=SR, output="sos")
    pad_buf[:, 0] = signal.sosfilt(sos_pad_lp, pad_buf[:, 0]).astype(np.float32)
    pad_buf[:, 1] = signal.sosfilt(sos_pad_lp, pad_buf[:, 1]).astype(np.float32)

    sos_bass_lp = signal.butter(2, 1100.0, btype="lowpass", fs=SR, output="sos")
    bass_buf[:, 0] = signal.sosfilt(sos_bass_lp, bass_buf[:, 0]).astype(np.float32)
    bass_buf[:, 1] = signal.sosfilt(sos_bass_lp, bass_buf[:, 1]).astype(np.float32)

    backing = (0.90 * drums_buf + 0.88 * bass_buf + 0.66 * pad_buf + 0.70 * rhy_buf).astype(np.float32)
    print(f"Backing track synthesized in {time.time() - t0:.2f}s")
    return backing


def stereo_chorus_f32(mono: np.ndarray, sr: int = SR, rate: float = 0.42, depth_ms: float = 3.0, base_ms: float = 11.0, wet: float = 0.28) -> np.ndarray:
    n = len(mono)
    idx = np.arange(n, dtype=np.float32)
    mod_l = (base_ms + depth_ms * np.sin(2.0 * np.pi * rate * idx / sr)) * (sr / 1000.0)
    mod_r = (base_ms + depth_ms * np.sin(2.0 * np.pi * rate * idx / sr + np.pi * 0.65)) * (sr / 1000.0)
    pos_l = np.clip(idx - mod_l, 0, n - 2)
    pos_r = np.clip(idx - mod_r, 0, n - 2)
    i0_l, i0_r = pos_l.astype(np.int32), pos_r.astype(np.int32)
    f_l, f_r = pos_l - i0_l, pos_r - i0_r
    del_l = mono[i0_l] * (1.0 - f_l) + mono[i0_l + 1] * f_l
    del_r = mono[i0_r] * (1.0 - f_r) + mono[i0_r + 1] * f_r
    out = np.empty((n, 2), dtype=np.float32)
    out[:, 0] = mono * (1.0 - wet * 0.45) + del_l * wet
    out[:, 1] = mono * (1.0 - wet * 0.45) + del_r * wet
    return out


def synth_lead_guitar(phrase: GuitarPhrase, total_samples: int) -> np.ndarray:
    t0 = time.time()
    bus_clean = np.zeros(total_samples, dtype=np.float32)
    bus_od    = np.zeros(total_samples, dtype=np.float32)
    bus_muff  = np.zeros(total_samples, dtype=np.float32)
    bc_click, ac_click = signal.butter(2, [800, 3200], btype="bandpass", fs=SR)

    for ev in phrase.events:
        b = ev.start_beat
        mov = get_movement_info(b)[0]
        dur_sec = ev.duration_beats * BEAT_SEC
        n = max(1, int(round(dur_sec * SR)))
        tail = int(0.16 * SR)
        tot = n + tail
        t = np.arange(tot, dtype=np.float64) / SR

        m0 = ev.sounding_midi(phrase.tuning)
        f0 = midi_to_hz(m0)
        freq = np.full(tot, f0, dtype=np.float64)

        if ev.technique in ("bend_full", "bend_half", "bend_1_5"):
            semi = 2.0 if ev.technique == "bend_full" else (1.0 if ev.technique == "bend_half" else 3.0)
            if ev.target_fret is not None:
                semi = float(ev.target_fret - ev.fret)
            f_tgt = f0 * (2.0 ** (semi / 12.0))
            b_start = min(0.06, dur_sec * 0.10)
            b_len = min(0.28, max(0.08, dur_sec * 0.35))
            u = np.clip((t - b_start) / b_len, 0.0, 1.0)
            freq = f0 + (f_tgt - f0) * 0.5 * (1.0 - np.cos(np.pi * u))
        elif ev.technique == "bend_release":
            semi = 2.0 if ev.target_fret is None else float(ev.target_fret - ev.fret)
            f_tgt = f0 * (2.0 ** (semi / 12.0))
            u1 = np.clip((t - 0.04) / max(0.10, dur_sec * 0.28), 0.0, 1.0)
            u2 = np.clip((t - dur_sec * 0.50) / max(0.10, dur_sec * 0.28), 0.0, 1.0)
            freq = f0 + (f_tgt - f0) * (0.5 * (1.0 - np.cos(np.pi * u1)) - 0.5 * (1.0 - np.cos(np.pi * u2)))
        elif ev.technique in ("slide_up", "slide_down") and ev.target_fret is not None:
            f_tgt = midi_to_hz(phrase.tuning[ev.string_idx] + ev.target_fret)
            s_start = min(0.04, dur_sec * 0.10)
            s_len = min(0.20, max(0.06, dur_sec * 0.50))
            u = np.clip((t - s_start) / s_len, 0.0, 1.0)
            freq = f0 + (f_tgt - f0) * 0.5 * (1.0 - np.cos(np.pi * u))

        vib_delay = 0.08 if ev.technique == "vibrato" else 0.18
        vib_cents = 25.0 if ev.technique in ("vibrato", "bend_full", "bend_1_5") else (14.0 if dur_sec >= 0.65 else 4.0)
        vib_env = np.clip((t - vib_delay) / 0.22, 0.0, 1.0)
        freq = freq * (2.0 ** ((vib_cents * vib_env * np.sin(2.0 * np.pi * 5.2 * t)) / 1200.0))

        phase = 2.0 * np.pi * np.cumsum(freq) / SR
        if ev.technique == "harmonic":
            weights = [0.22, 1.0, 0.46, 0.14, 0.04]
        elif mov == 4:
            weights = [1.0, 0.78, 0.55, 0.36, 0.26, 0.18, 0.12]
        else:
            weights = [1.0, 0.72, 0.42, 0.16, 0.24, 0.14, 0.07]

        wave = np.zeros(tot, dtype=np.float64)
        for k, w in enumerate(weights, start=1):
            wave += w * np.exp(-t * (0.24 + 0.28 * (k - 1))) * np.sin(k * phase)

        if ev.technique not in ("hammer", "pull"):
            rng = np.random.default_rng(int(b * 100 + m0) & 0xFFFFFFFF)
            cl = min(tot, int(0.015 * SR))
            click = signal.lfilter(bc_click, ac_click, rng.normal(0, 1, cl)) * np.exp(-np.arange(cl) / (0.0035 * SR))
            wave[:cl] += 0.45 * click

        att = int(0.006 * SR) if ev.technique not in ("hammer", "pull") else int(0.016 * SR)
        env = np.ones(tot, dtype=np.float64)
        if att > 0:
            env[:att] = np.linspace(0.0, 1.0, att)
        env *= np.exp(-t * (0.17 if dur_sec > 1.2 else 0.27))
        rs = max(att, n - int(0.025 * SR))
        if tot - rs > 0:
            env[rs:] *= np.linspace(1.0, 0.0, tot - rs) ** 1.4

        sig = (wave * env).astype(np.float32)
        i0 = int(round(b * BEAT_SEC * SR))
        if i0 < total_samples:
            m_len = min(tot, total_samples - i0)
            if mov in (1, 5):
                bus_clean[i0:i0 + m_len] += sig[:m_len]
            elif mov in (2, 3):
                bus_od[i0:i0 + m_len] += sig[:m_len]
            else:
                bus_muff[i0:i0 + m_len] += sig[:m_len]

    y_cl = np.tanh(bus_clean * 1.45) * 0.90
    x_od = bus_od * 3.4
    y_od = (np.tanh(x_od) + 0.12 * np.tanh(1.7 * x_od) - 0.06 * (x_od / (1.0 + np.abs(x_od)))) * 0.72
    x_mf = bus_muff * 7.5
    y_mf = (np.tanh(x_mf) + 0.22 * np.tanh(2.4 * x_mf) - 0.08 * (x_mf / (1.0 + np.abs(x_mf)))) * 0.66
    lead_mono = (y_cl + y_od + y_mf).astype(np.float32)

    sos_hp = signal.butter(2, 95.0, btype="highpass", fs=SR, output="sos")
    sos_lp = signal.butter(4, 3800.0, btype="lowpass", fs=SR, output="sos")
    b_pk, a_pk = signal.iirpeak(2050.0 / (SR / 2.0), Q=1.35)
    lead_mono = signal.sosfilt(sos_hp, lead_mono).astype(np.float32)
    lead_mono = (0.56 * lead_mono + 0.44 * signal.lfilter(b_pk, a_pk, lead_mono)).astype(np.float32)
    lead_mono = signal.sosfilt(sos_lp, lead_mono).astype(np.float32)

    lead_st = stereo_chorus_f32(lead_mono, wet=0.25)

    d1 = int(round(0.75 * BEAT_SEC * SR))
    d2 = int(round(1.50 * BEAT_SEC * SR))
    sos_dlp = signal.butter(2, 2300.0, btype="lowpass", fs=SR, output="sos")
    dly_src = signal.sosfilt(sos_dlp, lead_mono).astype(np.float32)
    if d1 < total_samples:
        lead_st[d1:, 0] += 0.35 * dly_src[:-d1]
        lead_st[d1:, 1] += 0.22 * dly_src[:-d1]
    if d2 < total_samples:
        lead_st[d2:, 0] += 0.16 * dly_src[:-d2]
        lead_st[d2:, 1] += 0.28 * dly_src[:-d2]

    rng_r = np.random.default_rng(77)
    rev_len = int(2.2 * SR)
    tr = np.arange(rev_len, dtype=np.float32) / SR
    ir_l = rng_r.normal(0, 1, rev_len).astype(np.float32) * np.exp(-tr / 0.52)
    ir_r = rng_r.normal(0, 1, rev_len).astype(np.float32) * np.exp(-tr / 0.52)
    ir_l[:int(0.025 * SR)] = 0.0
    ir_r[:int(0.028 * SR)] = 0.0
    sos_rlp = signal.butter(2, 2800.0, btype="lowpass", fs=SR, output="sos")
    ir_l = signal.sosfilt(sos_rlp, ir_l).astype(np.float32)
    ir_r = signal.sosfilt(sos_rlp, ir_r).astype(np.float32)
    ir_l /= float(np.sqrt(np.sum(ir_l ** 2)) + 1e-9)
    ir_r /= float(np.sqrt(np.sum(ir_r ** 2)) + 1e-9)

    wet_l = signal.fftconvolve(lead_st[:, 0], ir_l, mode="full")[:total_samples].astype(np.float32)
    wet_r = signal.fftconvolve(lead_st[:, 1], ir_r, mode="full")[:total_samples].astype(np.float32)
    lead_st[:, 0] += 0.30 * wet_l
    lead_st[:, 1] += 0.30 * wet_r

    print(f"Lead guitar synthesized in {time.time() - t0:.2f}s")
    return lead_st


def render_master_audio_wav(phrase: GuitarPhrase, progression: Sequence[Tuple[float, float, str, int]], wav_path: str) -> None:
    backing = synth_backing_track(progression, AUDIO_SAMPLES)
    lead = synth_lead_guitar(phrase, AUDIO_SAMPLES)
    mix = backing + 1.05 * lead
    del backing, lead

    rms = float(np.sqrt(np.mean(mix ** 2) + 1e-12))
    scale = 0.25 / max(rms, 1e-6)
    mix = (np.tanh(mix * scale * 0.92) / math.tanh(0.92) * 0.94).astype(np.float32)

    fade_start = int(round((TOTAL_SEC + 0.3) * SR))
    fade_end = min(AUDIO_SAMPLES, int(round(VIDEO_SEC * SR)))
    if fade_end > fade_start:
        mix[fade_start:fade_end] *= np.linspace(1.0, 0.0, fade_end - fade_start, dtype=np.float32)[:, None]
    if fade_end < AUDIO_SAMPLES:
        mix[fade_end:] = 0.0

    pcm = np.clip(mix * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(wav_path, SR, pcm)
    print(f"Master stereo WAV written: {wav_path} ({os.path.getsize(wav_path) / (1024 * 1024):.1f} MB)")


# =============================================================================
# 7. 1920x1080 DAYLIGHT LAYOUT & PAGE-CACHED VIDEO RENDERER
# =============================================================================

MARGIN = 16
INNER_W = WIDTH - 2 * MARGIN  # 1888 px
HEADER_RECT = (MARGIN, 16, INNER_W, 84)       # y: 16..100
CHORD_RECT  = (MARGIN, 108, INNER_W, 162)     # y: 108..270
SHEET_RECT  = (MARGIN, 278, INNER_W, 448)     # y: 278..726
FRET_RECT   = (MARGIN, 734, INNER_W, 220)     # y: 734..954
SCRUB_RECT  = (MARGIN, 962, INNER_W, 46)      # y: 962..1008
LEGEND_RECT = (MARGIN, 1016, INNER_W, 48)     # y: 1016..1064


def active_events_at_beat(events: Sequence[GuitarNoteEvent], beat: float) -> List[GuitarNoteEvent]:
    return [ev for ev in events if ev.start_beat - 1e-4 <= beat < ev.start_beat + ev.duration_beats - 1e-4]


def draw_header_static(canvas: np.ndarray, phrase: GuitarPhrase, mov_info: Tuple) -> None:
    x, y, w, h = HEADER_RECT
    draw_rounded_rect(canvas, (x, y, w, h), 12, fill_bgr=THEME.header_tint, border_bgr=THEME.border_light, thickness=2)
    _, _, _, mov_title, mov_tone, _ = mov_info
    FONTS.draw_text(canvas, f"{phrase.title}  —  {mov_title}", (x + 20, y + 11), role="display", size=27, color_bgr=THEME.ink_black, anchor="tl")
    FONTS.draw_text(canvas, f"{mov_tone}   •   {phrase.subtitle}", (x + 20, y + 48), role="sans", size=15, color_bgr=THEME.ink_muted, anchor="tl")

    meta_items = [
        (f"{phrase.tempo_bpm} BPM", (222, 240, 255), (42, 120, 200)),
        (f"KEY {phrase.key_sig}", (252, 238, 194), (186, 134, 18)),
        (f"{phrase.time_sig[0]}/{phrase.time_sig[1]}", (226, 250, 232), (38, 152, 76)),
        (phrase.tuning_name, (242, 234, 255), (124, 64, 198)),
    ]
    cur_rx = x + w - 16
    for text, fill_rgb, border_rgb in reversed(meta_items):
        tw, _ = FONTS.measure_text(text, role="sans_bold", size=13)
        bw = tw + 20
        draw_pill_badge(
            canvas, (cur_rx - bw / 2.0, y + 24), text,
            fill_bgr=(fill_rgb[2], fill_rgb[1], fill_rgb[0]),
            border_bgr=(border_rgb[2], border_rgb[1], border_rgb[0]),
            text_bgr=THEME.ink_black, role="sans_bold", font_size=13, pad_x=10, pad_y=4, border_thickness=2,
        )
        cur_rx -= bw + 8


def draw_header_live_pill(canvas: np.ndarray, phrase: GuitarPhrase, beat: float, active_evs: Sequence[GuitarNoteEvent]) -> None:
    x, y, w, h = HEADER_RECT
    bar_num = min(TOTAL_BARS, int(beat // BEATS_PER_BAR) + 1)
    beat_in_bar = (beat % BEATS_PER_BAR) + 1.0
    sec = (beat / BPM) * 60.0
    if not active_evs:
        callout = "Sustain / Space"
    else:
        parts = []
        for ev in active_evs[:2]:
            m = ev.sounding_midi(phrase.tuning)
            n = midi_to_note_name(m, prefer_flats=False, with_octave=True)
            s_lbl = midi_to_note_name(phrase.tuning[ev.string_idx])
            if ev.string_idx == 0 and s_lbl == "E":
                s_lbl = "e"
            tech = f" ({ev.technique.replace('_', ' ')})" if ev.technique else ""
            parts.append(f"{n} [Str {ev.string_idx + 1} {s_lbl}, f{ev.fret}]{tech}")
        callout = "  •  ".join(parts)

    status = f"BAR {bar_num:03d}/{TOTAL_BARS}  •  BEAT {beat_in_bar:.2f}  ({sec:05.1f}s)   |   {callout}"
    tw, _ = FONTS.measure_text(status, role="mono_bold", size=14)
    bw = min(w - 640, tw + 26)
    draw_pill_badge(
        canvas, (x + w - 16 - bw / 2.0, y + h - 22), status,
        fill_bgr=THEME.playhead_badge_fill, border_bgr=THEME.playhead_bgr,
        text_bgr=THEME.ink_black, role="mono_bold", font_size=14, pad_x=13, pad_y=4, border_thickness=2,
    )


def draw_compact_chord_card(canvas: np.ndarray, rect: Tuple[int, int, int, int], voicing: ChordVoicing, active: bool = False) -> None:
    x, y, w, h = rect
    border_col = THEME.playhead_bgr if active else THEME.border_light
    fill_col = (255, 250, 240) if active else THEME.card_bg
    draw_rounded_rect(canvas, (x, y, w, h), 12, fill_bgr=fill_col, border_bgr=border_col, thickness=4 if active else 2)
    FONTS.draw_text(canvas, voicing.name, (x + w / 2.0, y + 8), role="display", size=17, color_bgr=THEME.ink_black, anchor="tc")

    num_frets = 5
    grid_top = y + 48
    grid_h = h - 70
    grid_w = min(w - 58, int(grid_h * 1.15))
    gx0 = int(round(x + (w - grid_w) / 2.0 + 4))
    gx1 = gx0 + grid_w
    str_dx = grid_w / 5.0
    fret_dy = grid_h / float(num_frets)

    if voicing.base_fret > 1:
        FONTS.draw_text(canvas, f"{voicing.base_fret}fr", (gx0 - 10, grid_top + fret_dy * 0.5), role="mono_bold", size=13, color_bgr=THEME.ink_black, anchor="mr")

    for f_i in range(num_frets + 1):
        fy = int(round(grid_top + f_i * fret_dy))
        if f_i == 0 and voicing.base_fret == 1:
            cv2.line(canvas, (gx0 - 2, fy), (gx1 + 2, fy), THEME.ink_black, 5, cv2.LINE_AA)
        else:
            cv2.line(canvas, (gx0, fy), (gx1, fy), THEME.border_medium, 1, cv2.LINE_AA)

    for idx_low in range(6):
        sw = get_string_swatch(5 - idx_low)
        sx = int(round(gx0 + idx_low * str_dx))
        thick = max(1, int(round(3.0 - idx_low * 0.35)))
        cv2.line(canvas, (sx, grid_top), (sx, int(round(grid_top + grid_h))), sw.border_bgr, thick, cv2.LINE_AA)

    if voicing.barre is not None:
        b_fret, i_from, i_to = voicing.barre
        rel_f = b_fret - voicing.base_fret + 1
        if 1 <= rel_f <= num_frets:
            by = int(round(grid_top + (rel_f - 0.5) * fret_dy))
            cv2.line(canvas, (int(round(gx0 + i_from * str_dx)), by), (int(round(gx0 + i_to * str_dx)), by), (210, 215, 224), 12, cv2.LINE_AA)
            cv2.line(canvas, (int(round(gx0 + i_from * str_dx)), by), (int(round(gx0 + i_to * str_dx)), by), THEME.ink_dark, 2, cv2.LINE_AA)

    dot_r = max(8, min(11, int(min(str_dx, fret_dy) * 0.42)))
    for idx_low in range(6):
        s_idx = 5 - idx_low
        fret = voicing.frets_6_to_1[idx_low]
        sx = gx0 + idx_low * str_dx
        top_y = grid_top - 12
        if fret is None:
            FONTS.draw_text(canvas, "X", (sx, top_y), role="sans_bold", size=13, color_bgr=THEME.ink_muted, anchor="mc")
            continue
        midi = fret_to_midi(s_idx, fret, STANDARD_TUNING)
        sw = get_note_swatch(midi)
        nm = midi_to_note_name(midi)
        if fret == 0:
            rr = max(7, dot_r - 2)
            cv2.circle(canvas, (int(round(sx)), int(round(top_y))), rr, sw.fill_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(sx)), int(round(top_y))), rr, THEME.ink_black, 2, cv2.LINE_AA)
            FONTS.draw_text(canvas, nm, (sx, top_y), role="sans_bold", size=10, color_bgr=THEME.ink_black, anchor="mc")
        else:
            rel_f = fret - voicing.base_fret + 1
            if 1 <= rel_f <= num_frets:
                dy = grid_top + (rel_f - 0.5) * fret_dy
                cv2.circle(canvas, (int(round(sx)), int(round(dy))), dot_r, sw.fill_bgr, -1, cv2.LINE_AA)
                cv2.circle(canvas, (int(round(sx)), int(round(dy))), dot_r, THEME.ink_black, 2, cv2.LINE_AA)
                FONTS.draw_text(canvas, nm, (sx, dy), role="sans_bold", size=10, color_bgr=THEME.ink_black, anchor="mc")

    for idx_low, sn in enumerate(["E", "A", "D", "G", "B", "e"]):
        FONTS.draw_text(canvas, sn, (gx0 + idx_low * str_dx, grid_top + grid_h + 4), role="mono_bold", size=11, color_bgr=THEME.ink_muted, anchor="tc")


def get_page_chord_slots(progression: Sequence[Tuple[float, float, str, int]], b0: float, b1: float) -> List[Tuple[List[Tuple[float, float]], str]]:
    win_start = math.floor(b0 / 16.0) * 16.0
    win_end = min(TOTAL_BEATS, win_start + 16.0)
    overlapping = [s for s in progression if s[1] > win_start + 1e-4 and s[0] < win_end - 1e-4]
    if len(overlapping) < 2:
        mov_num = get_movement_info(b0)[0]
        overlapping = [s for s in progression if s[3] == mov_num]

    grouped: Dict[str, List[Tuple[float, float]]] = {}
    order: List[str] = []
    for s0, s1, ch, _ in overlapping:
        if ch not in grouped:
            grouped[ch] = []
            order.append(ch)
        grouped[ch].append((s0, s1))
        if len(order) >= 5:
            break
    return [(grouped[ch], ch) for ch in order]


def draw_bend_or_release_arrow(canvas: np.ndarray, x: float, y_note: float, y_top: float, tech: str) -> None:
    if tech == "bend_release":
        pts_up = np.array([
            [int(round(x + 12)), int(round(y_note))],
            [int(round(x + 22)), int(round((y_note + y_top) * 0.5))],
            [int(round(x + 28)), int(round(y_top + 6))],
        ], dtype=np.int32)
        cv2.polylines(canvas, [pts_up], False, THEME.ink_dark, 2, cv2.LINE_AA)
        pts_dn = np.array([
            [int(round(x + 28)), int(round(y_top + 6))],
            [int(round(x + 36)), int(round((y_note + y_top) * 0.5))],
            [int(round(x + 42)), int(round(y_note - 4))],
        ], dtype=np.int32)
        cv2.polylines(canvas, [pts_dn], False, THEME.ink_dark, 2, cv2.LINE_AA)
        tx, ty = int(round(x + 42)), int(round(y_note - 2))
        tri = np.array([[tx, ty], [tx - 5, ty - 8], [tx + 5, ty - 8]], dtype=np.int32)
        cv2.fillPoly(canvas, [tri], THEME.ink_dark, cv2.LINE_AA)
        FONTS.draw_text(canvas, "full+rel", (int(round(x + 30)), int(round(y_top - 2))), role="sans_bold", size=12, color_bgr=THEME.ink_dark, anchor="bc")
    else:
        lbl = "1/2" if tech == "bend_half" else ("1.5" if tech == "bend_1_5" else "full")
        draw_bend_arrow(canvas, x, y_note, y_top, label=lbl, color_bgr=THEME.ink_dark)


def render_sheet_and_tab_layer(
    canvas: np.ndarray,
    rect: Tuple[int, int, int, int],
    phrase: GuitarPhrase,
    beat_start: float,
    beat_end: float,
    draw_notes: bool = True,
) -> Tuple[bool, float, float, float, float, float, float, float]:
    x, y, w, h = rect
    total_beats = max(1.0, beat_end - beat_start)
    draw_rounded_rect(canvas, (x, y, w, h), 12, fill_bgr=THEME.bg_white, border_bgr=THEME.border_light, thickness=2)

    header_w = 176
    lead_in_px = 34
    tail_pad_px = 32
    x_clef_area = x + 16
    x_bar_start = x + header_w
    x_music_start = x_bar_start + lead_in_px
    x_music_end = x + w - 24 - tail_pad_px
    usable_w = max(200.0, x_music_end - x_music_start)
    x_end_bar = x + w - 22

    def beat_to_x(b: float) -> float:
        return x_music_start + ((b - beat_start) / total_beats) * usable_w

    ruler_h = 28
    staff_sp = 15.5
    y_f5 = y + 102.0
    y_e4 = y_f5 + 4.0 * staff_sp
    tab_sp = 25.0
    y_tab_top = y + 230.0
    y_tab_bottom = y_tab_top + 5.0 * tab_sp

    vis_events = [ev for ev in phrase.events if beat_start - 1e-4 <= ev.start_beat < beat_end - 1e-4]
    vis_events.sort(key=lambda e: (e.start_beat, -e.string_idx))
    raw_steps = [midi_to_treble_staff_position(e.sounding_midi(phrase.tuning), phrase.key_sig, False)[0] for e in vis_events]
    use_8va = bool(raw_steps and max(raw_steps) >= 15)
    octave_shift = 7 if use_8va else 0

    def step_to_y(step: int) -> float:
        return y_e4 - (step - 2) * (staff_sp * 0.5)

    def string_to_y(s_idx: int) -> float:
        return y_tab_top + s_idx * tab_sp

    b = math.floor(beat_start)
    while b <= beat_end + 1e-4:
        bx = int(round(beat_to_x(b)))
        is_bar = abs(b % BEATS_PER_BAR) < 1e-4 or abs((b % BEATS_PER_BAR) - BEATS_PER_BAR) < 1e-4
        if is_bar:
            bar_idx = int(round(b / BEATS_PER_BAR)) + 1
            if b < beat_end - 1e-4:
                FONTS.draw_text(canvas, f"M{bar_idx}", (bx, y + 15), role="sans_bold", size=14, color_bgr=THEME.ink_black, anchor="mc")
            if beat_start + 1e-4 < b < beat_end - 1e-4:
                cv2.line(canvas, (bx, int(round(y_f5))), (bx, int(round(y_e4))), THEME.bar_line, 2, cv2.LINE_AA)
                cv2.line(canvas, (bx, int(round(y_tab_top))), (bx, int(round(y_tab_bottom))), THEME.bar_line, 2, cv2.LINE_AA)
        else:
            beat_num = int(round(b % BEATS_PER_BAR)) + 1
            FONTS.draw_text(canvas, str(beat_num), (bx, y + 15), role="mono", size=12, color_bgr=THEME.ink_faint, anchor="mc")
            cv2.line(canvas, (bx, int(round(y_f5 - 10))), (bx, int(round(y_tab_bottom + 12))), THEME.beat_grid, 1, cv2.LINE_AA)
        b += 1.0

    for i in range(5):
        sy = int(round(y_f5 + i * staff_sp))
        cv2.line(canvas, (x_clef_area, sy), (x_end_bar, sy), THEME.staff_line, 2, cv2.LINE_AA)

    cv2.line(canvas, (x_clef_area, int(round(y_f5))), (x_clef_area, int(round(y_tab_bottom))), THEME.bar_line, 3, cv2.LINE_AA)
    cv2.line(canvas, (x_bar_start, int(round(y_f5))), (x_bar_start, int(round(y_e4))), THEME.bar_line, 2, cv2.LINE_AA)
    cv2.line(canvas, (x_bar_start, int(round(y_tab_top))), (x_bar_start, int(round(y_tab_bottom))), THEME.bar_line, 2, cv2.LINE_AA)
    cv2.line(canvas, (x_end_bar - 5, int(round(y_f5))), (x_end_bar - 5, int(round(y_e4))), THEME.bar_line, 2, cv2.LINE_AA)
    cv2.line(canvas, (x_end_bar, int(round(y_f5))), (x_end_bar, int(round(y_e4))), THEME.bar_line, 4, cv2.LINE_AA)
    cv2.line(canvas, (x_end_bar - 5, int(round(y_tab_top))), (x_end_bar - 5, int(round(y_tab_bottom))), THEME.bar_line, 2, cv2.LINE_AA)
    cv2.line(canvas, (x_end_bar, int(round(y_tab_top))), (x_end_bar, int(round(y_tab_bottom))), THEME.bar_line, 4, cv2.LINE_AA)

    draw_treble_clef(canvas, x_clef_area + 30, y_e4, staff_sp, color_bgr=THEME.ink_black, show_8vb=True)

    ks_count = KEY_SIGNATURES.get(phrase.key_sig, 0)
    ks_x = x_clef_area + 64
    if ks_count > 0:
        for k_i in range(ks_count):
            draw_accidental(canvas, "#", ks_x + k_i * 11, step_to_y(TREBLE_SHARP_STEPS[k_i]), staff_sp, THEME.ink_black)
        ks_x += ks_count * 11 + 6
    elif ks_count < 0:
        for k_i in range(-ks_count):
            draw_accidental(canvas, "b", ks_x + k_i * 11, step_to_y(TREBLE_FLAT_STEPS[k_i]), staff_sp, THEME.ink_black)
        ks_x += (-ks_count) * 11 + 6

    ts_x = max(ks_x + 10, x_bar_start - 30)
    FONTS.draw_text(canvas, str(phrase.time_sig[0]), (ts_x, y_f5 + staff_sp * 1.0), role="serif", size=24, color_bgr=THEME.ink_black, anchor="mc")
    FONTS.draw_text(canvas, str(phrase.time_sig[1]), (ts_x, y_f5 + staff_sp * 3.0), role="serif", size=24, color_bgr=THEME.ink_black, anchor="mc")

    FONTS.draw_text(canvas, "T", (x_clef_area + 22, y_tab_top + 1.1 * tab_sp), role="display", size=21, color_bgr=THEME.ink_black, anchor="mc")
    FONTS.draw_text(canvas, "A", (x_clef_area + 22, y_tab_top + 2.5 * tab_sp), role="display", size=21, color_bgr=THEME.ink_black, anchor="mc")
    FONTS.draw_text(canvas, "B", (x_clef_area + 22, y_tab_top + 3.9 * tab_sp), role="display", size=21, color_bgr=THEME.ink_black, anchor="mc")

    for s_idx in range(6):
        sy = int(round(string_to_y(s_idx)))
        sw = get_string_swatch(s_idx)
        rail_thick = max(2, int(round(1.5 + s_idx * 0.35)))
        cv2.line(canvas, (x_clef_area + 48, sy), (x_end_bar, sy), sw.border_bgr, rail_thick, cv2.LINE_AA)
        s_label = midi_to_note_name(phrase.tuning[s_idx])
        if s_idx == 0 and s_label == "E":
            s_label = "e"
        draw_pill_badge(
            canvas, (x_bar_start - 34, sy), f"{s_idx + 1} {s_label}",
            fill_bgr=sw.fill_bgr, border_bgr=sw.border_bgr, text_bgr=THEME.ink_black,
            role="mono_bold", font_size=13, pad_x=8, pad_y=3, min_width=48, radius=6,
        )

    if not draw_notes:
        return (use_8va, x_music_start, usable_w, y_f5, y_e4, y_tab_top, y_tab_bottom, staff_sp)

    if use_8va:
        bx0 = int(round(x_music_start - 10))
        bx1 = int(round(x_music_end + 10))
        by_8 = int(round(y + 58))
        FONTS.draw_text(canvas, "8va", (bx0 - 4, by_8), role="serif", size=16, color_bgr=THEME.ink_black, anchor="mr")
        for dx in range(bx0 + 6, bx1 - 6, 14):
            cv2.line(canvas, (dx, by_8), (min(bx1, dx + 8), by_8), THEME.ink_dark, 2, cv2.LINE_AA)
        cv2.line(canvas, (bx1, by_8), (bx1, by_8 + 10), THEME.ink_dark, 2, cv2.LINE_AA)

    groups: List[Tuple[float, List[GuitarNoteEvent]]] = []
    for ev in vis_events:
        if groups and abs(groups[-1][0] - ev.start_beat) < 1e-4:
            groups[-1][1].append(ev)
        else:
            groups.append((ev.start_beat, [ev]))

    last_chord_x = -999.0
    for b_pos, grp in groups:
        clabels = [e.chord_label for e in grp if e.chord_label]
        if clabels:
            gx = beat_to_x(b_pos)
            if gx - last_chord_x > 46:
                draw_pill_badge(
                    canvas, (gx, y + ruler_h + 13), clabels[0],
                    fill_bgr=(238, 244, 255), border_bgr=(110, 145, 210),
                    text_bgr=THEME.ink_black, role="sans_bold", font_size=14, pad_x=9, pad_y=3, radius=6,
                )
                last_chord_x = gx

    stem_infos = []
    for b_pos, grp in groups:
        gx = beat_to_x(b_pos)
        dur = min(e.duration_beats for e in grp)
        steps_accs = []
        for e in grp:
            st, acc = midi_to_treble_staff_position(e.sounding_midi(phrase.tuning), phrase.key_sig, False)
            steps_accs.append((st - octave_shift, acc))
        steps = [sa[0] for sa in steps_accs]
        stem_up = (sum(steps) / len(steps)) < 6.0
        min_step, max_step = min(steps), max(steps)
        rx = 0.66 * staff_sp
        stem_len = 3.0 * staff_sp
        if dur >= 3.99:
            stem_x, stem_tip_y = gx, step_to_y(max_step)
        elif stem_up:
            stem_x, stem_tip_y = gx + rx - 1.5, step_to_y(max_step) - stem_len
        else:
            stem_x, stem_tip_y = gx - rx + 1.5, step_to_y(min_step) + stem_len
        stem_infos.append({
            "beat": b_pos, "gx": gx, "grp": grp, "dur": dur,
            "steps_accs": steps_accs, "stem_up": stem_up,
            "stem_x": stem_x, "stem_tip_y": stem_tip_y,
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

    beamed_indices = set(i for run in beam_runs for i in run)

    for run in beam_runs:
        unified_up = sum(1 if stem_infos[i]["stem_up"] else -1 for i in run) >= 0
        for i in run:
            inf = stem_infos[i]
            inf["stem_up"] = unified_up
            rx = 0.66 * staff_sp
            if unified_up:
                inf["stem_x"] = inf["gx"] + rx - 1.5
                inf["stem_tip_y"] = step_to_y(inf["max_step"]) - 3.0 * staff_sp
            else:
                inf["stem_x"] = inf["gx"] - rx + 1.5
                inf["stem_tip_y"] = step_to_y(inf["min_step"]) + 3.0 * staff_sp

        target_y = min(stem_infos[i]["stem_tip_y"] for i in run) if unified_up else max(stem_infos[i]["stem_tip_y"] for i in run)
        for i in run:
            stem_infos[i]["stem_tip_y"] = target_y

        cv2.line(canvas, (int(round(stem_infos[run[0]]["stem_x"])), int(round(target_y))),
                 (int(round(stem_infos[run[-1]]["stem_x"])), int(round(target_y))), THEME.ink_black, 5, cv2.LINE_AA)
        if any(stem_infos[i]["dur"] <= 0.30 for i in run):
            y_b2 = target_y + (8 if unified_up else -8)
            for k in range(len(run) - 1):
                if stem_infos[run[k]]["dur"] <= 0.30 or stem_infos[run[k + 1]]["dur"] <= 0.30:
                    cv2.line(canvas, (int(round(stem_infos[run[k]]["stem_x"])), int(round(y_b2))),
                             (int(round(stem_infos[run[k + 1]]["stem_x"])), int(round(y_b2))), THEME.ink_black, 4, cv2.LINE_AA)

        y_tab_rhythm = y_tab_bottom + 32
        cv2.line(canvas, (int(round(stem_infos[run[0]]["gx"])), int(round(y_tab_rhythm))),
                 (int(round(stem_infos[run[-1]]["gx"])), int(round(y_tab_rhythm))), THEME.ink_black, 4, cv2.LINE_AA)
        if any(stem_infos[i]["dur"] <= 0.30 for i in run):
            cv2.line(canvas, (int(round(stem_infos[run[0]]["gx"])), int(round(y_tab_rhythm - 6))),
                     (int(round(stem_infos[run[-1]]["gx"])), int(round(y_tab_rhythm - 6))), THEME.ink_black, 3, cv2.LINE_AA)

    prev_xy: Dict[int, Tuple[float, float, GuitarNoteEvent, int]] = {}
    for idx, inf in enumerate(stem_infos):
        gx, grp, dur = inf["gx"], inf["grp"], inf["dur"]
        stem_up, stem_x, stem_tip_y = inf["stem_up"], inf["stem_x"], inf["stem_tip_y"]

        min_s, max_s = inf["min_step"], inf["max_step"]
        led_half = 0.96 * staff_sp
        if min_s <= 0:
            sc = 0
            while sc >= min_s:
                if sc % 2 == 0:
                    ly = int(round(step_to_y(sc)))
                    cv2.line(canvas, (int(round(gx - led_half)), ly), (int(round(gx + led_half)), ly), THEME.staff_line, 2, cv2.LINE_AA)
                sc -= 2
        if max_s >= 12:
            sc = 12
            while sc <= max_s:
                ly = int(round(step_to_y(sc)))
                cv2.line(canvas, (int(round(gx - led_half)), ly), (int(round(gx + led_half)), ly), THEME.staff_line, 2, cv2.LINE_AA)
                sc += 2

        if dur < 3.99:
            base_step = inf["min_step"] if stem_up else inf["max_step"]
            cv2.line(canvas, (int(round(stem_x)), int(round(step_to_y(base_step)))),
                     (int(round(stem_x)), int(round(stem_tip_y))), THEME.ink_black, 2, cv2.LINE_AA)
            if idx not in beamed_indices and dur <= 0.55:
                draw_eighth_flag(canvas, stem_x, stem_tip_y, stem_up, 2 if dur <= 0.30 else 1, staff_sp, THEME.ink_black)

        y_tab_r_top = y_tab_bottom + (19 if dur >= 1.99 else 13)
        y_tab_r_bot = y_tab_bottom + 32
        if dur < 3.99:
            cv2.line(canvas, (int(round(gx)), int(round(y_tab_r_top))), (int(round(gx)), int(round(y_tab_r_bot))), THEME.ink_dark, 2, cv2.LINE_AA)
            if idx not in beamed_indices and dur <= 0.55:
                draw_eighth_flag(canvas, gx, y_tab_r_bot, False, 2 if dur <= 0.30 else 1, 9.0, THEME.ink_dark)

        sorted_pairs = sorted(zip(grp, inf["steps_accs"]), key=lambda p: p[1][0])
        prev_step = None
        acc_off = 0
        for ev, (step, shown_acc) in sorted_pairs:
            midi = ev.sounding_midi(phrase.tuning)
            sw = get_note_swatch(midi)
            note_name = midi_to_note_name(midi, prefer_flats=False)

            nx = gx
            if prev_step is not None and abs(step - prev_step) == 1:
                nx = gx + 1.22 * 0.66 * staff_sp * (1 if stem_up else -1)
            prev_step = step
            ny = step_to_y(step)

            if shown_acc:
                draw_accidental(canvas, shown_acc, gx - 1.35 * staff_sp - acc_off * 11, ny, staff_sp, THEME.ink_black)
                acc_off += 1

            draw_notehead(
                canvas, nx, ny, staff_sp, fill_bgr=sw.fill_bgr, border_bgr=sw.border_bgr,
                duration_beats=ev.duration_beats, is_harmonic=(ev.technique == "harmonic"),
                is_muted=(ev.fret < 0), active=False, note_label=note_name,
            )

            if abs(ev.duration_beats - 1.5) < 0.05 or abs(ev.duration_beats - 0.75) < 0.05 or abs(ev.duration_beats - 3.0) < 0.05:
                dot_y = ny - (0.3 * staff_sp if step % 2 == 0 else 0.0)
                cv2.circle(canvas, (int(round(nx + 0.98 * staff_sp)), int(round(dot_y))), 3, THEME.ink_black, -1, cv2.LINE_AA)

            ty = string_to_y(ev.string_idx)
            fret_str = f"<{ev.fret}>" if ev.technique == "harmonic" else str(ev.fret)
            draw_pill_badge(
                canvas, (gx, ty), fret_str, fill_bgr=sw.fill_bgr, border_bgr=sw.border_bgr,
                text_bgr=THEME.ink_black, role="mono_bold", font_size=15, pad_x=8, pad_y=3,
                border_thickness=2, min_width=28, radius=7,
            )

            if ev.technique in ("bend_full", "bend_half", "bend_1_5", "bend_release"):
                draw_bend_or_release_arrow(canvas, gx + 2, ty, y_tab_top - 14, ev.technique)
            elif ev.technique == "vibrato":
                vx1 = min(x_end_bar - 10, beat_to_x(ev.start_beat + ev.duration_beats) - 8)
                draw_vibrato_wave(canvas, gx + 18, vx1, y_tab_top - 16, amplitude=3.5, period=10.0, color_bgr=THEME.ink_black)
            elif ev.technique in ("slide_up", "slide_down") and ev.target_fret is not None:
                dy = -8 if ev.technique == "slide_up" else 8
                cv2.line(canvas, (int(round(gx + 16)), int(round(ty - dy * 0.4))), (int(round(gx + 32)), int(round(ty + dy))), THEME.ink_black, 3, cv2.LINE_AA)
            elif ev.technique in ("hammer", "pull"):
                prev_info = prev_xy.get(ev.string_idx)
                if prev_info is not None:
                    px0, py0, _, prev_step_s = prev_info
                    lbl = "H" if ev.technique == "hammer" else "P"
                    draw_slur_arc(canvas, px0 + 8, py0 - 12, gx - 8, ty - 12, above=True, label=lbl, color_bgr=THEME.ink_black, thickness=2)
                    draw_slur_arc(canvas, px0 + 4, step_to_y(prev_step_s) - 14, nx - 4, ny - 14, above=True, label="", color_bgr=THEME.ink_dark, thickness=2)

            if ev.cue:
                FONTS.draw_text(canvas, ev.cue, (gx, y_tab_bottom + 46), role="sans_bold", size=13, color_bgr=THEME.ink_dark, anchor="tc")

            prev_xy[ev.string_idx] = (gx, ty, ev, step)

    return (use_8va, x_music_start, usable_w, y_f5, y_e4, y_tab_top, y_tab_bottom, staff_sp)


def draw_long_timeline_scrubber(canvas: np.ndarray, playhead_beat: float) -> None:
    x, y, w, h = SCRUB_RECT
    draw_rounded_rect(canvas, (x, y, w, h), 10, fill_bgr=THEME.panel_subtle, border_bgr=THEME.border_light, thickness=1)
    pad = 24
    bar_x0, bar_x1 = x + pad, x + w - pad
    bar_y = y + h // 2 + 7
    bar_w = bar_x1 - bar_x0

    cv2.line(canvas, (bar_x0, bar_y), (bar_x1, bar_y), THEME.border_medium, 6, cv2.LINE_AA)
    frac = max(0.0, min(1.0, playhead_beat / TOTAL_BEATS))
    px = int(round(bar_x0 + frac * bar_w))
    cv2.line(canvas, (bar_x0, bar_y), (px, bar_y), THEME.playhead_bgr, 6, cv2.LINE_AA)

    for _, m0, _, m_name, _, _ in MOVEMENTS:
        mx0 = int(round(bar_x0 + (m0 / TOTAL_BEATS) * bar_w))
        cv2.line(canvas, (mx0, bar_y - 8), (mx0, bar_y + 8), THEME.ink_dark, 2, cv2.LINE_AA)
        bar_num = int(m0 // BEATS_PER_BAR) + 1
        FONTS.draw_text(canvas, f"M{bar_num} {m_name}", (mx0 + 6, bar_y - 10), role="sans_bold", size=12, color_bgr=THEME.ink_dark, anchor="bl")

    cv2.circle(canvas, (px, bar_y), 10, THEME.playhead_badge_fill, -1, cv2.LINE_AA)
    cv2.circle(canvas, (px, bar_y), 10, THEME.playhead_bgr, 3, cv2.LINE_AA)


def draw_footer_legend(canvas: np.ndarray) -> None:
    draw_legend_strip(canvas, LEGEND_RECT)
    x, y, w, h = LEGEND_RECT
    FONTS.draw_text(
        canvas, "TECH:  ^ bend  |  / slide  |  ~~~ vibrato  |  H/P legato  |  <12> harmonic",
        (x + w - 20, y + h // 2), role="sans_semi", size=13, color_bgr=THEME.ink_dark, anchor="mr",
    )


def highlight_active_notes_on_sheet(
    canvas: np.ndarray, active_evs: Sequence[GuitarNoteEvent], phrase: GuitarPhrase,
    beat_start: float, x_music_start: float, usable_w: float, use_8va: bool,
    y_e4: float, y_tab_top: float, staff_sp: float,
) -> None:
    if not active_evs:
        return
    octave_shift = 7 if use_8va else 0
    rx = int(round(0.66 * staff_sp + 5))
    ry = int(round(0.46 * staff_sp + 5))
    for ev in active_evs:
        gx = x_music_start + ((ev.start_beat - beat_start) / BEATS_PER_PAGE) * usable_w
        st, _ = midi_to_treble_staff_position(ev.sounding_midi(phrase.tuning), phrase.key_sig, False)
        ny = y_e4 - ((st - octave_shift) - 2) * (staff_sp * 0.5)
        cv2.ellipse(canvas, (int(round(gx)), int(round(ny))), (rx, ry), -20.0, 0, 360, THEME.playhead_bgr, 3, cv2.LINE_AA)
        ty = y_tab_top + ev.string_idx * 25.0
        draw_rounded_rect(canvas, (int(round(gx - 20)), int(round(ty - 15)), 40, 30), 8, fill_bgr=None, border_bgr=THEME.playhead_bgr, thickness=3)


def render_video(phrase: GuitarPhrase, progression: Sequence[Tuple[float, float, str, int]], wav_path: str, out_mp4: str) -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found in PATH. Please install ffmpeg (e.g., `brew install ffmpeg`).")

    total_frames = int(round(VIDEO_SEC * FPS))
    total_pages = int(TOTAL_BEATS // BEATS_PER_PAGE)

    with tempfile.NamedTemporaryFile(suffix=".log", delete=False) as logf:
        ffmpeg_log = logf.name

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS),
        "-i", "-",
        "-i", wav_path,
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "256k",
        "-movflags", "+faststart",
        "-shortest",
        out_mp4,
    ]

    log_fh = open(ffmpeg_log, "wb")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log_fh)
    assert proc.stdin is not None

    sx, sy, sw, sh = SHEET_RECT
    fx, fy, fw, fh = FRET_RECT
    cx_r, cy_r, cw_r, ch_r = CHORD_RECT
    band_col = np.array(THEME.playhead_band_bgr, dtype=np.float32)

    t_start = time.time()
    frame_idx = 0
    try:
        for page_idx in range(total_pages):
            b0 = page_idx * BEATS_PER_PAGE
            b1 = b0 + BEATS_PER_PAGE
            mov_info = get_movement_info(b0)
            _, _, _, _, _, scale_name = mov_info
            intervals, degs = SCALES[scale_name]
            target_pcs = [(11 + iv) % 12 for iv in intervals]
            scale_positions = find_fretboard_positions(target_pcs, phrase.tuning, 0, 22)
            scale_deg_map = {(11 + iv) % 12: deg for iv, deg in zip(intervals, degs)}
            page_events = [e for e in phrase.events if b0 - 1e-4 <= e.start_beat < b1 - 1e-4]
            chord_slots = get_page_chord_slots(progression, b0, b1)

            page_base = np.full((HEIGHT, WIDTH, 3), THEME.bg_white, dtype=np.uint8)
            draw_header_static(page_base, phrase, mov_info)
            draw_footer_legend(page_base)

            tmp_grid = np.full((sh, sw, 3), THEME.bg_white, dtype=np.uint8)
            render_sheet_and_tab_layer(tmp_grid, (0, 0, sw, sh), phrase, b0, b1, draw_notes=False)
            tmp_notes = np.full((sh, sw, 3), THEME.bg_white, dtype=np.uint8)
            use_8va, x_ms, usable_w, y_f5, y_e4, y_tab_top, y_tab_bot, staff_sp = render_sheet_and_tab_layer(
                tmp_notes, (0, 0, sw, sh), phrase, b0, b1, draw_notes=True
            )
            fg_mask = np.any(tmp_notes != tmp_grid, axis=2)
            page_base[sy:sy + sh, sx:sx + sw] = tmp_notes

            state_cache: Dict[Tuple, Tuple[np.ndarray, np.ndarray]] = {}
            page_end_sec = VIDEO_SEC if page_idx == total_pages - 1 else (b1 * BEAT_SEC)

            while frame_idx < total_frames:
                t_sec = frame_idx / float(FPS)
                if t_sec >= page_end_sec - 1e-6 and page_idx < total_pages - 1:
                    break

                beat = min(TOTAL_BEATS - 1e-4, t_sec / BEAT_SEC)
                act_evs = active_events_at_beat(page_events, beat) if t_sec < TOTAL_SEC else []

                act_chord = ""
                for s0, s1, ch, _ in progression:
                    if s0 - 1e-4 <= beat < s1 - 1e-4:
                        act_chord = ch
                        break

                state_key = (act_chord, tuple(id(e) for e in act_evs))
                if state_key not in state_cache:
                    chord_crop = np.full((ch_r, cw_r, 3), THEME.bg_white, dtype=np.uint8)
                    n_c = max(1, len(chord_slots))
                    gap_c = 14
                    card_w = (cw_r - gap_c * (n_c - 1)) // n_c
                    for ci, (ranges, ch_key) in enumerate(chord_slots):
                        voic = CHORD_LIBRARY.get(ch_key)
                        if voic is None:
                            continue
                        is_act_ch = any(r0 - 1e-4 <= beat < r1 - 1e-4 for r0, r1 in ranges)
                        draw_compact_chord_card(chord_crop, (ci * (card_w + gap_c), 0, card_w, ch_r), voic, active=is_act_ch)

                    fret_crop = np.full((fh, fw, 3), THEME.bg_white, dtype=np.uint8)
                    fb_title = f"FRETBOARD POSITION MAP (0–22)  •  B {scale_name} Context + Active Note"
                    draw_fretboard_visualizer(
                        fret_crop, (0, 0, fw, fh),
                        tuning=phrase.tuning, fret_min=0, fret_max=22,
                        active_events=act_evs, context_events=page_events,
                        scale_positions=scale_positions, scale_degree_map=scale_deg_map,
                        title=fb_title, show_note_names=True, prefer_flats=False,
                    )
                    state_cache[state_key] = (chord_crop, fret_crop)

                chord_crop, fret_crop = state_cache[state_key]
                frame = page_base.copy()
                frame[cy_r:cy_r + ch_r, cx_r:cx_r + cw_r] = chord_crop
                frame[fy:fy + fh, fx:fx + fw] = fret_crop

                if t_sec < TOTAL_SEC:
                    px_abs = int(round(sx + x_ms + ((beat - b0) / BEATS_PER_PAGE) * usable_w))
                    px_rel = px_abs - sx
                    top_cur = sy + 42
                    bot_cur = int(round(sy + y_tab_bot + 38))
                    rx0 = max(2, px_rel - 19)
                    rx1 = min(sw - 2, px_rel + 20)

                    roi = frame[top_cur:bot_cur, sx + rx0:sx + rx1]
                    white_mask = np.all(roi >= 245, axis=2)
                    roi[white_mask] = (roi[white_mask].astype(np.float32) * 0.42 + band_col * 0.58).astype(np.uint8)

                    cv2.line(frame, (px_abs, top_cur), (px_abs, bot_cur), THEME.playhead_bgr, 3, cv2.LINE_AA)
                    tri_t = np.array([[px_abs, top_cur + 9], [px_abs - 8, top_cur - 3], [px_abs + 8, top_cur - 3]], dtype=np.int32)
                    tri_b = np.array([[px_abs, bot_cur - 9], [px_abs - 8, bot_cur + 3], [px_abs + 8, bot_cur + 3]], dtype=np.int32)
                    cv2.fillPoly(frame, [tri_t], THEME.playhead_bgr, cv2.LINE_AA)
                    cv2.fillPoly(frame, [tri_b], THEME.playhead_bgr, cv2.LINE_AA)

                    y_off0, y_off1 = top_cur - sy, bot_cur - sy
                    strip_fg = fg_mask[y_off0:y_off1, rx0:rx1]
                    frame[top_cur:bot_cur, sx + rx0:sx + rx1][strip_fg] = tmp_notes[y_off0:y_off1, rx0:rx1][strip_fg]

                    highlight_active_notes_on_sheet(
                        frame, act_evs, phrase, b0, sx + x_ms, usable_w,
                        use_8va, sy + y_e4, sy + y_tab_top, staff_sp,
                    )

                draw_header_live_pill(frame, phrase, min(beat, TOTAL_BEATS), act_evs)
                draw_long_timeline_scrubber(frame, min(beat, TOTAL_BEATS))

                proc.stdin.write(frame.tobytes())
                frame_idx += 1

            if (page_idx + 1) % 10 == 0 or page_idx == total_pages - 1:
                print(f"Rendered page {page_idx + 1:02d}/{total_pages} ({frame_idx}/{total_frames} frames) in {time.time() - t_start:.1f}s")

        proc.stdin.close()
        ret = proc.wait()
        log_fh.close()
        if ret != 0:
            with open(ffmpeg_log, "r", errors="ignore") as lf:
                err_txt = lf.read()[-2000:]
            raise RuntimeError(f"ffmpeg failed (code {ret}):\n{err_txt}")
    finally:
        if os.path.exists(ffmpeg_log):
            os.remove(ffmpeg_log)

    print(f"Video complete: {out_mp4} ({os.path.getsize(out_mp4) / (1024 * 1024):.1f} MB)")


# =============================================================================
# 8. MAIN ENTRYPOINT
# =============================================================================

def main() -> None:
    t0 = time.time()
    progression = build_progression()
    phrase = build_gilmour_solo()
    print(f"Solo ready: {len(phrase.events)} notes | {TOTAL_BARS} bars @ {int(BPM)} BPM ({VIDEO_SEC / 60.0:.2f} min)")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wf:
        wav_path = wf.name

    try:
        render_master_audio_wav(phrase, progression, wav_path)
        render_video(phrase, progression, wav_path, OUT_MP4)
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)

    print(f"All done in {time.time() - t0:.1f}s -> {OUT_MP4}")


if __name__ == "__main__":
    main()

