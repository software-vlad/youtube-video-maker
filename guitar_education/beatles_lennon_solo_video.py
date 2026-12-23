#!/usr/bin/env python3
"""
beatles_lennon_solo_video.py
----------------------------
Complete standalone Python generator for a 6-minute (150-bar @ 100 BPM = 360s)
John Lennon / Beatles-style guitar solo & backing track play-along MP4 video
using the daylight-theme `guitar_viz` OpenCV component library.

Requirements:
  pip install numpy scipy opencv-python pillow
  ffmpeg on PATH

Usage:
  python beatles_lennon_solo_video.py          # Full 6:00 (360s) 1080p MP4
  python beatles_lennon_solo_video.py 15       # Optional: 15-second preview MP4
"""

from __future__ import annotations

import colorsys
import math
import os
import subprocess
import sys
import tempfile
import wave
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.signal import butter, sosfilt

try:
    from PIL import Image, ImageDraw, ImageFont
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


# ============================================================================
# 1. MUSIC THEORY & COLOR SYSTEMS (12-Note Wheel + 6-String Colors)
# ============================================================================

NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

STANDARD_TUNING = [64, 59, 55, 50, 45, 40]  # 1e, 2B, 3G, 4D, 5A, 6E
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
    "F": -1, "Dm": -1,
    "Bb": -2, "Gm": -2,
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
    fret_max: int = 17,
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
    "Major Pentatonic": ([0, 2, 4, 7, 9], ["R", "2", "3", "5", "6"]),
    "Minor Pentatonic": ([0, 3, 5, 7, 10], ["R", "b3", "4", "5", "b7"]),
    "Blues Scale": ([0, 3, 5, 6, 7, 10], ["R", "b3", "4", "b5", "5", "b7"]),
    "Major Scale": ([0, 2, 4, 5, 7, 9, 11], ["R", "2", "3", "4", "5", "6", "7"]),
    "Mixolydian": ([0, 2, 4, 5, 7, 9, 10], ["R", "2", "3", "4", "5", "6", "b7"]),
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
    "A": ChordVoicing("A Major", [None, 0, 2, 2, 2, 0], [0, 0, 1, 2, 3, 0], 9, "R - 3 - 5", 1),
    "A5": ChordVoicing("A5 Power", [None, 0, 2, 2, None, None], [0, 0, 1, 3, 0, 0], 9, "R - 5", 1),
    "Am": ChordVoicing("A Minor", [None, 0, 2, 2, 1, 0], [0, 0, 2, 3, 1, 0], 9, "R - b3 - 5", 1),
    "F#m": ChordVoicing("F# Minor", [2, 4, 4, 2, 2, 2], [1, 3, 4, 1, 1, 1], 6, "R - b3 - 5", 2, (2, 0, 5)),
    "D": ChordVoicing("D Major", [None, None, 0, 2, 3, 2], [0, 0, 0, 1, 3, 2], 2, "R - 3 - 5", 1),
    "Dm7": ChordVoicing("D Minor 7", [None, None, 0, 2, 1, 1], [0, 0, 0, 2, 1, 1], 2, "R - b3 - 5 - b7", 1, (1, 4, 5)),
    "E": ChordVoicing("E Major", [0, 2, 2, 1, 0, 0], [0, 2, 3, 1, 0, 0], 4, "R - 3 - 5", 1),
    "E7": ChordVoicing("E Dominant 7", [0, 2, 0, 1, 0, 0], [0, 2, 0, 1, 0, 0], 4, "R - 3 - 5 - b7", 1),
    "G": ChordVoicing("G Major", [3, 2, 0, 0, 3, 3], [2, 1, 0, 0, 3, 4], 7, "R - 3 - 5", 1),
    "F": ChordVoicing("F Major", [1, 3, 3, 2, 1, 1], [1, 3, 4, 2, 1, 1], 5, "R - 3 - 5", 1, (1, 0, 5)),
    "C": ChordVoicing("C Major", [None, 3, 2, 0, 1, 0], [0, 3, 2, 0, 1, 0], 0, "R - 3 - 5", 1),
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
    tempo_bpm: int = 100
    time_sig: Tuple[int, int] = (4, 4)
    key_sig: str = "A"
    prefer_flats: Optional[bool] = False
    tuning: List[int] = field(default_factory=lambda: list(STANDARD_TUNING))
    tuning_name: str = "Standard (EADGBE)"
    events: List[GuitarNoteEvent] = field(default_factory=list)

    @property
    def beats_per_bar(self) -> float:
        return self.time_sig[0] * (4.0 / self.time_sig[1])

    @property
    def total_beats(self) -> float:
        if not self.events:
            return self.beats_per_bar
        end = max(e.start_beat + e.duration_beats for e in self.events)
        bpb = self.beats_per_bar
        bars = max(1, int(math.ceil((end - 1e-6) / bpb)))
        return bars * bpb


# ============================================================================
# 2. DAYLIGHT THEME, FONTS & DRAWING PRIMITIVES
# ============================================================================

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

SYSTEM_FONT_CANDIDATES = {
    "display": [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ],
    "sans": [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ],
    "sans_semi": [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ],
    "sans_bold": [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ],
    "mono": [
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ],
    "mono_bold": [
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "C:/Windows/Fonts/consolab.ttf",
    ],
    "serif": [
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "C:/Windows/Fonts/timesbd.ttf",
    ],
}


class FastFontManager:
    def __init__(self):
        self._resolved: Dict[str, Optional[str]] = {}
        self._pil_cache: Dict[Tuple[str, int], object] = {}

    def resolve(self, role: str) -> Optional[str]:
        if role in self._resolved:
            return self._resolved[role]
        for cand in SYSTEM_FONT_CANDIDATES.get(role, SYSTEM_FONT_CANDIDATES["sans"]):
            if os.path.isfile(cand):
                self._resolved[role] = cand
                return cand
        self._resolved[role] = None
        return None

    def get_pil_font(self, role: str, size: int):
        if not HAS_PIL:
            return None
        key = (role, int(size))
        if key not in self._pil_cache:
            p = self.resolve(role)
            self._pil_cache[key] = ImageFont.truetype(p, int(size)) if p else ImageFont.load_default()
        return self._pil_cache[key]

    def measure_text(self, text: str, role: str = "sans", size: int = 20) -> Tuple[int, int]:
        if not text:
            return (0, 0)
        if HAS_PIL:
            font = self.get_pil_font(role, size)
            dummy = Image.new("L", (8, 8))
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
            tw, th = max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
            v_char, h_char = anchor[0], anchor[1]
            ox = x if h_char == "l" else (x - tw / 2.0 if h_char == "c" else x - tw)
            oy = y if v_char == "t" else (y - th / 2.0 if v_char == "m" else y - th)
            pad = 4
            ix0, iy0 = int(np.floor(ox)) - pad, int(np.floor(oy)) - pad
            ix1, iy1 = ix0 + tw + 2 * pad, iy0 + th + 2 * pad
            H, W = canvas.shape[:2]
            cx0, cy0, cx1, cy1 = max(0, ix0), max(0, iy0), min(W, ix1), min(H, iy1)
            if cx1 <= cx0 or cy1 <= cy0:
                return (ix0, iy0, ix1, iy1)
            mask_img = Image.new("L", (ix1 - ix0, iy1 - iy0), 0)
            ImageDraw.Draw(mask_img).text(
                (pad - bbox[0] + (ox - int(np.floor(ox))), pad - bbox[1] + (oy - int(np.floor(oy)))),
                text, font=font, fill=255,
            )
            alpha = np.array(mask_img, dtype=np.float32) / 255.0
            sub_a = alpha[(cy0 - iy0):(cy1 - iy0), (cx0 - ix0):(cx1 - ix0)][..., None]
            roi = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
            col = np.array(color_bgr, dtype=np.float32).reshape(1, 1, 3)
            canvas[cy0:cy1, cx0:cx1] = np.clip(roi * (1.0 - sub_a) + col * sub_a, 0, 255).astype(np.uint8)
            return (int(round(ox)), int(round(oy)), int(round(ox + tw)), int(round(oy + th)))

        scale = size / 24.0
        thick = max(1, int(round(scale * 1.6)))
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
        ox = x if anchor[1] == "l" else (x - tw / 2.0 if anchor[1] == "c" else x - tw)
        oy = y + th if anchor[0] == "t" else (y + th / 2.0 if anchor[0] == "m" else y)
        cv2.putText(canvas, text, (int(round(ox)), int(round(oy))), cv2.FONT_HERSHEY_DUPLEX, scale, color_bgr, thick, cv2.LINE_AA)
        return (int(round(ox)), int(round(oy - th)), int(round(ox + tw)), int(round(oy)))


FONTS = FastFontManager()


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
            for deg in np.linspace(a0, a1, 12):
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
    draw_rounded_rect(canvas, (x, y, w, h), h // 2 if radius is None else radius, fill_bgr=fill_bgr, border_bgr=border_bgr, thickness=border_thickness)
    FONTS.draw_text(canvas, text, (center[0], center[1]), role=role, size=font_size, color_bgr=text_bgr, anchor="mc")
    return (x, y, w, h)


# ============================================================================
# 3. MUSIC VECTOR ENGRAVING SYMBOLS
# ============================================================================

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
        _eval_cubic_bezier((cx - 0.92 * s, y_g4 - 0.05 * s), (cx - 0.96 * s, y_b4 - 0.55 * s), (cx + 0.72 * s, y_d5 - 0.75 * s), (cx + 0.58 * s, y_f5 - 0.85 * s), 20),
        _eval_cubic_bezier((cx + 0.58 * s, y_f5 - 0.85 * s), (cx + 0.45 * s, y_f5 - 1.65 * s), (cx - 0.20 * s, y_f5 - 1.60 * s), (cx - 0.22 * s, y_f5 - 0.75 * s), 16),
        _eval_cubic_bezier((cx - 0.22 * s, y_f5 - 0.75 * s), (cx - 0.20 * s, y_d5 + 0.2 * s), (cx + 0.14 * s, y_g4 + 0.6 * s), (cx + 0.20 * s, staff_bottom_y + 1.15 * s), 22),
        _eval_cubic_bezier((cx + 0.20 * s, staff_bottom_y + 1.15 * s), (cx + 0.24 * s, staff_bottom_y + 1.80 * s), (cx - 0.58 * s, staff_bottom_y + 1.75 * s), (cx - 0.62 * s, staff_bottom_y + 1.25 * s), 14),
    ]
    for i, pts in enumerate(segs):
        cv2.polylines(canvas, [pts], False, color_bgr, max(2, int(round(s * (0.16 if i < 4 else 0.13)))), cv2.LINE_AA)
    cv2.circle(canvas, (int(round(cx - 0.56 * s)), int(round(staff_bottom_y + 1.22 * s))), max(3, int(round(s * 0.22))), color_bgr, -1, cv2.LINE_AA)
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
    canvas: np.ndarray, cx: float, cy: float, staff_sp: float,
    fill_bgr: Tuple[int, int, int], border_bgr: Tuple[int, int, int],
    duration_beats: float, is_harmonic: bool = False, is_muted: bool = False,
    active: bool = False, note_label: str = "",
) -> Tuple[float, float]:
    s = float(staff_sp)
    rx, ry = 0.68 * s, 0.48 * s
    ix, iy = int(round(cx)), int(round(cy))
    if active:
        cv2.ellipse(canvas, (ix, iy), (int(round(rx + 6)), int(round(ry + 6))), -20.0, 0, 360, THEME.playhead_bgr, 3, cv2.LINE_AA)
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
        cv2.ellipse(canvas, (ix, iy), (int(round(rx * 0.58)), int(round(ry * 0.44))), -20.0, 0, 360, THEME.bg_white, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (ix, iy), (int(round(rx)), int(round(ry))), -20.0, 0, 360, THEME.ink_black, 2, cv2.LINE_AA)
    else:
        cv2.ellipse(canvas, (ix, iy), (int(round(rx)), int(round(ry))), -20.0, 0, 360, fill_bgr, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (ix, iy), (int(round(rx)), int(round(ry))), -20.0, 0, 360, THEME.ink_black, 2, cv2.LINE_AA)
    if note_label and not is_hollow:
        FONTS.draw_text(canvas, note_label, (cx, cy), role="sans_bold", size=max(9, int(round(s * 0.54))), color_bgr=THEME.ink_black, anchor="mc")
    return (rx, ry)


def draw_eighth_flag(canvas: np.ndarray, stem_x: float, stem_tip_y: float, stem_up: bool, num_flags: int, staff_sp: float, color_bgr: Tuple[int, int, int] = THEME.ink_black) -> None:
    s = float(staff_sp)
    thick = max(2, int(round(s * 0.18)))
    for i in range(num_flags):
        y0 = stem_tip_y + i * 0.55 * s * (1 if stem_up else -1)
        if stem_up:
            pts = _eval_cubic_bezier((stem_x, y0), (stem_x + 0.55 * s, y0 + 0.55 * s), (stem_x + 0.88 * s, y0 + 1.05 * s), (stem_x + 0.42 * s, y0 + 1.65 * s), 14)
        else:
            pts = _eval_cubic_bezier((stem_x, y0), (stem_x + 0.55 * s, y0 - 0.55 * s), (stem_x + 0.88 * s, y0 - 1.05 * s), (stem_x + 0.42 * s, y0 - 1.65 * s), 14)
        cv2.polylines(canvas, [pts], False, color_bgr, thick, cv2.LINE_AA)


def draw_slur_arc(canvas: np.ndarray, x0: float, y0: float, x1: float, y1: float, above: bool = True, label: str = "", color_bgr: Tuple[int, int, int] = THEME.ink_dark, thickness: int = 2) -> None:
    dx = max(12.0, abs(x1 - x0))
    arch = min(24.0, max(10.0, dx * 0.24)) * (-1.0 if above else 1.0)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0 + arch
    pts = _eval_cubic_bezier((x0, y0), (x0 + (x1 - x0) * 0.28, y0 + arch), (x0 + (x1 - x0) * 0.72, y1 + arch), (x1, y1), 16)
    cv2.polylines(canvas, [pts], False, color_bgr, thickness, cv2.LINE_AA)
    if label:
        FONTS.draw_text(canvas, label, (cx, cy - 9 if above else cy + 10), role="sans_bold", size=13, color_bgr=color_bgr, anchor="mc")


def draw_vibrato_wave(canvas: np.ndarray, x0: float, x1: float, y: float, amplitude: float = 3.5, period: float = 10.0, color_bgr: Tuple[int, int, int] = THEME.ink_dark) -> None:
    if x1 <= x0 + 6:
        return
    xs = np.linspace(x0, x1, max(14, int((x1 - x0) / 2.0)))
    ys = y + amplitude * np.sin((xs - x0) * (2.0 * np.pi / period))
    cv2.polylines(canvas, [np.stack([np.round(xs), np.round(ys)], axis=1).astype(np.int32)], False, color_bgr, 2, cv2.LINE_AA)


def draw_bend_arrow(canvas: np.ndarray, x: float, y_note: float, y_top: float, label: str = "full", color_bgr: Tuple[int, int, int] = THEME.ink_dark) -> None:
    pts = _eval_cubic_bezier((x + 12, y_note), (x + 24, y_note), (x + 28, (y_note + y_top) * 0.5), (x + 28, y_top + 6), 16)
    cv2.polylines(canvas, [pts], False, color_bgr, 2, cv2.LINE_AA)
    tx, ty = int(round(x + 28)), int(round(y_top + 2))
    cv2.fillPoly(canvas, [np.array([[tx, ty], [tx - 5, ty + 9], [tx + 5, ty + 9]], dtype=np.int32)], color_bgr, cv2.LINE_AA)
    if label:
        FONTS.draw_text(canvas, label, (tx, ty - 3), role="sans_bold", size=12, color_bgr=color_bgr, anchor="bc")


# ============================================================================
# 4. UI COMPONENTS FOR 1920x1080 PLAYALONG VIDEO
# ============================================================================

def active_events_at_beat(events: Sequence[GuitarNoteEvent], playhead_beat: Optional[float]) -> List[GuitarNoteEvent]:
    if playhead_beat is None:
        return []
    return [ev for ev in events if ev.start_beat - 1e-4 <= playhead_beat < ev.start_beat + ev.duration_beats - 1e-4]


def draw_chord_diagram_card(
    canvas: np.ndarray, rect: Tuple[int, int, int, int], voicing: ChordVoicing,
    tuning: List[int] = STANDARD_TUNING, active: bool = False,
) -> None:
    x, y, w, h = rect
    draw_rounded_rect(canvas, (x, y, w, h), 12, fill_bgr=(255, 250, 240) if active else THEME.card_bg, border_bgr=THEME.playhead_bgr if active else THEME.border_light, thickness=4 if active else 2)
    FONTS.draw_text(canvas, voicing.name, (x + w / 2.0, y + 10), role="display", size=18, color_bgr=THEME.ink_black, anchor="tc")
    grid_top = y + 54
    grid_h = max(65, h - 76)
    grid_w = min(w - 48, int(grid_h * 0.96))
    gx0 = int(round(x + (w - grid_w) / 2.0 + 4))
    gx1 = gx0 + grid_w
    str_dx, fret_dy = grid_w / 5.0, grid_h / 5.0
    if voicing.base_fret > 1:
        FONTS.draw_text(canvas, f"{voicing.base_fret}fr", (gx0 - 8, grid_top + fret_dy * 0.5), role="mono_bold", size=13, color_bgr=THEME.ink_black, anchor="mr")
    for f_i in range(6):
        fy = int(round(grid_top + f_i * fret_dy))
        cv2.line(canvas, (gx0 - (2 if f_i == 0 and voicing.base_fret == 1 else 0), fy), (gx1 + (2 if f_i == 0 and voicing.base_fret == 1 else 0), fy), THEME.ink_black if f_i == 0 and voicing.base_fret == 1 else THEME.border_medium, 5 if f_i == 0 and voicing.base_fret == 1 else 1, cv2.LINE_AA)
    for idx_low in range(6):
        sw = get_string_swatch(5 - idx_low)
        sx = int(round(gx0 + idx_low * str_dx))
        cv2.line(canvas, (sx, grid_top), (sx, grid_top + int(round(grid_h))), sw.border_bgr, max(1, int(round(3.0 - idx_low * 0.35))), cv2.LINE_AA)
    if voicing.barre is not None:
        bf, i0, i1 = voicing.barre
        rf = bf - voicing.base_fret + 1
        if 1 <= rf <= 5:
            by = int(round(grid_top + (rf - 0.5) * fret_dy))
            cv2.line(canvas, (int(round(gx0 + i0 * str_dx)), by), (int(round(gx0 + i1 * str_dx)), by), (210, 215, 224), 12, cv2.LINE_AA)
    dot_r = max(7, min(11, int(min(str_dx, fret_dy) * 0.36)))
    for idx_low in range(6):
        s_idx = 5 - idx_low
        fret = voicing.frets_6_to_1[idx_low]
        sx = gx0 + idx_low * str_dx
        top_y = grid_top - 13
        if fret is None:
            FONTS.draw_text(canvas, "X", (sx, top_y), role="sans_bold", size=13, color_bgr=THEME.ink_muted, anchor="mc")
            continue
        m = fret_to_midi(s_idx, fret, tuning)
        nsw = get_note_swatch(m)
        lbl = midi_to_note_name(m)
        if fret == 0:
            cv2.circle(canvas, (int(round(sx)), int(round(top_y))), max(6, dot_r - 2), nsw.fill_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(sx)), int(round(top_y))), max(6, dot_r - 2), THEME.ink_black, 2, cv2.LINE_AA)
            FONTS.draw_text(canvas, lbl, (sx, top_y), role="sans_bold", size=9, color_bgr=THEME.ink_black, anchor="mc")
        else:
            rf = fret - voicing.base_fret + 1
            if 1 <= rf <= 5:
                dy = grid_top + (rf - 0.5) * fret_dy
                cv2.circle(canvas, (int(round(sx)), int(round(dy))), dot_r, nsw.fill_bgr, -1, cv2.LINE_AA)
                cv2.circle(canvas, (int(round(sx)), int(round(dy))), dot_r, THEME.ink_black, 2, cv2.LINE_AA)
                FONTS.draw_text(canvas, lbl, (sx, dy), role="sans_bold", size=10, color_bgr=THEME.ink_black, anchor="mc")


def draw_legend_strip(canvas: np.ndarray, rect: Tuple[int, int, int, int]) -> None:
    x, y, w, h = rect
    draw_rounded_rect(canvas, (x, y, w, h), 10, fill_bgr=THEME.panel_subtle, border_bgr=THEME.border_light, thickness=1)
    cy, cx = y + h // 2, x + 16
    FONTS.draw_text(canvas, "NOTES:", (cx, cy), role="sans_bold", size=13, color_bgr=THEME.ink_black, anchor="ml")
    cx += 66
    for sw in NOTE_COLOR_WHEEL:
        _, _, bw, _ = draw_pill_badge(canvas, (cx + 18, cy), sw.name, sw.fill_bgr, sw.border_bgr, THEME.ink_black, "sans_bold", 12, 6, 3, min_width=34, radius=6)
        cx += bw + 5
    cx += 14
    cv2.line(canvas, (cx, y + 6), (cx, y + h - 6), THEME.border_medium, 2)
    cx += 14
    FONTS.draw_text(canvas, "STRINGS:", (cx, cy), role="sans_bold", size=13, color_bgr=THEME.ink_black, anchor="ml")
    cx += 76
    for idx, sw in enumerate(STRING_COLORS):
        _, _, bw, _ = draw_pill_badge(canvas, (cx + 24, cy), TUNING_LABELS_STD[idx], sw.fill_bgr, sw.border_bgr, THEME.ink_black, "sans_bold", 12, 7, 3, min_width=44, radius=6)
        cx += bw + 6


# ============================================================================
# 5. FAST CACHED PLAYTHROUGH RENDERER (SHEET MUSIC ABOVE TAB + FRETBOARD)
# ============================================================================

class PlaythroughVideoRenderer:
    """
    Renders 1920x1080 Full HD daylight-theme playthrough frames.
    Caches the heavy engraving per (page_idx, active_note_signature) so
    rendering 8,640 frames (6 minutes @ 24 fps) completes rapidly.
    """

    def __init__(
        self,
        phrase: GuitarPhrase,
        chord_schedule: List[Tuple[float, float, str]],
        section_map: List[Tuple[float, float, str, int, str]],
        width: int = 1920,
        height: int = 1080,
        window_beats: float = 8.0,
    ):
        self.phrase = phrase
        self.chord_schedule = chord_schedule
        self.section_map = section_map
        self.width = width
        self.height = height
        self.window_beats = window_beats

        # Exact 1920x1080 vertical layout (18 + 88 + 10 + 170 + 10 + 428 + 10 + 220 + 10 + 42 + 10 + 46 + 18 = 1080)
        self.margin = 18
        self.inner_w = width - 2 * self.margin
        self.header_rect = (self.margin, 18, self.inner_w, 88)
        self.chord_rect = (self.margin, 116, self.inner_w, 170)
        self.sheet_tab_rect = (self.margin, 296, self.inner_w, 428)
        self.fretboard_rect = (self.margin, 734, self.inner_w, 220)
        self.scrubber_rect = (self.margin, 964, self.inner_w, 42)
        self.legend_rect = (self.margin, 1016, self.inner_w, 46)

        sx, sy, sw, _ = self.sheet_tab_rect
        self.st_ruler_h = 28
        self.st_x_music_start = sx + 170 + 30
        self.st_x_music_end = sx + sw - 22 - 26
        self.st_usable_w = max(200.0, self.st_x_music_end - self.st_x_music_start)
        self.st_y_f5 = sy + self.st_ruler_h + 102
        self.st_staff_sp = 15.0
        self.st_y_e4 = self.st_y_f5 + 4.0 * self.st_staff_sp
        self.st_tab_sp = 22.5
        self.st_y_tab_top = self.st_y_e4 + 84
        self.st_y_tab_bottom = self.st_y_tab_top + 5.0 * self.st_tab_sp

        self._cache: Dict[Tuple[int, Tuple[int, ...]], np.ndarray] = {}
        self._cached_page_idx: int = -1

    def _section_at_beat(self, beat: float) -> Tuple[str, int, str]:
        for b0, b1, title, root_pc, scale_name in self.section_map:
            if b0 - 1e-4 <= beat < b1 - 1e-4:
                return title, root_pc, scale_name
        _, _, title, root_pc, scale_name = self.section_map[-1]
        return title, root_pc, scale_name

    def _window_chords(self, b0: float, b1: float) -> List[Tuple[float, float, str]]:
        out = [(c0, c1, cname) for c0, c1, cname in self.chord_schedule if c1 > b0 + 1e-4 and c0 < b1 - 1e-4]
        return out[:4] if out else [(b0, b1, "A")]

    def _render_base_state(self, page_idx: int, sample_beat: float) -> np.ndarray:
        b0 = page_idx * self.window_beats
        b1 = b0 + self.window_beats
        sec_title, root_pc, scale_name = self._section_at_beat(sample_beat)
        act_events = active_events_at_beat(self.phrase.events, sample_beat)

        canvas = np.full((self.height, self.width, 3), THEME.bg_white, dtype=np.uint8)

        hx, hy, hw, hh = self.header_rect
        draw_rounded_rect(canvas, self.header_rect, 12, fill_bgr=THEME.header_tint, border_bgr=THEME.border_light, thickness=2)
        FONTS.draw_text(canvas, self.phrase.title, (hx + 20, hy + 12), role="display", size=28, color_bgr=THEME.ink_black, anchor="tl")
        FONTS.draw_text(canvas, f"{sec_title}   •   {self.phrase.subtitle}", (hx + 20, hy + 50), role="sans", size=15, color_bgr=THEME.ink_muted, anchor="tl")

        meta_items = [
            (f"TEMPO {self.phrase.tempo_bpm} BPM", (222, 240, 255), (42, 120, 200)),
            (f"KEY {self.phrase.key_sig}", (252, 238, 194), (186, 134, 18)),
            (f"TIME {self.phrase.time_sig[0]}/{self.phrase.time_sig[1]}", (226, 250, 232), (38, 152, 76)),
        ]
        cur_rx = hx + hw - 18
        for txt, frgb, brgb in reversed(meta_items):
            tw, _ = FONTS.measure_text(txt, role="sans_bold", size=13)
            bw = tw + 20
            draw_pill_badge(canvas, (cur_rx - bw / 2.0, hy + 24), txt, (frgb[2], frgb[1], frgb[0]), (brgb[2], brgb[1], brgb[0]), THEME.ink_black, "sans_bold", 13, 10, 4)
            cur_rx -= bw + 8

        cx, cy, cw, ch = self.chord_rect
        win_chords = self._window_chords(b0, b1)
        n_c = len(win_chords)
        gap_c = 14
        card_w = (cw - gap_c * (n_c - 1)) // n_c
        for i, (c0, c1, cname) in enumerate(win_chords):
            voicing = CHORD_LIBRARY.get(cname, CHORD_LIBRARY["A"])
            is_act = (c0 - 1e-4 <= sample_beat < c1 - 1e-4)
            draw_chord_diagram_card(canvas, (cx + i * (card_w + gap_c), cy, card_w, ch), voicing, self.phrase.tuning, active=is_act)

        self._draw_sheet_and_tab(canvas, b0, b1, act_events)
        self._draw_fretboard(canvas, act_events, root_pc, scale_name)
        draw_rounded_rect(canvas, self.scrubber_rect, 10, fill_bgr=THEME.panel_subtle, border_bgr=THEME.border_light, thickness=1)
        draw_legend_strip(canvas, self.legend_rect)
        return canvas

    def _draw_sheet_and_tab(self, canvas: np.ndarray, b0: float, b1: float, act_events: List[GuitarNoteEvent]) -> None:
        x, y, w, h = self.sheet_tab_rect
        draw_rounded_rect(canvas, self.sheet_tab_rect, 12, fill_bgr=THEME.bg_white, border_bgr=THEME.border_light, thickness=2)

        x_clef = x + 14
        x_bar_start = x + 170
        x_end_bar = x + w - 20
        total_b = self.window_beats

        def beat_to_x(b: float) -> float:
            return self.st_x_music_start + ((b - b0) / total_b) * self.st_usable_w

        def step_to_y(step: int) -> float:
            return self.st_y_e4 - (step - 2) * (self.st_staff_sp * 0.5)

        def string_to_y(s_idx: int) -> float:
            return self.st_y_tab_top + s_idx * self.st_tab_sp

        bpb = self.phrase.beats_per_bar
        b = math.floor(b0)
        while b <= b1 + 1e-4:
            bx = int(round(beat_to_x(b)))
            is_bar = abs(b % bpb) < 1e-4 or abs((b % bpb) - bpb) < 1e-4
            if is_bar:
                bar_idx = int(round(b / bpb)) + 1
                if b < b1 - 1e-4:
                    FONTS.draw_text(canvas, f"M{bar_idx}", (bx, y + 15), role="sans_bold", size=14, color_bgr=THEME.ink_black, anchor="mc")
                if b0 + 1e-4 < b < b1 - 1e-4:
                    cv2.line(canvas, (bx, int(round(self.st_y_f5))), (bx, int(round(self.st_y_e4))), THEME.bar_line, 2, cv2.LINE_AA)
                    cv2.line(canvas, (bx, int(round(self.st_y_tab_top))), (bx, int(round(self.st_y_tab_bottom))), THEME.bar_line, 2, cv2.LINE_AA)
            else:
                FONTS.draw_text(canvas, str(int(round(b % bpb)) + 1), (bx, y + 15), role="mono", size=12, color_bgr=THEME.ink_faint, anchor="mc")
                cv2.line(canvas, (bx, int(round(self.st_y_f5 - 10))), (bx, int(round(self.st_y_tab_bottom + 10))), THEME.beat_grid, 1, cv2.LINE_AA)
            b += 1.0

        for i in range(5):
            sy = int(round(self.st_y_f5 + i * self.st_staff_sp))
            cv2.line(canvas, (x_clef, sy), (x_end_bar, sy), THEME.staff_line, 2, cv2.LINE_AA)

        cv2.line(canvas, (x_clef, int(round(self.st_y_f5))), (x_clef, int(round(self.st_y_tab_bottom))), THEME.bar_line, 3, cv2.LINE_AA)
        cv2.line(canvas, (x_bar_start, int(round(self.st_y_f5))), (x_bar_start, int(round(self.st_y_e4))), THEME.bar_line, 2, cv2.LINE_AA)
        cv2.line(canvas, (x_bar_start, int(round(self.st_y_tab_top))), (x_bar_start, int(round(self.st_y_tab_bottom))), THEME.bar_line, 2, cv2.LINE_AA)
        cv2.line(canvas, (x_end_bar, int(round(self.st_y_f5))), (x_end_bar, int(round(self.st_y_e4))), THEME.bar_line, 3, cv2.LINE_AA)
        cv2.line(canvas, (x_end_bar, int(round(self.st_y_tab_top))), (x_end_bar, int(round(self.st_y_tab_bottom))), THEME.bar_line, 3, cv2.LINE_AA)

        draw_treble_clef(canvas, x_clef + 30, self.st_y_e4, self.st_staff_sp, THEME.ink_black, show_8vb=True)

        ks_count = KEY_SIGNATURES.get(self.phrase.key_sig, 0)
        ks_x = x_clef + 62
        for k_i in range(max(0, ks_count)):
            draw_accidental(canvas, "#", ks_x + k_i * 10, step_to_y(TREBLE_SHARP_STEPS[k_i]), self.st_staff_sp, THEME.ink_black)
        ts_x = max(ks_x + max(0, ks_count) * 10 + 16, x_bar_start - 30)
        FONTS.draw_text(canvas, str(self.phrase.time_sig[0]), (ts_x, self.st_y_f5 + self.st_staff_sp * 1.0), role="serif", size=24, color_bgr=THEME.ink_black, anchor="mc")
        FONTS.draw_text(canvas, str(self.phrase.time_sig[1]), (ts_x, self.st_y_f5 + self.st_staff_sp * 3.0), role="serif", size=24, color_bgr=THEME.ink_black, anchor="mc")

        FONTS.draw_text(canvas, "T", (x_clef + 20, self.st_y_tab_top + 1.0 * self.st_tab_sp), role="display", size=20, color_bgr=THEME.ink_black, anchor="mc")
        FONTS.draw_text(canvas, "A", (x_clef + 20, self.st_y_tab_top + 2.5 * self.st_tab_sp), role="display", size=20, color_bgr=THEME.ink_black, anchor="mc")
        FONTS.draw_text(canvas, "B", (x_clef + 20, self.st_y_tab_top + 4.0 * self.st_tab_sp), role="display", size=20, color_bgr=THEME.ink_black, anchor="mc")

        for s_idx in range(6):
            sy = int(round(string_to_y(s_idx)))
            sw = get_string_swatch(s_idx)
            cv2.line(canvas, (x_clef + 46, sy), (x_end_bar, sy), sw.border_bgr, max(2, int(round(1.4 + s_idx * 0.35))), cv2.LINE_AA)
            draw_pill_badge(canvas, (x_bar_start - 32, sy), TUNING_LABELS_STD[s_idx], sw.fill_bgr, sw.border_bgr, THEME.ink_black, "mono_bold", 12, 7, 3, min_width=46, radius=6)

        vis_events = [ev for ev in self.phrase.events if b0 - 1e-4 <= ev.start_beat < b1 - 1e-4]
        vis_events.sort(key=lambda e: (e.start_beat, -e.string_idx))
        groups: List[Tuple[float, List[GuitarNoteEvent]]] = []
        for ev in vis_events:
            if groups and abs(groups[-1][0] - ev.start_beat) < 1e-4:
                groups[-1][1].append(ev)
            else:
                groups.append((ev.start_beat, [ev]))

        active_set = set(id(e) for e in act_events)

        stem_infos = []
        for b_pos, grp in groups:
            gx = beat_to_x(b_pos)
            dur = min(e.duration_beats for e in grp)
            sa_list = [midi_to_treble_staff_position(e.sounding_midi(self.phrase.tuning), self.phrase.key_sig, False) for e in grp]
            steps = [sa[0] for sa in sa_list]
            stem_up = (sum(steps) / len(steps)) < 6.0
            min_s, max_s = min(steps), max(steps)
            rx = 0.68 * self.st_staff_sp
            slen = 3.0 * self.st_staff_sp
            if dur >= 3.99:
                stem_x, stem_tip_y = gx, step_to_y(max_s)
            elif stem_up:
                stem_x, stem_tip_y = gx + rx - 1.5, step_to_y(max_s) - slen
            else:
                stem_x, stem_tip_y = gx - rx + 1.5, step_to_y(min_s) + slen
            stem_infos.append({"beat": b_pos, "gx": gx, "grp": grp, "dur": dur, "sa": sa_list, "stem_up": stem_up, "stem_x": stem_x, "stem_tip_y": stem_tip_y, "min_s": min_s, "max_s": max_s})

        beam_runs: List[List[int]] = []
        cur_run: List[int] = []
        for idx, inf in enumerate(stem_infos):
            if inf["dur"] <= 0.55 and len(inf["grp"]) <= 3:
                if not cur_run:
                    cur_run = [idx]
                else:
                    prev = stem_infos[cur_run[-1]]
                    if int(prev["beat"] // 1.0) == int(inf["beat"] // 1.0) and (inf["beat"] - prev["beat"]) <= 0.55:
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
        beamed_idx = set(i for r in beam_runs for i in r)

        for run in beam_runs:
            u_up = sum(1 if stem_infos[i]["stem_up"] else -1 for i in run) >= 0
            rx = 0.68 * self.st_staff_sp
            for i in run:
                inf = stem_infos[i]
                inf["stem_up"] = u_up
                inf["stem_x"] = inf["gx"] + (rx - 1.5 if u_up else -rx + 1.5)
                inf["stem_tip_y"] = step_to_y(inf["max_s"] if u_up else inf["min_s"]) + (-3.0 * self.st_staff_sp if u_up else 3.0 * self.st_staff_sp)
            ty_b = min(stem_infos[i]["stem_tip_y"] for i in run) if u_up else max(stem_infos[i]["stem_tip_y"] for i in run)
            for i in run:
                stem_infos[i]["stem_tip_y"] = ty_b
            cv2.line(canvas, (int(round(stem_infos[run[0]]["stem_x"])), int(round(ty_b))), (int(round(stem_infos[run[-1]]["stem_x"])), int(round(ty_b))), THEME.ink_black, 5, cv2.LINE_AA)
            y_tr = self.st_y_tab_bottom + 26
            cv2.line(canvas, (int(round(stem_infos[run[0]]["gx"])), int(round(y_tr))), (int(round(stem_infos[run[-1]]["gx"])), int(round(y_tr))), THEME.ink_black, 4, cv2.LINE_AA)

        prev_by_str: Dict[int, Tuple[float, float, GuitarNoteEvent]] = {}
        for idx, inf in enumerate(stem_infos):
            gx, grp, dur, stem_up, stem_x, stem_tip_y = inf["gx"], inf["grp"], inf["dur"], inf["stem_up"], inf["stem_x"], inf["stem_tip_y"]
            led_h = 0.95 * self.st_staff_sp
            if inf["min_s"] <= 0:
                sc = 0
                while sc >= inf["min_s"]:
                    ly = int(round(step_to_y(sc)))
                    cv2.line(canvas, (int(round(gx - led_h)), ly), (int(round(gx + led_h)), ly), THEME.staff_line, 2, cv2.LINE_AA)
                    sc -= 2
            if inf["max_s"] >= 12:
                sc = 12
                while sc <= inf["max_s"]:
                    ly = int(round(step_to_y(sc)))
                    cv2.line(canvas, (int(round(gx - led_h)), ly), (int(round(gx + led_h)), ly), THEME.staff_line, 2, cv2.LINE_AA)
                    sc += 2

            if dur < 3.99:
                by0 = step_to_y(inf["min_s"] if stem_up else inf["max_s"])
                cv2.line(canvas, (int(round(stem_x)), int(round(by0))), (int(round(stem_x)), int(round(stem_tip_y))), THEME.ink_black, 2, cv2.LINE_AA)
                if idx not in beamed_idx and dur <= 0.55:
                    draw_eighth_flag(canvas, stem_x, stem_tip_y, stem_up, 2 if dur <= 0.30 else 1, self.st_staff_sp, THEME.ink_black)
                y_rt = self.st_y_tab_bottom + (16 if dur >= 1.99 else 11)
                y_rb = self.st_y_tab_bottom + 26
                cv2.line(canvas, (int(round(gx)), int(round(y_rt))), (int(round(gx)), int(round(y_rb))), THEME.ink_dark, 2, cv2.LINE_AA)
                if idx not in beamed_idx and dur <= 0.55:
                    draw_eighth_flag(canvas, gx, y_rb, False, 2 if dur <= 0.30 else 1, 8.0, THEME.ink_dark)

            sorted_p = sorted(zip(grp, inf["sa"]), key=lambda p: p[1][0])
            prev_s = None
            acc_cnt = 0
            for ev, (step, shown_acc) in sorted_p:
                midi = ev.sounding_midi(self.phrase.tuning)
                sw = get_note_swatch(midi)
                is_act = id(ev) in active_set
                n_name = midi_to_note_name(midi)
                nx = gx + (1.2 * 0.68 * self.st_staff_sp * (1 if stem_up else -1) if prev_s is not None and abs(step - prev_s) == 1 else 0.0)
                prev_s = step
                ny = step_to_y(step)
                if shown_acc:
                    draw_accidental(canvas, shown_acc, gx - 1.3 * self.st_staff_sp - acc_cnt * 10, ny, self.st_staff_sp, THEME.ink_black)
                    acc_cnt += 1
                draw_notehead(canvas, nx, ny, self.st_staff_sp, sw.fill_bgr, sw.border_bgr, ev.duration_beats, ev.technique == "harmonic", ev.fret < 0, is_act, n_name)

                ty = string_to_y(ev.string_idx)
                f_str = f"<{ev.fret}>" if ev.technique == "harmonic" else str(ev.fret)
                if is_act:
                    draw_rounded_rect(canvas, (int(round(gx - 19)), int(round(ty - 14)), 38, 28), 8, None, THEME.playhead_bgr, 3)
                draw_pill_badge(canvas, (gx, ty), f_str, sw.fill_bgr, THEME.ink_black if is_act else sw.border_bgr, THEME.ink_black, "mono_bold", 15, 7, 3, 3 if is_act else 2, min_width=26, radius=7)

                if ev.technique in ("bend_full", "bend_half"):
                    draw_bend_arrow(canvas, gx + 2, ty, self.st_y_tab_top - 14, "full" if ev.technique == "bend_full" else "1/2", THEME.ink_black)
                elif ev.technique == "vibrato":
                    vx1 = min(x_end_bar - 8, beat_to_x(ev.start_beat + ev.duration_beats) - 6)
                    draw_vibrato_wave(canvas, gx + 16, vx1, self.st_y_tab_top - 15, 3.5, 9.0, THEME.ink_black)
                elif ev.technique in ("slide_up", "slide_down") and ev.target_fret is not None:
                    dy = -7 if ev.technique == "slide_up" else 7
                    cv2.line(canvas, (int(round(gx + 14)), int(round(ty - dy * 0.4))), (int(round(gx + 28)), int(round(ty + dy))), THEME.ink_black, 2, cv2.LINE_AA)
                elif ev.technique in ("hammer", "pull") and ev.string_idx in prev_by_str:
                    px0, py0, _ = prev_by_str[ev.string_idx]
                    draw_slur_arc(canvas, px0 + 6, py0 - 12, gx - 6, ty - 12, True, "H" if ev.technique == "hammer" else "P", THEME.ink_black, 2)
                if ev.cue:
                    FONTS.draw_text(canvas, ev.cue, (gx, self.st_y_tab_bottom + 36), role="sans_bold", size=12, color_bgr=THEME.ink_dark, anchor="tc")
                prev_by_str[ev.string_idx] = (gx, ty, ev)

    def _draw_fretboard(self, canvas: np.ndarray, act_events: List[GuitarNoteEvent], root_pc: int, scale_name: str) -> None:
        x, y, w, h = self.fretboard_rect
        draw_rounded_rect(canvas, self.fretboard_rect, 12, fill_bgr=THEME.card_bg, border_bgr=THEME.border_light, thickness=2)
        fret_max = 17
        r_name = NOTE_NAMES_SHARP[root_pc % 12]
        FONTS.draw_text(canvas, f"FRETBOARD POSITION MAP  •  {r_name} {scale_name} Context  +  Synced Active Note", (x + 20, y + 12), role="sans_bold", size=14, color_bgr=THEME.ink_black, anchor="tl")

        if act_events:
            parts = [f"{midi_to_note_name(ev.sounding_midi(self.phrase.tuning), with_octave=True)}: Str {ev.string_idx + 1}, Fret {ev.fret}" for ev in act_events[:3]]
            badge = "ACTIVE  •  " + "  |  ".join(parts)
            tw, _ = FONTS.measure_text(badge, role="mono_bold", size=13)
            draw_pill_badge(canvas, (x + w - 22 - (tw + 20) / 2.0, y + 20), badge, THEME.playhead_badge_fill, THEME.playhead_bgr, THEME.ink_black, "mono_bold", 13, 10, 4, radius=7)

        nx0, nx1, ny0, ny1 = x + 105, x + w - 24, y + 40, y + h - 28
        nw, nh = nx1 - nx0, ny1 - ny0
        nut_w = 40
        weights = [1.0 / (1.0 + 0.035 * (f - 1)) for f in range(1, fret_max + 1)]
        tot_w = sum(weights)
        f_left, f_right = {0: float(nx0)}, {0: float(nx0 + nut_w)}
        cur_x = float(nx0 + nut_w)
        for idx_f, f in enumerate(range(1, fret_max + 1)):
            fw = (weights[idx_f] / tot_w) * (nw - nut_w)
            f_left[f] = cur_x
            cur_x += fw
            f_right[f] = cur_x

        def fcx(f: int) -> float:
            fc = max(0, min(fret_max, f))
            return 0.5 * (f_left[fc] + f_right[fc])

        draw_rounded_rect(canvas, (nx0 + nut_w, ny0, nx1 - (nx0 + nut_w), nh), 8, fill_bgr=THEME.fretboard_wood, border_bgr=THEME.fretboard_border, thickness=2)
        for f in (3, 5, 7, 9, 12, 15, 17):
            cv2.rectangle(canvas, (int(round(f_left[f])) + 2, ny0 + 2), (int(round(f_right[f])) - 2, ny1 - 2), THEME.fretboard_wood_alt, -1)
        mid_y = (ny0 + ny1) / 2.0
        for f in (3, 5, 7, 9, 15, 17):
            cv2.circle(canvas, (int(round(fcx(f))), int(round(mid_y))), 6, THEME.fretboard_inlay, -1, cv2.LINE_AA)
        cv2.circle(canvas, (int(round(fcx(12))), int(round(ny0 + nh * 0.28))), 6, THEME.fretboard_inlay, -1, cv2.LINE_AA)
        cv2.circle(canvas, (int(round(fcx(12))), int(round(ny0 + nh * 0.72))), 6, THEME.fretboard_inlay, -1, cv2.LINE_AA)

        cv2.rectangle(canvas, (int(round(f_right[0] - 4)), ny0 - 2), (int(round(f_right[0] + 4)), ny1 + 2), THEME.fretboard_nut, -1)
        FONTS.draw_text(canvas, "0", (fcx(0), ny1 + 13), role="mono_bold", size=13, color_bgr=THEME.ink_black, anchor="mc")
        for f in range(1, fret_max + 1):
            wx = int(round(f_right[f]))
            cv2.line(canvas, (wx, ny0), (wx, ny1), THEME.fretboard_wire, 2, cv2.LINE_AA)
            is_m = f in (3, 5, 7, 9, 12, 15, 17)
            FONTS.draw_text(canvas, str(f), (fcx(f), ny1 + 13), role="mono_bold" if is_m else "mono", size=13 if is_m else 11, color_bgr=THEME.ink_black if is_m else THEME.ink_muted, anchor="mc")

        pad_s = 15
        s_span = nh - 2 * pad_s

        def sy_fn(s_idx: int) -> float:
            return ny0 + pad_s + (s_idx / 5.0) * s_span

        for s_idx in range(6):
            sy = int(round(sy_fn(s_idx)))
            sw = get_string_swatch(s_idx)
            cv2.line(canvas, (nx0, sy), (nx1, sy), sw.border_bgr, max(2, int(round(1.5 + s_idx * 0.45))), cv2.LINE_AA)
            draw_pill_badge(canvas, (x + 52, sy), TUNING_LABELS_STD[s_idx], sw.fill_bgr, sw.border_bgr, THEME.ink_black, "mono_bold", 12, 8, 2, min_width=54, radius=7)

        intervals, degs = SCALES[scale_name]
        t_pcs = [(root_pc + iv) % 12 for iv in intervals]
        deg_map = {(root_pc + iv) % 12: d for iv, d in zip(intervals, degs)}
        for s_idx, f, m in find_fretboard_positions(t_pcs, self.phrase.tuning, 0, fret_max):
            cx, cy = fcx(f), sy_fn(s_idx)
            sw = get_note_swatch(m)
            is_r = deg_map.get(m % 12) == "R"
            r = 11 if is_r else 9
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), r, sw.fill_bgr if is_r else sw.soft_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), r, THEME.ink_black if is_r else sw.border_bgr, 2, cv2.LINE_AA)
            FONTS.draw_text(canvas, midi_to_note_name(m), (cx, cy), role="sans_bold", size=9, color_bgr=THEME.ink_black, anchor="mc")

        for ev in act_events:
            cx, cy = fcx(ev.fret), sy_fn(ev.string_idx)
            m = ev.sounding_midi(self.phrase.tuning)
            sw = get_note_swatch(m)
            if ev.technique in ("slide_up", "slide_down") and ev.target_fret is not None:
                cv2.arrowedLine(canvas, (int(round(cx)), int(round(cy))), (int(round(fcx(ev.target_fret))), int(round(cy))), THEME.playhead_bgr, 3, cv2.LINE_AA, tipLength=0.22)
            elif ev.technique in ("bend_full", "bend_half"):
                cv2.arrowedLine(canvas, (int(round(cx)), int(round(cy))), (int(round(cx)), int(round(cy + (-22 if ev.string_idx >= 2 else 22)))), THEME.playhead_bgr, 3, cv2.LINE_AA, tipLength=0.35)
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), 17, THEME.playhead_bgr, 3, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), 13, sw.fill_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), 13, THEME.ink_black, 2, cv2.LINE_AA)
            FONTS.draw_text(canvas, midi_to_note_name(m, with_octave=True), (cx, cy), role="sans_bold", size=10, color_bgr=THEME.ink_black, anchor="mc")

    def render_frame(self, playhead_beat: float) -> np.ndarray:
        page_idx = int(playhead_beat // self.window_beats)
        if page_idx != self._cached_page_idx:
            self._cache.clear()
            self._cached_page_idx = page_idx

        act = active_events_at_beat(self.phrase.events, playhead_beat)
        key = (page_idx, tuple(sorted(id(e) for e in act)))
        if key not in self._cache:
            self._cache[key] = self._render_base_state(page_idx, playhead_beat)

        frame = self._cache[key].copy()

        b0 = page_idx * self.window_beats
        px = int(round(self.st_x_music_start + ((playhead_beat - b0) / self.window_beats) * self.st_usable_w))
        top_cy = self.sheet_tab_rect[1] + self.st_ruler_h + 34
        bot_cy = int(round(self.st_y_tab_bottom + 32))
        cv2.line(frame, (px, top_cy), (px, bot_cy), THEME.playhead_bgr, 3, cv2.LINE_AA)
        cv2.fillPoly(frame, [np.array([[px, top_cy + 8], [px - 8, top_cy - 4], [px + 8, top_cy - 4]], dtype=np.int32)], THEME.playhead_bgr, cv2.LINE_AA)
        cv2.fillPoly(frame, [np.array([[px, bot_cy - 8], [px - 8, bot_cy + 4], [px + 8, bot_cy + 4]], dtype=np.int32)], THEME.playhead_bgr, cv2.LINE_AA)

        bpb = self.phrase.beats_per_bar
        bar_num = int(playhead_beat // bpb) + 1
        beat_in_bar = (playhead_beat % bpb) + 1.0
        sec = (playhead_beat / self.phrase.tempo_bpm) * 60.0
        tot_sec = (self.phrase.total_beats / self.phrase.tempo_bpm) * 60.0
        status = f"BAR {bar_num:03d}  •  BEAT {beat_in_bar:.2f}  •  {int(sec // 60):02d}:{int(sec % 60):02d} / {int(tot_sec // 60):02d}:{int(tot_sec % 60):02d}"
        tw, _ = FONTS.measure_text(status, role="mono_bold", size=14)
        bw = tw + 24
        hx, hy, hw, hh = self.header_rect
        draw_pill_badge(frame, (hx + hw - 18 - bw / 2.0, hy + hh - 20), status, THEME.playhead_badge_fill, THEME.playhead_bgr, THEME.ink_black, "mono_bold", 14, 12, 5)

        sx, sy, sw, sh = self.scrubber_rect
        bx0, bx1 = sx + 22, sx + sw - 22
        by = sy + sh // 2 + 2
        cv2.line(frame, (bx0, by), (bx1, by), THEME.border_medium, 5, cv2.LINE_AA)
        frac = max(0.0, min(1.0, playhead_beat / max(1e-4, self.phrase.total_beats)))
        p_scr = int(round(bx0 + frac * (bx1 - bx0)))
        cv2.line(frame, (bx0, by), (p_scr, by), THEME.playhead_bgr, 5, cv2.LINE_AA)
        cv2.circle(frame, (p_scr, by), 9, THEME.playhead_badge_fill, -1, cv2.LINE_AA)
        cv2.circle(frame, (p_scr, by), 9, THEME.playhead_bgr, 3, cv2.LINE_AA)
        return frame


# ============================================================================
# 6. JOHN LENNON / BEATLES-STYLE 6-MINUTE SOLO COMPOSITION (150 BARS @ 100 BPM)
# ============================================================================

def build_beatles_lennon_solo():
    events: List[GuitarNoteEvent] = []
    chord_schedule: List[Tuple[float, float, str]] = []
    section_map: List[Tuple[float, float, str, int, str]] = []

    def add_motif(bar_offset: int, notes: List[Tuple[float, float, int, int, str, Optional[int], str]]) -> None:
        base = bar_offset * 4.0
        for sb, dur, s_idx, fret, tech, tfret, cue in notes:
            events.append(GuitarNoteEvent(base + sb, dur, s_idx, fret, tech, tfret, cue=cue))

    # --- SECTION 1 (Bars 0..23): "Liverpool Dawn" (A - F#m - D - E) ---
    section_map.append((0.0, 96.0, "PART 1: LIVERPOOL DAWN (Clean Lyrical Melody)", 9, "Major Pentatonic"))
    for b in range(24):
        chord_schedule.append((b * 4.0, (b + 1) * 4.0, ["A", "F#m", "D", "E"][b % 4]))

    motif_s1_a = [
        (0.0, 1.0, 2, 6, "slide_up", 9, "Lyrical"), (1.0, 0.5, 2, 9, "", None, ""),
        (1.5, 0.5, 1, 10, "", None, ""), (2.0, 1.0, 1, 9, "pull", None, ""),
        (3.0, 1.0, 2, 9, "vibrato", None, "Sing"), (4.0, 1.0, 2, 6, "", None, ""),
        (5.0, 0.5, 3, 7, "", None, ""), (5.5, 0.5, 2, 6, "hammer", None, ""),
        (6.0, 2.0, 2, 9, "vibrato", None, ""), (8.0, 0.5, 1, 7, "", None, ""),
        (8.5, 0.5, 1, 10, "", None, ""), (9.0, 1.0, 0, 9, "", None, ""),
        (10.0, 1.0, 0, 10, "bend_half", 11, "1/2 Bend"), (11.0, 1.0, 0, 9, "", None, ""),
        (12.0, 0.5, 1, 10, "", None, ""), (12.5, 0.5, 1, 9, "pull", None, ""),
        (13.0, 1.0, 2, 9, "", None, ""), (14.0, 2.0, 2, 7, "vibrato", None, ""),
    ]
    motif_s1_b = [
        (0.0, 0.5, 3, 7, "", None, ""), (0.5, 0.5, 2, 6, "", None, ""),
        (1.0, 1.0, 1, 5, "slide_up", 7, "Slide"), (2.0, 1.0, 1, 10, "bend_full", 12, "Full Bend"),
        (3.0, 1.0, 0, 9, "", None, ""), (4.0, 0.5, 0, 12, "", None, ""),
        (4.5, 0.5, 0, 9, "pull", None, ""), (5.0, 1.0, 1, 10, "", None, ""),
        (6.0, 2.0, 1, 7, "vibrato", None, ""), (8.0, 0.5, 1, 7, "", None, ""),
        (8.5, 0.5, 1, 10, "", None, ""), (9.0, 1.0, 1, 10, "bend_full", 12, "Soar"),
        (10.0, 1.0, 0, 12, "", None, ""), (11.0, 1.0, 0, 9, "", None, ""),
        (12.0, 0.5, 1, 9, "", None, ""), (12.5, 0.5, 1, 10, "", None, ""),
        (13.0, 1.0, 0, 9, "", None, ""), (14.0, 2.0, 0, 12, "vibrato", None, "Ring"),
    ]
    for blk in range(6):
        add_motif(blk * 4, motif_s1_a if blk % 2 == 0 else motif_s1_b)

    # --- SECTION 2 (Bars 24..47): "Merseybeat Double-Stops" (A - D - E - A) ---
    section_map.append((96.0, 192.0, "PART 2: MERSEYBEAT DOUBLE-STOPS (60s Rock'n'Roll)", 9, "Major Pentatonic"))
    for b in range(24, 48):
        chord_schedule.append((b * 4.0, (b + 1) * 4.0, ["A", "D", "E", "A"][(b - 24) % 4]))

    motif_s2 = [
        (0.0, 0.5, 2, 6, "slide_up", 9, "Double-Stop"), (0.0, 0.5, 1, 5, "", None, ""),
        (0.5, 0.5, 2, 9, "", None, ""), (0.5, 0.5, 1, 10, "", None, ""),
        (1.0, 0.5, 2, 7, "", None, ""), (1.0, 0.5, 1, 7, "", None, ""),
        (1.5, 0.5, 2, 6, "", None, ""), (1.5, 0.5, 1, 5, "", None, ""),
        (2.0, 1.0, 3, 7, "vibrato", None, ""), (3.0, 0.5, 2, 5, "hammer", None, ""), (3.5, 0.5, 2, 6, "", None, ""),
        (4.0, 0.5, 2, 7, "bend_full", 9, "Bend"), (4.5, 0.5, 1, 5, "", None, ""),
        (5.0, 0.5, 0, 5, "", None, ""), (5.5, 0.5, 1, 8, "pull", None, ""),
        (6.0, 0.5, 1, 5, "", None, ""), (6.5, 0.5, 2, 7, "", None, ""), (7.0, 1.0, 2, 6, "vibrato", None, ""),
        (8.0, 0.5, 1, 9, "", None, ""), (8.5, 0.5, 0, 7, "", None, ""),
        (9.0, 0.5, 0, 10, "", None, ""), (9.5, 0.5, 0, 9, "pull", None, ""),
        (10.0, 1.0, 0, 7, "vibrato", None, ""), (11.0, 0.5, 1, 9, "", None, ""), (11.5, 0.5, 1, 7, "", None, ""),
        (12.0, 0.5, 2, 6, "", None, ""), (12.5, 0.5, 1, 5, "", None, ""),
        (13.0, 0.5, 2, 9, "", None, ""), (13.5, 0.5, 1, 10, "", None, ""), (14.0, 2.0, 0, 9, "vibrato", None, ""),
    ]
    for blk in range(6):
        add_motif(24 + blk * 4, motif_s2)

    # --- SECTION 3 (Bars 48..71): "Strawberry Psychedelia" (A - G - D - E) ---
    section_map.append((192.0, 288.0, "PART 3: STRAWBERRY PSYCHEDELIA (Mixolydian & Harmonics)", 9, "Mixolydian"))
    for b in range(48, 72):
        chord_schedule.append((b * 4.0, (b + 1) * 4.0, ["A", "G", "D", "E"][(b - 48) % 4]))

    motif_s3 = [
        (0.0, 1.0, 0, 12, "harmonic", None, "Harmonic"), (1.0, 1.0, 1, 12, "harmonic", None, ""),
        (2.0, 1.0, 2, 12, "harmonic", None, ""), (3.0, 1.0, 1, 10, "vibrato", None, ""),
        (4.0, 1.0, 1, 8, "bend_half", 9, "Dreamy"), (5.0, 1.0, 1, 8, "", None, ""),
        (6.0, 1.0, 2, 7, "slide_up", 9, ""), (7.0, 1.0, 2, 9, "vibrato", None, ""),
        (8.0, 0.5, 1, 7, "", None, ""), (8.5, 0.5, 1, 10, "", None, ""),
        (9.0, 1.0, 0, 10, "bend_full", 12, "Float"), (10.0, 1.0, 0, 10, "", None, ""),
        (11.0, 1.0, 0, 9, "", None, ""), (12.0, 1.0, 1, 9, "slide_up", 12, ""),
        (13.0, 1.0, 0, 12, "", None, ""), (14.0, 2.0, 0, 12, "vibrato", None, ""),
    ]
    for blk in range(6):
        add_motif(48 + blk * 4, motif_s3)

    # --- SECTION 4 (Bars 72..95): "Abbey Road Blues" (Am - Dm7 - F - E7) ---
    section_map.append((288.0, 384.0, "PART 4: ABBEY ROAD BLUES (Expressive Minor Pentatonic)", 9, "Blues Scale"))
    for b in range(72, 96):
        chord_schedule.append((b * 4.0, (b + 1) * 4.0, ["Am", "Dm7", "F", "E7"][(b - 72) % 4]))

    motif_s4 = [
        (0.0, 0.5, 3, 7, "", None, ""), (0.5, 0.5, 2, 5, "", None, ""),
        (1.0, 0.5, 2, 7, "slide_up", 9, "Slide"), (1.5, 0.5, 2, 9, "", None, ""),
        (2.0, 1.5, 1, 8, "bend_full", 10, "Cry Bend"), (3.5, 0.5, 0, 5, "", None, ""),
        (4.0, 0.5, 0, 8, "", None, ""), (4.5, 0.5, 0, 5, "pull", None, ""),
        (5.0, 0.5, 1, 8, "", None, ""), (5.5, 0.5, 1, 5, "pull", None, ""),
        (6.0, 1.0, 2, 8, "bend_half", 9, "Blue Note"), (7.0, 1.0, 2, 7, "vibrato", None, ""),
        (8.0, 0.5, 2, 5, "", None, ""), (8.5, 0.5, 3, 7, "", None, ""),
        (9.0, 1.0, 1, 6, "slide_up", 8, ""), (10.0, 1.0, 0, 8, "bend_full", 10, "Peak"),
        (11.0, 1.0, 0, 5, "", None, ""), (12.0, 0.5, 1, 5, "", None, ""),
        (12.5, 0.5, 2, 7, "", None, ""), (13.0, 1.0, 2, 9, "slide_down", 7, ""), (14.0, 2.0, 3, 7, "vibrato", None, ""),
    ]
    for blk in range(6):
        add_motif(72 + blk * 4, motif_s4)

    # --- SECTION 5 (Bars 96..119): "Plastic Ono Drive" (C - G - Am - F) ---
    section_map.append((384.0, 480.0, "PART 5: PLASTIC ONO DRIVE (Upper-Neck Climax)", 0, "Major Pentatonic"))
    for b in range(96, 120):
        chord_schedule.append((b * 4.0, (b + 1) * 4.0, ["C", "G", "Am", "F"][(b - 96) % 4]))

    motif_s5 = [
        (0.0, 0.5, 1, 13, "", None, "High Neck"), (0.5, 0.5, 0, 12, "", None, ""),
        (1.0, 1.0, 0, 15, "bend_full", 17, "Soar!"), (2.0, 1.0, 0, 15, "", None, ""),
        (3.0, 1.0, 0, 12, "", None, ""), (4.0, 0.5, 0, 15, "", None, ""),
        (4.5, 0.5, 0, 12, "pull", None, ""), (5.0, 1.0, 1, 15, "bend_full", 17, ""),
        (6.0, 2.0, 1, 12, "vibrato", None, ""), (8.0, 0.5, 2, 14, "", None, ""),
        (8.5, 0.5, 1, 13, "", None, ""), (9.0, 0.5, 0, 12, "", None, ""),
        (9.5, 0.5, 0, 15, "", None, ""), (10.0, 1.0, 0, 17, "vibrato", None, "Climax"),
        (11.0, 1.0, 0, 15, "", None, ""), (12.0, 0.5, 1, 13, "", None, ""),
        (12.5, 0.5, 1, 15, "", None, ""), (13.0, 1.0, 0, 13, "", None, ""), (14.0, 2.0, 0, 12, "vibrato", None, ""),
    ]
    for blk in range(6):
        add_motif(96 + blk * 4, motif_s5)

    # --- SECTION 6 (Bars 120..149): "Grand Finale Refrain" (A - G - D - A) ---
    section_map.append((480.0, 600.0, "PART 6: GRAND FINALE REFRAIN (Anthemic Sing-Along)", 9, "Major Pentatonic"))
    for b in range(120, 148):
        chord_schedule.append((b * 4.0, (b + 1) * 4.0, ["A", "G", "D", "A"][(b - 120) % 4]))
    chord_schedule.append((148 * 4.0, 150 * 4.0, "A5"))

    motif_s6 = [
        (0.0, 1.0, 0, 12, "vibrato", None, "Anthem"), (1.0, 0.5, 0, 9, "", None, ""),
        (1.5, 0.5, 1, 10, "", None, ""), (2.0, 1.0, 1, 10, "bend_full", 12, ""),
        (3.0, 1.0, 0, 9, "", None, ""), (4.0, 1.0, 1, 8, "vibrato", None, ""),
        (5.0, 0.5, 1, 10, "", None, ""), (5.5, 0.5, 1, 8, "", None, ""),
        (6.0, 2.0, 2, 7, "vibrato", None, ""), (8.0, 0.5, 2, 7, "slide_up", 9, ""),
        (8.5, 0.5, 1, 10, "", None, ""), (9.0, 1.0, 0, 10, "bend_full", 12, ""),
        (10.0, 1.0, 0, 9, "", None, ""), (11.0, 1.0, 1, 10, "", None, ""),
        (12.0, 0.5, 2, 9, "", None, ""), (12.5, 0.5, 1, 10, "", None, ""),
        (13.0, 1.0, 0, 12, "", None, ""), (14.0, 2.0, 0, 17, "vibrato", None, "Soar"),
    ]
    for blk in range(7):
        add_motif(120 + blk * 4, motif_s6)

    add_motif(148, [
        (0.0, 1.0, 1, 10, "bend_full", 12, "Finale!"), (1.0, 1.0, 0, 12, "", None, ""),
        (2.0, 2.0, 0, 17, "vibrato", None, "Hold"),
        (4.0, 4.0, 4, 0, "let_ring", None, "A5 Ring"),
        (4.0, 4.0, 3, 2, "let_ring", None, ""),
        (4.0, 4.0, 2, 2, "let_ring", None, ""),
        (4.0, 4.0, 0, 5, "let_ring", None, ""),
    ])

    phrase = GuitarPhrase(
        title="John Lennon & The Beatles Style — 6-Minute Guitar Solo Odyssey",
        subtitle="Synchronized Sheet Music (8vb) + 6-String TAB + Live Fretboard + Full Backing Band",
        tempo_bpm=100, time_sig=(4, 4), key_sig="A", prefer_flats=False,
        tuning=list(STANDARD_TUNING), tuning_name="Standard (EADGBE)", events=events,
    )
    return phrase, chord_schedule, section_map


# ============================================================================
# 7. LOUD STEREO BACKING TRACK + EXPRESSIVE LEAD GUITAR AUDIO SYNTHESIS
# ============================================================================

CHORD_MIDI_VOICINGS: Dict[str, Tuple[int, List[int]]] = {
    "A":   (33, [45, 52, 57, 61, 64]),
    "A5":  (33, [45, 52, 57, 64]),
    "Am":  (33, [45, 52, 57, 60, 64]),
    "F#m": (30, [42, 49, 54, 57, 61, 66]),
    "D":   (38, [50, 57, 62, 66]),
    "Dm7": (38, [50, 57, 60, 65]),
    "E":   (40, [40, 47, 52, 56, 59, 64]),
    "E7":  (40, [40, 47, 50, 56, 59, 64]),
    "G":   (31, [43, 47, 50, 55, 59, 67]),
    "F":   (29, [41, 48, 53, 57, 60, 65]),
    "C":   (36, [48, 52, 55, 60, 64]),
}


def _midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def _synth_lead_note(ev: GuitarNoteEvent, tuning: List[int], sec_per_beat: float, sr: int) -> np.ndarray:
    dur_s = max(0.08, ev.duration_beats * sec_per_beat + 0.14)
    n = int(dur_s * sr)
    t = np.arange(n, dtype=np.float32) / sr

    midi_start = float(ev.sounding_midi(tuning)) + (12.0 if ev.technique == "harmonic" else 0.0)
    pitch_offset = np.zeros(n, dtype=np.float32)
    if ev.technique == "bend_full":
        pitch_offset += 2.0 * np.sin(np.clip(t / min(0.24, dur_s * 0.45), 0.0, 1.0) * (np.pi * 0.5))
    elif ev.technique == "bend_half":
        pitch_offset += 1.0 * np.sin(np.clip(t / min(0.20, dur_s * 0.45), 0.0, 1.0) * (np.pi * 0.5))
    elif ev.technique in ("slide_up", "slide_down") and ev.target_fret is not None:
        pitch_offset += float(ev.target_fret - ev.fret) * np.clip((t - 0.04) / min(0.16, dur_s * 0.5), 0.0, 1.0)

    if ev.technique == "vibrato" or (ev.duration_beats >= 1.4 and ev.technique == ""):
        pitch_offset += 0.24 * np.clip((t - 0.14) / 0.15, 0.0, 1.0) * np.sin(2.0 * np.pi * 5.4 * t)

    freqs = 440.0 * (2.0 ** (((midi_start + pitch_offset) - 69.0) / 12.0))
    phase = 2.0 * np.pi * np.cumsum(freqs) / sr

    if ev.technique == "harmonic":
        wave_sig = 0.85 * np.sin(phase) + 0.15 * np.sin(2.0 * phase)
    else:
        wave_sig = np.zeros(n, dtype=np.float32)
        for h in range(1, 9):
            wave_sig += (1.0 / (h ** 1.15)) * np.exp(-t * (0.9 + 0.45 * h)) * np.sin(h * phase)
        if ev.technique not in ("hammer", "pull"):
            wave_sig += 0.25 * np.exp(-t / 0.010) * np.sin(2.0 * np.pi * 1750.0 * t)

    env = np.clip(t / 0.008, 0.0, 1.0) * np.exp(-t / (0.22 if ev.technique == "palm_mute" else max(0.50, dur_s * 0.88)))
    rel_len = min(int(0.06 * sr), n // 4)
    if rel_len > 1:
        env[-rel_len:] *= np.linspace(1.0, 0.0, rel_len, dtype=np.float32)

    return (wave_sig * env * 0.60).astype(np.float32)


def synthesize_full_track(
    phrase: GuitarPhrase,
    chord_schedule: List[Tuple[float, float, str]],
    out_wav_path: str,
    sr: int = 44100,
) -> float:
    sec_per_beat = 60.0 / phrase.tempo_bpm
    total_beats = phrase.total_beats
    total_sec = total_beats * sec_per_beat + 2.5
    n_samples = int(total_sec * sr)

    rng = np.random.default_rng(42)
    drums = np.zeros(n_samples, dtype=np.float32)
    bass = np.zeros(n_samples, dtype=np.float32)
    rhythm = np.zeros(n_samples, dtype=np.float32)
    organ = np.zeros(n_samples, dtype=np.float32)
    lead = np.zeros(n_samples, dtype=np.float32)

    sos_hp_snare = butter(2, 1100.0, btype="high", fs=sr, output="sos")
    sos_hp_hat = butter(2, 6200.0, btype="high", fs=sr, output="sos")
    sos_hp_crash = butter(2, 3800.0, btype="high", fs=sr, output="sos")
    sos_cab_lead = butter(4, [110.0, 4100.0], btype="bandpass", fs=sr, output="sos")
    sos_lp_bass = butter(2, 680.0, btype="low", fs=sr, output="sos")
    sos_lp_drums = butter(2, 12000.0, btype="low", fs=sr, output="sos")

    kt = np.arange(int(0.28 * sr), dtype=np.float32) / sr
    kick_hit = np.tanh(1.8 * np.sin(2.0 * np.pi * np.cumsum(46.0 + 95.0 * np.exp(-kt / 0.025)) / sr) * np.exp(-kt / 0.11)) * 0.95

    s_len = int(0.22 * sr)
    st = np.arange(s_len, dtype=np.float32) / sr
    snare_hit = (0.55 * np.sin(2.0 * np.pi * 188.0 * st) * np.exp(-st / 0.055) + 0.65 * sosfilt(sos_hp_snare, rng.standard_normal(s_len).astype(np.float32)) * np.exp(-st / 0.085)) * 0.80

    h_len = int(0.09 * sr)
    ht = np.arange(h_len, dtype=np.float32) / sr
    hat_hit = sosfilt(sos_hp_hat, rng.standard_normal(h_len).astype(np.float32)) * np.exp(-ht / 0.032) * 0.34

    c_len = int(1.8 * sr)
    ct = np.arange(c_len, dtype=np.float32) / sr
    crash_hit = sosfilt(sos_hp_crash, rng.standard_normal(c_len).astype(np.float32)) * np.exp(-ct / 0.55) * 0.36

    def mix_into(buf: np.ndarray, pos: int, hit: np.ndarray, gain: float = 1.0):
        if pos >= n_samples:
            return
        end = min(n_samples, pos + len(hit))
        buf[pos:end] += hit[:end - pos] * gain

    for bar in range(int(total_beats // 4)):
        b_start = bar * 4.0
        for kb, kg in [(0.0, 1.0), (1.5, 0.72), (2.0, 0.92)]:
            mix_into(drums, int((b_start + kb) * sec_per_beat * sr), kick_hit, kg)
        for sb in (1.0, 3.0):
            mix_into(drums, int((b_start + sb) * sec_per_beat * sr), snare_hit, 0.95)
        for hb in np.arange(0.0, 4.0, 0.5):
            mix_into(drums, int((b_start + hb) * sec_per_beat * sr), hat_hit, 0.95 if hb % 1.0 == 0 else 0.58)
        if bar in (0, 24, 48, 72, 96, 120, 148):
            mix_into(drums, int(b_start * sec_per_beat * sr), crash_hit, 0.95)

    for c0, c1, cname in chord_schedule:
        bass_m, chord_midis = CHORD_MIDI_VOICINGS.get(cname, CHORD_MIDI_VOICINGS["A"])
        c_dur_beats = c1 - c0

        bass_pat = [(0.0, 4.0, 0)] if c_dur_beats > 4.5 else [(0.0, 1.0, 0), (1.0, 0.5, 7), (1.5, 1.0, 0), (2.5, 0.5, 12), (3.0, 1.0, 7)]
        for boff, bdur, semi in bass_pat:
            if boff >= c_dur_beats:
                continue
            pos = int((c0 + boff) * sec_per_beat * sr)
            blen = int(min(bdur * sec_per_beat, (c1 - (c0 + boff)) * sec_per_beat) * sr)
            if blen < 100:
                continue
            bt = np.arange(blen, dtype=np.float32) / sr
            fb = _midi_to_hz(bass_m + semi)
            bw = 0.72 * np.sin(2.0 * np.pi * fb * bt) + 0.24 * np.sin(4.0 * np.pi * fb * bt) + 0.08 * np.sin(6.0 * np.pi * fb * bt)
            mix_into(bass, pos, np.tanh(1.4 * bw * np.clip(bt / 0.012, 0.0, 1.0) * np.exp(-bt / 0.42)), 0.78)

        strum_hits = [(0.0, 4.0, 1.0)] if c_dur_beats > 4.5 else [(0.0, 1.0, 1.0), (1.0, 0.5, 0.82), (1.5, 0.5, 0.72), (2.5, 0.5, 0.78), (3.0, 0.5, 0.92), (3.5, 0.5, 0.74)]
        for soff, sdur, sgain in strum_hits:
            if soff >= c_dur_beats:
                continue
            s_pos = int((c0 + soff) * sec_per_beat * sr)
            slen = int((sdur * sec_per_beat + 0.08) * sr)
            st_arr = np.arange(slen, dtype=np.float32) / sr
            cw = np.zeros(slen, dtype=np.float32)
            for idx_s, cm in enumerate(chord_midis):
                tl = np.maximum(0.0, st_arr - idx_s * 0.011)
                fc = _midi_to_hz(cm)
                ws = 0.58 * np.sin(2.0 * np.pi * fc * tl) + 0.28 * np.sin(4.0 * np.pi * fc * tl) + 0.14 * np.sin(6.0 * np.pi * fc * tl)
                cw += ws * (st_arr >= idx_s * 0.011).astype(np.float32) * np.clip(tl / 0.008, 0.0, 1.0) * np.exp(-tl / max(0.22, sdur * sec_per_beat * 0.8))
            mix_into(rhythm, s_pos, np.tanh(1.2 * cw / max(1, len(chord_midis))) * sgain, 0.76)

        o_pos = int(c0 * sec_per_beat * sr)
        olen = int(c_dur_beats * sec_per_beat * sr)
        ot = np.arange(olen, dtype=np.float32) / sr
        ow = sum(0.65 * np.sin(2.0 * np.pi * _midi_to_hz(cm + 12) * ot) + 0.25 * np.sin(4.0 * np.pi * _midi_to_hz(cm + 12) * ot) for cm in chord_midis[:4])
        o_env = np.clip(ot / 0.06, 0.0, 1.0) * np.clip((ot[-1] - ot) / 0.08, 0.0, 1.0)
        mix_into(organ, o_pos, (ow / 4.0) * o_env, 0.36)

    for ev in phrase.events:
        mix_into(lead, int(ev.start_beat * sec_per_beat * sr), _synth_lead_note(ev, phrase.tuning, sec_per_beat, sr), 1.0)

    # Tube overdrive + Vox AC30 cabinet bandpass + Beatles slapback tape echo (95ms)
    lead_amp = sosfilt(sos_cab_lead, np.tanh(2.4 * lead + 0.10 * lead * lead)).astype(np.float32)
    echo_delay = int(0.095 * sr)
    lead_echo = np.zeros_like(lead_amp)
    lead_echo[echo_delay:] = lead_amp[:-echo_delay] * 0.30

    drums_s = sosfilt(sos_lp_drums, drums).astype(np.float32) * 0.65
    bass_s = sosfilt(sos_lp_bass, bass).astype(np.float32) * 0.72
    mix_L = drums_s + bass_s + rhythm * 0.58 + np.roll(organ, int(0.008 * sr)) * 0.42 + (lead_amp + lead_echo) * 0.88
    mix_R = drums_s + bass_s + np.roll(rhythm, int(0.014 * sr)) * 0.54 + organ * 0.46 + (lead_amp * 0.84 + lead_echo * 0.96)

    stereo = np.tanh(1.25 * np.stack([mix_L, mix_R], axis=1))
    stereo = (stereo / (float(np.max(np.abs(stereo))) + 1e-6)) * 0.92
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)

    with wave.open(out_wav_path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    return total_sec


# ============================================================================
# 8. MAIN VIDEO GENERATOR PIPELINE
# ============================================================================

def generate_video(
    out_mp4: str = "beatles_lennon_solo_6min.mp4",
    fps: int = 24,
    max_seconds: Optional[float] = None,
) -> str:
    print("[1/4] Composing 150-bar (6:00) John Lennon / Beatles-style guitar solo...")
    phrase, chord_schedule, section_map = build_beatles_lennon_solo()

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = os.path.join(tmpdir, "backing_and_lead.wav")
        print("[2/4] Synthesizing loud stereo backing band + expressive lead guitar...")
        synthesize_full_track(phrase, chord_schedule, wav_path, sr=44100)
        total_sec = (phrase.total_beats / phrase.tempo_bpm) * 60.0
        if max_seconds is not None:
            total_sec = min(total_sec, max_seconds)

        total_frames = int(round(total_sec * fps))
        print(f"[3/4] Rendering {total_frames} frames @ {fps}fps (1920x1080) & encoding {out_mp4}...")
        renderer = PlaythroughVideoRenderer(phrase, chord_schedule, section_map, width=1920, height=1080, window_beats=8.0)

        ffmpeg_cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", "1920x1080", "-r", str(fps), "-i", "-",
            "-i", wav_path,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest",
            out_mp4,
        ]
        proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        beats_per_sec = phrase.tempo_bpm / 60.0
        for f_idx in range(total_frames):
            beat = min(phrase.total_beats - 1e-4, (f_idx / float(fps)) * beats_per_sec)
            proc.stdin.write(renderer.render_frame(beat).tobytes())
            if (f_idx + 1) % (fps * 30) == 0:
                print(f"   ... {f_idx + 1}/{total_frames} frames ({(f_idx + 1) / total_frames * 100:.0f}%)")

        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="ignore")
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed:\n{stderr_out[-1000:]}")

    print(f"[4/4] Done! Video saved to: {out_mp4}")
    return out_mp4


if __name__ == "__main__":
    preview_sec = float(sys.argv[1]) if len(sys.argv) > 1 else None
    generate_video("beatles_lennon_solo_6min.mp4", fps=24, max_seconds=preview_sec)
