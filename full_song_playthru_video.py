
#!/usr/bin/env python3
"""
GOOD FEELING (1969 Rooftop Sessions) - Full-Band Playthrough, Live Cartoon Band & Pro TAB
===========================================================================================
Original 1969 rooftop rock-soul homage (84 BPM, 28 bars, 80.0s @ 1080p 60fps).

Audio Engine (Pure NumPy DSP):
  - Lead Guitar   : Telecaster bridge pickup, real string bends & vibrato, tube compression + 2x12 cab IR
  - Rhythm Guitar : P-90 hollowbody staggered down/up strums + warm crunch cab IR
  - Electric Piano: Suitcase 73 Rhodes with glassy tine bell transient + stereo tremolo
  - Bass Guitar   : Vintage picked bass with woody harmonic growl & finger slides
  - Drums         : 22" Ludwig kick, Supraphonic snare w/ wire rattle, FM bronze cymbals, pitched toms
  - Dual Vocals   : Vectorized harmonic formant synthesis (diphthongs + consonants) + Abbey Road ADT

Visual Engine (1920x1080 @ 60fps):
  - Unified vertical playhead bar across a 6-track DAW note highway AND 6-string Guitar TAB
  - Real-time per-instrument VU meters computed directly from the synthesized audio stems
  - Live 1969 Rooftop Animated Band Stage (via beatle_animation_library.py) lip-synced to V1/V2
    vocals, strumming/picking to guitar/bass notes, and drumming on beat hits!
  - Syllable-synced karaoke lyrics & solo coaching cues
  - Live animated 0-17 fret guitar neck with vibrating strings & chord diagram monitor
  - Pro scrolling 6-string TAB (e B G D A E) with hammer-ons, pull-offs, slides, bends & vibrato

Usage:
  python3 good_feeling_playthrough.py
  python3 good_feeling_playthrough.py --band-style sgt_pepper
  python3 good_feeling_playthrough.py --single
  python3 good_feeling_playthrough.py --workers 8 custom_out.mp4

Requirements:
  - Python 3.9+, numpy, pillow (opencv-python + beatle_animation_library.py for live cartoon band)
  - ffmpeg on PATH
"""

import os
import sys
import math
import time
import wave
import bisect
import shutil
import tempfile
import subprocess
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from typing import List, Tuple, Dict, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import cv2
    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    if _SCRIPT_DIR not in sys.path:
        sys.path.insert(0, _SCRIPT_DIR)
    import beatle_animation_library as bal
    HAS_BAND_ANIM = True
except Exception:
    cv2 = None  # type: ignore
    bal = None  # type: ignore
    HAS_BAND_ANIM = False

# ==============================================================================
# 1. CONFIGURATION & STUDIO PALETTE
# ==============================================================================
W, H = 1920, 1080
FPS = 60
SR = 44100
BPM = 84.0
BEAT_SEC = 60.0 / BPM
NUM_BARS = 28
TOTAL_BEATS = NUM_BARS * 4.0  # 112.0 beats
DURATION = TOTAL_BEATS * BEAT_SEC  # 80.000s exact
TOTAL_FRAMES = int(round(DURATION * FPS))
OUTPUT_MP4 = os.path.join(os.getcwd(), "good_feeling_playthrough_1080p60.mp4")

# Unified Vertical Playhead & Panel Geometry
PLAYHEAD_X = 680
PX_PER_BEAT = 136.0
LANE_X0 = 274
STAGE_X0, STAGE_Y0, STAGE_X1, STAGE_Y1 = 1480, 94, 1902, 644
STAGE_W, STAGE_H = STAGE_X1 - STAGE_X0, STAGE_Y1 - STAGE_Y0  # 422 x 550
LANE_X1_BAND = 1470
LANE_X1_WIDE = 1902
TAB_X0, TAB_X1 = 604, 1892
TAB_STR_YS = [790, 832, 874, 916, 958, 1000]  # High e (top) .. Low E (bottom)

# Live Fretboard (0..17 frets) Geometry
FB_X0, FB_X1 = 78, 526
FB_Y0, FB_Y1 = 852, 1046
FB_STR_YS = [1028, 996, 964, 932, 900, 868]  # s=0 Low E (bottom) .. s=5 High e (top)
FB_FRETS = 17

# Studio Colors (RGB)
BG_TOP = (249, 250, 253)
BG_EDGE = (232, 239, 248)
INK_DARK = (15, 23, 42)
INK_MUTED = (100, 116, 139)
CARD_BORDER = (203, 213, 225)

COL_VOX1 = (245, 158, 11)     # Amber Gold (Lead Vocal)
COL_VOX2 = (244, 63, 94)      # Coral Rose (Counter Vocal)
COL_LEAD = (37, 99, 235)      # Cobalt Blue (Telecaster Lead)
COL_RHY  = (16, 185, 129)     # Emerald Green (P-90 Rhythm)
COL_RHOD = (124, 58, 237)     # Royal Violet (Fender Rhodes)
COL_BASS = (8, 145, 178)      # Deep Cyan (Bass Guitar)
COL_DRUM = (234, 88, 12)      # Warm Orange (Snare / Toms)
COL_CYM  = (217, 119, 6)      # Bronze Gold (Crash / Ride)
COL_PLAY = (6, 182, 212)      # Laser Cyan (Playhead)

LANES = [
    ("vox",    "VOCALS (DUAL)",   COL_VOX1,  94, 212),
    ("lead",   "LEAD GTR (TELE)", COL_LEAD, 218, 302),
    ("rhy",    "RHYTHM (P-90)",   COL_RHY,  308, 384),
    ("rhodes", "FENDER RHODES",   COL_RHOD, 390, 468),
    ("bass",   "BASS GUITAR",     COL_BASS, 474, 546),
    ("drums",  "DRUMS (KIT)",     COL_DRUM, 552, 644),
]

SECTIONS = [
    (0.0,    8.0,  "INTRO"),
    (8.0,   24.0,  "VERSE 1"),
    (24.0,  40.0,  "CHORUS"),
    (40.0,  56.0,  "VERSE 2"),
    (56.0,  72.0,  "GTR SOLO"),
    (72.0,  88.0,  "BRIDGE"),
    (88.0, 104.0,  "CLIMAX"),
    (104.0,112.0,  "OUTRO"),
]

# ==============================================================================
# 2. MUSIC THEORY & CHORD SHAPES
# ==============================================================================
OPEN_MIDI = [40, 45, 50, 55, 59, 64]  # E2, A2, D3, G3, B3, E4
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def midi_lbl(m: float) -> str:
    mi = int(round(m))
    return f"{NOTE_NAMES[mi % 12]}{mi // 12 - 1}"


CHORD_SHAPES: Dict[str, List[int]] = {
    "A":      [-1, 0, 2, 2, 2, 0],
    "A6":     [-1, 0, 2, 2, 2, 2],
    "D/A":    [-1, 0, 4, 2, 3, 2],
    "A7":     [-1, 0, 2, 0, 2, 0],
    "D7":     [-1, -1, 0, 2, 1, 2],
    "D#dim7": [-1, -1, 1, 2, 1, 2],
    "A/E":    [0, 0, 2, 2, 2, 0],
    "E7":     [0, 2, 0, 1, 0, 0],
    "D":      [-1, -1, 0, 2, 3, 2],
    "C":      [-1, 3, 2, 0, 1, 0],
    "G":      [3, 2, 0, 0, 0, 3],
    "A9":     [-1, 0, 2, 4, 2, 0],
}

RHODES_VOICINGS: Dict[str, List[int]] = {
    "A":      [57, 61, 64, 69],
    "A6":     [57, 61, 66, 69],
    "D/A":    [57, 62, 66, 69],
    "A7":     [55, 61, 64, 69],
    "D7":     [60, 62, 66, 69],
    "D#dim7": [60, 63, 66, 69],
    "A/E":    [59, 61, 64, 69],
    "E7":     [56, 59, 62, 68],
    "D":      [57, 62, 66, 74],
    "C":      [55, 60, 64, 72],
    "G":      [55, 59, 62, 71],
    "A9":     [55, 61, 64, 71],
}

# ==============================================================================
# 3. UNIFIED MUSICAL SCORE (SINGLE SOURCE OF TRUTH)
# ==============================================================================
def build_score() -> Dict[str, list]:
    chords = []
    rhythm = []
    lead = []
    rhodes = []
    bass = []
    drums = []
    vocals = []

    def add_vamp_chords(bar: int):
        b = bar * 4.0
        chords.extend([
            (b + 0.0, 1.5, "A"),
            (b + 1.5, 1.0, "D/A"),
            (b + 2.5, 0.5, "A6"),
            (b + 3.0, 1.0, "A"),
        ])

    # --- 1. CHORD TIMELINE ---
    chords.extend([(2.0, 1.0, "A"), (3.0, 0.5, "D/A"), (3.5, 0.5, "A6")])
    add_vamp_chords(1)
    for bi in [2, 3, 4]:
        add_vamp_chords(bi)
    chords.append((20.0, 4.0, "D7"))
    chords.extend([(24.0, 4.0, "D7"), (28.0, 4.0, "D7"), (32.0, 4.0, "E7"),
                   (36.0, 2.5, "A"), (38.5, 1.5, "A7")])
    for bi in [10, 11, 12]:
        add_vamp_chords(bi)
    chords.extend([(52.0, 1.0, "A"), (53.0, 1.0, "G"), (54.0, 1.0, "D/A"), (55.0, 1.0, "E7")])
    chords.extend([(56.0, 4.0, "A"), (60.0, 4.0, "D7"), (64.0, 4.0, "A"), (68.0, 4.0, "E7")])
    chords.extend([(72.0, 4.0, "D7"), (76.0, 4.0, "D#dim7"), (80.0, 4.0, "A/E"), (84.0, 4.0, "E7")])
    add_vamp_chords(22)
    chords.extend([(92.0, 1.5, "A"), (93.5, 0.5, "D/A"), (94.0, 2.0, "A")])
    chords.extend([(96.0, 4.0, "D7"), (100.0, 4.0, "E7")])
    chords.extend([(104.0, 1.0, "D"), (105.0, 1.0, "C"), (106.0, 1.0, "G"),
                   (107.0, 1.0, "A"), (108.0, 4.0, "A9")])

    # --- 2. RHYTHM GUITAR (P-90 Casino) ---
    rhythm.extend([
        (2.0, 0.90, CHORD_SHAPES["A"], "A", "D", 0.85, True),
        (3.0, 0.45, CHORD_SHAPES["D/A"], "D/A", "D", 0.90, True),
        (3.5, 0.45, CHORD_SHAPES["A6"], "A6", "U", 0.80, True),
    ])

    def add_vamp_strum(bar: int, heavy: bool = False, custom_bar23: bool = False):
        b = bar * 4.0
        if custom_bar23:
            rhythm.extend([
                (b + 0.0, 0.70, CHORD_SHAPES["A"], "A", "D", 0.94, True),
                (b + 0.75, 0.40, CHORD_SHAPES["A"], "A", "U", 0.70, False),
                (b + 1.5, 0.45, CHORD_SHAPES["D/A"], "D/A", "D", 0.90, True),
                (b + 2.0, 0.90, CHORD_SHAPES["A"], "A", "D", 0.94, True),
                (b + 3.0, 0.45, CHORD_SHAPES["A"], "A", "D", 0.86, True),
                (b + 3.5, 0.42, CHORD_SHAPES["A"], "A", "U", 0.74, False),
            ])
            return
        rhythm.extend([
            (b + 0.0, 0.70, CHORD_SHAPES["A"], "A", "D", 0.92 if heavy else 0.82, True),
            (b + 0.75, 0.40, CHORD_SHAPES["A"], "A", "U", 0.65, False),
            (b + 1.5, 0.85, CHORD_SHAPES["D/A"], "D/A", "D", 0.90 if heavy else 0.80, True),
            (b + 2.5, 0.45, CHORD_SHAPES["A6"], "A6", "U", 0.82, True),
            (b + 3.0, 0.45, CHORD_SHAPES["A"], "A", "D", 0.85, True),
            (b + 3.5, 0.42, CHORD_SHAPES["A"], "A", "U", 0.70, False),
        ])

    def add_rock_strum(bar: int, cname: str, heavy: bool = False):
        b = bar * 4.0
        sh = CHORD_SHAPES[cname]
        rhythm.extend([
            (b + 0.0, 0.85, sh, cname, "D", 0.94 if heavy else 0.84, True),
            (b + 1.0, 0.45, sh, cname, "D", 0.72, False),
            (b + 1.5, 0.80, sh, cname, "U", 0.82, False),
            (b + 2.5, 0.45, sh, cname, "U", 0.75, False),
            (b + 3.0, 0.45, sh, cname, "D", 0.86, True),
            (b + 3.5, 0.42, sh, cname, "U", 0.72, False),
        ])

    add_vamp_strum(1, heavy=True)
    for bi in [2, 3, 4]:
        add_vamp_strum(bi, heavy=False)
    add_rock_strum(5, "D7", heavy=False)
    add_rock_strum(6, "D7", heavy=True)
    add_rock_strum(7, "D7", heavy=True)
    add_rock_strum(8, "E7", heavy=True)
    rhythm.extend([
        (36.0, 0.85, CHORD_SHAPES["A"], "A", "D", 0.92, True),
        (37.0, 0.45, CHORD_SHAPES["A"], "A", "D", 0.75, False),
        (37.5, 0.80, CHORD_SHAPES["A"], "A", "U", 0.80, False),
        (38.5, 0.65, CHORD_SHAPES["A7"], "A7", "D", 0.88, True),
        (39.25, 0.60, CHORD_SHAPES["A7"], "A7", "U", 0.80, False),
    ])
    for bi in [10, 11, 12]:
        add_vamp_strum(bi, heavy=True)
    for k, cn in enumerate(["A", "G", "D/A", "E7"]):
        rhythm.append((52.0 + k, 0.45, CHORD_SHAPES[cn], cn, "D", 0.95, True))
        rhythm.append((52.5 + k, 0.42, CHORD_SHAPES[cn], cn, "U", 0.75, False))
    add_rock_strum(14, "A", heavy=True)
    add_rock_strum(15, "D7", heavy=True)
    add_rock_strum(16, "A", heavy=True)
    add_rock_strum(17, "E7", heavy=True)
    add_rock_strum(18, "D7", heavy=False)
    add_rock_strum(19, "D#dim7", heavy=False)
    add_rock_strum(20, "A/E", heavy=True)
    add_rock_strum(21, "E7", heavy=True)
    add_vamp_strum(22, heavy=True)
    add_vamp_strum(23, heavy=True, custom_bar23=True)
    add_rock_strum(24, "D7", heavy=True)
    add_rock_strum(25, "E7", heavy=True)
    for k, cn in enumerate(["D", "C", "G", "A"]):
        rhythm.append((104.0 + k, 0.82, CHORD_SHAPES[cn], cn, "D", 0.98, True))
    rhythm.append((108.0, 3.8, CHORD_SHAPES["A9"], "A9", "D", 1.0, True))

    # --- 3. LEAD GUITAR (Telecaster Riffs & Solo — Same-String Legato Verified) ---
    def add_lead(b: float, dur: float, s: int, f: int, bend: float = 0.0, tech: str = ""):
        lead.append((b, dur, s, f, bend, tech, OPEN_MIDI[s] + f))

    # Intro Signature Hook (B4..8)
    add_lead(4.00, 0.35, 3, 4, 0.0, "/")
    add_lead(4.35, 0.40, 3, 6, 0.0, "")
    add_lead(4.75, 0.35, 4, 5, 0.0, "")
    add_lead(5.10, 0.45, 5, 5, 0.0, "")
    add_lead(5.55, 0.45, 4, 7, 1.0, "b")
    add_lead(6.00, 0.40, 4, 5, 0.0, "")
    add_lead(6.40, 0.40, 3, 7, 0.0, "")
    add_lead(6.80, 1.05, 2, 7, 0.0, "~")

    # Verse 1 Fills
    add_lead(11.00, 0.22, 3, 6, 0.0, "h")
    add_lead(11.22, 0.22, 3, 7, 0.0, "p")
    add_lead(11.44, 0.22, 3, 6, 0.0, "")
    add_lead(11.68, 0.38, 2, 7, 0.0, "~")
    add_lead(15.00, 0.35, 4, 5, 0.0, "/")
    add_lead(15.35, 0.55, 4, 7, 0.0, "~")
    add_lead(22.00, 0.35, 3, 5, 0.0, "/")
    add_lead(22.35, 0.40, 3, 7, 0.0, "")
    add_lead(22.75, 0.40, 3, 7, 2.0, "b")
    add_lead(23.15, 0.35, 3, 5, 0.0, "")
    add_lead(23.50, 0.45, 2, 7, 0.0, "")

    # Chorus Fills
    add_lead(27.00, 0.45, 4, 7, 0.0, "")
    add_lead(27.00, 0.45, 5, 5, 0.0, "")
    add_lead(27.50, 0.45, 4, 10, 0.0, "~")
    add_lead(31.00, 0.45, 5, 8, 0.0, "p")
    add_lead(31.45, 0.45, 5, 5, 0.0, "")
    add_lead(35.00, 0.45, 4, 9, 0.0, "/")
    add_lead(35.45, 0.50, 4, 12, 0.0, "~")
    add_lead(39.00, 0.35, 3, 6, 0.0, "h")
    add_lead(39.35, 0.35, 3, 7, 0.0, "p")
    add_lead(39.70, 0.30, 3, 6, 0.0, "")

    # Verse 2 Fills
    add_lead(43.00, 0.35, 2, 7, 0.0, "")
    add_lead(43.35, 0.35, 3, 5, 0.0, "h")
    add_lead(43.70, 0.30, 3, 6, 0.0, "")
    add_lead(51.00, 0.35, 4, 8, 0.0, "p")
    add_lead(51.35, 0.35, 4, 5, 0.0, "")
    add_lead(51.70, 0.30, 2, 7, 0.0, "")
    add_lead(55.00, 0.45, 3, 7, 2.0, "b")
    add_lead(55.50, 0.45, 4, 5, 0.0, "")

    # === TELECASTER SOLO (Bars 14..17, Beats 56..72) ===
    add_lead(56.00, 0.72, 3, 7, 2.0, "b")
    add_lead(56.75, 0.25, 4, 5, 0.0, "")
    add_lead(57.00, 0.45, 5, 5, 0.0, "")
    add_lead(57.45, 0.28, 4, 8, 0.0, "p")
    add_lead(57.73, 0.27, 4, 5, 0.0, "")
    add_lead(58.00, 0.45, 3, 7, 0.0, "p")
    add_lead(58.45, 0.45, 3, 6, 0.0, "")
    add_lead(58.95, 0.45, 2, 7, 0.0, "")
    add_lead(59.42, 0.28, 4, 5, 0.0, "/")
    add_lead(59.70, 0.28, 4, 7, 0.0, "")

    add_lead(60.00, 0.45, 3, 7, 0.0, "")
    add_lead(60.50, 0.45, 4, 7, 0.0, "")
    add_lead(61.00, 0.45, 5, 8, 0.0, "")
    add_lead(61.45, 0.28, 5, 10, 0.0, "p")
    add_lead(61.73, 0.27, 5, 8, 0.0, "")
    add_lead(62.00, 0.45, 4, 10, 0.0, "")
    add_lead(62.50, 1.40, 4, 13, 2.0, "b")

    add_lead(64.00, 0.45, 5, 12, 0.0, "")
    add_lead(64.50, 0.45, 5, 14, 0.0, "")
    add_lead(65.00, 1.15, 5, 15, 2.0, "b")
    add_lead(66.20, 0.45, 5, 17, 0.0, "~")
    add_lead(66.65, 0.28, 5, 15, 0.0, "p")
    add_lead(66.93, 0.27, 5, 12, 0.0, "")
    add_lead(67.25, 0.35, 4, 12, 0.0, "p")
    add_lead(67.62, 0.35, 4, 10, 0.0, "")

    add_lead(68.00, 0.45, 3, 9, 0.0, "p")
    add_lead(68.48, 0.45, 3, 7, 0.0, "")
    add_lead(69.00, 0.45, 2, 9, 0.0, "\\")
    add_lead(69.48, 0.45, 2, 7, 0.0, "")
    add_lead(70.00, 0.35, 1, 7, 0.0, "")
    add_lead(70.38, 0.30, 2, 5, 0.0, "h")
    add_lead(70.68, 0.32, 2, 6, 0.0, "")
    add_lead(71.02, 0.35, 2, 9, 0.0, "")
    add_lead(71.40, 0.55, 2, 7, 0.0, "~")

    # Bridge Voice-Led 6ths
    for br_b, (f3, f5, f3b, f5b) in [
        (75.0, (7, 8, 9, 10)),
        (79.0, (8, 8, 11, 11)),
        (83.0, (9, 9, 11, 12)),
        (87.0, (13, 12, 14, 12)),
    ]:
        add_lead(br_b, 0.45, 3, f3, 0.0, "")
        add_lead(br_b, 0.45, 5, f5, 0.0, "")
        add_lead(br_b + 0.5, 0.45, 3, f3b, 0.0, "~")
        add_lead(br_b + 0.5, 0.45, 5, f5b, 0.0, "~")

    # Climax Riff Answers
    for cl_b in [91.0, 95.0]:
        add_lead(cl_b, 0.30, 4, 10, 0.0, "")
        add_lead(cl_b + 0.30, 0.30, 5, 9, 0.0, "")
        add_lead(cl_b + 0.60, 0.38, 5, 12, 0.0, "~")
    add_lead(99.0, 0.45, 4, 13, 2.0, "b")
    add_lead(99.5, 0.45, 5, 12, 0.0, "")
    add_lead(103.0, 0.45, 4, 10, 2.0, "b")
    add_lead(103.5, 0.45, 5, 12, 0.0, "")

    # Outro Tag
    for k, (s_hi, f_hi) in enumerate([(4, 7), (4, 5), (4, 3), (4, 5)]):
        add_lead(104.0 + k, 0.65, s_hi, f_hi, 0.0, "")
        add_lead(104.0 + k, 0.65, 5, f_hi - 2 if f_hi >= 5 else 3, 0.0, "")
    add_lead(108.0, 0.40, 4, 10, 0.0, "")
    add_lead(108.4, 0.40, 5, 9, 0.0, "")
    add_lead(108.8, 2.80, 5, 12, 0.0, "~")

    # --- 4. FENDER RHODES ---
    for cb, cd, cname in chords:
        voic = RHODES_VOICINGS[cname]
        if cb < 4.0:
            if abs(cb - 3.0) < 0.1:
                rhodes.append((cb, 0.9, voic, 0.72, cname))
            continue
        vel = 0.85 if (cb % 4.0 == 0.0) else 0.70
        rhodes.append((cb, min(cd, 1.4), voic, vel, cname))
        if cd >= 3.5:
            rhodes.append((cb + 1.5, 0.65, voic, 0.65, cname))
            rhodes.append((cb + 2.5, 0.75, [n + 12 for n in voic[:2]], 0.62, cname + "↑"))
            rhodes.append((cb + 3.25, 0.65, voic, 0.72, cname))

    # --- 5. BASS GUITAR ---
    def add_bass(b: float, dur: float, m: int, slide_from: Optional[int] = None, vel: float = 0.88):
        bass.append((b, dur, m, slide_from, vel))

    add_bass(3.5, 0.48, 40, slide_from=38, vel=0.82)
    for bar in range(1, NUM_BARS):
        b = bar * 4.0
        if bar == 27:
            add_bass(b, 3.8, 33, slide_from=31, vel=0.98)
            break
        if bar == 26:
            for k, m in enumerate([38, 36, 43, 33]):
                add_bass(b + k, 0.85, m, vel=0.95)
            continue
        if bar == 13:
            for k, m in enumerate([45, 43, 42, 40]):
                add_bass(b + k, 0.85, m, vel=0.92)
            continue
        if bar in [5, 6, 7, 15, 18, 24]:
            for sb, m, v in [(0.0,38,0.92),(1.0,38,0.75),(1.5,42,0.84),(2.5,45,0.86),(3.0,48,0.84),(3.5,45,0.78)]:
                add_bass(b + sb, 0.85 if sb in (0.0, 1.5) else 0.45, m, vel=v)
        elif bar == 19:
            for sb, m, v in [(0.0,39,0.90),(1.5,42,0.84),(2.5,45,0.86),(3.5,47,0.82)]:
                add_bass(b + sb, 0.85 if sb < 3 else 0.45, m, vel=v)
        elif bar == 20:
            for sb, m, v in [(0.0,40,0.92),(1.5,45,0.86),(2.5,44,0.82),(3.5,40,0.82)]:
                add_bass(b + sb, 0.85 if sb < 3 else 0.45, m, vel=v)
        elif bar in [8, 17, 21, 25]:
            for sb, m, v in [(0.0,40,0.94),(1.0,40,0.78),(1.5,44,0.85),(2.5,47,0.86),(3.0,50,0.86),(3.5,47,0.80)]:
                add_bass(b + sb, 0.85 if sb in (0.0, 1.5) else 0.45, m, vel=v)
        else:
            for sb, m, v in [(0.0,33,0.94),(1.0,45,0.80),(1.5,33,0.86),(2.5,43,0.82),(3.0,45,0.86),(3.5,40,0.80)]:
                add_bass(b + sb, 0.85 if sb in (0.0, 1.5) else 0.45, m, vel=v)

    # --- 6. DRUMS ---
    for k in range(4):
        drums.append((float(k), "STICK", 0.85))
    drums.append((3.75, "SNARE", 0.72))
    for bar in range(1, NUM_BARS):
        b = bar * 4.0
        if bar == 27:
            drums.extend([(b, "CRASH", 1.0), (b, "KICK", 1.0)])
            break
        is_big = bar in [6, 7, 8, 9, 14, 15, 16, 17, 22, 23, 24, 25, 26]
        if bar in [1, 6, 10, 14, 18, 22, 26]:
            drums.append((b, "CRASH", 0.95))
        if bar == 26:
            for k in range(4):
                drums.extend([(b + k, "KICK", 0.98), (b + k, "CRASH" if k == 0 else "HHO", 0.90)])
            drums.extend([
                (b + 1.0, "SNARE", 0.92), (b + 3.0, "SNARE", 0.95),
                (b + 3.25, "TOM1", 0.85), (b + 3.50, "TOM2", 0.88), (b + 3.75, "TOM3", 0.92)
            ])
            continue
        top_piece = "RIDE" if (14 <= bar <= 17 or 22 <= bar <= 25) else ("HHO" if is_big else "HHC")
        for step in range(8):
            sb = b + step * 0.5
            if step == 0 and bar in [1, 6, 10, 14, 18, 22]:
                continue
            drums.append((sb, top_piece if (top_piece != "HHO" or step % 2 == 0) else "HHC",
                          0.88 if step % 2 == 0 else 0.68))
        drums.extend([
            (b + 0.0, "KICK", 0.96), (b + 1.0, "SNARE", 0.92),
            (b + 1.5, "KICK", 0.85), (b + 2.5, "KICK", 0.88), (b + 3.0, "SNARE", 0.94)
        ])
        if is_big:
            drums.extend([(b + 3.5, "KICK", 0.78), (b + 1.75, "GHOST", 0.42)])
        if bar in [5, 9, 13, 17, 21, 25]:
            drums.extend([(b + 3.25, "SNARE", 0.80), (b + 3.50, "TOM1", 0.85), (b + 3.75, "TOM2", 0.90)])

    # --- 7. DUAL VOCALS (100% Original Lyrics & Melodies) ---
    def add_phrase(vid: int, pid: int, items: list):
        for it in items:
            b, d, m, syl, v0, v1, cp, cs = it
            vocals.append((b, d, m, syl, vid, v0, v1, cp, cs, pid))

    add_phrase(1, 1, [
        (8.0,  0.45, 69, "Got",   "AA", None, "G",  "T"),
        (8.5,  0.40, 69, "a",     "AH", None, "",   ""),
        (9.0,  0.45, 73, "good",  "UH", None, "G",  "D"),
        (9.5,  0.45, 74, "new",   "UW", None, "N",  ""),
        (10.0, 0.45, 74, "fee-",  "IY", None, "F",  ""),
        (10.5, 0.55, 73, "ling,", "IH", None, "L", ""),
        (11.25,0.45, 71, "bur-",  "ER", None, "B",  ""),
        (11.75,0.45, 69, "ning",  "IH", None, "N",  ""),
        (12.25,0.55, 73, "bright","AY", "IY", "B", "T"),
        (12.85,0.40, 71, "in-",   "IH", None, "",   ""),
        (13.25,0.95, 69, "side!", "AY", "IY", "S", "D"),
    ])
    add_phrase(1, 2, [
        (14.5, 0.45, 73, "Roof-", "UW", None, "R", "F"),
        (15.0, 0.45, 73, "top",   "AA", None, "T", "P"),
        (15.5, 0.45, 73, "wind",  "IH", None, "W", "D"),
        (16.0, 0.40, 73, "is",    "IH", None, "",  "S"),
        (16.5, 0.45, 73, "blo-",  "OW", None, "B", ""),
        (17.0, 0.55, 71, "wing,", "IH", None, "W", ""),
        (17.75,0.40, 69, "no-",   "AH", None, "N", ""),
        (18.25,0.40, 69, "thing", "IH", None, "TH",""),
        (18.75,0.45, 71, "left",  "EH", None, "L", "T"),
        (19.25,0.40, 73, "to",    "UW", None, "T", ""),
        (19.75,1.25, 76, "hide!", "AY", "IY", "H", "D"),
    ])
    add_phrase(1, 3, [
        (21.5, 0.45, 72, "Oh",    "OW", None, "",  ""),
        (22.0, 0.65, 74, "yeah,", "AE", None, "Y", ""),
        (22.75,0.40, 72, "it",    "IH", None, "",  "T"),
        (23.25,0.65, 74, "feels", "IY", None, "F", "S"),
        (23.95,0.45, 72, "so",    "OW", None, "S", ""),
        (24.45,0.95, 74, "right!","AY", "IY", "R", "T"),
    ])
    add_phrase(1, 4, [
        (25.5, 0.45, 74, "All",   "AO", None, "",  ""),
        (26.0, 0.45, 74, "these", "IY", None, "TH","S"),
        (26.5, 0.45, 76, "chil-", "IH", None, "CH",""),
        (27.0, 0.45, 74, "ly",    "IY", None, "L", ""),
        (27.5, 0.55, 72, "mor-",  "AO", None, "M", ""),
        (28.1, 0.70, 74, "nings,","IH", None, "N", "S"),
        (29.0, 0.45, 74, "wai-",  "EY", "IY", "W", ""),
        (29.5, 0.45, 74, "ting",  "IH", None, "T", ""),
        (30.0, 0.40, 72, "for",   "AO", None, "F", ""),
        (30.45,0.40, 72, "the",   "AH", None, "TH",""),
        (30.9, 0.65, 74, "sun",   "AH", None, "S", ""),
        (31.6, 0.40, 74, "to",    "UW", None, "T", ""),
        (32.0, 1.15, 76, "shine!","AY", "IY", "SH",""),
    ])
    add_phrase(1, 5, [
        (33.5, 0.45, 76, "Turn",  "ER", None, "T", ""),
        (34.0, 0.45, 74, "the",   "AH", None, "TH",""),
        (34.5, 0.45, 71, "amps",  "AE", None, "",  "S"),
        (35.0, 0.40, 71, "to",    "UW", None, "T", ""),
        (35.5, 0.45, 74, "e-",    "IH", None, "",  ""),
        (36.0, 0.55, 73, "le-",   "EH", None, "L", ""),
        (36.6, 0.65, 69, "ven,",  "EH", None, "V", ""),
        (37.5, 0.40, 71, "let",   "EH", None, "L", "T"),
        (38.0, 0.40, 73, "it",    "IH", None, "",  "T"),
        (38.5, 0.95, 76, "chime!","AY", "IY", "CH",""),
    ])
    add_phrase(2, 6, [
        (40.0, 0.45, 64, "Ev-",   "EH", None, "",  ""),
        (40.5, 0.45, 64, "ery",   "IY", None, "R", ""),
        (41.0, 0.45, 67, "win-",  "IH", None, "W", ""),
        (41.5, 0.45, 66, "ter",   "ER", None, "T", ""),
        (42.0, 0.50, 69, "sha-",  "AE", None, "SH",""),
        (42.5, 0.55, 66, "dow",   "OW", None, "D", ""),
        (43.25,0.45, 64, "had",   "AE", None, "H", "D"),
        (43.75,0.45, 67, "to",    "UW", None, "T", ""),
        (44.25,0.65, 69, "fade",  "EY", "IY", "F", "D"),
        (45.0, 0.45, 67, "a-",    "AH", None, "",  ""),
        (45.5, 0.85, 64, "way!",  "EY", "IY", "W", ""),
    ])
    add_phrase(2, 7, [
        (46.5, 0.45, 64, "Ev-",   "EH", None, "",  ""),
        (47.0, 0.45, 64, "ery",   "IY", None, "R", ""),
        (47.5, 0.45, 67, "bro-",  "OW", None, "B", ""),
        (48.0, 0.45, 67, "ken",   "EH", None, "K", ""),
        (48.5, 0.55, 69, "chord", "AO", None, "K", "D"),
        (49.25,0.45, 69, "turned","ER", None, "T", "D"),
        (49.75,0.45, 67, "in-",   "IH", None, "",  ""),
        (50.25,0.45, 64, "to",    "UW", None, "T", ""),
        (50.75,0.50, 67, "pure",  "UW", None, "P", ""),
        (51.35,1.00, 69, "gold!", "OW", None, "G", "D"),
    ])
    add_phrase(2, 8, [
        (52.5, 0.45, 69, "Ne-",   "EH", None, "N", ""),
        (53.0, 0.45, 67, "ver",   "ER", None, "V", ""),
        (53.5, 0.55, 67, "felt",  "EH", None, "F", "T"),
        (54.2, 0.55, 66, "so",    "OW", None, "S", ""),
        (55.0, 0.90, 68, "bold!", "OW", None, "B", "D"),
    ])
    add_phrase(1, 9, [
        (72.0, 0.45, 72, "Look",  "UH", None, "L", "K"),
        (72.5, 0.45, 72, "a-",    "AH", None, "",  ""),
        (73.0, 0.55, 74, "cross", "AO", None, "K", "S"),
        (73.6, 0.45, 74, "the",   "AH", None, "TH",""),
        (74.1, 0.55, 76, "sky-",  "AY", "IY", "S", ""),
        (74.7, 0.85, 74, "line,", "AY", "IY", "L", ""),
        (76.0, 0.45, 75, "hear",  "IY", None, "H", ""),
        (76.5, 0.45, 75, "the",   "AH", None, "TH",""),
        (77.0, 0.55, 76, "ci-",   "IH", None, "S", ""),
        (77.6, 0.45, 75, "ty",    "IY", None, "T", ""),
        (78.1, 1.10, 74, "hum!",  "AH", None, "H", ""),
    ])
    add_phrase(1, 10, [
        (80.0, 0.45, 73, "No-",   "AH", None, "N", ""),
        (80.5, 0.45, 73, "thing", "IH", None, "TH",""),
        (81.0, 0.55, 76, "left",  "EH", None, "L", "T"),
        (81.6, 0.45, 76, "to",    "UW", None, "T", ""),
        (82.1, 0.50, 73, "wor-",  "ER", None, "W", ""),
        (82.65,0.75, 73, "ry,",   "IY", None, "R", ""),
        (84.0, 0.45, 74, "bet-",  "EH", None, "B", "T"),
        (84.5, 0.45, 74, "ter",   "ER", None, "T", ""),
        (85.0, 0.65, 76, "days",  "EY", "IY", "D", "S"),
        (85.75,0.50, 74, "have",  "AE", None, "H", ""),
        (86.35,1.25, 76, "come!", "AH", None, "K", ""),
    ])
    add_phrase(1, 11, [
        (88.0, 0.50, 73, "Got",   "AA", None, "G", "T"),
        (88.5, 0.45, 73, "that",  "AE", None, "TH","T"),
        (89.0, 0.50, 73, "good",  "UH", None, "G", "D"),
        (89.5, 0.50, 74, "new",   "UW", None, "N", ""),
        (90.0, 0.60, 74, "fee-",  "IY", None, "F", ""),
        (90.65,0.75, 73, "ling,", "IH", None, "L", ""),
        (92.0, 0.50, 76, "shi-",  "AY", "IY", "SH",""),
        (92.5, 0.50, 73, "ning",  "IH", None, "N", ""),
        (93.0, 0.50, 73, "in",    "IH", None, "",  ""),
        (93.5, 0.45, 74, "the",   "AH", None, "TH",""),
        (94.0, 1.35, 73, "sun!",  "AH", None, "S", ""),
    ])
    add_phrase(1, 12, [
        (96.0, 0.65, 74, "Oh",    "OW", None, "",  ""),
        (96.75,0.85, 76, "yeah,", "AE", None, "Y", ""),
        (98.0, 0.45, 74, "the",   "AH", None, "TH",""),
        (98.5, 0.50, 76, "mu-",   "UW", None, "M", ""),
        (99.0, 0.55, 74, "sic's", "IH", None, "S", "S"),
        (100.0,0.55, 74, "just",  "AH", None, "J", "T"),
        (100.6,0.55, 71, "be-",   "IY", None, "B", ""),
        (101.2,1.65, 76, "gun!",  "AH", None, "G", ""),
    ])
    add_phrase(2, 13, [
        (88.0, 0.50, 64, "Ev-",   "EH", None, "",  ""),
        (88.5, 0.45, 64, "ery",   "IY", None, "R", ""),
        (89.0, 0.50, 66, "sha-",  "AE", None, "SH",""),
        (89.5, 0.50, 69, "dow",   "OW", None, "D", ""),
        (90.0, 0.60, 69, "fa-",   "EY", "IY", "F", ""),
        (90.65,0.75, 64, "ded,",  "IH", None, "D", "D"),
        (92.0, 0.50, 69, "ev-",   "EH", None, "",  ""),
        (92.5, 0.50, 67, "ery",   "IY", None, "R", ""),
        (93.0, 0.50, 66, "bat-",  "AE", None, "B", "T"),
        (93.5, 0.45, 66, "tle",   "AH", None, "T", ""),
        (94.0, 1.35, 69, "won!",  "AH", None, "W", ""),
    ])
    add_phrase(2, 14, [
        (96.0, 0.55, 66, "Sing",  "IH", None, "S", ""),
        (96.6, 0.50, 66, "it",    "IH", None, "",  "T"),
        (97.15,0.55, 69, "out",   "AW", "UW", "",  "T"),
        (97.75,0.85, 69, "loud,", "AW", "UW", "L", "D"),
        (98.75,0.50, 66, "yeah",  "AE", None, "Y", ""),
        (99.3, 0.45, 66, "we're", "IY", None, "W", ""),
        (100.0,0.55, 68, "ri-",   "AY", "IY", "R", ""),
        (100.6,0.55, 68, "ding",  "IH", None, "D", ""),
        (101.2,1.65, 68, "on!",   "AO", None, "",  ""),
    ])

    return {
        "chords": chords, "rhythm": rhythm, "lead": lead,
        "rhodes": rhodes, "bass": bass, "drums": drums, "vocals": vocals
    }


# ==============================================================================
# 4. MASTER DSP SYNTHESIZERS (GUITARS, RHODES, BASS, DRUMS, DUAL VOCALS)
# ==============================================================================
VOWELS = {
    "AA": (730, 1090, 2440, 85, 110, 170, 1.0, 0.55, 0.22),
    "AE": (660, 1720, 2410, 85, 120, 170, 1.0, 0.65, 0.25),
    "AH": (620, 1220, 2450, 85, 110, 165, 1.0, 0.55, 0.22),
    "AO": (570,  840, 2410, 80,  95, 160, 1.0, 0.45, 0.18),
    "EH": (530, 1840, 2480, 80, 125, 170, 1.0, 0.65, 0.28),
    "ER": (490, 1350, 1690, 80, 110, 150, 1.0, 0.50, 0.35),
    "EY": (440, 2000, 2550, 75, 130, 180, 1.0, 0.70, 0.30),
    "IH": (400, 1980, 2550, 70, 125, 180, 1.0, 0.62, 0.26),
    "IY": (290, 2280, 2950, 65, 135, 190, 1.0, 0.58, 0.28),
    "OW": (460,  860, 2380, 75,  95, 160, 1.0, 0.48, 0.18),
    "UH": (440, 1020, 2240, 75, 100, 160, 1.0, 0.45, 0.18),
    "UW": (310,  870, 2240, 70,  95, 160, 1.0, 0.38, 0.16),
    "AY": (720, 1240, 2450, 85, 115, 170, 1.0, 0.58, 0.24),
    "AW": (710, 1100, 2420, 85, 110, 170, 1.0, 0.52, 0.22),
}


def add_mono(bus: np.ndarray, sig: np.ndarray, t_start: float):
    i0 = int(round(t_start * SR))
    if i0 >= len(bus):
        return
    if i0 < 0:
        sig = sig[-i0:]
        i0 = 0
    take = min(len(sig), len(bus) - i0)
    if take > 0:
        bus[i0:i0 + take] += sig[:take]


def add_pan(mix_l: np.ndarray, mix_r: np.ndarray, sig: np.ndarray, t_start: float, pan: float = 0.0):
    i0 = int(round(t_start * SR))
    if i0 >= len(mix_l):
        return
    if i0 < 0:
        sig = sig[-i0:]
        i0 = 0
    take = min(len(sig), len(mix_l) - i0)
    if take <= 0:
        return
    gl = math.cos((pan + 1.0) * math.pi / 4.0)
    gr = math.sin((pan + 1.0) * math.pi / 4.0)
    mix_l[i0:i0 + take] += sig[:take] * gl
    mix_r[i0:i0 + take] += sig[:take] * gr


def make_cab_ir(n: int = 2048, bright: float = 1.0, mid_bump_hz: float = 2450.0) -> np.ndarray:
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    hp = (freqs / 82.0) ** 2 / (1.0 + (freqs / 82.0) ** 2)
    lp = 1.0 / (1.0 + (freqs / (5000.0 * bright)) ** 4)
    body = 1.0 + 0.32 * np.exp(-((freqs - 135.0) / 55.0) ** 2)
    dip = 1.0 - 0.24 * np.exp(-((freqs - 420.0) / 145.0) ** 2)
    pres = 1.0 + (0.50 * bright) * np.exp(-((freqs - mid_bump_hz) / 720.0) ** 2)
    mag = hp * lp * body * dip * pres
    ir = np.fft.irfft(mag, n)
    ir = np.roll(ir, n // 2) * np.hanning(n)
    ir /= (np.sum(np.abs(ir)) * 0.36 + 1e-8)
    return ir.astype(np.float32)


def convolve_fft(sig: np.ndarray, ir: np.ndarray) -> np.ndarray:
    n = len(sig) + len(ir) - 1
    nfft = 1 << (n - 1).bit_length()
    out = np.fft.irfft(np.fft.rfft(sig, nfft) * np.fft.rfft(ir, nfft), nfft)
    d = len(ir) // 2
    return out[d:d + len(sig)].astype(np.float32)


def amp_compress(bus: np.ndarray, drive: float = 3.0, thresh: float = 0.07) -> np.ndarray:
    k = int(0.025 * SR)
    env = np.sqrt(np.convolve(bus * bus, np.ones(k, dtype=np.float32) / k, mode="same") + 1e-6)
    gain = np.minimum(1.0, thresh / (env + 1e-6)) ** 0.55
    comp = bus * gain * 2.2
    return (np.tanh(drive * (comp + 0.08 * comp * comp)) - np.tanh(drive * 0.08 * comp * comp)).astype(np.float32)


def apply_master_eq(sig: np.ndarray) -> np.ndarray:
    n = len(sig)
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    sub_hp = (freqs / 38.0) ** 2 / (1.0 + (freqs / 38.0) ** 2)
    sub_trim = 10.0 ** (-2.2 * np.exp(-((freqs - 65.0) / 30.0) ** 2) / 20.0)
    pres_boost = 10.0 ** (5.2 * np.exp(-((freqs - 2300.0) / 1150.0) ** 2) / 20.0)
    air_shelf = 10.0 ** ((8.5 * (freqs ** 2) / (freqs ** 2 + 4000.0 ** 2)) / 20.0)
    hf_lp = 1.0 / (1.0 + (freqs / 15000.0) ** 4)
    curve = sub_hp * sub_trim * pres_boost * air_shelf * hf_lp
    return np.fft.irfft(np.fft.rfft(sig) * curve, n).astype(np.float32)


def synth_guitar_note(f_curve, dur: float, amp: float = 0.22, brightness: float = 0.74,
                      pick_pos: float = 0.18, hammer_on: bool = False,
                      sustain: float = 0.9972, seed: int = 42) -> np.ndarray:
    n = int(round(dur * SR))
    if n < 64:
        return np.zeros(max(1, n), dtype=np.float32)
    f0 = float(f_curve[0])
    period_f = SR / max(30.0, f0) - (1.0 - brightness)
    N = max(2, int(math.floor(period_f)))
    frac = period_f - N
    n_ks = int(n * 1.32) + N + 8
    rng = np.random.default_rng(seed)
    noise = rng.uniform(-1.0, 1.0, N).astype(np.float64)
    for _ in range(2):
        noise = 0.5 * noise + 0.5 * np.roll(noise, 1)
    comb_shift = max(1, int(round(pick_pos * N)))
    noise = noise - 0.60 * np.roll(noise, comb_shift)
    if hammer_on:
        for _ in range(4):
            noise = 0.5 * noise + 0.5 * np.roll(noise, 1)
    noise *= np.hanning(N) * 0.45 + 0.55

    ks = np.zeros(n_ks, dtype=np.float64)
    buf = noise.copy()
    decay = sustain if f0 < 200 else (sustain - 0.0009 if f0 < 400 else sustain - 0.0018)
    b0 = brightness
    b1 = 1.0 - b0
    idx = 0
    while idx < n_ks:
        take = min(N, n_ks - idx)
        flt = decay * (b0 * buf + b1 * np.roll(buf, 1))
        ks[idx:idx + take] = flt[:take]
        buf = (1.0 - frac) * flt + frac * np.roll(flt, 1)
        idx += take

    rate = np.asarray(f_curve, dtype=np.float64) / max(30.0, f0)
    if len(rate) != n:
        rate = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(rate)), rate)
    pos = np.clip(np.cumsum(rate), 0.0, n_ks - 1.001)
    out = np.interp(pos, np.arange(n_ks), ks)
    atk = min(int((0.014 if hammer_on else 0.003) * SR), n)
    if atk > 1:
        out[:atk] *= np.linspace(0.0, 1.0, atk)
    rel = min(int(0.055 * SR), n // 3)
    if rel > 1:
        out[-rel:] *= np.linspace(1.0, 0.0, rel)
    pk = np.max(np.abs(out)) + 1e-8
    return (out / pk * amp).astype(np.float32)


def synth_rhodes(freq_hz: float, dur: float, vel: float = 0.8, amp: float = 0.085) -> np.ndarray:
    n = int(round(dur * SR))
    if n < 32:
        return np.zeros(max(1, n), dtype=np.float32)
    t = np.linspace(0.0, dur, n, endpoint=False)
    w = 2.0 * np.pi * freq_hz * t
    tau1 = 1.85 * (300.0 / max(110.0, freq_hz)) ** 0.35
    tone = (
        1.00 * np.sin(w) * np.exp(-t / tau1)
        + (0.28 + 0.22 * vel) * np.sin(2.0 * w) * np.exp(-t / (tau1 * 0.48))
        + (0.10 + 0.14 * vel) * np.sin(3.0 * w) * np.exp(-t / (tau1 * 0.25))
    )
    tine_fm = np.sin(w + (1.4 * vel) * np.exp(-t / 0.032) * np.sin(w * 7.0))
    tine_bell = (0.24 * vel) * np.sin(w * 7.0 + 0.3) * np.exp(-t / 0.045)
    tine_click = (0.12 * vel) * np.sin(2.0 * np.pi * 2400.0 * t) * np.exp(-t / 0.004)
    sig = 0.72 * tone + 0.28 * tine_fm * np.exp(-t / (tau1 * 0.7)) + tine_bell + tine_click
    bark = 1.0 + 1.4 * vel
    sig = np.tanh(bark * sig) / math.tanh(bark)
    atk = min(int(0.004 * SR), n)
    if atk > 1:
        sig[:atk] *= np.linspace(0.0, 1.0, atk)
    rel = min(int(0.055 * SR), n // 3)
    if rel > 1:
        sig[-rel:] *= np.linspace(1.0, 0.0, rel)
    return (sig * amp).astype(np.float32)


def synth_bass(freq_hz: float, dur: float, vel: float = 0.85,
               amp: float = 0.34, slide_from_hz: Optional[float] = None) -> np.ndarray:
    n = int(round(dur * SR))
    if n < 32:
        return np.zeros(max(1, n), dtype=np.float32)
    t = np.linspace(0.0, dur, n, endpoint=False)
    if slide_from_hz is not None:
        f_t = slide_from_hz + (freq_hz - slide_from_hz) * np.clip(t / 0.09, 0.0, 1.0)
        ph = 2.0 * np.pi * np.cumsum(f_t) / SR
    else:
        ph = 2.0 * np.pi * freq_hz * t
    sig = (
        0.92 * np.sin(ph) * np.exp(-t / 1.40)
        + 0.60 * np.sin(2.0 * ph) * np.exp(-t / 0.65)
        + 0.30 * np.sin(3.0 * ph) * np.exp(-t / 0.36)
        + 0.14 * np.sin(4.0 * ph) * np.exp(-t / 0.16)
    )
    rng = np.random.default_rng(int(freq_hz * 10))
    pn = min(int(0.018 * SR), n)
    pluck = rng.normal(0.0, 1.0, pn)
    pluck = np.convolve(pluck, np.ones(10) / 10.0, mode="same") * np.exp(-np.linspace(0, 6.5, pn))
    sig[:pn] += pluck * 0.28 * vel
    sig = np.tanh(1.65 * sig) / math.tanh(1.65)
    atk = min(int(0.005 * SR), n)
    if atk > 1:
        sig[:atk] *= np.linspace(0.0, 1.0, atk)
    rel = min(int(0.035 * SR), n // 3)
    if rel > 1:
        sig[-rel:] *= np.linspace(1.0, 0.0, rel)
    pk = np.max(np.abs(sig)) + 1e-8
    return (sig / pk * amp * vel).astype(np.float32)


def synth_kick(vel: float = 1.0, amp: float = 0.42) -> np.ndarray:
    dur = 0.30
    n = int(dur * SR)
    t = np.linspace(0.0, dur, n, endpoint=False)
    f_t = 48.0 + 115.0 * np.exp(-t / 0.022) + 22.0 * np.exp(-t / 0.08)
    body = np.sin(2.0 * np.pi * np.cumsum(f_t) / SR) * np.exp(-t / 0.11)
    beater = np.sin(2.0 * np.pi * 1750.0 * t) * np.exp(-t / 0.0035) * 0.32
    sig = np.tanh(1.4 * (body + beater))
    sig[-400:] *= np.linspace(1.0, 0.0, 400)
    return (sig * amp * vel).astype(np.float32)


def synth_snare(vel: float = 1.0, amp: float = 0.36, seed: int = 7) -> np.ndarray:
    dur = 0.28
    n = int(dur * SR)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(seed)
    f_shell = 185.0 + 95.0 * np.exp(-t / 0.014)
    shell = (
        0.72 * np.sin(2.0 * np.pi * np.cumsum(f_shell) / SR) * np.exp(-t / 0.068)
        + 0.35 * np.sin(2.0 * np.pi * 318.0 * t) * np.exp(-t / 0.042)
    )
    noise = rng.normal(0.0, 1.0, n)
    wire_hp = noise - np.convolve(noise, np.ones(7) / 7.0, mode="same")
    wire = np.convolve(wire_hp, np.ones(3) / 3.0, mode="same") * np.exp(-t / 0.085)
    sig = np.tanh(1.38 * (0.48 * shell + 0.78 * wire))
    sig[-500:] *= np.linspace(1.0, 0.0, 500)
    return (sig * amp * vel).astype(np.float32)


def synth_cymbal(kind: str = "HHC", vel: float = 0.8, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "STICK":
        n = int(0.055 * SR)
        t = np.linspace(0, 0.055, n, endpoint=False)
        sig = (np.sin(2.0 * np.pi * 1850 * t) + 0.5 * np.sin(2.0 * np.pi * 3120 * t)) * np.exp(-t / 0.0045)
        sig += rng.normal(0, 0.3, n) * np.exp(-t / 0.003)
        return (sig / (np.max(np.abs(sig)) + 1e-8) * 0.26 * vel).astype(np.float32)
    dur = {"HHC": 0.09, "HHO": 0.45, "RIDE": 0.70, "CRASH": 1.85}[kind]
    n = int(dur * SR)
    t = np.linspace(0, dur, n, endpoint=False)
    freqs = [287.0, 431.0, 563.0, 742.0, 991.0, 1340.0] if kind != "RIDE" else [412.0, 628.0, 940.0, 1480.0]
    metal = np.zeros(n, dtype=np.float64)
    for f in freqs:
        mod = 2.2 * np.sin(2.0 * np.pi * (f * 1.41) * t + rng.uniform(0, 6.28))
        metal += np.sin(2.0 * np.pi * (f * 5.8) * t + mod)
    metal /= len(freqs)
    noise = rng.normal(0, 1, n)
    raw = 0.50 * metal + 0.50 * noise
    hp = raw - np.convolve(raw, np.ones(4) / 4.0, mode="same")
    tau = {"HHC": 0.022, "HHO": 0.16, "RIDE": 0.28, "CRASH": 0.65}[kind]
    env = np.exp(-t / tau)
    if kind == "RIDE":
        hp = hp * 0.75 + np.sin(2.0 * np.pi * 1880 * t) * np.exp(-t / 0.12) * 0.36
    atk = min(int(0.0025 * SR), n)
    env[:atk] *= np.linspace(0, 1, atk)
    sig = hp * env
    gain = {"HHC": 0.16, "HHO": 0.21, "RIDE": 0.20, "CRASH": 0.26}[kind]
    return (sig / (np.max(np.abs(sig)) + 1e-8) * gain * vel).astype(np.float32)


def synth_tom(kind: str = "TOM1", vel: float = 0.85) -> np.ndarray:
    dur = 0.38
    n = int(dur * SR)
    t = np.linspace(0, dur, n, endpoint=False)
    f_hi, f_lo = {"TOM1": (195.0, 118.0), "TOM2": (150.0, 92.0), "TOM3": (112.0, 66.0)}[kind]
    f_t = f_lo + (f_hi - f_lo) * np.exp(-t / 0.045)
    sig = np.sin(2.0 * np.pi * np.cumsum(f_t) / SR) * np.exp(-t / 0.14)
    sig += 0.24 * np.sin(2.0 * np.pi * 1200 * t) * np.exp(-t / 0.004)
    sig = np.tanh(1.3 * sig)
    sig[-400:] *= np.linspace(1.0, 0.0, 400)
    return (sig * 0.32 * vel).astype(np.float32)


def synth_vocal_syllable(f0_hz: float, dur: float, vowel: str = "AA",
                         vowel_end: Optional[str] = None, amp: float = 0.28,
                         voice_color: float = 1.0, vib_rate: float = 5.4,
                         vib_depth_cents: float = 22.0, scoop_cents: float = -125.0,
                         cons_pre: str = "", cons_post: str = "", seed: int = 1) -> np.ndarray:
    n = int(round(dur * SR))
    if n < 64:
        return np.zeros(max(1, n), dtype=np.float32)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(seed)

    scoop_env = np.exp(-t / 0.036)
    vib_env = np.clip((t - 0.11) / 0.16, 0.0, 1.0)
    drift = 4.0 * np.sin(2.0 * np.pi * 0.9 * t + seed)
    cents = scoop_cents * scoop_env + vib_depth_cents * vib_env * np.sin(2.0 * np.pi * vib_rate * t) + drift
    f0_t = f0_hz * (2.0 ** (cents / 1200.0))

    v0 = VOWELS.get(vowel, VOWELS["AA"])
    v1 = VOWELS.get(vowel_end, v0) if vowel_end else v0
    glide = np.clip((t - dur * 0.35) / max(0.04, dur * 0.55), 0.0, 1.0)
    glide = 0.5 - 0.5 * np.cos(np.pi * glide)

    F1 = (v0[0] + (v1[0] - v0[0]) * glide) * voice_color
    F2 = (v0[1] + (v1[1] - v0[1]) * glide) * voice_color
    F3 = (v0[2] + (v1[2] - v0[2]) * glide) * voice_color
    BW1, BW2, BW3 = v0[3], v0[4], v0[5]
    G1, G2, G3 = v0[6], v0[7], v0[8]

    phase = 2.0 * np.pi * np.cumsum(f0_t) / SR
    sig = np.zeros(n, dtype=np.float64)
    max_h = min(26, int(7500.0 / max(80.0, f0_hz)))
    for h in range(1, max_h + 1):
        fh = h * f0_t
        glottal = 1.0 / (h ** 1.28)
        r1 = G1 / (1.0 + ((fh - F1) / BW1) ** 2)
        r2 = G2 / (1.0 + ((fh - F2) / BW2) ** 2)
        r3 = G3 / (1.0 + ((fh - F3) / BW3) ** 2)
        spec_env = (0.18 if h == 1 else 0.0) + r1 + r2 + r3
        aa = 1.0 / (1.0 + (fh / 5400.0) ** 4)
        sig += (glottal * spec_env * aa) * np.sin(h * phase)

    breath = rng.normal(0.0, 1.0, n)
    breath = np.convolve(breath, np.ones(7) / 7.0, mode="same") - np.convolve(breath, np.ones(29) / 29.0, mode="same")
    sig += breath * 0.045 * (np.max(np.abs(sig)) + 1e-8)

    atk = min(int(0.024 * SR), n // 4)
    rel = min(int(0.045 * SR), n // 3)
    env = np.ones(n, dtype=np.float64)
    if atk > 1:
        env[:atk] = np.sin(np.linspace(0, np.pi / 2, atk)) ** 2
    if rel > 1:
        env[-rel:] = np.cos(np.linspace(0, np.pi / 2, rel)) ** 2
    sig *= env

    pk_ref = np.max(np.abs(sig)) + 1e-6
    if cons_pre in ("S", "SH", "F", "H"):
        cn = min(int(0.045 * SR), n // 3)
        cnoise = rng.normal(0.0, 1.0, cn)
        if cons_pre == "S":
            cnoise = cnoise - np.convolve(cnoise, np.ones(5) / 5.0, mode="same")
            c_gain = 0.14
        elif cons_pre == "SH":
            cnoise = np.convolve(cnoise, np.ones(4) / 4.0, mode="same") - np.convolve(cnoise, np.ones(11) / 11.0, mode="same")
            c_gain = 0.16
        else:
            cnoise = np.convolve(cnoise, np.ones(9) / 9.0, mode="same")
            c_gain = 0.10
        sig[:cn] += cnoise * np.hanning(cn) * c_gain * pk_ref
    elif cons_pre in ("T", "K", "P", "B", "D", "G"):
        cn = min(int(0.018 * SR), n // 5)
        burst = rng.normal(0.0, 1.0, cn) * np.exp(-np.linspace(0, 6, cn))
        if cons_pre in ("T", "D"):
            burst = burst - np.convolve(burst, np.ones(4) / 4.0, mode="same")
        elif cons_pre in ("P", "B"):
            burst = np.convolve(burst, np.ones(15) / 15.0, mode="same")
        sig[:cn] += burst * 0.15 * pk_ref

    if cons_post in ("T", "S", "D"):
        cn = min(int(0.030 * SR), n // 4)
        burst = rng.normal(0.0, 1.0, cn) * np.hanning(cn)
        burst = burst - np.convolve(burst, np.ones(5) / 5.0, mode="same")
        sig[-cn:] += burst * 0.10 * pk_ref

    pk = np.max(np.abs(sig)) + 1e-8
    sig = np.tanh(1.5 * (sig / pk))
    sig /= (np.max(np.abs(sig)) + 1e-8)
    return (sig * amp).astype(np.float32)


def compute_vu_matrix(stems: List[np.ndarray]) -> np.ndarray:
    """Computes smooth 0..1 per-frame RMS VU meters directly from the 6 audio stems."""
    vu = np.zeros((6, TOTAL_FRAMES), dtype=np.float32)
    hop = SR // FPS
    for si, arr in enumerate(stems):
        nz = np.abs(arr) > 1e-4
        ref = float(np.percentile(np.abs(arr[nz]), 92)) if np.any(nz) else 0.15
        ref = max(0.03, ref)
        prev = 0.0
        for fi in range(TOTAL_FRAMES):
            i0 = fi * hop
            chunk = arr[i0:i0 + hop]
            rms = float(np.sqrt(np.mean(chunk * chunk))) if len(chunk) else 0.0
            lvl = min(1.0, rms / ref)
            prev = lvl if lvl > prev else prev * 0.82 + lvl * 0.18
            vu[si, fi] = prev
    return vu


def build_full_audio(score: Dict[str, list], tmpdir: str) -> Tuple[str, np.ndarray]:
    n_total = int((DURATION + 1.0) * SR)
    lead_bus = np.zeros(n_total, dtype=np.float32)
    rhy_bus = np.zeros(n_total, dtype=np.float32)
    bass_bus = np.zeros(n_total, dtype=np.float32)
    rhodes_l = np.zeros(n_total, dtype=np.float32)
    rhodes_r = np.zeros(n_total, dtype=np.float32)
    drum_l = np.zeros(n_total, dtype=np.float32)
    drum_r = np.zeros(n_total, dtype=np.float32)
    vox1_bus = np.zeros(n_total, dtype=np.float32)
    vox2_bus = np.zeros(n_total, dtype=np.float32)

    # 1. Lead Guitar (Telecaster + Bends/Vibrato)
    for idx, (b, dur_b, s, f, bend, tech, m) in enumerate(score["lead"]):
        t_s = b * BEAT_SEC
        dur_s = max(0.18, dur_b * BEAT_SEC + 0.12)
        n_s = int(round(dur_s * SR))
        t_arr = np.linspace(0, dur_s, n_s, endpoint=False)
        f0 = midi_to_hz(m)
        bend_curve = np.zeros(n_s, dtype=np.float64)
        if abs(bend) > 0.05:
            b_ramp = np.clip((t_arr - 0.04) / max(0.08, min(0.20, dur_s * 0.35)), 0.0, 1.0)
            bend_curve += bend * (0.5 - 0.5 * np.cos(np.pi * b_ramp))
        if tech == "~" or abs(bend) > 0.05:
            vib_env = np.clip((t_arr - dur_s * 0.26) / 0.14, 0.0, 1.0)
            bend_curve += 0.18 * vib_env * np.sin(2.0 * np.pi * 5.4 * t_arr)
        f_curve = f0 * (2.0 ** (bend_curve / 12.0))
        sig = synth_guitar_note(f_curve, dur_s, amp=0.22, brightness=0.78, pick_pos=0.17,
                                hammer_on=(tech in ("h", "p")), sustain=0.9974, seed=200 + idx)
        add_mono(lead_bus, sig, t_s)

    # 2. Rhythm Guitar (P-90 Casino)
    for idx, (b, dur_b, frets, cname, sdir, acc, is_down) in enumerate(score["rhythm"]):
        t_s = b * BEAT_SEC
        dur_s = max(0.22, dur_b * BEAT_SEC + 0.08)
        active = [(s, f) for s, f in enumerate(frets) if f >= 0]
        if sdir == "U":
            active = list(reversed(active))
        for k, (s, f) in enumerate(active):
            hz = midi_to_hz(OPEN_MIDI[s] + f)
            sig = synth_guitar_note([hz], dur_s, amp=0.10 * acc, brightness=0.60 + 0.04 * s,
                                    pick_pos=0.28, sustain=0.9962, seed=500 + idx * 7 + k)
            add_mono(rhy_bus, sig, t_s + k * 0.017)

    # Tube Amp Compression + 2x12 Cabinet IR Convolution
    cab_tele = make_cab_ir(2048, bright=1.22, mid_bump_hz=2600.0)
    cab_p90 = make_cab_ir(2048, bright=0.92, mid_bump_hz=760.0)
    lead_cab = convolve_fft(amp_compress(lead_bus, drive=2.9, thresh=0.07), cab_tele)
    rhy_cab = convolve_fft(amp_compress(rhy_bus, drive=2.2, thresh=0.06), cab_p90)
    lead_cab *= (0.095 / (float(np.sqrt(np.mean(lead_cab[int(40 * SR):int(51 * SR)] ** 2))) + 1e-8))
    rhy_cab *= (0.078 / (float(np.sqrt(np.mean(rhy_cab ** 2))) + 1e-8))

    # 3. Rhodes Suitcase 73
    for idx, (b, dur_b, notes, vel, lbl) in enumerate(score["rhodes"]):
        t_s = b * BEAT_SEC
        dur_s = max(0.28, dur_b * BEAT_SEC + 0.25)
        for k, m in enumerate(notes):
            sig = synth_rhodes(midi_to_hz(m), dur_s, vel=vel, amp=0.085 * vel)
            pan_n = -0.35 + 0.70 * (k / max(1, len(notes) - 1))
            add_pan(rhodes_l, rhodes_r, sig, t_s + k * 0.012, pan=pan_n)
    t_full = np.arange(n_total, dtype=np.float32) / SR
    rhodes_l *= (1.0 + 0.24 * np.sin(2.0 * np.pi * 4.2 * t_full)) * 0.85
    rhodes_r *= (1.0 - 0.24 * np.sin(2.0 * np.pi * 4.2 * t_full)) * 0.85

    # 4. Bass Guitar
    for idx, (b, dur_b, m, sl_from, vel) in enumerate(score["bass"]):
        t_s = b * BEAT_SEC
        dur_s = max(0.22, dur_b * BEAT_SEC + 0.06)
        sl_hz = midi_to_hz(sl_from) if sl_from else None
        sig = synth_bass(midi_to_hz(m), dur_s, vel=vel, amp=0.34, slide_from_hz=sl_hz)
        add_mono(bass_bus, sig, t_s)
    bass_bal = bass_bus * (0.088 / (float(np.sqrt(np.mean(bass_bus ** 2))) + 1e-8))

    # 5. Drums
    for idx, (b, piece, vel) in enumerate(score["drums"]):
        t_s = b * BEAT_SEC
        if piece == "KICK":
            add_pan(drum_l, drum_r, synth_kick(vel=vel, amp=0.40), t_s, 0.0)
        elif piece in ("SNARE", "GHOST"):
            amp_s = 0.36 if piece == "SNARE" else 0.17
            add_pan(drum_l, drum_r, synth_snare(vel=vel, amp=amp_s, seed=100 + idx), t_s + 0.004, 0.04)
        elif piece in ("HHC", "HHO", "RIDE", "CRASH", "STICK"):
            pan = {"HHC": 0.20, "HHO": 0.22, "RIDE": -0.25, "CRASH": -0.18, "STICK": 0.05}[piece]
            add_pan(drum_l, drum_r, synth_cymbal(piece, vel=vel, seed=300 + idx), t_s, pan)
        elif piece in ("TOM1", "TOM2", "TOM3"):
            pan = {"TOM1": -0.22, "TOM2": 0.05, "TOM3": 0.28}[piece]
            add_pan(drum_l, drum_r, synth_tom(piece, vel=vel), t_s, pan)
    drum_l = np.tanh(drum_l * 1.48) * 0.88
    drum_r = np.tanh(drum_r * 1.48) * 0.88

    # 6. Dual Singing Vocals + Abbey Road ADT
    for idx, (b, dur_b, m, syl, vid, v0, v1, cp, cs, pid) in enumerate(score["vocals"]):
        t_s = b * BEAT_SEC
        dur_s = max(0.18, dur_b * BEAT_SEC)
        color = 1.0 if vid == 1 else 0.94
        sig = synth_vocal_syllable(midi_to_hz(m), dur_s, vowel=v0, vowel_end=v1, amp=0.30,
                                   voice_color=color, cons_pre=cp, cons_post=cs, seed=700 + idx)
        add_mono(vox1_bus if vid == 1 else vox2_bus, sig, t_s)
    vox1_bal = vox1_bus * 0.62
    vox2_bal = vox2_bus * 0.66

    # Combine & Master
    mix_l = drum_l + rhodes_l + bass_bal
    mix_r = drum_r + rhodes_r + bass_bal
    add_pan(mix_l, mix_r, lead_cab, 0.0, pan=0.34)
    add_pan(mix_l, mix_r, rhy_cab, 0.0, pan=-0.36)

    d_adt = int(0.021 * SR)
    add_pan(mix_l, mix_r, vox1_bal * 0.78, 0.0, pan=-0.06)
    mix_r[d_adt:] += vox1_bal[:-d_adt] * 0.34
    add_pan(mix_l, mix_r, vox2_bal * 0.78, 0.0, pan=0.08)
    mix_l[d_adt:] += vox2_bal[:-d_adt] * 0.34

    wet_l = np.zeros_like(mix_l)
    wet_r = np.zeros_like(mix_r)
    for ms, g in [(23, 0.12), (37, 0.09), (59, 0.07), (97, 0.04)]:
        d = int(ms * SR / 1000)
        wet_l[d:] += mix_r[:-d] * g
        wet_r[d:] += mix_l[:-d] * g
    mix_l += wet_l
    mix_r += wet_r

    mix_l = apply_master_eq(mix_l)
    mix_r = apply_master_eq(mix_r)
    pk = max(float(np.max(np.abs(mix_l))), float(np.max(np.abs(mix_r))), 1e-8)
    mix_l = np.tanh(mix_l * (0.92 / pk) * 1.06) * 0.91
    mix_r = np.tanh(mix_r * (0.92 / pk) * 1.06) * 0.91

    pcm = np.clip(np.stack([mix_l, mix_r], axis=1) * 32767.0, -32767, 32767).astype(np.int16)
    wav_out = os.path.join(tmpdir, "master_audio.wav")
    with wave.open(wav_out, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

    vu_matrix = compute_vu_matrix([
        vox1_bal + vox2_bal,
        lead_cab,
        rhy_cab,
        0.5 * (rhodes_l + rhodes_r),
        bass_bal,
        0.5 * (drum_l + drum_r),
    ])
    return wav_out, vu_matrix


# ==============================================================================
# 5. SCORE-DRIVEN 1969 ROOFTOP CARTOON BAND STAGE (beatle_animation_library.py)
# ==============================================================================
def _fast_catmull_rom(points, closed: bool = True, steps: int = 8) -> np.ndarray:
    """Vectorized Catmull-Rom drop-in matching beatle_animation_library._catmull_rom to < 1e-12."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 3:
        return pts
    if closed:
        idx = np.arange(n)
        p0, p1, p2, p3 = pts[(idx - 1) % n], pts, pts[(idx + 1) % n], pts[(idx + 2) % n]
    else:
        p0 = np.vstack([pts[0:1], pts[:-2]])
        p1, p2 = pts[:-1], pts[1:]
        p3 = np.vstack([pts[2:], pts[-1:]])
    t = np.linspace(0.0, 1.0, steps, endpoint=False)[:, None, None]
    t2, t3 = t * t, t * t * t
    val = 0.5 * (
        2.0 * p1[None, :, :]
        + (-p0 + p2)[None, :, :] * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3)[None, :, :] * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3)[None, :, :] * t3
    )
    out = val.transpose(1, 0, 2).reshape(-1, 2)
    if not closed:
        out = np.vstack([out, pts[-1:]])
    return out


class RooftopBandStage:
    """Renders the 422x550 live animated Rooftop Band Stage synced to every score track."""

    def __init__(self, band_style: str = "rooftop"):
        self.band_style = band_style
        self.use_cv_band = HAS_BAND_ANIM and cv2 is not None and bal is not None
        self.last_half_fi = -1
        self.cached_rgb: Optional[Image.Image] = None

        # Precompute rounded-card alpha mask (radius=14) so stage blends cleanly into PIL card
        mask = Image.new("L", (STAGE_W, STAGE_H), 0)
        dm = ImageDraw.Draw(mask)
        dm.rounded_rectangle([1, 1, STAGE_W - 2, STAGE_H - 2], radius=14, fill=255)
        self.card_mask = mask

        if self.use_cv_band:
            bal._catmull_rom = _fast_catmull_rom
            char_style = "classic_cartoon" if band_style == "rooftop" else band_style
            self.char_style = char_style
            self.chars = {nm: bal.BeatleCharacter(nm, char_style, 1.0) for nm in bal.BEATLE_NAMES}
            self.bg_bgr = self._build_rooftop_bg_bgr()
        else:
            self.chars = {}
            self.bg_bgr = None

    def _build_rooftop_bg_bgr(self) -> np.ndarray:
        w, h = STAGE_W, STAGE_H
        bg = np.zeros((h, w, 3), dtype=np.uint8)
        # Warm 1969 London afternoon sky gradient (BGR)
        y_sky = int(h * 0.58)
        yn = np.linspace(0.0, 1.0, y_sky, dtype=np.float32)[:, None]
        top_bgr = np.array([218, 174, 134])
        bot_bgr = np.array([204, 224, 246])
        sky = np.clip((1.0 - yn) * top_bgr + yn * bot_bgr, 0, 255).astype(np.uint8)
        bg[:y_sky, :] = np.repeat(sky[:, None, :], w, axis=1)

        # Distant London rooftops & chimney stacks
        sil = (162, 154, 166)
        for bx0, bx1, by0 in [(0, 62, 240), (54, 118, 214), (110, 168, 248), (244, 304, 226), (298, 368, 206), (362, 422, 238)]:
            cv2.rectangle(bg, (bx0, by0), (bx1, 310), sil, -1)
        # Brick rooftop parapet wall (y=290..346)
        cv2.rectangle(bg, (0, 290), (w, 346), (82, 92, 134), -1)
        cv2.rectangle(bg, (0, 283), (w, 293), (182, 188, 198), -1)
        cv2.line(bg, (0, 283), (w, 283), (30, 28, 34), 2, cv2.LINE_AA)
        # Wooden rooftop stage floor (y=346..550)
        cv2.rectangle(bg, (0, 346), (w, h), (76, 86, 102), -1)
        cv2.line(bg, (0, 346), (w, 346), (30, 28, 34), 2, cv2.LINE_AA)
        for px in range(24, w, 46):
            cv2.line(bg, (px, 346), (int(w * 0.5 + (px - w * 0.5) * 1.45), h), (58, 66, 80), 1, cv2.LINE_AA)

        # Grounded Drum Riser Platform (y=266..346, steel/wood support legs down to deck!)
        cv2.rectangle(bg, (130, 284), (142, 348), (44, 46, 54), -1)
        cv2.rectangle(bg, (280, 284), (292, 348), (44, 46, 54), -1)
        cv2.rectangle(bg, (124, 266), (298, 286), (62, 70, 86), -1)
        cv2.rectangle(bg, (124, 266), (298, 286), (22, 22, 26), 2)

        # Twin Vintage Rooftop Guitar Amps behind front line
        for ax in (42, 330):
            cv2.rectangle(bg, (ax, 306), (ax + 50, 354), (36, 34, 40), -1)
            cv2.rectangle(bg, (ax + 5, 316), (ax + 45, 348), (150, 156, 168), -1)
            cv2.rectangle(bg, (ax, 306), (ax + 50, 354), (18, 16, 20), 2)

        # Header Strip at Top (y=0..34)
        cv2.rectangle(bg, (0, 0), (w, 34), (15, 23, 42), -1)
        cv2.putText(bg, "1969 ROOFTOP STAGE", (14, 22), cv2.FONT_HERSHEY_DUPLEX, 0.52, (248, 250, 252), 1, cv2.LINE_AA)
        return bg

    def render_stage_image(self, fi: int, cur_beat: float, score: Dict[str, list],
                           score_idx: Dict[str, List[float]]) -> Image.Image:
        # Update cartoon band at crisp 30fps (on twos) while DAW & TAB stay 60fps
        half_fi = fi // 2
        if self.cached_rgb is not None and half_fi == self.last_half_fi:
            return self.cached_rgb
        self.last_half_fi = half_fi

        if not self.use_cv_band:
            im = Image.new("RGB", (STAGE_W, STAGE_H), (15, 23, 42))
            d = ImageDraw.Draw(im)
            d.text((110, 260), "ROOFTOP AUDIO MODE", font=gf(18, True), fill=(252, 211, 77))
            self.cached_rgb = im
            return im

        stage = self.bg_bgr.copy()
        t_sec = (half_fi * 2) / float(FPS)
        beats = cur_beat

        # --- Query exact score events at cur_beat ---
        def latest_hit(beats_arr: List[float], max_age_b: float = 0.5) -> Optional[int]:
            pos = bisect.bisect_right(beats_arr, cur_beat) - 1
            if pos >= 0 and (cur_beat - beats_arr[pos]) <= max_age_b:
                return pos
            return None

        # Active vocals for V1 (Paul) and V2 (John)
        v1_act = next((v for v in score["vocals"] if v[4] == 1 and v[0] <= cur_beat <= v[0] + v[1]), None)
        v2_act = next((v for v in score["vocals"] if v[4] == 2 and v[0] <= cur_beat <= v[0] + v[1]), None)

        # Active lead guitar note/bend (George)
        lead_act = next((ln for ln in score["lead"] if ln[0] <= cur_beat <= ln[0] + ln[1]), None)
        in_solo = (56.0 <= cur_beat < 72.0)

        # Rhythm strum (John) & Bass pluck (Paul)
        rhy_idx = latest_hit(score_idx["rhythm"], 0.45)
        rhy_evt = score["rhythm"][rhy_idx] if rhy_idx is not None else None
        bass_idx = latest_hit(score_idx["bass"], 0.45)

        # Drum kick/snare/crash hits (Ringo)
        kick_hit = any(abs(d[0] - cur_beat) < 0.14 and d[1] == "KICK" for d in score["drums"] if cur_beat - 0.2 < d[0] < cur_beat + 0.1)
        snare_hit = any(abs(d[0] - cur_beat) < 0.14 and d[1] in ("SNARE", "TOM1", "TOM2", "TOM3") for d in score["drums"] if cur_beat - 0.2 < d[0] < cur_beat + 0.1)
        cym_hit = any(0.0 <= cur_beat - d[0] < 0.35 and d[1] == "CRASH" for d in score["drums"] if cur_beat - 0.4 < d[0] < cur_beat + 0.1)

        # --- Status pill in stage header ---
        if in_solo:
            badge_txt, badge_bgr = "TELE SOLO!", (235, 99, 37)
        elif v1_act and v2_act:
            badge_txt, badge_bgr = "DUAL CLIMAX!", (94, 63, 244)
        elif v2_act:
            badge_txt, badge_bgr = "VOX 2 LEAD", (94, 63, 244)
        elif v1_act:
            badge_txt, badge_bgr = "VOX 1 LEAD", (11, 158, 245)
        else:
            badge_txt, badge_bgr = "FULL BAND", (129, 185, 16)
        cv2.rectangle(stage, (290, 5), (412, 29), badge_bgr, -1)
        cv2.putText(stage, badge_txt, (298, 21), cv2.FONT_HERSHEY_DUPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)

        # --- Spotlight on solo / dual climax ---
        if in_solo or (v1_act and v2_act):
            ov = stage.copy()
            if in_solo:
                pts_sp = np.array([[370, 34], [278, 540], [420, 540]], dtype=np.int32)
                cv2.fillPoly(ov, [pts_sp], (175, 232, 255), cv2.LINE_AA)
            else:
                pts_sp = np.array([[150, 34], [25, 540], [285, 540]], dtype=np.int32)
                cv2.fillPoly(ov, [pts_sp], (185, 225, 255), cv2.LINE_AA)
            cv2.addWeighted(ov, 0.20, stage, 0.80, 0.0, stage)

        # --- 1. RINGO (Drums on Riser) ---
        drum_phase = 2.0 * math.pi * beats + (0.6 if snare_hit else 0.0)
        r_pose = bal.PosePresets.drumming(beat=drum_phase)
        if snare_hit:
            r_pose = replace(r_pose, right_elbow_angle=r_pose.right_elbow_angle - 18.0, bounce_y=5.0)
        r_expr = bal.ExpressionPresets.happy()
        if snare_hit or cym_hit:
            r_expr = replace(r_expr, eyebrow_left=0.55, eyebrow_right=0.55, mouth_open=0.45, mouth_smile=0.85)
        self.chars["ringo"].draw(stage, 211, 268, pose=r_pose, expr=r_expr, scale=0.49)

        # Compact Ludwig Drum Kit directly in front of Ringo (riser y=268)
        cx_d = 211
        # Cymbals (crash left, ride right)
        cym_tilt = 7 if cym_hit else 0
        cv2.line(stage, (cx_d - 44, 212), (cx_d - 44, 268), (50, 50, 56), 2, cv2.LINE_AA)
        cv2.line(stage, (cx_d + 46, 214), (cx_d + 46, 268), (50, 50, 56), 2, cv2.LINE_AA)
        cv2.ellipse(stage, (cx_d - 44, 212), (20, 4), -8 + cym_tilt, 0, 360, (75, 200, 240) if not cym_hit else (180, 248, 255), -1, cv2.LINE_AA)
        cv2.ellipse(stage, (cx_d - 44, 212), (20, 4), -8 + cym_tilt, 0, 360, (24, 22, 26), 1, cv2.LINE_AA)
        cv2.ellipse(stage, (cx_d + 46, 214), (18, 4), 7, 0, 360, (75, 200, 240), -1, cv2.LINE_AA)
        cv2.ellipse(stage, (cx_d + 46, 214), (18, 4), 7, 0, 360, (24, 22, 26), 1, cv2.LINE_AA)
        # Snare & Tom
        cv2.rectangle(stage, (cx_d - 32, 232), (cx_d - 8, 244), (195, 205, 220) if not snare_hit else (150, 230, 255), -1)
        cv2.rectangle(stage, (cx_d - 32, 232), (cx_d - 8, 244), (24, 22, 26), 2)
        cv2.rectangle(stage, (cx_d + 6, 226), (cx_d + 28, 240), (42, 42, 54), -1)
        cv2.rectangle(stage, (cx_d + 6, 226), (cx_d + 28, 240), (24, 22, 26), 2)
        # Ludwig Kick Drum (pulses on KICK!)
        kr = 27 if kick_hit else 25
        cv2.circle(stage, (cx_d, 250), kr + 2, (24, 22, 26), -1, cv2.LINE_AA)
        cv2.circle(stage, (cx_d, 250), kr - 1, (245, 246, 248), -1, cv2.LINE_AA)
        cv2.putText(stage, "ROOF", (cx_d - 14, 247), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (24, 22, 26), 1, cv2.LINE_AA)
        cv2.putText(stage, "TOP", (cx_d - 10, 258), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (24, 22, 26), 1, cv2.LINE_AA)

        # Helper for lip-synced vocal expression
        def vocal_expr(vox_evt, base_blink: float, default_smile: float = 0.65) -> bal.FaceExpression:
            blink = 0.06 if ((t_sec + base_blink) % 3.6) > 3.48 else 1.02
            if vox_evt is not None:
                vb, vd, _, _, _, v0, *_ = vox_evt
                prog = max(0.0, min(1.0, (cur_beat - vb) / max(0.15, vd)))
                op = 0.42 + 0.54 * math.sin(math.pi * prog)
                shape = "o_sing" if v0 in ("OW", "UW", "AO", "UH") else "wide_sing"
                return bal.FaceExpression(
                    eye_open_left=blink, eye_open_right=blink,
                    eyebrow_left=0.45, eyebrow_right=0.45,
                    mouth_open=op, mouth_smile=0.45, mouth_shape=shape, cheek_blush=0.25,
                )
            return bal.FaceExpression(
                eye_open_left=blink, eye_open_right=blink,
                mouth_open=0.0, mouth_smile=default_smile, eyebrow_left=0.15, eyebrow_right=0.15,
            )

        groove_s = math.sin(math.pi * beats)
        groove_b = abs(math.sin(math.pi * beats))

        # --- 2. JOHN (Left: P-90 Rhythm Guitar + Voice 2 Counter-Vocal) ---
        j_base = bal.PosePresets.playing_guitar("john")
        j_strum = 0.0
        if rhy_evt is not None:
            age_r = (cur_beat - rhy_evt[0]) * BEAT_SEC
            if 0.0 <= age_r < 0.25:
                j_strum = (22.0 if rhy_evt[4] == "D" else -18.0) * math.exp(-age_r * 9.0)
        j_pose = replace(
            j_base,
            glasses=True,
            body_tilt=j_base.body_tilt + 4.5 * groove_s,
            bounce_y=8.0 * groove_b,
            head_tilt=-7.0 * groove_s,
            right_elbow_angle=j_base.right_elbow_angle + j_strum,
        )
        j_expr = vocal_expr(v2_act, 0.4, 0.55)
        self.chars["john"].draw(stage, 84, 514, pose=j_pose, expr=j_expr, scale=0.67)

        # --- 3. GEORGE (Right: Telecaster Lead Guitar + Dramatic Solo Bends!) ---
        g_base = bal.PosePresets.playing_guitar("george")
        g_pick = 0.0
        g_bend_lean = 0.0
        g_expr = vocal_expr(None, 1.3, 0.45)
        if lead_act is not None:
            lb, ldur, _, _, lbend, ltech, _ = lead_act
            age_l = (cur_beat - lb) * BEAT_SEC
            g_pick = 16.0 * math.sin(age_l * 24.0) * math.exp(-age_l * 6.0)
            if abs(lbend) > 0.1 or in_solo:
                g_bend_lean = 7.5 if abs(lbend) > 0.1 else 3.5
                if abs(lbend) > 0.1:
                    g_expr = replace(g_expr, eyebrow_left=0.6, eyebrow_right=-0.1,
                                     mouth_open=0.38, mouth_shape="o_sing", cheek_blush=0.22)
        g_pose = replace(
            g_base,
            body_tilt=g_base.body_tilt + 4.0 * groove_s + g_bend_lean,
            bounce_y=9.0 * groove_b,
            head_tilt=-6.0 * groove_s - g_bend_lean * 0.9,
            right_elbow_angle=g_base.right_elbow_angle + g_pick,
        )
        self.chars["george"].draw(stage, 338, 514, pose=g_pose, expr=g_expr, scale=0.67)

        # --- 4. PAUL (Front-Center: Left-Handed Bass + Voice 1 Lead Singer) ---
        p_base = bal.PosePresets.playing_guitar("paul")
        p_pluck = 0.0
        if bass_idx is not None:
            age_b = (cur_beat - score["bass"][bass_idx][0]) * BEAT_SEC
            if 0.0 <= age_b < 0.25:
                p_pluck = 14.0 * math.sin(age_b * 20.0) * math.exp(-age_b * 8.0)
        p_pose = replace(
            p_base,
            body_tilt=p_base.body_tilt - 4.5 * groove_s,
            bounce_y=10.0 * groove_b,
            head_tilt=8.0 * groove_s,
            left_elbow_angle=p_base.left_elbow_angle + p_pluck,
        )
        p_expr = vocal_expr(v1_act, 0.9, 0.78)
        self.chars["paul"].draw(stage, 211, 532, pose=p_pose, expr=p_expr, scale=0.71)

        # Mini comic vocal shout badge during peak lyric moments!
        if v1_act and v2_act:
            bal.draw_speech_bubble(stage, "BOTH VOICES!", (211, 66), (211, 130), font_scale=0.44)
        elif in_solo and lead_act and abs(lead_act[4]) > 0.1:
            bal.draw_speech_bubble(stage, f"BEND +{int(lead_act[4])}!", (330, 88), (336, 152), font_scale=0.44)

        rgb = cv2.cvtColor(stage, cv2.COLOR_BGR2RGB)
        self.cached_rgb = Image.fromarray(rgb)
        return self.cached_rgb


# ==============================================================================
# 6. FONT DISCOVERY & HIGH-SPEED SPRITE ENGINE
# ==============================================================================
def find_font_path(bold: bool = True) -> Optional[str]:
    c_bold = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/System/Library/Fonts/SFNSDisplayBold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ]
    c_reg = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/SFNSDisplay.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for p in (c_bold if bold else c_reg):
        if os.path.exists(p):
            return p
    return None


FONT_BOLD_PATH = find_font_path(True)
FONT_REG_PATH = find_font_path(False) or FONT_BOLD_PATH
_FONT_CACHE: Dict[Tuple[bool, int], ImageFont.FreeTypeFont] = {}
_BBOX_CACHE: Dict[Tuple[int, str], Tuple[int, int, int, int]] = {}
_TEXT_SPRITE_CACHE: Dict[Tuple[str, int, bool, Tuple[int, ...]], Image.Image] = {}


def gf(sz: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    k = (bold, max(8, int(sz)))
    if k not in _FONT_CACHE:
        p = FONT_BOLD_PATH if bold else FONT_REG_PATH
        _FONT_CACHE[k] = ImageFont.truetype(p, k[1]) if p else ImageFont.load_default()
    return _FONT_CACHE[k]


def cbox(d: ImageDraw.ImageDraw, txt: str, fnt: ImageFont.FreeTypeFont) -> Tuple[int, int, int, int]:
    k = (id(fnt), txt)
    if k not in _BBOX_CACHE:
        _BBOX_CACHE[k] = d.textbbox((0, 0), txt, font=fnt)
    return _BBOX_CACHE[k]


def ctext(d: ImageDraw.ImageDraw, cx: float, cy: float, txt: str, fnt: ImageFont.FreeTypeFont, fill: Tuple[int, ...]):
    b = cbox(d, txt, fnt)
    w, h = b[2] - b[0], b[3] - b[1]
    d.text((cx - w / 2.0 - b[0], cy - h / 2.0 - b[1]), txt, font=fnt, fill=fill)


def stamp_text_cached(frame: Image.Image, d: ImageDraw.ImageDraw, cx: float, cy: float,
                      txt: str, size: int, fill: Tuple[int, int, int], bold: bool = True):
    """Renders static recurring labels once as RGBA bitmaps -> 10x faster than repeated Font.render()."""
    key = (txt, size, bold, fill)
    sp = _TEXT_SPRITE_CACHE.get(key)
    if sp is None:
        if len(_TEXT_SPRITE_CACHE) > 700:
            _TEXT_SPRITE_CACHE.clear()
        fnt = gf(size, bold)
        b = cbox(d, txt, fnt)
        w, h = max(1, b[2] - b[0] + 4), max(1, b[3] - b[1] + 4)
        sp = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ds = ImageDraw.Draw(sp)
        ds.text((2 - b[0], 2 - b[1]), txt, font=fnt, fill=fill + (255,))
        _TEXT_SPRITE_CACHE[key] = sp
    frame.paste(sp, (int(round(cx - sp.width / 2.0)), int(round(cy - sp.height / 2.0))), sp)


def build_fb_wires(n: int = FB_FRETS) -> List[float]:
    geo = [0.0]
    acc = 0.0
    for f in range(1, n + 1):
        acc += 2.0 ** (-f / 18.0)
        geo.append(acc)
    geo = [g / acc for g in geo]
    return [FB_X0 + (0.65 * (f / float(n)) + 0.35 * geo[f]) * (FB_X1 - FB_X0) for f in range(n + 1)]


FB_WIRES = build_fb_wires(FB_FRETS)


def fb_fret_x(f: float) -> float:
    if f <= 0:
        return FB_X0 - 16
    lo = int(math.floor(f))
    if lo >= FB_FRETS:
        return 0.5 * (FB_WIRES[-2] + FB_WIRES[-1])
    c0 = 0.5 * (FB_WIRES[lo - 1] + FB_WIRES[lo])
    c1 = 0.5 * (FB_WIRES[lo] + FB_WIRES[min(FB_FRETS, lo + 1)]) if lo < FB_FRETS else c0 + 18
    return c0 + (c1 - c0) * (f - lo)


def draw_inst_icon(d: ImageDraw.ImageDraw, kind: str, cx: int, cy: int, col: Tuple[int, int, int]):
    if kind == "vox":
        d.rounded_rectangle([cx - 6, cy - 13, cx + 6, cy + 3], radius=6, fill=col + (255,))
        d.arc([cx - 10, cy - 6, cx + 10, cy + 9], 0, 180, fill=INK_DARK + (255,), width=2)
        d.line([(cx, cy + 9), (cx, cy + 15), (cx - 7, cy + 15), (cx + 7, cy + 15)], fill=INK_DARK + (255,), width=2)
    elif kind == "lead":
        d.rounded_rectangle([cx - 12, cy - 8, cx + 8, cy + 11], radius=7, fill=col + (255,), outline=INK_DARK + (255,), width=2)
        d.line([(cx + 5, cy - 4), (cx + 16, cy - 14)], fill=INK_DARK + (255,), width=3)
    elif kind == "rhy":
        d.ellipse([cx - 13, cy - 9, cx + 9, cy + 11], fill=col + (255,), outline=INK_DARK + (255,), width=2)
        d.ellipse([cx - 6, cy - 3, cx + 2, cy + 5], fill=(255, 255, 255, 255))
        d.line([(cx + 6, cy - 5), (cx + 16, cy - 14)], fill=INK_DARK + (255,), width=3)
    elif kind == "rhodes":
        d.rounded_rectangle([cx - 14, cy - 9, cx + 14, cy + 10], radius=3, fill=(255, 255, 255, 255), outline=col + (255,), width=2)
        for kx in (-8, -2, 4, 10):
            d.line([(cx + kx, cy - 9), (cx + kx, cy + 9)], fill=CARD_BORDER + (255,), width=1)
        for bx in (-5, 1, 7):
            d.rectangle([cx + bx - 2, cy - 9, cx + bx + 2, cy + 1], fill=INK_DARK + (255,))
    elif kind == "bass":
        d.ellipse([cx - 12, cy - 7, cx + 7, cy + 10], fill=col + (255,), outline=INK_DARK + (255,), width=2)
        d.line([(cx + 4, cy - 3), (cx + 17, cy - 14)], fill=INK_DARK + (255,), width=3)
    elif kind == "drums":
        d.ellipse([cx - 10, cy - 6, cx + 10, cy + 12], fill=(255, 255, 255, 255), outline=col + (255,), width=3)
        d.line([(cx - 13, cy - 12), (cx + 2, cy - 2)], fill=INK_DARK + (255,), width=2)
        d.line([(cx + 13, cy - 12), (cx - 2, cy - 2)], fill=INK_DARK + (255,), width=2)


class Assets:
    def __init__(self, show_band: bool = True):
        self.lane_x1 = LANE_X1_BAND if show_band else LANE_X1_WIDE
        self.base_bg = self._build_static_base(show_band)
        self.chord_diagrams: Dict[str, Image.Image] = {
            cname: self._make_chord_diagram(cname, frets)
            for cname, frets in CHORD_SHAPES.items()
        }
        self.tab_badges: Dict[Tuple[str, int], Image.Image] = {}
        for mode in ("lead", "hit", "rhy", "rhy_hit"):
            for f in range(0, 18):
                self.tab_badges[(mode, f)] = self._make_tab_badge(mode, f)
        self.chord_top_pills: Dict[str, Image.Image] = {
            cname: self._make_pill(cname, 52, 20, COL_RHY, (255, 255, 255), 12)
            for cname in CHORD_SHAPES
        }
        self.measure_pills: Dict[int, Image.Image] = {
            m: self._make_pill(f"M{m}", 36, 20, (241, 245, 249), INK_MUTED, 11, border=CARD_BORDER)
            for m in range(1, NUM_BARS + 1)
        }
        self.section_pills: Dict[Tuple[str, int], Image.Image] = {}
        for _, _, sname in SECTIONS:
            act_col = COL_LEAD if sname == "GTR SOLO" else (COL_VOX2 if sname == "CLIMAX" else COL_VOX1)
            self.section_pills[(sname, 1)] = self._make_pill(sname, 104, 26, act_col, (255, 255, 255), 12, border=INK_DARK, bw=2)
            self.section_pills[(sname, 0)] = self._make_pill(sname, 104, 26, (241, 245, 249), INK_MUTED, 12, border=CARD_BORDER, bw=1)
            self.section_pills[(sname, 2)] = self._make_pill(sname, 104, 26, (226, 232, 240), INK_MUTED, 12, border=CARD_BORDER, bw=1)

    def _build_static_base(self, show_band: bool) -> Image.Image:
        y, x = np.ogrid[:H, :W]
        dist = np.clip(np.sqrt(((x - W * 0.5) / (W * 0.65)) ** 2 + ((y - H * 0.45) / (H * 0.65)) ** 2), 0.0, 1.3)
        bg = np.zeros((H, W, 3), dtype=np.uint8)
        for c in range(3):
            bg[..., c] = np.clip(BG_TOP[c] + (BG_EDGE[c] - BG_TOP[c]) * (dist ** 1.4), 0, 255).astype(np.uint8)
        bg[::32, ::32] = np.array([220, 228, 238], dtype=np.uint8)
        im = Image.fromarray(bg, "RGB").convert("RGBA")
        d = ImageDraw.Draw(im, "RGBA")

        # Top header
        d.rounded_rectangle([18, 12, 1902, 84], radius=16, fill=(255, 255, 255, 245), outline=CARD_BORDER + (255,), width=2)
        d.rounded_rectangle([30, 22, 40, 74], radius=5, fill=COL_VOX1 + (255,))
        d.text((52, 18), "GOOD FEELING", font=gf(26, True), fill=INK_DARK + (255,))
        d.rounded_rectangle([292, 21, 462, 46], radius=8, fill=(254, 243, 199, 255), outline=COL_VOX1 + (220,), width=1)
        ctext(d, 377, 34, "ROOFTOP SESSIONS", gf(12, True), (146, 64, 14, 255))
        d.text((52, 53), "KEY: A MAJOR  •  84 BPM  •  4/4  •  FULL BAND PLAYTHROUGH", font=gf(12, True), fill=INK_MUTED + (255,))

        lx1 = self.lane_x1
        for tid, name, col, y0, y1 in LANES:
            d.rounded_rectangle([18, y0, 268, y1], radius=14, fill=(255, 255, 255, 245), outline=CARD_BORDER + (255,), width=2)
            d.rounded_rectangle([24, y0 + 8, 32, y1 - 8], radius=4, fill=col + (255,))
            draw_inst_icon(d, tid, 58, y0 + 24, col)
            d.text((82, y0 + 11), name, font=gf(14, True), fill=INK_DARK + (255,))
            d.rounded_rectangle([LANE_X0, y0, lx1, y1], radius=12, fill=(255, 255, 255, 238), outline=CARD_BORDER + (255,), width=2)
            if tid == "drums":
                row_names = ["CYM", "HAT", "SNR", "KCK"]
                row_cols = [COL_CYM, COL_PLAY, COL_DRUM, COL_VOX2]
                for ri in range(4):
                    ry = y0 + 13 + ri * 21
                    d.line([(LANE_X0 + 4, ry), (lx1 - 4, ry)], fill=(226, 232, 240, 255), width=1)
                    d.ellipse([219, ry - 3, 225, ry + 3], fill=row_cols[ri] + (255,))
                    d.text((229, ry - 6), row_names[ri], font=gf(10, True), fill=INK_MUTED + (255,))
            else:
                for frac in (0.25, 0.50, 0.75):
                    gy = y0 + (y1 - y0) * frac
                    d.line([(LANE_X0 + 4, gy), (lx1 - 4, gy)], fill=(241, 245, 249, 255), width=1)

        if show_band:
            d.rounded_rectangle([STAGE_X0 - 2, STAGE_Y0 - 2, STAGE_X1 + 2, STAGE_Y1 + 2],
                                radius=15, fill=(15, 23, 42, 255), outline=CARD_BORDER + (255,), width=2)

        d.rounded_rectangle([18, 650, 1902, 712], radius=14, fill=(15, 23, 42, 248), outline=COL_PLAY + (200,), width=2)

        # Bottom Left Card + Live Fretboard
        d.rounded_rectangle([18, 720, 540, 1062], radius=16, fill=(255, 255, 255, 248), outline=CARD_BORDER + (255,), width=2)
        d.rounded_rectangle([FB_X0 - 6, FB_Y0 - 6, FB_X1 + 6, FB_Y1 + 6], radius=10,
                            fill=(251, 244, 231, 255), outline=(214, 198, 173, 255), width=2)
        mid_fb_y = 0.5 * (FB_Y0 + FB_Y1)
        for f in [3, 5, 7, 9, 12, 15, 17]:
            fx = fb_fret_x(f)
            if f == 12:
                for dy in (-32, 32):
                    d.ellipse([fx - 5, mid_fb_y + dy - 5, fx + 5, mid_fb_y + dy + 5], fill=(214, 198, 173, 255))
            else:
                d.ellipse([fx - 5, mid_fb_y - 5, fx + 5, mid_fb_y + 5], fill=(214, 198, 173, 255))
        for f in range(1, FB_FRETS + 1):
            wx = FB_WIRES[f]
            d.line([(wx, FB_Y0), (wx, FB_Y1)], fill=(148, 163, 184, 255), width=2)
        d.rounded_rectangle([FB_WIRES[0] - 4, FB_Y0 - 2, FB_WIRES[0] + 4, FB_Y1 + 2], radius=2, fill=INK_DARK + (255,))
        for s, sname in enumerate(["E", "A", "D", "G", "B", "e"]):
            ctext(d, 30, FB_STR_YS[s], sname, gf(13, True), INK_DARK + (255,))
        for f in [0, 3, 5, 7, 9, 12, 15, 17]:
            ctext(d, fb_fret_x(f), FB_Y1 + 11, str(f), gf(11, True), INK_MUTED + (255,))
        d.rounded_rectangle([172, 728, 526, 836], radius=10, fill=(248, 250, 252, 255), outline=CARD_BORDER + (255,), width=1)
        d.text((186, 736), "LIVE FRETBOARD MONITOR", font=gf(12, True), fill=INK_MUTED + (255,))
        d.text((186, 812), "Green = Chord  •  Blue = Lead Riff/Solo", font=gf(11, True), fill=INK_MUTED + (255,))

        # Bottom Right TAB Card
        d.rounded_rectangle([552, 720, 1902, 1062], radius=16, fill=(255, 255, 255, 248), outline=CARD_BORDER + (255,), width=2)
        d.rounded_rectangle([560, 772, 598, 1018], radius=10, fill=(241, 245, 249, 255), outline=CARD_BORDER + (255,), width=1)
        ctext(d, 579, 754, "TAB", gf(13, True), INK_MUTED + (255,))
        for idx, lbl in enumerate(["e", "B", "G", "D", "A", "E"]):
            sy = TAB_STR_YS[idx]
            ctext(d, 579, sy, lbl, gf(18, True), INK_DARK + (255,))
            d.line([(TAB_X0, sy), (TAB_X1, sy)], fill=(148, 163, 184, 255), width=max(1, 1 + idx // 3))

        return im.convert("RGB")

    def _make_pill(self, txt: str, w: int, h: int, bg: Tuple[int, int, int],
                   fg: Tuple[int, int, int], fsz: int,
                   border: Optional[Tuple[int, int, int]] = None, bw: int = 1) -> Image.Image:
        im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([0, 0, w - 1, h - 1], radius=min(8, h // 3),
                            fill=bg + (255,), outline=(border + (255,)) if border else None, width=bw)
        ctext(d, w / 2.0, h / 2.0, txt, gf(fsz, True), fg + (255,))
        return im

    def _make_tab_badge(self, mode: str, fret: int) -> Image.Image:
        bw = 16 if fret >= 10 else 13
        pad = 6
        w, h = (bw + pad) * 2, (13 + pad) * 2
        cx, cy = w / 2.0, h / 2.0
        im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        if mode == "hit":
            d.rounded_rectangle([cx - bw - 4, cy - 16, cx + bw + 4, cy + 16], radius=9, fill=COL_VOX1 + (135,))
            d.rounded_rectangle([cx - bw, cy - 13, cx + bw, cy + 13], radius=7,
                                fill=COL_VOX1 + (255,), outline=(255, 255, 255, 255), width=2)
            ctext(d, cx, cy, str(fret), gf(15, True), (255, 255, 255, 255))
        elif mode == "lead":
            d.rounded_rectangle([cx - bw, cy - 13, cx + bw, cy + 13], radius=7,
                                fill=COL_LEAD + (255,), outline=(255, 255, 255, 255), width=2)
            ctext(d, cx, cy, str(fret), gf(15, True), (255, 255, 255, 255))
        elif mode == "rhy_hit":
            d.rounded_rectangle([cx - 11, cy - 11, cx + 11, cy + 11], radius=5,
                                fill=COL_RHY + (255,), outline=INK_DARK + (190,), width=2)
            ctext(d, cx, cy, str(fret), gf(14, True), (255, 255, 255, 255))
        else:
            d.rounded_rectangle([cx - 11, cy - 11, cx + 11, cy + 11], radius=5,
                                fill=(236, 253, 245, 255), outline=COL_RHY + (235,), width=2)
            ctext(d, cx, cy, str(fret), gf(14, True), INK_DARK + (255,))
        return im

    def _make_chord_diagram(self, cname: str, frets: List[int]) -> Image.Image:
        w, h = 142, 114
        im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        ctext(d, w / 2.0, 11, f"CHORD: {cname}", gf(14, True), COL_RHY + (255,))
        gx0, gx1, gy0, gy1 = 20, 122, 34, 108
        d.line([(gx0, gy0), (gx1, gy0)], fill=INK_DARK + (255,), width=4)
        for k in range(1, 5):
            fy = gy0 + (gy1 - gy0) * (k / 4.0)
            d.line([(gx0, fy), (gx1, fy)], fill=CARD_BORDER + (255,), width=1)
        for s in range(6):
            sx = gx0 + (gx1 - gx0) * (s / 5.0)
            d.line([(sx, gy0), (sx, gy1)], fill=(148, 163, 184, 255), width=1)
            f = frets[s]
            if f < 0:
                ctext(d, sx, gy0 - 8, "×", gf(11, True), INK_MUTED + (255,))
            elif f == 0:
                d.ellipse([sx - 4, gy0 - 11, sx + 4, gy0 - 3], outline=COL_RHY + (255,), width=2)
            elif 1 <= f <= 4:
                fy = gy0 + (gy1 - gy0) * ((f - 0.5) / 4.0)
                d.ellipse([sx - 5, fy - 5, sx + 5, fy + 5], fill=COL_RHY + (255,))
        return im


# ==============================================================================
# 7. FRAME RENDERER (UNIFIED VERTICAL PLAYHEAD + LIVE BAND + PRO TAB)
# ==============================================================================
def pitch_y(m: float, y0: float, y1: float, m_lo: float, m_hi: float) -> float:
    frac = max(0.08, min(0.92, (m - m_lo) / float(m_hi - m_lo)))
    return y1 - frac * (y1 - y0)


def build_phrase_list(score: Dict[str, list]) -> list:
    phrases: Dict[int, dict] = {}
    for v in score["vocals"]:
        pid, vid = v[9], v[4]
        phrases.setdefault(pid, {"vid": vid, "items": []})["items"].append(v)
    out = []
    for pid, info in sorted(phrases.items()):
        items = sorted(info["items"], key=lambda x: x[0])
        out.append((pid, info["vid"], items[0][0], items[-1][0] + items[-1][1], items))
    return out


def build_score_indices(score: Dict[str, list]) -> Dict[str, List[float]]:
    return {
        "rhythm": [r[0] for r in score["rhythm"]],
        "bass": [b[0] for b in score["bass"]],
        "lead": [l[0] for l in score["lead"]],
    }


def render_frame(fi: int, assets: Assets, score: Dict[str, list],
                 phrase_list: list, score_idx: Dict[str, List[float]],
                 vu_matrix: np.ndarray, band_stage: Optional[RooftopBandStage] = None) -> Image.Image:
    t = fi / float(FPS)
    cur_beat = t / BEAT_SEC
    frame = assets.base_bg.copy()
    d = ImageDraw.Draw(frame, "RGBA")
    lane_x1 = assets.lane_x1
    lead_beats = score_idx["lead"]

    # Window covers BOTH DAW Lanes and wider Guitar TAB cleanly!
    b_win_lo = cur_beat - (PLAYHEAD_X - LANE_X0) / PX_PER_BEAT - 1.5
    b_win_hi = cur_beat + (max(lane_x1, TAB_X1) - PLAYHEAD_X) / PX_PER_BEAT + 1.5

    def bx(b: float) -> float:
        return PLAYHEAD_X + (b - cur_beat) * PX_PER_BEAT

    # 1. HEADER: Sections, Progress, Active/Next Chord, Bar & Beat LEDs
    sx_start = 480
    sec_w = 104
    for si, (sb0, sb1, sname) in enumerate(SECTIONS):
        sx0 = sx_start + si * (sec_w + 5)
        state = 1 if (sb0 <= cur_beat < sb1) else (2 if cur_beat >= sb1 else 0)
        sp = assets.section_pills[(sname, state)]
        frame.paste(sp, (sx0, 22), sp)
    prog_w = 8 * (sec_w + 5) - 5
    d.rounded_rectangle([sx_start, 56, sx_start + prog_w, 66], radius=5, fill=(226, 232, 240, 255))
    d.rounded_rectangle([sx_start, 56, sx_start + max(10, int(prog_w * min(1.0, cur_beat / TOTAL_BEATS))), 66],
                        radius=5, fill=COL_PLAY + (255,))

    cur_chord, next_chord = "A", "D/A"
    for ci, (cb, cd, cn) in enumerate(score["chords"]):
        if cb <= cur_beat < cb + cd:
            cur_chord = cn
            next_chord = score["chords"][ci + 1][2] if ci + 1 < len(score["chords"]) else "END"
            break
    d.rounded_rectangle([1372, 20, 1560, 74], radius=10, fill=COL_RHY + (255,))
    stamp_text_cached(frame, d, 1466, 36, f"CHORD: {cur_chord}", 18, (255, 255, 255))
    stamp_text_cached(frame, d, 1466, 60, f"NEXT: {next_chord}", 12, (220, 252, 231))

    cur_bar = min(NUM_BARS, int(cur_beat // 4) + 1)
    beat_in_bar = int(cur_beat % 4)
    d.rounded_rectangle([1574, 20, 1888, 74], radius=10, fill=(241, 245, 249, 255), outline=CARD_BORDER + (255,), width=2)
    d.text((1590, 27), f"BAR {cur_bar:02d}/{NUM_BARS}", font=gf(17, True), fill=INK_DARK + (255,))
    d.text((1590, 51), f"t = {t:5.1f}s / {DURATION:.1f}s", font=gf(12, True), fill=INK_MUTED + (255,))
    for bi in range(4):
        lx = 1756 + bi * 32
        on = (bi == beat_in_bar)
        col_led = COL_VOX2 if (bi == 0 and on) else (COL_PLAY if on else (203, 213, 225))
        d.ellipse([lx - 11, 36, lx + 11, 58], fill=col_led + (255,), outline=INK_DARK + (180,) if on else None, width=2)
        stamp_text_cached(frame, d, lx, 47, str(bi + 1), 12, (255, 255, 255) if on else INK_MUTED)

    # 2. MEASURE & BEAT GRID across DAW Lanes + TAB
    b_first = max(0, int(math.floor(b_win_lo)))
    b_last = min(int(TOTAL_BEATS), int(math.ceil(b_win_hi)))
    for b_int in range(b_first, b_last + 1):
        gx = bx(b_int)
        is_bar = (b_int % 4 == 0)
        if LANE_X0 + 2 <= gx <= lane_x1 - 2:
            col_g = (148, 163, 184, 175) if is_bar else (226, 232, 240, 160)
            w_g = 2 if is_bar else 1
            for _, _, _, ly0, ly1 in LANES:
                d.line([(gx, ly0 + 2), (gx, ly1 - 2)], fill=col_g, width=w_g)
        if TAB_X0 + 2 <= gx <= TAB_X1 - 2:
            col_t = (148, 163, 184, 195) if is_bar else (226, 232, 240, 140)
            d.line([(gx, 774), (gx, 1014)], fill=col_t, width=2 if is_bar else 1)
            if is_bar and b_int < int(TOTAL_BEATS):
                m_num = b_int // 4 + 1
                mp = assets.measure_pills[m_num]
                frame.paste(mp, (int(round(gx + 4)), 730), mp)

    # 3. VERTICAL PLAYHEAD BEAM (Drawn BEFORE active hit badges so text stays 100% crisp)
    d.line([(PLAYHEAD_X, 94), (PLAYHEAD_X, 644)], fill=COL_PLAY + (85,), width=10)
    d.line([(PLAYHEAD_X, 94), (PLAYHEAD_X, 644)], fill=INK_DARK + (210,), width=3)
    d.line([(PLAYHEAD_X, 768), (PLAYHEAD_X, 1022)], fill=COL_PLAY + (85,), width=10)
    d.line([(PLAYHEAD_X, 768), (PLAYHEAD_X, 1022)], fill=INK_DARK + (210,), width=3)
    d.polygon([(PLAYHEAD_X - 8, 90), (PLAYHEAD_X + 8, 90), (PLAYHEAD_X, 102)], fill=COL_PLAY + (255,))
    d.polygon([(PLAYHEAD_X - 8, 766), (PLAYHEAD_X + 8, 766), (PLAYHEAD_X, 778)], fill=COL_PLAY + (255,))

    # 4. INSTRUMENT TIMELINE LANES
    live_text = ["—", "—", cur_chord, "—", "—", "READY"]

    # 4a. VOCALS
    vy0, vy1 = LANES[0][3], LANES[0][4]
    act_vox = []
    for (b, dur_b, m, syl, vid, v0, v1, cp, cs, pid) in score["vocals"]:
        if b + dur_b < b_win_lo or b > b_win_hi:
            continue
        x0, x1 = max(LANE_X0 + 3, bx(b)), min(lane_x1 - 3, bx(b + dur_b))
        if x1 <= x0 + 2:
            continue
        cy = pitch_y(m, vy0 + 18, vy1 - 14, 62, 78)
        col = COL_VOX1 if vid == 1 else COL_VOX2
        is_hit = (b <= cur_beat <= b + dur_b)
        if is_hit:
            act_vox.append((vid, midi_lbl(m)))
        d.rounded_rectangle([x0, cy - 11, x1, cy + 11], radius=8,
                            fill=(255, 255, 255, 255) if is_hit else col + (230,),
                            outline=col + (255,) if is_hit else INK_DARK + (150,), width=3 if is_hit else 1)
        if x1 - x0 >= 22 and LANE_X0 + 18 < 0.5 * (x0 + x1) < lane_x1 - 18:
            txt_c = INK_DARK if (is_hit or vid == 1) else (255, 255, 255)
            stamp_text_cached(frame, d, 0.5 * (x0 + x1), cy, syl.strip(), 12, txt_c)
    if act_vox:
        live_text[0] = " / ".join(f"V{v}:{n}" for v, n in act_vox)

    # 4b. LEAD GUITAR
    ly0, ly1 = LANES[1][3], LANES[1][4]
    active_lead = []
    for (b, dur_b, s, f, bend, tech, m) in score["lead"]:
        if b + dur_b < b_win_lo or b > b_win_hi:
            continue
        x0, x1 = max(LANE_X0 + 3, bx(b)), min(lane_x1 - 3, bx(b + dur_b))
        if x1 <= x0 + 2:
            continue
        cy0 = pitch_y(m, ly0 + 10, ly1 - 10, 50, 83)
        cy1 = pitch_y(m + bend, ly0 + 10, ly1 - 10, 50, 83)
        is_hit = (b <= cur_beat <= b + dur_b)
        if is_hit:
            active_lead.append((s, f, bend, tech, m, cur_beat - b))
        if abs(bend) > 0.1:
            pts = [(x0 + (x1 - x0) * u, cy0 + (cy1 - cy0) * (0.5 - 0.5 * math.cos(math.pi * min(1.0, u * 1.5))))
                   for u in (0.0, 0.25, 0.5, 0.75, 1.0)]
            d.line(pts, fill=COL_LEAD + (255,), width=14 if is_hit else 10)
            if is_hit:
                d.line(pts, fill=(255, 255, 255, 240), width=5)
        else:
            d.rounded_rectangle([x0, cy0 - 8, x1, cy0 + 8], radius=6,
                                fill=(255, 255, 255, 255) if is_hit else COL_LEAD + (230,),
                                outline=COL_LEAD + (255,) if is_hit else INK_DARK + (120,), width=3 if is_hit else 1)
    if active_lead:
        s0, f0, b0, t0, m0, _ = active_lead[0]
        live_text[1] = f"Fr {f0}" + (f"b{int(f0 + b0)}" if b0 else t0) + f" ({midi_lbl(m0)})"

    # 4c. RHYTHM GUITAR
    ry0, ry1 = LANES[2][3], LANES[2][4]
    active_rhy_dt = None
    for (b, dur_b, frets, cname, sdir, acc, is_down) in score["rhythm"]:
        if b + dur_b < b_win_lo or b > b_win_hi:
            continue
        x0, x1 = max(LANE_X0 + 3, bx(b)), min(lane_x1 - 3, bx(b + dur_b))
        if x1 <= x0 + 2:
            continue
        is_hit = (b <= cur_beat <= b + dur_b)
        if is_hit:
            active_rhy_dt = (cur_beat - b) * BEAT_SEC
        pad_v = 12 if is_down else 18
        d.rounded_rectangle([x0, ry0 + pad_v, x1, ry1 - pad_v], radius=8,
                            fill=(255, 255, 255, 255) if is_hit else COL_RHY + (225,),
                            outline=COL_RHY + (255,) if is_hit else INK_DARK + (110,), width=3 if is_hit else 1)
        if x1 - x0 >= 32 and LANE_X0 + 18 < 0.5 * (x0 + x1) < lane_x1 - 18:
            arr_s = "↓" if sdir == "D" else "↑"
            stamp_text_cached(frame, d, 0.5 * (x0 + x1), 0.5 * (ry0 + ry1),
                              f"{cname}{arr_s}", 12, INK_DARK if is_hit else (255, 255, 255))

    # 4d. FENDER RHODES
    ky0, ky1 = LANES[3][3], LANES[3][4]
    for (b, dur_b, notes, vel, lbl) in score["rhodes"]:
        if b + dur_b < b_win_lo or b > b_win_hi:
            continue
        x0, x1 = max(LANE_X0 + 3, bx(b)), min(lane_x1 - 3, bx(b + dur_b))
        if x1 <= x0 + 2:
            continue
        is_hit = (b <= cur_beat <= b + dur_b)
        if is_hit:
            live_text[3] = lbl
        fc = (255, 255, 255, 255) if is_hit else COL_RHOD + (230,)
        oc = COL_RHOD + (255,) if is_hit else None
        for m in notes:
            cy = pitch_y(m, ky0 + 8, ky1 - 8, 52, 81)
            d.rectangle([x0, cy - 4, x1, cy + 4], fill=fc, outline=oc, width=2 if is_hit else 0)

    # 4e. BASS GUITAR
    by0, by1 = LANES[4][3], LANES[4][4]
    for (b, dur_b, m, sl_from, vel) in score["bass"]:
        if b + dur_b < b_win_lo or b > b_win_hi:
            continue
        x0, x1 = max(LANE_X0 + 3, bx(b)), min(lane_x1 - 3, bx(b + dur_b))
        if x1 <= x0 + 2:
            continue
        cy = pitch_y(m, by0 + 11, by1 - 11, 31, 52)
        is_hit = (b <= cur_beat <= b + dur_b)
        if is_hit:
            live_text[4] = midi_lbl(m)
        d.rounded_rectangle([x0, cy - 9, x1, cy + 9], radius=6,
                            fill=(255, 255, 255, 255) if is_hit else COL_BASS + (230,),
                            outline=COL_BASS + (255,) if is_hit else INK_DARK + (110,), width=3 if is_hit else 1)
        if x1 - x0 >= 30 and LANE_X0 + 18 < 0.5 * (x0 + x1) < lane_x1 - 18:
            stamp_text_cached(frame, d, 0.5 * (x0 + x1), cy, midi_lbl(m), 11,
                              INK_DARK if is_hit else (255, 255, 255))

    # 4f. DRUMS
    dy0 = LANES[5][3]
    row_ys = [dy0 + 13 + ri * 21 for ri in range(4)]
    hit_drums = []
    for (b, piece, vel) in score["drums"]:
        if b < b_win_lo or b > b_win_hi:
            continue
        cx = bx(b)
        if not (LANE_X0 + 6 <= cx <= lane_x1 - 6):
            continue
        ri = 0 if piece in ("CRASH", "RIDE", "STICK") else (1 if piece in ("HHC", "HHO") else (2 if piece in ("SNARE", "GHOST", "TOM1", "TOM2", "TOM3") else 3))
        ry = row_ys[ri]
        is_hit = (abs(b - cur_beat) < 0.14)
        if is_hit:
            hit_drums.append(piece)
        col = COL_CYM if ri == 0 else (COL_PLAY if ri == 1 else (COL_DRUM if ri == 2 else COL_VOX2))
        if ri == 0:
            r = 8 if is_hit else 6
            d.polygon([(cx, ry - r), (cx + r, ry), (cx, ry + r), (cx - r, ry)],
                      fill=(255, 255, 255, 255) if is_hit else col + (245,), outline=INK_DARK + (180,))
        elif ri == 1:
            r = 6 if is_hit else 4
            if piece == "HHO":
                d.ellipse([cx - r - 1, ry - r - 1, cx + r + 1, ry + r + 1], outline=col + (255,), width=2)
            else:
                d.line([(cx - r, ry - r), (cx + r, ry + r)], fill=col + (255,), width=2)
                d.line([(cx - r, ry + r), (cx + r, ry - r)], fill=col + (255,), width=2)
        else:
            rx, ryr = (9, 7) if is_hit else (6, 5)
            d.rounded_rectangle([cx - rx, ry - ryr, cx + rx, ry + ryr], radius=4,
                                fill=(255, 255, 255, 255) if is_hit else col + (235,),
                                outline=col + (255,) if is_hit else INK_DARK + (120,), width=2 if is_hit else 1)
    if hit_drums:
        live_text[5] = " + ".join(dict.fromkeys(hit_drums))[:14]

    # Left Track Readouts & Audio-Synced VU Meters
    fi_c = min(fi, TOTAL_FRAMES - 1)
    for idx, (tid, name, col, ly0, ly1) in enumerate(LANES):
        d.text((82, ly0 + 34), live_text[idx], font=gf(14, True), fill=col + (255,))
        vx0, vx1, vy = 44, 210, ly1 - 14
        d.rounded_rectangle([vx0, vy, vx1, vy + 7], radius=3, fill=(226, 232, 240, 255))
        fill_w = max(4, int((vx1 - vx0) * float(vu_matrix[idx, fi_c])))
        d.rounded_rectangle([vx0, vy, vx0 + fill_w, vy + 7], radius=3, fill=col + (255,))

    # 4g. LIVE 1969 ROOFTOP ANIMATED BAND STAGE (x=1480..1902, y=94..644)
    if band_stage is not None:
        st_im = band_stage.render_stage_image(fi, cur_beat, score, score_idx)
        frame.paste(st_im, (STAGE_X0, STAGE_Y0), band_stage.card_mask)
        d.rounded_rectangle([STAGE_X0, STAGE_Y0, STAGE_X1, STAGE_Y1], radius=14,
                            outline=CARD_BORDER + (255,), width=2)

    # 5. LYRICS & PERFORMANCE CUE STRIP
    act_phrases = [p for p in phrase_list if p[2] - 0.5 <= cur_beat <= p[3] + 0.4]
    if act_phrases:
        if len(act_phrases) >= 2:
            for row_i, (_, vid, _, _, items) in enumerate(act_phrases[:2]):
                col_hi = (252, 211, 77) if vid == 1 else (253, 164, 175)
                tag = "V1: " if vid == 1 else "V2: "
                ry = 668 if row_i == 0 else 694
                fnt_l = gf(18, True)
                tokens = [(tag, -1.0, False)] + [(it[3], it[0], it[3].endswith("-")) for it in items]
                widths = [cbox(d, tk[0], fnt_l)[2] - cbox(d, tk[0], fnt_l)[0] + (1 if tk[2] else 7) for tk in tokens]
                wx = W / 2.0 - sum(widths) / 2.0
                for (txt, sb, _), w_px in zip(tokens, widths):
                    c = col_hi if (sb < 0 or cur_beat >= sb) else (148, 163, 184)
                    d.text((wx, ry - 10), txt, font=fnt_l, fill=c + (255,))
                    wx += w_px
        else:
            _, vid, _, _, items = act_phrases[0]
            col_hi = (252, 211, 77) if vid == 1 else (253, 164, 175)
            fnt_l = gf(26, True)
            widths = [cbox(d, it[3], fnt_l)[2] - cbox(d, it[3], fnt_l)[0] + (1 if it[3].endswith("-") else 9) for it in items]
            wx = W / 2.0 - sum(widths) / 2.0
            for it, w_px in zip(items, widths):
                c = col_hi if cur_beat >= it[0] else (148, 163, 184)
                d.text((wx, 667), it[3], font=fnt_l, fill=c + (255,))
                wx += w_px
    else:
        if 55.5 <= cur_beat < 72.5:
            cue = "TELECASTER SOLO  •  A MAJOR PENTATONIC + MIXOLYDIAN b7  •  WATCH FRETS 5 → 12 → 17!"
        elif cur_beat < 8.0:
            cue = "COUNT-IN & SIGNATURE A-MAJOR PEDAL RIFF  •  P-90 RHYTHM + TELECASTER HOOK"
        else:
            cue = "ROOFTOP OUTRO TAG:  D  →  C  →  G  →  A9  (SYNCOPATED FULL-BAND FINISH!)"
        ctext(d, W / 2.0, 681, cue, gf(21, True), (252, 211, 77, 255))

    # 6. BOTTOM-LEFT: CHORD BOX + ANIMATED VIBRATING FRETBOARD (0..17)
    cd_im = assets.chord_diagrams[cur_chord]
    frame.paste(cd_im, (24, 726), cd_im)
    d.text((186, 758), f"Rhythm Shape: {cur_chord}", font=gf(16, True), fill=COL_RHY + (255,))
    lead_msg = f"Lead: {live_text[1]}" if active_lead else "Lead: Waiting for next fill..."
    d.text((186, 785), lead_msg, font=gf(15, True), fill=COL_LEAD + (255,) if active_lead else INK_MUTED + (255,))

    c_frets = CHORD_SHAPES[cur_chord]
    lead_by_s = {ln[0]: ln for ln in active_lead}
    for s in range(6):
        sy = FB_STR_YS[s]
        if s in lead_by_s:
            _, f_l, bend_l, _, _, dt_b = lead_by_s[s]
            fx_l = fb_fret_x(f_l)
            d.line([(FB_X0 - 6, sy), (fx_l, sy)], fill=COL_LEAD + (210,), width=3)
            dt_sec = dt_b * BEAT_SEC
            amp_v = 4.2 * math.exp(-dt_sec * 3.5)
            pts_v = [(fx_l + (FB_X1 + 4 - fx_l) * (k / 14.0),
                      sy + amp_v * math.sin(math.pi * (k / 14.0)) * math.sin(dt_sec * 85.0 + k))
                     for k in range(15)]
            d.line(pts_v, fill=COL_LEAD + (245,), width=3)
        elif active_rhy_dt is not None and c_frets[s] >= 0 and active_rhy_dt < 0.55:
            fx_r = fb_fret_x(c_frets[s])
            amp_v = 2.6 * math.exp(-active_rhy_dt * 4.5)
            pts_v = [(fx_r + (FB_X1 + 4 - fx_r) * (k / 12.0),
                      sy + amp_v * math.sin(math.pi * (k / 12.0)) * math.sin(active_rhy_dt * 75.0 + k))
                     for k in range(13)]
            d.line(pts_v, fill=COL_RHY + (235,), width=max(1, 3 - s // 2))
        else:
            d.line([(FB_X0 - 6, sy), (FB_X1 + 4, sy)], fill=(71, 85, 105, 235), width=max(1, 3 - s // 2))

        f_rhy = c_frets[s]
        if f_rhy >= 0:
            fx = fb_fret_x(f_rhy)
            d.ellipse([fx - 8, sy - 8, fx + 8, sy + 8], fill=COL_RHY + (215,), outline=(255, 255, 255, 255), width=2)

    for (s, f, bend, tech, m, _) in active_lead:
        sy = FB_STR_YS[s]
        fx = fb_fret_x(f)
        d.ellipse([fx - 13, sy - 13, fx + 13, sy + 13], fill=(255, 255, 255, 225), outline=COL_VOX1 + (255,), width=3)
        d.ellipse([fx - 10, sy - 10, fx + 10, sy + 10], fill=COL_LEAD + (255,), outline=(255, 255, 255, 255), width=2)
        stamp_text_cached(frame, d, fx, sy, str(f), 11, (255, 255, 255))
        if abs(bend) > 0.1:
            d.line([(fx + 10, sy - 4), (fx + 18, sy - 16)], fill=COL_VOX1 + (255,), width=3)
            stamp_text_cached(frame, d, fx + 24, sy - 18, f"b{int(f + bend)}", 11, (180, 83, 9))

    # 7. BOTTOM-RIGHT: SCROLLING 6-STRING GUITAR TAB (e B G D A E)
    for (cb, cd, cn) in score["chords"]:
        if cb + cd < b_win_lo or cb > b_win_hi:
            continue
        cx = bx(cb)
        if TAB_X0 + 6 <= cx <= TAB_X1 - 54:
            cp = assets.chord_top_pills[cn]
            frame.paste(cp, (int(round(cx)), 754), cp)

    for (b, dur_b, frets, cname, sdir, acc, is_down) in score["rhythm"]:
        if b < b_win_lo or b > b_win_hi:
            continue
        cx = bx(b)
        if not (TAB_X0 + 18 <= cx <= TAB_X1 - 18):
            continue
        has_lead = any(abs(lb - b) < 0.32 for lb in lead_beats)
        is_hit = (abs(b - cur_beat) < 0.18)
        arr_s = "↓" if sdir == "D" else "↑"
        stamp_text_cached(frame, d, cx, 1036, arr_s, 16, COL_RHY if is_hit else INK_MUTED)
        if not has_lead and is_down:
            mode_r = "rhy_hit" if is_hit else "rhy"
            for s, f in enumerate(frets):
                if f < 0:
                    continue
                sy = TAB_STR_YS[5 - s]
                sp = assets.tab_badges[(mode_r, f)]
                frame.paste(sp, (int(round(cx - sp.width / 2.0)), int(round(sy - sp.height / 2.0))), sp)

    vis_lead = [ln for ln in score["lead"] if b_win_lo <= ln[0] <= b_win_hi]
    for idx_l, (b, dur_b, s, f, bend, tech, m) in enumerate(vis_lead):
        cx = bx(b)
        if not (TAB_X0 + 18 <= cx <= TAB_X1 - 18):
            continue
        sy = TAB_STR_YS[5 - s]
        is_hit = (b <= cur_beat <= b + dur_b)
        if tech == "~":
            max_w_px = min(44.0, max(14.0, dur_b * PX_PER_BEAT - 20.0))
            n_w = max(3, int(max_w_px / 5.0))
            w_pts = [(cx + 16 + k * 5, sy + (3 if k % 2 else -3)) for k in range(n_w)]
            if len(w_pts) >= 2:
                d.line(w_pts, fill=COL_LEAD + (220,), width=2)
        if abs(bend) > 0.1:
            tgt_f = int(round(f + bend))
            bx_end = min(TAB_X1 - 18, cx + 34)
            d.line([(cx + 14, sy), (cx + 23, sy - 14), (bx_end, sy - 20)], fill=COL_VOX1 + (255,), width=3)
            stamp_text_cached(frame, d, bx_end + 8, sy - 22, str(tgt_f), 12, (180, 83, 9))
        if tech in ("h", "p", "/", "\\") and idx_l + 1 < len(vis_lead):
            nb, _, ns, nf, *_ = vis_lead[idx_l + 1]
            if ns == s and 0.05 < nb - b < 0.85:
                nx = bx(nb)
                if nx <= TAB_X1 - 12:
                    if tech in ("/", "\\"):
                        d.line([(cx + 13, sy + 4 if tech == "/" else sy - 4),
                                (nx - 13, sy - 4 if tech == "/" else sy + 4)], fill=COL_LEAD + (255,), width=3)
                    else:
                        d.arc([cx, sy - 25, nx, sy - 6], 190, 350, fill=COL_LEAD + (255,), width=2)
                        stamp_text_cached(frame, d, 0.5 * (cx + nx), sy - 26, tech, 12, COL_LEAD)
        sp = assets.tab_badges[("hit" if is_hit else "lead", f)]
        frame.paste(sp, (int(round(cx - sp.width / 2.0)), int(round(sy - sp.height / 2.0))), sp)

    return frame


# ==============================================================================
# 8. MULTI-CORE PARALLEL WORKER & EXPORT PIPELINE
# ==============================================================================
def _render_chunk_worker(args):
    chunk_idx, f0, f1, seg_path, score, vu_matrix, show_band, band_style = args
    assets = Assets(show_band=show_band)
    phrase_list = build_phrase_list(score)
    score_idx = build_score_indices(score)
    band_stage = RooftopBandStage(band_style=band_style) if show_band else None

    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "pipe:0", "-an",
        "-c:v", "libx264", "-preset", "fast", "-crf", "17",
        "-threads", "2", "-pix_fmt", "yuv420p",
        "-video_track_timescale", "60000", seg_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for fi in range(f0, f1):
        im = render_frame(fi, assets, score, phrase_list, score_idx, vu_matrix, band_stage)
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    err = proc.stderr.read() if proc.stderr else b""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"Chunk {chunk_idx} ffmpeg failed ({ret}):\n{err.decode(errors='ignore')}")
    return seg_path


def main():
    out_path = OUTPUT_MP4
    workers = min(4, os.cpu_count() or 1)
    show_band = True
    band_style = "rooftop"

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--single":
            workers = 1
        elif arg == "--no-band":
            show_band = False
        elif arg == "--band-style" and i + 1 < len(args):
            band_style = args[i + 1].strip()
            i += 1
        elif arg.startswith("--band-style="):
            band_style = arg.split("=", 1)[1].strip()
        elif arg == "--workers" and i + 1 < len(args):
            workers = max(1, int(args[i + 1]))
            i += 1
        elif arg.startswith("--workers="):
            workers = max(1, int(arg.split("=", 1)[1]))
        elif not arg.startswith("--") and arg.endswith(".mp4"):
            out_path = os.path.abspath(arg)
        i += 1

    is_interactive = (
        "pyrepl" in sys.argv[0].lower()
        or not hasattr(sys.modules.get("__main__"), "__file__")
        or not os.path.isfile(sys.argv[0])
    )
    if is_interactive and workers > 1:
        print("[Notice] Interactive Python REPL detected; switching to single-process rendering.")
        workers = 1

    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found on PATH! Please install ffmpeg.")

    t_start = time.time()
    band_msg = f"band={band_style}" if (show_band and HAS_BAND_ANIM) else "no-band"
    print(f"=== GOOD FEELING Playthrough Generator ({W}x{H} @ {FPS}fps, {DURATION:.1f}s, {workers} workers, {band_msg}) ===")
    score = build_score()

    with tempfile.TemporaryDirectory() as tmpdir:
        print("[1/3] Synthesizing full band stems (Telecaster, P-90, Rhodes, Bass, Drums, Dual Vocals)...")
        wav_path, vu_matrix = build_full_audio(score, tmpdir)
        print(f"      Master audio synthesized in {time.time() - t_start:.1f}s!")

        if workers <= 1:
            print("[2/3] Rendering single-process 1080p60 stream...")
            assets = Assets(show_band=show_band)
            phrase_list = build_phrase_list(score)
            score_idx = build_score_indices(score)
            band_stage = RooftopBandStage(band_style=band_style) if show_band else None
            cmd = [
                "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
                "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                "-i", "pipe:0", "-i", wav_path,
                "-c:v", "libx264", "-preset", "fast", "-crf", "17",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart", "-shortest", out_path,
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            assert proc.stdin is not None
            for fi in range(TOTAL_FRAMES):
                im = render_frame(fi, assets, score, phrase_list, score_idx, vu_matrix, band_stage)
                proc.stdin.write(im.tobytes())
                if (fi + 1) % (FPS * 10) == 0 or fi == TOTAL_FRAMES - 1:
                    pct = 100.0 * (fi + 1) / TOTAL_FRAMES
                    print(f"    Frame {fi + 1}/{TOTAL_FRAMES} ({pct:5.1f}%) | elapsed {time.time() - t_start:5.1f}s")
            proc.stdin.close()
            err = proc.stderr.read() if proc.stderr else b""
            if proc.wait() != 0:
                raise RuntimeError(err.decode(errors="ignore"))
        else:
            print(f"[2/3] Rendering {TOTAL_FRAMES} frames across {workers} parallel CPU cores...")
            chunk_size = math.ceil(TOTAL_FRAMES / workers)
            tasks = []
            for ci in range(workers):
                f0 = ci * chunk_size
                f1 = min(TOTAL_FRAMES, (ci + 1) * chunk_size)
                if f0 < f1:
                    seg_p = os.path.join(tmpdir, f"seg_{ci:02d}.mp4")
                    tasks.append((ci, f0, f1, seg_p, score, vu_matrix, show_band, band_style))
            with ProcessPoolExecutor(max_workers=workers) as ex:
                seg_files = list(ex.map(_render_chunk_worker, tasks))

            print("[3/3] Lossless concat + AAC audio mux...")
            concat_txt = os.path.join(tmpdir, "concat.txt")
            with open(concat_txt, "w", encoding="utf-8") as cf:
                for sp in seg_files:
                    safe_sp = sp.replace("\\", "/").replace("'", "'\\''")
                    cf.write(f"file '{safe_sp}'\n")
            subprocess.run(
                ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt,
                 "-i", wav_path, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                 "-movflags", "+faststart", "-shortest", out_path],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
            )

    size_mb = os.path.getsize(out_path) / (1024.0 * 1024.0)
    print(f"\n[DONE] Saved Master Video: {out_path} ({size_mb:.2f} MB) in {time.time() - t_start:.1f}s!")


if __name__ == "__main__":
    main()
