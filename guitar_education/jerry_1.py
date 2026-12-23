#!/usr/bin/env python3
"""
PRO JERRY GARCIA PLAY-ALONG - 6-Minute Extended Solo in B & E Major/Mixolydian
==============================================================================
1080p60 Dark-Studio Real-Time Guitar TAB & 22-Fret Neck Visualizer

Features:
  - 6-Movement, 160-Bar (~6m 08s) Jerry Garcia / Grateful Dead Style Jam:
      1. Scarlet Breeze         (B-E-F#7 • Twin Clean Sparkle)
      2. Fire on the Mountain   (B7-A-E  • Real DSP Mu-Tron III Envelope Filter)
      3. Alligator Sunshine     (E-B-A-C#m7 • Singing E Mixolydian & Sliding 6ths)
      4. Bird Song Drift        (Emaj7-Bm7-A6 • Dynamic Pullback & Floating Arpeggios)
      5. The Great Escalation   (B-A-E  • Tiger Peak Drive & Chromatic Waves)
      6. Sunshine Climax        (B-E-F#-B • High-Fret Zenith & Sweet Resolution)
  - Crystal-Clear Zero-Overlap Scrolling TAB (clipped viewport, sustain tails,
    slur arcs, slide strokes, bend arrows, vibrato waves)
  - 3-Tier Live 22-Fret Neck (Gold Chord Roots, Colored Chord Tones, Scale Map,
    Afterglow Trails, Animated String Bends, Real-Time Interval Readout)
  - 5-Piece Synthesized Band: Bill/Mickey Drums, Phil Melodic Bass, Bob Stereo
    Rhythm Guitar, B3/Rhodes Pad, & Waveguide Jerry Lead w/ JBL Cab + Mu-Tron III

Usage:
  python3 pro_jerry_garcia_playalong.py                  # Full 6m 08s (1080p60)
  python3 pro_jerry_garcia_playalong.py --no-lead        # Backing Track Jam Mode
  python3 pro_jerry_garcia_playalong.py --fps 30         # 2x faster render
  python3 pro_jerry_garcia_playalong.py --workers 4      # Custom CPU worker count
  python3 pro_jerry_garcia_playalong.py --preview 30     # Fast 30s sample render
"""

import os
import sys
import math
import time
import wave
import bisect
import random
import shutil
import tempfile
import subprocess
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor
from typing import List, Tuple, Dict, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ==============================================================================
# 1. CONFIGURATION & STUDIO PALETTE
# ==============================================================================
W, H = 1920, 1080
FPS = 60
SR = 44100
BPM = 106
SPB = 60.0 / BPM
OUTPUT_DEFAULT = os.path.join(os.getcwd(), "pro_jerry_garcia_playalong_1080p60.mp4")

BG_TOP = (9, 13, 23)
BG_BOT = (16, 23, 38)
PANEL_BG = (19, 27, 43)
PANEL_BORDER = (51, 65, 85)
INK_LIGHT = (241, 245, 249)
INK_MUTED = (148, 163, 184)

NECK_BG = (28, 21, 18)
NECK_GRAIN = (38, 28, 24)
OPEN_TRAY_BG = (16, 22, 34)
NUT_COLOR = (232, 224, 206)
FRET_WIRE = (156, 169, 188)
INLAY_COLOR = (74, 67, 62)
STRING_BASE = (156, 169, 188)

TAB_BG = (12, 17, 29)
TAB_LINE = (52, 67, 89)

OPEN_MIDI = [40, 45, 50, 55, 59, 64]  # E2 A2 D3 G3 B3 E4
STRING_NAMES = ["E", "A", "D", "G", "B", "e"]
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Fretboard Geometry (22 Frets + Open Nut Tray)
NECK_X0 = 152
NECK_X1 = 1844
NUT_OPEN_X = 122
NECK_Y0 = 212
NECK_Y1 = 446
STRING_YS = [427, 388, 349, 310, 271, 232]  # 0=Low E (bottom) .. 5=High e (top)
STRING_THICK = [4.4, 3.8, 3.2, 2.6, 2.1, 1.7]
NECK_CROP_X0, NECK_CROP_Y0 = 96, 200
NECK_CROP_W, NECK_CROP_H = 1764, 256

# TAB Clipped Viewport Geometry
TAB_BOX_X0, TAB_BOX_Y0, TAB_BOX_X1, TAB_BOX_Y1 = 48, 508, 1872, 858
TAB_VP_X0, TAB_VP_Y0 = 122, 514
TAB_VP_W, TAB_VP_H = 1730, 336
TAB_PLAYHEAD_LOCAL_X = 300
PX_PER_SEC = 400.0
TAB_LOCAL_YS = [296, 248, 200, 152, 104, 56]  # 0=Low E (bottom) .. 5=High e (top), 48px gap


def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else (hi if v > hi else v)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def blend_rgb(bg: Tuple[int, int, int], fg: Tuple[int, int, int], alpha: float) -> Tuple[int, int, int]:
    return (
        int(bg[0] + (fg[0] - bg[0]) * alpha),
        int(bg[1] + (fg[1] - bg[1]) * alpha),
        int(bg[2] + (fg[2] - bg[2]) * alpha),
    )


def build_fret_wires(num_frets: int = 22) -> List[float]:
    geo = [0.0]
    acc = 0.0
    for f in range(1, num_frets + 1):
        acc += 2.0 ** (-f / 12.0)
        geo.append(acc)
    geo = [g / acc for g in geo]
    return [
        NECK_X0 + (0.72 * (f / float(num_frets)) + 0.28 * geo[f]) * (NECK_X1 - NECK_X0)
        for f in range(num_frets + 1)
    ]


FRET_WIRES = build_fret_wires(22)


def fret_center_x(fret: float) -> float:
    if fret <= 0.0:
        return float(NUT_OPEN_X)
    f_lo = int(math.floor(fret))
    frac = fret - f_lo
    if f_lo >= 22:
        return 0.5 * (FRET_WIRES[21] + FRET_WIRES[22])
    c0 = 0.5 * (FRET_WIRES[max(0, f_lo - 1)] + FRET_WIRES[f_lo])
    c1 = 0.5 * (FRET_WIRES[f_lo] + FRET_WIRES[min(22, f_lo + 1)])
    return lerp(c0, c1, frac)


# ==============================================================================
# 2. HARMONIC DEFINITIONS & JERRY GARCIA 6-MINUTE SOLO COMPOSER
# ==============================================================================
B_MIXO   = [11, 1, 3, 4, 6, 8, 9]
B_MAJ    = [11, 1, 3, 4, 6, 8, 10]
B_DORIAN = [11, 1, 2, 4, 6, 8, 9]
E_MIXO   = [4, 6, 8, 9, 11, 1, 2]
E_MAJ    = [4, 6, 8, 9, 11, 1, 3]
A_MIXO   = [9, 11, 1, 2, 4, 6, 7]

CHORD_DEFS: Dict[str, dict] = {
    "B":      {"root": 11, "tones": [11, 3, 6],      "bass": 47, "voicing": [-1, 2, 4, 4, 4, -1]},
    "B7":     {"root": 11, "tones": [11, 3, 6, 9],   "bass": 47, "voicing": [-1, 2, 4, 2, 4, -1]},
    "Bmaj7":  {"root": 11, "tones": [11, 3, 6, 10],  "bass": 47, "voicing": [-1, 2, 4, 3, 4, -1]},
    "B7sus4": {"root": 11, "tones": [11, 4, 6, 9],   "bass": 47, "voicing": [-1, 2, 4, 2, 5, -1]},
    "Bm7":    {"root": 11, "tones": [11, 2, 6, 9],   "bass": 47, "voicing": [-1, 2, 4, 2, 3, -1]},
    "E":      {"root": 4,  "tones": [4, 8, 11],      "bass": 40, "voicing": [0, 7, 6, 4, 5, -1]},
    "E7":     {"root": 4,  "tones": [4, 8, 11, 2],   "bass": 40, "voicing": [0, 7, 6, 7, 5, -1]},
    "Emaj7":  {"root": 4,  "tones": [4, 8, 11, 3],   "bass": 40, "voicing": [-1, 7, 9, 8, 9, 7]},
    "A":      {"root": 9,  "tones": [9, 1, 4],       "bass": 45, "voicing": [-1, 0, 7, 6, 5, -1]},
    "A6":     {"root": 9,  "tones": [9, 1, 4, 6],    "bass": 45, "voicing": [-1, 0, 7, 6, 7, 5]},
    "F#":     {"root": 6,  "tones": [6, 10, 1],      "bass": 42, "voicing": [2, 4, 4, 3, 2, -1]},
    "F#7":    {"root": 6,  "tones": [6, 10, 1, 4],   "bass": 42, "voicing": [2, 4, 2, 3, 2, -1]},
    "F#m7":   {"root": 6,  "tones": [6, 9, 1, 4],    "bass": 42, "voicing": [2, 4, 2, 2, 2, -1]},
    "C#m7":   {"root": 1,  "tones": [1, 4, 8, 11],   "bass": 49, "voicing": [-1, 4, 6, 4, 5, 4]},
}


def scale_for_chord(cname: str, base_mode: List[int]) -> List[int]:
    if cname == "Bm7":
        return B_DORIAN
    if cname in ("A", "A6"):
        return A_MIXO
    if cname in ("F#", "F#7"):
        return [6, 8, 10, 11, 1, 3, 4]
    if cname in ("F#m7", "C#m7", "Emaj7"):
        return E_MAJ
    if cname == "Bmaj7":
        return B_MAJ
    return base_mode


def midi_candidates(pc_set: List[int], m_lo: int, m_hi: int) -> List[int]:
    pcs = set(pc_set)
    return [m for m in range(m_lo, m_hi + 1) if (m % 12) in pcs]


def nearest_scale_midi(target_m: int, pc_list: List[int], m_lo: int, m_hi: int) -> int:
    cands = midi_candidates(pc_list, m_lo, m_hi)
    if not cands:
        return max(m_lo, min(m_hi, target_m))
    return min(cands, key=lambda m: (abs(m - target_m), m))


def nearest_chord_midi(target_m: int, cname: str, m_lo: int, m_hi: int, prefer_3rd_7th: bool = True) -> int:
    tones = CHORD_DEFS[cname]["tones"]
    cands = midi_candidates(tones, m_lo, m_hi)
    if not cands:
        return nearest_scale_midi(target_m, tones, m_lo, m_hi)
    root = CHORD_DEFS[cname]["root"]
    return min(cands, key=lambda m: abs(m - target_m) + (-1.5 if (prefer_3rd_7th and (m % 12) != root) else 0.0))


def find_best_sf(midi_note: int, cur_s: int, cur_f: int, pos_lo: int, pos_hi: int,
                 pref_strings: Tuple[int, ...] = (2, 3, 4, 5)) -> Tuple[int, int]:
    while midi_note > 86:
        midi_note -= 12
    while midi_note < 40:
        midi_note += 12
    cands = []
    for s in pref_strings:
        f = midi_note - OPEN_MIDI[s]
        if 0 <= f <= 22:
            box_pen = 0.0
            if f < pos_lo:
                box_pen = (pos_lo - f) * 3.2
            elif f > pos_hi:
                box_pen = (f - pos_hi) * 3.2
            jump_pen = abs(f - cur_f) * 1.15 + abs(s - cur_s) * 0.85
            open_pen = 3.0 if (f == 0 and pos_lo > 2) else 0.0
            cands.append((box_pen + jump_pen + open_pen, s, f))
    if not cands:
        for s in range(6):
            f = midi_note - OPEN_MIDI[s]
            if 0 <= f <= 22:
                cands.append((abs(f - cur_f) + 25.0, s, f))
    cands.sort()
    return cands[0][1], cands[0][2]


def build_jerry_solo():
    movements = [
        {
            "id": 1, "name": "SCARLET BREEZE",
            "subtitle": "Warm Neck Pickup • B & E Major/Mixolydian Lyricism",
            "mode_name": "B Mixolydian", "base_scale": B_MIXO, "root_pc": 11,
            "tone": "Twin Clean Sparkle", "mutron": False, "drive": 1.38,
            "drum_style": "dead_shuffle", "color": (56, 189, 248),
            "bars": 24,
            "cycle": ["B", "E", "B", "E", "B", "E", "F#7", "B"],
        },
        {
            "id": 2, "name": "FIRE ON THE MOUNTAIN",
            "subtitle": "Mu-Tron III Envelope Filter • Syncopated B7-A-E Funk",
            "mode_name": "B Mixo / A Mixo", "base_scale": B_MIXO, "root_pc": 11,
            "tone": "Mu-Tron III Envelope", "mutron": True, "drive": 1.48,
            "drum_style": "dead_funk", "color": (245, 158, 11),
            "bars": 28,
            "cycle": ["B7", "B7", "A", "A", "B7", "E", "A", "B7"],
        },
        {
            "id": 3, "name": "ALLIGATOR SUNSHINE",
            "subtitle": "Singing E Mixolydian • Sliding 6ths & Triplet Cascades",
            "mode_name": "E Mixolydian", "base_scale": E_MIXO, "root_pc": 4,
            "tone": "Alligator Tube Shine", "mutron": False, "drive": 1.68,
            "drum_style": "dead_bounce", "color": (16, 185, 129),
            "bars": 32,
            "cycle": ["E", "B", "A", "E", "C#m7", "B", "A", "E"],
        },
        {
            "id": 4, "name": "BIRD SONG DRIFT",
            "subtitle": "Dynamic Pullback • Floating Arpeggios & Spacey Reverb",
            "mode_name": "E Maj / B Dorian", "base_scale": E_MAJ, "root_pc": 4,
            "tone": "Glassy Tape Echo", "mutron": False, "drive": 1.18,
            "drum_style": "dead_space", "color": (167, 139, 250),
            "bars": 28,
            "cycle": ["Emaj7", "Emaj7", "Bm7", "Bm7", "A6", "A6", "F#m7", "B7sus4"],
        },
        {
            "id": 5, "name": "THE GREAT ESCALATION",
            "subtitle": "Tiger Peak Drive • Climbing B-A-E Chromatic Waves",
            "mode_name": "B / E Mixolydian", "base_scale": B_MIXO, "root_pc": 11,
            "tone": "Tiger Overdrive", "mutron": False, "drive": 2.02,
            "drum_style": "dead_jam", "color": (244, 63, 94),
            "bars": 32,
            "cycle": ["B", "A", "E", "E", "B", "A", "E", "B7"],
        },
        {
            "id": 6, "name": "SUNSHINE CLIMAX",
            "subtitle": "High-Fret Zenith & Sweet Home B Major Resolution",
            "mode_name": "B Major / Mixolydian", "base_scale": B_MAJ, "root_pc": 11,
            "tone": "Tiger Full Sing", "mutron": False, "drive": 2.18,
            "drum_style": "dead_climax", "color": (251, 191, 36),
            "bars": 16,
            "cycle": ["B", "E", "F#", "E", "B", "E", "F#", "E", "B", "A", "E", "B", "E", "F#7", "B", "B"],
        },
    ]

    rng = random.Random(19770508)
    bar_chords = []
    bar_meta = []
    for mv in movements:
        cyc = mv["cycle"]
        for bi in range(mv["bars"]):
            bar_chords.append(cyc[bi % len(cyc)])
            bar_meta.append((mv, bi))

    notes = []
    cur_s, cur_f = 3, 8
    cur_m = OPEN_MIDI[cur_s] + cur_f
    recent_midis = [cur_m]

    def add_note(b_abs, d_beats, s, f, tech="", bend=0.0, vib=0.0, mv_id=1):
        notes.append([b_abs, max(0.10, d_beats), int(s), int(f), tech, float(bend), float(vib), mv_id])

    def emit_motif(b0, motif, mv_id):
        nonlocal cur_s, cur_f, cur_m
        for db, dd, s, f, tech, bend, vib in motif:
            add_note(b0 + db, dd, s, f, tech, bend, vib, mv_id)
            cur_s, cur_f = s, f
            cur_m = OPEN_MIDI[s] + f
            recent_midis.append(cur_m)

    def pick_next_midi(cands, target_m, avoid_recent=True):
        if not cands:
            return target_m
        recent_set = set(recent_midis[-2:]) if avoid_recent else set()
        return min(cands, key=lambda m: abs(m - target_m) + (5.5 if m in recent_set else 0.0))

    SIG_OPEN = [
        (0.0, 0.45, 3, 7, "",  0.0, 0.0), (0.5, 0.45, 3, 8, "h", 0.0, 0.0),
        (1.0, 0.45, 4, 7, "",  0.0, 0.0), (1.5, 0.90, 5, 7, "~", 0.0, 0.22),
        (2.5, 0.45, 4, 9, "",  0.0, 0.0), (3.0, 0.45, 4, 7, "p", 0.0, 0.0),
        (3.5, 0.45, 3, 8, "",  0.0, 0.0),
        (4.0, 1.10, 3, 9, "~", 0.0, 0.22),(5.5, 0.45, 4, 9, "/", 0.0, 0.0),
        (6.0, 0.45, 5, 7, "",  0.0, 0.0), (6.5, 0.45, 4, 10,"",  0.0, 0.0),
        (7.0, 0.90, 4, 9, "~", 0.0, 0.24),
    ]
    SIG_SUGAREE = [
        (0.0, 0.45, 3, 8, "",  0.0, 0.0), (0.5, 0.45, 4, 7, "",  0.0, 0.0),
        (1.0, 0.45, 4, 9, "h", 0.0, 0.0), (1.5, 0.90, 4, 10,"~", 0.0, 0.20),
        (2.5, 0.45, 4, 9, "p", 0.0, 0.0), (3.0, 0.45, 4, 7, "p", 0.0, 0.0),
        (3.5, 0.45, 3, 9, "",  0.0, 0.0),
        (4.0, 0.45, 3, 11,"/", 0.0, 0.0), (4.5, 0.45, 4, 10,"",  0.0, 0.0),
        (5.0, 0.45, 4, 12,"h", 0.0, 0.0), (5.5, 0.45, 5, 11,"",  0.0, 0.0),
        (6.0, 0.45, 5, 12,"h", 0.0, 0.0), (6.5, 0.45, 5, 11,"p", 0.0, 0.0),
        (7.0, 0.90, 4, 12,"~", 0.0, 0.22),
    ]
    SIG_MUTRON = [
        (0.0, 0.22, 3, 7, "",  0.0, 0.0), (0.25,0.22, 3, 8, "h", 0.0, 0.0),
        (0.75,0.22, 4, 7, "",  0.0, 0.0), (1.0, 0.45, 4, 10,"h", 0.0, 0.0),
        (1.5, 0.45, 4, 7, "p", 0.0, 0.0), (2.25,0.22, 3, 8, "",  0.0, 0.0),
        (2.5, 0.45, 2, 9, "",  0.0, 0.0), (3.25,0.22, 3, 7, "",  0.0, 0.0),
        (3.5, 0.45, 3, 8, "h", 0.0, 0.0),
        (4.0, 0.45, 5, 7, "",  0.0, 0.0), (4.75,0.22, 4, 10,"",  0.0, 0.0),
        (5.0, 0.45, 4, 7, "p", 0.0, 0.0), (5.75,0.22, 3, 8, "",  0.0, 0.0),
        (6.0, 0.45, 2, 9, "",  0.0, 0.0), (6.5, 0.45, 2, 7, "p", 0.0, 0.0),
    ]
    SIG_SIXTHS_E = [
        (0.0, 0.65, 3, 9,  "",  0.0, 0.0), (0.0, 0.65, 5, 9,  "",  0.0, 0.0),
        (0.75,0.65, 3, 11, "/", 0.0, 0.0), (0.75,0.65, 5, 10, "/", 0.0, 0.0),
        (1.5, 1.35, 3, 13, "~", 0.0, 0.22),(1.5, 1.35, 5, 12, "~", 0.0, 0.22),
        (3.5, 0.45, 5, 12, "",  0.0, 0.0),
        (4.0, 0.45, 3, 11, "",  0.0, 0.0), (4.0, 0.45, 5, 11, "",  0.0, 0.0),
        (4.5, 0.45, 3, 9,  "",  0.0, 0.0), (4.5, 0.45, 5, 9,  "",  0.0, 0.0),
        (5.0, 0.90, 3, 8,  "~", 0.0, 0.22),(5.0, 0.90, 5, 7,  "~", 0.0, 0.22),
        (6.5, 0.45, 4, 7,  "",  0.0, 0.0), (7.0, 0.90, 3, 8,  "~", 0.0, 0.20),
    ]
    SIG_BIRDSONG = [
        (0.0, 0.70, 3, 8,  "",  0.0, 0.0), (0.75,0.70, 4, 9,  "",  0.0, 0.0),
        (1.5, 1.25, 5, 11, "~", 0.0, 0.22),(3.0, 0.45, 5, 9,  "p", 0.0, 0.0),
        (3.5, 0.45, 5, 7,  "p", 0.0, 0.0),
        (4.0, 0.70, 4, 9,  "",  0.0, 0.0), (4.75,0.70, 3, 9,  "",  0.0, 0.0),
        (5.5, 1.85, 3, 8,  "~", 0.0, 0.24),
    ]
    SIG_ESCALATION = [
        (0.0, 0.22, 3, 11, "",  0.0, 0.0), (0.25,0.22, 3, 13, "h", 0.0, 0.0),
        (0.5, 0.22, 4, 12, "",  0.0, 0.0), (0.75,0.22, 4, 14, "h", 0.0, 0.0),
        (1.0, 0.45, 5, 11, "",  0.0, 0.0), (1.5, 0.45, 5, 14, "h", 0.0, 0.0),
        (2.0, 0.90, 5, 14, "b2",2.0, 0.20),(3.0, 0.45, 5, 14, "",  0.0, 0.0),
        (3.5, 0.45, 5, 12, "p", 0.0, 0.0),
        (4.0, 0.22, 5, 14, "h", 0.0, 0.0), (4.25,0.22, 5, 12, "p", 0.0, 0.0),
        (4.5, 0.22, 5, 10, "p", 0.0, 0.0), (4.75,0.22, 4, 12, "",  0.0, 0.0),
        (5.0, 0.90, 4, 14, "~", 0.0, 0.22),(6.5, 0.45, 4, 12, "p", 0.0, 0.0),
        (7.0, 0.90, 3, 13, "~", 0.0, 0.22),
    ]
    SIG_FINALE = [
        (0.0, 1.35, 4, 17, "b2", 2.0, 0.25),(1.5, 0.45, 4, 17, "",   0.0, 0.0),
        (2.0, 0.45, 4, 16, "p",  0.0, 0.0), (2.5, 0.45, 5, 16, "",   0.0, 0.0),
        (3.0, 0.90, 5, 19, "b2", 2.0, 0.25),
        (4.0, 0.90, 5, 19, "~",  0.0, 0.26),(5.0, 0.45, 5, 18, "p",  0.0, 0.0),
        (5.5, 0.45, 5, 14, "p",  0.0, 0.0), (6.0, 0.45, 4, 17, "",   0.0, 0.0),
        (6.5, 0.45, 4, 14, "p",  0.0, 0.0), (7.0, 0.90, 3, 15, "~",  0.0, 0.24),
        (8.0, 0.90, 3, 16, "~",  0.0, 0.22),(9.0, 0.45, 4, 16, "",   0.0, 0.0),
        (9.5, 0.45, 4, 14, "p",  0.0, 0.0), (10.0,0.90, 4, 12, "~",  0.0, 0.22),
        (11.0,0.45, 3, 11, "",   0.0, 0.0), (11.5,0.45, 3, 8,  "",   0.0, 0.0),
        (12.0,3.50, 3, 4,  "~",  0.0, 0.26),(12.0,3.50, 4, 4,  "",   0.0, 0.0),
    ]

    anchors = {0: (SIG_OPEN, 2), 16: (SIG_SUGAREE, 2), 24: (SIG_MUTRON, 2),
               52: (SIG_SIXTHS_E, 2), 84: (SIG_BIRDSONG, 2), 112: (SIG_ESCALATION, 2),
               156: (SIG_FINALE, 4)}

    bar = 0
    while bar < len(bar_chords):
        mv, local_bi = bar_meta[bar]
        mv_id = mv["id"]
        if bar in anchors:
            mot, adv = anchors[bar]
            emit_motif(bar * 4.0, mot, mv_id)
            bar += adv
            continue

        cname = bar_chords[bar]
        sc_pcs = scale_for_chord(cname, mv["base_scale"])

        if mv_id == 1:
            pos_lo, pos_hi, m_lo, m_hi = (5, 10, 57, 74) if local_bi < 12 else (7, 12, 59, 77)
        elif mv_id == 2:
            pos_lo, pos_hi, m_lo, m_hi = (7, 12, 59, 77) if local_bi < 14 else (9, 14, 62, 79)
        elif mv_id == 3:
            pos_lo, pos_hi, m_lo, m_hi = (8, 13, 61, 79) if local_bi < 16 else (11, 16, 64, 83)
        elif mv_id == 4:
            pos_lo, pos_hi, m_lo, m_hi = (5, 11, 57, 76)
        elif mv_id == 5:
            w = local_bi / 32.0
            if w < 0.35:   pos_lo, pos_hi, m_lo, m_hi = 9, 14, 62, 79
            elif w < 0.70: pos_lo, pos_hi, m_lo, m_hi = 11, 16, 64, 82
            else:          pos_lo, pos_hi, m_lo, m_hi = 14, 19, 67, 84
        else:
            pos_lo, pos_hi, m_lo, m_hi = 14, 20, 67, 85

        b0 = bar * 4.0
        if mv_id == 4:
            style_pick = rng.choices(["space_arp", "lyrical", "rest_breath"], weights=[0.52, 0.36, 0.12])[0]
        elif mv_id == 2:
            style_pick = rng.choices(["mutron_sync", "chrom_bounce", "lyrical"], weights=[0.52, 0.33, 0.15])[0]
        elif mv_id in (5, 6):
            style_pick = rng.choices(["triplet_cascade", "sixteenth_wave", "singing_bend", "chrom_bounce"],
                                     weights=[0.28, 0.30, 0.25, 0.17])[0]
        else:
            style_pick = rng.choices(["lyrical", "chrom_bounce", "triplet_cascade", "singing_bend", "sixths_pair"],
                                     weights=[0.30, 0.25, 0.18, 0.16, 0.11])[0]

        if style_pick == "rest_breath":
            cands = midi_candidates(CHORD_DEFS[cname]["tones"], m_lo, m_hi)
            tm = pick_next_midi(cands, cur_m)
            s, f = find_best_sf(tm, cur_s, cur_f, pos_lo, pos_hi)
            add_note(b0 + 0.5, 2.1, s, f, "~", 0.0, 0.22, mv_id)
            cur_s, cur_f, cur_m = s, f, tm
            recent_midis.append(tm)
            bar += 1
            continue

        if style_pick == "space_arp":
            pats = [
                [(0.0, 0.75), (0.75, 0.75), (1.5, 1.0), (2.5, 0.75), (3.25, 0.70)],
                [(0.0, 0.5),  (0.5, 0.5),   (1.0, 1.0), (2.25, 0.5), (2.75, 1.15)],
                [(0.5, 0.5),  (1.0, 0.5),   (1.5, 0.5), (2.0, 1.45)],
            ]
            pat = rng.choice(pats)
            dir_up = (cur_m < (m_lo + m_hi) / 2)
            cands = midi_candidates(CHORD_DEFS[cname]["tones"], m_lo, m_hi)
            m = pick_next_midi(cands, cur_m)
            for idx, (db, dd) in enumerate(pat):
                if idx > 0:
                    step = rng.choice([3, 4, 5, 7]) * (1 if dir_up else -1)
                    m = pick_next_midi(cands, max(m_lo, min(m_hi, m + step)))
                s, f = find_best_sf(m, cur_s, cur_f, pos_lo, pos_hi)
                tech = "~" if dd >= 1.0 else ("h" if (idx % 3 == 1 and s == cur_s and 1 <= f - cur_f <= 3) else "")
                add_note(b0 + db, dd * 0.90, s, f, tech, 0.0, 0.20 if dd >= 1.0 else 0.0, mv_id)
                cur_s, cur_f, cur_m = s, f, m
                recent_midis.append(m)
            bar += 1
            continue

        if style_pick == "sixths_pair":
            steps = [(0.0, 0.5), (0.5, 0.5), (1.0, 1.0), (2.25, 0.5), (2.75, 1.0)]
            if cname in ("E", "E7", "Emaj7"):
                shapes = [(9, 9), (11, 10), (13, 12), (11, 10), (9, 9)]
            elif cname in ("A", "A6"):
                shapes = [(6, 5), (7, 7), (9, 9), (7, 7), (6, 5)]
            else:
                shapes = [(8, 7), (9, 9), (11, 11), (9, 9), (8, 7)]
            for idx, ((db, dd), (fg, fe)) in enumerate(zip(steps, shapes)):
                tech = "~" if dd >= 1.0 else ("/" if idx in (1, 2) else "")
                vib = 0.20 if dd >= 1.0 else 0.0
                add_note(b0 + db, dd * 0.90, 3, fg, tech, 0.0, vib, mv_id)
                add_note(b0 + db, dd * 0.90, 5, fe, tech, 0.0, vib, mv_id)
            cur_s, cur_f = 3, shapes[-1][0]
            cur_m = OPEN_MIDI[3] + cur_f
            recent_midis.append(cur_m)
            bar += 1
            continue

        if style_pick == "singing_bend":
            cands = midi_candidates(CHORD_DEFS[cname]["tones"], m_lo + 4, min(83, m_hi))
            m_target = pick_next_midi(cands, max(cur_m, m_lo + 7))
            m_pre = max(m_lo, min(82, m_target - 2))
            s, f = find_best_sf(m_pre, cur_s, cur_f, max(5, pos_lo), min(19, pos_hi), pref_strings=(4, 5, 3))
            m_lead = nearest_scale_midi(m_pre - 2, sc_pcs, m_lo, min(82, m_hi))
            s0, f0 = find_best_sf(m_lead, cur_s, cur_f, pos_lo, pos_hi, pref_strings=(3, 4, 5))
            add_note(b0 + 0.0, 0.45, s0, f0, "", 0.0, 0.0, mv_id)
            add_note(b0 + 0.5, 1.40, s, f, "b2", 2.0, 0.22, mv_id)
            m_rel = nearest_chord_midi(m_pre - 2, cname, m_lo, min(82, m_hi))
            s2, f2 = find_best_sf(m_rel, s, f, pos_lo, pos_hi)
            add_note(b0 + 2.25, 0.45, s, f, "", 0.0, 0.0, mv_id)
            add_note(b0 + 2.75, 1.05, s2, f2, "p" if s == s2 and f2 < f else "~", 0.0, 0.22, mv_id)
            cur_s, cur_f, cur_m = s2, f2, m_rel
            recent_midis.append(cur_m)
            bar += 1
            continue

        if style_pick == "mutron_sync":
            grids = [
                [(0.0, 0.25), (0.25, 0.25), (0.75, 0.25), (1.0, 0.5), (1.75, 0.25), (2.25, 0.25), (2.5, 0.5), (3.25, 0.5)],
                [(0.0, 0.5), (0.75, 0.25), (1.0, 0.25), (1.5, 0.5), (2.25, 0.25), (2.5, 0.25), (2.75, 0.25), (3.0, 0.75)],
            ]
            grid = rng.choice(grids)
            ch_cands = midi_candidates(CHORD_DEFS[cname]["tones"], m_lo, m_hi)
            sc_cands = midi_candidates(sc_pcs, m_lo, m_hi)
            m = pick_next_midi(ch_cands, cur_m)
            for idx, (db, dd) in enumerate(grid):
                if idx == 0:
                    pass
                elif idx in (1, 5) and rng.random() < 0.68:
                    tgt = pick_next_midi(ch_cands, max(m_lo, min(m_hi, m + rng.choice([-3, 3, 4]))))
                    m = max(m_lo, tgt - 1)
                elif db in (1.0, 2.5, 3.0):
                    m = pick_next_midi(ch_cands, max(m_lo, min(m_hi, m + rng.choice([-4, -2, 2, 4, 5]))))
                else:
                    m = pick_next_midi(sc_cands, max(m_lo, min(m_hi, m + rng.choice([-3, -2, 2, 3, 5]))))
                s, f = find_best_sf(m, cur_s, cur_f, pos_lo, pos_hi)
                tech = "h" if (idx > 0 and s == cur_s and f == cur_f + 1) else ("~" if dd >= 0.7 else "")
                add_note(b0 + db, dd * 0.85, s, f, tech, 0.0, 0.18 if tech == "~" else 0.0, mv_id)
                cur_s, cur_f, cur_m = s, f, m
                recent_midis.append(m)
            bar += 1
            continue

        if style_pick == "triplet_cascade":
            dir_up = (cur_m < (m_lo + m_hi) / 2)
            m = nearest_chord_midi(cur_m, cname, m_lo, m_hi)
            cands = midi_candidates(sc_pcs, m_lo, m_hi)
            idx_c = min(range(len(cands)), key=lambda i: abs(cands[i] - m))
            for k in range(6):
                db = round(k * (1.0 / 3.0), 4)
                step = (1 if dir_up else -1) if k != 3 else (-1 if dir_up else 1)
                idx_c = max(0, min(len(cands) - 1, idx_c + step))
                m_k = cands[idx_c]
                s, f = find_best_sf(m_k, cur_s, cur_f, pos_lo, pos_hi)
                tech = "h" if (k > 0 and s == cur_s and 1 <= f - cur_f <= 3) else ("p" if (k > 0 and s == cur_s and 1 <= cur_f - f <= 3) else "")
                add_note(b0 + db, 0.29, s, f, tech, 0.0, 0.0, mv_id)
                cur_s, cur_f, cur_m = s, f, m_k
            m_land = pick_next_midi(midi_candidates(CHORD_DEFS[cname]["tones"], m_lo, m_hi), cur_m + (2 if dir_up else -2))
            s_l, f_l = find_best_sf(m_land, cur_s, cur_f, pos_lo, pos_hi)
            add_note(b0 + 2.0, 0.95, s_l, f_l, "~", 0.0, 0.22, mv_id)
            m_tail = nearest_scale_midi(m_land - 2, sc_pcs, m_lo, m_hi)
            s_t, f_t = find_best_sf(m_tail, s_l, f_l, pos_lo, pos_hi)
            add_note(b0 + 3.25, 0.60, s_t, f_t, "", 0.0, 0.0, mv_id)
            cur_s, cur_f, cur_m = s_t, f_t, m_tail
            recent_midis.append(m_tail)
            bar += 1
            continue

        if style_pick == "sixteenth_wave":
            m_start = nearest_chord_midi(cur_m, cname, m_lo, m_hi)
            cands = midi_candidates(sc_pcs, m_lo, m_hi)
            idx_c = min(range(len(cands)), key=lambda i: abs(cands[i] - m_start))
            dir_up = (idx_c < len(cands) // 2)
            for k in range(8):
                db = k * 0.25
                if k > 0:
                    idx_c = max(0, min(len(cands) - 1, idx_c + (1 if dir_up else -1)))
                m_k = (cands[idx_c] - 1) if k == 4 else cands[idx_c]
                s, f = find_best_sf(m_k, cur_s, cur_f, pos_lo, pos_hi)
                tech = "h" if (k > 0 and s == cur_s and 1 <= f - cur_f <= 2) else ("p" if (k > 0 and s == cur_s and 1 <= cur_f - f <= 2) else "")
                add_note(b0 + db, 0.21, s, f, tech, 0.0, 0.0, mv_id)
                cur_s, cur_f, cur_m = s, f, m_k
            m_peak = nearest_chord_midi(cur_m + (2 if dir_up else -2), cname, m_lo, m_hi)
            sp, fp = find_best_sf(m_peak, cur_s, cur_f, pos_lo, pos_hi)
            add_note(b0 + 2.0, 1.45, sp, fp, "~", 0.0, 0.24, mv_id)
            cur_s, cur_f, cur_m = sp, fp, m_peak
            recent_midis.append(m_peak)
            bar += 1
            continue

        pats = [
            [(0.0, 0.5), (0.5, 0.5), (1.0, 0.75), (1.75, 0.25), (2.0, 1.25)],
            [(0.5, 0.25), (0.75, 0.25), (1.0, 0.5), (1.5, 0.5), (2.0, 0.5), (2.5, 1.25)],
            [(0.0, 0.25), (0.25, 0.25), (0.5, 0.5), (1.0, 1.0), (2.5, 0.5), (3.0, 0.5), (3.5, 0.45)],
        ]
        pat = rng.choice(pats)
        ch_cands = midi_candidates(CHORD_DEFS[cname]["tones"], m_lo, m_hi)
        sc_cands = midi_candidates(sc_pcs, m_lo, m_hi)
        m = pick_next_midi(ch_cands, cur_m)
        for idx, (db, dd) in enumerate(pat):
            if idx == 0:
                m = (pick_next_midi(ch_cands, cur_m) - 1) if dd == 0.25 else pick_next_midi(ch_cands, cur_m)
            elif db in (1.0, 2.0, 3.0) or idx == len(pat) - 1:
                m = pick_next_midi(ch_cands, max(m_lo, min(m_hi, m + rng.choice([-3, -2, 2, 3, 4]))))
            else:
                if dd == 0.25 and style_pick == "chrom_bounce":
                    m = pick_next_midi(ch_cands, max(m_lo, min(m_hi, m + 2))) - 1
                else:
                    m = pick_next_midi(sc_cands, max(m_lo, min(m_hi, m + rng.choice([-3, -2, 2, 3]))))
            s, f = find_best_sf(m, cur_s, cur_f, pos_lo, pos_hi)
            tech = "h" if (idx > 0 and s == cur_s and f == cur_f + 1) else ("p" if (idx > 0 and s == cur_s and f == cur_f - 1) else ("~" if dd >= 1.0 else ""))
            add_note(b0 + db, dd * 0.90, s, f, tech, 0.0, 0.21 if dd >= 1.0 else 0.0, mv_id)
            cur_s, cur_f, cur_m = s, f, m
            recent_midis.append(m)
        bar += 1

    # Post-process: enforce zero duration overlap on same string AND verify slur directions
    by_s = {s: [] for s in range(6)}
    for n in notes:
        by_s[n[2]].append(n)
    for s, lst in by_s.items():
        lst.sort(key=lambda x: x[0])
        for i in range(len(lst)):
            if i < len(lst) - 1:
                gap = lst[i + 1][0] - lst[i][0]
                if gap > 0.02 and lst[i][1] > gap - 0.02:
                    lst[i][1] = max(0.08, gap - 0.02)
            # Safety guard: ensure h always goes up, p always goes down relative to previous note on string
            if lst[i][4] in ("h", "p"):
                if i == 0 or (lst[i][0] - lst[i - 1][0]) > 0.70:
                    lst[i][4] = ""
                elif lst[i][4] == "h" and lst[i][3] <= lst[i - 1][3]:
                    lst[i][4] = "p" if lst[i][3] < lst[i - 1][3] else ""
                elif lst[i][4] == "p" and lst[i][3] >= lst[i - 1][3]:
                    lst[i][4] = "h" if lst[i][3] > lst[i - 1][3] else ""

    return movements, bar_chords, notes


# ==============================================================================
# 3. TIMELINE BUILDER
# ==============================================================================
@dataclass
class NoteEvent:
    t0: float
    dur: float
    s: int
    f: int
    tech: str
    bend: float
    vib: float
    mv_id: int
    color: Tuple[int, int, int]
    drive: float
    mutron: bool
    slide_semi: float
    legato: bool
    prev_same_s_idx: int


@dataclass
class ChordEvent:
    t0: float
    dur: float
    name: str
    bass_midi: int
    voicing: List[int]
    mv_id: int
    bar_num: int


@dataclass
class MovementWindow:
    mv: dict
    t0: float
    t1: float
    bar0: int
    bar1: int


def build_timeline(max_seconds: Optional[float] = None):
    movements, bar_chords, raw_notes = build_jerry_solo()
    count_in_dur = 4.0 * SPB
    t_start_music = count_in_dur

    mv_windows: List[MovementWindow] = []
    cur_bar = 0
    for mv in movements:
        t0 = t_start_music + cur_bar * 4.0 * SPB
        t1 = t0 + mv["bars"] * 4.0 * SPB
        mv_windows.append(MovementWindow(mv, t0, t1, cur_bar + 1, cur_bar + mv["bars"]))
        cur_bar += mv["bars"]

    mv_by_id = {mv["id"]: mv for mv in movements}
    chord_events: List[ChordEvent] = []
    bar_lines: List[Tuple[float, int, int]] = []
    for bi, cname in enumerate(bar_chords):
        bt = t_start_music + bi * 4.0 * SPB
        mv = next(w.mv for w in mv_windows if w.bar0 <= bi + 1 <= w.bar1)
        cd = CHORD_DEFS[cname]
        chord_events.append(ChordEvent(bt, 4.0 * SPB, cname, cd["bass"], cd["voicing"], mv["id"], bi + 1))
        bar_lines.append((bt, bi + 1, mv["id"]))

    raw_notes_sorted = sorted(raw_notes, key=lambda x: (x[0], x[2]))
    last_idx_on_s = {s: -1 for s in range(6)}
    note_events: List[NoteEvent] = []
    for idx, (b_abs, d_beats, s, f, tech, bend, vib, mv_id) in enumerate(raw_notes_sorted):
        mv = mv_by_id[mv_id]
        prev_idx = last_idx_on_s[s]
        slide_semi = -2.0 if tech == "/" else (2.0 if tech == "\\" else 0.0)
        legato = tech in ("h", "p")
        note_events.append(NoteEvent(
            t0=t_start_music + b_abs * SPB,
            dur=d_beats * SPB,
            s=s, f=f, tech=tech, bend=bend, vib=vib, mv_id=mv_id,
            color=mv["color"], drive=mv["drive"], mutron=mv["mutron"],
            slide_semi=slide_semi, legato=legato, prev_same_s_idx=prev_idx
        ))
        last_idx_on_s[s] = idx

    full_dur = t_start_music + len(bar_chords) * 4.0 * SPB + 3.5
    total_dur = min(full_dur, max_seconds) if max_seconds is not None else full_dur
    return total_dur, full_dur, count_in_dur, mv_windows, note_events, chord_events, bar_lines


# ==============================================================================
# 4. 5-PIECE BAND AUDIO ENGINE (DRUMS, PHIL BASS, BOB RHYTHM, B3 ORGAN, JERRY LEAD)
# ==============================================================================
def add_stereo(mix_l: np.ndarray, mix_r: np.ndarray, sig: np.ndarray, t0: float, pan: float = 0.0):
    i0 = int(round(t0 * SR))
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


def synth_drums_cache() -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(1977)
    nk = int(0.30 * SR)
    tk = np.arange(nk) / SR
    f_k = 44.0 + 108.0 * np.exp(-tk * 38.0)
    kick = (np.sin(2.0 * np.pi * np.cumsum(f_k) / SR) * np.exp(-tk * 10.5)
            + 0.20 * rng.normal(0, 1, nk) * np.exp(-tk * 130.0))
    kick = (np.tanh(kick * 1.35) * 0.42).astype(np.float32)

    ns = int(0.24 * SR)
    ts = np.arange(ns) / SR
    noise_s = rng.normal(0, 1, ns)
    hp_s = noise_s - np.convolve(noise_s, np.ones(6) / 6.0, mode="same")
    snare = (hp_s * np.exp(-ts * 18.0) * 0.58
             + np.sin(2.0 * np.pi * 192.0 * ts) * np.exp(-ts * 24.0) * 0.48)
    snare = (np.tanh(snare * 1.15) * 0.28).astype(np.float32)

    nh = int(0.065 * SR)
    th = np.arange(nh) / SR
    nh_raw = rng.normal(0, 1, nh)
    hp_h = nh_raw - np.convolve(nh_raw, np.ones(4) / 4.0, mode="same")
    hat_c = (hp_h * np.exp(-th * 64.0) * 0.11).astype(np.float32)

    nr = int(0.65 * SR)
    tr = np.arange(nr) / SR
    nr_raw = rng.normal(0, 1, nr)
    hp_r = nr_raw - np.convolve(nr_raw, np.ones(4) / 4.0, mode="same")
    bell = (0.30 * np.sin(2.0 * np.pi * 2420.0 * tr)
            + 0.24 * np.sin(2.0 * np.pi * 3680.0 * tr)
            + 0.18 * np.sin(2.0 * np.pi * 5310.0 * tr)) * np.exp(-tr * 9.5)
    ride = (hp_r * np.exp(-tr * 6.2) * 0.10 + bell * 0.06).astype(np.float32)

    nc = int(1.50 * SR)
    tc = np.arange(nc) / SR
    nc_raw = rng.normal(0, 1, nc)
    hp_c = nc_raw - np.convolve(nc_raw, np.ones(4) / 4.0, mode="same")
    crash = (hp_c * np.exp(-tc * 2.9) * 0.17).astype(np.float32)

    ncl = int(0.05 * SR)
    tcl = np.arange(ncl) / SR
    click = (np.sin(2.0 * np.pi * 1180.0 * tcl) * np.exp(-tcl * 90.0) * 0.22).astype(np.float32)

    return {"kick": kick, "snare": snare, "hat_c": hat_c, "ride": ride, "crash": crash, "click": click}


def synth_bass_note(midi: float, dur: float, amp: float = 0.27) -> np.ndarray:
    n = max(64, int(dur * SR))
    t = np.arange(n) / SR
    hz = midi_to_hz(midi - 12.0)
    sig = (np.sin(2.0 * np.pi * hz * t) * 0.72
           + np.sin(4.0 * np.pi * hz * t) * 0.28 * np.exp(-t * 7.5)
           + np.sin(6.0 * np.pi * hz * t) * 0.12 * np.exp(-t * 16.0))
    env = np.minimum(1.0, t / 0.008) * np.exp(-t * 2.8)
    fade = min(int(0.035 * SR), n // 3)
    if fade > 1:
        env[-fade:] *= np.linspace(1.0, 0.0, fade)
    return (np.tanh(sig * 1.18) * env * amp).astype(np.float32)


def synth_clean_ks(freq_hz: float, dur: float, amp: float = 0.08, brightness: float = 0.56) -> np.ndarray:
    n = max(64, int(dur * SR))
    N = max(4, int(round(SR / freq_hz)))
    rng = np.random.default_rng(int(freq_hz * 10) + n)
    buf = rng.uniform(-1.0, 1.0, N)
    buf = 0.5 * buf + 0.5 * np.roll(buf, 1)
    out = np.zeros(n, dtype=np.float64)
    idx = 0
    b0, b1 = brightness, 1.0 - brightness
    while idx < n:
        take = min(N, n - idx)
        buf = 0.992 * (b0 * buf + b1 * np.roll(buf, 1))
        out[idx:idx + take] = buf[:take]
        idx += take
    fade = min(int(0.05 * SR), n // 3)
    if fade > 1:
        out[-fade:] *= np.linspace(1.0, 0.0, fade)
    pk = np.max(np.abs(out)) + 1e-8
    return (out / pk * amp).astype(np.float32)


def synth_organ_pad(midis: List[int], dur: float, amp: float = 0.055) -> np.ndarray:
    n = max(64, int(dur * SR))
    t = np.arange(n) / SR
    sig = np.zeros(n, dtype=np.float64)
    for m in midis:
        hz = midi_to_hz(m)
        sig += (0.35 * np.sin(2.0 * np.pi * (hz * 0.5) * t)
                + 0.55 * np.sin(2.0 * np.pi * hz * t + 0.3 * np.sin(2.0 * np.pi * 1.8 * t))
                + 0.22 * np.sin(2.0 * np.pi * (hz * 2.0) * t) * np.exp(-t * 1.4))
    env = np.minimum(1.0, t / 0.14)
    fade = min(int(0.18 * SR), n // 3)
    if fade > 1:
        env[-fade:] *= np.linspace(1.0, 0.0, fade)
    return (sig / max(1, len(midis)) * env * amp).astype(np.float32)


def apply_biquad_lowpass(sig: np.ndarray, cutoff_hz: float = 5400.0, q: float = 0.78) -> np.ndarray:
    w0 = 2.0 * math.pi * min(cutoff_hz, SR * 0.45) / SR
    alpha = math.sin(w0) / (2.0 * q)
    cw = math.cos(w0)
    b0 = (1.0 - cw) * 0.5
    b1 = 1.0 - cw
    b2 = b0
    a0 = 1.0 + alpha
    a1 = -2.0 * cw
    a2 = 1.0 - alpha
    b0 /= a0; b1 /= a0; b2 /= a0; a1 /= a0; a2 /= a0
    out = np.empty_like(sig, dtype=np.float32)
    x1 = x2 = y1 = y2 = 0.0
    s_l = sig.tolist()
    for i, x0 in enumerate(s_l):
        y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2, x1 = x1, x0
        y2, y1 = y1, y0
        out[i] = y0
    return out


def apply_mutron_envelope_filter(sig: np.ndarray, f_min: float = 360.0, f_max: float = 2850.0,
                                 q: float = 3.8, mix: float = 0.85) -> np.ndarray:
    n = len(sig)
    out = np.empty(n, dtype=np.float32)
    s_l = sig.tolist()
    env = 0.0
    atk_c = math.exp(-1.0 / (0.008 * SR))
    rel_c = math.exp(-1.0 / (0.145 * SR))
    low = 0.0
    band = 0.0
    damp = 1.0 / q
    for i, x in enumerate(s_l):
        ax = abs(x)
        c = atk_c if ax > env else rel_c
        env = c * env + (1.0 - c) * ax
        u = min(1.0, (env * 4.8) ** 0.85)
        fc = f_min + (f_max - f_min) * u
        f_svf = 2.0 * math.sin(math.pi * min(fc, SR * 0.35) / SR)
        for _ in range(2):
            high = x - low - damp * band
            band += (f_svf * 0.5) * high
            low += (f_svf * 0.5) * band
        wet = 0.65 * band + 0.45 * low
        out[i] = (1.0 - mix) * x + mix * wet
    return np.tanh(out * 1.18).astype(np.float32)


def synth_jerry_note(freq_hz: float, dur: float, amp: float = 0.25, bend_semi: float = 0.0,
                     vib_semi: float = 0.0, slide_semi: float = 0.0, legato: bool = False,
                     drive: float = 1.55) -> np.ndarray:
    n_samples = max(64, int((dur + 0.08) * SR))
    buf_len = 2048
    buf = np.zeros(buf_len, dtype=np.float64)
    N0 = max(4, min(buf_len - 4, int(round(SR / freq_hz))))
    rng = np.random.default_rng(int(freq_hz * 100) + n_samples)
    noise = rng.uniform(-1.0, 1.0, N0)
    noise = 0.5 * noise + 0.5 * np.roll(noise, 1)
    comb = max(1, int(0.19 * N0))
    noise = noise - 0.45 * np.roll(noise, comb)
    buf[:N0] = noise

    decay = 0.9964 if freq_hz < 250 else 0.9948
    b0 = 0.62 if legato else 0.72
    b1 = 1.0 - b0

    t_arr = np.arange(n_samples, dtype=np.float64) / SR
    semi_arr = np.zeros(n_samples, dtype=np.float64)
    if abs(slide_semi) > 1e-3:
        us = np.clip(t_arr / 0.065, 0.0, 1.0)
        semi_arr += slide_semi * (1.0 - us)
    if abs(bend_semi) > 1e-3:
        u = np.clip((t_arr - 0.05) / max(0.06, min(0.24, dur * 0.52)), 0.0, 1.0)
        semi_arr += bend_semi * (u * u * (3.0 - 2.0 * u))
    if vib_semi > 1e-3:
        v_env = np.clip((t_arr - 0.11) / 0.15, 0.0, 1.0)
        semi_arr += vib_semi * v_env * np.sin(2.0 * np.pi * 5.4 * t_arr)

    periods = (SR / (freq_hz * (2.0 ** (semi_arr / 12.0)))).tolist()
    buf_l = buf.tolist()
    out_l = [0.0] * n_samples
    w = N0 % buf_len
    prev = 0.0
    for i in range(n_samples):
        rp = (w - periods[i]) % buf_len
        i0 = int(rp)
        frac = rp - i0
        i1 = (i0 + 1) % buf_len
        val = buf_l[i0] * (1.0 - frac) + buf_l[i1] * frac
        filt = decay * (b0 * val + b1 * prev)
        prev = val
        buf_l[w] = filt
        out_l[i] = filt
        w = (w + 1) % buf_len

    out = np.tanh(np.array(out_l, dtype=np.float64) * drive)
    fade = min(int(0.05 * SR), n_samples // 3)
    if fade > 1:
        out[-fade:] *= np.linspace(1.0, 0.0, fade)
    atk = min(int((0.012 if legato else 0.004) * SR), n_samples)
    if atk > 1:
        out[:atk] *= np.linspace(0.0, 1.0, atk)
    pk = np.max(np.abs(out)) + 1e-8
    return (out / pk * amp).astype(np.float32)


def build_audio(tmpdir: str, total_dur: float, count_in_dur: float,
                mv_windows: List[MovementWindow], note_events: List[NoteEvent],
                chord_events: List[ChordEvent], include_lead: bool = True) -> Tuple[str, np.ndarray]:
    n_total = int((total_dur + 0.5) * SR)
    mix_l = np.zeros(n_total, dtype=np.float32)
    mix_r = np.zeros(n_total, dtype=np.float32)
    lead_clean_l = np.zeros(n_total, dtype=np.float32)
    lead_clean_r = np.zeros(n_total, dtype=np.float32)
    lead_mutron_l = np.zeros(n_total, dtype=np.float32)
    lead_mutron_r = np.zeros(n_total, dtype=np.float32)

    drums = synth_drums_cache()

    for b in range(4):
        add_stereo(mix_l, mix_r, drums["click"] * (1.15 if b == 0 else 0.85), b * SPB, 0.0)
        if b in (0, 2):
            add_stereo(mix_l, mix_r, drums["hat_c"], b * SPB, 0.16)

    mv_by_id = {w.mv["id"]: w for w in mv_windows}
    for ci_idx, ce in enumerate(chord_events):
        if ce.t0 >= total_dur:
            break
        mv = mv_by_id[ce.mv_id].mv
        dstyle = mv["drum_style"]
        is_mv_start = (abs(ce.t0 - mv_by_id[ce.mv_id].t0) < 0.02)
        bar_in_mv = ce.bar_num - mv_by_id[ce.mv_id].bar0
        is_last_bar_song = (ci_idx == len(chord_events) - 1)

        if dstyle == "dead_space":
            d_gain = 0.58
        elif dstyle == "dead_jam":
            d_gain = 0.95 + 0.22 * (bar_in_mv / 32.0)
        elif dstyle == "dead_climax":
            d_gain = 1.15 if bar_in_mv < 14 else 0.72
        else:
            d_gain = 0.92

        if is_mv_start or (bar_in_mv > 0 and bar_in_mv % 8 == 0):
            add_stereo(mix_l, mix_r, drums["crash"] * d_gain, ce.t0, -0.32)

        if not is_last_bar_song:
            for beat in range(4):
                tb = ce.t0 + beat * SPB
                if dstyle == "dead_space":
                    if beat == 0:
                        add_stereo(mix_l, mix_r, drums["kick"] * 0.65, tb, 0.0)
                    if beat == 2:
                        add_stereo(mix_l, mix_r, drums["snare"] * 0.35, tb + 0.005, -0.08)
                    add_stereo(mix_l, mix_r, drums["ride"] * 0.75, tb, 0.28)
                    if beat in (1, 3):
                        add_stereo(mix_l, mix_r, drums["ride"] * 0.55, tb + 0.5 * SPB, 0.28)
                elif dstyle == "dead_funk":
                    if beat in (0, 2):
                        add_stereo(mix_l, mix_r, drums["kick"] * d_gain, tb, 0.0)
                        add_stereo(mix_l, mix_r, drums["kick"] * 0.75 * d_gain, tb + 0.75 * SPB, 0.0)
                    if beat in (1, 3):
                        add_stereo(mix_l, mix_r, drums["snare"] * d_gain, tb + 0.004, -0.05)
                    for sub in range(4):
                        vel = 0.95 if sub % 2 == 0 else 0.55
                        add_stereo(mix_l, mix_r, drums["hat_c"] * vel * d_gain, tb + sub * 0.25 * SPB, 0.24)
                else:
                    if beat in (0, 2):
                        add_stereo(mix_l, mix_r, drums["kick"] * d_gain, tb, 0.0)
                    if beat == 2 and dstyle in ("dead_jam", "dead_climax"):
                        add_stereo(mix_l, mix_r, drums["kick"] * 0.80 * d_gain, tb + 0.75 * SPB, 0.0)
                    if beat in (1, 3):
                        add_stereo(mix_l, mix_r, drums["snare"] * d_gain, tb + 0.004, -0.05)
                    if beat == 1 and dstyle in ("dead_shuffle", "dead_bounce", "dead_jam"):
                        add_stereo(mix_l, mix_r, drums["snare"] * 0.30 * d_gain, tb + 0.75 * SPB, -0.08)
                    cym = drums["hat_c"] if dstyle == "dead_shuffle" else drums["ride"]
                    add_stereo(mix_l, mix_r, cym * 0.90 * d_gain, tb, 0.26)
                    add_stereo(mix_l, mix_r, cym * 0.65 * d_gain, tb + (0.62 if dstyle == "dead_shuffle" else 0.50) * SPB, 0.26)
            if bar_in_mv % 4 == 3 and dstyle != "dead_space":
                add_stereo(mix_l, mix_r, drums["snare"] * 0.65 * d_gain, ce.t0 + 3.5 * SPB, -0.15)
                add_stereo(mix_l, mix_r, drums["snare"] * 0.85 * d_gain, ce.t0 + 3.75 * SPB, 0.15)

        next_bass = chord_events[ci_idx + 1].bass_midi if ci_idx + 1 < len(chord_events) else ce.bass_midi
        lead_tone = next_bass - 1 if next_bass > ce.bass_midi else next_bass + 1
        if dstyle == "dead_space":
            add_stereo(mix_l, mix_r, synth_bass_note(ce.bass_midi, 1.9 * SPB, 0.25), ce.t0, 0.0)
            add_stereo(mix_l, mix_r, synth_bass_note(ce.bass_midi + 7, 1.8 * SPB, 0.22), ce.t0 + 2.0 * SPB, 0.0)
        elif is_last_bar_song:
            add_stereo(mix_l, mix_r, synth_bass_note(ce.bass_midi, 3.8 * SPB, 0.27), ce.t0, 0.0)
        else:
            bass_pat = [
                (0.0, 0.90, ce.bass_midi),
                (1.0, 0.45, ce.bass_midi + 7),
                (1.5, 0.45, ce.bass_midi + 12),
                (2.0, 0.90, ce.bass_midi + (4 if "m" not in ce.name else 3)),
                (3.0, 0.45, ce.bass_midi + 7),
                (3.5, 0.45, lead_tone),
            ]
            for db, dd, bm in bass_pat:
                add_stereo(mix_l, mix_r, synth_bass_note(bm, dd * SPB, 0.26), ce.t0 + db * SPB, 0.0)

        active_sf = [(s, f) for s, f in enumerate(ce.voicing) if f >= 0]
        if dstyle == "dead_space":
            for k, (s, f) in enumerate(active_sf):
                sig = synth_clean_ks(midi_to_hz(OPEN_MIDI[s] + f), 1.9 * SPB, 0.055, 0.48)
                add_stereo(mix_l, mix_r, sig, ce.t0 + k * 0.18 * SPB, pan=-0.36)
        elif is_last_bar_song:
            for k, (s, f) in enumerate(active_sf):
                sig = synth_clean_ks(midi_to_hz(OPEN_MIDI[s] + f), 3.9 * SPB, 0.068, 0.52)
                add_stereo(mix_l, mix_r, sig, ce.t0 + k * 0.025, pan=-0.34)
        else:
            rhy_beats = [0.0, 1.5, 2.5] if dstyle == "dead_shuffle" else (
                        [0.5, 1.5, 2.75, 3.5] if dstyle == "dead_funk" else [0.0, 1.0, 1.5, 2.5, 3.0])
            for rb in rhy_beats:
                for k, (s, f) in enumerate(active_sf):
                    sig = synth_clean_ks(midi_to_hz(OPEN_MIDI[s] + f), 0.75 * SPB, 0.052)
                    add_stereo(mix_l, mix_r, sig, ce.t0 + rb * SPB + k * 0.012, pan=-0.38)

        pad_midis = [OPEN_MIDI[s] + f for s, f in active_sf[-4:]]
        pad_amp = 0.072 if dstyle in ("dead_space", "dead_climax") else 0.048
        add_stereo(mix_l, mix_r, synth_organ_pad(pad_midis, 3.92 * SPB, pad_amp), ce.t0, pan=0.34)

    if include_lead:
        for ne in note_events:
            if ne.t0 >= total_dur:
                break
            hz = midi_to_hz(OPEN_MIDI[ne.s] + ne.f)
            sig = synth_jerry_note(
                hz,
                max(0.11, ne.dur),
                amp=0.26,
                bend_semi=ne.bend,
                vib_semi=ne.vib,
                slide_semi=ne.slide_semi,
                legato=ne.legato,
                drive=ne.drive,
            )
            if ne.mutron:
                add_stereo(lead_mutron_l, lead_mutron_r, sig, ne.t0, pan=0.04)
            else:
                add_stereo(lead_clean_l, lead_clean_r, sig, ne.t0, pan=0.04)

        mv2_w = next((w for w in mv_windows if w.mv["mutron"]), None)
        if mv2_w and mv2_w.t0 < total_dur:
            i0 = max(0, int((mv2_w.t0 - 0.1) * SR))
            i1 = min(n_total, int((mv2_w.t1 + 0.6) * SR))
            if i1 > i0:
                lead_mutron_l[i0:i1] = apply_mutron_envelope_filter(lead_mutron_l[i0:i1])
                lead_mutron_r[i0:i1] = apply_mutron_envelope_filter(lead_mutron_r[i0:i1])

        lead_l = lead_clean_l + lead_mutron_l
        lead_r = lead_clean_r + lead_mutron_r
        lead_l = apply_biquad_lowpass(lead_l, 5400.0, 0.78)
        lead_r = apply_biquad_lowpass(lead_r, 5400.0, 0.78)

        d1, d2 = int(0.215 * SR), int(0.320 * SR)
        mix_l[d1:] += lead_r[:-d1] * 0.16
        mix_r[d2:] += lead_l[:-d2] * 0.12
        mix_l += lead_l
        mix_r += lead_r

    wet_l = np.zeros_like(mix_l)
    wet_r = np.zeros_like(mix_r)
    for ms, g in [(29, 0.11), (47, 0.08), (79, 0.055), (113, 0.035)]:
        d = int(ms * SR / 1000)
        wet_l[d:] += mix_r[:-d] * g
        wet_r[d:] += mix_l[:-d] * g
    mix_l = np.tanh((mix_l + wet_l) * 0.86) * 0.92
    mix_r = np.tanh((mix_r + wet_r) * 0.86) * 0.92

    n_fade = min(int(1.2 * SR), n_total)
    if n_fade > 1:
        fade_curve = np.linspace(1.0, 0.0, n_fade, dtype=np.float32)
        mix_l[-n_fade:] *= fade_curve
        mix_r[-n_fade:] *= fade_curve

    total_frames = int(round(total_dur * FPS))
    hop = SR // FPS
    mono = 0.5 * (np.abs(mix_l[:total_frames * hop]) + np.abs(mix_r[:total_frames * hop]))
    spectrum = np.zeros((total_frames, 14), dtype=np.float32)
    for fi in range(total_frames):
        chunk = mono[fi * hop:(fi + 1) * hop]
        rms = float(np.sqrt(np.mean(chunk * chunk))) if len(chunk) else 0.0
        for b in range(14):
            spectrum[fi, b] = clamp(rms * 4.4 * (0.55 + 0.45 * math.sin(fi * 0.28 + b * 0.72)), 0.08, 1.0)

    pcm = np.clip(np.stack([mix_l, mix_r], axis=1) * 32767.0, -32767, 32767).astype(np.int16)
    wav_path = os.path.join(tmpdir, "jerry_jam_master.wav")
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return wav_path, spectrum


# ==============================================================================
# 5. FONTS, CACHING & STATIC STUDIO ASSETS
# ==============================================================================
def find_font_path(bold: bool = True) -> Optional[str]:
    paths_b = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/System/Library/Fonts/SFNSDisplayBold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    paths_r = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/SFNSDisplay.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in (paths_b if bold else paths_r):
        if os.path.exists(p):
            return p
    return None


FONT_B = find_font_path(True)
FONT_R = find_font_path(False) or FONT_B
_FONT_CACHE: Dict[Tuple[bool, int], ImageFont.FreeTypeFont] = {}
_BBOX_CACHE: Dict[Tuple[int, str], Tuple[int, int, int, int]] = {}
_SCALE_OVERLAY_CACHE: Dict[Tuple[int, str], Image.Image] = {}


def get_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    key = (bold, max(8, int(size)))
    if key not in _FONT_CACHE:
        p = FONT_B if bold else FONT_R
        _FONT_CACHE[key] = ImageFont.truetype(p, key[1]) if p else ImageFont.load_default()
    return _FONT_CACHE[key]


def text_size(draw: ImageDraw.ImageDraw, txt: str, font: ImageFont.FreeTypeFont) -> Tuple[int, int, Tuple[int, int, int, int]]:
    k = (id(font), txt)
    if k not in _BBOX_CACHE:
        _BBOX_CACHE[k] = draw.textbbox((0, 0), txt, font=font)
    b = _BBOX_CACHE[k]
    return b[2] - b[0], b[3] - b[1], b


def draw_centered_text(draw: ImageDraw.ImageDraw, cx: float, cy: float, txt: str,
                       font: ImageFont.FreeTypeFont, fill: Tuple[int, ...]):
    w, h, b = text_size(draw, txt, font)
    draw.text((cx - w / 2.0 - b[0], cy - h / 2.0 - b[1]), txt, font=font, fill=fill)


def build_static_bg() -> Image.Image:
    y = np.arange(H, dtype=np.float32)[:, None]
    u = np.clip(y / float(H), 0.0, 1.0)
    bg = np.zeros((H, W, 3), dtype=np.uint8)
    for c in range(3):
        bg[..., c] = np.clip(BG_TOP[c] + (BG_BOT[c] - BG_TOP[c]) * u, 0, 255).astype(np.uint8)
    base = Image.fromarray(bg, "RGB").convert("RGBA")
    d = ImageDraw.Draw(base, "RGBA")

    d.rounded_rectangle([48, 172, 1872, 490], radius=18,
                        fill=PANEL_BG + (255,), outline=PANEL_BORDER + (255,), width=2)
    d.text((72, 181), "LIVE 22-FRET GUITAR NECK", font=get_font(15, True), fill=INK_MUTED + (255,))
    d.rounded_rectangle([98, NECK_Y0, 148, NECK_Y1], radius=8, fill=OPEN_TRAY_BG + (255,),
                        outline=(45, 58, 80, 255), width=1)
    d.rounded_rectangle([NECK_X0 - 2, NECK_Y0, NECK_X1 + 12, NECK_Y1], radius=10, fill=NECK_BG + (255,))
    for gy in range(NECK_Y0 + 10, NECK_Y1 - 6, 9):
        d.line([(NECK_X0 + 2, gy), (NECK_X1 + 8, gy)], fill=NECK_GRAIN + (170,), width=2)

    mid_y = 0.5 * (NECK_Y0 + NECK_Y1)
    for f in [3, 5, 7, 9, 12, 15, 17, 19, 21]:
        fx = fret_center_x(f)
        if f == 12:
            for dy in (-58, 58):
                d.ellipse([fx - 7, mid_y + dy - 7, fx + 7, mid_y + dy + 7], fill=INLAY_COLOR + (165,))
        else:
            d.ellipse([fx - 7, mid_y - 7, fx + 7, mid_y + 7], fill=INLAY_COLOR + (165,))

    for f in range(1, 23):
        wx = FRET_WIRES[f]
        d.line([(wx, NECK_Y0 + 3), (wx, NECK_Y1 - 3)], fill=FRET_WIRE + (215,), width=3)

    nx = FRET_WIRES[0]
    d.rounded_rectangle([nx - 6, NECK_Y0 + 1, nx + 5, NECK_Y1 - 1], radius=3, fill=NUT_COLOR + (255,))

    f_str = get_font(19, True)
    for s in range(6):
        draw_centered_text(d, 74, STRING_YS[s], STRING_NAMES[s], f_str, INK_LIGHT + (255,))

    f_num = get_font(17, True)
    for f in range(0, 23):
        fx = fret_center_x(f)
        is_m = f in (0, 3, 5, 7, 9, 12, 15, 17, 19, 21)
        draw_centered_text(d, fx, 468, str(f), f_num, (INK_LIGHT if is_m else INK_MUTED) + (255,))

    d.rounded_rectangle([TAB_BOX_X0, TAB_BOX_Y0, TAB_BOX_X1, TAB_BOX_Y1], radius=18,
                        fill=TAB_BG + (255,), outline=PANEL_BORDER + (255,), width=2)
    for s in range(6):
        sy = TAB_VP_Y0 + TAB_LOCAL_YS[s]
        draw_centered_text(d, 85, sy, STRING_NAMES[s], get_font(21, True), INK_LIGHT + (255,))
    d.line([(116, TAB_BOX_Y0 + 14), (116, TAB_BOX_Y1 - 14)], fill=(45, 58, 80, 255), width=2)

    d.rounded_rectangle([48, 876, 1872, 1054], radius=18, fill=PANEL_BG + (255,), outline=PANEL_BORDER + (255,), width=2)
    return base.convert("RGB")


def build_tab_bg() -> Image.Image:
    im = Image.new("RGB", (TAB_VP_W, TAB_VP_H), TAB_BG)
    d = ImageDraw.Draw(im)
    d.line([(0, 34), (TAB_VP_W, 34)], fill=(30, 41, 59), width=2)
    for s in range(6):
        sy = TAB_LOCAL_YS[s]
        d.line([(0, sy), (TAB_VP_W, sy)], fill=TAB_LINE, width=2)
    return im


def get_scale_overlay(mv: dict, chord_name: str) -> Image.Image:
    key = (mv["id"], chord_name)
    if key in _SCALE_OVERLAY_CACHE:
        return _SCALE_OVERLAY_CACHE[key]
    ov = Image.new("RGBA", (NECK_CROP_W, NECK_CROP_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov, "RGBA")
    col = mv["color"]
    sc_pcs = set(scale_for_chord(chord_name, mv["base_scale"]))
    cd = CHORD_DEFS[chord_name]
    ch_tones = set(cd["tones"])
    ch_root = cd["root"]

    for s in range(6):
        sy = STRING_YS[s] - NECK_CROP_Y0
        for f in range(0, 23):
            pc = (OPEN_MIDI[s] + f) % 12
            if pc not in sc_pcs and pc not in ch_tones:
                continue
            fx = fret_center_x(f) - NECK_CROP_X0
            if pc == ch_root:
                d.ellipse([fx - 12, sy - 12, fx + 12, sy + 12],
                          fill=(18, 24, 38, 185), outline=(253, 224, 71, 240), width=3)
                d.ellipse([fx - 4, sy - 4, fx + 4, sy + 4], fill=(253, 224, 71, 220))
            elif pc in ch_tones:
                d.ellipse([fx - 11, sy - 11, fx + 11, sy + 11],
                          fill=(18, 24, 38, 180), outline=col + (225,), width=3)
            else:
                d.ellipse([fx - 6, sy - 6, fx + 6, sy + 6], fill=col + (120,))
    _SCALE_OVERLAY_CACHE[key] = ov
    return ov


# ==============================================================================
# 6. ULTRA-FAST CRYSTAL-CLEAR FRAME RENDERER
# ==============================================================================
def interval_label(midi: int, chord_name: str) -> str:
    cd = CHORD_DEFS[chord_name]
    semi = (midi - cd["root"]) % 12
    names = {0: "Root", 1: "b9", 2: "9th", 3: "b3", 4: "Maj 3rd", 5: "4th",
             6: "b5", 7: "5th", 8: "#5", 9: "6th", 10: "b7", 11: "Maj 7th"}
    return names.get(semi, "")


def draw_pill_rgb(draw: ImageDraw.ImageDraw, x: int, y: int, txt: str, font: ImageFont.FreeTypeFont,
                  bg_fill: Tuple[int, int, int], border_col: Tuple[int, int, int],
                  text_col: Tuple[int, int, int]) -> int:
    tw, th, b = text_size(draw, txt, font)
    pw = tw + 24
    ph = 30
    draw.rounded_rectangle([x, y, x + pw, y + ph], radius=8, fill=bg_fill, outline=border_col, width=1)
    draw.text((x + 12 - b[0], y + (ph - th) / 2.0 - b[1]), txt, font=font, fill=text_col)
    return x + pw + 10


def render_frame(fi: int, base_bg: Image.Image, tab_bg: Image.Image,
                 total_dur: float, full_dur: float, ci_dur: float,
                 mv_windows: List[MovementWindow], note_events: List[NoteEvent],
                 chord_events: List[ChordEvent], bar_lines: List[Tuple[float, int, int]],
                 note_t0s: List[float], chord_t0s: List[float], bar_ts: List[float],
                 spectrum: np.ndarray, fps: int = FPS) -> Image.Image:
    t = fi / float(fps)
    frame = base_bg.copy()
    draw = ImageDraw.Draw(frame)

    cur_mv_w = mv_windows[-1]
    for w in mv_windows:
        if w.t0 <= t < w.t1:
            cur_mv_w = w
            break
    if t < ci_dur:
        cur_mv_w = mv_windows[0]
    mv = cur_mv_w.mv
    col = mv["color"]

    c_idx = max(0, bisect.bisect_right(chord_t0s, t) - 1)
    cur_ce = chord_events[0] if t < ci_dur else chord_events[min(c_idx, len(chord_events) - 1)]
    cur_chord = cur_ce.name

    if t < ci_dur:
        bar_num = 0
        beat_in_bar = min(4, int(t / SPB) + 1)
    elif t < chord_events[-1].t0 + chord_events[-1].dur:
        bar_num = cur_ce.bar_num
        beat_in_bar = min(4, int(((t - cur_ce.t0) / SPB) % 4) + 1)
    else:
        bar_num = len(chord_events)
        beat_in_bar = 4

    # --- 1. TOP HUD BAR ---
    draw.rounded_rectangle([48, 22, 1872, 154], radius=20, fill=PANEL_BG,
                           outline=blend_rgb(PANEL_BG, col, 0.85), width=2)
    draw.rounded_rectangle([68, 36, 184, 140], radius=14, fill=col)
    draw_centered_text(draw, 126, 65, f"PART {mv['id']}", get_font(22, True), (12, 17, 29))
    draw_centered_text(draw, 126, 94, "OF 06", get_font(14, True), (25, 34, 52))
    mm_c, ss_c = divmod(int(min(t, full_dur)), 60)
    mm_t, ss_t = divmod(int(full_dur), 60)
    draw_centered_text(draw, 126, 122, f"{mm_c:02d}:{ss_c:02d} / {mm_t:02d}:{ss_t:02d}",
                       get_font(13, True), (18, 25, 40))

    draw.text((204, 34), f"{mv['name']}  •  JERRY GARCIA STYLE JAM", font=get_font(29, True), fill=INK_LIGHT)
    draw.text((204, 72), mv["subtitle"], font=get_font(18, False), fill=INK_MUTED)

    i_lo = bisect.bisect_left(note_t0s, t - 2.5)
    i_hi = bisect.bisect_right(note_t0s, t + 0.5)
    active_notes = [note_events[i] for i in range(i_lo, i_hi)
                    if note_events[i].t0 <= t < note_events[i].t0 + note_events[i].dur]

    px = 204
    px = draw_pill_rgb(draw, px, 108, f"SCALE: {mv['mode_name'].upper()}", get_font(14, True),
                       blend_rgb(PANEL_BG, col, 0.16), blend_rgb(PANEL_BG, col, 0.72), col)
    px = draw_pill_rgb(draw, px, 108, f"TONE: {mv['tone'].upper()}", get_font(14, True),
                       (30, 41, 59), (100, 116, 139), INK_LIGHT)
    if active_notes:
        ne_top = active_notes[-1]
        cur_b = int(round(ne_top.bend)) if (ne_top.bend > 0 and (t - ne_top.t0) > 0.12) else 0
        midi_val = OPEN_MIDI[ne_top.s] + ne_top.f + cur_b
        n_str = f"{NOTE_NAMES[midi_val % 12]}{midi_val // 12 - 1}"
        iv = interval_label(midi_val, cur_chord)
        lbl = f"PLAYING: {n_str} ({iv})" if iv else f"PLAYING: {n_str}"
        draw_pill_rgb(draw, px, 108, lbl, get_font(14, True),
                      (48, 46, 28), (210, 185, 60), (253, 224, 71))

    draw.rounded_rectangle([1146, 36, 1368, 140], radius=14, fill=TAB_BG, outline=PANEL_BORDER, width=2)
    draw_centered_text(draw, 1257, 54, "CURRENT CHORD", get_font(13, True), INK_MUTED)
    draw_centered_text(draw, 1257, 90, cur_chord, get_font(34, True), col)
    ct_str = " · ".join(NOTE_NAMES[pc] for pc in CHORD_DEFS[cur_chord]["tones"][:3])
    draw_centered_text(draw, 1257, 124, ct_str, get_font(14, True), (235, 208, 70))

    draw.rounded_rectangle([1386, 36, 1690, 140], radius=14, fill=TAB_BG, outline=PANEL_BORDER, width=2)
    lbl_bar = f"COUNT-IN  •  {BPM} BPM" if bar_num == 0 else f"BAR {bar_num:03d} / 160  •  {BPM} BPM"
    draw_centered_text(draw, 1538, 58, lbl_bar, get_font(16, True), INK_LIGHT)
    for b in range(1, 5):
        bx = 1442 + (b - 1) * 64
        is_on = (b == beat_in_bar)
        r = 16 if is_on else 12
        fc = ((255, 255, 255) if b == 1 else col) if is_on else (51, 65, 85)
        draw.ellipse([bx - r, 104 - r, bx + r, 104 + r], fill=fc)
        draw_centered_text(draw, bx, 104, str(b), get_font(15, True), (10, 14, 24) if is_on else INK_MUTED)

    bins = spectrum[min(fi, len(spectrum) - 1)]
    spec_col = blend_rgb(PANEL_BG, col, 0.90)
    for b in range(14):
        bh = int(8 + bins[b] * 72)
        bx = 1710 + b * 10
        draw.rounded_rectangle([bx, 128 - bh, bx + 6, 128], radius=3, fill=spec_col)

    # --- 2. LIVE FRETBOARD ---
    lx = 1230
    draw.ellipse([lx, 184, lx + 12, 196], fill=col, outline=(255, 255, 255), width=2)
    draw.text((lx + 18, 181), "ACTIVE NOTE", font=get_font(13, True), fill=INK_LIGHT)
    lx += 135
    draw.ellipse([lx, 184, lx + 12, 196], fill=(18, 24, 38), outline=(253, 224, 71), width=2)
    draw.text((lx + 18, 181), "CHORD ROOT", font=get_font(13, True), fill=(253, 224, 71))
    lx += 135
    draw.ellipse([lx, 184, lx + 12, 196], fill=(18, 24, 38), outline=col, width=2)
    draw.text((lx + 18, 181), "CHORD TONE", font=get_font(13, True), fill=INK_LIGHT)
    lx += 130
    draw.ellipse([lx + 2, 186, lx + 10, 194], fill=blend_rgb(PANEL_BG, col, 0.65))
    draw.text((lx + 18, 181), "SCALE MAP", font=get_font(13, True), fill=INK_MUTED)

    ov = get_scale_overlay(mv, cur_chord)
    frame.paste(ov, (NECK_CROP_X0, NECK_CROP_Y0), ov)

    active_by_s = {ne.s: ne for ne in active_notes}
    str_idle = blend_rgb(NECK_BG, STRING_BASE, 0.78)
    for s in range(6):
        sy = STRING_YS[s]
        thick = STRING_THICK[s]
        if s in active_by_s:
            ne = active_by_s[s]
            dt = t - ne.t0
            bend_dy = 0.0
            if ne.bend > 0.0:
                u = clamp((dt - 0.05) / max(0.06, min(0.24, ne.dur * 0.52)))
                bend_dy = -10.5 * ne.bend * (u * u * (3.0 - 2.0 * u))
            amp = 4.8 * math.exp(-dt * 5.0)
            fx_fret = fret_center_x(ne.f)
            pts = []
            for k in range(25):
                px_s = NUT_OPEN_X + (NECK_X1 + 8 - NUT_OPEN_X) * (k / 24.0)
                if ne.f > 0 and px_s >= fx_fret:
                    frac = (px_s - fx_fret) / max(1.0, (NECK_X1 + 8 - fx_fret))
                    dy = bend_dy * (1.0 - 0.55 * frac) + amp * math.sin(math.pi * frac) * math.sin(dt * 95.0 + k * 0.4)
                elif ne.f == 0:
                    frac = k / 24.0
                    dy = amp * math.sin(math.pi * frac) * math.sin(dt * 95.0 + k * 0.4)
                else:
                    frac = max(0.0, (px_s - NUT_OPEN_X) / max(1.0, fx_fret - NUT_OPEN_X))
                    dy = bend_dy * frac
                pts.append((px_s, sy + dy))
            draw.line(pts, fill=col, width=max(2, int(round(thick))))
        else:
            draw.line([(NUT_OPEN_X - 6, sy), (NECK_X1 + 10, sy)], fill=str_idle, width=max(1, int(round(thick))))

    trail_notes = [note_events[i] for i in range(i_lo, i_hi)
                   if 0.0 <= (t - (note_events[i].t0 + note_events[i].dur)) <= 0.45]
    antic_notes = [note_events[i] for i in range(i_lo, i_hi) if 0.0 < (note_events[i].t0 - t) <= 0.28]

    for k in range(len(trail_notes) - 1):
        n1, n2 = trail_notes[k], trail_notes[k + 1]
        if 0.0 < (n2.t0 - n1.t0) <= 0.42:
            age = t - (n1.t0 + n1.dur)
            frac = max(0.0, 1.0 - age / 0.45)
            if frac > 0.12:
                draw.line([(fret_center_x(n1.f), STRING_YS[n1.s]),
                           (fret_center_x(n2.f), STRING_YS[n2.s])],
                          fill=blend_rgb(NECK_BG, n1.color, 0.45 * frac), width=3)

    for ne in trail_notes:
        age = t - (ne.t0 + ne.dur)
        frac = max(0.0, 1.0 - age / 0.45)
        fx, sy = fret_center_x(ne.f), STRING_YS[ne.s]
        r = 7 + 8 * frac
        draw.ellipse([fx - r, sy - r, fx + r, sy + r], fill=blend_rgb(NECK_BG, ne.color, 0.62 * frac))

    for ne in antic_notes:
        dt = ne.t0 - t
        fx, sy = fret_center_x(ne.f), STRING_YS[ne.s]
        r = 18 + 18 * (dt / 0.28)
        draw.ellipse([fx - r, sy - r, fx + r, sy + r],
                     outline=blend_rgb(NECK_BG, ne.color, 0.72 * (1.0 - dt / 0.28)), width=2)

    for ne in active_notes:
        fx, sy = fret_center_x(ne.f), STRING_YS[ne.s]
        dt = t - ne.t0
        bend_dy = 0.0
        cur_semi_bend = 0.0
        if ne.bend > 0.0:
            u = clamp((dt - 0.05) / max(0.06, min(0.24, ne.dur * 0.52)))
            su = u * u * (3.0 - 2.0 * u)
            bend_dy = -10.5 * ne.bend * su
            cur_semi_bend = ne.bend * su
        if abs(bend_dy) > 1.5:
            draw.line([(fx, sy), (fx, sy + bend_dy)], fill=(253, 224, 71), width=3)
        cy = sy + bend_dy
        u_pop = clamp(dt / 0.09)
        sc = 1.0 + 2.70158 * ((u_pop - 1.0) ** 3) + 1.70158 * ((u_pop - 1.0) ** 2)
        r = int(19 * sc)
        draw.ellipse([fx - r - 5, cy - r - 5, fx + r + 5, cy + r + 5],
                     fill=blend_rgb(NECK_BG, ne.color, 0.45))
        draw.ellipse([fx - r, cy - r, fx + r, cy + r], fill=ne.color, outline=(255, 255, 255), width=3)
        draw_centered_text(draw, fx, cy, str(ne.f), get_font(17, True), (255, 255, 255))

        midi_val = OPEN_MIDI[ne.s] + ne.f + int(round(cur_semi_bend))
        note_lbl = NOTE_NAMES[midi_val % 12]
        if ne.bend > 0.0:
            tag = f"{note_lbl} ↗{ne.f + int(round(ne.bend))}"
        elif ne.tech:
            tag = f"{note_lbl}·{ne.tech}"
        else:
            tag = note_lbl
        tag_y = cy + 28 if ne.s == 5 else cy - 28
        tw, _, _ = text_size(draw, tag, get_font(12, True))
        pw = tw + 12
        draw.rounded_rectangle([fx - pw / 2, tag_y - 10, fx + pw / 2, tag_y + 10],
                               radius=6, fill=(10, 14, 24), outline=(210, 220, 235), width=1)
        draw_centered_text(draw, fx, tag_y, tag, get_font(12, True), (255, 255, 255))

    # --- 3. CLIPPED SCROLLING GUITAR TAB VIEWPORT ---
    tab_im = tab_bg.copy()
    td = ImageDraw.Draw(tab_im)

    t_left = t - TAB_PLAYHEAD_LOCAL_X / PX_PER_SEC
    t_right = t + (TAB_VP_W - TAB_PLAYHEAD_LOCAL_X) / PX_PER_SEC

    b_lo = max(0, bisect.bisect_left(bar_ts, t_left - 2.5))
    b_hi = min(len(bar_lines), bisect.bisect_right(bar_ts, t_right + 0.5))
    beat_col = (26, 36, 54)
    bar_col = (95, 112, 136)
    chord_pill_bg = blend_rgb(TAB_BG, col, 0.22)
    chord_pill_bd = blend_rgb(TAB_BG, col, 0.78)
    for bi in range(b_lo, b_hi):
        bt, bnum, _ = bar_lines[bi]
        bx = TAB_PLAYHEAD_LOCAL_X + (bt - t) * PX_PER_SEC
        for b_sub in (1, 2, 3):
            sx = bx + b_sub * SPB * PX_PER_SEC
            if 0 <= sx <= TAB_VP_W:
                td.line([(sx, 48), (sx, TAB_VP_H - 28)], fill=beat_col, width=1)
        if 0 <= bx <= TAB_VP_W:
            td.line([(bx, 42), (bx, TAB_VP_H - 24)], fill=bar_col, width=3)
        if -40 <= bx <= TAB_VP_W + 40:
            cname = chord_events[bi].name if bi < len(chord_events) else ""
            td.text((bx + 8, 9), f"M{bnum}", font=get_font(15, True), fill=INK_MUTED)
            if cname:
                cw, _, _ = text_size(td, cname, get_font(18, True))
                td.rounded_rectangle([bx + 54, 4, bx + 74 + cw, 29], radius=6,
                                     fill=chord_pill_bg, outline=chord_pill_bd, width=1)
                td.text((bx + 64, 7), cname, font=get_font(18, True), fill=INK_LIGHT)

    td.line([(TAB_PLAYHEAD_LOCAL_X, 34), (TAB_PLAYHEAD_LOCAL_X, TAB_VP_H - 10)],
            fill=blend_rgb(TAB_BG, col, 0.35), width=14)
    td.line([(TAB_PLAYHEAD_LOCAL_X, 34), (TAB_PLAYHEAD_LOCAL_X, TAB_VP_H - 10)],
            fill=(255, 255, 255), width=3)

    n_lo = max(0, bisect.bisect_left(note_t0s, t_left - 2.5))
    n_hi = min(len(note_events), bisect.bisect_right(note_t0s, t_right + 0.3))

    for ni in range(n_lo, n_hi):
        ne = note_events[ni]
        nx0 = TAB_PLAYHEAD_LOCAL_X + (ne.t0 - t) * PX_PER_SEC
        nx1 = TAB_PLAYHEAD_LOCAL_X + (ne.t0 + ne.dur - t) * PX_PER_SEC
        ny = TAB_LOCAL_YS[ne.s]
        is_hit = ne.t0 <= t < ne.t0 + ne.dur

        if nx1 > nx0 + 22:
            if ne.vib > 0.0:
                tail_col = blend_rgb(TAB_BG, ne.color, 0.90 if is_hit else 0.55)
                pts = []
                n_pts = max(8, int((nx1 - nx0) / 5))
                for k in range(n_pts + 1):
                    px_v = nx0 + 16 + (nx1 - nx0 - 16) * (k / float(n_pts))
                    pts.append((px_v, ny - 13 + 3.2 * math.sin(k * 1.15)))
                td.line(pts, fill=tail_col, width=2)
            elif ne.dur > 0.25:
                tail_col = blend_rgb(TAB_BG, ne.color, 0.45 if is_hit else 0.25)
                td.line([(nx0 + 18, ny), (nx1, ny)], fill=tail_col, width=6)

        if ne.tech in ("h", "p") and ne.prev_same_s_idx >= 0:
            pne = note_events[ne.prev_same_s_idx]
            if 0.0 < (ne.t0 - pne.t0) <= 0.75:
                px_prev = TAB_PLAYHEAD_LOCAL_X + (pne.t0 - t) * PX_PER_SEC
                if abs(nx0 - px_prev) > 14:
                    arc_col = (253, 224, 71) if is_hit else blend_rgb(TAB_BG, ne.color, 0.85)
                    td.arc([px_prev + 6, ny - 34, nx0 - 6, ny - 6], start=190, end=350, fill=arc_col, width=2)
                    draw_centered_text(td, 0.5 * (px_prev + nx0), ny - 29, ne.tech.upper(),
                                       get_font(12, True), arc_col)

        if ne.tech in ("/", "\\") and ne.prev_same_s_idx >= 0:
            pne = note_events[ne.prev_same_s_idx]
            if 0.0 < (ne.t0 - pne.t0) <= 0.85:
                px_prev = TAB_PLAYHEAD_LOCAL_X + (pne.t0 - t) * PX_PER_SEC
                if abs(nx0 - px_prev) > 18:
                    sl_col = (253, 224, 71) if is_hit else blend_rgb(TAB_BG, ne.color, 0.85)
                    y_a, y_b = (ny + 7, ny - 7) if ne.tech == "/" else (ny - 7, ny + 7)
                    td.line([(px_prev + 16, y_a), (nx0 - 16, y_b)], fill=sl_col, width=2)

    for ni in range(n_lo, n_hi):
        ne = note_events[ni]
        nx = TAB_PLAYHEAD_LOCAL_X + (ne.t0 - t) * PX_PER_SEC
        ny = TAB_LOCAL_YS[ne.s]
        is_hit = ne.t0 <= t < ne.t0 + ne.dur
        is_past = ne.t0 + ne.dur <= t
        txt = f"{ne.f}↗{ne.f + int(round(ne.bend))}" if ne.bend > 0.0 else str(ne.f)
        tw, _, _ = text_size(td, txt, get_font(22, True))
        pw = max(36, tw + 16)
        ph = 32 if is_hit else 28

        if is_hit:
            td.rounded_rectangle([nx - pw / 2 - 3, ny - ph / 2 - 2, nx + pw / 2 + 3, ny + ph / 2 + 2],
                                 radius=9, fill=ne.color, outline=(255, 255, 255), width=2)
            draw_centered_text(td, nx, ny, txt, get_font(22, True), (255, 255, 255))
        elif is_past:
            td.rounded_rectangle([nx - pw / 2, ny - ph / 2, nx + pw / 2, ny + ph / 2],
                                 radius=7, fill=TAB_BG, outline=blend_rgb(TAB_BG, ne.color, 0.35), width=1)
            draw_centered_text(td, nx, ny, txt, get_font(20, True), blend_rgb(TAB_BG, INK_MUTED, 0.55))
        else:
            td.rounded_rectangle([nx - pw / 2, ny - ph / 2, nx + pw / 2, ny + ph / 2],
                                 radius=7, fill=(17, 24, 39), outline=blend_rgb(TAB_BG, ne.color, 0.90), width=2)
            draw_centered_text(td, nx, ny, txt, get_font(20, True), INK_LIGHT)

        if ne.bend > 0.0:
            ax = nx + pw / 2 + 6
            td.line([(ax, ny + 8), (ax, ny - 16)], fill=(253, 224, 71), width=2)
            td.polygon([(ax, ny - 21), (ax - 5, ny - 13), (ax + 5, ny - 13)], fill=(253, 224, 71))

    if t < ci_dur:
        cx, cy = TAB_VP_W / 2.0, TAB_VP_H / 2.0 + 10
        td.rounded_rectangle([cx - 260, cy - 66, cx + 260, cy + 66], radius=20,
                             fill=(11, 16, 28), outline=col, width=3)
        draw_centered_text(td, cx, cy - 28, f"JERRY GARCIA JAM  •  {BPM} BPM  •  GET READY",
                           get_font(18, True), INK_MUTED)
        draw_centered_text(td, cx, cy + 20, str(beat_in_bar), get_font(56, True), col)

    frame.paste(tab_im, (TAB_VP_X0, TAB_VP_Y0))

    # --- 4. BOTTOM MOVEMENT TIMELINE ---
    total_bars = 160
    x0_bar = 72
    avail_w = 1776.0
    cur_x = x0_bar
    for w in mv_windows:
        seg_w = avail_w * (w.mv["bars"] / float(total_bars))
        sx0, sx1 = cur_x + 3, cur_x + seg_w - 3
        cur_x += seg_w
        scol = w.mv["color"]
        is_cur = (w.mv["id"] == mv["id"])
        is_done = (t >= w.t1)
        alpha = 0.90 if is_cur else (0.45 if is_done else 0.16)
        fill_seg = blend_rgb(PANEL_BG, scol, alpha)
        bd_col = (255, 255, 255) if is_cur else blend_rgb(PANEL_BG, scol, 0.55)
        draw.rounded_rectangle([sx0, 896, sx1, 956], radius=10, fill=fill_seg,
                               outline=bd_col, width=3 if is_cur else 1)
        if is_cur and w.t1 > w.t0:
            prog = clamp((t - w.t0) / (w.t1 - w.t0))
            pw_bar = (sx1 - sx0) * prog
            if pw_bar > 6:
                draw.rounded_rectangle([sx0 + 2, 949, sx0 + pw_bar - 2, 954], radius=2, fill=(255, 255, 255))
        lbl = f"#{w.mv['id']} {w.mv['name']}" if seg_w > 220 else f"#{w.mv['id']} {w.mv['name'].split()[0]}"
        draw_centered_text(draw, 0.5 * (sx0 + sx1), 918, lbl, get_font(15, True),
                           (12, 17, 29) if is_cur else (INK_LIGHT if is_done else INK_MUTED))
        sub_txt = f"Bars {w.bar0}-{w.bar1} • {w.mv['tone']}" if seg_w > 210 else f"Bars {w.bar0}-{w.bar1}"
        draw_centered_text(draw, 0.5 * (sx0 + sx1), 938, sub_txt,
                           get_font(12, False), (22, 30, 48) if is_cur else INK_MUTED)

    next_w = next((w for w in mv_windows if w.mv["id"] == mv["id"] + 1), None)
    if next_w and (cur_mv_w.t1 - t) <= 8.0 * SPB:
        draw_centered_text(draw, W / 2.0, 1006,
                           f"NEXT MOVEMENT ->  PART {next_w.mv['id']}: {next_w.mv['name']}  ({next_w.mv['tone']}  •  {next_w.mv['mode_name']})",
                           get_font(23, True), next_w.mv["color"])
    else:
        draw_centered_text(draw, W / 2.0, 1006,
                           "JERRY GARCIA SOLO STUDY (B & E MAJOR / MIXOLYDIAN)  •  GOLD RING = CHORD ROOT  •  COLORED RING = CHORD TONE  •  H / P / SLIDE / BEND",
                           get_font(17, True), INK_MUTED)
    return frame


# ==============================================================================
# 7. MULTI-CORE EXPORT PIPELINE
# ==============================================================================
def is_safe_for_multiprocessing() -> bool:
    main_mod = sys.modules.get("__main__")
    if not main_mod:
        return False
    main_file = getattr(main_mod, "__file__", None)
    if not main_file:
        return False
    lower = str(main_file).lower()
    if "_pyrepl" in lower or "pyrepl" in lower or "ipython" in lower or "idle" in lower:
        return False
    if not os.path.isfile(main_file):
        return False
    if main_file.startswith("<") and main_file.endswith(">"):
        return False
    if not (main_file.endswith(".py") or main_file.endswith(".pyw")):
        return False
    return True


def _worker(args):
    (ci, f0, f1, seg_path, total_dur, full_dur, ci_dur, mv_windows, notes,
     chords, bars, note_t0s, chord_t0s, bar_ts, spec, fps) = args
    base_bg = build_static_bg()
    tab_bg = build_tab_bg()
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:0", "-an",
        "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-threads", "2",
        "-pix_fmt", "yuv420p", "-video_track_timescale", "60000", seg_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for fi in range(f0, f1):
        im = render_frame(fi, base_bg, tab_bg, total_dur, full_dur, ci_dur,
                          mv_windows, notes, chords, bars, note_t0s, chord_t0s, bar_ts, spec, fps)
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    err = proc.stderr.read() if proc.stderr else b""
    if proc.wait() != 0:
        raise RuntimeError(f"Chunk {ci} failed:\n{err.decode(errors='ignore')}")
    return seg_path


def main():
    global FPS
    include_lead = True
    workers = min(4, os.cpu_count() or 1)
    out_path = OUTPUT_DEFAULT
    preview_sec: Optional[float] = None

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--no-lead":
            include_lead = False
            if out_path == OUTPUT_DEFAULT:
                out_path = os.path.join(os.getcwd(), "pro_jerry_garcia_backing_1080p60.mp4")
        elif a == "--fps" and i + 1 < len(args):
            FPS = int(args[i + 1])
            i += 1
        elif a == "--workers" and i + 1 < len(args):
            workers = max(1, int(args[i + 1]))
            i += 1
        elif a == "--preview" and i + 1 < len(args):
            preview_sec = float(args[i + 1])
            i += 1
        elif a == "--single":
            workers = 1
        elif not a.startswith("--") and a.endswith(".mp4"):
            out_path = os.path.abspath(a)
        i += 1

    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found on PATH! Please install ffmpeg.")

    if not is_safe_for_multiprocessing() and workers > 1:
        print("[Notice] Interactive Python REPL (_pyrepl / stdin) detected.")
        print("         Auto-switching to reliable single-process rendering (safe mode).")
        print("         Tip: To enable 4x multi-core speed, save this script to a file and run:")
        print("              python3 pro_jerry_garcia_playalong.py\n")
        workers = 1

    t_start = time.time()
    total_dur, full_dur, ci_dur, mv_w, notes, chords, bars = build_timeline(max_seconds=preview_sec)
    note_t0s = [n.t0 for n in notes]
    chord_t0s = [c.t0 for c in chords]
    bar_ts = [b[0] for b in bars]
    total_frames = int(round(total_dur * FPS))
    mode_str = "FULL JERRY LEAD + 5-PIECE BAND" if include_lead else "PURE 5-PIECE BACKING TRACK"
    print(f"=== Pro Jerry Garcia Play-Along ({W}x{H} @ {FPS}fps, {total_dur:.1f}s, {len(notes)} notes, {mode_str}, {workers} workers) ===")

    with tempfile.TemporaryDirectory() as tmpdir:
        print("[1/3] Synthesizing 5-piece band (Drums, Phil Bass, Bob Rhythm, B3 Organ, Mu-Tron III & Tiger Lead)...")
        wav_path, spec = build_audio(tmpdir, total_dur, ci_dur, mv_w, notes, chords, include_lead=include_lead)

        print(f"[2/3] Rendering {total_frames} frames...")
        if workers <= 1:
            base_bg = build_static_bg()
            tab_bg = build_tab_bg()
            cmd = [
                "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:0", "-i", wav_path,
                "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "224k", "-movflags", "+faststart", "-shortest", out_path,
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            assert proc.stdin is not None
            for fi in range(total_frames):
                im = render_frame(fi, base_bg, tab_bg, total_dur, full_dur, ci_dur,
                                  mv_w, notes, chords, bars, note_t0s, chord_t0s, bar_ts, spec, FPS)
                proc.stdin.write(im.tobytes())
                if (fi + 1) % (FPS * 5) == 0 or fi == total_frames - 1:
                    pct = 100.0 * (fi + 1) / total_frames
                    el = time.time() - t_start
                    fps_c = (fi + 1) / max(0.1, el)
                    eta = (total_frames - (fi + 1)) / max(0.1, fps_c)
                    print(f"    Frame {fi + 1}/{total_frames} ({pct:5.1f}%) | {fps_c:5.1f} fps | Elapsed: {el:5.1f}s | ETA: {eta:5.1f}s")
            proc.stdin.close()
            err = proc.stderr.read() if proc.stderr else b""
            if proc.wait() != 0:
                raise RuntimeError(err.decode(errors="ignore"))
        else:
            chunk = math.ceil(total_frames / workers)
            tasks = []
            for ci in range(workers):
                f0, f1 = ci * chunk, min(total_frames, (ci + 1) * chunk)
                if f0 < f1:
                    tasks.append((ci, f0, f1, os.path.join(tmpdir, f"seg_{ci:02d}.mp4"),
                                  total_dur, full_dur, ci_dur, mv_w, notes, chords, bars,
                                  note_t0s, chord_t0s, bar_ts, spec, FPS))
            with ProcessPoolExecutor(max_workers=workers) as ex:
                segs = list(ex.map(_worker, tasks))

            print("[3/3] Concatenating & muxing AAC audio...")
            cfile = os.path.join(tmpdir, "concat.txt")
            with open(cfile, "w", encoding="utf-8") as f:
                for sp in segs:
                    safe_sp = sp.replace("\\", "/").replace("'", "'\\''")
                    f.write(f"file '{safe_sp}'\n")
            subprocess.run(
                ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", cfile, "-i", wav_path,
                 "-c:v", "copy", "-c:a", "aac", "-b:a", "224k", "-movflags", "+faststart", "-shortest", out_path],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
            )

    mb = os.path.getsize(out_path) / (1024.0 * 1024.0)
    print(f"[DONE] {out_path} ({mb:.2f} MB) in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
