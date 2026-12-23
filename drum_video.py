#!/usr/bin/env python3
"""
ESSENTIAL DRUM PATTERNS — Pro YouTube 1080p 60fps Music Education Masterclass
==============================================================================
4.5-minute (270s) modular slide-driven explainer covering rhythm subdivisions,
Classic Rock, Disco, Funk Ghost Notes, Hip-Hop Swing & Boom Bap, Modern Trap
(808s + 32nd Hi-Hat Rolls), and Jazz Triplet Ride Swing.

Dual Signature Visualizers:
  1. Authentic FL Studio Channel Rack / Step Sequencer & Piano Roll
  2. Animated Overhead Acoustic Drum Kit with Sticks, Beater & Shockwaves

Focused Anti-Clutter Design:
  22 distinct slides across 6 visual templates so every scene has one clear
  educational hero and plenty of visual breathing room.

Requirements:
  - Python 3.9+
  - numpy, pillow
  - ffmpeg on PATH
"""

import os
import sys
import math
import time
import wave
import shutil
import asyncio
import tempfile
import subprocess
from dataclasses import dataclass, field
from concurrent.futures import ProcessPoolExecutor
from typing import List, Tuple, Dict, Optional, Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

# ==============================================================================
# 1. CONFIGURATION & STUDIO PALETTE
# ==============================================================================
W, H = 1920, 1080
FPS = 60
SR = 44100
DURATION = 270.0  # 4 minutes 30 seconds
OUTPUT_MP4 = os.path.join(os.getcwd(), "drum_patterns_masterclass_1080p60.mp4")

# Luminous Studio Canvas
BG_TOP = (248, 250, 253)
BG_EDGE = (231, 238, 248)
INK_DARK = (15, 23, 42)
INK_MUTED = (100, 116, 139)
CARD_BG = (255, 255, 255)
CARD_BORDER = (203, 213, 225)

# Authentic FL Studio Dark Rack Palette
DAW_BG = (27, 31, 38)
DAW_TOOLBAR = (37, 42, 52)
DAW_ROW_BG = (33, 38, 47)
DAW_PAD_A = (58, 65, 80)      # Beats 1 & 3 (cool charcoal)
DAW_PAD_B = (92, 62, 72)      # Beats 2 & 4 (muted FL rose-slate)
DAW_GRID_LINE = (48, 55, 68)
DAW_TEXT = (226, 232, 240)
DAW_MUTED = (132, 145, 165)

# Drum Kit Studio Rug & Hardware
RUG_FILL = (30, 36, 48)
RUG_RING = (54, 64, 82)
CHROME = (208, 216, 228)
CHROME_DARK = (118, 129, 146)
WOOD_SHELL = (168, 98, 48)
CYMBAL_GOLD = (214, 174, 86)
CYMBAL_EDGE = (165, 126, 52)

# Instrument Signature Colors (consistent across DAW, Drum Kit, Grid, Captions)
DRUM_COLORS: Dict[str, Tuple[int, int, int]] = {
    "kick":      (244, 63, 94),    # Coral Red
    "808":       (236, 72, 153),   # Neon Magenta
    "snare":     (245, 158, 11),   # Amber Gold
    "ghost":     (251, 191, 36),   # Soft Gold
    "clap":      (249, 115, 22),   # Vivid Orange
    "ch_hat":    (6, 182, 212),    # Electric Cyan
    "op_hat":    (16, 185, 129),   # Emerald Teal
    "pedal_hat": (20, 184, 166),   # Teal Mint
    "ride":      (139, 92, 246),   # Royal Violet
    "crash":     (168, 85, 247),   # Bright Purple
    "tom":       (59, 130, 246),   # Cobalt Blue
}

DRUM_BRIGHT: Dict[str, Tuple[int, int, int]] = {
    "kick":      (253, 164, 175),
    "808":       (249, 168, 212),
    "snare":     (252, 211, 77),
    "ghost":     (253, 230, 138),
    "clap":      (253, 186, 116),
    "ch_hat":    (103, 232, 249),
    "op_hat":    (110, 231, 183),
    "pedal_hat": (94, 234, 212),
    "ride":      (196, 181, 253),
    "crash":     (216, 180, 254),
    "tom":       (147, 197, 253),
}

# ==============================================================================
# 2. DATA STRUCTURES: PATTERNS, SLIDES, CAPTIONS
# ==============================================================================
@dataclass
class StepHit:
    step: int
    vel: float = 1.0
    sub: int = 1       # 1=normal, 2=32nd roll, 3=triplet ratchet, 4=64th burst
    pitch: int = 0     # MIDI note override (for 808s or Trap hi-hat pitch staircases)


@dataclass
class DrumTrack:
    inst: str
    label: str
    hits: List[StepHit]


@dataclass
class DrumPattern:
    id: str
    name: str
    bpm: float
    steps_per_bar: int          # 16 (4/4) or 12 (triplet swing)
    swing_ratio: float          # 0.50 (straight) .. 0.667 (full triplet swing)
    kit_style: str              # rock, disco, funk, boom_bap, trap, jazz
    tracks: List[DrumTrack]
    alt_kick_bar2: Optional[List[StepHit]] = None


@dataclass
class AudioSegment:
    t0: float
    t1: float
    pattern_id: str
    active_tracks: Optional[List[str]] = None  # filter tracks for gradual build!
    gain: float = 1.0
    crash_on_start: bool = False


@dataclass
class SlideSpec:
    id: str
    t0: float
    t1: float
    template: str               # TITLE_CARD, CONCEPT_GRID, DAW_SEQUENCER, DRUM_KIT_STAGE, SPLIT_DAW_KIT, EVOLUTION_MAP
    chapter: str
    title: str
    subtitle: str
    accent: str
    audio_segs: List[AudioSegment] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CaptionCue:
    t0: float
    t1: float
    text: str
    accent: str
    highlight_words: List[int]


def _h(steps: List[int], vel: float = 1.0, sub: int = 1, pitch: int = 0) -> List[StepHit]:
    return [StepHit(s, vel=vel, sub=sub, pitch=pitch) for s in steps]


def _hv(pairs: List[Tuple[int, float]]) -> List[StepHit]:
    return [StepHit(s, vel=v) for s, v in pairs]


# --- Library of Iconic Drum Patterns ---
PATTERNS: Dict[str, DrumPattern] = {
    "intro_beat": DrumPattern(
        "intro_beat", "INTRO GROOVE", 100, 16, 0.50, "rock",
        tracks=[
            DrumTrack("kick", "KICK", _h([0, 8, 10], 0.95)),
            DrumTrack("snare", "SNARE", _h([4, 12], 0.95)),
            DrumTrack("ch_hat", "CLOSED HAT", _hv([(s, 0.85 if s % 4 == 0 else 0.55) for s in range(0, 16, 2)])),
        ],
    ),
    "grid_quarters": DrumPattern(
        "grid_quarters", "QUARTER NOTES", 100, 16, 0.50, "rock",
        tracks=[DrumTrack("kick", "KICK", _h([0, 4, 8, 12], 0.95))],
    ),
    "grid_eighths": DrumPattern(
        "grid_eighths", "EIGHTH NOTES", 100, 16, 0.50, "rock",
        tracks=[
            DrumTrack("kick", "KICK", _h([0, 8], 0.90)),
            DrumTrack("ch_hat", "CLOSED HAT", _hv([(s, 0.88 if s % 4 == 0 else 0.62) for s in range(0, 16, 2)])),
        ],
    ),
    "grid_sixteenths": DrumPattern(
        "grid_sixteenths", "SIXTEENTH NOTES", 100, 16, 0.50, "funk",
        tracks=[
            DrumTrack("kick", "KICK", _h([0, 8], 0.90)),
            DrumTrack("snare", "SNARE", _h([4, 12], 0.90)),
            DrumTrack("ch_hat", "CLOSED HAT", _hv([(s, 0.92 if s % 4 == 0 else (0.72 if s % 2 == 0 else 0.45)) for s in range(16)])),
        ],
    ),
    "trio_build": DrumPattern(
        "trio_build", "THE CORE TRIO", 96, 16, 0.50, "rock",
        tracks=[
            DrumTrack("kick", "KICK", _h([0, 8], 0.98)),
            DrumTrack("snare", "SNARE", _h([4, 12], 0.96)),
            DrumTrack("ch_hat", "CLOSED HAT", _hv([(s, 0.85 if s % 4 == 0 else 0.58) for s in range(0, 16, 2)])),
        ],
    ),
    "rock_money": DrumPattern(
        "rock_money", "PAT 01 • MONEY BEAT", 100, 16, 0.50, "rock",
        tracks=[
            DrumTrack("kick", "KICK", _h([0, 8], 1.0)),
            DrumTrack("snare", "SNARE", _h([4, 12], 0.98)),
            DrumTrack("ch_hat", "CLOSED HAT", _hv([(s, 0.88 if s % 4 == 0 else 0.58) for s in range(0, 16, 2)])),
        ],
        alt_kick_bar2=_h([0, 8, 10], 1.0),
    ),
    "disco_4otf": DrumPattern(
        "disco_4otf", "FOUR-ON-THE-FLOOR", 120, 16, 0.50, "disco",
        tracks=[
            DrumTrack("kick", "KICK", _h([0, 4, 8, 12], 1.0)),
            DrumTrack("snare", "SNARE", _h([4, 12], 0.92)),
            DrumTrack("ch_hat", "CLOSED HAT", _h([0, 4, 8, 12], 0.72)),
            DrumTrack("op_hat", "OPEN HAT", _h([2, 6, 10, 14], 0.86)),
        ],
    ),
    "rock_sync": DrumPattern(
        "rock_sync", "PAT 02 • SYNCOPATED KICK", 104, 16, 0.50, "rock",
        tracks=[
            DrumTrack("kick", "KICK", _h([0, 7, 10], 1.0)),
            DrumTrack("snare", "SNARE", _h([4, 12], 0.98)),
            DrumTrack("ch_hat", "CLOSED HAT", _hv([(s, 0.86 if s % 4 == 0 else 0.58) for s in range(0, 16, 2)])),
            DrumTrack("op_hat", "OPEN HAT", _h([14], 0.78)),
        ],
    ),
    "funk_pocket": DrumPattern(
        "funk_pocket", "PAT 03 • FUNK POCKET", 98, 16, 0.52, "funk",
        tracks=[
            DrumTrack("kick", "KICK", _hv([(0, 1.0), (3, 0.82), (6, 0.85), (10, 0.90)])),
            DrumTrack("snare", "SNARE", _h([4, 12], 1.0)),
            DrumTrack("ghost", "GHOST SNARE", _hv([(7, 0.27), (9, 0.25), (11, 0.28), (15, 0.26)])),
            DrumTrack("ch_hat", "CLOSED HAT", _hv([
                (s, 0.92 if s % 4 == 0 else (0.72 if s % 2 == 0 else 0.42)) for s in range(16) if s != 14
            ])),
            DrumTrack("op_hat", "OPEN HAT", _h([14], 0.76)),
        ],
    ),
    "swing_straight": DrumPattern(
        "swing_straight", "50% STRAIGHT GRID", 90, 16, 0.50, "boom_bap",
        tracks=[
            DrumTrack("kick", "KICK", _h([0, 3, 7, 10], 0.96)),
            DrumTrack("snare", "SNARE", _h([4, 12], 0.95)),
            DrumTrack("ch_hat", "CLOSED HAT", _hv([(s, 0.84 if s % 2 == 0 else 0.44) for s in [0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15]])),
        ],
    ),
    "boom_bap": DrumPattern(
        "boom_bap", "PAT 04 • 90s BOOM BAP", 90, 16, 0.62, "boom_bap",
        tracks=[
            DrumTrack("kick", "KICK", _hv([(0, 1.0), (3, 0.84), (7, 0.80), (10, 0.94)])),
            DrumTrack("snare", "SNARE", _h([4, 12], 0.98)),
            DrumTrack("ch_hat", "CLOSED HAT", _hv([
                (0, 0.88), (2, 0.72), (3, 0.42), (4, 0.86),
                (6, 0.70), (7, 0.40), (8, 0.88), (10, 0.72),
                (11, 0.44), (12, 0.86), (14, 0.72), (15, 0.42),
            ])),
            DrumTrack("op_hat", "OPEN HAT", _h([14], 0.50)),
        ],
    ),
    "trap_halftime": DrumPattern(
        "trap_halftime", "PAT 05 • TRAP HALF-TIME", 140, 16, 0.50, "trap",
        tracks=[
            DrumTrack("808", "808 SUB", [
                StepHit(0, 1.0, pitch=36),   # C2
                StepHit(6, 0.92, pitch=36),  # C2
                StepHit(10, 0.94, pitch=32), # G#1
                StepHit(13, 0.90, pitch=31), # G1
            ]),
            DrumTrack("kick", "TRAP KICK", _h([0, 6, 10, 13], 0.96)),
            DrumTrack("clap", "HALF-TIME CLAP", _h([8], 1.0)),
            DrumTrack("ch_hat", "HI-HAT ROLLS", [
                StepHit(0, 0.84), StepHit(2, 0.76), StepHit(4, 0.82),
                StepHit(6, 0.78, sub=2), StepHit(7, 0.72, sub=3),
                StepHit(8, 0.86), StepHit(10, 0.76), StepHit(12, 0.82),
                StepHit(14, 0.75, sub=2), StepHit(15, 0.85, sub=3),
            ]),
        ],
    ),
    "trap_roll_zoom": DrumPattern(
        "trap_roll_zoom", "TRAP PIANO ROLL", 140, 16, 0.50, "trap",
        tracks=[
            DrumTrack("808", "808 SUB", [StepHit(0, 0.88, pitch=36), StepHit(10, 0.85, pitch=32)]),
            DrumTrack("clap", "CLAP", _h([8], 0.92)),
            DrumTrack("ch_hat", "HAT ROLL", [
                StepHit(0, 0.88, pitch=72), StepHit(2, 0.80, pitch=72),
                StepHit(4, 0.86, pitch=72), StepHit(5, 0.74, pitch=72),
                StepHit(6, 0.82, sub=2, pitch=72), StepHit(7, 0.84, sub=2, pitch=70),
                StepHit(8, 0.88, pitch=72), StepHit(10, 0.80, pitch=72),
                StepHit(12, 0.85, pitch=72), StepHit(13, 0.78, sub=2, pitch=70),
                StepHit(14, 0.82, sub=3, pitch=68), StepHit(15, 0.86, sub=2, pitch=67),
            ]),
        ],
    ),
    "jazz_ride_intro": DrumPattern(
        "jazz_ride_intro", "TRIPLET RIDE", 136, 12, 0.50, "jazz",
        tracks=[
            DrumTrack("ride", "RIDE CYMBAL", _hv([(0, 0.94), (3, 0.92), (5, 0.68), (6, 0.94), (9, 0.92), (11, 0.68)])),
            DrumTrack("pedal_hat", "HAT PEDAL", _h([3, 9], 0.78)),
        ],
    ),
    "jazz_swing": DrumPattern(
        "jazz_swing", "PAT 06 • JAZZ SWING", 136, 12, 0.50, "jazz",
        tracks=[
            DrumTrack("ride", "RIDE CYMBAL", _hv([(0, 0.96), (3, 0.92), (5, 0.70), (6, 0.95), (9, 0.92), (11, 0.70)])),
            DrumTrack("pedal_hat", "HAT PEDAL (2&4)", _h([3, 9], 0.84)),
            DrumTrack("kick", "FEATHERED KICK", _h([0, 3, 6, 9], 0.44)),
            DrumTrack("snare", "COMPING SNARE", _hv([(5, 0.52), (10, 0.68)])),
        ],
    ),
}

# --- 22 Slides Spanning 270.0 Seconds (4:30) ---
SLIDES: List[SlideSpec] = [
    SlideSpec(
        "s01_hook", 0.0, 8.0, "TITLE_CARD", "INTRO",
        "THE DNA OF DRUM PATTERNS",
        "From Classic Rock to Hip-Hop to Jazz",
        "kick",
        audio_segs=[AudioSegment(0.2, 7.8, "intro_beat", gain=0.82)],
        extra={"pulse_bpm": 100.0, "badges": ["ROCK", "FUNK", "BOOM BAP", "TRAP", "JAZZ"]},
    ),
    SlideSpec(
        "s02_grid_16", 8.0, 20.0, "CONCEPT_GRID", "00 • THE GRID",
        "THE 16-STEP GRID (FL STUDIO STYLE)",
        "One bar of 4/4 time splits into 16 equal rhythmic slots",
        "ch_hat",
        audio_segs=[
            AudioSegment(8.0, 12.0, "grid_quarters"),
            AudioSegment(12.0, 16.0, "grid_eighths"),
            AudioSegment(16.0, 20.0, "grid_sixteenths"),
        ],
        extra={"mode": "subdivision_16"},
    ),
    SlideSpec(
        "s03_core_trio", 20.0, 36.0, "DRUM_KIT_STAGE", "00 • THE KIT",
        "MEET THE CORE TRIO",
        "Every groove starts with three voices working as a team",
        "snare",
        audio_segs=[
            AudioSegment(20.0, 25.0, "trio_build", active_tracks=["kick"]),
            AudioSegment(25.0, 30.0, "trio_build", active_tracks=["kick", "snare"]),
            AudioSegment(30.0, 36.0, "trio_build", active_tracks=["kick", "snare", "ch_hat"]),
        ],
        extra={
            "mode": "trio_intro",
            "callouts": [
                ("kick", "KICK DRUM", "Low-end anchor • Beats 1 & 3"),
                ("snare", "SNARE DRUM", "Backbeat crack • Beats 2 & 4"),
                ("ch_hat", "HI-HAT", "Steady pulse • 8th-note motion"),
            ],
        },
    ),
    SlideSpec(
        "s04_ch1_rock", 36.0, 43.0, "TITLE_CARD", "CHAPTER 01",
        "CLASSIC ROCK & DISCO",
        "The Backbeat Revolution — Beats 2 & 4",
        "kick",
        audio_segs=[AudioSegment(36.1, 42.6, "rock_money", active_tracks=["ch_hat"], gain=0.45, crash_on_start=True)],
        extra={"pulse_bpm": 100.0, "badges": ["MONEY BEAT", "FOUR-ON-THE-FLOOR", "SYNCOPATION"]},
    ),
    SlideSpec(
        "s05_money_beat", 43.0, 61.0, "SPLIT_DAW_KIT", "01 • CLASSIC ROCK",
        "THE 'MONEY BEAT' (8TH-NOTE ROCK)",
        "FL Studio step pattern synced live to the acoustic kit",
        "kick",
        audio_segs=[AudioSegment(43.0, 61.0, "rock_money", crash_on_start=True)],
        extra={"pattern_id": "rock_money"},
    ),
    SlideSpec(
        "s06_disco_4otf", 61.0, 73.0, "DRUM_KIT_STAGE", "01 • DISCO & HOUSE",
        "FOUR-ON-THE-FLOOR",
        "Kick on every beat + Open Hi-Hat lifting every '&' offbeat",
        "op_hat",
        audio_segs=[AudioSegment(61.0, 73.0, "disco_4otf", crash_on_start=True)],
        extra={
            "pattern_id": "disco_4otf",
            "callouts": [
                ("kick", "KICK ALL 4 BEATS", "1 • 2 • 3 • 4 nonstop drive"),
                ("op_hat", "OPEN HAT ON '&'", "Lifts between every beat"),
                ("snare", "SNARE 2 & 4", "Locks the dance floor"),
            ],
        },
    ),
    SlideSpec(
        "s07_rock_sync", 73.0, 85.0, "DAW_SEQUENCER", "01 • VARIATION",
        "SYNCOPATING THE KICK",
        "Shifting one kick off the downbeat creates instant forward bounce",
        "kick",
        audio_segs=[
            AudioSegment(73.0, 77.6, "rock_money"),
            AudioSegment(77.6, 85.0, "rock_sync"),
        ],
        extra={"pattern_id": "rock_sync", "switch_t": 77.6, "before_id": "rock_money", "show_velocity": True},
    ),
    SlideSpec(
        "s08_ch2_funk", 85.0, 92.0, "TITLE_CARD", "CHAPTER 02",
        "FUNK & THE POCKET",
        "Loud Notes Keep Time. Quiet Notes Create Groove.",
        "snare",
        audio_segs=[AudioSegment(85.2, 91.6, "funk_pocket", active_tracks=["ch_hat", "ghost"], gain=0.72)],
        extra={"pulse_bpm": 98.0, "badges": ["16TH-NOTE GRID", "SYNCOPATION", "GHOST NOTES"]},
    ),
    SlideSpec(
        "s09_funk_daw", 92.0, 110.0, "DAW_SEQUENCER", "02 • FUNK GROOVE",
        "GHOST NOTES & STEP VELOCITY",
        "Look at the velocity bars below: 26% snare taps glue the pocket",
        "snare",
        audio_segs=[AudioSegment(92.0, 110.0, "funk_pocket", crash_on_start=True)],
        extra={"pattern_id": "funk_pocket", "show_velocity": True},
    ),
    SlideSpec(
        "s10_funk_kit", 110.0, 122.0, "DRUM_KIT_STAGE", "02 • FUNK ON THE KIT",
        "DYNAMICS: WHISPER VS CRACK",
        "Left hand whispers soft ghost notes between booming backbeats",
        "ghost",
        audio_segs=[AudioSegment(110.0, 122.0, "funk_pocket")],
        extra={
            "pattern_id": "funk_pocket",
            "callouts": [
                ("snare", "BACKBEAT (100%)", "High stick drop on 2 & 4"),
                ("ghost", "GHOST TAPS (26%)", "Barely 1 inch above head"),
                ("ch_hat", "16TH HI-HAT", "Accented driving pulse"),
            ],
        },
    ),
    SlideSpec(
        "s11_ch3_boombap", 122.0, 129.0, "TITLE_CARD", "CHAPTER 03",
        "90s HIP-HOP: BOOM BAP",
        "Slowing Funk Down — And Bending the Grid",
        "snare",
        audio_segs=[AudioSegment(122.2, 128.6, "boom_bap", active_tracks=["kick", "snare"], gain=0.65)],
        extra={"pulse_bpm": 90.0, "badges": ["~90 BPM", "MPC SWING", "VINYL PUNCH"]},
    ),
    SlideSpec(
        "s12_swing_theory", 129.0, 145.0, "CONCEPT_GRID", "03 • SWING PHYSICS",
        "STRAIGHT (50%) VS. MPC SWING (62%)",
        "Delaying the in-between 16th steps creates the classic head-nod bounce",
        "snare",
        audio_segs=[
            AudioSegment(129.0, 136.2, "swing_straight"),
            AudioSegment(136.2, 145.0, "boom_bap"),
        ],
        extra={"mode": "swing_compare", "switch_t": 136.2},
    ),
    SlideSpec(
        "s13_boombap_daw", 145.0, 161.0, "DAW_SEQUENCER", "03 • BOOM BAP",
        "90s BOOM BAP IN FL STUDIO",
        "Main Swing pushed to 62% — delayed kick pickups make the track breathe",
        "kick",
        audio_segs=[AudioSegment(145.0, 161.0, "boom_bap")],
        extra={"pattern_id": "boom_bap", "show_velocity": True},
    ),
    SlideSpec(
        "s14_boombap_kit", 161.0, 171.0, "DRUM_KIT_STAGE", "03 • ACOUSTIC HIP-HOP",
        "PLAYING BEHIND THE BEAT",
        "Live drummers recreate sampled swing with dry muffled drums",
        "kick",
        audio_segs=[AudioSegment(161.0, 171.0, "boom_bap")],
        extra={
            "pattern_id": "boom_bap",
            "callouts": [
                ("kick", "LAID-BACK KICK", "Swung 16th pickup hits"),
                ("snare", "DRY CRACK SNARE", "Tight muffled studio tone"),
                ("ch_hat", "DUSTY SWUNG HATS", "Loose pocket phrasing"),
            ],
        },
    ),
    SlideSpec(
        "s15_ch4_trap", 171.0, 178.0, "TITLE_CARD", "CHAPTER 04",
        "MODERN TRAP & HALF-TIME",
        "140 BPM on the Clock. 70 BPM in Your Head.",
        "808",
        audio_segs=[AudioSegment(171.2, 177.6, "trap_halftime", active_tracks=["ch_hat", "808"], gain=0.65)],
        extra={"pulse_bpm": 70.0, "badges": ["HALF-TIME CLAP", "808 SUB", "32ND HAT ROLLS"]},
    ),
    SlideSpec(
        "s16_trap_daw", 178.0, 196.0, "DAW_SEQUENCER", "04 • TRAP ARCHITECTURE",
        "HALF-TIME CLAP + 808 + HI-HAT ROLLS",
        "Clap hits once per bar (Step 9), opening huge space for sub-bass & ratchets",
        "808",
        audio_segs=[AudioSegment(178.0, 196.0, "trap_halftime")],
        extra={"pattern_id": "trap_halftime", "show_velocity": True},
    ),
    SlideSpec(
        "s17_trap_pianoroll", 196.0, 211.0, "CONCEPT_GRID", "04 • PIANO ROLL ZOOM",
        "INSIDE THE TRAP HI-HAT ROLL",
        "FL Studio Piano Roll: mixing 8ths, 32nd bursts & descending pitch drops",
        "ch_hat",
        audio_segs=[AudioSegment(196.0, 211.0, "trap_roll_zoom")],
        extra={"mode": "piano_roll_trap"},
    ),
    SlideSpec(
        "s18_ch5_jazz", 211.0, 218.0, "TITLE_CARD", "CHAPTER 05",
        "JAZZ SWING & TRIPLETS",
        "Throw Out the Square Grid. Enter the Ride Cymbal.",
        "ride",
        audio_segs=[AudioSegment(211.2, 217.6, "jazz_ride_intro", gain=0.72, crash_on_start=True)],
        extra={"pulse_bpm": 136.0, "badges": ["12-STEP TRIPLETS", "RIDE CYMBAL", "COMPING"]},
    ),
    SlideSpec(
        "s19_triplet_grid", 218.0, 232.0, "CONCEPT_GRID", "05 • TRIPLET UNIVERSE",
        "12-STEP TRIPLET GRID: 'DING • DING-A • DING'",
        "Each beat divides into 3 triplets instead of 4 sixteenths",
        "ride",
        audio_segs=[AudioSegment(218.0, 232.0, "jazz_ride_intro")],
        extra={"mode": "triplet_12"},
    ),
    SlideSpec(
        "s20_jazz_split", 232.0, 250.0, "SPLIT_DAW_KIT", "05 • JAZZ SWING",
        "FULL JAZZ KIT IN TRIPLET TIME",
        "Ride drives the groove, hat foot snaps 2 & 4, kick whispers, snare converses",
        "ride",
        audio_segs=[AudioSegment(232.0, 250.0, "jazz_swing")],
        extra={"pattern_id": "jazz_swing"},
    ),
    SlideSpec(
        "s21_evolution", 250.0, 262.0, "EVOLUTION_MAP", "THE BIG PICTURE",
        "HOW EVERY GENRE BORROWS RHYTHM DNA",
        "From Jazz triplets to Rock backbeats to Funk ghosts to Hip-Hop & Trap",
        "ride",
        audio_segs=[
            AudioSegment(250.0, 252.4, "jazz_swing", gain=0.92),
            AudioSegment(252.4, 254.8, "rock_money", gain=0.92),
            AudioSegment(254.8, 257.2, "funk_pocket", gain=0.92),
            AudioSegment(257.2, 259.6, "boom_bap", gain=0.92),
            AudioSegment(259.6, 262.0, "trap_halftime", gain=0.92),
        ],
        extra={
            "eras": [
                ("JAZZ", "1940s+", "ride", "Triplet Ride & 2/4 Hat", 250.0, 252.4),
                ("ROCK", "1960s+", "kick", "Heavy 2 & 4 Backbeat", 252.4, 254.8),
                ("FUNK", "1970s+", "snare", "16th Pocket & Ghosts", 254.8, 257.2),
                ("BOOM BAP", "1990s+", "boom", "90 BPM + MPC Swing", 257.2, 259.6),
                ("TRAP", "2010s+", "808", "Half-Time + 808 + Rolls", 259.6, 262.0),
            ]
        },
    ),
    SlideSpec(
        "s22_outro", 262.0, 270.0, "TITLE_CARD", "MASTERCLASS COMPLETE",
        "MASTER THE GRID. BREAK THE RULES.",
        "Kick anchors  •  Snare speaks  •  Hats bend time",
        "op_hat",
        audio_segs=[AudioSegment(262.0, 269.2, "funk_pocket", gain=0.75, crash_on_start=True)],
        extra={"pulse_bpm": 98.0, "badges": ["ROCK", "DISCO", "FUNK", "BOOM BAP", "TRAP", "JAZZ"]},
    ),
]

CAPTIONS: List[CaptionCue] = [
    CaptionCue(0.30, 3.55, "Every iconic beat starts inside one simple grid.", "kick", [1, 6]),
    CaptionCue(3.85, 7.60, "Let's decode the patterns behind Rock, Hip-Hop, and Jazz.", "snare", [5, 6, 8]),

    CaptionCue(8.20, 11.75, "One bar of music splits into sixteen equal steps.", "ch_hat", [6, 7, 8]),
    CaptionCue(12.10, 15.75, "Every two steps gives you steady eighth notes.", "ch_hat", [6, 7]),
    CaptionCue(16.10, 19.70, "Fill all sixteen steps for fast driving momentum.", "ch_hat", [2, 3, 6]),

    CaptionCue(20.30, 24.65, "First, meet the core trio. The kick anchors the low end.", "kick", [6, 7, 9, 10]),
    CaptionCue(25.10, 29.65, "Next, the snare cracks hard on beats two and four.", "snare", [2, 3, 7, 9]),
    CaptionCue(30.10, 35.40, "Finally, the hi-hat glues everything together with steady motion.", "ch_hat", [2, 3, 8, 9]),

    CaptionCue(36.40, 42.30, "Chapter one: the classic rock and disco foundations.", "kick", [3, 4, 6]),

    CaptionCue(43.30, 48.00, "This is the Money Beat—heard in thousands of hit songs.", "kick", [3, 4]),
    CaptionCue(48.40, 53.60, "Kick on one and three. Snare locking two and four.", "snare", [0, 5, 8, 10]),
    CaptionCue(54.00, 60.20, "Add one pickup kick before beat four for instant lift.", "kick", [2, 3, 9]),

    CaptionCue(61.30, 66.40, "Move the kick to every beat for four-on-the-floor.", "kick", [3, 5, 7]),
    CaptionCue(66.80, 72.30, "Open the hi-hat between beats to make people dance.", "op_hat", [0, 2, 8]),

    CaptionCue(73.30, 78.60, "Inside the step sequencer, moving one kick changes everything.", "kick", [2, 3, 6]),
    CaptionCue(79.00, 84.30, "Pull the kick off the beat to create anticipation.", "kick", [0, 2, 8]),

    CaptionCue(85.40, 91.20, "Chapter two: how funk turns quiet hits into magic.", "snare", [3, 5, 6, 8]),

    CaptionCue(92.30, 97.60, "Funk puts a heavy kick right on beat one.", "kick", [0, 4, 8]),
    CaptionCue(98.00, 103.50, "Then look below: tiny low-velocity snare ghost notes.", "ghost", [5, 6, 7]),
    CaptionCue(103.90, 109.20, "You barely notice them—until you mute them.", "ghost", [6]),

    CaptionCue(110.30, 115.60, "On real drums, your left hand whispers between backbeats.", "ghost", [6, 8]),
    CaptionCue(116.00, 121.40, "That contrast between soft and loud creates the pocket.", "snare", [1, 3, 5, 8]),

    CaptionCue(122.40, 128.20, "Chapter three: hip-hop slows the tempo and adds swing.", "snare", [2, 8]),

    CaptionCue(129.30, 135.80, "First, listen to a straight quantized hip-hop beat. Robotic.", "ch_hat", [4, 5, 8]),
    CaptionCue(136.40, 144.20, "Now nudge the in-between steps late. Instant head-nod swing.", "snare", [1, 4, 6, 7, 8]),

    CaptionCue(145.30, 150.60, "Classic ninety's boom bap lives right around ninety BPM.", "kick", [2, 3, 7, 8]),
    CaptionCue(151.00, 156.20, "Push the FL swing slider past sixty percent.", "snare", [2, 3, 4, 6, 7]),
    CaptionCue(156.60, 160.60, "Delayed kick pickups make the whole track breathe.", "kick", [0, 1, 2, 7]),

    CaptionCue(161.30, 165.80, "Live hip-hop drummers imitate that sampled swing by hand.", "snare", [5, 6]),
    CaptionCue(166.20, 170.50, "Dry drums, tight hats, and unhurried behind-the-beat timing.", "kick", [0, 2, 6]),

    CaptionCue(171.40, 177.20, "Chapter four: how trap creates massive space at high speed.", "808", [3, 5, 6]),

    CaptionCue(178.30, 183.60, "Trap runs at one-forty BPM, yet feels half as fast.", "808", [0, 3, 4, 7]),
    CaptionCue(184.00, 189.60, "Why? The clap only hits once per bar—on beat three.", "clap", [2, 5, 9, 10]),
    CaptionCue(190.00, 195.40, "That empty space lets booming eight-oh-eights and hat rolls shine.", "808", [5, 8, 9]),

    CaptionCue(196.30, 201.80, "Zoom into the piano roll to build signature trap rolls.", "ch_hat", [3, 4, 8, 9]),
    CaptionCue(202.30, 210.20, "Mix steady eighths with thirty-second bursts and descending pitch steps.", "ch_hat", [4, 5, 7, 8, 9]),

    CaptionCue(211.40, 217.20, "Chapter five: jazz flips every rock habit upside down.", "ride", [2, 3, 7, 8]),

    CaptionCue(218.30, 224.20, "Instead of dividing beats by four, jazz divides by three.", "ride", [4, 6, 9]),
    CaptionCue(224.70, 231.20, "Listen to that bouncing triplet ride: ding, ding-a, ding.", "ride", [4, 5, 6, 7, 8]),

    CaptionCue(232.30, 237.80, "Now watch the whole jazz kit lock into triplet time.", "ride", [4, 5, 8, 9]),
    CaptionCue(238.20, 243.60, "The ride leads, while the hi-hat pedal snaps two and four.", "pedal_hat", [1, 6, 7, 9, 11]),
    CaptionCue(244.00, 249.40, "Kick stays whisper quiet, leaving space for playful snare comping.", "snare", [2, 3, 8, 9]),

    CaptionCue(250.30, 255.60, "Every era borrows DNA from the rhythm before it.", "ride", [3, 6]),
    CaptionCue(256.00, 261.40, "Triplets, backbeats, ghost notes, and swing all speak one language.", "snare", [0, 1, 2, 3, 5, 8, 9]),

    CaptionCue(262.40, 269.00, "Learn these five drum blueprints—and every groove makes sense.", "op_hat", [2, 3, 4]),
]


# ==============================================================================
# 3. UTILITY & FONT CACHING
# ==============================================================================
def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else (hi if v > hi else v)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def ease_in_out_cubic(x: float) -> float:
    x = clamp(x)
    return 4.0 * x * x * x if x < 0.5 else 1.0 - ((-2.0 * x + 2.0) ** 3) / 2.0


def ease_out_back(x: float) -> float:
    x = clamp(x)
    c1 = 1.70158
    c3 = c1 + 1.0
    return 1.0 + c3 * ((x - 1.0) ** 3) + c1 * ((x - 1.0) ** 2)


def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def find_font_path(bold: bool = True) -> Optional[str]:
    c_bold = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/System/Library/Fonts/SFNSDisplayBold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ]
    c_reg = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/SFNSDisplay.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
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


def get_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    size = max(8, int(size))
    key = (bold, size)
    if key not in _FONT_CACHE:
        path = FONT_BOLD_PATH if bold else FONT_REG_PATH
        _FONT_CACHE[key] = ImageFont.truetype(path, size) if path else ImageFont.load_default()
    return _FONT_CACHE[key]


def cached_bbox(draw: ImageDraw.ImageDraw, txt: str, font: ImageFont.FreeTypeFont) -> Tuple[int, int, int, int]:
    key = (id(font), txt)
    if key not in _BBOX_CACHE:
        _BBOX_CACHE[key] = draw.textbbox((0, 0), txt, font=font)
    return _BBOX_CACHE[key]


def text_size(draw: ImageDraw.ImageDraw, txt: str, font: ImageFont.FreeTypeFont) -> Tuple[int, int]:
    b = cached_bbox(draw, txt, font)
    return b[2] - b[0], b[3] - b[1]


def draw_centered_text(draw: ImageDraw.ImageDraw, cx: float, cy: float, txt: str,
                       font: ImageFont.FreeTypeFont, fill: Tuple[int, ...]) -> None:
    b = cached_bbox(draw, txt, font)
    w, h = b[2] - b[0], b[3] - b[1]
    draw.text((cx - w / 2.0 - b[0], cy - h / 2.0 - b[1]), txt, font=font, fill=fill)


# ==============================================================================
# 4. DSP DRUM SYNTHESIZER, SWING SCHEDULER & RESILIENT TTS
# ==============================================================================
@dataclass
class DrumHitEvent:
    t: float
    inst: str
    vel: float
    step: int
    sub_idx: int
    pitch: int


class AudioTracker:
    def __init__(self, total_frames: int, fps: int):
        self.events: List[DrumHitEvent] = []
        self.events_by_inst: Dict[str, List[DrumHitEvent]] = {}
        self.total_frames = total_frames
        self.fps = fps
        self.energy = np.zeros(total_frames, dtype=np.float32)

    def register(self, ev: DrumHitEvent):
        self.events.append(ev)
        self.events_by_inst.setdefault(ev.inst, []).append(ev)

    def finalize_lookup(self):
        for lst in self.events_by_inst.values():
            lst.sort(key=lambda e: e.t)

    def last_hit(self, inst: str, t: float, max_age: float = 0.50) -> Optional[DrumHitEvent]:
        lst = self.events_by_inst.get(inst)
        if not lst:
            return None
        # Binary search
        lo, hi = 0, len(lst) - 1
        res = None
        while lo <= hi:
            mid = (lo + hi) // 2
            if lst[mid].t <= t:
                res = lst[mid]
                lo = mid + 1
            else:
                hi = mid - 1
        if res is not None and (t - res.t) <= max_age:
            return res
        return None


def _add_stereo(mix_l: np.ndarray, mix_r: np.ndarray, sig: np.ndarray, t0: float, pan: float = 0.0, gain: float = 1.0):
    i0 = int(round(t0 * SR))
    if i0 >= len(mix_l):
        return
    if i0 < 0:
        sig = sig[-i0:]
        i0 = 0
    take = min(len(sig), len(mix_l) - i0)
    if take <= 0:
        return
    gl = math.cos((pan + 1.0) * math.pi / 4.0) * gain
    gr = math.sin((pan + 1.0) * math.pi / 4.0) * gain
    mix_l[i0:i0 + take] += sig[:take] * gl
    mix_r[i0:i0 + take] += sig[:take] * gr


def synth_kick(style: str = "rock", vel: float = 1.0) -> np.ndarray:
    dur = 0.42 if style == "jazz" else (0.38 if style == "boom_bap" else 0.34)
    n = int(dur * SR)
    t = np.linspace(0, dur, n, endpoint=False)
    if style == "jazz":
        # Feathered warm acoustic jazz bass drum
        f = 58.0 + 70.0 * np.exp(-t * 48.0)
        body = np.sin(2.0 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 9.5)
        sig = body * 0.65
    elif style == "boom_bap":
        f = 50.0 + 135.0 * np.exp(-t * 42.0)
        body = np.tanh(1.5 * np.sin(2.0 * np.pi * np.cumsum(f) / SR)) * np.exp(-t * 10.5)
        rng = np.random.default_rng(101)
        thud = np.convolve(rng.normal(0, 1, n), np.ones(18) / 18.0, mode="same") * np.exp(-t * 90.0)
        sig = body * 0.85 + thud * 0.14
    elif style == "disco":
        f = 54.0 + 155.0 * np.exp(-t * 58.0)
        body = np.sin(2.0 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 12.5)
        click = np.sin(2.0 * np.pi * 1900.0 * t) * np.exp(-t * 280.0) * 0.22
        sig = np.tanh((body + click) * 1.25) * 0.88
    else:
        # Tight rock / funk / trap punch kick
        f = 48.0 + 175.0 * np.exp(-t * 55.0)
        body = np.sin(2.0 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 11.5)
        rng = np.random.default_rng(7)
        beater = np.convolve(rng.normal(0, 1, n), np.ones(7) / 7.0, mode="same") * np.exp(-t * 220.0)
        click = np.sin(2.0 * np.pi * 2400.0 * t) * np.exp(-t * 320.0) * 0.28
        sig = np.tanh((body * 0.92 + beater * 0.25 + click) * 1.35) * 0.90
    atk = min(int(0.002 * SR), n)
    sig[:atk] *= np.linspace(0.0, 1.0, atk)
    return (sig * vel * 0.62).astype(np.float32)


def synth_808(midi_pitch: int = 36, max_dur: float = 0.85, vel: float = 1.0) -> np.ndarray:
    dur = max(0.14, min(0.95, max_dur))
    n = int(dur * SR)
    t = np.linspace(0, dur, n, endpoint=False)
    f0 = midi_to_hz(midi_pitch if midi_pitch > 0 else 36)
    f = f0 + 95.0 * np.exp(-t * 68.0)
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    sub = np.sin(phase)
    # Warm 2nd + 3rd harmonics so laptop speakers hear 808 clearly
    harm = 0.22 * np.sin(2.0 * phase) + 0.09 * np.sin(3.0 * phase)
    env = np.exp(-t * 2.6)
    fade = min(int(0.025 * SR), n // 2)
    if fade > 1:
        env[-fade:] *= np.linspace(1.0, 0.0, fade)
    atk = min(int(0.003 * SR), n)
    env[:atk] *= np.linspace(0.0, 1.0, atk)
    sig = np.tanh((sub + harm) * 1.35) * env
    return (sig * vel * 0.56).astype(np.float32)


def synth_snare(style: str = "rock", vel: float = 1.0, seed: int = 12, is_ghost: bool = False) -> np.ndarray:
    dur = 0.14 if is_ghost else (0.28 if style in ("boom_bap", "funk") else 0.34)
    n = int(dur * SR)
    t = np.linspace(0, dur, n, endpoint=False)
    f_body = 185.0 + 135.0 * np.exp(-t * 65.0)
    tone = (0.65 * np.sin(2.0 * np.pi * np.cumsum(f_body) / SR) +
            0.35 * np.sin(2.0 * np.pi * 328.0 * t)) * np.exp(-t * (26.0 if is_ghost else 17.5))

    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 1, n)
    # Simple 1-pole high-pass filter for crisp snare wires
    hp = np.zeros_like(noise)
    alpha = 0.86 if style != "boom_bap" else 0.78
    for i in range(1, n):
        hp[i] = alpha * (hp[i - 1] + noise[i] - noise[i - 1])
    wire_decay = 32.0 if is_ghost else (16.0 if style in ("funk", "boom_bap") else 11.5)
    wires = hp * np.exp(-t * wire_decay)

    mix = tone * (0.35 if is_ghost else 0.55) + wires * (0.42 if is_ghost else 0.72)
    sig = np.tanh(mix * (1.0 if is_ghost else 1.35))
    atk = min(int(0.002 * SR), n)
    sig[:atk] *= np.linspace(0.0, 1.0, atk)
    fade = min(int(0.02 * SR), n // 3)
    if fade > 1:
        sig[-fade:] *= np.linspace(1.0, 0.0, fade)
    return (sig * vel * (0.48 if is_ghost else 0.54)).astype(np.float32)


def synth_clap(vel: float = 1.0, seed: int = 44) -> np.ndarray:
    dur = 0.28
    n = int(dur * SR)
    t = np.linspace(0, dur, n, endpoint=False)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 1, n)
    # Bandpass approximation (HP then smooth LP)
    hp = np.zeros_like(noise)
    for i in range(1, n):
        hp[i] = 0.84 * (hp[i - 1] + noise[i] - noise[i - 1])
    bp = np.convolve(hp, np.ones(4) / 4.0, mode="same")

    env = np.zeros_like(t)
    for ms in (0.0, 0.009, 0.018, 0.029):
        idx = int(ms * SR)
        if idx < n:
            m_len = n - idx
            tt = np.linspace(0, m_len / SR, m_len, endpoint=False)
            env[idx:] += np.exp(-tt * (95.0 if ms < 0.025 else 15.5)) * (0.75 if ms < 0.025 else 1.0)
    sig = np.tanh(bp * env * 1.4)
    return (sig * vel * 0.50).astype(np.float32)


def synth_hihat(open_hat: bool = False, pedal: bool = False, style: str = "rock",
                vel: float = 1.0, max_dur: float = 0.45, seed: int = 99) -> np.ndarray:
    if pedal:
        dur = 0.075
    elif open_hat:
        dur = max(0.06, min(0.45, max_dur))
    else:
        dur = 0.055 if style in ("funk", "trap") else 0.070

    n = int(dur * SR)
    t = np.linspace(0, dur, n, endpoint=False)
    # 6 TR-808 / metallic inharmonic partials
    freqs = [296.0, 418.0, 588.0, 812.0, 1084.0, 1495.0]
    metal = np.zeros_like(t)
    for f in freqs:
        metal += np.sign(np.sin(2.0 * np.pi * f * t))
    metal /= len(freqs)

    rng = np.random.default_rng(seed)
    air = rng.normal(0, 1, n)
    raw = metal * 0.48 + air * 0.52
    hp = np.zeros_like(raw)
    for i in range(1, n):
        hp[i] = 0.90 * (hp[i - 1] + raw[i] - raw[i - 1])

    if pedal:
        # Extra woody pedal chick mid-thump
        chick = np.sin(2.0 * np.pi * 420.0 * t) * np.exp(-t * 95.0) * 0.35
        env = np.exp(-t * 58.0)
        sig = hp * env * 0.72 + chick
    elif open_hat:
        env = np.exp(-t * 5.2)
        fade = min(int(0.015 * SR), n // 2)
        if fade > 1:
            env[-fade:] *= np.linspace(1.0, 0.0, fade)
        sig = hp * env * 0.72
    else:
        decay = 72.0 if style in ("trap", "funk") else 55.0
        env = np.exp(-t * decay)
        sig = hp * env * 0.68

    atk = min(int(0.0015 * SR), n)
    sig[:atk] *= np.linspace(0.0, 1.0, atk)
    return (sig * vel * 0.38).astype(np.float32)


def synth_ride(vel: float = 1.0, pitch_shift: float = 1.0, seed: int = 33) -> np.ndarray:
    dur = 0.85
    n = int(dur * SR)
    t = np.linspace(0, dur, n, endpoint=False)
    # Metallic ride partials + crisp bell ping
    partials = [485.0, 742.0, 1118.0, 1590.0, 2240.0, 2890.0, 3640.0, 4620.0]
    metal = np.zeros_like(t)
    for idx, f in enumerate(partials):
        amp_p = 1.0 / (1.0 + 0.25 * idx)
        metal += amp_p * np.sin(2.0 * np.pi * (f * pitch_shift) * t)
    metal /= 3.2

    bell_ping = np.sin(2.0 * np.pi * 2680.0 * pitch_shift * t) * np.exp(-t * 28.0) * 0.36
    rng = np.random.default_rng(seed)
    wash = rng.normal(0, 1, n)
    hp = np.zeros_like(wash)
    for i in range(1, n):
        hp[i] = 0.88 * (hp[i - 1] + wash[i] - wash[i - 1])

    env_wash = np.exp(-t * 4.2)
    env_metal = np.exp(-t * 5.4)
    sig = metal * env_metal * 0.45 + hp * env_wash * 0.35 + bell_ping
    atk = min(int(0.002 * SR), n)
    sig[:atk] *= np.linspace(0.0, 1.0, atk)
    fade = int(0.08 * SR)
    sig[-fade:] *= np.linspace(1.0, 0.0, fade)
    return (sig * vel * 0.36).astype(np.float32)


def synth_crash(vel: float = 0.78, seed: int = 55) -> np.ndarray:
    dur = 1.45
    n = int(dur * SR)
    t = np.linspace(0, dur, n, endpoint=False)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 1, n)
    hp = np.zeros_like(noise)
    for i in range(1, n):
        hp[i] = 0.85 * (hp[i - 1] + noise[i] - noise[i - 1])
    shimmer = (
        0.35 * np.sin(2.0 * np.pi * 620.0 * t) +
        0.28 * np.sin(2.0 * np.pi * 1190.0 * t) +
        0.22 * np.sin(2.0 * np.pi * 2310.0 * t)
    )
    env = np.exp(-t * 2.5)
    sig = (hp * 0.72 + shimmer * 0.25) * env
    atk = min(int(0.005 * SR), n)
    sig[:atk] *= np.linspace(0.0, 1.0, atk)
    fade = int(0.12 * SR)
    sig[-fade:] *= np.linspace(1.0, 0.0, fade)
    return (sig * vel * 0.30).astype(np.float32)


def synth_transition_whoosh(dur: float = 0.32, amp: float = 0.07) -> np.ndarray:
    n = int(dur * SR)
    t = np.linspace(0, dur, n, endpoint=False)
    rng = np.random.default_rng(19)
    smooth = np.convolve(rng.normal(0, 1, n), np.ones(22) / 22.0, mode="same")
    env = np.sin(np.pi * t / dur) ** 1.8
    return (smooth * env * amp).astype(np.float32)


def step_offset_in_bar(step: float, steps_per_bar: int, swing_ratio: float) -> float:
    """Converts a nominal step index (0..15 or 0..11) to actual swung step position."""
    if steps_per_bar != 16 or abs(swing_ratio - 0.50) < 1e-4:
        return float(step)
    pair_idx = int(math.floor(step / 2.0))
    rem = step - 2.0 * pair_idx
    if rem < 1.0:
        # Interpolate inside [0, 1] -> [0, 2 * swing_ratio]
        return 2.0 * pair_idx + rem * (2.0 * swing_ratio)
    else:
        return 2.0 * pair_idx + (2.0 * swing_ratio) + (rem - 1.0) * (2.0 * (1.0 - swing_ratio))


def generate_single_tts(text: str, out_wav: str, tmpdir: str, idx: int, edge_state: Optional[List[bool]] = None) -> bool:
    """Tries Edge-TTS -> macOS 'say' -> espeak-ng/espeak (with offline circuit breaker)."""
    allow_edge = True if edge_state is None else edge_state[0]
    if allow_edge:
        try:
            mp3_path = os.path.join(tmpdir, f"tts_{idx}.mp3")
            ok_edge = False
            try:
                import edge_tts

                async def _gen():
                    comm = edge_tts.Communicate(text, "en-US-AndrewNeural", rate="+5%")
                    await comm.save(mp3_path)

                asyncio.run(_gen())
                ok_edge = os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 300
            except Exception:
                if shutil.which("edge-tts"):
                    subprocess.run(
                        ["edge-tts", "--voice", "en-US-AndrewNeural", "--rate=+5%",
                         "--text", text, "--write-media", mp3_path],
                        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10,
                    )
                    ok_edge = os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 300

            if ok_edge:
                subprocess.run(
                    ["ffmpeg", "-y", "-i", mp3_path, "-ac", "1", "-ar", str(SR), out_wav],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                if os.path.exists(out_wav) and os.path.getsize(out_wav) > 1000:
                    return True
            elif edge_state is not None:
                edge_state[0] = False
        except Exception:
            if edge_state is not None:
                edge_state[0] = False

    if shutil.which("say"):
        try:
            aiff_path = os.path.join(tmpdir, f"tts_{idx}.aiff")
            subprocess.run(["say", "-r", "190", "-o", aiff_path, text], check=True, timeout=10)
            subprocess.run(
                ["ffmpeg", "-y", "-i", aiff_path, "-ac", "1", "-ar", str(SR), out_wav],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            if os.path.exists(out_wav) and os.path.getsize(out_wav) > 1000:
                return True
        except Exception:
            pass

    espeak = shutil.which("espeak-ng") or shutil.which("espeak")
    if espeak:
        try:
            subprocess.run([espeak, "-s", "164", "-w", out_wav, text], check=True, timeout=10)
            if os.path.exists(out_wav) and os.path.getsize(out_wav) > 1000:
                return True
        except Exception:
            pass
    return False


def try_generate_tts_clips(captions: List[CaptionCue], tmpdir: str) -> Dict[int, np.ndarray]:
    clips: Dict[int, np.ndarray] = {}
    edge_state = [True]
    print(f"[TTS] Synthesizing {len(captions)} voiceover cues (Edge-TTS / macOS 'say' / espeak)...")
    for idx, cue in enumerate(captions):
        wav_path = os.path.join(tmpdir, f"tts_{idx}.wav")
        if generate_single_tts(cue.text, wav_path, tmpdir, idx, edge_state):
            try:
                with wave.open(wav_path, "rb") as wf:
                    raw = wf.readframes(wf.getnframes())
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                slot = max(1.0, (cue.t1 - cue.t0) - 0.15)
                cur_dur = len(arr) / float(SR)
                if cur_dur > slot and cur_dur > 0.1:
                    factor = min(1.40, cur_dur / slot)
                    fit_path = os.path.join(tmpdir, f"tts_{idx}_fit.wav")
                    subprocess.run(
                        ["ffmpeg", "-y", "-i", wav_path, "-af", f"atempo={factor:.3f}", fit_path],
                        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                    with wave.open(fit_path, "rb") as wf:
                        raw = wf.readframes(wf.getnframes())
                    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if len(arr) > 400:
                    clips[idx] = arr
            except Exception:
                continue
    print(f"[TTS] Ready: {len(clips)}/{len(captions)} voice cues active.")
    return clips


def build_full_audio(tmpdir: str, total_frames: int, fps: int, use_tts: bool = True) -> Tuple[str, AudioTracker]:
    n_total = int((DURATION + 0.5) * SR)
    mix_l = np.zeros(n_total, dtype=np.float32)
    mix_r = np.zeros(n_total, dtype=np.float32)
    tracker = AudioTracker(total_frames, fps)

    # 1. Schedule all drum hits from SlideSpecs -> AudioSegments
    raw_hits: List[Tuple[DrumHitEvent, str, float]] = []  # (event, kit_style, gain)
    pan_map = {
        "kick": 0.0, "808": 0.0, "snare": -0.08, "ghost": -0.10, "clap": 0.05,
        "ch_hat": -0.38, "op_hat": -0.38, "pedal_hat": -0.38,
        "ride": 0.42, "crash": -0.32, "tom": 0.18,
    }

    for slide in SLIDES:
        if slide.t0 > 0.5 and slide.template == "TITLE_CARD":
            _add_stereo(mix_l, mix_r, synth_transition_whoosh(), slide.t0 - 0.05, pan=0.0, gain=0.8)

        for seg in slide.audio_segs:
            pat = PATTERNS[seg.pattern_id]
            bar_dur = (60.0 / pat.bpm) * 4.0
            step_dur = bar_dur / float(pat.steps_per_bar)
            if seg.crash_on_start:
                ev_c = DrumHitEvent(seg.t0, "crash", 0.78 * seg.gain, 0, 0, 0)
                raw_hits.append((ev_c, pat.kit_style, seg.gain))

            bar_idx = 0
            while True:
                bar_t0 = seg.t0 + bar_idx * bar_dur
                if bar_t0 >= seg.t1 - 0.06:
                    break
                for trk in pat.tracks:
                    if seg.active_tracks is not None and trk.inst not in seg.active_tracks:
                        continue
                    hits_to_play = trk.hits
                    if trk.inst == "kick" and pat.alt_kick_bar2 is not None and (bar_idx % 2 == 1):
                        hits_to_play = pat.alt_kick_bar2

                    for h in hits_to_play:
                        for sub_i in range(h.sub):
                            nom_step = h.step + (sub_i / float(h.sub))
                            actual_step = step_offset_in_bar(nom_step, pat.steps_per_bar, pat.swing_ratio)
                            t_hit = bar_t0 + actual_step * step_dur
                            if t_hit >= seg.t1 - 0.03:
                                continue
                            sub_vel = h.vel * (1.0 if sub_i == 0 else (0.72 + 0.08 * (sub_i % 2)))
                            ev = DrumHitEvent(t_hit, trk.inst, sub_vel, h.step, sub_i, h.pitch)
                            raw_hits.append((ev, pat.kit_style, seg.gain))
                bar_idx += 1

    raw_hits.sort(key=lambda x: x[0].t)

    # Pre-index close events for Open Hat choke and 808 Cut-Itself
    hat_chokes = sorted(ev.t for ev, _, _ in raw_hits if ev.inst in ("ch_hat", "pedal_hat"))
    sub_times = sorted(ev.t for ev, _, _ in raw_hits if ev.inst == "808")

    def next_time_after(times: List[float], t_val: float, default_dur: float) -> float:
        lo, hi = 0, len(times) - 1
        ans = None
        while lo <= hi:
            mid = (lo + hi) // 2
            if times[mid] > t_val + 0.01:
                ans = times[mid]
                hi = mid - 1
            else:
                lo = mid + 1
        return (ans - t_val + 0.015) if ans is not None else default_dur

    # Synthesize & mix every hit
    for idx, (ev, kit_style, seg_gain) in enumerate(raw_hits):
        tracker.register(ev)
        if ev.inst == "kick":
            sig = synth_kick(kit_style, ev.vel)
        elif ev.inst == "808":
            max_d = next_time_after(sub_times, ev.t, 0.85)
            sig = synth_808(ev.pitch, max_dur=max_d, vel=ev.vel)
        elif ev.inst == "snare":
            sig = synth_snare(kit_style, ev.vel, seed=100 + idx, is_ghost=False)
        elif ev.inst == "ghost":
            sig = synth_snare(kit_style, ev.vel, seed=500 + idx, is_ghost=True)
        elif ev.inst == "clap":
            sig = synth_clap(ev.vel, seed=900 + idx)
        elif ev.inst == "ch_hat":
            sig = synth_hihat(open_hat=False, pedal=False, style=kit_style, vel=ev.vel, seed=1200 + idx)
        elif ev.inst == "op_hat":
            max_d = next_time_after(hat_chokes, ev.t, 0.42)
            sig = synth_hihat(open_hat=True, pedal=False, style=kit_style, vel=ev.vel, max_dur=max_d, seed=1600 + idx)
        elif ev.inst == "pedal_hat":
            sig = synth_hihat(open_hat=False, pedal=True, style=kit_style, vel=ev.vel, seed=2000 + idx)
        elif ev.inst == "ride":
            p_sh = 1.0 + 0.02 * ((idx % 3) - 1)
            sig = synth_ride(ev.vel, pitch_shift=p_sh, seed=2400 + idx)
        elif ev.inst == "crash":
            sig = synth_crash(ev.vel, seed=2800 + idx)
        else:
            continue

        _add_stereo(mix_l, mix_r, sig, ev.t, pan=pan_map.get(ev.inst, 0.0), gain=seg_gain)

    tracker.finalize_lookup()

    # Subtle studio room ambience (stereo cross-delay early reflections)
    wet_l = np.zeros_like(mix_l)
    wet_r = np.zeros_like(mix_r)
    for ms, g in [(19, 0.11), (34, 0.08), (58, 0.05)]:
        d = int(ms * SR / 1000)
        wet_l[d:] += mix_r[:-d] * g
        wet_r[d:] += mix_l[:-d] * g
    mix_l += wet_l
    mix_r += wet_r

    # Voiceover TTS mixing + gentle ducking
    tts_clips = try_generate_tts_clips(CAPTIONS, tmpdir) if use_tts else {}
    if tts_clips:
        duck = np.ones(n_total, dtype=np.float32)
        for idx, arr in tts_clips.items():
            i0 = int(CAPTIONS[idx].t0 * SR)
            i1 = min(n_total, i0 + len(arr))
            if i1 > i0:
                duck[i0:i1] = 0.44
        k = int(0.08 * SR)
        duck = np.convolve(duck, np.ones(k, dtype=np.float32) / k, mode="same")
        mix_l *= duck
        mix_r *= duck
        for idx, arr in tts_clips.items():
            _add_stereo(mix_l, mix_r, arr * 0.96, CAPTIONS[idx].t0, pan=0.0)

    # Frame energy envelope for subtle UI meters
    hop = max(1, SR // fps)
    n_use = min(len(mix_l), total_frames * hop)
    mono_abs = 0.5 * (np.abs(mix_l[:n_use]) + np.abs(mix_r[:n_use]))
    for fi in range(total_frames):
        s0 = fi * hop
        s1 = min(n_use, s0 + hop)
        if s1 > s0:
            rms = float(np.sqrt(np.mean(mono_abs[s0:s1] ** 2)))
            tracker.energy[fi] = clamp(rms * 3.8, 0.04, 1.0)

    # Clean drum-bus soft limiter
    mix_l = np.tanh(mix_l * 0.95) * 0.94
    mix_r = np.tanh(mix_r * 0.95) * 0.94
    pcm = np.clip(np.stack([mix_l, mix_r], axis=1) * 32767.0, -32767, 32767).astype(np.int16)

    wav_out = os.path.join(tmpdir, "master_drums.wav")
    with wave.open(wav_out, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return wav_out, tracker


# ==============================================================================
# 5. PRE-RENDERED SUPERSAMPLED STUDIO & DRUM KIT SPRITES
# ==============================================================================
def make_studio_canvas() -> Image.Image:
    y, x = np.ogrid[:H, :W]
    cx, cy = W * 0.5, H * 0.42
    dist = np.clip(np.sqrt(((x - cx) / (W * 0.62)) ** 2 + ((y - cy) / (H * 0.62)) ** 2), 0.0, 1.3)
    bg = np.zeros((H, W, 3), dtype=np.uint8)
    for c in range(3):
        bg[..., c] = np.clip(BG_TOP[c] + (BG_EDGE[c] - BG_TOP[c]) * (dist ** 1.45), 0, 255).astype(np.uint8)
    # Subtle studio alignment dot grid
    bg[::40, ::40] = np.array([218, 226, 238], dtype=np.uint8)
    return Image.fromarray(bg, "RGB")


def make_drum_sprite(radius: int, head_rgb: Tuple[int, int, int],
                     rim_rgb: Tuple[int, int, int], lugs: int = 8,
                     snare_badge: bool = False) -> Image.Image:
    S = 2
    pad = 16
    sz = (radius * 2 + pad * 2) * S
    im = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    cx = cy = sz / 2.0
    r = radius * S

    # Soft drop shadow
    sh = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    ds = ImageDraw.Draw(sh)
    ds.ellipse([cx - r - 4, cy - r + 10, cx + r + 4, cy + r + 18], fill=(10, 14, 24, 95))
    im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(radius=8)))

    d = ImageDraw.Draw(im)
    # Outer wood/chrome shell rim
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=rim_rgb + (255,), outline=CHROME_DARK + (255,), width=4)
    # Inner chrome hoop
    r_hoop = r * 0.90
    d.ellipse([cx - r_hoop, cy - r_hoop, cx + r_hoop, cy + r_hoop],
              fill=CHROME + (255,), outline=(255, 255, 255, 210), width=2)
    # Batter drumhead
    r_head = r * 0.83
    d.ellipse([cx - r_head, cy - r_head, cx + r_head, cy + r_head],
              fill=head_rgb + (255,), outline=(180, 190, 205, 255), width=2)
    # Subtle center studio badge / snare texture
    r_dot = r * 0.22
    d.ellipse([cx - r_dot, cy - r_dot, cx + r_dot, cy + r_dot],
              outline=(210, 218, 230, 160), width=2)
    if snare_badge:
        # Subtle snare wire lines across center
        for dy in (-10, 0, 10):
            d.line([(cx - r_head * 0.55, cy + dy), (cx + r_head * 0.55, cy + dy)],
                   fill=(190, 198, 212, 95), width=2)

    # Tension lugs around rim
    for k in range(lugs):
        ang = k * (2.0 * math.pi / lugs)
        lx = cx + (r * 0.95) * math.cos(ang)
        ly = cy + (r * 0.95) * math.sin(ang)
        d.ellipse([lx - 6, ly - 6, lx + 6, ly + 6], fill=CHROME + (255,), outline=(90, 100, 118, 255), width=2)

    target = radius * 2 + pad * 2
    return im.resize((target, target), Image.Resampling.LANCZOS)


def make_cymbal_sprite(radius: int, bell_ratio: float = 0.22, bronze: Tuple[int, int, int] = CYMBAL_GOLD) -> Image.Image:
    S = 2
    pad = 16
    sz = (radius * 2 + pad * 2) * S
    im = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    cx = cy = sz / 2.0
    r = radius * S

    sh = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    ds = ImageDraw.Draw(sh)
    ds.ellipse([cx - r, cy - r + 10, cx + r, cy + r + 16], fill=(10, 14, 24, 85))
    im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(radius=8)))

    d = ImageDraw.Draw(im)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=bronze + (250,), outline=CYMBAL_EDGE + (255,), width=4)
    # Tonal lathing grooves
    for frac in (0.86, 0.72, 0.58, 0.44):
        rg = r * frac
        d.ellipse([cx - rg, cy - rg, cx + rg, cy + rg], outline=(240, 212, 136, 130), width=2)
    # Subtle radial sheen highlight wedge
    d.pieslice([cx - r * 0.96, cy - r * 0.96, cx + r * 0.96, cy + r * 0.96],
               start=-58, end=-24, fill=(255, 244, 204, 65))
    d.pieslice([cx - r * 0.96, cy - r * 0.96, cx + r * 0.96, cy + r * 0.96],
               start=122, end=156, fill=(255, 244, 204, 55))

    # Raised center bell + wingnut
    rb = r * bell_ratio
    d.ellipse([cx - rb, cy - rb, cx + rb, cy + rb],
              fill=(228, 190, 102, 255), outline=(145, 110, 42, 255), width=3)
    d.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=CHROME_DARK + (255,), outline=(255, 255, 255, 220), width=2)

    target = radius * 2 + pad * 2
    return im.resize((target, target), Image.Resampling.LANCZOS)


def make_kick_sprite(w: int = 216, h: int = 148) -> Image.Image:
    S = 2
    pad = 16
    sw, sh_t = (w + pad * 2) * S, (h + pad * 2) * S
    im = Image.new("RGBA", (sw, sh_t), (0, 0, 0, 0))
    x0, y0, x1, y1 = pad * S, pad * S, (w + pad) * S, (h + pad) * S

    sh = Image.new("RGBA", (sw, sh_t), (0, 0, 0, 0))
    ds = ImageDraw.Draw(sh)
    ds.rounded_rectangle([x0 - 4, y0 + 12, x1 + 4, y1 + 20], radius=36, fill=(10, 14, 24, 105))
    im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(radius=9)))

    d = ImageDraw.Draw(im)
    # Wood bass drum shell (overhead cylinder silhouette)
    d.rounded_rectangle([x0, y0, x1, y1], radius=34, fill=WOOD_SHELL + (255,), outline=(92, 52, 24, 255), width=4)
    # Subtle wood grain highlight across top of drum
    d.rounded_rectangle([x0 + 14, y0 + 20, x1 - 14, y0 + 54], radius=16, fill=(196, 124, 68, 130))
    # Front & back hoops
    d.rounded_rectangle([x0, y0 - 4, x1, y0 + 18], radius=10, fill=CHROME + (255,), outline=CHROME_DARK + (255,), width=2)
    d.rounded_rectangle([x0, y1 - 18, x1, y1 + 4], radius=10, fill=CHROME + (255,), outline=CHROME_DARK + (255,), width=2)
    # Center tom mount block
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    d.rounded_rectangle([cx - 26, cy - 16, cx + 26, cy + 16], radius=8, fill=CHROME_DARK + (255,), outline=CHROME + (255,), width=2)

    return im.resize((w + pad * 2, h + pad * 2), Image.Resampling.LANCZOS)


class Assets:
    def __init__(self):
        self.base_studio = make_studio_canvas()
        self.kick_sp = make_kick_sprite(218, 146)
        self.snare_sp = make_drum_sprite(86, (248, 250, 252), WOOD_SHELL, lugs=8, snare_badge=True)
        self.tom_hi_sp = make_drum_sprite(64, (241, 245, 249), WOOD_SHELL, lugs=6)
        self.tom_mid_sp = make_drum_sprite(70, (241, 245, 249), WOOD_SHELL, lugs=6)
        self.tom_fl_sp = make_drum_sprite(88, (241, 245, 249), WOOD_SHELL, lugs=8)
        self.hihat_sp = make_cymbal_sprite(72, bell_ratio=0.20, bronze=(218, 182, 92))
        self.crash_sp = make_cymbal_sprite(92, bell_ratio=0.18, bronze=(214, 174, 86))
        self.ride_sp = make_cymbal_sprite(114, bell_ratio=0.24, bronze=(206, 166, 78))

    def paste_centered(self, frame: Image.Image, sp: Image.Image, cx: float, cy: float, scale: float = 1.0):
        if abs(scale - 1.0) > 0.015:
            nw = max(4, int(round(sp.width * scale)))
            nh = max(4, int(round(sp.height * scale)))
            sp = sp.resize((nw, nh), Image.Resampling.BILINEAR)
        frame.paste(sp, (int(round(cx - sp.width / 2.0)), int(round(cy - sp.height / 2.0))), sp)


# ==============================================================================
# 6. SHARED CHROME: WHISPER TOP BAR, PLAYHEAD MATH & CAPTIONS
# ==============================================================================
def get_active_segment(slide: SlideSpec, t: float) -> Optional[AudioSegment]:
    for seg in slide.audio_segs:
        if seg.t0 <= t <= seg.t1:
            return seg
    return slide.audio_segs[-1] if slide.audio_segs else None


def draw_whisper_header(draw: ImageDraw.ImageDraw, slide: SlideSpec, t: float, tracker: AudioTracker, fi: int):
    """Minimal, calm breadcrumb + BPM pill (omitted on TITLE_CARD slides for max cleanliness)."""
    if slide.template == "TITLE_CARD":
        return

    col = DRUM_COLORS.get(slide.accent, (59, 130, 246))
    # Left chapter breadcrumb pill
    chap_txt = slide.chapter
    f_ch = get_font(17, True)
    cw, _ = text_size(draw, chap_txt, f_ch)
    draw.rounded_rectangle([54, 24, 102 + cw, 62], radius=16,
                           fill=(255, 255, 255, 235), outline=CARD_BORDER + (255,), width=2)
    draw.ellipse([70, 36, 84, 50], fill=col + (255,))
    draw.text((94, 33), chap_txt, font=f_ch, fill=INK_DARK + (255,))

    # Right Tempo & Meter pill
    seg = get_active_segment(slide, t)
    if seg is not None:
        pat = PATTERNS[seg.pattern_id]
        meter = "12/8 TRIPLET" if pat.steps_per_bar == 12 else "4/4"
        tempo_txt = f"{int(pat.bpm)} BPM  •  {meter}"
        f_tp = get_font(17, True)
        tw, _ = text_size(draw, tempo_txt, f_tp)
        x0 = W - 54 - tw - 56
        draw.rounded_rectangle([x0, 24, W - 54, 62], radius=16,
                               fill=(255, 255, 255, 235), outline=CARD_BORDER + (255,), width=2)
        # Tiny live energy pulse dot
        e = tracker.energy[min(fi, tracker.total_frames - 1)]
        r_dot = 5.0 + e * 4.5
        draw.ellipse([x0 + 22 - r_dot, 43 - r_dot, x0 + 22 + r_dot, 43 + r_dot], fill=col + (245,))
        draw.text((x0 + 38, 33), tempo_txt, font=f_tp, fill=INK_DARK + (255,))

    # Clean Hero Title + Subtitle directly below (no cluttered boxes!)
    draw_centered_text(draw, W / 2.0, 96, slide.title, get_font(38, True), INK_DARK + (255,))
    draw_centered_text(draw, W / 2.0, 136, slide.subtitle, get_font(21, False), INK_MUTED + (255,))


def draw_captions_and_progress(draw: ImageDraw.ImageDraw, t: float, accent: str):
    # Whisper-thin progress hairline along bottom edge
    col = DRUM_COLORS.get(accent, (59, 130, 246))
    prog_w = int(W * clamp(t / DURATION))
    draw.rectangle([0, H - 6, W, H], fill=(220, 228, 238, 255))
    if prog_w > 0:
        draw.rectangle([0, H - 6, prog_w, H], fill=col + (245,))

    cur_cue = None
    for cue in CAPTIONS:
        if cue.t0 <= t <= cue.t1:
            cur_cue = cue
            break
    if cur_cue is None:
        return

    dur = max(0.2, cur_cue.t1 - cur_cue.t0)
    local = t - cur_cue.t0
    fade = clamp(local / 0.14) * clamp((cur_cue.t1 - t) / 0.14)
    pop_y = (1.0 - ease_out_back(clamp(local / 0.20))) * 14.0

    words = cur_cue.text.split(" ")
    n_words = len(words)
    cur_word_idx = min(n_words - 1, int(clamp(local / (dur * 0.88)) * n_words))

    fnt = get_font(38, True)
    accent_rgb = DRUM_BRIGHT.get(cur_cue.accent, (147, 197, 253))
    space_w = text_size(draw, " ", fnt)[0] + 5
    word_sizes = [text_size(draw, w, fnt) for w in words]
    total_tw = sum(ws[0] for ws in word_sizes) + space_w * (n_words - 1)

    pill_w = min(W - 120, total_tw + 72)
    pill_h = 78
    cx, cy = W / 2.0, 956 + pop_y
    px0, py0, px1, py1 = cx - pill_w / 2.0, cy - pill_h / 2.0, cx + pill_w / 2.0, cy + pill_h / 2.0

    draw.rounded_rectangle([px0 + 3, py0 + 7, px1 + 3, py1 + 9], radius=22, fill=(15, 23, 42, int(48 * fade)))
    draw.rounded_rectangle([px0, py0, px1, py1], radius=20,
                           fill=(18, 23, 33, int(238 * fade)),
                           outline=DRUM_COLORS.get(cur_cue.accent, col) + (int(215 * fade),), width=3)

    ref_b = cached_bbox(draw, "Ag", fnt)
    ref_h = ref_b[3] - ref_b[1]
    base_y = cy - ref_h / 2.0 - ref_b[1]

    wx = cx - total_tw / 2.0
    for wi, word in enumerate(words):
        ww, _ = word_sizes[wi]
        is_key = wi in cur_cue.highlight_words
        if wi <= cur_word_idx:
            col_w = accent_rgb if is_key else (255, 255, 255)
        else:
            col_w = (148, 163, 184)
        b = cached_bbox(draw, word, fnt)
        draw.text((wx - b[0], base_y), word, font=fnt, fill=col_w + (int(255 * fade),))
        wx += ww + space_w


# ==============================================================================
# 7. REUSABLE VISUAL COMPONENTS: FL STUDIO RACK & OVERHEAD DRUM KIT
# ==============================================================================
def draw_fl_sequencer_rack(draw: ImageDraw.ImageDraw, pat: DrumPattern, t: float, seg_t0: float,
                           x0: float, y0: float, x1: float, y1: float,
                           active_tracks: Optional[List[str]] = None,
                           show_velocity: bool = True, compact: bool = False):
    col_accent = DRUM_COLORS.get(pat.tracks[0].inst, (244, 63, 94))
    bar_dur = (60.0 / pat.bpm) * 4.0
    local_t = max(0.0, t - seg_t0)
    bar_idx = int(local_t // bar_dur)
    bar_frac = (local_t % bar_dur) / bar_dur
    cur_step_f = bar_frac * pat.steps_per_bar

    # Outer DAW Drop Shadow & Chassis
    draw.rounded_rectangle([x0 + 6, y0 + 10, x1 + 6, y1 + 14], radius=22, fill=(15, 23, 42, 46))
    draw.rounded_rectangle([x0, y0, x1, y1], radius=20, fill=DAW_BG + (255,),
                           outline=(58, 66, 82, 255), width=2)

    # Top FL Studio Toolbar
    tb_h = 50 if compact else 64
    draw.rounded_rectangle([x0, y0, x1, y0 + tb_h], radius=20, fill=DAW_TOOLBAR + (255,))
    draw.rectangle([x0, y0 + tb_h - 16, x1, y0 + tb_h], fill=DAW_TOOLBAR + (255,))
    draw.line([(x0, y0 + tb_h), (x1, y0 + tb_h)], fill=(64, 72, 88, 255), width=2)

    # Geometric FL Studio Fruit/LED Badge + Pattern Name
    bx, by = x0 + 28, y0 + tb_h / 2.0
    draw.ellipse([bx - 12, by - 12, bx + 12, by + 12], fill=(249, 115, 22, 255))
    draw.ellipse([bx - 5, by - 14, bx + 6, by - 4], fill=(34, 197, 94, 255))
    draw.text((x0 + 52, by - (10 if compact else 12)),
              f"CHANNEL RACK  •  {pat.name}",
              font=get_font(18 if compact else 21, True), fill=DAW_TEXT + (255,))

    # Beat pulse LEDs 1..4 inside toolbar
    cur_beat = int(bar_frac * 4.0) % 4
    beat_start_x = x1 - (370 if compact else 510)
    for b in range(4):
        blx = beat_start_x + b * (34 if compact else 40)
        on = (b == cur_beat)
        draw.rounded_rectangle([blx, by - 11, blx + 24, by + 11], radius=6,
                               fill=col_accent + (245,) if on else (52, 58, 72, 255))
        draw_centered_text(draw, blx + 12, by, str(b + 1), get_font(14, True),
                           (255, 255, 255, 255) if on else DAW_MUTED + (255,))

    # Swing Slider / Indicator
    if not compact:
        sw_pct = int(round(pat.swing_ratio * 100))
        sw_x0 = x1 - 320
        draw.text((sw_x0, by - 18), f"SWING {sw_pct}%", font=get_font(13, True),
                  fill=(251, 191, 36, 255) if sw_pct > 52 else DAW_MUTED + (255,))
        draw.rounded_rectangle([sw_x0, by + 4, sw_x0 + 128, by + 13], radius=5, fill=(22, 26, 33, 255))
        fill_u = clamp((pat.swing_ratio - 0.50) / 0.17)
        kx = lerp(sw_x0 + 8, sw_x0 + 120, fill_u)
        draw.rounded_rectangle([sw_x0, by + 4, kx, by + 13], radius=5, fill=(245, 158, 11, 255))
        draw.ellipse([kx - 8, by + 1, kx + 8, by + 17], fill=(255, 255, 255, 255), outline=(245, 158, 11, 255), width=2)

    # Digital BPM LCD box
    lcd_x0 = x1 - 165
    draw.rounded_rectangle([lcd_x0, by - 16, x1 - 22, by + 16], radius=8,
                           fill=(18, 22, 28, 255), outline=(70, 78, 94, 255), width=2)
    draw_centered_text(draw, (lcd_x0 + x1 - 22) / 2.0, by, f"{pat.bpm:.0f} BPM",
                       get_font(16 if compact else 18, True), (52, 211, 153, 255))

    # Layout Grid Geometry
    n_steps = pat.steps_per_bar
    group_sz = 3 if n_steps == 12 else 4
    tracks = [tr for tr in pat.tracks if active_tracks is None or tr.inst in active_tracks]
    n_rows = max(1, len(tracks))

    vel_h = (118 if show_velocity and not compact else 0)
    hdr_step_h = 26
    grid_x0 = x0 + (225 if compact else 270)
    grid_x1 = x1 - 28
    grid_y0 = y0 + tb_h + hdr_step_h + 10
    grid_y1 = y1 - vel_h - (22 if vel_h else 18)
    row_h = min(68 if not compact else 52, (grid_y1 - grid_y0) / float(n_rows))
    step_w = (grid_x1 - grid_x0) / float(n_steps)

    # Step Subdivision Header Numbers (1 e & a ... or 1 • a ...)
    if n_steps == 12:
        sub_labels = ["1", "t", "a", "2", "t", "a", "3", "t", "a", "4", "t", "a"]
    else:
        sub_labels = ["1", "e", "&", "a", "2", "e", "&", "a", "3", "e", "&", "a", "4", "e", "&", "a"]

    f_sub = get_font(14 if compact else 16, True)
    for s in range(n_steps):
        sx_c = grid_x0 + (s + 0.5) * step_w
        is_down = (s % group_sz == 0)
        draw_centered_text(draw, sx_c, y0 + tb_h + 16, sub_labels[s], f_sub,
                           (255, 255, 255, 240) if is_down else DAW_MUTED + (200,))

    # Draw Each Channel Row
    for r_idx, trk in enumerate(tracks):
        ry0 = grid_y0 + r_idx * row_h + 4
        ry1 = grid_y0 + (r_idx + 1) * row_h - 4
        rcy = 0.5 * (ry0 + ry1)
        t_col = DRUM_COLORS.get(trk.inst, (59, 130, 246))
        t_bri = DRUM_BRIGHT.get(trk.inst, (147, 197, 253))

        # Check if track is currently firing on cur_step_f
        hits_list = trk.hits
        if trk.inst == "kick" and pat.alt_kick_bar2 is not None and (bar_idx % 2 == 1):
            hits_list = pat.alt_kick_bar2
        hit_map = {h.step: h for h in hits_list}
        is_firing = int(math.floor(cur_step_f)) % n_steps in hit_map

        # Left Channel Strip Button
        led_x = x0 + 28
        draw.ellipse([led_x - 6, rcy - 6, led_x + 6, rcy + 6],
                     fill=(74, 222, 128, 255) if not is_firing else t_bri + (255,))
        pill_x0 = x0 + 48
        pill_x1 = grid_x0 - 16
        draw.rounded_rectangle([pill_x0, ry0 + 2, pill_x1, ry1 - 2], radius=10,
                               fill=(48, 55, 68, 255) if not is_firing else (62, 70, 88, 255),
                               outline=t_col + (240 if is_firing else 140,), width=2)
        draw.rounded_rectangle([pill_x0 + 4, ry0 + 6, pill_x0 + 11, ry1 - 6], radius=3, fill=t_col + (255,))
        draw.text((pill_x0 + 22, rcy - (9 if compact else 11)), trk.label,
                  font=get_font(15 if compact else 18, True), fill=(248, 250, 252, 255))

        # 16 or 12 Step Pads
        for s in range(n_steps):
            grp = (s // group_sz) % 2
            pad_base = DAW_PAD_A if grp == 0 else DAW_PAD_B
            px0 = grid_x0 + s * step_w + 3
            px1 = grid_x0 + (s + 1) * step_w - 3
            py0_p = ry0 + 3
            py1_p = ry1 - 3

            h = hit_map.get(s)
            is_cur = (int(math.floor(cur_step_f)) % n_steps == s)
            if h is None:
                draw.rounded_rectangle([px0, py0_p, px1, py1_p], radius=7,
                                       fill=pad_base + (255,),
                                       outline=(78, 86, 102, 255) if is_cur else None, width=2 if is_cur else 1)
            else:
                # Active Step Pad! Check Trap sub-rolls!
                if h.sub > 1:
                    draw.rounded_rectangle([px0, py0_p, px1, py1_p], radius=7, fill=(24, 28, 36, 255))
                    sub_w = (px1 - px0 - 4) / float(h.sub)
                    for si in range(h.sub):
                        sx0 = px0 + 2 + si * sub_w + 1
                        sx1 = px0 + 2 + (si + 1) * sub_w - 1
                        draw.rounded_rectangle([sx0, py0_p + 3, sx1, py1_p - 3], radius=4,
                                               fill=t_bri + (255,) if is_cur else t_col + (245,))
                else:
                    # Glow if playhead is on it
                    alpha_v = int(145 + 110 * clamp(h.vel))
                    fill_c = t_bri if is_cur else t_col
                    draw.rounded_rectangle([px0, py0_p, px1, py1_p], radius=7,
                                           fill=fill_c + (alpha_v,),
                                           outline=(255, 255, 255, 230 if is_cur else 90), width=2)
                    # Glossy top highlight bar (FL Studio step LED aesthetic)
                    draw.rounded_rectangle([px0 + 5, py0_p + 4, px1 - 5, py0_p + 9], radius=2,
                                           fill=(255, 255, 255, 110 if is_cur else 65))

    # Integrated Step Velocity Panel directly under the Step Columns
    if show_velocity and not compact:
        vy0 = grid_y1 + 14
        vy1 = y1 - 16
        draw.rounded_rectangle([grid_x0, vy0, grid_x1, vy1], radius=12,
                               fill=(20, 24, 30, 255), outline=DAW_GRID_LINE + (255,), width=2)
        draw.text((x0 + 48, vy0 + 16), "STEP VELOCITY", font=get_font(15, True), fill=DAW_MUTED + (255,))
        draw.text((x0 + 48, vy0 + 42), "Height = Hit Loudness", font=get_font(13, False), fill=(100, 116, 139, 255))

        for s in range(n_steps):
            cx_s = grid_x0 + (s + 0.5) * step_w
            draw.line([(cx_s, vy0 + 8), (cx_s, vy1 - 8)], fill=(34, 40, 50, 255), width=1)
            # Plot lollipop stems for active hits in this step (lowest priority background -> highest foreground)
            hits_at_s = []
            for trk in tracks:
                h_list = pat.alt_kick_bar2 if (trk.inst == "kick" and pat.alt_kick_bar2 and bar_idx % 2 == 1) else trk.hits
                for h in h_list:
                    if h.step == s:
                        hits_at_s.append((trk.inst, h.vel))
            # Sort descending so tall stems draw first, short ghost stems draw in front clearly!
            hits_at_s.sort(key=lambda x: -x[1])
            for idx_v, (inst, vel) in enumerate(hits_at_s):
                dx = (idx_v - (len(hits_at_s) - 1) / 2.0) * 9.0
                bx = cx_s + dx
                by_bot = vy1 - 10
                by_top = lerp(by_bot - 6, vy0 + 14, clamp(vel))
                v_col = DRUM_COLORS.get(inst, (255, 255, 255))
                draw.line([(bx, by_bot), (bx, by_top)], fill=v_col + (225,), width=4)
                draw.ellipse([bx - 5, by_top - 5, bx + 5, by_top + 5],
                             fill=v_col + (255,), outline=(255, 255, 255, 220), width=1)

    # Playhead Vertical Scanner Line (shows actual swing warp on odd steps!)
    play_x = grid_x0 + (cur_step_f / float(n_steps)) * (grid_x1 - grid_x0)
    draw.line([(play_x, grid_y0 - 4), (play_x, (vy1 if vel_h else grid_y1) + 4)],
              fill=(255, 255, 255, 195), width=3)
    draw.polygon([(play_x - 8, grid_y0 - 10), (play_x + 8, grid_y0 - 10), (play_x, grid_y0 - 1)],
                 fill=(255, 255, 255, 240))


def draw_overhead_drum_kit(frame: Image.Image, draw: ImageDraw.ImageDraw, assets: Assets,
                           tracker: AudioTracker, t: float,
                           cx: float, cy: float, scale: float = 1.0,
                           active_highlight: Optional[List[str]] = None):
    """Renders Overhead Acoustic Drum Kit with real-time recoil, shockwaves, pedal beater & sticks."""
    def pos(dx: float, dy: float) -> Tuple[float, float]:
        return cx + dx * scale, cy + dy * scale

    # Studio Circular Drum Rug
    rx, ry = 415 * scale, 290 * scale
    draw.ellipse([cx - rx + 6, cy - ry + 12, cx + rx + 6, cy + ry + 16], fill=(15, 23, 42, 42))
    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=RUG_FILL + (255,), outline=RUG_RING + (255,), width=4)
    draw.ellipse([cx - rx * 0.94, cy - ry * 0.94, cx + rx * 0.94, cy + ry * 0.94],
                 outline=(72, 84, 106, 120), width=2)

    # Hardware Stand Lines connecting kit ergonomically
    kx, ky = pos(0, -108)
    sx, sy = pos(-112, 92)
    hx, hy = pos(-248, -12)
    crx, cry = pos(-236, -182)
    rdx, rdy = pos(252, -138)
    t1x, t1y = pos(-82, -170)
    t2x, t2y = pos(86, -170)
    flx, fly = pos(204, 72)

    for px, py in [(hx, hy), (crx, cry), (rdx, rdy)]:
        draw.line([(cx, cy + 40 * scale), (px, py)], fill=(58, 66, 82, 170), width=max(2, int(4 * scale)))

    # Helper for recoil + shockwave
    def recoil_and_wave(inst_list: List[str], px: float, py: float, base_rad: float, color_inst: str) -> float:
        best_ev = None
        for nm in inst_list:
            ev = tracker.last_hit(nm, t, max_age=0.45)
            if ev and (best_ev is None or ev.t > best_ev.t):
                best_ev = ev
        if best_ev is None:
            return 1.0
        dt = t - best_ev.t
        col = DRUM_COLORS[color_inst]
        # Expanding translucent shockwave ring
        wave_r = (base_rad + dt * 210 * best_ev.vel) * scale
        alpha = int(clamp(1.0 - dt / 0.42) * (230 if best_ev.vel > 0.45 else 155))
        if alpha > 8:
            draw.ellipse([px - wave_r, py - wave_r, px + wave_r, py + wave_r],
                         outline=col + (alpha,), width=max(2, int((5 if best_ev.vel > 0.5 else 3) * scale)))
        # Subtle physical bounce
        bounce = 1.0 + 0.085 * best_ev.vel * math.exp(-dt * 18.0) * math.cos(dt * 38.0)
        return bounce

    # 1. Bass Kick + Animated Kick Pedal & Beater
    ev_kick = tracker.last_hit("kick", t, max_age=0.35) or tracker.last_hit("808", t, max_age=0.35)
    k_sc = recoil_and_wave(["kick", "808"], kx, ky + 15 * scale, 102, "kick")
    # Footboard pedal behind kick
    px_p, py_p = pos(0, 26)
    p_press = math.exp(-(t - ev_kick.t) * 16.0) if ev_kick else 0.0
    draw.rounded_rectangle([px_p - 26 * scale, py_p - 26 * scale, px_p + 26 * scale, py_p + 52 * scale],
                           radius=max(4, int(10 * scale)),
                           fill=DRUM_COLORS["kick"] + (245,) if p_press > 0.25 else (94, 103, 122, 255),
                           outline=CHROME + (255,), width=2)
    # Beater rod striking into bass drum batter side
    beater_y = lerp(py_p - 26 * scale, ky + 70 * scale, p_press)
    draw.line([(px_p, py_p - 22 * scale), (px_p, beater_y)], fill=CHROME + (255,), width=max(2, int(5 * scale)))
    draw.ellipse([px_p - 9 * scale, beater_y - 9 * scale, px_p + 9 * scale, beater_y + 9 * scale],
                 fill=(248, 250, 252, 255), outline=DRUM_COLORS["kick"] + (255,), width=2)
    assets.paste_centered(frame, assets.kick_sp, kx, ky, scale=scale * k_sc)

    # 2. Toms (High, Mid, Floor)
    assets.paste_centered(frame, assets.tom_hi_sp, t1x, t1y, scale=scale)
    assets.paste_centered(frame, assets.tom_mid_sp, t2x, t2y, scale=scale)
    assets.paste_centered(frame, assets.tom_fl_sp, flx, fly, scale=scale)

    # 3. Snare Drum (handles main Backbeat + soft Ghost notes!)
    ev_sn = tracker.last_hit("snare", t, max_age=0.45) or tracker.last_hit("clap", t, max_age=0.45)
    ev_gh = tracker.last_hit("ghost", t, max_age=0.38)
    sn_sc = recoil_and_wave(["snare", "clap", "ghost"], sx, sy, 84,
                            "ghost" if (ev_gh and (not ev_sn or ev_gh.t > ev_sn.t)) else "snare")
    assets.paste_centered(frame, assets.snare_sp, sx, sy, scale=scale * sn_sc)
    if ev_gh and (not ev_sn or ev_gh.t > ev_sn.t) and (t - ev_gh.t) < 0.28:
        draw_centered_text(draw, sx, sy - 98 * scale, "ghost", get_font(int(17 * scale), True),
                           DRUM_COLORS["ghost"] + (240,))

    # 4. Hi-Hat (Closed / Open Glow / Pedal "CHICK")
    ev_op = tracker.last_hit("op_hat", t, max_age=0.45)
    ev_ch = tracker.last_hit("ch_hat", t, max_age=0.30)
    ev_pd = tracker.last_hit("pedal_hat", t, max_age=0.35)
    hat_inst = "op_hat" if (ev_op and (not ev_ch or ev_op.t > ev_ch.t)) else ("pedal_hat" if ev_pd else "ch_hat")
    hh_sc = recoil_and_wave(["ch_hat", "op_hat", "pedal_hat"], hx, hy, 72, hat_inst)
    # Open Hat breathing halo
    if ev_op and (not ev_ch or ev_op.t > ev_ch.t) and (t - ev_op.t) < 0.38:
        draw.ellipse([hx - 82 * scale, hy - 82 * scale, hx + 82 * scale, hy + 82 * scale],
                     outline=DRUM_COLORS["op_hat"] + (220,), width=max(2, int(5 * scale)))
    assets.paste_centered(frame, assets.hihat_sp, hx, hy, scale=scale * hh_sc)
    if ev_pd and (t - ev_pd.t) < 0.30:
        a_p = int(255 * clamp(1.0 - (t - ev_pd.t) / 0.30))
        draw_centered_text(draw, hx, hy + 94 * scale, "CHICK (2&4)", get_font(int(17 * scale), True),
                           DRUM_COLORS["pedal_hat"] + (a_p,))

    # 5. Crash & Ride Cymbals
    cr_sc = recoil_and_wave(["crash"], crx, cry, 92, "crash")
    assets.paste_centered(frame, assets.crash_sp, crx, cry, scale=scale * cr_sc)

    rd_sc = recoil_and_wave(["ride"], rdx, rdy, 114, "ride")
    assets.paste_centered(frame, assets.ride_sp, rdx, rdy, scale=scale * rd_sc)

    # 6. Animated Left & Right Drumsticks!
    ev_rd = tracker.last_hit("ride", t, max_age=0.80)
    ev_cr = tracker.last_hit("crash", t, max_age=0.35)
    ev_hat = tracker.last_hit("op_hat", t, max_age=0.60) or tracker.last_hit("ch_hat", t, max_age=0.60)

    if ev_cr and (not ev_hat or ev_cr.t >= ev_hat.t):
        r_target = (crx + 28 * scale, cry + 25 * scale)
        r_dt = t - ev_cr.t
        r_vel = ev_cr.vel
    elif ev_rd and (not ev_hat or ev_rd.t >= ev_hat.t):
        r_target = (rdx - 42 * scale, rdy + 22 * scale)
        r_dt = t - ev_rd.t
        r_vel = ev_rd.vel
    elif ev_hat:
        r_target = (hx + 18 * scale, hy + 16 * scale)
        r_dt = t - ev_hat.t
        r_vel = ev_hat.vel
    else:
        r_target = (hx + 22 * scale, hy + 28 * scale)
        r_dt = 9.0
        r_vel = 0.0

    # Left Hand targets Snare (or Clap)
    ev_l = tracker.last_hit("snare", t, max_age=0.60) or tracker.last_hit("ghost", t, max_age=0.60) or tracker.last_hit("clap", t, max_age=0.60)
    l_target = (sx + 10 * scale, sy - 6 * scale)
    l_dt = (t - ev_l.t) if ev_l else 9.0
    l_vel = ev_l.vel if ev_l else 0.0

    def draw_stick(grip_pt: Tuple[float, float], tip_pt: Tuple[float, float], dt: float, vel: float):
        lift = 16.0 * scale * (1.0 - math.exp(-dt * 12.0)) * (0.4 + 0.6 * vel) if dt < 1.0 else 18.0 * scale
        tx, ty = tip_pt[0], tip_pt[1] - lift
        # Subtle shadow under stick
        draw.line([(grip_pt[0], grip_pt[1] + 6), (tx, ty + 10)], fill=(10, 14, 24, 95), width=max(3, int(9 * scale)))
        # Maple shaft
        draw.line([grip_pt, (tx, ty)], fill=(234, 198, 142, 255), width=max(3, int(8 * scale)))
        # Nylon tip
        r_tip = max(3, int(6 * scale))
        draw.ellipse([tx - r_tip, ty - r_tip, tx + r_tip, ty + r_tip], fill=(248, 250, 252, 255),
                     outline=(140, 108, 62, 255), width=1)

    l_grip = pos(-230, 240)
    r_grip = pos(145, 235)
    draw_stick(l_grip, l_target, l_dt, l_vel)
    draw_stick(r_grip, r_target, r_dt, r_vel)

    # Optional subtle floating instrument label chips
    if active_highlight is not None and scale >= 0.82:
        chips = {
            "kick": ("KICK", kx, ky - 102 * scale),
            "snare": ("SNARE", sx, sy + 114 * scale),
            "ch_hat": ("HI-HAT", hx, hy + 102 * scale),
            "op_hat": ("OPEN HAT", hx, hy + 102 * scale),
            "ride": ("RIDE", rdx, rdy + 138 * scale),
        }
        for inst_k in active_highlight:
            if inst_k in chips:
                lbl, lx, ly = chips[inst_k]
                col = DRUM_COLORS[inst_k]
                draw.rounded_rectangle([lx - 58, ly - 16, lx + 58, ly + 16], radius=10,
                                       fill=col + (245,), outline=(255, 255, 255, 240), width=2)
                draw_centered_text(draw, lx, ly, lbl, get_font(15, True), (255, 255, 255, 255))


# ==============================================================================
# 8. THE 6 FOCUSED SCENE TEMPLATES
# ==============================================================================
def render_title_card(frame: Image.Image, draw: ImageDraw.ImageDraw, slide: SlideSpec, t: float, tracker: AudioTracker):
    local_t = t - slide.t0
    col = DRUM_COLORS.get(slide.accent, (244, 63, 94))
    bpm = float(slide.extra.get("pulse_bpm", 100.0))
    beat_phase = (local_t * bpm / 60.0) % 1.0
    pulse_r = 220 + beat_phase * 220
    pulse_a = int(125 * (1.0 - beat_phase))

    # Clean geometric tempo ripple behind central title
    cx, cy = W / 2.0, 445.0
    draw.ellipse([cx - pulse_r, cy - pulse_r * 0.52, cx + pulse_r, cy + pulse_r * 0.52],
                 outline=col + (pulse_a,), width=4)
    draw.ellipse([cx - 320, cy - 165, cx + 320, cy + 165], outline=(203, 213, 225, 130), width=2)

    # Chapter Pill
    pop = ease_out_back(clamp(local_t / 0.35))
    chap_w = max(210, len(slide.chapter) * 16 + 60)
    draw.rounded_rectangle([cx - chap_w / 2, 280 - 20 * (1 - pop), cx + chap_w / 2, 324 - 20 * (1 - pop)],
                           radius=22, fill=col + (255,))
    draw_centered_text(draw, cx, 302 - 20 * (1 - pop), slide.chapter, get_font(20, True), (255, 255, 255, 255))

    # Hero Title & Subtitle
    draw_centered_text(draw, cx, 412, slide.title, get_font(74, True), INK_DARK + (255,))
    draw_centered_text(draw, cx, 494, slide.subtitle, get_font(32, False), INK_MUTED + (255,))

    # Minimal Genre/Keypoint Pills underneath
    badges = slide.extra.get("badges", [])
    if badges:
        pill_w = 192
        gap = 22
        total_w = len(badges) * pill_w + (len(badges) - 1) * gap
        bx0 = cx - total_w / 2.0
        for i, b_txt in enumerate(badges):
            b_appear = clamp((local_t - 0.25 - i * 0.12) / 0.30)
            if b_appear > 0.02:
                sc = ease_out_back(b_appear)
                bx = bx0 + i * (pill_w + gap) + pill_w / 2.0
                bw = pill_w * sc
                bh = 48 * sc
                draw.rounded_rectangle([bx - bw / 2, 590 - bh / 2, bx + bw / 2, 590 + bh / 2],
                                       radius=14, fill=(255, 255, 255, 248),
                                       outline=col + (185,), width=2)
                draw_centered_text(draw, bx, 590, b_txt, get_font(int(17 * sc), True), INK_DARK + (255,))


def render_concept_grid(frame: Image.Image, draw: ImageDraw.ImageDraw, slide: SlideSpec, t: float):
    mode = slide.extra.get("mode", "subdivision_16")
    seg = get_active_segment(slide, t)
    pat = PATTERNS[seg.pattern_id] if seg else PATTERNS["grid_quarters"]
    bar_dur = (60.0 / pat.bpm) * 4.0
    local_t = max(0.0, t - (seg.t0 if seg else slide.t0))
    bar_frac = (local_t % bar_dur) / bar_dur
    cur_step = int(bar_frac * pat.steps_per_bar)

    if mode == "subdivision_16":
        # Focused large 16-step educational bar showing Quarters -> 8ths -> 16ths
        phase = 0 if t < 12.0 else (1 if t < 16.0 else 2)
        labels_top = ["QUARTER NOTES (4 Hits)", "EIGHTH NOTES (8 Hits)", "SIXTEENTH NOTES (16 Hits)"]
        sub_txt = ["1", "e", "&", "a", "2", "e", "&", "a", "3", "e", "&", "a", "4", "e", "&", "a"]

        # Mode Selector Tabs above Grid
        for pi, p_lbl in enumerate(labels_top):
            tx = lerp(450, 1470, pi / 2.0)
            on = (pi == phase)
            col_p = DRUM_COLORS["kick" if pi == 0 else "ch_hat"]
            draw.rounded_rectangle([tx - 210, 210, tx + 210, 266], radius=16,
                                   fill=col_p + (255,) if on else (255, 255, 255, 240),
                                   outline=col_p + (255,) if on else CARD_BORDER + (255,), width=2)
            draw_centered_text(draw, tx, 238, p_lbl, get_font(20, True),
                               (255, 255, 255, 255) if on else INK_MUTED + (255,))

        # Large Crisp 16-Cell Grid Card
        gx0, gx1, gy0, gy1 = 130, 1790, 320, 680
        draw.rounded_rectangle([gx0, gy0, gx1, gy1], radius=24, fill=DAW_BG + (255,),
                               outline=(58, 66, 82, 255), width=3)
        cell_w = (gx1 - gx0 - 60) / 16.0
        bx0 = gx0 + 30
        for s in range(16):
            cx_s = bx0 + (s + 0.5) * cell_w
            px0, px1 = bx0 + s * cell_w + 5, bx0 + (s + 1) * cell_w - 5
            is_down = (s % 4 == 0)
            is_active_slot = (phase == 0 and s % 4 == 0) or (phase == 1 and s % 2 == 0) or (phase == 2)
            is_play = (cur_step == s)

            draw_centered_text(draw, cx_s, gy0 + 46, str(s + 1), get_font(18, True),
                               (255, 255, 255, 245) if is_down else DAW_MUTED + (210,))
            col_cell = DRUM_COLORS["kick"] if is_down else DRUM_COLORS["ch_hat"]
            grp_bg = DAW_PAD_A if ((s // 4) % 2 == 0) else DAW_PAD_B

            if is_active_slot:
                fill_c = DRUM_BRIGHT["kick" if is_down else "ch_hat"] if is_play else col_cell
                draw.rounded_rectangle([px0, gy0 + 84, px1, gy1 - 88], radius=12,
                                       fill=fill_c + (255 if is_play else 220,),
                                       outline=(255, 255, 255, 245 if is_play else 90), width=3 if is_play else 1)
            else:
                draw.rounded_rectangle([px0, gy0 + 84, px1, gy1 - 88], radius=12, fill=grp_bg + (255,))
            draw_centered_text(draw, cx_s, gy1 - 44, sub_txt[s], get_font(26, True),
                               (255, 255, 255, 255) if is_active_slot else DAW_MUTED + (190,))

        # Playhead line
        px_play = bx0 + bar_frac * (gx1 - gx0 - 60)
        draw.line([(px_play, gy0 + 24), (px_play, gy1 - 24)], fill=(255, 255, 255, 215), width=4)

        # Clean 1-line explainer pill underneath
        draw.rounded_rectangle([390, 725, 1530, 795], radius=18, fill=(255, 255, 255, 245),
                               outline=CARD_BORDER + (255,), width=2)
        notes = [
            "Every 4th step = Quarter Notes (1, 2, 3, 4)",
            "Every 2nd step = Eighth Notes (1 & 2 & 3 & 4 &)",
            "Every single step = Sixteenth Notes (1 e & a ...)",
        ]
        draw_centered_text(draw, W / 2.0, 760, notes[phase], get_font(24, True), INK_DARK + (255,))

    elif mode == "swing_compare":
        switch_t = slide.extra.get("switch_t", 136.2)
        is_swung = (t >= switch_t)
        gx0, gx1 = 150, 1770

        # Top Bar: 50% Straight Quantized Grid
        for row_i, (lbl, sw_r, y_top, active_now) in enumerate([
            ("50% STRAIGHT GRID  (EQUAL SPACING — ROBOTIC)", 0.50, 235, not is_swung),
            ("62% MPC SWING GRID  (ODD 16THS PUSHED LATE — HEAD-NOD)", 0.62, 515, is_swung),
        ]):
            col_r = DRUM_COLORS["snare"] if sw_r > 0.55 else DRUM_COLORS["ch_hat"]
            draw.rounded_rectangle([gx0, y_top, gx1, y_top + 220], radius=22,
                                   fill=DAW_BG + (255,),
                                   outline=col_r + (245 if active_now else 85,), width=4 if active_now else 2)
            draw.text((gx0 + 28, y_top + 20), lbl, font=get_font(21, True),
                      fill=(255, 255, 255, 255) if active_now else DAW_MUTED + (220,))
            if active_now:
                draw.rounded_rectangle([gx1 - 168, y_top + 16, gx1 - 24, y_top + 48], radius=12, fill=col_r + (255,))
                draw_centered_text(draw, gx1 - 96, y_top + 32, "PLAYING NOW", get_font(15, True), (255, 255, 255, 255))

            inner_x0, inner_x1 = gx0 + 48, gx1 - 48
            draw.line([(inner_x0, y_top + 125), (inner_x1, y_top + 125)], fill=(78, 86, 102, 255), width=3)
            for s in range(16):
                x_nom = lerp(inner_x0, inner_x1, s / 16.0)
                x_act = lerp(inner_x0, inner_x1, step_offset_in_bar(s, 16, sw_r) / 16.0)
                is_odd = (s % 2 == 1)
                # Reference ghost tick at nominal straight position
                draw.line([(x_nom, y_top + 74), (x_nom, y_top + 176)], fill=(55, 62, 76, 190), width=2)
                if sw_r > 0.55 and is_odd:
                    # Golden offset shift arrow!
                    draw.line([(x_nom, y_top + 125), (x_act - 10, y_top + 125)], fill=DRUM_COLORS["snare"] + (245,), width=4)
                    draw.polygon([(x_act - 12, y_top + 119), (x_act - 4, y_top + 125), (x_act - 12, y_top + 131)],
                                 fill=DRUM_COLORS["snare"] + (245,))
                is_hit = s in (0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15)
                rad = 17 if (s % 4 == 0) else (14 if is_hit else 9)
                dot_c = (DRUM_COLORS["kick"] if s in (0, 3, 7, 10)
                         else (DRUM_COLORS["snare"] if s in (4, 12) else col_r))
                if not is_hit:
                    dot_c = (72, 80, 96)
                draw.ellipse([x_act - rad, y_top + 125 - rad, x_act + rad, y_top + 125 + rad],
                             fill=dot_c + (255,), outline=(255, 255, 255, 220 if is_hit else 60), width=2)
                if sw_r > 0.55 and is_odd and is_hit:
                    draw_centered_text(draw, x_act, y_top + 172, "+24ms", get_font(13, True),
                                       DRUM_BRIGHT["snare"] + (240,))

            if active_now:
                # Moving playhead aligned to swung time
                px_s = lerp(inner_x0, inner_x1, bar_frac)
                draw.line([(px_s, y_top + 64), (px_s, y_top + 188)], fill=(255, 255, 255, 235), width=4)

    elif mode == "piano_roll_trap":
        # Authentic FL Studio Piano Roll zoom showing 32nd & triplet hat rolls + pitch staircase!
        px0, py0, px1, py1 = 120, 210, 1800, 795
        draw.rounded_rectangle([px0, py0, px1, py1], radius=22, fill=DAW_BG + (255,),
                               outline=(64, 72, 90, 255), width=3)
        # Piano Roll Top Header
        draw.rounded_rectangle([px0, py0, px1, py0 + 54], radius=22, fill=DAW_TOOLBAR + (255,))
        draw.rectangle([px0, py0 + 30, px1, py0 + 54], fill=DAW_TOOLBAR + (255,))
        draw.text((px0 + 28, py0 + 16), "FL STUDIO PIANO ROLL  •  HI-HAT CHANNEL (C5 → G4 STAIRCASE)",
                  font=get_font(20, True), fill=DAW_TEXT + (255,))

        pitches = [72, 71, 70, 69, 68, 67]  # C5 down to G4
        p_names = ["C5", "B4", "A#4", "A4", "G#4", "G4"]
        keys_w = 130
        gx0, gx1 = px0 + keys_w, px1 - 24
        gy0, gy1 = py0 + 84, py1 - 60
        row_h = (gy1 - gy0) / float(len(pitches))

        # Left Mini Piano Keyboard
        for r_i, p_lbl in enumerate(p_names):
            ry0 = gy0 + r_i * row_h
            ry1 = ry0 + row_h
            is_sharp = "#" in p_lbl
            draw.rounded_rectangle([px0 + 14, ry0 + 2, gx0 - 8, ry1 - 2], radius=6,
                                   fill=(36, 40, 50, 255) if is_sharp else (241, 245, 249, 255),
                                   outline=(80, 88, 104, 255), width=1)
            draw_centered_text(draw, px0 + 68, 0.5 * (ry0 + ry1), p_lbl, get_font(17, True),
                               (226, 232, 240, 255) if is_sharp else INK_DARK + (255,))
            # Grid Row Background
            draw.rectangle([gx0, ry0, gx1, ry1], fill=(24, 28, 36, 255) if is_sharp else (31, 36, 46, 255))
            draw.line([(gx0, ry1), (gx1, ry1)], fill=(45, 52, 66, 255), width=1)

        # Beat / Step Vertical Lines
        for s in range(17):
            lx = lerp(gx0, gx1, s / 16.0)
            is_b = (s % 4 == 0)
            draw.line([(lx, gy0), (lx, gy1)], fill=(90, 100, 120, 255) if is_b else (46, 53, 66, 255),
                      width=2 if is_b else 1)
            if s < 16:
                sub_l = ["1", "e", "&", "a", "2", "e", "&", "a", "3", "e", "&", "a", "4", "e", "&", "a"][s]
                draw_centered_text(draw, lerp(gx0, gx1, (s + 0.5) / 16.0), gy0 - 16, sub_l, get_font(15, True),
                                   (255, 255, 255, 230) if is_b else DAW_MUTED + (200,))

        # Render Trap Hi-Hat Notes & Micro-Ratchet Roll Blocks!
        hat_trk = [tr for tr in pat.tracks if tr.inst == "ch_hat"][0]
        cur_f = bar_frac * 16.0
        for h in hat_trk.hits:
            p_val = h.pitch if h.pitch > 0 else 72
            r_idx = pitches.index(p_val) if p_val in pitches else 0
            ry0 = gy0 + r_idx * row_h + 10
            ry1 = gy0 + (r_idx + 1) * row_h - 10
            for si in range(h.sub):
                s_start = h.step + si / float(h.sub)
                s_end = h.step + (si + 0.88) / float(h.sub)
                nx0 = lerp(gx0, gx1, s_start / 16.0) + 2
                nx1 = lerp(gx0, gx1, s_end / 16.0) - 2
                is_now = (s_start <= cur_f < s_start + 1.0 / float(h.sub))
                col_n = DRUM_COLORS["op_hat"] if h.sub > 1 else DRUM_COLORS["ch_hat"]
                if is_now:
                    col_n = DRUM_BRIGHT["op_hat"] if h.sub > 1 else DRUM_BRIGHT["ch_hat"]
                draw.rounded_rectangle([nx0, ry0, nx1, ry1], radius=7, fill=col_n + (255,),
                                       outline=(255, 255, 255, 240 if is_now else 120), width=2)
            if h.sub > 1:
                cx_r = lerp(gx0, gx1, (h.step + 0.5) / 16.0)
                lbl_r = "32nd" if h.sub == 2 else "3x ROLL"
                draw_centered_text(draw, cx_r, ry0 - 11, lbl_r, get_font(12, True), DRUM_BRIGHT["op_hat"] + (240,))

        # Callout Legend inside bottom margin of Piano Roll
        draw_centered_text(draw, (gx0 + gx1) / 2.0, py1 - 30,
                           "CYAN = 8th Pulse   •   EMERALD = 32nd & Triplet Ratchet Rolls   •   DESCENDING PITCH DROP",
                           get_font(18, True), (203, 213, 225, 255))

        # Playhead
        px_play = lerp(gx0, gx1, bar_frac)
        draw.line([(px_play, gy0 - 6), (px_play, gy1 + 6)], fill=(255, 255, 255, 235), width=3)

    elif mode == "triplet_12":
        # 12-Step Jazz Triplet Universe: 4 Beats x 3 Triplet Slices!
        gx0, gx1, gy0, gy1 = 140, 1780, 265, 675
        draw.rounded_rectangle([gx0, gy0, gx1, gy1], radius=24, fill=DAW_BG + (255,),
                               outline=DRUM_COLORS["ride"] + (190,), width=3)
        bx0, bx1 = gx0 + 48, gx1 - 48
        cell_w = (bx1 - bx0) / 12.0
        ride_hits = {0: "DING", 3: "DING", 5: "-A", 6: "DING", 9: "DING", 11: "-A"}
        trip_lbl = ["1", "trip", "let", "2", "trip", "let", "3", "trip", "let", "4", "trip", "let"]

        # Grouping Beat Brackets (Beat 1, 2, 3, 4)
        for b in range(4):
            x_b0 = bx0 + b * 3 * cell_w + 6
            x_b1 = bx0 + (b + 1) * 3 * cell_w - 6
            draw.rounded_rectangle([x_b0, gy0 + 26, x_b1, gy0 + 70], radius=10,
                                   fill=(42, 48, 60, 255), outline=(74, 82, 100, 255), width=2)
            draw_centered_text(draw, 0.5 * (x_b0 + x_b1), gy0 + 48, f"BEAT {b + 1} (3 TRIPLETS)",
                               get_font(17, True), DAW_TEXT + (245,))

        for s in range(12):
            cx_s = bx0 + (s + 0.5) * cell_w
            px0, px1 = bx0 + s * cell_w + 5, bx0 + (s + 1) * cell_w - 5
            is_ride = s in ride_hits
            is_hat = s in (3, 9)
            is_now = (cur_step == s)

            # Ride Row
            r_col = DRUM_COLORS["ride"]
            if is_ride:
                draw.rounded_rectangle([px0, gy0 + 96, px1, gy0 + 240], radius=14,
                                       fill=(DRUM_BRIGHT["ride"] if is_now else r_col) + (255,),
                                       outline=(255, 255, 255, 245 if is_now else 110), width=3 if is_now else 1)
                draw_centered_text(draw, cx_s, gy0 + 168, ride_hits[s], get_font(22, True), (255, 255, 255, 255))
            else:
                draw.rounded_rectangle([px0, gy0 + 96, px1, gy0 + 240], radius=14, fill=(38, 44, 56, 255))

            # Pedal Hat Row (2 & 4)
            h_col = DRUM_COLORS["pedal_hat"]
            if is_hat:
                draw.rounded_rectangle([px0, gy0 + 260, px1, gy0 + 345], radius=12,
                                       fill=(DRUM_BRIGHT["pedal_hat"] if is_now else h_col) + (255,),
                                       outline=(255, 255, 255, 245 if is_now else 110), width=3 if is_now else 1)
                draw_centered_text(draw, cx_s, gy0 + 302, "CHICK", get_font(16, True), (255, 255, 255, 255))
            else:
                draw.rounded_rectangle([px0, gy0 + 260, px1, gy0 + 345], radius=12, fill=(34, 40, 50, 255))

            draw_centered_text(draw, cx_s, gy1 - 32, trip_lbl[s], get_font(18, True),
                               (255, 255, 255, 240) if is_ride else DAW_MUTED + (190,))

        px_play = lerp(bx0, bx1, bar_frac)
        draw.line([(px_play, gy0 + 86), (px_play, gy1 - 18)], fill=(255, 255, 255, 225), width=4)

        draw.rounded_rectangle([390, 718, 1530, 788], radius=18, fill=(255, 255, 255, 245),
                               outline=DRUM_COLORS["ride"] + (200,), width=2)
        draw_centered_text(draw, W / 2.0, 753, "SKIP THE MIDDLE TRIPLET ON BEATS 2 & 4  =  INSTANT SWING BOUNCE",
                           get_font(22, True), INK_DARK + (255,))


def render_daw_sequencer(frame: Image.Image, draw: ImageDraw.ImageDraw, slide: SlideSpec, t: float):
    seg = get_active_segment(slide, t)
    pat = PATTERNS[seg.pattern_id] if seg else PATTERNS[slide.extra["pattern_id"]]
    seg_t0 = seg.t0 if seg else slide.t0
    show_vel = bool(slide.extra.get("show_velocity", True))

    # Optional Comparison Banner if slide switches pattern mid-scene
    switch_t = slide.extra.get("switch_t")
    if switch_t is not None:
        is_after = (t >= switch_t)
        pill_c = DRUM_COLORS["kick"] if is_after else INK_MUTED
        txt = "NOW: SYNCOPATED KICK (STEPS 1 • 8 • 11)" if is_after else "BEFORE: STRAIGHT MONEY BEAT (STEPS 1 • 9)"
        draw.rounded_rectangle([540, 172, 1380, 214], radius=16, fill=pill_c + (255,))
        draw_centered_text(draw, W / 2.0, 193, txt, get_font(19, True), (255, 255, 255, 255))
        y_top = 232
    else:
        y_top = 198

    draw_fl_sequencer_rack(
        draw, pat, t, seg_t0,
        x0=100, y0=y_top, x1=1820, y1=842,
        active_tracks=seg.active_tracks if seg else None,
        show_velocity=show_vel, compact=False,
    )


def render_drum_kit_stage(frame: Image.Image, draw: ImageDraw.ImageDraw, assets: Assets,
                          slide: SlideSpec, t: float, tracker: AudioTracker):
    seg = get_active_segment(slide, t)
    active_tr = seg.active_tracks if seg else None

    # Center-left / center drum kit with clean side-margin callouts
    callouts = slide.extra.get("callouts", [])
    kit_cx = 760.0 if callouts else W / 2.0
    kit_cy = 505.0
    draw_overhead_drum_kit(frame, draw, assets, tracker, t, kit_cx, kit_cy, scale=0.92,
                           active_highlight=None if callouts else active_tr)

    # Clean Callout Cards in Right Margin
    if callouts:
        cx0, cx1 = 1235, 1840
        for i, (inst_k, title_c, desc_c) in enumerate(callouts):
            is_on = (active_tr is None) or (inst_k in active_tr)
            cy_card = 295 + i * 168
            col = DRUM_COLORS.get(inst_k, (59, 130, 246))
            ev = tracker.last_hit(inst_k, t, max_age=0.28)
            pulse = 1.0 if (ev and is_on) else 0.0

            draw.rounded_rectangle([cx0 + 4, cy_card - 58 + 6, cx1 + 4, cy_card + 64 + 6],
                                   radius=20, fill=(15, 23, 42, 32 if is_on else 14))
            draw.rounded_rectangle([cx0, cy_card - 58, cx1, cy_card + 64],
                                   radius=20,
                                   fill=(255, 255, 255, 248 if is_on else 175),
                                   outline=col + ((255 if pulse else (210 if is_on else 90)),),
                                   width=4 if pulse else 2)
            # Color indicator dot
            draw.ellipse([cx0 + 26, cy_card - 16, cx0 + 62, cy_card + 20],
                         fill=col + (255 if is_on else 110,))
            draw.text((cx0 + 82, cy_card - 28), title_c, font=get_font(25, True),
                      fill=(INK_DARK if is_on else INK_MUTED) + (255,))
            draw.text((cx0 + 82, cy_card + 10), desc_c, font=get_font(19, False),
                      fill=INK_MUTED + (255 if is_on else 160,))


def render_split_daw_kit(frame: Image.Image, draw: ImageDraw.ImageDraw, assets: Assets,
                         slide: SlideSpec, t: float, tracker: AudioTracker):
    seg = get_active_segment(slide, t)
    pat = PATTERNS[seg.pattern_id] if seg else PATTERNS[slide.extra["pattern_id"]]
    seg_t0 = seg.t0 if seg else slide.t0

    # Top: Compact FL Studio Step Sequencer
    draw_fl_sequencer_rack(
        draw, pat, t, seg_t0,
        x0=150, y0=176, x1=1770, y1=468,
        active_tracks=seg.active_tracks if seg else None,
        show_velocity=False, compact=True,
    )

    # Bottom: Scaled Overhead Acoustic Drum Kit with generous breathing space
    draw_overhead_drum_kit(frame, draw, assets, tracker, t, cx=W / 2.0, cy=698.0, scale=0.60,
                           active_highlight=None)


def render_evolution_map(frame: Image.Image, draw: ImageDraw.ImageDraw, slide: SlideSpec, t: float):
    eras = slide.extra["eras"]
    card_w, card_h = 316, 460
    gap = 34
    total_w = len(eras) * card_w + (len(eras) - 1) * gap
    x_start = (W - total_w) / 2.0
    cy_card = 520.0

    # Horizontal DNA Connecting Spine
    draw.line([(x_start + card_w / 2.0, cy_card), (x_start + total_w - card_w / 2.0, cy_card)],
              fill=(203, 213, 225, 255), width=8)

    era_colors = {
        "ride": DRUM_COLORS["ride"],
        "kick": DRUM_COLORS["kick"],
        "snare": DRUM_COLORS["snare"],
        "boom": DRUM_COLORS["op_hat"],
        "808": DRUM_COLORS["808"],
    }

    for idx, (name, decade, c_key, desc, t0_e, t1_e) in enumerate(eras):
        cx = x_start + idx * (card_w + gap) + card_w / 2.0
        col = era_colors[c_key]
        is_now = (t0_e <= t < t1_e)
        visited = (t >= t0_e)
        y_lift = -20.0 if is_now else 0.0
        y0 = cy_card - card_h / 2.0 + y_lift
        y1 = cy_card + card_h / 2.0 + y_lift

        draw.rounded_rectangle([cx - card_w / 2 + 4, y0 + 10, cx + card_w / 2 + 4, y1 + 10],
                               radius=24, fill=(15, 23, 42, 48 if is_now else 22))
        draw.rounded_rectangle([cx - card_w / 2, y0, cx + card_w / 2, y1], radius=24,
                               fill=(255, 255, 255, 250 if visited else 210),
                               outline=col + ((255 if is_now else (160 if visited else 70)),),
                               width=4 if is_now else 2)

        # Header Band
        draw.rounded_rectangle([cx - card_w / 2 + 12, y0 + 14, cx + card_w / 2 - 12, y0 + 96],
                               radius=16, fill=col + (255 if visited else 120,))
        draw_centered_text(draw, cx, y0 + 42, decade, get_font(16, True), (255, 255, 255, 225))
        draw_centered_text(draw, cx, y0 + 70, name, get_font(28, True), (255, 255, 255, 255))

        # Mini Rhythmic Strip Visualization inside each Era Card
        strip_y = y0 + 215
        draw.rounded_rectangle([cx - card_w / 2 + 22, strip_y - 45, cx + card_w / 2 - 22, strip_y + 45],
                               radius=12, fill=DAW_BG + (255,))
        n_dots = 12 if name == "JAZZ" else 16
        dot_x0 = cx - card_w / 2 + 38
        dot_x1 = cx + card_w / 2 - 38
        for s in range(n_dots):
            dx = lerp(dot_x0, dot_x1, s / float(n_dots - 1))
            active_dot = (
                (name == "JAZZ" and s in (0, 3, 5, 6, 9, 11)) or
                (name == "ROCK" and s in (0, 4, 8, 12)) or
                (name == "FUNK" and s in (0, 3, 4, 6, 7, 10, 12, 15)) or
                (name == "BOOM BAP" and s in (0, 3, 4, 7, 10, 12)) or
                (name == "TRAP" and s in (0, 6, 8, 10, 13, 14, 15))
            )
            r_d = 7 if active_dot else 4
            draw.ellipse([dx - r_d, strip_y - r_d, dx + r_d, strip_y + r_d],
                         fill=col + (255,) if active_dot else (66, 74, 92, 255))

        # Key Innovation Text
        draw_centered_text(draw, cx, y0 + 320, "SIGNATURE", get_font(15, True), INK_MUTED + (255,))
        draw_centered_text(draw, cx, y0 + 356, desc, get_font(20, True), INK_DARK + (255,))

        if is_now:
            draw.rounded_rectangle([cx - 86, y1 - 46, cx + 86, y1 - 14], radius=12, fill=col + (255,))
            draw_centered_text(draw, cx, y1 - 30, "GROOVING NOW", get_font(14, True), (255, 255, 255, 255))


# ==============================================================================
# 9. MASTER FRAME ROUTER
# ==============================================================================
def find_slide(t: float) -> SlideSpec:
    for sl in SLIDES:
        if sl.t0 <= t < sl.t1:
            return sl
    return SLIDES[-1]


def render_frame(fi: int, assets: Assets, tracker: AudioTracker) -> Image.Image:
    t = fi / float(FPS)
    slide = find_slide(t)
    frame = assets.base_studio.copy()
    draw = ImageDraw.Draw(frame, "RGBA")

    draw_whisper_header(draw, slide, t, tracker, fi)

    if slide.template == "TITLE_CARD":
        render_title_card(frame, draw, slide, t, tracker)
    elif slide.template == "CONCEPT_GRID":
        render_concept_grid(frame, draw, slide, t)
    elif slide.template == "DAW_SEQUENCER":
        render_daw_sequencer(frame, draw, slide, t)
    elif slide.template == "DRUM_KIT_STAGE":
        render_drum_kit_stage(frame, draw, assets, slide, t, tracker)
    elif slide.template == "SPLIT_DAW_KIT":
        render_split_daw_kit(frame, draw, assets, slide, t, tracker)
    elif slide.template == "EVOLUTION_MAP":
        render_evolution_map(frame, draw, slide, t)

    draw_captions_and_progress(draw, t, slide.accent)
    return frame


# ==============================================================================
# 10. PARALLEL RENDERER & FFMPEG PIPELINE
# ==============================================================================
def _render_chunk_worker(args):
    chunk_idx, f0, f1, seg_path, events, energy, total_frames = args
    tracker = AudioTracker(total_frames, FPS)
    tracker.events = events
    for ev in events:
        tracker.events_by_inst.setdefault(ev.inst, []).append(ev)
    tracker.finalize_lookup()
    tracker.energy = energy
    assets = Assets()

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}",
        "-r", str(FPS),
        "-i", "pipe:0",
        "-an",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "17",
        "-threads", "2",
        "-pix_fmt", "yuv420p",
        "-video_track_timescale", "60000",
        seg_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for fi in range(f0, f1):
        im = render_frame(fi, assets, tracker)
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    err = proc.stderr.read() if proc.stderr else b""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"Chunk {chunk_idx} ffmpeg failed ({ret}):\n{err.decode(errors='ignore')}")
    return seg_path


def render_preview_stills(out_dir: str, use_tts: bool = False):
    """Exports 1 representative still PNG per slide for instant visual inspection."""
    os.makedirs(out_dir, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        _, tracker = build_full_audio(tmpdir, int(DURATION * FPS), FPS, use_tts=use_tts)
        assets = Assets()
        for sl in SLIDES:
            sample_t = sl.t0 + min(2.2, (sl.t1 - sl.t0) * 0.55)
            fi = int(round(sample_t * FPS))
            im = render_frame(fi, assets, tracker)
            im.save(os.path.join(out_dir, f"{sl.id}.png"))
        print(f"[Preview] Saved {len(SLIDES)} slide stills to {out_dir}")


def main():
    use_tts = True
    out_path = OUTPUT_MP4
    workers = min(8, os.cpu_count() or 1)
    preview_dir = None

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in ("-h", "--help"):
            print("Usage: python3 drum_patterns_masterclass.py [output.mp4] [--no-tts] [--single] [--workers N] [--preview-stills DIR]")
            return
        elif arg == "--no-tts":
            use_tts = False
        elif arg == "--single":
            workers = 1
        elif arg == "--preview-stills" and i + 1 < len(args):
            preview_dir = args[i + 1]
            i += 1
        elif arg == "--workers" and i + 1 < len(args):
            workers = max(1, int(args[i + 1]))
            i += 1
        elif arg.startswith("--workers="):
            workers = max(1, int(arg.split("=", 1)[1]))
        elif not arg.startswith("--") and arg.endswith(".mp4"):
            out_path = os.path.abspath(arg)
        i += 1

    if preview_dir:
        render_preview_stills(preview_dir, use_tts=False)
        return

    is_interactive = (
        "pyrepl" in sys.argv[0].lower()
        or not hasattr(sys.modules.get("__main__"), "__file__")
        or not os.path.isfile(sys.argv[0])
    )
    if is_interactive and workers > 1:
        print("[Notice] Interactive Python REPL detected; auto-switching to single-process rendering.")
        workers = 1

    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found on PATH! Please install ffmpeg.")

    total_frames = int(round(DURATION * FPS))
    t_start = time.time()
    print(f"=== Essential Drum Patterns Masterclass ({W}x{H} @ {FPS}fps, {DURATION:.1f}s, {workers} workers) ===")

    with tempfile.TemporaryDirectory() as tmpdir:
        print("[1/3] Synthesizing realistic drum kits, 808s, swing & voiceover...")
        wav_path, tracker = build_full_audio(tmpdir, total_frames, FPS, use_tts=use_tts)

        if workers <= 1:
            print("[2/3] Rendering single-process 1080p60 stream...")
            assets = Assets()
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
            for fi in range(total_frames):
                proc.stdin.write(render_frame(fi, assets, tracker).tobytes())
                if (fi + 1) % (FPS * 15) == 0 or fi == total_frames - 1:
                    pct = 100.0 * (fi + 1) / total_frames
                    print(f"    Frame {fi + 1}/{total_frames} ({pct:5.1f}%) | elapsed {time.time() - t_start:5.1f}s")
            proc.stdin.close()
            err = proc.stderr.read() if proc.stderr else b""
            if proc.wait() != 0:
                raise RuntimeError(err.decode(errors="ignore"))
        else:
            print(f"[2/3] Rendering {total_frames} frames across {workers} parallel CPU cores...")
            chunk_size = math.ceil(total_frames / workers)
            tasks = []
            for ci in range(workers):
                f0 = ci * chunk_size
                f1 = min(total_frames, (ci + 1) * chunk_size)
                if f0 < f1:
                    seg_p = os.path.join(tmpdir, f"seg_{ci:02d}.mp4")
                    tasks.append((ci, f0, f1, seg_p, tracker.events, tracker.energy, total_frames))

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
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )

    size_mb = os.path.getsize(out_path) / (1024.0 * 1024.0)
    print(f"\n[DONE] Saved Master Video: {out_path} ({size_mb:.2f} MB) in {time.time() - t_start:.1f}s!")


if __name__ == "__main__":
    main()

