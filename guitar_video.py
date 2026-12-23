#!/usr/bin/env python3
"""
THE CAGED SYSTEM - Pro YouTube 1080p 60fps Animated Explainer Generator
========================================================================
Luminous off-white studio background, vivid color-coded CAGED geometry,
real Karplus-Strong plucked guitar chord & solo synthesis, resilient TTS
(edge-tts -> macOS 'say' -> espeak fallback), and word-highlighted captions.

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
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor
from typing import List, Tuple, Dict, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

# ==============================================================================
# 1. CONFIGURATION & THEME
# ==============================================================================
W, H = 1920, 1080
FPS = 60
SR = 44100
DURATION = 64.0
TOTAL_FRAMES = int(round(DURATION * FPS))
OUTPUT_MP4 = os.path.join(os.getcwd(), "caged_pro_youtube_1080p60.mp4")

# Studio Palette
BG_TOP = (249, 250, 253)
BG_EDGE = (232, 239, 248)
INK_DARK = (15, 23, 42)
INK_MUTED = (100, 116, 139)
CARD_BORDER = (203, 213, 225)

# Fretboard Aesthetics
NECK_FILL = (251, 244, 231)
NECK_GRAIN = (242, 231, 212)
NUT_COLOR = (15, 23, 42)
FRET_WIRE = (148, 163, 184)
FRET_HIGHLIGHT = (241, 245, 249)
INLAY_COLOR = (222, 208, 185)
STRING_COLOR = (71, 85, 105)

# CAGED Signature Colors
CAGED_ORDER = ["C", "A", "G", "E", "D"]
SHAPE_COLORS: Dict[str, Tuple[int, int, int]] = {
    "C": (244, 63, 94),     # Coral Red
    "A": (245, 158, 11),    # Electric Amber
    "G": (16, 185, 129),    # Emerald Green
    "E": (37, 99, 235),     # Cobalt Blue
    "D": (124, 58, 237),    # Royal Violet
}
SHAPE_BRIGHT: Dict[str, Tuple[int, int, int]] = {
    "C": (253, 164, 175),
    "A": (252, 211, 77),
    "G": (110, 231, 183),
    "E": (147, 197, 253),
    "D": (196, 181, 253),
}

ACCENT_CYAN = (6, 182, 212)
ACCENT_GOLD = (234, 179, 8)

# ==============================================================================
# 2. MUSIC THEORY ENGINE
# ==============================================================================
OPEN_MIDI = [40, 45, 50, 55, 59, 64]
STRING_NAMES = ["E", "A", "D", "G", "B", "e"]


def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def fret_interval_label(string_idx: int, fret: int, root_pc: int = 0) -> str:
    pc = (OPEN_MIDI[string_idx] + fret - root_pc) % 12
    mapping = {0: "R", 2: "2", 4: "3", 7: "5", 9: "6"}
    return mapping.get(pc, str(pc))


C_SHAPES = [
    {
        "id": "C",
        "label": "C SHAPE",
        "frets": [-1, 3, 2, 0, 1, 0],
        "zone": (0, 3),
        "barre": None,
        "bridge_prev": [],
        "bridge_note": "Open C Anchor (Frets 0-3)",
        "pad_y": 8,
    },
    {
        "id": "A",
        "label": "A SHAPE",
        "frets": [-1, 3, 5, 5, 5, 3],
        "zone": (3, 5),
        "barre": (3, 1, 5),
        "bridge_prev": [(1, 3)],
        "bridge_note": "Shared Root: A-String Fret 3",
        "pad_y": 15,
    },
    {
        "id": "G",
        "label": "G SHAPE",
        "frets": [8, 7, 5, 5, 5, 8],
        "zone": (5, 8),
        "barre": (5, 2, 4),
        "bridge_prev": [(2, 5), (3, 5), (4, 5)],
        "bridge_note": "Shared Triad: Fret 5 (Strings 4-3-2)",
        "pad_y": 8,
    },
    {
        "id": "E",
        "label": "E SHAPE",
        "frets": [8, 10, 10, 9, 8, 8],
        "zone": (8, 10),
        "barre": (8, 0, 5),
        "bridge_prev": [(0, 8), (5, 8)],
        "bridge_note": "Shared Roots: Fret 8 (Low E & High e)",
        "pad_y": 15,
    },
    {
        "id": "D",
        "label": "D SHAPE",
        "frets": [-1, -1, 10, 12, 13, 12],
        "zone": (10, 13),
        "barre": None,
        "bridge_prev": [(2, 10)],
        "bridge_note": "Shared Root: D-String Fret 10",
        "pad_y": 8,
    },
    {
        "id": "C",
        "label": "C OCTAVE",
        "frets": [-1, 15, 14, 12, 13, 12],
        "zone": (12, 15),
        "barre": (12, 3, 5),
        "bridge_prev": [(3, 12), (4, 13), (5, 12)],
        "bridge_note": "Shared Top 3 Strings -> Loop Repeats!",
        "pad_y": 15,
    },
]

OPEN_DIAGRAMS = {
    "C": [-1, 3, 2, 0, 1, 0],
    "A": [-1, 0, 2, 2, 2, 0],
    "G": [3, 2, 0, 0, 0, 3],
    "E": [0, 2, 2, 1, 0, 0],
    "D": [-1, -1, 0, 2, 3, 2],
}
OPEN_ROOT_PCS = {"C": 0, "A": 9, "G": 7, "E": 4, "D": 2}

PENTATONIC_LICK = [
    (1, 3),   # C3
    (1, 5),   # D3
    (2, 5),   # G3
    (3, 5),   # C4
    (3, 7),   # D4
    (4, 5),   # E4
    (4, 8),   # G4
    (5, 5),   # A4
    (5, 8),   # C5
    (5, 10),  # D5
    (5, 12),  # E5
]

# ==============================================================================
# 3. TIMELINE & CAPTIONS
# ==============================================================================
@dataclass
class CaptionCue:
    t0: float
    t1: float
    text: str
    accent: str
    highlight_words: List[int]


CAPTIONS: List[CaptionCue] = [
    CaptionCue(0.15, 2.55, "Five beginner chords.", "C", [0, 2]),
    CaptionCue(2.75, 5.30, "Control the ENTIRE neck.", "E", [2, 3]),
    CaptionCue(5.60, 8.35, "Stop memorizing random dots.", "C", [0, 2, 3]),
    CaptionCue(8.55, 11.30, "You already know the code.", "G", [1, 4]),
    CaptionCue(11.65, 14.65, "Just spell C-A-G-E-D.", "A", [2]),
    CaptionCue(14.90, 17.80, "Every shape locks together.", "D", [2, 3]),
    CaptionCue(18.25, 22.45, "Start here: C shape.", "C", [2, 3]),
    CaptionCue(22.95, 27.65, "Same root. Now A shape.", "A", [1, 3, 4]),
    CaptionCue(28.15, 32.85, "Share fret five. G shape.", "G", [2, 3, 4]),
    CaptionCue(33.35, 38.05, "Anchor fret eight. E shape.", "E", [2, 3, 4]),
    CaptionCue(38.55, 42.85, "Lock fret ten. D shape.", "D", [2, 3, 4]),
    CaptionCue(43.35, 46.25, "Then C repeats. Forever.", "C", [1, 2, 3]),
    CaptionCue(46.75, 52.65, "New key? Slide the whole train.", "E", [2, 4, 5]),
    CaptionCue(53.20, 59.65, "Add two notes. Solo anywhere.", "G", [1, 2, 3, 4]),
    CaptionCue(60.15, 63.65, "Five shapes. Infinite freedom.", "D", [0, 1, 2, 3]),
]

ACT4_SCHEDULE = [
    (18.0, 22.8, 0),
    (22.8, 28.0, 1),
    (28.0, 33.2, 2),
    (33.2, 38.4, 3),
    (38.4, 43.2, 4),
    (43.2, 46.5, 5),
]

# ==============================================================================
# 4. EASING & FRETBOARD GEOMETRY
# ==============================================================================
def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else (hi if v > hi else v)


def ease_in_out_cubic(x: float) -> float:
    x = clamp(x)
    return 4.0 * x * x * x if x < 0.5 else 1.0 - ((-2.0 * x + 2.0) ** 3) / 2.0


def ease_out_back(x: float) -> float:
    x = clamp(x)
    c1 = 1.70158
    c3 = c1 + 1.0
    return 1.0 + c3 * ((x - 1.0) ** 3) + c1 * ((x - 1.0) ** 2)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


NECK_X0 = 148
NECK_X1 = 1796
NUT_OPEN_X = 114
NECK_Y0 = 398
NECK_Y1 = 738
STRING_YS = [700, 647, 594, 541, 488, 435]
STRING_THICK = [5.2, 4.4, 3.8, 3.1, 2.5, 2.1]


def build_fret_wires(num_frets: int = 15) -> List[float]:
    geo_pos = [0.0]
    acc = 0.0
    for f in range(1, num_frets + 1):
        acc += 2.0 ** (-f / 12.0)
        geo_pos.append(acc)
    geo_pos = [g / acc for g in geo_pos]
    return [
        NECK_X0 + (0.74 * (f / float(num_frets)) + 0.26 * geo_pos[f]) * (NECK_X1 - NECK_X0)
        for f in range(num_frets + 1)
    ]


FRET_WIRES = build_fret_wires(15)


def fret_center_x(fret: float) -> float:
    if fret <= 0.0:
        return NUT_OPEN_X + fret * 28.0
    f_lo = int(math.floor(fret))
    frac = fret - f_lo
    if f_lo >= 15:
        return 0.5 * (FRET_WIRES[14] + FRET_WIRES[15]) + (fret - 15.0) * 78.0
    c0 = 0.5 * (FRET_WIRES[max(0, f_lo - 1)] + FRET_WIRES[f_lo]) if f_lo >= 1 else NUT_OPEN_X
    c1 = 0.5 * (FRET_WIRES[f_lo] + FRET_WIRES[min(15, f_lo + 1)])
    return lerp(c0, c1, frac)


# ==============================================================================
# 5. FONT DISCOVERY & CACHED TEXT HELPERS
# ==============================================================================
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


def get_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    size = max(8, int(size))
    key = (bold, size)
    if key not in _FONT_CACHE:
        path = FONT_BOLD_PATH if bold else FONT_REG_PATH
        _FONT_CACHE[key] = ImageFont.truetype(path, size) if path else ImageFont.load_default()
    return _FONT_CACHE[key]


_BBOX_CACHE: Dict[Tuple[int, str], Tuple[int, int, int, int]] = {}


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
# 6. AUDIO SYNTHESIS & RESILIENT TTS
# ==============================================================================
class AudioTracker:
    def __init__(self):
        self.events: List[Tuple[float, int, Tuple[int, int, int]]] = []
        self.spectrum_bins = np.zeros((TOTAL_FRAMES, 18), dtype=np.float32)

    def register(self, t: float, string_idx: int, rgb: Tuple[int, int, int]):
        self.events.append((t, string_idx, rgb))


def synth_karplus_strong(freq_hz: float, dur: float, amp: float = 0.25,
                         brightness: float = 0.65, pick_pos: float = 0.24) -> np.ndarray:
    n_samples = int(dur * SR)
    if n_samples < 32 or freq_hz <= 20.0:
        return np.zeros(max(1, n_samples), dtype=np.float32)

    period_f = SR / freq_hz - (1.0 - brightness)
    N = max(2, int(math.floor(period_f)))
    frac = period_f - N

    rng = np.random.default_rng(int(freq_hz * 100) + n_samples)
    noise = rng.uniform(-1.0, 1.0, N).astype(np.float64)
    for _ in range(2):
        noise = 0.5 * noise + 0.5 * np.roll(noise, 1)
    comb_shift = max(1, int(round(pick_pos * N)))
    noise = noise - 0.55 * np.roll(noise, comb_shift)
    noise *= np.hanning(N) * 0.4 + 0.6

    out = np.zeros(n_samples, dtype=np.float64)
    buf = noise.copy()
    decay = 0.9945 if freq_hz < 180 else (0.9925 if freq_hz < 350 else 0.9895)
    b0 = brightness
    b1 = 1.0 - b0

    idx = 0
    while idx < n_samples:
        take = min(N, n_samples - idx)
        filtered = decay * (b0 * buf + b1 * np.roll(buf, 1))
        out[idx:idx + take] = filtered[:take]
        buf = (1.0 - frac) * filtered + frac * np.roll(filtered, 1)
        idx += take

    fade_len = min(int(0.08 * SR), n_samples // 3)
    if fade_len > 1:
        out[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)
    atk = min(int(0.004 * SR), n_samples)
    if atk > 1:
        out[:atk] *= np.linspace(0.0, 1.0, atk)

    peak = np.max(np.abs(out)) + 1e-8
    return (out / peak * amp).astype(np.float32)


def add_stereo(mix_l: np.ndarray, mix_r: np.ndarray, sig: np.ndarray,
               t_start: float, pan: float = 0.0):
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


def synth_pop_fx(dur: float = 0.09, freq_start: float = 520.0,
                 freq_end: float = 980.0, amp: float = 0.12) -> np.ndarray:
    n = int(dur * SR)
    t = np.linspace(0, dur, n, endpoint=False)
    phase = 2.0 * np.pi * np.cumsum(np.linspace(freq_start, freq_end, n)) / SR
    env = np.exp(-t * 42.0) * np.minimum(1.0, t / 0.004)
    return (np.sin(phase) * env * amp).astype(np.float32)


def synth_whoosh_fx(dur: float = 0.55, amp: float = 0.11) -> np.ndarray:
    n = int(dur * SR)
    t = np.linspace(0, dur, n, endpoint=False)
    rng = np.random.default_rng(77)
    noise = rng.normal(0, 1, n)
    smooth = np.convolve(noise, np.ones(18) / 18.0, mode="same")
    env = np.sin(np.pi * t / dur) ** 1.6
    tone = 0.25 * np.sin(2.0 * np.pi * np.cumsum(np.linspace(140, 320, n)) / SR)
    return ((smooth * 0.45 + tone) * env * amp).astype(np.float32)


def synth_chime(freq: float, dur: float = 0.45, amp: float = 0.10) -> np.ndarray:
    n = int(dur * SR)
    t = np.linspace(0, dur, n, endpoint=False)
    sig = np.sin(2.0 * np.pi * freq * t) + 0.35 * np.sin(4.0 * np.pi * freq * t)
    env = np.exp(-t * 7.5) * np.minimum(1.0, t / 0.006)
    return (sig * env * amp).astype(np.float32)


def strum_chord(mix_l: np.ndarray, mix_r: np.ndarray, tracker: AudioTracker,
                t0: float, frets: List[int], shape_id: str,
                dur: float = 1.9, stagger: float = 0.028, amp: float = 0.22,
                fret_shift: int = 0):
    rgb = SHAPE_COLORS[shape_id]
    active = [(s, f + fret_shift) for s, f in enumerate(frets) if f >= 0]
    for k, (s, f) in enumerate(active):
        t_note = t0 + k * stagger
        hz = midi_to_hz(OPEN_MIDI[s] + f)
        sig = synth_karplus_strong(hz, dur, amp=amp, brightness=0.54 + 0.05 * s)
        add_stereo(mix_l, mix_r, sig, t_note, pan=lerp(-0.35, 0.35, s / 5.0))
        tracker.register(t_note, s, rgb)


def generate_single_tts(text: str, out_wav: str, tmpdir: str, idx: int) -> bool:
    """Tries Edge-TTS -> macOS 'say' -> espeak in priority order."""
    # 1. Try edge-tts CLI or module
    try:
        mp3_path = os.path.join(tmpdir, f"tts_{idx}.mp3")
        ok_edge = False
        try:
            import edge_tts

            async def _gen():
                comm = edge_tts.Communicate(text, "en-US-AndrewNeural", rate="+6%")
                await comm.save(mp3_path)

            asyncio.run(_gen())
            ok_edge = os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 300
        except Exception:
            if shutil.which("edge-tts"):
                subprocess.run(
                    ["edge-tts", "--voice", "en-US-AndrewNeural", "--rate=+6%",
                     "--text", text, "--write-media", mp3_path],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8
                )
                ok_edge = os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 300

        if ok_edge:
            subprocess.run(
                ["ffmpeg", "-y", "-i", mp3_path, "-ac", "1", "-ar", str(SR), out_wav],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            if os.path.exists(out_wav) and os.path.getsize(out_wav) > 1000:
                return True
    except Exception:
        pass

    # 2. Resilient macOS native fallback: 'say'
    if shutil.which("say"):
        try:
            aiff_path = os.path.join(tmpdir, f"tts_{idx}.aiff")
            subprocess.run(["say", "-r", "195", "-o", aiff_path, text], check=True, timeout=8)
            subprocess.run(
                ["ffmpeg", "-y", "-i", aiff_path, "-ac", "1", "-ar", str(SR), out_wav],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            if os.path.exists(out_wav) and os.path.getsize(out_wav) > 1000:
                return True
        except Exception:
            pass

    # 3. Linux fallback: espeak-ng / espeak
    espeak = shutil.which("espeak-ng") or shutil.which("espeak")
    if espeak:
        try:
            subprocess.run([espeak, "-s", "168", "-w", out_wav, text], check=True, timeout=8)
            if os.path.exists(out_wav) and os.path.getsize(out_wav) > 1000:
                return True
        except Exception:
            pass

    return False


def try_generate_tts_clips(captions: List[CaptionCue], tmpdir: str) -> Dict[int, np.ndarray]:
    clips: Dict[int, np.ndarray] = {}
    print(f"[TTS] Synthesizing {len(captions)} voiceover cues (Edge-TTS / macOS 'say' / espeak)...")

    for idx, cue in enumerate(captions):
        wav_path = os.path.join(tmpdir, f"tts_{idx}_44k.wav")
        if generate_single_tts(cue.text, wav_path, tmpdir, idx):
            try:
                with wave.open(wav_path, "rb") as wf:
                    raw = wf.readframes(wf.getnframes())
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

                slot = max(0.8, (cue.t1 - cue.t0) - 0.15)
                cur_dur = len(arr) / float(SR)
                if cur_dur > slot and cur_dur > 0.1:
                    factor = min(1.45, cur_dur / slot)
                    fit_path = os.path.join(tmpdir, f"tts_{idx}_fit.wav")
                    subprocess.run(
                        ["ffmpeg", "-y", "-i", wav_path, "-af", f"atempo={factor:.3f}", fit_path],
                        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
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


def build_full_audio(tmpdir: str, use_tts: bool = True) -> Tuple[str, AudioTracker]:
    n_total = int((DURATION + 0.5) * SR)
    mix_l = np.zeros(n_total, dtype=np.float32)
    mix_r = np.zeros(n_total, dtype=np.float32)
    tracker = AudioTracker()

    # ACT 1
    for t_h, shape in zip([0.25, 0.72, 1.19, 1.66, 2.13], C_SHAPES[:5]):
        strum_chord(mix_l, mix_r, tracker, t_h, shape["frets"], shape["id"], dur=1.25, stagger=0.022, amp=0.19)
        add_stereo(mix_l, mix_r, synth_pop_fx(0.08, 480, 920, 0.08), t_h - 0.02)
    add_stereo(mix_l, mix_r, synth_whoosh_fx(0.75, 0.10), 2.75)
    strum_chord(mix_l, mix_r, tracker, 3.05, C_SHAPES[3]["frets"], "E", dur=2.2, stagger=0.045, amp=0.22)

    # ACT 2
    add_stereo(mix_l, mix_r, synth_pop_fx(0.10, 260, 140, 0.10), 5.65)
    add_stereo(mix_l, mix_r, synth_whoosh_fx(0.55, 0.09), 7.80)
    for t_c, letter in zip([8.55, 9.10, 9.65, 10.20, 10.75], CAGED_ORDER):
        strum_chord(mix_l, mix_r, tracker, t_c, OPEN_DIAGRAMS[letter], letter, dur=0.95, stagger=0.02, amp=0.18)

    # ACT 3
    for i, _ in enumerate(CAGED_ORDER):
        add_stereo(mix_l, mix_r, synth_chime(midi_to_hz(60 + [0, 2, 4, 7, 9][i]), 0.35, 0.11), 11.75 + i * 0.52)
    add_stereo(mix_l, mix_r, synth_whoosh_fx(0.85, 0.10), 14.95)
    for i, shape in enumerate(C_SHAPES[:5]):
        strum_chord(mix_l, mix_r, tracker, 15.30 + i * 0.42, shape["frets"], shape["id"], dur=0.9, stagger=0.018, amp=0.15)

    # ACT 4
    for t0, t1, idx in ACT4_SCHEDULE:
        shape = C_SHAPES[idx]
        sid = shape["id"]
        if idx > 0:
            add_stereo(mix_l, mix_r, synth_chime(1046.5, 0.40, 0.11), t0 + 0.12)
        strum_chord(mix_l, mix_r, tracker, t0 + 0.45, shape["frets"], sid, dur=2.6, stagger=0.032, amp=0.23)
        active = [(s, f) for s, f in enumerate(shape["frets"]) if f >= 0]
        for k, (s, f) in enumerate(active):
            t_n = t0 + 1.85 + k * 0.24
            if t_n < t1 - 0.35:
                sig = synth_karplus_strong(midi_to_hz(OPEN_MIDI[s] + f), 1.0, amp=0.19, brightness=0.68)
                add_stereo(mix_l, mix_r, sig, t_n, pan=lerp(-0.3, 0.3, s / 5.0))
                tracker.register(t_n, s, SHAPE_COLORS[sid])

    # ACT 5
    strum_chord(mix_l, mix_r, tracker, 46.85, C_SHAPES[0]["frets"], "C", dur=1.4, stagger=0.024, amp=0.20, fret_shift=0)
    add_stereo(mix_l, mix_r, synth_whoosh_fx(0.75, 0.12), 48.20)
    strum_chord(mix_l, mix_r, tracker, 49.15, C_SHAPES[0]["frets"], "C", dur=1.5, stagger=0.025, amp=0.21, fret_shift=2)
    strum_chord(mix_l, mix_r, tracker, 50.35, C_SHAPES[1]["frets"], "A", dur=1.5, stagger=0.025, amp=0.21, fret_shift=2)
    strum_chord(mix_l, mix_r, tracker, 51.45, C_SHAPES[3]["frets"], "E", dur=1.7, stagger=0.025, amp=0.22, fret_shift=2)

    # ACT 6
    strum_chord(mix_l, mix_r, tracker, 53.30, C_SHAPES[1]["frets"], "A", dur=3.4, stagger=0.03, amp=0.15)
    strum_chord(mix_l, mix_r, tracker, 56.50, C_SHAPES[3]["frets"], "E", dur=3.2, stagger=0.03, amp=0.15)
    for i, (s, f) in enumerate(PENTATONIC_LICK):
        t_n = 54.15 + i * 0.43
        dur_n = 1.65 if i == len(PENTATONIC_LICK) - 1 else 0.72
        sig = synth_karplus_strong(midi_to_hz(OPEN_MIDI[s] + f), dur_n, amp=0.27, brightness=0.82, pick_pos=0.18)
        add_stereo(mix_l, mix_r, sig, t_n, pan=0.05)
        col = SHAPE_COLORS["A"] if f <= 5 else (SHAPE_COLORS["G"] if f <= 8 else (SHAPE_COLORS["E"] if f <= 10 else SHAPE_COLORS["D"]))
        tracker.register(t_n, s, col)

    # ACT 7
    strum_chord(mix_l, mix_r, tracker, 60.35, C_SHAPES[0]["frets"], "C", dur=3.5, stagger=0.035, amp=0.19)
    strum_chord(mix_l, mix_r, tracker, 61.10, C_SHAPES[3]["frets"], "E", dur=2.9, stagger=0.04, amp=0.20)
    add_stereo(mix_l, mix_r, synth_chime(1046.5, 0.8, 0.08), 61.10)

    # Stereo Reverb
    wet_l = np.zeros_like(mix_l)
    wet_r = np.zeros_like(mix_r)
    for delay_ms, g in [(29, 0.16), (47, 0.12), (79, 0.09), (123, 0.06)]:
        d = int(delay_ms * SR / 1000)
        wet_l[d:] += mix_r[:-d] * g
        wet_r[d:] += mix_l[:-d] * g
    mix_l += wet_l
    mix_r += wet_r

    # Mix TTS / Voice Cues
    tts_clips = try_generate_tts_clips(CAPTIONS, tmpdir) if use_tts else {}
    if tts_clips:
        duck = np.ones(n_total, dtype=np.float32)
        for idx, arr in tts_clips.items():
            i0 = int(CAPTIONS[idx].t0 * SR)
            i1 = min(n_total, i0 + len(arr))
            if i1 > i0:
                duck[i0:i1] = 0.48
        k = int(0.06 * SR)
        duck = np.convolve(duck, np.ones(k, dtype=np.float32) / k, mode="same")
        mix_l *= duck
        mix_r *= duck
        for idx, arr in tts_clips.items():
            add_stereo(mix_l, mix_r, arr * 0.95, CAPTIONS[idx].t0, pan=0.0)
    else:
        for cue in CAPTIONS:
            add_stereo(mix_l, mix_r, synth_pop_fx(0.055, 620, 740, 0.042), cue.t0, pan=0.0)

    mono_energy = 0.5 * (np.abs(mix_l[:TOTAL_FRAMES * (SR // FPS)]) + np.abs(mix_r[:TOTAL_FRAMES * (SR // FPS)]))
    hop = SR // FPS
    for fi in range(TOTAL_FRAMES):
        chunk = mono_energy[fi * hop:(fi + 1) * hop]
        rms = float(np.sqrt(np.mean(chunk * chunk))) if len(chunk) else 0.0
        for b in range(18):
            phase_w = 0.55 + 0.45 * math.sin(fi * 0.25 + b * 0.65)
            tracker.spectrum_bins[fi, b] = clamp(rms * 4.5 * phase_w, 0.06, 1.0)

    mix_l = np.tanh(mix_l * 0.92) * 0.92
    mix_r = np.tanh(mix_r * 0.92) * 0.92
    pcm = np.clip(np.stack([mix_l, mix_r], axis=1) * 32767.0, -32767, 32767).astype(np.int16)

    wav_out = os.path.join(tmpdir, "master_audio.wav")
    with wave.open(wav_out, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return wav_out, tracker


# ==============================================================================
# 7. PRE-RENDERED SPRITES & STATIC STUDIO ASSETS
# ==============================================================================
def make_dot_sprite(radius: int, fill_rgb: Tuple[int, int, int],
                    border_rgb: Tuple[int, int, int] = (255, 255, 255),
                    label: str = "", is_root: bool = False,
                    ring_only: bool = False) -> Image.Image:
    S = 3
    pad = 14
    size = (radius * 2 + pad * 2) * S
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    cx = cy = size / 2.0
    r = radius * S

    sh = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ds = ImageDraw.Draw(sh)
    sh_alpha = 72 if not ring_only else 42
    ds.ellipse([cx - r - 4, cy - r + 4, cx + r + 4, cy + r + 12],
               fill=(fill_rgb[0], fill_rgb[1], fill_rgb[2], sh_alpha))
    sh = sh.filter(ImageFilter.GaussianBlur(radius=6 * S // 2))
    im.alpha_composite(sh)

    d = ImageDraw.Draw(im)
    if ring_only:
        d.ellipse([cx - r, cy - r, cx + r, cy + r],
                  fill=(255, 255, 255, 238), outline=fill_rgb + (255,), width=4 * S)
    elif is_root:
        d.ellipse([cx - r - 3 * S, cy - r - 3 * S, cx + r + 3 * S, cy + r + 3 * S], fill=INK_DARK + (255,))
        d.ellipse([cx - r, cy - r, cx + r, cy + r],
                  fill=fill_rgb + (255,), outline=(255, 255, 255, 255), width=2 * S)
    else:
        d.ellipse([cx - r, cy - r, cx + r, cy + r],
                  fill=fill_rgb + (255,), outline=border_rgb + (255,), width=3 * S)

    if label:
        fnt = get_font(int(radius * 1.05 * S), bold=True)
        txt_col = INK_DARK if ring_only else (255, 255, 255)
        draw_centered_text(d, cx, cy, label, fnt, txt_col + (255,))

    target = radius * 2 + pad * 2
    return im.resize((target, target), Image.Resampling.LANCZOS)


def build_static_studio_and_neck() -> Image.Image:
    y, x = np.ogrid[:H, :W]
    cx, cy = W * 0.5, H * 0.44
    dist = np.clip(np.sqrt(((x - cx) / (W * 0.6)) ** 2 + ((y - cy) / (H * 0.6)) ** 2), 0.0, 1.3)
    bg = np.zeros((H, W, 3), dtype=np.uint8)
    for c in range(3):
        bg[..., c] = np.clip(BG_TOP[c] + (BG_EDGE[c] - BG_TOP[c]) * (dist ** 1.4), 0, 255).astype(np.uint8)
    bg[::36, ::36] = np.array([216, 224, 236], dtype=np.uint8)
    base = Image.fromarray(bg, "RGB").convert("RGBA")

    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ds = ImageDraw.Draw(shadow)
    ds.rounded_rectangle([82, NECK_Y0 + 12, NECK_X1 + 26, NECK_Y1 + 24], radius=24, fill=(15, 23, 42, 42))
    base.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(radius=18)))

    d = ImageDraw.Draw(base, "RGBA")
    d.rounded_rectangle([78, NECK_Y0, NECK_X1 + 22, NECK_Y1],
                         radius=20, fill=(255, 255, 255, 245), outline=CARD_BORDER + (255,), width=2)
    d.rounded_rectangle([NECK_X0 - 6, NECK_Y0 + 6, NECK_X1 + 16, NECK_Y1 - 6],
                         radius=14, fill=NECK_FILL + (255,))

    for gy in range(NECK_Y0 + 18, NECK_Y1 - 12, 11):
        d.line([(NECK_X0, gy), (NECK_X1 + 12, gy)], fill=NECK_GRAIN + (120,), width=2)

    mid_y = 0.5 * (NECK_Y0 + NECK_Y1)
    for f in [3, 5, 7, 9, 12, 15]:
        fx = fret_center_x(f)
        if f == 12:
            for dy in (-68, 68):
                d.ellipse([fx - 12, mid_y + dy - 12, fx + 12, mid_y + dy + 12],
                          fill=INLAY_COLOR + (235,), outline=(203, 186, 160, 255), width=2)
        else:
            d.ellipse([fx - 12, mid_y - 12, fx + 12, mid_y + 12],
                      fill=INLAY_COLOR + (235,), outline=(203, 186, 160, 255), width=2)

    for f in range(1, 16):
        wx = FRET_WIRES[f]
        d.line([(wx, NECK_Y0 + 8), (wx, NECK_Y1 - 8)], fill=FRET_WIRE + (255,), width=4)
        d.line([(wx - 1, NECK_Y0 + 8), (wx - 1, NECK_Y1 - 8)], fill=FRET_HIGHLIGHT + (220,), width=2)

    nx = FRET_WIRES[0]
    d.rounded_rectangle([nx - 7, NECK_Y0 + 5, nx + 7, NECK_Y1 - 5], radius=4, fill=NUT_COLOR + (255,))

    f_str = get_font(20, bold=True)
    for s in range(6):
        sy = STRING_YS[s]
        d.rounded_rectangle([42, sy - 16, 74, sy + 16], radius=8,
                            fill=(241, 245, 249, 255), outline=(203, 213, 225, 255), width=2)
        draw_centered_text(d, 58, sy, STRING_NAMES[s], f_str, INK_DARK + (255,))

    f_num = get_font(20, bold=True)
    for f in range(0, 16):
        fx = fret_center_x(f)
        if f in (0, 3, 5, 7, 9, 12, 15):
            col_bg = INK_DARK if f in (0, 12) else (226, 232, 240)
            col_fg = (255, 255, 255) if f in (0, 12) else INK_DARK
            d.rounded_rectangle([fx - 20, NECK_Y1 + 12, fx + 20, NECK_Y1 + 42], radius=10, fill=col_bg + (255,))
            draw_centered_text(d, fx, NECK_Y1 + 27, str(f), f_num, col_fg + (255,))
        else:
            draw_centered_text(d, fx, NECK_Y1 + 27, str(f), f_num, INK_MUTED + (255,))

    return base.convert("RGB")


class Assets:
    def __init__(self):
        self.base_bg = build_static_studio_and_neck()
        self.sprites: Dict[Tuple, Image.Image] = {}
        for sid, rgb in SHAPE_COLORS.items():
            for lbl in ["", "R", "3", "5"]:
                is_r = (lbl == "R")
                rad = 22 if is_r else 18
                self.sprites[(sid, lbl, is_r, False)] = make_dot_sprite(rad, rgb, label=lbl, is_root=is_r)
            self.sprites[(sid, "2", False, True)] = make_dot_sprite(17, rgb, label="2", ring_only=True)
            self.sprites[(sid, "6", False, True)] = make_dot_sprite(17, rgb, label="6", ring_only=True)
        self.sprites[("GREY", "", False, False)] = make_dot_sprite(14, (148, 163, 184), label="")

    def stamp_dot(self, frame: Image.Image, cx: float, cy: float, key: Tuple, scale: float = 1.0):
        if scale <= 0.04:
            return
        sp = self.sprites[key]
        if abs(scale - 1.0) > 0.03:
            nw = max(4, int(round(sp.width * scale)))
            nh = max(4, int(round(sp.height * scale)))
            sp = sp.resize((nw, nh), Image.Resampling.BILINEAR)
        frame.paste(sp, (int(round(cx - sp.width / 2.0)), int(round(cy - sp.height / 2.0))), sp)


# ==============================================================================
# 8. VISUAL OVERLAYS & CAPTIONS
# ==============================================================================
def draw_header(draw: ImageDraw.ImageDraw, fi: int, active_letter: Optional[str],
                key_label: str, tracker: AudioTracker, highlight_all: bool = False):
    draw.rounded_rectangle([62, 30, 560, 126], radius=22, fill=(255, 255, 255, 242),
                           outline=CARD_BORDER + (255,), width=2)
    draw.rounded_rectangle([78, 46, 92, 110], radius=6, fill=SHAPE_COLORS[active_letter or "C"] + (255,))
    draw.text((110, 44), "THE CAGED SYSTEM", font=get_font(31, True), fill=INK_DARK + (255,))
    draw.text((110, 84), "1 PATTERN  •  ENTIRE FRETBOARD", font=get_font(17, True), fill=INK_MUTED + (255,))

    cx_start, step = 665, 148
    draw.line([(cx_start, 78), (cx_start + 4 * step, 78)], fill=(203, 213, 225, 255), width=6)
    for i, letter in enumerate(CAGED_ORDER):
        lx = cx_start + i * step
        col = SHAPE_COLORS[letter]
        is_act = highlight_all or (active_letter == letter)
        rad = 38 if is_act else 30
        if is_act:
            draw.ellipse([lx - rad - 8, 78 - rad - 8, lx + rad + 8, 78 + rad + 8], fill=col + (55,))
            draw.ellipse([lx - rad, 78 - rad, lx + rad, 78 + rad],
                         fill=col + (255,), outline=INK_DARK + (255,), width=3)
            draw_centered_text(draw, lx, 78, letter, get_font(36, True), (255, 255, 255, 255))
        else:
            draw.ellipse([lx - rad, 78 - rad, lx + rad, 78 + rad],
                         fill=(255, 255, 255, 250), outline=col + (210,), width=4)
            draw_centered_text(draw, lx, 78, letter, get_font(28, True), col + (255,))

    draw.rounded_rectangle([1385, 30, 1858, 126], radius=22, fill=(255, 255, 255, 242),
                           outline=CARD_BORDER + (255,), width=2)
    draw.text((1412, 42), "ACTIVE KEY", font=get_font(15, True), fill=INK_MUTED + (255,))
    draw.text((1412, 66), key_label, font=get_font(29, True), fill=INK_DARK + (255,))

    bins = tracker.spectrum_bins[min(fi, TOTAL_FRAMES - 1)]
    bar_col = SHAPE_COLORS[active_letter or "E"]
    for b in range(16):
        bh = int(6 + bins[b] * 48)
        bx = 1656 + b * 11
        draw.rounded_rectangle([bx, 104 - bh, bx + 7, 104], radius=3, fill=bar_col + (225,))


def draw_strings(draw: ImageDraw.ImageDraw, t: float, tracker: AudioTracker):
    active_pluck: Dict[int, Tuple[float, Tuple[int, int, int]]] = {}
    for ev_t, s_idx, rgb in tracker.events:
        dt = t - ev_t
        if 0.0 <= dt <= 0.85:
            if s_idx not in active_pluck or dt < active_pluck[s_idx][0]:
                active_pluck[s_idx] = (dt, rgb)

    for s in range(6):
        sy = STRING_YS[s]
        thick = STRING_THICK[s]
        if s in active_pluck:
            dt, rgb = active_pluck[s]
            amp = 7.5 * math.exp(-dt * 4.5)
            pts_glow, pts_core = [], []
            for k in range(30):
                u = k / 29.0
                px = lerp(NUT_OPEN_X, NECK_X1 + 10, u)
                dy = amp * math.sin(math.pi * u) * math.sin(dt * 95.0 + u * 6.0)
                pts_glow.append((px, sy + dy))
                pts_core.append((px, sy + dy * 0.65))
            draw.line(pts_glow, fill=rgb + (90,), width=int(thick + 7))
            draw.line(pts_core, fill=rgb + (245,), width=max(2, int(round(thick))))
        else:
            draw.line([(82, sy), (NECK_X1 + 12, sy)], fill=STRING_COLOR + (230,), width=max(2, int(round(thick))))


def draw_mini_chord_card(draw: ImageDraw.ImageDraw, cx: float, cy: float,
                         title: str, frets: List[int], shape_id: str,
                         scale: float = 1.0, active: bool = True):
    if scale < 0.25:
        return
    w = max(54, int(162 * scale))
    h = max(54, int(156 * scale))
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    col = SHAPE_COLORS[shape_id]
    pad = max(4, int(10 * scale))
    hh = max(14, int(28 * scale))

    draw.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=max(6, int(16 * scale)),
                           fill=(255, 255, 255, 250 if active else 220),
                           outline=col + (255 if active else 140,), width=3 if active else 2)
    draw.rounded_rectangle([x0 + pad, y0 + max(4, int(8 * scale)), x0 + w - pad, y0 + max(4, int(8 * scale)) + hh],
                           radius=max(4, int(9 * scale)), fill=col + (255,))
    draw_centered_text(draw, cx, y0 + max(4, int(8 * scale)) + hh * 0.5, title,
                       get_font(int(17 * scale), True), (255, 255, 255, 255))

    gx0, gx1 = x0 + max(12, int(30 * scale)), x0 + w - max(12, int(30 * scale))
    gy0, gy1 = y0 + max(24, int(52 * scale)), y0 + h - max(8, int(18 * scale))
    if gx1 <= gx0 + 8 or gy1 <= gy0 + 8:
        return

    draw.line([(gx0, gy0), (gx1, gy0)], fill=INK_DARK + (255,), width=max(2, int(4 * scale)))
    for k in range(1, 5):
        fy = lerp(gy0, gy1, k / 4.0)
        draw.line([(gx0, fy), (gx1, fy)], fill=(203, 213, 225, 255), width=max(1, int(2 * scale)))
    for s in range(6):
        sx = lerp(gx0, gx1, s / 5.0)
        draw.line([(sx, gy0), (sx, gy1)], fill=(148, 163, 184, 255), width=max(1, int(2 * scale)))

    root_pc = OPEN_ROOT_PCS.get(shape_id, 0)
    r_dot = max(3, int(6 * scale))
    for s, f in enumerate(frets):
        sx = lerp(gx0, gx1, s / 5.0)
        if f < 0:
            draw_centered_text(draw, sx, gy0 - max(4, int(8 * scale)), "×",
                               get_font(int(13 * scale), True), INK_MUTED + (255,))
        elif f == 0:
            r0 = max(2, int(4 * scale))
            is_r = (OPEN_MIDI[s] - root_pc) % 12 == 0
            draw.ellipse([sx - r0, gy0 - max(6, int(11 * scale)), sx + r0, gy0 - max(2, int(3 * scale))],
                         outline=(INK_DARK if is_r else col) + (255,), width=max(1, int(2 * scale)))
        elif 1 <= f <= 4:
            fy = lerp(gy0, gy1, (f - 0.5) / 4.0)
            is_r = (OPEN_MIDI[s] + f - root_pc) % 12 == 0
            draw.ellipse([sx - r_dot, fy - r_dot, sx + r_dot, fy + r_dot],
                         fill=col + (255,), outline=INK_DARK + (255,) if is_r else None, width=2 if is_r else 1)


def draw_zone_box(draw: ImageDraw.ImageDraw, z0: int, z1: int, shape_id: str,
                  label: str, alpha_wash: int = 34, fret_shift: float = 0.0, pad_y: int = 10):
    col = SHAPE_COLORS[shape_id]
    f0 = z0 + fret_shift
    f1 = z1 + fret_shift
    if f0 <= 0.1:
        x0 = NUT_OPEN_X - 18
    else:
        lo = int(math.floor(f0))
        frac = f0 - lo
        w0 = FRET_WIRES[max(0, lo - 1)] if lo >= 1 else NUT_OPEN_X - 18
        w1 = FRET_WIRES[min(15, lo)]
        x0 = lerp(w0, w1, frac) + 4

    lo1 = int(math.floor(f1))
    frac1 = f1 - lo1
    if lo1 >= 15:
        x1 = FRET_WIRES[15] + (f1 - 15.0) * 76.0 - 4
    else:
        x1 = lerp(FRET_WIRES[max(0, lo1)], FRET_WIRES[min(15, lo1 + 1)], frac1) - 4

    draw.rounded_rectangle([x0, NECK_Y0 + pad_y, x1, NECK_Y1 - pad_y], radius=14,
                           fill=col + (alpha_wash,), outline=col + (210,), width=3)
    if label:
        bw = max(124, len(label) * 12 + 34)
        bcx = 0.5 * (x0 + x1)
        draw.rounded_rectangle([bcx - bw / 2, NECK_Y0 - 40, bcx + bw / 2, NECK_Y0 - 6],
                               radius=12, fill=col + (255,))
        draw_centered_text(draw, bcx, NECK_Y0 - 23, label, get_font(18, True), (255, 255, 255, 255))


def draw_shape_dots(frame: Image.Image, draw: ImageDraw.ImageDraw, assets: Assets,
                    shape: dict, pop_t: float, fret_shift: float = 0.0,
                    show_intervals: bool = True, dim_mode: bool = False,
                    pulse_phase: float = 0.0):
    sid = shape["id"]
    col = SHAPE_COLORS[sid]
    frets = shape["frets"]
    scale_pop = ease_out_back(pop_t) if pop_t < 1.0 else 1.0

    if shape["barre"] and not dim_mode and pop_t > 0.15:
        bf, bs0, bs1 = shape["barre"]
        bx = fret_center_x(bf + fret_shift)
        draw.rounded_rectangle([bx - 12, STRING_YS[bs1] - 12, bx + 12, STRING_YS[bs0] + 12],
                               radius=12, fill=col + (65,), outline=col + (180,), width=2)

    for s, f in enumerate(frets):
        if f < 0:
            if not dim_mode and pop_t > 0.4:
                draw_centered_text(draw, NUT_OPEN_X - 18, STRING_YS[s], "×", get_font(20, True), INK_MUTED + (220,))
            continue
        fx = fret_center_x(f + fret_shift)
        sy = STRING_YS[s]
        lbl = fret_interval_label(s, f, root_pc=0) if show_intervals else ""
        is_r = (lbl == "R")
        if dim_mode:
            assets.stamp_dot(frame, fx, sy, (sid, "", False, False), scale=0.68)
        else:
            extra = 1.0 + (0.08 * math.sin(pulse_phase) if is_r else 0.0)
            key = (sid, lbl if lbl in ("R", "3", "5") else "", is_r, False)
            assets.stamp_dot(frame, fx, sy, key, scale=scale_pop * extra)


def draw_bridge_arcs(draw: ImageDraw.ImageDraw, prev_shape: Optional[dict], shape: dict, local_t: float):
    bridges = shape.get("bridge_prev", [])
    if not bridges:
        return
    p = ease_in_out_cubic(clamp(local_t / 0.95))
    pulse = 0.5 + 0.5 * math.sin(local_t * 9.0)
    alpha = int(235 * (1.0 - 0.35 * clamp((local_t - 2.6) / 1.5)))
    if alpha <= 10:
        return

    if prev_shape and p > 0.05:
        pz0, pz1 = prev_shape["zone"]
        px_prev = fret_center_x(0.5 * (pz0 + pz1))
        py_prev = 0.5 * (NECK_Y0 + NECK_Y1)
        for (s, f) in bridges:
            tx, ty = fret_center_x(f), STRING_YS[s]
            ctrl_x = 0.5 * (px_prev + tx)
            ctrl_y = min(py_prev, ty) - 65.0
            arc_pts = []
            steps = 18
            max_k = max(1, int(steps * p))
            for k in range(max_k + 1):
                u = k / float(steps)
                bx = (1 - u) ** 2 * px_prev + 2 * (1 - u) * u * ctrl_x + u ** 2 * tx
                by = (1 - u) ** 2 * py_prev + 2 * (1 - u) * u * ctrl_y + u ** 2 * ty
                arc_pts.append((bx, by))
            if len(arc_pts) >= 2:
                draw.line(arc_pts, fill=ACCENT_GOLD + (int(alpha * 0.78),), width=5)

    for (s, f) in bridges:
        cx, cy = fret_center_x(f), STRING_YS[s]
        rad = 29 + 6 * pulse
        draw.ellipse([cx - rad - 5, cy - rad - 5, cx + rad + 5, cy + rad + 5],
                     outline=ACCENT_CYAN + (int(alpha * 0.45),), width=5)
        draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad],
                     outline=ACCENT_GOLD + (alpha,), width=4)
    if len(bridges) >= 2 and p > 0.1:
        draw.line([(fret_center_x(f), STRING_YS[s]) for (s, f) in bridges],
                  fill=ACCENT_GOLD + (int(210 * p),), width=5)


def draw_bottom_bar_and_captions(draw: ImageDraw.ImageDraw, t: float, active_letter: Optional[str]):
    bx0, bx1, by = 220, 1700, 834
    draw.rounded_rectangle([bx0, by - 5, bx1, by + 5], radius=5, fill=(226, 232, 240, 255))
    seg_w = (bx1 - bx0) / 5.0
    for i, letter in enumerate(CAGED_ORDER):
        draw.rounded_rectangle([bx0 + i * seg_w + 2, by - 5, bx0 + (i + 1) * seg_w - 2, by + 5],
                               radius=4, fill=SHAPE_COLORS[letter] + (70,))

    px = lerp(bx0, bx1, clamp(t / DURATION))
    bar_col = SHAPE_COLORS[active_letter or "C"]
    draw.rounded_rectangle([bx0, by - 5, max(bx0 + 10, px), by + 5], radius=5, fill=bar_col + (245,))
    draw.ellipse([px - 9, by - 9, px + 9, by + 9], fill=(255, 255, 255, 255), outline=bar_col + (255,), width=4)

    cur_cue = None
    for cue in CAPTIONS:
        if cue.t0 <= t <= cue.t1:
            cur_cue = cue
            break
    if cur_cue is None:
        return

    dur = max(0.2, cur_cue.t1 - cur_cue.t0)
    local = t - cur_cue.t0
    fade = clamp(local / 0.12) * clamp((cur_cue.t1 - t) / 0.12)
    pop_y = (1.0 - ease_out_back(clamp(local / 0.18))) * 16.0
    words = cur_cue.text.split(" ")
    n_words = len(words)
    cur_word_idx = min(n_words - 1, int(clamp(local / (dur * 0.86)) * n_words))

    fnt = get_font(44, bold=True)
    accent_rgb = SHAPE_BRIGHT[cur_cue.accent]
    space_w = text_size(draw, " ", fnt)[0] + 6
    word_sizes = [text_size(draw, w, fnt) for w in words]
    total_tw = sum(ws[0] for ws in word_sizes) + space_w * (n_words - 1)

    pill_w = total_tw + 76
    pill_h = 88
    cx, cy = W / 2.0, 934 + pop_y
    px0, py0, px1, py1 = cx - pill_w / 2.0, cy - pill_h / 2.0, cx + pill_w / 2.0, cy + pill_h / 2.0

    draw.rounded_rectangle([px0 + 4, py0 + 8, px1 + 4, py1 + 10], radius=24, fill=(15, 23, 42, int(55 * fade)))
    draw.rounded_rectangle([px0, py0, px1, py1], radius=22,
                           fill=(15, 23, 42, int(238 * fade)),
                           outline=SHAPE_COLORS[cur_cue.accent] + (int(220 * fade),), width=3)

    wx = cx - total_tw / 2.0
    for wi, word in enumerate(words):
        ww, wh = word_sizes[wi]
        is_key = wi in cur_cue.highlight_words
        if wi <= cur_word_idx:
            col_w = accent_rgb if is_key else (255, 255, 255)
        else:
            col_w = (148, 163, 184)
        b = cached_bbox(draw, word, fnt)
        draw.text((wx - b[0], cy - wh / 2.0 - b[1]), word, font=fnt, fill=col_w + (int(255 * fade),))
        wx += ww + space_w


# ==============================================================================
# 9. SCENE RENDERING PIPELINE
# ==============================================================================
def render_frame(fi: int, assets: Assets, tracker: AudioTracker) -> Image.Image:
    t = fi / float(FPS)
    frame = assets.base_bg.copy()
    draw = ImageDraw.Draw(frame, "RGBA")

    active_letter = None
    key_label = "C MAJOR"
    highlight_all = False

    if t < 5.5:
        active_letter = CAGED_ORDER[min(4, int(t / 0.55))] if t < 2.75 else "E"
        highlight_all = t >= 2.75
    elif t < 11.5:
        active_letter = "G" if t >= 8.5 else "C"
    elif t < 18.0:
        active_letter = CAGED_ORDER[int((t - 11.5) / 0.52) % 5]
        highlight_all = t >= 14.8
    elif t < 46.5:
        for t0, t1, idx in ACT4_SCHEDULE:
            if t0 <= t < t1:
                active_letter = CAGED_ORDER[idx % 5]
                break
    elif t < 53.0:
        slide_p = ease_in_out_cubic(clamp((t - 48.0) / 1.4))
        key_label = "C MAJOR" if slide_p < 0.35 else ("C# MAJOR" if slide_p < 0.72 else "D MAJOR (+2)")
        active_letter = "E"
        highlight_all = True
    elif t < 60.0:
        key_label = "C PENTATONIC"
        active_letter = "G" if t < 57.0 else "E"
    else:
        highlight_all = True
        active_letter = "C"

    draw_header(draw, fi, active_letter, key_label, tracker, highlight_all=highlight_all)

    # --- ACT 1 (0.0s .. 5.5s): HOOK ---
    if t < 5.5:
        draw.rounded_rectangle([320, 158, 1600, 318], radius=24, fill=(255, 255, 255, 240),
                               outline=CARD_BORDER + (255,), width=2)
        draw_centered_text(draw, W / 2, 212, "5 SHAPES  •  15 FRETS  •  ZERO GUESSWORK",
                           get_font(40, True), INK_DARK + (255,))
        draw_centered_text(draw, W / 2, 272, "Watch the C-A-G-E-D chain unlock the entire guitar neck",
                           get_font(24, False), INK_MUTED + (255,))

        snap_times = [0.22, 0.70, 1.18, 1.66, 2.14]
        sweep_x = lerp(NECK_X0 - 80, NECK_X1 + 120, ease_in_out_cubic((t - 2.75) / 1.35)) if t >= 2.75 else -999
        for i, shape in enumerate(C_SHAPES[:5]):
            if t >= snap_times[i]:
                draw_zone_box(draw, shape["zone"][0], shape["zone"][1], shape["id"], shape["id"],
                              alpha_wash=32, pad_y=shape["pad_y"])
        draw_strings(draw, t, tracker)
        for i, shape in enumerate(C_SHAPES[:5]):
            if t >= snap_times[i]:
                pop = clamp((t - snap_times[i]) / 0.28)
                mid_fx = fret_center_x(0.5 * (shape["zone"][0] + shape["zone"][1]))
                draw_shape_dots(frame, draw, assets, shape, pop, show_intervals=(sweep_x >= mid_fx))
        if t >= 2.75:
            draw.line([(sweep_x, NECK_Y0 - 8), (sweep_x, NECK_Y1 + 8)], fill=ACCENT_CYAN + (210,), width=10)

    # --- ACT 2 (5.5s .. 11.5s): CHAOS -> ORDER ---
    elif t < 11.5:
        if t < 8.5:
            draw_strings(draw, t, tracker)
            wipe_x = lerp(NECK_X0 - 40, NECK_X1 + 80, ease_in_out_cubic(clamp((t - 7.55) / 0.85)))
            rng_idx = 0
            for f in range(1, 16):
                for s in range(6):
                    rng_idx += 1
                    if (rng_idx * 7) % 11 < 6:
                        fx = fret_center_x(f)
                        if fx > wipe_x or t < 7.55:
                            pop = clamp((t - 5.5 - f * 0.04) / 0.2)
                            assets.stamp_dot(frame, fx, STRING_YS[s], ("GREY", "", False, False), scale=pop)
            if t >= 7.55:
                draw.line([(wipe_x, NECK_Y0 - 10), (wipe_x, NECK_Y1 + 10)], fill=SHAPE_COLORS["C"] + (230,), width=8)

            draw.rounded_rectangle([420, 164, 1500, 314], radius=24, fill=(255, 255, 255, 245),
                                   outline=SHAPE_COLORS["C"] + (200,), width=3)
            draw_centered_text(draw, W / 2, 215, "THE OLD WAY: 90 RANDOM DOTS",
                               get_font(38, True), SHAPE_COLORS["C"] + (255,))
            draw_centered_text(draw, W / 2, 270, "Memorizing shapes in isolation leaves dead zones everywhere",
                               get_font(23, False), INK_MUTED + (255,))
        else:
            for i, letter in enumerate(CAGED_ORDER):
                appear = clamp((t - (8.52 + i * 0.48)) / 0.35)
                if appear > 0:
                    sc = ease_out_back(appear)
                    cx = lerp(330, 1590, i / 4.0)
                    draw_mini_chord_card(draw, cx, 240, f"OPEN {letter}", OPEN_DIAGRAMS[letter], letter, scale=sc)
            for i, shape in enumerate(C_SHAPES[:5]):
                if t >= 8.55 + i * 0.48:
                    draw_zone_box(draw, shape["zone"][0], shape["zone"][1], shape["id"], shape["id"],
                                  alpha_wash=24, pad_y=shape["pad_y"])
            draw_strings(draw, t, tracker)
            for i, shape in enumerate(C_SHAPES[:5]):
                pop = clamp((t - (8.55 + i * 0.48)) / 0.35)
                if pop > 0:
                    draw_shape_dots(frame, draw, assets, shape, pop, show_intervals=True)

    # --- ACT 3 (11.5s .. 18.0s): CAGED WHEEL UNROLLS ---
    elif t < 18.0:
        if t < 14.8:
            cx_w, cy_w, rx, ry = W / 2.0, 242.0, 420.0, 68.0
            draw.ellipse([cx_w - rx, cy_w - ry, cx_w + rx, cy_w + ry], outline=(203, 213, 225, 255), width=5)
            draw_centered_text(draw, cx_w, cy_w - 10, "ONE ENDLESS LOOP", get_font(22, True), INK_DARK + (235,))
            draw_centered_text(draw, cx_w, cy_w + 18, "C → A → G → E → D → C", get_font(18, True), INK_MUTED + (225,))
            for i in range(5):
                ang_m = -math.pi / 2.0 + (i + 0.5) * (2.0 * math.pi / 5.0) + (t - 11.5) * 0.14
                draw_centered_text(draw, cx_w + rx * math.cos(ang_m), cy_w + ry * math.sin(ang_m),
                                   "→", get_font(26, True), INK_MUTED + (220,))
            for i, letter in enumerate(CAGED_ORDER):
                ang = -math.pi / 2.0 + i * (2.0 * math.pi / 5.0) + (t - 11.5) * 0.14
                nx, ny = cx_w + rx * math.cos(ang), cy_w + ry * math.sin(ang)
                col = SHAPE_COLORS[letter]
                is_hi = int((t - 11.5) / 0.52) % 5 == i
                rad = 38 if is_hi else 30
                draw.ellipse([nx - rad, ny - rad, nx + rad, ny + rad],
                             fill=col + (255,), outline=(255, 255, 255, 255), width=4)
                draw_centered_text(draw, nx, ny, letter, get_font(32 if is_hi else 24, True), (255, 255, 255, 255))
            for shape in C_SHAPES[:5]:
                draw_zone_box(draw, shape["zone"][0], shape["zone"][1], shape["id"], "",
                              alpha_wash=18, pad_y=shape["pad_y"])
            draw_strings(draw, t, tracker)
            for shape in C_SHAPES[:5]:
                draw_shape_dots(frame, draw, assets, shape, 1.0, dim_mode=True)
        else:
            unroll = ease_in_out_cubic(clamp((t - 14.8) / 2.4))
            draw.rounded_rectangle([390, 170, 1530, 306], radius=22, fill=(255, 255, 255, 242),
                                   outline=CARD_BORDER + (255,), width=2)
            draw_centered_text(draw, W / 2, 216, "C  →  A  →  G  →  E  →  D  →  C",
                               get_font(42, True), INK_DARK + (255,))
            draw_centered_text(draw, W / 2, 270, "Every chord shares notes with the next link in the chain",
                               get_font(23, False), INK_MUTED + (255,))
            for i, shape in enumerate(C_SHAPES):
                if unroll * 6.0 > i:
                    draw_zone_box(draw, shape["zone"][0], shape["zone"][1], shape["id"], shape["id"],
                                  alpha_wash=32, pad_y=shape["pad_y"])
            draw_strings(draw, t, tracker)
            for i, shape in enumerate(C_SHAPES):
                pop = clamp((unroll * 6.0) - i)
                if pop > 0:
                    draw_shape_dots(frame, draw, assets, shape, pop, show_intervals=True)

    # --- ACT 4 (18.0s .. 46.5s): MORPHING C MAJOR UP THE NECK ---
    elif t < 46.5:
        cur_idx, local_t = 0, 0.0
        for t0, t1, idx in ACT4_SCHEDULE:
            if t0 <= t < t1:
                cur_idx, local_t = idx, t - t0
                break
        shape = C_SHAPES[cur_idx]
        prev_shape = C_SHAPES[cur_idx - 1] if cur_idx > 0 else None
        sid = shape["id"]
        col = SHAPE_COLORS[sid]

        draw_mini_chord_card(draw, 185, 240, f"OPEN {sid} FORM", OPEN_DIAGRAMS[sid], sid, scale=1.06, active=True)

        draw.rounded_rectangle([310, 162, 1110, 318], radius=22, fill=(255, 255, 255, 245),
                               outline=col + (220,), width=3)
        draw.rounded_rectangle([336, 182, 540, 224], radius=12, fill=col + (255,))
        draw_centered_text(draw, 438, 203, f"#{cur_idx + 1}: {shape['label']}", get_font(19, True), (255, 255, 255, 255))
        draw.text((565, 185), "ALL PLAYING:  C MAJOR", font=get_font(28, True), fill=INK_DARK + (255,))
        badges = [
            ("R", "C (Root)", col),
            ("3", "E (Major 3rd)", (59, 130, 246)),
            ("5", "G (Perfect 5th)", (16, 185, 129)),
        ]
        for bi, (sym, desc, bcol) in enumerate(badges):
            bx = 340 + bi * 250
            draw.ellipse([bx, 248, bx + 42, 290], fill=bcol + (255,),
                         outline=INK_DARK + (255,) if sym == "R" else (255, 255, 255, 255), width=3)
            draw_centered_text(draw, bx + 21, 269, sym, get_font(20, True), (255, 255, 255, 255))
            draw.text((bx + 54, 258), desc, font=get_font(21, True), fill=INK_DARK + (255,))

        draw.rounded_rectangle([1145, 162, 1845, 318], radius=22, fill=(255, 255, 255, 245),
                               outline=ACCENT_GOLD + (230,), width=3)
        draw_centered_text(draw, 1495, 208, "PUZZLE LOCK CONNECTION", get_font(20, True), (180, 83, 9, 255))
        draw_centered_text(draw, 1495, 260, shape["bridge_note"], get_font(25, True), INK_DARK + (255,))

        for p_idx in range(cur_idx):
            ps = C_SHAPES[p_idx]
            draw_zone_box(draw, ps["zone"][0], ps["zone"][1], ps["id"], "", alpha_wash=16, pad_y=ps["pad_y"])
        draw_zone_box(draw, shape["zone"][0], shape["zone"][1], sid, shape["label"], alpha_wash=40, pad_y=shape["pad_y"])
        draw_strings(draw, t, tracker)
        for p_idx in range(cur_idx):
            draw_shape_dots(frame, draw, assets, C_SHAPES[p_idx], 1.0, dim_mode=True)
        draw_shape_dots(frame, draw, assets, shape, clamp(local_t / 0.35), show_intervals=True, pulse_phase=t * 5.0)
        draw_bridge_arcs(draw, prev_shape, shape, local_t)

        if local_t >= 1.80:
            active_notes = [(s, f) for s, f in enumerate(shape["frets"]) if f >= 0]
            arp_idx = int((local_t - 1.80) / 0.24)
            if 0 <= arp_idx < len(active_notes):
                s_hi, f_hi = active_notes[arp_idx]
                hx, hy = fret_center_x(f_hi), STRING_YS[s_hi]
                draw.ellipse([hx - 32, hy - 32, hx + 32, hy + 32], outline=(255, 255, 255, 255), width=6)
                draw.ellipse([hx - 35, hy - 35, hx + 35, hy + 35], outline=col + (255,), width=4)

    # --- ACT 5 (46.5s .. 53.0s): KEY SLIDE CHEAT CODE ---
    elif t < 53.0:
        slide_p = ease_in_out_cubic(clamp((t - 48.0) / 1.4))
        shift = 2.0 * slide_p

        draw.rounded_rectangle([260, 162, 1660, 318], radius=24, fill=(255, 255, 255, 245),
                               outline=SHAPE_COLORS["E"] + (200,), width=3)
        draw_centered_text(draw, W / 2, 200, "WANT A NEW KEY? DON'T RELEARN — SLIDE THE ENTIRE TRAIN",
                           get_font(23, True), INK_MUTED + (255,))
        sx0, sx1 = 480, 1440
        draw.rounded_rectangle([sx0, 260, sx1, 274], radius=7, fill=(226, 232, 240, 255))
        knob_x = lerp(sx0 + 60, sx1 - 60, slide_p)
        draw.rounded_rectangle([sx0, 260, knob_x, 274], radius=7, fill=SHAPE_COLORS["E"] + (255,))
        for lbl, kx in [("C MAJOR", sx0 + 60), ("C# (+1)", (sx0 + sx1) / 2), ("D MAJOR (+2 FRETS)", sx1 - 60)]:
            draw.ellipse([kx - 10, 257, kx + 10, 277], fill=(255, 255, 255, 255), outline=INK_DARK + (255,), width=3)
            draw_centered_text(draw, kx, 236, lbl, get_font(19, True), INK_DARK + (255,))
        draw.ellipse([knob_x - 16, 251, knob_x + 16, 283], fill=SHAPE_COLORS["E"] + (255,),
                     outline=(255, 255, 255, 255), width=4)

        for shape in C_SHAPES[:5]:
            draw_zone_box(draw, shape["zone"][0], shape["zone"][1], shape["id"], shape["id"],
                          alpha_wash=32, fret_shift=shift, pad_y=shape["pad_y"])
        draw_strings(draw, t, tracker)
        for shape in C_SHAPES[:5]:
            draw_shape_dots(frame, draw, assets, shape, 1.0, fret_shift=shift, show_intervals=True)

    # --- ACT 6 (53.0s .. 60.0s): PENTATONIC SOLO ---
    elif t < 60.0:
        draw.rounded_rectangle([240, 162, 1680, 318], radius=24, fill=(255, 255, 255, 245),
                               outline=SHAPE_COLORS["G"] + (210,), width=3)
        draw_centered_text(draw, W / 2, 206, "THE SOLO CHEAT CODE:  CHORD (R • 3 • 5)  +  2 NOTES (2 • 6)",
                           get_font(28, True), INK_DARK + (255,))
        draw_centered_text(draw, W / 2, 264, "Hollow Rings = The 2 Magic Pentatonic Notes Inside Every CAGED Box",
                           get_font(23, True), SHAPE_COLORS["G"] + (255,))

        for idx in [1, 2, 3, 4]:
            sh = C_SHAPES[idx]
            draw_zone_box(draw, sh["zone"][0], sh["zone"][1], sh["id"], sh["id"], alpha_wash=24, pad_y=sh["pad_y"])
        draw_strings(draw, t, tracker)
        for idx in [1, 2, 3, 4]:
            draw_shape_dots(frame, draw, assets, C_SHAPES[idx], 1.0, show_intervals=True)

        ring_pop = ease_out_back(clamp((t - 53.3) / 0.6))
        for f in range(3, 14):
            sid = "A" if f <= 5 else ("G" if f <= 8 else ("E" if f <= 10 else "D"))
            for s in range(6):
                lbl = fret_interval_label(s, f, root_pc=0)
                if lbl in ("2", "6"):
                    assets.stamp_dot(frame, fret_center_x(f), STRING_YS[s], (sid, lbl, False, True), scale=ring_pop)

        solo_t0, solo_dt = 54.15, 0.43
        if t >= solo_t0:
            prog = (t - solo_t0) / solo_dt
            pts = [(fret_center_x(f), STRING_YS[s]) for i, (s, f) in enumerate(PENTATONIC_LICK) if i <= prog]
            idx_lo = min(len(PENTATONIC_LICK) - 1, int(prog))
            idx_hi = min(len(PENTATONIC_LICK) - 1, idx_lo + 1)
            frac = clamp(prog - idx_lo)
            hx = lerp(fret_center_x(PENTATONIC_LICK[idx_lo][1]), fret_center_x(PENTATONIC_LICK[idx_hi][1]), frac)
            hy = lerp(STRING_YS[PENTATONIC_LICK[idx_lo][0]], STRING_YS[PENTATONIC_LICK[idx_hi][0]], frac)
            pts.append((hx, hy))
            if len(pts) >= 2:
                draw.line(pts, fill=ACCENT_GOLD + (165,), width=10)
                draw.line(pts, fill=(255, 255, 255, 240), width=4)
            draw.ellipse([hx - 24, hy - 24, hx + 24, hy + 24], fill=ACCENT_GOLD + (110,))
            draw.ellipse([hx - 14, hy - 14, hx + 14, hy + 14], fill=(255, 255, 255, 255),
                         outline=INK_DARK + (255,), width=4)

    # --- ACT 7 (60.0s .. 64.0s): FINALE ---
    else:
        pulse = 0.5 + 0.5 * math.sin((t - 60.0) * 5.0)
        draw.rounded_rectangle([320, 162, 1600, 318], radius=24, fill=(255, 255, 255, 248),
                               outline=INK_DARK + (220,), width=3)
        draw_centered_text(draw, W / 2, 214, "ONE SYSTEM  •  EVERY CHORD  •  EVERY SOLO",
                           get_font(38, True), INK_DARK + (255,))
        draw_centered_text(draw, W / 2, 272, "See the fretboard in 5 connected shapes — never get lost again",
                           get_font(23, False), INK_MUTED + (255,))

        for shape in C_SHAPES:
            draw_zone_box(draw, shape["zone"][0], shape["zone"][1], shape["id"], shape["id"],
                          alpha_wash=int(26 + 14 * pulse), pad_y=shape["pad_y"])
        draw_strings(draw, t, tracker)
        for shape in C_SHAPES:
            draw_shape_dots(frame, draw, assets, shape, 1.0, show_intervals=True, pulse_phase=t * 5.5)

    draw_bottom_bar_and_captions(draw, t, active_letter)
    return frame


# ==============================================================================
# 10. MULTI-CORE WORKER & EXPORT PIPELINE
# ==============================================================================
def _render_chunk_worker(args):
    chunk_idx, f0, f1, seg_path, events, spectrum_bins = args
    tracker = AudioTracker()
    tracker.events = events
    tracker.spectrum_bins = spectrum_bins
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


def main():
    use_tts = True
    out_path = OUTPUT_MP4
    workers = min(4, os.cpu_count() or 1)

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--no-tts":
            use_tts = False
        elif arg == "--single":
            workers = 1
        elif arg == "--workers" and i + 1 < len(args):
            workers = max(1, int(args[i + 1]))
            i += 1
        elif arg.startswith("--workers="):
            workers = max(1, int(arg.split("=", 1)[1]))
        elif not arg.startswith("--") and arg.endswith(".mp4"):
            out_path = os.path.abspath(arg)
        i += 1

    # REPL Detection guard: prevent multiprocessing spawn crash if pasted into REPL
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

    t_start = time.time()
    print(f"=== CAGED Pro YouTube Video Generator ({W}x{H} @ {FPS}fps, {DURATION:.1f}s, {workers} workers) ===")

    with tempfile.TemporaryDirectory() as tmpdir:
        print("[1/3] Synthesizing realistic guitar audio, FX & voiceover...")
        wav_path, tracker = build_full_audio(tmpdir, use_tts=use_tts)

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
            for fi in range(TOTAL_FRAMES):
                proc.stdin.write(render_frame(fi, assets, tracker).tobytes())
                if (fi + 1) % (FPS * 8) == 0 or fi == TOTAL_FRAMES - 1:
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
                    tasks.append((ci, f0, f1, seg_p, tracker.events, tracker.spectrum_bins))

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
