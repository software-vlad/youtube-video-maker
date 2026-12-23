Here is the complete, self-contained **`hyperstudio.py`** library (continuing and expanding the `hyperguitar` architecture into a full studio suite). It requires only **`numpy`**, **`scipy`**, and the Python standard library, and adds physically modeled **concert/upright pianos, Rhodes/Wurlitzer electric pianos, tonewheel B3 organ with Leslie speaker, multi-kit acoustic/electronic drums with hi-hat choke, and bandlimited analog poly-synths/strings**, alongside the complete **12-guitar/bass physical waveguide engine, multi-guitar stacker, 4x-oversampled tube amp/cab rig, parametric EQ, 360° binaural spatializer, stereo tape echo, 8-channel Hadamard FDN reverb, bus compressor, and EBU R128 LUFS + true-peak master chain**.

Save the file below as **`hyperstudio.py`** (or **`hyperguitar.py`**):

```python
"""
hyperstudio.py — Studio-Grade Physical Modeling Guitar, Bass, Piano/EP/Organ,
Drum Kit & Analog Synth Engine with Multi-Guitar Stacking, Tube Amp/Cab IRs,
360° Binaural Spatializer, Parametric EQ, Tape Echo, 8-Channel Hadamard FDN
Reverb, Bus Glue Compressor & EBU R128 LUFS + True-Peak Mastering.

Dependencies: numpy, scipy (stdlib: math, wave, dataclasses, typing)
"""

from __future__ import annotations

import math
import wave
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import signal
from scipy.ndimage import maximum_filter1d

try:
    from scipy.signal import _sigtools as _scipy_sigtools

    _scipy_sigtools._linear_filter(
        np.array([1.0], dtype=np.float64),
        np.array([1.0, 0.0], dtype=np.float64),
        np.zeros(4, dtype=np.float64),
        0,
        np.zeros(1, dtype=np.float64),
    )

    def _fast_lfilter(b: np.ndarray, a: np.ndarray, x: np.ndarray, zi: np.ndarray):
        return _scipy_sigtools._linear_filter(b, a, x, 0, zi)
except Exception:
    def _fast_lfilter(b: np.ndarray, a: np.ndarray, x: np.ndarray, zi: np.ndarray):
        return signal.lfilter(b, a, x, zi=zi)


def _safe_butter(
    order: int,
    fc: Union[float, Tuple[float, float]],
    btype: str = "low",
    sr: int = 48000,
    output: str = "sos",
):
    nyq = 0.5 * sr
    if isinstance(fc, (tuple, list)):
        lo = float(np.clip(fc[0], 10.0, nyq * 0.88))
        hi = float(np.clip(fc[1], lo + 10.0, nyq * 0.94))
        wn: Union[float, List[float]] = [lo / nyq, hi / nyq]
    else:
        wn = float(np.clip(fc, 10.0, nyq * 0.94)) / nyq
    return signal.butter(order, wn, btype=btype, output=output)


# =============================================================================
# 1. MUSIC THEORY, TUNINGS & AUTHENTIC GUITAR CHORD VOICINGS
# =============================================================================

_NOTE_MAP = {
    "C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3,
    "E": 4, "FB": 4, "E#": 5, "F": 5, "F#": 6, "GB": 6,
    "G": 7, "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10,
    "B": 11, "CB": 11, "B#": 0,
}

TUNINGS: Dict[str, List[int]] = {
    "standard": [40, 45, 50, 55, 59, 64],         # E2 A2 D3 G3 B3 E4
    "drop_d": [38, 45, 50, 55, 59, 64],           # D2 A2 D3 G3 B3 E4
    "half_step_down": [39, 44, 49, 54, 58, 63],   # Eb2 Ab2 Db3 Gb3 Bb3 Eb4
    "d_standard": [38, 43, 48, 53, 57, 62],       # D2 G2 C3 F3 A3 D4
    "dadgad": [38, 45, 50, 55, 57, 62],           # D2 A2 D3 G3 A3 D4
    "open_g": [38, 43, 50, 55, 59, 62],           # D2 G2 D3 G3 B3 D4
    "open_d": [38, 45, 50, 54, 57, 62],           # D2 A2 D3 F#3 A3 D4
    "seven_string": [35, 40, 45, 50, 55, 59, 64], # B1 E2 A2 D3 G3 B3 E4
    "seven_drop_a": [33, 40, 45, 50, 55, 59, 64], # A1 E2 A2 D3 G3 B3 E4
    "bass_4": [28, 33, 38, 43],                   # E1 A1 D2 G2
    "bass_drop_d": [26, 33, 38, 43],              # D1 A1 D2 G2
    "bass_5": [23, 28, 33, 38, 43],               # B0 E1 A1 D2 G2
}

GUITAR_CHORD_SHAPES: Dict[str, List[int]] = {
    "E": [0, 2, 2, 1, 0, 0],     "Em": [0, 2, 2, 0, 0, 0],     "Em7": [0, 2, 2, 0, 3, 0],
    "E7": [0, 2, 0, 1, 0, 0],    "E5": [0, 2, 2, -1, -1, -1],  "A": [-1, 0, 2, 2, 2, 0],
    "Am": [-1, 0, 2, 2, 1, 0],   "Am7": [-1, 0, 2, 0, 1, 0],   "Asus2": [-1, 0, 2, 2, 0, 0],
    "Asus4": [-1, 0, 2, 2, 3, 0],"A7": [-1, 0, 2, 0, 2, 0],    "A5": [-1, 0, 2, 2, -1, -1],
    "D": [-1, -1, 0, 2, 3, 2],   "Dm": [-1, -1, 0, 2, 3, 1],   "Dm7": [-1, -1, 0, 2, 1, 1],
    "Dsus2": [-1, -1, 0, 2, 3, 0],"Dsus4": [-1, -1, 0, 2, 3, 3],"D/F#": [2, 0, 0, 2, 3, 2],
    "D5": [-1, -1, 0, 2, 3, -1], "G": [3, 2, 0, 0, 3, 3],      "G_open": [3, 2, 0, 0, 0, 3],
    "Gm": [3, 5, 5, 3, 3, 3],    "G7": [3, 2, 0, 0, 0, 1],     "G5": [3, 5, 5, -1, -1, -1],
    "C": [-1, 3, 2, 0, 1, 0],    "Cadd9": [-1, 3, 2, 0, 3, 3], "Cmaj7": [-1, 3, 2, 0, 0, 0],
    "C5": [-1, 3, 5, 5, -1, -1], "F": [1, 3, 3, 2, 1, 1],      "Fmaj7": [-1, -1, 3, 2, 1, 0],
    "F5": [1, 3, 3, -1, -1, -1], "B": [-1, 2, 4, 4, 4, 2],     "Bm": [-1, 2, 4, 4, 3, 2],
    "Bm7": [-1, 2, 4, 2, 3, 2],  "B7": [-1, 2, 1, 2, 0, 2],    "B5": [-1, 2, 4, 4, -1, -1],
    "F#m": [2, 4, 4, 2, 2, 2],   "F#m7": [2, 4, 2, 2, 2, 2],   "F#5": [2, 4, 4, -1, -1, -1],
    "C#m": [-1, 4, 6, 6, 5, 4],  "C#m7": [-1, 4, 6, 4, 5, 4],  "C#5": [-1, 4, 6, 6, -1, -1],
    "G#m": [4, 6, 6, 4, 4, 4],   "Bb": [-1, 1, 3, 3, 3, 1],    "Bb5": [-1, 1, 3, 3, -1, -1],
    "Eb": [-1, 6, 8, 8, 8, 6],   "Eb5": [-1, 6, 8, 8, -1, -1], "Ab": [4, 6, 6, 5, 4, 4],
}

PIANO_CHORD_VOICINGS: Dict[str, List[int]] = {
    "": [0, 4, 7, 12],         "maj": [0, 4, 7, 12],      "m": [0, 3, 7, 12],
    "7": [0, 4, 7, 10],        "maj7": [0, 4, 7, 11],     "m7": [0, 3, 7, 10],
    "m9": [0, 3, 7, 10, 14],   "maj9": [0, 4, 7, 11, 14], "add9": [0, 4, 7, 14],
    "sus2": [0, 2, 7, 12],     "sus4": [0, 5, 7, 12],     "dim": [0, 3, 6, 12],
    "5": [0, 7, 12],
}


def note_to_midi(note: Union[int, float, str]) -> float:
    if isinstance(note, (int, float)):
        return float(note)
    s = str(note).strip()
    if s.lstrip("-").replace(".", "", 1).isdigit():
        return float(s)
    i = 2 if (len(s) >= 2 and s[1] in ("#", "b", "B")) else 1
    pitch_name = s[:i].upper()
    octave = int(s[i:])
    if pitch_name not in _NOTE_MAP:
        raise ValueError(f"Unknown note name: {note!r}")
    return float((octave + 1) * 12 + _NOTE_MAP[pitch_name])


def midi_to_freq(midi: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    return 440.0 * (2.0 ** ((np.asarray(midi, dtype=np.float64) - 69.0) / 12.0))


def parse_chord_to_string_notes(
    chord_name: str,
    tuning: Sequence[int] = TUNINGS["standard"],
    capo: int = 0,
    drop_d_power: bool = True,
) -> List[Tuple[int, float]]:
    name = chord_name.strip()
    if name in GUITAR_CHORD_SHAPES and len(tuning) >= 6:
        shape = GUITAR_CHORD_SHAPES[name]
        out: List[Tuple[int, float]] = []
        str_off = 1 if (len(tuning) == 7 and tuning[1] == 40) else 0
        shift_low = 2 if (tuning[str_off] == 38 and len(tuning) > str_off + 1 and tuning[str_off + 1] == 45) else 0
        for s_idx, fret in enumerate(shape):
            t_idx = s_idx + str_off
            if fret < 0 or t_idx >= len(tuning):
                continue
            actual_fret = fret + (shift_low if s_idx == 0 and drop_d_power and name.endswith("5") else 0)
            out.append((t_idx, float(tuning[t_idx] + capo + actual_fret)))
        return out

    base_name = name.split("/")[0]
    bass_part = name.split("/")[1] if "/" in name else None
    root_len = 2 if len(base_name) >= 2 and base_name[1] in ("#", "b") else 1
    root_str = base_name[:root_len].upper()
    qual = base_name[root_len:]
    if root_str not in _NOTE_MAP:
        raise ValueError(f"Cannot parse chord: {chord_name!r}")
    root_pc = _NOTE_MAP[root_str]

    if qual == "5":
        intervals = [0, 7, 12]
    elif qual == "m":
        intervals = [0, 7, 12, 15, 19]
    elif qual == "m7":
        intervals = [0, 7, 10, 15, 19]
    elif qual == "7":
        intervals = [0, 7, 10, 16, 19]
    elif qual == "maj7":
        intervals = [0, 7, 11, 16, 19]
    elif qual == "sus2":
        intervals = [0, 7, 12, 14, 19]
    elif qual == "sus4":
        intervals = [0, 7, 12, 17, 19]
    else:
        intervals = [0, 7, 12, 16, 19]

    base0 = tuning[0] + capo
    fret0 = (root_pc - (base0 % 12)) % 12
    start_str = 0
    if fret0 > 7 and len(tuning) > 1:
        fret1 = (root_pc - ((tuning[1] + capo) % 12)) % 12
        if fret1 < fret0:
            start_str, fret0 = 1, fret1

    root_midi = tuning[start_str] + capo + fret0
    out = []
    for k, iv in enumerate(intervals):
        s_idx = start_str + k
        if s_idx >= len(tuning):
            break
        target_midi = root_midi + iv
        while target_midi < tuning[s_idx] + capo:
            target_midi += 12
        out.append((s_idx, float(target_midi)))

    if bass_part:
        bp = bass_part.strip().upper()
        if bp in _NOTE_MAP and start_str > 0:
            b_fret = (_NOTE_MAP[bp] - ((tuning[0] + capo) % 12)) % 12
            out.insert(0, (0, float(tuning[0] + capo + b_fret)))
    return out


def parse_piano_chord(chord_name: str, octave: int = 3) -> List[float]:
    name = chord_name.strip()
    bass_note = None
    if "/" in name:
        name, bass_note = name.split("/", 1)
    root_len = 2 if len(name) >= 2 and name[1] in ("#", "b") else 1
    root_str = name[:root_len].upper()
    qual = name[root_len:]
    if root_str not in _NOTE_MAP:
        raise ValueError(f"Cannot parse piano chord: {chord_name!r}")
    root_midi = float((octave + 1) * 12 + _NOTE_MAP[root_str])
    ivs = PIANO_CHORD_VOICINGS.get(qual, PIANO_CHORD_VOICINGS[""])
    notes = [root_midi + iv for iv in ivs]
    if bass_note:
        bn = bass_note.strip().upper()
        if bn in _NOTE_MAP:
            b_midi = float(octave * 12 + _NOTE_MAP[bn])
            while b_midi >= notes[0]:
                b_midi -= 12.0
            notes.insert(0, b_midi)
    else:
        notes.insert(0, root_midi - 12.0)
    return notes


# =============================================================================
# 2. PERFORMANCE EVENTS & HUMANIZATION / JITTER ENGINE
# =============================================================================

@dataclass
class NoteEvent:
    start_s: float
    dur_s: float
    midi: float
    velocity: float = 0.85
    string: Optional[int] = None
    articulation: str = "normal"  # normal, palm_mute, hammer_on, pull_off, slide, harmonic, pinch_harmonic, dead_note, rake, pick_scrape, slap, pop
    mute_amount: float = 0.72
    harmonic_n: int = 2
    slide_to_midi: Optional[float] = None
    slide_dur_s: Optional[float] = None
    bend_semitones: float = 0.0
    bend_release: bool = False
    bend_delay_frac: float = 0.12
    bend_peak_frac: float = 0.45
    vibrato_cents: float = 0.0
    vibrato_rate_hz: float = 5.3
    vibrato_delay_s: float = 0.16
    pick_pos_override: Optional[float] = None
    brightness_override: Optional[float] = None
    tune_offset_cents: float = 0.0
    ring_out_s: float = 0.25
    sustain_pedal: bool = False


@dataclass
class HumanizeConfig:
    timing_jitter_ms: float = 8.0
    groove_drift_ms: float = 10.0
    velocity_jitter: float = 0.08
    tune_jitter_cents: float = 3.2
    fret_jitter_cents: float = 2.2
    pick_pos_jitter: float = 0.025
    brightness_jitter: float = 0.06
    strum_jitter_ms: float = 3.2
    fret_noise_amt: float = 0.45
    vibrato_rate_jitter: float = 0.35
    vibrato_depth_jitter: float = 0.15


class Humanizer:
    def __init__(self, cfg: Optional[HumanizeConfig] = None, seed: int = 42):
        self.cfg = cfg or HumanizeConfig()
        self.rng = np.random.default_rng(seed)
        self.string_tune_bias: Dict[int, float] = {}

    def get_string_tune_cents(self, string_idx: int) -> float:
        if string_idx not in self.string_tune_bias:
            self.string_tune_bias[string_idx] = float(
                np.clip(self.rng.normal(0.0, self.cfg.tune_jitter_cents), -12.0, 12.0)
            )
        return self.string_tune_bias[string_idx]

    def humanize_events(self, events: Sequence[NoteEvent], apply_string_tune: bool = True) -> List[NoteEvent]:
        if not events:
            return []
        ordered = sorted(events, key=lambda e: e.start_s)
        drift_ms = 0.0
        out: List[NoteEvent] = []
        for ev in ordered:
            drift_ms = 0.88 * drift_ms + float(self.rng.normal(0.0, self.cfg.groove_drift_ms * 0.35))
            drift_ms = float(np.clip(drift_ms, -self.cfg.groove_drift_ms * 1.5, self.cfg.groove_drift_ms * 1.5))
            micro_ms = float(np.clip(self.rng.normal(0.0, self.cfg.timing_jitter_ms), -30.0, 30.0))

            s_idx = ev.string if ev.string is not None else 0
            new_start = max(0.0, ev.start_s + (drift_ms + micro_ms) / 1000.0)
            new_vel = float(np.clip(ev.velocity + self.rng.normal(0.0, self.cfg.velocity_jitter), 0.10, 1.0))
            fret_c = float(np.clip(self.rng.normal(0.4, self.cfg.fret_jitter_cents), -8.0, 10.0)) if apply_string_tune else 0.0
            str_c = self.get_string_tune_cents(s_idx) if apply_string_tune else 0.0

            ev_d = dict(ev.__dict__)
            ev_d.update(
                start_s=new_start,
                dur_s=max(0.03, ev.dur_s),
                velocity=new_vel,
                mute_amount=float(np.clip(ev.mute_amount + self.rng.normal(0.0, 0.04), 0.1, 0.98)),
                vibrato_cents=max(0.0, ev.vibrato_cents * (1.0 + float(self.rng.normal(0.0, self.cfg.vibrato_depth_jitter)))),
                vibrato_rate_hz=max(2.5, ev.vibrato_rate_hz + float(self.rng.normal(0.0, self.cfg.vibrato_rate_jitter))),
                vibrato_delay_s=max(0.04, ev.vibrato_delay_s + float(self.rng.normal(0.0, 0.025))),
                tune_offset_cents=ev.tune_offset_cents + str_c + fret_c,
            )
            out.append(NoteEvent(**ev_d))
        return out


# =============================================================================
# 3. PHYSICAL MODELING GUITAR & BASS ENGINE
# =============================================================================

@dataclass
class GuitarSpec:
    name: str
    kind: str = "electric"  # 'acoustic', 'nylon', 'electric', 'bass'
    tuning: List[int] = field(default_factory=lambda: list(TUNINGS["standard"]))
    pick_pos: float = 0.16
    brightness: float = 0.65
    decay_s: float = 4.2
    stiffness: float = 0.07
    pluck_hardness: float = 0.65
    dual_pol_detune_cents: float = 0.7
    dual_pol_mix: float = 0.35
    pluck_droop_cents: float = 12.0
    fret_buzz: float = 0.15
    sympathetic_amt: float = 0.035
    body_mix: float = 0.0
    body_size: float = 1.0
    pickup_pos: float = 0.10
    pickup_res_hz: float = 2600.0
    pickup_res_q: float = 1.8
    pickup_res_db: float = 4.5
    pickup_lpf_hz: float = 5800.0
    is_12string: bool = False


GUITAR_PRESETS: Dict[str, GuitarSpec] = {
    "acoustic_dreadnought": GuitarSpec(
        "acoustic_dreadnought", "acoustic", pick_pos=0.19, brightness=0.72, decay_s=4.4, stiffness=0.09,
        pluck_hardness=0.70, dual_pol_detune_cents=0.9, dual_pol_mix=0.40, pluck_droop_cents=14.0,
        fret_buzz=0.14, sympathetic_amt=0.055, body_mix=0.68, body_size=1.0, pickup_pos=0.0, pickup_lpf_hz=12000.0,
    ),
    "acoustic_fingerstyle": GuitarSpec(
        "acoustic_fingerstyle", "acoustic", pick_pos=0.25, brightness=0.58, decay_s=4.8, stiffness=0.08,
        pluck_hardness=0.34, dual_pol_detune_cents=0.7, dual_pol_mix=0.38, pluck_droop_cents=9.0,
        fret_buzz=0.06, sympathetic_amt=0.06, body_mix=0.74, body_size=1.04, pickup_pos=0.0, pickup_lpf_hz=10500.0,
    ),
    "acoustic_nylon": GuitarSpec(
        "acoustic_nylon", "nylon", pick_pos=0.27, brightness=0.42, decay_s=3.4, stiffness=0.03,
        pluck_hardness=0.25, dual_pol_detune_cents=0.5, dual_pol_mix=0.30, pluck_droop_cents=16.0,
        fret_buzz=0.04, sympathetic_amt=0.04, body_mix=0.78, body_size=0.96, pickup_pos=0.0, pickup_lpf_hz=7200.0,
    ),
    "acoustic_12string": GuitarSpec(
        "acoustic_12string", "acoustic", pick_pos=0.18, brightness=0.78, decay_s=4.8, stiffness=0.08,
        pluck_hardness=0.72, dual_pol_detune_cents=1.1, dual_pol_mix=0.40, pluck_droop_cents=11.0,
        fret_buzz=0.10, sympathetic_amt=0.065, body_mix=0.65, body_size=0.94, pickup_pos=0.0, pickup_lpf_hz=13000.0,
        is_12string=True,
    ),
    "electric_strat_neck": GuitarSpec(
        "electric_strat_neck", "electric", pick_pos=0.17, brightness=0.74, decay_s=5.2, stiffness=0.06,
        pluck_hardness=0.65, dual_pol_detune_cents=0.6, dual_pol_mix=0.32, pluck_droop_cents=11.0,
        fret_buzz=0.12, sympathetic_amt=0.018, pickup_pos=0.24, pickup_res_hz=3750.0, pickup_res_q=2.2,
        pickup_res_db=5.5, pickup_lpf_hz=6200.0,
    ),
    "electric_strat_bridge": GuitarSpec(
        "electric_strat_bridge", "electric", pick_pos=0.11, brightness=0.82, decay_s=4.9, stiffness=0.06,
        pluck_hardness=0.76, dual_pol_detune_cents=0.6, dual_pol_mix=0.30, pluck_droop_cents=12.0,
        fret_buzz=0.14, sympathetic_amt=0.015, pickup_pos=0.08, pickup_res_hz=4100.0, pickup_res_q=2.3,
        pickup_res_db=6.0, pickup_lpf_hz=6800.0,
    ),
    "electric_tele_twang": GuitarSpec(
        "electric_tele_twang", "electric", pick_pos=0.10, brightness=0.84, decay_s=5.0, stiffness=0.065,
        pluck_hardness=0.82, dual_pol_detune_cents=0.5, dual_pol_mix=0.28, pluck_droop_cents=13.0,
        fret_buzz=0.16, sympathetic_amt=0.016, pickup_pos=0.075, pickup_res_hz=4350.0, pickup_res_q=2.4,
        pickup_res_db=6.5, pickup_lpf_hz=7200.0,
    ),
    "electric_les_paul": GuitarSpec(
        "electric_les_paul", "electric", pick_pos=0.14, brightness=0.64, decay_s=6.0, stiffness=0.075,
        pluck_hardness=0.72, dual_pol_detune_cents=0.7, dual_pol_mix=0.35, pluck_droop_cents=10.0,
        fret_buzz=0.14, sympathetic_amt=0.02, pickup_pos=0.095, pickup_res_hz=2250.0, pickup_res_q=1.7,
        pickup_res_db=5.0, pickup_lpf_hz=4700.0,
    ),
    "electric_metal_7string": GuitarSpec(
        "electric_metal_7string", "electric", tuning=list(TUNINGS["seven_string"]),
        pick_pos=0.11, brightness=0.76, decay_s=5.4, stiffness=0.085, pluck_hardness=0.88,
        dual_pol_detune_cents=0.45, dual_pol_mix=0.25, pluck_droop_cents=9.0, fret_buzz=0.18,
        sympathetic_amt=0.01, pickup_pos=0.075, pickup_res_hz=2650.0, pickup_res_q=2.2,
        pickup_res_db=5.8, pickup_lpf_hz=5400.0,
    ),
    "electric_jazz_hollow": GuitarSpec(
        "electric_jazz_hollow", "electric", pick_pos=0.22, brightness=0.48, decay_s=4.8, stiffness=0.055,
        pluck_hardness=0.42, dual_pol_detune_cents=0.8, dual_pol_mix=0.36, pluck_droop_cents=7.0,
        fret_buzz=0.05, sympathetic_amt=0.03, body_mix=0.24, body_size=0.92, pickup_pos=0.23,
        pickup_res_hz=1850.0, pickup_res_q=1.5, pickup_res_db=3.8, pickup_lpf_hz=3700.0,
    ),
    "bass_pbass": GuitarSpec(
        "bass_pbass", "bass", tuning=list(TUNINGS["bass_4"]), pick_pos=0.19, brightness=0.52,
        decay_s=4.2, stiffness=0.13, pluck_hardness=0.48, dual_pol_detune_cents=0.5, dual_pol_mix=0.25,
        pluck_droop_cents=15.0, fret_buzz=0.18, sympathetic_amt=0.01, pickup_pos=0.17,
        pickup_res_hz=1250.0, pickup_res_q=1.6, pickup_res_db=4.2, pickup_lpf_hz=3100.0,
    ),
    "bass_jazz": GuitarSpec(
        "bass_jazz", "bass", tuning=list(TUNINGS["bass_4"]), pick_pos=0.14, brightness=0.66,
        decay_s=4.4, stiffness=0.12, pluck_hardness=0.68, dual_pol_detune_cents=0.5, dual_pol_mix=0.28,
        pluck_droop_cents=14.0, fret_buzz=0.22, sympathetic_amt=0.01, pickup_pos=0.10,
        pickup_res_hz=1750.0, pickup_res_q=1.9, pickup_res_db=4.8, pickup_lpf_hz=4100.0,
    ),
    "bass_acoustic_upright": GuitarSpec(
        "bass_acoustic_upright", "bass", tuning=list(TUNINGS["bass_4"]), pick_pos=0.26, brightness=0.44,
        decay_s=3.2, stiffness=0.10, pluck_hardness=0.28, dual_pol_detune_cents=0.7, dual_pol_mix=0.35,
        pluck_droop_cents=18.0, fret_buzz=0.10, sympathetic_amt=0.03, body_mix=0.72, body_size=0.48,
        pickup_pos=0.0, pickup_res_db=0.0, pickup_lpf_hz=4800.0,
    ),
}


class PhysicalGuitarEngine:
    """Dual-polarization fractional-delay waveguide guitar & bass synthesizer."""

    def __init__(self, spec: GuitarSpec, sr: int = 48000, seed: int = 101):
        self.spec = spec
        self.sr = sr
        self.rng = np.random.default_rng(seed)

    def _allocate_strings(self, events: List[NoteEvent]) -> Dict[int, List[NoteEvent]]:
        tuning = self.spec.tuning
        n_strings = len(tuning)
        last_end = [-1.0] * n_strings
        last_midi = [float(t) for t in tuning]
        by_str: Dict[int, List[NoteEvent]] = {i: [] for i in range(n_strings)}

        for ev in sorted(events, key=lambda e: e.start_s):
            if ev.string is not None and 0 <= ev.string < n_strings:
                chosen = ev.string
            else:
                candidates = []
                for s_i, open_m in enumerate(tuning):
                    fret = ev.midi - open_m
                    if -0.5 <= fret <= 24.5:
                        busy_pen = 100.0 if last_end[s_i] > ev.start_s + 0.005 else 0.0
                        if ev.articulation in ("hammer_on", "pull_off", "slide") and abs(last_end[s_i] - ev.start_s) < 0.06:
                            dist_pen = abs(ev.midi - last_midi[s_i]) * 0.5 - 40.0
                        else:
                            fret_pen = abs(fret - 5.0) * 0.4 + (10.0 if fret > 15 else 0.0)
                            dist_pen = busy_pen + fret_pen + abs(ev.midi - last_midi[s_i]) * 0.2
                        candidates.append((dist_pen, s_i))
                if candidates:
                    candidates.sort(key=lambda x: x[0])
                    chosen = candidates[0][1]
                else:
                    chosen = int(np.argmin([abs(ev.midi - (t + 5)) for t in tuning]))

            ev_copy = NoteEvent(**ev.__dict__)
            ev_copy.string = chosen
            by_str[chosen].append(ev_copy)
            last_end[chosen] = ev.start_s + ev.dur_s
            last_midi[chosen] = ev.midi
        return by_str

    def _split_into_phrases(self, str_events: List[NoteEvent]) -> List[List[NoteEvent]]:
        if not str_events:
            return []
        phrases: List[List[NoteEvent]] = [[str_events[0]]]
        for ev in str_events[1:]:
            prev = phrases[-1][-1]
            gap = ev.start_s - (prev.start_s + prev.dur_s)
            if ev.articulation in ("hammer_on", "pull_off", "slide") or gap < 0.45:
                phrases[-1].append(ev)
            else:
                phrases.append([ev])
        return phrases

    def _render_single_string_phrase(
        self,
        phrase: List[NoteEvent],
        octave_shift: float = 0.0,
        extra_detune_cents: float = 0.0,
        start_delay_s: float = 0.0,
        gain_scale: float = 1.0,
        humanize_cfg: Optional[HumanizeConfig] = None,
    ) -> Tuple[int, np.ndarray]:
        sr = self.sr
        spec = self.spec
        hcfg = humanize_cfg or HumanizeConfig()

        t0_phrase = max(0.0, phrase[0].start_s + start_delay_s)
        max_ring = max(e.ring_out_s for e in phrase)
        t_end_phrase = max(e.start_s + e.dur_s for e in phrase) + start_delay_s + max(0.6, max_ring + 0.85)
        n_samples = max(256, int(math.ceil((t_end_phrase - t0_phrase) * sr)))

        def rel_idx(t_abs: float) -> int:
            return int(np.clip(round((t_abs + start_delay_s - t0_phrase) * sr), 0, n_samples - 1))

        init_midi = phrase[0].midi + octave_shift + (phrase[0].tune_offset_cents + extra_detune_cents) / 100.0
        midi_vec = np.full(n_samples, init_midi, dtype=np.float64)
        t60_vec = np.full(n_samples, spec.decay_s, dtype=np.float64)
        mute_mask = np.zeros(n_samples, dtype=np.float64)
        pre_pick_damp = np.zeros(n_samples, dtype=bool)

        for idx_ev, ev in enumerate(phrase):
            i_start = rel_idx(ev.start_s)
            i_end = min(n_samples, max(i_start + 8, rel_idx(ev.start_s + ev.dur_s)))

            m_target = ev.midi + octave_shift + (ev.tune_offset_cents + extra_detune_cents) / 100.0
            if ev.articulation == "harmonic":
                m_target += 12.0 * math.log2(max(2, ev.harmonic_n))
            elif ev.articulation == "pinch_harmonic":
                m_target += 12.0 * math.log2(max(2, min(4, ev.harmonic_n)))

            if idx_ev > 0 and ev.articulation in ("hammer_on", "pull_off"):
                trans = min(int(0.0065 * sr), max(1, i_end - i_start))
                prev_m = midi_vec[max(0, i_start - 1)]
                alpha = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, trans)))
                midi_vec[i_start:i_start + trans] = prev_m + (m_target - prev_m) * alpha
                midi_vec[i_start + trans:] = m_target
            elif ev.articulation == "slide":
                if ev.slide_to_midi is not None:
                    m_from = m_target
                    m_to = ev.slide_to_midi + octave_shift + (ev.tune_offset_cents + extra_detune_cents) / 100.0
                elif idx_ev > 0:
                    m_from, m_to = midi_vec[max(0, i_start - 1)], m_target
                else:
                    m_from, m_to = m_target - 2.0, m_target
                dur_sl_s = ev.slide_dur_s if ev.slide_dur_s is not None else min(0.24, ev.dur_s * 0.6)
                sl_n = min(i_end - i_start, max(16, int(dur_sl_s * sr)))
                alpha = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, sl_n)))
                midi_vec[i_start:i_start + sl_n] = m_from + (m_to - m_from) * alpha
                midi_vec[i_start + sl_n:] = m_to
            else:
                midi_vec[i_start:] = m_target
                if idx_ev > 0 and ev.articulation in ("normal", "palm_mute", "dead_note", "rake", "slap", "pop"):
                    d_w = min(i_start, int(0.005 * sr))
                    pre_pick_damp[i_start - d_w:i_start] = True

            if ev.articulation == "pick_scrape":
                midi_vec[i_start:i_end] -= np.linspace(0.0, 11.0, i_end - i_start)

            if abs(ev.bend_semitones) > 1e-4 and i_end > i_start:
                u = np.linspace(0.0, 1.0, i_end - i_start)
                d0 = float(np.clip(ev.bend_delay_frac, 0.02, 0.7))
                p0 = float(np.clip(ev.bend_peak_frac, d0 + 0.05, 0.9))
                up = np.clip((u - d0) / max(0.04, p0 - d0), 0.0, 1.0)
                if ev.bend_release:
                    dn = np.clip((u - p0) / max(0.05, 0.92 - p0), 0.0, 1.0)
                    curve = np.sin(0.5 * np.pi * up) * np.cos(0.5 * np.pi * dn)
                else:
                    curve = np.sin(0.5 * np.pi * up)
                midi_vec[i_start:i_end] += ev.bend_semitones * curve

            if ev.vibrato_cents > 0.1 and i_end > i_start:
                t_loc = np.arange(i_end - i_start, dtype=np.float64) / sr
                ramp = np.where(t_loc > ev.vibrato_de[Olay_s, 1.0 - np.exp(-np.maximum(0.0, t_loc - ev.vibrato_delay_s) / 0.20), 0.0)
                midi_vec[i_start:i_end] += (ev.vibrato_cents / 100.0) * ramp * np.sin(2.0 * np.pi * ev.vibrato_rate_hz * t_loc)

            if ev.articulation in ("normal", "palm_mute", "pinch_harmonic", "slap", "pop") and spec.pluck_droop_cents > 0.1:
                droop_n = min(n_samples - i_start, int(0.14 * sr))
                t_d = np.arange(droop_n, dtype=np.float64) / sr
                mult = 1.6 if ev.articulation in ("slap", "pop") else 1.0
                midi_vec[i_start:i_start + droop_n] += (spec.pluck_droop_cents * mult / 100.0) * (ev.velocity ** 1.4) * np.exp(-t_d / 0.028)

            next_start = rel_idx(phrase[idx_ev + 1].start_s) if idx_ev + 1 < len(phrase) else n_samples
            span_end = min(n_samples, max(i_end, next_start))
            if ev.articulation == "palm_mute":
                pm = float(np.clip(ev.mute_amount, 0.1, 0.98))
                t60_vec[i_start:span_end] = max(0.09, spec.decay_s * (0.14 - 0.10 * pm))
                mute_mask[i_start:span_end] = pm
            elif ev.articulation == "dead_note":
                t60_vec[i_start:span_end] = 0.055
                mute_mask[i_start:span_end] = 0.95
            elif ev.articulation in ("harmonic", "pinch_harmonic"):
                t60_vec[i_start:span_end] = spec.decay_s * 1.45
            else:
                t60_vec[i_start:span_end] = spec.decay_s

        last_ev = phrase[-1]
        i_release = min(n_samples, rel_idx(last_ev.start_s + last_ev.dur_s + last_ev.ring_out_s))
        if i_release < n_samples:
            t60_vec[i_release:] = 0.18
            mute_mask[i_release:] = np.maximum(mute_mask[i_release:], 0.55)

        freq_vec = np.clip(midi_to_freq(midi_vec), 24.0, 4200.0)
        med_freq = float(np.median(freq_vec))

        ov_b = [e.brightness_override for e in phrase if e.brightness_override is not None]
        base_b = float(np.mean(ov_b)) if ov_b else spec.brightness
        avg_bright = float(np.clip(base_b + self.rng.normal(0.0, hcfg.brightness_jitter), 0.12, 0.98))

        if spec.kind == "nylon":
            fc_shelf = min(sr * 0.35, 1450.0 + 1350.0 * avg_bright)
            hf_db_per_s = 78.0 * (1.20 - 0.65 * avg_bright)
        elif spec.kind == "bass":
            fc_shelf = min(sr * 0.35, 1200.0 + 1600.0 * avg_bright)
            hf_db_per_s = 32.0 * (1.15 - 0.65 * avg_bright)
        else:
            fc_shelf = min(sr * 0.40, 2200.0 + 2400.0 * avg_bright)
            hf_db_per_s = (35.0 if spec.kind == "acoustic" else 28.0) * (1.20 - 0.70 * avg_bright)

        hf_db_per_cycle = float(np.clip(hf_db_per_s / max(45.0, med_freq), 0.035, 1.45))
        g_hf = 10.0 ** (-hf_db_per_cycle / 20.0)
        K_sh = math.tan(math.pi * fc_shelf / sr)
        b_lp = np.array([(g_hf + K_sh) / (1.0 + K_sh), (K_sh - g_hf) / (1.0 + K_sh)], dtype=np.float64)
        a_lp_den = np.array([1.0, (K_sh - 1.0) / (1.0 + K_sh)], dtype=np.float64)

        stiff_scale = 1.0 if med_freq < 180.0 else (0.55 if med_freq < 330.0 else 0.25)
        ap_c = -float(np.clip(spec.stiffness * stiff_scale, 0.0, 0.25))
        b_ap = np.array([ap_c, 1.0], dtype=np.float64)
        a_ap = np.array([1.0, ap_c], dtype=np.float64)

        b_loop = np.ascontiguousarray(np.convolve(b_lp, b_ap), dtype=np.float64)
        a_loop = np.ascontiguousarray(np.convolve(a_lp_den, a_ap), dtype=np.float64)

        w_vec = 2.0 * np.pi * freq_vec / sr
        z_inv = np.exp(-1j * w_vec)
        num = sum(bk * (z_inv ** k_b) for k_b, bk in enumerate(b_loop))
        den = sum(ak * (z_inv ** k_a) for k_a, ak in enumerate(a_loop))
        H_w = num / den
        phase_delay_vec = -np.angle(H_w) / np.maximum(w_vec, 1e-6)
        mag_w = np.abs(H_w)

        target_gain = 10.0 ** (-3.0 / np.maximum(0.025, freq_vec * t60_vec))
        loss_vec = np.minimum(0.99997, target_gain / np.maximum(1e-5, mag_w))
        loss_vec[pre_pick_damp] *= 0.45
        D_vec = np.maximum(6.0, (sr / freq_vec) - phase_delay_vec)

        exc_full = np.zeros(n_samples, dtype=np.float64)
        palm_thump = np.zeros(n_samples, dtype=np.float64)
        fret_noise_bus = np.zeros(n_samples, dtype=np.float64)

        for idx_ev, ev in enumerate(phrase):
            i0 = rel_idx(ev.start_s)
            f0 = float(freq_vec[min(i0, n_samples - 1)])
            D0 = sr / f0
            vel = float(ev.velocity)
            art = ev.articulation
            ppos = ev.pick_pos_override if ev.pick_pos_override is not None else spec.pick_pos
            ppos = float(np.clip(ppos + self.rng.normal(0.0, hcfg.pick_pos_jitter), 0.04, 0.46))

            if art in ("normal", "palm_mute", "harmonic", "pinch_harmonic", "rake", "slap", "pop"):
                d_int = max(8, int(round(D0)))
                avail = n_samples - i0
                tri_len = min(avail, d_int)
                if tri_len >= 4:
                    tri_x = np.linspace(0.0, 1.0, d_int, endpoint=False)[:tri_len]
                    tri = np.where(tri_x < ppos, tri_x / ppos, (1.0 - tri_x) / (1.0 - ppos))
                    tri -= np.mean(tri)
                    if spec.pluck_hardness < 0.45 and art not in ("slap", "pop"):
                        tri = np.convolve(tri, [0.25, 0.5, 0.25], mode="same")
                    amp_tri = 0.46 * vel * (0.45 if art == "palm_mute" else (0.55 if art == "rake" else (1.25 if art in ("slap", "pop") else 1.0)))
                    if art == "harmonic":
                        amp_tri *= 0.72
                    exc_full[i0:i0 + tri_len] += tri * amp_tri

                blen = min(avail, max(48, int(D0 * 1.15)))
                if blen > 10:
                    noise = self.rng.standard_normal(blen)
                    noise -= np.mean(noise)
                    pd = max(1, int(round(ppos * D0)))
                    comb = noise.copy()
                    if pd < blen:
                        comb[pd:] -= 0.86 * noise[:-pd]
                    comb *= np.hanning(blen * 2)[blen:]
                    pk_fc = min(0.44 * sr, 1800.0 + 7500.0 * spec.pluck_hardness * (0.4 + 0.6 * vel))
                    if art == "palm_mute":
                        pk_fc = min(pk_fc, 2200.0)
                    elif art in ("slap", "pop"):
                        pk_fc = min(0.44 * sr, 4200.0 + 3500.0 * vel)
                    b_pk, a_pk = _safe_butter(2, pk_fc, "low", sr, output="ba")
                    comb_f = signal.lfilter(b_pk, a_pk, comb)
                    amp_n = 0.42 * vel * (0.38 + 0.72 * spec.pluck_hardness)
                    if art == "palm_mute":
                        amp_n *= 0.55
                    elif art in ("slap", "pop"):
                        amp_n *= 1.35
                    exc_full[i0:i0 + blen] += comb_f * amp_n

                if art in ("palm_mute", "slap"):
                    th_len = min(avail, int(0.045 * sr))
                    t_th = np.arange(th_len, dtype=np.float64) / sr
                    f_th = (125.0 + 25.0 * vel) if art == "palm_mute" else (190.0 + 40.0 * vel)
                    thump = np.sin(2.0 * np.pi * f_th * t_th) * np.exp(-t_th / 0.011)
                    palm_thump[i0:i0 + th_len] += thump * 0.16 * vel * (ev.mute_amount if art == "palm_mute" else 1.1)

                if art == "pinch_harmonic":
                    sq_len = min(avail, int(0.055 * sr))
                    t_sq = np.arange(sq_len, dtype=np.float64) / sr
                    squeal = np.sin(2.0 * np.pi * f0 * (1.0 + 0.35 * np.exp(-t_sq / 0.012)) * t_sq) * np.exp(-t_sq / 0.022)
                    exc_full[i0:i0 + sq_len] += squeal * 0.25 * vel

            elif art in ("hammer_on", "pull_off"):
                blen = min(n_samples - i0, max(24, int(D0 * 0.65)))
                if blen > 8:
                    noise = self.rng.standard_normal(blen)
                    noise -= np.mean(noise)
                    b_pk, a_pk = _safe_butter(2, 1500.0 + 1200.0 * vel, "low", sr, output="ba")
                    exc_full[i0:i0 + blen] += signal.lfilter(b_pk, a_pk, noise * np.hanning(blen)) * 0.19 * vel

            elif art == "dead_note":
                blen = min(n_samples - i0, int(0.032 * sr))
                if blen > 8:
                    sos_dn = _safe_butter(2, (450.0, 3200.0), "band", sr, output="sos")
                    chk = signal.sosfilt(sos_dn, self.rng.standard_normal(blen)) * np.exp(-np.arange(blen) / (0.008 * sr))
                    exc_full[i0:i0 + blen] += chk * 0.48 * vel

            elif art == "pick_scrape":
                slen = min(n_samples - i0, i_end - i0)
                if slen > 32:
                    t_s = np.arange(slen, dtype=np.float64) / sr
                    phase = 2.0 * np.pi * np.cumsum(140.0 * np.exp(-t_s / max(0.08, slen / (2.5 * sr))) + 35.0) / sr
                    sos_sc = _safe_butter(2, (900.0, 4800.0), "band", sr, output="sos")
                    exc_full[i0:i0 + slen] += signal.sosfilt(sos_sc, (0.5 + 0.5 * np.sin(phase)) * self.rng.standard_normal(slen)) * 0.42 * vel

            if art == "slide" or (idx_ev > 0 and abs(ev.midi - phrase[idx_ev - 1].midi) >= 4.0 and hcfg.fret_noise_amt > 0.01):
                sq_dur = int((0.11 if art == "slide" else 0.045) * sr)
                sq_start = max(0, i0 - (0 if art == "slide" else int(0.025 * sr)))
                sq_len = min(n_samples - sq_start, sq_dur)
                if sq_len > 24:
                    sos_sq = _safe_butter(2, (1900.0, 4300.0), "band", sr, output="sos")
                    sq_sig = signal.sosfilt(sos_sq, self.rng.standard_normal(sq_len)) * np.hanning(sq_len)
                    fret_noise_bus[sq_start:sq_start + sq_len] += sq_sig * (0.040 if art == "slide" else 0.018) * hcfg.fret_noise_amt * vel

        def run_waveguide(D_arr: np.ndarray, exc_arr: np.ndarray, extra_damp: float = 1.0) -> np.ndarray:
            pad = int(math.ceil(float(np.max(D_arr)))) + 16
            full_buf = np.zeros(pad + n_samples, dtype=np.float64)
            read_pos = (pad + np.arange(n_samples, dtype=np.float64)) - D_arr
            i0_all = np.floor(read_pos).astype(np.int64)
            mu = read_pos - i0_all
            c0 = -mu * (mu - 1.0) * (mu - 2.0) / 6.0
            c1 = (mu + 1.0) * (mu - 1.0) * (mu - 2.0) / 2.0
            c2 = -(mu + 1.0) * mu * (mu - 2.0) / 2.0
            c3 = (mu + 1.0) * mu * (mu - 1.0) / 6.0
            zi = np.zeros(max(len(a_loop), len(b_loop)) - 1, dtype=np.float64)
            loss_eff = np.power(loss_vec, extra_damp)
            idx = 0
            while idx < n_samples:
                min_D = float(np.min(D_arr[idx:min(n_samples, idx + 512)]))
                K = max(1, min(512, int(min_D) - 3, n_samples - idx))
                sl = slice(idx, idx + K)
                i_r = i0_all[sl]
                delayed = c0[sl] * full_buf[i_r - 1] + c1[sl] * full_buf[i_r] + c2[sl] * full_buf[i_r + 1] + c3[sl] * full_buf[i_r + 2]
                filtered, zi = _fast_lfilter(b_loop, a_loop, delayed, zi)
                full_buf[pad + idx:pad + idx + K] = filtered * loss_eff[sl] + exc_arr[sl]
                idx += K
            return full_buf[pad:]

        y_vert = run_waveguide(D_vec, exc_full, extra_damp=1.0)
        if spec.dual_pol_mix > 0.01:
            D_horiz = np.maximum(6.0, D_vec / (2.0 ** (spec.dual_pol_detune_cents / 1200.0)))
            y_horiz = run_waveguide(D_horiz, exc_full * 0.55, extra_damp=0.72)
            y_str = (1.0 - 0.35 * spec.dual_pol_mix) * y_vert + spec.dual_pol_mix * y_horiz
        else:
            y_str = y_vert

        if np.any(mute_mask > 0.01):
            y_muted = signal.sosfilt(_safe_butter(2, 620.0, "low", sr), y_str)
            blend = np.clip(mute_mask * 0.85, 0.0, 0.88)
            y_str = (1.0 - blend) * y_str + blend * y_muted

        if spec.fret_buzz > 0.02 and med_freq < 220.0:
            thresh = 0.24 - 0.12 * spec.fret_buzz
            buzz_part = np.where(y_str > thresh, thresh + 0.35 * (y_str - thresh), y_str)
            y_str = (1.0 - 0.35 * spec.fret_buzz) * y_str + (0.35 * spec.fret_buzz) * buzz_part

        if spec.pickup_pos > 0.01:
            comb_d = max(1, int(round(spec.pickup_pos * (sr / med_freq))))
            if comb_d < n_samples:
                fund_gain = max(0.35, 2.0 * abs(math.sin(math.pi * spec.pickup_pos)))
                pu_scale = min(1.3, 0.52 / fund_gain)
                y_pu = y_str.copy()
                y_pu[comb_d:] -= 0.82 * y_str[:-comb_d]
                y_str = y_pu * pu_scale

        y_total = (y_str + palm_thump + fret_noise_bus) * gain_scale
        y_total = signal.sosfilt(_safe_butter(2, 24.0, "high", sr), y_total)
        return int(round(t0_phrase * sr)), y_total

    def _apply_sympathetic_strings(self, dry_mono: np.ndarray) -> np.ndarray:
        if self.spec.sympathetic_amt <= 0.002:
            return dry_mono
        sr = self.sr
        symp = np.zeros_like(dry_mono)
        for open_m in self.spec.tuning:
            f = float(midi_to_freq(open_m))
            if f >= 0.4 * sr:
                continue
            w0 = 2.0 * math.pi * f / sr
            r = math.exp(-math.pi * 2.2 / sr)
            b = np.array([1.0 - r, 0.0, -(1.0 - r)], dtype=np.float64) * 0.25
            a = np.array([1.0, -2.0 * r * math.cos(w0), r * r], dtype=np.float64)
            symp += signal.lfilter(b, a, dry_mono)
        return dry_mono + self.spec.sympathetic_amt * symp

    def _apply_body_and_pickup(self, x: np.ndarray) -> np.ndarray:
        sr = self.sr
        spec = self.spec
        y = x.copy()
        if spec.body_mix > 0.01:
            s = spec.body_size
            modes = [(102.0 * s, 6.2, 0.95), (204.0 * s, 7.5, 1.10), (405.0 * s, 5.5, 0.55), (670.0 * s, 4.8, 0.35), (1180.0 * s, 4.0, 0.22)]
            body_out = np.zeros_like(y)
            for fc, Q, wt in modes:
                if fc >= 0.44 * sr or fc <= 20.0:
                    continue
                w0 = 2.0 * math.pi * fc / sr
                alpha = math.sin(w0) / (2.0 * Q)
                body_out += wt * signal.lfilter([alpha, 0.0, -alpha], [1.0 + alpha, -2.0 * math.cos(w0), 1.0 - alpha], y)
            y = (1.0 - 0.42 * spec.body_mix) * y + spec.body_mix * body_out * 0.55

        if spec.pickup_res_db > 0.1 and spec.pickup_res_hz < 0.45 * sr:
            A = 10.0 ** (spec.pickup_res_db / 40.0)
            w0 = 2.0 * math.pi * spec.pickup_res_hz / sr
            alpha = math.sin(w0) / (2.0 * spec.pickup_res_q)
            b0, b1, b2 = 1.0 + alpha * A, -2.0 * math.cos(w0), 1.0 - alpha * A
            a0, a1, a2 = 1.0 + alpha / A, -2.0 * math.cos(w0), 1.0 - alpha / A
            y = signal.lfilter([b0 / a0, b1 / a0, b2 / a0], [1.0, a1 / a0, a2 / a0], y)

        if spec.pickup_lpf_hz < 0.45 * sr:
            y = signal.sosfilt(_safe_butter(2, spec.pickup_lpf_hz, "low", sr), y)
        return y

    def render(
        self,
        events: Sequence[NoteEvent],
        humanize: Optional[HumanizeConfig] = None,
        seed: int = 101,
        total_duration_s: Optional[float] = None,
    ) -> np.ndarray:
        if not events:
            return np.zeros(int((total_duration_s or 1.0) * self.sr), dtype=np.float64)

        self.rng = np.random.default_rng(seed)
        hcfg = humanize if humanize is not None else HumanizeConfig()
        hum_events = Humanizer(hcfg, seed=seed + 17).humanize_events(events, apply_string_tune=True)
        by_str = self._allocate_strings(hum_events)
        rendered_segments: List[Tuple[int, np.ndarray]] = []

        for s_idx, str_evs in by_str.items():
            if not str_evs:
                continue
            for phrase in self._split_into_phrases(str_evs):
                rendered_segments.append(
                    self._render_single_string_phrase(phrase, humanize_cfg=hcfg)
                )
                if self.spec.is_12string:
                    oct_sh = 12.0 if s_idx < 4 else 0.0
                    det_c = float(self.rng.uniform(2.5, 6.5)) * (1.0 if self.rng.random() > 0.5 else -1.0)
                    lag_s = float(self.rng.uniform(0.0015, 0.0042))
                    rendered_segments.append(
                        self._render_single_string_phrase(
                            phrase, octave_shift=oct_sh, extra_detune_cents=det_c,
                            start_delay_s=lag_s, gain_scale=0.62 if oct_sh > 0 else 0.78, humanize_cfg=hcfg,
                        )
                    )

        if not rendered_segments:
            return np.zeros(int((total_duration_s or 1.0) * self.sr), dtype=np.float64)

        max_len = max(st + len(seg) for st, seg in rendered_segments)
        if total_duration_s is not None:
            max_len = max(max_len, int(math.ceil(total_duration_s * self.sr)))
        mix = np.zeros(max_len, dtype=np.float64)
        for st, seg in rendered_segments:
            mix[st:st + len(seg)] += seg

        return self._apply_body_and_pickup(self._apply_sympathetic_strings(mix))


class GuitarTrack:
    """High-level musical sequencer for guitars and electric/acoustic basses."""

    def __init__(
        self,
        preset: Union[str, GuitarSpec] = "acoustic_dreadnought",
        tuning: Optional[Sequence[int]] = None,
        capo: int = 0,
        sr: int = 48000,
        humanize: Optional[HumanizeConfig] = None,
        seed: int = 101,
    ):
        base_spec = GUITAR_PRESETS[preset] if isinstance(preset, str) else preset
        self.spec = GuitarSpec(**base_spec.__dict__)
        if tuning is not None:
            self.spec.tuning = list(tuning)
        self.capo = capo
        self.sr = sr
        self.humanize = humanize if humanize is not None else HumanizeConfig()
        self.seed = seed
        self.events: List[NoteEvent] = []

    def add_note(self, start_s: float, dur_s: float, note: Union[int, float, str], velocity: float = 0.85, **kwargs) -> "GuitarTrack":
        self.events.append(NoteEvent(start_s=float(start_s), dur_s=float(dur_s), midi=note_to_midi(note), velocity=float(velocity), **kwargs))
        return self

    def add_legato_phrase(
        self,
        start_s: float,
        steps: Sequence[Tuple[Union[int, float, str], float, str]],
        string: Optional[int] = None,
        velocity: float = 0.85,
        vibrato_last_cents: float = 16.0,
    ) -> "GuitarTrack":
        t = float(start_s)
        for i, (note, dur, art) in enumerate(steps):
            self.events.append(NoteEvent(
                start_s=t, dur_s=float(dur), midi=note_to_midi(note),
                velocity=float(velocity * (0.92 if art in ("hammer_on", "pull_off") else 1.0)),
                string=string, articulation=art,
                vibrato_cents=vibrato_last_cents if i == len(steps) - 1 else 0.0,
            ))
            t += float(dur)
        return self

    def add_chord(
        self,
        start_s: float,
        dur_s: float,
        chord: Union[str, Sequence[Union[int, float, str]]],
        direction: str = "down",
        strum_ms: float = 30.0,
        velocity: float = 0.84,
        articulation: str = "normal",
        mute_amount: float = 0.72,
        ring_out_s: float = 0.28,
    ) -> "GuitarTrack":
        if isinstance(chord, str):
            str_notes = parse_chord_to_string_notes(chord, self.spec.tuning, self.capo)
        else:
            str_notes = [(i, note_to_midi(n)) for i, n in enumerate(chord[:len(self.spec.tuning)])]
        if direction == "up":
            str_notes = list(reversed(str_notes))

        n_str = max(1, len(str_notes))
        rng = np.random.default_rng(int(start_s * 1000) + self.seed + len(self.events))
        for k, (s_idx, midi_val) in enumerate(str_notes):
            frac = k / max(1, n_str - 1) if n_str > 1 else 0.0
            sweep = (strum_ms / 1000.0) * (frac ** 0.85)
            jitter = float(rng.normal(0.0, self.humanize.strum_jitter_ms / 1000.0))
            vel_slope = (1.0 - 0.14 * frac) if direction == "down" else (0.86 + 0.14 * frac)
            self.events.append(NoteEvent(
                start_s=max(0.0, start_s + sweep + jitter), dur_s=max(0.04, dur_s - sweep * 0.5),
                midi=midi_val, velocity=float(np.clip(velocity * vel_slope, 0.15, 1.0)),
                string=s_idx, articulation=articulation, mute_amount=mute_amount, ring_out_s=ring_out_s,
            ))
        return self

    def add_strum_pattern(
        self,
        start_s: float,
        chord: Union[str, Sequence[Union[int, float, str]]],
        bpm: float = 120.0,
        pattern: str = "D.DU.UDU",
        step_beats: float = 0.5,
        velocity: float = 0.84,
        strum_ms: float = 30.0,
    ) -> float:
        clean_pat = pattern.replace(" ", "").replace("|", "")
        step_s = (60.0 / bpm) * step_beats
        hits = [(i, ch) for i, ch in enumerate(clean_pat) if ch not in (".", "-")]
        for idx, (step_i, ch) in enumerate(hits):
            t_hit = start_s + step_i * step_s
            next_step = hits[idx + 1][0] if idx + 1 < len(hits) else len(clean_pat)
            dur = max(step_s * 0.85, (next_step - step_i) * step_s * 0.94)
            if ch == "D":
                self.add_chord(t_hit, dur, chord, "down", strum_ms, velocity)
            elif ch == "d":
                self.add_chord(t_hit, dur, chord, "down", strum_ms * 1.15, velocity * 0.72)
            elif ch == "U":
                self.add_chord(t_hit, dur, chord, "up", strum_ms * 0.88, velocity * 0.88)
            elif ch == "u":
                self.add_chord(t_hit, dur, chord, "up", strum_ms * 1.0, velocity * 0.65)
            elif ch == "M":
                self.add_chord(t_hit, step_s * 0.75, chord, "down", strum_ms * 0.65, velocity * 0.92, articulation="palm_mute", mute_amount=0.78, ring_out_s=0.08)
            elif ch == "X":
                self.add_chord(t_hit, step_s * 0.45, chord, "down", 18.0, velocity * 0.75, articulation="dead_note", ring_out_s=0.04)
        return start_s + len(clean_pat) * step_s

    def add_arpeggio(
        self,
        start_s: float,
        chord: Union[str, Sequence[Union[int, float, str]]],
        bpm: float = 120.0,
        order: Sequence[int] = (0, 1, 2, 3, 4, 3, 2, 1),
        step_beats: float = 0.5,
        let_ring: bool = True,
        velocity: float = 0.80,
    ) -> float:
        str_notes = parse_chord_to_string_notes(chord, self.spec.tuning, self.capo) if isinstance(chord, str) else [(i, note_to_midi(n)) for i, n in enumerate(chord[:len(self.spec.tuning)])]
        step_s = (60.0 / bpm) * step_beats
        total_dur = len(order) * step_s
        for k, idx in enumerate(order):
            s_idx, midi_val = str_notes[idx % len(str_notes)]
            t_hit = start_s + k * step_s
            dur = max(step_s * 0.9, (total_dur - k * step_s) if let_ring else step_s * 0.95)
            self.add_note(t_hit, dur, midi_val, velocity=velocity * (1.0 if k % 4 == 0 else 0.88), string=s_idx, ring_out_s=0.45)
        return start_s + total_dur

    def render(self, seed_offset: int = 0, total_duration_s: Optional[float] = None) -> np.ndarray:
        return PhysicalGuitarEngine(self.spec, sr=self.sr, seed=self.seed + seed_offset).render(
            self.events, humanize=self.humanize, seed=self.seed + seed_offset, total_duration_s=total_duration_s,
        )


BassTrack = GuitarTrack


# =============================================================================
# 4. PIANO, ELECTRIC PIANO & TONEWHEEL ORGAN ENGINE
# =============================================================================

@dataclass
class PianoSpec:
    name: str
    kind: str = "acoustic_piano"  # 'acoustic_piano', 'electric_piano', 'wurlitzer', 'organ'
    brightness: float = 0.65
    decay_s: float = 4.5
    inharmonicity: float = 0.00022
    hammer_hardness: float = 0.62
    unison_detune_cents: float = 0.85
    stereo_width: float = 0.65
    tremolo_rate_hz: float = 0.0
    tremolo_depth: float = 0.0
    bark_amt: float = 0.45
    drawbars: Tuple[int, ...] = (8, 6, 8, 6, 3, 2, 0, 2, 3)
    leslie_rate_hz: float = 5.4
    organ_perc_harmonic: int = 3


PIANO_PRESETS: Dict[str, PianoSpec] = {
    "grand_piano": PianoSpec(
        "grand_piano", "acoustic_piano", brightness=0.68, decay_s=4.8,
        inharmonicity=0.00018, hammer_hardness=0.60, unison_detune_cents=0.80, stereo_width=0.68,
    ),
    "bright_grand": PianoSpec(
        "bright_grand", "acoustic_piano", brightness=0.84, decay_s=4.4,
        inharmonicity=0.00020, hammer_hardness=0.80, unison_detune_cents=0.95, stereo_width=0.72,
    ),
    "upright_piano": PianoSpec(
        "upright_piano", "acoustic_piano", brightness=0.52, decay_s=3.4,
        inharmonicity=0.00042, hammer_hardness=0.50, unison_detune_cents=1.80, stereo_width=0.52,
    ),
    "rhodes_ep": PianoSpec(
        "rhodes_ep", "electric_piano", brightness=0.62, decay_s=3.6,
        hammer_hardness=0.55, stereo_width=0.45, tremolo_rate_hz=4.4, tremolo_depth=0.38, bark_amt=0.52,
    ),
    "wurlitzer_ep": PianoSpec(
        "wurlitzer_ep", "wurlitzer", brightness=0.70, decay_s=2.8,
        hammer_hardness=0.72, stereo_width=0.35, tremolo_rate_hz=5.2, tremolo_depth=0.22, bark_amt=0.75,
    ),
    "organ_b3": PianoSpec(
        "organ_b3", "organ", brightness=0.75, decay_s=8.0, stereo_width=0.70,
        drawbars=(8, 6, 8, 7, 3, 4, 0, 2, 3), leslie_rate_hz=5.6, organ_perc_harmonic=3,
    ),
}


class PianoEngine:
    """
    Physical/Modal Keyboard Synthesizer:
    - Acoustic Pianos: Stretched inharmonic stiff-string partials, 1/2/3 unison
      detuned courses, two-stage prompt/aftersound decay, velocity-dependent
      felt hammer knock, damper release thump & stereo key-mapping.
    - Rhodes / Wurlitzer: Asymmetric tine/reed bark, fast-decaying bell clang
      mode, and classic Suitcase stereo tremolo.
    - Hammond B3 Organ: 9-drawbar tonewheels, key click, harmonic percussion,
      and dual-band Leslie rotary speaker simulation.
    """

    def __init__(self, spec: PianoSpec, sr: int = 48000, seed: int = 303):
        self.spec = spec
        self.sr = sr
        self.rng = np.random.default_rng(seed)

    def _render_note(self, ev: NoteEvent) -> Tuple[int, np.ndarray]:
        sr = self.sr
        spec = self.spec
        f0 = float(np.clip(midi_to_freq(ev.midi + ev.tune_offset_cents / 100.0), 22.0, 4400.0))
        vel = float(np.clip(ev.velocity, 0.08, 1.0))

        # Stereo key position across keyboard (A0 left -> C8 right)
        pan = float(np.clip((ev.midi - 21.0) / 87.0, 0.0, 1.0) * 2.0 - 1.0) * spec.stereo_width
        theta = (pan + 1.0) * math.pi * 0.25
        gL, gR = math.cos(theta), math.sin(theta)

        if spec.kind == "organ":
            ring_s = 0.14
            total_s = ev.dur_s + ring_s
            n_samp = max(128, int(math.ceil(total_s * sr)))
            t = np.arange(n_samp, dtype=np.float64) / sr

            ratios = [0.5, 1.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]
            freqs_l, amps_l, dec_l = [], [], []
            for db, rat in zip(spec.drawbars, ratios):
                if db <= 0:
                    continue
                fk = f0 * rat
                if fk < 0.44 * sr:
                    freqs_l.append(fk)
                    amps_l.append((db / 8.0) * 0.14)
                    dec_l.append(0.0)
            # Organ percussion ping (fast harmonic decay)
            f_perc = f0 * spec.organ_perc_harmonic
            if f_perc < 0.44 * sr:
                freqs_l.append(f_perc)
                amps_l.append(0.22 * vel)
                dec_l.append(1.0 / 0.085)

            freqs_arr = np.array(freqs_l, dtype=np.float64)
            amps_arr = np.array(amps_l, dtype=np.float64)
            dec_arr = np.array(dec_l, dtype=np.float64)
            phi0 = self.rng.uniform(0.0, 2.0 * math.pi, size=len(freqs_arr))

            mono = np.zeros(n_samp, dtype=np.float64)
            for st in range(0, n_samp, 8192):
                en = min(n_samp, st + 8192)
                tc = t[st:en]
                env_m = amps_arr[:, None] * np.exp(-dec_arr[:, None] * tc[None, :])
                mono[st:en] = np.sum(env_m * np.sin(2.0 * np.pi * freqs_arr[:, None] * tc[None, :] + phi0[:, None]), axis=0)

            # Gate envelope + key click
            i_rel = min(n_samp, int(ev.dur_s * sr))
            gate = np.ones(n_samp, dtype=np.float64)
            atk_n = min(n_samp, int(0.005 * sr))
            gate[:atk_n] = np.linspace(0.0, 1.0, atk_n)
            if i_rel < n_samp:
                gate[i_rel:] = np.exp(-np.arange(n_samp - i_rel) / (0.018 * sr))
            mono *= gate * vel

            ck_n = min(n_samp, int(0.009 * sr))
            if ck_n > 8:
                sos_ck = _safe_butter(2, (1900.0, 4600.0), "band", sr)
                mono[:ck_n] += signal.sosfilt(sos_ck, self.rng.standard_normal(ck_n)) * np.hanning(ck_n) * 0.12 * vel

            # Subtle tube warmth
            mono = np.tanh(mono * 1.35) / 1.35
            return int(round(ev.start_s * sr)), np.column_stack([mono * gL, mono * gR])

        if spec.kind in ("electric_piano", "wurlitzer"):
            t60 = spec.decay_s * ((261.63 / max(55.0, f0)) ** 0.35)
            ring_s = min(3.2, max(0.35, ev.ring_out_s + (1.2 if ev.sustain_pedal else 0.25)))
            total_s = ev.dur_s + ring_s
            n_samp = max(128, int(math.ceil(total_s * sr)))
            t = np.arange(n_samp, dtype=np.float64) / sr

            if spec.kind == "electric_piano":
                partials = [(1.0, 0.85, t60), (2.0, 0.22 * (0.4 + 0.6 * vel), t60 * 0.72),
                            (3.0, 0.08 * vel, t60 * 0.50), (7.08, 0.26 * (vel ** 1.2), 0.075)]
            else:
                partials = [(1.0, 0.75, t60), (2.0, 0.34 * vel, t60 * 0.75), (3.0, 0.24 * vel, t60 * 0.55),
                            (4.0, 0.14 * vel, t60 * 0.38), (5.38, 0.22 * (vel ** 1.1), 0.065)]

            valid = [(f0 * m, a, d) for m, a, d in partials if f0 * m < 0.44 * sr]
            freqs_arr = np.array([v[0] for v in valid], dtype=np.float64)
            amps_arr = np.array([v[1] for v in valid], dtype=np.float64)
            tau_arr = np.array([max(0.015, v[2] / 6.9) for v in valid], dtype=np.float64)
            phi0 = self.rng.uniform(0.0, 2.0 * math.pi, size=len(valid))

            mono = np.zeros(n_samp, dtype=np.float64)
            for st in range(0, n_samp, 8192):
                en = min(n_samp, st + 8192)
                tc = t[st:en]
                env_m = amps_arr[:, None] * np.exp(-tc[None, :] / tau_arr[:, None])
                mono[st:en] = np.sum(env_m * np.sin(2.0 * np.pi * freqs_arr[:, None] * tc[None, :] + phi0[:, None]), axis=0)

            atk = 1.0 - np.exp(-t / 0.0022)
            mono *= atk * vel
            if not ev.sustain_pedal:
                i_rel = min(n_samp, int(ev.dur_s * sr))
                if i_rel < n_samp:
                    mono[i_rel:] *= np.exp(-np.arange(n_samp - i_rel) / (0.055 * sr))

            # Tine/reed asymmetric bark on loud hits
            drive = 1.0 + spec.bark_amt * (vel ** 1.7) * 3.2
            bias = 0.09
            mono = (np.tanh(drive * (mono + bias)) - math.tanh(drive * bias)) / (0.75 + 0.35 * drive)
            mono = signal.sosfilt(_safe_butter(2, 4600.0 + 2500.0 * vel, "low", sr), mono)
            return int(round(ev.start_s * sr)), np.column_stack([mono * gL, mono * gR])

        # --- Acoustic Piano (Concert Grand / Upright) ---
        n_courses = 1 if ev.midi < 40 else (2 if ev.midi < 55 else 3)
        d_c = spec.unison_detune_cents
        if n_courses == 1:
            offsets_c = [0.0]
        elif n_courses == 2:
            offsets_c = [-0.52 * d_c, 0.52 * d_c]
        else:
            offsets_c = [-d_c, 0.0, d_c * 1.05]

        t60_base = float(np.clip(spec.decay_s * ((261.63 / max(32.0, f0)) ** 0.48), 0.55, 7.2))
        ring_s = min(t60_base * 0.9, max(0.35, ev.ring_out_s + (1.8 if ev.sustain_pedal else 0.25)))
        total_s = ev.dur_s + ring_s
        n_samp = max(128, int(math.ceil(total_s * sr)))
        t = np.arange(n_samp, dtype=np.float64) / sr

        B = spec.inharmonicity * ((f0 / 261.63) ** 0.85)
        max_h = min(22, max(4, int(0.43 * sr / f0)))
        alpha_v = float(np.clip(0.42 - 0.29 * (vel ** 0.85) + (1.0 - spec.brightness) * 0.14, 0.07, 0.60))

        freqs_l, amps_l, tau1_l, tau2_l = [], [], [], []
        for c_off in offsets_c:
            c_jit = c_off + float(self.rng.normal(0.0, 0.15))
            ratio_c = 2.0 ** (c_jit / 1200.0)
            for n in range(1, max_h + 1):
                fn = n * f0 * ratio_c * math.sqrt(1.0 + B * n * n)
                if fn >= 0.44 * sr:
                    break
                amp_n = (1.0 / (n ** 1.05)) * math.exp(-alpha_v * (n - 1)) * (1.0 / n_courses)
                # Subtle piano bridge formant shaping
                amp_n *= 1.0 + 0.18 * math.sin(n * 0.75)
                t60_n = t60_base / (1.0 + 0.22 * (n - 1) ** 1.15)
                tau_f = max(0.035, t60_n / 6.9)
                freqs_l.append(fn)
                amps_l.append(amp_n)
                tau1_l.append(tau_f)
                tau2_l.append(tau_f * 2.45)

        freqs_arr = np.array(freqs_l, dtype=np.float64)
        amps_arr = np.array(amps_l, dtype=np.float64)
        tau1_arr = np.array(tau1_l, dtype=np.float64)
        tau2_arr = np.array(tau2_l, dtype=np.float64)
        phi0 = self.rng.uniform(0.0, 2.0 * math.pi, size=len(freqs_l))

        mono = np.zeros(n_samp, dtype=np.float64)
        for st in range(0, n_samp, 8192):
            en = min(n_samp, st + 8192)
            tc = t[st:en]
            dec = 0.66 * np.exp(-tc[None, :] / tau1_arr[:, None]) + 0.34 * np.exp(-tc[None, :] / tau2_arr[:, None])
            mono[st:en] = np.sum(amps_arr[:, None] * dec * np.sin(2.0 * np.pi * freqs_arr[:, None] * tc[None, :] + phi0[:, None]), axis=0)

        atk_tau = 0.0014 + 0.0022 * (1.0 - vel)
        mono *= (1.0 - np.exp(-t / atk_tau)) * vel * 0.52

        # Felt hammer wood thump transient
        th_n = min(n_samp, int(0.022 * sr))
        if th_n > 12:
            sos_hm = _safe_butter(2, (160.0, 950.0 + 900.0 * spec.hammer_hardness), "band", sr)
            hm = signal.sosfilt(sos_hm, self.rng.standard_normal(th_n)) * np.exp(-np.arange(th_n) / (0.0045 * sr))
            mono[:th_n] += hm * 0.085 * (vel ** 1.4) * spec.hammer_hardness

        # Key release damper envelope & soft felt thump
        if not ev.sustain_pedal:
            i_rel = min(n_samp, int(ev.dur_s * sr))
            if i_rel < n_samp:
                tau_rel = float(np.clip(0.095 - 0.050 * ((ev.midi - 21.0) / 87.0), 0.035, 0.11))
                mono[i_rel:] *= np.exp(-np.arange(n_samp - i_rel) / (tau_rel * sr))
                dmp_n = min(n_samp - i_rel, int(0.028 * sr))
                if dmp_n > 12:
                    dmp = signal.sosfilt(_safe_butter(2, 240.0, "low", sr), self.rng.standard_normal(dmp_n)) * np.hanning(dmp_n)
                    mono[i_rel:i_rel + dmp_n] += dmp * 0.015 * vel

        return int(round(ev.start_s * sr)), np.column_stack([mono * gL, mono * gR])

    def _apply_leslie_rotary(self, stereo: np.ndarray) -> np.ndarray:
        sr = self.sr
        N = len(stereo)
        t = np.arange(N, dtype=np.float64) / sr
        sos_lo = _safe_butter(2, 850.0, "low", sr)
        lo = signal.sosfilt(sos_lo, stereo, axis=0)
        hi = stereo - lo

        rate_hi = self.spec.leslie_rate_hz
        rate_lo = rate_hi * 0.85
        # Rotating speaker AM + stereo pan swirl
        pan_hi = np.sin(2.0 * np.pi * rate_hi * t)
        pan_lo = np.sin(2.0 * np.pi * rate_lo * t + 0.9)

        hi_out = np.column_stack([
            hi[:, 0] * (0.72 + 0.28 * pan_hi),
            hi[:, 1] * (0.72 - 0.28 * pan_hi),
        ])
        lo_out = np.column_stack([
            lo[:, 0] * (0.85 + 0.15 * pan_lo),
            lo[:, 1] * (0.85 - 0.15 * pan_lo),
        ])
        return lo_out + hi_out

    def _apply_tremolo(self, stereo: np.ndarray) -> np.ndarray:
        if self.spec.tremolo_depth <= 0.01 or self.spec.tremolo_rate_hz <= 0.05:
            return stereo
        t = np.arange(len(stereo), dtype=np.float64) / self.sr
        lfo_l = 1.0 - self.spec.tremolo_depth * (0.5 + 0.5 * np.sin(2.0 * np.pi * self.spec.tremolo_rate_hz * t))
        lfo_r = 1.0 - self.spec.tremolo_depth * (0.5 - 0.5 * np.sin(2.0 * np.pi * self.spec.tremolo_rate_hz * t))
        return np.column_stack([stereo[:, 0] * lfo_l, stereo[:, 1] * lfo_r])

    def render(
        self,
        events: Sequence[NoteEvent],
        humanize: Optional[HumanizeConfig] = None,
        seed: int = 303,
        total_duration_s: Optional[float] = None,
    ) -> np.ndarray:
        if not events:
            return np.zeros((int((total_duration_s or 1.0) * self.sr), 2), dtype=np.float64)

        self.rng = np.random.default_rng(seed)
        hcfg = humanize if humanize is not None else HumanizeConfig(timing_jitter_ms=6.5, tune_jitter_cents=0.5, fret_jitter_cents=0.0)
        hum_events = Humanizer(hcfg, seed=seed + 19).humanize_events(events, apply_string_tune=False)

        segs = [self._render_note(ev) for ev in hum_events]
        max_len = max(st + len(s) for st, s in segs)
        if total_duration_s is not None:
            max_len = max(max_len, int(math.ceil(total_duration_s * self.sr)))
        mix = np.zeros((max_len, 2), dtype=np.float64)
        for st, s in segs:
            mix[st:st + len(s)] += s

        if self.spec.kind == "acoustic_piano":
            # Subtle warm wooden soundboard resonance body polish
            w0 = 2.0 * math.pi * 165.0 / self.sr
            A = 10.0 ** (2.5 / 40.0)
            al = math.sin(w0) / (2.0 * 1.1)
            mix = signal.lfilter(
                [(1 + al * A) / (1 + al / A), (-2 * math.cos(w0)) / (1 + al / A), (1 - al * A) / (1 + al / A)],
                [1.0, (-2 * math.cos(w0)) / (1 + al / A), (1 - al / A) / (1 + al / A)],
                mix, axis=0,
            )
        elif self.spec.kind == "organ":
            mix = self._apply_leslie_rotary(mix)
        elif self.spec.kind in ("electric_piano", "wurlitzer"):
            mix = self._apply_tremolo(mix)

        return signal.sosfilt(_safe_butter(2, 24.0, "high", self.sr), mix, axis=0)


class PianoTrack:
    """Sequencer for Grand Piano, Upright, Rhodes EP, Wurlitzer & B3 Organ."""

    def __init__(
        self,
        preset: Union[str, PianoSpec] = "grand_piano",
        sr: int = 48000,
        humanize: Optional[HumanizeConfig] = None,
        seed: int = 303,
    ):
        base = PIANO_PRESETS[preset] if isinstance(preset, str) else preset
        self.spec = PianoSpec(**base.__dict__)
        self.sr = sr
        self.humanize = humanize if humanize is not None else HumanizeConfig(timing_jitter_ms=6.5, tune_jitter_cents=0.5, fret_jitter_cents=0.0)
        self.seed = seed
        self.events: List[NoteEvent] = []

    def add_note(self, start_s: float, dur_s: float, note: Union[int, float, str], velocity: float = 0.82, sustain_pedal: bool = False, **kwargs) -> "PianoTrack":
        self.events.append(NoteEvent(start_s=float(start_s), dur_s=float(dur_s), midi=note_to_midi(note), velocity=float(velocity), sustain_pedal=sustain_pedal, **kwargs))
        return self

    def add_chord(
        self,
        start_s: float,
        dur_s: float,
        chord: Union[str, Sequence[Union[int, float, str]]],
        octave: int = 3,
        roll_ms: float = 14.0,
        velocity: float = 0.80,
        sustain_pedal: bool = True,
    ) -> "PianoTrack":
        midis = parse_piano_chord(chord, octave=octave) if isinstance(chord, str) else [note_to_midi(n) for n in chord]
        n = max(1, len(midis))
        for i, m in enumerate(midis):
            offset_s = (roll_ms / 1000.0) * (i / max(1, n - 1)) if n > 1 else 0.0
            vel = float(np.clip(velocity * (0.94 if i == 0 else (1.0 if i == n - 1 else 0.86)), 0.15, 1.0))
            self.events.append(NoteEvent(start_s=start_s + offset_s, dur_s=max(0.05, dur_s - offset_s), midi=m, velocity=vel, sustain_pedal=sustain_pedal))
        return self

    def add_arpeggio(
        self,
        start_s: float,
        chord: Union[str, Sequence[Union[int, float, str]]],
        bpm: float = 120.0,
        octave: int = 3,
        order: Sequence[int] = (0, 1, 2, 3, 4, 3, 2, 1),
        step_beats: float = 0.5,
        velocity: float = 0.78,
        sustain_pedal: bool = True,
    ) -> float:
        midis = parse_piano_chord(chord, octave=octave) if isinstance(chord, str) else [note_to_midi(n) for n in chord]
        step_s = (60.0 / bpm) * step_beats
        for k, idx in enumerate(order):
            self.add_note(start_s + k * step_s, step_s * 1.1, midis[idx % len(midis)], velocity=velocity * (1.0 if k % 4 == 0 else 0.88), sustain_pedal=sustain_pedal)
        return start_s + len(order) * step_s

    def render(self, seed_offset: int = 0, total_duration_s: Optional[float] = None) -> np.ndarray:
        return PianoEngine(self.spec, sr=self.sr, seed=self.seed + seed_offset).render(
            self.events, humanize=self.humanize, seed=self.seed + seed_offset, total_duration_s=total_duration_s,
        )


# =============================================================================
# 5. ACOUSTIC & ELECTRONIC DRUM KIT ENGINE
# =============================================================================

@dataclass
class DrumHit:
    start_s: float
    piece: str
    velocity: float = 0.85
    pan_override: Optional[float] = None  # -1..1
    tune_semitones: float = 0.0


@dataclass
class DrumKitSpec:
    name: str
    kick_pitch_hz: float = 50.0
    kick_punch_hz: float = 155.0
    kick_decay_s: float = 0.30
    kick_click: float = 0.65
    snare_pitch_hz: float = 188.0
    snare_snap: float = 0.75
    snare_decay_s: float = 0.21
    hat_brightness: float = 0.75
    tom_decay_s: float = 0.38
    cymbal_decay_s: float = 1.65
    room_amt: float = 0.22
    kit_drive: float = 0.25
    is_electronic: bool = False


DRUM_KITS: Dict[str, DrumKitSpec] = {
    "acoustic_rock": DrumKitSpec("acoustic_rock", kick_pitch_hz=50.0, kick_punch_hz=155.0, kick_decay_s=0.30, kick_click=0.68, snare_pitch_hz=186.0, snare_snap=0.78, snare_decay_s=0.22, hat_brightness=0.78, tom_decay_s=0.40, cymbal_decay_s=1.80, room_amt=0.24, kit_drive=0.28),
    "studio_pop":    DrumKitSpec("studio_pop",    kick_pitch_hz=52.0, kick_punch_hz=145.0, kick_decay_s=0.25, kick_click=0.58, snare_pitch_hz=198.0, snare_snap=0.72, snare_decay_s=0.18, hat_brightness=0.72, tom_decay_s=0.32, cymbal_decay_s=1.45, room_amt=0.18, kit_drive=0.20),
    "tight_metal":   DrumKitSpec("tight_metal",   kick_pitch_hz=54.0, kick_punch_hz=175.0, kick_decay_s=0.20, kick_click=0.92, snare_pitch_hz=212.0, snare_snap=0.90, snare_decay_s=0.17, hat_brightness=0.86, tom_decay_s=0.28, cymbal_decay_s=1.55, room_amt=0.16, kit_drive=0.38),
    "jazz_brush":    DrumKitSpec("jazz_brush",    kick_pitch_hz=58.0, kick_punch_hz=125.0, kick_decay_s=0.34, kick_click=0.25, snare_pitch_hz=175.0, snare_snap=0.42, snare_decay_s=0.26, hat_brightness=0.60, tom_decay_s=0.44, cymbal_decay_s=2.00, room_amt=0.30, kit_drive=0.10),
    "vintage_808":   DrumKitSpec("vintage_808",   kick_pitch_hz=45.0, kick_punch_hz=135.0, kick_decay_s=0.52, kick_click=0.40, snare_pitch_hz=180.0, snare_snap=0.68, snare_decay_s=0.18, hat_brightness=0.82, tom_decay_s=0.34, cymbal_decay_s=1.20, room_amt=0.10, kit_drive=0.35, is_electronic=True),
}

_DEFAULT_DRUM_PAN: Dict[str, float] = {
    "kick": 0.0, "snare": 0.0, "snare_ghost": 0.0, "snare_rim": 0.0, "sidestick": -0.05,
    "hihat_closed": -0.34, "hihat_open": -0.34, "hihat_pedal": -0.34,
    "tom_high": -0.26, "tom_mid": 0.08, "tom_low": 0.28, "tom_floor": 0.42,
    "crash": -0.45, "ride": 0.40, "ride_bell": 0.40, "china": 0.50,
    "clap": 0.06, "shaker": 0.30, "tambourine": -0.28,
}


class DrumEngine:
    """Physical Acoustic & Analog Drum Kit Synthesizer with Hi-Hat Choke & Stereo Overheads."""

    def __init__(self, kit: Union[str, DrumKitSpec] = "acoustic_rock", sr: int = 48000, seed: int = 404):
        self.spec = DRUM_KITS[kit] if isinstance(kit, str) else kit
        self.sr = sr
        self.rng = np.random.default_rng(seed)

    def _pan_stereo(self, mono: np.ndarray, pan: float) -> np.ndarray:
        theta = (float(np.clip(pan, -1.0, 1.0)) + 1.0) * math.pi * 0.25
        return np.column_stack([mono * math.cos(theta), mono * math.sin(theta)])

    def _synth_piece(self, hit: DrumHit) -> np.ndarray:
        sr = self.sr
        s = self.spec
        vel = float(np.clip(hit.velocity, 0.05, 1.0))
        p_scale = 2.0 ** (hit.tune_semitones / 12.0)
        piece = hit.piece.lower()

        if piece == "kick":
            dur = max(0.32, s.kick_decay_s * 1.9)
            n = int(dur * sr)
            t = np.arange(n, dtype=np.float64) / sr
            f_end = s.kick_pitch_hz * p_scale
            f_st = s.kick_punch_hz * p_scale
            freq = f_end + (f_st - f_end) * np.exp(-t / 0.017)
            ph = 2.0 * np.pi * np.cumsum(freq) / sr
            body = np.sin(ph) * np.exp(-t / s.kick_decay_s)
            body += 0.22 * np.sin(2.0 * ph) * np.exp(-t / (s.kick_decay_s * 0.42))
            # Beater click
            ck_n = min(n, int(0.025 * sr))
            ck = signal.sosfilt(_safe_butter(2, (1600.0, 4400.0), "band", sr), self.rng.standard_normal(ck_n))
            ck *= np.exp(-np.arange(ck_n) / (0.0045 * sr)) * s.kick_click * (vel ** 1.3)
            mono = body * (1.0 - np.exp(-t / 0.0012)) * 0.95
            mono[:ck_n] += ck * 0.55
            mono = np.tanh(mono * (1.3 + 0.6 * vel)) * 0.85 * vel
            return self._pan_stereo(mono, hit.pan_override if hit.pan_override is not None else 0.0)

        if piece in ("snare", "snare_ghost", "snare_rim"):
            is_ghost = piece == "snare_ghost"
            is_rim = piece == "snare_rim"
            eff_vel = vel * (0.42 if is_ghost else 1.0)
            dur = max(0.30, s.snare_decay_s * 2.2)
            n = int(dur * sr)
            t = np.arange(n, dtype=np.float64) / sr
            f1 = s.snare_pitch_hz * p_scale
            freq = f1 * (1.0 + 0.42 * np.exp(-t / 0.012))
            ph = 2.0 * np.pi * np.cumsum(freq) / sr
            shell = 0.55 * np.sin(ph) * np.exp(-t / 0.065) + 0.30 * np.sin(1.74 * ph) * np.exp(-t / 0.045)
            if is_rim:
                shell += 0.45 * np.sin(2.0 * np.pi * (485.0 * p_scale) * t) * np.exp(-t / 0.032)
                shell += 0.30 * np.sin(2.0 * np.pi * (930.0 * p_scale) * t) * np.exp(-t / 0.020)

            noise = self.rng.standard_normal(n)
            mid_snap = signal.sosfilt(_safe_butter(2, (900.0, 3600.0), "band", sr), noise) * np.exp(-t / (s.snare_decay_s * 0.45))
            hi_wire = signal.sosfilt(_safe_butter(2, (3600.0, 10500.0), "band", sr), noise) * np.exp(-t / s.snare_decay_s)
            crack_n = min(n, int(0.014 * sr))
            crack = signal.sosfilt(_safe_butter(2, 1800.0, "high", sr), self.rng.standard_normal(crack_n)) * np.exp(-np.arange(crack_n) / (0.0022 * sr))

            wire_amt = s.snare_snap * (0.55 if is_ghost else 1.0)
            mono = shell * 0.72 + (mid_snap * 0.55 + hi_wire * 0.48) * wire_amt
            mono[:crack_n] += crack * (0.45 if not is_ghost else 0.15)
            mono = np.tanh(mono * (1.1 + 0.4 * eff_vel)) * 0.78 * eff_vel
            return self._pan_stereo(mono, hit.pan_override if hit.pan_override is not None else 0.0)

        if piece == "sidestick":
            n = int(0.14 * sr)
            t = np.arange(n, dtype=np.float64) / sr
            wood = (
                0.55 * np.sin(2.0 * np.pi * 430.0 * p_scale * t) * np.exp(-t / 0.018)
                + 0.42 * np.sin(2.0 * np.pi * 910.0 * p_scale * t) * np.exp(-t / 0.012)
                + 0.25 * np.sin(2.0 * np.pi * 1720.0 * p_scale * t) * np.exp(-t / 0.007)
            )
            return self._pan_stereo(wood * 0.72 * vel, hit.pan_override if hit.pan_override is not None else -0.05)

        if piece in ("hihat_closed", "hihat_open", "hihat_pedal"):
            dec = 0.048 if piece == "hihat_closed" else (0.062 if piece == "hihat_pedal" else 0.62)
            n = int(max(0.18, dec * 3.5) * sr)
            t = np.arange(n, dtype=np.float64) / sr
            # 6-oscillator inharmonic metallic square cluster + sizzle air
            osc_freqs = np.array([205.3, 304.2, 369.6, 522.7, 540.0, 800.0]) * p_scale
            sq = np.sign(np.sin(2.0 * np.pi * osc_freqs[:, None] * t[None, :])).mean(axis=0)
            metal = sq * 0.55 + self.rng.standard_normal(n) * 0.45
            hp_fc = 5200.0 + 1800.0 * s.hat_brightness
            filt = signal.sosfilt(_safe_butter(3, (hp_fc, 13800.0), "band", sr), metal)
            env = np.exp(-t / dec) * (1.0 - np.exp(-t / 0.0010))
            mono = filt * env * (0.48 if piece == "hihat_open" else 0.42) * vel
            pan = hit.pan_override if hit.pan_override is not None else _DEFAULT_DRUM_PAN[piece]
            return self._pan_stereo(mono, pan)

        if piece in ("tom_high", "tom_mid", "tom_low", "tom_floor"):
            f_map = {"tom_high": 165.0, "tom_mid": 122.0, "tom_low": 96.0, "tom_floor": 74.0}
            f_t = f_map[piece] * p_scale
            dur = max(0.45, s.tom_decay_s * 2.2)
            n = int(dur * sr)
            t = np.arange(n, dtype=np.float64) / sr
            freq = f_t * (1.0 + 0.42 * np.exp(-t / 0.025))
            ph = 2.0 * np.pi * np.cumsum(freq) / sr
            body = 0.85 * np.sin(ph) * np.exp(-t / s.tom_decay_s) + 0.24 * np.sin(1.593 * ph) * np.exp(-t / (s.tom_decay_s * 0.55))
            atk_n = min(n, int(0.015 * sr))
            atk = signal.sosfilt(_safe_butter(2, (650.0, 3200.0), "band", sr), self.rng.standard_normal(atk_n)) * np.exp(-np.arange(atk_n) / (0.003 * sr))
            body[:atk_n] += atk * 0.35
            pan = hit.pan_override if hit.pan_override is not None else _DEFAULT_DRUM_PAN[piece]
            return self._pan_stereo(np.tanh(body * 1.15) * 0.72 * vel, pan)

        if piece in ("crash", "ride", "ride_bell", "china"):
            dec = s.cymbal_decay_s * (0.75 if piece == "china" else (1.15 if piece == "crash" else 0.90))
            n = int(min(3.5, dec * 2.4) * sr)
            t = np.arange(n, dtype=np.float64) / sr
            modes = np.array([347.0, 489.0, 661.0, 893.0, 1147.0, 1483.0, 1921.0, 2411.0, 3109.0, 4127.0, 5381.0, 7109.0]) * p_scale
            modes = modes[modes < 0.43 * sr]
            ph0 = self.rng.uniform(0.0, 2.0 * math.pi, size=len(modes))
            bronze = np.mean(np.sin(2.0 * np.pi * modes[:, None] * t[None, :] + ph0[:, None]), axis=0)
            wash = signal.sosfilt(_safe_butter(2, (3200.0, 13500.0), "band", sr), self.rng.standard_normal(n))
            if piece == "ride_bell":
                bell = (
                    0.55 * np.sin(2.0 * np.pi * 945.0 * p_scale * t) * np.exp(-t / (dec * 0.85))
                    + 0.40 * np.sin(2.0 * np.pi * 1915.0 * p_scale * t) * np.exp(-t / (dec * 0.65))
                    + 0.25 * np.sin(2.0 * np.pi * 3140.0 * p_scale * t) * np.exp(-t / (dec * 0.45))
                )
                mono = bell * 0.55 + (bronze * 0.3 + wash * 0.25) * np.exp(-t / (dec * 0.5))
            elif piece == "ride":
                ping = np.sin(2.0 * np.pi * 1650.0 * p_scale * t) * np.exp(-t / 0.045) * 0.35
                mono = (bronze * 0.42 + wash * 0.45) * np.exp(-t / dec) + ping
            else:
                mono = (bronze * 0.35 + wash * 0.65) * np.exp(-t / dec)
            mono *= (1.0 - np.exp(-t / 0.0025)) * 0.45 * vel
            pan = hit.pan_override if hit.pan_override is not None else _DEFAULT_DRUM_PAN.get(piece, 0.3)
            return self._pan_stereo(mono, pan)

        if piece in ("clap", "shaker", "tambourine"):
            n = int(0.32 * sr)
            t = np.arange(n, dtype=np.float64) / sr
            if piece == "clap":
                env = np.zeros(n, dtype=np.float64)
                for ms in (0.0, 9.5, 19.0, 29.0):
                    i_c = int(ms * sr / 1000.0)
                    if i_c < n:
                        env[i_c:] += np.exp(-np.arange(n - i_c) / (0.006 * sr))
                env += 0.45 * np.exp(-t / 0.065)
                raw = signal.sosfilt(_safe_butter(2, (950.0, 4200.0), "band", sr), self.rng.standard_normal(n))
                mono = raw * env * 0.45 * vel
            else:
                raw = signal.sosfilt(_safe_butter(2, (4800.0, 12500.0), "band", sr), self.rng.standard_normal(n))
                env = np.sin(np.pi * np.clip(t / 0.075, 0.0, 1.0)) * np.exp(-t / 0.055)
                mono = raw * env * 0.35 * vel
                if piece == "tambourine":
                    mono += (np.sin(2.0 * np.pi * 4320.0 * t) + np.sin(2.0 * np.pi * 7890.0 * t)) * 0.12 * np.exp(-t / 0.065) * vel
            return self._pan_stereo(mono, hit.pan_override if hit.pan_override is not None else _DEFAULT_DRUM_PAN.get(piece, 0.0))

        return np.zeros((int(0.1 * sr), 2), dtype=np.float64)

    def render(
        self,
        hits: Sequence[DrumHit],
        timing_jitter_ms: float = 5.5,
        velocity_jitter: float = 0.07,
        seed: int = 404,
        total_duration_s: Optional[float] = None,
    ) -> np.ndarray:
        if not hits:
            return np.zeros((int((total_duration_s or 1.0) * self.sr), 2), dtype=np.float64)

        self.rng = np.random.default_rng(seed)
        ordered = sorted(hits, key=lambda h: h.start_s)
        rendered: List[Tuple[int, str, np.ndarray]] = []
        open_hat_indices: List[int] = []

        for h in ordered:
            # Slightly tighter timing on kick/snare backbeat than hats/fills
            t_jit_ms = timing_jitter_ms * (0.65 if h.piece in ("kick", "snare") else 1.0)
            st_s = max(0.0, h.start_s + float(np.clip(self.rng.normal(0.0, t_jit_ms), -20.0, 20.0)) / 1000.0)
            vel = float(np.clip(h.velocity + self.rng.normal(0.0, velocity_jitter), 0.10, 1.0))
            tune = h.tune_semitones + float(self.rng.normal(0.0, 0.12))
            st_samp = int(round(st_s * self.sr))
            buf = self._synth_piece(DrumHit(st_s, h.piece, vel, h.pan_override, tune))

            # Authentic hi-hat choke when closed/pedal hat hits during open hat ring
            if h.piece in ("hihat_closed", "hihat_pedal"):
                for idx_oh in open_hat_indices:
                    oh_st, _, oh_buf = rendered[idx_oh]
                    rel = st_samp - oh_st
                    if 0 <= rel < len(oh_buf):
                        tail_n = len(oh_buf) - rel
                        oh_buf[rel:] *= np.exp(-np.arange(tail_n) / (0.006 * self.sr))[:, None]
            elif h.piece == "hihat_open":
                open_hat_indices.append(len(rendered))

            rendered.append((st_samp, h.piece, buf))

        max_len = max(st + len(buf) for st, _, buf in rendered)
        if total_duration_s is not None:
            max_len = max(max_len, int(math.ceil(total_duration_s * self.sr)))
        mix = np.zeros((max_len, 2), dtype=np.float64)
        for st, _, buf in rendered:
            mix[st:st + len(buf)] += buf

        # Subtle stereo drum room ambience + drum bus analog punch
        if self.spec.room_amt > 0.01:
            d1, d2 = int(0.011 * self.sr), int(0.019 * self.sr)
            room = np.zeros_like(mix)
            if d1 < max_len:
                room[d1:, 0] += mix[:-d1, 1] * 0.55
                room[d1:, 1] += mix[:-d1, 0] * 0.55
            if d2 < max_len:
                room[d2:, 0] += mix[:-d2, 0] * 0.35
                room[d2:, 1] += mix[:-d2, 1] * 0.35
            room = signal.sosfilt(_safe_butter(1, (140.0, 4200.0), "band", self.sr), room, axis=0)
            mix += room * self.spec.room_amt

        if self.spec.kit_drive > 0.01:
            drv = 1.0 + 1.4 * self.spec.kit_drive
            mix = np.tanh(mix * drv) / drv
        return mix


class DrumTrack:
    """Grid & event sequencer for building organic drum grooves & fills."""

    def __init__(self, kit: Union[str, DrumKitSpec] = "acoustic_rock", sr: int = 48000, seed: int = 404):
        self.spec = DRUM_KITS[kit] if isinstance(kit, str) else kit
        self.sr = sr
        self.seed = seed
        self.hits: List[DrumHit] = []

    def add_hit(self, start_s: float, piece: str, velocity: float = 0.85, pan_override: Optional[float] = None, tune_semitones: float = 0.0) -> "DrumTrack":
        self.hits.append(DrumHit(float(start_s), piece, float(velocity), pan_override, float(tune_semitones)))
        return self

    def add_pattern(
        self,
        start_s: float,
        tracks: Dict[str, str],
        bpm: float = 120.0,
        step_beats: float = 0.25,
        velocity: float = 0.85,
    ) -> float:
        """
        Grid notation per piece:
          'x' = hit, 'X' = accent (vel*1.15), 'g' = ghost (vel*0.36),
          'o' = open hi-hat (when used in a hihat row), '.'/'-' = rest.
        """
        step_s = (60.0 / bpm) * step_beats
        max_steps = 0
        for piece, pat in tracks.items():
            clean = pat.replace(" ", "").replace("|", "")
            max_steps = max(max_steps, len(clean))
            for idx, ch in enumerate(clean):
                if ch in (".", "-"):
                    continue
                t_hit = start_s + idx * step_s
                actual_piece = "hihat_open" if (ch == "o" and "hihat" in piece) else piece
                if ch == "X":
                    vel = min(1.0, velocity * 1.15)
                elif ch == "g":
                    vel = velocity * 0.36
                    if piece == "snare":
                        actual_piece = "snare_ghost"
                else:
                    vel = velocity * (0.95 if idx % 2 == 0 else 0.84)
                self.add_hit(t_hit, actual_piece, velocity=vel)
        return start_s + max_steps * step_s

    def render(self, timing_jitter_ms: float = 5.5, velocity_jitter: float = 0.07, seed_offset: int = 0, total_duration_s: Optional[float] = None) -> np.ndarray:
        return DrumEngine(self.spec, sr=self.sr, seed=self.seed + seed_offset).render(
            self.hits, timing_jitter_ms=timing_jitter_ms, velocity_jitter=velocity_jitter,
            seed=self.seed + seed_offset, total_duration_s=total_duration_s,
        )


# =============================================================================
# 6. BANDLIMITED ANALOG SYNTHESIZER / STRINGS / PAD / SUB BASS ENGINE
# =============================================================================

@dataclass
class SynthSpec:
    name: str
    waveform: str = "saw"       # 'saw', 'pulse', 'sub'
    num_voices: int = 5         # unison oscillator count
    detune_cents: float = 12.0  # total unison spread
    pulse_width: float = 0.35
    attack_s: float = 0.18
    decay_s: float = 0.55
    sustain: float = 0.78
    release_s: float = 0.45
    cutoff_hz: float = 950.0
    env_cutoff_hz: float = 2800.0
    filter_q: float = 1.6
    sub_osc_mix: float = 0.25
    stereo_spread: float = 0.72


SYNTH_PRESETS: Dict[str, SynthSpec] = {
    "analog_pad":    SynthSpec("analog_pad",    "saw",   num_voices=5, detune_cents=14.0, attack_s=0.35, decay_s=0.80, sustain=0.82, release_s=0.75, cutoff_hz=680.0,  env_cutoff_hz=1850.0, filter_q=1.4, sub_osc_mix=0.20, stereo_spread=0.82),
    "synth_strings": SynthSpec("synth_strings", "saw",   num_voices=7, detune_cents=18.0, attack_s=0.45, decay_s=0.60, sustain=0.88, release_s=0.85, cutoff_hz=1450.0, env_cutoff_hz=1900.0, filter_q=1.1, sub_osc_mix=0.10, stereo_spread=0.88),
    "synth_lead":    SynthSpec("synth_lead",    "pulse", num_voices=3, detune_cents=8.0,  pulse_width=0.28, attack_s=0.015, decay_s=0.32, sustain=0.70, release_s=0.18, cutoff_hz=1200.0, env_cutoff_hz=4500.0, filter_q=2.1, sub_osc_mix=0.30, stereo_spread=0.40),
    "synth_pluck":   SynthSpec("synth_pluck",   "saw",   num_voices=3, detune_cents=9.0,  attack_s=0.005, decay_s=0.24, sustain=0.15, release_s=0.22, cutoff_hz=420.0,  env_cutoff_hz=4800.0, filter_q=1.8, sub_osc_mix=0.15, stereo_spread=0.55),
    "sub_bass":      SynthSpec("sub_bass",      "sub",   num_voices=2, detune_cents=4.0,  attack_s=0.008, decay_s=0.25, sustain=0.85, release_s=0.14, cutoff_hz=320.0,  env_cutoff_hz=650.0,  filter_q=1.2, sub_osc_mix=0.75, stereo_spread=0.05),
}


class SynthEngine:
    """Zero-aliasing additive multi-voice unison synth with analytical 4-pole resonant LPF."""

    def __init__(self, spec: SynthSpec, sr: int = 48000, seed: int = 505):
        self.spec = spec
        self.sr = sr
        self.rng = np.random.default_rng(seed)

    def _adsr(self, n_samp: int, i_rel: int, atk_s: float, dec_s: float, sus: float, rel_s: float) -> np.ndarray:
        sr = self.sr
        env = np.empty(n_samp, dtype=np.float64)
        atk_n = max(1, int(atk_s * sr))
        dec_n = max(1, int(dec_s * sr))
        hold_end = min(n_samp, max(1, i_rel))

        t_pre = np.arange(hold_end, dtype=np.float64) / sr
        a_seg = np.minimum(1.0, np.arange(hold_end, dtype=np.float64) / atk_n)
        d_seg = sus + (1.0 - sus) * np.exp(-np.maximum(0.0, t_pre - atk_s) / max(0.01, dec_s * 0.45))
        env[:hold_end] = a_seg * d_seg
        if hold_end < n_samp:
            rel_val = env[hold_end - 1]
            t_post = np.arange(n_samp - hold_end, dtype=np.float64) / sr
            env[hold_end:] = rel_val * np.exp(-t_post / max(0.015, rel_s * 0.45))
        return env

    def _render_note(self, ev: NoteEvent) -> Tuple[int, np.ndarray]:
        sr = self.sr
        sp = self.spec
        f0 = float(np.clip(midi_to_freq(ev.midi + ev.tune_offset_cents / 100.0), 22.0, 3800.0))
        vel = float(np.clip(ev.velocity, 0.08, 1.0))

        total_s = ev.dur_s + sp.release_s * 1.6
        n_samp = max(128, int(math.ceil(total_s * sr)))
        i_rel = min(n_samp, int(ev.dur_s * sr))
        t = np.arange(n_samp, dtype=np.float64) / sr

        amp_env = self._adsr(n_samp, i_rel, sp.attack_s, sp.decay_s, sp.sustain, sp.release_s) * vel
        flt_env = self._adsr(n_samp, i_rel, sp.attack_s * 1.15, sp.decay_s * 0.9, sp.sustain * 0.75, sp.release_s)
        fc_t = np.clip(sp.cutoff_hz + sp.env_cutoff_hz * vel * flt_env, 40.0, 0.43 * sr)

        nv = max(1, sp.num_voices)
        detunes = np.linspace(-0.5, 0.5, nv) * sp.detune_cents if nv > 1 else np.array([0.0])
        pans = np.linspace(-sp.stereo_spread, sp.stereo_spread, nv) if nv > 1 else np.array([0.0])

        max_h = min(18, max(2, int(0.42 * sr / f0)))
        if sp.waveform == "sub":
            max_h = min(6, max_h)

        # Build harmonic weights
        ns = np.arange(1, max_h + 1, dtype=np.float64)
        if sp.waveform == "pulse":
            h_w = (2.0 / (math.pi * ns)) * np.sin(math.pi * ns * sp.pulse_width)
        elif sp.waveform == "sub":
            h_w = 1.0 / (ns ** 1.6)
        else:
            h_w = 1.0 / ns

        q_stage = math.sqrt(max(0.5, sp.filter_q))
        out = np.zeros((n_samp, 2), dtype=np.float64)
        voice_gain = 0.28 / math.sqrt(nv)

        for v_i, (dt_c, pan) in enumerate(zip(detunes, pans)):
            fv = f0 * (2.0 ** ((dt_c + float(self.rng.normal(0.0, 0.6))) / 1200.0))
            f_harm = fv * ns
            valid = f_harm < 0.43 * sr
            f_h = f_harm[valid]
            w_h = h_w[valid]
            if len(f_h) == 0:
                continue
            phi0 = self.rng.uniform(0.0, 2.0 * math.pi, size=len(f_h))

            mono_v = np.zeros(n_samp, dtype=np.float64)
            for st in range(0, n_samp, 8192):
                en = min(n_samp, st + 8192)
                tc = t[st:en]
                r_mat = f_h[:, None] / fc_t[None, st:en]
                # Analytical 4-pole (-24 dB/oct) resonant lowpass filter response
                h2_inv = ((1.0 - r_mat * r_mat) ** 2) + ((r_mat / q_stage) ** 2)
                filt_gain = 1.0 / np.maximum(0.18, h2_inv)
                mono_v[st:en] = np.sum(
                    (w_h[:, None] * filt_gain) * np.sin(2.0 * np.pi * f_h[:, None] * tc[None, :] + phi0[:, None]),
                    axis=0,
                )

            theta = (pan + 1.0) * math.pi * 0.25
            out[:, 0] += mono_v * math.cos(theta) * voice_gain
            out[:, 1] += mono_v * math.sin(theta) * voice_gain

        if sp.sub_osc_mix > 0.01 and f0 * 0.5 >= 20.0:
            sub = np.sin(2.0 * math.pi * (0.5 * f0) * t + float(self.rng.uniform(0, 2 * math.pi))) * sp.sub_osc_mix * 0.25
            out[:, 0] += sub
            out[:, 1] += sub

        out *= amp_env[:, None]
        return int(round(ev.start_s * sr)), out

    def render(
        self,
        events: Sequence[NoteEvent],
        humanize: Optional[HumanizeConfig] = None,
        seed: int = 505,
        total_duration_s: Optional[float] = None,
    ) -> np.ndarray:
        if not events:
            return np.zeros((int((total_duration_s or 1.0) * self.sr), 2), dtype=np.float64)
        self.rng = np.random.default_rng(seed)
        hcfg = humanize if humanize is not None else HumanizeConfig(timing_jitter_ms=5.0, tune_jitter_cents=0.5, fret_jitter_cents=0.0)
        hum_events = Humanizer(hcfg, seed=seed + 23).humanize_events(events, apply_string_tune=False)
        segs = [self._render_note(ev) for ev in hum_events]
        max_len = max(st + len(s) for st, s in segs)
        if total_duration_s is not None:
            max_len = max(max_len, int(math.ceil(total_duration_s * self.sr)))
        mix = np.zeros((max_len, 2), dtype=np.float64)
        for st, s in segs:
            mix[st:st + len(s)] += s
        return mix


class SynthTrack:
    """Sequencer for Analog Pads, Synth Strings, Leads, Plucks & Sub Bass."""

    def __init__(self, preset: Union[str, SynthSpec] = "analog_pad", sr: int = 48000, seed: int = 505):
        base = SYNTH_PRESETS[preset] if isinstance(preset, str) else preset
        self.spec = SynthSpec(**base.__dict__)
        self.sr = sr
        self.seed = seed
        self.events: List[NoteEvent] = []

    def add_note(self, start_s: float, dur_s: float, note: Union[int, float, str], velocity: float = 0.80, **kwargs) -> "SynthTrack":
        self.events.append(NoteEvent(start_s=float(start_s), dur_s=float(dur_s), midi=note_to_midi(note), velocity=float(velocity), **kwargs))
        return self

    def add_chord(self, start_s: float, dur_s: float, chord: Union[str, Sequence[Union[int, float, str]]], octave: int = 3, velocity: float = 0.75) -> "SynthTrack":
        midis = parse_piano_chord(chord, octave=octave) if isinstance(chord, str) else [note_to_midi(n) for n in chord]
        for m in midis:
            self.add_note(start_s, dur_s, m, velocity=velocity)
        return self

    def render(self, seed_offset: int = 0, total_duration_s: Optional[float] = None) -> np.ndarray:
        return SynthEngine(self.spec, sr=self.sr, seed=self.seed + seed_offset).render(
            self.events, seed=self.seed + seed_offset, total_duration_s=total_duration_s,
        )


# =============================================================================
# 7. PARAMETRIC STUDIO EQ, TUBE AMP / OVERDRIVE / CABINET IR & CHORUS
# =============================================================================

@dataclass
class EQBand:
    kind: str  # 'hpf', 'lpf', 'low_shelf', 'high_shelf', 'peak'
    freq_hz: float
    gain_db: float = 0.0
    q: float = 1.0
    order: int = 2


class ParametricEQ:
    def __init__(self, bands: Optional[Sequence[EQBand]] = None, sr: int = 48000):
        self.bands: List[EQBand] = list(bands) if bands else []
        self.sr = sr

    def add_band(self, kind: str, freq_hz: float, gain_db: float = 0.0, q: float = 1.0, order: int = 2) -> "ParametricEQ":
        self.bands.append(EQBand(kind=kind, freq_hz=freq_hz, gain_db=gain_db, q=q, order=order))
        return self

    def process(self, x: np.ndarray) -> np.ndarray:
        if not self.bands or len(x) == 0:
            return x
        y = x.astype(np.float64, copy=True)
        nyq = 0.5 * self.sr
        for band in self.bands:
            fc = float(np.clip(band.freq_hz, 12.0, nyq * 0.94))
            if band.kind == "hpf":
                y = signal.sosfilt(_safe_butter(max(1, band.order), fc, "high", self.sr), y, axis=0)
            elif band.kind == "lpf":
                y = signal.sosfilt(_safe_butter(max(1, band.order), fc, "low", self.sr), y, axis=0)
            else:
                if abs(band.gain_db) < 0.01:
                    continue
                A = 10.0 ** (band.gain_db / 40.0)
                w0 = 2.0 * math.pi * fc / self.sr
                cos_w, sin_w = math.cos(w0), math.sin(w0)
                alpha = sin_w / (2.0 * max(0.2, band.q))
                if band.kind == "peak":
                    b0, b1, b2 = 1.0 + alpha * A, -2.0 * cos_w, 1.0 - alpha * A
                    a0, a1, a2 = 1.0 + alpha / A, -2.0 * cos_w, 1.0 - alpha / A
                elif band.kind == "low_shelf":
                    sq = 2.0 * math.sqrt(A) * alpha
                    b0, b1, b2 = A * ((A + 1.0) - (A - 1.0) * cos_w + sq), 2.0 * A * ((A - 1.0) - (A + 1.0) * cos_w), A * ((A + 1.0) - (A - 1.0) * cos_w - sq)
                    a0, a1, a2 = (A + 1.0) + (A - 1.0) * cos_w + sq, -2.0 * ((A - 1.0) + (A + 1.0) * cos_w), (A + 1.0) + (A - 1.0) * cos_w - sq
                elif band.kind == "high_shelf":
                    sq = 2.0 * math.sqrt(A) * alpha
                    b0, b1, b2 = A * ((A + 1.0) + (A - 1.0) * cos_w + sq), -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w), A * ((A + 1.0) + (A - 1.0) * cos_w - sq)
                    a0, a1, a2 = (A + 1.0) - (A - 1.0) * cos_w + sq, 2.0 * ((A - 1.0) - (A + 1.0) * cos_w), (A + 1.0) - (A - 1.0) * cos_w - sq
                else:
                    continue
                y = signal.lfilter([b0 / a0, b1 / a0, b2 / a0], [1.0, a1 / a0, a2 / a0], y, axis=0)
        return y


def build_cabinet_ir(cab_type: str = "4x12_v30", sr: int = 48000, duration_ms: float = 48.0) -> np.ndarray:
    n = max(64, int(sr * duration_ms / 1000.0))
    imp = np.zeros(n, dtype=np.float64)
    imp[0] = 1.0
    if cab_type in ("none", "", None):
        return imp
    specs = {
        "4x12_v30":       (78.0, 4850.0, 4, [(105.0, 4.5, 2.1), (370.0, -2.5, 1.4), (1100.0, 2.0, 1.8), (2350.0, 5.2, 2.3), (3650.0, -4.5, 2.8)]),
        "4x12_greenback": (82.0, 4350.0, 4, [(112.0, 3.6, 2.0), (510.0, 2.5, 1.5), (1650.0, 3.8, 2.0), (3100.0, -3.5, 2.5)]),
        "2x12_twin":      (66.0, 5700.0, 3, [(94.0, 2.5, 1.8),  (420.0, -3.0, 1.3), (2850.0, 3.8, 1.8), (4550.0, 2.2, 2.0)]),
        "1x12_tweed":     (90.0, 4900.0, 3, [(125.0, 3.8, 2.0), (680.0, 2.8, 1.5),  (2100.0, 4.0, 1.8), (3800.0, -3.0, 2.2)]),
        "bass_8x10":      (36.0, 2850.0, 3, [(62.0, 4.2, 1.6),  (165.0, 2.4, 1.5),  (760.0, 3.2, 1.8),  (1850.0, -2.5, 2.0)]),
        "acoustic_mic":   (62.0, 14500.0, 2, [(115.0, 2.0, 1.4), (240.0, -1.8, 1.5), (3200.0, 2.2, 1.3), (8500.0, 2.6, 1.1)]),
    }
    hp_fc, lp_fc, lp_ord, bells = specs.get(cab_type, specs["4x12_v30"])
    eq = ParametricEQ(sr=sr).add_band("hpf", hp_fc, order=2).add_band("lpf", min(0.46 * sr, lp_fc), order=lp_ord)
    for fc, g_db, q in bells:
        eq.add_band("peak", fc, g_db, q)
    y = eq.process(imp)
    y_refl = y.copy()
    for ms, amp in [(1.1, -0.11), (2.3, 0.08), (4.1, -0.045), (6.8, 0.025)]:
        d = int(ms * sr / 1000.0)
        if d < len(y):
            y_refl[d:] += amp * y[:-d]
    return y_refl / (np.sqrt(np.sum(y_refl ** 2)) + 1e-12)


@dataclass
class AmpConfig:
    mode: str = "crunch"      # clean, edge, crunch, overdrive, high_gain, fuzz, acoustic_preamp, bass_amp
    drive: float = 0.6
    bass: float = 0.55
    mid: float = 0.55
    treble: float = 0.60
    presence: float = 0.55
    tight_hpf_hz: float = 105.0
    ts_boost: float = 0.45
    cab: str = "4x12_v30"
    gate_thresh: float = 0.0
    output_level: float = 0.85


class AmpRig:
    """4x-Oversampled Tube Preamp + Sag Power Amp + Tone Stack + Cabinet IR."""

    def __init__(self, cfg: Optional[AmpConfig] = None, sr: int = 48000):
        self.cfg = cfg or AmpConfig()
        self.sr = sr

    def process(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return x
        if x.ndim == 2:
            return np.column_stack([self.process(x[:, 0]), self.process(x[:, 1])])
        cfg, sr = self.cfg, self.sr
        xp = x.astype(np.float64, copy=True)

        if cfg.gate_thresh > 1e-5:
            env = signal.lfilter([0.006], [1.0, -0.994], np.abs(xp))
            gate = signal.lfilter([0.02], [1.0, -0.98], np.clip((env - cfg.gate_thresh * 0.5) / max(1e-6, cfg.gate_thresh), 0.0, 1.0))
            xp *= gate

        if cfg.mode == "acoustic_preamp":
            eq = (
                ParametricEQ(sr=sr)
                .add_band("hpf", 72.0, order=2)
                .add_band("low_shelf", 130.0, (cfg.bass - 0.5) * 8.0, q=0.8)
                .add_band("peak", 420.0, -2.5 + (cfg.mid - 0.5) * 6.0, q=1.1)
                .add_band("high_shelf", 4500.0, (cfg.treble - 0.5) * 9.0, q=0.8)
            )
            y = np.tanh(1.15 * eq.process(xp)) / 1.15
            if cfg.cab and cfg.cab != "none":
                y = signal.fftconvolve(y, build_cabinet_ir(cfg.cab, sr=sr), mode="full")[:len(x)]
            return y * cfg.output_level

        hp_fc = cfg.tight_hpf_hz if cfg.mode in ("overdrive", "high_gain", "fuzz") else min(85.0, cfg.tight_hpf_hz)
        pre_eq = ParametricEQ(sr=sr).add_band("hpf", 32.0 if cfg.mode == "bass_amp" else max(35.0, hp_fc), order=2)
        if cfg.ts_boost > 0.01:
            pre_eq.add_band("peak", 820.0, cfg.ts_boost * 6.5, q=1.15)
        xp = pre_eq.process(xp)

        up = 4
        x_os = signal.resample_poly(xp, up, 1)
        sr_os = sr * up
        gain_table = {"clean": 1.6, "edge": 3.8, "crunch": 8.5, "overdrive": 17.5, "high_gain": 34.0, "fuzz": 52.0, "bass_amp": 5.2}
        g1 = gain_table.get(cfg.mode, 8.5) * (0.35 + 1.55 * cfg.drive)
        bias1 = 0.16 if cfg.mode != "fuzz" else 0.24
        s1 = np.tanh(g1 * (x_os + bias1 * 0.12)) - math.tanh(g1 * bias1 * 0.12)
        s1 = signal.sosfilt(_safe_butter(1, (42.0, 7200.0), "band", sr_os), s1)

        env_os = signal.lfilter([0.0005], [1.0, -0.9995], np.abs(s1))
        sag = 1.0 / (1.0 + 0.55 * env_os)
        g2 = 1.4 + 2.6 * cfg.drive + (1.2 if cfg.mode in ("high_gain", "fuzz") else 0.0)
        bias2 = -0.11
        s2 = np.tanh(g2 * sag * (s1 + bias2 * 0.10)) - math.tanh(g2 * bias2 * 0.10)

        comp_gain = 1.0 / (1.0 + 0.35 * math.log1p(g1 * g2 * 0.25))
        y = signal.resample_poly(s2, 1, up)[:len(x)] * comp_gain * 1.45

        tone_eq = (
            ParametricEQ(sr=sr)
            .add_band("low_shelf", 120.0, (cfg.bass - 0.5) * 11.0, q=0.75)
            .add_band("peak", 620.0, (cfg.mid - 0.5) * 10.0, q=0.95)
            .add_band("high_shelf", 2600.0, (cfg.treble - 0.5) * 10.0, q=0.75)
            .add_band("peak", 4400.0, (cfg.presence - 0.5) * 8.0, q=1.2)
        )
        y = tone_eq.process(y)
        if cfg.cab and cfg.cab != "none":
            y = signal.fftconvolve(y, build_cabinet_ir(cfg.cab, sr=sr), mode="full")[:len(x)]
        return y * cfg.output_level


class ChorusFX:
    def __init__(self, rate_hz: float = 0.65, depth_ms: float = 3.2, mix: float = 0.32, sr: int = 48000):
        self.rate_hz, self.depth_ms, self.mix, self.sr = rate_hz, depth_ms, mix, sr

    def process(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return x
        mono = 0.5 * (x[:, 0] + x[:, 1]) if x.ndim == 2 else x.astype(np.float64)
        N = len(mono)
        t = np.arange(N, dtype=np.float64) / self.sr
        base_samp = 0.011 * self.sr
        depth_samp = (self.depth_ms / 1000.0) * self.sr
        dL = base_samp + depth_samp * (0.5 + 0.5 * np.sin(2.0 * np.pi * self.rate_hz * t))
        dR = base_samp + depth_samp * (0.5 + 0.5 * np.sin(2.0 * np.pi * self.rate_hz * t + math.pi * 0.65))
        max_d = int(math.ceil(base_samp + depth_samp)) + 4
        pad_x = np.concatenate([np.zeros(max_d), mono, np.zeros(2)])
        idx = max_d + np.arange(N, dtype=np.float64)

        def read_frac(d):
            pos = idx - d
            i0 = np.floor(pos).astype(np.int64)
            mu = pos - i0
            return (1.0 - mu) * pad_x[i0] + mu * pad_x[i0 + 1]

        dry = x if x.ndim == 2 else np.column_stack([mono, mono])
        wet = np.column_stack([read_frac(dL), read_frac(dR)])
        return dry * (1.0 - 0.35 * self.mix) + wet * self.mix


# =============================================================================
# 8. 360° BINAURAL SPATIALIZER, STEREO TAPE ECHO & 8-CH HADAMARD FDN REVERB
# =============================================================================

class Spatializer360:
    """Woodworth ITD + Contralateral Head Shadow ILD + Front/Back & Elevation Pinna Cues + 360° Early Reflections."""

    def __init__(self, sr: int = 48000):
        self.sr = sr

    def process(
        self,
        x: np.ndarray,
        azimuth_deg: Union[float, Sequence[float], np.ndarray] = 0.0,
        elevation_deg: float = 0.0,
        distance: float = 1.0,
        stereo_width_deg: float = 28.0,
        early_reflections: float = 0.16,
    ) -> np.ndarray:
        if len(x) == 0:
            return np.zeros((0, 2), dtype=np.float64)
        az_in = np.asarray(azimuth_deg, dtype=np.float64)
        if x.ndim == 2:
            if abs(stereo_width_deg) > 1.0:
                L = self.process(x[:, 0], az_in - stereo_width_deg * 0.5, elevation_deg, distance, 0.0, 0.0)
                R = self.process(x[:, 1], az_in + stereo_width_deg * 0.5, elevation_deg, distance, 0.0, 0.0)
                out = 0.707 * (L + R)
                if early_reflections > 0.005:
                    out += early_reflections * self._early_reflections_360(0.5 * (x[:, 0] + x[:, 1]), float(np.mean(az_in)))
                return out
            mono = 0.5 * (x[:, 0] + x[:, 1])
        else:
            mono = x.astype(np.float64)

        N = len(mono)
        if az_in.ndim == 0:
            az = np.full(N, float(az_in), dtype=np.float64)
        elif len(az_in) != N:
            az = np.interp(np.linspace(0.0, 1.0, N), np.linspace(0.0, 1.0, len(az_in)), az_in)
        else:
            az = az_in

        az_rad = np.deg2rad(az)
        el_rad = math.radians(float(np.clip(elevation_deg, -85.0, 85.0)))
        sin_alpha = np.clip(np.sin(az_rad) * math.cos(el_rad), -1.0, 1.0)
        alpha = np.arcsin(sin_alpha)

        itd_samp = (0.0875 / 343.0) * (np.abs(alpha) + np.abs(sin_alpha)) * self.sr
        delay_L = np.where(sin_alpha > 0.0, itd_samp, 0.0)
        delay_R = np.where(sin_alpha < 0.0, itd_samp, 0.0)

        max_d = int(math.ceil(float(np.max(itd_samp)))) + 4
        pad_x = np.concatenate([np.zeros(max_d), mono, np.zeros(4)])
        n_idx = max_d + np.arange(N, dtype=np.float64)

        def frac_cubic(d_vec):
            pos = n_idx - d_vec
            i0 = np.floor(pos).astype(np.int64)
            mu = pos - i0
            c0 = -mu * (mu - 1.0) * (mu - 2.0) / 6.0
            c1 = (mu + 1.0) * (mu - 1.0) * (mu - 2.0) / 2.0
            c2 = -(mu + 1.0) * mu * (mu - 2.0) / 2.0
            c3 = (mu + 1.0) * mu * (mu - 1.0) / 6.0
            return c0 * pad_x[i0 - 1] + c1 * pad_x[i0] + c2 * pad_x[i0 + 1] + c3 * pad_x[i0 + 2]

        yL, yR = frac_cubic(delay_L), frac_cubic(delay_R)

        mono_sh = signal.sosfilt(_safe_butter(1, 1350.0, "low", self.sr), mono)
        pad_sh = np.concatenate([np.zeros(max_d), mono_sh, np.zeros(4)])

        def frac_lin_sh(d_vec):
            pos = n_idx - d_vec
            i0 = np.floor(pos).astype(np.int64)
            mu = pos - i0
            return (1.0 - mu) * pad_sh[i0] + mu * pad_sh[i0 + 1]

        sh_L, sh_R = np.clip(sin_alpha, 0.0, 1.0) * 0.70, np.clip(-sin_alpha, 0.0, 1.0) * 0.70
        yL = (1.0 - sh_L) * yL + sh_L * frac_lin_sh(delay_L)
        yR = (1.0 - sh_R) * yR + sh_R * frac_lin_sh(delay_R)

        gain_L, gain_R = 0.80 - 0.30 * sin_alpha, 0.80 + 0.30 * sin_alpha
        norm = 1.0 / np.sqrt(0.5 * (gain_L ** 2 + gain_R ** 2))
        yL *= gain_L * norm
        yR *= gain_R * norm

        back_amt = np.clip(-(np.cos(az_rad) * math.cos(el_rad)), 0.0, 1.0)
        if np.any(back_amt > 0.02):
            sos_rear = _safe_butter(1, 3500.0, "low", self.sr)
            yL = (1.0 - 0.45 * back_amt) * yL + (0.45 * back_amt) * signal.sosfilt(sos_rear, yL)
            yR = (1.0 - 0.45 * back_amt) * yR + (0.45 * back_amt) * signal.sosfilt(sos_rear, yR)

        if abs(elevation_deg) > 4.0:
            eq_el = ParametricEQ(sr=self.sr).add_band("peak", 7400.0, np.clip(elevation_deg / 90.0, -1.0, 1.0) * 3.5, q=1.4)
            yL, yR = eq_el.process(yL), eq_el.process(yR)

        dist = max(0.35, float(distance))
        if dist > 1.05:
            sos_air = _safe_butter(1, max(2400.0, 16500.0 / (1.0 + 0.35 * (dist - 1.0))), "low", self.sr)
            yL, yR = signal.sosfilt(sos_air, yL), signal.sosfilt(sos_air, yR)
        out = np.column_stack([yL, yR]) / (1.0 + 0.36 * (dist - 1.0))

        if early_reflections > 0.005:
            out += early_reflections * self._early_reflections_360(mono, float(np.mean(az)))
        return out

    def _early_reflections_360(self, mono: np.ndarray, source_az_deg: float) -> np.ndarray:
        taps = [(7.3, 0.42, source_az_deg - 75.0), (11.1, 0.36, source_az_deg + 85.0), (15.7, 0.30, source_az_deg + 160.0),
                (20.4, 0.25, source_az_deg - 140.0), (25.9, 0.20, source_az_deg + 45.0), (31.2, 0.16, source_az_deg - 35.0)]
        x_d = signal.sosfilt(_safe_butter(1, 3400.0, "low", self.sr), mono)
        N = len(mono)
        er = np.zeros((N, 2), dtype=np.float64)
        for ms, amp, az in taps:
            d = int(ms * self.sr / 1000.0)
            if d < N:
                pan = 0.5 * (math.sin(math.radians(az)) + 1.0)
                er[d:, 0] += x_d[:-d] * math.sqrt(max(0.0, 1.0 - pan)) * amp
                er[d:, 1] += x_d[:-d] * math.sqrt(max(0.0, pan)) * amp
        return er


class StereoEcho:
    def __init__(self, delay_l_ms: float = 375.0, delay_r_ms: float = 500.0, feedback: float = 0.36, mix: float = 0.22, ping_pong: bool = True, wow_depth_ms: float = 0.65, sr: int = 48000):
        self.delay_l_ms, self.delay_r_ms = delay_l_ms, delay_r_ms
        self.feedback = float(np.clip(feedback, 0.0, 0.88))
        self.mix = float(np.clip(mix, 0.0, 1.0))
        self.ping_pong, self.wow_depth_ms, self.sr = ping_pong, wow_depth_ms, sr

    def process(self, x: np.ndarray, extend_tail_s: float = 1.6, only_wet: bool = False) -> np.ndarray:
        stereo = x.astype(np.float64) if x.ndim == 2 else np.column_stack([x, x]).astype(np.float64)
        N = stereo.shape[0]
        total_N = N + int(extend_tail_s * self.sr)
        src = np.zeros((total_N, 2), dtype=np.float64)
        src[:N] = stereo

        dL_b, dR_b = max(48.0, self.delay_l_ms * self.sr / 1000.0), max(48.0, self.delay_r_ms * self.sr / 1000.0)
        blk = max(32, min(512, int(min(dL_b, dR_b)) - 8))
        max_d = int(math.ceil(max(dL_b, dR_b) + self.wow_depth_ms * self.sr / 1000.0)) + 16
        buf = np.zeros((2, max_d + total_N), dtype=np.float64)
        wet = np.zeros((total_N, 2), dtype=np.float64)

        sos_fb = _safe_butter(1, (160.0, 3400.0), "band", self.sr)
        zi_L = signal.sosfilt_zi(sos_fb) * 0.0
        zi_R = signal.sosfilt_zi(sos_fb) * 0.0
        wow_s = self.wow_depth_ms * self.sr / 1000.0

        idx = 0
        while idx < total_N:
            K = min(blk, total_N - idx)
            t_b = (idx + np.arange(K, dtype=np.float64)) / self.sr
            posL = max_d + idx + np.arange(K, dtype=np.float64) - (dL_b + wow_s * np.sin(2.0 * np.pi * 0.45 * t_b))
            posR = max_d + idx + np.arange(K, dtype=np.float64) - (dR_b + wow_s * np.sin(2.0 * np.pi * 0.52 * t_b + 1.1))
            i0L, i0R = np.floor(posL).astype(np.int64), np.floor(posR).astype(np.int64)
            muL, muR = posL - i0L, posR - i0R
            tapL = (1.0 - muL) * buf[0, i0L] + muL * buf[0, i0L + 1]
            tapR = (1.0 - muR) * buf[1, i0R] + muR * buf[1, i0R + 1]
            fbL, zi_L = signal.sosfilt(sos_fb, tapL, zi=zi_L)
            fbR, zi_R = signal.sosfilt(sos_fb, tapR, zi=zi_R)
            fbL, fbR = np.tanh(fbL * 1.1) / 1.1, np.tanh(fbR * 1.1) / 1.1

            if self.ping_pong:
                in_m = 0.5 * (src[idx:idx + K, 0] + src[idx:idx + K, 1])
                buf[0, max_d + idx:max_d + idx + K] = in_m + self.feedback * fbR
                buf[1, max_d + idx:max_d + idx + K] = self.feedback * fbL
            else:
                buf[0, max_d + idx:max_d + idx + K] = src[idx:idx + K, 0] + self.feedback * fbL
                buf[1, max_d + idx:max_d + idx + K] = src[idx:idx + K, 1] + self.feedback * fbR
            wet[idx:idx + K, 0], wet[idx:idx + K, 1] = tapL, tapR
            idx += K

        return (wet * self.mix) if only_wet else (src + wet * self.mix)


REVERB_PRESETS = {
    "studio_room":  dict(decay_s=1.1, damping=0.52, predelay_ms=10.0, mod_depth=0.0012),
    "warm_plate":   dict(decay_s=1.9, damping=0.38, predelay_ms=16.0, mod_depth=0.0020),
    "concert_hall": dict(decay_s=2.8, damping=0.45, predelay_ms=26.0, mod_depth=0.0024),
    "epic_arena":   dict(decay_s=4.2, damping=0.48, predelay_ms=34.0, mod_depth=0.0028),
}


class Reverb360:
    """8-Channel Modulated Hadamard Feedback Delay Network (FDN) 360° Reverb."""

    def __init__(self, preset: str = "warm_plate", decay_s: Optional[float] = None, damping: Optional[float] = None, predelay_ms: Optional[float] = None, mix: float = 0.24, mod_depth: Optional[float] = None, sr: int = 48000):
        p = REVERB_PRESETS.get(preset, REVERB_PRESETS["warm_plate"])
        self.decay_s = decay_s if decay_s is not None else p["decay_s"]
        self.damping = damping if damping is not None else p["damping"]
        self.predelay_ms = predelay_ms if predelay_ms is not None else p["predelay_ms"]
        self.mod_depth = mod_depth if mod_depth is not None else p["mod_depth"]
        self.mix = float(np.clip(mix, 0.0, 1.0))
        self.sr = sr

    def process(self, x: np.ndarray, extend_tail_s: Optional[float] = None, only_wet: bool = False) -> np.ndarray:
        stereo = x.astype(np.float64) if x.ndim == 2 else np.column_stack([x, x]).astype(np.float64)
        N = stereo.shape[0]
        tail_s = extend_tail_s if extend_tail_s is not None else min(3.5, self.decay_s * 0.95)
        total_N = N + int(tail_s * self.sr)
        src = np.zeros((total_N, 2), dtype=np.float64)
        src[:N] = stereo

        pd_samp = max(1, int(self.predelay_ms * self.sr / 1000.0))
        src_pd = np.zeros_like(src)
        if pd_samp < total_N:
            src_pd[pd_samp:] = src[:-pd_samp]

        delays_ms = np.array([23.13, 29.71, 36.83, 43.91, 52.37, 61.19, 71.09, 82.43])
        delays_samp = delays_ms * (self.sr / 1000.0)
        blk = max(32, min(512, int(np.min(delays_samp)) - 8))

        H = np.array([[1.0]], dtype=np.float64)
        for _ in range(3):
            H = np.block([[H, H], [H, -H]])
        H /= math.sqrt(8.0)

        g = 10.0 ** (-3.0 * (delays_ms / 1000.0) / max(0.15, self.decay_s))
        d_coeff = float(np.clip(self.damping, 0.05, 0.90))
        mod_samp = self.mod_depth * self.sr
        lfo_rates = np.array([0.37, 0.43, 0.51, 0.61, 0.71, 0.83, 0.97, 1.09])
        lfo_phases = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)

        max_d = int(math.ceil(np.max(delays_samp) + mod_samp)) + 16
        ring = np.zeros((8, max_d + total_N), dtype=np.float64)
        lp_zi = np.zeros((8, 1), dtype=np.float64)
        b_rv, a_rv = np.array([1.0 - d_coeff]), np.array([1.0, -d_coeff])
        wet = np.zeros((total_N, 2), dtype=np.float64)

        in_L, in_R = src_pd[:, 0], src_pd[:, 1]
        in_M, in_S = 0.5 * (in_L + in_R), 0.5 * (in_L - in_R)
        in_vec_all = np.vstack([in_L * 0.5, in_R * 0.5, in_M * 0.5, -in_M * 0.5, in_S * 0.5, -in_S * 0.5, in_L * 0.35 + in_R * 0.15, in_R * 0.35 + in_L * 0.15])
        out_L_w = np.array([1.0, 0.3, 0.8, -0.4, 0.7, -0.5, 0.6, 0.2]) * 0.35
        out_R_w = np.array([0.3, 1.0, -0.4, 0.8, -0.5, 0.7, 0.2, 0.6]) * 0.35
        ch_idx = np.arange(8)[:, None]

        idx = 0
        while idx < total_N:
            K = min(blk, total_N - idx)
            t_b = (idx + np.arange(K, dtype=np.float64)) / self.sr
            d_mod = delays_samp[:, None] + mod_samp * np.sin(2.0 * np.pi * lfo_rates[:, None] * t_b[None, :] + lfo_phases[:, None])
            pos = (max_d + idx + np.arange(K, dtype=np.float64))[None, :] - d_mod
            i0 = np.floor(pos).astype(np.int64)
            mu = pos - i0
            tap = (1.0 - mu) * ring[ch_idx, i0] + mu * ring[ch_idx, i0 + 1]
            tap_lp, lp_zi = signal.lfilter(b_rv, a_rv, tap, axis=1, zi=lp_zi)
            ring[:, max_d + idx:max_d + idx + K] = in_vec_all[:, idx:idx + K] + (H @ tap_lp) * g[:, None]
            wet[idx:idx + K, 0] = out_L_w @ tap_lp
            wet[idx:idx + K, 1] = out_R_w @ tap_lp
            idx += K

        wet = signal.sosfilt(_safe_butter(1, (110.0, 9500.0), "band", self.sr), wet, axis=0)
        return (wet * self.mix) if only_wet else (src * (1.0 - 0.15 * self.mix) + wet * self.mix)


# =============================================================================
# 9. BUS COMPRESSOR, TRUE-PEAK LIMITER & EBU R128 LUFS MASTER CHAIN
# =============================================================================

class BusCompressor:
    def __init__(self, threshold_db: float = -12.0, ratio: float = 3.2, attack_ms: float = 12.0, release_ms: float = 120.0, knee_db: float = 5.0, makeup_db: float = 2.5, sr: int = 48000):
        self.threshold_db, self.ratio, self.attack_ms, self.release_ms, self.knee_db, self.makeup_db, self.sr = (
            threshold_db, ratio, attack_ms, release_ms, knee_db, makeup_db, sr
        )

    def process(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return x
        stereo = x.astype(np.float64) if x.ndim == 2 else np.column_stack([x, x]).astype(np.float64)
        det_db = 20.0 * np.log10(np.maximum(np.max(np.abs(stereo), axis=1), 1e-8))
        T, R, W = self.threshold_db, max(1.0, self.ratio), max(0.0, self.knee_db)
        over = det_db - T
        if W > 1e-3:
            gr_db = np.where(2.0 * over < -W, 0.0, np.where(2.0 * over > W, over * (1.0 - 1.0 / R), (1.0 - 1.0 / R) * ((over + 0.5 * W) ** 2) / (2.0 * W)))
        else:
            gr_db = np.maximum(0.0, over) * (1.0 - 1.0 / R)

        hop = 16
        N = len(gr_db)
        gr_blk = np.max(np.pad(gr_db, (0, (-N) % hop), mode="edge").reshape(-1, hop), axis=1)
        sr_blk = self.sr / hop
        a_att = math.exp(-1.0 / max(1.0, (self.attack_ms / 1000.0) * sr_blk))
        a_rel = math.exp(-1.0 / max(1.0, (self.release_ms / 1000.0) * sr_blk))
        env_blk = np.empty_like(gr_blk)
        cur = 0.0
        for i in range(len(gr_blk)):
            tv = -gr_blk[i]
            coeff = a_att if tv < cur else a_rel
            cur = coeff * cur + (1.0 - coeff) * tv
            env_blk[i] = cur
        env = np.interp(np.arange(N, dtype=np.float64), np.arange(len(env_blk), dtype=np.float64) * hop + 0.5 * (hop - 1), env_blk)
        return stereo * (10.0 ** ((env + self.makeup_db) / 20.0))[:, None]


def measure_lufs(stereo: np.ndarray, sr: int = 48000) -> float:
    x = stereo if stereo.ndim == 2 else np.column_stack([stereo, stereo])
    if len(x) < 16 or np.max(np.abs(x)) < 1e-12:
        return -70.0
    A = 10.0 ** (4.0 / 40.0)
    w0 = 2.0 * math.pi * 1681.97 / sr
    cos_w, sin_w = math.cos(w0), math.sin(w0)
    alpha = sin_w / (2.0 * 0.7071)
    sq = 2.0 * math.sqrt(A) * alpha
    b0, b1, b2 = A * ((A + 1.0) + (A - 1.0) * cos_w + sq), -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w), A * ((A + 1.0) + (A - 1.0) * cos_w - sq)
    a0, a1, a2 = (A + 1.0) - (A - 1.0) * cos_w + sq, 2.0 * ((A - 1.0) - (A + 1.0) * cos_w), (A + 1.0) - (A - 1.0) * cos_w - sq
    y = signal.lfilter([b0 / a0, b1 / a0, b2 / a0], [1.0, a1 / a0, a2 / a0], x, axis=0)
    y = signal.sosfilt(_safe_buttery = signal.sosfilt(_safe_butter(2, 38.135, "high", sr), y, axis=0)

    blk_len = max(1, int(0.400 * sr))
    hop = max(1, int(0.100 * sr))
    if len(y) <= blk_len:
        mean_sq = float(np.sum(np.mean(y ** 2, axis=0)))
        return -0.691 + 10.0 * math.log10(max(mean_sq, 1e-12))

    powers = []
    for st in range(0, len(y) - blk_len + 1, hop):
        p = float(np.sum(np.mean(y[st:st + blk_len] ** 2, axis=0)))
        if -0.691 + 10.0 * math.log10(max(p, 1e-12)) > -70.0:
            powers.append(p)
    if not powers:
        return -70.0
    powers_arr = np.array(powers, dtype=np.float64)
    gamma_a = -0.691 + 10.0 * math.log10(float(np.mean(powers_arr)))
    rel_thresh_p = 10.0 ** ((gamma_a - 10.0 + 0.691) / 10.0)
    gated = powers_arr[powers_arr >= rel_thresh_p]
    if len(gated) == 0:
        gated = powers_arr
    return -0.691 + 10.0 * math.log10(max(float(np.mean(gated)), 1e-12))


def measure_true_peak_db(stereo: np.ndarray, oversample: int = 4) -> float:
    if len(stereo) == 0:
        return -120.0
    up = signal.resample_poly(stereo, oversample, 1, axis=0)
    return 20.0 * math.log10(max(float(np.max(np.abs(up))), 1e-12))


class MasterChain:
    """
    Studio Mastering Console:
    - Sub-bass cleanup HPF & tonal polish EQ
    - Pre-leveled Glue Bus Compressor
    - ITU-R BS.1770-4 LUFS loudness normalizer
    - Lookahead 4x-oversampled True-Peak Limiter (zero inter-sample clipping)
    """

    def __init__(
        self,
        target_lufs: float = -13.5,
        true_peak_ceiling_db: float = -1.0,
        bus_comp: Optional[BusCompressor] = None,
        master_eq: Optional[ParametricEQ] = None,
        sr: int = 48000,
    ):
        self.target_lufs = target_lufs
        self.true_peak_ceiling_db = true_peak_ceiling_db
        self.bus_comp = bus_comp if bus_comp is not None else BusCompressor(sr=sr)
        if master_eq is not None:
            self.master_eq = master_eq
        else:
            self.master_eq = (
                ParametricEQ(sr=sr)
                .add_band("hpf", 28.0, order=2)
                .add_band("low_shelf", 75.0, 0.8, q=0.7)
                .add_band("peak", 320.0, -0.8, q=1.2)
                .add_band("high_shelf", 10500.0, 1.2, q=0.7)
            )
        self.sr = sr

    def _true_peak_limit(self, stereo: np.ndarray, ceiling_db: float) -> np.ndarray:
        ceiling = 10.0 ** (ceiling_db / 20.0)
        up = signal.resample_poly(stereo, 4, 1, axis=0)
        pk_up = np.max(np.abs(up), axis=1)
        trim = (len(pk_up) // 4) * 4
        pk_base = np.max(pk_up[:trim].reshape(-1, 4), axis=1) if trim >= 4 else np.max(np.abs(stereo), axis=1)
        if len(pk_base) < len(stereo):
            pk_base = np.pad(pk_base, (0, len(stereo) - len(pk_base)), mode="edge")
        pk_base = pk_base[:len(stereo)]

        la = max(1, int(0.005 * self.sr))
        pk_la = maximum_filter1d(pk_base, size=la * 2 + 1)
        needed_gain = np.minimum(1.0, (ceiling * 0.990) / np.maximum(pk_la, 1e-12))

        hop = 16
        N = len(needed_gain)
        ng_blk = np.min(np.pad(needed_gain, (0, (-N) % hop), mode="edge").reshape(-1, hop), axis=1)
        a_rel = math.exp(-1.0 / max(1.0, 0.065 * (self.sr / hop)))
        g_blk = np.empty_like(ng_blk)
        cur = 1.0
        for i in range(len(ng_blk)):
            ng = ng_blk[i]
            cur = ng if ng < cur else (a_rel * cur + (1.0 - a_rel) * ng)
            g_blk[i] = min(cur, ng)

        gain_smooth = np.interp(np.arange(N, dtype=np.float64), np.arange(len(g_blk), dtype=np.float64) * hop + 0.5 * (hop - 1), g_blk)
        limited = stereo * np.minimum(gain_smooth, needed_gain)[:, None]

        tp_now = measure_true_peak_db(limited, 4)
        if tp_now > ceiling_db:
            limited *= 10.0 ** ((ceiling_db - tp_now - 0.05) / 20.0)
        return limited

    def process(self, x: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        stereo = x.astype(np.float64) if x.ndim == 2 else np.column_stack([x, x]).astype(np.float64)
        stereo = np.nan_to_num(stereo, nan=0.0, posinf=0.0, neginf=0.0)
        if len(stereo) == 0 or np.max(np.abs(stereo)) < 1e-12:
            return stereo, {"lufs": -70.0, "true_peak_dbtp": -120.0, "sample_peak_dbfs": -120.0, "rms_dbfs": -120.0, "crest_factor_db": 0.0}

        y = self.master_eq.process(stereo)
        pre_lufs = measure_lufs(y, self.sr)
        if pre_lufs > -65.0:
            y = y * (10.0 ** ((-15.0 - pre_lufs) / 20.0))
        y = self.bus_comp.process(y)

        for _ in range(2):
            cur_lufs = measure_lufs(y, self.sr)
            if cur_lufs > -65.0:
                delta_db = float(np.clip(self.target_lufs - cur_lufs, -24.0, 24.0))
                y = y * (10.0 ** (delta_db / 20.0))
            y = self._true_peak_limit(y, self.true_peak_ceiling_db)

        lufs_final = measure_lufs(y, self.sr)
        tp_final = measure_true_peak_db(y, 4)
        rms_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(y ** 2))), 1e-12))
        peak_db = 20.0 * math.log10(max(float(np.max(np.abs(y))), 1e-12))
        stats = {
            "lufs": round(lufs_final, 2),
            "true_peak_dbtp": round(tp_final, 2),
            "sample_peak_dbfs": round(peak_db, 2),
            "rms_dbfs": round(rms_db, 2),
            "crest_factor_db": round(peak_db - rms_db, 2),
        }
        return y, stats


# =============================================================================
# 10. MULTI-GUITAR STACKER & 360° STUDIO MIXER
# =============================================================================

@dataclass
class GuitarLayerSpec:
    """One physical guitar + amp/cab/EQ/360°-position layer in a stacked production."""
    name: str
    guitar_preset: str
    amp_config: Optional[AmpConfig] = None
    eq_bands: List[EQBand] = field(default_factory=list)
    azimuth_deg: float = 0.0
    elevation_deg: float = 0.0
    distance: float = 1.0
    gain_db: float = 0.0
    reverb_send: float = 0.20
    echo_send: float = 0.0
    chorus_mix: float = 0.0
    timing_offset_ms: float = 0.0
    detune_cents: float = 0.0
    octave_shift: int = 0
    capo: int = 0
    seed_offset: int = 0


def build_wall_of_sound_layers() -> List[GuitarLayerSpec]:
    """5-guitar layered wall: OD Les Paul + Crunch Strat + Dreadnought + 12-String + Tele Edge."""
    return [
        GuitarLayerSpec(
            "lp_crunch_L", "electric_les_paul",
            AmpConfig("overdrive", drive=0.62, bass=0.52, mid=0.62, treble=0.60, presence=0.55, ts_boost=0.50, cab="4x12_v30", output_level=0.85),
            [EQBand("hpf", 95.0), EQBand("peak", 250.0, -2.0, 1.3), EQBand("peak", 2800.0, 1.8, 1.4)],
            azimuth_deg=-52.0, elevation_deg=2.0, distance=1.05, gain_db=-1.5, reverb_send=0.16, timing_offset_ms=-7.0, detune_cents=-1.8, seed_offset=11,
        ),
        GuitarLayerSpec(
            "strat_od_R", "electric_strat_bridge",
            AmpConfig("crunch", drive=0.68, bass=0.50, mid=0.58, treble=0.64, presence=0.62, ts_boost=0.45, cab="4x12_greenback", output_level=0.85),
            [EQBand("hpf", 105.0), EQBand("peak", 350.0, -2.0, 1.3), EQBand("peak", 3200.0, 2.0, 1.4)],
            azimuth_deg=52.0, elevation_deg=2.0, distance=1.05, gain_db=-1.5, reverb_send=0.16, timing_offset_ms=8.5, detune_cents=2.1, seed_offset=29,
        ),
        GuitarLayerSpec(
            "dreadnought_L", "acoustic_dreadnought",
            AmpConfig("acoustic_preamp", bass=0.44, mid=0.46, treble=0.62, cab="acoustic_mic", output_level=0.90),
            [EQBand("hpf", 110.0), EQBand("peak", 210.0, -2.5, 1.2), EQBand("high_shelf", 5200.0, 2.5, 0.8)],
            azimuth_deg=-24.0, elevation_deg=8.0, distance=0.95, gain_db=-3.0, reverb_send=0.25, timing_offset_ms=-3.5, detune_cents=1.2, seed_offset=47,
        ),
        GuitarLayerSpec(
            "acoustic12_R", "acoustic_12string",
            AmpConfig("acoustic_preamp", bass=0.40, mid=0.48, treble=0.68, cab="acoustic_mic", output_level=0.90),
            [EQBand("hpf", 125.0), EQBand("high_shelf", 6500.0, 3.0, 0.8)],
            azimuth_deg=24.0, elevation_deg=10.0, distance=0.98, gain_db=-4.0, reverb_send=0.28, chorus_mix=0.18, timing_offset_ms=4.5, detune_cents=-1.4, seed_offset=73,
        ),
        GuitarLayerSpec(
            "tele_edge_C", "electric_tele_twang",
            AmpConfig("edge", drive=0.48, bass=0.48, mid=0.58, treble=0.60, cab="2x12_twin", output_level=0.82),
            [EQBand("hpf", 115.0), EQBand("peak", 1800.0, 2.2, 1.2)],
            azimuth_deg=0.0, elevation_deg=-4.0, distance=1.18, gain_db=-5.0, reverb_send=0.22, echo_send=0.12, timing_offset_ms=1.5, seed_offset=97,
        ),
    ]


def build_modern_metal_quad_layers() -> List[GuitarLayerSpec]:
    """Quad-tracked high-gain metal wall + center acoustic pick transient layer."""
    return [
        GuitarLayerSpec(
            "metal_7str_L1", "electric_metal_7string",
            AmpConfig("high_gain", drive=0.72, bass=0.48, mid=0.64, treble=0.66, presence=0.65, tight_hpf_hz=125.0, ts_boost=0.72, cab="4x12_v30", gate_thresh=0.004),
            [EQBand("hpf", 95.0), EQBand("peak", 240.0, -2.5, 1.4), EQBand("peak", 1800.0, 2.0, 1.3)],
            azimuth_deg=-70.0, distance=1.0, gain_db=-1.0, reverb_send=0.10, timing_offset_ms=-9.0, detune_cents=-1.5, seed_offset=13,
        ),
        GuitarLayerSpec(
            "metal_lp_R1", "electric_les_paul",
            AmpConfig("high_gain", drive=0.70, bass=0.50, mid=0.60, treble=0.64, presence=0.62, tight_hpf_hz=120.0, ts_boost=0.68, cab="4x12_v30", gate_thresh=0.004),
            [EQBand("hpf", 95.0), EQBand("peak", 260.0, -2.5, 1.4), EQBand("peak", 2300.0, 2.0, 1.3)],
            azimuth_deg=70.0, distance=1.0, gain_db=-1.0, reverb_send=0.10, timing_offset_ms=10.0, detune_cents=1.8, seed_offset=31,
        ),
        GuitarLayerSpec(
            "metal_7str_L2", "electric_metal_7string",
            AmpConfig("overdrive", drive=0.64, bass=0.45, mid=0.68, treble=0.62, tight_hpf_hz=130.0, ts_boost=0.60, cab="4x12_greenback", gate_thresh=0.004, output_level=0.82),
            [EQBand("hpf", 110.0), EQBand("peak", 1200.0, 1.8, 1.2)],
            azimuth_deg=-42.0, elevation_deg=6.0, distance=1.08, gain_db=-3.5, reverb_send=0.12, timing_offset_ms=-4.0, detune_cents=2.2, seed_offset=53,
        ),
        GuitarLayerSpec(
            "metal_strat_R2", "electric_strat_bridge",
            AmpConfig("high_gain", drive=0.65, bass=0.46, mid=0.65, treble=0.62, tight_hpf_hz=125.0, ts_boost=0.65, cab="4x12_greenback", gate_thresh=0.004, output_level=0.82),
            [EQBand("hpf", 110.0), EQBand("peak", 1500.0, 1.8, 1.2)],
            azimuth_deg=42.0, elevation_deg=6.0, distance=1.08, gain_db=-3.5, reverb_send=0.12, timing_offset_ms=5.0, detune_cents=-2.0, seed_offset=71,
        ),
        GuitarLayerSpec(
            "acoustic_pick_C", "acoustic_dreadnought",
            AmpConfig("acoustic_preamp", bass=0.35, mid=0.50, treble=0.68, cab="acoustic_mic"),
            [EQBand("hpf", 220.0), EQBand("high_shelf", 4800.0, 2.5, 0.8)],
            azimuth_deg=0.0, elevation_deg=12.0, distance=1.05, gain_db=-8.5, reverb_send=0.16, timing_offset_ms=0.5, seed_offset=91,
        ),
    ]


def build_acoustic_heaven_layers() -> List[GuitarLayerSpec]:
    """360° layered acoustics: Dreadnought + 12-String + Nylon + Fingerstyle + Clean Strat Edge."""
    return [
        GuitarLayerSpec("dread_L", "acoustic_dreadnought", AmpConfig("acoustic_preamp", bass=0.48, mid=0.48, treble=0.60, cab="acoustic_mic"),
                        [EQBand("hpf", 85.0), EQBand("peak", 210.0, -2.0, 1.2)], azimuth_deg=-48.0, elevation_deg=4.0, distance=0.95, gain_db=-1.0, reverb_send=0.28, timing_offset_ms=-6.0, detune_cents=-1.3, seed_offset=11),
        GuitarLayerSpec("12str_R", "acoustic_12string", AmpConfig("acoustic_preamp", bass=0.42, mid=0.50, treble=0.66, cab="acoustic_mic"),
                        [EQBand("hpf", 110.0), EQBand("high_shelf", 6500.0, 2.5)], azimuth_deg=48.0, elevation_deg=8.0, distance=0.98, gain_db=-1.5, reverb_send=0.32, chorus_mix=0.20, timing_offset_ms=7.0, detune_cents=1.5, seed_offset=27),
        GuitarLayerSpec("nylon_rear_L", "acoustic_nylon", AmpConfig("acoustic_preamp", bass=0.52, mid=0.54, treble=0.50, cab="acoustic_mic"),
                        azimuth_deg=-115.0, elevation_deg=12.0, distance=1.18, gain_db=-5.0, reverb_send=0.38, timing_offset_ms=-3.0, seed_offset=49),
        GuitarLayerSpec("finger_rear_R", "acoustic_fingerstyle", AmpConfig("acoustic_preamp", bass=0.48, mid=0.52, treble=0.58, cab="acoustic_mic"),
                        azimuth_deg=115.0, elevation_deg=12.0, distance=1.18, gain_db=-4.5, reverb_send=0.36, echo_send=0.14, timing_offset_ms=4.0, seed_offset=67),
        GuitarLayerSpec("strat_clean_C", "electric_strat_neck", AmpConfig("edge", drive=0.28, cab="2x12_twin"),
                        azimuth_deg=0.0, elevation_deg=-5.0, distance=1.12, gain_db=-5.5, reverb_send=0.28, chorus_mix=0.16, seed_offset=89),
    ]


def build_blues_rock_duo_layers() -> List[GuitarLayerSpec]:
    """Tweed Strat + Greenback Les Paul + Dreadnought body blend."""
    return [
        GuitarLayerSpec("lp_crunch_L", "electric_les_paul", AmpConfig("crunch", drive=0.60, cab="4x12_greenback"),
                        azimuth_deg=-38.0, elevation_deg=2.0, gain_db=-1.0, reverb_send=0.22, echo_send=0.12, timing_offset_ms=-5.0, detune_cents=-1.2, seed_offset=17),
        GuitarLayerSpec("strat_tweed_R", "electric_strat_neck", AmpConfig("overdrive", drive=0.55, cab="1x12_tweed"),
                        azimuth_deg=38.0, elevation_deg=2.0, gain_db=-1.0, reverb_send=0.22, echo_send=0.12, timing_offset_ms=6.0, detune_cents=1.5, seed_offset=41),
        GuitarLayerSpec("acoustic_body_C", "acoustic_dreadnought", AmpConfig("acoustic_preamp", cab="acoustic_mic"),
                        azimuth_deg=0.0, elevation_deg=6.0, distance=1.08, gain_db=-4.5, reverb_send=0.26, seed_offset=61),
    ]


def build_ambient_360_cloud_layers() -> List[GuitarLayerSpec]:
    """Full 360° surround guitar cloud (front + rear + elevated).”"""
    return [
        GuitarLayerSpec("strat_front_L", "electric_strat_neck", AmpConfig("edge", drive=0.46, cab="2x12_twin"),
                        azimuth_deg=-45.0, elevation_deg=5.0, gain_db=-1.5, reverb_send=0.35, echo_send=0.26, chorus_mix=0.25, timing_offset_ms=-6.0, seed_offset=11),
        GuitarLayerSpec("jazz_front_R", "electric_jazz_hollow", AmpConfig("clean", drive=0.32, cab="2x12_twin"),
                        azimuth_deg=45.0, elevation_deg=5.0, gain_db=-1.5, reverb_send=0.35, echo_send=0.26, chorus_mix=0.25, timing_offset_ms=6.0, seed_offset=23),
        GuitarLayerSpec("ac12_rear_L", "acoustic_12string", AmpConfig("acoustic_preamp", cab="acoustic_mic"),
                        azimuth_deg=-130.0, elevation_deg=18.0, distance=1.15, gain_db=-3.0, reverb_send=0.45, echo_send=0.20, timing_offset_ms=-3.0, seed_offset=37),
        GuitarLayerSpec("lp_rear_R", "electric_les_paul", AmpConfig("overdrive", drive=0.64, cab="4x12_v30"),
                        azimuth_deg=130.0, elevation_deg=14.0, distance=1.18, gain_db=-3.5, reverb_send=0.42, echo_send=0.22, timing_offset_ms=4.0, seed_offset=59),
    ]


STACK_PRESETS = {
    "wall_of_sound": build_wall_of_sound_layers,
    "modern_metal_quad": build_modern_metal_quad_layers,
    "acoustic_heaven": build_acoustic_heaven_layers,
    "blues_rock_duo": build_blues_rock_duo_layers,
    "ambient_360_cloud": build_ambient_360_cloud_layers,
}


@dataclass
class MixTrack:
    name: str
    audio: np.ndarray
    azimuth_deg: Union[float, Sequence[float], np.ndarray] = 0.0
    elevation_deg: float = 0.0
    distance: float = 1.0
    stereo_width_deg: float = 28.0
    gain_db: float = 0.0
    eq: Optional[ParametricEQ] = None
    amp: Optional[AmpRig] = None
    chorus: Optional[ChorusFX] = None
    reverb_send: float = 0.20
    echo_send: float = 0.0
    early_reflections: float = 0.14


class StudioMixer360:
    """Complete 360° Spatial Multi-Track Studio Mixing & Mastering Console."""

    def __init__(
        self,
        sr: int = 48000,
        reverb: Optional[Reverb360] = None,
        echo: Optional[StereoEcho] = None,
        master: Optional[MasterChain] = None,
    ):
        self.sr = sr
        self.spatial = Spatializer360(sr=sr)
        self.reverb = reverb if reverb is not None else Reverb360("warm_plate", mix=1.0, sr=sr)
        self.echo = echo if echo is not None else StereoEcho(375.0, 500.0, feedback=0.35, mix=1.0, ping_pong=True, sr=sr)
        self.master = master if master is not None else MasterChain(sr=sr)
        self.tracks: List[MixTrack] = []

    def add_track(self, track: MixTrack) -> "StudioMixer360":
        self.tracks.append(track)
        return self

    def add_stacked_guitar_layers(
        self,
        base_events: Sequence[NoteEvent],
        layers: Optional[Sequence[GuitarLayerSpec]] = None,
        tuning: Optional[Sequence[int]] = None,
        humanize: Optional[HumanizeConfig] = None,
        base_seed: int = 200,
    ) -> "StudioMixer360":
        layer_list = list(layers) if layers is not None else build_wall_of_sound_layers()
        for idx, layer in enumerate(layer_list):
            spec = GuitarSpec(**GUITAR_PRESETS[layer.guitar_preset].__dict__)
            if tuning is not None:
                spec.tuning = list(tuning)

            layer_events: List[NoteEvent] = []
            shift_s = layer.timing_offset_ms / 1000.0
            for ev in base_events:
                ev_d = dict(ev.__dict__)
                ev_d.update(
                    start_s=max(0.0, ev.start_s + shift_s),
                    midi=ev.midi + layer.octave_shift + layer.capo,
                    slide_to_midi=(ev.slide_to_midi + layer.octave_shift + layer.capo) if ev.slide_to_midi is not None else None,
                    tune_offset_cents=ev.tune_offset_cents + layer.detune_cents,
                )
                layer_events.append(NoteEvent(**ev_d))

            seed_i = base_seed + layer.seed_offset + idx * 19
            dry_mono = PhysicalGuitarEngine(spec, sr=self.sr, seed=seed_i).render(layer_events, humanize=humanize, seed=seed_i)
            self.add_track(MixTrack(
                name=layer.name,
                audio=dry_mono,
                azimuth_deg=layer.azimuth_deg,
                elevation_deg=layer.elevation_deg,
                distance=layer.distance,
                gain_db=layer.gain_db,
                eq=ParametricEQ(layer.eq_bands, sr=self.sr) if layer.eq_bands else None,
                amp=AmpRig(layer.amp_config, sr=self.sr) if layer.amp_config is not None else None,
                chorus=ChorusFX(mix=layer.chorus_mix, sr=self.sr) if layer.chorus_mix > 0.01 else None,
                reverb_send=layer.reverb_send,
                echo_send=layer.echo_send,
            ))
        return self

    def render_mix(self) -> Tuple[np.ndarray, Dict[str, float]]:
        if not self.tracks:
            return np.zeros((self.sr, 2), dtype=np.float64), {"lufs": -70.0}

        processed_tracks: List[Tuple[MixTrack, np.ndarray]] = []
        max_len = 0
        for tr in self.tracks:
            sig = tr.audio.astype(np.float64, copy=True)
            if tr.amp is not None:
                sig = tr.amp.process(sig)
            if tr.eq is not None:
                sig = tr.eq.process(sig)
            if tr.chorus is not None:
                sig = tr.chorus.process(sig)
            sig *= 10.0 ** (tr.gain_db / 20.0)

            spat = self.spatial.process(
                sig,
                azimuth_deg=tr.azimuth_deg,
                elevation_deg=tr.elevation_deg,
                distance=tr.distance,
                stereo_width_deg=tr.stereo_width_deg,
                early_reflections=tr.early_reflections,
            )
            processed_tracks.append((tr, spat))
            max_len = max(max_len, len(spat))

        dry_bus = np.zeros((max_len, 2), dtype=np.float64)
        rev_bus = np.zeros((max_len, 2), dtype=np.float64)
        echo_bus = np.zeros((max_len, 2), dtype=np.float64)

        for tr, spat in processed_tracks:
            n = len(spat)
            dry_bus[:n] += spat
            if tr.reverb_send > 0.001:
                rev_bus[:n] += spat * tr.reverb_send
            if tr.echo_send > 0.001:
                echo_bus[:n] += spat * tr.echo_send

        echo_wet = np.zeros_like(dry_bus)
        if np.max(np.abs(echo_bus)) > 1e-7:
            echo_wet_full = self.echo.process(echo_bus, extend_tail_s=1.4, only_wet=True)
            if len(echo_wet_full) > len(dry_bus):
                pad_n = len(echo_wet_full) - len(dry_bus)
                dry_bus = np.pad(dry_bus, ((0, pad_n), (0, 0)))
                rev_bus = np.pad(rev_bus, ((0, pad_n), (0, 0)))
            echo_wet = echo_wet_full[:len(dry_bus)]
            rev_bus += echo_wet * 0.28

        rev_wet = np.zeros_like(dry_bus)
        if np.max(np.abs(rev_bus)) > 1e-7:
            rev_wet_full = self.reverb.process(rev_bus, only_wet=True)
            if len(rev_wet_full) > len(dry_bus):
                pad_n = len(rev_wet_full) - len(dry_bus)
                dry_bus = np.pad(dry_bus, ((0, pad_n), (0, 0)))
                echo_wet = np.pad(echo_wet, ((0, pad_n), (0, 0)))
            rev_wet = rev_wet_full[:len(dry_bus)]

        return self.master.process(dry_bus + echo_wet + rev_wet)


def stack_and_render(
    events: Sequence[NoteEvent],
    stack_preset: Union[str, Sequence[GuitarLayerSpec]] = "wall_of_sound",
    reverb_preset: str = "concert_hall",
    reverb_decay_s: float = 2.4,
    echo_l_ms: float = 375.0,
    echo_r_ms: float = 500.0,
    echo_feedback: float = 0.35,
    target_lufs: float = -13.0,
    true_peak_db: float = -1.0,
    tuning: Optional[Sequence[int]] = None,
    humanize: Optional[HumanizeConfig] = None,
    sr: int = 48000,
    seed: int = 200,
    output_wav: Optional[str] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    layers = STACK_PRESETS[stack_preset]() if isinstance(stack_preset, str) else list(stack_preset)
    mixer = StudioMixer360(
        sr=sr,
        reverb=Reverb360(reverb_preset, decay_s=reverb_decay_s, mix=1.0, sr=sr),
        echo=StereoEcho(echo_l_ms, echo_r_ms, feedback=echo_feedback, mix=1.0, ping_pong=True, sr=sr),
        master=MasterChain(target_lufs=target_lufs, true_peak_ceiling_db=true_peak_db, sr=sr),
    )
    mixer.add_stacked_guitar_layers(events, layers=layers, tuning=tuning, humanize=humanize, base_seed=seed)
    mix, stats = mixer.render_mix()
    if output_wav:
        save_wav(output_wav, mix, sr=sr, bit_depth=24)
    return mix, stats


# =============================================================================
# 11. WAV EXPORT (16-BIT & 24-BIT PCM)
# =============================================================================

def save_wav(path: str, audio: np.ndarray, sr: int = 48000, bit_depth: int = 24) -> None:
    x = np.clip(audio, -1.0, 1.0)
    if x.ndim == 1:
        x = np.column_stack([x, x])
    if bit_depth == 16:
        pcm = np.round(x * 32767.0).astype("<i2")
        with wave.open(path, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
    elif bit_depth == 24:
        scaled = np.ascontiguousarray(np.round(x * 8388607.0), dtype="<i4")
        bytes_le = scaled.view(np.uint8).reshape(-1, 4)[:, :3]
        with wave.open(path, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(3)
            wf.setframerate(sr)
            wf.writeframes(bytes_le.tobytes())
    else:
        raise ValueError("bit_depth must be 16 or 24")


# =============================================================================
# 12. FULL-BAND + 360° STACKED MULTI-GUITAR SHOWCASE DEMO
# =============================================================================

def render_showcase_demo(output_wav: str = "hyperstudio_360_showcase.wav", sr: int = 48000) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Full-band 360° studio production showcasing every engine together:
      - 5-Guitar Stacked Wall of Sound (OD Les Paul, Crunch Strat, Dreadnought, 12-String, Tele Edge)
      - P-Bass through 8x10 Bass Amp Rig
      - Acoustic Rock Drum Kit (Kick, Snare + Ghost Notes, Open/Closed Hi-Hat Choke, Tom Fill, Crash/Ride)
      - Concert Grand Piano + Suitcase Rhodes EP
      - Analog Synth Strings Pad bed
      - 360° Orbiting High-Gain Lead Guitar Solo (Legato, Slide, Bend+Release, Pinch & Natural Harmonics)
      - Stereo Ping-Pong Tape Echo + 8-Channel Hadamard Concert Hall Reverb + EBU R128 LUFS Master!
    """
    bpm = 104.0
    beat_s = 60.0 / bpm
    bar_s = 4.0 * beat_s
    prog = ["Em", "C", "G", "D/F#", "Em", "C", "D", "Em"]

    # 1. Rhythm Guitars (Stacked 5-guitar Wall of Sound)
    rhythm = GuitarTrack("acoustic_dreadnought", sr=sr, seed=10)
    t = 0.0
    for b_idx, ch in enumerate(prog):
        if b_idx % 2 == 0:
            t = rhythm.add_strum_pattern(t, ch, bpm=bpm, pattern="D.M.DU.U.UDU", step_beats=0.333333, velocity=0.86, strum_ms=26.0)
        else:
            t = rhythm.add_strum_pattern(t, ch, bpm=bpm, pattern="D.DU.UDU", step_beats=0.5, velocity=0.84, strum_ms=28.0)

    # 2. P-Bass Foundation
    bass = BassTrack("bass_pbass", sr=sr, seed=88)
    for b_idx, root in enumerate(["E1", "C2", "G1", "F#1", "E1", "C2", "D2", "E1"]):
        bt = b_idx * bar_s
        rm = note_to_midi(root)
        bass.add_note(bt, beat_s * 1.4, rm, velocity=0.90)
        bass.add_note(bt + beat_s * 1.5, beat_s * 0.48, rm, velocity=0.76)
        bass.add_note(bt + beat_s * 2.0, beat_s * 0.95, rm + 7, velocity=0.82)
        bass.add_note(bt + beat_s * 3.0, beat_s * 0.92, rm + (5 if b_idx % 2 == 1 else 0), velocity=0.80)

    # 3. Acoustic Rock Drum Kit (8 bars with hi-hat choke & tom fills)
    drums = DrumTrack("acoustic_rock", sr=sr, seed=404)
    for b_idx in range(len(prog)):
        bt = b_idx * bar_s
        is_fill = b_idx in (3, 7)
        pat = {
            "kick":         "x..x..x...x....." if not is_fill else "x..x..x...x.x...",
            "snare":        "....x..g....x..g" if not is_fill else "....x..g....x...",
            "hihat_closed": "x.x.x.x.x.x.x.o." if not is_fill else "x.x.x.x.x.x.....",
        }
        if b_idx in (0, 4):
            pat["crash"] = "x..............."
        if b_idx >= 4:
            pat["ride"] = "x.x.x.x.x.x.x.x."
        drums.add_pattern(bt, pat, bpm=bpm, step_beats=0.25, velocity=0.86)
        if is_fill:
            drums.add_hit(bt + beat_s * 3.00, "tom_high", velocity=0.84)
            drums.add_hit(bt + beat_s * 3.25, "tom_mid", velocity=0.86)
            drums.add_hit(bt + beat_s * 3.50, "tom_low", velocity=0.88)
            drums.add_hit(bt + beat_s * 3.75, "tom_floor", velocity=0.92)
    drums.add_hit(bar_s * len(prog), "crash", velocity=0.90)
    drums.add_hit(bar_s * len(prog), "kick", velocity=0.88)

    # 4. Concert Grand Piano & Rhodes EP
    piano = PianoTrack("grand_piano", sr=sr, seed=303)
    rhodes = PianoTrack("rhodes_ep", sr=sr, seed=355)
    for b_idx, ch in enumerate(prog):
        bt = b_idx * bar_s
        piano.add_chord(bt, bar_s * 0.95, ch, octave=4, roll_ms=16.0, velocity=0.76, sustain_pedal=True)
        rhodes.add_arpeggio(bt, ch, bpm=bpm, octave=4, order=(1, 2, 3, 4, 3, 2, 3, 4), step_beats=0.5, velocity=0.72)

    # 5. Subtle Analog Synth Strings Bed
    pad = SynthTrack("synth_strings", sr=sr, seed=505)
    for b_idx, ch in enumerate(prog):
        pad.add_chord(b_idx * bar_s, bar_s * 0.96, ch, octave=3, velocity=0.62)

    # 6. 360° Orbiting High-Gain Lead Solo
    lead = GuitarTrack("electric_les_paul", sr=sr, seed=707)
    s0 = bar_s * 2.0
    lead.add_note(s0 - 0.12, 0.12, "B3", velocity=0.75, articulation="rake")
    lead.add_legato_phrase(s0, [("E4", beat_s * 0.65, "normal"), ("G4", beat_s * 0.45, "hammer_on"), ("A4", beat_s * 0.90, "slide")], string=3, velocity=0.90, vibrato_last_cents=20.0)
    lead.add_note(s0 + beat_s * 2.1, beat_s * 1.7, "B4", velocity=0.94, string=4, bend_semitones=2.0, bend_release=True, vibrato_cents=22.0)
    lead.add_legato_phrase(s0 + bar_s, [("D5", beat_s * 0.45, "normal"), ("B4", beat_s * 0.45, "pull_off"), ("A4", beat_s * 0.55, "pull_off"), ("G4", beat_s * 1.35, "slide")], string=4, velocity=0.88, vibrato_last_cents=24.0)
    lead.add_note(s0 + bar_s * 2.0, beat_s * 1.6, "F#4", velocity=0.92, string=3, articulation="pinch_harmonic", harmonic_n=2, vibrato_cents=26.0)
    lead.add_note(s0 + bar_s * 2.0 + beat_s * 1.75, beat_s * 2.2, "E4", velocity=0.92, string=3, bend_semitones=1.0, vibrato_cents=24.0)
    lead.add_note(bar_s * 7.0, bar_s * 1.2, "E4", velocity=0.86, string=5, articulation="harmonic", harmonic_n=2, ring_out_s=1.2)

    # Assemble in 360° Studio Console
    mixer = StudioMixer360(
        sr=sr,
        reverb=Reverb360("concert_hall", decay_s=2.4, mix=1.0, sr=sr),
        echo=StereoEcho(delay_l_ms=60000.0 / bpm * 0.75, delay_r_ms=60000.0 / bpm * 0.5, feedback=0.36, mix=1.0, ping_pong=True, sr=sr),
        master=MasterChain(target_lufs=-13.0, true_peak_ceiling_db=-1.0, sr=sr),
    )
    mixer.add_stacked_guitar_layers(rhythm.events, layers=build_wall_of_sound_layers(), base_seed=500)
    mixer.add_track(MixTrack(
        "p_bass", bass.render(seed_offset=20), azimuth_deg=0.0, elevation_deg=-8.0, distance=0.92, gain_db=-1.0,
        amp=AmpRig(AmpConfig("bass_amp", drive=0.45, bass=0.62, mid=0.58, treble=0.52, cab="bass_8x10", output_level=0.92), sr=sr),
        eq=ParametricEQ([EQBand("hpf", 34.0), EQBand("peak", 90.0, 2.5, 1.2), EQBand("peak", 750.0, 1.8, 1.4)], sr=sr),
        reverb_send=0.04, early_reflections=0.05,
    ))
    mixer.add_track(MixTrack(
        "drums", drums.render(), azimuth_deg=0.0, elevation_deg=0.0, distance=0.95, stereo_width_deg=64.0, gain_db=0.5,
        eq=ParametricEQ([EQBand("hpf", 30.0), EQBand("peak", 60.0, 2.0, 1.2), EQBand("high_shelf", 8000.0, 1.8)], sr=sr),
        reverb_send=0.18, early_reflections=0.12,
    ))
    mixer.add_track(MixTrack(
        "grand_piano", piano.render(), azimuth_deg=-16.0, elevation_deg=6.0, distance=1.05, stereo_width_deg=56.0, gain_db=-4.0,
        eq=ParametricEQ([EQBand("hpf", 85.0), EQBand("peak", 280.0, -2.0, 1.2), EQBand("high_shelf", 6500.0, 1.5)], sr=sr),
        reverb_send=0.28, echo_send=0.08,
    ))
    mixer.add_track(MixTrack(
        "rhodes_ep", rhodes.render(), azimuth_deg=22.0, elevation_deg=8.0, distance=1.08, stereo_width_deg=52.0, gain_db=-5.5,
        eq=ParametricEQ([EQBand("hpf", 110.0), EQBand("peak", 900.0, 1.5, 1.3)], sr=sr),
        reverb_send=0.30, echo_send=0.16,
    ))
    mixer.add_track(MixTrack(
        "synth_strings", pad.render(), azimuth_deg=180.0, elevation_deg=14.0, distance=1.25, stereo_width_deg=78.0, gain_db=-9.0,
        eq=ParametricEQ([EQBand("hpf", 140.0), EQBand("lpf", 6500.0)], sr=sr),
        reverb_send=0.38,
    ))

    lead_sig = lead.render(seed_offset=40)
    t_lead = np.arange(len(lead_sig), dtype=np.float64) / sr
    mixer.add_track(MixTrack(
        "lead_solo_360", lead_sig, azimuth_deg=28.0 * np.sin(2.0 * np.pi * 0.11 * t_lead),
        elevation_deg=12.0, distance=0.88, gain_db=1.8,
        amp=AmpRig(AmpConfig("high_gain", drive=0.72, bass=0.52, mid=0.68, treble=0.62, presence=0.60, ts_boost=0.65, cab="4x12_v30", output_level=0.92), sr=sr),
        eq=ParametricEQ([EQBand("hpf", 110.0), EQBand("peak", 1450.0, 2.8, 1.2), EQBand("lpf", 6200.0)], sr=sr),
        reverb_send=0.30, echo_send=0.28,
    ))

    mix, stats = mixer.render_mix()
    save_wav(output_wav, mix, sr=sr, bit_depth=24)
    return mix, stats


if __name__ == "__main__":
    import time
    t0 = time.perf_counter()
    mix_out, stats_out = render_showcase_demo("hyperstudio_360_showcase.wav", sr=48000)
    print(f"Rendered {len(mix_out)/48000:.2f}s stereo 24-bit 48kHz mix in {time.perf_counter()-t0:.2f}s -> {stats_out}")
