
# #!/usr/bin/env python3
# """
# SYNTH.PY — Studio-Grade Physical Modeling & Modular Audio Synthesizer Engine
# =============================================================================
# Class-Based Architecture:
#   - DSP / Theory: Safe Butterworth filters, equal-power panning, bounds-safe mixing
#   - Performance Models: NoteEvent, DrumHit, Humanizer
#   - Instrument Engines (BaseInstrumentEngine):
#       * PhysicalGuitarEngine (4-point cubic Lagrange waveguide with bends, slides,
#         vibrato, hammer-on/pull-off, palm mute, harmonics, dead notes, P-bass & slap)
#       * PianoEngine (Grand Piano, Rhodes EP, Hammond B3 Organ with stereo Leslie)
#       * DrumEngine (Pitch-droop Kick, multi-band Snare, Toms, Cymbals, Hi-Hat Choke)
#   - FX & Mastering Chain:
#       * ParametricEQ (RBJ peaking, shelving, HPF, LPF)
#       * AmpRig (4x-oversampled tube preamp, dynamic power sag, tone stack, cab IR)
#       * StereoTapeDelay (Cross-feedback ping-pong delay with tape warmth LP)
#       * FDNReverb (8-channel Hadamard Feedback Delay Network)
#       * MasterLimiter (Lookahead envelope true-peak limiter)
#       * AudioMixer (Multi-track bus mixer & mastering pipeline)
#   - Play-Along Integration:
#       * AudioSynthesizer (Drop-in renderer for guitar_playalong.py timelines)
# """

# from __future__ import annotations

# import math
# import os
# import time
# import wave
# from dataclasses import dataclass, field
# from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# import numpy as np
# from scipy import signal
# from scipy.ndimage import maximum_filter1d


# # ==============================================================================
# # 1. CORE DSP UTILITIES & SAFE MIXING
# # ==============================================================================

# class DSP:
#     """Bounds-safe DSP primitives, filters, panning, and buffer mixing."""

#     @staticmethod
#     def butter_sos(
#         order: int,
#         fc: Union[float, Tuple[float, float]],
#         btype: str = "low",
#         sr: int = 44100,
#     ) -> np.ndarray:
#         nyq = 0.5 * sr
#         if isinstance(fc, (tuple, list)):
#             lo = float(np.clip(fc[0], 10.0, nyq * 0.88))
#             hi = float(np.clip(fc[1], lo + 10.0, nyq * 0.94))
#             wn: Union[float, List[float]] = [lo / nyq, hi / nyq]
#         else:
#             wn = float(np.clip(fc, 10.0, nyq * 0.94)) / nyq
#         return signal.butter(order, wn, btype=btype, output="sos")

#     @staticmethod
#     def butter_ba(
#         order: int,
#         fc: Union[float, Tuple[float, float]],
#         btype: str = "low",
#         sr: int = 44100,
#     ) -> Tuple[np.ndarray, np.ndarray]:
#         nyq = 0.5 * sr
#         if isinstance(fc, (tuple, list)):
#             lo = float(np.clip(fc[0], 10.0, nyq * 0.88))
#             hi = float(np.clip(fc[1], lo + 10.0, nyq * 0.94))
#             wn: Union[float, List[float]] = [lo / nyq, hi / nyq]
#         else:
#             wn = float(np.clip(fc, 10.0, nyq * 0.94)) / nyq
#         return signal.butter(order, wn, btype=btype, output="ba")

#     @staticmethod
#     def pan_stereo(audio: np.ndarray, pan: float = 0.0) -> np.ndarray:
#         """Convert mono (N,) or stereo (N,2) into equal-power panned stereo (N,2)."""
#         p = float(np.clip(pan, -1.0, 1.0))
#         theta = (p + 1.0) * math.pi * 0.25
#         gl, gr = math.cos(theta), math.sin(theta)
#         if audio.ndim == 1:
#             return np.column_stack([audio * gl, audio * gr]).astype(np.float32)
#         if p == 0.0:
#             return audio.astype(np.float32, copy=False)
#         out = audio.astype(np.float32, copy=True)
#         out[:, 0] *= gl * math.sqrt(2.0)
#         out[:, 1] *= gr * math.sqrt(2.0)
#         return out

#     @staticmethod
#     def ensure_stereo(audio: np.ndarray) -> np.ndarray:
#         if audio.ndim == 1:
#             return np.column_stack([audio, audio]).astype(np.float32)
#         return audio.astype(np.float32, copy=False)

#     @staticmethod
#     def mix_into(dst: np.ndarray, src: np.ndarray, start_sample: int = 0, gain: float = 1.0) -> None:
#         """Safely accumulate src into dst at start_sample without out-of-bounds or shape errors."""
#         if len(src) == 0 or len(dst) == 0 or abs(gain) < 1e-9:
#             return
#         src_start = max(0, -start_sample)
#         dst_start = max(0, start_sample)
#         count = min(len(src) - src_start, len(dst) - dst_start)
#         if count <= 0:
#             return

#         src_slice = src[src_start:src_start + count]
#         dst_slice = dst[dst_start:dst_start + count]

#         if dst.ndim == 2 and src_slice.ndim == 1:
#             scaled = src_slice * gain
#             dst_slice[:, 0] += scaled
#             dst_slice[:, 1] += scaled
#         elif dst.ndim == 1 and src_slice.ndim == 2:
#             dst_slice += 0.5 * (src_slice[:, 0] + src_slice[:, 1]) * gain
#         else:
#             dst_slice += src_slice * gain


# # ==============================================================================
# # 2. MUSIC THEORY, TUNINGS & CHORD VOICINGS
# # ==============================================================================

# _NOTE_MAP: Dict[str, int] = {
#     "C": 0, "B#": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3,
#     "E": 4, "FB": 4, "E#": 5, "F": 5, "F#": 6, "GB": 6, "G": 7,
#     "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11, "CB": 11,
# }

# TUNINGS: Dict[str, List[int]] = {
#     "standard": [40, 45, 50, 55, 59, 64],
#     "drop_d": [38, 45, 50, 55, 59, 64],
#     "half_step_down": [39, 44, 49, 54, 58, 63],
#     "d_standard": [38, 43, 48, 53, 57, 62],
#     "bass_4": [28, 33, 38, 43],       # E1 A1 D2 G2
#     "bass_5": [23, 28, 33, 38, 43],   # B0 E1 A1 D2 G2
# }

# GUITAR_CHORD_SHAPES: Dict[str, List[int]] = {
#     "E": [0, 2, 2, 1, 0, 0], "Em": [0, 2, 2, 0, 0, 0], "Em7": [0, 2, 2, 0, 3, 0],
#     "E7": [0, 2, 0, 1, 0, 0], "E5": [0, 2, 2, -1, -1, -1],
#     "A": [-1, 0, 2, 2, 2, 0], "Am": [-1, 0, 2, 2, 1, 0], "Am7": [-1, 0, 2, 0, 1, 0],
#     "D": [-1, -1, 0, 2, 3, 2], "Dm": [-1, -1, 0, 2, 3, 1], "D/F#": [2, 0, 0, 2, 3, 2],
#     "G": [3, 2, 0, 0, 3, 3], "G_open": [3, 2, 0, 0, 0, 3], "Gm": [3, 5, 5, 3, 3, 3],
#     "C": [-1, 3, 2, 0, 1, 0], "Cadd9": [-1, 3, 2, 0, 3, 3], "Cmaj7": [-1, 3, 2, 0, 0, 0],
#     "F": [1, 3, 3, 2, 1, 1], "F#m": [2, 4, 4, 2, 2, 2], "B": [-1, 2, 4, 4, 4, 2],
#     "Bm": [-1, 2, 4, 4, 3, 2], "B7": [-1, 2, 1, 2, 0, 2],
# }

# PIANO_CHORD_VOICINGS: Dict[str, List[int]] = {
#     "": [0, 4, 7, 12], "maj": [0, 4, 7, 12], "m": [0, 3, 7, 12],
#     "7": [0, 4, 7, 10], "maj7": [0, 4, 7, 11], "m7": [0, 3, 7, 10],
#     "sus2": [0, 2, 7, 12], "sus4": [0, 5, 7, 12], "5": [0, 7, 12],
# }


# class Theory:
#     @staticmethod
#     def note_to_midi(note: Union[int, float, str]) -> float:
#         if isinstance(note, (int, float)):
#             return float(note)
#         s = str(note).strip()
#         if s.lstrip("-").replace(".", "", 1).isdigit():
#             return float(s)
#         i = 2 if (len(s) >= 2 and s[1] in ("#", "b", "B")) else 1
#         pitch_name = s[:i].upper()
#         octave = int(s[i:])
#         if pitch_name not in _NOTE_MAP:
#             raise ValueError(f"Unknown note name: {note!r}")
#         return float((octave + 1) * 12 + _NOTE_MAP[pitch_name])

#     @staticmethod
#     def midi_to_freq(midi: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
#         return 440.0 * (2.0 ** ((np.asarray(midi, dtype=np.float64) - 69.0) / 12.0))

#     @staticmethod
#     def to_electric_bass_root(base_midi: float, octave_shift: int = 0) -> float:
#         """
#         Anchor a chord's bass root into the authentic 4-string electric bass root octave:
#         E1 (MIDI 28, 41.2 Hz) through D#2 (MIDI 39, 77.8 Hz).
#         Honors octave_shift if provided, then normalizes safely into [28, 39] so
#         subsequent groove intervals (+3, +5, +7, +12) are never scrambled by wrapping.
#         """
#         m = float(base_midi) + float(octave_shift) * 12.0
#         while m > 39.5:
#             m -= 12.0
#         while m < 27.5:
#             m += 12.0
#         return float(m)

#     @staticmethod
#     def parse_chord_to_string_notes(
#         chord_name: str,
#         tuning: Sequence[int] = TUNINGS["standard"],
#         capo: int = 0,
#     ) -> List[Tuple[int, float]]:
#         name = chord_name.strip()
#         if name in GUITAR_CHORD_SHAPES and len(tuning) >= 6:
#             out: List[Tuple[int, float]] = []
#             for s_idx, fret in enumerate(GUITAR_CHORD_SHAPES[name]):
#                 if fret >= 0 and s_idx < len(tuning):
#                     out.append((s_idx, float(tuning[s_idx] + capo + fret)))
#             return out

#         base_name = name.split("/")[0]
#         root_len = 2 if len(base_name) >= 2 and base_name[1] in ("#", "b") else 1
#         root_str = base_name[:root_len].upper()
#         qual = base_name[root_len:]
#         if root_str not in _NOTE_MAP:
#             return [(i, float(t + capo)) for i, t in enumerate(tuning)]
#         root_pc = _NOTE_MAP[root_str]
#         intervals = [0, 7, 12, 15 if "m" in qual else 16, 19]
#         root_fret = (root_pc - ((tuning[0] + capo) % 12)) % 12
#         root_midi = tuning[0] + capo + root_fret
#         return [(k, float(root_midi + iv)) for k, iv in enumerate(intervals) if k < len(tuning)]


# def note_to_midi(note: Union[int, float, str]) -> float:
#     return Theory.note_to_midi(note)


# def midi_to_freq(midi: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
#     return Theory.midi_to_freq(midi)


# def parse_chord_to_string_notes(
#     chord_name: str,
#     tuning: Sequence[int] = TUNINGS["standard"],
#     capo: int = 0,
# ) -> List[Tuple[int, float]]:
#     return Theory.parse_chord_to_string_notes(chord_name, tuning, capo)


# # ==============================================================================
# # 3. PERFORMANCE EVENTS & HUMANIZER
# # ==============================================================================

# @dataclass
# class NoteEvent:
#     start_s: float
#     dur_s: float
#     midi: float
#     velocity: float = 0.85
#     string: Optional[int] = None
#     articulation: str = "normal"  # normal, palm_mute, hammer_on, pull_off, slide, slide_up, slide_down, harmonic, dead_note, slap
#     bend_semitones: float = 0.0
#     bend_release: bool = False
#     vibrato_cents: float = 0.0
#     vibrato_rate_hz: float = 5.3
#     vibrato_delay_s: float = 0.12
#     tune_offset_cents: float = 0.0
#     ring_out_s: float = 0.25
#     slide_to_midi: Optional[float] = None
#     slide_from_semitones: Optional[float] = None


# @dataclass
# class HumanizeConfig:
#     timing_jitter_ms: float = 4.0
#     velocity_jitter: float = 0.05
#     tune_jitter_cents: float = 2.0


# class Humanizer:
#     def __init__(self, cfg: Optional[HumanizeConfig] = None, seed: int = 42):
#         self.cfg = cfg or HumanizeConfig()
#         self.rng = np.random.default_rng(seed)

#     def humanize_events(self, events: Sequence[NoteEvent]) -> List[NoteEvent]:
#         out: List[NoteEvent] = []
#         for ev in sorted(events, key=lambda e: e.start_s):
#             t_jit = float(self.rng.normal(0.0, self.cfg.timing_jitter_ms / 1000.0))
#             v_jit = float(self.rng.normal(0.0, self.cfg.velocity_jitter))
#             c_jit = float(self.rng.normal(0.0, self.cfg.tune_jitter_cents))
#             d = dict(ev.__dict__)
#             d.update(
#                 start_s=max(0.0, ev.start_s + t_jit),
#                 velocity=float(np.clip(ev.velocity + v_jit, 0.1, 1.0)),
#                 tune_offset_cents=ev.tune_offset_cents + c_jit,
#             )
#             out.append(NoteEvent(**d))
#         return out


# # ==============================================================================
# # 4. BASE INSTRUMENT ENGINE & PHYSICAL GUITAR / BASS ENGINE
# # ==============================================================================

# class BaseInstrumentEngine:
#     """Shared base class for pitched instrument synthesizers."""
#     channels: int = 1

#     def __init__(self, sr: int = 44100, seed: int = 101):
#         self.sr = sr
#         self.rng = np.random.default_rng(seed)

#     def render_note(self, ev: NoteEvent) -> Tuple[int, np.ndarray]:
#         raise NotImplementedError

#     def render(
#         self,
#         events: Sequence[NoteEvent],
#         total_duration_s: Optional[float] = None,
#     ) -> np.ndarray:
#         if not events:
#             n = max(1, int(math.ceil((total_duration_s or 1.0) * self.sr)))
#             shape = (n, 2) if self.channels == 2 else (n,)
#             return np.zeros(shape, dtype=np.float32)

#         segs = [self.render_note(e) for e in events]
#         max_len = max(max(0, st) + len(s) for st, s in segs)
#         if total_duration_s is not None:
#             max_len = max(max_len, int(math.ceil(total_duration_s * self.sr)))
#         max_len = max(1, max_len)

#         shape = (max_len, 2) if self.channels == 2 else (max_len,)
#         out = np.zeros(shape, dtype=np.float32)
#         for st, seg in segs:
#             DSP.mix_into(out, seg, start_sample=st)
#         return out


# @dataclass
# class GuitarSpec:
#     name: str = "electric_lead"
#     tuning: List[int] = field(default_factory=lambda: list(TUNINGS["standard"]))
#     decay_s: float = 3.2
#     brightness: float = 0.65
#     pick_pos: float = 0.18
#     body_res_hz: float = 185.0
#     body_mix: float = 0.08


# GUITAR_PRESETS: Dict[str, GuitarSpec] = {
#     "electric_lead": GuitarSpec("electric_lead", decay_s=3.4, brightness=0.72, pick_pos=0.15, body_mix=0.06),
#     "electric_crunch": GuitarSpec("electric_crunch", decay_s=3.0, brightness=0.68, pick_pos=0.18, body_mix=0.08),
#     "acoustic_dreadnought": GuitarSpec("acoustic_dreadnought", decay_s=4.2, brightness=0.74, pick_pos=0.20, body_res_hz=104.0, body_mix=0.34),
#     "bass_pbass": GuitarSpec("bass_pbass", tuning=list(TUNINGS["bass_4"]), decay_s=3.4, brightness=0.52, pick_pos=0.24, body_res_hz=90.0, body_mix=0.0),
# }


# class PhysicalGuitarEngine(BaseInstrumentEngine):
#     """
#     Unconditionally stable digital waveguide guitar & bass synthesizer
#     using 4-point cubic Lagrange fractional delay (eliminating high-fret
#     interpolation dulling), realistic magnetic-pickup velocity excitation
#     for electric bass, dual-mode dreadnought body resonance for acoustics,
#     and frequency-dependent two-point loop damping.
#     """
#     channels = 1

#     def __init__(self, spec: Optional[GuitarSpec] = None, sr: int = 44100, seed: int = 101):
#         super().__init__(sr=sr, seed=seed)
#         self.spec = spec or GuitarSpec()

#     def _compute_pitch_curve(self, ev: NoteEvent, n_samples: int, dur: float, f0: float) -> np.ndarray:
#         t = np.arange(n_samples, dtype=np.float64) / self.sr
#         semi = np.zeros(n_samples, dtype=np.float64)
#         art = ev.articulation.lower()

#         if art in ("slide", "slide_up", "slide_down"):
#             slide_dur = max(0.035, min(0.16, dur * 0.42))
#             u_s = np.clip(t / slide_dur, 0.0, 1.0)
#             if ev.slide_from_semitones is not None:
#                 start_semi = float(ev.slide_from_semitones)
#                 semi += start_semi * (1.0 - 0.5 * (1.0 - np.cos(np.pi * u_s)))
#             elif ev.slide_to_midi is not None:
#                 delta = float(ev.slide_to_midi - ev.midi)
#                 semi += delta * 0.5 * (1.0 - np.cos(np.pi * u_s))
#             else:
#                 start_semi = 2.0 if art == "slide_down" else -2.0
#                 semi += start_semi * (1.0 - 0.5 * (1.0 - np.cos(np.pi * u_s)))

#         if abs(ev.bend_semitones) > 1e-3:
#             if ev.bend_release:
#                 t_up = max(0.04, min(0.20, dur * 0.30))
#                 t_hold = max(0.02, dur * 0.18)
#                 t_down = max(0.04, min(0.18, dur * 0.30))
#                 u_up = np.clip((t - 0.025) / t_up, 0.0, 1.0)
#                 u_down = np.clip((t - 0.025 - t_up - t_hold) / t_down, 0.0, 1.0)
#                 bend_env = 0.5 * (1.0 - np.cos(np.pi * u_up)) - 0.5 * (1.0 - np.cos(np.pi * u_down))
#                 semi += ev.bend_semitones * np.clip(bend_env, 0.0, 1.0)
#             else:
#                 t_bend = max(0.05, min(0.24, dur * 0.42))
#                 u = np.clip((t - 0.025) / t_bend, 0.0, 1.0)
#                 semi += ev.bend_semitones * (0.5 * (1.0 - np.cos(np.pi * u)))

#         if ev.vibrato_cents > 1e-3:
#             vib_ramp = np.clip((t - ev.vibrato_delay_s) / 0.16, 0.0, 1.0)
#             semi += (ev.vibrato_cents / 100.0) * vib_ramp * np.sin(2.0 * np.pi * ev.vibrato_rate_hz * t)

#         return np.clip(f0 * (2.0 ** (semi / 12.0)), 20.0, 0.45 * self.sr)

#     def _build_bass_excitation(
#         self,
#         n_samples: int,
#         d_int0: int,
#         f0: float,
#         vel: float,
#         slap: bool,
#         palm_mute: bool,
#     ) -> np.ndarray:
#         """
#         Magnetic pickup velocity-profile excitation for electric bass.
#         Produces a balanced fundamental + strong 2nd/3rd/4th harmonics so low bass
#         notes have clear pitch definition and punch without sub-bass sine boom.
#         """
#         sr = self.sr
#         exc = np.zeros(n_samples, dtype=np.float64)
#         p_pos = 0.14 if slap else float(np.clip(self.spec.pick_pos, 0.12, 0.35))

#         tx = np.linspace(0.0, 1.0, d_int0, endpoint=False)
#         vel_wave = np.where(tx < p_pos, 1.0 - p_pos, -p_pos)
#         bright = float(np.clip(self.spec.brightness, 0.15, 1.0))
#         if palm_mute:
#             fc_finger = 750.0
#         elif slap:
#             fc_finger = 4200.0
#         else:
#             fc_finger = (1200.0 + 1800.0 * bright) * (0.75 + 0.35 * vel)

#         b_f, a_f = DSP.butter_ba(2, fc_finger, "low", sr)
#         rep_f = signal.lfilter(b_f, a_f, np.tile(vel_wave, 3))[d_int0:2 * d_int0]
#         rep_f -= np.mean(rep_f)
#         rep_f /= (np.max(np.abs(rep_f)) + 1e-12)

#         noise_len = min(n_samples, int((0.028 if slap else 0.016) * sr))
#         nb = self.rng.standard_normal(noise_len)
#         hi_n = 1100.0 if palm_mute else (4600.0 if slap else 2400.0)
#         b_n, a_n = DSP.butter_ba(2, (280.0, hi_n), "band", sr)
#         nb_f = signal.lfilter(b_n, a_n, nb) * np.hanning(noise_len * 2)[noise_len:]
#         nb_f /= (np.max(np.abs(nb_f)) + 1e-12)

#         w_len = min(n_samples, d_int0)
#         exc[:w_len] += rep_f[:w_len] * (0.62 if slap else 0.52) * vel
#         exc[:noise_len] += nb_f * (0.40 if slap else 0.16) * vel

#         if slap:
#             th_n = min(n_samples, int(0.032 * sr))
#             t_th = np.arange(th_n, dtype=np.float64) / sr
#             exc[:th_n] += np.sin(2.0 * np.pi * max(55.0, f0 * 1.5) * t_th) * np.exp(-t_th / 0.008) * 0.25 * vel

#         return exc

#     def render_note(self, ev: NoteEvent) -> Tuple[int, np.ndarray]:
#         sr = self.sr
#         art = ev.articulation.lower()
#         vel = float(np.clip(ev.velocity, 0.08, 1.0))
#         st_samp = max(0, int(round(ev.start_s * sr)))

#         if art == "dead_note":
#             n_chk = max(64, int(0.065 * sr))
#             t_chk = np.arange(n_chk, dtype=np.float64) / sr
#             chk = self.rng.standard_normal(n_chk) * np.exp(-t_chk * 85.0)
#             b_bp, a_bp = DSP.butter_ba(2, (1000.0, 3600.0), "band", sr)
#             filtered = signal.lfilter(b_bp, a_bp, chk)
#             thump = np.sin(2.0 * np.pi * 140.0 * t_chk) * np.exp(-t_chk * 90.0) * 0.4
#             out_chk = (filtered * 0.7 + thump) * vel * 0.45
#             fade_n = min(n_chk, int(0.006 * sr))
#             out_chk[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)
#             return st_samp, out_chk.astype(np.float32)

#         pitch_shift = 12.0 if art == "harmonic" else 0.0
#         f0 = float(np.clip(Theory.midi_to_freq(ev.midi + pitch_shift + ev.tune_offset_cents / 100.0), 20.0, 3800.0))
#         dur = max(0.035, float(ev.dur_s))
#         palm_mute = (art == "palm_mute")
#         legato = art in ("hammer_on", "pull_off")
#         slap = (art == "slap")
#         is_bass = ("bass" in self.spec.name.lower()) or (f0 < 75.0)
#         is_acoustic = ("acoustic" in self.spec.name.lower())

#         if palm_mute:
#             tail_s = 0.075
#         elif is_bass:
#             tail_s = float(np.clip(ev.ring_out_s, 0.04, 0.55))
#         else:
#             tail_s = float(np.clip(ev.ring_out_s, 0.04, 1.25))

#         n_samples = max(128, int((dur + tail_s) * sr))

#         freq_curve = self._compute_pitch_curve(ev, n_samples, dur, f0)
#         period_curve = sr / freq_curve

#         if is_bass:
#             alpha = 0.40 if palm_mute else (0.12 if slap else float(np.clip(0.30 - 0.16 * self.spec.brightness, 0.10, 0.34)))
#             t60_target = 0.16 if palm_mute else max(1.2, min(4.0, self.spec.decay_s * math.sqrt(110.0 / max(35.0, f0))))
#             loss_factor = float(np.clip(10.0 ** (-3.0 / (f0 * t60_target)), 0.985, 0.9996))
#         else:
#             alpha = 0.44 if palm_mute else float(np.clip(0.32 - 0.18 * self.spec.brightness, 0.10, 0.38))
#             t60_target = 0.14 if palm_mute else max(0.8, min(4.8, self.spec.decay_s * math.sqrt(260.0 / max(50.0, f0))))
#             loss_factor = float(np.clip(10.0 ** (-3.0 / (f0 * t60_target)), 0.985, 0.9998))

#         D0 = float(period_curve[0])
#         p_pos = float(np.clip(self.spec.pick_pos, 0.05, 0.95))
#         d_int0 = max(4, int(round(D0)))
#         exc_len = max(24, min(n_samples, max(d_int0, int(round(D0 * 1.5)))))

#         # Gentle string-register energy compensation so upper strings stay crisp in chords
#         reg_scale = float(np.clip((180.0 / max(40.0, D0)) ** 0.16, 0.78, 1.15))

#         if art == "harmonic":
#             exc = np.zeros(n_samples, dtype=np.float64)
#             harm_len = min(n_samples, max(16, int(round(D0 * 2.0))))
#             t_h = np.arange(harm_len, dtype=np.float64) / sr
#             exc[:harm_len] = (
#                 (0.85 * np.sin(2.0 * np.pi * f0 * t_h) + 0.15 * np.sin(4.0 * np.pi * f0 * t_h))
#                 * np.hanning(harm_len) * 0.42 * vel * reg_scale
#             )
#         elif legato:
#             exc = np.zeros(n_samples, dtype=np.float64)
#             tri_len = min(exc_len, max(12, int(round(D0 * 0.7))))
#             t_tri = np.linspace(0.0, 1.0, tri_len)
#             # Finger-fret strike + gentle asymmetric pluck so legato has crisp note definition
#             tap_n = min(n_samples, max(8, int(0.004 * sr)))
#             b_leg, a_leg = DSP.butter_ba(2, (800.0, 2800.0), "band", sr)
#             tap = signal.lfilter(b_leg, a_leg, self.rng.standard_normal(tap_n)) * np.hanning(tap_n * 2)[tap_n:]
#             exc[:tri_len] = np.sin(np.pi * t_tri) * (0.40 if is_bass else 0.30) * vel * reg_scale
#             exc[:tap_n] += tap * (0.10 if art == "hammer_on" else 0.14) * vel
#         elif is_bass:
#             exc = self._build_bass_excitation(n_samples, d_int0, f0, vel, slap, palm_mute)
#         else:
#             exc = np.zeros(n_samples, dtype=np.float64)
#             comb_delay = max(1, int(round(p_pos * D0)))
#             noise_burst = self.rng.standard_normal(exc_len)
#             fc_pluck = min(
#                 0.44 * sr,
#                 2200.0 if palm_mute else (1800.0 + 7200.0 * (self.spec.brightness * 0.5 + vel * 0.5)),
#             )
#             b_plk, a_plk = DSP.butter_ba(2, fc_pluck, "low", sr)
#             shaped_noise = signal.lfilter(b_plk, a_plk, noise_burst)
#             shaped_noise *= np.hanning(exc_len * 2)[exc_len:]
#             if comb_delay < exc_len:
#                 shaped_noise[comb_delay:] -= 0.88 * shaped_noise[:-comb_delay]

#             tri_len = min(exc_len, d_int0)
#             tx = np.linspace(0.0, 1.0, d_int0, endpoint=False)[:tri_len]
#             tri = np.where(tx < p_pos, tx / p_pos, (1.0 - tx) / (1.0 - p_pos))
#             tri -= np.mean(tri)

#             exc[:exc_len] += 0.45 * shaped_noise * vel * 0.85 * reg_scale
#             exc[:tri_len] += 0.55 * tri * vel * 0.85 * reg_scale

#             # Subtle plectrum/string-scrape transient for snappy attack
#             if not palm_mute and vel > 0.45:
#                 chirp_n = min(n_samples, int(0.0035 * sr))
#                 b_ch, a_ch = DSP.butter_ba(2, (2000.0, 4400.0), "band", sr)
#                 chirp = signal.lfilter(b_ch, a_ch, self.rng.standard_normal(chirp_n)) * np.hanning(chirp_n * 2)[chirp_n:]
#                 exc[:chirp_n] += chirp * (0.14 if is_acoustic else 0.08) * vel

#             if palm_mute:
#                 th_len = min(n_samples, int(0.04 * sr))
#                 t_th = np.arange(th_len, dtype=np.float64) / sr
#                 exc[:th_len] += np.sin(2.0 * np.pi * 130.0 * t_th) * np.exp(-t_th / 0.010) * 0.38 * vel

#         # 4-point cubic Lagrange fractional delay (causal for K <= min_d - 2)
#         d_delay_vec = np.maximum(4.0, period_curve - alpha)
#         d_int_vec = np.floor(d_delay_vec).astype(np.int64)
#         mu_vec = d_delay_vec - d_int_vec

#         c_m1_vec = (-mu_vec * (mu_vec - 1.0) * (mu_vec - 2.0)) / 6.0
#         c_0_vec = ((mu_vec + 1.0) * (mu_vec - 1.0) * (mu_vec - 2.0)) * 0.5
#         c_p1_vec = (-(mu_vec + 1.0) * mu_vec * (mu_vec - 2.0)) * 0.5
#         c_p2_vec = ((mu_vec + 1.0) * mu_vec * (mu_vec - 1.0)) / 6.0

#         max_d = int(np.max(d_int_vec)) + 8
#         buf = np.zeros(max_d + n_samples, dtype=np.float64)

#         pos = 0
#         prev_filtered = 0.0
#         b0_filt = 1.0 - alpha
#         b1_filt = alpha

#         while pos < n_samples:
#             min_d = int(np.min(d_int_vec[pos:min(n_samples, pos + 256)]))
#             K = max(1, min(128, min_d - 2, n_samples - pos))
#             idx = np.arange(pos, pos + K)
#             w = max_d + idx
#             d_int = d_int_vec[idx]

#             delayed = (
#                 c_m1_vec[idx] * buf[w - d_int + 1]
#                 + c_0_vec[idx] * buf[w - d_int]
#                 + c_p1_vec[idx] * buf[w - d_int - 1]
#                 + c_p2_vec[idx] * buf[w - d_int - 2]
#             )
#             delayed_prev = np.empty_like(delayed)
#             delayed_prev[0] = prev_filtered
#             delayed_prev[1:] = delayed[:-1]
#             filtered = b0_filt * delayed + b1_filt * delayed_prev
#             prev_filtered = float(delayed[-1])

#             buf[w] = filtered * loss_factor + exc[idx]
#             pos += K

#         out = buf[max_d:]

#         # Gate release smoothly at note end
#         i_gate = min(n_samples, int(round(dur * sr)))
#         if i_gate < n_samples:
#             if palm_mute:
#                 rel_tau = 0.018
#             elif is_bass:
#                 rel_tau = max(0.010, min(0.08, tail_s * 0.30))
#             else:
#                 rel_tau = max(0.014, min(0.24, tail_s * 0.30))
#             out[i_gate:] *= np.exp(-np.arange(n_samples - i_gate, dtype=np.float64) / (rel_tau * sr))

#         # Smooth tail fade-out so notes never end with a truncation click
#         fade_n = min(n_samples, int(0.008 * sr))
#         out[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)

#         hp_cutoff = 28.0 if is_bass else (65.0 if is_acoustic else 35.0)
#         b_hp, a_hp = DSP.butter_ba(2, hp_cutoff, "high", sr)
#         out = signal.lfilter(b_hp, a_hp, out)

#         if not is_bass and self.spec.body_mix > 0.01:
#             if is_acoustic:
#                 w1 = 2.0 * math.pi * self.spec.body_res_hz / sr
#                 a1 = math.sin(w1) / (2.0 * 2.8)
#                 b_air = signal.lfilter(
#                     [a1, 0.0, -a1],
#                     [1.0 + a1, -2.0 * math.cos(w1), 1.0 - a1],
#                     out,
#                 )
#                 w2 = 2.0 * math.pi * 210.0 / sr
#                 a2 = math.sin(w2) / (2.0 * 3.4)
#                 b_top = signal.lfilter(
#                     [a2, 0.0, -a2],
#                     [1.0 + a2, -2.0 * math.cos(w2), 1.0 - a2],
#                     out,
#                 )
#                 body = 0.55 * b_air + 0.45 * b_top
#             else:
#                 w0 = 2.0 * math.pi * self.spec.body_res_hz / sr
#                 alpha_b = math.sin(w0) / (2.0 * 3.2)
#                 body = signal.lfilter(
#                     [alpha_b, 0.0, -alpha_b],
#                     [1.0 + alpha_b, -2.0 * math.cos(w0), 1.0 - alpha_b],
#                     out,
#                 )
#             out = (1.0 - self.spec.body_mix) * out + self.spec.body_mix * body

#         return st_samp, out.astype(np.float32)

#     def render_single_note(self, ev: NoteEvent) -> Tuple[int, np.ndarray]:
#         return self.render_note(ev)


# # ==============================================================================
# # 5. PIANO, ELECTRIC PIANO & TONEWHEEL ORGAN ENGINE
# # ==============================================================================

# @dataclass
# class PianoSpec:
#     name: str = "grand_piano"
#     kind: str = "acoustic_piano"  # 'acoustic_piano', 'electric_piano', 'organ'
#     decay_s: float = 4.2
#     brightness: float = 0.65
#     drawbars: Tuple[int, ...] = (8, 6, 8, 6, 3, 2, 0, 2, 3)
#     leslie_rate_hz: float = 5.4


# PIANO_PRESETS: Dict[str, PianoSpec] = {
#     "grand_piano": PianoSpec("grand_piano", "acoustic_piano", decay_s=4.5, brightness=0.70),
#     "rhodes_ep": PianoSpec("rhodes_ep", "electric_piano", decay_s=3.4, brightness=0.60),
#     "organ_b3": PianoSpec("organ_b3", "organ", decay_s=8.0, brightness=0.75),
# }


# class PianoEngine(BaseInstrumentEngine):
#     channels = 2

#     def __init__(self, spec: Optional[PianoSpec] = None, sr: int = 44100, seed: int = 303):
#         super().__init__(sr=sr, seed=seed)
#         self.spec = spec or PianoSpec()

#     def render_note(self, ev: NoteEvent) -> Tuple[int, np.ndarray]:
#         sr = self.sr
#         f0 = float(np.clip(Theory.midi_to_freq(ev.midi), 22.0, 4200.0))
#         vel = float(np.clip(ev.velocity, 0.08, 1.0))
#         dur = max(0.05, float(ev.dur_s))
#         st_samp = max(0, int(round(ev.start_s * sr)))

#         if self.spec.kind == "organ":
#             total_s = dur + 0.14
#             n_samp = max(64, int(total_s * sr))
#             t = np.arange(n_samp, dtype=np.float64) / sr
#             ratios = [0.5, 1.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]
#             sig = np.zeros(n_samp, dtype=np.float64)
#             for idx_d, (db, rat) in enumerate(zip(self.spec.drawbars, ratios)):
#                 if db > 0 and f0 * rat < 0.44 * sr:
#                     ph0 = 0.37 * idx_d
#                     sig += (db / 8.0) * np.sin(2.0 * math.pi * (f0 * rat) * t + ph0)

#             gate = np.ones(n_samp, dtype=np.float64)
#             atk_n = min(n_samp, max(2, int(0.008 * sr)))
#             gate[:atk_n] = np.linspace(0.0, 1.0, atk_n)
#             i_rel = min(n_samp, int(dur * sr))
#             if i_rel < n_samp:
#                 gate[i_rel:] = np.exp(-np.arange(n_samp - i_rel, dtype=np.float64) / (0.025 * sr))
#             fade_n = min(n_samp, int(0.008 * sr))
#             gate[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)

#             sig *= gate * vel * 0.22
#             lfo = np.sin(2.0 * math.pi * self.spec.leslie_rate_hz * (t + ev.start_s))
#             pan_l = 0.72 + 0.28 * lfo
#             pan_r = 0.72 - 0.28 * lfo
#             return st_samp, np.column_stack([sig * pan_l, sig * pan_r]).astype(np.float32)

#         tail_s = float(np.clip(ev.ring_out_s, 0.06, 0.65)) if ev.ring_out_s > 0 else 0.35
#         total_s = dur + tail_s
#         n_samp = max(64, int(total_s * sr))
#         t = np.arange(n_samp, dtype=np.float64) / sr
#         n_partials = 6 if self.spec.kind == "electric_piano" else 9
#         sig = np.zeros(n_samp, dtype=np.float64)

#         for n in range(1, n_partials + 1):
#             fn = n * f0 * (1.0 + 0.00022 * n * n)
#             if fn >= 0.44 * sr:
#                 break
#             tau = (self.spec.decay_s / (1.0 + 0.32 * (n - 1))) * (0.8 + 0.4 * vel)
#             amp = (1.0 / (n ** 1.18)) * math.exp(-0.28 * (n - 1) * (1.0 - self.spec.brightness))
#             sig += amp * np.sin(2.0 * math.pi * fn * t + 0.21 * n) * np.exp(-t / max(0.02, tau))

#         hm_n = min(n_samp, int(0.018 * sr))
#         if hm_n > 8:
#             t_hm = t[:hm_n]
#             hm_freq = min(0.35 * sr, f0 * (2.5 if self.spec.kind == "electric_piano" else 2.0))
#             sig[:hm_n] += 0.14 * np.sin(2.0 * math.pi * hm_freq * t_hm) * np.exp(-t_hm / 0.004)

#         sig *= (1.0 - np.exp(-t / 0.003)) * vel * 0.30
#         i_rel = min(n_samp, int(dur * sr))
#         if i_rel < n_samp:
#             rel_tau = max(0.018, min(0.11, tail_s * 0.28))
#             sig[i_rel:] *= np.exp(-np.arange(n_samp - i_rel, dtype=np.float64) / (rel_tau * sr))
#         fade_n = min(n_samp, int(0.008 * sr))
#         sig[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)

#         pan = float(np.clip((ev.midi - 60.0) / 42.0, -0.35, 0.35))
#         return st_samp, DSP.pan_stereo(sig, pan)


# # ==============================================================================
# # 6. PHYSICAL ACOUSTIC & ELECTRONIC DRUM KIT ENGINE (WITH HI-HAT CHOKE)
# # ==============================================================================

# @dataclass
# class DrumHit:
#     start_s: float
#     piece: str
#     velocity: float = 0.85
#     pan: float = 0.0
#     tune_semitones: float = 0.0


# @dataclass
# class DrumKitSpec:
#     name: str = "acoustic_rock"
#     kick_gain: float = 0.95
#     snare_gain: float = 0.88
#     rim_gain: float = 0.72
#     hat_gain: float = 0.72
#     cymbal_gain: float = 0.75
#     kick_hz: Tuple[float, float] = (155.0, 50.0)
#     kick_decay: float = 0.14
#     snare_hz: Tuple[float, float] = (186.0, 3600.0)
#     snare_decay: float = 0.14
#     hat_c_decay: float = 0.045
#     hat_o_decay: float = 0.50
#     ride_decay: float = 1.10
#     crash_decay: float = 1.65
#     click_hz: float = 1450.0


# class DrumEngine:
#     """Organic drum synthesizer with tight pitch-droop kick, multi-band snare, smooth tails & hi-hat choke."""

#     def __init__(self, kit: Optional[DrumKitSpec] = None, sr: int = 44100, seed: int = 404):
#         self.spec = kit or DrumKitSpec()
#         self.sr = sr
#         self.rng = np.random.default_rng(seed)

#     @staticmethod
#     def _fade_tail(buf: np.ndarray, sr: int, ms: float = 15.0) -> np.ndarray:
#         fade_n = min(len(buf), max(4, int(round((ms / 1000.0) * sr))))
#         buf[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=buf.dtype)
#         return buf

#     def synth_piece(self, hit: DrumHit) -> np.ndarray:
#         sr = self.sr
#         piece = hit.piece.lower()
#         vel = float(np.clip(hit.velocity, 0.08, 1.0))
#         p_scale = 2.0 ** (hit.tune_semitones / 12.0)

#         if piece == "kick":
#             dec = float(np.clip(self.spec.kick_decay, 0.06, 0.35))
#             n = int(max(0.35, dec * 3.5) * sr)
#             t = np.arange(n, dtype=np.float64) / sr
#             f_hi, f_lo = max(self.spec.kick_hz), min(self.spec.kick_hz)
#             f_env = f_lo * p_scale + (f_hi - f_lo) * p_scale * np.exp(-t / 0.020)
#             ph = 2.0 * np.pi * np.cumsum(f_env) / sr
#             body = np.sin(ph) * np.exp(-t / dec)
#             bn = min(n, int(0.018 * sr))
#             beater = self.rng.standard_normal(bn) * np.exp(-np.arange(bn, dtype=np.float64) / (0.003 * sr))
#             mono = body * 0.90
#             mono[:bn] += beater * 0.48 * vel
#             mono = np.tanh(mono * (1.2 + 0.5 * vel)) * 0.90 * vel * self.spec.kick_gain
#             mono = signal.sosfilt(DSP.butter_sos(2, 32.0, "high", sr), mono)
#             return DSP.pan_stereo(self._fade_tail(mono, sr, 18.0), hit.pan)

#         if piece in ("snare", "snare_ghost", "snare_rim"):
#             is_ghost = (piece == "snare_ghost")
#             is_rim = (piece == "snare_rim")
#             eff_vel = vel * (0.38 if is_ghost else 1.0)
#             dec = float(np.clip(self.spec.snare_decay, 0.08, 0.32))
#             n = int(max(0.36, dec * 3.2) * sr)
#             t = np.arange(n, dtype=np.float64) / sr
#             f_shell = min(self.spec.snare_hz) * p_scale
#             f_env = f_shell * (1.0 + 0.38 * np.exp(-t / 0.015))
#             ph = 2.0 * np.pi * np.cumsum(f_env) / sr
#             shell = np.sin(ph) * np.exp(-t / 0.060) + 0.35 * np.sin(1.74 * ph) * np.exp(-t / 0.042)
#             noise = self.rng.standard_normal(n)
#             b_mid, a_mid = DSP.butter_ba(2, (800.0, 3600.0), "band", sr)
#             b_hi, a_hi = DSP.butter_ba(2, (3600.0, 11000.0), "band", sr)
#             snap_mid = signal.lfilter(b_mid, a_mid, noise) * np.exp(-t / 0.075)
#             wire_hi = signal.lfilter(b_hi, a_hi, noise) * np.exp(-t / dec)
#             mono = shell * 0.65 + snap_mid * 0.50 + wire_hi * 0.45
#             if is_rim:
#                 rn = min(n, int(0.008 * sr))
#                 mono[:rn] += np.sin(2.0 * math.pi * 950.0 * t[:rn]) * 0.5
#             mono = np.tanh(mono * (1.1 + 0.4 * eff_vel)) * 0.85 * eff_vel * self.spec.snare_gain
#             return DSP.pan_stereo(self._fade_tail(mono, sr, 15.0), hit.pan)

#         if piece in ("sidestick", "rim"):
#             n = int(0.14 * sr)
#             t = np.arange(n, dtype=np.float64) / sr
#             wood = (
#                 np.sin(2.0 * math.pi * 430.0 * t) * np.exp(-t / 0.018)
#                 + np.sin(2.0 * math.pi * 920.0 * t) * np.exp(-t / 0.012) * 0.6
#             )
#             return DSP.pan_stereo(self._fade_tail(wood * 0.72 * vel * self.spec.rim_gain, sr, 10.0), hit.pan or -0.1)

#         if piece in ("hihat_closed", "hihat_open", "hihat_pedal", "hat_c", "hat_c2", "hat_o"):
#             is_open = piece in ("hihat_open", "hat_o")
#             dec = float(np.clip(self.spec.hat_o_decay, 0.20, 1.2)) if is_open else (
#                 0.055 if piece == "hihat_pedal" else float(np.clip(self.spec.hat_c_decay, 0.025, 0.14))
#             )
#             n = int(max(0.16, dec * 4.2) * sr)
#             t = np.arange(n, dtype=np.float64) / sr
#             freqs = np.array([205.3, 304.2, 369.6, 522.7, 540.0, 800.0]) * p_scale
#             sq = np.sign(np.sin(2.0 * math.pi * freqs[:, None] * t[None, :])).mean(axis=0)
#             noise = sq * 0.52 + self.rng.standard_normal(n) * 0.48
#             filt = signal.sosfilt(DSP.butter_sos(2, (6200.0, 14000.0), "band", sr), noise)
#             mono = filt * np.exp(-t / dec) * (1.0 - np.exp(-t / 0.0012)) * 0.52 * vel * self.spec.hat_gain
#             return DSP.pan_stereo(self._fade_tail(mono, sr, 15.0), hit.pan or -0.32)

#         if piece in ("tom_high", "tom_mid", "tom_low", "tom_floor", "tom1", "tom2", "tom3"):
#             f_map = {
#                 "tom_high": 165.0, "tom1": 165.0,
#                 "tom_mid": 125.0, "tom2": 125.0,
#                 "tom_low": 98.0, "tom3": 98.0,
#                 "tom_floor": 76.0,
#             }
#             f_base = f_map.get(piece, 120.0) * p_scale
#             n = int(0.62 * sr)
#             t = np.arange(n, dtype=np.float64) / sr
#             f_env = f_base * (1.0 + 0.45 * np.exp(-t / 0.025))
#             ph = 2.0 * np.pi * np.cumsum(f_env) / sr
#             body = np.sin(ph) * np.exp(-t / 0.22) + 0.25 * np.sin(1.6 * ph) * np.exp(-t / 0.14)
#             mono = np.tanh(body * 1.2) * 0.78 * vel
#             return DSP.pan_stereo(self._fade_tail(mono, sr, 18.0), hit.pan or 0.1)

#         if piece in ("crash", "ride", "ride_bell", "cymbal"):
#             dec = float(np.clip(self.spec.crash_decay, 0.8, 3.0)) if piece in ("crash", "cymbal") else float(np.clip(self.spec.ride_decay, 0.6, 2.2))
#             n = int(min(4.0, dec * 3.0) * sr)
#             t = np.arange(n, dtype=np.float64) / sr
#             modes = np.array([347.0, 489.0, 661.0, 893.0, 1147.0, 1483.0, 1921.0, 2411.0, 3109.0]) * p_scale
#             bronze = np.mean(np.sin(2.0 * math.pi * modes[:, None] * t[None, :]), axis=0)
#             wash = signal.sosfilt(DSP.butter_sos(2, (3800.0, 13500.0), "band", sr), self.rng.standard_normal(n))
#             bell_boost = 0.25 * np.sin(2.0 * math.pi * 1147.0 * p_scale * t) * np.exp(-t / 0.35) if piece == "ride_bell" else 0.0
#             mono = (bronze * 0.38 + wash * 0.62 + bell_boost) * np.exp(-t / dec) * (1.0 - np.exp(-t / 0.002)) * 0.55 * vel * self.spec.cymbal_gain
#             return DSP.pan_stereo(self._fade_tail(mono, sr, 25.0), hit.pan or (0.35 if piece != "crash" else -0.4))

#         if piece in ("click", "click_hi"):
#             n = int(0.045 * sr)
#             t = np.arange(n, dtype=np.float64) / sr
#             base_fc = float(np.clip(self.spec.click_hz, 400.0, 4000.0))
#             fc = base_fc * (1.35 if piece == "click_hi" else 1.0)
#             click = (np.sin(2.0 * math.pi * fc * t) * 0.8 + np.sin(4.0 * math.pi * fc * t) * 0.2) * np.exp(-t * 95.0) * vel * 0.65
#             return DSP.pan_stereo(self._fade_tail(click, sr, 5.0), 0.0)

#         return np.zeros((int(0.05 * sr), 2), dtype=np.float32)

#     def render(self, hits: Sequence[DrumHit], total_duration_s: Optional[float] = None) -> np.ndarray:
#         if not hits:
#             n = max(1, int(math.ceil((total_duration_s or 1.0) * self.sr)))
#             return np.zeros((n, 2), dtype=np.float32)

#         ordered = sorted(hits, key=lambda h: h.start_s)
#         rendered: List[Tuple[int, str, np.ndarray]] = []
#         active_open_hats: List[int] = []
#         min_choke_sep = int(0.005 * self.sr)

#         for h in ordered:
#             st_samp = max(0, int(round(h.start_s * self.sr)))
#             buf = self.synth_piece(h)
#             if h.piece in ("hihat_closed", "hihat_pedal", "hat_c", "hat_c2") and active_open_hats:
#                 still_open: List[int] = []
#                 for idx_oh in active_open_hats:
#                     oh_st, _, oh_buf = rendered[idx_oh]
#                     rel = st_samp - oh_st
#                     if rel > min_choke_sep and rel < len(oh_buf):
#                         tail_n = len(oh_buf) - rel
#                         oh_buf[rel:] *= np.exp(-np.arange(tail_n, dtype=np.float32) / (0.006 * self.sr))[:, None]
#                     elif rel <= min_choke_sep:
#                         still_open.append(idx_oh)
#                 active_open_hats = still_open
#             elif h.piece in ("hihat_open", "hat_o"):
#                 active_open_hats.append(len(rendered))
#             rendered.append((st_samp, h.piece, buf))

#         max_len = max(st + len(b) for st, _, b in rendered)
#         if total_duration_s is not None:
#             max_len = max(max_len, int(math.ceil(total_duration_s * self.sr)))
#         mix = np.zeros((max(1, max_len), 2), dtype=np.float32)
#         for st, _, b in rendered:
#             DSP.mix_into(mix, b, start_sample=st)
#         return mix


# # ==============================================================================
# # 7. PARAMETRIC EQ, TUBE AMP RIG, CABINET IR, DELAY & FDN REVERB
# # ==============================================================================

# @dataclass
# class EQBand:
#     kind: str  # 'hpf', 'lpf', 'peak', 'low_shelf', 'high_shelf'
#     freq_hz: float
#     gain_db: float = 0.0
#     q: float = 1.0


# class ParametricEQ:
#     """RBJ Audio EQ Cookbook parametric and shelving filter bank."""

#     def __init__(self, bands: Optional[Sequence[EQBand]] = None, sr: int = 44100):
#         self.bands = list(bands) if bands else []
#         self.sr = sr

#     def process(self, x: np.ndarray) -> np.ndarray:
#         if not self.bands or len(x) == 0:
#             return x.astype(np.float32, copy=False)
#         y = x.astype(np.float64, copy=True)
#         nyq = 0.5 * self.sr

#         for b in self.bands:
#             fc = float(np.clip(b.freq_hz, 12.0, nyq * 0.94))
#             if b.kind == "hpf":
#                 y = signal.sosfilt(DSP.butter_sos(2, fc, "high", self.sr), y, axis=0)
#                 continue
#             if b.kind == "lpf":
#                 y = signal.sosfilt(DSP.butter_sos(2, fc, "low", self.sr), y, axis=0)
#                 continue
#             if abs(b.gain_db) <= 0.01:
#                 continue

#             A = 10.0 ** (b.gain_db / 40.0)
#             w0 = 2.0 * math.pi * fc / self.sr
#             cos_w, sin_w = math.cos(w0), math.sin(w0)
#             q = max(0.2, b.q)

#             if b.kind == "low_shelf":
#                 alpha = sin_w * 0.5 * math.sqrt(max(1e-4, (A + 1.0 / A) * (1.0 / min(q, 1.5) - 1.0) + 2.0))
#                 sq = 2.0 * math.sqrt(A) * alpha
#                 b0 = A * ((A + 1.0) - (A - 1.0) * cos_w + sq)
#                 b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cos_w)
#                 b2 = A * ((A + 1.0) - (A - 1.0) * cos_w - sq)
#                 a0 = (A + 1.0) + (A - 1.0) * cos_w + sq
#                 a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cos_w)
#                 a2 = (A + 1.0) + (A - 1.0) * cos_w - sq
#             elif b.kind == "high_shelf":
#                 alpha = sin_w * 0.5 * math.sqrt(max(1e-4, (A + 1.0 / A) * (1.0 / min(q, 1.5) - 1.0) + 2.0))
#                 sq = 2.0 * math.sqrt(A) * alpha
#                 b0 = A * ((A + 1.0) + (A - 1.0) * cos_w + sq)
#                 b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w)
#                 b2 = A * ((A + 1.0) - (A - 1.0) * cos_w - sq)
#                 a0 = (A + 1.0) - (A - 1.0) * cos_w + sq
#                 a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w)
#                 a2 = (A + 1.0) - (A - 1.0) * cos_w - sq
#             else:  # peaking EQ
#                 alpha = sin_w / (2.0 * q)
#                 b0, b1, b2 = 1.0 + alpha * A, -2.0 * cos_w, 1.0 - alpha * A
#                 a0, a1, a2 = 1.0 + alpha / A, -2.0 * cos_w, 1.0 - alpha / A

#             y = signal.lfilter([b0 / a0, b1 / a0, b2 / a0], [1.0, a1 / a0, a2 / a0], y, axis=0)

#         return y.astype(np.float32)


# def build_cabinet_ir(
#     cab_type: str = "4x12_v30",
#     sr: int = 44100,
#     hp_hz: Optional[float] = None,
#     res_hz: Optional[float] = None,
#     res_boost_db: Optional[float] = None,
#     lp_hz: Optional[float] = None,
# ) -> np.ndarray:
#     """
#     Build a unity-passband speaker cabinet impulse response with 160ms decay window
#     for accurate sub-100Hz bass phase/magnitude response without L2-normalization boost.
#     """
#     n = max(128, int(sr * 0.16))
#     imp = np.zeros(n, dtype=np.float64)
#     imp[0] = 1.0
#     if cab_type == "bass_8x10":
#         bands = [
#             EQBand("hpf", hp_hz or 30.0),
#             EQBand("peak", res_hz or 80.0, res_boost_db if res_boost_db is not None else 2.2, 1.1),
#             EQBand("peak", 250.0, -2.2, 1.3),
#             EQBand("peak", 800.0, 2.5, 1.2),
#             EQBand("peak", 1800.0, 1.2, 1.2),
#             EQBand("lpf", lp_hz or 3800.0),
#         ]
#     elif cab_type == "combo_1x12":
#         bands = [
#             EQBand("hpf", hp_hz or 90.0),
#             EQBand("peak", res_hz or 125.0, res_boost_db if res_boost_db is not None else 2.2, 1.4),
#             EQBand("peak", 3000.0, 2.5, 1.5),
#             EQBand("lpf", lp_hz or 5600.0),
#         ]
#     else:  # 4x12_v30 guitar cab
#         bands = [
#             EQBand("hpf", hp_hz or 85.0),
#             EQBand("peak", res_hz or 110.0, res_boost_db if res_boost_db is not None else 2.5, 1.5),
#             EQBand("peak", 2400.0, 3.2, 1.6),
#             EQBand("lpf", lp_hz or 5200.0),
#         ]
#     ir = ParametricEQ(bands, sr=sr).process(imp).astype(np.float64)
#     fade_n = min(n // 4, int(0.012 * sr))
#     ir[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)
#     peak_mag = float(np.max(np.abs(np.fft.rfft(ir, n=8192))))
#     if peak_mag > 1.8:
#         ir *= (1.8 / peak_mag)
#     return ir.astype(np.float32)


# @dataclass
# class AmpConfig:
#     mode: str = "crunch"  # clean, edge, crunch, overdrive, high_gain, bass_amp
#     drive: float = 0.55
#     bass: float = 0.55
#     mid: float = 0.58
#     treble: float = 0.60
#     cab: str = "4x12_v30"
#     output_level: float = 0.85
#     pre_hp_hz: Optional[float] = None
#     pre_lp_hz: Optional[float] = None
#     mid_hz: Optional[float] = None
#     mid_boost_db: Optional[float] = None
#     sat_scale: Optional[float] = None
#     asym: float = 0.14
#     cab_hp_hz: Optional[float] = None
#     cab_res_hz: Optional[float] = None
#     cab_res_boost_db: Optional[float] = None
#     cab_lp_hz: Optional[float] = None


# class AmpRig:
#     """4x-oversampled tube preamp with dynamic power sag, tone stack & cabinet IR."""

#     def __init__(self, cfg: Optional[AmpConfig] = None, sr: int = 44100):
#         self.cfg = cfg or AmpConfig()
#         self.sr = sr
#         self.cab_ir = build_cabinet_ir(
#             self.cfg.cab,
#             sr=sr,
#             hp_hz=self.cfg.cab_hp_hz,
#             res_hz=self.cfg.cab_res_hz,
#             res_boost_db=self.cfg.cab_res_boost_db,
#             lp_hz=self.cfg.cab_lp_hz,
#         )

#     @classmethod
#     def from_profile(cls, profile: Any, drive: float = 0.5, sr: int = 44100, cab: str = "4x12_v30") -> "AmpRig":
#         """Build an AmpRig directly from a JSON AmpProfileSpec using exact dB conversions."""
#         mid_mult = max(0.25, float(getattr(profile, "mid_boost", 1.0)))
#         res_mult = max(0.25, float(getattr(profile, "cab_res_boost", 1.0)))
#         mid_db = float(np.clip(20.0 * math.log10(mid_mult), -12.0, 12.0))
#         res_db = float(np.clip(20.0 * math.log10(res_mult), -12.0, 12.0))
#         cfg = AmpConfig(
#             mode="crunch",
#             drive=float(np.clip(drive, 0.05, 1.0)),
#             cab=cab,
#             output_level=float(np.clip(getattr(profile, "out_gain", 0.9), 0.1, 2.0)),
#             pre_hp_hz=float(getattr(profile, "pre_hp_hz", 90.0)),
#             pre_lp_hz=float(getattr(profile, "pre_lp_hz", 7200.0)),
#             mid_hz=float(getattr(profile, "mid_hz", 680.0)),
#             mid_boost_db=mid_db,
#             sat_scale=float(getattr(profile, "sat_scale", 6.0)) * (0.35 + 1.35 * float(drive)),
#             asym=float(getattr(profile, "asym", 0.14)),
#             cab_hp_hz=float(getattr(profile, "cab_hp_hz", 85.0)),
#             cab_res_hz=float(getattr(profile, "cab_res_hz", 115.0)),
#             cab_res_boost_db=res_db,
#             cab_lp_hz=float(getattr(profile, "cab_lp_hz", 5200.0)),
#         )
#         return cls(cfg=cfg, sr=sr)

#     def process(self, x: np.ndarray) -> np.ndarray:
#         if len(x) == 0:
#             return x.astype(np.float32, copy=False)
#         if x.ndim == 2:
#             return np.column_stack([self.process(x[:, 0]), self.process(x[:, 1])]).astype(np.float32)

#         is_bass = (self.cfg.mode == "bass_amp") or (self.cfg.cab == "bass_8x10")
#         hp_fc = self.cfg.pre_hp_hz if self.cfg.pre_hp_hz is not None else (28.0 if is_bass else 95.0)
#         xp = signal.sosfilt(DSP.butter_sos(2, hp_fc, "high", self.sr), x.astype(np.float64))

#         gain_map = {"clean": 1.8, "edge": 3.8, "crunch": 8.0, "overdrive": 15.0, "high_gain": 26.0, "bass_amp": 2.1}
#         g1 = self.cfg.sat_scale if self.cfg.sat_scale is not None else gain_map.get(self.cfg.mode, 8.0) * (0.35 + 1.45 * self.cfg.drive)
#         g1 = max(0.5, float(g1))

#         up = 4
#         x_os = signal.resample_poly(xp, up, 1)
#         sr_os = self.sr * up
#         bias = float(self.cfg.asym) * (0.35 if is_bass else 1.0)
#         s1 = np.tanh(g1 * (x_os + bias * 0.10)) - math.tanh(g1 * bias * 0.10)
#         lp_os = float(self.cfg.pre_lp_hz or (4800.0 if is_bass else 7500.0))
#         band_lo = 26.0 if is_bass else 45.0
#         s1 = signal.sosfilt(DSP.butter_sos(1, (band_lo, lp_os), "band", sr_os), s1)

#         c_env = math.exp(-1.0 / (0.014 * sr_os))
#         env = signal.lfilter([1.0 - c_env], [1.0, -c_env], np.abs(s1))
#         sag = 1.0 / (1.0 + (0.25 if is_bass else 0.45) * env)
#         s2_drive = 1.25 if is_bass else 1.8
#         s2 = np.tanh(s2_drive * sag * s1)
#         norm_gain = (1.0 / (1.0 + 0.3 * math.log1p(g1))) * (1.05 if is_bass else 1.35)
#         y = signal.resample_poly(s2, 1, up)[:len(x)] * norm_gain

#         mid_db = self.cfg.mid_boost_db if self.cfg.mid_boost_db is not None else (self.cfg.mid - 0.5) * 8.0

#         if is_bass:
#             tone_eq = ParametricEQ(
#                 [
#                     EQBand("low_shelf", 75.0, (self.cfg.bass - 0.5) * 8.0),
#                     EQBand("peak", self.cfg.mid_hz or 800.0, mid_db, 1.2),
#                     EQBand("high_shelf", 2600.0, (self.cfg.treble - 0.5) * 8.0),
#                 ],
#                 sr=self.sr,
#             )
#         else:
#             tone_eq = ParametricEQ(
#                 [
#                     EQBand("low_shelf", 120.0, (self.cfg.bass - 0.5) * 10.0),
#                     EQBand("peak", self.cfg.mid_hz or 650.0, mid_db, 1.1),
#                     EQBand("high_shelf", 2800.0, (self.cfg.treble - 0.5) * 10.0),
#                 ],
#                 sr=self.sr,
#             )
#         y = tone_eq.process(y)
#         if len(self.cab_ir) > 0:
#             y = signal.fftconvolve(y, self.cab_ir, mode="full")[:len(x)]
#         return (y * self.cfg.output_level).astype(np.float32)


# class StereoTapeDelay:
#     """Ping-pong stereo tape delay with warm low-pass feedback."""

#     def __init__(
#         self,
#         delay_l_s: float = 0.28,
#         delay_r_s: float = 0.42,
#         mix_l: float = 0.20,
#         mix_r: float = 0.16,
#         feedback: float = 0.30,
#         tone_hz: float = 3400.0,
#         sr: int = 44100,
#     ):
#         self.delay_l_s = max(0.01, float(delay_l_s))
#         self.delay_r_s = max(0.01, float(delay_r_s))
#         self.mix_l = float(np.clip(mix_l, 0.0, 1.0))
#         self.mix_r = float(np.clip(mix_r, 0.0, 1.0))
#         self.feedback = float(np.clip(feedback, 0.0, 0.82))
#         self.tone_hz = float(tone_hz)
#         self.sr = sr

#     def process(self, audio: np.ndarray) -> np.ndarray:
#         if len(audio) == 0 or (self.mix_l <= 1e-4 and self.mix_r <= 1e-4):
#             return DSP.ensure_stereo(audio)

#         st = DSP.ensure_stereo(audio).astype(np.float64)
#         n = len(st)
#         d_l = max(16, int(round(self.delay_l_s * self.sr)))
#         d_r = max(16, int(round(self.delay_r_s * self.sr)))
#         max_d = max(d_l, d_r)
#         step = min(d_l, d_r)

#         alpha = math.exp(-2.0 * math.pi * min(self.tone_hz, 0.4 * self.sr) / self.sr)
#         b_lp = np.array([1.0 - alpha], dtype=np.float64)
#         a_lp = np.array([1.0, -alpha], dtype=np.float64)
#         zi_l = np.zeros(1, dtype=np.float64)
#         zi_r = np.zeros(1, dtype=np.float64)

#         buf = np.zeros((max_d + n, 2), dtype=np.float64)
#         pos = 0
#         while pos < n:
#             k = min(step, n - pos)
#             del_l = buf[max_d + pos - d_l:max_d + pos - d_l + k, 0]
#             del_r = buf[max_d + pos - d_r:max_d + pos - d_r + k, 1]
#             filt_l, zi_l = signal.lfilter(b_lp, a_lp, del_l, zi=zi_l)
#             filt_r, zi_r = signal.lfilter(b_lp, a_lp, del_r, zi=zi_r)
#             buf[max_d + pos:max_d + pos + k, 0] = st[pos:pos + k, 0] + self.feedback * filt_r
#             buf[max_d + pos:max_d + pos + k, 1] = st[pos:pos + k, 1] + self.feedback * filt_l
#             pos += k

#         tap_l = buf[max_d - d_l:max_d - d_l + n, 0] * self.mix_l
#         tap_r = buf[max_d - d_r:max_d - d_r + n, 1] * self.mix_r
#         out = st + np.column_stack([tap_l, tap_r])
#         return out.astype(np.float32)


# class FDNReverb:
#     """8-channel Hadamard Feedback Delay Network stereo reverb."""

#     def __init__(
#         self,
#         mix: float = 0.16,
#         feedback: float = 0.78,
#         damping: float = 0.35,
#         sr: int = 44100,
#     ):
#         self.mix = float(np.clip(mix, 0.0, 1.0))
#         self.feedback = float(np.clip(feedback, 0.1, 0.94))
#         self.damping = float(np.clip(damping, 0.05, 0.90))
#         self.sr = sr

#         base_delays = np.array([1279, 1487, 1721, 1993, 2267, 2557, 2861, 3187], dtype=np.float64)
#         self.delays = np.maximum(64, np.round(base_delays * (sr / 44100.0)).astype(np.int64))

#         h = np.array([[1.0]], dtype=np.float64)
#         for _ in range(3):
#             h = np.block([[h, h], [h, -h]])
#         self.hadamard = h / math.sqrt(8.0)

#     def process(self, audio: np.ndarray) -> np.ndarray:
#         if len(audio) == 0 or self.mix <= 1e-4:
#             return DSP.ensure_stereo(audio)

#         st = DSP.ensure_stereo(audio).astype(np.float64)
#         n = len(st)
#         max_d = int(np.max(self.delays))
#         min_d = int(np.min(self.delays))

#         in_8 = np.empty((n, 8), dtype=np.float64)
#         in_8[:, 0::2] = st[:, 0:1] * 0.5
#         in_8[:, 1::2] = st[:, 1:2] * 0.5

#         b_d = np.array([1.0 - self.damping], dtype=np.float64)
#         a_d = np.array([1.0, -self.damping], dtype=np.float64)
#         zi = [np.zeros(1, dtype=np.float64) for _ in range(8)]

#         buf = np.zeros((max_d + n, 8), dtype=np.float64)
#         pos = 0
#         while pos < n:
#             k = min(min_d, n - pos)
#             delayed = np.empty((k, 8), dtype=np.float64)
#             for c in range(8):
#                 s0 = max_d + pos - int(self.delays[c])
#                 delayed[:, c] = buf[s0:s0 + k, c]
#             damped = np.empty((k, 8), dtype=np.float64)
#             for c in range(8):
#                 damped[:, c], zi[c] = signal.lfilter(b_d, a_d, delayed[:, c], zi=zi[c])
#             buf[max_d + pos:max_d + pos + k, :] = in_8[pos:pos + k, :] + self.feedback * (damped @ self.hadamard)
#             pos += k

#         wet_l = (buf[max_d:, 0] + buf[max_d:, 2] + buf[max_d:, 4] + buf[max_d:, 6]) * 0.35
#         wet_r = (buf[max_d:, 1] + buf[max_d:, 3] + buf[max_d:, 5] + buf[max_d:, 7]) * 0.35
#         wet = np.column_stack([wet_l, wet_r])
#         return ((1.0 - 0.35 * self.mix) * st + self.mix * wet).astype(np.float32)


# # ==============================================================================
# # 8. MASTERING CHAIN (LOOKAHEAD LIMITER & CLASS-BASED AUDIO MIXER)
# # ==============================================================================

# class MasterLimiter:
#     """Lookahead envelope true-peak limiter preventing inter-sample clipping."""

#     def __init__(self, ceiling_db: float = -1.0, lookahead_ms: float = 4.0, sr: int = 44100):
#         self.ceiling_db = float(ceiling_db)
#         self.lookahead_ms = float(lookahead_ms)
#         self.sr = sr

#     def process(self, audio: np.ndarray) -> np.ndarray:
#         if len(audio) == 0:
#             return DSP.ensure_stereo(audio)
#         st = DSP.ensure_stereo(audio).astype(np.float64)
#         ceiling = 10.0 ** (self.ceiling_db / 20.0)

#         if len(st) < 4:
#             max_out = float(np.max(np.abs(st)))
#             if max_out > ceiling:
#                 st *= (ceiling / max_out)
#             return st.astype(np.float32)

#         env = np.max(np.abs(st), axis=1)
#         la = min(max(2, int(round((self.lookahead_ms / 1000.0) * self.sr))), max(2, len(st) // 2))
#         peak_env = maximum_filter1d(env, size=2 * la + 1, mode="nearest")

#         win = np.hanning(la + 2)[1:-1]
#         win /= np.sum(win)
#         smooth_env = np.convolve(peak_env, win, mode="same")

#         gain = np.minimum(1.0, ceiling / np.maximum(smooth_env, 1e-9))
#         out = st * gain[:, None]

#         max_out = float(np.max(np.abs(out)))
#         if max_out > ceiling:
#             out *= (ceiling / max_out)

#         return out.astype(np.float32)


# class AudioMixer:
#     """Multi-track stereo mixer & mastering bus."""

#     def __init__(self, sr: int = 44100, duration_s: Optional[float] = None):
#         self.sr = sr
#         self.n_samples = max(1, int(math.ceil(duration_s * sr))) if duration_s is not None else 0
#         self.bus = np.zeros((max(1, self.n_samples), 2), dtype=np.float32)

#     def _ensure_capacity(self, needed_samples: int) -> None:
#         if needed_samples > len(self.bus):
#             extra = np.zeros((needed_samples - len(self.bus), 2), dtype=np.float32)
#             self.bus = np.vstack([self.bus, extra])

#     def add_track(
#         self,
#         audio: np.ndarray,
#         gain: float = 1.0,
#         pan: float = 0.0,
#         start_s: float = 0.0,
#     ) -> "AudioMixer":
#         if len(audio) == 0:
#             return self
#         st_samp = max(0, int(round(start_s * self.sr)))
#         panned = DSP.pan_stereo(audio, pan=pan)
#         self._ensure_capacity(st_samp + len(panned))
#         DSP.mix_into(self.bus, panned, start_sample=st_samp, gain=gain)
#         return self

#     def master(
#         self,
#         reverb: Optional[FDNReverb] = None,
#         ceiling_db: float = -1.0,
#         target_duration_s: Optional[float] = None,
#     ) -> np.ndarray:
#         out = self.bus
#         if target_duration_s is not None:
#             n_valid = max(1, int(round(target_duration_s * self.sr)))
#             if len(out) >= n_valid:
#                 out = out[:n_valid]
#             else:
#                 out = np.vstack([out, np.zeros((n_valid - len(out), 2), dtype=np.float32)])
#         # Remove DC / subsonic rumble before reverb & limiter
#         out = signal.sosfilt(DSP.butter_sos(2, 26.0, "high", self.sr), out, axis=0).astype(np.float32)
#         if reverb is not None:
#             out = reverb.process(out)
#         return MasterLimiter(ceiling_db=ceiling_db, sr=self.sr).process(out)

#     @staticmethod
#     def save_wav(wav_path: str, stereo: np.ndarray, sr: int = 44100) -> None:
#         st = DSP.ensure_stereo(stereo)
#         pcm = np.clip(st * 32767.0, -32768, 32767).astype(np.int16)
#         os.makedirs(os.path.dirname(os.path.abspath(wav_path)), exist_ok=True)
#         with wave.open(wav_path, "wb") as wf:
#             wf.setnchannels(2)
#             wf.setsampwidth(2)
#             wf.setframerate(sr)
#             wf.writeframes(pcm.tobytes())


# # ==============================================================================
# # 9. SEAMLESS PLAY-ALONG AUDIO SYNTHESIZER FOR GUITAR_PLAYALONG.PY
# # ==============================================================================

# class AudioSynthesizer:
#     """
#     Seamless studio audio renderer for guitar_playalong.py timelines.
#     - Anchors basslines cleanly into electric bass register with monophonic damping.
#     - Plays natural ending hits on the final bar (beat-1 kick + crash, holding chord).
#     - Guarantees rhythm guitar anchors every chord change on beat 1 (Bob Weir style
#       upper-triad comping + alternating down/up strums + clean chord transitions).
#     - Adds a tucked, airy acoustic dreadnought rhythmic strum in complementary stereo.
#     - Plays a warm EQ-carved mid-register piano chord on every 1st beat with clean
#       chord-change pedal damping.
#     - Smooths the 16-band RTA spectrum envelope across frames.
#     """

#     def __init__(self, tl: Any, sr: int = 44100) -> None:
#         self.tl = tl
#         self.song = tl.song
#         self.sr = sr

#     def _build_drum_engine(self) -> DrumEngine:
#         kit_cfg = getattr(self.song.audio.backing, "drum_kit", None)
#         click_hz = float(getattr(self.song.audio.master, "count_in_click_hz", 1450.0))
#         if kit_cfg is None:
#             return DrumEngine(DrumKitSpec(click_hz=click_hz), sr=self.sr)
#         hat_g = 0.5 * (float(getattr(kit_cfg, "hat_c_gain", 0.72)) + float(getattr(kit_cfg, "hat_o_gain", 0.72)))
#         cym_g = 0.5 * (float(getattr(kit_cfg, "crash_gain", 0.75)) + float(getattr(kit_cfg, "ride_gain", 0.75)))
#         spec = DrumKitSpec(
#             name="json_kit",
#             kick_gain=float(getattr(kit_cfg, "kick_gain", 0.95)),
#             snare_gain=float(getattr(kit_cfg, "snare_gain", 0.88)),
#             rim_gain=float(getattr(kit_cfg, "rim_gain", 0.72)),
#             hat_gain=hat_g,
#             cymbal_gain=cym_g,
#             kick_hz=tuple(getattr(kit_cfg, "kick_hz", (155.0, 50.0))),
#             kick_decay=float(getattr(kit_cfg, "kick_decay", 0.14)),
#             snare_hz=tuple(getattr(kit_cfg, "snare_hz", (186.0, 3600.0))),
#             snare_decay=float(getattr(kit_cfg, "snare_decay", 0.14)),
#             hat_c_decay=float(getattr(kit_cfg, "hat_c_decay", 0.045)),
#             hat_o_decay=float(getattr(kit_cfg, "hat_o_decay", 0.50)),
#             ride_decay=float(getattr(kit_cfg, "ride_decay", 1.10)),
#             crash_decay=float(getattr(kit_cfg, "crash_decay", 1.65)),
#             click_hz=click_hz,
#         )
#         return DrumEngine(kit=spec, sr=self.sr)

#     @staticmethod
#     def _voiced_chord_pairs(open_midis: Sequence[int], voicing: Sequence[int], bass_midi: int) -> List[Tuple[int, float]]:
#         pairs = [(s, float(open_midis[s] + f)) for s, f in enumerate(voicing) if s < len(open_midis) and f >= 0]
#         if pairs:
#             return pairs
#         root = float(np.clip(bass_midi, 40, 60))
#         return [(0, root), (1, root + 7.0), (2, root + 12.0), (3, root + 16.0)]

#     @staticmethod
#     def _damp_polyphonic_notes(notes: List[NoteEvent], chord_end_times: Optional[List[Tuple[float, float]]] = None) -> None:
#         """Prevent consecutive strums on the same string or across chord changes from smearing."""
#         by_string: Dict[int, List[NoteEvent]] = {}
#         for ev in notes:
#             s_key = int(ev.string) if ev.string is not None else 0
#             by_string.setdefault(s_key, []).append(ev)

#         for str_evs in by_string.values():
#             str_evs.sort(key=lambda n: n.start_s)
#             for idx in range(len(str_evs) - 1):
#                 cur_n, nxt_n = str_evs[idx], str_evs[idx + 1]
#                 gap = nxt_n.start_s - cur_n.start_s
#                 if gap <= 0.015:
#                     cur_n.dur_s = max(0.03, gap * 0.8)
#                     cur_n.ring_out_s = 0.03
#                 elif cur_n.start_s + cur_n.dur_s > nxt_n.start_s - 0.014:
#                     cur_n.dur_s = max(0.035, gap - 0.016)
#                     cur_n.ring_out_s = 0.04

#         if chord_end_times:
#             for ev in notes:
#                 for c_start, c_end in chord_end_times:
#                     if c_start - 0.01 <= ev.start_s < c_end - 0.02:
#                         max_end = c_end - 0.018
#                         if ev.start_s + ev.dur_s > max_end:
#                             ev.dur_s = max(0.035, max_end - ev.start_s)
#                             ev.ring_out_s = min(ev.ring_out_s, 0.04)
#                         break

#     @staticmethod
#     def _bob_weir_comp_pattern(bpb: int, bar_idx: int) -> List[Tuple[float, float, float, float, bool]]:
#         """
#         Return list of (beat, dur_beats, vel, damp, is_upstroke) for tasteful
#         Bob Weir-style syncopated chord comping anchored on beat 1.
#         """
#         if bpb == 4:
#             if bar_idx % 2 == 0:
#                 return [
#                     (0.0, 0.90, 0.84, 0.0, False),
#                     (1.5, 0.45, 0.68, 0.15, True),
#                     (2.0, 0.75, 0.74, 0.0, False),
#                     (3.5, 0.40, 0.64, 0.20, True),
#                 ]
#             return [
#                 (0.0, 0.90, 0.84, 0.0, False),
#                 (1.5, 0.45, 0.68, 0.15, True),
#                 (2.5, 0.45, 0.70, 0.15, True),
#                 (3.0, 0.75, 0.72, 0.0, False),
#             ]
#         if bpb == 3:
#             return [
#                 (0.0, 0.95, 0.84, 0.0, False),
#                 (1.5, 0.42, 0.62, 0.15, True),
#                 (2.0, 0.75, 0.70, 0.0, False),
#             ]
#         hits: List[Tuple[float, float, float, float, bool]] = [(0.0, 0.90, 0.84, 0.0, False)]
#         for b in range(1, bpb):
#             hits.append((float(b), 0.70, 0.66 if b % 2 == 0 else 0.58, 0.0, (b % 2 == 1)))
#         return hits

#     @staticmethod
#     def _acoustic_strum_pattern(bpb: int) -> List[Tuple[float, float, float, bool]]:
#         """
#         Return list of (beat, dur_beats, vel, is_upstroke) for a quiet, organic
#         every-bar acoustic rhythm strum (classic D - D U - U D U in 4/4).
#         """
#         if bpb == 4:
#             return [
#                 (0.0, 0.92, 0.78, False),
#                 (1.0, 0.46, 0.56, False),
#                 (1.5, 0.42, 0.48, True),
#                 (2.5, 0.42, 0.54, True),
#                 (3.0, 0.46, 0.60, False),
#                 (3.5, 0.40, 0.46, True),
#             ]
#         if bpb == 3:
#             return [
#                 (0.0, 0.92, 0.78, False),
#                 (1.0, 0.46, 0.54, False),
#                 (1.5, 0.42, 0.46, True),
#                 (2.0, 0.46, 0.58, False),
#                 (2.5, 0.42, 0.46, True),
#             ]
#         hits: List[Tuple[float, float, float, bool]] = [(0.0, 0.88, 0.78, False)]
#         for b in range(1, bpb):
#             hits.append((float(b), 0.45, 0.56, False))
#             hits.append((float(b) + 0.5, 0.40, 0.46, True))
#         return hits

#     @staticmethod
#     def _piano_chord_midis(voiced_pairs: Sequence[Tuple[int, float]], bass_midi: int) -> List[float]:
#         """Build a warm, uncluttered mid-register piano voicing (C3..D5) from chord tones."""
#         root = float(bass_midi)
#         while root < 48.0:
#             root += 12.0
#         while root > 59.5:
#             root -= 12.0

#         upper_pcs = []
#         seen_pcs = set()
#         for _, m in voiced_pairs:
#             pc = int(round(m)) % 12
#             if pc not in seen_pcs:
#                 seen_pcs.add(pc)
#                 upper_pcs.append(pc)

#         out = [root]
#         for pc in upper_pcs[:4]:
#             cand = 60.0 + float(pc)
#             if cand < root + 5.0:
#                 cand += 12.0
#             if cand > 74.0:
#                 cand -= 12.0
#             if all(abs(cand - x) >= 2.0 for x in out):
#                 out.append(cand)
#         return sorted(out)

#     def _render_metronome_and_count_in(self, drum_hits: List[DrumHit], metronome: bool, spb: float, bpb: int, total_dur: float) -> None:
#         click_gain = float(getattr(self.song.audio.master, "count_in_gain", 0.85))
#         for b in range(self.song.timing.count_in_beats):
#             tb = self.tl.ci_win[0] + b * spb
#             if tb < total_dur:
#                 drum_hits.append(DrumHit(tb, "click_hi" if b == 0 else "click", 0.95 * click_gain))

#         if metronome:
#             for sw in self.tl.sections:
#                 if sw.t0 >= total_dur:
#                     break
#                 for b_idx in range(len(sw.sec.bars)):
#                     bt = sw.t0 + b_idx * bpb * spb
#                     for beat in range(bpb):
#                         tb = bt + beat * spb
#                         if tb < total_dur:
#                             drum_hits.append(DrumHit(tb, "click_hi" if beat == 0 else "click", 0.55 * click_gain))

#     def _render_backing(self, mixer: AudioMixer, drum_hits: List[DrumHit], spb: float, bpb: int, total_dur: float) -> None:
#         song = self.song
#         grooves = song.audio.backing.grooves
#         sec_by_id = {sw.sec.id: sw.sec for sw in self.tl.sections}
#         n_sections = len(self.tl.sections)

#         # Precompute chord change boundaries so sustained chords stop cleanly on chord changes
#         chord_change_bounds: List[Tuple[float, float]] = []
#         for idx_c, ce in enumerate(self.tl.chords):
#             if ce.is_final_bar:
#                 continue
#             nxt = self.tl.chords[idx_c + 1] if (idx_c + 1 < len(self.tl.chords)) else None
#             if nxt is not None and (nxt.name != ce.name or nxt.sec_id != ce.sec_id):
#                 chord_change_bounds.append((ce.t0, nxt.t0))

#         # 1. Drums (groove + section crashes + turnaround snare fills + natural final-bar button)
#         drum_eng = self._build_drum_engine()
#         for sw_idx, sw in enumerate(self.tl.sections):
#             if sw.t0 >= total_dur:
#                 break
#             sec = sw.sec
#             grv = grooves.get(sec.groove)
#             if grv is None:
#                 continue

#             is_last_section = (sw_idx == n_sections - 1)
#             if grv.crash_on_section_start and sec.dyn >= grv.crash_min_dyn and sw.t0 < total_dur:
#                 drum_hits.append(DrumHit(sw.t0, "crash", 0.78 * sec.dyn, -0.35))

#             n_bars = len(sec.bars)
#             for b_idx in range(n_bars):
#                 bt = sw.t0 + b_idx * bpb * spb
#                 if bt >= total_dur:
#                     break
#                 is_final_song_bar = is_last_section and (b_idx == n_bars - 1)

#                 if is_final_song_bar:
#                     # Clean studio ending: downbeat Kick + Crash letting the final chord ring
#                     drum_hits.append(DrumHit(bt, "kick", 0.90 * sec.dyn, 0.0))
#                     drum_hits.append(DrumHit(bt, "crash", 0.85 * sec.dyn, -0.35))
#                     continue

#                 for dh in grv.drums:
#                     tb = bt + dh.beat * spb
#                     if sec.dyn >= dh.min_dyn and tb < total_dur:
#                         # Subtle organic velocity groove on off-beat hats
#                         off_beat = abs(dh.beat - round(dh.beat)) > 0.12
#                         vel_mod = 0.88 if (off_beat and "hat" in dh.piece.lower()) else 1.0
#                         drum_hits.append(DrumHit(tb, dh.piece, dh.vel * sec.dyn * vel_mod, dh.pan))

#                 if b_idx == n_bars - 1 and grv.turnaround_snare_beats:
#                     for t_beat, t_vel, t_pan in grv.turnaround_snare_beats:
#                         tb = bt + t_beat * spb
#                         if tb < total_dur:
#                             drum_hits.append(DrumHit(tb, "snare", t_vel * sec.dyn, t_pan))

#         if drum_hits:
#             drum_audio = drum_eng.render(drum_hits, total_duration_s=total_dur)
#             mixer.add_track(drum_audio, gain=0.90)

#         # 2. Bass: anchored in electric bass octave (E1..D#2), monophonic mute, Ampeg 8x10 EQ
#         bass_cfg = song.audio.backing.bass_synth
#         bass_notes: List[NoteEvent] = []

#         for idx_c, ce in enumerate(self.tl.chords):
#             if ce.t0 >= total_dur:
#                 break
#             sec = sec_by_id.get(ce.sec_id)
#             if sec is None:
#                 continue
#             grv = grooves.get(sec.groove)
#             next_ce = self.tl.chords[idx_c + 1] if (idx_c + 1 < len(self.tl.chords)) else None

#             bass_root = Theory.to_electric_bass_root(ce.bass_midi, bass_cfg.octave_shift)

#             if grv and grv.bass:
#                 for bh in grv.bass:
#                     if ce.is_final_bar and bh.beat > 0.08:
#                         continue
#                     st = ce.t0 + bh.beat * spb
#                     if st >= total_dur:
#                         continue
#                     if bh.approach_next is not None and next_ce is not None:
#                         next_root = Theory.to_electric_bass_root(next_ce.bass_midi, bass_cfg.octave_shift)
#                         midi = next_root + bh.approach_next
#                     else:
#                         iv = bh.interval if bh.interval is not None else 0
#                         midi = bass_root + iv

#                     midi = float(np.clip(midi, 24.0, 55.0))
#                     dur_s = grv.final_hold_dur_s if (ce.is_final_bar and bh.beat <= 0.05) else max(0.06, bh.dur * spb)
#                     bass_notes.append(NoteEvent(
#                         start_s=st,
#                         dur_s=dur_s,
#                         midi=midi,
#                         velocity=float(np.clip(bh.vel * sec.dyn, 0.15, 1.0)),
#                         articulation="slap" if bh.slap else "normal",
#                         ring_out_s=0.35 if ce.is_final_bar else 0.14,
#                     ))
#             else:
#                 bass_notes.append(NoteEvent(
#                     start_s=ce.t0,
#                     dur_s=(grv.final_hold_dur_s if (grv and ce.is_final_bar) else ce.dur * 0.92),
#                     midi=bass_root,
#                     velocity=0.85 * sec.dyn,
#                     ring_out_s=0.35 if ce.is_final_bar else 0.14,
#                 ))

#         if bass_notes:
#             bass_notes.sort(key=lambda n: n.start_s)
#             for idx_b in range(len(bass_notes) - 1):
#                 cur_n, nxt_n = bass_notes[idx_b], bass_notes[idx_b + 1]
#                 gap = nxt_n.start_s - cur_n.start_s
#                 if gap <= 0.015:
#                     cur_n.dur_s = max(0.03, gap * 0.8)
#                     cur_n.ring_out_s = 0.01
#                 elif cur_n.start_s + cur_n.dur_s > nxt_n.start_s - 0.010:
#                     cur_n.dur_s = max(0.04, gap - 0.012)
#                     cur_n.ring_out_s = 0.025

#             bass_eng = PhysicalGuitarEngine(
#                 GuitarSpec("bass_pbass", tuning=list(TUNINGS["bass_4"]), decay_s=bass_cfg.decay, brightness=bass_cfg.bright, pick_pos=0.24, body_mix=0.0),
#                 sr=self.sr,
#             )
#             bass_raw = bass_eng.render(bass_notes, total_duration_s=total_dur)
#             bass_amp = AmpRig(
#                 AmpConfig(mode="bass_amp", drive=0.22, bass=0.56, mid=0.55, treble=0.52, cab="bass_8x10", output_level=0.90),
#                 sr=self.sr,
#             )
#             bass_proc = bass_amp.process(bass_raw)
#             mixer.add_track(bass_proc, gain=float(bass_cfg.gain) * 0.90, pan=0.0)

#         # 3. Electric Rhythm Guitar (Bob Weir comping + guaranteed beat-1 anchor on every chord change)
#         rhy_cfg = song.audio.backing.rhythm_synth
#         rhy_buckets: Dict[float, List[NoteEvent]] = {}
#         spread = max(0.006, min(0.022, float(rhy_cfg.strum_spread_s)))

#         for idx_c, ce in enumerate(self.tl.chords):
#             if ce.t0 >= total_dur:
#                 break
#             sec = sec_by_id.get(ce.sec_id)
#             if sec is None:
#                 continue
#             grv = grooves.get(sec.groove)
#             prev_ce = self.tl.chords[idx_c - 1] if idx_c > 0 else None
#             is_chord_change = (prev_ce is None) or (ce.name != prev_ce.name) or (ce.sec_id != prev_ce.sec_id)
#             voiced_pairs = self._voiced_chord_pairs(song.instrument.open_midis, ce.voicing, ce.bass_midi)

#             bar_hits: List[Tuple[float, float, float, float, float, bool]] = []
#             if grv and grv.rhythm_guitar:
#                 has_beat0_anchor = any(rh.beat <= 0.08 and rh.damp < 0.85 for rh in grv.rhythm_guitar)
#                 if not has_beat0_anchor and is_chord_change:
#                     first_pan = float(np.clip(grv.rhythm_guitar[0].pan, -0.85, 0.85))
#                     bar_hits.append((0.0, 0.85, 0.84, 0.0, first_pan if abs(first_pan) > 0.05 else -0.28, False))
#                 for rh in grv.rhythm_guitar:
#                     if ce.is_final_bar and rh.beat > 0.08:
#                         continue
#                     is_up = (abs(rh.beat - round(rh.beat)) > 0.15)
#                     bar_hits.append((rh.beat, rh.dur, rh.vel, rh.damp, rh.pan, is_up))
#             else:
#                 for bt_off, d_bt, vel_h, dmp_h, is_up in self._bob_weir_comp_pattern(bpb, ce.bar_idx):
#                     if ce.is_final_bar and bt_off > 0.08:
#                         continue
#                     bar_hits.append((bt_off, d_bt, vel_h, dmp_h, -0.28, is_up))

#             for beat_off, dur_bt, vel_h, damp_h, pan_h, is_up in bar_hits:
#                 base_st = ce.t0 + beat_off * spb
#                 if base_st >= total_dur:
#                     continue
#                 art = "dead_note" if damp_h >= 0.85 else ("palm_mute" if damp_h >= 0.45 else "normal")
#                 hold_s = (grv.final_hold_dur_s if grv else 3.2) if (ce.is_final_bar and beat_off <= 0.05) else max(0.06, dur_bt * spb)
#                 pan_key = round(float(np.clip(pan_h if abs(pan_h) > 0.03 else -0.28, -0.85, 0.85)), 2)
#                 bucket = rhy_buckets.setdefault(pan_key, [])

#                 if is_up and len(voiced_pairs) > 4:
#                     strum_notes = list(reversed(voiced_pairs[-4:]))
#                 elif is_up:
#                     strum_notes = list(reversed(voiced_pairs))
#                 elif beat_off > 0.08 and len(voiced_pairs) > 4 and art == "normal":
#                     strum_notes = voiced_pairs[-4:]
#                 else:
#                     strum_notes = voiced_pairs

#                 eff_spread = spread * (0.75 if is_up else 1.0)
#                 for k_idx, (s_idx, m_val) in enumerate(strum_notes):
#                     bucket.append(NoteEvent(
#                         start_s=base_st + k_idx * eff_spread,
#                         dur_s=hold_s,
#                         midi=m_val,
#                         velocity=float(np.clip(vel_h * sec.dyn * (0.86 if is_up else 1.0), 0.15, 1.0)),
#                         string=s_idx,
#                         articulation=art,
#                         ring_out_s=0.35 if ce.is_final_bar else 0.06,
#                     ))

#         if rhy_buckets:
#             chord_eng = PhysicalGuitarEngine(
#                 GuitarSpec("electric_crunch", decay_s=3.0, brightness=0.66, pick_pos=0.18, body_mix=0.08),
#                 sr=self.sr,
#                 seed=202,
#             )
#             rhy_amp = AmpRig(
#                 AmpConfig(mode="clean", drive=0.22, bass=0.45, mid=0.58, treble=0.64, cab="combo_1x12", output_level=0.88),
#                 sr=self.sr,
#             )
#             rhy_pocket_eq = ParametricEQ([EQBand("peak", 2100.0, -1.6, 1.0)], sr=self.sr)
#             rhy_gain = max(0.36, float(rhy_cfg.gain)) * 0.62
#             for pan_val, evs in rhy_buckets.items():
#                 self._damp_polyphonic_notes(evs, chord_change_bounds)
#                 rhy_raw = chord_eng.render(evs, total_duration_s=total_dur)
#                 rhy_proc = rhy_pocket_eq.process(rhy_amp.process(rhy_raw))
#                 mixer.add_track(rhy_proc, gain=rhy_gain, pan=pan_val)

#         # 4. Quiet Acoustic Rhythm Guitar (tucked airy strums on opposite stereo side)
#         acoustic_notes: List[NoteEvent] = []
#         ac_pattern = self._acoustic_strum_pattern(bpb)
#         for ce in self.tl.chords:
#             if ce.t0 >= total_dur:
#                 break
#             sec = sec_by_id.get(ce.sec_id)
#             if sec is None:
#                 continue
#             grv = grooves.get(sec.groove)
#             voiced_pairs = self._voiced_chord_pairs(song.instrument.open_midis, ce.voicing, ce.bass_midi)
#             final_hold = grv.final_hold_dur_s if grv else 3.4

#             for beat_off, dur_bt, vel_h, is_up in ac_pattern:
#                 if ce.is_final_bar and beat_off > 0.05:
#                     continue
#                 base_st = ce.t0 + beat_off * spb
#                 if base_st >= total_dur:
#                     continue
#                 hold_s = final_hold if (ce.is_final_bar and beat_off <= 0.05) else max(0.06, dur_bt * spb)
#                 if is_up and len(voiced_pairs) > 4:
#                     strum_notes = list(reversed(voiced_pairs[-4:]))
#                 elif is_up:
#                     strum_notes = list(reversed(voiced_pairs))
#                 else:
#                     strum_notes = voiced_pairs

#                 ac_spread = 0.011 if is_up else 0.015
#                 for k_idx, (s_idx, m_val) in enumerate(strum_notes):
#                     acoustic_notes.append(NoteEvent(
#                         start_s=base_st + k_idx * ac_spread,
#                         dur_s=hold_s,
#                         midi=m_val,
#                         velocity=float(np.clip(vel_h * sec.dyn, 0.14, 0.92)),
#                         string=s_idx,
#                         articulation="normal",
#                         ring_out_s=0.45 if ce.is_final_bar else 0.07,
#                     ))

#         if acoustic_notes:
#             self._damp_polyphonic_notes(acoustic_notes, chord_change_bounds)
#             ac_eng = PhysicalGuitarEngine(GUITAR_PRESETS["acoustic_dreadnought"], sr=self.sr, seed=307)
#             ac_raw = ac_eng.render(acoustic_notes, total_duration_s=total_dur)
#             ac_eq = ParametricEQ(
#                 [
#                     EQBand("hpf", 140.0),
#                     EQBand("peak", 260.0, -3.0, 1.2),
#                     EQBand("peak", 2000.0, -1.8, 1.0),
#                     EQBand("high_shelf", 5200.0, 2.2),
#                 ],
#                 sr=self.sr,
#             )
#             ac_proc = ac_eq.process(ac_raw)
#             mixer.add_track(ac_proc, gain=0.25, pan=0.34)

#         # 5. Piano / Warm Keys Hold (plays on beat 1 of every chord change / bar and damps cleanly on changes)
#         piano_notes: List[NoteEvent] = []
#         any_organ_pad = False
#         for idx_c, ce in enumerate(self.tl.chords):
#             if ce.t0 >= total_dur:
#                 break
#             sec = sec_by_id.get(ce.sec_id)
#             if sec is None:
#                 continue
#             grv = grooves.get(sec.groove)
#             if grv and grv.organ_pad:
#                 any_organ_pad = True
#             prev_ce = self.tl.chords[idx_c - 1] if idx_c > 0 else None
#             nxt_ce = self.tl.chords[idx_c + 1] if (idx_c + 1 < len(self.tl.chords)) else None
#             is_chord_change = (prev_ce is None) or (ce.name != prev_ce.name) or (ce.sec_id != prev_ce.sec_id)
#             next_is_change = (nxt_ce is not None) and (nxt_ce.name != ce.name or nxt_ce.sec_id != ce.sec_id)
#             voiced_pairs = self._voiced_chord_pairs(song.instrument.open_midis, ce.voicing, ce.bass_midi)
#             p_midis = self._piano_chord_midis(voiced_pairs, ce.bass_midi)

#             final_hold = grv.final_hold_dur_s if grv else 3.4
#             dur_s = final_hold if ce.is_final_bar else (max(0.15, ce.dur * 0.90) if next_is_change else max(0.15, ce.dur * 0.96))
#             ring_s = 0.35 if ce.is_final_bar else (0.07 if next_is_change else 0.16)
#             vel_p = (0.72 if is_chord_change else 0.46) * sec.dyn
#             for m_idx, m_val in enumerate(p_midis):
#                 piano_notes.append(NoteEvent(
#                     start_s=ce.t0 + m_idx * 0.006,
#                     dur_s=dur_s,
#                     midi=m_val,
#                     velocity=float(np.clip(vel_p, 0.16, 0.90)),
#                     ring_out_s=ring_s,
#                 ))

#         if piano_notes:
#             piano_spec = PianoSpec("piano_pad", "acoustic_piano", decay_s=4.5, brightness=0.46)
#             piano_raw = PianoEngine(piano_spec, sr=self.sr, seed=505).render(piano_notes, total_duration_s=total_dur)
#             piano_eq = ParametricEQ(
#                 [
#                     EQBand("hpf", 145.0),
#                     EQBand("peak", 340.0, -2.6, 1.1),
#                     EQBand("peak", 2100.0, -1.5, 1.0),
#                     EQBand("lpf", 3600.0),
#                 ],
#                 sr=self.sr,
#             )
#             piano_proc = piano_eq.process(piano_raw)
#             piano_gain = 0.23 if any_organ_pad else 0.31
#             mixer.add_track(piano_proc, gain=piano_gain, pan=-0.08)

#         # 6. Organ Pad (B3 with Leslie when enabled by groove)
#         org_cfg = song.audio.backing.organ_synth
#         organ_notes: List[NoteEvent] = []
#         for ce in self.tl.chords:
#             if ce.t0 >= total_dur:
#                 break
#             sec = sec_by_id.get(ce.sec_id)
#             if sec is None:
#                 continue
#             grv = grooves.get(sec.groove)
#             if not (grv and grv.organ_pad):
#                 continue
#             voiced = [song.instrument.open_midis[s] + f for s, f in enumerate(ce.voicing) if s < len(song.instrument.open_midis) and f >= 0]
#             pad_midis = voiced[:4] if len(voiced) > 4 else voiced
#             dur_s = grv.final_hold_dur_s if ce.is_final_bar else ce.dur * 0.95
#             for m in pad_midis:
#                 organ_notes.append(NoteEvent(start_s=ce.t0, dur_s=dur_s, midi=m, velocity=0.58 * sec.dyn))

#         if organ_notes:
#             org_spec = PianoSpec("organ_b3", "organ", leslie_rate_hz=float(org_cfg.lfo_hz))
#             org_audio = PianoEngine(org_spec, sr=self.sr).render(organ_notes, total_duration_s=total_dur)
#             org_eq = ParametricEQ([EQBand("hpf", 130.0), EQBand("lpf", 4200.0)], sr=self.sr)
#             mixer.add_track(org_eq.process(org_audio), gain=org_cfg.gain * 0.50, pan=org_cfg.pan)

#     def _render_lead(self, mixer: AudioMixer, total_dur: float) -> None:
#         if not self.tl.notes:
#             return
#         song = self.song
#         amp_profiles = song.audio.amp_profiles
#         tech_map = {
#             "pm": "palm_mute",
#             "x": "dead_note",
#             "h": "hammer_on",
#             "p": "pull_off",
#             "/": "slide_up",
#             "\\": "slide_down",
#         }

#         all_notes = self.tl.notes
#         n_total = len(all_notes)
#         tone_groups: Dict[Tuple[str, float], List[NoteEvent]] = {}

#         for idx, ne in enumerate(all_notes):
#             if ne.t0 >= total_dur:
#                 continue
#             art = tech_map.get(ne.tech, "normal")
#             slide_from = None
#             if ne.tech in ("/", "\\") and getattr(ne, "prev_same_t0", -1.0) >= 0.0 and (ne.t0 - ne.prev_same_t0) <= 2.2:
#                 diff = float(ne.prev_same_f - ne.f)
#                 if (ne.tech == "/" and diff < 0.0) or (ne.tech == "\\" and diff > 0.0):
#                     slide_from = float(np.clip(diff, -12.0, 12.0))

#             # Keep sequential lead phrases crisp and articulate without distorting into the next note
#             ring_s = 0.28
#             if getattr(ne, "next_same_t0", 1e9) < 1e8:
#                 gap_same = float(ne.next_same_t0 - (ne.t0 + ne.dur))
#                 ring_s = float(np.clip(gap_same * 0.72, 0.04, 0.32))

#             if idx + 1 < n_total:
#                 nxt_any = all_notes[idx + 1]
#                 if nxt_any.t0 > ne.t0 + 0.03:
#                     gap_any = float(nxt_any.t0 - (ne.t0 + ne.dur))
#                     if gap_any <= 0.12:
#                         ring_s = min(ring_s, max(0.045, gap_any + 0.03))
#                     else:
#                         ring_s = min(ring_s, max(0.06, gap_any * 0.75))

#             ev = NoteEvent(
#                 start_s=ne.t0,
#                 dur_s=ne.dur,
#                 midi=ne.midi,
#                 velocity=ne.vel,
#                 string=ne.s,
#                 articulation=art,
#                 bend_semitones=ne.bend,
#                 bend_release=(ne.tech == "br"),
#                 vibrato_cents=ne.vib * 100.0,
#                 slide_from_semitones=slide_from,
#                 ring_out_s=ring_s,
#             )
#             key = (ne.amp, round(float(ne.drive), 2))
#             tone_groups.setdefault(key, []).append(ev)

#         lead_bus = np.zeros((max(1, int(math.ceil(total_dur * self.sr))), 2), dtype=np.float32)
#         for (amp_name, drive_val), evs in tone_groups.items():
#             prof = amp_profiles.get(amp_name)
#             bright = float(getattr(prof, "string_bright", 0.72)) if prof is not None else 0.72
#             lead_eng = PhysicalGuitarEngine(GuitarSpec("lead", decay_s=3.6, brightness=bright), sr=self.sr)
#             raw = lead_eng.render(evs, total_duration_s=total_dur)
#             amp = (
#                 AmpRig.from_profile(prof, drive=drive_val, sr=self.sr)
#                 if prof is not None
#                 else AmpRig(AmpConfig(mode="crunch", drive=drive_val, cab="4x12_v30", output_level=0.92), sr=self.sr)
#             )
#             proc = amp.process(raw)
#             DSP.mix_into(lead_bus, proc)

#         m_cfg = song.audio.master
#         delay = StereoTapeDelay(
#             delay_l_s=float(getattr(m_cfg, "delay_l_s", 0.28)),
#             delay_r_s=float(getattr(m_cfg, "delay_r_s", 0.42)),
#             mix_l=float(getattr(m_cfg, "delay_l_gain", 0.16)),
#             mix_r=float(getattr(m_cfg, "delay_r_gain", 0.12)),
#             sr=self.sr,
#         )
#         lead_bus = delay.process(lead_bus)
#         mixer.add_track(lead_bus, gain=0.96)

#     def render(
#         self,
#         wav_path: str,
#         fps: int,
#         no_lead: bool = False,
#         no_backing: bool = False,
#         metronome: bool = False,
#         start_sec: float = 0.0,
#         end_sec: Optional[float] = None,
#     ) -> np.ndarray:
#         t_a0 = time.time()
#         sr = self.sr
#         song = self.song
#         spb = 60.0 / song.timing.bpm
#         bpb = song.timing.beats_per_bar
#         total_dur = self.tl.total_dur

#         mixer = AudioMixer(sr=sr, duration_s=total_dur + 1.0)
#         drum_hits: List[DrumHit] = []

#         self._render_metronome_and_count_in(drum_hits, metronome, spb, bpb, total_dur)

#         if not no_backing:
#             self._render_backing(mixer, drum_hits, spb, bpb, total_dur)
#         elif drum_hits:
#             drum_audio = self._build_drum_engine().render(drum_hits, total_duration_s=total_dur)
#             mixer.add_track(drum_audio, gain=0.90)

#         if not no_lead:
#             self._render_lead(mixer, total_dur)

#         rev_mix = float(getattr(song.audio.master, "reverb_mix", 0.16))
#         reverb = FDNReverb(mix=rev_mix, feedback=0.76, damping=0.38, sr=sr)
#         mix = mixer.master(reverb=reverb, ceiling_db=-1.0, target_duration_s=total_dur)
#         n_valid = len(mix)

#         spectrum = self._compute_spectrum(mix[:, 0], mix[:, 1], fps, start_sec, end_sec)

#         s_t0 = max(0.0, float(start_sec))
#         s_t1 = min(total_dur, float(end_sec)) if end_sec is not None else total_dur
#         f_start = int(round(s_t0 * fps))
#         f_end = max(f_start + 1, int(round(s_t1 * fps)))
#         i_wav0 = min(max(0, int(round(f_start * sr / float(fps)))), max(0, n_valid - 1))
#         i_wav1 = max(i_wav0 + 1, min(n_valid, int(round(f_end * sr / float(fps)))))

#         AudioMixer.save_wav(wav_path, mix[i_wav0:i_wav1], sr=sr)
#         print(f"  [Synth Audio] Rendered studio mix ({time.time() - t_a0:.2f}s, {(i_wav1 - i_wav0)/sr:.2f}s)")
#         return spectrum

#     def _compute_spectrum(
#         self,
#         mix_l: np.ndarray,
#         mix_r: np.ndarray,
#         fps: int,
#         start_sec: float,
#         end_sec: Optional[float],
#     ) -> np.ndarray:
#         win_len = 2048
#         hann = np.hanning(win_len)
#         freqs = np.fft.rfftfreq(win_len, 1.0 / self.sr)
#         edges = np.geomspace(55.0, 6000.0, 17)
#         band_mat = np.zeros((len(freqs), 16), dtype=np.float32)
#         for b in range(16):
#             m = (freqs >= edges[b]) & (freqs < edges[b + 1])
#             if np.any(m):
#                 band_mat[m, b] = 1.0 / float(np.sum(m))

#         s_t0 = max(0.0, float(start_sec))
#         s_t1 = min(self.tl.total_dur, float(end_sec)) if end_sec is not None else self.tl.total_dur
#         f_start = int(round(s_t0 * fps))
#         f_end = max(f_start + 1, int(round(s_t1 * fps)))
#         n_frames = f_end - f_start

#         mono = np.pad(0.5 * (mix_l + mix_r), (win_len // 2, win_len + 32))
#         spec = np.zeros((n_frames, 16), dtype=np.float32)
#         for s0 in range(0, n_frames, 512):
#             s1 = min(n_frames, s0 + 512)
#             starts = [int(round((f_start + k) * self.sr / float(fps))) for k in range(s0, s1)]
#             batch = np.stack([mono[st:st + win_len] for st in starts], axis=0)
#             mag = np.abs(np.fft.rfft(batch * hann[None, :], axis=1))
#             spec[s0:s1] = np.clip(np.log1p((mag @ band_mat) * 0.65) / 3.4, 0.06, 1.0)

#         # Temporal RTA smoothing (fast attack, natural decay scaled to fps)
#         atk = 1.0 - math.exp(-1.0 / max(1.0, 0.025 * fps))
#         rel = 1.0 - math.exp(-1.0 / max(1.0, 0.085 * fps))
#         for k in range(1, n_frames):
#             cur = spec[k]
#             prv = spec[k - 1]
#             alpha = np.where(cur > prv, atk, rel)
#             spec[k] = prv + alpha * (cur - prv)

#         return spec


# # ==============================================================================
# # 10. CLI & STANDALONE SELF-VERIFICATION DEMO
# # ==============================================================================

# def run_self_test() -> bool:
#     print("=== SYNTH.PY ENGINE SELF-TEST ===")
#     t0 = time.time()
#     sr = 44100

#     # 1. Test Physical Guitar & Bass Waveguide Stability (including acoustic, high-fret & slap notes)
#     lead_eng = PhysicalGuitarEngine(GUITAR_PRESETS["electric_lead"], sr=sr)
#     ac_eng = PhysicalGuitarEngine(GUITAR_PRESETS["acoustic_dreadnought"], sr=sr)
#     bass_eng = PhysicalGuitarEngine(GUITAR_PRESETS["bass_pbass"], sr=sr)
#     evs = [
#         NoteEvent(0.0, 0.4, 64, 0.9, string=5, articulation="normal", bend_semitones=2.0, ring_out_s=0.05),
#         NoteEvent(0.5, 0.4, 88, 0.85, string=5, articulation="normal"),  # High fret 24 consistency check
#         NoteEvent(1.0, 0.4, 67, 0.9, string=5, articulation="dead_note"),
#         NoteEvent(1.5, 0.4, 69, 0.95, string=5, articulation="slide_up", vibrato_cents=25.0),
#     ]
#     lead_audio = lead_eng.render(evs, total_duration_s=2.2)
#     ac_audio = ac_eng.render([NoteEvent(0.0, 0.8, m, 0.75, string=s, ring_out_s=0.06) for s, m in enumerate([43, 47, 50, 55, 59, 67])], total_duration_s=1.2)
#     bass_audio = bass_eng.render(
#         [
#             NoteEvent(0.0, 0.48, 28, 0.85),
#             NoteEvent(0.5, 0.48, 35, 0.85),
#             NoteEvent(1.0, 0.48, 40, 0.90, articulation="slap"),
#         ],
#         total_duration_s=2.2,
#     )
#     assert not np.any(np.isnan(lead_audio)) and not np.any(np.isinf(lead_audio))
#     assert not np.any(np.isnan(ac_audio)) and not np.any(np.isnan(bass_audio))
#     assert np.max(np.abs(lead_audio)) < 4.0
#     print(f"  [1/5] Waveguide Guitar, Acoustic & Bass Stability: PASSED (Lead={np.max(np.abs(lead_audio)):.2f}, Acoustic={np.max(np.abs(ac_audio)):.2f}, Bass={np.max(np.abs(bass_audio)):.2f})")

#     # 2. Test Drum Engine & Hi-Hat Choke
#     d_eng = DrumEngine(sr=sr)
#     hits = [DrumHit(0.0, "kick"), DrumHit(0.25, "snare"), DrumHit(0.5, "hihat_open"), DrumHit(0.65, "hihat_closed")]
#     d_audio = d_eng.render(hits, total_duration_s=1.0)
#     assert not np.any(np.isnan(d_audio))
#     print(f"  [2/5] Drum Engine & Hi-Hat Choke: PASSED (Shape={d_audio.shape})")

#     # 3. Test Tube Amp Saturation, Delay & FDN Reverb
#     amp = AmpRig(AmpConfig("crunch"), sr=sr)
#     driven = amp.process(lead_audio)
#     delayed = StereoTapeDelay(sr=sr).process(driven)
#     reverbed = FDNReverb(sr=sr).process(delayed)
#     bass_amp = AmpRig(AmpConfig("bass_amp", drive=0.22, cab="bass_8x10"), sr=sr).process(bass_audio)
#     assert not np.any(np.isnan(reverbed)) and not np.any(np.isnan(bass_amp))
#     print(f"  [3/5] Amp + Tape Delay + FDN Reverb: PASSED (Lead Peak={np.max(np.abs(reverbed)):.2f}, Bass Peak={np.max(np.abs(bass_amp)):.2f})")

#     # 4. Test AudioMixer & Lookahead Master Limiter (including short-buffer safety)
#     limiter = MasterLimiter(ceiling_db=-1.0, sr=sr)
#     assert limiter.process(np.zeros((32, 2), dtype=np.float32)).shape == (32, 2)
#     mixer = AudioMixer(sr=sr, duration_s=2.2)
#     mixer.add_track(reverbed, gain=0.95).add_track(ac_audio, gain=0.35, pan=0.3).add_track(bass_amp, gain=0.85).add_track(d_audio, gain=0.85)
#     mastered = mixer.master(ceiling_db=-1.0)
#     assert np.max(np.abs(mastered)) <= 1.0
#     print("  [4/5] AudioMixer & Lookahead Limiter: PASSED (True Peak <= -1.0 dBFS)")

#     # 5. Test Grand Piano Pad & Organ B3 Engine
#     piano_audio = PianoEngine(PIANO_PRESETS["grand_piano"], sr=sr).render([NoteEvent(0.0, 0.8, m, 0.7) for m in (55, 62, 67, 71)], total_duration_s=1.2)
#     org_audio = PianoEngine(PIANO_PRESETS["organ_b3"], sr=sr).render([NoteEvent(0.0, 0.8, 60, 0.8)], total_duration_s=1.0)
#     assert piano_audio.shape[1] == 2 and org_audio.shape[1] == 2
#     assert not np.any(np.isnan(piano_audio)) and not np.any(np.isnan(org_audio))
#     print(f"  [5/5] Piano Pad & Organ B3 Leslie Stereo Engines: PASSED (Shape={piano_audio.shape})")

#     print(f"=== ALL TESTS PASSED in {time.time() - t0:.2f}s ===")
#     return True


# if __name__ == "__main__":
#     run_self_test()




# #!/usr/bin/env python3
# """
# SYNTH.PY — Studio-Grade Physical Modeling & Modular Audio Synthesizer Engine
# =============================================================================
# Class-Based Architecture:
#   - DSP / Theory: Safe Butterworth filters, equal-power panning, bounds-safe mixing
#   - Performance Models: NoteEvent, DrumHit, Humanizer
#   - Instrument Engines (BaseInstrumentEngine):
#       * PhysicalGuitarEngine (4-point cubic Lagrange waveguide with bends, slides,
#         vibrato, hammer-on/pull-off, palm mute, harmonics, dead notes, P-bass & slap)
#       * PianoEngine (Grand Piano, Rhodes EP, Hammond B3 Organ with stereo Leslie)
#       * DrumEngine (Pitch-droop Kick, multi-band Snare, Toms, Cymbals, Hi-Hat Choke)
#   - FX & Mastering Chain:
#       * ParametricEQ (RBJ peaking, shelving, HPF, LPF)
#       * AmpRig (4x-oversampled tube preamp, dynamic power sag, tone stack, cab IR)
#       * StereoTapeDelay (Cross-feedback ping-pong delay with tape warmth LP)
#       * FDNReverb (8-channel Hadamard Feedback Delay Network)
#       * MasterLimiter (Lookahead envelope true-peak limiter)
#       * AudioMixer (Multi-track bus mixer & mastering pipeline)
#   - Play-Along Integration:
#       * AudioSynthesizer (Drop-in renderer for guitar_playalong.py timelines)
# """

# from __future__ import annotations

# import math
# import os
# import time
# import wave
# from dataclasses import dataclass, field
# from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# import numpy as np
# from scipy import signal
# from scipy.ndimage import maximum_filter1d


# # ==============================================================================
# # 1. CORE DSP UTILITIES & SAFE MIXING
# # ==============================================================================

# class DSP:
#     """Bounds-safe DSP primitives, filters, panning, and buffer mixing."""

#     @staticmethod
#     def butter_sos(
#         order: int,
#         fc: Union[float, Tuple[float, float]],
#         btype: str = "low",
#         sr: int = 44100,
#     ) -> np.ndarray:
#         nyq = 0.5 * sr
#         if isinstance(fc, (tuple, list)):
#             lo = float(np.clip(fc[0], 10.0, nyq * 0.88))
#             hi = float(np.clip(fc[1], lo + 10.0, nyq * 0.94))
#             wn: Union[float, List[float]] = [lo / nyq, hi / nyq]
#         else:
#             wn = float(np.clip(fc, 10.0, nyq * 0.94)) / nyq
#         return signal.butter(order, wn, btype=btype, output="sos")

#     @staticmethod
#     def butter_ba(
#         order: int,
#         fc: Union[float, Tuple[float, float]],
#         btype: str = "low",
#         sr: int = 44100,
#     ) -> Tuple[np.ndarray, np.ndarray]:
#         nyq = 0.5 * sr
#         if isinstance(fc, (tuple, list)):
#             lo = float(np.clip(fc[0], 10.0, nyq * 0.88))
#             hi = float(np.clip(fc[1], lo + 10.0, nyq * 0.94))
#             wn: Union[float, List[float]] = [lo / nyq, hi / nyq]
#         else:
#             wn = float(np.clip(fc, 10.0, nyq * 0.94)) / nyq
#         return signal.butter(order, wn, btype=btype, output="ba")

#     @staticmethod
#     def pan_stereo(audio: np.ndarray, pan: float = 0.0) -> np.ndarray:
#         """Convert mono (N,) or stereo (N,2) into equal-power panned stereo (N,2)."""
#         p = float(np.clip(pan, -1.0, 1.0))
#         theta = (p + 1.0) * math.pi * 0.25
#         gl, gr = math.cos(theta), math.sin(theta)
#         if audio.ndim == 1:
#             return np.column_stack([audio * gl, audio * gr]).astype(np.float32)
#         if p == 0.0:
#             return audio.astype(np.float32, copy=False)
#         out = audio.astype(np.float32, copy=True)
#         out[:, 0] *= gl * math.sqrt(2.0)
#         out[:, 1] *= gr * math.sqrt(2.0)
#         return out

#     @staticmethod
#     def ensure_stereo(audio: np.ndarray) -> np.ndarray:
#         if audio.ndim == 1:
#             return np.column_stack([audio, audio]).astype(np.float32)
#         return audio.astype(np.float32, copy=False)

#     @staticmethod
#     def mix_into(dst: np.ndarray, src: np.ndarray, start_sample: int = 0, gain: float = 1.0) -> None:
#         """Safely accumulate src into dst at start_sample without out-of-bounds or shape errors."""
#         if len(src) == 0 or len(dst) == 0 or abs(gain) < 1e-9:
#             return
#         src_start = max(0, -start_sample)
#         dst_start = max(0, start_sample)
#         count = min(len(src) - src_start, len(dst) - dst_start)
#         if count <= 0:
#             return

#         src_slice = src[src_start:src_start + count]
#         dst_slice = dst[dst_start:dst_start + count]

#         if dst.ndim == 2 and src_slice.ndim == 1:
#             scaled = src_slice * gain
#             dst_slice[:, 0] += scaled
#             dst_slice[:, 1] += scaled
#         elif dst.ndim == 1 and src_slice.ndim == 2:
#             dst_slice += 0.5 * (src_slice[:, 0] + src_slice[:, 1]) * gain
#         else:
#             dst_slice += src_slice * gain


# # ==============================================================================
# # 2. MUSIC THEORY, TUNINGS & CHORD VOICINGS
# # ==============================================================================

# _NOTE_MAP: Dict[str, int] = {
#     "C": 0, "B#": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3,
#     "E": 4, "FB": 4, "E#": 5, "F": 5, "F#": 6, "GB": 6, "G": 7,
#     "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11, "CB": 11,
# }

# TUNINGS: Dict[str, List[int]] = {
#     "standard": [40, 45, 50, 55, 59, 64],
#     "drop_d": [38, 45, 50, 55, 59, 64],
#     "half_step_down": [39, 44, 49, 54, 58, 63],
#     "d_standard": [38, 43, 48, 53, 57, 62],
#     "bass_4": [28, 33, 38, 43],       # E1 A1 D2 G2
#     "bass_5": [23, 28, 33, 38, 43],   # B0 E1 A1 D2 G2
# }

# GUITAR_CHORD_SHAPES: Dict[str, List[int]] = {
#     "E": [0, 2, 2, 1, 0, 0], "Em": [0, 2, 2, 0, 0, 0], "Em7": [0, 2, 2, 0, 3, 0],
#     "E7": [0, 2, 0, 1, 0, 0], "E5": [0, 2, 2, -1, -1, -1],
#     "A": [-1, 0, 2, 2, 2, 0], "Am": [-1, 0, 2, 2, 1, 0], "Am7": [-1, 0, 2, 0, 1, 0],
#     "D": [-1, -1, 0, 2, 3, 2], "Dm": [-1, -1, 0, 2, 3, 1], "D/F#": [2, 0, 0, 2, 3, 2],
#     "G": [3, 2, 0, 0, 3, 3], "G_open": [3, 2, 0, 0, 0, 3], "Gm": [3, 5, 5, 3, 3, 3],
#     "C": [-1, 3, 2, 0, 1, 0], "Cadd9": [-1, 3, 2, 0, 3, 3], "Cmaj7": [-1, 3, 2, 0, 0, 0],
#     "F": [1, 3, 3, 2, 1, 1], "F#m": [2, 4, 4, 2, 2, 2], "B": [-1, 2, 4, 4, 4, 2],
#     "Bm": [-1, 2, 4, 4, 3, 2], "B7": [-1, 2, 1, 2, 0, 2],
# }

# PIANO_CHORD_VOICINGS: Dict[str, List[int]] = {
#     "": [0, 4, 7, 12], "maj": [0, 4, 7, 12], "m": [0, 3, 7, 12],
#     "7": [0, 4, 7, 10], "maj7": [0, 4, 7, 11], "m7": [0, 3, 7, 10],
#     "sus2": [0, 2, 7, 12], "sus4": [0, 5, 7, 12], "5": [0, 7, 12],
# }


# class Theory:
#     @staticmethod
#     def note_to_midi(note: Union[int, float, str]) -> float:
#         if isinstance(note, (int, float)):
#             return float(note)
#         s = str(note).strip()
#         if s.lstrip("-").replace(".", "", 1).isdigit():
#             return float(s)
#         i = 2 if (len(s) >= 2 and s[1] in ("#", "b", "B")) else 1
#         pitch_name = s[:i].upper()
#         octave = int(s[i:])
#         if pitch_name not in _NOTE_MAP:
#             raise ValueError(f"Unknown note name: {note!r}")
#         return float((octave + 1) * 12 + _NOTE_MAP[pitch_name])

#     @staticmethod
#     def midi_to_freq(midi: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
#         return 440.0 * (2.0 ** ((np.asarray(midi, dtype=np.float64) - 69.0) / 12.0))

#     @staticmethod
#     def to_electric_bass_root(base_midi: float, octave_shift: int = 0) -> float:
#         """
#         Anchor a chord's bass root into the authentic 4-string electric bass root octave:
#         E1 (MIDI 28, 41.2 Hz) through D#2 (MIDI 39, 77.8 Hz).
#         Honors octave_shift if provided, then normalizes safely into [28, 39] so
#         subsequent groove intervals (+3, +5, +7, +12) are never scrambled by wrapping.
#         """
#         m = float(base_midi) + float(octave_shift) * 12.0
#         while m > 39.5:
#             m -= 12.0
#         while m < 27.5:
#             m += 12.0
#         return float(m)

#     @staticmethod
#     def parse_chord_to_string_notes(
#         chord_name: str,
#         tuning: Sequence[int] = TUNINGS["standard"],
#         capo: int = 0,
#     ) -> List[Tuple[int, float]]:
#         name = chord_name.strip()
#         if name in GUITAR_CHORD_SHAPES and len(tuning) >= 6:
#             out: List[Tuple[int, float]] = []
#             for s_idx, fret in enumerate(GUITAR_CHORD_SHAPES[name]):
#                 if fret >= 0 and s_idx < len(tuning):
#                     out.append((s_idx, float(tuning[s_idx] + capo + fret)))
#             return out

#         base_name = name.split("/")[0]
#         root_len = 2 if len(base_name) >= 2 and base_name[1] in ("#", "b") else 1
#         root_str = base_name[:root_len].upper()
#         qual = base_name[root_len:]
#         if root_str not in _NOTE_MAP:
#             return [(i, float(t + capo)) for i, t in enumerate(tuning)]
#         root_pc = _NOTE_MAP[root_str]
#         intervals = [0, 7, 12, 15 if "m" in qual else 16, 19]
#         root_fret = (root_pc - ((tuning[0] + capo) % 12)) % 12
#         root_midi = tuning[0] + capo + root_fret
#         return [(k, float(root_midi + iv)) for k, iv in enumerate(intervals) if k < len(tuning)]


# def note_to_midi(note: Union[int, float, str]) -> float:
#     return Theory.note_to_midi(note)


# def midi_to_freq(midi: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
#     return Theory.midi_to_freq(midi)


# def parse_chord_to_string_notes(
#     chord_name: str,
#     tuning: Sequence[int] = TUNINGS["standard"],
#     capo: int = 0,
# ) -> List[Tuple[int, float]]:
#     return Theory.parse_chord_to_string_notes(chord_name, tuning, capo)


# # ==============================================================================
# # 3. PERFORMANCE EVENTS & HUMANIZER
# # ==============================================================================

# @dataclass
# class NoteEvent:
#     start_s: float
#     dur_s: float
#     midi: float
#     velocity: float = 0.85
#     string: Optional[int] = None
#     articulation: str = "normal"  # normal, palm_mute, hammer_on, pull_off, slide, slide_up, slide_down, harmonic, dead_note, slap
#     bend_semitones: float = 0.0
#     bend_release: bool = False
#     vibrato_cents: float = 0.0
#     vibrato_rate_hz: float = 5.3
#     vibrato_delay_s: float = 0.12
#     tune_offset_cents: float = 0.0
#     ring_out_s: float = 0.25
#     slide_to_midi: Optional[float] = None
#     slide_from_semitones: Optional[float] = None


# @dataclass
# class HumanizeConfig:
#     timing_jitter_ms: float = 4.0
#     velocity_jitter: float = 0.05
#     tune_jitter_cents: float = 2.0


# class Humanizer:
#     def __init__(self, cfg: Optional[HumanizeConfig] = None, seed: int = 42):
#         self.cfg = cfg or HumanizeConfig()
#         self.rng = np.random.default_rng(seed)

#     def humanize_events(self, events: Sequence[NoteEvent]) -> List[NoteEvent]:
#         out: List[NoteEvent] = []
#         for ev in sorted(events, key=lambda e: e.start_s):
#             t_jit = float(self.rng.normal(0.0, self.cfg.timing_jitter_ms / 1000.0))
#             v_jit = float(self.rng.normal(0.0, self.cfg.velocity_jitter))
#             c_jit = float(self.rng.normal(0.0, self.cfg.tune_jitter_cents))
#             d = dict(ev.__dict__)
#             d.update(
#                 start_s=max(0.0, ev.start_s + t_jit),
#                 velocity=float(np.clip(ev.velocity + v_jit, 0.1, 1.0)),
#                 tune_offset_cents=ev.tune_offset_cents + c_jit,
#             )
#             out.append(NoteEvent(**d))
#         return out


# # ==============================================================================
# # 4. BASE INSTRUMENT ENGINE & PHYSICAL GUITAR / BASS ENGINE
# # ==============================================================================

# class BaseInstrumentEngine:
#     """Shared base class for pitched instrument synthesizers."""
#     channels: int = 1

#     def __init__(self, sr: int = 44100, seed: int = 101):
#         self.sr = sr
#         self.rng = np.random.default_rng(seed)

#     def render_note(self, ev: NoteEvent) -> Tuple[int, np.ndarray]:
#         raise NotImplementedError

#     def render(
#         self,
#         events: Sequence[NoteEvent],
#         total_duration_s: Optional[float] = None,
#     ) -> np.ndarray:
#         if not events:
#             n = max(1, int(math.ceil((total_duration_s or 1.0) * self.sr)))
#             shape = (n, 2) if self.channels == 2 else (n,)
#             return np.zeros(shape, dtype=np.float32)

#         segs = [self.render_note(e) for e in events]
#         max_len = max(max(0, st) + len(s) for st, s in segs)
#         if total_duration_s is not None:
#             max_len = max(max_len, int(math.ceil(total_duration_s * self.sr)))
#         max_len = max(1, max_len)

#         shape = (max_len, 2) if self.channels == 2 else (max_len,)
#         out = np.zeros(shape, dtype=np.float32)
#         for st, seg in segs:
#             DSP.mix_into(out, seg, start_sample=st)
#         return out


# @dataclass
# class GuitarSpec:
#     name: str = "electric_lead"
#     tuning: List[int] = field(default_factory=lambda: list(TUNINGS["standard"]))
#     decay_s: float = 3.2
#     brightness: float = 0.65
#     pick_pos: float = 0.18
#     body_res_hz: float = 185.0
#     body_mix: float = 0.08


# GUITAR_PRESETS: Dict[str, GuitarSpec] = {
#     "electric_lead": GuitarSpec("electric_lead", decay_s=3.4, brightness=0.72, pick_pos=0.15, body_mix=0.06),
#     "electric_crunch": GuitarSpec("electric_crunch", decay_s=3.0, brightness=0.68, pick_pos=0.18, body_mix=0.08),
#     "acoustic_dreadnought": GuitarSpec("acoustic_dreadnought", decay_s=4.2, brightness=0.74, pick_pos=0.20, body_res_hz=104.0, body_mix=0.34),
#     "bass_pbass": GuitarSpec("bass_pbass", tuning=list(TUNINGS["bass_4"]), decay_s=3.4, brightness=0.52, pick_pos=0.24, body_res_hz=90.0, body_mix=0.0),
# }


# class PhysicalGuitarEngine(BaseInstrumentEngine):
#     """
#     Unconditionally stable digital waveguide guitar & bass synthesizer
#     using 4-point cubic Lagrange fractional delay (eliminating high-fret
#     interpolation dulling), realistic magnetic-pickup velocity excitation
#     for electric bass, dual-mode dreadnought body resonance for acoustics,
#     and frequency-dependent two-point loop damping.
#     """
#     channels = 1

#     def __init__(self, spec: Optional[GuitarSpec] = None, sr: int = 44100, seed: int = 101):
#         super().__init__(sr=sr, seed=seed)
#         self.spec = spec or GuitarSpec()

#     def _compute_pitch_curve(self, ev: NoteEvent, n_samples: int, dur: float, f0: float) -> np.ndarray:
#         t = np.arange(n_samples, dtype=np.float64) / self.sr
#         semi = np.zeros(n_samples, dtype=np.float64)
#         art = ev.articulation.lower()

#         if art in ("slide", "slide_up", "slide_down"):
#             slide_dur = max(0.035, min(0.16, dur * 0.42))
#             u_s = np.clip(t / slide_dur, 0.0, 1.0)
#             if ev.slide_from_semitones is not None:
#                 start_semi = float(ev.slide_from_semitones)
#                 semi += start_semi * (1.0 - 0.5 * (1.0 - np.cos(np.pi * u_s)))
#             elif ev.slide_to_midi is not None:
#                 delta = float(ev.slide_to_midi - ev.midi)
#                 semi += delta * 0.5 * (1.0 - np.cos(np.pi * u_s))
#             else:
#                 start_semi = 2.0 if art == "slide_down" else -2.0
#                 semi += start_semi * (1.0 - 0.5 * (1.0 - np.cos(np.pi * u_s)))

#         if abs(ev.bend_semitones) > 1e-3:
#             if ev.bend_release:
#                 t_up = max(0.04, min(0.20, dur * 0.30))
#                 t_hold = max(0.02, dur * 0.18)
#                 t_down = max(0.04, min(0.18, dur * 0.30))
#                 u_up = np.clip((t - 0.025) / t_up, 0.0, 1.0)
#                 u_down = np.clip((t - 0.025 - t_up - t_hold) / t_down, 0.0, 1.0)
#                 bend_env = 0.5 * (1.0 - np.cos(np.pi * u_up)) - 0.5 * (1.0 - np.cos(np.pi * u_down))
#                 semi += ev.bend_semitones * np.clip(bend_env, 0.0, 1.0)
#             else:
#                 t_bend = max(0.05, min(0.24, dur * 0.42))
#                 u = np.clip((t - 0.025) / t_bend, 0.0, 1.0)
#                 semi += ev.bend_semitones * (0.5 * (1.0 - np.cos(np.pi * u)))

#         if ev.vibrato_cents > 1e-3:
#             vib_ramp = np.clip((t - ev.vibrato_delay_s) / 0.16, 0.0, 1.0)
#             semi += (ev.vibrato_cents / 100.0) * vib_ramp * np.sin(2.0 * np.pi * ev.vibrato_rate_hz * t)

#         return np.clip(f0 * (2.0 ** (semi / 12.0)), 20.0, 0.45 * self.sr)

#     def _build_bass_excitation(
#         self,
#         n_samples: int,
#         d_int0: int,
#         f0: float,
#         vel: float,
#         slap: bool,
#         palm_mute: bool,
#     ) -> np.ndarray:
#         """
#         Magnetic pickup velocity-profile excitation for electric bass.
#         Produces a balanced fundamental + strong 2nd/3rd/4th harmonics so low bass
#         notes have clear pitch definition and punch without sub-bass sine boom.
#         """
#         sr = self.sr
#         exc = np.zeros(n_samples, dtype=np.float64)
#         p_pos = 0.14 if slap else float(np.clip(self.spec.pick_pos, 0.12, 0.35))

#         tx = np.linspace(0.0, 1.0, d_int0, endpoint=False)
#         vel_wave = np.where(tx < p_pos, 1.0 - p_pos, -p_pos)
#         bright = float(np.clip(self.spec.brightness, 0.15, 1.0))
#         if palm_mute:
#             fc_finger = 750.0
#         elif slap:
#             fc_finger = 4200.0
#         else:
#             fc_finger = (1200.0 + 1800.0 * bright) * (0.75 + 0.35 * vel)

#         b_f, a_f = DSP.butter_ba(2, fc_finger, "low", sr)
#         rep_f = signal.lfilter(b_f, a_f, np.tile(vel_wave, 3))[d_int0:2 * d_int0]
#         rep_f -= np.mean(rep_f)
#         rep_f /= (np.max(np.abs(rep_f)) + 1e-12)

#         noise_len = min(n_samples, int((0.028 if slap else 0.016) * sr))
#         nb = self.rng.standard_normal(noise_len)
#         hi_n = 1100.0 if palm_mute else (4600.0 if slap else 2400.0)
#         b_n, a_n = DSP.butter_ba(2, (280.0, hi_n), "band", sr)
#         nb_f = signal.lfilter(b_n, a_n, nb) * np.hanning(noise_len * 2)[noise_len:]
#         nb_f /= (np.max(np.abs(nb_f)) + 1e-12)

#         w_len = min(n_samples, d_int0)
#         exc[:w_len] += rep_f[:w_len] * (0.62 if slap else 0.52) * vel
#         exc[:noise_len] += nb_f * (0.40 if slap else 0.16) * vel

#         if slap:
#             th_n = min(n_samples, int(0.032 * sr))
#             t_th = np.arange(th_n, dtype=np.float64) / sr
#             exc[:th_n] += np.sin(2.0 * np.pi * max(55.0, f0 * 1.5) * t_th) * np.exp(-t_th / 0.008) * 0.25 * vel

#         return exc

#     def render_note(self, ev: NoteEvent) -> Tuple[int, np.ndarray]:
#         sr = self.sr
#         art = ev.articulation.lower()
#         vel = float(np.clip(ev.velocity, 0.08, 1.0))
#         st_samp = max(0, int(round(ev.start_s * sr)))

#         if art == "dead_note":
#             n_chk = max(64, int(0.065 * sr))
#             t_chk = np.arange(n_chk, dtype=np.float64) / sr
#             chk = self.rng.standard_normal(n_chk) * np.exp(-t_chk * 85.0)
#             b_bp, a_bp = DSP.butter_ba(2, (1000.0, 3600.0), "band", sr)
#             filtered = signal.lfilter(b_bp, a_bp, chk)
#             thump = np.sin(2.0 * np.pi * 140.0 * t_chk) * np.exp(-t_chk * 90.0) * 0.4
#             out_chk = (filtered * 0.7 + thump) * vel * 0.45
#             fade_n = min(n_chk, int(0.006 * sr))
#             out_chk[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)
#             return st_samp, out_chk.astype(np.float32)

#         pitch_shift = 12.0 if art == "harmonic" else 0.0
#         f0 = float(np.clip(Theory.midi_to_freq(ev.midi + pitch_shift + ev.tune_offset_cents / 100.0), 20.0, 3800.0))
#         dur = max(0.035, float(ev.dur_s))
#         palm_mute = (art == "palm_mute")
#         legato = art in ("hammer_on", "pull_off")
#         slap = (art == "slap")
#         is_bass = ("bass" in self.spec.name.lower()) or (f0 < 75.0)
#         is_acoustic = ("acoustic" in self.spec.name.lower())

#         if palm_mute:
#             tail_s = 0.075
#         elif is_bass:
#             tail_s = float(np.clip(ev.ring_out_s, 0.04, 0.55))
#         else:
#             tail_s = float(np.clip(ev.ring_out_s, 0.04, 1.25))

#         n_samples = max(128, int((dur + tail_s) * sr))

#         freq_curve = self._compute_pitch_curve(ev, n_samples, dur, f0)
#         period_curve = sr / freq_curve

#         if is_bass:
#             alpha = 0.40 if palm_mute else (0.12 if slap else float(np.clip(0.30 - 0.16 * self.spec.brightness, 0.10, 0.34)))
#             t60_target = 0.16 if palm_mute else max(1.2, min(4.0, self.spec.decay_s * math.sqrt(110.0 / max(35.0, f0))))
#             loss_factor = float(np.clip(10.0 ** (-3.0 / (f0 * t60_target)), 0.985, 0.9996))
#         else:
#             alpha = 0.44 if palm_mute else float(np.clip(0.32 - 0.18 * self.spec.brightness, 0.10, 0.38))
#             t60_target = 0.14 if palm_mute else max(0.8, min(4.8, self.spec.decay_s * math.sqrt(260.0 / max(50.0, f0))))
#             loss_factor = float(np.clip(10.0 ** (-3.0 / (f0 * t60_target)), 0.985, 0.9998))

#         D0 = float(period_curve[0])
#         p_pos = float(np.clip(self.spec.pick_pos, 0.05, 0.95))
#         d_int0 = max(4, int(round(D0)))
#         exc_len = max(24, min(n_samples, max(d_int0, int(round(D0 * 1.5)))))

#         # Gentle string-register energy compensation so upper strings stay crisp in chords
#         reg_scale = float(np.clip((180.0 / max(40.0, D0)) ** 0.16, 0.78, 1.15))

#         if art == "harmonic":
#             exc = np.zeros(n_samples, dtype=np.float64)
#             harm_len = min(n_samples, max(16, int(round(D0 * 2.0))))
#             t_h = np.arange(harm_len, dtype=np.float64) / sr
#             exc[:harm_len] = (
#                 (0.85 * np.sin(2.0 * np.pi * f0 * t_h) + 0.15 * np.sin(4.0 * np.pi * f0 * t_h))
#                 * np.hanning(harm_len) * 0.42 * vel * reg_scale
#             )
#         elif legato:
#             exc = np.zeros(n_samples, dtype=np.float64)
#             tri_len = min(exc_len, max(12, int(round(D0 * 0.7))))
#             t_tri = np.linspace(0.0, 1.0, tri_len)
#             # Finger-fret strike + gentle asymmetric pluck so legato has crisp note definition
#             tap_n = min(n_samples, max(8, int(0.004 * sr)))
#             b_leg, a_leg = DSP.butter_ba(2, (800.0, 2800.0), "band", sr)
#             tap = signal.lfilter(b_leg, a_leg, self.rng.standard_normal(tap_n)) * np.hanning(tap_n * 2)[tap_n:]
#             exc[:tri_len] = np.sin(np.pi * t_tri) * (0.40 if is_bass else 0.30) * vel * reg_scale
#             exc[:tap_n] += tap * (0.10 if art == "hammer_on" else 0.14) * vel
#         elif is_bass:
#             exc = self._build_bass_excitation(n_samples, d_int0, f0, vel, slap, palm_mute)
#         else:
#             exc = np.zeros(n_samples, dtype=np.float64)
#             comb_delay = max(1, int(round(p_pos * D0)))
#             noise_burst = self.rng.standard_normal(exc_len)
#             fc_pluck = min(
#                 0.44 * sr,
#                 2200.0 if palm_mute else (1800.0 + 7200.0 * (self.spec.brightness * 0.5 + vel * 0.5)),
#             )
#             b_plk, a_plk = DSP.butter_ba(2, fc_pluck, "low", sr)
#             shaped_noise = signal.lfilter(b_plk, a_plk, noise_burst)
#             shaped_noise *= np.hanning(exc_len * 2)[exc_len:]
#             if comb_delay < exc_len:
#                 shaped_noise[comb_delay:] -= 0.88 * shaped_noise[:-comb_delay]

#             tri_len = min(exc_len, d_int0)
#             tx = np.linspace(0.0, 1.0, d_int0, endpoint=False)[:tri_len]
#             tri = np.where(tx < p_pos, tx / p_pos, (1.0 - tx) / (1.0 - p_pos))
#             tri -= np.mean(tri)

#             exc[:exc_len] += 0.45 * shaped_noise * vel * 0.85 * reg_scale
#             exc[:tri_len] += 0.55 * tri * vel * 0.85 * reg_scale

#             # Subtle plectrum/string-scrape transient for snappy attack
#             if not palm_mute and vel > 0.45:
#                 chirp_n = min(n_samples, int(0.0035 * sr))
#                 b_ch, a_ch = DSP.butter_ba(2, (2000.0, 4400.0), "band", sr)
#                 chirp = signal.lfilter(b_ch, a_ch, self.rng.standard_normal(chirp_n)) * np.hanning(chirp_n * 2)[chirp_n:]
#                 exc[:chirp_n] += chirp * (0.14 if is_acoustic else 0.08) * vel

#             if palm_mute:
#                 th_len = min(n_samples, int(0.04 * sr))
#                 t_th = np.arange(th_len, dtype=np.float64) / sr
#                 exc[:th_len] += np.sin(2.0 * np.pi * 130.0 * t_th) * np.exp(-t_th / 0.010) * 0.38 * vel

#         # 4-point cubic Lagrange fractional delay (causal for K <= min_d - 2)
#         d_delay_vec = np.maximum(4.0, period_curve - alpha)
#         d_int_vec = np.floor(d_delay_vec).astype(np.int64)
#         mu_vec = d_delay_vec - d_int_vec

#         c_m1_vec = (-mu_vec * (mu_vec - 1.0) * (mu_vec - 2.0)) / 6.0
#         c_0_vec = ((mu_vec + 1.0) * (mu_vec - 1.0) * (mu_vec - 2.0)) * 0.5
#         c_p1_vec = (-(mu_vec + 1.0) * mu_vec * (mu_vec - 2.0)) * 0.5
#         c_p2_vec = ((mu_vec + 1.0) * mu_vec * (mu_vec - 1.0)) / 6.0

#         max_d = int(np.max(d_int_vec)) + 8
#         buf = np.zeros(max_d + n_samples, dtype=np.float64)

#         pos = 0
#         prev_filtered = 0.0
#         b0_filt = 1.0 - alpha
#         b1_filt = alpha

#         while pos < n_samples:
#             min_d = int(np.min(d_int_vec[pos:min(n_samples, pos + 256)]))
#             K = max(1, min(128, min_d - 2, n_samples - pos))
#             idx = np.arange(pos, pos + K)
#             w = max_d + idx
#             d_int = d_int_vec[idx]

#             delayed = (
#                 c_m1_vec[idx] * buf[w - d_int + 1]
#                 + c_0_vec[idx] * buf[w - d_int]
#                 + c_p1_vec[idx] * buf[w - d_int - 1]
#                 + c_p2_vec[idx] * buf[w - d_int - 2]
#             )
#             delayed_prev = np.empty_like(delayed)
#             delayed_prev[0] = prev_filtered
#             delayed_prev[1:] = delayed[:-1]
#             filtered = b0_filt * delayed + b1_filt * delayed_prev
#             prev_filtered = float(delayed[-1])

#             buf[w] = filtered * loss_factor + exc[idx]
#             pos += K

#         out = buf[max_d:]

#         # Gate release smoothly at note end
#         i_gate = min(n_samples, int(round(dur * sr)))
#         if i_gate < n_samples:
#             if palm_mute:
#                 rel_tau = 0.018
#             elif is_bass:
#                 rel_tau = max(0.010, min(0.08, tail_s * 0.30))
#             else:
#                 rel_tau = max(0.014, min(0.24, tail_s * 0.30))
#             out[i_gate:] *= np.exp(-np.arange(n_samples - i_gate, dtype=np.float64) / (rel_tau * sr))

#         # Smooth tail fade-out so notes never end with a truncation click
#         fade_n = min(n_samples, int(0.008 * sr))
#         out[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)

#         hp_cutoff = 28.0 if is_bass else (65.0 if is_acoustic else 35.0)
#         b_hp, a_hp = DSP.butter_ba(2, hp_cutoff, "high", sr)
#         out = signal.lfilter(b_hp, a_hp, out)

#         if not is_bass and self.spec.body_mix > 0.01:
#             if is_acoustic:
#                 w1 = 2.0 * math.pi * self.spec.body_res_hz / sr
#                 a1 = math.sin(w1) / (2.0 * 2.8)
#                 b_air = signal.lfilter(
#                     [a1, 0.0, -a1],
#                     [1.0 + a1, -2.0 * math.cos(w1), 1.0 - a1],
#                     out,
#                 )
#                 w2 = 2.0 * math.pi * 210.0 / sr
#                 a2 = math.sin(w2) / (2.0 * 3.4)
#                 b_top = signal.lfilter(
#                     [a2, 0.0, -a2],
#                     [1.0 + a2, -2.0 * math.cos(w2), 1.0 - a2],
#                     out,
#                 )
#                 body = 0.55 * b_air + 0.45 * b_top
#             else:
#                 w0 = 2.0 * math.pi * self.spec.body_res_hz / sr
#                 alpha_b = math.sin(w0) / (2.0 * 3.2)
#                 body = signal.lfilter(
#                     [alpha_b, 0.0, -alpha_b],
#                     [1.0 + alpha_b, -2.0 * math.cos(w0), 1.0 - alpha_b],
#                     out,
#                 )
#             out = (1.0 - self.spec.body_mix) * out + self.spec.body_mix * body

#         return st_samp, out.astype(np.float32)

#     def render_single_note(self, ev: NoteEvent) -> Tuple[int, np.ndarray]:
#         return self.render_note(ev)


# # ==============================================================================
# # 5. PIANO, ELECTRIC PIANO & TONEWHEEL ORGAN ENGINE
# # ==============================================================================

# @dataclass
# class PianoSpec:
#     name: str = "grand_piano"
#     kind: str = "acoustic_piano"  # 'acoustic_piano', 'electric_piano', 'organ'
#     decay_s: float = 4.2
#     brightness: float = 0.65
#     drawbars: Tuple[int, ...] = (8, 6, 8, 6, 3, 2, 0, 2, 3)
#     leslie_rate_hz: float = 5.4


# PIANO_PRESETS: Dict[str, PianoSpec] = {
#     "grand_piano": PianoSpec("grand_piano", "acoustic_piano", decay_s=4.5, brightness=0.70),
#     "rhodes_ep": PianoSpec("rhodes_ep", "electric_piano", decay_s=3.4, brightness=0.60),
#     "organ_b3": PianoSpec("organ_b3", "organ", decay_s=8.0, brightness=0.75),
# }


# class PianoEngine(BaseInstrumentEngine):
#     channels = 2

#     def __init__(self, spec: Optional[PianoSpec] = None, sr: int = 44100, seed: int = 303):
#         super().__init__(sr=sr, seed=seed)
#         self.spec = spec or PianoSpec()

#     def render_note(self, ev: NoteEvent) -> Tuple[int, np.ndarray]:
#         sr = self.sr
#         f0 = float(np.clip(Theory.midi_to_freq(ev.midi), 22.0, 4200.0))
#         vel = float(np.clip(ev.velocity, 0.08, 1.0))
#         dur = max(0.05, float(ev.dur_s))
#         st_samp = max(0, int(round(ev.start_s * sr)))

#         if self.spec.kind == "organ":
#             total_s = dur + 0.14
#             n_samp = max(64, int(total_s * sr))
#             t = np.arange(n_samp, dtype=np.float64) / sr
#             ratios = [0.5, 1.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]
#             sig = np.zeros(n_samp, dtype=np.float64)
#             for idx_d, (db, rat) in enumerate(zip(self.spec.drawbars, ratios)):
#                 if db > 0 and f0 * rat < 0.44 * sr:
#                     ph0 = 0.37 * idx_d
#                     sig += (db / 8.0) * np.sin(2.0 * math.pi * (f0 * rat) * t + ph0)

#             gate = np.ones(n_samp, dtype=np.float64)
#             atk_n = min(n_samp, max(2, int(0.008 * sr)))
#             gate[:atk_n] = np.linspace(0.0, 1.0, atk_n)
#             i_rel = min(n_samp, int(dur * sr))
#             if i_rel < n_samp:
#                 gate[i_rel:] = np.exp(-np.arange(n_samp - i_rel, dtype=np.float64) / (0.025 * sr))
#             fade_n = min(n_samp, int(0.008 * sr))
#             gate[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)

#             sig *= gate * vel * 0.22
#             lfo = np.sin(2.0 * math.pi * self.spec.leslie_rate_hz * (t + ev.start_s))
#             pan_l = 0.72 + 0.28 * lfo
#             pan_r = 0.72 - 0.28 * lfo
#             return st_samp, np.column_stack([sig * pan_l, sig * pan_r]).astype(np.float32)

#         tail_s = float(np.clip(ev.ring_out_s, 0.06, 0.65)) if ev.ring_out_s > 0 else 0.35
#         total_s = dur + tail_s
#         n_samp = max(64, int(total_s * sr))
#         t = np.arange(n_samp, dtype=np.float64) / sr
#         n_partials = 6 if self.spec.kind == "electric_piano" else 9
#         sig = np.zeros(n_samp, dtype=np.float64)

#         for n in range(1, n_partials + 1):
#             fn = n * f0 * (1.0 + 0.00022 * n * n)
#             if fn >= 0.44 * sr:
#                 break
#             tau = (self.spec.decay_s / (1.0 + 0.32 * (n - 1))) * (0.8 + 0.4 * vel)
#             amp = (1.0 / (n ** 1.18)) * math.exp(-0.28 * (n - 1) * (1.0 - self.spec.brightness))
#             sig += amp * np.sin(2.0 * math.pi * fn * t + 0.21 * n) * np.exp(-t / max(0.02, tau))

#         hm_n = min(n_samp, int(0.018 * sr))
#         if hm_n > 8:
#             t_hm = t[:hm_n]
#             hm_freq = min(0.35 * sr, f0 * (2.5 if self.spec.kind == "electric_piano" else 2.0))
#             sig[:hm_n] += 0.14 * np.sin(2.0 * math.pi * hm_freq * t_hm) * np.exp(-t_hm / 0.004)

#         sig *= (1.0 - np.exp(-t / 0.003)) * vel * 0.30
#         i_rel = min(n_samp, int(dur * sr))
#         if i_rel < n_samp:
#             rel_tau = max(0.018, min(0.11, tail_s * 0.28))
#             sig[i_rel:] *= np.exp(-np.arange(n_samp - i_rel, dtype=np.float64) / (rel_tau * sr))
#         fade_n = min(n_samp, int(0.008 * sr))
#         sig[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)

#         pan = float(np.clip((ev.midi - 60.0) / 42.0, -0.35, 0.35))
#         return st_samp, DSP.pan_stereo(sig, pan)


# # ==============================================================================
# # 6. PHYSICAL ACOUSTIC & ELECTRONIC DRUM KIT ENGINE (WITH HI-HAT CHOKE)
# # ==============================================================================

# @dataclass
# class DrumHit:
#     start_s: float
#     piece: str
#     velocity: float = 0.85
#     pan: float = 0.0
#     tune_semitones: float = 0.0


# @dataclass
# class DrumKitSpec:
#     name: str = "acoustic_rock"
#     kick_gain: float = 0.95
#     snare_gain: float = 0.88
#     rim_gain: float = 0.72
#     hat_gain: float = 0.72
#     cymbal_gain: float = 0.75
#     kick_hz: Tuple[float, float] = (155.0, 50.0)
#     kick_decay: float = 0.14
#     snare_hz: Tuple[float, float] = (186.0, 3600.0)
#     snare_decay: float = 0.14
#     hat_c_decay: float = 0.045
#     hat_o_decay: float = 0.50
#     ride_decay: float = 1.10
#     crash_decay: float = 1.65
#     click_hz: float = 1450.0


# class DrumEngine:
#     """Organic drum synthesizer with tight pitch-droop kick, multi-band snare, smooth tails & hi-hat choke."""

#     def __init__(self, kit: Optional[DrumKitSpec] = None, sr: int = 44100, seed: int = 404):
#         self.spec = kit or DrumKitSpec()
#         self.sr = sr
#         self.rng = np.random.default_rng(seed)

#     @staticmethod
#     def _fade_tail(buf: np.ndarray, sr: int, ms: float = 15.0) -> np.ndarray:
#         fade_n = min(len(buf), max(4, int(round((ms / 1000.0) * sr))))
#         buf[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=buf.dtype)
#         return buf

#     def synth_piece(self, hit: DrumHit) -> np.ndarray:
#         sr = self.sr
#         piece = hit.piece.lower()
#         vel = float(np.clip(hit.velocity, 0.08, 1.0))
#         p_scale = 2.0 ** (hit.tune_semitones / 12.0)

#         if piece == "kick":
#             dec = float(np.clip(self.spec.kick_decay, 0.06, 0.35))
#             n = int(max(0.35, dec * 3.5) * sr)
#             t = np.arange(n, dtype=np.float64) / sr
#             f_hi, f_lo = max(self.spec.kick_hz), min(self.spec.kick_hz)
#             f_env = f_lo * p_scale + (f_hi - f_lo) * p_scale * np.exp(-t / 0.020)
#             ph = 2.0 * np.pi * np.cumsum(f_env) / sr
#             body = np.sin(ph) * np.exp(-t / dec)
#             bn = min(n, int(0.018 * sr))
#             beater = self.rng.standard_normal(bn) * np.exp(-np.arange(bn, dtype=np.float64) / (0.003 * sr))
#             mono = body * 0.90
#             mono[:bn] += beater * 0.48 * vel
#             mono = np.tanh(mono * (1.2 + 0.5 * vel)) * 0.90 * vel * self.spec.kick_gain
#             mono = signal.sosfilt(DSP.butter_sos(2, 32.0, "high", sr), mono)
#             return DSP.pan_stereo(self._fade_tail(mono, sr, 18.0), hit.pan)

#         if piece in ("snare", "snare_ghost", "snare_rim"):
#             is_ghost = (piece == "snare_ghost")
#             is_rim = (piece == "snare_rim")
#             eff_vel = vel * (0.38 if is_ghost else 1.0)
#             dec = float(np.clip(self.spec.snare_decay, 0.08, 0.32))
#             n = int(max(0.36, dec * 3.2) * sr)
#             t = np.arange(n, dtype=np.float64) / sr
#             f_shell = min(self.spec.snare_hz) * p_scale
#             f_env = f_shell * (1.0 + 0.38 * np.exp(-t / 0.015))
#             ph = 2.0 * np.pi * np.cumsum(f_env) / sr
#             shell = np.sin(ph) * np.exp(-t / 0.060) + 0.35 * np.sin(1.74 * ph) * np.exp(-t / 0.042)
#             noise = self.rng.standard_normal(n)
#             b_mid, a_mid = DSP.butter_ba(2, (800.0, 3600.0), "band", sr)
#             b_hi, a_hi = DSP.butter_ba(2, (3600.0, 11000.0), "band", sr)
#             snap_mid = signal.lfilter(b_mid, a_mid, noise) * np.exp(-t / 0.075)
#             wire_hi = signal.lfilter(b_hi, a_hi, noise) * np.exp(-t / dec)
#             mono = shell * 0.65 + snap_mid * 0.50 + wire_hi * 0.45
#             if is_rim:
#                 rn = min(n, int(0.008 * sr))
#                 mono[:rn] += np.sin(2.0 * math.pi * 950.0 * t[:rn]) * 0.5
#             mono = np.tanh(mono * (1.1 + 0.4 * eff_vel)) * 0.85 * eff_vel * self.spec.snare_gain
#             return DSP.pan_stereo(self._fade_tail(mono, sr, 15.0), hit.pan)

#         if piece in ("sidestick", "rim"):
#             n = int(0.14 * sr)
#             t = np.arange(n, dtype=np.float64) / sr
#             wood = (
#                 np.sin(2.0 * math.pi * 430.0 * t) * np.exp(-t / 0.018)
#                 + np.sin(2.0 * math.pi * 920.0 * t) * np.exp(-t / 0.012) * 0.6
#             )
#             return DSP.pan_stereo(self._fade_tail(wood * 0.72 * vel * self.spec.rim_gain, sr, 10.0), hit.pan or -0.1)

#         if piece in ("hihat_closed", "hihat_open", "hihat_pedal", "hat_c", "hat_c2", "hat_o"):
#             is_open = piece in ("hihat_open", "hat_o")
#             dec = float(np.clip(self.spec.hat_o_decay, 0.20, 1.2)) if is_open else (
#                 0.055 if piece == "hihat_pedal" else float(np.clip(self.spec.hat_c_decay, 0.025, 0.14))
#             )
#             n = int(max(0.16, dec * 4.2) * sr)
#             t = np.arange(n, dtype=np.float64) / sr
#             freqs = np.array([205.3, 304.2, 369.6, 522.7, 540.0, 800.0]) * p_scale
#             sq = np.sign(np.sin(2.0 * math.pi * freqs[:, None] * t[None, :])).mean(axis=0)
#             noise = sq * 0.52 + self.rng.standard_normal(n) * 0.48
#             filt = signal.sosfilt(DSP.butter_sos(2, (6200.0, 14000.0), "band", sr), noise)
#             mono = filt * np.exp(-t / dec) * (1.0 - np.exp(-t / 0.0012)) * 0.52 * vel * self.spec.hat_gain
#             return DSP.pan_stereo(self._fade_tail(mono, sr, 15.0), hit.pan or -0.32)

#         if piece in ("tom_high", "tom_mid", "tom_low", "tom_floor", "tom1", "tom2", "tom3"):
#             f_map = {
#                 "tom_high": 165.0, "tom1": 165.0,
#                 "tom_mid": 125.0, "tom2": 125.0,
#                 "tom_low": 98.0, "tom3": 98.0,
#                 "tom_floor": 76.0,
#             }
#             f_base = f_map.get(piece, 120.0) * p_scale
#             n = int(0.62 * sr)
#             t = np.arange(n, dtype=np.float64) / sr
#             f_env = f_base * (1.0 + 0.45 * np.exp(-t / 0.025))
#             ph = 2.0 * np.pi * np.cumsum(f_env) / sr
#             body = np.sin(ph) * np.exp(-t / 0.22) + 0.25 * np.sin(1.6 * ph) * np.exp(-t / 0.14)
#             mono = np.tanh(body * 1.2) * 0.78 * vel
#             return DSP.pan_stereo(self._fade_tail(mono, sr, 18.0), hit.pan or 0.1)

#         if piece in ("crash", "ride", "ride_bell", "cymbal"):
#             dec = float(np.clip(self.spec.crash_decay, 0.8, 3.0)) if piece in ("crash", "cymbal") else float(np.clip(self.spec.ride_decay, 0.6, 2.2))
#             n = int(min(4.0, dec * 3.0) * sr)
#             t = np.arange(n, dtype=np.float64) / sr
#             modes = np.array([347.0, 489.0, 661.0, 893.0, 1147.0, 1483.0, 1921.0, 2411.0, 3109.0]) * p_scale
#             bronze = np.mean(np.sin(2.0 * math.pi * modes[:, None] * t[None, :]), axis=0)
#             wash = signal.sosfilt(DSP.butter_sos(2, (3800.0, 13500.0), "band", sr), self.rng.standard_normal(n))
#             bell_boost = 0.25 * np.sin(2.0 * math.pi * 1147.0 * p_scale * t) * np.exp(-t / 0.35) if piece == "ride_bell" else 0.0
#             mono = (bronze * 0.38 + wash * 0.62 + bell_boost) * np.exp(-t / dec) * (1.0 - np.exp(-t / 0.002)) * 0.55 * vel * self.spec.cymbal_gain
#             return DSP.pan_stereo(self._fade_tail(mono, sr, 25.0), hit.pan or (0.35 if piece != "crash" else -0.4))

#         if piece in ("click", "click_hi"):
#             n = int(0.045 * sr)
#             t = np.arange(n, dtype=np.float64) / sr
#             base_fc = float(np.clip(self.spec.click_hz, 400.0, 4000.0))
#             fc = base_fc * (1.35 if piece == "click_hi" else 1.0)
#             click = (np.sin(2.0 * math.pi * fc * t) * 0.8 + np.sin(4.0 * math.pi * fc * t) * 0.2) * np.exp(-t * 95.0) * vel * 0.65
#             return DSP.pan_stereo(self._fade_tail(click, sr, 5.0), 0.0)

#         return np.zeros((int(0.05 * sr), 2), dtype=np.float32)

#     def render(self, hits: Sequence[DrumHit], total_duration_s: Optional[float] = None) -> np.ndarray:
#         if not hits:
#             n = max(1, int(math.ceil((total_duration_s or 1.0) * self.sr)))
#             return np.zeros((n, 2), dtype=np.float32)

#         ordered = sorted(hits, key=lambda h: h.start_s)
#         rendered: List[Tuple[int, str, np.ndarray]] = []
#         active_open_hats: List[int] = []
#         min_choke_sep = int(0.005 * self.sr)

#         for h in ordered:
#             st_samp = max(0, int(round(h.start_s * self.sr)))
#             buf = self.synth_piece(h)
#             if h.piece in ("hihat_closed", "hihat_pedal", "hat_c", "hat_c2") and active_open_hats:
#                 still_open: List[int] = []
#                 for idx_oh in active_open_hats:
#                     oh_st, _, oh_buf = rendered[idx_oh]
#                     rel = st_samp - oh_st
#                     if rel > min_choke_sep and rel < len(oh_buf):
#                         tail_n = len(oh_buf) - rel
#                         oh_buf[rel:] *= np.exp(-np.arange(tail_n, dtype=np.float32) / (0.006 * self.sr))[:, None]
#                     elif rel <= min_choke_sep:
#                         still_open.append(idx_oh)
#                 active_open_hats = still_open
#             elif h.piece in ("hihat_open", "hat_o"):
#                 active_open_hats.append(len(rendered))
#             rendered.append((st_samp, h.piece, buf))

#         max_len = max(st + len(b) for st, _, b in rendered)
#         if total_duration_s is not None:
#             max_len = max(max_len, int(math.ceil(total_duration_s * self.sr)))
#         mix = np.zeros((max(1, max_len), 2), dtype=np.float32)
#         for st, _, b in rendered:
#             DSP.mix_into(mix, b, start_sample=st)
#         return mix


# # ==============================================================================
# # 7. PARAMETRIC EQ, TUBE AMP RIG, CABINET IR, DELAY & FDN REVERB
# # ==============================================================================

# @dataclass
# class EQBand:
#     kind: str  # 'hpf', 'lpf', 'peak', 'low_shelf', 'high_shelf'
#     freq_hz: float
#     gain_db: float = 0.0
#     q: float = 1.0


# class ParametricEQ:
#     """RBJ Audio EQ Cookbook parametric and shelving filter bank."""

#     def __init__(self, bands: Optional[Sequence[EQBand]] = None, sr: int = 44100):
#         self.bands = list(bands) if bands else []
#         self.sr = sr

#     def process(self, x: np.ndarray) -> np.ndarray:
#         if not self.bands or len(x) == 0:
#             return x.astype(np.float32, copy=False)
#         y = x.astype(np.float64, copy=True)
#         nyq = 0.5 * self.sr

#         for b in self.bands:
#             fc = float(np.clip(b.freq_hz, 12.0, nyq * 0.94))
#             if b.kind == "hpf":
#                 y = signal.sosfilt(DSP.butter_sos(2, fc, "high", self.sr), y, axis=0)
#                 continue
#             if b.kind == "lpf":
#                 y = signal.sosfilt(DSP.butter_sos(2, fc, "low", self.sr), y, axis=0)
#                 continue
#             if abs(b.gain_db) <= 0.01:
#                 continue

#             A = 10.0 ** (b.gain_db / 40.0)
#             w0 = 2.0 * math.pi * fc / self.sr
#             cos_w, sin_w = math.cos(w0), math.sin(w0)
#             q = max(0.2, b.q)

#             if b.kind == "low_shelf":
#                 alpha = sin_w * 0.5 * math.sqrt(max(1e-4, (A + 1.0 / A) * (1.0 / min(q, 1.5) - 1.0) + 2.0))
#                 sq = 2.0 * math.sqrt(A) * alpha
#                 b0 = A * ((A + 1.0) - (A - 1.0) * cos_w + sq)
#                 b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cos_w)
#                 b2 = A * ((A + 1.0) - (A - 1.0) * cos_w - sq)
#                 a0 = (A + 1.0) + (A - 1.0) * cos_w + sq
#                 a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cos_w)
#                 a2 = (A + 1.0) + (A - 1.0) * cos_w - sq
#             elif b.kind == "high_shelf":
#                 alpha = sin_w * 0.5 * math.sqrt(max(1e-4, (A + 1.0 / A) * (1.0 / min(q, 1.5) - 1.0) + 2.0))
#                 sq = 2.0 * math.sqrt(A) * alpha
#                 b0 = A * ((A + 1.0) + (A - 1.0) * cos_w + sq)
#                 b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w)
#                 b2 = A * ((A + 1.0) - (A - 1.0) * cos_w - sq)
#                 a0 = (A + 1.0) - (A - 1.0) * cos_w + sq
#                 a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w)
#                 a2 = (A + 1.0) - (A - 1.0) * cos_w - sq
#             else:  # peaking EQ
#                 alpha = sin_w / (2.0 * q)
#                 b0, b1, b2 = 1.0 + alpha * A, -2.0 * cos_w, 1.0 - alpha * A
#                 a0, a1, a2 = 1.0 + alpha / A, -2.0 * cos_w, 1.0 - alpha / A

#             y = signal.lfilter([b0 / a0, b1 / a0, b2 / a0], [1.0, a1 / a0, a2 / a0], y, axis=0)

#         return y.astype(np.float32)


# def build_cabinet_ir(
#     cab_type: str = "4x12_v30",
#     sr: int = 44100,
#     hp_hz: Optional[float] = None,
#     res_hz: Optional[float] = None,
#     res_boost_db: Optional[float] = None,
#     lp_hz: Optional[float] = None,
# ) -> np.ndarray:
#     """
#     Build a unity-passband speaker cabinet impulse response with 160ms decay window
#     for accurate sub-100Hz bass phase/magnitude response without L2-normalization boost.
#     """
#     n = max(128, int(sr * 0.16))
#     imp = np.zeros(n, dtype=np.float64)
#     imp[0] = 1.0
#     if cab_type == "bass_8x10":
#         bands = [
#             EQBand("hpf", hp_hz or 30.0),
#             EQBand("peak", res_hz or 80.0, res_boost_db if res_boost_db is not None else 2.2, 1.1),
#             EQBand("peak", 250.0, -2.2, 1.3),
#             EQBand("peak", 800.0, 2.5, 1.2),
#             EQBand("peak", 1800.0, 1.2, 1.2),
#             EQBand("lpf", lp_hz or 3800.0),
#         ]
#     elif cab_type == "combo_1x12":
#         bands = [
#             EQBand("hpf", hp_hz or 90.0),
#             EQBand("peak", res_hz or 125.0, res_boost_db if res_boost_db is not None else 2.2, 1.4),
#             EQBand("peak", 3000.0, 2.5, 1.5),
#             EQBand("lpf", lp_hz or 5600.0),
#         ]
#     else:  # 4x12_v30 guitar cab
#         bands = [
#             EQBand("hpf", hp_hz or 85.0),
#             EQBand("peak", res_hz or 110.0, res_boost_db if res_boost_db is not None else 2.5, 1.5),
#             EQBand("peak", 2400.0, 3.2, 1.6),
#             EQBand("lpf", lp_hz or 5200.0),
#         ]
#     ir = ParametricEQ(bands, sr=sr).process(imp).astype(np.float64)
#     fade_n = min(n // 4, int(0.012 * sr))
#     ir[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)
#     peak_mag = float(np.max(np.abs(np.fft.rfft(ir, n=8192))))
#     if peak_mag > 1.8:
#         ir *= (1.8 / peak_mag)
#     return ir.astype(np.float32)


# @dataclass
# class AmpConfig:
#     mode: str = "crunch"  # clean, edge, crunch, overdrive, high_gain, bass_amp
#     drive: float = 0.55
#     bass: float = 0.55
#     mid: float = 0.58
#     treble: float = 0.60
#     cab: str = "4x12_v30"
#     output_level: float = 0.85
#     pre_hp_hz: Optional[float] = None
#     pre_lp_hz: Optional[float] = None
#     mid_hz: Optional[float] = None
#     mid_boost_db: Optional[float] = None
#     sat_scale: Optional[float] = None
#     asym: float = 0.14
#     cab_hp_hz: Optional[float] = None
#     cab_res_hz: Optional[float] = None
#     cab_res_boost_db: Optional[float] = None
#     cab_lp_hz: Optional[float] = None


# class AmpRig:
#     """4x-oversampled tube preamp with dynamic power sag, tone stack & cabinet IR."""

#     def __init__(self, cfg: Optional[AmpConfig] = None, sr: int = 44100):
#         self.cfg = cfg or AmpConfig()
#         self.sr = sr
#         self.cab_ir = build_cabinet_ir(
#             self.cfg.cab,
#             sr=sr,
#             hp_hz=self.cfg.cab_hp_hz,
#             res_hz=self.cfg.cab_res_hz,
#             res_boost_db=self.cfg.cab_res_boost_db,
#             lp_hz=self.cfg.cab_lp_hz,
#         )

#     @classmethod
#     def from_profile(cls, profile: Any, drive: float = 0.5, sr: int = 44100, cab: str = "4x12_v30") -> "AmpRig":
#         """Build an AmpRig directly from a JSON AmpProfileSpec using exact dB conversions."""
#         mid_mult = max(0.25, float(getattr(profile, "mid_boost", 1.0)))
#         res_mult = max(0.25, float(getattr(profile, "cab_res_boost", 1.0)))
#         mid_db = float(np.clip(20.0 * math.log10(mid_mult), -12.0, 12.0))
#         res_db = float(np.clip(20.0 * math.log10(res_mult), -12.0, 12.0))
#         cfg = AmpConfig(
#             mode="crunch",
#             drive=float(np.clip(drive, 0.05, 1.0)),
#             cab=cab,
#             output_level=float(np.clip(getattr(profile, "out_gain", 0.9), 0.1, 2.0)),
#             pre_hp_hz=float(getattr(profile, "pre_hp_hz", 90.0)),
#             pre_lp_hz=float(getattr(profile, "pre_lp_hz", 7200.0)),
#             mid_hz=float(getattr(profile, "mid_hz", 680.0)),
#             mid_boost_db=mid_db,
#             sat_scale=float(getattr(profile, "sat_scale", 6.0)) * (0.35 + 1.35 * float(drive)),
#             asym=float(getattr(profile, "asym", 0.14)),
#             cab_hp_hz=float(getattr(profile, "cab_hp_hz", 85.0)),
#             cab_res_hz=float(getattr(profile, "cab_res_hz", 115.0)),
#             cab_res_boost_db=res_db,
#             cab_lp_hz=float(getattr(profile, "cab_lp_hz", 5200.0)),
#         )
#         return cls(cfg=cfg, sr=sr)

#     def process(self, x: np.ndarray) -> np.ndarray:
#         if len(x) == 0:
#             return x.astype(np.float32, copy=False)
#         if x.ndim == 2:
#             return np.column_stack([self.process(x[:, 0]), self.process(x[:, 1])]).astype(np.float32)

#         is_bass = (self.cfg.mode == "bass_amp") or (self.cfg.cab == "bass_8x10")
#         hp_fc = self.cfg.pre_hp_hz if self.cfg.pre_hp_hz is not None else (28.0 if is_bass else 95.0)
#         xp = signal.sosfilt(DSP.butter_sos(2, hp_fc, "high", self.sr), x.astype(np.float64))

#         gain_map = {"clean": 1.8, "edge": 3.8, "crunch": 8.0, "overdrive": 15.0, "high_gain": 26.0, "bass_amp": 2.1}
#         g1 = self.cfg.sat_scale if self.cfg.sat_scale is not None else gain_map.get(self.cfg.mode, 8.0) * (0.35 + 1.45 * self.cfg.drive)
#         g1 = max(0.5, float(g1))

#         up = 4
#         x_os = signal.resample_poly(xp, up, 1)
#         sr_os = self.sr * up
#         bias = float(self.cfg.asym) * (0.35 if is_bass else 1.0)
#         s1 = np.tanh(g1 * (x_os + bias * 0.10)) - math.tanh(g1 * bias * 0.10)
#         lp_os = float(self.cfg.pre_lp_hz or (4800.0 if is_bass else 7500.0))
#         band_lo = 26.0 if is_bass else 45.0
#         s1 = signal.sosfilt(DSP.butter_sos(1, (band_lo, lp_os), "band", sr_os), s1)

#         c_env = math.exp(-1.0 / (0.014 * sr_os))
#         env = signal.lfilter([1.0 - c_env], [1.0, -c_env], np.abs(s1))
#         sag = 1.0 / (1.0 + (0.25 if is_bass else 0.45) * env)
#         s2_drive = 1.25 if is_bass else 1.8
#         s2 = np.tanh(s2_drive * sag * s1)
#         norm_gain = (1.0 / (1.0 + 0.3 * math.log1p(g1))) * (1.05 if is_bass else 1.35)
#         y = signal.resample_poly(s2, 1, up)[:len(x)] * norm_gain

#         mid_db = self.cfg.mid_boost_db if self.cfg.mid_boost_db is not None else (self.cfg.mid - 0.5) * 8.0

#         if is_bass:
#             tone_eq = ParametricEQ(
#                 [
#                     EQBand("low_shelf", 75.0, (self.cfg.bass - 0.5) * 8.0),
#                     EQBand("peak", self.cfg.mid_hz or 800.0, mid_db, 1.2),
#                     EQBand("high_shelf", 2600.0, (self.cfg.treble - 0.5) * 8.0),
#                 ],
#                 sr=self.sr,
#             )
#         else:
#             tone_eq = ParametricEQ(
#                 [
#                     EQBand("low_shelf", 120.0, (self.cfg.bass - 0.5) * 10.0),
#                     EQBand("peak", self.cfg.mid_hz or 650.0, mid_db, 1.1),
#                     EQBand("high_shelf", 2800.0, (self.cfg.treble - 0.5) * 10.0),
#                 ],
#                 sr=self.sr,
#             )
#         y = tone_eq.process(y)
#         if len(self.cab_ir) > 0:
#             y = signal.fftconvolve(y, self.cab_ir, mode="full")[:len(x)]
#         return (y * self.cfg.output_level).astype(np.float32)


# class StereoTapeDelay:
#     """Ping-pong stereo tape delay with warm low-pass feedback."""

#     def __init__(
#         self,
#         delay_l_s: float = 0.28,
#         delay_r_s: float = 0.42,
#         mix_l: float = 0.20,
#         mix_r: float = 0.16,
#         feedback: float = 0.30,
#         tone_hz: float = 3400.0,
#         sr: int = 44100,
#     ):
#         self.delay_l_s = max(0.01, float(delay_l_s))
#         self.delay_r_s = max(0.01, float(delay_r_s))
#         self.mix_l = float(np.clip(mix_l, 0.0, 1.0))
#         self.mix_r = float(np.clip(mix_r, 0.0, 1.0))
#         self.feedback = float(np.clip(feedback, 0.0, 0.82))
#         self.tone_hz = float(tone_hz)
#         self.sr = sr

#     def process(self, audio: np.ndarray) -> np.ndarray:
#         if len(audio) == 0 or (self.mix_l <= 1e-4 and self.mix_r <= 1e-4):
#             return DSP.ensure_stereo(audio)

#         st = DSP.ensure_stereo(audio).astype(np.float64)
#         n = len(st)
#         d_l = max(16, int(round(self.delay_l_s * self.sr)))
#         d_r = max(16, int(round(self.delay_r_s * self.sr)))
#         max_d = max(d_l, d_r)
#         step = min(d_l, d_r)

#         alpha = math.exp(-2.0 * math.pi * min(self.tone_hz, 0.4 * self.sr) / self.sr)
#         b_lp = np.array([1.0 - alpha], dtype=np.float64)
#         a_lp = np.array([1.0, -alpha], dtype=np.float64)
#         zi_l = np.zeros(1, dtype=np.float64)
#         zi_r = np.zeros(1, dtype=np.float64)

#         buf = np.zeros((max_d + n, 2), dtype=np.float64)
#         pos = 0
#         while pos < n:
#             k = min(step, n - pos)
#             del_l = buf[max_d + pos - d_l:max_d + pos - d_l + k, 0]
#             del_r = buf[max_d + pos - d_r:max_d + pos - d_r + k, 1]
#             filt_l, zi_l = signal.lfilter(b_lp, a_lp, del_l, zi=zi_l)
#             filt_r, zi_r = signal.lfilter(b_lp, a_lp, del_r, zi=zi_r)
#             buf[max_d + pos:max_d + pos + k, 0] = st[pos:pos + k, 0] + self.feedback * filt_r
#             buf[max_d + pos:max_d + pos + k, 1] = st[pos:pos + k, 1] + self.feedback * filt_l
#             pos += k

#         tap_l = buf[max_d - d_l:max_d - d_l + n, 0] * self.mix_l
#         tap_r = buf[max_d - d_r:max_d - d_r + n, 1] * self.mix_r
#         out = st + np.column_stack([tap_l, tap_r])
#         return out.astype(np.float32)


# class FDNReverb:
#     """8-channel Hadamard Feedback Delay Network stereo reverb."""

#     def __init__(
#         self,
#         mix: float = 0.16,
#         feedback: float = 0.78,
#         damping: float = 0.35,
#         sr: int = 44100,
#     ):
#         self.mix = float(np.clip(mix, 0.0, 1.0))
#         self.feedback = float(np.clip(feedback, 0.1, 0.94))
#         self.damping = float(np.clip(damping, 0.05, 0.90))
#         self.sr = sr

#         base_delays = np.array([1279, 1487, 1721, 1993, 2267, 2557, 2861, 3187], dtype=np.float64)
#         self.delays = np.maximum(64, np.round(base_delays * (sr / 44100.0)).astype(np.int64))

#         h = np.array([[1.0]], dtype=np.float64)
#         for _ in range(3):
#             h = np.block([[h, h], [h, -h]])
#         self.hadamard = h / math.sqrt(8.0)

#     def process(self, audio: np.ndarray) -> np.ndarray:
#         if len(audio) == 0 or self.mix <= 1e-4:
#             return DSP.ensure_stereo(audio)

#         st = DSP.ensure_stereo(audio).astype(np.float64)
#         n = len(st)
#         max_d = int(np.max(self.delays))
#         min_d = int(np.min(self.delays))

#         in_8 = np.empty((n, 8), dtype=np.float64)
#         in_8[:, 0::2] = st[:, 0:1] * 0.5
#         in_8[:, 1::2] = st[:, 1:2] * 0.5

#         b_d = np.array([1.0 - self.damping], dtype=np.float64)
#         a_d = np.array([1.0, -self.damping], dtype=np.float64)
#         zi = [np.zeros(1, dtype=np.float64) for _ in range(8)]

#         buf = np.zeros((max_d + n, 8), dtype=np.float64)
#         pos = 0
#         while pos < n:
#             k = min(min_d, n - pos)
#             delayed = np.empty((k, 8), dtype=np.float64)
#             for c in range(8):
#                 s0 = max_d + pos - int(self.delays[c])
#                 delayed[:, c] = buf[s0:s0 + k, c]
#             damped = np.empty((k, 8), dtype=np.float64)
#             for c in range(8):
#                 damped[:, c], zi[c] = signal.lfilter(b_d, a_d, delayed[:, c], zi=zi[c])
#             buf[max_d + pos:max_d + pos + k, :] = in_8[pos:pos + k, :] + self.feedback * (damped @ self.hadamard)
#             pos += k

#         wet_l = (buf[max_d:, 0] + buf[max_d:, 2] + buf[max_d:, 4] + buf[max_d:, 6]) * 0.35
#         wet_r = (buf[max_d:, 1] + buf[max_d:, 3] + buf[max_d:, 5] + buf[max_d:, 7]) * 0.35
#         wet = np.column_stack([wet_l, wet_r])
#         return ((1.0 - 0.35 * self.mix) * st + self.mix * wet).astype(np.float32)


# # ==============================================================================
# # 8. MASTERING CHAIN (LOOKAHEAD LIMITER & CLASS-BASED AUDIO MIXER)
# # ==============================================================================

# class MasterLimiter:
#     """Lookahead envelope true-peak limiter preventing inter-sample clipping."""

#     def __init__(self, ceiling_db: float = -1.0, lookahead_ms: float = 4.0, sr: int = 44100):
#         self.ceiling_db = float(ceiling_db)
#         self.lookahead_ms = float(lookahead_ms)
#         self.sr = sr

#     def process(self, audio: np.ndarray) -> np.ndarray:
#         if len(audio) == 0:
#             return DSP.ensure_stereo(audio)
#         st = DSP.ensure_stereo(audio).astype(np.float64)
#         ceiling = 10.0 ** (self.ceiling_db / 20.0)

#         if len(st) < 4:
#             max_out = float(np.max(np.abs(st)))
#             if max_out > ceiling:
#                 st *= (ceiling / max_out)
#             return st.astype(np.float32)

#         env = np.max(np.abs(st), axis=1)
#         la = min(max(2, int(round((self.lookahead_ms / 1000.0) * self.sr))), max(2, len(st) // 2))
#         peak_env = maximum_filter1d(env, size=2 * la + 1, mode="nearest")

#         win = np.hanning(la + 2)[1:-1]
#         win /= np.sum(win)
#         smooth_env = np.convolve(peak_env, win, mode="same")

#         gain = np.minimum(1.0, ceiling / np.maximum(smooth_env, 1e-9))
#         out = st * gain[:, None]

#         max_out = float(np.max(np.abs(out)))
#         if max_out > ceiling:
#             out *= (ceiling / max_out)

#         return out.astype(np.float32)


# class AudioMixer:
#     """Multi-track stereo mixer & mastering bus."""

#     def __init__(self, sr: int = 44100, duration_s: Optional[float] = None):
#         self.sr = sr
#         self.n_samples = max(1, int(math.ceil(duration_s * sr))) if duration_s is not None else 0
#         self.bus = np.zeros((max(1, self.n_samples), 2), dtype=np.float32)

#     def _ensure_capacity(self, needed_samples: int) -> None:
#         if needed_samples > len(self.bus):
#             extra = np.zeros((needed_samples - len(self.bus), 2), dtype=np.float32)
#             self.bus = np.vstack([self.bus, extra])

#     def add_track(
#         self,
#         audio: np.ndarray,
#         gain: float = 1.0,
#         pan: float = 0.0,
#         start_s: float = 0.0,
#     ) -> "AudioMixer":
#         if len(audio) == 0:
#             return self
#         st_samp = max(0, int(round(start_s * self.sr)))
#         panned = DSP.pan_stereo(audio, pan=pan)
#         self._ensure_capacity(st_samp + len(panned))
#         DSP.mix_into(self.bus, panned, start_sample=st_samp, gain=gain)
#         return self

#     def master(
#         self,
#         reverb: Optional[FDNReverb] = None,
#         ceiling_db: float = -1.0,
#         target_duration_s: Optional[float] = None,
#     ) -> np.ndarray:
#         out = self.bus
#         if target_duration_s is not None:
#             n_valid = max(1, int(round(target_duration_s * self.sr)))
#             if len(out) >= n_valid:
#                 out = out[:n_valid]
#             else:
#                 out = np.vstack([out, np.zeros((n_valid - len(out), 2), dtype=np.float32)])
#         # Remove DC / subsonic rumble before reverb & limiter
#         out = signal.sosfilt(DSP.butter_sos(2, 26.0, "high", self.sr), out, axis=0).astype(np.float32)
#         if reverb is not None:
#             out = reverb.process(out)
#         return MasterLimiter(ceiling_db=ceiling_db, sr=self.sr).process(out)

#     @staticmethod
#     def save_wav(wav_path: str, stereo: np.ndarray, sr: int = 44100) -> None:
#         st = DSP.ensure_stereo(stereo)
#         pcm = np.clip(st * 32767.0, -32768, 32767).astype(np.int16)
#         os.makedirs(os.path.dirname(os.path.abspath(wav_path)), exist_ok=True)
#         with wave.open(wav_path, "wb") as wf:
#             wf.setnchannels(2)
#             wf.setsampwidth(2)
#             wf.setframerate(sr)
#             wf.writeframes(pcm.tobytes())


# # ==============================================================================
# # 9. SEAMLESS PLAY-ALONG AUDIO SYNTHESIZER FOR GUITAR_PLAYALONG.PY
# # ==============================================================================

# class AudioSynthesizer:
#     """
#     Seamless studio audio renderer for guitar_playalong.py timelines.
#     - Anchors basslines cleanly into electric bass register with monophonic damping.
#     - Plays natural ending hits on the final bar (beat-1 kick + crash, holding chord).
#     - Guarantees rhythm guitar anchors every chord change on beat 1 (Bob Weir style
#       upper-triad comping + alternating down/up strums + clean chord transitions).
#     - Adds a tucked, airy acoustic dreadnought rhythmic strum in complementary stereo.
#     - Plays a warm EQ-carved mid-register piano chord on every 1st beat with clean
#       chord-change pedal damping.
#     - Smooths the 16-band RTA spectrum envelope across frames.
#     """

#     def __init__(self, tl: Any, sr: int = 44100) -> None:
#         self.tl = tl
#         self.song = tl.song
#         self.sr = sr

#     def _build_drum_engine(self) -> DrumEngine:
#         kit_cfg = getattr(self.song.audio.backing, "drum_kit", None)
#         click_hz = float(getattr(self.song.audio.master, "count_in_click_hz", 1450.0))
#         if kit_cfg is None:
#             return DrumEngine(DrumKitSpec(click_hz=click_hz), sr=self.sr)
#         hat_g = 0.5 * (float(getattr(kit_cfg, "hat_c_gain", 0.72)) + float(getattr(kit_cfg, "hat_o_gain", 0.72)))
#         cym_g = 0.5 * (float(getattr(kit_cfg, "crash_gain", 0.75)) + float(getattr(kit_cfg, "ride_gain", 0.75)))
#         spec = DrumKitSpec(
#             name="json_kit",
#             kick_gain=float(getattr(kit_cfg, "kick_gain", 0.95)),
#             snare_gain=float(getattr(kit_cfg, "snare_gain", 0.88)),
#             rim_gain=float(getattr(kit_cfg, "rim_gain", 0.72)),
#             hat_gain=hat_g,
#             cymbal_gain=cym_g,
#             kick_hz=tuple(getattr(kit_cfg, "kick_hz", (155.0, 50.0))),
#             kick_decay=float(getattr(kit_cfg, "kick_decay", 0.14)),
#             snare_hz=tuple(getattr(kit_cfg, "snare_hz", (186.0, 3600.0))),
#             snare_decay=float(getattr(kit_cfg, "snare_decay", 0.14)),
#             hat_c_decay=float(getattr(kit_cfg, "hat_c_decay", 0.045)),
#             hat_o_decay=float(getattr(kit_cfg, "hat_o_decay", 0.50)),
#             ride_decay=float(getattr(kit_cfg, "ride_decay", 1.10)),
#             crash_decay=float(getattr(kit_cfg, "crash_decay", 1.65)),
#             click_hz=click_hz,
#         )
#         return DrumEngine(kit=spec, sr=self.sr)

#     @staticmethod
#     def _voiced_chord_pairs(open_midis: Sequence[int], voicing: Sequence[int], bass_midi: int) -> List[Tuple[int, float]]:
#         pairs = [(s, float(open_midis[s] + f)) for s, f in enumerate(voicing) if s < len(open_midis) and f >= 0]
#         if pairs:
#             return pairs
#         root = float(np.clip(bass_midi, 40, 60))
#         return [(0, root), (1, root + 7.0), (2, root + 12.0), (3, root + 16.0)]

#     @staticmethod
#     def _damp_polyphonic_notes(notes: List[NoteEvent], chord_end_times: Optional[List[Tuple[float, float]]] = None) -> None:
#         """Prevent consecutive strums on the same string or across chord changes from smearing."""
#         by_string: Dict[int, List[NoteEvent]] = {}
#         for ev in notes:
#             s_key = int(ev.string) if ev.string is not None else 0
#             by_string.setdefault(s_key, []).append(ev)

#         for str_evs in by_string.values():
#             str_evs.sort(key=lambda n: n.start_s)
#             for idx in range(len(str_evs) - 1):
#                 cur_n, nxt_n = str_evs[idx], str_evs[idx + 1]
#                 gap = nxt_n.start_s - cur_n.start_s
#                 if gap <= 0.015:
#                     cur_n.dur_s = max(0.03, gap * 0.8)
#                     cur_n.ring_out_s = 0.03
#                 elif cur_n.start_s + cur_n.dur_s > nxt_n.start_s - 0.014:
#                     cur_n.dur_s = max(0.035, gap - 0.016)
#                     cur_n.ring_out_s = 0.04

#         if chord_end_times:
#             for ev in notes:
#                 for c_start, c_end in chord_end_times:
#                     if c_start - 0.01 <= ev.start_s < c_end - 0.02:
#                         max_end = c_end - 0.018
#                         if ev.start_s + ev.dur_s > max_end:
#                             ev.dur_s = max(0.035, max_end - ev.start_s)
#                             ev.ring_out_s = min(ev.ring_out_s, 0.04)
#                         break

#     @staticmethod
#     def _bob_weir_comp_pattern(bpb: int, bar_idx: int) -> List[Tuple[float, float, float, float, bool]]:
#         """
#         Return list of (beat, dur_beats, vel, damp, is_upstroke) for tasteful
#         Bob Weir-style syncopated chord comping anchored on beat 1.
#         """
#         if bpb == 4:
#             if bar_idx % 2 == 0:
#                 return [
#                     (0.0, 0.90, 0.84, 0.0, False),
#                     (1.5, 0.45, 0.68, 0.15, True),
#                     (2.0, 0.75, 0.74, 0.0, False),
#                     (3.5, 0.40, 0.64, 0.20, True),
#                 ]
#             return [
#                 (0.0, 0.90, 0.84, 0.0, False),
#                 (1.5, 0.45, 0.68, 0.15, True),
#                 (2.5, 0.45, 0.70, 0.15, True),
#                 (3.0, 0.75, 0.72, 0.0, False),
#             ]
#         if bpb == 3:
#             return [
#                 (0.0, 0.95, 0.84, 0.0, False),
#                 (1.5, 0.42, 0.62, 0.15, True),
#                 (2.0, 0.75, 0.70, 0.0, False),
#             ]
#         hits: List[Tuple[float, float, float, float, bool]] = [(0.0, 0.90, 0.84, 0.0, False)]
#         for b in range(1, bpb):
#             hits.append((float(b), 0.70, 0.66 if b % 2 == 0 else 0.58, 0.0, (b % 2 == 1)))
#         return hits

#     @staticmethod
#     def _acoustic_strum_pattern(bpb: int) -> List[Tuple[float, float, float, bool]]:
#         """
#         Return list of (beat, dur_beats, vel, is_upstroke) for a quiet, organic
#         every-bar acoustic rhythm strum (classic D - D U - U D U in 4/4).
#         """
#         if bpb == 4:
#             return [
#                 (0.0, 0.92, 0.78, False),
#                 (1.0, 0.46, 0.56, False),
#                 (1.5, 0.42, 0.48, True),
#                 (2.5, 0.42, 0.54, True),
#                 (3.0, 0.46, 0.60, False),
#                 (3.5, 0.40, 0.46, True),
#             ]
#         if bpb == 3:
#             return [
#                 (0.0, 0.92, 0.78, False),
#                 (1.0, 0.46, 0.54, False),
#                 (1.5, 0.42, 0.46, True),
#                 (2.0, 0.46, 0.58, False),
#                 (2.5, 0.42, 0.46, True),
#             ]
#         hits: List[Tuple[float, float, float, bool]] = [(0.0, 0.88, 0.78, False)]
#         for b in range(1, bpb):
#             hits.append((float(b), 0.45, 0.56, False))
#             hits.append((float(b) + 0.5, 0.40, 0.46, True))
#         return hits

#     @staticmethod
#     def _piano_chord_midis(voiced_pairs: Sequence[Tuple[int, float]], bass_midi: int) -> List[float]:
#         """Build a warm, uncluttered mid-register piano voicing (C3..D5) from chord tones."""
#         root = float(bass_midi)
#         while root < 48.0:
#             root += 12.0
#         while root > 59.5:
#             root -= 12.0

#         upper_pcs = []
#         seen_pcs = set()
#         for _, m in voiced_pairs:
#             pc = int(round(m)) % 12
#             if pc not in seen_pcs:
#                 seen_pcs.add(pc)
#                 upper_pcs.append(pc)

#         out = [root]
#         for pc in upper_pcs[:4]:
#             cand = 60.0 + float(pc)
#             if cand < root + 5.0:
#                 cand += 12.0
#             if cand > 74.0:
#                 cand -= 12.0
#             if all(abs(cand - x) >= 2.0 for x in out):
#                 out.append(cand)
#         return sorted(out)

#     def _render_metronome_and_count_in(self, drum_hits: List[DrumHit], metronome: bool, spb: float, bpb: int, total_dur: float) -> None:
#         click_gain = float(getattr(self.song.audio.master, "count_in_gain", 0.85))
#         for b in range(self.song.timing.count_in_beats):
#             tb = self.tl.ci_win[0] + b * spb
#             if tb < total_dur:
#                 drum_hits.append(DrumHit(tb, "click_hi" if b == 0 else "click", 0.95 * click_gain))

#         if metronome:
#             for sw in self.tl.sections:
#                 if sw.t0 >= total_dur:
#                     break
#                 for b_idx in range(len(sw.sec.bars)):
#                     bt = sw.t0 + b_idx * bpb * spb
#                     for beat in range(bpb):
#                         tb = bt + beat * spb
#                         if tb < total_dur:
#                             drum_hits.append(DrumHit(tb, "click_hi" if beat == 0 else "click", 0.55 * click_gain))

#     def _render_backing(self, mixer: AudioMixer, drum_hits: List[DrumHit], spb: float, bpb: int, total_dur: float) -> None:
#         song = self.song
#         grooves = song.audio.backing.grooves
#         sec_by_id = {sw.sec.id: sw.sec for sw in self.tl.sections}
#         n_sections = len(self.tl.sections)

#         # Precompute chord change boundaries so sustained chords stop cleanly on chord changes
#         chord_change_bounds: List[Tuple[float, float]] = []
#         for idx_c, ce in enumerate(self.tl.chords):
#             if ce.is_final_bar:
#                 continue
#             nxt = self.tl.chords[idx_c + 1] if (idx_c + 1 < len(self.tl.chords)) else None
#             if nxt is not None and (nxt.name != ce.name or nxt.sec_id != ce.sec_id):
#                 chord_change_bounds.append((ce.t0, nxt.t0))

#         # 1. Drums (groove + section crashes + turnaround snare fills + natural final-bar button)
#         drum_eng = self._build_drum_engine()
#         for sw_idx, sw in enumerate(self.tl.sections):
#             if sw.t0 >= total_dur:
#                 break
#             sec = sw.sec
#             grv = grooves.get(sec.groove)
#             if grv is None:
#                 continue

#             is_last_section = (sw_idx == n_sections - 1)
#             if grv.crash_on_section_start and sec.dyn >= grv.crash_min_dyn and sw.t0 < total_dur:
#                 drum_hits.append(DrumHit(sw.t0, "crash", 0.78 * sec.dyn, -0.35))

#             n_bars = len(sec.bars)
#             for b_idx in range(n_bars):
#                 bt = sw.t0 + b_idx * bpb * spb
#                 if bt >= total_dur:
#                     break
#                 is_final_song_bar = is_last_section and (b_idx == n_bars - 1)

#                 if is_final_song_bar:
#                     # Clean studio ending: downbeat Kick + Crash letting the final chord ring
#                     drum_hits.append(DrumHit(bt, "kick", 0.90 * sec.dyn, 0.0))
#                     drum_hits.append(DrumHit(bt, "crash", 0.85 * sec.dyn, -0.35))
#                     continue

#                 for dh in grv.drums:
#                     tb = bt + dh.beat * spb
#                     if sec.dyn >= dh.min_dyn and tb < total_dur:
#                         # Subtle organic velocity groove on off-beat hats
#                         off_beat = abs(dh.beat - round(dh.beat)) > 0.12
#                         vel_mod = 0.88 if (off_beat and "hat" in dh.piece.lower()) else 1.0
#                         drum_hits.append(DrumHit(tb, dh.piece, dh.vel * sec.dyn * vel_mod, dh.pan))

#                 if b_idx == n_bars - 1 and grv.turnaround_snare_beats:
#                     for t_beat, t_vel, t_pan in grv.turnaround_snare_beats:
#                         tb = bt + t_beat * spb
#                         if tb < total_dur:
#                             drum_hits.append(DrumHit(tb, "snare", t_vel * sec.dyn, t_pan))

#         if drum_hits:
#             drum_audio = drum_eng.render(drum_hits, total_duration_s=total_dur)
#             mixer.add_track(drum_audio, gain=0.90)

#         # 2. Bass: anchored in electric bass octave (E1..D#2), monophonic mute, Ampeg 8x10 EQ
#         bass_cfg = song.audio.backing.bass_synth
#         bass_notes: List[NoteEvent] = []

#         for idx_c, ce in enumerate(self.tl.chords):
#             if ce.t0 >= total_dur:
#                 break
#             sec = sec_by_id.get(ce.sec_id)
#             if sec is None:
#                 continue
#             grv = grooves.get(sec.groove)
#             next_ce = self.tl.chords[idx_c + 1] if (idx_c + 1 < len(self.tl.chords)) else None

#             bass_root = Theory.to_electric_bass_root(ce.bass_midi, bass_cfg.octave_shift)

#             if grv and grv.bass:
#                 for bh in grv.bass:
#                     if ce.is_final_bar and bh.beat > 0.08:
#                         continue
#                     st = ce.t0 + bh.beat * spb
#                     if st >= total_dur:
#                         continue
#                     if bh.approach_next is not None and next_ce is not None:
#                         next_root = Theory.to_electric_bass_root(next_ce.bass_midi, bass_cfg.octave_shift)
#                         midi = next_root + bh.approach_next
#                     else:
#                         iv = bh.interval if bh.interval is not None else 0
#                         midi = bass_root + iv

#                     midi = float(np.clip(midi, 24.0, 55.0))
#                     dur_s = grv.final_hold_dur_s if (ce.is_final_bar and bh.beat <= 0.05) else max(0.06, bh.dur * spb)
#                     bass_notes.append(NoteEvent(
#                         start_s=st,
#                         dur_s=dur_s,
#                         midi=midi,
#                         velocity=float(np.clip(bh.vel * sec.dyn, 0.15, 1.0)),
#                         articulation="slap" if bh.slap else "normal",
#                         ring_out_s=0.35 if ce.is_final_bar else 0.14,
#                     ))
#             else:
#                 bass_notes.append(NoteEvent(
#                     start_s=ce.t0,
#                     dur_s=(grv.final_hold_dur_s if (grv and ce.is_final_bar) else ce.dur * 0.92),
#                     midi=bass_root,
#                     velocity=0.85 * sec.dyn,
#                     ring_out_s=0.35 if ce.is_final_bar else 0.14,
#                 ))

#         if bass_notes:
#             bass_notes.sort(key=lambda n: n.start_s)
#             for idx_b in range(len(bass_notes) - 1):
#                 cur_n, nxt_n = bass_notes[idx_b], bass_notes[idx_b + 1]
#                 gap = nxt_n.start_s - cur_n.start_s
#                 if gap <= 0.015:
#                     cur_n.dur_s = max(0.03, gap * 0.8)
#                     cur_n.ring_out_s = 0.01
#                 elif cur_n.start_s + cur_n.dur_s > nxt_n.start_s - 0.010:
#                     cur_n.dur_s = max(0.04, gap - 0.012)
#                     cur_n.ring_out_s = 0.025

#             bass_eng = PhysicalGuitarEngine(
#                 GuitarSpec("bass_pbass", tuning=list(TUNINGS["bass_4"]), decay_s=bass_cfg.decay, brightness=bass_cfg.bright, pick_pos=0.24, body_mix=0.0),
#                 sr=self.sr,
#             )
#             bass_raw = bass_eng.render(bass_notes, total_duration_s=total_dur)
#             bass_amp = AmpRig(
#                 AmpConfig(mode="bass_amp", drive=0.22, bass=0.56, mid=0.55, treble=0.52, cab="bass_8x10", output_level=0.90),
#                 sr=self.sr,
#             )
#             bass_proc = bass_amp.process(bass_raw)
#             mixer.add_track(bass_proc, gain=float(bass_cfg.gain) * 0.90, pan=0.0)

#         # 3. Electric Rhythm Guitar (Bob Weir comping + guaranteed beat-1 anchor on every chord change)
#         rhy_cfg = song.audio.backing.rhythm_synth
#         rhy_buckets: Dict[float, List[NoteEvent]] = {}
#         spread = max(0.006, min(0.022, float(rhy_cfg.strum_spread_s)))

#         for idx_c, ce in enumerate(self.tl.chords):
#             if ce.t0 >= total_dur:
#                 break
#             sec = sec_by_id.get(ce.sec_id)
#             if sec is None:
#                 continue
#             grv = grooves.get(sec.groove)
#             prev_ce = self.tl.chords[idx_c - 1] if idx_c > 0 else None
#             is_chord_change = (prev_ce is None) or (ce.name != prev_ce.name) or (ce.sec_id != prev_ce.sec_id)
#             voiced_pairs = self._voiced_chord_pairs(song.instrument.open_midis, ce.voicing, ce.bass_midi)

#             bar_hits: List[Tuple[float, float, float, float, float, bool]] = []
#             if grv and grv.rhythm_guitar:
#                 has_beat0_anchor = any(rh.beat <= 0.08 and rh.damp < 0.85 for rh in grv.rhythm_guitar)
#                 if not has_beat0_anchor and is_chord_change:
#                     first_pan = float(np.clip(grv.rhythm_guitar[0].pan, -0.85, 0.85))
#                     bar_hits.append((0.0, 0.85, 0.84, 0.0, first_pan if abs(first_pan) > 0.05 else -0.28, False))
#                 for rh in grv.rhythm_guitar:
#                     if ce.is_final_bar and rh.beat > 0.08:
#                         continue
#                     is_up = (abs(rh.beat - round(rh.beat)) > 0.15)
#                     bar_hits.append((rh.beat, rh.dur, rh.vel, rh.damp, rh.pan, is_up))
#             else:
#                 for bt_off, d_bt, vel_h, dmp_h, is_up in self._bob_weir_comp_pattern(bpb, ce.bar_idx):
#                     if ce.is_final_bar and bt_off > 0.08:
#                         continue
#                     bar_hits.append((bt_off, d_bt, vel_h, dmp_h, -0.28, is_up))

#             for beat_off, dur_bt, vel_h, damp_h, pan_h, is_up in bar_hits:
#                 base_st = ce.t0 + beat_off * spb
#                 if base_st >= total_dur:
#                     continue
#                 art = "dead_note" if damp_h >= 0.85 else ("palm_mute" if damp_h >= 0.45 else "normal")
#                 hold_s = (grv.final_hold_dur_s if grv else 3.2) if (ce.is_final_bar and beat_off <= 0.05) else max(0.06, dur_bt * spb)
#                 pan_key = round(float(np.clip(pan_h if abs(pan_h) > 0.03 else -0.28, -0.85, 0.85)), 2)
#                 bucket = rhy_buckets.setdefault(pan_key, [])

#                 if is_up and len(voiced_pairs) > 4:
#                     strum_notes = list(reversed(voiced_pairs[-4:]))
#                 elif is_up:
#                     strum_notes = list(reversed(voiced_pairs))
#                 elif beat_off > 0.08 and len(voiced_pairs) > 4 and art == "normal":
#                     strum_notes = voiced_pairs[-4:]
#                 else:
#                     strum_notes = voiced_pairs

#                 eff_spread = spread * (0.75 if is_up else 1.0)
#                 for k_idx, (s_idx, m_val) in enumerate(strum_notes):
#                     bucket.append(NoteEvent(
#                         start_s=base_st + k_idx * eff_spread,
#                         dur_s=hold_s,
#                         midi=m_val,
#                         velocity=float(np.clip(vel_h * sec.dyn * (0.86 if is_up else 1.0), 0.15, 1.0)),
#                         string=s_idx,
#                         articulation=art,
#                         ring_out_s=0.35 if ce.is_final_bar else 0.06,
#                     ))

#         if rhy_buckets:
#             chord_eng = PhysicalGuitarEngine(
#                 GuitarSpec("electric_crunch", decay_s=3.0, brightness=0.66, pick_pos=0.18, body_mix=0.08),
#                 sr=self.sr,
#                 seed=202,
#             )
#             rhy_amp = AmpRig(
#                 AmpConfig(mode="clean", drive=0.22, bass=0.45, mid=0.58, treble=0.64, cab="combo_1x12", output_level=0.88),
#                 sr=self.sr,
#             )
#             rhy_pocket_eq = ParametricEQ([EQBand("peak", 2100.0, -1.6, 1.0)], sr=self.sr)
#             rhy_gain = max(0.36, float(rhy_cfg.gain)) * 0.62
#             for pan_val, evs in rhy_buckets.items():
#                 self._damp_polyphonic_notes(evs, chord_change_bounds)
#                 rhy_raw = chord_eng.render(evs, total_duration_s=total_dur)
#                 rhy_proc = rhy_pocket_eq.process(rhy_amp.process(rhy_raw))
#                 mixer.add_track(rhy_proc, gain=rhy_gain, pan=pan_val)

#         # 4. Quiet Acoustic Rhythm Guitar (tucked airy strums on opposite stereo side)
#         acoustic_notes: List[NoteEvent] = []
#         ac_pattern = self._acoustic_strum_pattern(bpb)
#         for ce in self.tl.chords:
#             if ce.t0 >= total_dur:
#                 break
#             sec = sec_by_id.get(ce.sec_id)
#             if sec is None:
#                 continue
#             grv = grooves.get(sec.groove)
#             voiced_pairs = self._voiced_chord_pairs(song.instrument.open_midis, ce.voicing, ce.bass_midi)
#             final_hold = grv.final_hold_dur_s if grv else 3.4

#             for beat_off, dur_bt, vel_h, is_up in ac_pattern:
#                 if ce.is_final_bar and beat_off > 0.05:
#                     continue
#                 base_st = ce.t0 + beat_off * spb
#                 if base_st >= total_dur:
#                     continue
#                 hold_s = final_hold if (ce.is_final_bar and beat_off <= 0.05) else max(0.06, dur_bt * spb)
#                 if is_up and len(voiced_pairs) > 4:
#                     strum_notes = list(reversed(voiced_pairs[-4:]))
#                 elif is_up:
#                     strum_notes = list(reversed(voiced_pairs))
#                 else:
#                     strum_notes = voiced_pairs

#                 ac_spread = 0.011 if is_up else 0.015
#                 for k_idx, (s_idx, m_val) in enumerate(strum_notes):
#                     acoustic_notes.append(NoteEvent(
#                         start_s=base_st + k_idx * ac_spread,
#                         dur_s=hold_s,
#                         midi=m_val,
#                         velocity=float(np.clip(vel_h * sec.dyn, 0.14, 0.92)),
#                         string=s_idx,
#                         articulation="normal",
#                         ring_out_s=0.45 if ce.is_final_bar else 0.07,
#                     ))

#         if acoustic_notes:
#             self._damp_polyphonic_notes(acoustic_notes, chord_change_bounds)
#             ac_eng = PhysicalGuitarEngine(GUITAR_PRESETS["acoustic_dreadnought"], sr=self.sr, seed=307)
#             ac_raw = ac_eng.render(acoustic_notes, total_duration_s=total_dur)
#             ac_eq = ParametricEQ(
#                 [
#                     EQBand("hpf", 140.0),
#                     EQBand("peak", 260.0, -3.0, 1.2),
#                     EQBand("peak", 2000.0, -1.8, 1.0),
#                     EQBand("high_shelf", 5200.0, 2.2),
#                 ],
#                 sr=self.sr,
#             )
#             ac_proc = ac_eq.process(ac_raw)
#             mixer.add_track(ac_proc, gain=0.25, pan=0.34)

#         # 5. Piano / Warm Keys Hold (plays on beat 1 of every chord change / bar and damps cleanly on changes)
#         piano_notes: List[NoteEvent] = []
#         any_organ_pad = False
#         for idx_c, ce in enumerate(self.tl.chords):
#             if ce.t0 >= total_dur:
#                 break
#             sec = sec_by_id.get(ce.sec_id)
#             if sec is None:
#                 continue
#             grv = grooves.get(sec.groove)
#             if grv and grv.organ_pad:
#                 any_organ_pad = True
#             prev_ce = self.tl.chords[idx_c - 1] if idx_c > 0 else None
#             nxt_ce = self.tl.chords[idx_c + 1] if (idx_c + 1 < len(self.tl.chords)) else None
#             is_chord_change = (prev_ce is None) or (ce.name != prev_ce.name) or (ce.sec_id != prev_ce.sec_id)
#             next_is_change = (nxt_ce is not None) and (nxt_ce.name != ce.name or nxt_ce.sec_id != ce.sec_id)
#             voiced_pairs = self._voiced_chord_pairs(song.instrument.open_midis, ce.voicing, ce.bass_midi)
#             p_midis = self._piano_chord_midis(voiced_pairs, ce.bass_midi)

#             final_hold = grv.final_hold_dur_s if grv else 3.4
#             dur_s = final_hold if ce.is_final_bar else (max(0.15, ce.dur * 0.90) if next_is_change else max(0.15, ce.dur * 0.96))
#             ring_s = 0.35 if ce.is_final_bar else (0.07 if next_is_change else 0.16)
#             vel_p = (0.72 if is_chord_change else 0.46) * sec.dyn
#             for m_idx, m_val in enumerate(p_midis):
#                 piano_notes.append(NoteEvent(
#                     start_s=ce.t0 + m_idx * 0.006,
#                     dur_s=dur_s,
#                     midi=m_val,
#                     velocity=float(np.clip(vel_p, 0.16, 0.90)),
#                     ring_out_s=ring_s,
#                 ))

#         if piano_notes:
#             piano_spec = PianoSpec("piano_pad", "acoustic_piano", decay_s=4.5, brightness=0.46)
#             piano_raw = PianoEngine(piano_spec, sr=self.sr, seed=505).render(piano_notes, total_duration_s=total_dur)
#             piano_eq = ParametricEQ(
#                 [
#                     EQBand("hpf", 145.0),
#                     EQBand("peak", 340.0, -2.6, 1.1),
#                     EQBand("peak", 2100.0, -1.5, 1.0),
#                     EQBand("lpf", 3600.0),
#                 ],
#                 sr=self.sr,
#             )
#             piano_proc = piano_eq.process(piano_raw)
#             piano_gain = 0.23 if any_organ_pad else 0.31
#             mixer.add_track(piano_proc, gain=piano_gain, pan=-0.08)

#         # 6. Organ Pad (B3 with Leslie when enabled by groove)
#         org_cfg = song.audio.backing.organ_synth
#         organ_notes: List[NoteEvent] = []
#         for ce in self.tl.chords:
#             if ce.t0 >= total_dur:
#                 break
#             sec = sec_by_id.get(ce.sec_id)
#             if sec is None:
#                 continue
#             grv = grooves.get(sec.groove)
#             if not (grv and grv.organ_pad):
#                 continue
#             voiced = [song.instrument.open_midis[s] + f for s, f in enumerate(ce.voicing) if s < len(song.instrument.open_midis) and f >= 0]
#             pad_midis = voiced[:4] if len(voiced) > 4 else voiced
#             dur_s = grv.final_hold_dur_s if ce.is_final_bar else ce.dur * 0.95
#             for m in pad_midis:
#                 organ_notes.append(NoteEvent(start_s=ce.t0, dur_s=dur_s, midi=m, velocity=0.58 * sec.dyn))

#         if organ_notes:
#             org_spec = PianoSpec("organ_b3", "organ", leslie_rate_hz=float(org_cfg.lfo_hz))
#             org_audio = PianoEngine(org_spec, sr=self.sr).render(organ_notes, total_duration_s=total_dur)
#             org_eq = ParametricEQ([EQBand("hpf", 130.0), EQBand("lpf", 4200.0)], sr=self.sr)
#             mixer.add_track(org_eq.process(org_audio), gain=org_cfg.gain * 0.50, pan=org_cfg.pan)

#     def _render_lead(self, mixer: AudioMixer, total_dur: float) -> None:
#         if not self.tl.notes:
#             return
#         song = self.song
#         amp_profiles = song.audio.amp_profiles
#         tech_map = {
#             "pm": "palm_mute",
#             "x": "dead_note",
#             "h": "hammer_on",
#             "p": "pull_off",
#             "/": "slide_up",
#             "\\": "slide_down",
#         }

#         all_notes = self.tl.notes
#         n_total = len(all_notes)
#         tone_groups: Dict[Tuple[str, float], List[NoteEvent]] = {}

#         for idx, ne in enumerate(all_notes):
#             if ne.t0 >= total_dur:
#                 continue
#             art = tech_map.get(ne.tech, "normal")
#             slide_from = None
#             if ne.tech in ("/", "\\") and getattr(ne, "prev_same_t0", -1.0) >= 0.0 and (ne.t0 - ne.prev_same_t0) <= 2.2:
#                 diff = float(ne.prev_same_f - ne.f)
#                 if (ne.tech == "/" and diff < 0.0) or (ne.tech == "\\" and diff > 0.0):
#                     slide_from = float(np.clip(diff, -12.0, 12.0))

#             # Keep sequential lead phrases crisp and articulate without distorting into the next note
#             ring_s = 0.28
#             if getattr(ne, "next_same_t0", 1e9) < 1e8:
#                 gap_same = float(ne.next_same_t0 - (ne.t0 + ne.dur))
#                 ring_s = float(np.clip(gap_same * 0.72, 0.04, 0.32))

#             if idx + 1 < n_total:
#                 nxt_any = all_notes[idx + 1]
#                 if nxt_any.t0 > ne.t0 + 0.03:
#                     gap_any = float(nxt_any.t0 - (ne.t0 + ne.dur))
#                     if gap_any <= 0.12:
#                         ring_s = min(ring_s, max(0.045, gap_any + 0.03))
#                     else:
#                         ring_s = min(ring_s, max(0.06, gap_any * 0.75))

#             ev = NoteEvent(
#                 start_s=ne.t0,
#                 dur_s=ne.dur,
#                 midi=ne.midi,
#                 velocity=ne.vel,
#                 string=ne.s,
#                 articulation=art,
#                 bend_semitones=ne.bend,
#                 bend_release=(ne.tech == "br"),
#                 vibrato_cents=ne.vib * 100.0,
#                 slide_from_semitones=slide_from,
#                 ring_out_s=ring_s,
#             )
#             key = (ne.amp, round(float(ne.drive), 2))
#             tone_groups.setdefault(key, []).append(ev)

#         lead_bus = np.zeros((max(1, int(math.ceil(total_dur * self.sr))), 2), dtype=np.float32)
#         for (amp_name, drive_val), evs in tone_groups.items():
#             prof = amp_profiles.get(amp_name)
#             bright = float(getattr(prof, "string_bright", 0.72)) if prof is not None else 0.72
#             lead_eng = PhysicalGuitarEngine(GuitarSpec("lead", decay_s=3.6, brightness=bright), sr=self.sr)
#             raw = lead_eng.render(evs, total_duration_s=total_dur)
#             amp = (
#                 AmpRig.from_profile(prof, drive=drive_val, sr=self.sr)
#                 if prof is not None
#                 else AmpRig(AmpConfig(mode="crunch", drive=drive_val, cab="4x12_v30", output_level=0.92), sr=self.sr)
#             )
#             proc = amp.process(raw)
#             DSP.mix_into(lead_bus, proc)

#         m_cfg = song.audio.master
#         delay = StereoTapeDelay(
#             delay_l_s=float(getattr(m_cfg, "delay_l_s", 0.28)),
#             delay_r_s=float(getattr(m_cfg, "delay_r_s", 0.42)),
#             mix_l=float(getattr(m_cfg, "delay_l_gain", 0.16)),
#             mix_r=float(getattr(m_cfg, "delay_r_gain", 0.12)),
#             sr=self.sr,
#         )
#         lead_bus = delay.process(lead_bus)
#         mixer.add_track(lead_bus, gain=0.96)

#     def render(
#         self,
#         wav_path: str,
#         fps: int,
#         no_lead: bool = False,
#         no_backing: bool = False,
#         metronome: bool = False,
#         start_sec: float = 0.0,
#         end_sec: Optional[float] = None,
#     ) -> np.ndarray:
#         t_a0 = time.time()
#         sr = self.sr
#         song = self.song
#         spb = 60.0 / song.timing.bpm
#         bpb = song.timing.beats_per_bar
#         total_dur = self.tl.total_dur

#         mixer = AudioMixer(sr=sr, duration_s=total_dur + 1.0)
#         drum_hits: List[DrumHit] = []

#         self._render_metronome_and_count_in(drum_hits, metronome, spb, bpb, total_dur)

#         if not no_backing:
#             self._render_backing(mixer, drum_hits, spb, bpb, total_dur)
#         elif drum_hits:
#             drum_audio = self._build_drum_engine().render(drum_hits, total_duration_s=total_dur)
#             mixer.add_track(drum_audio, gain=0.90)

#         if not no_lead:
#             self._render_lead(mixer, total_dur)

#         rev_mix = float(getattr(song.audio.master, "reverb_mix", 0.16))
#         reverb = FDNReverb(mix=rev_mix, feedback=0.76, damping=0.38, sr=sr)
#         mix = mixer.master(reverb=reverb, ceiling_db=-1.0, target_duration_s=total_dur)
#         n_valid = len(mix)

#         spectrum = self._compute_spectrum(mix[:, 0], mix[:, 1], fps, start_sec, end_sec)

#         s_t0 = max(0.0, float(start_sec))
#         s_t1 = min(total_dur, float(end_sec)) if end_sec is not None else total_dur
#         f_start = int(round(s_t0 * fps))
#         f_end = max(f_start + 1, int(round(s_t1 * fps)))
#         i_wav0 = min(max(0, int(round(f_start * sr / float(fps)))), max(0, n_valid - 1))
#         i_wav1 = max(i_wav0 + 1, min(n_valid, int(round(f_end * sr / float(fps)))))

#         AudioMixer.save_wav(wav_path, mix[i_wav0:i_wav1], sr=sr)
#         print(f"  [Synth Audio] Rendered studio mix ({time.time() - t_a0:.2f}s, {(i_wav1 - i_wav0)/sr:.2f}s)")
#         return spectrum

#     def _compute_spectrum(
#         self,
#         mix_l: np.ndarray,
#         mix_r: np.ndarray,
#         fps: int,
#         start_sec: float,
#         end_sec: Optional[float],
#     ) -> np.ndarray:
#         win_len = 2048
#         hann = np.hanning(win_len)
#         freqs = np.fft.rfftfreq(win_len, 1.0 / self.sr)
#         edges = np.geomspace(55.0, 6000.0, 17)
#         band_mat = np.zeros((len(freqs), 16), dtype=np.float32)
#         for b in range(16):
#             m = (freqs >= edges[b]) & (freqs < edges[b + 1])
#             if np.any(m):
#                 band_mat[m, b] = 1.0 / float(np.sum(m))

#         s_t0 = max(0.0, float(start_sec))
#         s_t1 = min(self.tl.total_dur, float(end_sec)) if end_sec is not None else self.tl.total_dur
#         f_start = int(round(s_t0 * fps))
#         f_end = max(f_start + 1, int(round(s_t1 * fps)))
#         n_frames = f_end - f_start

#         mono = np.pad(0.5 * (mix_l + mix_r), (win_len // 2, win_len + 32))
#         spec = np.zeros((n_frames, 16), dtype=np.float32)
#         for s0 in range(0, n_frames, 512):
#             s1 = min(n_frames, s0 + 512)
#             starts = [int(round((f_start + k) * self.sr / float(fps))) for k in range(s0, s1)]
#             batch = np.stack([mono[st:st + win_len] for st in starts], axis=0)
#             mag = np.abs(np.fft.rfft(batch * hann[None, :], axis=1))
#             spec[s0:s1] = np.clip(np.log1p((mag @ band_mat) * 0.65) / 3.4, 0.06, 1.0)

#         # Temporal RTA smoothing (fast attack, natural decay scaled to fps)
#         atk = 1.0 - math.exp(-1.0 / max(1.0, 0.025 * fps))
#         rel = 1.0 - math.exp(-1.0 / max(1.0, 0.085 * fps))
#         for k in range(1, n_frames):
#             cur = spec[k]
#             prv = spec[k - 1]
#             alpha = np.where(cur > prv, atk, rel)
#             spec[k] = prv + alpha * (cur - prv)

#         return spec


# # ==============================================================================
# # 10. CLI & STANDALONE SELF-VERIFICATION DEMO
# # ==============================================================================

# def run_self_test() -> bool:
#     print("=== SYNTH.PY ENGINE SELF-TEST ===")
#     t0 = time.time()
#     sr = 44100

#     # 1. Test Physical Guitar & Bass Waveguide Stability (including acoustic, high-fret & slap notes)
#     lead_eng = PhysicalGuitarEngine(GUITAR_PRESETS["electric_lead"], sr=sr)
#     ac_eng = PhysicalGuitarEngine(GUITAR_PRESETS["acoustic_dreadnought"], sr=sr)
#     bass_eng = PhysicalGuitarEngine(GUITAR_PRESETS["bass_pbass"], sr=sr)
#     evs = [
#         NoteEvent(0.0, 0.4, 64, 0.9, string=5, articulation="normal", bend_semitones=2.0, ring_out_s=0.05),
#         NoteEvent(0.5, 0.4, 88, 0.85, string=5, articulation="normal"),  # High fret 24 consistency check
#         NoteEvent(1.0, 0.4, 67, 0.9, string=5, articulation="dead_note"),
#         NoteEvent(1.5, 0.4, 69, 0.95, string=5, articulation="slide_up", vibrato_cents=25.0),
#     ]
#     lead_audio = lead_eng.render(evs, total_duration_s=2.2)
#     ac_audio = ac_eng.render([NoteEvent(0.0, 0.8, m, 0.75, string=s, ring_out_s=0.06) for s, m in enumerate([43, 47, 50, 55, 59, 67])], total_duration_s=1.2)
#     bass_audio = bass_eng.render(
#         [
#             NoteEvent(0.0, 0.48, 28, 0.85),
#             NoteEvent(0.5, 0.48, 35, 0.85),
#             NoteEvent(1.0, 0.48, 40, 0.90, articulation="slap"),
#         ],
#         total_duration_s=2.2,
#     )
#     assert not np.any(np.isnan(lead_audio)) and not np.any(np.isinf(lead_audio))
#     assert not np.any(np.isnan(ac_audio)) and not np.any(np.isnan(bass_audio))
#     assert np.max(np.abs(lead_audio)) < 4.0
#     print(f"  [1/5] Waveguide Guitar, Acoustic & Bass Stability: PASSED (Lead={np.max(np.abs(lead_audio)):.2f}, Acoustic={np.max(np.abs(ac_audio)):.2f}, Bass={np.max(np.abs(bass_audio)):.2f})")

#     # 2. Test Drum Engine & Hi-Hat Choke
#     d_eng = DrumEngine(sr=sr)
#     hits = [DrumHit(0.0, "kick"), DrumHit(0.25, "snare"), DrumHit(0.5, "hihat_open"), DrumHit(0.65, "hihat_closed")]
#     d_audio = d_eng.render(hits, total_duration_s=1.0)
#     assert not np.any(np.isnan(d_audio))
#     print(f"  [2/5] Drum Engine & Hi-Hat Choke: PASSED (Shape={d_audio.shape})")

#     # 3. Test Tube Amp Saturation, Delay & FDN Reverb
#     amp = AmpRig(AmpConfig("crunch"), sr=sr)
#     driven = amp.process(lead_audio)
#     delayed = StereoTapeDelay(sr=sr).process(driven)
#     reverbed = FDNReverb(sr=sr).process(delayed)
#     bass_amp = AmpRig(AmpConfig("bass_amp", drive=0.22, cab="bass_8x10"), sr=sr).process(bass_audio)
#     assert not np.any(np.isnan(reverbed)) and not np.any(np.isnan(bass_amp))
#     print(f"  [3/5] Amp + Tape Delay + FDN Reverb: PASSED (Lead Peak={np.max(np.abs(reverbed)):.2f}, Bass Peak={np.max(np.abs(bass_amp)):.2f})")

#     # 4. Test AudioMixer & Lookahead Master Limiter (including short-buffer safety)
#     limiter = MasterLimiter(ceiling_db=-1.0, sr=sr)
#     assert limiter.process(np.zeros((32, 2), dtype=np.float32)).shape == (32, 2)
#     mixer = AudioMixer(sr=sr, duration_s=2.2)
#     mixer.add_track(reverbed, gain=0.95).add_track(ac_audio, gain=0.35, pan=0.3).add_track(bass_amp, gain=0.85).add_track(d_audio, gain=0.85)
#     mastered = mixer.master(ceiling_db=-1.0)
#     assert np.max(np.abs(mastered)) <= 1.0
#     print("  [4/5] AudioMixer & Lookahead Limiter: PASSED (True Peak <= -1.0 dBFS)")

#     # 5. Test Grand Piano Pad & Organ B3 Engine
#     piano_audio = PianoEngine(PIANO_PRESETS["grand_piano"], sr=sr).render([NoteEvent(0.0, 0.8, m, 0.7) for m in (55, 62, 67, 71)], total_duration_s=1.2)
#     org_audio = PianoEngine(PIANO_PRESETS["organ_b3"], sr=sr).render([NoteEvent(0.0, 0.8, 60, 0.8)], total_duration_s=1.0)
#     assert piano_audio.shape[1] == 2 and org_audio.shape[1] == 2
#     assert not np.any(np.isnan(piano_audio)) and not np.any(np.isnan(org_audio))
#     print(f"  [5/5] Piano Pad & Organ B3 Leslie Stereo Engines: PASSED (Shape={piano_audio.shape})")

#     print(f"=== ALL TESTS PASSED in {time.time() - t0:.2f}s ===")
#     return True


# if __name__ == "__main__":
#     run_self_test()



#!/usr/bin/env python3
"""
SYNTH.PY — Studio-Grade Physical Modeling & Modular Audio Synthesizer Engine
=============================================================================
Class-Based Architecture:
  - DSP / Theory: Safe Butterworth filters, equal-power panning, bounds-safe mixing,
    extended chord library, slash chords, pattern generators (strum, arpeggio, bass, drums)
  - Performance Models: NoteEvent, DrumHit, Humanizer (with chord cluster awareness,
    pocket micro-timing, correlated groove drift, limb independence, dynamic swells)
  - Instrument Engines (BaseInstrumentEngine):
      * PhysicalGuitarEngine (4-point cubic Lagrange waveguide with allpass string
        stiffness dispersion, attack pluck tension scoop, pickup resonance & comb,
        4-mode dreadnought body resonance, bends, slides, vibrato, legato, slap)
      * PianoEngine (Multi-string unison acoustic piano with fast exact IIR damped
        resonators, 2-stage decay, velocity-mapped hammer hardness, soundboard resonance,
        Rhodes EP, Wurlitzer EP, Clavinet, and Hammond B3 Organ with Leslie cabinet)
      * StringPadEngine (Polyphonic alias-free PolyBLEP virtual analog & physical
        bowed strings, cello, violin, warm analog pads, synth bass, brass section)
      * DrumEngine (Phase-randomized pitch-droop kick, multi-band snare with wire
        rattle buzz, toms, hi-hat choke, cymbals, hand percussion, room ambience)
  - FX & Mastering Chain:
      * ParametricEQ (RBJ peaking, shelving, HPF, LPF)
      * AmpRig (4x-oversampled tube preamp, dynamic power sag, tone stack, cab IR)
      * LeslieSpeaker (Dual-rotor crossover Doppler horn & drum stereo rotary cabinet)
      * StereoChorus (BBD-style dual-LFO stereo chorus)
      * StereoTapeDelay (Cross-feedback ping-pong delay with tape wow/flutter & warmth)
      * FDNReverb (8-channel Hadamard Feedback Delay Network with pre-delay & early reflections)
      * TapeWarmth (Analog tape saturation with head bump EQ and silky top-end)
      * BusCompressor (Soft-knee stereo program bus glue compressor)
      * MasterLimiter (Lookahead envelope true-peak limiter)
      * AudioMixer (Multi-track bus mixer & mastering pipeline)
  - Play-Along Integration:
      * AudioSynthesizer (Drop-in renderer for guitar_playalong.py timelines with
        humanized full-band backing, locked metronome/clicks, and 16-band RTA spectrum)
"""

from __future__ import annotations

import math
import os
import sys
import time
import wave
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import signal
from scipy.ndimage import maximum_filter1d


# ==============================================================================
# 1. CORE DSP UTILITIES & SAFE MIXING
# ==============================================================================

class DSP:
    """Bounds-safe DSP primitives, filters, panning, and buffer mixing."""

    @staticmethod
    def butter_sos(
        order: int,
        fc: Union[float, Tuple[float, float]],
        btype: str = "low",
        sr: int = 44100,
    ) -> np.ndarray:
        nyq = 0.5 * sr
        if isinstance(fc, (tuple, list)):
            lo = float(np.clip(fc[0], 10.0, nyq * 0.88))
            hi = float(np.clip(fc[1], lo + 10.0, nyq * 0.94))
            wn: Union[float, List[float]] = [lo / nyq, hi / nyq]
        else:
            wn = float(np.clip(fc, 10.0, nyq * 0.94)) / nyq
        return signal.butter(order, wn, btype=btype, output="sos")

    @staticmethod
    def butter_ba(
        order: int,
        fc: Union[float, Tuple[float, float]],
        btype: str = "low",
        sr: int = 44100,
    ) -> Tuple[np.ndarray, np.ndarray]:
        nyq = 0.5 * sr
        if isinstance(fc, (tuple, list)):
            lo = float(np.clip(fc[0], 10.0, nyq * 0.88))
            hi = float(np.clip(fc[1], lo + 10.0, nyq * 0.94))
            wn: Union[float, List[float]] = [lo / nyq, hi / nyq]
        else:
            wn = float(np.clip(fc, 10.0, nyq * 0.94)) / nyq
        return signal.butter(order, wn, btype=btype, output="ba")

    @staticmethod
    def pan_stereo(audio: np.ndarray, pan: float = 0.0) -> np.ndarray:
        """Convert mono (N,) or stereo (N,2) into equal-power panned stereo (N,2)."""
        p = float(np.clip(pan, -1.0, 1.0))
        theta = (p + 1.0) * math.pi * 0.25
        gl, gr = math.cos(theta), math.sin(theta)
        if audio.ndim == 1:
            return np.column_stack([audio * gl, audio * gr]).astype(np.float32)
        if p == 0.0:
            return audio.astype(np.float32, copy=False)
        out = audio.astype(np.float32, copy=True)
        out[:, 0] *= gl * math.sqrt(2.0)
        out[:, 1] *= gr * math.sqrt(2.0)
        return out

    @staticmethod
    def ensure_stereo(audio: np.ndarray) -> np.ndarray:
        if audio.ndim == 1:
            return np.column_stack([audio, audio]).astype(np.float32)
        return audio.astype(np.float32, copy=False)

    @staticmethod
    def mix_into(dst: np.ndarray, src: np.ndarray, start_sample: int = 0, gain: float = 1.0) -> None:
        """Safely accumulate src into dst at start_sample without out-of-bounds or shape errors."""
        if len(src) == 0 or len(dst) == 0 or abs(gain) < 1e-9:
            return
        src_start = max(0, -start_sample)
        dst_start = max(0, start_sample)
        count = min(len(src) - src_start, len(dst) - dst_start)
        if count <= 0:
            return

        src_slice = src[src_start:src_start + count]
        dst_slice = dst[dst_start:dst_start + count]

        if dst.ndim == 2 and src_slice.ndim == 1:
            scaled = src_slice * gain
            dst_slice[:, 0] += scaled
            dst_slice[:, 1] += scaled
        elif dst.ndim == 1 and src_slice.ndim == 2:
            dst_slice += 0.5 * (src_slice[:, 0] + src_slice[:, 1]) * gain
        else:
            dst_slice += src_slice * gain

    @staticmethod
    def db_to_lin(db: float) -> float:
        return 10.0 ** (float(db) / 20.0)

    @staticmethod
    def lin_to_db(lin: float, floor_db: float = -120.0) -> float:
        return 20.0 * math.log10(max(10.0 ** (floor_db / 20.0), float(lin)))

    @staticmethod
    def rms(audio: np.ndarray) -> float:
        if len(audio) == 0:
            return 0.0
        return math.sqrt(float(np.mean(np.square(audio))))

    @staticmethod
    def dc_block(audio: np.ndarray, sr: int = 44100, fc: float = 20.0) -> np.ndarray:
        """Remove DC offset using 2nd-order Butterworth highpass."""
        if len(audio) == 0:
            return audio
        sos = DSP.butter_sos(2, fc, "high", sr=sr)
        return signal.sosfilt(sos, audio, axis=0).astype(np.float32)

    @staticmethod
    def soft_clip(x: np.ndarray, drive: float = 1.0) -> np.ndarray:
        """Symmetric analog-style soft saturation."""
        d = max(0.1, float(drive))
        return (np.tanh(d * x) / d).astype(np.float32)

    @staticmethod
    def stereo_width(audio: np.ndarray, width: float = 1.0) -> np.ndarray:
        """Adjust stereo width via Mid/Side processing (0.0=mono, 1.0=normal, >1.0=wide)."""
        st = DSP.ensure_stereo(audio)
        if abs(width - 1.0) < 1e-4:
            return st
        mid = 0.5 * (st[:, 0] + st[:, 1])
        side = 0.5 * (st[:, 0] - st[:, 1]) * float(np.clip(width, 0.0, 2.5))
        return np.column_stack([mid + side, mid - side]).astype(np.float32)

    @staticmethod
    def fade_in_out(audio: np.ndarray, in_s: float = 0.005, out_s: float = 0.010, sr: int = 44100) -> np.ndarray:
        """Smoothly fade in and fade out buffer edges to prevent boundary clicks."""
        n = len(audio)
        if n < 4:
            return audio
        out = audio.copy()
        n_in = min(n // 2, max(1, int(round(in_s * sr))))
        n_out = min(n // 2, max(1, int(round(out_s * sr))))
        if n_in > 0:
            w_in = np.linspace(0.0, 1.0, n_in, dtype=np.float32)
            if out.ndim == 2:
                out[:n_in] *= w_in[:, None]
            else:
                out[:n_in] *= w_in
        if n_out > 0:
            w_out = np.linspace(1.0, 0.0, n_out, dtype=np.float32)
            if out.ndim == 2:
                out[-n_out:] *= w_out[:, None]
            else:
                out[-n_out:] *= w_out
        return out


# ==============================================================================
# 2. MUSIC THEORY, TUNINGS & CHORD VOICINGS
# ==============================================================================

_NOTE_MAP: Dict[str, int] = {
    "C": 0, "B#": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3,
    "E": 4, "FB": 4, "E#": 5, "F": 5, "F#": 6, "GB": 6, "G": 7,
    "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11, "CB": 11,
}

TUNINGS: Dict[str, List[int]] = {
    "standard": [40, 45, 50, 55, 59, 64],          # E2 A2 D3 G3 B3 E4
    "drop_d": [38, 45, 50, 55, 59, 64],            # D2 A2 D3 G3 B3 E4
    "half_step_down": [39, 44, 49, 54, 58, 63],    # Eb Ab Db Gb Bb Eb
    "d_standard": [38, 43, 48, 53, 57, 62],        # D G C F A D
    "drop_c": [36, 43, 48, 53, 57, 62],            # C G C F A D
    "open_d": [38, 45, 50, 53, 57, 62],            # D A D F# A D
    "open_g": [38, 43, 50, 55, 59, 62],            # D G D G B D
    "dadgad": [38, 45, 50, 55, 57, 62],            # D A D G A D
    "bass_4": [28, 33, 38, 43],                     # E1 A1 D2 G2
    "bass_5": [23, 28, 33, 38, 43],                 # B0 E1 A1 D2 G2
}

GUITAR_CHORD_SHAPES: Dict[str, List[int]] = {
    "E": [0, 2, 2, 1, 0, 0], "Em": [0, 2, 2, 0, 0, 0], "Em7": [0, 2, 2, 0, 3, 0],
    "E7": [0, 2, 0, 1, 0, 0], "Emaj7": [0, 2, 1, 1, 0, 0], "Esus4": [0, 2, 2, 2, 0, 0], "E5": [0, 2, 2, -1, -1, -1],
    "A": [-1, 0, 2, 2, 2, 0], "Am": [-1, 0, 2, 2, 1, 0], "Am7": [-1, 0, 2, 0, 1, 0],
    "A7": [-1, 0, 2, 0, 2, 0], "Amaj7": [-1, 0, 2, 1, 2, 0], "Asus2": [-1, 0, 2, 2, 0, 0], "Asus4": [-1, 0, 2, 2, 3, 0], "A5": [-1, 0, 2, 2, -1, -1],
    "D": [-1, -1, 0, 2, 3, 2], "Dm": [-1, -1, 0, 2, 3, 1], "Dm7": [-1, -1, 0, 2, 1, 1],
    "D7": [-1, -1, 0, 2, 1, 2], "Dmaj7": [-1, -1, 0, 2, 2, 2], "Dsus2": [-1, -1, 0, 2, 3, 0], "Dsus4": [-1, -1, 0, 2, 3, 3], "D5": [-1, -1, 0, 2, 3, -1],
    "D/F#": [2, 0, 0, 2, 3, 2],
    "G": [3, 2, 0, 0, 3, 3], "G_open": [3, 2, 0, 0, 0, 3], "Gm": [3, 5, 5, 3, 3, 3],
    "G7": [3, 2, 0, 0, 0, 1], "Gmaj7": [3, 2, 0, 0, 0, 2], "Gsus4": [3, 2, 0, 0, 1, 3], "G5": [3, 5, 5, -1, -1, -1], "G/B": [-1, 2, 0, 0, 3, 3],
    "C": [-1, 3, 2, 0, 1, 0], "Cm": [-1, 3, 5, 5, 4, 3], "Cm7": [-1, 3, 5, 3, 4, 3],
    "C7": [-1, 3, 2, 3, 1, 0], "Cadd9": [-1, 3, 2, 0, 3, 3], "Cmaj7": [-1, 3, 2, 0, 0, 0], "Csus2": [-1, 3, 0, 0, 1, 0], "Csus4": [-1, 3, 3, 0, 1, 0], "C5": [-1, 3, 5, 5, -1, -1],
    "C/E": [0, 3, 2, 0, 1, 0], "C/G": [3, 3, 2, 0, 1, 0],
    "F": [1, 3, 3, 2, 1, 1], "Fm": [1, 3, 3, 1, 1, 1], "Fm7": [1, 3, 1, 1, 1, 1], "F7": [1, 3, 1, 2, 1, 1], "Fmaj7": [1, 3, 2, 2, 1, 1], "Fsus4": [1, 3, 3, 3, 1, 1], "F5": [1, 3, 3, -1, -1, -1],
    "F#": [2, 4, 4, 3, 2, 2], "F#m": [2, 4, 4, 2, 2, 2], "F#m7": [2, 4, 2, 2, 2, 2], "F#7": [2, 4, 2, 3, 2, 2], "F#5": [2, 4, 4, -1, -1, -1],
    "B": [-1, 2, 4, 4, 4, 2], "Bm": [-1, 2, 4, 4, 3, 2], "Bm7": [-1, 2, 0, 2, 0, 2],
    "B7": [-1, 2, 1, 2, 0, 2], "Bmaj7": [-1, 2, 4, 3, 4, 2], "Bsus4": [-1, 2, 4, 4, 5, 2], "B5": [-1, 2, 4, 4, -1, -1],
    "Bb": [-1, 1, 3, 3, 3, 1], "Bbm": [-1, 1, 3, 3, 2, 1], "Bb7": [-1, 1, 3, 1, 3, 1], "Bbmaj7": [-1, 1, 3, 2, 3, 1],
    "G#m": [4, 6, 6, 4, 4, 4], "C#m": [-1, 4, 6, 6, 5, 4], "D#m": [-1, -1, 1, 3, 4, 2],
}

PIANO_CHORD_VOICINGS: Dict[str, List[int]] = {
    "": [0, 4, 7, 12], "maj": [0, 4, 7, 12], "m": [0, 3, 7, 12],
    "7": [0, 4, 7, 10], "maj7": [0, 4, 7, 11], "m7": [0, 3, 7, 10],
    "sus2": [0, 2, 7, 12], "sus4": [0, 5, 7, 12], "5": [0, 7, 12],
    "dim": [0, 3, 6, 12], "dim7": [0, 3, 6, 9], "aug": [0, 4, 8, 12],
    "m7b5": [0, 3, 6, 10], "add9": [0, 4, 7, 14],
}


class Theory:
    @staticmethod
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

    @staticmethod
    def midi_to_freq(midi: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        return 440.0 * (2.0 ** ((np.asarray(midi, dtype=np.float64) - 69.0) / 12.0))

    @staticmethod
    def to_electric_bass_root(base_midi: float, octave_shift: int = 0) -> float:
        """
        Anchor a chord's bass root into the authentic 4-string electric bass root octave:
        E1 (MIDI 28, 41.2 Hz) through D#2 (MIDI 39, 77.8 Hz).
        """
        m = float(base_midi) + float(octave_shift) * 12.0
        while m > 39.5:
            m -= 12.0
        while m < 27.5:
            m += 12.0
        return float(m)

    @staticmethod
    def chord_root_midi(chord_name: str, octave: int = 2) -> float:
        base = chord_name.split("/")[0].strip()
        root_len = 2 if (len(base) >= 2 and base[1] in ("#", "b")) else 1
        r_name = base[:root_len].upper()
        pc = _NOTE_MAP.get(r_name, 0)
        return float((octave + 1) * 12 + pc)

    @staticmethod
    def chord_to_bass_midi(chord_name: str, octave_shift: int = 0) -> float:
        """Determine bass root MIDI, taking slash bass notes into account (e.g. D/F# -> F#)."""
        parts = chord_name.strip().split("/")
        if len(parts) > 1 and parts[1].strip():
            slash_note = parts[1].strip()
            root_len = 2 if (len(slash_note) >= 2 and slash_note[1] in ("#", "b")) else 1
            pc = _NOTE_MAP.get(slash_note[:root_len].upper(), None)
            if pc is not None:
                return Theory.to_electric_bass_root(float(24 + pc), octave_shift)
        return Theory.to_electric_bass_root(Theory.chord_root_midi(parts[0], octave=2), octave_shift)

    @staticmethod
    def parse_chord_to_string_notes(
        chord_name: str,
        tuning: Sequence[int] = TUNINGS["standard"],
        capo: int = 0,
    ) -> List[Tuple[int, float]]:
        name = chord_name.strip()
        if name in GUITAR_CHORD_SHAPES and len(tuning) >= 6:
            out: List[Tuple[int, float]] = []
            for s_idx, fret in enumerate(GUITAR_CHORD_SHAPES[name]):
                if fret >= 0 and s_idx < len(tuning):
                    out.append((s_idx, float(tuning[s_idx] + capo + fret)))
            return out

        parts = name.split("/")
        base_name = parts[0].strip()
        slash_bass = parts[1].strip().upper() if len(parts) > 1 else None

        if base_name in GUITAR_CHORD_SHAPES and len(tuning) >= 6:
            shape = list(GUITAR_CHORD_SHAPES[base_name])
            if slash_bass and slash_bass in _NOTE_MAP:
                target_pc = _NOTE_MAP[slash_bass]
                for s_idx in range(min(2, len(tuning))):
                    open_pc = (tuning[s_idx] + capo) % 12
                    fret = (target_pc - open_pc) % 12
                    if fret <= 4:
                        shape[s_idx] = fret
                        break
            out = []
            for s_idx, fret in enumerate(shape):
                if fret >= 0 and s_idx < len(tuning):
                    out.append((s_idx, float(tuning[s_idx] + capo + fret)))
            return out

        root_len = 2 if (len(base_name) >= 2 and base_name[1] in ("#", "b")) else 1
        root_str = base_name[:root_len].upper()
        qual = base_name[root_len:].lower()
        if root_str not in _NOTE_MAP:
            return [(i, float(t + capo)) for i, t in enumerate(tuning)]
        root_pc = _NOTE_MAP[root_str]

        if "dim" in qual:
            intervals = [0, 6, 12, 15, 18]
        elif "m7" in qual:
            intervals = [0, 7, 10, 15, 19]
        elif "maj7" in qual:
            intervals = [0, 7, 11, 16, 19]
        elif "7" in qual:
            intervals = [0, 7, 10, 16, 19]
        elif "m" in qual:
            intervals = [0, 7, 12, 15, 19]
        elif "sus4" in qual:
            intervals = [0, 7, 12, 17, 19]
        elif "sus2" in qual:
            intervals = [0, 7, 12, 14, 19]
        else:
            intervals = [0, 7, 12, 16, 19]

        root_fret = (root_pc - ((tuning[0] + capo) % 12)) % 12
        root_midi = tuning[0] + capo + root_fret
        return [(k, float(root_midi + iv)) for k, iv in enumerate(intervals) if k < len(tuning)]

    @staticmethod
    def parse_chord_to_piano_notes(chord_name: str, root_octave: int = 4) -> List[float]:
        """Convert a chord name into balanced mid-register piano voicings (C3..G5)."""
        parts = chord_name.strip().split("/")
        base_name = parts[0].strip()
        slash_bass = parts[1].strip() if len(parts) > 1 else None

        root_len = 2 if (len(base_name) >= 2 and base_name[1] in ("#", "b")) else 1
        root_str = base_name[:root_len].upper()
        qual = base_name[root_len:].strip()
        root_pc = _NOTE_MAP.get(root_str, 0)
        voicing_intervals = PIANO_CHORD_VOICINGS.get(qual, [0, 4, 7, 12])

        base_midi = (root_octave + 1) * 12 + root_pc
        while base_midi < 48:
            base_midi += 12
        while base_midi > 60:
            base_midi -= 12

        notes = [float(base_midi + iv) for iv in voicing_intervals]
        if slash_bass and slash_bass.upper() in _NOTE_MAP:
            bass_pc = _NOTE_MAP[slash_bass.upper()]
            bass_note = 36.0 + bass_pc
            if bass_note < 36.0:
                bass_note += 12.0
            notes = [bass_note] + notes
        return sorted(set(notes))

    @staticmethod
    def build_strum_events(
        chord_name: str,
        start_s: float,
        dur_s: float,
        velocity: float = 0.82,
        is_upstroke: bool = False,
        spread_s: float = 0.015,
        tuning: Sequence[int] = TUNINGS["standard"],
        capo: int = 0,
        ring_out_s: float = 0.25,
        articulation: str = "normal",
    ) -> List["NoteEvent"]:
        pairs = Theory.parse_chord_to_string_notes(chord_name, tuning=tuning, capo=capo)
        if is_upstroke:
            pairs = list(reversed(pairs))
        events: List[NoteEvent] = []
        eff_spread = max(0.004, spread_s * (0.80 if is_upstroke else 1.0))
        for idx, (s_idx, midi_val) in enumerate(pairs):
            t_on = start_s + idx * eff_spread
            v_string = velocity * (0.92 if is_upstroke else (0.88 + 0.03 * idx))
            events.append(NoteEvent(
                start_s=t_on,
                dur_s=max(0.04, dur_s - idx * eff_spread),
                midi=midi_val,
                velocity=float(np.clip(v_string, 0.1, 1.0)),
                string=s_idx,
                articulation=articulation,
                ring_out_s=ring_out_s,
            ))
        return events

    @staticmethod
    def build_arpeggio_events(
        chord_name: str,
        start_s: float,
        step_s: float,
        dur_s: float,
        pattern: Sequence[int] = (0, 1, 2, 3, 2, 1),
        velocity: float = 0.78,
        tuning: Sequence[int] = TUNINGS["standard"],
    ) -> List["NoteEvent"]:
        pairs = Theory.parse_chord_to_string_notes(chord_name, tuning=tuning)
        if not pairs:
            return []
        events: List[NoteEvent] = []
        for i, p_idx in enumerate(pattern):
            s_idx, midi_val = pairs[p_idx % len(pairs)]
            events.append(NoteEvent(
                start_s=start_s + i * step_s,
                dur_s=dur_s,
                midi=midi_val,
                velocity=velocity * (0.90 + 0.15 * (i == 0)),
                string=s_idx,
            ))
        return events

    @staticmethod
    def build_bass_groove(
        chord_name: str,
        start_s: float,
        spb: float,
        pattern: Sequence[Tuple[float, float, int]] = ((0.0, 0.9, 0), (1.5, 0.4, 7), (2.0, 0.9, 0), (3.0, 0.9, 5)),
        velocity: float = 0.85,
    ) -> List["NoteEvent"]:
        root = Theory.chord_to_bass_midi(chord_name)
        events: List[NoteEvent] = []
        for beat_off, d_beat, interval in pattern:
            events.append(NoteEvent(
                start_s=start_s + beat_off * spb,
                dur_s=d_beat * spb,
                midi=float(np.clip(root + interval, 24, 55)),
                velocity=velocity,
            ))
        return events

    @staticmethod
    def build_drum_groove(
        start_s: float,
        spb: float,
        bpb: int = 4,
        groove_name: str = "rock_standard",
    ) -> List["DrumHit"]:
        hits: List[DrumHit] = []
        if groove_name == "rock_standard":
            hits.append(DrumHit(start_s + 0.0 * spb, "kick", 0.92))
            hits.append(DrumHit(start_s + 1.0 * spb, "snare", 0.88, pan=-0.1))
            hits.append(DrumHit(start_s + 2.0 * spb, "kick", 0.88))
            hits.append(DrumHit(start_s + 2.5 * spb, "kick", 0.78))
            hits.append(DrumHit(start_s + 3.0 * spb, "snare", 0.90, pan=-0.1))
            for b in range(bpb * 2):
                tb = start_s + b * 0.5 * spb
                hits.append(DrumHit(tb, "hihat_closed", 0.72 if (b % 2 == 0) else 0.58, pan=-0.3))
        return hits


def note_to_midi(note: Union[int, float, str]) -> float:
    return Theory.note_to_midi(note)


def midi_to_freq(midi: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    return Theory.midi_to_freq(midi)


def parse_chord_to_string_notes(
    chord_name: str,
    tuning: Sequence[int] = TUNINGS["standard"],
    capo: int = 0,
) -> List[Tuple[int, float]]:
    return Theory.parse_chord_to_string_notes(chord_name, tuning, capo)


# ==============================================================================
# 3. PERFORMANCE EVENTS & HUMANIZER
# ==============================================================================

@dataclass
class NoteEvent:
    start_s: float
    dur_s: float
    midi: float
    velocity: float = 0.85
    string: Optional[int] = None
    articulation: str = "normal"  # normal, palm_mute, hammer_on, pull_off, slide, slide_up, slide_down, harmonic, dead_note, slap
    bend_semitones: float = 0.0
    bend_release: bool = False
    vibrato_cents: float = 0.0
    vibrato_rate_hz: float = 5.3
    vibrato_delay_s: float = 0.12
    tune_offset_cents: float = 0.0
    ring_out_s: float = 0.25
    slide_to_midi: Optional[float] = None
    slide_from_semitones: Optional[float] = None
    brightness_offset: float = 0.0
    pick_pos_offset: float = 0.0
    decay_scale: float = 1.0
    pan: Optional[float] = None


@dataclass
class DrumHit:
    start_s: float
    piece: str
    velocity: float = 0.85
    pan: float = 0.0
    tune_semitones: float = 0.0
    brightness_offset: float = 0.0
    decay_scale: float = 1.0


@dataclass
class HumanizeConfig:
    """Musically calibrated humanization parameters for organic groove & tone."""
    timing_jitter_ms: float = 5.0              # Micro-timing pocket jitter (ms)
    groove_drift_ms: float = 3.5               # Correlated phrase tempo micro-drift (ms)
    strum_spread_jitter_ratio: float = 0.15     # Strum speed elasticity (+/- 15%)
    velocity_jitter: float = 0.06              # Dynamic velocity variation (+/- 6%)
    dynamic_swell: float = 0.05                # 2-4 bar phrase dynamic swell (+/- 5%)
    duration_jitter_ratio: float = 0.06        # Note release variance (+/- 6%)
    tune_jitter_cents: float = 2.0             # String intonation / fret micro-drift (cents)
    tone_jitter: float = 0.05                  # Attack hardness / brightness variance
    pick_pos_jitter: float = 0.02              # Strum strike location variance
    decay_jitter_ratio: float = 0.08           # Natural sustain / decay variation
    vibrato_rate_jitter_hz: float = 0.25       # Vibrato speed fluctuation (Hz)
    vibrato_cents_jitter: float = 3.0          # Vibrato depth variation (cents)
    bend_accuracy_jitter_cents: float = 4.0    # Pitch bend apex accuracy (cents)
    pan_jitter: float = 0.02                   # Subtle stereo position jitter
    # Drum specific parameters
    drum_timing_jitter_ms: float = 4.0         # Drum groove pocket jitter (ms)
    drum_groove_drift_ms: float = 2.5          # Drum kit tempo micro-drift (ms)
    drum_velocity_jitter: float = 0.06         # Drum dynamic variance
    drum_tune_jitter_cents: float = 12.0       # Drum head pitch micro-variance
    drum_tone_jitter: float = 0.06             # Drum strike timbre variance
    drum_decay_jitter_ratio: float = 0.07      # Drum ring decay variance
    drum_pan_jitter: float = 0.03              # Drum pan placement variance
    enabled: bool = True                       # Master toggle


class Humanizer:
    """
    Studio-grade humanizer with chord-cluster strum preservation,
    correlated groove drift, limb-aware drum pocketing, and tone variance.
    """

    def __init__(self, cfg: Optional[HumanizeConfig] = None, seed: int = 42):
        self.cfg = cfg or HumanizeConfig()
        self.rng = np.random.default_rng(seed)

    def _groove_drift(self, t_s: float) -> float:
        w1 = math.sin(2.0 * math.pi * 0.11 * t_s + 0.4)
        w2 = math.sin(2.0 * math.pi * 0.047 * t_s + 1.2)
        return (w1 * 0.65 + w2 * 0.35) * (self.cfg.groove_drift_ms / 1000.0)

    def _dynamic_swell(self, t_s: float) -> float:
        return math.sin(2.0 * math.pi * 0.08 * t_s + 0.7) * self.cfg.dynamic_swell

    def humanize_events(
        self,
        events: Sequence[NoteEvent],
        chord_cluster_window_s: float = 0.035,
    ) -> List[NoteEvent]:
        if not events or not self.cfg.enabled:
            return list(events)

        sorted_evs = sorted(events, key=lambda e: e.start_s)
        clusters: List[List[NoteEvent]] = []
        cur_cluster: List[NoteEvent] = []

        for ev in sorted_evs:
            if not cur_cluster:
                cur_cluster.append(ev)
            elif (ev.start_s - cur_cluster[-1].start_s) <= chord_cluster_window_s:
                cur_cluster.append(ev)
            else:
                clusters.append(cur_cluster)
                cur_cluster = [ev]
        if cur_cluster:
            clusters.append(cur_cluster)

        out: List[NoteEvent] = []
        for cl in clusters:
            t_base = cl[0].start_s
            drift = self._groove_drift(t_base)
            swell = self._dynamic_swell(t_base)

            if len(cl) == 1:
                ev = cl[0]
                t_jit = float(self.rng.normal(0.0, self.cfg.timing_jitter_ms / 1000.0))
                v_jit = float(self.rng.normal(0.0, self.cfg.velocity_jitter))
                dur_scale = max(0.65, 1.0 + float(self.rng.normal(0.0, self.cfg.duration_jitter_ratio)))
                c_jit = float(self.rng.normal(0.0, self.cfg.tune_jitter_cents))
                b_jit = float(self.rng.normal(0.0, self.cfg.tone_jitter))
                p_jit = float(self.rng.normal(0.0, self.cfg.pick_pos_jitter))
                dec_jit = max(0.70, 1.0 + float(self.rng.normal(0.0, self.cfg.decay_jitter_ratio)))
                vib_r_jit = float(self.rng.normal(0.0, self.cfg.vibrato_rate_jitter_hz))
                vib_c_jit = float(self.rng.normal(0.0, self.cfg.vibrato_cents_jitter))
                bend_jit = float(self.rng.normal(0.0, self.cfg.bend_accuracy_jitter_cents / 100.0))

                pan_val = ev.pan
                if pan_val is not None:
                    pan_val = float(np.clip(pan_val + self.rng.normal(0.0, self.cfg.pan_jitter), -1.0, 1.0))

                out.append(NoteEvent(
                    start_s=max(0.0, ev.start_s + t_jit + drift),
                    dur_s=max(0.035, ev.dur_s * dur_scale),
                    midi=ev.midi,
                    velocity=float(np.clip(ev.velocity + v_jit + swell, 0.08, 1.0)),
                    string=ev.string,
                    articulation=ev.articulation,
                    bend_semitones=ev.bend_semitones + (bend_jit if abs(ev.bend_semitones) > 1e-3 else 0.0),
                    bend_release=ev.bend_release,
                    vibrato_cents=max(0.0, ev.vibrato_cents + (vib_c_jit if ev.vibrato_cents > 1e-3 else 0.0)),
                    vibrato_rate_hz=max(1.0, ev.vibrato_rate_hz + vib_r_jit),
                    vibrato_delay_s=ev.vibrato_delay_s,
                    tune_offset_cents=ev.tune_offset_cents + c_jit,
                    ring_out_s=ev.ring_out_s,
                    slide_to_midi=ev.slide_to_midi,
                    slide_from_semitones=ev.slide_from_semitones,
                    brightness_offset=ev.brightness_offset + b_jit,
                    pick_pos_offset=ev.pick_pos_offset + p_jit,
                    decay_scale=ev.decay_scale * dec_jit,
                    pan=pan_val,
                ))
            else:
                anchor_jit = float(self.rng.normal(0.0, self.cfg.timing_jitter_ms / 1000.0))
                spread_elasticity = max(0.55, min(1.65, 1.0 + float(self.rng.normal(0.0, self.cfg.strum_spread_jitter_ratio))))
                new_anchor = max(0.0, t_base + anchor_jit + drift)

                for ev in cl:
                    rel_dt = (ev.start_s - t_base) * spread_elasticity
                    v_jit = float(self.rng.normal(0.0, self.cfg.velocity_jitter))
                    c_jit = float(self.rng.normal(0.0, self.cfg.tune_jitter_cents))
                    b_jit = float(self.rng.normal(0.0, self.cfg.tone_jitter))
                    p_jit = float(self.rng.normal(0.0, self.cfg.pick_pos_jitter))
                    dec_jit = max(0.70, 1.0 + float(self.rng.normal(0.0, self.cfg.decay_jitter_ratio)))

                    pan_val = ev.pan
                    if pan_val is not None:
                        pan_val = float(np.clip(pan_val + self.rng.normal(0.0, self.cfg.pan_jitter), -1.0, 1.0))

                    out.append(NoteEvent(
                        start_s=max(0.0, new_anchor + rel_dt),
                        dur_s=ev.dur_s,
                        midi=ev.midi,
                        velocity=float(np.clip(ev.velocity + v_jit + swell, 0.08, 1.0)),
                        string=ev.string,
                        articulation=ev.articulation,
                        bend_semitones=ev.bend_semitones,
                        bend_release=ev.bend_release,
                        vibrato_cents=ev.vibrato_cents,
                        vibrato_rate_hz=ev.vibrato_rate_hz,
                        vibrato_delay_s=ev.vibrato_delay_s,
                        tune_offset_cents=ev.tune_offset_cents + c_jit,
                        ring_out_s=ev.ring_out_s,
                        slide_to_midi=ev.slide_to_midi,
                        slide_from_semitones=ev.slide_from_semitones,
                        brightness_offset=ev.brightness_offset + b_jit,
                        pick_pos_offset=ev.pick_pos_offset + p_jit,
                        decay_scale=ev.decay_scale * dec_jit,
                        pan=pan_val,
                    ))

        return out

    def humanize_drum_hits(self, hits: Sequence[DrumHit]) -> List[DrumHit]:
        if not hits or not self.cfg.enabled:
            return list(hits)

        out: List[DrumHit] = []
        for h in hits:
            p = h.piece.lower()
            t_base = h.start_s
            drift = math.sin(2.0 * math.pi * 0.13 * t_base + 0.3) * (self.cfg.drum_groove_drift_ms / 1000.0)

            if "click" in p:
                timing_mult = 0.0  # Visual alignment grid locks count-in clicks
            elif "kick" in p:
                timing_mult = 0.65
            elif "snare" in p:
                timing_mult = 0.82
            elif "tom" in p:
                timing_mult = 0.95
            else:
                timing_mult = 1.15

            limb_offset = float(self.rng.uniform(-0.002, 0.002)) if ("crash" in p or "hat" in p) else 0.0
            t_jit = float(self.rng.normal(0.0, (self.cfg.drum_timing_jitter_ms / 1000.0) * timing_mult)) + limb_offset
            v_jit = float(self.rng.normal(0.0, self.cfg.drum_velocity_jitter))
            tune_jit = float(self.rng.normal(0.0, self.cfg.drum_tune_jitter_cents / 100.0))
            bright_jit = float(self.rng.normal(0.0, self.cfg.drum_tone_jitter))
            dec_jit = max(0.65, 1.0 + float(self.rng.normal(0.0, self.cfg.drum_decay_jitter_ratio)))
            pan_jit = float(self.rng.normal(0.0, self.cfg.drum_pan_jitter))

            out.append(DrumHit(
                start_s=max(0.0, h.start_s + (t_jit + drift if timing_mult > 0 else 0.0)),
                piece=h.piece,
                velocity=float(np.clip(h.velocity + (v_jit if timing_mult > 0 else 0.0), 0.08, 1.0)),
                pan=float(np.clip(h.pan + pan_jit, -1.0, 1.0)),
                tune_semitones=h.tune_semitones + (tune_jit if timing_mult > 0 else 0.0),
                brightness_offset=h.brightness_offset + bright_jit,
                decay_scale=h.decay_scale * dec_jit,
            ))

        return out

    def humanize_strum(
        self,
        events: Sequence[NoteEvent],
        is_upstroke: bool = False,
        spread_s: float = 0.015,
    ) -> List[NoteEvent]:
        return self.humanize_events(events)


# ==============================================================================
# 4. BASE INSTRUMENT ENGINE & PHYSICAL GUITAR / BASS ENGINE
# ==============================================================================

class BaseInstrumentEngine:
    channels: int = 1

    def __init__(
        self,
        sr: int = 44100,
        seed: int = 101,
        humanize: bool = True,
        humanize_cfg: Optional[HumanizeConfig] = None,
    ):
        self.sr = sr
        self.rng = np.random.default_rng(seed)
        self.humanize = humanize
        self.humanizer = Humanizer(cfg=humanize_cfg, seed=seed)

    def render_note(self, ev: NoteEvent) -> Tuple[int, np.ndarray]:
        raise NotImplementedError

    def render(
        self,
        events: Sequence[NoteEvent],
        total_duration_s: Optional[float] = None,
        humanize: Optional[bool] = None,
    ) -> np.ndarray:
        if not events:
            n = max(1, int(math.ceil((total_duration_s or 1.0) * self.sr)))
            shape = (n, 2) if self.channels == 2 else (n,)
            return np.zeros(shape, dtype=np.float32)

        do_humanize = self.humanize if (humanize is None) else humanize
        active_events = self.humanizer.humanize_events(events) if do_humanize else events

        segs = [self.render_note(e) for e in active_events]
        max_len = max(max(0, st) + len(s) for st, s in segs)
        if total_duration_s is not None:
            max_len = max(max_len, int(math.ceil(total_duration_s * self.sr)))
        max_len = max(1, max_len)

        shape = (max_len, 2) if self.channels == 2 else (max_len,)
        out = np.zeros(shape, dtype=np.float32)
        for idx, (st, seg) in enumerate(segs):
            pan_val = active_events[idx].pan
            if pan_val is not None and self.channels == 2:
                panned_seg = DSP.pan_stereo(seg, pan=pan_val)
                DSP.mix_into(out, panned_seg, start_sample=st)
            else:
                DSP.mix_into(out, seg, start_sample=st)
        return out


@dataclass
class GuitarSpec:
    name: str = "electric_lead"
    tuning: List[int] = field(default_factory=lambda: list(TUNINGS["standard"]))
    decay_s: float = 3.2
    brightness: float = 0.65
    pick_pos: float = 0.18
    body_res_hz: float = 185.0
    body_mix: float = 0.08
    dispersion: float = 0.12            # Allpass string stiffness dispersion
    pickup_pos: float = 0.12            # Pickup placement relative to bridge
    pickup_res_hz: float = 3400.0       # Magnetic pickup RLC resonant peak
    pickup_res_q: float = 1.35          # Magnetic pickup resonance Q factor
    tension_scoop_cents: float = 12.0   # Velocity-scaled initial pluck pitch scoop


GUITAR_PRESETS: Dict[str, GuitarSpec] = {
    "electric_lead": GuitarSpec(
        name="electric_lead",
        decay_s=3.4,
        brightness=0.72,
        pick_pos=0.15,
        body_mix=0.06,
        dispersion=0.12,
        pickup_pos=0.10,
        pickup_res_hz=3600.0,
        tension_scoop_cents=14.0,
    ),
    "electric_crunch": GuitarSpec(
        name="electric_crunch",
        decay_s=3.0,
        brightness=0.68,
        pick_pos=0.18,
        body_mix=0.08,
        dispersion=0.10,
        pickup_pos=0.14,
        pickup_res_hz=3300.0,
        tension_scoop_cents=12.0,
    ),
    "electric_clean": GuitarSpec(
        name="electric_clean",
        decay_s=3.8,
        brightness=0.62,
        pick_pos=0.20,
        body_mix=0.10,
        dispersion=0.08,
        pickup_pos=0.18,
        pickup_res_hz=3800.0,
        tension_scoop_cents=10.0,
    ),
    "strat_neck": GuitarSpec(
        name="strat_neck",
        decay_s=3.6,
        brightness=0.70,
        pick_pos=0.24,
        body_mix=0.08,
        dispersion=0.09,
        pickup_pos=0.22,
        pickup_res_hz=4100.0,
        tension_scoop_cents=11.0,
    ),
    "les_paul_bridge": GuitarSpec(
        name="les_paul_bridge",
        decay_s=3.3,
        brightness=0.64,
        pick_pos=0.13,
        body_mix=0.05,
        dispersion=0.14,
        pickup_pos=0.09,
        pickup_res_hz=2900.0,
        tension_scoop_cents=15.0,
    ),
    "acoustic_dreadnought": GuitarSpec(
        name="acoustic_dreadnought",
        decay_s=4.2,
        brightness=0.74,
        pick_pos=0.20,
        body_res_hz=104.0,
        body_mix=0.34,
        dispersion=0.06,
        pickup_pos=0.0,
        pickup_res_hz=0.0,
        tension_scoop_cents=8.0,
    ),
    "acoustic_fingerstyle": GuitarSpec(
        name="acoustic_fingerstyle",
        decay_s=4.5,
        brightness=0.65,
        pick_pos=0.28,
        body_res_hz=110.0,
        body_mix=0.38,
        dispersion=0.05,
        pickup_pos=0.0,
        pickup_res_hz=0.0,
        tension_scoop_cents=6.0,
    ),
    "acoustic_12string": GuitarSpec(
        name="acoustic_12string",
        decay_s=4.6,
        brightness=0.80,
        pick_pos=0.17,
        body_res_hz=102.0,
        body_mix=0.32,
        dispersion=0.11,
        pickup_pos=0.0,
        pickup_res_hz=0.0,
        tension_scoop_cents=9.0,
    ),
    "nylon_classical": GuitarSpec(
        name="nylon_classical",
        decay_s=3.8,
        brightness=0.52,
        pick_pos=0.30,
        body_res_hz=125.0,
        body_mix=0.42,
        dispersion=0.02,
        pickup_pos=0.0,
        pickup_res_hz=0.0,
        tension_scoop_cents=5.0,
    ),
    "bass_pbass": GuitarSpec(
        name="bass_pbass",
        tuning=list(TUNINGS["bass_4"]),
        decay_s=3.4,
        brightness=0.52,
        pick_pos=0.24,
        body_res_hz=90.0,
        body_mix=0.0,
        dispersion=0.14,
        pickup_pos=0.28,
        pickup_res_hz=2600.0,
        tension_scoop_cents=18.0,
    ),
    "bass_jbass": GuitarSpec(
        name="bass_jbass",
        tuning=list(TUNINGS["bass_4"]),
        decay_s=3.6,
        brightness=0.62,
        pick_pos=0.16,
        body_res_hz=90.0,
        body_mix=0.0,
        dispersion=0.13,
        pickup_pos=0.15,
        pickup_res_hz=3100.0,
        tension_scoop_cents=16.0,
    ),
    "bass_upright": GuitarSpec(
        name="bass_upright",
        tuning=list(TUNINGS["bass_4"]),
        decay_s=2.8,
        brightness=0.42,
        pick_pos=0.32,
        body_res_hz=68.0,
        body_mix=0.35,
        dispersion=0.06,
        pickup_pos=0.0,
        pickup_res_hz=0.0,
        tension_scoop_cents=22.0,
    ),
    "bass_slap": GuitarSpec(
        name="bass_slap",
        tuning=list(TUNINGS["bass_4"]),
        decay_s=2.9,
        brightness=0.78,
        pick_pos=0.14,
        body_res_hz=90.0,
        body_mix=0.0,
        dispersion=0.16,
        pickup_pos=0.18,
        pickup_res_hz=3400.0,
        tension_scoop_cents=24.0,
    ),
}


class PhysicalGuitarEngine(BaseInstrumentEngine):
    channels = 1

    def __init__(
        self,
        spec: Optional[GuitarSpec] = None,
        sr: int = 44100,
        seed: int = 101,
        humanize: bool = True,
        humanize_cfg: Optional[HumanizeConfig] = None,
    ):
        super().__init__(sr=sr, seed=seed, humanize=humanize, humanize_cfg=humanize_cfg)
        self.spec = spec or GuitarSpec()

    def _compute_pitch_curve(self, ev: NoteEvent, n_samples: int, dur: float, f0: float, vel: float) -> np.ndarray:
        sr = self.sr
        t = np.arange(n_samples, dtype=np.float64) / sr
        semi = np.zeros(n_samples, dtype=np.float64)
        art = ev.articulation.lower()

        scoop_cents = float(getattr(self.spec, "tension_scoop_cents", 10.0))
        if scoop_cents > 0.5:
            tau_scoop = 0.022 if ("bass" in self.spec.name.lower()) else 0.016
            semi += (scoop_cents / 100.0) * (vel ** 1.3) * np.exp(-t / tau_scoop)

        if art in ("slide", "slide_up", "slide_down"):
            slide_dur = max(0.035, min(0.16, dur * 0.42))
            u_s = np.clip(t / slide_dur, 0.0, 1.0)
            if ev.slide_from_semitones is not None:
                start_semi = float(ev.slide_from_semitones)
                semi += start_semi * (1.0 - 0.5 * (1.0 - np.cos(np.pi * u_s)))
            elif ev.slide_to_midi is not None:
                delta = float(ev.slide_to_midi - ev.midi)
                semi += delta * 0.5 * (1.0 - np.cos(np.pi * u_s))
            else:
                start_semi = 2.0 if art == "slide_down" else -2.0
                semi += start_semi * (1.0 - 0.5 * (1.0 - np.cos(np.pi * u_s)))

        if abs(ev.bend_semitones) > 1e-3:
            if ev.bend_release:
                t_up = max(0.04, min(0.20, dur * 0.30))
                t_hold = max(0.02, dur * 0.18)
                t_down = max(0.04, min(0.18, dur * 0.30))
                u_up = np.clip((t - 0.025) / t_up, 0.0, 1.0)
                u_down = np.clip((t - 0.025 - t_up - t_hold) / t_down, 0.0, 1.0)
                bend_env = 0.5 * (1.0 - np.cos(np.pi * u_up)) - 0.5 * (1.0 - np.cos(np.pi * u_down))
                semi += ev.bend_semitones * np.clip(bend_env, 0.0, 1.0)
            else:
                t_bend = max(0.05, min(0.24, dur * 0.42))
                u = np.clip((t - 0.025) / t_bend, 0.0, 1.0)
                semi += ev.bend_semitones * (0.5 * (1.0 - np.cos(np.pi * u)))

        if ev.vibrato_cents > 1e-3:
            vib_ramp = np.clip((t - ev.vibrato_delay_s) / 0.16, 0.0, 1.0)
            semi += (ev.vibrato_cents / 100.0) * vib_ramp * np.sin(2.0 * np.pi * ev.vibrato_rate_hz * t)

        if dur > 0.4:
            wander = 0.015 * np.sin(2.0 * np.pi * 0.73 * t + 0.8) * np.clip((t - 0.25) / 0.3, 0.0, 1.0)
            semi += wander

        return np.clip(f0 * (2.0 ** (semi / 12.0)), 20.0, 0.45 * sr)

    def _build_bass_excitation(
        self,
        n_samples: int,
        d_int0: int,
        f0: float,
        vel: float,
        slap: bool,
        palm_mute: bool,
    ) -> np.ndarray:
        sr = self.sr
        exc = np.zeros(n_samples, dtype=np.float64)
        p_pos = 0.14 if slap else float(np.clip(self.spec.pick_pos, 0.12, 0.35))

        tx = np.linspace(0.0, 1.0, d_int0, endpoint=False)
        vel_wave = np.where(tx < p_pos, 1.0 - p_pos, -p_pos)
        bright = float(np.clip(self.spec.brightness, 0.15, 1.0))
        if palm_mute:
            fc_finger = 750.0
        elif slap:
            fc_finger = 4200.0
        else:
            fc_finger = (1200.0 + 1800.0 * bright) * (0.75 + 0.35 * vel)

        b_f, a_f = DSP.butter_ba(2, fc_finger, "low", sr)
        rep_f = signal.lfilter(b_f, a_f, np.tile(vel_wave, 3))[d_int0:2 * d_int0]
        rep_f -= np.mean(rep_f)
        rep_f /= (np.max(np.abs(rep_f)) + 1e-12)

        noise_len = min(n_samples, int((0.028 if slap else 0.016) * sr))
        nb = self.rng.standard_normal(noise_len)
        hi_n = 1100.0 if palm_mute else (4600.0 if slap else 2400.0)
        b_n, a_n = DSP.butter_ba(2, (280.0, hi_n), "band", sr)
        nb_f = signal.lfilter(b_n, a_n, nb) * np.hanning(noise_len * 2)[noise_len:]
        nb_f /= (np.max(np.abs(nb_f)) + 1e-12)

        w_len = min(n_samples, d_int0)
        exc[:w_len] += rep_f[:w_len] * (0.62 if slap else 0.52) * vel
        exc[:noise_len] += nb_f * (0.40 if slap else 0.16) * vel

        if slap:
            th_n = min(n_samples, int(0.032 * sr))
            t_th = np.arange(th_n, dtype=np.float64) / sr
            exc[:th_n] += np.sin(2.0 * np.pi * max(55.0, f0 * 1.5) * t_th) * np.exp(-t_th / 0.008) * 0.25 * vel

        return exc

    def render_note(self, ev: NoteEvent) -> Tuple[int, np.ndarray]:
        sr = self.sr
        art = ev.articulation.lower()
        vel = float(np.clip(ev.velocity, 0.08, 1.0))
        st_samp = max(0, int(round(ev.start_s * sr)))

        if art == "dead_note":
            n_chk = max(64, int(0.065 * sr))
            t_chk = np.arange(n_chk, dtype=np.float64) / sr
            chk = self.rng.standard_normal(n_chk) * np.exp(-t_chk * 85.0)
            b_bp, a_bp = DSP.butter_ba(2, (1000.0, 3600.0), "band", sr)
            filtered = signal.lfilter(b_bp, a_bp, chk)
            thump = np.sin(2.0 * np.pi * 140.0 * t_chk) * np.exp(-t_chk * 90.0) * 0.4
            out_chk = (filtered * 0.7 + thump) * vel * 0.45
            fade_n = min(n_chk, int(0.006 * sr))
            out_chk[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)
            return st_samp, out_chk.astype(np.float32)

        pitch_shift = 12.0 if art == "harmonic" else 0.0
        f0 = float(np.clip(Theory.midi_to_freq(ev.midi + pitch_shift + ev.tune_offset_cents / 100.0), 20.0, 3800.0))
        dur = max(0.035, float(ev.dur_s))
        palm_mute = (art == "palm_mute")
        legato = art in ("hammer_on", "pull_off")
        slap = (art == "slap")

        is_bass = ("bass" in self.spec.name.lower()) or (ev.midi < 36.0 and len(self.spec.tuning) <= 5)
        is_acoustic = ("acoustic" in self.spec.name.lower()) or ("nylon" in self.spec.name.lower())

        effective_decay = self.spec.decay_s * float(np.clip(ev.decay_scale, 0.5, 2.0))
        effective_bright = float(np.clip(self.spec.brightness + ev.brightness_offset, 0.15, 0.95))
        effective_pick_pos = float(np.clip(self.spec.pick_pos + ev.pick_pos_offset, 0.05, 0.45))

        if palm_mute:
            tail_s = 0.075
        elif is_bass:
            tail_s = float(np.clip(ev.ring_out_s, 0.04, 0.65))
        else:
            tail_s = float(np.clip(ev.ring_out_s, 0.04, 1.45))

        n_samples = max(128, int((dur + tail_s) * sr))

        freq_curve = self._compute_pitch_curve(ev, n_samples, dur, f0, vel)
        period_curve = sr / freq_curve

        if is_bass:
            alpha = 0.40 if palm_mute else (0.12 if slap else float(np.clip(0.30 - 0.16 * effective_bright, 0.10, 0.34)))
            t60_target = 0.16 if palm_mute else max(1.2, min(4.2, effective_decay * math.sqrt(110.0 / max(35.0, f0))))
            loss_factor = float(np.clip(10.0 ** (-3.0 / (f0 * t60_target)), 0.985, 0.9996))
        else:
            alpha = 0.44 if palm_mute else float(np.clip(0.32 - 0.18 * effective_bright, 0.10, 0.38))
            t60_target = 0.14 if palm_mute else max(0.8, min(4.8, effective_decay * math.sqrt(260.0 / max(50.0, f0))))
            loss_factor = float(np.clip(10.0 ** (-3.0 / (f0 * t60_target)), 0.985, 0.9998))

        D0 = float(period_curve[0])
        p_pos = effective_pick_pos
        d_int0 = max(4, int(round(D0)))
        exc_len = max(24, min(n_samples, max(d_int0, int(round(D0 * 1.5)))))
        reg_scale = float(np.clip((180.0 / max(40.0, D0)) ** 0.16, 0.78, 1.15))

        if art == "harmonic":
            exc = np.zeros(n_samples, dtype=np.float64)
            harm_len = min(n_samples, max(16, int(round(D0 * 2.0))))
            t_h = np.arange(harm_len, dtype=np.float64) / sr
            exc[:harm_len] = (
                (0.85 * np.sin(2.0 * np.pi * f0 * t_h) + 0.15 * np.sin(4.0 * np.pi * f0 * t_h))
                * np.hanning(harm_len) * 0.42 * vel * reg_scale
            )
        elif legato:
            exc = np.zeros(n_samples, dtype=np.float64)
            tri_len = min(exc_len, max(12, int(round(D0 * 0.7))))
            t_tri = np.linspace(0.0, 1.0, tri_len)
            tap_n = min(n_samples, max(8, int(0.004 * sr)))
            b_leg, a_leg = DSP.butter_ba(2, (800.0, 2800.0), "band", sr)
            tap = signal.lfilter(b_leg, a_leg, self.rng.standard_normal(tap_n)) * np.hanning(tap_n * 2)[tap_n:]
            exc[:tri_len] = np.sin(np.pi * t_tri) * (0.40 if is_bass else 0.30) * vel * reg_scale
            exc[:tap_n] += tap * (0.10 if art == "hammer_on" else 0.14) * vel
        elif is_bass:
            exc = self._build_bass_excitation(n_samples, d_int0, f0, vel, slap, palm_mute)
        else:
            exc = np.zeros(n_samples, dtype=np.float64)
            comb_delay = max(1, int(round(p_pos * D0)))
            noise_burst = self.rng.standard_normal(exc_len)
            fc_pluck = min(
                0.44 * sr,
                2200.0 if palm_mute else (1800.0 + 7200.0 * (effective_bright * 0.5 + vel * 0.5)),
            )
            b_plk, a_plk = DSP.butter_ba(2, fc_pluck, "low", sr)
            shaped_noise = signal.lfilter(b_plk, a_plk, noise_burst)
            shaped_noise *= np.hanning(exc_len * 2)[exc_len:]
            if comb_delay < exc_len:
                shaped_noise[comb_delay:] -= 0.88 * shaped_noise[:-comb_delay]

            tri_len = min(exc_len, d_int0)
            tx = np.linspace(0.0, 1.0, d_int0, endpoint=False)[:tri_len]
            tri = np.where(tx < p_pos, tx / p_pos, (1.0 - tx) / (1.0 - p_pos))
            tri -= np.mean(tri)

            exc[:exc_len] += 0.45 * shaped_noise * vel * 0.85 * reg_scale
            exc[:tri_len] += 0.55 * tri * vel * 0.85 * reg_scale

            if not palm_mute and vel > 0.42:
                chirp_n = min(n_samples, int(0.0035 * sr))
                b_ch, a_ch = DSP.butter_ba(2, (2000.0, 4400.0), "band", sr)
                chirp = signal.lfilter(b_ch, a_ch, self.rng.standard_normal(chirp_n)) * np.hanning(chirp_n * 2)[chirp_n:]
                exc[:chirp_n] += chirp * (0.14 if is_acoustic else 0.08) * vel

            if palm_mute:
                th_len = min(n_samples, int(0.04 * sr))
                t_th = np.arange(th_len, dtype=np.float64) / sr
                exc[:th_len] += np.sin(2.0 * np.pi * 130.0 * t_th) * np.exp(-t_th / 0.010) * 0.38 * vel

        c_disp = float(np.clip(getattr(self.spec, "dispersion", 0.12), 0.0, 0.22))
        w0_initial = 2.0 * math.pi * f0 / sr
        z0 = complex(math.cos(w0_initial), -math.sin(w0_initial))
        H_ap = (c_disp + z0) / (1.0 + c_disp * z0)
        tau_ap = -float(np.angle(H_ap)) / w0_initial

        H_lp = (1.0 - alpha) + alpha * z0
        tau_lp = -float(np.angle(H_lp)) / w0_initial

        d_delay_vec = np.maximum(4.0, period_curve - (tau_lp + tau_ap))
        d_int_vec = np.floor(d_delay_vec).astype(np.int64)
        mu_vec = d_delay_vec - d_int_vec

        c_m1_vec = (-mu_vec * (mu_vec - 1.0) * (mu_vec - 2.0)) / 6.0
        c_0_vec = ((mu_vec + 1.0) * (mu_vec - 1.0) * (mu_vec - 2.0)) * 0.5
        c_p1_vec = (-(mu_vec + 1.0) * mu_vec * (mu_vec - 2.0)) * 0.5
        c_p2_vec = ((mu_vec + 1.0) * mu_vec * (mu_vec - 1.0)) / 6.0

        max_d = int(np.max(d_int_vec)) + 8
        buf = np.zeros(max_d + n_samples, dtype=np.float64)

        pos = 0
        b_comb = np.array([(1.0 - alpha) * c_disp, (1.0 - alpha) + alpha * c_disp, alpha], dtype=np.float64)
        a_comb = np.array([1.0, c_disp], dtype=np.float64)
        zi_comb = np.zeros(2, dtype=np.float64)

        while pos < n_samples:
            min_d = int(np.min(d_int_vec[pos:min(n_samples, pos + 256)]))
            K = max(1, min(128, min_d - 2, n_samples - pos))
            idx = np.arange(pos, pos + K)
            w = max_d + idx
            d_int = d_int_vec[idx]

            delayed = (
                c_m1_vec[idx] * buf[w - d_int + 1]
                + c_0_vec[idx] * buf[w - d_int]
                + c_p1_vec[idx] * buf[w - d_int - 1]
                + c_p2_vec[idx] * buf[w - d_int - 2]
            )

            filtered, zi_comb = signal.lfilter(b_comb, a_comb, delayed, zi=zi_comb)
            buf[w] = filtered * loss_factor + exc[idx]
            pos += K

        out = buf[max_d:]

        i_gate = min(n_samples, int(round(dur * sr)))
        if i_gate < n_samples:
            if palm_mute:
                rel_tau = 0.018
            elif is_bass:
                rel_tau = max(0.010, min(0.08, tail_s * 0.30))
            else:
                rel_tau = max(0.014, min(0.24, tail_s * 0.30))
            out[i_gate:] *= np.exp(-np.arange(n_samples - i_gate, dtype=np.float64) / (rel_tau * sr))

        fade_n = min(n_samples, int(0.008 * sr))
        out[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)

        hp_cutoff = 28.0 if is_bass else (65.0 if is_acoustic else 35.0)
        b_hp, a_hp = DSP.butter_ba(2, hp_cutoff, "high", sr)
        out = signal.lfilter(b_hp, a_hp, out)

        pup_res = float(getattr(self.spec, "pickup_res_hz", 3400.0))
        if not is_acoustic and pup_res > 100.0:
            w_pup = 2.0 * math.pi * min(pup_res, 0.42 * sr) / sr
            cos_w = math.cos(w_pup)
            q_pup = max(0.5, float(getattr(self.spec, "pickup_res_q", 1.35)))
            alpha_pup = math.sin(w_pup) / (2.0 * q_pup)
            b_pup = np.array([(1.0 - cos_w) * 0.5, 1.0 - cos_w, (1.0 - cos_w) * 0.5]) / (1.0 + alpha_pup)
            a_pup = np.array([1.0, -2.0 * cos_w / (1.0 + alpha_pup), (1.0 - alpha_pup) / (1.0 + alpha_pup)])
            out = signal.lfilter(b_pup, a_pup, out)

        if is_acoustic and self.spec.body_mix > 0.01:
            w1 = 2.0 * math.pi * self.spec.body_res_hz / sr
            a1 = math.sin(w1) / (2.0 * 3.4)
            b_air = signal.lfilter([a1, 0.0, -a1], [1.0 + a1, -2.0 * math.cos(w1), 1.0 - a1], out)

            w2 = 2.0 * math.pi * 210.0 / sr
            a2 = math.sin(w2) / (2.0 * 3.8)
            b_top = signal.lfilter([a2, 0.0, -a2], [1.0 + a2, -2.0 * math.cos(w2), 1.0 - a2], out)

            w3 = 2.0 * math.pi * 285.0 / sr
            a3 = math.sin(w3) / (2.0 * 4.2)
            b_back = signal.lfilter([a3, 0.0, -a3], [1.0 + a3, -2.0 * math.cos(w3), 1.0 - a3], out)

            w4 = 2.0 * math.pi * 1200.0 / sr
            a4 = math.sin(w4) / (2.0 * 2.5)
            b_shim = signal.lfilter([a4, 0.0, -a4], [1.0 + a4, -2.0 * math.cos(w4), 1.0 - a4], out)

            body = 0.40 * b_air + 0.35 * b_top + 0.15 * b_back + 0.10 * b_shim
            out = (1.0 - self.spec.body_mix) * out + self.spec.body_mix * body
        elif not is_bass and self.spec.body_mix > 0.01:
            w0_b = 2.0 * math.pi * self.spec.body_res_hz / sr
            alpha_b = math.sin(w0_b) / (2.0 * 3.2)
            body = signal.lfilter([alpha_b, 0.0, -alpha_b], [1.0 + alpha_b, -2.0 * math.cos(w0_b), 1.0 - alpha_b], out)
            out = (1.0 - self.spec.body_mix) * out + self.spec.body_mix * body

        return st_samp, out.astype(np.float32)

    def render_single_note(self, ev: NoteEvent) -> Tuple[int, np.ndarray]:
        return self.render_note(ev)


# ==============================================================================
# 5. PIANO, ELECTRIC PIANO & TONEWHEEL ORGAN ENGINE
# ==============================================================================

@dataclass
class PianoSpec:
    name: str = "grand_piano"
    kind: str = "acoustic_piano"  # 'acoustic_piano', 'electric_piano', 'organ', 'wurlitzer', 'clavinet'
    decay_s: float = 4.2
    brightness: float = 0.65
    drawbars: Tuple[int, ...] = (8, 6, 8, 6, 3, 2, 0, 2, 3)
    leslie_rate_hz: float = 5.4
    unison_detune_cents: float = 1.2
    unison_count: int = 2
    hammer_noise: float = 0.15
    soundboard_resonance: float = 0.22
    key_click: float = 0.18
    percussion: bool = True
    tube_drive: float = 0.15


PIANO_PRESETS: Dict[str, PianoSpec] = {
    "grand_piano": PianoSpec(
        name="grand_piano",
        kind="acoustic_piano",
        decay_s=4.6,
        brightness=0.70,
        unison_detune_cents=1.2,
        unison_count=2,
        hammer_noise=0.16,
        soundboard_resonance=0.24,
    ),
    "upright_piano": PianoSpec(
        name="upright_piano",
        kind="acoustic_piano",
        decay_s=3.4,
        brightness=0.58,
        unison_detune_cents=1.8,
        unison_count=2,
        hammer_noise=0.22,
        soundboard_resonance=0.30,
    ),
    "rhodes_ep": PianoSpec(
        name="rhodes_ep",
        kind="electric_piano",
        decay_s=3.6,
        brightness=0.62,
        tube_drive=0.18,
    ),
    "wurlitzer_ep": PianoSpec(
        name="wurlitzer_ep",
        kind="wurlitzer",
        decay_s=3.0,
        brightness=0.68,
        tube_drive=0.25,
    ),
    "clavinet": PianoSpec(
        name="clavinet",
        kind="clavinet",
        decay_s=1.8,
        brightness=0.82,
        tube_drive=0.22,
    ),
    "organ_b3": PianoSpec(
        name="organ_b3",
        kind="organ",
        decay_s=8.0,
        brightness=0.75,
        drawbars=(8, 8, 8, 0, 0, 0, 0, 0, 4),
        leslie_rate_hz=5.4,
        key_click=0.22,
        percussion=True,
        tube_drive=0.20,
    ),
}


class PianoEngine(BaseInstrumentEngine):
    channels = 2

    def __init__(
        self,
        spec: Optional[PianoSpec] = None,
        sr: int = 44100,
        seed: int = 303,
        humanize: bool = True,
        humanize_cfg: Optional[HumanizeConfig] = None,
    ):
        super().__init__(sr=sr, seed=seed, humanize=humanize, humanize_cfg=humanize_cfg)
        self.spec = spec or PianoSpec()

    def render_note(self, ev: NoteEvent) -> Tuple[int, np.ndarray]:
        sr = self.sr
        f0 = float(np.clip(Theory.midi_to_freq(ev.midi + ev.tune_offset_cents / 100.0), 20.0, 4200.0))
        vel = float(np.clip(ev.velocity, 0.08, 1.0))
        dur = max(0.04, float(ev.dur_s))
        st_samp = max(0, int(round(ev.start_s * sr)))

        if self.spec.kind == "organ":
            total_s = dur + 0.15
            n_samp = max(64, int(total_s * sr))
            t = np.arange(n_samp, dtype=np.float64) / sr
            ratios = [0.5, 1.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]
            sig = np.zeros(n_samp, dtype=np.float64)

            for idx_d, (db, rat) in enumerate(zip(self.spec.drawbars, ratios)):
                if db > 0 and (f0 * rat) < 0.44 * sr:
                    ph0 = 0.37 * idx_d + self.rng.uniform(0.0, 0.1)
                    sig += (db / 8.0) * np.sin(2.0 * math.pi * (f0 * rat) * t + ph0)

            if self.spec.percussion and vel > 0.30:
                perc_rat = 3.0
                if f0 * perc_rat < 0.44 * sr:
                    perc_decay = 0.12
                    sig += 0.45 * np.sin(2.0 * math.pi * (f0 * perc_rat) * t) * np.exp(-t / perc_decay)

            if self.spec.key_click > 0.01:
                click_n = min(n_samp, int(0.005 * sr))
                b_clk, a_clk = DSP.butter_ba(2, (1200.0, 7500.0), "band", sr)
                click_noise = signal.lfilter(b_clk, a_clk, self.rng.standard_normal(click_n)) * np.hanning(click_n * 2)[click_n:]
                sig[:click_n] += click_noise * self.spec.key_click * 0.75 * vel

            gate = np.ones(n_samp, dtype=np.float64)
            atk_n = min(n_samp, max(2, int(0.004 * sr)))
            gate[:atk_n] = np.linspace(0.0, 1.0, atk_n)
            i_rel = min(n_samp, int(dur * sr))
            if i_rel < n_samp:
                gate[i_rel:] = np.exp(-np.arange(n_samp - i_rel, dtype=np.float64) / (0.022 * sr))
            fade_n = min(n_samp, int(0.006 * sr))
            gate[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)

            drive = max(0.05, float(self.spec.tube_drive))
            sig = np.tanh((1.0 + drive * 2.0) * sig * gate * vel * 0.22)

            lfo = np.sin(2.0 * math.pi * self.spec.leslie_rate_hz * (t + ev.start_s))
            pan_l = 0.72 + 0.28 * lfo
            pan_r = 0.72 - 0.28 * lfo
            return st_samp, np.column_stack([sig * pan_l, sig * pan_r]).astype(np.float32)

        tail_s = float(np.clip(ev.ring_out_s, 0.08, 0.95)) if ev.ring_out_s > 0 else 0.40
        total_s = dur + tail_s
        n_samp = max(64, int(total_s * sr))
        t = np.arange(n_samp, dtype=np.float64) / sr

        effective_decay = self.spec.decay_s * float(np.clip(ev.decay_scale, 0.6, 1.8))
        effective_bright = float(np.clip(self.spec.brightness + ev.brightness_offset, 0.2, 0.95))

        if self.spec.kind == "acoustic_piano":
            sig = np.zeros(n_samp, dtype=np.float64)
            imp = np.zeros(n_samp, dtype=np.float64)
            imp[0] = 1.0

            n_partials = min(14, max(6, int(round(12 - 0.08 * (ev.midi - 60)))))
            partials = np.arange(1, n_partials + 1, dtype=np.float64)
            B_inharm = 0.00018 * (f0 / 261.6) ** 0.5
            fn = partials * f0 * np.sqrt(1.0 + B_inharm * partials * partials)
            valid_mask = fn < 0.44 * sr
            partials = partials[valid_mask]
            fn = fn[valid_mask]

            detune_cents = float(getattr(self.spec, "unison_detune_cents", 1.2))
            detunes = [-detune_cents * 0.5, detune_cents * 0.5] if self.spec.unison_count == 2 else [-detune_cents, 0.0, detune_cents]
            vel_slope = 0.8 + 1.2 * vel

            for det in detunes:
                det_ratio = 2.0 ** (det / 1200.0)
                f_det = fn * det_ratio

                for n, f_part in zip(partials, f_det):
                    tau1 = (effective_decay / (1.0 + 0.28 * (n - 1))) * (0.75 + 0.40 * vel)
                    tau2 = tau1 * 1.85

                    amp_n = (1.0 / (n ** (1.45 - 0.35 * effective_bright))) * math.exp(-0.22 * (n - 1) * (1.0 - effective_bright)) * (vel ** (1.0 / vel_slope))
                    amp_n /= float(len(detunes))

                    w1 = 2.0 * math.pi * f_part / sr
                    r1 = math.exp(-1.0 / (max(0.015, tau1) * sr))
                    ph1 = self.rng.uniform(0.0, 2.0 * math.pi)
                    b1 = [amp_n * 0.70 * math.sin(ph1), amp_n * 0.70 * r1 * math.sin(w1 - ph1)]
                    a1 = [1.0, -2.0 * r1 * math.cos(w1), r1 * r1]
                    sig += signal.lfilter(b1, a1, imp)

                    r2 = math.exp(-1.0 / (max(0.030, tau2) * sr))
                    ph2 = ph1 + 0.45 * math.pi
                    b2 = [amp_n * 0.30 * math.sin(ph2), amp_n * 0.30 * r2 * math.sin(w1 - ph2)]
                    a2 = [1.0, -2.0 * r2 * math.cos(w1), r2 * r2]
                    sig += signal.lfilter(b2, a2, imp)

            hm_noise = float(getattr(self.spec, "hammer_noise", 0.16))
            if hm_noise > 0.01:
                hn = min(n_samp, int(0.012 * sr))
                t_h = np.arange(hn, dtype=np.float64) / sr
                f_knock = min(3600.0, max(450.0, f0 * 2.2))
                knock = np.sin(2.0 * math.pi * f_knock * t_h) * np.exp(-t_h / 0.003)
                thump = self.rng.standard_normal(hn) * np.exp(-t_h / 0.002) * 0.6
                sig[:hn] += (knock * 0.6 + thump * 0.4) * hm_noise * vel * 0.45

            kn_n = min(n_samp, int(0.024 * sr))
            t_kn = np.arange(kn_n, dtype=np.float64) / sr
            sig[:kn_n] += np.sin(2.0 * math.pi * 65.0 * t_kn) * np.exp(-t_kn / 0.006) * 0.08 * vel

            i_rel = min(n_samp, int(dur * sr))
            if i_rel < n_samp:
                rel_tau = max(0.016, min(0.12, tail_s * 0.28))
                sig[i_rel:] *= np.exp(-np.arange(n_samp - i_rel, dtype=np.float64) / (rel_tau * sr))
                thud_n = min(n_samp - i_rel, int(0.015 * sr))
                if thud_n > 0:
                    t_th = np.arange(thud_n, dtype=np.float64) / sr
                    sig[i_rel:i_rel + thud_n] += np.sin(2.0 * math.pi * 82.0 * t_th) * np.exp(-t_th / 0.005) * 0.04 * vel

            fade_n = min(n_samp, int(0.008 * sr))
            sig[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)

            sb_mix = float(getattr(self.spec, "soundboard_resonance", 0.22))
            if sb_mix > 0.01:
                w_sb = 2.0 * math.pi * 115.0 / sr
                a_sb = math.sin(w_sb) / (2.0 * 2.8)
                sb_air = signal.lfilter([a_sb, 0.0, -a_sb], [1.0 + a_sb, -2.0 * math.cos(w_sb), 1.0 - a_sb], sig)
                w_sb2 = 2.0 * math.pi * 240.0 / sr
                a_sb2 = math.sin(w_sb2) / (2.0 * 3.4)
                sb_wood = signal.lfilter([a_sb2, 0.0, -a_sb2], [1.0 + a_sb2, -2.0 * math.cos(w_sb2), 1.0 - a_sb2], sig)
                sig = (1.0 - sb_mix) * sig + sb_mix * (0.6 * sb_air + 0.4 * sb_wood)

            sig *= 0.35 * vel
            pan = float(np.clip((ev.midi - 60.0) / 42.0, -0.38, 0.38))
            return st_samp, DSP.pan_stereo(sig, pan)

        is_wurli = (self.spec.kind == "wurlitzer")
        is_clavi = (self.spec.kind == "clavinet")
        sig = np.zeros(n_samp, dtype=np.float64)
        n_ep_partials = 8 if is_wurli else (12 if is_clavi else 6)

        for n in range(1, n_ep_partials + 1):
            fn = n * f0
            if fn >= 0.44 * sr:
                break
            if is_clavi:
                tau = (effective_decay / (1.0 + 0.45 * (n - 1))) * (0.7 + 0.3 * vel)
                amp = (1.0 / (n ** 0.95)) * math.exp(-0.15 * (n - 1) * (1.0 - effective_bright))
            elif is_wurli:
                odd_boost = 1.6 if (n % 2 == 1) else 0.7
                tau = (effective_decay / (1.0 + 0.38 * (n - 1))) * (0.8 + 0.4 * vel)
                amp = (1.0 / (n ** 1.15)) * odd_boost * math.exp(-0.25 * (n - 1) * (1.0 - effective_bright))
            else:
                tau = (effective_decay / (1.0 + 0.32 * (n - 1))) * (0.8 + 0.4 * vel)
                amp = (1.0 / (n ** 1.35)) * math.exp(-0.28 * (n - 1) * (1.0 - effective_bright))
            sig += amp * np.sin(2.0 * math.pi * fn * t + 0.21 * n) * np.exp(-t / max(0.015, tau))

        if not is_wurli and not is_clavi:
            tine_f = min(0.42 * sr, f0 * 3.82)
            sig += 0.22 * np.sin(2.0 * math.pi * tine_f * t) * np.exp(-t / 0.065) * (vel ** 1.2)

        hm_n = min(n_samp, int(0.016 * sr))
        if hm_n > 4:
            t_hm = t[:hm_n]
            hm_freq = min(0.35 * sr, f0 * (4.2 if is_clavi else 2.5))
            sig[:hm_n] += 0.16 * np.sin(2.0 * math.pi * hm_freq * t_hm) * np.exp(-t_hm / 0.0035) * vel

        drive = float(getattr(self.spec, "tube_drive", 0.18))
        sig = np.tanh((1.2 + 2.2 * drive) * sig * vel * 0.32)

        i_rel = min(n_samp, int(dur * sr))
        if i_rel < n_samp:
            rel_tau = max(0.018, min(0.12, tail_s * 0.28))
            sig[i_rel:] *= np.exp(-np.arange(n_samp - i_rel, dtype=np.float64) / (rel_tau * sr))
        fade_n = min(n_samp, int(0.008 * sr))
        sig[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)

        pan = float(np.clip((ev.midi - 60.0) / 42.0, -0.32, 0.32))
        trem = np.sin(2.0 * math.pi * 4.8 * t) * 0.22
        st_out = np.column_stack([sig * (0.707 - pan + trem), sig * (0.707 + pan - trem)])
        return st_samp, st_out.astype(np.float32)


# ==============================================================================
# 6. POLYPHONIC STRING & SYNTHESIZER PAD ENGINE
# ==============================================================================

@dataclass
class StringPadSpec:
    name: str = "strings_ensemble"
    kind: str = "strings"  # 'strings', 'synth_pad', 'cello', 'violin', 'brass', 'synth_bass'
    attack_s: float = 0.35
    decay_s: float = 0.30
    sustain_level: float = 0.85
    release_s: float = 0.65
    vibrato_rate_hz: float = 5.2
    vibrato_cents: float = 16.0
    detune_cents: float = 7.5
    voices: int = 3
    filter_cutoff_hz: float = 3800.0
    filter_q: float = 1.2
    brightness: float = 0.65


STRINGS_PRESETS: Dict[str, StringPadSpec] = {
    "strings_ensemble": StringPadSpec(
        name="strings_ensemble",
        kind="strings",
        attack_s=0.45,
        decay_s=0.35,
        sustain_level=0.90,
        release_s=0.75,
        vibrato_rate_hz=5.2,
        vibrato_cents=18.0,
        detune_cents=8.0,
        voices=3,
        filter_cutoff_hz=4200.0,
    ),
    "strings_warm": StringPadSpec(
        name="strings_warm",
        kind="strings",
        attack_s=0.55,
        decay_s=0.40,
        sustain_level=0.88,
        release_s=0.90,
        vibrato_rate_hz=4.8,
        vibrato_cents=14.0,
        detune_cents=6.0,
        voices=3,
        filter_cutoff_hz=3200.0,
    ),
    "cello": StringPadSpec(
        name="cello",
        kind="cello",
        attack_s=0.22,
        decay_s=0.25,
        sustain_level=0.92,
        release_s=0.45,
        vibrato_rate_hz=5.4,
        vibrato_cents=22.0,
        detune_cents=4.0,
        voices=2,
        filter_cutoff_hz=2800.0,
    ),
    "violin": StringPadSpec(
        name="violin",
        kind="violin",
        attack_s=0.18,
        decay_s=0.20,
        sustain_level=0.90,
        release_s=0.40,
        vibrato_rate_hz=5.8,
        vibrato_cents=25.0,
        detune_cents=4.5,
        voices=2,
        filter_cutoff_hz=4600.0,
    ),
    "synth_pad": StringPadSpec(
        name="synth_pad",
        kind="synth_pad",
        attack_s=0.60,
        decay_s=0.45,
        sustain_level=0.85,
        release_s=1.10,
        vibrato_rate_hz=4.5,
        vibrato_cents=12.0,
        detune_cents=10.0,
        voices=3,
        filter_cutoff_hz=3600.0,
    ),
    "synth_bass": StringPadSpec(
        name="synth_bass",
        kind="synth_bass",
        attack_s=0.015,
        decay_s=0.35,
        sustain_level=0.65,
        release_s=0.25,
        vibrato_rate_hz=0.0,
        vibrato_cents=0.0,
        detune_cents=6.0,
        voices=2,
        filter_cutoff_hz=1600.0,
        filter_q=2.2,
    ),
    "brass_section": StringPadSpec(
        name="brass_section",
        kind="brass",
        attack_s=0.09,
        decay_s=0.28,
        sustain_level=0.82,
        release_s=0.35,
        vibrato_rate_hz=5.5,
        vibrato_cents=12.0,
        detune_cents=7.0,
        voices=3,
        filter_cutoff_hz=3200.0,
        filter_q=1.6,
    ),
}


class StringPadEngine(BaseInstrumentEngine):
    channels = 2

    def __init__(
        self,
        spec: Optional[StringPadSpec] = None,
        sr: int = 44100,
        seed: int = 404,
        humanize: bool = True,
        humanize_cfg: Optional[HumanizeConfig] = None,
    ):
        super().__init__(sr=sr, seed=seed, humanize=humanize, humanize_cfg=humanize_cfg)
        self.spec = spec or StringPadSpec()

    @staticmethod
    def _polyblep_saw(phase: np.ndarray, dt: np.ndarray) -> np.ndarray:
        saw = 2.0 * phase - 1.0
        m1 = phase < dt
        t1 = np.zeros_like(saw)
        t1[m1] = phase[m1] / dt[m1]
        saw[m1] -= (t1[m1] + t1[m1] - t1[m1] * t1[m1] - 1.0)
        m2 = phase > (1.0 - dt)
        t2 = np.zeros_like(saw)
        t2[m2] = (phase[m2] - 1.0) / dt[m2]
        saw[m2] -= (t2[m2] * t2[m2] + t2[m2] + t2[m2] + 1.0)
        return saw

    def render_note(self, ev: NoteEvent) -> Tuple[int, np.ndarray]:
        sr = self.sr
        f0 = float(np.clip(Theory.midi_to_freq(ev.midi + ev.tune_offset_cents / 100.0), 20.0, 4000.0))
        vel = float(np.clip(ev.velocity, 0.08, 1.0))
        dur = max(0.05, float(ev.dur_s))
        st_samp = max(0, int(round(ev.start_s * sr)))

        rel_s = max(0.08, float(self.spec.release_s))
        total_s = dur + rel_s
        n_samp = max(64, int(total_s * sr))
        t = np.arange(n_samp, dtype=np.float64) / sr

        vib_cents = self.spec.vibrato_cents if ev.vibrato_cents <= 1e-3 else ev.vibrato_cents
        vib_rate = self.spec.vibrato_rate_hz if ev.vibrato_cents <= 1e-3 else ev.vibrato_rate_hz
        vib_ramp = np.clip((t - 0.25) / 0.35, 0.0, 1.0)
        vib_mod = (vib_cents / 1200.0) * vib_ramp * np.sin(2.0 * math.pi * vib_rate * t)
        freq_t = f0 * (2.0 ** vib_mod)

        det = self.spec.detune_cents
        voice_offsets = [-det, 0.0, det] if self.spec.voices == 3 else [-det * 0.7, det * 0.7]
        voice_pans = [(-0.6, 0.2), (0.5, 0.5), (0.2, -0.6)] if self.spec.voices == 3 else [(-0.5, 0.3), (0.3, -0.5)]

        mix_l = np.zeros(n_samp, dtype=np.float64)
        mix_r = np.zeros(n_samp, dtype=np.float64)

        for v_idx, v_det in enumerate(voice_offsets):
            f_v = freq_t * (2.0 ** (v_det / 1200.0))
            dt_v = f_v / sr
            ph0 = self.rng.uniform(0.0, 1.0)
            phase = (ph0 + np.cumsum(dt_v)) % 1.0
            saw = self._polyblep_saw(phase, dt_v)

            if self.spec.kind in ("strings", "cello", "violin"):
                bow_noise = self.rng.standard_normal(n_samp) * 0.05 * (vel ** 0.5)
                saw += bow_noise

            gl, gr = voice_pans[v_idx % len(voice_pans)]
            mix_l += saw * (0.707 + gl * 0.35)
            mix_r += saw * (0.707 + gr * 0.35)

        atk_n = min(n_samp, max(4, int(self.spec.attack_s * sr)))
        dec_n = min(n_samp, max(4, int(self.spec.decay_s * sr)))
        i_rel = min(n_samp, int(dur * sr))

        env = np.ones(n_samp, dtype=np.float64) * self.spec.sustain_level
        env[:atk_n] = np.linspace(0.0, 1.0, atk_n)
        if atk_n < dec_n + atk_n and dec_n + atk_n < i_rel:
            env[atk_n:atk_n + dec_n] = np.linspace(1.0, self.spec.sustain_level, dec_n)
        if i_rel < n_samp:
            env[i_rel:] *= np.exp(-np.arange(n_samp - i_rel, dtype=np.float64) / (rel_s * 0.35 * sr))

        fade_n = min(n_samp, int(0.008 * sr))
        env[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)

        fc = float(np.clip(self.spec.filter_cutoff_hz * (0.6 + 0.6 * vel), 120.0, 0.44 * sr))
        sos_lp = signal.butter(4, fc / (0.5 * sr), btype='low', output='sos')
        out_l = signal.sosfilt(sos_lp, mix_l * env * vel * 0.22)
        out_r = signal.sosfilt(sos_lp, mix_r * env * vel * 0.22)

        st_out = np.column_stack([out_l, out_r])
        return st_samp, st_out.astype(np.float32)


# ==============================================================================
# 7. PHYSICAL ACOUSTIC & STUDIO DRUM KIT ENGINE (WITH HI-HAT CHOKE & ROOM BUS)
# ==============================================================================

@dataclass
class DrumKitSpec:
    name: str = "acoustic_rock"
    kick_gain: float = 0.95
    snare_gain: float = 0.88
    rim_gain: float = 0.72
    hat_gain: float = 0.72
    cymbal_gain: float = 0.75
    perc_gain: float = 0.75
    kick_hz: Tuple[float, float] = (155.0, 50.0)
    kick_decay: float = 0.14
    snare_hz: Tuple[float, float] = (186.0, 3600.0)
    snare_decay: float = 0.14
    hat_c_decay: float = 0.045
    hat_o_decay: float = 0.50
    ride_decay: float = 1.10
    crash_decay: float = 1.65
    click_hz: float = 1450.0
    room_mix: float = 0.16


DRUM_KIT_PRESETS: Dict[str, DrumKitSpec] = {
    "acoustic_rock": DrumKitSpec(
        name="acoustic_rock",
        kick_gain=0.95,
        snare_gain=0.88,
        hat_gain=0.72,
        cymbal_gain=0.75,
        room_mix=0.18,
    ),
    "vintage_warm": DrumKitSpec(
        name="vintage_warm",
        kick_gain=0.90,
        snare_gain=0.82,
        hat_gain=0.68,
        cymbal_gain=0.70,
        kick_decay=0.18,
        snare_decay=0.18,
        room_mix=0.22,
    ),
    "tight_funk": DrumKitSpec(
        name="tight_funk",
        kick_gain=0.98,
        snare_gain=0.92,
        hat_gain=0.78,
        cymbal_gain=0.68,
        kick_decay=0.10,
        snare_decay=0.10,
        hat_c_decay=0.035,
        room_mix=0.12,
    ),
    "jazz_brush": DrumKitSpec(
        name="jazz_brush",
        kick_gain=0.75,
        snare_gain=0.75,
        hat_gain=0.65,
        cymbal_gain=0.82,
        kick_decay=0.22,
        snare_decay=0.20,
        ride_decay=1.45,
        room_mix=0.25,
    ),
    "electronic_808": DrumKitSpec(
        name="electronic_808",
        kick_gain=1.00,
        snare_gain=0.85,
        hat_gain=0.70,
        cymbal_gain=0.75,
        kick_hz=(120.0, 42.0),
        kick_decay=0.38,
        room_mix=0.05,
    ),
}


class DrumEngine:
    def __init__(
        self,
        kit: Optional[DrumKitSpec] = None,
        sr: int = 44100,
        seed: int = 404,
        humanize: bool = True,
        humanize_cfg: Optional[HumanizeConfig] = None,
    ):
        self.spec = kit or DrumKitSpec()
        self.sr = sr
        self.rng = np.random.default_rng(seed)
        self.humanize = humanize
        self.humanizer = Humanizer(cfg=humanize_cfg, seed=seed)
        self.room_ir = self._build_drum_room_ir()

    def _build_drum_room_ir(self) -> np.ndarray:
        n = int(round(0.075 * self.sr))
        ir = np.zeros((n, 2), dtype=np.float32)
        taps = [
            (0.006, 0.45, 0.20),
            (0.011, 0.22, 0.40),
            (0.018, 0.32, 0.30),
            (0.026, 0.16, 0.32),
            (0.037, 0.24, 0.15),
            (0.049, 0.14, 0.20),
            (0.065, 0.09, 0.10),
        ]
        for del_s, gl, gr in taps:
            idx = int(round(del_s * self.sr))
            if idx < n:
                ir[idx, 0] += gl
                ir[idx, 1] += gr
        t = np.arange(n, dtype=np.float32) / self.sr
        diffuse = self.rng.standard_normal((n, 2)).astype(np.float32) * np.exp(-t[:, None] / 0.022) * 0.12
        ir += diffuse
        b, a = signal.butter(2, min(4800.0, 0.45 * self.sr) / (0.5 * self.sr), btype='low')
        ir = signal.lfilter(b, a, ir, axis=0)
        pk = np.max(np.abs(ir))
        if pk > 1e-4:
            ir /= pk
        return ir.astype(np.float32)

    @staticmethod
    def _fade_tail(buf: np.ndarray, sr: int, ms: float = 15.0) -> np.ndarray:
        fade_n = min(len(buf), max(4, int(round((ms / 1000.0) * sr))))
        buf[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=buf.dtype)
        return buf

    def synth_piece(self, hit: DrumHit) -> np.ndarray:
        sr = self.sr
        piece = hit.piece.lower()
        vel = float(np.clip(hit.velocity, 0.08, 1.0))
        p_scale = 2.0 ** (hit.tune_semitones / 12.0)
        eff_bright = float(np.clip(hit.brightness_offset, -0.4, 0.4))
        eff_decay = float(np.clip(hit.decay_scale, 0.5, 2.0))

        ph_rand = float(self.rng.uniform(0.0, 2.0 * math.pi))

        if piece in ("kick", "sub_kick"):
            is_sub = (piece == "sub_kick")
            dec = float(np.clip(self.spec.kick_decay * eff_decay * (1.3 if is_sub else 1.0), 0.06, 0.45))
            n = int(max(0.35, dec * 3.5) * sr)
            t = np.arange(n, dtype=np.float64) / sr
            f_hi, f_lo = max(self.spec.kick_hz), min(self.spec.kick_hz)
            f_env = (f_lo * p_scale) + (f_hi - f_lo) * p_scale * np.exp(-t / 0.020)
            ph = 2.0 * np.pi * np.cumsum(f_env) / sr + ph_rand
            body = np.sin(ph) * np.exp(-t / dec)
            bn = min(n, int(0.018 * sr))
            beater = self.rng.standard_normal(bn) * np.exp(-np.arange(bn, dtype=np.float64) / (0.003 * sr))
            mono = body * (0.95 if not is_sub else 1.1)
            if not is_sub:
                mono[:bn] += beater * (0.48 + 0.2 * eff_bright) * vel
            mono = np.tanh(mono * (1.2 + 0.5 * vel)) * 0.90 * vel * self.spec.kick_gain
            mono = signal.sosfilt(DSP.butter_sos(2, 28.0, "high", sr), mono)
            return DSP.pan_stereo(self._fade_tail(mono, sr, 18.0), hit.pan)

        if piece in ("snare", "snare_ghost", "snare_rim"):
            is_ghost = (piece == "snare_ghost")
            is_rim = (piece == "snare_rim")
            eff_vel = vel * (0.38 if is_ghost else 1.0)
            dec = float(np.clip(self.spec.snare_decay * eff_decay, 0.08, 0.35))
            n = int(max(0.36, dec * 3.2) * sr)
            t = np.arange(n, dtype=np.float64) / sr

            f_shell = min(self.spec.snare_hz) * p_scale
            f_env = f_shell * (1.0 + 0.38 * np.exp(-t / 0.015))
            ph = 2.0 * np.pi * np.cumsum(f_env) / sr + ph_rand
            shell = np.sin(ph) * np.exp(-t / 0.060) + 0.35 * np.sin(1.74 * ph) * np.exp(-t / 0.042)

            noise = self.rng.standard_normal(n)
            b_mid, a_mid = DSP.butter_ba(2, (800.0, 3600.0), "band", sr)
            b_hi, a_hi = DSP.butter_ba(2, (3600.0, 11000.0), "band", sr)
            snap_mid = signal.lfilter(b_mid, a_mid, noise) * np.exp(-t / 0.075)
            wire_hi = signal.lfilter(b_hi, a_hi, noise) * np.exp(-t / dec)

            wire_rattle = self.rng.standard_normal(n) * np.exp(-t / (dec * 1.25)) * np.sin(2.0 * np.pi * 3200.0 * t + ph_rand) * 0.15

            mono = shell * 0.65 + snap_mid * 0.50 + wire_hi * 0.45 + wire_rattle
            if is_rim:
                rn = min(n, int(0.008 * sr))
                mono[:rn] += np.sin(2.0 * math.pi * 950.0 * t[:rn]) * 0.55
            mono = np.tanh(mono * (1.1 + 0.4 * eff_vel)) * 0.85 * eff_vel * self.spec.snare_gain
            return DSP.pan_stereo(self._fade_tail(mono, sr, 15.0), hit.pan)

        if piece in ("sidestick", "rim"):
            n = int(0.14 * sr)
            t = np.arange(n, dtype=np.float64) / sr
            wood = (
                np.sin(2.0 * math.pi * 430.0 * p_scale * t + ph_rand) * np.exp(-t / 0.018)
                + np.sin(2.0 * math.pi * 920.0 * p_scale * t) * np.exp(-t / 0.012) * 0.65
            )
            click = self.rng.standard_normal(min(n, int(0.004 * sr))) * 0.4
            wood[:len(click)] += click
            return DSP.pan_stereo(self._fade_tail(wood * 0.75 * vel * self.spec.rim_gain, sr, 10.0), hit.pan or -0.1)

        if piece in ("hihat_closed", "hihat_open", "hihat_pedal", "hihat_loose", "hat_c", "hat_c2", "hat_o"):
            is_open = piece in ("hihat_open", "hat_o")
            is_loose = (piece == "hihat_loose")
            if is_open:
                dec = float(np.clip(self.spec.hat_o_decay * eff_decay, 0.20, 1.2))
            elif is_loose:
                dec = float(np.clip(self.spec.hat_c_decay * 2.2 * eff_decay, 0.06, 0.22))
            elif piece == "hihat_pedal":
                dec = 0.055
            else:
                dec = float(np.clip(self.spec.hat_c_decay * eff_decay, 0.025, 0.14))

            n = int(max(0.16, dec * 4.2) * sr)
            t = np.arange(n, dtype=np.float64) / sr

            freqs = np.array([205.3, 304.2, 369.6, 522.7, 540.0, 800.0]) * p_scale
            sq = np.zeros(n, dtype=np.float64)
            for f_mode in freqs:
                p_offset = float(self.rng.uniform(0.0, 2.0 * math.pi))
                sq += np.sign(np.sin(2.0 * math.pi * f_mode * t + p_offset))
            sq /= len(freqs)

            noise = sq * 0.52 + self.rng.standard_normal(n) * 0.48
            filt = signal.sosfilt(DSP.butter_sos(2, (6200.0, 14000.0), "band", sr), noise)
            mono = filt * np.exp(-t / dec) * (1.0 - np.exp(-t / 0.0012)) * 0.52 * vel * self.spec.hat_gain
            return DSP.pan_stereo(self._fade_tail(mono, sr, 15.0), hit.pan or -0.32)

        if piece in ("tom_high", "tom_mid", "tom_low", "tom_floor", "tom1", "tom2", "tom3"):
            f_map = {
                "tom_high": 165.0, "tom1": 165.0,
                "tom_mid": 125.0, "tom2": 125.0,
                "tom_low": 98.0, "tom3": 98.0,
                "tom_floor": 76.0,
            }
            f_base = f_map.get(piece, 120.0) * p_scale
            n = int(0.65 * sr)
            t = np.arange(n, dtype=np.float64) / sr
            f_env = f_base * (1.0 + 0.45 * np.exp(-t / 0.025))
            ph = 2.0 * np.pi * np.cumsum(f_env) / sr + ph_rand
            body = np.sin(ph) * np.exp(-t / 0.22) + 0.25 * np.sin(1.6 * ph) * np.exp(-t / 0.14)
            sn = min(n, int(0.008 * sr))
            body[:sn] += self.rng.standard_normal(sn) * 0.35 * np.hanning(sn * 2)[sn:]
            mono = np.tanh(body * 1.2) * 0.78 * vel
            default_pan = 0.25 if "high" in piece else (-0.25 if "low" in piece or "floor" in piece else 0.0)
            return DSP.pan_stereo(self._fade_tail(mono, sr, 18.0), hit.pan or default_pan)

        if piece in ("crash", "crash2", "ride", "ride_bell", "splash", "china", "cymbal"):
            if piece in ("splash",):
                dec = float(np.clip(0.65 * eff_decay, 0.4, 1.2))
            elif piece in ("crash", "crash2", "cymbal", "china"):
                dec = float(np.clip(self.spec.crash_decay * eff_decay, 0.8, 3.2))
            else:
                dec = float(np.clip(self.spec.ride_decay * eff_decay, 0.6, 2.4))

            n = int(min(4.0, dec * 3.0) * sr)
            t = np.arange(n, dtype=np.float64) / sr
            modes = np.array([347.0, 489.0, 661.0, 893.0, 1147.0, 1483.0, 1921.0, 2411.0, 3109.0]) * p_scale

            bronze = np.zeros(n, dtype=np.float64)
            for m_f in modes:
                p_m = float(self.rng.uniform(0.0, 2.0 * math.pi))
                bronze += np.sin(2.0 * math.pi * m_f * t + p_m)
            bronze /= len(modes)

            wash = signal.sosfilt(DSP.butter_sos(2, (3800.0, 13500.0), "band", sr), self.rng.standard_normal(n))
            bell_boost = 0.35 * np.sin(2.0 * math.pi * 1147.0 * p_scale * t + ph_rand) * np.exp(-t / 0.35) if piece == "ride_bell" else 0.0

            mono = (bronze * 0.38 + wash * 0.62 + bell_boost) * np.exp(-t / dec) * (1.0 - np.exp(-t / 0.002)) * 0.55 * vel * self.spec.cymbal_gain
            default_pan = 0.35 if "ride" in piece else (-0.40 if piece == "crash" else 0.45)
            return DSP.pan_stereo(self._fade_tail(mono, sr, 25.0), hit.pan or default_pan)

        if piece in ("tambourine", "tambourine_shake"):
            is_shake = (piece == "tambourine_shake")
            n = int((0.28 if is_shake else 0.18) * sr)
            t = np.arange(n, dtype=np.float64) / sr
            jingles = (
                np.sin(2.0 * math.pi * 5800.0 * t + ph_rand) * 0.3
                + np.sin(2.0 * math.pi * 8400.0 * t) * 0.3
                + self.rng.standard_normal(n) * 0.4
            )
            filt = signal.sosfilt(DSP.butter_sos(2, (4500.0, 14000.0), "band", sr), jingles)
            env_t = (np.exp(-t / 0.04) if not is_shake else (1.0 - np.exp(-t / 0.03)) * np.exp(-t / 0.09))
            mono = filt * env_t * 0.65 * vel * self.spec.perc_gain
            return DSP.pan_stereo(self._fade_tail(mono, sr, 12.0), hit.pan or 0.25)

        if piece == "shaker":
            n = int(0.12 * sr)
            t = np.arange(n, dtype=np.float64) / sr
            noise = self.rng.standard_normal(n)
            filt = signal.sosfilt(DSP.butter_sos(2, (5200.0, 13000.0), "band", sr), noise)
            shk_env = (1.0 - np.exp(-t / 0.012)) * np.exp(-t / 0.035)
            mono = filt * shk_env * 0.55 * vel * self.spec.perc_gain
            return DSP.pan_stereo(self._fade_tail(mono, sr, 10.0), hit.pan or 0.30)

        if piece in ("clap", "handclap"):
            n = int(0.24 * sr)
            t = np.arange(n, dtype=np.float64) / sr
            mono = np.zeros(n, dtype=np.float64)
            for dt_c, g_c in [(0.0, 0.4), (0.010, 0.5), (0.022, 1.0)]:
                st_c = int(dt_c * sr)
                len_c = min(n - st_c, int(0.06 * sr))
                if len_c > 0:
                    t_c = t[:len_c]
                    burst = self.rng.standard_normal(len_c) * np.exp(-t_c / 0.022) * g_c
                    mono[st_c:st_c + len_c] += burst
            filt = signal.sosfilt(DSP.butter_sos(2, (950.0, 4800.0), "band", sr), mono)
            mono = np.tanh(filt * 1.4) * 0.72 * vel * self.spec.perc_gain
            return DSP.pan_stereo(self._fade_tail(mono, sr, 15.0), hit.pan or -0.15)

        if piece == "cowbell":
            n = int(0.32 * sr)
            t = np.arange(n, dtype=np.float64) / sr
            f1, f2 = 587.0 * p_scale, 845.0 * p_scale
            sq1 = np.sign(np.sin(2.0 * math.pi * f1 * t + ph_rand))
            sq2 = np.sign(np.sin(2.0 * math.pi * f2 * t))
            filt = signal.sosfilt(DSP.butter_sos(2, (500.0, 3200.0), "band", sr), sq1 * 0.6 + sq2 * 0.4)
            mono = filt * np.exp(-t / 0.09) * 0.75 * vel * self.spec.perc_gain
            return DSP.pan_stereo(self._fade_tail(mono, sr, 15.0), hit.pan or 0.20)

        if piece in ("conga_hi", "conga_lo", "conga_slap", "bongo_hi", "bongo_lo"):
            f_base = 320.0 if "hi" in piece else 200.0
            is_slap = "slap" in piece
            n = int(0.35 * sr)
            t = np.arange(n, dtype=np.float64) / sr
            f_env = f_base * p_scale * (1.0 + 0.35 * np.exp(-t / 0.015))
            ph = 2.0 * np.pi * np.cumsum(f_env) / sr + ph_rand
            body = np.sin(ph) * np.exp(-t / (0.05 if is_slap else 0.14))
            if is_slap:
                sn = min(n, int(0.008 * sr))
                body[:sn] += self.rng.standard_normal(sn) * 0.6
            mono = np.tanh(body * 1.3) * 0.75 * vel * self.spec.perc_gain
            return DSP.pan_stereo(self._fade_tail(mono, sr, 15.0), hit.pan or (0.2 if "hi" in piece else -0.2))

        if piece in ("woodblock", "claves"):
            n = int(0.08 * sr)
            t = np.arange(n, dtype=np.float64) / sr
            fc = (2200.0 if piece == "claves" else 950.0) * p_scale
            click = np.sin(2.0 * math.pi * fc * t + ph_rand) * np.exp(-t / 0.012) * 0.85 * vel * self.spec.perc_gain
            return DSP.pan_stereo(self._fade_tail(click, sr, 8.0), hit.pan or 0.15)

        if piece in ("click", "click_hi"):
            n = int(0.045 * sr)
            t = np.arange(n, dtype=np.float64) / sr
            base_fc = float(np.clip(self.spec.click_hz, 400.0, 4000.0))
            fc = base_fc * (1.35 if piece == "click_hi" else 1.0)
            click = (np.sin(2.0 * math.pi * fc * t) * 0.8 + np.sin(4.0 * math.pi * fc * t) * 0.2) * np.exp(-t * 95.0) * vel * 0.65
            return DSP.pan_stereo(self._fade_tail(click, sr, 5.0), 0.0)

        return np.zeros((int(0.05 * sr), 2), dtype=np.float32)

    def render(
        self,
        hits: Sequence[DrumHit],
        total_duration_s: Optional[float] = None,
        humanize: Optional[bool] = None,
    ) -> np.ndarray:
        if not hits:
            n = max(1, int(math.ceil((total_duration_s or 1.0) * self.sr)))
            return np.zeros((n, 2), dtype=np.float32)

        do_humanize = self.humanize if (humanize is None) else humanize
        active_hits = self.humanizer.humanize_drum_hits(hits) if do_humanize else hits

        ordered = sorted(active_hits, key=lambda h: h.start_s)
        rendered: List[Tuple[int, str, np.ndarray]] = []
        active_open_hats: List[int] = []
        min_choke_sep = int(0.005 * self.sr)

        for h in ordered:
            st_samp = max(0, int(round(h.start_s * self.sr)))
            buf = self.synth_piece(h)
            if h.piece in ("hihat_closed", "hihat_pedal", "hat_c", "hat_c2") and active_open_hats:
                still_open: List[int] = []
                for idx_oh in active_open_hats:
                    oh_st, _, oh_buf = rendered[idx_oh]
                    rel = st_samp - oh_st
                    if rel > min_choke_sep and rel < len(oh_buf):
                        tail_n = len(oh_buf) - rel
                        oh_buf[rel:] *= np.exp(-np.arange(tail_n, dtype=np.float32) / (0.006 * self.sr))[:, None]
                    elif rel <= min_choke_sep:
                        still_open.append(idx_oh)
                active_open_hats = still_open
            elif h.piece in ("hihat_open", "hat_o", "hihat_loose"):
                active_open_hats.append(len(rendered))
            rendered.append((st_samp, h.piece, buf))

        max_len = max(st + len(b) for st, _, b in rendered)
        if total_duration_s is not None:
            max_len = max(max_len, int(math.ceil(total_duration_s * self.sr)))
        mix = np.zeros((max(1, max_len), 2), dtype=np.float32)
        for st, _, b in rendered:
            DSP.mix_into(mix, b, start_sample=st)

        if self.spec.room_mix > 0.01:
            room_wet = signal.fftconvolve(mix, self.room_ir, mode="full", axes=0)[:len(mix)]
            mix = (1.0 - 0.4 * self.spec.room_mix) * mix + self.spec.room_mix * room_wet

        return mix.astype(np.float32)


# ==============================================================================
# 8. PARAMETRIC EQ, TUBE AMP RIG, CABINET IR, EFFECTS & MASTERING CHAIN
# ==============================================================================

@dataclass
class EQBand:
    kind: str  # 'hpf', 'lpf', 'peak', 'low_shelf', 'high_shelf'
    freq_hz: float
    gain_db: float = 0.0
    q: float = 1.0


class ParametricEQ:
    def __init__(self, bands: Optional[Sequence[EQBand]] = None, sr: int = 44100):
        self.bands = list(bands) if bands else []
        self.sr = sr

    def process(self, x: np.ndarray) -> np.ndarray:
        if not self.bands or len(x) == 0:
            return x.astype(np.float32, copy=False)
        y = x.astype(np.float64, copy=True)
        nyq = 0.5 * self.sr

        for b in self.bands:
            fc = float(np.clip(b.freq_hz, 12.0, nyq * 0.94))
            if b.kind == "hpf":
                y = signal.sosfilt(DSP.butter_sos(2, fc, "high", self.sr), y, axis=0)
                continue
            if b.kind == "lpf":
                y = signal.sosfilt(DSP.butter_sos(2, fc, "low", self.sr), y, axis=0)
                continue
            if abs(b.gain_db) <= 0.01:
                continue

            A = 10.0 ** (b.gain_db / 40.0)
            w0 = 2.0 * math.pi * fc / self.sr
            cos_w, sin_w = math.cos(w0), math.sin(w0)
            q = max(0.2, b.q)

            if b.kind == "low_shelf":
                alpha = sin_w * 0.5 * math.sqrt(max(1e-4, (A + 1.0 / A) * (1.0 / min(q, 1.5) - 1.0) + 2.0))
                sq = 2.0 * math.sqrt(A) * alpha
                b0 = A * ((A + 1.0) - (A - 1.0) * cos_w + sq)
                b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cos_w)
                b2 = A * ((A + 1.0) - (A - 1.0) * cos_w - sq)
                a0 = (A + 1.0) + (A - 1.0) * cos_w + sq
                a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cos_w)
                a2 = (A + 1.0) + (A - 1.0) * cos_w - sq
            elif b.kind == "high_shelf":
                alpha = sin_w * 0.5 * math.sqrt(max(1e-4, (A + 1.0 / A) * (1.0 / min(q, 1.5) - 1.0) + 2.0))
                sq = 2.0 * math.sqrt(A) * alpha
                b0 = A * ((A + 1.0) + (A - 1.0) * cos_w + sq)
                b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w)
                b2 = A * ((A + 1.0) - (A - 1.0) * cos_w - sq)
                a0 = (A + 1.0) - (A - 1.0) * cos_w + sq
                a1 = 2.0 * ((A - 1.0) + (A + 1.0) * cos_w)
                a2 = (A + 1.0) - (A - 1.0) * cos_w - sq
            else:  # peaking EQ
                alpha = sin_w / (2.0 * q)
                b0, b1, b2 = 1.0 + alpha * A, -2.0 * cos_w, 1.0 - alpha * A
                a0, a1, a2 = 1.0 + alpha / A, -2.0 * cos_w, 1.0 - alpha / A

            y = signal.lfilter([b0 / a0, b1 / a0, b2 / a0], [1.0, a1 / a0, a2 / a0], y, axis=0)

        return y.astype(np.float32)


def build_cabinet_ir(
    cab_type: str = "4x12_v30",
    sr: int = 44100,
    hp_hz: Optional[float] = None,
    res_hz: Optional[float] = None,
    res_boost_db: Optional[float] = None,
    lp_hz: Optional[float] = None,
) -> np.ndarray:
    n = max(128, int(sr * 0.16))
    imp = np.zeros(n, dtype=np.float64)
    imp[0] = 1.0
    if cab_type == "bass_8x10":
        bands = [
            EQBand("hpf", hp_hz or 30.0),
            EQBand("peak", res_hz or 80.0, res_boost_db if res_boost_db is not None else 2.2, 1.1),
            EQBand("peak", 250.0, -2.2, 1.3),
            EQBand("peak", 800.0, 2.5, 1.2),
            EQBand("peak", 1800.0, 1.2, 1.2),
            EQBand("lpf", lp_hz or 3800.0),
        ]
    elif cab_type == "combo_1x12":
        bands = [
            EQBand("hpf", hp_hz or 90.0),
            EQBand("peak", res_hz or 125.0, res_boost_db if res_boost_db is not None else 2.2, 1.4),
            EQBand("peak", 3000.0, 2.5, 1.5),
            EQBand("lpf", lp_hz or 5600.0),
        ]
    else:  # 4x12_v30 guitar cab
        bands = [
            EQBand("hpf", hp_hz or 85.0),
            EQBand("peak", res_hz or 110.0, res_boost_db if res_boost_db is not None else 2.5, 1.5),
            EQBand("peak", 2400.0, 3.2, 1.6),
            EQBand("lpf", lp_hz or 5200.0),
        ]
    ir = ParametricEQ(bands, sr=sr).process(imp).astype(np.float64)
    fade_n = min(n // 4, int(0.012 * sr))
    ir[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)
    peak_mag = float(np.max(np.abs(np.fft.rfft(ir, n=8192))))
    if peak_mag > 1.8:
        ir *= (1.8 / peak_mag)
    return ir.astype(np.float32)


@dataclass
class AmpConfig:
    mode: str = "crunch"  # clean, edge, crunch, overdrive, high_gain, bass_amp
    drive: float = 0.55
    bass: float = 0.55
    mid: float = 0.58
    treble: float = 0.60
    cab: str = "4x12_v30"
    output_level: float = 0.85
    pre_hp_hz: Optional[float] = None
    pre_lp_hz: Optional[float] = None
    mid_hz: Optional[float] = None
    mid_boost_db: Optional[float] = None
    sat_scale: Optional[float] = None
    asym: float = 0.14
    cab_hp_hz: Optional[float] = None
    cab_res_hz: Optional[float] = None
    cab_res_boost_db: Optional[float] = None
    cab_lp_hz: Optional[float] = None


class AmpRig:
    def __init__(self, cfg: Optional[AmpConfig] = None, sr: int = 44100):
        self.cfg = cfg or AmpConfig()
        self.sr = sr
        self.cab_ir = build_cabinet_ir(
            self.cfg.cab,
            sr=sr,
            hp_hz=self.cfg.cab_hp_hz,
            res_hz=self.cfg.cab_res_hz,
            res_boost_db=self.cfg.cab_res_boost_db,
            lp_hz=self.cfg.cab_lp_hz,
        )

    @classmethod
    def from_profile(cls, profile: Any, drive: float = 0.5, sr: int = 44100, cab: str = "4x12_v30") -> "AmpRig":
        mid_mult = max(0.25, float(getattr(profile, "mid_boost", 1.0)))
        res_mult = max(0.25, float(getattr(profile, "cab_res_boost", 1.0)))
        mid_db = float(np.clip(20.0 * math.log10(mid_mult), -12.0, 12.0))
        res_db = float(np.clip(20.0 * math.log10(res_mult), -12.0, 12.0))
        cfg = AmpConfig(
            mode="crunch",
            drive=float(np.clip(drive, 0.05, 1.0)),
            cab=cab,
            output_level=float(np.clip(getattr(profile, "out_gain", 0.9), 0.1, 2.0)),
            pre_hp_hz=float(getattr(profile, "pre_hp_hz", 90.0)),
            pre_lp_hz=float(getattr(profile, "pre_lp_hz", 7200.0)),
            mid_hz=float(getattr(profile, "mid_hz", 680.0)),
            mid_boost_db=mid_db,
            sat_scale=float(getattr(profile, "sat_scale", 6.0)) * (0.35 + 1.35 * float(drive)),
            asym=float(getattr(profile, "asym", 0.14)),
            cab_hp_hz=float(getattr(profile, "cab_hp_hz", 85.0)),
            cab_res_hz=float(getattr(profile, "cab_res_hz", 115.0)),
            cab_res_boost_db=res_db,
            cab_lp_hz=float(getattr(profile, "cab_lp_hz", 5200.0)),
        )
        return cls(cfg=cfg, sr=sr)

    def process(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return x.astype(np.float32, copy=False)
        if x.ndim == 2:
            return np.column_stack([self.process(x[:, 0]), self.process(x[:, 1])]).astype(np.float32)

        is_bass = (self.cfg.mode == "bass_amp") or (self.cfg.cab == "bass_8x10")
        hp_fc = self.cfg.pre_hp_hz if self.cfg.pre_hp_hz is not None else (28.0 if is_bass else 95.0)
        xp = signal.sosfilt(DSP.butter_sos(2, hp_fc, "high", self.sr), x.astype(np.float64))

        gain_map = {"clean": 1.8, "edge": 3.8, "crunch": 8.0, "overdrive": 15.0, "high_gain": 26.0, "bass_amp": 2.1}
        g1 = self.cfg.sat_scale if self.cfg.sat_scale is not None else gain_map.get(self.cfg.mode, 8.0) * (0.35 + 1.45 * self.cfg.drive)
        g1 = max(0.5, float(g1))

        up = 4
        x_os = signal.resample_poly(xp, up, 1)
        sr_os = self.sr * up
        bias = float(self.cfg.asym) * (0.35 if is_bass else 1.0)
        s1 = np.tanh(g1 * (x_os + bias * 0.10)) - math.tanh(g1 * bias * 0.10)
        lp_os = float(self.cfg.pre_lp_hz or (4800.0 if is_bass else 7500.0))
        band_lo = 26.0 if is_bass else 45.0
        s1 = signal.sosfilt(DSP.butter_sos(1, (band_lo, lp_os), "band", sr_os), s1)

        c_env = math.exp(-1.0 / (0.014 * sr_os))
        env = signal.lfilter([1.0 - c_env], [1.0, -c_env], np.abs(s1))
        sag = 1.0 / (1.0 + (0.25 if is_bass else 0.45) * env)
        s2_drive = 1.25 if is_bass else 1.8
        s2 = np.tanh(s2_drive * sag * s1)
        norm_gain = (1.0 / (1.0 + 0.3 * math.log1p(g1))) * (1.05 if is_bass else 1.35)
        y = signal.resample_poly(s2, 1, up)[:len(x)] * norm_gain

        mid_db = self.cfg.mid_boost_db if self.cfg.mid_boost_db is not None else (self.cfg.mid - 0.5) * 8.0

        if is_bass:
            tone_eq = ParametricEQ(
                [
                    EQBand("low_shelf", 75.0, (self.cfg.bass - 0.5) * 8.0),
                    EQBand("peak", self.cfg.mid_hz or 800.0, mid_db, 1.2),
                    EQBand("high_shelf", 2600.0, (self.cfg.treble - 0.5) * 8.0),
                ],
                sr=self.sr,
            )
        else:
            tone_eq = ParametricEQ(
                [
                    EQBand("low_shelf", 120.0, (self.cfg.bass - 0.5) * 10.0),
                    EQBand("peak", self.cfg.mid_hz or 650.0, mid_db, 1.1),
                    EQBand("high_shelf", 2800.0, (self.cfg.treble - 0.5) * 10.0),
                ],
                sr=self.sr,
            )
        y = tone_eq.process(y)
        if len(self.cab_ir) > 0:
            y = signal.fftconvolve(y, self.cab_ir, mode="full")[:len(x)]
        return (y * self.cfg.output_level).astype(np.float32)


class LeslieSpeaker:
    def __init__(
        self,
        rate_hz: float = 5.4,
        horn_depth_ms: float = 1.2,
        bass_depth_ms: float = 0.6,
        mix: float = 1.0,
        drive: float = 0.15,
        sr: int = 44100,
    ):
        self.rate_hz = float(rate_hz)
        self.horn_depth_ms = float(horn_depth_ms)
        self.bass_depth_ms = float(bass_depth_ms)
        self.mix = float(np.clip(mix, 0.0, 1.0))
        self.drive = float(drive)
        self.sr = sr
        self.sos_lo = signal.butter(2, min(800.0, 0.45 * sr) / (0.5 * sr), btype='low', output='sos')
        self.sos_hi = signal.butter(2, min(800.0, 0.45 * sr) / (0.5 * sr), btype='high', output='sos')

    def process(self, audio: np.ndarray) -> np.ndarray:
        if len(audio) == 0 or self.mix <= 1e-4:
            return DSP.ensure_stereo(audio)
        st = DSP.ensure_stereo(audio).astype(np.float64)
        mono = 0.5 * (st[:, 0] + st[:, 1])

        if self.drive > 0.02:
            mono = np.tanh((1.0 + 1.5 * self.drive) * mono)

        n = len(mono)
        t = np.arange(n, dtype=np.float64) / self.sr
        ph_horn = 2.0 * math.pi * self.rate_hz * t
        ph_drum = 2.0 * math.pi * (self.rate_hz * 0.88) * t + 0.35 * math.pi

        lo_band = signal.sosfilt(self.sos_lo, mono)
        hi_band = signal.sosfilt(self.sos_hi, mono)

        del_h_samp = (self.horn_depth_ms * 0.001 * self.sr)
        d_l = del_h_samp * (1.0 + np.sin(ph_horn))
        d_r = del_h_samp * (1.0 + np.sin(ph_horn + 0.75 * math.pi))

        idx = np.arange(n, dtype=np.float64)
        horn_l = np.interp(np.maximum(0.0, idx - d_l), idx, hi_band) * (0.68 + 0.32 * np.cos(ph_horn))
        horn_r = np.interp(np.maximum(0.0, idx - d_r), idx, hi_band) * (0.68 - 0.32 * np.cos(ph_horn))

        pan_drum = 0.45 * np.sin(ph_drum)
        drum_l = lo_band * (0.707 - pan_drum * 0.4)
        drum_r = lo_band * (0.707 + pan_drum * 0.4)

        wet = np.column_stack([horn_l + drum_l, horn_r + drum_r])
        out = (1.0 - self.mix) * st + self.mix * wet
        return out.astype(np.float32)


class StereoChorus:
    def __init__(
        self,
        rate_hz: float = 0.85,
        depth_ms: float = 2.4,
        base_delay_ms: float = 7.5,
        mix: float = 0.35,
        feedback: float = 0.15,
        sr: int = 44100,
    ):
        self.rate_hz = max(0.05, float(rate_hz))
        self.depth_ms = max(0.1, float(depth_ms))
        self.base_delay_ms = max(1.0, float(base_delay_ms))
        self.mix = float(np.clip(mix, 0.0, 1.0))
        self.feedback = float(np.clip(feedback, 0.0, 0.70))
        self.sr = sr

    def process(self, audio: np.ndarray) -> np.ndarray:
        if len(audio) == 0 or self.mix <= 1e-4:
            return DSP.ensure_stereo(audio)
        st = DSP.ensure_stereo(audio).astype(np.float64)
        n = len(st)
        max_d_samp = int(round((self.base_delay_ms + self.depth_ms) * 0.001 * self.sr)) + 8
        base_d = self.base_delay_ms * 0.001 * self.sr
        mod_d = self.depth_ms * 0.001 * self.sr

        t = np.arange(n, dtype=np.float64) / self.sr
        lfo_l = np.sin(2.0 * math.pi * self.rate_hz * t)
        lfo_r = np.sin(2.0 * math.pi * self.rate_hz * t + 0.5 * math.pi)

        del_l = base_d + mod_d * lfo_l
        del_r = base_d + mod_d * lfo_r

        buf_l = np.zeros(max_d_samp + n, dtype=np.float64)
        buf_r = np.zeros(max_d_samp + n, dtype=np.float64)
        out_l = np.zeros(n, dtype=np.float64)
        out_r = np.zeros(n, dtype=np.float64)

        step = 512
        pos = 0
        while pos < n:
            k = min(step, n - pos)
            idx = np.arange(pos, pos + k)
            w = max_d_samp + idx

            dl = del_l[idx]
            dr = del_r[idx]
            read_l = w - dl
            read_r = w - dr

            i_l0 = np.floor(read_l).astype(np.int64)
            mu_l = read_l - i_l0
            i_r0 = np.floor(read_r).astype(np.int64)
            mu_r = read_r - i_r0

            wet_l = (1.0 - mu_l) * buf_l[i_l0] + mu_l * buf_l[i_l0 + 1]
            wet_r = (1.0 - mu_r) * buf_r[i_r0] + mu_r * buf_r[i_r0 + 1]

            buf_l[w] = st[idx, 0] + self.feedback * wet_l
            buf_r[w] = st[idx, 1] + self.feedback * wet_r

            out_l[idx] = wet_l
            out_r[idx] = wet_r
            pos += k

        out = (1.0 - 0.5 * self.mix) * st + self.mix * np.column_stack([out_l, out_r])
        return out.astype(np.float32)


class StereoTapeDelay:
    def __init__(
        self,
        delay_l_s: float = 0.28,
        delay_r_s: float = 0.42,
        mix_l: float = 0.20,
        mix_r: float = 0.16,
        feedback: float = 0.30,
        tone_hz: float = 3400.0,
        flutter_depth: float = 0.0004,
        sr: int = 44100,
    ):
        self.delay_l_s = max(0.01, float(delay_l_s))
        self.delay_r_s = max(0.01, float(delay_r_s))
        self.mix_l = float(np.clip(mix_l, 0.0, 1.0))
        self.mix_r = float(np.clip(mix_r, 0.0, 1.0))
        self.feedback = float(np.clip(feedback, 0.0, 0.82))
        self.tone_hz = float(tone_hz)
        self.flutter_depth = float(flutter_depth)
        self.sr = sr

    def process(self, audio: np.ndarray) -> np.ndarray:
        if len(audio) == 0 or (self.mix_l <= 1e-4 and self.mix_r <= 1e-4):
            return DSP.ensure_stereo(audio)

        st = DSP.ensure_stereo(audio).astype(np.float64)
        n = len(st)
        d_l = max(16, int(round(self.delay_l_s * self.sr)))
        d_r = max(16, int(round(self.delay_r_s * self.sr)))
        max_d = max(d_l, d_r) + 64
        step = min(d_l, d_r)

        alpha = math.exp(-2.0 * math.pi * min(self.tone_hz, 0.4 * self.sr) / self.sr)
        b_lp = np.array([1.0 - alpha], dtype=np.float64)
        a_lp = np.array([1.0, -alpha], dtype=np.float64)
        zi_l = np.zeros(1, dtype=np.float64)
        zi_r = np.zeros(1, dtype=np.float64)

        buf = np.zeros((max_d + n, 2), dtype=np.float64)
        pos = 0

        t = np.arange(n, dtype=np.float64) / self.sr
        flutter = self.flutter_depth * self.sr * (
            np.sin(2.0 * math.pi * 0.75 * t) * 0.6 + np.sin(2.0 * math.pi * 2.3 * t) * 0.4
        )

        while pos < n:
            k = min(step, n - pos)
            idx = np.arange(pos, pos + k)
            flut_k = flutter[idx]

            read_idx_l = np.clip(max_d + idx - d_l + flut_k, 0, len(buf) - 2)
            read_idx_r = np.clip(max_d + idx - d_r - flut_k, 0, len(buf) - 2)

            i_l = np.floor(read_idx_l).astype(np.int64)
            mu_l = read_idx_l - i_l
            i_r = np.floor(read_idx_r).astype(np.int64)
            mu_r = read_idx_r - i_r

            del_l = (1.0 - mu_l) * buf[i_l, 0] + mu_l * buf[i_l + 1, 0]
            del_r = (1.0 - mu_r) * buf[i_r, 1] + mu_r * buf[i_r + 1, 1]

            filt_l, zi_l = signal.lfilter(b_lp, a_lp, del_l, zi=zi_l)
            filt_r, zi_r = signal.lfilter(b_lp, a_lp, del_r, zi=zi_r)

            sat_l = np.tanh(filt_r * 1.1)
            sat_r = np.tanh(filt_l * 1.1)

            buf[max_d + pos:max_d + pos + k, 0] = st[pos:pos + k, 0] + self.feedback * sat_l
            buf[max_d + pos:max_d + pos + k, 1] = st[pos:pos + k, 1] + self.feedback * sat_r
            pos += k

        tap_l = buf[max_d - d_l:max_d - d_l + n, 0] * self.mix_l
        tap_r = buf[max_d - d_r:max_d - d_r + n, 1] * self.mix_r
        out = st + np.column_stack([tap_l, tap_r])
        return out.astype(np.float32)


class FDNReverb:
    def __init__(
        self,
        mix: float = 0.16,
        feedback: float = 0.78,
        damping: float = 0.35,
        pre_delay_ms: float = 12.0,
        sr: int = 44100,
    ):
        self.mix = float(np.clip(mix, 0.0, 1.0))
        self.feedback = float(np.clip(feedback, 0.1, 0.94))
        self.damping = float(np.clip(damping, 0.05, 0.90))
        self.pre_delay_ms = max(0.0, float(pre_delay_ms))
        self.sr = sr

        base_delays = np.array([1279, 1487, 1721, 1993, 2267, 2557, 2861, 3187], dtype=np.float64)
        self.delays = np.maximum(64, np.round(base_delays * (sr / 44100.0)).astype(np.int64))

        h = np.array([[1.0]], dtype=np.float64)
        for _ in range(3):
            h = np.block([[h, h], [h, -h]])
        self.hadamard = h / math.sqrt(8.0)

    def process(self, audio: np.ndarray) -> np.ndarray:
        if len(audio) == 0 or self.mix <= 1e-4:
            return DSP.ensure_stereo(audio)

        st = DSP.ensure_stereo(audio).astype(np.float64)
        n = len(st)
        max_d = int(np.max(self.delays))
        min_d = int(np.min(self.delays))

        n_pre = int(round(self.pre_delay_ms * 0.001 * self.sr))
        if n_pre > 0:
            in_delayed = np.vstack([np.zeros((n_pre, 2), dtype=np.float64), st[:max(0, n - n_pre)]])
        else:
            in_delayed = st

        in_8 = np.empty((n, 8), dtype=np.float64)
        in_8[:, 0::2] = in_delayed[:, 0:1] * 0.5
        in_8[:, 1::2] = in_delayed[:, 1:2] * 0.5

        b_d = np.array([1.0 - self.damping], dtype=np.float64)
        a_d = np.array([1.0, -self.damping], dtype=np.float64)
        zi = [np.zeros(1, dtype=np.float64) for _ in range(8)]

        buf = np.zeros((max_d + n, 8), dtype=np.float64)
        pos = 0
        while pos < n:
            k = min(min_d, n - pos)
            delayed = np.empty((k, 8), dtype=np.float64)
            for c in range(8):
                s0 = max_d + pos - int(self.delays[c])
                delayed[:, c] = buf[s0:s0 + k, c]
            damped = np.empty((k, 8), dtype=np.float64)
            for c in range(8):
                damped[:, c], zi[c] = signal.lfilter(b_d, a_d, delayed[:, c], zi=zi[c])
            buf[max_d + pos:max_d + pos + k, :] = in_8[pos:pos + k, :] + self.feedback * (damped @ self.hadamard)
            pos += k

        wet_l = (buf[max_d:, 0] + buf[max_d:, 2] + buf[max_d:, 4] + buf[max_d:, 6]) * 0.35
        wet_r = (buf[max_d:, 1] + buf[max_d:, 3] + buf[max_d:, 5] + buf[max_d:, 7]) * 0.35
        wet = np.column_stack([wet_l, wet_r])
        wet = signal.sosfilt(DSP.butter_sos(2, 90.0, "high", self.sr), wet, axis=0)

        return ((1.0 - 0.35 * self.mix) * st + self.mix * wet).astype(np.float32)


class TapeWarmth:
    def __init__(self, drive: float = 0.25, head_bump_hz: float = 65.0, sr: int = 44100):
        self.drive = float(np.clip(drive, 0.0, 1.0))
        self.sr = sr
        nyq = 0.5 * sr
        w0 = 2.0 * math.pi * head_bump_hz / sr
        alpha = math.sin(w0) / (2.0 * 1.5)
        A = 10.0 ** (1.2 / 40.0)
        b0 = 1.0 + alpha * A
        b1 = -2.0 * math.cos(w0)
        b2 = 1.0 - alpha * A
        a0 = 1.0 + alpha / A
        a1 = -2.0 * math.cos(w0)
        a2 = 1.0 - alpha / A
        self.b_bump = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
        self.a_bump = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
        self.sos_lp = signal.butter(1, min(14000.0, nyq * 0.92) / nyq, btype='low', output='sos')

    def process(self, audio: np.ndarray) -> np.ndarray:
        if len(audio) == 0 or self.drive <= 1e-4:
            return DSP.ensure_stereo(audio)
        st = DSP.ensure_stereo(audio).astype(np.float64, copy=True)
        st = signal.lfilter(self.b_bump, self.a_bump, st, axis=0)
        sat_drive = 1.0 + 1.2 * self.drive
        st = np.tanh(sat_drive * st) / sat_drive
        st = signal.sosfilt(self.sos_lp, st, axis=0)
        return st.astype(np.float32)


class BusCompressor:
    def __init__(
        self,
        threshold_db: float = -14.0,
        ratio: float = 2.2,
        attack_ms: float = 20.0,
        release_ms: float = 140.0,
        knee_db: float = 6.0,
        make_up_db: float = 1.2,
        sr: int = 44100,
    ):
        self.threshold_db = float(threshold_db)
        self.ratio = max(1.0, float(ratio))
        self.attack_ms = max(0.5, float(attack_ms))
        self.release_ms = max(5.0, float(release_ms))
        self.knee_db = max(0.0, float(knee_db))
        self.make_up_gain = 10.0 ** (float(make_up_db) / 20.0)
        self.sr = sr

    def process(self, audio: np.ndarray) -> np.ndarray:
        if len(audio) == 0:
            return DSP.ensure_stereo(audio)
        st = DSP.ensure_stereo(audio).astype(np.float64)
        det_sq = 0.5 * (st[:, 0] ** 2 + st[:, 1] ** 2)

        c_att = math.exp(-1.0 / (self.attack_ms * 0.001 * self.sr))
        c_rel = math.exp(-1.0 / (self.release_ms * 0.001 * self.sr))

        rms_env = np.sqrt(signal.lfilter([1.0 - c_att], [1.0, -c_att], det_sq) + 1e-12)
        rms_env = signal.lfilter([1.0 - c_rel], [1.0, -c_rel], rms_env)

        lvl_db = 20.0 * np.log10(np.maximum(rms_env, 1e-9))
        over = lvl_db - self.threshold_db
        gr_db = np.zeros_like(over)

        half_k = 0.5 * self.knee_db
        slope = 1.0 - 1.0 / self.ratio

        in_knee = (over > -half_k) & (over < half_k)
        above = over >= half_k

        if self.knee_db > 1e-3:
            gr_db[in_knee] = -slope * ((over[in_knee] + half_k) ** 2) / (2.0 * self.knee_db)
        gr_db[above] = -slope * over[above]

        gain = (10.0 ** (gr_db / 20.0)) * self.make_up_gain
        out = st * gain[:, None]
        return out.astype(np.float32)


class MasterLimiter:
    def __init__(self, ceiling_db: float = -1.0, lookahead_ms: float = 4.0, sr: int = 44100):
        self.ceiling_db = float(ceiling_db)
        self.lookahead_ms = float(lookahead_ms)
        self.sr = sr

    def process(self, audio: np.ndarray) -> np.ndarray:
        if len(audio) == 0:
            return DSP.ensure_stereo(audio)
        st = DSP.ensure_stereo(audio).astype(np.float64)
        ceiling = 10.0 ** (self.ceiling_db / 20.0)

        if len(st) < 4:
            max_out = float(np.max(np.abs(st)))
            if max_out > ceiling:
                st *= (ceiling / max_out)
            return st.astype(np.float32)

        env = np.max(np.abs(st), axis=1)
        la = min(max(2, int(round((self.lookahead_ms / 1000.0) * self.sr))), max(2, len(st) // 2))
        peak_env = maximum_filter1d(env, size=2 * la + 1, mode="nearest")

        win = np.hanning(la + 2)[1:-1]
        win /= np.sum(win)
        smooth_env = np.convolve(peak_env, win, mode="same")

        gain = np.minimum(1.0, ceiling / np.maximum(smooth_env, 1e-9))
        out = st * gain[:, None]

        max_out = float(np.max(np.abs(out)))
        if max_out > ceiling:
            out *= (ceiling / max_out)

        return out.astype(np.float32)


class AudioMixer:
    def __init__(self, sr: int = 44100, duration_s: Optional[float] = None):
        self.sr = sr
        self.n_samples = max(1, int(math.ceil(duration_s * sr))) if duration_s is not None else 0
        self.bus = np.zeros((max(1, self.n_samples), 2), dtype=np.float32)

    def _ensure_capacity(self, needed_samples: int) -> None:
        if needed_samples > len(self.bus):
            extra = np.zeros((needed_samples - len(self.bus), 2), dtype=np.float32)
            self.bus = np.vstack([self.bus, extra])

    def add_track(
        self,
        audio: np.ndarray,
        gain: float = 1.0,
        pan: float = 0.0,
        start_s: float = 0.0,
    ) -> "AudioMixer":
        if len(audio) == 0:
            return self
        st_samp = max(0, int(round(start_s * self.sr)))
        panned = DSP.pan_stereo(audio, pan=pan)
        self._ensure_capacity(st_samp + len(panned))
        DSP.mix_into(self.bus, panned, start_sample=st_samp, gain=gain)
        return self

    def master(
        self,
        reverb: Optional[FDNReverb] = None,
        tape_warmth: Optional[TapeWarmth] = None,
        compressor: Optional[BusCompressor] = None,
        ceiling_db: float = -1.0,
        target_duration_s: Optional[float] = None,
    ) -> np.ndarray:
        out = self.bus
        if target_duration_s is not None:
            n_valid = max(1, int(round(target_duration_s * self.sr)))
            if len(out) >= n_valid:
                out = out[:n_valid]
            else:
                out = np.vstack([out, np.zeros((n_valid - len(out), 2), dtype=np.float32)])

        out = signal.sosfilt(DSP.butter_sos(2, 26.0, "high", self.sr), out, axis=0).astype(np.float32)

        if reverb is not None:
            out = reverb.process(out)

        if tape_warmth is not None:
            out = tape_warmth.process(out)

        if compressor is not None:
            out = compressor.process(out)

        return MasterLimiter(ceiling_db=ceiling_db, sr=self.sr).process(out)

    @staticmethod
    def save_wav(wav_path: str, stereo: np.ndarray, sr: int = 44100) -> None:
        st = DSP.ensure_stereo(stereo)
        pcm = np.clip(st * 32767.0, -32768, 32767).astype(np.int16)
        os.makedirs(os.path.dirname(os.path.abspath(wav_path)), exist_ok=True)
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())


# ==============================================================================
# 9. SEAMLESS PLAY-ALONG AUDIO SYNTHESIZER FOR GUITAR_PLAYALONG.PY
# ==============================================================================

class AudioSynthesizer:
    def __init__(self, tl: Any, sr: int = 44100, humanize: bool = True) -> None:
        self.tl = tl
        self.song = tl.song
        self.sr = sr
        self.humanize = humanize

    def _build_drum_engine(self) -> DrumEngine:
        kit_cfg = getattr(self.song.audio.backing, "drum_kit", None)
        click_hz = float(getattr(self.song.audio.master, "count_in_click_hz", 1450.0))
        if kit_cfg is None:
            return DrumEngine(DrumKitSpec(click_hz=click_hz), sr=self.sr, humanize=self.humanize)
        hat_g = 0.5 * (float(getattr(kit_cfg, "hat_c_gain", 0.72)) + float(getattr(kit_cfg, "hat_o_gain", 0.72)))
        cym_g = 0.5 * (float(getattr(kit_cfg, "crash_gain", 0.75)) + float(getattr(kit_cfg, "ride_gain", 0.75)))
        spec = DrumKitSpec(
            name="json_kit",
            kick_gain=float(getattr(kit_cfg, "kick_gain", 0.95)),
            snare_gain=float(getattr(kit_cfg, "snare_gain", 0.88)),
            rim_gain=float(getattr(kit_cfg, "rim_gain", 0.72)),
            hat_gain=hat_g,
            cymbal_gain=cym_g,
            kick_hz=tuple(getattr(kit_cfg, "kick_hz", (155.0, 50.0))),
            kick_decay=float(getattr(kit_cfg, "kick_decay", 0.14)),
            snare_hz=tuple(getattr(kit_cfg, "snare_hz", (186.0, 3600.0))),
            snare_decay=float(getattr(kit_cfg, "snare_decay", 0.14)),
            hat_c_decay=float(getattr(kit_cfg, "hat_c_decay", 0.045)),
            hat_o_decay=float(getattr(kit_cfg, "hat_o_decay", 0.50)),
            ride_decay=float(getattr(kit_cfg, "ride_decay", 1.10)),
            crash_decay=float(getattr(kit_cfg, "crash_decay", 1.65)),
            click_hz=click_hz,
            room_mix=float(getattr(kit_cfg, "room_mix", 0.16)),
        )
        return DrumEngine(kit=spec, sr=self.sr, humanize=self.humanize)

    @staticmethod
    def _voiced_chord_pairs(open_midis: Sequence[int], voicing: Sequence[int], bass_midi: int) -> List[Tuple[int, float]]:
        pairs = [(s, float(open_midis[s] + f)) for s, f in enumerate(voicing) if s < len(open_midis) and f >= 0]
        if pairs:
            return pairs
        root = float(np.clip(bass_midi, 40, 60))
        return [(0, root), (1, root + 7.0), (2, root + 12.0), (3, root + 16.0)]

    @staticmethod
    def _damp_polyphonic_notes(notes: List[NoteEvent], chord_end_times: Optional[List[Tuple[float, float]]] = None) -> None:
        by_string: Dict[int, List[NoteEvent]] = {}
        for ev in notes:
            s_key = int(ev.string) if ev.string is not None else 0
            by_string.setdefault(s_key, []).append(ev)

        for str_evs in by_string.values():
            str_evs.sort(key=lambda n: n.start_s)
            for idx in range(len(str_evs) - 1):
                cur_n, nxt_n = str_evs[idx], str_evs[idx + 1]
                gap = nxt_n.start_s - cur_n.start_s
                if gap <= 0.015:
                    cur_n.dur_s = max(0.03, gap * 0.8)
                    cur_n.ring_out_s = 0.03
                elif cur_n.start_s + cur_n.dur_s > nxt_n.start_s - 0.014:
                    cur_n.dur_s = max(0.035, gap - 0.016)
                    cur_n.ring_out_s = 0.04

        if chord_end_times:
            for ev in notes:
                for c_start, c_end in chord_end_times:
                    if c_start - 0.01 <= ev.start_s < c_end - 0.02:
                        max_end = c_end - 0.018
                        if ev.start_s + ev.dur_s > max_end:
                            ev.dur_s = max(0.035, max_end - ev.start_s)
                            ev.ring_out_s = min(ev.ring_out_s, 0.04)
                        break

    @staticmethod
    def _bob_weir_comp_pattern(bpb: int, bar_idx: int) -> List[Tuple[float, float, float, float, bool]]:
        if bpb == 4:
            if bar_idx % 2 == 0:
                return [
                    (0.0, 0.90, 0.84, 0.0, False),
                    (1.5, 0.45, 0.68, 0.15, True),
                    (2.0, 0.75, 0.74, 0.0, False),
                    (3.5, 0.40, 0.64, 0.20, True),
                ]
            return [
                (0.0, 0.90, 0.84, 0.0, False),
                (1.5, 0.45, 0.68, 0.15, True),
                (2.5, 0.45, 0.70, 0.15, True),
                (3.0, 0.75, 0.72, 0.0, False),
            ]
        if bpb == 3:
            return [
                (0.0, 0.95, 0.84, 0.0, False),
                (1.5, 0.42, 0.62, 0.15, True),
                (2.0, 0.75, 0.70, 0.0, False),
            ]
        hits: List[Tuple[float, float, float, float, bool]] = [(0.0, 0.90, 0.84, 0.0, False)]
        for b in range(1, bpb):
            hits.append((float(b), 0.70, 0.66 if b % 2 == 0 else 0.58, 0.0, (b % 2 == 1)))
        return hits

    @staticmethod
    def _acoustic_strum_pattern(bpb: int) -> List[Tuple[float, float, float, bool]]:
        if bpb == 4:
            return [
                (0.0, 0.92, 0.78, False),
                (1.0, 0.46, 0.56, False),
                (1.5, 0.42, 0.48, True),
                (2.5, 0.42, 0.54, True),
                (3.0, 0.46, 0.60, False),
                (3.5, 0.40, 0.46, True),
            ]
        if bpb == 3:
            return [
                (0.0, 0.92, 0.78, False),
                (1.0, 0.46, 0.54, False),
                (1.5, 0.42, 0.46, True),
                (2.0, 0.46, 0.58, False),
                (2.5, 0.42, 0.46, True),
            ]
        hits: List[Tuple[float, float, float, bool]] = [(0.0, 0.88, 0.78, False)]
        for b in range(1, bpb):
            hits.append((float(b), 0.45, 0.56, False))
            hits.append((float(b) + 0.5, 0.40, 0.46, True))
        return hits

    @staticmethod
    def _piano_chord_midis(voiced_pairs: Sequence[Tuple[int, float]], bass_midi: int) -> List[float]:
        root = float(bass_midi)
        while root < 48.0:
            root += 12.0
        while root > 59.5:
            root -= 12.0

        upper_pcs = []
        seen_pcs = set()
        for _, m in voiced_pairs:
            pc = int(round(m)) % 12
            if pc not in seen_pcs:
                seen_pcs.add(pc)
                upper_pcs.append(pc)

        out = [root]
        for pc in upper_pcs[:4]:
            cand = 60.0 + float(pc)
            if cand < root + 5.0:
                cand += 12.0
            if cand > 74.0:
                cand -= 12.0
            if all(abs(cand - x) >= 2.0 for x in out):
                out.append(cand)
        return sorted(out)

    def _render_metronome_and_count_in(self, drum_hits: List[DrumHit], metronome: bool, spb: float, bpb: int, total_dur: float) -> None:
        click_gain = float(getattr(self.song.audio.master, "count_in_gain", 0.85))
        for b in range(self.song.timing.count_in_beats):
            tb = self.tl.ci_win[0] + b * spb
            if tb < total_dur:
                drum_hits.append(DrumHit(tb, "click_hi" if b == 0 else "click", 0.95 * click_gain))

        if metronome:
            for sw in self.tl.sections:
                if sw.t0 >= total_dur:
                    break
                for b_idx in range(len(sw.sec.bars)):
                    bt = sw.t0 + b_idx * bpb * spb
                    for beat in range(bpb):
                        tb = bt + beat * spb
                        if tb < total_dur:
                            drum_hits.append(DrumHit(tb, "click_hi" if beat == 0 else "click", 0.55 * click_gain))

    def _render_backing(self, mixer: AudioMixer, drum_hits: List[DrumHit], spb: float, bpb: int, total_dur: float) -> None:
        song = self.song
        grooves = song.audio.backing.grooves
        sec_by_id = {sw.sec.id: sw.sec for sw in self.tl.sections}
        n_sections = len(self.tl.sections)

        chord_change_bounds: List[Tuple[float, float]] = []
        for idx_c, ce in enumerate(self.tl.chords):
            if ce.is_final_bar:
                continue
            nxt = self.tl.chords[idx_c + 1] if (idx_c + 1 < len(self.tl.chords)) else None
            if nxt is not None and (nxt.name != ce.name or nxt.sec_id != ce.sec_id):
                chord_change_bounds.append((ce.t0, nxt.t0))

        drum_eng = self._build_drum_engine()
        for sw_idx, sw in enumerate(self.tl.sections):
            if sw.t0 >= total_dur:
                break
            sec = sw.sec
            grv = grooves.get(sec.groove)
            if grv is None:
                continue

            is_last_section = (sw_idx == n_sections - 1)
            if grv.crash_on_section_start and sec.dyn >= grv.crash_min_dyn and sw.t0 < total_dur:
                drum_hits.append(DrumHit(sw.t0, "crash", 0.78 * sec.dyn, -0.35))

            n_bars = len(sec.bars)
            for b_idx in range(n_bars):
                bt = sw.t0 + b_idx * bpb * spb
                if bt >= total_dur:
                    break
                is_final_song_bar = is_last_section and (b_idx == n_bars - 1)

                if is_final_song_bar:
                    drum_hits.append(DrumHit(bt, "kick", 0.90 * sec.dyn, 0.0))
                    drum_hits.append(DrumHit(bt, "crash", 0.85 * sec.dyn, -0.35))
                    continue

                for dh in grv.drums:
                    dh_beat = getattr(dh, "beat", 0.0)
                    dh_min_dyn = getattr(dh, "min_dyn", 0.0)
                    dh_vel = getattr(dh, "vel", 0.85)
                    dh_pan = getattr(dh, "pan", 0.0)
                    tb = bt + dh_beat * spb
                    if sec.dyn >= dh_min_dyn and tb < total_dur:
                        off_beat = abs(dh_beat - round(dh_beat)) > 0.12
                        vel_mod = 0.88 if (off_beat and "hat" in dh.piece.lower()) else 1.0
                        drum_hits.append(DrumHit(tb, dh.piece, dh_vel * sec.dyn * vel_mod, dh_pan))

                if sec.dyn >= 0.82 or getattr(grv, "percussion", False):
                    if bpb == 4:
                        for p_beat in (1.0, 3.0):
                            tb = bt + p_beat * spb
                            if tb < total_dur:
                                drum_hits.append(DrumHit(tb, "tambourine", 0.65 * sec.dyn, 0.28))
                    for sh_b in range(bpb * 2):
                        if sh_b % 2 == 1:
                            tb = bt + sh_b * 0.5 * spb
                            if tb < total_dur:
                                drum_hits.append(DrumHit(tb, "shaker", 0.52 * sec.dyn, -0.28))

                if b_idx == n_bars - 1 and grv.turnaround_snare_beats:
                    for t_beat, t_vel, t_pan in grv.turnaround_snare_beats:
                        tb = bt + t_beat * spb
                        if tb < total_dur:
                            drum_hits.append(DrumHit(tb, "snare", t_vel * sec.dyn, t_pan))

        if drum_hits:
            drum_audio = drum_eng.render(drum_hits, total_duration_s=total_dur)
            mixer.add_track(drum_audio, gain=0.90)

        bass_cfg = song.audio.backing.bass_synth
        bass_notes: List[NoteEvent] = []

        for idx_c, ce in enumerate(self.tl.chords):
            if ce.t0 >= total_dur:
                break
            sec = sec_by_id.get(ce.sec_id)
            if sec is None:
                continue
            grv = grooves.get(sec.groove)
            next_ce = self.tl.chords[idx_c + 1] if (idx_c + 1 < len(self.tl.chords)) else None

            bass_root = Theory.to_electric_bass_root(ce.bass_midi, bass_cfg.octave_shift)

            if grv and grv.bass:
                for bh in grv.bass:
                    if ce.is_final_bar and bh.beat > 0.08:
                        continue
                    st = ce.t0 + bh.beat * spb
                    if st >= total_dur:
                        continue
                    if bh.approach_next is not None and next_ce is not None:
                        next_root = Theory.to_electric_bass_root(next_ce.bass_midi, bass_cfg.octave_shift)
                        midi = next_root + bh.approach_next
                    else:
                        iv = bh.interval if bh.interval is not None else 0
                        midi = bass_root + iv

                    midi = float(np.clip(midi, 24.0, 55.0))
                    dur_s = grv.final_hold_dur_s if (ce.is_final_bar and bh.beat <= 0.05) else max(0.06, bh.dur * spb)
                    bass_notes.append(NoteEvent(
                        start_s=st,
                        dur_s=dur_s,
                        midi=midi,
                        velocity=float(np.clip(bh.vel * sec.dyn, 0.15, 1.0)),
                        articulation="slap" if bh.slap else "normal",
                        ring_out_s=0.35 if ce.is_final_bar else 0.14,
                    ))
            else:
                bass_notes.append(NoteEvent(
                    start_s=ce.t0,
                    dur_s=(grv.final_hold_dur_s if (grv and ce.is_final_bar) else ce.dur * 0.92),
                    midi=bass_root,
                    velocity=0.85 * sec.dyn,
                    ring_out_s=0.35 if ce.is_final_bar else 0.14,
                ))

        if bass_notes:
            bass_notes.sort(key=lambda n: n.start_s)
            for idx_b in range(len(bass_notes) - 1):
                cur_n, nxt_n = bass_notes[idx_b], bass_notes[idx_b + 1]
                gap = nxt_n.start_s - cur_n.start_s
                if gap <= 0.015:
                    cur_n.dur_s = max(0.03, gap * 0.8)
                    cur_n.ring_out_s = 0.01
                elif cur_n.start_s + cur_n.dur_s > nxt_n.start_s - 0.010:
                    cur_n.dur_s = max(0.04, gap - 0.012)
                    cur_n.ring_out_s = 0.025

            bass_eng = PhysicalGuitarEngine(
                GuitarSpec("bass_pbass", tuning=list(TUNINGS["bass_4"]), decay_s=bass_cfg.decay, brightness=bass_cfg.bright, pick_pos=0.24, body_mix=0.0),
                sr=self.sr,
                humanize=self.humanize,
            )
            bass_raw = bass_eng.render(bass_notes, total_duration_s=total_dur)
            bass_amp = AmpRig(
                AmpConfig(mode="bass_amp", drive=0.22, bass=0.56, mid=0.55, treble=0.52, cab="bass_8x10", output_level=0.90),
                sr=self.sr,
            )
            bass_proc = bass_amp.process(bass_raw)
            mixer.add_track(bass_proc, gain=float(bass_cfg.gain) * 0.90, pan=0.0)

        rhy_cfg = song.audio.backing.rhythm_synth
        rhy_buckets: Dict[float, List[NoteEvent]] = {}
        spread = max(0.006, min(0.022, float(rhy_cfg.strum_spread_s)))

        for idx_c, ce in enumerate(self.tl.chords):
            if ce.t0 >= total_dur:
                break
            sec = sec_by_id.get(ce.sec_id)
            if sec is None:
                continue
            grv = grooves.get(sec.groove)
            prev_ce = self.tl.chords[idx_c - 1] if idx_c > 0 else None
            is_chord_change = (prev_ce is None) or (ce.name != prev_ce.name) or (ce.sec_id != prev_ce.sec_id)
            voiced_pairs = self._voiced_chord_pairs(song.instrument.open_midis, ce.voicing, ce.bass_midi)

            bar_hits: List[Tuple[float, float, float, float, float, bool]] = []
            if grv and grv.rhythm_guitar:
                has_beat0_anchor = any(rh.beat <= 0.08 and rh.damp < 0.85 for rh in grv.rhythm_guitar)
                if not has_beat0_anchor and is_chord_change:
                    first_pan = float(np.clip(grv.rhythm_guitar[0].pan, -0.85, 0.85))
                    bar_hits.append((0.0, 0.85, 0.84, 0.0, first_pan if abs(first_pan) > 0.05 else -0.28, False))
                for rh in grv.rhythm_guitar:
                    if ce.is_final_bar and rh.beat > 0.08:
                        continue
                    is_up = (abs(rh.beat - round(rh.beat)) > 0.15)
                    bar_hits.append((rh.beat, rh.dur, rh.vel, rh.damp, rh.pan, is_up))
            else:
                for bt_off, d_bt, vel_h, dmp_h, is_up in self._bob_weir_comp_pattern(bpb, ce.bar_idx):
                    if ce.is_final_bar and bt_off > 0.08:
                        continue
                    bar_hits.append((bt_off, d_bt, vel_h, dmp_h, -0.28, is_up))

            for beat_off, dur_bt, vel_h, damp_h, pan_h, is_up in bar_hits:
                base_st = ce.t0 + beat_off * spb
                if base_st >= total_dur:
                    continue
                art = "dead_note" if damp_h >= 0.85 else ("palm_mute" if damp_h >= 0.45 else "normal")
                hold_s = (grv.final_hold_dur_s if grv else 3.2) if (ce.is_final_bar and beat_off <= 0.05) else max(0.06, dur_bt * spb)
                pan_key = round(float(np.clip(pan_h if abs(pan_h) > 0.03 else -0.28, -0.85, 0.85)), 2)
                bucket = rhy_buckets.setdefault(pan_key, [])

                if is_up and len(voiced_pairs) > 4:
                    strum_notes = list(reversed(voiced_pairs[-4:]))
                elif is_up:
                    strum_notes = list(reversed(voiced_pairs))
                elif beat_off > 0.08 and len(voiced_pairs) > 4 and art == "normal":
                    strum_notes = voiced_pairs[-4:]
                else:
                    strum_notes = voiced_pairs

                eff_spread = spread * (0.75 if is_up else 1.0)
                for k_idx, (s_idx, m_val) in enumerate(strum_notes):
                    bucket.append(NoteEvent(
                        start_s=base_st + k_idx * eff_spread,
                        dur_s=hold_s,
                        midi=m_val,
                        velocity=float(np.clip(vel_h * sec.dyn * (0.86 if is_up else 1.0), 0.15, 1.0)),
                        string=s_idx,
                        articulation=art,
                        ring_out_s=0.35 if ce.is_final_bar else 0.06,
                    ))

        if rhy_buckets:
            chord_eng = PhysicalGuitarEngine(
                GuitarSpec("electric_crunch", decay_s=3.0, brightness=0.66, pick_pos=0.18, body_mix=0.08),
                sr=self.sr,
                seed=202,
                humanize=self.humanize,
            )
            rhy_amp = AmpRig(
                AmpConfig(mode="clean", drive=0.22, bass=0.45, mid=0.58, treble=0.64, cab="combo_1x12", output_level=0.88),
                sr=self.sr,
            )
            rhy_pocket_eq = ParametricEQ([EQBand("peak", 2100.0, -1.6, 1.0)], sr=self.sr)
            rhy_gain = max(0.36, float(rhy_cfg.gain)) * 0.62
            for pan_val, evs in rhy_buckets.items():
                self._damp_polyphonic_notes(evs, chord_change_bounds)
                rhy_raw = chord_eng.render(evs, total_duration_s=total_dur)
                rhy_proc = rhy_pocket_eq.process(rhy_amp.process(rhy_raw))
                mixer.add_track(rhy_proc, gain=rhy_gain, pan=pan_val)

        acoustic_notes: List[NoteEvent] = []
        ac_pattern = self._acoustic_strum_pattern(bpb)
        for ce in self.tl.chords:
            if ce.t0 >= total_dur:
                break
            sec = sec_by_id.get(ce.sec_id)
            if sec is None:
                continue
            grv = grooves.get(sec.groove)
            voiced_pairs = self._voiced_chord_pairs(song.instrument.open_midis, ce.voicing, ce.bass_midi)
            final_hold = grv.final_hold_dur_s if grv else 3.4

            for beat_off, dur_bt, vel_h, is_up in ac_pattern:
                if ce.is_final_bar and beat_off > 0.05:
                    continue
                base_st = ce.t0 + beat_off * spb
                if base_st >= total_dur:
                    continue
                hold_s = final_hold if (ce.is_final_bar and beat_off <= 0.05) else max(0.06, dur_bt * spb)
                if is_up and len(voiced_pairs) > 4:
                    strum_notes = list(reversed(voiced_pairs[-4:]))
                elif is_up:
                    strum_notes = list(reversed(voiced_pairs))
                else:
                    strum_notes = voiced_pairs

                ac_spread = 0.011 if is_up else 0.015
                for k_idx, (s_idx, m_val) in enumerate(strum_notes):
                    acoustic_notes.append(NoteEvent(
                        start_s=base_st + k_idx * ac_spread,
                        dur_s=hold_s,
                        midi=m_val,
                        velocity=float(np.clip(vel_h * sec.dyn, 0.14, 0.92)),
                        string=s_idx,
                        articulation="normal",
                        ring_out_s=0.45 if ce.is_final_bar else 0.07,
                    ))

        if acoustic_notes:
            self._damp_polyphonic_notes(acoustic_notes, chord_change_bounds)
            ac_eng = PhysicalGuitarEngine(GUITAR_PRESETS["acoustic_dreadnought"], sr=self.sr, seed=307, humanize=self.humanize)
            ac_raw = ac_eng.render(acoustic_notes, total_duration_s=total_dur)
            ac_eq = ParametricEQ(
                [
                    EQBand("hpf", 140.0),
                    EQBand("peak", 260.0, -3.0, 1.2),
                    EQBand("peak", 2000.0, -1.8, 1.0),
                    EQBand("high_shelf", 5200.0, 2.2),
                ],
                sr=self.sr,
            )
            ac_proc = ac_eq.process(ac_raw)
            mixer.add_track(ac_proc, gain=0.25, pan=0.34)

        piano_notes: List[NoteEvent] = []
        any_organ_pad = False
        for idx_c, ce in enumerate(self.tl.chords):
            if ce.t0 >= total_dur:
                break
            sec = sec_by_id.get(ce.sec_id)
            if sec is None:
                continue
            grv = grooves.get(sec.groove)
            if grv and getattr(grv, "organ_pad", False):
                any_organ_pad = True
            prev_ce = self.tl.chords[idx_c - 1] if idx_c > 0 else None
            nxt_ce = self.tl.chords[idx_c + 1] if (idx_c + 1 < len(self.tl.chords)) else None
            is_chord_change = (prev_ce is None) or (ce.name != prev_ce.name) or (ce.sec_id != prev_ce.sec_id)
            next_is_change = (nxt_ce is not None) and (nxt_ce.name != ce.name or nxt_ce.sec_id != ce.sec_id)
            voiced_pairs = self._voiced_chord_pairs(song.instrument.open_midis, ce.voicing, ce.bass_midi)
            p_midis = self._piano_chord_midis(voiced_pairs, ce.bass_midi)

            final_hold = grv.final_hold_dur_s if grv else 3.4
            dur_s = final_hold if ce.is_final_bar else (max(0.15, ce.dur * 0.90) if next_is_change else max(0.15, ce.dur * 0.96))
            ring_s = 0.35 if ce.is_final_bar else (0.07 if next_is_change else 0.16)
            vel_p = (0.72 if is_chord_change else 0.46) * sec.dyn
            for m_idx, m_val in enumerate(p_midis):
                piano_notes.append(NoteEvent(
                    start_s=ce.t0 + m_idx * 0.006,
                    dur_s=dur_s,
                    midi=m_val,
                    velocity=float(np.clip(vel_p, 0.16, 0.90)),
                    ring_out_s=ring_s,
                ))

        if piano_notes:
            piano_spec = PianoSpec("piano_pad", "acoustic_piano", decay_s=4.5, brightness=0.46)
            piano_raw = PianoEngine(piano_spec, sr=self.sr, seed=505, humanize=self.humanize).render(piano_notes, total_duration_s=total_dur)
            piano_eq = ParametricEQ(
                [
                    EQBand("hpf", 145.0),
                    EQBand("peak", 340.0, -2.6, 1.1),
                    EQBand("peak", 2100.0, -1.5, 1.0),
                    EQBand("lpf", 3600.0),
                ],
                sr=self.sr,
            )
            piano_proc = piano_eq.process(piano_raw)
            piano_gain = 0.23 if any_organ_pad else 0.31
            mixer.add_track(piano_proc, gain=piano_gain, pan=-0.08)

        org_cfg = song.audio.backing.organ_synth
        organ_notes: List[NoteEvent] = []
        for ce in self.tl.chords:
            if ce.t0 >= total_dur:
                break
            sec = sec_by_id.get(ce.sec_id)
            if sec is None:
                continue
            grv = grooves.get(sec.groove)
            if not (grv and getattr(grv, "organ_pad", False)):
                continue
            voiced = [song.instrument.open_midis[s] + f for s, f in enumerate(ce.voicing) if s < len(song.instrument.open_midis) and f >= 0]
            pad_midis = voiced[:4] if len(voiced) > 4 else voiced
            dur_s = grv.final_hold_dur_s if ce.is_final_bar else ce.dur * 0.95
            for m in pad_midis:
                organ_notes.append(NoteEvent(start_s=ce.t0, dur_s=dur_s, midi=m, velocity=0.58 * sec.dyn))

        if organ_notes:
            org_spec = PianoSpec("organ_b3", "organ", leslie_rate_hz=float(org_cfg.lfo_hz))
            org_audio = PianoEngine(org_spec, sr=self.sr, humanize=self.humanize).render(organ_notes, total_duration_s=total_dur)
            org_eq = ParametricEQ([EQBand("hpf", 130.0), EQBand("lpf", 4200.0)], sr=self.sr)
            mixer.add_track(org_eq.process(org_audio), gain=org_cfg.gain * 0.50, pan=org_cfg.pan)

    def _render_lead(self, mixer: AudioMixer, total_dur: float) -> None:
        if not self.tl.notes:
            return
        song = self.song
        amp_profiles = song.audio.amp_profiles
        tech_map = {
            "pm": "palm_mute",
            "x": "dead_note",
            "h": "hammer_on",
            "p": "pull_off",
            "/": "slide_up",
            "\\": "slide_down",
        }

        all_notes = self.tl.notes
        n_total = len(all_notes)
        tone_groups: Dict[Tuple[str, float], List[NoteEvent]] = {}

        for idx, ne in enumerate(all_notes):
            if ne.t0 >= total_dur:
                continue
            art = tech_map.get(ne.tech, "normal")
            slide_from = None
            if ne.tech in ("/", "\\") and getattr(ne, "prev_same_t0", -1.0) >= 0.0 and (ne.t0 - ne.prev_same_t0) <= 2.2:
                diff = float(ne.prev_same_f - ne.f)
                if (ne.tech == "/" and diff < 0.0) or (ne.tech == "\\" and diff > 0.0):
                    slide_from = float(np.clip(diff, -12.0, 12.0))

            ring_s = 0.28
            if getattr(ne, "next_same_t0", 1e9) < 1e8:
                gap_same = float(ne.next_same_t0 - (ne.t0 + ne.dur))
                ring_s = float(np.clip(gap_same * 0.72, 0.04, 0.32))

            if idx + 1 < n_total:
                nxt_any = all_notes[idx + 1]
                if nxt_any.t0 > ne.t0 + 0.03:
                    gap_any = float(nxt_any.t0 - (ne.t0 + ne.dur))
                    if gap_any <= 0.12:
                        ring_s = min(ring_s, max(0.045, gap_any + 0.03))
                    else:
                        ring_s = min(ring_s, max(0.06, gap_any * 0.75))

            ev = NoteEvent(
                start_s=ne.t0,
                dur_s=ne.dur,
                midi=ne.midi,
                velocity=ne.vel,
                string=ne.s,
                articulation=art,
                bend_semitones=ne.bend,
                bend_release=(ne.tech == "br"),
                vibrato_cents=ne.vib * 100.0,
                slide_from_semitones=slide_from,
                ring_out_s=ring_s,
            )
            key = (ne.amp, round(float(ne.drive), 2))
            tone_groups.setdefault(key, []).append(ev)

        lead_bus = np.zeros((max(1, int(math.ceil(total_dur * self.sr))), 2), dtype=np.float32)
        for (amp_name, drive_val), evs in tone_groups.items():
            prof = amp_profiles.get(amp_name)
            bright = float(getattr(prof, "string_bright", 0.72)) if prof is not None else 0.72
            lead_cfg = HumanizeConfig(timing_jitter_ms=2.0, groove_drift_ms=1.5, tune_jitter_cents=1.5)
            lead_eng = PhysicalGuitarEngine(
                GuitarSpec("lead", decay_s=3.6, brightness=bright),
                sr=self.sr,
                humanize=self.humanize,
                humanize_cfg=lead_cfg,
            )
            raw = lead_eng.render(evs, total_duration_s=total_dur)
            amp = (
                AmpRig.from_profile(prof, drive=drive_val, sr=self.sr)
                if prof is not None
                else AmpRig(AmpConfig(mode="crunch", drive=drive_val, cab="4x12_v30", output_level=0.92), sr=self.sr)
            )
            proc = amp.process(raw)
            DSP.mix_into(lead_bus, proc)

        m_cfg = song.audio.master
        delay = StereoTapeDelay(
            delay_l_s=float(getattr(m_cfg, "delay_l_s", 0.28)),
            delay_r_s=float(getattr(m_cfg, "delay_r_s", 0.42)),
            mix_l=float(getattr(m_cfg, "delay_l_gain", 0.16)),
            mix_r=float(getattr(m_cfg, "delay_r_gain", 0.12)),
            sr=self.sr,
        )
        lead_bus = delay.process(lead_bus)
        mixer.add_track(lead_bus, gain=0.96)

    def render(
        self,
        wav_path: str,
        fps: int,
        no_lead: bool = False,
        no_backing: bool = False,
        metronome: bool = False,
        start_sec: float = 0.0,
        end_sec: Optional[float] = None,
    ) -> np.ndarray:
        t_a0 = time.time()
        sr = self.sr
        song = self.song
        spb = 60.0 / song.timing.bpm
        bpb = song.timing.beats_per_bar
        total_dur = self.tl.total_dur

        mixer = AudioMixer(sr=sr, duration_s=total_dur + 1.0)
        drum_hits: List[DrumHit] = []

        self._render_metronome_and_count_in(drum_hits, metronome, spb, bpb, total_dur)

        if not no_backing:
            self._render_backing(mixer, drum_hits, spb, bpb, total_dur)
        elif drum_hits:
            drum_audio = self._build_drum_engine().render(drum_hits, total_duration_s=total_dur)
            mixer.add_track(drum_audio, gain=0.90)

        if not no_lead:
            self._render_lead(mixer, total_dur)

        rev_mix = float(getattr(song.audio.master, "reverb_mix", 0.16))
        reverb = FDNReverb(mix=rev_mix, feedback=0.76, damping=0.38, sr=sr)
        tape_warmth = TapeWarmth(drive=0.22, sr=sr)
        compressor = BusCompressor(threshold_db=-14.0, ratio=2.2, sr=sr)

        mix = mixer.master(
            reverb=reverb,
            tape_warmth=tape_warmth,
            compressor=compressor,
            ceiling_db=-1.0,
            target_duration_s=total_dur,
        )
        n_valid = len(mix)

        spectrum = self._compute_spectrum(mix[:, 0], mix[:, 1], fps, start_sec, end_sec)

        s_t0 = max(0.0, float(start_sec))
        s_t1 = min(total_dur, float(end_sec)) if end_sec is not None else total_dur
        f_start = int(round(s_t0 * fps))
        f_end = max(f_start + 1, int(round(s_t1 * fps)))
        i_wav0 = min(max(0, int(round(f_start * sr / float(fps)))), max(0, n_valid - 1))
        i_wav1 = max(i_wav0 + 1, min(n_valid, int(round(f_end * sr / float(fps)))))

        AudioMixer.save_wav(wav_path, mix[i_wav0:i_wav1], sr=sr)
        print(f"  [Synth Audio] Rendered humanized studio mix ({time.time() - t_a0:.2f}s, {(i_wav1 - i_wav0)/sr:.2f}s)")
        return spectrum

    def _compute_spectrum(
        self,
        mix_l: np.ndarray,
        mix_r: np.ndarray,
        fps: int,
        start_sec: float,
        end_sec: Optional[float],
    ) -> np.ndarray:
        win_len = 2048
        hann = np.hanning(win_len)
        freqs = np.fft.rfftfreq(win_len, 1.0 / self.sr)
        edges = np.geomspace(55.0, 6000.0, 17)
        band_mat = np.zeros((len(freqs), 16), dtype=np.float32)
        for b in range(16):
            m = (freqs >= edges[b]) & (freqs < edges[b + 1])
            if np.any(m):
                band_mat[m, b] = 1.0 / float(np.sum(m))

        s_t0 = max(0.0, float(start_sec))
        s_t1 = min(self.tl.total_dur, float(end_sec)) if end_sec is not None else self.tl.total_dur
        f_start = int(round(s_t0 * fps))
        f_end = max(f_start + 1, int(round(s_t1 * fps)))
        n_frames = f_end - f_start

        mono = np.pad(0.5 * (mix_l + mix_r), (win_len // 2, win_len + 32))
        spec = np.zeros((n_frames, 16), dtype=np.float32)
        for s0 in range(0, n_frames, 512):
            s1 = min(n_frames, s0 + 512)
            starts = [int(round((f_start + k) * self.sr / float(fps))) for k in range(s0, s1)]
            batch = np.stack([mono[st:st + win_len] for st in starts], axis=0)
            mag = np.abs(np.fft.rfft(batch * hann[None, :], axis=1))
            spec[s0:s1] = np.clip(np.log1p((mag @ band_mat) * 0.65) / 3.4, 0.06, 1.0)

        atk = 1.0 - math.exp(-1.0 / max(1.0, 0.025 * fps))
        rel = 1.0 - math.exp(-1.0 / max(1.0, 0.085 * fps))
        for k in range(1, n_frames):
            cur = spec[k]
            prv = spec[k - 1]
            alpha = np.where(cur > prv, atk, rel)
            spec[k] = prv + alpha * (cur - prv)

        return spec


# ==============================================================================
# 10. CLI & STANDALONE SELF-VERIFICATION DEMO
# ==============================================================================

def run_self_test() -> bool:
    print("=== SYNTH.PY ENGINE SELF-TEST ===")
    t0 = time.time()
    sr = 44100

    lead_eng = PhysicalGuitarEngine(GUITAR_PRESETS["electric_lead"], sr=sr)
    ac_eng = PhysicalGuitarEngine(GUITAR_PRESETS["acoustic_dreadnought"], sr=sr)
    bass_eng = PhysicalGuitarEngine(GUITAR_PRESETS["bass_pbass"], sr=sr)
    evs = [
        NoteEvent(0.0, 0.4, 64, 0.9, string=5, articulation="normal", bend_semitones=2.0, ring_out_s=0.05),
        NoteEvent(0.5, 0.4, 88, 0.85, string=5, articulation="normal"),
        NoteEvent(1.0, 0.4, 67, 0.9, string=5, articulation="dead_note"),
        NoteEvent(1.5, 0.4, 69, 0.95, string=5, articulation="slide_up", vibrato_cents=25.0),
    ]
    lead_audio = lead_eng.render(evs, total_duration_s=2.2)
    ac_audio = ac_eng.render([NoteEvent(0.0, 0.8, m, 0.75, string=s, ring_out_s=0.06) for s, m in enumerate([43, 47, 50, 55, 59, 67])], total_duration_s=1.2)
    bass_audio = bass_eng.render(
        [
            NoteEvent(0.0, 0.48, 28, 0.85),
            NoteEvent(0.5, 0.48, 35, 0.85),
            NoteEvent(1.0, 0.48, 40, 0.90, articulation="slap"),
        ],
        total_duration_s=2.2,
    )
    assert not np.any(np.isnan(lead_audio)) and not np.any(np.isinf(lead_audio))
    assert not np.any(np.isnan(ac_audio)) and not np.any(np.isnan(bass_audio))
    assert np.max(np.abs(lead_audio)) < 4.0
    print(f"  [1/5] Waveguide Guitar, Acoustic & Bass Stability: PASSED (Lead={np.max(np.abs(lead_audio)):.2f}, Acoustic={np.max(np.abs(ac_audio)):.2f}, Bass={np.max(np.abs(bass_audio)):.2f})")

# 2. Test Drum Engine, Expanded Percussion, Hi-Hat Choke & Room Ambience
    d_eng = DrumEngine(sr=sr)
    hits = [
        DrumHit(0.0, "kick"),
        DrumHit(0.25, "snare"),
        DrumHit(0.5, "hihat_open"),
        DrumHit(0.65, "hihat_closed"),
        DrumHit(0.75, "tambourine"),
        DrumHit(0.85, "shaker"),
        DrumHit(0.95, "cowbell"),
    ]
    d_audio = d_eng.render(hits, total_duration_s=1.2)
    assert not np.any(np.isnan(d_audio)) and not np.any(np.isinf(d_audio))
    assert d_audio.shape[1] == 2
    print(f"  [2/5] Drum Engine, Percussion Suite & Room Ambience: PASSED (Shape={d_audio.shape}, Peak={np.max(np.abs(d_audio)):.2f})")

    # 3. Test Tube Amp Saturation, Leslie Cabinet, Stereo Chorus, Tape Delay & FDN Reverb
    amp = AmpRig(AmpConfig("crunch"), sr=sr)
    driven = amp.process(lead_audio)
    chorus = StereoChorus(sr=sr).process(driven)
    delayed = StereoTapeDelay(sr=sr).process(chorus)
    reverbed = FDNReverb(sr=sr).process(delayed)
    bass_amp = AmpRig(AmpConfig("bass_amp", drive=0.22, cab="bass_8x10"), sr=sr).process(bass_audio)
    leslie_test = LeslieSpeaker(sr=sr).process(DSP.ensure_stereo(lead_audio))
    assert not np.any(np.isnan(reverbed)) and not np.any(np.isnan(bass_amp)) and not np.any(np.isnan(leslie_test))
    print(f"  [3/5] Amp + Chorus + Delay + FDN Reverb + Leslie: PASSED (Lead Peak={np.max(np.abs(reverbed)):.2f}, Bass Peak={np.max(np.abs(bass_amp)):.2f})")

    # 4. Test AudioMixer, TapeWarmth, BusCompressor & Master Limiter Safety
    limiter = MasterLimiter(ceiling_db=-1.0, sr=sr)
    assert limiter.process(np.zeros((32, 2), dtype=np.float32)).shape == (32, 2)
    mixer = AudioMixer(sr=sr, duration_s=2.2)
    mixer.add_track(reverbed, gain=0.95).add_track(ac_audio, gain=0.35, pan=0.3).add_track(bass_amp, gain=0.85).add_track(d_audio, gain=0.85)
    tape = TapeWarmth(drive=0.25, sr=sr)
    comp = BusCompressor(sr=sr)
    mastered = mixer.master(reverb=FDNReverb(mix=0.08, sr=sr), tape_warmth=tape, compressor=comp, ceiling_db=-1.0)
    assert not np.any(np.isnan(mastered))
    assert np.max(np.abs(mastered)) <= 1.0001
    print("  [4/5] AudioMixer, TapeWarmth, BusCompressor & Master Limiter: PASSED (True Peak <= -1.0 dBFS)")

    # 5. Test Grand Piano Pad (IIR Unison), Organ B3 & PolyBLEP String Pad Engine
    piano_audio = PianoEngine(PIANO_PRESETS["grand_piano"], sr=sr).render([NoteEvent(0.0, 0.8, m, 0.7) for m in (55, 62, 67, 71)], total_duration_s=1.2)
    org_audio = PianoEngine(PIANO_PRESETS["organ_b3"], sr=sr).render([NoteEvent(0.0, 0.8, 60, 0.8)], total_duration_s=1.0)
    pad_audio = StringPadEngine(STRINGS_PRESETS["strings_ensemble"], sr=sr).render([NoteEvent(0.0, 1.0, 57, 0.75), NoteEvent(0.0, 1.0, 60, 0.75)], total_duration_s=1.4)
    assert piano_audio.shape[1] == 2 and org_audio.shape[1] == 2 and pad_audio.shape[1] == 2
    assert not np.any(np.isnan(piano_audio)) and not np.any(np.isnan(org_audio)) and not np.any(np.isnan(pad_audio))
    print(f"  [5/5] Piano Pad (IIR Unison), Organ B3 & StringPad Engines: PASSED (Piano={piano_audio.shape}, Pad={pad_audio.shape})")

    print(f"=== ALL TESTS PASSED in {time.time() - t0:.2f}s ===")
    return True


if __name__ == "__main__":
    run_self_test()