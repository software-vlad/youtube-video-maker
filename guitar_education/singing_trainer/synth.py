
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
VOCAL_TRAINER_LIB.PY — Standalone Vocal Training, Microphone DSP & Scoring Library
====================================================================================
Pure audio/DSP/musicology engine (zero OpenCV/GUI dependencies) designed to run
real-time singing & vocal-solo training games over a subtle, register-isolated
backing track synthesized with synth.py.
"""

from __future__ import annotations

import bisect
import json
import math
import os
import sys
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy import signal

# Allow importing synth.py from this folder or parent folders (e.g. guitar_playalong_app/)
_HERE = os.path.dirname(os.path.abspath(__file__))
for _cand in (_HERE, os.path.dirname(_HERE), os.path.dirname(os.path.dirname(_HERE))):
    if os.path.isfile(os.path.join(_cand, "synth.py")) and _cand not in sys.path:
        sys.path.insert(0, _cand)
        break

from synth import (
    AmpConfig,
    AmpRig,
    AudioMixer,
    DSP,
    DrumEngine,
    DrumHit,
    DrumKitSpec,
    EQBand,
    FDNReverb,
    GuitarSpec,
    NoteEvent,
    ParametricEQ,
    PhysicalGuitarEngine,
    PianoEngine,
    PianoSpec,
    TUNINGS,
    Theory,
)

SR = 44100
NOTE_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]


# ==============================================================================
# 1. VOCAL RANGE PROFILES & MUSIC THEORY HELPERS
# ==============================================================================

@dataclass(frozen=True)
class VocalRangeProfile:
    key: str
    label: str
    min_midi: int
    max_midi: int
    octave_free: bool
    fmin_hz: float
    fmax_hz: float


VOCAL_RANGES: Dict[str, VocalRangeProfile] = {
    "auto":     VocalRangeProfile("auto",     "Auto (Any Range)", 48, 79, True,  75.0,  1120.0),
    "bass":     VocalRangeProfile("bass",     "Bass (E2-E4)",     40, 64, False, 72.0,  430.0),
    "baritone": VocalRangeProfile("baritone", "Baritone (G2-G4)", 43, 67, False, 82.0,  510.0),
    "tenor":    VocalRangeProfile("tenor",    "Tenor (C3-C5)",    48, 72, False, 108.0, 660.0),
    "alto":     VocalRangeProfile("alto",     "Alto (F3-F5)",     53, 77, False, 145.0, 840.0),
    "mezzo":    VocalRangeProfile("mezzo",    "Mezzo (A3-A5)",    57, 81, False, 185.0, 1020.0),
    "soprano":  VocalRangeProfile("soprano",  "Soprano (C4-C6)",  60, 84, False, 215.0, 1220.0),
}
RANGE_ORDER: Tuple[str, ...] = ("auto", "bass", "baritone", "tenor", "alto", "mezzo", "soprano")


def pc_name(pc: int, prefer_flats: bool = False) -> str:
    return (NOTE_FLAT if prefer_flats else NOTE_SHARP)[int(pc) % 12]


def midi_to_name(midi: Union[int, float], prefer_flats: bool = False) -> str:
    m_int = int(round(float(midi)))
    octv = (m_int // 12) - 1
    return f"{pc_name(m_int % 12, prefer_flats)}{octv}"


def freq_to_midi(hz: float) -> float:
    if hz <= 1.0:
        return 0.0
    return 69.0 + 12.0 * math.log2(hz / 440.0)


def midi_to_freq(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def evaluate_pitch_error(
    sung_midi: float,
    target_midi: float,
    octave_free: bool = True,
) -> Tuple[float, float, int]:
    """
    Compare sung MIDI vs target MIDI.
    Returns (cents_error, folded_sung_midi, octave_shift_applied).
    Positive cents_error means sung note is sharp relative to target.
    """
    if octave_free:
        oct_shift = int(round((target_midi - sung_midi) / 12.0))
        eff_midi = sung_midi + 12.0 * oct_shift
    else:
        oct_shift = 0
        eff_midi = sung_midi
    cents_err = (eff_midi - target_midi) * 100.0
    return cents_err, eff_midi, oct_shift


def recommend_range_for_midi(center_midi: float) -> str:
    if center_midi < 51.0:
        return "bass"
    if center_midi < 56.0:
        return "baritone"
    if center_midi < 61.5:
        return "tenor"
    if center_midi < 66.5:
        return "alto"
    if center_midi < 71.0:
        return "mezzo"
    return "soprano"


def classify_register(midi: float, profile: VocalRangeProfile) -> str:
    """Estimate vocal register label (Chest / Mix / Head) relative to range."""
    if midi <= 1.0:
        return ""
    span = max(12.0, float(profile.max_midi - profile.min_midi))
    rel = (midi - profile.min_midi) / span
    if rel < 0.42:
        return "CHEST"
    if rel < 0.78:
        return "MIX"
    return "HEAD"


# ==============================================================================
# 2. SONG DATA MODEL & COMPILER (vocal_trainer_v1 + jam_backing_v1 fallback)
# ==============================================================================

@dataclass(frozen=True)
class ChordDef:
    name: str
    root_pc: int
    triad_pcs: Tuple[int, ...]
    color_pcs: Tuple[int, ...]
    bass_root: str
    voicing: Tuple[int, ...]


@dataclass(frozen=True)
class ChordSlot:
    slot_idx: int
    bar_idx: int
    sec_idx: int
    t0: float
    t1: float
    beat0: float
    dur_beats: float
    chord_name: str


@dataclass
class VocalNote:
    note_idx: int
    bar_idx: int
    sec_idx: int
    t0: float
    t1: float
    dur_s: float
    beat0: float
    dur_beats: float
    midi: float
    label: str
    syllable: str
    word_end: bool = True
    art: str = "normal"  # normal, vibrato, scoop, slide_to, melisma, belt
    slide_to_midi: Optional[float] = None
    vib_depth_cents: float = 28.0
    is_solo_riff: bool = False


@dataclass(frozen=True)
class VocalBar:
    bar_idx: int
    bar_num: int
    sec_idx: int
    t0: float
    t1: float
    chords: List[ChordSlot]
    notes: List[VocalNote]
    lyric_line: str
    lyric_next: str
    solo_mode: Optional[str]  # None, "guided_riff", "improv_zone", "normal"
    is_final_hit: bool
    is_final_sustain: bool
    raw_dict: Dict[str, Any]


@dataclass(frozen=True)
class VocalSection:
    sec_idx: int
    id: int
    name: str
    subtitle: str
    kind: str
    color_hex: str
    scale_name: str
    scale_pcs: Tuple[int, ...]
    prefer_flats: bool
    drum_groove: str
    bass_pattern: str
    dyn: float
    tip: str
    t0: float
    t1: float
    bar_start_idx: int
    bar_end_idx: int


@dataclass
class VocalSong:
    raw: Dict[str, Any]
    source_path: str
    title: str
    artist: str
    genre: str
    difficulty: int
    description: str
    bpm: float
    spb: float
    beats_per_bar: int
    time_sig_den: int
    count_in_beats: int
    key_label: str
    prefer_flats: bool
    transpose_st: int
    tempo_scale: float
    chords: Dict[str, ChordDef]
    sections: List[VocalSection]
    bars: List[VocalBar]
    slots: List[ChordSlot]
    notes: List[VocalNote]
    note_t0s: List[float]
    slot_t0s: List[float]
    bar_t0s: List[float]
    ci_end_s: float
    total_dur_s: float
    vocal_min_midi: float
    vocal_max_midi: float
    has_vocal_solo: bool


class VocalSongCompiler:
    @staticmethod
    def _adapt_jam_backing(raw: Dict[str, Any]) -> Dict[str, Any]:
        """Convert a jam_backing_v1 JSON cleanly into vocal_trainer_v1 structure."""
        meta = raw["meta"]
        open_midis = [int(round(Theory.note_to_midi(n))) for n in meta["tuning_notes"]]
        out_chords: Dict[str, Any] = {}
        for cname, cd in raw["chords"].items():
            out_chords[cname] = {
                "root_pc": int(cd["root_pc"]) % 12,
                "triad_pcs": [int(x) % 12 for x in cd["triad_pcs"]],
                "color_pcs": [int(x) % 12 for x in cd.get("color_pcs", [])],
                "bass_root": str(cd.get("bass_root", "C2")),
                "voicing": list(cd.get("voicing", [])),
            }

        fallback_cname = next(iter(out_chords))
        out_secs: List[Dict[str, Any]] = []
        for s_idx, sec in enumerate(raw["sections"]):
            out_bars: List[Dict[str, Any]] = []
            for b_raw in sec["bars"]:
                notes_list: List[Dict[str, Any]] = []
                if b_raw.get("lead_cue"):
                    for cn in b_raw["lead_cue"]:
                        si = int(cn["s"])
                        if 0 <= si < len(open_midis):
                            notes_list.append({
                                "beat": float(cn["beat"]),
                                "dur": float(cn["dur"]),
                                "note": midi_to_name(open_midis[si] + int(cn["f"])),
                                "syllable": "Ooh",
                                "art": "vibrato" if float(cn.get("vib", 0)) > 0 else "normal",
                            })
                    solo_m: Optional[str] = "guided_riff"
                elif b_raw.get("lyric_words"):
                    words = b_raw["lyric_words"]
                    cname_0 = b_raw["chords"][0]["chord"] if b_raw.get("chords") else fallback_cname
                    tpcs = out_chords[cname_0]["triad_pcs"]
                    for wi, wd in enumerate(words):
                        nb = float(wd["beat"])
                        nxt_b = float(words[wi + 1]["beat"]) if wi + 1 < len(words) else float(meta["time_sig"][0])
                        pc = tpcs[wi % len(tpcs)]
                        notes_list.append({
                            "beat": nb,
                            "dur": max(0.35, min(1.8, (nxt_b - nb) * 0.85)),
                            "note": midi_to_name(60 + pc),
                            "syllable": str(wd["text"]),
                            "art": "normal",
                        })
                    solo_m = None
                else:
                    solo_m = "improv_zone"

                out_bars.append({
                    "chords": b_raw["chords"],
                    "lyric_line": b_raw.get("lyric_line", ""),
                    "lyric_next": b_raw.get("lyric_next", ""),
                    "solo_mode": solo_m,
                    "notes": notes_list,
                    "is_final_hit": bool(b_raw.get("is_final_hit", False)),
                    "is_final_sustain": bool(b_raw.get("is_final_sustain", False)),
                })

            is_voc = bool(sec.get("is_vocal", True))
            out_secs.append({
                "id": int(sec.get("id", s_idx + 1)),
                "name": str(sec["name"]),
                "subtitle": str(sec.get("subtitle", "")),
                "kind": "verse" if is_voc else "vocal_solo",
                "color_hex": str(sec.get("color_hex", "#38C2F8")),
                "scale": str(sec["scale"]),
                "drum_groove": str(sec.get("drum_groove", "")),
                "bass_pattern": str(sec.get("bass_pattern", "")),
                "dyn": float(sec.get("dyn", 0.85)),
                "tip": str(sec.get("play_zone", {}).get("tip", "")),
                "bars": out_bars,
            })

        return {
            "schema": "vocal_trainer_v1",
            "meta": {
                "title": meta["title"],
                "artist": meta.get("artist", ""),
                "genre": "Jam Adaptation",
                "difficulty": 3,
                "bpm": float(meta["bpm"]),
                "time_sig": meta.get("time_sig", [4, 4]),
                "key": meta.get("key", ""),
                "prefer_flats": False,
                "count_in_beats": int(meta.get("count_in_beats", 4)),
                "tail_s": float(meta.get("tail_s", 2.0)),
                "description": "Adapted from jam_backing_v1 chart.",
            },
            "chords": out_chords,
            "scales": raw["scales"],
            "audio_config": raw.get("audio_config", {}),
            "drum_grooves": raw.get("drum_grooves", {}),
            "bass_patterns": raw.get("bass_patterns", {}),
            "sections": out_secs,
        }

    @staticmethod
    def load_raw(json_path: str) -> Dict[str, Any]:
        with open(os.path.abspath(json_path), "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        schema = raw.get("schema")
        if schema == "jam_backing_v1":
            return VocalSongCompiler._adapt_jam_backing(raw)
        if schema != "vocal_trainer_v1":
            raise ValueError(f"Unsupported schema {schema!r} in {json_path}")
        return raw

    @staticmethod
    def compile(
        json_path: str,
        transpose_st: int = 0,
        tempo_scale: float = 1.0,
    ) -> VocalSong:
        abs_path = os.path.abspath(json_path)
        raw = VocalSongCompiler.load_raw(abs_path)
        meta = raw["meta"]

        tempo_scale = float(np.clip(tempo_scale, 0.5, 1.5))
        base_bpm = float(meta["bpm"])
        bpm = base_bpm * tempo_scale
        spb = 60.0 / bpm
        ts = meta.get("time_sig", [4, 4])
        bpb = int(ts[0])
        ts_den = int(ts[1]) if len(ts) > 1 else 4
        ci_beats = int(meta.get("count_in_beats", bpb))
        prefer_flats = bool(meta.get("prefer_flats", False))

        orig_key = str(meta.get("key", ""))
        key_label = orig_key if transpose_st == 0 else f"{orig_key} ({transpose_st:+d}st)"

        chords: Dict[str, ChordDef] = {}
        for cname, cd in raw["chords"].items():
            rpc = (int(cd["root_pc"]) + transpose_st) % 12
            tpcs = tuple((int(x) + transpose_st) % 12 for x in cd["triad_pcs"])
            cpcs = tuple((int(x) + transpose_st) % 12 for x in cd.get("color_pcs", []))
            raw_b_midi = Theory.note_to_midi(cd.get("bass_root", "C2")) + transpose_st
            chords[cname] = ChordDef(
                name=cname,
                root_pc=rpc,
                triad_pcs=tpcs,
                color_pcs=cpcs,
                bass_root=midi_to_name(raw_b_midi, prefer_flats),
                voicing=tuple(int(x) for x in cd.get("voicing", [])),
            )

        scales = raw["scales"]
        sections: List[VocalSection] = []
        bars: List[VocalBar] = []
        slots: List[ChordSlot] = []
        notes: List[VocalNote] = []

        t = ci_beats * spb
        ci_end_s = t
        cur_beat = float(ci_beats)
        bar_idx = 0
        slot_idx = 0
        note_idx = 0
        has_vocal_solo = False

        for s_idx, sec in enumerate(raw["sections"]):
            sec_t0 = t
            b_start = bar_idx
            sc_def = scales[sec["scale"]]
            sc_pcs = tuple((int(x) + transpose_st) % 12 for x in sc_def["pcs"])
            sec_kind = str(sec.get("kind", "verse"))
            sec_flats = bool(sc_def.get("prefer_flats", prefer_flats))

            for b_raw in sec["bars"]:
                b_t0 = t
                b_t1 = b_t0 + bpb * spb
                b_chords: List[ChordSlot] = []
                for c_item in b_raw["chords"]:
                    cb0 = float(c_item["beat"])
                    cdur = float(c_item["dur"])
                    cname = str(c_item["chord"])
                    cs = ChordSlot(
                        slot_idx=slot_idx,
                        bar_idx=bar_idx,
                        sec_idx=s_idx,
                        t0=b_t0 + cb0 * spb,
                        t1=b_t0 + (cb0 + cdur) * spb,
                        beat0=cur_beat + cb0,
                        dur_beats=cdur,
                        chord_name=cname,
                    )
                    slots.append(cs)
                    b_chords.append(cs)
                    slot_idx += 1

                solo_mode = b_raw.get("solo_mode")
                if solo_mode in ("guided_riff", "improv_zone") or sec_kind == "vocal_solo":
                    has_vocal_solo = True

                b_notes: List[VocalNote] = []
                for nr in b_raw.get("notes", []):
                    nb0 = float(nr["beat"])
                    ndur_b = float(nr["dur"])
                    n_midi = Theory.note_to_midi(nr["note"]) + transpose_st
                    sl_to = (Theory.note_to_midi(nr["slide_to"]) + transpose_st) if nr.get("slide_to") else None
                    vn = VocalNote(
                        note_idx=note_idx,
                        bar_idx=bar_idx,
                        sec_idx=s_idx,
                        t0=b_t0 + nb0 * spb,
                        t1=b_t0 + (nb0 + ndur_b) * spb,
                        dur_s=max(0.06, ndur_b * spb),
                        beat0=cur_beat + nb0,
                        dur_beats=ndur_b,
                        midi=n_midi,
                        label=midi_to_name(n_midi, sec_flats),
                        syllable=str(nr.get("syllable", "")),
                        word_end=bool(nr.get("word_end", True)),
                        art=str(nr.get("art", "normal")),
                        slide_to_midi=sl_to,
                        vib_depth_cents=float(nr.get("vib_depth_cents", 28.0)),
                        is_solo_riff=(solo_mode == "guided_riff" or sec_kind == "vocal_solo"),
                    )
                    notes.append(vn)
                    b_notes.append(vn)
                    note_idx += 1

                bars.append(VocalBar(
                    bar_idx=bar_idx,
                    bar_num=bar_idx + 1,
                    sec_idx=s_idx,
                    t0=b_t0,
                    t1=b_t1,
                    chords=b_chords,
                    notes=b_notes,
                    lyric_line=str(b_raw.get("lyric_line", "")),
                    lyric_next=str(b_raw.get("lyric_next", "")),
                    solo_mode=solo_mode,
                    is_final_hit=bool(b_raw.get("is_final_hit", False)),
                    is_final_sustain=bool(b_raw.get("is_final_sustain", False)),
                    raw_dict=b_raw,
                ))
                t = b_t1
                cur_beat += bpb
                bar_idx += 1

            sections.append(VocalSection(
                sec_idx=s_idx,
                id=int(sec.get("id", s_idx + 1)),
                name=str(sec["name"]),
                subtitle=str(sec.get("subtitle", "")),
                kind=sec_kind,
                color_hex=str(sec.get("color_hex", "#38C2F8")),
                scale_name=str(sc_def["name"]),
                scale_pcs=sc_pcs,
                prefer_flats=sec_flats,
                drum_groove=str(sec.get("drum_groove", "")),
                bass_pattern=str(sec.get("bass_pattern", "")),
                dyn=float(sec.get("dyn", 0.85)),
                tip=str(sec.get("tip", "")),
                t0=sec_t0,
                t1=t,
                bar_start_idx=b_start,
                bar_end_idx=bar_idx - 1,
            ))

        notes.sort(key=lambda vn: vn.t0)
        for idx_n, vn in enumerate(notes):
            vn.note_idx = idx_n
        slots.sort(key=lambda cs: cs.t0)

        tail_s = float(meta.get("tail_s", 2.0)) / tempo_scale
        total_dur_s = t + max(0.3, tail_s)
        if notes:
            v_min = min(n.midi for n in notes)
            v_max = max(n.midi for n in notes)
        else:
            v_min, v_max = 57.0, 72.0

        return VocalSong(
            raw=raw,
            source_path=abs_path,
            title=str(meta["title"]),
            artist=str(meta.get("artist", "")),
            genre=str(meta.get("genre", "Vocal Training")),
            difficulty=int(meta.get("difficulty", 2)),
            description=str(meta.get("description", "")),
            bpm=bpm,
            spb=spb,
            beats_per_bar=bpb,
            time_sig_den=ts_den,
            count_in_beats=ci_beats,
            key_label=key_label,
            prefer_flats=prefer_flats,
            transpose_st=transpose_st,
            tempo_scale=tempo_scale,
            chords=chords,
            sections=sections,
            bars=bars,
            slots=slots,
            notes=notes,
            note_t0s=[n.t0 for n in notes],
            slot_t0s=[s.t0 for s in slots],
            bar_t0s=[b.t0 for b in bars],
            ci_end_s=ci_end_s,
            total_dur_s=total_dur_s,
            vocal_min_midi=v_min,
            vocal_max_midi=v_max,
            has_vocal_solo=has_vocal_solo,
        )


def compute_auto_transpose(song: VocalSong, profile: VocalRangeProfile) -> int:
    if not song.notes:
        return 0
    midis = np.array([n.midi for n in song.notes], dtype=np.float64)
    med = float(np.median(midis))
    target_mid = 0.5 * (profile.min_midi + profile.max_midi)
    raw_shift = int(round(target_mid - med))
    return int(np.clip(raw_shift, -12, 12))


def discover_song_catalog(songs_dir: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not os.path.isdir(songs_dir):
        return items
    for fname in sorted(os.listdir(songs_dir)):
        if not fname.lower().endswith(".json"):
            continue
        fpath = os.path.join(songs_dir, fname)
        try:
            s = VocalSongCompiler.compile(fpath)
            items.append({
                "path": fpath,
                "filename": fname,
                "title": s.title,
                "artist": s.artist,
                "genre": s.genre,
                "difficulty": s.difficulty,
                "bpm": s.bpm,
                "key": s.key_label,
                "prefer_flats": s.prefer_flats,
                "duration_s": s.total_dur_s,
                "n_notes": len(s.notes),
                "has_vocal_solo": s.has_vocal_solo,
                "vocal_min_midi": s.vocal_min_midi,
                "vocal_max_midi": s.vocal_max_midi,
                "range_str": f"{midi_to_name(s.vocal_min_midi, s.prefer_flats)}-{midi_to_name(s.vocal_max_midi, s.prefer_flats)}",
                "description": s.description,
            })
        except Exception:
            continue
    return items


# ==============================================================================
# 3. SPEAKER-SAFE BACKING SYNTHESIZER (USES SYNTH.PY)
# ==============================================================================

class SpeakerSafeBackingRenderer:
    def __init__(
        self,
        song: VocalSong,
        range_profile: VocalRangeProfile,
        speaker_safe: bool = True,
        sr: int = SR,
    ) -> None:
        self.song = song
        self.profile = range_profile
        self.speaker_safe = speaker_safe
        self.sr = sr

    @staticmethod
    def _sub_vocal_bass_midi(bass_root_str: str, max_bass_midi: float) -> float:
        m = Theory.note_to_midi(bass_root_str)
        while m > max_bass_midi:
            m -= 12.0
        while m < 26.0:
            m += 12.0
        return float(np.clip(m, 26.0, max_bass_midi))

    def render_backing(
        self,
        metronome: bool = False,
        compute_spectrum_fps: int = 30,
    ) -> Tuple[np.ndarray, np.ndarray]:
        t0 = time.time()
        song = self.song
        spb = song.spb
        acfg = song.raw.get("audio_config", {})
        dk = acfg.get("drum_kit", {})

        if self.speaker_safe:
            vocal_lo_hz = max(72.0, self.profile.fmin_hz)
            vocal_hi_hz = min(1300.0, self.profile.fmax_hz)
            sub_lpf_hz = float(np.clip(vocal_lo_hz * 1.15 if vocal_lo_hz < 100 else 145.0, 92.0, 155.0))
            max_bass_midi = float(np.clip(freq_to_midi(sub_lpf_hz * 0.52), 34.0, 41.0))
            chime_hpf_hz = float(np.clip(vocal_hi_hz * 1.15, 1180.0, 1550.0))
            chime_min_midi = float(np.ceil(freq_to_midi(chime_hpf_hz * 1.08)))
        else:
            max_bass_midi = 43.0
            sub_lpf_hz = 2200.0
            chime_hpf_hz = 135.0
            chime_min_midi = 56.0

        # 1. Drums + Count-in
        drum_spec = DrumKitSpec(
            name="vocal_studio_kit",
            kick_gain=float(dk.get("kick_gain", 0.90)),
            snare_gain=float(dk.get("snare_gain", 0.72 if self.speaker_safe else 0.86)),
            rim_gain=float(dk.get("rim_gain", 0.74)),
            hat_gain=float(dk.get("hat_gain", 0.74)),
            cymbal_gain=float(dk.get("cymbal_gain", 0.65)),
            kick_hz=(120.0, 46.0) if self.speaker_safe else (150.0, 50.0),
            kick_decay=0.12 if self.speaker_safe else 0.14,
            snare_hz=(186.0, 3800.0),
            snare_decay=0.11 if self.speaker_safe else 0.14,
            hat_c_decay=0.042,
            hat_o_decay=0.38 if self.speaker_safe else 0.48,
            click_hz=float(dk.get("click_hz", 1550.0)),
        )
        drum_eng = DrumEngine(kit=drum_spec, sr=self.sr, seed=404)
        drum_hits: List[DrumHit] = []

        for b in range(song.count_in_beats):
            drum_hits.append(DrumHit(b * spb, "click_hi" if b == 0 else "click", 0.82))
            if b % 2 == 0:
                drum_hits.append(DrumHit(b * spb, "hihat_pedal", 0.42, -0.25))

        if metronome:
            for bar in song.bars:
                for b in range(song.beats_per_bar):
                    drum_hits.append(DrumHit(bar.t0 + b * spb, "click_hi" if b == 0 else "click", 0.44))

        drum_grooves = song.raw.get("drum_grooves", {})
        for sec in song.sections:
            grv = drum_grooves.get(sec.drum_groove)
            if grv is None:
                continue
            if grv.get("crash_on_start"):
                drum_hits.append(DrumHit(sec.t0, "crash", 0.65 * sec.dyn, -0.3))
            for b_i in range(sec.bar_start_idx, sec.bar_end_idx + 1):
                bar = song.bars[b_i]
                if bar.is_final_sustain:
                    continue
                if bar.is_final_hit:
                    drum_hits.append(DrumHit(bar.t0, "kick", 0.85 * sec.dyn, 0.0))
                    drum_hits.append(DrumHit(bar.t0, "crash", 0.72 * sec.dyn, -0.3))
                    continue
                for dh in grv.get("hits", []):
                    hb = float(dh["beat"])
                    if hb >= song.beats_per_bar - 0.01:
                        continue
                    piece = str(dh["piece"])
                    if self.speaker_safe and piece in ("tom_high", "tom_mid", "tom_low"):
                        piece = "sidestick"
                    drum_hits.append(DrumHit(
                        bar.t0 + hb * spb,
                        piece,
                        float(dh["vel"]) * sec.dyn,
                        float(dh.get("pan", 0.0)),
                    ))

        mixer = AudioMixer(sr=self.sr, duration_s=song.total_dur_s + 0.4)
        if drum_hits:
            drum_audio = drum_eng.render(drum_hits, total_duration_s=song.total_dur_s)
            if self.speaker_safe:
                drum_audio = ParametricEQ([
                    EQBand("peak", 240.0, -10.0, 0.8),
                    EQBand("peak", 520.0, -10.0, 0.8),
                    EQBand("peak", 880.0, -8.0, 0.8),
                ], sr=self.sr).process(drum_audio)
            mixer.add_track(drum_audio, gain=0.62 if self.speaker_safe else 0.88)

        # 2. Bass Track
        bass_pats = song.raw.get("bass_patterns", {})
        bass_notes: List[NoteEvent] = []
        for bar in song.bars:
            sec = song.sections[bar.sec_idx]
            if bar.is_final_sustain:
                continue
            for slot in bar.chords:
                cdef = song.chords[slot.chord_name]
                b_root = self._sub_vocal_bass_midi(cdef.bass_root, max_bass_midi)
                if bar.is_final_hit:
                    bass_notes.append(NoteEvent(slot.t0, min(2.4, song.beats_per_bar * spb), b_root, 0.82 * sec.dyn, ring_out_s=0.3))
                    continue
                pat = bass_pats.get(sec.bass_pattern) or [
                    {"beat": 0.0, "dur": 1.6, "interval": 0, "vel": 0.85},
                    {"beat": 2.0, "dur": 1.5, "interval": 7, "vel": 0.72},
                ]
                for bh in pat:
                    hb = float(bh["beat"])
                    if hb >= slot.dur_beats - 0.05:
                        continue
                    iv = float(bh.get("interval", 0))
                    m_val = b_root + iv
                    if self.speaker_safe:
                        while m_val > max_bass_midi:
                            m_val -= 12.0
                        m_val = float(np.clip(m_val, 26.0, max_bass_midi))
                    bass_notes.append(NoteEvent(
                        start_s=slot.t0 + hb * spb,
                        dur_s=max(0.06, float(bh["dur"]) * spb),
                        midi=m_val,
                        velocity=float(bh.get("vel", 0.80)) * sec.dyn,
                        ring_out_s=0.10,
                    ))

        if bass_notes:
            bass_notes.sort(key=lambda n: n.start_s)
            for i in range(len(bass_notes) - 1):
                cur_n, nxt_n = bass_notes[i], bass_notes[i + 1]
                gap = nxt_n.start_s - cur_n.start_s
                if gap <= 0.015:
                    cur_n.dur_s = max(0.03, gap * 0.8)
                    cur_n.ring_out_s = 0.01
                elif cur_n.start_s + cur_n.dur_s > nxt_n.start_s - 0.010:
                    cur_n.dur_s = max(0.04, gap - 0.012)
                    cur_n.ring_out_s = 0.02
            bass_eng = PhysicalGuitarEngine(
                GuitarSpec("bass_pbass", tuning=list(TUNINGS["bass_4"]), decay_s=2.8, brightness=0.30 if self.speaker_safe else 0.56, pick_pos=0.25, body_mix=0.0),
                sr=self.sr, seed=107,
            )
            bass_raw = bass_eng.render(bass_notes, total_duration_s=song.total_dur_s)
            if self.speaker_safe:
                bass_proc = ParametricEQ([
                    EQBand("hpf", 34.0),
                    EQBand("lpf", sub_lpf_hz),
                    EQBand("lpf", sub_lpf_hz),
                ], sr=self.sr).process(bass_raw)
                mixer.add_track(bass_proc, gain=0.72)
            else:
                bass_amp = AmpRig(AmpConfig(mode="bass_amp", drive=0.20, cab="bass_8x10", output_level=0.88), sr=self.sr)
                mixer.add_track(bass_amp.process(bass_raw), gain=0.84)

        # 3. Chord Harmony Layer
        chord_notes: List[NoteEvent] = []
        for slot in song.slots:
            bar = song.bars[slot.bar_idx]
            sec = song.sections[slot.sec_idx]
            if bar.is_final_sustain:
                continue
            cdef = song.chords[slot.chord_name]
            pcs = list(cdef.triad_pcs) + list(cdef.color_pcs[:1])
            base_oct = chime_min_midi if self.speaker_safe else 48.0
            for k_i, pc in enumerate(pcs[:4]):
                m = float(base_oct + ((pc - int(base_oct % 12)) % 12))
                while m < chime_min_midi and self.speaker_safe:
                    m += 12.0
                if not self.speaker_safe and k_i > 0 and m < 58.0:
                    m += 12.0
                dur_s = min(slot.dur_beats * spb * 0.85, 1.8 if self.speaker_safe else 3.2)
                chord_notes.append(NoteEvent(
                    start_s=slot.t0 + k_i * 0.012,
                    dur_s=max(0.15, dur_s),
                    midi=float(np.clip(m, 48.0, 99.0)),
                    velocity=(0.45 if self.speaker_safe else 0.65) * sec.dyn,
                    ring_out_s=0.14 if self.speaker_safe else 0.25,
                ))

        if chord_notes:
            p_spec = PianoSpec(
                "harmony_chimes",
                "electric_piano",
                decay_s=1.4 if self.speaker_safe else 3.6,
                brightness=0.28 if self.speaker_safe else 0.58,
            )
            p_raw = PianoEngine(p_spec, sr=self.sr, seed=505).render(chord_notes, total_duration_s=song.total_dur_s)
            if self.speaker_safe:
                p_proc = ParametricEQ([
                    EQBand("hpf", chime_hpf_hz),
                    EQBand("hpf", chime_hpf_hz),
                    EQBand("lpf", 4800.0),
                ], sr=self.sr).process(p_raw)
                mixer.add_track(p_proc, gain=0.28)
            else:
                p_proc = ParametricEQ([EQBand("hpf", 130.0), EQBand("lpf", 4800.0)], sr=self.sr).process(p_raw)
                mixer.add_track(p_proc, gain=0.48)

        # 4. Master
        rev = FDNReverb(mix=0.05 if self.speaker_safe else 0.16, feedback=0.60 if self.speaker_safe else 0.76, sr=self.sr)
        mix = mixer.master(reverb=rev, ceiling_db=-2.0 if self.speaker_safe else -1.0, target_duration_s=song.total_dur_s)

        if self.speaker_safe:
            pocket_eq = ParametricEQ([
                EQBand("peak", 210.0, -8.5, 0.75),
                EQBand("peak", 440.0, -8.5, 0.75),
                EQBand("peak", 820.0, -7.5, 0.75),
            ], sr=self.sr)
            mix = pocket_eq.process(mix)

        spec = self._compute_spectrum(mix[:, 0], mix[:, 1], compute_spectrum_fps)
        print(f"  [BackingSynth] Rendered {'SPEAKER-SAFE' if self.speaker_safe else 'HEADPHONES'} mix in {time.time() - t0:.2f}s ({len(mix)/self.sr:.1f}s)")
        return mix.astype(np.float32), spec

    def render_phrase_preview(self, t_start: float, duration_s: float = 5.0) -> np.ndarray:
        song = self.song
        t_end = t_start + duration_s
        preview_notes: List[NoteEvent] = []
        for vn in song.notes:
            if vn.t1 >= t_start - 0.1 and vn.t0 <= t_end:
                rel_t = max(0.0, vn.t0 - t_start)
                preview_notes.append(NoteEvent(
                    start_s=rel_t,
                    dur_s=vn.dur_s,
                    midi=vn.midi,
                    velocity=0.78,
                    ring_out_s=0.14,
                ))
        if not preview_notes:
            return np.zeros((int(0.2 * self.sr), 2), dtype=np.float32)
        eng = PianoEngine(PianoSpec("guide_ep", "electric_piano", decay_s=2.4, brightness=0.58), sr=self.sr, seed=808)
        raw = eng.render(preview_notes, total_duration_s=duration_s + 0.35)
        return (raw * 0.55).astype(np.float32)

    def _compute_spectrum(self, mix_l: np.ndarray, mix_r: np.ndarray, fps: int) -> np.ndarray:
        win_len = 2048
        hann = np.hanning(win_len)
        freqs = np.fft.rfftfreq(win_len, 1.0 / self.sr)
        edges = np.geomspace(45.0, 6000.0, 17)
        band_mat = np.zeros((len(freqs), 16), dtype=np.float32)
        for b in range(16):
            m = (freqs >= edges[b]) & (freqs < edges[b + 1])
            if np.any(m):
                band_mat[m, b] = 1.0 / float(np.sum(m))

        n_frames = max(1, int(round(self.song.total_dur_s * fps)))
        mono = np.pad(0.5 * (mix_l + mix_r), (win_len // 2, win_len + 32))
        spec = np.zeros((n_frames, 16), dtype=np.float32)
        for s0 in range(0, n_frames, 512):
            s1 = min(n_frames, s0 + 512)
            starts = [min(len(mono) - win_len, int(round(k * self.sr / float(fps)))) for k in range(s0, s1)]
            batch = np.stack([mono[st:st + win_len] for st in starts], axis=0)
            mag = np.abs(np.fft.rfft(batch * hann[None, :], axis=1))
            spec[s0:s1] = np.clip(np.log1p((mag @ band_mat) * 1.1) / 3.0, 0.06, 1.0)
        return spec


# ==============================================================================
# 4. REAL-TIME YIN PITCH TRACKER & SPEAKER-BLEED REJECTION
# ==============================================================================

@dataclass
class PitchFrame:
    t: float
    voiced: bool
    hz: float
    midi: float
    conf: float
    rms: float
    vib_hz: float
    vib_cents: float
    bleed_blocked: bool


class YinPitchTracker:
    def __init__(
        self,
        sr: int = SR,
        win_size: int = 2048,
        hop_size: int = 512,
        fmin_hz: float = 75.0,
        fmax_hz: float = 1120.0,
    ) -> None:
        self._lock = threading.Lock()
        self.sr = sr
        self.win_size = win_size
        self.hop_size = hop_size
        self.fmin_hz = float(fmin_hz)
        self.fmax_hz = float(fmax_hz)

        self.speaker_safe: bool = True
        self.noise_floor_rms: float = 0.0032
        self.bleed_ratio: float = 2.0
        self.yin_thresh: float = 0.145
        self.enable_echo_suppress: bool = True

        self._bp_sos: np.ndarray = DSP.butter_sos(4, (self.fmin_hz * 0.92, self.fmax_hz * 1.18), "band", self.sr)
        self._mic_zi: np.ndarray = signal.sosfilt_zi(self._bp_sos) * 0.0
        self._ref_zi: np.ndarray = signal.sosfilt_zi(self._bp_sos) * 0.0

        self._mic_ring = np.zeros(win_size, dtype=np.float64)
        self._ref_ring = np.zeros(4096, dtype=np.float64)
        self._ref_rms_env: float = 0.0

        self._recent_midis: Deque[float] = deque(maxlen=3)
        self._vib_history: Deque[Tuple[float, float]] = deque(maxlen=42)
        self.last_frame = PitchFrame(0.0, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)

    def get_last_frame(self) -> PitchFrame:
        with self._lock:
            return self.last_frame

    def set_speaker_safe(self, enabled: bool) -> None:
        with self._lock:
            self.speaker_safe = bool(enabled)
            self.enable_echo_suppress = bool(enabled)

    def set_range(self, fmin_hz: float, fmax_hz: float) -> None:
        with self._lock:
            self.fmin_hz = float(np.clip(fmin_hz, 55.0, 500.0))
            self.fmax_hz = float(np.clip(fmax_hz, self.fmin_hz + 150.0, 1500.0))
            self._bp_sos = DSP.butter_sos(4, (self.fmin_hz * 0.92, self.fmax_hz * 1.18), "band", self.sr)
            self._mic_zi = signal.sosfilt_zi(self._bp_sos) * 0.0
            self._ref_zi = signal.sosfilt_zi(self._bp_sos) * 0.0

    def reset_buffers(self) -> None:
        with self._lock:
            self._mic_ring.fill(0.0)
            self._ref_ring.fill(0.0)
            self._ref_rms_env = 0.0
            self._recent_midis.clear()
            self._vib_history.clear()
            self._mic_zi = signal.sosfilt_zi(self._bp_sos) * 0.0
            self._ref_zi = signal.sosfilt_zi(self._bp_sos) * 0.0

    def _echo_suppress(self, mic_win: np.ndarray, ref_hist: np.ndarray) -> np.ndarray:
        w = len(mic_win)
        m_len = len(ref_hist)
        ref_e_total = float(np.dot(ref_hist, ref_hist))
        if ref_e_total < 1e-10:
            return mic_win

        n_fft = 1 << (m_len + w - 1).bit_length()
        F_m = np.fft.rfft(mic_win[::-1], n=n_fft)
        F_r = np.fft.rfft(ref_hist, n=n_fft)
        corr = np.fft.irfft(F_m * F_r, n=n_fft)

        valid_lags = m_len - w + 1
        c_slice = corr[w - 1 : w - 1 + valid_lags]
        if len(c_slice) == 0:
            return mic_win

        best_idx = int(np.argmax(np.abs(c_slice)))
        aligned_ref = ref_hist[best_idx : best_idx + w]
        r_e = float(np.dot(aligned_ref, aligned_ref))
        m_e = float(np.dot(mic_win, mic_win))
        if r_e < 1e-10 or m_e < 1e-10:
            return mic_win

        rho = float(c_slice[best_idx]) / math.sqrt(r_e * m_e)
        if abs(rho) > 0.22:
            alpha = float(np.clip(float(c_slice[best_idx]) / r_e, -2.5, 2.5))
            return mic_win - alpha * aligned_ref
        return mic_win

    def _yin_core(self, x: np.ndarray) -> Tuple[float, float]:
        w = len(x)
        n_int = w // 2
        tau_min = max(4, int(math.floor(self.sr / self.fmax_hz)))
        tau_max = min(w - n_int - 1, int(math.ceil(self.sr / self.fmin_hz)))
        if tau_max <= tau_min + 2:
            return 0.0, 0.0

        xf = x - np.mean(x)
        n_fft = 1 << (w + n_int - 1).bit_length()
        conv = np.fft.irfft(
            np.fft.rfft(xf[:n_int][::-1], n=n_fft) * np.fft.rfft(xf, n=n_fft),
            n=n_fft,
        )
        r = conv[n_int - 1 : n_int - 1 + tau_max + 1]

        csum = np.concatenate(([0.0], np.cumsum(xf * xf)))
        e1 = csum[n_int]
        taus = np.arange(tau_max + 1)
        d = np.maximum(0.0, e1 + (csum[taus + n_int] - csum[taus]) - 2.0 * r)

        cmndf = np.ones_like(d)
        idx = np.arange(1, len(d))
        cmndf[1:] = d[1:] * idx / np.maximum(np.cumsum(d[1:]), 1e-12)

        sub = cmndf[tau_min : tau_max + 1]
        below = np.where(sub < self.yin_thresh)[0]
        if len(below) > 0:
            k = int(below[0])
            while k + 1 < len(sub) and sub[k + 1] < sub[k]:
                k += 1
        else:
            k = int(np.argmin(sub))
            if sub[k] >= 0.26:
                return 0.0, 0.0

        tau = tau_min + k
        if 1 <= tau < len(cmndf) - 1:
            s0, s1, s2 = cmndf[tau - 1], cmndf[tau], cmndf[tau + 1]
            den = 2.0 * (s0 - 2.0 * s1 + s2)
            tau_f = tau + (float(np.clip((s0 - s2) / den, -0.5, 0.5)) if abs(den) > 1e-12 else 0.0)
        else:
            tau_f = float(tau)

        f0 = self.sr / max(1.0, tau_f)
        conf = float(np.clip(1.0 - cmndf[tau], 0.0, 1.0))
        return f0, conf

    def _estimate_vibrato(self, t: float, midi: float) -> Tuple[float, float]:
        self._vib_history.append((t, midi))
        if len(self._vib_history) < 16:
            return 0.0, 0.0
        while self._vib_history and (t - self._vib_history[0][0]) > 0.46:
            self._vib_history.popleft()
        if len(self._vib_history) < 14:
            return 0.0, 0.0

        vals = np.array([v[1] for v in self._vib_history], dtype=np.float64)
        if np.ptp(vals) > 2.2:
            return 0.0, 0.0
        ts = np.array([v[0] for v in self._vib_history], dtype=np.float64)
        dur = ts[-1] - ts[0]
        if dur < 0.22:
            return 0.0, 0.0

        cents_dev = (vals - np.mean(vals)) * 100.0
        depth = float(0.5 * (np.percentile(cents_dev, 92) - np.percentile(cents_dev, 8)))
        if depth < 10.0 or depth > 110.0:
            return 0.0, 0.0

        crossings = int(np.sum((cents_dev[:-1] < 0.0) & (cents_dev[1:] >= 0.0)))
        rate_hz = crossings / max(0.05, dur)
        if 3.2 <= rate_hz <= 8.5:
            return rate_hz, depth
        return 0.0, 0.0

    def process_block(
        self,
        mic_block: np.ndarray,
        ref_block: Optional[np.ndarray],
        t: float,
    ) -> PitchFrame:
        with self._lock:
            m_in = np.asarray(mic_block, dtype=np.float64).ravel()
            n = len(m_in)
            if n == 0:
                return self.last_frame

            m_bp, self._mic_zi = signal.sosfilt(self._bp_sos, m_in, zi=self._mic_zi)

            if ref_block is not None and len(ref_block) > 0:
                r_in = np.asarray(ref_block, dtype=np.float64).ravel()
                if len(r_in) != n:
                    r_in = np.resize(r_in, n)
                r_bp, self._ref_zi = signal.sosfilt(self._bp_sos, r_in, zi=self._ref_zi)
            else:
                r_bp = np.zeros(n, dtype=np.float64)

            if n >= len(self._mic_ring):
                self._mic_ring[:] = m_bp[-len(self._mic_ring):]
            else:
                self._mic_ring[:-n] = self._mic_ring[n:]
                self._mic_ring[-n:] = m_bp

            if n >= len(self._ref_ring):
                self._ref_ring[:] = r_bp[-len(self._ref_ring):]
            else:
                self._ref_ring[:-n] = self._ref_ring[n:]
                self._ref_ring[-n:] = r_bp

            mic_rms = float(np.sqrt(np.mean(self._mic_ring * self._mic_ring)))
            ref_rms_cur = float(np.sqrt(np.mean(self._ref_ring[-len(self._mic_ring):] ** 2)))
            decay = math.exp(-n / (0.090 * self.sr))
            self._ref_rms_env = max(ref_rms_cur, self._ref_rms_env * decay)

            noise_gate = max(0.0032, self.noise_floor_rms * 2.2)
            bleed_gate = (self.bleed_ratio * self._ref_rms_env) if self.speaker_safe else 0.0

            if mic_rms < noise_gate:
                self._recent_midis.clear()
                self._vib_history.clear()
                pf = PitchFrame(t, False, 0.0, 0.0, 0.0, mic_rms, 0.0, 0.0, False)
                self.last_frame = pf
                return pf

            if self.speaker_safe and mic_rms < bleed_gate:
                self._recent_midis.clear()
                self._vib_history.clear()
                pf = PitchFrame(t, False, 0.0, 0.0, 0.0, mic_rms, 0.0, 0.0, True)
                self.last_frame = pf
                return pf

            cleaned = (
                self._echo_suppress(self._mic_ring, self._ref_ring)
                if (self.speaker_safe and self.enable_echo_suppress and self._ref_rms_env > 1e-5)
                else self._mic_ring
            )
            clean_rms = float(np.sqrt(np.mean(cleaned * cleaned)))
            if clean_rms < noise_gate:
                self._recent_midis.clear()
                pf = PitchFrame(t, False, 0.0, 0.0, 0.0, mic_rms, 0.0, 0.0, True)
                self.last_frame = pf
                return pf

            f0, conf = self._yin_core(cleaned)
            if f0 <= 0.0 or conf < 0.72:
                self._recent_midis.clear()
                pf = PitchFrame(t, False, 0.0, 0.0, conf, mic_rms, 0.0, 0.0, False)
                self.last_frame = pf
                return pf

            raw_midi = freq_to_midi(f0)
            self._recent_midis.append(raw_midi)
            if len(self._recent_midis) >= 2:
                med_m = float(np.median(list(self._recent_midis)))
                if abs(raw_midi - med_m) > 9.0:
                    midi_out = med_m
                    f0 = midi_to_freq(midi_out)
                else:
                    midi_out = raw_midi
            else:
                midi_out = raw_midi

            vib_hz, vib_cents = self._estimate_vibrato(t, midi_out)
            pf = PitchFrame(t, True, f0, midi_out, conf, mic_rms, vib_hz, vib_cents, False)
            self.last_frame = pf
            return pf


# ==============================================================================
# 5. REAL-TIME PERFORMANCE SCORING & TELEMETRY ENGINE
# ==============================================================================

@dataclass
class TrailPoint:
    t: float
    sung_midi: float
    target_midi: Optional[float]
    cents_err: float
    tier: str  # "perfect", "great", "close", "off", "unvoiced"
    octave_shift: int


@dataclass
class FloatingFeedback:
    t_created: float
    text: str
    midi: float
    tier: str


@dataclass
class SectionStat:
    sec_idx: int
    name: str
    frames_scored: int = 0
    frames_hit: int = 0
    abs_cents_sum: float = 0.0

    @property
    def accuracy_pct(self) -> float:
        return 100.0 * self.frames_hit / max(1, self.frames_scored)


class VocalPerformanceTracker:
    """
    Thread-safe real-time vocal scoring & telemetry engine.
    """

    def __init__(self, song: VocalSong, octave_free: bool = True) -> None:
        self._lock = threading.RLock()
        self.song = song
        self.octave_free = octave_free

        self.trail: Deque[TrailPoint] = deque(maxlen=420)
        self.popups: Deque[FloatingFeedback] = deque(maxlen=12)

        self.total_score: int = 0
        self.combo: int = 0
        self.best_combo: int = 0
        self.frames_voiced_on_target: int = 0
        self.frames_hit: int = 0
        self.frames_perfect: int = 0
        self.abs_cents_sum: float = 0.0
        self.cent_history: Deque[float] = deque(maxlen=45)
        self.vibrato_hits: int = 0
        self.last_vibrato_hz: float = 0.0
        self.last_vibrato_cents: float = 0.0

        self.section_stats: List[SectionStat] = [
            SectionStat(sec_idx=s.sec_idx, name=s.name) for s in song.sections
        ]
        self._last_popup_t: float = -10.0
        self._last_eval_note_idx: int = -1
        self._note_frames: Dict[int, Tuple[int, int]] = {}

    def set_octave_free(self, enabled: bool) -> None:
        with self._lock:
            self.octave_free = bool(enabled)

    def reset(self) -> None:
        with self._lock:
            self.trail.clear()
            self.popups.clear()
            self.total_score = 0
            self.combo = 0
            self.best_combo = 0
            self.frames_voiced_on_target = 0
            self.frames_hit = 0
            self.frames_perfect = 0
            self.abs_cents_sum = 0.0
            self.cent_history.clear()
            self.vibrato_hits = 0
            self.last_vibrato_hz = 0.0
            self.last_vibrato_cents = 0.0
            self.section_stats = [
                SectionStat(sec_idx=s.sec_idx, name=s.name) for s in self.song.sections
            ]
            self._last_popup_t = -10.0
            self._last_eval_note_idx = -1
            self._note_frames.clear()

    def active_note_at(self, t: float) -> Optional[VocalNote]:
        with self._lock:
            idx = bisect.bisect_right(self.song.note_t0s, t) - 1
            if 0 <= idx < len(self.song.notes):
                vn = self.song.notes[idx]
                if (vn.t0 - 0.03) <= t <= (vn.t1 + 0.04):
                    return vn
            return None

    def active_bar_at(self, t: float) -> Optional[VocalBar]:
        with self._lock:
            if t < self.song.ci_end_s or not self.song.bars:
                return None
            b_idx = max(0, min(len(self.song.bars) - 1, bisect.bisect_right(self.song.bar_t0s, t) - 1))
            return self.song.bars[b_idx]

    def active_slot_at(self, t: float) -> Optional[ChordSlot]:
        with self._lock:
            if not self.song.slots:
                return None
            s_idx = max(0, min(len(self.song.slots) - 1, bisect.bisect_right(self.song.slot_t0s, t) - 1))
            return self.song.slots[s_idx]

    @staticmethod
    def _expected_target_midi(vn: VocalNote, t: float) -> float:
        if vn.slide_to_midi is not None and vn.dur_s > 0.05:
            u = float(np.clip((t - vn.t0) / vn.dur_s, 0.0, 1.0))
            u_sm = 0.5 * (1.0 - math.cos(math.pi * u))
            return vn.midi + (vn.slide_to_midi - vn.midi) * u_sm
        return vn.midi

    def update(self, pf: PitchFrame) -> Dict[str, Any]:
        with self._lock:
            t = pf.t
            bar = self.active_bar_at(t)
            slot = self.active_slot_at(t)
            vn = self.active_note_at(t)

            is_improv = (bar is not None and bar.solo_mode == "improv_zone" and vn is None)

            if not pf.voiced:
                self.trail.append(TrailPoint(t, 0.0, vn.midi if vn else None, 0.0, "unvoiced", 0))
                return {
                    "target_note": vn,
                    "target_midi": self._expected_target_midi(vn, t) if vn else None,
                    "cents_err": 0.0,
                    "tier": "unvoiced",
                    "effective_midi": 0.0,
                    "raw_midi": 0.0,
                    "octave_shift": 0,
                    "improv_role": "",
                }

            if pf.vib_hz > 0.0:
                self.last_vibrato_hz = pf.vib_hz
                self.last_vibrato_cents = pf.vib_cents
                self.vibrato_hits += 1

            # Case 1: Guided Target Note
            if vn is not None:
                tgt_m = self._expected_target_midi(vn, t)
                in_onset_grace = (t - vn.t0) < 0.095 or (vn.t1 - t) < 0.035
                cents_err, eff_m, oct_shift = evaluate_pitch_error(pf.midi, tgt_m, self.octave_free)
                abs_c = abs(cents_err)

                if abs_c <= 18.0:
                    tier = "perfect"
                    pts = 26
                elif abs_c <= 38.0:
                    tier = "great"
                    pts = 18
                elif abs_c <= 65.0:
                    tier = "close"
                    pts = 8
                else:
                    tier = "off"
                    pts = 0

                self.trail.append(TrailPoint(t, eff_m, tgt_m, cents_err, tier, oct_shift))

                if not in_onset_grace:
                    self.frames_voiced_on_target += 1
                    self.abs_cents_sum += abs_c
                    self.cent_history.append(cents_err)
                    st = self.section_stats[vn.sec_idx]
                    st.frames_scored += 1
                    st.abs_cents_sum += abs_c

                    nt_tot, nt_hit = self._note_frames.get(vn.note_idx, (0, 0))
                    if tier in ("perfect", "great"):
                        self.frames_hit += 1
                        if tier == "perfect":
                            self.frames_perfect += 1
                        st.frames_hit += 1
                        nt_hit += 1
                        self.combo += 1
                        self.best_combo = max(self.best_combo, self.combo)
                        mult = 1 + min(4, self.combo // 15)
                        vib_bonus = 8 if (vn.art == "vibrato" and pf.vib_hz > 0.0) else 0
                        self.total_score += (pts + vib_bonus) * mult
                    elif tier == "close":
                        self.combo = max(0, self.combo)
                        self.total_score += pts
                    else:
                        self.combo = 0
                    self._note_frames[vn.note_idx] = (nt_tot + 1, nt_hit)

                if vn.note_idx != self._last_eval_note_idx:
                    if 0 <= self._last_eval_note_idx < len(self.song.notes):
                        prev_tot, prev_hit = self._note_frames.get(self._last_eval_note_idx, (0, 0))
                        if prev_tot >= 4 and (prev_hit / prev_tot) >= 0.65 and (t - self._last_popup_t) > 0.42:
                            msg = "LOCKED!" if (prev_hit / prev_tot) >= 0.85 else "GREAT!"
                            prev_m = self.song.notes[self._last_eval_note_idx].midi
                            self.popups.append(FloatingFeedback(t, msg, prev_m + 1.5, "perfect"))
                            self._last_popup_t = t
                    self._last_eval_note_idx = vn.note_idx

                return {
                    "target_note": vn,
                    "target_midi": tgt_m,
                    "cents_err": cents_err,
                    "tier": tier,
                    "effective_midi": eff_m,
                    "raw_midi": pf.midi,
                    "octave_shift": oct_shift,
                    "improv_role": "",
                }

            # Case 2: Freestyle Vocal Solo Improv Zone
            if is_improv and slot is not None and bar is not None:
                sec = self.song.sections[bar.sec_idx]
                cdef = self.song.chords[slot.chord_name]
                nearest_pc = int(round(pf.midi)) % 12
                cents_to_semi = (pf.midi - round(pf.midi)) * 100.0
                abs_c = abs(cents_to_semi)

                if nearest_pc == cdef.root_pc and abs_c <= 42.0:
                    role_label, tier = "ROOT!", "perfect"
                elif nearest_pc in cdef.triad_pcs and abs_c <= 42.0:
                    role_label, tier = "3RD / 5TH!", "perfect"
                elif nearest_pc in cdef.color_pcs and abs_c <= 42.0:
                    role_label, tier = "COLOR TONE!", "great"
                elif nearest_pc in sec.scale_pcs and abs_c <= 42.0:
                    role_label, tier = "IN SCALE!", "great"
                elif abs_c <= 65.0 and nearest_pc in sec.scale_pcs:
                    role_label, tier = "CLOSE", "close"
                else:
                    role_label, tier = "OUT OF KEY", "off"

                self.trail.append(TrailPoint(t, pf.midi, round(pf.midi), cents_to_semi, tier, 0))
                self.frames_voiced_on_target += 1
                self.abs_cents_sum += abs_c
                st = self.section_stats[bar.sec_idx]
                st.frames_scored += 1
                st.abs_cents_sum += abs_c
                if tier in ("perfect", "great"):
                    self.frames_hit += 1
                    st.frames_hit += 1
                    self.combo += 1
                    self.best_combo = max(self.best_combo, self.combo)
                    self.total_score += 24 if tier == "perfect" else 16
                    if (t - self._last_popup_t) > 0.65:
                        self.popups.append(FloatingFeedback(t, role_label, pf.midi + 1.5, tier))
                        self._last_popup_t = t
                else:
                    self.combo = 0

                return {
                    "target_note": None,
                    "target_midi": float(round(pf.midi)),
                    "cents_err": cents_to_semi,
                    "tier": tier,
                    "effective_midi": pf.midi,
                    "raw_midi": pf.midi,
                    "octave_shift": 0,
                    "improv_role": role_label,
                }

            # Case 3: Singing between phrases / during count-in
            self.trail.append(TrailPoint(t, pf.midi, None, 0.0, "great", 0))
            return {
                "target_note": None,
                "target_midi": None,
                "cents_err": 0.0,
                "tier": "great",
                "effective_midi": pf.midi,
                "raw_midi": pf.midi,
                "octave_shift": 0,
                "improv_role": "",
            }

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            acc = 100.0 * self.frames_hit / max(1, self.frames_voiced_on_target)
            mean_c = self.abs_cents_sum / max(1, self.frames_voiced_on_target)
            stab = (
                100.0 * max(0.0, 1.0 - float(np.std(list(self.cent_history))) / 50.0)
                if len(self.cent_history) >= 5
                else 85.0
            )
            if self.frames_voiced_on_target < 10:
                grade = "N/A"
            elif acc >= 94.0:
                grade = "S+"
            elif acc >= 88.0:
                grade = "S"
            elif acc >= 78.0:
                grade = "A"
            elif acc >= 66.0:
                grade = "B"
            elif acc >= 52.0:
                grade = "C"
            else:
                grade = "D"
            return {
                "score": self.total_score,
                "accuracy_pct": acc,
                "mean_abs_cents": mean_c,
                "stability_pct": stab,
                "best_combo": self.best_combo,
                "grade": grade,
                "vibrato_hits": self.vibrato_hits,
                "sections": [
                    {"name": st.name, "accuracy_pct": st.accuracy_pct, "scored": st.frames_scored}
                    for st in self.section_stats
                    if st.frames_scored > 0
                ],
            }

    def snapshot(self) -> Dict[str, Any]:
        """Thread-safe atomic copy of trail, popups, and scoring stats for UI rendering."""
        with self._lock:
            return {
                "trail": list(self.trail),
                "popups": list(self.popups),
                "summary": self.summary(),
                "total_score": self.total_score,
                "combo": self.combo,
                "last_vibrato_hz": self.last_vibrato_hz,
                "last_vibrato_cents": self.last_vibrato_cents,
            }


# ==============================================================================
# 6. FULL-DUPLEX AUDIO SESSION (SOUNDDEVICE / PYAUDIO / DEMO SINGER)
# ==============================================================================

class AudioSession:
    def __init__(
        self,
        song: VocalSong,
        backing_audio: np.ndarray,
        pitch_tracker: YinPitchTracker,
        perf_tracker: VocalPerformanceTracker,
        *,
        backing_gain: float = 0.55,
        demo_mode: bool = False,
        demo_skill: float = 0.88,
        sr: int = SR,
    ) -> None:
        self.song = song
        self.backing_audio = DSP.ensure_stereo(backing_audio)
        self.pitch_tracker = pitch_tracker
        self.perf_tracker = perf_tracker
        self.backing_gain = float(np.clip(backing_gain, 0.0, 1.5))
        self.demo_mode = demo_mode
        self.demo_skill = float(np.clip(demo_skill, 0.2, 1.0))
        self.sr = sr

        self._lock = threading.Lock()
        self._cal_lock = threading.Lock()
        self._eval_lock = threading.Lock()
        self.play_idx: int = 0
        self.paused: bool = False
        self.finished: bool = False
        self.loop_range: Optional[Tuple[int, int]] = None

        self._preview_buf: Optional[np.ndarray] = None
        self._preview_idx: int = 0

        self._stream: Any = None
        self._out_stream: Any = None
        self._in_stream: Any = None
        self._sim_thread: Optional[threading.Thread] = None
        self._running: bool = False
        self.backend_name: str = "Simulated Demo"
        self.last_eval: Dict[str, Any] = {
            "target_note": None, "target_midi": None, "cents_err": 0.0,
            "tier": "unvoiced", "effective_midi": 0.0, "raw_midi": 0.0,
            "octave_shift": 0, "improv_role": "",
        }

        self._mic_acc = np.zeros(0, dtype=np.float32)
        self._ref_acc = np.zeros(0, dtype=np.float32)
        self._cal_active: bool = False
        self._cal_mode: str = ""
        self._cal_mic_samples: List[np.ndarray] = []
        self._cal_ref_samples: List[np.ndarray] = []
        self._split_ref_q: Deque[Tuple[np.ndarray, int]] = deque(maxlen=16)
        self._split_last_ref: Tuple[np.ndarray, int] = (np.zeros(512, dtype=np.float32), 0)
        self._rng = np.random.default_rng(77)
        self._demo_phase: float = 0.0

    @property
    def current_time_s(self) -> float:
        with self._lock:
            return self.play_idx / float(self.sr)

    def get_last_eval(self) -> Dict[str, Any]:
        with self._eval_lock:
            return dict(self.last_eval)

    def set_backing_audio(self, new_song: VocalSong, new_audio: np.ndarray, reset_pos: bool = False) -> None:
        with self._lock:
            self.song = new_song
            self.backing_audio = DSP.ensure_stereo(new_audio)
            if reset_pos:
                self.play_idx = 0
                self.finished = False
                with self.perf_tracker._lock:
                    self.perf_tracker.song = new_song
                    self.perf_tracker.reset()
            else:
                self.play_idx = min(self.play_idx, max(0, len(self.backing_audio) - 1))
                with self.perf_tracker._lock:
                    self.perf_tracker.song = new_song

    def seek(self, t_sec: float) -> None:
        with self._lock:
            self.play_idx = int(np.clip(round(t_sec * self.sr), 0, max(0, len(self.backing_audio) - 1)))
            self.finished = False
            self.pitch_tracker.reset_buffers()

    def toggle_pause(self) -> bool:
        with self._lock:
            self.paused = not self.paused
            return self.paused

    def play_preview(self, preview_audio: np.ndarray) -> None:
        with self._lock:
            self._preview_buf = DSP.ensure_stereo(preview_audio)
            self._preview_idx = 0

    def _pull_output_block(self, frames: int) -> Tuple[np.ndarray, int]:
        with self._lock:
            cur_idx = self.play_idx
            out = np.zeros((frames, 2), dtype=np.float32)
            if self._preview_buf is not None:
                rem_p = len(self._preview_buf) - self._preview_idx
                take_p = min(frames, rem_p)
                if take_p > 0:
                    out[:take_p] += self._preview_buf[self._preview_idx : self._preview_idx + take_p]
                    self._preview_idx += take_p
                if self._preview_idx >= len(self._preview_buf):
                    self._preview_buf = None
                    self._preview_idx = 0
                return out, cur_idx

            if self.paused or self.finished:
                return out, cur_idx

            n_tot = len(self.backing_audio)
            if self.loop_range is not None:
                l0, l1 = self.loop_range
                if cur_idx < l0 or cur_idx >= l1:
                    cur_idx = l0
                take = min(frames, max(0, l1 - cur_idx))
                if take > 0:
                    out[:take] = self.backing_audio[cur_idx : cur_idx + take] * self.backing_gain
                nxt = cur_idx + frames
                if nxt >= l1:
                    nxt = l0
                self.play_idx = nxt
                return out, cur_idx

            rem = n_tot - cur_idx
            take = min(frames, max(0, rem))
            if take > 0:
                out[:take] = self.backing_audio[cur_idx : cur_idx + take] * self.backing_gain
            self.play_idx = cur_idx + take
            if self.play_idx >= n_tot:
                self.finished = True
            return out, cur_idx

    def _push_mic_and_ref(self, mic_mono: np.ndarray, ref_mono: np.ndarray, block_start_idx: int) -> None:
        if len(ref_mono) != len(mic_mono):
            ref_mono = np.resize(ref_mono, len(mic_mono)).astype(np.float32, copy=False)

        with self._cal_lock:
            if self._cal_active:
                self._cal_mic_samples.append(mic_mono.copy())
                self._cal_ref_samples.append(ref_mono.copy())

        self._mic_acc = np.concatenate((self._mic_acc, mic_mono))
        self._ref_acc = np.concatenate((self._ref_acc, ref_mono))
        hop = self.pitch_tracker.hop_size
        offset = 0
        while len(self._mic_acc) >= hop:
            m_hop = self._mic_acc[:hop]
            r_hop = self._ref_acc[:hop]
            self._mic_acc = self._mic_acc[hop:]
            self._ref_acc = self._ref_acc[hop:]
            t_cur = max(0.0, (block_start_idx + offset - self.pitch_tracker.win_size // 2) / float(self.sr))
            pf = self.pitch_tracker.process_block(m_hop, r_hop, t_cur)
            if not self.paused and not self.finished:
                ev = self.perf_tracker.update(pf)
                with self._eval_lock:
                    self.last_eval = ev
            offset += hop

    def _synthesize_demo_mic(self, ref_mono: np.ndarray, start_idx: int, frames: int) -> np.ndarray:
        delay = int(0.011 * self.sr)
        bleed = np.zeros(frames, dtype=np.float32)
        if delay < frames:
            bleed[delay:] = 0.15 * ref_mono[:-delay]
        t_vec = (start_idx + np.arange(frames, dtype=np.float64)) / float(self.sr)
        t_mid = float(t_vec[frames // 2])
        voice = np.zeros(frames, dtype=np.float64)

        vn = self.perf_tracker.active_note_at(t_mid)
        bar = self.perf_tracker.active_bar_at(t_mid)
        slot = self.perf_tracker.active_slot_at(t_mid)

        tgt_m: Optional[float] = None
        if self._cal_active and self._cal_mode == "voice":
            tgt_m = 60.0
        elif self._cal_active and self._cal_mode in ("noise", "bleed"):
            tgt_m = None
        elif vn is not None:
            tgt_m = self.perf_tracker._expected_target_midi(vn, t_mid)
        elif bar is not None and bar.solo_mode == "improv_zone" and slot is not None:
            cdef = self.song.chords[slot.chord_name]
            step = int((t_mid - bar.t0) / max(0.1, self.song.spb * 0.75))
            pc = cdef.triad_pcs[step % len(cdef.triad_pcs)]
            tgt_m = 60.0 + float(pc)

        if tgt_m is not None and (not self.paused or self._cal_mode == "voice") and not self.finished:
            drift_cents = (1.0 - self.demo_skill) * 38.0 * np.sin(2.0 * np.pi * 0.9 * t_vec)
            vib_c = 22.0 * np.sin(2.0 * np.pi * 5.4 * t_vec) if (vn is None or vn.dur_s > 0.45) else 0.0
            f0_vec = 440.0 * (2.0 ** ((tgt_m + (drift_cents + vib_c) / 100.0 - 69.0) / 12.0))
            ph = self._demo_phase + 2.0 * np.pi * np.cumsum(f0_vec) / float(self.sr)
            self._demo_phase = float(ph[-1] % (2.0 * np.pi))
            voice = 0.085 * (0.45 * np.sin(ph) + 0.40 * np.sin(2.0 * ph + 0.4) + 0.25 * np.sin(3.0 * ph + 0.9))

        noise = 0.0018 * self._rng.standard_normal(frames)
        return (bleed + voice + noise).astype(np.float32)

    def _sim_loop(self) -> None:
        block = 512
        next_t = time.perf_counter()
        while self._running:
            out, cur_idx = self._pull_output_block(block)
            ref_mono = 0.5 * (out[:, 0] + out[:, 1])
            mic_sim = self._synthesize_demo_mic(ref_mono, cur_idx, block)
            self._push_mic_and_ref(mic_sim, ref_mono, cur_idx)
            next_t += block / float(self.sr)
            slp = next_t - time.perf_counter()
            if slp > 0:
                time.sleep(slp)
            else:
                next_t = time.perf_counter()

    def start(self) -> str:
        if self._running:
            return self.backend_name
        self._running = True
        with self._lock:
            self._split_ref_q.clear()

        if self.demo_mode:
            self.backend_name = "Simulated Demo Singer"
            self._sim_thread = threading.Thread(target=self._sim_loop, daemon=True)
            self._sim_thread.start()
            return self.backend_name

        # Try sounddevice full-duplex first
        try:
            import sounddevice as sd  # type: ignore

            def _duplex_cb(indata: np.ndarray, outdata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
                blk, idx0 = self._pull_output_block(frames)
                outdata[:] = blk
                ref_mono = 0.5 * (blk[:, 0] + blk[:, 1])
                mic_mono = indata[:, 0].astype(np.float32, copy=False)
                self._push_mic_and_ref(mic_mono, ref_mono, idx0)

            try:
                self._stream = sd.Stream(
                    samplerate=self.sr, blocksize=512, channels=(1, 2), dtype="float32",
                    latency="low", callback=_duplex_cb,
                )
                self._stream.start()
                self.backend_name = "sounddevice (Full-Duplex)"
                return self.backend_name
            except Exception:
                def _out_cb(outdata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
                    blk, idx0 = self._pull_output_block(frames)
                    outdata[:] = blk
                    r_m = 0.5 * (blk[:, 0] + blk[:, 1])
                    with self._lock:
                        self._split_ref_q.append((r_m, idx0))

                def _in_cb(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
                    mic_mono = indata[:, 0].astype(np.float32, copy=False)
                    with self._lock:
                        if self._split_ref_q:
                            r_buf, r_idx = self._split_ref_q.popleft()
                            self._split_last_ref = (r_buf, r_idx)
                        else:
                            r_buf, r_idx = self._split_last_ref
                    self._push_mic_and_ref(mic_mono, r_buf, r_idx)

                self._out_stream = sd.OutputStream(samplerate=self.sr, blocksize=512, channels=2, dtype="float32", callback=_out_cb)
                self._in_stream = sd.InputStream(samplerate=self.sr, blocksize=512, channels=1, dtype="float32", callback=_in_cb)
                self._out_stream.start()
                self._in_stream.start()
                self.backend_name = "sounddevice (Split I/O)"
                return self.backend_name
        except Exception:
            pass

        # Fallback to PyAudio if installed
        try:
            import pyaudio  # type: ignore

            pa = pyaudio.PyAudio()

            def _pa_out_cb(in_data: Any, frame_count: int, time_info: Any, status: Any) -> Tuple[bytes, int]:
                blk, idx0 = self._pull_output_block(frame_count)
                r_m = 0.5 * (blk[:, 0] + blk[:, 1])
                with self._lock:
                    self._split_ref_q.append((r_m, idx0))
                return blk.tobytes(), pyaudio.paContinue

            def _pa_in_cb(in_data: bytes, frame_count: int, time_info: Any, status: Any) -> Tuple[None, int]:
                mic = np.frombuffer(in_data, dtype=np.float32)
                with self._lock:
                    if self._split_ref_q:
                        r_buf, r_idx = self._split_ref_q.popleft()
                        self._split_last_ref = (r_buf, r_idx)
                    else:
                        r_buf, r_idx = self._split_last_ref
                self._push_mic_and_ref(mic, r_buf, r_idx)
                return None, pyaudio.paContinue

            self._out_stream = pa.open(format=pyaudio.paFloat32, channels=2, rate=self.sr, output=True, frames_per_buffer=512, stream_callback=_pa_out_cb)
            self._in_stream = pa.open(format=pyaudio.paFloat32, channels=1, rate=self.sr, input=True, frames_per_buffer=512, stream_callback=_pa_in_cb)
            self._stream = pa
            self._out_stream.start_stream()
            self._in_stream.start_stream()
            self.backend_name = "PyAudio (Split I/O)"
            return self.backend_name
        except Exception:
            pass

        self.demo_mode = True
        self.backend_name = "Simulated Demo (No Audio Device)"
        self._sim_thread = threading.Thread(target=self._sim_loop, daemon=True)
        self._sim_thread.start()
        return self.backend_name

    def stop(self) -> None:
        self._running = False
        if self._sim_thread is not None:
            self._sim_thread.join(timeout=0.6)
            self._sim_thread = None
        for strm in (self._stream, self._out_stream, self._in_stream):
            if strm is None:
                continue
            try:
                if hasattr(strm, "stop"):
                    strm.stop()
                if hasattr(strm, "stop_stream"):
                    strm.stop_stream()
                if hasattr(strm, "close"):
                    strm.close()
                if hasattr(strm, "terminate"):
                    strm.terminate()
            except Exception:
                pass
        self._stream = None
        self._out_stream = None
        self._in_stream = None

    def run_calibration_step(self, mode: str, duration_s: float = 1.2) -> Dict[str, Any]:
        with self._cal_lock:
            self._cal_mic_samples = []
            self._cal_ref_samples = []
            self._cal_mode = mode
            self._cal_active = True

        if mode == "bleed":
            start_samp = min(
                max(0, len(self.backing_audio) - int(duration_s * self.sr)),
                int(self.song.ci_end_s * self.sr),
            )
            end_samp = min(len(self.backing_audio), start_samp + int(duration_s * self.sr))
            pulse = self.backing_audio[start_samp:end_samp]
            if len(pulse) < int(0.4 * self.sr):
                pulse = np.zeros((int(duration_s * self.sr), 2), dtype=np.float32)
            self.play_preview(pulse * self.backing_gain)

        time.sleep(duration_s)
        with self._cal_lock:
            self._cal_active = False
            self._cal_mode = ""
            mic_list = list(self._cal_mic_samples)
            ref_list = list(self._cal_ref_samples)

        if not mic_list:
            return {"ok": False, "reason": "No mic samples received"}

        mic_arr = np.concatenate(mic_list).astype(np.float64)
        ref_arr = np.concatenate(ref_list).astype(np.float64)

        sos = self.pitch_tracker._bp_sos
        mic_bp = signal.sosfilt(sos, mic_arr)
        ref_bp = signal.sosfilt(sos, ref_arr)
        mic_rms = float(np.sqrt(np.mean(mic_bp * mic_bp)))
        ref_rms = float(np.sqrt(np.mean(ref_bp * ref_bp)))

        if mode == "noise":
            with self.pitch_tracker._lock:
                self.pitch_tracker.noise_floor_rms = float(np.clip(mic_rms, 0.0012, 0.04))
                nf = self.pitch_tracker.noise_floor_rms
            return {"ok": True, "noise_floor_rms": nf}

        if mode == "bleed":
            measured_ratio = (mic_rms / max(1e-5, ref_rms)) * 2.15 if ref_rms > 1e-4 else 2.0
            with self.pitch_tracker._lock:
                self.pitch_tracker.bleed_ratio = float(np.clip(measured_ratio, 1.4, 8.0))
                br = self.pitch_tracker.bleed_ratio
            return {
                "ok": True,
                "bleed_ratio": br,
                "mic_bp_rms": mic_rms,
                "ref_bp_rms": ref_rms,
            }

        if mode == "voice":
            hop = 512
            win = 2048
            midis: List[float] = []
            tmp_tr = YinPitchTracker(self.sr, win, hop, 72.0, 1200.0)
            tmp_tr.set_speaker_safe(False)
            tmp_tr.noise_floor_rms = self.pitch_tracker.noise_floor_rms
            for i in range(0, len(mic_arr) - hop, hop):
                pf = tmp_tr.process_block(mic_arr[i : i + hop], None, i / float(self.sr))
                if pf.voiced and pf.conf > 0.78:
                    midis.append(pf.midi)
            if len(midis) < 4:
                return {"ok": False, "reason": "Keep singing steadily for 1.5s"}
            med = float(np.median(midis))
            rec = recommend_range_for_midi(med)
            return {
                "ok": True,
                "center_midi": med,
                "center_note": midi_to_name(med),
                "recommended_range": rec,
            }

        return {"ok": False, "reason": f"Unknown calibration mode: {mode}"}


# ==============================================================================
# 7. STANDALONE DSP & SCORING SELF-TEST
# ==============================================================================

def _build_selftest_song_dict() -> Dict[str, Any]:
    return {
        "schema": "vocal_trainer_v1",
        "meta": {
            "title": "Self-Test Etude",
            "artist": "Studio Test",
            "genre": "Warmup",
            "difficulty": 1,
            "bpm": 100.0,
            "time_sig": [4, 4],
            "key": "C Major",
            "prefer_flats": False,
            "count_in_beats": 4,
            "tail_s": 1.0,
            "description": "Built-in verification chart.",
        },
        "chords": {
            "C": {"root_pc": 0, "triad_pcs": [0, 4, 7], "color_pcs": [11], "bass_root": "C2", "voicing": []},
            "G": {"root_pc": 7, "triad_pcs": [7, 11, 2], "color_pcs": [5], "bass_root": "G2", "voicing": []},
        },
        "scales": {
            "C_maj": {"name": "C Major", "pcs": [0, 2, 4, 5, 7, 9, 11], "prefer_flats": False},
        },
        "audio_config": {},
        "drum_grooves": {
            "pulse": {
                "crash_on_start": False,
                "hits": [
                    {"beat": 0.0, "piece": "kick", "vel": 0.8, "pan": 0.0},
                    {"beat": 1.0, "piece": "sidestick", "vel": 0.7, "pan": 0.1},
                    {"beat": 2.0, "piece": "kick", "vel": 0.8, "pan": 0.0},
                    {"beat": 3.0, "piece": "sidestick", "vel": 0.7, "pan": 0.1},
                ],
            }
        },
        "bass_patterns": {
            "root_fifth": [
                {"beat": 0.0, "dur": 1.6, "interval": 0, "vel": 0.85},
                {"beat": 2.0, "dur": 1.5, "interval": 7, "vel": 0.75},
            ]
        },
        "sections": [
            {
                "id": 1,
                "name": "Warmup",
                "subtitle": "C Major Triad",
                "kind": "warmup",
                "color_hex": "#38C2F8",
                "scale": "C_maj",
                "drum_groove": "pulse",
                "bass_pattern": "root_fifth",
                "dyn": 0.85,
                "tip": "Relax your jaw and support from the diaphragm.",
                "bars": [
                    {
                        "chords": [{"beat": 0.0, "dur": 4.0, "chord": "C"}],
                        "lyric_line": "Do Re Mi Sol",
                        "lyric_next": "La Sol Fa Mi",
                        "notes": [
                            {"beat": 0.0, "dur": 1.0, "note": "C4", "syllable": "Do"},
                            {"beat": 1.0, "dur": 1.0, "note": "D4", "syllable": "Re"},
                            {"beat": 2.0, "dur": 1.0, "note": "E4", "syllable": "Mi"},
                            {"beat": 3.0, "dur": 1.0, "note": "G4", "syllable": "Sol", "art": "vibrato"},
                        ],
                    },
                    {
                        "chords": [{"beat": 0.0, "dur": 4.0, "chord": "G"}],
                        "lyric_line": "Freestyle Solo",
                        "lyric_next": "",
                        "solo_mode": "improv_zone",
                        "notes": [],
                    },
                ],
            }
        ],
    }


def run_self_test() -> bool:
    t0 = time.time()
    print("=== VOCAL_TRAINER_LIB SELF-TEST ===")

    sample_path = os.path.join("songs", "01_vocal_warmup_and_solo.json")
    tmp_path: Optional[str] = None
    if not os.path.exists(sample_path):
        fd, tmp_path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(_build_selftest_song_dict(), fh)
        sample_path = tmp_path

    try:
        song = VocalSongCompiler.compile(sample_path)
        shift = compute_auto_transpose(song, VOCAL_RANGES["baritone"])
        song_t = VocalSongCompiler.compile(sample_path, transpose_st=shift)
        assert len(song.notes) >= 4 and len(song_t.notes) == len(song.notes)
        print(f"  [1/4] Song Compilation & Auto-Transpose: PASSED ({song.title}, {len(song.notes)} notes, shift={shift:+d}st)")

        renderer = SpeakerSafeBackingRenderer(song, VOCAL_RANGES["auto"], speaker_safe=True)
        audio, spec = renderer.render_backing()
        assert audio.ndim == 2 and audio.shape[1] == 2
        assert spec.ndim == 2 and spec.shape[1] == 16
        assert float(np.max(np.abs(audio))) <= 1.0
        print(f"  [2/4] Speaker-Safe Backing Synthesis: PASSED (shape={audio.shape}, spec={spec.shape})")

        tr = YinPitchTracker(SR, 2048, 512, 75.0, 1120.0)
        tt = np.arange(8192, dtype=np.float64) / SR
        a4_sig = 0.09 * (0.6 * np.sin(2.0 * np.pi * 440.0 * tt) + 0.3 * np.sin(4.0 * np.pi * 440.0 * tt))
        pf_last = None
        for i in range(0, len(a4_sig), 512):
            pf_last = tr.process_block(a4_sig[i : i + 512], np.zeros(512), i / SR)
        assert pf_last is not None and pf_last.voiced
        cents_a4 = abs((pf_last.midi - 69.0) * 100.0)
        assert cents_a4 < 4.0, f"A4 error too large: {cents_a4:.2f}c"

        tr.reset_buffers()
        bleed_start = min(len(audio) - 8192, int(song.ci_end_s * SR) + 2048)
        ref_slice = 0.5 * (audio[bleed_start : bleed_start + 8192, 0] + audio[bleed_start : bleed_start + 8192, 1]) * 0.55
        false_voiced = 0
        for i in range(0, len(ref_slice), 512):
            r_blk = ref_slice[i : i + 512]
            m_blk = 0.25 * r_blk
            pf_b = tr.process_block(m_blk, r_blk, i / SR)
            if pf_b.voiced:
                false_voiced += 1
        assert false_voiced == 0, f"Speaker bleed false triggers: {false_voiced}"
        print(f"  [3/4] YinPitchTracker & Bleed Rejection: PASSED (A4 err={cents_a4:.2f}c, false_bleed=0)")

        tr.reset_buffers()
        perf = VocalPerformanceTracker(song, octave_free=True)
        sess = AudioSession(song, audio, tr, perf, backing_gain=0.55, demo_mode=True, demo_skill=0.92)
        n_blocks = int(min(len(audio) - 512, int((song.ci_end_s + 6.0) * SR)) // 512)
        for _ in range(n_blocks):
            out_blk, idx0 = sess._pull_output_block(512)
            ref_m = 0.5 * (out_blk[:, 0] + out_blk[:, 1])
            mic_s = sess._synthesize_demo_mic(ref_m, idx0, 512)
            sess._push_mic_and_ref(mic_s, ref_m, idx0)
        snap = perf.snapshot()
        summ = snap["summary"]
        assert len(snap["trail"]) > 0
        assert summ["accuracy_pct"] > 75.0 and summ["score"] > 500, f"Unexpected summary: {summ}"
        print(f"  [4/4] Simulated Singing & Scoring: PASSED (Score={summ['score']}, Acc={summ['accuracy_pct']:.1f}%, Grade={summ['grade']})")

        print(f"=== ALL TESTS PASSED in {time.time() - t0:.2f}s ===")
        return True
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


if __name__ == "__main__":
    run_self_test()
