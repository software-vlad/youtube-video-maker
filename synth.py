#!/usr/bin/env python3
"""
synth.py — Zen, DRY, Decoupled, Physical-Modeling & Analog DSP Synthesizer Library.

Core Design:
  - RenderCtx       : Immutable per-note audio context (sr, duration, freq, velocity, gate, seed).
  - Ctrl            : Algebraic control-rate / audio-rate modulator (+, -, *, /, .map).
  - Source / Node   : Chainable DSP units composed cleanly via `>>`, `+`, `*`.
  - DSP Engine      : PolyBLEP/PolyBLAMP oscillators, FM core, Buchla Wavefolder,
                      2x-Oversampled Nonlinear Huovilainen Transistor Ladder Filter,
                      TPT State-Variable Filter (with exact static C-path) & Vowel Formants,
                      RBJ Cookbook Parametric/Shelving/Crossover EQ (`ParametricEQ`, `BiquadEQ`),
                      C-Vectorized Thiran Fractional-Delay Waveguide Engine (Plucked & Piano),
                      Cylindrical/Conical Single-Reed Woodwind Physical Model,
                      Helmholtz Stick-Slip Bowed String Waveguide,
                      Biomechanical Lip-Reed & Jet-Edge Physical Models,
                      Burgers Acoustic Shock-Wave Steepener (Catmull-Rom lookback),
                      Chladni/Bessel Modal Percussion & 5-Kind Membrane/Cymbal Drum Engine,
                      8-Channel Hadamard FDN Reverb, Dual-LFO BBD Stereo Chorus,
                      and True-Peak Mastering Limiter.
  - Showcase CLI    : Renders 16 diverse instruments & drum groove WAV files.
"""

from __future__ import annotations

import argparse
import math
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import scipy.signal as sig


# ============================================================================
# 1. Immutable Render Context & Shared Math / Buffer Helpers
# ============================================================================

@dataclass(frozen=True)
class RenderCtx:
    sr: int = 44100
    duration: float = 1.0
    freq: float = 440.0
    velocity: float = 0.85
    gate: float | None = None
    seed: int = 0

    @property
    def n_samples(self) -> int:
        return max(1, int(round(self.duration * self.sr)))

    @property
    def gate_time(self) -> float:
        return self.duration * 0.82 if self.gate is None else min(self.duration, max(0.01, self.gate))

    @property
    def n_gate(self) -> int:
        return max(1, min(self.n_samples, int(round(self.gate_time * self.sr))))

    @property
    def t(self) -> np.ndarray:
        return np.arange(self.n_samples, dtype=np.float64) / self.sr

    @property
    def nyquist(self) -> float:
        return 0.5 * self.sr

    def rng(self, salt: int = 0) -> np.random.Generator:
        return np.random.default_rng(self.seed * 1009 + salt)


def _one_pole_coeff(fc: float, sr: float) -> float:
    fc_c = max(1.0, min(0.49 * sr, float(fc)))
    return math.exp(-2.0 * math.pi * fc_c / sr)


def _one_pole_phase_delay(p: float, f0: float, sr: float) -> float:
    """Exact phase delay (samples) at f0 for H(z) = (1 - p) / (1 - p*z^-1)."""
    w0 = 2.0 * math.pi * f0 / sr
    return math.atan2(p * math.sin(w0), 1.0 - p * math.cos(w0)) / max(1e-9, w0)


def _one_pole_hp_phase_lead(r: float, f0: float, sr: float) -> float:
    """Exact phase lead (samples) at f0 for H_hp(z) = ((1+r)/2) * (1 - z^-1) / (1 - r*z^-1)."""
    w0 = 2.0 * math.pi * f0 / sr
    lead_rad = 0.5 * (math.pi - w0) - math.atan2(r * math.sin(w0), 1.0 - r * math.cos(w0))
    return lead_rad / max(1e-9, w0)


def _thiran_allpass(delay_samples: float) -> tuple[int, float]:
    """Split fractional delay into (D_int, c_ap) keeping |c_ap| <= 1/3 for maximal stability."""
    d_clamped = max(2.0, float(delay_samples))
    d_int = max(1, int(math.floor(d_clamped - 0.5)))
    frac = d_clamped - d_int  # strictly in [0.5, 1.5)
    return d_int, (1.0 - frac) / (1.0 + frac)


def _ensure_stereo(audio: np.ndarray) -> np.ndarray:
    return np.stack([audio, audio], axis=0) if audio.ndim == 1 else audio


def _map_channels(audio: np.ndarray, fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Apply any 1D mono DSP transform transparently to mono (N,) or stereo (2, N)."""
    return fn(audio) if audio.ndim == 1 else np.stack([fn(ch) for ch in audio], axis=0)


def _mix_arrays(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.ndim != b.ndim:
        a, b = _ensure_stereo(a), _ensure_stereo(b)
    n = max(a.shape[-1], b.shape[-1])
    if a.shape[-1] < n:
        a = np.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, n - a.shape[-1])])
    if b.shape[-1] < n:
        b = np.pad(b, [(0, 0)] * (b.ndim - 1) + [(0, n - b.shape[-1])])
    return a + b


def _bandlimited_noise(n: int, sr: int, fc: float, rng: np.random.Generator, hp_fc: float = 0.0) -> np.ndarray:
    raw = rng.standard_normal(n)
    sos_lp = sig.butter(2, min(0.48 * sr, fc) / (0.5 * sr), btype="low", output="sos")
    out = sig.sosfilt(sos_lp, raw)
    if hp_fc > 5.0:
        sos_hp = sig.butter(1, min(0.45 * sr, hp_fc) / (0.5 * sr), btype="high", output="sos")
        out = sig.sosfilt(sos_hp, out)
    return out / (np.max(np.abs(out)) + 1e-12)


def _breath_contour(
    ctx: RenderCtx,
    attack: float,
    release: float,
    attack_pow: float = 0.75,
    vib_delay: float = 0.16,
    vib_rate: float = 5.2,
    vib_depth: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Shared wind/brass breath envelope + delayed organic vibrato multiplier."""
    sr, n, ng = ctx.sr, ctx.n_samples, ctx.n_gate
    env = np.zeros(n, dtype=np.float64)
    na = min(ng, max(1, int(attack * sr)))
    nr = max(0, min(n - ng, int(release * sr)))
    env[:na] = np.sin(0.5 * math.pi * np.linspace(0.0, 1.0, na)) ** attack_pow
    if ng > na:
        env[na:ng] = 1.0
    if nr > 0:
        env[ng : ng + nr] = np.linspace(1.0, 0.0, nr) ** 1.15
    t = ctx.t
    vib_ramp = np.clip((t - vib_delay) / 0.22, 0.0, 1.0)
    vib = 1.0 + vib_depth * vib_ramp * np.sin(2.0 * math.pi * vib_rate * t)
    return env, vib


# ============================================================================
# 2. Composable Control Signals (`Ctrl`)
# ============================================================================

class Ctrl:
    """Composable control/modulation generator supporting +, -, *, .map."""

    def __init__(self, fn: Callable[[RenderCtx], np.ndarray]) -> None:
        self._fn = fn

    def __call__(self, ctx: RenderCtx) -> np.ndarray:
        return self._fn(ctx)

    def map(self, fn: Callable[[np.ndarray], np.ndarray]) -> Ctrl:
        return Ctrl(lambda ctx: fn(self(ctx)))

    def __add__(self, other: Ctrl | float) -> Ctrl:
        return Ctrl(lambda ctx: self(ctx) + _eval_ctrl(other, ctx))

    def __radd__(self, other: Ctrl | float) -> Ctrl:
        return Ctrl(lambda ctx: _eval_ctrl(other, ctx) + self(ctx))

    def __sub__(self, other: Ctrl | float) -> Ctrl:
        return Ctrl(lambda ctx: self(ctx) - _eval_ctrl(other, ctx))

    def __rsub__(self, other: Ctrl | float) -> Ctrl:
        return Ctrl(lambda ctx: _eval_ctrl(other, ctx) - self(ctx))

    def __mul__(self, other: Ctrl | float) -> Ctrl:
        return Ctrl(lambda ctx: self(ctx) * _eval_ctrl(other, ctx))

    def __rmul__(self, other: Ctrl | float) -> Ctrl:
        return Ctrl(lambda ctx: _eval_ctrl(other, ctx) * self(ctx))


CtrlLike = Ctrl | float | int


def _eval_ctrl(val: CtrlLike, ctx: RenderCtx) -> np.ndarray:
    return val(ctx) if isinstance(val, Ctrl) else np.full(ctx.n_samples, float(val), dtype=np.float64)


def adsr(a: float = 0.01, d: float = 0.15, s: float = 0.7, r: float = 0.15, curve: float = 2.4) -> Ctrl:
    """Analog RC-style exponential ADSR envelope respecting ctx.gate_time."""
    def _build(ctx: RenderCtx) -> np.ndarray:
        n, ng, sr = ctx.n_samples, ctx.n_gate, ctx.sr
        env = np.zeros(n, dtype=np.float64)
        na = max(1, int(round(a * sr)))
        nd = max(1, int(round(d * sr)))
        nr = max(1, int(round(r * sr)))

        a_end = min(ng, na)
        if a_end > 0:
            u = np.linspace(0.0, 1.0, a_end, endpoint=False)
            env[:a_end] = (1.0 - np.exp(-curve * 1.6 * u)) / max(1e-9, 1.0 - math.exp(-curve * 1.6))

        if ng > a_end:
            d_end = min(ng, a_end + nd)
            u_d = np.linspace(0.0, 1.0, d_end - a_end, endpoint=False)
            env[a_end:d_end] = s + (1.0 - s) * np.exp(-curve * 1.8 * u_d)
            if ng > d_end:
                env[d_end:ng] = s

        rel_level = env[ng - 1] if ng > 0 else 0.0
        rel_len = min(n - ng, nr)
        if rel_len > 0:
            u_r = np.linspace(0.0, 1.0, rel_len, endpoint=True)
            rel_c = (np.exp(-curve * 2.0 * u_r) - math.exp(-curve * 2.0)) / (1.0 - math.exp(-curve * 2.0))
            env[ng : ng + rel_len] = rel_level * np.maximum(0.0, rel_c)
        return env
    return Ctrl(_build)


def exp_decay(tau: float = 0.35, attack: float = 0.004, floor: float = 0.0) -> Ctrl:
    return Ctrl(lambda ctx: floor + (1.0 - floor) * (1.0 - np.exp(-ctx.t / max(1e-4, attack))) * np.exp(-ctx.t / max(1e-4, tau)))


def lfo(rate: float = 5.2, depth: float = 1.0, delay: float = 0.0, fade: float = 0.15, shape: str = "sine") -> Ctrl:
    def _build(ctx: RenderCtx) -> np.ndarray:
        t = ctx.t
        wave_arr = np.sin(2.0 * math.pi * rate * t) if shape == "sine" else 2.0 * np.abs(2.0 * ((rate * t) % 1.0) - 1.0) - 1.0
        if delay > 0.0 or fade > 0.0:
            ramp = np.clip((t - delay) / max(1e-4, fade), 0.0, 1.0)
            ramp = ramp * ramp * (3.0 - 2.0 * ramp)
        else:
            ramp = 1.0
        return depth * ramp * wave_arr
    return Ctrl(_build)


def pitch_drift(cents: float = 2.0, rate_hz: float = 2.2) -> Ctrl:
    """Warm lowpass-filtered Brownian analog pitch drift in cents."""
    def _build(ctx: RenderCtx) -> np.ndarray:
        noise = ctx.rng(salt=77).standard_normal(ctx.n_samples)
        sos = sig.butter(2, min(0.4 * ctx.sr, rate_hz) / ctx.nyquist, btype="low", output="sos")
        smooth = sig.sosfilt(sos, noise)
        smooth /= (np.std(smooth) + 1e-12)
        return np.clip(smooth * cents * 0.5, -cents * 1.5, cents * 1.5)
    return Ctrl(_build)


def vel_scale(low: float = 0.5, high: float = 1.0) -> Ctrl:
    return Ctrl(lambda ctx: np.full(ctx.n_samples, low + (high - low) * ctx.velocity, dtype=np.float64))


# ============================================================================
# 3. Chainable Audio Pipeline Protocol (`Source >> Node`, `+`, `*`)
# ============================================================================

class Node:
    def process(self, audio: np.ndarray, ctx: RenderCtx) -> np.ndarray:
        raise NotImplementedError

    def __rshift__(self, other: Node) -> Node:
        return _PipeNode(self, other)


class Source:
    def render(self, ctx: RenderCtx) -> np.ndarray:
        raise NotImplementedError

    def __rshift__(self, node: Node) -> Source:
        return _PipeSource(self, node)

    def __add__(self, other: Source) -> Source:
        return _MixSource(self, other)

    def __mul__(self, gain: CtrlLike) -> Source:
        return _GainSource(self, gain)

    def __rmul__(self, gain: CtrlLike) -> Source:
        return _GainSource(self, gain)


class _PipeNode(Node):
    def __init__(self, first: Node, second: Node) -> None:
        self.first, self.second = first, second

    def process(self, audio: np.ndarray, ctx: RenderCtx) -> np.ndarray:
        return self.second.process(self.first.process(audio, ctx), ctx)


class _PipeSource(Source):
    def __init__(self, src: Source, node: Node) -> None:
        self.src, self.node = src, node

    def render(self, ctx: RenderCtx) -> np.ndarray:
        return self.node.process(self.src.render(ctx), ctx)


class _MixSource(Source):
    def __init__(self, a: Source, b: Source) -> None:
        self.a, self.b = a, b

    def render(self, ctx: RenderCtx) -> np.ndarray:
        return _mix_arrays(self.a.render(ctx), self.b.render(ctx))


class _GainSource(Source):
    def __init__(self, src: Source, gain: CtrlLike) -> None:
        self.src, self.gain = src, gain

    def render(self, ctx: RenderCtx) -> np.ndarray:
        audio = self.src.render(ctx)
        g = _eval_ctrl(self.gain, ctx)
        return audio * g if audio.ndim == 1 else audio * g[None, :]


# ============================================================================
# 4. Anti-Aliased Oscillators, FM & Wavefolding Primitives
# ============================================================================

def _poly_blep(t: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """2nd-order analytic PolyBLEP step antialiasing residual."""
    out = np.zeros_like(t)
    m1 = t < dt
    if np.any(m1):
        u = t[m1] / dt[m1]
        out[m1] = u + u - u * u - 1.0
    m2 = t > (1.0 - dt)
    if np.any(m2):
        u = (t[m2] - 1.0) / dt[m2]
        out[m2] = u * u + u + u + 1.0
    return out


def _poly_blamp(t: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """Analytic PolyBLAMP slope-corner antialiasing residual."""
    out = np.zeros_like(t)
    m1 = t < dt
    if np.any(m1):
        u = 1.0 - t[m1] / dt[m1]
        out[m1] = (dt[m1] / 6.0) * (u * u * u)
    m2 = t > (1.0 - dt)
    if np.any(m2):
        u = 1.0 + (t[m2] - 1.0) / dt[m2]
        out[m2] = (dt[m2] / 6.0) * (u * u * u)
    return out


class PolyBlepOsc(Source):
    """Band-limited analog oscillator with continuous pitch/PW modulation & drift."""

    def __init__(
        self,
        waveform: str = "saw",
        octave: int = 0,
        semis: float = 0.0,
        detune_cents: float = 0.0,
        pw: CtrlLike = 0.5,
        drift_cents: float = 1.5,
        pitch_mod_cents: CtrlLike = 0.0,
        gain: float = 1.0,
        phase_rand: bool = True,
        salt: int = 1,
    ) -> None:
        self.waveform = waveform
        self.octave = octave
        self.semis = semis
        self.detune_cents = detune_cents
        self.pw = pw
        self.drift_cents = drift_cents
        self.pitch_mod_cents = pitch_mod_cents
        self.gain = gain
        self.phase_rand = phase_rand
        self.salt = salt

    def render(self, ctx: RenderCtx) -> np.ndarray:
        base_cents = self.octave * 1200.0 + self.semis * 100.0 + self.detune_cents
        mod = _eval_ctrl(self.pitch_mod_cents, ctx)
        if self.drift_cents > 0.0:
            mod = mod + pitch_drift(self.drift_cents)(ctx)
        inst_freq = ctx.freq * np.power(2.0, (base_cents + mod) / 1200.0)
        dt = np.clip(inst_freq / ctx.sr, 1e-6, 0.48)
        phi0 = float(ctx.rng(self.salt).random()) if self.phase_rand else 0.0
        phase = (phi0 + np.cumsum(dt)) % 1.0

        wf = self.waveform
        if wf == "sine":
            y = np.sin(2.0 * math.pi * phase)
        elif wf == "saw":
            y = 2.0 * phase - 1.0 - _poly_blep(phase, dt)
        elif wf in ("square", "pulse"):
            pw_arr = np.clip(_eval_ctrl(self.pw, ctx), 0.05, 0.95)
            y = np.where(phase < pw_arr, 1.0, -1.0)
            y += _poly_blep(phase, dt) - _poly_blep((phase - pw_arr) % 1.0, dt)
        elif wf == "tri":
            y = np.where(phase < 0.5, 4.0 * phase - 1.0, 3.0 - 4.0 * phase)
            y += 8.0 * (_poly_blamp(phase, dt) - _poly_blamp((phase - 0.5) % 1.0, dt))
        else:
            raise ValueError(f"Unknown waveform: {wf}")
        return self.gain * y


class FMCore(Source):
    """2-operator Phase Modulation / Self-Feedback FM generator."""

    def __init__(
        self,
        carrier_ratio: float = 1.0,
        mod_ratio: float = 2.0,
        index: CtrlLike = 2.0,
        feedback: float = 0.0,
        detune_cents: float = 0.0,
    ) -> None:
        self.carrier_ratio = carrier_ratio
        self.mod_ratio = mod_ratio
        self.index = index
        self.feedback = feedback
        self.detune_cents = detune_cents

    def render(self, ctx: RenderCtx) -> np.ndarray:
        t = ctx.t
        f0 = ctx.freq * (2.0 ** (self.detune_cents / 1200.0))
        idx = _eval_ctrl(self.index, ctx)
        w_m = 2.0 * math.pi * (f0 * self.mod_ratio) * t
        if abs(self.feedback) > 1e-6:
            mod = np.zeros(ctx.n_samples, dtype=np.float64)
            fb = float(self.feedback)
            prev = 0.0
            for i in range(ctx.n_samples):
                prev = math.sin(w_m[i] + fb * prev)
                mod[i] = prev
        else:
            mod = np.sin(w_m)
        return np.sin(2.0 * math.pi * (f0 * self.carrier_ratio) * t + idx * mod)


class Wavefolder(Node):
    """Buchla West-Coast multi-stage trigonometric wavefolder."""

    def __init__(self, drive: CtrlLike = 3.0, stages: int = 2, symmetry: float = 0.08) -> None:
        self.drive = drive
        self.stages = stages
        self.symmetry = symmetry

    def process(self, audio: np.ndarray, ctx: RenderCtx) -> np.ndarray:
        drv = _eval_ctrl(self.drive, ctx)
        sos_dc = sig.butter(1, 25.0 / ctx.nyquist, btype="high", output="sos")

        def _fold(x: np.ndarray) -> np.ndarray:
            y = x * drv + self.symmetry
            for _ in range(self.stages):
                y = np.sin(0.5 * math.pi * y) * 1.15
            return sig.sosfilt(sos_dc, np.tanh(0.85 * y))

        return _map_channels(audio, _fold)


# ============================================================================
# 5. Nonlinear, Zero-Delay-Feedback Filters & Studio Parametric/Crossover EQs
# ============================================================================

class ZdfLadderFilter(Node):
    """2x-Oversampled Nonlinear Huovilainen 4-Pole Transistor Ladder Filter (24 dB/oct)."""

    def __init__(
        self,
        cutoff: CtrlLike = 1200.0,
        resonance: float = 0.7,
        drive: float = 1.4,
        passband_comp: float = 0.45,
    ) -> None:
        self.cutoff = cutoff
        self.resonance = resonance
        self.drive = drive
        self.passband_comp = passband_comp

    def process(self, audio: np.ndarray, ctx: RenderCtx) -> np.ndarray:
        c = _eval_ctrl(self.cutoff, ctx)
        sr_os = ctx.sr * 2.0
        fc_os = np.empty(2 * ctx.n_samples, dtype=np.float64)
        fc_os[0::2] = c
        fc_os[1:-1:2] = 0.5 * (c[:-1] + c[1:])
        fc_os[-1] = c[-1]
        fc_os = np.clip(fc_os, 20.0, sr_os * 0.40)
        tan_w = np.tan(math.pi * fc_os / sr_os)
        g_list = (tan_w / (1.0 + tan_w)).tolist()

        k = min(4.05, max(0.0, float(self.resonance) * 3.88))
        comp, drv = float(self.passband_comp), float(self.drive)
        b_aa, a_aa = sig.butter(3, 0.45)
        mtanh = math.tanh

        def _filt(x: np.ndarray) -> np.ndarray:
            n = len(x)
            x_os = np.empty(2 * n, dtype=np.float64)
            x_os[0::2] = x
            x_os[1:-1:2] = 0.5 * (x[:-1] + x[1:])
            x_os[-1] = x[-1]
            xl = (x_os * drv).tolist()
            s1 = s2 = s3 = s4 = t1 = t2 = t3 = t4 = 0.0
            out = [0.0] * (2 * n)
            for i in range(2 * n):
                g, xi = g_list[i], xl[i]
                u = xi - k * (s4 - comp * xi)
                s1 += 2.0 * g * (mtanh(u) - t1); t1 = mtanh(s1)
                s2 += 2.0 * g * (t1 - t2);       t2 = mtanh(s2)
                s3 += 2.0 * g * (t2 - t3);       t3 = mtanh(s3)
                s4 += 2.0 * g * (t3 - t4);       t4 = mtanh(s4)
                out[i] = t4
            return sig.lfilter(b_aa, a_aa, np.array(out, dtype=np.float64))[::2]

        return _map_channels(audio, _filt)


class SvfFilter(Node):
    """Topology-Preserving Transform (TPT) State-Variable Filter with exact static C-path."""

    def __init__(self, cutoff: CtrlLike = 1200.0, q: float = 1.2, mode: str = "lp") -> None:
        if mode not in ("lp", "bp", "hp"):
            raise ValueError(f"Invalid SvfFilter mode: {mode}")
        self.cutoff = cutoff
        self.q = q
        self.mode = mode

    def process(self, audio: np.ndarray, ctx: RenderCtx) -> np.ndarray:
        k = 1.0 / max(0.35, float(self.q))
        mode = self.mode

        if not isinstance(self.cutoff, Ctrl):
            fc = max(20.0, min(ctx.sr * 0.44, float(self.cutoff)))
            g = math.tan(math.pi * fc / ctx.sr)
            a1 = 1.0 / (1.0 + g * (g + k))
            a2 = g * a1
            a3 = g * a2
            a = np.array([1.0, 2.0 * (g * g - 1.0) * a1, (1.0 - k * g + g * g) * a1], dtype=np.float64)
            if mode == "bp":
                b = np.array([a2, 0.0, -a2], dtype=np.float64)
            elif mode == "hp":
                b = np.array([a1, -2.0 * a1, a1], dtype=np.float64)
            else:
                b = np.array([a3, 2.0 * a3, a3], dtype=np.float64)
            return _map_channels(audio, lambda ch: sig.lfilter(b, a, ch))

        fc_arr = np.clip(_eval_ctrl(self.cutoff, ctx), 20.0, ctx.sr * 0.44)
        g_arr = np.tan(math.pi * fc_arr / ctx.sr)
        a1_np = 1.0 / (1.0 + g_arr * (g_arr + k))
        a2_np = g_arr * a1_np
        a3_np = g_arr * a2_np
        a1_l, a2_l, a3_l = a1_np.tolist(), a2_np.tolist(), a3_np.tolist()

        def _svf(x: np.ndarray) -> np.ndarray:
            n = len(x)
            xl = x.tolist()
            out = [0.0] * n
            ic1 = ic2 = 0.0
            for i in range(n):
                xi, a1, a2, a3 = xl[i], a1_l[i], a2_l[i], a3_l[i]
                v3 = xi - ic2
                v1 = a1 * ic1 + a2 * v3
                v2 = ic2 + a2 * ic1 + a3 * v3
                ic1 = 2.0 * v1 - ic1
                ic2 = 2.0 * v2 - ic2
                out[i] = v1 if mode == "bp" else (xi - k * v1 - v2 if mode == "hp" else v2)
            return np.array(out, dtype=np.float64)

        return _map_channels(audio, _svf)


class FormantBank(Node):
    """Parallel vowel-morphing TPT resonant formant bank (/u/ -> /o/ -> /a/ -> /e/ -> /i/)."""

    VOWELS = {
        "a": ((730.0, 10.0, 1.0), (1090.0, 12.0, 0.55), (2440.0, 14.0, 0.28)),
        "e": ((530.0, 10.0, 1.0), (1840.0, 13.0, 0.50), (2480.0, 15.0, 0.30)),
        "i": ((270.0, 9.0, 1.0),  (2290.0, 14.0, 0.45), (3010.0, 16.0, 0.25)),
        "o": ((570.0, 10.0, 1.0), (840.0, 12.0, 0.55),  (2410.0, 15.0, 0.25)),
        "u": ((300.0, 9.0, 1.0),  (870.0, 12.0, 0.45),  (2240.0, 15.0, 0.22)),
    }

    def __init__(self, seq: Sequence[str] = ("a", "e", "i", "o"), morph: CtrlLike = 0.0, dry_mix: float = 0.05) -> None:
        self.seq = [self.VOWELS[v] for v in seq]
        self.morph = morph
        self.dry_mix = dry_mix

    def process(self, audio: np.ndarray, ctx: RenderCtx) -> np.ndarray:
        m = np.clip(_eval_ctrl(self.morph, ctx), 0.0, 1.0) * (len(self.seq) - 1)
        idx0 = np.floor(m).astype(np.int64)
        idx1 = np.minimum(idx0 + 1, len(self.seq) - 1)
        frac = m - idx0

        acc = self.dry_mix * audio
        for band in range(3):
            q_mean = sum(v[band][1] for v in self.seq) / len(self.seq)
            f_tbl = np.array([v[band][0] for v in self.seq])
            g_tbl = np.array([v[band][2] for v in self.seq])
            f_arr = (1.0 - frac) * f_tbl[idx0] + frac * f_tbl[idx1]
            g_arr = (1.0 - frac) * g_tbl[idx0] + frac * g_tbl[idx1]
            bp = SvfFilter(Ctrl(lambda _ctx, f=f_arr: f), q=q_mean, mode="bp").process(audio, ctx)
            acc = acc + (bp * g_arr if bp.ndim == 1 else bp * g_arr[None, :])
        return acc


class ModalResonatorBank(Node):
    """Parallel C-accelerated 2-pole modal resonators (acoustic bodies, formants, bells)."""

    def __init__(self, modes: Sequence[tuple[float, float, float]], dry_gain: float = 0.45) -> None:
        self.modes = list(modes)
        self.dry_gain = dry_gain

    def process(self, audio: np.ndarray, ctx: RenderCtx) -> np.ndarray:
        nyq = ctx.nyquist
        out = self.dry_gain * audio
        for freq, q, gain in self.modes:
            if 20.0 < freq < nyq * 0.92:
                b, a = sig.iirpeak(freq / nyq, Q=max(0.5, q))
                out = out + gain * _map_channels(audio, lambda ch, b=b, a=a: sig.lfilter(b, a, ch))
        return out


def _eq_band_sos(kind: str, cutoff: float, sr: float, order: int = 2, q: float = 0.707, gain_db: float = 0.0) -> np.ndarray:
    """Compute numerically stable SOS coefficients for Butterworth crossovers or RBJ Audio EQ Cookbook filters."""
    nyq = 0.5 * sr
    k = kind.lower()
    fc = max(12.0, min(0.92 * nyq, float(cutoff)))

    if k in ("low", "lowpass", "lp"):
        return sig.butter(max(1, int(order)), fc / nyq, btype="low", output="sos")
    if k in ("high", "highpass", "hp"):
        return sig.butter(max(1, int(order)), fc / nyq, btype="high", output="sos")

    w0 = 2.0 * math.pi * fc / sr
    cos_w, sin_w = math.cos(w0), math.sin(w0)
    qv = max(0.15, float(q))
    alpha = sin_w / (2.0 * qv)
    amp = 10.0 ** (float(gain_db) / 40.0)

    if k in ("peak", "bell", "peaking"):
        b0, b1, b2 = 1.0 + alpha * amp, -2.0 * cos_w, 1.0 - alpha * amp
        a0, a1, a2 = 1.0 + alpha / amp, -2.0 * cos_w, 1.0 - alpha / amp
    elif k in ("low_shelf", "lowshelf", "ls"):
        sq_a = math.sqrt(amp)
        alpha_s = sin_w / (2.0 * max(0.25, qv))
        b0 = amp * ((amp + 1.0) - (amp - 1.0) * cos_w + 2.0 * sq_a * alpha_s)
        b1 = 2.0 * amp * ((amp - 1.0) - (amp + 1.0) * cos_w)
        b2 = amp * ((amp + 1.0) - (amp - 1.0) * cos_w - 2.0 * sq_a * alpha_s)
        a0 = (amp + 1.0) + (amp - 1.0) * cos_w + 2.0 * sq_a * alpha_s
        a1 = -2.0 * ((amp - 1.0) + (amp + 1.0) * cos_w)
        a2 = (amp + 1.0) + (amp - 1.0) * cos_w - 2.0 * sq_a * alpha_s
    elif k in ("high_shelf", "highshelf", "hs"):
        sq_a = math.sqrt(amp)
        alpha_s = sin_w / (2.0 * max(0.25, qv))
        b0 = amp * ((amp + 1.0) + (amp - 1.0) * cos_w + 2.0 * sq_a * alpha_s)
        b1 = -2.0 * amp * ((amp - 1.0) + (amp + 1.0) * cos_w)
        b2 = amp * ((amp + 1.0) - (amp - 1.0) * cos_w - 2.0 * sq_a * alpha_s)
        a0 = (amp + 1.0) - (amp - 1.0) * cos_w + 2.0 * sq_a * alpha_s
        a1 = 2.0 * ((amp - 1.0) - (amp + 1.0) * cos_w)
        a2 = (amp + 1.0) - (amp - 1.0) * cos_w - 2.0 * sq_a * alpha_s
    elif k in ("notch", "stop"):
        b0, b1, b2 = 1.0, -2.0 * cos_w, 1.0
        a0, a1, a2 = 1.0 + alpha, -2.0 * cos_w, 1.0 - alpha
    elif k in ("band", "bandpass", "bp"):
        b0, b1, b2 = alpha, 0.0, -alpha
        a0, a1, a2 = 1.0 + alpha, -2.0 * cos_w, 1.0 - alpha
    else:
        raise ValueError(f"Unknown EQ band kind: {kind!r}")

    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def apply_eq_bands(audio: np.ndarray, sr: int, bands: Sequence[tuple]) -> np.ndarray:
    """Apply a cascade of studio EQ bands (each tuple: (kind, freq_hz[, q_or_order[, gain_db]]))."""
    if not bands:
        return audio
    sos_parts = []
    for item in bands:
        kind, freq = item[0], float(item[1])
        k_l = str(kind).lower()
        if k_l in ("low", "lowpass", "lp", "high", "highpass", "hp"):
            order = int(item[2]) if len(item) > 2 else 2
            sos_parts.append(_eq_band_sos(k_l, freq, sr, order=order))
        else:
            q = float(item[2]) if len(item) > 2 else 0.707
            gain_db = float(item[3]) if len(item) > 3 else 0.0
            if k_l in ("peak", "bell", "peaking", "low_shelf", "lowshelf", "ls", "high_shelf", "highshelf", "hs") and abs(gain_db) < 1e-4:
                continue
            sos_parts.append(_eq_band_sos(k_l, freq, sr, q=q, gain_db=gain_db))
    if not sos_parts:
        return audio
    sos_all = np.vstack(sos_parts)
    return _map_channels(audio, lambda ch: sig.sosfilt(sos_all, ch))


class BiquadEQ(Node):
    """Single-band Butterworth or RBJ parametric/shelving EQ node."""

    def __init__(self, cutoff: float, kind: str = "low", order: int = 2, q: float = 0.707, gain_db: float = 0.0) -> None:
        self.cutoff, self.kind, self.order, self.q, self.gain_db = cutoff, kind, order, q, gain_db

    def process(self, audio: np.ndarray, ctx: RenderCtx) -> np.ndarray:
        sos = _eq_band_sos(self.kind, self.cutoff, ctx.sr, order=self.order, q=self.q, gain_db=self.gain_db)
        return _map_channels(audio, lambda ch: sig.sosfilt(sos, ch))


class ParametricEQ(Node):
    """Multi-band studio EQ bank: cascades HPF/LPF crossovers + RBJ shelving/peaking/notch bands."""

    def __init__(self, bands: Sequence[tuple]) -> None:
        self.bands = list(bands)

    def process(self, audio: np.ndarray, ctx: RenderCtx) -> np.ndarray:
        return apply_eq_bands(audio, ctx.sr, self.bands)


# ============================================================================
# 6. Physical Modeling Engines (Waveguides, Modal Bells, Reeds, Bowed, Drums)
# ============================================================================

class WaveguideString(Source):
    """C-vectorized period-block fractional-delay waveguide with dispersion & pluck comb."""

    def __init__(
        self,
        pluck_pos: float = 0.24,
        brightness: float = 0.86,
        t60_base: float = 3.4,
        dispersion: float = 0.0,
        loop_fold: float = 0.0,
        pick_transient: float = 0.045,
        octave: int = 0,
        comb_depth: float = 0.84,
    ) -> None:
        self.pluck_pos = pluck_pos
        self.brightness = brightness
        self.t60_base = t60_base
        self.dispersion = dispersion
        self.loop_fold = loop_fold
        self.pick_transient = pick_transient
        self.octave = octave
        self.comb_depth = comb_depth

    def render(self, ctx: RenderCtx) -> np.ndarray:
        sr, n = ctx.sr, ctx.n_samples
        f0 = ctx.freq * (2.0 ** self.octave)
        rng = ctx.rng(salt=11)

        t60 = self.t60_base * ((220.0 / max(36.0, f0)) ** 0.42)
        g_loop = 10.0 ** (-3.0 / max(1.0, f0 * t60))
        p_raw = (34.0 / max(36.0, f0)) / max(0.35, self.brightness * (0.65 + 0.45 * ctx.velocity))
        p = max(0.05, min(0.46, p_raw))

        d_total = sr / f0 - _one_pole_phase_delay(p, f0, sr)
        bd = max(-0.45, min(0.45, self.dispersion)) if abs(self.dispersion) > 1e-4 else 0.0
        if bd != 0.0:
            w0 = 2.0 * math.pi * f0 / sr
            d_total -= math.atan2((1.0 - bd * bd) * math.sin(w0), 2.0 * bd + (1.0 + bd * bd) * math.cos(w0)) / w0

        d_int, c_ap = _thiran_allpass(d_total)
        b_loop = np.convolve([g_loop * (1.0 - p)], [c_ap, 1.0])
        a_loop = np.convolve([1.0, -p], [1.0, c_ap])
        if bd != 0.0:
            b_loop = np.convolve(b_loop, [bd, 1.0])
            a_loop = np.convolve(a_loop, [1.0, bd])

        exc = rng.uniform(-1.0, 1.0, d_int)
        fc_exc = min(0.44 * sr, max(800.0, f0 * (6.5 + 5.5 * ctx.velocity) * self.brightness))
        be, ae = sig.butter(2, fc_exc / ctx.nyquist)
        exc = sig.lfilter(be, ae, exc)
        pk = max(1, min(d_int - 2, int(self.pluck_pos * d_int)))
        tri = np.concatenate([np.linspace(0.0, 1.0, pk, endpoint=False), np.linspace(1.0, 0.0, d_int - pk)])
        exc = 0.65 * exc / (np.max(np.abs(exc)) + 1e-9) + 0.42 * tri
        exc = exc - self.comb_depth * np.roll(exc, max(1, int(self.pluck_pos * d_int)))
        exc = (exc - np.mean(exc)) * (0.55 + 0.55 * ctx.velocity)

        zi = np.zeros(len(a_loop) - 1, dtype=np.float64)
        buf = exc.copy()
        chunks = []
        fold = float(self.loop_fold)
        for _ in range(n // d_int + 2):
            y, zi = sig.lfilter(b_loop, a_loop, buf, zi=zi)
            if fold > 1e-4:
                y = (1.0 - fold) * y + fold * np.sin(2.4 * y)
            chunks.append(y)
            buf = y

        out = np.concatenate(chunks)[:n]
        if self.pick_transient > 1e-4:
            cn = min(n, int(0.010 * sr))
            click = _bandlimited_noise(cn, sr, fc=2400.0, rng=rng, hp_fc=180.0) * np.exp(-np.arange(cn) / (0.0022 * sr))
            out[:cn] += self.pick_transient * ctx.velocity * click
        return out


class PianoWaveguide(Source):
    """Multi-string unison stiff waveguide with felt-hammer excitation & register dampers."""

    def __init__(
        self,
        brightness: float = 0.92,
        t60_base: float = 4.2,
        unison_detune_cents: float = 1.6,
        inharmonicity: float = 0.00028,
        strike_pos: float = 0.125,
    ) -> None:
        self.brightness = brightness
        self.t60_base = t60_base
        self.unison_detune_cents = unison_detune_cents
        self.inharmonicity = inharmonicity
        self.strike_pos = strike_pos

    def render(self, ctx: RenderCtx) -> np.ndarray:
        sr, f0, n, ng = ctx.sr, ctx.freq, ctx.n_samples, ctx.n_gate
        rng = ctx.rng(salt=17)

        detunes = (-self.unison_detune_cents, self.unison_detune_cents) if f0 < 140.0 else (
            -self.unison_detune_cents, 0.0, self.unison_detune_cents
        )
        b_coeff = max(-0.32, min(-0.02, -math.sqrt(max(1e-6, self.inharmonicity * (f0 / 110.0) ** 0.75))))
        n_disp = 2

        out = np.zeros(n, dtype=np.float64)
        for _s_idx, dc in enumerate(detunes):
            fs = f0 * (2.0 ** (dc / 1200.0))
            t60 = self.t60_base * ((220.0 / max(45.0, fs)) ** 0.55)
            g_loop = 10.0 ** (-3.0 / max(1.0, fs * t60))
            fc_lp = min(0.45 * sr, max(2400.0, fs * (10.5 + 11.0 * ctx.velocity) * self.brightness))
            p = _one_pole_coeff(fc_lp, sr)

            w0 = 2.0 * math.pi * fs / sr
            disp_delay = n_disp * math.atan2((1.0 - b_coeff * b_coeff) * math.sin(w0), 2.0 * b_coeff + (1.0 + b_coeff * b_coeff) * math.cos(w0)) / w0
            d_total = sr / fs - _one_pole_phase_delay(p, fs, sr) - disp_delay
            d_int, c_ap = _thiran_allpass(d_total)

            b_loop = np.convolve([g_loop * (1.0 - p)], [c_ap, 1.0])
            a_loop = np.convolve([1.0, -p], [1.0, c_ap])
            for _ in range(n_disp):
                b_loop = np.convolve(b_loop, [b_coeff, 1.0])
                a_loop = np.convolve(a_loop, [1.0, b_coeff])

            # Localized velocity-dependent felt hammer contact pulse + strike-position comb
            phase = np.linspace(0.0, 1.0, d_int, endpoint=False)
            contact = max(0.18, 0.36 - 0.14 * ctx.velocity)
            pulse = np.where(phase < contact, np.sin(math.pi * phase / contact) ** 1.3, 0.0)
            noise_part = rng.uniform(-1.0, 1.0, d_int)
            fc_ham = min(0.44 * sr, max(900.0, fs * (4.5 + 11.0 * (ctx.velocity ** 1.2)) * self.brightness))
            bh, ah = sig.butter(2, fc_ham / ctx.nyquist)
            hammer = 0.72 * pulse + 0.28 * sig.lfilter(bh, ah, noise_part)
            hammer = hammer - 0.55 * np.roll(hammer, max(1, int(self.strike_pos * d_int)))
            hammer = hammer - np.mean(hammer)
            rms_h = float(np.sqrt(np.mean(hammer * hammer)) + 1e-12)
            hammer = (hammer / rms_h) * (0.28 + 0.42 * (ctx.velocity ** 1.15))

            zi = np.zeros(len(a_loop) - 1, dtype=np.float64)
            buf = hammer.copy()
            chunks = []
            for _ in range(n // d_int + 2):
                y, zi = sig.lfilter(b_loop, a_loop, buf, zi=zi)
                chunks.append(y)
                buf = y
            out += np.concatenate(chunks)[:n] / len(detunes)

        # Felt hammer initial contact transient thump
        cn = min(n, int(0.009 * sr))
        thump = _bandlimited_noise(cn, sr, fc=1400.0 + 3000.0 * ctx.velocity, rng=rng, hp_fc=120.0)
        out[:cn] += 0.055 * ctx.velocity * thump * np.exp(-np.arange(cn) / (0.0022 * sr))

        # Key-release felt damper (upper treble above ~2.2 kHz remains undamped like acoustic piano)
        if ng < n and f0 < 2200.0:
            damp_blend = max(0.0, min(1.0, (2200.0 - f0) / 1400.0))
            tau_rel = 0.09 + 0.14 * (220.0 / max(55.0, f0)) ** 0.35
            rel_t = np.arange(n - ng, dtype=np.float64) / sr
            damper = (1.0 - damp_blend) + damp_blend * np.exp(-rel_t / tau_rel)
            out[ng:] *= damper

        return out


class ModalPercussion(Source):
    """Stereo Chladni / Bessel inharmonic modal synthesis."""

    def __init__(self, partials: Sequence[tuple[float, float, float]], stereo_detune_hz: float = 0.55, strike_ms: float = 2.0) -> None:
        self.partials = list(partials)
        self.stereo_detune_hz = stereo_detune_hz
        self.strike_ms = strike_ms

    def render(self, ctx: RenderCtx) -> np.ndarray:
        t, f0, nyq, vel = ctx.t, ctx.freq, ctx.nyquist, ctx.velocity
        left = np.zeros(ctx.n_samples, dtype=np.float64)
        right = np.zeros(ctx.n_samples, dtype=np.float64)
        att = 1.0 - np.exp(-t / max(1e-4, self.strike_ms * 0.001))
        for idx, (ratio, amp, tau_s) in enumerate(self.partials):
            freq = f0 * ratio
            if freq >= nyq * 0.90:
                continue
            vel_tilt = ratio ** (0.35 * (vel - 0.5))
            tau = tau_s * ((440.0 / max(110.0, freq)) ** 0.35)
            env = att * np.exp(-t / max(0.02, tau)) * amp * vel_tilt
            det = self.stereo_detune_hz * (0.5 if idx % 2 == 0 else -0.5) * (1.0 + 0.15 * idx)
            ph0 = float(ctx.rng(200 + idx).random() * 2.0 * math.pi)
            left += env * np.sin(2.0 * math.pi * (freq + det) * t + ph0)
            right += env * np.sin(2.0 * math.pi * (freq - det) * t + ph0 + 0.35)
        return np.stack([left, right], axis=0) * (0.45 + 0.55 * vel)


class FluteJetWaveguide(Source):
    """Aeroacoustic flute: asymmetric cubic labium jet + bore & jet waveguides + breath chiff."""

    def render(self, ctx: RenderCtx) -> np.ndarray:
        sr, n, f0 = ctx.sr, ctx.n_samples, ctx.freq
        rng = ctx.rng(salt=31)

        fc_bore = max(2200.0, min(6200.0, f0 * 5.0))
        a_bore = _one_pole_coeff(fc_bore, sr)
        bore_t = (sr / f0) * 1.0045 - _one_pole_phase_delay(a_bore, f0, sr)
        b_int, b_ap = _thiran_allpass(bore_t)
        j_int, j_ap = _thiran_allpass(0.48 * (sr / f0))

        max_b, max_j = b_int + 6, j_int + 6
        b_buf, j_buf = [0.0] * max_b, [0.0] * max_j
        b_ptr = j_ptr = 0
        b_x1 = b_y1 = j_x1 = j_y1 = bore_lp = dc_x1 = dc_y1 = 0.0

        env, vib = _breath_contour(ctx, attack=0.068, release=0.095, attack_pow=0.85, vib_depth=0.026)
        chiff = 0.30 * np.exp(-ctx.t / 0.028)
        turb_noise = _bandlimited_noise(n, sr, fc=3400.0, rng=rng, hp_fc=500.0)
        breath_l = ((0.68 + 0.08 * ctx.velocity) * env * vib).tolist()
        turb_l = ((0.045 * env + chiff) * turb_noise).tolist()

        out = [0.0] * n
        for i in range(n):
            bx = b_buf[(b_ptr - b_int) % max_b]
            bore_out = b_ap * bx + b_x1 - b_ap * b_y1
            b_x1, b_y1 = bx, bore_out
            bore_lp = (1.0 - a_bore) * bore_out + a_bore * bore_lp
            bore_refl = 0.88 * bore_lp

            j_buf[j_ptr] = breath_l[i] + turb_l[i] - 0.62 * bore_refl
            j_ptr = (j_ptr + 1) % max_j
            jx = j_buf[(j_ptr - j_int) % max_j]
            jet_out = j_ap * jx + j_x1 - j_ap * j_y1
            j_x1, j_y1 = jx, jet_out

            xj = max(-1.18, min(1.18, jet_out - 0.43))
            bore_in = 0.44 * (xj - xj * xj * xj) + bore_refl
            b_buf[b_ptr] = bore_in
            b_ptr = (b_ptr + 1) % max_b

            rad = 0.62 * bore_out + 0.58 * (bore_in - bore_refl) + 0.11 * turb_l[i]
            y_dc = rad - dc_x1 + 0.996 * dc_y1
            dc_x1, dc_y1 = rad, y_dc
            out[i] = y_dc
        return np.array(out, dtype=np.float64)


class ReedWoodwind(Source):
    """Physical single-reed woodwind waveguide supporting cylindrical (clarinet) & conical (sax) bores."""

    def __init__(
        self,
        bore: str = "cylindrical",
        brightness: float = 1.0,
        reed_stiffness: float = 0.56,
        vib_rate: float = 5.0,
        vib_depth: float = 0.015,
        breath_noise: float = 0.032,
        bore_scale: float | None = None,
    ) -> None:
        if bore not in ("cylindrical", "conical"):
            raise ValueError(f"Unsupported bore geometry: {bore}")
        self.bore = bore
        self.brightness = brightness
        self.reed_stiffness = reed_stiffness
        self.vib_rate = vib_rate
        self.vib_depth = vib_depth
        self.breath_noise = breath_noise
        self.bore_scale = bore_scale

    def render(self, ctx: RenderCtx) -> np.ndarray:
        sr, n, f0 = ctx.sr, ctx.n_samples, ctx.freq
        rng = ctx.rng(salt=41)
        is_conical = self.bore == "conical"

        if is_conical:
            fc_bore = max(950.0, min(0.40 * sr, f0 * 3.1 * self.brightness))
            a_bore = _one_pole_coeff(fc_bore, sr)
            r_hp = _one_pole_coeff(max(18.0, 0.24 * f0), sr)
            g_hp = 0.5 * (1.0 + r_hp)
            scale = 0.9888 if self.bore_scale is None else self.bore_scale
            delay_exact = (sr / f0) * scale - _one_pole_phase_delay(a_bore, f0, sr) + _one_pole_hp_phase_lead(r_hp, f0, sr)
            g_bore = 0.935
            p_half, w_reed = self.reed_stiffness, 0.17
        else:
            fc_bore = max(1400.0, min(0.42 * sr, f0 * 4.5 * self.brightness))
            a_bore = _one_pole_coeff(fc_bore, sr)
            r_hp = g_hp = 0.0
            scale = 1.0075 if self.bore_scale is None else self.bore_scale
            delay_exact = 0.5 * (sr / f0) * scale - _one_pole_phase_delay(a_bore, f0, sr)
            g_bore = 0.915
            p_half, w_reed = self.reed_stiffness, 0.18

        d_int, c_ap = _thiran_allpass(delay_exact)
        max_d = d_int + 8
        buf = [0.0] * max_d
        ptr = 0
        ap_x1 = ap_y1 = bore_lp = hp_x1 = hp_y1 = dc_x1 = dc_y1 = 0.0

        env, vib = _breath_contour(
            ctx, attack=0.042, release=0.075, attack_pow=0.72, vib_delay=0.18, vib_rate=self.vib_rate, vib_depth=self.vib_depth
        )
        noise = _bandlimited_noise(n, sr, fc=2600.0, rng=rng, hp_fc=220.0)
        pm_l = ((0.61 + 0.09 * ctx.velocity) * env * vib + self.breath_noise * env * noise).tolist()
        noise_l = noise.tolist()
        env_l = env.tolist()

        mtanh = math.tanh
        out = [0.0] * n
        for i in range(n):
            x_del = buf[(ptr - d_int) % max_d]
            p_del = c_ap * x_del + ap_x1 - c_ap * ap_y1
            ap_x1, ap_y1 = x_del, p_del

            bore_lp = (1.0 - a_bore) * p_del + a_bore * bore_lp
            if is_conical:
                hp_y1 = g_hp * (bore_lp - hp_x1) + r_hp * hp_y1
                hp_x1 = bore_lp
                p_refl = g_bore * hp_y1
            else:
                p_refl = -g_bore * bore_lp

            dp = pm_l[i] - p_refl
            f_open = 0.5 * (1.0 - mtanh((dp - p_half) / w_reed))
            p_in = p_refl + dp * f_open

            buf[ptr] = p_in
            ptr = (ptr + 1) % max_d

            rad = (0.72 * bore_lp + 0.28 * (p_in - p_refl)) if is_conical else (bore_lp + 0.03 * env_l[i] * noise_l[i])
            y_dc = rad - dc_x1 + 0.996 * dc_y1
            dc_x1, dc_y1 = rad, y_dc
            out[i] = y_dc

        return np.array(out, dtype=np.float64)


class BowedStringWaveguide(Source):
    """Helmholtz stick-slip bowed string waveguide with Catmull-Rom vibrato & bridge radiation."""

    def __init__(
        self,
        bow_pos: float = 0.13,
        bow_force: float = 0.72,
        brightness: float = 0.85,
        t60_base: float = 2.6,
        vib_rate: float = 5.4,
        vib_depth: float = 0.011,
    ) -> None:
        self.bow_pos = bow_pos
        self.bow_force = bow_force
        self.brightness = brightness
        self.t60_base = t60_base
        self.vib_rate = vib_rate
        self.vib_depth = vib_depth

    def render(self, ctx: RenderCtx) -> np.ndarray:
        sr, n, f0, ng = ctx.sr, ctx.n_samples, ctx.freq, ctx.n_gate
        rng = ctx.rng(salt=47)

        fc_bridge = min(0.44 * sr, max(1600.0, f0 * (4.8 + 3.2 * ctx.velocity) * self.brightness))
        a_lp = _one_pole_coeff(fc_bridge, sr)
        t60 = self.t60_base * ((220.0 / max(55.0, f0)) ** 0.35)
        g_bridge = 10.0 ** (-3.0 / max(1.0, f0 * t60))
        g_nut = 0.996

        d_total_base = sr / f0 - _one_pole_phase_delay(a_lp, f0, sr)
        d_b_int = max(2, min(int(d_total_base) - 4, int(round(self.bow_pos * d_total_base))))

        max_b = d_b_int + 4
        max_n = int(math.ceil(d_total_base * 1.12)) + 8
        b_buf, n_buf = [0.0] * max_b, [0.0] * max_n
        b_ptr = n_ptr = 0
        lp_state = dc_x1 = dc_y1 = 0.0

        env = np.zeros(n, dtype=np.float64)
        na = min(ng, max(1, int(0.065 * sr)))
        nr = max(0, min(n - ng, int(0.16 * sr)))
        env[:na] = np.sin(0.5 * math.pi * np.linspace(0.0, 1.0, na)) ** 0.85
        if ng > na:
            env[na:ng] = 1.0
        if nr > 0:
            env[ng : ng + nr] = np.linspace(1.0, 0.0, nr) ** 1.35

        t = ctx.t
        vib_ramp = np.clip((t - 0.20) / 0.24, 0.0, 1.0)
        vib = 1.0 + self.vib_depth * vib_ramp * np.sin(2.0 * math.pi * self.vib_rate * t)
        d_n_arr = np.clip((d_total_base / vib) - d_b_int, 2.0, max_n - 4.001)
        dn_i0 = np.floor(d_n_arr).astype(np.int64)
        dn_u = (d_n_arr - dn_i0).tolist()
        dn_i0_l = dn_i0.tolist()

        rosin = _bandlimited_noise(n, sr, fc=3200.0, rng=rng, hp_fc=240.0)
        v_bow_l = ((0.22 + 0.09 * ctx.velocity) * env + 0.008 * env * rosin).tolist()
        env_l = env.tolist()
        v_slip = 0.16 + 0.06 * self.bow_force
        force_scale = 0.55 + 0.40 * self.bow_force

        n_buf[(-2) % max_n] = 0.004
        b_buf[(-1) % max_b] = -0.002

        out = [0.0] * n
        for i in range(n):
            v_b_del = b_buf[(b_ptr - d_b_int) % max_b]
            lp_state = (1.0 - a_lp) * v_b_del + a_lp * lp_state
            v_b_in = -g_bridge * lp_state

            i0 = dn_i0_l[i]
            u = dn_u[i]
            xm1 = n_buf[(n_ptr - (i0 - 1)) % max_n]
            x0 = n_buf[(n_ptr - i0) % max_n]
            x1 = n_buf[(n_ptr - (i0 + 1)) % max_n]
            x2 = n_buf[(n_ptr - (i0 + 2)) % max_n]
            c1 = 0.5 * (x1 - xm1)
            c2 = xm1 - 2.5 * x0 + 2.0 * x1 - 0.5 * x2
            c3 = 0.5 * (x2 - xm1) + 1.5 * (x0 - x1)
            v_n_del = ((c3 * u + c2) * u + c1) * u + x0
            v_n_in = -g_nut * v_n_del

            dv = v_bow_l[i] - (v_b_in + v_n_in)
            refl = min(0.96, force_scale / (1.0 + (dv / v_slip) ** 2))
            f_bow = refl * dv * env_l[i]

            b_buf[b_ptr] = v_n_in + f_bow
            n_buf[n_ptr] = v_b_in + f_bow
            b_ptr = (b_ptr + 1) % max_b
            n_ptr = (n_ptr + 1) % max_n

            y_dc = v_b_del - dc_x1 + 0.996 * dc_y1
            dc_x1, dc_y1 = v_b_del, y_dc
            out[i] = y_dc

        return np.array(out, dtype=np.float64)


class BurgersSteepener(Node):
    """Physical nonlinear acoustic shock-wave steepening via Catmull-Rom travel-time shift."""

    def __init__(self, amount_periods: float = 0.24, cutoff_hz: float = 4800.0) -> None:
        self.amount_periods, self.cutoff_hz = amount_periods, cutoff_hz

    def process(self, audio: np.ndarray, ctx: RenderCtx) -> np.ndarray:
        amt = max(1.0, min(14.0, self.amount_periods * ctx.sr / max(60.0, ctx.freq)))
        b, a = sig.butter(2, min(0.45 * ctx.sr, self.cutoff_hz) / ctx.nyquist)

        def _steep(x: np.ndarray) -> np.ndarray:
            n = len(x)
            rms = float(np.sqrt(np.mean(x * x)) + 1e-9)
            mod = sig.lfilter(b, a, x / rms)
            d = (amt * 1.5 + 2.0) - amt * np.tanh(0.85 * mod)
            pos = np.clip(np.arange(n, dtype=np.float64) - d, 1.0, n - 3.001)
            i0 = np.floor(pos).astype(np.int64)
            u = pos - i0
            xm1, x0, x1, x2 = x[i0 - 1], x[i0], x[i0 + 1], x[i0 + 2]
            c1 = 0.5 * (x1 - xm1)
            c2 = xm1 - 2.5 * x0 + 2.0 * x1 - 0.5 * x2
            c3 = 0.5 * (x2 - xm1) + 1.5 * (x0 - x1)
            return ((c3 * u + c2) * u + c1) * u + x0

        return _map_channels(audio, _steep)


class BrassLipWaveguide(Source):
    """Biomechanical outward-striking lip reed coupled to a brass bore waveguide (Trumpet & Horn)."""

    def __init__(
        self,
        lip_ratio: float = 0.86,
        bell_fc_mult: float = 4.5,
        bell_fc_min: float = 1400.0,
        bell_fc_max: float = 3200.0,
        bore_loss: float = 0.94,
        mouth_pressure: float = 0.62,
        attack: float = 0.022,
        release: float = 0.065,
        vib_depth: float = 0.016,
        bore_mult: float = 1.262,
        lip_lag_samples: float = 0.65,
    ) -> None:
        self.lip_ratio = lip_ratio
        self.bell_fc_mult = bell_fc_mult
        self.bell_fc_min = bell_fc_min
        self.bell_fc_max = bell_fc_max
        self.bore_loss = bore_loss
        self.mouth_pressure = mouth_pressure
        self.attack = attack
        self.release = release
        self.vib_depth = vib_depth
        self.bore_mult = bore_mult
        self.lip_lag_samples = lip_lag_samples

    def render(self, ctx: RenderCtx) -> np.ndarray:
        sr, n, f0 = ctx.sr, ctx.n_samples, ctx.freq
        rng = ctx.rng(salt=53)

        w_l = 2.0 * math.pi * (f0 * self.lip_ratio) / sr
        w_l2, damp = w_l * w_l, w_l / 6.5

        fc_bell = max(self.bell_fc_min, min(self.bell_fc_max, f0 * self.bell_fc_mult))
        a_bell = _one_pole_coeff(fc_bell, sr)
        delay_exact = (sr / f0) * self.bore_mult + self.lip_lag_samples - _one_pole_phase_delay(a_bell, f0, sr)
        d_int, c_ap = _thiran_allpass(delay_exact)

        max_d = d_int + 8
        buf = [0.0] * max_d
        ptr = 0
        y_lip, v_lip = 0.15, 0.0
        bell_state = ap_x1 = ap_y1 = 0.0

        env, vib = _breath_contour(
            ctx, attack=self.attack, release=self.release, attack_pow=0.55, vib_delay=0.17, vib_rate=5.1, vib_depth=self.vib_depth
        )
        noise = 0.008 * _bandlimited_noise(n, sr, fc=1400.0, rng=rng)
        pm_l = ((self.mouth_pressure + 0.06 * ctx.velocity) * env * vib + noise).tolist()

        bore_wave = [0.0] * n
        bore_loss = float(self.bore_loss)
        mtanh = math.tanh
        for i in range(n):
            x_del = buf[(ptr - d_int) % max_d]
            p_minus = c_ap * x_del + ap_x1 - c_ap * ap_y1
            ap_x1, ap_y1 = x_del, p_minus

            dp = pm_l[i] - p_minus
            v_lip += w_l2 * (1.2 * dp + 0.02 - y_lip) - damp * v_lip
            y_lip += v_lip
            if y_lip < 0.0:
                y_lip, v_lip = 0.0, -0.15 * v_lip
            elif y_lip > 2.5:
                y_lip, v_lip = 2.5, v_lip * 0.6

            u = 2.2 * (min(1.8, y_lip) ** 1.4) * (1.0 if dp >= 0.0 else -1.0) * math.sqrt(abs(dp))
            p_plus = mtanh(0.85 * p_minus + u)

            bell_state = (1.0 - a_bell) * p_plus + a_bell * bell_state
            buf[ptr] = bore_loss * bell_state
            ptr = (ptr + 1) % max_d
            bore_wave[i] = p_plus

        sos_dc = sig.butter(2, max(45.0, min(140.0, 0.45 * f0)) / ctx.nyquist, btype="high", output="sos")
        shaped = sig.sosfilt(sos_dc, np.array(bore_wave, dtype=np.float64)) * env
        return sig.sosfilt(sos_dc, shaped)


class BellRadiation(Node):
    """Brass bell radiation differentiator with pitch-compensated gain."""

    def __init__(self, leak: float = 0.93) -> None:
        self.leak = leak

    def process(self, audio: np.ndarray, ctx: RenderCtx) -> np.ndarray:
        gain_comp = (440.0 / max(80.0, ctx.freq)) ** 0.62
        return _map_channels(audio, lambda ch: sig.lfilter([1.0, -self.leak], [1.0], ch) * gain_comp)


class MembraneDrum(Source):
    """Physical circular Bessel-membrane & metallic cymbal percussion synthesizer (5 kinds)."""

    KINDS = ("kick", "snare", "tom", "hat_cl", "hat_op")

    def __init__(self, kind: str = "kick", pitch_hz: float | None = None) -> None:
        if kind not in self.KINDS:
            raise ValueError(f"Unknown MembraneDrum kind {kind!r}; expected one of {self.KINDS}")
        self.kind = kind
        self.pitch_hz = pitch_hz

    def render(self, ctx: RenderCtx) -> np.ndarray:
        sr, n, vel = ctx.sr, ctx.n_samples, ctx.velocity
        t = ctx.t
        rng = ctx.rng(salt=91)
        f0 = float(self.pitch_hz) if self.pitch_hz is not None else ctx.freq

        if self.kind == "kick":
            f_base = f0 if self.pitch_hz is not None else 54.0
            f_inst = f_base * (1.0 + (2.4 + 0.8 * vel) * np.exp(-t / 0.022))
            phase = 2.0 * math.pi * np.cumsum(f_inst) / sr
            body = np.sin(phase) * np.exp(-t / 0.088) + 0.18 * np.sin(1.593 * phase) * np.exp(-t / 0.032)
            cn = min(n, int(0.012 * sr))
            click = _bandlimited_noise(cn, sr, fc=3600.0, rng=rng, hp_fc=320.0) * np.exp(-np.arange(cn) / (0.0020 * sr))
            out = body
            out[:cn] += 0.45 * vel * click
            sos_hp = sig.butter(2, 36.0 / ctx.nyquist, btype="high", output="sos")
            return 0.72 * sig.sosfilt(sos_hp, np.tanh(1.32 * (0.65 + 0.45 * vel) * out))

        if self.kind == "tom":
            f_base = f0 if self.pitch_hz is not None else 110.0
            f_inst = f_base * (1.0 + 0.72 * np.exp(-t / 0.030))
            phase = 2.0 * math.pi * np.cumsum(f_inst) / sr
            modes = ((1.000, 1.00, 0.17), (1.593, 0.36, 0.10), (2.136, 0.22, 0.070), (2.653, 0.14, 0.048))
            out = np.zeros(n, dtype=np.float64)
            for ratio, amp, tau in modes:
                if f_base * ratio < ctx.nyquist * 0.88:
                    out += amp * np.sin(ratio * phase) * np.exp(-t / tau)
            cn = min(n, int(0.010 * sr))
            out[:cn] += 0.28 * vel * _bandlimited_noise(cn, sr, fc=2800.0, rng=rng, hp_fc=320.0) * np.exp(-np.arange(cn) / (0.0022 * sr))
            sos_hp = sig.butter(2, 55.0 / ctx.nyquist, btype="high", output="sos")
            return 0.76 * sig.sosfilt(sos_hp, np.tanh(1.22 * (0.55 + 0.50 * vel) * out))

        if self.kind == "snare":
            f_base = f0 if self.pitch_hz is not None else 185.0
            f_inst = f_base * (1.0 + 0.55 * np.exp(-t / 0.015))
            phase = 2.0 * math.pi * np.cumsum(f_inst) / sr
            shell = (
                0.76 * np.sin(phase) * np.exp(-t / 0.072)
                + 0.42 * np.sin(1.593 * phase) * np.exp(-t / 0.046)
                + 0.24 * np.sin(2.136 * phase) * np.exp(-t / 0.030)
            )
            wires = _bandlimited_noise(n, sr, fc=8500.0, rng=rng, hp_fc=650.0)
            wire_env = np.exp(-t / (0.095 + 0.035 * vel)) * (1.0 - np.exp(-t / 0.0012))
            raw = 1.18 * np.tanh(1.30 * (0.50 + 0.55 * vel) * (0.60 * shell + 0.96 * wires * wire_env))
            sos_hp = sig.butter(2, 115.0 / ctx.nyquist, btype="high", output="sos")
            return sig.sosfilt(sos_hp, raw)

        base_f = f0 if self.pitch_hz is not None else 315.0
        ratios = (1.000, 1.483, 1.932, 2.541, 2.662, 3.318)
        metal = np.zeros(n, dtype=np.float64)
        for idx, r in enumerate(ratios):
            f_p = base_f * r * 1.45
            if f_p < ctx.nyquist * 0.90:
                ph0 = float(rng.random() * 2.0 * math.pi)
                sq = np.tanh(3.2 * np.sin(2.0 * math.pi * f_p * t + ph0))
                metal += sq * ((-1.0) ** idx * 0.22)
        shimmer = _bandlimited_noise(n, sr, fc=13500.0, rng=rng, hp_fc=3800.0)
        sos_bp = sig.butter(2, [3600.0 / ctx.nyquist, min(0.94, 13000.0 / ctx.nyquist)], btype="bandpass", output="sos")
        raw = sig.sosfilt(sos_bp, 0.55 * metal + 0.80 * shimmer)
        tau = 0.042 if self.kind == "hat_cl" else 0.28
        gain = 1.45 if self.kind == "hat_cl" else 1.05
        env = (1.0 - np.exp(-t / 0.0010)) * np.exp(-t / tau)
        return gain * (0.45 + 0.55 * vel) * raw * env


# ============================================================================
# 7. Studio Mastering & Spatial FX Nodes (Chainable!)
# ============================================================================

class DcBlocker(Node):
    def __init__(self, fc: float = 22.0) -> None:
        self.fc = fc

    def process(self, audio: np.ndarray, ctx: RenderCtx) -> np.ndarray:
        sos = sig.butter(1, self.fc / ctx.nyquist, btype="high", output="sos")
        return _map_channels(audio, lambda ch: sig.sosfilt(sos, ch))


class Saturator(Node):
    def __init__(self, drive: float = 1.4, bias: float = 0.04) -> None:
        self.drive, self.bias = drive, bias

    def process(self, audio: np.ndarray, ctx: RenderCtx) -> np.ndarray:
        return (np.tanh(audio * self.drive + self.bias) - math.tanh(self.bias)) / max(1e-6, math.tanh(self.drive))


class AmpEnv(Node):
    def __init__(self, env: Ctrl) -> None:
        self.env = env

    def process(self, audio: np.ndarray, ctx: RenderCtx) -> np.ndarray:
        g = _eval_ctrl(self.env, ctx)
        return audio * g if audio.ndim == 1 else audio * g[None, :]


class StereoSpread(Node):
    def __init__(self, delay_ms: float = 7.5, width: float = 0.35) -> None:
        self.delay_ms, self.width = delay_ms, width

    def process(self, audio: np.ndarray, ctx: RenderCtx) -> np.ndarray:
        st = _ensure_stereo(audio)
        d = max(1, int(round(self.delay_ms * 0.001 * ctx.sr)))
        n = st.shape[1]
        if d >= n:
            return st
        delayed = np.zeros(n, dtype=np.float64)
        delayed[d:] = st[1, : n - d]
        w = self.width
        return np.stack([st[0] + w * 0.4 * (st[0] - delayed), (1.0 - 0.35 * w) * st[1] + 0.65 * w * delayed], axis=0)


class StereoChorus(Node):
    def __init__(self, rate: float = 0.65, depth_ms: float = 2.6, base_ms: float = 9.0, mix: float = 0.32) -> None:
        self.rate, self.depth_ms, self.base_ms, self.mix = rate, depth_ms, base_ms, mix

    def process(self, audio: np.ndarray, ctx: RenderCtx) -> np.ndarray:
        st = _ensure_stereo(audio)
        n, sr = st.shape[1], ctx.sr
        t = np.arange(n, dtype=np.float64) / sr
        idx = np.arange(n, dtype=np.float64)
        wet = np.zeros_like(st)
        for ch, ph in enumerate((0.0, 0.5 * math.pi)):
            d_samps = (self.base_ms + self.depth_ms * np.sin(2.0 * math.pi * self.rate * t + ph)) * 0.001 * sr
            pos = np.clip(idx - d_samps, 0.0, n - 1.001)
            i0 = np.floor(pos).astype(np.int64)
            frac = pos - i0
            wet[ch] = (1.0 - frac) * st[ch, i0] + frac * st[ch, np.minimum(i0 + 1, n - 1)]
        return (1.0 - self.mix) * st + self.mix * wet


def _hadamard_8(x: np.ndarray) -> np.ndarray:
    a0, a1 = x[0] + x[1], x[0] - x[1]
    a2, a3 = x[2] + x[3], x[2] - x[3]
    a4, a5 = x[4] + x[5], x[4] - x[5]
    a6, a7 = x[6] + x[7], x[6] - x[7]
    b0, b1 = a0 + a2, a1 + a3
    b2, b3 = a0 - a2, a1 - a3
    b4, b5 = a4 + a6, a5 + a7
    b6, b7 = a4 - a6, a5 - a7
    s = 1.0 / math.sqrt(8.0)
    return np.stack([
        (b0 + b4) * s, (b1 + b5) * s, (b2 + b6) * s, (b3 + b7) * s,
        (b0 - b4) * s, (b1 - b5) * s, (b2 - b6) * s, (b3 - b7) * s,
    ], axis=0)


class FdnReverb(Node):
    """8-Channel Prime-Delay Hadamard Feedback Delay Network Stereo Reverb."""

    BASE_PRIMES = (1103, 1307, 1511, 1741, 1987, 2221, 2473, 2749)

    def __init__(self, rt60: float = 1.5, damp_hz: float = 4600.0, mix: float = 0.22, predelay_ms: float = 12.0) -> None:
        self.rt60, self.damp_hz, self.mix, self.predelay_ms = rt60, damp_hz, mix, predelay_ms

    def process(self, audio: np.ndarray, ctx: RenderCtx) -> np.ndarray:
        sr = ctx.sr
        st = _ensure_stereo(audio)
        n = st.shape[1]
        delays = [max(32, int(round(d * sr / 44100.0))) for d in self.BASE_PRIMES]
        b_size, max_d = min(delays), max(delays)

        gains = np.array([10.0 ** (-3.0 * d / (sr * max(0.1, self.rt60))) for d in delays])[:, None]
        p_damp = _one_pole_coeff(self.damp_hz, sr)
        b_lp, a_lp = np.array([1.0 - p_damp]), np.array([1.0, -p_damp])
        zi_lp = np.zeros((8, 1), dtype=np.float64)

        pd = int(self.predelay_ms * 0.001 * sr)
        in_buf = np.zeros_like(st)
        if pd < n:
            in_buf[:, pd:] = st[:, : n - pd]

        ls, rs = in_buf[0], in_buf[1]
        in_8 = np.stack([
            ls + 0.3 * rs, rs + 0.3 * ls, ls - 0.3 * rs, rs - 0.3 * ls,
            -ls + 0.3 * rs, -rs + 0.3 * ls, -ls - 0.3 * rs, -rs - 0.3 * ls,
        ], axis=0) * (0.5 / math.sqrt(2.0))

        ring = np.zeros((8, n + max_d), dtype=np.float64)
        wet_8 = np.zeros((8, n), dtype=np.float64)
        for start in range(0, n, b_size):
            end = min(n, start + b_size)
            blen = end - start
            del_blk = np.empty((8, blen), dtype=np.float64)
            for ch, d in enumerate(delays):
                s0 = max_d + start - d
                del_blk[ch] = ring[ch, s0 : s0 + blen]
            damped, zi_lp = sig.lfilter(b_lp, a_lp, del_blk, axis=1, zi=zi_lp)
            wet_8[:, start:end] = damped
            ring[:, max_d + start : max_d + end] = in_8[:, start:end] + _hadamard_8(damped) * gains

        wet = np.stack([
            0.45 * (wet_8[0] + wet_8[2] - wet_8[4] + wet_8[6]),
            0.45 * (wet_8[1] - wet_8[3] + wet_8[5] + wet_8[7]),
        ], axis=0)
        b_hp, a_hp = sig.butter(1, 140.0 / ctx.nyquist, btype="high")
        wet = sig.lfilter(b_hp, a_hp, wet, axis=1)
        return (1.0 - self.mix) * st + self.mix * wet


class PeakLimiter(Node):
    """RMS-calibrated soft-knee mastering limiter guaranteeing zero clipping."""

    def __init__(self, target_rms: float = 0.16, ceiling: float = 0.90) -> None:
        self.target_rms, self.ceiling = target_rms, ceiling

    def process(self, audio: np.ndarray, ctx: RenderCtx) -> np.ndarray:
        rms = float(np.sqrt(np.mean(audio * audio)) + 1e-12)
        scaled = audio * (self.target_rms / rms)
        if float(np.max(np.abs(scaled))) > self.ceiling:
            thresh = 0.75 * self.ceiling
            over = np.maximum(0.0, np.abs(scaled) - thresh)
            comp = thresh + (self.ceiling - thresh) * np.tanh(over / max(1e-6, self.ceiling - thresh))
            scaled = np.sign(scaled) * np.where(np.abs(scaled) > thresh, comp, np.abs(scaled))
            pk = float(np.max(np.abs(scaled)))
            if pk > self.ceiling:
                scaled *= self.ceiling / pk
        return scaled


# ============================================================================
# 8. Instrument Voice, Drum Sequencer & WAV Export
# ============================================================================

@dataclass(frozen=True)
class NoteEvent:
    midi: float
    start_beat: float
    dur_beats: float
    velocity: float = 0.85

    @property
    def freq(self) -> float:
        return 440.0 * (2.0 ** ((self.midi - 69.0) / 12.0))


@dataclass(frozen=True)
class DrumHit:
    kind: str
    beat: float
    velocity: float = 0.85
    pitch_hz: float | None = None
    pan: float = 0.0


@dataclass
class Voice:
    name: str
    pipeline: Source
    tail_sec: float = 0.65
    bus_fx: Node | None = None
    target_rms: float = 0.16

    def render_note(self, freq: float, gate_sec: float, velocity: float = 0.85, sr: int = 44100, seed: int = 0) -> np.ndarray:
        ctx = RenderCtx(sr=sr, duration=gate_sec + self.tail_sec, freq=freq, velocity=velocity, gate=gate_sec, seed=seed)
        return _ensure_stereo(self.pipeline.render(ctx))

    def render_melody(self, melody: Sequence[NoteEvent], bpm: float = 108.0, sr: int = 44100, reverb_tail: float = 1.8) -> np.ndarray:
        spb = 60.0 / bpm
        total_dur = max(ev.start_beat + ev.dur_beats for ev in melody) * spb + self.tail_sec + reverb_tail
        total_n = int(math.ceil(total_dur * sr))
        mix = np.zeros((2, total_n), dtype=np.float64)

        for idx, ev in enumerate(melody):
            note_audio = self.render_note(ev.freq, gate_sec=ev.dur_beats * spb, velocity=ev.velocity, sr=sr, seed=idx + 1)
            fade = min(note_audio.shape[1], int(0.004 * sr))
            if fade > 0:
                note_audio[:, -fade:] *= np.linspace(1.0, 0.0, fade)
            s0 = int(round(ev.start_beat * spb * sr))
            s1 = min(total_n, s0 + note_audio.shape[1])
            mix[:, s0:s1] += note_audio[:, : s1 - s0]

        ctx_bus = RenderCtx(sr=sr, duration=total_n / sr)
        if self.bus_fx is not None:
            mix = self.bus_fx.process(mix, ctx_bus)
        return (DcBlocker() >> PeakLimiter(target_rms=self.target_rms, ceiling=0.90)).process(mix, ctx_bus)


@dataclass
class DrumGroove:
    name: str
    pattern: Sequence[DrumHit]
    total_beats: float = 16.0
    tail_sec: float = 1.2
    bus_fx: Node | None = None
    target_rms: float = 0.16

    DURATIONS = {"kick": 0.50, "snare": 0.45, "tom": 0.45, "hat_cl": 0.45, "hat_op": 0.80}

    def render_melody(self, _melody: Sequence[NoteEvent] = (), bpm: float = 108.0, sr: int = 44100) -> np.ndarray:
        spb = 60.0 / bpm
        total_dur = self.total_beats * spb + self.tail_sec
        total_n = int(math.ceil(total_dur * sr))
        mix = np.zeros((2, total_n), dtype=np.float64)

        for idx, hit in enumerate(self.pattern):
            dur = self.DURATIONS[hit.kind]
            ctx = RenderCtx(sr=sr, duration=dur, freq=hit.pitch_hz or 110.0, velocity=hit.velocity, gate=dur, seed=idx + 500)
            mono = MembraneDrum(hit.kind, pitch_hz=hit.pitch_hz).render(ctx)
            theta = 0.25 * math.pi * (1.0 + max(-1.0, min(1.0, hit.pan)))
            lg, rg = math.cos(theta), math.sin(theta)
            s0 = int(round(hit.beat * spb * sr))
            s1 = min(total_n, s0 + len(mono))
            seg = mono[: s1 - s0]
            mix[0, s0:s1] += lg * seg
            mix[1, s0:s1] += rg * seg

        ctx_bus = RenderCtx(sr=sr, duration=total_n / sr)
        if self.bus_fx is not None:
            mix = self.bus_fx.process(mix, ctx_bus)
        return (DcBlocker() >> PeakLimiter(target_rms=self.target_rms, ceiling=0.90)).process(mix, ctx_bus)


def save_wav(path: Path, stereo: np.ndarray, sr: int = 44100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.clip(_ensure_stereo(stereo), -1.0, 1.0)
    interleaved = np.empty(data.shape[1] * 2, dtype=np.int16)
    pcm = np.round(data * 32767.0).astype(np.int16)
    interleaved[0::2], interleaved[1::2] = pcm[0], pcm[1]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(interleaved.tobytes())


# ============================================================================
# 9. Curated Showcase Instruments (With Studio Parametric EQs)
# ============================================================================

def build_instruments() -> dict[str, Voice | DrumGroove]:
    guitar_body = ModalResonatorBank(
        modes=[(110.0, 5.5, 0.40), (220.0, 6.5, 0.52), (410.0, 8.0, 0.28), (890.0, 10.0, 0.12)],
        dry_gain=0.58,
    )
    guitar = Voice(
        name="01_guitar",
        pipeline=(
            WaveguideString(pluck_pos=0.25, brightness=0.86, t60_base=3.4, dispersion=-0.03, pick_transient=0.04, comb_depth=0.68)
            >> guitar_body
            >> ParametricEQ([
                ("hp", 95.0, 2),
                ("peak", 210.0, 1.1, -2.5),
                ("peak", 1450.0, 1.0, 2.0),
                ("lp", 4800.0, 2),
            ])
            >> StereoSpread(delay_ms=6.5, width=0.35)
        ),
        tail_sec=1.35,
        bus_fx=FdnReverb(rt60=1.25, damp_hz=4200.0, mix=0.20, predelay_ms=10.0),
        target_rms=0.15,
    )

    flute = Voice(
        name="02_flute",
        pipeline=(
            FluteJetWaveguide()
            >> ParametricEQ([
                ("hp", 180.0, 2),
                ("peak", 2600.0, 1.0, 1.5),
                ("lp", 6200.0, 2),
            ])
            >> StereoSpread(delay_ms=8.0, width=0.28)
        ),
        tail_sec=0.14,
        bus_fx=FdnReverb(rt60=1.65, damp_hz=5000.0, mix=0.24, predelay_ms=16.0),
        target_rms=0.15,
    )

    trumpet = Voice(
        name="03_trumpet",
        pipeline=(
            BrassLipWaveguide(bore_mult=1.262, lip_lag_samples=0.65)
            >> BurgersSteepener(amount_periods=0.22, cutoff_hz=4600.0)
            >> BellRadiation(leak=0.93)
            >> ModalResonatorBank(modes=[(1050.0, 2.2, 0.38), (2100.0, 2.5, 0.24)], dry_gain=1.0)
            >> ParametricEQ([
                ("hp", 170.0, 4),
                ("peak", 520.0, 0.9, 2.5),
                ("peak", 1580.0, 1.2, -3.5),
                ("high_shelf", 4200.0, 0.707, -2.5),
                ("lp", 5400.0, 3),
            ])
            >> StereoSpread(delay_ms=7.0, width=0.26)
        ),
        tail_sec=0.10,
        bus_fx=FdnReverb(rt60=1.45, damp_hz=4400.0, mix=0.22, predelay_ms=14.0),
        target_rms=0.155,
    )

    moog_vib = lfo(rate=5.0, depth=5.5, delay=0.18, fade=0.22)
    moog_cutoff = 380.0 + (3400.0 * vel_scale(0.70, 1.15)) * adsr(a=0.008, d=0.26, s=0.52, r=0.22)
    moog = Voice(
        name="04_moog",
        pipeline=(
            (
                PolyBlepOsc("saw", detune_cents=-7.0, pitch_mod_cents=moog_vib, gain=0.52, salt=1)
                + PolyBlepOsc("saw", detune_cents=+7.0, pitch_mod_cents=moog_vib, gain=0.52, salt=2)
                + PolyBlepOsc("square", octave=-1, pw=0.48, pitch_mod_cents=moog_vib, gain=0.14, salt=3)
            )
            >> ZdfLadderFilter(cutoff=moog_cutoff, resonance=0.55, drive=1.45, passband_comp=0.52)
            >> Saturator(drive=1.28, bias=0.02)
            >> DcBlocker(fc=28.0)
            >> AmpEnv(adsr(a=0.006, d=0.18, s=0.74, r=0.18))
            >> ParametricEQ([
                ("hp", 115.0, 4),
                ("peak", 240.0, 1.0, -3.0),
                ("peak", 1450.0, 0.9, 2.5),
                ("lp", 5600.0, 2),
            ])
            >> StereoChorus(rate=0.55, depth_ms=2.0, mix=0.22)
        ),
        tail_sec=0.22,
        bus_fx=FdnReverb(rt60=1.35, damp_hz=4200.0, mix=0.18, predelay_ms=12.0),
        target_rms=0.155,
    )

    bell_partials = [
        (1.000, 1.00, 2.4), (2.000, 0.35, 1.8), (2.756, 0.62, 1.4), (3.980, 0.28, 1.1),
        (5.404, 0.42, 0.85), (6.810, 0.18, 0.65), (8.933, 0.24, 0.48), (11.12, 0.12, 0.35),
    ]
    bell_glass = Voice(
        name="05_bell_glass",
        pipeline=(
            (
                ModalPercussion(bell_partials, stereo_detune_hz=0.55, strike_ms=2.0)
                + FMCore(carrier_ratio=1.0, mod_ratio=3.5, index=2.2 * exp_decay(tau=0.09)) * (0.24 * exp_decay(tau=0.16))
            )
            >> ParametricEQ([
                ("hp", 200.0, 2),
                ("peak", 3400.0, 1.1, -2.5),
                ("lp", 7800.0, 2),
            ])
        ),
        tail_sec=1.9,
        bus_fx=FdnReverb(rt60=2.3, damp_hz=6200.0, mix=0.28, predelay_ms=18.0),
        target_rms=0.135,
    )

    fold_env = 1.15 + 2.3 * adsr(a=0.012, d=0.28, s=0.25, r=0.20) * vel_scale(0.75, 1.15)
    acid_fc = 320.0 + 3400.0 * adsr(a=0.005, d=0.19, s=0.26, r=0.16)
    acid_fold = Voice(
        name="06_acid_fold",
        pipeline=(
            (
                PolyBlepOsc("tri", gain=0.82, salt=10)
                + FMCore(carrier_ratio=1.0, mod_ratio=0.5, index=1.35 * exp_decay(tau=0.22)) * 0.25
            )
            >> Wavefolder(drive=fold_env, stages=2, symmetry=0.08)
            >> SvfFilter(cutoff=acid_fc, q=2.6, mode="lp")
            >> Saturator(drive=1.32, bias=0.02)
            >> DcBlocker(fc=28.0)
            >> AmpEnv(adsr(a=0.005, d=0.22, s=0.62, r=0.18))
            >> ParametricEQ([
                ("hp", 130.0, 4),
                ("peak", 2500.0, 1.1, -2.5),
                ("lp", 6200.0, 2),
            ])
            >> StereoChorus(rate=0.9, depth_ms=2.4, mix=0.26)
        ),
        tail_sec=0.22,
        bus_fx=FdnReverb(rt60=1.45, damp_hz=4500.0, mix=0.22, predelay_ms=11.0),
        target_rms=0.145,
    )

    choir_vib = lfo(rate=5.2, depth=6.0, delay=0.16, fade=0.24)
    vowel_morph = Ctrl(lambda ctx: np.clip(ctx.t / max(0.15, ctx.gate_time), 0.0, 1.0))
    alien_choir = Voice(
        name="07_alien_choir",
        pipeline=(
            (
                PolyBlepOsc("saw", detune_cents=-9.0, pitch_mod_cents=choir_vib, gain=0.26, salt=21)
                + PolyBlepOsc("saw", detune_cents=-3.0, pitch_mod_cents=choir_vib, gain=0.26, salt=22)
                + PolyBlepOsc("saw", detune_cents=+3.0, pitch_mod_cents=choir_vib, gain=0.26, salt=23)
                + PolyBlepOsc("saw", detune_cents=+9.0, pitch_mod_cents=choir_vib, gain=0.26, salt=24)
                + PolyBlepOsc("pulse", octave=-1, pw=0.35, pitch_mod_cents=choir_vib, gain=0.11, salt=25)
            )
            >> FormantBank(seq=("u", "o", "a", "e", "i"), morph=vowel_morph, dry_mix=0.08)
            >> Saturator(drive=1.20, bias=0.01)
            >> DcBlocker(fc=28.0)
            >> AmpEnv(adsr(a=0.11, d=0.25, s=0.82, r=0.35))
            >> ParametricEQ([
                ("hp", 135.0, 4),
                ("peak", 750.0, 0.9, 2.0),
                ("peak", 2500.0, 1.1, -2.5),
                ("lp", 4800.0, 2),
            ])
            >> StereoChorus(rate=0.48, depth_ms=3.0, mix=0.38)
        ),
        tail_sec=0.40,
        bus_fx=FdnReverb(rt60=2.3, damp_hz=4800.0, mix=0.30, predelay_ms=20.0),
        target_rms=0.145,
    )

    quantum_pluck = Voice(
        name="08_quantum_pluck",
        pipeline=(
            WaveguideString(pluck_pos=0.19, brightness=1.16, t60_base=2.5, dispersion=0.08, loop_fold=0.028, pick_transient=0.035, comb_depth=0.68)
            >> ModalResonatorBank(modes=[(280.0, 6.0, 0.28), (620.0, 8.0, 0.22), (1480.0, 9.0, 0.12)], dry_gain=0.76)
            >> ParametricEQ([
                ("hp", 110.0, 2),
                ("peak", 3200.0, 1.0, -2.5),
                ("lp", 6400.0, 2),
            ])
            >> StereoChorus(rate=0.75, depth_ms=2.6, mix=0.30)
        ),
        tail_sec=0.85,
        bus_fx=FdnReverb(rt60=2.0, damp_hz=5800.0, mix=0.26, predelay_ms=15.0),
        target_rms=0.15,
    )

    clarinet = Voice(
        name="09_clarinet",
        pipeline=(
            ReedWoodwind(bore="cylindrical", brightness=0.96, reed_stiffness=0.56, vib_rate=5.0, vib_depth=0.012, breath_noise=0.028, bore_scale=1.0075)
            >> ModalResonatorBank(modes=[(520.0, 3.2, 0.24), (1450.0, 3.5, 0.20)], dry_gain=0.85)
            >> ParametricEQ([
                ("hp", 130.0, 2),
                ("peak", 1350.0, 1.0, 2.0),
                ("lp", 4800.0, 2),
            ])
            >> StereoSpread(delay_ms=7.0, width=0.26)
        ),
        tail_sec=0.12,
        bus_fx=FdnReverb(rt60=1.55, damp_hz=4400.0, mix=0.22, predelay_ms=14.0),
        target_rms=0.15,
    )

    sax = Voice(
        name="10_sax",
        pipeline=(
            ReedWoodwind(bore="conical", brightness=1.08, reed_stiffness=0.54, vib_rate=5.3, vib_depth=0.018, breath_noise=0.032, bore_scale=0.9888)
            >> BellRadiation(leak=0.86)
            >> ModalResonatorBank(modes=[(420.0, 2.6, 0.36), (1120.0, 3.0, 0.40), (2350.0, 3.4, 0.20)], dry_gain=0.74)
            >> Saturator(drive=1.22, bias=0.02)
            >> ParametricEQ([
                ("hp", 135.0, 2),
                ("peak", 360.0, 1.0, -2.0),
                ("peak", 1150.0, 0.9, 2.5),
                ("lp", 5400.0, 2),
            ])
            >> StereoSpread(delay_ms=7.5, width=0.30)
        ),
        tail_sec=0.12,
        bus_fx=FdnReverb(rt60=1.65, damp_hz=4600.0, mix=0.23, predelay_ms=15.0),
        target_rms=0.15,
    )

    violin = Voice(
        name="11_violin",
        pipeline=(
            BowedStringWaveguide(bow_pos=0.13, bow_force=0.74, brightness=0.88, t60_base=2.8, vib_rate=5.5, vib_depth=0.011)
            >> ModalResonatorBank(
                modes=[(280.0, 5.5, 0.42), (465.0, 6.5, 0.48), (540.0, 7.0, 0.38), (2350.0, 4.0, 0.24)],
                dry_gain=0.50,
            )
            >> ParametricEQ([
                ("hp", 175.0, 4),
                ("peak", 2600.0, 1.1, -2.5),
                ("lp", 5800.0, 2),
            ])
            >> StereoSpread(delay_ms=8.5, width=0.32)
        ),
        tail_sec=0.20,
        bus_fx=FdnReverb(rt60=1.90, damp_hz=4800.0, mix=0.26, predelay_ms=18.0),
        target_rms=0.15,
    )

    piano = Voice(
        name="12_piano",
        pipeline=(
            PianoWaveguide(brightness=0.96, t60_base=4.2, unison_detune_cents=1.5, inharmonicity=0.00028, strike_pos=0.125)
            >> ModalResonatorBank(
                modes=[(120.0, 3.2, 0.22), (255.0, 3.8, 0.24), (560.0, 4.5, 0.20), (1450.0, 4.5, 0.22)],
                dry_gain=0.82,
            )
            >> ParametricEQ([
                ("hp", 85.0, 2),
                ("peak", 230.0, 1.1, -1.8),
                ("peak", 1750.0, 0.85, 2.2),
                ("high_shelf", 3800.0, 0.707, 1.5),
                ("lp", 6800.0, 2),
            ])
            >> StereoSpread(delay_ms=6.0, width=0.28)
        ),
        tail_sec=1.45,
        bus_fx=FdnReverb(rt60=1.70, damp_hz=5000.0, mix=0.22, predelay_ms=15.0),
        target_rms=0.155,
    )

    od_guitar = Voice(
        name="13_od_guitar",
        pipeline=(
            WaveguideString(pluck_pos=0.22, brightness=1.10, t60_base=3.4, dispersion=-0.02, pick_transient=0.045, comb_depth=0.58)
            >> SvfFilter(cutoff=2500.0, q=1.15, mode="lp")
            >> Saturator(drive=3.4, bias=0.10)
            >> Saturator(drive=1.9, bias=-0.03)
            >> DcBlocker(fc=40.0)
            >> ModalResonatorBank(modes=[(190.0, 2.2, 0.36), (620.0, 2.0, 0.22), (1850.0, 2.2, 0.20)], dry_gain=0.72)
            >> ParametricEQ([
                ("hp", 105.0, 4),
                ("peak", 230.0, 0.9, 4.5),
                ("peak", 920.0, 1.3, -5.0),
                ("peak", 2350.0, 1.0, 2.5),
                ("lp", 3600.0, 4),
            ])
            >> StereoChorus(rate=0.50, depth_ms=1.6, mix=0.20)
        ),
        tail_sec=1.00,
        bus_fx=FdnReverb(rt60=1.25, damp_hz=3600.0, mix=0.18, predelay_ms=12.0),
        target_rms=0.155,
    )

    bass = Voice(
        name="14_bass",
        pipeline=(
            WaveguideString(pluck_pos=0.32, brightness=0.60, t60_base=1.85, dispersion=-0.02, pick_transient=0.008, octave=-2, comb_depth=0.55)
            >> Saturator(drive=1.18, bias=0.0)
            >> ParametricEQ([
                ("hp", 42.0, 4),
                ("low_shelf", 105.0, 0.75, 2.5),
                ("peak", 220.0, 1.1, -3.5),
                ("lp", 310.0, 4),
            ])
        ),
        tail_sec=0.35,
        bus_fx=None,
        target_rms=0.135,
    )

    horn = Voice(
        name="15_horn",
        pipeline=(
            BrassLipWaveguide(
                lip_ratio=0.84,
                bell_fc_mult=3.1,
                bell_fc_min=800.0,
                bell_fc_max=1650.0,
                bore_loss=0.945,
                mouth_pressure=0.58,
                attack=0.048,
                release=0.085,
                vib_depth=0.010,
                bore_mult=1.249,
                lip_lag_samples=0.35,
            )
            >> BurgersSteepener(amount_periods=0.14, cutoff_hz=3000.0)
            >> BellRadiation(leak=0.90)
            >> ModalResonatorBank(modes=[(480.0, 2.2, 0.34), (960.0, 2.4, 0.24)], dry_gain=0.88)
            >> ParametricEQ([
                ("hp", 130.0, 4),
                ("peak", 360.0, 0.9, 2.5),
                ("peak", 1050.0, 1.1, -2.5),
                ("lp", 3000.0, 3),
            ])
            >> StereoSpread(delay_ms=8.5, width=0.30)
        ),
        tail_sec=0.15,
        bus_fx=FdnReverb(rt60=2.0, damp_hz=3800.0, mix=0.26, predelay_ms=18.0),
        target_rms=0.15,
    )

    drum_hits: list[DrumHit] = []
    for bar in range(4):
        b0 = bar * 4.0
        for step in range(8):
            sb = b0 + step * 0.5
            is_open_hat = (bar % 2 == 1 and step == 7)
            drum_hits.append(DrumHit("hat_op" if is_open_hat else "hat_cl", sb, 0.72 if step % 2 == 0 else 0.52, pan=0.26))
        for kb in (0.0, 1.5, 2.0, 3.25 if bar % 2 == 1 else 3.5):
            drum_hits.append(DrumHit("kick", b0 + kb, 0.94, pitch_hz=54.0, pan=0.0))
        for sb in (1.0, 3.0):
            drum_hits.append(DrumHit("snare", b0 + sb, 0.92, pitch_hz=185.0, pan=-0.10))
        if bar == 3:
            drum_hits.append(DrumHit("tom", b0 + 3.25, 0.84, pitch_hz=138.0, pan=-0.28))
            drum_hits.append(DrumHit("tom", b0 + 3.50, 0.88, pitch_hz=112.0, pan=0.08))
            drum_hits.append(DrumHit("tom", b0 + 3.75, 0.92, pitch_hz=88.0, pan=0.35))

    drum_bus_fx = ParametricEQ([
        ("hp", 48.0, 4),
        ("low_shelf", 105.0, 0.75, -2.5),
        ("peak", 200.0, 1.0, -3.0),
        ("peak", 2600.0, 0.9, 2.0),
        ("high_shelf", 7500.0, 0.707, -1.0),
    ]) >> FdnReverb(rt60=0.85, damp_hz=5400.0, mix=0.14, predelay_ms=10.0)

    drums_groove = DrumGroove(
        name="16_drums_groove",
        pattern=drum_hits,
        total_beats=16.0,
        tail_sec=1.20,
        bus_fx=drum_bus_fx,
        target_rms=0.145,
    )

    voices: tuple[Voice | DrumGroove, ...] = (
        guitar, flute, trumpet, moog, bell_glass, acid_fold, alien_choir, quantum_pluck,
        clarinet, sax, violin, piano, od_guitar, bass, horn, drums_groove,
    )
    return {v.name: v for v in voices}


SHOWCASE_MELODY: tuple[NoteEvent, ...] = (
    NoteEvent(62, 0.00, 0.72, 0.82), NoteEvent(65, 0.75, 0.72, 0.85), NoteEvent(69, 1.50, 0.48, 0.90),
    NoteEvent(67, 2.00, 0.48, 0.80), NoteEvent(65, 2.50, 0.48, 0.78), NoteEvent(64, 3.00, 0.95, 0.84),
    NoteEvent(62, 4.00, 0.48, 0.80), NoteEvent(69, 4.50, 0.48, 0.86), NoteEvent(72, 5.00, 0.72, 0.92),
    NoteEvent(74, 5.75, 1.20, 0.96), NoteEvent(69, 7.00, 0.95, 0.82), NoteEvent(70, 8.00, 0.48, 0.85),
    NoteEvent(74, 8.50, 0.48, 0.90), NoteEvent(77, 9.00, 0.72, 0.98), NoteEvent(76, 9.75, 0.72, 0.88),
    NoteEvent(72, 10.50, 0.48, 0.82), NoteEvent(74, 11.00, 0.95, 0.88), NoteEvent(69, 12.00, 0.72, 0.84),
    NoteEvent(67, 12.75, 0.48, 0.78), NoteEvent(65, 13.25, 0.48, 0.76), NoteEvent(64, 13.75, 0.48, 0.80),
    NoteEvent(62, 14.25, 2.20, 0.92),
)


# ============================================================================
# 10. CLI Entrypoint
# ============================================================================

def main(argv: Sequence[str] | None = None) -> None:
    instruments = build_instruments()
    parser = argparse.ArgumentParser(description="Render all showcase synth instruments playing the same melody.")
    parser.add_argument("--out-dir", type=Path, default=Path("rendered_instruments"), help="Output directory for WAV files.")
    parser.add_argument("--sr", type=int, default=44100, help="Sample rate in Hz.")
    parser.add_argument("--bpm", type=float, default=108.0, help="Tempo in beats per minute.")
    parser.add_argument("--only", nargs="*", choices=list(instruments.keys()), help="Optional subset of instruments.")
    args = parser.parse_args(argv)

    selected = [instruments[k] for k in (args.only or instruments.keys())]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    for voice in selected:
        t0 = time.perf_counter()
        audio = voice.render_melody(SHOWCASE_MELODY, bpm=args.bpm, sr=args.sr)
        out_path = args.out_dir / f"{voice.name}.wav"
        save_wav(out_path, audio, sr=args.sr)
        dt = time.perf_counter() - t0
        rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(audio * audio))) + 1e-12)
        peak_db = 20.0 * math.log10(float(np.max(np.abs(audio))) + 1e-12)
        print(f"Rendered {out_path} ({audio.shape[1]/args.sr:.2f}s) in {dt:.2f}s | RMS={rms_db:.1f} dBFS | Peak={peak_db:.1f} dBFS")

    print(f"\nDone! Generated {len(selected)} files in {time.perf_counter() - t_all:.2f}s -> {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()

